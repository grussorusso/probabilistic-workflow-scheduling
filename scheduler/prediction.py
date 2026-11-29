import numpy as np
from scheduler.job import Operator,Job
from scheduler.vmprovider import VMType
from scheduler import distributions

class UniversalScalabilityFunction:
    def __init__ (self, alpha, beta=0.0, single_core_speedup=1.0, name=None):
        self.alpha = alpha
        self.beta = beta
        self.single_core_speedup = single_core_speedup

        if name is None:
            self.name = f"USF-{alpha}-{beta}"
        else:
            self.name = name

    def eval(self, n):
        return (n / (1 + self.alpha*(n-1) + self.beta*n*(n-1))) * self.single_core_speedup

    def print(self):
        for cores in range(1,20):
            print(f"{cores}: {self.eval(cores):.2f}")

# Just a toy implementation
class Predictor:

    def exec_time (self, op: Operator, job: Job, vm_type: VMType, first_on_the_machine=False, first_in_the_graph=False):
        if vm_type.core_count == 4:
            t = 2.0
        else:
            t = 2.5

        t += self.setup_overhead(vm_type, first_on_the_machine, first_in_the_graph)
        return t

    def setup_overhead (self, vm_type, first_on_the_machine, first_in_the_graph):
        if first_on_the_machine:
            return 0.5
        elif first_in_the_graph:
            return 0.25
        else:
            return 0.0

    def data_writing_time (self, op, vm_type=None):
        return 0.1 # TODO

    def data_reading_time (self, op1, op2, vm_type=None):
        return 0.1 # TODO

    def get_exec_time_distribution (self, op: Operator, job: Job, vm_type: VMType, first_on_the_machine=False, first_in_the_graph=False):
        return None

class SimplePredictor:

    # op_distributions: dict
    # family_speedup: speedup factor for each VM family
    def __init__ (self, op_distributions: dict, scalability_fun: UniversalScalabilityFunction, family_speedup=None,
                  op_output_mb={}, vm_startup_time=30, data_tx_distribution=distributions.Deterministic(1)):
        self.op_distributions = op_distributions
        self.data_tx_distribution = data_tx_distribution
        self.scalability_fun = scalability_fun
        self.family_speedup = family_speedup
        self.op_output_mb = op_output_mb
        self.vm_startup_time = vm_startup_time

    def exec_time (self, op: Operator, job: Job, vm_type: VMType, first_on_the_machine=False, first_in_the_graph=False):
        speedup = self.scalability_fun.eval(vm_type.core_count)
        if self.family_speedup is not None and vm_type.family in self.family_speedup:
            speedup *= self.family_speedup[vm_type.family]
        t = self.op_distributions[op].get_mean()/speedup

        t += self.setup_overhead(vm_type, first_on_the_machine, first_in_the_graph)
        return t

    def setup_overhead (self, vm_type, first_on_the_machine, first_in_the_graph):
        if first_on_the_machine:
            return self.vm_startup_time
        return  0.0

    def data_writing_time (self, op, vm_type=None):
        default_bw = 12.5 # MB/s = 100 Mbit/s
        default_size = 1.0

        if vm_type is not None:
            bw = vm_type.bandwidth_MBs
            if bw is None or bw <= 0.0:
                bw = default_bw
        size = self.op_output_mb.get(op, default_size)
        return size/bw

    def data_reading_time (self, op1, op2, vm_type=None):
        default_bw = 12.5 # MB/s = 100 Mbit/s
        default_size = 1.0
        if vm_type is not None:
            bw = vm_type.bandwidth_MBs
            if bw is None or bw <= 0.0:
                bw = default_bw
        size = self.op_output_mb.get(op1, default_size)
        return size/bw

    def get_exec_time_distribution (self, op: Operator, job: Job, vm_type: VMType, first_on_the_machine=False, first_in_the_graph=False):
        # rescale distribution based on predicted avg exec time
        avg_exec_time = self.exec_time(op, job, vm_type, first_on_the_machine, first_in_the_graph)
        return self.op_distributions[op].rescaled(avg_exec_time)

    def get_writing_time_distribution (self, op: Operator, vm_type: VMType):
        # rescale distribution based on predicted avg tx time
        avg_tx_time = self.data_writing_time(op, vm_type)
        return self.data_tx_distribution.rescaled(avg_tx_time)

    def get_reading_time_distribution (self, op1: Operator, op2: Operator, vm_type: VMType):
        # rescale distribution based on predicted avg tx time
        avg_tx_time = self.data_reading_time(op1, op2, vm_type)
        return self.data_tx_distribution.rescaled(avg_tx_time)



class TransferModel:
    """Time to move `size_mb` to or from object storage on one VM type:
    latency + size/throughput, times an optional empirical residual factor
    (observed / fitted, from profiling)."""

    def __init__ (self, latency_s, throughput_MBs, residual_factors=None):
        assert(latency_s >= 0.0 and throughput_MBs > 0.0)
        self.latency_s = latency_s
        self.throughput_MBs = throughput_MBs
        self.residual_factors = None
        if residual_factors is not None and len(residual_factors) > 0:
            self.residual_factors = np.asarray(residual_factors, dtype=float)

    def mean_time (self, size_mb):
        t = self.latency_s + size_mb/self.throughput_MBs
        if self.residual_factors is not None:
            t *= float(self.residual_factors.mean())
        return t

    def distribution (self, size_mb):
        t = max(self.latency_s + size_mb/self.throughput_MBs, 1e-6)
        if self.residual_factors is None:
            return distributions.Deterministic(t)
        return distributions.EmpiricalDistribution(t*self.residual_factors)


class ProfiledPredictor:
    """Predictor built from profiling (PoC on EC2), with the interface of
    SimplePredictor but no USL extrapolation.

    exec_distributions: {(operator name, VM type name): Distribution} of the
        task's compute time on that type, per-task overheads included.
    read_models, write_models: {VM type name: TransferModel}, for reading a
        predecessor's output on that type and writing one's own output.
    op_output_mb: {operator name: output size in MB}.
    per_task_overhead_s: constant added to every task (dispatch, agent).
    vm_startup_time: added to the first task of a VM (about 0 with a pool
        of already running VMs).
    """

    def __init__ (self, exec_distributions, read_models, write_models, op_output_mb,
                  per_task_overhead_s=0.0, vm_startup_time=0.0):
        self.exec_distributions = {}
        for (op, vmt), d in exec_distributions.items():
            if per_task_overhead_s != 0.0:
                d = _shift(d, per_task_overhead_s)
            self.exec_distributions[(str(op), str(vmt))] = d
        self.read_models = read_models
        self.write_models = write_models
        self.op_output_mb = {str(k): v for k, v in op_output_mb.items()}
        self.per_task_overhead_s = per_task_overhead_s
        self.vm_startup_time = vm_startup_time
        self._cold = {}
        self._read_cache = {}
        self._write_cache = {}

    def _dist (self, op, vm_type):
        try:
            return self.exec_distributions[(str(op), vm_type.name)]
        except KeyError:
            raise KeyError(f"no profile for operator {op} on {vm_type.name}")

    def setup_overhead (self, vm_type, first_on_the_machine, first_in_the_graph):
        return self.vm_startup_time if first_on_the_machine else 0.0

    def exec_time (self, op: Operator, job: Job, vm_type: VMType, first_on_the_machine=False, first_in_the_graph=False):
        return self._dist(op, vm_type).get_mean() + \
            self.setup_overhead(vm_type, first_on_the_machine, first_in_the_graph)

    def get_exec_time_distribution (self, op: Operator, job: Job, vm_type: VMType, first_on_the_machine=False, first_in_the_graph=False):
        d = self._dist(op, vm_type)
        extra = self.setup_overhead(vm_type, first_on_the_machine, first_in_the_graph)
        if extra == 0.0:
            return d
        key = (str(op), vm_type.name, extra)
        if key not in self._cold:
            self._cold[key] = _shift(d, extra)
        return self._cold[key]

    def _size (self, op):
        return self.op_output_mb.get(str(op), 0.0)

    def data_writing_time (self, op, vm_type=None):
        return self.write_models[vm_type.name].mean_time(self._size(op))

    def data_reading_time (self, op1, op2, vm_type=None):
        return self.read_models[vm_type.name].mean_time(self._size(op1))

    def get_writing_time_distribution (self, op: Operator, vm_type: VMType):
        key = (str(op), vm_type.name)
        if key not in self._write_cache:
            self._write_cache[key] = self.write_models[vm_type.name].distribution(self._size(op))
        return self._write_cache[key]

    def get_reading_time_distribution (self, op1: Operator, op2: Operator, vm_type: VMType):
        key = (str(op1), vm_type.name)
        if key not in self._read_cache:
            self._read_cache[key] = self.read_models[vm_type.name].distribution(self._size(op1))
        return self._read_cache[key]


def _shift (d, delta):
    if isinstance(d, distributions.EmpiricalDistribution):
        return d.shifted(delta)
    if isinstance(d, distributions.Deterministic):
        return distributions.Deterministic(d.get_mean() + delta)
    raise TypeError(f"cannot shift a {type(d).__name__}; use EmpiricalDistribution")
