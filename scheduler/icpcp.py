import numpy as np
from scheduler.job import *
from scheduler.infrastructure import *
from scheduler.scheduling import SchedulingSolution, ScheduleEntry

class ICPCP:

    def __init__ (self, infra, pred):
        self.infra = infra
        self.pred = pred
        self.sol = None

    def is_virtual_node(self, node):
        """Check if a node is a virtual entry or exit node."""
        return node[0].name in ["virtual_entry", "virtual_exit"]


    def assign_parents(self, node, job, deadline, assigned, ast, est, eft, lft):
        """
        Assign parent nodes in the IC-PCP algorithm.
        
        Args:
            job: The job DAG
            deadline: The deadline for the job
            assigned: Set of nodes that have already been assigned
            ast: Dictionary mapping nodes to their assigned start times
        """
        I = list(self.infra.all_instances())
        def has_unassigned_parent (node, job, assigned):
            parents = job.predecessors(node)
            for p in parents:
                if p not in assigned:
                    return True
            return False

        def critical_parent (node, job, assigned):
            critical = None
            critical_dat = 0.0
            assert(has_unassigned_parent(node, job, assigned))
            for p in job.predecessors(node):
                if p in assigned:
                    continue
                dat = eft[p] + self.avg_communication_cost(p, node, job)
                if dat > critical_dat:
                    critical = p
                    critical_dat = dat
            return critical

        while has_unassigned_parent(node, job, assigned):
            PCP = []
            n = node
            while has_unassigned_parent(n, job, assigned):
                cp = critical_parent(n, job, assigned)
                PCP = [cp] + PCP
                n = cp

            print(f"PCP is {PCP}")

            # assign path
            # find vm type cheapest to execute the path
            # An instance is applicable if, with the path inserted, every task
            # assigned so far still finishes by its LFT: a predecessor assigned
            # later may finish after a task's earliest start and delay it (and
            # the tasks after it on its instance), so the start times of the
            # assigned tasks are recomputed (_retime) rather than kept as
            # assigned.
            min_cost = float("inf")
            min_vm = None
            min_times = None
            min_seqs = None
            for vm in I:
                _ast = {}
                # tentative start times, which only place the path in the
                # instance's sequence
                _est = 0.0
                cost = 0.0
                for i,task in enumerate(PCP):
                    if i == 0:
                        _est = est[task]
                    _est, _ = self.min_schedulable_time (task, vm, self.sol.vm_schedule[vm], job, _est)
                    _ast[task] = _est
                    _est = _est + self.pred.exec_time(task[0], job, vm[0])
                    cost += self.pred.exec_time(task[0], job, vm[0]) * vm[0].cost
                seqs = {v: [e.task for e in sorted(self.sol.vm_schedule[v])]
                        for v in self.sol.vm_schedule if self.sol.vm_schedule[v]}
                old = [(e.est, 0, e.task) for e in self.sol.vm_schedule[vm]]
                new = [(_ast[t], 1, t) for t in PCP]
                seqs[vm] = [t for _, _, t in sorted(old + new, key=lambda x: (x[0], x[1]))]
                times = self._retime(job, seqs, eft)
                if times is None or any(f > lft[t] + 1e-9 for t, (_, f) in times.items()):
                    continue
                if cost < min_cost:
                    min_cost = cost
                    min_vm = vm
                    min_times = times
                    min_seqs = seqs

            if min_vm is None:
                return False

            for task in PCP:
                assigned.add(task)
                self.sol.subtask2instance[task] = min_vm
            for v in self.sol.vm_schedule:
                self.sol.vm_schedule[v] = [ScheduleEntry(t, *min_times[t]) for t in min_seqs.get(v, [])]
            for t, (s, f) in min_times.items():
                ast[t], est[t], eft[t] = s, s, f
            for task in PCP:
                print(f"Scheduling {task} to {min_vm} [{ast[task]}-{eft[task]}]")

            # Update the LFT of the predecessors from each path task's latest start
            # time on its instance (LFT - its time there), as in IC-PCP, last
            # task first so that the path tasks' own LFTs are tightened before their
            # parents are assigned; consecutive path tasks share the instance (no
            # transfer). Using the assigned (earliest) start time instead left a
            # predecessor outside the path no room (e.g. the other branch of a
            # fork-join), and no schedule was found at any deadline.
            prev = {PCP[i]: PCP[i - 1] for i in range(1, len(PCP))}
            for task in reversed(PCP):
                lst = lft[task] - (eft[task] - ast[task])
                for pred in job.predecessors(task):
                    comm = 0.0 if prev.get(task) == pred else self.avg_communication_cost(pred, task, job)
                    lft[pred] = min(lft[pred], lst - comm)

            for task in PCP:
                for succ in job.successors(task):
                    est[succ] = max(est[succ], eft[task] + self.avg_communication_cost(task, succ, job))
                    eft[succ] = est[succ] + self.min_computation_cost(succ, job)
                ok = self.assign_parents(task, job, deadline, assigned, ast, est, eft, lft)
                if not ok:
                    return False
        return True

    def schedule (self, job, deadline):
        assert(isinstance(job, Job))
        assert(deadline > 0.0)

        # Clone the job and ensure single entry and exit nodes
        job = job.copy()
        
        # Get sources and sinks
        sources = list(job.sources())
        sinks = list(job.sinks())
        
        # Always add virtual entry node
        virtual_entry = (Operator("virtual_entry"), -1)
        job.add_node(virtual_entry)
        for src in sources:
            job.add_edge(virtual_entry, src)
        
        # Always add virtual exit node
        virtual_exit = (Operator("virtual_exit"), -1)
        job.add_node(virtual_exit)
        for sink in sinks:
            job.add_edge(sink, virtual_exit)

        I = list(self.infra.all_instances())

        if self.sol is None:
            self.sol = SchedulingSolution()
            for i in I:
                self.sol.vm_schedule[i] = []

        aft = {}
        est, eft, lft = self.compute_est_eft_lft(job, deadline)
        if np.any(np.array(list(lft.values())) < 0):
            print("Job cannot be scheduled within the given deadline.")
            return None
        tasklist = sorted(job.nodes, key=lambda n: eft[n], reverse=True)

        assigned = set()
        ast = {}

        # Line 5
        ast[virtual_entry] = 0.0
        ast[virtual_exit] = deadline

        # Line 6
        assigned.add(virtual_entry)
        assigned.add(virtual_exit)


        ok = self.assign_parents(virtual_exit, job, deadline, assigned, ast, est, eft, lft)
        if not ok:
            return None

        #CHECK
        for vm,entries in self.sol.vm_schedule.items():
            if len(entries) > 0:
                print(f"{vm}-----------------")
                print(entries)

        return self.sol.copy()

    def _retime (self, job, seqs, eft):
        """
        Start and finish times of the assigned tasks, given each instance's
        task sequence (seqs: instance -> tasks in order), as simulate() runs
        them. A task starts when its assigned predecessors have finished and
        the previous task on its instance has finished, and not before the
        earliest finish of its unassigned predecessors (eft) plus the average
        transfer. It then occupies its instance for the slowest read of a
        remote input, its execution (with the startup overhead if it is the
        first on its instance), and the upload of its output if a
        successor is on another instance (or not assigned yet).
        Returns {task: (start, finish)}, or None if the sequences contradict
        the dependencies.
        """
        where = {t: vm for vm, seq in seqs.items() for t in seq}
        g = nx.DiGraph()
        g.add_nodes_from(where)
        for t in where:
            for p in job.predecessors(t):
                if p in where:
                    g.add_edge(p, t)
        prev = {}
        for seq in seqs.values():
            for a, b in zip(seq, seq[1:]):
                g.add_edge(a, b)
                prev[b] = a
        try:
            order = list(nx.topological_sort(g))
        except nx.NetworkXUnfeasible:
            return None
        times = {}
        for t in order:
            vm = where[t]
            s = times[prev[t]][1] if t in prev else 0.0
            read = 0.0
            for p in job.predecessors(t):
                if self.is_virtual_node(p):
                    continue
                if p in where:
                    s = max(s, times[p][1])
                    if where[p] != vm:
                        read = max(read, self.pred.data_reading_time(p[0], t[0], vm[0]))
                else:
                    s = max(s, eft[p] + self.avg_communication_cost(p, t, job))
            write = any(not self.is_virtual_node(c) and where.get(c) != vm
                        for c in job.successors(t))
            d = read + self.pred.exec_time(t[0], job, vm[0], first_on_the_machine=t not in prev) + \
                (self.pred.data_writing_time(t[0], vm[0]) if write else 0.0)
            times[t] = (s, s + d)
        return times

    def min_schedulable_time (self, n, vm, curr_schedule, job, t0=0.0):
        # sort scheduled slots
        schedule = sorted(curr_schedule)

        # machine is idle
        if len(schedule) == 0:
            return t0, True

        exec_time = self.pred.exec_time(n[0], job, vm[0])

        # try to schedule as first
        if t0 + exec_time < schedule[0].est:   
            return t0, True

        # search for a gap between entries i and i+1
        for i in range(len(schedule)-1):
            s = schedule[i]
            s1 = schedule[i+1]
            gap = schedule[i+1].est - max(t0,schedule[i].eft)
            if gap >= exec_time:
                return max(t0,schedule[i].eft), False # Found a gap

        # schedule as last
        return max(t0,schedule[-1].eft), False


    def avg_computation_cost (self, node, job):
        if self.is_virtual_node(node):
            return 0.0
        exec_times = [self.pred.exec_time(node[0], job, vmt) for vmt in self.infra.vm_types]
        return sum(exec_times)/len(exec_times)

    def min_computation_cost (self, node, job):
        """
        Returns the execution time of a node on the best (fastest) possible VM.
        """
        if self.is_virtual_node(node):
            return 0.0
        exec_times = [self.pred.exec_time(node[0], job, vmt) for vmt in self.infra.vm_types]
        return min(exec_times)

    def avg_communication_cost (self, node1, node2, job):
        if self.is_virtual_node(node1) or self.is_virtual_node(node2):
            return 0.0
        costs = []
        for t1 in self.infra.vm_types:
            for t2 in self.infra.vm_types:
                costs.append(self.pred.data_writing_time(node1[0], t1) + \
                   self.pred.data_reading_time(node1[0], node2[0], t2))
        return sum(costs)/len(costs)

    def compute_est_eft_lft(self, job, deadline):
        """
        Compute EST (Estimated Start Time) and EFT (Estimated Finish Time) for each task.
        This is the core of the IC-PCP algorithm.
        
        Returns:
            est: dict mapping each node to its EST value
            eft: dict mapping each node to its EFT value
        """
        est = {n: 0.0 for n in job.nodes}
        eft = {n: 0.0 for n in job.nodes}
        
        # Topological sort to process nodes in dependency order
        nodes = list(nx.topological_sort(job))
        
        for n in nodes:
            est[n] = 0.0
            for p in job.predecessors(n):
                est[n] = max(est[p] + self.avg_communication_cost(p, n, job) + self.min_computation_cost(p, job), est[n])

            # EFT = EST + min execution time
            eft[n] = est[n] + self.min_computation_cost(n, job)

        lft = {n: 0.0 for n in job.nodes}
        nodes = list(nx.topological_sort(job.reverse()))
        for n in nodes:
            lft[n] = deadline
            for c in job.successors(n):
                lft[n] = min(lft[n], lft[c] - self.min_computation_cost(c, job) - self.avg_communication_cost(n, c, job))
        
        return est, eft, lft
    


    def fix_schedule_with_colocation (self, job, eft, aft, sol):
        """
        We exploit co-location if possible to avoid some result writing,
        whose delay has been considered during scheduling execution.
        """
        tasklist = sorted(job.nodes, key=lambda n: eft[n], reverse=True)

        while len(tasklist) > 0:
            n = tasklist[0]
            tasklist = tasklist[1:]

            vm = sol.subtask2instance[n]
            sched = sol.vm_schedule[vm]
            for entry in sched:
                if entry.task == n:
                    current_est = entry.est
                    break

            # Compute EST based on predecessors (Eq. 5, HEFT)
            est = 0.0
            data_reading_time = 0.0
            for p in job.predecessors(n):
                est = max(est, aft[p])
                if not self.is_virtual_node(n) and not self.is_virtual_node(p) and sol.subtask2instance[p] != vm:
                    data_reading_time = max(data_reading_time, self.pred.data_reading_time(p[0],n[0],vm[0]))

            # Try to move this task
            earlier_completions = [e.eft for e in sched if e.eft <= current_est]
            if len(earlier_completions) > 0:
                est = max(est, max(earlier_completions))

            first_on_the_machine = len(earlier_completions) == 0
            first_in_the_graph = len(list(job.predecessors(n))) == 0
            colocated_successors = True
            for p in job.successors(n):
                if sol.subtask2instance[p] != vm:
                    colocated_successors = False

            # Virtual nodes have zero execution time
            if self.is_virtual_node(n):
                exec_time = 0.0
            else:
                exec_time = self.pred.exec_time(n[0], job, vm[0], first_on_the_machine=first_on_the_machine,
                        first_in_the_graph=first_in_the_graph) + data_reading_time
                if not colocated_successors:
                        exec_time += self.pred.data_writing_time(n[0], vm[0]) 
            eft = est + exec_time

            # Update schedule and AFT
            aft[n] = eft # Update
            for i in range(len(sched)):
                if sched[i].task == n:
                    sched[i] = ScheduleEntry(n,est,est+exec_time)
                    break
