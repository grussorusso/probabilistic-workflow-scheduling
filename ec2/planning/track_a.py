"""Track A: schedule a workflow with synthtask load and write plan.json.

  ENV=../probabilistic-workflow-scheduling/env/bin/python   # in the scheduler repo's ec2/: ../env/bin/python
  $ENV planning/track_a.py --calibration profiling/calibration.json \\
      --algorithm EPOSS --deadline 300 [--pT 0.9] [--scale 1.0] [-o plans/X.json]
  $ENV planning/track_a.py --workflow cybershake ... --sweep 300,360,420 \\
      -o analysis/out/cybershake-sweep

Workload: the DAG of create_epigenomics(4) (20 tasks), or
with --workflow cybershake that of create_cybershake() (30 tasks).
Task v gets work W_v ~ Gamma(mean = max(scale * mean_v, floor), SCV) units,
drawn anew for every run by the coordinator; its serial fraction is fixed by
operator class (SERIAL_FRACTION) and its output size is the job's output_mb
(MiB). With 1 unit about 1 s of serial work on one vCPU, the floor keeps the
small tasks at about 10 s, well above the per-task overhead.

Oracle profile on type j: t = a_j + W*(s*c1_j + (1-s)*cN_j) + o*b_j, times a
residual factor bootstrapped from calibration, plus the per-task overhead
(profiling/fit_calibration.py). It is built by Monte Carlo as an
EmpiricalDistribution per (task, type) and given to ProfiledPredictor.

Plans are reproducible: the planner re-executes itself with PYTHONHASHSEED
fixed (EPOSS_HASH_SEED, default 0), since EPOSS's result depends on it.

The plan's meta holds the algorithm and its parameters, the scheduler's git
commit, seeds, Theta and caps, deadline, p_T, the calibration id, and the
predictions of an independent Monte Carlo evaluation (default 10,000 runs):
p_hat, E[C], quantiles and the simulated makespan sample.
"""
import argparse
import hashlib
import json
import os
import sys
import time

# The schedulers iterate over sets and dicts keyed by strings, so their
# result depends on Python's string hash seed: run with a fixed one
# (PYTHONHASHSEED, default 0), recorded in the plan's meta.
HASH_SEED = os.environ.setdefault("EPOSS_HASH_SEED", "0")
if os.environ.get("PYTHONHASHSEED") != HASH_SEED:
    os.execve(sys.executable, [sys.executable, *sys.argv],
              {**os.environ, "PYTHONHASHSEED": HASH_SEED})
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import schedrepo  # noqa: E402

from scheduler import algorithms, distributions  # noqa: E402
from scheduler.evaluation import evaluate_batch  # noqa: E402
from scheduler.plan_export import export_solution  # noqa: E402
from scheduler.prediction import ProfiledPredictor, TransferModel  # noqa: E402
from scheduler_evaluation import jobs  # noqa: E402
from scheduler_evaluation.poc import POC_CAPS, load_poc_infrastructure  # noqa: E402

# Amdahl serial fraction by operator class: the long mapping tasks
# parallelize well, merges/indexing partly, the small per-split steps not at
# all (they are serial in the original workflow).
SERIAL_FRACTION = {"fastQsplit": 0.5, "filter": 1.0, "sol": 1.0, "bfq": 1.0, "maps": 0.05,
                   "mapMerge": 0.5, "maqIndex": 0.3, "pileup": 0.2}
# CyberShake by the same rule: seismogram synthesis is the long compute
# kernel (as maps), SGT extraction splits data (as fastQsplit), the two zips
# merge (as mapMerge), peak-value calculation is a small per-item step.
SERIAL_FRACTION_CYBERSHAKE = {"extract": 0.5, "synth": 0.05, "peak": 1.0, "zip1": 0.5,
                              "zip2": 0.5}
WORKFLOWS = {  # name: (label in the plan's meta, DAG factory, serial fractions)
    "epigenomics": ("epigenomics(4)", lambda: jobs.create_epigenomics(4), SERIAL_FRACTION),
    "cybershake": ("cybershake", jobs.create_cybershake, SERIAL_FRACTION_CYBERSHAKE),
}

BILLING = {"period_s": 1, "min_s": 60}
QUANTILES = [1, 5, 10, 25, 50, 75, 90, 95, 99]


def op_class(name):
    return name.split("_")[0]


def workload(scale, floor, scv, workflow="epigenomics"):
    _, make, sf = WORKFLOWS[workflow]
    job, mean_durations, output_mb = make()
    w = {}
    for op in job.nodes:
        w[str(op)] = {"work_mean": max(scale * mean_durations[op], floor), "work_scv": scv,
                      "serial_fraction": sf[op_class(str(op))],
                      "output_mb": output_mb[op], "paper_mean_s": mean_durations[op]}
    return job, w


def exec_samples(spec, cal_type, rng, n):
    e = cal_type["exec"]
    shape = 1.0 / spec["work_scv"]
    work = rng.gamma(shape, spec["work_mean"] / shape, n)
    s = spec["serial_fraction"]
    t = (e["intercept_s"] + work * (s * e["serial_s_per_unit"] + (1 - s) * e["parallel_s_per_unit"])
         + spec["output_mb"] * e["s_per_output_mb"])
    res = np.asarray(e["residual_factors"])
    if len(res):
        t = t * res[rng.integers(0, len(res), n)]
    return np.maximum(t, 0.0)


def transfer(model):
    if not model:
        raise SystemExit("calibration lacks a transfer model (needs 2-VM calibration runs)")
    return TransferModel(model["latency_s"], model["throughput_MBs"], model["residual_factors"])


def build_predictor(w, cal, types, n_samples, seed):
    rng = np.random.default_rng(seed)
    exec_d = {}
    for op in sorted(w):
        for t in types:
            exec_d[(op, t)] = distributions.EmpiricalDistribution(
                exec_samples(w[op], cal["types"][t], rng, n_samples))
    return ProfiledPredictor(
        exec_d,
        read_models={t: transfer(cal["types"][t]["read"]) for t in types},
        write_models={t: transfer(cal["types"][t]["write"]) for t in types},
        op_output_mb={op: w[op]["output_mb"] for op in w},
        per_task_overhead_s=cal.get("per_task_overhead_s", 0.0),
        vm_startup_time=0.0)


def predict(job, predictor, sol, deadline, runs, seed):
    s = sol.copy()
    s.sort_schedules()
    rng = np.random.default_rng(seed)
    makespans, costs, done = evaluate_batch(runs, job, predictor, s, rng=rng,
                                            accurate_simulation=True,
                                            billing_period_sec=BILLING["period_s"],
                                            min_billed_sec=BILLING["min_s"])
    return {
        "mc_runs": runs, "mc_seed": seed, "completed": int(done),
        # Unfeasible runs count as misses (denominator: all runs).
        "p_hat": float(np.sum(makespans <= deadline) / runs),
        "mean_cost_usd": float(np.mean(costs)), "mean_makespan_s": float(np.mean(makespans)),
        "std_makespan_s": float(np.std(makespans)),
        "makespan_quantiles_s": {str(q): float(v) for q, v in
                                 zip(QUANTILES, np.percentile(makespans, QUANTILES))},
        "cost_quantiles_usd": {str(q): float(v) for q, v in
                               zip(QUANTILES, np.percentile(costs, QUANTILES))},
        "makespan_sample_s": [round(float(x), 3) for x in makespans],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibration", required=True)
    ap.add_argument("--algorithm", default="EPOSS",
                    choices=["EPOSS", "MOHEFT", "HEFT", "GreedyCost", "ICPCP"])
    ap.add_argument("--workflow", default="epigenomics", choices=sorted(WORKFLOWS))
    ap.add_argument("--deadline", type=float, help="s")
    ap.add_argument("--sweep", help="comma-separated deadlines: all algorithms, no plan "
                    "(writes sweep.json and sweep.md to -o)")
    ap.add_argument("--pT", type=float, default=0.9)
    ap.add_argument("--scale", type=float, default=1.0, help="work units per paper second")
    ap.add_argument("--floor", type=float, default=10.0, help="minimum mean work (units)")
    ap.add_argument("--scv", type=float, default=1.0, help="SCV of the work distributions")
    ap.add_argument("--types", help="comma-separated subset of Theta (default: all 4)")
    ap.add_argument("--K", type=int, default=10)
    ap.add_argument("--epsilon", type=float, default=0.02)
    ap.add_argument("--mc-rel-error", type=float, default=0.05)
    ap.add_argument("--profile-samples", type=int, default=20000)
    ap.add_argument("--profile-seed", type=int, default=11)
    ap.add_argument("--mc-runs", type=int, default=10000)
    ap.add_argument("--mc-seed", type=int, default=4123)
    ap.add_argument("--name")
    ap.add_argument("-o", "--out")
    a = ap.parse_args()
    if (a.deadline is None) == (a.sweep is None):
        raise SystemExit("give --deadline or --sweep")

    cal_bytes = Path(a.calibration).read_bytes()
    cal = json.loads(cal_bytes)
    caps = dict(POC_CAPS)
    if a.types:
        caps = {t: caps[t] for t in a.types.split(",")}
    missing = sorted(set(caps) - set(cal["types"]))
    if missing:
        raise SystemExit(f"calibration has no data for {missing}; use --types")
    types = sorted(caps)
    infra = load_poc_infrastructure(caps=caps)

    job1, w = workload(a.scale, a.floor, a.scv, a.workflow)
    job = job1.to_multidataset_job(1)
    predictor = build_predictor(w, cal, types, a.profile_samples, a.profile_seed)
    if a.sweep:
        import track_b  # the same sweep and selection criteria as Track B
        return track_b.sweep(a, infra, job, predictor)

    opts = SimpleNamespace(moheft_k=a.K, percentile_epsilon=a.epsilon, percentile_margin=0.0,
                           accurate_mc=True, prob_return_frontier=False,
                           mc_stopping_rel_error=a.mc_rel_error,
                           eposs_billing_period_sec=BILLING["period_s"],
                           eposs_min_billed_sec=BILLING["min_s"])
    t0 = time.time()
    sol = algorithms.Scheduler(infra).schedule(job, predictor, a.deadline, percentile=a.pT,
                                               algorithm=a.algorithm, other_opts=opts)
    sched_time = time.time() - t0
    if sol is None:
        raise SystemExit(f"{a.algorithm}: no solution for deadline {a.deadline}")

    exported = export_solution(job, sol)
    pred = predict(job, predictor, sol, a.deadline, a.mc_runs, a.mc_seed)

    tasks = {}
    for tid, spec in exported["tasks"].items():
        ws = w[spec["operator"]]
        tasks[tid] = {
            "deps": spec["deps"],
            "args": ["--work", "{work}", "--serial-fraction", f"{ws['serial_fraction']:g}",
                     "--output-mb", f"{ws['output_mb']:g}"],
            "sample": {"work": {"dist": "gamma", "mean": round(ws["work_mean"], 6),
                                "scv": ws["work_scv"]}},
        }
    name = a.name or f"trackA-{a.algorithm}-d{a.deadline:g}"
    plan = {
        "format": "eposs-plan/1",
        "name": name,
        "vm_types": {t: schedrepo.machines()[t] for t in sorted(exported["vm_types"])},
        "defaults": {"image": "synthtask", "timeout_s": 1800},
        "tasks": tasks,
        "vms": exported["vms"],
        "deadline_s": a.deadline,
        "billing": BILLING,
        "meta": {
            "track": "A", "workflow": WORKFLOWS[a.workflow][0], "algorithm": a.algorithm,
            "parameters": {"K": a.K, "epsilon": a.epsilon, "mc_stopping_rel_error": a.mc_rel_error,
                           "accurate_mc": True},
            "p_T": a.pT, "deadline_s": a.deadline,
            "theta": {t: schedrepo.machines()[t] for t in types}, "caps": caps,
            "python_hash_seed": int(HASH_SEED),
            "scheduler_commit": schedrepo.git_rev(),
            "runner_commit": schedrepo.git_rev(schedrepo.ROOT),
            "calibration_id": cal.get("id"),
            "calibration_sha256": hashlib.sha256(cal_bytes).hexdigest(),
            "workload": {"scale": a.scale, "floor_units": a.floor, "scv": a.scv,
                         "serial_fraction": WORKFLOWS[a.workflow][2], "tasks": w},
            "profile": {"samples": a.profile_samples, "seed": a.profile_seed,
                        "per_task_overhead_s": cal.get("per_task_overhead_s", 0.0)},
            "scheduling_time_s": sched_time,
            "planned_makespan_s": float(sol.makespan()),
            "predictions": pred,
        },
    }
    text = json.dumps(plan, indent=1) + "\n"
    out = Path(a.out or f"plans/{name}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    q = pred["makespan_quantiles_s"]
    print(f"{name}: {len(plan['vms'])} VMs ({', '.join(v['id'] for v in plan['vms'])})")
    print(f"  predicted p_hat {pred['p_hat']:.3f} (p_T {a.pT}), E[C] ${pred['mean_cost_usd']:.4f}, "
          f"makespan mean {pred['mean_makespan_s']:.1f} s, P50 {q['50']:.1f}, P90 {q['90']:.1f}; "
          f"scheduling {sched_time:.1f} s -> {out}")


if __name__ == "__main__":
    main()
