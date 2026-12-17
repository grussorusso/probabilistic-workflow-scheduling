"""Tests of the offline side: scheduler changes for the PoC, export, replay.

Needs the scheduler's dependencies. pytest is optional:
  ../probabilistic-workflow-scheduling/env/bin/python planning/tests/test_offline.py
  (in the scheduler repo's ec2/: ../env/bin/python planning/tests/test_offline.py)
"""
import copy
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import schedrepo  # noqa: E402,F401

from scheduler import distributions, evaluation  # noqa: E402
from scheduler.plan_export import export_solution, import_solution  # noqa: E402
from scheduler.prediction import ProfiledPredictor, TransferModel  # noqa: E402
from scheduler.replay import replay, replay_run  # noqa: E402
from scheduler.simulation import simulate  # noqa: E402

TWO_VMS = {
    "vm_types": {"a.x": {"price_per_hour": 3600, "vcpus": 1},
                 "b.x": {"price_per_hour": 7200, "vcpus": 2}},
    "tasks": {"t1": {"deps": []}, "t2": {"deps": []}, "t3": {"deps": []},
              "t4": {"deps": ["t2", "t3"]}},
    "vms": [{"id": "a.x-0", "type": "a.x", "tasks": ["t1", "t2", "t4"]},
            {"id": "b.x-1", "type": "b.x", "tasks": ["t3"]}],
}


def nodes(job):
    return {n[0].name: n for n in job.nodes}


def test_simulate_runs_one_task_at_a_time_per_vm():
    job, sol, _ = import_solution(copy.deepcopy(TWO_VMS))
    n = nodes(job)
    d = {n["t1"]: 10.0, n["t2"]: 10.0, n["t3"]: 1.0, n["t4"]: 5.0}
    zero = {k: 0.0 for k in d}
    makespan, actual = simulate(job, None, sol, d, zero, {(n["t3"], n["t4"]): 0.0})
    times = {e.task[0].name: (e.est, e.eft) for es in actual.vm_schedule.values() for e in es}
    assert times["t2"] == (10.0, 20.0), times  # not concurrently with t1
    assert makespan == 25.0


def test_replay_uses_observed_phases():
    job, sol, _ = import_solution(copy.deepcopy(TWO_VMS))
    n = nodes(job)
    exe = {n["t1"]: 2.0, n["t2"]: 3.0, n["t3"]: 1.0, n["t4"]: 4.0}
    read = {n["t4"]: 0.5}           # t4 reads t3 remotely
    write = {n["t3"]: 0.25, n["t1"]: 0.0, n["t2"]: 7.0, n["t4"]: 0.0}  # t2's successor is local
    makespan, times = replay(job, sol, exe, read, write)
    assert times[n["t4"]] == (5.0, 9.5) and makespan == 9.5


def test_replay_run_against_a_summary():
    plan = copy.deepcopy(TWO_VMS)
    tasks = {}
    obs = {"t1": (0, 2), "t2": (2, 5), "t3": (0, 1.25), "t4": (5.01, 9.52)}
    for tid, (s, e) in obs.items():
        rd = 0.5 if tid == "t4" else 0.0
        wr = 0.25 if tid == "t3" else 0.0
        tasks[tid] = {"t": {"received": s, "done": e},
                      "d": {"read_s": rd, "write_s": wr, "exec_s": e - s - rd - wr - 0.005,
                            "total_s": e - s}}
    r = replay_run(plan, {"status": "ok", "run_id": "x", "makespan_s": 9.52, "tasks": tasks})
    assert abs(r["replay_makespan_s"] - 9.495) < 1e-9 and abs(r["overhead_s"] - 0.025) < 1e-9


def test_export_import_roundtrip_keeps_order_and_ids():
    job, sol, _ = import_solution(copy.deepcopy(TWO_VMS))
    out = export_solution(job, sol)
    assert [v["id"] for v in out["vms"]] == ["a.x-0", "b.x-1"]
    assert out["vms"][0]["tasks"] == ["t1", "t2", "t4"]
    assert out["tasks"]["t4"]["deps"] == ["t2", "t3"]
    assert out["vm_types"]["b.x"] == {"price_per_hour": 7200, "vcpus": 2}


def test_empirical_distribution():
    d = distributions.EmpiricalDistribution([3.0, 1.0, 2.0, 4.0])
    assert d.get_mean() == 2.5 and d.get_percentile(0.5) == 2.5
    s = d.sample(np.random.default_rng(0), 1000)
    assert set(np.unique(s)) <= {1.0, 2.0, 3.0, 4.0}
    assert d.rescaled(5.0).get_mean() == 5.0 and d.shifted(1.0).get_percentile(0.0) == 2.0


def test_profiled_predictor():
    from scheduler_evaluation.poc import load_poc_infrastructure
    infra = load_poc_infrastructure(caps={"c5.large": 1})
    vmt = infra.vm_types[0]
    from scheduler.job import Operator
    op, op2 = Operator("a"), Operator("b")
    p = ProfiledPredictor({("a", "c5.large"): distributions.EmpiricalDistribution([1.0, 3.0])},
                          read_models={"c5.large": TransferModel(0.1, 100.0)},
                          write_models={"c5.large": TransferModel(0.2, 50.0, [1.0, 1.0])},
                          op_output_mb={"a": 100.0}, per_task_overhead_s=0.5, vm_startup_time=10)
    assert p.exec_time(op, None, vmt) == 2.5
    assert p.exec_time(op, None, vmt, first_on_the_machine=True) == 12.5
    assert p.get_exec_time_distribution(op, None, vmt, True).get_percentile(0.0) == 11.5
    assert abs(p.data_reading_time(op, op2, vmt) - 1.1) < 1e-12
    assert abs(p.get_writing_time_distribution(op, vmt).get_mean() - 2.2) < 1e-12


def test_min_billed_seconds():
    job, sol, _ = import_solution(copy.deepcopy(TWO_VMS))
    # a.x-0: lease 0..2 (1 $/s); b.x-1: 0..1 (2 $/s), from the default planned times
    assert evaluation.evaluate_cost(sol, 1, 0) == 3 * 1 + 1 * 2
    assert evaluation.evaluate_cost(sol, 1, 60) == 60 * 1 + 60 * 2


def test_remote_read_model():
    import track_b
    cal = {"latency_s": 0.1, "throughput_MBs": 400.0, "residual_factors": [0.9, 1.1]}
    assert track_b.read_model(cal).throughput_MBs == 400.0
    rr = {"s_per_mib": 0.005, "samples": [[450.0, 1.2, 2.3], [450.0, 1.4, 2.5]]}
    m = track_b.read_model(cal, rr)
    assert abs(1 / m.throughput_MBs - (1 / 400 + 0.005)) < 1e-12
    # the residuals reproduce the observed read + extra at the observed size
    assert np.allclose(np.sort(m.residual_factors * (0.1 + 450 / m.throughput_MBs)), [3.5, 3.9])
    # a small input pays essentially the calibration's latency
    assert m.mean_time(0.01) < 0.15


def test_remote_profiling_layout():
    import subprocess
    import tempfile
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "runner"))
    import track_b_workflow as W
    from eposs_runner import plan as P
    cons = set(W.TRAIN + ["refit"] + W.INFER)
    with tempfile.TemporaryDirectory() as d:
        seen = set()
        for flip in (0, 1):
            out = Path(d) / f"p{flip}.json"
            subprocess.run([sys.executable, str(root / "profiling" / "track_b_measure_plan.py"),
                            "c5.large:3:1", "c7i.2xlarge:2:3", "--sampled", "--remote",
                            "--flip", str(flip), "-o", str(out)], check=True,
                           capture_output=True)
            raw = json.loads(out.read_text())
            plan = P.parse(raw)
            assert len(P.execution_order(plan)) == len(plan.tasks)  # no deadlock
            vm = {t: v["id"] for v in raw["vms"] for t in v["tasks"]}
            for tid in raw["tasks"]:
                pre, b = tid.split("_", 1)
                if b in cons:
                    seen.add((vm[tid].split("-")[0], W.task_class(b),
                              vm[tid] != vm[f"{pre}_assemble"]))
                elif b != "ingest":
                    assert vm[tid] == vm[f"{pre}_ingest"]
        # every consumer class has local and remote samples on every type
        for t in ("c5.large", "c7i.2xlarge"):
            for c in {W.task_class(x) for x in cons}:
                assert (t, c, True) in seen and (t, c, False) in seen, (t, c)


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_")]
    for name, fn in tests:
        fn()
        print(f"ok  {name}")
    print(f"{len(tests)} passed")
