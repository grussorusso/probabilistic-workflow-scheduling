"""Trace replay: simulate() driven by observed task times.

Given a plan and the times observed in one real run of it (per task: input
read, compute, output write), replay() runs the scheduler's simulator with
those times instead of sampled ones. The difference between the observed
and the replayed makespan is what the model's execution semantics do not
account for (orchestration overhead: dispatch, agent bookkeeping, event
latency), since everything else is identical.

    python -m scheduler.replay PLAN.json SUMMARY.json [--mode phases|agent]

SUMMARY.json is the runner's runs/<run_id>/summary.json.
"""
import argparse
import json
import sys

from scheduler.plan_export import import_solution
from scheduler.simulation import simulate


def replay(job, sol, exec_s, read_s, write_s):
    """Simulate with given times. exec_s, read_s, write_s: {node: seconds};
    read_s is the (parallel) read time of all the node's remote inputs.
    Returns (makespan, {node: (start, end)})."""
    reading = {}
    for n in job.nodes:
        for p in job.predecessors(n):
            reading[(p, n)] = read_s.get(n, 0.0)
    makespan, actual = simulate(job, None, sol, exec_s, write_s, reading)
    if actual is None:
        raise RuntimeError("replay deadlocked: plan order inconsistent with dependencies")
    times = {}
    for vm, entries in actual.vm_schedule.items():
        for e in entries:
            times[e.task] = (e.est, e.eft)
    return makespan, times


def replay_run(plan, summary, mode="phases"):
    """Replay a runner run. mode "phases": compute = the container's exec
    time; "agent": compute = everything the agent did for the task except
    read and write (container start, work dir setup, ...)."""
    if summary.get("status") != "ok":
        raise ValueError(f"run {summary.get('run_id')} did not succeed")
    job, sol, _ = import_solution(plan)
    node = {n[0].name: n for n in job.nodes}
    tasks = summary["tasks"]
    exec_s, read_s, write_s = {}, {}, {}
    for tid, n in node.items():
        d, t = tasks[tid]["d"], tasks[tid]["t"]
        read_s[n] = d.get("read_s", 0.0)
        write_s[n] = d.get("write_s", 0.0)
        if mode == "phases":
            exec_s[n] = d["exec_s"]
        elif mode == "agent":
            exec_s[n] = d.get("total_s", t["done"] - t["received"]) - read_s[n] - write_s[n]
        else:
            raise ValueError(f"unknown mode {mode}")
    makespan, times = replay(job, sol, exec_s, read_s, write_s)
    observed = summary["makespan_s"]
    per_task = {}
    for tid, n in node.items():
        t = tasks[tid]["t"]
        start, end = times[n]
        per_task[tid] = {"replay_start": start, "replay_end": end,
                         "observed_start": t["received"], "observed_end": t["done"],
                         "end_delta_s": t["done"] - end}
    return {"run_id": summary.get("run_id"), "mode": mode,
            "observed_makespan_s": observed, "replay_makespan_s": makespan,
            "overhead_s": observed - makespan,
            "rel_error": (observed - makespan)/observed,
            "tasks": per_task}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m scheduler.replay")
    ap.add_argument("plan")
    ap.add_argument("summary")
    ap.add_argument("--mode", choices=["phases", "agent"], default="phases")
    ap.add_argument("--json", action="store_true", help="print the full result as JSON")
    a = ap.parse_args(argv)
    with open(a.plan) as f:
        plan = json.load(f)
    with open(a.summary) as f:
        summary = json.load(f)
    r = replay_run(plan, summary, a.mode)
    if a.json:
        json.dump(r, sys.stdout, indent=2)
        print()
        return
    print(f"run {r['run_id']} ({r['mode']}): observed {r['observed_makespan_s']:.3f} s, "
          f"replayed {r['replay_makespan_s']:.3f} s, overhead {r['overhead_s']:.3f} s "
          f"({100*r['rel_error']:.2f}%)")


if __name__ == "__main__":
    main()
