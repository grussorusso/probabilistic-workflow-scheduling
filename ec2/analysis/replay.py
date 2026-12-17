"""Trace replay of real runs.

  ENV=../probabilistic-workflow-scheduling/env/bin/python   # in the scheduler repo's ec2/: ../env/bin/python
  $ENV analysis/replay.py RUN_DIR [RUN_DIR...] [--tolerance 0.02]

For each run log dir (plan.json + summary.json), runs the scheduler's
simulate() with the run's observed read, exec and write times (see
scheduler/replay.py) and compares the replayed makespan with the observed
one. The difference is orchestration overhead not in the model. Writes
replay.json into each run dir. Exit code 1 if some run's relative difference
exceeds the tolerance (mode "phases").
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "planning"))
import schedrepo  # noqa: E402,F401

from scheduler.replay import replay_run  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--tolerance", type=float, default=0.02)
    a = ap.parse_args()
    ok = True
    for d in map(Path, a.runs):
        plan = json.loads((d / "plan.json").read_text())
        summary = json.loads((d / "summary.json").read_text())
        res = {m: replay_run(plan, summary, m) for m in ("phases", "agent")}
        (d / "replay.json").write_text(json.dumps(res, indent=1) + "\n")
        p, g = res["phases"], res["agent"]
        good = abs(p["rel_error"]) <= a.tolerance
        ok &= good
        worst = max(p["tasks"].items(), key=lambda kv: abs(kv[1]["end_delta_s"]))
        print(f"{summary['run_id']}: observed {p['observed_makespan_s']:.2f} s, replay "
              f"{p['replay_makespan_s']:.2f} s ({100 * p['rel_error']:+.2f}%), with agent "
              f"overheads {g['replay_makespan_s']:.2f} s ({100 * g['rel_error']:+.2f}%); "
              f"largest task end delta {worst[1]['end_delta_s']:+.2f} s ({worst[0]}) "
              f"{'OK' if good else 'FAIL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
