"""Per-task statistics of the Track B profiling runs (table for the paper).

  ENV=../probabilistic-workflow-scheduling/env/bin/python   # in the scheduler repo's ec2/: ../env/bin/python
  $ENV analysis/track_b_task_table.py runs/profileB3-F* [--type m6i.xlarge] \\
      -o analysis/out/figures

For every task of the workflow, on one VM type: mean and standard deviation
of its observed execution time and of its output size.
Execution times are those the profile is built from (profiling/fit_track_b.py):
for a consumer of the assembled data set that ran on another VM than
assemble, the download overhead outside the task's process (about 2.5 s,
measured per execution) is removed. Training times include the variability
of the drawn trial counts. Writes trackB_tasks.{tex,md,json}.
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "planning"))
sys.path.insert(0, str(ROOT / "profiling"))
import track_b_workflow as W  # noqa: E402
import fit_track_b  # noqa: E402

LABEL = {"prep_std": "prep\\_std", "prep_fe": "prep\\_fe"}


def stats(xs):
    x = np.asarray(xs, float)
    return {"n": len(x), "mean": float(x.mean()), "sd": float(x.std(ddof=1)) if len(x) > 1 else 0.0}


def fmt_time(s):
    return f"{s['mean']:.1f} ± {s['sd']:.1f}"


def fmt_size(s):
    if s["mean"] < 0.1:
        return f"{s['mean'] * 1024:.1f} ± {s['sd'] * 1024:.1f} KiB"
    return f"{s['mean']:.1f} ± {s['sd']:.1f} MiB"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--type", default="m6i.xlarge")
    ap.add_argument("-o", "--out", required=True)
    a = ap.parse_args()
    rows = fit_track_b.load(a.runs)
    fit_track_b.remote_read(rows)  # exec_s -> local-execution equivalent
    rows = [r for r in rows if r["type"] == a.type]
    if not rows:
        raise SystemExit(f"no executions on {a.type}")
    ex, out = defaultdict(list), defaultdict(list)
    for r in rows:
        ex[r["task"]].append(r["exec_s"])
        out[r["task"]].append(r["output_mb"])
    table = {t: {"exec_s": stats(ex[t]), "output_mib": stats(out[t])} for t in W.TASK_IDS}
    o = Path(a.out)
    o.mkdir(parents=True, exist_ok=True)
    (o / "trackB_tasks.json").write_text(json.dumps(
        {"runs": sorted({r["run"] for r in rows}), "type": a.type, "tasks": table}, indent=1) + "\n")

    md = ["| Task | Execution time (s) | Output size |", "|---|---:|---:|"]
    tex = ["\\begin{tabular}{lrr}", "\\toprule",
           "Task & Execution time (s) & Output size \\\\", "\\midrule"]
    for t, v in table.items():
        cells = [fmt_time(v["exec_s"])]
        md.append(f"| {t} | " + " | ".join(cells) + f" | {fmt_size(v['output_mib'])} |")
        name = LABEL.get(t, t.replace("_", "\\_"))
        tex.append(f"{name} & " + " & ".join(c.replace("±", "$\\pm$") for c in cells)
                   + " & " + fmt_size(v["output_mib"]).replace("±", "$\\pm$")
                   .replace(" MiB", "\\,MiB").replace(" KiB", "\\,KiB") + " \\\\")
        if t in ("assemble", W.TRAIN[-1], "refit", W.INFER[-1]):
            tex.append("\\midrule")
    tex += ["\\bottomrule", "\\end{tabular}"]
    (o / "trackB_tasks.md").write_text("\n".join(md) + "\n")
    (o / "trackB_tasks.tex").write_text("\n".join(tex) + "\n")
    n = sorted({v["exec_s"]["n"] for v in table.values()})
    print(f"{o}/trackB_tasks.{{tex,md,json}}: {a.type}, {len(rows)} executions, n per task {n}")
    print("\n".join(md))


if __name__ == "__main__":
    main()
