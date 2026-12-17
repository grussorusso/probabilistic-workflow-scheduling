"""Which part of the task times moves the Track B makespans (offline).

  ENV=../probabilistic-workflow-scheduling/env/bin/python   # in the scheduler repo's ec2/: ../env/bin/python
  $ENV analysis/track_b_components.py RUN_DIR... --profile profiling/profile_b3t.json \\
      --calibration profiling/calibration.json -o OUT.json

For profiles with a remote_read section. Every run's makespan
is rebuilt from its plan (VM task order and deps, as in the simulator: a
task's read is the max over its remote inputs, its write counts if some
successor is remote) with each component of each task either observed or
drawn from the planner's model at the n_trials actually drawn:

- exec: the local-execution time (exec_s minus the remote-input extra,
  fit_track_b.remote_extra_s) against (a + b n) r, with n the cost-weighted
  trials (track_b.n_eff) for two-phase profiles;
- read: read_s plus the extra against the read model (track_b.read_model);
- write: write_s against the calibration's write model.

"all model" is the planner's prediction given the drawn n_trials; swapping
one component at a time to "observed" shows which one the makespans depend
on. Also reports, per component and VM type, the observed total over the
model mean.
"""
import argparse
import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "planning"))
sys.path.insert(0, str(ROOT / "profiling"))
sys.path.insert(0, str(ROOT / "analysis"))
import track_a  # noqa: E402
import track_b  # noqa: E402
import track_b_workflow as W  # noqa: E402
import fit_track_b  # noqa: E402
from track_b_gap import makespans  # noqa: E402

COMPONENTS = ("exec", "read", "write")


def draws(model, size_mb, rng, n):
    base = model.latency_s + size_mb / model.throughput_MBs
    r = model.residual_factors
    return base * (r[rng.integers(0, len(r), n)] if r is not None else 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--profile", required=True)
    ap.add_argument("--calibration", required=True)
    ap.add_argument("--mc", type=int, default=4000)
    ap.add_argument("-o", "--out", required=True)
    a = ap.parse_args()
    prof = json.loads(Path(a.profile).read_text())
    cal = json.loads(Path(a.calibration).read_text())
    if "remote_read" not in prof:
        raise SystemExit("the profile has no remote_read section")
    base = prof["local_overhead_s"]
    rmod = {t: track_b.read_model(cal["types"][t]["read"], prof["remote_read"][t])
            for t in prof["remote_read"]}
    wmod = {t: track_a.transfer(cal["types"][t]["write"]) for t in prof["remote_read"]}
    rng = np.random.default_rng(7)
    res = defaultdict(lambda: defaultdict(list))
    ratio = defaultdict(lambda: [0.0, 0.0])
    for d in map(Path, a.runs):
        plan = json.loads((d / "plan.json").read_text())
        s = json.loads((d / "summary.json").read_text())
        alg, dl = plan["meta"]["algorithm"], plan["deadline_s"]
        out_mb = plan["meta"]["workload"]["output_mb"]
        typ = {v["id"]: v["type"] for v in plan["vms"]}
        totals = fit_track_b.proc_totals(d)
        obs, mod = {c: {} for c in COMPONENTS}, {c: {} for c in COMPONENTS}
        for tid, t in s["tasks"].items():
            vt = typ[t["vm"]]
            cp = prof["classes"][W.task_class(tid)][vt]
            n = (t.get("sampled") or {}).get("n_trials", 0)
            remote = t.get("remote_inputs", [])
            extra = (fit_track_b.remote_extra_s(t["d"]["exec_s"], totals.get(tid), base.get(vt))
                     if "assemble" in remote else 0.0)
            r = np.asarray(cp["residual_factors"])
            obs["exec"][tid] = t["d"]["exec_s"] - extra
            mod["exec"][tid] = track_b.exec_model(cp, n) * r[
                rng.integers(0, len(r), a.mc)]
            obs["read"][tid] = t["d"]["read_s"] + extra
            mod["read"][tid] = (np.max([draws(rmod[vt], out_mb[p], rng, a.mc) for p in remote],
                                       axis=0) if remote else 0.0)
            obs["write"][tid] = t["d"]["write_s"] if t.get("uploaded") else 0.0
            mod["write"][tid] = (draws(wmod[vt], out_mb[tid], rng, a.mc)
                                 if t.get("uploaded") else 0.0)
            for c in COMPONENTS:
                ratio[(c, vt)][0] += obs[c][tid]
                ratio[(c, vt)][1] += float(np.mean(mod[c][tid]))
        for k in range(len(COMPONENTS) + 1):
            for keep in itertools.combinations(COMPONENTS, k):
                dur = {tid: sum(np.full(a.mc, obs[c][tid]) if c in keep else
                                np.broadcast_to(mod[c][tid], (a.mc,)) for c in COMPONENTS)
                       for tid in s["tasks"]}
                m = makespans(plan, dur)
                name = "observed " + "+".join(keep) if keep else "all model"
                res[alg][name].append((float(np.mean(m <= dl)), float(m.mean())))
        res[alg]["real"].append((float(s["makespan_s"] <= dl), s["makespan_s"]))
    out = {"cases": {alg: {k: {"p_hit": float(np.mean([x[0] for x in v])),
                               "mean_makespan_s": float(np.mean([x[1] for x in v])),
                               "runs": len(v)} for k, v in c.items()}
                     for alg, c in res.items()},
           "observed_over_model": {f"{c} {t}": o / m if m else None
                                   for (c, t), (o, m) in sorted(ratio.items())}}
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    for alg, c in out["cases"].items():
        for k, v in c.items():
            print(f"{alg:7} {k:28} p_hit {v['p_hit']:.3f} mean {v['mean_makespan_s']:.0f}")
    for k, v in out["observed_over_model"].items():
        if v is not None:
            print(f"{k:24} observed / model mean {v:.3f}")


if __name__ == "__main__":
    main()
