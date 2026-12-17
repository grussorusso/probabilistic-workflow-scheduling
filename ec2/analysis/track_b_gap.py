"""Makespans rebuilt from per-task times on the ML pipeline (offline).

  python3 analysis/track_b_gap.py RUN_DIR... --profile profiling/profile_b3t.json -o OUT.json

Rebuilds every run's makespan from its plan (VM task order and deps) and its
observed per-task times (read + exec + write), replacing groups of tasks'
exec times by draws of the profile model (a + b * n) * r at the n_trials
actually drawn. "n resampled" draws n_trials afresh too: that is the
planner's prediction, up to the observed transfers. makespans() is also
used by track_b_components.py.

REMOTE_EXTRA_S is the excess of (exec time - the task's own total) for tasks
that downloaded the 450 MiB assemble output (3.1 s) over tasks with local
inputs (0.45 s), for profiles without a remote_read section. Its effect is
shown both ways: added to the model, and removed from the observed.
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "planning"))
import track_b_workflow as W  # noqa: E402

POST = {"refit", "infer"}
REMOTE_EXTRA_S = 2.65


def group(tid):
    c = W.task_class(tid)
    return "train" if tid in W.TRAIN else "post" if c in POST else "other"


def order(plan):
    prev, pos = {}, {v["id"]: 0 for v in plan["vms"]}
    for v in plan["vms"]:
        for a, b in zip(v["tasks"], v["tasks"][1:]):
            prev[b] = a
    done, out = set(), []
    while len(out) < len(plan["tasks"]):
        for v in plan["vms"]:
            p = pos[v["id"]]
            while p < len(v["tasks"]) and set(plan["tasks"][v["tasks"][p]]["deps"]) <= done:
                out.append(v["tasks"][p]); done.add(v["tasks"][p]); p += 1
            pos[v["id"]] = p
    return out, prev


def makespans(plan, dur):
    out, prev = order(plan)
    end = {}
    for t in out:
        preds = list(plan["tasks"][t]["deps"]) + ([prev[t]] if t in prev else [])
        end[t] = dur[t] + (np.max([end[p] for p in preds], axis=0) if preds else 0.0)
    return np.max(list(end.values()), axis=0)


def n_draw(rng, cfg, size):
    mean, scv = cfg["n_trials_mean"], cfg["n_trials_scv"]
    mu, var = mean - 1, scv * mean * mean
    p = mu / var
    r = mu * p / (1 - p)
    return 1 + rng.poisson(rng.gamma(r, (1 - p) / p, size))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--profile", required=True)
    ap.add_argument("--mc", type=int, default=4000)
    ap.add_argument("-o", "--out", required=True)
    a = ap.parse_args()
    prof = json.loads(Path(a.profile).read_text())["classes"]
    rng = np.random.default_rng(7)
    res = defaultdict(lambda: defaultdict(list))
    winners = defaultdict(Counter)
    for d in map(Path, a.runs):
        plan = json.loads((d / "plan.json").read_text())
        s = json.loads((d / "summary.json").read_text())
        alg, dl, cfg = plan["meta"]["algorithm"], plan["deadline_s"], plan["meta"]["workload"]["cfg"]
        typ = {v["id"]: v["type"] for v in plan["vms"]}
        for line in (d / "events.jsonl").read_text().splitlines():
            ev = json.loads(line)
            if ev.get("kind") == "task_done" and ev.get("task_id") == "select":
                o = json.loads(ev["stdout_tail"].strip().splitlines()[-1])
                winners[alg][f"{o.get('best_family')}_{o.get('best_shard')}"] += 1
        obs, mod, fresh = {}, {}, {}
        for tid, t in s["tasks"].items():
            cp = prof[W.task_class(tid)][typ[t["vm"]]]
            io = t["d"]["read_s"] + t["d"]["write_s"]
            r = np.asarray(cp["residual_factors"])
            res_draw = r[rng.integers(0, len(r), a.mc)]
            n = (t.get("sampled") or {}).get("n_trials", 0)
            nf = n_draw(rng, cfg, a.mc) if tid in W.TRAIN else 0
            obs[tid] = np.full(a.mc, io + t["d"]["exec_s"])
            mod[tid] = io + (cp["a_s"] + cp["b_s_per_trial"] * n) * res_draw
            fresh[tid] = io + (cp["a_s"] + cp["b_s_per_trial"] * nf) * res_draw
        cases = {"observed": obs, "model, n resampled": fresh, "model at drawn n": mod}
        for name, keep in (("observed train only", {"train"}), ("observed post only", {"post"}),
                           ("observed train+post", {"train", "post"}),
                           ("observed other only", {"other"})):
            cases[name] = {k: obs[k] if group(k) in keep else mod[k] for k in obs}
        extra = {k: REMOTE_EXTRA_S * ("assemble" in s["tasks"][k].get("remote_inputs", []))
                 for k in obs}
        cases["model, n resampled, + remote extra"] = {k: fresh[k] + extra[k] for k in obs}
        cases["observed - remote extra"] = {k: obs[k] - extra[k] for k in obs}
        for name, dur in cases.items():
            m = makespans(plan, dur)
            res[alg][name].append((float(np.mean(m <= dl)), float(m.mean())))
        res[alg]["real"].append((float(s["makespan_s"] <= dl), s["makespan_s"]))
    out = {alg: {k: {"p_hit": float(np.mean([x[0] for x in v])),
                     "mean_makespan_s": float(np.mean([x[1] for x in v])), "runs": len(v)}
                 for k, v in c.items()} for alg, c in res.items()}
    out = {"cases": out, "winners": {k: dict(v) for k, v in winners.items()}}
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    for alg, c in out["cases"].items():
        for k, v in c.items():
            print(f"{alg:7} {k:22} p_hit {v['p_hit']:.3f} mean {v['mean_makespan_s']:.0f}")
    print(out["winners"])


if __name__ == "__main__":
    main()
