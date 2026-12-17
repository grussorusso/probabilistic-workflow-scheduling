"""Track B measurement and profiling plans.

  python3 profiling/track_b_measure_plan.py TYPE[:VMS[:COPIES]] ... \\
      [--dataset URI] [--n-trials 8 | --sampled] [--copies 2] [--seed 1] -o plans/X.json

One plan for the given types: on each type, VMS VMs (<type>-0, -1, ...;
default `--copies` VMs) each run COPIES (default 1) full, independent copies
of the pipeline one after the other (task ids prefixed "<type head>v<vm>c<copy>_",
e.g. "c5v0c1_train_hgb_0"). Fixed-size tasks give one sample per copy.

- Default (fixed-n_trials measurements): every training task at the same fixed
  n_trials and an HPO seed of its own; training tasks log every trial's
  duration.
- `--sampled` (profiling): training tasks keep the workflow's
  sample specs, so every run draws n_trials ~ 1 + NegBinomial and HPO seeds
  anew; repeated runs (campaign blocks, which restart the VMs and so
  usually change hosts) give whole-task samples at the n_trials the
  campaign will see.
- `--remote` (with `--sampled`): the VMs of a
  type form a ring; copy c of VM v runs its prefix (ingest .. assemble),
  select and report on v, and its assemble consumers (training, refit,
  infer) alternately on v and on the next VM of the ring (local or remote
  assemble input, by the parity of consumer index + c + `--flip`). All
  copies of a round share the pattern, so every VM runs one full set of
  consumers per round; rounds, and plans made with --flip 0 and 1,
  alternate it, so each class gets samples with both, for the exec
  profile and the remote-read model (fit_track_b.py). Each VM's tasks
  follow one global topological order (round by round), so the plan
  cannot deadlock.
"""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "planning"))
import track_b_workflow as W  # noqa: E402
import schedrepo  # noqa: E402

# Tasks that read the 450 MiB assemble output.
CONSUMERS = W.TRAIN + ["refit"] + W.INFER

MACHINES = schedrepo.SCHED_REPO / "data" / "machines_poc.csv"


def vm_types(types):
    import csv
    out = {}
    with open(MACHINES) as f:
        for r in csv.DictReader(f):
            if r["type"] in types:
                out[r["type"]] = {"price_per_hour": float(r["price"]), "vcpus": int(r["cores"])}
    missing = set(types) - set(out)
    if missing:
        raise SystemExit(f"unknown types {missing} (not in {MACHINES})")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("types", nargs="+")
    ap.add_argument("--dataset", default=W.DEFAULTS["dataset"])
    ap.add_argument("--sha256", default=W.DEFAULTS["dataset_sha256"])
    ap.add_argument("--n-trials", type=int, default=8)
    ap.add_argument("--sampled", action="store_true",
                    help="training tasks draw n_trials and HPO seeds per run")
    ap.add_argument("--remote", action="store_true",
                    help="half the assemble consumers run on the next VM of the type")
    ap.add_argument("--flip", type=int, default=0, choices=[0, 1],
                    help="with --remote: swap which consumers run remotely")
    ap.add_argument("--copies", type=int, default=2)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--cfg", help="JSON overrides of track_b_workflow.DEFAULTS")
    ap.add_argument("--name", default="measureB")
    ap.add_argument("-o", "--out", required=True)
    a = ap.parse_args()
    types = [x.split(":")[0] for x in a.types]

    cfg = {**W.DEFAULTS, "dataset": a.dataset, "dataset_sha256": a.sha256,
           **(json.loads(a.cfg) if a.cfg else {})}
    base = W.tasks(cfg)
    rng = random.Random(a.seed)
    tasks, vms, layout = {}, [], {}
    for spec_t in a.types:
        t, *rest = spec_t.split(":")
        n_vms = int(rest[0]) if rest else a.copies
        copies = int(rest[1]) if len(rest) > 1 else 1
        if a.remote and n_vms < 2:
            raise SystemExit(f"--remote needs at least 2 VMs of {t}")
        layout[t] = {"vms": n_vms, "copies_per_vm": copies}
        # (round, phase, vm, position) -> task: the global order
        placed = []
        for v in range(n_vms):
            for c in range(copies):
                pre = f"{t.split('.')[0]}v{v}c{c}_"
                for tid in W.TASK_IDS:
                    spec = dict(base[tid])
                    spec["deps"] = [pre + d for d in spec["deps"]]
                    if tid in W.TRAIN and not a.sampled:
                        fam, shard = tid.split("_")[1], int(tid.split("_")[2])
                        spec = {"deps": spec["deps"],
                                "args": W.train_args(fam, shard, cfg, a.n_trials,
                                                     rng.randrange(2**31))}
                    tasks[pre + tid] = spec
                    host, phase = v, W.TASK_IDS.index(tid)
                    if a.remote and tid in CONSUMERS and (CONSUMERS.index(tid) + c + a.flip) % 2:
                        host = (v + 1) % n_vms
                    placed.append(((c, phase, v), host, pre + tid))
        placed.sort(key=lambda x: x[0])
        for v in range(n_vms):
            order = [tid for _, h, tid in placed if h == v]
            vms.append({"id": f"{t}-{v}", "type": t, "tasks": order})
    plan = {"format": "eposs-plan/1", "name": a.name, "vm_types": vm_types(types),
            "defaults": {"image": "mltask", "timeout_s": 3600}, "tasks": tasks, "vms": vms,
            "billing": {"period_s": 1, "min_s": 60},
            "meta": {"track": "B", "kind": "profiling" if a.sampled else "measurement",
                     "n_trials": "sampled" if a.sampled else a.n_trials,
                     "remote_consumers": a.remote, **({"flip": a.flip} if a.remote else {}),
                     "layout": layout, "seed": a.seed, "cfg": cfg}}
    Path(a.out).write_text(json.dumps(plan, indent=1) + "\n")
    print(f"{a.out}: {len(tasks)} tasks on {len(vms)} VMs")


if __name__ == "__main__":
    main()
