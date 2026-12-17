"""Generate the Track A calibration plan for one VM type.

  python3 profiling/calibration_plan.py c5.large [--vms 2] [--reps 3] [-o FILE]

The plan runs on --vms instances of the type (default 2: <type>-0, <type>-1,
different hosts) and contains:

- compute tasks: synthtask with serial fraction 0 and 1, at --levels work
  units, --reps times each, with output sizes cycling over --outputs MiB.
  They give, per type, the time per unit of serial and of parallel work, the
  time per MiB of output and a constant (container start and so on), plus
  the residual noise (fit_calibration.py);
- transfer pairs: a producer with output size in --sizes MiB on one VM and a
  consumer on the other, so the producer uploads and the consumer downloads.
  Directions alternate. They give the S3 write and read models.

Tasks are shuffled (fixed seed) within each VM, so drift over time does not
line up with one factor. Stdlib only: run with any Python 3.
"""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "planning"))
import schedrepo  # noqa: E402


def floats(s):
    return [float(x) for x in s.split(",") if x]


def fmt(x):
    return f"{x:g}"


def build(vm_type, n_vms=2, reps=3, levels=(5, 15, 40), outputs=(0, 50, 200),
          sizes=(1, 10, 50, 250), transfer_reps=2, seed=1):
    types = schedrepo.machines()
    if vm_type not in types:
        raise SystemExit(f"unknown type {vm_type}; known: {sorted(types)}")
    vms = [f"{vm_type}-{i}" for i in range(n_vms)]
    tasks, order = {}, {v: [] for v in vms}
    rng = random.Random(seed)

    def add(tid, vm, work, serial, out_mb, deps=()):
        tasks[tid] = {"deps": list(deps),
                      "args": ["--work", fmt(work), "--serial-fraction", fmt(serial),
                               "--output-mb", fmt(out_mb)]}
        order[vm].append(tid)

    k = 0
    computes = []
    for s in (0, 1):
        for li, w in enumerate(levels):
            for r in range(reps):
                computes.append((s, w, outputs[(r + li) % len(outputs)], r))
    rng.shuffle(computes)
    for s, w, out, r in computes:
        add(f"c-s{s}-w{fmt(w)}-o{fmt(out)}-r{r}", vms[k % n_vms], w, s, out)
        k += 1
    for v in vms:
        rng.shuffle(order[v])

    if n_vms >= 2:
        producers, consumers = {v: [] for v in vms}, {v: [] for v in vms}
        j = 0
        for size in sizes:
            for r in range(transfer_reps):
                a, b = vms[j % 2], vms[(j + 1) % 2]
                p, c = f"p-m{fmt(size)}-r{r}", f"q-m{fmt(size)}-r{r}"
                tasks[p] = {"deps": [], "args": ["--work", "0.05", "--serial-fraction", "1",
                                                 "--output-mb", fmt(size)]}
                tasks[c] = {"deps": [p], "args": ["--work", "0.05", "--serial-fraction", "1",
                                                  "--output-mb", "0"]}
                producers[a].append(p)
                consumers[b].append(c)
                j += 1
        # Producers before consumers on every VM: no cross-VM deadlock.
        for v in vms:
            order[v] += producers[v] + consumers[v]

    return {
        "format": "eposs-plan/1",
        "name": f"calib-{vm_type}",
        "meta": {"kind": "calibration", "track": "A", "vm_type": vm_type,
                 "design": {"reps": reps, "levels": list(levels), "outputs": list(outputs),
                            "sizes": list(sizes), "transfer_reps": transfer_reps,
                            "seed": seed}},
        "vm_types": {vm_type: types[vm_type]},
        "defaults": {"image": "synthtask", "timeout_s": 900},
        "tasks": tasks,
        "vms": [{"id": v, "type": vm_type, "tasks": order[v]} for v in vms],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("vm_type")
    ap.add_argument("--vms", type=int, default=2)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--levels", type=floats, default=[5, 15, 40], help="work units")
    ap.add_argument("--outputs", type=floats, default=[0, 50, 200], help="MiB")
    ap.add_argument("--sizes", type=floats, default=[1, 10, 50, 250], help="transfer MiB")
    ap.add_argument("--transfer-reps", type=int, default=2)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("-o", "--out")
    a = ap.parse_args()
    plan = build(a.vm_type, a.vms, a.reps, a.levels, a.outputs, a.sizes, a.transfer_reps, a.seed)
    text = json.dumps(plan, indent=1) + "\n"
    if a.out:
        Path(a.out).write_text(text)
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
