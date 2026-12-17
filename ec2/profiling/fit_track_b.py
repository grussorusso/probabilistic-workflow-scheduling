"""Fit the Track B profiles from profiling runs.

  python3 profiling/fit_track_b.py RUN_DIR... [--id trackB-3t] [--tpe-startup 10] -o profiling/profile_b3t.json

RUN_DIRs are runs of profiling plans (profiling/track_b_measure_plan.py
--sampled; fixed-n_trials measurement runs can be added). Every executed
task is one sample of its class (planning/track_b_workflow.task_class) on
its VM type. Per (class, type):

  t = (a + b * n_trials) * r

- training classes: a, b by relative least squares (IRLS; b >= 0, a >= 0),
  n_trials as drawn for that execution;
- other classes: b = 0, a = the mean;
- r: the empirical residual factors t_i / (a + b n_i), scaled to mean 1.

A profile sample for the planner draws n_trials from the workflow's
distribution and r from the residuals. The model keeps the whole task's
variability (the trials of a study are not i.i.d.) while using the known
n_trials distribution. Also records each class's median output size, peak
memory and the samples themselves.

Two-phase trials (--tpe-startup): the per-trial cost of
the training tasks is not constant. TPE's first trials are random, later
ones cost more for most families (fit_two_phase), and a constant b
underestimates the long studies that decide the makespan tail.

Remote assemble input: a task that downloads the 450 MiB
assemble output spends about 2.6 s more in its exec window, outside its own
process, than one with local inputs: the downloaded file is flushed to the
gp3 root volume (125 MB/s) before the container runs. That is a cost of
the cross-VM edge, so it belongs to the read model, not to the task:

- overhead = exec_s - the process's own total_s; base[type] = the median
  overhead of assemble consumers with local inputs on that type;
- for a task with remote assemble input, extra = max(0, overhead - base);
  its exec sample is exec_s - extra (the profile is of local execution);
- remote_read[type]: s_per_mib = median(extra / remote MiB read), the
  slope the planner adds to the calibration's read model (planning/track_b.py),
  with the samples and their spread.

Runs whose tasks all read local inputs have no remote samples; then the profile has no remote_read section.
"""
import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "planning"))
import track_b_workflow as W  # noqa: E402

MIB = float(1 << 20)


def base_id(tid):
    """'c5v0c1_train_hgb_0' -> 'train_hgb_0'; campaign task ids are unchanged."""
    if tid in W.TASK_IDS:
        return tid
    head, rest = tid.split("_", 1)
    return rest if rest in W.TASK_IDS else tid


def arg_value(args, flag):
    return args[args.index(flag) + 1] if flag in args else None


def last_json(text):
    for line in reversed((text or "").strip().splitlines()):
        try:
            return json.loads(line)
        except json.JSONDecodeError:
            continue
    return {}


# Classes that read the assemble output.
CONSUMER_CLASSES = {W.task_class(t) for t in W.TRAIN + ["refit"] + W.INFER}


def proc_totals(run_dir):
    """{task id: the process's own total_s} from the run's events."""
    out = {}
    ev_path = Path(run_dir) / "events.jsonl"
    if ev_path.exists():
        for line in ev_path.read_text().splitlines():
            ev = json.loads(line)
            if ev.get("kind") == "task_done" and ev.get("stdout_tail"):
                tot = last_json(ev["stdout_tail"]).get("total_s")
                if tot is not None:
                    out[ev["task_id"]] = float(tot)
    return out


def remote_extra_s(exec_s, proc_total_s, base_overhead_s):
    """The part of a remote-input task's exec window due to the remote input."""
    if proc_total_s is None or base_overhead_s is None:
        return 0.0
    return max(0.0, exec_s - proc_total_s - base_overhead_s)


def load(run_dirs):
    rows = []
    for d in map(Path, run_dirs):
        plan = json.loads((d / "plan.json").read_text())
        s = json.loads((d / "summary.json").read_text())
        vm_type = {v["id"]: v["type"] for v in plan["vms"]}
        boots = {v: a.get("started_at") for v, a in s.get("agents", {}).items()}
        out = {}
        ev_path = d / "events.jsonl"
        if ev_path.exists():
            for line in ev_path.read_text().splitlines():
                ev = json.loads(line)
                if ev.get("kind") == "task_done" and ev.get("stdout_tail"):
                    out[ev["task_id"]] = last_json(ev["stdout_tail"])
        for tid, t in s["tasks"].items():
            if t.get("status") != "done":
                continue
            b = base_id(tid)
            if b not in W.TASK_IDS:
                continue
            n = None
            if b in W.TRAIN:
                n = (t.get("sampled") or {}).get("n_trials")
                if n is None:
                    n = arg_value(plan["tasks"][tid]["args"], "--n-trials")
                n = int(float(n))
            o = out.get(tid, {})
            remote = [base_id(x) for x in t.get("remote_inputs", [])]
            rows.append({"run": s["run_id"], "task": b, "cls": W.task_class(b),
                         "type": vm_type[t["vm"]], "host": f"{t['vm']}@{boots.get(t['vm'])}",
                         "exec_s": float(t["d"]["exec_s"]), "n_trials": n,
                         "proc_total_s": o.get("total_s"),
                         "remote_assemble": "assemble" in remote, "any_remote": bool(remote),
                         "read_s": float(t["d"].get("read_s", 0.0)),
                         "read_mib": t.get("read_bytes", 0) / MIB,
                         "output_mb": t.get("output_bytes", 0) / MIB,
                         "maxrss_mb": o.get("maxrss_mb"), "winner": o.get("best_family")})
    return rows


def remote_read(rows):
    """Base overheads per type and the remote-read model (see the docstring);
    sets each row's exec_s to its local-execution equivalent."""
    base = {}
    for typ in sorted({r["type"] for r in rows}):
        loc = [r["exec_s"] - r["proc_total_s"] for r in rows
               if r["type"] == typ and r["cls"] in CONSUMER_CLASSES and not r["any_remote"]
               and r["proc_total_s"] is not None]
        if loc:
            base[typ] = float(np.median(loc))
    if base:
        # A type without local consumers (some campaign plans): the median
        # over the types that have them (they agree within 0.1 s).
        for typ in {r["type"] for r in rows} - set(base):
            base[typ] = float(np.median(list(base.values())))
    out = {}
    for typ in sorted(base):
        rem = [r for r in rows if r["type"] == typ and r["remote_assemble"]
               and r["proc_total_s"] is not None]
        if not rem:
            continue
        ex = np.array([remote_extra_s(r["exec_s"], r["proc_total_s"], base[typ]) for r in rem])
        mib = np.array([r["read_mib"] for r in rem])
        rd = np.array([r["read_s"] for r in rem])
        for r, x in zip(rem, ex):
            r["exec_s"] -= x
        k = ex / mib
        out[typ] = {"n": len(rem), "s_per_mib": float(np.median(k)),
                    "extra_s_median": float(np.median(ex)),
                    "extra_s_p05_p95": [float(np.percentile(ex, 5)), float(np.percentile(ex, 95))],
                    "read_s_median": float(np.median(rd)), "read_mib_median": float(np.median(mib)),
                    "effective_MiBs_median": float(np.median(mib / (rd + ex))),
                    "samples": [[round(float(m), 2), round(float(x), 4), round(float(e), 4)]
                                for m, x, e in zip(mib, rd, ex)],
                    "samples_columns": ["read_mib", "read_s", "extra_s"]}
    return base, out


def fit_linear(n, t, iters=20):
    """t = a + b n with a, b >= 0, by iteratively reweighted least squares.

    The noise is multiplicative (longer studies have larger errors), so the
    squares are of relative errors (weights 1 / model^2): a single long
    study does not determine the slope.
    """
    n, t = np.asarray(n, float), np.asarray(t, float)
    if len(set(n)) < 2:
        return 0.0, float(np.mean(t) / n[0])
    model = np.maximum(n * np.mean(t) / np.mean(n), 1e-9)
    a = b = 0.0
    for _ in range(iters):
        w = 1.0 / model ** 2
        mn, mt = np.average(n, weights=w), np.average(t, weights=w)
        b = np.sum(w * (n - mn) * (t - mt)) / np.sum(w * (n - mn) ** 2)
        a = mt - b * mn
        if b < 0:
            a, b = mt, 0.0
        elif a < 0:
            a, b = 0.0, np.sum(w * n * t) / np.sum(w * n * n)
        model = np.maximum(a + b * n, 1e-9)
    return float(a), float(b)


def fit(rows):
    by = defaultdict(list)
    for r in rows:
        by[(r["cls"], r["type"])].append(r)
    out = defaultdict(dict)
    for (c, typ), rs in sorted(by.items()):
        t = np.array([r["exec_s"] for r in rs])
        if rs[0]["n_trials"] is not None:
            n = np.array([r["n_trials"] for r in rs], float)
            a, b = fit_linear(n, t)
            model = a + b * n
        else:
            n = None
            a, b = float(t.mean()), 0.0
            model = np.full_like(t, a)
        # Mean-1 residuals: move their mean into the model.
        scale = float((t / model).mean())
        a, b, model = a * scale, b * scale, model * scale
        res = t / model
        out[c][typ] = {"n": len(rs), "a_s": a, "b_s_per_trial": b,
                       "residual_factors": [round(float(x), 5) for x in res],
                       "residual_cv": float(res.std() / res.mean()),
                       "exec_mean_s": float(t.mean()),
                       "samples": [{"exec_s": round(float(x), 3),
                                    **({"n_trials": int(k)} if n is not None else {})}
                                   for x, k in zip(t, n if n is not None else t)],
                       "hosts": len({r["host"] for r in rs}),
                       "output_mb": float(np.median([r["output_mb"] for r in rs])),
                       "maxrss_mb": max((r["maxrss_mb"] or 0) for r in rs)}
    return out


K_GRID = np.round(np.arange(0.5, 2.5001, 0.05), 2)


def fit_two_phase(classes, startup):
    """Refit the training classes with cost-weighted trials (--tpe-startup).

    The training tasks search with Optuna's TPESampler, whose first
    `startup` trials (n_startup_trials, 10 by default) are random; later
    trials concentrate near the best configuration, which for most families
    costs more per trial. Per training class c and VM type j:

      t = (a + b * n_eff) * r,   n_eff = min(n, startup) + k_c * max(n - startup, 0)

    k_c is shared by the VM types of a class (few executions per type pass
    the startup) and chosen on K_GRID by pooled relative least squares;
    a, b per type by fit_linear on n_eff; residuals rescaled to mean 1 as in
    fit(). Uses the same samples as fit(). Non-training classes unchanged.
    """
    for c, per in classes.items():
        if not all("n_trials" in s for o in per.values() for s in o["samples"]):
            continue
        data = {typ: (np.array([s["n_trials"] for s in o["samples"]], float),
                      np.array([s["exec_s"] for s in o["samples"]], float))
                for typ, o in per.items()}

        def refit(n, t, k):
            ne = np.minimum(n, startup) + k * np.maximum(n - startup, 0)
            a, b = fit_linear(ne, t)
            model = a + b * ne
            scale = float((t / model).mean())
            return a * scale, b * scale, t / (model * scale)

        sse = [sum(float(np.sum((refit(n, t, k)[2] - 1) ** 2)) for n, t in data.values())
               for k in K_GRID]
        k = float(K_GRID[int(np.argmin(sse))])
        for typ, (n, t) in data.items():
            a, b, res = refit(n, t, k)
            per[typ].update({"a_s": a, "b_s_per_trial": b, "k_tpe": k, "tpe_startup": startup,
                             "residual_factors": [round(float(x), 5) for x in res],
                             "residual_cv": float(res.std() / res.mean())})
    return classes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--id", default="trackB")
    ap.add_argument("--tpe-startup", type=int, default=None,
                    help="two-phase trial model (fit_two_phase) with this many startup trials")
    ap.add_argument("-o", "--out", required=True)
    a = ap.parse_args()
    rows = load(a.runs)
    if not rows:
        raise SystemExit("no task samples")
    base, rread = remote_read(rows)
    classes = fit(rows)
    if a.tpe_startup is not None:
        classes = fit_two_phase(classes, a.tpe_startup)
    missing = [(W.task_class(t)) for t in W.TASK_IDS if W.task_class(t) not in classes]
    if missing:
        raise SystemExit(f"no samples for {sorted(set(missing))}")
    winners = defaultdict(int)
    for r in rows:
        if r["task"] == "select" and r["winner"]:
            winners[r["winner"]] += 1
    prof = {"format": "eposs-trackB-profile/1", "id": a.id,
            "runs": sorted({r["run"] for r in rows}),
            "model": ("t = (a + b * n_trials) * r, r bootstrapped from residual_factors"
                      if a.tpe_startup is None else
                      f"t = (a + b * n_eff) * r, n_eff = min(n, {a.tpe_startup}) + k_tpe * "
                      f"max(n - {a.tpe_startup}, 0) (training classes), r bootstrapped "
                      "from residual_factors"),
            "select_winners": dict(winners), "classes": classes,
            **({"local_overhead_s": base, "remote_read": rread} if rread else {})}
    text = json.dumps(prof, indent=1) + "\n"
    Path(a.out).write_text(text)
    print(f"{a.out}: {len(rows)} samples, {len(classes)} classes, "
          f"sha256 {hashlib.sha256(text.encode()).hexdigest()[:12]}")
    print(f"{'class':14} {'type':12} {'n':>3} {'a':>7} {'b':>7} {'mean':>7} {'res cv':>6} hosts")
    for c, per in classes.items():
        for typ, o in per.items():
            print(f"{c:14} {typ:12} {o['n']:3d} {o['a_s']:7.1f} {o['b_s_per_trial']:7.2f} "
                  f"{o['exec_mean_s']:7.1f} {o['residual_cv']:6.2f} {o['hosts']}"
                  + (f"  k_tpe {o['k_tpe']:.2f}" if "k_tpe" in o else ""))
    for typ, o in rread.items():
        print(f"remote read {typ:12} n={o['n']:3d} extra {o['extra_s_median']:.2f} s "
              f"({o['s_per_mib'] * 1000:.2f} ms/MiB), read {o['read_s_median']:.2f} s, "
              f"effective {o['effective_MiBs_median']:.0f} MiB/s")


if __name__ == "__main__":
    main()
