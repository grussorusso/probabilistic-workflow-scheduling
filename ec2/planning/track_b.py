"""Track B: schedule the ML pipeline with the fitted profiles; write plan.json.

  ENV=../probabilistic-workflow-scheduling/env/bin/python   # in the scheduler repo's ec2/: ../env/bin/python
  $ENV planning/track_b.py --profile profiling/profile_b3t.json \\
      --calibration profiling/calibration.json --algorithm EPOSS --deadline 270 [-o plans/X.json]
  $ENV planning/track_b.py ... --sweep 240,270,300 [-o analysis/out/trackB5-sweep]

Workload: planning/track_b_workflow.py (20 tasks; per run, every training
task draws n_trials ~ 1 + NegBinomial and an HPO seed). Profile of task v
on type j (profiling/fit_track_b.py): t = (a_cj + b_cj * n) * r, n drawn
from the workflow's n_trials distribution (training classes only), r
bootstrapped from the residual factors, plus the per-task overhead; built
by Monte Carlo as an EmpiricalDistribution per (task, type). S3 transfers
and the per-task overhead come from the Track A calibration.

If the profile has a remote_read section (profiling with
remote inputs), reading a remote input on type j also pays the flush of
the downloaded file (fit_track_b.py): the read model's throughput becomes
1 / (1 / throughput + s_per_mib_j), and its residual factors are those of
the profiled remote reads (observed read + extra over that model), so the
cost falls on cross-VM edges only, in proportion to their size.

EPOSS's own Monte Carlo stops on the relative error of the mean makespan
(--mc-rel-error); its default here (0.005, a few thousand runs) is tighter
than Track A's 0.05, which stopped at 100 runs and accepted a plan with an
independent p_hat of 0.86 at d = 240 s in a preliminary check.

The plan's meta mirrors Track A's (track_a.py), with the profile's id and
hash instead of the work model. --sweep schedules all four algorithms at
each deadline and writes sweep.json and sweep.md instead of a plan.
"""
import argparse
import contextlib
import hashlib
import io
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import track_a  # noqa: E402  (fixes PYTHONHASHSEED by re-executing)
import schedrepo  # noqa: E402
import track_b_workflow as W  # noqa: E402

import numpy as np  # noqa: E402

from scheduler import algorithms, distributions  # noqa: E402
from scheduler.plan_export import export_solution  # noqa: E402
from scheduler.prediction import ProfiledPredictor  # noqa: E402
from scheduler_evaluation.poc import POC_CAPS, load_poc_infrastructure  # noqa: E402

ALGS = ["EPOSS", "MOHEFT", "HEFT", "GreedyCost"]


def n_trials_draw(rng, mean, scv, size):
    """1 + NegBinomial with the total's mean and SCV (as plan.draw)."""
    mu, var = mean - 1, scv * mean * mean
    p = mu / var
    r = mu * p / (1 - p)
    return 1 + rng.poisson(rng.gamma(r, (1 - p) / p, size))


def n_eff(cp, n_trials):
    """Trials weighted by their cost (two-phase profiles, fit_track_b --tpe-startup):
    the sampler's first tpe_startup trials count 1, later ones k_tpe each.
    Without k_tpe in the entry, n_trials itself."""
    k = cp.get("k_tpe")
    if k is None:
        return n_trials
    s = cp["tpe_startup"]
    n = np.asarray(n_trials, float)
    return np.minimum(n, s) + k * np.maximum(n - s, 0)


def exec_samples(cp, rng, n, cfg):
    """Monte Carlo sample of a class's exec time on one type (cp: profile entry)."""
    res = np.asarray(cp["residual_factors"])
    base = np.full(n, cp["a_s"])
    if cp["b_s_per_trial"] > 0:
        k = n_trials_draw(rng, cfg["n_trials_mean"], cfg["n_trials_scv"], n)
        base = base + cp["b_s_per_trial"] * n_eff(cp, k)
    return base * res[rng.integers(0, len(res), n)]


def exec_model(cp, n_trials):
    """The profile's model for an execution with n_trials drawn (no residual)."""
    return cp["a_s"] + cp["b_s_per_trial"] * float(n_eff(cp, n_trials or 0))


def read_model(cal_read, rr=None):
    """The read model of one type: the calibration's, or with the remote-read
    extra of the profile (rr: its remote_read entry for the type)."""
    if rr is None:
        return track_a.transfer(cal_read)
    lat = cal_read["latency_s"]
    thr = 1.0 / (1.0 / cal_read["throughput_MBs"] + rr["s_per_mib"])
    smp = np.asarray(rr["samples"], float)
    res = (smp[:, 1] + smp[:, 2]) / (lat + smp[:, 0] / thr)
    return track_a.TransferModel(lat, thr, res)


def read_models(prof, cal, types):
    rr = prof.get("remote_read")
    if rr is not None and set(types) - set(rr):
        raise SystemExit(f"profile's remote_read lacks {sorted(set(types) - set(rr))}")
    return {t: read_model(cal["types"][t]["read"], rr[t] if rr else None) for t in types}


def build_predictor(prof, cal, types, cfg, n, seed):
    rng = np.random.default_rng(seed)
    exec_d, out_mb = {}, {}
    for tid in W.TASK_IDS:
        per = prof["classes"][W.task_class(tid)]
        for t in types:
            if t not in per:
                raise SystemExit(f"profile has no {W.task_class(tid)} on {t}")
            exec_d[(tid, t)] = distributions.EmpiricalDistribution(
                exec_samples(per[t], rng, n, cfg))
        out_mb[tid] = float(np.median([per[t]["output_mb"] for t in types]))
    return ProfiledPredictor(
        exec_d, read_models=read_models(prof, cal, types),
        write_models={t: track_a.transfer(cal["types"][t]["write"]) for t in types},
        op_output_mb=out_mb, per_task_overhead_s=cal.get("per_task_overhead_s", 0.0),
        vm_startup_time=0.0), out_mb


def options(a):
    return SimpleNamespace(moheft_k=a.K, percentile_epsilon=a.epsilon, percentile_margin=0.0,
                           accurate_mc=True, prob_return_frontier=False,
                           mc_stopping_rel_error=a.mc_rel_error,
                           eposs_billing_period_sec=track_a.BILLING["period_s"],
                           eposs_min_billed_sec=track_a.BILLING["min_s"])


def schedule(infra, job, predictor, alg, d, a, quiet=True):
    t0 = time.time()
    out = io.StringIO()
    with contextlib.redirect_stdout(out) if quiet else contextlib.nullcontext():
        sol = algorithms.Scheduler(infra).schedule(job, predictor, d, percentile=a.pT,
                                                   algorithm=alg, other_opts=options(a))
    return sol, time.time() - t0


def sweep(a, infra, job, predictor):
    rows = []
    for d in [float(x) for x in a.sweep.split(",")]:
        row = {"deadline_s": d}
        for alg in ALGS:
            sol, st = schedule(infra, job, predictor, alg, d, a)
            if sol is None:
                row[alg] = None
                continue
            p = track_a.predict(job, predictor, sol, d, a.mc_runs, a.mc_seed)
            row[alg] = {"p_hat": p["p_hat"], "E_C": p["mean_cost_usd"],
                        "mean_makespan_s": p["mean_makespan_s"],
                        "P90_s": p["makespan_quantiles_s"]["90"], "scheduling_s": st,
                        "vms": sorted(f"{vm[0].name}-{vm[1]}" for vm, es
                                      in sol.vm_schedule.items() if es)}
        e, m, h = row.get("EPOSS"), row.get("MOHEFT"), row.get("HEFT")
        row["criteria"] = {"eposs_feasible": bool(e and e["p_hat"] >= a.pT - 0.01),
                           "moheft_0.5-0.8": bool(m and 0.5 <= m["p_hat"] <= 0.8),
                           "heft_20pct_dearer": bool(e and h and h["E_C"] >= 1.2 * e["E_C"])}
        rows.append(row)
        print(json.dumps({k: (v if not isinstance(v, dict) or "p_hat" not in v else
                              {x: v[x] for x in ("p_hat", "E_C", "mean_makespan_s")})
                          for k, v in row.items()}), flush=True)
    L = ["| d (s) | " + " | ".join(f"{x} p̂ / E[C] / mean mk / VMs" for x in ALGS)
         + " | criteria |", "|---|" + "---|" * (len(ALGS) + 1)]
    for row in rows:
        cells = ["–" if not row[x] else
                 f"{row[x]['p_hat']:.3f} / ${row[x]['E_C']:.4f} / "
                 f"{row[x]['mean_makespan_s']:.0f} s / {len(row[x]['vms'])}" for x in ALGS]
        ok = [k for k, v in row["criteria"].items() if v]
        L.append(f"| {row['deadline_s']:g} | " + " | ".join(cells) + " | "
                 + ("**all**" if len(ok) == 3 else ", ".join(ok) or "none") + " |")
    out = Path(a.out or "analysis/out/trackB-sweep")
    out.mkdir(parents=True, exist_ok=True)
    (out / "sweep.json").write_text(json.dumps({"args": vars(a), "rows": rows}, indent=1) + "\n")
    (out / "sweep.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", required=True)
    ap.add_argument("--calibration", required=True, help="Track A calibration (transfers)")
    ap.add_argument("--algorithm", default="EPOSS", choices=ALGS + ["ICPCP"])
    ap.add_argument("--deadline", type=float)
    ap.add_argument("--sweep", help="comma-separated deadlines: all algorithms, no plan")
    ap.add_argument("--pT", type=float, default=0.9)
    ap.add_argument("--types", help="comma-separated subset of Theta (default: all 4)")
    ap.add_argument("--K", type=int, default=10)
    ap.add_argument("--epsilon", type=float, default=0.02)
    ap.add_argument("--mc-rel-error", type=float, default=0.005)
    ap.add_argument("--cfg", help="JSON overrides of track_b_workflow.DEFAULTS")
    ap.add_argument("--profile-samples", type=int, default=20000)
    ap.add_argument("--profile-seed", type=int, default=11)
    ap.add_argument("--mc-runs", type=int, default=10000)
    ap.add_argument("--mc-seed", type=int, default=4123)
    ap.add_argument("--name")
    ap.add_argument("-o", "--out")
    a = ap.parse_args()
    if (a.deadline is None) == (a.sweep is None):
        raise SystemExit("give --deadline or --sweep")

    prof_bytes, cal_bytes = Path(a.profile).read_bytes(), Path(a.calibration).read_bytes()
    prof, cal = json.loads(prof_bytes), json.loads(cal_bytes)
    cfg = {**W.DEFAULTS, **(json.loads(a.cfg) if a.cfg else {})}
    caps = dict(POC_CAPS)
    if a.types:
        caps = {t: caps[t] for t in a.types.split(",")}
    types = sorted(caps)
    infra = load_poc_infrastructure(caps=caps)
    job1, _ = W.job()
    job = job1.to_multidataset_job(1)
    predictor, out_mb = build_predictor(prof, cal, types, cfg, a.profile_samples, a.profile_seed)
    if a.sweep:
        return sweep(a, infra, job, predictor)

    sol, sched_time = schedule(infra, job, predictor, a.algorithm, a.deadline, a)
    if sol is None:
        raise SystemExit(f"{a.algorithm}: no solution for deadline {a.deadline}")
    exported = export_solution(job, sol)
    pred = track_a.predict(job, predictor, sol, a.deadline, a.mc_runs, a.mc_seed)

    base = W.tasks(cfg)
    tasks = {}
    for tid, spec in exported["tasks"].items():
        if sorted(spec["deps"]) != sorted(base[tid]["deps"]):
            raise SystemExit(f"{tid}: deps differ from the workflow's")
        tasks[tid] = {k: v for k, v in base[tid].items()}
    name = a.name or f"trackB-{a.algorithm}-d{a.deadline:g}"
    plan = {
        "format": "eposs-plan/1",
        "name": name,
        "vm_types": {t: schedrepo.machines()[t] for t in sorted(exported["vm_types"])},
        "defaults": {"image": "mltask", "timeout_s": 1800},
        "tasks": tasks,
        "vms": exported["vms"],
        "deadline_s": a.deadline,
        "billing": track_a.BILLING,
        "meta": {
            "track": "B", "workflow": "ml-higgs(20)", "algorithm": a.algorithm,
            "parameters": {"K": a.K, "epsilon": a.epsilon, "mc_stopping_rel_error": a.mc_rel_error,
                           "accurate_mc": True},
            "p_T": a.pT, "deadline_s": a.deadline,
            "theta": {t: schedrepo.machines()[t] for t in types}, "caps": caps,
            "python_hash_seed": int(track_a.HASH_SEED),
            "scheduler_commit": schedrepo.git_rev(),
            "runner_commit": schedrepo.git_rev(schedrepo.ROOT),
            "calibration_id": cal.get("id"),
            "calibration_sha256": hashlib.sha256(cal_bytes).hexdigest(),
            "profile_id": prof.get("id"),
            "profile_sha256": hashlib.sha256(prof_bytes).hexdigest(),
            "workload": {"cfg": cfg, "output_mb": out_mb},
            "profile": {"samples": a.profile_samples, "seed": a.profile_seed,
                        "per_task_overhead_s": cal.get("per_task_overhead_s", 0.0)},
            "scheduling_time_s": sched_time,
            "planned_makespan_s": float(sol.makespan()),
            "predictions": pred,
        },
    }
    out = Path(a.out or f"plans/{name}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(plan, indent=1) + "\n")
    q = pred["makespan_quantiles_s"]
    print(f"{name}: {len(plan['vms'])} VMs ({', '.join(v['id'] for v in plan['vms'])})")
    print(f"  predicted p_hat {pred['p_hat']:.3f} (p_T {a.pT}), E[C] ${pred['mean_cost_usd']:.4f}, "
          f"makespan mean {pred['mean_makespan_s']:.1f} s, P50 {q['50']:.1f}, P90 {q['90']:.1f}; "
          f"scheduling {sched_time:.1f} s -> {out}")


if __name__ == "__main__":
    main()
