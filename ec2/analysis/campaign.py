"""Analyses of a Track A or Track B campaign.

  ENV=../probabilistic-workflow-scheduling/env/bin/python   # in the scheduler repo's ec2/: ../env/bin/python
  $ENV analysis/campaign.py RUN_DIR... --calibration profiling/calibration.json \\
      [--simulated plans/A-GreedyCost-d660.json] -o analysis/out/trackA
  $ENV analysis/campaign.py RUN_DIR... --calibration profiling/calibration.json \\
      --profile profiling/profile_b3t.json [--simulated ...] -o analysis/out/trackB5

The track comes from the plans' meta. For Track B, "the drawn work" in 3
is the drawn n_trials and the model is the profile's a + b * n_trials
(planning/track_b.py); fixed-size tasks have b = 0.

RUN_DIRs are runner log dirs (plan.json + summary.json); runs are grouped by
the algorithm in their plan's meta, and only successful runs are analysed
(the others are listed). Writes results.json, report.md and figures (PDF and
PNG) into the output dir.

1. Guarantee: hit ratio with its 95% Clopper-Pearson interval, against p_T
   and against the plan's predicted p_hat (exact binomial test). EPOSS
   against each other algorithm: one-sided Fisher test, and an exact McNemar
   test on the runs paired by seed (run i of every algorithm draws the same
   task work).
2. Makespan distribution: PIT of each observed makespan under the plan's
   predicted ECDF (its Monte Carlo sample); KS test against uniform;
   coverage of the predicted quantiles. Observed model cost against E[C].
3. Per-task calibration: (a) PIT of each observed exec time under its
   profile distribution (work drawn from F_v, calibrated model, residual
   factors), (b) given the work actually drawn, the ratio of the observed
   exec time to the calibrated model, and its PIT under the calibration
   residual factors. By task class and by VM type. Transfers: ratio of the
   observed time to the transfer model. With a Track B profile that has a
   remote_read section, a task's remote-input extra (fit_track_b.py) moves
   from its exec time to its read time, as in the planner.
4. Overhead: trace replay of every run (observed minus replayed makespan);
   scheduling time.
5. Comparison: hit ratio against mean model cost per algorithm, observed
   (with intervals) and predicted; simulated-only plans (--simulated) as
   predicted points.
6. Independence: variance decomposition of log task slowdowns (log of 3b's
   ratio) into run, host (a VM instance between a start and a stop) and
   residual effects, with VM type as a fixed effect (crossed random effects,
   statsmodels MixedLM, REML).
"""
import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "planning"))
import schedrepo  # noqa: E402,F401
import track_a  # noqa: E402
import track_b  # noqa: E402
import track_b_workflow as W  # noqa: E402
sys.path.insert(0, str(ROOT / "profiling"))
import fit_track_b  # noqa: E402

from scheduler.replay import replay_run  # noqa: E402

MIB = float(1 << 20)
QUANTILES = [0.1, 0.25, 0.5, 0.75, 0.9, 0.95]
ORDER = ["EPOSS", "MOHEFT", "HEFT", "GreedyCost", "ICPCP"]


def cp_interval(k, n, alpha=0.05):
    lo = stats.beta.ppf(alpha / 2, k, n - k + 1) if k > 0 else 0.0
    hi = stats.beta.ppf(1 - alpha / 2, k + 1, n - k) if k < n else 1.0
    return float(lo), float(hi)


def mid_pit(sample_sorted, x):
    """P(X < x) + P(X = x)/2 under the ECDF of the (sorted) sample."""
    lo = np.searchsorted(sample_sorted, x, "left")
    hi = np.searchsorted(sample_sorted, x, "right")
    return float((lo + hi) / 2 / len(sample_sorted))


def ks_uniform(p):
    if len(p) < 2:
        return None
    r = stats.kstest(p, "uniform")
    return {"D": float(r.statistic), "p_value": float(r.pvalue)}


def load_runs(dirs):
    runs, failed = [], []
    for d in map(Path, dirs):
        if not (d / "summary.json").exists():
            continue
        plan = json.loads((d / "plan.json").read_text())
        s = json.loads((d / "summary.json").read_text())
        if s.get("status") != "ok":
            failed.append({"run_id": s.get("run_id", d.name), "error": s.get("error")})
            continue
        runs.append({"dir": d, "plan": plan, "summary": s,
                     "alg": plan["meta"]["algorithm"], "seed": s.get("seed")})
    return runs, failed


def exec_model(spec, cal_type, work):
    e = cal_type["exec"]
    s = spec["serial_fraction"]
    return (e["intercept_s"] + work * (s * e["serial_s_per_unit"]
                                       + (1 - s) * e["parallel_s_per_unit"])
            + spec["output_mb"] * e["s_per_output_mb"])


# --- 1, 2 -------------------------------------------------------------------

def guarantee_and_makespan(groups):
    out = {}
    for alg, rs in groups.items():
        meta = rs[0]["plan"]["meta"]
        pred = meta["predictions"]
        d = rs[0]["plan"]["deadline_s"]
        ms = np.array([r["summary"]["makespan_s"] for r in rs])
        costs = np.array([r["summary"]["cost_usd"] for r in rs])
        n, k = len(ms), int(np.sum(ms <= d))
        sample = np.sort(np.asarray(pred["makespan_sample_s"]))
        pits = [mid_pit(sample, x) for x in ms]
        cov = {str(q): float(np.mean(ms <= np.quantile(sample, q))) for q in QUANTILES}
        lo, hi = cp_interval(k, n)
        t_ci = (stats.t.interval(0.95, n - 1, loc=costs.mean(), scale=stats.sem(costs))
                if n > 1 else (math.nan, math.nan))
        out[alg] = {
            "plan": rs[0]["plan"]["name"], "n": n, "hits": k, "hit_ratio": k / n,
            "ci95": [lo, hi], "p_T": meta["p_T"], "p_hat": pred["p_hat"],
            "binom_p_vs_p_hat": float(stats.binomtest(k, n, pred["p_hat"]).pvalue),
            "binom_p_vs_p_T_less": float(stats.binomtest(k, n, meta["p_T"],
                                                         alternative="less").pvalue),
            "deadline_s": d,
            "makespan": {"mean_obs": float(ms.mean()), "mean_pred": pred["mean_makespan_s"],
                         "pit": pits, "ks": ks_uniform(pits), "coverage": cov,
                         "obs": ms.tolist(), "pred_quantiles": pred["makespan_quantiles_s"]},
            "cost": {"mean_obs": float(costs.mean()), "ci95": [float(t_ci[0]), float(t_ci[1])],
                     "mean_pred": pred["mean_cost_usd"], "obs": costs.tolist(),
                     "pred_quantiles": pred["cost_quantiles_usd"]},
            "seeds": [r["seed"] for r in rs], "met": [bool(x <= d) for x in ms],
        }
    return out


def comparisons(g):
    out = {}
    if "EPOSS" not in g:
        return out
    e = g["EPOSS"]
    for alg, o in g.items():
        if alg == "EPOSS":
            continue
        fisher = stats.fisher_exact([[e["hits"], e["n"] - e["hits"]],
                                     [o["hits"], o["n"] - o["hits"]]], alternative="greater")
        me, mo = dict(zip(e["seeds"], e["met"])), dict(zip(o["seeds"], o["met"]))
        common = sorted(set(me) & set(mo))
        b = sum(me[s] and not mo[s] for s in common)   # EPOSS met, other missed
        c = sum(mo[s] and not me[s] for s in common)
        mc = float(stats.binomtest(b, b + c, 0.5, alternative="greater").pvalue) if b + c else 1.0
        out[alg] = {"fisher_p_greater": float(fisher.pvalue), "paired_n": len(common),
                    "mcnemar_b": b, "mcnemar_c": c, "mcnemar_p_greater": mc}
    return out


# --- 3, 6 -------------------------------------------------------------------

def task_rows(runs, cal, rng, n_profile, prof=None):
    profiles = {}
    rows = []
    base = (prof or {}).get("local_overhead_s") if (prof or {}).get("remote_read") else None
    read_models = {}
    for r in runs:
        plan, s = r["plan"], r["summary"]
        track_b_plan = plan["meta"].get("track") == "B"
        totals = fit_track_b.proc_totals(r["dir"]) if base and track_b_plan else {}
        vm_type = {v["id"]: v["type"] for v in plan["vms"]}
        boots = {v: a.get("started_at") for v, a in s.get("agents", {}).items()}
        for tid, t in s["tasks"].items():
            typ = vm_type[t["vm"]]
            ct = cal["types"][typ]
            key = (tid, typ)  # plans keep the operator names as task ids
            if track_b_plan:
                cls = W.task_class(tid)
                cp = prof["classes"][cls][typ]
                cfg = plan["meta"]["workload"]["cfg"]
                if key not in profiles:
                    profiles[key] = np.sort(track_b.exec_samples(cp, rng, n_profile, cfg))
                work = float((t.get("sampled") or {}).get("n_trials", 0))
                model = track_b.exec_model(cp, work)
                res = np.sort(np.asarray(cp["residual_factors"]))
            else:
                spec = plan["meta"]["workload"]["tasks"][tid]
                cls = track_a.op_class(tid)
                if key not in profiles:
                    profiles[key] = np.sort(track_a.exec_samples(spec, ct, rng, n_profile))
                work = float(t["sampled"]["work"])
                model = exec_model(spec, ct, work)
                res = np.sort(np.asarray(ct["exec"]["residual_factors"]))
            ex, extra = t["d"]["exec_s"], 0.0
            if base and "assemble" in t.get("remote_inputs", []):
                extra = fit_track_b.remote_extra_s(ex, totals.get(tid), base.get(typ))
                ex -= extra
            row = {"run": s["run_id"], "alg": r["alg"], "task": tid,
                   "cls": cls, "type": typ, "vm": t["vm"],
                   "host": f"{t['vm']}@{boots.get(t['vm'])}", "work": work, "exec_s": ex,
                   "pit_marginal": mid_pit(profiles[key], ex),
                   "ratio": ex / model, "pit_cond": mid_pit(res, ex / model)}
            if t.get("uploaded") and ct.get("write"):
                m = ct["write"]
                row["write_ratio"] = t["d"]["write_s"] / (
                    m["latency_s"] + t.get("write_bytes", 0) / MIB / m["throughput_MBs"])
            if t.get("remote_inputs") and ct.get("read"):
                if typ not in read_models:
                    read_models[typ] = track_b.read_model(
                        ct["read"], prof["remote_read"][typ] if base else None)
                m = read_models[typ]
                row["read_ratio"] = (t["d"]["read_s"] + extra) / (
                    m.latency_s + t.get("read_bytes", 0) / MIB / m.throughput_MBs)
                if base:
                    row["remote_extra_s"] = extra
            rows.append(row)
    return rows


def summarize_rows(rows, key):
    out = {}
    groups = defaultdict(list)
    for x in rows:
        groups[x[key]].append(x)
    for k, xs in sorted(groups.items()):
        pm = [x["pit_marginal"] for x in xs]
        pc = [x["pit_cond"] for x in xs]
        ratio = np.array([x["ratio"] for x in xs])
        out[k] = {"n": len(xs), "pit_marginal_mean": float(np.mean(pm)),
                  "ks_marginal": ks_uniform(pm), "pit_cond_mean": float(np.mean(pc)),
                  "ks_cond": ks_uniform(pc), "ratio_median": float(np.median(ratio)),
                  "ratio_p05_p95": [float(np.percentile(ratio, 5)),
                                    float(np.percentile(ratio, 95))]}
    return out


def transfers(rows):
    out = {}
    for kind in ("write", "read"):
        by = defaultdict(list)
        for x in rows:
            if f"{kind}_ratio" in x:
                by[x["type"]].append(x[f"{kind}_ratio"])
        out[kind] = {t: {"n": len(v), "ratio_median": float(np.median(v)),
                         "ratio_p05_p95": [float(np.percentile(v, 5)),
                                           float(np.percentile(v, 95))]}
                     for t, v in sorted(by.items())}
    return out


def variance_decomposition(rows):
    import pandas as pd
    import statsmodels.formula.api as smf

    df = pd.DataFrame({"y": np.log([x["ratio"] for x in rows]),
                       "type": [x["type"] for x in rows], "run": [x["run"] for x in rows],
                       "host": [x["host"] for x in rows]})
    df["one"] = 1
    try:
        m = smf.mixedlm("y ~ C(type)", df, groups="one", re_formula="0",
                        vc_formula={"run": "0 + C(run)", "host": "0 + C(host)"})
        f = m.fit(reml=True, method=["lbfgs", "powell"])
        comps = dict(zip(m.exog_vc.names, (float(v) for v in f.vcomp)))
        comps["residual"] = float(f.scale)
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"}
    tot = sum(comps.values())
    return {"n": len(df), "runs": int(df["run"].nunique()), "hosts": int(df["host"].nunique()),
            "variance": comps, "share": {k: v / tot for k, v in comps.items()},
            "sd_log": {k: math.sqrt(max(v, 0.0)) for k, v in comps.items()}}


# --- 4 -----------------------------------------------------------------------

def overheads(runs):
    per = []
    for r in runs:
        res = replay_run(r["plan"], r["summary"], "phases")
        per.append({"run": r["summary"]["run_id"], "alg": r["alg"],
                    "observed_s": res["observed_makespan_s"],
                    "replay_s": res["replay_makespan_s"], "overhead_s": res["overhead_s"],
                    "rel": res["rel_error"]})
        (r["dir"] / "replay.json").write_text(json.dumps({"phases": res}, indent=1) + "\n")
    ov = np.array([p["overhead_s"] for p in per])
    rel = np.array([p["rel"] for p in per])
    sched = {}
    for r in runs:
        sched[r["alg"]] = r["plan"]["meta"].get("scheduling_time_s")
    return {"runs": per, "overhead_mean_s": float(ov.mean()), "overhead_max_s": float(ov.max()),
            "rel_mean": float(rel.mean()), "rel_max_abs": float(np.abs(rel).max()),
            "scheduling_time_s": sched}


# --- figures -----------------------------------------------------------------

def figures(g, simulated, rows, outdir, track="A"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    algs = [a for a in ORDER if a in g] + sorted(set(g) - set(ORDER))
    colors = dict(zip(ORDER, ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#8c564b"]))

    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    for a in algs:
        o, c = g[a], colors.get(a, "k")
        ax.errorbar(o["cost"]["mean_obs"], o["hit_ratio"],
                    xerr=[[o["cost"]["mean_obs"] - o["cost"]["ci95"][0]],
                          [o["cost"]["ci95"][1] - o["cost"]["mean_obs"]]],
                    yerr=[[o["hit_ratio"] - o["ci95"][0]], [o["ci95"][1] - o["hit_ratio"]]],
                    fmt="o", color=c, capsize=3, label=f"{a} (EC2, n={o['n']})")
        ax.plot(o["cost"]["mean_pred"], o["p_hat"], marker="x", color=c, ls="none", ms=8)
    for a, p in simulated.items():
        ax.plot(p["mean_cost_usd"], p["p_hat"], marker="x", color=colors.get(a, "k"),
                ls="none", ms=8, label=f"{a} (simulated only)")
    p_t = next(iter(g.values()))["p_T"]
    ax.axhline(p_t, color="grey", ls=":", lw=1)
    ax.set_xlabel("mean cost per run (USD, model)")
    ax.set_ylabel("deadline hit ratio")
    ax.set_title(f"Track {track}: observed (o, 95% CI) and predicted (x)", fontsize=10)
    ax.set_ylim(-0.02, 1.05)
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(outdir / f"cost_hit_ratio.{ext}", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.4))
    qs = np.linspace(0, 1, 101)
    for a in algs:
        pit = np.sort(g[a]["makespan"]["pit"])
        axes[0].step(np.r_[0, pit, 1], np.r_[0, np.arange(1, len(pit) + 1) / len(pit), 1],
                     where="post", color=colors.get(a, "k"), label=a)
    axes[0].plot(qs, qs, color="grey", ls=":")
    axes[0].set_title("Makespan PIT (ECDF)", fontsize=10)
    axes[0].set_xlabel("predicted quantile")
    axes[0].set_ylabel("observed coverage")
    axes[0].legend(fontsize=7)
    types = sorted({x["type"] for x in rows})
    for t in types:
        p = np.sort([x["pit_cond"] for x in rows if x["type"] == t])
        axes[1].step(np.r_[0, p, 1], np.r_[0, np.arange(1, len(p) + 1) / len(p), 1],
                     where="post", label=f"{t} (n={len(p)})")
    axes[1].plot(qs, qs, color="grey", ls=":")
    axes[1].set_title("Task exec PIT given the drawn "
                      + ("n_trials" if track == "B" else "work"), fontsize=10)
    axes[1].set_xlabel("predicted quantile")
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(outdir / f"pit.{ext}", dpi=150)
    plt.close(fig)


# --- report ------------------------------------------------------------------

def fmt_ks(k):
    return "–" if not k else f"D={k['D']:.3f}, p={k['p_value']:.3f}"


def report(res):
    L = [f"# Track {res.get('track', 'A')} campaign analysis\n", f"Runs analysed: {res['n_runs']}"
         + (f"; failed (excluded): {len(res['failed'])}" if res["failed"] else "") + "\n"]
    L.append("## 1. Deadline guarantee\n")
    L.append("| Algorithm | Runs | Hits | Hit ratio (95% CI) | p̂ | Binomial p vs p̂ "
             "| P(ratio < p_T) test p |")
    L.append("|---|---|---|---|---|---|---|")
    for a, o in res["by_algorithm"].items():
        L.append(f"| {a} | {o['n']} | {o['hits']} | {o['hit_ratio']:.2f} "
                 f"[{o['ci95'][0]:.2f}, {o['ci95'][1]:.2f}] | {o['p_hat']:.3f} | "
                 f"{o['binom_p_vs_p_hat']:.3f} | {o['binom_p_vs_p_T_less']:.3f} |")
    for a, c in res["comparisons"].items():
        L.append(f"\nEPOSS vs {a}: Fisher one-sided p = {c['fisher_p_greater']:.4f}; paired by "
                 f"seed (n={c['paired_n']}): EPOSS only met {c['mcnemar_b']}, {a} only met "
                 f"{c['mcnemar_c']}, McNemar exact p = {c['mcnemar_p_greater']:.4f}.")
    L.append("\n## 2. Makespan distribution and cost\n")
    L.append("| Algorithm | Mean makespan obs / pred (s) | PIT KS | Coverage of q0.5 / q0.9 "
             "| Mean cost obs (95% CI) | E[C] pred |")
    L.append("|---|---|---|---|---|---|")
    for a, o in res["by_algorithm"].items():
        m, c = o["makespan"], o["cost"]
        L.append(f"| {a} | {m['mean_obs']:.0f} / {m['mean_pred']:.0f} | {fmt_ks(m['ks'])} | "
                 f"{m['coverage']['0.5']:.2f} / {m['coverage']['0.9']:.2f} | "
                 f"${c['mean_obs']:.4f} [{c['ci95'][0]:.4f}, {c['ci95'][1]:.4f}] | "
                 f"${c['mean_pred']:.4f} |")
    L.append("\n## 3. Per-task calibration\n")
    for key, title in (("by_type", "VM type"), ("by_class", "Task class")):
        L.append(f"| {title} | n | PIT marginal mean (KS) | PIT given work mean (KS) "
                 f"| obs/model median [P5, P95] |")
        L.append("|---|---|---|---|---|")
        for k, o in res["tasks"][key].items():
            L.append(f"| {k} | {o['n']} | {o['pit_marginal_mean']:.2f} ({fmt_ks(o['ks_marginal'])})"
                     f" | {o['pit_cond_mean']:.2f} ({fmt_ks(o['ks_cond'])}) | "
                     f"{o['ratio_median']:.3f} [{o['ratio_p05_p95'][0]:.3f}, "
                     f"{o['ratio_p05_p95'][1]:.3f}] |")
        L.append("")
    L.append("Transfers (observed / model):\n")
    for kind, by in res["tasks"]["transfers"].items():
        for t, o in by.items():
            L.append(f"- {kind} {t}: n={o['n']}, median {o['ratio_median']:.2f} "
                     f"[{o['ratio_p05_p95'][0]:.2f}, {o['ratio_p05_p95'][1]:.2f}]")
    ov = res["overhead"]
    L.append("\n## 4. Overhead\n")
    L.append(f"Observed minus replayed makespan: mean {ov['overhead_mean_s']:.3f} s, max "
             f"{ov['overhead_max_s']:.3f} s; relative mean {100 * ov['rel_mean']:.3f}%, max |"
             f"{100 * ov['rel_max_abs']:.3f}|%. Scheduling time: "
             + ", ".join(f"{a} {t:.2f} s" for a, t in ov["scheduling_time_s"].items() if t is not None)
             + ".")
    L.append("\n## 5. Comparison\n\n![cost vs hit ratio](cost_hit_ratio.png)\n")
    if res["simulated"]:
        L.append("Simulated only: " + "; ".join(
            f"{a} p̂ {p['p_hat']:.3f}, E[C] ${p['mean_cost_usd']:.4f}"
            for a, p in res["simulated"].items()) + ".\n")
    L.append("![PIT](pit.png)\n")
    v = res["variance"]
    L.append("## 6. Independence (variance of log slowdown)\n")
    if "error" in v:
        L.append(f"Fit failed: {v['error']}")
    else:
        L.append(f"{v['n']} task executions, {v['runs']} runs, {v['hosts']} hosts.\n")
        L.append("| Component | Variance | Share | SD (log) |")
        L.append("|---|---|---|---|")
        for k in v["variance"]:
            L.append(f"| {k} | {v['variance'][k]:.2e} | {100 * v['share'][k]:.1f}% | "
                     f"{v['sd_log'][k]:.4f} |")
    if res["failed"]:
        L.append("\n## Failed runs\n")
        L += [f"- {f['run_id']}: {f['error']}" for f in res["failed"]]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--calibration", required=True)
    ap.add_argument("--profile", help="Track B profile (profiling/fit_track_b.py)")
    ap.add_argument("--simulated", nargs="*", default=[], help="plans reported as simulated only")
    ap.add_argument("--profile-samples", type=int, default=20000)
    ap.add_argument("-o", "--out", required=True)
    a = ap.parse_args()

    runs, failed = load_runs(a.runs)
    if not runs:
        raise SystemExit("no successful runs")
    cal = json.loads(Path(a.calibration).read_text())
    ids = {r["plan"]["meta"].get("calibration_id") for r in runs}
    if ids != {cal.get("id")}:
        raise SystemExit(f"runs' calibration ids {ids} != {cal.get('id')}")
    tracks = {r["plan"]["meta"].get("track", "A") for r in runs}
    if len(tracks) > 1:
        raise SystemExit(f"runs of several tracks: {tracks}")
    track = tracks.pop()
    prof = None
    if track == "B":
        if not a.profile:
            raise SystemExit("Track B runs need --profile")
        prof = json.loads(Path(a.profile).read_text())
        pids = {r["plan"]["meta"].get("profile_id") for r in runs}
        if pids != {prof.get("id")}:
            raise SystemExit(f"runs' profile ids {pids} != {prof.get('id')}")
    groups = defaultdict(list)
    for r in runs:
        groups[r["alg"]].append(r)
    groups = {k: groups[k] for k in [x for x in ORDER if x in groups]
              + sorted(set(groups) - set(ORDER))}
    plan_names = {k: {r["plan"]["name"] for r in v} for k, v in groups.items()}
    if any(len(v) > 1 for v in plan_names.values()):
        raise SystemExit(f"several plans per algorithm: {plan_names}")

    g = guarantee_and_makespan(groups)
    rows = task_rows(runs, cal, np.random.default_rng(1), a.profile_samples, prof)
    simulated = {}
    for p in a.simulated:
        pl = json.loads(Path(p).read_text())
        simulated[pl["meta"]["algorithm"]] = {k: pl["meta"]["predictions"][k]
                                             for k in ("p_hat", "mean_cost_usd",
                                                       "mean_makespan_s",
                                                       "makespan_quantiles_s",
                                                       "cost_quantiles_usd")}
    res = {"track": track, "n_runs": len(runs), "failed": failed, "by_algorithm": g,
           "comparisons": comparisons(g),
           "tasks": {"by_type": summarize_rows(rows, "type"),
                     "by_class": summarize_rows(rows, "cls"),
                     "by_algorithm": summarize_rows(rows, "alg"),
                     "transfers": transfers(rows)},
           "overhead": overheads(runs), "variance": variance_decomposition(rows),
           "simulated": simulated, "calibration_id": cal.get("id")}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(res, indent=1) + "\n")
    (out / "task_rows.json").write_text(json.dumps(rows) + "\n")
    figures(g, simulated, rows, out, track)
    text = report(res)
    (out / "report.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
