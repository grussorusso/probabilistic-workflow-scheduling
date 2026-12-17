"""Figures and the summary table for the revision, from the campaign analyses.

  $ENV analysis/figures.py analysis/out -o analysis/out/figures

Reads OUT/<campaign>/results.json and task_rows.json for the campaigns the
paper reports, one per workflow (Epigenomics, CyberShake, and the ML pipeline
with the two-phase trial model, trackB5), and writes, as PDF:

- cost_hit_ratio: observed hit ratio (95% Clopper-Pearson) and mean cost
  (95% CI) on EC2 against the planner's prediction (p_hat, E[C]) for each
  algorithm.
- makespan: each run's makespan on EC2 and their 90th percentile (the
  statistic the guarantee P(makespan <= d) >= p_T = 0.9 bounds) against the
  planner's predicted makespan distribution (P90 marker, 50% and 90%
  intervals), with the deadline.
- cost: the same for the cost of each run, with the mean (the planner's
  objective is E[C]) and the predicted median.
- makespan_pit: ECDF of each run's makespan PIT under its plan's predicted
  makespan distribution (the diagonal is perfect calibration); the KS tests
  are in the campaigns' report.md.
- task_pit: ECDF of the task execution PITs given the drawn work /
  n_trials, by VM type (Epigenomics and CyberShake ran no task on m6i.xlarge).
- cost_hit_ratio_obs, makespan_obs, cost_obs: the same three without the
  predictions (EC2 observations only). The PIT figures have
  no such variant: a PIT is defined against the prediction.
- observed: makespan_obs, cost_obs and cost_hit_ratio_obs as the three
  rows of one figure.

and summary.md / summary.tex, one row per workflow and algorithm.

Only algorithms run on EC2 appear: the simulated-only baselines in
results.json ("simulated", GreedyCost) are left out of the figures and table.
"""
import argparse
import json
from pathlib import Path

import numpy as np

CAMPAIGNS = [  # (directory, title, short label)
    ("trackA", "Epigenomics\nd = 660 s", "Epigenomics"),
    ("cybershake", "CyberShake\nd = 360 s", "CyberShake"),
    ("trackB5", "ML pipeline\nd = 270 s", "ML pipeline"),
]
ALGS = ["EPOSS", "MOHEFT", "HEFT", "ICPCP"]
# Validated with the dataviz skill's validator (light surface): the first three
# categorical slots and a dark magenta for IC-PCP pass all pairs (scatter); the
# fourth and later slots of the default order each fail against one of the
# first three. Markers and labels are the secondary encoding.
ALG_STYLE = {"EPOSS": ("#257de0", "o"), "MOHEFT": ("#f47230", "s"), "HEFT": ("#00b894", "D"),
             "ICPCP": ("#b8236a", "^")}
# display names (figures and table)
NAME = {"ICPCP": "IC-PCP"}
TYPE_STYLE = {"c5.large": ("#ee7fac", "-"), "c6a.xlarge": ("#008a17", "--"),
              "c7i.2xlarge": ("#6a4ce2", "-."), "m6i.xlarge": ("#f2a600", ":")}
INK, INK2, RULE = "#191919", "#666666", "#d9d9d9"
# font sizes (pt; the figures are typeset at 1:1, 7.2 in = \textwidth):
# titles and axis labels, then tick labels, legends and direct labels, then the
# algorithm names under the strip plots (four to a panel)
FS, FS_SMALL, FS_CAT = 10, 9, 8
# direct-label placement (offset in points, alignment) where the default collides
LABEL_AT = {("trackA", "EPOSS"): (0, 8, "center"), ("cybershake", "EPOSS"): (-9, 3, "right"),
            ("trackB5", "EPOSS"): (0, 8, "center"),
            ("trackB5", "MOHEFT"): (-8, -12, "right"), ("trackB5", "ICPCP"): (6, 4, "left")}
# extra room left and right of the cost range (fractions of it) for the labels
XPAD = {"trackA": (0.1, 0.25), "cybershake": (0.15, 0.3), "trackB5": (0.35, 0.5)}


def setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": FS, "axes.titlesize": FS, "axes.labelsize": FS,
        "legend.fontsize": FS_SMALL, "xtick.labelsize": FS_SMALL,
        "ytick.labelsize": FS_SMALL, "text.color": INK,
        "axes.labelcolor": INK, "axes.edgecolor": INK2, "xtick.color": INK2,
        "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": RULE, "grid.linewidth": 0.5,
        "lines.linewidth": 1.5, "pdf.fonttype": 42, "savefig.bbox": "tight",
        "figure.constrained_layout.use": True,
        "svg.hashsalt": "eposs", "path.simplify": False})
    return plt


def save(fig, out, name, plt):
    fig.savefig(out / f"{name}.pdf", metadata={"CreationDate": None, "Producer": None})
    plt.close(fig)


def shared_legend(fig, ax, **kw):
    """One legend under the panels (the curves fill the panels)."""
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=len(l), frameon=False, **kw)


def ecdf(ax, x, **kw):
    x = np.sort(np.asarray(x, float))
    ax.step(np.r_[0, x, 1], np.r_[0, np.arange(1, len(x) + 1) / len(x), 1], where="post", **kw)


def cost_hit_ratio_panels(axes, res, observed_only=False, titles=True, unit="USD", ink2=INK2,
                          ci=True, ms=5, hits=True, pt_label=True):
    """ci: 95% intervals on the observations; ms: their marker size; hits: the
    hits / runs after the algorithm's name; pt_label: name the p_T line."""
    for ax, (key, title, _) in zip(axes, CAMPAIGNS):
        g = res[key]["by_algorithm"]
        ax.axhline(0.9, color=INK2, ls=":", lw=1)
        for a in ALGS:
            o = g[a]
            col, mk = ALG_STYLE[a]
            x, y = o["cost"]["mean_obs"], o["hit_ratio"]
            xp, yp = o["cost"]["mean_pred"], o["p_hat"]
            if not observed_only:
                ax.plot([xp, x], [yp, y], color=col, lw=0.8, alpha=0.6, zorder=1)
                ax.plot(xp, yp, mk, ms=6, mfc="white", mec=col, mew=1.5, zorder=2)
            if ci:
                ax.errorbar(x, y, xerr=[[x - o["cost"]["ci95"][0]], [o["cost"]["ci95"][1] - x]],
                            yerr=[[y - o["ci95"][0]], [o["ci95"][1] - y]], fmt=mk, ms=5,
                            color=col, mec="white", mew=0.8, elinewidth=1, capsize=0, zorder=3)
            else:
                ax.plot(x, y, mk, ms=ms, color=col, mec="white", mew=0.8, zorder=3)
            dx, dy, ha = LABEL_AT.get((key, a), (5, -22 if a == "HEFT" else 4, "left"))
            name = NAME.get(a, a) + (f" {o['hits']}/{o['n']}" if hits else "")
            ax.annotate(name, (x, y), xytext=(dx, dy), ha=ha,
                        textcoords="offset points", fontsize=FS_SMALL, color=INK, zorder=4,
                        bbox=dict(fc="white", ec="none", alpha=0.8, pad=0.5)).set_in_layout(False)
        if titles:
            ax.set_title(title)
        ax.set_xlabel(f"Avg. Cost ({unit})")
        ax.margins(x=0.25)
        x0, x1 = ax.get_xlim()
        l, r = XPAD.get(key, (0, 0))
        ax.set_xlim(x0 - l * (x1 - x0), x1 + r * (x1 - x0))
        ax.set_ylim(-0.03, 1.06)
    axes[0].set_ylabel("Deadline Hit Ratio")
    if pt_label:
        axes[-1].text(axes[-1].get_xlim()[0], 0.905, " $p_T$ = 0.9", fontsize=FS_SMALL,
                      color=ink2, ha="left", va="bottom")


def cost_hit_ratio(res, out, plt, observed_only=False):
    fig, axes = plt.subplots(1, len(CAMPAIGNS), figsize=(7.2, 3.0), sharey=True)
    cost_hit_ratio_panels(axes, res, observed_only)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="o", ls="none", color=INK2, ms=5,
                      label="observed on EC2 (95% CI)"),
               Line2D([], [], marker="o", ls="none", mfc="white", mec=INK2, mew=1.5, ms=6,
                      label="predicted by the planner")]
    fig.legend(handles=handles[:1] if observed_only else handles, loc="outside lower center",
               ncol=2, frameon=False)
    save(fig, out, "cost_hit_ratio_obs" if observed_only else "cost_hit_ratio", plt)


def makespan_pit(res, out, plt):
    fig, axes = plt.subplots(1, len(CAMPAIGNS), figsize=(7.2, 3.2), sharey=True)
    for ax, (key, title, _) in zip(axes, CAMPAIGNS):
        g = res[key]["by_algorithm"]
        ax.plot([0, 1], [0, 1], color=INK2, ls=":", lw=1)
        for a in ALGS:
            m = g[a]["makespan"]
            ecdf(ax, m["pit"], color=ALG_STYLE[a][0], label=NAME.get(a, a))
        ax.set_title(title)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.set_aspect("equal")
    axes[0].set_ylabel("Fraction of Runs")
    axes[len(axes) // 2].set_xlabel("Predicted Makespan Quantile (PIT)")
    shared_legend(fig, axes[0])
    save(fig, out, "makespan_pit", plt)


def task_pit(rows, out, plt):
    fig, axes = plt.subplots(1, len(CAMPAIGNS), figsize=(7.2, 3.2), sharey=True)
    for ax, (key, title, _) in zip(axes, CAMPAIGNS):
        ax.plot([0, 1], [0, 1], color=INK2, ls=":", lw=1)
        for t, (col, ls) in TYPE_STYLE.items():
            p = [r["pit_cond"] for r in rows[key] if r["type"] == t]
            if p:
                ecdf(ax, p, color=col, ls=ls, label=t)
        ax.set_title(title)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.set_aspect("equal")
    axes[0].set_ylabel("Fraction of Task Executions")
    axes[len(axes) // 2].set_xlabel("Predicted Task-Time Quantile (PIT)")
    shared_legend(fig, axes[-1], handlelength=2.6)
    save(fig, out, "task_pit", plt)


def predicted_vs_observed(res, out, plt, metric, ylabel, name, sharey, observed_only=False):
    """Per algorithm: the predicted distribution (hollow marker, 50% and 90%
    intervals) beside each run's observed value (dots) and a bar. For the
    makespan, marker and bar are the 90th percentiles (predicted, and the
    empirical one, numpy's linear interpolation); for the cost, the predicted
    median and the observed mean.
    observed_only: the dots and the bar alone, centred."""
    p90 = metric == "makespan"
    from matplotlib.lines import Line2D
    fig, axes = plt.subplots(1, len(CAMPAIGNS), figsize=(7.2, 2.8), sharey=sharey)
    pvo_panels(axes, res, metric, ylabel, observed_only)
    handles = [Line2D([], [], marker="o", ls="-", lw=1, color=INK2, mfc="white", mew=1.3,
                      ms=5.5, label=f"predicted: {'P90' if p90 else 'median'}, 50% and 90% "
                                    "intervals"),
               Line2D([], [], marker="o", ls="none", color=INK2, ms=3.5,
                      label="observed runs on EC2"),
               Line2D([], [], ls="-", lw=1.5, color=INK,
                      label="observed P90" if p90 else "observed mean")]
    handles = handles[1:] if observed_only else handles
    if p90:
        handles.append(Line2D([], [], ls=":", lw=1, color=INK2,
                              label="deadline (given in each title)"))
    fig.legend(handles=handles, loc="outside lower center",
               ncol=len(handles) if len(handles) <= 3 else 2, frameon=False)
    save(fig, out, name, plt)


def pvo_panels(axes, res, metric, ylabel, observed_only=False, titles=True, counts=True):
    """The panels of predicted_vs_observed, one per campaign, on axes.
    counts: the number of runs under each algorithm (cost only)."""
    p90 = metric == "makespan"
    for ax, (key, title, _) in zip(axes, CAMPAIGNS):
        g = res[key]["by_algorithm"]
        if metric == "makespan":
            d = g[ALGS[0]]["deadline_s"]
            ax.axhline(d, color=INK2, ls=":", lw=1, zorder=0)
        for i, a in enumerate(ALGS):
            col, mk = ALG_STYLE[a]
            if not observed_only:
                q = g[a][metric]["pred_quantiles"]
                xp = i - 0.16
                ax.vlines(xp, q["5"], q["95"], color=col, lw=1)
                ax.vlines(xp, q["25"], q["75"], color=col, lw=4.5)
                ax.vlines(xp, q["25"], q["75"], color="white", lw=2.5)
                ax.plot(xp, q["90" if p90 else "50"], mk, ms=5.5, mfc="white", mec=col,
                        mew=1.3, zorder=3)
            obs = np.asarray(g[a][metric]["obs"], float)
            xo, spread, half = (i, 0.14, 0.2) if observed_only else (i + 0.16, 0.07, 0.12)
            jit = np.random.default_rng(i).uniform(-spread, spread, len(obs))
            ax.plot(xo + jit, obs, mk, ms=3.5, color=col, mec="white", mew=0.5,
                    alpha=0.9, ls="none", zorder=2)
            bar = np.quantile(obs, 0.9) if p90 else obs.mean()
            ax.hlines(bar, xo - half, xo + half, color=INK, lw=1.5, zorder=4)
        ax.set_xticks(range(len(ALGS)),
                      [f"{NAME.get(a, a)}\n{g[a]['hits']}/{g[a]['n']}\nmet" if metric == "makespan"
                       else f"{NAME.get(a, a)}\nn = {g[a]['n']}" if counts
                       else NAME.get(a, a) for a in ALGS])
        ax.tick_params(axis="x", length=0, labelsize=FS_CAT)
        ax.grid(axis="x", visible=False)
        ax.set_xlim(-0.5, len(ALGS) - 0.5)
        if titles:
            ax.set_title(title)
    axes[0].set_ylabel(ylabel)


def observed(res, out, plt):
    """makespan_obs, cost_obs and cost_hit_ratio_obs as the rows of one
    figure; the campaign titles head the columns. Black tick and direct
    labels, the cost in $, no run counts under the cost panels, no confidence
    intervals, hit counts or p_T label in (c), larger markers there."""
    from matplotlib.lines import Line2D
    fig = plt.figure(figsize=(7.2, 8.6))
    gs = fig.add_gridspec(3, len(CAMPAIGNS), height_ratios=[1, 1, 1.1])
    axes = np.array([[fig.add_subplot(gs[r, c]) for c in range(len(CAMPAIGNS))]
                     for r in range(3)])
    for r in (1, 2):  # cost and hit ratio share the y axis along the row
        for ax in axes[r, 1:]:
            ax.sharey(axes[r, 0])
            ax.tick_params(labelleft=False)
    pvo_panels(axes[0], res, "makespan", "Makespan (s)", observed_only=True)
    pvo_panels(axes[1], res, "cost", r"Cost per Run (\$)", observed_only=True, titles=False,
               counts=False)
    cost_hit_ratio_panels(axes[2], res, observed_only=True, titles=False, unit=r"\$", ink2=INK,
                          ci=False, ms=8, hits=False,
                          pt_label=False)
    for ax in axes.flat:
        ax.tick_params(labelcolor=INK)
    for ax, tag in zip(axes[:, 0], "abc"):
        ax.annotate(f"({tag})", (0, 1), xycoords="axes fraction", xytext=(-38, 6),
                    textcoords="offset points", fontweight="bold", va="bottom").set_in_layout(False)
    handles = [Line2D([], [], marker="o", ls="none", color=INK2, ms=3.5,
                      label="observed runs on EC2"),
               Line2D([], [], ls="-", lw=1.5, color=INK,
                      label="observed P90 (a), mean (b)"),
               Line2D([], [], ls=":", lw=1, color=INK2,
                      label="deadline (a, in each title), $p_T$ (c)")]
    fig.legend(handles=handles, loc="outside lower center", ncol=2, frameon=False)
    fig.get_layout_engine().set(hspace=0.08)
    save(fig, out, "observed", plt)


def summary(res):
    head = ["Workflow", "Algorithm", "Runs", "Hits", "Hit ratio (95% CI)", "p̂", "p vs p̂",
            "Makespan obs / pred (s)", "Cost obs / pred (USD)"]
    rows = []
    for key, _, label in CAMPAIGNS:
        g = res[key]["by_algorithm"]
        for a in ALGS:
            o = g[a]
            rows.append([label, NAME.get(a, a), str(o["n"]), str(o["hits"]),
                         f"{o['hit_ratio']:.2f} [{o['ci95'][0]:.2f}, {o['ci95'][1]:.2f}]",
                         f"{o['p_hat']:.3f}", f"{o['binom_p_vs_p_hat']:.2g}",
                         f"{o['makespan']['mean_obs']:.0f} / {o['makespan']['mean_pred']:.0f}",
                         f"{o['cost']['mean_obs']:.4f} / {o['cost']['mean_pred']:.4f}"])
    md = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    md += ["| " + " | ".join(r) + " |" for r in rows]
    extra = ["", "| Workflow | Comparison | Fisher p | McNemar (only EPOSS / only other met) |",
             "|---|---|---|---|"]
    for key, _, label in CAMPAIGNS:
        for a in ("MOHEFT", "ICPCP"):
            c = res[key]["comparisons"][a]
            extra.append(f"| {label} | EPOSS vs {a} | {c['fisher_p_greater']:.2g} | "
                         f"{c['mcnemar_b']} / {c['mcnemar_c']} of {c['paired_n']} paired, "
                         f"p = {c['mcnemar_p_greater']:.2g} |")
    extra += ["", "| Workflow | Replay overhead mean / max (s) "
              "| Slowdown variance: host / run / residual |", "|---|---|---|"]
    for key, _, label in CAMPAIGNS:
        ov, v = res[key]["overhead"], res[key]["variance"]["share"]
        extra.append(f"| {label} | {ov['overhead_mean_s']:.3f} / {ov['overhead_max_s']:.3f} | "
                     f"{v['host']:.0%} / {v['run']:.0%} / {v['residual']:.0%} |")
    tex = [r"\begin{tabular}{llrrlrrll}", r"\toprule",
           " & ".join(h.replace("p̂", r"$\hat p$").replace("%", r"\%") for h in head)
           + r" \\", r"\midrule"]
    last = None
    for r in rows:
        if last is not None and r[0] != last:
            tex.append(r"\midrule")
        last = r[0]
        tex.append(" & ".join(x.replace("–", "--") for x in r) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(md + extra) + "\n", "\n".join(tex) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir", help="analysis/out")
    ap.add_argument("-o", "--out", required=True)
    a = ap.parse_args()
    src, out = Path(a.outdir), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {k: json.loads((src / k / "results.json").read_text()) for k, _, _ in CAMPAIGNS}
    rows = {k: json.loads((src / k / "task_rows.json").read_text()) for k, _, _ in CAMPAIGNS}
    plt = setup()
    cost_hit_ratio(res, out, plt)
    makespan_pit(res, out, plt)
    task_pit(rows, out, plt)
    predicted_vs_observed(res, out, plt, "makespan", "Makespan (s)", "makespan", False)
    predicted_vs_observed(res, out, plt, "cost", "Cost per Run (USD)", "cost", True)
    cost_hit_ratio(res, out, plt, observed_only=True)
    predicted_vs_observed(res, out, plt, "makespan", "Makespan (s)", "makespan_obs", False,
                          observed_only=True)
    predicted_vs_observed(res, out, plt, "cost", "Cost per Run (USD)", "cost_obs", True,
                          observed_only=True)
    observed(res, out, plt)
    md, tex = summary(res)
    (out / "summary.md").write_text(md)
    (out / "summary.tex").write_text(tex)
    print(md)


if __name__ == "__main__":
    main()
