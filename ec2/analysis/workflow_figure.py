"""Illustration of the Track B workflow (the ML pipeline) for the paper.

  $ENV analysis/workflow_figure.py runs/trackB5-*-s* \\
      -o analysis/out/figures

Writes trackB_workflow.pdf: the 20-task DAG of
planning/track_b_workflow.py, left to right, grouped into its four phases.
Edge labels are the median size of the producer's output in the given runs
(what a successor on another VM downloads). All tasks are drawn alike; the
caption says which have random durations (the training tasks: the number of
HPO trials is drawn per run).
"""
import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "planning"))
import track_b_workflow as W  # noqa: E402

from figures import INK, INK2, save, setup  # noqa: E402

# text size relative to the 6-7.5 pt the layout was drawn for
FONT_SCALE = 1.2

GROUP = "#f4f4f4"
W_TRAIN = 1.08
FAMILY = {"hgb": "HistGB", "xgb": "XGBoost", "rf": "RF", "mlp": "MLP"}  # RF: random forest


def output_mib(run_dirs):
    out = defaultdict(list)
    for d in map(Path, run_dirs):
        f = d / "summary.json"
        if not f.exists():
            continue
        s = json.loads(f.read_text())
        if s.get("status") != "ok":
            continue
        tasks = s["tasks"].items() if isinstance(s["tasks"], dict) else s["tasks"]
        for tid, t in tasks:
            out[tid].append(t["output_bytes"] / 2**20)
    if not out:
        raise SystemExit("no completed runs among the arguments")
    return {t: statistics.median(v) for t, v in out.items()}


def layout():
    pos = {"ingest": (0, 0), "split": (1, 0), "prep_std": (2, 0.75), "prep_fe": (2, -0.75),
           "assemble": (3, 0), "select": (5.15, 0), "refit": (6.15, 0), "report": (8.3, 0)}
    for i, t in enumerate(W.TRAIN):
        pos[t] = (4.1, 3.5 - i)
    for i, t in enumerate(W.INFER):
        pos[t] = (7.25, 1.5 - i)
    return pos


def label(t):
    if t.startswith("train_"):
        _, fam, shard = t.split("_")
        return f"{FAMILY[fam]} {int(shard) + 1}"
    if t.startswith("infer_"):
        return f"infer {int(t.split('_')[1]) + 1}"
    return t.replace("prep_", "prep ")


def fmt_mib(x):
    return f"{x:.0f} MiB" if x >= 10 else (f"{x:.1f} MiB" if x >= 0.1 else "< 0.1 MiB")


def draw(sizes, out, plt):
    from matplotlib.patches import FancyBboxPatch
    pos, deps = layout(), W.deps()
    fig, ax = plt.subplots(figsize=(7.2, 3.0), layout="tight")
    ax.set_xlim(-0.55, 8.85)
    ax.set_ylim(-4.1, 4.45)
    ax.axis("off")
    w, h = 0.86, 0.56

    groups = [("data preparation", -0.5, 3.5, ["ingest", "split", "prep_std", "prep_fe",
                                               "assemble"]),
              ("hyper-parameter search", 3.5, 4.7, W.TRAIN),
              ("selection and refit", 4.7, 6.6, ["select", "refit"]),
              ("batch inference", 6.8, 8.75, W.INFER + ["report"])]
    for name, x0, x1, members in groups:
        ys = [pos[t][1] for t in members]
        y0, y1 = min(ys) - h / 2 - 0.22, max(ys) + h / 2 + 0.22
        y1 = max(y1, 1.25)
        y0 = min(y0, -1.25)
        ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0,
                                    boxstyle="round,pad=0,rounding_size=0.12",
                                    fc=GROUP, ec="none", zorder=0))
        ax.text((x0 + x1) / 2, y1 + 0.08, name, ha="center", va="bottom", fontsize=7.5 * FONT_SCALE,
                color=INK2)

    def anchor(t, side):
        x, y = pos[t]
        bw = W_TRAIN if t.startswith("train_") else w
        return (x + bw / 2, y) if side == "out" else (x - bw / 2, y)

    def edge(a, b, text=None, rad=0.0, frac=0.5, dy=0.1, **kw):
        ax.annotate("", xy=anchor(b, "in"), xytext=anchor(a, "out"),
                    arrowprops=dict(arrowstyle="-|>", color=kw.get("color", INK2), lw=0.7,
                                    mutation_scale=7, shrinkA=0, shrinkB=0,
                                    connectionstyle=f"arc3,rad={rad}",
                                    ls=kw.get("ls", "-")), zorder=1)
        if text:
            (x0, y0), (x1, y1) = anchor(a, "out"), anchor(b, "in")
            ax.text(x0 + frac * (x1 - x0), y0 + frac * (y1 - y0) + dy, text, ha="center",
                    va="bottom", fontsize=6 * FONT_SCALE, color=INK2, zorder=3)

    # edges, except assemble -> refit / infer (not drawn)
    for b, preds in deps.items():
        for a in preds:
            if a == "assemble" and (b == "refit" or b in W.INFER):
                continue
            edge(a, b)

    # output sizes (what a successor on another VM downloads)
    for t, (x, y) in pos.items():
        if t.startswith("infer_") and t != W.INFER[-1] or sizes.get(t, 0) < 1:
            continue
        text = fmt_mib(sizes[t]) + (" each" if t.startswith("infer_") else "")
        above = t == "assemble"
        ax.text(x + (0.12 if t == "refit" else 0), y + (h / 2 + 0.06 if above else -h / 2 - 0.06), text,
                ha="center", va="bottom" if above else "top", fontsize=6 * FONT_SCALE, color=INK2, zorder=3)

    for t, (x, y) in pos.items():
        train = t.startswith("train_")
        bw = W_TRAIN if train else w
        ax.add_patch(FancyBboxPatch((x - bw / 2, y - h / 2), bw, h,
                                    boxstyle="round,pad=0,rounding_size=0.08",
                                    fc="white", ec=INK, lw=0.9, zorder=2))
        ax.text(x, y, label(t), ha="center", va="center", fontsize=(6.5 if train else 7) * FONT_SCALE,
                color=INK, zorder=3)

    fig.text(0.5, 0.01, "grey: size of the task's output (others < 0.1 MiB)", ha="center",
             va="bottom", fontsize=6.5 * FONT_SCALE, color=INK2)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, out, "trackB_workflow", plt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="Track B run directories (for the data sizes)")
    ap.add_argument("-o", "--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    plt = setup()
    draw(output_mib(a.runs), out, plt)


if __name__ == "__main__":
    main()
