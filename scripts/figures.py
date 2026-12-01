#!/usr/bin/env python
"""Static figures for slides and the paper. Writes PNGs to results/figures/.

Classic figures need only committed CSVs plus seed-0 classic grids, regenerated with
    python scripts/run_sweep.py --family classic --seeds 0 --variants clean,rot45 --out <dir>
TabPFN panels are added only with --tabpfn (after the freeze, Issue #2):
    python scripts/figures.py --classic-grids <dir> --tabpfn-grids figure_grids_seed0.npz \
        --tabpfn-csv results/metrics/tabpfn_synth.csv --tabpfn
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy.ndimage import gaussian_filter

from tabbias.contract import SYNTH_DATASETS, SYNTH_N, RunKey, load_grid
from tabbias.synth import make_problem

OUT = Path("results/figures")
CLASSIC = ["logreg", "svm", "gp", "mlp", "knn", "rf", "gbdt"]
TABPFN = ["tabpfn_v2", "tabpfn_v35"]
LABEL = {"logreg": "Logistic reg.", "svm": "SVM (RBF)", "gp": "GP", "mlp": "MLP", "knn": "k-NN",
         "rf": "Random forest", "gbdt": "Grad. boosting", "tabpfn_v2": "TabPFN v2", "tabpfn_v35": "TabPFN 3.5"}
FAMILY = {"logreg": "smooth", "svm": "smooth", "gp": "smooth", "mlp": "smooth", "knn": "local",
          "rf": "tree", "gbdt": "tree", "tabpfn_v2": "tabpfn", "tabpfn_v35": "tabpfn"}
COLOR = {"smooth": "#2a78d6", "tree": "#eb6834", "tabpfn": "#1baf7a", "local": "#8a8984"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SURFACE = LinearSegmentedColormap.from_list("p", ["#2a78d6", "#f4f3f0", "#eb6834"])
PRETTY = {"moons": "Moons", "circles": "Circles", "xor": "XOR", "spirals_loose": "Spirals (loose)",
          "spirals_medium": "Spirals (medium)", "spirals_tight": "Spirals (tight)", "stripes": "Stripes",
          "checker_fine": "Checkerboard"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "figure.dpi": 200, "savefig.bbox": "tight",
    "savefig.facecolor": "white",
})


class Grids:
    def __init__(self, classic_dir, tabpfn_npz=None):
        self.classic_dir = Path(classic_dir) if classic_dir else None
        self.tabpfn = np.load(tabpfn_npz) if tabpfn_npz else None

    def get(self, dataset, variant, n, model, seed=0):
        if model.startswith("tabpfn"):
            key = f"{dataset}/{variant}/n{n}/seed{seed}/{model}"
            return self.tabpfn[key].astype(float), float(self.tabpfn[key + "|half_width"])
        return load_grid(RunKey(dataset, variant, n, seed, model).grid_path(self.classic_dir))


def draw_surface(ax, grid, half_width, problem, n, points=True):
    ax.imshow(grid, origin="lower", extent=[-half_width, half_width] * 2, cmap=SURFACE, vmin=0, vmax=1,
              interpolation="bilinear")
    xs = np.linspace(-half_width, half_width, grid.shape[0])
    # Contour on a lightly smoothed copy (same for every model) so a flat p ≈ 0.5 region
    # draws as no line rather than speckle; the colored surface is unsmoothed.
    ax.contour(xs, xs, gaussian_filter(grid, sigma=1.5), levels=[0.5], colors=INK, linewidths=0.8)
    if points:
        X, y = problem.context(n)
        ax.scatter(X[:, 0], X[:, 1], c=np.where(y == 1, "#b5461b", "#1b4f8f"), s=5 if n > 60 else 9,
                   edgecolors="white", linewidths=0.4)
    ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)


def title_above(fig, axes, text):
    fig.canvas.draw()
    top = axes[0, 0].get_position().y1
    fig.text(0.5, top + 0.05, text, ha="center", va="bottom", fontsize=10, color=INK)


def fig_surfaces(grids, models, n, name):
    fig, axes = plt.subplots(len(models), len(SYNTH_DATASETS), figsize=(1.45 * len(SYNTH_DATASETS), 1.45 * len(models)))
    for j, dataset in enumerate(SYNTH_DATASETS):
        problem = make_problem(dataset, "clean", 0)
        axes[0, j].set_title(PRETTY[dataset], fontsize=9, color=INK)
        for i, model in enumerate(models):
            draw_surface(axes[i, j], *grids.get(dataset, "clean", n, model), problem, n)
    for i, model in enumerate(models):
        axes[i, 0].set_ylabel(LABEL[model], fontsize=9, color=COLOR[FAMILY[model]], fontweight="bold")
    fig.subplots_adjust(wspace=0.04, hspace=0.04)
    title_above(fig, axes, f"P(class 1) on identical data: n = {n} context points, seed 0  "
                "(blue 0 → orange 1; black line = 0.5)")
    fig.savefig(OUT / name)
    plt.close(fig)


def fig_context_growth(grids, models, dataset, name):
    problem = make_problem(dataset, "clean", 0)
    fig, axes = plt.subplots(len(models), len(SYNTH_N), figsize=(1.6 * len(SYNTH_N), 1.6 * len(models)))
    for j, n in enumerate(SYNTH_N):
        axes[0, j].set_title(f"n = {n}", fontsize=9)
        for i, model in enumerate(models):
            draw_surface(axes[i, j], *grids.get(dataset, "clean", n, model), problem, n)
    for i, model in enumerate(models):
        axes[i, 0].set_ylabel(LABEL[model], fontsize=9, color=COLOR[FAMILY[model]], fontweight="bold")
    fig.subplots_adjust(wspace=0.04, hspace=0.04)
    title_above(fig, axes, f"{PRETTY[dataset]}: the boundary as nested context grows (seed 0)")
    fig.savefig(OUT / name)
    plt.close(fig)


def fig_gallery(grids, models, dataset, n, name, mystery=None):
    """One dataset, one panel per model, in two rows; optional last panel left as a question."""
    problem = make_problem(dataset, "clean", 0)
    slots = len(models) + (1 if mystery else 0)
    cols = (slots + 1) // 2
    fig, axes = plt.subplots(2, cols, figsize=(2.6 * cols, 5.6))
    for ax, model in zip(axes.flat, models):
        draw_surface(ax, *grids.get(dataset, "clean", n, model), problem, n)
        ax.set_title(LABEL[model], fontsize=12, color=COLOR[FAMILY[model]], fontweight="bold")
    for ax in list(axes.flat)[len(models):]:
        ax.set_xticks([]), ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
    if mystery:
        ax = axes.flat[len(models)]
        ax.set_facecolor("#f1efea")
        ax.text(0.5, 0.5, "?", ha="center", va="center", fontsize=64, color=COLOR["tabpfn"], fontweight="bold",
                transform=ax.transAxes)
        ax.set_title(mystery, fontsize=12, color=COLOR["tabpfn"], fontweight="bold")
    fig.subplots_adjust(wspace=0.06, hspace=0.16, left=0.01, right=0.99, top=0.93, bottom=0.01)
    fig.savefig(OUT / name)
    plt.close(fig)


def fig_showdown(grids, frame, models, dataset, n, name):
    """One dataset, one row of models, each titled with mean test accuracy over all seeds."""
    problem = make_problem(dataset, "clean", 0)
    cell = frame[(frame.dataset == dataset) & (frame.variant == "clean") & (frame.n == n)]
    fig, axes = plt.subplots(1, len(models), figsize=(2.6 * len(models), 3.1))
    for ax, model in zip(axes, models):
        draw_surface(ax, *grids.get(dataset, "clean", n, model), problem, n)
        rows = cell[cell.model == model]
        ax.set_title(f"{LABEL[model]}\naccuracy {rows.accuracy.mean():.3f}  ({rows.seed.nunique()} seeds)",
                     fontsize=11, color=COLOR[FAMILY[model]], fontweight="bold")
    fig.subplots_adjust(wspace=0.06, left=0.01, right=0.99, top=0.80, bottom=0.01)
    fig.savefig(OUT / name)
    plt.close(fig)


def fig_metric_map(frame, models, name):
    clean = frame[frame.variant == "clean"]
    per_seed = clean.groupby(["model", "seed"])[["axis_alignment", "jump_share"]].mean().reset_index()
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for model in models:
        rows = per_seed[per_seed.model == model]
        color = COLOR[FAMILY[model]]
        ax.scatter(rows.axis_alignment, rows.jump_share, s=10, color=color, alpha=0.35, linewidths=0)
        x, y = rows.axis_alignment.mean(), rows.jump_share.mean()
        ax.scatter([x], [y], s=60, color=color, edgecolors="white", linewidths=1.5, zorder=3)
        offset = {"gp": (8, -12), "svm": (8, 4)}.get(model, (7, 4))
        ax.annotate(LABEL[model], (x, y), xytext=offset, textcoords="offset points", fontsize=9, color=INK)
    ax.axvline(np.pi / 4, color=MUTED, lw=0.8, ls=":")
    ax.text(np.pi / 4 + 0.003, -0.07, "π/4 ≈ 0.785: directions evenly spread", fontsize=8, color=MUTED)
    ax.set_xlabel("Axis alignment  (1 = gradients along the axes)")
    ax.set_ylabel("Jump share  (1 = all change in sharp steps)")
    ax.set_ylim(-0.1, 1.08)
    ax.set_title("Two independent shape axes separate model families\n"
                 "clean synthetic data, 8 datasets × 4 sizes; small dots = seeds", fontsize=10, loc="left")
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, label=f) for f, c in
               [("smooth", COLOR["smooth"]), ("tree", COLOR["tree"]), ("local (k-NN)", COLOR["local"])]
               + ([("TabPFN", COLOR["tabpfn"])] if any(m.startswith("tabpfn") for m in models) else [])]
    ax.legend(handles=handles, frameon=False, loc="lower right", fontsize=8)
    fig.savefig(OUT / name)
    plt.close(fig)


def fig_far_field(frame, models, name):
    clean = frame[frame.variant == "clean"]
    stats = clean.groupby(["model", "n"]).far_field_confidence.mean().unstack()
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for model in models:
        values = stats.loc[model]
        ax.plot(values.index, values.values, marker="o", ms=5, lw=2, color=COLOR[FAMILY[model]],
                ls="--" if model in ("logreg", "knn", "tabpfn_v35") else "-")
        dy = {"mlp": 5, "gbdt": -5, "tabpfn_v2": 5, "tabpfn_v35": -5}.get(model, 0)
        ax.annotate(LABEL[model], (values.index[-1], values.values[-1]), xytext=(6, dy),
                    textcoords="offset points", fontsize=8, va="center", color=INK)
    ax.set_xscale("log")
    ax.set_xticks(SYNTH_N, [str(n) for n in SYNTH_N])
    ax.minorticks_off()
    ax.set_xlabel("Context size n")
    ax.set_ylabel("Far-field confidence  (0.5 = humble)")
    ax.set_title("How confident is each model far from the data?", fontsize=10, loc="left")
    fig.savefig(OUT / name)
    plt.close(fig)


def fig_real_screen(name):
    table = pd.read_csv("results/metrics/real_screen.csv")
    table = table[(table.status == "screened") & (table.n == 100)].sort_values("delta_accuracy")
    chosen = {"covertype", "run_or_walk", "kdd_ipums_la_97_small", "california", "eeg_eye_state", "kc1"}
    fig, ax = plt.subplots(figsize=(6.4, 6.4))
    y = np.arange(len(table))
    for yi, (_, row) in zip(y, table.iterrows()):
        picked = row.dataset in chosen
        color = (COLOR["tree"] if row.delta_accuracy > 0 else COLOR["smooth"]) if picked else "#b9b8b3"
        ax.plot([row.delta_accuracy_ci_low, row.delta_accuracy_ci_high], [yi, yi], color=color, lw=2)
        ax.scatter([row.delta_accuracy], [yi], color=color, s=22, zorder=3)
    ax.set_yticks(y, [d + ("  ●" if d in chosen else "") for d in table.dataset], fontsize=8)
    for label in ax.get_yticklabels():
        if label.get_text().endswith("●"):
            label.set_fontweight("bold")
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_xlabel("Δ accuracy = trees (RF, GBDT) − smooth (SVM, MLP, GP), n = 100, 95% CI over 10 seeds")
    ax.set_title("Screening real datasets with classic models only (before TabPFN sees them)\n"
                 "● picked: 3 tree-favoring (orange), 3 smooth-favoring (blue)", fontsize=10, loc="left")
    ax.grid(axis="y", visible=False)
    fig.savefig(OUT / name)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--classic-grids", type=Path, required=True)
    parser.add_argument("--tabpfn-grids", type=Path)
    parser.add_argument("--tabpfn-csv", type=Path)
    parser.add_argument("--tabpfn", action="store_true", help="include TabPFN; only after the freeze")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    frame = pd.read_csv("results/metrics/classic_synth.csv")
    models = list(CLASSIC)
    grids = Grids(args.classic_grids)
    suffix = ""
    if args.tabpfn:
        grids = Grids(args.classic_grids, args.tabpfn_grids)
        frame = pd.concat([frame, pd.read_csv(args.tabpfn_csv)])
        models += TABPFN
        suffix = "_with_tabpfn"

    fig_surfaces(grids, models, 60, f"surfaces_n60{suffix}.png")
    fig_surfaces(grids, models, 10, f"surfaces_n10{suffix}.png")
    fig_context_growth(grids, [m for m in models if m in ("gp", "rf", "mlp", *TABPFN)], "spirals_medium",
                       f"context_growth_spirals{suffix}.png")
    fig_metric_map(frame, models, f"metric_map{suffix}.png")
    fig_far_field(frame, models, f"far_field{suffix}.png")
    fig_real_screen("real_screen.png")
    for dataset in ("moons", "circles", "spirals_medium"):
        fig_gallery(grids, list(CLASSIC), dataset, 30 if dataset != "spirals_medium" else 60,
                    f"gallery_{dataset}.png", mystery="TabPFN")
    if args.tabpfn:
        for dataset in ("moons", "circles", "spirals_medium"):
            fig_gallery(grids, list(CLASSIC) + ["tabpfn_v35"], dataset, 30 if dataset != "spirals_medium" else 60,
                        f"gallery_{dataset}_reveal.png")
        fig_showdown(grids, frame, ["gp", "mlp", "rf", "gbdt", *TABPFN], "spirals_tight", 200,
                     "showdown_spirals_tight_n200.png")
    print(sorted(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main()
