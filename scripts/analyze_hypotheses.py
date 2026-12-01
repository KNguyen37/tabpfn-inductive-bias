#!/usr/bin/env python
"""Apply the frozen hypothesis tests (run only after the freeze PR is merged).

    python scripts/analyze_hypotheses.py
Reads results/metrics/{classic,tabpfn}_synth.csv and, when present, real_{classic,tabpfn}_preds.csv.gz.
Writes results/metrics/hypotheses.csv, results/metrics/resemblance.csv and figures in results/figures/.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tabbias.hypotheses import resemblance, synthetic_tests

METRICS, FIGS = Path("results/metrics"), Path("results/figures")
VERDICT_COLOR = {"supported": "#1baf7a", "refuted": "#e34948", "null": "#8a8984", "inconclusive": "#eda100"}
INK, MUTED = "#0b0b0b", "#52514e"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 200, "savefig.bbox": "tight",
                     "savefig.facecolor": "white"})


def forest(table: pd.DataFrame, name: str):
    """One row per test, scaled by its margin so all tests share one axis: ±1 is the margin."""
    table = table.iloc[::-1].reset_index(drop=True)
    sign = np.where(table.direction == "<", -1, 1)  # flip so that "supported" is always to the right
    mean, low, high = (sign * table[c] / table.margin for c in ("mean_diff", "ci_low", "ci_high"))
    low, high = np.minimum(low, high), np.maximum(low, high)
    fig, ax = plt.subplots(figsize=(7.2, 0.36 * len(table) + 1.0))
    ax.axvspan(-1, 1, color="#ecebe7", zorder=0)
    ax.axvline(0, color=MUTED, lw=0.8)
    for y, row in table.iterrows():
        color = VERDICT_COLOR[row.verdict]
        ax.plot([low[y], high[y]], [y, y], color=color, lw=2.2, solid_capstyle="round")
        ax.scatter([mean[y]], [y], color=color, s=26, zorder=3, edgecolors="white", linewidths=1)
        ax.text(1.02, y, f"{row.verdict}", transform=ax.get_yaxis_transform(), fontsize=8, va="center", color=INK)
    ax.set_yticks(range(len(table)), [f"{h}  {t}" for h, t in zip(table.hypothesis, table.test)], fontsize=8)
    ax.set_xlabel("Paired difference over 10 seeds, in units of its margin (shaded = within margin);\n"
                  "right = the hypothesized direction. Bars: 95% CI")
    ax.set_title("Frozen hypothesis tests (margins fixed before results were read)", fontsize=10, loc="left")
    ax.grid(False)
    fig.savefig(FIGS / name)
    plt.close(fig)


def resemblance_plot(table: pd.DataFrame, name: str):
    screen = pd.read_csv(METRICS / "real_screen.csv")
    screen = screen[screen.status == "screened"][["dataset", "n", "delta_accuracy"]]
    table = table.merge(screen, on=["dataset", "n"], how="left")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    for ax, model in zip(axes, ["tabpfn_v2", "tabpfn_v35"]):
        rows = table[table.model == model]
        for _, r in rows.iterrows():
            color = {"tree": "#eb6834", "smooth": "#2a78d6"}.get(r.role, "#b9b8b3")
            marker = "o" if r.n == 100 else "s"
            ax.plot([r.delta_accuracy] * 2, [r.ci_low, r.ci_high], color=color, lw=1.5)
            ax.scatter([r.delta_accuracy], [r.d_tree_minus_d_smooth], color=color, marker=marker, s=28, zorder=3,
                       edgecolors="white", linewidths=0.8)
            if r.n == 100:
                ax.annotate(r.dataset, (r.delta_accuracy, r.d_tree_minus_d_smooth), xytext=(4, 3),
                            textcoords="offset points", fontsize=7, color=MUTED)
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.axvline(0, color=MUTED, lw=0.8)
        ax.set_title("TabPFN v2" if model == "tabpfn_v2" else "TabPFN 3.5", fontsize=10, loc="left")
        ax.set_xlabel("Δ accuracy (trees − smooth), classic screen")
    axes[0].set_ylabel("D_tree − D_smooth\n(below 0: TabPFN closer to trees)")
    fig.suptitle("Does TabPFN resemble whichever family the data favors?  ● n=100  ■ n=500, 95% CI",
                 fontsize=10, x=0.02, ha="left")
    fig.savefig(FIGS / name)
    plt.close(fig)


def main():
    FIGS.mkdir(parents=True, exist_ok=True)
    frame = pd.concat([pd.read_csv(METRICS / "classic_synth.csv"), pd.read_csv(METRICS / "tabpfn_synth.csv")])
    table = synthetic_tests(frame)
    table.round(4).to_csv(METRICS / "hypotheses.csv", index=False)
    print(table[["hypothesis", "test", "mean_diff", "ci_low", "ci_high", "verdict"]].round(3).to_string(index=False))
    forest(table, "hypotheses.png")

    real = [METRICS / f"real_{f}_preds.csv.gz" for f in ("classic", "tabpfn")]
    if all(p.exists() for p in real):
        table = resemblance(pd.concat([pd.read_csv(p) for p in real]))
        table.round(4).to_csv(METRICS / "resemblance.csv", index=False)
        print(table.round(3).to_string(index=False))
        resemblance_plot(table, "resemblance.png")


if __name__ == "__main__":
    main()
