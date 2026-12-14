"""Result charts for the final report, drawn from committed result files only.

Usage: python scripts/paper_charts.py . paper/figures   (writes PDF vector charts)
"""
import csv, json, math, statistics as st, sys
from collections import defaultdict
from pathlib import Path
import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt

ROOT = Path(sys.argv[1])
OUT = Path(sys.argv[2])
M = ROOT / "results/metrics"
plt.rcParams.update({"font.family": "Arial", "font.size": 8, "axes.titlesize": 8.5, "axes.titleweight": "bold",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42,
                     "axes.titlelocation": "left"})
COL = {"tabpfn_v35": "#e0287d", "tabpfn_v2": "#7a3ff2", "gp": "#009c9c", "svm": "#2f6fe4", "logreg": "#5c7899",
       "mlp": "#139a4f", "knn": "#c98f00", "rf": "#ea6115", "gbdt": "#c4291c"}
NAME = {"tabpfn_v35": "TabPFN 3.5", "tabpfn_v2": "TabPFN v2", "gp": "Gaussian process", "svm": "SVM (RBF)",
        "logreg": "Logistic reg.", "mlp": "MLP", "knn": "k-NN", "rf": "Random forest", "gbdt": "Gradient boosting"}
MODELS = ["tabpfn_v35", "tabpfn_v2", "gp", "svm", "mlp", "logreg", "knn", "rf", "gbdt"]
CLASSIC = ["gp", "svm", "mlp", "logreg", "knn", "rf", "gbdt"]
VC = {"supported": "#139a4f", "refuted": "#c4291c", "null": "#8a8a94", "inconclusive": "#111114"}


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


# 1. Forest plot of the 16 frozen tests.
H = list(csv.DictReader(open(M / "hypotheses.csv", encoding="utf-8")))
fig, ax = plt.subplots(figsize=(7.0, 3.3))
for i, r in enumerate(H):
    y = len(H) - 1 - i
    mg, mu, lo, hi = (float(r[k]) for k in ("margin", "mean_diff", "ci_low", "ci_high"))
    c = VC[r["verdict"]]
    ax.add_patch(plt.Rectangle((-mg, y - 0.38), 2 * mg, 0.76, color="#d9d9e0", lw=0, zorder=0))
    ax.plot([lo, hi], [y, y], color=c, lw=3.2, solid_capstyle="round", zorder=2)
    ax.plot(mu, y, "o", color=c, ms=5.5, mec="white", mew=0.8, zorder=3)
    ax.text(0.64, y, r["verdict"], color=c, va="center", fontsize=7.5, fontweight="bold")
    if i and r["hypothesis"] != H[i - 1]["hypothesis"]:
        ax.axhline(y + 0.5, color="#cfcfd6", lw=0.6)
ax.set_yticks(range(len(H)))
ax.set_yticklabels([f"{r['hypothesis']}  {r['test']}" for r in reversed(H)], fontsize=7.5)
ax.axvline(0, color="#111114", lw=0.7)
ax.set_xlim(-0.32, 0.62)
ax.set_ylim(-0.6, len(H) - 0.4)
ax.set_xlabel("Paired difference, mean and 95% CI over 10 seeds (grey band: ±margin)")
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
save(fig, "c_tests")

# 2. Per-model shape metrics on clean synthetic cells where both TabPFN versions ran.
rows = list(csv.DictReader(open(M / "classic_synth.csv"))) + list(csv.DictReader(open(M / "tabpfn_synth.csv")))
key = lambda r: (r["dataset"], r["variant"], r["n"], r["seed"])
have = defaultdict(set)
for r in rows:
    have[key(r)].add(r["model"])
ok = {k for k, v in have.items() if {"tabpfn_v2", "tabpfn_v35"} <= v and k[1] == "clean"}
agg = defaultdict(lambda: defaultdict(list))
for r in rows:
    if key(r) not in ok:
        continue
    for m in ("accuracy", "jump_share", "axis_alignment"):
        try:
            v = float(r[m])
        except ValueError:
            continue
        if not math.isnan(v):
            agg[r["model"]][m].append(v)
    if r["n"] in ("10", "30"):
        agg[r["model"]]["far"].append(float(r["far_field_confidence"]))
panels = [("accuracy", "Accuracy (all n)", (0.5, 1.0)), ("jump_share", "Sharpness (jump share)", (0, 1.0)),
          ("axis_alignment", "Axis alignment", (0.75, 1.0)), ("far", "Far-field confidence (n ≤ 30)", (0.5, 1.0))]
fig, axs = plt.subplots(1, 4, figsize=(7.0, 2.0), sharey=True)
order = MODELS[::-1]
summary = {}
for ax, (k, title, lim) in zip(axs, panels):
    vals = [st.mean(agg[m][k]) for m in order]
    summary[k] = dict(zip(order, vals))
    ax.barh(range(len(order)), [v - lim[0] for v in vals], left=lim[0], color=[COL[m] for m in order], height=0.68)
    for y, v in enumerate(vals):
        ax.text(v + (lim[1] - lim[0]) * 0.02, y, f"{v:.2f}", va="center", fontsize=6.8)
    ax.set_xlim(lim[0], lim[1] + (lim[1] - lim[0]) * 0.18)
    ax.set_title(title)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
axs[0].set_yticks(range(len(order)))
axs[0].set_yticklabels([NAME[m] for m in order])
fig.subplots_adjust(wspace=0.12)
save(fig, "c_models")
json.dump({k: {m: round(v, 3) for m, v in d.items()} for k, d in summary.items()}, open(OUT / "c_models.json", "w"), indent=1)

# 3-5. Real data from the interface export (itself built from the committed prediction files).
R = json.load(open(ROOT / "interface/explorer/data/real_insights.json"))
screen = {r["dataset"]: r for r in csv.DictReader(open(M / "real_screen.csv")) if r["n"] == "100"}
role = {r["dataset"]: r["role"] for r in csv.DictReader(open(M / "resemblance.csv"))}
tables = sorted({k.split("|")[0] for k in R["cells"]}, key=lambda d: -float(screen[d]["delta_accuracy"]))
label = lambda d: d.replace("kdd_ipums_la_97_small", "kdd_ipums").replace("eeg_eye_state", "eeg_eye")

fig, ax = plt.subplots(figsize=(3.4, 2.5))
stack = ["rf", "gbdt", "knn", "logreg", "mlp", "svm", "gp"]
for y, d in enumerate(tables):
    al = R["cells"][f"{d}|100"]["tabpfn_v35"]["acts_like"]
    x = 0
    for c in stack:
        ax.barh(y, al[c], left=x, color=COL[c], height=0.7, lw=0)
        x += al[c]
    tree = al["rf"] + al["gbdt"]
    ax.text(1.02, y, f"{tree:.0%}", va="center", fontsize=7)
ax.set_yticks(range(len(tables)))
ax.set_yticklabels([f"{label(d)} ({role[d][0] if role[d] != 'alternate' else '–'})" for d in tables], fontsize=7.5)
ax.invert_yaxis()
ax.set_xlim(0, 1.13)
ax.set_xticks([0, .25, .5, .75, 1])
ax.set_xticklabels(["0", "25%", "50%", "75%", "100%"])
ax.text(1.02, -0.85, "trees", fontsize=7, fontweight="bold")
ax.set_xlabel("Share of contested rows where each model is closest")
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
handles = [plt.Rectangle((0, 0), 1, 1, color=COL[c]) for c in stack]
ax.legend(handles, [NAME[c] for c in stack], ncol=4, fontsize=6.6, frameon=False, loc="upper center",
          bbox_to_anchor=(0.45, -0.2), handlelength=1, columnspacing=0.8)
save(fig, "c_real_acts")

cell = R["cells"]["run_or_walk|100"]["calibration"]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.3), gridspec_kw={"width_ratios": [1, 1.25]})
a1.plot([0.5, 1], [0.5, 1], ls="--", color="#8a8a94", lw=0.8)
for m in ("rf", "tabpfn_v35"):
    b = [x for x in cell[m]["bins"] if x[1] is not None]
    a1.plot([x[2] for x in b], [x[1] for x in b], "-o", color=COL[m], ms=3.5, lw=1.4, label=NAME[m])
a1.set_xlim(0.5, 1.0); a1.set_ylim(0.4, 1.02)
a1.set_xlabel("How sure the model was"); a1.set_ylabel("How often it was right")
a1.set_title("Reliability (run_or_walk, 100 rows)")
a1.legend(frameon=False, fontsize=7.5, loc="upper left")
ece = sorted(MODELS, key=lambda m: cell[m]["ece"][0])
for y, m in enumerate(ece):
    e = cell[m]["ece"]
    a2.plot([e[1] * 100, e[2] * 100], [y, y], color=COL[m], lw=2.4, solid_capstyle="round")
    a2.plot(e[0] * 100, y, "o", color=COL[m], ms=5, mec="white", mew=0.7)
    a2.text(e[2] * 100 + 0.3, y, f"{e[0] * 100:.1f}", va="center", fontsize=7)
a2.set_yticks(range(len(ece))); a2.set_yticklabels([NAME[m] for m in ece]); a2.invert_yaxis()
a2.set_xlabel("Expected calibration error (percentage points; 95% CI over seeds)")
a2.set_title("Confidence error, all nine models")
a2.tick_params(axis="y", length=0); a2.spines["left"].set_visible(False)
fig.subplots_adjust(wspace=0.55)
save(fig, "c_calib")

fig, ax = plt.subplots(figsize=(3.4, 2.45))
import numpy as np
grid = np.full((len(tables), len(CLASSIC)), np.nan)
for i, d in enumerate(tables):
    dis = R["cells"][f"{d}|100"]["tabpfn_v35"]["disagree"]
    for j, c in enumerate(CLASSIC):
        if dis[c]["n"]:
            grid[i, j] = dis[c]["tabpfn_right"] / dis[c]["n"]
im = ax.imshow(grid, cmap="RdPu", vmin=0.3, vmax=1.0, aspect="auto")
for i in range(len(tables)):
    for j in range(len(CLASSIC)):
        v = grid[i, j]
        if not np.isnan(v):
            ax.text(j, i, f"{v * 100:.0f}", ha="center", va="center", fontsize=6.8, color="white" if v > 0.72 else "#111")
ax.set_xticks(range(len(CLASSIC))); ax.set_xticklabels(["GP", "SVM", "MLP", "LogReg", "k-NN", "RF", "GBDT"], fontsize=7)
ax.set_yticks(range(len(tables))); ax.set_yticklabels([label(d) for d in tables], fontsize=7.5)
ax.tick_params(length=0)
for s in ax.spines.values():
    s.set_visible(False)
cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
cb.ax.tick_params(labelsize=6.5); cb.outline.set_visible(False)
cb.set_label("% of disagreements TabPFN 3.5 got right", fontsize=6.8)
save(fig, "c_disagree")

# Real-data aggregates quoted in the text.
tot = clear = even = lose = 0
for k, v in R["cells"].items():
    for c in CLASSIC:
        s = v["tabpfn_v35"]["disagree"][c]["share_tabpfn_right"]
        if s is None:
            continue
        tot += 1
        clear += s[1] > 0.5
        lose += s[2] < 0.5
even = tot - clear - lose
print("disagreement comparisons", tot, "clear", clear, "even", even, "lose", lose)

# 6. Exploratory: does TabPFN share the mistakes of the winning family? (results/metrics/error_overlap.csv)
eo = list(csv.DictReader(open(M / "error_overlap.csv")))
ORDER_T = ["run_or_walk", "kdd_ipums_la_97_small", "covertype", "kc1", "eeg_eye_state", "california"]
SHORTDS = {"run_or_walk": "run_or_walk", "kdd_ipums_la_97_small": "kdd_ipums", "covertype": "covertype",
           "kc1": "kc1", "eeg_eye_state": "eeg_eye", "california": "california"}
ROLEC = {"tree": COL["rf"], "smooth": COL["gp"]}
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.1), sharey=True)
for ax, (key, title) in zip(axs, [("phi", "Error pattern: corr(errors), trees − smooth"),
                                  ("r", "Residual: corr(p − y), trees − smooth")]):
    ys, labels = [], []
    for i, d in enumerate(ORDER_T):
        for j, (m, n) in enumerate([(m, n) for m in ("tabpfn_v2", "tabpfn_v35") for n in ("100", "500")]):
            r = next(x for x in eo if x["dataset"] == d and x["model"] == m and x["n"] == n)
            y = i * 5 + j
            lo, hi, mid = float(r[f"{key}_ci_low"]), float(r[f"{key}_ci_high"]), float(r[f"{key}_diff"])
            c = ROLEC[r["role"]]
            ax.plot([lo, hi], [y, y], color=c, lw=1.4, solid_capstyle="round")
            ax.plot(mid, y, "o" if n == "100" else "s", color=c, ms=3.4, mfc=c if m == "tabpfn_v35" else "white",
                    mec=c, mew=0.9)
        ys.append(i * 5 + 1.5)
        labels.append(f"{SHORTDS[d]} ({r['role'][0]})")
    ax.axvline(0, color="#555", lw=0.6)
    ax.set_title(title)
    ax.set_xlim(-0.25, 0.45)
    ax.set_xlabel("> 0: TabPFN errs like the trees; < 0: like the smooth models", fontsize=6.8)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
axs[0].set_yticks(ys)
axs[0].set_yticklabels(labels)
axs[0].invert_yaxis()
fig.text(0.99, 1.0, "open: v2   filled: 3.5   circle: n=100   square: n=500   (t) tree-, (s) smooth-favouring",
         ha="right", va="bottom", fontsize=6.5, color="#444")
fig.subplots_adjust(wspace=0.08)
save(fig, "c_error_overlap")
