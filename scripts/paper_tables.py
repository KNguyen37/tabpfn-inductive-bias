#!/usr/bin/env python
"""LaTeX tables for the paper's appendix, built only from committed files.

    python scripts/paper_tables.py      # writes paper/tables/*.tex

Sources: results/metrics/{classic,tabpfn}_synth.csv, hypotheses.csv, resemblance.csv, real_screen.csv,
real_{classic,tabpfn}_runs.csv, acts_like_synth.csv and interface/explorer/data/real_insights.json.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

M, OUT = Path("results/metrics"), Path("paper/tables")
MODELS = ["tabpfn_v2", "tabpfn_v35", "gp", "svm", "mlp", "logreg", "knn", "rf", "gbdt"]
CLASSIC = ["gp", "svm", "mlp", "logreg", "knn", "rf", "gbdt"]
SHORT = {"tabpfn_v2": "v2", "tabpfn_v35": "3.5", "gp": "GP", "svm": "SVM", "mlp": "MLP", "logreg": "LR",
         "knn": "$k$-NN", "rf": "RF", "gbdt": "GBDT"}
DS = ["moons", "circles", "xor", "spirals_loose", "spirals_medium", "spirals_tight", "stripes", "checker_fine"]
DSN = {"moons": "moons", "circles": "circles", "xor": "XOR", "spirals_loose": "spir.\\ loose",
       "spirals_medium": "spir.\\ med.", "spirals_tight": "spir.\\ tight", "stripes": "stripes",
       "checker_fine": "checker"}
REAL = ["run_or_walk", "kdd_ipums_la_97_small", "covertype", "electricity", "kc1", "eeg_eye_state", "california",
        "banknote"]


def tex(s) -> str:
    return str(s).replace("_", "\\_").replace("%", "\\%").replace("−", "$-$")


def num(v, d=3, sign=False) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "--"
    s = f"{v:+.{d}f}" if sign else f"{v:.{d}f}"
    return s.replace("-", "$-$")


def write(name: str, body: str):
    (OUT / f"{name}.tex").write_text(body)
    print("wrote", OUT / f"{name}.tex")


def tabular(cols: str, header: list[str], rows: list[list[str]], size="\\footnotesize") -> str:
    lines = [size, f"\\begin{{tabular}}{{{cols}}}", "\\toprule", " & ".join(header) + " \\\\", "\\midrule"]
    lines += [" & ".join(r) + " \\\\" for r in rows]
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def synth():
    a = pd.concat([pd.read_csv(M / "classic_synth.csv"), pd.read_csv(M / "tabpfn_synth.csv")])
    clean = a[a.variant == "clean"]
    # Per-metric model x dataset tables (clean; means over seeds and the sizes named).
    for metric, label, ns in [("accuracy", "Accuracy", (10, 30, 60, 200)), ("jump_share", "Jump share", (10, 30, 60, 200)),
                              ("axis_alignment", "Axis alignment", (10, 30, 60, 200)),
                              ("far_field_confidence", "Far-field confidence", (10, 30))]:
        x = clean[clean.n.isin(ns)].groupby(["model", "dataset"])[metric].mean().unstack()
        rows = [[SHORT[m]] + [num(x.loc[m, d], 2) for d in DS] for m in MODELS]
        write(f"synth_{metric}", tabular("l" + "r" * len(DS), [label] + [DSN[d] for d in DS], rows))
    # Growth with n: accuracy and far-field confidence by model.
    for metric in ("accuracy", "far_field_confidence"):
        x = clean.groupby(["model", "n"])[metric].mean().unstack()
        rows = [[SHORT[m]] + [num(x.loc[m, n], 3) for n in (10, 30, 60, 200)] for m in MODELS]
        write(f"growth_{metric}", tabular("lrrrr", ["Model", "$n{=}10$", "30", "60", "200"], rows))
    # Run accounting for TabPFN.
    t = pd.read_csv(M / "tabpfn_synth.csv")
    cnt = t.groupby(["dataset", "variant"]).size().unstack().reindex(DS).fillna(0).astype(int)
    rows = [[DSN[d]] + [str(cnt.loc[d, v]) for v in ("clean", "noise10", "noise20", "rot45")] + [str(cnt.loc[d].sum())]
            for d in DS]
    rows.append(["total"] + [str(cnt[v].sum()) for v in ("clean", "noise10", "noise20", "rot45")] + [str(cnt.values.sum())])
    write("runs_tabpfn", tabular("lrrrrr", ["Dataset", "clean", "noise10", "noise20", "rot45", "all"], rows))
    dev = t.device.value_counts()
    timing = t.groupby("model")[["fit_seconds", "predict_seconds"]].median()
    (OUT / "runs_note.tex").write_text(
        f"Devices: {', '.join(f'{tex(k)} ({v:,})' for k, v in dev.items())}. Median fit/predict seconds per run: "
        + "; ".join(f"{SHORT[m]} {timing.loc[m, 'fit_seconds']:.2f}/{timing.loc[m, 'predict_seconds']:.2f}"
                    for m in timing.index) + ".\n")
    # Undefined metric values.
    und = a.groupby("model")[["axis_alignment", "jump_share"]].agg(lambda s: int(s.isna().sum()))
    rows = [[SHORT[m], str(und.loc[m, "axis_alignment"]), str(und.loc[m, "jump_share"])] for m in MODELS]
    write("undefined", tabular("lrr", ["Model", "axis align.", "jump share"], rows))


def tests():
    h = pd.read_csv(M / "hypotheses.csv", keep_default_na=False)
    rows = [[r.hypothesis, tex(r.test), num(r.mean_diff, 3, True), f"[{num(r.ci_low)}, {num(r.ci_high)}]",
             num(r.margin, 2), num(r.effect_size_d, 1), r.verdict] for r in h.itertuples()]
    write("tests", tabular("llrrrrl", ["", "Paired difference (per seed)", "Mean", "95\\% CI", "Margin", "$d$",
                                       "Verdict"], rows))


def real():
    s = pd.read_csv(M / "real_screen.csv")
    sc = s[s.status == "screened"]
    meta = s.drop_duplicates("dataset").set_index("dataset")
    rows = []
    for d in sorted(sc.dataset.unique(), key=lambda d: -sc[(sc.dataset == d) & (sc.n == 100)].delta_accuracy.sum()):
        cells = []
        for n in (100, 500):
            r = sc[(sc.dataset == d) & (sc.n == n)]
            if r.empty:
                cells.append("--")
                continue
            r = r.iloc[0]
            side = "T" if r.delta_accuracy_ci_low > 0 else "S" if r.delta_accuracy_ci_high < 0 else ""
            cells.append(f"{num(r.delta_accuracy, 3, True)} {side}")
        bold = "\\textbf{" + tex(d) + "}" if d in REAL else tex(d)
        rows.append([bold, f"{int(meta.loc[d, 'rows']):,}", str(int(meta.loc[d, 'numeric_features'])),
                     tex(meta.loc[d, "origin"]), *cells])
    write("screen", tabular("lrrlrr", ["Dataset", "Rows", "Feat.", "Origin", "$\\Delta$, $n{=}100$",
                                       "$\\Delta$, $n{=}500$"], rows, "\\scriptsize"))
    ex = s[~s.status.isin(["screened"]) & ~s.status.str.startswith("skipped")].drop_duplicates("dataset")
    write("screen_excluded", tabular("ll", ["Dataset", "Reason"],
                                     [[tex(r.dataset), tex(r.status.replace("excluded: ", ""))] for r in ex.itertuples()],
                                     "\\scriptsize"))
    runs = pd.concat([pd.read_csv(M / "real_classic_runs.csv"), pd.read_csv(M / "real_tabpfn_runs.csv")])
    acc = runs.groupby(["dataset", "n", "model"]).accuracy.mean().unstack()
    rows = []
    for d in REAL:
        for n in (100, 500):
            v = acc.loc[(d, n)]
            best = v.max()
            rows.append([tex(d) if n == 100 else "", str(n)] +
                        [("\\textbf{" + num(v[m]) + "}") if abs(v[m] - best) < 5e-4 else num(v[m]) for m in MODELS])
    write("real_accuracy", tabular("lr" + "r" * len(MODELS), ["Dataset", "$n$"] + [SHORT[m] for m in MODELS], rows,
                                   "\\scriptsize"))
    r = pd.read_csv(M / "resemblance.csv", keep_default_na=False)
    rows = []
    for d in REAL:
        for n in (100, 500):
            cells = []
            for m in ("tabpfn_v2", "tabpfn_v35"):
                x = r[(r.dataset == d) & (r.n == n) & (r.model == m)].iloc[0]
                cells += [f"{num(x.d_tree_minus_d_smooth, 3, True)} [{num(x.ci_low)}, {num(x.ci_high)}]", x.closer_to]
            role = r[(r.dataset == d)].role.iloc[0]
            rows.append([tex(d) if n == 100 else "", role if n == 100 else "", str(n)] + cells)
    write("resemblance", tabular("llrlllr"[:3] + "llll", ["Dataset", "Role", "$n$", "v2: $D_T-D_S$ [CI]", "closer",
                                                         "3.5: $D_T-D_S$ [CI]", "closer"], rows, "\\scriptsize"))
    ins = json.load(open("interface/explorer/data/real_insights.json"))["cells"]
    rows = []
    for d in REAL:
        for n in (100, 500):
            cal = ins[f"{d}|{n}"]["calibration"]
            e = {m: cal[m]["ece"][0] * 100 for m in MODELS}
            best = min(e.values())
            rows.append([tex(d) if n == 100 else "", str(n)] +
                        [("\\textbf{" + f"{e[m]:.1f}" + "}") if e[m] == best else f"{e[m]:.1f}" for m in MODELS])
    write("real_ece", tabular("lr" + "r" * len(MODELS), ["Dataset", "$n$"] + [SHORT[m] for m in MODELS], rows,
                              "\\scriptsize"))
    rows = []
    for d in REAL:
        dis = ins[f"{d}|500"]["tabpfn_v35"]["disagree"]
        rows.append([tex(d)] + [f"{round(100 * dis[m]['tabpfn_right'] / dis[m]['n'])} ({dis[m]['n']})"
                                if dis[m]["n"] else "--" for m in CLASSIC])
    write("real_disagree500", tabular("l" + "r" * len(CLASSIC), ["Dataset"] + [SHORT[m] for m in CLASSIC], rows,
                                      "\\scriptsize"))
    # Contested rows (classic models split on the class): share where TabPFN is closest to a tree model,
    # by the role fixed from the classic screen. Also: disagreement verdicts over all comparisons.
    roles = r.drop_duplicates("dataset").set_index("dataset").role
    rows = []
    for m in ("tabpfn_v2", "tabpfn_v35"):
        for n in (100, 500):
            share = {g: np.mean([ins[f"{d}|{n}"][m]["acts_like"]["rf"] + ins[f"{d}|{n}"][m]["acts_like"]["gbdt"]
                                 for d in REAL if roles[d] == g]) for g in ("tree", "smooth")}
            ver = {"clear": 0, "even": 0, "worse": 0}
            for d in REAL:
                for c in CLASSIC:
                    ci = ins[f"{d}|{n}"][m]["disagree"][c]["share_tabpfn_right"]
                    if ci:
                        ver["clear" if ci[1] > 0.5 else "worse" if ci[2] < 0.5 else "even"] += 1
            rows.append([SHORT[m], str(n), f"{100 * share['tree']:.0f}\\%", f"{100 * share['smooth']:.0f}\\%",
                         str(ver["clear"]), str(ver["even"]), str(ver["worse"])])
    write("real_role_summary", tabular("lrrrrrr", ["TabPFN", "$n$", "tree-like, tree tables", "tree-like, smooth tables",
                                                   "TabPFN right", "even", "classic right"], rows, "\\scriptsize"))


def error_overlap():
    e = pd.read_csv(M / "error_overlap.csv", keep_default_na=False)
    rows = []
    for d in REAL:
        for n in (100, 500):
            cells = []
            for m in ("tabpfn_v2", "tabpfn_v35"):
                x = e[(e.dataset == d) & (e.n == n) & (e.model == m)].iloc[0]
                f = lambda v: num(float(v), 3, True) if v != "" else "--"
                g = lambda v: num(float(v)) if v != "" else "--"
                cells += [f"{f(x.phi_diff)} [{g(x.phi_ci_low)}, {g(x.phi_ci_high)}]",
                          f"{f(x.r_diff)} [{g(x.r_ci_low)}, {g(x.r_ci_high)}]"]
            rows.append([tex(d) if n == 100 else "", (e[e.dataset == d].role.iloc[0]) if n == 100 else "", str(n)]
                        + cells)
    write("error_overlap", tabular("llrllll", ["Dataset", "Role", "$n$", "v2: $\\phi_T-\\phi_S$", "v2: $r_T-r_S$",
                                               "3.5: $\\phi_T-\\phi_S$", "3.5: $r_T-r_S$"], rows, "\\scriptsize"))


def acts():
    x = pd.read_csv(M / "acts_like_synth.csv")
    x = x[(x.variant == "clean") & (x.n == 60) & (x.model == "tabpfn_v35")].set_index("dataset")
    rows = [[DSN[d], f"{100 * x.loc[d, 'contested_share']:.0f}"] +
            [f"{100 * x.loc[d, f'like_{m}']:.0f}" for m in CLASSIC] + [f"{100 * x.loc[d, 'novel_share']:.1f}"]
            for d in DS]
    write("acts_synth", tabular("lr" + "r" * len(CLASSIC) + "r",
                                ["Dataset", "contested"] + [SHORT[m] for m in CLASSIC] + ["novel"], rows,
                                "\\scriptsize"))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    synth()
    tests()
    real()
    acts()
    error_overlap()
