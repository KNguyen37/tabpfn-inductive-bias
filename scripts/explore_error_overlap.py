#!/usr/bin/env python
"""Exploratory (not pre-registered): does TabPFN make tree-like *mistakes* on tree-favouring tables?

H4's resemblance D compares probabilities, so a model that is simply accurate looks like whichever family is
accurate. Here we compare error *patterns* instead. Per table, n, seed and TabPFN version:

  phi(m)    = Pearson correlation between TabPFN's error indicator and model m's, over the 300 test rows
              (an error is predicting the wrong class at threshold 0.5). Correlation removes the effect of each
              model's error rate: two models with different accuracy can still make the same or different mistakes.
  r(m)      = correlation between TabPFN's residual p - y and model m's (continuous version, defined on every table).
  stat      = mean over trees (RF, GBDT) minus mean over smooth models (SVM, MLP, GP), for phi and for r.

Positive stat: TabPFN errs like the trees. Reported as mean and 95% t-interval over the 10 seeds.

    python scripts/explore_error_overlap.py      # writes results/metrics/error_overlap.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

M = Path("results/metrics")
OUT = M / "error_overlap.csv"
TREES, SMOOTH = ("rf", "gbdt"), ("svm", "mlp", "gp")


def corr(a: np.ndarray, b: np.ndarray) -> float:
    if a.std() == 0 or b.std() == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def _nanmean(xs) -> float:
    xs = [x for x in xs if not np.isnan(x)]
    return float(np.mean(xs)) if xs else np.nan


def ci(x: np.ndarray):
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return (np.nan, np.nan, np.nan, len(x))
    m, se = x.mean(), x.std(ddof=1) / np.sqrt(len(x))
    h = stats.t.ppf(0.975, len(x) - 1) * se
    return (m, m - h, m + h, len(x))


def main():
    preds = pd.concat([pd.read_csv(M / "real_classic_preds.csv.gz"), pd.read_csv(M / "real_tabpfn_preds.csv.gz")])
    wide = preds.pivot_table(index=["dataset", "n", "seed", "i", "y"], columns="model", values="p").reset_index()
    roles = pd.read_csv(M / "resemblance.csv").drop_duplicates("dataset").set_index("dataset").role
    rows = []
    for (ds, n), g in wide.groupby(["dataset", "n"]):
        for tab in ("tabpfn_v2", "tabpfn_v35"):
            per_seed = {"phi": [], "r": [], "phi_tree": [], "phi_smooth": []}
            for _, s in g.groupby("seed"):
                y = s.y.to_numpy()
                err = {m: ((s[m].to_numpy() >= 0.5).astype(int) != y).astype(float) for m in (tab, *TREES, *SMOOTH)}
                res = {m: s[m].to_numpy() - y for m in (tab, *TREES, *SMOOTH)}
                pt = _nanmean([corr(err[tab], err[m]) for m in TREES])
                ps = _nanmean([corr(err[tab], err[m]) for m in SMOOTH])
                rt = np.mean([corr(res[tab], res[m]) for m in TREES])
                rs = np.mean([corr(res[tab], res[m]) for m in SMOOTH])
                per_seed["phi"].append(pt - ps)
                per_seed["phi_tree"].append(pt)
                per_seed["phi_smooth"].append(ps)
                per_seed["r"].append(rt - rs)
            phi, r = ci(np.array(per_seed["phi"], float)), ci(np.array(per_seed["r"], float))
            rows.append(dict(model=tab, dataset=ds, n=n, role=roles.get(ds, ""),
                             phi_tree=round(_nanmean(per_seed["phi_tree"]), 4),
                             phi_smooth=round(_nanmean(per_seed["phi_smooth"]), 4),
                             phi_diff=round(phi[0], 4), phi_ci_low=round(phi[1], 4), phi_ci_high=round(phi[2], 4),
                             phi_seeds=phi[3],
                             r_diff=round(r[0], 4), r_ci_low=round(r[1], 4), r_ci_high=round(r[2], 4)))
    out = pd.DataFrame(rows)

    def side(lo, hi):
        return "tree" if lo > 0 else "smooth" if hi < 0 else "neither"

    out["phi_closer_to"] = [side(a, b) for a, b in zip(out.phi_ci_low, out.phi_ci_high)]
    out["r_closer_to"] = [side(a, b) for a, b in zip(out.r_ci_low, out.r_ci_high)]
    out.to_csv(OUT, index=False)
    print(f"wrote {OUT}")
    print(out[["model", "dataset", "n", "role", "phi_tree", "phi_smooth", "phi_diff", "phi_ci_low", "phi_ci_high",
               "phi_closer_to", "r_diff", "r_closer_to"]].to_string(index=False))


if __name__ == "__main__":
    main()
