"""The frozen hypothesis tests (docs/PROJECT.md, docs/DECISIONS.md, freeze of Nov 30).

Every test is a paired per-seed difference: each model's metric is averaged over the named
cells within a seed, then differenced, giving one value per seed. Verdicts follow the
decision rule: supported or refuted when the 95% CI clears the margin, null when the CI lies
inside +/- margin, inconclusive otherwise.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

MARGIN = {"jump_share": 0.10, "axis_alignment": 0.03, "far_field_confidence": 0.05, "accuracy": 0.02}
TABPFN_VERSIONS = ("tabpfn_v2", "tabpfn_v35")
TREES, SMOOTH = ("rf", "gbdt"), ("svm", "mlp", "gp")
CLASSIC = ("logreg", "knn", "rf", "gbdt", "svm", "mlp", "gp")
# Roles from classic-model Delta only (DECISIONS.md, Nov 3); eeg_eye_state is provisional.
REAL_ROLES = {"covertype": "tree", "run_or_walk": "tree", "kdd_ipums_la_97_small": "tree",
              "california": "smooth", "eeg_eye_state": "smooth", "kc1": "smooth"}


def ci(values, level: float = 0.95):
    values = np.asarray(values, float)
    values = values[~np.isnan(values)]
    mean, sd = float(values.mean()), float(values.std(ddof=1))
    half = float(stats.t.ppf(0.5 + level / 2, len(values) - 1) * sd / np.sqrt(len(values)))
    return mean, mean - half, mean + half, (mean / sd if sd > 0 else float("nan")), len(values)


def verdict(low: float, high: float, direction: str, margin: float) -> str:
    if direction == "<":
        low, high = -high, -low
    if low > margin:
        return "supported"
    if high < -margin:
        return "refuted"
    if low > -margin and high < margin:
        return "null"
    return "inconclusive"


def per_seed(frame: pd.DataFrame, models, metric: str, **cells) -> pd.Series:
    """Mean of `metric` per seed over the given cells, averaged over `models` (NaNs dropped pairwise)."""
    rows = frame[frame.model.isin(models)]
    for column, allowed in cells.items():
        rows = rows[rows[column].isin(allowed)]
    by_model = rows.groupby(["model", "seed"])[metric].mean().unstack("model")
    return by_model.mean(axis=1)


def _row(test, hypothesis, metric, a, b, direction, margin, cells, note=""):
    diff = (a - b).dropna()
    mean, low, high, d, seeds = ci(diff.values)
    return {"hypothesis": hypothesis, "test": test, "metric": metric, "direction": direction, "margin": margin,
            "mean_diff": mean, "ci_low": low, "ci_high": high, "effect_size_d": d, "seeds": seeds,
            "verdict": verdict(low, high, direction, margin), "cells": cells, "note": note}


def synthetic_tests(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    clean = dict(variant=["clean"])
    for v in TABPFN_VERSIONS:
        if v not in set(frame.model):
            continue
        tag = "v2" if v == "tabpfn_v2" else "3.5"
        js = lambda models, **c: per_seed(frame, models, "jump_share", **{**clean, **c})
        aa = lambda models, **c: per_seed(frame, models, "axis_alignment", **{**clean, **c})
        rows.append(_row(f"{tag}: jump share − GP", "H1", "jump_share", js([v]), js(["gp"]), ">", 0.10, "clean"))
        rows.append(_row(f"{tag}: jump share − SVM", "H1", "jump_share", js([v]), js(["svm"]), ">", 0.10, "clean",
                         "SVM read second: its probabilities and decisions disagree at small n"))
        trees = (aa(["rf"]) + aa(["gbdt"])) / 2
        rows.append(_row(f"{tag}: axis alignment − trees", "H1", "axis_alignment", aa([v]), trees, "<", 0.03, "clean"))

        hard = dict(variant=["clean"], dataset=["spirals_tight", "checker_fine"], n=[200])
        best = max(CLASSIC, key=lambda m: per_seed(frame, [m], "accuracy", **hard).mean())
        rows.append(_row(f"{tag}: accuracy − best classic ({best})", "H2", "accuracy",
                         per_seed(frame, [v], "accuracy", **hard), per_seed(frame, [best], "accuracy", **hard),
                         "<", 0.02, "spirals_tight, checker_fine; n=200"))

        far = dict(variant=["clean"], n=[10, 30])
        ff = lambda models: per_seed(frame, models, "far_field_confidence", **far)
        rows.append(_row(f"{tag}: far-field − trees", "H3", "far_field_confidence", ff([v]),
                         (ff(["rf"]) + ff(["gbdt"])) / 2, "<", 0.05, "n in {10, 30}"))
        rows.append(_row(f"{tag}: far-field − GP", "H3", "far_field_confidence", ff([v]), ff(["gp"]),
                         ">", 0.05, "n in {10, 30}"))

    if set(TABPFN_VERSIONS) <= set(frame.model):
        new, old = TABPFN_VERSIONS[1], TABPFN_VERSIONS[0]
        for metric in ("jump_share", "axis_alignment"):
            rows.append(_row(f"3.5 − v2: {metric.replace('_', ' ')}", "H5", metric,
                             per_seed(frame, [new], metric, **clean), per_seed(frame, [old], metric, **clean),
                             ">", MARGIN[metric], "clean"))
        drop = {m: per_seed(frame, [m], "accuracy", **clean) - per_seed(frame, [m], "accuracy", variant=["rot45"])
                for m in (new, old)}
        rows.append(_row("3.5 − v2: rotation drop", "H5", "accuracy", drop[new], drop[old], ">", 0.02,
                         "accuracy(clean) − accuracy(rot45)"))
        stripes = dict(variant=["clean"], dataset=["stripes"], n=[60, 200])
        rows.append(_row("3.5 − v2: stripes accuracy", "H6", "accuracy",
                         per_seed(frame, [new], "accuracy", **stripes), per_seed(frame, [old], "accuracy", **stripes),
                         ">", 0.02, "stripes; n in {60, 200}"))
    table = pd.DataFrame(rows)
    return table.sort_values("hypothesis", kind="stable").reset_index(drop=True) if len(table) else table


def resemblance(preds: pd.DataFrame) -> pd.DataFrame:
    """H4: per dataset, n, TabPFN version: D_tree − D_smooth over seeds. Negative = closer to trees."""
    wide = preds.pivot_table(index=["dataset", "n", "seed", "i"], columns="model", values="p")
    rows = []
    for v in TABPFN_VERSIONS:
        if v not in wide.columns:
            continue
        d_tree = sum((wide[v] - wide[m]).abs() for m in TREES) / len(TREES)
        d_smooth = sum((wide[v] - wide[m]).abs() for m in SMOOTH) / len(SMOOTH)
        gap = (d_tree - d_smooth).groupby(["dataset", "n", "seed"]).mean()
        for (dataset, n), group in gap.groupby(["dataset", "n"]):
            mean, low, high, d, seeds = ci(group.values)
            role = REAL_ROLES.get(dataset, "alternate")
            closer = "tree" if high < 0 else "smooth" if low > 0 else "neither"
            rows.append({"model": v, "dataset": dataset, "n": n, "role": role, "d_tree_minus_d_smooth": mean,
                         "ci_low": low, "ci_high": high, "effect_size_d": d, "seeds": seeds, "closer_to": closer,
                         "matches_role": closer == role if role != "alternate" else None})
    return pd.DataFrame(rows)
