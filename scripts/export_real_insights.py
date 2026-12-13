"""Build interface/explorer/data/real_insights.json for the Real data page.

Reads the committed per-row predictions (all 10 seeds, 300 test rows each) and computes, per dataset, n and
TabPFN version:
  * acts_like: on rows where the classic models split on the predicted class, which classic model's P(class 1)
    is closest to TabPFN's (share of those rows);
  * calibration: per model, accuracy within confidence bins, and expected calibration error per seed;
  * disagree: per classic model, rows where it and TabPFN predict different classes, and who was right.
Pure standard library, so it runs without the project's scientific stack.

Usage: python scripts/export_real_insights.py
"""
from __future__ import annotations

import csv
import gzip
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = [ROOT / "results/metrics/real_classic_preds.csv.gz", ROOT / "results/metrics/real_tabpfn_preds.csv.gz"]
OUT = ROOT / "interface/explorer/data/real_insights.json"
CLASSIC = ["gp", "svm", "logreg", "mlp", "knn", "rf", "gbdt"]
TABPFN = ["tabpfn_v35", "tabpfn_v2"]
MODELS = TABPFN + CLASSIC
BINS = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0001]  # confidence = max(p, 1 - p)


def t_ci(xs: list[float]) -> list[float]:
    """Mean and 95% t-interval over seeds (t for 9 degrees of freedom when 10 seeds)."""
    m = st.mean(xs)
    if len(xs) < 2:
        return [m, m, m]
    t = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262}.get(len(xs), 2.0)
    h = t * st.stdev(xs) / len(xs) ** 0.5
    return [round(m, 4), round(m - h, 4), round(m + h, 4)]


def main() -> None:
    # p[(dataset, n, seed)][model][i] and y[(dataset, n, seed)][i]
    p: dict = defaultdict(lambda: defaultdict(dict))
    y: dict = defaultdict(dict)
    for f in SRC:
        with gzip.open(f, "rt", newline="") as fh:
            for r in csv.DictReader(fh):
                key = (r["dataset"], int(r["n"]), int(r["seed"]))
                i = int(r["i"])
                p[key][r["model"]][i] = float(r["p"])
                y[key][i] = int(float(r["y"]))

    out: dict = {"bins": BINS[:-1] + [1.0], "cells": {}}
    by_cell: dict = defaultdict(list)
    for key in p:
        by_cell[(key[0], key[1])].append(key)

    for (ds, n), keys in sorted(by_cell.items()):
        cell: dict = {"seeds": len(keys), "rows_per_seed": len(y[keys[0]])}
        # Calibration, for every model.
        cal = {}
        for m in MODELS:
            hits = [[0, 0, 0.0] for _ in BINS[:-1]]  # rows, correct, sum of confidence
            eces = []
            for k in sorted(keys):
                seed_bins = [[0, 0, 0.0] for _ in BINS[:-1]]
                for i, pi in p[k][m].items():
                    conf = max(pi, 1 - pi)
                    b = next(j for j in range(len(BINS) - 1) if conf < BINS[j + 1])
                    ok = int((pi >= 0.5) == bool(y[k][i]))
                    for acc in (hits[b], seed_bins[b]):
                        acc[0] += 1
                        acc[1] += ok
                        acc[2] += conf
                tot = sum(b[0] for b in seed_bins)
                eces.append(sum(abs(b[1] / b[0] - b[2] / b[0]) * b[0] / tot for b in seed_bins if b[0]))
            accs = [st.mean(int((pi >= 0.5) == bool(y[k][i])) for i, pi in p[k][m].items()) for k in sorted(keys)]
            cal[m] = {
                "bins": [[b[0], round(b[1] / b[0], 4) if b[0] else None, round(b[2] / b[0], 4) if b[0] else None] for b in hits],
                "ece": t_ci(eces),
                "acc": t_ci(accs),
            }
        cell["calibration"] = cal

        for tv in TABPFN:
            # Acts like: contested rows only.
            near = defaultdict(int)
            contested = total = 0
            for k in keys:
                for i, pt in p[k][tv].items():
                    total += 1
                    vals = [p[k][c][i] for c in CLASSIC]
                    if min(vals) < 0.5 <= max(vals):
                        contested += 1
                        near[min(CLASSIC, key=lambda c: abs(p[k][c][i] - pt))] += 1
            # Disagreement with each classic model: who is right?
            dis = {}
            for c in CLASSIC:
                n_dis = t_right = c_right = 0
                per_seed = []
                for k in sorted(keys):
                    sd = st_ = 0
                    for i, pt in p[k][tv].items():
                        a, b = pt >= 0.5, p[k][c][i] >= 0.5
                        if a != b:
                            sd += 1
                            if a == bool(y[k][i]):
                                st_ += 1
                    n_dis += sd
                    t_right += st_
                    c_right += sd - st_
                    if sd:
                        per_seed.append(st_ / sd)
                dis[c] = {"n": n_dis, "tabpfn_right": t_right, "other_right": c_right,
                          "share_tabpfn_right": t_ci(per_seed) if per_seed else None}
            cell[tv] = {
                "acts_like": {c: round(near[c] / contested, 4) if contested else 0 for c in CLASSIC},
                "contested_share": round(contested / total, 4) if total else 0,
                "disagree": dis,
            }
        out["cells"][f"{ds}|{n}"] = cell

    OUT.write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size // 1024} KB, {len(out['cells'])} cells)")


if __name__ == "__main__":
    main()
