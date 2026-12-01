#!/usr/bin/env python
"""Build the two summary files behind the multi-page D3 explorer in interface/explorer.

Reads only committed files in results/metrics. Surfaces are not copied: the synthetic page
loads them from interface/data/seed0, which scripts/export_interface.py writes.

    python scripts/export_explorer.py            # writes interface/explorer/data/{summary,real}.json
"""
import argparse
import json
import math
from pathlib import Path

import pandas as pd

METRICS = ["accuracy", "log_loss", "far_field_confidence", "axis_alignment", "jump_share", "transition_width"]


def clean(v):
    """Make a pandas value JSON-safe: NaN becomes null, floats are rounded."""
    if hasattr(v, "item"):
        v = v.item()
    if isinstance(v, float):
        return None if math.isnan(v) else round(v, 4)
    return v


def records(df: pd.DataFrame) -> list[dict]:
    return [{k: clean(v) for k, v in r.items()} for r in df.to_dict(orient="records")]


def synthetic_summary(metrics: Path) -> dict:
    runs = pd.concat([pd.read_csv(metrics / f) for f in ("classic_synth.csv", "tabpfn_synth.csv")])
    keys = ["model", "dataset", "variant", "n"]
    means = runs.groupby(keys)[METRICS].mean()
    counts = runs.groupby(keys).size()
    rows = [[*k, int(counts[k]), *[clean(v) for v in row]] for k, row in zip(means.index, means.values)]
    return {
        "metrics": METRICS,
        "summary": rows,  # [model, dataset, variant, n, seeds, *METRICS], means over seeds
        "runs": {m: int(c) for m, c in runs.groupby("model").size().items()},
        # keep_default_na=False keeps the verdict "null" as text instead of NaN
        "hypotheses": records(pd.read_csv(metrics / "hypotheses.csv", keep_default_na=False)),
        "resemblance": records(pd.read_csv(metrics / "resemblance.csv", keep_default_na=False)),
    }


def real_summary(metrics: Path) -> dict:
    runs = pd.concat([pd.read_csv(metrics / f) for f in ("real_classic_runs.csv", "real_tabpfn_runs.csv")])
    seeds = {}
    for (ds, n, model), g in runs.groupby(["dataset", "n", "model"]):
        g = g.sort_values("seed")
        seeds[f"{ds}|{n}|{model}"] = {"acc": [round(v, 4) for v in g.accuracy], "ll": [round(v, 4) for v in g.log_loss],
                                      "sec": round(float(g.fit_predict_seconds.mean()), 3)}
    preds = pd.concat([pd.read_csv(metrics / f) for f in ("real_classic_preds.csv.gz", "real_tabpfn_preds.csv.gz")])
    preds = preds[preds.seed == 0].sort_values("i")
    by_split = {}
    for (ds, n), g in preds.groupby(["dataset", "n"]):
        first = g[g.model == g.model.iloc[0]]
        entry = {"y": first.y.astype(int).tolist()}
        for model, gm in g.groupby("model"):
            if gm.i.tolist() != first.i.tolist():
                raise ValueError(f"{ds} n={n}: {model} predicts a different set of test rows")
            entry[model] = [round(float(p), 3) for p in gm.p]
        by_split[f"{ds}|{n}"] = entry
    return {
        "screen": records(pd.read_csv(metrics / "real_screen.csv")),
        "studied": sorted(runs.dataset.unique()),
        "seeds": seeds,
        "preds": by_split,  # seed 0 only: true labels and every model's P(class 1) per test row
        "resemblance": records(pd.read_csv(metrics / "resemblance.csv", keep_default_na=False)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--metrics", type=Path, default=Path("results/metrics"))
    parser.add_argument("--dest", type=Path, default=Path("interface/explorer/data"))
    args = parser.parse_args()
    args.dest.mkdir(parents=True, exist_ok=True)
    for name, build in (("summary.json", synthetic_summary), ("real.json", real_summary)):
        path = args.dest / name
        path.write_text(json.dumps(build(args.metrics), separators=(",", ":")))
        print(f"wrote {path} ({path.stat().st_size / 1e3:.0f} KB)")


if __name__ == "__main__":
    main()
