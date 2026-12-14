#!/usr/bin/env python
"""Which classic model TabPFN acts like on the synthetic grids (seed 0), as in the explorer's acts-like view.

Reads the committed browser grids in interface/data/seed0 (100x100, uint8 probabilities) and reproduces the
explorer's computation exactly: a cell is *contested* when the seven classic models split on the class
(min < 0.5 <= max); there it goes to the classic model whose P(class 1) is closest to TabPFN's. A cell is
*novel* when TabPFN is more than 0.2 from every classic model. Seed 0 only, so the numbers are illustrative.

    python scripts/acts_like_synth.py   # writes results/metrics/acts_like_synth.csv
"""
import base64
import json
from pathlib import Path

import numpy as np
import pandas as pd

SRC, OUT = Path("interface/data/seed0"), Path("results/metrics/acts_like_synth.csv")
CLASSIC = ["gp", "svm", "logreg", "mlp", "knn", "rf", "gbdt"]


def grid(path: Path) -> np.ndarray:
    g = json.loads(path.read_text())
    return np.frombuffer(base64.b64decode(g["p_uint8_b64"]), dtype=np.uint8).astype(np.float32) / 255


def main():
    rows = []
    for tab in sorted(SRC.glob("*/*/n*/seed0/tabpfn_v*.json")):
        ds, variant, n = tab.parts[-5], tab.parts[-4], int(tab.parts[-3][1:])
        cl = np.stack([grid(tab.parent / f"{m}.json") for m in CLASSIC])
        t = grid(tab)
        dist = np.abs(cl - t)
        contested = (cl.min(0) < 0.5) & (cl.max(0) >= 0.5)
        nearest = dist.argmin(0)
        row = dict(dataset=ds, variant=variant, n=n, model=tab.stem, cells=t.size,
                   contested_share=round(float(contested.mean()), 4),
                   novel_share=round(float((dist.min(0) > 0.2).mean()), 4))
        for j, m in enumerate(CLASSIC):
            row[f"like_{m}"] = round(float((nearest[contested] == j).mean()), 4) if contested.any() else None
        rows.append(row)
    pd.DataFrame(rows).sort_values(["model", "dataset", "variant", "n"]).to_csv(OUT, index=False)
    print(f"wrote {OUT} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
