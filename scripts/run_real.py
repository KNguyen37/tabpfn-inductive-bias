#!/usr/bin/env python
"""Fit models on the chosen real datasets and keep every test prediction (Issue #9).

Predictions are kept so that resemblance D (how close TabPFN is to trees vs. smooth models)
can be computed on identical test points: the split depends only on the dataset, n and seed,
so the classic run (local) and the TabPFN run (Colab) see the same rows.

    python scripts/run_real.py --family classic                 # local
    python scripts/run_real.py --family tabpfn --out <drive>    # Colab only

Resumable: one JSON per (dataset, n, seed, model) under <out>/real_runs/; finished fits are skipped.
Writes results/metrics/real_<family>_runs.csv (one row per fit) and
results/metrics/real_<family>_preds.csv.gz (one row per test point).
"""
import argparse
import json
import os
import time
import traceback
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

from tabbias.contract import SEEDS
from tabbias.realdata import SCREEN_N, load, make_split

# Six proposed in DECISIONS.md (Nov 3), plus the two named alternates, so a swap needs no rerun.
REAL_DATASETS = ("covertype", "run_or_walk", "kdd_ipums_la_97_small", "california", "eeg_eye_state", "kc1",
                 "electricity", "banknote")


def use_certifi():
    try:
        import certifi
    except ImportError:
        return
    os.environ.setdefault("SSL_CERT_FILE", certifi.where())


def csv_list(cast):
    return lambda text: [cast(x) for x in text.split(",")]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--family", choices=["classic", "tabpfn"], required=True)
    parser.add_argument("--models", type=csv_list(str))
    parser.add_argument("--datasets", type=csv_list(str), default=list(REAL_DATASETS))
    parser.add_argument("--ns", type=csv_list(int), default=list(SCREEN_N))
    parser.add_argument("--seeds", type=csv_list(int), default=list(SEEDS))
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--cache", type=Path, default=Path("data/openml"))
    parser.add_argument("--metrics-dir", type=Path, default=Path("results/metrics"))
    args = parser.parse_args()
    use_certifi()

    if args.family == "classic":
        from tabbias.classic import CLASSIC_MODELS, make_classic

        models, factory, device = args.models or list(CLASSIC_MODELS), make_classic, "cpu"
    else:
        from tabbias.tabpfn_models import make_tabpfn, require_colab_gpu

        require_colab_gpu()
        import torch

        models = args.models or ["tabpfn_v2", "tabpfn_v35"]
        factory, device = make_tabpfn, torch.cuda.get_device_name(0).replace(" ", "_")

    root = args.out / "real_runs"
    failed = 0
    for name in args.datasets:
        try:
            X, y = load(name, args.cache)
        except Exception:
            failed += 1
            print(f"{name}: LOAD FAILED\n{traceback.format_exc()}", flush=True)
            continue
        for n in args.ns:
            started, done = time.perf_counter(), 0
            for seed in args.seeds:
                split = None
                for model in models:
                    path = root / name / f"n{n}" / f"seed{seed}" / f"{model}.json"
                    if path.exists():
                        continue
                    if split is None:
                        split = make_split(X, y, n, seed)
                    X_tr, y_tr, X_te, y_te = split
                    try:
                        t0 = time.perf_counter()
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            p = factory(model, seed).fit(X_tr, y_tr).predict_proba(X_te)[:, 1]
                        record = {
                            "dataset": name, "n": n, "seed": seed, "model": model, "device": device,
                            "accuracy": float(((p >= 0.5).astype(int) == y_te).mean()),
                            "log_loss": float(log_loss(y_te, np.clip(p, 1e-6, 1 - 1e-6), labels=[0, 1])),
                            "fit_predict_seconds": time.perf_counter() - t0,
                            "y": y_te.astype(int).tolist(), "p": np.round(p, 6).tolist(),
                        }
                        path.parent.mkdir(parents=True, exist_ok=True)
                        tmp = path.with_suffix(".tmp")
                        tmp.write_text(json.dumps(record))
                        tmp.replace(path)
                        done += 1
                    except Exception:
                        failed += 1
                        log = root / "failures.log"
                        log.parent.mkdir(parents=True, exist_ok=True)
                        with log.open("a") as handle:
                            handle.write(f"--- {name} n={n} seed={seed} {model}\n{traceback.format_exc()}\n")
            print(f"{name} n={n}: {done} fits in {time.perf_counter() - started:.1f}s, failed so far={failed}",
                  flush=True)

    records = [json.loads(p.read_text()) for p in sorted(root.rglob("*.json"))]
    records = [r for r in records if r["model"] in models]
    runs = pd.DataFrame([{k: v for k, v in r.items() if k not in ("y", "p")} for r in records])
    preds = pd.DataFrame([
        {"dataset": r["dataset"], "n": r["n"], "seed": r["seed"], "model": r["model"], "i": i, "y": yi, "p": pi}
        for r in records for i, (yi, pi) in enumerate(zip(r["y"], r["p"]))
    ])
    args.metrics_dir.mkdir(parents=True, exist_ok=True)
    order = ["dataset", "n", "seed", "model"]
    runs.sort_values(order).round(6).to_csv(args.metrics_dir / f"real_{args.family}_runs.csv", index=False)
    preds.sort_values(order + ["i"]).to_csv(args.metrics_dir / f"real_{args.family}_preds.csv.gz", index=False)
    print(f"{len(runs)} fits written; {failed} failures")


if __name__ == "__main__":
    main()
