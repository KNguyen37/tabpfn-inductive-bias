#!/usr/bin/env python
"""Convert stored grids into small JSON files for the D3 interface.

Each file holds an INTERFACE_RES x INTERFACE_RES grid as base64-encoded uint8 values,
plus the run's metrics. See docs/DATA_CONTRACT.md for the browser-side format.

    python scripts/export_interface.py --dest interface/data/fixture \
        --datasets spirals_medium --variants clean --seeds 0
"""
import argparse
import base64
import json
from pathlib import Path

import numpy as np

from tabbias.contract import INTERFACE_RES, load_grid
from tabbias.synth import make_problem


def downsample(p: np.ndarray, res: int = INTERFACE_RES) -> np.ndarray:
    """Average over equal blocks; requires the grid size to be a multiple of res."""
    factor, remainder = divmod(p.shape[0], res)
    if remainder:
        raise ValueError(f"grid of {p.shape[0]} is not a multiple of {res}")
    return p.reshape(res, factor, res, factor).mean(axis=(1, 3))


def encode(p: np.ndarray) -> str:
    return base64.b64encode(np.round(np.clip(p, 0, 1) * 255).astype(np.uint8).tobytes()).decode()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", type=Path, default=Path("results"))
    parser.add_argument("--dest", type=Path, required=True)
    parser.add_argument("--datasets", nargs="*")
    parser.add_argument("--variants", nargs="*")
    parser.add_argument("--seeds", nargs="*", type=int)
    parser.add_argument("--packed", type=Path, nargs="*", default=[],
                        help="packed grid files from the Colab notebook (figure_grids_seed0.npz)")
    parser.add_argument("--metrics-csv", type=Path, nargs="*", default=[],
                        help="metric CSVs used when a grid has no run record (packed grids)")
    args = parser.parse_args()
    import pandas as pd

    columns = ("accuracy", "log_loss", "ece", "far_field_confidence",
               "jaggedness", "axis_alignment", "jump_share", "transition_width")
    table = {}
    for csv in args.metrics_csv:
        for row in pd.read_csv(csv).to_dict("records"):
            table[(row["dataset"], row["variant"], int(row["n"]), int(row["seed"]), row["model"])] = row

    def wanted(dataset, variant, seed):
        return not ((args.datasets and dataset not in args.datasets)
                    or (args.variants and variant not in args.variants) or (args.seeds and seed not in args.seeds))

    def clean(value):
        return None if value is None or (isinstance(value, float) and np.isnan(value)) else float(value)

    index, grids_root = [], args.src / "grids"
    for path in sorted(grids_root.rglob("*.npz")):
        dataset, variant, n_part, seed_part = path.relative_to(grids_root).parts[:4]
        n, seed, model = int(n_part[1:]), int(seed_part[4:]), path.stem
        if not wanted(dataset, variant, seed):
            continue
        p, half_width = load_grid(path)
        run = args.src / "runs" / path.relative_to(grids_root).with_suffix(".json")
        record = json.loads(run.read_text()) if run.exists() else {}
        record = record or table.get((dataset, variant, n, seed, model), {})
        metrics = {k: clean(record.get(k)) for k in columns}
        item = {"dataset": dataset, "variant": variant, "n": n, "seed": seed, "model": model}
        relative = Path(dataset, variant, n_part, seed_part, f"{model}.json")
        payload = {**item, "res": INTERFACE_RES, "half_width": half_width,
                   "p_uint8_b64": encode(downsample(p)), "metrics": metrics}
        destination = args.dest / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(payload))
        index.append({**item, "path": relative.as_posix()})

    for packed in args.packed:
        with np.load(packed) as data:
            for key in [k for k in data.files if "|" not in k]:
                dataset, variant, n_part, seed_part, model = key.split("/")
                n, seed = int(n_part[1:]), int(seed_part[4:])
                if not wanted(dataset, variant, seed):
                    continue
                record = table.get((dataset, variant, n, seed, model), {})
                item = {"dataset": dataset, "variant": variant, "n": n, "seed": seed, "model": model}
                relative = Path(dataset, variant, n_part, seed_part, f"{model}.json")
                payload = {**item, "res": INTERFACE_RES, "half_width": float(data[key + "|half_width"]),
                           "p_uint8_b64": encode(downsample(data[key].astype(np.float32))),
                           "metrics": {k: clean(record.get(k)) for k in columns}}
                destination = args.dest / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_text(json.dumps(payload))
                index.append({**item, "path": relative.as_posix()})

    # Context points: nested, so the first n rows are the context at size n.
    for dataset, variant, seed in sorted({(i["dataset"], i["variant"], i["seed"]) for i in index}):
        problem = make_problem(dataset, variant, seed)
        relative = Path(dataset, variant, f"seed{seed}", "points.json")
        (args.dest / relative).parent.mkdir(parents=True, exist_ok=True)
        (args.dest / relative).write_text(json.dumps({
            "x": np.round(problem.X_context[:, 0], 4).tolist(), "y": np.round(problem.X_context[:, 1], 4).tolist(),
            "label": problem.y_context.astype(int).tolist()}))

    index.sort(key=lambda i: (i["dataset"], i["variant"], i["n"], i["seed"], i["model"]))
    args.dest.mkdir(parents=True, exist_ok=True)
    (args.dest / "index.json").write_text(json.dumps(index, indent=0))
    print(f"exported {len(index)} grids to {args.dest}")


if __name__ == "__main__":
    main()
