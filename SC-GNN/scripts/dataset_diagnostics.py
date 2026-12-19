from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from scgnn.data import SUPPORTED_DATASETS, load_tu_dataset
from scgnn.diagnostics import graph_diagnostics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output-root", type=Path, default=Path("results"))
    parser.add_argument("--datasets", nargs="+", default=list(SUPPORTED_DATASETS))
    args = parser.parse_args()
    rows = []
    for name in args.datasets:
        dataset = load_tu_dataset(args.data_root, name)
        values = [graph_diagnostics(graph) for graph in dataset]
        summary = {"dataset": name, "graphs": len(dataset)}
        for key in values[0]:
            arr = np.asarray([item[key] for item in values], dtype=float)
            summary[f"{key}_mean"] = float(np.nanmean(arr))
            summary[f"{key}_median"] = float(np.nanmedian(arr))
        rows.append(summary)
    frame = pd.DataFrame(rows)
    args.output_root.mkdir(parents=True, exist_ok=True)
    path = args.output_root / "dataset_diagnostics.csv"
    frame.to_csv(path, index=False)
    print(frame.to_string(index=False))
    print(f"Saved {path}")


if __name__ == "__main__":
    main()

