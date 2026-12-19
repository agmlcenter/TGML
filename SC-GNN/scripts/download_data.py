from __future__ import annotations

import argparse
from pathlib import Path

from scgnn.data import SUPPORTED_DATASETS, load_tu_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and cache TU graph datasets.")
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--datasets", nargs="+", default=list(SUPPORTED_DATASETS))
    args = parser.parse_args()
    for name in args.datasets:
        dataset = load_tu_dataset(args.root, name)
        print(f"{name}: {len(dataset)} graphs, {dataset.num_node_features} features, {dataset.num_classes} classes")


if __name__ == "__main__":
    main()

