"""Export the official CLRS bridge sampler to compact NumPy arrays.

Run this file with ``.clrs_venv``. The resulting files contain only inputs and
outputs, so the main PyTorch environment does not need JAX or TensorFlow.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import clrs
import numpy as np


def point(points, name):
    return next(value for value in points if value.name == name).data


def export(path: Path, *, samples: int, size: int, seed: int, batch_size: int = 32) -> None:
    sampler, _ = clrs.build_sampler("bridges", num_samples=samples, seed=seed, length=size)
    arrays = {"pos": [], "A": [], "adj": [], "is_bridge": []}
    remaining = samples
    while remaining:
        current = min(batch_size, remaining)
        feedback = sampler.next(batch_size=current)
        arrays["pos"].append(np.asarray(point(feedback.features.inputs, "pos"), dtype=np.float32))
        arrays["A"].append(np.asarray(point(feedback.features.inputs, "A"), dtype=np.float32))
        arrays["adj"].append(np.asarray(point(feedback.features.inputs, "adj"), dtype=np.bool_))
        arrays["is_bridge"].append(np.asarray(point(feedback.outputs, "is_bridge"), dtype=np.bool_))
        remaining -= current
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{name: np.concatenate(parts) for name, parts in arrays.items()})
    print(path, {name: value.shape for name, value in np.load(path).items()}, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", default="data/CLRS-Bridges")
    args = parser.parse_args()
    root = Path(args.output_root)
    export(root / "train.npz", samples=1000, size=16, seed=42)
    export(root / "val.npz", samples=128, size=16, seed=43)
    export(root / "test.npz", samples=128, size=64, seed=44, batch_size=8)


if __name__ == "__main__":
    main()
