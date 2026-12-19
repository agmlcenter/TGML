from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np

from scgnn.data import make_c3_expressivity_dataset
from scgnn.models import GraphClassifier
from scgnn.training import fit_classifier, stratified_indices
from scgnn.utils import confidence_interval_95, resolve_device, save_json, seed_everything


def main() -> None:
    parser = argparse.ArgumentParser(description="C3: distinguish cubic graphs with different biconnectivity.")
    parser.add_argument("--models", default="gcn,gin,gat,fixed_er,st_a,st_c,st_d")
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--graphs", type=int, default=400)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-root", type=Path, default=Path("results_v2"))
    args = parser.parse_args()
    device = resolve_device(args.device)
    dataset = make_c3_expressivity_dataset(args.graphs, seed=31)
    labels = np.asarray([int(graph.y.item()) for graph in dataset])
    output = {"config": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}, "results": {}}
    for model_name in args.models.split(","):
        model_name = model_name.strip()
        runs = []
        for run in range(args.runs):
            seed = 3000 + run
            seed_everything(seed)
            # Mean+max exposes differences in the distribution of structural
            # node states while remaining 1-WL-invariant for standard MPNNs.
            model = GraphClassifier(
                1, 2, model=model_name, hidden_channels=32, num_layers=3,
                dropout=0.1, readout="mean_max",
            )
            result = fit_classifier(
                model, dataset, stratified_indices(labels, seed), device=device,
                seed=seed, epochs=args.epochs, batch_size=32,
            )
            runs.append(asdict(result))
        mean, ci = confidence_interval_95([item["test_accuracy"] for item in runs])
        output["results"][model_name] = {"individual": runs, "accuracy_mean": mean, "accuracy_ci95": ci}
        print(f"{model_name}: accuracy={mean:.4f} +/- {ci:.4f}")
    save_json(args.output_root / "c3_expressivity.json", output)


if __name__ == "__main__":
    main()
