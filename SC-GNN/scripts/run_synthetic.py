from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np

from scgnn.data import make_bottleneck_dataset, make_hard_bottleneck_dataset
from scgnn.models import AnchorClassifier
from scgnn.rewiring import rewire_dataset
from scgnn.training import fit_classifier, stratified_indices
from scgnn.utils import confidence_interval_95, resolve_device, save_json, seed_everything


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default="gcn,gin,gat,diffwire,fosr,sdrf,degree_gate,local_gate,fixed_er,stopgrad,st_a,st_b,st_c,st_d")
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--graphs", type=int, default=600)
    parser.add_argument("--cross-edges", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--community-size", type=int, default=24)
    parser.add_argument("--signal-nodes", type=int, default=5)
    parser.add_argument("--signal-strength", type=float, default=0.6)
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--legacy", action="store_true")
    parser.add_argument("--rewire-iterations", type=int, default=20)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output-root", type=Path, default=Path("results"))
    args = parser.parse_args()
    device = resolve_device(args.device)
    output = {"config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()} | {"device": str(device)}, "results": {}}
    for k in args.cross_edges:
        if args.legacy:
            dataset = make_bottleneck_dataset(args.graphs, cross_edges=k, seed=700 + k)
        else:
            dataset = make_hard_bottleneck_dataset(
                args.graphs, community_size=args.community_size, cross_edges=k,
                signal_nodes=args.signal_nodes, signal_strength=args.signal_strength, seed=700 + k,
            )
        labels = np.asarray([int(graph.y.item()) for graph in dataset])
        output["results"][str(k)] = {}
        for model_name in args.models.split(","):
            model_name = model_name.strip()
            model_dataset = dataset
            if model_name in {"fosr", "sdrf"}:
                model_dataset = rewire_dataset(
                    dataset, model_name, iterations=args.rewire_iterations, seed=17,
                    cache_dir=args.data_root / "rewired",
                    dataset_name=f"synthetic_hard_k{k}",
                )
            runs = []
            for run in range(args.runs):
                seed = 1000 + run
                seed_everything(seed)
                model = AnchorClassifier(dataset[0].num_node_features, 2, model=model_name, hidden_channels=64, num_layers=args.layers)
                result = fit_classifier(model, model_dataset, stratified_indices(labels, seed), device=device, seed=seed,
                                        epochs=args.epochs, batch_size=32)
                runs.append(asdict(result))
            mean, ci = confidence_interval_95([item["test_accuracy"] for item in runs])
            output["results"][str(k)][model_name] = {"individual": runs, "accuracy_mean": mean, "accuracy_ci95": ci}
            print(f"cross_edges={k} {model_name}: accuracy={mean:.4f} +/- {ci:.4f}")
    save_json(args.output_root / "synthetic_bottleneck.json", output)


if __name__ == "__main__":
    main()

