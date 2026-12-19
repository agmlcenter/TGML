from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from scgnn.data import load_tu_dataset
from scgnn.models import GraphClassifier
from scgnn.rewiring import rewire_dataset
from scgnn.training import fit_classifier, stratified_indices
from scgnn.utils import confidence_interval_95, resolve_device, save_json, seed_everything


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="PROTEINS")
    parser.add_argument("--models", default="gcn,gin,gat,diffwire,fosr,sdrf,degree_gate,local_gate,fixed_er,fixed_feature,random_er,stopgrad,st_a,st_b,st_c,st_d")
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--rewire-iterations", type=int, default=20)
    parser.add_argument("--tuning-file", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output-root", type=Path, default=Path("results"))
    parser.add_argument("--resume", action="store_true", help="Continue completed model runs from the output JSON.")
    args = parser.parse_args()
    device = resolve_device(args.device)
    dataset = load_tu_dataset(args.data_root, args.dataset)
    labels = np.asarray([int(graph.y.item()) for graph in dataset])
    tuning = json.loads(args.tuning_file.read_text()) if args.tuning_file else {}
    output_path = args.output_root / f"{args.dataset.lower()}_graph_classification.json"
    config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items() if key != "resume"
    } | {"device": str(device)}
    if args.resume and output_path.exists():
        all_results = json.loads(output_path.read_text(encoding="utf-8"))
        for key in ("dataset", "runs", "epochs", "batch_size", "models"):
            if all_results.get("config", {}).get(key) != config[key]:
                raise ValueError(
                    f"Cannot resume: saved {key}={all_results.get('config', {}).get(key)!r}, "
                    f"requested {config[key]!r}."
                )
        print(f"Resuming checkpoint: {output_path}")
    else:
        all_results = {"config": config, "runs": {}}
        save_json(output_path, all_results)
    for model_name in args.models.split(","):
        model_name = model_name.strip()
        model_dataset = dataset
        if model_name in {"fosr", "sdrf"}:
            model_dataset = rewire_dataset(
                dataset, model_name, iterations=args.rewire_iterations, seed=17,
                cache_dir=args.data_root / "rewired", dataset_name=args.dataset,
            )
        selected = tuning.get("best", {}).get(model_name, {})
        hidden = int(selected.get("hidden", args.hidden))
        layers = int(selected.get("layers", args.layers))
        dropout = float(selected.get("dropout", args.dropout))
        learning_rate = float(selected.get("learning_rate", args.learning_rate))
        weight_decay = float(selected.get("weight_decay", args.weight_decay))
        results = all_results["runs"].get(model_name, {}).get("individual", [])
        if len(results) > args.runs:
            raise ValueError(f"Checkpoint has too many runs for {model_name}.")
        for run in range(len(results), args.runs):
            seed = 1000 + run
            seed_everything(seed)
            split = stratified_indices(labels, seed)
            model = GraphClassifier(dataset.num_node_features, dataset.num_classes, model=model_name,
                                    hidden_channels=hidden, num_layers=layers, dropout=dropout, heads=args.heads)
            result = fit_classifier(model, model_dataset, split, device=device, seed=seed, epochs=args.epochs,
                                    batch_size=args.batch_size, learning_rate=learning_rate, weight_decay=weight_decay)
            results.append(asdict(result))
            print(f"{model_name} run={run + 1}/{args.runs} acc={result.test_accuracy:.4f} f1={result.test_macro_f1:.4f}")
            accuracy = [item["test_accuracy"] for item in results]
            mean, ci = confidence_interval_95(accuracy)
            all_results["runs"][model_name] = {"individual": results, "accuracy_mean": mean, "accuracy_ci95": ci}
            save_json(output_path, all_results)
        accuracy = [item["test_accuracy"] for item in results]
        mean, ci = confidence_interval_95(accuracy)
        all_results["runs"][model_name] = {"individual": results, "accuracy_mean": mean, "accuracy_ci95": ci}
        save_json(output_path, all_results)
        print(f"{model_name}: accuracy={mean:.4f} +/- {ci:.4f} (95% CI)")


if __name__ == "__main__":
    main()

