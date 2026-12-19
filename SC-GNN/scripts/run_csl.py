from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import torch
from torch_geometric.datasets import GNNBenchmarkDataset

from scgnn.data import csl_splits
from scgnn.models import GraphClassifier
from scgnn.training import fit_classifier
from scgnn.utils import confidence_interval_95, resolve_device, save_json, seed_everything


def load_csl(root: Path) -> list:
    """Load CSL and supply the constant features required by the benchmark."""
    dataset = GNNBenchmarkDataset(str(root), name="CSL")
    graphs = []
    for item in dataset:
        graph = item.clone()
        graph.x = torch.ones((graph.num_nodes, 1), dtype=torch.float32)
        graph.y = graph.y.view(1).long()
        graphs.append(graph)
    return graphs


def main() -> None:
    parser = argparse.ArgumentParser(description="CSL structural graph-classification benchmark.")
    parser.add_argument("--models", default="gcn,gin,gat,fixed_er,st_a,st_c,st_d")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=30)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output-root", type=Path, default=Path("results_v2/csl"))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    device = resolve_device(args.device)
    dataset = load_csl(args.data_root)
    labels = np.asarray([int(graph.y.item()) for graph in dataset])
    splits = csl_splits(labels)
    output_path = args.output_root / "csl_graph_classification.json"
    config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items() if key != "resume"
    } | {
        "device": str(device),
        "num_graphs": len(dataset),
        "num_classes": int(np.unique(labels).size),
        "protocol": "5-fold stratified; 3 train, 1 validation, 1 test",
        "node_features": "constant ones",
        "readout": "mean_max",
    }

    if args.resume and output_path.exists():
        output = json.loads(output_path.read_text(encoding="utf-8"))
        for key in ("models", "epochs", "batch_size", "hidden", "layers", "heads"):
            if output.get("config", {}).get(key) != config[key]:
                raise ValueError(
                    f"Cannot resume: saved {key}={output.get('config', {}).get(key)!r}, "
                    f"requested {config[key]!r}."
                )
        print(f"Resuming checkpoint: {output_path}", flush=True)
    else:
        output = {"config": config, "results": {}}
        save_json(output_path, output)

    for model_name in (name.strip() for name in args.models.split(",")):
        records = output["results"].get(model_name, {}).get("individual", [])
        if len(records) > len(splits):
            raise ValueError(f"Checkpoint has too many folds for {model_name}.")
        for fold in range(len(records), len(splits)):
            seed = 7000 + fold
            seed_everything(seed)
            model = GraphClassifier(
                1,
                10,
                model=model_name,
                hidden_channels=args.hidden,
                num_layers=args.layers,
                dropout=args.dropout,
                heads=args.heads,
                readout="mean_max",
            )
            result = fit_classifier(
                model,
                dataset,
                splits[fold],
                device=device,
                seed=seed,
                epochs=args.epochs,
                batch_size=args.batch_size,
                learning_rate=args.learning_rate,
                weight_decay=args.weight_decay,
            )
            records.append(asdict(result))
            accuracy = [record["test_accuracy"] for record in records]
            mean, ci = confidence_interval_95(accuracy)
            output["results"][model_name] = {
                "individual": records,
                "accuracy_mean": mean,
                "accuracy_ci95": ci,
            }
            save_json(output_path, output)
            print(
                f"{model_name} fold={fold + 1}/5 accuracy={result.test_accuracy:.4f} "
                f"best_epoch={result.best_epoch} seconds={result.seconds:.1f}",
                flush=True,
            )
        mean, ci = confidence_interval_95([record["test_accuracy"] for record in records])
        print(f"{model_name}: accuracy={mean:.4f} +/- {ci:.4f}", flush=True)

    print(f"Saved CSL results to {output_path}", flush=True)


if __name__ == "__main__":
    main()
