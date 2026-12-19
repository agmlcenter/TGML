from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
import random

import numpy as np

from scgnn.data import load_tu_dataset
from scgnn.models import GraphClassifier
from scgnn.rewiring import rewire_dataset
from scgnn.training import fit_classifier, stratified_indices
from scgnn.utils import resolve_device, save_json, seed_everything


def candidate_configs(budget: int, seed: int) -> list[dict]:
    grid = [
        {"learning_rate": lr, "weight_decay": wd, "dropout": dropout, "hidden": hidden, "layers": layers}
        for lr, wd, dropout, hidden, layers in itertools.product(
            [3e-4, 1e-3, 3e-3], [0.0, 1e-4, 1e-3], [0.0, 0.2, 0.5], [32, 64, 96], [2, 3, 4]
        )
    ]
    random.Random(seed).shuffle(grid)
    return grid[:budget]


def main() -> None:
    parser = argparse.ArgumentParser(description="Equal-budget model-specific hyperparameter tuning.")
    parser.add_argument("--dataset", default="PROTEINS")
    parser.add_argument("--models", default="gcn,gin,gat,diffwire,fosr,sdrf,local_gate,fixed_er,st_a,st_b,st_c,st_d")
    parser.add_argument("--trials", type=int, default=12)
    parser.add_argument("--tuning-runs", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--rewire-iterations", type=int, default=20)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output-root", type=Path, default=Path("results_v2/tuning"))
    parser.add_argument("--resume", action="store_true", help="Continue a compatible checkpoint in output-root.")
    args = parser.parse_args()
    device = resolve_device(args.device)
    dataset = load_tu_dataset(args.data_root, args.dataset)
    labels = np.asarray([int(graph.y.item()) for graph in dataset])
    candidates = candidate_configs(args.trials, seed=919)
    output_path = args.output_root / f"{args.dataset.lower()}_tuning.json"
    config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items() if key != "resume"
    } | {"device": str(device)}
    if args.resume and output_path.exists():
        output = json.loads(output_path.read_text(encoding="utf-8"))
        for key in ("dataset", "trials", "tuning_runs", "epochs", "batch_size", "rewire_iterations"):
            if output.get("config", {}).get(key) != config[key]:
                raise ValueError(
                    f"Cannot resume: saved {key}={output.get('config', {}).get(key)!r}, "
                    f"requested {config[key]!r}."
                )
        print(f"Resuming checkpoint: {output_path}")
    else:
        output = {"config": config, "trials": {}, "best": {}}
        save_json(output_path, output)
    for model_name in args.models.split(","):
        model_name = model_name.strip()
        model_dataset = dataset
        if model_name in {"fosr", "sdrf"}:
            model_dataset = rewire_dataset(
                dataset, model_name, iterations=args.rewire_iterations, seed=17,
                cache_dir=args.data_root / "rewired", dataset_name=args.dataset,
            )
        model_trials = output["trials"].setdefault(model_name, [])
        if len(model_trials) > len(candidates):
            raise ValueError(f"Checkpoint has too many trials for {model_name}.")
        for trial_index, params in enumerate(candidates):
            if trial_index == len(model_trials):
                model_trials.append(params | {"validation_runs": []})
                save_json(output_path, output)
            record = model_trials[trial_index]
            for key, expected in params.items():
                if record.get(key) != expected:
                    raise ValueError(
                        f"Cannot resume {model_name} trial {trial_index + 1}: "
                        f"saved {key}={record.get(key)!r}, expected {expected!r}."
                    )
            validation = list(record.get("validation_runs", []))
            if len(validation) > args.tuning_runs:
                raise ValueError(f"Checkpoint has too many tuning runs for {model_name} trial {trial_index + 1}.")
            for run in range(len(validation), args.tuning_runs):
                seed = 5000 + run
                seed_everything(seed)
                model = GraphClassifier(
                    dataset.num_node_features, dataset.num_classes, model=model_name,
                    hidden_channels=params["hidden"], num_layers=params["layers"], dropout=params["dropout"],
                )
                result = fit_classifier(
                    model, model_dataset, stratified_indices(labels, seed), device=device, seed=seed,
                    epochs=args.epochs, batch_size=args.batch_size,
                    learning_rate=params["learning_rate"], weight_decay=params["weight_decay"],
                    collect_diagnostics=False,
                )
                validation.append(result.val_accuracy)
                record["validation_runs"] = validation
                record["validation_mean"] = float(np.mean(validation))
                record["validation_std"] = float(np.std(validation))
                save_json(output_path, output)
                print(
                    f"{model_name} trial={trial_index + 1}/{len(candidates)} "
                    f"run={run + 1}/{args.tuning_runs} val={result.val_accuracy:.4f}"
                )
            record["validation_mean"] = float(np.mean(validation))
            record["validation_std"] = float(np.std(validation))
            print(f"{model_name} trial={trial_index + 1}/{len(candidates)} val={record['validation_mean']:.4f} {params}")
        best = max(model_trials, key=lambda record: (record["validation_mean"], -record["validation_std"]))
        output["best"][model_name] = {key: value for key, value in best.items() if not key.startswith("validation_")}
        output["best"][model_name]["validation_mean"] = best["validation_mean"]
        save_json(output_path, output)
    print(f"Saved tuning results for {args.dataset}")


if __name__ == "__main__":
    main()

