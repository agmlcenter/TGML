from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, r2_score, roc_auc_score
from sklearn.model_selection import train_test_split
from torch_geometric.loader import DataLoader

from scgnn.models import GraphClassifier, GraphRegressor
from scgnn.power import PowerGraphDataset, feature_statistics, find_powergraph_raw
from scgnn.utils import resolve_device, save_json, seed_everything


def split_indices(labels: np.ndarray, seed: int, classification: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    indices = np.arange(labels.size)
    stratify = labels if classification else None
    train, remainder = train_test_split(indices, test_size=0.2, random_state=seed, stratify=stratify)
    stratify_rem = labels[remainder] if classification else None
    val, test = train_test_split(remainder, test_size=0.5, random_state=seed, stratify=stratify_rem)
    return train, val, test


@torch.no_grad()
def evaluate(model, loader, device, task: str, y_mean: float, y_std: float) -> tuple[float, dict[str, float]]:
    model.eval()
    truth, prediction, probabilities = [], [], []
    losses = []
    for batch in loader:
        batch = batch.to(device)
        output = model(batch)
        if task == "binary":
            losses.append(float(F.cross_entropy(output, batch.y.view(-1)).cpu()))
            probability = output.softmax(-1)[:, 1]
            prediction.extend(output.argmax(-1).cpu().tolist())
            probabilities.extend(probability.cpu().tolist())
            truth.extend(batch.y.view(-1).cpu().tolist())
        else:
            target = batch.y.view(-1)
            losses.append(float(F.mse_loss(output.view(-1), target).cpu()))
            prediction.extend((output.view(-1).cpu() * y_std + y_mean).tolist())
            truth.extend((target.cpu() * y_std + y_mean).tolist())
    if task == "binary":
        metrics = {
            "accuracy": accuracy_score(truth, prediction),
            "balanced_accuracy": balanced_accuracy_score(truth, prediction),
            "f1": f1_score(truth, prediction, zero_division=0),
            "auroc": roc_auc_score(truth, probabilities),
        }
        score = metrics["balanced_accuracy"]
    else:
        error = np.asarray(prediction) - np.asarray(truth)
        metrics = {
            "mae_mw": float(np.abs(error).mean()),
            "rmse_mw": float(np.sqrt(np.square(error).mean())),
            "r2": r2_score(truth, prediction),
        }
        score = -metrics["rmse_mw"]
    return score, {key: float(value) for key, value in metrics.items()} | {"loss": float(np.mean(losses))}


def fit_one(base, train_idx, val_idx, test_idx, model_name, task, args, seed, device) -> dict:
    seed_everything(seed)
    raw_train = base.indices[train_idx]
    base.x_mean, base.x_std = feature_statistics(base, raw_train)
    if task == "regression":
        train_labels = np.asarray([base.raw_label(int(i)) for i in raw_train])
        base.y_mean, base.y_std = float(train_labels.mean()), max(float(train_labels.std()), 1e-6)
    else:
        base.y_mean, base.y_std = 0.0, 1.0
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(torch.utils.data.Subset(base, train_idx), batch_size=args.batch_size, shuffle=True, generator=generator)
    val_loader = DataLoader(torch.utils.data.Subset(base, val_idx), batch_size=args.batch_size)
    test_loader = DataLoader(torch.utils.data.Subset(base, test_idx), batch_size=args.batch_size)
    common = dict(model=model_name, hidden_channels=args.hidden, num_layers=args.layers, dropout=args.dropout, heads=args.heads, readout="mean_max")
    model = (GraphClassifier(3, 2, **common) if task == "binary" else GraphRegressor(3, **common)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    best_score, best_epoch, stale, best_state = -float("inf"), 0, 0, None
    start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            output = model(batch)
            if task == "binary":
                counts = torch.bincount(batch.y.view(-1), minlength=2).float().clamp_min(1)
                weight = counts.sum() / (2 * counts)
                loss = F.cross_entropy(output, batch.y.view(-1), weight=weight)
            else:
                loss = F.mse_loss(output.view(-1), batch.y.view(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
        score, _ = evaluate(model, val_loader, device, task, base.y_mean, base.y_std)
        if score > best_score + 1e-9:
            best_score, best_epoch, stale = score, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
        if stale >= args.patience:
            break
    if best_state is None:
        raise RuntimeError("No checkpoint was produced")
    model.load_state_dict(best_state)
    _, metrics = evaluate(model, test_loader, device, task, base.y_mean, base.y_std)
    return {
        "seed": seed, "best_epoch": best_epoch, "seconds": time.perf_counter() - start,
        "peak_memory_mb": torch.cuda.max_memory_allocated(device) / 1024**2 if device.type == "cuda" else 0.0,
        "parameters": sum(parameter.numel() for parameter in model.parameters()), "test": metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path("data/PowerGraph/cascades"))
    parser.add_argument("--output", type=Path, default=Path("results_v2/powergraph/powergraph.json"))
    parser.add_argument("--grids", default="ieee24,ieee39,ieee118,uk")
    parser.add_argument("--tasks", default="binary,regression")
    parser.add_argument("--models", default="gcn,gat,local_gate,fixed_er,st_a,st_c,st_d")
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--max-samples", type=int, default=30000, help="0 keeps every official sample")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    device = resolve_device(args.device)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items() if key != "resume"} | {"resolved_device": str(device)}
    if args.resume and args.output.exists():
        output = json.loads(args.output.read_text(encoding="utf-8"))
    else:
        output = {"config": config, "source": "PowerGraph NeurIPS 2024 / Figshare file 50083479", "runs": {}}
        save_json(args.output, output)
    seeds = [int(value) for value in args.seeds.split(",")]
    for grid in args.grids.split(","):
        raw_dir = find_powergraph_raw(args.data_root, grid)
        for task in args.tasks.split(","):
            full = PowerGraphDataset(raw_dir, task)
            if args.max_samples and len(full) > args.max_samples:
                rng = np.random.default_rng(2024)
                # Preserve the official class/DNS distribution; class imbalance
                # is handled by the loss and balanced-accuracy metric.
                chosen = rng.choice(len(full), args.max_samples, replace=False)
                full.indices = full.indices[np.sort(chosen)]
            labels = full.labels
            for model_name in args.models.split(","):
                key = f"{grid}/{task}/{model_name}"
                completed = output["runs"].setdefault(key, [])
                completed_seeds = {int(run["seed"]) for run in completed}
                for seed in seeds:
                    if seed in completed_seeds:
                        continue
                    split = split_indices(labels, seed, task == "binary")
                    result = fit_one(full, *split, model_name, task, args, seed, device)
                    completed.append(result)
                    save_json(args.output, output)
                    print(f"{key} seed={seed} test={result['test']}", flush=True)


if __name__ == "__main__":
    main()
