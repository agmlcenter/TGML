from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from torch_geometric.loader import DataLoader

from scgnn.models import NodeRegressor
from scgnn.power import PowerGraphNodeDataset, find_powergraph_node_raw, node_feature_statistics
from scgnn.utils import resolve_device, save_json, seed_everything


@torch.no_grad()
def evaluate(model, loader, device, dataset) -> tuple[float, dict]:
    model.eval()
    absolute = torch.zeros_like(dataset.y_mean, dtype=torch.float64)
    squared = torch.zeros_like(absolute)
    count = torch.zeros_like(absolute)
    for batch in loader:
        batch = batch.to(device)
        prediction = model(batch).cpu() * dataset.y_std + dataset.y_mean
        target = batch.y.cpu() * dataset.y_std + dataset.y_mean
        mask = batch.target_mask.cpu().bool()
        error = prediction - target
        absolute += (error.abs() * mask).sum(0).double()
        squared += (error.square() * mask).sum(0).double()
        count += mask.sum(0).double()
    mae = absolute / count.clamp_min(1)
    rmse = torch.sqrt(squared / count.clamp_min(1))
    valid = count > 0
    return -float(rmse[valid].mean()), {
        "mae_mean": float(mae[valid].mean()), "rmse_mean": float(rmse[valid].mean()),
        "mae_per_target": mae.tolist(), "rmse_per_target": rmse.tolist(), "target_count": count.tolist(),
    }


def fit_one(dataset, split, model_name, args, seed, device) -> dict:
    seed_everything(seed)
    train_idx, val_idx, test_idx = split
    node_feature_statistics(dataset, dataset.indices[train_idx])
    generator = torch.Generator().manual_seed(seed)
    loaders = {
        "train": DataLoader(torch.utils.data.Subset(dataset, train_idx), batch_size=args.batch_size, shuffle=True, generator=generator),
        "val": DataLoader(torch.utils.data.Subset(dataset, val_idx), batch_size=args.batch_size),
        "test": DataLoader(torch.utils.data.Subset(dataset, test_idx), batch_size=args.batch_size),
    }
    sample = dataset[0]
    model = NodeRegressor(
        sample.x.size(1), sample.y.size(1), model=model_name, hidden_channels=args.hidden,
        num_layers=args.layers, dropout=args.dropout, heads=args.heads,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    if device.type == "cuda": torch.cuda.reset_peak_memory_stats(device)
    best_score, best_epoch, stale, best_state = -float("inf"), 0, 0, None
    start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        for batch in loaders["train"]:
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(batch)
            loss = F.mse_loss(prediction[batch.target_mask], batch.y[batch.target_mask])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
        score, metrics = evaluate(model, loaders["val"], device, dataset)
        print(f"{model_name} seed={seed} epoch={epoch} val_rmse={metrics['rmse_mean']:.6g}", flush=True)
        if score > best_score + 1e-10:
            best_score, best_epoch, stale, best_state = score, epoch, 0, copy.deepcopy(model.state_dict())
        else:
            stale += 1
        if stale >= args.patience: break
    if best_state is None: raise RuntimeError("No checkpoint was produced")
    model.load_state_dict(best_state)
    _, metrics = evaluate(model, loaders["test"], device, dataset)
    return {
        "seed": seed, "best_epoch": best_epoch, "seconds": time.perf_counter() - start,
        "peak_memory_mb": torch.cuda.max_memory_allocated(device) / 1024**2 if device.type == "cuda" else 0.0,
        "parameters": sum(p.numel() for p in model.parameters()), "test": metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path("data/PowerGraph/pf_opf"))
    parser.add_argument("--output", type=Path, default=Path("results_v2/powergraph_node/powergraph_node.json"))
    parser.add_argument("--grids", default="ieee24,ieee39,ieee118,uk")
    parser.add_argument("--tasks", default="pf,opf")
    parser.add_argument("--models", default="gcn,gat,local_gate,fixed_er,st_a,st_d,st_c")
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    device = resolve_device(args.device)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != "resume"} | {"resolved_device": str(device)}
    if args.resume and args.output.exists(): output = json.loads(args.output.read_text(encoding="utf-8"))
    else:
        output = {"config": config, "source": "PowerGraph NeurIPS 2024 PF/OPF archive", "runs": {}}
        save_json(args.output, output)
    seeds = [int(value) for value in args.seeds.split(",")]
    for grid in args.grids.split(","):
        raw_dir = find_powergraph_node_raw(args.data_root, grid)
        for task in args.tasks.split(","):
            dataset = PowerGraphNodeDataset(raw_dir, task)
            if args.max_samples and len(dataset) > args.max_samples:
                rng = np.random.default_rng(2024)
                dataset.indices = dataset.indices[np.sort(rng.choice(len(dataset), args.max_samples, replace=False))]
            for model_name in args.models.split(","):
                key = f"{grid}/{task}/{model_name}"
                completed = output["runs"].setdefault(key, [])
                done = {int(run["seed"]) for run in completed}
                for seed in seeds:
                    if seed in done: continue
                    train, remainder = train_test_split(np.arange(len(dataset)), test_size=0.2, random_state=seed)
                    val, test = train_test_split(remainder, test_size=0.5, random_state=seed)
                    result = fit_one(dataset, (train, val, test), model_name, args, seed, device)
                    completed.append(result); save_json(args.output, output)
                    print(f"{key} seed={seed} test={result['test']}", flush=True)


if __name__ == "__main__": main()
