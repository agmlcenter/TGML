from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.datasets import OPFDataset
from torch_geometric.loader import DataLoader

from scgnn.models import NodeRegressor
from scgnn.power import OPFBusDataset, opf_statistics
from scgnn.utils import resolve_device, save_json, seed_everything


@torch.no_grad()
def evaluate(model, loader, device, y_stats) -> tuple[float, dict]:
    model.eval()
    squared, absolute, count = None, None, 0
    for batch in loader:
        batch = batch.to(device)
        prediction = y_stats.invert(model(batch).cpu())
        target = y_stats.invert(batch.y.cpu())
        error = prediction - target
        values_squared = error.square().sum(dim=0)
        values_absolute = error.abs().sum(dim=0)
        squared = values_squared if squared is None else squared + values_squared
        absolute = values_absolute if absolute is None else absolute + values_absolute
        count += error.size(0)
    rmse = torch.sqrt(squared / count)
    mae = absolute / count
    return -float(rmse.mean()), {
        "mae_mean": float(mae.mean()), "rmse_mean": float(rmse.mean()),
        "mae_per_target": mae.tolist(), "rmse_per_target": rmse.tolist(),
    }


def fit_one(train_set, val_set, test_set, model_name, args, seed, device, x_dim, y_dim, y_stats) -> dict:
    seed_everything(seed)
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, generator=generator)
    val_loader = DataLoader(val_set, batch_size=args.batch_size)
    test_loader = DataLoader(test_set, batch_size=args.batch_size)
    model = NodeRegressor(
        x_dim, y_dim, model=model_name, hidden_channels=args.hidden, num_layers=args.layers,
        dropout=args.dropout, heads=args.heads,
    ).to(device)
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
            loss = F.mse_loss(model(batch), batch.y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
        score, metrics = evaluate(model, val_loader, device, y_stats)
        print(f"{model_name} seed={seed} epoch={epoch} val_rmse={metrics['rmse_mean']:.6g}", flush=True)
        if score > best_score + 1e-10:
            best_score, best_epoch, stale = score, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
        if stale >= args.patience:
            break
    if best_state is None:
        raise RuntimeError("No checkpoint was produced")
    model.load_state_dict(best_state)
    _, metrics = evaluate(model, test_loader, device, y_stats)
    return {
        "seed": seed, "best_epoch": best_epoch, "seconds": time.perf_counter() - start,
        "peak_memory_mb": torch.cuda.max_memory_allocated(device) / 1024**2 if device.type == "cuda" else 0.0,
        "parameters": sum(parameter.numel() for parameter in model.parameters()), "test": metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path("data/OPFData"))
    parser.add_argument("--output", type=Path, default=Path("results_v2/opfdata/opfdata.json"))
    parser.add_argument("--case", default="pglib_opf_case14_ieee")
    parser.add_argument("--num-groups", type=int, default=1)
    parser.add_argument("--topology", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--models", default="gcn,gat,local_gate,fixed_er,st_a,st_c,st_d")
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--max-eval-samples", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=128)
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
    native = {
        split: OPFDataset(str(args.data_root), split=split, case_name=args.case,
                          num_groups=args.num_groups, topological_perturbations=args.topology)
        for split in ("train", "val", "test")
    }
    rng = np.random.default_rng(2024)
    if args.max_train_samples and len(native["train"]) > args.max_train_samples:
        native["train"] = torch.utils.data.Subset(
            native["train"], np.sort(rng.choice(len(native["train"]), args.max_train_samples, replace=False)).tolist()
        )
    if args.max_eval_samples:
        for split in ("val", "test"):
            if len(native[split]) > args.max_eval_samples:
                native[split] = torch.utils.data.Subset(
                    native[split], np.sort(rng.choice(len(native[split]), args.max_eval_samples, replace=False)).tolist()
                )
    x_stats, y_stats = opf_statistics(native["train"])
    datasets = {split: OPFBusDataset(dataset, x_stats, y_stats) for split, dataset in native.items()}
    sample = datasets["train"][0]
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items() if key != "resume"} | {
        "resolved_device": str(device), "train_samples": len(datasets["train"]),
        "val_samples": len(datasets["val"]), "test_samples": len(datasets["test"]),
        "task": "bus-state regression",
    }
    if args.resume and args.output.exists():
        output = json.loads(args.output.read_text(encoding="utf-8"))
    else:
        output = {"config": config, "source": "PyG 2.7 OPFDataset; aigrids/OPFData_raw mirror", "runs": {}}
        save_json(args.output, output)
    seeds = [int(value) for value in args.seeds.split(",")]
    for model_name in args.models.split(","):
        completed = output["runs"].setdefault(model_name, [])
        completed_seeds = {int(run["seed"]) for run in completed}
        for seed in seeds:
            if seed in completed_seeds:
                continue
            result = fit_one(datasets["train"], datasets["val"], datasets["test"], model_name, args, seed, device,
                             sample.x.size(1), sample.y.size(1), y_stats)
            completed.append(result)
            save_json(args.output, output)
            print(f"{model_name} seed={seed} test={result['test']}", flush=True)


if __name__ == "__main__":
    main()
