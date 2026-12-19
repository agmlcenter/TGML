from __future__ import annotations

import argparse
import copy
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from torch_geometric.datasets import OPFDataset
from torch_geometric.loader import DataLoader

from scgnn.power import (
    OPFBusDataset, OPF_EDGE_FEATURES, PowerGraphDataset, feature_statistics,
    find_powergraph_raw, opf_statistics,
)
from scgnn.power_models import PowerGPSModel, PowerModel
from scgnn.utils import resolve_device, save_json, seed_everything


MODELS = (
    "gcn", "gat", "deep_gat", "local_gate", "deep_local_gate", "fixed_er",
    "physical_er_gate", "physical_er_feature", "graphgps", "st_a", "st_d",
)


def paper_style_split(labels: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    indices = np.arange(labels.size)
    train, remainder = train_test_split(indices, test_size=0.15, random_state=seed, stratify=labels)
    val, test = train_test_split(remainder, test_size=2 / 3, random_state=seed, stratify=labels[remainder])
    return train, val, test


def build_model(dataset: str, name: str, in_channels: int, out_channels: int, edge_channels: int, args):
    graph_level = dataset == "powergraph"
    layers = args.deep_layers if name in {"deep_gat", "deep_local_gate"} else args.layers
    if name == "graphgps":
        gps_hidden = 34 if graph_level else 32
        return PowerGPSModel(
            in_channels, out_channels, edge_channels=edge_channels, hidden_channels=gps_hidden,
            num_layers=args.layers, dropout=args.dropout, heads=2, graph_level=graph_level,
        )
    return PowerModel(
        in_channels, out_channels, model=name, edge_channels=edge_channels,
        hidden_channels=args.hidden, num_layers=layers, dropout=args.dropout, graph_level=graph_level,
    )


@torch.no_grad()
def evaluate_powergraph(model, loader, device) -> tuple[float, dict[str, float]]:
    model.eval(); truth, prediction, probability, losses = [], [], [], []
    for batch in loader:
        batch = batch.to(device, non_blocking=True); output = model(batch)
        losses.append(float(F.cross_entropy(output, batch.y.view(-1))))
        truth.extend(batch.y.view(-1).cpu().tolist())
        prediction.extend(output.argmax(-1).cpu().tolist())
        probability.extend(output.softmax(-1)[:, 1].cpu().tolist())
    metrics = {
        "accuracy": float(accuracy_score(truth, prediction)),
        "balanced_accuracy": float(balanced_accuracy_score(truth, prediction)),
        "f1": float(f1_score(truth, prediction, zero_division=0)),
        "auroc": float(roc_auc_score(truth, probability)),
        "loss": float(np.mean(losses)),
    }
    return metrics["balanced_accuracy"], metrics


@torch.no_grad()
def evaluate_opf(model, loader, device, y_stats) -> tuple[float, dict]:
    model.eval(); squared = absolute = None; count = 0
    for batch in loader:
        batch = batch.to(device, non_blocking=True)
        prediction = y_stats.invert(model(batch).cpu()); target = y_stats.invert(batch.y.cpu())
        error = prediction - target
        part_squared, part_absolute = error.square().sum(0), error.abs().sum(0)
        squared = part_squared if squared is None else squared + part_squared
        absolute = part_absolute if absolute is None else absolute + part_absolute
        count += error.size(0)
    rmse, mae = torch.sqrt(squared / count), absolute / count
    metrics = {"mae_mean": float(mae.mean()), "rmse_mean": float(rmse.mean()),
               "mae_per_target": mae.tolist(), "rmse_per_target": rmse.tolist()}
    return -metrics["rmse_mean"], metrics


def fit(model, train, val, test, args, seed, device, dataset: str, y_stats=None) -> dict:
    seed_everything(seed); model = model.to(device)
    generator = torch.Generator().manual_seed(seed)
    loader_options = {"batch_size": args.batch_size, "pin_memory": device.type == "cuda"}
    train_loader = DataLoader(train, shuffle=True, generator=generator, **loader_options)
    val_loader = DataLoader(val, **loader_options)
    test_loader = DataLoader(test, **loader_options)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    if device.type == "cuda": torch.cuda.reset_peak_memory_stats(device)
    best_score, best_epoch, best_state, stale = -float("inf"), 0, None, 0
    checkpoint_dir = args.output.parent / "checkpoints"
    checkpoint_path = checkpoint_dir / f"{dataset}_{args.current_model}_seed{seed}.pt"
    first_epoch, previous_seconds = 1, 0.0
    if checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"]); optimizer.load_state_dict(checkpoint["optimizer"])
        best_score, best_epoch = checkpoint["best_score"], checkpoint["best_epoch"]
        best_state, stale = checkpoint["best_state"], checkpoint["stale"]
        first_epoch, previous_seconds = checkpoint["epoch"] + 1, checkpoint["seconds"]
        generator.set_state(checkpoint["loader_generator_state"])
        random.setstate(checkpoint["python_rng_state"]); np.random.set_state(checkpoint["numpy_rng_state"])
        torch.set_rng_state(checkpoint["torch_rng_state"])
        if device.type == "cuda": torch.cuda.set_rng_state_all(checkpoint["cuda_rng_states"])
        print(f"RESUMED {dataset}/{args.current_model} seed={seed} at epoch={first_epoch}", flush=True)
    started = time.perf_counter()
    for epoch in range(first_epoch, args.epochs + 1):
        model.train()
        for batch in train_loader:
            batch = batch.to(device, non_blocking=True); optimizer.zero_grad(set_to_none=True); output = model(batch)
            if dataset == "powergraph":
                counts = torch.bincount(batch.y.view(-1), minlength=2).float().clamp_min(1)
                loss = F.cross_entropy(output, batch.y.view(-1), weight=counts.sum() / (2 * counts))
            else:
                loss = F.mse_loss(output, batch.y)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); optimizer.step()
        score, metrics = (evaluate_powergraph(model, val_loader, device) if dataset == "powergraph"
                          else evaluate_opf(model, val_loader, device, y_stats))
        if score > best_score + 1e-10:
            best_score, best_epoch, best_state, stale = score, epoch, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
        print(f"{dataset}/{args.current_model} seed={seed} epoch={epoch} val={metrics}", flush=True)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        temporary_checkpoint = checkpoint_path.with_suffix(".pt.tmp")
        torch.save({
            "epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "best_score": best_score, "best_epoch": best_epoch, "best_state": best_state, "stale": stale,
            "seconds": previous_seconds + time.perf_counter() - started,
            "loader_generator_state": generator.get_state(), "python_rng_state": random.getstate(),
            "numpy_rng_state": np.random.get_state(), "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_states": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
        }, temporary_checkpoint)
        temporary_checkpoint.replace(checkpoint_path)
        if stale >= args.patience: break
    model.load_state_dict(best_state)
    _, metrics = (evaluate_powergraph(model, test_loader, device) if dataset == "powergraph"
                  else evaluate_opf(model, test_loader, device, y_stats))
    total_seconds = previous_seconds + time.perf_counter() - started
    checkpoint_path.unlink(missing_ok=True)
    return {
        "seed": seed, "best_epoch": best_epoch, "seconds": total_seconds,
        "peak_memory_mb": torch.cuda.max_memory_allocated(device) / 1024**2 if device.type == "cuda" else 0.0,
        "parameters": sum(parameter.numel() for parameter in model.parameters()), "test": metrics,
    }


def metadata(dataset: str, args, device) -> dict:
    common = {
        "models": args.models, "seeds": args.seeds, "epochs": args.epochs, "patience": args.patience,
        "learning_rate": args.learning_rate, "dropout": args.dropout, "weight_decay": args.weight_decay,
        "hidden": args.hidden, "layers": args.layers, "deep_layers": args.deep_layers,
        "batch_size": args.batch_size, "resolved_device": str(device), "tuning": "none; one fixed budget for every model",
        "rwse_walk_length": 8, "graphgps_heads": 2, "epoch_checkpointing": True,
    }
    if dataset == "powergraph":
        return common | {
            "node_features": ["P_net", "S_net", "voltage_magnitude"],
            "edge_features": ["active_power_flow", "reactive_power_flow", "released_reactance", "released_line_rating"],
            "physical_conductance": "1/abs(edge_attr[:,2]); proxy because released X/rating appear standardized and inverse metadata is unavailable",
            "transformer_handling": "PowerGraph does not provide a line/transformer type flag; all released branches use column 2 identically",
            "base_diameter": 7, "split": "stratified 85/5/10 per seed", "paper_seed_difference": "v3 uses mandated seeds 42--51",
        }
    return common | {
        "node_features": ["base_kV", "bus_type", "voltage_min", "voltage_max"],
        "node_targets": ["voltage_angle", "voltage_magnitude"],
        "edge_features_unified": list(OPF_EDGE_FEATURES),
        "ac_line_source_columns": {"angle_min": 0, "angle_max": 1, "b_from": 2, "b_to": 3, "r": 4, "x": 5, "rate_a": 6},
        "transformer_source_columns": {"angle_min": 0, "angle_max": 1, "r": 2, "x": 3, "rate_a": 4, "tap": 7, "shift": 8, "b_from": 9, "b_to": 10},
        "physical_conductance": "AC line: 1/abs(x); transformer: 1/(abs(x)*abs(tap)); shift is retained as an edge feature but not used in conductance",
        "transformer_handling": "separate schema mapped to common 11-column representation; tap modifies DC off-diagonal magnitude",
        "base_diameter": 5, "max_observed_n_minus_one_diameter": 6, "split": "official 13500/750/750",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("powergraph", "opfdata"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--models", default=",".join(MODELS)); parser.add_argument("--seeds", default=",".join(map(str, range(42, 52))))
    parser.add_argument("--epochs", type=int, default=60); parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=128); parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--layers", type=int, default=3); parser.add_argument("--deep-layers", type=int, default=7)
    parser.add_argument("--dropout", type=float, default=0.1); parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4); parser.add_argument("--device", default="auto")
    parser.add_argument("--max-samples", type=int, default=0); parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(); device = resolve_device(args.device); args.current_model = ""
    requested = args.models.split(",")
    unknown = set(requested) - set(MODELS)
    if unknown: raise ValueError(f"Unknown models: {sorted(unknown)}")
    if args.dataset == "powergraph":
        raw = find_powergraph_raw(args.data_root / "PowerGraph" / "cascades", "ieee24")
        full = PowerGraphDataset(raw, "binary")
        if args.max_samples and len(full) > args.max_samples:
            chosen = np.random.default_rng(2024).choice(len(full), args.max_samples, replace=False)
            full.indices = full.indices[np.sort(chosen)]
        labels = full.labels; in_channels, out_channels, edge_channels = 3, 2, 4
        datasets = y_stats = None
    else:
        native = {split: OPFDataset(str(args.data_root / "OPFData"), split=split, case_name="pglib_opf_case14_ieee",
                                    num_groups=1, topological_perturbations=True) for split in ("train", "val", "test")}
        x_stats, y_stats = opf_statistics(native["train"])
        datasets = {split: OPFBusDataset(value, x_stats, y_stats) for split, value in native.items()}
        sample = datasets["train"][0]; in_channels, out_channels, edge_channels = sample.x.size(1), sample.y.size(1), sample.edge_attr.size(1)
        args.deep_layers = max(args.deep_layers, 6)
    config = metadata(args.dataset, args, device)
    if args.resume and args.output.exists():
        output = json.loads(args.output.read_text(encoding="utf-8"))
        output["config"] = config  # Keep schema/feature documentation current on resumed runs.
    else: output = {"config": config, "runs": {}, "deviations": []}; save_json(args.output, output)
    for name in requested:
        args.current_model = name; completed = output["runs"].setdefault(name, []); done = {int(run["seed"]) for run in completed}
        for seed in map(int, args.seeds.split(",")):
            if seed in done: continue
            # The recorded seed must govern parameter initialization as well as
            # the loader, dropout and optimizer.  Seeding only inside fit()
            # would make initialization depend on the preceding run order.
            seed_everything(seed)
            if args.dataset == "powergraph":
                train_idx, val_idx, test_idx = paper_style_split(labels, seed)
                full.x_mean, full.x_std = feature_statistics(full, full.indices[train_idx])
                train, val, test = (torch.utils.data.Subset(full, part) for part in (train_idx, val_idx, test_idx))
            else:
                train, val, test = datasets["train"], datasets["val"], datasets["test"]
            model = build_model(args.dataset, name, in_channels, out_channels, edge_channels, args)
            ast = build_model(args.dataset, "st_a", in_channels, out_channels, edge_channels, args)
            if name == "graphgps":
                ratio = sum(p.numel() for p in model.parameters()) / sum(p.numel() for p in ast.parameters())
                if not 0.9 <= ratio <= 1.1: raise RuntimeError(f"GraphGPS/A-ST parameter ratio {ratio:.3f} is outside +/-10%")
            result = fit(model, train, val, test, args, seed, device, args.dataset, y_stats)
            completed.append(result); save_json(args.output, output)
            print(f"COMPLETED {args.dataset}/{name} seed={seed}: {result['test']}", flush=True)


if __name__ == "__main__": main()
