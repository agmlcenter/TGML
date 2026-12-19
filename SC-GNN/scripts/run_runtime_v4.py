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
from sklearn.model_selection import train_test_split
from torch_geometric.datasets import OPFDataset
from torch_geometric.loader import DataLoader

from scgnn.power import (
    OPFBusDataset, PowerGraphDataset, feature_statistics, find_powergraph_raw, opf_statistics,
)
from scgnn.power_models import PowerGPSModel, PowerHybridModel, PowerModel
from scgnn.utils import resolve_device, save_json, seed_everything


MODELS = (
    "gcn", "gat", "deep_gat", "local_gate", "deep_local_gate", "fixed_er",
    "physical_er_gate", "physical_er_feature", "graphgps", "st_a", "st_d",
    "deep_st_d", "deep_st_a", "hybrid_learned_c", "deep_physical_er_feature",
)


def paper_split(labels: np.ndarray, seed: int):
    indices = np.arange(labels.size)
    train, remainder = train_test_split(indices, test_size=.15, random_state=seed, stratify=labels)
    val, test = train_test_split(remainder, test_size=2 / 3, random_state=seed, stratify=labels[remainder])
    return train, val, test


def count(model):
    return sum(parameter.numel() for parameter in model.parameters())


def build_model(dataset: str, name: str, in_channels: int, out_channels: int, edge_channels: int):
    graph_level = dataset == "powergraph"
    diameter = 7 if graph_level else 6
    if name == "graphgps":
        return PowerGPSModel(in_channels, out_channels, edge_channels=edge_channels,
                             hidden_channels=34 if graph_level else 32, num_layers=3,
                             dropout=.1, heads=2, graph_level=graph_level)
    if name == "hybrid_learned_c":
        return PowerHybridModel(in_channels, out_channels, edge_channels=edge_channels,
                                hidden_channels=64, num_layers=diameter, dropout=.1,
                                graph_level=graph_level)
    layers = diameter if name in {
        "deep_gat", "deep_local_gate", "deep_st_a", "deep_st_d", "deep_physical_er_feature",
    } else 3
    if name == "deep_st_d": hidden = 88 if graph_level else 90
    elif name == "deep_st_a": hidden = 64 if graph_level else 65
    else: hidden = 64
    return PowerModel(in_channels, out_channels, model=name, edge_channels=edge_channels,
                      hidden_channels=hidden, num_layers=layers, dropout=.1,
                      graph_level=graph_level)


def materialize(dataset):
    for index in range(len(dataset)):
        _ = dataset[index]


@torch.no_grad()
def inference_pass(model, loader, device):
    model.eval()
    for batch in loader:
        _ = model(batch.to(device, non_blocking=True))


def checkpoint_state(model, optimizer, generator, epoch, epoch_seconds, peak, elapsed):
    return {
        "epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
        "epoch_seconds": epoch_seconds, "peak_memory_mb": peak, "elapsed_seconds": elapsed,
        "loader_generator_state": generator.get_state(), "python_rng_state": random.getstate(),
        "numpy_rng_state": np.random.get_state(), "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_states": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def run_one(dataset_name, model_name, seed, train, test, dims, args, output):
    seed_everything(seed)
    model = build_model(dataset_name, model_name, *dims).to(args.device_obj)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    generator = torch.Generator().manual_seed(seed)
    loader_args = {"batch_size": args.batch_size, "pin_memory": args.device_obj.type == "cuda"}
    train_loader = DataLoader(train, shuffle=True, generator=generator, **loader_args)
    test_loader = DataLoader(test, **loader_args)
    checkpoint_dir = args.output.parent / "checkpoints"
    checkpoint = checkpoint_dir / f"runtime_{dataset_name}_{model_name}_seed{seed}.pt"
    first_epoch, epoch_seconds, prior_peak, prior_elapsed = 1, [], 0.0, 0.0
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location=args.device_obj, weights_only=False)
        # Rebuild process-local RAM caches outside the timed region.
        materialize(train); materialize(test)
        model.load_state_dict(state["model"]); optimizer.load_state_dict(state["optimizer"])
        first_epoch, epoch_seconds = state["epoch"] + 1, state["epoch_seconds"]
        prior_peak, prior_elapsed = state["peak_memory_mb"], state["elapsed_seconds"]
        generator.set_state(state["loader_generator_state"])
        random.setstate(state["python_rng_state"]); np.random.set_state(state["numpy_rng_state"])
        torch.set_rng_state(state["torch_rng_state"])
        if args.device_obj.type == "cuda": torch.cuda.set_rng_state_all(state["cuda_rng_states"])
        print(f"RESUMED runtime {dataset_name}/{model_name} seed={seed} epoch={first_epoch}", flush=True)
    if args.device_obj.type == "cuda": torch.cuda.reset_peak_memory_stats(args.device_obj)
    started = time.perf_counter()
    for epoch in range(first_epoch, 6):
        model.train()
        if args.device_obj.type == "cuda": torch.cuda.synchronize()
        epoch_started = time.perf_counter()
        for batch in train_loader:
            batch = batch.to(args.device_obj, non_blocking=True); optimizer.zero_grad(set_to_none=True)
            prediction = model(batch)
            if dataset_name == "powergraph":
                counts = torch.bincount(batch.y.view(-1), minlength=2).float().clamp_min(1)
                loss = F.cross_entropy(prediction, batch.y.view(-1), weight=counts.sum() / (2 * counts))
            else:
                loss = F.mse_loss(prediction, batch.y)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); optimizer.step()
        if args.device_obj.type == "cuda": torch.cuda.synchronize()
        measured = time.perf_counter() - epoch_started
        epoch_seconds.append(measured)
        peak = max(prior_peak, torch.cuda.max_memory_allocated(args.device_obj) / 1024**2
                   if args.device_obj.type == "cuda" else 0.0)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        temporary = checkpoint.with_suffix(".pt.tmp")
        torch.save(checkpoint_state(
            model, optimizer, generator, epoch, epoch_seconds, peak,
            prior_elapsed + time.perf_counter() - started,
        ), temporary)
        temporary.replace(checkpoint)
        print(f"RUNTIME {dataset_name}/{model_name} seed={seed} epoch={epoch} seconds={measured:.3f}", flush=True)

    # One untimed inference pass warms test conversion and CUDA kernels.
    inference_pass(model, test_loader, args.device_obj)
    if args.device_obj.type == "cuda": torch.cuda.synchronize()
    infer_started = time.perf_counter(); inference_pass(model, test_loader, args.device_obj)
    if args.device_obj.type == "cuda": torch.cuda.synchronize()
    inference_seconds = time.perf_counter() - infer_started
    peak = max(prior_peak, torch.cuda.max_memory_allocated(args.device_obj) / 1024**2
               if args.device_obj.type == "cuda" else 0.0)
    result = {
        "seed": seed, "parameters": count(model), "all_epoch_seconds": epoch_seconds,
        "warmup_epoch_seconds": epoch_seconds[0],
        "measured_epoch_seconds": epoch_seconds[1:],
        "mean_seconds_per_epoch": float(np.mean(epoch_seconds[1:])),
        "inference_test_pass_seconds": inference_seconds, "peak_memory_mb": peak,
    }
    checkpoint.unlink(missing_ok=True)
    del model, optimizer, train_loader, test_loader
    if args.device_obj.type == "cuda": torch.cuda.empty_cache()
    return result


def write_markdown(path: Path, payload):
    lines = ["# V4 clean runtime benchmark", "",
             "Epoch 1 is excluded as warm-up. Training epochs are synchronized before and after timing. "
             "Inference is one warmed, synchronized full test pass.", ""]
    for dataset, runs in payload["runs"].items():
        lines += [f"## {dataset}", "",
                  "| Model | Params | Epoch seconds, mean | Per-seed epoch seconds | Test inference seconds | Peak GPU MB |",
                  "|---|---:|---:|---|---:|---:|"]
        for model in MODELS:
            records = runs.get(model, [])
            if not records: continue
            epoch = np.mean([record["mean_seconds_per_epoch"] for record in records])
            inference = np.mean([record["inference_test_pass_seconds"] for record in records])
            peak = max(record["peak_memory_mb"] for record in records)
            per_seed = ", ".join(f"{record['seed']}: {record['mean_seconds_per_epoch']:.3f}" for record in records)
            lines.append(f"| {model} | {records[0]['parameters']} | {epoch:.3f} | {per_seed} | {inference:.3f} | {peak:.1f} |")
        lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("opfdata", "powergraph", "both"), default="both")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("results_v4/runtime_clean.json"))
    parser.add_argument("--models", default=",".join(MODELS)); parser.add_argument("--seeds", default="42,43")
    parser.add_argument("--device", default="cuda"); parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(); args.device_obj = resolve_device(args.device)
    requested = args.models.split(","); unknown = set(requested) - set(MODELS)
    if unknown: raise ValueError(f"Unknown models: {sorted(unknown)}")
    if args.resume and args.output.exists(): payload = json.loads(args.output.read_text(encoding="utf-8"))
    else:
        payload = {"config": {"models": requested, "seeds": args.seeds, "epochs": 5,
                    "warmup_excluded": 1, "synchronized": True, "protocol": "V3 frozen"}, "runs": {}}
        save_json(args.output, payload)
    datasets = ["opfdata", "powergraph"] if args.dataset == "both" else [args.dataset]
    for dataset_name in datasets:
        if dataset_name == "opfdata":
            native = {split: OPFDataset(str(args.data_root / "OPFData"), split=split,
                      case_name="pglib_opf_case14_ieee", num_groups=1,
                      topological_perturbations=True) for split in ("train", "val", "test")}
            x_stats, y_stats = opf_statistics(native["train"])
            converted = {split: OPFBusDataset(value, x_stats, y_stats) for split, value in native.items()}
            sample = converted["train"][0]; dims = (sample.x.size(1), sample.y.size(1), sample.edge_attr.size(1))
            args.batch_size = 1024
        else:
            raw = find_powergraph_raw(args.data_root / "PowerGraph" / "cascades", "ieee24")
            full = PowerGraphDataset(raw, "binary"); labels = full.labels; dims = (3, 2, 4)
            args.batch_size = 128
        dataset_runs = payload["runs"].setdefault(dataset_name, {})
        for model_name in requested:
            records = dataset_runs.setdefault(model_name, []); done = {int(item["seed"]) for item in records}
            for seed in map(int, args.seeds.split(",")):
                if seed in done: continue
                if dataset_name == "opfdata": train, test = converted["train"], converted["test"]
                else:
                    train_idx, _, test_idx = paper_split(labels, seed)
                    full.x_mean, full.x_std = feature_statistics(full, full.indices[train_idx])
                    train, test = torch.utils.data.Subset(full, train_idx), torch.utils.data.Subset(full, test_idx)
                result = run_one(dataset_name, model_name, seed, train, test, dims, args, payload)
                records.append(result); save_json(args.output, payload)
                write_markdown(args.output.with_suffix(".md"), payload)
                print(f"COMPLETED runtime {dataset_name}/{model_name} seed={seed}: {result}", flush=True)
    write_markdown(args.output.with_suffix(".md"), payload)


if __name__ == "__main__":
    main()
