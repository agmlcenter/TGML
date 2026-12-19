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

from scgnn.power import OPFBusDataset, PowerGraphDataset, feature_statistics, find_powergraph_raw, opf_statistics
from scgnn.power_models import PowerHybridModel, PowerModel
from scgnn.utils import resolve_device, save_json, seed_everything


MODELS = ("deep_st_d", "deep_st_a", "hybrid_learned_c", "deep_physical_er_feature",
          "physical_er_feature_clipped")


def split_power(labels, seed):
    indices = np.arange(labels.size)
    train, remainder = train_test_split(indices, test_size=.15, random_state=seed, stratify=labels)
    val, test = train_test_split(remainder, test_size=2 / 3, random_state=seed, stratify=labels[remainder])
    return train, val, test


def params(model): return sum(parameter.numel() for parameter in model.parameters())


def build(dataset, name, dims):
    in_channels, out_channels, edge_channels = dims; graph_level = dataset == "powergraph"
    diameter = 7 if graph_level else 6
    if name == "hybrid_learned_c":
        return PowerHybridModel(in_channels, out_channels, edge_channels=edge_channels,
                                hidden_channels=64, num_layers=diameter, dropout=.1,
                                graph_level=graph_level)
    if name == "deep_st_d": hidden, layers = (88 if graph_level else 90), diameter
    elif name == "deep_st_a": hidden, layers = (64 if graph_level else 65), diameter
    elif name == "deep_physical_er_feature": hidden, layers = 64, diameter
    elif name == "physical_er_feature_clipped": hidden, layers = 64, 3
    else: raise ValueError(name)
    return PowerModel(in_channels, out_channels, model=name, edge_channels=edge_channels,
                      hidden_channels=hidden, num_layers=layers, dropout=.1,
                      graph_level=graph_level)


@torch.no_grad()
def evaluate_power(model, loader, device):
    model.eval(); truth, prediction, probability, losses = [], [], [], []
    for batch in loader:
        batch = batch.to(device, non_blocking=True); output = model(batch)
        losses.append(float(F.cross_entropy(output, batch.y.view(-1))))
        truth.extend(batch.y.view(-1).cpu().tolist()); prediction.extend(output.argmax(-1).cpu().tolist())
        probability.extend(output.softmax(-1)[:, 1].cpu().tolist())
    metrics = {"accuracy": float(accuracy_score(truth, prediction)),
               "balanced_accuracy": float(balanced_accuracy_score(truth, prediction)),
               "f1": float(f1_score(truth, prediction, zero_division=0)),
               "auroc": float(roc_auc_score(truth, probability)), "loss": float(np.mean(losses))}
    return metrics["balanced_accuracy"], metrics


@torch.no_grad()
def evaluate_opf(model, loader, device, y_stats):
    model.eval(); squared = absolute = None; count = 0
    for batch in loader:
        batch = batch.to(device, non_blocking=True)
        prediction, target = y_stats.invert(model(batch).cpu()), y_stats.invert(batch.y.cpu())
        error = prediction - target; sq, ab = error.square().sum(0), error.abs().sum(0)
        squared = sq if squared is None else squared + sq; absolute = ab if absolute is None else absolute + ab
        count += error.size(0)
    rmse, mae = torch.sqrt(squared / count), absolute / count
    metrics = {"mae_mean": float(mae.mean()), "rmse_mean": float(rmse.mean()),
               "mae_per_target": mae.tolist(), "rmse_per_target": rmse.tolist()}
    return -metrics["rmse_mean"], metrics


def fit(model, train, val, test, dataset, seed, args, y_stats=None):
    seed_everything(seed); model = model.to(args.device_obj)
    generator = torch.Generator().manual_seed(seed)
    options = {"batch_size": args.batch_size, "pin_memory": args.device_obj.type == "cuda"}
    train_loader = DataLoader(train, shuffle=True, generator=generator, **options)
    val_loader, test_loader = DataLoader(val, **options), DataLoader(test, **options)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    checkpoint_dir = args.output.parent / "checkpoints"; checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = checkpoint_dir / f"real_{dataset}_{args.current_model}_seed{seed}.pt"
    best_score, best_epoch, best_state, stale = -float("inf"), 0, None, 0
    first_epoch, previous_seconds, previous_peak = 1, 0.0, 0.0
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location=args.device_obj, weights_only=False)
        model.load_state_dict(state["model"]); optimizer.load_state_dict(state["optimizer"])
        best_score, best_epoch, best_state, stale = state["best_score"], state["best_epoch"], state["best_state"], state["stale"]
        first_epoch, previous_seconds, previous_peak = state["epoch"] + 1, state["seconds"], state["peak_memory_mb"]
        generator.set_state(state["loader_generator_state"]); random.setstate(state["python_rng_state"])
        np.random.set_state(state["numpy_rng_state"]); torch.set_rng_state(state["torch_rng_state"])
        if args.device_obj.type == "cuda": torch.cuda.set_rng_state_all(state["cuda_rng_states"])
    if args.device_obj.type == "cuda": torch.cuda.reset_peak_memory_stats(args.device_obj)
    started = time.perf_counter()
    for epoch in range(first_epoch, 61):
        model.train()
        for batch in train_loader:
            batch = batch.to(args.device_obj, non_blocking=True); optimizer.zero_grad(set_to_none=True)
            output = model(batch)
            if dataset == "powergraph":
                counts = torch.bincount(batch.y.view(-1), minlength=2).float().clamp_min(1)
                loss = F.cross_entropy(output, batch.y.view(-1), weight=counts.sum() / (2 * counts))
            else: loss = F.mse_loss(output, batch.y)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); optimizer.step()
        score, validation = (evaluate_power(model, val_loader, args.device_obj) if dataset == "powergraph"
                             else evaluate_opf(model, val_loader, args.device_obj, y_stats))
        if score > best_score + 1e-10:
            best_score, best_epoch, best_state, stale = score, epoch, copy.deepcopy(model.state_dict()), 0
        else: stale += 1
        peak = max(previous_peak, torch.cuda.max_memory_allocated(args.device_obj) / 1024**2
                   if args.device_obj.type == "cuda" else 0.0)
        temporary = checkpoint.with_suffix(".pt.tmp")
        torch.save({"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "best_score": best_score, "best_epoch": best_epoch, "best_state": best_state, "stale": stale,
                    "seconds": previous_seconds + time.perf_counter() - started, "peak_memory_mb": peak,
                    "loader_generator_state": generator.get_state(), "python_rng_state": random.getstate(),
                    "numpy_rng_state": np.random.get_state(), "torch_rng_state": torch.get_rng_state(),
                    "cuda_rng_states": torch.cuda.get_rng_state_all() if args.device_obj.type == "cuda" else []}, temporary)
        temporary.replace(checkpoint)
        print(f"V4 {dataset}/{args.current_model} seed={seed} epoch={epoch} val={validation}", flush=True)
        if stale >= 12: break
    model.load_state_dict(best_state)
    _, testing = (evaluate_power(model, test_loader, args.device_obj) if dataset == "powergraph"
                  else evaluate_opf(model, test_loader, args.device_obj, y_stats))
    total_seconds = previous_seconds + time.perf_counter() - started
    peak = max(previous_peak, torch.cuda.max_memory_allocated(args.device_obj) / 1024**2
               if args.device_obj.type == "cuda" else 0.0)
    checkpoint.unlink(missing_ok=True)
    return {"seed": seed, "best_epoch": best_epoch, "seconds": total_seconds,
            "peak_memory_mb": peak, "parameters": params(model), "test": testing}


def deep_a_allowed(runtime_path: Path):
    if not runtime_path.exists(): return True, "clean runtime file absent"
    runtime = json.loads(runtime_path.read_text(encoding="utf-8"))["runs"].get("powergraph", {})
    deep_a = {item["seed"]: item["mean_seconds_per_epoch"] for item in runtime.get("deep_st_a", [])}
    local = {item["seed"]: item["mean_seconds_per_epoch"] for item in runtime.get("deep_local_gate", [])}
    ratios = {seed: deep_a[seed] / local[seed] for seed in deep_a.keys() & local.keys()}
    return not any(value > 3 for value in ratios.values()), json.dumps(ratios, sort_keys=True)


def append_deviation(path: Path, message: str):
    existing = path.read_text(encoding="utf-8") if path.exists() else "# V4 deviations\n"
    if message not in existing: path.write_text(existing.rstrip() + "\n- " + message + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("opfdata", "powergraph", "both"), default="both")
    parser.add_argument("--models", default=",".join(MODELS)); parser.add_argument("--seeds", default="42,43,44,45,46,47,48,49,50,51")
    parser.add_argument("--data-root", type=Path, default=Path("data")); parser.add_argument("--output", type=Path, default=Path("results_v4/real_v4.json"))
    parser.add_argument("--runtime", type=Path, default=Path("results_v4/runtime_clean.json"))
    parser.add_argument("--deviations", type=Path, default=Path("results_v4/deviations.md"))
    parser.add_argument("--device", default="cuda"); parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(); args.device_obj = resolve_device(args.device)
    requested = args.models.split(","); unknown = set(requested) - set(MODELS)
    if unknown: raise ValueError(f"Unknown models {sorted(unknown)}")
    if args.resume and args.output.exists(): payload = json.loads(args.output.read_text(encoding="utf-8"))
    else:
        payload = {"config": {"models": requested, "seeds": args.seeds, "protocol": "V3 frozen",
                    "depths": {"powergraph": 7, "opfdata": 6},
                    "widths": {"deep_st_d": {"powergraph": 88, "opfdata": 90},
                               "deep_st_a": {"powergraph": 64, "opfdata": 65}}},
                   "runs": {}, "not_applicable": [], "reference_v3": {}}
        for dataset, file in (("opfdata", Path("results_v3/opfdata_case14.json")),
                              ("powergraph", Path("results_v3/powergraph_ieee24.json"))):
            source = json.loads(file.read_text(encoding="utf-8"))["runs"]
            payload["reference_v3"][dataset] = {name: source[name] for name in
                ("deep_local_gate", "deep_gat", "graphgps", "st_d")}
        save_json(args.output, payload)
    datasets = ["opfdata", "powergraph"] if args.dataset == "both" else [args.dataset]
    allow_power_a, ratio_text = deep_a_allowed(args.runtime)
    if not allow_power_a:
        append_deviation(args.deviations, "PowerGraph deep A-ST full training was omitted by the preregistered 3x rule; clean per-seed deep-A/deep-local epoch ratios were " + ratio_text + ".")
    for dataset in datasets:
        if dataset == "opfdata":
            native = {split: OPFDataset(str(args.data_root / "OPFData"), split=split,
                      case_name="pglib_opf_case14_ieee", num_groups=1,
                      topological_perturbations=True) for split in ("train", "val", "test")}
            x_stats, y_stats = opf_statistics(native["train"])
            converted = {split: OPFBusDataset(value, x_stats, y_stats) for split, value in native.items()}
            sample = converted["train"][0]; dims = (sample.x.size(1), sample.y.size(1), sample.edge_attr.size(1)); args.batch_size = 1024
        else:
            raw = find_powergraph_raw(args.data_root / "PowerGraph" / "cascades", "ieee24")
            full = PowerGraphDataset(raw, "binary"); labels = full.labels; dims = (3, 2, 4); y_stats = None; args.batch_size = 128
        task_runs = payload["runs"].setdefault(dataset, {})
        for name in requested:
            if name == "physical_er_feature_clipped" and dataset != "powergraph":
                marker = f"{dataset}/{name}"
                if marker not in payload["not_applicable"]: payload["not_applicable"].append(marker); save_json(args.output, payload)
                continue
            if name == "deep_st_a" and dataset == "powergraph" and not allow_power_a:
                marker = f"{dataset}/{name}: omitted by 3x runtime rule"
                if marker not in payload["not_applicable"]: payload["not_applicable"].append(marker); save_json(args.output, payload)
                continue
            records = task_runs.setdefault(name, []); done = {int(item["seed"]) for item in records}
            for seed in map(int, args.seeds.split(",")):
                if seed in done: continue
                seed_everything(seed); model = build(dataset, name, dims)
                reference = PowerModel(dims[0], dims[1], model="deep_local_gate", edge_channels=dims[2],
                                       hidden_channels=64, num_layers=7 if dataset == "powergraph" else 6,
                                       dropout=.1, graph_level=dataset == "powergraph")
                if name in {"deep_st_a", "deep_st_d"} and not .9 <= params(model) / params(reference) <= 1.1:
                    raise RuntimeError(f"{dataset}/{name} parameter ratio outside ±10%")
                if dataset == "opfdata": train, val, test = converted["train"], converted["val"], converted["test"]
                else:
                    train_idx, val_idx, test_idx = split_power(labels, seed)
                    full.x_mean, full.x_std = feature_statistics(full, full.indices[train_idx])
                    train, val, test = (torch.utils.data.Subset(full, part) for part in (train_idx, val_idx, test_idx))
                args.current_model = name; result = fit(model, train, val, test, dataset, seed, args, y_stats)
                records.append(result); save_json(args.output, payload)
                print(f"COMPLETED V4 {dataset}/{name} seed={seed}: {result['test']}", flush=True)


if __name__ == "__main__":
    main()
