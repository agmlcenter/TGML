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
from torch.utils.data import Subset
from torch_geometric.datasets import OPFDataset
from torch_geometric.loader import DataLoader

from scgnn.power import OPFBusDataset, opf_statistics
from scgnn.utils import resolve_device, save_json, seed_everything
from run_opf_scaling_v5 import CASE_NAMES, count, instantiate, matched_widths


MODELS = ("local_d8", "gat_d8", "physical_feature_d8", "gps_d8", "st_d_d8")


@torch.no_grad()
def metrics(model, dataset, batch_size, device, y_stats):
    loader = DataLoader(dataset, batch_size=batch_size, pin_memory=device.type == "cuda")
    model.eval(); squared = absolute = None; total = 0
    for batch in loader:
        batch = batch.to(device, non_blocking=True)
        prediction, target = y_stats.invert(model(batch).cpu()), y_stats.invert(batch.y.cpu())
        error = prediction - target; sq, ab = error.square().sum(0), error.abs().sum(0)
        squared = sq if squared is None else squared + sq; absolute = ab if absolute is None else absolute + ab
        total += error.size(0)
    rmse, mae = torch.sqrt(squared / total), absolute / total
    return {"rmse_mean": float(rmse.mean()), "mae_mean": float(mae.mean()),
            "rmse_per_target": rmse.tolist(), "mae_per_target": mae.tolist()}


def fit(model, train, val, tests, y_stats, task_key, model_name, seed, args):
    seed_everything(seed); model = model.to(args.device_obj)
    generator = torch.Generator().manual_seed(seed)
    options = {"batch_size": args.batch_size, "pin_memory": args.device_obj.type == "cuda"}
    train_loader = DataLoader(train, shuffle=True, generator=generator, **options)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    checkpoint_dir = args.output.parent / "checkpoints"; checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = checkpoint_dir / f"generalization_{task_key}_{model_name}_seed{seed}.pt"
    best_score, best_epoch, best_state, stale = float("inf"), 0, None, 0
    first_epoch, elapsed, epoch_seconds, previous_peak = 1, 0.0, [], 0.0
    if checkpoint.exists():
        # Keep RNG states as CPU ByteTensors; PyTorch generators reject CUDA
        # RNG-state tensors during interruption recovery.
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"]); optimizer.load_state_dict(state["optimizer"])
        best_score, best_epoch, best_state, stale = state["best_score"], state["best_epoch"], state["best_state"], state["stale"]
        first_epoch, elapsed, epoch_seconds = state["epoch"] + 1, state["elapsed"], state["epoch_seconds"]
        previous_peak = state["peak_memory_mb"]; generator.set_state(state["loader_generator_state"].cpu())
        random.setstate(state["python_rng_state"]); np.random.set_state(state["numpy_rng_state"])
        torch.set_rng_state(state["torch_rng_state"].cpu())
        if args.device_obj.type == "cuda": torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda_rng_states"]])
    if args.device_obj.type == "cuda": torch.cuda.reset_peak_memory_stats(args.device_obj)
    run_started = time.perf_counter()
    for epoch in range(first_epoch, 61):
        if args.device_obj.type == "cuda": torch.cuda.synchronize()
        started = time.perf_counter(); model.train()
        for batch in train_loader:
            batch = batch.to(args.device_obj, non_blocking=True); optimizer.zero_grad(set_to_none=True)
            loss = F.mse_loss(model(batch), batch.y); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); optimizer.step()
        if args.device_obj.type == "cuda": torch.cuda.synchronize()
        epoch_seconds.append(time.perf_counter() - started)
        validation = metrics(model, val, args.batch_size, args.device_obj, y_stats); score = validation["rmse_mean"]
        if score < best_score - 1e-10:
            best_score, best_epoch, best_state, stale = score, epoch, copy.deepcopy(model.state_dict()), 0
        else: stale += 1
        peak = max(previous_peak, torch.cuda.max_memory_allocated(args.device_obj) / 1024**2
                   if args.device_obj.type == "cuda" else 0.0)
        state = {"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                 "best_score": best_score, "best_epoch": best_epoch, "best_state": best_state, "stale": stale,
                 "elapsed": elapsed + time.perf_counter() - run_started, "epoch_seconds": epoch_seconds,
                 "peak_memory_mb": peak, "loader_generator_state": generator.get_state(),
                 "python_rng_state": random.getstate(), "numpy_rng_state": np.random.get_state(),
                 "torch_rng_state": torch.get_rng_state(),
                 "cuda_rng_states": torch.cuda.get_rng_state_all() if args.device_obj.type == "cuda" else []}
        temporary = checkpoint.with_suffix(".pt.tmp"); torch.save(state, temporary); temporary.replace(checkpoint)
        print(f"GENERALIZATION {task_key} {model_name} seed={seed} epoch={epoch} val={score:.7f}", flush=True)
        if stale >= 12: break
    model.load_state_dict(best_state)
    testing = {name: metrics(model, dataset, args.batch_size, args.device_obj, y_stats)
               for name, dataset in tests.items()}
    seconds = elapsed + time.perf_counter() - run_started
    peak = max(previous_peak, torch.cuda.max_memory_allocated(args.device_obj) / 1024**2
               if args.device_obj.type == "cuda" else 0.0)
    checkpoint.unlink(missing_ok=True)
    return {"seed": seed, "best_epoch": best_epoch, "seconds": seconds,
            "clean_seconds_per_epoch": float(np.mean(epoch_seconds[1:])) if len(epoch_seconds) > 1 else None,
            "peak_memory_mb": peak, "parameters": count(model), "test": testing}


def load_case(root, case_name, perturbed):
    return {split: OPFDataset(str(root), split=split, case_name=case_name, num_groups=1,
            topological_perturbations=perturbed) for split in ("train", "val", "test")}


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--mode", choices=("topology", "sample"), required=True)
    parser.add_argument("--output", type=Path, default=Path("results_v5/opf_generalization.json"))
    parser.add_argument("--data-root", type=Path, default=Path("data/OPFData")); parser.add_argument("--device", default="cuda")
    parser.add_argument("--models", default=",".join(MODELS)); parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(); args.device_obj = resolve_device(args.device); args.batch_size = 1024
    case_name = CASE_NAMES[118]; perturbed = load_case(args.data_root, case_name, True)
    if args.mode == "topology":
        unperturbed = load_case(args.data_root, case_name, False); x_stats, y_stats = opf_statistics(unperturbed["train"])
        train, val = OPFBusDataset(unperturbed["train"], x_stats, y_stats), OPFBusDataset(unperturbed["val"], x_stats, y_stats)
        tests = {"id": OPFBusDataset(unperturbed["test"], x_stats, y_stats),
                 "ood": OPFBusDataset(perturbed["test"], x_stats, y_stats)}
    else:
        x_stats, y_stats = opf_statistics(perturbed["train"])
        full_train, val = OPFBusDataset(perturbed["train"], x_stats, y_stats), OPFBusDataset(perturbed["val"], x_stats, y_stats)
        tests = {"test": OPFBusDataset(perturbed["test"], x_stats, y_stats)}; train = None
    sample = val[0]; dims = (sample.x.size(1), sample.y.size(1), sample.edge_attr.size(1)); widths = matched_widths(dims)
    if args.resume and args.output.exists(): payload = json.loads(args.output.read_text(encoding="utf-8"))
    else:
        payload = {"config": {"case": 118, "models": list(MODELS), "widths": widths,
                   "protocol": "V5 frozen, seeds 42-51"}, "topology_shift": {}, "sample_efficiency": {}}
        save_json(args.output, payload)
    requested = args.models.split(","); unknown = set(requested) - set(MODELS)
    if unknown: raise ValueError(f"Unknown models {sorted(unknown)}")
    fractions = (1.0,) if args.mode == "topology" else (.01, .05, .20, 1.0)
    for fraction in fractions:
        section = payload["topology_shift"] if args.mode == "topology" else payload["sample_efficiency"].setdefault(str(fraction), {})
        for name in requested:
            records = section.setdefault(name, []); done = {int(item["seed"]) for item in records}
            for seed in range(42, 52):
                if seed in done: continue
                if args.mode == "sample":
                    rng = np.random.default_rng(seed); size = max(1, int(len(full_train) * fraction))
                    indices = np.sort(rng.choice(len(full_train), size=size, replace=False)); train = Subset(full_train, indices)
                task_key = "topology" if args.mode == "topology" else f"sample_{fraction}"
                model = instantiate(name, widths[name]["width"], dims)
                result = fit(model, train, val, tests, y_stats, task_key, name, seed, args)
                if args.mode == "topology":
                    result["degradation_ratio"] = result["test"]["ood"]["rmse_mean"] / result["test"]["id"]["rmse_mean"]
                else: result["train_indices"] = indices.tolist()
                records.append(result); save_json(args.output, payload)
                print(f"COMPLETED {task_key} {name} seed={seed}", flush=True)


if __name__ == "__main__": main()
