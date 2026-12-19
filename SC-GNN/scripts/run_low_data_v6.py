from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import train_test_split
from torch.utils.data import Subset
from torch_geometric.datasets import OPFDataset
from torch_geometric.loader import DataLoader

from scgnn.power import OPFBusDataset, PowerGraphDataset, feature_statistics, find_powergraph_raw, opf_statistics
from scgnn.power_models import PowerGPSModel, PowerModel
from scgnn.utils import resolve_device, save_json, seed_everything


MODELS = ("local", "physical", "gps", "st_d", "st_r")
FRACTIONS = (0.01, 0.05, 0.20)


def count(model):
    return sum(parameter.numel() for parameter in model.parameters())


def instantiate(name, width, dims, depth, graph_level):
    in_channels, out_channels, edge_channels = dims
    if name == "gps":
        return PowerGPSModel(
            in_channels, out_channels, edge_channels=edge_channels, hidden_channels=width,
            num_layers=depth, dropout=.1, heads=2, graph_level=graph_level,
        )
    aliases = {
        "local": "deep_local_gate", "physical": "deep_physical_er_feature",
        "st_d": "deep_st_d", "st_r": "deep_st_r",
    }
    return PowerModel(
        in_channels, out_channels, model=aliases[name], edge_channels=edge_channels,
        hidden_channels=width, num_layers=depth, dropout=.1, graph_level=graph_level,
    )


def matched_widths(dims, depth, graph_level):
    target = count(instantiate("st_d", 64, dims, depth, graph_level))
    result = {}
    for name in MODELS:
        candidates = range(8, 161, 2) if name == "gps" else range(8, 161)
        width = min(candidates, key=lambda value: abs(count(instantiate(name, value, dims, depth, graph_level)) - target))
        parameters = count(instantiate(name, width, dims, depth, graph_level))
        ratio = parameters / target
        if not .9 <= ratio <= 1.1:
            raise RuntimeError(f"Cannot match {name}: width={width}, ratio={ratio:.3f}")
        result[name] = {"width": width, "parameters": parameters, "target": target, "ratio": ratio}
    return result


def paper_split(labels, seed):
    indices = np.arange(len(labels))
    train, remainder = train_test_split(indices, test_size=.15, random_state=seed, stratify=labels)
    val, test = train_test_split(remainder, test_size=2/3, random_state=seed, stratify=labels[remainder])
    return np.asarray(train), np.asarray(val), np.asarray(test)


def nested_indices(size, seed, fractions, labels=None, base_indices=None):
    rng = np.random.default_rng(seed)
    if base_indices is None:
        base_indices = np.arange(size)
    base_indices = np.asarray(base_indices)
    if labels is None:
        order = rng.permutation(base_indices)
        return {str(f): np.sort(order[:max(1, int(len(order)*f))]) for f in fractions}
    result = {}
    class_orders = {label: rng.permutation(base_indices[labels[base_indices] == label]) for label in np.unique(labels[base_indices])}
    for fraction in fractions:
        chosen = [values[:max(1, int(len(values)*fraction))] for values in class_orders.values()]
        result[str(fraction)] = np.sort(np.concatenate(chosen))
    return result


def digest(indices):
    return hashlib.sha256(np.asarray(indices, dtype=np.int64).tobytes()).hexdigest()[:16]


@torch.no_grad()
def evaluate_opf(model, dataset, batch_size, device, y_stats):
    model.eval(); squared = absolute = None; total = 0
    for batch in DataLoader(dataset, batch_size=batch_size, pin_memory=device.type == "cuda"):
        batch = batch.to(device, non_blocking=True)
        prediction = y_stats.invert(model(batch).cpu()); target = y_stats.invert(batch.y.cpu())
        error = prediction - target; sq, ab = error.square().sum(0), error.abs().sum(0)
        squared = sq if squared is None else squared + sq; absolute = ab if absolute is None else absolute + ab
        total += error.size(0)
    rmse, mae = torch.sqrt(squared/total), absolute/total
    return -float(rmse.mean()), {"rmse_mean": float(rmse.mean()), "mae_mean": float(mae.mean()),
                                "rmse_per_target": rmse.tolist(), "mae_per_target": mae.tolist()}


@torch.no_grad()
def evaluate_power(model, dataset, batch_size, device):
    model.eval(); truth, prediction = [], []
    for batch in DataLoader(dataset, batch_size=batch_size, pin_memory=device.type == "cuda"):
        batch = batch.to(device, non_blocking=True); output = model(batch)
        truth.extend(batch.y.view(-1).cpu().tolist()); prediction.extend(output.argmax(-1).cpu().tolist())
    balanced = float(balanced_accuracy_score(truth, prediction))
    accuracy = float(np.mean(np.asarray(truth) == np.asarray(prediction)))
    return balanced, {"balanced_accuracy": balanced, "accuracy": accuracy}


def fit(model, train, val, test, task_key, model_name, seed, budget, args, y_stats=None):
    seed_everything(seed); model = model.to(args.device_obj)
    generator = torch.Generator().manual_seed(seed)
    options = {"batch_size": args.batch_size, "pin_memory": args.device_obj.type == "cuda"}
    val_fn = (lambda: evaluate_opf(model, val, args.batch_size, args.device_obj, y_stats)
              if args.dataset == "opf118" else evaluate_power(model, val, args.batch_size, args.device_obj))
    test_fn = (lambda: evaluate_opf(model, test, args.batch_size, args.device_obj, y_stats)
               if args.dataset == "opf118" else evaluate_power(model, test, args.batch_size, args.device_obj))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    checkpoint_dir = args.output.parent / "checkpoints"; checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = checkpoint_dir / f"v6_{task_key}_{model_name}_seed{seed}.pt"
    best_score, best_state, best_eval, stale = -float("inf"), None, 0, 0
    completed_epochs, steps, elapsed, epoch_seconds, previous_peak = 0, 0, 0.0, [], 0.0
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"]); optimizer.load_state_dict(state["optimizer"])
        best_score, best_state, best_eval, stale = state["best_score"], state["best_state"], state["best_eval"], state["stale"]
        completed_epochs, steps, elapsed = state["completed_epochs"], state["steps"], state["elapsed"]
        epoch_seconds, previous_peak = state["epoch_seconds"], state["peak_memory_mb"]
        generator.set_state(state["loader_generator_state"].cpu()); random.setstate(state["python_rng_state"])
        np.random.set_state(state["numpy_rng_state"]); torch.set_rng_state(state["torch_rng_state"].cpu())
        if args.device_obj.type == "cuda": torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda_rng_states"]])
    if args.device_obj.type == "cuda": torch.cuda.reset_peak_memory_stats(args.device_obj)
    started_run = time.perf_counter(); evaluation_index = best_eval + stale
    while True:
        if budget == "epoch" and completed_epochs >= 60: break
        if budget == "step" and steps >= args.max_steps: break
        loader = DataLoader(train, shuffle=True, generator=generator, **options)
        if args.device_obj.type == "cuda": torch.cuda.synchronize()
        started_epoch = time.perf_counter(); model.train()
        for batch in loader:
            if budget == "step" and steps >= args.max_steps: break
            batch = batch.to(args.device_obj, non_blocking=True); optimizer.zero_grad(set_to_none=True)
            output = model(batch)
            if args.dataset == "opf118": loss = F.mse_loss(output, batch.y)
            else:
                counts = torch.bincount(batch.y.view(-1), minlength=2).float().clamp_min(1)
                loss = F.cross_entropy(output, batch.y.view(-1), weight=counts.sum()/(2*counts))
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); optimizer.step(); steps += 1
        if args.device_obj.type == "cuda": torch.cuda.synchronize()
        epoch_seconds.append(time.perf_counter()-started_epoch); completed_epochs += 1
        should_validate = budget == "epoch" or steps % args.validation_steps == 0 or steps >= args.max_steps
        if not should_validate: continue
        evaluation_index += 1; score, metrics = val_fn()
        if score > best_score + 1e-10:
            best_score, best_state, best_eval, stale = score, copy.deepcopy(model.state_dict()), evaluation_index, 0
        else: stale += 1
        peak = max(previous_peak, torch.cuda.max_memory_allocated(args.device_obj)/1024**2 if args.device_obj.type == "cuda" else 0.0)
        state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "best_score": best_score,
                 "best_state": best_state, "best_eval": best_eval, "stale": stale,
                 "completed_epochs": completed_epochs, "steps": steps,
                 "elapsed": elapsed + time.perf_counter()-started_run, "epoch_seconds": epoch_seconds,
                 "peak_memory_mb": peak, "loader_generator_state": generator.get_state(),
                 "python_rng_state": random.getstate(), "numpy_rng_state": np.random.get_state(),
                 "torch_rng_state": torch.get_rng_state(),
                 "cuda_rng_states": torch.cuda.get_rng_state_all() if args.device_obj.type == "cuda" else []}
        temporary = checkpoint.with_suffix(".pt.tmp"); torch.save(state, temporary); temporary.replace(checkpoint)
        print(f"V6 {task_key} {model_name} seed={seed} eval={evaluation_index} steps={steps} val={metrics}", flush=True)
        if stale >= 12: break
    if best_state is None: raise RuntimeError("No validation checkpoint was produced")
    model.load_state_dict(best_state); _, testing = test_fn()
    seconds = elapsed + time.perf_counter()-started_run
    peak = max(previous_peak, torch.cuda.max_memory_allocated(args.device_obj)/1024**2 if args.device_obj.type == "cuda" else 0.0)
    checkpoint.unlink(missing_ok=True)
    return {"seed": seed, "best_eval": best_eval, "epochs": completed_epochs, "steps": steps,
            "seconds": seconds, "clean_seconds_per_epoch": float(np.mean(epoch_seconds[1:])) if len(epoch_seconds)>1 else None,
            "peak_memory_mb": peak, "parameters": count(model), "test": testing}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("opf118", "powergraph24"), required=True)
    parser.add_argument("--output", type=Path, required=True); parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--models", default=",".join(MODELS)); parser.add_argument("--fractions", default=".01,.05,.2")
    parser.add_argument("--budgets", default="epoch,step"); parser.add_argument("--seeds", default=",".join(map(str, range(42,52))))
    parser.add_argument("--max-steps", type=int, default=180); parser.add_argument("--validation-steps", type=int, default=3)
    parser.add_argument("--device", default="cuda"); parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(); args.device_obj = resolve_device(args.device)
    requested = args.models.split(","); fractions = tuple(float(v) for v in args.fractions.split(",")); budgets = args.budgets.split(",")
    seeds = tuple(int(v) for v in args.seeds.split(",")); unknown = set(requested)-set(MODELS)
    if unknown: raise ValueError(f"Unknown models: {sorted(unknown)}")
    if args.dataset == "opf118":
        args.batch_size, depth, graph_level = 1024, 8, False
        case = "pglib_opf_case118_ieee"
        native = {split: OPFDataset(str(args.data_root/"OPFData"), split=split, case_name=case, num_groups=1,
                                    topological_perturbations=True) for split in ("train","val","test")}
        x_stats, y_stats = opf_statistics(native["train"])
        train_full, val, test = (OPFBusDataset(native[s], x_stats, y_stats) for s in ("train","val","test"))
        sample = train_full[0]; dims=(sample.x.size(1),sample.y.size(1),sample.edge_attr.size(1)); labels=None
    else:
        args.batch_size, depth, graph_level, y_stats = 128, 7, True, None
        raw = find_powergraph_raw(args.data_root/"PowerGraph"/"cascades", "ieee24")
        train_full = PowerGraphDataset(raw, "binary"); labels=train_full.labels; dims=(3,2,4); val=test=None
    widths = matched_widths(dims, depth, graph_level)
    if args.resume and args.output.exists(): payload=json.loads(args.output.read_text(encoding="utf-8"))
    else:
        payload={"config":{"dataset":args.dataset,"fractions":fractions,"budgets":budgets,"seeds":seeds,
                           "depth":depth,"batch_size":args.batch_size,"max_steps":args.max_steps,
                           "validation_steps":args.validation_steps,"widths":widths,
                           "optimizer":"AdamW lr=1e-3 dropout=.1 wd=1e-4; no tuning"},
                 "subsets":{},"runs":{}}
        save_json(args.output,payload)
    for budget in budgets:
        if args.dataset == "powergraph24" and budget != "epoch": continue
        for fraction in fractions:
            section_key=f"{budget}/{fraction}"; section=payload["runs"].setdefault(section_key,{})
            for seed in seeds:
                if args.dataset == "opf118":
                    nested=nested_indices(len(train_full),seed,fractions); indices=nested[str(fraction)]
                    train=Subset(train_full,indices); current_val,current_test=val,test
                else:
                    base_train,val_idx,test_idx=paper_split(labels,seed)
                    nested=nested_indices(len(train_full),seed,fractions,labels=labels,base_indices=base_train)
                    indices=nested[str(fraction)]; train_full.x_mean,train_full.x_std=feature_statistics(train_full,train_full.indices[indices])
                    train,current_val,current_test=Subset(train_full,indices),Subset(train_full,val_idx),Subset(train_full,test_idx)
                payload["subsets"].setdefault(str(seed),{})[str(fraction)]={"size":len(indices),"sha256_16":digest(indices)}
                for name in requested:
                    records=section.setdefault(name,[]); done={int(item["seed"]) for item in records}
                    if seed in done: continue
                    seed_everything(seed); model=instantiate(name,widths[name]["width"],dims,depth,graph_level)
                    key=f"{args.dataset}_{budget}_{fraction}"
                    result=fit(model,train,current_val,current_test,key,name,seed,budget,args,y_stats)
                    result["subset_size"],result["subset_hash"]=len(indices),digest(indices)
                    records.append(result); save_json(args.output,payload)
                    print(f"COMPLETED {key} {name} seed={seed} test={result['test']}",flush=True)


if __name__ == "__main__": main()
