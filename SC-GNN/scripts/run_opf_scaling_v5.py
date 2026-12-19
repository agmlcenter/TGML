from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from pathlib import Path

import networkx as nx
import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.datasets import OPFDataset
from torch_geometric.loader import DataLoader

from scgnn.power import OPFBusDataset, hetero_to_bus_graph, opf_statistics
from scgnn.power_models import PowerGPSModel, PowerModel
from scgnn.centrality import canonical_undirected_edges, spanning_centrality
from scgnn.utils import resolve_device, save_json, seed_everything


CASE_NAMES = {
    30: "pglib_opf_case30_ieee", 57: "pglib_opf_case57_ieee",
    118: "pglib_opf_case118_ieee", 500: "pglib_opf_case500_goc",
}
MODELS = ("st_d_d8", "local_d4", "local_d8", "local_d16", "gat_d4", "gat_d8", "gat_d16",
          "physical_feature_d8", "physical_gate_d8", "gps_d4", "gps_d8", "st_d_d4", "st_a_d8")


def count(model): return sum(parameter.numel() for parameter in model.parameters())


def specification(name):
    family, depth = name.rsplit("_d", 1); return family, int(depth)


def instantiate(name, width, dims, fp64_spanning=False, fp64_device=None):
    family, depth = specification(name); in_channels, out_channels, edge_channels = dims
    if family == "gps":
        return PowerGPSModel(in_channels, out_channels, edge_channels=edge_channels, hidden_channels=width,
                             num_layers=depth, dropout=.1, heads=2, graph_level=False)
    aliases = {"local": "deep_local_gate", "gat": "deep_gat", "physical_feature": "deep_physical_er_feature",
               "physical_gate": "physical_er_gate", "st_d": "deep_st_d", "st_a": "deep_st_a"}
    return PowerModel(in_channels, out_channels, model=aliases[family], edge_channels=edge_channels,
                      hidden_channels=width, num_layers=depth, dropout=.1, graph_level=False,
                      spanning_compute_dtype=torch.float64 if fp64_spanning and family in {"st_d", "st_a"} else None,
                      spanning_compute_device=fp64_device if fp64_spanning and family in {"st_d", "st_a"} else None)


def matched_widths(dims):
    widths = {}
    targets = {depth: count(instantiate(f"st_d_d{depth}", 64, dims)) for depth in (4, 8, 16)}
    for name in MODELS:
        family, depth = specification(name); target = targets[depth]
        candidates = range(8, 161, 2) if family == "gps" else range(8, 161)
        width = min(candidates, key=lambda value: abs(count(instantiate(name, value, dims)) - target))
        ratio = count(instantiate(name, width, dims)) / target
        if not .9 <= ratio <= 1.1:
            raise RuntimeError(f"Cannot parameter-match {name}: width={width}, ratio={ratio}")
        widths[name] = {"width": width, "parameters": count(instantiate(name, width, dims)),
                        "target_parameters": target, "ratio": ratio}
    return widths


@torch.no_grad()
def evaluate(model, loader, device, y_stats):
    model.eval(); squared = absolute = None; total = 0
    for batch in loader:
        batch = batch.to(device, non_blocking=True)
        prediction = y_stats.invert(model(batch).cpu()); target = y_stats.invert(batch.y.cpu())
        error = prediction - target; sq, ab = error.square().sum(0), error.abs().sum(0)
        squared = sq if squared is None else squared + sq; absolute = ab if absolute is None else absolute + ab
        total += error.size(0)
    rmse, mae = torch.sqrt(squared / total), absolute / total
    return {"rmse_mean": float(rmse.mean()), "mae_mean": float(mae.mean()),
            "rmse_per_target": rmse.tolist(), "mae_per_target": mae.tolist()}


def fit(model, train, val, test, y_stats, name, seed, args):
    seed_everything(seed); model = model.to(args.device_obj)
    generator = torch.Generator().manual_seed(seed)
    options = {"batch_size": args.batch_size, "pin_memory": args.device_obj.type == "cuda"}
    train_loader = DataLoader(train, shuffle=True, generator=generator, **options)
    val_loader, test_loader = DataLoader(val, **options), DataLoader(test, **options)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    checkpoint_dir = args.output.parent / "checkpoints"; checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = checkpoint_dir / f"scaling_case{args.case}_{name}_seed{seed}.pt"
    best_score, best_epoch, best_state, stale = float("inf"), 0, None, 0
    first_epoch, elapsed, epoch_seconds, previous_peak = 1, 0.0, [], 0.0
    if checkpoint.exists():
        # RNG states are CPU ByteTensors.  Loading the whole checkpoint directly
        # onto CUDA turns them into CUDA ByteTensors, which Generator.set_state
        # rejects when resuming an interrupted run.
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
        metrics = evaluate(model, val_loader, args.device_obj, y_stats); score = metrics["rmse_mean"]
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
        print(f"SCALING case{args.case} {name} seed={seed} epoch={epoch} val_rmse={score:.7f} sec={epoch_seconds[-1]:.3f}", flush=True)
        if stale >= 12: break
    model.load_state_dict(best_state); test_metrics = evaluate(model, test_loader, args.device_obj, y_stats)
    seconds = elapsed + time.perf_counter() - run_started
    peak = max(previous_peak, torch.cuda.max_memory_allocated(args.device_obj) / 1024**2
               if args.device_obj.type == "cuda" else 0.0)
    checkpoint.unlink(missing_ok=True)
    clean = float(np.mean(epoch_seconds[1:])) if len(epoch_seconds) > 1 else float("nan")
    return {"seed": seed, "best_epoch": best_epoch, "seconds": seconds, "epoch_seconds": epoch_seconds,
            "clean_seconds_per_epoch": clean, "peak_memory_mb": peak, "parameters": count(model), "test": test_metrics}


def topology_diagnostics(native):
    topologies = {}; union = nx.Graph()
    for split, dataset in native.items():
        for index in range(len(dataset)):
            graph = hetero_to_bus_graph(dataset[index]); edges = graph.edge_index[:, :graph.edge_index.size(1) // 2].t().tolist()
            key = tuple(sorted((min(u, v), max(u, v)) for u, v in edges))
            topologies.setdefault(key, graph.num_nodes); union.add_nodes_from(range(graph.num_nodes)); union.add_edges_from(edges)
    diameters = []
    for edges, nodes in topologies.items():
        graph = nx.Graph(); graph.add_nodes_from(range(nodes)); graph.add_edges_from(edges)
        if nx.is_connected(graph): diameters.append(nx.diameter(graph))
    return {"buses": union.number_of_nodes(), "base_diameter": nx.diameter(union),
            "largest_n_minus_one_diameter": max(diameters), "unique_topologies": len(topologies)}


def append_deviation(path, message):
    text = path.read_text(encoding="utf-8");
    if message not in text: path.write_text(text.rstrip() + "\n- " + message + "\n", encoding="utf-8")


def runtime_probe(model, train, batch_size, device, seed=42):
    seed_everything(seed); model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loader = DataLoader(train, batch_size=batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(seed), pin_memory=device.type == "cuda")
    times = []
    for _ in range(5):
        if device.type == "cuda": torch.cuda.synchronize()
        started = time.perf_counter(); model.train()
        for batch in loader:
            batch = batch.to(device, non_blocking=True); optimizer.zero_grad(set_to_none=True)
            loss = F.mse_loss(model(batch), batch.y); loss.backward(); optimizer.step()
        if device.type == "cuda": torch.cuda.synchronize()
        times.append(time.perf_counter() - started)
    del model, optimizer
    if device.type == "cuda": torch.cuda.empty_cache()
    return {"all_epoch_seconds": times, "clean_seconds_per_epoch": float(np.mean(times[1:]))}


def fp64_factorization_benchmark(sample, cuda_device, copies=4):
    unique, _ = canonical_undirected_edges(sample.edge_index, sample.num_nodes)
    edges = torch.cat([unique + index * sample.num_nodes for index in range(copies)], dim=1)
    nodes = copies * sample.num_nodes; output = {}
    for label, device in (("cpu", torch.device("cpu")), ("cuda", cuda_device)):
        times = []
        for repeat in range(3):
            weight = torch.ones(edges.size(1), dtype=torch.float32, device=device, requires_grad=True)
            local_edges = edges.to(device)
            if device.type == "cuda": torch.cuda.synchronize(device)
            started = time.perf_counter()
            marginal = spanning_centrality(local_edges, weight, nodes, compute_dtype=torch.float64).marginal
            marginal.square().sum().backward()
            if device.type == "cuda": torch.cuda.synchronize(device)
            times.append(time.perf_counter() - started)
        output[label] = {"all_seconds": times, "mean_seconds_excluding_warmup": float(np.mean(times[1:]))}
    output["selected_device"] = min(("cpu", "cuda"), key=lambda name: output[name]["mean_seconds_excluding_warmup"])
    output["copies"] = copies; return output


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--case", type=int, choices=CASE_NAMES, required=True)
    parser.add_argument("--output", type=Path, required=True); parser.add_argument("--data-root", type=Path, default=Path("data/OPFData"))
    parser.add_argument("--models", default=",".join(MODELS)); parser.add_argument("--device", default="cuda")
    parser.add_argument("--deviations", type=Path, default=Path("results_v5/deviations.md")); parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(); args.device_obj = resolve_device(args.device); args.batch_size = 64 if args.case == 500 else 1024
    case_name = CASE_NAMES[args.case]
    native = {split: OPFDataset(str(args.data_root), split=split, case_name=case_name, num_groups=1,
              topological_perturbations=True) for split in ("train", "val", "test")}
    x_stats, y_stats = opf_statistics(native["train"])
    converted = {split: OPFBusDataset(value, x_stats, y_stats) for split, value in native.items()}
    sample = converted["train"][0]; dims = (sample.x.size(1), sample.y.size(1), sample.edge_attr.size(1)); widths = matched_widths(dims)
    if args.resume and args.output.exists(): payload = json.loads(args.output.read_text(encoding="utf-8"))
    else:
        payload = {"config": {"case": args.case, "case_name": case_name, "batch_size": args.batch_size,
                   "protocol": "AdamW lr=1e-3, dropout=.1, wd=1e-4, 60 epochs, patience=12",
                   "widths": widths, "seeds": "42-46 for case30/57; 42-51 case118; conditional case500"},
                   "diagnostics": topology_diagnostics(native), "runs": {}, "not_run": []}
        save_json(args.output, payload)
    if args.case == 500 and "fp64_factorization_benchmark" not in payload:
        payload["fp64_factorization_benchmark"] = fp64_factorization_benchmark(sample, args.device_obj)
        save_json(args.output, payload)
    fp64_device = payload.get("fp64_factorization_benchmark", {}).get("selected_device")
    requested = args.models.split(","); unknown = set(requested) - set(MODELS)
    if unknown: raise ValueError(f"Unknown models {sorted(unknown)}")
    default_seeds = list(range(42, 47)) if args.case in {30, 57} else list(range(42, 52))
    for name in requested:
        records = payload["runs"].setdefault(name, []); done = {int(item["seed"]) for item in records}
        seeds = default_seeds
        if args.case == 500 and name == "st_d_d8" and records:
            seeds = list(range(42, 48)) if records[0]["seconds"] > 7200 else default_seeds
        if args.case == 500 and name != "st_d_d8":
            d_records = payload["runs"].get("st_d_d8", [])
            if not d_records: raise RuntimeError("case500 must complete D-ST(8) seed42 before other models")
            seeds = list(range(42, 48)) if d_records[0]["seconds"] > 7200 else default_seeds
        if name == "st_a_d8":
            local = payload["runs"].get("local_d8", [])
            if not local: raise RuntimeError("local_d8 must run before A-ST runtime decision")
            local_time = np.mean([item["clean_seconds_per_epoch"] for item in local[:2]])
            probes = payload.setdefault("runtime_probes", {})
            if name not in probes:
                probe_model = instantiate(name, widths[name]["width"], dims,
                                          fp64_spanning=args.case == 500, fp64_device=fp64_device)
                probes[name] = runtime_probe(probe_model, converted["train"], args.batch_size, args.device_obj)
                save_json(args.output, payload)
            ratio = probes[name]["clean_seconds_per_epoch"] / local_time
            if ratio > 3:
                message = f"case{args.case} A-ST(8) omitted by 3x rule; clean A-ST/local epoch ratio was {ratio:.3f}."
                append_deviation(args.deviations, message); payload["not_run"].append(message); save_json(args.output, payload); continue
        for seed in seeds:
            if seed in done: continue
            fp64 = args.case == 500 and name in {"st_d_d8", "st_d_d4", "st_a_d8"}
            model = instantiate(name, widths[name]["width"], dims, fp64_spanning=fp64, fp64_device=fp64_device)
            result = fit(model, converted["train"], converted["val"], converted["test"], y_stats, name, seed, args)
            records.append(result); save_json(args.output, payload); done.add(seed)
            print(f"COMPLETED case{args.case} {name} seed={seed} rmse={result['test']['rmse_mean']:.7f}", flush=True)
            if args.case == 500 and name == "st_d_d8" and seed == 42 and result["seconds"] > 7200:
                message = "case500 uses 6 seeds because the first full D-ST(8) seed exceeded 2 hours; the smallest exact paired Wilcoxon p is 0.03125."
                append_deviation(args.deviations, message)
                break


if __name__ == "__main__": main()
