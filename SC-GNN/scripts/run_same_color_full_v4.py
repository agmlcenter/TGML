from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader

from scgnn.centrality import canonical_undirected_edges
from scgnn.layers import SpanningTreeConv
from scgnn.models import GraphClassifier
from scgnn.same_color import EPS_TRUE, OracleGateClassifier, cached_matched_same_color
from scgnn.utils import resolve_device, save_json, seed_everything


MODELS = ("gcn", "gat", "local_gate", "degree_gate", "fixed_er", "stopgrad",
          "st_a", "st_d", "oracle_local", "oracle_st")


def paired_parts(dataset, train_count, val_count, test_count):
    pairs = {}
    for graph in dataset:
        adjacency = torch.zeros((graph.num_nodes, graph.num_nodes), dtype=torch.uint8)
        adjacency[graph.edge_index[0], graph.edge_index[1]] = 1
        pairs.setdefault(adjacency.numpy().tobytes(), []).append(graph)
    if not all(sorted(int(graph.y) for graph in pair) == [0, 1] for pair in pairs.values()):
        raise RuntimeError("V4 full controls require exact opposite-label adjacency pairs")
    ordered, output, offset = list(pairs.values()), [], 0
    for count in (train_count, val_count, test_count):
        selected = ordered[offset:offset + count // 2]
        output.append([graph for pair in selected for graph in pair]); offset += count // 2
    return output


def make_model(name, args):
    if name == "oracle_local":
        return OracleGateClassifier(4, spanning=False, hidden=args.hidden, layers=args.layers, dropout=args.dropout)
    if name == "oracle_st":
        return OracleGateClassifier(4, spanning=True, hidden=args.hidden, layers=args.layers, dropout=args.dropout)
    return GraphClassifier(4, 2, model=name, hidden_channels=args.hidden,
                           num_layers=args.layers, dropout=args.dropout, readout="mean_max")


@torch.no_grad()
def evaluate(model, dataset, args):
    model.eval(); loss = correct = count = 0
    for batch in DataLoader(dataset, batch_size=args.batch_size, pin_memory=args.device_obj.type == "cuda"):
        batch = batch.to(args.device_obj, non_blocking=True); output = model(batch)
        loss += float(F.cross_entropy(output, batch.y.view(-1), reduction="sum"))
        correct += int((output.argmax(-1) == batch.y.view(-1)).sum()); count += batch.num_graphs
    return loss / count, correct / count


@torch.no_grad()
def conductance_ratio(model, dataset, args):
    if isinstance(model, OracleGateClassifier): return EPS_TRUE
    layer = next((item for item in getattr(model, "layers", []) if isinstance(item, SpanningTreeConv)
                  and item.mode in {"spanning", "spanning_stopgrad", "local", "degree", "fixed_er"}), None)
    if layer is None: return None
    real_values, decoy_values = [], []
    model.eval()
    for batch in DataLoader(dataset, batch_size=args.batch_size):
        batch = batch.to(args.device_obj); model(batch)
        unique, inverse = canonical_undirected_edges(batch.edge_index, batch.x.size(0))
        directed_real = batch.edge_real[batch.edge_index[0] != batch.edge_index[1]].float()
        unique_real = torch.zeros(unique.size(1), device=args.device_obj)
        unique_real.scatter_reduce_(0, inverse, directed_real, reduce="amax", include_self=True)
        weight = layer.last_conductance
        real_values.append(weight[unique_real > .5]); decoy_values.append(weight[unique_real <= .5])
    return float(torch.cat(decoy_values).mean() / torch.cat(real_values).mean().clamp_min(1e-12))


def train_restart(name, seed, restart, train, val, test, args):
    run_seed = seed * 100 + restart; seed_everything(run_seed); model = make_model(name, args).to(args.device_obj)
    edge_params = []
    for layer in getattr(model, "layers", []):
        if isinstance(layer, SpanningTreeConv): edge_params.extend(layer.edge_mlp.parameters())
    edge_ids = {id(value) for value in edge_params}; other = [value for value in model.parameters() if id(value) not in edge_ids]
    groups = [{"params": other, "lr": args.learning_rate}]
    if edge_params: groups.append({"params": edge_params, "lr": args.edge_learning_rate})
    optimizer = torch.optim.AdamW(groups, weight_decay=0.0)
    best_loss, best_accuracy, best_epoch, best_state, stale = float("inf"), 0.0, 0, None, 0
    if args.device_obj.type == "cuda": torch.cuda.reset_peak_memory_stats(args.device_obj)
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        loader = DataLoader(train, batch_size=args.batch_size, shuffle=True,
                            generator=torch.Generator().manual_seed(run_seed * 1000 + epoch),
                            pin_memory=args.device_obj.type == "cuda")
        model.train()
        for batch in loader:
            batch = batch.to(args.device_obj, non_blocking=True); optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(batch), batch.y.view(-1)); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); optimizer.step()
        val_loss, val_accuracy = evaluate(model, val, args)
        if val_loss < best_loss - 1e-8:
            best_loss, best_accuracy, best_epoch = val_loss, val_accuracy, epoch
            best_state, stale = copy.deepcopy(model.state_dict()), 0
        else: stale += 1
        if stale >= args.patience: break
    model.load_state_dict(best_state)
    test_loss, test_accuracy = evaluate(model, test, args)
    ratio = conductance_ratio(model, test, args)
    info = {"restart": restart, "val_loss": best_loss, "val_accuracy": best_accuracy,
            "best_epoch": best_epoch, "test_loss": test_loss, "test_accuracy": test_accuracy,
            "rho": ratio, "success": test_accuracy > .95, "seconds": time.perf_counter() - started,
            "peak_memory_mb": torch.cuda.max_memory_allocated(args.device_obj) / 1024**2
            if args.device_obj.type == "cuda" else 0.0}
    return model, info


def run_seed(name, seed, train, val, test, args):
    checkpoint_dir = args.output.parent / "checkpoints"; checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = checkpoint_dir / f"same_color_full_n{args.n}_{name}_seed{seed}.pt"
    attempts, best_info, best_model = [], None, None
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location=args.device_obj, weights_only=False)
        attempts, best_info = state["attempts"], state["best_info"]
        best_model = make_model(name, args).to(args.device_obj); best_model.load_state_dict(state["best_state"])
    for restart in range(len(attempts), args.restarts):
        model, info = train_restart(name, seed, restart, train, val, test, args); attempts.append(info)
        if best_info is None or info["val_loss"] < best_info["val_loss"]:
            best_info, best_model = info, model
        temporary = checkpoint.with_suffix(".pt.tmp")
        torch.save({"attempts": attempts, "best_info": best_info, "best_state": best_model.state_dict()}, temporary)
        temporary.replace(checkpoint)
    return {"seed": seed, "selected_restart": best_info["restart"], "restarts": attempts,
            "test_loss": best_info["test_loss"], "test_accuracy": best_info["test_accuracy"],
            "rho": best_info["rho"], "success": best_info["success"],
            "parameters": sum(parameter.numel() for parameter in best_model.parameters()),
            "seconds": sum(item["seconds"] for item in attempts),
            "peak_memory_mb": max(item["peak_memory_mb"] for item in attempts)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--oracle-sweep", type=Path, default=Path("results_v4/same_color_oracle_sweep.json"))
    parser.add_argument("--output", type=Path, default=Path("results_v4/same_color_full_v4.json"))
    parser.add_argument("--data-root", type=Path, default=Path("data/same_color_v4")); parser.add_argument("--n", type=int)
    parser.add_argument("--models", default=",".join(MODELS)); parser.add_argument("--seeds", default="0,1,2,3,4,5,6,7,8,9")
    parser.add_argument("--graphs", type=int, default=3000); parser.add_argument("--train-graphs", type=int, default=2000)
    parser.add_argument("--val-graphs", type=int, default=500); parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--layers", type=int, default=4); parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--patience", type=int, default=20); parser.add_argument("--restarts", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=50); parser.add_argument("--dropout", type=float, default=.2)
    parser.add_argument("--learning-rate", type=float, default=.01); parser.add_argument("--edge-learning-rate", type=float, default=.05)
    parser.add_argument("--device", default="cuda"); parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(); args.device_obj = resolve_device(args.device)
    if args.n is None:
        sweep = json.loads(args.oracle_sweep.read_text(encoding="utf-8")); args.n = sweep.get("chosen_n")
    if args.n is None:
        payload = {
            "status": "stopped_by_preregistration",
            "reason": "No tested n through 256 satisfied oracle local <= 60% and oracle ST >= 99%.",
            "config": {key: str(value) if isinstance(value, (Path, torch.device)) else value
                       for key, value in vars(args).items() if key != "resume"},
            "runs": {},
        }
        save_json(args.output, payload)
        print(payload["reason"], flush=True)
        return
    args.k = args.n // 2
    dataset = cached_matched_same_color(args.data_root, args.n, args.k, args.graphs, 1000 + args.n)
    train, val, test = paired_parts(dataset, args.train_graphs, args.val_graphs,
                                     args.graphs - args.train_graphs - args.val_graphs)
    if args.resume and args.output.exists(): payload = json.loads(args.output.read_text(encoding="utf-8"))
    else:
        payload = {"config": {key: str(value) if isinstance(value, (Path, torch.device)) else value
                              for key, value in vars(args).items() if key != "resume"}, "runs": {}}
        save_json(args.output, payload)
    for name in args.models.split(","):
        if name not in MODELS: raise ValueError(f"Unknown model {name}")
        records = payload["runs"].setdefault(name, []); done = {int(run["seed"]) for run in records}
        for seed in map(int, args.seeds.split(",")):
            if seed in done: continue
            result = run_seed(name, seed, train, val, test, args); records.append(result); save_json(args.output, payload)
            print(f"FULL_V4 n={args.n} {name} seed={seed} acc={result['test_accuracy']:.3f} "
                  f"restart_success={sum(x['success'] for x in result['restarts'])}/{args.restarts}", flush=True)


if __name__ == "__main__":
    main()
