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
from scgnn.same_color import EPS_TRUE, OracleGateClassifier, cached_cycle_barrier
from scgnn.utils import resolve_device, save_json, seed_everything


MODELS = ("gcn", "gat", "local_gate", "degree_gate", "fixed_er", "stopgrad",
          "st_a", "st_d", "oracle_local", "oracle_st")
AUDITS = ("gin_blind", "fixed_er_blind")


def make_model(name, args):
    if name == "oracle_local":
        return OracleGateClassifier(2, spanning=False, hidden=args.hidden, layers=args.layers, dropout=args.dropout)
    if name == "oracle_st":
        return OracleGateClassifier(2, spanning=True, hidden=args.hidden, layers=args.layers, dropout=args.dropout)
    base = "gin" if name == "gin_blind" else "fixed_er" if name == "fixed_er_blind" else name
    return GraphClassifier(1 if name in AUDITS else 2, 2, model=base, hidden_channels=args.hidden,
                           num_layers=args.layers, dropout=args.dropout, readout="mean_max")


def colour_blind(graph):
    result = graph.clone(); result.x = torch.ones((graph.num_nodes, 1), dtype=graph.x.dtype); return result


@torch.no_grad()
def evaluate(model, dataset, args):
    model.eval(); total_loss = correct = count = 0
    loader = DataLoader(dataset, batch_size=args.batch_size, pin_memory=args.device_obj.type == "cuda")
    for batch in loader:
        batch = batch.to(args.device_obj, non_blocking=True); output = model(batch)
        total_loss += float(F.cross_entropy(output, batch.y.view(-1), reduction="sum"))
        correct += int((output.argmax(-1) == batch.y.view(-1)).sum()); count += batch.num_graphs
    return total_loss / count, correct / count


@torch.no_grad()
def conductance_ratio(model, dataset, args):
    if isinstance(model, OracleGateClassifier): return EPS_TRUE
    layer = next((item for item in getattr(model, "layers", []) if isinstance(item, SpanningTreeConv)), None)
    if layer is None: return None
    real_values, decoy_values = [], []
    model.eval()
    for batch in DataLoader(dataset, batch_size=args.batch_size):
        batch = batch.to(args.device_obj); model(batch)
        unique, inverse = canonical_undirected_edges(batch.edge_index, batch.x.size(0))
        real_directed = batch.edge_real[batch.edge_index[0] != batch.edge_index[1]].float()
        unique_real = torch.zeros(unique.size(1), device=args.device_obj)
        unique_real.scatter_reduce_(0, inverse, real_directed, reduce="amax", include_self=True)
        weight = layer.last_conductance
        real_values.append(weight[unique_real > .5]); decoy_values.append(weight[unique_real < .5])
    return float(torch.cat(decoy_values).mean() / torch.cat(real_values).mean().clamp_min(1e-12))


def train_restart(name, seed, restart, train, val, test, args):
    run_seed = seed * 100 + restart; seed_everything(run_seed)
    model = make_model(name, args).to(args.device_obj)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    best_loss, best_accuracy, best_epoch, best_state, stale = float("inf"), 0.0, 0, None, 0
    epoch_seconds = []; peak = 0.0
    if args.device_obj.type == "cuda": torch.cuda.reset_peak_memory_stats(args.device_obj)
    for epoch in range(1, args.epochs + 1):
        loader = DataLoader(train, batch_size=args.batch_size, shuffle=True,
                            generator=torch.Generator().manual_seed(run_seed * 1000 + epoch),
                            pin_memory=args.device_obj.type == "cuda")
        if args.device_obj.type == "cuda": torch.cuda.synchronize()
        started = time.perf_counter(); model.train()
        for batch in loader:
            batch = batch.to(args.device_obj, non_blocking=True); optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(batch), batch.y.view(-1)); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); optimizer.step()
        if args.device_obj.type == "cuda": torch.cuda.synchronize()
        epoch_seconds.append(time.perf_counter() - started)
        val_loss, val_accuracy = evaluate(model, val, args)
        if val_loss < best_loss - 1e-8:
            best_loss, best_accuracy, best_epoch = val_loss, val_accuracy, epoch
            best_state, stale = copy.deepcopy(model.state_dict()), 0
        else: stale += 1
        if stale >= args.patience: break
    model.load_state_dict(best_state); test_loss, test_accuracy = evaluate(model, test, args)
    rho = conductance_ratio(model, test, args)
    if args.device_obj.type == "cuda": peak = torch.cuda.max_memory_allocated(args.device_obj) / 1024**2
    return model, {"restart": restart, "val_loss": best_loss, "val_accuracy": best_accuracy,
                   "best_epoch": best_epoch, "test_loss": test_loss, "test_accuracy": test_accuracy,
                   "rho": rho, "success": test_accuracy > .95,
                   "epoch_seconds": epoch_seconds,
                   "clean_seconds_per_epoch": float(np.mean(epoch_seconds[1:])) if len(epoch_seconds) > 1 else None,
                   "peak_memory_mb": peak}


def run_seed(name, seed, train, val, test, args):
    checkpoint_dir = args.output.parent / "checkpoints"; checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = checkpoint_dir / f"cycle_n{args.n}_{name}_seed{seed}.pt"
    attempts, best_info, best_state = [], None, None
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        attempts, best_info, best_state = state["attempts"], state["best_info"], state["best_state"]
    for restart in range(len(attempts), args.restarts):
        model, info = train_restart(name, seed, restart, train, val, test, args); attempts.append(info)
        if best_info is None or info["val_loss"] < best_info["val_loss"]:
            best_info, best_state = info, {key: value.detach().cpu() for key, value in model.state_dict().items()}
        temporary = checkpoint.with_suffix(".pt.tmp")
        torch.save({"attempts": attempts, "best_info": best_info, "best_state": best_state}, temporary)
        temporary.replace(checkpoint)
    checkpoint.unlink(missing_ok=True)
    model = make_model(name, args)
    return {"seed": seed, "selected_restart": best_info["restart"], "restarts": attempts,
            "test_accuracy": best_info["test_accuracy"], "rho": best_info["rho"],
            "success": best_info["success"], "parameters": sum(p.numel() for p in model.parameters()),
            "clean_seconds_per_epoch": float(np.nanmean([x["clean_seconds_per_epoch"] for x in attempts])),
            "peak_memory_mb": max(x["peak_memory_mb"] for x in attempts)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, required=True); parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("data/cycle_v5"))
    parser.add_argument("--models", default=",".join(MODELS)); parser.add_argument("--seeds", default="0,1,2,3,4,5,6,7,8,9")
    parser.add_argument("--graphs", type=int, default=3000); parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--layers", type=int, default=4); parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--patience", type=int, default=20); parser.add_argument("--restarts", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=50); parser.add_argument("--dropout", type=float, default=.1)
    parser.add_argument("--device", default="cuda"); parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(); args.device_obj = resolve_device(args.device)
    requested = args.models.split(","); unknown = set(requested) - set(MODELS) - set(AUDITS)
    if unknown: raise ValueError(f"Unknown models: {sorted(unknown)}")
    dataset = cached_cycle_barrier(args.data_root, args.n, args.graphs, 5000 + args.n)
    train, val, test = dataset[:2000], dataset[2000:2500], dataset[2500:]
    if any(name in AUDITS for name in requested):
        train, val, test = ([colour_blind(graph) for graph in part] for part in (train, val, test))
    if args.resume and args.output.exists(): payload = json.loads(args.output.read_text(encoding="utf-8"))
    else:
        payload = {"config": {key: str(value) if isinstance(value, (Path, torch.device)) else value
                              for key, value in vars(args).items() if key != "resume"}, "runs": {}}
        save_json(args.output, payload)
    for name in requested:
        records = payload["runs"].setdefault(name, []); done = {int(item["seed"]) for item in records}
        seeds = range(5) if name in AUDITS else map(int, args.seeds.split(","))
        for seed in seeds:
            if seed in done: continue
            result = run_seed(name, seed, train, val, test, args); records.append(result); save_json(args.output, payload)
            print(f"CYCLE n={args.n} {name} seed={seed} acc={result['test_accuracy']:.4f}", flush=True)


if __name__ == "__main__": main()
