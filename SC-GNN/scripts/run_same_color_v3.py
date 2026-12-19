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


MODELS = ("gcn", "gat", "local_gate", "degree_gate", "fixed_er", "stopgrad", "st_a", "st_d", "oracle_local", "oracle_st")
RECIPES = ("fixed", "curriculum", "curriculum_warmup")


def balanced_parts(dataset, train_count, val_count, test_count):
    if any(count % 2 for count in (train_count, val_count, test_count)):
        raise ValueError("paired synthetic split sizes must be even")
    pairs = {}
    for graph in dataset:
        adjacency = torch.zeros((graph.num_nodes, graph.num_nodes), dtype=torch.uint8)
        adjacency[graph.edge_index[0], graph.edge_index[1]] = 1
        pairs.setdefault(adjacency.numpy().tobytes(), []).append(graph)
    if not all(sorted(int(graph.y) for graph in pair) == [0, 1] for pair in pairs.values()):
        raise RuntimeError("synthetic dataset does not contain exact opposite-label adjacency pairs")
    ordered = list(pairs.values())
    output, offset = [], 0
    for count in (train_count, val_count, test_count):
        selected = ordered[offset:offset + count // 2]
        output.append([graph for pair in selected for graph in pair])
        offset += count // 2
    if offset > len(ordered): raise ValueError("split sizes exceed paired dataset")
    return output


def model_for(name, args):
    if name == "oracle_local": return OracleGateClassifier(4, spanning=False, hidden=args.hidden, layers=args.layers, dropout=args.dropout)
    if name == "oracle_st": return OracleGateClassifier(4, spanning=True, hidden=args.hidden, layers=args.layers, dropout=args.dropout)
    return GraphClassifier(4, 2, model=name, hidden_channels=args.hidden, num_layers=args.layers, dropout=args.dropout, readout="mean_max")


@torch.no_grad()
def evaluate(model, dataset, batch_size, device):
    model.eval(); loss_sum = correct = count = 0
    for batch in DataLoader(dataset, batch_size=batch_size):
        batch = batch.to(device)
        output = model(batch); loss_sum += float(F.cross_entropy(output, batch.y.view(-1), reduction="sum"))
        correct += int((output.argmax(-1) == batch.y.view(-1)).sum()); count += batch.num_graphs
    return loss_sum / count, correct / count


@torch.no_grad()
def rho(model, dataset, batch_size, device):
    if isinstance(model, OracleGateClassifier): return EPS_TRUE
    layer = next((item for item in getattr(model, "layers", []) if isinstance(item, SpanningTreeConv) and item.mode in {
        "spanning", "spanning_stopgrad", "local", "degree", "fixed_er",
    }), None)
    if layer is None: return None
    real_values, decoy_values = [], []
    model.eval()
    for batch in DataLoader(dataset, batch_size=batch_size):
        batch = batch.to(device)
        model(batch); unique, inverse = canonical_undirected_edges(batch.edge_index, batch.x.size(0))
        directed_real = batch.edge_real[batch.edge_index[0] != batch.edge_index[1]].float()
        unique_real = torch.zeros(unique.size(1), device=device); unique_real.scatter_reduce_(0, inverse, directed_real, reduce="amax", include_self=True)
        weight = layer.last_conductance
        if weight is not None:
            real_values.append(weight[unique_real > .5]); decoy_values.append(weight[unique_real <= .5])
    if not real_values: return None
    return float(torch.cat(decoy_values).mean() / torch.cat(real_values).mean().clamp_min(1e-12))


def train_restart(name, recipe, seed, restart, training_sets, val, args):
    run_seed = seed * 100 + restart; seed_everything(run_seed); model = model_for(name, args).to(args.device_obj)
    edge_params = []
    for layer in getattr(model, "layers", []):
        if isinstance(layer, SpanningTreeConv): edge_params.extend(layer.edge_mlp.parameters())
    edge_ids = {id(value) for value in edge_params}; other = [value for value in model.parameters() if id(value) not in edge_ids]
    groups = [{"params": other, "lr": args.learning_rate}]
    if edge_params: groups.append({"params": edge_params, "lr": args.edge_learning_rate})
    optimizer = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
    if args.device_obj.type == "cuda": torch.cuda.reset_peak_memory_stats(args.device_obj)
    best_loss, best_accuracy, best_epoch, state, stale = float("inf"), 0.0, 0, None, 0
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        if recipe == "fixed" or epoch > int(.6 * args.epochs): key = 20
        else:
            fraction = epoch / (.6 * args.epochs); key = 2 if fraction <= .25 else 5 if fraction <= .5 else 10 if fraction <= .75 else 20
        if recipe == "curriculum_warmup" and edge_params:
            factor = min(1.0, epoch / max(1, args.warmup_epochs)); optimizer.param_groups[-1]["lr"] = args.edge_learning_rate * factor
        loader = DataLoader(training_sets[key], batch_size=args.batch_size, shuffle=True,
                            generator=torch.Generator().manual_seed(run_seed * 1000 + epoch))
        model.train()
        for batch in loader:
            batch = batch.to(args.device_obj)
            optimizer.zero_grad(set_to_none=True); loss = F.cross_entropy(model(batch), batch.y.view(-1)); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); optimizer.step()
        val_loss, val_accuracy = evaluate(model, val, args.batch_size, args.device_obj)
        if val_loss < best_loss - 1e-8:
            best_loss, best_accuracy, best_epoch, state, stale = val_loss, val_accuracy, epoch, copy.deepcopy(model.state_dict()), 0
        else: stale += 1
        if stale >= args.patience: break
    model.load_state_dict(state)
    return model, {"restart": restart, "val_loss": best_loss, "val_accuracy": best_accuracy, "best_epoch": best_epoch,
                   "seconds": time.perf_counter() - started,
                   "peak_memory_mb": torch.cuda.max_memory_allocated(args.device_obj) / 1024**2
                   if args.device_obj.type == "cuda" else 0.0}


def one_seed(name, recipe, seed, training_sets, val, test, args, expose_test):
    checkpoint_dir = args.output.parent / "checkpoints"
    checkpoint_path = checkpoint_dir / f"{args.output.stem}_{args.phase}_{recipe}_{name}_seed{seed}.pt"
    attempts, best_model, best_info = [], None, None
    if checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location=args.device_obj, weights_only=False)
        attempts, best_info = checkpoint["attempts"], checkpoint["best_info"]
        best_model = model_for(name, args).to(args.device_obj)
        best_model.load_state_dict(checkpoint["best_state"])
        print(f"RESUMED {args.phase}/{name} seed={seed} after {len(attempts)} restarts", flush=True)
    for restart in range(len(attempts), args.restarts):
        model, info = train_restart(name, recipe, seed, restart, training_sets, val, args); attempts.append(info)
        if best_info is None or info["val_loss"] < best_info["val_loss"]:
            best_model, best_info = model, info
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        temporary_checkpoint = checkpoint_path.with_suffix(".pt.tmp")
        torch.save({"attempts": attempts, "best_info": best_info, "best_state": best_model.state_dict()}, temporary_checkpoint)
        temporary_checkpoint.replace(checkpoint_path)
    model, selected = best_model, best_info
    result = {"seed": seed, "selected_restart": selected["restart"], "validation": selected, "restarts": attempts,
              "parameters": sum(p.numel() for p in model.parameters()),
              "seconds": sum(item["seconds"] for item in attempts),
              "peak_memory_mb": max(item["peak_memory_mb"] for item in attempts)}
    if expose_test:
        test_loss, test_accuracy = evaluate(model, test, args.batch_size, args.device_obj); ratio = rho(model, test, args.batch_size, args.device_obj)
        result.update({"test_loss": test_loss, "test_accuracy": test_accuracy, "rho": ratio, "success": test_accuracy > .95})
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("select", "full"), required=True); parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--selection", type=Path, default=Path("results_v3/same_color_selection.json"))
    parser.add_argument("--data-root", type=Path, default=Path("data/same_color_v3")); parser.add_argument("--models", default=",".join(MODELS))
    parser.add_argument("--seeds", default="0,1,2,3,4,5,6,7,8,9"); parser.add_argument("--graphs", type=int, default=3000)
    parser.add_argument("--train-graphs", type=int, default=2000); parser.add_argument("--val-graphs", type=int, default=500)
    parser.add_argument("--epochs", type=int, default=120); parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--restarts", type=int, default=3); parser.add_argument("--warmup-epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=50); parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--layers", type=int, default=4); parser.add_argument("--dropout", type=float, default=.2)
    parser.add_argument("--learning-rate", type=float, default=.01); parser.add_argument("--edge-learning-rate", type=float, default=.05)
    parser.add_argument("--weight-decay", type=float, default=0.0); parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(); args.device_obj = resolve_device(args.device); total_test = args.graphs - args.train_graphs - args.val_graphs
    datasets = {k: cached_matched_same_color(args.data_root, 40, k, args.graphs, 11 + k) for k in (2, 5, 10, 20)}
    training_sets = {}; val = test = None
    for k, dataset in datasets.items():
        train, this_val, this_test = balanced_parts(dataset, args.train_graphs, args.val_graphs, total_test); training_sets[k] = train
        if k == 20: val, test = this_val, this_test
    if args.resume and args.output.exists(): payload = json.loads(args.output.read_text(encoding="utf-8"))
    else:
        config = {k: str(v) if isinstance(v, (Path, torch.device)) else v for k, v in vars(args).items() if k != "resume"}
        config["rho_definition"] = "mean first-layer decoy conductance / mean first-layer real conductance; null for ungated GCN/GAT"
        config["split_rule"] = "exact uncoloured adjacency twins remain together; train/validation/test topologies are disjoint"
        config["restart_checkpointing"] = "atomic checkpoint after every completed restart"
        payload = {"config": config, "runs": {}, "selected_recipe": None}; save_json(args.output, payload)
    if args.phase == "select":
        # Selection never evaluates the test split.
        models, seeds, recipes = ("st_a", "st_d"), (0, 1, 2), RECIPES
        for recipe in recipes:
            for name in models:
                key = f"{recipe}/{name}"; runs = payload["runs"].setdefault(key, []); done = {r["seed"] for r in runs}
                for seed in seeds:
                    if seed in done: continue
                    result = one_seed(name, recipe, seed, training_sets, val, test, args, False); runs.append(result); save_json(args.output, payload)
                    print(f"SELECT {key} seed={seed}: {result['validation']}", flush=True)
        ranking = []
        for recipe in recipes:
            runs = payload["runs"][f"{recipe}/st_a"] + payload["runs"][f"{recipe}/st_d"]
            ranking.append((-sum(r["validation"]["val_accuracy"] > .95 for r in runs), np.mean([r["validation"]["val_loss"] for r in runs]), recipe))
        payload["selected_recipe"] = min(ranking)[2]; save_json(args.output, payload)
        print("SELECTED", payload["selected_recipe"], flush=True)
    else:
        selection = json.loads(args.selection.read_text(encoding="utf-8")); recipe = selection["selected_recipe"]
        if recipe not in RECIPES: raise RuntimeError("No frozen recipe in selection file")
        payload["selected_recipe"] = recipe
        for name in args.models.split(","):
            if name not in MODELS: raise ValueError(f"Unknown model {name}")
            runs = payload["runs"].setdefault(name, []); done = {r["seed"] for r in runs}
            for seed in map(int, args.seeds.split(",")):
                if seed in done: continue
                result = one_seed(name, recipe, seed, training_sets, val, test, args, True); runs.append(result); save_json(args.output, payload)
                print(f"FULL {name} seed={seed}: acc={result['test_accuracy']:.3f} rho={result['rho']}", flush=True)


if __name__ == "__main__": main()
