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
from scgnn.utils import confidence_interval_95, resolve_device, save_json, seed_everything


def _accuracy(model, dataset, batch_size: int, device: torch.device) -> float:
    model.eval(); correct = total = 0
    with torch.no_grad():
        for batch in DataLoader(dataset, batch_size=batch_size, shuffle=False):
            batch = batch.to(device)
            correct += int((model(batch).argmax(-1) == batch.y.view(-1)).sum())
            total += batch.num_graphs
    return correct / total


def _first_weight_layer(model) -> SpanningTreeConv | None:
    for layer in getattr(model, "layers", []):
        if isinstance(layer, SpanningTreeConv) and layer.mode in {"spanning", "spanning_stopgrad", "local"}:
            return layer
    return None


@torch.no_grad()
def _weight_ratio(model, dataset, batch_size: int, device: torch.device) -> dict[str, float]:
    if isinstance(model, OracleGateClassifier):
        return {"w_real": 1.0, "w_decoy": EPS_TRUE, "rho": EPS_TRUE}
    layer = _first_weight_layer(model)
    if layer is None:
        return {}
    real_values, decoy_values = [], []
    model.eval()
    for batch in DataLoader(dataset, batch_size=batch_size, shuffle=False):
        batch = batch.to(device); model(batch)
        unique, inverse = canonical_undirected_edges(batch.edge_index, batch.x.size(0))
        directed_real = batch.edge_real[batch.edge_index[0] != batch.edge_index[1]].to(torch.float32)
        unique_real = torch.zeros(unique.size(1), device=device)
        unique_real.scatter_reduce_(0, inverse, directed_real, reduce="amax", include_self=True)
        weight = layer.last_conductance
        if weight is None or weight.numel() != unique.size(1):
            continue
        real_values.append(weight[unique_real > 0.5].cpu())
        decoy_values.append(weight[unique_real <= 0.5].cpu())
    if not real_values or not decoy_values:
        return {}
    w_real = float(torch.cat(real_values).mean()); w_decoy = float(torch.cat(decoy_values).mean())
    return {"w_real": w_real, "w_decoy": w_decoy, "rho": w_decoy / max(w_real, 1e-12)}


def _build_model(name: str, in_channels: int, args) -> torch.nn.Module:
    if name == "oracle_local":
        return OracleGateClassifier(in_channels, spanning=False, hidden=args.hidden, layers=args.layers, dropout=args.dropout)
    if name == "oracle_st":
        return OracleGateClassifier(in_channels, spanning=True, hidden=args.hidden, layers=args.layers, dropout=args.dropout)
    aliases = {"local": "local_gate", "st": "st_a"}
    return GraphClassifier(
        in_channels, 2, model=aliases.get(name, name), hidden_channels=args.hidden,
        num_layers=args.layers, dropout=args.dropout, readout="mean_max",
    )


def _fit(name: str, seed: int, train, val, test, args, device: torch.device) -> dict:
    seed_everything(seed)
    model = _build_model(name, train[0].num_node_features, args).to(device)
    edge_parameters = []
    for layer in getattr(model, "layers", []):
        if isinstance(layer, SpanningTreeConv) and hasattr(layer, "edge_mlp"):
            edge_parameters.extend(layer.edge_mlp.parameters())
    edge_ids = {id(parameter) for parameter in edge_parameters}
    other_parameters = [parameter for parameter in model.parameters() if id(parameter) not in edge_ids]
    groups = [{"params": other_parameters, "lr": args.learning_rate}]
    if edge_parameters:
        groups.append({"params": edge_parameters, "lr": args.edge_learning_rate})
    optimizer = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, generator=generator)
    best_accuracy, best_epoch, best_state, history = -1.0, 0, None, []
    start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train(); loss_sum = seen = 0
        for batch in loader:
            batch = batch.to(device); optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(batch), batch.y.view(-1))
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); optimizer.step()
            loss_sum += float(loss.detach()) * batch.num_graphs; seen += batch.num_graphs
        val_accuracy = _accuracy(model, val, args.batch_size, device)
        record = {"epoch": epoch, "loss": loss_sum / seen, "val_accuracy": val_accuracy}
        if epoch == 1 or epoch % args.log_every == 0 or epoch == args.epochs:
            record.update(_weight_ratio(model, val, args.batch_size, device))
            rho_text = f" rho={record['rho']:.4g}" if "rho" in record else ""
            print(f"{name} seed={seed} epoch={epoch} loss={record['loss']:.4f} val={val_accuracy:.3f}{rho_text}", flush=True)
        history.append(record)
        if val_accuracy > best_accuracy:
            best_accuracy, best_epoch, best_state = val_accuracy, epoch, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return {
        "model": name, "seed": seed, "best_epoch": best_epoch, "val_accuracy": best_accuracy,
        "train_accuracy": _accuracy(model, train[: min(300, len(train))], args.batch_size, device),
        "test_accuracy": _accuracy(model, test, args.batch_size, device),
        "weight_diagnostics": _weight_ratio(model, test, args.batch_size, device),
        "seconds": time.perf_counter() - start, "history": history,
    }


def _summary(results: dict[str, list[dict]]) -> dict:
    output = {}
    for name, runs in results.items():
        if not runs: continue
        values = [run["test_accuracy"] for run in runs]
        mean, ci = confidence_interval_95(values)
        summary = {"test_accuracy_mean": mean, "test_accuracy_ci95": ci, "runs": len(values),
                   "success_rate_over_95": float(np.mean(np.asarray(values) > 0.95))}
        ratios = [run["weight_diagnostics"].get("rho") for run in runs if run["weight_diagnostics"].get("rho") is not None]
        if ratios: summary["rho_mean"] = float(np.mean(ratios))
        output[name] = summary
    return output


def _balanced_splits(dataset, train_count: int, val_count: int):
    """Return individually stratified splits; all requested sizes must be even."""
    if train_count % 2 or val_count % 2 or (len(dataset) - train_count - val_count) % 2:
        raise ValueError("train, validation, and test split sizes must all be even")
    by_label = {label: [graph for graph in dataset if int(graph.y) == label] for label in (0, 1)}
    train, val, test = [], [], []
    for label in (0, 1):
        items = by_label[label]
        train_end = train_count // 2; val_end = train_end + val_count // 2
        train.extend(items[:train_end]); val.extend(items[train_end:val_end]); test.extend(items[val_end:])
    # The cached source was shuffled deterministically, so each class list and
    # the resulting batches retain deterministic randomized graph order.
    return train, val, test


def main() -> None:
    parser = argparse.ArgumentParser(description="Supervisor same-color global-connectivity experiment using native SC-GNN layers")
    parser.add_argument("--output", type=Path, default=Path("results_v2/same_color/step1.json"))
    parser.add_argument("--data-root", type=Path, default=Path("data/same_color"))
    parser.add_argument("--models", default="oracle_local,oracle_st,st_a,st_d")
    parser.add_argument("--seeds", default="0,1,2,3,4,5")
    parser.add_argument("--n", type=int, default=40); parser.add_argument("--k", type=int, default=20)
    parser.add_argument("--graphs", type=int, default=2000)
    parser.add_argument("--train-graphs", type=int, default=1200); parser.add_argument("--val-graphs", type=int, default=300)
    parser.add_argument("--epochs", type=int, default=100); parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--hidden", type=int, default=16); parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.2); parser.add_argument("--learning-rate", type=float, default=1e-2)
    parser.add_argument("--edge-learning-rate", type=float, default=5e-2); parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--log-every", type=int, default=10); parser.add_argument("--device", default="auto")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.train_graphs + args.val_graphs >= args.graphs:
        raise ValueError("train + validation graphs must leave a non-empty test split")
    device = resolve_device(args.device)
    print(f"Generating/loading structurally matched data on CPU: n={args.n} k={args.k} N={args.graphs}", flush=True)
    dataset = cached_matched_same_color(args.data_root, args.n, args.k, args.graphs, seed=11)
    train, val, test = _balanced_splits(dataset, args.train_graphs, args.val_graphs)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items() if key != "resume"}
    config.update({"resolved_device": str(device), "split_sizes": [len(train), len(val), len(test)],
                   "test_balance": float(np.mean([int(graph.y) for graph in test]))})
    if args.resume and args.output.exists():
        payload = json.loads(args.output.read_text(encoding="utf-8"))
    else:
        payload = {"config": config, "results": {}, "summary": {}}; save_json(args.output, payload)
    seeds = [int(value) for value in args.seeds.split(",")]
    for name in args.models.split(","):
        runs = payload["results"].setdefault(name, []); completed = {int(run["seed"]) for run in runs}
        for seed in seeds:
            if seed in completed: continue
            run = _fit(name, seed, train, val, test, args, device); runs.append(run)
            payload["summary"] = _summary(payload["results"]); save_json(args.output, payload)
            print(f"COMPLETED {name} seed={seed} test={run['test_accuracy']:.3f} diagnostics={run['weight_diagnostics']}", flush=True)
    payload["summary"] = _summary(payload["results"]); save_json(args.output, payload)
    print(json.dumps(payload["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
