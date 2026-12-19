from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from torch_geometric.loader import DataLoader
from torch_geometric.transforms import AddRandomWalkPE

from scgnn.centrality import canonical_undirected_edges
from scgnn.critical_synthetic import GPSCriticalClassifier, make_critical_dataset, product_conductance
from scgnn.layers import SpanningTreeConv
from scgnn.models import GraphClassifier
from scgnn.utils import confidence_interval_95, resolve_device, save_json, seed_everything


def build_model(name: str, args) -> torch.nn.Module:
    if name == "graphgps":
        return GPSCriticalClassifier(hidden=args.hidden, layers=args.layers)
    if name == "deep_gat":
        return GraphClassifier(2, 2, model="gat", hidden_channels=args.hidden, num_layers=args.deep_layers,
                               dropout=args.dropout, readout="mean_max")
    if name == "deep_local":
        return GraphClassifier(2, 2, model="local_gate", hidden_channels=args.hidden, num_layers=args.deep_layers,
                               dropout=args.dropout, readout="mean_max")
    return GraphClassifier(2, 2, model=name, hidden_channels=args.hidden, num_layers=args.layers,
                           dropout=args.dropout, readout="mean_max")


@torch.no_grad()
def evaluate(model, dataset, batch_size: int, device: torch.device) -> dict[str, float]:
    model.eval(); correct = count = 0; truth, learned = [], []
    for batch in DataLoader(dataset, batch_size=batch_size, shuffle=False):
        batch = batch.to(device); prediction = model(batch).argmax(-1)
        correct += int((prediction == batch.y.view(-1)).sum()); count += batch.num_graphs
        layer = next((item for item in getattr(model, "layers", []) if isinstance(item, SpanningTreeConv)), None)
        if layer is not None and layer.last_conductance is not None:
            edges, _ = canonical_undirected_edges(batch.edge_index, batch.x.size(0))
            z = batch.x[:, 0]
            truth.extend(product_conductance(z[edges[0]], z[edges[1]]).cpu().tolist())
            learned.extend(layer.last_conductance.cpu().tolist())
    result = {"accuracy": correct / count}
    if truth and len(truth) == len(learned):
        result["conductance_spearman"] = float(spearmanr(truth, learned).statistic)
    return result


def train_candidate(name: str, seed: int, learning_rate: float, train, val, args, device):
    seed_everything(seed); model = build_model(name, args).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=args.weight_decay)
    loader = DataLoader(train, batch_size=args.batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    best_accuracy, best_epoch, best_state, stale = -1.0, 0, None, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        for batch in loader:
            batch = batch.to(device); optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(batch), batch.y.view(-1)); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); optimizer.step()
        accuracy = evaluate(model, val, args.batch_size, device)["accuracy"]
        if accuracy > best_accuracy:
            best_accuracy, best_epoch, best_state, stale = accuracy, epoch, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
        if epoch == 1 or epoch % 10 == 0:
            print(f"{name} seed={seed} lr={learning_rate:g} epoch={epoch} val={accuracy:.3f}", flush=True)
        if stale >= args.patience: break
    model.load_state_dict(best_state)
    return model, best_accuracy, best_epoch


def summarize(results: dict) -> dict:
    output = {}
    for name, runs in results.items():
        if not runs: continue
        output[name] = {}
        for split in ("id", "topology_ood", "feature_ood"):
            values = [run[split]["accuracy"] for run in runs]
            mean, ci = confidence_interval_95(values)
            output[name][split] = {"accuracy_mean": mean, "accuracy_ci95": ci}
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Nonlinear critical-link task with equal tuning budgets")
    parser.add_argument("--output", type=Path, default=Path("results_v2/critical_link/results.json"))
    parser.add_argument("--models", default="gcn,gat,deep_gat,local_gate,deep_local,graphgps,st_a,st_d")
    parser.add_argument("--seeds", default="42,43,44,45,46")
    parser.add_argument("--learning-rates", default="0.001,0.003")
    parser.add_argument("--train-graphs", type=int, default=1500); parser.add_argument("--val-graphs", type=int, default=300)
    parser.add_argument("--test-graphs", type=int, default=500); parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=12); parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--hidden", type=int, default=64); parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--deep-layers", type=int, default=12); parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=1e-5); parser.add_argument("--device", default="auto")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(); device = resolve_device(args.device)
    transform = AddRandomWalkPE(walk_length=8, attr_name="pe")
    def dataset(count, seed, **kwargs): return [transform(graph) for graph in make_critical_dataset(count, seed, **kwargs)]
    print("Generating nonlinear critical-link datasets...", flush=True)
    train, val = dataset(args.train_graphs, 300), dataset(args.val_graphs, 301)
    tests = {
        "id": dataset(args.test_graphs, 302),
        "topology_ood": dataset(args.test_graphs, 303, min_paths=2, max_paths=7, min_length=11, max_length=16),
        "feature_ood": dataset(args.test_graphs, 304, feature_scale=1.6),
    }
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items() if key != "resume"}
    config["resolved_device"] = str(device)
    if args.resume and args.output.exists(): payload = json.loads(args.output.read_text(encoding="utf-8"))
    else: payload = {"config": config, "results": {}, "summary": {}}; save_json(args.output, payload)
    rates = [float(value) for value in args.learning_rates.split(",")]
    for name in args.models.split(","):
        runs = payload["results"].setdefault(name, []); done = {int(run["seed"]) for run in runs}
        for seed in [int(value) for value in args.seeds.split(",")]:
            if seed in done: continue
            start = time.perf_counter(); candidates = []
            for rate in rates:
                model, val_accuracy, best_epoch = train_candidate(name, seed, rate, train, val, args, device)
                candidates.append((val_accuracy, rate, best_epoch, model))
            val_accuracy, rate, best_epoch, model = max(candidates, key=lambda item: (item[0], -item[1]))
            run = {"seed": seed, "selected_learning_rate": rate, "best_epoch": best_epoch,
                   "val_accuracy": val_accuracy, "seconds": time.perf_counter() - start}
            run.update({split: evaluate(model, data, args.batch_size, device) for split, data in tests.items()})
            runs.append(run); payload["summary"] = summarize(payload["results"]); save_json(args.output, payload)
            print(f"COMPLETED {name} seed={seed}: {run['id']}", flush=True)
    payload["summary"] = summarize(payload["results"]); save_json(args.output, payload)
    print(json.dumps(payload["summary"], indent=2), flush=True)


if __name__ == "__main__": main()
