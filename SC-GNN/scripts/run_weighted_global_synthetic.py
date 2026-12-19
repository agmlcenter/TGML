from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score, r2_score
from torch_geometric.loader import DataLoader

from scgnn.centrality import canonical_undirected_edges
from scgnn.mechanism_synthetic import (
    QueryGNNRegressor, QueryMarginalRegressor, make_theta_dataset, true_conductance, verify_analytic_targets,
)
from scgnn.utils import confidence_interval_95, resolve_device, save_json, seed_everything


@torch.no_grad()
def evaluate(model, dataset, batch_size, device, threshold) -> dict[str, float]:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    truth, prediction, learned_weights, actual_weights = [], [], [], []
    model.eval()
    for batch in loader:
        batch = batch.to(device)
        output = model(batch)
        truth.extend(batch.y.view(-1).cpu().tolist())
        prediction.extend(output.cpu().tolist())
        if model.mode != "fixed_spanning" and model.last_conductance is not None:
            edges, _ = canonical_undirected_edges(batch.edge_index, batch.x.size(0))
            z = batch.x[:, 0]
            actual = true_conductance(z[edges[0]], z[edges[1]])
            learned_weights.extend(model.last_conductance.detach().cpu().tolist())
            actual_weights.extend(actual.cpu().tolist())
    truth_array, prediction_array = np.asarray(truth), np.asarray(prediction)
    error = prediction_array - truth_array
    result = {
        "mae": float(np.abs(error).mean()),
        "rmse": float(np.sqrt(np.square(error).mean())),
        "r2": float(r2_score(truth_array, prediction_array)),
        "accuracy": float(accuracy_score(truth_array >= threshold, prediction_array >= threshold)),
    }
    if learned_weights:
        result["conductance_spearman"] = float(spearmanr(actual_weights, learned_weights).statistic)
    return result


def reference_metrics(dataset, prediction_value, threshold) -> dict[str, float]:
    truth = np.asarray([float(graph.y) for graph in dataset])
    prediction = np.full_like(truth, prediction_value)
    error = prediction - truth
    return {
        "mae": float(np.abs(error).mean()), "rmse": float(np.sqrt(np.square(error).mean())),
        "r2": float(r2_score(truth, prediction)),
        "accuracy": float(accuracy_score(truth >= threshold, prediction >= threshold)),
    }


def fit(model, train, val, args, seed, device) -> tuple[object, int, float]:
    seed_everything(seed)
    model = model.to(device)
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, generator=generator)
    val_loader = DataLoader(val, batch_size=args.batch_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    best_loss, best_epoch, stale, best_state = float("inf"), 0, 0, None
    start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = F.mse_loss(model(batch), batch.y.view(-1))
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); optimizer.step()
        model.eval(); total, count = 0.0, 0
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device)
                total += float(F.mse_loss(model(batch), batch.y.view(-1), reduction="sum")); count += batch.num_graphs
        val_loss = total / count
        if val_loss < best_loss - 1e-8:
            best_loss, best_epoch, stale, best_state = val_loss, epoch, 0, copy.deepcopy(model.state_dict())
        else:
            stale += 1
        if epoch == 1 or epoch % 10 == 0:
            print(f"{model.mode} seed={seed} epoch={epoch} val_rmse={math.sqrt(val_loss):.5f}", flush=True)
        if stale >= args.patience: break
    model.load_state_dict(best_state)
    return model, best_epoch, time.perf_counter() - start


def summarize(results: dict) -> dict:
    summary = {}
    for model, runs in results.items():
        if not isinstance(runs, list) or not runs: continue
        summary[model] = {}
        for split in ("id", "topology_ood", "feature_ood"):
            summary[model][split] = {}
            for metric in ("mae", "rmse", "r2", "accuracy", "conductance_spearman"):
                values = [run[split][metric] for run in runs if metric in run[split]]
                if values:
                    mean, ci = confidence_interval_95(values)
                    summary[model][split][metric] = {"mean": mean, "ci95": ci}
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("results_v2/weighted_global_synthetic/results.json"))
    parser.add_argument("--models", default="gcn,gat,local_weight,fixed_spanning,learned_spanning")
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--train-graphs", type=int, default=3000)
    parser.add_argument("--val-graphs", type=int, default=500)
    parser.add_argument("--test-graphs", type=int, default=1000)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=2e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    device = resolve_device(args.device)
    train = make_theta_dataset(args.train_graphs, 100)
    val = make_theta_dataset(args.val_graphs, 101)
    tests = {
        "id": make_theta_dataset(args.test_graphs, 102),
        "topology_ood": make_theta_dataset(args.test_graphs, 103, min_paths=2, max_paths=7, min_length=9, max_length=14),
        "feature_ood": make_theta_dataset(args.test_graphs, 104, feature_scale=1.6),
    }
    analytic_error = verify_analytic_targets(train[:32] + val[:16] + tests["topology_ood"][:16])
    threshold = float(np.median([float(graph.y) for graph in train]))
    train_mean = float(np.mean([float(graph.y) for graph in train]))
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items() if key != "resume"} | {
        "resolved_device": str(device), "classification_threshold": threshold,
        "analytic_verification_max_error": analytic_error,
    }
    if args.resume and args.output.exists(): payload = json.loads(args.output.read_text(encoding="utf-8"))
    else:
        payload = {"config": config, "results": {}, "summary": {}}
        payload["references"] = {
            "constant_mean": {name: reference_metrics(dataset, train_mean, threshold) for name, dataset in tests.items()},
            "oracle": {name: {"mae": 0.0, "rmse": 0.0, "r2": 1.0, "accuracy": 1.0} for name in tests},
        }
        save_json(args.output, payload)
    for mode in args.models.split(","):
        runs = payload["results"].setdefault(mode, [])
        done = {int(run["seed"]) for run in runs}
        for seed in [int(value) for value in args.seeds.split(",")]:
            if seed in done: continue
            candidate = QueryGNNRegressor(mode) if mode in {"gcn", "gat"} else QueryMarginalRegressor(mode)
            model, best_epoch, seconds = fit(candidate, train, val, args, seed, device)
            result = {"seed": seed, "best_epoch": best_epoch, "seconds": seconds}
            for name, dataset in tests.items(): result[name] = evaluate(model, dataset, args.batch_size, device, threshold)
            runs.append(result); payload["summary"] = summarize(payload["results"]); save_json(args.output, payload)
            print(f"COMPLETED {mode} seed={seed}: {result['id']}", flush=True)
    payload["summary"] = summarize(payload["results"]); save_json(args.output, payload)
    print(f"Saved {args.output}", flush=True)


if __name__ == "__main__": main()
