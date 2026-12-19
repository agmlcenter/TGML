from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from scgnn.temporal import TrafficForecaster, TrafficWindowDataset, load_metr_la, load_pems_bay
from scgnn.utils import seed_everything


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Traffic spatiotemporal forecasting benchmark")
    parser.add_argument("--dataset", choices=("METR-LA", "PEMS-BAY"), default="METR-LA")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--models", default="gru,gcn,gat,local_gate,fixed_er,st_a,st_c,st_d")
    parser.add_argument("--seeds", default="42")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--history", type=int, default=12)
    parser.add_argument("--horizon", type=int, default=12)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False, suffix=".tmp") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        temporary = Path(handle.name)
    os.replace(temporary, path)


def aggregate_results(results: dict) -> dict:
    summary = {}
    for model_name, runs in results.items():
        valid_runs = [run for key, run in runs.items() if key.lstrip("-").isdigit()]
        if not valid_runs:
            continue
        model_summary = {"num_seeds": len(valid_runs), "test": {}}
        for horizon in ("3", "6", "12"):
            model_summary["test"][horizon] = {}
            for metric in ("mae", "rmse", "mape"):
                values = np.asarray([run["test"][horizon][metric] for run in valid_runs], dtype=float)
                std = float(values.std(ddof=1)) if values.size > 1 else 0.0
                model_summary["test"][horizon][metric] = {
                    "mean": float(values.mean()), "std": std,
                    "ci95": float(1.96 * std / np.sqrt(values.size)) if values.size > 1 else 0.0,
                }
        model_summary["seconds_mean"] = float(np.mean([run["seconds"] for run in valid_runs]))
        model_summary["peak_memory_mb_mean"] = float(np.mean([run["peak_memory_mb"] for run in valid_runs]))
        summary[model_name] = model_summary
    return summary


def masked_mae(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return (prediction - target).abs()[mask].mean()


@torch.no_grad()
def evaluate(model, loader, device, speed_mean: float, speed_std: float) -> dict:
    model.eval()
    absolute = {3: [], 6: [], 12: []}
    squared = {3: [], 6: [], 12: []}
    percentage = {3: [], 6: [], 12: []}
    for x, raw_target, mask in loader:
        x, raw_target, mask = x.to(device), raw_target.to(device), mask.to(device)
        prediction = model(x) * speed_std + speed_mean
        for horizon in absolute:
            used = min(horizon, prediction.size(1))
            current_mask = mask[:, :used]
            error = (prediction[:, :used] - raw_target[:, :used])[current_mask]
            truth = raw_target[:, :used][current_mask]
            absolute[horizon].append(error.abs().cpu())
            squared[horizon].append(error.square().cpu())
            percentage[horizon].append((error.abs() / truth.abs().clamp_min(1e-3)).cpu())
    metrics = {}
    for horizon in absolute:
        ae, se, pe = torch.cat(absolute[horizon]), torch.cat(squared[horizon]), torch.cat(percentage[horizon])
        metrics[str(horizon)] = {"mae": float(ae.mean()), "rmse": float(se.mean().sqrt()), "mape": float(100 * pe.mean())}
    return metrics


def structural_diagnostics(model) -> dict | None:
    output = {}
    for name, module in model.named_modules():
        if hasattr(module, "last_marginal") and module.last_marginal is not None:
            marginal, conductance = module.last_marginal.double().cpu(), module.last_conductance.double().cpu()
            output[name] = {
                "conductance_mean": float(conductance.mean()), "conductance_std": float(conductance.std()),
                "conductance_cv": float(conductance.std() / conductance.mean().abs().clamp_min(1e-12)),
                "marginal_mean": float(marginal.mean()), "marginal_std": float(marginal.std()),
                "marginal_min": float(marginal.min()), "marginal_max": float(marginal.max()),
            }
    return output or None


def main() -> None:
    args, device = parse_args(), None
    device = torch.device(args.device)
    if args.data_root is None:
        args.data_root = str(Path("data") / args.dataset)
    if args.output_root is None:
        args.output_root = str(Path("results_v2") / args.dataset.lower().replace("-", "_"))
    data = load_metr_la(args.data_root) if args.dataset == "METR-LA" else load_pems_bay(args.data_root)
    datasets = {split: TrafficWindowDataset(data.values, *bounds, history=args.history, horizon=args.horizon, raw_speed=data.raw_speed) for split, bounds in data.split_bounds.items()}
    output_root = Path(args.output_root)
    stem = args.dataset.lower().replace("-", "_")
    output_path, checkpoint_path = output_root / f"{stem}_forecasting.json", output_root / "current_checkpoint.pt"
    model_root = output_root / "checkpoints"
    model_root.mkdir(parents=True, exist_ok=True)
    output_root.mkdir(parents=True, exist_ok=True)
    models, seeds = [x.strip() for x in args.models.split(",") if x.strip()], [int(x) for x in args.seeds.split(",")]
    payload = {
        "config": vars(args), "dataset_name": args.dataset,
        "dataset": {"timesteps": int(data.values.size(0)), "nodes": int(data.values.size(1)), "features": int(data.values.size(2)), "undirected_edges": int(data.edge_index.size(1)), "windows": {k: len(v) for k, v in datasets.items()}, "speed_mean": float(data.mean[0]), "speed_std": float(data.std[0])},
        "results": {},
    }
    if args.resume and output_path.exists():
        payload["results"] = json.loads(output_path.read_text(encoding="utf-8")).get("results", {})
    print(json.dumps(payload["dataset"], indent=2), flush=True)

    for model_name in models:
        payload["results"].setdefault(model_name, {})
        for seed in seeds:
            seed_key = str(seed)
            if seed_key in payload["results"][model_name]:
                print(f"Resume: {model_name} seed={seed} already complete", flush=True)
                continue
            seed_everything(seed)
            generator = torch.Generator().manual_seed(seed)
            loaders = {
                "train": DataLoader(datasets["train"], args.batch_size, shuffle=True, generator=generator, pin_memory=device.type == "cuda"),
                "val": DataLoader(datasets["val"], args.batch_size, shuffle=False, pin_memory=device.type == "cuda"),
                "test": DataLoader(datasets["test"], args.batch_size, shuffle=False, pin_memory=device.type == "cuda"),
            }
            model = TrafficForecaster(data.values.size(1), data.values.size(2), args.horizon, data.edge_index, data.edge_weight, model=model_name, hidden=args.hidden, layers=args.layers, heads=args.heads, dropout=args.dropout).to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
            start_epoch, best_epoch, best_val, stale, best_state = 1, 0, float("inf"), 0, None
            if args.resume and checkpoint_path.exists():
                checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
                if checkpoint.get("model_name") == model_name and checkpoint.get("seed") == seed:
                    model.load_state_dict(checkpoint["model"]); optimizer.load_state_dict(checkpoint["optimizer"])
                    start_epoch = checkpoint["epoch"] + 1
                    best_epoch, best_val, stale, best_state = checkpoint["best_epoch"], checkpoint["best_val"], checkpoint["stale"], checkpoint["best_state"]
                    print(f"Resume: {model_name} seed={seed} from epoch {start_epoch}", flush=True)
            if device.type == "cuda": torch.cuda.reset_peak_memory_stats(device)
            started, speed_mean, speed_std = time.perf_counter(), float(data.mean[0]), float(data.std[0])
            for epoch in range(start_epoch, args.epochs + 1):
                model.train(); losses = []
                for x, raw_target, mask in loaders["train"]:
                    x, raw_target, mask = x.to(device, non_blocking=True), raw_target.to(device, non_blocking=True), mask.to(device, non_blocking=True)
                    normalized_target = (raw_target - speed_mean) / speed_std
                    optimizer.zero_grad(set_to_none=True)
                    loss = masked_mae(model(x), normalized_target, mask)
                    loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); optimizer.step()
                    losses.append(float(loss.detach()))
                val = evaluate(model, loaders["val"], device, speed_mean, speed_std)[str(args.horizon)]["mae"]
                if val < best_val - 1e-5:
                    best_val, best_epoch, stale = val, epoch, 0
                    best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
                else: stale += 1
                torch.save({"model_name": model_name, "seed": seed, "epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(), "best_epoch": best_epoch, "best_val": best_val, "stale": stale, "best_state": best_state}, checkpoint_path)
                print(f"{model_name} seed={seed} epoch={epoch} train_mae_z={np.mean(losses):.4f} val_mae={val:.4f} best={best_val:.4f}", flush=True)
                if stale >= args.patience: break
            if best_state is None: raise RuntimeError("training did not produce a checkpoint")
            model.load_state_dict(best_state)
            test_metrics, elapsed = evaluate(model, loaders["test"], device, speed_mean, speed_std), time.perf_counter() - started
            payload["results"][model_name][seed_key] = {
                "best_epoch": best_epoch, "val_mae": best_val, "test": test_metrics, "seconds": elapsed,
                "peak_memory_mb": torch.cuda.max_memory_allocated(device) / 1024**2 if device.type == "cuda" else 0.0,
                "parameters": sum(p.numel() for p in model.parameters() if p.requires_grad), "structural_diagnostics": structural_diagnostics(model),
            }
            model_artifact = model_root / f"{model_name}_seed{seed}.pt"
            torch.save({"dataset": args.dataset, "model_name": model_name, "seed": seed, "config": vars(args), "model": best_state, "test": test_metrics}, model_artifact)
            payload["summary"] = aggregate_results(payload["results"])
            atomic_json(output_path, payload); checkpoint_path.unlink(missing_ok=True)
            print(f"Completed {model_name} seed={seed}: {test_metrics}", flush=True)
    payload["summary"] = aggregate_results(payload["results"])
    atomic_json(output_path, payload)
    print(f"Saved results to {output_path}", flush=True)


if __name__ == "__main__":
    main()
