"""V10 runner: resistance pair features on published benchmarks (results_v10/PREREGISTRATION.md).

One task per process, seed-major, resumable (skips model/seed keys already in --output), failures isolated.
  python scripts/run_v10.py --task cycle4 --output results_v10/cycle4.json
Test score = metric on the test split at the best-validation epoch.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch_geometric.loader import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from scgnn.count_data import COUNT_TASKS, TASKS, load_counting, load_zinc  # noqa: E402
from scgnn.pair_resistance import MODES, PairGNN  # noqa: E402
from scgnn.utils import resolve_device, save_json, seed_everything  # noqa: E402

CONFIG = {   # preregistered training configurations
    "count": dict(hidden=64, layers=5, batch_size=256, lr=1e-3, factor=0.9, sched_patience=10, epochs=1000, stop=150),
    "zinc": dict(hidden=128, layers=6, batch_size=128, lr=1e-3, factor=0.5, sched_patience=20, epochs=500, stop=100),
}
MIN_LR = 1e-5


def build_model(mode: str, task: str, cfg: dict, hops: int) -> PairGNN:
    if task == "zinc":
        return PairGNN(mode, hidden=cfg["hidden"], layers=cfg["layers"], level="graph", atom_types=28, bond_types=3, hops=hops)
    return PairGNN(mode, hidden=cfg["hidden"], layers=cfg["layers"], level="node", bond_types=1, hops=hops)


def optimiser(model, lr: float, cond_mult: float):
    cond = [p for n, p in model.named_parameters() if ".conductance." in n]
    rest = [p for n, p in model.named_parameters() if ".conductance." not in n]
    return torch.optim.Adam([{"params": rest, "lr": lr}] + ([{"params": cond, "lr": lr * cond_mult}] if cond else []))


@torch.no_grad()
def evaluate(model, loader, device, mean: float, std: float) -> float:
    """Counting: normalised MAE (MAE / std).  ZINC: MAE (mean 0, std 1)."""
    model.eval(); err, num = 0.0, 0
    for batch in loader:
        batch = batch.to(device)
        pred = model(batch)
        err += float((pred - (batch.y - mean) / std).abs().sum()); num += batch.y.numel()
    return err / max(num, 1)


def train_one(mode, seed, task, parts, mean, std, cfg, args, device):
    seed_everything(seed)
    model = build_model(mode, task, cfg, args.hops).to(device)
    opt = optimiser(model, cfg["lr"], args.cond_lr_mult)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=cfg["factor"], patience=cfg["sched_patience"], min_lr=MIN_LR)
    train = DataLoader(parts[0], batch_size=cfg["batch_size"], shuffle=True, generator=torch.Generator().manual_seed(seed))
    val, test = DataLoader(parts[1], batch_size=1024), DataLoader(parts[2], batch_size=1024)
    best_val, best_test, best_epoch, seconds, history = math.inf, math.nan, 0, [], []
    epochs = args.epochs or cfg["epochs"]
    for epoch in range(1, epochs + 1):
        if device.type == "cuda": torch.cuda.synchronize()
        started = time.perf_counter(); model.train(); total, count = 0.0, 0
        for batch in train:
            batch = batch.to(device); opt.zero_grad(set_to_none=True)
            loss = torch.nn.functional.l1_loss(model(batch), (batch.y - mean) / std)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite training loss at epoch {epoch}")
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0); opt.step()
            total += float(loss) * batch.y.numel(); count += batch.y.numel()
        if device.type == "cuda": torch.cuda.synchronize()
        seconds.append(time.perf_counter() - started)
        v = evaluate(model, val, device, mean, std)
        if not math.isfinite(v):
            raise FloatingPointError(f"non-finite validation error at epoch {epoch}")
        sched.step(v)
        if v < best_val:
            best_val, best_epoch = v, epoch
            best_test = evaluate(model, test, device, mean, std)    # test at the best-validation epoch
        if epoch % 10 == 0 or epoch == 1:
            history.append({"epoch": epoch, "train": total / max(count, 1), "val": v, "lr": opt.param_groups[0]["lr"]})
        if epoch - best_epoch >= cfg["stop"]:
            break
        if opt.param_groups[0]["lr"] <= MIN_LR + 1e-12 and epoch - best_epoch >= cfg["sched_patience"] * 2:
            break
    return {"model": mode, "seed": seed, "val_score": best_val, "test_score": best_test, "best_epoch": best_epoch,
            "epochs_run": len(seconds), "seconds_per_epoch": float(np.mean(seconds[1:] or seconds)),
            "parameters": sum(p.numel() for p in model.parameters()), "history": history}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=TASKS); ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--models", default="mpnn,spd,rd"); ap.add_argument("--seeds", default=",".join(str(s) for s in range(42, 52)))
    ap.add_argument("--hops", type=int, default=2); ap.add_argument("--cond-lr-mult", type=float, default=10.0)
    ap.add_argument("--epochs", type=int, default=0, help="override max epochs (smoke tests only)")
    ap.add_argument("--max-train", type=int, default=0, help="subset (smoke tests only)")
    ap.add_argument("--count-root", type=Path, default=ROOT / "data" / "count_v10")
    ap.add_argument("--zinc-root", type=Path, default=ROOT / "data" / "real_v8")
    ap.add_argument("--time-budget-hours", type=float, default=0.0); ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    models = args.models.split(","); seeds = [int(s) for s in args.seeds.split(",")]
    if set(models) - set(MODES): raise ValueError(f"unknown models {sorted(set(models) - set(MODES))}")
    device = resolve_device(args.device)
    cfg = CONFIG["zinc" if args.task == "zinc" else "count"]
    t0 = time.time()
    if args.task == "zinc":
        parts, mean, std = load_zinc(args.zinc_root, args.hops, args.max_train), 0.0, 1.0
    else:
        parts, mean, std = load_counting(args.task, args.count_root, args.hops, args.max_train)
    print(f"{args.task}: loaded {[len(p) for p in parts]} graphs in {time.time() - t0:.0f}s (target mean {mean:.3f}, std {std:.3f})", flush=True)
    payload = json.loads(args.output.read_text(encoding="utf-8")) if args.output.exists() else {"runs": {}}
    payload["config"] = {"task": args.task, "hops": args.hops, "cond_lr_mult": args.cond_lr_mult, "target_mean": mean,
                         "target_std": std, "train_config": cfg, "max_train": args.max_train, "epochs_override": args.epochs}
    save_json(args.output, payload)
    started = time.time()
    for seed in seeds:
        if args.time_budget_hours and (time.time() - started) / 3600 > args.time_budget_hours:
            print(f"time budget reached before seed {seed}; stopping between seeds", flush=True); break
        for mode in models:
            key = f"{mode}/seed{seed}"
            if key in payload["runs"]: continue
            try:
                result = train_one(mode, seed, args.task, parts, mean, std, cfg, args, device)
            except Exception as error:  # noqa: BLE001 - keep an unattended run going
                if isinstance(error, torch.cuda.OutOfMemoryError):
                    torch.cuda.empty_cache()
                elif isinstance(error, (KeyboardInterrupt, MemoryError)) or "CUDA" in str(error):
                    raise
                payload.setdefault("failures", {})[key] = f"{type(error).__name__}: {error}"[:500]
                save_json(args.output, payload); print(f"{args.task} {key}: FAILED {payload['failures'][key]}", flush=True); continue
            payload["runs"][key] = result; save_json(args.output, payload)
            print(f"{args.task} {key}: test={result['test_score']:.5f} val={result['val_score']:.5f} "
                  f"epochs={result['epochs_run']} s/ep={result['seconds_per_epoch']:.2f}", flush=True)


if __name__ == "__main__":
    main()
