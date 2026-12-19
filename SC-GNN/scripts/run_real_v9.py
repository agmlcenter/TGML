"""V9 runner: learned resistance attention bias (results_v9/PREREGISTRATION.md).

--mode prescreen : Stage A kill test, validation only (the test split is NEVER evaluated).
--mode full      : Stage B, test metric at the best-validation epoch.
Reuses the V8 data pipeline (loaders, one-hot encoding, metrics).  Seed-major, resumable, failures isolated.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import shutil
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
from torch_geometric.loader import DataLoader
from torch_geometric.transforms import AddRandomWalkPE

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_real_v8 as v8  # noqa: E402

from scgnn.gps_baseline import GPSNet  # noqa: E402
from scgnn.models import GraphClassifier  # noqa: E402
from scgnn.resistance_transformer import ResistanceGPS  # noqa: E402
from scgnn.utils import resolve_device, save_json, seed_everything  # noqa: E402

DATASETS = v8.DATASETS
PRESCREEN_MODELS = ("rdgps_none", "rdgps_fixed", "rdgps_learned")
FULL_MODELS = PRESCREEN_MODELS + ("gps_pyg", "gin", "local_gate")


def load_dataset(name: str, root: Path, seed: int):
    """V8 loader, plus one retry after deleting a corrupt download (the V8 ZINC failure)."""
    try:
        return v8.load_dataset(name, root, seed)
    except (zipfile.BadZipFile, EOFError, RuntimeError, OSError) as error:
        target = root / {"zinc": "zinc", "peptides_struct": "lrgb", "nci1": "tu"}[name]
        print(f"loading {name} failed ({type(error).__name__}: {error}); deleting {target} and retrying once", flush=True)
        shutil.rmtree(target, ignore_errors=True)
        return v8.load_dataset(name, root, seed)


def make_model(name: str, in_channels: int, out: int, cards, args):
    if name.startswith("rdgps_"):
        base = ResistanceGPS(in_channels, out, bias_mode=name.removeprefix("rdgps_"), hidden=args.hidden,
                             layers=args.layers, dropout=args.dropout)
    elif name == "gps_pyg":
        base = GPSNet(in_channels, out, hidden=args.hidden, layers=args.layers, dropout=args.dropout)
    else:
        base = GraphClassifier(in_channels, out, model=name, hidden_channels=args.hidden, num_layers=args.layers,
                               dropout=args.dropout, readout="add_mean_max")
    return v8.Net(base, cards)


def optimiser(model, args):
    cond = [p for n, p in model.named_parameters() if ".conductance." in n]
    rest = [p for n, p in model.named_parameters() if ".conductance." not in n]
    groups = [{"params": rest, "lr": args.lr}] + ([{"params": cond, "lr": args.lr * args.cond_lr_mult}] if cond else [])
    return torch.optim.AdamW(groups, weight_decay=1e-4)


def train_one(name, seed, dataset, parts, in_channels, cards, args, device, with_test):
    kind, out = DATASETS[dataset]
    seed_everything(seed)
    model = make_model(name, in_channels, out, cards, args).to(device)
    opt = optimiser(model, args)
    train_loader = DataLoader(parts[0], batch_size=args.batch_size, shuffle=True, generator=torch.Generator().manual_seed(seed))
    val_loader, test_loader = DataLoader(parts[1], batch_size=args.batch_size), DataLoader(parts[2], batch_size=args.batch_size)
    best, best_state, best_epoch, stale, seconds, history = float("inf"), None, 0, 0, [], []
    for epoch in range(1, args.epochs + 1):
        if device.type == "cuda": torch.cuda.synchronize()
        started = time.perf_counter(); model.train()
        for batch in train_loader:
            batch = batch.to(device); opt.zero_grad(set_to_none=True)
            loss, _ = v8.loss_and_score(model(batch), batch.y, kind)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite training loss at epoch {epoch}")
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
        if device.type == "cuda": torch.cuda.synchronize()
        seconds.append(time.perf_counter() - started)
        val_loss, val_score = v8.evaluate(model, val_loader, device, kind)
        history.append({"epoch": epoch, "val_loss": val_loss, "val_score": val_score})
        if not math.isfinite(val_loss): break
        if val_loss < best - 1e-6:
            best, best_epoch, stale, best_state = val_loss, epoch, 0, copy.deepcopy(model.state_dict())
        else:
            stale += 1
            if stale >= args.patience: break
    if best_state is None:
        return {"model": name, "seed": seed, "diverged": True}
    model.load_state_dict(best_state)
    val_loss, val_score = v8.evaluate(model, val_loader, device, kind)
    result = {"model": name, "seed": seed, "diverged": False, "best_epoch": best_epoch, "epochs_run": len(history),
              "val_loss": val_loss, "val_score": val_score, "parameters": sum(p.numel() for p in model.parameters()),
              "seconds_per_epoch": float(np.mean(seconds[1:] or seconds)), "history": history}
    if with_test:  # never reached in prescreen mode
        test_loss, test_score = v8.evaluate(model, test_loader, device, kind)
        result.update({"test_loss": test_loss, "test_score": test_score})
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=sorted(DATASETS)); ap.add_argument("--mode", required=True, choices=("prescreen", "full"))
    ap.add_argument("--root", type=Path, default=Path("data/real_v8")); ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--models", default=None); ap.add_argument("--seeds", default=None)
    ap.add_argument("--hidden", type=int, default=64); ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.1); ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--cond-lr-mult", type=float, default=10.0)
    ap.add_argument("--epochs", type=int, default=None); ap.add_argument("--patience", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--max-train", type=int, default=0, help="subset size; prescreen defaults to 2000")
    ap.add_argument("--time-budget-hours", type=float, default=0.0); ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    prescreen = args.mode == "prescreen"
    args.models = args.models or ",".join(PRESCREEN_MODELS if prescreen else FULL_MODELS)
    args.seeds = args.seeds or ("42,43,44" if prescreen else ",".join(str(s) for s in range(42, 52)))
    args.epochs = args.epochs or (30 if prescreen else 100); args.patience = args.patience or (10 if prescreen else 20)
    if prescreen and not args.max_train:
        args.max_train = 2000
    device = resolve_device(args.device); models = args.models.split(","); seeds = [int(s) for s in args.seeds.split(",")]
    unknown = set(models) - set(FULL_MODELS)
    if unknown: raise ValueError(f"unknown models {sorted(unknown)}")

    cache: dict[int, tuple] = {}
    def get_split(seed):
        key = seed if args.dataset == "nci1" else 0
        if key not in cache:
            parts = load_dataset(args.dataset, args.root, seed)
            if args.max_train:
                parts = [parts[0][:args.max_train], parts[1][:args.max_train // 2], parts[2][:args.max_train // 2]]
            cards = v8.cardinalities(parts); in_channels = sum(cards) if cards else parts[0][0].x.size(1)
            pe = AddRandomWalkPE(walk_length=8, attr_name="pe")        # every V9 transformer uses RWSE-8
            parts = [[pe(copy.copy(d)) for d in part] for part in parts]
            cache.clear(); cache[key] = (parts, cards, in_channels)
        return cache[key]

    payload = json.loads(args.output.read_text(encoding="utf-8")) if args.output.exists() else {
        "config": {k: str(v) if isinstance(v, (Path, torch.device)) else v for k, v in vars(args).items()}, "runs": {}}
    save_json(args.output, payload)
    started = time.time()
    for seed in seeds:
        if args.time_budget_hours and (time.time() - started) / 3600 > args.time_budget_hours:
            print(f"time budget reached before seed {seed}; stopping between seeds", flush=True); break
        parts, cards, in_channels = get_split(seed)
        for name in models:
            key = f"{name}/seed{seed}"
            if key in payload["runs"]: continue
            try:
                result = train_one(name, seed, args.dataset, parts, in_channels, cards, args, device, with_test=not prescreen)
            except Exception as error:  # noqa: BLE001 - keep an unattended run going
                if isinstance(error, torch.cuda.OutOfMemoryError):
                    torch.cuda.empty_cache()   # recoverable: record it and move on
                elif "CUDA" in str(error) or "cuda" in str(error) or isinstance(error, (KeyboardInterrupt, MemoryError)):
                    raise
                payload.setdefault("failures", {})[key] = f"{type(error).__name__}: {error}"[:500]
                save_json(args.output, payload); print(f"{key}: FAILED {payload['failures'][key]}", flush=True); continue
            payload["runs"][key] = result; save_json(args.output, payload)
            shown = result.get("test_score", result.get("val_score"))
            print(f"{args.dataset} {key}: {'val' if prescreen else 'test'}_score={shown} epochs={result.get('epochs_run')} "
                  f"s/ep={result.get('seconds_per_epoch')} diverged={result['diverged']}", flush=True)


if __name__ == "__main__":
    main()
