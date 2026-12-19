"""V7 pilot: ECHO-Synth (Miglior et al., ICLR 2026) with exact spanning-tree layers.

Protocol follows results_v7/PREREGISTRATION.md.  Seed-major order (every model of a
seed finishes before the next seed starts) so a time-limited run still yields paired
results; every per-seed result is written atomically and the run is resumable.
"""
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
from torch import nn
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GCNConv, GPSConv, global_add_pool, global_mean_pool
from torch_geometric.transforms import AddRandomWalkPE

from scgnn.echo import TARGET_SCALE, download_echo_synth, load_echo_synth
from scgnn.models import GraphRegressor, NodeRegressor, _native_global_max_pool
from scgnn.utils import resolve_device, save_json, seed_everything

MODELS = ("gcn", "gin", "local_gate", "degree_gate", "fixed_er", "stopgrad",
          "st_d", "st_a", "st_d_stable", "st_a_stable", "gps")
TASK_COLUMN = {"diam": 1, "ecc": 0, "sssp": 2}  # column of the raw ECHO-Synth y
GRAPH_LEVEL = {"diam"}


class GPSBaseline(nn.Module):
    """GraphGPS: GCN local branch + global attention, RWSE-8 positional encoding."""

    def __init__(self, in_channels: int, hidden: int, layers: int, graph_level: bool, dropout: float, pe: int = 8):
        super().__init__()
        self.graph_level = graph_level
        self.input = nn.Linear(in_channels + pe, hidden)
        self.layers = nn.ModuleList(
            GPSConv(hidden, GCNConv(hidden, hidden), heads=4, dropout=dropout) for _ in range(layers))
        head_in = hidden * (3 if graph_level else 1)
        self.head = nn.Sequential(nn.Linear(head_in, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, data):
        x = self.input(torch.cat((data.x, data.pe), dim=-1))
        for layer in self.layers:
            x = layer(x, data.edge_index, batch=data.batch)
        if self.graph_level:
            x = torch.cat((global_mean_pool(x, data.batch), _native_global_max_pool(x, data.batch),
                           global_add_pool(x, data.batch)), dim=-1)
        out = self.head(x).squeeze(-1)
        return out


def make_model(name: str, task: str, args) -> nn.Module:
    graph_level = task in GRAPH_LEVEL
    if name == "gps":
        return GPSBaseline(2, args.hidden, args.layers, graph_level, args.dropout)
    kwargs = dict(model=name, hidden_channels=args.hidden, num_layers=args.layers, dropout=args.dropout)
    if graph_level:
        return GraphRegressor(2, readout="add_mean_max", **kwargs)
    model = NodeRegressor(2, 1, **kwargs)
    return model


def forward(model, batch, graph_level: bool) -> torch.Tensor:
    out = model(batch)
    return out.view(-1)


def prepare(graphs, task: str, with_pe: bool):
    column = TASK_COLUMN[task]
    transform = AddRandomWalkPE(walk_length=8, attr_name="pe") if with_pe else None
    prepared = []
    for g in graphs:
        y_raw = torch.as_tensor(np.asarray(g.y), dtype=torch.float32)
        y = (y_raw[:1, column] if task in GRAPH_LEVEL else y_raw[:, column]) / TARGET_SCALE
        data = Data(x=torch.as_tensor(np.asarray(g.x), dtype=torch.float32), edge_index=g.edge_index.long(), y=y)
        prepared.append(transform(data) if transform else data)
    return prepared


def log10_mse(pred, target):
    return torch.log10(F.mse_loss(pred, target).clamp_min(1e-12))


@torch.no_grad()
def evaluate(model, loader, device, graph_level):
    model.eval(); loss_sum = abs_sum = sq_sum = count = 0.0; batches = 0
    for batch in loader:
        batch = batch.to(device); pred = forward(model, batch, graph_level); target = batch.y.view(-1)
        loss_sum += float(log10_mse(pred, target)); batches += 1
        abs_sum += float((pred - target).abs().sum()) * TARGET_SCALE
        sq_sum += float(((pred - target) * TARGET_SCALE).square().sum()); count += target.numel()
    return {"loss": loss_sum / batches, "mae": abs_sum / count, "mse": sq_sum / count}


def optimiser(model, args, name: str):
    cond = [p for n, p in model.named_parameters() if "edge_mlp" in n]
    rest = [p for n, p in model.named_parameters() if "edge_mlp" not in n]
    # V7 stabiliser #3: separate learning rate for the conductance MLP, stable variants only.
    mult = args.cond_lr_mult if name.endswith("_stable") else 1.0
    groups = [{"params": rest, "lr": args.lr}]
    if cond:
        groups.append({"params": cond, "lr": args.lr * mult})
    return torch.optim.AdamW(groups, weight_decay=1e-4)


def train_one(name, seed, task, loaders, args, device):
    graph_level = task in GRAPH_LEVEL
    seed_everything(seed)
    model = make_model(name, task, args).to(device)
    opt = optimiser(model, args, name)
    train_loader, val_loader, test_loader = loaders
    best, best_state, best_epoch, stale = float("inf"), None, 0, 0
    epoch_seconds, history = [], []
    for epoch in range(1, args.epochs + 1):
        if device.type == "cuda": torch.cuda.synchronize()
        started = time.perf_counter(); model.train()
        for batch in train_loader:
            batch = batch.to(device); opt.zero_grad(set_to_none=True)
            loss = log10_mse(forward(model, batch, graph_level), batch.y.view(-1))
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
        if device.type == "cuda": torch.cuda.synchronize()
        epoch_seconds.append(time.perf_counter() - started)
        val = evaluate(model, val_loader, device, graph_level)
        history.append({"epoch": epoch, "val_loss": val["loss"], "val_mae": val["mae"]})
        if not math.isfinite(val["loss"]):
            break
        if val["loss"] < best - 1e-6:
            best, best_epoch, stale = val["loss"], epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
            if stale >= args.patience: break
    if best_state is None:
        return {"model": name, "seed": seed, "diverged": True}
    model.load_state_dict(best_state)
    val = evaluate(model, val_loader, device, graph_level); test = evaluate(model, test_loader, device, graph_level)
    return {"model": name, "seed": seed, "diverged": False, "best_epoch": best_epoch, "epochs_run": len(history),
            "val_loss": val["loss"], "val_mae": val["mae"], "test_loss": test["loss"], "test_mae": test["mae"],
            "test_mse": test["mse"], "parameters": sum(p.numel() for p in model.parameters()),
            "seconds_per_epoch": float(np.mean(epoch_seconds[1:] or epoch_seconds)), "history": history}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="diam", choices=sorted(TASK_COLUMN))
    ap.add_argument("--root", type=Path, default=Path("data/echo_synth"))
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--seeds", default=",".join(str(s) for s in range(42, 52)))
    ap.add_argument("--hidden", type=int, default=64); ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--dropout", type=float, default=0.1); ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--cond-lr-mult", type=float, default=10.0)
    ap.add_argument("--epochs", type=int, default=100); ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--max-train", type=int, default=0, help="smoke-test subset size; 0 = full")
    ap.add_argument("--time-budget-hours", type=float, default=0.0, help="stop between seeds; 0 = unlimited")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    device = resolve_device(args.device)
    models = args.models.split(","); unknown = set(models) - set(MODELS)
    if unknown: raise ValueError(f"unknown models {sorted(unknown)}")
    seeds = [int(s) for s in args.seeds.split(",")]

    download_echo_synth(args.root)
    raw_train, raw_val, raw_test = load_echo_synth(args.root)
    if args.max_train:
        raw_train, raw_val, raw_test = raw_train[:args.max_train], raw_val[:args.max_train // 2], raw_test[:args.max_train // 2]
    need_pe = "gps" in models
    splits = [prepare(part, args.task, need_pe) for part in (raw_train, raw_val, raw_test)]
    print(f"task={args.task} train/val/test={[len(s) for s in splits]} device={device}", flush=True)

    if args.output.exists():
        payload = json.loads(args.output.read_text(encoding="utf-8"))
    else:
        payload = {"config": {k: str(v) if isinstance(v, (Path, torch.device)) else v for k, v in vars(args).items()},
                   "runs": {}}
    started = time.time()
    for seed in seeds:
        if args.time_budget_hours and (time.time() - started) / 3600 > args.time_budget_hours:
            print(f"time budget reached before seed {seed}; stopping between seeds", flush=True); break
        generator = torch.Generator().manual_seed(seed)
        loaders = (DataLoader(splits[0], batch_size=args.batch_size, shuffle=True, generator=generator),
                   DataLoader(splits[1], batch_size=args.batch_size), DataLoader(splits[2], batch_size=args.batch_size))
        for name in models:
            key = f"{name}/seed{seed}"
            if key in payload["runs"]: continue
            try:
                result = train_one(name, seed, args.task, loaders, args, device)
            except Exception as error:  # noqa: BLE001 - keep an unattended run going
                if "CUDA" in str(error) or "cuda" in str(error) or isinstance(error, (KeyboardInterrupt, MemoryError)):
                    raise  # the CUDA context is unusable; a restart resumes from the saved JSON
                payload.setdefault("failures", {})[key] = f"{type(error).__name__}: {error}"[:500]
                save_json(args.output, payload); print(f"{key}: FAILED {payload['failures'][key]}", flush=True)
                continue
            payload["runs"][key] = result; save_json(args.output, payload)
            print(f"{key}: test_mae={result.get('test_mae')} epochs={result.get('epochs_run')} "
                  f"s/ep={result.get('seconds_per_epoch')} diverged={result['diverged']}", flush=True)


if __name__ == "__main__":
    main()
