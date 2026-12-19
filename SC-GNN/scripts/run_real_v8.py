"""V8 real-data runner (pre-screen and full comparison). Protocol: results_v8/PREREGISTRATION.md.

--mode prescreen : validation-only (test split is NEVER evaluated), 3 models, 3 seeds.
--mode full      : all models, test metric at the best-validation epoch.
Seed-major, resumable (existing JSON is always loaded), per-model failures isolated.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import time
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.transforms import AddRandomWalkPE

from scgnn.gps_baseline import GPSNet
from scgnn.models import GraphClassifier
from scgnn.utils import resolve_device, save_json, seed_everything

DATASETS = {"zinc": ("reg", 1), "peptides_struct": ("reg", 11), "nci1": ("cls", 2)}
PRESCREEN_MODELS = ("local_gate", "fixed_feature", "fixed_er")
FULL_MODELS = ("gcn", "gin", "gat", "local_gate", "fixed_er", "stopgrad", "st_a_stable", "gps")


def slim(d: Data) -> Data:
    return Data(x=d.x, edge_index=d.edge_index, y=d.y.view(1, -1) if d.y.dim() > 0 else d.y.view(1, 1))


def load_dataset(name: str, root: Path, seed: int):
    """Return (train, val, test) as lists of slim Data. Split depends on seed only for nci1."""
    if name == "zinc":
        from torch_geometric.datasets import ZINC
        parts = [[slim(d) for d in ZINC(str(root / "zinc"), subset=True, split=s)] for s in ("train", "val", "test")]
    elif name == "peptides_struct":
        from torch_geometric.datasets import LRGBDataset
        parts = [[slim(d) for d in LRGBDataset(str(root / "lrgb"), name="Peptides-struct", split=s)] for s in ("train", "val", "test")]
    elif name == "nci1":
        from torch_geometric.datasets import TUDataset
        graphs = [slim(d) for d in TUDataset(str(root / "tu"), "NCI1")]
        order = torch.randperm(len(graphs), generator=torch.Generator().manual_seed(seed)).tolist()
        n_train, n_val = int(0.8 * len(graphs)), int(0.1 * len(graphs))
        parts = [[graphs[i] for i in order[:n_train]], [graphs[i] for i in order[n_train:n_train + n_val]], [graphs[i] for i in order[n_train + n_val:]]]
    else:
        raise ValueError(name)
    return parts


def cardinalities(parts) -> list[int] | None:
    """Per-column one-hot sizes for integer node features, else None (features are already float)."""
    first = parts[0][0].x
    if first.dtype not in (torch.long, torch.int32, torch.int64):
        return None
    width = first.view(first.size(0), -1).size(1)
    top = [0] * width
    for part in parts:
        for d in part:
            col = d.x.view(d.x.size(0), -1).max(dim=0).values.tolist()
            top = [max(a, int(b)) for a, b in zip(top, col)]
    return [t + 1 for t in top]


class Net(nn.Module):
    """One-hot encodes integer node features on the fly (no mutation of the batch), then runs the model."""

    def __init__(self, base: nn.Module, cards: list[int] | None) -> None:
        super().__init__()
        self.base, self.cards = base, cards

    def forward(self, data):
        x = data.x
        if self.cards is not None:
            flat = x.view(x.size(0), -1).long()
            x = torch.cat([F.one_hot(flat[:, i], c).float() for i, c in enumerate(self.cards)], dim=-1)
        view = types.SimpleNamespace(x=x, edge_index=data.edge_index, batch=data.batch, pe=getattr(data, "pe", None))
        return self.base(view)


def make_model(name: str, in_channels: int, out: int, cards, args) -> nn.Module:
    if name == "gps":
        base = GPSNet(in_channels, out, hidden=args.hidden, layers=args.layers, dropout=args.dropout)
    else:
        base = GraphClassifier(in_channels, out, model=name, hidden_channels=args.hidden, num_layers=args.layers,
                               dropout=args.dropout, readout="add_mean_max")
    return Net(base, cards)


def loss_and_score(pred, y, kind):
    if kind == "reg":
        loss = F.l1_loss(pred, y.view_as(pred)); return loss, loss
    target = y.view(-1).long()
    return F.cross_entropy(pred, target), (pred.argmax(-1) != target).float().mean()


@torch.no_grad()
def evaluate(model, loader, device, kind):
    model.eval(); loss_sum = score_sum = count = 0.0
    for batch in loader:
        batch = batch.to(device); pred = model(batch)
        loss, score = loss_and_score(pred, batch.y, kind)
        loss_sum += float(loss) * batch.num_graphs; score_sum += float(score) * batch.num_graphs; count += batch.num_graphs
    return loss_sum / count, score_sum / count


def optimiser(model, name, args):
    cond = [p for n, p in model.named_parameters() if "edge_mlp" in n]
    rest = [p for n, p in model.named_parameters() if "edge_mlp" not in n]
    mult = args.cond_lr_mult if name.endswith("_stable") else 1.0
    groups = [{"params": rest, "lr": args.lr}] + ([{"params": cond, "lr": args.lr * mult}] if cond else [])
    return torch.optim.AdamW(groups, weight_decay=1e-4)


def train_one(name, seed, dataset, loaders, in_channels, cards, args, device, with_test):
    kind, out = DATASETS[dataset]
    seed_everything(seed)
    model = make_model(name, in_channels, out, cards, args).to(device)
    opt = optimiser(model, name, args)
    train_loader, val_loader, test_loader = loaders
    best, best_state, best_epoch, stale, seconds, history = float("inf"), None, 0, 0, [], []
    for epoch in range(1, args.epochs + 1):
        if device.type == "cuda": torch.cuda.synchronize()
        started = time.perf_counter(); model.train()
        for batch in train_loader:
            batch = batch.to(device); opt.zero_grad(set_to_none=True)
            loss, _ = loss_and_score(model(batch), batch.y, kind)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
        if device.type == "cuda": torch.cuda.synchronize()
        seconds.append(time.perf_counter() - started)
        val_loss, val_score = evaluate(model, val_loader, device, kind)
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
    val_loss, val_score = evaluate(model, val_loader, device, kind)
    result = {"model": name, "seed": seed, "diverged": False, "best_epoch": best_epoch, "epochs_run": len(history),
              "val_loss": val_loss, "val_score": val_score, "parameters": sum(p.numel() for p in model.parameters()),
              "seconds_per_epoch": float(np.mean(seconds[1:] or seconds)), "history": history}
    if with_test:  # never reached in prescreen mode
        test_loss, test_score = evaluate(model, test_loader, device, kind)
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
    ap.add_argument("--max-train", type=int, default=0, help="smoke-test subset size (0 = full)")
    ap.add_argument("--time-budget-hours", type=float, default=0.0); ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    prescreen = args.mode == "prescreen"
    args.models = args.models or ",".join(PRESCREEN_MODELS if prescreen else FULL_MODELS)
    args.seeds = args.seeds or ("42,43,44" if prescreen else ",".join(str(s) for s in range(42, 52)))
    args.epochs = args.epochs or (30 if prescreen else 100); args.patience = args.patience or (10 if prescreen else 20)
    if prescreen and not args.max_train:
        args.max_train = 2000  # Stage A is a heuristic: first 2000 train / 1000 val graphs keep it cheap
    device = resolve_device(args.device); models = args.models.split(","); seeds = [int(s) for s in args.seeds.split(",")]
    kind, out = DATASETS[args.dataset]

    cache: dict[int, tuple] = {}
    def get_split(seed):
        key = seed if args.dataset == "nci1" else 0
        if key not in cache:
            parts = load_dataset(args.dataset, args.root, seed)
            if args.max_train:
                parts = [parts[0][:args.max_train], parts[1][:args.max_train // 2], parts[2][:args.max_train // 2]]
            cards = cardinalities(parts); in_channels = sum(cards) if cards else parts[0][0].x.size(1)
            if "gps" in models:
                pe = AddRandomWalkPE(walk_length=8, attr_name="pe")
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
            # fresh, identically seeded shuffle generator per model: same data order for every model in a seed
            loaders = (DataLoader(parts[0], batch_size=args.batch_size, shuffle=True, generator=torch.Generator().manual_seed(seed)),
                       DataLoader(parts[1], batch_size=args.batch_size), DataLoader(parts[2], batch_size=args.batch_size))
            try:
                result = train_one(name, seed, args.dataset, loaders, in_channels, cards, args, device, with_test=not prescreen)
            except Exception as error:  # noqa: BLE001 - keep an unattended run going
                if "CUDA" in str(error) or "cuda" in str(error) or isinstance(error, (KeyboardInterrupt, MemoryError)):
                    raise
                payload.setdefault("failures", {})[key] = f"{type(error).__name__}: {error}"[:500]
                save_json(args.output, payload); print(f"{key}: FAILED {payload['failures'][key]}", flush=True); continue
            payload["runs"][key] = result; save_json(args.output, payload)
            shown = result.get("test_score", result.get("val_score"))
            print(f"{args.dataset} {key}: {'test' if not prescreen else 'val'}_score={shown} epochs={result.get('epochs_run')} "
                  f"s/ep={result.get('seconds_per_epoch')} diverged={result['diverged']}", flush=True)


if __name__ == "__main__":
    main()
