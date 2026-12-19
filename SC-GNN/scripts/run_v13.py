"""V13 runner: one (model, seed) GRIT run on ZINC-12k with the published GRIT recipe (results_v13/PREREGISTRATION.md).

  python scripts/run_v13.py --model grit --seed 0 --out results_v13/runs
Writes <out>/<model>_seed<seed>.json when finished; checkpoints every epoch to <out>/../checkpoints and resumes
automatically after any interruption (power loss included). Test MAE is taken at the best-validation epoch.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch_geometric.loader import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from scgnn.grit_port import MODES, GritNet  # noqa: E402
from scgnn.utils import save_json  # noqa: E402

RECIPE = dict(batch_size=32, lr=1e-3, weight_decay=1e-5, epochs=2000, warmup=50, clip=1.0, cond_lr_mult=10.0)


def lr_lambda(epoch: int, warmup: int, total: int) -> float:
    """GRIT get_cosine_schedule_with_warmup (num_cycles 0.5, min_lr_mode 'threshold' -> no floor), stepped per epoch."""
    if epoch < warmup:
        return max(1e-6, epoch / max(1, warmup))
    progress = (epoch - warmup) / max(1, total - warmup)
    return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))


def load_zinc(root: Path, limit: int = 0):
    from torch_geometric.datasets import ZINC
    parts = []
    for split in ("train", "val", "test"):
        ds = ZINC(str(root / "zinc"), subset=True, split=split)
        n = len(ds) if not limit else min(len(ds), limit if split == "train" else max(limit // 2, 1))
        parts.append([ds[i] for i in range(n)])
    return parts


@torch.no_grad()
def evaluate(model, loader, device) -> float:
    model.eval(); err, num = 0.0, 0
    for batch in loader:
        batch = batch.to(device)
        err += float((model(batch) - batch.y.view(-1)).abs().sum()); num += batch.num_graphs
    return err / max(num, 1)


def rng_state(gen: torch.Generator) -> dict:
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None, "loader": gen.get_state()}


def set_rng_state(state: dict, gen: torch.Generator) -> None:
    random.setstate(state["python"]); np.random.set_state(state["numpy"]); torch.set_rng_state(state["torch"])
    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])
    gen.set_state(state["loader"])


def atomic_torch_save(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        torch.save(obj, f); f.flush(); os.fsync(f.fileno())
    tmp.replace(path)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=MODES); ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "results_v13" / "runs")
    ap.add_argument("--ckpt-dir", type=Path, default=None)
    ap.add_argument("--root", type=Path, default=ROOT / "data" / "real_v8")
    ap.add_argument("--epochs", type=int, default=0, help="override (smoke tests only)")
    ap.add_argument("--limit", type=int, default=0, help="train subset (smoke tests only)")
    ap.add_argument("--deadline", type=float, default=0.0, help="unix time; stop cleanly (checkpoint kept) when passed")
    ap.add_argument("--stop-after", type=int, default=0, help="testing only: simulate an interruption after N epochs")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device))
    epochs = args.epochs or RECIPE["epochs"]
    name = f"{args.model}_seed{args.seed}"
    final = args.out / f"{name}.json"
    if final.exists():
        print(f"{name}: already finished", flush=True); return 0
    ckpt_path = (args.ckpt_dir or args.out.parent / "checkpoints") / f"{name}.pt"

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(args.seed)
    parts = load_zinc(args.root, args.limit)
    if max(int(d.x.max()) for p in parts for d in p) >= 28:
        raise ValueError("atom type outside the 28-entry embedding")
    model = GritNet(args.model).to(device)
    cond = [p for n, p in model.named_parameters() if n.startswith("conductance.")]
    rest = [p for n, p in model.named_parameters() if not n.startswith("conductance.")]
    groups = [{"params": rest, "lr": RECIPE["lr"]}] + ([{"params": cond, "lr": RECIPE["lr"] * RECIPE["cond_lr_mult"]}] if cond else [])
    opt = torch.optim.AdamW(groups, weight_decay=RECIPE["weight_decay"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda ep: lr_lambda(ep, RECIPE["warmup"], epochs))
    gen = torch.Generator().manual_seed(args.seed)
    train = DataLoader(parts[0], batch_size=RECIPE["batch_size"], shuffle=True, generator=gen, drop_last=False)
    val, test = DataLoader(parts[1], batch_size=128), DataLoader(parts[2], batch_size=128)

    state = {"epoch": 0, "best_val": math.inf, "best_test": math.nan, "best_epoch": 0, "history": [], "seconds": [], "train_seconds_total": 0.0}
    if ckpt_path.exists():
        # CPU and DataLoader RNG states must remain CPU byte tensors. Loading
        # model and optimizer state moves their tensors to the parameter device.
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)   # our own file
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        state = ck["state"]; set_rng_state(ck["rng"], gen)
        print(f"{name}: resumed after epoch {state['epoch']} (best val {state['best_val']:.4f} @ {state['best_epoch']})", flush=True)

    params = sum(p.numel() for p in model.parameters())
    while state["epoch"] < epochs:
        if args.stop_after and state["epoch"] >= args.stop_after:
            print(f"{name}: simulated interruption after epoch {state['epoch']}", flush=True); return 3
        if args.deadline and time.time() > args.deadline:
            print(f"{name}: deadline reached at epoch {state['epoch']}; checkpoint kept, rerun to continue", flush=True); return 3
        epoch = state["epoch"] + 1
        if device.type == "cuda": torch.cuda.synchronize()
        t0 = time.perf_counter(); model.train(); total, count = 0.0, 0
        for batch in train:
            batch = batch.to(device); opt.zero_grad(set_to_none=True)
            loss = (model(batch) - batch.y.view(-1)).abs().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at epoch {epoch}")
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), RECIPE["clip"]); opt.step()
            total += float(loss) * batch.num_graphs; count += batch.num_graphs
        sched.step()
        if device.type == "cuda": torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        v = evaluate(model, val, device)
        if not math.isfinite(v):
            raise FloatingPointError(f"non-finite validation MAE at epoch {epoch}")
        if v < state["best_val"]:
            state["best_val"], state["best_epoch"] = v, epoch
            state["best_test"] = evaluate(model, test, device)
        state["epoch"] = epoch; state["seconds"].append(dt); state["train_seconds_total"] += dt
        state["history"].append([epoch, total / max(count, 1), v, opt.param_groups[0]["lr"]])
        atomic_torch_save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                           "state": state, "rng": rng_state(gen)}, ckpt_path)
        if epoch % 25 == 0 or epoch == 1:
            print(f"{name} epoch {epoch}: train {total / max(count, 1):.4f} val {v:.4f} best val {state['best_val']:.4f} "
                  f"(test {state['best_test']:.4f} @ {state['best_epoch']}) {dt:.1f}s/ep", flush=True)
            save_json(args.out.parent / "progress" / f"{name}.json", {k: state[k] for k in ("epoch", "best_val", "best_test", "best_epoch")})
    sec = state["seconds"]
    result = {"model": args.model, "seed": args.seed, "test_mae": state["best_test"], "val_mae": state["best_val"],
              "best_epoch": state["best_epoch"], "epochs": state["epoch"], "parameters": params,
              "seconds_per_epoch": float(np.mean(sec[1:] or sec)), "train_hours": state["train_seconds_total"] / 3600,
              "peak_memory_mb": torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else None,
              "history": state["history"], "recipe": RECIPE, "epochs_override": args.epochs, "limit": args.limit}
    save_json(final, result)
    print(f"{name}: DONE test MAE {state['best_test']:.5f} (val {state['best_val']:.5f} @ epoch {state['best_epoch']})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
