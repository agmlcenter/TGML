"""Run or resume V19 with one GPU worker.  See results_v19/README.md and results_v19/PREREGISTRATION.md.

    python scripts/run_v19_all.py                 full run, stages A then B (resumable; safe to re-launch)
    python scripts/run_v19_all.py --stages A      stage A only
    python scripts/run_v19_all.py --smoke         two-minute execution check on a 64-graph subset (CPU allowed)

Create results_v19/PAUSE (Pause_V19.cmd) to stop cleanly at the next epoch boundary.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_venv = ROOT / ".venv/Scripts/python.exe"
if _venv.exists() and Path(sys.executable).resolve() != _venv.resolve():
    os.execv(str(_venv), [str(_venv), "-u", *sys.argv])
sys.path.insert(0, str(ROOT / "src"))

import argparse
import hashlib
import json
import math
import random
import time
from itertools import product

import numpy as np
import torch
from scipy.stats import rankdata, t as student_t
from torch_geometric.loader import DataLoader

from scgnn.count_data import load_zinc
from scgnn.real_v19 import A_MODES, B_MODES, WALK_STEPS, add_walk_features, build, width
from scgnn.utils import save_json, seed_everything

OUT = ROOT / "results_v19"
SEEDS = {"A": tuple(range(72, 82)), "B": tuple(range(72, 78))}
MODES = {"A": A_MODES, "B": B_MODES}
RECIPE = {
    # V10 ZINC recipe, as run in V12: Adam, plateau schedule, early stopping.
    "A": dict(batch=128, epochs=500, lr=1e-3, weight_decay=0.0, clip=10.0, plateau=True, checkpoint_every=10),
    # GraphGPS ZINC protocol: AdamW, 50 warm-up epochs then cosine decay over 2000 epochs, no early stopping.
    "B": dict(batch=32, epochs=2000, lr=1e-3, weight_decay=1e-5, clip=1.0, plateau=False, warmup=50,
              checkpoint_every=5),
}
SMOKE_EPOCHS = {"A": 3, "B": 4}
PUBLISHED = {"GINE+RWSE-20 (Rampasek et al. 2022, Table B.1)": "0.070 +/- 0.004",
             "GPS (Rampasek et al. 2022)": "0.070 +/- 0.004", "GRIT (Ma et al. 2023)": "0.059 +/- 0.002"}


# ------------------------------------------------------------------------------------------------ helpers
def atomic_torch(value, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, tmp)
    os.replace(tmp, path)


def cosine_factor(epoch_index: int, warmup: int, total: int) -> float:
    """Linear warm-up then cosine decay to zero, stepped per epoch (epoch_index starts at 0)."""
    if epoch_index < warmup:
        return max(1e-3, epoch_index / max(1, warmup))
    progress = (epoch_index - warmup) / max(1, total - warmup)
    return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))


def run_name(stage: str, mode: str, seed: int) -> str:
    return f"{stage}_{mode}_{seed}"


def sync(device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


def peak_mb(device) -> float:
    return torch.cuda.max_memory_allocated() / 2 ** 20 if device.type == "cuda" else 0.0


# --------------------------------------------------------------------------------------------------- data
def dataset(root: Path, smoke: bool):
    cache = (root / "dataset.pt") if smoke else (ROOT / "data/v19/zinc_pairs_walks.pt")
    if cache.exists():
        return torch.load(cache, weights_only=False)
    started = time.time()
    parts = load_zinc(ROOT / "data/real_v8", max_train=64 if smoke else 0)
    fingerprints = []
    for graphs in parts:
        digest = hashlib.sha256()
        for g in graphs:
            add_walk_features(g)
            digest.update(str(g.num_nodes).encode())
            for key in ("x", "edge_index", "edge_bond", "y"):
                digest.update(getattr(g, key).numpy().tobytes())
        fingerprints.append(digest.hexdigest())
    save_json(root / "data_manifest.json", dict(
        split_sizes=[len(p) for p in parts], split_fingerprints=fingerprints, hops=2, walk_steps=WALK_STEPS,
        preprocessing_seconds=time.time() - started, target="unscaled ZINC-12k y; L1 loss and MAE",
        features="exact unit-conductance resistance and L+ diagonal; powers of D^-1/2 A D^-1/2 (topology only)"))
    atomic_torch(parts, cache)
    return parts


# ----------------------------------------------------------------------------------------------- training
@torch.no_grad()
def evaluate(model, batches) -> float:
    model.eval()
    total, count = 0.0, 0
    for batch in batches:
        total += float((model(batch) - batch.y).abs().sum())
        count += batch.y.numel()
    return total / count


def fit(root: Path, stage: str, mode: str, seed: int, parts, eval_batches, device, smoke: bool,
        interrupt: bool, status):
    """Trains one model. Returns the result dict, or None when paused (state is checkpointed)."""
    recipe = RECIPE[stage]
    max_epochs = SMOKE_EPOCHS[stage] if smoke else recipe["epochs"]
    warmup = 1 if smoke else recipe.get("warmup", 0)
    every = 1 if smoke else recipe["checkpoint_every"]
    seed_everything(seed)
    model = build(stage, mode, seed).to(device)
    if recipe["plateau"]:
        opt = torch.optim.Adam(model.parameters(), lr=recipe["lr"])
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=20, min_lr=1e-5)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=recipe["lr"], weight_decay=recipe["weight_decay"])
        scheduler = None
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(parts[0], batch_size=recipe["batch"], shuffle=True, generator=generator,
                        pin_memory=device.type == "cuda")
    cp = root / "checkpoints" / f"{run_name(stage, mode, seed)}.pt"
    epoch, best_epoch, best_val, best = 0, 0, math.inf, None
    timings, history, elapsed, prior_peak = [], [], 0.0, 0.0
    if cp.exists():
        s = torch.load(cp, map_location="cpu", weights_only=False)
        model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"])
        if scheduler is not None:
            scheduler.load_state_dict(s["scheduler"])
        epoch, best_epoch, best_val, best = s["epoch"], s["best_epoch"], s["best_val"], s["best"]
        timings, history, elapsed, prior_peak = s["timings"], s["history"], s["elapsed"], s["peak_mb"]
        random.setstate(s["python_rng"]); np.random.set_state(s["numpy_rng"]); torch.set_rng_state(s["torch_rng"])
        generator.set_state(s["shuffle_rng"])
        if device.type == "cuda" and s["cuda_rng"] is not None:
            torch.cuda.set_rng_state_all(s["cuda_rng"])
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start = time.time()

    def checkpoint() -> None:
        atomic_torch(dict(
            model=model.state_dict(), opt=opt.state_dict(),
            scheduler=scheduler.state_dict() if scheduler is not None else None,
            epoch=epoch, best_epoch=best_epoch, best_val=best_val, best=best, timings=timings, history=history,
            elapsed=elapsed + time.time() - start, peak_mb=max(prior_peak, peak_mb(device)),
            python_rng=random.getstate(), numpy_rng=np.random.get_state(), torch_rng=torch.get_rng_state(),
            shuffle_rng=generator.get_state(),
            cuda_rng=torch.cuda.get_rng_state_all() if device.type == "cuda" else None), cp)

    def stopped_early() -> bool:
        if not recipe["plateau"] or smoke:
            return False
        at_floor = opt.param_groups[0]["lr"] <= 1e-5 + 1e-12
        return epoch - best_epoch >= 100 or (at_floor and epoch - best_epoch >= 40)

    resumed_at = epoch
    while epoch < max_epochs and not stopped_early():
        if (root / "PAUSE").exists() or (interrupt and epoch > resumed_at):
            checkpoint()
            return None
        epoch += 1
        if not recipe["plateau"]:
            for group in opt.param_groups:
                group["lr"] = recipe["lr"] * cosine_factor(epoch - 1, warmup, max_epochs)
        sync(device); t0 = time.perf_counter()
        model.train(); total, count = 0.0, 0
        for batch in loader:
            batch = batch.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = (model(batch) - batch.y).abs().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), recipe["clip"])
            opt.step()
            total += float(loss.detach()) * batch.num_graphs; count += batch.num_graphs
        sync(device); timings.append(time.perf_counter() - t0)
        val = evaluate(model, eval_batches[0])
        if not math.isfinite(val):
            raise FloatingPointError("non-finite validation error")
        if scheduler is not None:
            scheduler.step(val)
        if val < best_val:
            best_val, best_epoch = val, epoch
            best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if epoch == 1 or epoch % every == 0 or epoch == max_epochs:
            per_epoch = float(np.mean(timings[1:] or timings))
            history.append(dict(epoch=epoch, train=total / count, val=val, lr=opt.param_groups[0]["lr"]))
            checkpoint()
            status("running", epoch=epoch, max_epochs=max_epochs, best_val=best_val, seconds_per_epoch=per_epoch,
                   fit_seconds_left_at_most=per_epoch * (max_epochs - epoch))
            print(f"{run_name(stage, mode, seed)} epoch={epoch} train={total / count:.5f} val={val:.5f} "
                  f"best={best_val:.5f} lr={opt.param_groups[0]['lr']:.2e} s/epoch={per_epoch:.2f}", flush=True)
    checkpoint()
    model.load_state_dict(best)
    return dict(stage=stage, model=mode, seed=seed, test_mae=evaluate(model, eval_batches[1]), val_mae=best_val,
                best_epoch=best_epoch, epochs_run=epoch, parameters=sum(p.numel() for p in model.parameters()),
                hidden=width(stage, mode), seconds_per_epoch=float(np.mean(timings[1:] or timings)),
                runtime_seconds=elapsed + time.time() - start, peak_gpu_mb=max(prior_peak, peak_mb(device)),
                smoke=smoke, history=history, torch=torch.__version__)


# ---------------------------------------------------------------------------------------------- reporting
def paired_p(a: np.ndarray, b: np.ndarray) -> float:
    """Exact two-sided paired signed-rank permutation test (zero differences dropped)."""
    diff = np.asarray(a, float) - np.asarray(b, float)
    diff = diff[diff != 0]
    if not len(diff):
        return 1.0
    ranks = rankdata(abs(diff)); observed = abs(np.sign(diff) @ ranks)
    hits = sum(abs(np.dot(signs, ranks)) >= observed - 1e-12 for signs in product([-1, 1], repeat=len(diff)))
    return hits / 2 ** len(diff)


def holm(values: dict) -> dict:
    out, last = {}, 0.0
    for i, key in enumerate(sorted(values, key=values.get)):
        last = min(1.0, max(last, values[key] * (len(values) - i)))
        out[key] = last
    return out


FAMILIES = {
    "A primary (attribution)": ("A", [("rd_pair_only", "spd"), ("rd_node_only", "spd"), ("rd", "rd_pair_only"),
                                      ("rd", "rw20")]),
    "A secondary": ("A", [("rd", "spd"), ("rw4", "spd"), ("rw20", "spd"), ("rd", "rw4")]),
    "B primary (published recipe)": ("B", [("rd", "spd")]),
    "B secondary": ("B", [("rd", "gine_rwse"), ("spd", "gine_rwse")]),
}


def report(root: Path) -> None:
    scores = {}
    for stage in ("A", "B"):
        for mode in MODES[stage]:
            for seed in SEEDS[stage]:
                path = root / "runs" / f"{run_name(stage, mode, seed)}.json"
                if path.exists():
                    scores.setdefault((stage, mode), {})[seed] = json.loads(path.read_text())
    lines = ["# V19 results: ZINC-12k test MAE (lower is better)", "",
             "Generated by scripts/run_v19_all.py. Rules: PREREGISTRATION.md. Tests wait for complete families.", ""]
    for stage, title in (("A", "Stage A: attribution (V10 recipe, width 128, seeds 72-81)"),
                         ("B", "Stage B: GraphGPS training protocol (<= 500k parameters, seeds 72-77)")):
        lines += [f"## {title}", "", "|Model|n|Mean|SD|95% CI half-width|Params|s/epoch|Per seed|",
                  "|---|---:|---:|---:|---:|---:|---:|---|"]
        for mode in MODES[stage]:
            got = scores.get((stage, mode), {})
            if not got:
                lines.append(f"|{mode}|0|-|-|-|-|-|pending|"); continue
            v = np.array([got[s]["test_mae"] for s in sorted(got)]); n = len(v)
            sd = float(v.std(ddof=1)) if n > 1 else float("nan")
            ci = sd * student_t.ppf(0.975, n - 1) / math.sqrt(n) if n > 1 else float("nan")
            first = got[sorted(got)[0]]
            per_seed = ", ".join(f"{s}: {got[s]['test_mae']:.5f}" for s in sorted(got))
            speed = np.mean([got[s]["seconds_per_epoch"] for s in got])
            lines.append(f"|{mode}|{n}|{v.mean():.5f}|{sd:.5f}|{ci:.5f}|{first['parameters']}|{speed:.2f}|{per_seed}|")
        lines.append("")
    stats = {}
    for family, (stage, pairs) in FAMILIES.items():
        rows, raw = [], {}
        for a, b in pairs:
            ga, gb = scores.get((stage, a), {}), scores.get((stage, b), {})
            if len(ga) < len(SEEDS[stage]) or len(gb) < len(SEEDS[stage]):
                continue
            x = np.array([ga[s]["test_mae"] for s in SEEDS[stage]]); y = np.array([gb[s]["test_mae"] for s in SEEDS[stage]])
            d = x - y; n = len(d); half = student_t.ppf(0.975, n - 1) * d.std(ddof=1) / math.sqrt(n)
            raw[f"{a} - {b}"] = paired_p(x, y)
            rows.append((f"{a} - {b}", n, float(d.mean()), float(d.mean() - half), float(d.mean() + half),
                         int((d < 0).sum())))
        if len(raw) < len(pairs):
            lines += [f"## {family}", "", f"Waiting: {len(raw)} of {len(pairs)} comparisons have all seeds.", ""]
            continue
        adjusted = holm(raw)
        stats[family] = {k: dict(n=n, mean_difference=m, ci95=[lo, hi], first_lower_on=w, p=raw[k], holm=adjusted[k])
                         for k, n, m, lo, hi, w in rows}
        lines += [f"## {family}", "", "Difference = first minus second; negative means the first has the lower error.",
                  "", "|Comparison|n|Mean difference|95% t-interval|first lower on|Exact p|Holm p|",
                  "|---|---:|---:|---|---:|---:|---:|"]
        lines += [f"|{k}|{n}|{m:+.5f}|[{lo:+.5f}, {hi:+.5f}]|{w}/{n}|{raw[k]:.4g}|{adjusted[k]:.4g}|"
                  for k, n, m, lo, hi, w in rows]
        lines.append("")
    lines += ["## Published context (not part of any test)", ""] + [f"- {k}: {v}" for k, v in PUBLISHED.items()]
    failed = sorted(p.stem for p in (root / "runs_failed").glob("*.json")) if (root / "runs_failed").exists() else []
    if failed:
        lines += ["", "## Failed fits (see runs_failed/)", ""] + [f"- {name}" for name in failed]
    save_json(root / "stats.json", stats)
    tmp = root / "SUMMARY.tmp"
    tmp.write_text("\n".join(lines) + "\n", encoding="utf8")
    tmp.replace(root / "SUMMARY.md")


# --------------------------------------------------------------------------------------------------- main
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--interrupt", action="store_true", help="smoke only: stop after one epoch to test resuming")
    parser.add_argument("--stages", default="A,B")
    args = parser.parse_args()
    if args.interrupt and not args.smoke:
        parser.error("--interrupt is only for smoke tests")
    stages = [s.strip().upper() for s in args.stages.split(",") if s.strip()]
    if not stages or any(s not in ("A", "B") for s in stages):
        parser.error("--stages must be A, B or A,B")
    root = OUT / "smoke" if args.smoke else OUT
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / "driver.lock").open("a+b")
    lock.seek(0)
    try:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print("V19 is already running (driver.lock is held).", flush=True)
        return
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif args.smoke:
        device = torch.device("cpu")
    else:
        raise RuntimeError("CUDA is required for the full run")
    torch.set_num_threads(4)
    queue = [(stage, mode, seed) for stage in ("A", "B") if stage in stages
             for seed in (SEEDS[stage][:1] if args.smoke else SEEDS[stage]) for mode in MODES[stage]]
    current = {"name": None}

    def done(item) -> bool:
        return (root / "runs" / f"{run_name(*item)}.json").exists()

    def status(state: str, **extra) -> None:
        save_json(root / "driver_status.json", dict(
            state=state, current=current["name"], pid=os.getpid(), completed=sum(done(i) for i in queue),
            planned=len(queue), stages=stages, device=str(device), updated=time.strftime("%Y-%m-%d %H:%M:%S"), **extra))

    try:
        status("preparing data")
        parts = dataset(root, args.smoke)
        print("DATA READY", [len(p) for p in parts], flush=True)
        eval_batches = [[b.to(device) for b in DataLoader(part, batch_size=256)] for part in parts[1:]]
        for item in queue:
            stage, mode, seed = item
            current["name"] = run_name(*item)
            if done(item):
                continue
            failure_path = root / "runs_failed" / f"{current['name']}.json"
            failures = json.loads(failure_path.read_text())["count"] if failure_path.exists() else 0
            if failures >= 2:
                print("SKIP (failed twice)", current["name"], flush=True)
                continue
            if (root / "PAUSE").exists():
                return status("paused")
            status("running")
            result = None
            for attempt in (1, 2):
                try:
                    result = fit(root, stage, mode, seed, parts, eval_batches, device, args.smoke, args.interrupt, status)
                    break
                except FloatingPointError as error:
                    save_json(failure_path, dict(count=failures + 1, error=str(error)))
                    cp = root / "checkpoints" / f"{current['name']}.pt"
                    if cp.exists():
                        cp.unlink()
                    print("FAILED", current["name"], error, flush=True)
                    result = "failed"
                    break
                except RuntimeError as error:
                    if attempt == 2 or device.type != "cuda":
                        raise
                    print("RUNTIME ERROR, retrying once in 60 s:", current["name"], error, flush=True)
                    torch.cuda.empty_cache(); time.sleep(60)
            if result is None:
                return status("paused")
            if result != "failed":
                save_json(root / "runs" / f"{current['name']}.json", result)
                print(f"DONE {current['name']} test={result['test_mae']:.5f} best_epoch={result['best_epoch']}", flush=True)
            report(root)
        report(root)
        current["name"] = None
        status("finished")
    except BaseException:
        status("failed")
        raise


if __name__ == "__main__":
    main()
