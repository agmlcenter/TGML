"""ZINC V12 worker: one-day, validation-selected, fully checkpointed runs."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import numpy as np
import torch
from torch_geometric.loader import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from scgnn.count_data import load_zinc
from scgnn.real_v12 import MODES, add_rwse, build, budget_width
from scgnn.utils import save_json, seed_everything
from run_v11 import atomic_torch
from run_v10 import optimiser


@torch.no_grad()
def evaluate(model, batches):
    model.eval()
    total = torch.zeros((), device=next(model.parameters()).device)
    count = 0
    for batch in batches:
        total += (model(batch) - batch.y).abs().sum()
        count += batch.y.numel()
    return float(total) / count


def dataset(out, smoke=False):
    cache = out / 'dataset.pt'
    if cache.exists():
        return torch.load(cache, weights_only=False)
    started = time.time()
    parts = load_zinc(ROOT / 'data/real_v8', max_train=64 if smoke else 0)
    for graphs in parts:
        for graph in graphs: add_rwse(graph)
    fingerprints = []
    for graphs in parts:
        h = hashlib.sha256()
        for g in graphs:
            h.update(str(g.num_nodes).encode())
            for key in ('x', 'edge_index', 'edge_bond', 'y'):
                h.update(getattr(g, key).numpy().tobytes())
        fingerprints.append(h.hexdigest())
    meta = dict(split_sizes=list(map(len, parts)), split_fingerprints=fingerprints,
                preprocessing_seconds=time.time()-started, hops=2, rwse_steps=20,
                atom_categories=28, bond_categories=[1, 2, 3], nonedge_category=0,
                resistance='exact unit-conductance resistance, node L+ diagonal',
                target='unscaled ZINC benchmark y; L1 loss and MAE')
    save_json(out / 'data_manifest.json', meta)
    atomic_torch(parts, cache)
    return parts


def train(mode, seed, parts, eval_batches, args):
    seed_everything(seed)
    model = build(mode, seed).cuda()
    opt = optimiser(model, .001, 10.)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=.5, patience=20, min_lr=1e-5)
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(parts[0], batch_size=128, shuffle=True, generator=generator, pin_memory=True)
    cp = args.out / 'checkpoints' / f'{mode}_{seed}.pt'
    epoch, best_epoch, best_val, best = 0, 0, math.inf, None
    timings, history, elapsed, prior_peak = [], [], 0., 0.
    if cp.exists():
        s = torch.load(cp, map_location='cpu', weights_only=False)
        model.load_state_dict(s['model']); opt.load_state_dict(s['opt']); scheduler.load_state_dict(s['scheduler'])
        epoch, best_epoch, best_val, best = s['epoch'], s['best_epoch'], s['best_val'], s['best']
        timings, history, elapsed, prior_peak = s['timings'], s['history'], s['elapsed'], s['peak_mb']
        random.setstate(s['python_rng']); np.random.set_state(s['numpy_rng']); torch.set_rng_state(s['torch_rng'])
        torch.cuda.set_rng_state_all(s['cuda_rng']); generator.set_state(s['shuffle_rng'])
    torch.cuda.reset_peak_memory_stats()
    start = time.time()

    def checkpoint():
        atomic_torch(dict(model=model.state_dict(), opt=opt.state_dict(), scheduler=scheduler.state_dict(),
                          epoch=epoch, best_epoch=best_epoch, best_val=best_val, best=best,
                          timings=timings, history=history, elapsed=elapsed+time.time()-start,
                          peak_mb=max(prior_peak, torch.cuda.max_memory_allocated()/2**20),
                          python_rng=random.getstate(), numpy_rng=np.random.get_state(), torch_rng=torch.get_rng_state(),
                          cuda_rng=torch.cuda.get_rng_state_all(), shuffle_rng=generator.get_state()), cp)

    while epoch < (2 if args.smoke else 500):
        if epoch - best_epoch >= 100 or (opt.param_groups[0]['lr'] <= 1e-5+1e-12 and epoch-best_epoch >= 40): break
        if time.time() >= args.deadline - 60:
            checkpoint(); return None
        epoch += 1
        torch.cuda.synchronize(); t0 = time.perf_counter()
        model.train(); total = torch.zeros((), device='cuda'); count = 0
        for batch in loader:
            batch = batch.to('cuda', non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = (model(batch) - batch.y).abs().mean()
            if not torch.isfinite(loss): raise FloatingPointError('nonfinite training loss')
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 10.); opt.step()
            total += loss.detach() * batch.num_graphs; count += batch.num_graphs
        torch.cuda.synchronize(); timings.append(time.perf_counter()-t0)
        val = evaluate(model, eval_batches[0])
        if not math.isfinite(val): raise FloatingPointError('nonfinite validation loss')
        scheduler.step(val)
        if val < best_val:
            best_val, best_epoch = val, epoch
            best = {k: v.detach().cpu().clone() for k,v in model.state_dict().items()}
        if epoch == 1 or epoch % 10 == 0:
            history.append(dict(epoch=epoch, train=float(total)/count, val=val, lr=opt.param_groups[0]['lr']))
            checkpoint()
            save_json(args.out / 'progress.json', dict(model=mode, seed=seed, epoch=epoch,
                       best_val=best_val, seconds_per_epoch=float(np.mean(timings[1:] or timings)), updated=time.time()))
            print(f'{mode}/{seed} epoch={epoch} train={float(total)/count:.5f} val={val:.5f}', flush=True)
    checkpoint()
    model.load_state_dict(best)
    score = evaluate(model, eval_batches[1])
    return dict(model=mode, seed=seed, test_score=score, val_score=best_val, best_epoch=best_epoch,
                epochs_run=epoch, parameters=sum(p.numel() for p in model.parameters()), hidden=budget_width(mode),
                seconds_per_epoch=float(np.mean(timings[1:] or timings)), runtime_seconds=elapsed+time.time()-start,
                peak_gpu_mb=max(prior_peak, torch.cuda.max_memory_allocated()/2**20), history=history)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--deadline', type=float, required=True); ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args(); args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    parts = dataset(args.out, args.smoke)
    print('DATA READY', list(map(len, parts)), flush=True)
    eval_batches = [[b.to('cuda') for b in DataLoader(part, batch_size=256)] for part in parts[1:]]
    path = args.out / 'zinc.json'
    payload = json.loads(path.read_text()) if path.exists() else dict(runs={}, failures={})
    payload['config'] = dict(seeds=[62] if args.smoke else list(range(62,72)), models=list(MODES),
                            epochs=2 if args.smoke else 500, batch_size=128, lr=.001, cond_lr_mult=10.,
                            dropout=0., weight_decay=0., layers=6, max_params=500000,
                            feature_manifest='data_manifest.json', torch=torch.__version__)
    save_json(path, payload)
    for seed in payload['config']['seeds']:
        for mode in MODES:
            key = f'{mode}/seed{seed}'
            if key in payload['runs']: continue
            if time.time() >= args.deadline-60: return
            try:
                result = train(mode, seed, parts, eval_batches, args)
                if result is None:
                    payload['interrupted'] = key; save_json(path, payload); return
                payload['runs'][key] = result
                payload['failures'].pop(key, None); payload.pop('interrupted', None)
                print(f'DONE {key} test={result["test_score"]:.6f}', flush=True)
            except Exception as error:
                payload['failures'][key] = f'{type(error).__name__}: {error}'
                save_json(path, payload)
                print(f'FAILED {key}: {error}', flush=True)
                if 'CUDA' in str(error): raise
            save_json(path, payload)
            from summarize_v12 import summarize
            summarize(args.out)


if __name__ == '__main__': main()
