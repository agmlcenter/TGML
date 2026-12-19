"""Checkpointed V11 worker; invoked by run_v11_all.py."""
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
sys.path.insert(0, str(ROOT / 'src'))
from scgnn.count_data import load_counting
from scgnn.pair_resistance_v11 import MODES, paired_model
from scgnn.utils import save_json, seed_everything
from run_v10 import CONFIG, MIN_LR, optimiser


def atomic_torch(value, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    torch.save(value, tmp)
    os.replace(tmp, path)


@torch.no_grad()
def evaluate(model, loader, device, mean, std):
    model.eval()
    total = torch.zeros((), device=device)
    count = 0
    for batch in loader:
        batch = batch.to(device, non_blocking=True)
        total += (model(batch) - (batch.y - mean) / std).abs().sum()
        count += batch.y.numel()
    return float(total) / max(count, 1)


def train(mode, seed, parts, mean, std, args):
    cfg = CONFIG['count']
    device = torch.device(args.device)
    seed_everything(seed)
    model = paired_model(mode, seed, hidden=64, layers=5, bond_types=1).to(device)
    opt = optimiser(model, cfg['lr'], 10.0)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=.9, patience=10, min_lr=MIN_LR)
    generator = torch.Generator().manual_seed(seed)
    loaders = [DataLoader(p, batch_size=256 if i == 0 else 1024, shuffle=i == 0,
                         generator=generator if i == 0 else None, pin_memory=device.type == 'cuda')
               for i, p in enumerate(parts)]
    cp = args.output.parent / 'checkpoints' / args.task / f'{mode}_{seed}.pt'
    epoch, best_epoch, best_val, best_state = 0, 0, math.inf, None
    times, history, elapsed = [], [], 0.0
    if cp.exists():
        state = torch.load(cp, map_location='cpu', weights_only=False)
        model.load_state_dict(state['model']); opt.load_state_dict(state['opt']); sched.load_state_dict(state['sched'])
        epoch, best_epoch, best_val, best_state = state['epoch'], state['best_epoch'], state['best_val'], state['best_state']
        times, history, elapsed = state['times'], state['history'], state['elapsed']
        random.setstate(state['python_rng']); np.random.set_state(state['numpy_rng'])
        torch.set_rng_state(state['torch_rng']); generator.set_state(state['shuffle_rng'])
        if device.type == 'cuda': torch.cuda.set_rng_state_all(state['cuda_rng'])
    if device.type == 'cuda': torch.cuda.reset_peak_memory_stats()
    started = time.time()

    def checkpoint():
        atomic_torch(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                          epoch=epoch, best_epoch=best_epoch, best_val=best_val, best_state=best_state,
                          times=times, history=history, elapsed=elapsed + time.time() - started,
                          python_rng=random.getstate(), numpy_rng=np.random.get_state(), torch_rng=torch.get_rng_state(),
                          shuffle_rng=generator.get_state(), cuda_rng=torch.cuda.get_rng_state_all() if device.type == 'cuda' else []), cp)

    limit = args.epochs or 1000
    while epoch < limit:
        if epoch and (epoch - best_epoch >= 150 or (opt.param_groups[0]['lr'] <= MIN_LR + 1e-12 and epoch - best_epoch >= 20)):
            break
        if time.time() >= args.deadline - 30:
            checkpoint()
            return None
        epoch += 1
        if device.type == 'cuda': torch.cuda.synchronize()
        t0 = time.perf_counter(); model.train()
        for batch in loaders[0]:
            batch = batch.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = torch.nn.functional.l1_loss(model(batch), (batch.y - mean) / std)
            if not torch.isfinite(loss): raise FloatingPointError('non-finite loss')
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0); opt.step()
        if device.type == 'cuda': torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
        val = evaluate(model, loaders[1], device, mean, std)
        if not math.isfinite(val): raise FloatingPointError('non-finite validation')
        sched.step(val)
        if val < best_val:
            best_val, best_epoch = val, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if epoch == 1 or epoch % 10 == 0:
            history.append(dict(epoch=epoch, val=val, lr=opt.param_groups[0]['lr']))
            checkpoint()
        if epoch == 1 or epoch % 100 == 0:
            print(f'{args.task} {mode}/{seed} epoch={epoch} val={val:.6f}', flush=True)
    model.load_state_dict(best_state)
    score = evaluate(model, loaders[2], device, mean, std)
    inactive = sum(p.numel() for n, p in model.named_parameters() if
                   (mode == 'rd_pair_only' and n.startswith('node_res.')) or
                   (mode == 'rd_node_only' and n.startswith('res.')) or
                   (mode == 'rd_stopgrad' and n.startswith('learned.')))
    return dict(model=mode, seed=seed, test_score=score, val_score=best_val, best_epoch=best_epoch,
                epochs_run=epoch, seconds_per_epoch=float(np.mean(times[1:] or times)),
                runtime_seconds=elapsed + time.time() - started,
                peak_gpu_mb=torch.cuda.max_memory_allocated()/2**20 if device.type == 'cuda' else 0,
                parameters=sum(p.numel() for p in model.parameters()), inactive_parameters=inactive, history=history)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--task', required=True); p.add_argument('--output', type=Path, required=True)
    p.add_argument('--seeds', default=','.join(map(str, range(52, 62))))
    p.add_argument('--models', default=','.join(MODES)); p.add_argument('--deadline', type=float, required=True)
    p.add_argument('--device', default='cuda'); p.add_argument('--epochs', type=int, default=0)
    p.add_argument('--max-train', type=int, default=0)
    args = p.parse_args()
    torch.set_num_threads(4)
    parts, mean, std = load_counting(args.task, ROOT / 'data/count_v10', max_train=args.max_train)
    payload = json.loads(args.output.read_text()) if args.output.exists() else dict(runs={}, failures={})
    payload['config'] = dict(task=args.task, target_mean=mean, target_std=std, seeds=args.seeds,
                             models=args.models, training=CONFIG['count'], epochs_override=args.epochs,
                             max_train=args.max_train, features='degree, SPD, bond, optional node L+ and pair R')
    for seed in map(int, args.seeds.split(',')):
        for mode in args.models.split(','):
            key = f'{mode}/seed{seed}'
            if key in payload['runs']: continue
            if time.time() >= args.deadline - 30: return
            try:
                result = train(mode, seed, parts, mean, std, args)
                if result is None:
                    payload['interrupted'] = key; save_json(args.output, payload); return
                payload['runs'][key] = result
                payload['failures'].pop(key, None)
                payload.pop('interrupted', None)
                print(f'DONE {args.task} {key} test={result["test_score"]:.6f}', flush=True)
            except Exception as e:
                payload['failures'][key] = f'{type(e).__name__}: {e}'
                print(f'FAILED {key}: {e}', flush=True)
                if 'CUDA' in str(e):
                    save_json(args.output, payload); raise
            save_json(args.output, payload)
    save_json(args.output, payload)


if __name__ == '__main__': main()
