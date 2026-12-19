"""Run or resume the V14 validation pilot using the repository environment."""
import argparse
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
PYTHON = ROOT / '.venv' / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
if PYTHON.exists() and Path(sys.prefix).resolve() != PYTHON.parent.parent.resolve():
    sys.exit(subprocess.call([str(PYTHON), str(Path(__file__).resolve()), *sys.argv[1:]], cwd=ROOT))
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np
import torch
from torch_geometric.datasets import ZINC
from torch_geometric.loader import DataLoader
from scgnn.sparse_grit import SparseGrit, prepare
from scgnn.utils import save_json
from run_v13 import atomic_torch_save, evaluate, lr_lambda, rng_state, set_rng_state

METHODS = ('resistance', 'random', 'spd', 'rrwp')
PLAN = [('full', 100)] + [(method, pct) for pct in (25, 10, 50) for method in METHODS]


def train(out, parts, seed, method, pct, epochs):
    name = f'{method}_{pct}_seed{seed}'
    checkpoint = out / 'checkpoints' / (name + '.pt')
    start = time.perf_counter()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    train_data, val_data = [
        [prepare(g, method, pct, seed, split * 100000 + i) for i, g in enumerate(graphs)]
        for split, graphs in enumerate(parts)
    ]
    prep = time.perf_counter() - start
    kept = sum(g.num_edges for graphs in (train_data, val_data) for g in graphs)
    possible = sum(g.num_nodes**2 for graphs in parts for g in graphs)
    gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_data, batch_size=32, shuffle=True, generator=gen)
    val_loader = DataLoader(val_data, batch_size=128)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = SparseGrit().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda ep: lr_lambda(ep, 2, epochs))
    history, prior_time, peak = [], 0., 0.
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location='cpu', weights_only=False)
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        set_rng_state(state['rng'], gen)
        history, prior_time, peak = state['history'], state['time'], state['peak']
        prep += state['prep']
        del state
    print(f'{name} prepared in {prep:.2f}s, density {kept/possible:.3f}, starting after epoch {len(history)}', flush=True)
    for epoch in range(len(history)+1, epochs+1):
        torch.cuda.synchronize()
        tick = time.perf_counter()
        model.train()
        total = torch.zeros((), device='cuda')
        for batch in train_loader:
            batch = batch.to('cuda')
            optimizer.zero_grad(set_to_none=True)
            loss = (model(batch) - batch.y.view(-1)).abs().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError(f'{name} nonfinite loss at epoch {epoch}')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            total += loss.detach() * batch.num_graphs
        scheduler.step()
        torch.cuda.synchronize()
        end_train = time.perf_counter()
        val = evaluate(model, val_loader, 'cuda')
        torch.cuda.synchronize()
        inference = time.perf_counter() - end_train
        if not np.isfinite(val):
            raise FloatingPointError(f'{name} nonfinite validation MAE')
        history.append(dict(epoch=epoch, train=float(total)/len(train_data), val=val,
                            train_s=end_train-tick, inference_s=inference))
        peak = max(peak, torch.cuda.max_memory_allocated()/2**20)
        atomic_torch_save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                               scheduler=scheduler.state_dict(), rng=rng_state(gen), history=history,
                               time=prior_time+time.perf_counter()-start, prep=prep, peak=peak), checkpoint)
        save_json(out/'progress.json', dict(run=name, **history[-1], updated=time.time()))
        print(f'{name} epoch {epoch} val {val:.5f} train time {end_train-tick:.2f}s', flush=True)
    best = min(history, key=lambda row: row['val'])
    timed = history[1:] or history
    return dict(seed=seed, method=method, percent=pct, density=kept/possible,
                kept_pairs=kept, possible_pairs=possible, parameters=sum(p.numel() for p in model.parameters()),
                best_epoch=best['epoch'], val_mae=best['val'], prep_s=prep, peak_mib=peak,
                train_s=float(np.mean([r['train_s'] for r in timed])),
                inference_s=float(np.mean([r['inference_s'] for r in timed])),
                total_s=prior_time+time.perf_counter()-start, history=history)


def summarize(out, records):
    lines = ['# V14 ZINC validation pilot', '', 'Lower validation MAE is better. Times in seconds. Peak allocated memory in MiB.',
             '', '| Method | Target | Seeds | Actual | MAE | Prep | Train/epoch | Validation/pass | Total | Peak |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    averages = {}
    for method, pct in PLAN:
        rows = [r for r in records if r['method']==method and r['percent']==pct]
        if not rows:
            lines.append(f'| {method} | {pct}% | 0 | | | | | | | |')
            continue
        avg = {k:float(np.mean([r[k] for r in rows])) for k in
               ('density','val_mae','prep_s','train_s','inference_s','total_s','peak_mib')}
        if len(rows)==2:
            averages[method,pct] = avg
        lines.append(f'| {method} | {pct}% | {len(rows)} | {avg["density"]:.1%} | {avg["val_mae"]:.5f} | '
                     f'{avg["prep_s"]:.2f} | {avg["train_s"]:.2f} | {avg["inference_s"]:.3f} | '
                     f'{avg["total_s"]:.1f} | {avg["peak_mib"]:.0f} |')
    verdict = 'Pending both seeds'
    if all(key in averages for key in PLAN[:5]):
        full, rd = averages['full',100], averages['resistance',25]
        passed = (rd['val_mae'] <= 1.05*full['val_mae'] and rd['total_s'] <= .8*full['total_s']
                  and all(rd['val_mae'] < averages[m,25]['val_mae'] for m in METHODS[1:]))
        verdict = 'Passed' if passed else 'Failed'
    lines += ['', f'25% screen — {verdict}.', '', 'Per-seed validation histories are in runs/*.json.']
    tmp = out/'SUMMARY.md.tmp'
    tmp.write_text('\n'.join(lines)+'\n', encoding='utf-8')
    tmp.replace(out/'SUMMARY.md')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    torch.set_num_threads(4)
    out = ROOT/'results_v14'
    if args.smoke:
        out = out/'smoke'
    out.mkdir(parents=True, exist_ok=True)
    root = str(ROOT/'data/real_v8/zinc')
    train_set = ZINC(root, subset=True, split='train')
    val_set = ZINC(root, subset=True, split='val')
    indices = np.random.default_rng(14).choice(len(train_set),2500,replace=False)
    if args.smoke:
        indices = indices[:64]
    parts = ([train_set[int(i)] for i in indices], [val_set[i] for i in range(32 if args.smoke else len(val_set))])
    seeds = [14] if args.smoke else [14,15]
    epochs = 2 if args.smoke else 40
    save_json(out/'config.json', dict(train_indices=indices.tolist(), validation_size=len(parts[1]),
              seeds=seeds, epochs=epochs, plan=PLAN, gpu=torch.cuda.get_device_name(), torch=torch.__version__))
    records = [json.loads(p.read_text()) for p in (out/'runs').glob('*.json')]
    summarize(out, records)
    status = dict(pid=os.getpid(), planned=len(seeds)*len(PLAN), completed=len(records), state='running')
    for seed in seeds:
        for method, pct in PLAN:
            name = f'{method}_{pct}_seed{seed}'
            path = out/'runs'/f'{name}.json'
            if path.exists():
                continue
            status['current'] = name
            save_json(out/'driver_status.json', status)
            try:
                result = train(out, parts, seed, method, pct, epochs)
            except Exception as error:
                status.update(state='failed', error=str(error))
                save_json(out/'driver_status.json', status)
                raise
            save_json(path, result)
            records.append(result)
            status['completed'] = len(records)
            summarize(out, records)
    status.update(state='finished', current=None)
    save_json(out/'driver_status.json', status)


if __name__ == '__main__':
    main()
