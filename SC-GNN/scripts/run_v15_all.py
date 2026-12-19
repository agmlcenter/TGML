"""Run or resume V15. See results_v15/README.md."""
import os
import sys
from pathlib import Path
venv = Path(__file__).resolve().parents[1] / '.venv/Scripts/python.exe'
if venv.exists() and Path(sys.executable).resolve() != venv.resolve():
    os.execv(str(venv), [str(venv), '-u', *sys.argv])

import argparse
import json
import random
import time
from peptide_v15 import MODES, batches, model_for, torch, np
from prepare_v15 import prepare, ROOT, SHA, atomic_torch_save
from run_v13 import rng_state, set_rng_state
from scipy.stats import rankdata, t
from itertools import product


def write(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', encoding='utf8') as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def summary(root, seeds):
    rows = {}
    for mode in MODES:
        rows[mode] = {s: json.loads(p.read_text())['test_mae'] for s in seeds
                      if (p := root / 'runs' / f'{mode}_{s}.json').exists()}
    lines = ['# Peptides-struct · test MAE', '', 'Lower is better. Secondary p-values wait for all controls.',
             '', '|Model|Seeds|Mean|SD|95% CI half-width|p vs RD|Holm secondary|',
             '|---|---:|---:|---:|---:|---:|---:|']
    pvals = {}
    for m, r in rows.items():
        if m != 'rd' and len(r) == len(rows['rd']) == 10:
            d = [r[s] - rows['rd'][s] for s in seeds]
            nz = np.array([x for x in d if x])
            ranks = rankdata(abs(nz))
            observed = abs(np.sign(nz) @ ranks)
            pvals[m] = sum(abs(np.dot(signs, ranks)) >= observed
                           for signs in product([-1, 1], repeat=len(nz))) / 2**len(nz)
    adjusted = {}
    if len(pvals) == len(MODES)-1:
        prev = 0
        for i, m in enumerate(sorted(set(pvals)-{'spd'}, key=pvals.get)):
            prev = min(1, max(prev, (len(MODES)-2-i)*pvals[m]))
            adjusted[m] = prev
    for m, r in rows.items():
        v = list(r.values())
        n = len(v)
        if n:
            sd = np.std(v, ddof=1) if n > 1 else float('nan')
            ci = t.ppf(.975, n-1)*sd/np.sqrt(n) if n > 1 else float('nan')
            lines.append(f'|{m}|{n}|{np.mean(v):.6f}|{sd:.6f}|{ci:.6f}|{pvals.get(m,"-")}|{adjusted.get(m,"-")}|')
    tmp = root / 'SUMMARY.tmp'
    tmp.write_text('\n'.join(lines)+'\n', encoding='utf8')
    tmp.replace(root/'SUMMARY.md')


def run_pass(model, groups, opt=None, order=None):
    model.train(opt is not None)
    total = torch.zeros((), device='cuda')
    count = 0
    with torch.set_grad_enabled(opt is not None):
        for i in order if order is not None else range(len(groups)):
            b = groups[i]
            if hasattr(b, 'dist'):
                host = b.dist
                b.dist = host.to('cuda', non_blocking=True)
            if opt:
                opt.zero_grad(set_to_none=True)
            pred = model(b)
            assert pred.shape == b.y.shape
            loss = (pred - b.y).abs().mean()
            if opt:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                opt.step()
            total += loss.detach() * b.num_graphs
            count += b.num_graphs
            if hasattr(b, 'dist'):
                b.dist = host
    result = total.item()/count
    if not np.isfinite(result):
        raise ValueError('Non-finite MAE')
    return result


def fit(root, data, mode, seed, smoke, interrupt, *, factory=model_for, dataset_sha=SHA,
        run_pass=run_pass, metric='mae', maximize=False):
    name = f'{mode}_{seed}'
    path = root/'checkpoints'/f'{name}.pt'
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = factory(mode).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='max' if maximize else 'min',
                                                       patience=6, factor=.5, threshold=0.)
    torch.manual_seed(seed)
    hist, best, weights, epoch_best, peak = [], np.inf, None, 0, 0
    if maximize:
        best = -np.inf
    if path.exists():
        ck = torch.load(path, map_location='cpu', weights_only=False)
        model.load_state_dict(ck['model'])
        opt.load_state_dict(ck['optimizer'])
        sched.load_state_dict(ck['scheduler'])
        set_rng_state(ck['rng'], gen)
        hist, best, weights, epoch_best, peak = (ck[k] for k in ('history','best','weights','epoch_best','peak'))
        print('restored', name, len(hist), flush=True)
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(len(hist)+1, 3 if smoke else 121):
        if len(hist)-epoch_best >= 20:
            break
        if (root/'PAUSE').exists():
            return False
        torch.cuda.synchronize()
        start = time.perf_counter()
        train = run_pass(model, data['train'], opt, torch.randperm(len(data['train']), generator=gen).tolist())
        torch.cuda.synchronize()
        mid = time.perf_counter()
        val = run_pass(model, data['val'])
        torch.cuda.synchronize()
        end = time.perf_counter()
        sched.step(val)
        if (val > best if maximize else val < best):
            best, epoch_best = val, epoch
            weights = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        peak = max(peak, torch.cuda.max_memory_allocated()/2**20)
        hist.append(dict(epoch=epoch, train=train, val=val, train_s=mid-start, val_s=end-mid))
        atomic_torch_save(dict(model=model.state_dict(), optimizer=opt.state_dict(),
                               scheduler=sched.state_dict(), rng=rng_state(gen), history=hist,
                               best=best, weights=weights, epoch_best=epoch_best, peak=peak), path)
        write(root/'progress.json', dict(run=name, best=best, **hist[-1]))
        print(name, epoch, 'val', round(val,6), 'sec', round(end-start,2), flush=True)
        if interrupt:
            return False
    model.load_state_dict(weights)
    torch.cuda.synchronize()
    started = time.perf_counter()
    test = run_pass(model, data['val' if smoke else 'test'])
    torch.cuda.synchronize()
    write(root/'runs'/f'{name}.json', dict(mode=mode, seed=seed, smoke=smoke, sha256=dataset_sha,
          inference_s=time.perf_counter()-started,
          history=hist, best_epoch=epoch_best, peak_mib=peak,
          **{f'val_{metric}': best, f'test_{metric}': test},
          parameters=sum(p.numel() for p in model.parameters())))
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--interrupt', action='store_true')
    args = parser.parse_args()
    if args.interrupt and not args.smoke:
        parser.error('interrupt is for smoke testing only')
    root = ROOT/'results_v15'
    if args.smoke:
        root = root/'smoke'
    root.mkdir(exist_ok=True)
    lock = (root/'driver.lock').open('a+b')
    if os.name == 'nt':
        import msvcrt
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    seeds = [42] if args.smoke else range(42,52)
    queue = [(m,s) for group in (MODES[:2], MODES[2:-1], MODES[-1:]) for s in seeds for m in group]
    def status(state, current=None):
        write(root/'driver_status.json', dict(state=state, current=current, pid=os.getpid(),
              completed=sum((root/'runs'/f'{m}_{s}.json').exists() for m,s in queue), planned=len(queue)))
    current = None
    try:
        if (root/'PAUSE').exists():
            return status('paused')
        status('preparing')
        prepare()
        data = None
        gd = None
        for mode, seed in queue:
            if (root/'runs'/f'{mode}_{seed}.json').exists():
                continue
            current = f'{mode}_{seed}'
            if (root/'PAUSE').exists():
                return status('paused', current)
            status('running', current)
            if gd != (mode == 'gd_adapted'):
                data = None
                gd = mode == 'gd_adapted'
                data = batches(args.smoke, gd)
            if not fit(root, data, mode, seed, args.smoke, args.interrupt):
                return status('paused', current)
            summary(root, seeds)
        summary(root, seeds)
        status('finished')
    except BaseException:
        status('failed', current)
        raise


if __name__ == '__main__':
    main()
