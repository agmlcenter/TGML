"""Resume V16 on the project CUDA environment."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = os.environ['MKL_NUM_THREADS'] = '1'
from run_v15_all import fit, write, torch, ROOT, model_for, SHA, atomic_torch_save
from peptide_v15 import batches
from scgnn.count_data import load_zinc
from scgnn.pair_resistance import PairGNN
from torch_geometric.data import Batch
from pathlib import Path
import sys
import statistics
import time

OUT = ROOT / 'results_v16'
CACHE = ROOT / 'data/v16'
MODES = ('spd','exact','jl32','jl64')
SEEDS = range(42,52)


def factory(task, mode):
    kind = 'spd' if mode == 'spd' else 'rd'
    if task == 'peptides':
        return model_for(kind)
    return PairGNN(kind, hidden=128, layers=6, level='graph', atom_types=28, bond_types=3, dropout=.1)


def load(task):
    if task == 'peptides':
        return batches()
    path = CACHE/'zinc.pt'
    if not path.exists():
        parts = load_zinc(ROOT/'data/real_v8')
        assert list(map(len,parts)) == [10000,1000,1000]
        data = {s:[Batch.from_data_list(rows[i:i+128]) for i in range(0,len(rows),128)]
                for s,rows in zip(('train','val','test'),parts)}
        atomic_torch_save(data, path)
    else:
        data = torch.load(path, weights_only=False)
    return {s:[b.cuda() for b in rows] for s,rows in data.items()}


def report():
    import json
    lines = ['# V16 running results', '', '|Dataset|Mode|Seeds|Mean MAE|SD|Train s/epoch|Test s/pass|Peak MiB|',
             '|---|---|---:|---:|---:|---:|---:|---:|']
    for task in ('zinc','peptides'):
        for mode in MODES:
            rows = [json.loads(p.read_text()) for p in (OUT/'runs').glob(f'{task}_{mode}_*.json')]
            if rows:
                scores = [r['test_mae'] for r in rows]
                sd = statistics.stdev(scores) if len(rows)>1 else float('nan')
                train = statistics.mean(statistics.mean(e['train_s'] for e in r['history'][1:]) for r in rows)
                test = statistics.mean(r['inference_s'] for r in rows)
                peak = max(r['peak_mib'] for r in rows)
                lines.append(f'|{task}|{mode}|{len(rows)}|{statistics.mean(scores):.6f}|{sd:.6f}|{train:.3f}|{test:.3f}|{peak:.0f}|')
    tmp = OUT/'SUMMARY.tmp'
    tmp.write_text('\n'.join(lines)+'\n')
    tmp.replace(OUT/'SUMMARY.md')


def main():
    OUT.mkdir(exist_ok=True)
    CACHE.mkdir(parents=True,exist_ok=True)
    lock = (OUT/'driver.lock').open('a+b')
    lock.seek(0)
    if os.name == 'nt':
        import msvcrt
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    else:
        import fcntl
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
    torch.set_num_threads(1)
    current = None
    def status(state):
        write(OUT/'driver_status.json',dict(state=state,current=current,pid=os.getpid(),
              completed=len(list((OUT/'runs').glob('*.json'))),planned=80))
    try:
        for task in ('zinc','peptides'):
            data = None
            for mode in MODES:
                name = task+'_'+mode
                pending = [s for s in SEEDS if not (OUT/'runs'/f'{name}_{s}.json').exists()]
                if not pending:
                    continue
                current = name
                if (OUT/'PAUSE').exists():
                    return status('paused')
                status('preparing')
                print('Preparing',name,flush=True)
                if data is None:
                    data = load(task)
                if mode.startswith('jl'):
                    from jl_v16 import encode
                    if not encode(task, data, int(mode[2:]), CACHE, OUT):
                        return status('paused')
                for seed in pending:
                    current = f'{name}_{seed}'
                    status('running')
                    if not fit(OUT,data,name,seed,False,False,
                               factory=lambda _:factory(task,mode),dataset_sha=SHA if task=='peptides' else None):
                        return status('paused')
                    report()
            data = None
        current = 'profiling'
        status('profiling')
        from jl_v16 import profile
        if not profile(load, factory, CACHE, OUT):
            return status('paused')
        current = None
        status('finished')
    except BaseException:
        status('failed')
        raise


if __name__ == '__main__':
    main()
