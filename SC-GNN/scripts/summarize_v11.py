"""Summarize complete V11 seeds; preserve full planned families when incomplete."""
import argparse
import itertools
import json
import sys
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from summarize_v7 import ci95, holm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from scgnn.pair_resistance_v11 import MODES
TASKS = ('cycle3', 'cycle4', 'cycle6', 'clique4')


def exact_p(a, b):
    d = np.asarray(a) - np.asarray(b)
    d = d[d != 0]
    if not len(d): return 1.0
    ranks = rankdata(np.abs(d))
    observed = abs(np.dot(np.sign(d), ranks))
    null = np.abs(np.asarray(list(itertools.product((-1, 1), repeat=len(d)))) @ ranks)
    return float(np.mean(null >= observed - 1e-12))


def summarize(out):
    data = {}
    lines = ['# V11 results', '', 'Lower normalized MAE is better. Fresh seeds 52--61; fixed V10 splits.',
             'Incomplete comparisons are not significance claims. See PREREGISTRATION.md.', '']
    missing = []
    for task in TASKS:
        path = out / f'{task}.json'
        payload = json.loads(path.read_text()) if path.exists() else {}
        runs = payload.get('runs', {}); data[task] = runs
        lines += [f'## {task}', '', '| Model | n/10 | Mean ± 95% t CI | Params (inactive) | s/epoch | Peak MB | Per-seed test scores |',
                  '|---|---|---|---|---|---|---|']
        for mode in MODES:
            rr = [runs[f'{mode}/seed{s}'] for s in range(52, 62) if f'{mode}/seed{s}' in runs]
            missing += [f'{task}/{mode}/seed{s}' for s in range(52, 62) if f'{mode}/seed{s}' not in runs]
            if not rr:
                lines.append(f'| {mode} | 0 | pending | | | | |'); continue
            vals = [r['test_score'] for r in rr]
            scores = ', '.join(f'{r["seed"]}: {r["test_score"]:.5f}' for r in rr)
            lines.append(f'| {mode} | {len(rr)} | {np.mean(vals):.6f} ± {ci95(vals):.6f} | {rr[0]["parameters"]} ({rr[0]["inactive_parameters"]}) | {np.mean([r["seconds_per_epoch"] for r in rr]):.3f} | {max(r["peak_gpu_mb"] for r in rr):.0f} | {scores} |')
        if payload.get('failures'): lines += ['', f'Failures: {payload["failures"]}']
    families = dict(H1=[(t, 'rd_learned', b) for t in TASKS[:2] for b in ('rd', 'rd_local')],
                    H2=[(t, 'rd', b) for t in TASKS for b in ('rd_pair_only', 'rd_node_only')],
                    H3=[(t, 'rd_learned', 'rd') for t in TASKS[2:]])
    stats = {}
    for family, comparisons in families.items():
        rows, ps = [], []
        for task, a, b in comparisons:
            runs = data[task]
            seeds = [s for s in range(52, 62) if f'{a}/seed{s}' in runs and f'{b}/seed{s}' in runs]
            x = [runs[f'{a}/seed{s}']['test_score'] for s in seeds]
            y = [runs[f'{b}/seed{s}']['test_score'] for s in seeds]
            p = exact_p(x, y) if len(seeds) == 10 else 1.0
            ps.append(p)
            rows.append(dict(task=task, a=a, b=b, n=len(seeds), diff=float(np.mean(x)-np.mean(y)) if seeds else None,
                             p=p if len(seeds) == 10 else None))
        lines += ['', f'## {family}', '', '| Task | Comparison | n | Mean difference | Exact p | Holm p |', '|---|---|---|---|---|---|']
        for row, q in zip(rows, holm(ps)):
            row['holm'] = q if row['n'] == 10 else None
            lines.append(f'| {row["task"]} | {row["a"]} − {row["b"]} | {row["n"]} | {row["diff"]} | {row["p"]} | {row["holm"]} |')
        stats[family] = rows
    lines += ['', f'Completed: {240-len(missing)}/240. Missing/unfinished runs are listed in missing.json.']
    for name, value in [('missing.json', missing), ('stats.json', stats)]:
        tmp = out / (name + '.tmp'); tmp.write_text(json.dumps(value, indent=2)); tmp.replace(out / name)
    (out / 'SUMMARY.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--dir', type=Path, default=ROOT / 'results_v11')
    summarize(p.parse_args().dir)
