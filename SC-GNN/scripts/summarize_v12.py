"""All completed V12 runs, with explicit missingness and planned comparisons."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from summarize_v11 import exact_p
from summarize_v7 import ci95, holm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from scgnn.real_v12 import MODES
from scgnn.utils import save_json


def summarize(out):
    path = out / 'zinc.json'
    payload = json.loads(path.read_text()) if path.exists() else {}
    runs = payload.get('runs', {})
    seeds = payload.get('config', {}).get('seeds', list(range(62,72)))
    lines = ['# V12: ZINC results', '', 'Lower MAE is better. Validation selects checkpoints; no test-based tuning.',
             'Our GPS/GINE implementations are not exact reproductions of published optimized protocols.', '',
             '| Model | Seeds | MAE ± 95% t CI | Params | s/train epoch | Peak MB | Per-seed MAE |',
             '|---|---|---|---|---|---|---|']
    missing = []
    for mode in MODES:
        rr = [runs[f'{mode}/seed{s}'] for s in seeds if f'{mode}/seed{s}' in runs]
        missing += [f'{mode}/seed{s}' for s in seeds if f'{mode}/seed{s}' not in runs]
        if not rr:
            lines.append(f'| {mode} | 0 | pending | | | | |'); continue
        values = [r['test_score'] for r in rr]
        scores = ', '.join(f'{r["seed"]}:{r["test_score"]:.5f}' for r in rr)
        lines.append(f'| {mode} | {len(rr)} | {np.mean(values):.5f} ± {ci95(values):.5f} | {rr[0]["parameters"]} | {np.mean([r["seconds_per_epoch"] for r in rr]):.3f} | {max(r["peak_gpu_mb"] for r in rr):.0f} | {scores} |')
    stats = {}
    for family, refs in [('primary', ('spd_local','rd')), ('secondary', ('gine_rwse','gps_rwse'))]:
        rows, ps = [], []
        for ref in refs:
            paired = [s for s in seeds if f'rd_local/seed{s}' in runs and f'{ref}/seed{s}' in runs]
            x = [runs[f'rd_local/seed{s}']['test_score'] for s in paired]
            y = [runs[f'{ref}/seed{s}']['test_score'] for s in paired]
            complete = len(paired) == 10
            p = exact_p(x, y) if complete else None
            rows.append(dict(reference=ref, seeds=paired, mean_diff=float(np.mean(x)-np.mean(y)) if paired else None,
                             p=p, complete=complete))
            ps.append(p if complete else 1.)
        for row,q in zip(rows,holm(ps)):
            row['holm'] = q if row['complete'] else None
            row['win'] = row['complete'] and row['mean_diff'] < 0 and q < .05
        stats[family] = rows
        lines += ['', f'## {family}: hybrid minus control', '', '| Control | Pairs | Difference | p | Holm p | Win |', '|---|---|---|---|---|---|']
        for row in rows:
            lines.append(f'| {row["reference"]} | {len(row["seeds"])} | {row["mean_diff"]} | {row["p"]} | {row["holm"]} | {row["win"]} |')
    lines += ['', f'Completed {len(runs)}/{len(seeds)*len(MODES)}. Missing: {len(missing)}.',
              f'Failures: {payload.get("failures", {})}', '',
              'Historical context only: GPS 0.070±0.004; GRIT 0.059±0.002 (published mean±SD, not CIs).',
              'Source: https://proceedings.mlr.press/v202/ma23c/ma23c.pdf',
              'These are not paired comparisons or a claim about the current state of the art.']
    save_json(out/'missing.json', missing); save_json(out/'stats.json', stats)
    tmp = out/'SUMMARY.md.tmp'; tmp.write_text('\n'.join(lines)+'\n', encoding='utf-8'); tmp.replace(out/'SUMMARY.md')


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--dir', type=Path, default=ROOT/'results_v12')
    summarize(p.parse_args().dir)
