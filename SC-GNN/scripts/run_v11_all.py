"""Run focused V11 within 23 hours, with independent watchdog and atomic status."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
PY = ROOT / '.venv' / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
if Path(sys.prefix).resolve() != PY.parent.parent.resolve():
    sys.exit(subprocess.call([str(PY), str(Path(__file__).resolve()), *sys.argv[1:]], cwd=ROOT))
sys.path.insert(0, str(ROOT / 'src'))
from scgnn.utils import save_json


def main():
    p = argparse.ArgumentParser(); p.add_argument('--smoke', action='store_true')
    args = p.parse_args()
    out = ROOT / 'results_v11'
    if args.smoke: out = out / 'smoke'
    (out / 'logs').mkdir(parents=True, exist_ok=True)
    import torch
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required')
    env = dict(os.environ, PYTHONPATH=str(ROOT / 'src'), SCGNN_SAFE_INVERSE='1', PYTHONUNBUFFERED='1',
               PYTHONIOENCODING='utf-8', PYTHONWARNINGS='ignore', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4')
    status_path = out / 'driver_status.json'
    status = json.loads(status_path.read_text()) if status_path.exists() else dict(started=time.time(), stages={})
    deadline = status['started'] + (600 if args.smoke else 23 * 3600)
    status.update(deadline=deadline, state='running', pid=os.getpid(), gpu=torch.cuda.get_device_name(0))
    save_json(status_path, status)
    for task in ('cycle3', 'cycle4', 'cycle6', 'clique4'):
        if args.smoke and task != 'cycle3': continue
        if status['stages'].get(task, {}).get('state') == 'done': continue
        if time.time() >= deadline: break
        end = min(deadline, time.time() + (500 if args.smoke else 5.5 * 3600))
        cmd = [str(PY), '-u', 'scripts/run_v11.py', '--task', task, '--output', str(out / f'{task}.json'), '--deadline', str(end)]
        if args.smoke: cmd += ['--epochs', '2', '--max-train', '64', '--seeds', '52']
        status['stages'][task] = dict(state='running', started=time.time(), deadline=end)
        save_json(status_path, status)
        print(f'START {task}, cutoff {time.ctime(end)}', flush=True)
        with (out / 'logs' / f'{task}.log').open('a', encoding='utf-8') as log:
            child = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            try:
                code = child.wait(timeout=max(1, end - time.time()))
            except subprocess.TimeoutExpired:
                child.kill(); child.wait(); code = 124
        result_path = out / f'{task}.json'
        result = json.loads(result_path.read_text()) if result_path.exists() else {}
        count = len(result.get('runs', {})); expected = 6 if args.smoke else 60
        status['stages'][task].update(state='done' if count == expected else 'incomplete', exit_code=code,
                                     finished=time.time(), completed=count, expected=expected)
        save_json(status_path, status)
        subprocess.run([str(PY), 'scripts/summarize_v11.py', '--dir', str(out)], cwd=ROOT, env=env, timeout=120, check=True)
    status.update(state='finished' if all(status['stages'].get(t, {}).get('state') == 'done' for t in
                                       (('cycle3',) if args.smoke else ('cycle3','cycle4','cycle6','clique4'))) else 'finished_incomplete',
                  finished=time.time())
    save_json(status_path, status)
    print(status['state'], flush=True)


if __name__ == '__main__': main()
