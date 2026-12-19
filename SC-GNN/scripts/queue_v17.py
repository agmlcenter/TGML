"""Lightweight Windows handoff. No torch import or GPU allocation while waiting."""
import json
import math
import msvcrt
import os
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]
PREV = ROOT/'results_v16'
OUT = ROOT/'results_v17'


def status(state, detail=''):
    tmp = OUT/'driver_status.tmp'
    tmp.write_text(json.dumps(dict(state=state, detail=detail, pid=os.getpid(), updated=time.time()), indent=2))
    tmp.replace(OUT/'driver_status.json')


def ready(folder):
    state = json.loads((folder/'driver_status.json').read_text())
    if state['state'] != 'finished':
        return False
    if state['completed'] != 80 or state['planned'] != 80:
        raise ValueError('Incomplete V16 run count')
    for task in ('zinc','peptides'):
        profile = json.loads((folder/f'{task}_profile.json').read_text())
        if not profile['graphs'] or not profile['memory']:
            raise ValueError(f'Incomplete {task} profile')
        for mode in ('spd','exact','jl32','jl64'):
            for seed in range(42,52):
                name = f'{task}_{mode}'
                row = json.loads((folder/'runs'/f'{name}_{seed}.json').read_text())
                if (row['seed'] != seed or row['mode'] != name or row['smoke']
                        or not math.isfinite(row['test_mae'])):
                    raise ValueError(f'Invalid V16 result {name}_{seed}')
    return True


def main():
    OUT.mkdir(exist_ok=True)
    lock = (OUT/'driver.lock').open('a+b')
    lock.seek(0)
    try:
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError:
        return
    try:
        if (OUT/'DONE').exists():
            return status('finished')
        while True:
            if (OUT/'PAUSE').exists() or (PREV/'PAUSE').exists():
                return status('paused')
            if ready(PREV):
                break
            info = json.loads((PREV/'driver_status.json').read_text())
            status('waiting', f"V16 {info['state']} {info['completed']}/80")
            time.sleep(15)
        status('starting')
        from run_v17 import run
        if run(OUT,status):
            (OUT/'DONE').write_text('complete')
            status('finished')
        else:
            status('paused')
    except BaseException as exc:
        status('failed',str(exc))
        raise


if __name__ == '__main__':
    main()
