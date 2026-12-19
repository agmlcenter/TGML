"""Auto-select the project environment, run V12 with a 23h watchdog."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
PY = ROOT/'.venv'/('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
if Path(sys.prefix).resolve() != PY.parent.parent.resolve():
    sys.exit(subprocess.call([str(PY), str(Path(__file__).resolve()), *sys.argv[1:]], cwd=ROOT))
sys.path.insert(0, str(ROOT/'src'))
from scgnn.utils import save_json


def main():
    p = argparse.ArgumentParser(); p.add_argument('--smoke', action='store_true')
    p.add_argument('--resume-remaining-budget', action='store_true',
                   help='Explicitly exclude downtime since the last saved progress from the deadline.')
    args=p.parse_args()
    out = ROOT/'results_v12'
    if args.smoke: out=out/'smoke'
    out.mkdir(parents=True, exist_ok=True)
    import torch
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required')
    path=out/'driver_status.json'
    state=json.loads(path.read_text()) if path.exists() else dict(started=time.time())
    deadline=state.get('deadline', state['started']+(600 if args.smoke else 23*3600))
    if args.resume_remaining_budget:
        progress=json.loads((out/'progress.json').read_text())
        last_saved=float(progress['updated'])
        remaining=max(0.,deadline-last_saved)
        if remaining <= 0: raise RuntimeError('No saved budget remains')
        now=time.time()
        state.setdefault('resumptions',[]).append(dict(resumed_at=now, last_saved=last_saved,
            previous_deadline=deadline, remaining_seconds=remaining,
            reason='User requested continuation after power outage; exclude downtime'))
        deadline=now+remaining
    state.update(state='running', pid=os.getpid(), deadline=deadline, gpu=torch.cuda.get_device_name(0))
    save_json(path,state)
    sources=['results_v12/PREREGISTRATION.md','scripts/run_v12.py','scripts/run_v12_all.py','scripts/summarize_v12.py','src/scgnn/real_v12.py']
    manifest=out/'source_manifest.json'
    if manifest.exists(): manifest=out/'source_manifest_resume.json'
    save_json(manifest,{s:hashlib.sha256((ROOT/s).read_bytes()).hexdigest() for s in sources})
    env=dict(os.environ,PYTHONPATH=str(ROOT/'src'),PYTHONUNBUFFERED='1',PYTHONIOENCODING='utf-8',PYTHONWARNINGS='ignore',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4')
    code=124
    if time.time()<deadline:
        cmd=[str(PY),'-u','scripts/run_v12.py','--out',str(out),'--deadline',str(deadline)]
        if args.smoke: cmd+=['--smoke']
        with (out/'training.log').open('a',encoding='utf-8') as log:
            child=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
            state['worker_pid']=child.pid;save_json(path,state)
            try: code=child.wait(timeout=max(1,deadline-time.time()))
            except subprocess.TimeoutExpired:
                child.kill();child.wait();code=124
    result=json.loads((out/'zinc.json').read_text()) if (out/'zinc.json').exists() else {}
    count=len(result.get('runs',{}));expected=5 if args.smoke else 50
    state.update(state='finished' if count==expected else 'finished_incomplete',completed=count,expected=expected,exit_code=code,finished=time.time())
    save_json(path,state)
    subprocess.run([str(PY),'scripts/summarize_v12.py','--dir',str(out)],cwd=ROOT,env=env,timeout=120,check=True)
    print(json.dumps(state,indent=2),flush=True)


if __name__=='__main__': main()
