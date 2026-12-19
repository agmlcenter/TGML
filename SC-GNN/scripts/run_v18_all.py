"""Run/resume V18 with one GPU worker. See results_v18/README.md."""
import sys
import os
from pathlib import Path
venv = Path(__file__).resolve().parents[1]/'.venv/Scripts/python.exe'
if venv.exists() and Path(sys.executable).resolve()!=venv.resolve():
    os.execv(str(venv),[str(venv),'-u',*sys.argv])

import argparse
import json
from itertools import product
from prepare_v18 import prepare, CACHE, OUT, ROOT, SPLITS, torch, np, atomic_torch_save
from run_v15_all import fit, write, SHA
from peptide_v15 import model_for, distances, batches, WIDTH
from torch_geometric.nn import global_mean_pool
from scipy.stats import rankdata,t
from sklearn.metrics import roc_auc_score

SEEDS = range(42,52)
MOL = ('rd','spd','mpnn','rd_pair_only','rd_learned','gd_adapted')
PEP = ('rd','spd','rd_pair_only')


def make(name):
    task,mode = name.split('_',1)
    model = model_for(mode)
    if mode!='gd_adapted':
        model.pool = global_mean_pool
    if task=='mol':
        model.head[-1] = torch.nn.Linear(WIDTH,1)
    return model


def molecules(gd,smoke,root):
    data = {}
    for split,(num,_) in SPLITS.items():
        if smoke and split=='test':
            continue
        rows = []
        for start in range(0,num,1024):
            if (root/'PAUSE').exists():
                return None
            name = f'{split}_{start:05}.pt'
            group = torch.load(CACHE/name,weights_only=False)
            if gd:
                dest = CACHE/'dist'/name
                if not dest.exists():
                    atomic_torch_save([distances(b.to_data_list()) for b in group],dest)
                for b,d in zip(group,torch.load(dest,weights_only=True),strict=True):
                    b.dist = d
            rows.extend(b.cuda() for b in group)
            if smoke:
                break
        if not smoke:
            assert sum(b.num_graphs for b in rows)==num
        data['val' if split=='valid' else split] = rows
        print('loaded',split,len(rows),'batches',flush=True)
    return data


def classify(model,groups,opt=None,order=None):
    model.train(opt is not None)
    outputs,labels = [],[]
    total = torch.zeros((),device='cuda')
    count = 0
    with torch.set_grad_enabled(opt is not None):
        for i in order if order is not None else range(len(groups)):
            b = groups[i]
            if opt:
                opt.zero_grad(set_to_none=True)
            logits = model(b).reshape(-1)
            assert logits.shape==b.y.shape
            if opt:
                loss = torch.nn.functional.binary_cross_entropy_with_logits(logits,b.y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                opt.step()
                total += loss.detach()*b.num_graphs
                count += b.num_graphs
            else:
                outputs.append(logits)
                labels.append(b.y)
    score = total.item()/count if opt else float(roc_auc_score(torch.cat(labels).cpu().numpy(),
                                                               torch.cat(outputs).cpu().numpy()))
    if not np.isfinite(score):
        raise ValueError('Nonfinite score')
    return score


def paired(a,b):
    diff = a-b
    diff = diff[diff!=0]
    ranks = rankdata(abs(diff))
    obs = abs(np.sign(diff) @ ranks)
    return sum(abs(np.dot(s,ranks))>=obs for s in product([-1,1],repeat=len(diff)))/2**len(diff)


def holm(values):
    out = {}
    last = 0.
    for i,key in enumerate(sorted(values,key=values.get)):
        last = min(1.,max(last,values[key]*(len(values)-i)))
        out[key] = last
    return out


def report(root):
    lines = ['# V18 results','','Paired seed order 42–51. Missing values are pending.']
    stats = {}
    for task,modes,key in [('mol',MOL,'test_roc_auc'),('pep',PEP,'test_mae')]:
        lines += ['', '## '+('OGBG-MOLHIV ROC-AUC (higher is better)' if task=='mol' else
                              'Peptides-struct mean pooling MAE (lower is better)'),
                  '', '|Model|n|Mean|SD|95% CI half-width|Per seed|','|---|---:|---:|---:|---:|---|']
        full = {}
        for m in modes:
            vals = []
            for s in SEEDS:
                path = root/'runs'/f'{task}_{m}_{s}.json'
                vals.append(json.loads(path.read_text())[key] if path.exists() else None)
            v = np.array([a for a in vals if a is not None])
            if not len(v):
                continue
            n = len(v)
            sd = v.std(ddof=1) if n>1 else float('nan')
            ci = sd*t.ppf(.975,n-1)/np.sqrt(n) if n>1 else float('nan')
            scores = ', '.join('-' if x is None else f'{x:.5f}' for x in vals)
            lines.append(f'|{m}|{n}|{v.mean():.6f}|{sd:.6f}|{ci:.6f}|{scores}|')
            if n==10:
                full[m]=v
        if task=='mol' and 'rd' in full and 'spd' in full:
            p = paired(full['rd'],full['spd'])
            stats['primary'] = dict(p=p,mean_difference=float((full['rd']-full['spd']).mean()))
            lines += ['',f'RD versus SPD, exact paired p = {p:.6g}.']
        if len(full)==len(modes):
            if task=='mol':
                raw = {m:paired(full['rd'],full[m]) for m in modes[2:]}
            else:
                raw = {m:paired(full[m],np.array([json.loads((ROOT/'results_v15/runs'/
                    f'{m}_{s}.json').read_text())[key] for s in SEEDS])) for m in modes}
            stats[task] = dict(raw=raw,holm=holm(raw))
            lines += ['','Holm-adjusted p-values '+str(holm(raw))]
    write(root/'stats.json',stats)
    tmp = root/'SUMMARY.tmp'
    tmp.write_text('\n'.join(lines)+'\n',encoding='utf8')
    tmp.replace(root/'SUMMARY.md')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--interrupt',action='store_true')
    args = parser.parse_args()
    if args.interrupt and not args.smoke:
        parser.error('Only smoke tests may request a simulated interruption')
    root = OUT/'smoke' if args.smoke else OUT
    root.mkdir(exist_ok=True,parents=True)
    lock = (root/'driver.lock').open('a+b')
    lock.seek(0)
    if os.name=='nt':
        import msvcrt
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    else:
        import fcntl
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    seeds = [42] if args.smoke else SEEDS
    queue = [(task,m,s) for task,group in [('mol',MOL[:2]),('mol',MOL[2:5]),('mol',MOL[5:]),('pep',PEP)]
             for s in seeds for m in group]
    current = None
    def status(state):
        write(root/'driver_status.json',dict(state=state,current=current,pid=os.getpid(),
            completed=sum((root/'runs'/f'{task}_{m}_{s}.json').exists() for task,m,s in queue),
            planned=len(queue)))
    try:
        status('preparing')
        if not prepare():
            return status('paused')
        active = data = None
        for task,m,s in queue:
            name = task+'_'+m
            current = f'{name}_{s}'
            if (root/'runs'/f'{current}.json').exists():
                continue
            if (root/'PAUSE').exists():
                return status('paused')
            kind = (task,m=='gd_adapted')
            if active!=kind:
                status('loading')
                data = None
                torch.cuda.empty_cache()
                data = molecules(kind[1],args.smoke,root) if task=='mol' else batches(args.smoke)
                if data is None:
                    return status('paused')
                active = kind
            status('running')
            options = dict(run_pass=classify,metric='roc_auc',maximize=True,
                           dataset_sha={k:v[1] for k,v in SPLITS.items()}) if task=='mol' else dict(dataset_sha=SHA)
            if not fit(root,data,name,s,args.smoke,args.interrupt,factory=make,**options):
                return status('paused')
            if not args.smoke:
                report(root)
        if not args.smoke:
            report(root)
        current = None
        status('finished')
    except BaseException:
        status('failed')
        raise


if __name__=='__main__':
    main()
