"""Verify the OGB release and cache one immutable, shared partition of batches."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = os.environ['MKL_NUM_THREADS'] = '1'
import json
import hashlib
import subprocess
from prepare_v15 import convert, ROOT, torch, np, atomic_torch_save
from torch_geometric.data import Batch

BASE = ROOT/'data/v18'
CACHE = BASE/'pairs'
OUT = ROOT/'results_v18'
REV = '2725c3ff834ab4c2fea3dbf681095bfc5126e47b'
SPLITS = {
    'train': (32901,'3694070085d22f30b8b44b815c4c0e0811be26706c15668f8bfaa72bdd0297e5'),
    'valid': (4113,'bf963a3b73afbd4ffdecb1a08eabfaf959aebfafdd1ebe6ce4cddf36bcb02ab6'),
    'test': (4113,'1fab5c98004b2d9e0b5526404711bc0aefccb001e9afe9ccee4f9ace26b9bceb')}


def graph(d):
    x = torch.tensor(d['node_feat'],dtype=torch.long)
    e = torch.tensor(d['edge_index'],dtype=torch.long)
    a = torch.tensor(d['edge_attr'],dtype=torch.long)
    assert x.shape==(d['num_nodes'],9) and a.shape==(e.size(1),3)
    assert x.min()>=0 and x.max()<128 and a.min()>=0 and a.max()<127
    assert d['y'] in ([0],[1])
    g = convert((x,a,e,torch.tensor(d['y'],dtype=torch.float32)))
    assert g.edge_index.size(1)==e.size(1)
    return g


def prepare():
    torch.set_num_threads(1)
    CACHE.mkdir(parents=True, exist_ok=True)
    for split,(num,sha) in SPLITS.items():
        path = BASE/f'{split}.jsonl'
        if not path.exists():
            tmp = path.with_suffix('.part')
            url = f'https://huggingface.co/datasets/OGB/ogbg-molhiv/resolve/{REV}/{path.name}'
            subprocess.run(['curl','-fLsS','--retry','4','-C','-','-o',str(tmp),url],check=True)
            if hashlib.sha256(tmp.read_bytes()).hexdigest()!=sha:
                raise ValueError(f'Bad download {split}')
            tmp.replace(path)
        raw = path.read_bytes()
        assert hashlib.sha256(raw).hexdigest()==sha
        lines = raw.splitlines()
        assert len(lines)==num
        ids = np.random.default_rng(18).permutation(num)
        for start in range(0,num,1024):
            if (OUT/'PAUSE').exists():
                return False
            dest = CACHE/f'{split}_{start:05}.pt'
            if dest.exists():
                continue
            rows = [graph(json.loads(lines[i])) for i in ids[start:start+1024]]
            rows.sort(key=lambda g:g.num_nodes)
            batches = [Batch.from_data_list(rows[i:i+128]) for i in range(0,len(rows),128)]
            atomic_torch_save(batches,dest)
            print(split,min(start+1024,num),'/',num,flush=True)
    return True


if __name__=='__main__':
    prepare()
