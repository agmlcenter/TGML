"""Cache the official PyG Peptides-struct archive in independently resumable shards."""
import hashlib
import io
import os
import subprocess
import zipfile
from pathlib import Path

os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
import numpy as np
import torch
from run_v13 import ROOT, atomic_torch_save
from scgnn.pair_resistance import build_pair_graph

BASE = ROOT / 'data/LRGB/peptides-struct'
CACHE = BASE / 'pairs-v15'
SHA = 'dce839b27b2e85e42dc26d5be2ad16987edc40138a8a5caecee49273e3f00338'
URL = 'https://dl.dropboxusercontent.com/s/zgv4z8fcpmknhs8/peptidesstruct.zip'
SIZES = dict(train=10873, val=2331, test=2331)


def convert(row):
    x, attr, edge, y = row
    bond = np.zeros((len(x), len(x)), dtype=np.int64)
    bond[tuple(edge.numpy())] = 1 + np.arange(edge.size(1))
    g = build_pair_graph(bond, y.clone(), x=x.clone(), bond=bond)
    features = torch.cat([torch.zeros(1, 3, dtype=torch.long), attr + 1])
    g.edge_bond = features[g.edge_bond]
    g.pair_bond = features[g.pair_bond]
    return g


def prepare():
    torch.set_num_threads(1)
    CACHE.mkdir(parents=True, exist_ok=True)
    path = BASE / 'archive.zip'
    if not path.exists():
        part = BASE / 'archive.part'
        subprocess.run(['curl.exe' if os.name == 'nt' else 'curl', '-fL', '--retry', '4',
                        '-C', '-', '-o', str(part), URL], check=True)
        if hashlib.sha256(part.read_bytes()).hexdigest() != SHA:
            raise ValueError('Bad download')
        part.replace(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError('Archive checksum mismatch')
    for split, size in SIZES.items():
        rows = None
        for start in range(0, size, 256):
            out = CACHE / f'{split}-{start:05}.pt'
            if out.exists():
                continue
            if rows is None:
                with zipfile.ZipFile(path) as archive:
                    rows = torch.load(io.BytesIO(archive.read(f'peptidesstruct/{split}.pt')),
                                      map_location='cpu', weights_only=False)
                assert len(rows) == size, (split, len(rows))
            atomic_torch_save([convert(row) for row in rows[start:start+256]], out)
            print('cached', split, min(start+256, size), '/', size, flush=True)


if __name__ == '__main__':
    prepare()
