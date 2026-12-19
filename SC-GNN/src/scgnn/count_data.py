"""V10 benchmarks: I2-GNN node-level substructure counting (Huang et al., ICLR 2023) and ZINC-12k.

The counting files are the exact `data.mat` files shipped with the I2-GNN code (pinned commit, SHA-256
checked).  Each holds 5000 random graphs with fixed train/val/test indices (1500/1000/2500) and per-node
counts.  Metric (as in I2-GNN / DR-FWL): MAE / std, std of the target over train+val nodes.
"""
from __future__ import annotations

import hashlib
import time
import urllib.request
from pathlib import Path

import numpy as np
import scipy.io as sio
import torch

from .pair_resistance import build_pair_graph

I2GNN_COMMIT = "f514487625b42406dcd85ca55ac66436606f9aac"
FILES = {
    "cycle": ("data/count_cycle/raw/data.mat", "758ae12bd05ced3c1ba609d81f0d0dbdc1d227d486e3f2c1c517b47fe7dad9b4"),
    "graphlet": ("data/count_graphlet/raw/data.mat", "f0b307f370e8eb3d1eeb145226b4c3e88a1d67b34f004dac49274c054ce09028"),
}
# task -> (file, column); column order from I2-GNN run_count.sh
COUNT_TASKS = {
    "cycle3": ("cycle", 0), "cycle4": ("cycle", 1), "cycle5": ("cycle", 2), "cycle6": ("cycle", 3),
    "tailed_triangle": ("graphlet", 0), "chordal_cycle": ("graphlet", 1), "clique4": ("graphlet", 2),
    "path4": ("graphlet", 3), "triangle_rectangle": ("graphlet", 4),
}
TASKS = tuple(COUNT_TASKS) + ("zinc",)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_counting(root: Path, which: str, attempts: int = 3) -> Path:
    rel, digest = FILES[which]
    path = Path(root) / f"{which}.mat"
    if path.exists() and _sha256(path) == digest:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://raw.githubusercontent.com/GraphPKU/I2GNN/{I2GNN_COMMIT}/{rel}"
    last = None
    for attempt in range(attempts):
        try:
            tmp = path.with_suffix(".part")
            with urllib.request.urlopen(url, timeout=120) as response, tmp.open("wb") as out:
                out.write(response.read())
            if _sha256(tmp) != digest:
                raise OSError(f"checksum mismatch for {url}")
            tmp.replace(path)
            return path
        except Exception as error:  # noqa: BLE001
            last = error
            time.sleep(5 * (attempt + 1))
    raise OSError(f"could not download {url}: {last}")


def load_counting(task: str, root: Path, hops: int = 2, max_train: int = 0):
    """Returns (train, val, test) lists of PairData with node-level y (raw counts) and the target std."""
    which, column = COUNT_TASKS[task]
    raw = sio.loadmat(str(download_counting(root, which)))
    adjs, feats = raw["A"][0], raw["F"][0]
    splits = [raw[f"{s}_idx"][0].astype(np.int64) for s in ("train", "val", "test")]
    if max_train:
        splits = [splits[0][:max_train], splits[1][:max(max_train // 2, 1)], splits[2][:max(max_train // 2, 1)]]
    def graph(i):
        a = np.asarray(adjs[i].todense() if hasattr(adjs[i], "todense") else adjs[i], dtype=np.float64)
        y = torch.as_tensor(np.asarray(feats[i], dtype=np.float64)[:, column], dtype=torch.float)
        return build_pair_graph(a, y, hops=hops)
    parts = [[graph(i) for i in idx] for idx in splits]
    # normalisation statistics exactly as I2-GNN: train + val nodes (full splits, independent of max_train)
    trval = np.concatenate([np.asarray(feats[i], dtype=np.float64)[:, column]
                            for i in np.r_[raw["train_idx"][0], raw["val_idx"][0]].astype(np.int64)])
    return parts, float(trval.mean()), float(trval.std(ddof=1))


def load_zinc(root: Path, hops: int = 2, max_train: int = 0):
    """ZINC-12k (PyG), atom and bond types kept.  Returns (train, val, test) PairData lists."""
    from torch_geometric.datasets import ZINC
    parts = []
    for split in ("train", "val", "test"):
        ds = ZINC(str(Path(root) / "zinc"), subset=True, split=split)
        limit = len(ds) if not max_train else (max_train if split == "train" else max(max_train // 2, 1))
        out = []
        for k in range(min(limit, len(ds))):
            d = ds[k]
            n = d.num_nodes
            adj = np.zeros((n, n)); bond = np.zeros((n, n), dtype=np.int64)
            u, v = d.edge_index.numpy()
            adj[u, v] = 1.0; bond[u, v] = d.edge_attr.view(-1).numpy()
            out.append(build_pair_graph(adj, d.y.view(-1).float(), hops=hops, x=d.x.view(-1).long(), bond=bond))
        parts.append(out)
    return parts
