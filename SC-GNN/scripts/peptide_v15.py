"""Peptides-struct adapters and cached batches for V15."""
import numpy as np
import torch
from torch import nn
from torch_geometric.data import Batch
from torch_geometric.nn import global_mean_pool
from torch_geometric.utils import to_dense_batch
from scipy.sparse.csgraph import shortest_path
from scipy.sparse import csr_matrix
from prepare_v15 import CACHE, SIZES, atomic_torch_save
from scgnn.pair_resistance import PairGNN, exact_resistance
from scgnn.pair_resistance_v11 import PairGNNV11

MODES = ('rd', 'spd', 'mpnn', 'rd_pair_only', 'rd_node_only', 'rd_local',
         'rd_stopgrad', 'rd_learned', 'gd_adapted')
WIDTH = 96


class Fields(nn.Module):
    def __init__(self, fields, width=WIDTH):
        super().__init__()
        self.register_buffer('offset', torch.arange(fields) * 128)
        self.table = nn.Embedding(fields * 128, width)
        nn.init.xavier_uniform_(self.table.weight)

    def forward(self, x):
        return self.table(x + self.offset).sum(1)


def model_for(mode):
    if mode == 'gd_adapted':
        return GD()
    cls = PairGNN if mode in ('mpnn', 'spd') else PairGNNV11
    model = cls(mode, hidden=WIDTH, level='graph', dropout=0.1)
    model.atom = Fields(9)
    model.bond = Fields(3)
    model.head[-1] = nn.Linear(WIDTH, 11)
    # Keep the original V10/V11 sum readout.
    return model


class GDLayer(nn.Module):
    """Generalized distance attention, Zhang et al. Eq. 5, four heads."""
    def __init__(self):
        super().__init__()
        self.qkv = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, WIDTH * 3))
        self.out = nn.Sequential(nn.Linear(WIDTH, WIDTH), nn.Dropout(.1))
        self.ff = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, WIDTH * 2),
                                nn.GELU(), nn.Linear(WIDTH * 2, WIDTH), nn.Dropout(.1))

    def forward(self, x, mask, mul, add):
        b, n, _ = x.shape
        q, k, v = self.qkv(x).view(b, n, 3, 4, -1).permute(2, 0, 3, 1, 4).unbind()
        score = (q @ k.transpose(-2, -1)) / (q.size(-1) ** .5) + add
        attention = score.masked_fill(~mask[:, None, None, :], -torch.inf).softmax(-1)
        x = x + self.out(((attention * mul) @ v).transpose(1, 2).reshape(b, n, -1))
        return x + self.ff(x)


class GD(nn.Module):
    def __init__(self):
        super().__init__()
        self.atom = Fields(9)
        self.degree = nn.Embedding(17, WIDTH)
        self.bond = Fields(3, 8)
        self.distance = nn.Linear(3, 8)
        self.layers = nn.ModuleList(GDLayer() for _ in range(5))
        self.head = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 11))

    def forward(self, batch):
        x, mask = to_dense_batch(self.atom(batch.x) + self.degree(batch.degree), batch.batch)
        bias = self.distance(batch.dist)
        u, v = batch.edge_index
        g = batch.batch[u]
        bias[g, u - batch.ptr[g], v - batch.ptr[g]] += self.bond(batch.edge_bond)
        mul, add = bias.permute(0, 3, 1, 2).chunk(2, 1)
        for layer in self.layers:
            x = layer(x, mask, 1 + mul, add)
        return self.head(global_mean_pool(x[mask], batch.batch))


def distances(graphs):
    n = max(g.num_nodes for g in graphs)
    out = np.zeros((len(graphs), n, n, 3), np.float32)
    for i, g in enumerate(graphs):
        k = g.num_nodes
        a = np.zeros((k, k))
        a[tuple(g.edge_index.numpy())] = 1
        r = exact_resistance(a)[0]
        d = shortest_path(csr_matrix(a), method='D', directed=False, unweighted=True)
        out[i, :k, :k] = np.stack([np.log1p(np.where(np.isfinite(t), t, 0))
                                   for t in (d, r)] + [np.isinf(r)], -1)
    return torch.from_numpy(out)


def batches(smoke=False, gd=False):
    data = {}
    for split, size in SIZES.items():
        data[split] = []
        for start in range(0, size, 256):
            name = f'{split}-{start:05}.pt'
            pack = CACHE / ('gd' if gd else 'packed') / name
            if not pack.exists():
                graphs = torch.load(CACHE / name, weights_only=False)
                graphs.sort(key=lambda g: g.num_nodes)
                items = []
                for i in range(0, len(graphs), 64):
                    group = graphs[i:i+64]
                    b = Batch.from_data_list(group)
                    if gd:
                        b.dist = distances(group)
                    assert b.y.shape == (len(group), 11) and b.y.isfinite().all()
                    assert b.x.min() >= 0 and b.x.max() < 128 and b.edge_bond.max() < 128
                    items.append(b)
                atomic_torch_save(items, pack)
            else:
                items = torch.load(pack, weights_only=False)
            for b in items:
                if gd:
                    dist = b.dist
                    del b.dist
                b.to('cuda')
                if gd:
                    b.dist = dist.pin_memory()
                data[split].append(b)
            if smoke:
                break
        print('loaded', split, len(data[split]), 'batches', flush=True)
    return data
