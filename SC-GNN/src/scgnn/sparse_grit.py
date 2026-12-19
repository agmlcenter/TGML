"""V14. Cache topology once and update only retained ordered pairs in GRIT."""
import math
import numpy as np
import torch
from scipy.sparse.csgraph import shortest_path
from torch_geometric.data import Data
from torch_geometric.nn import global_add_pool

from .grit_port import GritNet, KSTEPS
from .pair_resistance import exact_resistance


def select_pairs(adj, powers, method, percent, rng):
    n = len(adj)
    if method == 'full':
        return np.indices((n, n)).reshape(2, -1)
    if method == 'random':
        score = rng.random((n, n))
    elif method == 'spd':
        score = shortest_path(adj, directed=False, unweighted=True, method='D')
    elif method == 'rrwp':
        score = -powers[:, :, 1:].sum(axis=2)
    elif method == 'resistance':
        score = exact_resistance(adj)[0]
    else:
        raise ValueError(method)
    # Share a seeded tie breaker across the structural rules.
    tie = rng.random((n, n))
    required = (adj > 0) | np.eye(n, dtype=bool)
    order = np.lexsort((tie, np.round(score, 10), ~required), axis=1)
    counts = np.maximum(required.sum(1), math.ceil(n * percent / 100))
    selected = np.zeros_like(required)
    rows, ranks = np.nonzero(np.arange(n)[None, :] < counts[:, None])
    selected[rows, order[rows, ranks]] = True
    return np.array(np.nonzero(selected))


def prepare(graph, method, percent, seed, index):
    n = graph.num_nodes
    bond = np.zeros((n, n), dtype=np.int64)
    u, v = graph.edge_index.numpy()
    bond[u, v] = graph.edge_attr.view(-1).numpy()
    adj = (bond > 0).astype(np.float64)
    degree = adj.sum(1)
    transition = adj / degree.clip(min=1)[:, None]
    powers = np.empty((n, n, KSTEPS), dtype=np.float32)
    powers[:, :, 0] = np.eye(n)
    for step in range(1, KSTEPS):
        powers[:, :, step] = powers[:, :, step-1] @ transition
    rng = np.random.default_rng([seed, index])
    dst, src = select_pairs(adj, powers, method, percent, rng)
    nodes = np.arange(n)
    return Data(x=graph.x, y=graph.y, edge_index=torch.from_numpy(np.stack((src, dst))).long(),
                bond=torch.from_numpy(bond[dst, src]), rel=torch.from_numpy(powers[dst, src]),
                absolute=torch.from_numpy(powers[nodes, nodes]),
                log_deg=torch.from_numpy(np.log1p(degree)).float().unsqueeze(1))


class SparseGrit(GritNet):
    def forward(self, batch):
        src, dst = batch.edge_index
        x = self.atom(batch.x.view(-1).long()) + self.abs_fc(batch.absolute)
        edge = self.rel_fc(batch.rel) + self.bond(batch.bond) * (batch.bond > 0).unsqueeze(1)
        for layer in self.layers:
            x, edge = layer(x, edge, src, dst, batch.log_deg)
        return self.head(global_add_pool(x, batch.batch)).squeeze(-1)
