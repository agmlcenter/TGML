"""V12: budget-matched ZINC models and topology-only RWSE preprocessing."""
import copy
from functools import lru_cache
import torch
from torch import nn
from torch_geometric.nn import GINEConv, GPSConv, global_add_pool
from .pair_resistance import resistance_features
from .pair_resistance_v11 import PairGNNV11

MODES = ('rd_local', 'spd_local', 'rd', 'gine_rwse', 'gps_rwse')


def add_rwse(data, steps=20):
    n = data.num_nodes
    adj = torch.zeros(n, n, dtype=torch.float64)
    adj[data.edge_index[0], data.edge_index[1]] = 1
    transition = adj / adj.sum(1, keepdim=True).clamp_min(1)
    power = torch.eye(n, dtype=torch.float64)
    features = []
    for _ in range(steps):
        power = power @ transition
        features.append(power.diag())
    data.rwse = torch.stack(features, dim=1).float()
    return data


class PairModel(PairGNNV11):
    def __init__(self, mode, hidden):
        super().__init__('rd_local' if mode == 'spd_local' else mode,
                         hidden=hidden, layers=6, level='graph', atom_types=28, bond_types=3)
        self.v12_mode = mode

    def forward(self, batch):
        if self.v12_mode == 'spd_local':
            # Same network and pair list; replace all resistance information
            # with shortest paths and local degree, never with labels.
            batch = copy.copy(batch)
            batch.pair_res = resistance_features(batch.pair_spd.float())
            degree = batch.degree.float()
            batch.node_res = torch.stack((1 / degree.clamp_min(1), torch.log1p(degree)), -1)
        return super().forward(batch)


class RWModel(nn.Module):
    """Locally implemented GINE/RWSE and PyG GPSConv/RWSE controls, not paper replicas."""
    def __init__(self, mode, hidden):
        super().__init__()
        self.mode = mode
        self.atom = nn.Embedding(28, hidden)
        self.degree = nn.Embedding(17, hidden)
        self.bond = nn.Embedding(4, hidden)
        self.pe = nn.Sequential(nn.BatchNorm1d(20), nn.Linear(20, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(6):
            conv = GINEConv(nn.Sequential(nn.Linear(hidden, hidden), nn.BatchNorm1d(hidden), nn.ReLU(), nn.Linear(hidden, hidden)), edge_dim=hidden)
            if mode == 'gps_rwse':
                self.convs.append(GPSConv(hidden, conv, heads=4, dropout=0.0, norm='batch_norm'))
            else:
                self.convs.append(conv); self.norms.append(nn.BatchNorm1d(hidden))
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, data):
        h = self.atom(data.x) + self.degree(data.degree) + self.pe(data.rwse)
        edge = self.bond(data.edge_bond)
        for i, conv in enumerate(self.convs):
            if self.mode == 'gps_rwse':
                h = conv(h, data.edge_index, data.batch, edge_attr=edge)
            else:
                h = h + torch.relu(self.norms[i](conv(h, data.edge_index, edge)))
        return self.head(global_add_pool(h, data.batch)).squeeze(-1)


def make(mode, width):
    if mode not in MODES: raise ValueError(mode)
    return PairModel(mode, width) if mode in MODES[:3] else RWModel(mode, width)


@lru_cache(None)
def budget_width(mode):
    # Architecture-only choice, no validation/test scores involved.
    with torch.random.fork_rng(devices=[]):
        best = 0
        for width in range(32, 193, 4):
            m = make(mode, width)
            count = sum(p.numel() for p in m.parameters())
            if count > 500000: break
            best = width
    if not best: raise ValueError('No model fits parameter budget')
    return best


def build(mode, seed):
    width = budget_width(mode)
    torch.manual_seed(seed)
    return make(mode, width)
