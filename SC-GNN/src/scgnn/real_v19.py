"""V19: attribution controls and a published training recipe on ZINC-12k.

Stage A  the V10 ZINC architecture (two-hop pair GNN, width 128, six layers) with the resistance inputs
         separated (pair only / node only) and with a walk-count control on the same pairs.
Stage B  the same pair GNN and a GINE+RWSE baseline under the GraphGPS ZINC training protocol.

Walk-count features use the symmetric normalised adjacency N = D^-1/2 A D^-1/2:
  pair (u, v):  [N^t]_uv  for t = 1..K   (equals P^t_uv * sqrt(d_u / d_v); symmetric in u, v)
  node u:       [N^t]_uu  for t = 1..K   (the t-step return probability, i.e. RWSE)
With K = 20 these are the entries that determine the 21-step reconstruction of effective resistance
(paper, Proposition "Walk expansion and truncation"); with K = 4 they are short-range only.
"""
from __future__ import annotations

from functools import lru_cache

import torch
from torch import nn
from torch_geometric.nn import GINEConv, global_add_pool

from .pair_resistance import PairGNN
from .pair_resistance_v11 import PairGNNV11

WALK_STEPS = 20
A_MODES = ("spd", "rd", "rd_pair_only", "rd_node_only", "rw4", "rw20")
B_MODES = ("gine_rwse", "spd", "rd")
A_HIDDEN, PAIR_LAYERS, GINE_LAYERS, BUDGET = 128, 6, 10, 500_000


def add_walk_features(data, steps: int = WALK_STEPS):
    """Adds data.walk_node [n, steps] and data.walk_pair [num_pairs, steps] (float32). Topology only."""
    n = data.num_nodes
    adj = torch.zeros(n, n, dtype=torch.float64)
    adj[data.edge_index[0], data.edge_index[1]] = 1.0
    scale = adj.sum(1).clamp_min(1.0).rsqrt()
    norm = scale[:, None] * adj * scale[None, :]
    pu, pv = data.pair_index
    power = torch.eye(n, dtype=torch.float64)
    node, pair = [], []
    for _ in range(steps):
        power = power @ norm
        node.append(power.diagonal().clone()); pair.append(power[pu, pv])
    data.walk_node = torch.stack(node, 1).float()
    data.walk_pair = torch.stack(pair, 1).float() if pu.numel() else torch.zeros((0, steps))
    return data


class WalkPair(PairGNN):
    """The `spd` pair GNN plus K-step walk counts where `rd` has resistance: same pairs, same layers."""

    def __init__(self, steps: int, **kwargs) -> None:
        super().__init__("spd", **kwargs)
        if not 1 <= steps <= WALK_STEPS:
            raise ValueError("steps out of range")
        if self.level != "graph":
            raise ValueError("WalkPair is graph-level only")
        hidden = self.degree.embedding_dim
        self.steps = steps
        self.walk_node = nn.Linear(steps, hidden)
        self.walk = nn.ModuleList(nn.Linear(steps, hidden) for _ in self.convs)

    def forward(self, batch):
        h = self.degree(batch.degree)
        if self.atom is not None:
            h = h + self.atom(batch.x)
        h = h + self.walk_node(batch.walk_node[:, :self.steps])
        base = self.bond(batch.pair_bond) + self.spd(batch.pair_spd)
        pair = batch.walk_pair[:, :self.steps]
        for i, (conv, norm) in enumerate(zip(self.convs, self.norms)):
            h = h + torch.relu(norm(conv(h, batch.pair_index, base + self.walk[i](pair))))
            h = nn.functional.dropout(h, self.dropout, self.training)
        return self.head(global_add_pool(h, batch.batch)).squeeze(-1)


class GineRwse(nn.Module):
    """GINE on the bonds with RWSE-20 node encodings (our implementation, not the GraphGPS code)."""

    def __init__(self, hidden: int, layers: int = GINE_LAYERS) -> None:
        super().__init__()
        self.atom = nn.Embedding(28, hidden)
        self.degree = nn.Embedding(17, hidden)
        self.bond = nn.Embedding(4, hidden)
        self.pe = nn.Sequential(nn.BatchNorm1d(WALK_STEPS), nn.Linear(WALK_STEPS, hidden), nn.ReLU(),
                                nn.Linear(hidden, hidden))
        mlp = lambda: nn.Sequential(nn.Linear(hidden, hidden), nn.BatchNorm1d(hidden), nn.ReLU(),
                                    nn.Linear(hidden, hidden))
        self.convs = nn.ModuleList(GINEConv(mlp(), edge_dim=hidden) for _ in range(layers))
        self.norms = nn.ModuleList(nn.BatchNorm1d(hidden) for _ in range(layers))
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, batch):
        h = self.atom(batch.x) + self.degree(batch.degree) + self.pe(batch.walk_node)
        edge = self.bond(batch.edge_bond)
        for conv, norm in zip(self.convs, self.norms):
            h = h + torch.relu(norm(conv(h, batch.edge_index, edge)))
        return self.head(global_add_pool(h, batch.batch)).squeeze(-1)


def make(mode: str, hidden: int) -> nn.Module:
    kwargs = dict(hidden=hidden, layers=PAIR_LAYERS, level="graph", atom_types=28, bond_types=3)
    if mode in ("spd", "rd"):
        return PairGNN(mode, **kwargs)                       # exactly the V10 ZINC models
    if mode in ("rd_pair_only", "rd_node_only"):
        return PairGNNV11(mode, **kwargs)                    # exactly the V11 ablations
    if mode in ("rw4", "rw20"):
        return WalkPair(int(mode[2:]), **kwargs)
    if mode == "gine_rwse":
        return GineRwse(hidden)
    raise ValueError(mode)


@lru_cache(None)
def budget_width(mode: str) -> int:
    """Largest width (multiple of 4) with at most BUDGET parameters. Architecture only; no scores involved."""
    with torch.random.fork_rng(devices=[]):
        best = 0
        for width in range(32, 257, 4):
            if sum(p.numel() for p in make(mode, width).parameters()) > BUDGET:
                break
            best = width
    if not best:
        raise ValueError("no width fits the parameter budget")
    return best


def width(stage: str, mode: str) -> int:
    if stage == "A":
        if mode not in A_MODES:
            raise ValueError(mode)
        return A_HIDDEN
    if stage == "B":
        if mode not in B_MODES:
            raise ValueError(mode)
        return budget_width(mode)
    raise ValueError(stage)


def build(stage: str, mode: str, seed: int) -> nn.Module:
    hidden = width(stage, mode)
    torch.manual_seed(seed)
    return make(mode, hidden)
