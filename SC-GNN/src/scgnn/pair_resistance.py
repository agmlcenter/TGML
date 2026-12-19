"""V10: pair message passing with effective-resistance (spanning-centrality) pair features.

Every node exchanges messages with every node within shortest-path distance <= `hops` (a "pair" list
that contains the edges).  The message attribute of a pair (u, v) encodes:

  mode "mpnn"        messages on the original edges only (GINE; the MPNN-family control)
  mode "spd"         pairs within `hops`, attribute = shortest-path distance (+ bond type)   [control]
  mode "rd"          as "spd" plus resistance features [R, 1/(1+R), log(1+R)] and per-node L^+_ii
                     (unit conductances, so for an edge R_uv is its spanning edge centrality)
  mode "rd_learned"  as "rd", but every layer recomputes R from conductances learned from its input
                     features (zero-initialised: starts exactly at "rd"), gradient through float64 Cholesky

"spd" and "rd" have identical pairs, parameters (up to one linear map) and cost; the only difference is
the resistance information.  Preprocessing is exact (dense pseudo-inverse per connected component).
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.csgraph as csgraph
import torch
from torch import Tensor, nn
from torch_geometric.data import Data
from torch_geometric.nn import GINEConv, global_add_pool

from .resistance_transformer import dense_resistance

MODES = ("mpnn", "spd", "rd", "rd_learned")
MAX_DEGREE = 16
RES_DIM = 3


class PairData(Data):
    """Data whose `pair_index` is offset like `edge_index` when batched."""

    def __inc__(self, key, value, *args, **kwargs):
        if key in ("pair_index", "cond_edge_index"):
            return self.num_nodes
        return super().__inc__(key, value, *args, **kwargs)


def exact_resistance(adj: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """All-pairs effective resistance (unit conductances), L^+ diagonal, component labels.

    R is +inf between components; L^+ is the per-component Moore-Penrose pseudo-inverse."""
    n = adj.shape[0]
    _, labels = csgraph.connected_components(adj, directed=False)
    resistance = np.full((n, n), np.inf)
    gamma_diag = np.zeros(n)
    for c in np.unique(labels):
        idx = np.flatnonzero(labels == c)
        if idx.size == 1:
            resistance[idx[0], idx[0]] = 0.0
            continue
        sub = adj[np.ix_(idx, idx)]
        lap = np.diag(sub.sum(1)) - sub
        k = idx.size
        gamma = np.linalg.inv(lap + np.ones((k, k)) / k) - np.ones((k, k)) / k
        d = np.diag(gamma)
        resistance[np.ix_(idx, idx)] = np.clip(d[:, None] + d[None, :] - 2.0 * gamma, 0.0, None)
        gamma_diag[idx] = d
    np.fill_diagonal(resistance, 0.0)
    return resistance, gamma_diag, labels


def resistance_features(r: Tensor) -> Tensor:
    """[R, 1/(1+R), log(1+R)]; R is finite for every pair used (pairs are within `hops`)."""
    return torch.stack((r, 1.0 / (1.0 + r), torch.log1p(r)), dim=-1)


def build_pair_graph(adj: np.ndarray, y: Tensor, hops: int = 2, x: Tensor | None = None,
                     bond: np.ndarray | None = None) -> PairData:
    """Precompute everything a V10 model needs for one graph.

    adj: [n, n] symmetric 0/1, no self loops.  bond: optional [n, n] int bond type (0 = no bond; edges >= 1).
    """
    adj = (np.asarray(adj) > 0).astype(np.float64)
    np.fill_diagonal(adj, 0.0)
    if not np.allclose(adj, adj.T):
        raise ValueError("adjacency must be symmetric")
    n = adj.shape[0]
    # Dijkstra on CSR: scipy's dense Floyd-Warshall path swallows a contiguity error and returns wrong
    # distances for many graphs (observed with scipy 1.18); tests compare against networkx.
    spd = csgraph.shortest_path(sp.csr_matrix(adj), method="D", unweighted=True, directed=False)
    resistance, gamma_diag, _ = exact_resistance(adj)
    eu, ev = np.nonzero(adj)
    pu, pv = np.nonzero((spd >= 1) & (spd <= hops))
    deg = adj.sum(1).astype(np.int64)
    data = PairData(
        num_nodes=n,
        x=x if x is not None else torch.zeros(n, dtype=torch.long),
        degree=torch.as_tensor(np.minimum(deg, MAX_DEGREE), dtype=torch.long),
        node_res=torch.as_tensor(np.stack((gamma_diag, np.log(gamma_diag + 1e-3)), 1), dtype=torch.float),
        edge_index=torch.as_tensor(np.stack((eu, ev)), dtype=torch.long),
        edge_bond=torch.as_tensor(bond[eu, ev] if bond is not None else np.ones(eu.size), dtype=torch.long),
        pair_index=torch.as_tensor(np.stack((pu, pv)), dtype=torch.long),
        pair_spd=torch.as_tensor(spd[pu, pv], dtype=torch.long),
        pair_bond=torch.as_tensor(bond[pu, pv] if bond is not None else adj[pu, pv], dtype=torch.long),
        pair_res=resistance_features(torch.as_tensor(resistance[pu, pv], dtype=torch.float)),
        y=y,
    )
    return data


class LearnedResistance(nn.Module):
    """Per-layer conductances on the original edges -> resistance of every pair (exact, float64)."""

    def __init__(self, hidden: int, log_clip: float = 8.0) -> None:
        super().__init__()
        self.log_clip = log_clip
        self.conductance = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        nn.init.zeros_(self.conductance[-1].weight); nn.init.zeros_(self.conductance[-1].bias)

    def forward(self, h: Tensor, batch) -> Tensor:
        src, dst = batch.edge_index
        keep = src < dst                                         # each undirected edge once
        e = batch.edge_index[:, keep]
        logit = self.conductance(torch.cat((h[e[0]] + h[e[1]], (h[e[0]] - h[e[1]]).abs()), -1)).squeeze(-1)
        weight = torch.exp(self.log_clip * torch.tanh(logit / self.log_clip))
        num_graphs = int(batch.num_graphs)
        counts = torch.bincount(batch.batch, minlength=num_graphs)
        r, _, _ = dense_resistance(e, weight, batch.batch, num_graphs, int(counts.max()))
        ptr = torch.zeros(num_graphs + 1, dtype=torch.long, device=h.device); ptr[1:] = counts.cumsum(0)
        pu, pv = batch.pair_index
        g = batch.batch[pu]
        return resistance_features(r[g, pu - ptr[g], pv - ptr[g]].to(h.dtype))


class PairGNN(nn.Module):
    """GINE over pairs within `hops`; node-level (counting) or graph-level (ZINC) regression."""

    def __init__(self, mode: str, *, hidden: int = 64, layers: int = 5, level: str = "node",
                 atom_types: int = 0, bond_types: int = 2, hops: int = 2, dropout: float = 0.0) -> None:
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if level not in ("node", "graph"):
            raise ValueError("level must be node or graph")
        self.mode, self.level, self.dropout = mode, level, dropout
        self.atom = nn.Embedding(atom_types, hidden) if atom_types else None
        self.degree = nn.Embedding(MAX_DEGREE + 1, hidden)
        self.node_res = nn.Linear(2, hidden) if mode.startswith("rd") else None
        self.bond = nn.Embedding(bond_types + 1, hidden)
        self.spd = nn.Embedding(hops + 1, hidden) if mode != "mpnn" else None
        self.res = nn.ModuleList(nn.Linear(RES_DIM, hidden) for _ in range(layers)) if mode.startswith("rd") else None
        self.learned = nn.ModuleList(LearnedResistance(hidden) for _ in range(layers)) if mode == "rd_learned" else None
        mlp = lambda: nn.Sequential(nn.Linear(hidden, hidden), nn.BatchNorm1d(hidden), nn.ReLU(), nn.Linear(hidden, hidden))
        self.convs = nn.ModuleList(GINEConv(mlp(), edge_dim=hidden) for _ in range(layers))
        self.norms = nn.ModuleList(nn.BatchNorm1d(hidden) for _ in range(layers))
        width = hidden * (layers + 1) if level == "node" else hidden
        self.head = nn.Sequential(nn.Linear(width, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, batch) -> Tensor:
        h = self.degree(batch.degree)
        if self.atom is not None:
            h = h + self.atom(batch.x)
        if self.node_res is not None:
            h = h + self.node_res(batch.node_res)
        if self.mode == "mpnn":
            index, base = batch.edge_index, self.bond(batch.edge_bond)
        else:
            index, base = batch.pair_index, self.bond(batch.pair_bond) + self.spd(batch.pair_spd)
        states = [h]
        for i, (conv, norm) in enumerate(zip(self.convs, self.norms)):
            attr = base
            if self.mode == "rd":
                attr = base + self.res[i](batch.pair_res)
            elif self.mode == "rd_learned":
                attr = base + self.res[i](self.learned[i](h, batch))
            h = h + torch.relu(norm(conv(h, index, attr)))
            h = nn.functional.dropout(h, self.dropout, self.training)
            states.append(h)
        if self.level == "node":
            return self.head(torch.cat(states, -1)).squeeze(-1)
        return self.head(getattr(self, 'pool', global_add_pool)(h, batch.batch)).squeeze(-1)
