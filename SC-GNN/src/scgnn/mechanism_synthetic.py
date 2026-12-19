from __future__ import annotations

import math

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GATConv, GCNConv, global_mean_pool

from .centrality import canonical_undirected_edges, spanning_centrality


def true_conductance(z_left: Tensor, z_right: Tensor) -> Tensor:
    """Hidden symmetric edge-weight law used by the data generator."""
    raw = 0.8 * (z_left + z_right) - 1.1 * (z_left - z_right).abs() + 0.3
    return F.softplus(raw) + 0.15


def make_theta_graph(
    rng: np.random.Generator,
    *,
    min_paths: int,
    max_paths: int,
    min_length: int,
    max_length: int,
    feature_scale: float,
) -> Data:
    """Create a direct query edge in parallel with feature-weighted long paths."""
    edges: list[tuple[int, int]] = [(0, 1)]
    path_edge_ids: list[list[int]] = []
    next_node = 2
    num_paths = int(rng.integers(min_paths, max_paths + 1))
    for _ in range(num_paths):
        length = int(rng.integers(min_length, max_length + 1))
        nodes = [0] + list(range(next_node, next_node + length - 1)) + [1]
        next_node += length - 1
        ids = []
        for left, right in zip(nodes[:-1], nodes[1:]):
            ids.append(len(edges)); edges.append((left, right))
        path_edge_ids.append(ids)

    z = torch.tensor(rng.normal(0.0, feature_scale, size=next_node), dtype=torch.float32)
    query = torch.zeros(next_node, dtype=torch.float32); query[:2] = 1.0
    x = torch.stack((z, query), dim=-1)
    unique = torch.tensor(edges, dtype=torch.long).t().contiguous()
    conductance = true_conductance(z[unique[0]], z[unique[1]])
    alternative = conductance.new_zeros(())
    for ids in path_edge_ids:
        resistance = conductance[ids].reciprocal().sum()
        alternative = alternative + resistance.reciprocal()
    target = conductance[0] / (conductance[0] + alternative)
    directed = torch.cat((unique, unique.flip(0)), dim=1)
    return Data(
        x=x, edge_index=directed, y=target.view(1),
        true_conductance=conductance, true_query_marginal=target.view(1),
        num_paths=torch.tensor([num_paths]), num_nodes=next_node,
    )


def make_theta_dataset(
    count: int,
    seed: int,
    *,
    min_paths: int = 2,
    max_paths: int = 5,
    min_length: int = 4,
    max_length: int = 8,
    feature_scale: float = 1.0,
) -> list[Data]:
    rng = np.random.default_rng(seed)
    return [
        make_theta_graph(
            rng, min_paths=min_paths, max_paths=max_paths,
            min_length=min_length, max_length=max_length,
            feature_scale=feature_scale,
        )
        for _ in range(count)
    ]


class QueryMarginalRegressor(nn.Module):
    """Factorial ablation model for local weights versus global spanning structure."""

    def __init__(self, mode: str, hidden: int = 32) -> None:
        super().__init__()
        if mode not in {"local_weight", "fixed_spanning", "learned_spanning"}:
            raise ValueError("unknown mechanism mode")
        self.mode = mode
        self.edge_mlp = nn.Sequential(
            nn.Linear(2, hidden), nn.ReLU(), nn.Linear(hidden, hidden),
            nn.ReLU(), nn.Linear(hidden, 1),
        )
        self.raw_scale = nn.Parameter(torch.tensor(0.54132485))  # softplus(raw_scale) == 1
        self.bias = nn.Parameter(torch.tensor(0.0))
        self.last_conductance: Tensor | None = None
        self.last_marginal: Tensor | None = None

    def edge_conductance(self, x: Tensor, edges: Tensor) -> Tensor:
        # The query flag is deliberately excluded: all edges must share one
        # feature-to-conductance law, preventing query-specific shortcuts.
        left, right = x[edges[0], 0], x[edges[1], 0]
        symmetric = torch.stack((left + right, (left - right).abs()), dim=-1)
        return F.softplus(self.edge_mlp(symmetric).squeeze(-1)) + 1e-4

    def forward(self, data) -> Tensor:
        edges, _ = canonical_undirected_edges(data.edge_index, data.x.size(0))
        learned = self.edge_conductance(data.x, edges)
        if self.mode == "fixed_spanning":
            conductance = torch.ones_like(learned)
            score = spanning_centrality(edges, conductance, data.x.size(0), compute_dtype=conductance.dtype).marginal
        elif self.mode == "learned_spanning":
            conductance = learned
            score = spanning_centrality(edges, conductance, data.x.size(0), compute_dtype=conductance.dtype).marginal
        else:
            conductance = learned
            score = learned
        query_mask = (data.x[edges[0], 1] > 0.5) & (data.x[edges[1], 1] > 0.5)
        query_score = score[query_mask]
        self.last_conductance = conductance
        self.last_marginal = score
        if self.mode == "local_weight":
            calibrated_input = query_score.clamp_min(1e-8).log()
        else:
            probability = query_score.clamp(1e-6, 1 - 1e-6)
            calibrated_input = torch.logit(probability)
        return torch.sigmoid(F.softplus(self.raw_scale) * calibrated_input + self.bias)


class QueryGNNRegressor(nn.Module):
    """Conventional finite-depth message-passing baseline with query readout."""

    def __init__(self, mode: str, hidden: int = 64, layers: int = 4) -> None:
        super().__init__()
        if mode not in {"gcn", "gat"}:
            raise ValueError("mode must be gcn or gat")
        self.mode = mode
        dims = [2] + [hidden] * layers
        self.layers = nn.ModuleList()
        for left, right in zip(dims[:-1], dims[1:]):
            self.layers.append(
                GCNConv(left, right) if mode == "gcn"
                else GATConv(left, right, heads=4, concat=False)
            )
        self.head = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.last_conductance = None

    def forward(self, data) -> Tensor:
        x = data.x
        for layer in self.layers:
            x = F.relu(layer(x, data.edge_index))
        query = data.x[:, 1] > 0.5
        graph_state = global_mean_pool(x, data.batch)
        query_state = global_mean_pool(x[query], data.batch[query])
        return torch.sigmoid(self.head(torch.cat((query_state, graph_state), dim=-1)).squeeze(-1))


@torch.no_grad()
def verify_analytic_targets(dataset: list[Data], atol: float = 2e-5) -> float:
    maximum = 0.0
    for graph in dataset:
        edges, _ = canonical_undirected_edges(graph.edge_index, graph.num_nodes)
        z = graph.x[:, 0]
        weights = true_conductance(z[edges[0]], z[edges[1]])
        marginal = spanning_centrality(edges, weights, graph.num_nodes).marginal
        query = (graph.x[edges[0], 1] > 0.5) & (graph.x[edges[1], 1] > 0.5)
        error = float((marginal[query][0] - graph.y[0]).abs())
        maximum = max(maximum, error)
    if maximum > atol:
        raise AssertionError(f"analytic/effective-resistance mismatch: {maximum}")
    return maximum
