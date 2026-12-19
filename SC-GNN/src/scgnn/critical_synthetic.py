from __future__ import annotations

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GPSConv, global_mean_pool

from .centrality import canonical_undirected_edges, spanning_centrality
from .mechanism_synthetic import make_theta_graph
from .models import _native_global_max_pool


def product_conductance(z_left: Tensor, z_right: Tensor) -> Tensor:
    """Nonlinear hidden law outside a linear symmetric edge scorer."""
    return 0.15 + 2.0 * torch.sigmoid(5.0 * z_left * z_right)


def critical_marginal(graph) -> Tensor:
    edges, _ = canonical_undirected_edges(graph.edge_index, graph.num_nodes)
    z = graph.x[:, 0]
    weights = product_conductance(z[edges[0]], z[edges[1]])
    marginal = spanning_centrality(edges, weights, graph.num_nodes).marginal
    query = (graph.x[edges[0], 1] > 0.5) & (graph.x[edges[1], 1] > 0.5)
    return marginal[query][0]


def make_critical_dataset(
    count: int,
    seed: int,
    *,
    min_paths: int = 1,
    max_paths: int = 4,
    min_length: int = 5,
    max_length: int = 10,
    feature_scale: float = 1.0,
    threshold: float = 0.8,
    balanced: bool = True,
) -> list:
    rng = np.random.default_rng(seed)
    desired = [count // 2, count - count // 2] if balanced else [count, count]
    buckets: list[list] = [[], []]
    attempts = 0
    while sum(map(len, buckets)) < count:
        attempts += 1
        if attempts > count * 100:
            raise RuntimeError("Could not generate the requested balanced critical-link dataset")
        graph = make_theta_graph(
            rng, min_paths=min_paths, max_paths=max_paths,
            min_length=min_length, max_length=max_length, feature_scale=feature_scale,
        )
        marginal = critical_marginal(graph)
        label = int(marginal >= threshold)
        if len(buckets[label]) >= desired[label]:
            continue
        graph.y = torch.tensor([label], dtype=torch.long)
        graph.query_marginal = marginal.view(1).float()
        buckets[label].append(graph)
    output = buckets[0] + buckets[1]
    rng.shuffle(output)
    return output


class GPSCriticalClassifier(nn.Module):
    """PyG GPSConv baseline: local GCN plus global transformer attention."""

    def __init__(self, in_channels: int = 2, pe_channels: int = 8, hidden: int = 64, layers: int = 4) -> None:
        super().__init__()
        self.input = nn.Linear(in_channels + pe_channels, hidden)
        self.layers = nn.ModuleList([
            GPSConv(hidden, GCNConv(hidden, hidden), heads=4, dropout=0.1)
            for _ in range(layers)
        ])
        self.head = nn.Sequential(
            nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Dropout(0.1), nn.Linear(hidden, 2)
        )

    def forward(self, data) -> Tensor:
        x = self.input(torch.cat((data.x, data.pe), dim=-1))
        for layer in self.layers:
            x = layer(x, data.edge_index, batch=data.batch)
        pooled = torch.cat((global_mean_pool(x, data.batch), _native_global_max_pool(x, data.batch)), dim=-1)
        return self.head(pooled)
