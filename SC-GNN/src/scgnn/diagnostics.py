from __future__ import annotations

import networkx as nx
import numpy as np
from scipy.stats import spearmanr
import torch

from .centrality import canonical_undirected_edges, spanning_centrality


def graph_diagnostics(data) -> dict[str, float]:
    unique_edges, _ = canonical_undirected_edges(data.edge_index, data.num_nodes)
    graph = nx.Graph()
    graph.add_nodes_from(range(data.num_nodes))
    graph.add_edges_from(unique_edges.t().tolist())
    components = nx.number_connected_components(graph)
    bridges = list(nx.bridges(graph))
    m = unique_edges.size(1)
    cycle_rank = m - data.num_nodes + components
    if m:
        ones = torch.ones(m, dtype=torch.float64)
        centrality = spanning_centrality(unique_edges, ones, data.num_nodes).marginal.cpu().numpy()
        degrees = np.asarray([graph.degree(int(u)) + graph.degree(int(v)) for u, v in unique_edges.t().tolist()])
        inverse_degree = 1.0 / np.maximum(degrees, 1)
        if np.ptp(centrality) < 1e-12 or np.ptp(inverse_degree) < 1e-12:
            correlation = np.nan
        else:
            correlation = spearmanr(centrality, inverse_degree).statistic
    else:
        correlation = np.nan
    return {
        "nodes": float(data.num_nodes),
        "edges": float(m),
        "components": float(components),
        "bridge_ratio": float(len(bridges) / m) if m else 0.0,
        "cycle_rank": float(cycle_rank),
        "sc_inverse_degree_spearman": float(correlation) if np.isfinite(correlation) else float("nan"),
    }

