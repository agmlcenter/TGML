from __future__ import annotations

"""External rewiring baselines adapted to the common SC-GNN protocol.

FoSR follows https://github.com/kedar2/FoSR (preprocessing/fosr.py).
SDRF follows https://github.com/jctops/understanding-oversquashing and the
adaptation shipped by FoSR (preprocessing/sdrf.py). The algorithms are kept as
preprocessing steps; labels and node features are never consulted.
"""

import math
from pathlib import Path
from typing import Sequence

import networkx as nx
import numpy as np
import torch
from torch_geometric.data import Data

from .centrality import canonical_undirected_edges


def _directed_numpy(data: Data) -> np.ndarray:
    unique, _ = canonical_undirected_edges(data.edge_index, data.num_nodes)
    edges = unique.detach().cpu().numpy()
    return np.concatenate((edges, edges[::-1]), axis=1)


def fosr_rewire(data: Data, iterations: int = 20, seed: int = 0, power_iterations: int = 20) -> Data:
    """First-order spectral rewiring with relational edge tags."""
    rng = np.random.default_rng(seed)
    edge_index = _directed_numpy(data)
    n = data.num_nodes
    degree = np.bincount(edge_index[0], minlength=n).astype(float)
    x = rng.uniform(-1.0, 1.0, n)

    def adjacency_multiply(vector: np.ndarray) -> np.ndarray:
        result = np.zeros(n)
        np.add.at(result, edge_index[0], vector[edge_index[1]])
        return result

    for _ in range(power_iterations):
        sqrt_degree = np.sqrt(np.maximum(degree, 1.0))
        x = x - x.dot(sqrt_degree) * sqrt_degree / degree.sum()
        normalized = x / sqrt_degree
        y = x + adjacency_multiply(normalized) / sqrt_degree
        x = y / max(np.linalg.norm(y), 1e-12)

    original_edges = edge_index.shape[1]
    for _ in range(iterations):
        y = x / np.sqrt(degree + 1.0)
        products = np.outer(y, y)
        products[edge_index[0], edge_index[1]] = np.inf
        np.fill_diagonal(products, np.inf)
        u, v = np.unravel_index(np.argmin(products), products.shape)
        edge_index = np.concatenate((edge_index, np.array([[u, v], [v, u]], dtype=np.int64)), axis=1)
        degree[u] += 1
        degree[v] += 1
        sqrt_degree = np.sqrt(np.maximum(degree, 1.0))
        x = x - x.dot(sqrt_degree) * sqrt_degree / degree.sum()
        normalized = x / sqrt_degree
        y_next = np.zeros(n)
        np.add.at(y_next, edge_index[0], normalized[edge_index[1]])
        y_next = x + y_next / sqrt_degree
        x = y_next / max(np.linalg.norm(y_next), 1e-12)

    output = data.clone()
    output.edge_index = torch.as_tensor(edge_index, dtype=torch.long)
    output.edge_type = torch.cat((
        torch.zeros(original_edges, dtype=torch.long),
        torch.ones(edge_index.shape[1] - original_edges, dtype=torch.long),
    ))
    return output


def balanced_forman_curvature(u: int, v: int, graph: nx.Graph) -> float:
    du, dv = graph.degree(u), graph.degree(v)
    if du <= 1 or dv <= 1:
        return 0.0
    nu, nv = set(graph.neighbors(u)), set(graph.neighbors(v))
    triangles = nu & nv
    u_only = nu - nv - {v}
    v_only = nv - nu - {u}
    squares = {(a, b) for a in u_only for b in graph.neighbors(a) if b in v_only}
    squares_u = {a for a, _ in squares}
    squares_v = {b for _, b in squares}
    gamma_max = 0
    for node in squares_u:
        gamma_max = max(gamma_max, sum(1 for nbr in graph.neighbors(node) if nbr in nv and nbr not in nu) - 1)
    for node in squares_v:
        gamma_max = max(gamma_max, sum(1 for nbr in graph.neighbors(node) if nbr in nu and nbr not in nv) - 1)
    triangle_term = 2 * len(triangles) / max(du, dv) + len(triangles) / min(du, dv)
    square_term = 0.0 if gamma_max == 0 else (len(squares_u) + len(squares_v)) / (gamma_max * max(du, dv))
    return 2 / du + 2 / dv - 2 + triangle_term + square_term


def sdrf_rewire(
    data: Data,
    iterations: int = 20,
    seed: int = 0,
    temperature: float = 1.0,
    remove_edges: bool = False,
    removal_bound: float = 0.5,
) -> Data:
    """Stochastic Discrete Ricci Flow using balanced Forman curvature."""
    rng = np.random.default_rng(seed)
    unique, _ = canonical_undirected_edges(data.edge_index, data.num_nodes)
    graph = nx.Graph()
    graph.add_nodes_from(range(data.num_nodes))
    graph.add_edges_from(unique.t().tolist())
    for _ in range(iterations):
        curvatures = {tuple(sorted(edge)): balanced_forman_curvature(*edge, graph) for edge in graph.edges}
        if not curvatures:
            break
        u, v = min(curvatures, key=curvatures.get)
        base = curvatures[(u, v)]
        candidates: list[tuple[int, int]] = []
        improvements: list[float] = []
        for left in set(graph.neighbors(u)) | {u}:
            for right in set(graph.neighbors(v)) | {v}:
                edge = tuple(sorted((left, right)))
                if left == right or graph.has_edge(*edge) or edge in candidates:
                    continue
                graph.add_edge(*edge)
                improvements.append(balanced_forman_curvature(u, v, graph) - base)
                graph.remove_edge(*edge)
                candidates.append(edge)
        if not candidates:
            break
        scores = temperature * np.asarray(improvements)
        scores = np.exp(scores - scores.max())
        choice = int(rng.choice(len(candidates), p=scores / scores.sum()))
        graph.add_edge(*candidates[choice])
        if remove_edges:
            updated = {tuple(sorted(edge)): balanced_forman_curvature(*edge, graph) for edge in graph.edges}
            removable = max(updated, key=updated.get)
            if updated[removable] > removal_bound and removable != candidates[choice]:
                graph.remove_edge(*removable)
                if not nx.is_connected(graph):
                    graph.add_edge(*removable)

    edges = torch.tensor(list(graph.edges), dtype=torch.long).t().contiguous()
    output = data.clone()
    output.edge_index = torch.cat((edges, edges.flip(0)), dim=1)
    return output


def rewire_dataset(
    dataset: Sequence[Data],
    method: str,
    *,
    iterations: int,
    seed: int,
    cache_dir: str | Path | None = None,
    dataset_name: str = "dataset",
) -> list[Data]:
    if method not in {"fosr", "sdrf"}:
        raise ValueError("method must be 'fosr' or 'sdrf'")
    cache_path = None
    if cache_dir is not None:
        cache_path = Path(cache_dir) / f"{dataset_name.lower()}_{method}_i{iterations}_s{seed}.pt"
        if cache_path.exists():
            return torch.load(cache_path, weights_only=False)
    transform = fosr_rewire if method == "fosr" else sdrf_rewire
    output = [transform(graph, iterations=iterations, seed=seed + index) for index, graph in enumerate(dataset)]
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(output, cache_path)
    return output
