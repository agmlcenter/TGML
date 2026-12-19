from __future__ import annotations

import collections
import random

import torch

from scgnn.centrality import spanning_centrality
from scgnn.layers import SpanningTreeConv


def sample_weighted_tree(num_nodes: int, edges: torch.Tensor, weights: torch.Tensor, rng: random.Random) -> set[int]:
    adjacency: list[list[tuple[int, int, float]]] = [[] for _ in range(num_nodes)]
    for index, ((u, v), weight) in enumerate(zip(edges.t().tolist(), weights.tolist())):
        adjacency[u].append((v, index, weight))
        adjacency[v].append((u, index, weight))
    root = rng.randrange(num_nodes)
    in_tree = {root}
    selected: set[int] = set()
    while len(in_tree) < num_nodes:
        start = next(node for node in range(num_nodes) if node not in in_tree)
        path_nodes = [start]
        path_edges: list[int] = []
        position = {start: 0}
        current = start
        while current not in in_tree:
            choices = adjacency[current]
            total = sum(item[2] for item in choices)
            threshold = rng.random() * total
            cumulative = 0.0
            chosen = choices[-1]
            for candidate in choices:
                cumulative += candidate[2]
                if cumulative >= threshold:
                    chosen = candidate
                    break
            nxt, edge_id, _ = chosen
            if nxt in position:
                cut = position[nxt]
                for removed in path_nodes[cut + 1:]:
                    position.pop(removed, None)
                path_nodes = path_nodes[:cut + 1]
                path_edges = path_edges[:cut]
            else:
                path_edges.append(edge_id)
                path_nodes.append(nxt)
                position[nxt] = len(path_nodes) - 1
            current = nxt
        selected.update(path_edges)
        in_tree.update(path_nodes)
    return selected


def test_foster_connected_and_disconnected():
    connected = torch.tensor([[0, 1, 2, 3, 0, 1], [1, 2, 3, 0, 2, 3]])
    result = spanning_centrality(connected, torch.tensor([0.7, 1.2, 2.0, 0.9, 1.5, 0.8]), 4)
    assert torch.allclose(result.marginal.sum(), torch.tensor(3.0), atol=1e-5)
    disconnected = torch.tensor([[0, 1, 3], [1, 2, 4]])
    result = spanning_centrality(disconnected, torch.ones(3), 5)
    assert torch.allclose(result.marginal.sum(), torch.tensor(3.0), atol=1e-6)


def test_bridge_and_bounds():
    edges = torch.tensor([[0, 1, 2, 2], [1, 2, 0, 3]])
    result = spanning_centrality(edges, torch.tensor([0.8, 1.1, 2.0, 0.4]), 4)
    assert torch.all((result.marginal >= -1e-7) & (result.marginal <= 1.0 + 1e-6))
    assert torch.allclose(result.marginal[-1], torch.tensor(1.0), atol=1e-6)


def test_extreme_conductance_range_has_stable_cholesky_and_gradients():
    edges = torch.tensor([[0, 1, 2, 3, 0], [1, 2, 3, 4, 4]])
    weights = torch.tensor([20.0, 20.0, 1e-4, 20.0, 20.0], requires_grad=True)
    result = spanning_centrality(edges, weights, 5, compute_dtype=torch.float32)
    assert torch.isfinite(result.marginal).all()
    assert torch.all(result.marginal >= 0)
    result.marginal.square().sum().backward()
    assert weights.grad is not None
    assert torch.isfinite(weights.grad).all()


def test_batched_cholesky_matches_individual_graphs():
    first_edges = torch.tensor([[0, 1, 2, 0], [1, 2, 0, 3]])
    second_edges = torch.tensor([[0, 1, 2, 2], [1, 2, 0, 3]])
    first_weight = torch.tensor([0.4, 0.8, 1.3, 0.7], requires_grad=True)
    second_weight = torch.tensor([1.2, 0.3, 0.9, 1.7], requires_grad=True)
    separate = torch.cat((
        spanning_centrality(first_edges, first_weight, 4).marginal,
        spanning_centrality(second_edges, second_weight, 4).marginal,
    ))
    batched_edges = torch.cat((first_edges, second_edges + 4), dim=1)
    batched_weight = torch.cat((first_weight, second_weight))
    batched = spanning_centrality(batched_edges, batched_weight, 8).marginal
    assert torch.allclose(batched, separate, atol=1e-6)
    assert torch.autograd.grad(batched.square().sum(), (first_weight, second_weight))[0] is not None


def test_scale_invariance_and_layer_symmetry():
    edges = torch.tensor([[0, 1, 2, 0], [1, 2, 0, 3]])
    weights = torch.tensor([0.4, 0.7, 1.3, 0.9])
    first = spanning_centrality(edges, weights, 4).marginal
    second = spanning_centrality(edges.flip(0), weights * 17.0, 4).marginal
    assert torch.allclose(first, second, atol=1e-5)
    torch.manual_seed(4)
    layer = SpanningTreeConv(5, 3).double()
    x = torch.randn(4, 5, dtype=torch.float64)
    directed = torch.cat((edges, edges.flip(0)), dim=1)
    assert torch.allclose(layer(x, directed), layer(x, directed.flip(0)), atol=1e-9)


def test_gradcheck_and_closed_form_derivative():
    edges = torch.tensor([[0, 1, 2, 0, 1], [1, 2, 0, 3, 3]])
    weights = torch.tensor([0.9, 1.2, 0.6, 1.4, 0.8], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda value: spanning_centrality(edges, value, 4).marginal, (weights,), eps=1e-6, atol=2e-4)
    result = spanning_centrality(edges, weights, 4)
    jacobian = torch.autograd.functional.jacobian(lambda value: spanning_centrality(edges, value, 4).marginal, weights)
    # d c_e / d log(w_f) = delta_ef*c_e - w_e*w_f*(b_e^T L^+ b_f)^2
    # The diagonal simplifies to c_e - c_e^2.
    log_jacobian_diagonal = jacobian.diagonal() * weights
    expected = result.marginal.detach() * (1.0 - result.marginal.detach())
    assert torch.allclose(log_jacobian_diagonal, expected, atol=2e-6)


def test_wilson_sampling_matches_exact_marginals():
    edges = torch.tensor([[0, 1, 2, 3, 0, 1], [1, 2, 3, 0, 2, 3]])
    weights = torch.tensor([0.7, 1.3, 0.9, 1.8, 0.6, 1.1], dtype=torch.float64)
    exact = spanning_centrality(edges, weights, 4).marginal
    counts = collections.Counter()
    rng = random.Random(19)
    samples = 12000
    for _ in range(samples):
        counts.update(sample_weighted_tree(4, edges, weights, rng))
    empirical = torch.tensor([counts[i] / samples for i in range(edges.size(1))], dtype=torch.float64)
    assert torch.max(torch.abs(empirical - exact)).item() < 0.025

