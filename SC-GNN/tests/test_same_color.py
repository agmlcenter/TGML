from __future__ import annotations

import numpy as np
import torch
from torch_geometric.loader import DataLoader

from scgnn.centrality import canonical_undirected_edges, spanning_centrality
from scgnn.same_color import (
    EPS_TRUE, OracleGateClassifier, _components, _dense_dataset, _generate_edges,
    make_cycle_barrier,
)


def test_same_color_generator_encodes_global_connectivity_label() -> None:
    rng = np.random.default_rng(7)
    for label, expected_components in ((0, 3), (1, 2)):
        for _ in range(8):
            edges = _generate_edges(40, 20, label, rng)
            assert _components(40, edges, real_only=False) == 1
            assert _components(40, edges, real_only=True) == expected_components
            assert sum(not real for real in edges.values()) == 20


def test_dense_same_color_dataset_is_balanced() -> None:
    x, adjacency, weights, labels = _dense_dataset(24, 8, 20, seed=3)
    assert x.shape == (20, 24, 4)
    assert np.allclose(adjacency, adjacency.transpose(0, 2, 1))
    assert all(any(np.isclose(value, expected) for expected in (0.0, 1e-4, 1.0)) for value in np.unique(weights))
    assert int(labels.sum()) == 10


def test_oracle_models_use_actual_structural_layers_and_backpropagate() -> None:
    from scgnn.same_color import make_unmatched_same_color

    batch = next(iter(DataLoader(make_unmatched_same_color(4, 24, 8, seed=9), batch_size=4)))
    for spanning in (False, True):
        model = OracleGateClassifier(4, spanning=spanning, hidden=8, layers=2)
        output = model(batch)
        loss = torch.nn.functional.cross_entropy(output, batch.y.view(-1))
        loss.backward()
        assert output.shape == (4, 2)
        assert torch.isfinite(output).all()
        assert any(parameter.grad is not None for parameter in model.parameters())


def _wl_histograms(left, right, rounds: int = 10):
    graphs = (left, right)
    colours = [[int(row.argmax()) for row in graph.x] for graph in graphs]
    histograms = []
    for _ in range(rounds + 1):
        histograms.append(tuple(sorted(np.bincount(value).tolist()) for value in colours))
        signatures = []
        for graph, values in zip(graphs, colours):
            adjacency = [[] for _ in range(graph.num_nodes)]
            for source, target in graph.edge_index.t().tolist(): adjacency[source].append(target)
            signatures.append([(values[node], tuple(sorted(values[other] for other in adjacency[node])))
                               for node in range(graph.num_nodes)])
        vocabulary = {signature: index for index, signature in enumerate(sorted(set(signatures[0] + signatures[1])))}
        colours = [[vocabulary[signature] for signature in graph_signatures] for graph_signatures in signatures]
    return histograms


def test_cycle_barrier_has_identical_coloured_wl_histograms() -> None:
    dataset = make_cycle_barrier(24, 200, seed=17)
    by_label = {label: [graph for graph in dataset if int(graph.y) == label] for label in (0, 1)}
    for left, right in zip(by_label[0], by_label[1]):
        histograms = _wl_histograms(left, right, rounds=10)
        assert all(pair[0] == pair[1] for pair in histograms)


def test_cycle_barrier_true_decoy_marginal_mass() -> None:
    for graph in make_cycle_barrier(24, 8, seed=23):
        unique, inverse = canonical_undirected_edges(graph.edge_index, graph.num_nodes)
        directed_weight = graph.oracle_weight[graph.edge_index[0] != graph.edge_index[1]]
        directed_real = graph.edge_real[graph.edge_index[0] != graph.edge_index[1]].float()
        weight = torch.zeros(unique.size(1)); count = torch.zeros_like(weight); real = torch.zeros_like(weight)
        weight.index_add_(0, inverse, directed_weight); count.index_add_(0, inverse, torch.ones_like(directed_weight))
        real.scatter_reduce_(0, inverse, directed_real, reduce="amax", include_self=True)
        finite_weight = weight / count
        marginal = spanning_centrality(unique, finite_weight, graph.num_nodes, compute_dtype=torch.float64).marginal
        expected = 1.0 if int(graph.y) == 0 else 2.0
        finite_mass = float(marginal[real < .5].sum())
        assert expected < finite_mass < expected + 1e-2
        limit_weight = finite_weight.clone(); limit_weight[real < .5] = 1e-8
        limit = spanning_centrality(unique, limit_weight, graph.num_nodes, compute_dtype=torch.float64).marginal
        assert abs(float(limit[real < .5].sum()) - expected) <= 1e-3
        assert torch.allclose((weight / count)[real < .5], torch.full_like(weight[real < .5], EPS_TRUE))
