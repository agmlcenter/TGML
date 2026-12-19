from __future__ import annotations

import networkx as nx
import torch
from torch_geometric.data import Batch

from scgnn.data import _cubic_bridge_graph, csl_splits, make_c3_expressivity_dataset, make_hard_bottleneck_dataset
from scgnn.layers import MultiHeadSpanningTreeConv, SpanningTreeConv, StructuralGateConv
from scgnn.models import GraphClassifier
from scgnn.rewiring import fosr_rewire, sdrf_rewire


def test_c3_pair_is_regular_1wl_indistinguishable_but_differs_in_bridges():
    bridgeless = nx.petersen_graph()
    bridged = _cubic_bridge_graph()
    assert len(bridgeless) == len(bridged) == 10
    assert set(dict(bridgeless.degree()).values()) == {3}
    assert set(dict(bridged.degree()).values()) == {3}
    assert len(list(nx.bridges(bridgeless))) == 0
    assert len(list(nx.bridges(bridged))) == 1
    # With constant initial colors, 1-WL assigns one identical color to every
    # vertex of both 3-regular graphs at every iteration.
    colors_a = [0] * 10
    colors_b = [0] * 10
    for _ in range(10):
        signatures_a = [(colors_a[u], tuple(sorted(colors_a[v] for v in bridgeless.neighbors(u)))) for u in bridgeless]
        signatures_b = [(colors_b[u], tuple(sorted(colors_b[v] for v in bridged.neighbors(u)))) for u in bridged]
        vocabulary = {signature: index for index, signature in enumerate(sorted(set(signatures_a + signatures_b)))}
        colors_a = [vocabulary[signature] for signature in signatures_a]
        colors_b = [vocabulary[signature] for signature in signatures_b]
        assert sorted(colors_a) == sorted(colors_b)


def test_multihead_spanning_attention_has_independent_gradients():
    torch.manual_seed(7)
    edges = torch.tensor([[0, 1, 2, 3, 0], [1, 2, 3, 0, 2]])
    directed = torch.cat((edges, edges.flip(0)), dim=1)
    layer = MultiHeadSpanningTreeConv(6, 12, heads=3).double()
    x = torch.randn(4, 6, dtype=torch.float64, requires_grad=True)
    output = layer(x, directed)
    assert output.shape == (4, 12)
    output.square().mean().backward()
    for head in layer.heads:
        assert head.edge_mlp[0].weight.grad is not None
    assert not torch.allclose(layer.heads[0].last_conductance, layer.heads[1].last_conductance)


def test_version_d_has_one_structural_factorization_layer():
    dataset = make_c3_expressivity_dataset(4, seed=2)
    batch = Batch.from_data_list(dataset)
    model = GraphClassifier(1, 2, model="st_d", hidden_channels=16, num_layers=3)
    assert sum(isinstance(layer, SpanningTreeConv) for layer in model.layers) == 1
    assert sum(isinstance(layer, StructuralGateConv) for layer in model.layers) == 2
    loss = model(batch).square().mean()
    loss.backward()
    assert model.layers[0].edge_mlp[0].weight.grad is not None


def test_periodic_refresh_has_two_factorizations_and_both_receive_gradients():
    dataset = make_c3_expressivity_dataset(4, seed=3)
    batch = Batch.from_data_list(dataset)
    model = GraphClassifier(1, 2, model="st_r", hidden_channels=16, num_layers=4)
    spanning = [layer for layer in model.layers if isinstance(layer, SpanningTreeConv)]
    assert len(spanning) == 2
    assert isinstance(model.layers[1], StructuralGateConv)
    assert isinstance(model.layers[3], StructuralGateConv)
    model(batch).square().mean().backward()
    assert all(layer.edge_mlp[0].weight.grad is not None for layer in spanning)


def test_spanning_marginal_mass_survives_message_passing_on_c3_pair():
    dataset = make_c3_expressivity_dataset(2, seed=2)
    by_label = {int(graph.y.item()): graph for graph in dataset}
    layer = SpanningTreeConv(1, 1, mode="fixed_er", normalize=False)
    with torch.no_grad():
        layer.self_linear.weight.zero_()
        layer.self_linear.bias.zero_()
        layer.message_linear.weight.fill_(1.0)
        left = layer(by_label[0].x, by_label[0].edge_index).sort(dim=0).values
        right = layer(by_label[1].x, by_label[1].edge_index).sort(dim=0).values
    assert not torch.allclose(left, right)


def test_c3_mean_max_readout_backpropagates_without_optional_scatter():
    batch = Batch.from_data_list(make_c3_expressivity_dataset(4, seed=8))
    model = GraphClassifier(
        1, 2, model="fixed_er", hidden_channels=8, num_layers=2,
        dropout=0.0, readout="mean_max",
    )
    logits = model(batch)
    assert logits.shape == (4, 2)
    logits.square().mean().backward()
    assert model.classifier[0].weight.grad is not None


def test_hard_synthetic_and_rewiring_pipelines():
    dataset = make_hard_bottleneck_dataset(4, community_size=12, signal_nodes=3, seed=4)
    graph = dataset[0]
    assert graph.num_node_features == 10
    original_edges = graph.edge_index.size(1)
    fosr = fosr_rewire(graph, iterations=2, seed=1)
    sdrf = sdrf_rewire(graph, iterations=2, seed=1)
    assert fosr.edge_index.size(1) == original_edges + 4
    assert sdrf.edge_index.size(1) >= original_edges


def test_csl_folds_are_balanced_disjoint_and_rotate():
    labels = torch.arange(10).repeat_interleave(15).numpy()
    splits = csl_splits(labels)
    seen_test = []
    for train, validation, test in splits:
        assert len(train) == 90 and len(validation) == 30 and len(test) == 30
        assert not (set(train) & set(validation))
        assert not (set(train) & set(test))
        assert not (set(validation) & set(test))
        assert torch.bincount(torch.as_tensor(labels[test]), minlength=10).tolist() == [3] * 10
        seen_test.extend(test.tolist())
    assert sorted(seen_test) == list(range(150))

