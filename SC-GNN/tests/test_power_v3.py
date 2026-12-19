from __future__ import annotations

import torch
from torch_geometric.data import Batch, Data

from scgnn.centrality import canonical_undirected_edges, expand_undirected_values, spanning_centrality
from scgnn.power import precompute_er_gates
from scgnn.power_models import PowerGPSModel, PowerHybridModel, PowerModel
from scgnn.same_color import make_matched_same_color


def _graph() -> Data:
    unique = torch.tensor([[0, 1, 2, 0], [1, 2, 3, 3]])
    edge_index = torch.cat((unique, unique.flip(0)), dim=1)
    physical = torch.tensor([2.0, 0.5, 1.5, 0.8]).repeat(2)
    fixed, physical_gate = precompute_er_gates(edge_index, 4, physical)
    return Data(
        x=torch.randn(4, 4), edge_index=edge_index, edge_attr=torch.randn(8, 11),
        fixed_er_gate=fixed, physical_er_gate=physical_gate, physical_er_gate_clipped=physical_gate,
        pe=torch.rand(4, 8), y=torch.tensor([1]),
    )


def test_cached_er_gates_equal_direct_computation():
    graph = _graph()
    unique, _ = canonical_undirected_edges(graph.edge_index, graph.num_nodes)
    fixed = spanning_centrality(unique, torch.ones(unique.size(1)), graph.num_nodes).marginal
    direct = expand_undirected_values(graph.edge_index, unique, fixed, graph.num_nodes)
    assert torch.allclose(graph.fixed_er_gate, direct, atol=1e-6)


def test_all_v3_power_models_backpropagate():
    batch = Batch.from_data_list([_graph(), _graph()])
    names = [
        "gcn", "gat", "local_gate", "fixed_er", "physical_er_gate", "physical_er_feature",
        "st_a", "st_d", "st_r", "deep_st_a", "deep_st_d", "deep_st_r", "deep_physical_er_feature",
        "physical_er_feature_clipped",
    ]
    models = [PowerModel(4, 2, model=name, edge_channels=11, hidden_channels=16, num_layers=2) for name in names]
    models.append(PowerGPSModel(4, 2, edge_channels=11, hidden_channels=16, num_layers=2))
    models.append(PowerHybridModel(4, 2, edge_channels=11, hidden_channels=16, num_layers=2))
    for model in models:
        output = model(batch)
        loss = torch.nn.functional.cross_entropy(output, batch.y)
        loss.backward()
        assert output.shape == (2, 2)
        assert torch.isfinite(loss)


def test_same_color_exact_uncoloured_pairing():
    dataset = make_matched_same_color(n=24, k=10, count=12, seed=123)
    by_adjacency = {}
    for graph in dataset:
        adjacency = torch.zeros((24, 24), dtype=torch.uint8)
        adjacency[graph.edge_index[0], graph.edge_index[1]] = 1
        by_adjacency.setdefault(adjacency.numpy().tobytes(), []).append(int(graph.y.item()))
        assert int((~graph.edge_real).sum().item()) == 20  # directed form of k=10
    assert len(by_adjacency) == 6
    assert all(sorted(labels) == [0, 1] for labels in by_adjacency.values())
