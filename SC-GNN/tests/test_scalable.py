import torch
from torch_geometric.data import Batch, Data

from scgnn.centrality import spanning_centrality
from scgnn.pascal import PascalNodeClassifier
from scgnn.scalable import approximate_spanning_marginals


def _graph():
    return torch.tensor([[0, 0, 1, 1, 2, 2, 3, 4], [1, 4, 2, 4, 3, 5, 4, 5]])


def test_sparse_approximation_matches_exact_and_foster_mass():
    edges = _graph()
    weights = torch.tensor([0.7, 1.3, 0.9, 0.4, 1.1, 0.8, 1.4, 0.6])
    exact = spanning_centrality(edges, weights, 6).marginal
    approximate = approximate_spanning_marginals(
        edges, weights, 6, num_projections=512, cg_iterations=80, ridge=1e-7
    )
    assert torch.allclose(approximate.sum(), torch.tensor(5.0), atol=2e-3)
    assert torch.mean((approximate - exact).abs()) < 0.06


def test_sparse_approximation_is_differentiable_and_batch_stable():
    edges = _graph()
    weights = torch.ones(edges.size(1), requires_grad=True)
    marginal = approximate_spanning_marginals(edges, weights, 6, num_projections=32, cg_iterations=32)
    marginal.square().sum().backward()
    assert weights.grad is not None and torch.isfinite(weights.grad).all()

    shifted = edges + 6
    batched_edges = torch.cat((edges, shifted), dim=1)
    batch = torch.tensor([0] * 6 + [1] * 6)
    batched = approximate_spanning_marginals(
        batched_edges, torch.ones(batched_edges.size(1)), 12, node_batch=batch,
        num_projections=32, cg_iterations=32,
    )
    assert torch.allclose(batched[: edges.size(1)], marginal.detach(), atol=1e-5)
    assert torch.allclose(batched[edges.size(1) :], marginal.detach(), atol=1e-5)


def test_pascal_models_backpropagate_on_batched_graphs():
    undirected = _graph()
    directed = torch.cat((undirected, undirected.flip(0)), dim=1)
    graphs = [
        Data(x=torch.randn(6, 14), edge_index=directed, edge_attr=torch.randn(directed.size(1), 2), y=torch.randint(0, 4, (6,)))
        for _ in range(2)
    ]
    batch = Batch.from_data_list(graphs)
    for name in ("gcn", "gat", "gine", "local_gate", "fixed_er", "st_a", "st_c", "st_d"):
        model = PascalNodeClassifier(14, 2, 4, model=name, hidden=16, layers=2, heads=2, num_projections=4, cg_iterations=8)
        output = model(batch)
        assert output.shape == (12, 4)
        output.square().mean().backward()
        assert all(parameter.grad is None or torch.isfinite(parameter.grad).all() for parameter in model.parameters())
