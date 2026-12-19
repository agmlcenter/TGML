import pickle

import pytest
import torch
from torch_geometric.data import Batch, Data

from scgnn.centrality import canonical_undirected_edges
from scgnn.layers import SpanningTreeConv
from scgnn.models import GraphClassifier, GraphRegressor


def _cycle_graph(n: int, feature_dim: int = 2) -> Data:
    src = torch.arange(n)
    dst = (src + 1) % n
    edge_index = torch.cat((torch.stack((src, dst)), torch.stack((dst, src))), dim=1)
    return Data(x=torch.randn(n, feature_dim), edge_index=edge_index, y=torch.tensor([float(n)]))


def test_zero_init_starts_from_uniform_conductance():
    torch.manual_seed(0)
    layer = SpanningTreeConv(4, 8, mode="spanning", log_domain=True, zero_init=True)
    x = torch.randn(6, 4)
    graph = _cycle_graph(6, 4)
    layer(x, graph.edge_index)
    # Uniform conductances on a cycle: every edge marginal is (n-1)/n by symmetry.
    assert torch.allclose(layer.last_conductance, torch.ones_like(layer.last_conductance))
    assert torch.allclose(layer.last_marginal, torch.full_like(layer.last_marginal, 5 / 6), atol=1e-9)


def test_log_domain_keeps_log_sensitivity_when_edges_are_on():
    # d(log w)/d(logit) is ~1 in the log domain but decays like 1/logit for softplus
    # once an edge is strongly "on"; spanning marginals depend only on log-ratios.
    torch.manual_seed(1)
    graph = _cycle_graph(8, 4)
    results = {}
    for log_domain in (False, True):
        layer = SpanningTreeConv(4, 4, mode="spanning", log_domain=log_domain)
        with torch.no_grad():
            layer.edge_mlp[-1].bias.fill_(6.0)
            layer.edge_mlp[-1].weight.mul_(0.1)
        # Break symmetry so marginals actually depend on the logits.
        features = graph.x.clone(); features[0] += 3.0
        layer(features, graph.edge_index).square().sum().backward()
        results[log_domain] = layer.edge_mlp[0].weight.grad.abs().sum().item()
    assert results[True] > 2 * results[False]


def test_log_domain_gradient_never_exactly_zero_when_saturated():
    layer = SpanningTreeConv(4, 4, mode="spanning", log_domain=True)
    graph = _cycle_graph(8, 4)
    with torch.no_grad():
        layer.edge_mlp[-1].bias.fill_(-30.0)  # far beyond the bound C=8
    features = graph.x.clone(); features[0] += 3.0
    layer(features, graph.edge_index).square().sum().backward()
    assert torch.isfinite(layer.edge_mlp[0].weight.grad).all()
    assert layer.edge_mlp[0].weight.grad.abs().sum() > 0


def test_stable_models_build_and_backprop_through_resistance():
    torch.manual_seed(2)
    batch = Batch.from_data_list([_cycle_graph(7), _cycle_graph(9)])
    for name in ("st_a_stable", "st_d_stable"):
        model = GraphRegressor(2, model=name, hidden_channels=8, num_layers=3, readout="add_mean_max")
        pred = model(batch)
        assert pred.shape == (2,)
        pred.sum().backward()
        mlps = [p.grad for n, p in model.named_parameters() if "edge_mlp.0.weight" in n]
        assert mlps and all(g is not None for g in mlps)
    # D-ST must hold exactly one conductance MLP; A-ST one per layer.
    d = GraphRegressor(2, model="st_d_stable", hidden_channels=8, num_layers=3)
    a = GraphRegressor(2, model="st_a_stable", hidden_channels=8, num_layers=3)
    count = lambda m: sum("edge_mlp.0.weight" in n for n, _ in m.named_parameters())
    assert (count(d), count(a)) == (1, 3)


def test_defaults_are_unchanged_for_legacy_models():
    layer = SpanningTreeConv(4, 4, mode="spanning")
    assert not layer.log_domain and layer.edge_mlp[-1].weight.abs().sum() > 0
    model = GraphClassifier(2, 2, model="st_d", hidden_channels=8, num_layers=3)
    assert model.model_name == "st_d"


def test_echo_loader_blocks_unknown_globals(tmp_path):
    from scgnn.echo import load_pt

    class Evil:
        def __reduce__(self):
            import os
            return (os.system, ("echo pwned",))

    path = tmp_path / "evil.pt"
    torch.save([Evil()], path)
    with pytest.raises((pickle.UnpicklingError, RuntimeError)):
        load_pt(path)


def test_safe_inverse_matches_cholesky_inverse_and_gradients(monkeypatch):
    from scgnn.centrality import spanning_centrality

    edges = torch.tensor([[0, 1, 2, 3, 0], [1, 2, 3, 4, 3]])
    results = []
    for flag in ("0", "1"):
        monkeypatch.setenv("SCGNN_SAFE_INVERSE", flag)
        weight = torch.tensor([0.5, 2.0, 1.0, 3.0, 0.7], dtype=torch.float64, requires_grad=True)
        marginal = spanning_centrality(edges, weight, 5).marginal
        marginal.square().sum().backward()
        results.append((marginal.detach(), weight.grad.clone()))
    assert torch.allclose(results[0][0], results[1][0], atol=1e-10)
    assert torch.allclose(results[0][1], results[1][1], atol=1e-8)


def test_stable_models_use_float64_structure():
    model = GraphRegressor(2, model="st_d_stable", hidden_channels=8, num_layers=3)
    assert model.layers[0].compute_dtype == torch.float64
    legacy = GraphRegressor(2, model="st_d", hidden_channels=8, num_layers=3)
    assert legacy.layers[0].compute_dtype is None
