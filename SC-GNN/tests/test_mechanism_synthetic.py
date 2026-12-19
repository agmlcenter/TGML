import torch
from torch_geometric.loader import DataLoader

from scgnn.mechanism_synthetic import QueryGNNRegressor, QueryMarginalRegressor, make_theta_dataset, verify_analytic_targets


def test_theta_target_matches_exact_spanning_marginal():
    dataset = make_theta_dataset(8, 123)
    assert verify_analytic_targets(dataset) < 2e-5


def test_mechanism_ablation_models_backpropagate():
    batch = next(iter(DataLoader(make_theta_dataset(6, 321), batch_size=6)))
    for mode in ("local_weight", "fixed_spanning", "learned_spanning"):
        model = QueryMarginalRegressor(mode)
        prediction = model(batch)
        assert prediction.shape == (6,)
        loss = (prediction - batch.y.view(-1)).square().mean()
        loss.backward()
        assert torch.isfinite(loss)
    for mode in ("gcn", "gat"):
        model = QueryGNNRegressor(mode, hidden=16, layers=2)
        loss = (model(batch) - batch.y.view(-1)).square().mean()
        loss.backward()
        assert torch.isfinite(loss)
