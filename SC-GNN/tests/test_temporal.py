import torch

from scgnn.temporal import TrafficForecaster, TrafficWindowDataset


def test_traffic_windows_do_not_cross_split_boundaries():
    values = torch.arange(40 * 3 * 2, dtype=torch.float32).view(40, 3, 2)
    dataset = TrafficWindowDataset(values, 10, 30, history=4, horizon=3)
    first_x, first_y, _ = dataset[0]
    last_x, last_y, _ = dataset[len(dataset) - 1]
    assert torch.equal(first_x, values[10:14])
    assert torch.equal(first_y, values[14:17, :, 0])
    assert torch.equal(last_x, values[23:27])
    assert torch.equal(last_y, values[27:30, :, 0])


def test_all_temporal_models_have_expected_shape_and_finite_gradients():
    edges = torch.tensor([[0, 1, 2, 0], [1, 2, 3, 3]])
    weights, x = torch.tensor([1.0, 0.8, 0.6, 0.7]), torch.randn(2, 5, 4, 2)
    for name in ("gru", "gcn", "gat", "local_gate", "fixed_er", "st_a", "st_c", "st_d"):
        model = TrafficForecaster(4, 2, 3, edges, weights, model=name, hidden=8, layers=2, heads=2)
        output = model(x)
        assert output.shape == (2, 3, 4)
        output.square().mean().backward()
        assert all(parameter.grad is None or torch.isfinite(parameter.grad).all() for parameter in model.parameters())
