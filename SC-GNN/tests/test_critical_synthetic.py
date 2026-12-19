import torch
from torch_geometric.loader import DataLoader
from torch_geometric.transforms import AddRandomWalkPE

from scgnn.critical_synthetic import GPSCriticalClassifier, make_critical_dataset
from scgnn.models import GraphClassifier


def test_critical_dataset_is_balanced_and_models_backpropagate():
    dataset = make_critical_dataset(10, 55)
    assert sum(int(graph.y) for graph in dataset) == 5
    transform = AddRandomWalkPE(walk_length=8, attr_name="pe")
    dataset = [transform(graph) for graph in dataset]
    batch = next(iter(DataLoader(dataset, batch_size=10)))
    models = [
        GraphClassifier(2, 2, model="st_a", hidden_channels=16, num_layers=2, readout="mean_max"),
        GraphClassifier(2, 2, model="st_d", hidden_channels=16, num_layers=2, readout="mean_max"),
        GPSCriticalClassifier(hidden=16, layers=2),
    ]
    for model in models:
        loss = torch.nn.functional.cross_entropy(model(batch), batch.y.view(-1))
        loss.backward()
        assert torch.isfinite(loss)
