"""V11 controls must preserve fixed-RD predictions at initialization."""
import importlib.util
from pathlib import Path
import numpy as np
import pytest
import torch
from torch_geometric.loader import DataLoader
from scgnn.pair_resistance import PairGNN, build_pair_graph
from scgnn.pair_resistance_v11 import PairGNNV11, paired_model


def batch():
    adj = np.ones((6, 6)) - np.eye(6)
    return next(iter(DataLoader([build_pair_graph(adj, torch.ones(6))], batch_size=1)))


@pytest.mark.parametrize('mode', ['rd', 'rd_learned', 'rd_stopgrad', 'rd_local'])
def test_v11_initial_equivalence(mode):
    fixed = PairGNN('rd', hidden=16, layers=2, bond_types=1).eval()
    other = PairGNNV11(mode, hidden=16, layers=2, bond_types=1).eval()
    other.load_state_dict(fixed.state_dict(), strict=False)
    assert torch.allclose(fixed(batch()), other(batch()), atol=1e-5)


@pytest.mark.parametrize('mode', ['rd_learned', 'rd_stopgrad', 'rd_local'])
def test_v11_gradient_control(mode):
    m = PairGNNV11(mode, hidden=16, layers=2, bond_types=1).eval()
    m(batch()).sum().backward()
    grads = [p.grad for n, p in m.named_parameters() if 'conductance.2.weight' in n]
    if mode == 'rd_stopgrad': assert all(g is None for g in grads)
    else: assert sum(g.abs().sum() for g in grads) > 0


def test_v11_exact_capacity_match():
    count = lambda mode: sum(p.numel() for p in PairGNNV11(mode, hidden=16, layers=2).parameters())
    assert count('rd_local') == count('rd_learned') == count('rd_stopgrad')
    assert count('rd_pair_only') == count('rd') == count('rd_node_only')


def test_v11_feature_masks():
    for mode, field in [('rd_pair_only', 'node_res'), ('rd_node_only', 'pair_res')]:
        model = PairGNNV11(mode, hidden=16, layers=2, bond_types=1).eval()
        b = batch(); expected = model(b)
        setattr(b, field, torch.randn_like(getattr(b, field)) * 100)
        assert torch.equal(expected, model(b))


def test_v11_paired_initialization():
    fixed = paired_model('rd', 52, hidden=16, layers=2, bond_types=1).eval()
    for mode in ['rd_learned', 'rd_stopgrad', 'rd_local']:
        other = paired_model(mode, 52, hidden=16, layers=2, bond_types=1).eval()
        assert torch.allclose(fixed(batch()), other(batch()), atol=1e-5)
