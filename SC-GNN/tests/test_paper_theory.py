"""Checks for every formula and implementation claim made in paper/Manuscript.tex, Section 3 and Section 4.

CPU only, float64, a few seconds.
"""
from __future__ import annotations

import itertools

import networkx as nx
import numpy as np
import pytest
import torch

from scgnn.resistance_transformer import dense_resistance


def _edges(g: nx.Graph) -> torch.Tensor:
    return torch.tensor(sorted((min(u, v), max(u, v)) for u, v in g.edges()), dtype=torch.long).T


def _resistance(g: nx.Graph, weight: torch.Tensor) -> torch.Tensor:
    n = g.number_of_nodes()
    r, _, _ = dense_resistance(_edges(g), weight, torch.zeros(n, dtype=torch.long), 1, n)
    return r[0]


def _pinv(g: nx.Graph, w: np.ndarray) -> np.ndarray:
    n = g.number_of_nodes(); lap = np.zeros((n, n))
    for (u, v), we in zip(_edges(g).T.tolist(), w):
        lap[u, u] += we; lap[v, v] += we; lap[u, v] -= we; lap[v, u] -= we
    return np.linalg.pinv(lap)


def _incidence(n: int, e) -> np.ndarray:
    b = np.zeros(n); b[e[0]] = 1.0; b[e[1]] = -1.0
    return b


def test_gradcheck_dense_resistance_matches_finite_differences():
    g = nx.Graph([(0, 1), (1, 2), (2, 0), (2, 3), (3, 4), (4, 5), (5, 3), (5, 6)])   # two triangles, bridges
    m = g.number_of_edges()
    w = torch.exp(torch.randn(m, dtype=torch.float64, generator=torch.Generator().manual_seed(0)))
    w.requires_grad_(True)
    assert torch.autograd.gradcheck(lambda x: _resistance(g, x), (w,), eps=1e-6, atol=1e-8, rtol=1e-6)


@pytest.mark.parametrize("seed", range(3))
def test_closed_form_derivative_of_spanning_centrality(seed):
    """Proposition 1: d c_f / d w_e = delta_ef R_f - w_f R_ef^2."""
    g = nx.gnm_random_graph(8, 14, seed=seed)
    assert nx.is_connected(g)
    edges = _edges(g).T.tolist(); m = len(edges); n = g.number_of_nodes()
    w = torch.exp(torch.randn(m, dtype=torch.float64, generator=torch.Generator().manual_seed(seed)))
    w.requires_grad_(True)
    r = _resistance(g, w)
    c = torch.stack([w[i] * r[u, v] for i, (u, v) in enumerate(edges)])
    jac = torch.stack([torch.autograd.grad(c[f], w, retain_graph=True)[0] for f in range(m)])   # [f, e]
    lp = _pinv(g, w.detach().numpy())
    b = [_incidence(n, e) for e in edges]
    rt = np.array([[b[e] @ lp @ b[f] for f in range(m)] for e in range(m)])
    wn = w.detach().numpy()
    closed = np.array([[(rt[f, f] if e == f else 0.0) - wn[f] * rt[e, f] ** 2 for e in range(m)] for f in range(m)])
    assert np.allclose(jac.numpy(), closed, atol=1e-10)
    # Foster: sum_f c_f = n - 1, hence every column of the Jacobian sums to zero (Lemma 1).
    assert torch.isclose(c.sum(), torch.tensor(n - 1.0, dtype=torch.float64))
    assert np.allclose(closed.sum(axis=0), 0.0, atol=1e-10)


@pytest.mark.parametrize("k", [3, 4, 5, 6, 8])
def test_cycle_resistance_and_coupling(k):
    g = nx.cycle_graph(k); m = k
    w = torch.ones(m, dtype=torch.float64)
    r = _resistance(g, w)
    assert np.isclose(float(r[0, 1]), (k - 1) / k)
    lp = _pinv(g, np.ones(m)); edges = _edges(g).T.tolist()
    b = [_incidence(k, e) for e in edges]
    for e, f in itertools.combinations(range(m), 2):
        assert np.isclose(abs(b[e] @ lp @ b[f]), 1.0 / k)                  # |R_ef| = 1/k on C_k


@pytest.mark.parametrize("n", [4, 5, 6])
def test_complete_graph_resistance_and_coupling(n):
    g = nx.complete_graph(n); edges = _edges(g).T.tolist(); m = len(edges)
    r = _resistance(g, torch.ones(m, dtype=torch.float64))
    assert np.isclose(float(r[0, 1]), 2.0 / n)
    lp = _pinv(g, np.ones(m)); b = [_incidence(n, e) for e in edges]
    for e, f in itertools.combinations(range(m), 2):
        shared = len(set(edges[e]) & set(edges[f]))
        assert np.isclose(abs(b[e] @ lp @ b[f]), 1.0 / n if shared else 0.0)   # adjacent 1/n, disjoint 0


def test_bridge_has_unit_centrality_and_zero_self_sensitivity():
    g = nx.Graph([(0, 1), (1, 2), (2, 0), (2, 3)])
    w = torch.tensor([1.0, 1.0, 1.0, 3.0], dtype=torch.float64, requires_grad=True)
    r = _resistance(g, w)
    edges = _edges(g).T.tolist(); i = edges.index([2, 3])
    c = w[i] * r[2, 3]
    assert torch.isclose(c, torch.tensor(1.0, dtype=torch.float64))
    (grad,) = torch.autograd.grad(c, w)
    assert torch.allclose(grad, torch.zeros_like(grad), atol=1e-12)


def test_one_wl_example_c6_versus_two_triangles():
    """Both graphs are 2-regular (1-WL equivalent); resistance separates them."""
    r6 = _resistance(nx.cycle_graph(6), torch.ones(6, dtype=torch.float64))
    two = nx.disjoint_union(nx.cycle_graph(3), nx.cycle_graph(3))
    r33 = _resistance(two, torch.ones(6, dtype=torch.float64))
    assert np.isclose(float(r6[0, 1]), 5 / 6) and np.isclose(float(r33[0, 1]), 2 / 3)
