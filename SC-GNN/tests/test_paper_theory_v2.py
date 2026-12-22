"""Numerical checks for the additional theory in paper/Manuscript_v2.tex (Sections 3.3-3.6).

CPU only, float64, a few seconds.  Every theorem, proposition and worked example of the manuscript that
is not already covered by tests/test_paper_theory.py is checked here against brute force.
"""
from __future__ import annotations

import itertools

import networkx as nx
import numpy as np
import pytest
import torch

from scgnn.resistance_transformer import dense_resistance
from scgnn.same_color import make_cycle_barrier


# ----------------------------------------------------------------------------------------------- helpers
def edge_list(g: nx.Graph) -> list[tuple[int, int]]:
    return sorted((min(u, v), max(u, v)) for u, v in g.edges())


def laplacian(n: int, edges, w) -> np.ndarray:
    lap = np.zeros((n, n))
    for (u, v), we in zip(edges, w):
        lap[u, u] += we; lap[v, v] += we; lap[u, v] -= we; lap[v, u] -= we
    return lap


def incidence(n: int, edges) -> np.ndarray:
    b = np.zeros((len(edges), n))
    for i, (u, v) in enumerate(edges):
        b[i, u], b[i, v] = 1.0, -1.0
    return b


def transfer_matrix(n: int, edges, w) -> np.ndarray:
    """Pi = W^{1/2} B L^+ B^T W^{1/2}: the transfer-current (cut-space projection) matrix."""
    b = incidence(n, edges); sw = np.sqrt(np.asarray(w, dtype=float))
    return sw[:, None] * (b @ np.linalg.pinv(laplacian(n, edges, w)) @ b.T) * sw[None, :]


def response_operator(n: int, edges, w) -> np.ndarray:
    pi = transfer_matrix(n, edges, w)
    return (pi * pi) / np.diag(pi)[:, None]


def resistance_torch(n: int, edges, w: torch.Tensor) -> torch.Tensor:
    e = torch.tensor(edges, dtype=torch.long).T
    r, _, _ = dense_resistance(e, w, torch.zeros(n, dtype=torch.long), 1, n)
    return r[0]


def spanning_trees(n: int, edges):
    for subset in itertools.combinations(range(len(edges)), n - 1):
        t = nx.Graph(); t.add_nodes_from(range(n)); t.add_edges_from(edges[i] for i in subset)
        if nx.is_connected(t):
            yield subset


def random_connected(n: int, m: int, seed: int) -> nx.Graph:
    for s in range(seed, seed + 200):
        g = nx.gnm_random_graph(n, m, seed=s)
        if nx.is_connected(g):
            return g
    raise RuntimeError("no connected sample")


# ------------------------------------------------------------------ Theorem 5: the response operator T
@pytest.mark.parametrize("seed", range(4))
def test_response_operator_is_minus_log_jacobian_and_row_stochastic(seed):
    g = random_connected(8, 13, seed); edges = edge_list(g); n, m = 8, len(edges)
    rng = np.random.default_rng(seed); s = rng.normal(0, 1.0, m)
    w = torch.tensor(np.exp(s), dtype=torch.float64, requires_grad=True)
    r = resistance_torch(n, edges, w)
    log_r = torch.log(torch.stack([r[u, v] for u, v in edges]))
    jac = torch.stack([torch.autograd.grad(log_r[i], w, retain_graph=True)[0] for i in range(m)]).numpy()
    jac_log = jac * np.exp(s)[None, :]                              # d log R_e / d log w_f
    t = response_operator(n, edges, np.exp(s))
    assert np.allclose(jac_log, -t, atol=1e-10)
    assert np.all(t >= -1e-14) and np.allclose(t.sum(1), 1.0, atol=1e-12)
    assert np.isclose(np.trace(t), n - 1, atol=1e-10)               # Foster: tr T = n - 1
    eig = np.linalg.eigvals(t)
    assert np.allclose(eig.imag, 0, atol=1e-9) and eig.real.min() > -1e-10 and eig.real.max() < 1 + 1e-10


@pytest.mark.parametrize("seed", range(3))
def test_response_operator_spanning_tree_interpretation(seed):
    """T_ee = P(e in T);  T_ef = P(f in T) - P(f in T | e in T) for f != e  (weighted spanning trees)."""
    g = random_connected(6, 9, seed); edges = edge_list(g); n, m = 6, len(edges)
    w = np.exp(np.random.default_rng(seed).normal(0, 0.7, m))
    trees = list(spanning_trees(n, edges)); weight = np.array([np.prod(w[list(t)]) for t in trees])
    weight /= weight.sum()
    member = np.zeros((len(trees), m)); [member.__setitem__((i, list(t)), 1.0) for i, t in enumerate(trees)]
    p = weight @ member                                             # P(e in T)
    joint = (member * weight[:, None]).T @ member                   # P(e, f in T)
    t = response_operator(n, edges, w)
    assert np.allclose(np.diag(t), p, atol=1e-10)
    for e, f in itertools.permutations(range(m), 2):
        assert np.isclose(t[e, f], p[f] - joint[e, f] / p[e], atol=1e-10)


def test_response_operator_is_identity_exactly_on_trees():
    g = nx.random_labeled_tree(9, seed=3) if hasattr(nx, "random_labeled_tree") else nx.random_tree(9, seed=3)
    edges = edge_list(g); w = np.exp(np.random.default_rng(0).normal(0, 1, len(edges)))
    assert np.allclose(response_operator(9, edges, w), np.eye(len(edges)), atol=1e-10)
    g.add_edge(*next(iter(nx.non_edges(g)))); edges = edge_list(g)
    assert not np.allclose(response_operator(9, edges, np.ones(len(edges))), np.eye(len(edges)), atol=1e-3)


@pytest.mark.parametrize("k", [3, 4, 5, 6, 9])
def test_response_spectrum_on_cycles(k):
    edges = edge_list(nx.cycle_graph(k)); eig = np.sort(np.linalg.eigvals(response_operator(k, edges, np.ones(k))).real)
    assert np.isclose(eig[-1], 1.0) and np.allclose(eig[:-1], (k - 2) / (k - 1), atol=1e-10)


@pytest.mark.parametrize("n", [4, 5, 6, 7])
def test_response_spectrum_on_complete_graphs(n):
    edges = edge_list(nx.complete_graph(n)); m = len(edges)
    eig = np.sort(np.linalg.eigvals(response_operator(n, edges, np.ones(m))).real)[::-1]
    expected = np.r_[1.0, np.full(n - 1, 0.5), np.full(n * (n - 3) // 2, 1.0 / n)]
    assert np.allclose(eig, expected, atol=1e-10)


@pytest.mark.parametrize("r", [4, 5])
def test_own_gain_of_an_edge_inside_a_clique_is_at_most_two_over_r(r):
    g = nx.complete_graph(r); g.add_edges_from([(0, r), (r, r + 1), (r + 1, 1), (2, r + 2)])   # clique + extras
    edges = edge_list(g); n = g.number_of_nodes(); t = response_operator(n, edges, np.ones(len(edges)))
    for i, (u, v) in enumerate(edges):
        if u < r and v < r:
            assert t[i, i] <= 2.0 / r + 1e-12


# ------------------------------------------------------- Proposition 6: energy fractions for any pair
@pytest.mark.parametrize("seed", range(3))
def test_pair_log_sensitivities_are_energy_fractions(seed):
    g = random_connected(8, 12, seed); edges = edge_list(g); n, m = 8, len(edges)
    s = np.random.default_rng(seed).normal(0, 1, m)
    w = torch.tensor(np.exp(s), dtype=torch.float64, requires_grad=True)
    r = resistance_torch(n, edges, w); lp = np.linalg.pinv(laplacian(n, edges, np.exp(s))); b = incidence(n, edges)
    for u, v in [(0, 5), (2, 7), (1, 3)]:
        (grad,) = torch.autograd.grad(torch.log(r[u, v]), w, retain_graph=True)
        buv = np.zeros(n); buv[u], buv[v] = 1, -1
        potential_drop = b @ lp @ buv                                # voltage across each edge for a unit u-v flow
        energy = np.exp(s) * potential_drop ** 2                     # w_f * (voltage)^2 = (current)^2 / w_f
        frac = energy / (buv @ lp @ buv)
        assert np.isclose(frac.sum(), 1.0) and np.all(frac >= 0)
        assert np.allclose(-(grad.numpy() * np.exp(s)), frac, atol=1e-10)


# -------------------------------------------- Theorem 7: learned conductances are a tied local rescaling
@pytest.mark.parametrize("seed", range(5))
def test_learned_resistance_is_a_geometric_mean_rescaling_of_fixed_resistance(seed):
    g = random_connected(9, 15, seed); edges = edge_list(g); n, m = 9, len(edges)
    rng = np.random.default_rng(seed); clip = 2.0
    s = np.clip(rng.normal(0, 1.5, m), -clip, clip)
    r1 = np.linalg.pinv(laplacian(n, edges, np.ones(m))); rw = np.linalg.pinv(laplacian(n, edges, np.exp(s)))
    for u, v in itertools.combinations(range(n), 2):
        b = np.zeros(n); b[u], b[v] = 1, -1
        log_scale = np.log(b @ r1 @ b) - np.log(b @ rw @ b)          # R(w) = R(1) / scale
        assert s.min() - 1e-10 <= log_scale <= s.max() + 1e-10       # scale is a weighted geometric mean of w
    s2 = s + rng.normal(0, 0.3, m); rw2 = np.linalg.pinv(laplacian(n, edges, np.exp(s2)))
    for u, v in itertools.combinations(range(n), 2):                # 1-Lipschitz in the sup norm
        b = np.zeros(n); b[u], b[v] = 1, -1
        assert abs(np.log(b @ rw @ b) - np.log(b @ rw2 @ b)) <= np.abs(s - s2).max() + 1e-10


# --------------------------------------------------- Proposition 8: walk expansion and RRWP truncation
def walk_terms(adj: np.ndarray, steps: int) -> np.ndarray:
    """rho_t(u,v) = P^t_uu/d_u + P^t_vv/d_v - 2 P^t_uv/d_v for t = 0..steps-1."""
    d = adj.sum(1); p = adj / d[:, None]; out = []; pt = np.eye(len(adj))
    for _ in range(steps):
        q = pt / d[None, :]                                          # q_uv = P^t_uv / d_v  (symmetric)
        out.append(np.diag(q)[:, None] + np.diag(q)[None, :] - 2 * q); pt = pt @ p
    return np.stack(out)


@pytest.mark.parametrize("name", ["nonbipartite", "bipartite"])
def test_walk_expansion_and_truncation_bound(name):
    g = random_connected(10, 16, 1) if name == "nonbipartite" else nx.cycle_graph(10)
    if name == "bipartite":
        g.add_edges_from([(0, 5), (2, 7)])                           # odd distance chords keep it bipartite
        assert nx.is_bipartite(g)
    adj = nx.to_numpy_array(g, nodelist=range(10)); n = 10
    lp = np.linalg.pinv(np.diag(adj.sum(1)) - adj); diag = np.diag(lp)
    r = diag[:, None] + diag[None, :] - 2 * lp
    d = adj.sum(1); mu = np.linalg.eigvalsh(adj / np.sqrt(np.outer(d, d)))
    mu_tilde = max(abs(x) for x in mu if abs(abs(x) - 1) > 1e-9)
    for k in (3, 6, 12, 20):
        rho = walk_terms(adj, k + 1); r_hat = 0.5 * (rho[:k].sum(0) + rho[:k + 1].sum(0))
        off = ~np.eye(n, dtype=bool)
        assert np.all(np.abs(r - r_hat)[off] <= mu_tilde ** k * (1 + mu_tilde) / 2 * r[off] + 1e-12)
    if name == "nonbipartite":
        assert np.allclose(walk_terms(adj, 4000).sum(0), r, atol=1e-8)


def test_regular_graph_walk_expansion_counts_triangles_at_second_order():
    g = nx.random_regular_graph(4, 12, seed=5); adj = nx.to_numpy_array(g, nodelist=range(12)); d = 4
    rho = walk_terms(adj, 3); a2 = adj @ adj
    for u, v in g.edges():
        triangles = len(set(g[u]) & set(g[v]))
        assert np.isclose(rho[0][u, v], 2 / d) and np.isclose(rho[1][u, v], -2 / d ** 2)
        assert np.isclose(rho[2][u, v], (a2[u, u] + a2[v, v]) / d ** 3 - 2 * triangles / d ** 3)


# ---------------------------------------------------------- Section 3.1: connected 1-WL counterexample
def colour_refinement(g: nx.Graph, rounds: int = 20):
    colour = {v: 0 for v in g}
    for _ in range(rounds):
        colour = {v: hash((colour[v], tuple(sorted(colour[u] for u in g[v])))) for v in g}
    return sorted(colour.values())


def test_decalin_and_bicyclopentyl_are_1wl_equivalent_but_resistance_separates_them():
    decalin = nx.Graph([(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0), (0, 6), (6, 7), (7, 8), (8, 9), (9, 5)])
    bicyclo = nx.Graph([(0, 1), (1, 2), (2, 3), (3, 4), (4, 0), (5, 6), (6, 7), (7, 8), (8, 9), (9, 5), (0, 5)])
    assert nx.is_connected(decalin) and nx.is_connected(bicyclo) and not nx.is_isomorphic(decalin, bicyclo)
    assert colour_refinement(decalin) == colour_refinement(bicyclo)
    def centralities(g):
        edges = edge_list(g); return np.sort(np.diag(transfer_matrix(10, edges, np.ones(len(edges)))))
    c1, c2 = centralities(decalin), centralities(bicyclo)
    assert c1.max() < 1 - 1e-6 and np.isclose(c2.max(), 1.0)        # only bicyclopentyl has a bridge
    assert np.isclose(c1.sum(), 9) and np.isclose(c2.sum(), 9)      # Foster


def test_foster_componentwise_on_disconnected_graph():
    g = nx.disjoint_union(nx.cycle_graph(3), nx.cycle_graph(3)); edges = edge_list(g)
    r = resistance_torch(6, edges, torch.ones(6, dtype=torch.float64))
    c = sum(float(r[u, v]) for u, v in edges)
    assert np.isclose(c, 6 - 2)                                     # n - kappa


# ----------------------------------------------------------- Section 3.6: the coloured cycle task
def task_graph(data):
    ei = data.edge_index.numpy(); n = data.x.size(0)
    real = {}
    for (u, v), flag in zip(ei.T.tolist(), data.edge_real.tolist()):
        real[(min(u, v), max(u, v))] = bool(flag)
    edges = sorted(real); return n, edges, np.array([real[e] for e in edges]), data.x.argmax(1).numpy(), int(data.y)


def test_cycle_task_is_an_equitable_partition_in_both_classes():
    """Every node has two neighbours of its own colour and one of the other colour: Proposition 9."""
    for data in make_cycle_barrier(32, 8, seed=1):
        n, edges, real, colour, _ = task_graph(data)
        same = np.zeros(n, int); other = np.zeros(n, int)
        for (u, v) in edges:
            if colour[u] == colour[v]:
                same[u] += 1; same[v] += 1
            else:
                other[u] += 1; other[v] += 1
        assert np.all(same == 2) and np.all(other == 1)
        assert all(colour[u] == colour[v] for (u, v), r in zip(edges, real) if r)          # real = same colour
        assert all(colour[u] != colour[v] for (u, v), r in zip(edges, real) if not r)      # decoy = cross colour


def test_decoy_centrality_sum_tends_to_components_minus_one_and_derivative_is_variance():
    """Proposition 10 on a brute-forceable instance (n = 8): E[X] -> kappa - 1, dE[X]/dlog eps = Var[X]."""
    for data in make_cycle_barrier(8, 4, seed=2):
        n, edges, real, _, label = task_graph(data); kappa = 2 + label
        trees = list(spanning_trees(n, edges)); decoys = np.array([sum(not real[i] for i in t) for t in trees])
        assert decoys.min() == kappa - 1
        def moments(eps):
            wt = eps ** decoys.astype(float); wt /= wt.sum(); mean = wt @ decoys
            return mean, wt @ (decoys - mean) ** 2
        for eps in (1.0, 0.3, 1e-2):
            w = np.where(real, 1.0, eps); c = np.diag(transfer_matrix(n, edges, w))
            mean, var = moments(eps)
            assert np.isclose(c[~real].sum(), mean, atol=1e-9)                              # sum of decoy c = E[X]
            h = 1e-5; up, _ = moments(eps * np.exp(h)); down, _ = moments(eps * np.exp(-h))
            assert np.isclose((up - down) / (2 * h), var, atol=1e-6)
        assert abs(moments(1e-6)[0] - (kappa - 1)) < 1e-4


@pytest.mark.parametrize("n", [8, 12])
def test_first_order_decoy_excess_in_class_zero_is_exactly_n2_minus_4_over_24(n):
    """Proposition 10(iii): for class 0 and EVERY matching, E[X] = 1 + eps (n^2 - 4)/24 + O(eps^2)."""
    for data in make_cycle_barrier(n, 6, seed=n):
        nn, edges, real, _, label = task_graph(data)
        if label != 0:
            continue
        trees = list(spanning_trees(nn, edges)); decoys = np.array([sum(not real[i] for i in t) for t in trees])
        n0, n1 = int((decoys == 1).sum()), int((decoys == 2).sum()); h = n // 2
        assert n0 == h ** 3 and n1 * 6 == h ** 3 * (h ** 2 - 1)
        assert np.isclose(n1 / n0, (n ** 2 - 4) / 24)


# ------------------------------------------- Theorem 3(vi) and Corollary 7 of the Computing manuscript
@pytest.mark.parametrize("seed", range(12))
def test_response_operator_is_invertible_and_resistances_determine_conductances(seed):
    rng = np.random.default_rng(seed); n = 7
    edges = edge_list(random_connected(n, 11, seed)); w = np.exp(rng.normal(size=len(edges)))
    assert np.linalg.eigvals(response_operator(n, edges, w)).real.min() > 1e-6
    b = incidence(n, edges); b = b if b.shape[0] == len(edges) else b.T
    target = np.log(np.diag(b @ np.linalg.pinv(laplacian(n, edges, w)) @ b.T)); s = np.zeros(len(edges))
    for _ in range(400):                                             # damped Newton from unit conductances
        cur = np.log(np.diag(b @ np.linalg.pinv(laplacian(n, edges, np.exp(s))) @ b.T))
        step = np.linalg.solve(response_operator(n, edges, np.exp(s)), cur - target)
        s = s + step * min(1.0, 0.5 / np.abs(step).max())
        if np.abs(step).max() < 1e-12:
            break
    assert np.allclose(s, np.log(w), atol=1e-7)


def test_response_operator_is_singular_with_parallel_edges():
    edges = [(0, 1), (0, 1), (1, 2), (0, 2)]
    assert abs(np.linalg.det(response_operator(3, edges, np.array([1.0, 2.0, 1.5, 0.7])))) < 1e-12


@pytest.mark.parametrize("seed", range(12))
def test_average_distance_from_separate_rescaling_of_edges(seed):
    rng = np.random.default_rng(100 + seed); n = 8; m = 8 + seed % 6
    edges = edge_list(random_connected(n, m, seed)); m = len(edges); s = rng.normal(size=m) * 1.5
    x, q = np.polynomial.legendre.leggauss(60)
    bar = sum(qi / 2 * response_operator(n, edges, np.exp((xi + 1) / 2 * s)) for xi, qi in zip(x, q))
    assert np.isclose(np.abs(bar - np.eye(m)).sum(), 2 * (m - n + 1), atol=1e-8)
    b = incidence(n, edges); b = b if b.shape[0] == m else b.T
    log_r = lambda w: np.log(np.diag(b @ np.linalg.pinv(laplacian(n, edges, w)) @ b.T))
    gap = np.abs(log_r(np.exp(s)) - log_r(np.ones(m)) + s)
    assert gap.sum() <= (m - n + 1) * (s.max() - s.min()) + 1e-8


@pytest.mark.parametrize("n", [12, 16])
def test_decoy_sum_bound_and_threshold_for_all_conductances(n):
    for data in make_cycle_barrier(n, 6, seed=n):
        nn, edges, real, kappa, label = task_graph(data)
        for eps in (1e-3, 24 / (n * n - 4), 0.3, 1.0, 5.0):
            total = np.diag(transfer_matrix(nn, edges, np.where(real, 1.0, eps)))[~real].sum()
            if label == 0:
                assert total < 1 + eps * (n * n - 4) / 24
            else:
                assert total >= 2 - 1e-9
