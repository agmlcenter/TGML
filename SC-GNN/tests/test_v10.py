"""V10 tests: exact preprocessing, labels of the published benchmark, batching, model equivalences, rules."""
from __future__ import annotations

import copy
import importlib.util
import math
import sys
from pathlib import Path

import networkx as nx
import numpy as np
import pytest
import torch
from torch_geometric.loader import DataLoader

from scgnn.count_data import FILES, load_counting
from scgnn.pair_resistance import MODES, PairGNN, build_pair_graph, exact_resistance

ROOT = Path(__file__).resolve().parents[1]
COUNT_ROOT = ROOT / "data" / "count_v10"


def _random_graph(n, p, seed):
    g = nx.gnp_random_graph(n, p, seed=seed)
    return nx.to_numpy_array(g, nodelist=range(n)), g


def _summarizer():
    spec = importlib.util.spec_from_file_location("summarize_v10", ROOT / "scripts" / "summarize_v10.py")
    module = importlib.util.module_from_spec(spec); sys.path.insert(0, str(ROOT / "scripts")); spec.loader.exec_module(module)
    return module


def test_exact_resistance_matches_networkx_including_disconnected():
    adj, g = _random_graph(14, 0.2, 3)
    adj = np.pad(adj, ((0, 3), (0, 3)))                       # 3 extra nodes: an isolated node and an edge
    adj[15, 16] = adj[16, 15] = 1.0
    g = nx.from_numpy_array(adj)
    r, diag, labels = exact_resistance(adj)
    for comp in nx.connected_components(g):
        sub = g.subgraph(comp)
        for u in comp:
            for v in comp:
                expected = 0.0 if u == v else nx.resistance_distance(sub, u, v)
                assert r[u, v] == pytest.approx(expected, abs=1e-8)
    a, b = next(iter(nx.connected_components(g))), [14]
    assert math.isinf(r[next(iter(a)), b[0]])
    assert r[15, 16] == pytest.approx(1.0) and diag[14] == 0.0


def test_pair_graph_distances_pairs_and_features():
    adj, g = _random_graph(25, 0.12, 7)
    data = build_pair_graph(adj, torch.zeros(25), hops=2)
    spd = dict(nx.all_pairs_shortest_path_length(g))
    expected = {(u, v) for u in spd for v, d in spd[u].items() if 1 <= d <= 2}
    got = set(map(tuple, data.pair_index.t().tolist()))
    assert got == expected
    r, _, _ = exact_resistance(adj)
    for (u, v), d, feats, bond in zip(data.pair_index.t().tolist(), data.pair_spd.tolist(), data.pair_res, data.pair_bond.tolist()):
        assert d == spd[u][v] and bond == int(adj[u, v])
        assert feats[0].item() == pytest.approx(r[u, v], rel=1e-5)
        assert feats[1].item() == pytest.approx(1 / (1 + r[u, v]), rel=1e-5)
    assert data.edge_index.size(1) == int(adj.sum())


def test_bridge_has_unit_resistance_spanning_centrality():
    g = nx.cycle_graph(4); g.add_edge(0, 4)                    # 4-cycle plus a pendant (bridge)
    data = build_pair_graph(nx.to_numpy_array(g), torch.zeros(5))
    pairs = {tuple(p): f for p, f in zip(data.pair_index.t().tolist(), data.pair_res)}
    assert pairs[(0, 4)][0].item() == pytest.approx(1.0)       # bridge: in every spanning tree
    assert pairs[(0, 1)][0].item() == pytest.approx(0.75)      # edge of an isolated 4-cycle: (k-1)/k


@pytest.mark.skipif(not (COUNT_ROOT / "cycle.mat").exists(), reason="counting data not downloaded")
def test_published_labels_are_cycle_counts():
    import scipy.io as sio
    raw = sio.loadmat(str(COUNT_ROOT / "cycle.mat"))
    for a, f in list(zip(raw["A"][0], raw["F"][0]))[:40]:
        a = (np.asarray(a, float) > 0).astype(float)
        g = nx.from_numpy_array(a)
        tri = np.diag(a @ a @ a) / 2
        assert np.allclose(tri, f[:, 0])
        for k, col in ((4, 1), (5, 2)):
            counts = np.zeros(len(a))
            for cyc in nx.simple_cycles(g, length_bound=k):
                if len(cyc) == k:
                    counts[cyc] += 1
            assert np.allclose(counts, f[:, col]), k


@pytest.mark.skipif(not (COUNT_ROOT / "cycle.mat").exists(), reason="counting data not downloaded")
def test_load_counting_splits_and_normalisation():
    parts, mean, std = load_counting("cycle4", COUNT_ROOT, hops=2)
    assert [len(p) for p in parts] == [1500, 1000, 2500]
    y = torch.cat([d.y for d in parts[0] + parts[1]])
    assert mean == pytest.approx(float(y.mean()), rel=1e-5) and std == pytest.approx(float(y.std()), rel=1e-4)
    assert set(FILES) == {"cycle", "graphlet"}


def _batch_graphs(seed=0, count=6):
    out = []
    for i in range(count):
        adj, _ = _random_graph(8 + 3 * i, 0.3, seed + i)
        out.append(build_pair_graph(adj, torch.arange(adj.shape[0], dtype=torch.float)))
    return out


@pytest.mark.parametrize("mode", MODES)
def test_output_independent_of_batch_partners(mode):
    torch.manual_seed(0)
    graphs = _batch_graphs()
    model = PairGNN(mode, hidden=16, layers=3, bond_types=1).eval()
    with torch.no_grad():
        together = model(next(iter(DataLoader(graphs, batch_size=len(graphs)))))
        alone = torch.cat([model(next(iter(DataLoader([g], batch_size=1)))) for g in graphs])
    assert torch.allclose(together, alone, atol=1e-5)


def test_learned_equals_fixed_at_init_and_gets_gradient():
    torch.manual_seed(1)
    graphs = _batch_graphs(5)
    batch = next(iter(DataLoader(graphs, batch_size=len(graphs))))
    fixed = PairGNN("rd", hidden=16, layers=3, bond_types=1).eval()
    learned = PairGNN("rd_learned", hidden=16, layers=3, bond_types=1).eval()
    missing, unexpected = learned.load_state_dict(fixed.state_dict(), strict=False)
    assert not unexpected and all(".conductance." in k for k in missing)
    with torch.no_grad():
        assert torch.allclose(fixed(batch), learned(batch), atol=1e-5)
    learned.train()
    learned(batch).pow(2).mean().backward()
    grads = [p.grad for n, p in learned.named_parameters() if n.endswith("conductance.2.weight")]
    assert grads and all(g is not None and torch.isfinite(g).all() for g in grads)
    assert sum(float(g.abs().sum()) for g in grads) > 0


def test_spd_and_rd_differ_only_by_resistance_maps():
    count = lambda m: sum(p.numel() for p in m.parameters())
    h, layers = 32, 4
    spd, rd = PairGNN("spd", hidden=h, layers=layers), PairGNN("rd", hidden=h, layers=layers)
    assert count(rd) - count(spd) == layers * (3 * h + h) + (2 * h + h)


def test_graph_level_zinc_shapes():
    adj, _ = _random_graph(10, 0.3, 2)
    bond = (adj * 2).astype(np.int64)
    graphs = [build_pair_graph(adj, torch.tensor([0.5]), x=torch.zeros(10, dtype=torch.long), bond=bond) for _ in range(3)]
    model = PairGNN("rd_learned", hidden=16, layers=2, level="graph", atom_types=28, bond_types=3)
    out = model(next(iter(DataLoader(graphs, batch_size=3))))
    assert out.shape == (3,)


def _fake_runs(scores: dict[str, list[float]]):
    return {m: {42 + i: {"model": m, "seed": 42 + i, "test_score": s} for i, s in enumerate(v)} for m, v in scores.items()}


def test_summarizer_win_rule():
    s = _summarizer()
    good = _fake_runs({"mpnn": [0.3 + 0.01 * i for i in range(10)], "spd": [0.2 + 0.01 * i for i in range(10)],
                       "rd": [0.1 + 0.01 * i for i in range(10)]})
    dec = s.decide({"cycle4": good})
    assert dec["wins"] == ["cycle4"]                      # 10/10 wins: p = 0.00195, Holm x8
    one_loss = {k: list(v) for k, v in {"mpnn": [0.3] * 10, "spd": [0.2] * 10, "rd": [0.1] * 9 + [0.25]}.items()}
    dec = s.decide({"cycle4": _fake_runs(one_loss)})
    assert dec["wins"] == ["cycle4"]                      # vs spd: 9/10, smallest |d| lost -> p = 0.0039, Holm x7 < 0.05
    assert s.decide({"zinc": good})["wins"] == [] and s.decide({"zinc": good})["secondary_wins"] == ["zinc"]
    mixed = _fake_runs({"mpnn": [0.3] * 10, "spd": [0.1 + 0.001 * i for i in range(10)],
                        "rd": [0.1 + 0.001 * i + (0.002 if i % 2 else -0.002) for i in range(10)]})   # ties spd
    assert s.decide({"cycle4": mixed})["wins"] == []      # must beat BOTH references
    short = _fake_runs({k: v[:9] for k, v in {"mpnn": [0.3] * 10, "spd": [0.2] * 10, "rd": [0.1] * 10}.items()})
    dec = s.decide({"cycle4": short})
    assert dec["wins"] == [] and not dec["tasks"]["cycle4"]["complete"]
