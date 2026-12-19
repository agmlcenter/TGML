import copy

import networkx as nx
import pytest
import torch
from torch_geometric.data import Batch, Data

from scgnn.centrality import canonical_undirected_edges
from scgnn.resistance_transformer import ResistanceGPS, dense_resistance


def _graph(edges, n, feat=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    ei = torch.tensor(edges, dtype=torch.long).t()
    ei = torch.cat((ei, ei.flip(0)), dim=1) if len(edges) else torch.zeros((2, 0), dtype=torch.long)
    return Data(x=torch.randn(n, feat, generator=g), edge_index=ei, pe=torch.randn(n, 8, generator=g), y=torch.zeros(1, 1))


def _nx_resistance(edges, n, weights=None):
    G = nx.Graph(); G.add_nodes_from(range(n))
    for i, (a, b) in enumerate(edges):
        G.add_edge(a, b, weight=1.0 if weights is None else float(weights[i]))
    out = torch.zeros(n, n, dtype=torch.float64)
    for comp in nx.connected_components(G):
        sub = G.subgraph(comp); comp = sorted(comp)
        for a in comp:
            for b in comp:
                if a != b:
                    out[a, b] = nx.resistance_distance(sub, a, b, weight="weight", invert_weight=False)
    return out


@pytest.mark.parametrize("edges,n", [
    ([(0, 1), (1, 2)], 3),                                  # path: R02 = 2
    ([(0, 1), (1, 2), (2, 0)], 3),                          # triangle: 2/3
    ([(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)], 4),          # cycle with chord
    ([(0, 1), (2, 3), (3, 4)], 6),                          # two components + isolated node
])
def test_dense_resistance_matches_networkx(edges, n):
    data = _graph(edges, n); batch = torch.zeros(n, dtype=torch.long)
    unique, _ = canonical_undirected_edges(data.edge_index, n)
    weight = torch.rand(unique.size(1), dtype=torch.float64) + 0.5
    # canonical order is sorted (lo, hi); map weights back to the original list for networkx
    lookup = {tuple(unique[:, i].tolist()): float(weight[i]) for i in range(unique.size(1))}
    nx_w = [lookup[(min(a, b), max(a, b))] for a, b in edges]
    r, same, real = dense_resistance(unique, weight, batch, 1, n)
    assert torch.allclose(r[0], _nx_resistance(edges, n, nx_w), atol=1e-9)
    assert real.all()


def test_resistance_is_invariant_to_padding_and_batch_partners():
    a_edges, a_n = [(0, 1), (1, 2), (2, 0), (2, 3)], 4
    b_edges, b_n = [(i, i + 1) for i in range(8)], 9
    alone = Batch.from_data_list([_graph(a_edges, a_n)])
    paired = Batch.from_data_list([_graph(a_edges, a_n), _graph(b_edges, b_n)])
    for batch in (alone, paired):
        unique, _ = canonical_undirected_edges(batch.edge_index, batch.num_nodes)
        w = torch.ones(unique.size(1), dtype=torch.float64)
        r, _, _ = dense_resistance(unique, w, batch.batch, batch.num_graphs, int(torch.bincount(batch.batch).max()))
        batch.r = r[0, :a_n, :a_n]
    assert torch.allclose(alone.r, paired.r, atol=1e-10)


@pytest.mark.parametrize("mode", ["none", "fixed", "learned"])
def test_model_output_independent_of_batch_partners(mode):
    torch.manual_seed(0)
    model = ResistanceGPS(3, 2, bias_mode=mode, hidden=16, layers=2, heads=4).eval()
    a = _graph([(0, 1), (1, 2), (2, 0), (2, 3)], 4, seed=1)
    b = _graph([(i, i + 1) for i in range(10)], 11, seed=2)
    with torch.no_grad():
        alone = model(Batch.from_data_list([a]))
        paired = model(Batch.from_data_list([a, b]))
    assert torch.allclose(alone[0], paired[0], atol=1e-5), mode


def test_learned_equals_fixed_at_initialisation():
    torch.manual_seed(0)
    fixed = ResistanceGPS(3, 2, bias_mode="fixed", hidden=16, layers=2).eval()
    learned = ResistanceGPS(3, 2, bias_mode="learned", hidden=16, layers=2).eval()
    state = {k: v for k, v in fixed.state_dict().items()}
    missing = learned.load_state_dict(state, strict=False).missing_keys
    assert all("conductance" in k for k in missing)          # only the conductance heads differ
    batch = Batch.from_data_list([_graph([(0, 1), (1, 2), (2, 3), (3, 0)], 4), _graph([(0, 1)], 2)])
    with torch.no_grad():
        assert torch.allclose(fixed(batch), learned(batch), atol=1e-6)


@pytest.mark.parametrize("mode", ["none", "fixed", "learned"])
def test_backward_and_finite(mode):
    torch.manual_seed(0)
    model = ResistanceGPS(3, 2, bias_mode=mode, hidden=16, layers=2).train()
    batch = Batch.from_data_list([_graph([(0, 1), (1, 2), (2, 0)], 3), _graph([(0, 1), (2, 3)], 5), _graph([], 1)])
    out = model(batch)
    assert out.shape == (3, 2) and torch.isfinite(out).all()
    out.square().sum().backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    if mode == "learned":
        heads = [model.biases[i].conductance[-1].weight.grad for i in range(2)]
        assert all(g is not None and g.abs().sum() > 0 for g in heads)   # gradient reaches conductances via R_eff


def test_learned_conductances_change_resistance_after_a_step():
    torch.manual_seed(0)
    model = ResistanceGPS(3, 1, bias_mode="learned", hidden=16, layers=2).train()
    batch = Batch.from_data_list([_graph([(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)], 4, seed=s) for s in range(4)])
    opt = torch.optim.SGD(model.parameters(), lr=0.5)
    edges, _ = canonical_undirected_edges(batch.edge_index, batch.num_nodes)
    h = model.input(torch.cat((batch.x, batch.pe), -1))
    before = model.biases[0].resistance(h, edges, batch.batch, 4, 4)[0].detach().clone()
    for _ in range(3):
        opt.zero_grad(); model(batch).square().sum().backward(); opt.step()
    h = model.input(torch.cat((batch.x, batch.pe), -1))
    after = model.biases[0].resistance(h, edges, batch.batch, 4, 4)[0].detach()
    assert not torch.allclose(before, after)


# ---------- V9 decision rules (summarize_v9 / run_v9_all) ----------
import importlib.util  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec); sys.modules[name] = module; spec.loader.exec_module(module)
    return module


def _prescreen(tmp, ds, none, fixed, learned, secs=(1.0, 1.2, 4.0)):
    runs = {}
    for seed, vals in enumerate(zip(none, fixed, learned), start=42):
        for (m, v), t in zip(zip(("rdgps_none", "rdgps_fixed", "rdgps_learned"), vals), secs):
            runs[f"{m}/seed{seed}"] = {"diverged": False, "val_score": v, "seconds_per_epoch": t}
    (tmp / f"prescreen_{ds}.json").write_text(json.dumps({"runs": runs}))


def test_v9_selection_requires_beating_fixed_and_none(tmp_path):
    s = _load("summarize_v9")
    _prescreen(tmp_path, "zinc", [1.0] * 3, [1.0] * 3, [0.9] * 3)                 # beats both by 10%
    _prescreen(tmp_path, "nci1", [1.0] * 3, [0.9] * 3, [0.9] * 3)                 # ties fixed -> killed
    _prescreen(tmp_path, "peptides_struct", [1.0] * 3, [1.0] * 3, [0.9, 1.1, 1.1])  # 1/3 seeds -> killed
    sel = s.select(tmp_path)
    assert sel["selected"] == ["zinc"]
    assert not sel["table"]["nci1"]["qualifies"] and not sel["table"]["peptides_struct"]["qualifies"]


def test_v9_win_rule(tmp_path):
    s = _load("summarize_v9"); rng = random.Random(0)
    for better, expect in ((True, True), (False, False)):
        runs = {}
        for seed in range(42, 52):
            for m in ("rdgps_none", "rdgps_fixed", "gps_pyg", "gin", "local_gate"):
                runs[f"{m}/seed{seed}"] = {"diverged": False, "test_score": 1.0 + rng.random() * 0.01, "seconds_per_epoch": 1.0}
            runs[f"rdgps_learned/seed{seed}"] = {"diverged": False, "seconds_per_epoch": 4.0,
                                                 "test_score": (0.9 if better else 1.1) + rng.random() * 0.01}
        (tmp_path / "full_zinc.json").write_text(json.dumps({"runs": runs}))
        verdict = s.full_section(tmp_path / "full_zinc.json", "zinc", [])
        assert verdict == {"dataset": "zinc", "decidable": True, "win": expect}


def test_v9_forecast(tmp_path):
    driver = _load("run_v9_all")
    _prescreen(tmp_path, "zinc", [1.0] * 3, [1.0] * 3, [0.9] * 3, secs=(2.0, 2.0, 8.0))
    hours = driver.forecast_stage_b_hours("zinc", tmp_path)
    # (2+2+8 + 0.3*2) s * 5x size ratio * 50 epochs * 10 seeds / 3600
    assert abs(hours - (12.6 * 5 * 50 * 10 / 3600)) < 1e-9
    assert driver.forecast_stage_b_hours("nci1", tmp_path) is None
