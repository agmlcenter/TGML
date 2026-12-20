"""V19 tests: walk features, model equivalences and budgets, schedule, statistics, resume (CPU, seconds)."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch_geometric.loader import DataLoader

from scgnn.pair_resistance import PairGNN, build_pair_graph
from scgnn.real_v19 import A_MODES, B_MODES, BUDGET, WALK_STEPS, add_walk_features, build, make, width

ROOT = Path(__file__).resolve().parents[1]


def driver():
    spec = importlib.util.spec_from_file_location("run_v19_all", ROOT / "scripts" / "run_v19_all.py")
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def graph(seed=0, n=9):
    rng = np.random.default_rng(seed)
    while True:
        a = np.triu((rng.random((n, n)) < 0.35).astype(float), 1); a = a + a.T
        if (a.sum(1) > 0).all():
            break
    g = build_pair_graph(a, torch.tensor([float(seed)]), x=torch.arange(n) % 5, bond=(a * (1 + (np.arange(n)[:, None] + np.arange(n)[None, :]) % 3)).astype(np.int64))
    return add_walk_features(g), a


def test_walk_features_are_powers_of_the_normalised_adjacency():
    g, a = graph(1)
    d = a.sum(1); norm = a / np.sqrt(np.outer(d, d)); power = np.eye(len(a)); pu, pv = g.pair_index.numpy()
    assert g.walk_node.shape == (len(a), WALK_STEPS) and g.walk_pair.shape == (len(pu), WALK_STEPS)
    for t in range(WALK_STEPS):
        power = power @ norm
        assert np.allclose(g.walk_node[:, t].numpy(), np.diag(power), atol=1e-6)
        assert np.allclose(g.walk_pair[:, t].numpy(), power[pu, pv], atol=1e-6)
    transition = a / d[:, None]                       # return probabilities are the same for P and N
    assert np.allclose(g.walk_node[:, 1].numpy(), np.diag(transition @ transition), atol=1e-6)
    assert np.allclose(g.walk_node[:, 0].numpy(), 0.0)


def test_walk_pair_features_are_symmetric_in_the_pair():
    g, _ = graph(2)
    index = {(int(u), int(v)): i for i, (u, v) in enumerate(g.pair_index.T.tolist())}
    for (u, v), i in index.items():
        assert torch.allclose(g.walk_pair[i], g.walk_pair[index[(v, u)]], atol=1e-6)


def test_stage_a_models_replicate_the_v10_zinc_parameter_counts():
    count = lambda m: sum(p.numel() for p in m.parameters())
    assert width("A", "rd") == 128
    assert count(build("A", "spd", 72)) == 323585 and count(build("A", "rd", 72)) == 327041
    assert count(build("A", "rd_pair_only", 72)) == 327041 and count(build("A", "rd_node_only", 72)) == 327041
    assert 327041 < count(build("A", "rw4", 72)) < count(build("A", "rw20", 72)) < 345000


@pytest.mark.parametrize("mode", B_MODES)
def test_stage_b_models_fit_the_budget(mode):
    count = sum(p.numel() for p in build("B", mode, 72).parameters())
    assert 0.9 * BUDGET <= count <= BUDGET


@pytest.mark.parametrize("stage,mode", [("A", m) for m in A_MODES] + [("B", m) for m in B_MODES])
def test_forward_backward_finite_and_batch_independent(stage, mode):
    graphs = [graph(s)[0] for s in range(3)]
    model = make(mode, 16).eval()
    together = model(next(iter(DataLoader(graphs, batch_size=3))))
    alone = torch.cat([model(next(iter(DataLoader([g], batch_size=1)))) for g in graphs])
    assert together.shape == (3,) and torch.allclose(together, alone, atol=1e-4)
    model.train()
    out = model(next(iter(DataLoader(graphs, batch_size=3))))
    out.abs().mean().backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_each_model_reads_only_its_own_structural_inputs():
    batch = next(iter(DataLoader([graph(0)[0], graph(1)[0]], batch_size=2)))
    def changes(mode, field):
        model = make(mode, 16).eval(); other = batch.clone()
        setattr(other, field, torch.randn_like(getattr(batch, field)) * 5)
        return not torch.allclose(model(batch), model(other), atol=1e-5)
    assert not changes("spd", "pair_res") and not changes("spd", "node_res") and not changes("spd", "walk_pair")
    assert changes("rd", "pair_res") and changes("rd", "node_res") and not changes("rd", "walk_pair")
    assert changes("rd_pair_only", "pair_res") and not changes("rd_pair_only", "node_res")
    assert changes("rd_node_only", "node_res") and not changes("rd_node_only", "pair_res")
    assert changes("rw20", "walk_pair") and changes("rw20", "walk_node") and not changes("rw20", "pair_res")
    assert changes("gine_rwse", "walk_node") and not changes("gine_rwse", "pair_res")


def test_rw4_ignores_walk_steps_beyond_four():
    batch = next(iter(DataLoader([graph(0)[0]], batch_size=1)))
    model = make("rw4", 16).eval(); other = batch.clone()
    other.walk_pair = batch.walk_pair.clone(); other.walk_pair[:, 4:] = 9.0
    other.walk_node = batch.walk_node.clone(); other.walk_node[:, 4:] = 9.0
    assert torch.allclose(model(batch), model(other))
    other.walk_pair[:, 3] += 1.0
    assert not torch.allclose(model(batch), model(other))


def test_same_seed_gives_the_same_initial_shared_weights_for_spd_and_rd():
    a, b = build("A", "spd", 72), build("A", "rd", 72)
    assert isinstance(a, PairGNN) and torch.equal(a.degree.weight, b.degree.weight)


def test_cosine_schedule():
    d = driver()
    assert d.cosine_factor(0, 50, 2000) == pytest.approx(1e-3)
    assert d.cosine_factor(25, 50, 2000) == pytest.approx(0.5)
    assert d.cosine_factor(50, 50, 2000) == pytest.approx(1.0)
    assert d.cosine_factor(1025, 50, 2000) == pytest.approx(0.5)
    assert d.cosine_factor(1999, 50, 2000) < 1e-5 and d.cosine_factor(1999, 50, 2000) >= 0


def test_exact_paired_test_and_holm():
    d = driver()
    a = np.arange(10, dtype=float); b = a + np.linspace(0.1, 1.0, 10)
    assert d.paired_p(a, b) == pytest.approx(2 / 1024)
    assert d.paired_p(a, a) == 1.0
    assert d.paired_p(np.array([1., 2, 3, 4, 5, 6]), np.array([2., 3, 4, 5, 6, 7])) == pytest.approx(2 / 64)
    adjusted = d.holm({"x": 0.01, "y": 0.04, "z": 0.03})
    assert adjusted == pytest.approx({"x": 0.03, "z": 0.06, "y": 0.06})


def test_report_handles_partial_and_complete_results(tmp_path):
    d = driver(); rng = np.random.default_rng(0)
    (tmp_path / "runs").mkdir()
    def write(stage, mode, seed, score):
        (tmp_path / "runs" / f"{stage}_{mode}_{seed}.json").write_text(json.dumps(
            dict(test_mae=score, parameters=1, seconds_per_epoch=1.0)))
    write("A", "spd", 72, 0.2)
    d.report(tmp_path)
    assert "Waiting" in (tmp_path / "SUMMARY.md").read_text()
    for mode, level in zip(A_MODES, (0.17, 0.09, 0.10, 0.15, 0.12, 0.095)):
        for seed in d.SEEDS["A"]:
            write("A", mode, seed, level + 0.001 * rng.standard_normal())
    d.report(tmp_path)
    stats = json.loads((tmp_path / "stats.json").read_text())
    primary = stats["A primary (attribution)"]
    assert set(primary) == {"rd_pair_only - spd", "rd_node_only - spd", "rd - rd_pair_only", "rd - rw20"}
    assert primary["rd_pair_only - spd"]["p"] == pytest.approx(2 / 1024) and primary["rd_pair_only - spd"]["mean_difference"] < 0
    assert "B primary (published recipe)" not in stats
