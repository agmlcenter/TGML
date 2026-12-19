"""V13 tests: GRIT port fidelity (RRWP, pairs, softmax), resistance channels, schedule, decision rule."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import networkx as nx
import numpy as np
import pytest
import torch
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.utils import softmax as pyg_softmax

from scgnn.grit_port import KSTEPS, GritNet, PairStructure, _segment_softmax, lplus_diagonal
from scgnn.resistance_transformer import dense_resistance

ROOT = Path(__file__).resolve().parents[1]


def _module(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def _mol(n, p, seed):
    g = nx.gnp_random_graph(n, p, seed=seed)
    ei = torch.tensor(list(g.edges()), dtype=torch.long).t().reshape(2, -1)
    ei = torch.cat((ei, ei.flip(0)), 1)
    rng = np.random.default_rng(seed)
    bond = torch.tensor(rng.integers(1, 4, ei.size(1) // 2)).repeat(2)
    return Data(x=torch.tensor(rng.integers(0, 21, n)).view(-1, 1), edge_index=ei, edge_attr=bond, y=torch.tensor([0.3]), num_nodes=n), g


def test_segment_softmax_matches_pyg():
    torch.manual_seed(0)
    score, index = torch.randn(50, 4, 1), torch.randint(0, 7, (50,))
    assert torch.allclose(_segment_softmax(score, index, 7), pyg_softmax(score, index, num_nodes=7), atol=1e-6)


def test_pairs_and_rrwp_match_reference():
    graphs = [_mol(n, 0.35, s) for s, n in enumerate((6, 9, 4))]
    batch = next(iter(DataLoader([d for d, _ in graphs], batch_size=3)))
    s = PairStructure(batch, need_resistance=True)
    offset = 0
    for d, g in graphs:
        n = d.num_nodes
        a = nx.to_numpy_array(g, nodelist=range(n)); deg = a.sum(1)
        p = a / np.where(deg > 0, deg, 1)[:, None]
        pe = [np.eye(n), p]
        for _ in range(KSTEPS - 2): pe.append(pe[-1] @ p)
        pe = np.stack(pe, -1)
        mask = (s.dst >= offset) & (s.dst < offset + n)
        assert int(mask.sum()) == n * n                          # every ordered pair incl. self, nothing across graphs
        for dst, src, rel, bond in zip(s.dst[mask].tolist(), s.src[mask].tolist(), s.rrwp_rel[mask], s.bond[mask].tolist()):
            i, j = dst - offset, src - offset
            assert torch.allclose(rel, torch.tensor(pe[i, j], dtype=torch.float), atol=1e-5)   # (query i, key j) -> P^k[i, j]
            assert (bond > 0) == bool(a[i, j])
        assert torch.allclose(s.rrwp_abs[offset:offset + n], torch.tensor(np.stack([pe[i, i] for i in range(n)]), dtype=torch.float), atol=1e-5)
        offset += n


def test_lplus_diagonal_matches_pseudoinverse():
    d, g = _mol(9, 0.4, 3)
    g.add_node(9); d.num_nodes = 10                               # isolated node: L+_ii = 0
    d.x = torch.cat((d.x, torch.zeros(1, 1, dtype=torch.long)))
    batch = next(iter(DataLoader([d], batch_size=1)))
    keep = batch.edge_index[0] < batch.edge_index[1]
    r, same, real = dense_resistance(batch.edge_index[:, keep], torch.ones(int(keep.sum())), batch.batch, 1, 10)
    got = lplus_diagonal(r, same)[0]
    for comp in nx.connected_components(g):
        idx = sorted(comp); sub = nx.to_numpy_array(g.subgraph(idx), nodelist=idx)
        lap = np.diag(sub.sum(1)) - sub
        expected = np.diag(np.linalg.pinv(lap))
        assert np.allclose(got[idx].numpy(), expected, atol=1e-8)


@pytest.mark.parametrize("mode", ["grit", "grit_rd", "grit_rdl"])
def test_batch_independence(mode):
    torch.manual_seed(0)
    data = [_mol(n, 0.3, s)[0] for s, n in enumerate((7, 11, 5, 9))]
    net = GritNet(mode, layers=3).eval()
    with torch.no_grad():
        together = net(next(iter(DataLoader(data, batch_size=4))))
        alone = torch.cat([net(next(iter(DataLoader([d], batch_size=1)))) for d in data])
    assert torch.allclose(together, alone, atol=1e-4)


def test_learned_starts_at_fixed_and_gets_gradient():
    torch.manual_seed(0)
    batch = next(iter(DataLoader([_mol(n, 0.35, s)[0] for s, n in enumerate((8, 10, 6))], batch_size=3)))
    rd, rdl = GritNet("grit_rd", layers=3).eval(), GritNet("grit_rdl", layers=3).eval()
    missing, unexpected = rdl.load_state_dict(rd.state_dict(), strict=False)
    assert not unexpected and all(k.startswith(("conductance.", "delta.")) for k in missing)
    with torch.no_grad():
        assert torch.allclose(rd(batch), rdl(batch), atol=1e-6)
    rdl.train(); rdl(batch).pow(2).mean().backward()
    g = [p.grad for n, p in rdl.named_parameters() if n.startswith("conductance.") and n.endswith("2.weight")]
    assert g and sum(float(x.abs().sum()) for x in g if x is not None) > 0


def test_parameter_budget():
    count = lambda m: sum(p.numel() for p in GritNet(m).parameters())
    assert count("grit") < 500_000 and count("grit_rd") < 500_000 and count("grit_rdl") < 500_000
    assert count("grit_rd") - count("grit") == 2 * 64 + 3 * 64


def test_lr_schedule_matches_grit():
    lr = _module("run_v13").lr_lambda
    assert lr(0, 50, 2000) == pytest.approx(1e-6) and lr(25, 50, 2000) == pytest.approx(0.5)
    assert lr(50, 50, 2000) == pytest.approx(1.0) and lr(2000, 50, 2000) == pytest.approx(0.0, abs=1e-12)
    assert lr(1025, 50, 2000) == pytest.approx(0.5)


def _fake(values):
    return {m: {s: {"model": m, "seed": s, "test_mae": v} for s, v in enumerate(vs)} for m, vs in values.items()}


def test_decision_rule():
    s = _module("summarize_v13")
    good = s.decide(_fake({"grit": [0.060, 0.061, 0.059, 0.062], "grit_rd": [0.055, 0.057, 0.054, 0.058]}))
    assert good["resistance_improves_grit"] and good["below_published_grit"]
    few = s.decide(_fake({"grit": [0.060, 0.061, 0.059], "grit_rd": [0.050, 0.051, 0.049]}))
    assert not few["resistance_improves_grit"]                       # < 4 paired seeds
    worse = s.decide(_fake({"grit": [0.055, 0.057, 0.054, 0.058], "grit_rd": [0.060, 0.061, 0.059, 0.062]}))
    assert not worse["resistance_improves_grit"] and not worse["below_published_grit"]
