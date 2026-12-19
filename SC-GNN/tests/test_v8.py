import importlib.util
import json
import random
import sys
from pathlib import Path

import torch
from torch_geometric.data import Batch, Data

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec); sys.modules[name] = module; spec.loader.exec_module(module)
    return module


def _ring(n, feat_cols):
    src = torch.arange(n); dst = (src + 1) % n
    edge_index = torch.cat((torch.stack((src, dst)), torch.stack((dst, src))), dim=1)
    x = torch.randint(0, 3, (n, feat_cols)); return Data(x=x, edge_index=edge_index, y=torch.randn(1, 2))


def test_net_one_hot_and_all_full_models_run():
    run_real = _load("run_real_v8")
    class A: hidden, layers, dropout = 8, 3, 0.1
    graphs = [_ring(6, 2), _ring(8, 2)]
    parts = [graphs]; cards = run_real.cardinalities(parts)
    assert cards == [3, 3]
    batch = Batch.from_data_list(graphs)
    for name in run_real.FULL_MODELS:
        model = run_real.make_model(name, sum(cards), 2, cards, A)
        if name == "gps":
            batch.pe = torch.randn(batch.num_nodes, 8)
        out = model(batch); assert out.shape == (2, 2), name
        out.sum().backward()


def test_cardinalities_float_features_are_left_alone():
    run_real = _load("run_real_v8")
    d = Data(x=torch.randn(4, 5), edge_index=torch.zeros(2, 0, dtype=torch.long), y=torch.zeros(1, 1))
    assert run_real.cardinalities([[d]]) is None


def _write_prescreen(tmp, ds, local, ff, er):
    runs = {}
    for seed, (l, f, e) in enumerate(zip(local, ff, er), start=42):
        for m, v in (("local_gate", l), ("fixed_feature", f), ("fixed_er", e)):
            runs[f"{m}/seed{seed}"] = {"diverged": False, "val_score": v}
    (tmp / f"prescreen_{ds}.json").write_text(json.dumps({"runs": runs}))


def test_selection_rule(tmp_path):
    s = _load("summarize_v8")
    _write_prescreen(tmp_path, "zinc", [1.0, 1.0, 1.0], [0.9, 0.9, 0.9], [1.1, 1.1, 1.1])           # 10% gain, 3/3 seeds
    _write_prescreen(tmp_path, "nci1", [0.25, 0.25, 0.25], [0.245, 0.26, 0.26], [0.26, 0.26, 0.26])  # < 3% gain
    _write_prescreen(tmp_path, "peptides_struct", [1.0, 1.0, 1.0], [0.9, 1.2, 1.2], [1.2, 1.2, 1.2]) # 1/3 seeds only
    selection = s.select(tmp_path)
    assert selection["selected"] == ["zinc"]
    assert selection["table"]["nci1"]["qualifies"] is False and selection["table"]["peptides_struct"]["qualifies"] is False
    assert (tmp_path / "selection.json").exists()


def test_missing_prescreen_is_not_selected(tmp_path):
    s = _load("summarize_v8")
    assert s.select(tmp_path)["selected"] == []


def _write_full(tmp, ds, method_better):
    rng = random.Random(0); runs = {}
    for seed in range(42, 52):
        for m in ("gcn", "gin", "gat", "local_gate", "fixed_er", "stopgrad", "gps"):
            runs[f"{m}/seed{seed}"] = {"diverged": False, "test_score": 1.0 + rng.random() * 0.01, "seconds_per_epoch": 1.0}
        runs[f"st_a_stable/seed{seed}"] = {"diverged": False, "seconds_per_epoch": 5.0,
                                           "test_score": (0.8 if method_better else 1.2) + rng.random() * 0.01}
    (tmp / f"full_{ds}.json").write_text(json.dumps({"runs": runs}))


def test_win_rule(tmp_path):
    s = _load("summarize_v8")
    for better, expect in ((True, True), (False, False)):
        _write_full(tmp_path, "zinc", better); lines = []
        verdict = s.full_section(tmp_path / "full_zinc.json", "zinc", lines)
        assert verdict["win"] is expect and verdict["decidable"] is True


def test_stage_b_forecast_gate(tmp_path):
    driver = _load("run_v8_all")
    (tmp_path / "prescreen_zinc.json").write_text(json.dumps(
        {"runs": {f"fixed_er/seed{s}": {"seconds_per_epoch": 8.0, "diverged": False} for s in (42, 43, 44)}}))
    hours = driver.forecast_stage_b_hours("zinc", tmp_path)
    assert 15 < hours < 25                       # 8 s * 5x size ratio * 3.4 * 50 epochs * 10 seeds
    assert driver.forecast_stage_b_hours("nci1", tmp_path) is None
