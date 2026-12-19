from __future__ import annotations

import itertools
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, t


ROOT = Path("results_v3")
REAL = {
    "OPFData Case14": (ROOT / "opfdata_case14.json", lambda r: r["test"]["rmse_mean"], "RMSE", "lower"),
    "PowerGraph IEEE24": (ROOT / "powergraph_ieee24.json", lambda r: r["test"]["balanced_accuracy"], "balanced accuracy", "higher"),
}
SYNTHETIC = (ROOT / "same_color_full.json", lambda r: r["test_accuracy"], "accuracy", "higher")
EXPECTED_REAL = ("gcn", "gat", "deep_gat", "local_gate", "deep_local_gate", "fixed_er",
                 "physical_er_gate", "physical_er_feature", "graphgps", "st_a", "st_d")
EXPECTED_SYNTHETIC = ("gcn", "gat", "local_gate", "degree_gate", "fixed_er", "stopgrad",
                      "st_a", "st_d", "oracle_local", "oracle_st")


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def exact_signed_rank(left: list[float], right: list[float]) -> float:
    """Exact two-sided paired Wilcoxon by enumerating non-zero signed ranks."""
    difference = np.asarray(left, dtype=float) - np.asarray(right, dtype=float)
    difference = difference[np.abs(difference) > 1e-15]
    if not len(difference):
        return 1.0
    ranks = rankdata(np.abs(difference), method="average")
    observed = abs(float(np.dot(np.sign(difference), ranks)))
    extreme = 0
    for signs in itertools.product((-1.0, 1.0), repeat=len(ranks)):
        extreme += abs(float(np.dot(signs, ranks))) >= observed - 1e-12
    return extreme / (2 ** len(ranks))


def holm(raw: dict[str, float]) -> dict[str, float]:
    ordered = sorted(raw, key=raw.get); total = len(ordered); adjusted = {}; running = 0.0
    for index, name in enumerate(ordered):
        running = max(running, min(1.0, (total - index) * raw[name]))
        adjusted[name] = running
    return adjusted


def interval(values: list[float]) -> tuple[float, float]:
    array = np.asarray(values, dtype=float); mean = float(array.mean())
    if len(array) < 2: return mean, float("nan")
    half = float(t.ppf(.975, len(array) - 1) * array.std(ddof=1) / math.sqrt(len(array)))
    return mean, half


def complete_runs(payload, expected, seeds):
    missing, output = [], {}
    if payload is None:
        return {}, ["result file absent"]
    for model in expected:
        by_seed = {int(item["seed"]): item for item in payload.get("runs", {}).get(model, [])}
        absent = [seed for seed in seeds if seed not in by_seed]
        if absent: missing.append(f"{model}: seeds {absent}")
        else: output[model] = [by_seed[seed] for seed in seeds]
    return output, missing


def table_for(title, runs, metric, metric_name, direction):
    lines = [f"## {title}", "", f"Primary metric: {metric_name} ({direction} is better).", "",
             "| Model | Params | Mean ± 95% t-CI | Per-seed values | Runtime/seed (s) | Peak GPU MB | Holm p vs A-ST | Holm p vs D-ST |",
             "|---|---:|---:|---|---:|---:|---:|---:|"]
    values = {name: [metric(item) for item in items] for name, items in runs.items()}
    adjusted = {}
    for reference in ("st_a", "st_d"):
        if reference not in values: continue
        raw = {name: exact_signed_rank(values[reference], value) for name, value in values.items()
               if name not in {"st_a", "st_d"}}
        adjusted[reference] = holm(raw)
    for name, items in runs.items():
        mean, half = interval(values[name]); params = items[0].get("parameters", "n/a")
        runtime = np.mean([item.get("seconds", item.get("validation", {}).get("seconds", float("nan"))) for item in items])
        memory = np.max([item.get("peak_memory_mb", 0.0) for item in items])
        per_seed = ", ".join(f"{value:.6g}" for value in values[name])
        p_a = "—" if name in {"st_a", "st_d"} else f"{adjusted.get('st_a', {}).get(name, float('nan')):.4g}"
        p_d = "—" if name in {"st_a", "st_d"} else f"{adjusted.get('st_d', {}).get(name, float('nan')):.4g}"
        lines.append(f"| {name} | {params} | {mean:.6g} ± {half:.3g} | {per_seed} | {runtime:.1f} | {memory:.1f} | {p_a} | {p_d} |")
    return lines, values, adjusted


def update_powergraph_sanity(runs, metric):
    path = ROOT / "powergraph_sanity.md"
    base = path.read_text(encoding="utf-8").split("\n## Completed v3 comparison", 1)[0].rstrip()
    lines = [base, "", "## Completed v3 comparison", "",
             "The paper's 0.9828 ± 0.0056 is reproduced here only as an external sanity reference; the protocol differences above prevent a paired significance claim.", "",
             "| V3 model | Mean balanced accuracy ± 95% t-CI | Difference from paper point estimate |",
             "|---|---:|---:|"]
    for name, items in runs.items():
        mean, half = interval([metric(item) for item in items])
        lines.append(f"| {name} | {mean:.6f} ± {half:.6f} | {mean - .9828:+.6f} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ROOT.mkdir(exist_ok=True); summary = ["# V3 experiment summary", ""]
    stats = ["# Exact paired statistics", "",
             "Two-sided paired Wilcoxon p-values use exhaustive sign enumeration after dropping exact-zero differences. "
             "Holm correction is applied separately to each family of control comparisons against A-ST and D-ST.", ""]
    deviations = []
    for title, (path, metric, metric_name, direction) in REAL.items():
        runs, missing = complete_runs(load(path), EXPECTED_REAL, range(42, 52))
        if missing:
            deviations.extend(f"{title}: {item}" for item in missing)
            summary += [f"## {title}", "", "Incomplete; no inferential table emitted.", ""]
            continue
        table, _, adjusted = table_for(title, runs, metric, metric_name, direction); summary += table + [""]
        if title == "PowerGraph IEEE24": update_powergraph_sanity(runs, metric)
        stats += [f"## {title}", ""]
        for reference, results in adjusted.items():
            stats += [f"- {reference} vs {name}: Holm-adjusted p = {value:.6g}" for name, value in results.items()]
        stats.append("")
    synthetic_payload = load(SYNTHETIC[0])
    runs, missing = complete_runs(synthetic_payload, EXPECTED_SYNTHETIC, range(10))
    if missing:
        deviations.extend(f"Synthetic same-color: {item}" for item in missing)
        summary += ["## Synthetic same-color", "", "Incomplete; no inferential table emitted.", ""]
    else:
        table, _, adjusted = table_for("Synthetic same-color", runs, *SYNTHETIC[1:]); summary += table + [""]
        stats += ["## Synthetic same-color", ""]
        for reference, results in adjusted.items():
            stats += [f"- {reference} vs {name}: Holm-adjusted p = {value:.6g}" for name, value in results.items()]
        stats.append("")
    summary += ["## Deviations / unfinished work", ""]
    summary += ([f"- {item}" for item in deviations] if deviations else ["- None."])
    if (ROOT / "deviations.md").exists():
        summary += ["- Corrective actions and protocol-level deviations are recorded in [deviations.md](deviations.md)."]
    (ROOT / "SUMMARY.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
    (ROOT / "stats.md").write_text("\n".join(stats) + "\n", encoding="utf-8")
    print(f"Wrote SUMMARY.md and stats.md; {len(deviations)} incomplete items")


if __name__ == "__main__":
    main()
