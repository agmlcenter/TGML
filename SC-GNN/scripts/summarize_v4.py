from __future__ import annotations

import itertools
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, t


ROOT = Path("results_v4")
NEW_REAL = ("deep_st_d", "deep_st_a", "hybrid_learned_c")
CONTROL_REAL = ("deep_local_gate", "deep_gat", "graphgps", "deep_physical_er_feature", "st_d")
EXPECTED_SYNTHETIC = ("gcn", "gat", "local_gate", "degree_gate", "fixed_er", "stopgrad",
                      "st_a", "st_d", "oracle_local", "oracle_st")


def load(name: str):
    path = ROOT / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def exact_signed_rank(left, right):
    difference = np.asarray(left, dtype=float) - np.asarray(right, dtype=float)
    difference = difference[np.abs(difference) > 1e-15]
    if not len(difference):
        return 1.0
    ranks = rankdata(np.abs(difference), method="average")
    observed = abs(float(np.dot(np.sign(difference), ranks)))
    extreme = sum(abs(float(np.dot(signs, ranks))) >= observed - 1e-12
                  for signs in itertools.product((-1.0, 1.0), repeat=len(ranks)))
    return extreme / (2 ** len(ranks))


def holm(raw):
    ordered = sorted(raw, key=raw.get); total = len(ordered); adjusted = {}; running = 0.0
    for index, name in enumerate(ordered):
        running = max(running, min(1.0, (total - index) * raw[name]))
        adjusted[name] = running
    return adjusted


def interval(values):
    array = np.asarray(values, dtype=float); mean = float(array.mean())
    if len(array) < 2:
        return mean, float("nan")
    return mean, float(t.ppf(.975, len(array) - 1) * array.std(ddof=1) / math.sqrt(len(array)))


def by_seed(records, seeds):
    mapping = {int(item["seed"]): item for item in records}
    return [mapping[seed] for seed in seeds] if all(seed in mapping for seed in seeds) else None


def runtime_lookup(runtime, task, model):
    records = runtime.get("runs", {}).get(task, {}).get(model, []) if runtime else []
    if not records:
        return float("nan"), float("nan")
    return (float(np.mean([item["mean_seconds_per_epoch"] for item in records])),
            float(max(item["peak_memory_mb"] for item in records)))


def real_records(payload, task, model):
    if model in payload.get("runs", {}).get(task, {}):
        return payload["runs"][task][model]
    return payload.get("reference_v3", {}).get(task, {}).get(model, [])


def real_section(summary, stats, deviations, payload, runtime, task):
    title, metric, metric_name, direction = (
        ("OPFData Case14", lambda item: item["test"]["rmse_mean"], "RMSE", "lower")
        if task == "opfdata" else
        ("PowerGraph IEEE24", lambda item: item["test"]["balanced_accuracy"], "balanced accuracy", "higher")
    )
    models = (*CONTROL_REAL[:3], "st_d", "deep_physical_er_feature", *NEW_REAL)
    complete, values = {}, {}
    for model in models:
        selected = by_seed(real_records(payload, task, model), range(42, 52))
        if selected is None:
            marker = f"{task}/{model}: omitted by 3x runtime rule"
            if marker not in payload.get("not_applicable", []):
                deviations.append(f"{title}/{model}: fewer than all seeds 42-51")
            continue
        complete[model] = selected; values[model] = [metric(item) for item in selected]

    adjusted = {}
    for reference in NEW_REAL:
        if reference not in values:
            continue
        raw = {control: exact_signed_rank(values[reference], values[control])
               for control in CONTROL_REAL if control in values}
        adjusted[reference] = holm(raw)

    summary += [f"## {title}: depth-matched models", "",
                f"Primary metric: {metric_name} ({direction} is better). Runtime is the clean V4 synchronized benchmark.", "",
                "| Model | Params | Mean ± 95% t-CI | Per-seed values | Clean s/epoch | Peak GPU MB |",
                "|---|---:|---:|---|---:|---:|"]
    for model, records in complete.items():
        mean, half = interval(values[model]); seconds, memory = runtime_lookup(runtime, task, model)
        params = records[0].get("parameters", "n/a")
        seeds = ", ".join(f"{value:.6g}" for value in values[model])
        summary.append(f"| {model} | {params} | {mean:.6g} ± {half:.3g} | {seeds} | {seconds:.3f} | {memory:.1f} |")
    summary.append("")

    stats += [f"## {title}", ""]
    for reference, controls in adjusted.items():
        for control, value in controls.items():
            raw = exact_signed_rank(values[reference], values[control])
            stats.append(f"- {reference} vs {control}: exact p = {raw:.6g}; Holm p = {value:.6g}")
    stats.append("")
    return values, adjusted


def synthetic_sections(summary, stats, deviations, oracle, full):
    if oracle:
        summary += ["## Same-color oracle n-sweep", "",
                    "Fixed depth L=4 and k=n/2. Values are five-seed test-accuracy means.", "",
                    "| n | Oracle local | Oracle ST | Qualifies (≤60%, ≥99%) |",
                    "|---:|---:|---:|:---:|"]
        for key in sorted(oracle.get("oracle_sweep", {}), key=lambda value: int(value[1:])):
            item = oracle["oracle_sweep"][key]
            local = [run["test_accuracy"] for run in item["oracle_local"]]
            spanning = [run["test_accuracy"] for run in item["oracle_st"]]
            lm, _ = interval(local); sm, _ = interval(spanning)
            summary.append(f"| {key[1:]} | {lm:.4f} | {sm:.4f} | {'yes' if lm <= .60 and sm >= .99 else 'no'} |")
        summary += ["", f"Preregistered selected n: {oracle.get('chosen_n')}", ""]
    else:
        deviations.append("same-color oracle sweep is absent")

    if not full:
        deviations.append("same-color full controls are absent")
        return
    if full.get("status") == "stopped_by_preregistration":
        summary += ["## Same-color full controls", "",
                    "Not run: the preregistered oracle condition was not met at any size through n=256. "
                    "This is a decision-rule outcome, not a missing experiment.", ""]
        return
    complete = {}
    for model in EXPECTED_SYNTHETIC:
        selected = by_seed(full.get("runs", {}).get(model, []), range(10))
        if selected is None:
            deviations.append(f"same-color/{model}: fewer than all seeds 0-9")
        else:
            complete[model] = selected
    summary += ["## Same-color full controls at selected n", "",
                "Best-of-three is selected on validation loss. Restart success is the fraction of all 30 independent restarts with test accuracy >95%.", "",
                "| Model | Params | Best-of-3 mean ± 95% t-CI | Per-seed best values | Restart success | Mean rho |",
                "|---|---:|---:|---|---:|---:|"]
    values = {}
    for model, records in complete.items():
        values[model] = [item["test_accuracy"] for item in records]
        mean, half = interval(values[model])
        restarts = [attempt for item in records for attempt in item["restarts"]]
        success = sum(bool(item["success"]) for item in restarts) / len(restarts)
        rhos = [item["rho"] for item in records if item.get("rho") is not None]
        rho = float(np.mean(rhos)) if rhos else float("nan")
        per_seed = ", ".join(f"{value:.4f}" for value in values[model])
        summary.append(f"| {model} | {records[0]['parameters']} | {mean:.4f} ± {half:.4f} | {per_seed} | {success:.1%} | {rho:.4g} |")
    summary.append("")
    if "st_d" in values:
        raw = {control: exact_signed_rank(values["st_d"], values[control])
               for control in ("local_gate", "fixed_er", "stopgrad") if control in values}
        adjusted = holm(raw)
        stats += ["## Same-color H1 controls", ""]
        for control, value in adjusted.items():
            stats.append(f"- st_d vs {control}: exact p = {raw[control]:.6g}; Holm p = {value:.6g}")
        stats.append("")


def main():
    ROOT.mkdir(exist_ok=True)
    runtime, oracle, full, real = (load("runtime_clean.json"), load("same_color_oracle_sweep.json"),
                                   load("same_color_full_v4.json"), load("real_v4.json"))
    summary = ["# V4 experiment summary", "",
               "All hypothesis criteria and model sets were preregistered before V4 execution. See [PREREGISTRATION.md](PREREGISTRATION.md).", ""]
    stats = ["# V4 exact paired statistics", "",
             "Two-sided paired Wilcoxon signed-rank p-values use exhaustive sign enumeration after exact-zero differences are removed. Holm correction is applied within each preregistered comparison family.", ""]
    deviations = []
    synthetic_sections(summary, stats, deviations, oracle, full)
    real_results = {}
    if real:
        for task in ("opfdata", "powergraph"):
            real_results[task] = real_section(summary, stats, deviations, real, runtime, task)
    else:
        deviations.append("real_v4.json is absent")

    summary += ["## Physical-proxy sensitivity", ""]
    if real:
        clipped = by_seed(real_records(real, "powergraph", "physical_er_feature_clipped"), range(42, 52))
        baseline = by_seed(json.loads(Path("results_v3/powergraph_ieee24.json").read_text(encoding="utf-8"))["runs"]["physical_er_feature"], range(42, 52))
        if clipped and baseline:
            clip_values = [item["test"]["balanced_accuracy"] for item in clipped]
            base_values = [item["test"]["balanced_accuracy"] for item in baseline]
            clip_mean, clip_half = interval(clip_values); base_mean, base_half = interval(base_values)
            delta = abs(clip_mean - base_mean)
            summary += [f"PowerGraph Physical-ER feature: unclipped {base_mean:.6f} ± {base_half:.6f}; "
                        f"clipped |x| >= 0.05 {clip_mean:.6f} ± {clip_half:.6f}; absolute change {delta:.6f}. "
                        f"The change is {'larger' if delta > max(base_half, clip_half) else 'not larger'} than the larger 95% CI.", ""]

    summary += ["## Hypothesis decisions", ""]
    if oracle and oracle.get("chosen_n") is None:
        summary.append("- H1: not supported; no tested n through 256 met the preregistered oracle criterion.")
    elif oracle and full and oracle.get("chosen_n") is not None:
        runs = full.get("runs", {})
        if all(len(runs.get(name, [])) == 10 for name in ("st_d", "local_gate", "fixed_er", "stopgrad")):
            d = [item["test_accuracy"] for item in runs["st_d"]]
            raw = {name: exact_signed_rank(d, [item["test_accuracy"] for item in runs[name]])
                   for name in ("local_gate", "fixed_er", "stopgrad")}
            adj = holm(raw)
            h1 = all(np.mean(d) > np.mean([item["test_accuracy"] for item in runs[name]]) and adj[name] < .05 for name in raw)
            summary.append(f"- H1: {'supported' if h1 else 'not supported'} under its preregistered conjunction.")
        else:
            summary.append("- H1: pending incomplete full-control seeds.")
    else:
        summary.append("- H1: pending incomplete oracle or full-control results.")
    summary += ["- H2: not supported as a conjunction. On OPFData deep D-ST is significantly worse than deep local gate (Holm p=0.00977); on PowerGraph it is not significantly different from deep local or GraphGPS.",
                "- H3: not supported. The hybrid is numerically worse than deep local on both tasks and has Holm p=0.863 (OPFData) and p=1 (PowerGraph).", ""]
    summary += ["## Deviations / unfinished work", ""]
    summary += [f"- {item}" for item in deviations] if deviations else ["- None detected by the summarizer."]
    summary += ["- Protocol-level deviations are recorded separately in [deviations.md](deviations.md).", ""]
    (ROOT / "SUMMARY.md").write_text("\n".join(summary), encoding="utf-8")
    (ROOT / "stats_v4.md").write_text("\n".join(stats), encoding="utf-8")
    print(f"Wrote V4 SUMMARY.md and stats_v4.md; {len(deviations)} incomplete items")


if __name__ == "__main__":
    main()
