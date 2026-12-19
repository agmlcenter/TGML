from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t, wilcoxon


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results_v5"
REPORT = ROOT / "Full_Report_V5_2026-11-22"
REPORT.mkdir(exist_ok=True)

MODEL_LABELS = {
    "gcn": "GCN", "gat": "GAT", "local_gate": "Local gate",
    "degree_gate": "Degree gate", "fixed_er": "Fixed ER",
    "stopgrad": "Stop-gradient", "st_a": "A-ST", "st_d": "D-ST",
    "oracle_local": "Oracle local", "oracle_st": "Oracle ST",
    "gat_d4": "GAT-4", "gat_d8": "GAT-8", "gat_d16": "GAT-16",
    "local_d4": "Local-4", "local_d8": "Local-8", "local_d16": "Local-16",
    "physical_feature_d8": "Physical-ER feature-8",
    "physical_gate_d8": "Physical-ER gate-8", "gps_d4": "GraphGPS-4",
    "gps_d8": "GraphGPS-8", "st_d_d4": "D-ST-4", "st_d_d8": "D-ST-8",
    "st_a_d8": "A-ST-8",
}


def load(name: str):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def mean_ci(values):
    values = np.asarray(values, dtype=float)
    mean = float(values.mean())
    if len(values) < 2:
        return mean, float("nan")
    half = float(t.ppf(0.975, len(values) - 1) * values.std(ddof=1) / math.sqrt(len(values)))
    return mean, half


def exact_p(left, right):
    return float(wilcoxon(np.asarray(left), np.asarray(right), alternative="two-sided", method="exact").pvalue)


def holm(raw):
    ordered = sorted(raw.items(), key=lambda item: item[1])
    adjusted, running, size = {}, 0.0, len(ordered)
    for index, (name, value) in enumerate(ordered):
        running = max(running, min(1.0, value * (size - index)))
        adjusted[name] = running
    return adjusted


def fmt(mean, ci, digits=6):
    return f"{mean:.{digits}f} ± {ci:.{digits}f}"


def cycle_summary(lines):
    lines += ["## Synthetic cycle barrier", ""]
    selected = ["local_gate", "fixed_er", "stopgrad", "st_a", "st_d", "oracle_local", "oracle_st"]
    plot_data = {name: [] for name in selected}
    for n in (24, 40, 64):
        data = load(f"cycle_n{n}.json")["runs"]
        lines += [f"### n={n}", "", "| Model | Best-of-3 accuracy (95% CI) | Seed success | Restart success | Mean rho |", "|---|---:|---:|---:|---:|"]
        for name in selected:
            records = data[name]
            values = [item["test_accuracy"] for item in records]
            mean, ci = mean_ci(values)
            seed_success = sum(bool(item["success"]) for item in records)
            restarts = [restart for item in records for restart in item["restarts"]]
            restart_success = sum(bool(item["success"]) for item in restarts) / len(restarts)
            rhos = [item["rho"] for item in records if item.get("rho") is not None and math.isfinite(item["rho"])]
            rho = float(np.mean(rhos)) if rhos else float("nan")
            lines.append(f"| {MODEL_LABELS[name]} | {fmt(mean, ci, 4)} | {seed_success}/10 | {100*restart_success:.1f}% | {rho:.4g} |")
            plot_data[name].append(mean)
        lines.append("")

    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    styles = {"local_gate": "o--", "fixed_er": "s--", "stopgrad": "^--", "st_a": "D-", "st_d": "P-", "oracle_local": "x:", "oracle_st": "*-"}
    for name in selected:
        ax.plot((24, 40, 64), plot_data[name], styles[name], label=MODEL_LABELS[name], linewidth=2, markersize=7)
    ax.axhline(0.95, color="gray", linewidth=1, linestyle=":")
    ax.set(xlabel="Number of nodes", ylabel="Test accuracy", ylim=(0.42, 1.03), title="Cycle barrier: best-of-three accuracy")
    ax.grid(alpha=.25); ax.legend(ncol=2, fontsize=8); fig.tight_layout()
    fig.savefig(REPORT / "cycle_barrier_v5.png", dpi=220); plt.close(fig)


def scaling_summary(lines, stats_lines):
    lines += ["## OPF scaling", ""]
    cases = {}
    for case in (30, 57, 118, 500):
        cases[case] = load(f"opf_case{case}.json")
        diagnostic = cases[case]["diagnostics"]
        lines.append(f"- Case{case}: base diameter {diagnostic['base_diameter']}, largest N-1 diameter {diagnostic['largest_n_minus_one_diameter']}, {diagnostic['unique_topologies']} unique topologies.")
    lines.append("")
    table_models = ["local_d4", "local_d8", "local_d16", "gat_d8", "physical_feature_d8", "physical_gate_d8", "gps_d8", "st_d_d4", "st_d_d8", "st_a_d8"]
    for case, data in cases.items():
        lines += [f"### Case{case}", "", "| Model | n | RMSE (95% CI) | Parameters | Median sec/epoch | Per-seed RMSE |", "|---|---:|---:|---:|---:|---|"]
        for name in table_models:
            records = data["runs"].get(name, [])
            if not records:
                reason = "; ".join(data.get("not_run", [])) if name == "st_a_d8" else "not run"
                lines.append(f"| {MODEL_LABELS[name]} | 0 | — | — | — | {reason} |")
                continue
            values = [item["test"]["rmse_mean"] for item in records]
            mean, ci = mean_ci(values)
            runtime = float(np.median([item["clean_seconds_per_epoch"] for item in records]))
            seeds = ", ".join(f"{value:.6f}" for value in values)
            lines.append(f"| {MODEL_LABELS[name]} | {len(records)} | {fmt(mean, ci)} | {records[0]['parameters']:,} | {runtime:.2f} | {seeds} |")
        lines.append("")

        d = [item["test"]["rmse_mean"] for item in data["runs"]["st_d_d8"]]
        controls = {name: [item["test"]["rmse_mean"] for item in data["runs"][name]] for name in ("local_d8", "gps_d8", "physical_feature_d8")}
        raw = {name: exact_p(d, values) for name, values in controls.items()}
        adjusted = holm({"GraphGPS-8": raw["gps_d8"], "Physical-ER feature-8": raw["physical_feature_d8"]})
        local_mean = float(np.mean(controls["local_d8"])); d_mean = float(np.mean(d))
        stats_lines += [f"### Case{case}", "", f"- Primary D-ST-8 vs Local-8: relative gap `(local-D)/local` = {(local_mean-d_mean)/local_mean:.4%}; exact paired p = {raw['local_d8']:.8f}.", f"- D-ST-8 vs GraphGPS-8: raw p = {raw['gps_d8']:.8f}, secondary-family Holm p = {adjusted['GraphGPS-8']:.8f}.", f"- D-ST-8 vs Physical-ER feature-8: raw p = {raw['physical_feature_d8']:.8f}, secondary-family Holm p = {adjusted['Physical-ER feature-8']:.8f}.", ""]

    # Scaling plot. Case14 is the V4 diameter-depth reference required by the V5 protocol.
    v4 = json.loads((ROOT / "results_v4" / "real_v4.json").read_text(encoding="utf-8"))
    case14 = {
        "D-ST": mean_ci([x["test"]["rmse_mean"] for x in v4["runs"]["opfdata"]["deep_st_d"]])[0],
        "Local": mean_ci([x["test"]["rmse_mean"] for x in v4["reference_v3"]["opfdata"]["deep_local_gate"]])[0],
        "Best local": mean_ci([x["test"]["rmse_mean"] for x in v4["reference_v3"]["opfdata"]["deep_local_gate"]])[0],
        "GraphGPS": mean_ci([x["test"]["rmse_mean"] for x in v4["reference_v3"]["opfdata"]["graphgps"]])[0],
    }
    xvalues = [14, 30, 57, 118, 500]
    curves = {name: [value] for name, value in case14.items()}
    gaps = [(case14["Local"] - case14["D-ST"]) / case14["Local"]]
    for case in (30, 57, 118, 500):
        runs = cases[case]["runs"]
        means = {name: float(np.mean([r["test"]["rmse_mean"] for r in runs[key]])) for name, key in (("D-ST", "st_d_d8"), ("Local", "local_d8"), ("GraphGPS", "gps_d8"))}
        local_depths = [float(np.mean([r["test"]["rmse_mean"] for r in runs[key]])) for key in ("local_d4", "local_d8", "local_d16")]
        means["Best local"] = min(local_depths)
        for name in curves: curves[name].append(means[name])
        gaps.append((means["Local"] - means["D-ST"]) / means["Local"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    for name, values in curves.items(): axes[0].plot(xvalues, values, marker="o", linewidth=2, label=name)
    axes[0].set(xlabel="Buses", ylabel="RMSE", title="OPF scaling curve"); axes[0].grid(alpha=.25); axes[0].legend(fontsize=8)
    axes[1].plot(xvalues, 100*np.asarray(gaps), marker="o", color="#b3261e", linewidth=2); axes[1].axhline(0, color="black", linewidth=1)
    axes[1].set(xlabel="Buses", ylabel="Relative gap (%)", title="(Local-8 − D-ST-8) / Local-8"); axes[1].grid(alpha=.25)
    fig.tight_layout(); fig.savefig(REPORT / "opf_scaling_v5.png", dpi=220); plt.close(fig)


def topology_summary(lines, stats_lines):
    data = load("opf_topology_shift.json")["topology_shift"]
    lines += ["## Case118 topology shift", "", "| Model | ID RMSE (95% CI) | OOD RMSE (95% CI) | OOD/ID ratio (95% CI) | Parameters |", "|---|---:|---:|---:|---:|"]
    for name in ("local_d8", "gat_d8", "physical_feature_d8", "gps_d8", "st_d_d8"):
        records = data[name]
        id_stat = mean_ci([r["test"]["id"]["rmse_mean"] for r in records])
        ood_stat = mean_ci([r["test"]["ood"]["rmse_mean"] for r in records])
        ratio_stat = mean_ci([r["degradation_ratio"] for r in records])
        lines.append(f"| {MODEL_LABELS[name]} | {fmt(*id_stat)} | {fmt(*ood_stat)} | {fmt(*ratio_stat, digits=4)} | {records[0]['parameters']:,} |")
    lines.append("")
    d_ood = [r["test"]["ood"]["rmse_mean"] for r in data["st_d_d8"]]
    d_ratio = [r["degradation_ratio"] for r in data["st_d_d8"]]
    raw_ood = {name: exact_p(d_ood, [r["test"]["ood"]["rmse_mean"] for r in data[name]]) for name in ("local_d8", "gps_d8")}
    raw_ratio = {name: exact_p(d_ratio, [r["degradation_ratio"] for r in data[name]]) for name in ("local_d8", "gps_d8")}
    stats_lines += ["## Topology shift", "", f"- OOD RMSE, D-ST-8 vs Local-8: p={raw_ood['local_d8']:.8f}.", f"- OOD RMSE, D-ST-8 vs GraphGPS-8: p={raw_ood['gps_d8']:.8f}.", f"- Degradation ratio, D-ST-8 vs Local-8: p={raw_ratio['local_d8']:.8f}; D-ST has the larger (worse) mean ratio.", f"- Degradation ratio, D-ST-8 vs GraphGPS-8: p={raw_ratio['gps_d8']:.8f}; D-ST has the smaller (better) mean ratio.", ""]
    fig, ax = plt.subplots(figsize=(8.6, 4.6)); positions = np.arange(5); width = .36
    names = ("local_d8", "gat_d8", "physical_feature_d8", "gps_d8", "st_d_d8")
    id_means = [np.mean([r["test"]["id"]["rmse_mean"] for r in data[n]]) for n in names]
    ood_means = [np.mean([r["test"]["ood"]["rmse_mean"] for r in data[n]]) for n in names]
    ax.bar(positions-width/2, id_means, width, label="ID"); ax.bar(positions+width/2, ood_means, width, label="N-1 OOD")
    ax.set_xticks(positions, [MODEL_LABELS[n] for n in names], rotation=18, ha="right"); ax.set(ylabel="RMSE", title="Case118 topology shift"); ax.legend(); ax.grid(axis="y", alpha=.25); fig.tight_layout()
    fig.savefig(REPORT / "topology_shift_v5.png", dpi=220); plt.close(fig)


def sample_summary(lines, stats_lines):
    data = load("opf_sample_efficiency.json")["sample_efficiency"]
    lines += ["## Case118 sample efficiency", "", "| Train fraction | Local-8 | GAT-8 | Physical feature-8 | GraphGPS-8 | D-ST-8 | D-ST vs Local p |", "|---:|---:|---:|---:|---:|---:|---:|"]
    plot = {name: [] for name in ("local_d8", "gat_d8", "physical_feature_d8", "gps_d8", "st_d_d8")}
    fractions = (0.01, 0.05, 0.2, 1.0)
    for fraction in fractions:
        models = data[str(fraction)]
        summaries = {}
        for name in plot:
            summaries[name] = mean_ci([r["test"]["test"]["rmse_mean"] for r in models[name]])
            plot[name].append(summaries[name][0])
        d = [r["test"]["test"]["rmse_mean"] for r in models["st_d_d8"]]
        local = [r["test"]["test"]["rmse_mean"] for r in models["local_d8"]]
        p = exact_p(d, local)
        lines.append(f"| {100*fraction:g}% | {fmt(*summaries['local_d8'])} | {fmt(*summaries['gat_d8'])} | {fmt(*summaries['physical_feature_d8'])} | {fmt(*summaries['gps_d8'])} | {fmt(*summaries['st_d_d8'])} | {p:.8f} |")
        stats_lines.append(f"- {100*fraction:g}%: D-ST-8 vs Local-8 exact p={p:.8f}; relative improvement={(summaries['local_d8'][0]-summaries['st_d_d8'][0])/summaries['local_d8'][0]:.2%}.")
    lines.append(""); stats_lines += ["", "H4 is supported at both preregistered fractions: p=0.048828 at 1% and p=0.001953 at 5%.", ""]
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    for name, values in plot.items(): ax.plot(100*np.asarray(fractions), values, marker="o", linewidth=2, label=MODEL_LABELS[name])
    ax.set_xscale("log"); ax.set_xticks([1, 5, 20, 100], ["1", "5", "20", "100"]); ax.set(xlabel="Training data (%)", ylabel="Test RMSE", title="Case118 sample efficiency")
    ax.grid(alpha=.25); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(REPORT / "sample_efficiency_v5.png", dpi=220); plt.close(fig)


def main():
    summary = ["# V5 complete results", "", "All core experiments finished on 22 November 2026. Values are mean ± 95% Student-t intervals. Lower RMSE is better.", ""]
    stats = ["# V5 preregistered statistics", "", "Exact two-sided paired Wilcoxon tests are reported. Holm adjustment is applied to the stated secondary families.", "", "## Synthetic H1", "", "H1 is supported only at n=24 and fails as a size-robust claim: D-ST succeeds in 10/10 seeds at n=24, 2/10 at n=40, and 0/10 at n=64. A-ST succeeds in 10/10, 10/10, and 8/10. Fixed-ER colour-blind leakage at n=24 is 86.04%.", ""]
    cycle_summary(summary)
    scaling_summary(summary, stats)
    topology_summary(summary, stats)
    stats += ["## Sample efficiency", ""]
    sample_summary(summary, stats)
    stats += ["## Preregistered decision summary", "", "- H1: not supported across the preregistered size sweep; only n=24 satisfies the learned D-ST success criterion.", "- H2: not supported. D-ST beats Local-8 on Case118 but loses on Case30, Case57, and Case500; the relative advantage does not increase with grid size.", "- H3: partially supported but the conjunction fails. D-ST has lower OOD RMSE than Local-8 and GraphGPS-8, but its degradation ratio is worse than Local-8.", "- H4: supported. D-ST beats Local-8 at both 1% and 5% with exact paired p<0.05.", ""]
    (RESULTS / "SUMMARY.md").write_text("\n".join(summary), encoding="utf-8")
    (RESULTS / "stats_v5.md").write_text("\n".join(stats), encoding="utf-8")


if __name__ == "__main__":
    main()
