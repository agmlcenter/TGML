from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from summarize_v4 import exact_signed_rank, holm, interval


MODELS = ("gcn", "gat", "local_gate", "degree_gate", "fixed_er", "stopgrad",
          "st_a", "st_d", "oracle_local", "oracle_st")
CONTROLS = ("fixed_er", "stopgrad", "local_gate")
ROOT = Path("results_v5")


def main():
    lines = ["# V5 cycle-barrier results", ""]
    for n in (24, 40, 64):
        runs = json.loads((ROOT / f"cycle_n{n}.json").read_text(encoding="utf-8"))["runs"]
        values = {}; lines += [f"## n={n}", "", "| Model | Mean ± 95% t-CI | Seed successes | Restart success | Mean rho |",
                               "|---|---:|---:|---:|---:|"]
        for model in MODELS:
            records = sorted(runs[model], key=lambda item: item["seed"])
            values[model] = [item["test_accuracy"] for item in records]
            mean, half = interval(values[model]); seed_success = sum(bool(item["success"]) for item in records)
            attempts = [attempt for item in records for attempt in item["restarts"]]
            restart_success = sum(bool(item["success"]) for item in attempts) / len(attempts)
            rhos = [item["rho"] for item in records if item.get("rho") is not None]
            rho = float(np.mean(rhos)) if rhos else float("nan")
            lines.append(f"| {model} | {mean:.4f} ± {half:.4f} | {seed_success}/10 | {restart_success:.1%} | {rho:.4g} |")
        lines += ["", "Holm-corrected exact paired Wilcoxon:", ""]
        for reference in ("st_d", "st_a"):
            raw = {model: exact_signed_rank(values[reference], values[model]) for model in CONTROLS}
            adjusted = holm(raw)
            for model in CONTROLS:
                lines.append(f"- {reference} vs {model}: exact p={raw[model]:.6g}, Holm p={adjusted[model]:.6g}")
        audit = json.loads((ROOT / f"cycle_audit_n{n}.json").read_text(encoding="utf-8"))["runs"]
        lines += ["", "Colour-blind audit:", ""]
        for model, records in audit.items():
            scores = [item["test_accuracy"] for item in records]
            lines.append(f"- {model}: mean={np.mean(scores):.4f}; values={', '.join(f'{value:.3f}' for value in scores)}")
        lines.append("")
    (ROOT / "cycle_results.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__": main()
