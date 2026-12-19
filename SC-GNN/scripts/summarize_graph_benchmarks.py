from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np


def confidence_interval(values: list[float]) -> float:
    """Return a normal-approximation 95% half interval (zero for one seed)."""
    if len(values) < 2:
        return 0.0
    return 1.96 * float(np.std(values, ddof=1)) / math.sqrt(len(values))


def summarize(result_file: Path) -> list[dict[str, object]]:
    payload = json.loads(result_file.read_text(encoding="utf-8"))
    expected = {seed.strip() for seed in payload.get("config", {}).get("seeds", "").split(",") if seed.strip()}
    rows: list[dict[str, object]] = []
    for model, seed_results in payload.get("results", {}).items():
        completed = sorted(seed_results)
        metric_names = sorted(
            {
                name
                for result in seed_results.values()
                for name, value in result.items()
                if isinstance(value, (int, float)) and not isinstance(value, bool)
            }
        )
        for metric in metric_names:
            values = [float(seed_results[seed][metric]) for seed in completed if metric in seed_results[seed]]
            if not values:
                continue
            rows.append(
                {
                    "model": model,
                    "metric": metric,
                    "mean": float(np.mean(values)),
                    "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                    "ci95": confidence_interval(values),
                    "n": len(values),
                    "completed_seeds": ",".join(completed),
                    "complete": not expected or expected.issubset(completed),
                }
            )
    return rows


def write_outputs(result_file: Path, rows: list[dict[str, object]]) -> tuple[Path, Path]:
    csv_path = result_file.with_name(f"{result_file.stem}_summary.csv")
    markdown_path = result_file.with_name(f"{result_file.stem}_summary.md")
    fields = ["model", "metric", "mean", "std", "ci95", "n", "completed_seeds", "complete"]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    preferred = ("test_macro_f1", "average_precision", "roc_auc", "attention_average_precision", "attention_roc_auc")
    selected = [row for metric in preferred for row in rows if row["metric"] == metric]
    lines = ["| Model | Metric | Mean +/- 95% CI | Seeds | Complete |", "|---|---|---:|---:|:---:|"]
    for row in selected:
        lines.append(
            f"| {row['model']} | {row['metric']} | {row['mean']:.4f} +/- {row['ci95']:.4f} "
            f"| {row['n']} | {'yes' if row['complete'] else 'no'} |"
        )
    markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return csv_path, markdown_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate partially or fully completed graph benchmark JSON files.")
    parser.add_argument("result_files", nargs="+", type=Path)
    args = parser.parse_args()
    for result_file in args.result_files:
        rows = summarize(result_file)
        csv_path, markdown_path = write_outputs(result_file, rows)
        print(f"Wrote {csv_path} and {markdown_path} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
