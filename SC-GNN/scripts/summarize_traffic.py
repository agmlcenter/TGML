from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Combine multi-seed traffic forecasting results")
    parser.add_argument("inputs", nargs="+")
    parser.add_argument("--output-root", default="results_v2/traffic_full")
    args = parser.parse_args()
    rows = []
    combined = {}
    for filename in args.inputs:
        payload = json.loads(Path(filename).read_text(encoding="utf-8"))
        dataset = payload.get("dataset_name", payload.get("config", {}).get("dataset", "METR-LA"))
        combined[dataset] = payload.get("summary", {})
        for model, summary in payload.get("summary", {}).items():
            row = {"dataset": dataset, "model": model, "num_seeds": summary["num_seeds"], "seconds_mean": summary["seconds_mean"], "peak_memory_mb_mean": summary["peak_memory_mb_mean"]}
            for horizon in ("3", "6", "12"):
                for metric in ("mae", "rmse", "mape"):
                    stats = summary["test"][horizon][metric]
                    for statistic in ("mean", "std", "ci95"):
                        row[f"h{horizon}_{metric}_{statistic}"] = stats[statistic]
            rows.append(row)
    rows.sort(key=lambda row: (row["dataset"], row["h12_mae_mean"]))
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "traffic_summary.json").write_text(json.dumps(combined, indent=2, sort_keys=True), encoding="utf-8")
    with (output_root / "traffic_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else [])
        if rows:
            writer.writeheader(); writer.writerows(rows)
    for row in rows:
        print(f"{row['dataset']:8s} {row['model']:8s} n={row['num_seeds']} MAE@60={row['h12_mae_mean']:.4f} +/- {row['h12_mae_ci95']:.4f}")


if __name__ == "__main__":
    main()
