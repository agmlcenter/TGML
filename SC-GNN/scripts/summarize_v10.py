"""Apply the V10 preregistered rules (results_v10/PREREGISTRATION.md) -> results_v10/SUMMARY.md.

  python scripts/summarize_v10.py [--dir results_v10]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from summarize_v7 import ci95, exact_wilcoxon, fmt, holm  # noqa: E402

TASKS = ("cycle3", "cycle4", "cycle5", "cycle6", "tailed_triangle", "chordal_cycle", "clique4", "path4",
         "triangle_rectangle", "zinc")
PRIMARY_TASKS = ("cycle3", "cycle4", "cycle5", "cycle6")   # hypothesis family: resistance encodes cycles
SECONDARY_TASKS = tuple(t for t in TASKS if t not in PRIMARY_TASKS)
PRIMARY_REFS = ("mpnn", "spd")
MIN_SEEDS = 10
# Normalised test MAE, Huang et al. ICLR 2023 (I2-GNN), as reproduced in Zhou et al. NeurIPS 2023 (DR-FWL) Table 1;
# means over 3 seeds.  Reported for context only, never part of the decision.
PUBLISHED = {
    "MPNN":           (0.3515, 0.2742, 0.2088, 0.1555, 0.3631, 0.3114, 0.1645, 0.1592, 0.2979),
    "ID-GNN":         (0.0006, 0.0022, 0.0490, 0.0495, 0.1053, 0.0454, 0.0026, 0.0273, 0.0628),
    "NGNN":           (0.0003, 0.0013, 0.0402, 0.0439, 0.1044, 0.0392, 0.0045, 0.0244, 0.0729),
    "GNNAK+":         (0.0004, 0.0041, 0.0133, 0.0238, 0.0043, 0.0112, 0.0049, 0.0075, 0.1311),
    "PPGN":           (0.0003, 0.0009, 0.0036, 0.0071, 0.0026, 0.0015, 0.1646, 0.0041, 0.0144),
    "I2-GNN":         (0.0003, 0.0016, 0.0028, 0.0082, 0.0011, 0.0010, 0.0003, 0.0041, 0.0013),
    "2-DRFWL(2) GNN": (0.0004, 0.0015, 0.0034, 0.0087, 0.0030, 0.0026, 0.0009, 0.0081, 0.0070),
}


def by_model(payload: dict) -> dict:
    out: dict = {}
    for rec in payload.get("runs", {}).values():
        if rec.get("test_score") is not None and math.isfinite(rec["test_score"]):
            out.setdefault(rec["model"], {})[int(rec["seed"])] = rec
    return out


def paired(runs: dict, a: str, b: str):
    seeds = sorted(set(runs.get(a, {})) & set(runs.get(b, {})))
    return seeds, [runs[a][s]["test_score"] for s in seeds], [runs[b][s]["test_score"] for s in seeds]


def _family(all_runs: dict, tasks: tuple[str, ...]) -> tuple[list[dict], dict]:
    """rd vs mpnn and rd vs spd for every task of a family; Holm over the family's 2 x len(tasks) comparisons.
    A task is won iff rd has lower mean test error than both references, both Holm p < 0.05, >= 10 paired seeds."""
    rows, ps = [], []
    for task in tasks:
        for ref in PRIMARY_REFS:
            seeds, x, y = paired(all_runs.get(task, {}), "rd", ref)
            ok = len(seeds) >= MIN_SEEDS
            rows.append({"task": task, "ref": ref, "n": len(seeds), "diff": float(np.mean(x) - np.mean(y)) if seeds else math.nan,
                         "rel": float((np.mean(y) - np.mean(x)) / np.mean(y)) if seeds and np.mean(y) else math.nan,
                         "wins": int(sum(a < b for a, b in zip(x, y))), "complete": ok})
            ps.append(exact_wilcoxon(x, y) if ok else math.nan)
    for row, p, q in zip(rows, ps, holm(ps)):
        row["p"], row["holm"] = p, q
    verdict = {}
    for task in tasks:
        mine = [r for r in rows if r["task"] == task]
        complete = all(r["complete"] for r in mine)
        verdict[task] = {"complete": complete,
                         "win": bool(complete and all(r["diff"] < 0 and not math.isnan(r["holm"]) and r["holm"] < 0.05 for r in mine))}
    return rows, verdict


def decide(all_runs: dict[str, dict]) -> dict:
    """Primary family (cycle tasks) decides V10; secondary family (graphlets + ZINC) and rd_learned vs rd are
    reported with their own Holm corrections."""
    primary, ptasks = _family(all_runs, PRIMARY_TASKS)
    secondary, stasks = _family(all_runs, SECONDARY_TASKS)
    learned, lps = [], []
    for task in TASKS:
        seeds, x, y = paired(all_runs.get(task, {}), "rd_learned", "rd")
        ok = len(seeds) >= MIN_SEEDS
        learned.append({"task": task, "n": len(seeds), "diff": float(np.mean(x) - np.mean(y)) if seeds else math.nan, "complete": ok})
        lps.append(exact_wilcoxon(x, y) if ok else math.nan)
    for row, p, q in zip(learned, lps, holm(lps)):
        row["p"], row["holm"] = p, q
    return {"primary": primary, "tasks": ptasks, "secondary": secondary, "secondary_tasks": stasks, "learned": learned,
            "wins": [t for t, v in ptasks.items() if v["win"]], "secondary_wins": [t for t, v in stasks.items() if v["win"]]}


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", type=Path, default=Path("results_v10")); args = ap.parse_args()
    all_runs, failures = {}, {}
    for task in TASKS:
        path = args.dir / f"{task}.json"
        if path.exists():
            payload = json.loads(path.read_text(encoding="utf-8"))
            all_runs[task] = by_model(payload)
            if payload.get("failures"): failures[task] = payload["failures"]
    dec = decide(all_runs)
    lines = ["# V10 results (generated by scripts/summarize_v10.py)\n",
             "Rules: `PREREGISTRATION.md`. A task is won when `rd` (resistance pair features) beats both `mpnn` and `spd` "
             "(identical pairs, shortest-path distance only): lower mean test error, exact paired two-sided Wilcoxon, "
             f"Holm within the family, p < 0.05, {MIN_SEEDS} paired seeds. Primary family (decides V10): {list(PRIMARY_TASKS)}. "
             f"Secondary family (reported): {list(SECONDARY_TASKS)}.\n",
             "## Test error per task (counting: normalised MAE; zinc: MAE; lower is better)\n",
             "| task | mpnn | spd | rd | rd_learned | seeds (mpnn/spd/rd/learned) |", "|---|---|---|---|---|---|"]
    for task in TASKS:
        runs = all_runs.get(task, {})
        cell = lambda m: (f"{np.mean([r['test_score'] for r in runs[m].values()]):.4f} ± {fmt(ci95([r['test_score'] for r in runs[m].values()]))}"
                          if runs.get(m) else "-")
        lines.append(f"| {task} | {cell('mpnn')} | {cell('spd')} | {cell('rd')} | {cell('rd_learned')} | "
                     f"{'/'.join(str(len(runs.get(m, {}))) for m in ('mpnn', 'spd', 'rd', 'rd_learned'))} |")
    for title, key in (("Primary family: cycle counting (Holm over 8)", "primary"), ("Secondary family: graphlets + ZINC (Holm over 12)", "secondary")):
        lines += [f"\n## {title} (`rd` minus reference; negative = rd better)\n",
                  "| task | reference | paired seeds | mean diff | rel. error reduction | rd wins | p | Holm p |", "|---|---|---|---|---|---|---|---|"]
        for r in dec[key]:
            lines.append(f"| {r['task']} | {r['ref']} | {r['n']} | {fmt(r['diff'])} | {fmt(r['rel'] * 100, 1)}% | {r['wins']}/{r['n']} | {fmt(r['p'])} | {fmt(r['holm'])} |")
    lines += ["\n## Exploratory: `rd_learned` vs `rd`, Holm over tasks\n",
              "| task | paired seeds | mean diff | p | Holm p |", "|---|---|---|---|---|"]
    for r in dec["learned"]:
        lines.append(f"| {r['task']} | {r['n']} | {fmt(r['diff'])} | {fmt(r['p'])} | {fmt(r['holm'])} |")
    lines += ["\n## Context: published normalised test MAE on the same counting benchmark (3-seed means; not part of the decision)\n",
              "| model | " + " | ".join(TASKS[:9]) + " |", "|---|" + "---|" * 9]
    for name, vals in PUBLISHED.items():
        lines.append(f"| {name} (published) | " + " | ".join(f"{v:.4f}" for v in vals) + " |")
    ours = []
    for task in TASKS[:9]:
        recs = all_runs.get(task, {}).get("rd", {})
        ours.append(f"{np.mean([r['test_score'] for r in recs.values()]):.4f}" if recs else "-")
    lines.append("| **rd (this work)** | " + " | ".join(ours) + " |")
    if failures:
        lines.append(f"\nFAILED runs (not analysed): {json.dumps(failures)}")
    lines.append("\n## Verdict\n")
    if dec["wins"]:
        lines.append(f"**WIN (primary family) on {len(dec['wins'])} cycle task(s): {dec['wins']}**: rd beats both mpnn and spd after Holm.")
    elif all(v["complete"] for v in dec["tasks"].values()):
        lines.append("**No win**: rd does not beat both mpnn and spd on any cycle task after Holm correction.")
    else:
        incomplete = [t for t, v in dec["tasks"].items() if not v["complete"]]
        lines.append(f"Not yet decidable for {incomplete} (fewer than {MIN_SEEDS} paired seeds). Primary wins so far: none.")
    lines.append(f"\nSecondary family wins (reported, not decisive): {dec['secondary_wins'] or 'none'}.")
    (args.dir / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (args.dir / "decision.json").write_text(json.dumps(dec, indent=2, default=float), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
