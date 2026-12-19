"""Apply the V9 preregistered rules (results_v9/PREREGISTRATION.md).

  python scripts/summarize_v9.py --select   # Stage A -> results_v9/selection.json (validation numbers only)
  python scripts/summarize_v9.py            # full report -> results_v9/SUMMARY.md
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
from summarize_v8 import by_model  # noqa: E402

DATASETS = ("zinc", "peptides_struct", "nci1")
GAIN, MIN_BEAT, MAX_SELECTED = 0.02, 2, 2
REFERENCES = ("gps_pyg", "gin", "local_gate")


def prescreen(directory: Path, skipped: dict) -> dict:
    table = {}
    for ds in DATASETS:
        path = directory / f"prescreen_{ds}.json"
        if ds in skipped or not path.exists():
            table[ds] = {"status": f"skipped: {skipped.get(ds, 'no prescreen file')}"}; continue
        runs = by_model(json.loads(path.read_text(encoding="utf-8")))
        need = ("rdgps_none", "rdgps_fixed", "rdgps_learned")
        if any(len(runs.get(m, {})) < 3 for m in need):
            table[ds] = {"status": "incomplete (fewer than 3 seeds for some model)", "seeds": {m: len(runs.get(m, {})) for m in need}}; continue
        mean = {m: float(np.mean([r["val_score"] for r in runs[m].values()])) for m in need}
        learned = runs["rdgps_learned"]; row = {"status": "ok", "mean_val": mean}
        for ref, tag in (("rdgps_fixed", "fixed"), ("rdgps_none", "none")):
            seeds = sorted(set(learned) & set(runs[ref]))
            row[f"gain_{tag}"] = (mean[ref] - mean["rdgps_learned"]) / mean[ref]
            row[f"beat_{tag}"] = int(sum(learned[s]["val_score"] < runs[ref][s]["val_score"] for s in seeds))
        row["qualifies"] = bool(row["gain_fixed"] >= GAIN and row["gain_none"] >= GAIN and row["beat_fixed"] >= MIN_BEAT and row["beat_none"] >= MIN_BEAT)
        table[ds] = row
    return table


def select(directory: Path) -> dict:
    skipped_path = directory / "skipped.json"
    skipped = json.loads(skipped_path.read_text(encoding="utf-8")) if skipped_path.exists() else {}
    table = prescreen(directory, skipped)
    chosen = sorted((d for d, t in table.items() if t.get("qualifies")), key=lambda d: -table[d]["gain_fixed"])[:MAX_SELECTED]
    selection = {"selected": chosen, "table": table,
                 "rule": f"learned beats fixed and none by >= {GAIN:.0%} on mean val and in >= {MIN_BEAT}/3 seeds each; top {MAX_SELECTED} by gain over fixed"}
    (directory / "selection.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
    return selection


def paired(runs, a, b):
    seeds = sorted(set(runs.get(a, {})) & set(runs.get(b, {})))
    return seeds, [runs[a][s]["test_score"] for s in seeds], [runs[b][s]["test_score"] for s in seeds]


def full_section(path: Path, ds: str, lines: list[str]) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8")); runs = by_model(payload)
    lines += [f"\n## {ds}: full comparison (test score, lower is better)\n", "| model | seeds | mean test | 95% CI | mean s/epoch |", "|---|---|---|---|---|"]
    for m in ("rdgps_learned", "rdgps_fixed", "rdgps_none", *REFERENCES):
        recs = list(runs.get(m, {}).values())
        if not recs:
            lines.append(f"| {m} | 0 | - | - | - |"); continue
        sc = [r["test_score"] for r in recs]
        lines.append(f"| {m} | {len(sc)} | {np.mean(sc):.4f} | {fmt(ci95(sc))} | {np.mean([r['seconds_per_epoch'] for r in recs]):.1f} |")
    if payload.get("failures"):
        lines.append(f"\nFAILED runs (not analysed): {payload['failures']}")
    rows, ps = [], []
    for ref in ("rdgps_fixed", "rdgps_none"):
        seeds, x, y = paired(runs, "rdgps_learned", ref)
        rows.append((ref, len(seeds), float(np.mean(x) - np.mean(y)) if seeds else float("nan"))); ps.append(exact_wilcoxon(x, y) if seeds else float("nan"))
    adj = holm(ps)
    lines += ["\n`rdgps_learned` vs the decision references (negative = learned better; exact paired Wilcoxon; Holm over 2):\n",
              "| reference | paired seeds | mean diff | p | Holm p |", "|---|---|---|---|---|"]
    for (ref, k, d), p, q in zip(rows, ps, adj):
        lines.append(f"| {ref} | {k} | {d:+.4f} | {fmt(p)} | {fmt(q)} |")
    lines.append("\nReported, not required:")
    for ref in REFERENCES:
        seeds, x, y = paired(runs, "rdgps_learned", ref)
        if seeds:
            lines.append(f"- vs `{ref}`: mean diff {np.mean(x) - np.mean(y):+.4f} over {len(seeds)} seeds, p = {fmt(exact_wilcoxon(x, y))}")
    complete = all(k >= 10 for _, k, _ in rows)
    win = complete and not any(math.isnan(q) for q in adj) and all(d < 0 and q < 0.05 for (_, _, d), q in zip(rows, adj))
    lines.append(f"\n**{ds}: {'WIN' if win else ('NOT A WIN' if complete else 'INCOMPLETE (< 10 paired seeds)')}**")
    return {"dataset": ds, "decidable": complete, "win": bool(win)}


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", type=Path, default=Path("results_v9")); ap.add_argument("--select", action="store_true")
    args = ap.parse_args()
    sel = select(args.dir)
    if args.select:
        print(json.dumps(sel, indent=2)); return
    lines = ["# V9 results (generated by scripts/summarize_v9.py)\n",
             "Rules: `PREREGISTRATION.md`. Win = `rdgps_learned` beats both `rdgps_fixed` and `rdgps_none` (Holm p < 0.05, 10 paired seeds) on >= 1 Stage-B dataset.\n",
             "## Stage A: kill test (validation only)\n",
             "| dataset | status | val none | val fixed | val learned | gain vs fixed | gain vs none | seeds (fixed/none) | passes |", "|---|---|---|---|---|---|---|---|---|"]
    for ds, t in sel["table"].items():
        if t["status"] != "ok":
            lines.append(f"| {ds} | {t['status']} | - | - | - | - | - | - | no |"); continue
        mv = t["mean_val"]
        lines.append(f"| {ds} | ok | {mv['rdgps_none']:.4f} | {mv['rdgps_fixed']:.4f} | {mv['rdgps_learned']:.4f} | {t['gain_fixed']:+.1%} | {t['gain_none']:+.1%} | "
                     f"{t['beat_fixed']}/3, {t['beat_none']}/3 | {'**yes**' if t['qualifies'] else 'no'} |")
    infeasible_path = args.dir / "infeasible.json"
    infeasible = json.loads(infeasible_path.read_text()) if infeasible_path.exists() else {}
    lines.append(f"\nSelected for Stage B: **{sel['selected'] or 'none'}**" + (f"; skipped as infeasible (forecast hours): {infeasible}" if infeasible else ""))
    verdicts = [full_section(args.dir / f"full_{ds}.json", ds, lines) for ds in sel["selected"] if (args.dir / f"full_{ds}.json").exists()]
    lines.append("\n## Overall verdict\n")
    if not sel["selected"]:
        lines.append("**Killed at Stage A: the learned resistance bias does not beat the fixed bias and plain GPS on validation.** Negative result.")
    elif not verdicts:
        lines.append("Stage B has not produced results yet" + (" (all selected datasets were infeasible)." if infeasible else "."))
    elif any(v["win"] for v in verdicts):
        lines.append(f"**WIN on: {[v['dataset'] for v in verdicts if v['win']]}**")
    elif all(v["decidable"] for v in verdicts):
        lines.append("**No win**: the learned bias does not beat both the fixed bias and plain GPS on any Stage-B dataset.")
    else:
        lines.append("Not yet decidable (fewer than 10 paired seeds).")
    (args.dir / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8"); print("\n".join(lines))


if __name__ == "__main__":
    main()
