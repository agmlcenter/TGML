"""Apply the V8 preregistered rules (results_v8/PREREGISTRATION.md).

  python scripts/summarize_v8.py --select   # Stage A -> results_v8/selection.json (validation numbers only)
  python scripts/summarize_v8.py            # full report -> results_v8/SUMMARY.md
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

DATASETS = ("zinc", "peptides_struct", "nci1")
MPNN = ("gcn", "gin", "gat", "local_gate", "fixed_er", "stopgrad")
GAIN_THRESHOLD, MIN_SEEDS_BEAT, MAX_SELECTED = 0.03, 2, 2


def by_model(payload: dict) -> dict[str, dict[int, dict]]:
    out: dict[str, dict[int, dict]] = {}
    for key, rec in payload["runs"].items():
        model, seed = key.split("/seed")
        if not rec.get("diverged"):
            out.setdefault(model, {})[int(seed)] = rec
    return out


def prescreen(directory: Path, skipped: dict[str, str]) -> dict[str, dict]:
    table: dict[str, dict] = {}
    for ds in DATASETS:
        path = directory / f"prescreen_{ds}.json"
        if ds in skipped or not path.exists():
            table[ds] = {"status": f"skipped: {skipped.get(ds, 'no prescreen file')}"}; continue
        runs = by_model(json.loads(path.read_text(encoding="utf-8")))
        need = ("local_gate", "fixed_feature", "fixed_er")
        if any(m not in runs or len(runs[m]) < 3 for m in need):
            table[ds] = {"status": "incomplete (fewer than 3 seeds for some model)", "seeds": {m: len(runs.get(m, {})) for m in need}}; continue
        mean = {m: float(np.mean([r["val_score"] for r in runs[m].values()])) for m in need}
        better = min(("fixed_feature", "fixed_er"), key=mean.get)
        seeds = sorted(set(runs["local_gate"]) & set(runs[better]))
        beat = sum(runs[better][s]["val_score"] < runs["local_gate"][s]["val_score"] for s in seeds)
        gain = (mean["local_gate"] - mean[better]) / mean["local_gate"]
        table[ds] = {"status": "ok", "mean_val": mean, "better": better, "gain": gain, "seeds_beat": int(beat), "n_seeds": len(seeds),
                     "qualifies": bool(gain >= GAIN_THRESHOLD and beat >= MIN_SEEDS_BEAT)}
    return table


def select(directory: Path) -> dict:
    skipped_path = directory / "skipped.json"
    skipped = json.loads(skipped_path.read_text(encoding="utf-8")) if skipped_path.exists() else {}
    table = prescreen(directory, skipped)
    qualified = sorted((d for d, t in table.items() if t.get("qualifies")), key=lambda d: -table[d]["gain"])[:MAX_SELECTED]
    selection = {"selected": qualified, "table": table, "rule": f"gain >= {GAIN_THRESHOLD:.0%} and better resistance model wins >= {MIN_SEEDS_BEAT}/3 seeds; top {MAX_SELECTED} by gain"}
    (directory / "selection.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
    return selection


def full_section(path: Path, ds: str, lines: list[str]) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8")); runs = by_model(payload)
    lines += [f"\n## {ds}: full comparison (test score, lower is better; MAE for regression, error rate for NCI1)\n",
              "| model | seeds | mean test | 95% CI | mean s/epoch |", "|---|---|---|---|---|"]
    for m in (*MPNN, "st_a_stable", "gps"):
        recs = list(runs.get(m, {}).values())
        if not recs:
            lines.append(f"| {m} | 0 | - | - | - |"); continue
        sc = [r["test_score"] for r in recs]
        lines.append(f"| {m} | {len(sc)} | {np.mean(sc):.4f} | {fmt(ci95(sc))} | {np.mean([r['seconds_per_epoch'] for r in recs]):.1f} |")
    if payload.get("failures"):
        lines.append(f"\nFAILED runs (not analysed): {payload['failures']}")
    verdict = {"dataset": ds, "decidable": False, "win": False}
    method = runs.get("st_a_stable", {})
    if not method:
        return verdict
    rows, pvals = [], []
    for ref in MPNN:
        seeds = sorted(set(method) & set(runs.get(ref, {})))
        a = [method[s]["test_score"] for s in seeds]; b = [runs[ref][s]["test_score"] for s in seeds]
        rows.append((ref, len(seeds), float(np.mean(a) - np.mean(b)) if seeds else float("nan"))); pvals.append(exact_wilcoxon(a, b) if seeds else float("nan"))
    adj = holm(pvals)
    lines += ["\n`st_a_stable` vs MPNN family (negative diff = method better; exact paired Wilcoxon; Holm over 6):\n",
              "| reference | paired seeds | mean diff | p | Holm p |", "|---|---|---|---|---|"]
    for (ref, k, diff), p, q in zip(rows, pvals, adj):
        lines.append(f"| {ref} | {k} | {diff:+.4f} | {fmt(p)} | {fmt(q)} |")
    seeds_gps = sorted(set(method) & set(runs.get("gps", {})))
    if seeds_gps:
        a = [method[s]["test_score"] for s in seeds_gps]; b = [runs["gps"][s]["test_score"] for s in seeds_gps]
        lines.append(f"\nReference (not required): vs GraphGPS mean diff {np.mean(a) - np.mean(b):+.4f} over {len(seeds_gps)} seeds, p = {fmt(exact_wilcoxon(a, b))}")
    complete = all(k >= 10 for _, k, _ in rows)
    win = complete and all(diff < 0 and q < 0.05 for (_, _, diff), q in zip(rows, adj) if not math.isnan(q)) and not any(math.isnan(q) for q in adj)
    verdict.update({"decidable": complete, "win": bool(win)})
    lines.append(f"\n**{ds}: {'WIN' if win else ('NOT A WIN' if complete else 'INCOMPLETE (< 10 paired seeds)')}**")
    return verdict


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", type=Path, default=Path("results_v8")); ap.add_argument("--select", action="store_true")
    args = ap.parse_args()
    if args.select:
        sel = select(args.dir); print(json.dumps(sel, indent=2)); return
    sel = select(args.dir)  # idempotent: validation numbers only
    lines = ["# V8 results (generated by scripts/summarize_v8.py)\n", "Rules: `PREREGISTRATION.md`. Win = `st_a_stable` beats every MPNN-family model (Holm p < 0.05, 10 paired seeds) on >= 1 selected dataset; GraphGPS reported, not required.\n",
             "## Stage A: pre-screen (validation only)\n", "| dataset | status | mean val local_gate | fixed_feature | fixed_er | gain | seeds better | qualifies |", "|---|---|---|---|---|---|---|---|"]
    for ds, t in sel["table"].items():
        if t["status"] != "ok":
            lines.append(f"| {ds} | {t['status']} | - | - | - | - | - | no |"); continue
        mv = t["mean_val"]
        lines.append(f"| {ds} | ok | {mv['local_gate']:.4f} | {mv['fixed_feature']:.4f} | {mv['fixed_er']:.4f} | {t['gain']:+.1%} | {t['seeds_beat']}/{t['n_seeds']} | {'**yes**' if t['qualifies'] else 'no'} |")
    lines.append(f"\nSelected for Stage B: **{sel['selected'] or 'none (no dataset showed a resistance signal)'}**")
    verdicts = [full_section(args.dir / f"full_{ds}.json", ds, lines) for ds in sel["selected"] if (args.dir / f"full_{ds}.json").exists()]
    lines.append("\n## Overall verdict\n")
    if not sel["selected"]:
        lines.append("**No real-data win: the pre-screen found no dataset where resistance information helps.** Reported as a negative result.")
    elif not verdicts:
        lines.append("Stage B has not produced results yet.")
    elif any(v["win"] for v in verdicts):
        lines.append(f"**WIN on: {[v['dataset'] for v in verdicts if v['win']]}** (beats the MPNN family with Holm p < 0.05).")
    elif all(v["decidable"] for v in verdicts):
        lines.append("**No win**: `st_a_stable` does not beat the full MPNN family on any selected dataset.")
    else:
        lines.append("Not yet decidable (fewer than 10 paired seeds on some dataset).")
    (args.dir / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8"); print("\n".join(lines))


if __name__ == "__main__":
    main()
