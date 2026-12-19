"""Apply the V7 preregistered decision rules (results_v7/PREREGISTRATION.md) to the result JSONs.

Writes SUMMARY.md.  Exact paired two-sided Wilcoxon, Holm correction, t-based 95% CIs.
A criterion that needs 10 (or 5) seeds is reported INCOMPLETE, not passed or failed, if fewer ran.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

CYCLE_REF = ("st_d", "st_d_stable", "st_a_stable", "st_r_stable", "local_gate", "fixed_er", "stopgrad")
ECHO_ORDER = ("gcn", "local_gate", "fixed_er", "stopgrad", "st_d", "st_a", "st_d_stable", "st_a_stable", "gps")
SPANNING = ("st_d", "st_a", "st_d_stable", "st_a_stable")


def ci95(values) -> float:
    arr = np.asarray(values, dtype=float)
    return float(stats.t.ppf(0.975, len(arr) - 1) * arr.std(ddof=1) / math.sqrt(len(arr))) if len(arr) > 1 else float("nan")


def exact_wilcoxon(a, b) -> float:
    d = np.asarray(a, float) - np.asarray(b, float)
    if len(d) < 2 or np.allclose(d, 0):
        return 1.0 if len(d) else float("nan")
    try:
        return float(stats.wilcoxon(a, b, method="exact", alternative="two-sided").pvalue)
    except Exception:  # noqa: BLE001
        return float("nan")


def holm(pvalues: list[float]) -> list[float]:
    order = np.argsort([1.0 if math.isnan(p) else p for p in pvalues]); adjusted = [float("nan")] * len(pvalues); running = 0.0
    for rank, idx in enumerate(order):
        p = pvalues[idx]
        if math.isnan(p):
            continue
        running = max(running, min(1.0, (len(pvalues) - rank) * p)); adjusted[idx] = running
    return adjusted


def fmt(x, nd=4):
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def cycle_section(path: Path, lines: list[str]) -> dict | None:
    if not path.exists():
        return None
    n = int(path.stem.split("_n")[1]); payload = json.loads(path.read_text(encoding="utf-8"))
    runs = {m: {int(r["seed"]): r for r in recs} for m, recs in payload["runs"].items()}
    lines += [f"\n## Gate 1: cycle task n = {n}\n", "| model | seeds | success (>95%) | mean acc | 95% CI | mean decoy/real conductance |", "|---|---|---|---|---|---|"]
    for m in CYCLE_REF:
        if m not in runs:
            lines.append(f"| {m} | 0 | - | - | - | - |"); continue
        acc = [r["test_accuracy"] for r in runs[m].values()]; rho = [r["rho"] for r in runs[m].values() if r.get("rho") is not None]
        lines.append(f"| {m} | {len(acc)} | {sum(r['success'] for r in runs[m].values())}/{len(acc)} | {np.mean(acc):.4f} | {fmt(ci95(acc))} | {fmt(float(np.mean(rho)) if rho else None, 5)} |")
    if payload.get("failures"):
        lines.append(f"\nFAILED runs (not analysed): {payload['failures']}")
    verdict = {"n": n, "incomplete": True}
    if "st_d_stable" not in runs:
        return verdict
    stable = runs["st_d_stable"]; n_seeds = len(stable); successes = sum(r["success"] for r in stable.values())
    comps, ps = [], []
    for ref in ("st_d", "fixed_er", "stopgrad", "local_gate"):
        if ref not in runs:
            continue
        seeds = sorted(set(stable) & set(runs[ref])); a = [stable[s]["test_accuracy"] for s in seeds]; b = [runs[ref][s]["test_accuracy"] for s in seeds]
        comps.append((ref, len(seeds), float(np.mean(a) - np.mean(b)))); ps.append(exact_wilcoxon(a, b))
    adj = holm(ps)
    lines += ["\n`st_d_stable` vs reference (paired by seed, exact Wilcoxon, Holm over the comparisons at this n):\n", "| reference | paired seeds | mean acc diff | p | Holm p |", "|---|---|---|---|---|"]
    for (ref, k, diff), p, q in zip(comps, ps, adj):
        lines.append(f"| {ref} | {k} | {diff:+.4f} | {fmt(p)} | {fmt(q)} |")
    complete = n_seeds >= 10
    beats = {ref: (diff > 0 and q < 0.05) for (ref, _, diff), q in zip(comps, adj) if not math.isnan(q)}
    verdict.update({"incomplete": not complete, "successes": successes, "seeds": n_seeds, "beats": beats,
                    "success_ok": successes >= 8, "vs_std": beats.get("st_d", False),
                    "specific": all(beats.get(r, False) for r in ("fixed_er", "stopgrad", "local_gate"))})
    lines.append(f"\nSuccess seeds for `st_d_stable`: **{successes}/{n_seeds}**" + ("" if complete else "  (INCOMPLETE: fewer than 10 seeds)"))
    return verdict


def echo_section(path: Path, lines: list[str]) -> None:
    if not path.exists():
        return
    payload = json.loads(path.read_text(encoding="utf-8")); runs = payload["runs"]
    by: dict[str, dict[int, dict]] = {}
    for key, rec in runs.items():
        model, seed = key.split("/seed"); by.setdefault(model, {})[int(seed)] = rec
    lines += ["\n## ECHO-Synth `diam` pilot (test MAE in hops, lower is better)\n", "| model | seeds | mean test MAE | 95% CI | mean val log10-MSE | diverged |", "|---|---|---|---|---|---|"]
    for m in ECHO_ORDER:
        recs = [r for r in by.get(m, {}).values() if not r.get("diverged")]
        if not recs:
            lines.append(f"| {m} | 0 | - | - | - | {len(by.get(m, {}))} |"); continue
        mae = [r["test_mae"] for r in recs]
        lines.append(f"| {m} | {len(recs)} | {np.mean(mae):.4f} | {fmt(ci95(mae))} | {np.mean([r['val_loss'] for r in recs]):.4f} | {len(by[m]) - len(recs)} |")
    if payload.get("failures"):
        lines.append(f"\nFAILED runs (not analysed): {payload['failures']}")

    def maes(m, seeds=None):
        return {s: r["test_mae"] for s, r in by.get(m, {}).items() if not r.get("diverged")}
    def paired(a, b):
        sa, sb = maes(a), maes(b); seeds = sorted(set(sa) & set(sb))
        return seeds, [sa[s] for s in seeds], [sb[s] for s in seeds]
    lines.append("\n### Preregistered hypotheses (pilot: descriptive; 5 seeds cannot reach p < 0.05, smallest exact p is 0.0625)\n")
    seeds, x, y = paired("st_d_stable", "st_d")
    h1 = len(seeds) > 0 and np.mean(x) < np.mean(y) and sum(a < b for a, b in zip(x, y)) >= 4
    lines.append(f"- **H1** (`st_d_stable` < `st_d`, mean and >= 4/5 seeds): {'INCOMPLETE' if len(seeds) < 5 else ('SUPPORTED' if h1 else 'NOT SUPPORTED')} "
                 f"(mean {np.mean(x):.4f} vs {np.mean(y):.4f}, {sum(a < b for a, b in zip(x, y))}/{len(seeds)} seeds, p={fmt(exact_wilcoxon(x, y))})" if seeds else "- **H1**: no paired data")
    sg = maes("stopgrad"); best_a = min((np.mean(list(maes(m).values())) for m in ("st_a", "st_a_stable") if maes(m)), default=None)
    if best_a is not None and sg:
        lines.append(f"- **H2** (A-ST variant mean MAE < stopgrad): {'SUPPORTED' if best_a < np.mean(list(sg.values())) else 'NOT SUPPORTED'} ({best_a:.4f} vs {np.mean(list(sg.values())):.4f})")
    cand = {m: np.mean([r["val_loss"] for r in by[m].values() if not r.get("diverged")]) for m in SPANNING if any(not r.get("diverged") for r in by.get(m, {}).values())}
    if cand:
        best = min(cand, key=cand.get); ok = []
        for ref in ("local_gate", "gps"):
            seeds, x, y = paired(best, ref)
            win = len(seeds) >= 5 and np.mean(x) <= 0.97 * np.mean(y) and sum(a < b for a, b in zip(x, y)) >= 4
            ok.append(win); lines.append(f"  - best spanning variant by validation loss: `{best}` vs `{ref}`: mean {np.mean(x):.4f} vs {np.mean(y):.4f} "
                                         f"({(1 - np.mean(x) / np.mean(y)) * 100:+.1f}% better), lower in {sum(a < b for a, b in zip(x, y))}/{len(seeds)} seeds -> {'meets' if win else 'does not meet'} the 3% / 4-of-5 rule")
        lines.append(f"- **H3** (win over both local gate and GraphGPS): **{'SUPPORTED' if all(ok) else 'NOT SUPPORTED'}**; seeds 47-51 are run only if SUPPORTED")


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", type=Path, default=Path("results_v7")); args = ap.parse_args()
    lines = ["# V7 results (generated by scripts/summarize_v7.py)\n", "Decision rules: `PREREGISTRATION.md` (incl. Addenda A, B). Nothing here is tuned after seeing test numbers."]
    env = args.dir / "environment.json"
    if env.exists():
        e = json.loads(env.read_text(encoding="utf-8")); lines.append(f"\nHardware: {e.get('gpu')} (torch {e.get('torch')}, PyG {e.get('torch_geometric')}); float32 Cholesky for reference models, float64 for `*_stable`; `SCGNN_SAFE_INVERSE=1`.")
    verdicts = [v for v in (cycle_section(args.dir / f"cycle_n{n}.json", lines) for n in (64, 96, 128)) if v]
    echo_section(args.dir / "echo_synth_diam.json", lines)
    if verdicts:
        lines.append("\n## Gate 1 verdict\n")
        for v in verdicts:
            if "success_ok" not in v:
                lines.append(f"- n = {v['n']}: no `st_d_stable` results"); continue
            lines.append(f"- n = {v['n']}: success >= 8/10: {'n/a (incomplete)' if v['incomplete'] else v['success_ok']} ({v['successes']}/{v['seeds']}); beats `st_d` (Holm p < 0.05): {v['vs_std']}; "
                         f"beats fixed_er / stopgrad / local_gate: {v['beats']}" + ("  **[INCOMPLETE: < 10 seeds]**" if v["incomplete"] else ""))
        wanted = {64, 96, 128}; have = {v["n"] for v in verdicts if "success_ok" in v}
        if wanted <= have and all(not v["incomplete"] for v in verdicts):
            gate = all(v["success_ok"] and v["specific"] for v in verdicts) and next(v for v in verdicts if v["n"] == 64)["vs_std"]
            lines.append(f"\n**Gate 1: {'PASSED' if gate else 'FAILED'}** (G1 at n=64, G2 at n=96/128, G3 at all n).")
        else:
            lines.append("\n**Gate 1: NOT YET DECIDABLE** (missing n or fewer than 10 seeds).")
    (args.dir / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8"); print("\n".join(lines))


if __name__ == "__main__":
    main()
