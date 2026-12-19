"""Unattended V13 driver: preflight + timing -> paired GRIT runs (2 in parallel) -> kill gate -> summary.

    python scripts/run_v13_all.py                 # default budget 144 h
    python scripts/run_v13_all.py --hours 120
    python scripts/run_v13_all.py --smoke         # whole pipeline on tiny data (CPU ok, a few minutes)

Interrupt-safe: rerun the same command; finished runs are skipped and unfinished ones resume from their
per-epoch checkpoint. Protocol: results_v13/PREREGISTRATION.md.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJECT_PYTHON = ROOT / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
if PROJECT_PYTHON.exists() and Path(sys.prefix).resolve() != PROJECT_PYTHON.parent.parent.resolve():
    sys.exit(subprocess.call([str(PROJECT_PYTHON), str(Path(__file__).resolve()), *sys.argv[1:]], cwd=ROOT))
for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8", errors="replace")
PY = sys.executable
OUT = ROOT / "results_v13"
KILL_GATE = 0.067          # our GRIT reproduction must reach this test MAE on seed 0 (published 0.059 +- 0.002)
# Block order guarantees >= 4 seeds of every model before seeds 4-5 are added.
BLOCKS = [("primary", (0, 1, 2, 3)), ("learned", (0, 1, 2, 3)), ("primary", (4, 5)), ("learned", (4, 5))]
JOBS = {"primary": ("grit", "grit_rd"), "learned": ("grit_rdl",)}


def env() -> dict[str, str]:
    e = dict(os.environ)
    e["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + e.get("PYTHONPATH", "")
    e.update(PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", PYTHONWARNINGS="ignore")
    return e


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True); tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2), encoding="utf-8"); tmp.replace(path)


def launch(cmd: list[str], log: Path) -> subprocess.Popen:
    log.parent.mkdir(parents=True, exist_ok=True)
    handle = log.open("a", encoding="utf-8", errors="replace")
    handle.write(f"\n===== {time.ctime()} :: {' '.join(cmd)}\n"); handle.flush()
    print(f"$ {' '.join(cmd[1:])}  -> {log.name}", flush=True)
    return subprocess.Popen(cmd, cwd=ROOT, env=env(), stdout=handle, stderr=subprocess.STDOUT)


def run_parallel(jobs: list[tuple[str, int]], args, out: Path, deadline: float, extra: list[str]) -> dict[str, int]:
    """Run (model, seed) jobs, at most args.parallel at a time, retrying crashes (they resume). Returns exit codes."""
    codes: dict[str, int] = {}
    pending = [(m, s, 0) for m, s in jobs if not (out / "runs" / f"{m}_seed{s}.json").exists()]
    running: list[tuple[str, int, int, subprocess.Popen]] = []
    while pending or running:
        while pending and len(running) < args.parallel and time.time() < deadline:
            m, s, attempt = pending.pop(0)
            cmd = [PY, "scripts/run_v13.py", "--model", m, "--seed", str(s), "--out", str(out / "runs"),
                   "--deadline", str(deadline), "--device", args.device, *extra]
            running.append((m, s, attempt, launch(cmd, out / "logs" / f"{m}_seed{s}.log")))
        if not running:
            break
        time.sleep(10)
        for item in list(running):
            m, s, attempt, proc = item
            if proc.poll() is None:
                continue
            running.remove(item); key = f"{m}_seed{s}"; codes[key] = proc.returncode
            if proc.returncode == 0:
                print(f"[{time.ctime()}] {key}: finished", flush=True)
            elif proc.returncode == 3:
                print(f"[{time.ctime()}] {key}: stopped at the deadline (checkpoint kept)", flush=True)
            elif attempt < args.retries and time.time() < deadline:
                print(f"[{time.ctime()}] {key}: exit {proc.returncode}; retrying (resumes from checkpoint)", flush=True)
                pending.insert(0, (m, s, attempt + 1))
            else:
                print(f"[{time.ctime()}] {key}: exit {proc.returncode}; giving up (see logs/{key}.log)", flush=True)
    return codes


def preflight(args, out: Path) -> dict | None:
    print("=== PREFLIGHT ===", flush=True)
    import torch, torch_geometric  # noqa: E401
    gpu = torch.cuda.is_available()
    info = {"time": time.ctime(), "python": sys.version.split()[0], "platform": platform.platform(), "torch": torch.__version__,
            "torch_geometric": torch_geometric.__version__, "cuda_available": gpu, "gpu": torch.cuda.get_device_name(0) if gpu else None}
    write_json(out / "environment.json", info); print(json.dumps(info, indent=2), flush=True)
    if not gpu and not args.allow_cpu:
        print("PREFLIGHT FAIL: CUDA not available."); return None
    pre = out / "preflight"
    timing = {}
    for m in ("grit", "grit_rd", "grit_rdl"):
        for f in (pre / "runs" / f"{m}_seed99.json", pre / "checkpoints" / f"{m}_seed99.pt"):
            f.unlink(missing_ok=True)
        cmd = [PY, "scripts/run_v13.py", "--model", m, "--seed", "99", "--out", str(pre / "runs"), "--epochs", "3",
               "--device", args.device] + (["--limit", "256"] if args.smoke else [])
        proc = launch(cmd, pre / "preflight.log"); code = proc.wait()
        res = pre / "runs" / f"{m}_seed99.json"
        if code != 0 or not res.exists():
            print(f"PREFLIGHT FAIL: {m} exited {code}; see {pre / 'preflight.log'}"); return None
        r = json.loads(res.read_text(encoding="utf-8"))
        timing[m] = r["seconds_per_epoch"]
        print(f"  {m}: OK  {r['parameters']} params, {r['seconds_per_epoch']:.1f} s/train-epoch on full data, test MAE after 3 epochs {r['test_mae']:.3f}", flush=True)
    hours = {m: t * 1.25 * 2000 / 3600 for m, t in timing.items()}     # +25% for evaluation and checkpoints
    plan = {"seconds_per_epoch": timing, "forecast_hours_per_run_sequential": hours,
            "note": "two runs share the GPU in parallel, so wall-clock per run is higher but throughput is too"}
    write_json(out / "forecast.json", plan)
    total = sum(hours[m] * 6 for m in hours) / max(1, args.parallel)
    print(f"=== PREFLIGHT OK. Forecast per run ~{', '.join(f'{m} {h:.1f} h' for m, h in hours.items())}; "
          f"all 18 runs ~{total:.0f} h with {args.parallel} in parallel (if the GPU scales). Budget {args.hours} h. ===", flush=True)
    return plan


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=144.0, help="total wall-clock budget from first launch (persisted)")
    ap.add_argument("--parallel", type=int, default=2); ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--allow-cpu", action="store_true"); ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--skip-preflight", action="store_true"); ap.add_argument("--no-kill-gate", action="store_true")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    out = OUT / "smoke_run" if args.smoke else OUT
    if args.smoke: args.allow_cpu = True
    out.mkdir(parents=True, exist_ok=True)
    extra = ["--epochs", "3", "--limit", "128"] if args.smoke else []
    status_path = out / "driver_status.json"
    status = json.loads(status_path.read_text(encoding="utf-8")) if status_path.exists() else {}
    if not args.skip_preflight and not status.get("preflight_ok"):
        if preflight(args, out) is None: return 2
        status["preflight_ok"] = time.ctime()
    status.setdefault("started", time.time())
    status["budget_hours"] = args.hours
    deadline = status["started"] + args.hours * 3600
    status["deadline"] = time.ctime(deadline); write_json(status_path, status)
    print(f"Deadline: {time.ctime(deadline)}", flush=True)

    for block, seeds in BLOCKS:
        if time.time() >= deadline:
            print("Deadline reached; no new runs.", flush=True); break
        if status.get("kill_gate") == "failed" and not args.no_kill_gate:
            print("Kill gate failed earlier: GRIT reproduction not good enough; no further runs.", flush=True); break
        jobs = [(m, s) for s in seeds for m in JOBS[block]]
        print(f"\n=== {block} block, seeds {seeds} ===", flush=True)
        if block == "primary" and 0 in seeds and not args.smoke and not args.no_kill_gate:
            run_parallel([(m, 0) for m in JOBS["primary"]], args, out, deadline, extra)   # seed 0 first: kill gate
            res = out / "runs" / "grit_seed0.json"
            if res.exists():
                mae = json.loads(res.read_text(encoding="utf-8"))["test_mae"]
                status["kill_gate"] = "passed" if mae <= KILL_GATE else "failed"
                status["kill_gate_detail"] = f"grit seed0 test MAE {mae:.4f} vs gate {KILL_GATE}"
                write_json(status_path, status); print(f"KILL GATE: {status['kill_gate_detail']} -> {status['kill_gate']}", flush=True)
                if status["kill_gate"] == "failed":
                    break
            jobs = [j for j in jobs if j[1] != 0]
        run_parallel(jobs, args, out, deadline, extra)
        subprocess.call([PY, "scripts/summarize_v13.py", "--dir", str(out)], cwd=ROOT, env=env())
    code = subprocess.call([PY, "scripts/summarize_v13.py", "--dir", str(out)], cwd=ROOT, env=env())
    status["finished"] = time.ctime(); write_json(status_path, status)
    print(f"\nFINISHED. Summary: {out / 'SUMMARY.md'} (summarizer exit {code}).", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
