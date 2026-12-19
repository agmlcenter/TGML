"""Unattended V10 driver: preflight -> phase 1 (mpnn, spd, rd; all tasks) -> phase 2 (rd_learned) -> summary.

    python scripts/run_v10_all.py
    python scripts/run_v10_all.py --preflight-only
    python scripts/run_v10_all.py --smoke          # whole pipeline on tiny data (CPU ok, a few minutes)

Safe to interrupt and re-run: every task resumes from results_v10/<task>.json.
Protocol: results_v10/PREREGISTRATION.md.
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
OUT = ROOT / "results_v10"
LOGS = OUT / "logs"
PY = sys.executable
COUNT_TASKS = ("cycle4", "cycle5", "cycle6", "cycle3", "chordal_cycle", "tailed_triangle", "triangle_rectangle", "path4", "clique4")
TASKS = COUNT_TASKS[:4] + ("zinc",) + COUNT_TASKS[4:]       # execution order: cycles first, then ZINC, then graphlets
PRIMARY = "mpnn,spd,rd"
ALL_MODELS = "mpnn,spd,rd,rd_learned"


def env() -> dict[str, str]:
    e = dict(os.environ)
    e["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + e.get("PYTHONPATH", "")
    e.update(SCGNN_SAFE_INVERSE="1", PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", PYTHONWARNINGS="ignore")
    return e


def run(cmd: list[str], log_name: str, timeout: float | None = None) -> tuple[int, str]:
    LOGS.mkdir(parents=True, exist_ok=True); log_path = LOGS / log_name; tail: list[str] = []
    print(f"\n$ {' '.join(cmd)}\n  -> {log_path}", flush=True); started = time.time()
    with log_path.open("a", encoding="utf-8", errors="replace") as log:
        log.write(f"\n===== {time.ctime()} :: {' '.join(cmd)}\n")
        proc = subprocess.Popen(cmd, cwd=ROOT, env=env(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        try:
            for line in proc.stdout:
                log.write(line); log.flush(); tail = (tail + [line])[-15:]
                if "warn" not in line.lower():
                    print("  " + line.rstrip()[:240], flush=True)
                if timeout and time.time() - started > timeout:
                    proc.kill(); return 124, "".join(tail)
        finally:
            proc.wait()
    return proc.returncode, "".join(tail)


def write_json(path: Path, value) -> None:
    OUT.mkdir(parents=True, exist_ok=True); tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2), encoding="utf-8"); tmp.replace(path)


def preflight(allow_cpu: bool, device: str) -> list[str] | None:
    print("=== PREFLIGHT ===", flush=True)
    try:
        import torch, scipy, torch_geometric, networkx  # noqa: F401,E401
    except Exception as error:  # noqa: BLE001
        print(f"PREFLIGHT FAIL: missing package ({error}). Run: pip install -r requirements.txt"); return None
    gpu = torch.cuda.is_available()
    info = {"time": time.ctime(), "python": sys.version.split()[0], "platform": platform.platform(), "torch": torch.__version__,
            "scipy": scipy.__version__, "torch_geometric": torch_geometric.__version__, "cuda_available": gpu,
            "gpu": torch.cuda.get_device_name(0) if gpu else None}
    write_json(OUT / "environment.json", info); print(json.dumps(info, indent=2))
    if not gpu and not allow_cpu:
        print("PREFLIGHT FAIL: CUDA not available (use --allow-cpu only for testing)."); return None
    pre = OUT / "preflight"; pre.mkdir(parents=True, exist_ok=True)
    for stale in pre.glob("*.json"): stale.unlink()
    usable, skipped = [], {}
    for task in TASKS:
        out_file = pre / f"{task}.json"
        code, tail = run([PY, "scripts/run_v10.py", "--task", task, "--models", ALL_MODELS, "--seeds", "42", "--epochs", "1",
                          "--max-train", "64", "--output", str(out_file), "--device", device], "preflight.log", timeout=3600)
        if code != 0 or not out_file.exists():
            last = tail.strip().splitlines()[-1][:300] if tail.strip() else ""
            if task == "zinc":   # ZINC download can fail; counting tasks must work
                skipped[task] = f"smoke exited {code}: {last}"; print(f"  {task}: SKIPPED -> {skipped[task]}"); continue
            print(f"PREFLIGHT FAIL: {task}: exit {code}: {last}"); return None
        payload = json.loads(out_file.read_text(encoding="utf-8"))
        if payload.get("failures") or len(payload["runs"]) != 4:
            print(f"PREFLIGHT FAIL: {task}: {len(payload['runs'])}/4 models, failures={payload.get('failures')}"); return None
        usable.append(task); print(f"  {task}: OK", flush=True)
    write_json(OUT / "skipped.json", skipped)
    print(f"=== PREFLIGHT OK: tasks {usable} ===", flush=True)
    return usable


def main() -> int:
    global OUT, LOGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--preflight-only", action="store_true"); ap.add_argument("--skip-preflight", action="store_true")
    ap.add_argument("--allow-cpu", action="store_true"); ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--task-hours", type=float, default=6.0, help="phase-1 budget per task (stops between seeds)")
    ap.add_argument("--zinc-hours", type=float, default=12.0, help="phase-1 budget for zinc (larger graphs set)")
    ap.add_argument("--learned-hours", type=float, default=2.0, help="phase-2 budget per task (stops between seeds)")
    ap.add_argument("--skip-learned", action="store_true")
    ap.add_argument("--retries", type=int, default=2)
    args = ap.parse_args()
    if args.smoke:
        OUT = ROOT / "results_v10" / "smoke_run"; LOGS = OUT / "logs"; args.allow_cpu = True
    OUT.mkdir(parents=True, exist_ok=True)
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    extra = ["--epochs", "2", "--max-train", "64", "--seeds", "42,43"] if args.smoke else []
    if args.skip_preflight:
        skipped = json.loads((OUT / "skipped.json").read_text()) if (OUT / "skipped.json").exists() else {}
        usable = [t for t in TASKS if t not in skipped]
    else:
        usable = preflight(args.allow_cpu, dev)
        if usable is None: return 2
    if args.preflight_only: return 0
    status_path = OUT / "driver_status.json"
    status = json.loads(status_path.read_text()) if status_path.exists() else {}

    def stage(name: str, cmd: list[str]) -> None:
        for attempt in range(1, args.retries + 2):
            status[name] = {"state": "running", "attempt": attempt, "started": time.ctime()}; write_json(status_path, status)
            code, _ = run(cmd, f"{name}.log")
            if code == 0:
                status[name] = {"state": "done", "finished": time.ctime()}; write_json(status_path, status); return
            status[name] = {"state": f"crashed(exit {code}), attempt {attempt}", "at": time.ctime()}; write_json(status_path, status)
            print(f"[{name}] exit {code}; {'retrying (resumes)' if attempt <= args.retries else 'giving up on this stage'}", flush=True)

    for task in usable:                                            # phase 1: primary models
        stage(f"primary_{task}", [PY, "scripts/run_v10.py", "--task", task, "--models", PRIMARY, "--output", str(OUT / f"{task}.json"),
                                  "--time-budget-hours", str(args.zinc_hours if task == "zinc" else args.task_hours), "--device", dev, *extra])
        run([PY, "scripts/summarize_v10.py", "--dir", str(OUT)], "summarize.log")   # partial summary after every task
    if not args.skip_learned:
        for task in usable:                                        # phase 2: secondary model
            stage(f"learned_{task}", [PY, "scripts/run_v10.py", "--task", task, "--models", "rd_learned", "--output", str(OUT / f"{task}.json"),
                                      "--time-budget-hours", str(args.learned_hours), "--device", dev, *extra])
    code, _ = run([PY, "scripts/summarize_v10.py", "--dir", str(OUT)], "summarize.log")
    print(f"\nFINISHED. Summary: {OUT / 'SUMMARY.md'} (summarizer exit {code})."); return 0


if __name__ == "__main__":
    sys.exit(main())
