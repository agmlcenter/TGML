"""Unattended V7 driver: preflight, then Gate-1 (cycle task) and the ECHO-Synth pilot.

    python scripts/run_v7_all.py                 # preflight + everything
    python scripts/run_v7_all.py --preflight-only
    python scripts/run_v7_all.py --stages gate64,echo

Safe to interrupt and re-run: every runner resumes from its JSON in results_v7/ (finished
seeds are never recomputed).  Logs: results_v7/logs/.  Status: results_v7/driver_status.json.
Pure Python on purpose (no PowerShell stderr quirks).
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
# Prefer the project's tested CUDA environment even when invoked with the
# system Python (which need not have torch installed).
PROJECT_PYTHON = ROOT / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
if PROJECT_PYTHON.exists() and Path(sys.prefix).resolve() != PROJECT_PYTHON.parent.parent.resolve():
    print(f"Using project environment: {PROJECT_PYTHON}", flush=True)
    sys.exit(subprocess.call([str(PROJECT_PYTHON), str(Path(__file__).resolve()), *sys.argv[1:]], cwd=ROOT))
OUT = ROOT / "results_v7"
LOGS = OUT / "logs"
PY = sys.executable

CYCLE_MODELS = "st_d,st_d_stable,st_a_stable,st_r_stable,local_gate,fixed_er,stopgrad"
ECHO_MODELS = "gcn,local_gate,fixed_er,stopgrad,st_d,st_a,st_d_stable,st_a_stable,gps"
ALL_STAGES = ("gate64", "echo", "gate96", "gate128")


def env() -> dict[str, str]:
    e = dict(os.environ)
    e["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + e.get("PYTHONPATH", "")
    e["SCGNN_SAFE_INVERSE"] = "1"      # triangular-solve inverse: no batched-MAGMA potrs
    e["PYTHONUNBUFFERED"] = "1"
    e["PYTHONIOENCODING"] = "utf-8"
    return e


def run(cmd: list[str], log_name: str, timeout: float | None = None) -> int:
    """Run a command, mirror its output to console and to a log file; return the exit code."""
    LOGS.mkdir(parents=True, exist_ok=True)
    log_path = LOGS / log_name
    print(f"\n$ {' '.join(cmd)}\n  -> {log_path}", flush=True)
    started = time.time()
    with log_path.open("a", encoding="utf-8", errors="replace") as log:
        log.write(f"\n===== {time.ctime()} :: {' '.join(cmd)}\n")
        proc = subprocess.Popen(cmd, cwd=ROOT, env=env(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding="utf-8", errors="replace")
        try:
            for line in proc.stdout:
                log.write(line); log.flush()
                if not line.lstrip().startswith(("warnings.warn", "  warnings.warn")):
                    print("  " + line.rstrip()[:240], flush=True)
                if timeout and time.time() - started > timeout:
                    proc.kill(); log.write("TIMEOUT\n"); return 124
        finally:
            proc.wait()
    return proc.returncode


def write_status(status: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = OUT / "driver_status.json.tmp"
    tmp.write_text(json.dumps(status, indent=2), encoding="utf-8"); tmp.replace(OUT / "driver_status.json")


def record_environment() -> dict:
    import torch
    info = {"time": time.ctime(), "python": sys.version.split()[0], "platform": platform.platform(),
            "torch": torch.__version__, "cuda_available": torch.cuda.is_available(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "capability": list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else None}
    try:
        import torch_geometric
        info["torch_geometric"] = torch_geometric.__version__
    except Exception as error:  # noqa: BLE001
        info["torch_geometric"] = f"IMPORT FAILED: {error}"
    (OUT).mkdir(parents=True, exist_ok=True)
    (OUT / "environment.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


def preflight(allow_cpu: bool) -> bool:
    """Fail now, with a clear message, instead of hours into an unattended run."""
    print("=== PREFLIGHT ===", flush=True)
    try:
        import torch
        import scipy  # noqa: F401
        import torch_geometric  # noqa: F401
        import networkx  # noqa: F401
    except Exception as error:  # noqa: BLE001
        print(f"PREFLIGHT FAIL: missing package ({error}). Run: pip install -r requirements.txt"); return False
    info = record_environment(); print(json.dumps(info, indent=2))
    device = "cuda" if info["cuda_available"] else "cpu"
    if device == "cpu" and not allow_cpu:
        print("PREFLIGHT FAIL: CUDA not available (use --allow-cpu only for testing)."); return False

    # 1. numerics on the actual device: the safe inverse must match torch.linalg.inv in fp32 and fp64
    os.environ["SCGNN_SAFE_INVERSE"] = "1"
    sys.path.insert(0, str(ROOT / "src"))
    import torch
    from scgnn.centrality import _spd_inverse_from_cholesky
    for dtype in (torch.float32, torch.float64):
        a = torch.randn(7, 9, 9, dtype=dtype, device=device); spd = a @ a.transpose(-1, -2) + 9 * torch.eye(9, dtype=dtype, device=device)
        got = _spd_inverse_from_cholesky(torch.linalg.cholesky(spd)); ref = torch.linalg.inv(spd)
        err = float((got - ref).abs().max())
        print(f"  safe inverse {dtype}: max abs err {err:.2e}")
        if err > (1e-3 if dtype == torch.float32 else 1e-9):
            print("PREFLIGHT FAIL: safe inverse disagrees with torch.linalg.inv"); return False

    # 2. real end-to-end smoke of both pipelines with EVERY model, 1 epoch each, tiny data
    pre = OUT / "preflight"; pre.mkdir(parents=True, exist_ok=True)
    for stale in pre.rglob("*.json"): stale.unlink()
    steps = [
        ("echo smoke", [PY, "scripts/run_echo_synth_v7.py", "--task", "diam", "--root", "data/echo_synth",
                        "--output", str(pre / "echo.json"), "--models", ECHO_MODELS, "--seeds", "42",
                        "--max-train", "64", "--epochs", "1", "--device", device], pre / "echo.json", 9),
        ("cycle smoke", [PY, "scripts/run_cycle_v7.py", "--n", "64", "--graphs", "120", "--data-root", "data/cycle_v7",
                         "--output", str(pre / "cycle.json"), "--models", CYCLE_MODELS, "--seeds", "0", "--restarts", "1",
                         "--epochs", "1", "--device", device], pre / "cycle.json", 7),
    ]
    for name, cmd, out_file, expected in steps:
        code = run(cmd, "preflight.log", timeout=1800)
        if code != 0 or not out_file.exists():
            print(f"PREFLIGHT FAIL: {name} exited {code}. See {LOGS / 'preflight.log'}"); return False
        payload = json.loads(out_file.read_text(encoding="utf-8"))
        runs = payload["runs"]; done = len(runs) if "echo" in name else sum(len(v) for v in runs.values())
        if payload.get("failures") or done != expected:
            print(f"PREFLIGHT FAIL: {name}: {done}/{expected} models finished; failures={payload.get('failures')}"); return False
        print(f"  {name}: OK ({done}/{expected} models)")
    print("=== PREFLIGHT OK ===", flush=True)
    return True


def stage_cmd(stage: str, args) -> tuple[list[str], Path]:
    if stage == "echo":
        out = OUT / "echo_synth_diam.json"
        return [PY, "scripts/run_echo_synth_v7.py", "--task", "diam", "--root", "data/echo_synth", "--output", str(out),
                "--models", ECHO_MODELS, "--seeds", ",".join(str(s) for s in range(42, 47)),
                "--time-budget-hours", str(args.echo_hours), "--device", "cuda"], out
    n = int(stage.removeprefix("gate"))
    out = OUT / f"cycle_n{n}.json"
    return [PY, "scripts/run_cycle_v7.py", "--n", str(n), "--data-root", "data/cycle_v7", "--output", str(out),
            "--models", CYCLE_MODELS, "--seeds", "0,1,2,3,4,5,6,7,8,9",
            "--time-budget-hours", str(args.gate_hours), "--device", "cuda"], out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", default=",".join(ALL_STAGES))
    ap.add_argument("--preflight-only", action="store_true"); ap.add_argument("--skip-preflight", action="store_true")
    ap.add_argument("--allow-cpu", action="store_true")
    ap.add_argument("--gate-hours", type=float, default=8.0, help="per-n time budget; stops between seeds")
    ap.add_argument("--echo-hours", type=float, default=10.0)
    ap.add_argument("--retries", type=int, default=2, help="re-launches of a stage after a crash (resumes)")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if not args.skip_preflight and not preflight(args.allow_cpu):
        return 2
    if args.preflight_only:
        return 0
    status = json.loads((OUT / "driver_status.json").read_text()) if (OUT / "driver_status.json").exists() else {}
    for stage in args.stages.split(","):
        cmd, out = stage_cmd(stage, args)
        for attempt in range(1, args.retries + 2):
            status[stage] = {"state": "running", "attempt": attempt, "started": time.ctime()}; write_status(status)
            code = run(cmd, f"{stage}.log")
            if code == 0:
                status[stage] = {"state": "done", "finished": time.ctime()}; write_status(status); break
            status[stage] = {"state": f"crashed(exit {code}), attempt {attempt}", "at": time.ctime()}; write_status(status)
            print(f"[{stage}] exit {code}; {'retrying (resumes from saved JSON)' if attempt <= args.retries else 'giving up on this stage'}", flush=True)
    summary = run([PY, "scripts/summarize_v7.py", "--dir", str(OUT)], "summarize.log")
    print(f"\nFINISHED. Summary: {OUT / 'SUMMARY.md'} (summarizer exit {summary}). Status: {OUT / 'driver_status.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
