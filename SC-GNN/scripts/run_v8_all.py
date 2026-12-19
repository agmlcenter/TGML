"""Unattended V8 driver: preflight -> Stage A pre-screen -> rule-based selection -> Stage B -> summary.

    python scripts/run_v8_all.py
    python scripts/run_v8_all.py --preflight-only

Safe to interrupt and re-run: every runner resumes from its JSON in results_v8/.
Logs: results_v8/logs/.  Status: results_v8/driver_status.json.  Protocol: results_v8/PREREGISTRATION.md.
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
OUT = ROOT / "results_v8"
LOGS = OUT / "logs"
PY = sys.executable
DATASETS = ("zinc", "peptides_struct", "nci1")
FULL_MODELS = "gcn,gin,gat,local_gate,fixed_er,stopgrad,st_a_stable,gps"
PRESCREEN_MODELS = "local_gate,fixed_feature,fixed_er"


def env() -> dict[str, str]:
    e = dict(os.environ)
    e["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + e.get("PYTHONPATH", "")
    e.update(SCGNN_SAFE_INVERSE="1", PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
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
                if "warnings.warn" not in line:
                    print("  " + line.rstrip()[:240], flush=True)
                if timeout and time.time() - started > timeout:
                    proc.kill(); return 124, "".join(tail)
        finally:
            proc.wait()
    return proc.returncode, "".join(tail)


def write_json(path: Path, value) -> None:
    OUT.mkdir(parents=True, exist_ok=True); tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2), encoding="utf-8"); tmp.replace(path)


def preflight(allow_cpu: bool) -> list[str] | None:
    """Return the list of usable datasets, or None if the setup itself is broken."""
    print("=== PREFLIGHT ===", flush=True)
    try:
        import torch, scipy, torch_geometric, networkx  # noqa: F401,E401
    except Exception as error:  # noqa: BLE001
        print(f"PREFLIGHT FAIL: missing package ({error}). Run: pip install -r requirements.txt"); return None
    gpu = torch.cuda.is_available()
    info = {"time": time.ctime(), "python": sys.version.split()[0], "platform": platform.platform(), "torch": torch.__version__,
            "cuda_available": gpu, "gpu": torch.cuda.get_device_name(0) if gpu else None, "torch_geometric": torch_geometric.__version__}
    write_json(OUT / "environment.json", info); print(json.dumps(info, indent=2))
    if not gpu and not allow_cpu:
        print("PREFLIGHT FAIL: CUDA not available (use --allow-cpu only for testing)."); return None
    device = "cuda" if gpu else "cpu"
    pre = OUT / "preflight"; pre.mkdir(parents=True, exist_ok=True)
    for stale in pre.glob("*.json"): stale.unlink()
    usable, skipped = [], {}
    for ds in DATASETS:
        ok = True
        for mode, models, expected in (("prescreen", PRESCREEN_MODELS, 3), ("full", FULL_MODELS, 8)):
            out_file = pre / f"{mode}_{ds}.json"
            code, tail = run([PY, "scripts/run_real_v8.py", "--dataset", ds, "--mode", mode, "--models", models, "--seeds", "42",
                              "--max-train", "64", "--epochs", "1", "--output", str(out_file), "--device", device], "preflight.log", timeout=3600)
            if code != 0 or not out_file.exists():
                skipped[ds] = f"smoke {mode} exited {code} (dataset unavailable or loader error): {tail.strip().splitlines()[-1][:200] if tail.strip() else ''}"; ok = False; break
            payload = json.loads(out_file.read_text(encoding="utf-8"))
            if payload.get("failures") or len(payload["runs"]) != expected:
                print(f"PREFLIGHT FAIL: {ds}/{mode}: {len(payload['runs'])}/{expected} models, failures={payload.get('failures')}"); return None
        if ok:
            usable.append(ds); print(f"  {ds}: OK")
        else:
            print(f"  {ds}: SKIPPED -> {skipped[ds]}")
    write_json(OUT / "skipped.json", skipped)
    if not usable:
        print("PREFLIGHT FAIL: no dataset could be loaded (internet needed once for the downloads)."); return None
    print(f"=== PREFLIGHT OK: usable datasets {usable} ===", flush=True)
    return usable


FULL_TRAIN = {"zinc": 10000, "peptides_struct": 10873, "nci1": 3288}
STRUCTURE_COST = 3.4   # fixed_er + stopgrad + st_a_stable (fp64 ~1.4x) per-epoch cost, in units of one fixed_er epoch
EXPECTED_EPOCHS = 50   # typical early-stopped length


def forecast_stage_b_hours(ds: str, directory: Path) -> float | None:
    """Hours for 10 seeds of Stage B, extrapolated from the measured Stage A fixed_er epoch time."""
    path = directory / f"prescreen_{ds}.json"
    if not path.exists():
        return None
    runs = json.loads(path.read_text(encoding="utf-8"))["runs"]
    times = [r["seconds_per_epoch"] for k, r in runs.items() if k.startswith("fixed_er/") and not r.get("diverged")]
    if not times:
        return None
    n_prescreen = min(2000, FULL_TRAIN[ds])
    per_epoch = (sum(times) / len(times)) * FULL_TRAIN[ds] / n_prescreen * STRUCTURE_COST
    return per_epoch * EXPECTED_EPOCHS * 10 / 3600


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preflight-only", action="store_true"); ap.add_argument("--skip-preflight", action="store_true")
    ap.add_argument("--allow-cpu", action="store_true")
    ap.add_argument("--full-hours", type=float, default=48.0, help="per selected dataset; stops between seeds")
    ap.add_argument("--max-stage-b-hours", type=float, default=40.0, help="skip a selected dataset whose forecast Stage B cost exceeds this")
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument("--smoke", action="store_true", help="whole pipeline on tiny data in results_v8/smoke_run (integration check)")
    args = ap.parse_args()
    global OUT, LOGS
    if args.smoke:
        OUT = ROOT / "results_v8" / "smoke_run"; LOGS = OUT / "logs"
    OUT.mkdir(parents=True, exist_ok=True)
    try:
        import torch as _t
        dev = "cuda" if _t.cuda.is_available() else "cpu"
    except Exception:  # noqa: BLE001
        dev = "cuda"
    pre_extra = ["--max-train", "64", "--epochs", "1"] if args.smoke else []
    full_extra = pre_extra + (["--seeds", "42,43"] if args.smoke else [])
    if args.smoke:
        args.allow_cpu = True
    if args.skip_preflight:
        skipped = json.loads((OUT / "skipped.json").read_text()) if (OUT / "skipped.json").exists() else {}
        usable = [d for d in DATASETS if d not in skipped]
    else:
        usable = preflight(args.allow_cpu)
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

    for ds in usable:                                         # Stage A: validation only
        stage(f"prescreen_{ds}", [PY, "scripts/run_real_v8.py", "--dataset", ds, "--mode", "prescreen", "--output", str(OUT / f"prescreen_{ds}.json"), "--device", dev, *pre_extra])
    run([PY, "scripts/summarize_v8.py", "--select", "--dir", str(OUT)], "select.log")  # rule-based selection, writes selection.json
    selection = json.loads((OUT / "selection.json").read_text(encoding="utf-8"))
    print(f"\nSelected for Stage B: {selection['selected'] or 'none'}", flush=True)
    runnable, infeasible = [], {}
    for ds in selection["selected"]:                          # preregistered feasibility gate (cost only, never results)
        hours = forecast_stage_b_hours(ds, OUT)
        print(f"  forecast Stage B for {ds}: {hours if hours is None else round(hours, 1)} h for 10 seeds (cap {args.max_stage_b_hours} h)", flush=True)
        if hours is not None and hours > args.max_stage_b_hours:
            infeasible[ds] = round(hours, 1)
        else:
            runnable.append(ds)
    write_json(OUT / "infeasible.json", infeasible)
    for ds in runnable:                                       # Stage B
        stage(f"full_{ds}", [PY, "scripts/run_real_v8.py", "--dataset", ds, "--mode", "full", "--models", FULL_MODELS,
                             "--output", str(OUT / f"full_{ds}.json"), "--time-budget-hours", str(args.full_hours), "--device", dev, *full_extra])
    code, _ = run([PY, "scripts/summarize_v8.py", "--dir", str(OUT)], "summarize.log")
    print(f"\nFINISHED. Summary: {OUT / 'SUMMARY.md'} (summarizer exit {code})."); return 0


if __name__ == "__main__":
    sys.exit(main())
