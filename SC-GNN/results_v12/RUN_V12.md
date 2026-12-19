# V12 run and recovery

Start/resume from the repository root:

```powershell
python scripts/run_v12_all.py
```

The driver selects the existing CUDA environment automatically. It preserves
the original 23-hour deadline on restart. Do not launch a second worker while
one is already running. Logs: training.log and launcher.err. Live epoch status:
progress.json. Completion and deadline: driver_status.json.

The summary updates after each completed fit. Refresh it manually with:

```powershell
.venv\Scripts\python.exe scripts/summarize_v12.py
```

Checkpoints retain full training/RNG state; completed fits are skipped.
missing.json enumerates missing seeds, including deadline-limited work.
finished_incomplete is not a successful 50-fit completion.

Validation before full launch: 97 tests passed; all five CUDA smoke fits
finished with finite results. Smoke data/results are excluded from the main
experiment. Model budgets: hybrid 493403; SPD hybrid 493403; fixed RD 481573;
GINE+RWSE 479601; GPS+RWSE 495053 parameters.
