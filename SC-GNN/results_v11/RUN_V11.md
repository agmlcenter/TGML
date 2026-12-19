# Running V11

Start or resume from the repository root:

```powershell
python scripts/run_v11_all.py
```

The driver automatically selects `.venv`. Its original 23-hour deadline is
preserved on resume. Completed seeds are skipped; interrupted fits resume
from atomic checkpoints (every ten epochs). Earlier versions are read-only.

Progress: `driver_status.json`, `launcher.log`, and `logs/<task>.log`.
Per-seed results: `<task>.json`. Checkpoints: `checkpoints/<task>/`.
Summary refreshes after each task, or manually with:

```powershell
.venv\Scripts\python.exe scripts/summarize_v11.py
```

The report lists every missing run in `missing.json`. `finished_incomplete`
means the deadline or a failure prevented all 240 fits; it is not success.
Smoke results under `smoke/` are excluded from the full experiment.

Validation before launch: full suite 83 passed, then updated V11 tests
10 passed after adding a shared-initialization test; six CUDA smoke fits
completed. pytest was installed into the existing environment for validation.
No training dependency or PyTorch version was replaced.
