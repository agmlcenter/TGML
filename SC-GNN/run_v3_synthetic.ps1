param([string]$Python = ".venv\Scripts\python.exe")
$ErrorActionPreference = "Stop"
$repo = $PSScriptRoot
$pythonPath = Join-Path $repo $Python
$env:PYTHONPATH = Join-Path $repo "src"
$results = Join-Path $repo "results_v3"
$leakage = Join-Path $results "same_color_leakage.json"

if (-not (Test-Path $leakage)) { throw "G1 leakage result is absent; refusing to start Part 3b." }
$audit = Get-Content -LiteralPath $leakage -Raw | ConvertFrom-Json
if ($audit.pass -ne $true) { throw "G1 leakage threshold failed; refusing to start Part 3b. See same_color_leakage.json." }

& $pythonPath (Join-Path $repo "scripts\run_same_color_v3.py") `
    --phase select --output (Join-Path $results "same_color_selection.json") `
    --data-root (Join-Path $repo "data\same_color_v3_exact") `
    --epochs 120 --patience 20 --restarts 3 --device cuda --resume
if ($LASTEXITCODE -ne 0) { throw "Synthetic validation-only recipe selection failed." }

& $pythonPath (Join-Path $repo "scripts\run_same_color_v3.py") `
    --phase full --output (Join-Path $results "same_color_full.json") `
    --selection (Join-Path $results "same_color_selection.json") `
    --data-root (Join-Path $repo "data\same_color_v3_exact") `
    --epochs 120 --patience 20 --restarts 3 --device cuda --resume
if ($LASTEXITCODE -ne 0) { throw "Synthetic full controls failed." }

& $pythonPath (Join-Path $repo "scripts\summarize_v3.py")
if ($LASTEXITCODE -ne 0) { throw "V3 statistical summary failed." }
