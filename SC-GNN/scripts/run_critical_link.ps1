param([string]$Python = ".venv\Scripts\python.exe", [string]$Device = "cuda")
$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
$resultDir = Join-Path $repo "results_v2\critical_link"
New-Item -ItemType Directory -Force -Path $resultDir | Out-Null
$env:PYTHONPATH = Join-Path $repo "src"
& (Join-Path $repo $Python) (Join-Path $repo "scripts\run_critical_link.py") `
    --output (Join-Path $resultDir "results.json") --device $Device --resume
