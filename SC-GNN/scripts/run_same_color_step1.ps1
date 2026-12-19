param(
    [string]$Python = ".venv\Scripts\python.exe",
    [string]$Device = "cuda"
)

$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
$resultDir = Join-Path $repo "results_v2\same_color"
New-Item -ItemType Directory -Force -Path $resultDir | Out-Null
$env:PYTHONPATH = Join-Path $repo "src"
& (Join-Path $repo $Python) (Join-Path $repo "scripts\run_same_color.py") `
    --output (Join-Path $resultDir "step1_v2.json") `
    --models "oracle_local,oracle_st,st_a,st_d" `
    --seeds "0,1,2,3,4,5" `
    --device $Device --resume
