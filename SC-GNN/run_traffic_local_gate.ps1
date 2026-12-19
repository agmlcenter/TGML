param(
    [string]$MetrSeeds = "42,43,44,45,46",
    [string]$PemsSeeds = "42,43,44",
    [int]$Epochs = 50,
    [int]$BatchSize = 64
)

$ErrorActionPreference = "Stop"
$Python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $Python)) { throw "Run .\setup.ps1 first." }

& $Python (Join-Path $PSScriptRoot "scripts\run_metr_la.py") --dataset METR-LA --data-root (Join-Path $PSScriptRoot "data\METR-LA") --output-root (Join-Path $PSScriptRoot "results_v2\metr_la") --models local_gate --seeds $MetrSeeds --epochs $Epochs --batch-size $BatchSize --resume
if ($LASTEXITCODE -ne 0) { throw "METR-LA local-gate evaluation failed." }

& $Python (Join-Path $PSScriptRoot "scripts\run_metr_la.py") --dataset PEMS-BAY --data-root (Join-Path $PSScriptRoot "data\PEMS-BAY") --output-root (Join-Path $PSScriptRoot "results_v2\pems_bay") --models local_gate --seeds $PemsSeeds --epochs $Epochs --batch-size $BatchSize --resume
if ($LASTEXITCODE -ne 0) { throw "PEMS-BAY local-gate evaluation failed." }

& $Python (Join-Path $PSScriptRoot "scripts\summarize_traffic.py") (Join-Path $PSScriptRoot "results_v2\metr_la\metr_la_forecasting.json") (Join-Path $PSScriptRoot "results_v2\pems_bay\pems_bay_forecasting.json") --output-root (Join-Path $PSScriptRoot "results_v2\traffic_full")
if ($LASTEXITCODE -ne 0) { throw "Traffic result aggregation failed." }
Write-Host "Local-gate traffic experiments completed and summaries were refreshed."
