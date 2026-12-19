param(
    [string]$MetrSeeds = "42,43,44,45,46",
    [string]$PemsSeeds = "42,43,44",
    [int]$Epochs = 50,
    [int]$BatchSize = 64,
    [string]$Models = "gru,gcn,gat,local_gate,fixed_er,st_a,st_d,st_c"
)

$ErrorActionPreference = "Stop"
$Python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $Python)) { throw "Run .\setup.ps1 first." }

& (Join-Path $PSScriptRoot "run_tests.ps1")
if ($LASTEXITCODE -ne 0) { throw "Correctness tests failed." }

foreach ($Dataset in @("METR-LA", "PEMS-BAY")) {
    & $Python (Join-Path $PSScriptRoot "scripts\download_traffic_data.py") --dataset $Dataset --data-root (Join-Path $PSScriptRoot "data")
    if ($LASTEXITCODE -ne 0) { throw "Dataset preparation failed for $Dataset." }
}

$MetrOutput = Join-Path $PSScriptRoot "results_v2\metr_la"
& $Python (Join-Path $PSScriptRoot "scripts\run_metr_la.py") --dataset METR-LA --data-root (Join-Path $PSScriptRoot "data\METR-LA") --output-root $MetrOutput --models $Models --seeds $MetrSeeds --epochs $Epochs --batch-size $BatchSize --resume
if ($LASTEXITCODE -ne 0) { throw "METR-LA full evaluation failed." }

$PemsOutput = Join-Path $PSScriptRoot "results_v2\pems_bay"
& $Python (Join-Path $PSScriptRoot "scripts\run_metr_la.py") --dataset PEMS-BAY --data-root (Join-Path $PSScriptRoot "data\PEMS-BAY") --output-root $PemsOutput --models $Models --seeds $PemsSeeds --epochs $Epochs --batch-size $BatchSize --resume
if ($LASTEXITCODE -ne 0) { throw "PEMS-BAY full evaluation failed." }

& $Python (Join-Path $PSScriptRoot "scripts\summarize_traffic.py") (Join-Path $MetrOutput "metr_la_forecasting.json") (Join-Path $PemsOutput "pems_bay_forecasting.json") --output-root (Join-Path $PSScriptRoot "results_v2\traffic_full")
if ($LASTEXITCODE -ne 0) { throw "Traffic result aggregation failed." }
Write-Host "Full traffic study completed. Results are under .\results_v2\traffic_full."
