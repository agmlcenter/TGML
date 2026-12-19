param(
    [int]$Epochs = 2
)

$ErrorActionPreference = "Stop"
$Python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $Python)) { throw "Run .\setup.ps1 first." }
$DataRoot = Join-Path $PSScriptRoot "data"
$OutputRoot = Join-Path $PSScriptRoot "results_v2\smoke"
$NewModels = "diffwire,fosr,sdrf,st_c,st_d"

& (Join-Path $PSScriptRoot "run_tests.ps1")
if ($LASTEXITCODE -ne 0) { throw "Correctness tests failed." }

& $Python (Join-Path $PSScriptRoot "scripts\run_c3_expressivity.py") `
    --models "gcn,gat,fixed_er,st_a,st_c,st_d" --runs 1 --epochs 40 `
    --graphs 100 --device cuda --output-root (Join-Path $OutputRoot "c3")
if ($LASTEXITCODE -ne 0) { throw "C3 smoke test failed." }

& $Python (Join-Path $PSScriptRoot "scripts\run_synthetic.py") `
    --models $NewModels --runs 1 --epochs $Epochs --graphs 60 --cross-edges 1 `
    --community-size 12 --signal-nodes 3 --layers 3 --rewire-iterations 2 `
    --device cuda --data-root $DataRoot --output-root (Join-Path $OutputRoot "synthetic")
if ($LASTEXITCODE -ne 0) { throw "Synthetic smoke test failed." }

$TuningRoot = Join-Path $OutputRoot "tuning"
& $Python (Join-Path $PSScriptRoot "scripts\tune_hyperparameters.py") `
    --dataset MUTAG --models $NewModels --trials 1 --tuning-runs 1 `
    --epochs $Epochs --rewire-iterations 2 --device cuda --data-root $DataRoot `
    --output-root $TuningRoot
if ($LASTEXITCODE -ne 0) { throw "Tuning smoke test failed." }

& $Python (Join-Path $PSScriptRoot "scripts\run_graph_classification.py") `
    --dataset MUTAG --models $NewModels --runs 1 --epochs $Epochs `
    --rewire-iterations 2 --device cuda --data-root $DataRoot `
    --output-root (Join-Path $OutputRoot "real") `
    --tuning-file (Join-Path $TuningRoot "mutag_tuning.json")
if ($LASTEXITCODE -ne 0) { throw "Real-dataset smoke test failed." }

Write-Host "Phase-2 smoke suite completed. Results: $OutputRoot"
