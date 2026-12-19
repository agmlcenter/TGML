$ErrorActionPreference = "Stop"
$Python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $Python)) { throw "Run .\setup.ps1 first." }

& (Join-Path $PSScriptRoot "run_tests.ps1")
& $Python (Join-Path $PSScriptRoot "scripts\run_synthetic.py") `
    --models "gcn,fixed_er,st_a,st_b" --runs 1 --epochs 3 --graphs 80 `
    --cross-edges 2 --device cuda --data-root (Join-Path $PSScriptRoot "data") `
    --output-root (Join-Path $PSScriptRoot "results\smoke")
if ($LASTEXITCODE -ne 0) { throw "Synthetic smoke run failed." }

& $Python (Join-Path $PSScriptRoot "scripts\run_graph_classification.py") `
    --dataset PROTEINS --models "gcn,st_a,st_b" --runs 1 --epochs 2 `
    --batch-size 32 --hidden 32 --layers 2 --device cuda `
    --data-root (Join-Path $PSScriptRoot "data") `
    --output-root (Join-Path $PSScriptRoot "results\smoke")
if ($LASTEXITCODE -ne 0) { throw "Real-data smoke run failed." }

Write-Host "All smoke checks passed."

