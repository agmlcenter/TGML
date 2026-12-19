param([int]$Epochs = 2)

$ErrorActionPreference = "Stop"
$Python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $Python)) { throw "Run .\setup.ps1 first." }

& $Python (Join-Path $PSScriptRoot "scripts\run_powergraph.py") `
    --data-root (Join-Path $PSScriptRoot "data\PowerGraph\cascades") `
    --output (Join-Path $PSScriptRoot "results_v2\power_smoke\powergraph.json") `
    --grids ieee24 --tasks binary,regression --models gcn,local_gate,st_c `
    --seeds 42 --epochs $Epochs --patience 2 --batch-size 64 --max-samples 512
if ($LASTEXITCODE -ne 0) { throw "PowerGraph smoke test failed." }

& $Python (Join-Path $PSScriptRoot "scripts\run_opfdata.py") `
    --data-root (Join-Path $PSScriptRoot "data\OPFData") `
    --output (Join-Path $PSScriptRoot "results_v2\power_smoke\opfdata.json") `
    --case pglib_opf_case14_ieee --num-groups 1 --topology --models gcn,local_gate,st_c `
    --seeds 42 --epochs $Epochs --patience 2 --batch-size 256 --max-train-samples 512 --max-eval-samples 128
if ($LASTEXITCODE -ne 0) { throw "OPFData smoke test failed." }

Write-Host "Power benchmark smoke tests passed."
