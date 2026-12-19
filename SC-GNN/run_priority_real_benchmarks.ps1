param(
    [int]$AfterPid = 0,
    [string]$Seeds = "42,43,44",
    [int]$Epochs = 60
)

$ErrorActionPreference = "Stop"
$repo = $PSScriptRoot
$python = Join-Path $repo ".venv\Scripts\python.exe"
$resultDir = Join-Path $repo "results_v2\priority_real"
New-Item -ItemType Directory -Force -Path $resultDir | Out-Null
$env:PYTHONPATH = Join-Path $repo "src"

if ($AfterPid -gt 0 -and (Get-Process -Id $AfterPid -ErrorAction SilentlyContinue)) {
    Write-Host "Waiting for synthetic Step 1 process $AfterPid to release the GPU..."
    Wait-Process -Id $AfterPid
}

# This call validates/reuses the already completed full-data IEEE24 binary
# checkpoint. All requested model/seed combinations are skipped by --resume.
& $python (Join-Path $repo "scripts\run_powergraph.py") `
    --data-root (Join-Path $repo "data\PowerGraph\cascades") `
    --output (Join-Path $repo "results_v2\powergraph\powergraph.json") `
    --grids ieee24 --tasks binary `
    --models "gat,local_gate,fixed_er,st_a" --seeds $Seeds `
    --epochs $Epochs --batch-size 128 --max-samples 30000 --resume
if ($LASTEXITCODE -ne 0) { throw "Priority PowerGraph evaluation failed." }

# OPFData is the second real dataset. Case14 has 13,500/750/750 official
# topology-perturbed samples; batch 1024 keeps the number of Cholesky launches
# small without reducing the dataset or seed count.
& $python (Join-Path $repo "scripts\run_opfdata.py") `
    --data-root (Join-Path $repo "data\OPFData") `
    --output (Join-Path $repo "results_v2\opfdata\opfdata_priority.json") `
    --case pglib_opf_case14_ieee --num-groups 1 --topology `
    --models "gat,local_gate,fixed_er,st_a" --seeds $Seeds `
    --epochs $Epochs --patience 12 --batch-size 1024 --resume
if ($LASTEXITCODE -ne 0) { throw "Priority OPFData evaluation failed." }

Write-Host "Priority PowerGraph and OPFData evaluations completed."
