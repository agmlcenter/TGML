param(
    [string]$PowerGraphSeeds = "42,43,44",
    [string]$OPFSeeds = "42,43,44",
    [int]$Epochs = 60,
    [int]$BatchSize = 128,
    [int]$MaxPowerGraphSamples = 30000,
    [int]$OPFBatchSize = 1024,
    [string]$Models = "gcn,gat,local_gate,fixed_er,st_a,st_d,st_c"
)

$ErrorActionPreference = "Stop"
$Python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $Python)) { throw "Run .\setup.ps1 first." }

& $Python (Join-Path $PSScriptRoot "scripts\download_power_data.py") --data-root (Join-Path $PSScriptRoot "data") --case pglib_opf_case14_ieee --num-groups 1 --include-powergraph-node
if ($LASTEXITCODE -ne 0) { throw "Power dataset preparation failed." }

& $Python (Join-Path $PSScriptRoot "scripts\run_powergraph.py") `
    --data-root (Join-Path $PSScriptRoot "data\PowerGraph\cascades") `
    --output (Join-Path $PSScriptRoot "results_v2\powergraph\powergraph.json") `
    --grids ieee24,ieee39,ieee118,uk --tasks binary,regression --models $Models `
    --seeds $PowerGraphSeeds --epochs $Epochs --batch-size $BatchSize `
    --max-samples $MaxPowerGraphSamples --resume
if ($LASTEXITCODE -ne 0) { throw "PowerGraph evaluation failed." }

& $Python (Join-Path $PSScriptRoot "scripts\run_powergraph_node.py") `
    --data-root (Join-Path $PSScriptRoot "data\PowerGraph\pf_opf") `
    --output (Join-Path $PSScriptRoot "results_v2\powergraph_node\powergraph_node.json") `
    --grids ieee24,ieee39,ieee118,uk --tasks pf,opf --models $Models `
    --seeds $PowerGraphSeeds --epochs $Epochs --batch-size 256 --resume
if ($LASTEXITCODE -ne 0) { throw "PowerGraph PF/OPF evaluation failed." }

& $Python (Join-Path $PSScriptRoot "scripts\run_opfdata.py") `
    --data-root (Join-Path $PSScriptRoot "data\OPFData") `
    --output (Join-Path $PSScriptRoot "results_v2\opfdata\opfdata.json") `
    --case pglib_opf_case14_ieee --num-groups 1 --topology --models $Models `
    --seeds $OPFSeeds --epochs $Epochs --batch-size $OPFBatchSize --resume
if ($LASTEXITCODE -ne 0) { throw "OPFData evaluation failed." }

Write-Host "PowerGraph and OPFData evaluations completed."
