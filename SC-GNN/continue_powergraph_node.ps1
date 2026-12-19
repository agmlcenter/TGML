param(
    [int]$AfterPid,
    [int]$DownloadPid,
    [int]$Epochs = 60
)

$ErrorActionPreference = "Stop"
foreach ($ProcessId in @($AfterPid, $DownloadPid)) {
    if ($ProcessId -gt 0 -and (Get-Process -Id $ProcessId -ErrorAction SilentlyContinue)) {
        Wait-Process -Id $ProcessId
    }
}
$Python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
& $Python (Join-Path $PSScriptRoot "scripts\run_powergraph_node.py") `
    --data-root (Join-Path $PSScriptRoot "data\PowerGraph\pf_opf") `
    --output (Join-Path $PSScriptRoot "results_v2\power_smoke\powergraph_node.json") `
    --grids ieee24 --tasks pf,opf --models gcn,local_gate,st_c `
    --seeds 42 --epochs 1 --patience 1 --batch-size 128 --max-samples 512
if ($LASTEXITCODE -ne 0) { throw "PowerGraph PF/OPF smoke evaluation failed." }

& $Python (Join-Path $PSScriptRoot "scripts\run_powergraph_node.py") `
    --data-root (Join-Path $PSScriptRoot "data\PowerGraph\pf_opf") `
    --output (Join-Path $PSScriptRoot "results_v2\powergraph_node\powergraph_node.json") `
    --grids ieee24,ieee39,ieee118,uk --tasks pf,opf `
    --models gcn,gat,local_gate,fixed_er,st_a,st_d,st_c `
    --seeds 42,43,44 --epochs $Epochs --batch-size 256 --resume
if ($LASTEXITCODE -ne 0) { throw "PowerGraph PF/OPF evaluation failed." }
