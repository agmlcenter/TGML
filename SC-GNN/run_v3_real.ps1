param([string]$Python = ".venv\Scripts\python.exe")
$ErrorActionPreference = "Stop"
$repo = $PSScriptRoot
$pythonPath = Join-Path $repo $Python
$env:PYTHONPATH = Join-Path $repo "src"
$models = "gcn,gat,deep_gat,local_gate,deep_local_gate,fixed_er,physical_er_gate,physical_er_feature,graphgps,st_d,st_a"
$seeds = "42,43,44,45,46,47,48,49,50,51"
New-Item -ItemType Directory -Force -Path (Join-Path $repo "results_v3") | Out-Null

# Run the smaller Case14 task first so a complete real-data table becomes
# available while the substantially slower IEEE24 learned-ST runs continue.
& $pythonPath (Join-Path $repo "scripts\run_real_v3.py") `
    --dataset opfdata --data-root (Join-Path $repo "data") `
    --output (Join-Path $repo "results_v3\opfdata_case14.json") `
    --models $models --seeds $seeds --epochs 60 --patience 12 `
    --batch-size 1024 --hidden 64 --layers 3 --deep-layers 6 `
    --learning-rate 0.001 --dropout 0.1 --weight-decay 0.0001 --device cuda --resume
if ($LASTEXITCODE -ne 0) { throw "OPFData v3 failed." }

& $pythonPath (Join-Path $repo "scripts\run_real_v3.py") `
    --dataset powergraph --data-root (Join-Path $repo "data") `
    --output (Join-Path $repo "results_v3\powergraph_ieee24.json") `
    --models $models --seeds $seeds --epochs 60 --patience 12 `
    --batch-size 128 --hidden 64 --layers 3 --deep-layers 7 `
    --learning-rate 0.001 --dropout 0.1 --weight-decay 0.0001 --device cuda --resume
if ($LASTEXITCODE -ne 0) { throw "PowerGraph v3 failed." }

Write-Host "All mandatory real-data v3 runs completed."
