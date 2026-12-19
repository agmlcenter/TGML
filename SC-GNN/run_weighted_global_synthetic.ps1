param(
    [string]$Seeds = "42,43,44",
    [int]$Epochs = 30
)

$ErrorActionPreference = "Stop"
$Python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
& $Python (Join-Path $PSScriptRoot "scripts\run_weighted_global_synthetic.py") `
    --output (Join-Path $PSScriptRoot "results_v2\weighted_global_synthetic\results.json") `
    --models gcn,gat,local_weight,fixed_spanning,learned_spanning --seeds $Seeds `
    --epochs $Epochs --patience 6 --train-graphs 1000 --val-graphs 250 --test-graphs 500 `
    --batch-size 128 --device cuda --resume
if ($LASTEXITCODE -ne 0) { throw "Weighted-global synthetic experiment failed." }
