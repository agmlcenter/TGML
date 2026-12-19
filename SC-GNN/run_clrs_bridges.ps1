param([switch]$Resume)
$ErrorActionPreference="Stop"
$Python=Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if(-not(Test-Path (Join-Path $PSScriptRoot "data\CLRS-Bridges\train.npz"))){throw "Run scripts/export_clrs_bridges.py with .clrs_venv first."}
$Arguments=@((Join-Path $PSScriptRoot "scripts\run_clrs_bridges.py"),"--data-root",(Join-Path $PSScriptRoot "data\CLRS-Bridges"),"--output-root",(Join-Path $PSScriptRoot "results_v2\clrs_bridges"))
if($Resume){$Arguments+="--resume"}
& $Python @Arguments
if($LASTEXITCODE -ne 0){throw "CLRS bridges experiment failed."}
& $Python (Join-Path $PSScriptRoot "scripts\summarize_graph_benchmarks.py") (Join-Path $PSScriptRoot "results_v2\clrs_bridges\clrs_bridges.json")
if($LASTEXITCODE -ne 0){throw "CLRS bridges result aggregation failed."}
