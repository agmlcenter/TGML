$ErrorActionPreference = "Stop"
$Python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $Python)) { throw "Run .\setup.ps1 first." }
& $Python (Join-Path $PSScriptRoot "scripts\run_pascal_voc_sp.py") `
    --data-root (Join-Path $PSScriptRoot "data\LRGB") `
    --output-root (Join-Path $PSScriptRoot "results_v2\pascal_voc_sp_smoke") `
    --models "gcn,gat,gine,local_gate,fixed_er,st_a,st_d,st_c" `
    --seeds "42" --epochs 2 --patience 2 --batch-size 2 `
    --hidden 32 --layers 2 --heads 2 --projections 8 --cg-iterations 16 `
    --max-train-graphs 32 --max-eval-graphs 16
if ($LASTEXITCODE -ne 0) { throw "PascalVOC-SP smoke test failed." }
