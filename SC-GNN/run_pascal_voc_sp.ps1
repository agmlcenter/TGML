param(
    [string]$Seeds = "42,43,44",
    [int]$Epochs = 100,
    [int]$BatchSize = 8,
    [string]$Models = "gcn,gat,gine,local_gate,fixed_er,st_d",
    [switch]$Resume
)

$ErrorActionPreference = "Stop"
$Python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $Python)) { throw "Run .\setup.ps1 first." }
& $Python (Join-Path $PSScriptRoot "scripts\download_pascal_voc_sp.py")
if ($LASTEXITCODE -ne 0) { throw "PascalVOC-SP download failed." }
$Arguments = @((Join-Path $PSScriptRoot "scripts\run_pascal_voc_sp.py"), "--data-root", (Join-Path $PSScriptRoot "data\LRGB"), "--output-root", (Join-Path $PSScriptRoot "results_v2\pascal_voc_sp"), "--models", $Models, "--seeds", $Seeds, "--epochs", $Epochs, "--batch-size", $BatchSize)
if ($Resume) { $Arguments += "--resume" }
& $Python @Arguments
if ($LASTEXITCODE -ne 0) { throw "PascalVOC-SP experiment failed." }
& $Python (Join-Path $PSScriptRoot "scripts\summarize_graph_benchmarks.py") (Join-Path $PSScriptRoot "results_v2\pascal_voc_sp\pascal_voc_sp.json")
if ($LASTEXITCODE -ne 0) { throw "PascalVOC-SP result aggregation failed." }
