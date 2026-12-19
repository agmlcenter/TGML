param(
    [int]$Epochs = 50,
    [int]$BatchSize = 64,
    [string]$Models = "gru,gcn,gat,fixed_er,st_a,st_c,st_d",
    [switch]$Resume
)

$ErrorActionPreference = "Stop"
$Python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $Python)) { throw "Run .\setup.ps1 first." }
$Arguments = @(
    (Join-Path $PSScriptRoot "scripts\run_metr_la.py"),
    "--data-root", (Join-Path $PSScriptRoot "data\METR-LA"),
    "--output-root", (Join-Path $PSScriptRoot "results_v2\metr_la"),
    "--models", $Models, "--epochs", $Epochs, "--batch-size", $BatchSize
)
if ($Resume) { $Arguments += "--resume" }
& $Python @Arguments
if ($LASTEXITCODE -ne 0) { throw "METR-LA experiment failed." }
