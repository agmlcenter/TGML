param(
    [string[]]$Datasets = @("PROTEINS", "ENZYMES", "IMDB-BINARY", "MUTAG")
)

$ErrorActionPreference = "Stop"
$Python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $Python)) { throw "Run .\setup.ps1 first." }
& $Python (Join-Path $PSScriptRoot "scripts\download_data.py") --root (Join-Path $PSScriptRoot "data") --datasets $Datasets

