$ErrorActionPreference = "Stop"
$Python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $Python)) { throw "Run .\setup.ps1 first." }
& $Python (Join-Path $PSScriptRoot "scripts\run_correctness_tests.py")
if ($LASTEXITCODE -ne 0) { throw "Correctness tests failed." }

