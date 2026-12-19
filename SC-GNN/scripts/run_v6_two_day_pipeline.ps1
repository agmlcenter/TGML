$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
$python = Join-Path $repo ".venv\Scripts\python.exe"
$results = Join-Path $repo "results_v6"
$status = Join-Path $results "pipeline_status.log"
Set-Location -LiteralPath $repo

function Status([string]$message) { "$(Get-Date -Format o) $message" | Add-Content $status }
function Run-Python([string]$name, [string[]]$arguments) {
    Status "START $name"
    $savedPreference = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    & $python -u @arguments 1>> "$results/$name.log" 2>> "$results/$name.err"
    $exitCode = $LASTEXITCODE
    $ErrorActionPreference = $savedPreference
    if ($exitCode -ne 0) { Status "FAILED $name exit=$exitCode"; throw "$name failed" }
    Status "DONE $name"
}

Run-Python "tests" @("scripts/run_correctness_tests.py")
Run-Python "case118_nested_audit" @(
    "scripts/run_low_data_v6.py", "--dataset", "opf118",
    "--output", "results_v6/case118_nested.json", "--budgets", "epoch,step", "--resume"
)
Run-Python "cycle_diag_n40" @(
    "scripts/run_cycle_diagnostics_v6.py", "--n", "40",
    "--output", "results_v6/cycle_diag_n40.json", "--resume"
)
Run-Python "cycle_diag_n64" @(
    "scripts/run_cycle_diagnostics_v6.py", "--n", "64",
    "--output", "results_v6/cycle_diag_n64.json", "--resume"
)
Run-Python "powergraph24_nested" @(
    "scripts/run_low_data_v6.py", "--dataset", "powergraph24",
    "--output", "results_v6/powergraph24_nested.json", "--budgets", "epoch", "--resume"
)
Status "V6 two-day experiments complete; summary remains"
