param(
    [Parameter(Mandatory = $true)]
    [int]$RuntimeProcessId
)

$ErrorActionPreference = "Stop"
$Workspace = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $Workspace ".venv\Scripts\python.exe"
$Results = Join-Path $Workspace "results_v4"
$StatusLog = Join-Path $Results "pipeline_status.log"

function Write-Status([string]$Message) {
    $line = "{0} {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $Message
    Add-Content -LiteralPath $StatusLog -Value $line
}

function Invoke-LoggedPython {
    param(
        [string]$LogName,
        [string[]]$Arguments
    )
    $stdout = Join-Path $Results ("{0}.log" -f $LogName)
    $stderr = Join-Path $Results ("{0}.err" -f $LogName)
    Write-Status "START $LogName"
    & $Python @Arguments 1>> $stdout 2>> $stderr
    if ($LASTEXITCODE -ne 0) {
        Write-Status "FAILED $LogName exit=$LASTEXITCODE"
        throw "$LogName failed with exit code $LASTEXITCODE"
    }
    Write-Status "DONE $LogName"
}

Set-Location -LiteralPath $Workspace
Write-Status "Watcher started; waiting for clean runtime PID $RuntimeProcessId"
while (Get-Process -Id $RuntimeProcessId -ErrorAction SilentlyContinue) {
    Start-Sleep -Seconds 15
}

$runtimePath = Join-Path $Results "runtime_clean.json"
if (-not (Test-Path -LiteralPath $runtimePath)) {
    throw "Clean runtime output is missing"
}
$runtime = Get-Content -LiteralPath $runtimePath -Raw | ConvertFrom-Json
$expectedModels = @(
    "gcn", "gat", "deep_gat", "local_gate", "deep_local_gate", "fixed_er",
    "physical_er_gate", "physical_er_feature", "graphgps", "st_a", "st_d",
    "deep_st_d", "deep_st_a", "hybrid_learned_c", "deep_physical_er_feature"
)
foreach ($task in @("opfdata", "powergraph")) {
    foreach ($model in $expectedModels) {
        $records = $runtime.runs.$task.$model
        if ($null -eq $records -or @($records).Count -ne 2) {
            throw "Incomplete clean runtime: $task/$model has $(@($records).Count) seeds"
        }
    }
}
Write-Status "Clean runtime verified: 15 models x 2 seeds x 2 tasks"

Invoke-LoggedPython -LogName "tests_after_runtime" -Arguments @("scripts/run_correctness_tests.py")

Invoke-LoggedPython -LogName "oracle_sweep" -Arguments @(
    "scripts/run_same_color_oracle_sweep_v4.py",
    "--output", "results_v4/same_color_oracle_sweep.json",
    "--device", "cuda", "--resume"
)

$oracle = Get-Content -LiteralPath (Join-Path $Results "same_color_oracle_sweep.json") -Raw | ConvertFrom-Json
$sizes = @($oracle.oracle_sweep.PSObject.Properties.Name | ForEach-Object { [int]($_ -replace '^n', '') } | Sort-Object)
$sizeString = $sizes -join ','
$kString = ($sizes | ForEach-Object { [int]($_ / 2) }) -join ','
Invoke-LoggedPython -LogName "leakage_sweep" -Arguments @(
    "scripts/run_same_color_leakage_v3.py",
    "--output", "results_v4/same_color_leakage_sweep.json",
    "--data-root", "data/same_color_v4",
    "--sizes", $sizeString, "--k-values", $kString,
    "--graphs", "3000", "--seeds", "0,1,2,3,4",
    "--epochs", "50", "--patience", "10", "--hidden", "64", "--layers", "4",
    "--resume"
)

Invoke-LoggedPython -LogName "same_color_full" -Arguments @(
    "scripts/run_same_color_full_v4.py",
    "--oracle-sweep", "results_v4/same_color_oracle_sweep.json",
    "--output", "results_v4/same_color_full_v4.json",
    "--device", "cuda", "--resume"
)

Invoke-LoggedPython -LogName "real_v4_deep" -Arguments @(
    "scripts/run_real_v4.py", "--dataset", "both",
    "--models", "deep_st_d,deep_st_a",
    "--output", "results_v4/real_v4.json",
    "--runtime", "results_v4/runtime_clean.json",
    "--deviations", "results_v4/deviations.md",
    "--device", "cuda", "--resume"
)

Invoke-LoggedPython -LogName "real_v4_hybrid" -Arguments @(
    "scripts/run_real_v4.py", "--dataset", "both",
    "--models", "hybrid_learned_c,deep_physical_er_feature,physical_er_feature_clipped",
    "--output", "results_v4/real_v4.json",
    "--runtime", "results_v4/runtime_clean.json",
    "--deviations", "results_v4/deviations.md",
    "--device", "cuda", "--resume"
)

Write-Status "Core V4 experiment pipeline complete; statistics and report generation remain"
