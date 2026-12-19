param(
    [int]$RealProcessId = 14072,
    [string]$Python = ".venv\Scripts\python.exe"
)
$ErrorActionPreference = "Stop"
$repo = $PSScriptRoot
$log = Join-Path $repo "results_v3\after_real_status.log"

"$(Get-Date -Format o) waiting for real-data process $RealProcessId" | Out-File -LiteralPath $log -Append
while (Get-Process -Id $RealProcessId -ErrorAction SilentlyContinue) {
    Start-Sleep -Seconds 30
}
"$(Get-Date -Format o) real-data process exited; starting synthetic protocol" | Out-File -LiteralPath $log -Append

$expectedModels = @(
    "gcn", "gat", "deep_gat", "local_gate", "deep_local_gate", "fixed_er",
    "physical_er_gate", "physical_er_feature", "graphgps", "st_d", "st_a"
)
foreach ($resultName in @("opfdata_case14.json", "powergraph_ieee24.json")) {
    $resultPath = Join-Path $repo "results_v3\$resultName"
    if (-not (Test-Path -LiteralPath $resultPath)) {
        throw "Real-data wrapper exited without $resultName; refusing to start synthetic work."
    }
    $payload = Get-Content -LiteralPath $resultPath -Raw | ConvertFrom-Json
    foreach ($model in $expectedModels) {
        $count = @($payload.runs.$model).Count
        if ($count -ne 10) {
            throw "$resultName has $count/10 completed seeds for $model; refusing to start synthetic work."
        }
    }
}
"$(Get-Date -Format o) verified 10 seeds for all real-data models" | Out-File -LiteralPath $log -Append

& (Join-Path $repo "run_v3_synthetic.ps1") -Python $Python *>> $log
if ($LASTEXITCODE -ne 0) { throw "Queued v3 synthetic protocol failed; inspect $log" }
"$(Get-Date -Format o) all queued v3 work completed" | Out-File -LiteralPath $log -Append
