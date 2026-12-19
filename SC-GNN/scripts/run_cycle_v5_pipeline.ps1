param([string]$MainProcessIdList)
$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
$python = Join-Path $repo ".venv\Scripts\python.exe"
$status = Join-Path $repo "results_v5/cycle_pipeline.log"
Set-Location -LiteralPath $repo

$MainProcessIds = @($MainProcessIdList.Split(',') | ForEach-Object { [int]$_ })
"$(Get-Date -Format o) waiting for cycle main PIDs $($MainProcessIds -join ',')" | Add-Content $status
foreach ($processId in $MainProcessIds) {
    while (Get-Process -Id $processId -ErrorAction SilentlyContinue) { Start-Sleep -Seconds 20 }
}
foreach ($n in @(24, 40, 64)) {
    $result = Get-Content -LiteralPath "results_v5/cycle_n$n.json" -Raw | ConvertFrom-Json
    foreach ($model in @("gcn", "gat", "local_gate", "degree_gate", "fixed_er", "stopgrad", "st_a", "st_d", "oracle_local", "oracle_st")) {
        if (@($result.runs.$model).Count -ne 10) { throw "Incomplete cycle n=$n model=$model" }
    }
}
"$(Get-Date -Format o) full cycle runs complete; starting colour-blind audits" | Add-Content $status
$audits = @()
foreach ($n in @(24, 40, 64)) {
    $audits += Start-Process -FilePath $python -ArgumentList @(
        "scripts/run_cycle_v5.py", "--n", "$n", "--output", "results_v5/cycle_audit_n$n.json",
        "--models", "gin_blind,fixed_er_blind", "--device", "cuda", "--resume"
    ) -WorkingDirectory $repo -RedirectStandardOutput "results_v5/cycle_audit_n$n.log" `
      -RedirectStandardError "results_v5/cycle_audit_n$n.err" -WindowStyle Hidden -PassThru
}
foreach ($process in $audits) { $process.WaitForExit(); if ($process.ExitCode -ne 0) { throw "Audit PID $($process.Id) failed" } }
"$(Get-Date -Format o) cycle task and audits complete" | Add-Content $status
