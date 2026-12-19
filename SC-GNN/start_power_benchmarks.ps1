param(
    [int]$Epochs = 60,
    [int]$PowerGraphBatchSize = 128,
    [int]$OPFBatchSize = 1024
)

$ErrorActionPreference = "Stop"
$Results = Join-Path $PSScriptRoot "results_v2\power_benchmarks"
New-Item -ItemType Directory -Force -Path $Results | Out-Null
$OutLog = Join-Path $Results "run.log"
$ErrorLog = Join-Path $Results "error.log"
$Launcher = Join-Path $PSScriptRoot "run_power_benchmarks.ps1"
$arguments = @(
    "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $Launcher,
    "-Epochs", $Epochs, "-BatchSize", $PowerGraphBatchSize, "-OPFBatchSize", $OPFBatchSize
)
$process = Start-Process -FilePath "powershell.exe" -ArgumentList $arguments `
    -WorkingDirectory $PSScriptRoot -RedirectStandardOutput $OutLog `
    -RedirectStandardError $ErrorLog -WindowStyle Hidden -PassThru
Set-Content -LiteralPath (Join-Path $Results "pid.txt") -Value $process.Id
Write-Host "Started power benchmarks as PID $($process.Id)"
Write-Host "Log: $OutLog"
Write-Host "Errors: $ErrorLog"
