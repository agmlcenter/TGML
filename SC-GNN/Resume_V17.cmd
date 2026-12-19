@echo off
cd /d "%~dp0"
powershell.exe -NoProfile -Command "$ErrorActionPreference='Stop'; $root=(Get-Location).Path; New-Item -ItemType Directory -Force results_v17 | Out-Null; if(Test-Path 'results_v17/PAUSE'){Remove-Item -LiteralPath 'results_v17/PAUSE'}; $log=Join-Path $root ('results_v17/launcher_'+(Get-Date -Format yyyyMMdd_HHmmssfff)); Start-Process -FilePath (Join-Path $root '.venv/Scripts/python.exe') -ArgumentList '-u scripts/queue_v17.py' -WindowStyle Hidden -WorkingDirectory $root -RedirectStandardOutput ($log+'.log') -RedirectStandardError ($log+'.err'); Write-Host 'Check results_v17/driver_status.json for the queue state.'"
if errorlevel 1 pause
