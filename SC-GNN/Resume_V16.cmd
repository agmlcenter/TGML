@echo off
cd /d "%~dp0"
powershell.exe -NoProfile -Command "$ErrorActionPreference='Stop'; $root=(Get-Location).Path; if(Test-Path 'results_v16/PAUSE'){Remove-Item -LiteralPath 'results_v16/PAUSE'}; if(Get-CimInstance Win32_Process -Filter 'Name=''python.exe''' | Where-Object { $_.CommandLine -match 'run_v16_all\.py' -and $_.CommandLine -notmatch '--smoke' }) {Write-Host 'V16 is already running.';exit}; $log=Join-Path $root ('results_v16/launcher_'+(Get-Date -Format yyyyMMdd_HHmmss)); Start-Process -FilePath (Join-Path $root '.venv/Scripts/python.exe') -ArgumentList '-u scripts/run_v16_all.py' -WindowStyle Hidden -WorkingDirectory $root -RedirectStandardOutput ($log+'.log') -RedirectStandardError ($log+'.err'); Write-Host 'V16 launched. Check results_v16/driver_status.json for progress.'"
if errorlevel 1 exit /b 1
call "%~dp0Resume_V17.cmd"

