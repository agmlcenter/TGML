@echo off
cd /d "%~dp0"
echo pause>results_v15\PAUSE
echo Pause requested. Wait for paused in results_v15\driver_status.json before shutdown.
pause
