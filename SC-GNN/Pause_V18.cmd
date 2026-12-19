@echo off
cd /d "%~dp0"
echo pause>results_v18\PAUSE
echo Pause requested. Wait for paused in results_v18\driver_status.json before shutdown.
pause

