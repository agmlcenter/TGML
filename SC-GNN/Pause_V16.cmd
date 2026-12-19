@echo off
cd /d "%~dp0"
if not exist results_v17 mkdir results_v17
echo pause>results_v17\PAUSE
echo pause>results_v16\PAUSE
echo Pause requested. Wait for both driver_status.json files to show paused or finished before shutdown.
pause

