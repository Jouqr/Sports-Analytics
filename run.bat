@echo off
title Sports AI - paper engine (no real bets)
cd /d "%~dp0"
echo Updating data, settling finished picks and checking for new ones...
echo.
".venv\Scripts\python.exe" -W ignore -m sports_ai run
if errorlevel 1 (
    echo.
    echo The run did not finish. The reason is shown above.
) else (
    echo Finished. This report is saved in state\report.txt
)
echo.
pause
