@echo off
title Sports AI - download data
cd /d "%~dp0"
echo Downloading the latest free sports data. Files from the last six hours are skipped...
echo.
".venv\Scripts\python.exe" -W ignore -m sports_ai download
if errorlevel 1 (
    echo.
    echo The download did not finish. The reason is shown above.
) else (
    echo.
    echo Finished. The data is saved in data\raw
)
echo.
pause
