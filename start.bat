@echo off
rem Windows launcher. Double-click for the menu, or type: start.bat run  (or download, trial, rescore, test)
setlocal
title Sports AI (paper only, no real bets)
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
set "ACTION=%~1"
set "SAVED="
set "MENU="
if defined ACTION goto check
set "MENU=1"
echo Sports AI (paper only, no real bets)
echo.
echo   1  Run the paper engine: update data, settle picks, learn, look for new picks
echo   2  Download all the free data
echo   3  Re-run the full trial from scratch (slow, replaces results\EXP-004)
echo   4  Re-score the last full trial without retraining
echo   5  Run the tests
echo.
set /p "ACTION=Type a number and press Enter: "
echo.
if "%ACTION%"=="1" set "ACTION=run"
if "%ACTION%"=="2" set "ACTION=download"
if "%ACTION%"=="3" set "ACTION=trial"
if "%ACTION%"=="4" set "ACTION=rescore"
if "%ACTION%"=="5" set "ACTION=test"

:check
for %%A in (run download trial rescore test) do if "%ACTION%"=="%%A" goto setup
echo Unknown choice. Use run, download, trial, rescore or test.
set "CODE=1"
goto end

:setup
"%PY%" -c "import numpy, pandas, sklearn, pyarrow, requests, openpyxl, xlrd, pytest" >nul 2>nul
if not errorlevel 1 goto %ACTION%
echo First run on this computer: installing the free Python packages...
set "BASE="
for %%P in ("py -3" "python") do if not defined BASE %%~P -c "import sys; sys.exit(sys.version_info < (3, 11))" >nul 2>nul && set "BASE=%%~P"
if not defined BASE (
    echo Python 3.11 or newer is needed. Install it free from https://www.python.org/downloads/ and try again.
    set "CODE=1"
    goto end
)
%BASE% -m venv .venv && "%PY%" -m pip install -r requirements.txt
if errorlevel 1 goto failed
goto %ACTION%

:run
set "SAVED=state\report.txt"
"%PY%" -c "from sports_ai import download; download.soccer()" && "%PY%" -W ignore -m sports_ai run
goto result

:download
set "SAVED=data\raw"
"%PY%" -W ignore -m sports_ai download
goto result

:trial
set "SAVED=results\EXP-004\REPORT.md"
echo Training football, tennis and NFL in turn. This took about 40 minutes on the PC it was built on.
"%PY%" -c "from sports_ai import download as d; d.soccer(); d.tennis(); d.nfl()" && "%PY%" -W ignore -m sports_ai trial
goto result

:rescore
set "SAVED=results\EXP-004\REPORT.md"
if not exist results\EXP-004\predictions.parquet (
    echo This computer has no saved trial yet. Run the full trial, number 3, first.
    set "CODE=1"
    goto end
)
"%PY%" -W ignore -m sports_ai evaluate
goto result

:test
"%PY%" -W ignore -m pytest -q
goto result

:result
if errorlevel 1 goto failed
set "CODE=0"
echo.
if defined SAVED (echo Finished. Saved in %SAVED%) else echo Finished.
goto end

:failed
set "CODE=1"
echo.
echo It did not finish. The reason is shown above.

:end
echo.
if defined MENU pause
exit /b %CODE%
