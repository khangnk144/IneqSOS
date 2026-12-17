@echo off
rem Double-click to run the SOS prover interactively (asks for vars, conditions, expression).
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
:loop
echo.
"%~dp0sos-env\Scripts\python.exe" "%~dp0sui-sos.py" --quiet --ask-mode
echo.
set again=
set /p again=Giai bai khac? (y/n): 
if /i "%again%"=="y" goto loop
