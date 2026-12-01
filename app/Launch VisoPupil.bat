@echo off
cd /d "%~dp0"

REM Prefer the isolated virtualenv that a future install\install.bat sets
REM up (VisoPupil\.venv\ at the repo root), falling back to whatever
REM `python` is on PATH.
set "VENV_PY=%~dp0..\.venv\Scripts\python.exe"
if exist "%VENV_PY%" (
    set "PY=%VENV_PY%"
) else (
    set "PY=python"
)

set PYTHONDONTWRITEBYTECODE=1
"%PY%" "VisoPupil GUI.py"
if errorlevel 1 pause
