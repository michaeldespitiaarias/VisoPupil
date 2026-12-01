@echo off
REM ────────────────────────────────────────────────────────────────────
REM  VisoPupil installer  ―  Windows
REM
REM  Creates an isolated virtual environment at ..\.venv\ (repo root),
REM  installs the tested package versions, and leaves you
REM  a double-clickable Launch VisoPupil.bat in this same folder that
REM  always uses that isolated environment.
REM
REM  Layout convention (matches VisoTrace's own):
REM    install\     ← this file lives here alongside INSTALL.md and
REM                    install.sh.
REM    docs\        ← requirements.txt and COPYRIGHT.md.
REM    app\         ← the GUI (Launch VisoPupil.{command,bat} sit next
REM                    to VisoPupil GUI.py).
REM    (repo root)  ← code folders (app\, stats\, ...) and the venv it
REM                    creates when you run this script.
REM
REM  Requires Python 3.10 to 3.13 already installed on this machine
REM  ( https://www.python.org/downloads/release/python-31210/  — during install tick the
REM  "Add python.exe to PATH" checkbox ).
REM ────────────────────────────────────────────────────────────────────
setlocal enabledelayedexpansion

REM %~dp0 is install\ (with trailing backslash). Everything the
REM installer touches hangs off the repo root, one level up.
set "INSTALL_DIR=%~dp0"
pushd "%INSTALL_DIR%.." >nul
set "REPO_ROOT=%CD%"
popd >nul

echo.
echo ============================================
echo   VisoPupil installer
echo ============================================
echo.

REM ── 1. Detect Python ────────────────────────────────────────────────
set "PYTHON="
REM Prefer Python 3.12 through the py launcher when it is installed.
py -3.12 --version >nul 2>&1
if !errorlevel! equ 0 (
    set "PYTHON=py -3.12"
    echo   [OK]  Found Python 3.12
    goto :python_ok
)
for %%p in (py python python3) do (
    where %%p >nul 2>&1
    if !errorlevel! equ 0 (
        for /f "tokens=2" %%v in ('%%p --version 2^>^&1') do (
            set "ver=%%v"
            for /f "tokens=1,2 delims=." %%a in ("!ver!") do (
                if %%a EQU 3 if %%b GEQ 10 if %%b LEQ 13 (
                    set "PYTHON=%%p"
                    echo   [OK]  Found %%p !ver!
                    goto :python_ok
                )
            )
        )
    )
)

echo   [!!] Python 3.10 to 3.13 not found.
echo.
echo   Install Python from:
echo     https://www.python.org/downloads/release/python-31210/
echo   Python 3.14 is not supported yet.
echo   During installation, tick the "Add python.exe to PATH" box.
echo   Then re-run this installer by double-clicking it again.
echo.
pause
exit /b 1

:python_ok

REM ── 2. Create virtual environment ──────────────────────────────────
set "VENV_DIR=%REPO_ROOT%\.venv"
if exist "%VENV_DIR%\Scripts\python.exe" (
    echo   [OK]  Virtual environment already exists ^- reusing it
) else (
    echo   [--] Creating isolated virtual environment ...
    %PYTHON% -m venv "%VENV_DIR%"
    if errorlevel 1 (
        echo   [!!] Failed to create virtual environment.
        echo   On Debian/Ubuntu-based systems you may need:
        echo     sudo apt install python3-venv
        pause
        exit /b 1
    )
)

REM ── 3. Install dependencies ────────────────────────────────────────
echo   [--] Installing packages
echo         (this can take 2-5 minutes the first time)
call "%VENV_DIR%\Scripts\python.exe" -m pip install --upgrade pip --quiet
REM Python 3.12 gets the exact package versions the app is tested with;
REM 3.10/3.11 get the compatible ranges in docs\requirements.txt.
set "REQ=%REPO_ROOT%\docs\requirements.txt"
if exist "%REPO_ROOT%\packaging\requirements-lock.txt" (
    "%VENV_DIR%\Scripts\python.exe" -c "import sys; sys.exit(sys.version_info[:2] != (3, 12))" && set "REQ=%REPO_ROOT%\packaging\requirements-lock.txt"
)
call "%VENV_DIR%\Scripts\python.exe" -m pip install -r "%REQ%" --quiet
if errorlevel 1 (
    echo   [!!] Package installation failed. See error above.
    pause
    exit /b 1
)
echo   [OK]  Packages installed
echo.

echo ============================================
echo   Installation complete
echo ============================================
echo.
echo   To open VisoPupil:
echo     Double-click  app\Launch VisoPupil.bat
echo.
echo   On the first launch Windows SmartScreen may warn about an
echo   unknown publisher. Click "More info" ^> "Run anyway".
echo   You only need to do this once.
echo.
pause
