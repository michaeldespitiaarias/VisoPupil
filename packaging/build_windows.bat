@echo off
rem Build the standalone Windows app.
rem
rem   Double-click this file, or run  packaging\build_windows.bat  from a
rem   command prompt in the repository folder.
rem
rem Needs internet the first time (it downloads a private Python and the
rem pinned packages into packaging\.build-cache\, which is never committed;
rem set VISOSUITE_BUILD_CACHE to share one cache between several apps);
rem the app it produces needs neither Python nor internet.
rem
rem Output: dist\Windows\VisoPupil-Windows.zip, holding a "VisoPupil" folder with
rem VisoPupil.exe inside. The build fails unless the packaged app passes its
rem own --selftest.
setlocal EnableExtensions
set "APP=VisoPupil"
cd /d "%~dp0.."
set "REPO=%CD%"
set "CACHE=%REPO%\packaging\.build-cache"
if defined VISOSUITE_BUILD_CACHE set "CACHE=%VISOSUITE_BUILD_CACHE%"
set "ENV=%CACHE%\env-win64"
set "MM=%CACHE%\micromamba\Library\bin\micromamba.exe"
set "MAMBA_ROOT_PREFIX=%CACHE%\mamba-root"
if not exist "%CACHE%" mkdir "%CACHE%"

rem -- Private Python (conda-forge) ----------------------------------------
if not exist "%MM%" (
  echo Downloading micromamba...
  if not exist "%CACHE%\micromamba" mkdir "%CACHE%\micromamba"
  powershell -NoProfile -ExecutionPolicy Bypass -Command "Invoke-WebRequest -UseBasicParsing https://micro.mamba.pm/api/micromamba/win-64/latest -OutFile '%CACHE%\micromamba.tar.bz2'" || goto :fail
  rem System32 tar: a GNU tar earlier in PATH, as Git for Windows ships, reads C: as a remote host.
  "%SystemRoot%\System32\tar.exe" -xjf "%CACHE%\micromamba.tar.bz2" -C "%CACHE%\micromamba" Library/bin/micromamba.exe || goto :fail
)
if not exist "%ENV%\python.exe" (
  echo Creating the build environment...
  "%MM%" create -y -q -p "%ENV%" -c conda-forge python=3.12.10 tk=8.6 pip || goto :fail
)
"%ENV%\python.exe" -m pip install -q --only-binary=:all: -r packaging\requirements-lock.txt pyinstaller==6.16.0 || goto :fail

rem -- Build ----------------------------------------------------------------
rem conda-forge keeps the DLLs of Python's own modules (ffi-8.dll for _ctypes,
rem libbz2, liblzma, libexpat, sqlite3) in Library\bin, which is on PATH only
rem in an activated environment; PyInstaller resolves DLLs through PATH.
set "BASEPATH=%PATH%"
set "PATH=%ENV%;%ENV%\Library\bin;%ENV%\Scripts;%PATH%"
set "DIST=%CACHE%\dist-win64"
if exist "%DIST%" rmdir /s /q "%DIST%"
if exist "%CACHE%\work-win64" rmdir /s /q "%CACHE%\work-win64"
"%ENV%\python.exe" -m PyInstaller --noconfirm --clean --distpath "%DIST%" --workpath "%CACHE%\work-win64" packaging\build.spec || goto :fail

rem -- Self-test the packaged app itself ---------------------------------------
rem Back to the original PATH, so a DLL missing from the bundle fails here
rem instead of being found in the build environment.
set "PATH=%BASEPATH%"
echo Running the packaged app's self-test...
start "" /wait "%DIST%\%APP%\%APP%.exe" --selftest
if errorlevel 1 (
  echo SELF-TEST FAILED. Log:
  powershell -NoProfile -Command "Get-Content -Tail 60 '%LOCALAPPDATA%\%APP%\Logs\%APP%.log'"
  goto :fail
)
powershell -NoProfile -Command "Get-Content -Tail 6 '%LOCALAPPDATA%\%APP%\Logs\%APP%.log'"

rem -- Package ---------------------------------------------------------------
if not exist "%REPO%\dist\Windows" mkdir "%REPO%\dist\Windows"
set "ZIP=%REPO%\dist\Windows\%APP%-Windows.zip"
if exist "%ZIP%" del "%ZIP%"
rem Windows tar (bsdtar) writes zips and tolerates the antivirus briefly locking
rem files; Compress-Archive aborted under it and still returned 0.
"%SystemRoot%\System32\tar.exe" -a -c -f "%ZIP%" -C "%DIST%" "%APP%" || goto :fail
if not exist "%ZIP%" goto :fail
echo.
echo Done: %ZIP%
if not defined CI pause
exit /b 0

:fail
echo.
echo The build did not finish. See the messages above.
if not defined CI pause
exit /b 1
