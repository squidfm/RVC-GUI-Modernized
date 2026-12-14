@echo off
REM Installs everything RVC-GUI needs into this folder:
REM   - Python 3.9 (64-bit). If none is found, the official Python 3.9.13 installer is downloaded
REM     from python.org, checked, and installed into the "python39" folder here - it is not added
REM     to PATH and does not replace or change any other Python you have.
REM   - the exact package versions of a known-working setup (requirements.txt) into a "venv" folder.
REM   - the model files, via download_models.bat (it asks about the optional ones).
REM Nothing needs compiling: every package is a ready-made wheel (the ones no longer on PyPI, like
REM fairseq, come with this repo in the wheels folder).
setlocal
cd /d "%~dp0"

set "PY_URL=https://www.python.org/ftp/python/3.9.13/python-3.9.13-amd64.exe"
set "PY_EXE=python-3.9.13-amd64.exe"
set "PY_SHA256=fb3d0466f3754752ca7fd839a09ffe53375ff2c981279fd4bc23a005458f7f5d"
set "CHECK=import sys, struct; sys.exit(0 if sys.version_info[:2] == (3, 9) and struct.calcsize('P') == 8 else 1)"

REM ---- find a 64-bit Python 3.9: this folder's own, the py launcher, or "python" on PATH
set "PY="
if exist "python39\python.exe" "python39\python.exe" -c "%CHECK%" >nul 2>&1 && set "PY=python39\python.exe"
if not defined PY py -3.9 -c "%CHECK%" >nul 2>&1 && set "PY=py -3.9"
if not defined PY python -c "%CHECK%" >nul 2>&1 && set "PY=python"
if defined PY goto have_python

echo No 64-bit Python 3.9 found - downloading Python 3.9.13 from python.org (28 MB)...
curl.exe -L --fail -o "%PY_EXE%" "%PY_URL%"
if errorlevel 1 goto download_failed
certutil -hashfile "%PY_EXE%" SHA256 | findstr /i /c:"%PY_SHA256%" >nul
if errorlevel 1 goto bad_hash
echo Installing Python 3.9.13 into "%~dp0python39" (only for this program)...
start "" /wait "%PY_EXE%" /quiet InstallAllUsers=0 TargetDir="%~dp0python39" Include_launcher=0 PrependPath=0 Shortcuts=0 AssociateFiles=0 Include_test=0 Include_doc=0 Include_dev=0 Include_tcltk=1 Include_pip=1
del "%PY_EXE%" >nul 2>&1
if not exist "python39\python.exe" goto install_failed
set "PY=python39\python.exe"

:have_python
echo Using Python: %PY%
if exist "venv\Scripts\python.exe" goto have_venv
echo Creating the venv folder...
%PY% -m venv venv
if errorlevel 1 goto venv_failed

:have_venv
REM pip 24.1 and newer refuse omegaconf 2.0.6, which fairseq needs - so pip stays at 24.0
venv\Scripts\python.exe -m pip install "pip==24.0"
venv\Scripts\python.exe -m pip install --only-binary=:all: -r requirements.txt
if errorlevel 1 goto packages_failed
echo.
echo Packages installed. Now the model files:
call "%~dp0download_models.bat"
exit /b 0

:download_failed
echo Downloading Python failed. Check your internet connection, or install Python 3.9.13 (64-bit)
echo yourself from https://www.python.org/downloads/release/python-3913/ and run this again.
goto fail
:bad_hash
del "%PY_EXE%" >nul 2>&1
echo The downloaded Python installer does not match the official file - it was deleted and not run.
goto fail
:install_failed
echo Installing Python into the python39 folder failed. You can install Python 3.9.13 (64-bit)
echo yourself from https://www.python.org/downloads/release/python-3913/ and run this again.
goto fail
:venv_failed
echo Could not create the venv folder.
goto fail
:packages_failed
echo.
echo Installing the packages failed - see the messages above.
goto fail
:fail
pause
exit /b 1
