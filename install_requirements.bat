@echo off
REM Installs the exact package set of the working RVC-GUI runtime into a local "venv" folder.
REM Needs 64-bit Python 3.9 - e.g. Python 3.9.13 from https://www.python.org/downloads/release/python-3913/
REM Nothing needs compiling: every package is a ready-made wheel (the ones that are no longer
REM on PyPI, like fairseq, come with this repo in the wheels folder).
cd /d "%~dp0"

set "PY="
py -3.9 -c "import sys" >nul 2>&1 && set "PY=py -3.9"
if not defined PY set "PY=python"
%PY% -c "import sys, struct; sys.exit(0 if sys.version_info[:2] == (3, 9) and struct.calcsize('P') == 8 else 1)" >nul 2>&1
if errorlevel 1 (
    echo This needs 64-bit Python 3.9. Install Python 3.9.13 ^(64-bit^) from
    echo https://www.python.org/downloads/release/python-3913/ and run this again.
    pause
    exit /b 1
)

if not exist "venv\Scripts\python.exe" (
    echo Creating the venv folder...
    %PY% -m venv venv
    if errorlevel 1 (
        echo Could not create the venv folder.
        pause
        exit /b 1
    )
)

REM pip 24.1 and newer refuse omegaconf 2.0.6, which fairseq needs - so pip stays at 24.0
venv\Scripts\python.exe -m pip install "pip==24.0"
venv\Scripts\python.exe -m pip install --only-binary=:all: -r requirements.txt
if errorlevel 1 (
    echo.
    echo Installing the packages failed - see the messages above.
    pause
    exit /b 1
)
echo.
echo Done. Start the GUI with RVC-GUI.bat
pause
