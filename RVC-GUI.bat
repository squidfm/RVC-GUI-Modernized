@echo off
REM Starts the GUI with the first Python found: the bundled runtime folder, the venv made by
REM install_requirements.bat, or the system Python.
cd /d "%~dp0"
if exist "runtime\python.exe" (
    echo Running with the runtime Python, please wait.
    "runtime\python.exe" rvcgui.py --pycmd "runtime\python.exe"
) else if exist "venv\Scripts\python.exe" (
    echo Running with the venv Python, please wait.
    "venv\Scripts\python.exe" rvcgui.py --pycmd "venv\Scripts\python.exe"
) else (
    echo Running with the system Python.
    python.exe rvcgui.py --pycmd python.exe
)
pause
