@echo off
REM Singer Trainer: teach RVC-GUI to tell backing singers apart (separation only, no conversion).
REM Uses the bundled runtime Python, the venv made by install_requirements.bat, or the system Python.
cd /d "%~dp0"
set "PY=runtime\python.exe"
if not exist "%PY%" set "PY=venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python39\python.exe"
if not exist "%PY%" set "PY=python.exe"
echo Starting the Singer Trainer with %PY%, please wait.
"%PY%" singer_trainer.py
if errorlevel 1 pause
