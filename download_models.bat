@echo off
REM Downloads the model files RVC-GUI uses (each file's size and SHA-256 are checked):
REM   - always: hubert_base.pt and rmvpe.pt, needed for every conversion
REM   - if you answer Y: the song-mode models (lead/backing split, reverb/echo removal)
REM   - if you answer Y: full-song splitting (vocals / instrumental), to convert songs that
REM     still have their instrumental
REM   - if you answer Y: the model that splits backing vocals into individual singers
REM Files that are already there are skipped, so this is safe to run again.
setlocal
cd /d "%~dp0"

set "PY=runtime\python.exe"
if not exist "%PY%" set "PY=venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python39\python.exe"
if exist "%PY%" goto have_python
echo No Python for RVC-GUI found here - run install_requirements.bat first.
pause
exit /b 1

:have_python
echo.
echo Required models:
"%PY%" download_models.py required
if errorlevel 1 goto failed

echo.
choice /c YN /m "Download the song-mode models now (about 2.1 GB)? If not, they download the first time you use song mode"
if errorlevel 2 goto skip_song
"%PY%" download_models.py song
if errorlevel 1 goto failed
:skip_song

echo.
choice /c YN /m "Install full-song splitting (about 0.5 GB)? Lets you convert songs that still have their instrumental"
if errorlevel 2 goto skip_full
"%PY%" download_models.py fullsong
if errorlevel 1 goto failed
:skip_full

echo.
choice /c YN /m "Download the backing-singer splitter (about 0.3 GB)? Lets each backing singer get their own voice model. If not, it downloads the first time you use it"
if errorlevel 2 goto skip_singers
"%PY%" download_models.py singers
if errorlevel 1 goto failed
:skip_singers

echo.
echo Done. Start the GUI with RVC-GUI.bat
pause
exit /b 0

:failed
echo.
echo A download failed - see above. Run download_models.bat again to retry.
pause
exit /b 1
