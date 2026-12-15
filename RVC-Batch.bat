@echo off
REM Batch-convert a folder of voice lines with one RVC model.
REM Edit the settings below, then double-click this file
REM (or drag a folder of voice lines onto it).
cd /d "%~dp0"

REM ================= Settings =================
REM Model folder name inside models\ (run once with MODEL empty to see the list)
set "MODEL="
REM Folder with the source voice lines (a folder dropped on this .bat overrides it)
set "INPUT=input"
REM Output folder (empty = output\<model name>)
set "OUTPUT="
REM Transpose in semitones, e.g. 12 = one octave up, -12 = one octave down
set "PITCH=0"
REM Pitch method: rmvpe (recommended), hybrid, harvest, crepe, crepe-tiny, dio, pm
set "METHOD=rmvpe"
REM Quality: max (fp32, RMVPE+crepe pitch, wider index search, bigger chunks) or normal (faster)
set "QUALITY=max"
REM Feature retrieval rate 0.0 - 1.0
set "INDEX_RATE=1.0"
REM Protect consonants/breaths 0.0 - 0.5 (0.5 = off)
set "PROTECT=0.3"
REM Volume envelope mix 0.0 - 1.0 (1 = off, lower = follow the input's loudness)
set "RMS_MIX=0.5"
REM Octave guard: down (fix octave drops), both, off
set "OCTAVE_FIX=down"
REM Auto pitch: off, female, male, child (PITCH is then added on top; follows register changes per phrase)
set "AUTO_PITCH=female"
REM Formant shift: 1 = off, ~1.1-1.15 for male -> female, ~0.9 for female -> male
set "FORMANT=1"
REM Song mode: 1 = split lead/backing, remove + restore reverb/echo (for sung vocal stems), 0 = off
set "SONG_MODE=1"
REM Full song: 1 = the files are full songs that weren't split into vocals and instrumental - they are
REM split, the vocals converted and the instrumental mixed back in automatically
REM (needs full-song splitting from download_models.bat), 0 = the files are vocals only
set "FULL_SONG=0"
REM Song mode backing vocals: convert, keep, remove
set "BACKING=convert"
REM Song mode: also save all stems (1) or only the finished mix (0)
set "STEMS=0"
REM Song mode: model folder for the backing voice / second singer (empty = same as MODEL)
set "BACKING_MODEL="
REM Song mode: split the backing vocals into this many singers (1 = no split, 2-4, or auto).
REM The lead is never split. Singers are numbered from the highest voice to the lowest.
set "BACKING_SINGERS=1"
REM Song mode: what each backing singer gets, highest voice first, comma-separated:
REM a model folder name, same (= BACKING_MODEL or MODEL), keep or remove. Example: Melony,same,keep
set "SINGER_MODELS="
REM Learning: off, explore (try variations, rate them in the GUI), best (use what it learned)
set "LEARN=off"
REM Output sample rate: model, source (match each input file), or a number like 44100
set "SR=model"
REM =============================================

if not "%~1"=="" set "INPUT=%~1"

set "PY=runtime\python.exe"
if not exist "%PY%" set "PY=venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"

if "%MODEL%"=="" (
    "%PY%" rvc_batch.py --list-models
    echo.
    echo Set MODEL at the top of RVC-Batch.bat to one of the names above.
    pause
    exit /b
)

if not exist "%INPUT%" (
    mkdir "%INPUT%"
    echo Created the folder "%INPUT%" - put your voice lines in it and run this again.
    pause
    exit /b
)

set ARGS=--model "%MODEL%" --input "%INPUT%" --pitch %PITCH% --method %METHOD% --quality %QUALITY% --index-rate %INDEX_RATE% --protect %PROTECT% --rms-mix %RMS_MIX% --octave-fix %OCTAVE_FIX% --auto-pitch %AUTO_PITCH% --formant %FORMANT% --sr %SR%
if not "%OUTPUT%"=="" set ARGS=%ARGS% --output "%OUTPUT%"
set ARGS=%ARGS% --learn %LEARN%
if "%SONG_MODE%"=="1" set ARGS=%ARGS% --song-mode --backing %BACKING%
if "%FULL_SONG%"=="1" set ARGS=%ARGS% --full-song
if not "%STEMS%"=="1" set ARGS=%ARGS% --no-stems
if "%SONG_MODE%"=="1" if not "%BACKING_MODEL%"=="" set ARGS=%ARGS% --backing-model "%BACKING_MODEL%"
if "%SONG_MODE%"=="1" set ARGS=%ARGS% --backing-singers %BACKING_SINGERS%
if "%SONG_MODE%"=="1" if not "%SINGER_MODELS%"=="" set ARGS=%ARGS% --singer-models "%SINGER_MODELS%"

"%PY%" rvc_batch.py %ARGS%
pause
