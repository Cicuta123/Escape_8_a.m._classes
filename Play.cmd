@echo off
setlocal
cd /d "%~dp0"
set "PYTHONDONTWRITEBYTECODE=1"
set "PYTHONUTF8=1"
if not exist ".venv\Scripts\python.exe" (
    echo Please run Install.cmd first.
    pause
    exit /b 1
)
set "ESCAPE8AM_LAUNCHER=%~f0"
".venv\Scripts\python.exe" main.py %*
set "PLAY_EXIT=%ERRORLEVEL%"
if not "%PLAY_EXIT%"=="0" pause
exit /b %PLAY_EXIT%
rem Saved game settings: {}
