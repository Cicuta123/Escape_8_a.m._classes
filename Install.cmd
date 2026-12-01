@echo off
setlocal
cd /d "%~dp0"
set "PIP_DISABLE_PIP_VERSION_CHECK=1"
set "TEMP=%CD%\.cache"
set "TMP=%TEMP%"
set "PIP_CACHE_DIR=%TEMP%"
if not exist ".cache" mkdir ".cache"
if not exist ".venv\Scripts\python.exe" (
    py -3.11 -m venv .venv
    if errorlevel 1 goto failed
)
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto failed
if not exist "models" mkdir "models"
if not exist "models\hand_landmarker.task" (
    curl.exe --fail --location --retry 2 --output "models\hand_landmarker.download" "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
    if errorlevel 1 goto failed
    move /y "models\hand_landmarker.download" "models\hand_landmarker.task" >nul
    if errorlevel 1 goto failed
)
echo Installation complete.
pause
exit /b 0

:failed
echo Installation failed. Check the error above and retry.
pause
exit /b 1
