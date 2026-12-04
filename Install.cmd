@echo off
setlocal
cd /d "%~dp0"
set "PIP_DISABLE_PIP_VERSION_CHECK=1"
set "TEMP=%CD%\.cache"
set "TMP=%TEMP%"
set "PIP_CACHE_DIR=%TEMP%"
if not exist ".cache" mkdir ".cache"
set "PYTHON_CHECK=import struct,sys; sys.exit(sys.version_info[:2] != (3, 11) or struct.calcsize('P') != 8)"
if not exist ".venv\Scripts\python.exe" (
    call :create_venv
    if errorlevel 1 goto failed
)
".venv\Scripts\python.exe" -c "%PYTHON_CHECK%" >nul 2>&1
if errorlevel 1 (
    echo The existing .venv must use 64-bit Python 3.11.
    echo Rename .venv and run Install.cmd again to create a fresh environment.
    goto failed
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

:create_venv
py -3.11 -c "%PYTHON_CHECK%" >nul 2>&1
if not errorlevel 1 (
    py -3.11 -m venv .venv
    exit /b
)

python -c "%PYTHON_CHECK%" >nul 2>&1
if not errorlevel 1 (
    python -m venv .venv
    exit /b
)

set "PYTHON311_DIR=%LocalAppData%\Programs\Python\Python311"
set "PYTHON311=%PYTHON311_DIR%\python.exe"
if exist "%PYTHON311%" (
    "%PYTHON311%" -c "%PYTHON_CHECK%" >nul 2>&1
    if not errorlevel 1 (
        "%PYTHON311%" -m venv .venv
        exit /b
    )
)

call :install_python
if errorlevel 1 exit /b 1
"%PYTHON311%" -c "%PYTHON_CHECK%"
if errorlevel 1 exit /b 1
"%PYTHON311%" -m venv .venv
exit /b

:install_python
echo Downloading 64-bit Python 3.11.9 for this Windows user...
set "ESCAPE8AM_PYTHON_INSTALLER=%CD%\.cache\python-3.11.9-amd64.exe"
curl.exe --fail --location --proto "=https" --retry 2 --output "%ESCAPE8AM_PYTHON_INSTALLER%" "https://www.python.org/ftp/python/3.11.9/python-3.11.9-amd64.exe"
if errorlevel 1 exit /b 1
powershell.exe -NoProfile -NonInteractive -Command "$ErrorActionPreference = 'Stop'; $sha = [Security.Cryptography.SHA256]::Create(); $hash = [BitConverter]::ToString($sha.ComputeHash([IO.File]::ReadAllBytes($env:ESCAPE8AM_PYTHON_INSTALLER))).Replace('-', ''); $sha.Dispose(); if ($hash -ne '5EE42C4EEE1E6B4464BB23722F90B45303F79442DF63083F05322F1785F5FDDE') { throw 'Python installer checksum does not match.' }"
if errorlevel 1 exit /b 1

echo Installing Python 3.11.9 for this Windows user...
start "" /wait "%ESCAPE8AM_PYTHON_INSTALLER%" /passive InstallAllUsers=0 TargetDir="%PYTHON311_DIR%" Include_launcher=0 Include_pip=1 Include_test=0 PrependPath=0
if errorlevel 1 exit /b 1
exit /b 0
