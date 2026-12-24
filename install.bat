@echo off
setlocal EnableExtensions
cd /d "%~dp0"

set "PYTHONUTF8=1"
set "PATH=%USERPROFILE%\.local\bin;%USERPROFILE%\.cargo\bin;%PATH%"

echo ========================================================
echo  CHZZK Script Maker - Windows Installer
echo ========================================================

echo [1/3] Checking uv package manager...
where uv >nul 2>&1
if errorlevel 1 (
    echo uv not found. Installing uv...
    powershell -NoProfile -ExecutionPolicy Bypass -Command "[Net.ServicePointManager]::SecurityProtocol = 3072; irm https://astral.sh/uv/install.ps1 | iex"
    if errorlevel 1 (
        echo [ERROR] Failed to install uv.
        pause
        exit /b 1
    )
    set "PATH=%USERPROFILE%\.local\bin;%USERPROFILE%\.cargo\bin;%PATH%"
)
uv --version

set "USE_CUDA=0"
set "REINSTALL_FFMPEG=0"
for %%A in (%*) do (
    if /i "%%~A"=="--cuda" set "USE_CUDA=1"
    if /i "%%~A"=="--cpu" set "USE_CUDA=0"
    if /i "%%~A"=="--reinstall-ffmpeg" set "REINSTALL_FFMPEG=1"
)

set "FORCE_CPU=0"
for %%A in (%*) do (
    if /i "%%~A"=="--cpu" set "FORCE_CPU=1"
)
if "%FORCE_CPU%"=="0" if "%USE_CUDA%"=="0" (
    nvidia-smi >nul 2>&1
    if not errorlevel 1 set "USE_CUDA=1"
)

echo [2/3] Syncing Python 3.11 environment...
if "%USE_CUDA%"=="1" (
    echo NVIDIA GPU detected or --cuda requested. Installing with CUDA libraries...
    uv sync --extra cuda
) else (
    echo Installing CPU environment...
    uv sync
)
if errorlevel 1 (
    echo [ERROR] uv sync failed.
    pause
    exit /b 1
)

echo [3/3] Checking FFmpeg...
if "%REINSTALL_FFMPEG%"=="1" (
    powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\install_ffmpeg_windows.ps1"
) else if exist "%~dp0ffmpeg\bin\ffmpeg.exe" (
    echo Bundled FFmpeg already installed.
) else (
    where ffmpeg >nul 2>&1
    if not errorlevel 1 (
        echo System FFmpeg found in PATH.
    ) else (
        powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\install_ffmpeg_windows.ps1"
    )
)
if errorlevel 1 (
    echo [ERROR] FFmpeg installation failed.
    pause
    exit /b 1
)

echo.
echo ========================================================
echo  Installation Complete!
echo  1. Run settings.bat to add CHZZK channels.
echo  2. Run chzzk_script_maker.bat to start auto monitoring.
echo ========================================================
pause
exit /b 0
