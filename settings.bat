@echo off
setlocal EnableExtensions
cd /d "%~dp0"

set "PYTHONUTF8=1"
set "PATH=%USERPROFILE%\.local\bin;%USERPROFILE%\.cargo\bin;%PATH%"

uv run python settings.py %*
if errorlevel 1 (
    echo [ERROR] settings.py exited with an error.
    pause
    exit /b 1
)
exit /b 0
