@echo off
setlocal EnableExtensions
cd /d "%~dp0"

set "PYTHONUTF8=1"
set "PATH=%USERPROFILE%\.local\bin;%USERPROFILE%\.cargo\bin;%PATH%"

uv run python chzzk_script_maker.py %*
if errorlevel 1 (
    echo [ERROR] chzzk_script_maker.py exited with an error.
    pause
    exit /b 1
)
pause
exit /b 0
