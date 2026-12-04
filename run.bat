@echo off
setlocal
cd /d "%~dp0"

where py >nul 2>&1
if %errorlevel%==0 (
    py -3.11 --version >nul 2>&1
    if %errorlevel%==0 (
        py -3.11 run.py %*
        exit /b %errorlevel%
    )
    py -3 --version >nul 2>&1
    if %errorlevel%==0 (
        py -3 run.py %*
        exit /b %errorlevel%
    )
)

python run.py %*
exit /b %errorlevel%
