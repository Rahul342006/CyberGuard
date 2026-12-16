@echo off
setlocal
cd /d "%~dp0"
title CyberGuard Enterprise Operations

if exist "%~dp0runtime\python\python.exe" (
    "%~dp0runtime\python\python.exe" "%~dp0runtime\launcher.py" %*
    exit /b %ERRORLEVEL%
)

echo [!] Portable Python runtime not found at runtime\python\python.exe
pause
exit /b 1
