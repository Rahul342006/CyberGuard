@echo off
setlocal
cd /d "%~dp0"
title CyberGuard Stop Helper

echo ======================================================================
echo  [+] CYBERGUARD ENTERPRISE OPERATIONS // SHUTDOWN HELPER
echo ======================================================================
echo.

if exist "%~dp0runtime\python\python.exe" (
    "%~dp0runtime\python\python.exe" "%~dp0runtime\launcher.py" --stop
) else (
    echo [!] Portable Python runtime not found at runtime\python\python.exe
)

echo.
echo [+] CyberGuard shutdown helper finished.
echo.
pause
