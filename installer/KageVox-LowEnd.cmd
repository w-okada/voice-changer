@echo off
setlocal
cd /d "%~dp0"

rem KageVox for Windows — Low-End PC / Integrated Graphics Mode Launcher
rem Bounds CPU threads, sets lightweight RVC context (EXTRA=1024), fast DIO pitch,
rem and opens KageVox Studio in Low-End Eco Mode.

set "PORT=18888"
set "KAGEVOX_LOW_SPEC=1"
set "OMP_NUM_THREADS=2"
set "MKL_NUM_THREADS=2"

echo ============================================================================
echo   KageVox for Windows — Low-End PC Mode (Dual-Core / 4 GB RAM / iGPU)
echo   Starting lightweight KageVox engine on http://127.0.0.1:%PORT%/studio/ ...
echo ============================================================================

if exist "%~dp0KageVox.exe" (
    "%~dp0KageVox.exe" -p %PORT% --host 127.0.0.1 --https false --low-spec %*
    exit /b %ERRORLEVEL%
)

echo [ERROR] Could not find KageVox.exe in %~dp0
pause
exit /b 1
