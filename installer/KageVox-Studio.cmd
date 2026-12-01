@echo off
setlocal
cd /d "%~dp0"

rem KageVox Studio for Windows — Native Desktop App Launcher
rem Starts the bundled PyTorch/DirectML/CUDA RVC v2 AI Voice Engine (:18888)
rem and opens KageVox Studio in a standalone chromeless Windows desktop window.

set "PORT=18888"
set "STUDIO_URL=http://127.0.0.1:%PORT%/studio/"

echo ============================================================================
echo   KageVox Studio for Windows (AI Voice Changer + 3D VRM / Live2D / 2.5D)
echo   Starting local PyTorch RVC v2 engine on %STUDIO_URL% ...
echo ============================================================================

if exist "%~dp0KageVox.exe" (
    "%~dp0KageVox.exe" -p %PORT% --host 127.0.0.1 --https false %*
    exit /b %ERRORLEVEL%
)

if exist "%~dp0VoiceChanger.exe" (
    "%~dp0VoiceChanger.exe" -p %PORT% --host 127.0.0.1 --https false %*
    exit /b %ERRORLEVEL%
)

echo [ERROR] Could not find KageVox.exe or VoiceChanger.exe in %~dp0
pause
exit /b 1
