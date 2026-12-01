@echo off
setlocal
cd /d "%~dp0"

rem KageVox Unified Windows Launcher — EasyVtuber + VC Client (VoiceChanger)
rem Usage:
rem   start_kagevox.bat [--both | --voice | --vtuber | --vtuber-web] [extra args...]

set "MODE=both"
if /i "%~1"=="--both" (
    set "MODE=both"
    shift
) else if /i "%~1"=="--voice" (
    set "MODE=voice"
    shift
) else if /i "%~1"=="--vtuber" (
    set "MODE=vtuber"
    shift
) else if /i "%~1"=="--vtuber-web" (
    set "MODE=vtuber-web"
    shift
) else if /i "%~1"=="--help" (
    goto :help
) else if /i "%~1"=="-h" (
    goto :help
)

if /i "%MODE%"=="voice" (
    echo [KageVox] Starting AI Voice Server ^(http://127.0.0.1:18888/studio/^)...
    call "%~dp0start_local.bat" %*
    exit /b %ERRORLEVEL%
)

if /i "%MODE%"=="vtuber" (
    echo [KageVox] Starting EasyVtuber Desktop GUI Launcher...
    call "%~dp0desktop\start_launcher.bat" %*
    exit /b %ERRORLEVEL%
)

if /i "%MODE%"=="vtuber-web" (
    echo [KageVox] Starting EasyVtuber Desktop MJPEG Output ^(http://127.0.0.1:8000/^)...
    call "%~dp0desktop\run_web_output.bat" %*
    exit /b %ERRORLEVEL%
)

echo ============================================================================
echo   KageVox Unified Studio (EasyVtuber + VoiceChanger)
echo   - VoiceChanger AI Server : http://127.0.0.1:18888
echo   - KageVox Unified Web UI : http://127.0.0.1:18888/studio/
echo ============================================================================

if exist "%~dp0desktop\.venv\Scripts\python.exe" (
    echo [KageVox] Launching EasyVtuber Desktop GUI Launcher in separate window...
    start "KageVox EasyVtuber Desktop" cmd /c "cd /d "%~dp0desktop" && call start_launcher.bat"
) else (
    echo [KageVox] EasyVtuber desktop\.venv not found - launching Voice Server + Web Studio.
    echo           To install the local THA4/TensorRT desktop VTuber backend, run desktop\install_reqs.bat
)

if exist "%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe" (
    start "" cmd /c "timeout /t 4 /nobreak >nul & start """" ""%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe"" --app=http://127.0.0.1:18888/studio/ --window-size=1440,900"
) else if exist "%ProgramFiles%\Microsoft\Edge\Application\msedge.exe" (
    start "" cmd /c "timeout /t 4 /nobreak >nul & start """" ""%ProgramFiles%\Microsoft\Edge\Application\msedge.exe"" --app=http://127.0.0.1:18888/studio/ --window-size=1440,900"
) else (
    start "" cmd /c "timeout /t 4 /nobreak >nul & start http://127.0.0.1:18888/studio/"
)
call "%~dp0start_local.bat" %*
exit /b %ERRORLEVEL%

:help
echo KageVox Unified Studio Launcher (EasyVtuber + VC Client)
echo.
echo Usage: start_kagevox.bat [--both ^| --voice ^| --vtuber ^| --vtuber-web] [args...]
echo   --both        Start VoiceChanger AI Server + EasyVtuber Desktop Launcher (default)
echo   --voice       Start only VoiceChanger AI Server (:18888 + /studio/)
echo   --vtuber      Start only EasyVtuber Desktop GUI Launcher
echo   --vtuber-web  Start only EasyVtuber Desktop MJPEG Output (:8000)
exit /b 0
