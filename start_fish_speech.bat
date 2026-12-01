@echo off
REM Launch open-source Fish Speech (https://github.com/fishaudio/fish-speech)
REM 100%% locally and FREE (zero Fish Audio cloud credits) for KageVox zero-shot voice cloning.
setlocal enabledelayedexpansion

set "ROOT_DIR=%~dp0"
set "FISH_DIR=%ROOT_DIR%fish-speech"
set "LISTEN=127.0.0.1:8080"
set "MODEL_REPO=fishaudio/openaudio-s1-mini"
set "CHECKPOINT_DIR=%FISH_DIR%\checkpoints\openaudio-s1-mini"

if not exist "%FISH_DIR%\.git" (
  echo [KageVox] Cloning open-source fishaudio/fish-speech into "%FISH_DIR%"...
  git clone --depth 1 https://github.com/fishaudio/fish-speech.git "%FISH_DIR%"
  if errorlevel 1 exit /b 1
)

cd /d "%FISH_DIR%"

if not exist ".venv\Scripts\python.exe" (
  echo [KageVox] Creating Python virtual environment for Fish Speech...
  python -m venv .venv
  if errorlevel 1 exit /b 1
)

call ".venv\Scripts\activate.bat"

python -c "import fish_speech" >nul 2>&1
if errorlevel 1 (
  echo [KageVox] Installing open-source fish-speech dependencies...
  pip install --upgrade pip
  pip install -e .
  pip install huggingface-hub
)

if not exist "%CHECKPOINT_DIR%\codec.pth" (
  echo [KageVox] Downloading free open-source weights (%MODEL_REPO%)...
  huggingface-cli download "%MODEL_REPO%" --local-dir "%CHECKPOINT_DIR%"
)

echo [KageVox] Starting FREE local Fish Speech API on http://%LISTEN% ...
python -m tools.api_server --listen "%LISTEN%" --llama-checkpoint-path "%CHECKPOINT_DIR%" --decoder-checkpoint-path "%CHECKPOINT_DIR%\codec.pth" --decoder-config-name modded_dac_vq
endlocal
