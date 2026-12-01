#!/usr/bin/env bash
# Launch open-source Fish Speech (https://github.com/fishaudio/fish-speech)
# 100% locally and FREE (zero Fish Audio cloud credits) for KageVox zero-shot voice cloning.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
FISH_DIR="${KAGEVOX_FISH_DIR:-$ROOT_DIR/fish-speech}"
LISTEN="${KAGEVOX_FISH_LISTEN:-127.0.0.1:8080}"
MODEL_REPO="${KAGEVOX_FISH_MODEL:-fishaudio/openaudio-s1-mini}"
CHECKPOINT_DIR="$FISH_DIR/checkpoints/$(basename "$MODEL_REPO")"

if [ ! -d "$FISH_DIR/.git" ]; then
  echo "[KageVox] Cloning open-source fishaudio/fish-speech into $FISH_DIR ..."
  git clone --depth 1 https://github.com/fishaudio/fish-speech.git "$FISH_DIR"
fi

cd "$FISH_DIR"

if [ ! -d ".venv" ]; then
  echo "[KageVox] Creating Python virtual environment for Fish Speech..."
  python3 -m venv .venv
fi

# shellcheck disable=SC1091
source .venv/bin/activate

if ! python -c "import fish_speech" >/dev/null 2>&1; then
  echo "[KageVox] Installing open-source fish-speech dependencies..."
  pip install --upgrade pip
  pip install -e .
  pip install huggingface-hub
fi

if [ ! -d "$CHECKPOINT_DIR" ] || [ -z "$(ls -A "$CHECKPOINT_DIR" 2>/dev/null || true)" ]; then
  echo "[KageVox] Downloading free open-source weights ($MODEL_REPO)..."
  huggingface-cli download "$MODEL_REPO" --local-dir "$CHECKPOINT_DIR"
fi

DEVICE_FLAG=""
if python -c "import torch; exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
  echo "[KageVox] CUDA GPU detected — starting Fish Speech API on http://$LISTEN (GPU + compile)"
  DEVICE_FLAG="--compile"
else
  echo "[KageVox] Running Fish Speech API on http://$LISTEN (CPU mode)"
  DEVICE_FLAG="--device cpu"
fi

# shellcheck disable=SC2086
exec python -m tools.api_server \
  --listen "$LISTEN" \
  --llama-checkpoint-path "$CHECKPOINT_DIR" \
  --decoder-checkpoint-path "$CHECKPOINT_DIR/codec.pth" \
  --decoder-config-name modded_dac_vq \
  $DEVICE_FLAG
