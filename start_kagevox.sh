#!/bin/bash
set -euo pipefail

# KageVox Unified Launcher — EasyVtuber + VC Client (VoiceChanger)
# Usage:
#   bash start_kagevox.sh [--both | --voice | --vtuber | --vtuber-web] [-- extra voice-server args...]

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT_DIR"

MODE="both"
EXTRA_ARGS=()

while [ $# -gt 0 ]; do
    case "$1" in
        --both)
            MODE="both"
            shift
            ;;
        --voice)
            MODE="voice"
            shift
            ;;
        --vtuber)
            MODE="vtuber"
            shift
            ;;
        --vtuber-web)
            MODE="vtuber-web"
            shift
            ;;
        -h|--help)
            cat <<'EOF'
KageVox Unified Studio Launcher (EasyVtuber + VC Client)

Usage:
  bash start_kagevox.sh [mode] [-- extra args]

Modes:
  --both        (default) Start VoiceChanger AI Server (:18888 + /studio/) AND
                EasyVtuber Desktop Web Output (:8000) when desktop/.venv is installed.
  --voice       Start only the VoiceChanger AI Server (:18888 + /studio/).
  --vtuber      Start only the EasyVtuber Desktop GUI Launcher (desktop/gui/launcher2.py).
  --vtuber-web  Start only the EasyVtuber Desktop MJPEG Web Output (:8000).
EOF
            exit 0
            ;;
        --)
            shift
            EXTRA_ARGS+=("$@")
            break
            ;;
        *)
            EXTRA_ARGS+=("$1")
            shift
            ;;
    esac
done

PIDS=()
cleanup() {
    for pid in "${PIDS[@]:-}"; do
        if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
            kill "$pid" 2>/dev/null || true
        fi
    done
}
trap cleanup INT TERM EXIT

case "$MODE" in
    voice)
        echo "[KageVox] Starting AI Voice Server on http://127.0.0.1:18888 (Web Studio at /studio/)..."
        exec bash "$ROOT_DIR/start_local.sh" "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}"
        ;;
    vtuber)
        echo "[KageVox] Starting EasyVtuber Desktop GUI Launcher..."
        exec bash "$ROOT_DIR/desktop/start_launcher.sh" "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}"
        ;;
    vtuber-web)
        echo "[KageVox] Starting EasyVtuber Desktop MJPEG Output on http://127.0.0.1:8000/..."
        exec bash "$ROOT_DIR/desktop/run_web_output.sh" "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}"
        ;;
    both)
        echo "[KageVox] Unified Studio Mode"
        echo "  - VoiceChanger AI Server : http://127.0.0.1:18888"
        echo "  - KageVox Unified Web UI : http://127.0.0.1:18888/studio/"

        if [ -d "$ROOT_DIR/desktop/.venv" ]; then
            echo "  - EasyVtuber Desktop Feed: http://127.0.0.1:8000/"
            (cd "$ROOT_DIR/desktop" && bash run_web_output.sh) &
            PIDS+=("$!")
        else
            echo "  - EasyVtuber Desktop Feed: skipped (run 'cd desktop && bash install_reqs.sh' to enable local THA4/ONNX VTuber backend)"
            echo "    (Browser 3D VRM / Studio 2D / PNGTuber tracking works immediately at http://127.0.0.1:18888/studio/)"
        fi

        bash "$ROOT_DIR/start_local.sh" "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}"
        ;;
esac
