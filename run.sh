#!/usr/bin/env bash
# Start KhmerDub Studio locally:  ./run.sh   then open http://localhost:8000
#
# 100% local GPU dubbing pipeline (no LLM API keys or Ollama daemon):
# Demucs -> faster-whisper -> External .SRT Export/Import -> VoxCPM2 -> FFmpeg Remix on CUDA.
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -x .venv/bin/python ]; then
  echo "Virtualenv missing. Create it with:"
  echo "  python3 -m venv .venv"
  echo "  .venv/bin/pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128"
  echo "  .venv/bin/pip install -r requirements.txt"
  exit 1
fi

[ -f .env ] || cp .env.example .env

# Use project-local static FFmpeg if no system FFmpeg is installed
export PATH="$PWD/bin:$PWD/.venv/bin:$PATH"

# Expose pip-installed NVIDIA cuDNN/cuBLAS shared libraries so faster-whisper (CTranslate2) finds them on CUDA GPUs
NVIDIA_SITE_LIBS="$(find .venv/lib -maxdepth 4 -type d \( -path '*/nvidia/cudnn/lib' -o -path '*/nvidia/cublas/lib' \) 2>/dev/null | paste -sd: - || true)"
if [ -n "${NVIDIA_SITE_LIBS}" ]; then
  export LD_LIBRARY_PATH="${NVIDIA_SITE_LIBS}:${LD_LIBRARY_PATH:-}"
fi

exec .venv/bin/python -m uvicorn backend.main:app --host "${APP_HOST:-0.0.0.0}" --port "${APP_PORT:-8000}" "$@"
