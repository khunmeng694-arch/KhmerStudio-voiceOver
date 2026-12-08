#!/usr/bin/env bash
# Start KhmerDub Studio locally:  ./run.sh   then open http://localhost:8000
#
# 100% local pipeline (no API keys): Demucs -> faster-whisper -> Ollama -> VoxCPM2 on CUDA.
# If .env points translation at local Ollama (port 11434) and Ollama is not already running,
# this script launches it with settings tuned for 8GB VRAM + 20+ minute videos:
#   OLLAMA_NUM_PARALLEL=4      4 concurrent translation batches (matches TRANSLATION_CONCURRENCY=4)
#   OLLAMA_FLASH_ATTENTION=1   faster attention + smaller KV cache
#   OLLAMA_KEEP_ALIVE=0        never hold VRAM idle (the app keeps the model warm only during Stage 3,
#                              then explicitly unloads it before VoxCPM2 voice cloning in Stage 4)
#   OLLAMA_KV_CACHE_TYPE=q8_0  halves KV-cache VRAM for 4 parallel slots (override via env)
# Set SKIP_OLLAMA=1 to skip the Ollama check entirely.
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

# ------------------------------------------------------------------------------
# Local Ollama (Stage 3 translation)
# ------------------------------------------------------------------------------
OLLAMA_PID=""
env_value() {
  # Last uncommented KEY=value in .env (no sourcing, so values with spaces are safe)
  grep -E "^[[:space:]]*$1=" .env 2>/dev/null | tail -n1 | cut -d= -f2- | tr -d '\r' | sed -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//' || true
}

ollama_up() {
  .venv/bin/python - "$1" <<'PY' >/dev/null 2>&1
import sys, urllib.request
urllib.request.urlopen(sys.argv[1].rstrip("/") + "/api/version", timeout=2).read()
PY
}

TRANSLATION_PROVIDER_VAL="$(env_value TRANSLATION_PROVIDER)"
OPENAI_BASE_URL_VAL="$(env_value OPENAI_BASE_URL)"
OPENAI_MODEL_VAL="$(env_value OPENAI_MODEL)"
OLLAMA_ROOT="${OPENAI_BASE_URL_VAL%/}"
OLLAMA_ROOT="${OLLAMA_ROOT%/v1}"

if [ "${SKIP_OLLAMA:-0}" != "1" ] && [ "${TRANSLATION_PROVIDER_VAL}" = "openai_compatible" ] \
   && [[ "${OPENAI_BASE_URL_VAL}" == *":11434"* ]]; then
  if ollama_up "${OLLAMA_ROOT}"; then
    echo "[run.sh] Ollama already running at ${OLLAMA_ROOT}."
    echo "         For best speed it should have been started with:"
    echo "           OLLAMA_NUM_PARALLEL=4 OLLAMA_FLASH_ATTENTION=1 OLLAMA_KEEP_ALIVE=0 ollama serve"
    echo "         (systemd install: 'sudo systemctl edit ollama' -> add Environment= lines, then restart)"
  elif command -v ollama >/dev/null 2>&1; then
    mkdir -p storage
    echo "[run.sh] Starting Ollama (NUM_PARALLEL=4, FLASH_ATTENTION=1, KEEP_ALIVE=0) -> storage/ollama.log"
    OLLAMA_HOST_PORT="${OLLAMA_ROOT#*://}"
    OLLAMA_HOST="${OLLAMA_HOST:-${OLLAMA_HOST_PORT}}" \
    OLLAMA_NUM_PARALLEL="${OLLAMA_NUM_PARALLEL:-4}" \
    OLLAMA_FLASH_ATTENTION="${OLLAMA_FLASH_ATTENTION:-1}" \
    OLLAMA_https://www.w3schools.com/css/css_grid.aspKEEP_ALIVE="${OLLAMA_KEEP_ALIVE:-0}" \
    OLLAMA_KV_CACHE_TYPE="${OLLAMA_KV_CACHE_TYPE:-q8_0}" \
      ollama serve >>storage/ollama.log 2>&1 &
    OLLAMA_PID=$!
    trap '[ -n "${OLLAMA_PID}" ] && kill "${OLLAMA_PID}" 2>/dev/null || true' EXIT INT TERM
    for _ in $(seq 1 30); do
      ollama_up "${OLLAMA_ROOT}" && break
      sleep 0.5
    done
    if ! ollama_up "${OLLAMA_ROOT}"; then
      echo "[run.sh] WARNING: Ollama did not come up; see storage/ollama.log. Stage 3 translation will fail."
    fi
  else
    echo "[run.sh] WARNING: .env uses local Ollama (${OPENAI_BASE_URL_VAL}) but 'ollama' is not installed."
    echo "         Install: curl -fsSL https://ollama.com/install.sh | sh"
    echo "         Then:    OLLAMA_NUM_PARALLEL=4 OLLAMA_FLASH_ATTENTION=1 OLLAMA_KEEP_ALIVE=0 ollama serve"
  fi

  if [ -n "${OPENAI_MODEL_VAL}" ] && command -v ollama >/dev/null 2>&1 && ollama_up "${OLLAMA_ROOT}"; then
    if ! OLLAMA_HOST="${OLLAMA_ROOT#*://}" ollama list 2>/dev/null | awk 'NR>1 {print $1}' \
         | grep -qx -e "${OPENAI_MODEL_VAL}" -e "${OPENAI_MODEL_VAL}:latest"; then
      echo "[run.sh] WARNING: Ollama model '${OPENAI_MODEL_VAL}' is not pulled. Run: ollama pull ${OPENAI_MODEL_VAL}"
    fi
  fi
fi

if [ -n "${OLLAMA_PID}" ]; then
  # Keep this shell alive so the EXIT trap stops the Ollama server we started.
  .venv/bin/python -m uvicorn backend.main:app --host "${APP_HOST:-0.0.0.0}" --port "${APP_PORT:-8000}" "$@"
else
  exec .venv/bin/python -m uvicorn backend.main:app --host "${APP_HOST:-0.0.0.0}" --port "${APP_PORT:-8000}" "$@"
fi
