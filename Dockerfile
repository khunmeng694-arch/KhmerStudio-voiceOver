# ==============================================================================
# KhmerDub Studio (中文 / EN ⇄ ខ្មែរ) - Production Dockerfile
# CUDA 12.8 GPU + FFmpeg (libass / HarfBuzz / rubberband) + Noto Sans Khmer Fonts
# CUDA 12.8 is the minimum that supports RTX 50-series (Blackwell, sm_120) GPUs.
# ==============================================================================
FROM nvidia/cuda:12.8.1-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface \
    TORCH_HOME=/app/.cache/torch

# 1. Install Python 3.11, FFmpeg (with libass, HarfBuzz & rubberband for Khmer shaping & formant pitch DSP),
#    libsndfile, and Google Noto Sans Khmer fonts.
RUN apt-get update && apt-get install -y --no-install-recommends \
    software-properties-common \
    build-essential \
    ca-certificates \
    curl \
    git \
    ffmpeg \
    libass9 \
    libharfbuzz0b \
    libfribidi0 \
    librubberband2 \
    rubberband-cli \
    fontconfig \
    fonts-noto-core \
    fonts-noto-extra \
    fonts-noto-ui-core \
    fonts-khmeros \
    libsndfile1 \
    sox \
    && add-apt-repository ppa:deadsnakes/ppa -y \
    && apt-get update && apt-get install -y --no-install-recommends \
    python3.11 \
    python3.11-venv \
    python3.11-dev \
    python3-pip \
    && ln -sf /usr/bin/python3.11 /usr/bin/python3 \
    && ln -sf /usr/bin/python3.11 /usr/bin/python \
    && curl -sS https://bootstrap.pypa.io/get-pip.py | python3.11 \
    && fc-cache -f -v \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# 2. Upgrade pip & install PyTorch CUDA 12.8 wheels first
RUN python -m pip install --upgrade pip setuptools wheel && \
    python -m pip install "torch==2.8.0" "torchaudio==2.8.0" --index-url https://download.pytorch.org/whl/cu128

# 3. Install application dependencies
COPY requirements.txt /app/requirements.txt
RUN python -m pip install -r /app/requirements.txt

# 4. Copy backend, frontend, and built-in Khmer voice preset assets
COPY assets /app/assets
COPY backend /app/backend
COPY frontend /app/frontend
COPY .env.example /app/.env.example

# 5. Prepare runtime directories
RUN mkdir -p /app/storage/jobs /app/.cache/huggingface /app/.cache/torch

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -f http://localhost:8000/api/health || exit 1

CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
