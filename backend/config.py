"""Centralized environment configuration for KhmerDub Studio."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
    load_dotenv()
except ImportError:
    pass

_PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _resolve_project_path(raw: str) -> Path:
    p = Path(raw).expanduser()
    if not p.is_absolute():
        p = _PROJECT_ROOT / p
    return p.resolve()


def _env_str(key: str, default: str) -> str:
    val = os.getenv(key)
    return val.strip() if val is not None and val.strip() != "" else default


def _env_float(key: str, default: float) -> float:
    val = os.getenv(key)
    if val is None or val.strip() == "":
        return default
    try:
        return float(val)
    except ValueError:
        return default


def _env_int(key: str, default: int) -> int:
    val = os.getenv(key)
    if val is None or val.strip() == "":
        return default
    try:
        return int(val)
    except ValueError:
        return default


def _env_bool(key: str, default: bool) -> bool:
    val = os.getenv(key)
    if val is None or val.strip() == "":
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


TTSMode = Literal["local_voxcpm2", "cloud_camb", "cloud_elevenlabs"]
TranslationProvider = Literal["gemini", "openai_compatible", "gemini_with_ollama_fallback"]


@dataclass
class Settings:
    """Application & AI Pipeline settings loaded from `.env` or OS environment."""

    # Server & Workspace
    app_host: str = field(default_factory=lambda: _env_str("APP_HOST", "0.0.0.0"))
    app_port: int = field(default_factory=lambda: _env_int("APP_PORT", 8000))
    max_concurrent_jobs: int = field(default_factory=lambda: max(1, _env_int("MAX_CONCURRENT_JOBS", 1)))
    workspace_dir: Path = field(
        default_factory=lambda: _resolve_project_path(_env_str("WORKSPACE_DIR", "./storage/jobs"))
    )
    voice_presets_dir: Path = field(
        default_factory=lambda: _resolve_project_path(
            _env_str("VOICE_PRESETS_DIR", "./assets/voice_presets")
        )
    )
    max_upload_size_mb: int = field(default_factory=lambda: _env_int("MAX_UPLOAD_SIZE_MB", 1024))
    max_voice_upload_size_mb: int = field(default_factory=lambda: _env_int("MAX_VOICE_UPLOAD_SIZE_MB", 50))

    # Stage 1: Demucs Stem Separation & Timeline Filmstrip
    demucs_model: str = field(default_factory=lambda: _env_str("DEMUCS_MODEL", "htdemucs"))
    demucs_device: str = field(default_factory=lambda: _env_str("DEMUCS_DEVICE", "auto"))
    filmstrip_max_thumbs: int = field(default_factory=lambda: max(8, _env_int("FILMSTRIP_MAX_THUMBS", 44)))
    filmstrip_thumb_height: int = field(default_factory=lambda: max(48, _env_int("FILMSTRIP_THUMB_HEIGHT", 84)))

    # Stage 2: Bilingual ASR (Chinese & English) & Speaker Diarization
    default_source_language: str = field(
        default_factory=lambda: _env_str("DEFAULT_SOURCE_LANGUAGE", "auto")
    )
    whisper_model_size: str = field(default_factory=lambda: _env_str("WHISPER_MODEL_SIZE", "large-v3"))
    whisper_device: str = field(default_factory=lambda: _env_str("WHISPER_DEVICE", "auto"))
    whisper_compute_type: str = field(default_factory=lambda: _env_str("WHISPER_COMPUTE_TYPE", "auto"))
    # Greedy decoding (beam_size=1) is ~2-3x faster than beam search on long (20+ min) videos.
    whisper_beam_size: int = field(default_factory=lambda: max(1, _env_int("WHISPER_BEAM_SIZE", 1)))
    hf_token: str = field(default_factory=lambda: _env_str("HF_TOKEN", ""))
    pyannote_model: str = field(
        default_factory=lambda: _env_str("PYANNOTE_MODEL", "pyannote/speaker-diarization-3.1")
    )
    ref_clip_min_sec: float = field(default_factory=lambda: _env_float("REF_CLIP_MIN_SEC", 6.0))
    ref_clip_max_sec: float = field(default_factory=lambda: _env_float("REF_CLIP_MAX_SEC", 15.0))
    ref_clip_target_sec: float = field(default_factory=lambda: _env_float("REF_CLIP_TARGET_SEC", 11.0))

    # Stage 3: Duration-Aware Chinese/English -> Khmer Translation
    translation_provider: str = field(
        default_factory=lambda: _env_str("TRANSLATION_PROVIDER", "gemini")
    )
    default_translation_tone: str = field(
        default_factory=lambda: _env_str("DEFAULT_TRANSLATION_TONE", "conversational")
    )
    gemini_api_key: str = field(default_factory=lambda: _env_str("GEMINI_API_KEY", ""))
    gemini_model: str = field(default_factory=lambda: _env_str("GEMINI_MODEL", "gemini-2.5-flash"))
    gemini_model: str = field(default_factory=lambda: _env_str("GEMINI_MODEL", "gemini-2.5-flash"))
    gemini_min_interval_sec: float = field(
        default_factory=lambda: max(0.0, _env_float("GEMINI_MIN_INTERVAL_SEC", 13.0))
    )
    openai_api_key: str = field(default_factory=lambda: _env_str("OPENAI_API_KEY", ""))
    openai_base_url: str = field(
        default_factory=lambda: _env_str("OPENAI_BASE_URL", "https://api.openai.com/v1")
    )
    openai_model: str = field(default_factory=lambda: _env_str("OPENAI_MODEL", "gpt-4o"))
    khmer_syllables_per_sec: float = field(
        default_factory=lambda: _env_float("KHMER_SYLLABLES_PER_SEC", 4.5)
    )
    # Long-video throughput tuning (300-400+ segments)
    translation_batch_size: int = field(
        default_factory=lambda: min(60, max(1, _env_int("TRANSLATION_BATCH_SIZE", 25)))
    )
    # Concurrent LLM requests; match Ollama's OLLAMA_NUM_PARALLEL or Gemini tier limits.
    translation_concurrency: int = field(
        default_factory=lambda: min(16, max(1, _env_int("TRANSLATION_CONCURRENCY", 4)))
    )
    # Only re-condense lines whose estimated Khmer duration exceeds this multiple of their slot.
    translation_refine_ratio: float = field(
        default_factory=lambda: max(1.0, _env_float("TRANSLATION_REFINE_RATIO", 1.40))
    )
    translation_timeout_sec: float = field(
        default_factory=lambda: max(30.0, _env_float("TRANSLATION_TIMEOUT_SEC", 300.0))
    )
    # Ollama-specific tuning: auto | true | false (auto = enabled when OPENAI_BASE_URL uses port 11434)
    ollama_native_api: str = field(default_factory=lambda: _env_str("OLLAMA_NATIVE_API", "auto").lower())
    ollama_num_ctx: int = field(default_factory=lambda: max(2048, _env_int("OLLAMA_NUM_CTX", 8192)))
    ollama_request_keep_alive: str = field(
        default_factory=lambda: _env_str("OLLAMA_REQUEST_KEEP_ALIVE", "5m")
    )
    ollama_unload_after_translation: bool = field(
        default_factory=lambda: _env_bool("OLLAMA_UNLOAD_AFTER_TRANSLATION", True)
    )

    # Stage 4: Multi-Style Khmer Voice Selection & Voice Cloning TTS
    default_tts_mode: str = field(default_factory=lambda: _env_str("DEFAULT_TTS_MODE", "local_voxcpm2"))
    voxcpm2_model_path: str = field(
        default_factory=lambda: _env_str("VOXCPM2_MODEL_PATH", "openbmb/VoxCPM2")
    )
    voxcpm2_device: str = field(default_factory=lambda: _env_str("VOXCPM2_DEVICE", "auto"))
    voxcpm2_cfg_value: float = field(default_factory=lambda: _env_float("VOXCPM2_CFG_VALUE", 2.0))
    voxcpm2_timesteps: int = field(default_factory=lambda: max(1, _env_int("VOXCPM2_TIMESTEPS", 8)))
    # auto | true | false (auto disables torch.compile on Windows when Triton is absent)
    voxcpm2_optimize: str = field(default_factory=lambda: _env_str("VOXCPM2_OPTIMIZE", "auto").lower())

    camb_api_key: str = field(default_factory=lambda: _env_str("CAMB_API_KEY", ""))
    camb_api_base_url: str = field(
        default_factory=lambda: _env_str("CAMB_API_BASE_URL", "https://client.camb.ai/apis")
    )
    camb_speech_model: str = field(
        default_factory=lambda: _env_str("CAMB_SPEECH_MODEL", "mars-8.1-pro-beta")
    )
    camb_language_code: str = field(default_factory=lambda: _env_str("CAMB_LANGUAGE_CODE", "km-kh"))
    camb_cleanup_voices: bool = field(default_factory=lambda: _env_bool("CAMB_CLEANUP_VOICES", False))

    elevenlabs_api_key: str = field(default_factory=lambda: _env_str("ELEVENLABS_API_KEY", ""))
    elevenlabs_model_id: str = field(
        default_factory=lambda: _env_str("ELEVENLABS_MODEL_ID", "eleven_v3")
    )

    # Stage 5: Timeline-Accurate Alignment, Ducking & Khmer Subtitle Burn-in
    atempo_min: float = field(default_factory=lambda: _env_float("ATEMPO_MIN", 0.85))
    atempo_max: float = field(default_factory=lambda: _env_float("ATEMPO_MAX", 1.25))
    bgm_base_volume: float = field(default_factory=lambda: _env_float("BGM_BASE_VOLUME", 0.92))
    bgm_duck_threshold: float = field(default_factory=lambda: _env_float("BGM_DUCK_THRESHOLD", 0.03))
    bgm_duck_ratio: float = field(default_factory=lambda: _env_float("BGM_DUCK_RATIO", 4.0))
    khmer_font_name: str = field(default_factory=lambda: _env_str("KHMER_FONT_NAME", "Noto Sans Khmer"))
    khmer_fonts_dir: str = field(
        default_factory=lambda: _env_str(
            "KHMER_FONTS_DIR",
            "" if os.name == "nt" else "/usr/share/fonts/truetype/noto",
        )
    )

    def ensure_dirs(self) -> None:
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.voice_presets_dir.mkdir(parents=True, exist_ok=True)


settings = Settings()
settings.ensure_dirs()