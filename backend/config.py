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


def _env_str_any(keys: tuple[str, ...], default: str) -> str:
    for key in keys:
        val = os.getenv(key)
        if val is not None and val.strip() != "":
            return val.strip()
    return default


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


TTSMode = Literal["local_voxcpm2", "cloud_camb", "cloud_elevenlabs", "edge_tts"]
TranslationProvider = Literal["external_srt"]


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
    stage2_use_video_ocr: bool = field(default_factory=lambda: _env_bool("STAGE2_USE_VIDEO_OCR", False))
    hf_token: str = field(default_factory=lambda: _env_str("HF_TOKEN", ""))
    pyannote_model: str = field(
        default_factory=lambda: _env_str("PYANNOTE_MODEL", "pyannote/speaker-diarization-3.1")
    )
    ref_clip_min_sec: float = field(default_factory=lambda: _env_float("REF_CLIP_MIN_SEC", 6.0))
    ref_clip_max_sec: float = field(default_factory=lambda: _env_float("REF_CLIP_MAX_SEC", 15.0))
    ref_clip_target_sec: float = field(default_factory=lambda: _env_float("REF_CLIP_TARGET_SEC", 11.0))

    # Stage 3: External .SRT Translation Workflow (No LLM API keys or local Ollama daemon)
    translation_provider: str = "external_srt"
    default_translation_tone: str = field(
        default_factory=lambda: _env_str("DEFAULT_TRANSLATION_TONE", "conversational")
    )
    khmer_syllables_per_sec: float = field(
        default_factory=lambda: _env_float("KHMER_SYLLABLES_PER_SEC", 4.5)
    )

    # Stage 4: Multi-Style Khmer Voice Selection & Voice Cloning TTS
    default_tts_mode: str = field(default_factory=lambda: _env_str("DEFAULT_TTS_MODE", "local_voxcpm2"))

    # Edge TTS (pip install edge-tts)
    # Khmer voices: km-KH-SreymomNeural (female), km-KH-PisethNeural (male)
    edge_tts_voice: str = field(
        default_factory=lambda: _env_str("EDGE_TTS_VOICE", "km-KH-SreymomNeural")
    )
    edge_tts_voice_male: str = field(
        default_factory=lambda: _env_str_any(
            ("EDGE_TTS_MALE_VOICE", "EDGE_TTS_VOICE_MALE"), "km-KH-PisethNeural"
        )
    )
    edge_tts_voice_female: str = field(
        default_factory=lambda: _env_str_any(
            ("EDGE_TTS_FEMALE_VOICE", "EDGE_TTS_VOICE_FEMALE"), "km-KH-SreymomNeural"
        )
    )
    # Format examples: rate "+10%" / "-10%", pitch "+0Hz" / "-5Hz", volume "+0%" / "-20%"
    edge_tts_rate: str = field(default_factory=lambda: _env_str("EDGE_TTS_RATE", "+0%"))
    edge_tts_pitch: str = field(default_factory=lambda: _env_str("EDGE_TTS_PITCH", "+0Hz"))
    edge_tts_volume: str = field(default_factory=lambda: _env_str("EDGE_TTS_VOLUME", "+0%"))
    edge_tts_concurrency: int = field(
        default_factory=lambda: min(16, max(1, _env_int("EDGE_TTS_CONCURRENCY", 6)))
    )
    edge_tts_adapt_character: bool = field(
        default_factory=lambda: _env_bool("EDGE_TTS_ADAPT_CHARACTER", True)
    )

    voxcpm2_model_path: str = field(
        default_factory=lambda: _env_str("VOXCPM2_MODEL_PATH", "openbmb/VoxCPM2")
    )
    voxcpm2_device: str = field(default_factory=lambda: _env_str("VOXCPM2_DEVICE", "auto"))
    voxcpm2_cfg_value: float = field(default_factory=lambda: _env_float("VOXCPM2_CFG_VALUE", 2.25))
    voxcpm2_timesteps: int = field(default_factory=lambda: max(1, _env_int("VOXCPM2_TIMESTEPS", 12)))
    # auto | true | false (auto disables torch.compile on Windows when Triton is absent)
    voxcpm2_optimize: str = field(default_factory=lambda: _env_str("VOXCPM2_OPTIMIZE", "auto").lower())
    # Dynamic max_len & hallucination duration guard settings
    voxcpm2_max_len_margin: float = field(
        default_factory=lambda: max(1.1, _env_float("VOXCPM2_MAX_LEN_MARGIN", 1.7))
    )
    voxcpm2_max_len_min_steps: int = field(
        default_factory=lambda: max(8, _env_int("VOXCPM2_MAX_LEN_MIN_STEPS", 16))
    )
    voxcpm2_duration_guard_ratio: float = field(
        default_factory=lambda: max(1.1, _env_float("VOXCPM2_DURATION_GUARD_RATIO", 1.8))
    )
    voxcpm2_fallback_to_edge_tts: bool = field(
        default_factory=lambda: _env_bool("VOXCPM2_FALLBACK_TO_EDGE_TTS", True)
    )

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
    atempo_max: float = field(default_factory=lambda: _env_float("ATEMPO_MAX", 1.16))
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