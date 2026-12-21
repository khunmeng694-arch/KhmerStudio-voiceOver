"""Stage 4: Multi-Style Khmer Voice Selection & Expressive Prosody-Controlled Voice Cloning Engine.

Supports:
- Flexible Voice Modes (per speaker or per segment):
  1. Original Character / Speaker Clone (`clone` / `clone:SPEAKER_XX`)
     - In VoxCPM2 mode, extracts each line's own clean vocal reference directly from `stems/vocals.wav`
       so every character in the video retains their own original timbre automatically.
  2. Series Character Voice Bank (`bank:<id>` from `assets/voice_bank/`)
  3. Built-in Khmer Voice Presets (`preset:<id>` from `assets/voice_presets/`)
  4. Custom Reference Voice (`custom:<id>` user-uploaded `.wav`/`.mp3`)
- Realistic Intonation & Prosody Control (`លើកដាក់សំឡេងតាមជាក់ស្ដែង`):
  - Emotion / Delivery Style (`Neutral`, `Happy`, `Serious`, `Excited`, `Sad`, `Whisper`, `Dramatic`)
  - Pitch (`-6` to `+6` semitones), Speaking Rate (`0.80x` to `1.30x`), Expressiveness (`0.0`–`1.0`), Gain (`-12` to `+12` dB)
- Pluggable TTS Engines:
  - Option C (`edge_tts`): Free Microsoft Edge neural Khmer voices (`km-KH-PisethNeural` / `km-KH-SreymomNeural`, no API key, 0 VRAM)
  - Option A (`local_voxcpm2`): Local GPU/CPU OpenBMB `VoxCPM2` at native 48kHz
  - Option B1 (`cloud_camb`): Cloud CAMB.AI MARS8 (`km-kh`)
  - Option B2 (`cloud_elevenlabs`): Cloud ElevenLabs Instant Voice Cloning + Multilingual v3
"""

from __future__ import annotations

import abc
import asyncio
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import gc
import hashlib
import importlib.util
import inspect
import json
import math
import os
import re
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

import httpx
import soundfile as sf

from backend.config import settings
from backend.models import (
    CustomVoiceProfile,
    EmotionEnum,
    SpeakerProfile,
    TTSModeEnum,
    TranscriptSegment,
    VoicePresetInfo,
    normalize_emotion,
)
from backend.pipeline.gpu_memory import (
    empty_cuda_cache,
    release_gpu_memory,
    unload_model_from_gpu,
)
from backend.utils.ffmpeg_utils import (
    _select_cleanest_speech_window,
    apply_prosody_dsp,
    condition_reference_voice_wav,
    condition_reference_voice_wav_sync,
    ensure_clean_mono_ref_wav_sync,
    trim_silence_and_normalize,
)
from backend.utils.khmer_nlp import (
    estimate_khmer_spoken_duration,
    sanitize_khmer_text_for_tts,
)
from backend.utils.logging_utils import get_logger

logger = get_logger("dubstudio.stage4_tts")

ProgressCallback = Callable[[float, str], Awaitable[None]]

# Empty the PyTorch CUDA cache every N synthesized lines during Stage 4.
_VOXCPM_CACHE_FLUSH_EVERY = 20

EMOTION_STYLE_INSTRUCTIONS: Dict[EmotionEnum, str] = {
    EmotionEnum.NEUTRAL: "",
    EmotionEnum.HAPPY: "happy, warm cheerful smiling conversational intonation",
    EmotionEnum.SERIOUS: "serious, composed authoritative firm tone",
    EmotionEnum.EXCITED: "excited, energetic enthusiastic lively delivery",
    EmotionEnum.SAD: "sad, gentle sorrowful emotional low-energy delivery",
    EmotionEnum.WHISPER: "soft hushed intimate whisper voice",
    EmotionEnum.DRAMATIC: "dramatic, intense expressive cinematic voice acting",
}


def _cfg_edge_male_voice() -> str:
    return (
        getattr(settings, "edge_tts_male_voice", None)
        or getattr(settings, "edge_tts_voice_male", None)
        or "km-KH-PisethNeural"
    )


def _cfg_edge_female_voice() -> str:
    return (
        getattr(settings, "edge_tts_female_voice", None)
        or getattr(settings, "edge_tts_voice_female", None)
        or "km-KH-SreymomNeural"
    )


def _cfg_edge_default_voice() -> str:
    return getattr(settings, "edge_tts_voice", None) or _cfg_edge_male_voice()


def _cfg_edge_rate() -> str:
    return getattr(settings, "edge_tts_rate", None) or "+0%"


def _cfg_edge_pitch() -> str:
    return getattr(settings, "edge_tts_pitch", None) or "+0Hz"


def _cfg_edge_volume() -> str:
    return getattr(settings, "edge_tts_volume", None) or "+0%"


def _cfg_edge_concurrency() -> int:
    return max(1, int(getattr(settings, "edge_tts_concurrency", 6) or 6))


def _cfg_edge_adapt_character() -> bool:
    return bool(getattr(settings, "edge_tts_adapt_character", True))


def _cfg_voxcpm_clone_per_line() -> bool:
    """When enabled (default), VoxCPM2 clones each line's own vocal clip from `stems/vocals.wav`."""
    cfg_val = getattr(settings, "voxcpm2_clone_per_line", None)
    if cfg_val is not None:
        return bool(cfg_val)
    raw = os.getenv("VOXCPM2_CLONE_PER_LINE", "true").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def _cfg_voxcpm_max_len_margin() -> float:
    cfg_val = getattr(settings, "voxcpm2_max_len_margin", None)
    if cfg_val is not None:
        return max(1.1, min(3.0, float(cfg_val)))
    try:
        return max(1.1, min(3.0, float(os.getenv("VOXCPM2_MAX_LEN_MARGIN", "1.7"))))
    except ValueError:
        return 1.7


def _cfg_voxcpm_max_len_min_steps() -> int:
    cfg_val = getattr(settings, "voxcpm2_max_len_min_steps", None)
    if cfg_val is not None:
        return max(8, int(cfg_val))
    try:
        return max(8, int(os.getenv("VOXCPM2_MAX_LEN_MIN_STEPS", "16")))
    except ValueError:
        return 16


def _cfg_voxcpm_duration_guard_ratio() -> float:
    cfg_val = getattr(settings, "voxcpm2_duration_guard_ratio", None)
    if cfg_val is not None:
        return max(1.1, float(cfg_val))
    try:
        return max(1.1, float(os.getenv("VOXCPM2_DURATION_GUARD_RATIO", "1.8")))
    except ValueError:
        return 1.8


def _cfg_voxcpm_fallback_to_edge_tts() -> bool:
    cfg_val = getattr(settings, "voxcpm2_fallback_to_edge_tts", None)
    if cfg_val is not None:
        return bool(cfg_val)
    raw = os.getenv("VOXCPM2_FALLBACK_TO_EDGE_TTS", "true").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def _parse_signed_int_suffix(raw: str, suffix: str) -> int:
    text = (raw or "").strip()
    if text.lower().endswith(suffix.lower()):
        text = text[: -len(suffix)]
    try:
        return int(round(float(text)))
    except ValueError:
        return 0


_EDGE_VOICE_BASE_F0: Dict[str, float] = {
    "male": 122.0,
    "female": 205.0,
}

# Character pitch (Hz) & speaking rate (%) offsets for built-in Khmer presets in Edge TTS mode.
_PRESET_EDGE_PROFILES: Dict[str, tuple[int, int]] = {
    "male_narrator": (-12, -5),
    "female_narrator": (-6, -3),
    "young_casual_male": (12, 4),
    "young_casual_female": (14, 5),
    "news_anchor": (-4, 2),
    "storyteller": (-8, -6),
    "energetic_promo": (10, 10),
}

# Neural prosody deltas (pitch_hz, rate_pct, volume_pct) scaled by expressiveness for Edge TTS.
_EMOTION_EDGE_PROSODY: Dict[EmotionEnum, tuple[int, int, int]] = {
    EmotionEnum.NEUTRAL: (0, 0, 0),
    EmotionEnum.HAPPY: (8, 6, 4),
    EmotionEnum.EXCITED: (14, 11, 8),
    EmotionEnum.SERIOUS: (-8, -5, 2),
    EmotionEnum.DRAMATIC: (-6, -6, 6),
    EmotionEnum.SAD: (-10, -10, -6),
    EmotionEnum.WHISPER: (-4, -8, -16),
}


@dataclass
class VocalCharacterProfile:
    median_f0_hz: Optional[float] = None
    f0_iqr_hz: float = 0.0
    rms: float = 0.0
    voiced_frames: int = 0


def _analyze_vocal_character_sync(
    audio: Any,
    sr: int,
    min_voiced_frames: int = 6,
) -> Optional[VocalCharacterProfile]:
    """Extract speaker/line fundamental pitch (F0) and RMS energy for character-adaptive Edge TTS."""
    import numpy as np

    if audio is None or sr <= 0:
        return None
    mono = np.mean(audio, axis=1) if getattr(audio, "ndim", 1) > 1 else audio
    clip = mono[: int(8.0 * sr)]
    if len(clip) < int(0.22 * sr):
        return None

    rms = float(np.sqrt(np.mean(np.square(clip)) + 1e-9))
    try:
        import librosa

        f0 = librosa.yin(clip.astype(np.float32, copy=False), fmin=65, fmax=420, sr=sr)
        voiced = f0[(f0 > 70.0) & (f0 < 400.0)]
    except Exception:
        return VocalCharacterProfile(median_f0_hz=None, rms=rms, voiced_frames=0)

    if len(voiced) < min_voiced_frames:
        return VocalCharacterProfile(median_f0_hz=None, rms=rms, voiced_frames=int(len(voiced)))

    return VocalCharacterProfile(
        median_f0_hz=round(float(np.median(voiced)), 2),
        f0_iqr_hz=round(float(np.percentile(voiced, 75) - np.percentile(voiced, 25)), 2),
        rms=rms,
        voiced_frames=int(len(voiced)),
    )


@dataclass
class ResolvedVoiceTarget:
    key: str                          # Unique cache key within job, e.g. "clone:SPEAKER_00", "preset:male_narrator", "custom:v1"
    mode: str                         # "clone" | "preset" | "custom" | "edge" | "bank"
    display_label: str
    ref_wav_path: Path
    gender: int = 1                   # 1=male/unspecified, 2=female (for CAMB.AI / Edge TTS)
    voxcpm_design_prompt: str = ""
    prompt_text: str = ""
    is_synthetic_preset_wav: bool = False
    is_explicit_voice: bool = False
    cloned_voice_ids: Optional[Dict[str, str]] = None
    auto_pitch_semitones: float = 0.0
    auto_speed: float = 1.0
    auto_style_hint: str = ""
    auto_cfg_offset: float = 0.0


def _load_raw_presets() -> List[Dict[str, Any]]:
    manifest_path = settings.voice_presets_dir / "presets.json"
    if not manifest_path.exists():
        return []
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        rows = data.get("presets", []) if isinstance(data, dict) else data
        return [r for r in rows if isinstance(r, dict) and r.get("id")]
    except Exception as exc:
        logger.warning("Failed to parse voice presets manifest %s: %s", manifest_path, exc)
        return []


def list_voice_presets() -> List[VoicePresetInfo]:
    """Return built-in Khmer voice presets configured in `assets/voice_presets/presets.json`."""
    out: List[VoicePresetInfo] = []
    for row in _load_raw_presets():
        pid = str(row["id"])
        audio_file = settings.voice_presets_dir / str(row.get("audio_file") or f"{pid}.wav")
        has_design_prompt = bool(str(row.get("voxcpm_design_prompt") or "").strip())
        if not audio_file.exists() and not has_design_prompt:
            continue
        out.append(
            VoicePresetInfo(
                id=pid,
                name=str(row.get("name") or pid),
                km_name=str(row.get("km_name") or ""),
                gender=str(row.get("gender") or "neutral"),
                category=str(row.get("category") or "General"),
                default_emotion=normalize_emotion(row.get("default_emotion")),
                description=str(row.get("description") or ""),
                duration_sec=float(row.get("duration_sec") or 7.5),
                preview_url=f"/api/voice-presets/{pid}/audio" if audio_file.exists() else "",
            )
        )
    return out


def get_voice_preset_record(preset_id: str) -> Optional[Dict[str, Any]]:
    for row in _load_raw_presets():
        if str(row.get("id")) == preset_id:
            wav_path = settings.voice_presets_dir / str(row.get("audio_file") or f"{preset_id}.wav")
            has_design_prompt = bool(str(row.get("voxcpm_design_prompt") or "").strip())
            if wav_path.exists():
                rec = dict(row)
                rec["wav_path"] = wav_path
                expected_sha = str(row.get("synthetic_sha256") or "").strip()
                if expected_sha:
                    actual_sha = hashlib.sha256(wav_path.read_bytes()).hexdigest()
                    rec["is_synthetic"] = actual_sha == expected_sha
                else:
                    rec["is_synthetic"] = False
                return rec
            if has_design_prompt:
                rec = dict(row)
                rec["wav_path"] = wav_path
                rec["is_synthetic"] = True
                return rec
    return None


def _load_job_preset_cloud_cache(job_dir: Path) -> Dict[str, Dict[str, str]]:
    cache_path = job_dir / "speakers" / "preset_cloud_voices.json"
    if not cache_path.exists():
        return {}
    try:
        return json.loads(cache_path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save_job_preset_cloud_cache(job_dir: Path, cache: Dict[str, Dict[str, str]]) -> None:
    cache_path = job_dir / "speakers" / "preset_cloud_voices.json"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(cache, indent=2), encoding="utf-8")


# ---- Series voice bank: folder-organized reference WAVs shared across jobs ----
DEFAULT_BANK_FOLDER_ID = "default"
DEFAULT_BANK_FOLDER_NAME = "General / Uncategorized"
VOICE_BANK_MATCH_THRESHOLD = float(os.getenv("VOICE_BANK_MATCH_THRESHOLD", "0.38") or 0.38)
_BANK_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_VALID_GENDERS = {"male", "female"}
_VALID_AGE_GROUPS = {"child", "youth", "adult", "elder"}
_VOICE_EMBEDDING_DIM = 38

_AGE_COMPAT_ADJUST: Dict[Tuple[str, str], float] = {
    ("child", "child"): 0.10,
    ("child", "youth"): -0.06,
    ("child", "adult"): -0.24,
    ("child", "elder"): -0.32,
    ("youth", "child"): -0.08,
    ("youth", "youth"): 0.08,
    ("youth", "adult"): -0.02,
    ("youth", "elder"): -0.24,
    ("adult", "child"): -0.24,
    ("adult", "youth"): -0.02,
    ("adult", "adult"): 0.08,
    ("adult", "elder"): -0.08,
    ("elder", "child"): -0.32,
    ("elder", "youth"): -0.24,
    ("elder", "adult"): -0.08,
    ("elder", "elder"): 0.12,
}


def _voice_bank_dir() -> Path:
    return settings.voice_presets_dir.parent / "voice_bank"


def _normalize_gender(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    cleaned = str(value).strip().lower()
    if not cleaned:
        return None
    if cleaned in {"m", "male", "man", "boy", "♂"}:
        return "male"
    if cleaned in {"f", "female", "woman", "girl", "♀"}:
        return "female"
    raise ValueError(f"Invalid gender '{value}'. Must be 'male' or 'female'.")


def _normalize_age_group(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    cleaned = str(value).strip().lower()
    if not cleaned:
        return None
    aliases = {
        "child": "child",
        "kid": "child",
        "kids": "child",
        "youth": "youth",
        "young": "youth",
        "teen": "youth",
        "adult": "adult",
        "middle": "adult",
        "elder": "elder",
        "old": "elder",
        "senior": "elder",
    }
    if cleaned in aliases:
        return aliases[cleaned]
    raise ValueError(f"Invalid age_group '{value}'. Must be one of: child, youth, adult, elder.")


def _validate_bank_id(raw_id: str, label: str = "id") -> str:
    cleaned = (raw_id or "").strip()
    if not _BANK_ID_RE.fullmatch(cleaned):
        raise ValueError(f"Invalid {label} '{raw_id}'.")
    return cleaned


def _slugify_folder_id(name: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", (name or "").strip().lower()).strip("_-")
    if not slug or slug == DEFAULT_BANK_FOLDER_ID:
        digest = hashlib.sha1((name or "").strip().casefold().encode("utf-8")).hexdigest()[:10]
        return f"series_{digest}"
    return slug[:48]


def _analyze_voice_traits_sync(audio: Any, sr: int) -> Optional[Dict[str, Any]]:
    """Extract normalized acoustic speaker embedding, Gender (male/female), and Age Group (child/youth/adult/elder)."""
    import librosa
    import numpy as np

    if audio is None or sr <= 0:
        return None

    arr = np.asarray(audio, dtype=np.float32)
    if arr.size == 0:
        return None
    mono = np.mean(arr, axis=1) if arr.ndim > 1 else arr
    mono = np.nan_to_num(mono, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)
    if mono.size < int(0.18 * sr):
        return None

    target_sr = 16000
    if int(sr) != target_sr:
        try:
            y = librosa.resample(mono, orig_sr=int(sr), target_sr=target_sr)
        except Exception:
            return None
    else:
        y = mono

    # Cap raw input before silence trim to keep latency low on long files
    if y.size > target_sr * 25:
        y = y[: target_sr * 25]

    try:
        y_trimmed, _ = librosa.effects.trim(y, top_db=28)
        if y_trimmed.size >= int(0.20 * target_sr):
            y = y_trimmed
    except Exception:
        pass

    if y.size > target_sr * 10:
        y = y[: target_sr * 10]

    if y.size < int(0.20 * target_sr):
        return None

    rms = float(np.sqrt(np.mean(np.square(y)) + 1e-12))
    if rms < 1e-4:
        return None

    # Normalize amplitude for scale-invariant MFCC / spectral features
    y = y / max(rms * 3.0, float(np.max(np.abs(y))) + 1e-6)

    n_fft = 512
    hop_length = 160

    try:
        mfcc_all = librosa.feature.mfcc(
            y=y, sr=target_sr, n_mfcc=14, n_fft=n_fft, hop_length=hop_length
        )
        mfcc = mfcc_all[1:14, :]  # MFCC 1..13
        mfcc_mean = np.mean(mfcc, axis=1).astype(np.float32)
        mfcc_std = np.std(mfcc, axis=1).astype(np.float32)

        if mfcc.shape[1] >= 9:
            delta_mfcc = librosa.feature.delta(mfcc)
            delta_energy = float(np.mean(np.abs(delta_mfcc)))
        elif mfcc.shape[1] >= 2:
            delta_energy = float(np.mean(np.abs(np.diff(mfcc, axis=1))))
        else:
            delta_energy = 0.0

        S = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop_length)) + 1e-9
        power = np.square(S)
        freqs = librosa.fft_frequencies(sr=target_sr, n_fft=n_fft)

        centroid = float(np.mean(librosa.feature.spectral_centroid(S=S, sr=target_sr)))
        bandwidth = float(np.mean(librosa.feature.spectral_bandwidth(S=S, sr=target_sr)))
        rolloff = float(np.mean(librosa.feature.spectral_rolloff(S=S, sr=target_sr, roll_percent=0.85)))

        total_power = float(np.sum(power)) + 1e-12
        low_mask = (freqs >= 80.0) & (freqs < 350.0)
        mid_mask = (freqs >= 350.0) & (freqs < 1400.0)
        bright_mask = (freqs >= 1400.0) & (freqs < 3500.0)
        high_mask = (freqs >= 3500.0) & (freqs <= 7800.0)

        low_ratio = float(np.sum(power[low_mask, :]) / total_power)
        mid_ratio = float(np.sum(power[mid_mask, :]) / total_power)
        bright_ratio = float(np.sum(power[bright_mask, :]) / total_power)
        high_ratio = float(np.sum(power[high_mask, :]) / total_power)

        # Fundamental frequency (F0) & frame-to-frame pitch jitter
        f0_series = librosa.yin(
            y, fmin=60.0, fmax=520.0, sr=target_sr, frame_length=1024, hop_length=hop_length
        )
        frame_rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=hop_length)[0]
        n_align = min(len(f0_series), len(frame_rms))
        f0_series = f0_series[:n_align]
        frame_rms = frame_rms[:n_align]
        rms_med = float(np.median(frame_rms)) if n_align > 0 else 0.0
        voiced_mask = (f0_series >= 65.0) & (f0_series <= 500.0) & (frame_rms >= max(1e-4, rms_med * 0.25))
        voiced_f0 = f0_series[voiced_mask]

        median_f0: Optional[float] = None
        jitter = 0.018
        if voiced_f0.size >= 5:
            median_f0 = float(np.median(voiced_f0))
            if voiced_f0.size >= 6:
                rel_steps = np.abs(np.diff(voiced_f0)) / np.maximum(voiced_f0[:-1], 50.0)
                # Ignore octave jumps when measuring micro-jitter
                clean_steps = rel_steps[rel_steps < 0.25]
                if clean_steps.size >= 3:
                    jitter = float(np.clip(np.mean(clean_steps), 0.0, 0.25))

        # True autocorrelation Harmonic-to-Noise Ratio (Boersma HNR) over voiced frames
        hnr_db = 9.0
        try:
            win_len = 640  # 40ms at 16kHz
            hann = np.hanning(win_len).astype(np.float32)
            voiced_indices = np.flatnonzero(voiced_mask)
            if voiced_indices.size > 0:
                # Sample up to 48 voiced frames evenly for speed
                if voiced_indices.size > 48:
                    pick = np.linspace(0, voiced_indices.size - 1, 48).astype(int)
                    voiced_indices = voiced_indices[pick]
                r_peaks: List[float] = []
                for idx in voiced_indices:
                    center = int(idx) * hop_length
                    s_pos = max(0, center - win_len // 2)
                    e_pos = s_pos + win_len
                    if e_pos > y.size:
                        continue
                    frame = (y[s_pos:e_pos] - float(np.mean(y[s_pos:e_pos]))) * hann
                    spec = np.fft.rfft(frame, n=win_len * 2)
                    ac = np.fft.irfft(spec * np.conj(spec), n=win_len * 2)[:win_len]
                    r0 = float(ac[0])
                    if r0 <= 1e-9:
                        continue
                    lag = int(round(target_sr / max(65.0, float(f0_series[idx]))))
                    lo = max(20, lag - 4)
                    hi = min(win_len - 1, lag + 5)
                    if hi <= lo:
                        continue
                    # Compensate slightly for Hann window taper at lag
                    r_norm = float(np.max(ac[lo:hi]) / r0)
                    r_norm = float(np.clip(r_norm, 0.01, 0.995))
                    r_peaks.append(r_norm)
                if r_peaks:
                    r_med = float(np.median(r_peaks))
                    hnr_db = float(np.clip(10.0 * np.log10(r_med / max(1e-4, 1.0 - r_med)), -10.0, 26.0))
        except Exception:
            hnr_db = 9.0

        log_f0 = float(np.log2(max(65.0, median_f0 or 150.0) / 150.0))

        # Construct L2-normalized 38-dim acoustic embedding
        emb = np.concatenate(
            [
                mfcc_mean / 30.0,
                mfcc_std / 20.0,
                np.array(
                    [
                        centroid / 2500.0,
                        bandwidth / 2000.0,
                        rolloff / 4500.0,
                        low_ratio * 2.0,
                        mid_ratio * 2.0,
                        bright_ratio * 2.5,
                        high_ratio * 2.5,
                        float(np.clip(hnr_db / 20.0, -1.5, 1.5)),
                        float(np.clip(jitter * 20.0, 0.0, 2.0)),
                        float(np.clip(delta_energy / 10.0, 0.0, 2.0)),
                        log_f0 * 2.5,
                        log_f0 * 2.5,
                    ],
                    dtype=np.float32,
                ),
            ]
        ).astype(np.float32)
        norm = float(np.linalg.norm(emb))
        if norm > 1e-9:
            emb = emb / norm

        # ---- Gender estimation (F0 + vocal-tract formant brightness) ----
        formant_idx = float(
            np.clip(((centroid - 1650.0) / 750.0) + (bright_ratio - low_ratio) * 0.9, -1.2, 1.2)
        )
        if median_f0 is not None:
            pitch_logit = float(np.clip((median_f0 - 168.0) / 30.0, -3.0, 3.0))
            fem_logit = 0.85 * pitch_logit + 0.15 * formant_idx
            gender_conf = float(1.0 / (1.0 + np.exp(-2.2 * abs(fem_logit))))
        else:
            fem_logit = 0.60 * formant_idx
            gender_conf = float(min(0.54, 1.0 / (1.0 + np.exp(-1.5 * abs(fem_logit)))))
        gender = "female" if fem_logit >= 0.0 else "male"

        # ---- Age Group estimation (F0, brightness, chest-band ratio, jitter, HNR raspiness) ----
        f0_val = median_f0 if median_f0 is not None else (210.0 if gender == "female" else 125.0)

        # Child score: very high F0 + bright vocal tract + minimal chest resonance
        child_score = 0.0
        if f0_val >= 280.0:
            child_score += 2.2 + min(1.5, (f0_val - 280.0) / 55.0)
        elif f0_val >= 255.0:
            child_score += 0.9 + (f0_val - 255.0) / 30.0
        else:
            child_score -= 1.8
        if centroid >= 1950.0:
            child_score += 0.7
        if low_ratio < 0.25:
            child_score += 0.4
        elif low_ratio > 0.38:
            child_score -= 0.8

        # Elder score: raspiness (low HNR), elevated pitch jitter, deeper/darker resonance
        elder_score = 0.0
        if hnr_db < 3.5:
            elder_score += 2.0
        elif hnr_db < 6.5:
            elder_score += 1.25
        elif hnr_db < 8.5:
            elder_score += 0.45
        elif hnr_db > 13.0:
            elder_score -= 0.7

        if jitter > 0.042:
            elder_score += 1.6
        elif jitter > 0.024:
            elder_score += 0.95
        elif jitter < 0.012:
            elder_score -= 0.5

        if (gender == "male" and f0_val < 110.0) or (gender == "female" and f0_val < 180.0):
            elder_score += 0.75
        if centroid < 1400.0:
            elder_score += 0.45
        if low_ratio > 0.38:
            elder_score += 0.40

        # Youth vs Adult scores (gender-relative pitch + brightness + chest band + clean voice)
        if gender == "male":
            youth_score = (
                1.1
                + float(np.clip((f0_val - 126.0) / 28.0, -1.2, 1.4))
                + float(np.clip((centroid - 1450.0) / 550.0, -0.8, 1.0))
                - max(0.0, (low_ratio - 0.32) * 2.2)
            )
            adult_score = (
                1.20
                - abs(f0_val - 120.0) / 48.0
                + float(np.clip((low_ratio - 0.20) * 1.4, -0.5, 0.55))
                + (0.45 if hnr_db >= 7.5 and jitter <= 0.028 else -0.45)
            )
        else:
            youth_score = (
                1.15
                + float(np.clip((f0_val - 208.0) / 35.0, -1.2, 1.4))
                + float(np.clip((centroid - 1750.0) / 600.0, -0.8, 1.0))
                - max(0.0, (low_ratio - 0.26) * 2.2)
            )
            adult_score = (
                1.18
                - abs(f0_val - 196.0) / 45.0
                + float(np.clip((low_ratio - 0.16) * 1.4, -0.5, 0.55))
                + (0.45 if hnr_db >= 7.5 and jitter <= 0.028 else -0.45)
            )

        if jitter > 0.032:
            youth_score -= 0.7
        if hnr_db < 6.0:
            youth_score -= 0.6

        age_scores = {
            "child": child_score,
            "youth": youth_score,
            "adult": adult_score,
            "elder": elder_score,
        }
        sorted_ages = sorted(age_scores.items(), key=lambda kv: kv[1], reverse=True)
        age_group = sorted_ages[0][0]
        margin = max(0.0, sorted_ages[0][1] - sorted_ages[1][1])
        age_conf = float(np.clip(0.45 + 0.45 * (1.0 - np.exp(-margin * 1.1)), 0.35, 0.95))

        f0_med_rounded = round(median_f0, 2) if median_f0 is not None else None
        centroid_rounded = round(centroid, 1)
        return {
            "embedding": emb,
            "gender": gender,
            "gender_confidence": round(gender_conf, 3),
            "age_group": age_group,
            "age_confidence": round(age_conf, 3),
            "f0_median_hz": f0_med_rounded,
            "median_f0_hz": f0_med_rounded,
            "centroid_hz": centroid_rounded,
            "spectral_centroid_hz": centroid_rounded,
            "hnr_db": round(hnr_db, 2),
            "jitter": round(jitter, 4),
            "low_band_ratio": round(low_ratio, 4),
        }
    except Exception as exc:
        logger.debug("Voice trait analysis skipped: %s", exc)
        return None


def _analyze_voice_traits_from_wav_sync(wav_path: Path) -> Optional[Dict[str, Any]]:
    if not wav_path or not wav_path.is_file():
        return None
    try:
        audio, sr = sf.read(str(wav_path), dtype="float32")
        return _analyze_voice_traits_sync(audio, int(sr))
    except Exception as exc:
        logger.debug("Failed reading WAV for voice traits (%s): %s", wav_path, exc)
        return None


_PROMPT_TEXT_SUPPORTED_LANGS = {"zh", "en", "ja", "ko"}
_PROMPT_TEXT_MIN_LANG_PROB = 0.75
_PROMPT_TEXT_MIN_NON_PUNCT_CHARS = 6
_NON_PUNCT_CHAR_RE = re.compile(r"[^\W_]")


def _load_whisper_model_local_first(
    whisper_cls: Any,
    model_size: str,
    device: str,
    compute_type: str,
) -> Any:
    """Load Faster-Whisper from local HuggingFace cache (`local_files_only=True`) first,
    falling back to network download only on a cache miss."""
    try:
        return whisper_cls(
            model_size,
            device=device,
            compute_type=compute_type,
            local_files_only=True,
        )
    except Exception as local_exc:
        exc_name = type(local_exc).__name__.lower()
        exc_msg = str(local_exc).lower()
        is_device_err = any(
            k in exc_msg
            for k in (
                "cuda",
                "cudnn",
                "cublas",
                "compute type",
                "compute_type",
                "out of memory",
                "unsupported device",
            )
        )
        is_cache_miss = (not is_device_err) and (
            "localentrynotfound" in exc_name
            or isinstance(local_exc, (FileNotFoundError, OSError, ValueError))
            or "local_files_only" in exc_msg
            or "cannot find" in exc_msg
            or "not found" in exc_msg
        )
        if not is_cache_miss:
            raise
        logger.info(
            "Whisper model '%s' not found in local cache (%s); falling back to network download.",
            model_size,
            local_exc,
        )
        return whisper_cls(
            model_size,
            device=device,
            compute_type=compute_type,
            local_files_only=False,
        )


def transcribe_reference_prompt_text_sync(wav_path: Path) -> str:
    """Transcribe a conditioned reference voice WAV (`ref.wav`) into `prompt_text` for VoxCPM2.

    Uses Faster-Whisper from local cache first (`local_files_only=True`, falling back to network only
    on cache miss) and immediately unloads the model to keep GPU VRAM free for VoxCPM2.
    Only returns a non-empty `prompt_text` when language probability >= 0.75, detected language is
    in `{"zh", "en", "ja", "ko"}`, and the transcript passes hallucination checks with >= 6
    non-punctuation characters; otherwise returns `""` so VoxCPM2 uses prompt-free timbre cloning
    (`reference_wav_path` when supported).
    """
    if not wav_path or not wav_path.is_file() or wav_path.stat().st_size <= 44:
        return ""
    if importlib.util.find_spec("faster_whisper") is None:
        logger.debug("faster-whisper not installed; skipping automatic prompt_text extraction for %s.", wav_path)
        return ""

    model = None
    segs_iter = None
    try:
        try:
            from backend.pipeline.asr_diarization import (
                _preload_pip_nvidia_libs,
                _resolve_whisper_runtime,
            )

            _preload_pip_nvidia_libs()
            device, compute_type = _resolve_whisper_runtime()
        except Exception:
            device, compute_type = "cpu", "int8"

        from faster_whisper import WhisperModel

        model_size = str(getattr(settings, "whisper_model_size", "medium") or "medium").strip()
        try:
            model = _load_whisper_model_local_first(WhisperModel, model_size, device, compute_type)
        except Exception as exc:
            if device != "cpu":
                logger.debug(
                    "Whisper prompt_text load on %s failed (%s); falling back to CPU int8.",
                    device,
                    exc,
                )
                model = _load_whisper_model_local_first(WhisperModel, model_size, "cpu", "int8")
            else:
                raise

        sig = inspect.signature(model.transcribe)
        supported_params = set(sig.parameters.keys())
        accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())

        def _supports(name: str) -> bool:
            return accepts_var_kw or name in supported_params

        tx_kwargs: Dict[str, Any] = {
            "language": None,
            "beam_size": 2,
            "vad_filter": False,
            "condition_on_previous_text": False,
        }
        if _supports("no_speech_threshold"):
            tx_kwargs["no_speech_threshold"] = 0.58
        if _supports("log_prob_threshold"):
            tx_kwargs["log_prob_threshold"] = -0.85
        if _supports("compression_ratio_threshold"):
            tx_kwargs["compression_ratio_threshold"] = 2.0
        if _supports("repetition_penalty"):
            tx_kwargs["repetition_penalty"] = 1.15

        try:
            from backend.pipeline.asr_diarization import (
                _is_nonverbal_filler_or_tag,
                _is_whisper_hallucination,
            )
        except Exception:
            _is_whisper_hallucination = lambda _t: False  # noqa: E731
            _is_nonverbal_filler_or_tag = lambda _t: False  # noqa: E731

        segs_iter, info = model.transcribe(str(wav_path), **tx_kwargs)
        detected_lang = (getattr(info, "language", None) or "").strip().lower()
        raw_prob = getattr(info, "language_probability", None)
        try:
            lang_prob = float(raw_prob) if raw_prob is not None else 0.0
        except (TypeError, ValueError):
            lang_prob = 0.0

        if lang_prob < _PROMPT_TEXT_MIN_LANG_PROB or detected_lang not in _PROMPT_TEXT_SUPPORTED_LANGS:
            logger.info(
                "Skipping VoxCPM2 prompt_text for %s: low confidence or unsupported language "
                "(lang=%s, prob=%.2f, min_prob=%.2f, supported=%s); leaving prompt_text empty for prompt-free cloning.",
                wav_path.name,
                detected_lang or "unknown",
                lang_prob,
                _PROMPT_TEXT_MIN_LANG_PROB,
                sorted(_PROMPT_TEXT_SUPPORTED_LANGS),
            )
            return ""

        pieces: List[str] = []
        for s in segs_iter:
            txt = (getattr(s, "text", None) or "").strip()
            if txt and not _is_whisper_hallucination(txt) and not _is_nonverbal_filler_or_tag(txt):
                pieces.append(txt)
        joined = " ".join(" ".join(pieces).split()).strip()
        non_punct_chars = len(_NON_PUNCT_CHAR_RE.findall(joined))

        if (
            not joined
            or _is_whisper_hallucination(joined)
            or _is_nonverbal_filler_or_tag(joined)
            or non_punct_chars < _PROMPT_TEXT_MIN_NON_PUNCT_CHARS
        ):
            logger.info(
                "Skipping VoxCPM2 prompt_text for %s: transcript failed hallucination or length check "
                "(lang=%s, prob=%.2f, non_punct_chars=%d < %d); leaving prompt_text empty.",
                wav_path.name,
                detected_lang,
                lang_prob,
                non_punct_chars,
                _PROMPT_TEXT_MIN_NON_PUNCT_CHARS,
            )
            return ""

        logger.info(
            "Extracted VoxCPM2 prompt_text from %s (lang=%s, prob=%.2f, chars=%d, non_punct=%d).",
            wav_path.name,
            detected_lang,
            lang_prob,
            len(joined),
            non_punct_chars,
        )
        return joined
    except Exception as exc:
        logger.warning("Reference prompt_text transcription skipped for %s (%s); using clean fallback.", wav_path, exc)
        return ""
    finally:
        if segs_iter is not None:
            close_fn = getattr(segs_iter, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass
            segs_iter = None
        if model is not None:
            try:
                unload_model_from_gpu(model, stage="prompt_text Whisper")
            except Exception:
                pass
            model = None
            release_gpu_memory("prompt_text Whisper")


def _ensure_custom_voice_conditioned_and_transcribed_sync(
    c_prof: CustomVoiceProfile,
    wav_path: Path,
    ensure_prompt_text: bool = False,
) -> str:
    """Lazily verify/condition a job-local Custom Voice WAV (`-42dB`, `5–10s`, `-18 LUFS`, mono PCM_16) and read `prompt_text`."""
    sidecar = (
        wav_path.with_name("voice.json")
        if wav_path.name.lower() == "ref.wav"
        else wav_path.with_suffix(".voice.json")
    )
    meta: Dict[str, Any] = {}
    if sidecar.is_file():
        try:
            loaded = json.loads(sidecar.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                meta = loaded
        except Exception:
            meta = {}

    changed = False
    if not wav_path.is_file() or wav_path.stat().st_size <= 44:
        raise FileNotFoundError(f"Custom voice reference audio missing or empty: {wav_path}")

    if not meta.get("ref_conditioned"):
        dur = condition_reference_voice_wav_sync(
            input_audio_path=wav_path,
            output_wav=wav_path,
            sample_rate=44100,
            silence_threshold_db=-42.0,
            min_window_sec=5.0,
            max_window_sec=10.0,
            target_lufs=-18.0,
        )
        c_prof.duration_sec = round(float(dur), 3)
        meta["duration_sec"] = c_prof.duration_sec
        meta["ref_conditioned"] = True
        changed = True
    else:
        _, converted = ensure_clean_mono_ref_wav_sync(
            wav_path,
            output_wav=wav_path,
            sample_rate=44100,
            silence_threshold_db=-42.0,
            min_window_sec=5.0,
            max_window_sec=10.0,
            target_lufs=-18.0,
        )
        if converted:
            try:
                c_prof.duration_sec = round(float(sf.info(str(wav_path)).duration), 3)
                meta["duration_sec"] = c_prof.duration_sec
            except Exception:
                pass
            changed = True

    prompt_text = str(c_prof.prompt_text or meta.get("prompt_text") or "").strip()
    if ensure_prompt_text and not prompt_text and wav_path.is_file() and not meta.get("prompt_text_attempted"):
        prompt_text = transcribe_reference_prompt_text_sync(wav_path)
        meta["prompt_text"] = prompt_text
        meta["prompt_text_attempted"] = True
        changed = True
    elif prompt_text and meta.get("prompt_text") != prompt_text:
        meta["prompt_text"] = prompt_text
        meta["prompt_text_attempted"] = True
        changed = True

    if prompt_text and c_prof.prompt_text != prompt_text:
        c_prof.prompt_text = prompt_text

    if changed and sidecar.parent.is_dir():
        try:
            sidecar.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception as exc:
            logger.debug("Could not persist custom voice metadata at %s: %s", sidecar, exc)

    return prompt_text


def _get_or_build_bank_voice_profile(
    v_dir: Path,
    meta: Optional[Dict[str, Any]] = None,
    ensure_conditioned: bool = False,
    ensure_prompt_text: bool = False,
) -> Tuple[Dict[str, Any], Optional[Any]]:
    """Lazily condition `ref.wav`, transcribe `prompt_text`, and compute/persist `embedding.npy` & acoustic traits."""
    import numpy as np

    vjson = v_dir / "voice.json"
    if meta is None:
        if vjson.is_file():
            try:
                meta = json.loads(vjson.read_text(encoding="utf-8"))
            except Exception:
                meta = {}
        else:
            meta = {}

    ref_wav = v_dir / "ref.wav"
    emb_path = v_dir / "embedding.npy"
    emb: Optional[Any] = None
    changed = False
    reconditioned = False

    if ensure_conditioned and ref_wav.is_file() and ref_wav.stat().st_size > 44:
        if not meta.get("ref_conditioned"):
            cond_dur = condition_reference_voice_wav_sync(
                input_audio_path=ref_wav,
                output_wav=ref_wav,
                sample_rate=44100,
                silence_threshold_db=-42.0,
                min_window_sec=5.0,
                max_window_sec=10.0,
                target_lufs=-18.0,
            )
            meta["duration_sec"] = round(float(cond_dur), 2)
            meta["ref_conditioned"] = True
            reconditioned = True
            changed = True
            logger.info(
                "Lazily conditioned Voice Bank ref.wav at %s (%.2fs, -18 LUFS, 44.1kHz mono).",
                v_dir.name,
                cond_dur,
            )
        else:
            _, converted = ensure_clean_mono_ref_wav_sync(
                ref_wav,
                output_wav=ref_wav,
                sample_rate=44100,
                silence_threshold_db=-42.0,
                min_window_sec=5.0,
                max_window_sec=10.0,
                target_lufs=-18.0,
            )
            if converted:
                meta["duration_sec"] = round(float(sf.info(str(ref_wav)).duration), 2)
                reconditioned = True
                changed = True

    if emb_path.is_file() and not reconditioned:
        try:
            loaded = np.load(str(emb_path))
            if (
                isinstance(loaded, np.ndarray)
                and loaded.ndim == 1
                and loaded.shape[0] == _VOICE_EMBEDDING_DIM
                and np.all(np.isfinite(loaded))
            ):
                emb = loaded.astype(np.float32, copy=False)
        except Exception:
            emb = None

    if "f0_median_hz" not in meta and meta.get("median_f0_hz") is not None:
        meta["f0_median_hz"] = meta["median_f0_hz"]
        changed = True
    if "median_f0_hz" not in meta and meta.get("f0_median_hz") is not None:
        meta["median_f0_hz"] = meta["f0_median_hz"]
        changed = True
    if "centroid_hz" not in meta and meta.get("spectral_centroid_hz") is not None:
        meta["centroid_hz"] = meta["spectral_centroid_hz"]
        changed = True
    if "spectral_centroid_hz" not in meta and meta.get("centroid_hz") is not None:
        meta["spectral_centroid_hz"] = meta["centroid_hz"]
        changed = True

    needs_traits = ref_wav.is_file() and (
        reconditioned
        or emb is None
        or meta.get("gender") not in _VALID_GENDERS
        or meta.get("age_group") not in _VALID_AGE_GROUPS
        or not meta.get("duration_sec")
        or "f0_median_hz" not in meta
        or "centroid_hz" not in meta
    )

    if needs_traits:
        if not meta.get("duration_sec") or reconditioned:
            try:
                meta["duration_sec"] = round(float(sf.info(str(ref_wav)).duration), 2)
                changed = True
            except Exception:
                pass

        traits = _analyze_voice_traits_from_wav_sync(ref_wav)
        if traits is not None:
            emb = traits["embedding"]
            try:
                np.save(str(emb_path), emb)
            except Exception as exc:
                logger.debug("Could not cache embedding.npy at %s: %s", emb_path, exc)

            if meta.get("gender") not in _VALID_GENDERS:
                meta["gender"] = traits["gender"]
                meta["gender_confidence"] = traits["gender_confidence"]
                changed = True
            if meta.get("age_group") not in _VALID_AGE_GROUPS:
                meta["age_group"] = traits["age_group"]
                meta["age_confidence"] = traits["age_confidence"]
                changed = True
            if reconditioned or "f0_median_hz" not in meta or meta.get("f0_median_hz") is None:
                f0_val = traits.get("f0_median_hz")
                meta["f0_median_hz"] = f0_val
                meta["median_f0_hz"] = f0_val
                changed = True
            if reconditioned or "centroid_hz" not in meta or meta.get("centroid_hz") is None:
                cent_val = traits.get("centroid_hz")
                meta["centroid_hz"] = cent_val
                meta["spectral_centroid_hz"] = cent_val
                changed = True

    existing_prompt = str(meta.get("prompt_text") or "").strip()
    needs_prompt_text = (
        ensure_prompt_text
        and ref_wav.is_file()
        and ref_wav.stat().st_size > 44
        and (
            reconditioned
            or (not existing_prompt and not meta.get("prompt_text_attempted"))
        )
    )
    if needs_prompt_text:
        extracted_prompt = transcribe_reference_prompt_text_sync(ref_wav)
        meta["prompt_text"] = extracted_prompt
        meta["prompt_text_attempted"] = True
        changed = True

    if changed and vjson.parent.is_dir():
        try:
            vjson.write_text(
                json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        except Exception as exc:
            logger.debug("Could not persist enriched voice.json at %s: %s", v_dir, exc)

    return meta, emb


def _ensure_bank_voice_traits_sync(
    v_dir: Path,
    meta: Dict[str, Any],
) -> Tuple[Dict[str, Any], Optional[Any]]:
    """Backwards-compatible alias for `_get_or_build_bank_voice_profile`."""
    return _get_or_build_bank_voice_profile(v_dir, meta)


def _folder_name_map() -> Dict[str, str]:
    root = _voice_bank_dir()
    mapping: Dict[str, str] = {DEFAULT_BANK_FOLDER_ID: DEFAULT_BANK_FOLDER_NAME}
    if not root.exists():
        return mapping
    for fjson in sorted(root.glob("*/folder.json")):
        try:
            data = json.loads(fjson.read_text(encoding="utf-8"))
            fid = str(data.get("id") or fjson.parent.name).strip()
            fname = str(data.get("name") or fid).strip()
            if fid and fid != DEFAULT_BANK_FOLDER_ID:
                mapping[fid] = fname
        except Exception:
            continue
    return mapping


def _iter_bank_voice_entries(folder_id: Optional[str] = None) -> List[Tuple[str, str, Path, Dict[str, Any]]]:
    """Yield `(folder_id, voice_id, voice_dir, raw_meta)` across custom folders and legacy flat voices."""
    root = _voice_bank_dir()
    if not root.exists():
        return []

    target_fid = (folder_id or "").strip() or None
    entries: List[Tuple[str, str, Path, Dict[str, Any]]] = []
    seen: set[Tuple[str, str]] = set()

    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue

        # Custom folder (`<folder_id>/folder.json`) or dedicated `default/` folder
        if (child / "folder.json").is_file() or child.name == DEFAULT_BANK_FOLDER_ID:
            fid = DEFAULT_BANK_FOLDER_ID if child.name == DEFAULT_BANK_FOLDER_ID else child.name
            if target_fid is not None and fid != target_fid:
                continue
            for v_dir in sorted(child.iterdir()):
                vjson = v_dir / "voice.json"
                if not v_dir.is_dir() or not vjson.is_file():
                    continue
                try:
                    meta = json.loads(vjson.read_text(encoding="utf-8"))
                    vid = str(meta.get("id") or v_dir.name).strip()
                    if not vid or (fid, vid) in seen:
                        continue
                    seen.add((fid, vid))
                    entries.append((fid, vid, v_dir, meta))
                except Exception as exc:
                    logger.warning("Skipping corrupt bank voice %s: %s", vjson, exc)
        # Legacy flat voice (`assets/voice_bank/<voice_id>/voice.json`) -> grouped under `default`
        elif (child / "voice.json").is_file():
            fid = DEFAULT_BANK_FOLDER_ID
            if target_fid is not None and fid != target_fid:
                continue
            vjson = child / "voice.json"
            try:
                meta = json.loads(vjson.read_text(encoding="utf-8"))
                vid = str(meta.get("id") or child.name).strip()
                if not vid or (fid, vid) in seen:
                    continue
                seen.add((fid, vid))
                entries.append((fid, vid, child, meta))
            except Exception as exc:
                logger.warning("Skipping corrupt legacy bank voice %s: %s", vjson, exc)

    return entries


def _format_bank_voice_record(
    fid: str,
    vid: str,
    v_dir: Path,
    meta: Dict[str, Any],
    folder_names: Dict[str, str],
) -> Dict[str, Any]:
    ref_wav = v_dir / "ref.wav"
    has_audio = ref_wav.is_file() and ref_wav.stat().st_size > 44
    bank_key = f"bank:{fid}:{vid}"
    return {
        "id": vid,
        "name": str(meta.get("name") or vid),
        "folder_id": fid,
        "folder_name": folder_names.get(fid, fid),
        "bank_key": bank_key,
        "design_prompt": str(meta.get("design_prompt") or ""),
        "prompt_text": str(meta.get("prompt_text") or ""),
        "gender": meta.get("gender") if meta.get("gender") in _VALID_GENDERS else None,
        "age_group": meta.get("age_group") if meta.get("age_group") in _VALID_AGE_GROUPS else None,
        "gender_confidence": meta.get("gender_confidence"),
        "age_confidence": meta.get("age_confidence"),
        "f0_median_hz": meta.get("f0_median_hz") if meta.get("f0_median_hz") is not None else meta.get("median_f0_hz"),
        "median_f0_hz": meta.get("f0_median_hz") if meta.get("f0_median_hz") is not None else meta.get("median_f0_hz"),
        "centroid_hz": meta.get("centroid_hz") if meta.get("centroid_hz") is not None else meta.get("spectral_centroid_hz"),
        "duration_sec": float(meta.get("duration_sec") or 0.0),
        "has_audio": has_audio,
        "preview_url": f"/api/voice-bank/{fid}:{vid}/audio" if has_audio else "",
        "created_at": str(meta.get("created_at") or ""),
    }


def _find_bank_voice_dir(voice_ref: str) -> Optional[Tuple[str, str, Path]]:
    """Safely resolve `bank:<folder>:<id>`, `<folder>:<id>`, `<folder>/<id>`, `bank:<id>`, or `<id>`."""
    raw = (voice_ref or "").strip()
    if raw.startswith("bank:"):
        raw = raw[5:].strip()
    if not raw:
        return None

    root = _voice_bank_dir().resolve()
    if not root.exists():
        return None

    def _safe_voice_dir(candidate: Path) -> Optional[Path]:
        try:
            resolved = candidate.resolve()
        except Exception:
            return None
        if not resolved.is_relative_to(root) or resolved == root:
            return None
        if (resolved / "voice.json").is_file():
            return resolved
        return None

    fid: Optional[str] = None
    vid: Optional[str] = None
    if ":" in raw:
        parts = raw.split(":", 1)
        fid, vid = parts[0].strip(), parts[1].strip()
    elif "/" in raw:
        parts = raw.split("/", 1)
        fid, vid = parts[0].strip(), parts[1].strip()
    else:
        vid = raw

    if not vid or not _BANK_ID_RE.fullmatch(vid):
        return None

    if fid is not None:
        if not _BANK_ID_RE.fullmatch(fid):
            return None
        if fid == DEFAULT_BANK_FOLDER_ID:
            for cand in (root / DEFAULT_BANK_FOLDER_ID / vid, root / vid):
                res = _safe_voice_dir(cand)
                if res is not None:
                    return DEFAULT_BANK_FOLDER_ID, vid, res
            return None
        res = _safe_voice_dir(root / fid / vid)
        if res is not None:
            return fid, vid, res
        return None

    # Legacy single voice_id lookup: check flat root, then default/, then custom folders
    for cand_fid, cand_dir in (
        (DEFAULT_BANK_FOLDER_ID, root / vid),
        (DEFAULT_BANK_FOLDER_ID, root / DEFAULT_BANK_FOLDER_ID / vid),
    ):
        res = _safe_voice_dir(cand_dir)
        if res is not None:
            return cand_fid, vid, res

    for child in sorted(root.iterdir()):
        if child.is_dir() and (child / "folder.json").is_file():
            res = _safe_voice_dir(child / vid)
            if res is not None:
                return child.name, vid, res

    return None


def list_bank_folders() -> List[Dict[str, Any]]:
    """List all Voice Bank folders (default General folder + custom series folders) with `voice_count`."""
    root = _voice_bank_dir()
    counts: Dict[str, int] = {DEFAULT_BANK_FOLDER_ID: 0}
    for fid, _, _, _ in _iter_bank_voice_entries():
        counts[fid] = counts.get(fid, 0) + 1

    folders: List[Dict[str, Any]] = [
        {
            "id": DEFAULT_BANK_FOLDER_ID,
            "name": DEFAULT_BANK_FOLDER_NAME,
            "is_default": True,
            "voice_count": counts.get(DEFAULT_BANK_FOLDER_ID, 0),
        }
    ]
    if not root.exists():
        return folders

    custom_rows: List[Dict[str, Any]] = []
    for fjson in sorted(root.glob("*/folder.json")):
        try:
            data = json.loads(fjson.read_text(encoding="utf-8"))
            fid = str(data.get("id") or fjson.parent.name).strip()
            if not fid or fid == DEFAULT_BANK_FOLDER_ID or not _BANK_ID_RE.fullmatch(fid):
                continue
            fname = str(data.get("name") or fid).strip()
            custom_rows.append(
                {
                    "id": fid,
                    "name": fname,
                    "is_default": False,
                    "voice_count": counts.get(fid, 0),
                    "created_at": str(data.get("created_at") or ""),
                }
            )
        except Exception as exc:
            logger.warning("Skipping corrupt folder manifest %s: %s", fjson, exc)

    custom_rows.sort(key=lambda r: r["name"].casefold())
    folders.extend(custom_rows)
    return folders


def create_bank_folder(name: str) -> Dict[str, Any]:
    """Create a new series/story Voice Bank folder under `assets/voice_bank/<folder_id>/folder.json`."""
    cleaned = (name or "").strip()[:64]
    if not cleaned:
        raise ValueError("Folder name cannot be empty.")
    if cleaned.casefold() in {DEFAULT_BANK_FOLDER_ID, DEFAULT_BANK_FOLDER_NAME.casefold()}:
        raise ValueError("That folder name is reserved for the default General folder.")

    root = _voice_bank_dir()
    root.mkdir(parents=True, exist_ok=True)

    # Check duplicate name across existing folders
    for existing in list_bank_folders():
        if existing["name"].casefold() == cleaned.casefold():
            raise ValueError(f"Voice Bank folder '{cleaned}' already exists.")

    folder_id = _slugify_folder_id(cleaned)
    folder_dir = root / folder_id
    if folder_dir.exists():
        suffix = hashlib.sha1(f"{cleaned}:{uuid.uuid4().hex}".encode("utf-8")).hexdigest()[:6]
        folder_id = f"{folder_id[:48]}_{suffix}"
        folder_dir = root / folder_id

    folder_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "id": folder_id,
        "name": cleaned,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    (folder_dir / "folder.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        **meta,
        "is_default": False,
        "voice_count": 0,
    }


def delete_bank_folder(folder_id: str) -> Dict[str, Any]:
    """Safely validate and recursively delete a custom Voice Bank series folder and all voices inside it."""
    fid = (folder_id or "").strip()
    if fid == DEFAULT_BANK_FOLDER_ID:
        raise ValueError("Cannot delete the default 'General / Uncategorized' folder.")
    if not _BANK_ID_RE.fullmatch(fid):
        raise ValueError(f"Invalid folder_id '{folder_id}'.")

    root = _voice_bank_dir().resolve()
    folder_dir = (root / fid).resolve()
    if folder_dir.parent != root:
        raise ValueError("Invalid folder_id path traversal detected.")
    if not folder_dir.is_dir() or not (folder_dir / "folder.json").is_file():
        raise KeyError(f"Voice Bank folder '{fid}' not found.")

    shutil.rmtree(folder_dir)
    logger.info("Deleted Voice Bank folder '%s' (%s)", fid, folder_dir)
    return {"deleted": True, "folder_id": fid}


def delete_bank_voice(voice_ref: str) -> Dict[str, Any]:
    """Safely validate and delete a single saved character voice directory."""
    found = _find_bank_voice_dir(voice_ref)
    if found is None:
        raise KeyError(f"Voice '{voice_ref}' not found in Voice Bank.")
    fid, vid, v_dir = found
    root = _voice_bank_dir().resolve()
    resolved = v_dir.resolve()
    if not resolved.is_relative_to(root) or resolved == root:
        raise ValueError("Invalid voice path.")
    shutil.rmtree(resolved)
    logger.info("Deleted Voice Bank character 'bank:%s:%s' (%s)", fid, vid, resolved)
    return {
        "deleted": True,
        "folder_id": fid,
        "voice_id": vid,
        "bank_key": f"bank:{fid}:{vid}",
    }


def list_bank_voices(folder_id: Optional[str] = None) -> List[Dict[str, Any]]:
    """List saved character voices (optionally filtered by `folder_id`), lazily populating traits."""
    target_fid = (folder_id or "").strip() or None
    if target_fid is not None and target_fid != DEFAULT_BANK_FOLDER_ID:
        _validate_bank_id(target_fid, "folder_id")

    folder_names = _folder_name_map()
    out: List[Dict[str, Any]] = []
    for fid, vid, v_dir, meta in _iter_bank_voice_entries(folder_id=target_fid):
        meta, _ = _ensure_bank_voice_traits_sync(v_dir, meta)
        out.append(_format_bank_voice_record(fid, vid, v_dir, meta, folder_names))
    out.sort(key=lambda r: (0 if r["folder_id"] == DEFAULT_BANK_FOLDER_ID else 1, r["folder_name"].casefold(), r["name"].casefold()))
    return out


def create_bank_voice(
    name: str,
    ref_wav: Optional[Path] = None,
    design_prompt: str = "",
    folder_id: Optional[str] = None,
    duration_sec: Optional[float] = None,
    gender: Optional[str] = None,
    age_group: Optional[str] = None,
    prompt_text: Optional[str] = None,
    already_conditioned: bool = False,
) -> Dict[str, Any]:
    """Save a character voice into a Voice Bank folder, conditioning `ref.wav`, extracting `prompt_text`,
    and computing acoustic embedding, gender, and age."""
    import numpy as np

    cleaned_name = (name or "").strip()[:64]
    if not cleaned_name:
        raise ValueError("Character name cannot be empty.")

    fid = (folder_id or "").strip() or DEFAULT_BANK_FOLDER_ID
    if fid != DEFAULT_BANK_FOLDER_ID:
        _validate_bank_id(fid, "folder_id")
        root_resolved = _voice_bank_dir().resolve()
        f_dir = (root_resolved / fid).resolve()
        if f_dir.parent != root_resolved or not (f_dir / "folder.json").is_file():
            raise KeyError(f"Voice Bank folder '{fid}' not found.")
    else:
        f_dir = _voice_bank_dir() / DEFAULT_BANK_FOLDER_ID

    norm_gender = _normalize_gender(gender)
    norm_age = _normalize_age_group(age_group)

    vid = hashlib.sha1(cleaned_name.casefold().encode("utf-8")).hexdigest()[:12]
    v_dir = f_dir / vid
    legacy_dir = _voice_bank_dir() / vid if fid == DEFAULT_BANK_FOLDER_ID else None
    if (v_dir / "voice.json").exists() or (legacy_dir is not None and (legacy_dir / "voice.json").exists()):
        raise ValueError(f"Character '{cleaned_name}' already exists in this folder; pick it from the list.")
    if not design_prompt and (ref_wav is None or not ref_wav.is_file()):
        raise ValueError("This speaker has no reference audio to clone.")

    v_dir.mkdir(parents=True, exist_ok=True)
    saved_ref = v_dir / "ref.wav"
    has_ref = False
    ref_conditioned = False
    detected_dur = float(duration_sec) if duration_sec is not None else 0.0
    if ref_wav is not None and ref_wav.is_file() and not design_prompt:
        if already_conditioned:
            shutil.copy2(ref_wav, saved_ref)
            ref_conditioned = True
        else:
            try:
                detected_dur = condition_reference_voice_wav_sync(
                    input_audio_path=ref_wav,
                    output_wav=saved_ref,
                    sample_rate=44100,
                    silence_threshold_db=-42.0,
                    min_window_sec=5.0,
                    max_window_sec=10.0,
                    target_lufs=-18.0,
                )
                ref_conditioned = True
            except Exception as exc:
                logger.warning("Reference conditioning fallback on save for '%s': %s", cleaned_name, exc)
                shutil.copy2(ref_wav, saved_ref)
        has_ref = True

    if has_ref and detected_dur <= 0.0:
        try:
            detected_dur = round(float(sf.info(str(saved_ref)).duration), 2)
        except Exception:
            detected_dur = 0.0

    traits: Optional[Dict[str, Any]] = None
    final_prompt_text = (prompt_text or "").strip()
    prompt_attempted = bool(final_prompt_text)
    if has_ref:
        traits = _analyze_voice_traits_from_wav_sync(saved_ref)
        if traits is not None and traits.get("embedding") is not None:
            try:
                np.save(str(v_dir / "embedding.npy"), traits["embedding"])
            except Exception as exc:
                logger.debug("Could not write embedding.npy for %s: %s", cleaned_name, exc)
        if not final_prompt_text:
            final_prompt_text = transcribe_reference_prompt_text_sync(saved_ref)
            prompt_attempted = True

    final_gender = norm_gender or (traits["gender"] if traits else None)
    final_age = norm_age or (traits["age_group"] if traits else None)

    meta: Dict[str, Any] = {
        "id": vid,
        "name": cleaned_name,
        "folder_id": fid,
        "design_prompt": (design_prompt or "").strip(),
        "prompt_text": final_prompt_text,
        "prompt_text_attempted": prompt_attempted,
        "ref_conditioned": ref_conditioned,
        "gender": final_gender,
        "age_group": final_age,
        "gender_confidence": 1.0 if norm_gender else (traits.get("gender_confidence") if traits else None),
        "age_confidence": 1.0 if norm_age else (traits.get("age_confidence") if traits else None),
        "f0_median_hz": traits.get("f0_median_hz") if traits else None,
        "median_f0_hz": traits.get("f0_median_hz") if traits else None,
        "centroid_hz": traits.get("centroid_hz") if traits else None,
        "spectral_centroid_hz": traits.get("centroid_hz") if traits else None,
        "duration_sec": round(detected_dur, 2),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    (v_dir / "voice.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    folder_names = _folder_name_map()
    return _format_bank_voice_record(fid, vid, v_dir, meta, folder_names)


def update_bank_voice_traits(
    voice_ref: str,
    gender: Optional[str] = None,
    age_group: Optional[str] = None,
    name: Optional[str] = None,
) -> Dict[str, Any]:
    """Update manual `gender`, `age_group`, or `name` for a saved Voice Bank character."""
    found = _find_bank_voice_dir(voice_ref)
    if found is None:
        raise KeyError(f"Voice '{voice_ref}' not found in Voice Bank.")
    fid, vid, v_dir = found
    vjson = v_dir / "voice.json"
    meta = json.loads(vjson.read_text(encoding="utf-8"))

    if name is not None:
        cleaned_name = name.strip()[:64]
        if not cleaned_name:
            raise ValueError("Character name cannot be empty.")
        meta["name"] = cleaned_name

    if gender is not None:
        if not gender.strip():
            meta["gender"] = None
            meta["gender_confidence"] = None
        else:
            meta["gender"] = _normalize_gender(gender)
            meta["gender_confidence"] = 1.0

    if age_group is not None:
        if not age_group.strip():
            meta["age_group"] = None
            meta["age_confidence"] = None
        else:
            meta["age_group"] = _normalize_age_group(age_group)
            meta["age_confidence"] = 1.0

    # Re-populate auto traits if user cleared gender/age back to blank
    meta, _ = _ensure_bank_voice_traits_sync(v_dir, meta)
    vjson.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    folder_names = _folder_name_map()
    return _format_bank_voice_record(fid, vid, v_dir, meta, folder_names)


def get_bank_voice_wav_path(voice_ref: str) -> Optional[Path]:
    """Return the validated `ref.wav` path for a Voice Bank character, or `None` if absent."""
    found = _find_bank_voice_dir(voice_ref)
    if found is None:
        return None
    _, _, v_dir = found
    ref = v_dir / "ref.wav"
    if ref.is_file() and ref.stat().st_size > 44:
        return ref
    return None


def _resolve_clean_vocals_ref_path(job_dir: Path) -> Optional[Path]:
    """Prefer `stems/vocals_clean_ref.wav` (falling back to `stems/vocals.wav`) for Stage 4 reference slicing."""
    for rel in ("stems/vocals_clean_ref.wav", "stems/vocals.wav"):
        cand = job_dir / rel
        try:
            if cand.is_file() and cand.stat().st_size > 44:
                return cand
        except OSError:
            continue
    return None


def _load_job_vocal_snr_sync(job_dir: Path) -> List[Dict[str, Any]]:
    """Load Stage 1 per-second vocal SNR windows (`stems/vocal_snr.json`) if present."""
    snr_path = job_dir / "stems" / "vocal_snr.json"
    if not snr_path.is_file():
        return []
    try:
        data = json.loads(snr_path.read_text(encoding="utf-8"))
        windows = data.get("windows", []) if isinstance(data, dict) else data
        return [w for w in windows if isinstance(w, dict) and "snr_db" in w]
    except Exception:
        return []


def _segment_mean_snr_db(
    start_sec: float,
    end_sec: float,
    snr_windows: Optional[List[Dict[str, Any]]],
) -> Optional[float]:
    if not snr_windows or end_sec <= start_sec:
        return None
    weighted_sum = 0.0
    total_overlap = 0.0
    for win in snr_windows:
        try:
            w_s = float(win.get("start", 0.0))
            w_e = float(win.get("end", w_s + 1.0))
            snr_db = float(win["snr_db"])
        except (TypeError, ValueError, KeyError):
            continue
        overlap = min(end_sec, w_e) - max(start_sec, w_s)
        if overlap > 0.0:
            weighted_sum += snr_db * overlap
            total_overlap += overlap
    if total_overlap <= 1e-6:
        return None
    return weighted_sum / total_overlap


def _preload_vocals_16k_sync(job_dir: Path) -> Optional[Tuple[Any, int]]:
    """Preload clean vocals (`stems/vocals_clean_ref.wav` or `stems/vocals_16k.wav`) into RAM for fast auto-matching."""
    import numpy as np

    for rel in ("stems/vocals_clean_ref.wav", "stems/vocals_16k.wav", "stems/vocals.wav"):
        v_path = job_dir / rel
        if not v_path.is_file():
            continue
        try:
            if rel == "stems/vocals_16k.wav" or v_path.stat().st_size <= 80 * 1024 * 1024:
                audio, sr = sf.read(str(v_path), dtype="float32")
                mono = np.mean(audio, axis=1) if audio.ndim > 1 else audio
                return (mono.astype(np.float32, copy=False), int(sr))
            # If clean_ref exceeds 80MB, let `_extract_segment_traits_sync` seek directly inside it
            if rel == "stems/vocals_clean_ref.wav":
                return None
            return None
        except Exception as exc:
            logger.debug("Preloading %s for auto-matching skipped: %s", v_path, exc)
    return None


def _load_folder_match_candidates_sync(folder_id: str) -> List[Dict[str, Any]]:
    """Load all matchable character entries (with ref.wav, embedding, gender, age_group, F0 & centroid) for a folder."""
    fid = (folder_id or "").strip()
    if not fid:
        return []
    if fid != DEFAULT_BANK_FOLDER_ID and not _BANK_ID_RE.fullmatch(fid):
        return []

    candidates: List[Dict[str, Any]] = []
    for entry_fid, vid, v_dir, meta in _iter_bank_voice_entries(folder_id=fid):
        ref_wav = v_dir / "ref.wav"
        if not ref_wav.is_file() or ref_wav.stat().st_size <= 44:
            continue
        meta, emb = _get_or_build_bank_voice_profile(
            v_dir,
            meta,
            ensure_conditioned=True,
            ensure_prompt_text=True,
        )
        if emb is None:
            continue
        f0_med = meta.get("f0_median_hz") if meta.get("f0_median_hz") is not None else meta.get("median_f0_hz")
        cent_hz = meta.get("centroid_hz") if meta.get("centroid_hz") is not None else meta.get("spectral_centroid_hz")
        candidates.append(
            {
                "id": vid,
                "folder_id": entry_fid,
                "bank_key": f"bank:{entry_fid}:{vid}",
                "name": str(meta.get("name") or vid),
                "design_prompt": str(meta.get("design_prompt") or ""),
                "prompt_text": str(meta.get("prompt_text") or "").strip(),
                "gender": meta.get("gender") if meta.get("gender") in _VALID_GENDERS else None,
                "age_group": meta.get("age_group") if meta.get("age_group") in _VALID_AGE_GROUPS else None,
                "f0_median_hz": f0_med,
                "median_f0_hz": f0_med,
                "centroid_hz": cent_hz,
                "ref_wav": ref_wav,
                "embedding": emb,
            }
        )
    return candidates


def _extract_segment_traits_sync(
    segment: TranscriptSegment,
    seg_speaker: Optional[SpeakerProfile],
    job_dir: Path,
    vocals_16k_cache: Optional[Tuple[Any, int]] = None,
) -> Optional[Dict[str, Any]]:
    """Analyze a segment's original vocal slice (falling back to speaker reference WAV)."""
    start_sec = max(0.0, float(segment.orig_start if segment.orig_start is not None else segment.start))
    end_sec = max(start_sec, float(segment.orig_end if segment.orig_end is not None else segment.end))

    if end_sec - start_sec >= 0.22:
        if vocals_16k_cache is not None:
            mono, sr = vocals_16k_cache
            s_idx = max(0, int(round(start_sec * sr)))
            e_idx = min(len(mono), int(round(end_sec * sr)))
            if e_idx - s_idx >= int(0.20 * sr):
                traits = _analyze_voice_traits_sync(mono[s_idx:e_idx], sr)
                if traits is not None:
                    return traits
        else:
            for rel in ("stems/vocals_clean_ref.wav", "stems/vocals_16k.wav", "stems/vocals.wav"):
                v_path = job_dir / rel
                if not v_path.is_file():
                    continue
                try:
                    with sf.SoundFile(str(v_path), "r") as f:
                        sr = int(f.samplerate)
                        s_idx = max(0, min(int(f.frames), int(round(start_sec * sr))))
                        e_idx = max(s_idx, min(int(f.frames), int(round(end_sec * sr))))
                        if e_idx - s_idx >= int(0.20 * sr):
                            f.seek(s_idx)
                            clip = f.read(e_idx - s_idx, dtype="float32")
                            traits = _analyze_voice_traits_sync(clip, sr)
                            if traits is not None:
                                return traits
                    break
                except Exception as exc:
                    logger.debug("Segment slice read failed (%s): %s", v_path, exc)

    # Fallback to speaker's extracted reference audio if slice is too short or silent
    if seg_speaker is not None and seg_speaker.reference_audio_relpath:
        spk_ref = (job_dir / seg_speaker.reference_audio_relpath).resolve()
        if spk_ref.is_file():
            return _analyze_voice_traits_from_wav_sync(spk_ref)
    return None


def _compute_character_variation(
    segment: TranscriptSegment,
    query_traits: Dict[str, Any],
    bank_prof: Dict[str, Any],
) -> Tuple[float, float, str, float]:
    """Preserve the selected character's true `ref.wav` voice with zero post-cloning pitch shift."""
    return 0.0, 1.0, "", 0.0


def _auto_match_bank_voice_for_segment(
    segment: TranscriptSegment,
    seg_speaker: Optional[SpeakerProfile],
    job_dir: Path,
    voice_bank_folder_id: str,
    vocals_16k_cache: Optional[Tuple[Any, int]] = None,
    bank_folder_candidates: Optional[List[Dict[str, Any]]] = None,
    vocal_snr_windows: Optional[List[Dict[str, Any]]] = None,
) -> Optional[ResolvedVoiceTarget]:
    """Match an unassigned segment against saved characters in `voice_bank_folder_id` using acoustic traits & optional speaker metadata."""
    import numpy as np

    candidates = (
        bank_folder_candidates
        if bank_folder_candidates is not None
        else _load_folder_match_candidates_sync(voice_bank_folder_id)
    )
    if not candidates:
        return None

    clip_traits = _extract_segment_traits_sync(
        segment=segment,
        seg_speaker=seg_speaker,
        job_dir=job_dir,
        vocals_16k_cache=vocals_16k_cache,
    )
    if clip_traits is None or clip_traits.get("embedding") is None:
        return None

    clip_emb = clip_traits["embedding"]
    clip_gender = clip_traits.get("gender")
    clip_gender_conf = float(clip_traits.get("gender_confidence") or 0.0)
    clip_age = clip_traits.get("age_group")
    clip_age_conf = float(clip_traits.get("age_confidence") or 0.5)
    clip_hnr_db = clip_traits.get("hnr_db")

    # Detect noisy action scenes via Stage 1 `vocal_snr.json` and acoustic HNR
    snr_windows = vocal_snr_windows if vocal_snr_windows is not None else _load_job_vocal_snr_sync(job_dir)
    start_sec = max(0.0, float(segment.orig_start if segment.orig_start is not None else segment.start))
    end_sec = max(start_sec, float(segment.orig_end if segment.orig_end is not None else segment.end))
    seg_snr_db = _segment_mean_snr_db(start_sec, end_sec, snr_windows)
    is_noisy_scene = (
        (seg_snr_db is not None and seg_snr_db < 5.0)
        or (clip_hnr_db is not None and float(clip_hnr_db) < 4.5)
    )

    # Fuse optional segment/speaker gender & age metadata with acoustic traits
    raw_meta_gender = getattr(segment, "inferred_gender", None) or (
        getattr(seg_speaker, "gender", None) if seg_speaker is not None else None
    )
    raw_meta_age = getattr(segment, "inferred_age", None) or (
        getattr(seg_speaker, "age_group", None) if seg_speaker is not None else None
    )
    meta_gender = str(raw_meta_gender).strip().lower() if raw_meta_gender else None
    meta_age = str(raw_meta_age).strip().lower() if raw_meta_age else None

    if meta_gender in _VALID_GENDERS:
        if clip_gender not in _VALID_GENDERS or clip_gender_conf < 0.65 or is_noisy_scene:
            if clip_gender == meta_gender:
                clip_gender_conf = max(clip_gender_conf, 0.78)
            else:
                clip_gender = meta_gender
                clip_gender_conf = 0.72
        elif clip_gender == meta_gender:
            clip_gender_conf = min(0.98, max(clip_gender_conf, 0.85))

    if meta_age in _VALID_AGE_GROUPS:
        if clip_age not in _VALID_AGE_GROUPS or clip_age_conf < 0.65 or is_noisy_scene:
            if clip_age == meta_age:
                clip_age_conf = max(clip_age_conf, 0.82)
            else:
                clip_age = meta_age
                clip_age_conf = 0.75
        elif clip_age == meta_age:
            clip_age_conf = min(0.95, max(clip_age_conf, 0.85))

    fused_traits = dict(clip_traits)
    fused_traits["gender"] = clip_gender
    fused_traits["gender_confidence"] = round(clip_gender_conf, 3)
    fused_traits["age_group"] = clip_age
    fused_traits["age_confidence"] = round(clip_age_conf, 3)

    suggested_char = (getattr(segment, "suggested_character", None) or "").strip()
    suggested_char_key = suggested_char.casefold()

    best_cand: Optional[Dict[str, Any]] = None
    best_score = -1e9
    best_cos = 0.0
    best_char_bonus = 0.0

    for cand in candidates:
        cand_gender = cand.get("gender")
        cand_age = cand.get("age_group")
        cand_emb = cand.get("embedding")
        if cand_emb is None or cand_emb.shape != clip_emb.shape:
            continue

        # Hard Gender Guard: reject opposite-gender voices when fused gender confidence >= 0.55
        if (
            clip_gender in _VALID_GENDERS
            and clip_gender_conf >= 0.55
            and cand_gender in _VALID_GENDERS
            and cand_gender != clip_gender
        ):
            continue

        cos_sim = float(np.dot(clip_emb, cand_emb))
        gender_adj = 0.04 if (clip_gender in _VALID_GENDERS and cand_gender == clip_gender and clip_gender_conf >= 0.55) else 0.0

        age_adj = 0.0
        if clip_age in _VALID_AGE_GROUPS and cand_age in _VALID_AGE_GROUPS:
            raw_age_adj = _AGE_COMPAT_ADJUST.get((clip_age, cand_age), 0.0)
            age_adj = raw_age_adj * max(0.55, clip_age_conf)

        cand_name_key = str(cand.get("name") or "").strip().casefold()
        char_bonus = 0.22 if (suggested_char_key and cand_name_key and suggested_char_key == cand_name_key) else 0.0

        score = cos_sim + gender_adj + age_adj + char_bonus
        if score > best_score:
            best_score = score
            best_cos = cos_sim
            best_char_bonus = char_bonus
            best_cand = cand

    if best_cand is not None and best_score >= VOICE_BANK_MATCH_THRESHOLD:
        auto_pitch, auto_speed, auto_style_hint, auto_cfg_offset = _compute_character_variation(
            segment, fused_traits, best_cand
        )
        logger.info(
            "Stage 4 Auto-Match [folder=%s] seg #%s (%s, clip=%s/%s conf=%.2f F0=%sHz snr=%s meta=%s/%s/%s) -> '%s' (%s/%s, score=%.3f, cos=%.3f, char_bonus=+%.2f, auto_pitch=%+.2fst, auto_speed=%.3fx, auto_cfg=%+.2f, style='%s')",
            voice_bank_folder_id,
            segment.id,
            segment.speaker_id,
            clip_gender or "?",
            clip_age or "?",
            clip_gender_conf,
            clip_traits.get("f0_median_hz"),
            f"{seg_snr_db:.1f}dB" if seg_snr_db is not None else "n/a",
            meta_gender or "-",
            meta_age or "-",
            suggested_char or "-",
            best_cand["name"],
            best_cand.get("gender") or "?",
            best_cand.get("age_group") or "?",
            best_score,
            best_cos,
            best_char_bonus,
            auto_pitch,
            auto_speed,
            auto_cfg_offset,
            auto_style_hint,
        )
        return ResolvedVoiceTarget(
            key=best_cand["bank_key"],
            mode="bank",
            display_label=f"Auto: {best_cand['name']}",
            ref_wav_path=best_cand["ref_wav"],
            gender=2 if best_cand.get("gender") == "female" else 1,
            voxcpm_design_prompt=best_cand.get("design_prompt", ""),
            prompt_text=str(best_cand.get("prompt_text") or "").strip(),
            is_synthetic_preset_wav=False,
            is_explicit_voice=False,
            cloned_voice_ids={},
            auto_pitch_semitones=auto_pitch,
            auto_speed=auto_speed,
            auto_style_hint=auto_style_hint,
            auto_cfg_offset=auto_cfg_offset,
        )

    logger.info(
        "Stage 4 Auto-Match [folder=%s] seg #%s (clip=%s/%s conf=%.2f F0=%sHz) -> fallback to original clone (best_score=%.3f < %.2f)",
        voice_bank_folder_id,
        segment.id,
        clip_gender or "?",
        clip_age or "?",
        clip_gender_conf,
        clip_traits.get("median_f0_hz"),
        best_score if best_cand is not None else -1.0,
        VOICE_BANK_MATCH_THRESHOLD,
    )
    return None


def _find_job_local_custom_voice(
    cid: str,
    custom_map: Dict[str, CustomVoiceProfile],
    job_dir: Path,
) -> Tuple[Optional[CustomVoiceProfile], Optional[Path]]:
    """Locate a job-local Custom Voice `ref.wav` (or legacy `<id>.wav`) inside `job_dir/custom_voices/`."""
    cleaned_id = (cid or "").strip()
    if not cleaned_id:
        return None, None

    job_root = job_dir.resolve()
    c_prof = custom_map.get(cleaned_id)
    if c_prof is not None and c_prof.audio_relpath:
        try:
            cand = (job_root / c_prof.audio_relpath).resolve()
            if cand.is_relative_to(job_root) and cand.is_file():
                return c_prof, cand
        except OSError:
            pass

    if _BANK_ID_RE.fullmatch(cleaned_id):
        custom_root = (job_root / "custom_voices").resolve()
        for rel_cand in (
            custom_root / cleaned_id / "ref.wav",
            custom_root / f"{cleaned_id}.wav",
        ):
            try:
                resolved = rel_cand.resolve()
            except OSError:
                continue
            if resolved.is_relative_to(job_root) and resolved.is_file():
                return c_prof, resolved

    return c_prof, None


def _read_voice_json_prompt_text(wav_path: Path) -> str:
    """Read `prompt_text` from `voice.json` (or `.voice.json`) beside `wav_path` if available."""
    for sidecar in (wav_path.with_name("voice.json"), wav_path.with_suffix(".voice.json")):
        if sidecar.is_file():
            try:
                data = json.loads(sidecar.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    pt = str(data.get("prompt_text") or "").strip()
                    if pt:
                        return pt
            except Exception:
                continue
    return ""


def _resolve_voice_target(
    segment: TranscriptSegment,
    speakers: List[SpeakerProfile],
    custom_voices: List[CustomVoiceProfile],
    job_dir: Path,
    preset_cloud_cache: Dict[str, Dict[str, str]],
    voice_bank_folder_id: Optional[str] = None,
    vocals_16k_cache: Optional[Tuple[Any, int]] = None,
    bank_folder_candidates: Optional[List[Dict[str, Any]]] = None,
    vocal_snr_windows: Optional[List[Dict[str, Any]]] = None,
) -> ResolvedVoiceTarget:
    """Resolve the exact voice source (speaker clone, built-in Khmer preset, voice bank, or uploaded custom voice)."""
    speaker_map = {s.speaker_id: s for s in speakers}
    custom_map = {c.voice_id: c for c in custom_voices}
    seg_speaker = speaker_map.get(segment.speaker_id) or (speakers[0] if speakers else None)

    raw_profile = (segment.voice_profile or "").strip()
    inherited_profile = (seg_speaker.default_voice_profile or "clone").strip() if seg_speaker is not None else "clone"
    is_unassigned = raw_profile in {"", "clone", "speaker_default"} and inherited_profile in {
        "",
        "clone",
        "speaker_default",
    }

    # Stage 4 Folder Auto-Detection for clips without a manually assigned voice
    cleaned_folder_id = (voice_bank_folder_id or "").strip()
    if is_unassigned and cleaned_folder_id:
        auto_target = _auto_match_bank_voice_for_segment(
            segment=segment,
            seg_speaker=seg_speaker,
            job_dir=job_dir,
            voice_bank_folder_id=cleaned_folder_id,
            vocals_16k_cache=vocals_16k_cache,
            bank_folder_candidates=bank_folder_candidates,
            vocal_snr_windows=vocal_snr_windows,
        )
        if auto_target is not None:
            return auto_target

    profile_str = raw_profile
    if profile_str in {"", "clone", "speaker_default"} and seg_speaker is not None:
        if inherited_profile not in {"", "clone", "speaker_default"}:
            profile_str = inherited_profile
        else:
            profile_str = f"clone:{seg_speaker.speaker_id}"

    # 0. Explicit Microsoft Edge Neural Voice (`km-KH-...` or `edge:<voice_name>`)
    lower_prof = profile_str.lower()
    if lower_prof.startswith("km-kh-") or lower_prof.startswith("edge:"):
        edge_voice = profile_str.split(":", 1)[1].strip() if lower_prof.startswith("edge:") else profile_str
        if edge_voice.lower() in {"male", "piseth"}:
            edge_voice = _cfg_edge_male_voice()
        elif edge_voice.lower() in {"female", "sreymom"}:
            edge_voice = _cfg_edge_female_voice()
        gender_code = 2 if ("sreymom" in edge_voice.lower() or "female" in edge_voice.lower()) else 1
        ref_path = (
            (job_dir / seg_speaker.reference_audio_relpath).resolve()
            if seg_speaker is not None and seg_speaker.reference_audio_relpath
            else Path()
        )
        return ResolvedVoiceTarget(
            key=f"edge:{edge_voice}",
            mode="edge",
            display_label=f"Edge: {edge_voice}",
            ref_wav_path=ref_path,
            gender=gender_code,
            cloned_voice_ids=seg_speaker.cloned_voice_ids if seg_speaker is not None else None,
        )

    # 1. Global Voice Bank (`bank:...`) — check global Voice Bank folders, then job-local custom voices.
    # Never silently fall back to `speakers/SPEAKER_00_ref.wav` if missing or unreadable.
    if profile_str.startswith("bank:"):
        found = _find_bank_voice_dir(profile_str)
        if found is not None:
            fid, vid, v_dir = found
            meta = json.loads((v_dir / "voice.json").read_text(encoding="utf-8"))
            design_prompt = str(meta.get("design_prompt") or "").strip()
            ref = v_dir / "ref.wav"
            if not design_prompt:
                if not ref.is_file() or ref.stat().st_size <= 44:
                    raise FileNotFoundError(
                        f"Voice Bank profile '{profile_str}' reference audio is missing or empty: {ref}"
                    )
                ref, _ = ensure_clean_mono_ref_wav_sync(
                    ref,
                    output_wav=ref,
                    sample_rate=44100,
                    silence_threshold_db=-42.0,
                    min_window_sec=5.0,
                    max_window_sec=10.0,
                    target_lufs=-18.0,
                )
            meta, _ = _get_or_build_bank_voice_profile(
                v_dir,
                meta,
                ensure_conditioned=True,
                ensure_prompt_text=False,
            )
            gender_code = 2 if str(meta.get("gender") or "").lower() == "female" else 1
            return ResolvedVoiceTarget(
                key=f"bank:{fid}:{vid}",
                mode="bank",
                display_label=f"Character: {meta.get('name', vid)}",
                ref_wav_path=ref,
                gender=gender_code,
                voxcpm_design_prompt=design_prompt,
                prompt_text=str(meta.get("prompt_text") or "").strip(),
                is_synthetic_preset_wav=not ref.is_file(),
                is_explicit_voice=True,
                cloned_voice_ids={},
                auto_pitch_semitones=0.0,
                auto_speed=1.0,
                auto_style_hint="",
                auto_cfg_offset=0.0,
            )

        # Fallback lookup in job-local custom voices before failing loudly
        bank_tail = profile_str.split(":", 1)[1].strip()
        c_prof, local_path = _find_job_local_custom_voice(bank_tail, custom_map, job_dir)
        if local_path is not None:
            local_path, _ = ensure_clean_mono_ref_wav_sync(
                local_path,
                output_wav=local_path,
                sample_rate=44100,
                silence_threshold_db=-42.0,
                min_window_sec=5.0,
                max_window_sec=10.0,
                target_lufs=-18.0,
            )
            prompt_text = (
                _ensure_custom_voice_conditioned_and_transcribed_sync(c_prof, local_path, ensure_prompt_text=False)
                if c_prof is not None
                else _read_voice_json_prompt_text(local_path)
            )
            return ResolvedVoiceTarget(
                key=profile_str,
                mode="bank",
                display_label=f"Character: {c_prof.name if c_prof else bank_tail}",
                ref_wav_path=local_path,
                gender=1,
                prompt_text=prompt_text,
                is_synthetic_preset_wav=False,
                is_explicit_voice=True,
                cloned_voice_ids=c_prof.cloned_voice_ids if c_prof else {},
                auto_pitch_semitones=0.0,
                auto_speed=1.0,
                auto_style_hint="",
                auto_cfg_offset=0.0,
            )

        raise FileNotFoundError(
            f"Voice Bank profile '{profile_str}' could not be resolved to a readable ref.wav "
            f"in global Voice Bank ({_voice_bank_dir()}) or job custom voices."
        )

    # 2. Built-in Khmer Voice Preset
    if profile_str.startswith("preset:"):
        preset_id = profile_str.split(":", 1)[1].strip()
        rec = get_voice_preset_record(preset_id)
        if rec is not None:
            ids_dict = preset_cloud_cache.setdefault(preset_id, {})
            gender_code = 2 if str(rec.get("gender", "")).lower() == "female" else 1
            return ResolvedVoiceTarget(
                key=f"preset:{preset_id}",
                mode="preset",
                display_label=f"Preset: {rec.get('name', preset_id)}",
                ref_wav_path=rec["wav_path"],
                gender=gender_code,
                voxcpm_design_prompt=str(rec.get("voxcpm_design_prompt") or ""),
                is_synthetic_preset_wav=bool(rec.get("is_synthetic", False)),
                cloned_voice_ids=ids_dict,
            )
        logger.warning("Preset '%s' not found; falling back to speaker clone.", preset_id)

    # 3. User-Uploaded Custom Reference Voice (`custom:...`) — check job-local custom voices, then global Voice Bank.
    # Never silently fall back to `speakers/SPEAKER_00_ref.wav` if missing or unreadable.
    if profile_str.startswith("custom:"):
        cid = profile_str.split(":", 1)[1].strip()
        c_prof, c_path = _find_job_local_custom_voice(cid, custom_map, job_dir)
        if c_path is not None:
            c_path, _ = ensure_clean_mono_ref_wav_sync(
                c_path,
                output_wav=c_path,
                sample_rate=44100,
                silence_threshold_db=-42.0,
                min_window_sec=5.0,
                max_window_sec=10.0,
                target_lufs=-18.0,
            )
            prompt_text = (
                _ensure_custom_voice_conditioned_and_transcribed_sync(c_prof, c_path, ensure_prompt_text=False)
                if c_prof is not None
                else _read_voice_json_prompt_text(c_path)
            )
            return ResolvedVoiceTarget(
                key=f"custom:{cid}",
                mode="custom",
                display_label=f"Custom: {c_prof.name if c_prof else cid}",
                ref_wav_path=c_path,
                gender=1,
                prompt_text=prompt_text,
                is_explicit_voice=True,
                cloned_voice_ids=c_prof.cloned_voice_ids if c_prof else {},
                auto_pitch_semitones=0.0,
                auto_speed=1.0,
                auto_style_hint="",
                auto_cfg_offset=0.0,
            )

        # Also check global Voice Bank folders for `custom:<folder>:<id>` or `custom:<id>`
        bank_found = _find_bank_voice_dir(cid)
        if bank_found is not None:
            fid, vid, v_dir = bank_found
            ref = v_dir / "ref.wav"
            if not ref.is_file() or ref.stat().st_size <= 44:
                raise FileNotFoundError(
                    f"Custom voice '{profile_str}' matched Voice Bank '{fid}:{vid}' but ref.wav is missing or empty: {ref}"
                )
            ref, _ = ensure_clean_mono_ref_wav_sync(
                ref,
                output_wav=ref,
                sample_rate=44100,
                silence_threshold_db=-42.0,
                min_window_sec=5.0,
                max_window_sec=10.0,
                target_lufs=-18.0,
            )
            meta = json.loads((v_dir / "voice.json").read_text(encoding="utf-8"))
            meta, _ = _get_or_build_bank_voice_profile(
                v_dir,
                meta,
                ensure_conditioned=True,
                ensure_prompt_text=False,
            )
            gender_code = 2 if str(meta.get("gender") or "").lower() == "female" else 1
            return ResolvedVoiceTarget(
                key=f"custom:{cid}",
                mode="custom",
                display_label=f"Custom: {meta.get('name', vid)}",
                ref_wav_path=ref,
                gender=gender_code,
                voxcpm_design_prompt=str(meta.get("design_prompt") or ""),
                prompt_text=str(meta.get("prompt_text") or "").strip(),
                is_explicit_voice=True,
                cloned_voice_ids={},
                auto_pitch_semitones=0.0,
                auto_speed=1.0,
                auto_style_hint="",
                auto_cfg_offset=0.0,
            )

        expected_hint = (
            str((job_dir / c_prof.audio_relpath).resolve())
            if c_prof is not None and c_prof.audio_relpath
            else str((job_dir / "custom_voices" / cid / "ref.wav").resolve())
        )
        raise FileNotFoundError(
            f"Custom voice '{profile_str}' reference audio is missing or unreadable "
            f"(checked job custom voices at '{expected_hint}' and Voice Bank at '{_voice_bank_dir()}')."
        )

    # 4. Original Speaker Clone (`clone` or `clone:SPEAKER_XX`)
    target_spk = seg_speaker
    if profile_str.startswith("clone:"):
        explicit_spk_id = profile_str.split(":", 1)[1].strip()
        if explicit_spk_id in speaker_map:
            target_spk = speaker_map[explicit_spk_id]

    if target_spk is None:
        fallback_presets = _load_raw_presets()
        if fallback_presets:
            pid = str(fallback_presets[0]["id"])
            rec = get_voice_preset_record(pid)
            if rec:
                return ResolvedVoiceTarget(
                    key=f"preset:{pid}",
                    mode="preset",
                    display_label=f"Preset: {rec.get('name', pid)}",
                    ref_wav_path=rec["wav_path"],
                    voxcpm_design_prompt=str(rec.get("voxcpm_design_prompt") or ""),
                    is_synthetic_preset_wav=bool(rec.get("is_synthetic", False)),
                    cloned_voice_ids=preset_cloud_cache.setdefault(pid, {}),
                )
        raise ValueError("No speaker reference or voice preset available for TTS synthesis.")

    ref_path = (job_dir / target_spk.reference_audio_relpath).resolve()
    return ResolvedVoiceTarget(
        key=f"clone:{target_spk.speaker_id}",
        mode="clone",
        display_label=f"{target_spk.label} Clone",
        ref_wav_path=ref_path,
        gender=1,
        cloned_voice_ids=target_spk.cloned_voice_ids,
        auto_pitch_semitones=0.0,
    )


resolve_segment_voice_target = _resolve_voice_target


def build_prosody_instruction(emotion: EmotionEnum, expressiveness: float) -> str:
    """Build natural language delivery style instruction for TTS engines supporting prompt control."""
    emo = normalize_emotion(emotion)
    base = EMOTION_STYLE_INSTRUCTIONS.get(emo, "")
    exp = min(1.0, max(0.0, float(expressiveness if expressiveness is not None else 0.5)))

    parts: List[str] = []
    if base:
        parts.append(base)
    if exp >= 0.78:
        parts.append("highly expressive dynamic pitch intonation")
    elif exp <= 0.22 and emo == EmotionEnum.NEUTRAL:
        parts.append("calm steady even broadcast intonation")
    return ", ".join(parts)


class BaseTTSProvider(abc.ABC):
    """Pluggable Strategy Interface for Multi-Voice & Prosody-Controlled Khmer TTS Engines."""

    @abc.abstractmethod
    async def prepare_targets(
        self,
        targets: List[ResolvedVoiceTarget],
        job_dir: Path,
    ) -> None:
        """Load local model or register/cache remote voice clones for all unique voice targets."""

    @abc.abstractmethod
    async def synthesize_raw_base(
        self,
        segment: TranscriptSegment,
        target: ResolvedVoiceTarget,
        job_dir: Path,
        base_wav: Path,
    ) -> Path:
        """Synthesize clean 48kHz silence-trimmed base WAV (before FFmpeg pitch/rate/gain sliders)."""

    async def cleanup(self, targets: List[ResolvedVoiceTarget]) -> None:
        """Release GPU VRAM or optionally clean up temporary remote voices."""


class VoxCPM2LocalProvider(BaseTTSProvider):
    """Option A: Local GPU/CPU Zero-Shot Khmer Voice Cloning & Voice Design via OpenBMB `VoxCPM2` (48kHz)."""

    DEFAULT_STEPS_PER_SEC = 6.25  # 48000 Hz / (patch_size=4 * decode_chunk_size=1920) = 6.25 steps/sec
    REF_MIN_SEC = 3.0
    REF_MAX_SEC = 8.0
    CLONE_DEFAULT_CFG_VALUE = 2.25
    CLONE_DEFAULT_TIMESTEPS = 12

    def __init__(self) -> None:
        self._model = None
        self._optimized = False
        self._device = "cuda"
        self._generated_since_flush = 0
        self._executor: Optional[ThreadPoolExecutor] = None
        self._edge_fallback: Optional["EdgeTTSProvider"] = None
        self._edge_prepared_keys: set[str] = set()

    @staticmethod
    def _is_valid_wav(path: Optional[Path]) -> bool:
        try:
            return path is not None and path.is_file() and path.stat().st_size > 44
        except OSError:
            return False

    @classmethod
    def _ensure_clean_voxcpm_ref_wav_sync(
        cls,
        ref_wav: Path,
        job_dir: Path,
        min_sec: float = REF_MIN_SEC,
        max_sec: float = REF_MAX_SEC,
        in_place: bool = False,
    ) -> Tuple[Path, bool]:
        """Ensure VoxCPM2 receives a clean 16-bit mono PCM WAV trimmed to `[min_sec, max_sec]`.

        Runs a lazy format check so any existing non-mono, non-PCM_16, or non-WAV reference file
        is converted to clean mono WAV via FFmpeg automatically.
        Returns `(effective_ref_path, was_modified)` so callers know whether `prompt_text` alignment changed.
        """
        candidate = Path(ref_wav)
        # Never feed raw mixed original audio or background stem as a cloning prompt
        if candidate.name.lower() in {"original_audio.wav", "background.wav", "accompaniment.wav"}:
            clean_stem = _resolve_clean_vocals_ref_path(job_dir)
            if clean_stem is not None:
                logger.warning(
                    "Stage 4 VoxCPM2 redirected non-vocal reference '%s' to separated vocal stem '%s'.",
                    candidate.name,
                    clean_stem.name,
                )
                candidate = clean_stem

        if not cls._is_valid_wav(candidate):
            raise FileNotFoundError(f"VoxCPM2 reference audio missing or empty: {candidate}")

        if in_place and candidate.suffix.lower() == ".wav":
            return ensure_clean_mono_ref_wav_sync(
                candidate,
                output_wav=candidate,
                sample_rate=44100,
                silence_threshold_db=-42.0,
                min_window_sec=min(5.0, max(min_sec, 3.0)),
                max_window_sec=max_sec,
                target_lufs=-18.0,
            )

        # Check if already a clean mono PCM_16 WAV within max_sec
        needs_convert = False
        try:
            info = sf.info(str(candidate))
            if (
                info.format != "WAV"
                or info.subtype != "PCM_16"
                or int(info.channels) != 1
                or int(info.samplerate) not in {24000, 44100, 48000}
                or float(info.duration) > float(max_sec) + 0.05
            ):
                needs_convert = True
        except Exception:
            needs_convert = True

        if not needs_convert:
            return candidate, False

        st = candidate.stat()
        cache_key = hashlib.sha1(
            f"{candidate.resolve()}:{st.st_size}:{st.st_mtime_ns}:{min_sec:.2f}:{max_sec:.2f}".encode("utf-8")
        ).hexdigest()[:16]
        out_dir = job_dir / "speakers" / "voxcpm_refs"
        out_dir.mkdir(parents=True, exist_ok=True)
        clean_path = out_dir / f"{candidate.stem}_{cache_key}_clean.wav"
        if cls._is_valid_wav(clean_path):
            try:
                c_info = sf.info(str(clean_path))
                if c_info.format == "WAV" and c_info.subtype == "PCM_16" and int(c_info.channels) == 1:
                    return clean_path, True
            except Exception:
                pass

        return ensure_clean_mono_ref_wav_sync(
            candidate,
            output_wav=clean_path,
            sample_rate=44100,
            silence_threshold_db=-42.0,
            min_window_sec=min_sec,
            max_window_sec=max_sec,
            target_lufs=-18.0,
        )

    @staticmethod
    def _extract_line_ref_wav_sync(
        segment: TranscriptSegment,
        job_dir: Path,
        min_active_sec: float = 0.75,
        ideal_min_sec: float = 3.0,
        max_sec: float = 8.0,
        min_rms: float = 0.012,
    ) -> Optional[Path]:
        """Extract a clean vocal reference clip directly from `stems/vocals_clean_ref.wav` (or `stems/vocals.wav`).

        - Trims leading/trailing silence and applies a gentle 75Hz high-pass to strip low BGM/SFX rumble.
        - Trims long lines (> 8.0s) to the cleanest, most vocal-active 3-8s window to protect GPU VRAM.
        - For short lines (0.75s-3.0s), repeats up to 3x with a 0.12s pause and smooth edge fades so
          VoxCPM2 receives a stable 3-8s voiceprint without borrowing another character.
        """
        import numpy as np

        vocals_path = _resolve_clean_vocals_ref_path(job_dir)
        if vocals_path is None:
            return None

        start_sec = max(0.0, float(segment.orig_start if segment.orig_start is not None else segment.start))
        end_sec = max(start_sec, float(segment.orig_end if segment.orig_end is not None else segment.end))
        if (end_sec - start_sec) < min_active_sec:
            return None

        # Add a tiny 40ms margin on each side so word onsets/offsets are not clipped
        pad_start = max(0.0, start_sec - 0.04)
        pad_end = end_sec + 0.04

        try:
            with sf.SoundFile(str(vocals_path), "r") as f:
                sr = int(f.samplerate)
                total_frames = int(f.frames)
                s_idx = max(0, min(total_frames, int(round(pad_start * sr))))
                e_idx = max(s_idx, min(total_frames, int(round(pad_end * sr))))
                if e_idx - s_idx < int(min_active_sec * sr):
                    return None
                f.seek(s_idx)
                raw = f.read(e_idx - s_idx, dtype="float32")

            clip = np.mean(raw, axis=1) if raw.ndim > 1 else raw
            clip = np.asarray(clip, dtype=np.float32)
            clip = np.nan_to_num(clip, nan=0.0, posinf=0.0, neginf=0.0)
            if clip.size < int(min_active_sec * sr):
                return None

            # Remove DC offset
            clip = clip - float(np.mean(clip))

            # Gentle 75Hz high-pass filter to attenuate low rumble/explosions in donghua vocals
            if clip.size > 64 and sr > 200:
                try:
                    from scipy.signal import butter, sosfiltfilt

                    sos = butter(2, 75.0, btype="highpass", fs=float(sr), output="sos")
                    clip = sosfiltfilt(sos, clip).astype(np.float32, copy=False)
                except Exception:
                    pass

            # Frame-based active speech trimming (20ms frames)
            frame_len = max(1, int(0.02 * sr))
            n_frames = clip.size // frame_len
            if n_frames >= 5:
                framed = clip[: n_frames * frame_len].reshape(n_frames, frame_len)
                frame_rms = np.sqrt(np.mean(np.square(framed), axis=1) + 1e-12)
                max_f_rms = float(np.max(frame_rms))
                if max_f_rms < min_rms:
                    return None
                thresh = max(min_rms * 0.65, max_f_rms * 0.10)
                active_idx = np.flatnonzero(frame_rms >= thresh)
                if active_idx.size == 0:
                    return None
                f_start = max(0, int(active_idx[0]) - 2)
                f_end = min(n_frames, int(active_idx[-1]) + 3)
                clip = clip[f_start * frame_len : f_end * frame_len]

            active_dur = clip.size / float(sr)
            if active_dur < min_active_sec:
                return None

            overall_rms = float(np.sqrt(np.mean(np.square(clip)) + 1e-9))
            if overall_rms < min_rms:
                return None

            # If clip is longer than max_sec, pick the cleanest active-speech window within 3-8s
            max_samples = int(max_sec * sr)
            if clip.size > max_samples:
                clip = _select_cleanest_speech_window(
                    clip,
                    int(sr),
                    min_window_sec=min(ideal_min_sec, max_sec),
                    max_window_sec=max_sec,
                    target_window_sec=min(max_sec, max(ideal_min_sec, 6.5)),
                )
                active_dur = clip.size / float(sr)

            # Smooth 20ms head/tail fades
            fade_len = min(int(0.02 * sr), clip.size // 6)
            shaped = clip.copy()
            if fade_len > 1:
                shaped[:fade_len] *= np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
                shaped[-fade_len:] *= np.linspace(1.0, 0.0, fade_len, dtype=np.float32)

            # For short lines (0.75s-3.0s), repeat up to 3x with a brief pause to stabilize timbre cloning
            if active_dur < ideal_min_sec:
                pause = np.zeros(int(0.12 * sr), dtype=np.float32)
                blocks = [shaped]
                cur_dur = active_dur
                repeats = 1
                while cur_dur < ideal_min_sec and repeats < 3:
                    blocks.append(pause)
                    blocks.append(shaped)
                    cur_dur += 0.12 + active_dur
                    repeats += 1
                shaped = np.concatenate(blocks)[:max_samples]

            # Normalize peak to -1 dBFS (~0.89)
            peak = float(np.max(np.abs(shaped)))
            if peak > 1e-4:
                shaped = (shaped / peak) * 0.89

            out_dir = job_dir / "speakers" / "line_refs"
            out_dir.mkdir(parents=True, exist_ok=True)
            out_wav = out_dir / f"seg_{segment.id:04d}_ref.wav"
            sf.write(str(out_wav), shaped.astype(np.float32, copy=False), sr, subtype="PCM_16")
            return out_wav
        except Exception as exc:
            logger.debug("Per-line reference extraction skipped for segment #%s: %s", segment.id, exc)
            return None

    @staticmethod
    def _resolve_device() -> str:
        raw = str(getattr(settings, "voxcpm2_device", "auto") or "auto").strip().lower()
        if raw and raw != "auto":
            return raw
        try:
            import torch

            if torch.cuda.is_available():
                return "cuda"
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return "mps"
        except Exception:
            pass
        return "cpu"

    @staticmethod
    def _want_optimize(device: str) -> bool:
        if device != "cuda":
            return False
        mode = str(getattr(settings, "voxcpm2_optimize", "auto") or "auto").strip().lower()
        if mode in {"1", "true", "yes", "on"}:
            return True
        if mode in {"0", "false", "no", "off"}:
            return False
        # Default optimize=False on Windows to avoid Triton / MSVC torch.compile failures
        if os.name == "nt":
            return False
        return importlib.util.find_spec("triton") is not None

    def _get_executor(self) -> ThreadPoolExecutor:
        if self._executor is None:
            self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="voxcpm2-gpu")
        return self._executor

    async def _run_in_worker(self, fn: Callable[..., Any], *args: Any) -> Any:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._get_executor(), fn, *args)

    def _from_pretrained_safe(self, voxcpm_cls: Any, model_path: str, device: str, optimize: bool) -> Any:
        """Pass only supported kwargs to `VoxCPM.from_pretrained` without dropping `optimize` or `device`."""
        sig = inspect.signature(voxcpm_cls.from_pretrained)
        params = sig.parameters
        accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())

        kwargs: Dict[str, Any] = {}
        if accepts_var_kw or "load_denoiser" in params:
            kwargs["load_denoiser"] = False
        if accepts_var_kw or "optimize" in params:
            kwargs["optimize"] = optimize
        if device and (accepts_var_kw or "device" in params):
            kwargs["device"] = device
        return voxcpm_cls.from_pretrained(model_path, **kwargs)

    def _load_model_sync(self, force_no_optimize: bool = False) -> None:
        if self._model is not None:
            return
        try:
            from voxcpm import VoxCPM
        except ImportError as exc:
            raise RuntimeError(
                "VoxCPM2 package (`voxcpm`) is not installed. Run `pip install voxcpm soundfile` "
                "or switch TTS mode to Edge TTS (`edge_tts`)."
            ) from exc

        model_path = str(getattr(settings, "voxcpm2_model_path", "openbmb/VoxCPM2") or "openbmb/VoxCPM2")
        timesteps = int(getattr(settings, "voxcpm2_timesteps", 10) or 10)
        cfg_val = float(getattr(settings, "voxcpm2_cfg_value", 2.0) or 2.0)

        self._device = self._resolve_device()
        use_optimize = False if force_no_optimize else self._want_optimize(self._device)

        release_gpu_memory("pre-VoxCPM2 load")
        logger.info(
            "Loading VoxCPM2 model from '%s' (device=%s, optimize=%s, denoiser=off, timesteps=%d, cfg=%.2f, clone_per_line=%s)...",
            model_path,
            self._device,
            use_optimize,
            timesteps,
            cfg_val,
            _cfg_voxcpm_clone_per_line(),
        )
        if use_optimize:
            try:
                self._model = self._from_pretrained_safe(VoxCPM, model_path, self._device, optimize=True)
                self._optimized = True
            except Exception as exc:
                logger.warning(
                    "VoxCPM2 load with torch.compile failed (%s); retrying with optimize=False...",
                    exc,
                )
                partial = self._model
                self._model = None
                self._optimized = False
                unload_model_from_gpu(partial, stage="VoxCPM2 (retry)", reset_torch_compile=True)
                partial = None
                release_gpu_memory("VoxCPM2 (retry)", reset_torch_compile=True)
                self._model = self._from_pretrained_safe(VoxCPM, model_path, self._device, optimize=False)
        else:
            self._model = self._from_pretrained_safe(VoxCPM, model_path, self._device, optimize=False)
            self._optimized = False

    async def prepare_targets(
        self,
        targets: List[ResolvedVoiceTarget],
        job_dir: Path,
    ) -> None:
        for tgt in targets:
            if tgt.is_synthetic_preset_wav or tgt.mode == "edge":
                continue
            if not self._is_valid_wav(tgt.ref_wav_path):
                raise FileNotFoundError(
                    f"Missing or invalid reference audio for {tgt.display_label}: {tgt.ref_wav_path}"
                )
        await self._run_in_worker(self._load_model_sync)

    def _get_steps_per_sec(self) -> float:
        """Compute VoxCPM2 generation steps per second from the loaded model (default 6.25 steps/s)."""
        tts_model = getattr(self._model, "tts_model", None)
        if tts_model is None:
            return self.DEFAULT_STEPS_PER_SEC
        try:
            sr = float(getattr(tts_model, "sample_rate", 48000) or 48000)
            patch_size = float(getattr(tts_model, "patch_size", 4) or 4)
            decode_chunk = float(
                getattr(tts_model, "_decode_chunk_size", getattr(tts_model, "chunk_size", 1920)) or 1920
            )
            step_samples = patch_size * decode_chunk
            if step_samples > 0:
                rate = sr / step_samples
                if 1.0 <= rate <= 100.0:
                    return rate
        except Exception:
            pass
        return self.DEFAULT_STEPS_PER_SEC

    def _compute_dynamic_max_len(self, target_duration: float) -> Tuple[int, float]:
        """Compute a dynamic VoxCPM2 `max_len` step cap proportional to the segment's target duration."""
        steps_per_sec = self._get_steps_per_sec()
        margin = _cfg_voxcpm_max_len_margin()
        min_steps = _cfg_voxcpm_max_len_min_steps()
        safe_dur = max(0.35, float(target_duration))
        # Expected steps * safe margin (~1.5x-1.8x) + 3-step (~0.48s) onset/tail buffer
        computed = int(math.ceil(safe_dur * steps_per_sec * margin)) + 3
        max_len = max(min_steps, min(4096, computed))
        return max_len, steps_per_sec

    def _model_supports_generate_param(self, name: str) -> bool:
        """Inspect `self._model.generate` (and `_generate` when `**kwargs` forwards) for a parameter name."""
        assert self._model is not None
        sig = inspect.signature(self._model.generate)
        params = sig.parameters
        if name in params:
            return True
        accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        if not accepts_var_kw:
            return False
        inner_gen = getattr(self._model, "_generate", None)
        if callable(inner_gen):
            try:
                inner_params = inspect.signature(inner_gen).parameters
                return (name in inner_params) or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in inner_params.values()
                )
            except (TypeError, ValueError):
                return True
        return True

    def _model_supports_reference_wav_path(self) -> bool:
        """Return True iff the loaded VoxCPM model genuinely supports prompt-free `reference_wav_path` cloning."""
        if self._model is None or not self._model_supports_generate_param("reference_wav_path"):
            return False
        tts_model = getattr(self._model, "tts_model", None)
        if tts_model is not None:
            build_cache = getattr(tts_model, "build_prompt_cache", None)
            if callable(build_cache):
                try:
                    cache_params = inspect.signature(build_cache).parameters
                    if "reference_wav_path" not in cache_params and not any(
                        p.kind == inspect.Parameter.VAR_KEYWORD for p in cache_params.values()
                    ):
                        return False
                except (TypeError, ValueError):
                    pass
        return True

    def _resolve_cloning_timesteps(self, is_cloning: bool) -> int:
        """Resolve `inference_timesteps`: 12 by default (or configured default >= 10 for cloning)."""
        env_clone_steps = os.getenv("VOXCPM2_CLONE_TIMESTEPS", "").strip()
        if is_cloning and env_clone_steps:
            try:
                return max(10, int(env_clone_steps))
            except ValueError:
                pass
        raw_steps = getattr(settings, "voxcpm2_timesteps", None)
        try:
            configured = int(raw_steps) if raw_steps is not None else self.CLONE_DEFAULT_TIMESTEPS
        except (TypeError, ValueError):
            configured = self.CLONE_DEFAULT_TIMESTEPS
        if is_cloning:
            return configured if configured >= 10 else self.CLONE_DEFAULT_TIMESTEPS
        return max(8, configured)

    def _resolve_cloning_cfg(
        self,
        segment: TranscriptSegment,
        target: ResolvedVoiceTarget,
        is_cloning: bool,
    ) -> float:
        """Resolve `cfg_value`: 2.25 for strong speaker fidelity when no manual override is set."""
        env_clone_cfg = os.getenv("VOXCPM2_CLONE_CFG_VALUE", "").strip()
        base_cfg: float
        if is_cloning and env_clone_cfg:
            try:
                base_cfg = float(env_clone_cfg)
            except ValueError:
                base_cfg = self.CLONE_DEFAULT_CFG_VALUE
        else:
            raw_cfg = getattr(settings, "voxcpm2_cfg_value", None)
            try:
                configured_cfg = float(raw_cfg) if raw_cfg is not None else self.CLONE_DEFAULT_CFG_VALUE
            except (TypeError, ValueError):
                configured_cfg = self.CLONE_DEFAULT_CFG_VALUE
            # Upgrade legacy factory default 2.0 to 2.25 during voice cloning unless manually overridden
            if is_cloning and abs(configured_cfg - 2.0) < 1e-6:
                base_cfg = self.CLONE_DEFAULT_CFG_VALUE
            else:
                base_cfg = configured_cfg

        exp = float(segment.expressiveness if segment.expressiveness is not None else 0.5)
        exp_delta = 0.0 if abs(exp - 0.5) < 1e-3 else (0.5 - exp) * 0.5
        auto_cfg = 0.0 if (is_cloning or target.mode in {"custom", "bank"}) else float(target.auto_cfg_offset or 0.0)
        return round(min(3.2, max(1.3, base_cfg + exp_delta + auto_cfg)), 2)

    def _build_generate_kwargs(
        self,
        text: str,
        ref_wav_path: Optional[Path],
        cfg_value: float,
        timesteps: int,
        prompt_text: Optional[str] = None,
        max_len: Optional[int] = None,
    ) -> Dict[str, Any]:
        assert self._model is not None

        def _supports(name: str) -> bool:
            return self._model_supports_generate_param(name)

        kwargs: Dict[str, Any] = {"text": text}
        if _supports("cfg_value"):
            kwargs["cfg_value"] = cfg_value
        if _supports("inference_timesteps"):
            kwargs["inference_timesteps"] = timesteps
        if max_len is not None and _supports("max_len"):
            kwargs["max_len"] = int(max_len)
        if _supports("denoise"):
            kwargs["denoise"] = False
        if _supports("normalize"):
            # Keep Khmer Unicode intact instead of running CN/EN text normalization
            kwargs["normalize"] = False
        if _supports("retry_badcase"):
            kwargs["retry_badcase"] = True

        if ref_wav_path is not None:
            if self._model_supports_reference_wav_path():
                # Prompt-free timbre cloning: pass ONLY `reference_wav_path` so mismatched or
                # cross-lingual `prompt_text` cannot corrupt speaker identity.
                kwargs["reference_wav_path"] = str(ref_wav_path)
            elif _supports("prompt_wav_path") and _supports("prompt_text"):
                cleaned_prompt = (prompt_text or "").strip()
                if not cleaned_prompt:
                    raise RuntimeError(
                        f"VoxCPM `prompt_wav_path` cloning requires non-empty `prompt_text` for '{ref_wav_path.name}' "
                        "(refusing to pass empty prompt_text=\"\")."
                    )
                kwargs["prompt_wav_path"] = str(ref_wav_path)
                kwargs["prompt_text"] = cleaned_prompt
            else:
                raise RuntimeError(
                    "Installed `voxcpm` version does not support VoxCPM2 `reference_wav_path` / `prompt_wav_path`. "
                    "Upgrade to VoxCPM 2.0+: `pip install -U 'voxcpm>=2.0.0'`."
                )
        return kwargs

    @staticmethod
    def _coerce_audio_1d(wav: Any) -> Any:
        import numpy as np

        if hasattr(wav, "detach"):
            wav = wav.detach().cpu().float().numpy()
        arr = np.asarray(wav, dtype=np.float32)
        if arr.ndim > 1:
            arr = np.squeeze(arr)
            if arr.ndim > 1:
                arr = arr[0] if arr.shape[0] <= arr.shape[-1] else np.mean(arr, axis=-1)
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        if arr.size > 0:
            peak = float(np.max(np.abs(arr)))
            if peak > 1.0:
                arr = (arr / peak) * 0.98
        return arr

    def _run_model_generate(
        self,
        text: str,
        ref_wav_path: Optional[Path],
        cfg_value: float,
        timesteps: int,
        prompt_text: Optional[str] = None,
        max_len: Optional[int] = None,
        seed: Optional[int] = None,
    ) -> Any:
        import torch

        assert self._model is not None
        if seed is not None:
            torch.manual_seed(int(seed))
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(int(seed))
        kwargs = self._build_generate_kwargs(
            text,
            ref_wav_path,
            cfg_value,
            timesteps,
            prompt_text=prompt_text,
            max_len=max_len,
        )
        with torch.inference_mode():
            return self._model.generate(**kwargs)

    def _generate_sync(
        self,
        final_text: str,
        fallback_plain_text: str,
        ref_wav_path: Optional[Path],
        cfg_value: float,
        raw_out_path: Path,
        prompt_text: Optional[str] = None,
        max_len: Optional[int] = None,
        seed: Optional[int] = None,
    ) -> Tuple[float, bool, float]:
        import numpy as np

        assert self._model is not None
        base_timesteps = self._resolve_cloning_timesteps(is_cloning=ref_wav_path is not None)

        cleaned_prompt = (prompt_text or "").strip() or None
        wav = None
        try:
            try:
                wav = self._run_model_generate(
                    final_text,
                    ref_wav_path,
                    cfg_value,
                    base_timesteps,
                    prompt_text=cleaned_prompt,
                    max_len=max_len,
                    seed=seed,
                )
            except TypeError as exc:
                raise RuntimeError(
                    f"VoxCPM2 generate() parameter error ({exc}). "
                    "Ensure VoxCPM 2.0+ is installed: `pip install -U 'voxcpm>=2.0.0'`."
                ) from exc
            except Exception as exc:
                msg = str(exc).lower()
                if self._optimized:
                    logger.warning(
                        "VoxCPM2 generation failed with optimize=True (%s); reloading with optimize=False...",
                        exc,
                    )
                    self._unload_model_sync()
                    self._load_model_sync(force_no_optimize=True)
                    wav = self._run_model_generate(
                        final_text,
                        ref_wav_path,
                        cfg_value,
                        base_timesteps,
                        prompt_text=cleaned_prompt,
                        max_len=max_len,
                        seed=seed,
                    )
                elif "out of memory" in msg or "cuda" in msg:
                    logger.warning(
                        "VoxCPM2 hit GPU memory error (%s); clearing VRAM and retrying once...",
                        exc,
                    )
                    gc.collect()
                    empty_cuda_cache()
                    retry_steps = max(5, base_timesteps - 2)
                    wav = self._run_model_generate(
                        final_text,
                        ref_wav_path,
                        cfg_value,
                        retry_steps,
                        prompt_text=cleaned_prompt,
                        max_len=max_len,
                        seed=seed,
                    )
                else:
                    raise

            wav_np = self._coerce_audio_1d(wav)
            peak = float(np.max(np.abs(wav_np))) if wav_np.size > 0 else 0.0

            # If style prompt yielded empty/silent audio, retry once with plain Khmer text
            if (wav_np.size == 0 or peak < 1e-4) and fallback_plain_text and fallback_plain_text != final_text:
                logger.warning(
                    "VoxCPM2 produced silent/empty audio with style prompt; retrying plain Khmer text..."
                )
                wav = self._run_model_generate(
                    fallback_plain_text,
                    ref_wav_path,
                    cfg_value,
                    base_timesteps,
                    prompt_text=cleaned_prompt,
                    max_len=max_len,
                    seed=seed,
                )
                wav_np = self._coerce_audio_1d(wav)
                peak = float(np.max(np.abs(wav_np))) if wav_np.size > 0 else 0.0

            # If continuation prompt_text yielded silent audio, fall back cleanly to reference_wav_path-only mode (if supported)
            if (
                (wav_np.size == 0 or peak < 1e-4)
                and cleaned_prompt is not None
                and ref_wav_path is not None
                and self._model_supports_reference_wav_path()
            ):
                logger.warning(
                    "VoxCPM2 produced silent/empty audio with prompt_text continuation; retrying reference-only mode..."
                )
                wav = self._run_model_generate(
                    fallback_plain_text or final_text,
                    ref_wav_path,
                    cfg_value,
                    base_timesteps,
                    prompt_text=None,
                    max_len=max_len,
                    seed=seed,
                )
                wav_np = self._coerce_audio_1d(wav)
                peak = float(np.max(np.abs(wav_np))) if wav_np.size > 0 else 0.0

            if wav_np.size == 0 or peak < 1e-4:
                raise RuntimeError("VoxCPM2 generated empty or silent audio for this segment.")

            sample_rate = int(getattr(getattr(self._model, "tts_model", None), "sample_rate", 48000) or 48000)
            raw_out_path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(raw_out_path), wav_np, sample_rate, subtype="PCM_16")

            raw_duration = float(wav_np.size) / float(max(1, sample_rate))
            steps_per_sec = self._get_steps_per_sec()
            actual_steps = raw_duration * steps_per_sec
            hit_max_len = bool(max_len is not None and actual_steps >= max(1.0, float(max_len) - 0.5))
            return raw_duration, hit_max_len, actual_steps
        finally:
            wav = None
            self._generated_since_flush += 1
            if self._generated_since_flush >= _VOXCPM_CACHE_FLUSH_EVERY:
                self._generated_since_flush = 0
                empty_cuda_cache()

    async def _synthesize_edge_fallback(
        self,
        segment: TranscriptSegment,
        target: ResolvedVoiceTarget,
        job_dir: Path,
        base_wav: Path,
    ) -> float:
        """Lazily initialize `EdgeTTSProvider` and synthesize a single fallback segment cleanly."""
        if self._edge_fallback is None:
            self._edge_fallback = EdgeTTSProvider()
        if target.key not in self._edge_prepared_keys:
            await self._edge_fallback.prepare_targets([target], job_dir)
            self._edge_prepared_keys.add(target.key)
        await self._edge_fallback.synthesize_raw_base(segment, target, job_dir, base_wav)
        fb_info = await asyncio.to_thread(sf.info, str(base_wav))
        return float(fb_info.duration)

    async def synthesize_raw_base(
        self,
        segment: TranscriptSegment,
        target: ResolvedVoiceTarget,
        job_dir: Path,
        base_wav: Path,
    ) -> Path:
        raw_km = (segment.km_text or "").strip()
        if not raw_km:
            raise ValueError(f"Segment #{segment.id} Khmer text (`km_text`) cannot be empty.")
        km_clean = sanitize_khmer_text_for_tts(raw_km)
        if not km_clean:
            raise ValueError(f"Segment #{segment.id} Khmer text (`km_text`) cannot be empty.")

        raw_vp = (segment.voice_profile or "").strip()
        is_explicit_custom_or_bank = (
            target.mode in {"custom", "bank"}
            or target.key.startswith(("custom:", "bank:"))
            or raw_vp.startswith(("custom:", "bank:"))
        )

        style_ctrl = build_prosody_instruction(segment.emotion, segment.expressiveness)

        if target.mode == "bank" and not self._is_valid_wav(target.ref_wav_path):
            if not (target.voxcpm_design_prompt or "").strip():
                raise FileNotFoundError(
                    f"Voice Bank profile '{target.key}' is missing reference audio: {target.ref_wav_path}"
                )
            # Design the new voice once from a fixed sentence, then always clone that conditioned file.
            sample = sanitize_khmer_text_for_tts("សួស្តី ថ្ងៃនេះអាកាសធាតុល្អណាស់ ខ្ញុំចង់និយាយជាមួយអ្នកអំពីរឿងមួយ។")
            first = target.ref_wav_path.with_name("ref_untrimmed.wav")
            bank_max_len, _ = self._compute_dynamic_max_len(6.0)
            base_cfg_bank = self._resolve_cloning_cfg(segment, target, is_cloning=False)
            await self._run_in_worker(
                self._generate_sync,
                f"({target.voxcpm_design_prompt}){sample}",
                sample,
                None,
                base_cfg_bank,
                first,
                None,
                bank_max_len,
                None,
            )
            await condition_reference_voice_wav(first, target.ref_wav_path, sample_rate=44100, max_window_sec=10.0)
            first.unlink(missing_ok=True)
            target.prompt_text = sample
            vjson = target.ref_wav_path.with_name("voice.json")
            if vjson.is_file():
                try:
                    vmeta = json.loads(vjson.read_text(encoding="utf-8"))
                    vmeta["prompt_text"] = sample
                    vmeta["prompt_text_attempted"] = True
                    vmeta["ref_conditioned"] = True
                    vjson.write_text(json.dumps(vmeta, ensure_ascii=False, indent=2), encoding="utf-8")
                except Exception:
                    pass

        ref_to_use: Optional[Path] = target.ref_wav_path if self._is_valid_wav(target.ref_wav_path) else None
        cached_human_preset = job_dir / "speakers" / f"{target.key.replace(':', '_')}_vox_ref.wav"

        if is_explicit_custom_or_bank and ref_to_use is None:
            raise FileNotFoundError(
                f"Missing or unreadable reference audio for '{target.key}': {target.ref_wav_path}"
            )

        # Per-line character voice cloning: extract the exact character's clean vocal slice from
        # `stems/vocals_clean_ref.wav` (or `stems/vocals.wav`) unless another voice was selected.
        explicit_other_speaker = (
            raw_vp.startswith("clone:")
            and raw_vp.split(":", 1)[1].strip() != segment.speaker_id
        )
        if target.mode == "clone" and _cfg_voxcpm_clone_per_line() and not explicit_other_speaker:
            line_ref = await asyncio.to_thread(self._extract_line_ref_wav_sync, segment, job_dir)
            if self._is_valid_wav(line_ref):
                ref_to_use = line_ref

        if target.mode == "preset" and target.is_synthetic_preset_wav:
            if self._is_valid_wav(cached_human_preset):
                ref_to_use = cached_human_preset
            else:
                ref_to_use = None
                design_parts = [p for p in (target.voxcpm_design_prompt, style_ctrl) if p]
                style_ctrl = ", ".join(design_parts)
        elif ref_to_use is None:
            # Fallback to Voice Design when no reference WAV exists (e.g. switching from Edge voice)
            default_desc = (
                "natural clear Khmer female voice"
                if target.gender == 2
                else "natural clear Khmer male voice"
            )
            design_parts = [p for p in (default_desc, style_ctrl) if p]
            style_ctrl = ", ".join(design_parts)

        # Lazy format check before VoxCPM2 synthesis: convert any non-mono or non-WAV reference
        # automatically to clean 16-bit mono PCM WAV (5s-10s for custom/bank, 3s-8s for clone/preset).
        ref_was_modified = False
        if ref_to_use is not None:
            is_custom_or_bank_ref = target.mode in {"custom", "bank"}
            ref_max_sec = 10.0 if is_custom_or_bank_ref else self.REF_MAX_SEC
            ref_min_sec = 5.0 if is_custom_or_bank_ref else self.REF_MIN_SEC
            ref_to_use, ref_was_modified = await asyncio.to_thread(
                self._ensure_clean_voxcpm_ref_wav_sync,
                ref_to_use,
                job_dir,
                ref_min_sec,
                ref_max_sec,
                is_custom_or_bank_ref,
            )

        is_cloning = ref_to_use is not None
        cfg_val = self._resolve_cloning_cfg(segment, target, is_cloning=is_cloning)

        # Inspect loaded VoxCPM2 signature to choose prompt-free `reference_wav_path` vs `prompt_wav_path`.
        uses_reference_wav_path = bool(
            ref_to_use is not None and self._model is not None and self._model_supports_reference_wav_path()
        )
        prompt_text_to_use: Optional[str] = None

        if ref_to_use is not None:
            if uses_reference_wav_path:
                # Prompt-free timbre cloning: NEVER pass mismatched `prompt_text` or parenthesized style
                # descriptors that overwrite speaker identity.
                prompt_text_to_use = None
                if target.mode in {"custom", "bank", "clone"}:
                    style_ctrl = ""
            else:
                # Legacy `prompt_wav_path` mode: populate `prompt_text` accurately from `voice.json`
                # (auto-transcribing `ref.wav` with Faster-Whisper if missing); never pass "".
                if not ref_was_modified:
                    prompt_text_to_use = (
                        (target.prompt_text or "").strip()
                        or _read_voice_json_prompt_text(ref_to_use)
                        or None
                    )
                if not prompt_text_to_use:
                    transcribed = await asyncio.to_thread(transcribe_reference_prompt_text_sync, ref_to_use)
                    prompt_text_to_use = transcribed.strip() or None
                    if prompt_text_to_use:
                        target.prompt_text = prompt_text_to_use
                        for sidecar in (ref_to_use.with_name("voice.json"), ref_to_use.with_suffix(".voice.json")):
                            if sidecar.is_file():
                                try:
                                    vmeta = json.loads(sidecar.read_text(encoding="utf-8"))
                                    if isinstance(vmeta, dict):
                                        vmeta["prompt_text"] = prompt_text_to_use
                                        vmeta["prompt_text_attempted"] = True
                                        sidecar.write_text(
                                            json.dumps(vmeta, ensure_ascii=False, indent=2), encoding="utf-8"
                                        )
                                    break
                                except Exception:
                                    pass
                style_ctrl = ""
        else:
            auto_hint = (target.auto_style_hint or "").strip()
            if auto_hint:
                style_ctrl = ", ".join(p for p in (auto_hint, style_ctrl) if p)

        raw_slot_dur = float(segment.end) - float(segment.start)
        if raw_slot_dur > 0.05:
            target_duration = max(0.35, raw_slot_dur)
        else:
            target_duration = max(
                1.5,
                estimate_khmer_spoken_duration(
                    km_clean,
                    syllables_per_sec=settings.khmer_syllables_per_sec,
                    speed=float(segment.speed or 1.0),
                ),
            )

        max_len_steps, steps_per_sec = self._compute_dynamic_max_len(target_duration)
        max_len_sec = max_len_steps / max(0.1, steps_per_sec)
        guard_ratio = _cfg_voxcpm_duration_guard_ratio()
        max_allowed_dur = target_duration * guard_ratio

        final_text = f"({style_ctrl}){km_clean}" if style_ctrl else km_clean
        tmp_raw = base_wav.with_name(f"{base_wav.stem}_untrimmed.wav")
        tmp_raw.parent.mkdir(parents=True, exist_ok=True)

        logger.info(
            "[Stage 4] Seg #%s | profile=%s | engine=VoxCPM2 | ref=%s | prompt_text=%d",
            segment.id,
            target.key,
            str(ref_to_use) if ref_to_use is not None else "none",
            len(prompt_text_to_use or ""),
        )

        try:
            raw_dur, hit_max_len, actual_steps = await self._run_in_worker(
                self._generate_sync,
                final_text,
                km_clean,
                ref_to_use,
                cfg_val,
                tmp_raw,
                prompt_text_to_use,
                max_len_steps,
                None,
            )
        except Exception as exc:
            tmp_raw.unlink(missing_ok=True)
            if is_explicit_custom_or_bank:
                err_msg = (
                    f"VoxCPM2 voice cloning failed for Seg #{segment.id} "
                    f"(profile={target.key}, ref={ref_to_use}): {exc}"
                )
                logger.error(err_msg)
                raise RuntimeError(err_msg) from exc
            raise

        await trim_silence_and_normalize(tmp_raw, base_wav, sample_rate=48000)
        tmp_raw.unlink(missing_ok=True)

        gen_duration = float((await asyncio.to_thread(sf.info, str(base_wav))).duration)
        logger.info(
            "Stage 4 VoxCPM2 seg #%s: target_duration=%.2fs, max_len=%d steps (%.2fs cap), "
            "gen_duration=%.2fs (raw=%.2fs, steps=%.1f, hit_max_len=%s, ref=%s, cfg=%.2f)",
            segment.id,
            target_duration,
            max_len_steps,
            max_len_sec,
            gen_duration,
            raw_dur,
            actual_steps,
            hit_max_len,
            ref_to_use.name if ref_to_use is not None else "design",
            cfg_val,
        )

        # Duration sanity guard: detect hallucinated / runaway audio or hitting max_len without EOS
        if gen_duration > max_allowed_dur or hit_max_len:
            logger.warning(
                "Stage 4 VoxCPM2 duration guard triggered for seg #%s: "
                "target_duration=%.2fs, max_len=%d, gen_duration=%.2fs (raw=%.2fs, ratio=%.2fx vs %.2fx limit, hit_max_len=%s)",
                segment.id,
                target_duration,
                max_len_steps,
                gen_duration,
                raw_dur,
                gen_duration / max(0.05, target_duration),
                guard_ratio,
                hit_max_len,
            )

            retry_cfg = round(max(1.8 if is_explicit_custom_or_bank else 1.3, cfg_val - 0.25), 2)
            retry_seed = (int(segment.id) * 9973 + 1337) & 0x7FFFFFFF
            tmp_retry_raw = base_wav.with_name(f"{base_wav.stem}_retry_untrimmed.wav")
            tmp_retry_base = base_wav.with_name(f"{base_wav.stem}_retry_base.wav")

            retry_succeeded = False
            retry_gen_dur: Optional[float] = None
            retry_hit_max = False
            try:
                retry_prompt = None if uses_reference_wav_path else prompt_text_to_use
                logger.warning(
                    "Stage 4 VoxCPM2 retrying seg #%s once with adjusted params "
                    "(cfg=%.2f -> %.2f, seed=%d, plain_text=True, prompt_text=%d, max_len=%d)...",
                    segment.id,
                    cfg_val,
                    retry_cfg,
                    retry_seed,
                    len(retry_prompt or ""),
                    max_len_steps,
                )
                r_raw_dur, retry_hit_max, r_steps = await self._run_in_worker(
                    self._generate_sync,
                    km_clean,
                    km_clean,
                    ref_to_use,
                    retry_cfg,
                    tmp_retry_raw,
                    retry_prompt,
                    max_len_steps,
                    retry_seed,
                )
                await trim_silence_and_normalize(tmp_retry_raw, tmp_retry_base, sample_rate=48000)
                retry_gen_dur = float((await asyncio.to_thread(sf.info, str(tmp_retry_base))).duration)
                if retry_gen_dur <= max_allowed_dur and not retry_hit_max:
                    os.replace(tmp_retry_base, base_wav)
                    gen_duration = retry_gen_dur
                    retry_succeeded = True
                    logger.info(
                        "Stage 4 VoxCPM2 retry succeeded for seg #%s: target_duration=%.2fs, "
                        "max_len=%d, gen_duration=%.2fs (raw=%.2fs, steps=%.1f)",
                        segment.id,
                        target_duration,
                        max_len_steps,
                        retry_gen_dur,
                        r_raw_dur,
                        r_steps,
                    )
                else:
                    # Keep whichever VoxCPM2 attempt was shorter
                    if retry_gen_dur < gen_duration:
                        os.replace(tmp_retry_base, base_wav)
                        gen_duration = retry_gen_dur
            except Exception as retry_exc:
                logger.warning("Stage 4 VoxCPM2 retry failed for seg #%s: %s", segment.id, retry_exc)
            finally:
                tmp_retry_raw.unlink(missing_ok=True)
                tmp_retry_base.unlink(missing_ok=True)

            if not retry_succeeded:
                if is_explicit_custom_or_bank:
                    logger.warning(
                        "Stage 4 VoxCPM2: edge_tts fallback disabled for explicit custom/bank voice '%s' "
                        "(seg #%s, gen_duration=%.2fs vs target=%.2fs); preserving cloned VoxCPM2 output.",
                        target.key,
                        segment.id,
                        gen_duration,
                        target_duration,
                    )
                elif _cfg_voxcpm_fallback_to_edge_tts():
                    logger.warning(
                        "Stage 4 VoxCPM2 retry still exceeded guard for seg #%s "
                        "(target_duration=%.2fs, gen_duration=%.2fs, retry_duration=%s, hit_max_len=%s); "
                        "triggering edge_tts fallback.",
                        segment.id,
                        target_duration,
                        gen_duration,
                        f"{retry_gen_dur:.2f}s" if retry_gen_dur is not None else "failed",
                        retry_hit_max,
                    )
                    try:
                        fb_dur = await self._synthesize_edge_fallback(segment, target, job_dir, base_wav)
                        logger.info(
                            "Stage 4 edge_tts fallback succeeded for seg #%s: target_duration=%.2fs, gen_duration=%.2fs",
                            segment.id,
                            target_duration,
                            fb_dur,
                        )
                    except Exception as fb_exc:
                        logger.warning(
                            "Stage 4 edge_tts fallback failed for seg #%s (%s); keeping VoxCPM2 clip (%.2fs) "
                            "for Stage 5 hard clamping.",
                            segment.id,
                            fb_exc,
                            gen_duration,
                        )

        if target.mode == "preset" and target.is_synthetic_preset_wav and not cached_human_preset.exists():
            try:
                info = await asyncio.to_thread(sf.info, str(base_wav))
                if info.duration >= 1.4:
                    cached_human_preset.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(base_wav, cached_human_preset)
                    if not target.ref_wav_path.exists():
                        target.ref_wav_path.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(base_wav, target.ref_wav_path)
            except Exception:
                pass

        return base_wav

    def _unload_model_sync(self) -> None:
        model = self._model
        self._model = None
        self._optimized = False
        unload_model_from_gpu(model, stage="VoxCPM2", reset_torch_compile=True)
        model = None
        release_gpu_memory("VoxCPM2", reset_torch_compile=True)

    async def cleanup(self, targets: List[ResolvedVoiceTarget]) -> None:
        if self._edge_fallback is not None:
            try:
                await self._edge_fallback.cleanup(targets)
            except Exception:
                pass
            self._edge_fallback = None
            self._edge_prepared_keys.clear()
        executor = self._executor
        self._executor = None
        if executor is not None:
            try:
                loop = asyncio.get_running_loop()
                await loop.run_in_executor(executor, self._unload_model_sync)
            finally:
                executor.shutdown(wait=True)
                if self._model is not None:
                    self._unload_model_sync()
            release_gpu_memory()
        else:
            self._unload_model_sync()


class CambMARS8CloudProvider(BaseTTSProvider):
    """Option B1: Cloud Khmer Voice Cloning via CAMB.AI MARS8 (`camb-sdk` + REST fallback)."""

    PROVIDER_KEY = "cloud_camb"

    def __init__(self) -> None:
        if not settings.camb_api_key:
            raise ValueError(
                "CAMB_API_KEY is missing in `.env`. Add your CAMB.AI Studio API key to use MARS8 Cloud voice cloning."
            )
        self._sdk_client = None
        try:
            from camb.client import CambAI

            self._sdk_client = CambAI(api_key=settings.camb_api_key)
        except Exception as exc:
            logger.info("Using direct CAMB.AI REST client (SDK note: %s)", exc)

    def _clone_voice_sdk_sync(self, ref_path: Path, voice_name: str, gender: int) -> str:
        assert self._sdk_client is not None
        with open(ref_path, "rb") as ref_file:
            resp = self._sdk_client.voice_cloning.create_custom_voice(
                file=ref_file,
                voice_name=voice_name,
                gender=gender,
                description="KhmerDub Studio voice reference",
            )
        voice_id = getattr(resp, "voice_id", None) or (
            resp.get("voice_id") if isinstance(resp, dict) else None
        )
        if not voice_id:
            raise RuntimeError(f"CAMB.AI create_custom_voice did not return voice_id: {resp}")
        return str(voice_id)

    async def _clone_voice_rest(self, ref_path: Path, voice_name: str, gender: int) -> str:
        url = f"{settings.camb_api_base_url.rstrip('/')}/create-custom-voice"
        headers = {"x-api-key": settings.camb_api_key}
        async with httpx.AsyncClient(timeout=120.0) as client:
            with open(ref_path, "rb") as f:
                files = {"file": (ref_path.name, f, "audio/wav")}
                data = {
                    "voice_name": voice_name,
                    "gender": str(gender),
                    "description": "KhmerDub Studio speaker clone",
                }
                resp = await client.post(url, headers=headers, data=data, files=files)
                if resp.status_code >= 400:
                    raise RuntimeError(f"CAMB.AI voice clone error ({resp.status_code}): {resp.text[:400]}")
                payload = resp.json()
        voice_id = payload.get("voice_id")
        if not voice_id:
            raise RuntimeError(f"CAMB.AI REST voice cloning returned unexpected payload: {payload}")
        return str(voice_id)

    async def prepare_targets(
        self,
        targets: List[ResolvedVoiceTarget],
        job_dir: Path,
    ) -> None:
        seen_keys: set[str] = set()
        for tgt in targets:
            if tgt.key in seen_keys:
                continue
            seen_keys.add(tgt.key)
            if tgt.cloned_voice_ids is None:
                tgt.cloned_voice_ids = {}
            if tgt.cloned_voice_ids.get(self.PROVIDER_KEY):
                continue
            if not tgt.ref_wav_path.exists():
                raise FileNotFoundError(
                    f"Missing reference WAV for {tgt.display_label} ({tgt.ref_wav_path}). "
                    "Use Edge TTS, Local GPU VoxCPM2, or Original Speaker Clone / Custom Voice."
                )

            safe_slug = tgt.key.replace(":", "-").lower()[:24]
            voice_name = f"khmerdub-{job_dir.name[:6]}-{safe_slug}"
            logger.info("Enrolling CAMB.AI MARS8 voice for %s...", tgt.display_label)
            cloned_id: Optional[str] = None
            if self._sdk_client is not None:
                try:
                    cloned_id = await asyncio.to_thread(
                        self._clone_voice_sdk_sync,
                        tgt.ref_wav_path,
                        voice_name,
                        tgt.gender,
                    )
                except Exception as exc:
                    logger.warning("camb-sdk clone call fell back to REST (%s)", exc)
            if not cloned_id:
                cloned_id = await self._clone_voice_rest(tgt.ref_wav_path, voice_name, tgt.gender)
            tgt.cloned_voice_ids[self.PROVIDER_KEY] = cloned_id

    def _tts_sdk_sync(self, km_text: str, voice_id: str, user_instructions: str, raw_out: Path) -> None:
        from camb.client import save_stream_to_file
        from camb.types import StreamTtsOutputConfiguration

        assert self._sdk_client is not None
        vid: int | str = int(voice_id) if voice_id.isdigit() else voice_id
        kwargs: Dict[str, Any] = {
            "text": km_text,
            "voice_id": vid,
            "language": settings.camb_language_code,
            "speech_model": settings.camb_speech_model,
            "output_configuration": StreamTtsOutputConfiguration(format="wav"),
        }
        if user_instructions:
            kwargs["user_instructions"] = user_instructions
        try:
            stream = self._sdk_client.text_to_speech.tts(**kwargs)
            save_stream_to_file(stream, str(raw_out))
        except Exception:
            if "user_instructions" in kwargs:
                kwargs.pop("user_instructions", None)
                stream = self._sdk_client.text_to_speech.tts(**kwargs)
                save_stream_to_file(stream, str(raw_out))
            else:
                raise

    async def _tts_rest(self, km_text: str, voice_id: str, user_instructions: str, raw_out: Path) -> None:
        url = f"{settings.camb_api_base_url.rstrip('/')}/tts-stream"
        headers = {"x-api-key": settings.camb_api_key, "Content-Type": "application/json"}
        vid: int | str = int(voice_id) if voice_id.isdigit() else voice_id
        payload: Dict[str, Any] = {
            "text": km_text,
            "voice_id": vid,
            "language": settings.camb_language_code,
            "speech_model": settings.camb_speech_model,
            "output_configuration": {"format": "wav"},
        }
        if user_instructions:
            payload["user_instructions"] = user_instructions

        async with httpx.AsyncClient(timeout=120.0) as client:
            async with client.stream("POST", url, headers=headers, json=payload) as resp:
                if resp.status_code >= 400 and user_instructions:
                    payload.pop("user_instructions", None)
                elif resp.status_code >= 400:
                    body = await resp.aread()
                    raise RuntimeError(
                        f"CAMB.AI MARS8 TTS error ({resp.status_code}): {body.decode('utf-8', 'replace')[:400]}"
                    )
                else:
                    with open(raw_out, "wb") as out_f:
                        async for chunk in resp.aiter_bytes():
                            out_f.write(chunk)
                    return

            async with client.stream("POST", url, headers=headers, json=payload) as resp2:
                if resp2.status_code >= 400:
                    body = await resp2.aread()
                    raise RuntimeError(
                        f"CAMB.AI MARS8 TTS error ({resp2.status_code}): {body.decode('utf-8', 'replace')[:400]}"
                    )
                with open(raw_out, "wb") as out_f:
                    async for chunk in resp2.aiter_bytes():
                        out_f.write(chunk)

    async def synthesize_raw_base(
        self,
        segment: TranscriptSegment,
        target: ResolvedVoiceTarget,
        job_dir: Path,
        base_wav: Path,
    ) -> Path:
        voice_id = (target.cloned_voice_ids or {}).get(self.PROVIDER_KEY)
        if not voice_id:
            raise RuntimeError(f"Voice target {target.display_label} is missing CAMB.AI voice_id.")

        style_instr = build_prosody_instruction(segment.emotion, segment.expressiveness)
        tmp_raw = base_wav.with_name(f"{base_wav.stem}_untrimmed.wav")
        tmp_raw.parent.mkdir(parents=True, exist_ok=True)

        if self._sdk_client is not None:
            try:
                await asyncio.to_thread(
                    self._tts_sdk_sync,
                    segment.km_text.strip(),
                    voice_id,
                    style_instr,
                    tmp_raw,
                )
            except Exception as exc:
                logger.warning("camb-sdk tts fell back to REST (%s)", exc)
                await self._tts_rest(segment.km_text.strip(), voice_id, style_instr, tmp_raw)
        else:
            await self._tts_rest(segment.km_text.strip(), voice_id, style_instr, tmp_raw)

        await trim_silence_and_normalize(tmp_raw, base_wav, sample_rate=48000)
        tmp_raw.unlink(missing_ok=True)
        return base_wav

    async def cleanup(self, targets: List[ResolvedVoiceTarget]) -> None:
        if not settings.camb_cleanup_voices:
            return
        headers = {"x-api-key": settings.camb_api_key}
        base = settings.camb_api_base_url.rstrip("/")
        async with httpx.AsyncClient(timeout=30.0) as client:
            for tgt in targets:
                if not tgt.cloned_voice_ids:
                    continue
                vid = tgt.cloned_voice_ids.get(self.PROVIDER_KEY)
                if not vid:
                    continue
                try:
                    await client.delete(f"{base}/custom-voice/{vid}", headers=headers)
                    tgt.cloned_voice_ids.pop(self.PROVIDER_KEY, None)
                except Exception as exc:
                    logger.debug("Optional CAMB.AI voice cleanup skipped for %s: %s", vid, exc)


class ElevenLabsCloudProvider(BaseTTSProvider):
    """Option B2: Cloud Voice Cloning via ElevenLabs Instant Voice Cloning + Multilingual v3 TTS."""

    BASE_URL = "https://api.elevenlabs.io/v1"
    PROVIDER_KEY = "cloud_elevenlabs"

    def __init__(self) -> None:
        if not settings.elevenlabs_api_key:
            raise ValueError(
                "ELEVENLABS_API_KEY is missing in `.env`. Add your ElevenLabs API key or select Edge TTS."
            )

    async def prepare_targets(
        self,
        targets: List[ResolvedVoiceTarget],
        job_dir: Path,
    ) -> None:
        headers = {"xi-api-key": settings.elevenlabs_api_key}
        seen_keys: set[str] = set()
        async with httpx.AsyncClient(timeout=120.0) as client:
            for tgt in targets:
                if tgt.key in seen_keys:
                    continue
                seen_keys.add(tgt.key)
                if tgt.cloned_voice_ids is None:
                    tgt.cloned_voice_ids = {}
                if tgt.cloned_voice_ids.get(self.PROVIDER_KEY):
                    continue

                voice_name = f"khmerdub-{job_dir.name[:6]}-{tgt.key.replace(':', '-')}"
                with open(tgt.ref_wav_path, "rb") as f:
                    resp = await client.post(
                        f"{self.BASE_URL}/voices/add",
                        headers=headers,
                        data={"name": voice_name, "description": f"KhmerDub Studio ({tgt.display_label})"},
                        files=[("files", (tgt.ref_wav_path.name, f, "audio/wav"))],
                    )
                if resp.status_code >= 400:
                    raise RuntimeError(
                        f"ElevenLabs voice clone error ({resp.status_code}): {resp.text[:400]}"
                    )
                cloned_id = str(resp.json()["voice_id"])
                tgt.cloned_voice_ids[self.PROVIDER_KEY] = cloned_id

    async def synthesize_raw_base(
        self,
        segment: TranscriptSegment,
        target: ResolvedVoiceTarget,
        job_dir: Path,
        base_wav: Path,
    ) -> Path:
        voice_id = (target.cloned_voice_ids or {}).get(self.PROVIDER_KEY)
        if not voice_id:
            raise RuntimeError(f"Voice target {target.display_label} missing ElevenLabs voice_id.")

        emo = normalize_emotion(segment.emotion)
        exp = min(1.0, max(0.0, float(segment.expressiveness if segment.expressiveness is not None else 0.5)))
        emo_style_boost = {
            EmotionEnum.NEUTRAL: 0.0,
            EmotionEnum.SERIOUS: 0.05,
            EmotionEnum.SAD: 0.12,
            EmotionEnum.WHISPER: 0.10,
            EmotionEnum.HAPPY: 0.18,
            EmotionEnum.DRAMATIC: 0.24,
            EmotionEnum.EXCITED: 0.28,
        }.get(emo, 0.0)

        stability = round(min(0.85, max(0.20, 0.75 - 0.48 * exp)), 2)
        style_val = round(min(0.95, max(0.0, 0.10 + 0.55 * exp + emo_style_boost)), 2)

        tmp_mp3 = base_wav.with_name(f"{base_wav.stem}_untrimmed.mp3")
        tmp_mp3.parent.mkdir(parents=True, exist_ok=True)
        headers = {
            "xi-api-key": settings.elevenlabs_api_key,
            "Content-Type": "application/json",
            "Accept": "audio/mpeg",
        }
        payload = {
            "text": segment.km_text.strip(),
            "model_id": settings.elevenlabs_model_id,
            "voice_settings": {
                "stability": stability,
                "similarity_boost": 0.85,
                "style": style_val,
            },
        }
        async with httpx.AsyncClient(timeout=120.0) as client:
            resp = await client.post(
                f"{self.BASE_URL}/text-to-speech/{voice_id}",
                headers=headers,
                json=payload,
            )
            if resp.status_code >= 400:
                raise RuntimeError(f"ElevenLabs TTS error ({resp.status_code}): {resp.text[:400]}")
            tmp_mp3.write_bytes(resp.content)

        await trim_silence_and_normalize(tmp_mp3, base_wav, sample_rate=48000)
        tmp_mp3.unlink(missing_ok=True)
        return base_wav


class EdgeTTSProvider(BaseTTSProvider):
    """Option C: Free Microsoft Edge neural Khmer TTS (`edge-tts`). No API key and no GPU needed.

    Uses `km-KH-PisethNeural` (male) and `km-KH-SreymomNeural` (female) and adapts them to each
    actual character's vocal pitch/energy (speaker reference + per-line original vocal slice) as
    well as per-line emotion & expressiveness via Edge neural SSML prosody + FFmpeg DSP.
    """

    PROVIDER_KEY = "edge_tts"
    MAX_ATTEMPTS = 3

    def __init__(self) -> None:
        if importlib.util.find_spec("edge_tts") is None:
            raise ValueError("edge-tts is not installed. Run: pip install edge-tts")
        self._target_voices: Dict[str, str] = {}
        self._target_profiles: Dict[str, VocalCharacterProfile] = {}
        self._vocals_16k: Optional[tuple[Any, int]] = None
        self._vocals_median_rms: float = 0.0

    def _is_female_voice(self, voice: str) -> bool:
        low = (voice or "").lower()
        return "sreymom" in low or "female" in low

    def _pick_voice(self, segment: TranscriptSegment, target: ResolvedVoiceTarget) -> str:
        voice, _ = self._resolve_voice_and_explicit(segment, target)
        return voice

    def _resolve_voice_and_explicit(
        self,
        segment: TranscriptSegment,
        target: ResolvedVoiceTarget,
    ) -> tuple[str, bool]:
        raw_profile = (getattr(segment, "voice_profile", None) or "").strip()
        lower_profile = raw_profile.lower()

        if lower_profile.startswith("km-kh-"):
            return raw_profile, True
        if lower_profile.startswith("edge:"):
            return raw_profile.split(":", 1)[1].strip() or _cfg_edge_default_voice(), True
        if "sreymom" in lower_profile or "female" in lower_profile:
            return _cfg_edge_female_voice(), True
        if "piseth" in lower_profile or "male" in lower_profile:
            return _cfg_edge_male_voice(), True

        if target.mode == "edge" and target.key.startswith("edge:"):
            return target.key.split(":", 1)[1].strip() or _cfg_edge_default_voice(), True
        if target.mode == "preset":
            return (_cfg_edge_female_voice() if target.gender == 2 else _cfg_edge_male_voice()), True
        if target.mode == "bank":
            return (_cfg_edge_female_voice() if target.gender == 2 else _cfg_edge_male_voice()), True
        if target.key in self._target_voices:
            return self._target_voices[target.key], False
        if target.gender == 2:
            return _cfg_edge_female_voice(), False
        return _cfg_edge_default_voice(), False

    def _extract_segment_profile_sync(
        self,
        segment: TranscriptSegment,
        job_dir: Path,
    ) -> Optional[VocalCharacterProfile]:
        if not _cfg_edge_adapt_character():
            return None
        start_sec = max(0.0, float(segment.orig_start if segment.orig_start is not None else segment.start))
        end_sec = max(start_sec, float(segment.orig_end if segment.orig_end is not None else segment.end))
        if end_sec - start_sec < 0.22:
            return None

        if self._vocals_16k is not None:
            audio, sr = self._vocals_16k
            s_idx = max(0, int(start_sec * sr))
            e_idx = min(len(audio), int(end_sec * sr))
            if e_idx <= s_idx:
                return None
            return _analyze_vocal_character_sync(audio[s_idx:e_idx], sr, min_voiced_frames=6)

        for rel in ("stems/vocals_clean_ref.wav", "stems/vocals_16k.wav", "stems/vocals.wav"):
            v_path = job_dir / rel
            if not v_path.exists():
                continue
            try:
                with sf.SoundFile(str(v_path), "r") as f:
                    sr = int(f.samplerate)
                    s_idx = max(0, min(int(f.frames), int(start_sec * sr)))
                    e_idx = max(s_idx, min(int(f.frames), int(end_sec * sr)))
                    if e_idx - s_idx < int(0.22 * sr):
                        return None
                    f.seek(s_idx)
                    clip = f.read(e_idx - s_idx, dtype="float32")
                return _analyze_vocal_character_sync(clip, sr, min_voiced_frames=6)
            except Exception:
                return None
        return None

    def _resolve_character_edge_params(
        self,
        segment: TranscriptSegment,
        target: ResolvedVoiceTarget,
        seg_profile: Optional[VocalCharacterProfile],
    ) -> tuple[str, str, str, str]:
        """Compute character- and emotion-adapted `(voice, rate, pitch, volume)` for Edge TTS."""
        voice, is_explicit_voice = self._resolve_voice_and_explicit(segment, target)
        adapt = _cfg_edge_adapt_character()

        # Auto-adapt between Piseth and Sreymom per line when speaker cluster mixes genders
        if adapt and not is_explicit_voice and seg_profile and seg_profile.median_f0_hz is not None:
            if seg_profile.median_f0_hz >= 182.0:
                voice = _cfg_edge_female_voice()
            elif seg_profile.median_f0_hz <= 145.0:
                voice = _cfg_edge_male_voice()

        is_female = self._is_female_voice(voice)
        char_pitch_hz = 0
        char_rate_pct = 0
        char_vol_pct = 0

        if adapt:
            if target.mode == "preset" and target.key.startswith("preset:"):
                preset_id = target.key.split(":", 1)[1].strip()
                char_pitch_hz, char_rate_pct = _PRESET_EDGE_PROFILES.get(preset_id, (0, 0))
            else:
                plausible_min, plausible_max = (145.0, 340.0) if is_female else (75.0, 195.0)
                baseline_hz = _EDGE_VOICE_BASE_F0["female" if is_female else "male"]
                max_shift = 26 if is_female else 22

                char_f0: Optional[float] = None
                if (
                    seg_profile is not None
                    and seg_profile.median_f0_hz is not None
                    and plausible_min <= seg_profile.median_f0_hz <= plausible_max
                ):
                    char_f0 = seg_profile.median_f0_hz
                else:
                    tgt_prof = self._target_profiles.get(target.key)
                    if (
                        tgt_prof is not None
                        and tgt_prof.median_f0_hz is not None
                        and plausible_min <= tgt_prof.median_f0_hz <= plausible_max
                    ):
                        char_f0 = tgt_prof.median_f0_hz

                if char_f0 is not None:
                    char_pitch_hz = int(
                        round(max(-max_shift, min(max_shift, (char_f0 - baseline_hz) * 0.55)))
                    )

            if seg_profile is not None and self._vocals_median_rms > 1e-4 and seg_profile.rms > 0.0:
                rel_rms = seg_profile.rms / self._vocals_median_rms
                if rel_rms >= 1.45:
                    char_vol_pct += 5
                    char_rate_pct += 3
                elif rel_rms <= 0.50:
                    char_vol_pct -= 6

        emo = normalize_emotion(segment.emotion)
        exp = min(1.0, max(0.0, float(segment.expressiveness if segment.expressiveness is not None else 0.5)))
        exp_scale = 0.65 + 0.70 * exp
        e_pitch, e_rate, e_vol = _EMOTION_EDGE_PROSODY.get(emo, (0, 0, 0))

        base_pitch = _parse_signed_int_suffix(_cfg_edge_pitch(), "Hz")
        base_rate = _parse_signed_int_suffix(_cfg_edge_rate(), "%")
        base_vol = _parse_signed_int_suffix(_cfg_edge_volume(), "%")

        total_pitch = max(-40, min(40, base_pitch + char_pitch_hz + int(round(e_pitch * exp_scale))))
        total_rate = max(-35, min(45, base_rate + char_rate_pct + int(round(e_rate * exp_scale))))
        total_vol = max(-45, min(25, base_vol + char_vol_pct + int(round(e_vol * exp_scale))))

        return voice, f"{total_rate:+d}%", f"{total_pitch:+d}Hz", f"{total_vol:+d}%"

    async def prepare_targets(
        self,
        targets: List[ResolvedVoiceTarget],
        job_dir: Path,
    ) -> None:
        """Analyze speaker reference clips & load vocal stem for character-adaptive Edge TTS."""
        def _prepare_sync() -> None:
            import numpy as np

            male_voice = _cfg_edge_male_voice()
            female_voice = _cfg_edge_female_voice()
            default_voice = _cfg_edge_default_voice()

            if _cfg_edge_adapt_character() and self._vocals_16k is None:
                for rel in ("stems/vocals_clean_ref.wav", "stems/vocals_16k.wav", "stems/vocals.wav"):
                    v_path = job_dir / rel
                    if not v_path.exists():
                        continue
                    try:
                        # Skip preloading full stereo 48kHz stem; 16kHz mono is compact (~38MB for 20m)
                        if rel == "stems/vocals_16k.wav" or v_path.stat().st_size <= 80 * 1024 * 1024:
                            audio, sr = sf.read(str(v_path), dtype="float32")
                            mono = np.mean(audio, axis=1) if audio.ndim > 1 else audio
                            self._vocals_16k = (mono, int(sr))
                            active = mono[np.abs(mono) > 0.01]
                            if len(active) > 100:
                                self._vocals_median_rms = float(np.sqrt(np.mean(np.square(active))))
                        break
                    except Exception as exc:
                        logger.debug("Edge TTS vocals preload skipped (%s): %s", v_path, exc)

            for tgt in targets:
                if tgt.key in self._target_voices:
                    continue
                if tgt.mode == "edge" and tgt.key.startswith("edge:"):
                    chosen = tgt.key.split(":", 1)[1].strip() or default_voice
                    self._target_voices[tgt.key] = chosen
                    logger.info("Edge TTS explicit voice for %s -> %s", tgt.display_label, chosen)
                    continue
                if tgt.mode == "preset":
                    self._target_voices[tgt.key] = female_voice if tgt.gender == 2 else male_voice
                    continue
                if tgt.ref_wav_path and tgt.ref_wav_path.exists():
                    try:
                        audio, sr = sf.read(str(tgt.ref_wav_path), dtype="float32")
                        prof = _analyze_vocal_character_sync(audio, int(sr), min_voiced_frames=10)
                        if prof is not None:
                            self._target_profiles[tgt.key] = prof
                            if prof.median_f0_hz is not None:
                                chosen = female_voice if prof.median_f0_hz >= 165.0 else male_voice
                                self._target_voices[tgt.key] = chosen
                                is_fem = self._is_female_voice(chosen)
                                base_hz = _EDGE_VOICE_BASE_F0["female" if is_fem else "male"]
                                max_s = 26 if is_fem else 22
                                est_pitch = int(
                                    round(max(-max_s, min(max_s, (prof.median_f0_hz - base_hz) * 0.55)))
                                )
                                logger.info(
                                    "Edge TTS character profile for %s (median F0=%.1f Hz) -> %s (base pitch %+dHz)",
                                    tgt.display_label,
                                    prof.median_f0_hz,
                                    chosen,
                                    est_pitch if _cfg_edge_adapt_character() else 0,
                                )
                                continue
                    except Exception as exc:
                        logger.debug("Edge TTS F0 voice estimation skipped for %s: %s", tgt.display_label, exc)
                self._target_voices[tgt.key] = default_voice

        await asyncio.to_thread(_prepare_sync)

    async def synthesize_raw_base(
        self,
        segment: TranscriptSegment,
        target: ResolvedVoiceTarget,
        job_dir: Path,
        base_wav: Path,
    ) -> Path:
        import edge_tts

        text = (segment.km_text or "").strip()
        if not text:
            raise ValueError("Segment Khmer text (`km_text`) cannot be empty.")

        seg_profile = await asyncio.to_thread(self._extract_segment_profile_sync, segment, job_dir)
        voice, rate_str, pitch_str, volume_str = self._resolve_character_edge_params(
            segment, target, seg_profile
        )
        logger.info(
            "[Stage 4] Seg #%s | profile=%s | engine=edge_tts | ref=%s | prompt_text=%d",
            segment.id,
            target.key,
            str(target.ref_wav_path) if target.ref_wav_path else "none",
            len(target.prompt_text or ""),
        )
        base_wav.parent.mkdir(parents=True, exist_ok=True)
        tmp_mp3 = base_wav.with_name(f"{base_wav.stem}_{uuid.uuid4().hex[:6]}_untrimmed.mp3")

        last_exc: Optional[Exception] = None
        try:
            for attempt in range(1, self.MAX_ATTEMPTS + 1):
                try:
                    communicate = edge_tts.Communicate(
                        text,
                        voice,
                        rate=rate_str,
                        pitch=pitch_str,
                        volume=volume_str,
                    )
                    await communicate.save(str(tmp_mp3))
                    if tmp_mp3.exists() and tmp_mp3.stat().st_size > 0:
                        break
                    raise RuntimeError("Edge TTS returned no audio.")
                except Exception as exc:
                    last_exc = exc
                    logger.warning(
                        "Edge TTS attempt %d/%d failed for segment #%s (%s, pitch=%s, rate=%s): %s",
                        attempt,
                        self.MAX_ATTEMPTS,
                        segment.id,
                        voice,
                        pitch_str,
                        rate_str,
                        exc,
                    )
                    if attempt < self.MAX_ATTEMPTS:
                        await asyncio.sleep(1.0 * attempt)
            else:
                raise RuntimeError(
                    f"Edge TTS failed after {self.MAX_ATTEMPTS} attempts (check internet connection): {last_exc}"
                ) from last_exc

            await trim_silence_and_normalize(tmp_mp3, base_wav, sample_rate=48000)
            return base_wav
        finally:
            tmp_mp3.unlink(missing_ok=True)

    async def cleanup(self, targets: List[ResolvedVoiceTarget]) -> None:
        self._vocals_16k = None
        self._target_profiles.clear()


def create_tts_provider(mode: TTSModeEnum) -> BaseTTSProvider:
    """Factory instantiating the requested Khmer TTS / Voice Cloning engine."""
    mode_val = getattr(mode, "value", str(mode)).strip().lower()
    if mode == TTSModeEnum.EDGE_TTS or mode_val == "edge_tts":
        return EdgeTTSProvider()
    if mode == TTSModeEnum.LOCAL_VOXCPM2 or mode_val == "local_voxcpm2":
        return VoxCPM2LocalProvider()
    if mode == TTSModeEnum.CLOUD_CAMB or mode_val == "cloud_camb":
        return CambMARS8CloudProvider()
    if mode == TTSModeEnum.CLOUD_ELEVENLABS or mode_val == "cloud_elevenlabs":
        return ElevenLabsCloudProvider()
    raise ValueError(f"Unsupported TTS mode: {mode}")


def _base_cache_signature(
    segment: TranscriptSegment,
    target_key: str,
    tts_mode: TTSModeEnum,
    target: Optional[ResolvedVoiceTarget] = None,
) -> Dict[str, Any]:
    emo_str = segment.emotion.value if isinstance(segment.emotion, EmotionEnum) else str(segment.emotion)
    mode_val = getattr(tts_mode, "value", str(tts_mode))

    ref_wav_str = ""
    ref_wav_mtime_ns = 0
    ref_wav_size = 0
    if target is not None and target.ref_wav_path:
        try:
            ref_p = Path(target.ref_wav_path)
            if str(ref_p) not in {"", "."}:
                resolved_ref = ref_p.resolve()
                ref_wav_str = str(resolved_ref)
                if resolved_ref.is_file():
                    st = resolved_ref.stat()
                    ref_wav_mtime_ns = int(st.st_mtime_ns)
                    ref_wav_size = int(st.st_size)
        except OSError:
            ref_wav_str = str(target.ref_wav_path)

    if mode_val == "edge_tts":
        return {
            "km_text": (segment.km_text or "").strip(),
            "target_key": target_key,
            "ref_wav_path": ref_wav_str,
            "ref_wav_mtime_ns": ref_wav_mtime_ns,
            "ref_wav_size": ref_wav_size,
            "emotion": emo_str,
            "expressiveness": round(float(segment.expressiveness or 0.5), 2),
            "tts_mode": mode_val,
            "edge_rate": _cfg_edge_rate(),
            "edge_pitch": _cfg_edge_pitch(),
            "edge_volume": _cfg_edge_volume(),
            "edge_male_voice": _cfg_edge_male_voice(),
            "edge_female_voice": _cfg_edge_female_voice(),
            "edge_default_voice": _cfg_edge_default_voice(),
            "edge_adapt_character": _cfg_edge_adapt_character(),
            "edge_profile_ver": 3,
        }
    return {
        "km_text": sanitize_khmer_text_for_tts(segment.km_text or ""),
        "target_key": target_key,
        "ref_wav_path": ref_wav_str,
        "ref_wav_mtime_ns": ref_wav_mtime_ns,
        "ref_wav_size": ref_wav_size,
        "emotion": emo_str,
        "expressiveness": round(float(segment.expressiveness or 0.5), 2),
        "tts_mode": mode_val,
        "voxcpm_clone_per_line": _cfg_voxcpm_clone_per_line(),
        "orig_start": round(float(segment.orig_start if segment.orig_start is not None else segment.start), 3),
        "orig_end": round(float(segment.orig_end if segment.orig_end is not None else segment.end), 3),
        "auto_style_hint": (target.auto_style_hint or "").strip() if target is not None else "",
        "auto_cfg_offset": round(float(target.auto_cfg_offset or 0.0), 3) if target is not None else 0.0,
        "prompt_text": (target.prompt_text or "").strip() if target is not None else "",
        "voxcpm_profile_ver": 7,
    }


def _is_base_wav_cache_valid(
    base_wav: Path,
    segment: TranscriptSegment,
    target_key: str,
    tts_mode: TTSModeEnum,
    target: Optional[ResolvedVoiceTarget] = None,
) -> bool:
    meta_file = base_wav.with_suffix(".meta.json")
    if not base_wav.exists() or not meta_file.exists():
        return False
    try:
        saved = json.loads(meta_file.read_text(encoding="utf-8"))
        return saved == _base_cache_signature(segment, target_key, tts_mode, target=target)
    except Exception:
        return False


def _write_base_wav_cache_meta(
    base_wav: Path,
    segment: TranscriptSegment,
    target_key: str,
    tts_mode: TTSModeEnum,
    target: Optional[ResolvedVoiceTarget] = None,
) -> None:
    meta_file = base_wav.with_suffix(".meta.json")
    meta_file.write_text(
        json.dumps(_base_cache_signature(segment, target_key, tts_mode, target=target), ensure_ascii=False),
        encoding="utf-8",
    )


async def _apply_segment_prosody(
    segment: TranscriptSegment,
    base_wav: Path,
    final_wav: Path,
    job_dir: Path,
    target: Optional[ResolvedVoiceTarget] = None,
) -> None:
    """Render `final_wav` from `base_wav` using segment's pitch, speed, emotion, expressiveness & gain."""
    emo_str = segment.emotion.value if isinstance(segment.emotion, EmotionEnum) else str(segment.emotion)

    eff_pitch = float(segment.pitch_semitones or 0.0)
    eff_speed = float(segment.speed if segment.speed is not None else 1.0)
    if (
        target is not None
        and not target.is_explicit_voice
        and target.mode not in {"custom", "bank", "clone"}
    ):
        if eff_pitch == 0.0 and target.auto_pitch_semitones:
            eff_pitch = float(target.auto_pitch_semitones)
        if eff_speed == 1.0 and target.auto_speed and target.auto_speed != 1.0:
            eff_speed = float(target.auto_speed)

    _, dur_sec, peaks = await apply_prosody_dsp(
        raw_tts_wav=base_wav,
        output_wav=final_wav,
        emotion=emo_str,
        pitch_semitones=eff_pitch,
        speed=eff_speed,
        expressiveness=segment.expressiveness,
        gain_db=segment.gain_db,
        sample_rate=48000,
        peak_buckets=72,
    )
    segment.raw_tts_audio_relpath = base_wav.relative_to(job_dir).as_posix()
    segment.tts_audio_relpath = final_wav.relative_to(job_dir).as_posix()
    segment.tts_duration_sec = dur_sec
    segment.waveform_peaks = peaks
    segment.aligned_audio_relpath = None


async def synthesize_single_segment(
    segment: TranscriptSegment,
    speakers: List[SpeakerProfile],
    custom_voices: List[CustomVoiceProfile],
    tts_mode: TTSModeEnum,
    job_dir: Path,
    dsp_only: bool = False,
    voice_bank_folder_id: Optional[str] = None,
) -> TranscriptSegment:
    """Synthesize or re-render prosody for a single Khmer segment (powers instant 'Regenerate Clip' UI)."""
    if not (segment.km_text or "").strip():
        raise ValueError("Segment Khmer text (`km_text`) cannot be empty when regenerating a clip.")

    tts_dir = job_dir / "tts_segments"
    tts_dir.mkdir(parents=True, exist_ok=True)
    base_wav = tts_dir / f"seg_{segment.id:04d}_base.wav"
    final_wav = tts_dir / f"seg_{segment.id:04d}.wav"

    preset_cloud_cache = _load_job_preset_cloud_cache(job_dir)
    target = resolve_segment_voice_target(
        segment=segment,
        speakers=speakers,
        custom_voices=custom_voices,
        job_dir=job_dir,
        preset_cloud_cache=preset_cloud_cache,
        voice_bank_folder_id=voice_bank_folder_id,
    )

    if dsp_only and _is_base_wav_cache_valid(base_wav, segment, target.key, tts_mode, target=target):
        await _apply_segment_prosody(segment, base_wav, final_wav, job_dir, target=target)
        return segment

    provider = create_tts_provider(tts_mode)
    try:
        await provider.prepare_targets([target], job_dir)
        await provider.synthesize_raw_base(segment, target, job_dir, base_wav)
        _write_base_wav_cache_meta(base_wav, segment, target.key, tts_mode, target=target)
        _save_job_preset_cloud_cache(job_dir, preset_cloud_cache)
        await _apply_segment_prosody(segment, base_wav, final_wav, job_dir, target=target)
        return segment
    finally:
        await provider.cleanup([target])
        provider = None


async def run_khmer_voice_cloning(
    segments: List[TranscriptSegment],
    speakers: List[SpeakerProfile],
    tts_mode: TTSModeEnum,
    job_dir: Path,
    custom_voices: Optional[List[CustomVoiceProfile]] = None,
    on_progress: Optional[ProgressCallback] = None,
    voice_bank_folder_id: Optional[str] = None,
) -> List[TranscriptSegment]:
    """Synthesize all Khmer lines with multi-style voice selection and per-segment prosody/intonation."""
    custom_list = custom_voices or []
    preset_cloud_cache = _load_job_preset_cloud_cache(job_dir)
    tts_dir = job_dir / "tts_segments"
    tts_dir.mkdir(parents=True, exist_ok=True)
    mode_val = getattr(tts_mode, "value", str(tts_mode))

    cleaned_folder_id = (voice_bank_folder_id or "").strip() or None
    vocals_16k_cache: Optional[Tuple[Any, int]] = None
    bank_folder_candidates: Optional[List[Dict[str, Any]]] = None
    vocal_snr_windows: Optional[List[Dict[str, Any]]] = None
    if cleaned_folder_id:
        bank_folder_candidates = await asyncio.to_thread(_load_folder_match_candidates_sync, cleaned_folder_id)
        if bank_folder_candidates:
            vocals_16k_cache = await asyncio.to_thread(_preload_vocals_16k_sync, job_dir)
            vocal_snr_windows = await asyncio.to_thread(_load_job_vocal_snr_sync, job_dir)
            logger.info(
                "Stage 4 Auto-Detect Folder '%s' enabled (%d saved character voice(s) loaded).",
                cleaned_folder_id,
                len(bank_folder_candidates),
            )
        else:
            logger.info(
                "Stage 4 Auto-Detect Folder '%s' has no audio-backed voices; falling back to default cloning.",
                cleaned_folder_id,
            )

    active_pairs: List[tuple[TranscriptSegment, ResolvedVoiceTarget, bool]] = []
    targets_needing_synthesis: Dict[str, ResolvedVoiceTarget] = {}

    for seg in segments:
        if not (seg.km_text or "").strip():
            continue
        tgt = await asyncio.to_thread(
            resolve_segment_voice_target,
            segment=seg,
            speakers=speakers,
            custom_voices=custom_list,
            job_dir=job_dir,
            preset_cloud_cache=preset_cloud_cache,
            voice_bank_folder_id=cleaned_folder_id,
            vocals_16k_cache=vocals_16k_cache,
            bank_folder_candidates=bank_folder_candidates,
            vocal_snr_windows=vocal_snr_windows,
        )
        base_wav = tts_dir / f"seg_{seg.id:04d}_base.wav"
        cached = _is_base_wav_cache_valid(base_wav, seg, tgt.key, tts_mode, target=tgt)
        active_pairs.append((seg, tgt, cached))
        if not cached:
            targets_needing_synthesis.setdefault(tgt.key, tgt)

    vocals_16k_cache = None
    bank_folder_candidates = None

    if not active_pairs:
        return segments

    provider: Optional[BaseTTSProvider] = None
    target_list = list(targets_needing_synthesis.values())

    try:
        if target_list:
            provider = create_tts_provider(tts_mode)
            if on_progress:
                await on_progress(
                    64.0,
                    f"Initializing {mode_val} & preparing {len(target_list)} voice profile(s)...",
                )
            await provider.prepare_targets(target_list, job_dir)
            _save_job_preset_cloud_cache(job_dir, preset_cloud_cache)

        total = len(active_pairs)

        # Concurrent synthesis for Edge TTS so 20+ minute videos complete rapidly
        if tts_mode == TTSModeEnum.EDGE_TTS or mode_val == "edge_tts":
            sem = asyncio.Semaphore(_cfg_edge_concurrency())
            completed = 0

            async def _process_edge_segment(
                seg: TranscriptSegment,
                tgt: ResolvedVoiceTarget,
                is_cached: bool,
            ) -> None:
                nonlocal completed
                base_wav = tts_dir / f"seg_{seg.id:04d}_base.wav"
                final_wav = tts_dir / f"seg_{seg.id:04d}.wav"
                emo_label = seg.emotion.value if isinstance(seg.emotion, EmotionEnum) else str(seg.emotion)

                async with sem:
                    if not is_cached:
                        assert provider is not None
                        await provider.synthesize_raw_base(seg, tgt, job_dir, base_wav)
                        _write_base_wav_cache_meta(base_wav, seg, tgt.key, tts_mode, target=tgt)
                    await _apply_segment_prosody(seg, base_wav, final_wav, job_dir, target=tgt)

                completed += 1
                if on_progress and (completed % 5 == 0 or completed == total):
                    pct = 66.0 + (18.0 * (completed / max(1, total)))
                    await on_progress(
                        round(pct, 1),
                        f"Synthesizing Khmer Edge TTS ({completed}/{total} • {tgt.display_label} • {emo_label})...",
                    )

            await asyncio.gather(
                *(_process_edge_segment(seg, tgt, is_cached) for seg, tgt, is_cached in active_pairs)
            )
        else:
            for idx, (seg, tgt, is_cached) in enumerate(active_pairs, start=1):
                base_wav = tts_dir / f"seg_{seg.id:04d}_base.wav"
                final_wav = tts_dir / f"seg_{seg.id:04d}.wav"

                emo_label = seg.emotion.value if isinstance(seg.emotion, EmotionEnum) else str(seg.emotion)
                pct = 66.0 + (18.0 * (idx / max(1, total)))
                if not is_cached:
                    assert provider is not None
                    if on_progress:
                        await on_progress(
                            round(pct, 1),
                            f"Synthesizing Khmer line ({idx}/{total} • {tgt.display_label} • {emo_label})...",
                        )
                    await provider.synthesize_raw_base(seg, tgt, job_dir, base_wav)
                    _write_base_wav_cache_meta(base_wav, seg, tgt.key, tts_mode, target=tgt)
                else:
                    if on_progress:
                        await on_progress(
                            round(pct, 1),
                            f"Applying prosody & intonation DSP ({idx}/{total} • cached {tgt.display_label})...",
                        )

                await _apply_segment_prosody(seg, base_wav, final_wav, job_dir, target=tgt)

        for spk in speakers:
            if mode_val in spk.cloned_voice_ids:
                spk.cloned_voice_id = spk.cloned_voice_ids[mode_val]

        if on_progress:
            await on_progress(85.0, "All Khmer dubbed & prosody-shaped segments ready at 48kHz.")
        return segments
    finally:
        if provider is not None:
            await provider.cleanup(target_list)
            provider = None