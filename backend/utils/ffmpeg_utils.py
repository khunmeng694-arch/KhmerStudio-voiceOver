"""Async FFmpeg & FFprobe wrappers for extraction, filmstrip thumbnails, waveform peaks,
formant-preserving pitch/tempo prosody DSP, and subtitle filter escaping."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf

from backend.utils.logging_utils import get_logger

logger = get_logger("dubstudio.ffmpeg")


class FFmpegError(RuntimeError):
    """Raised when an FFmpeg or FFprobe command exits with a non-zero return code."""


_PROJECT_ROOT = Path(__file__).resolve().parents[2]


@lru_cache(maxsize=None)
def resolve_binary(name: str) -> Optional[str]:
    """Locate `ffmpeg` / `ffprobe` across env overrides, system PATH, and project-local `bin/`."""
    env_override = os.getenv(f"{name.upper()}_BINARY", "").strip()
    if env_override and Path(env_override).is_file():
        return env_override
    found = shutil.which(name)
    if found:
        return found

    names = [f"{name}.exe", name] if os.name == "nt" else [name]
    search_dirs = [
        _PROJECT_ROOT / "bin",
        _PROJECT_ROOT / ".venv" / ("Scripts" if os.name == "nt" else "bin"),
    ]
    for directory in search_dirs:
        for fname in names:
            candidate = directory / fname
            if candidate.is_file() and (os.name == "nt" or os.access(candidate, os.X_OK)):
                return str(candidate)
    return None


def _expose_local_ffmpeg_on_path() -> None:
    """Prepend project-local `bin/` to PATH so child processes (Demucs, librosa) find FFmpeg."""
    for name in ("ffmpeg", "ffprobe"):
        binary = resolve_binary(name)
        if binary and shutil.which(name) is None:
            bin_dir = str(Path(binary).parent)
            os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")


_expose_local_ffmpeg_on_path()


@lru_cache(maxsize=8)
def has_ffmpeg_filter(filter_name: str) -> bool:
    """Check whether the active FFmpeg binary includes a specific filter (e.g. `rubberband`, `ass`)."""
    ffmpeg_bin = resolve_binary("ffmpeg")
    if not ffmpeg_bin:
        return False
    try:
        res = subprocess.run(
            [ffmpeg_bin, "-hide_banner", "-filters"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10.0,
            check=False,
        )
        for line in res.stdout.splitlines():
            parts = line.strip().split()
            if len(parts) >= 2 and parts[1] == filter_name:
                return True
        return False
    except Exception:
        return False


@dataclass
class MediaMetadata:
    duration_sec: float
    width: int
    height: int
    fps: float
    has_audio: bool
    audio_sample_rate: int


def _run_cmd_sync(cmd: List[str], timeout_sec: Optional[float] = None) -> tuple[int, bytes, bytes]:
    """Blocking subprocess fallback used on Windows if a SelectorEventLoop is active."""
    try:
        res = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout_sec,
            check=False,
        )
        return res.returncode, res.stdout, res.stderr
    except subprocess.TimeoutExpired as exc:
        raise FFmpegError(f"Command timed out after {timeout_sec}s: {' '.join(cmd)}") from exc


async def run_cmd(cmd: List[str], timeout_sec: Optional[float] = None) -> tuple[str, str]:
    """Run an external binary asynchronously without blocking the FastAPI event loop."""
    if cmd and cmd[0] in {"ffmpeg", "ffprobe"}:
        binary = resolve_binary(cmd[0])
        if binary is None:
            if os.name == "nt":
                hint = (
                    "Install it (`winget install Gyan.FFmpeg`) "
                    f"or place `{cmd[0]}.exe` in {_PROJECT_ROOT / 'bin'}."
                )
            else:
                hint = (
                    "Install it (`sudo apt-get install ffmpeg`) "
                    f"or place a static build at {_PROJECT_ROOT / 'bin' / cmd[0]}."
                )
            raise FFmpegError(f"`{cmd[0]}` was not found. {hint}")
        cmd = [binary, *cmd[1:]]
    logger.debug("Executing command: %s", " ".join(cmd))
    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    except NotImplementedError:
        # Windows SelectorEventLoop (e.g. under certain reloaders) does not support subprocess pipes.
        returncode, stdout_bytes, stderr_bytes = await asyncio.to_thread(_run_cmd_sync, cmd, timeout_sec)
    else:
        try:
            stdout_bytes, stderr_bytes = await asyncio.wait_for(proc.communicate(), timeout=timeout_sec)
        except asyncio.TimeoutError as exc:
            proc.kill()
            await proc.communicate()
            raise FFmpegError(f"Command timed out after {timeout_sec}s: {' '.join(cmd)}") from exc
        returncode = proc.returncode

    stdout = stdout_bytes.decode("utf-8", errors="replace")
    stderr = stderr_bytes.decode("utf-8", errors="replace")

    if returncode != 0:
        tail = "\n".join(stderr.strip().splitlines()[-20:])
        raise FFmpegError(f"Command failed (exit {returncode}): {' '.join(cmd)}\n{tail}")
    return stdout, stderr


def _safe_float(value: object, default: float = 0.0) -> float:
    if value is None:
        return default
    try:
        parsed = float(value)  # type: ignore[arg-type]
        return parsed if parsed >= 0.0 else default
    except (TypeError, ValueError):
        return default


def _safe_int(value: object, default: int = 0) -> int:
    if value is None:
        return default
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default


async def probe_media(media_path: Path) -> MediaMetadata:
    """Inspect duration, video dimensions, framerate, and audio stream presence via ffprobe."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(media_path),
    ]
    stdout, _ = await run_cmd(cmd, timeout_sec=30.0)
    data = json.loads(stdout)

    fmt = data.get("format", {})
    duration_sec = _safe_float(fmt.get("duration"), 0.0)

    width = 0
    height = 0
    fps = 30.0
    has_audio = False
    audio_sr = 48000

    for stream in data.get("streams", []):
        codec_type = stream.get("codec_type")
        if codec_type == "video" and width == 0:
            width = _safe_int(stream.get("width"), 0)
            height = _safe_int(stream.get("height"), 0)
            r_frame_rate = str(stream.get("r_frame_rate") or "30/1")
            if "/" in r_frame_rate:
                num_s, den_s = r_frame_rate.split("/", 1)
                num = _safe_float(num_s, 0.0)
                den = _safe_float(den_s, 0.0)
                if num > 0 and den > 0:
                    fps = round(num / den, 3)
            elif r_frame_rate:
                parsed_fps = _safe_float(r_frame_rate, 0.0)
                if parsed_fps > 0:
                    fps = parsed_fps
            if duration_sec <= 0:
                duration_sec = _safe_float(stream.get("duration"), 0.0)
        elif codec_type == "audio" and not has_audio:
            has_audio = True
            audio_sr = _safe_int(stream.get("sample_rate"), 48000) or 48000
            if duration_sec <= 0:
                duration_sec = _safe_float(stream.get("duration"), 0.0)

    return MediaMetadata(
        duration_sec=round(duration_sec, 3),
        width=width,
        height=height,
        fps=fps,
        has_audio=has_audio,
        audio_sample_rate=audio_sr,
    )


async def probe_audio_duration(audio_path: Path) -> float:
    """Return exact duration of an audio file in seconds."""
    meta = await probe_media(audio_path)
    return meta.duration_sec


async def extract_full_audio(
    video_path: Path,
    output_wav: Path,
    sample_rate: int = 44100,
    channels: int = 2,
) -> Path:
    """Extract uncompressed PCM 16-bit WAV audio from input video."""
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        str(sample_rate),
        "-ac",
        str(channels),
        str(output_wav),
    ]
    await run_cmd(cmd)
    return output_wav


async def resample_wav(
    input_wav: Path,
    output_wav: Path,
    sample_rate: int = 16000,
    channels: int = 1,
) -> Path:
    """Convert WAV sample rate / channel count (e.g. 16kHz mono for Whisper & Diarization)."""
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(input_wav),
        "-acodec",
        "pcm_s16le",
        "-ar",
        str(sample_rate),
        "-ac",
        str(channels),
        str(output_wav),
    ]
    await run_cmd(cmd)
    return output_wav


async def generate_video_filmstrip(
    video_path: Path,
    filmstrip_dir: Path,
    duration_sec: float,
    max_thumbs: int = 44,
    thumb_height: int = 84,
) -> List[Dict[str, Any]]:
    """Extract evenly spaced JPEG video thumbnail frames for Track 1 of the NLE Timeline Editor."""
    filmstrip_dir.mkdir(parents=True, exist_ok=True)
    for old_file in filmstrip_dir.glob("thumb_*.jpg"):
        old_file.unlink(missing_ok=True)

    safe_dur = max(1.0, float(duration_sec or 1.0))
    target_count = min(max_thumbs, max(8, int(round(safe_dur / 2.2))))
    fps_val = max(0.05, target_count / safe_dur)
    out_pattern = filmstrip_dir / "thumb_%03d.jpg"

    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(video_path),
        "-vf",
        f"fps={fps_val:.6f},scale=-2:{int(thumb_height)}",
        "-frames:v",
        str(max_thumbs),
        "-q:v",
        "5",
        str(out_pattern),
    ]
    try:
        await run_cmd(cmd, timeout_sec=90.0)
    except Exception as exc:
        logger.warning("Filmstrip frame extraction warning (continuing without filmstrip): %s", exc)
        return []

    frames = sorted(filmstrip_dir.glob("thumb_*.jpg"))
    if not frames:
        return []

    step_sec = safe_dur / len(frames)
    return [
        {
            "index": idx,
            "filename": frame.name,
            "time_sec": round(idx * step_sec, 3),
            "span_sec": round(step_sec, 3),
        }
        for idx, frame in enumerate(frames)
    ]


def compute_waveform_peaks_sync(wav_path: Path, num_buckets: int = 72) -> List[float]:
    """Compute normalized peak/RMS blend waveform envelope `[0.0 .. 1.0]` for NLE timeline canvas rendering."""
    if not wav_path.exists() or num_buckets <= 0:
        return []
    try:
        info = sf.info(str(wav_path))
        total_frames = int(info.frames)
        if total_frames <= 0:
            return [0.0] * min(16, num_buckets)

        # Stream in blocks if file is large (e.g. multi-minute stereo background.wav)
        buckets = max(8, int(num_buckets))
        frames_per_bucket = max(1, total_frames // buckets)
        peaks: List[float] = []

        with sf.SoundFile(str(wav_path), "r") as f:
            for idx in range(buckets):
                read_len = frames_per_bucket if idx < buckets - 1 else max(1, total_frames - f.tell())
                chunk = f.read(read_len, dtype="float32", always_2d=True)
                if chunk.size == 0:
                    peaks.append(0.0)
                    continue
                mono = np.mean(chunk, axis=1) if chunk.shape[1] > 1 else chunk[:, 0]
                abs_peak = float(np.max(np.abs(mono)))
                rms = float(np.sqrt(np.mean(np.square(mono))))
                # Blend RMS and peak for visually informative speech/BGM waveform contours
                peaks.append(0.55 * abs_peak + 0.45 * min(1.0, rms * 2.2))

        max_val = max(peaks, default=0.0)
        if max_val > 1e-6:
            scale = max(max_val, 0.18)
            peaks = [round(min(1.0, p / scale), 3) for p in peaks]
        else:
            peaks = [0.0 for _ in peaks]
        return peaks
    except Exception as exc:
        logger.debug("Waveform peak extraction skipped for %s: %s", wav_path, exc)
        return []


async def compute_waveform_peaks(wav_path: Path, num_buckets: int = 72) -> List[float]:
    return await asyncio.to_thread(compute_waveform_peaks_sync, wav_path, num_buckets)


async def trim_silence_and_normalize(
    input_wav: Path,
    output_wav: Path,
    sample_rate: int = 48000,
) -> Path:
    """Trim leading/trailing dead silence from generated TTS audio and peak-normalize cleanly."""
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    af_chain = (
        "silenceremove=start_periods=1:start_duration=0.03:start_threshold=-45dB,"
        "areverse,"
        "silenceremove=start_periods=1:start_duration=0.04:start_threshold=-45dB,"
        "areverse,"
        "highpass=f=65,"
        "dynaudnorm=f=150:g=11:p=0.90"
    )
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(input_wav),
        "-af",
        af_chain,
        "-acodec",
        "pcm_s16le",
        "-ar",
        str(sample_rate),
        "-ac",
        "1",
        str(output_wav),
    ]
    await run_cmd(cmd)
    if not output_wav.exists() or output_wav.stat().st_size <= 1024:
        await resample_wav(input_wav, output_wav, sample_rate=sample_rate, channels=1)
    return output_wav


async def normalize_uploaded_reference_voice(
    input_audio_path: Path,
    output_wav: Path,
    max_duration_sec: float = 20.0,
) -> float:
    """Clean and convert a user-uploaded `.wav`/`.mp3`/`.m4a` voice sample to 48kHz mono PCM WAV."""
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    af_chain = (
        "silenceremove=start_periods=1:start_duration=0.05:start_threshold=-46dB,"
        "highpass=f=70,"
        "alimiter=limit=0.89:level=false"
    )
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(input_audio_path),
        "-vn",
        "-t",
        f"{max_duration_sec:.2f}",
        "-af",
        af_chain,
        "-acodec",
        "pcm_s16le",
        "-ar",
        "48000",
        "-ac",
        "1",
        str(output_wav),
    ]
    await run_cmd(cmd)
    if not output_wav.exists() or output_wav.stat().st_size <= 1024:
        await resample_wav(input_audio_path, output_wav, sample_rate=48000, channels=1)
    dur = await probe_audio_duration(output_wav)
    if dur < 0.8:
        raise ValueError("Uploaded custom voice sample is too short (< 0.8s of audible speech).")
    return round(dur, 3)


def build_atempo_filter(factor: float) -> str:
    """Build an FFmpeg `atempo` filter expression supporting arbitrary factors via stage chaining."""
    remaining = max(0.25, min(4.0, float(factor)))
    stages: List[str] = []
    while remaining > 2.0:
        stages.append("atempo=2.0")
        remaining /= 2.0
    while remaining < 0.5:
        stages.append("atempo=0.5")
        remaining /= 0.5
    stages.append(f"atempo={remaining:.5f}")
    return ",".join(stages)


def build_pitch_tempo_filter(
    pitch_semitones: float = 0.0,
    speed_factor: float = 1.0,
    sample_rate: int = 48000,
) -> List[str]:
    """Build formant-preserving pitch shift (`-6..+6` semitones) and speaking rate (`0.80x..1.30x`) filters.

    Uses `rubberband` (with formant preservation so vocals never sound chipmunk-like) when compiled into
    FFmpeg, falling back automatically to `asetrate` + `aresample` + `atempo`.
    """
    semi = min(6.0, max(-6.0, float(pitch_semitones or 0.0)))
    spd = min(2.0, max(0.5, float(speed_factor or 1.0)))

    need_pitch = abs(semi) >= 0.05
    need_speed = abs(spd - 1.0) >= 0.015

    if not need_pitch and not need_speed:
        return []

    pitch_ratio = 2.0 ** (semi / 12.0)

    if has_ffmpeg_filter("rubberband"):
        rb_args = ["transients=crisp", "pitchq=quality"]
        if need_pitch:
            rb_args.append("formant=preserved")
            rb_args.append(f"pitch={pitch_ratio:.6f}")
        if need_speed:
            rb_args.append(f"tempo={spd:.5f}")
        return [f"rubberband={':'.join(rb_args)}"]

    # Fallback when librubberband is not present: asetrate shifts pitch+tempo together,
    # then compensating atempo restores exact target duration cleanly.
    filters: List[str] = []
    if need_pitch:
        shifted_sr = int(round(sample_rate * pitch_ratio))
        compensated_tempo = spd / pitch_ratio
        filters.append(f"asetrate={shifted_sr}")
        filters.append(f"aresample={sample_rate}")
        if abs(compensated_tempo - 1.0) >= 0.01:
            filters.append(build_atempo_filter(compensated_tempo))
    elif need_speed:
        filters.append(build_atempo_filter(spd))
    return filters


def build_emotion_acoustic_filters(emotion: str, expressiveness: float = 0.5) -> List[str]:
    """Subtle studio EQ & dynamic contour polish tailored to the selected delivery emotion."""
    emo = (emotion or "Neutral").strip().lower()
    exp = min(1.0, max(0.0, float(expressiveness if expressiveness is not None else 0.5)))
    scale = 0.55 + 0.90 * exp  # 0.55x at exp=0 -> 1.45x at exp=1.0
    filters: List[str] = []

    if emo == "whisper":
        # Hushed breathy intimacy: attenuate low chest boom, add airy 4.2kHz breath presence
        filters.append("highpass=f=135")
        filters.append(f"equalizer=f=220:t=q:w=1.0:g={-3.5 * scale:.2f}")
        filters.append(f"equalizer=f=4200:t=q:w=0.9:g={3.0 * scale:.2f}")
    elif emo in {"happy", "excited"}:
        # Bright, upbeat smile clarity around 3.2kHz
        boost = (2.2 if emo == "excited" else 1.5) * scale
        filters.append(f"equalizer=f=3200:t=q:w=1.1:g={boost:.2f}")
    elif emo in {"serious", "dramatic"}:
        # Rich, authoritative chest resonance + crisp consonant definition
        low_boost = (2.1 if emo == "dramatic" else 1.4) * scale
        filters.append(f"equalizer=f=185:t=q:w=1.1:g={low_boost:.2f}")
        filters.append(f"equalizer=f=2800:t=q:w=1.2:g={1.2 * scale:.2f}")
    elif emo == "sad":
        # Softer, intimate warm high-frequency roll-off
        filters.append(f"equalizer=f=5200:t=q:w=0.9:g={-2.2 * scale:.2f}")

    # Low expressiveness (<0.30) applies gentle broadcast compression for steady, even cadence
    if exp < 0.30:
        filters.append("acompressor=threshold=-20dB:ratio=2.5:attack=12:release=140:makeup=1.2")

    return filters


async def apply_prosody_dsp(
    raw_tts_wav: Path,
    output_wav: Path,
    emotion: str = "Neutral",
    pitch_semitones: float = 0.0,
    speed: float = 1.0,
    expressiveness: float = 0.5,
    gain_db: float = 0.0,
    sample_rate: int = 48000,
    peak_buckets: int = 72,
) -> Tuple[Path, float, List[float]]:
    """Apply per-segment pitch, speaking rate, emotion acoustic shaping, and gain from `raw_tts_wav`."""
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    filters: List[str] = []
    filters.extend(
        build_pitch_tempo_filter(
            pitch_semitones=pitch_semitones,
            speed_factor=speed,
            sample_rate=sample_rate,
        )
    )
    filters.extend(build_emotion_acoustic_filters(emotion=emotion, expressiveness=expressiveness))

    gain = min(12.0, max(-12.0, float(gain_db or 0.0)))
    if abs(gain) >= 0.05:
        filters.append(f"volume={gain:+.2f}dB")

    # Always protect against digital clipping when positive EQ/gain is applied
    filters.append("alimiter=limit=0.95:level=false")
    af_chain = ",".join(filters)

    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(raw_tts_wav),
        "-af",
        af_chain,
        "-acodec",
        "pcm_s16le",
        "-ar",
        str(sample_rate),
        "-ac",
        "1",
        str(output_wav),
    ]
    try:
        await run_cmd(cmd)
    except FFmpegError as exc:
        # Safety fallback if a specific filter combination failed on unusual short clips
        logger.warning("Prosody filter chain fallback on %s (%s)", raw_tts_wav.name, exc)
        await resample_wav(raw_tts_wav, output_wav, sample_rate=sample_rate, channels=1)

    info = await asyncio.to_thread(sf.info, str(output_wav))
    dur_sec = round(float(info.duration), 3)
    peaks = await compute_waveform_peaks(output_wav, num_buckets=peak_buckets)
    return output_wav, dur_sec, peaks


def escape_ffmpeg_filter_path(path: Path) -> str:
    """Escape file paths for use inside single-quoted FFmpeg `ass='...'` / `subtitles='...'` filters."""
    raw = str(path.resolve()).replace("\\", "/")
    raw = raw.replace(":", "\\:")
    raw = raw.replace("[", "\\[").replace("]", "\\]")
    raw = raw.replace(",", "\\,").replace(";", "\\;")
    raw = raw.replace("'", r"'\\\''")
    return raw
