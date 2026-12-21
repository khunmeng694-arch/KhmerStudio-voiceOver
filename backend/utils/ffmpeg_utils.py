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
    silence_threshold_db: float = -48.0,
    pad_sec: float = 0.055,
    fade_sec: float = 0.015,
) -> Path:
    """Trim leading/trailing dead silence gently (-48dB), keeping >=55ms head/tail safety padding
    and a 15ms micro-fade so soft Khmer initial consonants (`ស`, `ហ`, `ផ`, `ខ`, `ឆ`) and word tails
    are not clipped."""
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    detect_dur = 0.005
    # `start_silence` includes the detection window; add `detect_dur + 0.002` so >= `pad_sec` (55ms) remains.
    keep_sil = max(0.055, float(pad_sec)) + detect_dur + 0.002
    thresh_db = float(silence_threshold_db)
    fade_d = max(0.005, float(fade_sec))
    af_chain = (
        f"silenceremove=start_periods=1:start_duration={detect_dur:.3f}:"
        f"start_threshold={thresh_db:.1f}dB:start_silence={keep_sil:.3f}:detection=peak,"
        "areverse,"
        f"silenceremove=start_periods=1:start_duration={detect_dur:.3f}:"
        f"start_threshold={thresh_db:.1f}dB:start_silence={keep_sil:.3f}:detection=peak,"
        "areverse,"
        "highpass=f=65,"
        "dynaudnorm=f=150:g=11:p=0.90,"
        f"afade=t=in:st=0:d={fade_d:.3f},"
        "areverse,"
        f"afade=t=in:st=0:d={fade_d:.3f},"
        "areverse"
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


def _parse_loudnorm_json(stderr: str) -> Optional[Dict[str, str]]:
    """Extract the JSON stats block emitted by FFmpeg `loudnorm=print_format=json`."""
    start_idx = stderr.rfind("{")
    end_idx = stderr.rfind("}")
    if start_idx == -1 or end_idx <= start_idx:
        return None
    try:
        parsed = json.loads(stderr[start_idx : end_idx + 1])
        if isinstance(parsed, dict) and "input_i" in parsed:
            return {str(k): str(v) for k, v in parsed.items()}
    except Exception:
        return None
    return None


def _select_cleanest_speech_window(
    audio: np.ndarray,
    sr: int,
    min_window_sec: float = 5.0,
    max_window_sec: float = 10.0,
    target_window_sec: float = 8.5,
) -> np.ndarray:
    """If `audio` exceeds `max_window_sec`, extract the cleanest active-speech window in `[min_window_sec, max_window_sec]`."""
    if sr <= 0 or audio.size == 0:
        return audio
    dur = audio.size / float(sr)
    if dur <= max_window_sec:
        return audio

    win_sec = max(min_window_sec, min(max_window_sec, target_window_sec))
    win_samples = min(audio.size, int(round(win_sec * sr)))
    step = max(1, int(round(0.25 * sr)))
    frame_len = max(1, int(round(0.02 * sr)))

    best_start = 0
    best_score = -1e9
    for start in range(0, audio.size - win_samples + 1, step):
        seg = audio[start : start + win_samples]
        n_frames = seg.size // frame_len
        if n_frames <= 0:
            continue
        framed = seg[: n_frames * frame_len].reshape(n_frames, frame_len)
        frame_rms = np.sqrt(np.mean(np.square(framed), axis=1) + 1e-12)
        # -38 dBFS active speech threshold (~0.0126)
        active_mask = frame_rms >= 0.0126
        active_ratio = float(np.mean(active_mask))
        if np.any(active_mask):
            voiced_rms = frame_rms[active_mask]
            med_rms = float(np.median(voiced_rms))
            cv_rms = float(np.std(voiced_rms) / (med_rms + 1e-6))
        else:
            med_rms = float(np.median(frame_rms))
            cv_rms = 2.0
        clip_ratio = float(np.mean(np.abs(seg) >= 0.98))
        # Favor continuous clean speech with steady vocal energy and minimal clipping
        score = (active_ratio * 2.5) + min(0.30, med_rms) - (cv_rms * 0.25) - (clip_ratio * 6.0)
        if score > best_score:
            best_score = score
            best_start = start

    sliced = audio[best_start : best_start + win_samples].copy()
    fade_len = min(int(0.015 * sr), sliced.size // 8)
    if fade_len > 1:
        sliced[:fade_len] *= np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
        sliced[-fade_len:] *= np.linspace(1.0, 0.0, fade_len, dtype=np.float32)
    return sliced


def condition_reference_voice_wav_sync(
    input_audio_path: Path,
    output_wav: Path,
    sample_rate: int = 44100,
    silence_threshold_db: float = -42.0,
    min_window_sec: float = 5.0,
    max_window_sec: float = 10.0,
    target_lufs: float = -18.0,
) -> float:
    """Condition a Custom Voice / Voice Bank `ref.wav` for high-fidelity VoxCPM2 zero-shot cloning:

    1. Trim leading & trailing silence at `-42dB` with 70Hz rumble high-pass (`24kHz`/`44.1kHz`/`48kHz` 16-bit mono PCM WAV).
    2. Clamp long recordings to the cleanest `5–10s` speech window.
    3. Normalize integrated loudness to `-18 LUFS` (two-pass linear `loudnorm` with safe fallback).
    """
    import tempfile

    ffmpeg_bin = resolve_binary("ffmpeg")
    if ffmpeg_bin is None:
        raise FFmpegError("`ffmpeg` was not found; cannot condition reference voice WAV.")

    src = Path(input_audio_path).resolve()
    dst = Path(output_wav).resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Reference voice input not found: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)

    sr = int(sample_rate) if int(sample_rate) in {24000, 44100, 48000} else 44100
    thresh_db = float(silence_threshold_db)

    with tempfile.TemporaryDirectory(prefix="khmerdub_ref_cond_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        trimmed_wav = tmp_root / "trimmed.wav"
        windowed_wav = tmp_root / "windowed.wav"
        normalized_wav = tmp_root / "normalized.wav"

        # Step 1: High-pass + trim leading & trailing silence at -42dB (keep 30ms safety margin)
        trim_af = (
            "highpass=f=70,"
            f"silenceremove=start_periods=1:start_duration=0.03:start_threshold={thresh_db:.1f}dB:start_silence=0.035:detection=peak,"
            "areverse,"
            f"silenceremove=start_periods=1:start_duration=0.03:start_threshold={thresh_db:.1f}dB:start_silence=0.035:detection=peak,"
            "areverse"
        )
        rc, _, _ = _run_cmd_sync(
            [
                ffmpeg_bin,
                "-y",
                "-i",
                str(src),
                "-vn",
                "-af",
                trim_af,
                "-acodec",
                "pcm_s16le",
                "-ar",
                str(sr),
                "-ac",
                "1",
                str(trimmed_wav),
            ],
            timeout_sec=60.0,
        )

        # Fallback if silence removal stripped a quiet sample below 0.5s
        use_fallback_decode = rc != 0 or not trimmed_wav.is_file() or trimmed_wav.stat().st_size <= 1024
        if not use_fallback_decode:
            try:
                if float(sf.info(str(trimmed_wav)).duration) < 0.5:
                    use_fallback_decode = True
            except Exception:
                use_fallback_decode = True

        if use_fallback_decode:
            rc2, _, stderr2 = _run_cmd_sync(
                [
                    ffmpeg_bin,
                    "-y",
                    "-i",
                    str(src),
                    "-vn",
                    "-af",
                    "highpass=f=70",
                    "-acodec",
                    "pcm_s16le",
                    "-ar",
                    str(sr),
                    "-ac",
                    "1",
                    str(trimmed_wav),
                ],
                timeout_sec=60.0,
            )
            if rc2 != 0 or not trimmed_wav.is_file():
                raise FFmpegError(
                    f"Failed to decode reference voice audio {src.name}: {stderr2.decode('utf-8', 'replace')[-300:]}"
                )

        # Step 2: Clamp to the cleanest 5–10s speech window if longer than max_window_sec
        audio_np, actual_sr = sf.read(str(trimmed_wav), dtype="float32")
        if audio_np.ndim > 1:
            audio_np = np.mean(audio_np, axis=1)
        audio_np = np.nan_to_num(audio_np, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)
        if audio_np.size / float(max(1, actual_sr)) > max_window_sec:
            selected = _select_cleanest_speech_window(
                audio_np,
                int(actual_sr),
                min_window_sec=min_window_sec,
                max_window_sec=max_window_sec,
                target_window_sec=min(max_window_sec, max(min_window_sec, 8.5)),
            )
            sf.write(str(windowed_wav), selected, int(actual_sr), subtype="PCM_16")
            src_for_norm = windowed_wav
        else:
            src_for_norm = trimmed_wav

        # Step 3: Loudness normalize to -18 LUFS (two-pass linear loudnorm for zero dynamic pumping)
        lufs_str = f"{float(target_lufs):.1f}"
        norm_ok = False
        if has_ffmpeg_filter("loudnorm"):
            _, _, meas_err = _run_cmd_sync(
                [
                    ffmpeg_bin,
                    "-hide_banner",
                    "-y",
                    "-i",
                    str(src_for_norm),
                    "-af",
                    f"loudnorm=I={lufs_str}:TP=-1.5:LRA=11:print_format=json",
                    "-f",
                    "null",
                    "-",
                ],
                timeout_sec=60.0,
            )
            stats = _parse_loudnorm_json(meas_err.decode("utf-8", errors="replace"))
            if stats and stats.get("input_i", "").lower() not in {"", "-inf", "inf", "nan"}:
                try:
                    in_i = float(stats["input_i"])
                    in_tp = float(stats["input_tp"])
                    in_lra = float(stats["input_lra"])
                    in_thresh = float(stats["input_thresh"])
                    offset = float(stats["target_offset"])
                    if all(np.isfinite(v) for v in (in_i, in_tp, in_lra, in_thresh, offset)):
                        ln_af = (
                            f"loudnorm=I={lufs_str}:TP=-1.5:LRA=11:"
                            f"measured_I={in_i:.2f}:measured_TP={in_tp:.2f}:"
                            f"measured_LRA={in_lra:.2f}:measured_thresh={in_thresh:.2f}:"
                            f"offset={offset:.2f}:linear=true:print_format=summary"
                        )
                        rc_ln, _, _ = _run_cmd_sync(
                            [
                                ffmpeg_bin,
                                "-y",
                                "-i",
                                str(src_for_norm),
                                "-af",
                                ln_af,
                                "-acodec",
                                "pcm_s16le",
                                "-ar",
                                str(sr),
                                "-ac",
                                "1",
                                str(normalized_wav),
                            ],
                            timeout_sec=60.0,
                        )
                        if rc_ln == 0 and normalized_wav.is_file() and normalized_wav.stat().st_size > 1024:
                            norm_ok = True
                except (KeyError, ValueError):
                    norm_ok = False

            if not norm_ok:
                rc_ln1, _, _ = _run_cmd_sync(
                    [
                        ffmpeg_bin,
                        "-y",
                        "-i",
                        str(src_for_norm),
                        "-af",
                        f"loudnorm=I={lufs_str}:TP=-1.5:LRA=11",
                        "-acodec",
                        "pcm_s16le",
                        "-ar",
                        str(sr),
                        "-ac",
                        "1",
                        str(normalized_wav),
                    ],
                    timeout_sec=60.0,
                )
                if rc_ln1 == 0 and normalized_wav.is_file() and normalized_wav.stat().st_size > 1024:
                    norm_ok = True

        final_src = normalized_wav if norm_ok else src_for_norm
        tmp_dst = dst.with_name(f".{dst.stem}_cond_tmp.wav")
        shutil.copy2(final_src, tmp_dst)
        os.replace(tmp_dst, dst)

    dur = float(sf.info(str(dst)).duration)
    return round(dur, 3)


def ensure_clean_mono_ref_wav_sync(
    ref_wav: Path,
    output_wav: Optional[Path] = None,
    sample_rate: int = 44100,
    silence_threshold_db: float = -42.0,
    min_window_sec: float = 5.0,
    max_window_sec: float = 10.0,
    target_lufs: float = -18.0,
) -> Tuple[Path, bool]:
    """Lazily verify that `ref_wav` is a clean 16-bit mono PCM WAV (24kHz/44.1kHz/48kHz, <= `max_window_sec`).

    If the file is non-WAV, stereo/multi-channel, non-PCM_16, unusual sample rate, or longer than
    `max_window_sec`, converts it via FFmpeg to clean mono PCM WAV (`-42dB` silence trim, `5–10s`, `-18 LUFS`).
    Raises `FileNotFoundError` if missing or unreadable.
    """
    src = Path(ref_wav)
    if not src.is_file() or src.stat().st_size <= 44:
        raise FileNotFoundError(f"Reference voice audio missing or empty: {src}")

    needs_conversion = False
    reason = ""
    try:
        info = sf.info(str(src))
        if info.format != "WAV":
            needs_conversion = True
            reason = f"format={info.format}"
        elif info.subtype != "PCM_16":
            needs_conversion = True
            reason = f"subtype={info.subtype}"
        elif int(info.channels) != 1:
            needs_conversion = True
            reason = f"channels={info.channels}"
        elif int(info.samplerate) not in {24000, 44100, 48000}:
            needs_conversion = True
            reason = f"samplerate={info.samplerate}"
        elif float(info.duration) > float(max_window_sec) + 0.05:
            needs_conversion = True
            reason = f"duration={info.duration:.2f}s > {max_window_sec:.1f}s"
        elif float(info.duration) < 0.25:
            raise FileNotFoundError(
                f"Reference voice audio is too short/unreadable ({info.duration:.2f}s): {src}"
            )
    except FileNotFoundError:
        raise
    except Exception as exc:
        needs_conversion = True
        reason = f"non-WAV or unreadable header ({exc})"

    if not needs_conversion:
        return src, False

    dst = Path(output_wav) if output_wav is not None else (
        src if src.suffix.lower() == ".wav" else src.with_suffix(".wav")
    )
    logger.info(
        "Lazy reference voice conversion for %s (%s) -> clean %dHz 16-bit mono PCM WAV (%s)",
        src.name,
        reason,
        int(sample_rate),
        dst.name,
    )
    try:
        dur = condition_reference_voice_wav_sync(
            input_audio_path=src,
            output_wav=dst,
            sample_rate=sample_rate,
            silence_threshold_db=silence_threshold_db,
            min_window_sec=min_window_sec,
            max_window_sec=max_window_sec,
            target_lufs=target_lufs,
        )
        check = sf.info(str(dst))
        if check.format != "WAV" or int(check.channels) != 1 or float(dur) < 0.25:
            raise FileNotFoundError(f"Converted reference voice is invalid or empty: {dst}")
    except FileNotFoundError:
        raise
    except Exception as exc:
        raise FileNotFoundError(
            f"Reference voice audio '{src}' is unreadable and could not be converted to mono WAV: {exc}"
        ) from exc

    return dst, True


async def condition_reference_voice_wav(
    input_audio_path: Path,
    output_wav: Path,
    sample_rate: int = 44100,
    silence_threshold_db: float = -42.0,
    min_window_sec: float = 5.0,
    max_window_sec: float = 10.0,
    target_lufs: float = -18.0,
) -> float:
    """Async wrapper for `condition_reference_voice_wav_sync`."""
    return await asyncio.to_thread(
        condition_reference_voice_wav_sync,
        input_audio_path,
        output_wav,
        sample_rate,
        silence_threshold_db,
        min_window_sec,
        max_window_sec,
        target_lufs,
    )


async def normalize_uploaded_reference_voice(
    input_audio_path: Path,
    output_wav: Path,
    max_duration_sec: float = 10.0,
    sample_rate: int = 44100,
) -> float:
    """Condition and convert a user-uploaded `.wav`/`.mp3`/`.m4a`/`.ogg`/`.webm` voice sample to a -18 LUFS 44.1kHz (or 24kHz) 16-bit mono PCM WAV."""
    dur = await condition_reference_voice_wav(
        input_audio_path=input_audio_path,
        output_wav=output_wav,
        sample_rate=sample_rate,
        silence_threshold_db=-42.0,
        min_window_sec=5.0,
        max_window_sec=min(10.0, max(5.0, float(max_duration_sec or 10.0))),
        target_lufs=-18.0,
    )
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
    """Escape file paths for use inside single-quoted FFmpeg `ass='...'` / `subtitles='...'` filters.

    Converts Windows backslashes to forward slashes and escapes filtergraph/option metacharacters
    (`:`, `[`, `]`, `,`, `;`, `=`, and `'`) so paths like `C:\\Users\\...\\subtitles_km.ass` parse
    reliably across both `-vf` and `-filter_complex` on Windows and POSIX.
    """
    raw = str(path.resolve()).replace("\\", "/")
    raw = raw.replace(":", "\\:")
    raw = raw.replace("[", "\\[").replace("]", "\\]")
    raw = raw.replace(",", "\\,").replace(";", "\\;")
    raw = raw.replace("=", "\\=")
    raw = raw.replace("'", r"'\\\''")
    return raw
