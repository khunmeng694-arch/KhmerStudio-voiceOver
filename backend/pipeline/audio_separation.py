"""Stage 1: Audio Extraction, Timeline Video Filmstrip Generation & Demucs Stem Separation."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import math
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional

import numpy as np
import soundfile as sf

from backend.config import settings
from backend.pipeline.gpu_memory import release_gpu_memory
from backend.utils.ffmpeg_utils import (
    FFmpegError,
    MediaMetadata,
    compute_waveform_peaks,
    extract_full_audio,
    generate_video_filmstrip,
    probe_media,
    resample_wav,
    run_cmd,
)
from backend.utils.logging_utils import get_logger

logger = get_logger("dubstudio.stage1_audio")

ProgressCallback = Callable[[float, str], Awaitable[None]]


@dataclass
class SeparationResult:
    media_meta: MediaMetadata
    extracted_wav: Path
    vocals_wav: Path                        # High-res (44.1/48kHz) vocal stem from Demucs
    vocals_16k_wav: Path                    # 16kHz mono vocal stem for faster-whisper ASR & speaker diarization
    background_wav: Path                    # Clean background music + SFX stem (`no_vocals.wav`) for final remixing
    timeline_meta_path: Path
    vocals_clean_ref_wav: Optional[Path] = None  # 48kHz mono cleaned vocal stem for Stage 2/4 cloning references
    vocal_snr_path: Optional[Path] = None        # Per-second vocal-to-accompaniment SNR JSON metadata


def _resolve_torch_device(preferred: str) -> str:
    if preferred and preferred != "auto":
        return preferred
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


_DEMUCS_RUNNER_PATH = Path(__file__).resolve().with_name("_demucs_runner.py")


def _build_demucs_cmd(device: str, demucs_out_root: Path, extracted_wav: Path) -> list[str]:
    return [
        sys.executable,
        str(_DEMUCS_RUNNER_PATH),
        "-n",
        settings.demucs_model,
        "--two-stems",
        "vocals",
        "-d",
        device,
        "-o",
        str(demucs_out_root),
        str(extracted_wav),
    ]


async def generate_clean_vocal_ref(vocals_wav: Path, output_wav: Path) -> Path:
    """Create 48kHz mono PCM `vocals_clean_ref.wav` with gentle speech-preserving cleanup.

    Applies `highpass=f=75,lowpass=f=11500,afftdn=nf=-25` to reduce residual BGM/SFX rumble
    and high-frequency bleed before Stage 2 speaker reference building and Stage 4 voice cloning.
    """
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    primary_af = "highpass=f=75,lowpass=f=11500,afftdn=nf=-25"
    fallback_af = "highpass=f=75,lowpass=f=11500"

    for af_chain in (primary_af, fallback_af):
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(vocals_wav),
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
        try:
            await run_cmd(cmd)
            if output_wav.is_file() and output_wav.stat().st_size > 44:
                return output_wav
        except FFmpegError as exc:
            logger.warning(
                "Clean vocal ref FFmpeg filter '%s' failed (%s); trying fallback...",
                af_chain,
                exc,
            )

    await resample_wav(vocals_wav, output_wav, sample_rate=48000, channels=1)
    return output_wav


def compute_vocal_snr_windows_sync(
    vocals_wav: Path,
    accompaniment_wav: Path,
    output_json: Path,
    window_sec: float = 1.0,
) -> Dict[str, Any]:
    """Compute per-second vocal-to-accompaniment SNR energy windows and persist to `vocal_snr.json`."""
    win_sec = max(0.25, float(window_sec))
    windows: List[Dict[str, Any]] = []
    duration_sec = 0.0
    eps = 1e-7

    try:
        with sf.SoundFile(str(vocals_wav), "r") as vf, sf.SoundFile(str(accompaniment_wav), "r") as bf:
            v_sr = max(1, int(vf.samplerate))
            b_sr = max(1, int(bf.samplerate))
            v_dur = vf.frames / float(v_sr)
            b_dur = bf.frames / float(b_sr)
            duration_sec = round(max(v_dur, b_dur), 3)

            v_chunk_frames = max(1, int(round(win_sec * v_sr)))
            b_chunk_frames = max(1, int(round(win_sec * b_sr)))
            n_windows = max(1, int(math.ceil(max(v_dur, b_dur) / win_sec))) if duration_sec > 0 else 0

            for idx in range(n_windows):
                v_chunk = vf.read(v_chunk_frames, dtype="float32", always_2d=True)
                b_chunk = bf.read(b_chunk_frames, dtype="float32", always_2d=True)
                if v_chunk.size == 0 and b_chunk.size == 0:
                    break

                if v_chunk.size > 0:
                    v_mono = np.mean(v_chunk, axis=1) if v_chunk.shape[1] > 1 else v_chunk[:, 0]
                    v_rms = float(np.sqrt(np.mean(np.square(v_mono)) + 1e-14))
                else:
                    v_rms = 0.0

                if b_chunk.size > 0:
                    b_mono = np.mean(b_chunk, axis=1) if b_chunk.shape[1] > 1 else b_chunk[:, 0]
                    b_rms = float(np.sqrt(np.mean(np.square(b_mono)) + 1e-14))
                else:
                    b_rms = 0.0

                energy_ratio = round(float((v_rms + eps) / (b_rms + eps)), 4)
                raw_snr = 20.0 * math.log10((v_rms + eps) / (b_rms + eps))
                snr_db = round(float(np.clip(raw_snr, -40.0, 40.0)), 2)

                w_start = round(idx * win_sec, 3)
                w_end = round(min(duration_sec, (idx + 1) * win_sec), 3) if duration_sec > 0 else round((idx + 1) * win_sec, 3)
                windows.append(
                    {
                        "start": w_start,
                        "end": w_end,
                        "vocal_rms": round(v_rms, 6),
                        "bg_rms": round(b_rms, 6),
                        "energy_ratio": energy_ratio,
                        "snr_db": snr_db,
                    }
                )
    except Exception as exc:
        logger.warning("Failed computing vocal SNR windows (%s); writing empty SNR metadata.", exc)

    payload: Dict[str, Any] = {
        "window_sec": round(win_sec, 3),
        "duration_sec": duration_sec,
        "windows": windows,
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return payload


async def compute_vocal_snr_windows(
    vocals_wav: Path,
    accompaniment_wav: Path,
    output_json: Path,
    window_sec: float = 1.0,
) -> Dict[str, Any]:
    return await asyncio.to_thread(
        compute_vocal_snr_windows_sync,
        vocals_wav,
        accompaniment_wav,
        output_json,
        window_sec,
    )


async def ensure_timeline_metadata(
    job_dir: Path,
    video_path: Optional[Path],
    duration_sec: float,
    fps: float = 30.0,
) -> Dict[str, Any]:
    """Load or build `timeline_meta.json` (filmstrip frames + BGM/vocal waveform envelopes)."""
    meta_file = job_dir / "timeline_meta.json"
    if meta_file.exists():
        try:
            return json.loads(meta_file.read_text(encoding="utf-8"))
        except Exception:
            pass

    filmstrip_dir = job_dir / "filmstrip"
    frames = []
    if video_path and video_path.exists():
        frames = await generate_video_filmstrip(
            video_path=video_path,
            filmstrip_dir=filmstrip_dir,
            duration_sec=max(1.0, duration_sec),
            max_thumbs=settings.filmstrip_max_thumbs,
            thumb_height=settings.filmstrip_thumb_height,
        )

    buckets = min(480, max(140, int(round(max(10.0, duration_sec) * 4))))
    bg_wav = job_dir / "stems" / "background.wav"
    voc_wav = job_dir / "stems" / "vocals.wav"
    bg_peaks = await compute_waveform_peaks(bg_wav, num_buckets=buckets) if bg_wav.exists() else []
    voc_peaks = await compute_waveform_peaks(voc_wav, num_buckets=buckets) if voc_wav.exists() else []

    payload = {
        "duration_sec": round(duration_sec, 3),
        "fps": round(fps or 30.0, 3),
        "filmstrip_frames": frames,
        "background_peaks": bg_peaks,
        "vocals_peaks": voc_peaks,
    }
    meta_file.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return payload


async def run_audio_extraction_and_separation(
    video_path: Path,
    job_dir: Path,
    on_progress: Optional[ProgressCallback] = None,
) -> SeparationResult:
    """Extract audio + timeline filmstrip from `.mp4`/`.mov` and separate vocals/BGM via Demucs."""
    if importlib.util.find_spec("demucs_infer") is None and importlib.util.find_spec("demucs") is None:
        raise RuntimeError(
            "Demucs (`demucs-infer` or `demucs`) is not installed in the Python environment. "
            "Install dependencies (`pip install -r requirements.txt`) to run Stage 1 stem separation."
        )

    stems_dir = job_dir / "stems"
    stems_dir.mkdir(parents=True, exist_ok=True)

    if on_progress:
        await on_progress(3.0, "Probing input video metadata with FFprobe...")

    meta = await probe_media(video_path)
    if not meta.has_audio:
        raise ValueError("Uploaded video does not contain an audio track to transcribe or dub.")

    extracted_wav = stems_dir / "original_audio.wav"
    if on_progress:
        await on_progress(6.5, "Extracting uncompressed stereo audio & video filmstrip thumbnails...")

    await extract_full_audio(video_path, extracted_wav, sample_rate=44100, channels=2)
    if meta.duration_sec <= 0:
        extracted_meta = await probe_media(extracted_wav)
        if extracted_meta.duration_sec > 0:
            meta.duration_sec = extracted_meta.duration_sec

    # Generate video thumbnail filmstrip frames for Track 1 of the NLE Multi-Track Timeline
    filmstrip_dir = job_dir / "filmstrip"
    filmstrip_frames = await generate_video_filmstrip(
        video_path=video_path,
        filmstrip_dir=filmstrip_dir,
        duration_sec=meta.duration_sec,
        max_thumbs=settings.filmstrip_max_thumbs,
        thumb_height=settings.filmstrip_thumb_height,
    )

    # Run Demucs two-stems separation (`vocals` vs `no_vocals`) in an isolated subprocess
    # so GPU VRAM is 100% freed immediately after stem separation before loading Whisper large-v3.
    device = _resolve_torch_device(settings.demucs_device)
    demucs_out_root = stems_dir / "demucs_raw"
    demucs_out_root.mkdir(parents=True, exist_ok=True)

    if on_progress:
        await on_progress(
            11.0,
            f"Separating vocals from background music & SFX with Demucs ({settings.demucs_model} on {device})...",
        )

    cmd = _build_demucs_cmd(device, demucs_out_root, extracted_wav)
    logger.info("Starting Demucs stem separation (%s on %s)", settings.demucs_model, device)
    try:
        try:
            await run_cmd(cmd)
        except FFmpegError as exc:
            if device == "cuda" and settings.demucs_device == "auto":
                release_gpu_memory("Demucs (CUDA fallback)")
                logger.warning("Demucs CUDA execution failed (%s); retrying on CPU...", exc)
                if on_progress:
                    await on_progress(12.0, "CUDA unavailable for Demucs; retrying stem separation on CPU...")
                await run_cmd(_build_demucs_cmd("cpu", demucs_out_root, extracted_wav))
            else:
                raise
    finally:
        release_gpu_memory("Demucs")

    model_subdir = demucs_out_root / settings.demucs_model / extracted_wav.stem
    raw_vocals = model_subdir / "vocals.wav"
    raw_no_vocals = model_subdir / "no_vocals.wav"

    if not raw_vocals.exists() or not raw_no_vocals.exists():
        found_vocals = list(demucs_out_root.rglob("vocals.wav"))
        found_bg = list(demucs_out_root.rglob("no_vocals.wav"))
        if not found_vocals or not found_bg:
            raise RuntimeError("Demucs completed without producing `vocals.wav` and `no_vocals.wav`.")
        raw_vocals = found_vocals[0]
        raw_no_vocals = found_bg[0]

    vocals_wav = stems_dir / "vocals.wav"
    background_wav = stems_dir / "background.wav"
    for src_stem, dst_stem in ((raw_vocals, vocals_wav), (raw_no_vocals, background_wav)):
        try:
            src_stem.replace(dst_stem)
        except OSError:
            shutil.move(str(src_stem), str(dst_stem))
    shutil.rmtree(demucs_out_root, ignore_errors=True)

    if on_progress:
        await on_progress(19.0, "Cleaning vocal reference stem & computing per-second vocal SNR windows...")

    vocals_clean_ref_wav = stems_dir / "vocals_clean_ref.wav"
    await generate_clean_vocal_ref(vocals_wav, vocals_clean_ref_wav)

    vocal_snr_path = stems_dir / "vocal_snr.json"
    await compute_vocal_snr_windows(vocals_wav, background_wav, vocal_snr_path, window_sec=1.0)

    if on_progress:
        await on_progress(20.5, "Preparing 16kHz vocal stream & timeline waveform envelopes...")

    vocals_16k_wav = stems_dir / "vocals_16k.wav"
    await resample_wav(vocals_wav, vocals_16k_wav, sample_rate=16000, channels=1)

    buckets = min(480, max(140, int(round(max(10.0, meta.duration_sec) * 4))))
    bg_peaks = await compute_waveform_peaks(background_wav, num_buckets=buckets)
    voc_peaks = await compute_waveform_peaks(vocals_wav, num_buckets=buckets)
    timeline_meta_path = job_dir / "timeline_meta.json"
    timeline_meta_path.write_text(
        json.dumps(
            {
                "duration_sec": round(meta.duration_sec, 3),
                "fps": round(meta.fps or 30.0, 3),
                "filmstrip_frames": filmstrip_frames,
                "background_peaks": bg_peaks,
                "vocals_peaks": voc_peaks,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    if on_progress:
        await on_progress(22.0, "Audio extraction, filmstrip thumbnails & Demucs stem separation complete.")

    return SeparationResult(
        media_meta=meta,
        extracted_wav=extracted_wav,
        vocals_wav=vocals_wav,
        vocals_16k_wav=vocals_16k_wav,
        background_wav=background_wav,
        timeline_meta_path=timeline_meta_path,
        vocals_clean_ref_wav=vocals_clean_ref_wav,
        vocal_snr_path=vocal_snr_path,
    )
