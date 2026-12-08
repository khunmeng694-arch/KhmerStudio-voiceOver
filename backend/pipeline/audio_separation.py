"""Stage 1: Audio Extraction, Timeline Video Filmstrip Generation & Demucs Stem Separation."""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, Optional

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
    vocals_wav: Path       # High-res (44.1/48kHz) clean vocal stem for 6-15s voice cloning references
    vocals_16k_wav: Path   # 16kHz mono vocal stem for faster-whisper ASR & speaker diarization
    background_wav: Path   # Clean background music + SFX stem (`no_vocals.wav`) for final remixing
    timeline_meta_path: Path


def _resolve_torch_device(preferred: str) -> str:
    if preferred and preferred != "auto":
        return preferred
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


# Subprocess shim ensuring Demucs stem saving works cleanly even on TorchAudio 2.8+/2.9+ or
# static-FFmpeg setups where `torchcodec` C++ shared libraries (`libavcodec.so`) are absent.
_DEMUCS_RUNNER_SCRIPT = """
import gc
import sys
import soundfile as sf
import torch
import torchaudio

_orig_save = getattr(torchaudio, "save", None)
_orig_load = getattr(torchaudio, "load", None)

def _compat_save(uri, src, sample_rate, **kwargs):
    if _orig_save is not None:
        try:
            return _orig_save(uri, src, sample_rate, **kwargs)
        except Exception:
            pass
    tensor = src.detach().cpu()
    if tensor.ndim == 2:
        tensor = tensor.transpose(0, 1)
    bits = kwargs.get("bits_per_sample", 16)
    subtype = "PCM_24" if bits == 24 else ("FLOAT" if kwargs.get("encoding") == "PCM_F" else "PCM_16")
    sf.write(str(uri), tensor.numpy(), int(sample_rate), subtype=subtype)

def _compat_load(uri, *args, **kwargs):
    if _orig_load is not None:
        try:
            return _orig_load(uri, *args, **kwargs)
        except Exception:
            pass
    data, sr = sf.read(str(uri), dtype="float32", always_2d=True)
    return torch.from_numpy(data.T), sr

torchaudio.save = _compat_save
torchaudio.load = _compat_load

try:
    import demucs_infer.separate as _demucs_sep
except ImportError:
    import demucs.separate as _demucs_sep

_tracked_demucs = []
_orig_separator = getattr(_demucs_sep, "Separator", None)
if _orig_separator is not None:
    class _TrackedSeparator(_orig_separator):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            _tracked_demucs.append(self)
    _demucs_sep.Separator = _TrackedSeparator

_orig_get_model = getattr(_demucs_sep, "get_model", None)
if _orig_get_model is not None:
    def _tracked_get_model(*args, **kwargs):
        mdl = _orig_get_model(*args, **kwargs)
        _tracked_demucs.append(mdl)
        return mdl
    _demucs_sep.get_model = _tracked_get_model

try:
    _demucs_sep.main(sys.argv[1:])
finally:
    while _tracked_demucs:
        item = _tracked_demucs.pop()
        mdl = getattr(item, "model", None)
        if mdl is None:
            mdl = getattr(item, "_model", None)
        if mdl is None:
            mdl = item
        if hasattr(mdl, "to"):
            try:
                mdl.to(torch.device("cpu"))
            except Exception:
                try:
                    mdl.to("cpu")
                except Exception:
                    pass
        if hasattr(item, "_model"):
            try:
                item._model = None
            except Exception:
                pass
        del mdl, item
    gc.collect()
    if torch.cuda.is_available():
        cuda_init = False
        try:
            cuda_init = bool(torch.cuda.is_initialized())
        except Exception:
            cuda_init = False
        if cuda_init:
            try:
                torch.cuda.synchronize()
            except Exception:
                pass
        torch.cuda.empty_cache()
        if cuda_init and hasattr(torch.cuda, "ipc_collect"):
            try:
                torch.cuda.ipc_collect()
            except Exception:
                pass
"""


def _build_demucs_cmd(device: str, demucs_out_root: Path, extracted_wav: Path) -> list[str]:
    return [
        sys.executable,
        "-c",
        _DEMUCS_RUNNER_SCRIPT,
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
    shutil.move(str(raw_vocals), str(vocals_wav))
    shutil.move(str(raw_no_vocals), str(background_wav))
    shutil.rmtree(demucs_out_root, ignore_errors=True)

    if on_progress:
        await on_progress(20.0, "Preparing 16kHz vocal stream & timeline waveform envelopes...")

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
    )
