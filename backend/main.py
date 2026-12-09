"""FastAPI Application Entrypoint for KhmerDub Studio (`中文 / EN ⇄ ខ្មែរ`)."""

from __future__ import annotations

from contextlib import asynccontextmanager
import importlib.util
from pathlib import Path
import re
import sys
from typing import AsyncIterator, List, Optional, Tuple
from urllib.parse import quote

import aiofiles
import httpx

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from fastapi import (
    FastAPI,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from backend.config import settings
from backend.job_manager import JobManager
from backend.models import (
    EmotionEnum,
    JobOptions,
    JobStage,
    JobState,
    ScriptUpdateRequest,
    SingleClipRegenRequest,
    SourceLanguageEnum,
    TTSModeEnum,
    TimelineDataResponse,
    TranslationToneEnum,
    VoicePresetInfo,
    resolve_default_source_language,
    resolve_default_translation_tone,
    resolve_default_tts_mode,
)
from backend.pipeline.audio_separation import ensure_timeline_metadata
from backend.pipeline.translator import (
    _is_ollama_endpoint,
    _ollama_model_matches,
    _ollama_root_url,
)
from backend.pipeline.tts_cloning import get_voice_preset_record, list_voice_presets
from backend.utils.ffmpeg_utils import has_ffmpeg_filter, resolve_binary
from backend.utils.logging_utils import get_logger

logger = get_logger("dubstudio.api")

FRONTEND_DIR = PROJECT_ROOT / "frontend"
ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".mov", ".m4v", ".mkv", ".webm"}
ALLOWED_AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".aac", ".webm"}
MEDIA_STREAM_CHUNK_SIZE = 256 * 1024


def _parse_single_byte_range(range_header: str, file_size: int) -> Tuple[int, int]:
    """Parse HTTP `Range: bytes=...` header into an inclusive `(start, end)` byte offset pair."""
    raw = (range_header or "").strip()
    if not raw.lower().startswith("bytes="):
        raise ValueError("Unsupported range unit")
    spec = raw[6:].split(",", 1)[0].strip()
    if "-" not in spec:
        raise ValueError("Malformed byte range")
    start_s, end_s = spec.split("-", 1)
    start_s = start_s.strip()
    end_s = end_s.strip()

    if start_s == "" and end_s == "":
        raise ValueError("Empty byte range")
    if start_s == "":
        suffix_len = int(end_s)
        if suffix_len <= 0:
            raise ValueError("Invalid suffix length")
        start = max(0, file_size - suffix_len)
        end = file_size - 1
    else:
        start = int(start_s)
        end = int(end_s) if end_s else (file_size - 1)
        if start < 0 or start >= file_size:
            raise ValueError("Range start out of bounds")
        end = min(end, file_size - 1)
        if end < start:
            raise ValueError("Range end precedes start")
    return start, end


async def _iter_file_byte_range(
    file_path: Path,
    start: int,
    end: int,
    chunk_size: int = MEDIA_STREAM_CHUNK_SIZE,
) -> AsyncIterator[bytes]:
    remaining = end - start + 1
    async with aiofiles.open(file_path, "rb") as f:
        await f.seek(start)
        while remaining > 0:
            chunk = await f.read(min(chunk_size, remaining))
            if not chunk:
                break
            remaining -= len(chunk)
            yield chunk


def _stream_media_with_range(
    request: Request,
    file_path: Path,
    media_type: str,
    download_filename: Optional[str] = None,
) -> Response:
    """Serve video/audio files with explicit HTTP Range (`206 Partial Content`) & `HEAD` support."""
    file_size = file_path.stat().st_size
    base_headers = {"Accept-Ranges": "bytes"}
    if download_filename:
        quoted = quote(download_filename)
        if quoted != download_filename:
            base_headers["Content-Disposition"] = f"attachment; filename*=utf-8''{quoted}"
        else:
            base_headers["Content-Disposition"] = f'attachment; filename="{download_filename}"'

    range_header = request.headers.get("range")
    is_head = request.method.upper() == "HEAD"

    if range_header and file_size > 0:
        try:
            start, end = _parse_single_byte_range(range_header, file_size)
        except ValueError:
            return Response(
                status_code=416,
                headers={
                    "Accept-Ranges": "bytes",
                    "Content-Range": f"bytes */{file_size}",
                },
            )
        content_len = end - start + 1
        range_headers = {
            **base_headers,
            "Content-Range": f"bytes {start}-{end}/{file_size}",
            "Content-Length": str(content_len),
        }
        if is_head:
            return Response(status_code=206, headers=range_headers, media_type=media_type)
        return StreamingResponse(
            _iter_file_byte_range(file_path, start, end),
            status_code=206,
            headers=range_headers,
            media_type=media_type,
        )

    if is_head:
        return Response(
            status_code=200,
            headers={**base_headers, "Content-Length": str(file_size)},
            media_type=media_type,
        )

    if download_filename:
        return FileResponse(file_path, media_type=media_type, filename=download_filename, headers={"Accept-Ranges": "bytes"})
    return FileResponse(file_path, media_type=media_type, headers={"Accept-Ranges": "bytes"})

job_manager = JobManager(
    workspace_dir=settings.workspace_dir,
    max_workers=settings.max_concurrent_jobs,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    await job_manager.start_workers()
    yield
    await job_manager.stop_workers()


app = FastAPI(
    title="KhmerDub Studio API",
    description="AI Mandarin Chinese & English-to-Khmer Video Dubbing, Multi-Voice Cloning & NLE Timeline Studio",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
async def health_check():
    """Report runtime capabilities (FFmpeg, rubberband/libass, CUDA GPU, Voice Presets, Cloud APIs)."""
    has_cuda = False
    gpu_name = None
    try:
        import torch

        has_cuda = torch.cuda.is_available()
        if has_cuda:
            gpu_name = torch.cuda.get_device_name(0)
    except Exception:
        pass

    local_llm = "localhost" in settings.openai_base_url or "127.0.0.1" in settings.openai_base_url
    openai_compat_ready = bool(settings.openai_api_key) or local_llm
    ollama_reachable: Optional[bool] = None
    ollama_model_ready: Optional[bool] = None
    llm_status_label = "Ready" if (settings.gemini_api_key or openai_compat_ready) else "Set Key"

    if _is_ollama_endpoint():
        ollama_reachable = False
        ollama_model_ready = False
        try:
            async with httpx.AsyncClient(timeout=1.5) as hc:
                resp = await hc.get(f"{_ollama_root_url()}/api/tags")
                if resp.status_code < 400:
                    ollama_reachable = True
                    models = resp.json().get("models") or []
                    names = [str(m.get("name") or m.get("model") or "") for m in models if isinstance(m, dict)]
                    ollama_model_ready = any(_ollama_model_matches(n, settings.openai_model) for n in names)
        except Exception:
            ollama_reachable = False
            ollama_model_ready = False

        if settings.translation_provider.strip().lower() == "openai_compatible":
            openai_compat_ready = bool(ollama_reachable and ollama_model_ready)
            if not ollama_reachable:
                llm_status_label = "Ollama Offline"
            elif not ollama_model_ready:
                llm_status_label = f"Pull {settings.openai_model}"
            else:
                llm_status_label = f"Ollama ({settings.openai_model})"

    presets = list_voice_presets()
    return {
        "status": "ok",
        "app_name": "KhmerDub Studio",
        "ffmpeg_installed": resolve_binary("ffmpeg") is not None,
        "ffprobe_installed": resolve_binary("ffprobe") is not None,
        "rubberband_installed": has_ffmpeg_filter("rubberband"),
        "libass_installed": has_ffmpeg_filter("ass"),
        "cuda_available": has_cuda,
        "gpu_name": gpu_name,
        "default_tts_mode": resolve_default_tts_mode().value,
        "default_source_language": resolve_default_source_language().value,
        "default_translation_tone": resolve_default_translation_tone().value,
        "translation_provider": settings.translation_provider,
        "llm_status_label": llm_status_label,
        "ollama_reachable": ollama_reachable,
        "ollama_model_ready": ollama_model_ready,
        "max_upload_size_mb": settings.max_upload_size_mb,
        "max_voice_upload_size_mb": settings.max_voice_upload_size_mb,
        "khmer_syllables_per_sec": settings.khmer_syllables_per_sec,
        "atempo_bounds": [settings.atempo_min, settings.atempo_max],
        "voice_presets_count": len(presets),
        "emotions": [e.value for e in EmotionEnum],
        "providers_configured": {
            "gemini": bool(settings.gemini_api_key),
            "openai_compatible": openai_compat_ready,
            "camb_mars8": bool(settings.camb_api_key),
            "elevenlabs": bool(settings.elevenlabs_api_key),
        },
        "engines_installed": {
            "demucs": (
                importlib.util.find_spec("demucs_infer") is not None
                or importlib.util.find_spec("demucs") is not None
            ),
            "faster_whisper": importlib.util.find_spec("faster_whisper") is not None,
            "voxcpm2": importlib.util.find_spec("voxcpm") is not None,
            "camb_sdk": importlib.util.find_spec("camb") is not None,
        },
    }


@app.get("/api/voice-presets", response_model=List[VoicePresetInfo])
async def get_builtin_voice_presets():
    """Return curated Khmer voice styles stored in `assets/voice_presets/`."""
    return list_voice_presets()


@app.api_route("/api/voice-presets/{preset_id}/audio", methods=["GET", "HEAD"])
async def stream_voice_preset_audio(request: Request, preset_id: str):
    """Stream a built-in Khmer voice preset's 48kHz reference WAV for auditioning."""
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", preset_id or ""):
        raise HTTPException(status_code=400, detail="Invalid preset_id.")
    rec = get_voice_preset_record(preset_id)
    if not rec:
        raise HTTPException(status_code=404, detail=f"Voice preset '{preset_id}' not found.")
    wav_path: Path = rec["wav_path"]
    if not wav_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Reference WAV for preset '{preset_id}' has not been generated yet (uses VoxCPM2 Voice Design).",
        )
    return _stream_media_with_range(request, wav_path, media_type="audio/wav")


@app.post("/api/jobs", response_model=JobState)
async def create_dubbing_job(
    video: UploadFile = File(..., description="Input Chinese or English video (.mp4, .mov, .m4v, .mkv, .webm)"),
    source_language: Optional[SourceLanguageEnum] = Form(default=None),
    translation_tone: Optional[TranslationToneEnum] = Form(default=None),
    tts_mode: Optional[TTSModeEnum] = Form(default=None),
    burn_subtitles: bool = Form(default=True),
    pause_for_review: bool = Form(default=True),
    bgm_ducking: bool = Form(default=True),
):
    """Upload a Chinese or English video and enqueue Phase 1 (Stem Separation -> Bilingual ASR -> Khmer Translation)."""
    filename = video.filename or "input.mp4"
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_VIDEO_EXTENSIONS:
        allowed_str = ", ".join(sorted(ALLOWED_VIDEO_EXTENSIONS))
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported video format '{ext}'. Allowed formats: {allowed_str}.",
        )

    options = JobOptions(
        source_language=source_language if source_language is not None else resolve_default_source_language(),
        translation_tone=translation_tone if translation_tone is not None else resolve_default_translation_tone(),
        tts_mode=tts_mode if tts_mode is not None else resolve_default_tts_mode(),
        burn_subtitles=burn_subtitles,
        pause_for_review=pause_for_review,
        bgm_ducking=bgm_ducking,
    )
    max_bytes = settings.max_upload_size_mb * 1024 * 1024

    try:
        job = await job_manager.create_and_enqueue_job(
            original_filename=filename,
            video_bytes_stream=video,
            options=options,
            max_bytes=max_bytes,
        )
        return job
    except OverflowError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        await video.close()


@app.get("/api/jobs", response_model=list[JobState])
async def list_jobs():
    """Return recent dubbing jobs sorted newest first."""
    return job_manager.list_jobs()[:25]


@app.get("/api/jobs/{job_id}", response_model=JobState)
async def get_job_status(job_id: str):
    """Fetch current job progress, speakers, custom voices, and timeline Khmer segments."""
    try:
        return job_manager.get_job(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/jobs/{job_id}/retry", response_model=JobState)
async def retry_failed_job(job_id: str):
    """Re-queue a failed/interrupted job without re-uploading (reuses finished Stage 1 stems)."""
    try:
        return await job_manager.retry_job(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.get("/api/jobs/{job_id}/timeline", response_model=TimelineDataResponse)
async def get_job_timeline_data(job_id: str):
    """Return video filmstrip thumbnails & background/vocals waveform envelopes for the NLE timeline."""
    try:
        job = job_manager.get_job(job_id)
        job_dir = job_manager.get_job_dir(job_id)
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    orig_rel = job.artifacts.get("original_video")
    video_path = (job_dir / orig_rel) if orig_rel else None
    meta = await ensure_timeline_metadata(
        job_dir=job_dir,
        video_path=video_path,
        duration_sec=job.video_duration_sec or 10.0,
        fps=job.video_fps or 30.0,
    )

    frames_out = []
    for item in meta.get("filmstrip_frames", []):
        fname = item.get("filename", "")
        if fname:
            frames_out.append(
                {
                    **item,
                    "url": f"/api/jobs/{job_id}/filmstrip/{fname}",
                }
            )

    return TimelineDataResponse(
        job_id=job_id,
        duration_sec=float(meta.get("duration_sec") or job.video_duration_sec or 0.0),
        fps=float(meta.get("fps") or job.video_fps or 30.0),
        filmstrip_frames=frames_out,
        background_peaks=meta.get("background_peaks", []),
        vocals_peaks=meta.get("vocals_peaks", []),
    )


@app.get("/api/jobs/{job_id}/filmstrip/{frame_name}")
async def serve_filmstrip_frame(job_id: str, frame_name: str):
    """Serve a JPEG filmstrip thumbnail frame for Track 1 of the Multi-Track Timeline."""
    if not re.fullmatch(r"thumb_[0-9]{3,5}\.jpg", frame_name or ""):
        raise HTTPException(status_code=400, detail="Invalid filmstrip frame filename.")
    try:
        job_dir = job_manager.get_job_dir(job_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    frame_path = (job_dir / "filmstrip" / frame_name).resolve()
    if not frame_path.is_relative_to(job_dir) or not frame_path.exists():
        raise HTTPException(status_code=404, detail="Filmstrip frame not found.")
    return FileResponse(frame_path, media_type="image/jpeg")


@app.put("/api/jobs/{job_id}/script", response_model=JobState)
async def save_script_and_timeline_draft(job_id: str, payload: ScriptUpdateRequest):
    """Save script, voice, prosody, and NLE timeline clip timing edits without starting batch rendering."""
    try:
        job = job_manager.get_job(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    allowed_stages = {JobStage.WAITING_REVIEW, JobStage.COMPLETED, JobStage.FAILED}
    if job.stage not in allowed_stages:
        raise HTTPException(
            status_code=409,
            detail=f"Job is currently running stage '{job.stage.value}'; wait before saving edits.",
        )
    if not payload.segments:
        raise HTTPException(status_code=400, detail="Script segments list cannot be empty.")

    job = job_manager.apply_script_and_timeline_update(job_id, payload)
    await job_manager.broadcast(job_id)
    return job


@app.post("/api/jobs/{job_id}/approve", response_model=JobState)
async def approve_timeline_and_synthesize(job_id: str, payload: ScriptUpdateRequest):
    """Approve edited NLE timeline & script and enqueue Phase 2 (Khmer Voice Cloning -> Timeline Alignment -> Remix)."""
    try:
        job = job_manager.get_job(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    allowed_stages = {JobStage.WAITING_REVIEW, JobStage.COMPLETED, JobStage.FAILED}
    if job.stage not in allowed_stages:
        raise HTTPException(
            status_code=409,
            detail=f"Job is currently in stage '{job.stage.value}' and cannot start rendering yet.",
        )

    if not payload.segments or not any((s.km_text or "").strip() for s in payload.segments):
        raise HTTPException(
            status_code=400,
            detail="At least one segment must contain Khmer text before rendering.",
        )

    return await job_manager.approve_and_enqueue_phase2(job_id=job_id, payload=payload)


@app.post("/api/jobs/{job_id}/segments/{segment_id}/regenerate", response_model=JobState)
async def regenerate_single_segment_clip(
    job_id: str,
    segment_id: int,
    payload: SingleClipRegenRequest,
):
    """Instant single-clip Khmer TTS + prosody regeneration & waveform update for NLE timeline preview."""
    try:
        job = job_manager.get_job(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    allowed_stages = {JobStage.WAITING_REVIEW, JobStage.COMPLETED, JobStage.FAILED}
    if job.stage not in allowed_stages:
        raise HTTPException(
            status_code=409,
            detail=f"Cannot regenerate individual clip while pipeline stage '{job.stage.value}' is running.",
        )

    try:
        return await job_manager.regenerate_single_clip(job_id, segment_id, payload)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.api_route("/api/jobs/{job_id}/segments/{segment_id}/audio", methods=["GET", "HEAD"])
async def stream_segment_dub_audio(
    request: Request,
    job_id: str,
    segment_id: int,
    prefer_aligned: bool = Query(default=False),
):
    """Stream a single segment's synthesized 48kHz Khmer WAV clip for NLE timeline playback."""
    try:
        job = job_manager.get_job(job_id)
        job_dir = job_manager.get_job_dir(job_id)
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    seg = next((s for s in job.segments if s.id == segment_id), None)
    if seg is None:
        raise HTTPException(status_code=404, detail=f"Segment #{segment_id} not found.")

    rel = (seg.aligned_audio_relpath or seg.tts_audio_relpath) if prefer_aligned else (seg.tts_audio_relpath or seg.aligned_audio_relpath)
    if not rel:
        raise HTTPException(status_code=404, detail=f"Segment #{segment_id} has not been synthesized yet.")

    wav_path = (job_dir / rel).resolve()
    if not wav_path.is_relative_to(job_dir) or not wav_path.exists():
        raise HTTPException(status_code=404, detail="Segment audio file missing on disk.")

    return _stream_media_with_range(request, wav_path, media_type="audio/wav")


@app.post("/api/jobs/{job_id}/voices/custom", response_model=JobState)
async def upload_custom_reference_voice(
    job_id: str,
    file: UploadFile = File(..., description="Custom reference voice sample (.wav, .mp3, .m4a, .flac, .ogg)"),
    name: Optional[str] = Form(default=None),
):
    """Upload a custom `.wav`/`.mp3` voice sample to clone for any speaker or individual segment."""
    try:
        job_manager.get_job(job_id)
    except KeyError as exc:
        await file.close()
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    filename = file.filename or "custom_voice.wav"
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_AUDIO_EXTENSIONS:
        await file.close()
        allowed_str = ", ".join(sorted(ALLOWED_AUDIO_EXTENSIONS))
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported audio format '{ext}'. Allowed formats: {allowed_str}.",
        )

    max_bytes = settings.max_voice_upload_size_mb * 1024 * 1024
    try:
        _, updated_job = await job_manager.add_custom_voice(
            job_id=job_id,
            filename=filename,
            voice_name=name,
            audio_stream=file,
            max_bytes=max_bytes,
        )
        return updated_job
    except OverflowError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        await file.close()


@app.api_route("/api/jobs/{job_id}/voices/custom/{voice_id}/audio", methods=["GET", "HEAD"])
async def stream_custom_reference_voice(request: Request, job_id: str, voice_id: str):
    """Stream a user-uploaded custom 48kHz reference voice WAV."""
    try:
        job = job_manager.get_job(job_id)
        job_dir = job_manager.get_job_dir(job_id)
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    custom = next((c for c in job.custom_voices if c.voice_id == voice_id), None)
    if not custom:
        raise HTTPException(status_code=404, detail=f"Custom voice '{voice_id}' not found.")

    audio_path = (job_dir / custom.audio_relpath).resolve()
    if not audio_path.is_relative_to(job_dir) or not audio_path.exists():
        raise HTTPException(status_code=404, detail="Custom voice file missing on disk.")

    return _stream_media_with_range(request, audio_path, media_type="audio/wav")


@app.api_route("/api/jobs/{job_id}/speakers/{speaker_id}/audio", methods=["GET", "HEAD"])
async def stream_speaker_reference(request: Request, job_id: str, speaker_id: str):
    """Stream a speaker's extracted 6-15s clean vocal reference clip."""
    try:
        job = job_manager.get_job(job_id)
        job_dir = job_manager.get_job_dir(job_id)
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    speaker = next((s for s in job.speakers if s.speaker_id == speaker_id), None)
    if not speaker:
        raise HTTPException(status_code=404, detail=f"Speaker '{speaker_id}' not found.")

    audio_path = (job_dir / speaker.reference_audio_relpath).resolve()
    if not audio_path.is_relative_to(job_dir) or not audio_path.exists():
        raise HTTPException(status_code=404, detail="Reference audio file missing on disk.")

    return _stream_media_with_range(request, audio_path, media_type="audio/wav")


@app.api_route("/api/jobs/{job_id}/media/{artifact_key}", methods=["GET", "HEAD"])
async def serve_job_artifact(
    request: Request,
    job_id: str,
    artifact_key: str,
    download: bool = Query(default=False),
):
    """Stream or download job media artifacts (`original_video`, `dubbed_video`, `background_wav`, `srt`, etc.)."""
    try:
        job = job_manager.get_job(job_id)
        job_dir = job_manager.get_job_dir(job_id)
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    rel = job.artifacts.get(artifact_key)
    if not rel:
        raise HTTPException(status_code=404, detail=f"Artifact '{artifact_key}' is not ready yet.")

    file_path = (job_dir / rel).resolve()
    if job_dir not in file_path.parents or not file_path.exists():
        raise HTTPException(status_code=404, detail="Artifact file missing on disk.")

    stem = Path(job.original_filename).stem
    media_types = {
        ".mp4": "video/mp4",
        ".mov": "video/quicktime",
        ".m4v": "video/mp4",
        ".webm": "video/webm",
        ".mkv": "video/x-matroska",
        ".wav": "audio/wav",
        ".srt": "application/x-subrip; charset=utf-8",
        ".ass": "text/plain; charset=utf-8",
        ".json": "application/json; charset=utf-8",
    }
    mime = media_types.get(file_path.suffix.lower(), "application/octet-stream")

    download_names = {
        "dubbed_video": f"{stem}_khmer_dub.mp4",
        "srt": f"{stem}_khmer.srt",
        "script_json": f"{stem}_khmer_script.json",
        "original_video": job.original_filename,
    }
    dl_name = download_names.get(artifact_key, file_path.name) if download else None

    return _stream_media_with_range(request, file_path, media_type=mime, download_filename=dl_name)


@app.websocket("/ws/jobs/{job_id}")
async def job_progress_websocket(websocket: WebSocket, job_id: str):
    """Real-time WebSocket progress channel pushing JobState JSON updates on every pipeline event."""
    try:
        job_manager.get_job_dir(job_id)
    except ValueError:
        await websocket.close(code=1008)
        return
    await job_manager.subscribe(job_id, websocket)
    try:
        while True:
            msg = await websocket.receive_text()
            if msg == "ping":
                await websocket.send_text('{"type":"pong"}')
    except WebSocketDisconnect:
        job_manager.unsubscribe(job_id, websocket)
    except Exception:
        job_manager.unsubscribe(job_id, websocket)


if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/", include_in_schema=False)
async def serve_frontend_index():
    index_file = FRONTEND_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(index_file, media_type="text/html; charset=utf-8")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=settings.app_host, port=settings.app_port)
