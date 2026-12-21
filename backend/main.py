"""FastAPI Application Entrypoint for KhmerDub Studio (`中文 / EN ⇄ ខ្មែរ`)."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import importlib.util
from pathlib import Path
import re
import sys
import tempfile
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple, Union
from urllib.parse import quote

import aiofiles
from pydantic import BaseModel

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
    OverlayAudioClip,
    OverlayAudioUpdateRequest,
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
from backend.pipeline.remixing import resolve_accompaniment_wav
from backend.pipeline.translator import import_srt_to_segments
from backend.pipeline.tts_cloning import (
    create_bank_folder,
    create_bank_voice,
    delete_bank_folder,
    delete_bank_voice,
    get_bank_voice_wav_path,
    get_voice_preset_record,
    list_bank_folders,
    list_bank_voices,
    list_voice_presets,
    update_bank_voice_traits,
)
from backend.utils.ffmpeg_utils import (
    has_ffmpeg_filter,
    normalize_uploaded_reference_voice,
    resolve_binary,
)
from backend.utils.logging_utils import get_logger

logger = get_logger("dubstudio.api")

FRONTEND_DIR = PROJECT_ROOT / "frontend"
ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".mov", ".m4v", ".mkv", ".webm"}
ALLOWED_AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".aac", ".webm"}
ALLOWED_OVERLAY_AUDIO_EXTENSIONS = {
    ".mp3",
    ".wav",
    ".m4a",
    ".ogg",
    ".flac",
    ".aac",
    ".mp4",
    ".mkv",
    ".mov",
    ".webm",
    ".avi",
}
ALLOWED_SRT_EXTENSIONS = {".srt"}
MEDIA_STREAM_CHUNK_SIZE = 256 * 1024


class TTSModeUpdateRequest(BaseModel):
    tts_mode: TTSModeEnum


class CreateBankFolderRequest(BaseModel):
    name: str


class UpdateBankVoiceRequest(BaseModel):
    name: Optional[str] = None
    gender: Optional[str] = None
    age_group: Optional[str] = None


class SaveJobSpeakerBankRequest(BaseModel):
    name: str
    speaker_id: str
    design_prompt: Optional[str] = ""
    folder_id: Optional[str] = None
    gender: Optional[str] = None
    age_group: Optional[str] = None


class SaveCustomVoiceToBankRequest(BaseModel):
    name: Optional[str] = None
    folder_id: Optional[str] = None
    gender: Optional[str] = None
    age_group: Optional[str] = None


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


NO_CACHE_ARTIFACT_KEYS = {
    "dubbed_video",
    "instrumental_mp4",
    "instrumental_wav",
    "srt",
    "stage2_srt",
    "ass",
    "script_json",
}
NO_CACHE_HEADERS = {
    "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
    "Pragma": "no-cache",
    "Expires": "0",
}


def _stream_media_with_range(
    request: Request,
    file_path: Path,
    media_type: str,
    download_filename: Optional[str] = None,
    no_cache: bool = False,
) -> Response:
    """Serve video/audio files with explicit HTTP Range (`206 Partial Content`) & `HEAD` support."""
    file_size = file_path.stat().st_size
    base_headers: Dict[str, str] = {"Accept-Ranges": "bytes"}
    if no_cache:
        base_headers.update(NO_CACHE_HEADERS)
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
            err_headers = {
                "Accept-Ranges": "bytes",
                "Content-Range": f"bytes */{file_size}",
            }
            if no_cache:
                err_headers.update(NO_CACHE_HEADERS)
            return Response(status_code=416, headers=err_headers)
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

    file_headers = {"Accept-Ranges": "bytes", **(NO_CACHE_HEADERS if no_cache else {})}
    if download_filename:
        resp = FileResponse(
            file_path,
            media_type=media_type,
            filename=download_filename,
            headers=file_headers,
        )
    else:
        resp = FileResponse(file_path, media_type=media_type, headers=file_headers)
    if no_cache:
        for stale_hdr in ("etag", "last-modified"):
            if stale_hdr in resp.headers:
                del resp.headers[stale_hdr]
    return resp


job_manager = JobManager(
    workspace_dir=settings.workspace_dir,
    max_workers=settings.max_concurrent_jobs,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    loop = asyncio.get_running_loop()
    default_handler = loop.get_exception_handler()

    def _ignore_win_connection_reset(event_loop, context):
        exc = context.get("exception")
        if isinstance(exc, ConnectionResetError) and getattr(exc, "winerror", None) == 10054:
            return
        if default_handler is not None:
            default_handler(event_loop, context)
        else:
            event_loop.default_exception_handler(context)

    loop.set_exception_handler(_ignore_win_connection_reset)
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


@app.middleware("http")
async def disable_frontend_cache(request: Request, call_next):
    """Prevent stale browser/IDE Simple Browser caching for index.html, /static/*, and mutable job artifacts."""
    path = request.url.path
    is_frontend = path == "/" or path.startswith("/static/")
    is_job_media = "/media/" in path and path.startswith("/api/jobs/")
    if is_frontend or is_job_media:
        request.scope["headers"] = [
            (k, v)
            for k, v in request.scope.get("headers", [])
            if k.lower() not in (b"if-none-match", b"if-modified-since")
        ]

    response = await call_next(request)

    if is_frontend or is_job_media:
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
        if "etag" in response.headers:
            del response.headers["etag"]
        if "last-modified" in response.headers:
            del response.headers["last-modified"]
    return response


@app.get("/api/health")
async def health_check():
    """Report runtime capabilities (FFmpeg, rubberband/libass, CUDA GPU, Voice Presets, TTS)."""
    has_cuda = False
    gpu_name = None
    try:
        import torch

        has_cuda = torch.cuda.is_available()
        if has_cuda:
            gpu_name = torch.cuda.get_device_name(0)
    except Exception:
        pass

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
        "translation_provider": "external_srt",
        "llm_status_label": "External SRT Translation",
        "max_upload_size_mb": settings.max_upload_size_mb,
        "max_voice_upload_size_mb": settings.max_voice_upload_size_mb,
        "khmer_syllables_per_sec": settings.khmer_syllables_per_sec,
        "atempo_bounds": [settings.atempo_min, settings.atempo_max],
        "voice_presets_count": len(presets),
        "emotions": [e.value for e in EmotionEnum],
        "providers_configured": {
            "external_srt": True,
            "srt_mode": True,
            "camb_mars8": bool(settings.camb_api_key),
            "elevenlabs": bool(settings.elevenlabs_api_key),
            "edge_tts": importlib.util.find_spec("edge_tts") is not None,
        },
        "engines_installed": {
            "demucs": (
                importlib.util.find_spec("demucs_infer") is not None
                or importlib.util.find_spec("demucs") is not None
            ),
            "faster_whisper": importlib.util.find_spec("faster_whisper") is not None,
            "edge_tts": importlib.util.find_spec("edge_tts") is not None,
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
    remove_vocals_only: bool = Form(default=False),
    skip_stage2_asr: bool = Form(default=False),
    srt_file: Optional[UploadFile] = File(default=None, description="Optional initial UTF-8 .SRT file (skips Stage 2 ASR)"),
):
    """Upload a video and enqueue Phase 1 (Stem Separation -> Bilingual ASR or Skip Stage 2 -> Stage 3–5, or Instrumental-Only)."""
    filename = video.filename or "input.mp4"
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_VIDEO_EXTENSIONS:
        await video.close()
        if srt_file is not None:
            await srt_file.close()
        allowed_str = ", ".join(sorted(ALLOWED_VIDEO_EXTENSIONS))
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported video format '{ext}'. Allowed formats: {allowed_str}.",
        )

    initial_srt_bytes: Optional[bytes] = None
    effective_skip_stage2 = bool(skip_stage2_asr) and not bool(remove_vocals_only)

    try:
        if srt_file is not None:
            srt_name = (srt_file.filename or "").strip()
            srt_ext = Path(srt_name).suffix.lower() if srt_name else ""
            raw_srt = await srt_file.read()
            if raw_srt and raw_srt.strip():
                if srt_ext and srt_ext not in ALLOWED_SRT_EXTENSIONS:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Unsupported subtitle format '{srt_ext}'. Please upload a .srt file.",
                    )
                initial_srt_bytes = raw_srt
                if not remove_vocals_only:
                    effective_skip_stage2 = True

        options = JobOptions(
            source_language=source_language if source_language is not None else resolve_default_source_language(),
            translation_tone=translation_tone if translation_tone is not None else resolve_default_translation_tone(),
            tts_mode=tts_mode if tts_mode is not None else resolve_default_tts_mode(),
            burn_subtitles=burn_subtitles,
            pause_for_review=pause_for_review,
            bgm_ducking=bgm_ducking,
            remove_vocals_only=remove_vocals_only,
            skip_stage2_asr=effective_skip_stage2,
        )
        max_bytes = settings.max_upload_size_mb * 1024 * 1024

        job = await job_manager.create_and_enqueue_job(
            original_filename=filename,
            video_bytes_stream=video,
            options=options,
            max_bytes=max_bytes,
            initial_srt_bytes=initial_srt_bytes,
        )
        return job
    except HTTPException:
        raise
    except OverflowError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        await video.close()
        if srt_file is not None:
            await srt_file.close()


@app.get("/api/jobs", response_model=list[JobState])
async def list_jobs():
    """Return recent dubbing jobs sorted newest first."""
    return job_manager.list_jobs()[:25]


@app.get("/api/jobs/{job_id}", response_model=JobState)
async def get_job_status(job_id: str):
    """Fetch current job progress, speakers, custom voices, and timeline segments."""
    try:
        return job_manager.get_job(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.put("/api/jobs/{job_id}/tts-mode", response_model=JobState)
async def update_job_tts_mode(job_id: str, payload: TTSModeUpdateRequest):
    """Switch a job's Stage 4 TTS engine directly from the NLE Studio dropdown."""
    try:
        job = job_manager.get_job(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    allowed_stages = {JobStage.WAITING_REVIEW, JobStage.COMPLETED, JobStage.FAILED}
    if job.stage not in allowed_stages:
        raise HTTPException(
            status_code=409,
            detail=f"Job is currently running stage '{job.stage.value}'; wait before switching TTS engine.",
        )

    return await job_manager.update_tts_mode(job_id, payload.tts_mode)


@app.post("/api/jobs/{job_id}/retry", response_model=JobState)
async def retry_failed_job(
    job_id: str,
    tts_mode: Optional[TTSModeEnum] = Query(default=None),
):
    """Re-queue a failed/interrupted job without re-uploading (reuses finished Stage 1 stems)."""
    try:
        return await job_manager.retry_job(job_id, tts_mode=tts_mode)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/jobs/{job_id}/skip-stage2", response_model=JobState)
async def skip_stage2_asr_rescue(job_id: str):
    """Rescue a job stuck/running or failed in Stage 2 (once Stage 1 stems exist) and move directly to Stage 3 review."""
    try:
        return await job_manager.skip_stage2_job(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (FileNotFoundError, ValueError) as exc:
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
    if not payload.segments and not job.options.skip_stage2_asr:
        raise HTTPException(status_code=400, detail="Script segments list cannot be empty.")

    job = job_manager.apply_script_and_timeline_update(job_id, payload)
    await job_manager.broadcast(job_id)
    return job


@app.post("/api/jobs/{job_id}/import-srt", response_model=JobState)
async def import_external_srt(
    job_id: str,
    file: UploadFile = File(..., description="External UTF-8 .SRT subtitle file"),
    preserve_timing: bool = Form(default=False),
):
    """Import an external `.SRT` file into the job timeline, preserving speaker/voice assignments."""
    try:
        job = job_manager.get_job(job_id)
        job_dir = job_manager.get_job_dir(job_id)
    except (KeyError, ValueError) as exc:
        await file.close()
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    allowed_stages = {JobStage.WAITING_REVIEW, JobStage.COMPLETED, JobStage.FAILED}
    if job.stage not in allowed_stages:
        await file.close()
        raise HTTPException(
            status_code=409,
            detail=f"Job is currently running stage '{job.stage.value}'; wait before importing .SRT.",
        )

    filename = file.filename or "imported.srt"
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_SRT_EXTENSIONS:
        await file.close()
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported subtitle format '{ext}'. Please upload a .srt file.",
        )

    try:
        raw_bytes = await file.read()
    finally:
        await file.close()

    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded .SRT file is empty.")

    try:
        srt_text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        srt_text = raw_bytes.decode("utf-8", errors="replace")

    default_speaker = job.speakers[0].speaker_id if job.speakers else "SPEAKER_00"
    default_lang = getattr(job.options, "detected_language", None) or "zh"

    try:
        updated_segments = import_srt_to_segments(
            srt_text=srt_text,
            existing_segments=job.segments,
            job_dir=job_dir,
            default_speaker_id=default_speaker,
            default_source_lang=default_lang,
            preserve_timing=preserve_timing,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    # Persist through JobManager using ScriptUpdateRequest so all options & artifacts stay in sync.
    req_fields = getattr(ScriptUpdateRequest, "model_fields", None) or getattr(
        ScriptUpdateRequest, "__fields__", {}
    )
    seg_dicts = [
        seg.model_dump() if hasattr(seg, "model_dump") else seg.dict()
        for seg in updated_segments
    ]
    update_kwargs: Dict[str, Any] = {"segments": seg_dicts}

    if "speaker_voice_overrides" in req_fields:
        update_kwargs["speaker_voice_overrides"] = {
            spk.speaker_id: spk.default_voice_profile
            for spk in (job.speakers or [])
            if getattr(spk, "default_voice_profile", None)
        }

    for opt_key in (
        "tts_mode",
        "burn_subtitles",
        "bgm_ducking",
        "bgm_volume",
        "bgm_muted",
        "vocals_volume",
        "vocals_muted",
        "preserve_nondub_vocals",
        "video_trim_start",
        "video_trim_end",
        "video_cuts",
        "voice_bank_folder_id",
    ):
        if opt_key in req_fields and hasattr(job.options, opt_key):
            val = getattr(job.options, opt_key)
            if val is not None:
                update_kwargs[opt_key] = val

    update_payload = ScriptUpdateRequest(**update_kwargs)
    job = job_manager.apply_script_and_timeline_update(job_id, update_payload)
    job.artifacts["srt"] = "subtitles_km.srt"
    await job_manager.broadcast(job_id)
    return job


@app.get("/api/voice-bank/folders")
async def get_voice_bank_folders():
    """List all series Voice Bank folders (including default General folder) with voice counts."""
    return await asyncio.to_thread(list_bank_folders)


@app.post("/api/voice-bank/folders")
async def create_voice_bank_folder_endpoint(payload: CreateBankFolderRequest):
    """Create a new series/story Voice Bank folder."""
    try:
        return await asyncio.to_thread(create_bank_folder, payload.name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.delete("/api/voice-bank/folders/{folder_id}")
async def delete_voice_bank_folder_endpoint(folder_id: str):
    """Safely delete a custom series Voice Bank folder and all saved voices inside it."""
    try:
        return await asyncio.to_thread(delete_bank_folder, folder_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/voice-bank")
async def get_voice_bank(folder_id: Optional[str] = Query(default=None)):
    """List saved character voices (optionally filtered by `folder_id`) with gender, age & folder metadata."""
    try:
        return await asyncio.to_thread(list_bank_voices, folder_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/voice-bank/upload")
async def upload_voice_bank_sample(
    file: UploadFile = File(..., description="Character voice sample (.wav, .mp3, .m4a, .flac, .ogg, .aac, .webm)"),
    name: Optional[str] = Form(default=None),
    folder_id: Optional[str] = Form(default=None),
    gender: Optional[str] = Form(default=None),
    age_group: Optional[str] = Form(default=None),
):
    """Upload and normalize a character reference voice directly into a Voice Bank folder."""
    filename = file.filename or "voice_sample.wav"
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_AUDIO_EXTENSIONS:
        await file.close()
        allowed_str = ", ".join(sorted(ALLOWED_AUDIO_EXTENSIONS))
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported audio format '{ext}'. Allowed formats: {allowed_str}.",
        )

    max_bytes = settings.max_voice_upload_size_mb * 1024 * 1024
    display_name = (name or Path(filename).stem or "Character Voice").strip()[:64]

    try:
        with tempfile.TemporaryDirectory(prefix="khmerdub_bank_upload_") as tmp_dir:
            tmp_root = Path(tmp_dir)
            raw_upload = tmp_root / f"upload{ext}"
            clean_wav = tmp_root / "ref.wav"

            written = 0
            async with aiofiles.open(raw_upload, "wb") as out_f:
                while True:
                    chunk = await file.read(512 * 1024)
                    if not chunk:
                        break
                    written += len(chunk)
                    if written > max_bytes:
                        raise OverflowError(
                            f"Voice sample exceeds {settings.max_voice_upload_size_mb} MB limit."
                        )
                    await out_f.write(chunk)

            if written == 0:
                raise ValueError("Uploaded voice file is empty (0 bytes).")

            dur_sec = await normalize_uploaded_reference_voice(
                raw_upload, clean_wav, max_duration_sec=10.0, sample_rate=44100
            )
            return await asyncio.to_thread(
                create_bank_voice,
                name=display_name,
                ref_wav=clean_wav,
                design_prompt="",
                folder_id=folder_id,
                duration_sec=dur_sec,
                gender=gender,
                age_group=age_group,
                already_conditioned=True,
            )
    except OverflowError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        await file.close()


@app.api_route("/api/voice-bank/{voice_ref:path}/audio", methods=["GET", "HEAD"])
async def stream_voice_bank_audio(request: Request, voice_ref: str):
    """Stream a saved Voice Bank character's `ref.wav` with HTTP Range support for auditioning."""
    wav_path = await asyncio.to_thread(get_bank_voice_wav_path, voice_ref)
    if wav_path is None or not wav_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Reference audio for Voice Bank character '{voice_ref}' not found.",
        )
    return _stream_media_with_range(request, wav_path, media_type="audio/wav")


@app.patch("/api/voice-bank/{voice_ref:path}")
async def update_voice_bank_character(voice_ref: str, payload: UpdateBankVoiceRequest):
    """Update `gender`, `age_group`, or `name` for a saved Voice Bank character."""
    try:
        return await asyncio.to_thread(
            update_bank_voice_traits,
            voice_ref,
            gender=payload.gender,
            age_group=payload.age_group,
            name=payload.name,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.delete("/api/voice-bank/{voice_ref:path}")
async def delete_voice_bank_character(voice_ref: str):
    """Safely delete an individual saved character voice from the Voice Bank."""
    try:
        return await asyncio.to_thread(delete_bank_voice, voice_ref)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/jobs/{job_id}/voice-bank")
async def add_voice_bank_character(job_id: str, payload: SaveJobSpeakerBankRequest):
    """Save a detected speaker's extracted reference WAV from a job into a Voice Bank folder."""
    try:
        job = job_manager.get_job(job_id)
        job_dir = job_manager.get_job_dir(job_id)
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    name = (payload.name or "").strip()
    speaker = next((s for s in job.speakers if s.speaker_id == payload.speaker_id), None)
    if not name or speaker is None:
        raise HTTPException(status_code=400, detail="A character name and a valid speaker are required.")
    ref = (job_dir / speaker.reference_audio_relpath).resolve()
    if not ref.is_relative_to(job_dir):
        raise HTTPException(status_code=400, detail="Invalid speaker reference audio path.")
    try:
        return await asyncio.to_thread(
            create_bank_voice,
            name=name,
            ref_wav=ref,
            design_prompt=(payload.design_prompt or "").strip(),
            folder_id=payload.folder_id,
            duration_sec=speaker.reference_duration_sec or None,
            gender=payload.gender,
            age_group=payload.age_group,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/jobs/{job_id}/approve", response_model=JobState)
@app.post("/api/jobs/{job_id}/render", response_model=JobState)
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
            detail="At least one segment must contain text before rendering.",
        )

    return await job_manager.approve_and_enqueue_phase2(job_id=job_id, payload=payload)


@app.post("/api/jobs/{job_id}/export-instrumental")
async def export_job_instrumental(job_id: str):
    """Generate `output_instrumental.mp4` from an existing job's Stage 1 accompaniment stem without re-running Demucs."""
    try:
        job = job_manager.get_job(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    if job.stage in {JobStage.QUEUED, JobStage.EXTRACT_SEPARATE}:
        raise HTTPException(
            status_code=409,
            detail=f"Stage 1 stem separation is still in progress ('{job.stage.value}'). Wait until stems are ready.",
        )

    try:
        updated_job = await job_manager.export_instrumental_video(job_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.error("Failed to export instrumental video for job %s: %s", job_id, exc)
        raise HTTPException(status_code=500, detail=f"Instrumental export failed: {exc}") from exc

    return {
        "job_id": updated_job.job_id,
        "job": updated_job.model_dump(),
        "download_url": f"/api/jobs/{updated_job.job_id}/media/instrumental_mp4?download=true",
        "stream_url": f"/api/jobs/{updated_job.job_id}/media/instrumental_mp4",
        "wav_download_url": f"/api/jobs/{updated_job.job_id}/media/instrumental_wav?download=true",
    }


@app.post("/api/jobs/{job_id}/overlay-audio", response_model=JobState)
@app.post("/api/jobs/{job_id}/extract-overlay-audio", response_model=JobState)
async def upload_overlay_audio_clip(
    job_id: str,
    audio_file: UploadFile = File(
        ...,
        description="External audio (.mp3, .wav, .m4a, .ogg, .flac, .aac) or video file (.mp4, .mkv, .mov, .webm, .avi) to extract audio from",
    ),
    start: float = Form(default=0.0),
    volume: float = Form(default=0.30),
    name: Optional[str] = Form(default=None),
):
    """Upload a music/SFX track or extract audio from an uploaded video onto `A2: Music / Sound`
    (works in both WAITING_REVIEW and COMPLETED states)."""
    try:
        job = job_manager.get_job(job_id)
    except KeyError as exc:
        await audio_file.close()
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    allowed_stages = {JobStage.WAITING_REVIEW, JobStage.COMPLETED, JobStage.FAILED}
    if job.stage not in allowed_stages:
        await audio_file.close()
        raise HTTPException(
            status_code=409,
            detail=f"Job is currently running stage '{job.stage.value}'; wait before adding music/sound.",
        )

    filename = audio_file.filename or "sound.mp3"
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_OVERLAY_AUDIO_EXTENSIONS:
        await audio_file.close()
        allowed_str = ", ".join(sorted(ALLOWED_OVERLAY_AUDIO_EXTENSIONS))
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported overlay format '{ext}'. Allowed formats: {allowed_str}.",
        )

    max_bytes = max(250, settings.max_upload_size_mb) * 1024 * 1024
    try:
        return await job_manager.add_overlay_audio(
            job_id=job_id,
            filename=filename,
            audio_stream=audio_file,
            start=start,
            volume=volume,
            name=name,
            max_bytes=max_bytes,
        )
    except OverflowError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        await audio_file.close()


@app.put("/api/jobs/{job_id}/overlay-audio", response_model=JobState)
async def update_overlay_audio_clips(
    job_id: str,
    payload: Union[List[OverlayAudioClip], OverlayAudioUpdateRequest],
):
    """Update `A2: Music / Sound` overlay clips (split clips, start, trim_start, trim_end, volume, fade_in, fade_out, muted)."""
    try:
        job = job_manager.get_job(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    allowed_stages = {JobStage.WAITING_REVIEW, JobStage.COMPLETED, JobStage.FAILED}
    if job.stage not in allowed_stages:
        raise HTTPException(
            status_code=409,
            detail=f"Job is currently running stage '{job.stage.value}'; wait before editing overlay audio.",
        )

    clips = payload if isinstance(payload, list) else payload.resolved_clips()
    try:
        return await job_manager.update_overlay_audio_clips(job_id=job_id, clips=clips)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.delete("/api/jobs/{job_id}/overlay-audio/{clip_id}", response_model=JobState)
async def delete_overlay_audio_clip(job_id: str, clip_id: str):
    """Delete an `A2: Music / Sound` overlay clip and remove its WAV file only if no other split clip references it."""
    try:
        job = job_manager.get_job(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    allowed_stages = {JobStage.WAITING_REVIEW, JobStage.COMPLETED, JobStage.FAILED}
    if job.stage not in allowed_stages:
        raise HTTPException(
            status_code=409,
            detail=f"Job is currently running stage '{job.stage.value}'; wait before deleting overlay audio.",
        )

    try:
        return await job_manager.delete_overlay_audio_clip(job_id=job_id, clip_id=clip_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.api_route("/api/jobs/{job_id}/overlay-audio/{clip_id}/audio", methods=["GET", "HEAD"])
async def stream_overlay_audio_clip(request: Request, job_id: str, clip_id: str):
    """Stream an `A2: Music / Sound` 48kHz stereo WAV clip with HTTP Range support for live preview."""
    try:
        job = job_manager.get_job(job_id)
        job_dir = job_manager.get_job_dir(job_id)
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    clip = next((c for c in job.overlay_audio_clips if c.id == clip_id), None)
    if clip is None:
        raise HTTPException(status_code=404, detail=f"Overlay audio clip '{clip_id}' not found.")

    wav_path = (job_dir / clip.audio_relpath).resolve()
    if not wav_path.is_relative_to(job_dir) or not wav_path.is_file():
        raise HTTPException(status_code=404, detail="Overlay audio file missing on disk.")

    return _stream_media_with_range(request, wav_path, media_type="audio/wav", no_cache=True)


@app.post("/api/jobs/{job_id}/remix-sound", response_model=JobState)
async def fast_stage5_remix_sound(job_id: str):
    """Fast Stage-5-only audio remix: mixes existing Stage 4 dubbed dialogue, BGM/SFX, gated original vocals,
    and A2 overlay music/sound into the master `.MP4` without re-running Stage 1, Stage 2, or Stage 4 TTS."""
    try:
        job = job_manager.get_job(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    allowed_stages = {JobStage.WAITING_REVIEW, JobStage.COMPLETED, JobStage.FAILED}
    if job.stage not in allowed_stages:
        raise HTTPException(
            status_code=409,
            detail=f"Job is currently running stage '{job.stage.value}'; wait before remixing sound.",
        )

    try:
        return await job_manager.remix_sound_only(job_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except Exception as exc:
        logger.error("Fast Stage 5 remix-sound failed for job %s: %s", job_id, exc)
        raise HTTPException(status_code=500, detail=f"Sound remix failed: {exc}") from exc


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
    except FileNotFoundError as exc:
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

    rel = (
        (seg.aligned_audio_relpath or seg.tts_audio_relpath)
        if prefer_aligned
        else (seg.tts_audio_relpath or seg.aligned_audio_relpath)
    )
    if not rel:
        raise HTTPException(status_code=404, detail=f"Segment #{segment_id} has not been synthesized yet.")

    wav_path = (job_dir / rel).resolve()
    if not wav_path.is_relative_to(job_dir) or not wav_path.exists():
        raise HTTPException(status_code=404, detail="Segment audio file missing on disk.")

    return _stream_media_with_range(request, wav_path, media_type="audio/wav")


@app.post("/api/jobs/{job_id}/voices/custom", response_model=JobState)
@app.post("/api/jobs/{job_id}/custom-voices", response_model=JobState)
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


@app.post("/api/jobs/{job_id}/custom-voices/{voice_id}/save-to-bank")
async def save_job_custom_voice_to_bank(
    job_id: str,
    voice_id: str,
    payload: SaveCustomVoiceToBankRequest,
):
    """Promote/save a job-local custom reference voice into a permanent Series Voice Bank folder."""
    try:
        job = job_manager.get_job(job_id)
        job_dir = job_manager.get_job_dir(job_id)
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    custom_prof = next((c for c in job.custom_voices if c.voice_id == voice_id), None)
    if custom_prof is None:
        raise HTTPException(status_code=404, detail=f"Custom voice '{voice_id}' not found in job '{job_id}'.")

    src_wav = (job_dir / custom_prof.audio_relpath).resolve()
    if not src_wav.is_relative_to(job_dir) or not src_wav.is_file():
        raise HTTPException(status_code=404, detail="Custom voice WAV file missing on disk.")

    final_name = (payload.name or "").strip() or custom_prof.name
    try:
        return await asyncio.to_thread(
            create_bank_voice,
            name=final_name,
            ref_wav=src_wav,
            design_prompt="",
            folder_id=payload.folder_id,
            duration_sec=custom_prof.duration_sec or None,
            gender=payload.gender,
            age_group=payload.age_group,
            prompt_text=(custom_prof.prompt_text or None),
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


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
    """Stream or download job media artifacts (`original_video`, `dubbed_video`, `background_wav`, `srt`, `stage2_srt`, etc.)."""
    try:
        job = job_manager.get_job(job_id)
        job_dir = job_manager.get_job_dir(job_id)
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    rel: Optional[str] = None
    if artifact_key == "dubbed_video":
        if job.output_video_relpath and (job_dir / job.output_video_relpath).is_file():
            rel = job.output_video_relpath
        elif job.artifacts.get("dubbed_video") and (job_dir / job.artifacts["dubbed_video"]).is_file():
            rel = job.artifacts["dubbed_video"]
        elif (job_dir / "dubbed_khmer.mp4").is_file():
            rel = "dubbed_khmer.mp4"
    else:
        rel = job.artifacts.get(artifact_key)

    if not rel:
        if artifact_key == "instrumental_wav":
            accomp = resolve_accompaniment_wav(job_dir, job)
            if accomp is not None and job_dir in accomp.parents:
                rel = accomp.relative_to(job_dir).as_posix()
        else:
            fallback_files = {
                "dubbed_video": "dubbed_khmer.mp4",
                "instrumental_mp4": "output_instrumental.mp4",
                "srt": "subtitles_km.srt",
                "stage2_srt": "subtitles_stage2.srt",
                "script_json": "script_segments.json",
            }
            candidate = fallback_files.get(artifact_key)
            if candidate and (job_dir / candidate).exists():
                rel = candidate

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
        "instrumental_mp4": f"{stem}_instrumental.mp4",
        "instrumental_wav": "instrumental_bgm.wav",
        "srt": f"{stem}_subtitles.srt",
        "stage2_srt": f"{stem}_stage2.srt",
        "script_json": f"{stem}_script.json",
        "original_video": job.original_filename,
    }
    dl_name = download_names.get(artifact_key, file_path.name) if download else None

    return _stream_media_with_range(
        request,
        file_path,
        media_type=mime,
        download_filename=dl_name,
        no_cache=True,
    )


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


@app.get("/favicon.ico", include_in_schema=False)
async def serve_favicon():
    return Response(status_code=204)


@app.get("/", include_in_schema=False)
async def serve_frontend_index():
    index_file = FRONTEND_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(
        index_file,
        media_type="text/html; charset=utf-8",
        headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=settings.app_host, port=settings.app_port)