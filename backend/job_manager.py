"""Asyncio Background Job Queue, Persistent State Store, Single-Clip Regen, Custom Voices & WebSockets."""

from __future__ import annotations

import asyncio
import re
import shutil
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Literal, Optional, Set, Tuple

import aiofiles
from fastapi import WebSocket

from backend.config import settings
from backend.models import (
    CustomVoiceProfile,
    JobOptions,
    JobStage,
    JobState,
    ScriptUpdateRequest,
    SingleClipRegenRequest,
    TTSModeEnum,
    TranscriptSegment,
    VideoCutRange,
)
from backend.pipeline.orchestrator import (
    execute_phase1_analyze_and_translate,
    execute_phase2_synthesize_and_remix,
)
from backend.pipeline.remixing import (
    compute_video_keep_ranges,
    remap_segments_for_keep_ranges,
)
from backend.pipeline.translator import save_editable_script_artifacts
from backend.pipeline.tts_cloning import synthesize_single_segment
from backend.utils.ffmpeg_utils import normalize_uploaded_reference_voice
from backend.utils.khmer_nlp import estimate_khmer_spoken_duration
from backend.utils.logging_utils import get_logger

logger = get_logger("dubstudio.jobs")

QueuePhase = Literal["phase1", "phase2"]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class JobManager:
    """Manages job lifecycle, sequential/bounded GPU execution, single-clip regen, and WebSockets."""

    def __init__(self, workspace_dir: Path, max_workers: int = 1) -> None:
        self.workspace_dir = workspace_dir
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.max_workers = max(1, max_workers)

        self._jobs: Dict[str, JobState] = {}
        self._job_locks: Dict[str, asyncio.Lock] = {}
        self._queue: asyncio.Queue[Tuple[str, QueuePhase]] = asyncio.Queue()
        self._workers: List[asyncio.Task] = []
        self._subscribers: Dict[str, Set[WebSocket]] = {}
        self._load_existing_jobs()

    def _get_lock(self, job_id: str) -> asyncio.Lock:
        if job_id not in self._job_locks:
            self._job_locks[job_id] = asyncio.Lock()
        return self._job_locks[job_id]

    def _load_existing_jobs(self) -> None:
        for state_file in sorted(self.workspace_dir.glob("*/job_state.json")):
            try:
                job = JobState.model_validate_json(state_file.read_text(encoding="utf-8"))
                if job.stage in {
                    JobStage.QUEUED,
                    JobStage.EXTRACT_SEPARATE,
                    JobStage.ASR_DIARIZE,
                    JobStage.TRANSLATE,
                    JobStage.TTS_CLONING,
                    JobStage.REMIX_RENDER,
                }:
                    job.stage = JobStage.FAILED
                    job.error_detail = "Server restarted while job was running."
                    job.status_message = "Interrupted by server restart."
                self._jobs[job.job_id] = job
            except Exception as exc:
                logger.warning("Skipping corrupt job state %s: %s", state_file, exc)

    async def start_workers(self) -> None:
        if self._workers:
            return
        for idx in range(self.max_workers):
            task = asyncio.create_task(self._worker_loop(idx + 1), name=f"dub-worker-{idx + 1}")
            self._workers.append(task)
        logger.info("Started %d background pipeline worker(s).", len(self._workers))

    async def stop_workers(self) -> None:
        for task in self._workers:
            task.cancel()
        if self._workers:
            await asyncio.gather(*self._workers, return_exceptions=True)
        self._workers.clear()

    async def _worker_loop(self, worker_id: int) -> None:
        while True:
            job_id, phase = await self._queue.get()
            try:
                logger.info("[Worker %d] Starting %s for job %s", worker_id, phase, job_id)
                if phase == "phase1":
                    await execute_phase1_analyze_and_translate(job_id, self)
                elif phase == "phase2":
                    await execute_phase2_synthesize_and_remix(job_id, self)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                tb = traceback.format_exc()
                logger.error("[Worker %d] Job %s failed in %s: %s\n%s", worker_id, job_id, phase, exc, tb)
                await self.fail_job(job_id, str(exc))
            finally:
                self._queue.task_done()

    def get_job_dir(self, job_id: str) -> Path:
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", job_id or ""):
            raise ValueError("Invalid job_id format.")
        root = self.workspace_dir.resolve()
        path = (root / job_id).resolve()
        if path.parent != root:
            raise ValueError("Invalid job_id path traversal detected.")
        return path

    def get_job(self, job_id: str) -> JobState:
        job = self._jobs.get(job_id)
        if not job:
            raise KeyError(f"Job '{job_id}' not found.")
        return job

    def list_jobs(self) -> List[JobState]:
        return sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)

    def save_job(self, job: JobState) -> None:
        job.updated_at = _utc_now_iso()
        job_dir = self.get_job_dir(job.job_id)
        job_dir.mkdir(parents=True, exist_ok=True)
        state_file = job_dir / "job_state.json"
        state_file.write_text(job.model_dump_json(indent=2), encoding="utf-8")
        self._jobs[job.job_id] = job

    async def create_and_enqueue_job(
        self,
        original_filename: str,
        video_bytes_stream,
        options: JobOptions,
        max_bytes: int,
    ) -> JobState:
        job_id = uuid.uuid4().hex[:12]
        job_dir = self.get_job_dir(job_id)
        job_dir.mkdir(parents=True, exist_ok=True)

        ext = Path(original_filename).suffix.lower() or ".mp4"
        safe_video_name = f"original_input{ext}"
        video_dest = job_dir / safe_video_name

        written = 0
        chunk_size = 1024 * 1024
        try:
            async with aiofiles.open(video_dest, "wb") as out_f:
                while True:
                    chunk = await video_bytes_stream.read(chunk_size)
                    if not chunk:
                        break
                    written += len(chunk)
                    if written > max_bytes:
                        raise OverflowError(
                            f"Uploaded file exceeds maximum allowed size of {settings.max_upload_size_mb} MB."
                        )
                    await out_f.write(chunk)
            if written == 0:
                raise ValueError("Uploaded video file is empty (0 bytes).")
        except Exception:
            shutil.rmtree(job_dir, ignore_errors=True)
            raise

        now = _utc_now_iso()
        job = JobState(
            job_id=job_id,
            original_filename=original_filename,
            created_at=now,
            updated_at=now,
            stage=JobStage.QUEUED,
            progress_pct=1.0,
            status_message="Video uploaded. Waiting in pipeline queue...",
            options=options,
            artifacts={"original_video": safe_video_name},
        )
        self.save_job(job)
        await self._queue.put((job_id, "phase1"))
        await self.broadcast(job_id)
        return job

    def apply_script_and_timeline_update(
        self,
        job_id: str,
        payload: ScriptUpdateRequest,
    ) -> JobState:
        """Persist NLE timeline edits (positions, trims, splits, voice styles, prosody, track volume/mute)."""
        job = self.get_job(job_id)
        job_dir = self.get_job_dir(job_id)

        existing_by_id: Dict[int, TranscriptSegment] = {s.id: s for s in job.segments}
        max_existing_id = max(existing_by_id.keys(), default=0)
        seen_ids: set[int] = set()

        if payload.speaker_voice_overrides:
            for spk in job.speakers:
                if spk.speaker_id in payload.speaker_voice_overrides:
                    spk.default_voice_profile = payload.speaker_voice_overrides[spk.speaker_id]

        cleaned: List[TranscriptSegment] = []
        ordered_in = sorted(payload.segments, key=lambda s: float(s.start))

        for seg in ordered_in:
            seg_id = int(seg.id) if seg.id and int(seg.id) > 0 else 0
            is_new_or_split = seg_id == 0 or seg_id in seen_ids
            if is_new_or_split:
                max_existing_id += 1
                seg_id = max_existing_id
            seen_ids.add(seg_id)

            prev = None if is_new_or_split else existing_by_id.get(seg_id)
            km = (seg.km_text or "").strip()
            src_text = (seg.source_text or seg.zh_text or (prev.source_text if prev else "") or "").strip()
            est_dur = estimate_khmer_spoken_duration(
                km,
                settings.khmer_syllables_per_sec,
                speed=seg.speed,
            )

            start_val = round(max(0.0, float(seg.start)), 3)
            end_val = round(max(start_val + 0.12, float(seg.end)), 3)

            # Preserve generated TTS audio paths & waveform peaks if segment wasn't newly split
            raw_rel = seg.raw_tts_audio_relpath or (prev.raw_tts_audio_relpath if prev else None)
            tts_rel = seg.tts_audio_relpath or (prev.tts_audio_relpath if prev else None)
            tts_dur = seg.tts_duration_sec if seg.tts_duration_sec is not None else (prev.tts_duration_sec if prev else None)
            peaks = seg.waveform_peaks if seg.waveform_peaks is not None else (prev.waveform_peaks if prev else None)
            aligned_rel = prev.aligned_audio_relpath if prev else None
            applied_atempo = prev.applied_atempo if prev else None

            if prev and (
                prev.km_text.strip() != km
                or prev.voice_profile != seg.voice_profile
                or prev.emotion != seg.emotion
                or abs(prev.pitch_semitones - seg.pitch_semitones) >= 0.05
                or abs(prev.speed - seg.speed) >= 0.015
                or abs(prev.gain_db - seg.gain_db) >= 0.05
                or abs((prev.end - prev.start) - (end_val - start_val)) >= 0.05
                or abs(prev.trim_start_sec - float(seg.trim_start_sec or 0.0)) >= 0.02
                or abs(prev.trim_end_sec - float(seg.trim_end_sec or 0.0)) >= 0.02
            ):
                aligned_rel = None

            cleaned.append(
                TranscriptSegment(
                    id=seg_id,
                    start=start_val,
                    end=end_val,
                    orig_start=seg.orig_start if seg.orig_start is not None else (prev.orig_start if prev else start_val),
                    orig_end=seg.orig_end if seg.orig_end is not None else (prev.orig_end if prev else end_val),
                    trim_start_sec=round(max(0.0, float(seg.trim_start_sec or 0.0)), 3),
                    trim_end_sec=round(max(0.0, float(seg.trim_end_sec or 0.0)), 3),
                    fade_in_sec=round(min(2.0, max(0.0, float(seg.fade_in_sec if seg.fade_in_sec is not None else 0.015))), 3),
                    fade_out_sec=round(min(2.0, max(0.0, float(seg.fade_out_sec if seg.fade_out_sec is not None else 0.020))), 3),
                    speaker_id=seg.speaker_id,
                    source_lang=seg.source_lang or (prev.source_lang if prev else "zh"),
                    source_text=src_text,
                    zh_text=src_text,
                    km_text=km,
                    voice_profile=seg.voice_profile or "clone",
                    emotion=seg.emotion,
                    pitch_semitones=seg.pitch_semitones,
                    speed=seg.speed,
                    expressiveness=seg.expressiveness,
                    gain_db=seg.gain_db,
                    est_km_duration=est_dur,
                    raw_tts_audio_relpath=raw_rel,
                    tts_audio_relpath=tts_rel,
                    tts_duration_sec=tts_dur,
                    aligned_audio_relpath=aligned_rel,
                    applied_atempo=applied_atempo,
                    waveform_peaks=peaks,
                )
            )

        job.segments = cleaned
        for spk in job.speakers:
            spk_segs = [s for s in cleaned if s.speaker_id == spk.speaker_id]
            spk.segment_count = len(spk_segs)
            spk.total_speech_sec = round(sum(max(0.0, s.end - s.start) for s in spk_segs), 3)

        if payload.tts_mode is not None:
            job.options.tts_mode = payload.tts_mode
        if payload.translation_tone is not None:
            job.options.translation_tone = payload.translation_tone
        if payload.burn_subtitles is not None:
            job.options.burn_subtitles = payload.burn_subtitles
        if payload.bgm_ducking is not None:
            job.options.bgm_ducking = payload.bgm_ducking
        if payload.bgm_volume is not None:
            job.options.bgm_volume = round(min(2.0, max(0.0, float(payload.bgm_volume))), 3)
        if payload.bgm_muted is not None:
            job.options.bgm_muted = payload.bgm_muted
        if payload.vocals_volume is not None:
            job.options.vocals_volume = round(min(2.0, max(0.0, float(payload.vocals_volume))), 3)
        if payload.vocals_muted is not None:
            job.options.vocals_muted = payload.vocals_muted
        if payload.video_trim_start is not None:
            max_dur = job.video_duration_sec if job.video_duration_sec > 0 else 1e9
            job.options.video_trim_start = round(
                min(max(0.0, float(payload.video_trim_start)), max(0.0, max_dur - 0.1)), 3
            )
        if payload.video_trim_end is not None:
            max_dur = job.video_duration_sec if job.video_duration_sec > 0 else float(payload.video_trim_end)
            if payload.video_trim_end <= 0.0 or (job.video_duration_sec > 0 and payload.video_trim_end >= job.video_duration_sec - 0.02):
                job.options.video_trim_end = None
            else:
                job.options.video_trim_end = round(
                    min(max(job.options.video_trim_start + 0.1, float(payload.video_trim_end)), max_dur), 3
                )
        if payload.video_cuts is not None:
            max_dur = job.video_duration_sec if job.video_duration_sec > 0 else 1e9
            norm_cuts = []
            for cut in sorted(payload.video_cuts, key=lambda c: c.start):
                c_s = round(max(0.0, min(cut.start, max_dur)), 3)
                c_e = round(max(c_s, min(cut.end, max_dur)), 3)
                if c_e - c_s < 0.05:
                    continue
                if norm_cuts and c_s <= norm_cuts[-1].end + 0.02:
                    norm_cuts[-1].end = max(norm_cuts[-1].end, c_e)
                else:
                    norm_cuts.append(VideoCutRange(start=c_s, end=c_e))
            job.options.video_cuts = norm_cuts

        srt_segs = job.segments
        if job.video_duration_sec > 0:
            keep_ranges, has_edits = compute_video_keep_ranges(
                duration_sec=job.video_duration_sec,
                video_trim_start=job.options.video_trim_start,
                video_trim_end=job.options.video_trim_end,
                video_cuts=job.options.video_cuts,
            )
            if has_edits:
                srt_segs = remap_segments_for_keep_ranges(job.segments, keep_ranges)

        save_editable_script_artifacts(job.segments, job_dir, srt_segments=srt_segs)
        job.artifacts["script_json"] = "script_segments.json"
        job.artifacts["srt"] = "subtitles_km.srt"
        self.save_job(job)
        return job

    async def approve_and_enqueue_phase2(
        self,
        job_id: str,
        payload: ScriptUpdateRequest,
    ) -> JobState:
        async with self._get_lock(job_id):
            job = self.apply_script_and_timeline_update(job_id, payload)
            job.error_detail = None
            job.stage = JobStage.QUEUED
            job.progress_pct = 62.5
            job.status_message = "Timeline & script approved! Queued for Khmer voice cloning & final video remix..."
            self.save_job(job)
        await self._queue.put((job_id, "phase2"))
        await self.broadcast(job_id)
        return job

    async def retry_job(self, job_id: str) -> JobState:
        """Re-queue a failed job. Phase 1 resumes (reusing Stage 1 stems); jobs that already have
        Khmer segments re-run Phase 2."""
        async with self._get_lock(job_id):
            job = self.get_job(job_id)
            if job.stage != JobStage.FAILED:
                raise ValueError(f"Only failed jobs can be retried (current stage: {job.stage.value}).")
            has_script = bool(job.segments) and any((s.km_text or "").strip() for s in job.segments)
            phase: QueuePhase = "phase2" if has_script and job.artifacts.get("script_json") else "phase1"
            job.error_detail = None
            job.stage = JobStage.QUEUED
            job.status_message = f"Retry queued ({'render' if phase == 'phase2' else 'analysis & translation'})..."
            self.save_job(job)
        await self._queue.put((job_id, phase))
        await self.broadcast(job_id)
        return job

    async def regenerate_single_clip(
        self,
        job_id: str,
        segment_id: int,
        req: SingleClipRegenRequest,
    ) -> JobState:
        """Synthesize or re-apply prosody DSP for a single segment immediately for live timeline preview."""
        async with self._get_lock(job_id):
            job = self.get_job(job_id)
            job_dir = self.get_job_dir(job_id)

            seg = next((s for s in job.segments if s.id == segment_id), None)
            if seg is None:
                raise KeyError(f"Segment #{segment_id} not found in job '{job_id}'.")

            if req.km_text is not None:
                seg.km_text = req.km_text.strip()
            if req.speaker_id is not None:
                seg.speaker_id = req.speaker_id
            if req.voice_profile is not None:
                seg.voice_profile = req.voice_profile
            if req.emotion is not None:
                seg.emotion = req.emotion
            if req.pitch_semitones is not None:
                seg.pitch_semitones = req.pitch_semitones
            if req.speed is not None:
                seg.speed = req.speed
            if req.expressiveness is not None:
                seg.expressiveness = req.expressiveness
            if req.gain_db is not None:
                seg.gain_db = req.gain_db
            if req.fade_in_sec is not None:
                seg.fade_in_sec = req.fade_in_sec
            if req.fade_out_sec is not None:
                seg.fade_out_sec = req.fade_out_sec
            if req.start is not None:
                seg.start = round(max(0.0, float(req.start)), 3)
            if req.end is not None:
                seg.end = round(max(seg.start + 0.12, float(req.end)), 3)

            if req.apply_voice_to_speaker and req.voice_profile is not None:
                for spk in job.speakers:
                    if spk.speaker_id == seg.speaker_id:
                        spk.default_voice_profile = req.voice_profile
                for other_seg in job.segments:
                    if other_seg.speaker_id == seg.speaker_id:
                        other_seg.voice_profile = req.voice_profile

            seg.est_km_duration = estimate_khmer_spoken_duration(
                seg.km_text,
                settings.khmer_syllables_per_sec,
                speed=seg.speed,
            )

            mode: TTSModeEnum = req.tts_mode or job.options.tts_mode
            await synthesize_single_segment(
                segment=seg,
                speakers=job.speakers,
                custom_voices=job.custom_voices,
                tts_mode=mode,
                job_dir=job_dir,
                dsp_only=req.dsp_only_if_cached,
            )

            srt_segs = job.segments
            if job.video_duration_sec > 0:
                keep_ranges, has_edits = compute_video_keep_ranges(
                    duration_sec=job.video_duration_sec,
                    video_trim_start=job.options.video_trim_start,
                    video_trim_end=job.options.video_trim_end,
                    video_cuts=job.options.video_cuts,
                )
                if has_edits:
                    srt_segs = remap_segments_for_keep_ranges(job.segments, keep_ranges)

            save_editable_script_artifacts(job.segments, job_dir, srt_segments=srt_segs)
            self.save_job(job)

        await self.broadcast(job_id)
        return job

    async def add_custom_voice(
        self,
        job_id: str,
        filename: str,
        voice_name: Optional[str],
        audio_stream,
        max_bytes: int,
    ) -> Tuple[CustomVoiceProfile, JobState]:
        """Store and normalize a user-uploaded `.wav`/`.mp3` custom reference voice sample."""
        async with self._get_lock(job_id):
            job = self.get_job(job_id)
            job_dir = self.get_job_dir(job_id)

            custom_dir = job_dir / "custom_voices"
            custom_dir.mkdir(parents=True, exist_ok=True)
            voice_id = f"cv_{uuid.uuid4().hex[:8]}"
            ext = Path(filename or "sample.wav").suffix.lower() or ".wav"
            raw_upload = custom_dir / f"{voice_id}_upload{ext}"
            clean_wav = custom_dir / f"{voice_id}.wav"

            written = 0
            try:
                async with aiofiles.open(raw_upload, "wb") as out_f:
                    while True:
                        chunk = await audio_stream.read(512 * 1024)
                        if not chunk:
                            break
                        written += len(chunk)
                        if written > max_bytes:
                            raise OverflowError(
                                f"Custom voice sample exceeds {settings.max_voice_upload_size_mb} MB limit."
                            )
                        await out_f.write(chunk)
                if written == 0:
                    raise ValueError("Uploaded voice file is empty (0 bytes).")

                dur_sec = await normalize_uploaded_reference_voice(raw_upload, clean_wav, max_duration_sec=20.0)
            except Exception:
                clean_wav.unlink(missing_ok=True)
                raise
            finally:
                raw_upload.unlink(missing_ok=True)

            display_name = (voice_name or Path(filename).stem or "Custom Voice").strip()[:48]
            profile = CustomVoiceProfile(
                voice_id=voice_id,
                name=display_name,
                audio_relpath=clean_wav.relative_to(job_dir).as_posix(),
                duration_sec=dur_sec,
                created_at=_utc_now_iso(),
            )
            job.custom_voices.append(profile)
            self.save_job(job)

        await self.broadcast(job_id)
        return profile, job

    async def set_stage(
        self,
        job_id: str,
        stage: JobStage,
        progress_pct: float,
        message: str,
    ) -> None:
        job = self.get_job(job_id)
        job.stage = stage
        job.progress_pct = round(min(100.0, max(0.0, progress_pct)), 1)
        job.status_message = message
        if stage != JobStage.FAILED:
            job.error_detail = None
        self.save_job(job)
        await self.broadcast(job_id)

    async def update_progress(
        self,
        job_id: str,
        progress_pct: float,
        message: str,
    ) -> None:
        job = self.get_job(job_id)
        job.progress_pct = round(min(100.0, max(0.0, progress_pct)), 1)
        job.status_message = message
        self.save_job(job)
        await self.broadcast(job_id)

    async def fail_job(self, job_id: str, error_msg: str) -> None:
        job = self.get_job(job_id)
        job.stage = JobStage.FAILED
        job.error_detail = error_msg
        job.status_message = f"Pipeline error: {error_msg}"
        self.save_job(job)
        await self.broadcast(job_id)

    async def subscribe(self, job_id: str, websocket: WebSocket) -> None:
        await websocket.accept()
        self._subscribers.setdefault(job_id, set()).add(websocket)
        if job_id in self._jobs:
            await websocket.send_text(self._jobs[job_id].model_dump_json())

    def unsubscribe(self, job_id: str, websocket: WebSocket) -> None:
        subs = self._subscribers.get(job_id)
        if subs:
            subs.discard(websocket)
            if not subs:
                self._subscribers.pop(job_id, None)

    async def broadcast(self, job_id: str) -> None:
        subs = list(self._subscribers.get(job_id, set()))
        if not subs or job_id not in self._jobs:
            return
        payload = self._jobs[job_id].model_dump_json()
        stale: List[WebSocket] = []
        for ws in subs:
            try:
                await ws.send_text(payload)
            except Exception:
                stale.append(ws)
        for ws in stale:
            self.unsubscribe(job_id, ws)
