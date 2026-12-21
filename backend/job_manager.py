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
    OverlayAudioClip,
    ScriptUpdateRequest,
    SingleClipRegenRequest,
    TTSModeEnum,
    TranscriptSegment,
    VideoCutRange,
)
from backend.pipeline.orchestrator import (
    execute_phase1_analyze_and_translate,
    execute_phase2_synthesize_and_remix,
    prepare_stage3_without_asr,
)
from backend.pipeline.remixing import (
    compute_video_keep_ranges,
    remap_segments_for_keep_ranges,
    resolve_accompaniment_wav,
    run_audio_remixing_and_mux,
    run_instrumental_only_mux,
)
from backend.pipeline.translator import save_editable_script_artifacts
from backend.pipeline.tts_cloning import (
    synthesize_single_segment,
    transcribe_reference_prompt_text_sync,
)
from backend.utils.ffmpeg_utils import (
    compute_waveform_peaks,
    normalize_uploaded_reference_voice,
    probe_audio_duration,
    probe_media,
    run_cmd,
)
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
        self._active_tasks: Dict[str, asyncio.Task] = {}
        self._skipped_stage2_jobs: Set[str] = set()
        self._stopping: bool = False
        self._subscribers: Dict[str, Set[WebSocket]] = {}
        self._load_existing_jobs()

    def is_stage2_skipped(self, job_id: str) -> bool:
        return job_id in self._skipped_stage2_jobs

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
        self._stopping = False
        for idx in range(self.max_workers):
            task = asyncio.create_task(self._worker_loop(idx + 1), name=f"dub-worker-{idx + 1}")
            self._workers.append(task)
        logger.info("Started %d background pipeline worker(s).", len(self._workers))

    async def stop_workers(self) -> None:
        self._stopping = True
        for task in list(self._active_tasks.values()):
            task.cancel()
        for task in self._workers:
            task.cancel()
        if self._workers:
            await asyncio.gather(*self._workers, return_exceptions=True)
        self._active_tasks.clear()
        self._workers.clear()

    async def _worker_loop(self, worker_id: int) -> None:
        while True:
            job_id, phase = await self._queue.get()
            phase_task: Optional[asyncio.Task] = None
            try:
                logger.info("[Worker %d] Starting %s for job %s", worker_id, phase, job_id)
                if phase == "phase1":
                    self._skipped_stage2_jobs.discard(job_id)
                    phase_task = asyncio.create_task(
                        execute_phase1_analyze_and_translate(job_id, self),
                        name=f"job-{job_id}-phase1",
                    )
                elif phase == "phase2":
                    phase_task = asyncio.create_task(
                        execute_phase2_synthesize_and_remix(job_id, self),
                        name=f"job-{job_id}-phase2",
                    )
                if phase_task is not None:
                    self._active_tasks[job_id] = phase_task
                    await phase_task
            except asyncio.CancelledError:
                if self._stopping:
                    if phase_task is not None and not phase_task.done():
                        phase_task.cancel()
                    raise
                if job_id in self._skipped_stage2_jobs:
                    logger.info(
                        "[Worker %d] Job %s Stage 2 cancelled via skip-stage2 rescue; worker ready for next task.",
                        worker_id,
                        job_id,
                    )
                else:
                    raise
            except Exception as exc:
                if phase == "phase1" and job_id in self._skipped_stage2_jobs:
                    logger.info(
                        "[Worker %d] Ignoring post-rescue exception for job %s: %s",
                        worker_id,
                        job_id,
                        exc,
                    )
                else:
                    tb = traceback.format_exc()
                    logger.error("[Worker %d] Job %s failed in %s: %s\n%s", worker_id, job_id, phase, exc, tb)
                    await self.fail_job(job_id, str(exc))
            finally:
                if phase_task is not None and self._active_tasks.get(job_id) is phase_task:
                    self._active_tasks.pop(job_id, None)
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

    @staticmethod
    def _clear_stale_tts_outputs(job: JobState) -> None:
        """Clear stale aligned clips & rendered artifacts after switching Stage 4 TTS engines."""
        for seg in job.segments:
            seg.aligned_audio_relpath = None
            seg.applied_atempo = None
        for artifact_key in ("dubbed_video", "mixed_audio", "khmer_vocals"):
            job.artifacts.pop(artifact_key, None)

    async def update_tts_mode(self, job_id: str, tts_mode: TTSModeEnum) -> JobState:
        """Switch a job's Stage 4 TTS engine and clear stale aligned/rendered artifacts."""
        async with self._get_lock(job_id):
            job = self.get_job(job_id)
            if job.options.tts_mode != tts_mode:
                logger.info(
                    "Job %s TTS engine switched: %s -> %s",
                    job_id,
                    job.options.tts_mode.value,
                    tts_mode.value,
                )
                job.options.tts_mode = tts_mode
                self._clear_stale_tts_outputs(job)
                self.save_job(job)
        await self.broadcast(job_id)
        return job

    async def create_and_enqueue_job(
        self,
        original_filename: str,
        video_bytes_stream,
        options: JobOptions,
        max_bytes: int,
        initial_srt_bytes: Optional[bytes] = None,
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

            artifacts: Dict[str, str] = {"original_video": safe_video_name}
            if initial_srt_bytes and initial_srt_bytes.strip():
                srt_dest = job_dir / "initial_subtitles.srt"
                async with aiofiles.open(srt_dest, "wb") as srt_f:
                    await srt_f.write(initial_srt_bytes)
                artifacts["initial_srt"] = "initial_subtitles.srt"
                if not options.remove_vocals_only:
                    options.skip_stage2_asr = True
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
            artifacts=artifacts,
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

        old_tts_mode = job.options.tts_mode
        tts_mode_changed = payload.tts_mode is not None and payload.tts_mode != old_tts_mode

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

            # Preserve generated TTS audio paths & waveform peaks if segment text & voice identity are unchanged
            text_changed = bool(prev and prev.km_text.strip() != km)
            voice_changed = bool(prev and (prev.voice_profile or "clone").strip() != (seg.voice_profile or "clone").strip())
            if text_changed or voice_changed:
                raw_rel = None if voice_changed else seg.raw_tts_audio_relpath
                tts_rel = None if voice_changed else seg.tts_audio_relpath
                tts_dur = None if voice_changed else seg.tts_duration_sec
                peaks = None if voice_changed else seg.waveform_peaks
                aligned_rel = None
                applied_atempo = None
            else:
                raw_rel = seg.raw_tts_audio_relpath or (prev.raw_tts_audio_relpath if prev else None)
                tts_rel = seg.tts_audio_relpath or (prev.tts_audio_relpath if prev else None)
                tts_dur = seg.tts_duration_sec if seg.tts_duration_sec is not None else (prev.tts_duration_sec if prev else None)
                peaks = seg.waveform_peaks if seg.waveform_peaks is not None else (prev.waveform_peaks if prev else None)
                aligned_rel = None if tts_mode_changed else (prev.aligned_audio_relpath if prev else None)
                applied_atempo = None if tts_mode_changed else (prev.applied_atempo if prev else None)

            if prev and (
                text_changed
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
                    inferred_gender=seg.inferred_gender if seg.inferred_gender is not None else (prev.inferred_gender if prev else None),
                    inferred_age=seg.inferred_age if seg.inferred_age is not None else (prev.inferred_age if prev else None),
                    suggested_character=seg.suggested_character if seg.suggested_character is not None else (prev.suggested_character if prev else None),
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
        if tts_mode_changed:
            logger.info(
                "Job %s TTS engine switched during timeline update: %s -> %s",
                job_id,
                old_tts_mode.value,
                job.options.tts_mode.value,
            )
            self._clear_stale_tts_outputs(job)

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
        if payload.preserve_nondub_vocals is not None:
            job.options.preserve_nondub_vocals = payload.preserve_nondub_vocals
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
        if payload.voice_bank_folder_id is not None:
            cleaned_folder = payload.voice_bank_folder_id.strip()
            job.options.voice_bank_folder_id = cleaned_folder or None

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
            job.status_message = (
                f"Timeline & script approved ({job.options.tts_mode.value})! "
                "Queued for Khmer voice cloning & final video remix..."
            )
            self.save_job(job)
        await self._queue.put((job_id, "phase2"))
        await self.broadcast(job_id)
        return job

    async def retry_job(
        self,
        job_id: str,
        tts_mode: Optional[TTSModeEnum] = None,
    ) -> JobState:
        """Re-queue a failed job. Phase 1 resumes (reusing Stage 1 stems); jobs that already have
        Khmer segments re-run Phase 2."""
        async with self._get_lock(job_id):
            job = self.get_job(job_id)
            if job.stage != JobStage.FAILED:
                raise ValueError(f"Only failed jobs can be retried (current stage: {job.stage.value}).")
            if tts_mode is not None and job.options.tts_mode != tts_mode:
                job.options.tts_mode = tts_mode
                self._clear_stale_tts_outputs(job)
            has_script = bool(job.segments) and any((s.km_text or "").strip() for s in job.segments)
            phase: QueuePhase = "phase2" if has_script and job.artifacts.get("script_json") else "phase1"
            job.error_detail = None
            job.stage = JobStage.QUEUED
            job.status_message = (
                f"Retry queued ({'render • ' + job.options.tts_mode.value if phase == 'phase2' else 'stem separation & ASR'})..."
            )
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
            if req.tts_mode is not None and job.options.tts_mode != req.tts_mode:
                job.options.tts_mode = req.tts_mode
            if req.voice_bank_folder_id is not None:
                cleaned_folder = req.voice_bank_folder_id.strip()
                job.options.voice_bank_folder_id = cleaned_folder or None
            await synthesize_single_segment(
                segment=seg,
                speakers=job.speakers,
                custom_voices=job.custom_voices,
                tts_mode=mode,
                job_dir=job_dir,
                dsp_only=req.dsp_only_if_cached,
                voice_bank_folder_id=job.options.voice_bank_folder_id,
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
            voice_dir = custom_dir / voice_id
            voice_dir.mkdir(parents=True, exist_ok=True)
            ext = Path(filename or "sample.wav").suffix.lower() or ".wav"
            raw_upload = voice_dir / f"upload{ext}"
            clean_wav = voice_dir / "ref.wav"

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

                dur_sec = await normalize_uploaded_reference_voice(
                    raw_upload, clean_wav, max_duration_sec=10.0, sample_rate=44100
                )
            except Exception:
                shutil.rmtree(voice_dir, ignore_errors=True)
                raise
            finally:
                raw_upload.unlink(missing_ok=True)

            prompt_text = await asyncio.to_thread(transcribe_reference_prompt_text_sync, clean_wav)
            try:
                import json as _json

                sidecar = voice_dir / "voice.json"
                sidecar.write_text(
                    _json.dumps(
                        {
                            "voice_id": voice_id,
                            "name": (voice_name or Path(filename).stem or "Custom Voice").strip()[:48],
                            "duration_sec": dur_sec,
                            "prompt_text": prompt_text,
                            "prompt_text_attempted": True,
                            "ref_conditioned": True,
                        },
                        ensure_ascii=False,
                        indent=2,
                    ),
                    encoding="utf-8",
                )
            except Exception as exc:
                logger.debug("Could not write custom voice sidecar metadata: %s", exc)

            display_name = (voice_name or Path(filename).stem or "Custom Voice").strip()[:48]
            profile = CustomVoiceProfile(
                voice_id=voice_id,
                name=display_name,
                audio_relpath=clean_wav.relative_to(job_dir).as_posix(),
                duration_sec=dur_sec,
                created_at=_utc_now_iso(),
                prompt_text=prompt_text,
            )
            job.custom_voices.append(profile)
            self.save_job(job)

        await self.broadcast(job_id)
        return profile, job

    async def skip_stage2_job(self, job_id: str) -> JobState:
        """Rescue a job stuck/running or failed in Stage 2 once Stage 1 accompaniment stem exists."""
        async with self._get_lock(job_id):
            job = self.get_job(job_id)
            job_dir = self.get_job_dir(job_id)

            if job.stage in {JobStage.TTS_CLONING, JobStage.REMIX_RENDER}:
                raise ValueError(
                    f"Job is already running '{job.stage.value}' and cannot skip Stage 2."
                )

            accomp_wav = resolve_accompaniment_wav(job_dir, job)
            if accomp_wav is None:
                raise FileNotFoundError(
                    "Stage 1 accompaniment stem (`stems/accompaniment.wav` / `stems/background.wav`) "
                    "is not ready yet. Wait until Stage 1 Demucs stem separation finishes."
                )

            self._skipped_stage2_jobs.add(job_id)
            active_task = self._active_tasks.get(job_id)
            if active_task is not None and not active_task.done():
                active_task.cancel()

            # Ensure all Stage 1 artifacts & video metadata are registered on JobState
            accomp_rel = accomp_wav.relative_to(job_dir).as_posix()
            job.artifacts.setdefault("background_wav", accomp_rel)
            job.artifacts.setdefault("instrumental_wav", accomp_rel)

            for key, rel_path in (
                ("vocals_wav", "stems/vocals.wav"),
                ("vocals_clean_ref_wav", "stems/vocals_clean_ref.wav"),
                ("vocal_snr", "stems/vocal_snr.json"),
                ("timeline_meta", "timeline_meta.json"),
            ):
                cand = job_dir / rel_path
                if cand.is_file() and cand.stat().st_size > 0:
                    job.artifacts.setdefault(key, rel_path)

            if job.video_duration_sec <= 0:
                orig_rel = job.artifacts.get("original_video")
                orig_video = (job_dir / orig_rel) if orig_rel else None
                if orig_video and orig_video.is_file():
                    try:
                        meta = await probe_media(orig_video)
                        job.video_duration_sec = meta.duration_sec
                        job.video_width = meta.width
                        job.video_height = meta.height
                        job.video_fps = meta.fps or 30.0
                    except Exception as exc:
                        logger.warning("Could not probe video metadata during skip-stage2 rescue: %s", exc)

            job.options.skip_stage2_asr = True
            await prepare_stage3_without_asr(job, job_dir)

            if job.stage != JobStage.COMPLETED:
                job.stage = JobStage.WAITING_REVIEW
                job.progress_pct = 100.0
                job.error_detail = None
                job.status_message = "Stage 1 complete — ready for Stage 3 SRT & Stage 4/5 dubbing"

            self.save_job(job)

        await self.broadcast(job_id)
        logger.info("Job %s rescued via skip-stage2 -> WAITING_REVIEW.", job_id)
        return job

    async def export_instrumental_video(self, job_id: str) -> JobState:
        """Mux `output_instrumental.mp4` from an existing job's Stage 1 accompaniment stem without re-running Demucs."""
        async with self._get_lock(job_id):
            job = self.get_job(job_id)
            job_dir = self.get_job_dir(job_id)
            await run_instrumental_only_mux(
                job=job,
                job_dir=job_dir,
                alias_primary_output=bool(job.options.remove_vocals_only),
            )
            self.save_job(job)
        await self.broadcast(job_id)
        return job

    async def add_overlay_audio(
        self,
        job_id: str,
        filename: str,
        audio_stream,
        start: float = 0.0,
        volume: float = 0.30,
        name: Optional[str] = None,
        max_bytes: int = 1024 * 1024 * 1024,
    ) -> JobState:
        """Upload an external music/SFX audio file or video file, verify audio stream via ffprobe,
        extract/convert to 48kHz stereo PCM WAV, and append to `overlay_audio_clips`."""
        async with self._get_lock(job_id):
            job = self.get_job(job_id)
            if job.stage not in {JobStage.WAITING_REVIEW, JobStage.COMPLETED, JobStage.FAILED}:
                raise ValueError(
                    f"Cannot add overlay audio while pipeline stage '{job.stage.value}' is running."
                )

            job_dir = self.get_job_dir(job_id)
            overlay_dir = job_dir / "overlay_audio"
            overlay_dir.mkdir(parents=True, exist_ok=True)

            clip_uuid = uuid.uuid4().hex[:12]
            ext = Path(filename or "sound.mp3").suffix.lower() or ".wav"
            is_video_source = ext in {".mp4", ".mkv", ".mov", ".webm", ".avi"}
            raw_upload = overlay_dir / f"tmp_{clip_uuid}{ext}"
            clean_wav = overlay_dir / f"sound_{clip_uuid}.wav"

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
                                f"Overlay file exceeds {max_bytes // (1024 * 1024)} MB limit."
                            )
                        await out_f.write(chunk)

                if written == 0:
                    raise ValueError("Uploaded file is empty (0 bytes).")

                probe_stdout, _ = await run_cmd(
                    [
                        "ffprobe",
                        "-v",
                        "error",
                        "-select_streams",
                        "a:0",
                        "-show_entries",
                        "stream=codec_type",
                        "-of",
                        "csv=p=0",
                        str(raw_upload),
                    ],
                    timeout_sec=30.0,
                )
                if "audio" not in (probe_stdout or "").lower():
                    raise ValueError(
                        "Selected video file has no audio track"
                        if is_video_source
                        else "Selected file contains no valid audio track"
                    )

                await run_cmd(
                    [
                        "ffmpeg",
                        "-y",
                        "-i",
                        str(raw_upload),
                        "-vn",
                        "-ac",
                        "2",
                        "-ar",
                        "48000",
                        "-c:a",
                        "pcm_s16le",
                        str(clean_wav),
                    ]
                )
                if not clean_wav.is_file() or clean_wav.stat().st_size <= 44:
                    raise ValueError("FFmpeg produced an empty audio file from the uploaded media.")

                dur_sec = await probe_audio_duration(clean_wav)
                if dur_sec <= 0.0:
                    import soundfile as sf

                    info = await asyncio.to_thread(sf.info, str(clean_wav))
                    dur_sec = float(info.duration or 0.0)
                peaks = await compute_waveform_peaks(clean_wav, num_buckets=96)
            except Exception:
                clean_wav.unlink(missing_ok=True)
                raise
            finally:
                raw_upload.unlink(missing_ok=True)

            original_stem = (Path(filename).stem or "Music / Sound").strip()
            if name and name.strip():
                display_name = name.strip()[:64]
            elif is_video_source:
                display_name = f"🎬 {original_stem}"[:64]
            else:
                display_name = original_stem[:64]

            max_start = job.video_duration_sec if job.video_duration_sec > 0 else 1e9
            clamped_start = round(min(max(0.0, float(start)), max_start), 3)
            clamped_vol = round(min(2.0, max(0.0, float(volume))), 3)

            clip = OverlayAudioClip(
                id=clip_uuid,
                name=display_name,
                audio_relpath=clean_wav.relative_to(job_dir).as_posix(),
                start=clamped_start,
                duration=round(max(0.05, float(dur_sec)), 3),
                trim_start=0.0,
                trim_end=None,
                volume=clamped_vol,
                fade_in=0.25,
                fade_out=0.35,
                muted=False,
                waveform_peaks=peaks,
            )
            job.overlay_audio_clips.append(clip)
            self.save_job(job)

        await self.broadcast(job_id)
        logger.info(
            "Job %s added A2 overlay audio '%s' (id=%s, dur=%.2fs, start=%.2fs, vol=%.2f).",
            job_id,
            clip.name,
            clip.id,
            clip.duration,
            clip.start,
            clip.volume,
        )
        return job

    async def update_overlay_audio_clips(
        self,
        job_id: str,
        clips: List[OverlayAudioClip],
    ) -> JobState:
        """Persist split clips, position, trim, slip, volume, fade, and mute edits for `A2: Music / Sound`."""
        async with self._get_lock(job_id):
            job = self.get_job(job_id)
            if job.stage not in {JobStage.WAITING_REVIEW, JobStage.COMPLETED, JobStage.FAILED}:
                raise ValueError(
                    f"Cannot edit overlay audio while pipeline stage '{job.stage.value}' is running."
                )

            job_dir = self.get_job_dir(job_id)
            overlay_root = (job_dir / "overlay_audio").resolve()
            existing_by_id = {c.id: c for c in job.overlay_audio_clips}
            existing_by_relpath = {c.audio_relpath: c for c in job.overlay_audio_clips}
            updated: List[OverlayAudioClip] = []
            seen_ids: Set[str] = set()
            max_start = job.video_duration_sec if job.video_duration_sec > 0 else 1e9

            for inc in clips:
                prev = existing_by_id.get(inc.id)
                ref = prev or existing_by_relpath.get(inc.audio_relpath)

                if ref is not None:
                    relpath = ref.audio_relpath
                else:
                    if not inc.audio_relpath:
                        continue
                    try:
                        cand_path = (job_dir / inc.audio_relpath).resolve()
                    except OSError:
                        continue
                    if not cand_path.is_relative_to(overlay_root) or not cand_path.is_file():
                        continue
                    relpath = cand_path.relative_to(job_dir).as_posix()

                clip_id = (inc.id or "").strip()
                if not clip_id or clip_id in seen_ids:
                    clip_id = uuid.uuid4().hex[:12]
                seen_ids.add(clip_id)

                dur = max(
                    0.05,
                    float(
                        (ref.duration if ref and ref.duration else 0.0)
                        or (inc.duration or 0.0)
                        or 0.05
                    ),
                )
                t_start = round(
                    min(max(0.0, float(inc.trim_start or 0.0)), max(0.0, dur - 0.05)),
                    3,
                )
                if (
                    inc.trim_end is None
                    or float(inc.trim_end) <= 0.0
                    or float(inc.trim_end) >= dur - 0.01
                ):
                    t_end = None
                else:
                    t_end = round(min(dur, max(t_start + 0.05, float(inc.trim_end))), 3)

                fallback_name = prev.name if prev else (ref.name if ref else "Music / Sound")
                peaks = (
                    prev.waveform_peaks
                    if prev and prev.waveform_peaks
                    else (ref.waveform_peaks if ref and ref.waveform_peaks else inc.waveform_peaks)
                )

                updated.append(
                    OverlayAudioClip(
                        id=clip_id,
                        name=(inc.name or fallback_name).strip()[:64] or fallback_name,
                        audio_relpath=relpath,
                        start=round(min(max(0.0, float(inc.start or 0.0)), max_start), 3),
                        duration=round(dur, 3),
                        trim_start=t_start,
                        trim_end=t_end,
                        volume=round(min(2.0, max(0.0, float(inc.volume))), 3),
                        fade_in=round(min(15.0, max(0.0, float(inc.fade_in or 0.0))), 3),
                        fade_out=round(min(15.0, max(0.0, float(inc.fade_out or 0.0))), 3),
                        muted=bool(getattr(inc, "muted", False)),
                        waveform_peaks=peaks,
                    )
                )

            job.overlay_audio_clips = updated
            self.save_job(job)

        await self.broadcast(job_id)
        return job

    async def delete_overlay_audio_clip(self, job_id: str, clip_id: str) -> JobState:
        """Remove an `A2: Music / Sound` clip and delete its WAV only if no other clip references it."""
        async with self._get_lock(job_id):
            job = self.get_job(job_id)
            if job.stage not in {JobStage.WAITING_REVIEW, JobStage.COMPLETED, JobStage.FAILED}:
                raise ValueError(
                    f"Cannot delete overlay audio while pipeline stage '{job.stage.value}' is running."
                )

            job_dir = self.get_job_dir(job_id)
            target = next((c for c in job.overlay_audio_clips if c.id == clip_id), None)
            if target is None:
                raise KeyError(f"Overlay audio clip '{clip_id}' not found in job '{job_id}'.")

            job.overlay_audio_clips = [c for c in job.overlay_audio_clips if c.id != clip_id]

            still_referenced = any(
                c.audio_relpath == target.audio_relpath for c in job.overlay_audio_clips
            )
            if not still_referenced:
                try:
                    wav_path = (job_dir / target.audio_relpath).resolve()
                    if wav_path.is_relative_to(job_dir):
                        wav_path.unlink(missing_ok=True)
                except Exception as exc:
                    logger.warning("Could not delete overlay WAV '%s': %s", target.audio_relpath, exc)
            else:
                logger.info(
                    "Job %s kept shared overlay WAV '%s' (still referenced by sibling split clip).",
                    job_id,
                    target.audio_relpath,
                )

            self.save_job(job)

        await self.broadcast(job_id)
        logger.info("Job %s deleted A2 overlay audio '%s' (id=%s).", job_id, target.name, clip_id)
        return job

    async def remix_sound_only(self, job_id: str) -> JobState:
        """Fast Stage-5-only post-dubbing audio remix (skips Stage 1, 2, and 4 VoxCPM2 TTS completely)."""
        async with self._get_lock(job_id):
            job = self.get_job(job_id)
            if job.stage not in {JobStage.WAITING_REVIEW, JobStage.COMPLETED, JobStage.FAILED}:
                raise ValueError(
                    f"Cannot remix sound while pipeline stage '{job.stage.value}' is running."
                )

            job_dir = self.get_job_dir(job_id)
            accomp_wav = resolve_accompaniment_wav(job_dir, job)
            if accomp_wav is None:
                raise FileNotFoundError(
                    "Stage 1 accompaniment stem (`stems/accompaniment.wav` / `stems/background.wav`) not found."
                )

            orig_rel = job.artifacts.get("original_video")
            if not orig_rel or not (job_dir / orig_rel).is_file():
                raise FileNotFoundError("Original source video not found in job directory.")
            video_path = job_dir / orig_rel

            prev_stage = job.stage
            job.stage = JobStage.REMIX_RENDER
            job.progress_pct = 90.0
            job.error_detail = None
            job.status_message = "Fast Stage 5 remix: mixing dubbed vocals, BGM & A2 music/sound..."
            self.save_job(job)
            await self.broadcast(job_id)

            try:
                if job.options.remove_vocals_only:
                    await run_instrumental_only_mux(
                        job=job,
                        job_dir=job_dir,
                        alias_primary_output=True,
                        use_job_bgm_options=True,
                    )
                else:
                    media_meta = await probe_media(video_path)
                    vocals_rel = job.artifacts.get("vocals_wav")
                    orig_vocals_wav = (
                        (job_dir / vocals_rel) if vocals_rel else (job_dir / "stems" / "vocals.wav")
                    )
                    prev_out_rel = job.output_video_relpath or job.artifacts.get("dubbed_video")
                    prev_out_path = (job_dir / prev_out_rel) if prev_out_rel else None
                    remix = await run_audio_remixing_and_mux(
                        original_video_path=video_path,
                        background_wav=accomp_wav,
                        media_meta=media_meta,
                        segments=job.segments,
                        options=job.options,
                        job_dir=job_dir,
                        orig_vocals_wav=orig_vocals_wav if orig_vocals_wav.is_file() else None,
                        overlay_audio_clips=job.overlay_audio_clips,
                        reuse_aligned=True,
                        fast_video_copy_if_unchanged=True,
                        existing_dubbed_video_path=prev_out_path,
                    )
                    dubbed_rel = remix.dubbed_video_path.relative_to(job_dir).as_posix()
                    job.artifacts["dubbed_video"] = dubbed_rel
                    job.output_video_relpath = dubbed_rel
                    job.artifacts["mixed_audio"] = remix.mixed_audio_path.relative_to(job_dir).as_posix()
                    job.artifacts["khmer_vocals"] = remix.khmer_vocals_path.relative_to(job_dir).as_posix()
                    job.artifacts["srt"] = remix.srt_path.relative_to(job_dir).as_posix()
                    job.artifacts["ass"] = remix.ass_path.relative_to(job_dir).as_posix()

                job.stage = JobStage.COMPLETED
                job.progress_pct = 100.0
                job.error_detail = None
                job.status_message = "Sound mix updated! Master .MP4 ready."
                self.save_job(job)
            except Exception as exc:
                job.stage = prev_stage
                job.error_detail = str(exc)
                job.status_message = f"Fast Stage 5 remix error: {exc}"
                self.save_job(job)
                await self.broadcast(job_id)
                raise

        await self.broadcast(job_id)
        logger.info(
            "Job %s fast Stage-5-only sound remix complete (%d A2 overlay clip(s)).",
            job_id,
            len(job.overlay_audio_clips),
        )
        return job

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