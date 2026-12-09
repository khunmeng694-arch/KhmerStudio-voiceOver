"""Two-Phase Pipeline Orchestrator coordinating Stages 1-3 (Pre-Review) -> NLE Timeline -> Stages 4-5."""

from __future__ import annotations

from typing import TYPE_CHECKING

from backend.models import JobStage
from backend.pipeline.asr_diarization import run_asr_and_diarization
from backend.pipeline.audio_separation import SeparationResult, run_audio_extraction_and_separation
from backend.pipeline.gpu_memory import release_gpu_memory
from backend.pipeline.remixing import (
    compute_video_keep_ranges,
    remap_segments_for_keep_ranges,
    run_time_alignment_and_remix,
)
from backend.pipeline.translator import (
    run_duration_aware_translation,
    save_editable_script_artifacts,
    unload_local_llm_from_vram,
)
from backend.pipeline.tts_cloning import run_khmer_voice_cloning
from backend.utils.ffmpeg_utils import probe_media
from backend.utils.logging_utils import get_logger

if TYPE_CHECKING:
    from backend.job_manager import JobManager

logger = get_logger("dubstudio.orchestrator")


async def _reuse_existing_stems(video_path, job_dir) -> "SeparationResult | None":
    """Skip Demucs on retry when Stage 1 outputs are already on disk."""
    stems = job_dir / "stems"
    needed = {
        "extracted": stems / "original_audio.wav",
        "vocals": stems / "vocals.wav",
        "vocals16": stems / "vocals_16k.wav",
        "bg": stems / "background.wav",
        "meta": job_dir / "timeline_meta.json",
    }
    if not all(p.exists() and p.stat().st_size > 0 for p in needed.values()):
        return None
    meta = await probe_media(video_path)
    return SeparationResult(
        media_meta=meta,
        extracted_wav=needed["extracted"],
        vocals_wav=needed["vocals"],
        vocals_16k_wav=needed["vocals16"],
        background_wav=needed["bg"],
        timeline_meta_path=needed["meta"],
    )


async def execute_phase1_analyze_and_translate(
    job_id: str,
    manager: "JobManager",
) -> None:
    """Run Stages 1 -> 2 -> 3, then pause in `WAITING_REVIEW` for the NLE Multi-Track Timeline Editor."""
    job = manager.get_job(job_id)
    job_dir = manager.get_job_dir(job_id)
    video_path = job_dir / job.artifacts["original_video"]

    async def report(pct: float, msg: str) -> None:
        await manager.update_progress(job_id, pct, msg)

    # --- Stage 1: Audio Extraction, Filmstrip Thumbnails & Demucs Stem Separation ---
    await manager.set_stage(
        job_id,
        JobStage.EXTRACT_SEPARATE,
        2.0,
        "Stage 1/5: Extracting audio, video filmstrip & separating vocals/BGM stems...",
    )
    sep = await _reuse_existing_stems(video_path, job_dir)
    if sep is not None:
        await report(22.0, "Reusing previously separated vocal/BGM stems (Stage 1 already complete).")
    else:
        sep = await run_audio_extraction_and_separation(video_path, job_dir, on_progress=report)

    job.video_duration_sec = sep.media_meta.duration_sec
    job.video_width = sep.media_meta.width
    job.video_height = sep.media_meta.height
    job.video_fps = sep.media_meta.fps or 30.0
    job.artifacts["vocals_wav"] = sep.vocals_wav.relative_to(job_dir).as_posix()
    job.artifacts["background_wav"] = sep.background_wav.relative_to(job_dir).as_posix()
    job.artifacts["timeline_meta"] = sep.timeline_meta_path.relative_to(job_dir).as_posix()
    manager.save_job(job)

    # --- Stage 2: Bilingual ASR (Chinese & English), Diarization & Clean Reference Extraction ---
    await manager.set_stage(
        job_id,
        JobStage.ASR_DIARIZE,
        24.0,
        "Stage 2/5: Transcribing speech (ZH/EN) & diarizing speakers...",
    )
    segments, speakers, detected_lang = await run_asr_and_diarization(
        vocals_wav=sep.vocals_wav,
        vocals_16k_wav=sep.vocals_16k_wav,
        job_dir=job_dir,
        source_language=job.options.source_language,
        on_progress=report,
    )
    job.segments = segments
    job.speakers = speakers
    job.options.detected_language = detected_lang
    manager.save_job(job)
    release_gpu_memory("Stage 2")

    # --- Stage 3: Duration-Aware Chinese/English-to-Khmer Translation ---
    await manager.set_stage(
        job_id,
        JobStage.TRANSLATE,
        48.0,
        f"Stage 3/5: Translating dialogue into {job.options.translation_tone.value} Khmer...",
    )
    segments = await run_duration_aware_translation(
        segments,
        job_dir,
        tone=job.options.translation_tone,
        on_progress=report,
    )
    job.segments = segments
    job.artifacts["script_json"] = "script_segments.json"
    job.artifacts["srt"] = "subtitles_km.srt"
    manager.save_job(job)

    if job.options.pause_for_review:
        await manager.set_stage(
            job_id,
            JobStage.WAITING_REVIEW,
            62.0,
            "Translation ready! Edit script, voices, intonation & clip timing in the NLE Timeline Studio.",
        )
        logger.info("Job %s paused in WAITING_REVIEW for interactive NLE timeline editing.", job_id)
        return

    await execute_phase2_synthesize_and_remix(job_id, manager)


async def execute_phase2_synthesize_and_remix(
    job_id: str,
    manager: "JobManager",
) -> None:
    """Run Stages 4 -> 5 using user-edited timeline clips, voice styles, prosody, and track settings."""
    job = manager.get_job(job_id)
    job_dir = manager.get_job_dir(job_id)
    video_path = job_dir / job.artifacts["original_video"]
    background_wav = job_dir / job.artifacts["background_wav"]

    async def report(pct: float, msg: str) -> None:
        await manager.update_progress(job_id, pct, msg)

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

    # Guarantee the full 8GB VRAM is free before VoxCPM2 loads: evict the Ollama translation model
    # (it may have been reloaded during timeline review) and flush any cached CUDA blocks.
    await unload_local_llm_from_vram()
    release_gpu_memory("pre-Stage 4")

    # --- Stage 4: Multi-Style Khmer Voice Selection & Expressive Voice Cloning ---
    await manager.set_stage(
        job_id,
        JobStage.TTS_CLONING,
        63.0,
        f"Stage 4/5: Synthesizing expressive Khmer vocals ({job.options.tts_mode.value})...",
    )
    job.segments = await run_khmer_voice_cloning(
        segments=job.segments,
        speakers=job.speakers,
        tts_mode=job.options.tts_mode,
        job_dir=job_dir,
        custom_voices=job.custom_voices,
        on_progress=report,
    )
    manager.save_job(job)
    release_gpu_memory("Stage 4")

    # --- Stage 5: Timeline-Accurate Alignment, Sidechain Ducking & Video Remixing ---
    await manager.set_stage(
        job_id,
        JobStage.REMIX_RENDER,
        86.0,
        "Stage 5/5: Aligning timeline clips, ducking BGM & muxing dubbed video...",
    )
    media_meta = await probe_media(video_path)
    remix = await run_time_alignment_and_remix(
        original_video_path=video_path,
        background_wav=background_wav,
        media_meta=media_meta,
        segments=job.segments,
        options=job.options,
        job_dir=job_dir,
        on_progress=report,
    )

    job.artifacts["dubbed_video"] = remix.dubbed_video_path.relative_to(job_dir).as_posix()
    job.artifacts["mixed_audio"] = remix.mixed_audio_path.relative_to(job_dir).as_posix()
    job.artifacts["khmer_vocals"] = remix.khmer_vocals_path.relative_to(job_dir).as_posix()
    job.artifacts["srt"] = remix.srt_path.relative_to(job_dir).as_posix()
    job.artifacts["ass"] = remix.ass_path.relative_to(job_dir).as_posix()
    srt_segs = job.segments
    keep_ranges, has_edits = compute_video_keep_ranges(
        duration_sec=media_meta.duration_sec or job.video_duration_sec or 0.2,
        video_trim_start=job.options.video_trim_start,
        video_trim_end=job.options.video_trim_end,
        video_cuts=job.options.video_cuts,
    )
    if has_edits:
        srt_segs = remap_segments_for_keep_ranges(job.segments, keep_ranges)
    save_editable_script_artifacts(job.segments, job_dir, srt_segments=srt_segs)
    manager.save_job(job)

    await manager.set_stage(
        job_id,
        JobStage.COMPLETED,
        100.0,
        "Dubbing complete! Audition A/B in the Video Monitor or export MP4 & SRT.",
    )
    logger.info("Job %s completed!", job_id)
