
"""Two-Phase Pipeline Orchestrator coordinating Stages 1-3 (Pre-Review) -> NLE Timeline -> Stages 4-5."""

from __future__ import annotations

import asyncio
import shutil
from pathlib import Path
from typing import TYPE_CHECKING

import soundfile as sf

from backend.models import JobStage, JobState, SpeakerProfile
from backend.pipeline.asr_diarization import run_asr_and_diarization
from backend.pipeline.audio_separation import (
    SeparationResult,
    compute_vocal_snr_windows,
    generate_clean_vocal_ref,
    run_audio_extraction_and_separation,
)
from backend.pipeline.gpu_memory import release_gpu_memory
from backend.pipeline.remixing import (
    compute_video_keep_ranges,
    remap_segments_for_keep_ranges,
    run_instrumental_only_mux,
    run_time_alignment_and_remix,
)
from backend.pipeline.translator import (
    export_stage2_srt_content,
    import_srt_file,
    save_editable_script_artifacts,
)
from backend.pipeline.tts_cloning import run_khmer_voice_cloning
from backend.utils.ffmpeg_utils import ensure_clean_mono_ref_wav_sync, probe_media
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
    clean_ref = stems / "vocals_clean_ref.wav"
    if not clean_ref.exists() or clean_ref.stat().st_size <= 44:
        await generate_clean_vocal_ref(needed["vocals"], clean_ref)
    snr_json = stems / "vocal_snr.json"
    if not snr_json.exists() or snr_json.stat().st_size == 0:
        accomp = stems / "accompaniment.wav"
        bg_src = accomp if accomp.exists() and accomp.stat().st_size > 44 else needed["bg"]
        await compute_vocal_snr_windows(needed["vocals"], bg_src, snr_json, window_sec=1.0)
    return SeparationResult(
        media_meta=meta,
        extracted_wav=needed["extracted"],
        vocals_wav=needed["vocals"],
        vocals_16k_wav=needed["vocals16"],
        background_wav=needed["bg"],
        timeline_meta_path=needed["meta"],
        vocals_clean_ref_wav=clean_ref,
        vocal_snr_path=snr_json,
    )


def _build_default_speaker_ref_sync(job_dir: Path) -> tuple[str, float] | None:
    """Create a clean 5-10s `speakers/SPEAKER_00.wav` reference from Stage 1 vocals when Stage 2 is skipped."""
    src_vocals: Path | None = None
    for rel in ("stems/vocals_clean_ref.wav", "stems/vocals.wav"):
        cand = job_dir / rel
        if cand.is_file() and cand.stat().st_size > 44:
            src_vocals = cand
            break
    if src_vocals is None:
        return None

    spk_dir = job_dir / "speakers"
    spk_dir.mkdir(parents=True, exist_ok=True)
    ref_dst = spk_dir / "SPEAKER_00.wav"
    try:
        res_path, _ = ensure_clean_mono_ref_wav_sync(
            src_vocals,
            output_wav=ref_dst,
            sample_rate=44100,
            silence_threshold_db=-42.0,
            min_window_sec=5.0,
            max_window_sec=10.0,
            target_lufs=-18.0,
        )
        if res_path.resolve() != ref_dst.resolve():
            shutil.copy2(res_path, ref_dst)
        dur = float(sf.info(str(ref_dst)).duration)
        return ref_dst.relative_to(job_dir).as_posix(), round(max(0.0, dur), 3)
    except Exception as exc:
        logger.warning("Could not extract default SPEAKER_00 reference from Stage 1 vocals: %s", exc)
        return None


async def prepare_stage3_without_asr(job: JobState, job_dir: Path) -> None:
    """Populate Stage 3 script/SRT artifacts and default speaker without running Stage 2 Whisper ASR.

    If `initial_subtitles.srt` exists in `job_dir` (and no segments are loaded yet), parses its cues
    into `TranscriptSegment` items (`speaker_id="SPEAKER_00"`, `orig_start`/`orig_end` synced) and
    writes `script_segments.json` + `subtitles_km.srt`. Otherwise ensures an empty
    `script_segments.json` (`[]`) is on disk ready for Stage 3 `Import .SRT`.
    """
    initial_srt_path = job_dir / "initial_subtitles.srt"
    has_initial_srt = initial_srt_path.is_file() and initial_srt_path.stat().st_size > 0

    if has_initial_srt and not job.segments:
        default_lang = (
            job.options.source_language.value
            if getattr(job.options, "source_language", None)
            and job.options.source_language.value != "auto"
            else "km"
        )
        try:
            parsed_segments = import_srt_file(
                srt_path=initial_srt_path,
                existing_segments=[],
                job_dir=job_dir,
                default_speaker_id="SPEAKER_00",
                default_source_lang=default_lang,
                preserve_timing=False,
            )
            job.segments = parsed_segments
            job.artifacts["initial_srt"] = "initial_subtitles.srt"
            logger.info(
                "Job %s loaded %d initial segment(s) from initial_subtitles.srt (Stage 2 ASR skipped).",
                job.job_id,
                len(parsed_segments),
            )
        except ValueError as exc:
            logger.warning(
                "Job %s initial_subtitles.srt contained no valid cues (%s); initializing empty Stage 3 script.",
                job.job_id,
                exc,
            )
            job.segments = []
            save_editable_script_artifacts([], job_dir)
    else:
        script_json_path = job_dir / "script_segments.json"
        if not script_json_path.is_file() or not job.segments:
            save_editable_script_artifacts(job.segments, job_dir)

    if not job.speakers:
        ref_info = await asyncio.to_thread(_build_default_speaker_ref_sync, job_dir)
        if ref_info is not None:
            ref_relpath, ref_dur = ref_info
            total_speech = round(sum(max(0.0, s.end - s.start) for s in job.segments), 3)
            job.speakers = [
                SpeakerProfile(
                    speaker_id="SPEAKER_00",
                    label="Speaker 1",
                    reference_audio_relpath=ref_relpath,
                    reference_duration_sec=ref_dur,
                    segment_count=len(job.segments),
                    total_speech_sec=total_speech,
                    default_voice_profile="clone",
                )
            ]
    else:
        for spk in job.speakers:
            spk_segs = [s for s in job.segments if s.speaker_id == spk.speaker_id]
            spk.segment_count = len(spk_segs)
            spk.total_speech_sec = round(sum(max(0.0, s.end - s.start) for s in spk_segs), 3)

    job.artifacts["script_json"] = "script_segments.json"
    job.artifacts["srt"] = "subtitles_km.srt"


async def execute_phase1_analyze_and_translate(
    job_id: str,
    manager: "JobManager",
) -> None:
    """Run Stage 1 (Demucs vocal removal), then either skip Stage 2 ASR or run Stage 2 -> `WAITING_REVIEW`."""
    job = manager.get_job(job_id)
    job_dir = manager.get_job_dir(job_id)
    video_path = job_dir / job.artifacts["original_video"]
    initial_srt_path = job_dir / "initial_subtitles.srt"
    will_skip_stage2 = bool(job.options.skip_stage2_asr) or (
        initial_srt_path.is_file() and initial_srt_path.stat().st_size > 0
    )

    async def report(pct: float, msg: str) -> None:
        if manager.is_stage2_skipped(job_id):
            return
        await manager.update_progress(job_id, pct, msg)

    # --- Stage 1: Audio Extraction, Filmstrip Thumbnails & Demucs Stem Separation ---
    if job.options.remove_vocals_only:
        stage1_msg = "Removing vocals: Extracting audio & separating BGM/SFX stems with Demucs..."
    elif will_skip_stage2:
        stage1_msg = "Stage 1/5: Removing original vocals & separating BGM/SFX stems (Stage 2 ASR skipped)..."
    else:
        stage1_msg = "Stage 1/5: Extracting audio, video filmstrip & separating vocals/BGM stems..."
    await manager.set_stage(
        job_id,
        JobStage.EXTRACT_SEPARATE,
        2.0,
        stage1_msg,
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
    job.artifacts["instrumental_wav"] = sep.background_wav.relative_to(job_dir).as_posix()
    job.artifacts["timeline_meta"] = sep.timeline_meta_path.relative_to(job_dir).as_posix()
    if sep.vocals_clean_ref_wav and sep.vocals_clean_ref_wav.exists():
        job.artifacts["vocals_clean_ref_wav"] = sep.vocals_clean_ref_wav.relative_to(job_dir).as_posix()
    if sep.vocal_snr_path and sep.vocal_snr_path.exists():
        job.artifacts["vocal_snr"] = sep.vocal_snr_path.relative_to(job_dir).as_posix()
    manager.save_job(job)

    # --- Fast-Path: Remove Vocals Only (Skip Stage 2 ASR & Stage 3, mux instrumental immediately) ---
    if job.options.remove_vocals_only:
        await manager.set_stage(
            job_id,
            JobStage.REMIX_RENDER,
            75.0,
            "Muxing vocal-free instrumental audio (BGM & SFX) onto original video...",
        )
        await run_instrumental_only_mux(
            job,
            job_dir=job_dir,
            alias_primary_output=True,
            on_progress=report,
        )
        manager.save_job(job)
        await manager.set_stage(
            job_id,
            JobStage.COMPLETED,
            100.0,
            "Instrumental video ready (vocals removed)",
        )
        logger.info("Job %s completed Remove Vocals Only fast-path.", job_id)
        return

    # --- Fast-Path: Skip Stage 2 ASR (Keep full Stage 3 SRT -> Stage 4 VoxCPM2 -> Stage 5 Remix pipeline) ---
    has_initial_srt = initial_srt_path.is_file() and initial_srt_path.stat().st_size > 0
    if job.options.skip_stage2_asr or has_initial_srt:
        job.options.skip_stage2_asr = True
        await prepare_stage3_without_asr(job, job_dir)
        manager.save_job(job)
        await manager.set_stage(
            job_id,
            JobStage.WAITING_REVIEW,
            100.0,
            "Stage 1 complete — ready for Stage 3 SRT & Stage 4/5 dubbing",
        )
        logger.info(
            "Job %s skipped Stage 2 ASR and entered WAITING_REVIEW (%d segment(s)).",
            job_id,
            len(job.segments),
        )
        return

    # --- Stage 2: Bilingual ASR (Chinese & English), Diarization & Clean Reference Extraction ---
    await manager.set_stage(
        job_id,
        JobStage.ASR_DIARIZE,
        24.0,
        "Stage 2/5: Transcribing speech (ZH/EN) & diarizing speakers...",
    )
    segments, speakers, detected_lang = await run_asr_and_diarization(
        vocals_wav=sep.vocals_clean_ref_wav or sep.vocals_wav,
        vocals_16k_wav=sep.vocals_16k_wav,
        job_dir=job_dir,
        source_language=job.options.source_language,
        voice_bank_folder_id=job.options.voice_bank_folder_id,
        on_progress=report,
    )
    # Keep seg.km_text empty ("") while preserving source_text, orig_start, orig_end, and speaker_id.
    for seg in segments:
        seg.km_text = ""
        if seg.orig_start is None:
            seg.orig_start = seg.start
        if seg.orig_end is None:
            seg.orig_end = seg.end

    job.segments = segments
    job.speakers = speakers
    job.options.detected_language = detected_lang
    release_gpu_memory("Stage 2")

    # Skip Stage 3 LLM translation completely: write Stage 2 .SRT & editable script JSON for external translation.
    stage2_srt_path = job_dir / "subtitles_stage2.srt"
    stage2_srt_path.write_text(export_stage2_srt_content(segments), encoding="utf-8")
    save_editable_script_artifacts(segments, job_dir)
    job.artifacts["stage2_srt"] = "subtitles_stage2.srt"
    job.artifacts["script_json"] = "script_segments.json"
    job.artifacts["srt"] = "subtitles_km.srt"
    manager.save_job(job)

    await manager.set_stage(
        job_id,
        JobStage.WAITING_REVIEW,
        100.0,
        "ASR ready! Click Export .SRT to translate externally, Import .SRT back into the timeline, then click Render.",
    )
    logger.info("Job %s completed Stage 2 and entered WAITING_REVIEW (External SRT Translation).", job_id)
    return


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

    # Flush any cached CUDA blocks before VoxCPM2 loads so full GPU VRAM is available.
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
        voice_bank_folder_id=job.options.voice_bank_folder_id,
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
    vocals_rel = job.artifacts.get("vocals_wav")
    orig_vocals_wav = (job_dir / vocals_rel) if vocals_rel else (job_dir / "stems" / "vocals.wav")
    remix = await run_time_alignment_and_remix(
        original_video_path=video_path,
        background_wav=background_wav,
        media_meta=media_meta,
        segments=job.segments,
        options=job.options,
        job_dir=job_dir,
        on_progress=report,
        orig_vocals_wav=orig_vocals_wav if orig_vocals_wav.is_file() else None,
        overlay_audio_clips=job.overlay_audio_clips,
    )

    dubbed_rel = remix.dubbed_video_path.relative_to(job_dir).as_posix()
    job.artifacts["dubbed_video"] = dubbed_rel
    job.output_video_relpath = dubbed_rel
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
