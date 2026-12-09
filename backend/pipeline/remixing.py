"""Stage 5: Timeline-Accurate Alignment (`rubberband` / `atempo` 0.85x-1.25x), Trim & Fade Envelopes,
Stem Mixing with Sidechain Ducking, and Final Video Muxing with `Noto Sans Khmer` (`libass`) Subtitles."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path
from typing import Awaitable, Callable, List, Optional, Tuple

import numpy as np
import soundfile as sf

from backend.config import settings
from backend.models import JobOptions, TranscriptSegment, VideoCutRange
from backend.utils.ffmpeg_utils import (
    MediaMetadata,
    build_atempo_filter,
    compute_waveform_peaks,
    escape_ffmpeg_filter_path,
    has_ffmpeg_filter,
    resample_wav,
    run_cmd,
)
from backend.utils.khmer_nlp import generate_ass_content, generate_srt_content
from backend.utils.logging_utils import get_logger

logger = get_logger("dubstudio.stage5_remix")

ProgressCallback = Callable[[float, str], Awaitable[None]]
TARGET_SR = 48000


@dataclass
class RemixArtifacts:
    dubbed_video_path: Path
    mixed_audio_path: Path
    khmer_vocals_path: Path
    srt_path: Path
    ass_path: Path


async def _time_align_segments(
    segments: List[TranscriptSegment],
    job_dir: Path,
    on_progress: Optional[ProgressCallback] = None,
) -> None:
    """Align each prosody-shaped Khmer WAV to its NLE timeline `[start, end]` slot, applying any user
    trim points (`trim_start_sec`, `trim_end_sec`), time-stretch (`[0.85x, 1.25x]`), and fade envelopes."""
    aligned_dir = job_dir / "aligned_segments"
    aligned_dir.mkdir(parents=True, exist_ok=True)

    atempo_min = settings.atempo_min
    atempo_max = settings.atempo_max
    use_rubberband = has_ffmpeg_filter("rubberband")
    total = len(segments)

    for idx, seg in enumerate(segments, start=1):
        if not seg.tts_audio_relpath:
            continue

        tts_path = job_dir / seg.tts_audio_relpath
        if not tts_path.exists():
            continue

        info = await asyncio.to_thread(sf.info, str(tts_path))
        raw_dur = max(0.05, float(info.duration))

        # Apply optional head/tail trim offsets set on the NLE timeline
        t_start = max(0.0, min(raw_dur * 0.6, float(seg.trim_start_sec or 0.0)))
        t_end_cut = max(0.0, min((raw_dur - t_start) * 0.6, float(seg.trim_end_sec or 0.0)))
        effective_clip_dur = max(0.05, raw_dur - t_start - t_end_cut)

        slot_dur = max(0.15, seg.end - seg.start)
        ideal_factor = effective_clip_dur / slot_dur
        clamped_factor = min(max(ideal_factor, atempo_min), atempo_max)

        if 0.985 <= clamped_factor <= 1.015:
            clamped_factor = 1.0

        aligned_out = aligned_dir / f"seg_{seg.id:04d}_aligned.wav"
        filters: List[str] = []

        if t_start > 0.005 or t_end_cut > 0.005:
            trim_end_ts = max(t_start + 0.05, raw_dur - t_end_cut)
            filters.append(f"atrim=start={t_start:.4f}:end={trim_end_ts:.4f},asetpts=PTS-STARTPTS")

        if clamped_factor != 1.0:
            if use_rubberband:
                filters.append(
                    f"rubberband=tempo={clamped_factor:.5f}:transients=crisp:pitchq=quality:formant=preserved"
                )
            else:
                filters.append(build_atempo_filter(clamped_factor))

        est_out_dur = effective_clip_dur / clamped_factor
        fade_in = min(max(0.005, float(seg.fade_in_sec or 0.015)), est_out_dur * 0.4)
        fade_out = min(max(0.005, float(seg.fade_out_sec or 0.020)), est_out_dur * 0.4)
        filters.append(f"afade=t=in:st=0:d={fade_in:.4f}")
        fade_out_st = max(0.0, est_out_dur - fade_out)
        filters.append(f"afade=t=out:st={fade_out_st:.4f}:d={fade_out:.4f}")

        af_chain = ",".join(filters)
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(tts_path),
            "-af",
            af_chain,
            "-acodec",
            "pcm_s16le",
            "-ar",
            str(TARGET_SR),
            "-ac",
            "1",
            str(aligned_out),
        ]
        await run_cmd(cmd)

        seg.aligned_audio_relpath = aligned_out.relative_to(job_dir).as_posix()
        seg.applied_atempo = round(clamped_factor, 3)
        if not seg.waveform_peaks:
            seg.waveform_peaks = await compute_waveform_peaks(aligned_out, num_buckets=72)

        if on_progress and (idx % 4 == 0 or idx == total):
            pct = 86.0 + (4.0 * (idx / max(1, total)))
            await on_progress(
                round(pct, 1),
                f"Timeline-aligned Khmer clip {idx}/{total} (tempo={clamped_factor:.2f}x)...",
            )


def compute_video_keep_ranges(
    duration_sec: float,
    video_trim_start: float = 0.0,
    video_trim_end: Optional[float] = None,
    video_cuts: Optional[List[VideoCutRange]] = None,
) -> Tuple[List[Tuple[float, float]], bool]:
    """Compute kept `[start, end]` intervals from V1 trim In/Out and cut ranges.

    Returns `(keep_ranges, has_edits)` where `has_edits` is False when the entire source video is kept untouched.
    """
    dur = max(0.2, float(duration_sec or 0.2))
    trim_in = min(max(0.0, float(video_trim_start or 0.0)), max(0.0, dur - 0.1))
    if video_trim_end is None or float(video_trim_end) <= 0.0 or float(video_trim_end) >= dur - 0.02:
        trim_out = dur
    else:
        trim_out = min(max(trim_in + 0.1, float(video_trim_end)), dur)

    cuts: List[Tuple[float, float]] = []
    for c in sorted(video_cuts or [], key=lambda x: x.start):
        cs = max(trim_in, min(trim_out, float(c.start)))
        ce = max(cs, min(trim_out, float(c.end)))
        if ce - cs < 0.05:
            continue
        if cuts and cs <= cuts[-1][1] + 0.02:
            cuts[-1] = (cuts[-1][0], max(cuts[-1][1], ce))
        else:
            cuts.append((cs, ce))

    keep: List[Tuple[float, float]] = []
    cursor = trim_in
    for cs, ce in cuts:
        if cs - cursor >= 0.05:
            keep.append((round(cursor, 4), round(cs, 4)))
        cursor = max(cursor, ce)
    if trim_out - cursor >= 0.05:
        keep.append((round(cursor, 4), round(trim_out, 4)))

    if not keep:
        keep = [(round(trim_in, 4), round(trim_out, 4))]

    has_edits = not (len(keep) == 1 and keep[0][0] <= 0.02 and keep[0][1] >= dur - 0.02)
    return keep, has_edits


def remap_segments_for_keep_ranges(
    segments: List[TranscriptSegment],
    keep_ranges: List[Tuple[float, float]],
) -> List[TranscriptSegment]:
    """Project subtitle/segment timestamps onto the concatenated timeline produced by `keep_ranges`."""
    remapped: List[TranscriptSegment] = []
    out_cursor = 0.0
    for ks, ke in keep_ranges:
        span = ke - ks
        for seg in segments:
            inter_s = max(float(seg.start), ks)
            inter_e = min(float(seg.end), ke)
            if inter_e - inter_s >= 0.05:
                new_s = round(out_cursor + (inter_s - ks), 3)
                new_e = round(out_cursor + (inter_e - ks), 3)
                remapped.append(seg.model_copy(update={"start": new_s, "end": new_e}))
        out_cursor += span
    remapped.sort(key=lambda s: s.start)
    return remapped


def _assemble_vocal_timeline_sync(
    segments: List[TranscriptSegment],
    total_duration_sec: float,
    job_dir: Path,
    output_vocals_wav: Path,
    vocals_muted: bool = False,
    vocals_volume: float = 1.0,
) -> Path:
    """Place all aligned Khmer vocal clips onto a sample-accurate 48kHz stereo master track,
    respecting exact user-adjusted timeline positions (`seg.start`, `seg.end`) cleanly."""
    total_samples = max(TARGET_SR, int(np.ceil(total_duration_sec * TARGET_SR)))
    timeline = np.zeros(total_samples, dtype=np.float32)

    eff_vol = 0.0 if vocals_muted else max(0.0, min(2.0, float(vocals_volume)))
    if eff_vol > 0.001:
        ordered = sorted(segments, key=lambda s: s.start)
        cursor_end_sample = 0

        for i, seg in enumerate(ordered):
            rel = seg.aligned_audio_relpath or seg.tts_audio_relpath
            if not rel:
                continue
            clip_path = job_dir / rel
            if not clip_path.exists():
                continue

            clip, _ = sf.read(str(clip_path), dtype="float32")
            if clip.ndim > 1:
                clip = np.mean(clip, axis=1)
            if len(clip) == 0:
                continue

            nominal_start = max(0, int(round(seg.start * TARGET_SR)))
            max_nudge = int(0.14 * TARGET_SR)
            if cursor_end_sample > nominal_start:
                start_sample = min(cursor_end_sample, nominal_start + max_nudge)
            else:
                start_sample = nominal_start

            if i + 1 < len(ordered):
                next_start = int(round(ordered[i + 1].start * TARGET_SR))
                hard_limit = max(start_sample + int(0.12 * TARGET_SR), next_start + int(0.035 * TARGET_SR))
                max_len = hard_limit - start_sample
                if len(clip) > max_len > 0:
                    clip = clip[:max_len].copy()

            fade_out_len = min(int(0.018 * TARGET_SR), len(clip) // 4)
            if fade_out_len > 1:
                clip[-fade_out_len:] *= np.linspace(1.0, 0.0, fade_out_len, dtype=np.float32)

            end_sample = min(total_samples, start_sample + len(clip))
            usable_len = end_sample - start_sample
            if usable_len <= 0:
                continue

            timeline[start_sample:end_sample] += clip[:usable_len]
            cursor_end_sample = end_sample

        if abs(eff_vol - 1.0) >= 0.005:
            timeline *= eff_vol

        peak = float(np.max(np.abs(timeline)))
        if peak > 0.96:
            timeline *= 0.95 / peak

    stereo = np.column_stack([timeline, timeline])
    output_vocals_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output_vocals_wav), stereo, TARGET_SR, subtype="PCM_16")
    return output_vocals_wav


async def _mix_vocals_and_background(
    khmer_vocals_wav: Path,
    background_wav: Path,
    mixed_out_wav: Path,
    enable_ducking: bool = True,
    bgm_volume: float = 0.92,
    bgm_muted: bool = False,
) -> Path:
    """Mix Khmer vocal timeline over Demucs' original BGM/SFX stem with Track 3 volume/mute & sidechain ducking."""
    effective_bgm_vol = 0.0 if bgm_muted else max(0.0, min(2.0, float(bgm_volume)))

    if effective_bgm_vol <= 0.001:
        await resample_wav(khmer_vocals_wav, mixed_out_wav, sample_rate=TARGET_SR, channels=2)
        return mixed_out_wav

    bg_48k = mixed_out_wav.with_name("background_48k.wav")
    await resample_wav(background_wav, bg_48k, sample_rate=TARGET_SR, channels=2)

    if enable_ducking:
        filter_complex = (
            f"[0:a]asplit=2[voc_sc][voc_mix];"
            f"[1:a]volume={effective_bgm_vol:.3f},apad[bgm_pre];"
            f"[bgm_pre][voc_sc]sidechaincompress="
            f"threshold={settings.bgm_duck_threshold:.4f}:"
            f"ratio={settings.bgm_duck_ratio:.2f}:"
            f"attack=45:release=380:makeup=1[bgm_ducked];"
            f"[voc_mix][bgm_ducked]amix=inputs=2:duration=first:dropout_transition=0,"
            f"volume=2.0,alimiter=limit=0.95:level=0[aout]"
        )
    else:
        filter_complex = (
            f"[1:a]volume={effective_bgm_vol:.3f},apad[bgm_pre];"
            f"[0:a][bgm_pre]amix=inputs=2:duration=first:dropout_transition=0,"
            f"volume=2.0,alimiter=limit=0.95:level=0[aout]"
        )

    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(khmer_vocals_wav),
        "-i",
        str(bg_48k),
        "-filter_complex",
        filter_complex,
        "-map",
        "[aout]",
        "-acodec",
        "pcm_s16le",
        "-ar",
        str(TARGET_SR),
        "-ac",
        "2",
        str(mixed_out_wav),
    ]
    await run_cmd(cmd)
    bg_48k.unlink(missing_ok=True)
    return mixed_out_wav


async def run_time_alignment_and_remix(
    original_video_path: Path,
    background_wav: Path,
    media_meta: MediaMetadata,
    segments: List[TranscriptSegment],
    options: JobOptions,
    job_dir: Path,
    on_progress: Optional[ProgressCallback] = None,
) -> RemixArtifacts:
    """Execute Stage 5: Timeline-accurate alignment, BGM ducking, Khmer subtitle burn-in, and MP4 muxing."""
    if on_progress:
        await on_progress(86.0, "Aligning Khmer clips to NLE timeline positions (0.85x-1.25x)...")

    await _time_align_segments(segments, job_dir, on_progress=on_progress)

    if on_progress:
        await on_progress(91.0, "Assembling 48kHz collision-free Khmer vocal master timeline...")

    khmer_vocals_wav = job_dir / "stems" / "khmer_vocals_master.wav"
    bg_info = await asyncio.to_thread(sf.info, str(background_wav))
    max_seg_end = max((s.end for s in segments), default=0.0)
    timeline_duration_sec = max(media_meta.duration_sec, float(bg_info.duration), max_seg_end, 1.0)
    await asyncio.to_thread(
        _assemble_vocal_timeline_sync,
        segments,
        timeline_duration_sec,
        job_dir,
        khmer_vocals_wav,
        options.vocals_muted,
        options.vocals_volume,
    )

    if on_progress:
        duck_label = (
            "BGM muted"
            if options.bgm_muted
            else ("with sidechain BGM ducking" if options.bgm_ducking else "with original BGM stem")
        )
        await on_progress(94.0, f"Mixing Khmer vocals over background music & SFX ({duck_label})...")

    mixed_audio_wav = job_dir / "stems" / "final_mixed_audio.wav"
    await _mix_vocals_and_background(
        khmer_vocals_wav=khmer_vocals_wav,
        background_wav=background_wav,
        mixed_out_wav=mixed_audio_wav,
        enable_ducking=options.bgm_ducking,
        bgm_volume=options.bgm_volume,
        bgm_muted=options.bgm_muted,
    )

    keep_ranges, has_video_edits = compute_video_keep_ranges(
        duration_sec=media_meta.duration_sec or timeline_duration_sec,
        video_trim_start=options.video_trim_start,
        video_trim_end=options.video_trim_end,
        video_cuts=options.video_cuts,
    )
    export_segments = remap_segments_for_keep_ranges(segments, keep_ranges) if has_video_edits else segments

    srt_path = job_dir / "subtitles_km.srt"
    ass_path = job_dir / "subtitles_km.ass"
    srt_path.write_text(generate_srt_content(export_segments, bilingual=False), encoding="utf-8")
    ass_path.write_text(
        generate_ass_content(
            export_segments,
            video_width=media_meta.width,
            video_height=media_meta.height,
            font_name=settings.khmer_font_name,
        ),
        encoding="utf-8",
    )

    dubbed_video_path = job_dir / "dubbed_khmer.mp4"
    even_scale = "scale=trunc(iw/2)*2:trunc(ih/2)*2"

    def _build_ass_filter() -> str:
        escaped_ass = escape_ffmpeg_filter_path(ass_path)
        fonts_dir_raw = (settings.khmer_fonts_dir or "").strip()
        fonts_dir = Path(fonts_dir_raw) if fonts_dir_raw else None
        if fonts_dir and fonts_dir.is_dir():
            escaped_fonts = escape_ffmpeg_filter_path(fonts_dir)
            return f"ass='{escaped_ass}':fontsdir='{escaped_fonts}':shaping=complex,{even_scale}"
        return f"ass='{escaped_ass}':shaping=complex,{even_scale}"

    if has_video_edits:
        if on_progress:
            sub_note = f" & burning Khmer subtitles ({settings.khmer_font_name})" if options.burn_subtitles else ""
            await on_progress(
                96.5,
                f"Applying V1 video trim/cut ({len(keep_ranges)} segment(s)){sub_note}...",
            )
        fc_parts: List[str] = []
        if len(keep_ranges) == 1:
            ks, ke = keep_ranges[0]
            fc_parts.append(f"[0:v:0]trim=start={ks:.4f}:end={ke:.4f},setpts=PTS-STARTPTS[vtrim]")
            fc_parts.append(f"[1:a:0]atrim=start={ks:.4f}:end={ke:.4f},asetpts=PTS-STARTPTS[aout]")
        else:
            concat_inputs: List[str] = []
            for idx, (ks, ke) in enumerate(keep_ranges):
                fc_parts.append(f"[0:v:0]trim=start={ks:.4f}:end={ke:.4f},setpts=PTS-STARTPTS[v{idx}]")
                fc_parts.append(f"[1:a:0]atrim=start={ks:.4f}:end={ke:.4f},asetpts=PTS-STARTPTS[a{idx}]")
                concat_inputs.append(f"[v{idx}][a{idx}]")
            fc_parts.append(
                f"{''.join(concat_inputs)}concat=n={len(keep_ranges)}:v=1:a=1[vtrim][aout]"
            )

        if options.burn_subtitles:
            fc_parts.append(f"[vtrim]{_build_ass_filter()}[vout]")
        else:
            fc_parts.append(f"[vtrim]{even_scale}[vout]")

        mux_cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(original_video_path),
            "-i",
            str(mixed_audio_wav),
            "-filter_complex",
            ";".join(fc_parts),
            "-map",
            "[vout]",
            "-map",
            "[aout]",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            str(TARGET_SR),
            "-movflags",
            "+faststart",
            str(dubbed_video_path),
        ]
    elif options.burn_subtitles:
        if on_progress:
            await on_progress(
                96.5,
                f"Muxing final video & burning Khmer subtitles via libass ({settings.khmer_font_name})...",
            )
        vf_arg = _build_ass_filter()
        mux_cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(original_video_path),
            "-i",
            str(mixed_audio_wav),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-vf",
            vf_arg,
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            str(TARGET_SR),
            "-movflags",
            "+faststart",
            "-shortest",
            str(dubbed_video_path),
        ]
    else:
        if on_progress:
            await on_progress(97.0, "Muxing final Khmer dubbed audio track onto original video stream...")
        mux_cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(original_video_path),
            "-i",
            str(mixed_audio_wav),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            str(TARGET_SR),
            "-movflags",
            "+faststart",
            "-shortest",
            str(dubbed_video_path),
        ]

    await run_cmd(mux_cmd)

    if on_progress:
        await on_progress(100.0, "Khmer dubbed video and subtitles rendered!")

    return RemixArtifacts(
        dubbed_video_path=dubbed_video_path,
        mixed_audio_path=mixed_audio_wav,
        khmer_vocals_path=khmer_vocals_wav,
        srt_path=srt_path,
        ass_path=ass_path,
    )
