"""Stage 5: Timeline-Accurate Alignment (`rubberband` / `atempo` 0.85x-1.16x), Trim & Fade Envelopes,
Dynamic Vocal-Band Accompaniment Ducking, Stem Mixing, and Final Video Muxing with `Noto Sans Khmer` (`libass`) Subtitles."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
from typing import Awaitable, Callable, List, Optional, Tuple

import numpy as np
import soundfile as sf

from backend.config import settings
from backend.models import JobOptions, JobState, OverlayAudioClip, TranscriptSegment, VideoCutRange
from backend.utils.ffmpeg_utils import (
    FFmpegError,
    MediaMetadata,
    _run_cmd_sync,
    build_atempo_filter,
    compute_waveform_peaks,
    escape_ffmpeg_filter_path,
    has_ffmpeg_filter,
    resample_wav,
    resolve_binary,
    run_cmd,
)
from backend.utils.khmer_nlp import generate_ass_content, generate_srt_content, resolve_khmer_font
from backend.utils.logging_utils import get_logger

logger = get_logger("dubstudio.stage5_remix")

ProgressCallback = Callable[[float, str], Awaitable[None]]
TARGET_SR = 48000
MAX_AUTO_ATEMPO = 1.16
MAX_GAP_BORROW_SEC = 0.35
HARD_TRIM_FADE_SEC = 0.012  # 12ms smooth anti-pop fade-out when hard-clamping a segment
VOCAL_DUCK_LOW_HZ = 250.0
VOCAL_DUCK_HIGH_HZ = 3500.0
VOCAL_DUCK_DB = -4.0
ORIG_VOCAL_FADE_OUT_SEC = 0.150  # 150ms smooth cosine fade-out before active dubbed clip
ORIG_VOCAL_FADE_IN_SEC = 0.180   # 180ms smooth cosine fade-in after active dubbed clip


def _resolve_dubbed_orig_vocal_gain() -> float:
    """Resolve residual original-vocal gain during active dubbed clips (`DUBBED_ORIG_VOCAL_GAIN`, default `0.0`)."""
    raw = os.getenv("DUBBED_ORIG_VOCAL_GAIN", "0.0")
    try:
        return float(np.clip(float(raw), 0.0, 1.0))
    except (TypeError, ValueError):
        return 0.0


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
    total_duration_sec: Optional[float] = None,
    reuse_aligned: bool = False,
) -> None:
    """Align each prosody-shaped Khmer WAV to its NLE timeline `[start, end]` slot, applying any user
    trim points (`trim_start_sec`, `trim_end_sec`), gentle time-stretch (`[0.85x, 1.16x]`), trailing-gap
    borrowing (up to `0.35s`), hard boundary clamping with 12ms fade-out, and fade envelopes."""
    aligned_dir = job_dir / "aligned_segments"
    aligned_dir.mkdir(parents=True, exist_ok=True)

    atempo_min = settings.atempo_min
    max_speed = min(float(settings.atempo_max), MAX_AUTO_ATEMPO)
    use_rubberband = has_ffmpeg_filter("rubberband")

    def _seg_src_rel(seg: TranscriptSegment) -> Optional[str]:
        return seg.tts_audio_relpath or seg.raw_tts_audio_relpath

    # Pre-compute available trailing silence gap (up to 0.35s) and strict hard max window per segment
    ordered_playable = sorted(
        (
            s
            for s in segments
            if (s.km_text or "").strip()
            and (
                (s.aligned_audio_relpath and (job_dir / s.aligned_audio_relpath).exists())
                or (_seg_src_rel(s) and (job_dir / _seg_src_rel(s)).exists())
            )
        ),
        key=lambda s: float(s.start),
    )
    borrowed_gap_by_id: dict[int, float] = {}
    hard_max_dur_by_id: dict[int, float] = {}
    for pos, s in enumerate(ordered_playable):
        seg_start = float(s.start)
        seg_end = max(seg_start, float(s.end))
        if pos + 1 < len(ordered_playable):
            next_start = float(ordered_playable[pos + 1].start)
            avail_gap = max(0.0, next_start - seg_end)
            borrowed = min(MAX_GAP_BORROW_SEC, avail_gap)
            hard_end = min(seg_end + borrowed, next_start) if next_start > seg_start else (seg_end + borrowed)
        else:
            if total_duration_sec is not None and total_duration_sec > 0.0:
                avail_gap = max(0.0, float(total_duration_sec) - seg_end)
                borrowed = min(MAX_GAP_BORROW_SEC, avail_gap)
                hard_end = min(seg_end + borrowed, float(total_duration_sec))
            else:
                borrowed = MAX_GAP_BORROW_SEC
                hard_end = seg_end + borrowed
        if total_duration_sec is not None and total_duration_sec > 0.0:
            hard_end = min(hard_end, float(total_duration_sec))
        borrowed_gap_by_id[id(s)] = borrowed
        hard_max_dur_by_id[id(s)] = max(0.10, hard_end - seg_start)

    total = len(segments)

    for idx, seg in enumerate(segments, start=1):
        if not (seg.km_text or "").strip():
            continue

        if reuse_aligned and seg.aligned_audio_relpath:
            existing_aligned = job_dir / seg.aligned_audio_relpath
            if existing_aligned.is_file() and existing_aligned.stat().st_size > 44:
                continue

        src_rel = _seg_src_rel(seg)
        if not src_rel:
            continue

        tts_path = job_dir / src_rel
        if not tts_path.exists():
            continue

        info = await asyncio.to_thread(sf.info, str(tts_path))
        raw_dur = max(0.05, float(info.duration))

        # Apply optional head/tail trim offsets set on the NLE timeline
        t_start = max(0.0, min(raw_dur * 0.6, float(seg.trim_start_sec or 0.0)))
        t_end_cut = max(0.0, min((raw_dur - t_start) * 0.6, float(seg.trim_end_sec or 0.0)))
        effective_clip_dur = max(0.05, raw_dur - t_start - t_end_cut)

        slot_dur = max(0.15, seg.end - seg.start)
        borrowed_gap = borrowed_gap_by_id.get(id(seg), 0.0)

        def _compute_ideal_factor(clip_dur: float) -> float:
            # Borrow up to 0.35s of trailing silence only when a line exceeds its nominal slot
            # so Khmer dialogue keeps a calm, natural heroic cadence instead of rushing.
            if clip_dur > slot_dur:
                return max(1.0, clip_dur / (slot_dur + borrowed_gap))
            return clip_dur / slot_dur

        ideal_factor = _compute_ideal_factor(effective_clip_dur)

        aligned_out = aligned_dir / f"seg_{seg.id:04d}_aligned.wav"
        src_for_align = tts_path
        tmp_tightened: Optional[Path] = None
        trim_applied_in_prepass = False

        # When a clip exceeds its slot, gently tighten only long internal dead pauses (>= 0.32s below -46dB)
        # so natural Khmer word pauses (< 0.32s) and soft consonant tails are preserved.
        if ideal_factor > 1.12:
            pre_filters: List[str] = []
            if t_start > 0.005 or t_end_cut > 0.005:
                trim_end_ts = max(t_start + 0.05, raw_dur - t_end_cut)
                pre_filters.append(f"atrim=start={t_start:.4f}:end={trim_end_ts:.4f},asetpts=PTS-STARTPTS")
                trim_applied_in_prepass = True
            pre_filters.append(
                "silenceremove=stop_periods=-1:stop_duration=0.32:stop_threshold=-46dB:stop_silence=0.14"
            )
            tmp_tightened = aligned_dir / f"seg_{seg.id:04d}_tight.wav"
            try:
                await run_cmd(
                    [
                        "ffmpeg",
                        "-y",
                        "-i",
                        str(tts_path),
                        "-af",
                        ",".join(pre_filters),
                        "-acodec",
                        "pcm_s16le",
                        "-ar",
                        str(TARGET_SR),
                        "-ac",
                        "1",
                        str(tmp_tightened),
                    ]
                )
                if tmp_tightened.exists() and tmp_tightened.stat().st_size > 1024:
                    t_info = await asyncio.to_thread(sf.info, str(tmp_tightened))
                    tight_dur = float(t_info.duration)
                    if tight_dur >= max(0.15, effective_clip_dur * 0.55) and tight_dur < effective_clip_dur - 0.02:
                        src_for_align = tmp_tightened
                        effective_clip_dur = tight_dur
                        ideal_factor = _compute_ideal_factor(effective_clip_dur)
                    else:
                        trim_applied_in_prepass = False
                else:
                    trim_applied_in_prepass = False
            except FFmpegError:
                trim_applied_in_prepass = False

        clamped_factor = min(max(ideal_factor, atempo_min), max_speed)

        if 0.985 <= clamped_factor <= 1.015:
            clamped_factor = 1.0

        filters: List[str] = []

        if not trim_applied_in_prepass and (t_start > 0.005 or t_end_cut > 0.005):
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
        hard_max_dur = hard_max_dur_by_id.get(id(seg))
        was_hard_clamped = False
        if hard_max_dur is not None and est_out_dur > hard_max_dur + 0.005:
            logger.warning(
                "Stage 5 alignment hard-clamping seg #%s: est_dur=%.2fs > max_window=%.2fs "
                "(cue=[%.2f, %.2f], applying %.0fms fade-out)",
                seg.id,
                est_out_dur,
                hard_max_dur,
                seg.start,
                seg.end,
                HARD_TRIM_FADE_SEC * 1000.0,
            )
            filters.append(f"atrim=start=0:end={hard_max_dur:.4f},asetpts=PTS-STARTPTS")
            est_out_dur = hard_max_dur
            was_hard_clamped = True

        fade_in = min(max(0.005, float(seg.fade_in_sec or 0.015)), est_out_dur * 0.4)
        base_fade_out = max(HARD_TRIM_FADE_SEC, float(seg.fade_out_sec or 0.020)) if was_hard_clamped else float(seg.fade_out_sec or 0.020)
        fade_out = min(max(0.005, base_fade_out), est_out_dur * 0.4)
        filters.append(f"afade=t=in:st=0:d={fade_in:.4f}")
        fade_out_st = max(0.0, est_out_dur - fade_out)
        filters.append(f"afade=t=out:st={fade_out_st:.4f}:d={fade_out:.4f}")

        af_chain = ",".join(filters)
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(src_for_align),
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
        try:
            await run_cmd(cmd)
        finally:
            if tmp_tightened is not None:
                tmp_tightened.unlink(missing_ok=True)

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
) -> Tuple[Path, List[Tuple[float, float]]]:
    """Place all aligned active Khmer vocal clips onto a sample-accurate 48kHz stereo master track,
    respecting exact user-adjusted timeline positions (`seg.start`, `seg.end`) cleanly.

    Returns `(output_vocals_wav, placed_dub_intervals)` where `placed_dub_intervals` lists
    `(placed_start_sec, placed_end_sec)` for every active dubbed segment (non-empty `km_text`
    with a valid synthesized Khmer clip placed on the timeline).
    """
    total_samples = max(TARGET_SR, int(np.ceil(total_duration_sec * TARGET_SR)))
    timeline = np.zeros(total_samples, dtype=np.float32)
    placed_intervals: List[Tuple[float, float]] = []

    eff_vol = 0.0 if vocals_muted else max(0.0, min(2.0, float(vocals_volume)))
    if eff_vol > 0.001:
        ordered = sorted(segments, key=lambda s: s.start)
        playable: List[Tuple[TranscriptSegment, Path]] = []
        for seg in ordered:
            if not (seg.km_text or "").strip():
                continue
            rel = seg.aligned_audio_relpath or seg.tts_audio_relpath or seg.raw_tts_audio_relpath
            if not rel:
                continue
            clip_path = job_dir / rel
            if clip_path.exists():
                playable.append((seg, clip_path))

        cursor_end_sample = 0
        max_nudge = int(0.14 * TARGET_SR)
        max_gap_extend = int(MAX_GAP_BORROW_SEC * TARGET_SR)
        normal_tail_fade_samples = int(0.015 * TARGET_SR)  # 15ms micro-fade on non-zero clip tail
        hard_trim_fade_samples = int(HARD_TRIM_FADE_SEC * TARGET_SR)  # 12ms smooth anti-pop fade-out

        for i, (seg, clip_path) in enumerate(playable):
            clip, _ = sf.read(str(clip_path), dtype="float32")
            if clip.ndim > 1:
                clip = np.mean(clip, axis=1)
            if len(clip) == 0:
                continue

            nominal_start = max(0, int(round(seg.start * TARGET_SR)))
            nominal_end = max(nominal_start, int(round(seg.end * TARGET_SR)))
            if cursor_end_sample > nominal_start:
                start_sample = min(cursor_end_sample, nominal_start + max_nudge)
            else:
                start_sample = nominal_start

            # Strict hard boundary: never bleed past cue end + MAX_GAP_BORROW_SEC,
            # never bleed into the next segment's start_time, and never exceed total_samples.
            cue_hard_limit = min(total_samples, nominal_end + max_gap_extend)
            next_start_sample: Optional[int] = None
            if i + 1 < len(playable):
                next_start_sample = max(0, int(round(playable[i + 1][0].start * TARGET_SR)))
                if next_start_sample > nominal_start:
                    if start_sample >= next_start_sample:
                        start_sample = nominal_start
                    hard_limit = min(cue_hard_limit, next_start_sample)
                else:
                    hard_limit = cue_hard_limit
            else:
                hard_limit = cue_hard_limit

            orig_clip_len = len(clip)
            was_trimmed = False
            max_len = hard_limit - start_sample
            if max_len <= 0:
                logger.warning(
                    "Stage 5 timeline skipped seg #%s: no available window at [%.2f, %.2f] (next_start=%s).",
                    seg.id,
                    seg.start,
                    seg.end,
                    f"{next_start_sample / float(TARGET_SR):.2f}s" if next_start_sample is not None else "end",
                )
                continue
            if len(clip) > max_len:
                clip = clip[:max_len].copy()
                was_trimmed = True

            end_sample = min(total_samples, start_sample + len(clip))
            usable_len = end_sample - start_sample
            if usable_len <= 0:
                continue
            if usable_len < len(clip):
                clip = clip[:usable_len].copy()
                was_trimmed = True

            if was_trimmed:
                fade_out_len = min(hard_trim_fade_samples, max(1, len(clip) // 3))
                if fade_out_len > 1:
                    clip = clip.copy()
                    clip[-fade_out_len:] *= np.linspace(1.0, 0.0, fade_out_len, dtype=np.float32)
                logger.warning(
                    "Stage 5 timeline hard-clamped seg #%s: clip=%.2fs -> %.2fs "
                    "(cue=[%.2f, %.2f], limit=%.2fs, fade_out=%.0fms)",
                    seg.id,
                    orig_clip_len / float(TARGET_SR),
                    len(clip) / float(TARGET_SR),
                    seg.start,
                    seg.end,
                    hard_limit / float(TARGET_SR),
                    (fade_out_len / float(TARGET_SR)) * 1000.0,
                )
            elif abs(float(clip[-1])) > 0.005:
                fade_out_len = min(normal_tail_fade_samples, len(clip) // 4)
                if fade_out_len > 1:
                    clip = clip.copy()
                    clip[-fade_out_len:] *= np.linspace(1.0, 0.0, fade_out_len, dtype=np.float32)

            timeline[start_sample:end_sample] += clip
            cursor_end_sample = end_sample
            placed_start_sec = round(min(start_sample / float(TARGET_SR), float(seg.start)), 4)
            placed_end_sec = round(
                min(total_duration_sec, max(end_sample / float(TARGET_SR), float(seg.end))),
                4,
            )
            if placed_end_sec > placed_start_sec:
                placed_intervals.append((placed_start_sec, placed_end_sec))

        if abs(eff_vol - 1.0) >= 0.005:
            timeline *= eff_vol

        peak = float(np.max(np.abs(timeline)))
        if peak > 0.96:
            timeline *= 0.95 / peak

    stereo = np.column_stack([timeline, timeline])
    output_vocals_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output_vocals_wav), stereo, TARGET_SR, subtype="PCM_16")
    return output_vocals_wav, placed_intervals


def _build_orig_vocal_gain_envelope(
    total_samples: int,
    sample_rate: int,
    active_dub_intervals: List[Tuple[float, float]],
    fade_out_sec: float = ORIG_VOCAL_FADE_OUT_SEC,
    fade_in_sec: float = ORIG_VOCAL_FADE_IN_SEC,
    dubbed_gain: Optional[float] = None,
) -> np.ndarray:
    """Build a smooth `[0.0 .. 1.0]` gain envelope preserving non-dubbed original vocals at `1.0`
    while smoothly cosine-ducking active dubbed intervals (`150ms` fade-out, hold, `180ms` fade-in)."""
    n_samples = max(1, int(total_samples))
    sr = max(1, int(sample_rate))
    orig_vocal_gain = np.ones(n_samples, dtype=np.float32)
    if not active_dub_intervals:
        return orig_vocal_gain

    floor_gain = (
        _resolve_dubbed_orig_vocal_gain()
        if dubbed_gain is None
        else float(np.clip(float(dubbed_gain), 0.0, 1.0))
    )
    f_out = max(0.0, float(fade_out_sec))
    f_in = max(0.0, float(fade_in_sec))
    total_dur = n_samples / float(sr)

    for raw_s, raw_e in active_dub_intervals:
        s_sec = max(0.0, min(total_dur, float(raw_s)))
        e_sec = max(s_sec, min(total_dur, float(raw_e)))
        if e_sec <= s_sec:
            continue

        win_start_sec = max(0.0, s_sec - f_out)
        win_end_sec = min(total_dur, e_sec + f_in)

        f0 = max(0, min(n_samples, int(round(win_start_sec * sr))))
        s_idx = max(f0, min(n_samples, int(round(s_sec * sr))))
        e_idx = max(s_idx, min(n_samples, int(round(e_sec * sr))))
        f1 = max(e_idx, min(n_samples, int(round(win_end_sec * sr))))
        if f1 <= f0:
            continue

        window_gain = np.ones(f1 - f0, dtype=np.float32)

        # Smooth 150ms cosine fade-out on [max(0, s_sec - fade_out_sec), s_sec]
        if s_idx > f0 and f_out > 1e-6:
            t_out = np.clip(
                ((np.arange(f0, s_idx, dtype=np.float32) / float(sr)) - (s_sec - f_out)) / f_out,
                0.0,
                1.0,
            )
            window_gain[: s_idx - f0] = floor_gain + (1.0 - floor_gain) * 0.5 * (
                1.0 + np.cos(np.pi * t_out)
            )

        # Hold gain at floor_gain across [s_sec, e_sec]
        if e_idx > s_idx:
            window_gain[s_idx - f0 : e_idx - f0] = floor_gain

        # Smooth 180ms cosine fade-in on [e_sec, min(total_dur, e_sec + fade_in_sec)]
        if f1 > e_idx and f_in > 1e-6:
            t_in = np.clip(
                ((np.arange(e_idx, f1, dtype=np.float32) / float(sr)) - e_sec) / f_in,
                0.0,
                1.0,
            )
            window_gain[e_idx - f0 :] = floor_gain + (1.0 - floor_gain) * 0.5 * (
                1.0 - np.cos(np.pi * t_in)
            )

        # Combine overlapping duck windows cleanly without pumping between adjacent clips
        orig_vocal_gain[f0:f1] = np.minimum(orig_vocal_gain[f0:f1], window_gain)

    return orig_vocal_gain


def _blend_gated_orig_vocals_into_bed_sync(
    bg_wav: Optional[Path],
    orig_vocals_48k_wav: Path,
    out_bed_wav: Path,
    active_dub_intervals: List[Tuple[float, float]],
    bgm_volume: float = 1.0,
    fade_out_sec: float = ORIG_VOCAL_FADE_OUT_SEC,
    fade_in_sec: float = ORIG_VOCAL_FADE_IN_SEC,
    dubbed_gain: Optional[float] = None,
) -> Path:
    """Mix `gated_orig_vocals = orig_vocals * orig_vocal_gain` into the background bed
    (`bgm_volume * accompaniment + gated_orig_vocals`) in 20s streaming chunks."""
    voc_info = sf.info(str(orig_vocals_48k_wav))
    sr = int(voc_info.samplerate) if voc_info.samplerate > 0 else TARGET_SR
    voc_frames = int(voc_info.frames)
    has_bg = bg_wav is not None and bg_wav.is_file() and bg_wav.stat().st_size > 44
    bg_frames = int(sf.info(str(bg_wav)).frames) if has_bg else 0
    total_frames = max(bg_frames, voc_frames, 1)
    channels = 2

    orig_vocal_gain = _build_orig_vocal_gain_envelope(
        total_samples=total_frames,
        sample_rate=sr,
        active_dub_intervals=active_dub_intervals,
        fade_out_sec=fade_out_sec,
        fade_in_sec=fade_in_sec,
        dubbed_gain=dubbed_gain,
    )

    chunk_frames = 20 * sr
    eff_bg_vol = max(0.0, min(2.0, float(bgm_volume)))
    out_bed_wav.parent.mkdir(parents=True, exist_ok=True)

    bg_file = sf.SoundFile(str(bg_wav), "r") if has_bg else None
    try:
        with sf.SoundFile(str(orig_vocals_48k_wav), "r") as vf, sf.SoundFile(
            str(out_bed_wav),
            "w",
            samplerate=sr,
            channels=channels,
            subtype="PCM_16",
        ) as of:
            pos = 0
            while pos < total_frames:
                n_read = min(chunk_frames, total_frames - pos)
                v_block = vf.read(n_read, dtype="float32", always_2d=True)
                if v_block.shape[0] < n_read:
                    pad_v = np.zeros((n_read - v_block.shape[0], v_block.shape[1]), dtype=np.float32)
                    v_block = np.vstack([v_block, pad_v]) if v_block.size else np.zeros((n_read, channels), dtype=np.float32)
                if v_block.shape[1] == 1:
                    v_block = np.column_stack([v_block[:, 0], v_block[:, 0]])
                elif v_block.shape[1] > 2:
                    v_block = v_block[:, :2]

                if bg_file is not None and eff_bg_vol > 0.001:
                    b_block = bg_file.read(n_read, dtype="float32", always_2d=True)
                    if b_block.shape[0] < n_read:
                        pad_b = np.zeros((n_read - b_block.shape[0], b_block.shape[1]), dtype=np.float32)
                        b_block = np.vstack([b_block, pad_b]) if b_block.size else np.zeros((n_read, channels), dtype=np.float32)
                    if b_block.shape[1] == 1:
                        b_block = np.column_stack([b_block[:, 0], b_block[:, 0]])
                    elif b_block.shape[1] > 2:
                        b_block = b_block[:, :2]
                    bed_block = b_block * eff_bg_vol
                else:
                    bed_block = np.zeros((n_read, channels), dtype=np.float32)

                gain_slice = orig_vocal_gain[pos : pos + n_read]
                gated_orig = v_block * gain_slice[:, None]
                mixed_bed = np.clip(bed_block + gated_orig, -1.0, 1.0)
                of.write(mixed_bed)
                pos += n_read
    finally:
        if bg_file is not None:
            bg_file.close()

    return out_bed_wav


def _duck_accompaniment_vocal_band_sync(
    bg_wav: Path,
    vocals_wav: Path,
    out_wav: Path,
    low_hz: float = VOCAL_DUCK_LOW_HZ,
    high_hz: float = VOCAL_DUCK_HIGH_HZ,
    duck_db: float = VOCAL_DUCK_DB,
) -> Path:
    """Dynamically duck residual vocal frequencies (`250Hz–3500Hz`, `-4dB`) on `stems/accompaniment.wav`
    only during active Khmer dubbing windows, leaving sub-bass, high SFX, and non-speech sections untouched."""
    from scipy.signal import butter, sosfiltfilt

    bg_info = sf.info(str(bg_wav))
    voc_info = sf.info(str(vocals_wav))
    sr = int(bg_info.samplerate)
    total_bg_frames = int(bg_info.frames)
    channels = int(bg_info.channels)

    if total_bg_frames <= 0 or sr <= 0:
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        out_wav.write_bytes(bg_wav.read_bytes())
        return out_wav

    # 1. Build a smooth active-speech envelope [0.0 .. 1.0] at 10ms hop resolution from khmer_vocals_wav
    hop_samples = max(1, int(round(0.010 * sr)))
    n_hops = max(1, int(np.ceil(total_bg_frames / float(hop_samples))))
    raw_gate = np.zeros(n_hops, dtype=np.float32)

    voc_sr = int(voc_info.samplerate)
    voc_hop = max(1, int(round(0.010 * voc_sr)))
    # Soft-knee activation between -48 dBFS (0.004) and -36 dBFS (0.016)
    lo_rms = 0.004
    hi_rms = 0.016
    has_active_speech = False

    with sf.SoundFile(str(vocals_wav), "r") as vf:
        hop_idx = 0
        read_chunk_hops = 1000  # 10s chunks
        while hop_idx < n_hops:
            batch_hops = min(read_chunk_hops, n_hops - hop_idx)
            chunk = vf.read(batch_hops * voc_hop, dtype="float32", always_2d=True)
            if chunk.size == 0:
                break
            mono = np.mean(chunk, axis=1) if chunk.shape[1] > 1 else chunk[:, 0]
            usable = min(batch_hops, (mono.size + voc_hop - 1) // voc_hop)
            for k in range(usable):
                s = k * voc_hop
                e = min(mono.size, s + voc_hop)
                if e <= s:
                    break
                rms = float(np.sqrt(np.mean(np.square(mono[s:e])) + 1e-12))
                if rms > lo_rms:
                    val = min(1.0, (rms - lo_rms) / (hi_rms - lo_rms))
                    raw_gate[hop_idx + k] = val
                    if val > 0.01:
                        has_active_speech = True
            hop_idx += batch_hops

    if not has_active_speech:
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        out_wav.write_bytes(bg_wav.read_bytes())
        return out_wav

    # Smooth 35ms attack / 180ms release envelope (zero clicks or abrupt spectral jumps)
    hop_sec = hop_samples / float(sr)
    attack_coeff = float(np.exp(-hop_sec / 0.035))
    release_coeff = float(np.exp(-hop_sec / 0.180))
    env_hops = np.zeros(n_hops, dtype=np.float32)
    cur = 0.0
    for i in range(n_hops):
        target = float(raw_gate[i])
        if target > cur:
            cur = target + attack_coeff * (cur - target)
        else:
            cur = target + release_coeff * (cur - target)
        env_hops[i] = cur

    # 2. Zero-phase 4th-order Butterworth bandpass (250Hz–3500Hz) applied in overlapped 20s chunks
    nyq = sr * 0.5
    lo_f = max(20.0, min(float(low_hz), nyq * 0.85))
    hi_f = max(lo_f + 50.0, min(float(high_hz), nyq * 0.95))
    sos = butter(2, [lo_f, hi_f], btype="bandpass", fs=float(sr), output="sos")
    # Attenuation depth: 1.0 - 10**(-4/20) ≈ 0.369 -> exact -4.0 dB on 250Hz–3500Hz when env == 1.0
    duck_depth = float(1.0 - (10.0 ** (float(duck_db) / 20.0)))

    chunk_frames = 20 * sr
    pad_frames = int(round(0.25 * sr))
    hop_centers = (np.arange(n_hops, dtype=np.float64) + 0.5) * hop_samples

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    with sf.SoundFile(str(bg_wav), "r") as bf, sf.SoundFile(
        str(out_wav),
        "w",
        samplerate=sr,
        channels=channels,
        subtype="PCM_16",
    ) as of:
        pos = 0
        while pos < total_bg_frames:
            end_pos = min(total_bg_frames, pos + chunk_frames)
            read_start = max(0, pos - pad_frames)
            read_end = min(total_bg_frames, end_pos + pad_frames)
            bf.seek(read_start)
            block = bf.read(read_end - read_start, dtype="float32", always_2d=True)
            if block.size == 0:
                break

            trim_l = pos - read_start
            trim_r = trim_l + (end_pos - pos)

            # Fast path if entire chunk is outside Khmer dubbing windows
            h_start = max(0, pos // hop_samples - 1)
            h_end = min(n_hops, (end_pos // hop_samples) + 2)
            if float(np.max(env_hops[h_start:h_end])) < 1e-4:
                out_block = block[trim_l:trim_r]
            else:
                if block.shape[0] > 32:
                    mid_band = sosfiltfilt(sos, block, axis=0).astype(np.float32, copy=False)
                else:
                    mid_band = np.zeros_like(block)
                core_bg = block[trim_l:trim_r]
                core_mid = mid_band[trim_l:trim_r]
                sample_idx = np.arange(pos, end_pos, dtype=np.float64)
                env_samples = np.interp(sample_idx, hop_centers, env_hops).astype(np.float32)
                out_block = core_bg - core_mid * (env_samples[:, None] * duck_depth)
                out_block = np.clip(out_block, -1.0, 1.0)

            of.write(out_block)
            pos = end_pos

    return out_wav


def _assemble_overlay_audio_sync(
    overlay_clips: Optional[List[OverlayAudioClip]],
    total_duration_sec: float,
    job_dir: Path,
    output_overlay_wav: Path,
) -> Optional[Path]:
    """Render all `A2: Music / Sound` overlay clips onto a 48kHz stereo 32-bit float timeline WAV.

    Each clip is loaded at 48kHz stereo, sliced to `[trim_start : trim_end]`, scaled by `volume`,
    shaped with smooth `fade_in` / `fade_out` cosine ramps, and summed starting at `clip.start`
    (clamped to total video duration). Returns `None` if no audible overlay clips are present.
    """
    if not overlay_clips:
        return None

    total_samples = max(TARGET_SR, int(np.ceil(max(0.2, float(total_duration_sec)) * TARGET_SR)))
    mix = np.zeros((total_samples, 2), dtype=np.float32)
    any_written = False
    resolved_job_dir = job_dir.resolve()
    hard_tail_fade = int(HARD_TRIM_FADE_SEC * TARGET_SR)

    for clip in overlay_clips:
        if bool(getattr(clip, "muted", False)):
            continue
        vol = max(0.0, min(2.0, float(clip.volume)))
        if vol <= 0.001 or not clip.audio_relpath:
            continue

        try:
            clip_path = (resolved_job_dir / clip.audio_relpath).resolve()
        except OSError:
            continue
        if not clip_path.is_relative_to(resolved_job_dir) or not clip_path.is_file() or clip_path.stat().st_size <= 44:
            logger.warning("Skipping missing A2 overlay clip '%s' (%s).", clip.id, clip.audio_relpath)
            continue

        try:
            data, sr = sf.read(str(clip_path), dtype="float32", always_2d=True)
        except Exception as exc:
            logger.warning("Could not read A2 overlay clip '%s': %s", clip.id, exc)
            continue

        if data.size == 0:
            continue

        if data.shape[1] == 1:
            data = np.column_stack([data[:, 0], data[:, 0]])
        elif data.shape[1] > 2:
            data = data[:, :2]

        if sr > 0 and sr != TARGET_SR:
            try:
                from math import gcd
                from scipy.signal import resample_poly

                g = gcd(int(TARGET_SR), int(sr))
                data = resample_poly(data, int(TARGET_SR) // g, int(sr) // g, axis=0).astype(
                    np.float32, copy=False
                )
            except Exception:
                n_out = max(1, int(round(data.shape[0] * (TARGET_SR / float(sr)))))
                src_x = np.linspace(0.0, 1.0, data.shape[0], dtype=np.float64)
                dst_x = np.linspace(0.0, 1.0, n_out, dtype=np.float64)
                data = np.column_stack(
                    [
                        np.interp(dst_x, src_x, data[:, 0]).astype(np.float32),
                        np.interp(dst_x, src_x, data[:, 1]).astype(np.float32),
                    ]
                )

        n_src = data.shape[0]
        t_start = max(0.0, float(clip.trim_start or 0.0))
        s_idx = min(n_src, int(round(t_start * TARGET_SR)))
        if clip.trim_end is not None and float(clip.trim_end) > t_start:
            e_idx = min(n_src, int(round(float(clip.trim_end) * TARGET_SR)))
        else:
            e_idx = n_src

        if e_idx <= s_idx:
            continue

        seg = data[s_idx:e_idx].copy()
        seg_len = seg.shape[0]
        if seg_len <= 0:
            continue

        seg *= vol

        fi_n = min(seg_len, max(0, int(round(max(0.0, float(clip.fade_in or 0.0)) * TARGET_SR))))
        fo_n = min(seg_len, max(0, int(round(max(0.0, float(clip.fade_out or 0.0)) * TARGET_SR))))
        if fi_n + fo_n > seg_len and (fi_n + fo_n) > 0:
            scale = seg_len / float(fi_n + fo_n)
            fi_n = int(fi_n * scale)
            fo_n = seg_len - fi_n

        if fi_n > 1:
            t_in = np.linspace(0.0, 1.0, fi_n, dtype=np.float32)
            ramp_in = 0.5 * (1.0 - np.cos(np.pi * t_in))
            seg[:fi_n] *= ramp_in[:, None]

        if fo_n > 1:
            t_out = np.linspace(0.0, 1.0, fo_n, dtype=np.float32)
            ramp_out = 0.5 * (1.0 + np.cos(np.pi * t_out))
            seg[-fo_n:] *= ramp_out[:, None]

        dst_start = max(0, int(round(max(0.0, float(clip.start or 0.0)) * TARGET_SR)))
        if dst_start >= total_samples:
            continue

        dst_end = min(total_samples, dst_start + seg_len)
        usable = dst_end - dst_start
        if usable <= 0:
            continue

        placed = seg[:usable]
        if usable < seg_len and usable > 2:
            # Smooth anti-pop fade-out when clip is clamped at the end of the video
            clamp_fade = min(hard_tail_fade, usable // 3)
            if clamp_fade > 1:
                placed = placed.copy()
                placed[-clamp_fade:] *= np.linspace(1.0, 0.0, clamp_fade, dtype=np.float32)[:, None]

        mix[dst_start:dst_end] += placed
        any_written = True

    if not any_written:
        return None

    output_overlay_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output_overlay_wav), mix, TARGET_SR, subtype="FLOAT")
    logger.info(
        "Stage 5 A2 overlay audio assembled (%d clip(s) -> %s, %.2fs).",
        len(overlay_clips),
        output_overlay_wav.name,
        total_samples / float(TARGET_SR),
    )
    return output_overlay_wav


async def _mix_vocals_and_background(
    khmer_vocals_wav: Path,
    background_wav: Path,
    mixed_out_wav: Path,
    enable_ducking: bool = True,
    bgm_volume: float = 0.92,
    bgm_muted: bool = False,
    orig_vocals_wav: Optional[Path] = None,
    active_dub_intervals: Optional[List[Tuple[float, float]]] = None,
    preserve_nondub_vocals: bool = True,
    overlay_audio_wav: Optional[Path] = None,
) -> Path:
    """Mix Khmer vocal timeline over Demucs' original BGM/SFX stem with selective non-dubbed
    original vocal preservation (`stems/vocals.wav` gated around active dubbed clips), dynamic
    250Hz–3500Hz vocal-band ducking (`-4dB`), Track 3 volume/mute & sidechain ducking, and optional
    `A2: Music / Sound` overlay audio mixed prior to final peak limiting (`alimiter`)."""
    effective_bgm_vol = 0.0 if bgm_muted else max(0.0, min(2.0, float(bgm_volume)))
    use_nondub_vocals = bool(
        preserve_nondub_vocals
        and orig_vocals_wav is not None
        and orig_vocals_wav.is_file()
        and orig_vocals_wav.stat().st_size > 44
    )
    has_overlay = bool(
        overlay_audio_wav is not None
        and overlay_audio_wav.is_file()
        and overlay_audio_wav.stat().st_size > 44
    )

    if effective_bgm_vol <= 0.001 and not use_nondub_vocals:
        if has_overlay and overlay_audio_wav is not None:
            fc_ovl_only = (
                "[1:a]apad[ovl_pre];"
                "[0:a][ovl_pre]amix=inputs=2:duration=first:dropout_transition=0,"
                "volume=2.0,alimiter=limit=0.95:level=0[aout]"
            )
            await run_cmd(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(khmer_vocals_wav),
                    "-i",
                    str(overlay_audio_wav),
                    "-filter_complex",
                    fc_ovl_only,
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
            )
            return mixed_out_wav
        await resample_wav(khmer_vocals_wav, mixed_out_wav, sample_rate=TARGET_SR, channels=2)
        return mixed_out_wav

    bg_48k = mixed_out_wav.with_name("background_48k.wav")
    bg_vocal_ducked = mixed_out_wav.with_name("background_48k_vduck.wav")
    orig_voc_48k = mixed_out_wav.with_name("orig_vocals_48k.wav")
    bg_bed_wav = mixed_out_wav.with_name("background_48k_bed.wav")

    bg_for_mix: Optional[Path] = None
    if effective_bgm_vol > 0.001:
        await resample_wav(background_wav, bg_48k, sample_rate=TARGET_SR, channels=2)
        bg_for_mix = bg_48k
        try:
            await asyncio.to_thread(
                _duck_accompaniment_vocal_band_sync,
                bg_48k,
                khmer_vocals_wav,
                bg_vocal_ducked,
                VOCAL_DUCK_LOW_HZ,
                VOCAL_DUCK_HIGH_HZ,
                VOCAL_DUCK_DB,
            )
            if bg_vocal_ducked.is_file() and bg_vocal_ducked.stat().st_size > 1024:
                bg_for_mix = bg_vocal_ducked
        except Exception as exc:
            logger.warning("Dynamic 250Hz–3500Hz accompaniment ducking skipped (%s); using raw BGM stem.", exc)

    bed_volume_filter_val = effective_bgm_vol
    if use_nondub_vocals and orig_vocals_wav is not None:
        try:
            await resample_wav(orig_vocals_wav, orig_voc_48k, sample_rate=TARGET_SR, channels=2)
            intervals = list(active_dub_intervals or [])
            await asyncio.to_thread(
                _blend_gated_orig_vocals_into_bed_sync,
                bg_for_mix,
                orig_voc_48k,
                bg_bed_wav,
                intervals,
                effective_bgm_vol,
                ORIG_VOCAL_FADE_OUT_SEC,
                ORIG_VOCAL_FADE_IN_SEC,
            )
            if bg_bed_wav.is_file() and bg_bed_wav.stat().st_size > 1024:
                bg_for_mix = bg_bed_wav
                # `effective_bgm_vol` is already applied to accompaniment inside `bg_bed_wav`,
                # while non-dubbed regions of `stems/vocals.wav` remain at full 1.0 volume.
                bed_volume_filter_val = 1.0
                logger.info(
                    "Stage 5 selective vocal gating active: preserved non-dubbed %s around %d active dubbed clip(s) "
                    "(fade_out=%.0fms, fade_in=%.0fms, dubbed_gain=%.2f).",
                    orig_vocals_wav.name,
                    len(intervals),
                    ORIG_VOCAL_FADE_OUT_SEC * 1000.0,
                    ORIG_VOCAL_FADE_IN_SEC * 1000.0,
                    _resolve_dubbed_orig_vocal_gain(),
                )
        except Exception as exc:
            logger.warning("Selective non-dubbed vocal gating skipped (%s); using accompaniment only.", exc)

    if bg_for_mix is None:
        bg_48k.unlink(missing_ok=True)
        bg_vocal_ducked.unlink(missing_ok=True)
        orig_voc_48k.unlink(missing_ok=True)
        bg_bed_wav.unlink(missing_ok=True)
        if has_overlay and overlay_audio_wav is not None:
            fc_ovl_only = (
                "[1:a]apad[ovl_pre];"
                "[0:a][ovl_pre]amix=inputs=2:duration=first:dropout_transition=0,"
                "volume=2.0,alimiter=limit=0.95:level=0[aout]"
            )
            await run_cmd(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(khmer_vocals_wav),
                    "-i",
                    str(overlay_audio_wav),
                    "-filter_complex",
                    fc_ovl_only,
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
            )
            return mixed_out_wav
        await resample_wav(khmer_vocals_wav, mixed_out_wav, sample_rate=TARGET_SR, channels=2)
        return mixed_out_wav

    if has_overlay and overlay_audio_wav is not None:
        if enable_ducking:
            filter_complex = (
                f"[0:a]asplit=2[voc_sc][voc_mix];"
                f"[1:a]volume={bed_volume_filter_val:.3f},apad[bgm_pre];"
                f"[bgm_pre][voc_sc]sidechaincompress="
                f"threshold={settings.bgm_duck_threshold:.4f}:"
                f"ratio={settings.bgm_duck_ratio:.2f}:"
                f"attack=45:release=380:makeup=1[bgm_ducked];"
                f"[2:a]apad[ovl_pre];"
                f"[voc_mix][bgm_ducked][ovl_pre]amix=inputs=3:duration=first:dropout_transition=0,"
                f"volume=3.0,alimiter=limit=0.95:level=0[aout]"
            )
        else:
            filter_complex = (
                f"[1:a]volume={bed_volume_filter_val:.3f},apad[bgm_pre];"
                f"[2:a]apad[ovl_pre];"
                f"[0:a][bgm_pre][ovl_pre]amix=inputs=3:duration=first:dropout_transition=0,"
                f"volume=3.0,alimiter=limit=0.95:level=0[aout]"
            )
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(khmer_vocals_wav),
            "-i",
            str(bg_for_mix),
            "-i",
            str(overlay_audio_wav),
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
    else:
        if enable_ducking:
            filter_complex = (
                f"[0:a]asplit=2[voc_sc][voc_mix];"
                f"[1:a]volume={bed_volume_filter_val:.3f},apad[bgm_pre];"
                f"[bgm_pre][voc_sc]sidechaincompress="
                f"threshold={settings.bgm_duck_threshold:.4f}:"
                f"ratio={settings.bgm_duck_ratio:.2f}:"
                f"attack=45:release=380:makeup=1[bgm_ducked];"
                f"[voc_mix][bgm_ducked]amix=inputs=2:duration=first:dropout_transition=0,"
                f"volume=2.0,alimiter=limit=0.95:level=0[aout]"
            )
        else:
            filter_complex = (
                f"[1:a]volume={bed_volume_filter_val:.3f},apad[bgm_pre];"
                f"[0:a][bgm_pre]amix=inputs=2:duration=first:dropout_transition=0,"
                f"volume=2.0,alimiter=limit=0.95:level=0[aout]"
            )

        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(khmer_vocals_wav),
            "-i",
            str(bg_for_mix),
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
    try:
        await run_cmd(cmd)
    finally:
        bg_48k.unlink(missing_ok=True)
        bg_vocal_ducked.unlink(missing_ok=True)
        orig_voc_48k.unlink(missing_ok=True)
        bg_bed_wav.unlink(missing_ok=True)
    return mixed_out_wav


def _finalize_versioned_mp4(
    tmp_path: Path,
    preferred_path: Path,
    cleanup_glob: str,
) -> Path:
    """Move `tmp_path` to `preferred_path`, falling back to a unique timestamped filename
    (`{stem}_{epoch_ms}.mp4`) if Windows holds an open read/stream lock (`WinError 5` / `WinError 32`),
    then best-effort remove older unlocked renders matching `cleanup_glob`."""
    final_path = preferred_path
    try:
        os.replace(tmp_path, preferred_path)
    except (PermissionError, OSError) as exc:
        ts_ms = int(time.time() * 1000)
        versioned = preferred_path.with_name(f"{preferred_path.stem}_{ts_ms}{preferred_path.suffix}")
        suffix_idx = 1
        while versioned.exists():
            versioned = preferred_path.with_name(
                f"{preferred_path.stem}_{ts_ms}_{suffix_idx}{preferred_path.suffix}"
            )
            suffix_idx += 1
        logger.warning(
            "Could not overwrite locked '%s' (%s); saving versioned output '%s' instead.",
            preferred_path.name,
            exc,
            versioned.name,
        )
        os.replace(tmp_path, versioned)
        final_path = versioned

    resolved_final = final_path.resolve()
    for candidate in preferred_path.parent.glob(cleanup_glob):
        try:
            if candidate.resolve() == resolved_final:
                continue
            if candidate.is_file():
                candidate.unlink()
        except OSError:
            pass

    return final_path


async def run_time_alignment_and_remix(
    original_video_path: Path,
    background_wav: Path,
    media_meta: MediaMetadata,
    segments: List[TranscriptSegment],
    options: JobOptions,
    job_dir: Path,
    on_progress: Optional[ProgressCallback] = None,
    orig_vocals_wav: Optional[Path] = None,
    overlay_audio_clips: Optional[List[OverlayAudioClip]] = None,
    reuse_aligned: bool = False,
    fast_video_copy_if_unchanged: bool = False,
    existing_dubbed_video_path: Optional[Path] = None,
) -> RemixArtifacts:
    """Execute Stage 5: Timeline-accurate alignment, selective non-dubbed vocal gating, BGM ducking,
    A2 music/sound overlay mixing, Khmer subtitle burn-in, and MP4 muxing."""
    if on_progress:
        await on_progress(86.0, "Aligning Khmer clips to NLE timeline positions (0.85x-1.16x)...")

    bg_info = await asyncio.to_thread(sf.info, str(background_wav))
    max_seg_end = max((s.end for s in segments), default=0.0)
    timeline_duration_sec = max(media_meta.duration_sec, float(bg_info.duration), max_seg_end, 1.0)

    await _time_align_segments(
        segments,
        job_dir,
        on_progress=on_progress,
        total_duration_sec=timeline_duration_sec,
        reuse_aligned=reuse_aligned,
    )

    if on_progress:
        await on_progress(91.0, "Assembling 48kHz collision-free Khmer vocal master timeline...")

    khmer_vocals_wav = job_dir / "stems" / "khmer_vocals_master.wav"
    _, placed_dub_intervals = await asyncio.to_thread(
        _assemble_vocal_timeline_sync,
        segments,
        timeline_duration_sec,
        job_dir,
        khmer_vocals_wav,
        options.vocals_muted,
        options.vocals_volume,
    )

    resolved_orig_vocals = orig_vocals_wav
    if resolved_orig_vocals is None:
        cand_vocals = job_dir / "stems" / "vocals.wav"
        if cand_vocals.is_file() and cand_vocals.stat().st_size > 44:
            resolved_orig_vocals = cand_vocals

    overlay_mix_wav: Optional[Path] = None
    overlay_temp_path = job_dir / "stems" / "overlay_audio_master.wav"
    if overlay_audio_clips:
        overlay_mix_wav = await asyncio.to_thread(
            _assemble_overlay_audio_sync,
            overlay_audio_clips,
            timeline_duration_sec,
            job_dir,
            overlay_temp_path,
        )

    if on_progress:
        duck_label = (
            "BGM muted"
            if options.bgm_muted
            else ("with sidechain BGM ducking" if options.bgm_ducking else "with original BGM stem")
        )
        ovl_note = f" + {len(overlay_audio_clips)} A2 overlay track(s)" if overlay_mix_wav is not None else ""
        await on_progress(94.0, f"Mixing Khmer vocals over background music & SFX ({duck_label}{ovl_note})...")

    mixed_audio_wav = job_dir / "stems" / "final_mixed_audio.wav"
    try:
        await _mix_vocals_and_background(
            khmer_vocals_wav=khmer_vocals_wav,
            background_wav=background_wav,
            mixed_out_wav=mixed_audio_wav,
            enable_ducking=options.bgm_ducking,
            bgm_volume=options.bgm_volume,
            bgm_muted=options.bgm_muted,
            orig_vocals_wav=resolved_orig_vocals,
            active_dub_intervals=placed_dub_intervals,
            preserve_nondub_vocals=bool(getattr(options, "preserve_nondub_vocals", True)),
            overlay_audio_wav=overlay_mix_wav,
        )
    finally:
        overlay_temp_path.unlink(missing_ok=True)

    keep_ranges, has_video_edits = compute_video_keep_ranges(
        duration_sec=media_meta.duration_sec or timeline_duration_sec,
        video_trim_start=options.video_trim_start,
        video_trim_end=options.video_trim_end,
        video_cuts=options.video_cuts,
    )
    export_segments = remap_segments_for_keep_ranges(segments, keep_ranges) if has_video_edits else segments

    resolved_font_name, resolved_fonts_dir = resolve_khmer_font(
        preferred_font=settings.khmer_font_name,
        fonts_dir=settings.khmer_fonts_dir,
    )

    srt_path = job_dir / "subtitles_km.srt"
    ass_path = job_dir / "subtitles_km.ass"
    prev_ass_text = ass_path.read_text(encoding="utf-8") if ass_path.is_file() else None
    srt_path.write_text(generate_srt_content(export_segments, bilingual=False), encoding="utf-8")
    ass_content = generate_ass_content(
        export_segments,
        video_width=media_meta.width,
        video_height=media_meta.height,
        font_name=resolved_font_name,
    )
    ass_path.write_text(ass_content, encoding="utf-8")
    dialogue_count = sum(1 for line in ass_content.splitlines() if line.startswith("Dialogue:"))

    preferred_dubbed_path = job_dir / "dubbed_khmer.mp4"
    existing_render_path = (
        existing_dubbed_video_path
        if existing_dubbed_video_path is not None and existing_dubbed_video_path.is_file()
        else preferred_dubbed_path
    )
    if not existing_render_path.is_file():
        versioned_cands = sorted(
            (p for p in job_dir.glob("dubbed_khmer*.mp4") if p.is_file()),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if versioned_cands:
            existing_render_path = versioned_cands[0]

    mux_sig_path = job_dir / ".mux_video_sig.json"
    current_video_sig = {
        "burn_subtitles": bool(options.burn_subtitles),
        "ass_sha256": hashlib.sha256(ass_content.encode("utf-8")).hexdigest() if options.burn_subtitles else "",
        "keep_ranges": [[round(float(a), 4), round(float(b), 4)] for a, b in keep_ranges],
    }

    can_fast_copy_existing_video = False
    if fast_video_copy_if_unchanged and not has_video_edits and existing_render_path.is_file() and existing_render_path.stat().st_size > 1024:
        if mux_sig_path.is_file():
            try:
                saved_sig = json.loads(mux_sig_path.read_text(encoding="utf-8"))
                can_fast_copy_existing_video = saved_sig == current_video_sig
            except Exception:
                can_fast_copy_existing_video = False
        elif options.burn_subtitles and prev_ass_text is not None and prev_ass_text == ass_content:
            # Backward compatibility for jobs completed before `.mux_video_sig.json` existed
            can_fast_copy_existing_video = True

    even_scale = "scale=trunc(iw/2)*2:trunc(ih/2)*2"

    if options.burn_subtitles and not can_fast_copy_existing_video:
        if not has_ffmpeg_filter("ass"):
            raise FFmpegError(
                "FFmpeg 'ass' (libass) filter is not available in the active FFmpeg build; "
                "cannot burn Khmer subtitles into the exported MP4."
            )
        if not ass_path.is_file():
            raise FFmpegError(f"Generated ASS subtitle file not found: {ass_path}")
        if dialogue_count == 0:
            logger.warning(
                "Stage 5 burn_subtitles=True but %s has 0 Dialogue lines (all segments have empty km_text).",
                ass_path,
            )

    def _build_ass_filter() -> str:
        escaped_ass = escape_ffmpeg_filter_path(ass_path)
        if resolved_fonts_dir is not None and resolved_fonts_dir.is_dir():
            escaped_fonts = escape_ffmpeg_filter_path(resolved_fonts_dir)
            return f"ass='{escaped_ass}':fontsdir='{escaped_fonts}':shaping=complex,{even_scale}"
        return f"ass='{escaped_ass}':shaping=complex,{even_scale}"

    filter_flag = "none (-c:v copy)"
    filter_expr = ""
    tmp_mux_path = job_dir / f".dubbed_khmer_tmp_{int(time.time() * 1000)}.mp4"

    if can_fast_copy_existing_video:
        if on_progress:
            await on_progress(97.0, "Fast Stage 5 audio remix: stream-copying rendered video with new master audio...")
        filter_flag = f"fast-audio-remix (-c:v copy from existing {existing_render_path.name})"
        mux_cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(existing_render_path),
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
            str(tmp_mux_path),
        ]
    elif has_video_edits:
        if on_progress:
            sub_note = f" & burning Khmer subtitles ({resolved_font_name})" if options.burn_subtitles else ""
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

        filter_flag = "-filter_complex"
        filter_expr = ";".join(fc_parts)
        mux_cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(original_video_path),
            "-i",
            str(mixed_audio_wav),
            "-filter_complex",
            filter_expr,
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
            str(tmp_mux_path),
        ]
    elif options.burn_subtitles:
        if on_progress:
            await on_progress(
                96.5,
                f"Muxing final video & burning Khmer subtitles via libass ({resolved_font_name})...",
            )
        filter_flag = "-vf"
        filter_expr = _build_ass_filter()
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
            filter_expr,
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
            str(tmp_mux_path),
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
            str(tmp_mux_path),
        ]

    fonts_dir_log = str(resolved_fonts_dir) if resolved_fonts_dir is not None else "(system DirectWrite/fontconfig)"
    logger.info(
        "Stage 5 FFmpeg mux: burn_subtitles=%s | has_video_edits=%s | video=%dx%d | "
        "khmer_font='%s' | fontsdir='%s' | ass_cues=%d | %s=%s",
        options.burn_subtitles,
        has_video_edits,
        media_meta.width,
        media_meta.height,
        resolved_font_name,
        fonts_dir_log,
        dialogue_count,
        filter_flag,
        filter_expr or "(none)",
    )

    try:
        _, mux_stderr = await run_cmd(mux_cmd)
        dubbed_video_path = _finalize_versioned_mp4(
            tmp_mux_path,
            preferred_dubbed_path,
            cleanup_glob="dubbed_khmer*.mp4",
        )
    except Exception as exc:
        try:
            tmp_mux_path.unlink(missing_ok=True)
        except OSError:
            pass
        logger.error("Stage 5 FFmpeg mux failed (burn_subtitles=%s): %s", options.burn_subtitles, exc)
        raise

    try:
        mux_sig_path.write_text(json.dumps(current_video_sig), encoding="utf-8")
    except Exception:
        pass

    if options.burn_subtitles and not can_fast_copy_existing_video:
        ass_log_lines = [
            line.strip()
            for line in mux_stderr.splitlines()
            if any(
                marker in line
                for marker in (
                    "Parsed_ass",
                    "Added subtitle file",
                    "fontselect:",
                    "Using font provider",
                    "Shaper:",
                )
            )
        ]
        if ass_log_lines:
            logger.info("Stage 5 libass diagnostics:\n  %s", "\n  ".join(ass_log_lines[:12]))
        else:
            logger.warning("Stage 5 burn_subtitles=True completed, but no libass lines appeared in FFmpeg stderr.")

    if on_progress:
        await on_progress(100.0, "Khmer dubbed video and subtitles rendered!")

    return RemixArtifacts(
        dubbed_video_path=dubbed_video_path,
        mixed_audio_path=mixed_audio_wav,
        khmer_vocals_path=khmer_vocals_wav,
        srt_path=srt_path,
        ass_path=ass_path,
    )


# Alias for external callers referencing Stage 5 remixing & muxing
run_audio_remixing_and_mux = run_time_alignment_and_remix


_VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".mkv", ".webm"}


def resolve_accompaniment_wav(job_dir: Path, job: Optional[JobState] = None) -> Optional[Path]:
    """Locate the Demucs instrumental/accompaniment stem (`stems/accompaniment.wav` or `stems/background.wav`)."""
    candidates: List[Path] = [
        job_dir / "stems" / "accompaniment.wav",
        job_dir / "stems" / "background.wav",
    ]
    if job is not None and job.artifacts:
        for key in ("instrumental_wav", "background_wav"):
            rel = job.artifacts.get(key)
            if rel:
                candidates.append(job_dir / rel)

    seen: set[Path] = set()
    for cand in candidates:
        try:
            resolved = cand.resolve()
        except OSError:
            continue
        if resolved in seen:
            continue
        seen.add(resolved)
        if resolved.is_file() and resolved.stat().st_size > 44:
            return resolved
    return None


def _resolve_original_video_path(job_dir: Path, job: Optional[JobState] = None) -> Path:
    """Locate the original uploaded video (`original_input.*` / `source_video.*`)."""
    if job is not None and job.artifacts:
        orig_rel = job.artifacts.get("original_video")
        if orig_rel:
            cand = (job_dir / orig_rel).resolve()
            if cand.is_file():
                return cand

    for prefix in ("original_input", "source_video"):
        for cand in sorted(job_dir.glob(f"{prefix}.*")):
            if cand.is_file() and cand.suffix.lower() in _VIDEO_EXTS:
                return cand.resolve()

    raise FileNotFoundError(f"Original source video not found in job directory: {job_dir}")


def _mux_instrumental_only_sync(
    original_video_path: Path,
    accompaniment_wav: Path,
    output_mp4: Path,
    primary_output_mp4: Optional[Path] = None,
    bgm_volume: float = 1.0,
    overlay_audio_wav: Optional[Path] = None,
) -> Tuple[Path, Optional[Path]]:
    """Apply gentle peak limiting to the instrumental BGM/SFX stem (plus optional A2 overlay music/sound)
    and mux onto the original video stream."""
    ffmpeg_bin = resolve_binary("ffmpeg")
    if ffmpeg_bin is None:
        raise FFmpegError("`ffmpeg` was not found; cannot mux instrumental video.")

    if not original_video_path.is_file():
        raise FileNotFoundError(f"Original video file not found: {original_video_path}")
    if not accompaniment_wav.is_file() or accompaniment_wav.stat().st_size <= 44:
        raise FileNotFoundError(f"Instrumental accompaniment stem not found: {accompaniment_wav}")

    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = output_mp4.with_name(f".{output_mp4.stem}_tmp_{int(time.time() * 1000)}.mp4")

    eff_vol = max(0.0, min(2.0, float(bgm_volume)))
    has_overlay = bool(
        overlay_audio_wav is not None
        and overlay_audio_wav.is_file()
        and overlay_audio_wav.stat().st_size > 44
    )

    if has_overlay and overlay_audio_wav is not None:
        inst_fc = (
            f"[1:a]volume={eff_vol:.3f}[bgm_pre];"
            f"[2:a]apad[ovl_pre];"
            f"[bgm_pre][ovl_pre]amix=inputs=2:duration=first:dropout_transition=0,"
            f"volume=2.0,alimiter=limit=0.95:level=0[aout]"
        )
        cmd_copy = [
            ffmpeg_bin,
            "-y",
            "-i",
            str(original_video_path),
            "-i",
            str(accompaniment_wav),
            "-i",
            str(overlay_audio_wav),
            "-filter_complex",
            inst_fc,
            "-map",
            "0:v:0",
            "-map",
            "[aout]",
            "-sn",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            str(TARGET_SR),
            "-ac",
            "2",
            "-movflags",
            "+faststart",
            "-shortest",
            str(tmp_out),
        ]
        cmd_reencode = [
            ffmpeg_bin,
            "-y",
            "-i",
            str(original_video_path),
            "-i",
            str(accompaniment_wav),
            "-i",
            str(overlay_audio_wav),
            "-filter_complex",
            f"[0:v:0]scale=trunc(iw/2)*2:trunc(ih/2)*2[vout];{inst_fc}",
            "-map",
            "[vout]",
            "-map",
            "[aout]",
            "-sn",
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
            "-ac",
            "2",
            "-movflags",
            "+faststart",
            "-shortest",
            str(tmp_out),
        ]
    else:
        af_parts: List[str] = []
        if abs(eff_vol - 1.0) >= 0.005:
            af_parts.append(f"volume={eff_vol:.3f}")
        af_parts.append("alimiter=limit=0.95:level=0")
        af_chain = ",".join(af_parts)

        cmd_copy = [
            ffmpeg_bin,
            "-y",
            "-i",
            str(original_video_path),
            "-i",
            str(accompaniment_wav),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-sn",
            "-c:v",
            "copy",
            "-af",
            af_chain,
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            str(TARGET_SR),
            "-ac",
            "2",
            "-movflags",
            "+faststart",
            "-shortest",
            str(tmp_out),
        ]
        cmd_reencode = [
            ffmpeg_bin,
            "-y",
            "-i",
            str(original_video_path),
            "-i",
            str(accompaniment_wav),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-sn",
            "-vf",
            "scale=trunc(iw/2)*2:trunc(ih/2)*2",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-af",
            af_chain,
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            str(TARGET_SR),
            "-ac",
            "2",
            "-movflags",
            "+faststart",
            "-shortest",
            str(tmp_out),
        ]

    try:
        rc, _, stderr_bytes = _run_cmd_sync(cmd_copy)
        if rc != 0 or not tmp_out.is_file() or tmp_out.stat().st_size == 0:
            logger.warning(
                "Instrumental mux with `-c:v copy` failed (rc=%s); retrying with libx264 re-encode...",
                rc,
            )
            tmp_out.unlink(missing_ok=True)
            rc2, _, stderr_bytes2 = _run_cmd_sync(cmd_reencode)
            if rc2 != 0 or not tmp_out.is_file() or tmp_out.stat().st_size == 0:
                tail = "\n".join(
                    stderr_bytes2.decode("utf-8", errors="replace").strip().splitlines()[-15:]
                )
                raise FFmpegError(f"Instrumental mux failed (exit {rc2}):\n{tail}")

        final_output_mp4 = _finalize_versioned_mp4(
            tmp_out,
            output_mp4,
            cleanup_glob=f"{output_mp4.stem}*{output_mp4.suffix}",
        )
    except Exception:
        try:
            tmp_out.unlink(missing_ok=True)
        except OSError:
            pass
        raise

    final_primary_mp4: Optional[Path] = None
    if primary_output_mp4 is not None and primary_output_mp4.resolve() != final_output_mp4.resolve():
        primary_tmp = primary_output_mp4.with_name(
            f".{primary_output_mp4.stem}_inst_tmp_{int(time.time() * 1000)}.mp4"
        )
        try:
            shutil.copy2(final_output_mp4, primary_tmp)
            final_primary_mp4 = _finalize_versioned_mp4(
                primary_tmp,
                primary_output_mp4,
                cleanup_glob=f"{primary_output_mp4.stem}*{primary_output_mp4.suffix}",
            )
        except Exception:
            try:
                primary_tmp.unlink(missing_ok=True)
            except OSError:
                pass
            raise

    logger.info(
        "Instrumental-only mux complete: %s (stem=%s, overlay=%s, primary_alias=%s)",
        final_output_mp4.name,
        accompaniment_wav.name,
        "yes" if has_overlay else "no",
        final_primary_mp4.name if final_primary_mp4 else "none",
    )
    return final_output_mp4, final_primary_mp4


async def run_instrumental_only_mux(
    job: JobState,
    job_dir: Optional[Path] = None,
    alias_primary_output: Optional[bool] = None,
    on_progress: Optional[ProgressCallback] = None,
    use_job_bgm_options: bool = False,
) -> Path:
    """Mux the separated instrumental/accompaniment stem (plus any A2 overlay audio clips)
    onto the original video into `output_instrumental.mp4`.

    When `alias_primary_output` is True (default for `remove_vocals_only=True` jobs), also copies
    `output_instrumental.mp4` to `dubbed_khmer.mp4` and sets `job.artifacts['dubbed_video']` so the
    Studio video player and primary `.MP4` export work immediately.
    """
    if job_dir is not None:
        resolved_dir = Path(job_dir).resolve()
    elif hasattr(job, "job_dir") and getattr(job, "job_dir"):
        resolved_dir = Path(getattr(job, "job_dir")).resolve()
    else:
        resolved_dir = (settings.workspace_dir / job.job_id).resolve()

    accompaniment_wav = resolve_accompaniment_wav(resolved_dir, job)
    if accompaniment_wav is None:
        raise FileNotFoundError(
            "Instrumental stem (`stems/accompaniment.wav` / `stems/background.wav`) not found. "
            "Stage 1 stem separation must complete first."
        )

    original_video_path = _resolve_original_video_path(resolved_dir, job)
    output_mp4 = resolved_dir / "output_instrumental.mp4"

    should_alias = (
        bool(job.options.remove_vocals_only)
        if alias_primary_output is None
        else bool(alias_primary_output)
    )
    primary_output_mp4 = (resolved_dir / "dubbed_khmer.mp4") if should_alias else None

    if on_progress:
        await on_progress(82.0, "Muxing vocal-free instrumental audio (BGM/SFX) onto original video...")

    bgm_vol = (
        (0.0 if job.options.bgm_muted else float(job.options.bgm_volume))
        if use_job_bgm_options
        else 1.0
    )

    overlay_temp_path = resolved_dir / "stems" / "overlay_audio_inst_master.wav"
    overlay_mix_wav: Optional[Path] = None
    try:
        if job.overlay_audio_clips:
            bg_info = await asyncio.to_thread(sf.info, str(accompaniment_wav))
            total_dur = max(float(job.video_duration_sec or 0.0), float(bg_info.duration), 1.0)
            overlay_mix_wav = await asyncio.to_thread(
                _assemble_overlay_audio_sync,
                job.overlay_audio_clips,
                total_dur,
                resolved_dir,
                overlay_temp_path,
            )

        final_output_mp4, final_primary_mp4 = await asyncio.to_thread(
            _mux_instrumental_only_sync,
            original_video_path,
            accompaniment_wav,
            output_mp4,
            primary_output_mp4,
            bgm_vol,
            overlay_mix_wav,
        )
    finally:
        overlay_temp_path.unlink(missing_ok=True)

    job.artifacts["instrumental_mp4"] = final_output_mp4.relative_to(resolved_dir).as_posix()
    job.artifacts["instrumental_wav"] = accompaniment_wav.relative_to(resolved_dir).as_posix()
    if should_alias and final_primary_mp4 is not None:
        rel_primary = final_primary_mp4.relative_to(resolved_dir).as_posix()
        job.artifacts["dubbed_video"] = rel_primary
        job.output_video_relpath = rel_primary

    if on_progress:
        await on_progress(100.0, "Instrumental video ready (vocals removed)")

    return final_output_mp4
