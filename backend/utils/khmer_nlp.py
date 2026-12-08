"""Khmer script phonological cluster estimation, duration fitting, and SRT/ASS subtitle builders."""

from __future__ import annotations

import re
from typing import Iterable, List

from backend.models import TranscriptSegment

# Unicode ranges for Khmer script (U+1780..U+17FF)
# Base consonants: U+1780 - U+17A2
# Independent vowels: U+17A3 - U+17B3
# Coeng (subscript sign `្`): U+17D2 (joins next consonant to current cluster, NOT a new syllable)
KHMER_COENG = "\u17d2"


def count_khmer_syllable_clusters(text: str) -> int:
    """Estimate spoken Khmer syllable count from Khmer script + embedded Latin/digits.

    In Khmer orthography, a syllable typically begins with a base consonant (U+1780..U+17A2)
    or independent vowel (U+17A3..U+17B3), UNLESS that consonant is immediately preceded by
    Coeng (`្`, U+17D2), which makes it a subscript consonant belonging to the same onset cluster
    (e.g. `ស្ត្រី` has 3 consonants joined by 2 Coeng signs -> 1 spoken syllable, not 3).
    """
    if not text:
        return 0

    cleaned = text.strip()
    if not cleaned:
        return 0

    clusters = 0
    prev_char = ""
    for ch in cleaned:
        code = ord(ch)
        is_base_consonant = 0x1780 <= code <= 0x17A2
        is_indep_vowel = 0x17A3 <= code <= 0x17B3

        if is_base_consonant:
            if prev_char != KHMER_COENG:
                clusters += 1
        elif is_indep_vowel:
            clusters += 1
        prev_char = ch

    # ~32% of non-Coeng base consonants act as unreleased syllable codas rather than new syllable nuclei.
    khmer_syllables = round(clusters * 0.68)

    # Account for embedded numbers or English/Chinese loan tokens
    latin_or_num_tokens = re.findall(r"[A-Za-z0-9]+", cleaned)
    loan_syllables = sum(max(1, len(tok) // 3) for tok in latin_or_num_tokens)

    total = khmer_syllables + loan_syllables
    if total == 0 and len(cleaned) > 0:
        cjk_chars = re.findall(r"[\u4e00-\u9fff]", cleaned)
        total = len(cjk_chars)
    return max(1, total) if cleaned else 0


def estimate_khmer_spoken_duration(
    km_text: str,
    syllables_per_sec: float = 4.5,
    speed: float = 1.0,
) -> float:
    """Estimate natural spoken duration (seconds) for a Khmer line including micro-pauses & speed."""
    if not km_text or not km_text.strip():
        return 0.0
    syllables = count_khmer_syllable_clusters(km_text)
    pause_marks = len(re.findall(r"[។៕,?!;]+|\s{2,}", km_text.strip()))
    raw_est = (syllables / max(2.0, syllables_per_sec)) + (pause_marks * 0.12)
    spd = max(0.80, min(1.30, float(speed or 1.0)))
    return round(raw_est / spd, 3)


def format_srt_timestamp(seconds: float) -> str:
    """Format seconds to standard SRT timestamp `HH:MM:SS,mmm`."""
    ms_total = max(0, int(round(seconds * 1000)))
    hours, rem = divmod(ms_total, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def format_ass_timestamp(seconds: float) -> str:
    """Format seconds to Advanced SubStation Alpha timestamp `H:MM:SS.cc`."""
    cs_total = max(0, int(round(seconds * 100)))
    hours, rem = divmod(cs_total, 360_000)
    minutes, rem = divmod(rem, 6_000)
    secs, centis = divmod(rem, 100)
    return f"{hours:d}:{minutes:02d}:{secs:02d}.{centis:02d}"


def generate_srt_content(segments: Iterable[TranscriptSegment], bilingual: bool = False) -> str:
    """Build UTF-8 `.srt` subtitle content sorted chronologically from timeline segments."""
    ordered = sorted(segments, key=lambda s: s.start)
    blocks: List[str] = []
    for seg in ordered:
        km = (seg.km_text or "").strip()
        if not km:
            continue
        text = km
        src = (seg.source_text or seg.zh_text or "").strip()
        if bilingual and src:
            text = f"{km}\n{src}"
        cue_idx = len(blocks) + 1
        start_ts = format_srt_timestamp(seg.start)
        end_ts = format_srt_timestamp(max(seg.start + 0.1, seg.end))
        blocks.append(f"{cue_idx}\n{start_ts} --> {end_ts}\n{text}")
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def _escape_ass_text(text: str) -> str:
    """Escape special ASS override braces and convert newlines to `\\N`."""
    escaped = text.replace("{", "(").replace("}", ")")
    escaped = escaped.replace("\r\n", "\n").replace("\n", r"\N")
    return escaped


def generate_ass_content(
    segments: Iterable[TranscriptSegment],
    video_width: int = 1920,
    video_height: int = 1080,
    font_name: str = "Noto Sans Khmer",
) -> str:
    """Generate a libass-ready `.ass` subtitle sheet optimized for Khmer vowel/subscript stacking."""
    play_res_x = video_width if video_width > 0 else 1920
    play_res_y = video_height if video_height > 0 else 1080

    is_portrait = play_res_y > play_res_x
    base_dim = play_res_x if is_portrait else play_res_y
    font_size = max(28, int(round(base_dim * (0.048 if is_portrait else 0.052))))
    outline = max(2, int(round(font_size * 0.07)))
    margin_v = max(36, int(round(play_res_y * (0.09 if is_portrait else 0.055))))
    margin_lr = max(32, int(round(play_res_x * 0.06)))

    safe_font_name = (font_name or "Noto Sans Khmer").replace(",", " ").strip()
    header = f"""[Script Info]
; Generated by KhmerDub Studio
ScriptType: v4.00+
PlayResX: {play_res_x}
PlayResY: {play_res_y}
WrapStyle: 0
ScaledBorderAndShadow: yes
YCbCr Matrix: TV.709

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: KhmerDefault,{safe_font_name},{font_size},&H00FFFFFF,&H0000FFFF,&H00141414,&H80000000,0,0,0,0,100,100,0,0,1,{outline},1,2,{margin_lr},{margin_lr},{margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = [header.rstrip("\n")]
    for seg in sorted(segments, key=lambda s: s.start):
        km = (seg.km_text or "").strip()
        if not km:
            continue
        start_ass = format_ass_timestamp(seg.start)
        end_ass = format_ass_timestamp(max(seg.start + 0.1, seg.end))
        safe_speaker = (seg.speaker_id or "SPEAKER_00").replace(",", "_")
        safe_text = _escape_ass_text(km)
        lines.append(f"Dialogue: 0,{start_ass},{end_ass},KhmerDefault,{safe_speaker},0,0,0,,{safe_text}")

    return "\n".join(lines) + "\n"
