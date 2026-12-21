"""Stage 3: Export Stage 2 ASR Transcript to .SRT (No Auto-Translation) & External .SRT Importer."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

from backend.config import settings
from backend.models import (
    EmotionEnum,
    TranscriptSegment,
    TranslationToneEnum,
    normalize_emotion,
)
from backend.utils.khmer_nlp import (
    count_khmer_syllable_clusters,
    estimate_khmer_spoken_duration,
    generate_srt_content,
)
from backend.utils.logging_utils import get_logger

logger = get_logger("dubstudio.stage3_srt")

ProgressCallback = Callable[[float, str], Awaitable[None]]

_SRT_TIMESTAMP_RE = re.compile(
    r"(?P<sh>\d{1,2}):(?P<sm>\d{2}):(?P<ss>\d{2})[,.](?P<sms>\d{1,3})"
    r"\s*-->\s*"
    r"(?P<eh>\d{1,2}):(?P<em>\d{2}):(?P<es>\d{2})[,.](?P<ems>\d{1,3})"
)
_HTML_OR_ASS_TAG_RE = re.compile(r"<[^>]+>|\{\\[^}]+\}")
_KHMER_SCRIPT_RE = re.compile(r"[\u1780-\u17FF]")
_KHMER_DIGITS_TRANS = str.maketrans("០១២៣៤៥៦៧៨៩", "0123456789")

# Target spoken Khmer dubbing cadence (syllables per second) for natural lip-sync without Stage 5 clipping
TARGET_KHMER_SYL_PER_SEC_MIN = 4.5
TARGET_KHMER_SYL_PER_SEC_MAX = 5.5

_KHMER_ONES = ["សូន្យ", "មួយ", "ពីរ", "បី", "បួន", "ប្រាំ", "ប្រាំមួយ", "ប្រាំពីរ", "ប្រាំបី", "ប្រាំបួន"]
_KHMER_TENS = ["", "ដប់", "ម្ភៃ", "សាមសិប", "សែសិប", "ហាសិប", "ហុកសិប", "ចិតសិប", "ប៉ែតសិប", "កៅសិប"]


def _khmer_int_to_words(n: int) -> str:
    """Convert a non-negative integer into natural spoken Khmer words for clean TTS pronunciation."""
    if n < 0:
        return "ដក" + _khmer_int_to_words(-n)
    if n < 10:
        return _KHMER_ONES[n]
    if n < 100:
        tens, rem = divmod(n, 10)
        return _KHMER_TENS[tens] + (_KHMER_ONES[rem] if rem else "")
    if n < 1000:
        hundreds, rem = divmod(n, 100)
        return _KHMER_ONES[hundreds] + "រយ" + (_khmer_int_to_words(rem) if rem else "")
    if n < 10_000:
        thousands, rem = divmod(n, 1000)
        return _KHMER_ONES[thousands] + "ពាន់" + (_khmer_int_to_words(rem) if rem else "")
    if n < 100_000:
        ten_thousands, rem = divmod(n, 10_000)
        return _KHMER_ONES[ten_thousands] + "ម៉ឺន" + (_khmer_int_to_words(rem) if rem else "")
    if n < 1_000_000:
        hundred_thousands, rem = divmod(n, 100_000)
        return _KHMER_ONES[hundred_thousands] + "សែន" + (_khmer_int_to_words(rem) if rem else "")
    millions, rem = divmod(n, 1_000_000)
    return _khmer_int_to_words(millions) + "លាន" + (_khmer_int_to_words(rem) if rem else "")


def normalize_khmer_dub_text(text: str) -> str:
    """Clean Khmer dubbing text: convert raw digits in Khmer lines to spoken Khmer words and tidy punctuation/spaces."""
    cleaned = re.sub(r"\s+", " ", (text or "").strip())
    if not cleaned or not _KHMER_SCRIPT_RE.search(cleaned):
        return cleaned

    def _replace_number(match: re.Match[str]) -> str:
        raw_num = match.group("num").translate(_KHMER_DIGITS_TRANS).replace(",", "")
        pct = bool(match.group("pct"))
        if "." in raw_num:
            int_part, frac_part = raw_num.split(".", 1)
            try:
                spoken = _khmer_int_to_words(int(int_part or "0"))
                frac_words = "".join(_KHMER_ONES[int(ch)] for ch in frac_part if ch.isdigit())
                spoken = f"{spoken}ក្បៀស{frac_words}" if frac_words else spoken
            except ValueError:
                return match.group(0)
        else:
            try:
                val = int(raw_num)
                if val > 999_999_999:
                    return match.group(0)
                spoken = _khmer_int_to_words(val)
            except ValueError:
                return match.group(0)
        return f"{spoken}ភាគរយ" if pct else spoken

    cleaned = re.sub(
        r"(?P<num>(?:[0-9០-៩]+(?:,[0-9០-៩]{3})*|[0-9០-៩]+)(?:\.[0-9០-៩]+)?)(?:\s*(?P<pct>%))?",
        _replace_number,
        cleaned,
    )
    # Tidy breathing spaces around expressive punctuation (`?`, `!`, `...`, `។`)
    cleaned = re.sub(r"\s+([?!។,])", r"\1", cleaned)
    cleaned = re.sub(r"([?!។])(?=[\u1780-\u17FF])", r"\1 ", cleaned)
    cleaned = re.sub(r"\.{3,}", "...", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def infer_segment_prosody_from_text(
    text: str,
    tone: TranslationToneEnum = TranslationToneEnum.CONVERSATIONAL,
) -> Tuple[EmotionEnum, float]:
    """Infer natural `(emotion, expressiveness)` (`0.35`..`0.90`) from dialogue text & punctuation cues."""
    txt = (text or "").strip()
    if not txt:
        return EmotionEnum.NEUTRAL, 0.48

    low = txt.lower()
    if any(tok in txt for tok in ("ស្ងាត់", "កុំមាត់", "ខ្សឹប", "សំឡេងតិច")) or "(whisper" in low:
        return EmotionEnum.WHISPER, 0.50
    if any(tok in txt for tok in ("សម្លាប់", "ឆ្កួត", "ហ៊ានណាស់", "ថោកទាប", "ឈប់ភ្លាម", "ចេញទៅ", "ងាប់ទៅ", "កំហឹង")):
        return EmotionEnum.DRAMATIC, 0.84
    if any(tok in txt for tok in ("សុំទោស", "យំ", "ឈឺចាប់", "សោកស្ដាយ", "អាណិត", "បាត់បង់", "ស្លាប់ហើយ")):
        return EmotionEnum.SAD, 0.62
    if any(tok in txt for tok in ("ខ្លាច", "ភ័យ", "ជួយផង", "រត់ទៅ", "គ្រោះថ្នាក់")):
        return EmotionEnum.DRAMATIC, 0.74
    if any(tok in txt for tok in ("ហាហា", "សប្បាយ", "អស្ចារ្យ", "ល្អណាស់", "អរគុណ", "ជោគជ័យ", "សើច")):
        return EmotionEnum.HAPPY, 0.72
    if any(tok in txt for tok in ("ប្រយ័ត្ន", "ត្រូវតែ", "សំខាន់", "ចាំទុក", "បញ្ជា", "ការពិត")):
        return EmotionEnum.SERIOUS, 0.52

    if "!" in txt or "！" in txt:
        if "?" in txt or "？" in txt:
            return EmotionEnum.DRAMATIC, 0.80
        return EmotionEnum.EXCITED if tone == TranslationToneEnum.ENERGETIC else EmotionEnum.DRAMATIC, 0.76
    if "..." in txt or "…" in txt:
        return EmotionEnum.SERIOUS, 0.45
    if "?" in txt or "？" in txt:
        return EmotionEnum.NEUTRAL, 0.60

    return EmotionEnum.NEUTRAL, round(
        min(0.90, max(0.35, _default_expressiveness_for_emotion(EmotionEnum.NEUTRAL, tone))), 2
    )


class TranslationConfigError(RuntimeError):
    """Kept for backward compatibility with existing pipeline imports."""


async def unload_local_llm_from_vram(client: Optional[Any] = None) -> None:
    """No-op kept for backward compatibility (Stage 3 no longer loads any LLM)."""
    return None


def _default_expressiveness_for_emotion(emo: EmotionEnum, tone: TranslationToneEnum) -> float:
    base = {
        EmotionEnum.NEUTRAL: 0.48,
        EmotionEnum.SERIOUS: 0.45,
        EmotionEnum.SAD: 0.58,
        EmotionEnum.WHISPER: 0.52,
        EmotionEnum.HAPPY: 0.68,
        EmotionEnum.DRAMATIC: 0.76,
        EmotionEnum.EXCITED: 0.82,
    }.get(emo, 0.5)

    if tone == TranslationToneEnum.ENERGETIC:
        base = min(0.90, base + 0.1)
    elif tone == TranslationToneEnum.FORMAL:
        base = max(0.35, base - 0.1)
    return round(min(0.90, max(0.35, base)), 2)


def _format_srt_timestamp(seconds: float) -> str:
    ms_total = max(0, int(round(float(seconds) * 1000)))
    hours, rem = divmod(ms_total, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def _ts_to_seconds(h: str, m: str, s: str, ms: str) -> float:
    frac = int(ms.ljust(3, "0")[:3]) / 1000.0
    return int(h) * 3600 + int(m) * 60 + int(s) + frac


def export_stage2_srt_content(segments: List[TranscriptSegment]) -> str:
    """Build standard UTF-8 .SRT text directly from Stage 2 source transcript segments."""
    blocks: List[str] = []
    for idx, seg in enumerate(segments, start=1):
        start_ts = _format_srt_timestamp(seg.start)
        end_ts = _format_srt_timestamp(max(seg.end, seg.start + 0.15))
        text = (seg.source_text or getattr(seg, "zh_text", "") or seg.km_text or "").strip()
        if not text:
            continue
        blocks.append(f"{idx}\n{start_ts} --> {end_ts}\n{text}")
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def parse_srt_content(srt_text: str) -> List[Dict[str, Any]]:
    """Parse external UTF-8 .SRT content into a sorted list of `{index, start, end, text}` cues."""
    cleaned = (srt_text or "").lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not cleaned:
        return []

    raw_blocks = re.split(r"\n\s*\n+", cleaned)
    cues: List[Dict[str, Any]] = []

    for block in raw_blocks:
        lines = [ln.strip() for ln in block.split("\n") if ln.strip()]
        if not lines:
            continue

        ts_idx = -1
        ts_match: Optional[re.Match[str]] = None
        for i, ln in enumerate(lines):
            m = _SRT_TIMESTAMP_RE.search(ln)
            if m:
                ts_idx = i
                ts_match = m
                break

        if ts_match is None:
            continue

        start = _ts_to_seconds(
            ts_match.group("sh"),
            ts_match.group("sm"),
            ts_match.group("ss"),
            ts_match.group("sms"),
        )
        end = _ts_to_seconds(
            ts_match.group("eh"),
            ts_match.group("em"),
            ts_match.group("es"),
            ts_match.group("ems"),
        )
        if end <= start:
            end = round(start + 0.5, 3)

        text_lines = lines[ts_idx + 1 :]
        raw_text = " ".join(text_lines)
        raw_text = _HTML_OR_ASS_TAG_RE.sub("", raw_text)
        text = re.sub(r"\s+", " ", raw_text).strip()
        if not text:
            continue

        cues.append(
            {
                "index": len(cues) + 1,
                "start": round(start, 3),
                "end": round(end, 3),
                "text": text,
            }
        )

    cues.sort(key=lambda c: (c["start"], c["end"]))
    for i, cue in enumerate(cues, start=1):
        cue["index"] = i
    return cues


def _find_best_matching_segment(
    cue_start: float,
    cue_end: float,
    existing_segments: List[TranscriptSegment],
) -> Optional[TranscriptSegment]:
    """Match an imported SRT cue to the best overlapping (or nearest) Stage 2 segment."""
    if not existing_segments:
        return None

    best_seg: Optional[TranscriptSegment] = None
    best_overlap = 0.0
    for seg in existing_segments:
        overlap = min(seg.end, cue_end) - max(seg.start, cue_start)
        if overlap > best_overlap:
            best_overlap = overlap
            best_seg = seg

    if best_seg is not None:
        return best_seg

    cue_mid = (cue_start + cue_end) / 2.0
    return min(
        existing_segments,
        key=lambda seg: abs(((seg.start + seg.end) / 2.0) - cue_mid),
    )


def _build_transcript_segment(fields: Dict[str, Any]) -> TranscriptSegment:
    """Safely instantiate `TranscriptSegment` across Pydantic v1/v2 schemas."""
    allowed = getattr(TranscriptSegment, "model_fields", None) or getattr(
        TranscriptSegment, "__fields__", None
    )
    if isinstance(allowed, dict):
        filtered = {k: v for k, v in fields.items() if k in allowed}
        return TranscriptSegment(**filtered)
    return TranscriptSegment(**fields)


def _clear_stale_tts_paths(seg: TranscriptSegment) -> None:
    """Clear old synthesized audio paths so Stage 4 regenerates audio for newly imported text."""
    for attr in (
        "raw_tts_audio_relpath",
        "tts_audio_relpath",
        "aligned_audio_relpath",
        "tts_duration_sec",
        "applied_atempo",
        "waveform_peaks",
    ):
        if hasattr(seg, attr):
            setattr(seg, attr, None)


def save_editable_script_artifacts(
    segments: List[TranscriptSegment],
    job_dir: Path,
    srt_segments: Optional[List[TranscriptSegment]] = None,
) -> Tuple[Path, Path]:
    """Persist structured JSON (`script_segments.json`) and UTF-8 `subtitles_km.srt`.

    When no `km_text` has been imported yet (freshly extracted Stage 2 segments with `km_text == ""`),
    writes Stage 2 source lines to `subtitles_km.srt` so the Export `.SRT` button exports the
    timestamped transcript immediately for external translation.
    """
    script_json_path = job_dir / "script_segments.json"
    srt_path = job_dir / "subtitles_km.srt"

    rows = [
        {
            "id": seg.id,
            "start": seg.start,
            "end": seg.end,
            "orig_start": seg.orig_start if seg.orig_start is not None else seg.start,
            "orig_end": seg.orig_end if seg.orig_end is not None else seg.end,
            "fade_in_sec": seg.fade_in_sec,
            "fade_out_sec": seg.fade_out_sec,
            "speaker_id": seg.speaker_id,
            "source_lang": seg.source_lang,
            "source_text": seg.source_text or getattr(seg, "zh_text", ""),
            "km_text": seg.km_text,
            "voice_profile": seg.voice_profile,
            "emotion": seg.emotion.value if isinstance(seg.emotion, EmotionEnum) else str(seg.emotion),
            "inferred_gender": seg.inferred_gender,
            "inferred_age": seg.inferred_age,
            "suggested_character": seg.suggested_character,
            "pitch_semitones": seg.pitch_semitones,
            "speed": seg.speed,
            "expressiveness": seg.expressiveness,
            "gain_db": seg.gain_db,
            "est_km_duration": seg.est_km_duration,
        }
        for seg in segments
    ]
    script_json_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    srt_source = srt_segments if srt_segments is not None else segments
    has_khmer_lines = any((s.km_text or "").strip() for s in srt_source)
    srt_content = (
        generate_srt_content(srt_source, bilingual=False)
        if has_khmer_lines
        else export_stage2_srt_content(srt_source)
    )
    srt_path.write_text(srt_content, encoding="utf-8")
    return script_json_path, srt_path


def import_srt_to_segments(
    srt_text: str,
    existing_segments: Optional[List[TranscriptSegment]] = None,
    job_dir: Optional[Path] = None,
    default_speaker_id: str = "SPEAKER_00",
    default_source_lang: str = "zh",
    preserve_timing: bool = False,
) -> List[TranscriptSegment]:
    """Import an external .SRT string into `TranscriptSegment` items and persist job artifacts.

    - If line count matches `existing_segments`, maps 1-to-1 while preserving `speaker_id`,
      `orig_start`, `orig_end`, and `voice_profile` so Stage 4 slices the exact original audio.
    - If line count differs, rebuilds timeline cues from the .SRT and inherits speaker/voice/orig
      timestamps from the closest overlapping Stage 2 segment.
    """
    cues = parse_srt_content(srt_text)
    if not cues:
        raise ValueError("Invalid or empty .SRT file: no valid subtitle timestamps/lines found.")

    base_segments = list(existing_segments or [])
    result: List[TranscriptSegment] = []

    if base_segments and len(cues) == len(base_segments):
        for seg, cue in zip(base_segments, cues):
            if seg.orig_start is None:
                seg.orig_start = seg.start
            if seg.orig_end is None:
                seg.orig_end = seg.end
            if not preserve_timing:
                seg.start = cue["start"]
                seg.end = cue["end"]
            seg.km_text = normalize_khmer_dub_text(cue["text"])
            if seg.emotion == EmotionEnum.NEUTRAL:
                inferred_emo, inferred_exp = infer_segment_prosody_from_text(seg.km_text)
                seg.emotion = inferred_emo
                seg.expressiveness = inferred_exp
            seg.est_km_duration = estimate_khmer_spoken_duration(
                seg.km_text,
                settings.khmer_syllables_per_sec,
                speed=seg.speed,
            )
            _clear_stale_tts_paths(seg)
            result.append(seg)
    else:
        matched_refs = [
            _find_best_matching_segment(cue["start"], cue["end"], base_segments)
            for cue in cues
        ]
        ref_use_counts: Dict[int, int] = {}
        for ref in matched_refs:
            if ref is not None:
                ref_use_counts[id(ref)] = ref_use_counts.get(id(ref), 0) + 1

        for idx, (cue, ref) in enumerate(zip(cues, matched_refs), start=1):
            speaker_id = ref.speaker_id if ref else default_speaker_id
            source_lang = ref.source_lang if ref else default_source_lang
            source_text = (
                (ref.source_text or getattr(ref, "zh_text", "")) if ref else cue["text"]
            )
            voice_profile = ref.voice_profile if ref else "clone"
            cleaned_km = normalize_khmer_dub_text(cue["text"])
            inferred_emo, inferred_exp = infer_segment_prosody_from_text(cleaned_km)
            if ref and ref.emotion != EmotionEnum.NEUTRAL:
                emotion = ref.emotion
                expressiveness = ref.expressiveness
            else:
                emotion = inferred_emo
                expressiveness = inferred_exp
            pitch_semitones = ref.pitch_semitones if ref else 0.0
            speed = ref.speed if ref else 1.0
            gain_db = ref.gain_db if ref else 0.0
            fade_in_sec = ref.fade_in_sec if ref else 0.015
            fade_out_sec = ref.fade_out_sec if ref else 0.02

            # Preserve exact original Stage 2 audio boundaries when a cue maps cleanly to a Stage 2 segment.
            has_overlap = bool(
                ref is not None and (min(ref.end, cue["end"]) - max(ref.start, cue["start"]) > 0.0)
            )
            if ref is not None and has_overlap and ref_use_counts.get(id(ref), 0) == 1:
                orig_start = ref.orig_start if ref.orig_start is not None else ref.start
                orig_end = ref.orig_end if ref.orig_end is not None else ref.end
            else:
                orig_start = cue["start"]
                orig_end = cue["end"]

            est_dur = estimate_khmer_spoken_duration(
                cleaned_km,
                settings.khmer_syllables_per_sec,
                speed=speed,
            )
            seg_obj = _build_transcript_segment(
                {
                    "id": idx,
                    "start": cue["start"],
                    "end": cue["end"],
                    "orig_start": orig_start,
                    "orig_end": orig_end,
                    "speaker_id": speaker_id,
                    "source_lang": source_lang,
                    "source_text": source_text,
                    "zh_text": source_text,
                    "km_text": cleaned_km,
                    "voice_profile": voice_profile,
                    "emotion": emotion,
                    "inferred_gender": ref.inferred_gender if ref else None,
                    "inferred_age": ref.inferred_age if ref else None,
                    "suggested_character": ref.suggested_character if ref else None,
                    "pitch_semitones": pitch_semitones,
                    "speed": speed,
                    "expressiveness": expressiveness,
                    "gain_db": gain_db,
                    "fade_in_sec": fade_in_sec,
                    "fade_out_sec": fade_out_sec,
                    "est_km_duration": est_dur,
                }
            )
            result.append(seg_obj)

    if job_dir is not None:
        (job_dir / "imported_subtitles.srt").write_text(srt_text, encoding="utf-8")
        save_editable_script_artifacts(result, job_dir)

    logger.info("Imported %d segment(s) from external .SRT.", len(result))
    return result


def import_srt_file(
    srt_path: Path,
    existing_segments: Optional[List[TranscriptSegment]] = None,
    job_dir: Optional[Path] = None,
    default_speaker_id: str = "SPEAKER_00",
    default_source_lang: str = "zh",
    preserve_timing: bool = False,
) -> List[TranscriptSegment]:
    """Read an external .SRT file from disk and import it into `TranscriptSegment` items."""
    raw_bytes = Path(srt_path).read_bytes()
    try:
        srt_text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        srt_text = raw_bytes.decode("utf-8", errors="replace")

    return import_srt_to_segments(
        srt_text=srt_text,
        existing_segments=existing_segments,
        job_dir=job_dir,
        default_speaker_id=default_speaker_id,
        default_source_lang=default_source_lang,
        preserve_timing=preserve_timing,
    )


async def run_duration_aware_translation(
    segments: List[TranscriptSegment],
    job_dir: Path,
    tone: TranslationToneEnum = TranslationToneEnum.CONVERSATIONAL,
    on_progress: Optional[ProgressCallback] = None,
) -> List[TranscriptSegment]:
    """No-op passthrough for External .SRT Translation (zero LLM/API calls, zero VRAM usage).

    Preserves `seg.km_text` as-is (leaving `""` when untranslated), exports `subtitles_stage2.srt`,
    and saves `script_segments.json` + `subtitles_km.srt`.
    """
    total = len(segments)

    for seg in segments:
        final_emo = seg.emotion if isinstance(seg.emotion, EmotionEnum) else EmotionEnum.NEUTRAL
        seg.emotion = final_emo
        seg.expressiveness = _default_expressiveness_for_emotion(final_emo, tone)
        seg.est_km_duration = estimate_khmer_spoken_duration(
            seg.km_text,
            settings.khmer_syllables_per_sec,
            speed=seg.speed,
        )

    stage2_srt_path = job_dir / "subtitles_stage2.srt"
    stage2_srt_path.write_text(export_stage2_srt_content(segments), encoding="utf-8")
    save_editable_script_artifacts(segments, job_dir)

    logger.info(
        "External SRT passthrough exported %d segment(s) to %s & subtitles_km.srt (LLM skipped).",
        total,
        stage2_srt_path.name,
    )

    if on_progress:
        await on_progress(
            100.0,
            f"Exported {total} line(s) to .SRT from Stage 2. Ready to download or import external .SRT.",
        )

    return segments


run_khmer_translation = run_duration_aware_translation