"""Khmer script phonological cluster estimation, duration fitting, and SRT/ASS subtitle builders."""

from __future__ import annotations

import os
import re
import shutil
import struct
import subprocess
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from backend.models import TranscriptSegment
from backend.utils.logging_utils import get_logger

logger = get_logger("dubstudio.khmer_nlp")

# Prioritized fallback list of fonts known to support Khmer Unicode (U+1780..U+17FF)
KHMER_FONT_FALLBACKS: Tuple[str, ...] = (
    "Noto Sans Khmer",
    "Khmer OS Battambang",
    "Khmer OS",
    "Khmer OS System",
    "Khmer UI",
    "Leelawadee UI",
    "DaunPenh",
    "Battambang",
    "Kantumruy",
    "Hanuman",
    "Siemreap",
    "Noto Serif Khmer",
    "MoolBoran",
)

# Unicode ranges for Khmer script (U+1780..U+17FF)
# Base consonants: U+1780 - U+17A2
# Independent vowels: U+17A3 - U+17B3
# Coeng (subscript sign `្`): U+17D2 (joins next consonant to current cluster, NOT a new syllable)
KHMER_COENG = "\u17d2"

# Zero-width & invisible formatting characters common in Khmer subtitles that trigger TTS EOS/token loops
_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff\u00ad]+")
_ALT_SPACES_RE = re.compile(r"[\u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000\t\r\n]+")
# Decorative symbols / brackets / quotes not pronounced in speech (keep `ៗ` U+17D7 repetition sign!)
_DECORATIVE_TTS_SYMBOLS_RE = re.compile(
    r"[♪♫♬♩★☆•·▪▫●○◆◇■□※†‡《》【】「」『』\[\]()（）«»\"'“”‘’`~^*_|\\<>]+"
)
_LEADING_TTS_PUNCT_RE = re.compile(r"^[\s\-–—－,.;:!?។៕៖៘៙៚…]+")
_TRAILING_TTS_STOP_RE = re.compile(r"[\s\-–—－,.;:។៕៖៘៙៚…]+$")
_MULTI_KHMER_STOP_RE = re.compile(r"[។៕៖៘]+")
_ELLIPSIS_OR_DASH_RE = re.compile(r"(?:\.{2,}|…+|[–—]{1,})")
_MULTI_BANG_RE = re.compile(r"[!！]{2,}")
_MULTI_QUEST_RE = re.compile(r"[?？]{2,}")
_MULTI_COMMA_RE = re.compile(r"[,،、;；:：]{2,}")
_MULTI_SPACE_RE = re.compile(r"\s{2,}")


def sanitize_khmer_text_for_tts(text: str) -> str:
    """Sanitize Khmer subtitle text before VoxCPM2 inference to prevent EOS/tokenization loops.

    - Normalizes Unicode to NFC and strips zero-width characters (ZWSP/ZWNJ/ZWJ/BOM/soft-hyphen).
    - Removes decorative brackets, quotes, music notes, and stray parentheses (which VoxCPM2 could
      misinterpret as inline style instructions).
    - Collapses repeated punctuation/whitespace and strips trailing Khmer/ASCII full stops (`។`, `៕`, `.`, `…`)
      while preserving Khmer repetition sign (`ៗ`) and natural internal clause pauses.
    """
    raw = text or ""
    if not raw.strip():
        return ""

    cleaned = unicodedata.normalize("NFC", raw)
    cleaned = _ZERO_WIDTH_RE.sub("", cleaned)
    cleaned = "".join(ch for ch in cleaned if unicodedata.category(ch) not in {"Cc", "Cf"})
    cleaned = _ALT_SPACES_RE.sub(" ", cleaned)
    cleaned = _DECORATIVE_TTS_SYMBOLS_RE.sub(" ", cleaned)
    cleaned = _ELLIPSIS_OR_DASH_RE.sub(" ", cleaned)
    cleaned = _MULTI_BANG_RE.sub("!", cleaned)
    cleaned = _MULTI_QUEST_RE.sub("?", cleaned)
    cleaned = _MULTI_COMMA_RE.sub(", ", cleaned)
    # Replace internal Khmer sentence stops with a light pause space; strip trailing stops completely
    cleaned = _MULTI_KHMER_STOP_RE.sub(" ", cleaned)
    cleaned = _LEADING_TTS_PUNCT_RE.sub("", cleaned)
    cleaned = _TRAILING_TTS_STOP_RE.sub("", cleaned)
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned).strip()

    if not cleaned:
        fallback = _ZERO_WIDTH_RE.sub("", unicodedata.normalize("NFC", raw))
        return " ".join(fallback.split())
    return cleaned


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
    """Build non-overlapping UTF-8 `.srt` subtitle content sorted chronologically from timeline segments."""
    ordered = [
        s for s in sorted(segments, key=lambda s: (float(s.start), float(s.end)))
        if (s.km_text or "").strip()
    ]
    blocks: List[str] = []
    for idx, seg in enumerate(ordered):
        km = (seg.km_text or "").strip()
        text = km
        src = (seg.source_text or seg.zh_text or "").strip()
        if bilingual and src:
            text = f"{km}\n{src}"
        start_sec = max(0.0, float(seg.start))
        end_sec = max(start_sec + 0.1, float(seg.end))
        if idx + 1 < len(ordered):
            next_start = max(0.0, float(ordered[idx + 1].start))
            if next_start > start_sec + 0.05:
                end_sec = min(end_sec, next_start)
        cue_idx = len(blocks) + 1
        start_ts = format_srt_timestamp(start_sec)
        end_ts = format_srt_timestamp(end_sec)
        blocks.append(f"{cue_idx}\n{start_ts} --> {end_ts}\n{text}")
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def _normalize_font_key(name: str) -> str:
    """Normalize a font family name for case/punctuation-insensitive matching."""
    return re.sub(r"[^a-z0-9]+", "", (name or "").lower())


def _read_ttf_family_names(font_path: Path) -> List[str]:
    """Read font family names (nameID 1 & 16) directly from a TTF/OTF `name` table."""
    names: List[str] = []
    try:
        with font_path.open("rb") as f:
            header = f.read(12)
            if len(header) < 12:
                return names
            sfnt_version, num_tables = struct.unpack(">4sH", header[:6])
            if sfnt_version not in (b"\x00\x01\x00\x00", b"OTTO", b"true"):
                return names

            name_offset = 0
            for _ in range(min(num_tables, 64)):
                rec = f.read(16)
                if len(rec) < 16:
                    break
                tag, _checksum, offset, _length = struct.unpack(">4sIII", rec)
                if tag == b"name":
                    name_offset = offset
                    break
            if not name_offset:
                return names

            f.seek(name_offset)
            tbl_hdr = f.read(6)
            if len(tbl_hdr) < 6:
                return names
            _fmt, count, str_offset = struct.unpack(">HHH", tbl_hdr)
            records = []
            for _ in range(min(count, 256)):
                rec = f.read(12)
                if len(rec) < 12:
                    break
                platform_id, encoding_id, _lang_id, name_id, length, offset = struct.unpack(">HHHHHH", rec)
                if name_id in (1, 16) and 0 < length <= 256:
                    records.append((platform_id, encoding_id, length, offset))

            for platform_id, encoding_id, length, offset in records:
                f.seek(name_offset + str_offset + offset)
                raw = f.read(length)
                decoded = ""
                if platform_id == 3 or (platform_id == 0):
                    decoded = raw.decode("utf-16-be", errors="ignore").strip()
                elif platform_id == 1 and encoding_id == 0:
                    decoded = raw.decode("latin-1", errors="ignore").strip()
                if decoded and decoded not in names:
                    names.append(decoded)
    except Exception:
        return names
    return names


def _scan_font_directory(font_dir: Path) -> Dict[str, Tuple[str, Path]]:
    """Return `{normalized_key: (family_name, font_file_path)}` for fonts inside `font_dir`."""
    found: Dict[str, Tuple[str, Path]] = {}
    if not font_dir.is_dir():
        return found
    for ext in ("*.ttf", "*.otf", "*.ttc", "*.TTF", "*.OTF"):
        for font_file in font_dir.glob(ext):
            families = _read_ttf_family_names(font_file)
            if not families:
                stem = re.sub(r"[-_](Regular|Bold|Italic|Light|Medium|SemiBold)$", "", font_file.stem, flags=re.I)
                families = [stem]
            for fam in families:
                key = _normalize_font_key(fam)
                if key and key not in found:
                    found[key] = (fam, font_file)
    return found


@lru_cache(maxsize=4)
def _discover_system_fonts() -> Dict[str, Tuple[str, Optional[Path]]]:
    """Discover installed system font families mapped to `(display_family_name, file_path_if_known)`."""
    found: Dict[str, Tuple[str, Optional[Path]]] = {}

    if os.name == "nt":
        win_fonts_dir = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
        local_app = os.environ.get("LOCALAPPDATA", "")
        user_fonts_dir = Path(local_app) / "Microsoft" / "Windows" / "Fonts" if local_app else None

        try:
            import winreg  # type: ignore[import-not-found]

            for hive, default_dir in (
                (winreg.HKEY_LOCAL_MACHINE, win_fonts_dir),
                (winreg.HKEY_CURRENT_USER, user_fonts_dir or win_fonts_dir),
            ):
                try:
                    with winreg.OpenKey(hive, r"SOFTWARE\Microsoft\Windows NT\CurrentVersion\Fonts") as reg_key:
                        idx = 0
                        while True:
                            try:
                                reg_name, reg_val, _ = winreg.EnumValue(reg_key, idx)
                                idx += 1
                            except OSError:
                                break
                            # Strip "(TrueType)" / "(OpenType)" suffix and style variants to extract base family
                            clean_name = re.sub(r"\s*\([^)]*\)\s*$", "", str(reg_name)).strip()
                            base_name = re.sub(
                                r"\s+(Regular|Bold|Italic|Bold Italic|Light|Semilight|Medium|Thin|Black)$",
                                "",
                                clean_name,
                                flags=re.I,
                            ).strip()
                            val_path = Path(str(reg_val))
                            if not val_path.is_absolute():
                                val_path = default_dir / val_path
                            resolved_path = val_path if val_path.is_file() else None
                            for candidate in (base_name, clean_name):
                                key = _normalize_font_key(candidate)
                                if key and key not in found:
                                    found[key] = (candidate, resolved_path)
                except OSError:
                    continue
        except ImportError:
            pass

        # Also scan user-local Windows Fonts folder in case a font was copied without registry entry
        if user_fonts_dir and user_fonts_dir.is_dir():
            for key, (fam, path) in _scan_font_directory(user_fonts_dir).items():
                found.setdefault(key, (fam, path))
    else:
        fc_list = shutil.which("fc-list")
        if fc_list:
            try:
                res = subprocess.run(
                    [fc_list, ":", "family", "file"],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=10.0,
                    check=False,
                )
                for line in res.stdout.splitlines():
                    parts = line.split(":", 1)
                    if not parts:
                        continue
                    file_part = parts[0].strip() if len(parts) > 1 else ""
                    fam_part = parts[1].strip() if len(parts) > 1 else parts[0].strip()
                    fpath = Path(file_part) if file_part and Path(file_part).is_file() else None
                    for fam in fam_part.split(","):
                        fam_clean = fam.strip()
                        key = _normalize_font_key(fam_clean)
                        if key and key not in found:
                            found[key] = (fam_clean, fpath)
            except Exception:
                pass
        for sys_dir in (
            Path("/usr/share/fonts"),
            Path("/usr/local/share/fonts"),
            Path.home() / ".local" / "share" / "fonts",
            Path("/Library/Fonts"),
            Path("/System/Library/Fonts"),
        ):
            if sys_dir.is_dir():
                for ext in ("*.ttf", "*.otf"):
                    for font_file in sys_dir.rglob(ext):
                        for fam in _read_ttf_family_names(font_file):
                            key = _normalize_font_key(fam)
                            if key and key not in found:
                                found[key] = (fam, font_file)

    return found


def resolve_khmer_font(
    preferred_font: str = "Noto Sans Khmer",
    fonts_dir: Optional[str | Path] = None,
) -> Tuple[str, Optional[Path]]:
    """Verify that a Khmer-Unicode-capable font exists in `fonts_dir` or system fonts.

    Returns `(resolved_font_name, effective_fonts_dir)` where `effective_fonts_dir` is:
    - the explicit `fonts_dir` if configured and valid,
    - the parent directory of a user/local font file if it is outside the system default font dir,
    - or `None` when `libass` should use DirectWrite / fontconfig system discovery directly.
    """
    preferred_clean = (preferred_font or "Noto Sans Khmer").replace(",", " ").strip()
    candidates: List[str] = [preferred_clean]
    for fb in KHMER_FONT_FALLBACKS:
        if _normalize_font_key(fb) != _normalize_font_key(preferred_clean):
            candidates.append(fb)

    explicit_dir: Optional[Path] = None
    if fonts_dir is not None and str(fonts_dir).strip():
        cand_dir = Path(str(fonts_dir).strip()).expanduser()
        if cand_dir.is_dir():
            explicit_dir = cand_dir.resolve()
        else:
            logger.warning("Configured KHMER_FONTS_DIR does not exist: %s", cand_dir)

    # 1. Prefer explicit fonts_dir if configured
    if explicit_dir is not None:
        dir_fonts = _scan_font_directory(explicit_dir)
        for cand in candidates:
            hit = dir_fonts.get(_normalize_font_key(cand))
            if hit is not None:
                return hit[0], explicit_dir

    # 2. Check system-installed fonts (Windows DirectWrite/Registry or fontconfig)
    sys_fonts = _discover_system_fonts()
    win_sys_dir = (Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts").resolve() if os.name == "nt" else None

    for cand in candidates:
        hit = sys_fonts.get(_normalize_font_key(cand))
        if hit is not None:
            fam_name, font_path = hit
            if fam_name.lower() != preferred_clean.lower():
                logger.warning(
                    "Preferred Khmer font '%s' not found; falling back to installed Khmer font '%s' (%s).",
                    preferred_clean,
                    fam_name,
                    font_path or "system",
                )
            if explicit_dir is not None:
                return fam_name, explicit_dir
            # On Windows, DirectWrite indexes C:\Windows\Fonts natively without needing a slow fontsdir scan.
            # If the font lives in a non-system folder (e.g. AppData\Local\Microsoft\Windows\Fonts), pass its dir.
            if font_path is not None and os.name == "nt" and win_sys_dir is not None:
                try:
                    if font_path.resolve().parent != win_sys_dir:
                        return fam_name, font_path.resolve().parent
                except OSError:
                    pass
            return fam_name, None

    logger.warning(
        "No verified Khmer font found among %s; continuing with '%s' (install Noto Sans Khmer to avoid missing glyphs).",
        candidates[:6],
        preferred_clean,
    )
    return preferred_clean, explicit_dir


def _escape_ass_text(text: str) -> str:
    """Escape special ASS override braces and convert newlines to `\\N`."""
    escaped = text.replace("{", "(").replace("}", ")")
    escaped = escaped.replace("\r\n", "\n").replace("\r", "\n").replace("\n", r"\N")
    return escaped


def generate_ass_content(
    segments: Iterable[TranscriptSegment],
    video_width: int = 1920,
    video_height: int = 1080,
    font_name: str = "Noto Sans Khmer",
) -> str:
    """Generate a libass-ready `.ass` subtitle sheet optimized for Khmer vowel/subscript stacking."""
    play_res_x = int(video_width) if video_width and int(video_width) > 0 else 1920
    play_res_y = int(video_height) if video_height and int(video_height) > 0 else 1080

    is_portrait = play_res_y > play_res_x
    base_dim = play_res_x if is_portrait else play_res_y
    font_size = max(24, min(int(round(play_res_y * 0.12)), int(round(base_dim * (0.048 if is_portrait else 0.052)))))
    outline = 6
    shadow = 0
    border_style = 3
    box_colour = "&H66000000"
    margin_v = 24
    margin_lr = max(24, min(play_res_x // 4, int(round(play_res_x * 0.06))))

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
Style: KhmerDefault,{safe_font_name},{font_size},&H00FFFFFF,&H0000FFFF,{box_colour},{box_colour},0,0,0,0,100,100,0,0,{border_style},{outline},{shadow},2,{margin_lr},{margin_lr},{margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = [header.rstrip("\n")]
    ordered = [
        s for s in sorted(segments, key=lambda s: (float(s.start), float(s.end)))
        if (s.km_text or "").strip()
    ]
    for idx, seg in enumerate(ordered):
        km = (seg.km_text or "").strip()
        start_sec = max(0.0, float(seg.start))
        end_sec = max(start_sec + 0.1, float(seg.end))
        if idx + 1 < len(ordered):
            next_start = max(0.0, float(ordered[idx + 1].start))
            if next_start > start_sec + 0.05:
                end_sec = min(end_sec, next_start)
        start_ass = format_ass_timestamp(start_sec)
        end_ass = format_ass_timestamp(end_sec)
        safe_speaker = (seg.speaker_id or "SPEAKER_00").replace(",", "_")
        safe_text = _escape_ass_text(km)
        lines.append(f"Dialogue: 0,{start_ass},{end_ass},KhmerDefault,{safe_speaker},0,0,0,,{safe_text}")

    return "\n".join(lines) + "\n"
