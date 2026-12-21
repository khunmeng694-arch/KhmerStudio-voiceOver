"""Stage 2: Bilingual Chinese & English ASR (`faster-whisper`), Word-Level Timeline Alignment,
Multi-Speaker Diarization, and Clean 6-15s Voice Cloning Reference Extraction."""

from __future__ import annotations

import asyncio
from collections import Counter
import ctypes
from difflib import SequenceMatcher
import importlib.util
import inspect
import json
import os
import re
import site
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf

from backend.config import settings
from backend.models import (
    EmotionEnum,
    SourceLanguageEnum,
    SpeakerProfile,
    TranscriptSegment,
)
from backend.pipeline.gpu_memory import release_gpu_memory, unload_model_from_gpu
from backend.utils.ffmpeg_utils import run_cmd
from backend.utils.logging_utils import get_logger

logger = get_logger("dubstudio.stage2_asr")

ProgressCallback = Callable[[float, str], Awaitable[None]]

_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_LATIN_RE = re.compile(r"[A-Za-z]")
_LATIN_WORD_RE = re.compile(r"[A-Za-z0-9]+")
_SENTENCE_END_CHARS = ("。", "！", "？", "!", "?", "…", ".")
_CLAUSE_PAUSE_CHARS = ("，", "、", ",", "；", ";", "：", ":")
_ZH_PUNCTUATION_PROMPT = "以下是普通话对白，请使用简体中文并添加标点符号。"

_HALLUCINATION_SUBSTRINGS_ZH = (
    "明镜",
    "明鏡",
    "点点",
    "點點",
    "不吝点赞",
    "不吝點讚",
    "点赞",
    "點讚",
    "订阅",
    "訂閱",
    "订购",
    "訂購",
    "转发",
    "轉發",
    "打赏",
    "打賞",
    "支持《",
    "词曲",
    "詞曲",
    "作词",
    "作詞",
    "作曲",
    "编曲",
    "編曲",
    "演唱",
    "李宗盛",
    "字幕组",
    "字幕組",
    "字幕志愿者",
    "字幕志願者",
    "字幕提供",
    "中文字幕",
    "杨栏目",
    "楊欄目",
    "简体中文",
    "簡體中文",
    "请勿转载",
    "請勿轉載",
    "禁止转载",
    "禁止轉載",
    "谢谢观看",
    "謝謝觀看",
    "感谢收看",
    "感謝收看",
    "感谢观看",
    "感謝觀看",
    "一键三连",
    "一鍵三連",
    "小铃铛",
    "小鈴鐺",
    "优优独播剧场",
    "請不吝點讚",
    "请准确听写",
    "准确听写每一句",
    "仙侠动漫人物对白",
    "中文动漫人物对话",
    "请完整准确听写",
    "加上标点符号",
    "以下是普通话对白",
    "请使用简体中文",
    "添加标点符号",
)

_HALLUCINATION_SUBSTRINGS_EN = (
    "thank you for watching",
    "thanks for watching",
    "subscribe",
    "subtitles by",
    "translated by",
)

_HALLUCINATION_EXACT_TOKENS = {
    "栏目",
    "欄目",
    "字幕",
    "请完整",
    "請完整",
}

_STRIP_PUNCT_RE = re.compile(r"[\s，。！？、；：,.!?;:'\"“”‘’《》【】\[\]()（）…—\-]+")
_LEADING_BULLET_HYPHEN_RE = re.compile(r"^(?:[-–—－•·]+\s*)+")
_TRAILING_ZH_OCR_NOISE_RE = re.compile(r"\s*[０-９0-9Ａ-Ｚａ-ｚA-Za-z]+$")

_ZH_OCR_CONFUSION_REPLACEMENTS: Tuple[Tuple[str, str], ...] = (
    ("南欲", "南域"),
    ("南运", "南域"),
    ("南狱", "南域"),
    ("罗天难遇", "罗天南域"),
    ("甘叫", "敢要"),
    ("终于某", "许某"),
    ("天刀图魔", "天刀屠魔"),
    ("天刀图抹", "天刀屠魔"),
)

_DUP_TRAILING_PUNCT_RE = re.compile(r"([！？。!?])\s*[。.]")
_REPEATED_PUNCT_RE = re.compile(r"([。！？!?])\1+")

# Pure non-verbal bracketed sound tags & laughter/interjection fillers (preserve original vocals instead of dubbing)
_BRACKETED_SOUND_TAG_RE = re.compile(
    r"^(?:[（(【\[][^（）()【】\[\]]*[）)】\]][\s。，,.!！?？…~～]*)+$"
)
_ZH_LAUGHTER_FILLER_RE = re.compile(
    r"^[哈呵嘿嘻啊哦嗯呃呀哇诶唉誒]+[哈呵嘿嘻啊哦嗯呃呀哇诶唉誒!！?？。…，,、~～\-—.\s]*$"
)
_EN_LAUGHTER_FILLER_RE = re.compile(
    r"^(?:(?:ha|he|hi|ho){2,}h?|(?:ah|oh|uh|um|hm|hmm)+)[\s,!?.…~-]*$",
    re.IGNORECASE,
)

# Whisper stutter / repetition loop hallucinations (same 1-3 char token repeated >= 3x)
_OUTER_STRIP_PUNCT = " \t\r\n，。！？、；：,.!?;:'\"“”‘’《》【】[]()（）…—-~～"
_REPEATED_TOKEN_FULL_RE = re.compile(
    r"^([^\W\d_]{1,3})(?:[\s，。！？、；：,.!?;:…—\-~～]*\1){2,}$",
    re.IGNORECASE,
)
_REPEATED_CJK_SPAN_RE = re.compile(
    r"([\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]{1,3})(?:[\s，。！？、；：,.!?;:…—\-~～]*\1){2,}"
)
_REPEATED_CJK_4X_RE = re.compile(
    r"([\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]{1,3})(?:[\s，。！？、；：,.!?;:…—\-~～]*\1){3,}"
)
_REPEATED_LATIN_SPAN_RE = re.compile(
    r"\b([A-Za-z]{1,3})\b(?:[\s,.!?;:\-~]+\1\b){2,}",
    re.IGNORECASE,
)

_SHORT_SEG_VOCAL_CHECK_DUR_SEC = 1.1
_SHORT_SEG_VOCAL_CHECK_MAX_CJK = 3
_MIN_PURE_VOCAL_RMS = 0.014
_MIN_ACTIVE_VOCAL_SPEECH_SEC = 0.28
_MIN_LOUD_SHORT_REPLY_RMS = 0.022
_MIN_LOUD_SHORT_REPLY_SPEECH_SEC = 0.12
_TIGHTEN_HOP_SEC = 0.010
_TIGHTEN_WIN_SEC = 0.020
_TIGHTEN_LEAD_PAD_SEC = 0.040
_TIGHTEN_TRAIL_PAD_SEC = 0.080
_GHOST_SEG_MAX_DUR_SEC = 0.85
_GHOST_SEG_MAX_GAP_SEC = 0.05
_SPEAKER_CONTINUITY_MAX_GAP_SEC = 2.2
_SPEAKER_CONTINUITY_MIN_COSINE = 0.72
_REBALANCE_SPLIT_MIN_DUR_SEC = 2.4
_REBALANCE_SPLIT_MIN_PAUSE_SEC = 0.28
_REBALANCE_SPLIT_MAX_COSINE = 0.62
_REBALANCE_MERGE_MIN_COSINE = 0.72
_REBALANCE_MERGE_MAX_GAP_SEC = 0.55
_REBALANCE_MERGE_MAX_COMBINED_SEC = 6.5
_ZH_MERGE_BLOCKING_END_CHARS = ("。", "！", "？", "…", "!", "?")


def _is_repetition_hallucination(text: str) -> bool:
    """Detect Whisper single-character/syllable/short-phrase stutter loops (same 1-3 char token repeated >= 3x)."""
    raw = (text or "").strip()
    if not raw:
        return False
    core = raw.strip(_OUTER_STRIP_PUNCT)
    if not core:
        return False
    if _REPEATED_TOKEN_FULL_RE.fullmatch(core):
        return True
    if _REPEATED_CJK_4X_RE.search(core):
        return True
    bare = _STRIP_PUNCT_RE.sub("", core)
    if not bare:
        return False
    for match in _REPEATED_CJK_SPAN_RE.finditer(core):
        span_bare = _STRIP_PUNCT_RE.sub("", match.group(0))
        if len(span_bare) >= max(3, int(len(bare) * 0.60)):
            return True
    for match in _REPEATED_LATIN_SPAN_RE.finditer(core):
        span_bare = _STRIP_PUNCT_RE.sub("", match.group(0))
        if len(span_bare) >= max(3, int(len(bare) * 0.60)):
            return True
    return False


def _is_whisper_hallucination(text: str) -> bool:
    """Detect known Chinese/English Whisper YouTube outro, subtitle-credit, prompt-echo, and repetition hallucinations."""
    raw = (text or "").strip()
    if not raw:
        return False
    for token in _HALLUCINATION_SUBSTRINGS_ZH:
        if token in raw:
            return True
    lower = raw.lower()
    for token in _HALLUCINATION_SUBSTRINGS_EN:
        if token in lower:
            return True
    bare = _STRIP_PUNCT_RE.sub("", raw)
    if bare in _HALLUCINATION_EXACT_TOKENS:
        return True
    if _is_repetition_hallucination(raw):
        return True
    return False


def _find_original_media(job_dir: Path) -> Optional[Path]:
    """Locate the job's original uploaded media (`original_input.*` or `source_video.*`) in `job_dir`."""
    if not job_dir or not job_dir.is_dir():
        return None
    for pattern in ("original_input.*", "source_video.*"):
        for cand in sorted(job_dir.glob(pattern)):
            if cand.is_file() and cand.stat().st_size > 0:
                return cand
    orig_audio = job_dir / "stems" / "original_audio.wav"
    if orig_audio.is_file() and orig_audio.stat().st_size > 44:
        return orig_audio
    return None


async def _prepare_asr_hybrid_wav(
    vocals_16k_wav: Path,
    job_dir: Path,
) -> Tuple[Path, Optional[Path]]:
    """Build a 16kHz mono speech-band hybrid track for ASR only, keeping `stems/vocals.wav` untouched.

    Extracts `stems/orig_speech_16k.wav` from the job's original media with speech-band filtering
    and blends it with `stems/vocals_16k.wav` (weights 0.72 / 0.28) into `stems/asr_hybrid_16k.wav`
    so shouted and reverberant donghua consonants remain intelligible for Whisper.
    """
    orig_media = _find_original_media(job_dir)
    if orig_media is None:
        logger.debug("No original media found in %s; using pure %s for ASR.", job_dir, vocals_16k_wav.name)
        return vocals_16k_wav, None

    stems_dir = job_dir / "stems"
    stems_dir.mkdir(parents=True, exist_ok=True)
    orig_speech_16k = stems_dir / "orig_speech_16k.wav"
    asr_hybrid_16k = stems_dir / "asr_hybrid_16k.wav"

    try:
        extract_cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(orig_media),
            "-vn",
            "-af",
            "highpass=f=180,lowpass=f=4200,acompressor=threshold=-20dB:ratio=3:attack=5:release=60",
            "-acodec",
            "pcm_s16le",
            "-ar",
            "16000",
            "-ac",
            "1",
            str(orig_speech_16k),
        ]
        await run_cmd(extract_cmd)
        if not orig_speech_16k.is_file() or orig_speech_16k.stat().st_size <= 44:
            logger.warning("Original speech-band extraction produced empty WAV; falling back to vocals_16k.wav.")
            return vocals_16k_wav, None

        blend_cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(vocals_16k_wav),
            "-i",
            str(orig_speech_16k),
            "-filter_complex",
            "[0:a][1:a]amix=inputs=2:weights=0.72 0.28:normalize=0",
            "-acodec",
            "pcm_s16le",
            "-ar",
            "16000",
            "-ac",
            "1",
            str(asr_hybrid_16k),
        ]
        await run_cmd(blend_cmd)
        if not asr_hybrid_16k.is_file() or asr_hybrid_16k.stat().st_size <= 44:
            logger.warning("ASR hybrid blend produced empty WAV; falling back to vocals_16k.wav.")
            return vocals_16k_wav, orig_speech_16k

        logger.info(
            "Prepared speech-band ASR hybrid track %s (0.72 %s + 0.28 %s)",
            asr_hybrid_16k.name,
            vocals_16k_wav.name,
            orig_media.name,
        )
        return asr_hybrid_16k, orig_speech_16k
    except Exception as exc:
        logger.warning(
            "Speech-band ASR hybrid build failed (%s); falling back to %s.",
            exc,
            vocals_16k_wav.name,
        )
        valid_orig = orig_speech_16k if (orig_speech_16k.is_file() and orig_speech_16k.stat().st_size > 44) else None
        return vocals_16k_wav, valid_orig


@dataclass
class RawASRSegment:
    start: float
    end: float
    text: str
    lang: str
    words: Optional[List[Tuple[float, float, str]]] = None


@dataclass
class DiarizedTurn:
    start: float
    end: float
    speaker_id: str


def _env_int_opt(key: str, default: int) -> int:
    raw = os.getenv(key)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError:
        return default


def _env_float_opt(key: str, default: float) -> float:
    raw = os.getenv(key)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw.strip())
    except ValueError:
        return default


def _env_bool_opt(key: str, default: bool) -> bool:
    raw = os.getenv(key)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _infer_text_lang(text: str, default_lang: str = "zh") -> str:
    cjk_count = len(_CJK_RE.findall(text or ""))
    latin_count = len(_LATIN_RE.findall(text or ""))
    if cjk_count > 0 and cjk_count * 2 >= latin_count:
        return "zh"
    if latin_count >= 2 and cjk_count == 0:
        return "en"
    return default_lang if default_lang in {"zh", "en"} else "en"


def _normalize_whisper_lang(code: Optional[str]) -> str:
    raw = (code or "").strip().lower()
    if raw in {"zh", "yue", "cmn", "wuu", "nan"}:
        return "zh"
    if raw.startswith("en"):
        return "en"
    return "en" if raw else "zh"


def _resolve_whisper_runtime() -> Tuple[str, str]:
    device = settings.whisper_device
    compute_type = settings.whisper_compute_type
    has_cuda = False
    try:
        import torch

        has_cuda = torch.cuda.is_available()
    except Exception:
        has_cuda = False

    if device == "auto":
        device = "cuda" if has_cuda else "cpu"
    if compute_type == "auto":
        compute_type = "float16" if device == "cuda" else "int8"
    return device, compute_type


def _free_gpu_memory(stage: Optional[str] = None) -> None:
    release_gpu_memory(stage)


_WINDOWS_DLL_DIR_HANDLES: List[object] = []
_REGISTERED_WINDOWS_DLL_DIRS: set[str] = set()


def _preload_pip_nvidia_libs() -> None:
    """Expose pip-installed cuDNN / cuBLAS shared libraries if present in `.venv` so
    `ctranslate2` (`faster-whisper`) works on CUDA GPUs without a separate system CUDA/cuDNN install."""
    if os.name == "nt":
        candidate_dirs: List[Path] = []
        for pkg in (
            "nvidia.cublas.bin",
            "nvidia.cudnn.bin",
            "nvidia.cuda_runtime.bin",
            "nvidia.nvrtc.bin",
        ):
            try:
                spec = importlib.util.find_spec(pkg)
                if spec and spec.submodule_search_locations:
                    candidate_dirs.append(Path(next(iter(spec.submodule_search_locations))))
            except Exception:
                pass

        site_roots: List[Path] = []
        try:
            site_roots.extend(Path(p) for p in site.getsitepackages())
        except Exception:
            pass
        site_roots.append(Path(sys.prefix) / "Lib" / "site-packages")
        for root in site_roots:
            nvidia_root = root / "nvidia"
            if nvidia_root.is_dir():
                for bin_dir in sorted(nvidia_root.glob("*/bin")):
                    if bin_dir.is_dir():
                        candidate_dirs.append(bin_dir)

        path_entries = os.environ.get("PATH", "").split(os.pathsep)
        path_lower = {p.lower() for p in path_entries if p}
        add_dll_dir = getattr(os, "add_dll_directory", None)

        for dll_dir in candidate_dirs:
            resolved = str(dll_dir.resolve())
            key = resolved.lower()
            if key in _REGISTERED_WINDOWS_DLL_DIRS or not dll_dir.is_dir():
                continue
            _REGISTERED_WINDOWS_DLL_DIRS.add(key)
            if callable(add_dll_dir):
                try:
                    _WINDOWS_DLL_DIR_HANDLES.append(add_dll_dir(resolved))
                except OSError:
                    pass
            if key not in path_lower:
                path_entries.insert(0, resolved)
                path_lower.add(key)
        os.environ["PATH"] = os.pathsep.join(path_entries)
        return

    rtld_global = getattr(ctypes, "RTLD_GLOBAL", 0)
    for pkg, patterns in (
        ("nvidia.cublas.lib", ("libcublas.so*", "libcublasLt.so*")),
        ("nvidia.cudnn.lib", ("libcudnn.so*", "libcudnn_ops*.so*", "libcudnn_cnn*.so*")),
    ):
        try:
            spec = importlib.util.find_spec(pkg)
            if not spec or not spec.submodule_search_locations:
                continue
            lib_dir = Path(next(iter(spec.submodule_search_locations)))
            for pat in patterns:
                for so_file in sorted(lib_dir.glob(pat)):
                    try:
                        ctypes.CDLL(str(so_file), mode=rtld_global)
                    except OSError:
                        pass
        except Exception:
            pass


def _split_whisper_segment_by_words(
    seg: Any,
    default_lang: str,
    split_gap_sec: float,
    max_clip_sec: float,
) -> List[RawASRSegment]:
    """Split a Whisper segment into timeline-accurate clips using word-level timestamps & punctuation."""
    raw_text = (getattr(seg, "text", None) or "").strip()
    if not raw_text:
        return []

    words = list(getattr(seg, "words", None) or [])
    if not words:
        s_ts = round(float(seg.start), 3)
        e_ts = round(max(float(seg.end), s_ts + 0.25), 3)
        return [RawASRSegment(start=s_ts, end=e_ts, text=raw_text, lang=_infer_text_lang(raw_text, default_lang))]

    valid_words: List[Tuple[float, float, str]] = []
    for w in words:
        w_txt = getattr(w, "word", "") or ""
        if not w_txt.strip():
            continue
        w_s = float(w.start) if w.start is not None else float(seg.start)
        w_e = float(w.end) if w.end is not None else max(w_s + 0.12, float(seg.end))
        if w_e < w_s:
            w_e = w_s + 0.10
        valid_words.append((w_s, w_e, w_txt))

    if not valid_words:
        s_ts = round(float(seg.start), 3)
        e_ts = round(max(float(seg.end), s_ts + 0.25), 3)
        return [RawASRSegment(start=s_ts, end=e_ts, text=raw_text, lang=_infer_text_lang(raw_text, default_lang))]

    chunks: List[RawASRSegment] = []
    buf: List[Tuple[float, float, str]] = []

    def _flush() -> None:
        if not buf:
            return
        joined = "".join(item[2] for item in buf)
        cleaned = re.sub(r"\s+", " ", joined).strip()
        if not cleaned:
            buf.clear()
            return
        s_ts = round(max(0.0, buf[0][0]), 3)
        e_ts = round(max(s_ts + 0.22, buf[-1][1]), 3)
        chunks.append(
            RawASRSegment(
                start=s_ts,
                end=e_ts,
                text=cleaned,
                lang=_infer_text_lang(cleaned, default_lang),
                words=list(buf),
            )
        )
        buf.clear()

    for w_s, w_e, w_txt in valid_words:
        if buf:
            prev_s, prev_e, prev_txt = buf[-1]
            prev_clean = prev_txt.strip()
            gap = w_s - prev_e
            buf_dur = prev_e - buf[0][0]
            buf_text = "".join(item[2] for item in buf).strip()
            buf_cjk = len(_CJK_RE.findall(buf_text))

            should_split = False
            # 1. Clear silence gap between words (often a speaker change or dramatic pause).
            # Guard against Whisper DTW-anchoring the very first single CJK character of a phrase
            # onto the tail of the previous VAD chunk (e.g. "不 | 必谢我", "只 | 要站在这里", "便 | 是资格").
            if gap >= split_gap_sec:
                if (
                    len(buf) == 1
                    and buf_cjk == 1
                    and not _LATIN_RE.search(buf_text)
                    and not prev_clean.endswith(_SENTENCE_END_CHARS)
                ):
                    reanchored_s = max(0.0, w_s - 0.22)
                    buf[0] = (reanchored_s, w_s, buf[0][2])
                elif (
                    len(buf) >= 2
                    and len(_CJK_RE.findall(prev_clean)) == 1
                    and not _LATIN_RE.search(prev_clean)
                    and not prev_clean.endswith(_SENTENCE_END_CHARS)
                    and not prev_clean.endswith(_CLAUSE_PAUSE_CHARS)
                    and (
                        (prev_s - buf[-2][1]) >= 0.18
                        or ((prev_e - prev_s) <= 0.04 and gap >= 1.0)
                    )
                ):
                    stolen = buf.pop()
                    _flush()
                    reanchored_s = max(0.0, w_s - 0.20)
                    buf.append((reanchored_s, w_s, stolen[2]))
                else:
                    should_split = True
            # 2. End of sentence punctuation
            elif prev_clean.endswith(_SENTENCE_END_CHARS) and (buf_dur >= 0.45 or len(buf_text) >= 3):
                should_split = True
            # 3. Clause pause punctuation once clip is already reasonably long
            elif prev_clean.endswith(_CLAUSE_PAUSE_CHARS) and (buf_dur >= 2.6 or buf_cjk >= 14):
                should_split = True
            # 4. Prevent giant multi-sentence clips
            elif buf_dur >= max_clip_sec:
                should_split = True

            if should_split:
                _flush()

        buf.append((w_s, w_e, w_txt))

    _flush()
    return chunks


def _compute_rms_envelope(
    audio: np.ndarray,
    sr: int,
    hop_sec: float = _TIGHTEN_HOP_SEC,
    win_sec: float = _TIGHTEN_WIN_SEC,
) -> Tuple[np.ndarray, float]:
    """Compute a fast overlapping RMS envelope (default 10ms hop, 20ms window) in O(N) time."""
    hop_len = max(1, int(round(hop_sec * sr)))
    win_len = max(hop_len, int(round(win_sec * sr)))
    if audio.size < win_len:
        rms_single = float(np.sqrt(np.mean(np.square(audio, dtype=np.float64)) + 1e-12)) if audio.size else 0.0
        return np.array([rms_single], dtype=np.float32), float(hop_len) / float(sr)

    sq = np.square(audio, dtype=np.float64)
    csum = np.empty(sq.size + 1, dtype=np.float64)
    csum[0] = 0.0
    np.cumsum(sq, out=csum[1:])
    starts = np.arange(0, audio.size - win_len + 1, hop_len, dtype=np.int64)
    frame_energy = np.maximum(0.0, (csum[starts + win_len] - csum[starts]) / float(win_len))
    rms = np.sqrt(frame_energy + 1e-12).astype(np.float32)
    return rms, float(hop_len) / float(sr)


def _tighten_clip_boundaries_to_vocals(
    segments: List[RawASRSegment],
    vocals_16k_wav: Path,
) -> List[RawASRSegment]:
    """Refine each ASR clip's `(start, end)` against pure Demucs `stems/vocals_16k.wav` (10ms hop).

    - Trims leading silence/breath before actual vocal onset (`+40ms` safety pad).
    - Trims trailing reverb/echo decay after vocal offset (`+80ms` safety pad) so shouted donghua
      lines (`放肆！`, `天刀屠魔！`) do not stretch `end` into trailing echo tails.
    - Drops quiet/noise ghost clips (`mean_rms < 0.014` or `active_speech < 0.12s`), and drops
      weak short clips (`active_speech < 0.28s`) unless they are loud short replies
      (`mean_rms >= 0.022` and `active_speech >= 0.12s` with valid non-filler text).
    """
    if not segments or not vocals_16k_wav or not vocals_16k_wav.is_file():
        return segments

    try:
        audio, sr = sf.read(str(vocals_16k_wav), dtype="float32")
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)
        sr = int(sr)
        if sr <= 0 or audio.size < sr // 4:
            return segments

        audio = np.nan_to_num(np.ascontiguousarray(audio, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        rms_all, hop_sec = _compute_rms_envelope(audio, sr, hop_sec=_TIGHTEN_HOP_SEC, win_sec=_TIGHTEN_WIN_SEC)
        n_frames = int(rms_all.size)
        if n_frames < 5:
            return segments
        total_audio_sec = audio.size / float(sr)

        voiced_global = rms_all[rms_all >= 0.010]
        global_floor = (
            max(_MIN_PURE_VOCAL_RMS, min(0.028, float(np.percentile(voiced_global, 12)) * 0.55))
            if voiced_global.size > 20
            else _MIN_PURE_VOCAL_RMS
        )

        ordered = sorted(segments, key=lambda s: (s.start, s.end))
        kept: List[RawASRSegment] = []
        dropped_ghosts = 0

        for i, seg in enumerate(ordered):
            prev_end = kept[-1].end if kept else 0.0
            next_start = ordered[i + 1].start if (i + 1) < len(ordered) else total_audio_sec

            f0 = max(0, min(n_frames - 1, int(round(seg.start / hop_sec))))
            f1 = max(f0 + 1, min(n_frames, int(np.ceil(seg.end / hop_sec))))
            if f1 - f0 < 3:
                dropped_ghosts += 1
                logger.info(
                    "Vocal boundary tighten dropped ultra-short ghost [%.2fs-%.2fs] %r.",
                    seg.start,
                    seg.end,
                    seg.text,
                )
                continue

            seg_rms = rms_all[f0:f1]
            seg_peak = float(np.max(seg_rms))
            if seg_peak < _MIN_PURE_VOCAL_RMS:
                dropped_ghosts += 1
                logger.info(
                    "Vocal boundary tighten dropped silent/SFX ghost [%.2fs-%.2fs] %r (peak_rms=%.4f < %.4f).",
                    seg.start,
                    seg.end,
                    seg.text,
                    seg_peak,
                    _MIN_PURE_VOCAL_RMS,
                )
                continue

            # Estimate true speech loudness from voiced frames only (invariant to leading/trailing silence or reverb)
            voiced_seg = seg_rms[seg_rms >= max(_MIN_PURE_VOCAL_RMS, seg_peak * 0.30)]
            speech_ref = float(np.percentile(voiced_seg, 75)) if voiced_seg.size >= 3 else seg_peak

            onset_thresh = max(_MIN_PURE_VOCAL_RMS, global_floor, speech_ref * 0.22)
            tail_thresh = max(_MIN_PURE_VOCAL_RMS * 1.15, global_floor, speech_ref * 0.28)

            active = np.flatnonzero(seg_rms >= onset_thresh)
            if active.size == 0:
                dropped_ghosts += 1
                logger.info(
                    "Vocal boundary tighten dropped inactive ghost [%.2fs-%.2fs] %r (no frames >= %.4f).",
                    seg.start,
                    seg.end,
                    seg.text,
                    onset_thresh,
                )
                continue

            # Group active frames into speech islands (bridging internal pauses up to 0.26s)
            bridge_frames = max(1, int(round(0.26 / hop_sec)))
            islands: List[Tuple[int, int, float, float]] = []
            isl_s = int(active[0])
            isl_e = int(active[0])
            for idx_f in active[1:]:
                val = int(idx_f)
                if val - isl_e <= bridge_frames:
                    isl_e = val
                else:
                    sl = seg_rms[isl_s : isl_e + 1]
                    islands.append((isl_s, isl_e + 1, float(np.sum(sl)), float(np.max(sl))))
                    isl_s = val
                    isl_e = val
            sl = seg_rms[isl_s : isl_e + 1]
            islands.append((isl_s, isl_e + 1, float(np.sum(sl)), float(np.max(sl))))

            cjk_cnt = len(_CJK_RE.findall(seg.text))
            word_cnt = len(_LATIN_WORD_RE.findall(seg.text))
            max_plausible = max(2.2, cjk_cnt * 0.48 + word_cnt * 0.65 + 1.2)
            cur_dur = seg.end - seg.start

            if len(islands) > 1:
                if cur_dur > max_plausible * 1.40:
                    # Abnormally stretched across music/action gap -> isolate dominant speech island
                    best_s, best_e, _, _ = max(islands, key=lambda x: x[2])
                    rel_s, rel_e = best_s, best_e
                else:
                    total_energy = sum(item[2] for item in islands) + 1e-9
                    main_peak = max(item[3] for item in islands)
                    # Trim detached weak leading/trailing breath, wind, or echo-bump edge islands
                    while (
                        len(islands) > 1
                        and islands[0][2] < total_energy * 0.14
                        and islands[0][3] < main_peak * 0.48
                        and (islands[0][1] - islands[0][0]) * hop_sec < 0.48
                    ):
                        islands.pop(0)
                    while (
                        len(islands) > 1
                        and islands[-1][2] < total_energy * 0.14
                        and islands[-1][3] < main_peak * 0.48
                        and (islands[-1][1] - islands[-1][0]) * hop_sec < 0.48
                    ):
                        islands.pop()
                    rel_s = islands[0][0]
                    rel_e = islands[-1][1]
            else:
                rel_s = islands[0][0]
                rel_e = islands[0][1]

            # Trim leading breath/bleed before sustained vocal onset (>= 30ms active within 50ms)
            lead_thresh = max(onset_thresh, speech_ref * 0.23)
            for j in range(rel_s, max(rel_s + 1, rel_e - 2)):
                win_end = min(rel_e, j + 5)
                if seg_rms[j] >= lead_thresh and int(np.count_nonzero(seg_rms[j:win_end] >= onset_thresh)) >= min(3, win_end - j):
                    rel_s = j
                    break

            # Trim trailing low-energy decay below tail_thresh
            while rel_e > rel_s + 1 and seg_rms[rel_e - 1] < tail_thresh:
                rel_e -= 1

            # Trim shouted donghua reverb/echo tails (sustained >=200ms decay below 40% of speech_ref)
            if speech_ref >= 0.10 and (rel_e - rel_s) > 25:
                strong_tail_thresh = max(tail_thresh, speech_ref * 0.40)
                strong_frames = np.flatnonzero(seg_rms[rel_s:rel_e] >= strong_tail_thresh)
                if strong_frames.size > 0:
                    last_strong = rel_s + int(strong_frames[-1])
                    tail_slice = seg_rms[last_strong + 1 : rel_e]
                    tail_dur = tail_slice.size * hop_sec
                    if tail_dur >= 0.20 and float(np.mean(tail_slice)) < speech_ref * 0.34:
                        rel_e = last_strong + 1

            # If frame at Whisper's start was already loudly active, step back up to 60ms to avoid clipping onset
            abs_f0 = f0 + rel_s
            abs_f1 = f0 + rel_e
            if rel_s == 0 and abs_f0 > 0 and rms_all[abs_f0] >= lead_thresh:
                min_back = max(int(round(prev_end / hop_sec)), abs_f0 - int(round(0.06 / hop_sec)))
                while abs_f0 > min_back and rms_all[abs_f0 - 1] >= onset_thresh:
                    abs_f0 -= 1

            # Evaluate pure Demucs vocal activity & mean vocal RMS on the tightened core speech span
            core_rms = rms_all[abs_f0:abs_f1]
            active_speech_thresh = max(_MIN_PURE_VOCAL_RMS, global_floor * 0.85, speech_ref * 0.16)
            active_speech_sec = float(np.count_nonzero(core_rms >= active_speech_thresh)) * hop_sec
            mean_vocal_rms = float(np.mean(core_rms)) if core_rms.size else 0.0

            has_valid_non_filler_text = (
                bool(_STRIP_PUNCT_RE.sub("", seg.text or ""))
                and not _is_nonverbal_filler_or_tag(seg.text)
                and not _is_whisper_hallucination(seg.text)
            )
            is_loud_short_reply = (
                mean_vocal_rms >= _MIN_LOUD_SHORT_REPLY_RMS
                and active_speech_sec >= _MIN_LOUD_SHORT_REPLY_SPEECH_SEC
                and has_valid_non_filler_text
            )

            if (
                mean_vocal_rms < _MIN_PURE_VOCAL_RMS
                or active_speech_sec < _MIN_LOUD_SHORT_REPLY_SPEECH_SEC
                or (active_speech_sec < _MIN_ACTIVE_VOCAL_SPEECH_SEC and not is_loud_short_reply)
            ):
                dropped_ghosts += 1
                logger.info(
                    "Vocal boundary tighten dropped ghost clip [%.2fs-%.2fs] %r "
                    "(active_speech=%.2fs, mean_rms=%.4f, min_speech=%.2fs/%.2fs, min_rms=%.4f/%.4f).",
                    seg.start,
                    seg.end,
                    seg.text,
                    active_speech_sec,
                    mean_vocal_rms,
                    _MIN_LOUD_SHORT_REPLY_SPEECH_SEC,
                    _MIN_ACTIVE_VOCAL_SPEECH_SEC,
                    _MIN_PURE_VOCAL_RMS,
                    _MIN_LOUD_SHORT_REPLY_RMS,
                )
                continue

            # Apply +40ms leading pad and +80ms trailing pad without overlapping neighbors
            pad_start = max(prev_end, max(0.0, abs_f0 * hop_sec - _TIGHTEN_LEAD_PAD_SEC))
            pad_end = min(next_start, min(total_audio_sec, abs_f1 * hop_sec + _TIGHTEN_TRAIL_PAD_SEC))

            if pad_end - pad_start < 0.22:
                pad_end = min(next_start, min(total_audio_sec, pad_start + 0.22))

            new_start = round(pad_start, 3)
            new_end = round(max(new_start + 0.20, pad_end), 3)

            clamped_words: Optional[List[Tuple[float, float, str]]] = None
            if seg.words:
                clamped_words = [
                    (
                        round(max(new_start, min(new_end, w_s)), 3),
                        round(max(new_start, min(new_end, max(w_s, w_e))), 3),
                        w_txt,
                    )
                    for w_s, w_e, w_txt in seg.words
                ]

            kept.append(
                RawASRSegment(
                    start=new_start,
                    end=new_end,
                    text=seg.text,
                    lang=seg.lang,
                    words=clamped_words,
                )
            )

        if dropped_ghosts:
            logger.info(
                "Vocal boundary tightening complete: %d -> %d clips (dropped %d low-vocal/SFX ghost clip(s)).",
                len(ordered),
                len(kept),
                dropped_ghosts,
            )
        return kept
    except Exception as exc:
        logger.debug("Vocal boundary tightening skipped: %s", exc)
        return segments


def _tighten_segments_to_vocal_energy(
    segments: List[RawASRSegment],
    vocals_16k_wav: Path,
) -> List[RawASRSegment]:
    """Backward-compatible wrapper delegating to `_tighten_clip_boundaries_to_vocals`."""
    return _tighten_clip_boundaries_to_vocals(segments, vocals_16k_wav)


def _is_nonverbal_filler_or_tag(text: str) -> bool:
    """Return True if `text` consists solely of bracketed sound tags or pure laughter/interjection filler."""
    raw = (text or "").strip()
    if not raw:
        return False
    if _BRACKETED_SOUND_TAG_RE.match(raw):
        return True
    if _ZH_LAUGHTER_FILLER_RE.match(raw):
        return True
    if _EN_LAUGHTER_FILLER_RE.match(raw):
        return True
    return False


def _clean_chinese_asr_text(text: str) -> str:
    """Clean post-ASR/OCR Chinese dialogue text.

    - Strips leading bullet/hyphen noise (`^-+\\s*`, etc.) and trailing stray OCR digits or Latin letters.
    - Collapses duplicate trailing punctuation (`！。` -> `！`, `？。` -> `？`, `。。` -> `。`).
    - Fixes common donghua homophone/OCR confusions (`南欲`/`南运`->`南域`, `甘叫`->`敢要`, `终于某`->`许某`).
    - Returns `""` for pure bracketed sound tags or standalone laughter/interjection filler so original
      non-verbal vocal audio in `stems/vocals.wav` is preserved instead of muted.
    """
    cleaned = (text or "").strip()
    if not cleaned:
        return ""

    if _is_nonverbal_filler_or_tag(cleaned):
        return ""

    cleaned = _LEADING_BULLET_HYPHEN_RE.sub("", cleaned).strip()
    cleaned = _TRAILING_ZH_OCR_NOISE_RE.sub("", cleaned).strip()

    # Collapse duplicate trailing/adjacent Chinese punctuation iteratively until stable
    for _ in range(4):
        prev = cleaned
        cleaned = _DUP_TRAILING_PUNCT_RE.sub(r"\1", cleaned)
        cleaned = re.sub(r"[。.]+\s*([！？!?])$", r"\1", cleaned)
        cleaned = _REPEATED_PUNCT_RE.sub(r"\1", cleaned)
        if cleaned == prev:
            break

    for wrong, right in _ZH_OCR_CONFUSION_REPLACEMENTS:
        if wrong in cleaned:
            cleaned = cleaned.replace(wrong, right)

    cleaned = cleaned.strip()
    if _is_nonverbal_filler_or_tag(cleaned):
        return ""

    return cleaned


def _clean_subtitle_text(text: str, lang: str = "zh") -> str:
    """Strip OCR/ASR edge artifacts and fix common donghua confusions on Chinese subtitle lines."""
    cleaned = (text or "").strip()
    if not cleaned:
        return ""

    if _is_nonverbal_filler_or_tag(cleaned):
        return ""

    is_zh = bool(_CJK_RE.search(cleaned)) and (
        lang == "zh" or _infer_text_lang(cleaned, lang) == "zh"
    )
    if is_zh:
        return _clean_chinese_asr_text(cleaned)

    return cleaned


def _has_real_vocal_energy(
    vocals_16k_wav: Path,
    start_sec: float,
    end_sec: float,
    _audio_cache: Optional[Tuple[np.ndarray, int]] = None,
) -> bool:
    """Verify whether `[start_sec, end_sec]` in pure Demucs `stems/vocals_16k.wav` contains real vocal energy.

    Rejects near-silent slices (`rms < 0.012`) and non-harmonic SFX/impact/rumble bleed that lacks
    speech-band harmonic periodicity (`70Hz-480Hz` pitch autocorrelation & `100Hz-3800Hz` formant energy).
    """
    if end_sec <= start_sec:
        return False

    try:
        if _audio_cache is not None:
            audio, sr = _audio_cache
            if sr <= 0 or audio.size == 0:
                return True
            s_idx = max(0, min(audio.size, int(round(start_sec * sr))))
            e_idx = max(s_idx, min(audio.size, int(round(end_sec * sr))))
            clip = audio[s_idx:e_idx]
        else:
            if not vocals_16k_wav or not vocals_16k_wav.is_file():
                return True
            with sf.SoundFile(str(vocals_16k_wav), "r") as f:
                sr = int(f.samplerate)
                if sr <= 0 or f.frames <= 0:
                    return True
                s_idx = max(0, min(int(f.frames), int(round(start_sec * sr))))
                e_idx = max(s_idx, min(int(f.frames), int(round(end_sec * sr))))
                if e_idx <= s_idx:
                    return False
                f.seek(s_idx)
                raw = f.read(e_idx - s_idx, dtype="float32")
            clip = np.mean(raw, axis=1) if raw.ndim > 1 else raw
    except Exception as exc:
        logger.debug("Vocal energy check skipped for [%.2fs-%.2fs]: %s", start_sec, end_sec, exc)
        return True

    clip = np.nan_to_num(np.asarray(clip, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if clip.size < max(16, int(0.02 * sr)):
        return False

    rms = float(np.sqrt(np.mean(np.square(clip)) + 1e-12))
    if rms < _MIN_PURE_VOCAL_RMS:
        return False

    win_len = max(64, int(round(0.030 * sr)))  # 30ms window (480 samples at 16kHz)
    hop_len = max(32, int(round(0.010 * sr)))  # 10ms hop
    if clip.size < win_len:
        return True

    n_frames = 1 + (clip.size - win_len) // hop_len
    frame_starts = np.arange(n_frames, dtype=int) * hop_len
    frame_rms = np.array(
        [
            float(np.sqrt(np.mean(np.square(clip[s : s + win_len])) + 1e-12))
            for s in frame_starts
        ],
        dtype=np.float32,
    )
    active_thresh = max(_MIN_PURE_VOCAL_RMS * 0.75, rms * 0.55)
    active_idx = np.flatnonzero(frame_rms >= active_thresh)
    if active_idx.size == 0:
        return False

    if active_idx.size > 40:
        pick = np.linspace(0, active_idx.size - 1, 40).astype(int)
        active_idx = active_idx[pick]

    hann = np.hanning(win_len).astype(np.float32)
    n_fft = 1 << int(np.ceil(np.log2(win_len * 2)))
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sr))
    vocal_band = (freqs >= 100.0) & (freqs <= 3800.0)
    flat_band = (freqs >= 100.0) & (freqs <= 4000.0)
    lag_min = max(8, int(sr // 480))
    lag_max = min(win_len - 2, int(sr // 70))

    ac_peaks: List[float] = []
    band_ratios: List[float] = []
    flatnesses: List[float] = []

    for idx in active_idx:
        s = int(frame_starts[idx])
        frame = clip[s : s + win_len]
        frame = (frame - float(np.mean(frame))) * hann
        spec = np.fft.rfft(frame, n=n_fft)
        power = np.square(np.abs(spec)).astype(np.float64)
        total_p = float(np.sum(power)) + 1e-12
        band_ratios.append(float(np.sum(power[vocal_band]) / total_p))

        fb_p = power[flat_band] + 1e-12
        geo_mean = float(np.exp(np.mean(np.log(fb_p))))
        arith_mean = float(np.mean(fb_p))
        flatnesses.append(geo_mean / max(1e-12, arith_mean))

        if lag_max > lag_min:
            ac = np.fft.irfft(power, n=n_fft)[:win_len]
            r0 = float(ac[0])
            if r0 > 1e-12:
                ac_peaks.append(float(np.max(ac[lag_min : lag_max + 1]) / r0))

    if not band_ratios:
        return False

    med_band = float(np.median(band_ratios))
    med_flat = float(np.median(flatnesses))
    max_ac = float(max(ac_peaks)) if ac_peaks else 0.0
    p75_ac = float(np.percentile(ac_peaks, 75)) if ac_peaks else 0.0

    has_harmonics = (max_ac >= 0.30) or (p75_ac >= 0.25)
    return bool(has_harmonics and med_band >= 0.40 and med_flat <= 0.38)


def _merge_segment_texts(prev_text: str, seg_text: str, lang: str) -> str:
    """Concatenate a continuous fragment onto the previous segment cleanly."""
    left = (prev_text or "").rstrip()
    right = (seg_text or "").lstrip()
    if not left:
        return right
    if not right:
        return left
    if lang == "zh" or (_CJK_RE.search(left) and _CJK_RE.search(right)):
        return f"{left}{right}"
    return f"{left} {right}"


def _analyze_boundary_vocal_onset(
    rms_all: np.ndarray,
    frame_sec: float,
    global_floor: float,
    prev_start: float,
    prev_end: float,
    seg_start: float,
    seg_end: float,
) -> Tuple[bool, bool]:
    """Check whether `seg` exhibits a distinct vocal onset in `stems/vocals_16k.wav` after `prev`.

    Returns `(has_distinct_onset, has_sustained_energy)`:
    - `has_distinct_onset`: True when an energy dip/valley near the boundary is followed by a
      clear new vocal peak inside `seg`.
    - `has_sustained_energy`: True when `seg` carries non-silent vocal energy (used to decide
      whether a mid-sentence continuous vocal fragment should be merged vs dropped).
    """
    n_f = int(rms_all.size)
    if n_f < 4:
        return True, True

    p_f0 = max(0, min(n_f - 1, int(prev_start / frame_sec)))
    p_f1 = max(p_f0 + 1, min(n_f, int(np.ceil(prev_end / frame_sec))))
    s_f0 = max(0, min(n_f - 1, int(seg_start / frame_sec)))
    s_f1 = max(s_f0 + 1, min(n_f, int(np.ceil(seg_end / frame_sec))))

    prev_peak = float(np.max(rms_all[p_f0:p_f1]))
    seg_frames = rms_all[s_f0:s_f1]
    seg_peak = float(np.max(seg_frames)) if seg_frames.size else 0.0
    seg_rms = float(np.sqrt(np.mean(np.square(seg_frames)) + 1e-12)) if seg_frames.size else 0.0

    energy_floor = max(global_floor, prev_peak * 0.16, 0.014)
    has_sustained = (seg_peak >= energy_floor) and (seg_rms >= energy_floor * 0.55)
    if seg_peak < energy_floor:
        return False, False

    # Search for a pre-onset valley in [seg_start - 0.12s, seg_start + 0.10s]
    # followed by a distinct rise into a new vocal peak inside `seg`.
    v_f0 = max(p_f0, int(round((seg_start - 0.12) / frame_sec)))
    v_f1 = min(s_f1, max(v_f0 + 1, int(round((seg_start + 0.10) / frame_sec))))

    pre_f0 = max(p_f0, s_f0 - int(round(0.40 / frame_sec)))
    pre_peak = float(np.max(rms_all[pre_f0 : max(pre_f0 + 1, s_f0)]))

    rise_win = rms_all[max(0, s_f0 - 1) : s_f1]
    if rise_win.size >= 3:
        rise_40 = float(np.max(rise_win[2:] - rise_win[:-2]))
    elif rise_win.size >= 2:
        rise_40 = float(np.max(np.diff(rise_win)))
    else:
        rise_40 = 0.0

    for j in range(v_f0, v_f1):
        post_start = max(s_f0, j + 1)
        if post_start >= s_f1:
            continue
        post_peak = float(np.max(rms_all[post_start:s_f1]))
        if post_peak < energy_floor:
            continue
        # If the valley happened before `seg.start`, reject cases where energy already
        # peaked inside `prev` and is merely decaying across `seg.start`.
        if j < s_f0:
            inter_peak = float(np.max(rms_all[j:s_f0]))
            if inter_peak > post_peak * 1.08:
                continue

        v_val = float(rms_all[j])
        ref_peak = max(pre_peak, post_peak, 1e-6)
        valley_ratio = v_val / ref_peak
        jump_ratio = post_peak / max(v_val, global_floor * 0.5)
        rise_rel = rise_40 / ref_peak

        if (valley_ratio <= 0.42 and jump_ratio >= 2.2) or (
            valley_ratio <= 0.52 and jump_ratio >= 2.0 and rise_rel >= 0.25
        ):
            return True, has_sustained

    return False, has_sustained


def _post_cleanup_asr_segments(
    segments: List[RawASRSegment],
    vocals_16k_wav: Optional[Path] = None,
) -> List[RawASRSegment]:
    """Post-ASR/OCR cleanup & non-speech ghost filtering applied in Stage 2 before saving segments.

    1. Cleans Chinese dialogue text via `_clean_chinese_asr_text` (strips leading bullets/hyphens,
       trailing OCR digits/letters, duplicate trailing punctuation, and donghua OCR confusions).
    2. Drops non-speech SFX ghost segments shorter than `1.1s` (or `<= 3` Chinese characters) whose
       pure Demucs `stems/vocals_16k.wav` slice is near silence (`rms < 0.012`) or lacks harmonic
       vocal energy.
    3. Drops ultra-short (`< 0.85s`) back-to-back ghost segments starting right at the previous
       segment's end (`abs(seg.start - prev.end) < 0.05`) without a distinct vocal onset.
    """
    if not segments:
        return []

    text_cleaned: List[RawASRSegment] = []
    nonverbal_dropped_cnt = 0
    for seg in sorted(segments, key=lambda s: (s.start, s.end)):
        if _is_nonverbal_filler_or_tag(seg.text):
            nonverbal_dropped_cnt += 1
            logger.info(
                "Post-cleanup dropped non-verbal laughter/tag clip [%.2fs-%.2fs] %r (preserving original vocal audio).",
                seg.start,
                seg.end,
                seg.text,
            )
            continue
        cleaned_text = _clean_subtitle_text(seg.text, seg.lang)
        if not cleaned_text or _is_whisper_hallucination(cleaned_text) or _is_nonverbal_filler_or_tag(cleaned_text):
            continue
        text_cleaned.append(
            RawASRSegment(
                start=round(float(seg.start), 3),
                end=round(float(seg.end), 3),
                text=cleaned_text,
                lang=_infer_text_lang(cleaned_text, seg.lang),
                words=seg.words,
            )
        )
    if nonverbal_dropped_cnt:
        logger.info(
            "Stage 2 filtered %d pure non-verbal laughter/sound-tag segment(s) so original audio is preserved.",
            nonverbal_dropped_cnt,
        )

    if not text_cleaned or vocals_16k_wav is None or not vocals_16k_wav.is_file():
        return text_cleaned

    frame_sec = 0.02
    rms_all: Optional[np.ndarray] = None
    audio_cache: Optional[Tuple[np.ndarray, int]] = None
    global_floor = 0.007
    try:
        audio, sr = sf.read(str(vocals_16k_wav), dtype="float32")
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)
        sr = int(sr)
        if sr > 0 and audio.size >= sr // 4:
            audio = np.ascontiguousarray(audio, dtype=np.float32)
            audio_cache = (audio, sr)
            frame_len = max(1, int(round(frame_sec * sr)))
            n_frames = audio.size // frame_len
            if n_frames >= 5:
                framed = audio[: n_frames * frame_len].reshape(n_frames, frame_len)
                rms_all = np.sqrt(np.mean(np.square(framed), axis=1) + 1e-12)
                voiced_global = rms_all[rms_all > 0.005]
                if voiced_global.size > 20:
                    global_floor = max(
                        0.006,
                        min(0.030, float(np.percentile(voiced_global, 15)) * 0.55),
                    )
    except Exception as exc:
        logger.debug("Post-cleanup vocal energy analysis skipped (%s): %s", vocals_16k_wav, exc)
        return text_cleaned

    # Step 1: Drop short / <=3-CJK-char non-speech SFX ghosts lacking real vocal energy in pure vocals_16k.wav
    vocal_checked: List[RawASRSegment] = []
    sfx_dropped_cnt = 0
    for seg in text_cleaned:
        seg_dur = seg.end - seg.start
        cjk_cnt = len(_CJK_RE.findall(seg.text))
        is_short_zh = seg.lang == "zh" and cjk_cnt <= _SHORT_SEG_VOCAL_CHECK_MAX_CJK
        is_short_en = seg.lang == "en" and len(_LATIN_WORD_RE.findall(seg.text)) <= 2
        if seg_dur < _SHORT_SEG_VOCAL_CHECK_DUR_SEC or is_short_zh or is_short_en:
            if not _has_real_vocal_energy(
                vocals_16k_wav,
                seg.start,
                seg.end,
                _audio_cache=audio_cache,
            ):
                sfx_dropped_cnt += 1
                logger.info(
                    "Post-cleanup dropped non-speech SFX ghost [%.2fs-%.2fs] %r (no real vocal energy in vocals_16k.wav).",
                    seg.start,
                    seg.end,
                    seg.text,
                )
                continue
        vocal_checked.append(seg)

    if len(vocal_checked) <= 1 or rms_all is None:
        if sfx_dropped_cnt:
            logger.info(
                "Stage 2 post-cleanup complete: %d -> %d segments (sfx_dropped=%d).",
                len(text_cleaned),
                len(vocal_checked),
                sfx_dropped_cnt,
            )
        return vocal_checked

    # Step 2: Drop ultra-short (< 0.85s) back-to-back ghost segments without a distinct vocal onset
    filtered: List[RawASRSegment] = [vocal_checked[0]]
    ghost_dropped_cnt = 0

    for seg in vocal_checked[1:]:
        prev = filtered[-1]
        seg_dur = seg.end - seg.start
        boundary_gap = abs(seg.start - prev.end)

        if seg_dur < _GHOST_SEG_MAX_DUR_SEC and boundary_gap < _GHOST_SEG_MAX_GAP_SEC:
            has_onset, _ = _analyze_boundary_vocal_onset(
                rms_all=rms_all,
                frame_sec=frame_sec,
                global_floor=global_floor,
                prev_start=prev.start,
                prev_end=prev.end,
                seg_start=seg.start,
                seg_end=seg.end,
            )
            if not has_onset:
                ghost_dropped_cnt += 1
                logger.info(
                    "Post-cleanup dropped back-to-back ghost segment [%.2fs-%.2fs] %r after %r (no distinct vocal onset).",
                    seg.start,
                    seg.end,
                    seg.text,
                    prev.text,
                )
                continue

        filtered.append(seg)

    if sfx_dropped_cnt or ghost_dropped_cnt:
        logger.info(
            "Stage 2 post-cleanup complete: %d -> %d segments (sfx_dropped=%d, ghost_dropped=%d).",
            len(text_cleaned),
            len(filtered),
            sfx_dropped_cnt,
            ghost_dropped_cnt,
        )
    return filtered


def _load_whisper_model_local_first(
    whisper_cls: Any,
    model_size: str,
    device: str,
    compute_type: str,
) -> Any:
    """Load Faster-Whisper from local HuggingFace cache (`local_files_only=True`) first,
    falling back to network download only on a cache miss."""
    try:
        return whisper_cls(
            model_size,
            device=device,
            compute_type=compute_type,
            local_files_only=True,
        )
    except Exception as local_exc:
        exc_name = type(local_exc).__name__.lower()
        exc_msg = str(local_exc).lower()
        is_device_err = any(
            k in exc_msg
            for k in (
                "cuda",
                "cudnn",
                "cublas",
                "compute type",
                "compute_type",
                "out of memory",
                "unsupported device",
            )
        )
        is_cache_miss = (not is_device_err) and (
            "localentrynotfound" in exc_name
            or isinstance(local_exc, (FileNotFoundError, OSError, ValueError))
            or "local_files_only" in exc_msg
            or "cannot find" in exc_msg
            or "not found" in exc_msg
        )
        if not is_cache_miss:
            raise
        logger.info(
            "Whisper model '%s' not found in local cache (%s); falling back to network download.",
            model_size,
            local_exc,
        )
        return whisper_cls(
            model_size,
            device=device,
            compute_type=compute_type,
            local_files_only=False,
        )


def _transcribe_bilingual_sync(
    vocals_16k_wav: Path,
    source_language: SourceLanguageEnum = SourceLanguageEnum.AUTO,
    orig_speech_16k_wav: Optional[Path] = None,
    pure_vocals_16k_wav: Optional[Path] = None,
) -> Tuple[List[RawASRSegment], str]:
    """Run faster-whisper (large-v3) synchronously for Mandarin (`zh`), English (`en`), or `auto`."""
    if importlib.util.find_spec("faster_whisper") is None:
        raise RuntimeError(
            "`faster-whisper` is not installed in the Python environment. "
            "Install dependencies (`pip install -r requirements.txt`) to run Stage 2 ASR."
        )
    from faster_whisper import WhisperModel

    device, compute_type = _resolve_whisper_runtime()
    if device == "cuda":
        _preload_pip_nvidia_libs()

    lang_arg: Optional[str] = None
    if source_language in {SourceLanguageEnum.ZH, SourceLanguageEnum.EN}:
        lang_arg = source_language.value

    vad_threshold = _env_float_opt("WHISPER_VAD_THRESHOLD", 0.28)
    vad_min_speech_ms = _env_int_opt("WHISPER_VAD_MIN_SPEECH_MS", 110)
    vad_min_silence_ms = _env_int_opt("WHISPER_VAD_MIN_SILENCE_MS", 240)
    vad_speech_pad_ms = _env_int_opt("WHISPER_VAD_SPEECH_PAD_MS", 220)
    vad_max_speech_s = _env_float_opt("WHISPER_VAD_MAX_SPEECH_S", 10.0)
    condition_on_prev = False
    word_split_gap_sec = _env_float_opt("ASR_WORD_SPLIT_GAP_SEC", 0.42)
    max_clip_sec = _env_float_opt("ASR_MAX_CLIP_SEC", 6.0)

    def _run_with_device(dev: str, comp: str) -> Tuple[List[RawASRSegment], str]:
        logger.info(
            "Loading faster-whisper '%s' on device=%s compute_type=%s beam_size=%d "
            "(audio=%s, lang=%s, vad_th=%.2f, min_sp=%dms, min_sil=%dms, pad=%dms, cond_prev=%s)",
            settings.whisper_model_size,
            dev,
            comp,
            settings.whisper_beam_size,
            vocals_16k_wav.name,
            lang_arg or "auto-detect",
            vad_threshold,
            vad_min_speech_ms,
            vad_min_silence_ms,
            vad_speech_pad_ms,
            condition_on_prev,
        )
        model = None
        segments_iter = None
        try:
            model = _load_whisper_model_local_first(
                WhisperModel,
                settings.whisper_model_size,
                dev,
                comp,
            )

            sig = inspect.signature(model.transcribe)
            supported_params = set(sig.parameters.keys())
            accepts_var_kw = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )

            def _supports(name: str) -> bool:
                return accepts_var_kw or name in supported_params

            def _decode(whisper_model: WhisperModel, forced_lang: Optional[str]):
                kwargs: Dict[str, Any] = {
                    "language": forced_lang,
                    "task": "transcribe",
                    "beam_size": settings.whisper_beam_size,
                    "word_timestamps": True,
                    "vad_filter": True,
                    "vad_parameters": {
                        "threshold": vad_threshold,
                        "min_speech_duration_ms": vad_min_speech_ms,
                        "min_silence_duration_ms": vad_min_silence_ms,
                        "speech_pad_ms": vad_speech_pad_ms,
                        "max_speech_duration_s": vad_max_speech_s,
                    },
                    "condition_on_previous_text": condition_on_prev,
                }
                if _supports("no_speech_threshold"):
                    kwargs["no_speech_threshold"] = 0.58
                if _supports("log_prob_threshold"):
                    kwargs["log_prob_threshold"] = -0.85
                if _supports("compression_ratio_threshold"):
                    kwargs["compression_ratio_threshold"] = 2.0
                if _supports("repetition_penalty"):
                    kwargs["repetition_penalty"] = 1.15
                if _supports("hallucination_silence_threshold"):
                    kwargs["hallucination_silence_threshold"] = 1.5
                if forced_lang == "zh" and _supports("initial_prompt"):
                    kwargs["initial_prompt"] = _ZH_PUNCTUATION_PROMPT
                return whisper_model.transcribe(str(vocals_16k_wav), **kwargs)

            orig_audio_cache: Optional[Tuple[np.ndarray, int]] = None
            orig_audio_loaded = False

            def _get_orig_speech_audio() -> Optional[Tuple[np.ndarray, int]]:
                nonlocal orig_audio_cache, orig_audio_loaded
                if orig_audio_loaded:
                    return orig_audio_cache
                orig_audio_loaded = True
                if not orig_speech_16k_wav or not orig_speech_16k_wav.is_file():
                    return None
                try:
                    data, sr = sf.read(str(orig_speech_16k_wav), dtype="float32")
                    if data.ndim > 1:
                        data = np.mean(data, axis=1)
                    data = np.ascontiguousarray(data, dtype=np.float32)
                    sr_i = int(sr)
                    if data.size > 0 and sr_i > 0:
                        orig_audio_cache = (data, sr_i)
                except Exception as exc:
                    logger.warning("Could not load %s for hallucination re-decode: %s", orig_speech_16k_wav, exc)
                return orig_audio_cache

            def _redecode_hallucinated_window(
                win_start: float,
                win_end: float,
                forced_lang: str,
            ) -> List[RawASRSegment]:
                loaded = _get_orig_speech_audio()
                if loaded is None:
                    return []
                orig_audio, orig_sr = loaded
                total_dur = orig_audio.size / float(orig_sr)
                slice_start = max(0.0, float(win_start) - 0.15)
                slice_end = min(total_dur, float(win_end) + 0.15)
                if slice_end - slice_start < 0.15:
                    return []

                s_idx = max(0, min(orig_audio.size, int(round(slice_start * orig_sr))))
                e_idx = max(s_idx, min(orig_audio.size, int(round(slice_end * orig_sr))))
                audio_slice = np.ascontiguousarray(orig_audio[s_idx:e_idx], dtype=np.float32)
                if audio_slice.size < int(0.12 * orig_sr):
                    return []

                re_kwargs: Dict[str, Any] = {
                    "language": forced_lang if forced_lang in {"zh", "en"} else None,
                    "task": "transcribe",
                    "beam_size": 5,
                    "word_timestamps": True,
                    "vad_filter": False,
                    "condition_on_previous_text": False,
                }
                if _supports("no_speech_threshold"):
                    re_kwargs["no_speech_threshold"] = 0.58
                if _supports("log_prob_threshold"):
                    re_kwargs["log_prob_threshold"] = -0.85
                if _supports("compression_ratio_threshold"):
                    re_kwargs["compression_ratio_threshold"] = 2.0
                if _supports("repetition_penalty"):
                    re_kwargs["repetition_penalty"] = 1.15
                if _supports("hallucination_silence_threshold"):
                    re_kwargs["hallucination_silence_threshold"] = 1.5
                if forced_lang == "zh" and _supports("initial_prompt"):
                    re_kwargs["initial_prompt"] = _ZH_PUNCTUATION_PROMPT

                recovered: List[RawASRSegment] = []
                re_iter = None
                try:
                    re_iter, _ = model.transcribe(audio_slice, **re_kwargs)
                    for re_seg in re_iter:
                        re_txt = (getattr(re_seg, "text", None) or "").strip()
                        if (
                            not re_txt
                            or not _STRIP_PUNCT_RE.sub("", re_txt)
                            or _is_nonverbal_filler_or_tag(re_txt)
                            or _is_whisper_hallucination(re_txt)
                            or _is_repetition_hallucination(re_txt)
                        ):
                            if re_txt:
                                logger.info(
                                    "Filtered recovered slice [%.2fs-%.2fs] %r (hallucination/laughter/repetition).",
                                    slice_start,
                                    slice_end,
                                    re_txt,
                                )
                            continue
                        re_splits = _split_whisper_segment_by_words(
                            seg=re_seg,
                            default_lang=forced_lang,
                            split_gap_sec=word_split_gap_sec,
                            max_clip_sec=max_clip_sec,
                        )
                        for item in re_splits:
                            item_txt = (item.text or "").strip()
                            if (
                                not item_txt
                                or not _STRIP_PUNCT_RE.sub("", item_txt)
                                or _is_nonverbal_filler_or_tag(item_txt)
                                or _is_whisper_hallucination(item_txt)
                                or _is_repetition_hallucination(item_txt)
                            ):
                                if item_txt:
                                    logger.info(
                                        "Filtered recovered split [%.2fs-%.2fs] %r (hallucination/laughter/repetition).",
                                        item.start + slice_start,
                                        item.end + slice_start,
                                        item_txt,
                                    )
                                continue
                            adj_start = round(max(0.0, min(total_dur, item.start + slice_start)), 3)
                            adj_end = round(max(adj_start + 0.22, min(total_dur, item.end + slice_start)), 3)
                            adj_words = (
                                [
                                    (
                                        round(max(0.0, min(total_dur, w_s + slice_start)), 3),
                                        round(max(0.0, min(total_dur, w_e + slice_start)), 3),
                                        w_txt,
                                    )
                                    for w_s, w_e, w_txt in item.words
                                ]
                                if item.words
                                else None
                            )
                            recovered.append(
                                RawASRSegment(
                                    start=adj_start,
                                    end=adj_end,
                                    text=item.text,
                                    lang=item.lang,
                                    words=adj_words,
                                )
                            )
                except Exception as exc:
                    logger.warning(
                        "Hallucination slice re-decode [%.2fs-%.2fs] failed: %s",
                        slice_start,
                        slice_end,
                        exc,
                    )
                finally:
                    if re_iter is not None:
                        close_re = getattr(re_iter, "close", None)
                        if callable(close_re):
                            try:
                                close_re()
                            except Exception:
                                pass
                return recovered

            segments_iter, info = _decode(model, lang_arg)
            raw_detected = (info.language or "").lower()
            logger.info(
                "Whisper detected language=%s (prob=%.2f), duration=%.2fs",
                raw_detected,
                info.language_probability,
                info.duration,
            )

            if lang_arg is None and raw_detected in {"zh", "yue", "cmn"} and _supports("initial_prompt"):
                logger.info(
                    "Auto-detected Mandarin ('%s', prob=%.2f); applying 'zh' decode with Chinese punctuation prompt...",
                    raw_detected,
                    info.language_probability,
                )
                close_first = getattr(segments_iter, "close", None)
                if callable(close_first):
                    try:
                        close_first()
                    except Exception:
                        pass
                segments_iter, info = _decode(model, "zh")
                raw_detected = (info.language or "zh").lower()
            elif lang_arg is None and raw_detected not in {"zh", "yue", "cmn", "en"}:
                fallback_lang = "zh" if raw_detected in {"ja", "ko"} else "en"
                logger.info(
                    "Auto-detected non-ZH/EN language '%s' (prob=%.2f); retrying bilingual decode with '%s'...",
                    raw_detected,
                    info.language_probability,
                    fallback_lang,
                )
                close_first = getattr(segments_iter, "close", None)
                if callable(close_first):
                    try:
                        close_first()
                    except Exception:
                        pass
                segments_iter, info = _decode(model, fallback_lang)
                raw_detected = info.language

            detected_norm = _normalize_whisper_lang(lang_arg or raw_detected)

            results: List[RawASRSegment] = []
            handled_spans: List[Tuple[float, float]] = []
            for seg in segments_iter:
                seg_text = (getattr(seg, "text", None) or "").strip()
                if not seg_text or not _STRIP_PUNCT_RE.sub("", seg_text):
                    continue
                if _is_nonverbal_filler_or_tag(seg_text):
                    logger.info(
                        "Stage 2 main pass dropped pure laughter/filler [%.2fs-%.2fs]: %r (preserving original vocals).",
                        float(seg.start),
                        float(seg.end),
                        seg_text,
                    )
                    handled_spans.append((float(seg.start), float(seg.end)))
                    continue
                if _is_whisper_hallucination(seg_text) or _is_repetition_hallucination(seg_text):
                    logger.warning(
                        "Whisper hallucination/repetition detected at [%.2fs-%.2fs]: %r; re-decoding from orig_speech_16k.wav...",
                        float(seg.start),
                        float(seg.end),
                        seg_text,
                    )
                    handled_spans.append((float(seg.start), float(seg.end)))
                    redecoded = _redecode_hallucinated_window(
                        float(seg.start),
                        float(seg.end),
                        detected_norm,
                    )
                    if redecoded:
                        logger.info(
                            "Recovered %d clean segment(s) from [%.2fs-%.2fs]: %s",
                            len(redecoded),
                            float(seg.start),
                            float(seg.end),
                            [r.text for r in redecoded],
                        )
                        results.extend(redecoded)
                    else:
                        logger.info(
                            "Discarded hallucinated segment at [%.2fs-%.2fs] (re-decode empty or still hallucinated).",
                            float(seg.start),
                            float(seg.end),
                        )
                    continue

                split_items = _split_whisper_segment_by_words(
                    seg=seg,
                    default_lang=detected_norm,
                    split_gap_sec=word_split_gap_sec,
                    max_clip_sec=max_clip_sec,
                )
                for item in split_items:
                    item_txt = (item.text or "").strip()
                    if not item_txt or not _STRIP_PUNCT_RE.sub("", item_txt):
                        continue
                    if _is_nonverbal_filler_or_tag(item_txt):
                        logger.info(
                            "Stage 2 main pass dropped split laughter/filler [%.2fs-%.2fs]: %r (preserving original vocals).",
                            item.start,
                            item.end,
                            item_txt,
                        )
                        handled_spans.append((item.start, item.end))
                        continue
                    if _is_whisper_hallucination(item_txt) or _is_repetition_hallucination(item_txt):
                        logger.warning(
                            "Whisper split-segment hallucination/repetition at [%.2fs-%.2fs]: %r; re-decoding slice...",
                            item.start,
                            item.end,
                            item_txt,
                        )
                        handled_spans.append((item.start, item.end))
                        redecoded = _redecode_hallucinated_window(
                            item.start,
                            item.end,
                            detected_norm,
                        )
                        results.extend(redecoded)
                    else:
                        results.append(item)

            # Recover any Silero VAD speech islands missed completely by the full-clip pass
            # (e.g. shouted intro lines like `放肆！` or quiet trailing lines clipped by silence heuristics).
            vad_probe_wav = (
                pure_vocals_16k_wav
                if (pure_vocals_16k_wav is not None and pure_vocals_16k_wav.is_file())
                else vocals_16k_wav
            )
            if orig_speech_16k_wav and orig_speech_16k_wav.is_file():
                try:
                    from faster_whisper.vad import VadOptions, get_speech_timestamps

                    asr_audio, asr_sr = sf.read(str(vad_probe_wav), dtype="float32")
                    if asr_audio.ndim > 1:
                        asr_audio = np.mean(asr_audio, axis=1)
                    asr_sr = int(asr_sr)
                    if asr_sr == 16000 and asr_audio.size >= asr_sr // 4:
                        vad_opts = VadOptions(
                            threshold=vad_threshold,
                            min_speech_duration_ms=vad_min_speech_ms,
                            min_silence_duration_ms=vad_min_silence_ms,
                            speech_pad_ms=vad_speech_pad_ms,
                            max_speech_duration_s=vad_max_speech_s,
                        )
                        vad_chunks = get_speech_timestamps(
                            np.ascontiguousarray(asr_audio, dtype=np.float32),
                            vad_opts,
                            sampling_rate=asr_sr,
                        )
                        for ch in vad_chunks:
                            c_start = ch["start"] / float(asr_sr)
                            c_end = ch["end"] / float(asr_sr)
                            if (c_end - c_start) < 0.40:
                                continue
                            has_overlap = any(
                                min(r.end, c_end) - max(r.start, c_start) > 0.12
                                for r in results
                            ) or any(
                                min(h_end, c_end) - max(h_start, c_start) > 0.12
                                for h_start, h_end in handled_spans
                            )
                            if has_overlap:
                                continue
                            redecoded = _redecode_hallucinated_window(
                                c_start,
                                c_end,
                                detected_norm,
                            )
                            redecoded = [
                                r
                                for r in redecoded
                                if r.text.strip()
                                and _STRIP_PUNCT_RE.sub("", r.text)
                                and not _is_nonverbal_filler_or_tag(r.text)
                                and not _is_whisper_hallucination(r.text)
                                and not _is_repetition_hallucination(r.text)
                            ]
                            if redecoded:
                                logger.info(
                                    "Recovered %d missed VAD speech segment(s) in [%.2fs-%.2fs]: %s",
                                    len(redecoded),
                                    c_start,
                                    c_end,
                                    [r.text for r in redecoded],
                                )
                                results.extend(redecoded)
                except Exception as exc:
                    logger.debug("Uncovered VAD island recovery skipped: %s", exc)

            results.sort(key=lambda r: (r.start, r.end))

            # Tighten timestamps directly onto pure Demucs vocal bursts & drop non-vocal SFX ghosts
            tighten_wav = (
                pure_vocals_16k_wav
                if (pure_vocals_16k_wav is not None and pure_vocals_16k_wav.is_file())
                else vocals_16k_wav
            )
            results = _tighten_clip_boundaries_to_vocals(results, tighten_wav)

            if results:
                zh_votes = sum(1 for r in results if r.lang == "zh")
                en_votes = sum(1 for r in results if r.lang == "en")
                detected_norm = "zh" if zh_votes >= en_votes else "en"
            return results, detected_norm
        finally:
            if segments_iter is not None:
                close_fn = getattr(segments_iter, "close", None)
                if callable(close_fn):
                    try:
                        close_fn()
                    except Exception:
                        pass
                segments_iter = None
            unload_model_from_gpu(model, stage="Whisper")
            model = None
            release_gpu_memory("Whisper")

    try:
        return _run_with_device(device, compute_type)
    except RuntimeError as exc:
        if device == "cuda" and settings.whisper_device == "auto":
            logger.warning(
                "faster-whisper CUDA runtime error (%s); falling back automatically to CPU int8...",
                exc,
            )
            return _run_with_device("cpu", "int8")
        raise


def _diarize_with_pyannote_sync(vocals_16k_wav: Path) -> Optional[List[DiarizedTurn]]:
    """Run neural speaker diarization using pyannote.audio when HF_TOKEN is configured."""
    if not settings.hf_token:
        return None
    pipeline = None
    diarization = None
    try:
        import torch
        from pyannote.audio import Pipeline

        logger.info("Running pyannote speaker diarization (%s)...", settings.pyannote_model)
        try:
            pipeline = Pipeline.from_pretrained(settings.pyannote_model, token=settings.hf_token)
        except TypeError:
            pipeline = Pipeline.from_pretrained(
                settings.pyannote_model,
                use_auth_token=settings.hf_token,
            )
        if pipeline is None:
            raise RuntimeError(
                f"Could not load '{settings.pyannote_model}' (accept its terms on HuggingFace and check HF_TOKEN)."
            )
        if torch.cuda.is_available():
            pipeline.to(torch.device("cuda"))

        kwargs: Dict[str, int] = {}
        exact_spk = _env_int_opt("DIARIZATION_NUM_SPEAKERS", 0)
        min_spk = _env_int_opt("DIARIZATION_MIN_SPEAKERS", 0)
        max_spk = _env_int_opt("DIARIZATION_MAX_SPEAKERS", 8)
        if exact_spk >= 2:
            kwargs["num_speakers"] = exact_spk
        else:
            if min_spk >= 2:
                kwargs["min_speakers"] = min_spk
            if max_spk >= 2:
                kwargs["max_speakers"] = max_spk

        diarization = pipeline(str(vocals_16k_wav), **kwargs)
        diarization = getattr(diarization, "speaker_diarization", diarization)
        turns: List[DiarizedTurn] = []
        for turn, _, speaker in diarization.itertracks(yield_label=True):
            turns.append(
                DiarizedTurn(
                    start=round(float(turn.start), 3),
                    end=round(float(turn.end), 3),
                    speaker_id=str(speaker),
                )
            )
        return turns if turns else None
    except Exception as exc:
        logger.warning(
            "pyannote.audio diarization unavailable (%s); falling back to acoustic speaker clustering.",
            exc,
        )
        return None
    finally:
        diarization = None
        unload_model_from_gpu(pipeline, stage="Pyannote")
        pipeline = None
        release_gpu_memory("Pyannote")


def _extract_speaker_feature_vector(clip: np.ndarray, sr: int) -> Optional[Tuple[np.ndarray, Optional[float]]]:
    """Extract speaker-identity timbre & pitch features from a single vocal clip."""
    import librosa

    if clip.size < int(0.30 * sr):
        return None

    y = clip.astype(np.float32, copy=False)
    rms = float(np.sqrt(np.mean(np.square(y)) + 1e-9))
    if rms < 0.008:
        return None

    peak = float(np.max(np.abs(y)))
    if peak > 1e-4:
        y = y / peak

    try:
        y_trim, _ = librosa.effects.trim(y, top_db=25)
        if y_trim.size >= int(0.26 * sr):
            y = y_trim
    except Exception:
        pass

    if y.size > int(8.0 * sr):
        y = y[: int(8.0 * sr)]

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=14)[1:14, :]
    mfcc_mean = np.mean(mfcc, axis=1)
    mfcc_std = np.std(mfcc, axis=1)

    centroid = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))) / 1000.0
    bandwidth = float(np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr))) / 1000.0
    rolloff = float(np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr))) / 2000.0
    flatness = float(np.mean(librosa.feature.spectral_flatness(y=y))) * 10.0

    f0_med: Optional[float] = None
    log_f0_med = np.nan
    log_f0_p25 = np.nan
    log_f0_p75 = np.nan
    try:
        f0 = librosa.yin(y, fmin=65, fmax=420, sr=sr)
        voiced = f0[(f0 > 70.0) & (f0 < 400.0)]
        if voiced.size >= 5:
            f0_med = float(np.median(voiced))
            log_f0_med = float(np.log2(f0_med))
            log_f0_p25 = float(np.log2(float(np.percentile(voiced, 25))))
            log_f0_p75 = float(np.log2(float(np.percentile(voiced, 75))))
    except Exception:
        pass

    vec = np.concatenate(
        [
            mfcc_mean,
            mfcc_std,
            np.array([centroid, bandwidth, rolloff, flatness]),
            np.array([log_f0_med, log_f0_p25, log_f0_p75]),
        ]
    ).astype(np.float32)

    if not np.all(np.isfinite(vec[:30])):
        return None
    return vec, f0_med


def _cosine_silhouette_score(X_unit: np.ndarray, labels: np.ndarray) -> float:
    """Pure-NumPy cosine silhouette score (works without scikit-learn)."""
    uniq = np.unique(labels)
    if len(uniq) < 2 or len(labels) <= len(uniq):
        return -1.0

    dist = np.maximum(0.0, 1.0 - np.clip(X_unit @ X_unit.T, -1.0, 1.0))
    n = len(labels)
    scores = np.zeros(n, dtype=np.float32)
    for i in range(n):
        own = labels == labels[i]
        own_cnt = int(np.sum(own))
        a = float(np.sum(dist[i, own]) / max(1, own_cnt - 1)) if own_cnt > 1 else 0.0
        b = float("inf")
        for c in uniq:
            if c == labels[i]:
                continue
            other = labels == c
            if np.any(other):
                b = min(b, float(np.mean(dist[i, other])))
        denom = max(a, b)
        scores[i] = (b - a) / denom if denom > 1e-8 else 0.0
    return float(np.mean(scores))


def _kmeans_cosine_numpy(X_unit: np.ndarray, k: int, n_init: int = 8, max_iter: int = 40) -> np.ndarray:
    """Deterministic spherical k-means++ fallback in pure NumPy."""
    rng = np.random.default_rng(42)
    n = X_unit.shape[0]
    best_labels = np.zeros(n, dtype=int)
    best_inertia = float("inf")

    for _ in range(n_init):
        centers = [X_unit[int(rng.integers(0, n))]]
        for _ in range(1, k):
            sims = np.max(X_unit @ np.vstack(centers).T, axis=1)
            dists = np.maximum(1e-6, 1.0 - sims)
            probs = dists / np.sum(dists)
            centers.append(X_unit[int(rng.choice(n, p=probs))])
        C = np.vstack(centers)

        labels = np.zeros(n, dtype=int)
        for _ in range(max_iter):
            new_labels = np.argmax(X_unit @ C.T, axis=1)
            if np.array_equal(new_labels, labels):
                break
            labels = new_labels
            for c_idx in range(k):
                mask = labels == c_idx
                if np.any(mask):
                    mean_v = np.mean(X_unit[mask], axis=0)
                    nrm = float(np.linalg.norm(mean_v))
                    C[c_idx] = mean_v / nrm if nrm > 1e-8 else mean_v

        inertia = float(np.sum(1.0 - np.sum(X_unit * C[labels], axis=1)))
        if inertia < best_inertia:
            best_inertia = inertia
            best_labels = labels.copy()
    return best_labels


def _cluster_embeddings(X_unit: np.ndarray, k: int) -> np.ndarray:
    """Cluster L2-normalized speaker embeddings using Ward hierarchical clustering (or k-means fallback)."""
    try:
        from scipy.cluster.hierarchy import fcluster, linkage

        Z = linkage(X_unit, method="ward")
        return (fcluster(Z, t=k, criterion="maxclust") - 1).astype(int)
    except Exception:
        pass

    try:
        from sklearn.cluster import AgglomerativeClustering

        return AgglomerativeClustering(n_clusters=k, metric="euclidean", linkage="ward").fit_predict(X_unit)
    except Exception:
        return _kmeans_cosine_numpy(X_unit, k)


def _reorder_speakers_by_speech_time(
    asr_segments: List[RawASRSegment],
    speaker_ids: List[str],
) -> List[str]:
    """Rename speaker IDs cleanly so SPEAKER_00 has the most speech time, SPEAKER_01 second, etc."""
    dur_by_spk: Dict[str, float] = {}
    for seg, spk in zip(asr_segments, speaker_ids):
        dur_by_spk[spk] = dur_by_spk.get(spk, 0.0) + max(0.0, seg.end - seg.start)
    ordered = sorted(dur_by_spk.keys(), key=lambda s: dur_by_spk[s], reverse=True)
    remap = {old: f"SPEAKER_{rank:02d}" for rank, old in enumerate(ordered)}
    return [remap[spk] for spk in speaker_ids]


def _diarize_with_acoustic_clustering_sync(
    vocals_16k_wav: Path,
    asr_segments: List[RawASRSegment],
) -> List[str]:
    """Offline multi-speaker diarization using silence-trimmed timbre + log-F0 + SVD/Ward clustering."""
    if len(asr_segments) <= 1:
        return ["SPEAKER_00" for _ in asr_segments]

    try:
        audio, sr = sf.read(str(vocals_16k_wav), dtype="float32")
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)
        sr = int(sr)

        raw_feats: List[np.ndarray] = []
        valid_indices: List[int] = []
        f0_values: List[float] = []

        min_seg_dur = 0.40 if len(asr_segments) >= 12 else 0.30
        for idx, seg in enumerate(asr_segments):
            if (seg.end - seg.start) < min_seg_dur:
                continue
            s_idx = max(0, min(len(audio), int(seg.start * sr)))
            e_idx = max(s_idx, min(len(audio), int(seg.end * sr)))
            extracted = _extract_speaker_feature_vector(audio[s_idx:e_idx], sr)
            if extracted is None:
                continue
            vec, f0_med = extracted
            raw_feats.append(vec)
            valid_indices.append(idx)
            if f0_med is not None:
                f0_values.append(f0_med)

        if len(raw_feats) < 4:
            return ["SPEAKER_00" for _ in asr_segments]

        X = np.vstack(raw_feats).astype(np.float32)

        for col in (30, 31, 32):
            finite_mask = np.isfinite(X[:, col])
            fill_val = float(np.median(X[finite_mask, col])) if np.any(finite_mask) else float(np.log2(150.0))
            X[~finite_mask, col] = fill_val

        mean = np.mean(X, axis=0, keepdims=True)
        std = np.std(X, axis=0, keepdims=True)
        std = np.where(std < 1e-6, 1.0, std)
        Xz = (X - mean) / std

        weights = np.ones(X.shape[1], dtype=np.float32)
        weights[0:13] = 1.85    # MFCC 1..13 means (timbre)
        weights[13:26] = 0.65   # MFCC 1..13 stds
        weights[26:30] = 1.15   # Spectral shape
        weights[30:33] = 1.55   # log-F0 median/p25/p75 (pitch register)
        Xw = Xz * weights

        Xw_centered = Xw - np.mean(Xw, axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(Xw_centered, full_matrices=False)
        n_comp = min(10, Xw_centered.shape[0] - 1, Xw_centered.shape[1])
        proj = vt[:n_comp].T
        X_sub = Xw_centered @ proj
        norms = np.linalg.norm(X_sub, axis=1, keepdims=True)
        norms = np.where(norms < 1e-8, 1.0, norms)
        X_unit = X_sub / norms

        exact_speakers = _env_int_opt("DIARIZATION_NUM_SPEAKERS", 0)
        min_speakers = max(1, _env_int_opt("DIARIZATION_MIN_SPEAKERS", 2))
        max_speakers = max(min_speakers, _env_int_opt("DIARIZATION_MAX_SPEAKERS", 6))
        sil_threshold = _env_float_opt("DIARIZATION_SILHOUETTE_THRESHOLD", 0.10)

        max_possible_k = max(2, len(valid_indices) // 2)

        if exact_speakers >= 2:
            target_k = min(exact_speakers, max_possible_k)
            best_labels = _cluster_embeddings(X_unit, target_k)
            best_k = len(np.unique(best_labels))
            best_score = _cosine_silhouette_score(X_unit, best_labels)
        else:
            upper_k = min(max_speakers, max_possible_k)
            lower_k = min(upper_k, max(2, min_speakers))

            best_k = 1
            best_score = -1.0
            best_adjusted = -1.0
            best_labels = np.zeros(len(valid_indices), dtype=int)

            for k in range(lower_k, upper_k + 1):
                labels = _cluster_embeddings(X_unit, k)
                uniq = np.unique(labels)
                if len(uniq) < 2:
                    continue

                counts = [int(np.sum(labels == c)) for c in uniq]
                if sum(1 for c in counts if c >= 2) < 2 and len(valid_indices) >= 8:
                    continue

                score = _cosine_silhouette_score(X_unit, labels)
                adjusted = score + (0.015 * min(k - 2, 3) if k >= 3 else 0.0)
                if adjusted > best_adjusted:
                    best_adjusted = adjusted
                    best_score = score
                    best_k = k
                    best_labels = labels

        pitch_spread = (
            float(np.percentile(f0_values, 85) - np.percentile(f0_values, 15))
            if len(f0_values) >= 8
            else 0.0
        )
        effective_threshold = sil_threshold * (0.75 if pitch_spread >= 55.0 else 1.0)

        if exact_speakers < 2 and min_speakers <= 1 and best_score < effective_threshold:
            logger.info(
                "Acoustic speaker clustering kept 1 speaker (best silhouette=%.3f < %.3f, pitch_spread=%.1fHz).",
                best_score,
                effective_threshold,
                pitch_spread,
            )
            return ["SPEAKER_00" for _ in asr_segments]

        uniq = sorted(int(c) for c in np.unique(best_labels))
        centroids: Dict[int, np.ndarray] = {}
        for c in uniq:
            cen = np.mean(X_unit[best_labels == c], axis=0)
            nrm = float(np.linalg.norm(cen))
            centroids[c] = cen / nrm if nrm > 1e-8 else cen

        assigned_valid: Dict[int, str] = {
            seg_idx: f"RAW_SPK_{int(lbl):02d}"
            for seg_idx, lbl in zip(valid_indices, best_labels)
        }

        w_center = np.mean(Xw, axis=0)
        final_speakers: List[str] = []
        for idx, seg in enumerate(asr_segments):
            if idx in assigned_valid:
                final_speakers.append(assigned_valid[idx])
                continue

            s_idx = max(0, min(len(audio), int(seg.start * sr)))
            e_idx = max(s_idx, min(len(audio), int(seg.end * sr)))
            extracted = _extract_speaker_feature_vector(audio[s_idx:e_idx], sr)
            if extracted is not None:
                vec, _ = extracted
                for col in (30, 31, 32):
                    if not np.isfinite(vec[col]):
                        vec[col] = float(mean[0, col])
                vz = ((vec - mean[0]) / std[0]) * weights
                v_sub = (vz - w_center) @ proj
                vn = float(np.linalg.norm(v_sub))
                if vn > 1e-8:
                    v_unit = v_sub / vn
                    best_c = max(centroids.keys(), key=lambda c: float(np.dot(v_unit, centroids[c])))
                    final_speakers.append(f"RAW_SPK_{best_c:02d}")
                    continue

            nearest_idx = min(valid_indices, key=lambda vi: abs(asr_segments[vi].start - seg.start))
            final_speakers.append(assigned_valid[nearest_idx])

        for i in range(1, len(final_speakers) - 1):
            seg = asr_segments[i]
            if (
                (seg.end - seg.start) < 0.45
                and final_speakers[i - 1] == final_speakers[i + 1]
                and final_speakers[i] != final_speakers[i - 1]
            ):
                final_speakers[i] = final_speakers[i - 1]

        final_speakers = _reorder_speakers_by_speech_time(asr_segments, final_speakers)
        logger.info(
            "Acoustic speaker clustering identified %d speaker(s) (cosine silhouette=%.3f, pitch_spread=%.1fHz)",
            len(set(final_speakers)),
            best_score,
            pitch_spread,
        )
        return final_speakers
    except Exception as exc:
        logger.warning("Acoustic clustering fallback encountered error (%s); defaulting to SPEAKER_00.", exc)
        return ["SPEAKER_00" for _ in asr_segments]


def _align_asr_with_pyannote_turns(
    asr_segments: List[RawASRSegment],
    turns: List[DiarizedTurn],
) -> List[str]:
    """Assign each Whisper segment to the speaker turn with maximum temporal overlap."""
    assigned: List[str] = []

    for seg in asr_segments:
        overlaps: Dict[str, float] = {}
        for turn in turns:
            inter = min(seg.end, turn.end) - max(seg.start, turn.start)
            if inter > 0:
                overlaps[turn.speaker_id] = overlaps.get(turn.speaker_id, 0.0) + inter

        if overlaps:
            raw_spk = max(overlaps.items(), key=lambda kv: kv[1])[0]
        else:
            mid = 0.5 * (seg.start + seg.end)
            nearest = min(turns, key=lambda t: abs(0.5 * (t.start + t.end) - mid))
            raw_spk = nearest.speaker_id

        assigned.append(raw_spk)

    return _reorder_speakers_by_speech_time(asr_segments, assigned)


_VALID_GENDERS = {"male", "female"}
_VALID_AGE_GROUPS = {"child", "youth", "adult", "elder"}


def _load_vocal_snr_windows(job_dir: Path) -> List[Dict[str, Any]]:
    """Load per-second vocal-to-accompaniment SNR windows from `stems/vocal_snr.json` if present."""
    snr_path = job_dir / "stems" / "vocal_snr.json"
    if not snr_path.is_file():
        return []
    try:
        data = json.loads(snr_path.read_text(encoding="utf-8"))
        windows = data.get("windows", []) if isinstance(data, dict) else data
        return [w for w in windows if isinstance(w, dict) and "snr_db" in w]
    except Exception as exc:
        logger.debug("Could not read vocal_snr.json (%s): %s", snr_path, exc)
        return []


def _segment_mean_snr_db(
    start_sec: float,
    end_sec: float,
    snr_windows: List[Dict[str, Any]],
) -> Optional[float]:
    """Compute overlap-weighted average vocal SNR (dB) over `[start_sec, end_sec]`."""
    if not snr_windows or end_sec <= start_sec:
        return None
    weighted_sum = 0.0
    total_overlap = 0.0
    for win in snr_windows:
        try:
            w_s = float(win.get("start", 0.0))
            w_e = float(win.get("end", w_s + 1.0))
            snr_db = float(win["snr_db"])
        except (TypeError, ValueError, KeyError):
            continue
        overlap = min(end_sec, w_e) - max(start_sec, w_s)
        if overlap > 0.0:
            weighted_sum += snr_db * overlap
            total_overlap += overlap
    if total_overlap <= 1e-6:
        return None
    return weighted_sum / total_overlap


def _majority_trait(values: List[Optional[str]], valid_set: set[str]) -> Optional[str]:
    counts = Counter(v for v in values if v in valid_set)
    if not counts:
        return None
    return counts.most_common(1)[0][0]


async def _extract_clean_speaker_references(
    vocals_wav: Path,
    segments: List[TranscriptSegment],
    job_dir: Path,
) -> List[SpeakerProfile]:
    """Extract a clean 6-15 second 48kHz reference audio clip per speaker, prioritizing high-SNR dry speech."""
    speakers_dir = job_dir / "speakers"
    speakers_dir.mkdir(parents=True, exist_ok=True)

    # Prefer cleaned 48kHz mono vocal reference stem when available, falling back to `vocals_wav`
    clean_ref_candidate = job_dir / "stems" / "vocals_clean_ref.wav"
    source_vocals = (
        clean_ref_candidate
        if (clean_ref_candidate.is_file() and clean_ref_candidate.stat().st_size > 44)
        else vocals_wav
    )
    snr_windows = _load_vocal_snr_windows(job_dir)

    audio, sr = await asyncio.to_thread(sf.read, str(source_vocals), dtype="float32")
    mono = np.mean(audio, axis=1) if audio.ndim > 1 else audio

    by_speaker: Dict[str, List[TranscriptSegment]] = {}
    for seg in segments:
        by_speaker.setdefault(seg.speaker_id, []).append(seg)

    # Clean up stale speaker reference WAVs if speaker IDs changed on retry
    active_ref_names = {f"{spk_id}_ref.wav" for spk_id in by_speaker.keys()}
    for old_ref in speakers_dir.glob("*_ref.wav"):
        if old_ref.name not in active_ref_names:
            old_ref.unlink(missing_ok=True)

    min_sec = settings.ref_clip_min_sec
    max_sec = settings.ref_clip_max_sec
    target_sec = min(max(settings.ref_clip_target_sec, min_sec), max_sec)

    profiles: List[SpeakerProfile] = []

    for spk_idx, (speaker_id, spk_segs) in enumerate(sorted(by_speaker.items()), start=1):
        total_speech = round(sum(max(0.0, s.end - s.start) for s in spk_segs), 3)
        other_segs = [s for s in segments if s.speaker_id != speaker_id]

        scored_clips: List[Tuple[float, np.ndarray]] = []
        for seg in spk_segs:
            s_sample = max(0, int(seg.start * sr))
            e_sample = min(len(mono), int(seg.end * sr))
            if e_sample - s_sample < int(0.35 * sr):
                continue
            chunk = mono[s_sample:e_sample]
            rms = float(np.sqrt(np.mean(np.square(chunk)) + 1e-9))
            if rms < 0.008:
                continue
            peak = float(np.max(np.abs(chunk)) + 1e-9)
            dur = (e_sample - s_sample) / sr

            overlap_sec = sum(
                max(0.0, min(seg.end, o.end) - max(seg.start, o.start))
                for o in other_segs
            )
            overlap_ratio = overlap_sec / max(0.1, dur)
            overlap_penalty = max(0.05, 1.0 - overlap_ratio * 2.0)

            dur_bonus = 1.30 if 1.5 <= dur <= 9.0 else 0.85
            crest_penalty = 0.7 if peak > 0.99 else 1.0

            # Prioritize high-SNR dry speech segments using Stage 1 `vocal_snr.json`
            avg_snr = _segment_mean_snr_db(seg.start, seg.end, snr_windows)
            snr_weight = (
                float(np.clip(0.25 + (avg_snr + 5.0) / 15.0, 0.15, 2.5))
                if avg_snr is not None
                else 1.0
            )
            score = rms * dur_bonus * crest_penalty * overlap_penalty * snr_weight
            scored_clips.append((score, chunk))

        scored_clips.sort(key=lambda item: item[0], reverse=True)

        selected_chunks: List[np.ndarray] = []
        accumulated_sec = 0.0
        pause_samples = np.zeros(int(0.14 * sr), dtype=np.float32)
        fade_len = max(1, int(0.025 * sr))

        for _, chunk in scored_clips:
            chunk_sec = len(chunk) / sr
            if accumulated_sec >= target_sec:
                break

            if accumulated_sec + chunk_sec > max_sec:
                needed_sec = max_sec - accumulated_sec
                if needed_sec < 0.8 and accumulated_sec >= min_sec:
                    break
                chunk = chunk[: int(needed_sec * sr)]
                chunk_sec = len(chunk) / sr

            shaped = chunk.copy()
            if len(shaped) > 2 * fade_len:
                fade_in = np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
                fade_out = np.linspace(1.0, 0.0, fade_len, dtype=np.float32)
                shaped[:fade_len] *= fade_in
                shaped[-fade_len:] *= fade_out

            if selected_chunks:
                selected_chunks.append(pause_samples)
                accumulated_sec += len(pause_samples) / sr
            selected_chunks.append(shaped)
            accumulated_sec += chunk_sec

        if not selected_chunks:
            first = spk_segs[0]
            s_sample = max(0, int(first.start * sr))
            e_sample = min(len(mono), max(s_sample + int(1.0 * sr), int(first.end * sr)))
            selected_chunks = [mono[s_sample:e_sample]]

        assembled = np.concatenate(selected_chunks)

        if (len(assembled) / sr) < min_sec and len(assembled) > int(0.5 * sr):
            logger.info(
                "Speaker %s has only %.2fs total speech; extending reference clip to %.1fs minimum.",
                speaker_id,
                len(assembled) / sr,
                min_sec,
            )
            blocks = [assembled]
            cur_len = len(assembled)
            target_min_samples = int((min_sec + 0.4) * sr)
            while cur_len < target_min_samples:
                blocks.append(pause_samples)
                blocks.append(assembled)
                cur_len += len(pause_samples) + len(assembled)
            assembled = np.concatenate(blocks)[: int(max_sec * sr)]

        raw_ref_path = speakers_dir / f"{speaker_id}_raw.wav"
        clean_ref_path = speakers_dir / f"{speaker_id}_ref.wav"
        await asyncio.to_thread(sf.write, str(raw_ref_path), assembled, sr)

        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(raw_ref_path),
            "-af",
            "highpass=f=70,alimiter=limit=0.88:level=false",
            "-acodec",
            "pcm_s16le",
            "-ar",
            "48000",
            "-ac",
            "1",
            str(clean_ref_path),
        ]
        await run_cmd(cmd)
        raw_ref_path.unlink(missing_ok=True)

        ref_info = await asyncio.to_thread(sf.info, str(clean_ref_path))
        ref_dur = round(float(ref_info.duration), 3)

        spk_gender = _majority_trait([s.inferred_gender for s in spk_segs], _VALID_GENDERS)
        spk_age = _majority_trait([s.inferred_age for s in spk_segs], _VALID_AGE_GROUPS)

        profiles.append(
            SpeakerProfile(
                speaker_id=speaker_id,
                label=f"Speaker {spk_idx}",
                reference_audio_relpath=clean_ref_path.relative_to(job_dir).as_posix(),
                reference_duration_sec=ref_dur,
                segment_count=len(spk_segs),
                total_speech_sec=total_speech,
                default_voice_profile="clone",
                gender=spk_gender,
                age_group=spk_age,
            )
        )
        logger.info(
            "Extracted reference clip for %s: %.2fs (%d segments, 48kHz PCM, gender=%s, age=%s)",
            speaker_id,
            ref_dur,
            len(spk_segs),
            spk_gender or "?",
            spk_age or "?",
        )

    return profiles


def _smooth_speaker_continuity_sync(
    vocals_16k_wav: Path,
    asr_segments: List[RawASRSegment],
    speaker_ids: List[str],
    max_gap_sec: float = _SPEAKER_CONTINUITY_MAX_GAP_SEC,
    min_cosine: float = _SPEAKER_CONTINUITY_MIN_COSINE,
) -> Tuple[List[str], List[Optional[str]], List[Optional[str]]]:
    """Smooth consecutive segments separated by `< 2.2s` onto the same `speaker_id` when their
    acoustic speaker embeddings have high cosine similarity (`>= 0.72`) and matching gender/age."""
    n = len(asr_segments)
    genders: List[Optional[str]] = [None] * n
    ages: List[Optional[str]] = [None] * n
    if n == 0 or len(speaker_ids) != n or not vocals_16k_wav or not vocals_16k_wav.is_file():
        return list(speaker_ids), genders, ages

    try:
        from backend.pipeline.tts_cloning import _analyze_voice_traits_sync

        audio, sr = sf.read(str(vocals_16k_wav), dtype="float32")
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)
        sr = int(sr)
        if sr <= 0 or audio.size == 0:
            return list(speaker_ids), genders, ages

        embeddings: List[Optional[np.ndarray]] = [None] * n
        for idx, seg in enumerate(asr_segments):
            s_idx = max(0, min(audio.size, int(round(seg.start * sr))))
            e_idx = max(s_idx, min(audio.size, int(round(seg.end * sr))))
            if e_idx - s_idx < int(0.18 * sr):
                continue
            traits = _analyze_voice_traits_sync(audio[s_idx:e_idx], sr)
            if traits is None:
                continue
            emb = traits.get("embedding")
            if isinstance(emb, np.ndarray) and emb.ndim == 1 and np.all(np.isfinite(emb)):
                embeddings[idx] = emb.astype(np.float32, copy=False)
            g = traits.get("gender")
            a = traits.get("age_group")
            if g in _VALID_GENDERS:
                genders[idx] = g
            if a in _VALID_AGE_GROUPS:
                ages[idx] = a

        smoothed = list(speaker_ids)
        merged_transitions = 0
        for idx in range(1, n):
            if smoothed[idx] == smoothed[idx - 1]:
                continue
            gap = asr_segments[idx].start - asr_segments[idx - 1].end
            if gap >= max_gap_sec:
                continue
            e_prev = embeddings[idx - 1]
            e_curr = embeddings[idx]
            if e_prev is None or e_curr is None or e_prev.shape != e_curr.shape:
                continue
            if (
                genders[idx - 1] not in _VALID_GENDERS
                or genders[idx] != genders[idx - 1]
                or ages[idx - 1] not in _VALID_AGE_GROUPS
                or ages[idx] != ages[idx - 1]
            ):
                continue
            cos_sim = float(np.dot(e_prev, e_curr))
            if cos_sim >= min_cosine:
                logger.info(
                    "Speaker continuity smoothed seg #%d (%s -> %s, gap=%.2fs, cos=%.3f, %s/%s)",
                    idx + 1,
                    smoothed[idx],
                    smoothed[idx - 1],
                    gap,
                    cos_sim,
                    genders[idx],
                    ages[idx],
                )
                smoothed[idx] = smoothed[idx - 1]
                merged_transitions += 1

        if merged_transitions:
            smoothed = _reorder_speakers_by_speech_time(asr_segments, smoothed)
            logger.info(
                "Speaker continuity smoothing merged %d mid-turn switch(es) -> %d speaker(s).",
                merged_transitions,
                len(set(smoothed)),
            )
        return smoothed, genders, ages
    except Exception as exc:
        logger.warning("Speaker continuity smoothing skipped: %s", exc)
        return list(speaker_ids), genders, ages


def _load_video_ocr_engine() -> Optional[Tuple[str, Callable[[np.ndarray], List[Tuple[str, float]]]]]:
    """Load an optional local Chinese OCR backend (RapidOCR / PaddleOCR / EasyOCR), failing open if absent."""
    for mod_name in ("rapidocr_onnxruntime", "rapidocr"):
        if importlib.util.find_spec(mod_name) is not None:
            try:
                mod = __import__(mod_name, fromlist=["RapidOCR"])
                ocr_cls = getattr(mod, "RapidOCR", None)
                if ocr_cls is None:
                    continue

                init_kwargs: Dict[str, Any] = {}
                try:
                    init_sig = inspect.signature(ocr_cls.__init__)
                    init_params = init_sig.parameters
                    accepts_var_kw = any(
                        p.kind == inspect.Parameter.VAR_KEYWORD for p in init_params.values()
                    )
                    if "use_cls" in init_params or accepts_var_kw:
                        init_kwargs["use_cls"] = False
                    if accepts_var_kw or "det_limit_type" in init_params:
                        # Prevent default limit_type='min' (736px) from upscaling wide subtitle bands
                        # (e.g. 130x960 -> 736x5435) and stalling CPU ONNX inference.
                        init_kwargs["det_limit_type"] = "max"
                    if accepts_var_kw or "det_limit_side_len" in init_params:
                        init_kwargs["det_limit_side_len"] = 640
                    if accepts_var_kw or "intra_op_num_threads" in init_params:
                        init_kwargs["intra_op_num_threads"] = min(8, max(2, (os.cpu_count() or 4) // 2))
                    if accepts_var_kw or "inter_op_num_threads" in init_params:
                        init_kwargs["inter_op_num_threads"] = 1
                except (TypeError, ValueError):
                    pass

                try:
                    engine = ocr_cls(**init_kwargs)
                except Exception:
                    try:
                        engine = ocr_cls(use_cls=False) if "use_cls" in init_kwargs else ocr_cls()
                    except Exception:
                        engine = ocr_cls()

                call_kwargs: Dict[str, Any] = {}
                try:
                    call_sig = inspect.signature(engine.__call__)
                    call_params = call_sig.parameters
                    if "use_cls" in call_params or any(
                        p.kind == inspect.Parameter.VAR_KEYWORD for p in call_params.values()
                    ):
                        call_kwargs["use_cls"] = False
                except (TypeError, ValueError):
                    pass

                def _run_rapid(
                    img: np.ndarray,
                    _engine: Any = engine,
                    _call_kwargs: Dict[str, Any] = call_kwargs,
                ) -> List[Tuple[str, float]]:
                    res = _engine(img, **_call_kwargs) if _call_kwargs else _engine(img)
                    items = res[0] if isinstance(res, tuple) else res
                    if not items:
                        return []
                    out: List[Tuple[str, float]] = []
                    for row in items:
                        if isinstance(row, (list, tuple)) and len(row) >= 3:
                            txt = str(row[1] or "").strip()
                            try:
                                conf = float(row[2])
                            except (TypeError, ValueError):
                                conf = 0.8
                            if txt:
                                out.append((txt, conf))
                    return out

                return mod_name, _run_rapid
            except Exception as exc:
                logger.debug("Optional OCR backend %s unavailable: %s", mod_name, exc)

    if importlib.util.find_spec("paddleocr") is not None:
        try:
            from paddleocr import PaddleOCR

            engine = PaddleOCR(use_angle_cls=False, lang="ch", show_log=False)

            def _run_paddle(img: np.ndarray) -> List[Tuple[str, float]]:
                res = engine.ocr(img, cls=False)
                if not res:
                    return []
                lines = res[0] if isinstance(res, list) and res and isinstance(res[0], list) else res
                out: List[Tuple[str, float]] = []
                for row in lines or []:
                    if isinstance(row, (list, tuple)) and len(row) >= 2 and isinstance(row[1], (list, tuple)):
                        txt = str(row[1][0] or "").strip()
                        try:
                            conf = float(row[1][1])
                        except (TypeError, ValueError):
                            conf = 0.8
                        if txt:
                            out.append((txt, conf))
                return out

            return "paddleocr", _run_paddle
        except Exception as exc:
            logger.debug("Optional OCR backend paddleocr unavailable: %s", exc)

    if importlib.util.find_spec("easyocr") is not None:
        try:
            import easyocr

            use_gpu = False
            try:
                import torch

                use_gpu = bool(torch.cuda.is_available())
            except Exception:
                use_gpu = False
            reader = easyocr.Reader(["ch_sim"], gpu=use_gpu, verbose=False)

            def _run_easy(img: np.ndarray) -> List[Tuple[str, float]]:
                res = reader.readtext(img, detail=1)
                out: List[Tuple[str, float]] = []
                for row in res or []:
                    if isinstance(row, (list, tuple)) and len(row) >= 3:
                        txt = str(row[1] or "").strip()
                        try:
                            conf = float(row[2])
                        except (TypeError, ValueError):
                            conf = 0.8
                        if txt:
                            out.append((txt, conf))
                return out

            return "easyocr", _run_easy
        except Exception as exc:
            logger.debug("Optional OCR backend easyocr unavailable: %s", exc)

    return None


@dataclass
class _HardsubSpan:
    start: float
    end: float
    text: str
    confidence: float


def _cjk_only(text: str) -> str:
    return "".join(_CJK_RE.findall(text or ""))


def _select_ocr_sample_frames_for_segment(
    seg_start: float,
    seg_end: float,
    fps: float,
    max_frame_idx: Optional[int],
    max_frames_per_seg: int = 3,
) -> List[int]:
    """Choose 2-3 representative video frame indices inside `[seg.start - 0.15, seg.end + 0.15]`.

    Samples at 30% and 65% of the segment duration (plus 50% for clips >= 2.0s), capped at ~1 fps
    for long clips and bounded by `max_frames_per_seg`.
    """
    dur = max(0.05, float(seg_end) - float(seg_start))
    win_start = max(0.0, float(seg_start) - 0.15)
    win_end = max(win_start + 0.05, float(seg_end) + 0.15)
    cap_n = max(1, int(max_frames_per_seg))

    if cap_n == 1:
        times = [float(seg_start) + dur * 0.50]
    elif dur < 2.0 or cap_n == 2:
        fracs = (0.30, 0.65)[:cap_n]
        times = [float(seg_start) + dur * f for f in fracs]
    else:
        # >= 2.0s: 30%, 50%, 65% by default (or evenly spaced at <= ~1 fps when cap_n > 3)
        n_pts = min(cap_n, max(3, int(dur)))
        if n_pts == 3:
            fracs_list = [0.30, 0.50, 0.65]
        else:
            fracs_list = list(np.linspace(0.20, 0.80, n_pts))
        times = [float(seg_start) + dur * float(f) for f in fracs_list]

    frames: List[int] = []
    seen: set[int] = set()
    for t_sec in times:
        clamped_t = max(win_start, min(win_end, t_sec))
        f_idx = max(0, int(round(clamped_t * fps)))
        if max_frame_idx is not None:
            f_idx = min(max_frame_idx, f_idx)
        if f_idx not in seen:
            seen.add(f_idx)
            frames.append(f_idx)
    frames.sort()
    return frames


def _align_with_video_hardsubs(
    segments: List[RawASRSegment],
    job_dir: Path,
    vocals_16k_wav: Optional[Path] = None,
    on_progress_sync: Optional[Callable[[float, str], None]] = None,
) -> List[RawASRSegment]:
    """Optional Stage 2 clip-window video hardsub text correction (enabled via `STAGE2_USE_VIDEO_OCR=true`).

    Samples only 2-3 representative frames inside each detected Whisper segment window
    (`[seg.start - 0.15, seg.end + 0.15]`), skipping non-speech video frames via `cap.grab()`,
    reusing OCR across visually identical frames (mean abs diff < 3.0), downscaling wide bands
    to <= 960px, and enforcing a strict wall-clock budget (`STAGE2_OCR_TIMEOUT_SEC`, default 90s).
    Fails open gracefully when disabled, timed out, or when OpenCV/OCR is absent.
    """
    if not segments or not _env_bool_opt("STAGE2_USE_VIDEO_OCR", settings.stage2_use_video_ocr):
        return segments

    video_path = _find_original_media(job_dir)
    if video_path is None or video_path.suffix.lower() not in {".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi", ".ts"}:
        logger.debug("STAGE2_USE_VIDEO_OCR enabled, but no video file found in %s; skipping.", job_dir)
        return segments

    if importlib.util.find_spec("cv2") is None:
        logger.warning(
            "STAGE2_USE_VIDEO_OCR=true requested, but OpenCV (`cv2`) is not installed; skipping hardsub alignment."
        )
        return segments

    ocr_timeout_sec = max(5.0, _env_float_opt("STAGE2_OCR_TIMEOUT_SEC", 90.0))
    max_frames_per_seg = max(1, _env_int_opt("STAGE2_OCR_MAX_FRAMES_PER_SEG", 3))
    t0 = time.monotonic()

    ocr_loaded = _load_video_ocr_engine()
    if ocr_loaded is None:
        logger.warning(
            "STAGE2_USE_VIDEO_OCR=true requested, but no OCR engine (rapidocr/paddleocr/easyocr) is installed; "
            "skipping hardsub alignment."
        )
        return segments

    backend_name, run_ocr = ocr_loaded
    cap = None
    try:
        import cv2

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            logger.warning("STAGE2_USE_VIDEO_OCR could not open video %s; skipping.", video_path.name)
            return segments

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        if fps <= 0.1 or fps > 240.0:
            fps = 25.0
        total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        max_frame_idx = (total_video_frames - 1) if total_video_frames > 0 else None

        # Plan representative frames only for Chinese segments (skipping non-speech video completely)
        zh_indices = [
            idx
            for idx, seg in enumerate(segments)
            if seg.lang == "zh" and bool(_cjk_only(seg.text))
        ]
        if not zh_indices:
            return segments

        seg_target_frames: Dict[int, List[int]] = {}
        planned_total_frames = 0
        for idx in zh_indices:
            seg = segments[idx]
            f_list = _select_ocr_sample_frames_for_segment(
                seg.start,
                seg.end,
                fps=fps,
                max_frame_idx=max_frame_idx,
                max_frames_per_seg=max_frames_per_seg,
            )
            seg_target_frames[idx] = f_list
            planned_total_frames += len(f_list)

        total_segs = len(segments)
        logger.info(
            "Running Stage 2 clip-window video hardsub OCR (%s, %d/%d ZH segs, ~%d target frames, "
            "max=%d/seg, timeout=%.0fs, band y=78%%..96%% x=12%%..88%%) on %s...",
            backend_name,
            len(zh_indices),
            total_segs,
            planned_total_frames,
            max_frames_per_seg,
            ocr_timeout_sec,
            video_path.name,
        )

        # Preserve original segments by default so timeout or fail-open keeps all remaining Whisper lines intact
        aligned: List[RawASRSegment] = list(segments)

        cur_frame = -1
        prev_sig: Optional[np.ndarray] = None
        prev_text = ""
        prev_conf = 0.0
        frame_ocr_cache: Dict[int, Tuple[str, float]] = {}

        ocr_calls = 0
        diff_skipped = 0
        early_skipped = 0
        text_fixed = 0
        scanned_segs = 0
        timed_out = False
        eof = False

        # Seek threshold: for huge non-speech gaps (> 6s, e.g. intros/credits/action scenes),
        # keyframe seek is much faster than software-decoding hundreds of unused frames.
        seek_gap_frames = max(120, int(round(fps * 6.0)))

        def _ocr_at_frame(target_frame: int) -> Optional[Tuple[str, float]]:
            nonlocal cur_frame, prev_sig, prev_text, prev_conf, ocr_calls, diff_skipped, eof
            if target_frame in frame_ocr_cache:
                return frame_ocr_cache[target_frame]
            if eof:
                return None

            gap = target_frame - cur_frame
            if gap > seek_gap_frames:
                if cap.set(cv2.CAP_PROP_POS_FRAMES, float(target_frame)):
                    cur_frame = target_frame - 1
            elif gap < 0:
                if cap.set(cv2.CAP_PROP_POS_FRAMES, float(target_frame)):
                    cur_frame = target_frame - 1
                else:
                    return None

            while cur_frame < target_frame:
                if not cap.grab():
                    eof = True
                    return None
                cur_frame += 1

            ok, frame = cap.retrieve()
            if not ok or frame is None:
                return None

            h, w = frame.shape[:2]
            y0 = max(0, min(h - 1, int(round(h * 0.78))))
            y1 = max(y0 + 1, min(h, int(round(h * 0.96))))
            x0 = max(0, min(w - 1, int(round(w * 0.12))))
            x1 = max(x0 + 1, min(w, int(round(w * 0.88))))
            band = frame[y0:y1, x0:x1]

            gray = cv2.cvtColor(band, cv2.COLOR_BGR2GRAY)
            sig = cv2.resize(gray, (48, 16), interpolation=cv2.INTER_AREA).astype(np.float32)

            if prev_sig is not None and float(np.mean(np.abs(sig - prev_sig))) < 3.0:
                diff_skipped += 1
                cur_text, cur_conf = prev_text, prev_conf
            else:
                prev_sig = sig
                bh, bw = band.shape[:2]
                if bw > 960:
                    scale = 960.0 / float(bw)
                    ocr_band = cv2.resize(
                        band,
                        (960, max(1, int(round(bh * scale)))),
                        interpolation=cv2.INTER_AREA,
                    )
                else:
                    ocr_band = band

                ocr_calls += 1
                ocr_rows = run_ocr(ocr_band)
                zh_parts: List[str] = []
                confs: List[float] = []
                for raw_txt, conf in ocr_rows:
                    if conf < 0.45:
                        continue
                    cleaned = _clean_chinese_asr_text(raw_txt)
                    if len(_cjk_only(cleaned)) >= 1:
                        zh_parts.append(cleaned)
                        confs.append(conf)
                cur_text = "".join(zh_parts).strip()
                cur_conf = float(np.mean(confs)) if confs else 0.0
                if len(_cjk_only(cur_text)) < 2:
                    cur_text = ""
                    cur_conf = 0.0
                prev_text, prev_conf = cur_text, cur_conf

            frame_ocr_cache[target_frame] = (cur_text, cur_conf)
            return cur_text, cur_conf

        for seg_idx, seg in enumerate(segments):
            elapsed = time.monotonic() - t0
            if elapsed > ocr_timeout_sec:
                timed_out = True
                logger.warning(
                    "OCR timeout reached at seg %d/%d (elapsed=%.1fs > %.0fs); "
                    "keeping %d already-corrected line(s) and remaining Whisper text.",
                    scanned_segs,
                    total_segs,
                    elapsed,
                    ocr_timeout_sec,
                    text_fixed,
                )
                break

            target_frames = seg_target_frames.get(seg_idx)
            if target_frames and not eof:
                seg_cjk = _cjk_only(seg.text)
                votes: List[Tuple[str, float]] = []

                for f_pos, target_frame in enumerate(target_frames):
                    if (time.monotonic() - t0) > ocr_timeout_sec:
                        timed_out = True
                        logger.warning(
                            "OCR timeout reached at seg %d/%d (elapsed=%.1fs > %.0fs); "
                            "keeping %d already-corrected line(s) and remaining Whisper text.",
                            scanned_segs,
                            total_segs,
                            time.monotonic() - t0,
                            ocr_timeout_sec,
                            text_fixed,
                        )
                        break

                    obs = _ocr_at_frame(target_frame)
                    if obs is None:
                        continue
                    ocr_txt, ocr_conf = obs
                    if not ocr_txt:
                        continue
                    votes.append((ocr_txt, ocr_conf))

                    # Early-exit remaining frames of this segment if frame #1 already matches Whisper
                    # with high confidence, or if two frames already agree on the exact same text.
                    remaining = len(target_frames) - (f_pos + 1)
                    if remaining > 0:
                        if ocr_conf >= 0.85 and _cjk_only(ocr_txt) == seg_cjk:
                            early_skipped += remaining
                            break
                        if len(votes) >= 2 and _cjk_only(votes[-1][0]) == _cjk_only(votes[-2][0]):
                            early_skipped += remaining
                            break

                if timed_out:
                    break

                if votes:
                    counts = Counter(txt for txt, _ in votes)
                    best_text = max(
                        counts.keys(),
                        key=lambda k: (
                            counts[k],
                            max(c for t, c in votes if t == k),
                            SequenceMatcher(None, seg_cjk, _cjk_only(k)).ratio(),
                        ),
                    )
                    best_conf = float(np.mean([c for t, c in votes if t == best_text]))
                    ocr_clean = _clean_chinese_asr_text(best_text)
                    ocr_cjk = _cjk_only(ocr_clean)
                    if (
                        ocr_clean
                        and ocr_cjk
                        and ocr_cjk != seg_cjk
                        and not _is_whisper_hallucination(ocr_clean)
                        and not _is_nonverbal_filler_or_tag(ocr_clean)
                    ):
                        len_ratio = len(ocr_cjk) / max(1.0, float(len(seg_cjk)))
                        char_sim = SequenceMatcher(None, seg_cjk, ocr_cjk).ratio()
                        if 0.50 <= len_ratio <= 1.80 and (
                            char_sim >= 0.38
                            or (best_conf >= 0.82 and abs(len(ocr_cjk) - len(seg_cjk)) <= 1 and char_sim >= 0.25)
                        ):
                            trailing_punct = ""
                            stripped_asr = seg.text.rstrip()
                            if (
                                stripped_asr
                                and stripped_asr[-1] in _SENTENCE_END_CHARS
                                and ocr_clean[-1] not in _SENTENCE_END_CHARS
                            ):
                                trailing_punct = stripped_asr[-1]
                            candidate = _clean_chinese_asr_text(f"{ocr_clean}{trailing_punct}")
                            if candidate and not _is_whisper_hallucination(candidate):
                                logger.info(
                                    "Hardsub OCR corrected clip [%.2fs-%.2fs]: %r -> %r (sim=%.2f, conf=%.2f)",
                                    seg.start,
                                    seg.end,
                                    seg.text,
                                    candidate,
                                    char_sim,
                                    best_conf,
                                )
                                aligned[seg_idx] = RawASRSegment(
                                    start=seg.start,
                                    end=seg.end,
                                    text=candidate,
                                    lang=seg.lang,
                                    words=seg.words,
                                )
                                text_fixed += 1

            scanned_segs += 1
            if scanned_segs % 25 == 0 or scanned_segs == total_segs:
                now_elapsed = time.monotonic() - t0
                logger.info(
                    "[Stage 2 OCR] %d/%d segments scanned (elapsed=%.1fs, ocr_calls=%d, diff_skip=%d, early_skip=%d, fixed=%d)...",
                    scanned_segs,
                    total_segs,
                    now_elapsed,
                    ocr_calls,
                    diff_skipped,
                    early_skipped,
                    text_fixed,
                )
                if on_progress_sync is not None:
                    pct = round(32.0 + 4.5 * (scanned_segs / max(1, total_segs)), 1)
                    on_progress_sync(
                        pct,
                        f"Video hardsub OCR ({scanned_segs}/{total_segs} segments, {text_fixed} corrected)...",
                    )

        total_elapsed = time.monotonic() - t0
        logger.info(
            "Video hardsub OCR %s: %d/%d segments scanned in %.1fs "
            "(ocr_calls=%d, diff_skipped=%d, early_skipped=%d, corrected=%d).",
            "timed out (fail-open)" if timed_out else "complete",
            scanned_segs,
            total_segs,
            total_elapsed,
            ocr_calls,
            diff_skipped,
            early_skipped,
            text_fixed,
        )
        return aligned
    except Exception as exc:
        logger.warning("Optional video hardsub alignment failed open (%s); keeping Whisper segments.", exc)
        return segments
    finally:
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass


def _split_segment_text_at_time(
    seg: RawASRSegment,
    split_t: float,
) -> Optional[Tuple[str, str, Optional[List[Tuple[float, float, str]]], Optional[List[Tuple[float, float, str]]]]]:
    """Split a segment's text cleanly at `split_t`, using word timestamps first and punctuation/ratio fallback."""
    if seg.words:
        left_w = [w for w in seg.words if 0.5 * (w[0] + w[1]) <= split_t]
        right_w = [w for w in seg.words if 0.5 * (w[0] + w[1]) > split_t]
        if left_w and right_w:
            l_txt = _clean_subtitle_text(re.sub(r"\s+", " ", "".join(w[2] for w in left_w)).strip(), seg.lang)
            r_txt = _clean_subtitle_text(re.sub(r"\s+", " ", "".join(w[2] for w in right_w)).strip(), seg.lang)
            if l_txt and r_txt:
                return l_txt, r_txt, left_w, right_w

    raw = (seg.text or "").strip()
    if len(raw) < 4:
        return None
    dur = max(0.05, seg.end - seg.start)
    ratio = float(np.clip((split_t - seg.start) / dur, 0.18, 0.82))
    target_idx = int(round(ratio * len(raw)))

    # Prefer splitting right after punctuation near target_idx
    punct_chars = set(_SENTENCE_END_CHARS) | set(_CLAUSE_PAUSE_CHARS)
    best_split: Optional[int] = None
    best_dist = len(raw) + 1
    for i, ch in enumerate(raw):
        if ch in punct_chars:
            cand = i + 1
            if 1 <= cand <= len(raw) - 1:
                dist = abs(cand - target_idx)
                if dist < best_dist:
                    best_dist = dist
                    best_split = cand

    if best_split is not None and best_dist <= max(3, int(len(raw) * 0.35)):
        split_idx = best_split
    elif seg.lang == "zh" or _CJK_RE.search(raw):
        split_idx = max(2, min(len(raw) - 2, target_idx))
    else:
        spaces = [i for i, ch in enumerate(raw) if ch.isspace() and 2 <= i <= len(raw) - 2]
        if not spaces:
            return None
        split_idx = min(spaces, key=lambda i: abs(i - target_idx))

    l_txt = _clean_subtitle_text(raw[:split_idx].strip(), seg.lang)
    r_txt = _clean_subtitle_text(raw[split_idx:].strip(), seg.lang)
    if not l_txt or not r_txt:
        return None
    return l_txt, r_txt, None, None


def _rebalance_chinese_clips(
    segments: List[RawASRSegment],
    speaker_ids: List[str],
    vocals_16k_wav: Path,
    genders: Optional[List[Optional[str]]] = None,
    ages: Optional[List[Optional[str]]] = None,
) -> Tuple[List[RawASRSegment], List[str], List[Optional[str]], List[Optional[str]]]:
    """Rebalance Stage 2 clips using pure Demucs `stems/vocals_16k.wav` acoustic embeddings.

    1. **Split merged multi-speaker clips**: If a single segment is longer than `2.4s` and contains
       an internal pause `>= 0.28s` where speaker embedding cosine similarity before vs. after the
       pause drops below `0.62` (or gender/pitch shifts significantly), split it into two separate
       clips at that pause so two characters never share one clip.
    2. **Merge broken mid-sentence fragments**: If two consecutive clips belong to the same
       `speaker_id` (embedding similarity `>= 0.72`), have a gap `<= 0.55s`, combined duration
       `<= 6.5s`, and the first clip does NOT end with sentence-ending punctuation (`。`, `！`,
       `？`, `…`), merge them into one natural clip.
    """
    n = len(segments)
    out_genders: List[Optional[str]] = list(genders) if (genders and len(genders) == n) else [None] * n
    out_ages: List[Optional[str]] = list(ages) if (ages and len(ages) == n) else [None] * n
    if n == 0 or len(speaker_ids) != n or not vocals_16k_wav or not vocals_16k_wav.is_file():
        return list(segments), list(speaker_ids), out_genders, out_ages

    try:
        from backend.pipeline.tts_cloning import _analyze_voice_traits_sync

        audio, sr = sf.read(str(vocals_16k_wav), dtype="float32")
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)
        sr = int(sr)
        if sr <= 0 or audio.size < sr // 4:
            return list(segments), list(speaker_ids), out_genders, out_ages

        audio = np.nan_to_num(np.ascontiguousarray(audio, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        rms_all, hop_sec = _compute_rms_envelope(audio, sr, hop_sec=_TIGHTEN_HOP_SEC, win_sec=_TIGHTEN_WIN_SEC)
        n_frames = int(rms_all.size)
        voiced_global = rms_all[rms_all >= 0.010]
        global_floor = (
            max(_MIN_PURE_VOCAL_RMS, min(0.028, float(np.percentile(voiced_global, 12)) * 0.55))
            if voiced_global.size > 20
            else _MIN_PURE_VOCAL_RMS
        )

        def _extract_traits(start_sec: float, end_sec: float) -> Optional[Dict[str, Any]]:
            s_idx = max(0, min(audio.size, int(round(start_sec * sr))))
            e_idx = max(s_idx, min(audio.size, int(round(end_sec * sr))))
            if e_idx - s_idx < int(0.20 * sr):
                return None
            traits = _analyze_voice_traits_sync(audio[s_idx:e_idx], sr)
            if not traits:
                return None
            emb = traits.get("embedding")
            if isinstance(emb, np.ndarray) and emb.ndim == 1 and np.all(np.isfinite(emb)):
                nrm = float(np.linalg.norm(emb))
                if nrm > 1e-8:
                    traits["embedding"] = (emb / nrm).astype(np.float32, copy=False)
                else:
                    traits["embedding"] = None
            else:
                traits["embedding"] = None
            return traits

        def _cosine(t1: Optional[Dict[str, Any]], t2: Optional[Dict[str, Any]]) -> Optional[float]:
            if not t1 or not t2:
                return None
            e1 = t1.get("embedding")
            e2 = t2.get("embedding")
            if e1 is None or e2 is None or e1.shape != e2.shape:
                return None
            return float(np.clip(np.dot(e1, e2), -1.0, 1.0))

        # Pre-compute speaker centroids from initial assignments to help label split sub-clips
        spk_embs: Dict[str, List[np.ndarray]] = {}
        init_traits: List[Optional[Dict[str, Any]]] = []
        for seg, spk in zip(segments, speaker_ids):
            tr = _extract_traits(seg.start, seg.end)
            init_traits.append(tr)
            if tr and tr.get("embedding") is not None:
                spk_embs.setdefault(spk, []).append(tr["embedding"])

        spk_centroids: Dict[str, np.ndarray] = {}
        for spk, vecs in spk_embs.items():
            mean_v = np.mean(np.vstack(vecs), axis=0)
            nrm = float(np.linalg.norm(mean_v))
            if nrm > 1e-8:
                spk_centroids[spk] = (mean_v / nrm).astype(np.float32)

        next_split_spk_num = 0

        def _allocate_split_speaker(
            emb: Optional[np.ndarray],
            exclude_spk: str,
        ) -> str:
            nonlocal next_split_spk_num
            if emb is not None and spk_centroids:
                best_other: Optional[str] = None
                best_sim = -1.0
                for cand_spk, cen in spk_centroids.items():
                    if cand_spk == exclude_spk:
                        continue
                    sim = float(np.dot(emb, cen))
                    if sim > best_sim:
                        best_sim = sim
                        best_other = cand_spk
                if best_other is not None and best_sim >= 0.66:
                    return best_other
            next_split_spk_num += 1
            new_spk = f"SPLIT_SPK_{next_split_spk_num:02d}"
            if emb is not None:
                spk_centroids[new_spk] = emb
            return new_spk

        def _find_internal_pauses(seg: RawASRSegment) -> List[Tuple[float, float]]:
            pauses: List[Tuple[float, float]] = []
            f0 = max(0, min(n_frames - 1, int(round(seg.start / hop_sec))))
            f1 = max(f0 + 1, min(n_frames, int(np.ceil(seg.end / hop_sec))))
            if f1 - f0 >= 60:
                seg_rms = rms_all[f0:f1]
                seg_p90 = float(np.percentile(seg_rms, 90))
                pause_thresh = max(_MIN_PURE_VOCAL_RMS * 1.1, global_floor, seg_p90 * 0.16)
                low = seg_rms < pause_thresh
                min_pause_frames = max(1, int(round(_REBALANCE_SPLIT_MIN_PAUSE_SEC / hop_sec)))

                run_s = -1
                for idx_f, is_low in enumerate(low):
                    if is_low and run_s < 0:
                        run_s = idx_f
                    elif not is_low and run_s >= 0:
                        if idx_f - run_s >= min_pause_frames:
                            p_s = (f0 + run_s) * hop_sec
                            p_e = (f0 + idx_f) * hop_sec
                            if (p_s - seg.start) >= 0.45 and (seg.end - p_e) >= 0.45:
                                pauses.append((p_s, p_e))
                        run_s = -1

            if seg.words and len(seg.words) >= 2:
                for w_i in range(len(seg.words) - 1):
                    w_gap = seg.words[w_i + 1][0] - seg.words[w_i][1]
                    if w_gap >= _REBALANCE_SPLIT_MIN_PAUSE_SEC:
                        p_s = seg.words[w_i][1]
                        p_e = seg.words[w_i + 1][0]
                        if (p_s - seg.start) >= 0.45 and (seg.end - p_e) >= 0.45:
                            mid = 0.5 * (p_s + p_e)
                            if not any(abs(0.5 * (a + b) - mid) < 0.16 for a, b in pauses):
                                pauses.append((p_s, p_e))

            return pauses

        def _try_split_recursive(
            seg: RawASRSegment,
            spk: str,
            g_val: Optional[str],
            a_val: Optional[str],
            tr_val: Optional[Dict[str, Any]],
            depth: int = 0,
        ) -> List[Tuple[RawASRSegment, str, Optional[str], Optional[str], Optional[Dict[str, Any]]]]:
            if depth >= 3 or (seg.end - seg.start) <= _REBALANCE_SPLIT_MIN_DUR_SEC:
                return [(seg, spk, g_val, a_val, tr_val)]

            pauses = _find_internal_pauses(seg)
            if not pauses:
                return [(seg, spk, g_val, a_val, tr_val)]

            best_choice: Optional[Tuple[float, float, float, Dict[str, Any], Dict[str, Any], float, str]] = None
            for p_s, p_e in pauses:
                tr_l = _extract_traits(seg.start, p_s)
                tr_r = _extract_traits(p_e, seg.end)
                if not tr_l or not tr_r:
                    continue
                cos_sim = _cosine(tr_l, tr_r)
                g_l = tr_l.get("gender")
                g_r = tr_r.get("gender")
                g_l_conf = float(tr_l.get("gender_confidence") or 0.0)
                g_r_conf = float(tr_r.get("gender_confidence") or 0.0)
                f0_l = tr_l.get("f0_median_hz")
                f0_r = tr_r.get("f0_median_hz")

                emb_drop = (cos_sim is not None) and (cos_sim < _REBALANCE_SPLIT_MAX_COSINE)
                gender_shift = (
                    g_l in _VALID_GENDERS
                    and g_r in _VALID_GENDERS
                    and g_l != g_r
                    and g_l_conf >= 0.62
                    and g_r_conf >= 0.62
                    and (cos_sim is None or cos_sim < 0.76)
                )
                pitch_shift = (
                    f0_l is not None
                    and f0_r is not None
                    and f0_l > 50.0
                    and f0_r > 50.0
                    and abs(float(np.log2(f0_r / f0_l))) >= 0.45
                    and (cos_sim is None or cos_sim < 0.76)
                )
                if not (emb_drop or gender_shift or pitch_shift):
                    continue

                reason = "cosine" if emb_drop else ("gender" if gender_shift else "pitch")
                score_val = cos_sim if cos_sim is not None else 0.50
                if best_choice is None or score_val < best_choice[0]:
                    best_choice = (score_val, p_s, p_e, tr_l, tr_r, cos_sim if cos_sim is not None else -1.0, reason)

            if best_choice is None:
                return [(seg, spk, g_val, a_val, tr_val)]

            _, p_s, p_e, tr_l, tr_r, cos_val, reason = best_choice
            split_t = 0.5 * (p_s + p_e)
            split_res = _split_segment_text_at_time(seg, split_t)
            if split_res is None:
                return [(seg, spk, g_val, a_val, tr_val)]

            l_txt, r_txt, l_words, r_words = split_res
            left_end = round(min(split_t, p_s + _TIGHTEN_TRAIL_PAD_SEC), 3)
            right_start = round(max(left_end, p_e - _TIGHTEN_LEAD_PAD_SEC), 3)
            if (left_end - seg.start) < 0.28 or (seg.end - right_start) < 0.28:
                return [(seg, spk, g_val, a_val, tr_val)]

            emb_l = tr_l.get("embedding")
            emb_r = tr_r.get("embedding")
            orig_cen = spk_centroids.get(spk)
            sim_l_orig = float(np.dot(emb_l, orig_cen)) if (emb_l is not None and orig_cen is not None) else 0.5
            sim_r_orig = float(np.dot(emb_r, orig_cen)) if (emb_r is not None and orig_cen is not None) else 0.5

            if sim_l_orig >= sim_r_orig:
                spk_l = spk
                spk_r = _allocate_split_speaker(emb_r, spk_l)
            else:
                spk_r = spk
                spk_l = _allocate_split_speaker(emb_l, spk_r)

            g_l_out = tr_l.get("gender") if tr_l.get("gender") in _VALID_GENDERS else g_val
            a_l_out = tr_l.get("age_group") if tr_l.get("age_group") in _VALID_AGE_GROUPS else a_val
            g_r_out = tr_r.get("gender") if tr_r.get("gender") in _VALID_GENDERS else g_val
            a_r_out = tr_r.get("age_group") if tr_r.get("age_group") in _VALID_AGE_GROUPS else a_val

            left_seg = RawASRSegment(start=seg.start, end=left_end, text=l_txt, lang=seg.lang, words=l_words)
            right_seg = RawASRSegment(start=right_start, end=seg.end, text=r_txt, lang=seg.lang, words=r_words)

            logger.info(
                "Rebalance split multi-speaker clip [%.2fs-%.2fs] at pause [%.2fs-%.2fs] "
                "(reason=%s, cos=%.3f): %s %r | %s %r",
                seg.start,
                seg.end,
                p_s,
                p_e,
                reason,
                cos_val,
                spk_l,
                l_txt,
                spk_r,
                r_txt,
            )

            left_items = _try_split_recursive(left_seg, spk_l, g_l_out, a_l_out, tr_l, depth + 1)
            right_items = _try_split_recursive(right_seg, spk_r, g_r_out, a_r_out, tr_r, depth + 1)
            return left_items + right_items

        # Pass 1: Split merged multi-speaker clips
        split_items: List[Tuple[RawASRSegment, str, Optional[str], Optional[str], Optional[Dict[str, Any]]]] = []
        split_count = 0
        for seg, spk, g_val, a_val, tr_val in zip(segments, speaker_ids, out_genders, out_ages, init_traits):
            pieces = _try_split_recursive(seg, spk, g_val, a_val, tr_val, depth=0)
            if len(pieces) > 1:
                split_count += len(pieces) - 1
            split_items.extend(pieces)

        # Pass 2: Merge broken mid-sentence Chinese fragments from the same speaker
        merged_items: List[Tuple[RawASRSegment, str, Optional[str], Optional[str], Optional[Dict[str, Any]]]] = []
        merge_count = 0

        for seg, spk, g_val, a_val, tr_val in split_items:
            if not merged_items:
                merged_items.append((seg, spk, g_val, a_val, tr_val))
                continue

            prev_seg, prev_spk, prev_g, prev_a, prev_tr = merged_items[-1]
            is_zh_pair = (prev_seg.lang == "zh" and seg.lang == "zh") or (
                bool(_CJK_RE.search(prev_seg.text)) and bool(_CJK_RE.search(seg.text))
            )
            gap = seg.start - prev_seg.end
            combined_dur = seg.end - prev_seg.start
            prev_stripped = prev_seg.text.rstrip()
            ends_sentence = bool(
                prev_stripped
                and (prev_stripped.endswith(_ZH_MERGE_BLOCKING_END_CHARS) or prev_stripped.endswith("..."))
            )

            can_merge = False
            cos_sim: Optional[float] = None
            if (
                is_zh_pair
                and prev_spk == spk
                and -0.05 <= gap <= _REBALANCE_MERGE_MAX_GAP_SEC
                and combined_dur <= _REBALANCE_MERGE_MAX_COMBINED_SEC
                and not ends_sentence
            ):
                cos_sim = _cosine(prev_tr, tr_val)
                if cos_sim is not None and cos_sim >= _REBALANCE_MERGE_MIN_COSINE:
                    can_merge = True

            if can_merge:
                merged_text = _clean_chinese_asr_text(_merge_segment_texts(prev_seg.text, seg.text, "zh"))
                if merged_text:
                    merged_words: Optional[List[Tuple[float, float, str]]] = None
                    if prev_seg.words is not None and seg.words is not None:
                        merged_words = list(prev_seg.words) + list(seg.words)
                    new_seg = RawASRSegment(
                        start=prev_seg.start,
                        end=seg.end,
                        text=merged_text,
                        lang="zh",
                        words=merged_words,
                    )
                    new_tr = _extract_traits(new_seg.start, new_seg.end) or prev_tr
                    new_g = (
                        new_tr.get("gender")
                        if (new_tr and new_tr.get("gender") in _VALID_GENDERS)
                        else (prev_g or g_val)
                    )
                    new_a = (
                        new_tr.get("age_group")
                        if (new_tr and new_tr.get("age_group") in _VALID_AGE_GROUPS)
                        else (prev_a or a_val)
                    )
                    logger.info(
                        "Rebalance merged mid-sentence fragments [%.2fs-%.2fs] + [%.2fs-%.2fs] "
                        "(%s, gap=%.2fs, cos=%.3f): %r + %r -> %r",
                        prev_seg.start,
                        prev_seg.end,
                        seg.start,
                        seg.end,
                        spk,
                        gap,
                        cos_sim or 0.0,
                        prev_seg.text,
                        seg.text,
                        merged_text,
                    )
                    merged_items[-1] = (new_seg, prev_spk, new_g, new_a, new_tr)
                    merge_count += 1
                    continue

            merged_items.append((seg, spk, g_val, a_val, tr_val))

        final_segs = [item[0] for item in merged_items]
        final_spks = [item[1] for item in merged_items]
        final_genders = [item[2] for item in merged_items]
        final_ages = [item[3] for item in merged_items]

        if split_count or merge_count:
            final_spks = _reorder_speakers_by_speech_time(final_segs, final_spks)
            logger.info(
                "Stage 2 clip rebalancing complete: %d -> %d clips (splits=%d, merges=%d, speakers=%d).",
                len(segments),
                len(final_segs),
                split_count,
                merge_count,
                len(set(final_spks)),
            )

        return final_segs, final_spks, final_genders, final_ages
    except Exception as exc:
        logger.warning("Chinese clip rebalancing skipped (%s); keeping original clips.", exc)
        return list(segments), list(speaker_ids), out_genders, out_ages


async def run_asr_and_diarization(
    vocals_wav: Path,
    vocals_16k_wav: Path,
    job_dir: Path,
    source_language: SourceLanguageEnum = SourceLanguageEnum.AUTO,
    on_progress: Optional[ProgressCallback] = None,
    voice_bank_folder_id: Optional[str] = None,
) -> Tuple[List[TranscriptSegment], List[SpeakerProfile], str]:
    """Transcribe Mandarin Chinese & English speech with ms timestamps, diarize speakers, and extract 6-15s refs."""
    lang_label = {
        SourceLanguageEnum.AUTO: "Chinese / English (auto-detect)",
        SourceLanguageEnum.ZH: "Mandarin Chinese",
        SourceLanguageEnum.EN: "English",
    }.get(source_language, "Chinese / English")

    if on_progress:
        await on_progress(
            25.0,
            f"Transcribing {lang_label} speech with faster-whisper ({settings.whisper_model_size})...",
        )

    asr_wav_path, orig_speech_16k_wav = await _prepare_asr_hybrid_wav(vocals_16k_wav, job_dir)

    asr_timeout_sec = float(os.getenv("STAGE2_ASR_TIMEOUT_SEC", "240"))
    try:
        raw_segments, detected_lang = await asyncio.wait_for(
            asyncio.to_thread(
                _transcribe_bilingual_sync,
                asr_wav_path,
                source_language,
                orig_speech_16k_wav,
                vocals_16k_wav,
            ),
            timeout=asr_timeout_sec,
        )
    except asyncio.TimeoutError as exc:
        logger.error(
            "Stage 2 Whisper ASR timed out after %.1fs on %s; preserving Stage 1 stems.",
            asr_timeout_sec,
            asr_wav_path,
        )
        _free_gpu_memory("Stage 2 (ASR timeout)")
        raise TimeoutError(
            f"Stage 2 Whisper ASR timed out after {int(asr_timeout_sec)}s "
            "(unsupported language or stalled decoding). Stage 1 vocal/BGM stems are preserved — "
            "click 'Skip Stage 2 → Stage 3' or upload with 'Skip Stage 2 ASR' enabled to import your .SRT."
        ) from exc
    if raw_segments:
        raw_segments = await asyncio.to_thread(
            _post_cleanup_asr_segments,
            raw_segments,
            vocals_16k_wav,
        )
    if raw_segments and _env_bool_opt("STAGE2_USE_VIDEO_OCR", settings.stage2_use_video_ocr):
        if on_progress:
            await on_progress(
                32.0,
                f"Transcribed {len(raw_segments)} segments. Running fast clip-window video OCR...",
            )
        loop = asyncio.get_running_loop()

        def _ocr_progress_sync(pct: float, msg: str) -> None:
            if on_progress is None:
                return
            try:
                asyncio.run_coroutine_threadsafe(on_progress(pct, msg), loop)
            except Exception:
                pass

        raw_segments = await asyncio.to_thread(
            _align_with_video_hardsubs,
            raw_segments,
            job_dir,
            vocals_16k_wav,
            _ocr_progress_sync if on_progress else None,
        )
    if not raw_segments:
        raise ValueError("No Mandarin Chinese or English speech was detected in the uploaded video.")

    detected_display = "Mandarin Chinese (ZH)" if detected_lang == "zh" else "English (EN)"
    if on_progress:
        await on_progress(
            37.0,
            f"Transcribed {len(raw_segments)} {detected_display} segments. Running multi-speaker diarization...",
        )

    pyannote_turns = await asyncio.to_thread(_diarize_with_pyannote_sync, vocals_16k_wav)
    if pyannote_turns:
        speaker_ids = _align_asr_with_pyannote_turns(raw_segments, pyannote_turns)
    else:
        speaker_ids = await asyncio.to_thread(
            _diarize_with_acoustic_clustering_sync,
            vocals_16k_wav,
            raw_segments,
        )

    speaker_ids, seg_genders, seg_ages = await asyncio.to_thread(
        _smooth_speaker_continuity_sync,
        vocals_16k_wav,
        raw_segments,
        speaker_ids,
    )

    raw_segments, speaker_ids, seg_genders, seg_ages = await asyncio.to_thread(
        _rebalance_chinese_clips,
        raw_segments,
        speaker_ids,
        vocals_16k_wav,
        seg_genders,
        seg_ages,
    )

    segments: List[TranscriptSegment] = [
        TranscriptSegment(
            id=idx,
            start=raw.start,
            end=raw.end,
            orig_start=raw.start,
            orig_end=raw.end,
            speaker_id=spk_id,
            source_lang=raw.lang,
            source_text=raw.text,
            zh_text=raw.text,
            km_text="",
            voice_profile="clone",
            emotion=EmotionEnum.NEUTRAL,
            inferred_gender=inferred_g,
            inferred_age=inferred_a,
            pitch_semitones=0.0,
            speed=1.0,
            expressiveness=0.5,
            gain_db=0.0,
        )
        for idx, (raw, spk_id, inferred_g, inferred_a) in enumerate(
            zip(raw_segments, speaker_ids, seg_genders, seg_ages), start=1
        )
    ]

    if on_progress:
        await on_progress(
            44.0,
            "Extracting clean 6-15s 48kHz reference vocal clips per speaker for voice cloning...",
        )

    speakers = await _extract_clean_speaker_references(vocals_wav, segments, job_dir)

    # Release Faster-Whisper / Pyannote GPU VRAM so full VRAM is available for Stage 4 VoxCPM2.
    _free_gpu_memory("Stage 2 (ASR & diarization)")

    if on_progress:
        await on_progress(
            47.0,
            f"ASR & diarization complete ({detected_display}): {len(segments)} segments across {len(speakers)} speaker(s).",
        )

    return segments, speakers, detected_lang