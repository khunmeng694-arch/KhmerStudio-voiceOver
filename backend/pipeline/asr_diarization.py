"""Stage 2: Bilingual Chinese & English ASR (`faster-whisper`), Multi-Speaker Diarization,
and Clean 6-15s Voice Cloning Reference Extraction."""

from __future__ import annotations

import asyncio
import ctypes
import importlib.util
import os
import re
import site
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Awaitable, Callable, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf

from backend.config import settings
from backend.models import EmotionEnum, SourceLanguageEnum, SpeakerProfile, TranscriptSegment
from backend.pipeline.gpu_memory import release_gpu_memory, unload_model_from_gpu
from backend.utils.ffmpeg_utils import run_cmd
from backend.utils.logging_utils import get_logger

logger = get_logger("dubstudio.stage2_asr")

ProgressCallback = Callable[[float, str], Awaitable[None]]

_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_LATIN_RE = re.compile(r"[A-Za-z]")


@dataclass
class RawASRSegment:
    start: float
    end: float
    text: str
    lang: str


@dataclass
class DiarizedTurn:
    start: float
    end: float
    speaker_id: str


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

        # Also scan site-packages/nvidia/*/bin directly (namespace packages on Windows).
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


def _transcribe_bilingual_sync(
    vocals_16k_wav: Path,
    source_language: SourceLanguageEnum = SourceLanguageEnum.AUTO,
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

    def _run_with_device(dev: str, comp: str) -> Tuple[List[RawASRSegment], str]:
        logger.info(
            "Loading faster-whisper '%s' on device=%s compute_type=%s beam_size=%d (lang=%s)",
            settings.whisper_model_size,
            dev,
            comp,
            settings.whisper_beam_size,
            lang_arg or "auto-detect",
        )
        model = None
        segments_iter = None
        try:
            model = WhisperModel(
                settings.whisper_model_size,
                device=dev,
                compute_type=comp,
            )

            def _decode(whisper_model: WhisperModel, forced_lang: Optional[str]):
                return whisper_model.transcribe(
                    str(vocals_16k_wav),
                    language=forced_lang,
                    task="transcribe",
                    # Greedy decoding (WHISPER_BEAM_SIZE=1 default) is much faster on 20+ minute videos.
                    beam_size=settings.whisper_beam_size,
                    word_timestamps=True,
                    vad_filter=True,
                    vad_parameters={"min_silence_duration_ms": 350, "speech_pad_ms": 120},
                    condition_on_previous_text=True,
                )

            segments_iter, info = _decode(model, lang_arg)
            raw_detected = (info.language or "").lower()
            logger.info(
                "Whisper detected language=%s (prob=%.2f), duration=%.2fs",
                raw_detected,
                info.language_probability,
                info.duration,
            )

            # If auto-detect selected neither Chinese nor English (e.g. background song intro confused LID),
            # re-run restricted cleanly to English or Mandarin based on highest plausibility.
            if lang_arg is None and raw_detected not in {"zh", "yue", "cmn", "en"}:
                fallback_lang = "en"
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
            for seg in segments_iter:
                text = (seg.text or "").strip()
                if not text:
                    continue
                if seg.words:
                    w_start = seg.words[0].start
                    w_end = seg.words[-1].end
                    start_ts = round(float(w_start if w_start is not None else seg.start), 3)
                    end_ts = round(float(w_end if w_end is not None else seg.end), 3)
                else:
                    start_ts = round(float(seg.start), 3)
                    end_ts = round(float(seg.end), 3)

                if end_ts <= start_ts:
                    end_ts = round(start_ts + 0.25, 3)

                seg_lang = _infer_text_lang(text, default_lang=detected_norm)
                results.append(RawASRSegment(start=start_ts, end=end_ts, text=text, lang=seg_lang))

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

        diarization = pipeline(str(vocals_16k_wav))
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


def _diarize_with_acoustic_clustering_sync(
    vocals_16k_wav: Path,
    asr_segments: List[RawASRSegment],
) -> List[str]:
    """Built-in multi-speaker diarization fallback using vocal MFCC + pitch + spectral embeddings."""
    if len(asr_segments) <= 1:
        return ["SPEAKER_00" for _ in asr_segments]

    try:
        import librosa
        from sklearn.cluster import AgglomerativeClustering
        from sklearn.metrics import silhouette_score
        from sklearn.preprocessing import StandardScaler

        audio, sr = sf.read(str(vocals_16k_wav), dtype="float32")
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)

        embeddings: List[np.ndarray] = []
        valid_indices: List[int] = []

        for idx, seg in enumerate(asr_segments):
            s_idx = max(0, int(seg.start * sr))
            e_idx = min(len(audio), int(seg.end * sr))
            clip = audio[s_idx:e_idx]
            if len(clip) < int(0.25 * sr):
                continue

            mfcc = librosa.feature.mfcc(y=clip, sr=sr, n_mfcc=20)
            delta = librosa.feature.delta(mfcc, mode="nearest")
            centroid = librosa.feature.spectral_centroid(y=clip, sr=sr)
            f0 = librosa.yin(clip, fmin=65, fmax=420, sr=sr)
            voiced_f0 = f0[(f0 > 70) & (f0 < 400)]
            f0_mean = float(np.median(voiced_f0)) if len(voiced_f0) > 0 else 150.0
            f0_std = float(np.std(voiced_f0)) if len(voiced_f0) > 0 else 20.0

            feat = np.concatenate(
                [
                    np.mean(mfcc, axis=1),
                    np.std(mfcc, axis=1),
                    np.mean(delta, axis=1),
                    [float(np.mean(centroid)), f0_mean, f0_std],
                ]
            )
            embeddings.append(feat)
            valid_indices.append(idx)

        if len(embeddings) < 3:
            return ["SPEAKER_00" for _ in asr_segments]

        X = StandardScaler().fit_transform(np.vstack(embeddings))
        norms = np.linalg.norm(X, axis=1)
        if np.any(norms < 1e-8):
            X = X + 1e-6

        best_k = 1
        best_score = 0.20
        best_labels = np.zeros(len(valid_indices), dtype=int)

        max_k = min(6, len(valid_indices) - 1)
        for k in range(2, max_k + 1):
            clusterer = AgglomerativeClustering(n_clusters=k, metric="cosine", linkage="average")
            labels = clusterer.fit_predict(X)
            if len(set(labels)) < 2 or len(set(labels)) >= len(valid_indices):
                continue
            score = float(silhouette_score(X, labels, metric="cosine"))
            if score > best_score:
                best_score = score
                best_k = k
                best_labels = labels

        logger.info(
            "Acoustic speaker clustering identified %d speaker(s) (cosine silhouette=%.3f)",
            best_k,
            best_score if best_k > 1 else 0.0,
        )

        label_map: Dict[int, str] = {}
        assigned_valid: Dict[int, str] = {}
        for seg_idx, raw_lbl in zip(valid_indices, best_labels):
            lbl_int = int(raw_lbl)
            if lbl_int not in label_map:
                label_map[lbl_int] = f"SPEAKER_{len(label_map):02d}"
            assigned_valid[seg_idx] = label_map[lbl_int]

        final_speakers: List[str] = []
        last_spk = "SPEAKER_00"
        for idx in range(len(asr_segments)):
            spk = assigned_valid.get(idx, last_spk)
            final_speakers.append(spk)
            last_spk = spk
        return final_speakers
    except Exception as exc:
        logger.warning("Acoustic clustering fallback encountered error (%s); defaulting to SPEAKER_00.", exc)
        return ["SPEAKER_00" for _ in asr_segments]


def _align_asr_with_pyannote_turns(
    asr_segments: List[RawASRSegment],
    turns: List[DiarizedTurn],
) -> List[str]:
    """Assign each Whisper segment to the speaker turn with maximum temporal overlap."""
    speaker_order: Dict[str, str] = {}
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

        if raw_spk not in speaker_order:
            speaker_order[raw_spk] = f"SPEAKER_{len(speaker_order):02d}"
        assigned.append(speaker_order[raw_spk])

    return assigned


async def _extract_clean_speaker_references(
    vocals_wav: Path,
    segments: List[TranscriptSegment],
    job_dir: Path,
) -> List[SpeakerProfile]:
    """Extract a clean 6-15 second 48kHz reference audio clip per speaker from separated `vocals.wav`."""
    speakers_dir = job_dir / "speakers"
    speakers_dir.mkdir(parents=True, exist_ok=True)

    audio, sr = await asyncio.to_thread(sf.read, str(vocals_wav), dtype="float32")
    mono = np.mean(audio, axis=1) if audio.ndim > 1 else audio

    by_speaker: Dict[str, List[TranscriptSegment]] = {}
    for seg in segments:
        by_speaker.setdefault(seg.speaker_id, []).append(seg)

    min_sec = settings.ref_clip_min_sec
    max_sec = settings.ref_clip_max_sec
    target_sec = min(max(settings.ref_clip_target_sec, min_sec), max_sec)

    profiles: List[SpeakerProfile] = []

    for spk_idx, (speaker_id, spk_segs) in enumerate(sorted(by_speaker.items()), start=1):
        total_speech = round(sum(max(0.0, s.end - s.start) for s in spk_segs), 3)

        scored_clips: List[Tuple[float, np.ndarray]] = []
        for seg in spk_segs:
            s_sample = max(0, int(seg.start * sr))
            e_sample = min(len(mono), int(seg.end * sr))
            if e_sample - s_sample < int(0.35 * sr):
                continue
            chunk = mono[s_sample:e_sample]
            rms = float(np.sqrt(np.mean(np.square(chunk)) + 1e-9))
            peak = float(np.max(np.abs(chunk)) + 1e-9)
            dur = (e_sample - s_sample) / sr
            dur_bonus = 1.25 if 1.2 <= dur <= 9.0 else 0.85
            crest_penalty = 0.7 if peak > 0.99 else 1.0
            score = rms * dur_bonus * crest_penalty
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

        profiles.append(
            SpeakerProfile(
                speaker_id=speaker_id,
                label=f"Speaker {spk_idx}",
                reference_audio_relpath=clean_ref_path.relative_to(job_dir).as_posix(),
                reference_duration_sec=ref_dur,
                segment_count=len(spk_segs),
                total_speech_sec=total_speech,
                default_voice_profile="clone",
            )
        )
        logger.info(
            "Extracted reference clip for %s: %.2fs (%d segments, 48kHz PCM)",
            speaker_id,
            ref_dur,
            len(spk_segs),
        )

    return profiles


async def run_asr_and_diarization(
    vocals_wav: Path,
    vocals_16k_wav: Path,
    job_dir: Path,
    source_language: SourceLanguageEnum = SourceLanguageEnum.AUTO,
    on_progress: Optional[ProgressCallback] = None,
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

    raw_segments, detected_lang = await asyncio.to_thread(
        _transcribe_bilingual_sync,
        vocals_16k_wav,
        source_language,
    )
    if not raw_segments:
        raise ValueError("No Mandarin Chinese or English speech was detected in the uploaded video.")

    detected_display = "Mandarin Chinese (ZH)" if detected_lang == "zh" else "English (EN)"
    if on_progress:
        await on_progress(
            38.0,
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
            pitch_semitones=0.0,
            speed=1.0,
            expressiveness=0.5,
            gain_db=0.0,
        )
        for idx, (raw, spk_id) in enumerate(zip(raw_segments, speaker_ids), start=1)
    ]

    if on_progress:
        await on_progress(
            43.0,
            "Extracting clean 6-15s 48kHz reference vocal clips per speaker for voice cloning...",
        )

    speakers = await _extract_clean_speaker_references(vocals_wav, segments, job_dir)

    # Stage 2 is done with the GPU (Whisper / Pyannote already unloaded): flush any cached
    # CUDA blocks now so nothing lingers while Stage 3 (Ollama) and Stage 4 (VoxCPM2) load.
    _free_gpu_memory("Stage 2 (ASR & diarization)")

    if on_progress:
        await on_progress(
            47.0,
            f"ASR & diarization complete ({detected_display}): {len(segments)} segments across {len(speakers)} speaker(s).",
        )

    return segments, speakers, detected_lang
