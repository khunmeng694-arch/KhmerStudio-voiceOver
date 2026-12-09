"""Stage 4: Multi-Style Khmer Voice Selection & Expressive Prosody-Controlled Voice Cloning Engine.

Supports:
- Flexible Voice Modes (per speaker or per segment):
  1. Original Speaker Clone (`clone` / `clone:SPEAKER_XX`)
  2. Built-in Khmer Voice Presets (`preset:<id>` from `assets/voice_presets/`)
  3. Custom Reference Voice (`custom:<id>` user-uploaded `.wav`/`.mp3`)
- Realistic Intonation & Prosody Control (`លើកដាក់សំឡេងតាមជាក់ស្ដែង`):
  - Emotion / Delivery Style (`Neutral`, `Happy`, `Serious`, `Excited`, `Sad`, `Whisper`, `Dramatic`)
  - Pitch (`-6` to `+6` semitones), Speaking Rate (`0.80x` to `1.30x`), Expressiveness (`0.0`–`1.0`), Gain (`-12` to `+12` dB)
- Pluggable TTS Engines:
  - Option A (`local_voxcpm2`): Local GPU OpenBMB `VoxCPM2` at native 48kHz
  - Option B1 (`cloud_camb`): Cloud CAMB.AI MARS8 (`km-kh`)
  - Option B2 (`cloud_elevenlabs`): Cloud ElevenLabs Instant Voice Cloning + Multilingual v3
"""

from __future__ import annotations

import abc
import asyncio
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional

import httpx
import soundfile as sf

from backend.config import settings
from backend.models import (
    CustomVoiceProfile,
    EmotionEnum,
    SpeakerProfile,
    TTSModeEnum,
    TranscriptSegment,
    VoicePresetInfo,
    normalize_emotion,
)
from backend.pipeline.gpu_memory import (
    empty_cuda_cache,
    release_gpu_memory,
    unload_model_from_gpu,
)
from backend.utils.ffmpeg_utils import apply_prosody_dsp, trim_silence_and_normalize
from backend.utils.logging_utils import get_logger

logger = get_logger("dubstudio.stage4_tts")

ProgressCallback = Callable[[float, str], Awaitable[None]]

# Empty the PyTorch CUDA cache every N synthesized lines during Stage 4.
_VOXCPM_CACHE_FLUSH_EVERY = 20

EMOTION_STYLE_INSTRUCTIONS: Dict[EmotionEnum, str] = {
    EmotionEnum.NEUTRAL: "",
    EmotionEnum.HAPPY: "happy, warm cheerful smiling conversational intonation",
    EmotionEnum.SERIOUS: "serious, composed authoritative firm tone",
    EmotionEnum.EXCITED: "excited, energetic enthusiastic lively delivery",
    EmotionEnum.SAD: "sad, gentle sorrowful emotional low-energy delivery",
    EmotionEnum.WHISPER: "soft hushed intimate whisper voice",
    EmotionEnum.DRAMATIC: "dramatic, intense expressive cinematic voice acting",
}


@dataclass
class ResolvedVoiceTarget:
    key: str                          # Unique cache key within job, e.g. "clone:SPEAKER_00", "preset:male_narrator", "custom:v1"
    mode: str                         # "clone" | "preset" | "custom"
    display_label: str
    ref_wav_path: Path
    gender: int = 1                   # 1=male/unspecified, 2=female (for CAMB.AI API)
    voxcpm_design_prompt: str = ""
    is_synthetic_preset_wav: bool = False
    cloned_voice_ids: Optional[Dict[str, str]] = None


def _load_raw_presets() -> List[Dict[str, Any]]:
    manifest_path = settings.voice_presets_dir / "presets.json"
    if not manifest_path.exists():
        return []
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        rows = data.get("presets", []) if isinstance(data, dict) else data
        return [r for r in rows if isinstance(r, dict) and r.get("id")]
    except Exception as exc:
        logger.warning("Failed to parse voice presets manifest %s: %s", manifest_path, exc)
        return []


def list_voice_presets() -> List[VoicePresetInfo]:
    """Return built-in Khmer voice presets configured in `assets/voice_presets/presets.json`."""
    out: List[VoicePresetInfo] = []
    for row in _load_raw_presets():
        pid = str(row["id"])
        audio_file = settings.voice_presets_dir / str(row.get("audio_file") or f"{pid}.wav")
        has_design_prompt = bool(str(row.get("voxcpm_design_prompt") or "").strip())
        if not audio_file.exists() and not has_design_prompt:
            continue
        out.append(
            VoicePresetInfo(
                id=pid,
                name=str(row.get("name") or pid),
                km_name=str(row.get("km_name") or ""),
                gender=str(row.get("gender") or "neutral"),
                category=str(row.get("category") or "General"),
                default_emotion=normalize_emotion(row.get("default_emotion")),
                description=str(row.get("description") or ""),
                duration_sec=float(row.get("duration_sec") or 7.5),
                preview_url=f"/api/voice-presets/{pid}/audio" if audio_file.exists() else "",
            )
        )
    return out


def get_voice_preset_record(preset_id: str) -> Optional[Dict[str, Any]]:
    for row in _load_raw_presets():
        if str(row.get("id")) == preset_id:
            wav_path = settings.voice_presets_dir / str(row.get("audio_file") or f"{preset_id}.wav")
            has_design_prompt = bool(str(row.get("voxcpm_design_prompt") or "").strip())
            if wav_path.exists():
                rec = dict(row)
                rec["wav_path"] = wav_path
                expected_sha = str(row.get("synthetic_sha256") or "").strip()
                if expected_sha:
                    actual_sha = hashlib.sha256(wav_path.read_bytes()).hexdigest()
                    rec["is_synthetic"] = actual_sha == expected_sha
                else:
                    rec["is_synthetic"] = False
                return rec
            if has_design_prompt:
                rec = dict(row)
                rec["wav_path"] = wav_path
                rec["is_synthetic"] = True
                return rec
    return None


def _load_job_preset_cloud_cache(job_dir: Path) -> Dict[str, Dict[str, str]]:
    cache_path = job_dir / "speakers" / "preset_cloud_voices.json"
    if not cache_path.exists():
        return {}
    try:
        return json.loads(cache_path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save_job_preset_cloud_cache(job_dir: Path, cache: Dict[str, Dict[str, str]]) -> None:
    cache_path = job_dir / "speakers" / "preset_cloud_voices.json"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(cache, indent=2), encoding="utf-8")


def resolve_segment_voice_target(
    segment: TranscriptSegment,
    speakers: List[SpeakerProfile],
    custom_voices: List[CustomVoiceProfile],
    job_dir: Path,
    preset_cloud_cache: Dict[str, Dict[str, str]],
) -> ResolvedVoiceTarget:
    """Resolve the exact voice source (speaker clone, built-in Khmer preset, or uploaded custom voice)."""
    speaker_map = {s.speaker_id: s for s in speakers}
    custom_map = {c.voice_id: c for c in custom_voices}
    seg_speaker = speaker_map.get(segment.speaker_id) or (speakers[0] if speakers else None)

    profile_str = (segment.voice_profile or "").strip()
    if profile_str in {"", "clone", "speaker_default"} and seg_speaker is not None:
        inherited = (seg_speaker.default_voice_profile or "clone").strip()
        if inherited not in {"", "clone", "speaker_default"}:
            profile_str = inherited
        else:
            profile_str = f"clone:{seg_speaker.speaker_id}"

    # 1. Built-in Khmer Voice Preset
    if profile_str.startswith("preset:"):
        preset_id = profile_str.split(":", 1)[1].strip()
        rec = get_voice_preset_record(preset_id)
        if rec is not None:
            ids_dict = preset_cloud_cache.setdefault(preset_id, {})
            gender_code = 2 if str(rec.get("gender", "")).lower() == "female" else 1
            return ResolvedVoiceTarget(
                key=f"preset:{preset_id}",
                mode="preset",
                display_label=f"Preset: {rec.get('name', preset_id)}",
                ref_wav_path=rec["wav_path"],
                gender=gender_code,
                voxcpm_design_prompt=str(rec.get("voxcpm_design_prompt") or ""),
                is_synthetic_preset_wav=bool(rec.get("is_synthetic", False)),
                cloned_voice_ids=ids_dict,
            )
        logger.warning("Preset '%s' not found; falling back to speaker clone.", preset_id)

    # 2. User-Uploaded Custom Reference Voice
    if profile_str.startswith("custom:"):
        cid = profile_str.split(":", 1)[1].strip()
        c_prof = custom_map.get(cid)
        if c_prof is not None:
            c_path = (job_dir / c_prof.audio_relpath).resolve()
            if c_path.exists():
                return ResolvedVoiceTarget(
                    key=f"custom:{cid}",
                    mode="custom",
                    display_label=f"Custom: {c_prof.name}",
                    ref_wav_path=c_path,
                    gender=1,
                    cloned_voice_ids=c_prof.cloned_voice_ids,
                )
        logger.warning("Custom voice '%s' not found; falling back to speaker clone.", cid)

    # 3. Original Speaker Clone (`clone` or `clone:SPEAKER_XX`)
    target_spk = seg_speaker
    if profile_str.startswith("clone:"):
        explicit_spk_id = profile_str.split(":", 1)[1].strip()
        if explicit_spk_id in speaker_map:
            target_spk = speaker_map[explicit_spk_id]

    if target_spk is None:
        # Ultimate fallback to first available built-in preset if job had 0 speakers
        fallback_presets = _load_raw_presets()
        if fallback_presets:
            pid = str(fallback_presets[0]["id"])
            rec = get_voice_preset_record(pid)
            if rec:
                return ResolvedVoiceTarget(
                    key=f"preset:{pid}",
                    mode="preset",
                    display_label=f"Preset: {rec.get('name', pid)}",
                    ref_wav_path=rec["wav_path"],
                    voxcpm_design_prompt=str(rec.get("voxcpm_design_prompt") or ""),
                    is_synthetic_preset_wav=bool(rec.get("is_synthetic", False)),
                    cloned_voice_ids=preset_cloud_cache.setdefault(pid, {}),
                )
        raise ValueError("No speaker reference or voice preset available for TTS synthesis.")

    ref_path = (job_dir / target_spk.reference_audio_relpath).resolve()
    return ResolvedVoiceTarget(
        key=f"clone:{target_spk.speaker_id}",
        mode="clone",
        display_label=f"{target_spk.label} Clone",
        ref_wav_path=ref_path,
        gender=1,
        cloned_voice_ids=target_spk.cloned_voice_ids,
    )


def build_prosody_instruction(emotion: EmotionEnum, expressiveness: float) -> str:
    """Build natural language delivery style instruction for TTS engines supporting prompt control."""
    emo = normalize_emotion(emotion)
    base = EMOTION_STYLE_INSTRUCTIONS.get(emo, "")
    exp = min(1.0, max(0.0, float(expressiveness if expressiveness is not None else 0.5)))

    parts: List[str] = []
    if base:
        parts.append(base)
    if exp >= 0.78:
        parts.append("highly expressive dynamic pitch intonation")
    elif exp <= 0.22 and emo == EmotionEnum.NEUTRAL:
        parts.append("calm steady even broadcast intonation")
    return ", ".join(parts)


class BaseTTSProvider(abc.ABC):
    """Pluggable Strategy Interface for Multi-Voice & Prosody-Controlled Khmer TTS Engines."""

    @abc.abstractmethod
    async def prepare_targets(
        self,
        targets: List[ResolvedVoiceTarget],
        job_dir: Path,
    ) -> None:
        """Load local model or register/cache remote voice clones for all unique voice targets."""

    @abc.abstractmethod
    async def synthesize_raw_base(
        self,
        segment: TranscriptSegment,
        target: ResolvedVoiceTarget,
        job_dir: Path,
        base_wav: Path,
    ) -> Path:
        """Synthesize clean 48kHz silence-trimmed base WAV (before FFmpeg pitch/rate/gain sliders)."""

    async def cleanup(self, targets: List[ResolvedVoiceTarget]) -> None:
        """Release GPU VRAM or optionally clean up temporary remote voices."""


class VoxCPM2LocalProvider(BaseTTSProvider):
    """Option A: Local GPU Zero-Shot Khmer Voice Cloning & Voice Design via OpenBMB `VoxCPM2` (48kHz)."""

    def __init__(self) -> None:
        self._model = None
        self._optimized = False
        self._generated_since_flush = 0
        # Keep all VoxCPM2 load/generate/unload calls on one dedicated thread so torch.compile
        # CUDA Graph trees are never duplicated across default thread-pool workers and can be
        # completely torn down when Stage 4 finishes.
        self._executor: Optional[ThreadPoolExecutor] = None

    def _get_executor(self) -> ThreadPoolExecutor:
        if self._executor is None:
            self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="voxcpm2-gpu")
        return self._executor

    async def _run_in_worker(self, fn: Callable[..., Any], *args: Any) -> Any:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._get_executor(), fn, *args)

    def _load_model_sync(self) -> None:
        if self._model is not None:
            return
        try:
            from voxcpm import VoxCPM
        except ImportError as exc:
            raise RuntimeError(
                "VoxCPM2 package (`voxcpm`) is not installed. Run `pip install voxcpm soundfile` "
                "or switch Mode Selector to Cloud API (CAMB.AI MARS8)."
            ) from exc

        device_arg = None if settings.voxcpm2_device == "auto" else settings.voxcpm2_device

        def _from_pretrained(optimize: bool) -> Any:
            # `load_denoiser=False`: Stage 1 Demucs already isolated clean vocals, and skipping the
            # ZipEnhancer denoiser saves VRAM so VoxCPM2 fits comfortably on an 8GB GPU.
            kwargs: Dict[str, Any] = {"load_denoiser": False, "optimize": optimize}
            if device_arg is not None:
                kwargs["device"] = device_arg
            try:
                return VoxCPM.from_pretrained(settings.voxcpm2_model_path, **kwargs)
            except TypeError:
                # Older `voxcpm` builds without `optimize` / `device` kwargs.
                return VoxCPM.from_pretrained(settings.voxcpm2_model_path, load_denoiser=False)

        def _want_optimize() -> bool:
            mode = (settings.voxcpm2_optimize or "auto").strip().lower()
            if mode in {"1", "true", "yes", "on"}:
                return True
            if mode in {"0", "false", "no", "off"}:
                return False
            # PyTorch Inductor (`torch.compile`) requires Triton, which is unavailable by default on Windows.
            if os.name == "nt":
                return importlib.util.find_spec("triton") is not None
            return True

        use_optimize = _want_optimize()
        # Start from a clean allocator: Whisper/Pyannote/Ollama should all be gone by now.
        release_gpu_memory("pre-VoxCPM2 load")
        logger.info(
            "Loading VoxCPM2 model from '%s' (device=%s, optimize=%s, denoiser=off, timesteps=%d, cfg=%.2f)...",
            settings.voxcpm2_model_path,
            settings.voxcpm2_device,
            use_optimize,
            settings.voxcpm2_timesteps,
            settings.voxcpm2_cfg_value,
        )
        if use_optimize:
            compile_err: Optional[str] = None
            try:
                self._model = _from_pretrained(optimize=True)
                self._optimized = True
            except Exception as exc:
                compile_err = str(exc)

            if compile_err is not None:
                # Clear any partial GPU weights & compile graphs AFTER exiting the `except` block so
                # Python no longer holds the failed exception traceback referencing GPU tensors.
                logger.warning(
                    "VoxCPM2 load with torch.compile failed (%s); retrying with optimize=False...",
                    compile_err,
                )
                partial = self._model
                self._model = None
                self._optimized = False
                unload_model_from_gpu(partial, stage="VoxCPM2 (retry)", reset_torch_compile=True)
                partial = None
                release_gpu_memory("VoxCPM2 (retry)", reset_torch_compile=True)
                self._model = _from_pretrained(optimize=False)
        else:
            self._model = _from_pretrained(optimize=False)
            self._optimized = False

    async def prepare_targets(
        self,
        targets: List[ResolvedVoiceTarget],
        job_dir: Path,
    ) -> None:
        for tgt in targets:
            if not tgt.is_synthetic_preset_wav and not tgt.ref_wav_path.exists():
                raise FileNotFoundError(f"Missing reference audio for {tgt.display_label}: {tgt.ref_wav_path}")
        await self._run_in_worker(self._load_model_sync)

    def _generate_sync(
        self,
        final_text: str,
        ref_wav_path: Optional[Path],
        cfg_value: float,
        raw_out_path: Path,
    ) -> None:
        assert self._model is not None
        kwargs: Dict[str, Any] = {
            "text": final_text,
            "cfg_value": cfg_value,
            "inference_timesteps": settings.voxcpm2_timesteps,
        }
        if ref_wav_path is not None:
            kwargs["reference_wav_path"] = str(ref_wav_path)
        wav = None
        try:
            try:
                wav = self._model.generate(**kwargs)
            except TypeError as exc:
                raise RuntimeError(
                    "Installed `voxcpm` version does not support VoxCPM2 `reference_wav_path`. "
                    "Upgrade to VoxCPM 2.0+: `pip install -U 'voxcpm>=2.0.0'`."
                ) from exc
            except Exception as exc:
                msg = str(exc).lower()
                if self._optimized and any(k in msg for k in ("triton", "inductor", "dynamo", "compile", "cl.exe")):
                    logger.warning(
                        "VoxCPM2 torch.compile failed during generation (%s); reloading with optimize=False...",
                        exc,
                    )
                    self._unload_model_sync()
                    from voxcpm import VoxCPM

                    device_arg = None if settings.voxcpm2_device == "auto" else settings.voxcpm2_device
                    load_kwargs: Dict[str, Any] = {"load_denoiser": False, "optimize": False}
                    if device_arg is not None:
                        load_kwargs["device"] = device_arg
                    try:
                        self._model = VoxCPM.from_pretrained(settings.voxcpm2_model_path, **load_kwargs)
                    except TypeError:
                        self._model = VoxCPM.from_pretrained(settings.voxcpm2_model_path, load_denoiser=False)
                    self._optimized = False
                    wav = self._model.generate(**kwargs)
                else:
                    raise
            sample_rate = getattr(getattr(self._model, "tts_model", None), "sample_rate", 48000) or 48000
            sf.write(str(raw_out_path), wav, int(sample_rate))
        finally:
            wav = None
            # Flushing the CUDA cache after *every* line forces re-allocation and slows 300-400 line
            # jobs; flush periodically instead to curb fragmentation (full release happens in cleanup()).
            self._generated_since_flush += 1
            if self._generated_since_flush >= _VOXCPM_CACHE_FLUSH_EVERY:
                self._generated_since_flush = 0
                empty_cuda_cache()

    async def synthesize_raw_base(
        self,
        segment: TranscriptSegment,
        target: ResolvedVoiceTarget,
        job_dir: Path,
        base_wav: Path,
    ) -> Path:
        km_clean = segment.km_text.strip()
        style_ctrl = build_prosody_instruction(segment.emotion, segment.expressiveness)

        # Modulate guidance slightly with expressiveness: slightly freer CFG for high intonation variance
        exp = float(segment.expressiveness if segment.expressiveness is not None else 0.5)
        cfg_val = round(min(3.2, max(1.3, settings.voxcpm2_cfg_value + (0.5 - exp) * 0.5)), 2)

        ref_to_use: Optional[Path] = target.ref_wav_path
        cached_human_preset = job_dir / "speakers" / f"{target.key.replace(':', '_')}_vox_ref.wav"

        if target.mode == "preset" and target.is_synthetic_preset_wav:
            if cached_human_preset.exists():
                ref_to_use = cached_human_preset
            else:
                # First utterance of a built-in preset uses VoxCPM2's native Voice Design prompt
                # to generate authentic human vocal timbre, then caches it for speaker consistency!
                ref_to_use = None
                design_parts = [p for p in (target.voxcpm_design_prompt, style_ctrl) if p]
                style_ctrl = ", ".join(design_parts)

        final_text = f"({style_ctrl}){km_clean}" if style_ctrl else km_clean
        tmp_raw = base_wav.with_name(f"{base_wav.stem}_untrimmed.wav")
        tmp_raw.parent.mkdir(parents=True, exist_ok=True)

        await self._run_in_worker(self._generate_sync, final_text, ref_to_use, cfg_val, tmp_raw)
        await trim_silence_and_normalize(tmp_raw, base_wav, sample_rate=48000)
        tmp_raw.unlink(missing_ok=True)

        if target.mode == "preset" and target.is_synthetic_preset_wav and not cached_human_preset.exists():
            try:
                info = await asyncio.to_thread(sf.info, str(base_wav))
                if info.duration >= 1.4:
                    cached_human_preset.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(base_wav, cached_human_preset)
                    if not target.ref_wav_path.exists():
                        target.ref_wav_path.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(base_wav, target.ref_wav_path)
            except Exception:
                pass

        return base_wav

    def _unload_model_sync(self) -> None:
        model = self._model
        self._model = None
        unload_model_from_gpu(model, stage="VoxCPM2", reset_torch_compile=True)
        model = None
        release_gpu_memory("VoxCPM2", reset_torch_compile=True)

    async def cleanup(self, targets: List[ResolvedVoiceTarget]) -> None:
        executor = self._executor
        self._executor = None
        if executor is not None:
            try:
                loop = asyncio.get_running_loop()
                await loop.run_in_executor(executor, self._unload_model_sync)
            finally:
                executor.shutdown(wait=True)
                if self._model is not None:
                    self._unload_model_sync()
            release_gpu_memory()
        else:
            self._unload_model_sync()


class CambMARS8CloudProvider(BaseTTSProvider):
    """Option B1: Cloud Khmer Voice Cloning via CAMB.AI MARS8 (`camb-sdk` + REST fallback)."""

    PROVIDER_KEY = "cloud_camb"

    def __init__(self) -> None:
        if not settings.camb_api_key:
            raise ValueError(
                "CAMB_API_KEY is missing in `.env`. Add your CAMB.AI Studio API key to use MARS8 Cloud voice cloning."
            )
        self._sdk_client = None
        try:
            from camb.client import CambAI

            self._sdk_client = CambAI(api_key=settings.camb_api_key)
        except Exception as exc:
            logger.info("Using direct CAMB.AI REST client (SDK note: %s)", exc)

    def _clone_voice_sdk_sync(self, ref_path: Path, voice_name: str, gender: int) -> str:
        assert self._sdk_client is not None
        with open(ref_path, "rb") as ref_file:
            resp = self._sdk_client.voice_cloning.create_custom_voice(
                file=ref_file,
                voice_name=voice_name,
                gender=gender,
                description="KhmerDub Studio voice reference",
            )
        voice_id = getattr(resp, "voice_id", None) or (
            resp.get("voice_id") if isinstance(resp, dict) else None
        )
        if not voice_id:
            raise RuntimeError(f"CAMB.AI create_custom_voice did not return voice_id: {resp}")
        return str(voice_id)

    async def _clone_voice_rest(self, ref_path: Path, voice_name: str, gender: int) -> str:
        url = f"{settings.camb_api_base_url.rstrip('/')}/create-custom-voice"
        headers = {"x-api-key": settings.camb_api_key}
        async with httpx.AsyncClient(timeout=120.0) as client:
            with open(ref_path, "rb") as f:
                files = {"file": (ref_path.name, f, "audio/wav")}
                data = {
                    "voice_name": voice_name,
                    "gender": str(gender),
                    "description": "KhmerDub Studio speaker clone",
                }
                resp = await client.post(url, headers=headers, data=data, files=files)
                if resp.status_code >= 400:
                    raise RuntimeError(f"CAMB.AI voice clone error ({resp.status_code}): {resp.text[:400]}")
                payload = resp.json()
        voice_id = payload.get("voice_id")
        if not voice_id:
            raise RuntimeError(f"CAMB.AI REST voice cloning returned unexpected payload: {payload}")
        return str(voice_id)

    async def prepare_targets(
        self,
        targets: List[ResolvedVoiceTarget],
        job_dir: Path,
    ) -> None:
        seen_keys: set[str] = set()
        for tgt in targets:
            if tgt.key in seen_keys:
                continue
            seen_keys.add(tgt.key)
            if tgt.cloned_voice_ids is None:
                tgt.cloned_voice_ids = {}
            if tgt.cloned_voice_ids.get(self.PROVIDER_KEY):
                continue
            if not tgt.ref_wav_path.exists():
                raise FileNotFoundError(
                    f"Missing reference WAV for {tgt.display_label} ({tgt.ref_wav_path}). "
                    "Use Local GPU VoxCPM2 (Voice Design) or Original Speaker Clone / Custom Voice."
                )

            safe_slug = tgt.key.replace(":", "-").lower()[:24]
            voice_name = f"khmerdub-{job_dir.name[:6]}-{safe_slug}"
            logger.info("Enrolling CAMB.AI MARS8 voice for %s...", tgt.display_label)
            cloned_id: Optional[str] = None
            if self._sdk_client is not None:
                try:
                    cloned_id = await asyncio.to_thread(
                        self._clone_voice_sdk_sync,
                        tgt.ref_wav_path,
                        voice_name,
                        tgt.gender,
                    )
                except Exception as exc:
                    logger.warning("camb-sdk clone call fell back to REST (%s)", exc)
            if not cloned_id:
                cloned_id = await self._clone_voice_rest(tgt.ref_wav_path, voice_name, tgt.gender)
            tgt.cloned_voice_ids[self.PROVIDER_KEY] = cloned_id

    def _tts_sdk_sync(self, km_text: str, voice_id: str, user_instructions: str, raw_out: Path) -> None:
        from camb.client import save_stream_to_file
        from camb.types import StreamTtsOutputConfiguration

        assert self._sdk_client is not None
        vid: int | str = int(voice_id) if voice_id.isdigit() else voice_id
        kwargs: Dict[str, Any] = {
            "text": km_text,
            "voice_id": vid,
            "language": settings.camb_language_code,
            "speech_model": settings.camb_speech_model,
            "output_configuration": StreamTtsOutputConfiguration(format="wav"),
        }
        if user_instructions:
            kwargs["user_instructions"] = user_instructions
        try:
            stream = self._sdk_client.text_to_speech.tts(**kwargs)
            save_stream_to_file(stream, str(raw_out))
        except Exception:
            if "user_instructions" in kwargs:
                kwargs.pop("user_instructions", None)
                stream = self._sdk_client.text_to_speech.tts(**kwargs)
                save_stream_to_file(stream, str(raw_out))
            else:
                raise

    async def _tts_rest(self, km_text: str, voice_id: str, user_instructions: str, raw_out: Path) -> None:
        url = f"{settings.camb_api_base_url.rstrip('/')}/tts-stream"
        headers = {"x-api-key": settings.camb_api_key, "Content-Type": "application/json"}
        vid: int | str = int(voice_id) if voice_id.isdigit() else voice_id
        payload: Dict[str, Any] = {
            "text": km_text,
            "voice_id": vid,
            "language": settings.camb_language_code,
            "speech_model": settings.camb_speech_model,
            "output_configuration": {"format": "wav"},
        }
        if user_instructions:
            payload["user_instructions"] = user_instructions

        async with httpx.AsyncClient(timeout=120.0) as client:
            async with client.stream("POST", url, headers=headers, json=payload) as resp:
                if resp.status_code >= 400 and user_instructions:
                    # Retry without user_instructions if specific model tier doesn't accept instructions
                    payload.pop("user_instructions", None)
                elif resp.status_code >= 400:
                    body = await resp.aread()
                    raise RuntimeError(
                        f"CAMB.AI MARS8 TTS error ({resp.status_code}): {body.decode('utf-8', 'replace')[:400]}"
                    )
                else:
                    with open(raw_out, "wb") as out_f:
                        async for chunk in resp.aiter_bytes():
                            out_f.write(chunk)
                    return

            async with client.stream("POST", url, headers=headers, json=payload) as resp2:
                if resp2.status_code >= 400:
                    body = await resp2.aread()
                    raise RuntimeError(
                        f"CAMB.AI MARS8 TTS error ({resp2.status_code}): {body.decode('utf-8', 'replace')[:400]}"
                    )
                with open(raw_out, "wb") as out_f:
                    async for chunk in resp2.aiter_bytes():
                        out_f.write(chunk)

    async def synthesize_raw_base(
        self,
        segment: TranscriptSegment,
        target: ResolvedVoiceTarget,
        job_dir: Path,
        base_wav: Path,
    ) -> Path:
        voice_id = (target.cloned_voice_ids or {}).get(self.PROVIDER_KEY)
        if not voice_id:
            raise RuntimeError(f"Voice target {target.display_label} is missing CAMB.AI voice_id.")

        style_instr = build_prosody_instruction(segment.emotion, segment.expressiveness)
        tmp_raw = base_wav.with_name(f"{base_wav.stem}_untrimmed.wav")
        tmp_raw.parent.mkdir(parents=True, exist_ok=True)

        if self._sdk_client is not None:
            try:
                await asyncio.to_thread(
                    self._tts_sdk_sync,
                    segment.km_text.strip(),
                    voice_id,
                    style_instr,
                    tmp_raw,
                )
            except Exception as exc:
                logger.warning("camb-sdk tts fell back to REST (%s)", exc)
                await self._tts_rest(segment.km_text.strip(), voice_id, style_instr, tmp_raw)
        else:
            await self._tts_rest(segment.km_text.strip(), voice_id, style_instr, tmp_raw)

        await trim_silence_and_normalize(tmp_raw, base_wav, sample_rate=48000)
        tmp_raw.unlink(missing_ok=True)
        return base_wav

    async def cleanup(self, targets: List[ResolvedVoiceTarget]) -> None:
        if not settings.camb_cleanup_voices:
            return
        headers = {"x-api-key": settings.camb_api_key}
        base = settings.camb_api_base_url.rstrip("/")
        async with httpx.AsyncClient(timeout=30.0) as client:
            for tgt in targets:
                if not tgt.cloned_voice_ids:
                    continue
                vid = tgt.cloned_voice_ids.get(self.PROVIDER_KEY)
                if not vid:
                    continue
                try:
                    await client.delete(f"{base}/custom-voice/{vid}", headers=headers)
                    tgt.cloned_voice_ids.pop(self.PROVIDER_KEY, None)
                except Exception as exc:
                    logger.debug("Optional CAMB.AI voice cleanup skipped for %s: %s", vid, exc)


class ElevenLabsCloudProvider(BaseTTSProvider):
    """Option B2: Cloud Voice Cloning via ElevenLabs Instant Voice Cloning + Multilingual v3 TTS."""

    BASE_URL = "https://api.elevenlabs.io/v1"
    PROVIDER_KEY = "cloud_elevenlabs"

    def __init__(self) -> None:
        if not settings.elevenlabs_api_key:
            raise ValueError(
                "ELEVENLABS_API_KEY is missing in `.env`. Add your ElevenLabs API key or select CAMB.AI MARS8."
            )

    async def prepare_targets(
        self,
        targets: List[ResolvedVoiceTarget],
        job_dir: Path,
    ) -> None:
        headers = {"xi-api-key": settings.elevenlabs_api_key}
        seen_keys: set[str] = set()
        async with httpx.AsyncClient(timeout=120.0) as client:
            for tgt in targets:
                if tgt.key in seen_keys:
                    continue
                seen_keys.add(tgt.key)
                if tgt.cloned_voice_ids is None:
                    tgt.cloned_voice_ids = {}
                if tgt.cloned_voice_ids.get(self.PROVIDER_KEY):
                    continue

                voice_name = f"khmerdub-{job_dir.name[:6]}-{tgt.key.replace(':', '-')}"
                with open(tgt.ref_wav_path, "rb") as f:
                    resp = await client.post(
                        f"{self.BASE_URL}/voices/add",
                        headers=headers,
                        data={"name": voice_name, "description": f"KhmerDub Studio ({tgt.display_label})"},
                        files=[("files", (tgt.ref_wav_path.name, f, "audio/wav"))],
                    )
                if resp.status_code >= 400:
                    raise RuntimeError(
                        f"ElevenLabs voice clone error ({resp.status_code}): {resp.text[:400]}"
                    )
                cloned_id = str(resp.json()["voice_id"])
                tgt.cloned_voice_ids[self.PROVIDER_KEY] = cloned_id

    async def synthesize_raw_base(
        self,
        segment: TranscriptSegment,
        target: ResolvedVoiceTarget,
        job_dir: Path,
        base_wav: Path,
    ) -> Path:
        voice_id = (target.cloned_voice_ids or {}).get(self.PROVIDER_KEY)
        if not voice_id:
            raise RuntimeError(f"Voice target {target.display_label} missing ElevenLabs voice_id.")

        emo = normalize_emotion(segment.emotion)
        exp = min(1.0, max(0.0, float(segment.expressiveness if segment.expressiveness is not None else 0.5)))
        emo_style_boost = {
            EmotionEnum.NEUTRAL: 0.0,
            EmotionEnum.SERIOUS: 0.05,
            EmotionEnum.SAD: 0.12,
            EmotionEnum.WHISPER: 0.10,
            EmotionEnum.HAPPY: 0.18,
            EmotionEnum.DRAMATIC: 0.24,
            EmotionEnum.EXCITED: 0.28,
        }.get(emo, 0.0)

        stability = round(min(0.85, max(0.20, 0.75 - 0.48 * exp)), 2)
        style_val = round(min(0.95, max(0.0, 0.10 + 0.55 * exp + emo_style_boost)), 2)

        tmp_mp3 = base_wav.with_name(f"{base_wav.stem}_untrimmed.mp3")
        tmp_mp3.parent.mkdir(parents=True, exist_ok=True)
        headers = {
            "xi-api-key": settings.elevenlabs_api_key,
            "Content-Type": "application/json",
            "Accept": "audio/mpeg",
        }
        payload = {
            "text": segment.km_text.strip(),
            "model_id": settings.elevenlabs_model_id,
            "voice_settings": {
                "stability": stability,
                "similarity_boost": 0.85,
                "style": style_val,
            },
        }
        async with httpx.AsyncClient(timeout=120.0) as client:
            resp = await client.post(
                f"{self.BASE_URL}/text-to-speech/{voice_id}",
                headers=headers,
                json=payload,
            )
            if resp.status_code >= 400:
                raise RuntimeError(f"ElevenLabs TTS error ({resp.status_code}): {resp.text[:400]}")
            tmp_mp3.write_bytes(resp.content)

        await trim_silence_and_normalize(tmp_mp3, base_wav, sample_rate=48000)
        tmp_mp3.unlink(missing_ok=True)
        return base_wav


def create_tts_provider(mode: TTSModeEnum) -> BaseTTSProvider:
    """Factory instantiating the requested Khmer Voice Cloning engine."""
    if mode == TTSModeEnum.LOCAL_VOXCPM2:
        return VoxCPM2LocalProvider()
    if mode == TTSModeEnum.CLOUD_CAMB:
        return CambMARS8CloudProvider()
    if mode == TTSModeEnum.CLOUD_ELEVENLABS:
        return ElevenLabsCloudProvider()
    raise ValueError(f"Unsupported TTS mode: {mode}")


def _base_cache_signature(
    segment: TranscriptSegment,
    target_key: str,
    tts_mode: TTSModeEnum,
) -> Dict[str, Any]:
    emo_str = segment.emotion.value if isinstance(segment.emotion, EmotionEnum) else str(segment.emotion)
    return {
        "km_text": (segment.km_text or "").strip(),
        "target_key": target_key,
        "emotion": emo_str,
        "expressiveness": round(float(segment.expressiveness or 0.5), 2),
        "tts_mode": tts_mode.value,
    }


def _is_base_wav_cache_valid(
    base_wav: Path,
    segment: TranscriptSegment,
    target_key: str,
    tts_mode: TTSModeEnum,
) -> bool:
    meta_file = base_wav.with_suffix(".meta.json")
    if not base_wav.exists() or not meta_file.exists():
        return False
    try:
        saved = json.loads(meta_file.read_text(encoding="utf-8"))
        return saved == _base_cache_signature(segment, target_key, tts_mode)
    except Exception:
        return False


def _write_base_wav_cache_meta(
    base_wav: Path,
    segment: TranscriptSegment,
    target_key: str,
    tts_mode: TTSModeEnum,
) -> None:
    meta_file = base_wav.with_suffix(".meta.json")
    meta_file.write_text(
        json.dumps(_base_cache_signature(segment, target_key, tts_mode), ensure_ascii=False),
        encoding="utf-8",
    )


async def _apply_segment_prosody(
    segment: TranscriptSegment,
    base_wav: Path,
    final_wav: Path,
    job_dir: Path,
) -> None:
    """Render `final_wav` from `base_wav` using segment's pitch, speed, emotion, expressiveness & gain."""
    emo_str = segment.emotion.value if isinstance(segment.emotion, EmotionEnum) else str(segment.emotion)
    _, dur_sec, peaks = await apply_prosody_dsp(
        raw_tts_wav=base_wav,
        output_wav=final_wav,
        emotion=emo_str,
        pitch_semitones=segment.pitch_semitones,
        speed=segment.speed,
        expressiveness=segment.expressiveness,
        gain_db=segment.gain_db,
        sample_rate=48000,
        peak_buckets=72,
    )
    segment.raw_tts_audio_relpath = base_wav.relative_to(job_dir).as_posix()
    segment.tts_audio_relpath = final_wav.relative_to(job_dir).as_posix()
    segment.tts_duration_sec = dur_sec
    segment.waveform_peaks = peaks
    # Invalidate stale Stage 5 alignment path since clip audio changed
    segment.aligned_audio_relpath = None


async def synthesize_single_segment(
    segment: TranscriptSegment,
    speakers: List[SpeakerProfile],
    custom_voices: List[CustomVoiceProfile],
    tts_mode: TTSModeEnum,
    job_dir: Path,
    dsp_only: bool = False,
) -> TranscriptSegment:
    """Synthesize or re-render prosody for a single Khmer segment (powers instant 'Regenerate Clip' UI)."""
    if not (segment.km_text or "").strip():
        raise ValueError("Segment Khmer text (`km_text`) cannot be empty when regenerating a clip.")

    tts_dir = job_dir / "tts_segments"
    tts_dir.mkdir(parents=True, exist_ok=True)
    base_wav = tts_dir / f"seg_{segment.id:04d}_base.wav"
    final_wav = tts_dir / f"seg_{segment.id:04d}.wav"

    preset_cloud_cache = _load_job_preset_cloud_cache(job_dir)
    target = resolve_segment_voice_target(
        segment=segment,
        speakers=speakers,
        custom_voices=custom_voices,
        job_dir=job_dir,
        preset_cloud_cache=preset_cloud_cache,
    )

    # Fast lossless DSP-only path when raw base TTS exists and matches text/voice/emotion
    if dsp_only and _is_base_wav_cache_valid(base_wav, segment, target.key, tts_mode):
        await _apply_segment_prosody(segment, base_wav, final_wav, job_dir)
        return segment

    provider = create_tts_provider(tts_mode)
    try:
        await provider.prepare_targets([target], job_dir)
        await provider.synthesize_raw_base(segment, target, job_dir, base_wav)
        _write_base_wav_cache_meta(base_wav, segment, target.key, tts_mode)
        _save_job_preset_cloud_cache(job_dir, preset_cloud_cache)
        await _apply_segment_prosody(segment, base_wav, final_wav, job_dir)
        return segment
    finally:
        await provider.cleanup([target])
        provider = None


async def run_khmer_voice_cloning(
    segments: List[TranscriptSegment],
    speakers: List[SpeakerProfile],
    tts_mode: TTSModeEnum,
    job_dir: Path,
    custom_voices: Optional[List[CustomVoiceProfile]] = None,
    on_progress: Optional[ProgressCallback] = None,
) -> List[TranscriptSegment]:
    """Synthesize all Khmer lines with multi-style voice selection and per-segment prosody/intonation."""
    custom_list = custom_voices or []
    preset_cloud_cache = _load_job_preset_cloud_cache(job_dir)
    tts_dir = job_dir / "tts_segments"
    tts_dir.mkdir(parents=True, exist_ok=True)

    active_pairs: List[tuple[TranscriptSegment, ResolvedVoiceTarget, bool]] = []
    targets_needing_synthesis: Dict[str, ResolvedVoiceTarget] = {}

    for seg in segments:
        if not (seg.km_text or "").strip():
            continue
        tgt = resolve_segment_voice_target(
            segment=seg,
            speakers=speakers,
            custom_voices=custom_list,
            job_dir=job_dir,
            preset_cloud_cache=preset_cloud_cache,
        )
        base_wav = tts_dir / f"seg_{seg.id:04d}_base.wav"
        cached = _is_base_wav_cache_valid(base_wav, seg, tgt.key, tts_mode)
        active_pairs.append((seg, tgt, cached))
        if not cached:
            targets_needing_synthesis.setdefault(tgt.key, tgt)

    if not active_pairs:
        return segments

    provider: Optional[BaseTTSProvider] = None
    target_list = list(targets_needing_synthesis.values())

    try:
        if target_list:
            provider = create_tts_provider(tts_mode)
            if on_progress:
                await on_progress(
                    64.0,
                    f"Initializing {tts_mode.value} & preparing {len(target_list)} voice profile(s)...",
                )
            await provider.prepare_targets(target_list, job_dir)
            _save_job_preset_cloud_cache(job_dir, preset_cloud_cache)

        total = len(active_pairs)
        for idx, (seg, tgt, is_cached) in enumerate(active_pairs, start=1):
            base_wav = tts_dir / f"seg_{seg.id:04d}_base.wav"
            final_wav = tts_dir / f"seg_{seg.id:04d}.wav"

            emo_label = seg.emotion.value if isinstance(seg.emotion, EmotionEnum) else str(seg.emotion)
            pct = 66.0 + (18.0 * (idx / max(1, total)))
            if not is_cached:
                assert provider is not None
                if on_progress:
                    await on_progress(
                        round(pct, 1),
                        f"Synthesizing Khmer line ({idx}/{total} • {tgt.display_label} • {emo_label})...",
                    )
                await provider.synthesize_raw_base(seg, tgt, job_dir, base_wav)
                _write_base_wav_cache_meta(base_wav, seg, tgt.key, tts_mode)
            else:
                if on_progress:
                    await on_progress(
                        round(pct, 1),
                        f"Applying prosody & intonation DSP ({idx}/{total} • cached {tgt.display_label})...",
                    )

            await _apply_segment_prosody(seg, base_wav, final_wav, job_dir)

        for spk in speakers:
            if tts_mode.value in spk.cloned_voice_ids:
                spk.cloned_voice_id = spk.cloned_voice_ids[tts_mode.value]

        if on_progress:
            await on_progress(85.0, "All Khmer voice-cloned & prosody-shaped segments ready at 48kHz.")
        return segments
    finally:
        if provider is not None:
            await provider.cleanup(target_list)
            provider = None
