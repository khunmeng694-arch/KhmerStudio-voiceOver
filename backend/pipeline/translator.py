"""Stage 3: Duration-Aware Chinese & English -> Natural Spoken Khmer Translation with Tone & Emotion Inference."""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

import httpx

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

logger = get_logger("dubstudio.stage3_translate")

ProgressCallback = Callable[[float, str], Awaitable[None]]

# Number of previous segments sent as read-only context with each batch.
_CONTEXT_WINDOW = 3

# Per-job fallback state when running in `gemini_with_ollama_fallback` mode.
_ollama_fallback_used = False
_gemini_disabled_for_job = False

# Pacing state to keep Gemini requests within free-tier RPM limits.
_gemini_rate_lock: Optional[asyncio.Lock] = None
_gemini_last_request_ts: float = 0.0


class TranslationConfigError(RuntimeError):
    """Non-retryable translation failure (missing key, LLM server unreachable, model not pulled)."""


TONE_GUIDELINES: Dict[str, str] = {
    TranslationToneEnum.CONVERSATIONAL.value: (
        "TONE PRESET — CONVERSATIONAL: Everyday natural spoken Cambodian "
        "(ភាសាខ្មែរនិយាយធម្មជាតិ). Use warm, idiomatic conversational pronouns "
        "(ខ្ញុំ, បង, អូន, អ្នក, គាត់, យើង) and natural spoken particles "
        "(ណា, ទេ, ផង, ហ្នឹងហើយ, មែនទេ) where emotionally natural."
    ),
    TranslationToneEnum.FORMAL.value: (
        "TONE PRESET — FORMAL / DOCUMENTARY: Clear, articulate, respectful "
        "broadcast/documentary Khmer (ភាសាផ្លូវការ និងឯកសារ). Use polished vocabulary, "
        "clear terminology, and respectful pronouns (លោកអ្នក, យើងខ្ញុំ, លោក, អ្នកស្រី) "
        "without sounding stiff or archaic."
    ),
    TranslationToneEnum.DRAMATIC.value: (
        "TONE PRESET — DRAMATIC / MOVIE: Cinema and drama dubbing Khmer (ភាសាភាពយន្ត). "
        "Preserve dramatic tension, emotional subtext, interpersonal hierarchy, and "
        "expressive spoken cadence fit for voice acting."
    ),
    TranslationToneEnum.ENERGETIC.value: (
        "TONE PRESET — ENERGETIC / SOCIAL MEDIA: Upbeat, punchy, modern Cambodian "
        "creator/social-media style (សកម្ម រស់រវើក). Keep hooks snappy, lively, and "
        "engaging while remaining 100% natural spoken Khmer."
    ),
}

BASE_SYSTEM_INSTRUCTION = (
    "You are an expert Mandarin Chinese & English-to-Khmer dubbing script adapter and native Cambodian voice-acting director.\n"
    "Your task is to translate spoken Mandarin Chinese (`zh`) and/or English (`en`) video dialogue into natural, expressive spoken Khmer "
    "(ភាសាខ្មែរនិយាយតាមជាក់ស្ដែង) meant to be performed aloud by voice actors.\n\n"
    "CRITICAL DUBBING RULES:\n"
    "1. NATURAL SPOKEN KHMER: Avoid robotic word-for-word translation. Adapt idioms from Chinese or English into authentic Cambodian spoken expressions that sound natural to native Khmer listeners.\n"
    "2. STRICT DURATION & SYLLABLE FIT: Each segment specifies `duration_sec` and `target_khmer_syllables`. Because Khmer phrasing often takes more syllables than Chinese characters or English monosyllables, condense redundant filler so the spoken Khmer line fits comfortably inside `duration_sec` without sounding rushed.\n"
    '3. REALISTIC PROSODY EMOTION TAG: Infer the best vocal delivery emotion for each line from dialogue context: one of `"Neutral"`, `"Happy"`, `"Serious"`, `"Excited"`, `"Sad"`, `"Whisper"`, or `"Dramatic"`.\n'
    "4. SUBTITLE READABILITY: Separate distinct Khmer clauses with a standard space (` `), and do NOT include pinyin, Chinese characters, untranslated English sentences (except universal brand/tech proper nouns when natural in Khmer), speaker labels, or explanations inside `km_text`.\n"
    "5. OUTPUT FORMAT: Return ONLY a valid JSON object matching:\n"
    '   `{"translations": [{"id": <int>, "km_text": "<Khmer string>", "emotion": "<Neutral|Happy|Serious|Excited|Sad|Whisper|Dramatic>"}]}`\n'
    "   with every requested segment `id` present."
)


def _build_system_prompt(tone: TranslationToneEnum) -> str:
    guide = TONE_GUIDELINES.get(
        tone.value,
        TONE_GUIDELINES[TranslationToneEnum.CONVERSATIONAL.value],
    )
    return f"{BASE_SYSTEM_INSTRUCTION}\n\n{guide}"


def _extract_json_payload(raw_text: str) -> Dict[str, Any]:
    """Robustly parse JSON object (or array wrapper) from LLM response even if wrapped in markdown fences."""
    cleaned = (raw_text or "").strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    parsed: Any = None
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        obj_start, obj_end = cleaned.find("{"), cleaned.rfind("}")
        arr_start, arr_end = cleaned.find("["), cleaned.rfind("]")
        if obj_start != -1 and obj_end > obj_start and (arr_start == -1 or obj_start < arr_start):
            parsed = json.loads(cleaned[obj_start : obj_end + 1])
        elif arr_start != -1 and arr_end > arr_start:
            parsed = json.loads(cleaned[arr_start : arr_end + 1])
        else:
            raise

    if isinstance(parsed, list):
        return {"translations": parsed}
    if isinstance(parsed, dict):
        return parsed
    raise ValueError(f"Unexpected JSON root type from translation LLM: {type(parsed).__name__}")


def _parse_translation_map(data: Dict[str, Any]) -> Dict[int, Tuple[str, Optional[EmotionEnum]]]:
    """Extract `{segment_id: (km_text, emotion)}` safely across minor LLM schema variations."""
    rows: List[Any] = []
    for key in ("translations", "segments", "items", "results"):
        val = data.get(key)
        if isinstance(val, list):
            rows = val
            break

    result: Dict[int, Tuple[str, Optional[EmotionEnum]]] = {}
    for item in rows:
        if not isinstance(item, dict):
            continue
        raw_id = item.get("id")
        try:
            seg_id = int(raw_id)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            continue
        km_text = str(item.get("km_text", "") or "").strip()
        raw_emotion = item.get("emotion")
        emotion = normalize_emotion(raw_emotion) if raw_emotion is not None and str(raw_emotion).strip() else None
        result[seg_id] = (km_text, emotion)
    return result


def _active_provider() -> str:
    """Resolve the effective LLM provider."""
    provider = (settings.translation_provider or "gemini").strip().lower()
    if provider == "openai_compatible":
        return "openai_compatible"
    if provider == "gemini_with_ollama_fallback":
        return "gemini_with_ollama_fallback" if settings.gemini_api_key else "openai_compatible"
    if provider == "gemini" and not settings.gemini_api_key and settings.openai_api_key:
        return "openai_compatible"
    return "gemini"


def _active_model_label() -> str:
    provider = _active_provider()
    if provider == "openai_compatible":
        return settings.openai_model
    if provider == "gemini_with_ollama_fallback":
        return f"{settings.gemini_model} (fallback: {settings.openai_model})"
    return settings.gemini_model


def _is_gemini_hard_disable_error(exc: Exception) -> bool:
    """Errors where retrying Gemini during this job will not help (auth, bad model, daily quota)."""
    msg = str(exc).lower()
    return any(
        token in msg
        for token in (
            "api_key_invalid",
            "api key",
            "permission_denied",
            "401",
            "403",
            "404",
            "not found",
            "perday",
            "requestsperday",
            "daily",
        )
    )


def _is_gemini_rate_limit_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(token in msg for token in ("429", "resource_exhausted", "quota", "rate limit"))


def _extract_retry_delay_sec(exc: Exception) -> Optional[float]:
    msg = str(exc)
    match = re.search(r"retry in\s+(\d+(?:\.\d+)?)s", msg, flags=re.IGNORECASE)
    if not match:
        match = re.search(r"retryDelay['\"]?\s*[:=]\s*['\"]?(\d+(?:\.\d+)?)s", msg, flags=re.IGNORECASE)
    if not match:
        return None
    try:
        return float(match.group(1))
    except ValueError:
        return None


async def _wait_for_gemini_slot() -> None:
    """Pace Gemini requests using `GEMINI_MIN_INTERVAL_SEC` (e.g. 13s for 5 RPM free tier)."""
    global _gemini_rate_lock, _gemini_last_request_ts
    min_interval = settings.gemini_min_interval_sec
    if min_interval <= 0:
        return
    if _gemini_rate_lock is None:
        _gemini_rate_lock = asyncio.Lock()
    async with _gemini_rate_lock:
        now = time.monotonic()
        if _gemini_last_request_ts > 0:
            wait_sec = min_interval - (now - _gemini_last_request_ts)
            if wait_sec > 0:
                logger.info(
                    "Pacing Gemini request: waiting %.1fs to stay within RPM limit...",
                    wait_sec,
                )
                await asyncio.sleep(wait_sec)
        _gemini_last_request_ts = time.monotonic()


def _is_local_base_url() -> bool:
    url = settings.openai_base_url.lower()
    return "localhost" in url or "127.0.0.1" in url or "0.0.0.0" in url or "[::1]" in url


def _is_ollama_endpoint() -> bool:
    """True when the OpenAI-compatible base URL points at an Ollama server."""
    if settings.ollama_native_api in {"1", "true", "yes", "on"}:
        return True
    return ":11434" in settings.openai_base_url


def _use_ollama_native_api() -> bool:
    """Use Ollama's native `/api/chat` (supports `think`, `keep_alive`, `num_ctx`, JSON grammar)."""
    mode = settings.ollama_native_api
    if mode in {"0", "false", "no", "off"}:
        return False
    if mode in {"1", "true", "yes", "on"}:
        return True
    return _is_ollama_endpoint()


def _ollama_start_hint() -> str:
    if os.name == "nt":
        return "Start Ollama (or launch via `.\\run.bat` / `.\\run.ps1`) after installing from https://ollama.com/download"
    return "Start it with: OLLAMA_NUM_PARALLEL=4 OLLAMA_FLASH_ATTENTION=1 OLLAMA_KEEP_ALIVE=0 ollama serve"


def _ollama_root_url() -> str:
    base = settings.openai_base_url.rstrip("/")
    if base.endswith("/v1"):
        base = base[: -len("/v1")]
    return base


def _ollama_model_matches(listed_name: str, wanted: str) -> bool:
    listed = (listed_name or "").strip()
    if not listed:
        return False
    if listed == wanted:
        return True
    if ":" not in wanted:
        return listed == f"{wanted}:latest"
    return False


def _new_http_client() -> httpx.AsyncClient:
    conc = settings.translation_concurrency
    return httpx.AsyncClient(
        timeout=httpx.Timeout(settings.translation_timeout_sec, connect=10.0),
        limits=httpx.Limits(max_connections=conc * 2 + 2, max_keepalive_connections=conc + 2),
    )


async def _call_gemini_json(
    system_prompt: str,
    user_prompt: str,
    client: Optional[httpx.AsyncClient] = None,
) -> Dict[str, Any]:
    if not settings.gemini_api_key:
        raise TranslationConfigError(
            "GEMINI_API_KEY is not configured in `.env`. "
            "Set GEMINI_API_KEY or switch TRANSLATION_PROVIDER=openai_compatible (e.g. local Ollama)."
        )

    await _wait_for_gemini_slot()

    # Cap each Gemini call (default 90s) so a stalled connection triggers Ollama fallback.
    try:
        gemini_timeout = max(15.0, float(os.getenv("GEMINI_TIMEOUT_SEC", "90")))
    except ValueError:
        gemini_timeout = 90.0

    try:
        from google import genai
        from google.genai import types
    except ImportError:
        genai = None  # type: ignore[assignment]
        types = None  # type: ignore[assignment]

    if genai is not None and types is not None:
        async def _run_sdk_call() -> Any:
            gclient = genai.Client(
                api_key=settings.gemini_api_key,
                vertexai=False,
            )
            async with gclient.aio as aclient:
                return await aclient.models.generate_content(
                    model=settings.gemini_model,
                    contents=user_prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system_prompt,
                        response_mime_type="application/json",
                        temperature=0.35,
                    ),
                )

        try:
            response = await asyncio.wait_for(_run_sdk_call(), timeout=gemini_timeout)
        except asyncio.TimeoutError as exc:
            raise RuntimeError(f"Gemini request timed out after {gemini_timeout:.0f}s.") from exc

        raw_text = (getattr(response, "text", None) or "").strip()
        if not raw_text:
            raise RuntimeError("Gemini returned an empty response.")
        return _extract_json_payload(raw_text)

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{settings.gemini_model}:generateContent"
    payload = {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": {
            "temperature": 0.35,
            "responseMimeType": "application/json",
        },
    }
    headers = {
        "x-goog-api-key": settings.gemini_api_key,
        "Content-Type": "application/json",
    }
    try:
        if client is None:
            async with _new_http_client() as own_client:
                resp = await own_client.post(url, headers=headers, json=payload, timeout=gemini_timeout)
        else:
            resp = await client.post(url, headers=headers, json=payload, timeout=gemini_timeout)
    except httpx.TimeoutException as exc:
        raise RuntimeError(f"Gemini REST request timed out after {gemini_timeout:.0f}s.") from exc

    if resp.status_code >= 400:
        raise RuntimeError(f"Gemini API error ({resp.status_code}): {resp.text[:500]}")
    body = resp.json()
    candidates = body.get("candidates") or []
    if not candidates:
        raise RuntimeError(f"Gemini returned no candidates: {body}")
    parts = candidates[0].get("content", {}).get("parts", [])
    raw_text = "".join(p.get("text", "") for p in parts if isinstance(p, dict))
    return _extract_json_payload(raw_text)


# Whether to send `"think": false` to Ollama. Disabling reasoning makes thinking models
# (e.g. qwen3.x) several times faster; cleared automatically if the server/model rejects it.
_ollama_send_think_flag = True


async def _call_ollama_native_json(
    system_prompt: str,
    user_prompt: str,
    client: httpx.AsyncClient,
) -> Dict[str, Any]:
    """Fast path for local Ollama: JSON-grammar output, no reasoning tokens, explicit context size."""
    global _ollama_send_think_flag

    url = f"{_ollama_root_url()}/api/chat"
    payload: Dict[str, Any] = {
        "model": settings.openai_model,
        "stream": False,
        "format": "json",
        "keep_alive": settings.ollama_request_keep_alive,
        "options": {
            "temperature": 0.35,
            "num_ctx": settings.ollama_num_ctx,
            # Cap generation so a degenerate repetition loop cannot stall a whole batch slot.
            "num_predict": int(settings.ollama_num_ctx * 0.6),
        },
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    if _ollama_send_think_flag:
        payload["think"] = False

    try:
        resp = await client.post(url, json=payload)
        if resp.status_code == 400 and "think" in payload and "think" in resp.text.lower():
            logger.info("Ollama model '%s' rejected `think=false`; continuing without it.", settings.openai_model)
            _ollama_send_think_flag = False
            payload.pop("think", None)
            resp = await client.post(url, json=payload)
    except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
        raise TranslationConfigError(
            f"Cannot reach Ollama at {_ollama_root_url()} ({exc}). {_ollama_start_hint()}"
        ) from exc

    if resp.status_code == 404:
        raise TranslationConfigError(
            f"Ollama model '{settings.openai_model}' not found ({resp.text[:200]}). "
            f"Pull it first: ollama pull {settings.openai_model}"
        )
    if resp.status_code >= 400:
        raise RuntimeError(f"Ollama error ({resp.status_code}): {resp.text[:500]}")
    body = resp.json()
    raw_text = str((body.get("message") or {}).get("content") or "").strip()
    if not raw_text:
        raise RuntimeError(f"Ollama returned an empty response (done_reason={body.get('done_reason')}).")
    return _extract_json_payload(raw_text)


async def _call_openai_compatible_json(
    system_prompt: str,
    user_prompt: str,
    client: Optional[httpx.AsyncClient] = None,
) -> Dict[str, Any]:
    if not settings.openai_api_key and not _is_local_base_url():
        raise TranslationConfigError(
            "OPENAI_API_KEY is not configured in `.env`. "
            "Set OPENAI_API_KEY (or use a local Ollama/vLLM URL)."
        )

    if client is None:
        async with _new_http_client() as own_client:
            return await _call_openai_compatible_json(system_prompt, user_prompt, own_client)

    if _use_ollama_native_api():
        return await _call_ollama_native_json(system_prompt, user_prompt, client)

    url = f"{settings.openai_base_url.rstrip('/')}/chat/completions"
    headers = {"Content-Type": "application/json"}
    if settings.openai_api_key:
        headers["Authorization"] = f"Bearer {settings.openai_api_key}"

    payload = {
        "model": settings.openai_model,
        "temperature": 0.35,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    try:
        resp = await client.post(url, headers=headers, json=payload)
    except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
        raise TranslationConfigError(
            f"Cannot reach OpenAI-compatible LLM at {settings.openai_base_url} ({exc})."
        ) from exc
    if resp.status_code in {401, 403}:
        raise TranslationConfigError(f"OpenAI-compatible LLM rejected credentials ({resp.status_code}).")
    if resp.status_code >= 400:
        raise RuntimeError(f"OpenAI-compatible LLM error ({resp.status_code}): {resp.text[:500]}")
    body = resp.json()
    raw_text = body["choices"][0]["message"]["content"]
    return _extract_json_payload(raw_text)


async def _invoke_llm_json(
    system_prompt: str,
    user_prompt: str,
    client: Optional[httpx.AsyncClient] = None,
) -> Dict[str, Any]:
    global _ollama_fallback_used, _gemini_disabled_for_job, _gemini_last_request_ts

    provider = _active_provider()
    if provider == "openai_compatible":
        return await _call_openai_compatible_json(system_prompt, user_prompt, client)

    if provider == "gemini_with_ollama_fallback":
        if not _gemini_disabled_for_job:
            try:
                data = await _call_gemini_json(system_prompt, user_prompt, client)
                logger.info("Translated request via Gemini (%s).", settings.gemini_model)
                return data
            except Exception as exc:
                if _is_gemini_hard_disable_error(exc):
                    _gemini_disabled_for_job = True
                    logger.warning(
                        "Gemini auth/model/daily-quota error (%s); switching remaining batches to local Ollama.",
                        exc,
                    )
                elif _is_gemini_rate_limit_error(exc):
                    retry_sec = _extract_retry_delay_sec(exc)
                    if retry_sec is not None and retry_sec <= 70.0:
                        wait_sec = retry_sec + 1.0
                        logger.warning(
                            "Gemini hit RPM limit (429); sleeping %.1fs before retrying Gemini once...",
                            wait_sec,
                        )
                        await asyncio.sleep(wait_sec)
                        _gemini_last_request_ts = 0.0
                        try:
                            data = await _call_gemini_json(system_prompt, user_prompt, client)
                            logger.info("Translated request via Gemini (%s) after 429 retry.", settings.gemini_model)
                            return data
                        except Exception as retry_exc:
                            if _is_gemini_hard_disable_error(retry_exc) or _is_gemini_rate_limit_error(retry_exc):
                                _gemini_disabled_for_job = True
                            logger.warning(
                                "Gemini retry still failed (%s); falling back to local Ollama.",
                                retry_exc,
                            )
                    else:
                        _gemini_disabled_for_job = True
                        logger.warning(
                            "Gemini quota/rate-limit error (%s); switching remaining batches to local Ollama.",
                            exc,
                        )
                else:
                    logger.warning(
                        "Gemini failed (%s); falling back to local Ollama for this request.",
                        exc,
                    )

        _ollama_fallback_used = True
        data = await _call_openai_compatible_json(system_prompt, user_prompt, client)
        logger.info("Translated request via local Ollama fallback (%s).", settings.openai_model)
        return data

    data = await _call_gemini_json(system_prompt, user_prompt, client)
    logger.info("Translated request via Gemini (%s).", settings.gemini_model)
    return data


async def _preflight_local_llm(client: httpx.AsyncClient) -> None:
    """Fail fast with an actionable message if local Ollama is down or the model isn't pulled."""
    if _active_provider() != "openai_compatible" or not _is_ollama_endpoint():
        return
    root = _ollama_root_url()
    try:
        resp = await client.get(f"{root}/api/tags", timeout=10.0)
    except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
        raise TranslationConfigError(
            f"Cannot reach Ollama at {root} ({exc}). {_ollama_start_hint()}"
        ) from exc
    if resp.status_code >= 400:
        logger.warning("Ollama /api/tags returned %d; skipping model pre-check.", resp.status_code)
        return
    models = resp.json().get("models") or []
    names = [str(m.get("name") or m.get("model") or "") for m in models if isinstance(m, dict)]
    if not any(_ollama_model_matches(n, settings.openai_model) for n in names):
        raise TranslationConfigError(
            f"Ollama model '{settings.openai_model}' is not pulled (available: {', '.join(names) or 'none'}). "
            f"Run: ollama pull {settings.openai_model}"
        )


async def unload_local_llm_from_vram(client: Optional[httpx.AsyncClient] = None) -> None:
    """Ask Ollama to evict the translation model (`keep_alive: 0`) so Stage 4 gets the full GPU.

    Safe to call at any time: it is a no-op when Ollama was not used and never raises.
    """
    global _ollama_fallback_used

    if not settings.ollama_unload_after_translation:
        return
    provider = _active_provider()
    used_ollama = (provider == "openai_compatible") or (
        provider == "gemini_with_ollama_fallback" and _ollama_fallback_used
    )
    if not used_ollama or not _is_ollama_endpoint():
        return
    if client is None:
        async with _new_http_client() as own_client:
            await unload_local_llm_from_vram(own_client)
        return

    _ollama_fallback_used = False
    root = _ollama_root_url()
    model = settings.openai_model
    try:
        resp = await client.post(
            f"{root}/api/generate",
            json={"model": model, "keep_alive": 0},
            timeout=30.0,
        )
        if resp.status_code >= 400:
            logger.warning("Ollama unload request for '%s' returned %d: %s", model, resp.status_code, resp.text[:200])
            return

        # Confirm the runner has actually released VRAM before a GPU stage starts.
        for _ in range(30):
            ps = await client.get(f"{root}/api/ps", timeout=5.0)
            if ps.status_code >= 400:
                break
            loaded = [
                str(m.get("name") or m.get("model") or "")
                for m in (ps.json().get("models") or [])
                if isinstance(m, dict)
            ]
            if not any(_ollama_model_matches(n, model) for n in loaded):
                logger.info("Ollama model '%s' unloaded from VRAM.", model)
                return
            await asyncio.sleep(0.5)
        logger.warning("Ollama model '%s' still listed as loaded after unload request.", model)
    except Exception as exc:
        logger.warning("Could not unload Ollama model '%s' (%s); VRAM may still be occupied.", model, exc)


def _build_batch_prompt(
    batch: List[TranscriptSegment],
    context_before: List[TranscriptSegment],
) -> str:
    prev_ctx = []
    for seg in context_before:
        row: Dict[str, Any] = {
            "id": seg.id,
            "speaker": seg.speaker_id,
            "source_lang": seg.source_lang,
            "source_text": seg.source_text or seg.zh_text,
        }
        # With concurrent batches, the previous batch's Khmer may not exist yet.
        if (seg.km_text or "").strip():
            row["km_text"] = seg.km_text
        prev_ctx.append(row)

    items = []
    for seg in batch:
        dur = max(0.4, round(seg.end - seg.start, 2))
        target_syl = max(2, int(round(dur * settings.khmer_syllables_per_sec)))
        items.append(
            {
                "id": seg.id,
                "speaker": seg.speaker_id,
                "source_lang": seg.source_lang,
                "duration_sec": dur,
                "target_khmer_syllables": target_syl,
                "source_text": seg.source_text or seg.zh_text,
            }
        )

    body = {
        "previous_context_only": prev_ctx,
        "segments_to_translate": items,
    }
    return (
        "Translate each entry in `segments_to_translate` (from Mandarin Chinese `zh` or English `en`) "
        "into natural spoken Khmer (`km_text`) that fits its `duration_sec`, approximates "
        "`target_khmer_syllables` (±18%), and assigns the most natural `emotion`.\n\n"
        # Compact JSON (no indent) keeps prompts ~30% smaller for faster local prefill.
        + json.dumps(body, ensure_ascii=False)
    )


async def _translate_batch(
    batch: List[TranscriptSegment],
    context_before: List[TranscriptSegment],
    system_prompt: str,
    client: Optional[httpx.AsyncClient] = None,
) -> Dict[int, Tuple[str, Optional[EmotionEnum]]]:
    user_prompt = _build_batch_prompt(batch, context_before)
    data = await _invoke_llm_json(system_prompt, user_prompt, client)
    wanted = {seg.id for seg in batch}
    return {k: v for k, v in _parse_translation_map(data).items() if k in wanted}


async def _translate_batch_resilient(
    batch: List[TranscriptSegment],
    context_before: List[TranscriptSegment],
    system_prompt: str,
    client: httpx.AsyncClient,
) -> Dict[int, Tuple[str, Optional[EmotionEnum]]]:
    """Translate a batch with retry, recursive halving on bad output, and targeted re-asks for
    dropped lines. Small local models occasionally emit truncated JSON or skip ids in big batches;
    this recovers those lines without failing the whole 20+ minute job."""
    result: Dict[int, Tuple[str, Optional[EmotionEnum]]] = {}
    last_exc: Optional[Exception] = None
    for attempt in range(2):
        try:
            result = await _translate_batch(batch, context_before, system_prompt, client)
            last_exc = None
            break
        except TranslationConfigError:
            raise
        except Exception as exc:
            last_exc = exc
            logger.warning(
                "Translation batch (ids %d-%d, attempt %d/2) failed: %s",
                batch[0].id,
                batch[-1].id,
                attempt + 1,
                exc,
            )

    def _missing() -> List[TranscriptSegment]:
        return [seg for seg in batch if not result.get(seg.id, ("", None))[0].strip()]

    missing = _missing() if last_exc is None else list(batch)
    if not missing:
        return result

    if len(missing) == len(batch):
        if len(batch) == 1:
            logger.warning("Giving up on segment %d after retries; falling back to source text.", batch[0].id)
            return result
        # Whole batch unusable -> split in halves (smaller prompts/outputs are far more reliable).
        mid = len(batch) // 2
        left, right = batch[:mid], batch[mid:]
        left_map = await _translate_batch_resilient(left, context_before, system_prompt, client)
        right_map = await _translate_batch_resilient(
            right, left[-_CONTEXT_WINDOW:], system_prompt, client
        )
        return {**left_map, **right_map}

    # Partial output: re-ask only for the dropped lines (strictly smaller -> recursion terminates).
    logger.warning(
        "LLM skipped %d/%d line(s) in batch %d-%d; re-requesting them.",
        len(missing),
        len(batch),
        batch[0].id,
        batch[-1].id,
    )
    retry_map = await _translate_batch_resilient(missing, context_before, system_prompt, client)
    for seg_id, (km, emo) in retry_map.items():
        if km.strip():
            result[seg_id] = (km, emo)
    return result


async def _refine_overlong_segments(
    segments: List[TranscriptSegment],
    system_prompt: str,
    client: httpx.AsyncClient,
    semaphore: asyncio.Semaphore,
) -> None:
    """Condense only lines whose estimated Khmer duration exceeds `TRANSLATION_REFINE_RATIO` (default 1.40x)
    of their timestamp window. Milder overruns are left to FFmpeg `atempo` in Stage 5, which avoids
    spending LLM time on lines that already fit after time-stretching."""
    ratio_limit = settings.translation_refine_ratio
    candidates: List[Dict[str, Any]] = []
    for seg in segments:
        slot_dur = max(0.45, seg.end - seg.start)
        ratio = (seg.est_km_duration / slot_dur) if slot_dur > 0 else 1.0
        if ratio > ratio_limit and slot_dur >= 0.7:
            target_syl = max(2, int(round(slot_dur * settings.khmer_syllables_per_sec)))
            cur_syl = count_khmer_syllable_clusters(seg.km_text)
            candidates.append(
                {
                    "id": seg.id,
                    "speaker": seg.speaker_id,
                    "source_lang": seg.source_lang,
                    "duration_sec": round(slot_dur, 2),
                    "current_syllables": cur_syl,
                    "max_target_syllables": target_syl,
                    "source_text": seg.source_text or seg.zh_text,
                    "draft_km_text": seg.km_text,
                }
            )

    if not candidates:
        return

    logger.info(
        "Running duration-tightening pass on %d Khmer segment(s) over %.2fx their slot...",
        len(candidates),
        ratio_limit,
    )
    seg_by_id = {seg.id: seg for seg in segments}
    chunk_size = settings.translation_batch_size

    async def _refine_chunk(chunk: List[Dict[str, Any]]) -> None:
        refine_prompt = (
            "The following Khmer dubbing lines are too long for their video timestamp windows. "
            "Shorten each `draft_km_text` into punchier, natural spoken Khmer while preserving the full "
            "emotional meaning and staying at or below `max_target_syllables`. "
            'Return JSON: `{"translations": [{"id": <int>, "km_text": "<concise Khmer>"}]}`.\n\n'
            + json.dumps(chunk, ensure_ascii=False)
        )
        try:
            async with semaphore:
                data = await _invoke_llm_json(system_prompt, refine_prompt, client)
            refined_map = _parse_translation_map(data)
            for seg_id, (new_km, _) in refined_map.items():
                seg = seg_by_id.get(seg_id)
                if seg is None or not new_km:
                    continue
                new_est = estimate_khmer_spoken_duration(
                    new_km,
                    settings.khmer_syllables_per_sec,
                    speed=seg.speed,
                )
                if new_est <= seg.est_km_duration:
                    seg.km_text = new_km
                    seg.est_km_duration = new_est
        except Exception as exc:
            logger.warning("Optional duration-tightening chunk skipped due to warning: %s", exc)

    await asyncio.gather(
        *(_refine_chunk(candidates[i : i + chunk_size]) for i in range(0, len(candidates), chunk_size))
    )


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
        base = min(0.95, base + 0.1)
    elif tone == TranslationToneEnum.FORMAL:
        base = max(0.3, base - 0.1)
    return round(base, 2)


def save_editable_script_artifacts(
    segments: List[TranscriptSegment],
    job_dir: Path,
    srt_segments: Optional[List[TranscriptSegment]] = None,
) -> tuple[Path, Path]:
    """Persist structured JSON (`script_segments.json`) and UTF-8 `subtitles_km.srt`."""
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
            "source_text": seg.source_text or seg.zh_text,
            "km_text": seg.km_text,
            "voice_profile": seg.voice_profile,
            "emotion": seg.emotion.value if isinstance(seg.emotion, EmotionEnum) else str(seg.emotion),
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
    srt_path.write_text(generate_srt_content(srt_source, bilingual=False), encoding="utf-8")
    return script_json_path, srt_path


async def _gather_or_cancel(coros: List[Awaitable[Any]]) -> None:
    """`asyncio.gather` that cancels sibling batches as soon as one raises a fatal error."""
    tasks = [asyncio.ensure_future(c) for c in coros]
    try:
        await asyncio.gather(*tasks)
    except BaseException:
        for t in tasks:
            if not t.done():
                t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise


async def run_duration_aware_translation(
    segments: List[TranscriptSegment],
    job_dir: Path,
    tone: TranslationToneEnum = TranslationToneEnum.CONVERSATIONAL,
    on_progress: Optional[ProgressCallback] = None,
) -> List[TranscriptSegment]:
    """Translate Chinese/English segments into natural, syllable-constrained Khmer.

    Batches of `TRANSLATION_BATCH_SIZE` lines are sent concurrently, bounded by
    `TRANSLATION_CONCURRENCY`. In `gemini_with_ollama_fallback` mode, Gemini calls are paced by
    `GEMINI_MIN_INTERVAL_SEC` to avoid hitting free-tier RPM limits; local Ollama is only loaded
    on demand if Gemini fails, and evicted from VRAM before Stage 4 (VoxCPM2).
    """
    global _ollama_fallback_used, _gemini_disabled_for_job, _gemini_rate_lock
    _ollama_fallback_used = False
    _gemini_disabled_for_job = False
    _gemini_rate_lock = asyncio.Lock()

    system_prompt = _build_system_prompt(tone)
    total = len(segments)
    batch_size = settings.translation_batch_size
    concurrency = settings.translation_concurrency

    if total == 0:
        save_editable_script_artifacts(segments, job_dir)
        return segments

    langs = {seg.source_lang for seg in segments}
    if langs == {"zh"}:
        src_label = "Mandarin"
    elif langs == {"en"}:
        src_label = "English"
    else:
        src_label = "Chinese/English"

    batches: List[Tuple[int, List[TranscriptSegment]]] = [
        (start_idx, segments[start_idx : start_idx + batch_size]) for start_idx in range(0, total, batch_size)
    ]
    semaphore = asyncio.Semaphore(concurrency)
    completed_lines = 0
    failed_ids: List[int] = []

    logger.info(
        "Translating %d segment(s) in %d batch(es) of <=%d with concurrency=%d (provider=%s, model=%s, gemini_interval=%.1fs).",
        total,
        len(batches),
        batch_size,
        concurrency,
        _active_provider(),
        _active_model_label(),
        settings.gemini_min_interval_sec,
    )

    async def _run_batch(start_idx: int, batch: List[TranscriptSegment], client: httpx.AsyncClient) -> None:
        nonlocal completed_lines
        # Context is the source text of the preceding lines (their Khmer may still be in flight).
        context_before = segments[max(0, start_idx - _CONTEXT_WINDOW) : start_idx]
        async with semaphore:
            translated_map = await _translate_batch_resilient(batch, context_before, system_prompt, client)

        for seg in batch:
            km_text, emo = translated_map.get(seg.id, ("", None))
            if not km_text.strip():
                failed_ids.append(seg.id)
            final_km = km_text.strip() or (seg.source_text or seg.zh_text).strip()
            final_emo = emo if emo is not None else EmotionEnum.NEUTRAL

            seg.km_text = final_km
            seg.emotion = final_emo
            seg.expressiveness = _default_expressiveness_for_emotion(final_emo, tone)
            seg.est_km_duration = estimate_khmer_spoken_duration(
                final_km,
                settings.khmer_syllables_per_sec,
                speed=seg.speed,
            )

        completed_lines += len(batch)
        if on_progress:
            pct = round(48.0 + (10.0 * (completed_lines / max(1, total))), 1)
            await on_progress(
                pct,
                f"Translating {src_label} -> {tone.value} Khmer ({completed_lines}/{total} lines, "
                f"{concurrency} parallel)...",
            )

    async with _new_http_client() as client:
        try:
            await _preflight_local_llm(client)
            if on_progress:
                await on_progress(
                    48.0,
                    f"Translating {src_label} -> {tone.value} Khmer ({total} lines, "
                    f"{len(batches)} batches x{concurrency} parallel)...",
                )
            await _gather_or_cancel([_run_batch(s, b, client) for s, b in batches])

            if len(failed_ids) > total * 0.5:
                raise RuntimeError(
                    f"Translation failed for {len(failed_ids)}/{total} segments. Check the LLM server logs "
                    f"and model ({_active_model_label()})."
                )
            if failed_ids:
                logger.warning(
                    "%d segment(s) kept source text after translation retries: %s",
                    len(failed_ids),
                    sorted(failed_ids)[:40],
                )

            if on_progress:
                await on_progress(59.0, "Checking Khmer syllable timing fit against timeline slots...")
            await _refine_overlong_segments(segments, system_prompt, client, semaphore)
        finally:
            # Always free VRAM for Stage 4 if Ollama was used, even on failure or cancellation.
            await unload_local_llm_from_vram(client)

    save_editable_script_artifacts(segments, job_dir)

    if on_progress:
        await on_progress(61.0, "Duration-aware Khmer script & prosody annotations ready.")

    return segments