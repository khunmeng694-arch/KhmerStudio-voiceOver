"""Pydantic schemas and enums for KhmerDub Studio jobs, segments, voice profiles, prosody, and NLE timeline."""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, field_validator, model_validator

from backend.config import settings


class JobStage(str, Enum):
    QUEUED = "queued"
    EXTRACT_SEPARATE = "extract_separate"
    ASR_DIARIZE = "asr_diarize"
    TRANSLATE = "translate"
    WAITING_REVIEW = "waiting_review"
    TTS_CLONING = "tts_cloning"
    REMIX_RENDER = "remix_render"
    COMPLETED = "completed"
    FAILED = "failed"


class SourceLanguageEnum(str, Enum):
    AUTO = "auto"
    ZH = "zh"
    EN = "en"


class TranslationToneEnum(str, Enum):
    CONVERSATIONAL = "conversational"
    FORMAL = "formal"
    DRAMATIC = "dramatic"
    ENERGETIC = "energetic"


class TTSModeEnum(str, Enum):
    EDGE_TTS = "edge_tts"
    LOCAL_VOXCPM2 = "local_voxcpm2"
    CLOUD_CAMB = "cloud_camb"
    CLOUD_ELEVENLABS = "cloud_elevenlabs"


class EmotionEnum(str, Enum):
    NEUTRAL = "Neutral"
    HAPPY = "Happy"
    SERIOUS = "Serious"
    EXCITED = "Excited"
    SAD = "Sad"
    WHISPER = "Whisper"
    DRAMATIC = "Dramatic"


_EMOTION_LOOKUP: Dict[str, EmotionEnum] = {
    **{e.value.lower(): e for e in EmotionEnum},
    "angry": EmotionEnum.DRAMATIC,
    "furious": EmotionEnum.DRAMATIC,
    "rage": EmotionEnum.DRAMATIC,
    "fearful": EmotionEnum.SAD,
    "afraid": EmotionEnum.SAD,
    "scared": EmotionEnum.SAD,
    "anxious": EmotionEnum.SERIOUS,
    "tense": EmotionEnum.SERIOUS,
    "calm": EmotionEnum.NEUTRAL,
}


def normalize_emotion(value: Any) -> EmotionEnum:
    """Coerce any string/enum emotion label into a valid `EmotionEnum` (defaulting to `Neutral`)."""
    if isinstance(value, EmotionEnum):
        return value
    if value is None:
        return EmotionEnum.NEUTRAL
    key = str(value).strip().lower()
    return _EMOTION_LOOKUP.get(key, EmotionEnum.NEUTRAL)


def resolve_default_source_language() -> SourceLanguageEnum:
    raw = (settings.default_source_language or "").strip().lower()
    for member in SourceLanguageEnum:
        if member.value == raw:
            return member
    return SourceLanguageEnum.AUTO


def resolve_default_translation_tone() -> TranslationToneEnum:
    raw = (settings.default_translation_tone or "").strip().lower()
    for member in TranslationToneEnum:
        if member.value == raw:
            return member
    return TranslationToneEnum.CONVERSATIONAL


def resolve_default_tts_mode() -> TTSModeEnum:
    raw = (settings.default_tts_mode or "").strip().lower()
    for member in TTSModeEnum:
        if member.value == raw:
            return member
    return TTSModeEnum.EDGE_TTS


class VoicePresetInfo(BaseModel):
    id: str
    name: str
    km_name: str = ""
    gender: str = "neutral"
    category: str = "General"
    default_emotion: EmotionEnum = EmotionEnum.NEUTRAL
    description: str = ""
    duration_sec: float = 7.5
    preview_url: str = ""

    @field_validator("default_emotion", mode="before")
    @classmethod
    def _coerce_default_emotion(cls, v: Any) -> EmotionEnum:
        return normalize_emotion(v)


class CustomVoiceProfile(BaseModel):
    voice_id: str
    name: str
    audio_relpath: str
    duration_sec: float = 0.0
    created_at: str = ""
    prompt_text: str = ""
    cloned_voice_ids: Dict[str, str] = Field(default_factory=dict)


_VALID_GENDERS = {"male", "female"}
_VALID_AGE_GROUPS = {"child", "youth", "adult", "elder"}


def _coerce_optional_gender(value: Any) -> Optional[str]:
    if value is None:
        return None
    cleaned = str(value).strip().lower()
    if cleaned in {"m", "male", "man", "boy"}:
        return "male"
    if cleaned in {"f", "female", "woman", "girl"}:
        return "female"
    return None


def _coerce_optional_age_group(value: Any) -> Optional[str]:
    if value is None:
        return None
    cleaned = str(value).strip().lower()
    aliases = {
        "child": "child",
        "kid": "child",
        "youth": "youth",
        "young": "youth",
        "teen": "youth",
        "adult": "adult",
        "middle": "adult",
        "elder": "elder",
        "old": "elder",
        "senior": "elder",
    }
    return aliases.get(cleaned)


class SpeakerProfile(BaseModel):
    speaker_id: str
    label: str
    reference_audio_relpath: str
    reference_duration_sec: float = 0.0
    segment_count: int = 0
    total_speech_sec: float = 0.0
    default_voice_profile: str = "clone"
    cloned_voice_id: Optional[str] = None
    cloned_voice_ids: Dict[str, str] = Field(default_factory=dict)
    gender: Optional[str] = None
    age_group: Optional[str] = None

    @field_validator("gender", mode="before")
    @classmethod
    def _coerce_gender(cls, v: Any) -> Optional[str]:
        return _coerce_optional_gender(v)

    @field_validator("age_group", mode="before")
    @classmethod
    def _coerce_age_group(cls, v: Any) -> Optional[str]:
        return _coerce_optional_age_group(v)


class TranscriptSegment(BaseModel):
    id: int = 0
    start: float = Field(0.0, ge=0.0)
    end: float = Field(0.0, ge=0.0)
    orig_start: Optional[float] = None
    orig_end: Optional[float] = None
    trim_start_sec: float = Field(0.0, ge=0.0)
    trim_end_sec: float = Field(0.0, ge=0.0)
    fade_in_sec: float = Field(0.015, ge=0.0, le=2.0)
    fade_out_sec: float = Field(0.020, ge=0.0, le=2.0)
    speaker_id: str = "SPEAKER_00"
    source_lang: str = "zh"
    source_text: str = ""
    zh_text: str = ""
    km_text: str = ""
    voice_profile: str = "clone"
    emotion: EmotionEnum = EmotionEnum.NEUTRAL
    inferred_gender: Optional[str] = None
    inferred_age: Optional[str] = None
    suggested_character: Optional[str] = None
    pitch_semitones: float = Field(0.0, ge=-6.0, le=6.0)
    speed: float = Field(1.0, ge=0.80, le=1.30)
    expressiveness: float = Field(0.5, ge=0.0, le=1.0)
    gain_db: float = Field(0.0, ge=-12.0, le=12.0)
    est_km_duration: float = 0.0
    raw_tts_audio_relpath: Optional[str] = None
    tts_audio_relpath: Optional[str] = None
    tts_duration_sec: Optional[float] = None
    aligned_audio_relpath: Optional[str] = None
    applied_atempo: Optional[float] = None
    waveform_peaks: Optional[List[float]] = None

    @field_validator("inferred_gender", mode="before")
    @classmethod
    def _coerce_inferred_gender(cls, v: Any) -> Optional[str]:
        return _coerce_optional_gender(v)

    @field_validator("inferred_age", mode="before")
    @classmethod
    def _coerce_inferred_age(cls, v: Any) -> Optional[str]:
        return _coerce_optional_age_group(v)

    @field_validator("suggested_character", mode="before")
    @classmethod
    def _coerce_suggested_character(cls, v: Any) -> Optional[str]:
        if v is None:
            return None
        cleaned = str(v).strip()
        return cleaned if cleaned else None

    @field_validator("emotion", mode="before")
    @classmethod
    def _coerce_emotion(cls, v: Any) -> EmotionEnum:
        return normalize_emotion(v)

    @field_validator("source_lang", mode="before")
    @classmethod
    def _coerce_source_lang(cls, v: Any) -> str:
        if isinstance(v, SourceLanguageEnum):
            return v.value
        cleaned = str(v or "").strip().lower()
        return cleaned if cleaned else "zh"

    @model_validator(mode="after")
    def _sync_source_text_fields(self) -> "TranscriptSegment":
        if not self.source_text and self.zh_text:
            self.source_text = self.zh_text
        elif not self.zh_text and self.source_text:
            self.zh_text = self.source_text
        return self


class VideoCutRange(BaseModel):
    start: float = Field(0.0, ge=0.0)
    end: float = Field(0.0, ge=0.0)

    @model_validator(mode="after")
    def _normalize_order(self) -> "VideoCutRange":
        if self.end < self.start:
            self.start, self.end = self.end, self.start
        self.start = round(max(0.0, float(self.start)), 3)
        self.end = round(max(self.start, float(self.end)), 3)
        return self


class OverlayAudioClip(BaseModel):
    id: str
    name: str
    audio_relpath: str
    start: float = Field(0.0, ge=0.0)
    duration: float = Field(0.0, ge=0.0)
    trim_start: float = Field(0.0, ge=0.0)
    trim_end: Optional[float] = Field(default=None, ge=0.0)
    volume: float = Field(0.30, ge=0.0, le=2.0)
    fade_in: float = Field(0.25, ge=0.0)
    fade_out: float = Field(0.35, ge=0.0)
    muted: bool = False
    waveform_peaks: Optional[List[float]] = None


class OverlayAudioUpdateRequest(BaseModel):
    overlay_audio_clips: Optional[List[OverlayAudioClip]] = None
    clips: Optional[List[OverlayAudioClip]] = None

    def resolved_clips(self) -> List[OverlayAudioClip]:
        if self.overlay_audio_clips is not None:
            return self.overlay_audio_clips
        if self.clips is not None:
            return self.clips
        return []


class JobOptions(BaseModel):
    source_language: SourceLanguageEnum = Field(default_factory=resolve_default_source_language)
    detected_language: Optional[str] = None
    translation_tone: TranslationToneEnum = Field(default_factory=resolve_default_translation_tone)
    tts_mode: TTSModeEnum = Field(default_factory=resolve_default_tts_mode)
    burn_subtitles: bool = True
    pause_for_review: bool = True
    bgm_ducking: bool = True
    bgm_volume: float = Field(default_factory=lambda: settings.bgm_base_volume, ge=0.0, le=2.0)
    bgm_muted: bool = False
    vocals_volume: float = Field(default=1.0, ge=0.0, le=2.0)
    vocals_muted: bool = False
    preserve_nondub_vocals: bool = True
    remove_vocals_only: bool = False
    skip_stage2_asr: bool = False
    video_trim_start: float = Field(default=0.0, ge=0.0)
    video_trim_end: Optional[float] = Field(default=None, ge=0.0)
    video_cuts: List[VideoCutRange] = Field(default_factory=list)
    voice_bank_folder_id: Optional[str] = None


class JobState(BaseModel):
    job_id: str
    original_filename: str
    created_at: str
    updated_at: str
    stage: JobStage = JobStage.QUEUED
    progress_pct: float = Field(0.0, ge=0.0, le=100.0)
    status_message: str = ""
    error_detail: Optional[str] = None
    video_duration_sec: float = 0.0
    video_width: int = 0
    video_height: int = 0
    video_fps: float = 30.0
    options: JobOptions = Field(default_factory=JobOptions)
    speakers: List[SpeakerProfile] = Field(default_factory=list)
    custom_voices: List[CustomVoiceProfile] = Field(default_factory=list)
    segments: List[TranscriptSegment] = Field(default_factory=list)
    overlay_audio_clips: List[OverlayAudioClip] = Field(default_factory=list)
    output_video_relpath: Optional[str] = None
    artifacts: Dict[str, str] = Field(default_factory=dict)


class ScriptUpdateRequest(BaseModel):
    segments: List[TranscriptSegment]
    speaker_voice_overrides: Optional[Dict[str, str]] = None
    tts_mode: Optional[TTSModeEnum] = None
    translation_tone: Optional[TranslationToneEnum] = None
    burn_subtitles: Optional[bool] = None
    bgm_ducking: Optional[bool] = None
    bgm_volume: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    bgm_muted: Optional[bool] = None
    vocals_volume: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    vocals_muted: Optional[bool] = None
    preserve_nondub_vocals: Optional[bool] = None
    video_trim_start: Optional[float] = Field(default=None, ge=0.0)
    video_trim_end: Optional[float] = Field(default=None, ge=0.0)
    video_cuts: Optional[List[VideoCutRange]] = None
    voice_bank_folder_id: Optional[str] = None

    @field_validator("tts_mode", "translation_tone", mode="before")
    @classmethod
    def _empty_to_none(cls, v: Any) -> Any:
        if isinstance(v, str) and not v.strip():
            return None
        return v


class SingleClipRegenRequest(BaseModel):
    km_text: Optional[str] = None
    speaker_id: Optional[str] = None
    voice_profile: Optional[str] = None
    emotion: Optional[EmotionEnum] = None
    pitch_semitones: Optional[float] = Field(default=None, ge=-6.0, le=6.0)
    speed: Optional[float] = Field(default=None, ge=0.80, le=1.30)
    expressiveness: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    gain_db: Optional[float] = Field(default=None, ge=-12.0, le=12.0)
    fade_in_sec: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    fade_out_sec: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    start: Optional[float] = Field(default=None, ge=0.0)
    end: Optional[float] = Field(default=None, ge=0.0)
    apply_voice_to_speaker: bool = False
    tts_mode: Optional[TTSModeEnum] = None
    dsp_only_if_cached: bool = False
    voice_bank_folder_id: Optional[str] = None

    @field_validator("emotion", mode="before")
    @classmethod
    def _coerce_optional_emotion(cls, v: Any) -> Optional[EmotionEnum]:
        if v is None or (isinstance(v, str) and not v.strip()):
            return None
        return normalize_emotion(v)

    @field_validator("tts_mode", mode="before")
    @classmethod
    def _empty_tts_mode_to_none(cls, v: Any) -> Any:
        if isinstance(v, str) and not v.strip():
            return None
        return v


class FilmstripFrame(BaseModel):
    index: int
    filename: str
    time_sec: float
    span_sec: float
    url: str = ""


class TimelineDataResponse(BaseModel):
    job_id: str
    duration_sec: float = 0.0
    fps: float = 30.0
    filmstrip_frames: List[FilmstripFrame] = Field(default_factory=list)
    background_peaks: List[float] = Field(default_factory=list)
    vocals_peaks: List[float] = Field(default_factory=list)