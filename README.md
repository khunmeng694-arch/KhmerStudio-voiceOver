# KhmerDub Studio (`中文 / EN ⇄ ខ្មែរ`)

End-to-end web application that translates **Mandarin Chinese** and **English** videos (`.mp4`, `.mov`, `.m4v`, `.mkv`, `.webm`) into natural, conversational **Khmer** with **multi-style human-like voice cloning**, **realistic per-line prosody/intonation control (`លើកដាក់សំឡេងតាមជាក់ស្ដែង`)**, and an interactive **Video Editor (NLE) multi-track timeline**—while preserving the original background music and sound effects.

---

## Architecture & 5-Stage Pipeline

1. **Stage 1 — Audio Extraction, Filmstrip Thumbnails & Stem Separation (`backend/pipeline/audio_separation.py`)**
   - Probes input video metadata (`ffprobe`), extracts uncompressed stereo PCM audio (`ffmpeg`), and generates video thumbnail filmstrip frames (`filmstrip/thumb_XXX.jpg`) for Track 1 of the timeline editor.
   - Runs **Demucs** (`htdemucs`, `--two-stems=vocals`) in an isolated subprocess to separate `vocals.wav` (clean vocal stem) from `background.wav` (`no_vocals.wav` BGM + SFX), computes waveform envelopes (`timeline_meta.json`), and frees GPU VRAM immediately.

2. **Stage 2 — Bilingual ASR (Chinese & English), Diarization & Clean Reference Extraction (`backend/pipeline/asr_diarization.py`)**
   - Transcribes **Mandarin Chinese (`zh`)** and **English (`en`)** speech (`auto-detect` or manual language selection) with millisecond word-level timestamps via **`faster-whisper` (`large-v3`)** + VAD filtering.
   - Identifies multiple speakers via **`pyannote.audio`** (`pyannote/speaker-diarization-3.1` when `HF_TOKEN` is set) with an automatic built-in **MFCC + F0 + spectral cosine agglomerative speaker clusterer** fallback.
   - Ranks each speaker's isolated vocal segments by clean RMS energy and splices a **6–15 second 48kHz reference WAV** (`speakers/SPEAKER_XX_ref.wav`) with cosine crossfades and 70Hz rumble filtering.

3. **Stage 3 — Duration-Aware Chinese/English-to-Khmer Translation (`backend/pipeline/translator.py`)**
   - Translates dialogue from **Mandarin Chinese or English into natural spoken Khmer** in contextual batches using **Gemini (`gemini-2.5-flash`)** or any **OpenAI-compatible LLM** (OpenAI, DeepSeek, Qwen, local Ollama/vLLM).
   - Supports tone/register presets (`Conversational`, `Formal / Documentary`, `Dramatic / Movie`, `Energetic / Social Media`) and infers context-aware vocal delivery emotions per line.
   - Computes spoken Khmer syllable budgets using a Khmer orthographic cluster counter (`backend/utils/khmer_nlp.py` handling `ជើងអក្សរ` Coeng `\u17D2` subscripts) and runs an automatic tightening pass on lines exceeding `1.24x` of their timestamp slot.
   - Outputs editable `script_segments.json` (`[id, start, end, speaker_id, source_lang, source_text, km_text, voice_profile, emotion, pitch_semitones, speed, expressiveness, gain_db]`) and UTF-8 `subtitles_km.srt`, then pauses in **`WAITING_REVIEW`** for the **Interactive NLE Timeline Studio**.

4. **Stage 4 — Multi-Style Khmer Voice Selection & Expressive Voice Cloning (`backend/pipeline/tts_cloning.py`)**
   - **Flexible Voice Modes (selectable per speaker or per individual clip):**
     - **Original Speaker Clone:** Zero-shot clone using the auto-extracted `SPEAKER_XX_ref.wav`.
     - **Built-in Khmer Voice Presets:** Curated library of 7 Khmer voice styles (`Male Narrator`, `Female Narrator`, `Young Casual Male`, `Young Casual Female`, `News Anchor`, `Storyteller`, `Energetic Promo`) stored in `assets/voice_presets/` (you can also drop your own studio 48kHz `.wav` recordings over any preset file).
     - **Custom Reference Voice:** Upload any custom `.wav`/`.mp3`/`.m4a` voice sample directly in the Inspector to clone.
   - **Realistic Intonation & Prosody Control (`លើកដាក់សំឡេងតាមជាក់ស្ដែង`):**
     - **Emotion / Delivery Style:** `Neutral`, `Happy`, `Serious`, `Excited`, `Sad`, `Whisper`, `Dramatic` (passed via TTS style/prompt conditioning and studio EQ/dynamics shaping).
     - **Fine-Grained Acoustic Controls:** Per-clip **Pitch** (`-6` to `+6` semitones via formant-preserved `rubberband`), **Speaking Rate / Cadence** (`0.80x` to `1.30x`), **Expressiveness / Intonation Variance** (`0.0`–`1.0`), **Volume / Gain** (`-12dB` to `+12dB`), and **Fade In/Out** with instant single-clip regeneration & preview.
   - **Pluggable TTS Engines:**
     - **Option C (`edge_tts`, Default)**: Free Microsoft Edge neural Khmer TTS (`km-KH-PisethNeural` / `km-KH-SreymomNeural`) with automatic F0 gender matching, concurrent synthesis, no API key, and 0 VRAM.
     - **Option A (`local_voxcpm2`)**: Local GPU zero-shot Khmer voice cloning & voice design at **48kHz** via OpenBMB **`VoxCPM2`** (`openbmb/VoxCPM2`).
     - **Option B (`cloud_camb`)**: Cloud high-realism Khmer (`km-kh`) voice cloning via **CAMB.AI MARS8** (`camb-sdk` + REST stream fallback).
     - **Option B2 (`cloud_elevenlabs`)**: ElevenLabs Instant Voice Cloning + Multilingual v3 TTS.

5. **Stage 5 — Timeline-Accurate Alignment, Sidechain Ducking & Video Remixing (`backend/pipeline/remixing.py`)**
   - Respects exact user-adjusted clip positions (`start`, `end`), trim points, pitch/speed adjustments, track mute/volume, and fade-in/fade-out envelopes from the Timeline Editor.
   - Aligns each Khmer clip via FFmpeg `rubberband` / `atempo` (clamped to `[0.85x, 1.25x]`) without chipmunk artifacts, assembling a collision-free 48kHz stereo master vocal timeline.
   - Applies FFmpeg **`sidechaincompress`** to smoothly duck `background.wav` during Khmer speech while preserving full BGM/SFX dynamics during silence.
   - Optionally burns in **Khmer subtitles** using **`Noto Sans Khmer`** via **`libass`** (`shaping=complex` HarfBuzz Khmer vowel/subscript shaping).

---

## Multi-Track NLE Dubbing Studio (`frontend/`)

- **Top Workspace:**
  - **Left Panel — Script & Voice Inspector:** Selected clip's Source Text (`ZH`/`EN`), editable Khmer text with live Duration-Fit badge, **Voice Style selector** (Original Clone / Khmer Presets / Upload Custom Voice), **Emotion & Intonation sliders** (Emotion, Pitch, Speed, Expressiveness, Volume, Fades), and **"⟳ Regenerate Clip"** + **"▶ Audition Clip"**.
  - **Right Panel — Synchronized Video Monitor:** Frame-accurate timecode (`HH:MM:SS:FF`), transport controls (`Space` play/pause, `-1f`/`+1f` frame step), live Khmer CC subtitle overlay, and instant **A/B Audio Toggle** (`Original Audio` vs. `Khmer Dub`).
- **Bottom Workspace — Interactive Multi-Track Timeline (`frontend/timeline.js`):**
  - **Timecode Ruler & Red Playhead:** Draggable red playhead synced to the video monitor, zoom slider + Fit, and magnetic snap-to-grid (`🧲 Snap`).
  - **Track 1 — Video Filmstrip (`V1`):** Extracted visual frame thumbnails of the source video.
  - **Track 2 — Khmer Dubbed Voice Clips (`A1`):** Speaker color-coded blocks with real-time `<canvas>` **audio waveform rendering**, **horizontal drag** to adjust timing, **edge drag** to stretch/trim, **split at playhead** (`S`), Mute/Solo, and inline voice/emotion badges.
  - **Track 3 — Original BGM & SFX (`A2`):** Full-track waveform of `background.wav` with track Mute/Solo and Master Volume slider (`0%–150%`).
  - **Track 4 — Khmer Subtitles (`SUB`):** Synced Khmer subtitle blocks aligned to the audio clips.

---

## Project Structure

```text
Ai-translate/
├── .env.example                 # Template for API keys, model IDs, and DSP settings
├── Dockerfile                   # CUDA 12.8 + FFmpeg (libass/HarfBuzz/rubberband) + Noto Sans Khmer
├── docker-compose.yml           # One-command GPU container deployment
├── requirements.txt             # Python dependencies
├── run.sh                       # Local launcher script (Linux/macOS)
├── run.bat / run.ps1            # Local launcher scripts (Windows)
├── setup.bat / setup.ps1        # One-command environment setup (Windows)
├── README.md                    # Setup and operating instructions
├── assets/
│   └── voice_presets/           # Built-in Khmer reference voice presets (.wav + presets.json)
├── backend/
│   ├── __init__.py
│   ├── config.py                # Centralized .env configuration loader
│   ├── models.py                # Pydantic schemas for Jobs, Segments, VoiceProfiles, Prosody
│   ├── job_manager.py           # Asyncio background job queue, single-clip regen + WebSockets
│   ├── main.py                  # FastAPI REST endpoints (presets, timeline, clip regen, custom voices)
│   ├── utils/
│   │   ├── ffmpeg_utils.py      # Async FFmpeg/FFprobe, waveform peaks, filmstrip, pitch/tempo DSP
│   │   ├── khmer_nlp.py         # Khmer Coeng syllable cluster counter, SRT & ASS generators
│   │   └── logging_utils.py     # Structured logging
│   └── pipeline/
│       ├── orchestrator.py      # Phase 1 (Stages 1-3) -> NLE Timeline -> Phase 2 (Stages 4-5)
│       ├── audio_separation.py  # Stage 1: FFmpeg extraction, filmstrip + Demucs stem separation
│       ├── asr_diarization.py   # Stage 2: faster-whisper (ZH/EN) + diarization + 6-15s refs
│       ├── translator.py        # Stage 3: Duration-aware ZH/EN -> Khmer LLM adaptation
│       ├── tts_cloning.py       # Stage 4: Multi-voice & prosody-controlled Edge TTS/VoxCPM2/CAMB/ElevenLabs
│       └── remixing.py          # Stage 5: Timeline-accurate remixing, BGM ducking, libass burn-in
└── frontend/
    ├── index.html               # Multi-track NLE Dubbing Studio layout
    ├── styles.css               # Dark studio NLE theme with Noto Sans Khmer typography
    ├── timeline.js              # Interactive Canvas/DOM multi-track timeline, drag/trim, waveforms
    └── app.js                   # Upload, WebSocket, Voice/Prosody Inspector, synced A/B player
```

---

## Quick Start (Option 1: Docker with NVIDIA GPU)

```bash
cp .env.example .env
# Edit .env and add GEMINI_API_KEY or OPENAI_API_KEY (plus optional CAMB_API_KEY / ELEVENLABS_API_KEY / HF_TOKEN)

docker compose up --build
```
Open **[http://localhost:8000](http://localhost:8000)**.

---

## Quick Start (Option 2: Local Ubuntu / Linux Setup)

### 1. System Packages
```bash
sudo apt-get update
sudo apt-get install -y ffmpeg libass9 libharfbuzz0b librubberband2 fontconfig \
  fonts-noto-core fonts-noto-extra fonts-khmeros libsndfile1
sudo fc-cache -f -v
```
*(Or drop static `ffmpeg` and `ffprobe` builds into `./bin/`—detected automatically).*

### 2. Python Virtual Environment
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip setuptools wheel
pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

### 3. Launch Studio
```bash
cp .env.example .env
# Add GEMINI_API_KEY or OPENAI_API_KEY in .env
./run.sh
```
Open **[http://localhost:8000](http://localhost:8000)**.

---

## Quick Start (Option 3: Local Windows 10/11 Setup)

### 1. Prerequisites
- **Python 3.10 – 3.12** (recommended: Python 3.11 — PyTorch 2.8 / `av<16` / `voxcpm` require 3.10–3.12):
  ```powershell
  winget install --id Python.Python.3.11 -e
  ```
- **FFmpeg** (with `libass` & `rubberband`, e.g., Gyan full build) or place `ffmpeg.exe` + `ffprobe.exe` in `.\bin\`:
  ```powershell
  winget install Gyan.FFmpeg
  ```
- **Khmer Font** (optional for subtitle burn-in): Install **Noto Sans Khmer** into Windows Fonts (auto-discovered via DirectWrite when `KHMER_FONTS_DIR=` is blank).
- **Ollama** (optional, for 100% local Stage 3 translation): Install from [ollama.com/download](https://ollama.com/download) and run `ollama pull translategemma:4b` (or set `TRANSLATION_PROVIDER=gemini` and `GEMINI_API_KEY` in `.env`).

### 2. One-Command Setup
```powershell
.\setup.bat
```
*(Or `.\setup.ps1 -CpuOnly` if you don't have an NVIDIA GPU, or `.\setup.ps1 -Python "C:\Path\To\Python311\python.exe"` to choose a specific interpreter.)*

### 3. Launch Studio
```powershell
.\run.bat
```
*(Or `.\run.ps1` in PowerShell.)*
Open **[http://localhost:8000](http://localhost:8000)**.
