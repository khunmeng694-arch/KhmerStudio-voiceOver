/**
 * KhmerDub Studio (`中文 / EN ⇄ ខ្មែរ`) — NLE Studio Controller (`app.js`)
 *
 * Coordinates:
 * - Bilingual video upload (Auto / Mandarin Chinese / English) & tone presets
 * - Live WebSocket + HTTP polling progress telemetry
 * - Stage 3 .SRT Export & External .SRT Import into Multi-Track NLE Studio
 * - Left Panel: Script, Multi-Voice Selector (Edge Piseth/Sreymom / Clone / Khmer Presets / Custom Upload), Prosody Sliders & Single-Clip Regen
 * - Right Panel: Frame-accurate Synchronized Video Monitor with live Khmer Subtitle Overlay & A/B Audio Toggle
 * - Bottom Panel: Interactive Multi-Track NLE Timeline (`window.NLETimeline`) + Multi-Track Audio Preview
 */

(() => {
  "use strict";

  const STAGE_ORDER = [
    "extract_separate",
    "asr_diarize",
    "translate",
    "waiting_review",
    "tts_cloning",
    "remix_render",
    "completed",
  ];

  const ALLOWED_VIDEO_EXT = new Set([".mp4", ".mov", ".m4v", ".mkv", ".webm"]);
  const KHMER_COENG = "\u17d2";

  // Safe event listener helper (prevents null addEventListener crashes)
  function on(target, event, handler, options) {
    if (!target || typeof target.addEventListener !== "function") {
      return;
    }
    target.addEventListener(event, handler, options);
  }

  // Studio State
  let selectedFile = null;
  let currentJob = null;
  let workingSegments = [];
  let selectedSegId = null;
  let workingOverlayClips = [];
  let selectedOverlayId = null;
  let activeEditTrack = "a1";
  let voicePresets = [];
  let timelineCtrl = null;
  let timelineLoadedForJobId = "";
  let studioLoadedSignature = "";
  let previewLoadedKey = "";

  let activeWs = null;
  let wsPingTimer = null;
  let pollTimer = null;
  let syllablesPerSec = 4.5;
  let maxUploadSizeMb = 1024;
  let userSelectedSourceLang = false;

  // NLE Monitor & Track Mixer State
  let monitorHearingDub = true; // true = Khmer Dub Mix, false = Original Video Audio
  let showMonitorSubtitles = true;
  let vocalsMuted = false;
  let vocalsSolo = false;
  let vocalsVolume = 1.0;
  let overlayMuted = false;
  let overlaySolo = false;
  let bgmMuted = false;
  let bgmSolo = false;
  let bgmVolume = 0.92;
  let playbackRate = 1.0;
  let loopSelectedClip = false;
  let clipPreviewBounds = null;
  let videoTrimStart = 0;
  let videoTrimEnd = null;
  let videoCuts = [];

  let activePlayingClipSegId = null;
  let clipEndedForSegId = null;
  let currentClipBaseRate = 1.0;
  let activeClipLoadToken = 0;
  let clipCacheBuster = Date.now();
  let playheadRafId = null;
  let wasPlayingBeforeScrub = false;

  // Web Audio API Mixer (supports >100% track gain & per-clip dB gain smoothly)
  let audioCtx = null;
  let bgmGainNode = null;
  let clipGainNode = null;
  let webAudioReady = false;
  const overlayAudioPool = new Map();

  // Live Auto-Save State
  let liveSaveVersion = 0;
  let lastSavedVersion = 0;
  let liveSaveTimer = null;
  let liveSaveInFlight = false;
  let liveSavePromise = null;
  let isLocalSaving = false;

  // Overlay Audio Auto-Save State
  let overlaySaveVersion = 0;
  let overlaySavedVersion = 0;
  let overlaySaveTimer = null;
  let overlaySaveInFlight = false;
  let overlaySavePromise = null;

  // Side-by-Side Final MP4 Comparison State
  let abDrawerHearingDub = true;
  let abSyncActive = false;

  const $ = (id) => document.getElementById(id);

  const el = {
    healthBadges: $("healthBadges"),
    recentJobsSelect: $("recentJobsSelect"),
    newJobBtn: $("newJobBtn"),

    // Upload
    uploadSection: $("uploadSection"),
    uploadForm: $("uploadForm"),
    dropZone: $("dropZone"),
    videoFileInput: $("videoFileInput"),
    dropZoneEmpty: $("dropZoneEmpty"),
    dropZoneSelected: $("dropZoneSelected"),
    selectedFileName: $("selectedFileName"),
    selectedFileMeta: $("selectedFileMeta"),
    clearFileBtn: $("clearFileBtn"),
    sourceLangSelect: $("sourceLangSelect"),
    sourceLangGroup: $("sourceLangGroup"),
    sourceLangButtons: document.querySelectorAll("#sourceLangGroup .lang-seg-btn"),
    zhPromptBadge: $("zhPromptBadge"),
    sourceLangHint: $("sourceLangHint"),
    translationToneSelect: $("translationToneSelect"),
    modeCards: document.querySelectorAll(".mode-card"),
    optPauseReview: $("optPauseReview"),
    optBurnSubtitles: $("optBurnSubtitles"),
    optBgmDucking: $("optBgmDucking"),
    removeVocalsOnlyInput: $("removeVocalsOnlyInput"),
    skipStage2Input: $("skipStage2Input"),
    initialSrtInput: $("initialSrtInput"),
    startPipelineBtn: $("startPipelineBtn"),

    // Telemetry
    progressSection: $("progressSection"),
    jobTitleHeading: $("jobTitleHeading"),
    detectedLangBadge: $("detectedLangBadge"),
    skipStage2Btn: $("skipStage2Btn"),
    exportBarActions: $("exportBarActions"),
    toggleAbDrawerBtn: $("toggleAbDrawerBtn"),
    downloadMp4Btn: $("downloadMp4Btn"),
    downloadInstrumentalMp4Btn: $("downloadInstrumentalMp4Btn"),
    downloadInstrumentalWavBtn: $("downloadInstrumentalWavBtn"),
    downloadSrtBtn: $("downloadSrtBtn"),
    downloadJsonBtn: $("downloadJsonBtn"),
    wsStatusIndicator: $("wsStatusIndicator"),
    jobIdBadge: $("jobIdBadge"),
    stageSteps: document.querySelectorAll("#stageStepper .step"),
    progressFill: $("progressFill"),
    progressStatusText: $("progressStatusText"),
    progressPctText: $("progressPctText"),
    errorBanner: $("errorBanner"),
    errorDetailText: $("errorDetailText"),
    retryJobBtn: $("retryJobBtn"),

    // Side-by-side Master Comparison Drawer
    previewSection: $("previewSection"),
    previewHeading: $("previewHeading"),
    dubbedPlayerLabel: $("dubbedPlayerLabel"),
    syncPlayBtn: $("syncPlayBtn"),
    abAudioToggleBtn: $("abAudioToggleBtn"),
    closeAbDrawerBtn: $("closeAbDrawerBtn"),
    origAudioBadge: $("origAudioBadge"),
    dubAudioBadge: $("dubAudioBadge"),
    originalVideoPlayer: $("originalVideoPlayer"),
    dubbedVideoPlayer: $("dubbedVideoPlayer"),

    // NLE Studio Master Bar & Drawers
    nleStudioSection: $("nleStudioSection"),
    editorTtsMode: $("editorTtsMode") || $("studioTtsModeSelect"),
    editorBurnSubs: $("editorBurnSubs"),
    editorBgmDuck: $("editorBgmDuck"),
    toggleSpeakersDrawerBtn: $("toggleSpeakersDrawerBtn"),
    toggleScriptTableBtn: $("toggleScriptTableBtn"),
    speakersDrawer: $("speakersDrawer"),
    closeSpeakersDrawerBtn: $("closeSpeakersDrawerBtn"),
    speakerCardsContainer: $("speakerCardsContainer"),
    scriptTableDrawer: $("scriptTableDrawer"),
    closeScriptTableBtn: $("closeScriptTableBtn"),
    quickScriptTableWrap: $("quickScriptTableWrap"),
    editorSaveNotice: $("editorSaveNotice"),
    saveDraftBtn: $("saveDraftBtn"),
    editorSrtDownloadBtn: $("editorSrtDownloadBtn"),
    importSrtBtn: $("importSrtBtn"),
    importSrtFileInput: $("importSrtFileInput"),
    overlayAudioFileInput: $("overlayAudioFileInput"),
    addOverlayAudioBtn: $("addOverlayAudioBtn"),
    extractVideoAudioFileInput: $("extractVideoAudioFileInput"),
    extractVideoAudioBtn: $("extractVideoAudioBtn"),
    exportInstrumentalBtn: $("exportInstrumentalBtn"),
    studioAutoDetectFolderSelect: $("studioAutoDetectFolderSelect"),
    approveSynthesizeBtn: $("approveSynthesizeBtn"),
    remixOverlaySoundBtn: $("remixOverlaySoundBtn"),

    // A2: Music / Sound Overlay Inspector
    overlayAudioInspector: $("overlayAudioInspector"),
    splitOverlayAudioBtn: $("splitOverlayAudioBtn"),
    muteOverlayAudioBtn: $("muteOverlayAudioBtn"),
    overlayAuditionBtn: $("overlayAuditionBtn"),
    deleteOverlayAudioBtn: $("deleteOverlayAudioBtn"),
    overlayClipSelect: $("overlayClipSelect"),
    overlayClipDurBadge: $("overlayClipDurBadge"),
    overlayStartSlider: $("overlayStartSlider"),
    valOverlayStart: $("valOverlayStart"),
    overlayVolumeSlider: $("overlayVolumeSlider"),
    valOverlayVolume: $("valOverlayVolume"),
    overlayTrimStartSlider: $("overlayTrimStartSlider"),
    valOverlayTrimStart: $("valOverlayTrimStart"),
    overlayTrimEndSlider: $("overlayTrimEndSlider"),
    valOverlayTrimEnd: $("valOverlayTrimEnd"),
    overlayFadeInSlider: $("overlayFadeInSlider"),
    valOverlayFadeIn: $("valOverlayFadeIn"),
    overlayFadeOutSlider: $("overlayFadeOutSlider"),
    valOverlayFadeOut: $("valOverlayFadeOut"),
    overlaySlipSlider: $("overlaySlipSlider"),
    valOverlaySlip: $("valOverlaySlip"),

    // Left Panel: Script & Voice / Prosody Inspector
    prevSegBtn: $("prevSegBtn"),
    nextSegBtn: $("nextSegBtn"),
    inspectorSegSelect: $("inspectorSegSelect"),
    inspectorFitBadge: $("inspectorFitBadge"),
    inspStartInput: $("inspStartInput"),
    inspEndInput: $("inspEndInput"),
    inspSpeakerSelect: $("inspSpeakerSelect"),
    inspSourceLangBadge: $("inspSourceLangBadge"),
    inspSourceText: $("inspSourceText"),
    inspSyllableCount: $("inspSyllableCount"),
    inspKhmerTextarea: $("inspKhmerTextarea"),

    applyVoiceToSpeakerBtn: $("applyVoiceToSpeakerBtn"),
    applyVoiceToAllClipsBtn: $("applyVoiceToAllClipsBtn"),
    voiceTabs: document.querySelectorAll(".vtab"),
    vpanelClone: $("vpanelClone"),
    vpanelPreset: $("vpanelPreset"),
    vpanelCustom: $("vpanelCustom"),
    inspCloneSpeakerSelect: $("inspCloneSpeakerSelect"),
    auditionCloneBtn: $("auditionCloneBtn"),
    inspPresetSelect: $("inspPresetSelect"),
    auditionPresetBtn: $("auditionPresetBtn"),
    inspPresetDesc: $("inspPresetDesc"),
    inspCustomFolderSelect: $("inspCustomFolderSelect"),
    inspNewFolderBtn: $("inspNewFolderBtn"),
    inspDeleteFolderBtn: $("inspDeleteFolderBtn"),
    inspFolderVoiceFileInput: $("inspFolderVoiceFileInput"),
    customVoicesList: $("customVoicesList"),
    inspCustomVoiceSelect: $("inspCustomVoiceSelect"),
    auditionCustomBtn: $("auditionCustomBtn"),
    customVoiceFileInput: $("customVoiceFileInput"),
    uploadCustomVoiceBtn: $("uploadCustomVoiceBtn"),
    customVoiceUploadStatus: $("customVoiceUploadStatus"),

    resetProsodyBtn: $("resetProsodyBtn"),
    inspEmotionSelect: $("inspEmotionSelect"),
    sliderPitch: $("sliderPitch"),
    valPitch: $("valPitch"),
    sliderSpeed: $("sliderSpeed"),
    valSpeed: $("valSpeed"),
    sliderExpress: $("sliderExpress"),
    valExpress: $("valExpress"),
    sliderGain: $("sliderGain"),
    valGain: $("valGain"),
    inspFadeIn: $("inspFadeIn"),
    inspFadeOut: $("inspFadeOut"),
    regenerateClipBtn: $("regenerateClipBtn"),
    previewClipBtn: $("previewClipBtn"),

    // Right Panel: Synchronized Video Monitor
    monitorResBadge: $("monitorResBadge"),
    monitorModeOrigBtn: $("monitorModeOrigBtn"),
    monitorModeDubBtn: $("monitorModeDubBtn"),
    nleVideoMonitor: $("nleVideoMonitor"),
    monitorSubtitleOverlay: $("monitorSubtitleOverlay"),
    transportStartBtn: $("transportStartBtn"),
    transportSkipBackBtn: $("transportSkipBackBtn"),
    transportPlayBtn: $("transportPlayBtn"),
    transportSkipFwdBtn: $("transportSkipFwdBtn"),
    transportEndBtn: $("transportEndBtn"),
    transportPlayClipBtn: $("transportPlayClipBtn"),
    transportLoopClipBtn: $("transportLoopClipBtn"),
    monitorTimecodeCur: $("monitorTimecodeCur"),
    monitorTimecodeTotal: $("monitorTimecodeTotal"),
    monitorSpeedSelect: $("monitorSpeedSelect"),

    // Bottom Panel: Timeline Controls & Track Headers
    tlVoiceFolderSelect: $("tlVoiceFolderSelect"),
    tlNewFolderBtn: $("tlNewFolderBtn"),
    tlDeleteFolderBtn: $("tlDeleteFolderBtn"),
    tlSaveCharBtn: $("tlSaveCharBtn"),
    bankVoiceFileInput: $("bankVoiceFileInput"),
    tlUploadBankVoiceBtn: $("tlUploadBankVoiceBtn"),
    tlBankSelect: $("tlBankSelect"),
    tlUseBankAllClipsBtn: $("tlUseBankAllClipsBtn"),
    tlSplitBtn: $("tlSplitBtn"),
    tlDeleteClipBtn: $("tlDeleteClipBtn"),
    tlResetClipBtn: $("tlResetClipBtn"),
    tlSetInBtn: $("tlSetInBtn"),
    tlSetOutBtn: $("tlSetOutBtn"),
    tlAddCutBtn: $("tlAddCutBtn"),
    tlResetVideoBtn: $("tlResetVideoBtn"),
    tlSnapToggleBtn: $("tlSnapToggleBtn"),
    v1EditStatusBadge: $("v1EditStatusBadge"),
    v1DurationLabel: $("v1DurationLabel"),
    tlZoomOutBtn: $("tlZoomOutBtn"),
    tlZoomSlider: $("tlZoomSlider"),
    tlZoomInBtn: $("tlZoomInBtn"),
    tlZoomFitBtn: $("tlZoomFitBtn"),
    vocalsMuteBtn: $("vocalsMuteBtn"),
    vocalsSoloBtn: $("vocalsSoloBtn"),
    vocalsVolLabel: $("vocalsVolLabel"),
    vocalsVolSlider: $("vocalsVolSlider"),
    tlSplitOverlayAudioBtn: $("tlSplitOverlayAudioBtn"),
    tlAddOverlayAudioBtn: $("tlAddOverlayAudioBtn"),
    overlayMuteBtn: $("overlayMuteBtn"),
    overlaySoloBtn: $("overlaySoloBtn"),
    overlayTrackMeta: $("overlayTrackMeta"),
    bgmMuteBtn: $("bgmMuteBtn"),
    bgmSoloBtn: $("bgmSoloBtn"),
    bgmVolLabel: $("bgmVolLabel"),
    bgmVolSlider: $("bgmVolSlider"),
    subOverlayToggleBtn: $("subOverlayToggleBtn"),

    timelineViewport: $("timelineViewport"),
    timelineStage: $("timelineStage"),
    timelineRulerRow: $("timelineRulerRow"),
    timelineRulerCanvas: $("timelineRulerCanvas"),
    tlFilmstripLane: $("tlFilmstripLane"),
    tlVoiceClipsLane: $("tlVoiceClipsLane"),
    tlOverlayAudioLane: $("tlOverlayAudioLane"),
    tlBgmWaveformCanvas: $("tlBgmWaveformCanvas"),
    tlSubtitlesLane: $("tlSubtitlesLane"),
    timelinePlayhead: $("timelinePlayhead"),

    // Hidden Audio Players
    auditionAudioPlayer: $("auditionAudioPlayer"),
    nleBgmAudio: $("nleBgmAudio"),
    nleClipAudio: $("nleClipAudio"),
    overlayAudioHost: $("overlayAudioHost"),
  };

  // ================= KHMER SYLLABLE & DURATION ESTIMATOR =================
  function countKhmerSyllables(kmText) {
    if (!kmText || !kmText.trim()) return 0;
    const cleaned = kmText.trim();
    let clusters = 0;
    let prev = "";
    for (const ch of cleaned) {
      const code = ch.codePointAt(0);
      const isBase = code >= 0x1780 && code <= 0x17a2;
      const isIndep = code >= 0x17a3 && code <= 0x17b3;
      if (isBase) {
        if (prev !== KHMER_COENG) clusters += 1;
      } else if (isIndep) {
        clusters += 1;
      }
      prev = ch;
    }
    const kmSyl = Math.round(clusters * 0.68);
    const loans = cleaned.match(/[A-Za-z0-9]+/g) || [];
    const loanSyl = loans.reduce((acc, tok) => acc + Math.max(1, Math.floor(tok.length / 3)), 0);
    let total = kmSyl + loanSyl;
    if (total === 0) {
      const cjk = cleaned.match(/[\u4e00-\u9fff]/g) || [];
      total = Math.max(1, cjk.length);
    }
    return total;
  }

  function estimateKhmerDurationSec(kmText, speed = 1.0) {
    if (!kmText || !kmText.trim()) return 0;
    const total = countKhmerSyllables(kmText);
    const pauses = (kmText.trim().match(/[។៕,?!;]+|\s{2,}/g) || []).length;
    const raw = total / Math.max(2.0, syllablesPerSec) + pauses * 0.12;
    return raw / Math.max(0.8, Math.min(1.3, Number(speed) || 1.0));
  }

  function formatShortTime(sec) {
    const msTotal = Math.max(0, Math.round((Number(sec) || 0) * 1000));
    const mins = Math.floor(msTotal / 60000);
    const secs = Math.floor((msTotal % 60000) / 1000);
    const tenths = Math.floor((msTotal % 1000) / 100);
    return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}.${tenths}`;
  }

  function formatBytes(bytes) {
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function showNotice(msg) {
    if (!el.editorSaveNotice) return;
    el.editorSaveNotice.textContent = msg;
    setTimeout(() => {
      if (el.editorSaveNotice && el.editorSaveNotice.textContent === msg) {
        el.editorSaveNotice.textContent = "";
      }
    }, 3500);
  }

  // ================= INIT TIMELINE INSTANCE =================
  function initTimeline() {
    if (typeof window.NLETimeline !== "function") {
      console.warn("window.NLETimeline is not available yet.");
      return;
    }
    timelineCtrl = new window.NLETimeline({
      viewport: el.timelineViewport,
      stage: el.timelineStage,
      rulerCanvas: el.timelineRulerCanvas,
      rulerRow: el.timelineRulerRow,
      filmstripLane: el.tlFilmstripLane,
      voiceClipsLane: el.tlVoiceClipsLane,
      overlayAudioLane: el.tlOverlayAudioLane,
      bgmCanvas: el.tlBgmWaveformCanvas,
      subtitlesLane: el.tlSubtitlesLane,
      playheadEl: el.timelinePlayhead,
      getVoiceBadgeLabel: (seg) => getVoiceBadgeLabel(seg),
      onSelectSegment: (segId) => {
        selectSegment(segId, false);
      },
      onSelectOverlayClip: (clipId) => {
        selectOverlayClip(clipId, false);
      },
      onOverlayClipChanged: (clip, isFinal) => {
        if (clip.id === selectedOverlayId) {
          syncOverlayInspectorFromClip(clip);
        }
        updateOverlayTrackMeta();
        if (el.nleVideoMonitor) {
          syncOverlayAudioAtTime(el.nleVideoMonitor.currentTime || 0, !el.nleVideoMonitor.paused);
        }
        if (isFinal) {
          refreshOverlayClipSelectOptions();
          scheduleOverlaySave(220);
        }
      },
      onSegmentTimingChanged: (seg, isFinal) => {
        if (seg.id === selectedSegId) {
          if (el.inspStartInput) el.inspStartInput.value = Number(seg.start).toFixed(2);
          if (el.inspEndInput) el.inspEndInput.value = Number(seg.end).toFixed(2);
          refreshInspectorDurationFit();
          syncLoopClipVisual();
        }
        updateMonitorSubtitleOverlay(el.nleVideoMonitor?.currentTime || 0);
        if (isFinal) {
          refreshSegmentJumpDropdown();
          refreshQuickScriptTable();
          scheduleLiveSave(220);
        }
      },
      onSegmentsSplit: (newSegments, newSegId) => {
        workingSegments = newSegments;
        refreshSegmentJumpDropdown();
        refreshQuickScriptTable();
        selectSegment(newSegId, false);
        updateMonitorSubtitleOverlay(el.nleVideoMonitor?.currentTime || 0);
        showNotice("✂ Clip split into 2 segments");
        scheduleLiveSave(200);
      },
      onSegmentDeleted: (newSegments, nextSegId) => {
        workingSegments = newSegments;
        refreshSegmentJumpDropdown();
        refreshQuickScriptTable();
        if (nextSegId !== null) {
          selectSegment(nextSegId, false);
        }
        updateMonitorSubtitleOverlay(el.nleVideoMonitor?.currentTime || 0);
        showNotice("🗑 Clip removed from timeline");
        scheduleLiveSave(200);
      },
      onVideoEditsChanged: (edits, isFinal) => {
        videoTrimStart = edits.video_trim_start || 0;
        videoTrimEnd = edits.video_trim_end;
        videoCuts = edits.video_cuts || [];
        updateVideoEditBadges();
        if (isFinal) {
          scheduleLiveSave(240);
        }
      },
      onScrubStart: () => {
        wasPlayingBeforeScrub = Boolean(el.nleVideoMonitor && !el.nleVideoMonitor.paused);
        if (wasPlayingBeforeScrub) {
          el.nleVideoMonitor.pause();
        }
      },
      onScrubEnd: (sec) => {
        seekMonitor(sec);
        if (wasPlayingBeforeScrub) {
          wasPlayingBeforeScrub = false;
          playMonitorFromCurrent();
        }
      },
      onSeek: (sec) => {
        seekMonitor(sec);
      },
      onZoomChanged: (px) => {
        if (el.tlZoomSlider) el.tlZoomSlider.value = String(px);
      },
    });
  }

  // ================= BOOT: HEALTH, PRESETS & RECENT JOBS =================
  async function loadSystemHealth() {
    try {
      const res = await fetch("/api/health");
      if (!res.ok) {
        console.error("/api/health failed:", res.status);
        if (el.healthBadges) {
          el.healthBadges.innerHTML = `<span class="pill pill-warn">API Error (${res.status})</span>`;
        }
        return;
      }
      const data = await res.json();
      if (data.khmer_syllables_per_sec) syllablesPerSec = data.khmer_syllables_per_sec;
      if (data.max_upload_size_mb) maxUploadSizeMb = data.max_upload_size_mb;
      if (data.default_tts_mode) applySelectedModeCard(data.default_tts_mode);
      if (data.default_source_language && el.sourceLangSelect && !userSelectedSourceLang) {
        applySelectedSourceLanguage(data.default_source_language, false);
      }
      if (data.default_translation_tone && el.translationToneSelect) {
        el.translationToneSelect.value = data.default_translation_tone;
      }

      const badges = [];
      badges.push(
        `<span class="pill ${data.ffmpeg_installed ? "pill-ok" : "pill-warn"}">FFmpeg${
          data.rubberband_installed ? "+Rubberband" : ""
        }</span>`
      );
      badges.push(
        `<span class="pill ${data.cuda_available ? "pill-ok" : "pill-neutral"}">${
          data.cuda_available ? `GPU: ${escapeHtml(data.gpu_name || "CUDA")}` : "CPU / Cloud"
        }</span>`
      );
      const stage3Label = data.llm_status_label || "External SRT Translation";
      badges.push(
        `<span class="pill pill-ok">${escapeHtml(stage3Label)}</span>`
      );
      if (data.default_tts_mode === "local_voxcpm2" && data.engines_installed?.voxcpm2) {
        badges.push(`<span class="pill pill-ok">TTS: Local GPU • VoxCPM2</span>`);
      } else if (data.engines_installed?.edge_tts) {
        badges.push(`<span class="pill pill-ok">TTS: Edge Neural</span>`);
      }
      if (data.voice_presets_count) {
        badges.push(`<span class="pill pill-accent">${data.voice_presets_count} Khmer Voices</span>`);
      }
      if (el.healthBadges) el.healthBadges.innerHTML = badges.join("");
    } catch (err) {
      console.error("loadSystemHealth error:", err);
      if (el.healthBadges) {
        el.healthBadges.innerHTML = `<span class="pill pill-warn">Backend Offline</span>`;
      }
    }
  }

  async function loadBuiltinVoicePresets() {
    try {
      const res = await fetch("/api/voice-presets");
      if (!res.ok) return;
      voicePresets = await res.json();
      populatePresetDropdown();
    } catch (err) {
      console.error("loadBuiltinVoicePresets error:", err);
    }
  }

  function populatePresetDropdown() {
    if (!el.inspPresetSelect) return;
    if (!voicePresets.length) {
      el.inspPresetSelect.innerHTML = `<option value="">No presets found</option>`;
      return;
    }
    el.inspPresetSelect.innerHTML = voicePresets
      .map(
        (p) =>
          `<option value="preset:${escapeHtml(p.id)}">${escapeHtml(p.name)} — ${escapeHtml(
            p.km_name || p.category
          )}</option>`
      )
      .join("");
    updatePresetDescription();
  }

  function updatePresetDescription() {
    if (!el.inspPresetSelect || !el.inspPresetDesc) return;
    const val = el.inspPresetSelect.value || "";
    const pid = val.startsWith("preset:") ? val.slice(7) : "";
    const found = voicePresets.find((p) => p.id === pid);
    el.inspPresetDesc.textContent = found
      ? `${found.description} (${found.gender} • Default: ${found.default_emotion})`
      : "";
  }

  async function refreshRecentJobsList() {
    if (!el.recentJobsSelect) return;
    try {
      const res = await fetch("/api/jobs");
      if (!res.ok) {
        console.error("/api/jobs failed:", res.status);
        return;
      }
      const jobs = await res.json();
      const currentVal = currentJob ? currentJob.job_id : "";
      const opts = [`<option value="">Recent Projects (${jobs.length})...</option>`];
      for (const j of jobs) {
        const sel = j.job_id === currentVal ? "selected" : "";
        opts.push(
          `<option value="${escapeHtml(j.job_id)}" ${sel}>[${escapeHtml(j.stage)}] ${escapeHtml(
            j.original_filename
          )} (${escapeHtml(j.job_id.slice(0, 6))})</option>`
        );
      }
      el.recentJobsSelect.innerHTML = opts.join("");
    } catch (err) {
      console.error("refreshRecentJobsList error:", err);
    }
  }

  function applySelectedSourceLanguage(langValue, fromUser = false) {
    const raw = String(langValue || "").trim().toLowerCase();
    const normalized = raw === "auto" || raw === "zh" || raw === "en" ? raw : "zh";
    if (fromUser) userSelectedSourceLang = true;
    if (el.sourceLangSelect) {
      el.sourceLangSelect.value = normalized;
    }
    el.sourceLangButtons.forEach((btn) => {
      const isSelected = (btn.dataset.lang || btn.value) === normalized;
      btn.classList.toggle("active", isSelected);
      btn.setAttribute("aria-checked", isSelected ? "true" : "false");
    });
    if (el.zhPromptBadge) {
      const isZh = normalized === "zh";
      el.zhPromptBadge.classList.toggle("hidden", !isZh);
      el.zhPromptBadge.classList.toggle("active", isZh);
    }
    if (el.sourceLangHint) {
      if (normalized === "auto") {
        el.sourceLangHint.textContent =
          "Auto-detects Mandarin / English • Chinese punctuation prompt auto-enabled when Mandarin is detected";
        el.sourceLangHint.classList.remove("hidden");
      } else if (normalized === "en") {
        el.sourceLangHint.textContent = "Forced English ASR transcription mode";
        el.sourceLangHint.classList.remove("hidden");
      } else {
        el.sourceLangHint.textContent = "";
        el.sourceLangHint.classList.add("hidden");
      }
    }
  }

  function applySelectedModeCard(modeValue) {
    const card = Array.from(el.modeCards).find((c) => c.dataset.mode === modeValue);
    if (!card) return;
    el.modeCards.forEach((c) => c.classList.remove("selected"));
    card.classList.add("selected");
    const radio = card.querySelector('input[type="radio"]');
    if (radio) radio.checked = true;
  }

  // ================= UPLOAD & JOB SUBMISSION =================
  function setSelectedVideoFile(file) {
    if (!file) {
      selectedFile = null;
      if (el.videoFileInput) el.videoFileInput.value = "";
      el.dropZoneEmpty?.classList.remove("hidden");
      el.dropZoneSelected?.classList.add("hidden");
      if (el.startPipelineBtn) el.startPipelineBtn.disabled = true;
      return;
    }
    const dotIdx = file.name.lastIndexOf(".");
    const ext = dotIdx >= 0 ? file.name.slice(dotIdx).toLowerCase() : "";
    if (!ALLOWED_VIDEO_EXT.has(ext)) {
      alert(`Unsupported format "${ext}". Select an .mp4, .mov, .m4v, .mkv, or .webm video.`);
      return;
    }
    if (file.size === 0) {
      alert("Selected video file is empty (0 bytes).");
      return;
    }
    if (file.size > maxUploadSizeMb * 1024 * 1024) {
      alert(`File exceeds ${maxUploadSizeMb} MB upload limit.`);
      return;
    }
    selectedFile = file;
    if (el.selectedFileName) el.selectedFileName.textContent = file.name;
    if (el.selectedFileMeta) {
      el.selectedFileMeta.textContent = `${formatBytes(file.size)} • Ready for KhmerDub NLE Pipeline`;
    }
    el.dropZoneEmpty?.classList.add("hidden");
    el.dropZoneSelected?.classList.remove("hidden");
    if (el.startPipelineBtn) el.startPipelineBtn.disabled = false;
  }

  on(el.dropZone, "click", (e) => {
    if (e.target === el.clearFileBtn) return;
    el.videoFileInput?.click();
  });

  on(el.dropZone, "keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      el.videoFileInput?.click();
    }
  });

  on(el.videoFileInput, "change", () => {
    if (el.videoFileInput?.files?.[0]) setSelectedVideoFile(el.videoFileInput.files[0]);
  });

  on(el.clearFileBtn, "click", (e) => {
    e.stopPropagation();
    setSelectedVideoFile(null);
  });

  ["dragenter", "dragover"].forEach((evt) =>
    on(el.dropZone, evt, (e) => {
      e.preventDefault();
      el.dropZone.classList.add("drag-over");
    })
  );
  ["dragleave", "drop"].forEach((evt) =>
    on(el.dropZone, evt, (e) => {
      e.preventDefault();
      el.dropZone.classList.remove("drag-over");
    })
  );
  on(el.dropZone, "drop", (e) => {
    if (e.dataTransfer?.files?.[0]) setSelectedVideoFile(e.dataTransfer.files[0]);
  });

  el.sourceLangButtons.forEach((btn, idx) => {
    on(btn, "click", (e) => {
      e.preventDefault();
      applySelectedSourceLanguage(btn.dataset.lang || btn.value, true);
    });
    on(btn, "keydown", (e) => {
      if (e.key === "ArrowRight" || e.key === "ArrowDown") {
        e.preventDefault();
        const next = el.sourceLangButtons[(idx + 1) % el.sourceLangButtons.length];
        if (next) {
          next.focus();
          applySelectedSourceLanguage(next.dataset.lang || next.value, true);
        }
      } else if (e.key === "ArrowLeft" || e.key === "ArrowUp") {
        e.preventDefault();
        const prev =
          el.sourceLangButtons[(idx - 1 + el.sourceLangButtons.length) % el.sourceLangButtons.length];
        if (prev) {
          prev.focus();
          applySelectedSourceLanguage(prev.dataset.lang || prev.value, true);
        }
      }
    });
  });
  applySelectedSourceLanguage(el.sourceLangSelect?.value || "zh", false);

  el.modeCards.forEach((card) => {
    on(card, "click", () => applySelectedModeCard(card.dataset.mode));
  });

  function syncUploadModeUi() {
    const instOnly = Boolean(el.removeVocalsOnlyInput?.checked);
    const skipStage2 = !instOnly && Boolean(el.skipStage2Input?.checked);
    [el.optPauseReview, el.optBurnSubtitles, el.optBgmDucking, el.skipStage2Input, el.initialSrtInput].forEach((cb) => {
      const row = cb?.closest(".toggle-row");
      if (row) row.classList.toggle("toggle-row-dimmed", instOnly);
    });
    if (el.startPipelineBtn) {
      if (instOnly) {
        el.startPipelineBtn.textContent = "🎵 Remove Vocals Only (Keep BGM/SFX)";
      } else if (skipStage2) {
        el.startPipelineBtn.textContent = "⏭ Stage 1 Vocal Removal → Stage 3–5 Dubbing";
      } else {
        el.startPipelineBtn.textContent = "🚀 Start 5-Stage Khmer Dubbing Pipeline";
      }
    }
  }

  on(el.removeVocalsOnlyInput, "change", () => {
    if (el.removeVocalsOnlyInput?.checked && el.skipStage2Input) {
      el.skipStage2Input.checked = false;
    }
    syncUploadModeUi();
  });
  on(el.skipStage2Input, "change", () => {
    if (el.skipStage2Input?.checked && el.removeVocalsOnlyInput) {
      el.removeVocalsOnlyInput.checked = false;
    }
    syncUploadModeUi();
  });
  on(el.initialSrtInput, "change", () => {
    const hasFile = Boolean(el.initialSrtInput?.files?.[0]);
    if (hasFile) {
      if (el.skipStage2Input) el.skipStage2Input.checked = true;
      if (el.removeVocalsOnlyInput) el.removeVocalsOnlyInput.checked = false;
    }
    syncUploadModeUi();
  });
  syncUploadModeUi();

  on(el.uploadForm, "submit", async (e) => {
    e.preventDefault();
    if (!selectedFile) return;

    const selectedMode =
      document.querySelector('input[name="tts_mode"]:checked')?.value || "edge_tts";
    const removeVocalsOnly = Boolean(el.removeVocalsOnlyInput?.checked);
    const initialSrtFile = el.initialSrtInput?.files?.[0] || null;
    const skipStage2Asr =
      !removeVocalsOnly && (Boolean(el.skipStage2Input?.checked) || Boolean(initialSrtFile));

    const formData = new FormData();
    formData.append("video", selectedFile);
    formData.append("source_language", el.sourceLangSelect?.value || "zh");
    formData.append("translation_tone", el.translationToneSelect?.value || "conversational");
    formData.append("tts_mode", selectedMode);
    formData.append("pause_for_review", String(Boolean(el.optPauseReview?.checked)));
    formData.append("burn_subtitles", String(Boolean(el.optBurnSubtitles?.checked)));
    formData.append("bgm_ducking", String(Boolean(el.optBgmDucking?.checked)));
    formData.append("remove_vocals_only", String(removeVocalsOnly));
    formData.append("skip_stage2_asr", String(skipStage2Asr));
    if (!removeVocalsOnly && initialSrtFile) {
      formData.append("srt_file", initialSrtFile);
    }

    if (el.startPipelineBtn) {
      el.startPipelineBtn.disabled = true;
      el.startPipelineBtn.textContent = "Uploading Source Video...";
    }

    try {
      const res = await fetch("/api/jobs", { method: "POST", body: formData });
      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: res.statusText }));
        throw new Error(err.detail || "Upload failed");
      }
      const job = await res.json();
      resetProjectViewCaches();
      activateJobTracking(job);
      refreshRecentJobsList();
    } catch (err) {
      alert(`Failed to start dubbing project: ${err.message}`);
    } finally {
      if (el.startPipelineBtn) {
        el.startPipelineBtn.disabled = !selectedFile;
      }
      syncUploadModeUi();
    }
  });

  function resetProjectViewCaches() {
    if (liveSaveTimer) {
      clearTimeout(liveSaveTimer);
      liveSaveTimer = null;
    }
    if (overlaySaveTimer) {
      clearTimeout(overlaySaveTimer);
      overlaySaveTimer = null;
    }
    lastSavedVersion = liveSaveVersion;
    overlaySavedVersion = overlaySaveVersion;
    timelineLoadedForJobId = "";
    studioLoadedSignature = "";
    previewLoadedKey = "";
    workingSegments = [];
    selectedSegId = null;
    workingOverlayClips = [];
    selectedOverlayId = null;
    overlayMuted = false;
    overlaySolo = false;
    clearOverlayAudioPool();
    clipPreviewBounds = null;
    loopSelectedClip = false;
    videoTrimStart = 0;
    videoTrimEnd = null;
    videoCuts = [];
    el.transportLoopClipBtn?.classList.remove("active");
  }

  on(el.recentJobsSelect, "change", async () => {
    const jobId = el.recentJobsSelect?.value;
    if (!jobId) return;
    const res = await fetch(`/api/jobs/${encodeURIComponent(jobId)}`);
    if (res.ok) {
      const job = await res.json();
      resetProjectViewCaches();
      activateJobTracking(job);
    }
  });

  on(el.retryJobBtn, "click", async () => {
    if (!currentJob) return;
    el.retryJobBtn.disabled = true;
    try {
      const res = await fetch(`/api/jobs/${encodeURIComponent(currentJob.job_id)}/retry`, {
        method: "POST",
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: res.statusText }));
        throw new Error(err.detail || "Retry failed");
      }
      const job = await res.json();
      resetProjectViewCaches();
      activateJobTracking(job);
      refreshRecentJobsList();
    } catch (err) {
      alert(`Could not retry job: ${err.message}`);
    } finally {
      el.retryJobBtn.disabled = false;
    }
  });

  on(el.skipStage2Btn, "click", async () => {
    if (!currentJob) return;
    const origText = el.skipStage2Btn.textContent || "⏭ Skip Stage 2 → Stage 3";
    el.skipStage2Btn.disabled = true;
    el.skipStage2Btn.textContent = "Skipping Stage 2...";
    try {
      const res = await fetch(`/api/jobs/${encodeURIComponent(currentJob.job_id)}/skip-stage2`, {
        method: "POST",
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: res.statusText }));
        throw new Error(err.detail || "Failed to skip Stage 2");
      }
      const updatedJob = await res.json();
      studioLoadedSignature = "";
      renderJobState(updatedJob);
      refreshRecentJobsList();
      showNotice("✓ Stage 2 skipped — click ⬆ Import .SRT to load subtitles for Stage 4 & 5");
    } catch (err) {
      alert(`Could not skip Stage 2: ${err.message}`);
    } finally {
      el.skipStage2Btn.disabled = false;
      el.skipStage2Btn.textContent = origText;
    }
  });

  on(el.newJobBtn, "click", () => {
    teardownTracking();
    currentJob = null;
    resetProjectViewCaches();
    el.uploadSection?.classList.remove("hidden");
    el.progressSection?.classList.add("hidden");
    el.nleStudioSection?.classList.add("hidden");
    el.previewSection?.classList.add("hidden");
    if (el.recentJobsSelect) el.recentJobsSelect.value = "";
    if (el.removeVocalsOnlyInput) el.removeVocalsOnlyInput.checked = false;
    if (el.skipStage2Input) el.skipStage2Input.checked = false;
    if (el.initialSrtInput) el.initialSrtInput.value = "";
    syncUploadModeUi();
    setSelectedVideoFile(null);
  });

  // ================= WEBSOCKET & POLLING =================
  function stopMonitorRaf() {
    if (playheadRafId !== null) {
      cancelAnimationFrame(playheadRafId);
      playheadRafId = null;
    }
  }

  function stopAllAudioAndVideo() {
    stopMonitorRaf();
    abSyncActive = false;
    clipPreviewBounds = null;
    activePlayingClipSegId = null;
    clipEndedForSegId = null;
    activeClipLoadToken += 1;
    [
      el.nleVideoMonitor,
      el.nleBgmAudio,
      el.nleClipAudio,
      el.auditionAudioPlayer,
      el.originalVideoPlayer,
      el.dubbedVideoPlayer,
    ].forEach((m) => {
      if (m && !m.paused) {
        try {
          m.pause();
        } catch (_) {}
      }
    });
    pauseAllOverlayAudio();
    if (el.transportPlayBtn) el.transportPlayBtn.textContent = "▶ Play";
  }

  function teardownTracking() {
    stopAllAudioAndVideo();
    if (wsPingTimer) {
      clearInterval(wsPingTimer);
      wsPingTimer = null;
    }
    if (activeWs) {
      try {
        activeWs.close();
      } catch (_) {}
      activeWs = null;
    }
    if (pollTimer) {
      clearInterval(pollTimer);
      pollTimer = null;
    }
  }

  function activateJobTracking(job) {
    teardownTracking();
    renderJobState(job);

    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    const wsUrl = `${proto}//${window.location.host}/ws/jobs/${encodeURIComponent(job.job_id)}`;
    try {
      activeWs = new WebSocket(wsUrl);
      activeWs.onopen = () => {
        if (el.wsStatusIndicator) el.wsStatusIndicator.textContent = "Live";
        wsPingTimer = setInterval(() => {
          if (activeWs?.readyState === WebSocket.OPEN) {
            try {
              activeWs.send("ping");
            } catch (_) {}
          }
        }, 25000);
      };
      activeWs.onmessage = (evt) => {
        try {
          const data = JSON.parse(evt.data);
          if (data?.job_id) renderJobState(data);
        } catch (_) {}
      };
      activeWs.onclose = () => {
        if (wsPingTimer) clearInterval(wsPingTimer);
        if (el.wsStatusIndicator) el.wsStatusIndicator.textContent = "Sync";
      };
    } catch (_) {
      if (el.wsStatusIndicator) el.wsStatusIndicator.textContent = "Sync";
    }

    pollTimer = setInterval(async () => {
      if (!currentJob) return;
      if (["completed", "failed", "waiting_review"].includes(currentJob.stage)) return;
      try {
        const res = await fetch(`/api/jobs/${encodeURIComponent(currentJob.job_id)}`);
        if (res.ok) renderJobState(await res.json());
      } catch (_) {}
    }, 2500);
  }

  // ================= RENDER JOB STATE =================
  function renderJobState(job) {
    currentJob = job;

    el.uploadSection?.classList.add("hidden");
    el.progressSection?.classList.remove("hidden");

    if (el.jobTitleHeading) el.jobTitleHeading.textContent = job.original_filename;
    if (el.jobIdBadge) el.jobIdBadge.textContent = `#${job.job_id}`;
    if (el.progressFill) el.progressFill.style.width = `${job.progress_pct}%`;
    if (el.progressStatusText) el.progressStatusText.textContent = job.status_message;
    if (el.progressPctText) el.progressPctText.textContent = `${job.progress_pct.toFixed(1)}%`;

    const isInstrumentalOnly = Boolean(job.options?.remove_vocals_only);
    const isSkipStage2 = Boolean(job.options?.skip_stage2_asr);
    const detLang = job.options?.detected_language;
    if (isInstrumentalOnly && el.detectedLangBadge) {
      el.detectedLangBadge.classList.remove("hidden");
      el.detectedLangBadge.textContent = "🎵 Mode: Remove Vocals Only (BGM/SFX)";
    } else if (isSkipStage2 && !detLang && el.detectedLangBadge) {
      el.detectedLangBadge.classList.remove("hidden");
      el.detectedLangBadge.textContent = "⏭ Mode: Skip Stage 2 ASR (External .SRT)";
    } else if (detLang && el.detectedLangBadge) {
      el.detectedLangBadge.classList.remove("hidden");
      el.detectedLangBadge.textContent =
        detLang === "zh" ? "Detected: 中文 Mandarin" : "Detected: English (EN)";
    } else {
      el.detectedLangBadge?.classList.add("hidden");
    }

    const hasSegments = Array.isArray(job.segments) && job.segments.length > 0;
    const hasStage1Stems = Boolean(job.artifacts?.background_wav || job.artifacts?.instrumental_wav);
    const canRescueStage2 =
      !isInstrumentalOnly &&
      (job.stage === "asr_diarize" ||
        job.stage === "translate" ||
        (job.stage === "failed" && hasStage1Stems && !hasSegments));
    if (el.skipStage2Btn) {
      el.skipStage2Btn.classList.toggle("hidden", !canRescueStage2);
    }

    if (job.stage === "failed" && job.error_detail) {
      el.errorBanner?.classList.remove("hidden");
      if (el.errorDetailText) el.errorDetailText.textContent = job.error_detail;
    } else {
      el.errorBanner?.classList.add("hidden");
    }

    updateStepperVisuals(job.stage);

    // Export toolbar once completed
    const hasCompletedVideo = Boolean(job.artifacts?.dubbed_video || job.artifacts?.instrumental_mp4);
    if (job.stage === "completed" && hasCompletedVideo) {
      el.exportBarActions?.classList.remove("hidden");
      const cacheBust = encodeURIComponent(job.updated_at || Date.now());
      const baseMedia = `/api/jobs/${encodeURIComponent(job.job_id)}/media`;

      if (isInstrumentalOnly) {
        el.downloadMp4Btn?.classList.add("hidden");
        el.downloadSrtBtn?.classList.add("hidden");
        el.downloadJsonBtn?.classList.add("hidden");
        if (el.downloadInstrumentalMp4Btn) {
          el.downloadInstrumentalMp4Btn.classList.remove("hidden");
          el.downloadInstrumentalMp4Btn.href = `${baseMedia}/instrumental_mp4?download=true&t=${cacheBust}`;
        }
        if (el.downloadInstrumentalWavBtn) {
          el.downloadInstrumentalWavBtn.classList.remove("hidden");
          el.downloadInstrumentalWavBtn.href = `${baseMedia}/instrumental_wav?download=true&t=${cacheBust}`;
        }
      } else {
        if (el.downloadMp4Btn) {
          el.downloadMp4Btn.classList.remove("hidden");
          el.downloadMp4Btn.href = `${baseMedia}/dubbed_video?download=true&t=${cacheBust}`;
        }
        if (el.downloadSrtBtn) {
          el.downloadSrtBtn.classList.remove("hidden");
          el.downloadSrtBtn.href = `${baseMedia}/srt?download=true&t=${cacheBust}`;
        }
        if (el.downloadJsonBtn) {
          el.downloadJsonBtn.classList.remove("hidden");
          el.downloadJsonBtn.href = `${baseMedia}/script_json?download=true&t=${cacheBust}`;
        }
        if (el.downloadInstrumentalMp4Btn) {
          const hasInstMp4 = Boolean(job.artifacts?.instrumental_mp4);
          el.downloadInstrumentalMp4Btn.classList.toggle("hidden", !hasInstMp4);
          if (hasInstMp4) {
            el.downloadInstrumentalMp4Btn.href = `${baseMedia}/instrumental_mp4?download=true&t=${cacheBust}`;
          }
        }
        if (el.downloadInstrumentalWavBtn) {
          const hasInstWav = Boolean(job.artifacts?.instrumental_mp4 && (job.artifacts?.instrumental_wav || job.artifacts?.background_wav));
          el.downloadInstrumentalWavBtn.classList.toggle("hidden", !hasInstWav);
          if (hasInstWav) {
            el.downloadInstrumentalWavBtn.href = `${baseMedia}/instrumental_wav?download=true&t=${cacheBust}`;
          }
        }
      }

      const pKey = `${job.job_id}:${job.updated_at}:${isInstrumentalOnly ? "inst" : "dub"}`;
      if (previewLoadedKey !== pKey) {
        loadMasterComparisonVideos(job);
        if (isInstrumentalOnly) {
          el.previewSection?.classList.remove("hidden");
        }
        previewLoadedKey = pKey;
        refreshRecentJobsList();
      }
    } else {
      el.exportBarActions?.classList.add("hidden");
      el.previewSection?.classList.add("hidden");
    }

    // NLE Multi-Track Studio Availability — keep unlocked & interactive when COMPLETED
    const isStage2SkippedReady =
      !isInstrumentalOnly &&
      job.stage === "waiting_review" &&
      (isSkipStage2 || hasStage1Stems);
    const canOpenStudio =
      (hasSegments || isStage2SkippedReady || hasStage1Stems) &&
      ["waiting_review", "completed", "failed"].includes(job.stage);

    if (canOpenStudio) {
      el.nleStudioSection?.classList.remove("hidden");
      if (el.approveSynthesizeBtn) {
        el.approveSynthesizeBtn.textContent =
          job.stage === "completed" ? "↻ Re-Render Dubbed Video" : "✨ Render Dubbed Video";
      }
      if (el.remixOverlaySoundBtn) {
        const canFastRemix =
          hasStage1Stems && (job.stage === "completed" || hasCompletedVideo || synthCountReady(job));
        el.remixOverlaySoundBtn.disabled = !hasStage1Stems;
        el.remixOverlaySoundBtn.classList.toggle("btn-accent", canFastRemix && job.stage === "completed");
        el.remixOverlaySoundBtn.classList.toggle("btn-primary", !(canFastRemix && job.stage === "completed"));
      }

      const synthCount = job.segments.filter((s) => Boolean(s.tts_audio_relpath)).length;
      const overlayCount = Array.isArray(job.overlay_audio_clips) ? job.overlay_audio_clips.length : 0;
      const sig = `${job.job_id}:${job.stage}:${job.segments.length}:${synthCount}:${
        job.custom_voices?.length || 0
      }:${overlayCount}`;
      if (studioLoadedSignature !== sig && !isLocalSaving) {
        studioLoadedSignature = sig;
        hydrateNleStudio(job);
      }
    } else {
      el.nleStudioSection?.classList.add("hidden");
    }
  }

  function synthCountReady(job) {
    return Array.isArray(job?.segments) && job.segments.some((s) => Boolean(s.aligned_audio_relpath || s.tts_audio_relpath));
  }

  function updateStepperVisuals(stage) {
    const currentIdx = STAGE_ORDER.indexOf(stage);
    el.stageSteps.forEach((stepEl, idx) => {
      const key = stepEl.dataset.step;
      stepEl.classList.remove("active", "done");

      if (stage === "completed") {
        stepEl.classList.add("done");
      } else if (stage === "waiting_review") {
        if (["extract_separate", "asr_diarize", "translate"].includes(key)) {
          stepEl.classList.add("done");
        }
      } else {
        const orderIdx = STAGE_ORDER.indexOf(key);
        if (currentIdx > orderIdx && currentIdx !== -1) stepEl.classList.add("done");
        else if (key === stage) stepEl.classList.add("active");
      }

      const badge = stepEl.querySelector(".step-index");
      if (badge) badge.textContent = stepEl.classList.contains("done") ? "✓" : String(idx + 1);
    });
  }

  // ================= HYDRATE NLE MULTI-TRACK STUDIO =================
  async function hydrateNleStudio(job) {
    workingSegments = job.segments.map((s) => ({ ...s }));
    if (!selectedSegId || !workingSegments.some((s) => s.id === selectedSegId)) {
      selectedSegId = workingSegments[0]?.id ?? null;
    }

    workingOverlayClips = Array.isArray(job.overlay_audio_clips)
      ? job.overlay_audio_clips.map((c) => ({ ...c }))
      : [];
    if (!selectedOverlayId || !workingOverlayClips.some((c) => c.id === selectedOverlayId)) {
      selectedOverlayId = workingOverlayClips[0]?.id ?? null;
    }
    syncOverlayAudioPool(job.job_id, workingOverlayClips);

    if (el.editorTtsMode) el.editorTtsMode.value = job.options?.tts_mode || "edge_tts";
    if (el.editorBurnSubs) el.editorBurnSubs.checked = Boolean(job.options?.burn_subtitles ?? true);
    if (el.editorBgmDuck) el.editorBgmDuck.checked = Boolean(job.options?.bgm_ducking ?? true);
    syncAutoDetectFolderSelect();
    if (el.editorSrtDownloadBtn) {
      const srtBust = encodeURIComponent(job.updated_at || Date.now());
      el.editorSrtDownloadBtn.href = `/api/jobs/${encodeURIComponent(
        job.job_id
      )}/media/srt?download=true&t=${srtBust}`;
    }

    bgmVolume = typeof job.options?.bgm_volume === "number" ? job.options.bgm_volume : 0.92;
    bgmMuted = Boolean(job.options?.bgm_muted);
    vocalsVolume = typeof job.options?.vocals_volume === "number" ? job.options.vocals_volume : 1.0;
    vocalsMuted = Boolean(job.options?.vocals_muted);
    videoTrimStart =
      typeof job.options?.video_trim_start === "number" ? job.options.video_trim_start : 0;
    videoTrimEnd =
      typeof job.options?.video_trim_end === "number" && job.options.video_trim_end > 0
        ? job.options.video_trim_end
        : null;
    videoCuts = Array.isArray(job.options?.video_cuts)
      ? job.options.video_cuts.map((c) => ({
          start: Number(c.start) || 0,
          end: Number(c.end) || 0,
        }))
      : [];

    if (el.bgmVolSlider) el.bgmVolSlider.value = String(Math.round(bgmVolume * 100));
    if (el.bgmVolLabel) el.bgmVolLabel.textContent = `${Math.round(bgmVolume * 100)}%`;
    if (el.vocalsVolSlider) el.vocalsVolSlider.value = String(Math.round(vocalsVolume * 100));
    if (el.vocalsVolLabel) el.vocalsVolLabel.textContent = `${Math.round(vocalsVolume * 100)}%`;
    syncTrackButtonsUI();

    const fps = job.video_fps || 30;
    const dur = job.video_duration_sec || 0;
    const resLabel =
      job.video_width > 0
        ? `${job.video_width}×${job.video_height} • ${Math.round(fps)}fps`
        : `${Math.round(fps)}fps`;
    if (el.monitorResBadge) el.monitorResBadge.textContent = resLabel;
    if (el.monitorTimecodeCur) {
      el.monitorTimecodeCur.textContent = formatShortTime(el.nleVideoMonitor?.currentTime || 0);
    }
    if (el.monitorTimecodeTotal) el.monitorTimecodeTotal.textContent = formatShortTime(dur);

    // Load Monitor Video & BGM Stem once per job
    const videoSrc = `/api/jobs/${encodeURIComponent(job.job_id)}/media/original_video`;
    if (
      el.nleVideoMonitor &&
      (!el.nleVideoMonitor.getAttribute("src") || !el.nleVideoMonitor.src.includes(job.job_id))
    ) {
      stopAllAudioAndVideo();
      el.nleVideoMonitor.src = videoSrc;
      el.nleVideoMonitor.playbackRate = playbackRate;
      if (job.artifacts?.background_wav && el.nleBgmAudio) {
        el.nleBgmAudio.src = `/api/jobs/${encodeURIComponent(job.job_id)}/media/background_wav`;
        el.nleBgmAudio.playbackRate = playbackRate;
      } else if (el.nleBgmAudio) {
        el.nleBgmAudio.removeAttribute("src");
        el.nleBgmAudio.load();
      }
      applyMonitorAudioMode();
    }

    renderSpeakersDrawer(job);
    populateSpeakerDropdowns(job);
    populateCustomVoicesDropdown(job);
    refreshSegmentJumpDropdown();
    refreshQuickScriptTable();

    timelineCtrl?.setProjectData({
      durationSec: dur || 30,
      fps,
      segments: workingSegments,
      overlayClips: workingOverlayClips,
      speakers: job.speakers || [],
      bgmVolume,
      bgmMuted,
      vocalsMuted,
      overlayMuted: !isOverlayAudible(),
      selectedSegId,
      selectedOverlayId,
      videoTrimStart,
      videoTrimEnd,
      videoCuts,
    });
    refreshOverlayInspectorUI();
    updateOverlayTrackMeta();
    updateVideoEditBadges();

    if (selectedSegId !== null) {
      selectSegment(selectedSegId, false);
    } else {
      if (el.inspStartInput) el.inspStartInput.value = "0.00";
      if (el.inspEndInput) el.inspEndInput.value = "0.00";
      if (el.inspSourceText) el.inspSourceText.textContent = "";
      if (el.inspKhmerTextarea) el.inspKhmerTextarea.value = "";
      if (el.inspSyllableCount) el.inspSyllableCount.textContent = "0 syllables";
      if (el.previewClipBtn) el.previewClipBtn.disabled = true;
    }
    updateMonitorSubtitleOverlay(el.nleVideoMonitor?.currentTime || 0);

    // Fetch filmstrip thumbnails & real BGM waveform envelope asynchronously
    if (timelineLoadedForJobId !== job.job_id) {
      timelineLoadedForJobId = job.job_id;
      try {
        const tlRes = await fetch(`/api/jobs/${encodeURIComponent(job.job_id)}/timeline`);
        if (tlRes.ok && currentJob?.job_id === job.job_id) {
          const tlData = await tlRes.json();
          timelineCtrl?.setProjectData({
            durationSec: tlData.duration_sec || job.video_duration_sec || 30,
            filmstripFrames: tlData.filmstrip_frames || [],
            backgroundPeaks: tlData.background_peaks || [],
          });
        }
      } catch (_) {}
    }
  }

  function renderSpeakersDrawer(job) {
    if (!el.speakerCardsContainer) return;
    const edgeOpts = `
      <option value="km-KH-PisethNeural">Edge TTS: Piseth (ប្រុស • Male)</option>
      <option value="km-KH-SreymomNeural">Edge TTS: Sreymom (ស្រី • Female)</option>
    `;
    const presetOpts = voicePresets
      .map(
        (p) =>
          `<option value="preset:${escapeHtml(p.id)}">Preset: ${escapeHtml(p.name)} (${escapeHtml(
            p.km_name || p.gender
          )})</option>`
      )
      .join("");
    const customOpts = bankOptions() + (job.custom_voices || [])
      .map(
        (c) =>
          `<option value="custom:${escapeHtml(c.voice_id)}">Custom: ${escapeHtml(c.name)}</option>`
      )
      .join("");

    el.speakerCardsContainer.innerHTML = (job.speakers || [])
      .map((spk) => {
        const curDefault = spk.default_voice_profile || "clone";
        return `
        <div class="speaker-card" data-spk-card="${escapeHtml(spk.speaker_id)}">
          <div class="speaker-card-top">
            <strong>${escapeHtml(spk.label)} (<code>${escapeHtml(spk.speaker_id)}</code>)</strong>
            <span class="pill pill-accent">${spk.reference_duration_sec.toFixed(1)}s ref</span>
          </div>
          <span class="text-muted">${spk.segment_count} clips • ${spk.total_speech_sec.toFixed(
          1
        )}s speech</span>
          <audio controls preload="none" src="/api/jobs/${encodeURIComponent(
            job.job_id
          )}/speakers/${encodeURIComponent(spk.speaker_id)}/audio"></audio>
          <div class="mini-field">
            <label>Default Speaker Voice</label>
            <select class="select-compact spk-default-voice-select" data-speaker-id="${escapeHtml(
              spk.speaker_id
            )}">
              <option value="clone" ${curDefault === "clone" ? "selected" : ""}>Auto (Edge Gender Match / Clone ${escapeHtml(
          spk.speaker_id
        )})</option>
              ${edgeOpts}
              ${presetOpts}
              ${customOpts}
            </select>
          </div>
        </div>
      `;
      })
      .join("");

    el.speakerCardsContainer.querySelectorAll(".spk-default-voice-select").forEach((sel) => {
      const spkId = sel.dataset.speakerId;
      const spk = job.speakers.find((s) => s.speaker_id === spkId);
      if (spk && spk.default_voice_profile) {
        let resolvedDef = spk.default_voice_profile;
        if (resolvedDef.startsWith("bank:") && resolvedDef.split(":").length === 2) {
          const legacyId = resolvedDef.slice(5);
          const match = voiceBank.find((v) => v.id === legacyId);
          if (match) resolvedDef = getVoiceBankKey(match);
        }
        sel.value = Array.from(sel.options).some((o) => o.value === resolvedDef)
          ? resolvedDef
          : "clone";
      }
      on(sel, "change", () => {
        if (spk) spk.default_voice_profile = sel.value;
        workingSegments.forEach((seg) => {
          if (seg.speaker_id === spkId) {
            seg.voice_profile = sel.value;
          }
        });
        timelineCtrl?.renderVoiceAndSubtitleTracks();
        if (getSelectedSegment()?.speaker_id === spkId) {
          populateInspectorVoiceControls(getSelectedSegment());
        }
        showNotice(`Assigned voice to ${spk?.label || spkId}`);
        scheduleLiveSave(350);
      });
    });
  }

  let voiceBankFolders = [];
  let voiceBank = [];
  let activeBankFolderId = "default";
  let inspCustomFolderScope = "default";

  function getVoiceBankKey(v) {
    if (!v) return "";
    return v.bank_key || `bank:${v.folder_id || "default"}:${v.id}`;
  }

  function findVoiceBankEntry(vp) {
    if (!vp || !String(vp).startsWith("bank:")) return null;
    const exact = voiceBank.find((v) => getVoiceBankKey(v) === vp);
    if (exact) return exact;
    const parts = String(vp).split(":");
    const targetId = parts[parts.length - 1];
    return voiceBank.find((v) => v.id === targetId) || null;
  }

  function getVoiceProfileDisplayName(voiceKey, labelOverride = "") {
    const override = String(labelOverride || "").trim();
    if (override) return override;
    const key = String(voiceKey || "").trim();
    if (!key || key === "clone") return "Auto (Edge Gender Match / Speaker Clone)";
    if (key === "km-KH-PisethNeural") return "Edge TTS: Piseth (Male)";
    if (key === "km-KH-SreymomNeural") return "Edge TTS: Sreymom (Female)";
    if (key.startsWith("clone:")) {
      const spkId = key.slice(6);
      const spk = (currentJob?.speakers || []).find((s) => s.speaker_id === spkId);
      return spk ? `Clone ${spk.label} (${spk.speaker_id})` : `Clone ${spkId}`;
    }
    if (key.startsWith("preset:")) {
      const pid = key.slice(7);
      const preset = voicePresets.find((p) => p.id === pid);
      return preset ? preset.name : pid.replace(/_/g, " ");
    }
    if (key.startsWith("bank:")) {
      const match = findVoiceBankEntry(key);
      return match ? match.name : key.split(":").pop() || key;
    }
    if (key.startsWith("custom:")) {
      const cid = key.slice(7);
      const cv = (currentJob?.custom_voices || []).find((c) => c.voice_id === cid);
      return cv ? cv.name : "Custom Voice";
    }
    return key;
  }

  function getVoiceBadgeLabel(seg) {
    const vp = getEffectiveSegmentVoiceProfile(seg);
    if (!vp || vp === "clone") return "";
    if (vp.startsWith("bank:")) {
      const match = findVoiceBankEntry(vp);
      return match ? `🎭 ${match.name}` : `🎭 ${vp.split(":").pop()}`;
    }
    if (vp.startsWith("preset:")) {
      const pid = vp.slice(7);
      const preset = voicePresets.find((p) => p.id === pid);
      return preset ? preset.name : pid.replace(/_/g, " ");
    }
    if (vp.startsWith("custom:")) {
      const cid = vp.slice(7);
      const cv = (currentJob?.custom_voices || []).find((c) => c.voice_id === cid);
      return cv ? cv.name : "Custom";
    }
    if (vp === "km-KH-PisethNeural") return "Piseth";
    if (vp === "km-KH-SreymomNeural") return "Sreymom";
    if (vp.startsWith("clone:")) {
      return `Clone ${vp.slice(6).replace("SPEAKER_", "S")}`;
    }
    return vp;
  }

  function formatVoiceTraitBadge(v) {
    const parts = [];
    if (v?.gender === "male") parts.push("♂");
    else if (v?.gender === "female") parts.push("♀");
    if (v?.age_group) {
      const a = String(v.age_group).trim();
      parts.push(a.charAt(0).toUpperCase() + a.slice(1).toLowerCase());
    }
    return parts.length ? `[${parts.join(" ")}] ` : "";
  }

  function formatBankOptionLabel(v) {
    return `Character: ${formatVoiceTraitBadge(v)}${v.name}`;
  }

  function parseGenderAgeOverride(rawInput) {
    const tokens = String(rawInput || "")
      .trim()
      .toLowerCase()
      .split(/[\s,;/|+-]+/)
      .filter(Boolean);
    let gender = null;
    let age_group = null;
    for (const tok of tokens) {
      if (["m", "male", "man", "boy", "♂"].includes(tok)) gender = "male";
      else if (["f", "female", "woman", "girl", "♀"].includes(tok)) gender = "female";
      else if (["child", "kid", "kids"].includes(tok)) age_group = "child";
      else if (["youth", "young", "teen"].includes(tok)) age_group = "youth";
      else if (["adult", "middle"].includes(tok)) age_group = "adult";
      else if (["elder", "old", "senior"].includes(tok)) age_group = "elder";
    }
    return { gender, age_group };
  }

  function bankOptions(folderId = null) {
    if (folderId !== null) {
      return voiceBank
        .filter((v) => (v.folder_id || "default") === folderId)
        .map(
          (v) =>
            `<option value="${escapeHtml(getVoiceBankKey(v))}">${escapeHtml(
              formatBankOptionLabel(v)
            )}</option>`
        )
        .join("");
    }
    if (!voiceBank.length) return "";
    const byFolder = new Map();
    for (const v of voiceBank) {
      const fid = v.folder_id || "default";
      const fname = v.folder_name || fid;
      if (!byFolder.has(fid)) byFolder.set(fid, { name: fname, items: [] });
      byFolder.get(fid).items.push(v);
    }
    if (byFolder.size <= 1) {
      return voiceBank
        .map(
          (v) =>
            `<option value="${escapeHtml(getVoiceBankKey(v))}">${escapeHtml(
              formatBankOptionLabel(v)
            )}</option>`
        )
        .join("");
    }
    return Array.from(byFolder.values())
      .map(
        (grp) =>
          `<optgroup label="📁 ${escapeHtml(grp.name)}">${grp.items
            .map(
              (v) =>
                `<option value="${escapeHtml(getVoiceBankKey(v))}">${escapeHtml(
                  formatBankOptionLabel(v)
                )}</option>`
            )
            .join("")}</optgroup>`
      )
      .join("");
  }

  function syncAutoDetectFolderSelect() {
    const sel = el.studioAutoDetectFolderSelect;
    if (!sel) return;
    const savedId = currentJob?.options?.voice_bank_folder_id || "";
    const opts = [`<option value="">🎯 Auto-Detect Folder: Off (Clone Original)</option>`];
    for (const f of voiceBankFolders) {
      const cnt = Number(f.voice_count || 0);
      if (cnt <= 0) continue;
      opts.push(
        `<option value="${escapeHtml(f.id)}">🎯 Auto-Detect: ${escapeHtml(f.name)} (${cnt} ${
          cnt === 1 ? "voice" : "voices"
        })</option>`
      );
    }
    sel.innerHTML = opts.join("");
    const hasMatch = Boolean(savedId && Array.from(sel.options).some((o) => o.value === savedId));
    sel.value = hasMatch ? savedId : "";
  }

  function renderVoiceFolderControls() {
    if (!voiceBankFolders.some((f) => f.id === activeBankFolderId)) {
      activeBankFolderId = "default";
    }
    if (el.tlVoiceFolderSelect) {
      const foldersToShow = voiceBankFolders.length
        ? voiceBankFolders
        : [{ id: "default", name: "General / Uncategorized", voice_count: 0 }];
      el.tlVoiceFolderSelect.innerHTML = foldersToShow
        .map(
          (f) =>
            `<option value="${escapeHtml(f.id)}">📁 ${escapeHtml(f.name)} (${Number(
              f.voice_count || 0
            )})</option>`
        )
        .join("");
      el.tlVoiceFolderSelect.value = activeBankFolderId;
    }
    if (el.tlDeleteFolderBtn) {
      el.tlDeleteFolderBtn.disabled = activeBankFolderId === "default";
    }
    if (el.tlBankSelect) {
      const itemsHtml = bankOptions(activeBankFolderId);
      el.tlBankSelect.innerHTML = `<option value="">Use character…</option>` + itemsHtml;
    }
    syncInspCustomFolderSelect();
    syncAutoDetectFolderSelect();
  }

  function syncInspCustomFolderSelect() {
    if (inspCustomFolderScope !== "__job__") {
      inspCustomFolderScope = activeBankFolderId;
    }
    if (el.inspCustomFolderSelect) {
      const foldersToShow = voiceBankFolders.length
        ? voiceBankFolders
        : [{ id: "default", name: "General / Uncategorized", voice_count: 0 }];
      const folderOpts = foldersToShow
        .map((f) => {
          const cnt = Number(f.voice_count || 0);
          return `<option value="${escapeHtml(f.id)}">📁 ${escapeHtml(f.name)} (${cnt} ${
            cnt === 1 ? "voice" : "voices"
          })</option>`;
        })
        .join("");
      const jobCount = currentJob?.custom_voices?.length || 0;
      const jobOpt = `<option value="__job__">🎬 This Video Only (Temporary${
        jobCount ? ` • ${jobCount}` : ""
      })</option>`;
      el.inspCustomFolderSelect.innerHTML = folderOpts + jobOpt;
      if (
        inspCustomFolderScope !== "__job__" &&
        !foldersToShow.some((f) => f.id === inspCustomFolderScope)
      ) {
        inspCustomFolderScope = "default";
      }
      el.inspCustomFolderSelect.value = inspCustomFolderScope;
    }
    if (el.inspDeleteFolderBtn) {
      el.inspDeleteFolderBtn.disabled =
        inspCustomFolderScope === "default" || inspCustomFolderScope === "__job__";
    }
    renderCustomVoicesList();
  }

  function getEffectiveSegmentVoiceProfile(seg) {
    if (!seg) return "clone";
    let vp = String(seg.voice_profile || "").trim();
    if (!vp || vp === "clone" || vp === "speaker_default") {
      const spk = (currentJob?.speakers || []).find((s) => s.speaker_id === seg.speaker_id);
      const inh = String(spk?.default_voice_profile || "").trim();
      if (inh && inh !== "clone" && inh !== "speaker_default") {
        vp = inh;
      } else {
        vp = "clone";
      }
    }
    if (vp.startsWith("bank:") && vp.split(":").length === 2) {
      const legacyId = vp.slice(5);
      const match = voiceBank.find((v) => v.id === legacyId);
      if (match) vp = getVoiceBankKey(match);
    }
    return vp;
  }

  async function deleteSingleBankVoice(v) {
    const bankKey = getVoiceBankKey(v);
    const voiceRef = bankKey.startsWith("bank:")
      ? bankKey.slice(5)
      : `${v.folder_id || "default"}:${v.id}`;
    const confirmed = window.confirm(
      `Delete saved character voice "${v.name}" from "${v.folder_name || v.folder_id || "General"}"?\nThis cannot be undone.`
    );
    if (!confirmed) return;

    try {
      const res = await fetch(`/api/voice-bank/${encodeURIComponent(voiceRef)}`, {
        method: "DELETE",
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        showNotice(data.detail || "Could not delete voice.");
        return;
      }
      const legacyKey = `bank:${v.id}`;
      workingSegments.forEach((seg) => {
        if (seg.voice_profile === bankKey || seg.voice_profile === legacyKey) {
          seg.voice_profile = "clone";
        }
      });
      (currentJob?.speakers || []).forEach((spk) => {
        if (spk.default_voice_profile === bankKey || spk.default_voice_profile === legacyKey) {
          spk.default_voice_profile = "clone";
        }
      });
      timelineCtrl?.renderVoiceAndSubtitleTracks();
      await refreshVoiceBank();
      scheduleLiveSave(200);
      showNotice(`🗑 Deleted voice '${v.name}'`);
    } catch (err) {
      showNotice(`Failed to delete voice: ${err.message}`);
    }
  }

  async function promoteJobCustomVoiceToBank(cv) {
    if (!currentJob || !cv) return;
    const folders = voiceBankFolders.length
      ? voiceBankFolders
      : [{ id: "default", name: "General / Uncategorized", voice_count: 0 }];
    const folderListText = folders
      .map((f, idx) => `${idx + 1}. ${f.name} (${f.id})`)
      .join("\n");
    const defaultFolder =
      folders.find((f) => f.id === activeBankFolderId) || folders[0];
    const picked = window.prompt(
      `Save "${cv.name}" to which Series Voice Bank folder?\nEnter folder number or name:\n${folderListText}`,
      defaultFolder.name
    );
    if (picked === null) return;
    const cleanedPick = picked.trim();
    let targetFolder = defaultFolder;
    if (cleanedPick) {
      const asNum = Number(cleanedPick);
      if (Number.isInteger(asNum) && asNum >= 1 && asNum <= folders.length) {
        targetFolder = folders[asNum - 1];
      } else {
        const byMatch = folders.find(
          (f) =>
            f.name.toLowerCase() === cleanedPick.toLowerCase() ||
            f.id.toLowerCase() === cleanedPick.toLowerCase()
        );
        if (byMatch) {
          targetFolder = byMatch;
        } else {
          showNotice(`Folder '${cleanedPick}' not found. Create it first with + Folder.`);
          return;
        }
      }
    }

    const finalName = window.prompt(
      `Character name in "${targetFolder.name}":`,
      cv.name || "Character"
    );
    if (!finalName || !finalName.trim()) return;

    const traitInput = window.prompt(
      "Optional Gender / Age override (e.g. 'male youth', 'female youth', 'male elder', 'child').\nLeave blank to auto-detect from audio:",
      ""
    );
    if (traitInput === null) return;
    const { gender, age_group } = parseGenderAgeOverride(traitInput);

    try {
      const res = await fetch(
        `/api/jobs/${encodeURIComponent(currentJob.job_id)}/custom-voices/${encodeURIComponent(
          cv.voice_id
        )}/save-to-bank`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            name: finalName.trim(),
            folder_id: targetFolder.id,
            gender,
            age_group,
          }),
        }
      );
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        showNotice(data.detail || "Could not save voice to folder.");
        return;
      }
      activeBankFolderId = data.folder_id || targetFolder.id;
      inspCustomFolderScope = activeBankFolderId;
      await refreshVoiceBank();
      showNotice(
        `📁 Saved ${formatVoiceTraitBadge(data)}${data.name} to '${targetFolder.name}'`
      );
    } catch (err) {
      showNotice(`Save to folder failed: ${err.message}`);
    }
  }

  function renderCustomVoicesList() {
    const container = el.customVoicesList;
    if (!container) return;

    const seg = getSelectedSegment();
    const effectiveVp = getEffectiveSegmentVoiceProfile(seg);

    if (inspCustomFolderScope === "__job__") {
      const jobVoices = currentJob?.custom_voices || [];
      if (!jobVoices.length) {
        container.innerHTML = `<div class="custom-voices-empty">No temporary voices uploaded for this video yet. Click <strong>+ Upload .WAV / .MP3</strong> above.</div>`;
        return;
      }
      container.innerHTML = jobVoices
        .map((cv) => {
          const profileKey = `custom:${cv.voice_id}`;
          const isActive = effectiveVp === profileKey;
          const durText = cv.duration_sec ? `${Number(cv.duration_sec).toFixed(1)}s` : "";
          return `
            <div class="custom-voice-row ${isActive ? "active" : ""}" data-cv-scope="job" data-cv-id="${escapeHtml(
              cv.voice_id
            )}">
              <div class="custom-voice-info">
                <span class="custom-voice-name" title="${escapeHtml(cv.name)}">${escapeHtml(
                  cv.name
                )}</span>
                <div class="custom-voice-meta">
                  <span class="custom-voice-badge">Temp</span>
                  ${durText ? `<span>${escapeHtml(durText)}</span>` : ""}
                </div>
              </div>
              <div class="custom-voice-actions">
                <button type="button" class="cv-btn" data-cv-action="play" title="Audition voice sample">▶</button>
                <button type="button" class="cv-btn ${
                  isActive ? "cv-btn-primary" : ""
                }" data-cv-action="use" title="Use on selected clip">Use</button>
                <button type="button" class="cv-btn" data-cv-action="speaker" title="Apply to all lines of this speaker">All Lines</button>
                <button type="button" class="cv-btn" data-cv-action="all-clips" data-action="all-clips" title="Apply to every clip across the entire timeline">All Clips</button>
                <button type="button" class="cv-btn" data-cv-action="save-bank" title="Save to a permanent Series Voice Bank folder">📁 Save</button>
              </div>
            </div>
          `;
        })
        .join("");

      container.querySelectorAll(".custom-voice-row").forEach((row) => {
        const vid = row.dataset.cvId;
        const cv = jobVoices.find((item) => item.voice_id === vid);
        if (!cv) return;
        const profileKey = `custom:${cv.voice_id}`;
        row.querySelector('[data-cv-action="play"]')?.addEventListener("click", () => {
          if (!currentJob) return;
          auditionUrl(
            `/api/jobs/${encodeURIComponent(currentJob.job_id)}/voices/custom/${encodeURIComponent(
              cv.voice_id
            )}/audio`
          );
        });
        row.querySelector('[data-cv-action="use"]')?.addEventListener("click", () => {
          assignCharacter(profileKey);
        });
        row.querySelector('[data-cv-action="speaker"]')?.addEventListener("click", () => {
          applyVoiceToWholeSpeaker(profileKey);
        });
        row.querySelector('[data-action="all-clips"]')?.addEventListener("click", () => {
          applyVoiceToAllClips(profileKey, cv.name);
        });
        row.querySelector('[data-cv-action="save-bank"]')?.addEventListener("click", () => {
          promoteJobCustomVoiceToBank(cv);
        });
      });
      return;
    }

    // Series Voice Bank folder view
    const folderVoices = voiceBank.filter(
      (v) => (v.folder_id || "default") === inspCustomFolderScope
    );
    if (!folderVoices.length) {
      container.innerHTML = `<div class="custom-voices-empty">No voices in this folder yet. Click <strong>+ Upload .WAV / .MP3</strong> above or save a speaker from the timeline.</div>`;
      return;
    }

    container.innerHTML = folderVoices
      .map((v) => {
        const bankKey = getVoiceBankKey(v);
        const isActive = effectiveVp === bankKey;
        const badgeText = formatVoiceTraitBadge(v).trim();
        const badgeCls =
          v.gender === "female"
            ? "custom-voice-badge badge-female"
            : v.gender === "male"
            ? "custom-voice-badge badge-male"
            : "custom-voice-badge";
        const durText = v.duration_sec ? `${Number(v.duration_sec).toFixed(1)}s` : "";
        return `
          <div class="custom-voice-row ${isActive ? "active" : ""}" data-cv-scope="bank" data-bank-key="${escapeHtml(
            bankKey
          )}">
            <div class="custom-voice-info">
              <span class="custom-voice-name" title="${escapeHtml(v.name)}">${escapeHtml(
                v.name
              )}</span>
              <div class="custom-voice-meta">
                ${badgeText ? `<span class="${badgeCls}">${escapeHtml(badgeText)}</span>` : ""}
                ${durText ? `<span>${escapeHtml(durText)}</span>` : ""}
              </div>
            </div>
            <div class="custom-voice-actions">
              <button type="button" class="cv-btn" data-cv-action="play" ${
                v.has_audio ? "" : "disabled"
              } title="${v.has_audio ? "Audition voice sample" : "No reference WAV yet"}">▶</button>
              <button type="button" class="cv-btn ${
                isActive ? "cv-btn-primary" : ""
              }" data-cv-action="use" title="Use on selected clip">Use</button>
              <button type="button" class="cv-btn" data-cv-action="speaker" title="Apply to all lines of this speaker">All Lines</button>
              <button type="button" class="cv-btn" data-cv-action="all-clips" data-action="all-clips" title="Apply to every clip across the entire timeline">All Clips</button>
              <button type="button" class="cv-btn cv-btn-danger" data-cv-action="delete" title="Delete saved voice">🗑</button>
            </div>
          </div>
        `;
      })
      .join("");

    container.querySelectorAll(".custom-voice-row").forEach((row) => {
      const bankKey = row.dataset.bankKey;
      const v = folderVoices.find((item) => getVoiceBankKey(item) === bankKey);
      if (!v) return;
      const voiceRef = bankKey.startsWith("bank:")
        ? bankKey.slice(5)
        : `${v.folder_id || "default"}:${v.id}`;

      row.querySelector('[data-cv-action="play"]')?.addEventListener("click", () => {
        if (!v.has_audio) return;
        auditionUrl(`/api/voice-bank/${encodeURIComponent(voiceRef)}/audio`);
      });
      row.querySelector('[data-cv-action="use"]')?.addEventListener("click", () => {
        assignCharacter(bankKey);
      });
      row.querySelector('[data-cv-action="speaker"]')?.addEventListener("click", () => {
        applyVoiceToWholeSpeaker(bankKey);
      });
      row.querySelector('[data-action="all-clips"]')?.addEventListener("click", () => {
        applyVoiceToAllClips(bankKey, v.name);
      });
      row.querySelector('[data-cv-action="delete"]')?.addEventListener("click", () => {
        deleteSingleBankVoice(v);
      });
    });
  }

  async function refreshVoiceBank() {
    try {
      const [foldersRes, voicesRes] = await Promise.all([
        fetch("/api/voice-bank/folders"),
        fetch("/api/voice-bank"),
      ]);
      if (foldersRes.ok) {
        voiceBankFolders = await foldersRes.json();
      }
      if (voicesRes.ok) {
        voiceBank = await voicesRes.json();
      }
      renderVoiceFolderControls();
      if (currentJob) {
        populateSpeakerDropdowns(currentJob);
        renderSpeakersDrawer(currentJob);
        timelineCtrl?.renderVoiceAndSubtitleTracks();
        const seg = getSelectedSegment();
        if (seg) populateInspectorVoiceControls(seg);
      }
    } catch (err) {
      console.error("refreshVoiceBank error:", err);
    }
  }

  function assignCharacter(profile) {
    const seg = getSelectedSegment();
    if (!seg || !profile) return;
    seg.voice_profile = profile;
    timelineCtrl?.renderVoiceAndSubtitleTracks();
    populateInspectorVoiceControls(seg);
    scheduleLiveSave(150);
    showNotice("🎭 Voice applied to selected clip");
  }

  function applyVoiceToWholeSpeaker(profile) {
    const seg = getSelectedSegment();
    if (!seg || !profile) return;
    const spk = (currentJob?.speakers || []).find((s) => s.speaker_id === seg.speaker_id);
    if (spk) spk.default_voice_profile = profile;
    workingSegments.forEach((s) => {
      if (s.speaker_id === seg.speaker_id) s.voice_profile = profile;
    });
    populateSpeakerDropdowns(currentJob);
    renderSpeakersDrawer(currentJob);
    timelineCtrl?.renderVoiceAndSubtitleTracks();
    selectSegment(seg.id, false);
    scheduleLiveSave(100);
    showNotice(`🎭 Character voice applied to all lines of ${spk?.label || seg.speaker_id}`);
  }

  function applyVoiceToAllClips(voiceKey, labelOverride = "") {
    if (!currentJob || !workingSegments?.length) return false;
    const cleanKey = String(voiceKey || "").trim();
    if (!cleanKey) return false;

    const voiceLabel = getVoiceProfileDisplayName(cleanKey, labelOverride);
    const totalClips = workingSegments.length;
    const confirmed = window.confirm(
      `Apply "${voiceLabel}" to ALL ${totalClips} clip${totalClips === 1 ? "" : "s"} across the entire timeline?\n\nThis will overwrite existing multi-speaker voice assignments.`
    );
    if (!confirmed) return false;

    workingSegments.forEach((seg) => {
      seg.voice_profile = cleanKey;
      seg.aligned_audio_relpath = null;
    });

    (currentJob.speakers || []).forEach((spk) => {
      spk.default_voice_profile = cleanKey;
    });

    timelineCtrl?.renderVoiceAndSubtitleTracks();
    populateSpeakerDropdowns(currentJob);
    renderSpeakersDrawer(currentJob);
    const curSeg = getSelectedSegment();
    if (curSeg) {
      selectSegment(curSeg.id, false);
    }
    renderCustomVoicesList();

    scheduleLiveSave(150);
    showNotice(`🌐 Applied "${voiceLabel}" to all ${totalClips} clips`);
    return true;
  }

  async function handleCreateNewBankFolder() {
    const rawName = window.prompt("New Voice Bank series/folder name (e.g., Wang Lin):");
    if (!rawName || !rawName.trim()) return;
    try {
      const res = await fetch("/api/voice-bank/folders", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name: rawName.trim() }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        showNotice(data.detail || "Could not create folder.");
        return;
      }
      activeBankFolderId = data.id || "default";
      inspCustomFolderScope = activeBankFolderId;
      await refreshVoiceBank();
      showNotice(`📁 Created folder '${data.name}'`);
    } catch (err) {
      showNotice(`Folder creation failed: ${err.message}`);
    }
  }

  async function handleDeleteBankFolder(targetFolderId = activeBankFolderId) {
    const deletedId = targetFolderId;
    if (!deletedId || deletedId === "default" || deletedId === "__job__") return;
    const folderObj = voiceBankFolders.find((f) => f.id === deletedId);
    const folderName = folderObj?.name || deletedId;
    const voiceCount = Number(folderObj?.voice_count || 0);
    const confirmed = window.confirm(
      `Delete Voice Bank folder "${folderName}" and all ${voiceCount} saved voice(s) inside it?\nThis action cannot be undone.`
    );
    if (!confirmed) return;

    if (el.tlDeleteFolderBtn) el.tlDeleteFolderBtn.disabled = true;
    if (el.inspDeleteFolderBtn) el.inspDeleteFolderBtn.disabled = true;
    try {
      const res = await fetch(`/api/voice-bank/folders/${encodeURIComponent(deletedId)}`, {
        method: "DELETE",
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        showNotice(data.detail || "Could not delete folder.");
        renderVoiceFolderControls();
        return;
      }

      if (currentJob?.options?.voice_bank_folder_id === deletedId) {
        currentJob.options.voice_bank_folder_id = null;
      }
      if (el.studioAutoDetectFolderSelect && el.studioAutoDetectFolderSelect.value === deletedId) {
        el.studioAutoDetectFolderSelect.value = "";
      }

      const deletedPrefix = `bank:${deletedId}:`;
      workingSegments.forEach((seg) => {
        if (typeof seg.voice_profile === "string" && seg.voice_profile.startsWith(deletedPrefix)) {
          seg.voice_profile = "clone";
        }
      });
      (currentJob?.speakers || []).forEach((spk) => {
        if (
          typeof spk.default_voice_profile === "string" &&
          spk.default_voice_profile.startsWith(deletedPrefix)
        ) {
          spk.default_voice_profile = "clone";
        }
      });

      timelineCtrl?.renderVoiceAndSubtitleTracks();
      activeBankFolderId = "default";
      if (inspCustomFolderScope === deletedId) {
        inspCustomFolderScope = "default";
      }
      await refreshVoiceBank();
      scheduleLiveSave(200);
      showNotice(`🗑 Deleted folder '${folderName}'`);
    } catch (err) {
      showNotice(`Failed to delete folder: ${err.message}`);
      renderVoiceFolderControls();
    }
  }

  function addClipAtPlayhead() {
    if (!currentJob) return;
    let start = el.nleVideoMonitor?.currentTime || 0;
    const sorted = [...workingSegments].sort((a, b) => a.start - b.start);
    const covering = sorted.find((s) => start >= s.start && start < s.end);
    if (covering) start = covering.end;
    const next = sorted.find((s) => s.start >= start);
    const end = Math.min(start + 2, next ? next.start : Infinity, getVideoDuration() || start + 2);
    if (end - start < 0.3) return showNotice("No free space here. Move the playhead to a gap.");
    const base = getSelectedSegment() || sorted[0] || {};
    const id = Math.max(0, ...workingSegments.map((s) => s.id)) + 1;
    workingSegments.push({
      id, start, end, orig_start: start, orig_end: end,
      speaker_id: base.speaker_id || "SPEAKER_00",
      voice_profile: base.voice_profile || "clone",
      source_lang: base.source_lang || "zh",
      source_text: "", zh_text: "", km_text: "",
    });
    workingSegments.sort((a, b) => a.start - b.start);
    timelineCtrl?.setSegments(workingSegments, id);
    refreshSegmentJumpDropdown();
    refreshQuickScriptTable();
    selectSegment(id, true);
    scheduleLiveSave(200);
    showNotice("＋ Clip added. Type its Khmer text, then regenerate it.");
  }

  document.getElementById("tlAddClipBtn")?.addEventListener("click", addClipAtPlayhead);
  on(el.tlVoiceFolderSelect, "change", () => {
    activeBankFolderId = el.tlVoiceFolderSelect?.value || "default";
    if (inspCustomFolderScope !== "__job__") {
      inspCustomFolderScope = activeBankFolderId;
    }
    renderVoiceFolderControls();
  });
  on(el.inspCustomFolderSelect, "change", () => {
    const val = el.inspCustomFolderSelect?.value || "default";
    inspCustomFolderScope = val;
    if (val !== "__job__") {
      activeBankFolderId = val;
    }
    renderVoiceFolderControls();
  });
  on(el.tlNewFolderBtn, "click", handleCreateNewBankFolder);
  on(el.inspNewFolderBtn, "click", handleCreateNewBankFolder);
  on(el.tlDeleteFolderBtn, "click", () => handleDeleteBankFolder(activeBankFolderId));
  on(el.inspDeleteFolderBtn, "click", () => handleDeleteBankFolder(inspCustomFolderScope));
  on(el.tlBankSelect, "change", (e) => {
    applyVoiceToWholeSpeaker(e.target.value);
    e.target.value = "";
  });
  on(el.tlUseBankAllClipsBtn, "click", () => {
    const selectedBankVal = String(el.tlBankSelect?.value || "").trim();
    const seg = getSelectedSegment();
    const fallbackVoice = seg ? getEffectiveSegmentVoiceProfile(seg) : "";
    const voiceKey = selectedBankVal || fallbackVoice;
    if (!voiceKey) {
      showNotice("Select a character voice or clip first.");
      return;
    }
    const applied = applyVoiceToAllClips(voiceKey);
    if (applied && el.tlBankSelect && selectedBankVal) {
      el.tlBankSelect.value = "";
    }
  });
  on(el.tlSaveCharBtn, "click", async () => {
    const seg = getSelectedSegment();
    if (!seg || !currentJob) return showNotice("Select a clip of that character first.");
    const activeFolder = voiceBankFolders.find((f) => f.id === activeBankFolderId);
    const folderLabel = activeFolder?.name || "General / Uncategorized";
    const name = window.prompt(`Character name to save in "${folderLabel}":`);
    if (!name || !name.trim()) return;
    const traitInput = window.prompt(
      "Optional Gender / Age override (e.g. 'male youth', 'female youth', 'male elder', 'child').\nLeave blank to auto-detect from audio:",
      ""
    );
    if (traitInput === null) return;
    const design = window.prompt(
      "Leave empty to clone the original actor's voice.\nOr describe a new voice, e.g. young woman, soft warm tone:",
      ""
    );
    if (design === null) return;
    const { gender, age_group } = parseGenderAgeOverride(traitInput);
    const res = await fetch(`/api/jobs/${encodeURIComponent(currentJob.job_id)}/voice-bank`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        name: name.trim(),
        speaker_id: seg.speaker_id,
        design_prompt: design,
        folder_id: activeBankFolderId,
        gender,
        age_group,
      }),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) return showNotice(data.detail || "Could not save the character.");
    await refreshVoiceBank();
    applyVoiceToWholeSpeaker(getVoiceBankKey(data));
    showNotice(`🎭 Saved ${formatVoiceTraitBadge(data)}${data.name} to '${folderLabel}'`);
  });
  on(el.tlUploadBankVoiceBtn, "click", () => el.bankVoiceFileInput?.click());
  on(el.bankVoiceFileInput, "change", async () => {
    const file = el.bankVoiceFileInput?.files?.[0];
    if (!file) return;
    const activeFolder = voiceBankFolders.find((f) => f.id === activeBankFolderId);
    const folderLabel = activeFolder?.name || "General / Uncategorized";
    const defaultName = file.name.replace(/\.[^.]+$/, "");
    const charName = window.prompt(`Character name for "${file.name}" in "${folderLabel}":`, defaultName);
    if (!charName || !charName.trim()) {
      el.bankVoiceFileInput.value = "";
      return;
    }
    const traitInput = window.prompt(
      "Optional Gender / Age override (e.g. 'male youth', 'female youth', 'male elder', 'child').\nLeave blank to auto-detect from audio:",
      ""
    );
    if (traitInput === null) {
      el.bankVoiceFileInput.value = "";
      return;
    }
    const { gender, age_group } = parseGenderAgeOverride(traitInput);
    if (el.tlUploadBankVoiceBtn) el.tlUploadBankVoiceBtn.disabled = true;
    showNotice(`Uploading '${charName.trim()}' to '${folderLabel}'...`);
    try {
      const fd = new FormData();
      fd.append("file", file);
      fd.append("name", charName.trim());
      fd.append("folder_id", activeBankFolderId);
      if (gender) fd.append("gender", gender);
      if (age_group) fd.append("age_group", age_group);
      const res = await fetch("/api/voice-bank/upload", { method: "POST", body: fd });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.detail || "Voice upload failed");
      await refreshVoiceBank();
      showNotice(`⬆ Uploaded ${formatVoiceTraitBadge(data)}${data.name} into '${folderLabel}'`);
    } catch (err) {
      alert(`Voice Bank upload error: ${err.message}`);
    } finally {
      if (el.tlUploadBankVoiceBtn) el.tlUploadBankVoiceBtn.disabled = false;
      el.bankVoiceFileInput.value = "";
    }
  });
  on(el.studioAutoDetectFolderSelect, "change", () => {
    const val = el.studioAutoDetectFolderSelect?.value || "";
    if (currentJob?.options) {
      currentJob.options.voice_bank_folder_id = val || null;
    }
    scheduleLiveSave(350);
    if (val) {
      const f = voiceBankFolders.find((item) => item.id === val);
      showNotice(`🎯 Auto-Detect Folder: ${f?.name || val}`);
    } else {
      showNotice("🎯 Auto-Detect Folder: Off (Clone Original)");
    }
  });
  refreshVoiceBank();

  function populateSpeakerDropdowns(job) {
    const speakersList =
      Array.isArray(job.speakers) && job.speakers.length > 0
        ? job.speakers
        : [{ speaker_id: "SPEAKER_00", label: "Speaker 1" }];
    if (el.inspSpeakerSelect) {
      el.inspSpeakerSelect.innerHTML = speakersList
        .map(
          (spk) =>
            `<option value="${escapeHtml(spk.speaker_id)}">${escapeHtml(spk.label)} (${escapeHtml(
              spk.speaker_id
            )})</option>`
        )
        .join("");
    }

    if (el.inspCloneSpeakerSelect) {
      el.inspCloneSpeakerSelect.innerHTML =
        bankOptions() +
        `<option value="clone">Auto (Edge Gender Match / Speaker Clone)</option>` +
        `<option value="km-KH-PisethNeural">Edge TTS: Piseth (ប្រុស • Male)</option>` +
        `<option value="km-KH-SreymomNeural">Edge TTS: Sreymom (ស្រី • Female)</option>` +
        (job.speakers || [])
          .map(
            (spk) =>
              `<option value="clone:${escapeHtml(spk.speaker_id)}">Clone ${escapeHtml(
                spk.label
              )} (${escapeHtml(spk.speaker_id)})</option>`
          )
          .join("");
    }
  }

  function populateCustomVoicesDropdown(job) {
    syncInspCustomFolderSelect();
    if (!el.inspCustomVoiceSelect) return;
    const list = job?.custom_voices || [];
    if (!list.length) {
      el.inspCustomVoiceSelect.innerHTML = `<option value="">Upload a .WAV or .MP3 voice below...</option>`;
      return;
    }
    el.inspCustomVoiceSelect.innerHTML = list
      .map(
        (c) =>
          `<option value="custom:${escapeHtml(c.voice_id)}">${escapeHtml(
            c.name
          )} (${c.duration_sec.toFixed(1)}s)</option>`
      )
      .join("");
  }

  function refreshSegmentJumpDropdown() {
    if (!el.inspectorSegSelect) return;
    if (!workingSegments.length) {
      el.inspectorSegSelect.innerHTML = `<option value="">No clips yet — click ⬆ Import .SRT</option>`;
      return;
    }
    el.inspectorSegSelect.innerHTML = workingSegments
      .map((seg, i) => {
        const preview = (seg.km_text || seg.source_text || "").slice(0, 26);
        return `<option value="${seg.id}" ${seg.id === selectedSegId ? "selected" : ""}>Clip #${String(
          i + 1
        ).padStart(2, "0")} (${formatShortTime(seg.start)}) — ${escapeHtml(preview)}</option>`;
      })
      .join("");
  }

  function refreshQuickScriptTable() {
    if (!el.quickScriptTableWrap) return;
    if (!workingSegments.length) {
      el.quickScriptTableWrap.innerHTML = `<p class="text-muted" style="padding:0.75rem;">Stage 2 ASR was skipped. Click <strong>⬆ Import .SRT</strong> (or <strong>＋ Add Clip</strong>) to load subtitles, then run Stage 4 &amp; 5.</p>`;
      return;
    }
    el.quickScriptTableWrap.innerHTML = workingSegments
      .map(
        (seg, idx) => `
      <div class="quick-script-row ${seg.id === selectedSegId ? "selected" : ""}" data-row-seg="${
          seg.id
        }">
        <span class="mono">#${String(idx + 1).padStart(2, "0")}</span>
        <span class="mono-muted">${formatShortTime(seg.start)}→${formatShortTime(seg.end)}</span>
        <span class="pill pill-neutral">${escapeHtml(seg.speaker_id)}</span>
        <span class="text-muted" style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${escapeHtml(
          seg.source_text || seg.zh_text
        )}</span>
        <span class="quick-km-cell">${escapeHtml(seg.km_text)}</span>
      </div>
    `
      )
      .join("");

    el.quickScriptTableWrap.querySelectorAll(".quick-script-row").forEach((row) => {
      on(row, "click", () => {
        const id = Number(row.dataset.rowSeg);
        selectSegment(id, true);
        const seg = getSelectedSegment();
        if (seg) seekMonitor(seg.start);
      });
    });
  }

  // ================= INSPECTOR SELECTION & BINDINGS =================
  function getSelectedSegment() {
    return workingSegments.find((s) => s.id === selectedSegId) || null;
  }

  function selectSegment(segId, scrollTimeline = true) {
    activeEditTrack = "a1";
    selectedSegId = Number(segId);
    const seg = getSelectedSegment();
    if (!seg) return;

    if (el.inspectorSegSelect) el.inspectorSegSelect.value = String(seg.id);
    timelineCtrl?.setSelectedSegment(seg.id, scrollTimeline);

    if (el.inspStartInput) el.inspStartInput.value = Number(seg.start).toFixed(2);
    if (el.inspEndInput) el.inspEndInput.value = Number(seg.end).toFixed(2);
    if (el.inspSpeakerSelect) el.inspSpeakerSelect.value = seg.speaker_id;

    const lang = (seg.source_lang || "zh").toUpperCase();
    if (el.inspSourceLangBadge) el.inspSourceLangBadge.textContent = lang;
    if (el.inspSourceText) el.inspSourceText.textContent = seg.source_text || seg.zh_text || "";
    if (el.inspKhmerTextarea) el.inspKhmerTextarea.value = seg.km_text || "";

    populateInspectorVoiceControls(seg);

    if (el.inspEmotionSelect) el.inspEmotionSelect.value = seg.emotion || "Neutral";
    if (el.sliderPitch) el.sliderPitch.value = String(seg.pitch_semitones ?? 0);
    if (el.sliderSpeed) el.sliderSpeed.value = String(seg.speed ?? 1.0);
    if (el.sliderExpress) el.sliderExpress.value = String(seg.expressiveness ?? 0.5);
    if (el.sliderGain) el.sliderGain.value = String(seg.gain_db ?? 0);
    if (el.inspFadeIn) el.inspFadeIn.value = Number(seg.fade_in_sec ?? 0.015).toFixed(3);
    if (el.inspFadeOut) el.inspFadeOut.value = Number(seg.fade_out_sec ?? 0.02).toFixed(3);

    refreshProsodyReadouts();
    refreshInspectorDurationFit();
    refreshQuickScriptTable();
    syncLoopClipVisual();

    if (el.previewClipBtn) {
      el.previewClipBtn.disabled = !seg.tts_audio_relpath && !seg.aligned_audio_relpath;
    }
  }

  function populateInspectorVoiceControls(seg) {
    const vp = getEffectiveSegmentVoiceProfile(seg);
    let activeTab = "clone";
    if (vp.startsWith("preset:")) {
      activeTab = "preset";
      if (
        el.inspPresetSelect &&
        Array.from(el.inspPresetSelect.options).some((o) => o.value === vp)
      ) {
        el.inspPresetSelect.value = vp;
      }
      updatePresetDescription();
    } else if (vp.startsWith("bank:")) {
      activeTab = "custom";
      let targetFolderId = "default";
      const parts = vp.split(":");
      if (parts.length >= 3 && parts[1]) {
        targetFolderId = parts[1];
      } else {
        const legacyId = vp.slice(5);
        const match = voiceBank.find((v) => v.id === legacyId);
        if (match) targetFolderId = match.folder_id || "default";
      }
      inspCustomFolderScope = targetFolderId;
      if (voiceBankFolders.some((f) => f.id === targetFolderId)) {
        activeBankFolderId = targetFolderId;
      }
      if (el.inspCloneSpeakerSelect && Array.from(el.inspCloneSpeakerSelect.options).some((o) => o.value === vp)) {
        el.inspCloneSpeakerSelect.value = vp;
      }
      renderVoiceFolderControls();
    } else if (vp.startsWith("custom:")) {
      activeTab = "custom";
      inspCustomFolderScope = "__job__";
      syncInspCustomFolderSelect();
    } else {
      activeTab = "clone";
      if (el.inspCloneSpeakerSelect) {
        if (Array.from(el.inspCloneSpeakerSelect.options).some((o) => o.value === vp)) {
          el.inspCloneSpeakerSelect.value = vp;
        } else {
          el.inspCloneSpeakerSelect.value = "clone";
        }
      }
      renderCustomVoicesList();
    }
    switchVoiceTab(activeTab, false);
  }

  function switchVoiceTab(mode, applyToSeg = true) {
    el.voiceTabs.forEach((t) => t.classList.toggle("active", t.dataset.vmode === mode));
    el.vpanelClone?.classList.toggle("hidden", mode !== "clone");
    el.vpanelPreset?.classList.toggle("hidden", mode !== "preset");
    el.vpanelCustom?.classList.toggle("hidden", mode !== "custom");

    if (mode === "custom") {
      syncInspCustomFolderSelect();
    }

    if (!applyToSeg) return;
    const seg = getSelectedSegment();
    if (!seg) return;

    if (mode === "clone") {
      seg.voice_profile = el.inspCloneSpeakerSelect?.value || "clone";
    } else if (mode === "preset") {
      seg.voice_profile = el.inspPresetSelect?.value || "clone";
      updatePresetDescription();
    } else if (mode === "custom") {
      // Let user browse/upload/pick a voice explicitly via Use or All Lines
      return;
    }
    timelineCtrl?.renderVoiceAndSubtitleTracks();
    scheduleLiveSave(400);
  }

  const activateVoiceTab = switchVoiceTab;

  function refreshProsodyReadouts() {
    if (el.sliderPitch && el.valPitch) {
      const p = Number(el.sliderPitch.value);
      el.valPitch.textContent = `${p > 0 ? "+" : ""}${p.toFixed(1)} st`;
    }
    if (el.sliderSpeed && el.valSpeed) {
      el.valSpeed.textContent = `${Number(el.sliderSpeed.value).toFixed(2)}x`;
    }
    if (el.sliderExpress && el.valExpress) {
      el.valExpress.textContent = Number(el.sliderExpress.value).toFixed(2);
    }
    if (el.sliderGain && el.valGain) {
      const g = Number(el.sliderGain.value);
      el.valGain.textContent = `${g > 0 ? "+" : ""}${g.toFixed(1)} dB`;
    }
  }

  function refreshInspectorDurationFit() {
    const seg = getSelectedSegment();
    if (!seg || !el.inspKhmerTextarea) return;
    const text = el.inspKhmerTextarea.value;
    const syl = countKhmerSyllables(text);
    if (el.inspSyllableCount) el.inspSyllableCount.textContent = `${syl} syllables`;

    const est = estimateKhmerDurationSec(text, seg.speed || 1.0);
    seg.est_km_duration = Number(est.toFixed(3));
    const slot = Math.max(0.15, seg.end - seg.start);
    const ratio = est / slot;

    if (!el.inspectorFitBadge) return;
    el.inspectorFitBadge.className = "pill";
    if (ratio > 1.25) {
      el.inspectorFitBadge.classList.add("pill-warn");
      el.inspectorFitBadge.textContent = `~${est.toFixed(1)}s / ${slot.toFixed(1)}s (${ratio.toFixed(
        2
      )}x • Wordy)`;
    } else if (ratio < 0.68) {
      el.inspectorFitBadge.classList.add("pill-neutral");
      el.inspectorFitBadge.textContent = `~${est.toFixed(1)}s / ${slot.toFixed(1)}s (${ratio.toFixed(
        2
      )}x • Spacious)`;
    } else {
      el.inspectorFitBadge.classList.add("pill-ok");
      el.inspectorFitBadge.textContent = `~${est.toFixed(1)}s / ${slot.toFixed(1)}s (${ratio.toFixed(
        2
      )}x Fit ✓)`;
    }
  }

  // Segment navigation listeners
  on(el.inspectorSegSelect, "change", () => {
    const id = Number(el.inspectorSegSelect.value);
    selectSegment(id, true);
    const seg = getSelectedSegment();
    if (seg) seekMonitor(seg.start);
  });

  on(el.prevSegBtn, "click", () => {
    const idx = workingSegments.findIndex((s) => s.id === selectedSegId);
    if (idx > 0) {
      const target = workingSegments[idx - 1];
      selectSegment(target.id, true);
      seekMonitor(target.start);
    }
  });

  on(el.nextSegBtn, "click", () => {
    const idx = workingSegments.findIndex((s) => s.id === selectedSegId);
    if (idx >= 0 && idx < workingSegments.length - 1) {
      const target = workingSegments[idx + 1];
      selectSegment(target.id, true);
      seekMonitor(target.start);
    }
  });

  // Inspector field edits -> live workingSegments & timeline update
  on(el.inspStartInput, "change", () => {
    const seg = getSelectedSegment();
    if (!seg) return;
    seg.start = Math.max(0, Number(el.inspStartInput.value) || 0);
    if (seg.end <= seg.start + 0.15) {
      seg.end = Number((seg.start + 0.25).toFixed(3));
      if (el.inspEndInput) el.inspEndInput.value = seg.end.toFixed(2);
    }
    workingSegments.sort((a, b) => a.start - b.start);
    timelineCtrl?.setSegments(workingSegments, seg.id);
    refreshInspectorDurationFit();
    refreshSegmentJumpDropdown();
    refreshQuickScriptTable();
    syncLoopClipVisual();
    updateMonitorSubtitleOverlay(el.nleVideoMonitor?.currentTime || 0);
    scheduleLiveSave(350);
  });

  on(el.inspEndInput, "change", () => {
    const seg = getSelectedSegment();
    if (!seg) return;
    seg.end = Math.max(seg.start + 0.15, Number(el.inspEndInput.value) || seg.start + 0.5);
    el.inspEndInput.value = seg.end.toFixed(2);
    timelineCtrl?.setSegments(workingSegments, seg.id);
    refreshInspectorDurationFit();
    refreshSegmentJumpDropdown();
    refreshQuickScriptTable();
    syncLoopClipVisual();
    updateMonitorSubtitleOverlay(el.nleVideoMonitor?.currentTime || 0);
    scheduleLiveSave(350);
  });

  on(el.inspSpeakerSelect, "change", () => {
    const seg = getSelectedSegment();
    if (!seg) return;
    seg.speaker_id = el.inspSpeakerSelect.value;
    timelineCtrl?.renderVoiceAndSubtitleTracks();
    refreshQuickScriptTable();
    scheduleLiveSave(350);
  });

  on(el.inspKhmerTextarea, "input", () => {
    const seg = getSelectedSegment();
    if (!seg) return;
    seg.km_text = el.inspKhmerTextarea.value;
    refreshInspectorDurationFit();
    timelineCtrl?.renderVoiceAndSubtitleTracks();
    refreshSegmentJumpDropdown();
    refreshQuickScriptTable();
    updateMonitorSubtitleOverlay(el.nleVideoMonitor?.currentTime || 0, true);
    scheduleLiveSave(700);
  });

  el.voiceTabs.forEach((tab) => {
    on(tab, "click", () => activateVoiceTab(tab.dataset.vmode, true));
  });

  on(el.inspCloneSpeakerSelect, "change", () => {
    const seg = getSelectedSegment();
    if (!seg) return;
    seg.voice_profile = el.inspCloneSpeakerSelect.value;
    timelineCtrl?.renderVoiceAndSubtitleTracks();
    scheduleLiveSave(350);
  });

  on(el.inspPresetSelect, "change", () => {
    updatePresetDescription();
    const seg = getSelectedSegment();
    if (!seg) return;
    seg.voice_profile = el.inspPresetSelect.value;
    timelineCtrl?.renderVoiceAndSubtitleTracks();
    scheduleLiveSave(350);
  });

  on(el.inspCustomVoiceSelect, "change", () => {
    const seg = getSelectedSegment();
    if (!seg || !el.inspCustomVoiceSelect?.value) return;
    seg.voice_profile = el.inspCustomVoiceSelect.value;
    timelineCtrl?.renderVoiceAndSubtitleTracks();
    scheduleLiveSave(350);
  });

  on(el.applyVoiceToSpeakerBtn, "click", () => {
    const seg = getSelectedSegment();
    if (!seg || !currentJob) return;
    const chosenVoice = seg.voice_profile || "clone";
    workingSegments.forEach((s) => {
      if (s.speaker_id === seg.speaker_id) s.voice_profile = chosenVoice;
    });
    const spk = (currentJob.speakers || []).find((sp) => sp.speaker_id === seg.speaker_id);
    if (spk) spk.default_voice_profile = chosenVoice;
    timelineCtrl?.renderVoiceAndSubtitleTracks();
    renderSpeakersDrawer(currentJob);
    showNotice(`✓ Applied voice style to all clips of ${spk?.label || seg.speaker_id}`);
    scheduleLiveSave(300);
  });

  on(el.applyVoiceToAllClipsBtn, "click", () => {
    const activeTabEl = Array.from(el.voiceTabs || []).find((t) =>
      t.classList.contains("active")
    );
    const mode = activeTabEl?.dataset?.vmode || "clone";
    let voiceKey = "";
    if (mode === "preset") {
      voiceKey = el.inspPresetSelect?.value || "clone";
    } else if (mode === "custom") {
      const seg = getSelectedSegment();
      const eff = seg ? getEffectiveSegmentVoiceProfile(seg) : "";
      voiceKey =
        eff && (eff.startsWith("bank:") || eff.startsWith("custom:"))
          ? eff
          : el.inspCustomVoiceSelect?.value || el.inspCloneSpeakerSelect?.value || "clone";
    } else {
      voiceKey = el.inspCloneSpeakerSelect?.value || "clone";
    }
    applyVoiceToAllClips(voiceKey);
  });

  // Voice Sample Auditioning
  function auditionUrl(url) {
    if (!url || !el.auditionAudioPlayer) return;
    el.auditionAudioPlayer.pause();
    el.auditionAudioPlayer.src = url;
    el.auditionAudioPlayer.play().catch(() => {});
  }

  on(el.auditionCloneBtn, "click", () => {
    const val = el.inspCloneSpeakerSelect?.value || "";
    if (val.startsWith("bank:")) {
      const voiceRef = val.slice(5).trim();
      if (voiceRef) {
        auditionUrl(`/api/voice-bank/${encodeURIComponent(voiceRef)}/audio`);
      }
      return;
    }
    if (!currentJob) return;
    const seg = getSelectedSegment();
    let spkId = seg?.speaker_id || currentJob.speakers?.[0]?.speaker_id;
    if (val.startsWith("clone:")) spkId = val.slice(6);
    if (spkId) {
      auditionUrl(
        `/api/jobs/${encodeURIComponent(currentJob.job_id)}/speakers/${encodeURIComponent(
          spkId
        )}/audio`
      );
    }
  });

  on(el.auditionPresetBtn, "click", () => {
    const val = el.inspPresetSelect?.value || "";
    if (val.startsWith("preset:")) {
      const pid = val.slice(7);
      const found = voicePresets.find((p) => p.id === pid);
      if (found && !found.preview_url) {
        showNotice("Click '⟳ Regenerate Clip' to synthesize a sample with this voice.");
        return;
      }
      auditionUrl(`/api/voice-presets/${encodeURIComponent(pid)}/audio`);
    }
  });

  on(el.auditionCustomBtn, "click", () => {
    if (!currentJob) return;
    const val = el.inspCustomVoiceSelect?.value || "";
    if (val.startsWith("custom:")) {
      const cid = val.slice(7);
      auditionUrl(
        `/api/jobs/${encodeURIComponent(currentJob.job_id)}/voices/custom/${encodeURIComponent(
          cid
        )}/audio`
      );
    }
  });

  // Upload Custom Voice (.wav / .mp3) into active Series Folder OR This Video Only (__job__)
  on(el.uploadCustomVoiceBtn, "click", () => {
    (el.inspFolderVoiceFileInput || el.customVoiceFileInput)?.click();
  });

  on(el.inspFolderVoiceFileInput, "change", async () => {
    const file = el.inspFolderVoiceFileInput?.files?.[0];
    if (!file) return;

    const scope = inspCustomFolderScope || "default";
    if (scope === "__job__") {
      if (!currentJob) {
        el.inspFolderVoiceFileInput.value = "";
        return;
      }
      if (el.uploadCustomVoiceBtn) el.uploadCustomVoiceBtn.disabled = true;
      if (el.customVoiceUploadStatus) {
        el.customVoiceUploadStatus.textContent = "Uploading & cleaning 48kHz voice...";
      }
      try {
        const fd = new FormData();
        fd.append("file", file);
        fd.append("name", file.name.replace(/\.[^.]+$/, ""));
        const res = await fetch(
          `/api/jobs/${encodeURIComponent(currentJob.job_id)}/voices/custom`,
          { method: "POST", body: fd }
        );
        if (!res.ok) {
          const err = await res.json().catch(() => ({ detail: res.statusText }));
          throw new Error(err.detail || "Voice upload failed");
        }
        const updatedJob = await res.json();
        currentJob.custom_voices = updatedJob.custom_voices;
        renderSpeakersDrawer(currentJob);
        syncInspCustomFolderSelect();

        const newest = updatedJob.custom_voices[updatedJob.custom_voices.length - 1];
        if (newest) {
          assignCharacter(`custom:${newest.voice_id}`);
        }
        if (el.customVoiceUploadStatus) el.customVoiceUploadStatus.textContent = "✓ Ready!";
      } catch (err) {
        alert(`Custom voice upload error: ${err.message}`);
        if (el.customVoiceUploadStatus) el.customVoiceUploadStatus.textContent = "";
      } finally {
        if (el.uploadCustomVoiceBtn) el.uploadCustomVoiceBtn.disabled = false;
        el.inspFolderVoiceFileInput.value = "";
      }
      return;
    }

    // Series Voice Bank folder upload
    const targetFolder = voiceBankFolders.find((f) => f.id === scope);
    const folderLabel = targetFolder?.name || "General / Uncategorized";
    const defaultName = file.name.replace(/\.[^.]+$/, "");
    const charName = window.prompt(
      `Character name for "${file.name}" in "${folderLabel}":`,
      defaultName
    );
    if (!charName || !charName.trim()) {
      el.inspFolderVoiceFileInput.value = "";
      return;
    }
    const traitInput = window.prompt(
      "Optional Gender / Age override (e.g. 'male youth', 'female youth', 'male elder', 'child').\nLeave blank to auto-detect from audio:",
      ""
    );
    if (traitInput === null) {
      el.inspFolderVoiceFileInput.value = "";
      return;
    }
    const { gender, age_group } = parseGenderAgeOverride(traitInput);

    if (el.uploadCustomVoiceBtn) el.uploadCustomVoiceBtn.disabled = true;
    if (el.customVoiceUploadStatus) {
      el.customVoiceUploadStatus.textContent = `Uploading to '${folderLabel}'...`;
    }
    try {
      const fd = new FormData();
      fd.append("file", file);
      fd.append("name", charName.trim());
      fd.append("folder_id", scope);
      if (gender) fd.append("gender", gender);
      if (age_group) fd.append("age_group", age_group);
      const res = await fetch("/api/voice-bank/upload", { method: "POST", body: fd });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.detail || "Voice upload failed");

      activeBankFolderId = data.folder_id || scope;
      inspCustomFolderScope = activeBankFolderId;
      await refreshVoiceBank();
      if (getSelectedSegment()) {
        assignCharacter(getVoiceBankKey(data));
      }
      if (el.customVoiceUploadStatus) {
        el.customVoiceUploadStatus.textContent = `✓ Saved ${formatVoiceTraitBadge(data)}${data.name}`;
      }
      showNotice(`⬆ Uploaded ${formatVoiceTraitBadge(data)}${data.name} into '${folderLabel}'`);
    } catch (err) {
      alert(`Voice Bank upload error: ${err.message}`);
      if (el.customVoiceUploadStatus) el.customVoiceUploadStatus.textContent = "";
    } finally {
      if (el.uploadCustomVoiceBtn) el.uploadCustomVoiceBtn.disabled = false;
      el.inspFolderVoiceFileInput.value = "";
    }
  });

  // Prosody Sliders & Emotion Listeners
  on(el.inspEmotionSelect, "change", () => {
    const seg = getSelectedSegment();
    if (!seg) return;
    seg.emotion = el.inspEmotionSelect.value;
    timelineCtrl?.renderVoiceAndSubtitleTracks();
    scheduleLiveSave(350);
  });

  [el.sliderPitch, el.sliderSpeed, el.sliderExpress, el.sliderGain].forEach((slider) => {
    on(slider, "input", () => {
      refreshProsodyReadouts();
      const seg = getSelectedSegment();
      if (!seg) return;
      if (el.sliderPitch) seg.pitch_semitones = Number(el.sliderPitch.value);
      if (el.sliderSpeed) seg.speed = Number(el.sliderSpeed.value);
      if (el.sliderExpress) seg.expressiveness = Number(el.sliderExpress.value);
      if (el.sliderGain) seg.gain_db = Number(el.sliderGain.value);
      refreshInspectorDurationFit();
      timelineCtrl?.renderVoiceAndSubtitleTracks();
      if (seg.id === activePlayingClipSegId) {
        updateLiveMultiTrackVolumes(true, seg);
      }
      scheduleLiveSave(550);
    });
  });

  on(el.inspFadeIn, "change", () => {
    const seg = getSelectedSegment();
    if (seg) {
      seg.fade_in_sec = Math.max(0, Math.min(1.5, Number(el.inspFadeIn.value) || 0.015));
      scheduleLiveSave(350);
    }
  });

  on(el.inspFadeOut, "change", () => {
    const seg = getSelectedSegment();
    if (seg) {
      seg.fade_out_sec = Math.max(0, Math.min(1.5, Number(el.inspFadeOut.value) || 0.02));
      scheduleLiveSave(350);
    }
  });

  on(el.resetProsodyBtn, "click", () => {
    const seg = getSelectedSegment();
    if (!seg) return;
    seg.emotion = "Neutral";
    seg.pitch_semitones = 0;
    seg.speed = 1.0;
    seg.expressiveness = 0.5;
    seg.gain_db = 0;
    seg.fade_in_sec = 0.015;
    seg.fade_out_sec = 0.02;
    selectSegment(seg.id, false);
    timelineCtrl?.renderVoiceAndSubtitleTracks();
    scheduleLiveSave(300);
  });

  // ================= SINGLE-CLIP REGENERATION & AUDITION =================
  on(el.regenerateClipBtn, "click", async () => {
    const seg = getSelectedSegment();
    if (!seg || !currentJob) return;
    if (!(seg.km_text || "").trim()) {
      alert("Please enter Khmer text for this clip before regenerating.");
      return;
    }

    el.regenerateClipBtn.disabled = true;
    const origLabel = el.regenerateClipBtn.textContent;
    el.regenerateClipBtn.textContent = "⟳ Synthesizing Clip...";

    try {
      const existsOnServer = (currentJob.segments || []).some((s) => s.id === seg.id);
      if (!existsOnServer || liveSaveTimer || liveSaveInFlight || liveSaveVersion > lastSavedVersion) {
        await saveJobEditsNow(true);
      }

      const payload = {
        km_text: seg.km_text,
        speaker_id: seg.speaker_id,
        voice_profile: seg.voice_profile,
        emotion: seg.emotion,
        pitch_semitones: seg.pitch_semitones,
        speed: seg.speed,
        expressiveness: seg.expressiveness,
        gain_db: seg.gain_db,
        fade_in_sec: seg.fade_in_sec,
        fade_out_sec: seg.fade_out_sec,
        start: seg.start,
        end: seg.end,
        tts_mode: el.editorTtsMode?.value || "edge_tts",
        voice_bank_folder_id: el.studioAutoDetectFolderSelect
          ? el.studioAutoDetectFolderSelect.value
          : currentJob?.options?.voice_bank_folder_id || "",
      };

      const res = await fetch(
        `/api/jobs/${encodeURIComponent(currentJob.job_id)}/segments/${seg.id}/regenerate`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        }
      );
      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: res.statusText }));
        throw new Error(err.detail || "Clip regeneration failed");
      }
      const updatedJob = await res.json();
      currentJob = updatedJob;
      clipCacheBuster = Date.now();

      const freshSeg = updatedJob.segments.find((s) => s.id === seg.id);
      if (freshSeg) {
        Object.assign(seg, freshSeg);
      }
      studioLoadedSignature = `${updatedJob.job_id}:${updatedJob.stage}:${
        updatedJob.segments.length
      }:${updatedJob.segments.filter((s) => Boolean(s.tts_audio_relpath)).length}:${
        updatedJob.custom_voices?.length || 0
      }:${updatedJob.overlay_audio_clips?.length || 0}`;

      timelineCtrl?.renderVoiceAndSubtitleTracks();
      if (el.previewClipBtn) el.previewClipBtn.disabled = false;
      showNotice(`✓ Clip #${seg.id} regenerated at 48kHz`);

      auditionUrl(
        `/api/jobs/${encodeURIComponent(currentJob.job_id)}/segments/${
          seg.id
        }/audio?t=${clipCacheBuster}`
      );
    } catch (err) {
      alert(`Could not regenerate clip: ${err.message}`);
    } finally {
      el.regenerateClipBtn.disabled = false;
      el.regenerateClipBtn.textContent = origLabel;
    }
  });

  on(el.previewClipBtn, "click", () => {
    const seg = getSelectedSegment();
    if (!seg || !currentJob) return;
    auditionUrl(
      `/api/jobs/${encodeURIComponent(currentJob.job_id)}/segments/${
        seg.id
      }/audio?t=${clipCacheBuster}`
    );
  });

  // ================= SYNCHRONIZED VIDEO MONITOR & MULTI-TRACK LIVE MIXER =================
  function getVideoDuration() {
    const metaDur = Number(el.nleVideoMonitor?.duration);
    if (Number.isFinite(metaDur) && metaDur > 0) return metaDur;
    return currentJob?.video_duration_sec || 30;
  }

  function getEffectiveVideoTrimEnd() {
    const dur = getVideoDuration();
    if (
      videoTrimEnd === null ||
      videoTrimEnd === undefined ||
      videoTrimEnd <= 0 ||
      videoTrimEnd >= dur - 0.02
    ) {
      return dur;
    }
    return Math.min(dur, Math.max(videoTrimStart + 0.2, videoTrimEnd));
  }

  function updateVideoEditBadges() {
    if (!timelineCtrl) return;
    const hasEdits = timelineCtrl.hasActiveVideoEdits();
    el.tlResetVideoBtn?.classList.toggle("hidden", !hasEdits);
    if (hasEdits) {
      const outDur = timelineCtrl.getEffectiveOutputDuration();
      const parts = [];
      if (videoTrimStart > 0.02 || getEffectiveVideoTrimEnd() < getVideoDuration() - 0.02) {
        parts.push(
          `${formatShortTime(videoTrimStart)}–${formatShortTime(getEffectiveVideoTrimEnd())}`
        );
      }
      if (videoCuts.length > 0) {
        parts.push(`${videoCuts.length} cut${videoCuts.length > 1 ? "s" : ""}`);
      }
      if (el.v1EditStatusBadge) {
        el.v1EditStatusBadge.textContent = `V1 Out: ${formatShortTime(outDur)} (${parts.join(" • ")})`;
        el.v1EditStatusBadge.classList.remove("hidden");
      }
      if (el.v1DurationLabel) el.v1DurationLabel.textContent = `Out: ${formatShortTime(outDur)}`;
    } else {
      el.v1EditStatusBadge?.classList.add("hidden");
      if (el.v1DurationLabel) el.v1DurationLabel.textContent = "Source Filmstrip";
    }
  }

  function initWebAudioMixer() {
    if (webAudioReady) {
      if (audioCtx && audioCtx.state === "suspended") {
        audioCtx.resume().catch(() => {});
      }
      return;
    }
    try {
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      if (!AudioCtx || !el.nleBgmAudio || !el.nleClipAudio) return;
      audioCtx = new AudioCtx();
      const bgmSource = audioCtx.createMediaElementSource(el.nleBgmAudio);
      bgmGainNode = audioCtx.createGain();
      bgmSource.connect(bgmGainNode);
      bgmGainNode.connect(audioCtx.destination);

      const clipSource = audioCtx.createMediaElementSource(el.nleClipAudio);
      clipGainNode = audioCtx.createGain();
      clipSource.connect(clipGainNode);
      clipGainNode.connect(audioCtx.destination);

      el.nleBgmAudio.volume = 1.0;
      el.nleClipAudio.volume = 1.0;
      webAudioReady = true;
      attachOverlayPoolToWebAudio();
      if (audioCtx.state === "suspended") {
        audioCtx.resume().catch(() => {});
      }
    } catch (_) {
      webAudioReady = false;
    }
  }

  function syncLoopClipVisual() {
    const seg = getSelectedSegment();
    el.transportLoopClipBtn?.classList.toggle("active", loopSelectedClip);
    if (timelineCtrl) {
      timelineCtrl.setLoopRange(seg?.start || 0, seg?.end || 0, loopSelectedClip && Boolean(seg));
    }
  }

  function applyMonitorAudioMode() {
    el.monitorModeOrigBtn?.classList.toggle("active", !monitorHearingDub);
    el.monitorModeDubBtn?.classList.toggle("active", monitorHearingDub);

    if (!monitorHearingDub) {
      if (el.nleVideoMonitor) el.nleVideoMonitor.muted = false;
      el.nleBgmAudio?.pause();
      el.nleClipAudio?.pause();
      pauseAllOverlayAudio();
      activePlayingClipSegId = null;
      clipEndedForSegId = null;
      activeClipLoadToken += 1;
    } else {
      if (el.nleVideoMonitor) el.nleVideoMonitor.muted = true;
      updateLiveMultiTrackVolumes(false, null);
      if (el.nleVideoMonitor && !el.nleVideoMonitor.paused) {
        syncMultiTrackAudioAtTime(el.nleVideoMonitor.currentTime, true);
      }
    }
  }

  function isVocalsAudible() {
    const anySolo = vocalsSolo || overlaySolo || bgmSolo;
    if (anySolo && !vocalsSolo) return false;
    return !vocalsMuted && vocalsVolume > 0.005;
  }

  function isOverlayAudible() {
    const anySolo = vocalsSolo || overlaySolo || bgmSolo;
    if (anySolo && !overlaySolo) return false;
    return !overlayMuted;
  }

  function isBgmAudible() {
    const anySolo = vocalsSolo || overlaySolo || bgmSolo;
    if (anySolo && !bgmSolo) return false;
    return !bgmMuted && bgmVolume > 0.005;
  }

  function updateLiveMultiTrackVolumes(speechActive, activeSeg = null) {
    const duckEnabled = el.editorBgmDuck
      ? Boolean(el.editorBgmDuck.checked)
      : Boolean(currentJob?.options?.bgm_ducking ?? true);
    const duckFactor = speechActive && duckEnabled ? 0.36 : 1.0;
    const targetBgmGain = isBgmAudible()
      ? Math.max(0.0, Math.min(1.6, bgmVolume * duckFactor))
      : 0.0;

    const seg = activeSeg || workingSegments.find((s) => s.id === activePlayingClipSegId) || null;
    const segDb = seg && typeof seg.gain_db === "number" ? seg.gain_db : 0;
    const segLinear = Math.pow(10, segDb / 20);
    const targetClipGain = isVocalsAudible()
      ? Math.max(0.0, Math.min(2.5, vocalsVolume * segLinear))
      : 0.0;

    if (webAudioReady && audioCtx && bgmGainNode && clipGainNode) {
      const now = audioCtx.currentTime;
      bgmGainNode.gain.setTargetAtTime(targetBgmGain, now, 0.03);
      clipGainNode.gain.setTargetAtTime(targetClipGain, now, 0.02);
    } else {
      if (el.nleBgmAudio) el.nleBgmAudio.volume = Math.min(1.0, targetBgmGain);
      if (el.nleClipAudio) el.nleClipAudio.volume = Math.min(1.0, targetClipGain);
    }
  }

  function loadAndPlayClipAtOffset(seg, offsetSec, baseRate, preferAligned) {
    if (!currentJob || !el.nleClipAudio || !el.nleVideoMonitor) return;
    const token = ++activeClipLoadToken;
    activePlayingClipSegId = seg.id;
    clipEndedForSegId = null;
    currentClipBaseRate = baseRate;

    const url = `/api/jobs/${encodeURIComponent(currentJob.job_id)}/segments/${
      seg.id
    }/audio?prefer_aligned=${preferAligned}&t=${clipCacheBuster}`;
    const combinedRate = Math.max(0.25, Math.min(4.0, baseRate * playbackRate));

    const startPlayback = () => {
      if (token !== activeClipLoadToken) return;
      if (!monitorHearingDub || el.nleVideoMonitor.paused || !isVocalsAudible()) return;

      const dur = el.nleClipAudio.duration;
      const liveT = el.nleVideoMonitor.currentTime;
      const freshOffset = Math.max(0, (liveT - seg.start) * baseRate + (seg.trim_start_sec || 0));
      if (Number.isFinite(dur) && dur > 0 && freshOffset >= dur - 0.04) {
        clipEndedForSegId = seg.id;
        return;
      }
      try {
        el.nleClipAudio.playbackRate = combinedRate;
        el.nleClipAudio.currentTime = Number.isFinite(dur)
          ? Math.min(freshOffset, Math.max(0, dur - 0.04))
          : freshOffset;
      } catch (_) {}
      updateLiveMultiTrackVolumes(true, seg);
      el.nleClipAudio.play().catch(() => {});
    };

    const currentSrcPath = el.nleClipAudio.getAttribute("src") || "";
    if (currentSrcPath === url && el.nleClipAudio.readyState >= 1) {
      startPlayback();
    } else {
      el.nleClipAudio.pause();
      el.nleClipAudio.src = url;
      el.nleClipAudio.addEventListener("loadedmetadata", startPlayback, { once: true });
      el.nleClipAudio.load();
    }
  }

  on(el.nleClipAudio, "ended", () => {
    if (activePlayingClipSegId !== null) {
      clipEndedForSegId = activePlayingClipSegId;
    }
  });

  function syncMultiTrackAudioAtTime(t, isPlaying) {
    if (!monitorHearingDub || !currentJob) return;

    syncOverlayAudioAtTime(t, isPlaying);

    if (el.nleBgmAudio && el.nleBgmAudio.getAttribute("src")) {
      if (Math.abs(el.nleBgmAudio.playbackRate - playbackRate) > 0.005) {
        el.nleBgmAudio.playbackRate = playbackRate;
      }
      if (isPlaying && isBgmAudible()) {
        const bgmDur = el.nleBgmAudio.duration;
        const clampedT =
          Number.isFinite(bgmDur) && bgmDur > 0 ? Math.min(t, Math.max(0, bgmDur - 0.05)) : t;
        if (el.nleBgmAudio.readyState >= 1 && !el.nleBgmAudio.seeking) {
          if (Math.abs(el.nleBgmAudio.currentTime - clampedT) > 0.14) {
            try {
              el.nleBgmAudio.currentTime = clampedT;
            } catch (_) {}
          }
        }
        if (el.nleBgmAudio.paused) {
          el.nleBgmAudio.play().catch(() => {});
        }
      } else if (!el.nleBgmAudio.paused) {
        el.nleBgmAudio.pause();
      }
    }

    const activeSeg = workingSegments.find(
      (s) => t >= s.start && t < s.end && (s.tts_audio_relpath || s.aligned_audio_relpath)
    );

    const speechActive = Boolean(
      activeSeg && isVocalsAudible() && clipEndedForSegId !== activeSeg.id
    );
    updateLiveMultiTrackVolumes(speechActive, activeSeg);

    if (!el.nleClipAudio) return;

    if (!isPlaying || !activeSeg || !isVocalsAudible()) {
      if (!el.nleClipAudio.paused) el.nleClipAudio.pause();
      activePlayingClipSegId = null;
      clipEndedForSegId = null;
      return;
    }

    if (clipEndedForSegId === activeSeg.id) {
      return;
    }

    const preferAligned = Boolean(activeSeg.aligned_audio_relpath);
    let baseRate = 1.0;
    if (!preferAligned && activeSeg.tts_duration_sec) {
      const slotDur = Math.max(0.2, activeSeg.end - activeSeg.start);
      baseRate = Math.min(1.25, Math.max(0.85, activeSeg.tts_duration_sec / slotDur));
    }
    const expectedOffset = Math.max(
      0,
      (t - activeSeg.start) * baseRate + (activeSeg.trim_start_sec || 0)
    );

    if (activePlayingClipSegId !== activeSeg.id) {
      loadAndPlayClipAtOffset(activeSeg, expectedOffset, baseRate, preferAligned);
    } else {
      const targetRate = Math.max(0.25, Math.min(4.0, currentClipBaseRate * playbackRate));
      if (Math.abs(el.nleClipAudio.playbackRate - targetRate) > 0.01) {
        el.nleClipAudio.playbackRate = targetRate;
      }
      if (el.nleClipAudio.readyState >= 2 && !el.nleClipAudio.seeking && !el.nleClipAudio.paused) {
        const dur = el.nleClipAudio.duration;
        if (Number.isFinite(dur) && expectedOffset < dur - 0.06) {
          if (Math.abs(el.nleClipAudio.currentTime - expectedOffset) > 0.22) {
            try {
              el.nleClipAudio.currentTime = expectedOffset;
            } catch (_) {}
          }
        }
      }
    }
  }

  function updateMonitorSubtitleOverlay(t, preferSelectedIfPaused = false) {
    if (!el.monitorSubtitleOverlay) return;
    if (!showMonitorSubtitles) {
      el.monitorSubtitleOverlay.textContent = "";
      return;
    }
    let seg = workingSegments.find((s) => t >= s.start && t <= s.end);
    if (!seg && preferSelectedIfPaused && el.nleVideoMonitor?.paused) {
      seg = getSelectedSegment();
    }
    el.monitorSubtitleOverlay.textContent = seg && seg.km_text ? seg.km_text.trim() : "";
  }

  function seekMonitor(sec) {
    if (!el.nleVideoMonitor) return;
    const maxDur = getVideoDuration();
    const clamped = Math.max(0, Math.min(maxDur, Number(sec) || 0));
    el.nleVideoMonitor.currentTime = clamped;
    if (el.nleBgmAudio && el.nleBgmAudio.getAttribute("src") && el.nleBgmAudio.readyState >= 1) {
      try {
        el.nleBgmAudio.currentTime = clamped;
      } catch (_) {}
    }
    activePlayingClipSegId = null;
    clipEndedForSegId = null;
    activeClipLoadToken += 1;
    if (el.nleClipAudio && !el.nleClipAudio.paused) el.nleClipAudio.pause();
    syncOverlayAudioAtTime(clamped, false);

    if (el.monitorTimecodeCur) el.monitorTimecodeCur.textContent = formatShortTime(clamped);
    timelineCtrl?.setPlayhead(clamped, false);
    updateMonitorSubtitleOverlay(clamped);

    if (!el.nleVideoMonitor.paused) {
      syncMultiTrackAudioAtTime(clamped, true);
    }
  }

  function startMonitorRaf() {
    stopMonitorRaf();
    const tick = () => {
      if (!el.nleVideoMonitor || el.nleVideoMonitor.paused || el.nleVideoMonitor.ended) {
        playheadRafId = null;
        return;
      }

      let t = el.nleVideoMonitor.currentTime;

      if (loopSelectedClip) {
        const sel = getSelectedSegment();
        if (sel && sel.end > sel.start + 0.05) {
          if (t >= sel.end - 0.03 || t < sel.start - 0.05) {
            seekMonitor(sel.start);
            t = sel.start;
          }
        }
      } else if (clipPreviewBounds) {
        if (t >= clipPreviewBounds.end - 0.03) {
          const endAt = clipPreviewBounds.end;
          clipPreviewBounds = null;
          el.nleVideoMonitor.pause();
          seekMonitor(endAt);
          playheadRafId = null;
          return;
        }
      } else {
        const trimOut = getEffectiveVideoTrimEnd();
        const fullDur = getVideoDuration();

        for (const cut of videoCuts) {
          if (t >= cut.start && t < cut.end - 0.04) {
            const jumpTo = Math.min(trimOut, cut.end);
            seekMonitor(jumpTo);
            t = jumpTo;
            break;
          }
        }

        if (trimOut < fullDur - 0.05 && t >= trimOut - 0.03) {
          el.nleVideoMonitor.pause();
          seekMonitor(trimOut);
          playheadRafId = null;
          return;
        }
      }

      if (el.monitorTimecodeCur) el.monitorTimecodeCur.textContent = formatShortTime(t);
      timelineCtrl?.setPlayhead(t, true);
      updateMonitorSubtitleOverlay(t);
      syncMultiTrackAudioAtTime(t, true);

      playheadRafId = requestAnimationFrame(tick);
    };
    playheadRafId = requestAnimationFrame(tick);
  }

  function playMonitorFromCurrent() {
    if (!el.nleVideoMonitor) return;
    initWebAudioMixer();
    el.nleVideoMonitor.playbackRate = playbackRate;
    applyMonitorAudioMode();

    const cur = el.nleVideoMonitor.currentTime;
    if (loopSelectedClip) {
      const sel = getSelectedSegment();
      if (sel && (cur < sel.start || cur >= sel.end - 0.05)) {
        seekMonitor(sel.start);
      }
    } else if (!clipPreviewBounds) {
      const trimOut = getEffectiveVideoTrimEnd();
      if (cur < videoTrimStart || cur >= trimOut - 0.05) {
        seekMonitor(videoTrimStart);
      }
    }

    el.nleVideoMonitor.play().catch(() => {});
  }

  function toggleMonitorPlay() {
    if (!el.nleVideoMonitor) return;
    if (el.nleVideoMonitor.paused) {
      playMonitorFromCurrent();
    } else {
      clipPreviewBounds = null;
      el.nleVideoMonitor.pause();
    }
  }

  function playSelectedClipPreview() {
    const seg = getSelectedSegment();
    if (!seg || !el.nleVideoMonitor) return;
    initWebAudioMixer();
    clipPreviewBounds = { start: seg.start, end: seg.end };
    seekMonitor(seg.start);
    el.nleVideoMonitor.playbackRate = playbackRate;
    applyMonitorAudioMode();
    el.nleVideoMonitor.play().catch(() => {});
  }

  function setMonitorPlaybackRate(rate) {
    const next = Math.max(0.25, Math.min(2.0, Number(rate) || 1.0));
    playbackRate = next;
    if (el.monitorSpeedSelect) el.monitorSpeedSelect.value = String(next);
    if (el.nleVideoMonitor) el.nleVideoMonitor.playbackRate = next;
    if (el.nleBgmAudio) el.nleBgmAudio.playbackRate = next;
    if (activePlayingClipSegId !== null && el.nleClipAudio) {
      el.nleClipAudio.playbackRate = Math.max(0.25, Math.min(4.0, currentClipBaseRate * next));
    }
    overlayAudioPool.forEach((entry) => {
      if (entry.audio) entry.audio.playbackRate = next;
    });
  }

  on(el.nleVideoMonitor, "loadedmetadata", () => {
    const dur = getVideoDuration();
    if (el.monitorTimecodeTotal) el.monitorTimecodeTotal.textContent = formatShortTime(dur);
    if (timelineCtrl && dur > 0) {
      timelineCtrl.setProjectData({ durationSec: dur });
      updateVideoEditBadges();
      refreshOverlayInspectorUI();
    }
  });

  on(el.nleVideoMonitor, "click", () => toggleMonitorPlay());

  on(el.nleVideoMonitor, "play", () => {
    initWebAudioMixer();
    if (el.transportPlayBtn) el.transportPlayBtn.textContent = "⏸ Pause";
    el.nleVideoMonitor.playbackRate = playbackRate;
    syncMultiTrackAudioAtTime(el.nleVideoMonitor.currentTime, true);
    startMonitorRaf();
  });

  on(el.nleVideoMonitor, "pause", () => {
    stopMonitorRaf();
    if (el.transportPlayBtn) el.transportPlayBtn.textContent = "▶ Play";
    el.nleBgmAudio?.pause();
    el.nleClipAudio?.pause();
    pauseAllOverlayAudio();
    activePlayingClipSegId = null;
    clipEndedForSegId = null;
  });

  on(el.nleVideoMonitor, "ended", () => {
    stopMonitorRaf();
    clipPreviewBounds = null;
    if (el.transportPlayBtn) el.transportPlayBtn.textContent = "▶ Play";
    el.nleBgmAudio?.pause();
    el.nleClipAudio?.pause();
    pauseAllOverlayAudio();
    activePlayingClipSegId = null;
    clipEndedForSegId = null;
  });

  on(el.nleVideoMonitor, "seeking", () => {
    const t = el.nleVideoMonitor.currentTime || 0;
    syncOverlayAudioAtTime(t, !el.nleVideoMonitor.paused);
  });

  on(el.nleVideoMonitor, "timeupdate", () => {
    const t = el.nleVideoMonitor.currentTime || 0;
    if (el.nleVideoMonitor.paused) {
      if (el.monitorTimecodeCur) el.monitorTimecodeCur.textContent = formatShortTime(t);
      timelineCtrl?.setPlayhead(t, false);
      updateMonitorSubtitleOverlay(t);
      syncOverlayAudioAtTime(t, false);
    } else {
      syncOverlayAudioAtTime(t, true);
    }
  });

  on(el.monitorModeOrigBtn, "click", () => {
    initWebAudioMixer();
    monitorHearingDub = false;
    applyMonitorAudioMode();
  });

  on(el.monitorModeDubBtn, "click", () => {
    initWebAudioMixer();
    monitorHearingDub = true;
    applyMonitorAudioMode();
  });

  on(el.transportPlayBtn, "click", () => {
    el.transportPlayBtn.blur();
    toggleMonitorPlay();
  });
  on(el.transportStartBtn, "click", () => {
    clipPreviewBounds = null;
    const cur = el.nleVideoMonitor?.currentTime || 0;
    const target = videoTrimStart > 0.02 && cur > videoTrimStart + 0.1 ? videoTrimStart : 0;
    seekMonitor(target);
  });
  on(el.transportEndBtn, "click", () => {
    clipPreviewBounds = null;
    seekMonitor(getEffectiveVideoTrimEnd());
  });
  on(el.transportSkipBackBtn, "click", () => {
    clipPreviewBounds = null;
    seekMonitor((el.nleVideoMonitor?.currentTime || 0) - 5.0);
  });
  on(el.transportSkipFwdBtn, "click", () => {
    clipPreviewBounds = null;
    seekMonitor((el.nleVideoMonitor?.currentTime || 0) + 5.0);
  });
  on(el.transportPlayClipBtn, "click", () => {
    el.transportPlayClipBtn.blur();
    playSelectedClipPreview();
  });
  on(el.transportLoopClipBtn, "click", () => {
    el.transportLoopClipBtn.blur();
    loopSelectedClip = !loopSelectedClip;
    clipPreviewBounds = null;
    syncLoopClipVisual();
    if (loopSelectedClip) {
      const seg = getSelectedSegment();
      if (seg) {
        const t = el.nleVideoMonitor?.currentTime || 0;
        if (t < seg.start || t >= seg.end) {
          seekMonitor(seg.start);
        }
        showNotice(`🔁 Looping Clip (${formatShortTime(seg.start)} → ${formatShortTime(seg.end)})`);
      }
    } else {
      showNotice("Loop Clip OFF");
    }
  });
  on(el.monitorSpeedSelect, "change", () => {
    setMonitorPlaybackRate(Number(el.monitorSpeedSelect.value));
  });

  // ================= TIMELINE TOOLBAR & TRACK HEADERS =================
  on(el.tlSplitBtn, "click", () => {
    if (!timelineCtrl) return;
    const res = timelineCtrl.splitSelectedAtPlayhead();
    if (!res.ok) showNotice(res.reason);
  });

  on(el.tlDeleteClipBtn, "click", (e) => {
    if (!timelineCtrl) return;
    const ripple = Boolean(e.shiftKey);
    const res = timelineCtrl.deleteSelectedClip(ripple);
    if (!res.ok) showNotice(res.reason);
    else if (ripple) showNotice("🗑 Clip ripple-deleted");
  });

  on(el.tlResetClipBtn, "click", () => {
    if (timelineCtrl?.resetSelectedClipTiming()) {
      showNotice("↺ Clip restored to original ASR timestamps");
    }
  });

  on(el.tlSetInBtn, "click", () => {
    if (!timelineCtrl) return;
    const vIn = timelineCtrl.setVideoTrimInAtPlayhead();
    showNotice(`[ V1 Trim In set to ${formatShortTime(vIn)}`);
  });

  on(el.tlSetOutBtn, "click", () => {
    if (!timelineCtrl) return;
    const vOut = timelineCtrl.setVideoTrimOutAtPlayhead();
    showNotice(`] V1 Trim Out set to ${formatShortTime(vOut)}`);
  });

  on(el.tlAddCutBtn, "click", () => {
    if (!timelineCtrl) return;
    const res = timelineCtrl.addVideoCutAtPlayhead(2.5);
    if (!res.ok) {
      showNotice(res.reason);
    } else {
      showNotice(`✂ Added V1 cut (${formatShortTime(res.start)}–${formatShortTime(res.end)})`);
    }
  });

  on(el.tlResetVideoBtn, "click", () => {
    if (!timelineCtrl) return;
    timelineCtrl.resetVideoEdits();
    showNotice("↺ V1 video trim & cuts reset");
  });

  on(el.tlSnapToggleBtn, "click", () => {
    if (!timelineCtrl) return;
    const next = !timelineCtrl.snapEnabled;
    timelineCtrl.setSnap(next);
    el.tlSnapToggleBtn.classList.toggle("active", next);
    el.tlSnapToggleBtn.textContent = next ? "🧲 Snap: ON" : "🧲 Snap: OFF";
  });

  on(el.tlZoomSlider, "input", () => {
    timelineCtrl?.setZoom(Number(el.tlZoomSlider.value));
  });
  on(el.tlZoomInBtn, "click", () => {
    if (!el.tlZoomSlider) return;
    const next = Math.min(240, Number(el.tlZoomSlider.value) + 18);
    el.tlZoomSlider.value = String(next);
    timelineCtrl?.setZoom(next);
  });
  on(el.tlZoomOutBtn, "click", () => {
    if (!el.tlZoomSlider) return;
    const next = Math.max(4, Number(el.tlZoomSlider.value) - 18);
    el.tlZoomSlider.value = String(next);
    timelineCtrl?.setZoom(next);
  });
  on(el.tlZoomFitBtn, "click", () => {
    if (!timelineCtrl) return;
    const fitVal = timelineCtrl.zoomToFit();
    if (el.tlZoomSlider) el.tlZoomSlider.value = String(fitVal);
  });

  function syncTrackButtonsUI() {
    el.vocalsMuteBtn?.classList.toggle("active-mute", vocalsMuted);
    el.vocalsSoloBtn?.classList.toggle("active-solo", vocalsSolo);
    el.overlayMuteBtn?.classList.toggle("active-mute", overlayMuted);
    el.overlaySoloBtn?.classList.toggle("active-solo", overlaySolo);
    el.bgmMuteBtn?.classList.toggle("active-mute", bgmMuted);
    el.bgmSoloBtn?.classList.toggle("active-solo", bgmSolo);
    el.subOverlayToggleBtn?.classList.toggle("active", showMonitorSubtitles);
    timelineCtrl?.setBgmVisualState(bgmVolume, !isBgmAudible());
    timelineCtrl?.setVocalsVisualState(!isVocalsAudible());
    timelineCtrl?.setOverlayVisualState(!isOverlayAudible());
    updateLiveMultiTrackVolumes(Boolean(activePlayingClipSegId && isVocalsAudible()));

    if (monitorHearingDub && el.nleVideoMonitor && !el.nleVideoMonitor.paused) {
      syncMultiTrackAudioAtTime(el.nleVideoMonitor.currentTime, true);
    } else if (!isOverlayAudible()) {
      pauseAllOverlayAudio();
    }
  }

  on(el.vocalsMuteBtn, "click", () => {
    vocalsMuted = !vocalsMuted;
    if (vocalsMuted) vocalsSolo = false;
    syncTrackButtonsUI();
    scheduleLiveSave(350);
  });
  on(el.vocalsSoloBtn, "click", () => {
    vocalsSolo = !vocalsSolo;
    if (vocalsSolo) vocalsMuted = false;
    syncTrackButtonsUI();
  });
  on(el.vocalsVolSlider, "input", () => {
    vocalsVolume = Number(el.vocalsVolSlider.value) / 100;
    if (el.vocalsVolLabel) el.vocalsVolLabel.textContent = `${el.vocalsVolSlider.value}%`;
    syncTrackButtonsUI();
    scheduleLiveSave(450);
  });
  on(el.bgmMuteBtn, "click", () => {
    bgmMuted = !bgmMuted;
    if (bgmMuted) bgmSolo = false;
    syncTrackButtonsUI();
    scheduleLiveSave(350);
  });
  on(el.bgmSoloBtn, "click", () => {
    bgmSolo = !bgmSolo;
    if (bgmSolo) bgmMuted = false;
    syncTrackButtonsUI();
  });
  on(el.bgmVolSlider, "input", () => {
    bgmVolume = Number(el.bgmVolSlider.value) / 100;
    if (el.bgmVolLabel) el.bgmVolLabel.textContent = `${el.bgmVolSlider.value}%`;
    syncTrackButtonsUI();
    scheduleLiveSave(450);
  });
  on(el.subOverlayToggleBtn, "click", () => {
    showMonitorSubtitles = !showMonitorSubtitles;
    syncTrackButtonsUI();
    updateMonitorSubtitleOverlay(el.nleVideoMonitor?.currentTime || 0);
  });

  // Master Bar toggles -> trigger live save & real-time ducking update
  on(el.editorTtsMode, "change", () => scheduleLiveSave(350));
  on(el.editorBurnSubs, "change", () => scheduleLiveSave(350));
  on(el.editorBgmDuck, "change", () => {
    updateLiveMultiTrackVolumes(Boolean(activePlayingClipSegId && isVocalsAudible()));
    scheduleLiveSave(350);
  });

  // Drawers inside NLE Studio
  on(el.toggleSpeakersDrawerBtn, "click", () => el.speakersDrawer?.classList.toggle("hidden"));
  on(el.closeSpeakersDrawerBtn, "click", () => el.speakersDrawer?.classList.add("hidden"));
  on(el.toggleScriptTableBtn, "click", () => el.scriptTableDrawer?.classList.toggle("hidden"));
  on(el.closeScriptTableBtn, "click", () => el.scriptTableDrawer?.classList.add("hidden"));

  // Keyboard shortcuts when not typing in an input/textarea/select
  window.addEventListener("keydown", (e) => {
    const tag = (e.target?.tagName || "").toLowerCase();
    if (["input", "textarea", "select"].includes(tag) || e.target?.isContentEditable) return;
    if (!el.nleStudioSection || el.nleStudioSection.classList.contains("hidden")) return;

    if (e.code === "Space") {
      e.preventDefault();
      toggleMonitorPlay();
    } else if (e.code === "ArrowLeft") {
      e.preventDefault();
      clipPreviewBounds = null;
      const step = e.shiftKey ? 1 / Math.max(1, currentJob?.video_fps || 30) : 0.5;
      seekMonitor((el.nleVideoMonitor?.currentTime || 0) - step);
    } else if (e.code === "ArrowRight") {
      e.preventDefault();
      clipPreviewBounds = null;
      const step = e.shiftKey ? 1 / Math.max(1, currentJob?.video_fps || 30) : 0.5;
      seekMonitor((el.nleVideoMonitor?.currentTime || 0) + step);
    } else if ((e.key === "b" || e.key === "B") && (e.ctrlKey || e.metaKey)) {
      if (workingOverlayClips.length > 0) {
        e.preventDefault();
        splitSelectedOverlayClipAtPlayhead();
      }
    } else if ((e.key === "s" || e.key === "S") && !e.ctrlKey && !e.metaKey) {
      e.preventDefault();
      if (activeEditTrack === "a2" && findSplittableOverlayAtPlayhead()) {
        splitSelectedOverlayClipAtPlayhead();
      } else {
        const res = timelineCtrl?.splitSelectedAtPlayhead();
        if (res && !res.ok) {
          if (findSplittableOverlayAtPlayhead()) {
            splitSelectedOverlayClipAtPlayhead();
          } else {
            showNotice(res.reason);
          }
        }
      }
    } else if ((e.key === "i" || e.key === "I") && !e.ctrlKey && !e.metaKey) {
      e.preventDefault();
      if (timelineCtrl) {
        const vIn = timelineCtrl.setVideoTrimInAtPlayhead();
        showNotice(`[ V1 Trim In set to ${formatShortTime(vIn)}`);
      }
    } else if ((e.key === "o" || e.key === "O") && !e.ctrlKey && !e.metaKey) {
      e.preventDefault();
      if (timelineCtrl) {
        const vOut = timelineCtrl.setVideoTrimOutAtPlayhead();
        showNotice(`] V1 Trim Out set to ${formatShortTime(vOut)}`);
      }
    } else if ((e.key === "l" || e.key === "L") && !e.ctrlKey && !e.metaKey) {
      e.preventDefault();
      el.transportLoopClipBtn?.click();
    } else if (e.code === "Delete") {
      e.preventDefault();
      if (activeEditTrack === "a2" && getSelectedOverlayClip()) {
        deleteSelectedOverlayClip();
      } else {
        const res = timelineCtrl?.deleteSelectedClip(Boolean(e.shiftKey));
        if (res && !res.ok) showNotice(res.reason);
      }
    }
  });

  // ================= IMPORT EXTERNAL .SRT =================
  function parseSrtText(rawText) {
    const cleaned = String(rawText || "")
      .replace(/^\uFEFF/, "")
      .replace(/\r\n/g, "\n")
      .replace(/\r/g, "\n")
      .trim();
    if (!cleaned) return [];

    const tsRegex =
      /(\d{1,2}):(\d{2}):(\d{2})[,.](\d{1,3})\s*-->\s*(\d{1,2}):(\d{2}):(\d{2})[,.](\d{1,3})/;
    const blocks = cleaned.split(/\n\s*\n+/);
    const cues = [];

    for (const block of blocks) {
      const lines = block
        .split("\n")
        .map((l) => l.trim())
        .filter(Boolean);
      if (!lines.length) continue;

      let tsIdx = -1;
      let match = null;
      for (let i = 0; i < lines.length; i += 1) {
        const m = lines[i].match(tsRegex);
        if (m) {
          tsIdx = i;
          match = m;
          break;
        }
      }
      if (!match) continue;

      const toSec = (h, m, s, ms) =>
        Number(h) * 3600 +
        Number(m) * 60 +
        Number(s) +
        Number(String(ms).padEnd(3, "0").slice(0, 3)) / 1000;

      const start = Number(toSec(match[1], match[2], match[3], match[4]).toFixed(3));
      let end = Number(toSec(match[5], match[6], match[7], match[8]).toFixed(3));
      if (end <= start) end = Number((start + 0.5).toFixed(3));

      const text = lines
        .slice(tsIdx + 1)
        .join(" ")
        .replace(/<[^>]+>|\{\\[^}]+\}/g, "")
        .replace(/\s+/g, " ")
        .trim();

      if (!text) continue;
      cues.push({ start, end, text });
    }

    cues.sort((a, b) => a.start - b.start || a.end - b.end);
    return cues;
  }

  function findBestMatchingSegment(cueStart, cueEnd, segments) {
    if (!segments.length) return null;
    let best = null;
    let bestOverlap = 0;
    for (const seg of segments) {
      const overlap = Math.min(seg.end, cueEnd) - Math.max(seg.start, cueStart);
      if (overlap > bestOverlap) {
        bestOverlap = overlap;
        best = seg;
      }
    }
    if (best) return best;

    const mid = (cueStart + cueEnd) / 2;
    return segments.reduce((closest, seg) => {
      const segMid = (seg.start + seg.end) / 2;
      const closeMid = (closest.start + closest.end) / 2;
      return Math.abs(segMid - mid) < Math.abs(closeMid - mid) ? seg : closest;
    }, segments[0]);
  }

  function applyImportedCuesToWorkspace(cues) {
    const oldSegs = workingSegments.slice();
    const defaultSpeaker = currentJob?.speakers?.[0]?.speaker_id || "SPEAKER_00";
    const defaultLang = currentJob?.options?.detected_language || "zh";

    if (oldSegs.length && cues.length === oldSegs.length) {
      workingSegments = oldSegs.map((seg, i) => {
        const cue = cues[i];
        return {
          ...seg,
          orig_start: seg.orig_start ?? seg.start,
          orig_end: seg.orig_end ?? seg.end,
          start: cue.start,
          end: cue.end,
          km_text: cue.text,
          est_km_duration: Number(estimateKhmerDurationSec(cue.text, seg.speed || 1.0).toFixed(3)),
          raw_tts_audio_relpath: null,
          tts_audio_relpath: null,
          aligned_audio_relpath: null,
          tts_duration_sec: null,
        };
      });
    } else {
      const matchedRefs = cues.map((cue) => findBestMatchingSegment(cue.start, cue.end, oldSegs));
      const refCounts = new Map();
      matchedRefs.forEach((ref) => {
        if (ref) refCounts.set(ref, (refCounts.get(ref) || 0) + 1);
      });
      workingSegments = cues.map((cue, idx) => {
        const ref = matchedRefs[idx];
        const speed = ref?.speed ?? 1.0;
        const hasOverlap = Boolean(ref && Math.min(ref.end, cue.end) > Math.max(ref.start, cue.start));
        const preserveOrig = Boolean(ref && hasOverlap && refCounts.get(ref) === 1);
        return {
          id: idx + 1,
          start: cue.start,
          end: cue.end,
          orig_start: preserveOrig ? (ref.orig_start ?? ref.start) : cue.start,
          orig_end: preserveOrig ? (ref.orig_end ?? ref.end) : cue.end,
          speaker_id: ref?.speaker_id || defaultSpeaker,
          source_lang: ref?.source_lang || defaultLang,
          source_text: ref?.source_text || ref?.zh_text || cue.text,
          km_text: cue.text,
          voice_profile: ref?.voice_profile || "clone",
          emotion: ref?.emotion || "Neutral",
          pitch_semitones: ref?.pitch_semitones ?? 0,
          speed,
          expressiveness: ref?.expressiveness ?? 0.5,
          gain_db: ref?.gain_db ?? 0,
          fade_in_sec: ref?.fade_in_sec ?? 0.015,
          fade_out_sec: ref?.fade_out_sec ?? 0.02,
          est_km_duration: Number(estimateKhmerDurationSec(cue.text, speed).toFixed(3)),
          raw_tts_audio_relpath: null,
          tts_audio_relpath: null,
          aligned_audio_relpath: null,
          tts_duration_sec: null,
        };
      });
    }

    selectedSegId = workingSegments[0]?.id ?? null;
    timelineCtrl?.setSegments(workingSegments, selectedSegId);
    refreshSegmentJumpDropdown();
    refreshQuickScriptTable();
    if (selectedSegId !== null) {
      selectSegment(selectedSegId, true);
    }
    updateMonitorSubtitleOverlay(el.nleVideoMonitor?.currentTime || 0, true);
  }

  on(el.importSrtBtn, "keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      el.importSrtFileInput?.click();
    }
  });

  on(el.importSrtFileInput, "change", async () => {
    const file = el.importSrtFileInput?.files?.[0];
    if (!file) return;
    if (!currentJob) {
      alert("សូមជ្រើសរើស Project ជាមុនសិន មុននឹង Import .SRT។");
      el.importSrtFileInput.value = "";
      return;
    }

    if (!file.name.toLowerCase().endsWith(".srt")) {
      alert("សូមជ្រើសរើសឯកសារ .SRT ត្រឹមត្រូវ។");
      el.importSrtFileInput.value = "";
      return;
    }

    stopAllAudioAndVideo();
    el.importSrtFileInput.disabled = true;
    if (el.importSrtBtn) el.importSrtBtn.style.pointerEvents = "none";
    const origLabel = el.importSrtBtn ? el.importSrtBtn.textContent : "⬆ Import .SRT";
    if (el.importSrtBtn) el.importSrtBtn.textContent = "Importing .SRT...";

    try {
      const fd = new FormData();
      fd.append("file", file);

      const res = await fetch(
        `/api/jobs/${encodeURIComponent(currentJob.job_id)}/import-srt`,
        { method: "POST", body: fd }
      );

      if (res.ok) {
        const updatedJob = await res.json();
        currentJob = updatedJob;
        clipCacheBuster = Date.now();
        studioLoadedSignature = "";
        hydrateNleStudio(updatedJob);
        showNotice(`✓ Imported ${updatedJob.segments.length} lines from ${file.name}`);
      } else if (res.status === 404 || res.status === 405) {
        const rawText = await file.text();
        const cues = parseSrtText(rawText);
        if (!cues.length) {
          throw new Error("ឯកសារ .SRT ទទេ ឬទម្រង់ timestamp មិនត្រឹមត្រូវ។");
        }
        applyImportedCuesToWorkspace(cues);
        clipCacheBuster = Date.now();
        await persistTimelineDraft(true);
        showNotice(`✓ Imported ${cues.length} lines from ${file.name}`);
      } else {
        const err = await res.json().catch(() => ({ detail: res.statusText }));
        throw new Error(err.detail || "Failed to import .SRT");
      }
    } catch (err) {
      console.error("Import SRT error:", err);
      alert(`មិនអាច Import .SRT បានទេ: ${err.message}`);
    } finally {
      if (el.importSrtFileInput) {
        el.importSrtFileInput.disabled = false;
        el.importSrtFileInput.value = "";
      }
      if (el.importSrtBtn) {
        el.importSrtBtn.style.pointerEvents = "auto";
        el.importSrtBtn.textContent = origLabel;
      }
    }
  });

  // ================= LIVE SAVE TIMELINE & RENDER FINAL DUBBED VIDEO =================
  function buildScriptUpdatePayload() {
    const speakerOverrides = {};
    (currentJob?.speakers || []).forEach((spk) => {
      if (spk.default_voice_profile) {
        speakerOverrides[spk.speaker_id] = spk.default_voice_profile;
      }
    });

    const vEdits = timelineCtrl
      ? timelineCtrl.getVideoEdits()
      : { video_trim_start: videoTrimStart, video_trim_end: videoTrimEnd, video_cuts: videoCuts };

    return {
      segments: workingSegments,
      speaker_voice_overrides: speakerOverrides,
      tts_mode: el.editorTtsMode?.value || currentJob?.options?.tts_mode || "edge_tts",
      burn_subtitles: el.editorBurnSubs
        ? Boolean(el.editorBurnSubs.checked)
        : Boolean(currentJob?.options?.burn_subtitles ?? true),
      bgm_ducking: el.editorBgmDuck
        ? Boolean(el.editorBgmDuck.checked)
        : Boolean(currentJob?.options?.bgm_ducking ?? true),
      bgm_volume: bgmVolume,
      bgm_muted: bgmMuted,
      vocals_volume: vocalsVolume,
      vocals_muted: vocalsMuted,
      video_trim_start: vEdits.video_trim_start,
      video_trim_end: vEdits.video_trim_end === null ? 0 : vEdits.video_trim_end,
      video_cuts: vEdits.video_cuts,
      voice_bank_folder_id: el.studioAutoDetectFolderSelect
        ? el.studioAutoDetectFolderSelect.value
        : currentJob?.options?.voice_bank_folder_id || "",
    };
  }

  function scheduleLiveSave(delayMs = 550) {
    if (!currentJob) return;
    if (!["waiting_review", "completed", "failed"].includes(currentJob.stage)) return;
    liveSaveVersion += 1;
    if (liveSaveTimer) clearTimeout(liveSaveTimer);
    if (el.editorSaveNotice) el.editorSaveNotice.textContent = "Saving...";
    liveSaveTimer = setTimeout(() => {
      liveSaveTimer = null;
      flushLiveSave();
    }, delayMs);
  }

  async function flushLiveSave() {
    if (!currentJob || liveSaveInFlight) return liveSavePromise;
    liveSaveInFlight = true;
    const sentVersion = liveSaveVersion;
    const p = (async () => {
      try {
        await persistTimelineDraft(true, { isAutoSave: true, sentVersion });
        lastSavedVersion = Math.max(lastSavedVersion, sentVersion);
        if (liveSaveVersion === sentVersion) {
          showNotice("✓ Auto-saved");
        }
      } catch (err) {
        if (el.editorSaveNotice) el.editorSaveNotice.textContent = `Save warning: ${err.message}`;
      } finally {
        liveSaveInFlight = false;
        liveSavePromise = null;
        if (liveSaveVersion > sentVersion) {
          scheduleLiveSave(300);
        }
      }
    })();
    liveSavePromise = p;
    return p;
  }

  async function saveJobEditsNow(force = false) {
    if (!currentJob) return null;
    if (liveSaveTimer) {
      clearTimeout(liveSaveTimer);
      liveSaveTimer = null;
    }
    if (liveSavePromise) {
      await liveSavePromise;
    }
    if (liveSaveTimer) {
      clearTimeout(liveSaveTimer);
      liveSaveTimer = null;
    }
    if (!force && liveSaveVersion <= lastSavedVersion) {
      return currentJob;
    }
    if (!workingSegments || workingSegments.length === 0) {
      return currentJob;
    }
    const sentVersion = liveSaveVersion;
    liveSaveInFlight = true;
    const p = (async () => {
      try {
        const updated = await persistTimelineDraft(true, { isAutoSave: true, sentVersion });
        lastSavedVersion = Math.max(lastSavedVersion, sentVersion);
        return updated;
      } finally {
        liveSaveInFlight = false;
        liveSavePromise = null;
      }
    })();
    liveSavePromise = p;
    return await p;
  }

  async function persistTimelineDraft(silent = false, opts = {}) {
    if (!currentJob) return null;
    if (liveSaveTimer) {
      clearTimeout(liveSaveTimer);
      liveSaveTimer = null;
    }
    const sentVersion = opts.sentVersion ?? liveSaveVersion;
    const payload = buildScriptUpdatePayload();
    isLocalSaving = true;
    try {
      const res = await fetch(`/api/jobs/${encodeURIComponent(currentJob.job_id)}/script`, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: res.statusText }));
        throw new Error(err.detail || "Failed to save timeline");
      }
      const updated = await res.json();
      currentJob = updated;
      if (el.editorSrtDownloadBtn) {
        const srtBust = encodeURIComponent(updated.updated_at || Date.now());
        el.editorSrtDownloadBtn.href = `/api/jobs/${encodeURIComponent(
          updated.job_id
        )}/media/srt?download=true&t=${srtBust}`;
      }
      const synthCount = updated.segments.filter((s) => Boolean(s.tts_audio_relpath)).length;
      studioLoadedSignature = `${updated.job_id}:${updated.stage}:${updated.segments.length}:${synthCount}:${
        updated.custom_voices?.length || 0
      }:${updated.overlay_audio_clips?.length || 0}`;

      if (!opts.isAutoSave || sentVersion === liveSaveVersion) {
        const byId = new Map(updated.segments.map((s) => [s.id, s]));
        if (opts.isAutoSave) {
          workingSegments.forEach((localSeg) => {
            const srv = byId.get(localSeg.id);
            if (srv) {
              localSeg.est_km_duration = srv.est_km_duration;
              localSeg.aligned_audio_relpath = srv.aligned_audio_relpath;
            }
          });
        } else {
          workingSegments = updated.segments.map((s) => ({ ...s }));
          timelineCtrl?.setSegments(workingSegments, selectedSegId);
        }
      }
      if (!silent) showNotice("✓ Timeline, prosody & script_segments.json saved");
      return updated;
    } finally {
      setTimeout(() => {
        isLocalSaving = false;
      }, 150);
    }
  }

  on(el.saveDraftBtn, "click", async () => {
    el.saveDraftBtn.disabled = true;
    try {
      await persistTimelineDraft(false);
    } catch (err) {
      alert(err.message);
    } finally {
      el.saveDraftBtn.disabled = false;
    }
  });

  function releaseDubbedVideoHandles() {
    [el.dubbedVideoPlayer, el.nleVideoMonitor].forEach((vid) => {
      if (!vid) return;
      const src = vid.currentSrc || vid.getAttribute("src") || "";
      if (src.includes("/media/dubbed_video") || src.includes("/media/instrumental_mp4")) {
        try {
          vid.pause();
          vid.removeAttribute("src");
          vid.load();
        } catch (_) {}
      }
    });
  }

  async function triggerRender() {
    if (!currentJob) return;
    if (el.approveSynthesizeBtn) el.approveSynthesizeBtn.disabled = true;
    stopAllAudioAndVideo();
    releaseDubbedVideoHandles();

    try {
      // Flush any pending debounced scheduleLiveSave immediately before starting Render
      // so the backend always has the latest timeline voice_profile assignments.
      await saveJobEditsNow(true);
      const payload = buildScriptUpdatePayload();
      const res = await fetch(`/api/jobs/${encodeURIComponent(currentJob.job_id)}/render`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: res.statusText }));
        throw new Error(err.detail || "Could not start rendering");
      }
      const updatedJob = await res.json();
      previewLoadedKey = "";
      studioLoadedSignature = "";
      if (!activeWs || activeWs.readyState !== WebSocket.OPEN) {
        activateJobTracking(updatedJob);
      } else {
        renderJobState(updatedJob);
      }
      window.scrollTo({ top: 0, behavior: "smooth" });
    } catch (err) {
      alert(`Error starting Khmer voice synthesis & remix: ${err.message}`);
    } finally {
      if (el.approveSynthesizeBtn) el.approveSynthesizeBtn.disabled = false;
    }
  }

  const startRender = triggerRender;

  on(el.approveSynthesizeBtn, "click", triggerRender);

  // ================= A2: MUSIC / SOUND OVERLAY AUDIO & FAST STAGE-5 REMIX =================
  const ALLOWED_OVERLAY_VIDEO_EXT = new Set([".mp4", ".mkv", ".mov", ".webm", ".avi"]);
  const ALLOWED_OVERLAY_AUDIO_EXT = new Set([
    ".mp3",
    ".wav",
    ".m4a",
    ".ogg",
    ".flac",
    ".aac",
    ".mp4",
    ".mkv",
    ".mov",
    ".webm",
    ".avi",
  ]);

  function getOverlayEffectiveWindow(clip) {
    const fullDur = Math.max(0.15, Number(clip?.duration) || 0.15);
    const trimStart = Math.max(0, Math.min(fullDur - 0.1, Number(clip?.trim_start) || 0));
    const rawEnd = clip?.trim_end;
    const trimEnd =
      rawEnd === null || rawEnd === undefined || Number(rawEnd) <= 0 || Number(rawEnd) >= fullDur - 0.01
        ? fullDur
        : Math.max(trimStart + 0.1, Math.min(fullDur, Number(rawEnd)));
    const effDur = Math.max(0.1, trimEnd - trimStart);
    return { fullDur, trimStart, trimEnd, effDur };
  }

  function getSelectedOverlayClip() {
    return workingOverlayClips.find((c) => c.id === selectedOverlayId) || null;
  }

  function clearOverlayAudioPool() {
    overlayAudioPool.forEach((entry) => {
      try {
        entry.audio.pause();
        entry.audio.removeAttribute("src");
        entry.audio.load();
        entry.audio.remove();
      } catch (_) {}
      try {
        entry.gainNode?.disconnect();
      } catch (_) {}
    });
    overlayAudioPool.clear();
  }

  function pauseAllOverlayAudio() {
    overlayAudioPool.forEach((entry) => {
      if (entry.audio && !entry.audio.paused) {
        try {
          entry.audio.pause();
        } catch (_) {}
      }
    });
  }

  function attachSingleOverlayToWebAudio(entry) {
    if (!webAudioReady || !audioCtx || !entry || entry.gainNode) return;
    try {
      const src = audioCtx.createMediaElementSource(entry.audio);
      const gain = audioCtx.createGain();
      src.connect(gain);
      gain.connect(audioCtx.destination);
      entry.audio.volume = 1.0;
      entry.gainNode = gain;
    } catch (_) {
      entry.gainNode = null;
    }
  }

  function attachOverlayPoolToWebAudio() {
    overlayAudioPool.forEach((entry) => attachSingleOverlayToWebAudio(entry));
  }

  function syncOverlayAudioPool(jobId, clips) {
    const validIds = new Set((clips || []).map((c) => c.id));
    for (const [clipId, entry] of Array.from(overlayAudioPool.entries())) {
      if (!validIds.has(clipId)) {
        try {
          entry.audio.pause();
          entry.audio.removeAttribute("src");
          entry.audio.load();
          entry.audio.remove();
        } catch (_) {}
        try {
          entry.gainNode?.disconnect();
        } catch (_) {}
        overlayAudioPool.delete(clipId);
      }
    }

    for (const clip of clips || []) {
      const url = `/api/jobs/${encodeURIComponent(jobId)}/overlay-audio/${encodeURIComponent(
        clip.id
      )}/audio?t=${clipCacheBuster}`;
      const existing = overlayAudioPool.get(clip.id);
      if (existing && existing.relpath === clip.audio_relpath) {
        continue;
      }
      if (existing) {
        try {
          existing.audio.pause();
          existing.audio.remove();
        } catch (_) {}
        try {
          existing.gainNode?.disconnect();
        } catch (_) {}
        overlayAudioPool.delete(clip.id);
      }

      const audioEl = document.createElement("audio");
      audioEl.preload = "auto";
      audioEl.hidden = true;
      audioEl.src = url;
      audioEl.playbackRate = playbackRate;
      if (el.overlayAudioHost) {
        el.overlayAudioHost.appendChild(audioEl);
      }
      const entry = { audio: audioEl, gainNode: null, relpath: clip.audio_relpath };
      overlayAudioPool.set(clip.id, entry);
      attachSingleOverlayToWebAudio(entry);
    }
  }

  function syncOverlayAudioAtTime(t, isPlaying) {
    if (!currentJob || !workingOverlayClips.length) {
      pauseAllOverlayAudio();
      return;
    }

    const audibleTrack = monitorHearingDub && isOverlayAudible();
    for (const clip of workingOverlayClips) {
      const entry = overlayAudioPool.get(clip.id);
      if (!entry || !entry.audio) continue;
      const audioEl = entry.audio;

      const win = getOverlayEffectiveWindow(clip);
      const clipStart = Math.max(0, Number(clip.start) || 0);
      const clipEnd = clipStart + win.effDur;
      const inRange = t >= clipStart && t < clipEnd - 0.02;
      const clipAudible = !Boolean(clip.muted) && (Number(clip.volume) || 0) > 0.001;

      if (!isPlaying || !audibleTrack || !clipAudible || !inRange) {
        if (!audioEl.paused) {
          try {
            audioEl.pause();
          } catch (_) {}
        }
        continue;
      }

      if (webAudioReady && audioCtx && !entry.gainNode) {
        attachSingleOverlayToWebAudio(entry);
      }

      const offset = win.trimStart + (t - clipStart);
      const relT = t - clipStart;
      const remT = clipEnd - t;
      const fi = Math.max(0, Number(clip.fade_in) || 0);
      const fo = Math.max(0, Number(clip.fade_out) || 0);
      let fadeMul = 1.0;
      if (fi > 0.005 && relT < fi) {
        fadeMul *= Math.max(0, Math.min(1, relT / fi));
      }
      if (fo > 0.005 && remT < fo) {
        fadeMul *= Math.max(0, Math.min(1, remT / fo));
      }
      const targetGain = Math.max(0.0, Math.min(2.0, (Number(clip.volume) || 0) * fadeMul));

      if (webAudioReady && audioCtx && entry.gainNode) {
        entry.gainNode.gain.setTargetAtTime(targetGain, audioCtx.currentTime, 0.025);
      } else {
        audioEl.volume = Math.min(1.0, targetGain);
      }

      if (Math.abs(audioEl.playbackRate - playbackRate) > 0.005) {
        audioEl.playbackRate = playbackRate;
      }

      const audioDur = audioEl.duration;
      const clampedOffset =
        Number.isFinite(audioDur) && audioDur > 0
          ? Math.min(offset, Math.max(0, audioDur - 0.04))
          : offset;

      if (audioEl.readyState >= 1 && !audioEl.seeking) {
        if (Math.abs(audioEl.currentTime - clampedOffset) > 0.16) {
          try {
            audioEl.currentTime = clampedOffset;
          } catch (_) {}
        }
      }

      if (audioEl.paused) {
        if (audioEl.readyState >= 1) {
          try {
            audioEl.currentTime = clampedOffset;
          } catch (_) {}
        }
        audioEl.play().catch(() => {});
      }
    }
  }

  function updateOverlayTrackMeta() {
    if (!el.overlayTrackMeta) return;
    const count = workingOverlayClips.length;
    el.overlayTrackMeta.textContent =
      count === 0
        ? "Click + Add Music / Sound"
        : `${count} clip${count === 1 ? "" : "s"} • Drag or edit in Inspector`;
  }

  function refreshOverlayClipSelectOptions() {
    if (!el.overlayClipSelect) return;
    if (!workingOverlayClips.length) {
      el.overlayClipSelect.innerHTML = `<option value="">No music / sound clips</option>`;
      return;
    }
    el.overlayClipSelect.innerHTML = workingOverlayClips
      .map(
        (c) =>
          `<option value="${escapeHtml(c.id)}" ${c.id === selectedOverlayId ? "selected" : ""}>${
            c.muted ? "🔇" : "🎵"
          } ${escapeHtml(c.name)} (${formatShortTime(c.start)} • ${
            c.muted ? "Muted" : `${Math.round((Number(c.volume) || 0) * 100)}%`
          })</option>`
      )
      .join("");
  }

  function syncOverlayInspectorFromClip(clip) {
    if (!clip) return;
    const vidDur = Math.max(1, getVideoDuration());
    const win = getOverlayEffectiveWindow(clip);
    const isMuted = Boolean(clip.muted);

    if (el.overlayClipDurBadge) {
      el.overlayClipDurBadge.textContent = `${win.effDur.toFixed(2)}s / ${win.fullDur.toFixed(1)}s`;
    }

    if (el.muteOverlayAudioBtn) {
      el.muteOverlayAudioBtn.classList.toggle("active-mute", isMuted);
      el.muteOverlayAudioBtn.textContent = isMuted ? "🔊 Unmute" : "🔇 Mute";
    }

    if (el.overlayStartSlider) {
      el.overlayStartSlider.max = String(Number(vidDur.toFixed(2)));
      el.overlayStartSlider.value = String(Math.min(vidDur, Math.max(0, Number(clip.start) || 0)));
    }
    if (el.valOverlayStart) {
      el.valOverlayStart.textContent = `${(Number(clip.start) || 0).toFixed(2)}s`;
    }

    const volPct = Math.round(Math.max(0, Math.min(200, (Number(clip.volume) || 0) * 100)));
    if (el.overlayVolumeSlider) el.overlayVolumeSlider.value = String(volPct);
    if (el.valOverlayVolume) el.valOverlayVolume.textContent = `${volPct}%`;

    if (el.overlayTrimStartSlider) {
      el.overlayTrimStartSlider.max = String(Number(Math.max(0.15, win.fullDur - 0.15).toFixed(2)));
      el.overlayTrimStartSlider.value = String(Number(win.trimStart.toFixed(2)));
    }
    if (el.valOverlayTrimStart) {
      el.valOverlayTrimStart.textContent = `${win.trimStart.toFixed(2)}s`;
    }

    if (el.overlayTrimEndSlider) {
      el.overlayTrimEndSlider.min = "0.15";
      el.overlayTrimEndSlider.max = String(Number(win.fullDur.toFixed(2)));
      el.overlayTrimEndSlider.value = String(Number(win.trimEnd.toFixed(2)));
    }
    if (el.valOverlayTrimEnd) {
      el.valOverlayTrimEnd.textContent = `${win.trimEnd.toFixed(2)}s`;
    }

    const fi = Math.max(0, Math.min(5, Number(clip.fade_in) || 0));
    const fo = Math.max(0, Math.min(5, Number(clip.fade_out) || 0));
    if (el.overlayFadeInSlider) el.overlayFadeInSlider.value = String(fi);
    if (el.valOverlayFadeIn) el.valOverlayFadeIn.textContent = `${fi.toFixed(2)}s`;
    if (el.overlayFadeOutSlider) el.overlayFadeOutSlider.value = String(fo);
    if (el.valOverlayFadeOut) el.valOverlayFadeOut.textContent = `${fo.toFixed(2)}s`;

    const maxSlip = Math.max(0, Number((win.fullDur - win.effDur).toFixed(3)));
    if (el.overlaySlipSlider) {
      el.overlaySlipSlider.min = "0";
      el.overlaySlipSlider.max = String(maxSlip);
      el.overlaySlipSlider.value = String(Math.min(maxSlip, win.trimStart));
      el.overlaySlipSlider.disabled = maxSlip < 0.01;
    }
    if (el.valOverlaySlip) {
      el.valOverlaySlip.textContent = `${win.trimStart.toFixed(2)}s`;
    }
  }

  function refreshOverlayInspectorUI() {
    if (!el.overlayAudioInspector) return;
    if (!workingOverlayClips.length) {
      el.overlayAudioInspector.classList.add("hidden");
      refreshOverlayClipSelectOptions();
      return;
    }
    if (!selectedOverlayId || !workingOverlayClips.some((c) => c.id === selectedOverlayId)) {
      selectedOverlayId = workingOverlayClips[0].id;
    }
    el.overlayAudioInspector.classList.remove("hidden");
    refreshOverlayClipSelectOptions();
    const clip = getSelectedOverlayClip();
    if (clip) {
      syncOverlayInspectorFromClip(clip);
    }
  }

  function selectOverlayClip(clipId, scrollTimeline = true) {
    activeEditTrack = "a2";
    selectedOverlayId = clipId;
    timelineCtrl?.setSelectedOverlayClip(clipId, scrollTimeline);
    refreshOverlayInspectorUI();
    const scrollBox = document.querySelector(".inspector-scroll");
    if (scrollBox && scrollBox.scrollTop > 40) {
      scrollBox.scrollTo({ top: 0, behavior: "smooth" });
    }
  }

  function findSplittableOverlayAtPlayhead() {
    const playhead = Number((el.nleVideoMonitor?.currentTime || 0).toFixed(3));
    const sel = getSelectedOverlayClip();
    const checkClip = (c) => {
      if (!c) return false;
      const win = getOverlayEffectiveWindow(c);
      const s = Number(c.start) || 0;
      const e = s + win.effDur;
      return playhead > s + 0.05 && playhead < e - 0.05;
    };
    if (checkClip(sel)) return sel;
    return workingOverlayClips.find(checkClip) || null;
  }

  async function splitSelectedOverlayClipAtPlayhead() {
    if (!currentJob) return;
    const playhead = Number((el.nleVideoMonitor?.currentTime || 0).toFixed(3));
    const clip = findSplittableOverlayAtPlayhead();
    if (!clip) {
      showNotice("Place the playhead strictly inside an A2 clip (≥ 0.05s from edges) to split.");
      return;
    }

    const win = getOverlayEffectiveWindow(clip);
    const clipStart = Number(clip.start) || 0;
    const offset = playhead - clipStart;
    const splitSourceTime = Number((win.trimStart + offset).toFixed(3));
    const origFadeOut = Number(clip.fade_out ?? 0.35);
    const rightId = `ovl_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 7)}`;

    const leftClip = {
      ...clip,
      start: clipStart,
      trim_start: win.trimStart,
      trim_end: splitSourceTime,
      fade_out: Number(Math.min(origFadeOut, 0.05).toFixed(3)),
    };
    const rightClip = {
      id: rightId,
      name: clip.name,
      audio_relpath: clip.audio_relpath,
      start: playhead,
      duration: clip.duration,
      trim_start: splitSourceTime,
      trim_end: clip.trim_end === null || clip.trim_end === undefined ? null : win.trimEnd,
      volume: clip.volume,
      fade_in: 0.05,
      fade_out: origFadeOut,
      muted: Boolean(clip.muted),
      waveform_peaks: Array.isArray(clip.waveform_peaks) ? [...clip.waveform_peaks] : null,
    };

    const nextClips = [];
    for (const item of workingOverlayClips) {
      if (item.id === clip.id) {
        nextClips.push(leftClip, rightClip);
      } else {
        nextClips.push(item);
      }
    }
    nextClips.sort((a, b) => (Number(a.start) || 0) - (Number(b.start) || 0));
    workingOverlayClips = nextClips;
    selectedOverlayId = rightId;
    activeEditTrack = "a2";

    // Persist immediately via PUT so the backend registers rightId before audio pool streams it
    overlaySaveVersion += 1;
    await saveOverlayAudioNow();

    if (currentJob?.overlay_audio_clips) {
      workingOverlayClips = currentJob.overlay_audio_clips.map((c) => ({ ...c }));
      if (!workingOverlayClips.some((c) => c.id === selectedOverlayId)) {
        selectedOverlayId = workingOverlayClips[workingOverlayClips.length - 1]?.id ?? null;
      }
      const synthCount = (currentJob.segments || []).filter((s) => Boolean(s.tts_audio_relpath)).length;
      studioLoadedSignature = `${currentJob.job_id}:${currentJob.stage}:${
        (currentJob.segments || []).length
      }:${synthCount}:${currentJob.custom_voices?.length || 0}:${workingOverlayClips.length}`;
    }

    syncOverlayAudioPool(currentJob.job_id, workingOverlayClips);
    timelineCtrl?.setOverlayClips(workingOverlayClips, selectedOverlayId);
    updateOverlayTrackMeta();
    if (selectedOverlayId) {
      selectOverlayClip(selectedOverlayId, false);
    } else {
      refreshOverlayInspectorUI();
    }
    if (el.nleVideoMonitor) {
      syncOverlayAudioAtTime(el.nleVideoMonitor.currentTime || 0, !el.nleVideoMonitor.paused);
    }
    showNotice(`✂ Split A2 clip at ${formatShortTime(playhead)} — right clip selected`);
  }

  function toggleSelectedOverlayMute() {
    const clip = getSelectedOverlayClip();
    if (!clip) return;
    clip.muted = !Boolean(clip.muted);
    syncOverlayInspectorFromClip(clip);
    refreshOverlayClipSelectOptions();
    timelineCtrl?.renderOverlayAudioTrack();
    if (el.nleVideoMonitor) {
      syncOverlayAudioAtTime(el.nleVideoMonitor.currentTime || 0, !el.nleVideoMonitor.paused);
    }
    scheduleOverlaySave(150);
    showNotice(clip.muted ? `🔇 Muted "${clip.name}"` : `🔊 Unmuted "${clip.name}"`);
  }

  function scheduleOverlaySave(delayMs = 300) {
    if (!currentJob) return;
    if (!["waiting_review", "completed", "failed"].includes(currentJob.stage)) return;
    overlaySaveVersion += 1;
    if (overlaySaveTimer) clearTimeout(overlaySaveTimer);
    if (el.editorSaveNotice) el.editorSaveNotice.textContent = "Saving A2 audio...";
    overlaySaveTimer = setTimeout(() => {
      overlaySaveTimer = null;
      flushOverlaySave();
    }, delayMs);
  }

  async function flushOverlaySave() {
    if (!currentJob || overlaySaveInFlight) return overlaySavePromise;
    overlaySaveInFlight = true;
    const sentVersion = overlaySaveVersion;
    const p = (async () => {
      isLocalSaving = true;
      try {
        const res = await fetch(
          `/api/jobs/${encodeURIComponent(currentJob.job_id)}/overlay-audio`,
          {
            method: "PUT",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ overlay_audio_clips: workingOverlayClips }),
          }
        );
        if (!res.ok) {
          const err = await res.json().catch(() => ({ detail: res.statusText }));
          throw new Error(err.detail || "Failed to save A2 overlay audio");
        }
        const updated = await res.json();
        currentJob = updated;
        overlaySavedVersion = Math.max(overlaySavedVersion, sentVersion);
        if (overlaySaveVersion === sentVersion) {
          showNotice("✓ A2 Music / Sound saved");
        }
      } catch (err) {
        if (el.editorSaveNotice) el.editorSaveNotice.textContent = `A2 save warning: ${err.message}`;
      } finally {
        overlaySaveInFlight = false;
        overlaySavePromise = null;
        setTimeout(() => {
          isLocalSaving = false;
        }, 120);
        if (overlaySaveVersion > sentVersion) {
          scheduleOverlaySave(250);
        }
      }
    })();
    overlaySavePromise = p;
    return p;
  }

  async function saveOverlayAudioNow() {
    if (!currentJob) return;
    if (overlaySaveTimer) {
      clearTimeout(overlaySaveTimer);
      overlaySaveTimer = null;
    }
    if (overlaySavePromise) {
      await overlaySavePromise;
    }
    if (overlaySaveVersion > overlaySavedVersion) {
      await flushOverlaySave();
    }
  }

  function openOverlayAudioPicker() {
    if (!currentJob) {
      alert("Load or create a video project first.");
      return;
    }
    el.overlayAudioFileInput?.click();
  }

  function openExtractVideoAudioPicker() {
    if (!currentJob) {
      alert("Load or create a video project first.");
      return;
    }
    el.extractVideoAudioFileInput?.click();
  }

  async function uploadOverlayAudioFile(file, inputEl, triggerBtn) {
    if (!file || !currentJob) {
      if (inputEl) inputEl.value = "";
      return;
    }
    const dotIdx = file.name.lastIndexOf(".");
    const ext = dotIdx >= 0 ? file.name.slice(dotIdx).toLowerCase() : "";
    if (!ALLOWED_OVERLAY_AUDIO_EXT.has(ext)) {
      alert(
        `Unsupported format "${ext}". Allowed audio/video: .mp3, .wav, .m4a, .ogg, .flac, .aac, .mp4, .mkv, .mov, .webm, .avi`
      );
      if (inputEl) inputEl.value = "";
      return;
    }

    const isVideoSource = ALLOWED_OVERLAY_VIDEO_EXT.has(ext);
    const startSec = Math.max(0, Number(el.nleVideoMonitor?.currentTime) || 0);
    const activeBtn = triggerBtn || el.addOverlayAudioBtn;
    const origBtnText = activeBtn ? activeBtn.textContent : "";

    if (el.addOverlayAudioBtn) el.addOverlayAudioBtn.disabled = true;
    if (el.extractVideoAudioBtn) el.extractVideoAudioBtn.disabled = true;
    if (activeBtn) {
      activeBtn.textContent = isVideoSource ? "🎬 Extracting..." : "🎵 Uploading...";
    }
    showNotice(
      isVideoSource
        ? "Extracting audio from video..."
        : `Uploading "${file.name}" to A2: Music / Sound...`
    );

    try {
      const fd = new FormData();
      fd.append("audio_file", file);
      fd.append("start", startSec.toFixed(3));
      fd.append("volume", "0.30");

      isLocalSaving = true;
      const res = await fetch(
        `/api/jobs/${encodeURIComponent(currentJob.job_id)}/overlay-audio`,
        { method: "POST", body: fd }
      );
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        throw new Error(data.detail || "Overlay audio upload failed");
      }

      currentJob = data;
      clipCacheBuster = Date.now();
      workingOverlayClips = (data.overlay_audio_clips || []).map((c) => ({ ...c }));
      const newest = workingOverlayClips[workingOverlayClips.length - 1] || null;
      selectedOverlayId = newest ? newest.id : null;

      const synthCount = data.segments.filter((s) => Boolean(s.tts_audio_relpath)).length;
      studioLoadedSignature = `${data.job_id}:${data.stage}:${data.segments.length}:${synthCount}:${
        data.custom_voices?.length || 0
      }:${workingOverlayClips.length}`;

      syncOverlayAudioPool(data.job_id, workingOverlayClips);
      timelineCtrl?.setOverlayClips(workingOverlayClips, selectedOverlayId);
      updateOverlayTrackMeta();
      if (selectedOverlayId) {
        selectOverlayClip(selectedOverlayId, true);
      } else {
        refreshOverlayInspectorUI();
      }
      showNotice(
        newest
          ? isVideoSource
            ? `✓ Extracted "${newest.name}" onto A2 at ${formatShortTime(newest.start)}`
            : `✓ Added "${newest.name}" on A2 at ${formatShortTime(newest.start)}`
          : "✓ Music / Sound added to A2"
      );
    } catch (err) {
      alert(`Could not ${isVideoSource ? "extract audio from video" : "add music/sound"}: ${err.message}`);
    } finally {
      if (activeBtn && origBtnText) activeBtn.textContent = origBtnText;
      if (el.addOverlayAudioBtn) el.addOverlayAudioBtn.disabled = false;
      if (el.extractVideoAudioBtn) el.extractVideoAudioBtn.disabled = false;
      if (inputEl) inputEl.value = "";
      setTimeout(() => {
        isLocalSaving = false;
      }, 150);
    }
  }

  on(el.addOverlayAudioBtn, "click", openOverlayAudioPicker);
  on(el.tlAddOverlayAudioBtn, "click", openOverlayAudioPicker);
  on(el.extractVideoAudioBtn, "click", openExtractVideoAudioPicker);

  on(el.overlayAudioFileInput, "change", () => {
    const file = el.overlayAudioFileInput?.files?.[0];
    uploadOverlayAudioFile(file, el.overlayAudioFileInput, el.addOverlayAudioBtn);
  });

  on(el.extractVideoAudioFileInput, "change", () => {
    const file = el.extractVideoAudioFileInput?.files?.[0];
    uploadOverlayAudioFile(file, el.extractVideoAudioFileInput, el.extractVideoAudioBtn);
  });

  on(el.overlayClipSelect, "change", () => {
    const id = el.overlayClipSelect?.value;
    if (id) selectOverlayClip(id, true);
  });

  on(el.overlayAuditionBtn, "click", () => {
    const clip = getSelectedOverlayClip();
    if (!clip || !currentJob) return;
    auditionUrl(
      `/api/jobs/${encodeURIComponent(currentJob.job_id)}/overlay-audio/${encodeURIComponent(
        clip.id
      )}/audio?t=${clipCacheBuster}`
    );
  });

  async function deleteSelectedOverlayClip() {
    const clip = getSelectedOverlayClip();
    if (!clip || !currentJob) return;
    if (el.deleteOverlayAudioBtn) el.deleteOverlayAudioBtn.disabled = true;
    try {
      await saveOverlayAudioNow();
      isLocalSaving = true;
      const res = await fetch(
        `/api/jobs/${encodeURIComponent(currentJob.job_id)}/overlay-audio/${encodeURIComponent(
          clip.id
        )}`,
        { method: "DELETE" }
      );
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        throw new Error(data.detail || "Could not delete overlay clip");
      }
      currentJob = data;
      workingOverlayClips = (data.overlay_audio_clips || []).map((c) => ({ ...c }));
      selectedOverlayId = workingOverlayClips[0]?.id ?? null;

      const synthCount = data.segments.filter((s) => Boolean(s.tts_audio_relpath)).length;
      studioLoadedSignature = `${data.job_id}:${data.stage}:${data.segments.length}:${synthCount}:${
        data.custom_voices?.length || 0
      }:${workingOverlayClips.length}`;

      syncOverlayAudioPool(data.job_id, workingOverlayClips);
      timelineCtrl?.setOverlayClips(workingOverlayClips, selectedOverlayId);
      updateOverlayTrackMeta();
      refreshOverlayInspectorUI();
      showNotice(`🗑 Removed "${clip.name}" from A2`);
    } catch (err) {
      alert(`Delete failed: ${err.message}`);
    } finally {
      if (el.deleteOverlayAudioBtn) el.deleteOverlayAudioBtn.disabled = false;
      setTimeout(() => {
        isLocalSaving = false;
      }, 150);
    }
  }

  on(el.splitOverlayAudioBtn, "click", () => splitSelectedOverlayClipAtPlayhead());
  on(el.tlSplitOverlayAudioBtn, "click", () => splitSelectedOverlayClipAtPlayhead());
  on(el.muteOverlayAudioBtn, "click", () => toggleSelectedOverlayMute());
  on(el.deleteOverlayAudioBtn, "click", () => deleteSelectedOverlayClip());

  function onOverlayInspectorInput(evt) {
    const clip = getSelectedOverlayClip();
    if (!clip) return;
    const src = evt?.target || null;
    const fullDur = Math.max(0.15, Number(clip.duration) || 0.15);

    if (src === el.overlaySlipSlider && el.overlaySlipSlider) {
      const win = getOverlayEffectiveWindow(clip);
      const maxSlip = Math.max(0, fullDur - win.effDur);
      const nextStart = Math.max(0, Math.min(maxSlip, Number(el.overlaySlipSlider.value) || 0));
      const nextEnd = Math.min(fullDur, nextStart + win.effDur);
      clip.trim_start = Number(nextStart.toFixed(3));
      clip.trim_end = nextEnd >= fullDur - 0.01 ? null : Number(nextEnd.toFixed(3));
    } else {
      if ((!src || src === el.overlayStartSlider) && el.overlayStartSlider) {
        clip.start = Number(Math.max(0, Number(el.overlayStartSlider.value) || 0).toFixed(3));
      }
      if ((!src || src === el.overlayVolumeSlider) && el.overlayVolumeSlider) {
        clip.volume = Number(
          Math.max(0, Math.min(2.0, Number(el.overlayVolumeSlider.value) / 100)).toFixed(3)
        );
      }
      if ((!src || src === el.overlayTrimStartSlider) && el.overlayTrimStartSlider) {
        const nextTrimStart = Math.max(
          0,
          Math.min(fullDur - 0.15, Number(el.overlayTrimStartSlider.value) || 0)
        );
        clip.trim_start = Number(nextTrimStart.toFixed(3));
        const curEnd =
          clip.trim_end === null || clip.trim_end === undefined ? fullDur : Number(clip.trim_end);
        if (curEnd <= clip.trim_start + 0.15) {
          const bumpedEnd = Math.min(fullDur, clip.trim_start + 0.15);
          clip.trim_end = bumpedEnd >= fullDur - 0.01 ? null : Number(bumpedEnd.toFixed(3));
        }
      }
      if ((!src || src === el.overlayTrimEndSlider) && el.overlayTrimEndSlider) {
        const rawEnd = Number(el.overlayTrimEndSlider.value) || fullDur;
        const clampedEnd = Math.max(
          (Number(clip.trim_start) || 0) + 0.15,
          Math.min(fullDur, rawEnd)
        );
        clip.trim_end = clampedEnd >= fullDur - 0.01 ? null : Number(clampedEnd.toFixed(3));
      }
      if ((!src || src === el.overlayFadeInSlider) && el.overlayFadeInSlider) {
        clip.fade_in = Number(Math.max(0, Math.min(5, Number(el.overlayFadeInSlider.value) || 0)).toFixed(3));
      }
      if ((!src || src === el.overlayFadeOutSlider) && el.overlayFadeOutSlider) {
        clip.fade_out = Number(
          Math.max(0, Math.min(5, Number(el.overlayFadeOutSlider.value) || 0)).toFixed(3)
        );
      }
    }

    syncOverlayInspectorFromClip(clip);
    refreshOverlayClipSelectOptions();
    timelineCtrl?.renderOverlayAudioTrack();
    if (el.nleVideoMonitor) {
      syncOverlayAudioAtTime(el.nleVideoMonitor.currentTime || 0, !el.nleVideoMonitor.paused);
    }
    scheduleOverlaySave(280);
  }

  [
    el.overlayStartSlider,
    el.overlayVolumeSlider,
    el.overlayTrimStartSlider,
    el.overlayTrimEndSlider,
    el.overlayFadeInSlider,
    el.overlayFadeOutSlider,
    el.overlaySlipSlider,
  ].forEach((slider) => on(slider, "input", onOverlayInspectorInput));

  on(el.overlayMuteBtn, "click", () => {
    overlayMuted = !overlayMuted;
    if (overlayMuted) overlaySolo = false;
    syncTrackButtonsUI();
  });
  on(el.overlaySoloBtn, "click", () => {
    overlaySolo = !overlaySolo;
    if (overlaySolo) overlayMuted = false;
    syncTrackButtonsUI();
  });

  on(el.remixOverlaySoundBtn, "click", async () => {
    if (!currentJob) return;
    const origLabel = el.remixOverlaySoundBtn.textContent || "⚡ Apply Sound & Update .MP4";
    el.remixOverlaySoundBtn.disabled = true;
    el.remixOverlaySoundBtn.textContent = "⚡ Mixing Sound...";
    const prevDubbedTime = Number(el.dubbedVideoPlayer?.currentTime) || 0;
    stopAllAudioAndVideo();
    releaseDubbedVideoHandles();
    showNotice("⚡ Running fast Stage 5 audio mix (skipping Stage 4 TTS)...");

    try {
      await saveOverlayAudioNow();
      if (liveSaveVersion > lastSavedVersion && workingSegments.length > 0) {
        await saveJobEditsNow(false);
      }

      isLocalSaving = true;
      const res = await fetch(
        `/api/jobs/${encodeURIComponent(currentJob.job_id)}/remix-sound`,
        { method: "POST" }
      );
      const updatedJob = await res.json().catch(() => ({}));
      if (!res.ok) {
        throw new Error(updatedJob.detail || "Fast Stage 5 sound remix failed");
      }

      currentJob = updatedJob;
      const freshBust = Date.now();
      clipCacheBuster = freshBust;

      // Refresh download links & Master preview player with fresh cache-busting timestamp
      const baseMedia = `/api/jobs/${encodeURIComponent(updatedJob.job_id)}/media`;
      const isInstrumentalOnly = Boolean(updatedJob.options?.remove_vocals_only);
      el.exportBarActions?.classList.remove("hidden");
      if (el.downloadMp4Btn && !isInstrumentalOnly) {
        el.downloadMp4Btn.classList.remove("hidden");
        el.downloadMp4Btn.href = `${baseMedia}/dubbed_video?download=true&t=${freshBust}`;
      }
      if (el.downloadInstrumentalMp4Btn && updatedJob.artifacts?.instrumental_mp4) {
        el.downloadInstrumentalMp4Btn.classList.remove("hidden");
        el.downloadInstrumentalMp4Btn.href = `${baseMedia}/instrumental_mp4?download=true&t=${freshBust}`;
      }

      if (el.dubbedVideoPlayer) {
        const targetArtifact =
          isInstrumentalOnly && updatedJob.artifacts?.instrumental_mp4
            ? "instrumental_mp4"
            : "dubbed_video";
        el.dubbedVideoPlayer.src = `${baseMedia}/${targetArtifact}?t=${freshBust}`;
        el.dubbedVideoPlayer.load();
        if (prevDubbedTime > 0.1) {
          el.dubbedVideoPlayer.addEventListener(
            "loadedmetadata",
            () => {
              try {
                el.dubbedVideoPlayer.currentTime = Math.min(
                  prevDubbedTime,
                  Math.max(0, (el.dubbedVideoPlayer.duration || prevDubbedTime) - 0.1)
                );
              } catch (_) {}
            },
            { once: true }
          );
        }
      }

      previewLoadedKey = `${updatedJob.job_id}:${updatedJob.updated_at}:${
        isInstrumentalOnly ? "inst" : "dub"
      }`;
      const synthCount = (updatedJob.segments || []).filter((s) => Boolean(s.tts_audio_relpath)).length;
      studioLoadedSignature = `${updatedJob.job_id}:${updatedJob.stage}:${
        (updatedJob.segments || []).length
      }:${synthCount}:${updatedJob.custom_voices?.length || 0}:${
        (updatedJob.overlay_audio_clips || []).length
      }`;

      renderJobState(updatedJob);
      refreshRecentJobsList();
      showNotice("⚡ Sound applied & .MP4 updated!");
    } catch (err) {
      alert(`Could not remix sound: ${err.message}`);
    } finally {
      el.remixOverlaySoundBtn.disabled = false;
      el.remixOverlaySoundBtn.textContent = origLabel;
      setTimeout(() => {
        isLocalSaving = false;
      }, 200);
    }
  });

  // ================= 1-CLICK INSTRUMENTAL .MP4 EXPORT (NLE TOOLBAR) =================
  function triggerBrowserDownload(url) {
    const a = document.createElement("a");
    a.href = url;
    a.download = "";
    a.style.display = "none";
    document.body.appendChild(a);
    a.click();
    setTimeout(() => a.remove(), 1000);
  }

  on(el.exportInstrumentalBtn, "click", async () => {
    if (!currentJob) return;
    const origLabel = el.exportInstrumentalBtn.textContent;
    el.exportInstrumentalBtn.disabled = true;
    el.exportInstrumentalBtn.textContent = "🎵 Exporting...";
    showNotice("🎵 Muxing vocal-free instrumental .MP4...");
    try {
      const res = await fetch(
        `/api/jobs/${encodeURIComponent(currentJob.job_id)}/export-instrumental`,
        { method: "POST" }
      );
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        throw new Error(data.detail || "Instrumental export failed");
      }
      if (data.job) {
        currentJob = data.job;
        if (currentJob.stage === "completed") {
          const bust = encodeURIComponent(currentJob.updated_at || Date.now());
          const base = `/api/jobs/${encodeURIComponent(currentJob.job_id)}/media`;
          if (el.downloadInstrumentalMp4Btn) {
            el.downloadInstrumentalMp4Btn.classList.remove("hidden");
            el.downloadInstrumentalMp4Btn.href = `${base}/instrumental_mp4?download=true&t=${bust}`;
          }
          if (el.downloadInstrumentalWavBtn) {
            el.downloadInstrumentalWavBtn.classList.remove("hidden");
            el.downloadInstrumentalWavBtn.href = `${base}/instrumental_wav?download=true&t=${bust}`;
          }
        }
      }
      const cacheBust = encodeURIComponent(Date.now());
      const dlUrl = data.download_url
        ? `${data.download_url}${data.download_url.includes("?") ? "&" : "?"}t=${cacheBust}`
        : `/api/jobs/${encodeURIComponent(currentJob.job_id)}/media/instrumental_mp4?download=true&t=${cacheBust}`;
      triggerBrowserDownload(dlUrl);
      showNotice("✓ Vocal-free Instrumental .MP4 ready & downloading!");
    } catch (err) {
      alert(`Could not export instrumental video: ${err.message}`);
    } finally {
      el.exportInstrumentalBtn.disabled = false;
      el.exportInstrumentalBtn.textContent = origLabel;
    }
  });

  // ================= SIDE-BY-SIDE MASTER MP4 COMPARISON DRAWER =================
  function loadMasterComparisonVideos(job) {
    if (!el.originalVideoPlayer || !el.dubbedVideoPlayer) return;
    const isInstrumentalOnly = Boolean(job?.options?.remove_vocals_only);
    const cacheBust = encodeURIComponent(job.updated_at || Date.now());
    const baseMedia = `/api/jobs/${encodeURIComponent(job.job_id)}/media`;
    el.originalVideoPlayer.src = `${baseMedia}/original_video?t=${cacheBust}`;
    const targetArtifact =
      isInstrumentalOnly && job.artifacts?.instrumental_mp4 ? "instrumental_mp4" : "dubbed_video";
    el.dubbedVideoPlayer.src = `${baseMedia}/${targetArtifact}?t=${cacheBust}`;

    if (el.previewHeading) {
      el.previewHeading.textContent = isInstrumentalOnly
        ? "Original Video vs. Vocal-Free Instrumental Video (.MP4)"
        : "Original Video (ZH / EN) vs. Final Rendered Khmer Dub (.MP4)";
    }
    if (el.dubbedPlayerLabel) {
      el.dubbedPlayerLabel.textContent = isInstrumentalOnly
        ? "Vocal-Free Instrumental Video (BGM & SFX Only)"
        : "Rendered Khmer Dubbed Video (Preserved BGM/SFX + Subtitles)";
    }
    abDrawerHearingDub = true;
    applyAbDrawerRouting();
  }

  function applyAbDrawerRouting() {
    const isInstrumentalOnly = Boolean(currentJob?.options?.remove_vocals_only);
    const targetLabel = isInstrumentalOnly ? "Instrumental" : "Khmer Dub";
    const altLabel = isInstrumentalOnly ? "Instrumental" : "Khmer";
    if (el.originalVideoPlayer) el.originalVideoPlayer.muted = abDrawerHearingDub;
    if (el.dubbedVideoPlayer) el.dubbedVideoPlayer.muted = !abDrawerHearingDub;
    if (abDrawerHearingDub) {
      if (el.abAudioToggleBtn) {
        el.abAudioToggleBtn.textContent = `🔊 Hearing: ${targetLabel} (Click for Original)`;
      }
      if (el.origAudioBadge) {
        el.origAudioBadge.textContent = "Muted";
        el.origAudioBadge.className = "pill pill-neutral";
      }
      if (el.dubAudioBadge) {
        el.dubAudioBadge.textContent = "Active Audio";
        el.dubAudioBadge.className = "pill pill-accent";
      }
    } else {
      if (el.abAudioToggleBtn) {
        el.abAudioToggleBtn.textContent = `🔊 Hearing: Original Audio (Click for ${altLabel})`;
      }
      if (el.origAudioBadge) {
        el.origAudioBadge.textContent = "Active Audio";
        el.origAudioBadge.className = "pill pill-accent";
      }
      if (el.dubAudioBadge) {
        el.dubAudioBadge.textContent = "Muted";
        el.dubAudioBadge.className = "pill pill-neutral";
      }
    }
  }

  on(el.toggleAbDrawerBtn, "click", () => el.previewSection?.classList.toggle("hidden"));
  on(el.closeAbDrawerBtn, "click", () => {
    el.originalVideoPlayer?.pause();
    el.dubbedVideoPlayer?.pause();
    el.previewSection?.classList.add("hidden");
  });
  on(el.abAudioToggleBtn, "click", () => {
    abDrawerHearingDub = !abDrawerHearingDub;
    applyAbDrawerRouting();
  });
  on(el.syncPlayBtn, "click", () => {
    if (!el.dubbedVideoPlayer || !el.originalVideoPlayer) return;
    const bothPaused = el.dubbedVideoPlayer.paused && el.originalVideoPlayer.paused;
    if (bothPaused) {
      abSyncActive = true;
      el.originalVideoPlayer.currentTime = el.dubbedVideoPlayer.currentTime;
      applyAbDrawerRouting();
      Promise.all([
        el.originalVideoPlayer.play().catch(() => {}),
        el.dubbedVideoPlayer.play().catch(() => {}),
      ]);
      el.syncPlayBtn.textContent = "⏸ Pause Both";
    } else {
      abSyncActive = false;
      el.originalVideoPlayer.pause();
      el.dubbedVideoPlayer.pause();
      el.syncPlayBtn.textContent = "▶ Sync Play Both";
    }
  });
  on(el.dubbedVideoPlayer, "seeked", () => {
    if (
      abSyncActive &&
      el.originalVideoPlayer &&
      Math.abs(el.originalVideoPlayer.currentTime - el.dubbedVideoPlayer.currentTime) > 0.15
    ) {
      el.originalVideoPlayer.currentTime = el.dubbedVideoPlayer.currentTime;
    }
  });
  on(el.dubbedVideoPlayer, "pause", () => {
    if (abSyncActive) {
      el.originalVideoPlayer?.pause();
      abSyncActive = false;
    }
    if (el.syncPlayBtn) el.syncPlayBtn.textContent = "▶ Sync Play Both";
  });

  // Boot Studio
  try {
    initTimeline();
  } catch (err) {
    console.error("initTimeline error:", err);
  }
  loadSystemHealth();
  loadBuiltinVoicePresets();
  refreshRecentJobsList();
})();