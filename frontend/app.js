/**
 * KhmerDub Studio (`中文 / EN ⇄ ខ្មែរ`) — NLE Studio Controller (`app.js`)
 *
 * Coordinates:
 * - Bilingual video upload (Auto / Mandarin Chinese / English) & tone presets
 * - Live WebSocket + HTTP polling progress telemetry
 * - Left Panel: Script, Multi-Voice Selector (Clone / Khmer Presets / Custom Upload), Prosody Sliders & Single-Clip Regen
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

  // Studio State
  let selectedFile = null;
  let currentJob = null;
  let workingSegments = [];
  let selectedSegId = null;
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

  // NLE Monitor & Track Mixer State
  let monitorHearingDub = true; // true = Khmer Dub Mix, false = Original Video Audio
  let showMonitorSubtitles = true;
  let vocalsMuted = false;
  let vocalsSolo = false;
  let vocalsVolume = 1.0;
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

  // Live Auto-Save State
  let liveSaveVersion = 0;
  let liveSaveTimer = null;
  let liveSaveInFlight = false;
  let isLocalSaving = false;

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
    translationToneSelect: $("translationToneSelect"),
    modeCards: document.querySelectorAll(".mode-card"),
    optPauseReview: $("optPauseReview"),
    optBurnSubtitles: $("optBurnSubtitles"),
    optBgmDucking: $("optBgmDucking"),
    startPipelineBtn: $("startPipelineBtn"),

    // Telemetry
    progressSection: $("progressSection"),
    jobTitleHeading: $("jobTitleHeading"),
    detectedLangBadge: $("detectedLangBadge"),
    exportBarActions: $("exportBarActions"),
    toggleAbDrawerBtn: $("toggleAbDrawerBtn"),
    downloadMp4Btn: $("downloadMp4Btn"),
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
    syncPlayBtn: $("syncPlayBtn"),
    abAudioToggleBtn: $("abAudioToggleBtn"),
    closeAbDrawerBtn: $("closeAbDrawerBtn"),
    origAudioBadge: $("origAudioBadge"),
    dubAudioBadge: $("dubAudioBadge"),
    originalVideoPlayer: $("originalVideoPlayer"),
    dubbedVideoPlayer: $("dubbedVideoPlayer"),

    // NLE Studio Master Bar & Drawers
    nleStudioSection: $("nleStudioSection"),
    editorTtsMode: $("editorTtsMode"),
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
    approveSynthesizeBtn: $("approveSynthesizeBtn"),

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
    voiceTabs: document.querySelectorAll(".vtab"),
    vpanelClone: $("vpanelClone"),
    vpanelPreset: $("vpanelPreset"),
    vpanelCustom: $("vpanelCustom"),
    inspCloneSpeakerSelect: $("inspCloneSpeakerSelect"),
    auditionCloneBtn: $("auditionCloneBtn"),
    inspPresetSelect: $("inspPresetSelect"),
    auditionPresetBtn: $("auditionPresetBtn"),
    inspPresetDesc: $("inspPresetDesc"),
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
    tlBgmWaveformCanvas: $("tlBgmWaveformCanvas"),
    tlSubtitlesLane: $("tlSubtitlesLane"),
    timelinePlayhead: $("timelinePlayhead"),

    // Hidden Audio Players
    auditionAudioPlayer: $("auditionAudioPlayer"),
    nleBgmAudio: $("nleBgmAudio"),
    nleClipAudio: $("nleClipAudio"),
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

  function formatFrameTimecode(sec, fps = 30) {
    const safeSec = Math.max(0, Number(sec) || 0);
    const safeFps = Math.max(1, Math.round(fps || 30));
    const totalFrames = Math.floor(safeSec * safeFps + 1e-4);
    const frames = totalFrames % safeFps;
    const totalSecs = Math.floor(totalFrames / safeFps);
    const s = totalSecs % 60;
    const m = Math.floor(totalSecs / 60) % 60;
    const h = Math.floor(totalSecs / 3600);
    return `${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")}:${String(s).padStart(
      2,
      "0"
    )}:${String(frames).padStart(2, "0")}`;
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
    el.editorSaveNotice.textContent = msg;
    setTimeout(() => {
      if (el.editorSaveNotice.textContent === msg) {
        el.editorSaveNotice.textContent = "";
      }
    }, 3500);
  }

  // ================= INIT TIMELINE INSTANCE =================
  function initTimeline() {
    timelineCtrl = new window.NLETimeline({
      viewport: el.timelineViewport,
      stage: el.timelineStage,
      rulerCanvas: el.timelineRulerCanvas,
      rulerRow: el.timelineRulerRow,
      filmstripLane: el.tlFilmstripLane,
      voiceClipsLane: el.tlVoiceClipsLane,
      bgmCanvas: el.tlBgmWaveformCanvas,
      subtitlesLane: el.tlSubtitlesLane,
      playheadEl: el.timelinePlayhead,
      onSelectSegment: (segId) => {
        selectSegment(segId, false);
      },
      onSegmentTimingChanged: (seg, isFinal) => {
        if (seg.id === selectedSegId) {
          el.inspStartInput.value = Number(seg.start).toFixed(2);
          el.inspEndInput.value = Number(seg.end).toFixed(2);
          refreshInspectorDurationFit();
          syncLoopClipVisual();
        }
        updateMonitorSubtitleOverlay(el.nleVideoMonitor.currentTime);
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
        updateMonitorSubtitleOverlay(el.nleVideoMonitor.currentTime);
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
        updateMonitorSubtitleOverlay(el.nleVideoMonitor.currentTime);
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
        wasPlayingBeforeScrub = !el.nleVideoMonitor.paused;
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
        el.tlZoomSlider.value = String(px);
      },
    });
  }

  // ================= BOOT: HEALTH, PRESETS & RECENT JOBS =================
  async function loadSystemHealth() {
    try {
      const res = await fetch("/api/health");
      if (!res.ok) return;
      const data = await res.json();
      if (data.khmer_syllables_per_sec) syllablesPerSec = data.khmer_syllables_per_sec;
      if (data.max_upload_size_mb) maxUploadSizeMb = data.max_upload_size_mb;
      if (data.default_tts_mode) applySelectedModeCard(data.default_tts_mode);
      if (data.default_source_language) el.sourceLangSelect.value = data.default_source_language;
      if (data.default_translation_tone) el.translationToneSelect.value = data.default_translation_tone;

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
      const llmReady = Boolean(
        data.providers_configured?.gemini || data.providers_configured?.openai_compatible
      );
      const llmLabel = data.llm_status_label || (llmReady ? "Ready" : "Set Key");
      badges.push(
        `<span class="pill ${llmReady ? "pill-ok" : "pill-warn"}">LLM: ${escapeHtml(
          llmLabel
        )}</span>`
      );
      if (data.voice_presets_count) {
        badges.push(`<span class="pill pill-accent">${data.voice_presets_count} Khmer Voices</span>`);
      }
      el.healthBadges.innerHTML = badges.join("");
    } catch (_) {
      el.healthBadges.innerHTML = `<span class="pill pill-warn">Backend Offline</span>`;
    }
  }

  async function loadBuiltinVoicePresets() {
    try {
      const res = await fetch("/api/voice-presets");
      if (!res.ok) return;
      voicePresets = await res.json();
      populatePresetDropdown();
    } catch (_) {}
  }

  function populatePresetDropdown() {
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
    const val = el.inspPresetSelect.value || "";
    const pid = val.startsWith("preset:") ? val.slice(7) : "";
    const found = voicePresets.find((p) => p.id === pid);
    el.inspPresetDesc.textContent = found
      ? `${found.description} (${found.gender} • Default: ${found.default_emotion})`
      : "";
  }

  async function refreshRecentJobsList() {
    try {
      const res = await fetch("/api/jobs");
      if (!res.ok) return;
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
    } catch (_) {}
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
      el.videoFileInput.value = "";
      el.dropZoneEmpty.classList.remove("hidden");
      el.dropZoneSelected.classList.add("hidden");
      el.startPipelineBtn.disabled = true;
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
    el.selectedFileName.textContent = file.name;
    el.selectedFileMeta.textContent = `${formatBytes(file.size)} • Ready for KhmerDub NLE Pipeline`;
    el.dropZoneEmpty.classList.add("hidden");
    el.dropZoneSelected.classList.remove("hidden");
    el.startPipelineBtn.disabled = false;
  }

  el.dropZone.addEventListener("click", (e) => {
    if (e.target === el.clearFileBtn) return;
    el.videoFileInput.click();
  });

  el.dropZone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      el.videoFileInput.click();
    }
  });

  el.videoFileInput.addEventListener("change", () => {
    if (el.videoFileInput.files?.[0]) setSelectedVideoFile(el.videoFileInput.files[0]);
  });

  el.clearFileBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    setSelectedVideoFile(null);
  });

  ["dragenter", "dragover"].forEach((evt) =>
    el.dropZone.addEventListener(evt, (e) => {
      e.preventDefault();
      el.dropZone.classList.add("drag-over");
    })
  );
  ["dragleave", "drop"].forEach((evt) =>
    el.dropZone.addEventListener(evt, (e) => {
      e.preventDefault();
      el.dropZone.classList.remove("drag-over");
    })
  );
  el.dropZone.addEventListener("drop", (e) => {
    if (e.dataTransfer?.files?.[0]) setSelectedVideoFile(e.dataTransfer.files[0]);
  });

  el.modeCards.forEach((card) => {
    card.addEventListener("click", () => applySelectedModeCard(card.dataset.mode));
  });

  el.uploadForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!selectedFile) return;

    const selectedMode =
      document.querySelector('input[name="tts_mode"]:checked')?.value || "local_voxcpm2";

    const formData = new FormData();
    formData.append("video", selectedFile);
    formData.append("source_language", el.sourceLangSelect.value);
    formData.append("translation_tone", el.translationToneSelect.value);
    formData.append("tts_mode", selectedMode);
    formData.append("pause_for_review", String(el.optPauseReview.checked));
    formData.append("burn_subtitles", String(el.optBurnSubtitles.checked));
    formData.append("bgm_ducking", String(el.optBgmDucking.checked));

    el.startPipelineBtn.disabled = true;
    el.startPipelineBtn.textContent = "Uploading Source Video...";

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
      el.startPipelineBtn.disabled = !selectedFile;
      el.startPipelineBtn.textContent = "🚀 Start 5-Stage Khmer Dubbing Pipeline";
    }
  });

  function resetProjectViewCaches() {
    if (liveSaveTimer) {
      clearTimeout(liveSaveTimer);
      liveSaveTimer = null;
    }
    timelineLoadedForJobId = "";
    studioLoadedSignature = "";
    previewLoadedKey = "";
    workingSegments = [];
    selectedSegId = null;
    clipPreviewBounds = null;
    loopSelectedClip = false;
    videoTrimStart = 0;
    videoTrimEnd = null;
    videoCuts = [];
    el.transportLoopClipBtn?.classList.remove("active");
  }

  el.recentJobsSelect.addEventListener("change", async () => {
    const jobId = el.recentJobsSelect.value;
    if (!jobId) return;
    const res = await fetch(`/api/jobs/${encodeURIComponent(jobId)}`);
    if (res.ok) {
      const job = await res.json();
      resetProjectViewCaches();
      activateJobTracking(job);
    }
  });

  el.retryJobBtn?.addEventListener("click", async () => {
    if (!currentJob) return;
    el.retryJobBtn.disabled = true;
    try {
      const res = await fetch(`/api/jobs/${encodeURIComponent(currentJob.job_id)}/retry`, { method: "POST" });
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

  el.newJobBtn.addEventListener("click", () => {
    teardownTracking();
    currentJob = null;
    resetProjectViewCaches();
    el.uploadSection.classList.remove("hidden");
    el.progressSection.classList.add("hidden");
    el.nleStudioSection.classList.add("hidden");
    el.previewSection.classList.add("hidden");
    el.recentJobsSelect.value = "";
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
    el.transportPlayBtn.textContent = "▶ Play";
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
        el.wsStatusIndicator.textContent = "Live";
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
        el.wsStatusIndicator.textContent = "Sync";
      };
    } catch (_) {
      el.wsStatusIndicator.textContent = "Sync";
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

    el.uploadSection.classList.add("hidden");
    el.progressSection.classList.remove("hidden");

    el.jobTitleHeading.textContent = job.original_filename;
    el.jobIdBadge.textContent = `#${job.job_id}`;
    el.progressFill.style.width = `${job.progress_pct}%`;
    el.progressStatusText.textContent = job.status_message;
    el.progressPctText.textContent = `${job.progress_pct.toFixed(1)}%`;

    const detLang = job.options?.detected_language;
    if (detLang) {
      el.detectedLangBadge.classList.remove("hidden");
      el.detectedLangBadge.textContent =
        detLang === "zh" ? "Detected: 中文 Mandarin" : "Detected: English (EN)";
    } else {
      el.detectedLangBadge.classList.add("hidden");
    }

    if (job.stage === "failed" && job.error_detail) {
      el.errorBanner.classList.remove("hidden");
      el.errorDetailText.textContent = job.error_detail;
    } else {
      el.errorBanner.classList.add("hidden");
    }

    updateStepperVisuals(job.stage);

    // Export toolbar once completed
    if (job.stage === "completed" && job.artifacts?.dubbed_video) {
      el.exportBarActions.classList.remove("hidden");
      const baseMedia = `/api/jobs/${encodeURIComponent(job.job_id)}/media`;
      el.downloadMp4Btn.href = `${baseMedia}/dubbed_video?download=true`;
      el.downloadSrtBtn.href = `${baseMedia}/srt?download=true`;
      el.downloadJsonBtn.href = `${baseMedia}/script_json?download=true`;

      const pKey = `${job.job_id}:${job.updated_at}`;
      if (previewLoadedKey !== pKey) {
        loadMasterComparisonVideos(job);
        previewLoadedKey = pKey;
        refreshRecentJobsList();
      }
    } else {
      el.exportBarActions.classList.add("hidden");
      el.previewSection.classList.add("hidden");
    }

    // NLE Multi-Track Studio Availability
    const hasSegments = Array.isArray(job.segments) && job.segments.length > 0;
    const canOpenStudio =
      hasSegments && ["waiting_review", "completed", "failed"].includes(job.stage);

    if (canOpenStudio) {
      el.nleStudioSection.classList.remove("hidden");
      el.approveSynthesizeBtn.textContent =
        job.stage === "completed" ? "↻ Re-Render Dubbed Video" : "✨ Render Dubbed Video";

      // Rebuild NLE Studio when job changes or segment synthesis status updates
      const synthCount = job.segments.filter((s) => Boolean(s.tts_audio_relpath)).length;
      const sig = `${job.job_id}:${job.stage}:${job.segments.length}:${synthCount}:${job.custom_voices?.length || 0}`;
      if (studioLoadedSignature !== sig && !isLocalSaving) {
        studioLoadedSignature = sig;
        hydrateNleStudio(job);
      }
    } else {
      el.nleStudioSection.classList.add("hidden");
    }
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

    el.editorTtsMode.value = job.options?.tts_mode || "local_voxcpm2";
    el.editorBurnSubs.checked = Boolean(job.options?.burn_subtitles ?? true);
    el.editorBgmDuck.checked = Boolean(job.options?.bgm_ducking ?? true);
    el.editorSrtDownloadBtn.href = `/api/jobs/${encodeURIComponent(
      job.job_id
    )}/media/srt?download=true`;

    bgmVolume = typeof job.options?.bgm_volume === "number" ? job.options.bgm_volume : 0.92;
    bgmMuted = Boolean(job.options?.bgm_muted);
    vocalsVolume = typeof job.options?.vocals_volume === "number" ? job.options.vocals_volume : 1.0;
    vocalsMuted = Boolean(job.options?.vocals_muted);
    videoTrimStart = typeof job.options?.video_trim_start === "number" ? job.options.video_trim_start : 0;
    videoTrimEnd =
      typeof job.options?.video_trim_end === "number" && job.options.video_trim_end > 0
        ? job.options.video_trim_end
        : null;
    videoCuts = Array.isArray(job.options?.video_cuts)
      ? job.options.video_cuts.map((c) => ({ start: Number(c.start) || 0, end: Number(c.end) || 0 }))
      : [];

    el.bgmVolSlider.value = String(Math.round(bgmVolume * 100));
    el.bgmVolLabel.textContent = `${Math.round(bgmVolume * 100)}%`;
    el.vocalsVolSlider.value = String(Math.round(vocalsVolume * 100));
    el.vocalsVolLabel.textContent = `${Math.round(vocalsVolume * 100)}%`;
    syncTrackButtonsUI();

    const fps = job.video_fps || 30;
    const dur = job.video_duration_sec || 0;
    const resLabel =
      job.video_width > 0
        ? `${job.video_width}×${job.video_height} • ${Math.round(fps)}fps`
        : `${Math.round(fps)}fps`;
    el.monitorResBadge.textContent = resLabel;
    el.monitorTimecodeCur.textContent = formatShortTime(el.nleVideoMonitor.currentTime || 0);
    el.monitorTimecodeTotal.textContent = formatShortTime(dur);

    // Load Monitor Video & BGM Stem once per job
    const videoSrc = `/api/jobs/${encodeURIComponent(job.job_id)}/media/original_video`;
    if (!el.nleVideoMonitor.getAttribute("src") || !el.nleVideoMonitor.src.includes(job.job_id)) {
      stopAllAudioAndVideo();
      el.nleVideoMonitor.src = videoSrc;
      el.nleVideoMonitor.playbackRate = playbackRate;
      if (job.artifacts?.background_wav) {
        el.nleBgmAudio.src = `/api/jobs/${encodeURIComponent(job.job_id)}/media/background_wav`;
        el.nleBgmAudio.playbackRate = playbackRate;
      } else {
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

    timelineCtrl.setProjectData({
      durationSec: dur || 30,
      fps,
      segments: workingSegments,
      speakers: job.speakers || [],
      bgmVolume,
      bgmMuted,
      vocalsMuted,
      selectedSegId,
      videoTrimStart,
      videoTrimEnd,
      videoCuts,
    });
    updateVideoEditBadges();

    if (selectedSegId !== null) {
      selectSegment(selectedSegId, false);
    }
    updateMonitorSubtitleOverlay(el.nleVideoMonitor.currentTime || 0);

    // Fetch filmstrip thumbnails & real BGM waveform envelope asynchronously
    if (timelineLoadedForJobId !== job.job_id) {
      timelineLoadedForJobId = job.job_id;
      try {
        const tlRes = await fetch(`/api/jobs/${encodeURIComponent(job.job_id)}/timeline`);
        if (tlRes.ok && currentJob?.job_id === job.job_id) {
          const tlData = await tlRes.json();
          timelineCtrl.setProjectData({
            durationSec: tlData.duration_sec || job.video_duration_sec || 30,
            filmstripFrames: tlData.filmstrip_frames || [],
            backgroundPeaks: tlData.background_peaks || [],
          });
        }
      } catch (_) {}
    }
  }

  function renderSpeakersDrawer(job) {
    const presetOpts = voicePresets
      .map(
        (p) =>
          `<option value="preset:${escapeHtml(p.id)}">Preset: ${escapeHtml(p.name)} (${escapeHtml(
            p.km_name || p.gender
          )})</option>`
      )
      .join("");
    const customOpts = (job.custom_voices || [])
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
              <option value="clone" ${curDefault === "clone" ? "selected" : ""}>Original Speaker Clone (${escapeHtml(
          spk.speaker_id
        )})</option>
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
        sel.value = spk.default_voice_profile;
      }
      sel.addEventListener("change", () => {
        if (spk) spk.default_voice_profile = sel.value;
        workingSegments.forEach((seg) => {
          if (seg.speaker_id === spkId) {
            seg.voice_profile = sel.value;
          }
        });
        timelineCtrl.renderVoiceAndSubtitleTracks();
        if (getSelectedSegment()?.speaker_id === spkId) {
          populateInspectorVoiceControls(getSelectedSegment());
        }
        showNotice(`Assigned voice to ${spk?.label || spkId}`);
        scheduleLiveSave(350);
      });
    });
  }

  function populateSpeakerDropdowns(job) {
    const html = (job.speakers || [])
      .map(
        (spk) =>
          `<option value="${escapeHtml(spk.speaker_id)}">${escapeHtml(spk.label)} (${escapeHtml(
            spk.speaker_id
          )})</option>`
      )
      .join("");
    el.inspSpeakerSelect.innerHTML = html;

    const cloneHtml =
      `<option value="clone">Match Assigned Speaker (Auto Clone)</option>` +
      (job.speakers || [])
        .map(
          (spk) =>
            `<option value="clone:${escapeHtml(spk.speaker_id)}">Clone ${escapeHtml(
              spk.label
            )} (${escapeHtml(spk.speaker_id)})</option>`
        )
        .join("");
    el.inspCloneSpeakerSelect.innerHTML = cloneHtml;
  }

  function populateCustomVoicesDropdown(job) {
    const list = job.custom_voices || [];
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
      row.addEventListener("click", () => {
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
    selectedSegId = Number(segId);
    const seg = getSelectedSegment();
    if (!seg) return;

    el.inspectorSegSelect.value = String(seg.id);
    timelineCtrl.setSelectedSegment(seg.id, scrollTimeline);

    el.inspStartInput.value = Number(seg.start).toFixed(2);
    el.inspEndInput.value = Number(seg.end).toFixed(2);
    el.inspSpeakerSelect.value = seg.speaker_id;

    const lang = (seg.source_lang || "zh").toUpperCase();
    el.inspSourceLangBadge.textContent = lang;
    el.inspSourceText.textContent = seg.source_text || seg.zh_text || "";
    el.inspKhmerTextarea.value = seg.km_text || "";

    populateInspectorVoiceControls(seg);

    el.inspEmotionSelect.value = seg.emotion || "Neutral";
    el.sliderPitch.value = String(seg.pitch_semitones ?? 0);
    el.sliderSpeed.value = String(seg.speed ?? 1.0);
    el.sliderExpress.value = String(seg.expressiveness ?? 0.5);
    el.sliderGain.value = String(seg.gain_db ?? 0);
    el.inspFadeIn.value = Number(seg.fade_in_sec ?? 0.015).toFixed(3);
    el.inspFadeOut.value = Number(seg.fade_out_sec ?? 0.02).toFixed(3);

    refreshProsodyReadouts();
    refreshInspectorDurationFit();
    refreshQuickScriptTable();
    syncLoopClipVisual();

    el.previewClipBtn.disabled = !seg.tts_audio_relpath && !seg.aligned_audio_relpath;
  }

  function populateInspectorVoiceControls(seg) {
    const vp = String(seg.voice_profile || "clone");
    let activeTab = "clone";
    if (vp.startsWith("preset:")) {
      activeTab = "preset";
      if (Array.from(el.inspPresetSelect.options).some((o) => o.value === vp)) {
        el.inspPresetSelect.value = vp;
      }
      updatePresetDescription();
    } else if (vp.startsWith("custom:")) {
      activeTab = "custom";
      if (Array.from(el.inspCustomVoiceSelect.options).some((o) => o.value === vp)) {
        el.inspCustomVoiceSelect.value = vp;
      }
    } else {
      activeTab = "clone";
      if (Array.from(el.inspCloneSpeakerSelect.options).some((o) => o.value === vp)) {
        el.inspCloneSpeakerSelect.value = vp;
      } else {
        el.inspCloneSpeakerSelect.value = "clone";
      }
    }
    activateVoiceTab(activeTab, false);
  }

  function activateVoiceTab(mode, applyToSeg = true) {
    el.voiceTabs.forEach((t) => t.classList.toggle("active", t.dataset.vmode === mode));
    el.vpanelClone.classList.toggle("hidden", mode !== "clone");
    el.vpanelPreset.classList.toggle("hidden", mode !== "preset");
    el.vpanelCustom.classList.toggle("hidden", mode !== "custom");

    if (!applyToSeg) return;
    const seg = getSelectedSegment();
    if (!seg) return;

    if (mode === "clone") {
      seg.voice_profile = el.inspCloneSpeakerSelect.value || "clone";
    } else if (mode === "preset") {
      seg.voice_profile = el.inspPresetSelect.value || "clone";
      updatePresetDescription();
    } else if (mode === "custom") {
      if (el.inspCustomVoiceSelect.value) {
        seg.voice_profile = el.inspCustomVoiceSelect.value;
      }
    }
    timelineCtrl.renderVoiceAndSubtitleTracks();
    scheduleLiveSave(400);
  }

  function refreshProsodyReadouts() {
    const p = Number(el.sliderPitch.value);
    el.valPitch.textContent = `${p > 0 ? "+" : ""}${p.toFixed(1)} st`;
    el.valSpeed.textContent = `${Number(el.sliderSpeed.value).toFixed(2)}x`;
    el.valExpress.textContent = Number(el.sliderExpress.value).toFixed(2);
    const g = Number(el.sliderGain.value);
    el.valGain.textContent = `${g > 0 ? "+" : ""}${g.toFixed(1)} dB`;
  }

  function refreshInspectorDurationFit() {
    const seg = getSelectedSegment();
    if (!seg) return;
    const text = el.inspKhmerTextarea.value;
    const syl = countKhmerSyllables(text);
    el.inspSyllableCount.textContent = `${syl} syllables`;

    const est = estimateKhmerDurationSec(text, seg.speed || 1.0);
    seg.est_km_duration = Number(est.toFixed(3));
    const slot = Math.max(0.15, seg.end - seg.start);
    const ratio = est / slot;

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
  el.inspectorSegSelect.addEventListener("change", () => {
    const id = Number(el.inspectorSegSelect.value);
    selectSegment(id, true);
    const seg = getSelectedSegment();
    if (seg) seekMonitor(seg.start);
  });

  el.prevSegBtn.addEventListener("click", () => {
    const idx = workingSegments.findIndex((s) => s.id === selectedSegId);
    if (idx > 0) {
      const target = workingSegments[idx - 1];
      selectSegment(target.id, true);
      seekMonitor(target.start);
    }
  });

  el.nextSegBtn.addEventListener("click", () => {
    const idx = workingSegments.findIndex((s) => s.id === selectedSegId);
    if (idx >= 0 && idx < workingSegments.length - 1) {
      const target = workingSegments[idx + 1];
      selectSegment(target.id, true);
      seekMonitor(target.start);
    }
  });

  // Inspector field edits -> live workingSegments & timeline update
  el.inspStartInput.addEventListener("change", () => {
    const seg = getSelectedSegment();
    if (!seg) return;
    seg.start = Math.max(0, Number(el.inspStartInput.value) || 0);
    if (seg.end <= seg.start + 0.15) {
      seg.end = Number((seg.start + 0.25).toFixed(3));
      el.inspEndInput.value = seg.end.toFixed(2);
    }
    workingSegments.sort((a, b) => a.start - b.start);
    timelineCtrl.setSegments(workingSegments, seg.id);
    refreshInspectorDurationFit();
    refreshSegmentJumpDropdown();
    refreshQuickScriptTable();
    syncLoopClipVisual();
    updateMonitorSubtitleOverlay(el.nleVideoMonitor.currentTime);
    scheduleLiveSave(350);
  });

  el.inspEndInput.addEventListener("change", () => {
    const seg = getSelectedSegment();
    if (!seg) return;
    seg.end = Math.max(seg.start + 0.15, Number(el.inspEndInput.value) || seg.start + 0.5);
    el.inspEndInput.value = seg.end.toFixed(2);
    timelineCtrl.setSegments(workingSegments, seg.id);
    refreshInspectorDurationFit();
    refreshSegmentJumpDropdown();
    refreshQuickScriptTable();
    syncLoopClipVisual();
    updateMonitorSubtitleOverlay(el.nleVideoMonitor.currentTime);
    scheduleLiveSave(350);
  });

  el.inspSpeakerSelect.addEventListener("change", () => {
    const seg = getSelectedSegment();
    if (!seg) return;
    seg.speaker_id = el.inspSpeakerSelect.value;
    timelineCtrl.renderVoiceAndSubtitleTracks();
    refreshQuickScriptTable();
    scheduleLiveSave(350);
  });

  el.inspKhmerTextarea.addEventListener("input", () => {
    const seg = getSelectedSegment();
    if (!seg) return;
    seg.km_text = el.inspKhmerTextarea.value;
    refreshInspectorDurationFit();
    timelineCtrl.renderVoiceAndSubtitleTracks();
    refreshSegmentJumpDropdown();
    refreshQuickScriptTable();
    updateMonitorSubtitleOverlay(el.nleVideoMonitor.currentTime, true);
    scheduleLiveSave(700);
  });

  el.voiceTabs.forEach((tab) => {
    tab.addEventListener("click", () => activateVoiceTab(tab.dataset.vmode, true));
  });

  el.inspCloneSpeakerSelect.addEventListener("change", () => {
    const seg = getSelectedSegment();
    if (!seg) return;
    seg.voice_profile = el.inspCloneSpeakerSelect.value;
    timelineCtrl.renderVoiceAndSubtitleTracks();
    scheduleLiveSave(350);
  });

  el.inspPresetSelect.addEventListener("change", () => {
    updatePresetDescription();
    const seg = getSelectedSegment();
    if (!seg) return;
    seg.voice_profile = el.inspPresetSelect.value;
    timelineCtrl.renderVoiceAndSubtitleTracks();
    scheduleLiveSave(350);
  });

  el.inspCustomVoiceSelect.addEventListener("change", () => {
    const seg = getSelectedSegment();
    if (!seg || !el.inspCustomVoiceSelect.value) return;
    seg.voice_profile = el.inspCustomVoiceSelect.value;
    timelineCtrl.renderVoiceAndSubtitleTracks();
    scheduleLiveSave(350);
  });

  el.applyVoiceToSpeakerBtn.addEventListener("click", () => {
    const seg = getSelectedSegment();
    if (!seg || !currentJob) return;
    const chosenVoice = seg.voice_profile || "clone";
    workingSegments.forEach((s) => {
      if (s.speaker_id === seg.speaker_id) s.voice_profile = chosenVoice;
    });
    const spk = (currentJob.speakers || []).find((sp) => sp.speaker_id === seg.speaker_id);
    if (spk) spk.default_voice_profile = chosenVoice;
    timelineCtrl.renderVoiceAndSubtitleTracks();
    renderSpeakersDrawer(currentJob);
    showNotice(`✓ Applied voice style to all clips of ${spk?.label || seg.speaker_id}`);
    scheduleLiveSave(300);
  });

  // Voice Sample Auditioning
  function auditionUrl(url) {
    if (!url) return;
    el.auditionAudioPlayer.pause();
    el.auditionAudioPlayer.src = url;
    el.auditionAudioPlayer.play().catch(() => {});
  }

  el.auditionCloneBtn.addEventListener("click", () => {
    if (!currentJob) return;
    const seg = getSelectedSegment();
    let spkId = seg?.speaker_id || currentJob.speakers?.[0]?.speaker_id;
    const val = el.inspCloneSpeakerSelect.value || "";
    if (val.startsWith("clone:")) spkId = val.slice(6);
    if (spkId) {
      auditionUrl(
        `/api/jobs/${encodeURIComponent(currentJob.job_id)}/speakers/${encodeURIComponent(
          spkId
        )}/audio`
      );
    }
  });

  el.auditionPresetBtn.addEventListener("click", () => {
    const val = el.inspPresetSelect.value || "";
    if (val.startsWith("preset:")) {
      const pid = val.slice(7);
      const found = voicePresets.find((p) => p.id === pid);
      if (found && !found.preview_url) {
        showNotice("Preset uses VoxCPM2 Voice Design — click '⟳ Regenerate Clip' to synthesize a sample.");
        return;
      }
      auditionUrl(`/api/voice-presets/${encodeURIComponent(pid)}/audio`);
    }
  });

  el.auditionCustomBtn.addEventListener("click", () => {
    if (!currentJob) return;
    const val = el.inspCustomVoiceSelect.value || "";
    if (val.startsWith("custom:")) {
      const cid = val.slice(7);
      auditionUrl(
        `/api/jobs/${encodeURIComponent(currentJob.job_id)}/voices/custom/${encodeURIComponent(
          cid
        )}/audio`
      );
    }
  });

  // Upload Custom Voice (.wav / .mp3)
  el.uploadCustomVoiceBtn.addEventListener("click", () => el.customVoiceFileInput.click());

  el.customVoiceFileInput.addEventListener("change", async () => {
    const file = el.customVoiceFileInput.files?.[0];
    if (!file || !currentJob) return;

    el.uploadCustomVoiceBtn.disabled = true;
    el.customVoiceUploadStatus.textContent = "Uploading & cleaning 48kHz voice...";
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
      populateCustomVoicesDropdown(currentJob);
      renderSpeakersDrawer(currentJob);

      const newest = updatedJob.custom_voices[updatedJob.custom_voices.length - 1];
      if (newest) {
        const profileKey = `custom:${newest.voice_id}`;
        el.inspCustomVoiceSelect.value = profileKey;
        const seg = getSelectedSegment();
        if (seg) {
          seg.voice_profile = profileKey;
          timelineCtrl.renderVoiceAndSubtitleTracks();
        }
      }
      el.customVoiceUploadStatus.textContent = "✓ Ready!";
    } catch (err) {
      alert(`Custom voice upload error: ${err.message}`);
      el.customVoiceUploadStatus.textContent = "";
    } finally {
      el.uploadCustomVoiceBtn.disabled = false;
      el.customVoiceFileInput.value = "";
    }
  });

  // Prosody Sliders & Emotion Listeners
  el.inspEmotionSelect.addEventListener("change", () => {
    const seg = getSelectedSegment();
    if (!seg) return;
    seg.emotion = el.inspEmotionSelect.value;
    timelineCtrl.renderVoiceAndSubtitleTracks();
    scheduleLiveSave(350);
  });

  [el.sliderPitch, el.sliderSpeed, el.sliderExpress, el.sliderGain].forEach((slider) => {
    slider.addEventListener("input", () => {
      refreshProsodyReadouts();
      const seg = getSelectedSegment();
      if (!seg) return;
      seg.pitch_semitones = Number(el.sliderPitch.value);
      seg.speed = Number(el.sliderSpeed.value);
      seg.expressiveness = Number(el.sliderExpress.value);
      seg.gain_db = Number(el.sliderGain.value);
      refreshInspectorDurationFit();
      timelineCtrl.renderVoiceAndSubtitleTracks();
      if (seg.id === activePlayingClipSegId) {
        updateLiveMultiTrackVolumes(true, seg);
      }
      scheduleLiveSave(550);
    });
  });

  el.inspFadeIn.addEventListener("change", () => {
    const seg = getSelectedSegment();
    if (seg) {
      seg.fade_in_sec = Math.max(0, Math.min(1.5, Number(el.inspFadeIn.value) || 0.015));
      scheduleLiveSave(350);
    }
  });

  el.inspFadeOut.addEventListener("change", () => {
    const seg = getSelectedSegment();
    if (seg) {
      seg.fade_out_sec = Math.max(0, Math.min(1.5, Number(el.inspFadeOut.value) || 0.02));
      scheduleLiveSave(350);
    }
  });

  el.resetProsodyBtn.addEventListener("click", () => {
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
    timelineCtrl.renderVoiceAndSubtitleTracks();
    scheduleLiveSave(300);
  });

  // ================= SINGLE-CLIP REGENERATION & AUDITION =================
  el.regenerateClipBtn.addEventListener("click", async () => {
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
      // If a split created a new local segment not yet persisted on server, save timeline draft first
      const existsOnServer = (currentJob.segments || []).some((s) => s.id === seg.id);
      if (!existsOnServer) {
        await persistTimelineDraft(true);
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
        tts_mode: el.editorTtsMode.value,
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
      }`;

      timelineCtrl.renderVoiceAndSubtitleTracks();
      el.previewClipBtn.disabled = false;
      showNotice(`✓ Clip #${seg.id} regenerated at 48kHz`);

      // Automatically audition the newly regenerated clip!
      auditionUrl(
        `/api/jobs/${encodeURIComponent(currentJob.job_id)}/segments/${seg.id}/audio?t=${clipCacheBuster}`
      );
    } catch (err) {
      alert(`Could not regenerate clip: ${err.message}`);
    } finally {
      el.regenerateClipBtn.disabled = false;
      el.regenerateClipBtn.textContent = origLabel;
    }
  });

  el.previewClipBtn.addEventListener("click", () => {
    const seg = getSelectedSegment();
    if (!seg || !currentJob) return;
    auditionUrl(
      `/api/jobs/${encodeURIComponent(currentJob.job_id)}/segments/${seg.id}/audio?t=${clipCacheBuster}`
    );
  });

  // ================= SYNCHRONIZED VIDEO MONITOR & MULTI-TRACK LIVE MIXER =================
  function getVideoDuration() {
    const metaDur = Number(el.nleVideoMonitor.duration);
    if (Number.isFinite(metaDur) && metaDur > 0) return metaDur;
    return currentJob?.video_duration_sec || 30;
  }

  function getEffectiveVideoTrimEnd() {
    const dur = getVideoDuration();
    if (videoTrimEnd === null || videoTrimEnd === undefined || videoTrimEnd <= 0 || videoTrimEnd >= dur - 0.02) {
      return dur;
    }
    return Math.min(dur, Math.max(videoTrimStart + 0.2, videoTrimEnd));
  }

  function updateVideoEditBadges() {
    if (!timelineCtrl) return;
    const hasEdits = timelineCtrl.hasActiveVideoEdits();
    el.tlResetVideoBtn.classList.toggle("hidden", !hasEdits);
    if (hasEdits) {
      const outDur = timelineCtrl.getEffectiveOutputDuration();
      const parts = [];
      if (videoTrimStart > 0.02 || getEffectiveVideoTrimEnd() < getVideoDuration() - 0.02) {
        parts.push(`${formatShortTime(videoTrimStart)}–${formatShortTime(getEffectiveVideoTrimEnd())}`);
      }
      if (videoCuts.length > 0) {
        parts.push(`${videoCuts.length} cut${videoCuts.length > 1 ? "s" : ""}`);
      }
      el.v1EditStatusBadge.textContent = `V1 Out: ${formatShortTime(outDur)} (${parts.join(" • ")})`;
      el.v1EditStatusBadge.classList.remove("hidden");
      el.v1DurationLabel.textContent = `Out: ${formatShortTime(outDur)}`;
    } else {
      el.v1EditStatusBadge.classList.add("hidden");
      el.v1DurationLabel.textContent = "Source Filmstrip";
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
      if (!AudioCtx) return;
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
      if (audioCtx.state === "suspended") {
        audioCtx.resume().catch(() => {});
      }
    } catch (_) {
      webAudioReady = false;
    }
  }

  function syncLoopClipVisual() {
    const seg = getSelectedSegment();
    el.transportLoopClipBtn.classList.toggle("active", loopSelectedClip);
    if (timelineCtrl) {
      timelineCtrl.setLoopRange(seg?.start || 0, seg?.end || 0, loopSelectedClip && Boolean(seg));
    }
  }

  function applyMonitorAudioMode() {
    el.monitorModeOrigBtn.classList.toggle("active", !monitorHearingDub);
    el.monitorModeDubBtn.classList.toggle("active", monitorHearingDub);

    if (!monitorHearingDub) {
      // Hearing Original Video Audio (Mandarin / English)
      el.nleVideoMonitor.muted = false;
      el.nleBgmAudio.pause();
      el.nleClipAudio.pause();
      activePlayingClipSegId = null;
      clipEndedForSegId = null;
      activeClipLoadToken += 1;
    } else {
      // Hearing Multi-Track Khmer Dub (A1 Clips + A2 BGM/SFX)
      el.nleVideoMonitor.muted = true;
      updateLiveMultiTrackVolumes(false, null);
      if (!el.nleVideoMonitor.paused) {
        syncMultiTrackAudioAtTime(el.nleVideoMonitor.currentTime, true);
      }
    }
  }

  function isVocalsAudible() {
    if (bgmSolo && !vocalsSolo) return false;
    return !vocalsMuted && vocalsVolume > 0.005;
  }

  function isBgmAudible() {
    if (vocalsSolo && !bgmSolo) return false;
    return !bgmMuted && bgmVolume > 0.005;
  }

  function updateLiveMultiTrackVolumes(speechActive, activeSeg = null) {
    const duckFactor = speechActive && el.editorBgmDuck.checked ? 0.36 : 1.0;
    const targetBgmGain = isBgmAudible() ? Math.max(0.0, Math.min(1.6, bgmVolume * duckFactor)) : 0.0;

    const seg = activeSeg || workingSegments.find((s) => s.id === activePlayingClipSegId) || null;
    const segDb = seg && typeof seg.gain_db === "number" ? seg.gain_db : 0;
    const segLinear = Math.pow(10, segDb / 20);
    const targetClipGain = isVocalsAudible() ? Math.max(0.0, Math.min(2.5, vocalsVolume * segLinear)) : 0.0;

    if (webAudioReady && audioCtx && bgmGainNode && clipGainNode) {
      const now = audioCtx.currentTime;
      bgmGainNode.gain.setTargetAtTime(targetBgmGain, now, 0.03);
      clipGainNode.gain.setTargetAtTime(targetClipGain, now, 0.02);
    } else {
      el.nleBgmAudio.volume = Math.min(1.0, targetBgmGain);
      el.nleClipAudio.volume = Math.min(1.0, targetClipGain);
    }
  }

  function loadAndPlayClipAtOffset(seg, offsetSec, baseRate, preferAligned) {
    if (!currentJob) return;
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
        el.nleClipAudio.currentTime = Number.isFinite(dur) ? Math.min(freshOffset, Math.max(0, dur - 0.04)) : freshOffset;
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

  el.nleClipAudio.addEventListener("ended", () => {
    if (activePlayingClipSegId !== null) {
      clipEndedForSegId = activePlayingClipSegId;
    }
  });

  function syncMultiTrackAudioAtTime(t, isPlaying) {
    if (!monitorHearingDub || !currentJob) return;

    // 1. Track A2: Keep BGM/SFX audio tightly synced (including playbackRate)
    if (el.nleBgmAudio.getAttribute("src")) {
      if (Math.abs(el.nleBgmAudio.playbackRate - playbackRate) > 0.005) {
        el.nleBgmAudio.playbackRate = playbackRate;
      }
      if (isPlaying && isBgmAudible()) {
        const bgmDur = el.nleBgmAudio.duration;
        const clampedT = Number.isFinite(bgmDur) && bgmDur > 0 ? Math.min(t, Math.max(0, bgmDur - 0.05)) : t;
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

    // 2. Track A1: Schedule & sync active Khmer Dub clip covering time `t`
    const activeSeg = workingSegments.find(
      (s) => t >= s.start && t < s.end && (s.tts_audio_relpath || s.aligned_audio_relpath)
    );

    const speechActive = Boolean(activeSeg && isVocalsAudible() && clipEndedForSegId !== activeSeg.id);
    updateLiveMultiTrackVolumes(speechActive, activeSeg);

    if (!isPlaying || !activeSeg || !isVocalsAudible()) {
      if (!el.nleClipAudio.paused) el.nleClipAudio.pause();
      activePlayingClipSegId = null;
      clipEndedForSegId = null;
      return;
    }

    // If this clip already finished playing within its slot, wait quietly until playhead leaves it
    if (clipEndedForSegId === activeSeg.id) {
      return;
    }

    const preferAligned = Boolean(activeSeg.aligned_audio_relpath);
    let baseRate = 1.0;
    if (!preferAligned && activeSeg.tts_duration_sec) {
      const slotDur = Math.max(0.2, activeSeg.end - activeSeg.start);
      baseRate = Math.min(1.25, Math.max(0.85, activeSeg.tts_duration_sec / slotDur));
    }
    const expectedOffset = Math.max(0, (t - activeSeg.start) * baseRate + (activeSeg.trim_start_sec || 0));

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
    if (!showMonitorSubtitles) {
      el.monitorSubtitleOverlay.textContent = "";
      return;
    }
    let seg = workingSegments.find((s) => t >= s.start && t <= s.end);
    if (!seg && preferSelectedIfPaused && el.nleVideoMonitor.paused) {
      seg = getSelectedSegment();
    }
    el.monitorSubtitleOverlay.textContent = seg && seg.km_text ? seg.km_text.trim() : "";
  }

  function seekMonitor(sec) {
    const maxDur = getVideoDuration();
    const clamped = Math.max(0, Math.min(maxDur, Number(sec) || 0));
    el.nleVideoMonitor.currentTime = clamped;
    if (el.nleBgmAudio.getAttribute("src") && el.nleBgmAudio.readyState >= 1) {
      try {
        el.nleBgmAudio.currentTime = clamped;
      } catch (_) {}
    }
    activePlayingClipSegId = null;
    clipEndedForSegId = null;
    activeClipLoadToken += 1;
    if (!el.nleClipAudio.paused) el.nleClipAudio.pause();

    el.monitorTimecodeCur.textContent = formatShortTime(clamped);
    timelineCtrl?.setPlayhead(clamped, false);
    updateMonitorSubtitleOverlay(clamped);

    if (!el.nleVideoMonitor.paused) {
      syncMultiTrackAudioAtTime(clamped, true);
    }
  }

  function startMonitorRaf() {
    stopMonitorRaf();
    const tick = () => {
      if (el.nleVideoMonitor.paused || el.nleVideoMonitor.ended) {
        playheadRafId = null;
        return;
      }

      let t = el.nleVideoMonitor.currentTime;

      // 1. Handle Loop Selected Clip or Single Play Selected Clip bounds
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
        // 2. Live Preview of V1 Video Trim Out & Cut Sections
        const trimOut = getEffectiveVideoTrimEnd();
        const fullDur = getVideoDuration();

        // Skip seamlessly over any V1 cut section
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

      el.monitorTimecodeCur.textContent = formatShortTime(t);
      timelineCtrl?.setPlayhead(t, true);
      updateMonitorSubtitleOverlay(t);
      syncMultiTrackAudioAtTime(t, true);

      playheadRafId = requestAnimationFrame(tick);
    };
    playheadRafId = requestAnimationFrame(tick);
  }

  function playMonitorFromCurrent() {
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
    if (el.nleVideoMonitor.paused) {
      playMonitorFromCurrent();
    } else {
      clipPreviewBounds = null;
      el.nleVideoMonitor.pause();
    }
  }

  function playSelectedClipPreview() {
    const seg = getSelectedSegment();
    if (!seg) return;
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
    el.monitorSpeedSelect.value = String(next);
    el.nleVideoMonitor.playbackRate = next;
    el.nleBgmAudio.playbackRate = next;
    if (activePlayingClipSegId !== null) {
      el.nleClipAudio.playbackRate = Math.max(0.25, Math.min(4.0, currentClipBaseRate * next));
    }
  }

  el.nleVideoMonitor.addEventListener("loadedmetadata", () => {
    const dur = getVideoDuration();
    el.monitorTimecodeTotal.textContent = formatShortTime(dur);
    if (timelineCtrl && dur > 0) {
      timelineCtrl.setProjectData({ durationSec: dur });
      updateVideoEditBadges();
    }
  });

  el.nleVideoMonitor.addEventListener("click", () => {
    toggleMonitorPlay();
  });

  el.nleVideoMonitor.addEventListener("play", () => {
    el.transportPlayBtn.textContent = "⏸ Pause";
    el.nleVideoMonitor.playbackRate = playbackRate;
    syncMultiTrackAudioAtTime(el.nleVideoMonitor.currentTime, true);
    startMonitorRaf();
  });

  el.nleVideoMonitor.addEventListener("pause", () => {
    stopMonitorRaf();
    el.transportPlayBtn.textContent = "▶ Play";
    el.nleBgmAudio.pause();
    el.nleClipAudio.pause();
    activePlayingClipSegId = null;
    clipEndedForSegId = null;
  });

  el.nleVideoMonitor.addEventListener("ended", () => {
    stopMonitorRaf();
    clipPreviewBounds = null;
    el.transportPlayBtn.textContent = "▶ Play";
    el.nleBgmAudio.pause();
    el.nleClipAudio.pause();
    activePlayingClipSegId = null;
    clipEndedForSegId = null;
  });

  el.nleVideoMonitor.addEventListener("timeupdate", () => {
    // Fallback sync when paused or seeking
    if (el.nleVideoMonitor.paused) {
      const t = el.nleVideoMonitor.currentTime;
      el.monitorTimecodeCur.textContent = formatShortTime(t);
      timelineCtrl?.setPlayhead(t, false);
      updateMonitorSubtitleOverlay(t);
    }
  });

  el.monitorModeOrigBtn.addEventListener("click", () => {
    initWebAudioMixer();
    monitorHearingDub = false;
    applyMonitorAudioMode();
  });

  el.monitorModeDubBtn.addEventListener("click", () => {
    initWebAudioMixer();
    monitorHearingDub = true;
    applyMonitorAudioMode();
  });

  el.transportPlayBtn.addEventListener("click", () => {
    el.transportPlayBtn.blur();
    toggleMonitorPlay();
  });
  el.transportStartBtn.addEventListener("click", () => {
    clipPreviewBounds = null;
    const cur = el.nleVideoMonitor.currentTime;
    const target = videoTrimStart > 0.02 && cur > videoTrimStart + 0.1 ? videoTrimStart : 0;
    seekMonitor(target);
  });
  el.transportEndBtn.addEventListener("click", () => {
    clipPreviewBounds = null;
    seekMonitor(getEffectiveVideoTrimEnd());
  });
  el.transportSkipBackBtn.addEventListener("click", () => {
    clipPreviewBounds = null;
    seekMonitor(el.nleVideoMonitor.currentTime - 5.0);
  });
  el.transportSkipFwdBtn.addEventListener("click", () => {
    clipPreviewBounds = null;
    seekMonitor(el.nleVideoMonitor.currentTime + 5.0);
  });
  el.transportPlayClipBtn.addEventListener("click", () => {
    el.transportPlayClipBtn.blur();
    playSelectedClipPreview();
  });
  el.transportLoopClipBtn.addEventListener("click", () => {
    el.transportLoopClipBtn.blur();
    loopSelectedClip = !loopSelectedClip;
    clipPreviewBounds = null;
    syncLoopClipVisual();
    if (loopSelectedClip) {
      const seg = getSelectedSegment();
      if (seg) {
        const t = el.nleVideoMonitor.currentTime;
        if (t < seg.start || t >= seg.end) {
          seekMonitor(seg.start);
        }
        showNotice(`🔁 Looping Clip (${formatShortTime(seg.start)} → ${formatShortTime(seg.end)})`);
      }
    } else {
      showNotice("Loop Clip OFF");
    }
  });
  el.monitorSpeedSelect.addEventListener("change", () => {
    setMonitorPlaybackRate(Number(el.monitorSpeedSelect.value));
  });

  // ================= TIMELINE TOOLBAR & TRACK HEADERS =================
  el.tlSplitBtn.addEventListener("click", () => {
    if (!timelineCtrl) return;
    const res = timelineCtrl.splitSelectedAtPlayhead();
    if (!res.ok) showNotice(res.reason);
  });

  el.tlDeleteClipBtn.addEventListener("click", (e) => {
    if (!timelineCtrl) return;
    const ripple = Boolean(e.shiftKey);
    const res = timelineCtrl.deleteSelectedClip(ripple);
    if (!res.ok) showNotice(res.reason);
    else if (ripple) showNotice("🗑 Clip ripple-deleted");
  });

  el.tlResetClipBtn.addEventListener("click", () => {
    if (timelineCtrl?.resetSelectedClipTiming()) {
      showNotice("↺ Clip restored to original ASR timestamps");
    }
  });

  el.tlSetInBtn.addEventListener("click", () => {
    if (!timelineCtrl) return;
    const vIn = timelineCtrl.setVideoTrimInAtPlayhead();
    showNotice(`[ V1 Trim In set to ${formatShortTime(vIn)}`);
  });

  el.tlSetOutBtn.addEventListener("click", () => {
    if (!timelineCtrl) return;
    const vOut = timelineCtrl.setVideoTrimOutAtPlayhead();
    showNotice(`] V1 Trim Out set to ${formatShortTime(vOut)}`);
  });

  el.tlAddCutBtn.addEventListener("click", () => {
    if (!timelineCtrl) return;
    const res = timelineCtrl.addVideoCutAtPlayhead(2.5);
    if (!res.ok) {
      showNotice(res.reason);
    } else {
      showNotice(`✂ Added V1 cut (${formatShortTime(res.start)}–${formatShortTime(res.end)})`);
    }
  });

  el.tlResetVideoBtn.addEventListener("click", () => {
    if (!timelineCtrl) return;
    timelineCtrl.resetVideoEdits();
    showNotice("↺ V1 video trim & cuts reset");
  });

  el.tlSnapToggleBtn.addEventListener("click", () => {
    const next = !timelineCtrl.snapEnabled;
    timelineCtrl.setSnap(next);
    el.tlSnapToggleBtn.classList.toggle("active", next);
    el.tlSnapToggleBtn.textContent = next ? "🧲 Snap: ON" : "🧲 Snap: OFF";
  });

  el.tlZoomSlider.addEventListener("input", () => {
    timelineCtrl?.setZoom(Number(el.tlZoomSlider.value));
  });
  el.tlZoomInBtn.addEventListener("click", () => {
    const next = Math.min(240, Number(el.tlZoomSlider.value) + 18);
    el.tlZoomSlider.value = String(next);
    timelineCtrl?.setZoom(next);
  });
  el.tlZoomOutBtn.addEventListener("click", () => {
    const next = Math.max(4, Number(el.tlZoomSlider.value) - 18);
    el.tlZoomSlider.value = String(next);
    timelineCtrl?.setZoom(next);
  });
  el.tlZoomFitBtn.addEventListener("click", () => {
    if (!timelineCtrl) return;
    const fitVal = timelineCtrl.zoomToFit();
    el.tlZoomSlider.value = String(fitVal);
  });

  function syncTrackButtonsUI() {
    el.vocalsMuteBtn.classList.toggle("active-mute", vocalsMuted);
    el.vocalsSoloBtn.classList.toggle("active-solo", vocalsSolo);
    el.bgmMuteBtn.classList.toggle("active-mute", bgmMuted);
    el.bgmSoloBtn.classList.toggle("active-solo", bgmSolo);
    el.subOverlayToggleBtn.classList.toggle("active", showMonitorSubtitles);
    timelineCtrl?.setBgmVisualState(bgmVolume, !isBgmAudible());
    timelineCtrl?.setVocalsVisualState(!isVocalsAudible());
    updateLiveMultiTrackVolumes(Boolean(activePlayingClipSegId && isVocalsAudible()));

    if (monitorHearingDub && !el.nleVideoMonitor.paused) {
      syncMultiTrackAudioAtTime(el.nleVideoMonitor.currentTime, true);
    }
  }

  el.vocalsMuteBtn.addEventListener("click", () => {
    vocalsMuted = !vocalsMuted;
    if (vocalsMuted) vocalsSolo = false;
    syncTrackButtonsUI();
    scheduleLiveSave(350);
  });
  el.vocalsSoloBtn.addEventListener("click", () => {
    vocalsSolo = !vocalsSolo;
    if (vocalsSolo) vocalsMuted = false;
    syncTrackButtonsUI();
  });
  el.vocalsVolSlider.addEventListener("input", () => {
    vocalsVolume = Number(el.vocalsVolSlider.value) / 100;
    el.vocalsVolLabel.textContent = `${el.vocalsVolSlider.value}%`;
    syncTrackButtonsUI();
    scheduleLiveSave(450);
  });
  el.bgmMuteBtn.addEventListener("click", () => {
    bgmMuted = !bgmMuted;
    if (bgmMuted) bgmSolo = false;
    syncTrackButtonsUI();
    scheduleLiveSave(350);
  });
  el.bgmSoloBtn.addEventListener("click", () => {
    bgmSolo = !bgmSolo;
    if (bgmSolo) bgmMuted = false;
    syncTrackButtonsUI();
  });
  el.bgmVolSlider.addEventListener("input", () => {
    bgmVolume = Number(el.bgmVolSlider.value) / 100;
    el.bgmVolLabel.textContent = `${el.bgmVolSlider.value}%`;
    syncTrackButtonsUI();
    scheduleLiveSave(450);
  });
  el.subOverlayToggleBtn.addEventListener("click", () => {
    showMonitorSubtitles = !showMonitorSubtitles;
    syncTrackButtonsUI();
    updateMonitorSubtitleOverlay(el.nleVideoMonitor.currentTime);
  });

  // Master Bar toggles -> trigger live save & real-time ducking update
  el.editorTtsMode.addEventListener("change", () => scheduleLiveSave(350));
  el.editorBurnSubs.addEventListener("change", () => scheduleLiveSave(350));
  el.editorBgmDuck.addEventListener("change", () => {
    updateLiveMultiTrackVolumes(Boolean(activePlayingClipSegId && isVocalsAudible()));
    scheduleLiveSave(350);
  });

  // Drawers inside NLE Studio
  el.toggleSpeakersDrawerBtn.addEventListener("click", () =>
    el.speakersDrawer.classList.toggle("hidden")
  );
  el.closeSpeakersDrawerBtn.addEventListener("click", () =>
    el.speakersDrawer.classList.add("hidden")
  );
  el.toggleScriptTableBtn.addEventListener("click", () =>
    el.scriptTableDrawer.classList.toggle("hidden")
  );
  el.closeScriptTableBtn.addEventListener("click", () =>
    el.scriptTableDrawer.classList.add("hidden")
  );

  // Keyboard shortcuts when not typing in an input/textarea/select
  window.addEventListener("keydown", (e) => {
    const tag = (e.target?.tagName || "").toLowerCase();
    if (["input", "textarea", "select"].includes(tag) || e.target?.isContentEditable) return;
    if (el.nleStudioSection.classList.contains("hidden")) return;

    if (e.code === "Space") {
      e.preventDefault();
      toggleMonitorPlay();
    } else if (e.code === "ArrowLeft") {
      e.preventDefault();
      clipPreviewBounds = null;
      const step = e.shiftKey ? 1 / Math.max(1, currentJob?.video_fps || 30) : 0.5;
      seekMonitor(el.nleVideoMonitor.currentTime - step);
    } else if (e.code === "ArrowRight") {
      e.preventDefault();
      clipPreviewBounds = null;
      const step = e.shiftKey ? 1 / Math.max(1, currentJob?.video_fps || 30) : 0.5;
      seekMonitor(el.nleVideoMonitor.currentTime + step);
    } else if ((e.key === "s" || e.key === "S") && !e.ctrlKey && !e.metaKey) {
      e.preventDefault();
      const res = timelineCtrl?.splitSelectedAtPlayhead();
      if (res && !res.ok) showNotice(res.reason);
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
      el.transportLoopClipBtn.click();
    } else if (e.code === "Delete") {
      e.preventDefault();
      const res = timelineCtrl?.deleteSelectedClip(Boolean(e.shiftKey));
      if (res && !res.ok) showNotice(res.reason);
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
      tts_mode: el.editorTtsMode.value,
      burn_subtitles: el.editorBurnSubs.checked,
      bgm_ducking: el.editorBgmDuck.checked,
      bgm_volume: bgmVolume,
      bgm_muted: bgmMuted,
      vocals_volume: vocalsVolume,
      vocals_muted: vocalsMuted,
      video_trim_start: vEdits.video_trim_start,
      video_trim_end: vEdits.video_trim_end === null ? 0 : vEdits.video_trim_end,
      video_cuts: vEdits.video_cuts,
    };
  }

  function scheduleLiveSave(delayMs = 550) {
    if (!currentJob) return;
    if (!["waiting_review", "completed", "failed"].includes(currentJob.stage)) return;
    liveSaveVersion += 1;
    if (liveSaveTimer) clearTimeout(liveSaveTimer);
    el.editorSaveNotice.textContent = "Saving...";
    liveSaveTimer = setTimeout(() => {
      liveSaveTimer = null;
      flushLiveSave();
    }, delayMs);
  }

  async function flushLiveSave() {
    if (!currentJob || liveSaveInFlight) return;
    liveSaveInFlight = true;
    const sentVersion = liveSaveVersion;
    try {
      await persistTimelineDraft(true, { isAutoSave: true, sentVersion });
      if (liveSaveVersion === sentVersion) {
        showNotice("✓ Auto-saved");
      }
    } catch (err) {
      el.editorSaveNotice.textContent = `Save warning: ${err.message}`;
    } finally {
      liveSaveInFlight = false;
      if (liveSaveVersion > sentVersion) {
        scheduleLiveSave(300);
      }
    }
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
      const synthCount = updated.segments.filter((s) => Boolean(s.tts_audio_relpath)).length;
      studioLoadedSignature = `${updated.job_id}:${updated.stage}:${updated.segments.length}:${synthCount}:${
        updated.custom_voices?.length || 0
      }`;

      // Avoid overwriting user's active typing if newer local edits happened while request was in flight
      if (!opts.isAutoSave || sentVersion === liveSaveVersion) {
        const byId = new Map(updated.segments.map((s) => [s.id, s]));
        if (opts.isAutoSave) {
          // Quietly merge backend-derived fields without resetting DOM focus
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

  el.saveDraftBtn.addEventListener("click", async () => {
    el.saveDraftBtn.disabled = true;
    try {
      await persistTimelineDraft(false);
    } catch (err) {
      alert(err.message);
    } finally {
      el.saveDraftBtn.disabled = false;
    }
  });

  el.approveSynthesizeBtn.addEventListener("click", async () => {
    if (!currentJob) return;
    el.approveSynthesizeBtn.disabled = true;
    stopAllAudioAndVideo();

    try {
      if (liveSaveTimer) {
        clearTimeout(liveSaveTimer);
        liveSaveTimer = null;
      }
      const payload = buildScriptUpdatePayload();
      const res = await fetch(`/api/jobs/${encodeURIComponent(currentJob.job_id)}/approve`, {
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
      el.approveSynthesizeBtn.disabled = false;
    }
  });

  // ================= SIDE-BY-SIDE MASTER MP4 COMPARISON DRAWER =================
  function loadMasterComparisonVideos(job) {
    const cacheBust = encodeURIComponent(job.updated_at || Date.now());
    const baseMedia = `/api/jobs/${encodeURIComponent(job.job_id)}/media`;
    el.originalVideoPlayer.src = `${baseMedia}/original_video?t=${cacheBust}`;
    el.dubbedVideoPlayer.src = `${baseMedia}/dubbed_video?t=${cacheBust}`;
    abDrawerHearingDub = true;
    applyAbDrawerRouting();
  }

  function applyAbDrawerRouting() {
    el.originalVideoPlayer.muted = abDrawerHearingDub;
    el.dubbedVideoPlayer.muted = !abDrawerHearingDub;
    if (abDrawerHearingDub) {
      el.abAudioToggleBtn.textContent = "🔊 Hearing: Khmer Dub (Click for Original)";
      el.origAudioBadge.textContent = "Muted";
      el.origAudioBadge.className = "pill pill-neutral";
      el.dubAudioBadge.textContent = "Active Audio";
      el.dubAudioBadge.className = "pill pill-accent";
    } else {
      el.abAudioToggleBtn.textContent = "🔊 Hearing: Original Audio (Click for Khmer)";
      el.origAudioBadge.textContent = "Active Audio";
      el.origAudioBadge.className = "pill pill-accent";
      el.dubAudioBadge.textContent = "Muted";
      el.dubAudioBadge.className = "pill pill-neutral";
    }
  }

  el.toggleAbDrawerBtn.addEventListener("click", () => {
    el.previewSection.classList.toggle("hidden");
  });
  el.closeAbDrawerBtn.addEventListener("click", () => {
    el.originalVideoPlayer.pause();
    el.dubbedVideoPlayer.pause();
    el.previewSection.classList.add("hidden");
  });
  el.abAudioToggleBtn.addEventListener("click", () => {
    abDrawerHearingDub = !abDrawerHearingDub;
    applyAbDrawerRouting();
  });
  el.syncPlayBtn.addEventListener("click", () => {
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
  el.dubbedVideoPlayer.addEventListener("seeked", () => {
    if (
      abSyncActive &&
      Math.abs(el.originalVideoPlayer.currentTime - el.dubbedVideoPlayer.currentTime) > 0.15
    ) {
      el.originalVideoPlayer.currentTime = el.dubbedVideoPlayer.currentTime;
    }
  });
  el.dubbedVideoPlayer.addEventListener("pause", () => {
    if (abSyncActive) {
      el.originalVideoPlayer.pause();
      abSyncActive = false;
    }
    el.syncPlayBtn.textContent = "▶ Sync Play Both";
  });

  // Boot Studio
  initTimeline();
  loadSystemHealth();
  loadBuiltinVoicePresets();
  refreshRecentJobsList();
})();
