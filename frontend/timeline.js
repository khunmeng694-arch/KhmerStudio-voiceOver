/**
 * KhmerDub Studio — Interactive Multi-Track NLE Timeline (`window.NLETimeline`)
 * Plain vanilla JavaScript (no bundler / no ES modules).
 *
 * Tracks:
 * - Timecode Ruler (clickable/draggable scrubbing, loop bracket, V1 trim markers)
 * - V1 • Video: Filmstrip thumbnails + draggable Trim In/Out handles + Cut Regions
 * - A1 • Khmer Dub: Color-coded speaker clips with waveforms, horizontal drag, edge trim, split, delete
 * - A2 • BGM & SFX: Stereo background stem waveform canvas with live volume & mute visualization
 * - SUB • ខ្មែរ: Synced Khmer subtitle blocks aligned to A1 clips
 */

(() => {
  "use strict";

  const MIN_CLIP_DURATION = 0.15;
  const MIN_VIDEO_WINDOW = 0.25;
  const MIN_CUT_DURATION = 0.15;
  const SNAP_PIXEL_THRESHOLD = 9;
  const MIN_PX_PER_SEC = 4;
  const MAX_PX_PER_SEC = 240;

  function clamp(val, min, max) {
    return Math.max(min, Math.min(max, val));
  }

  function round3(val) {
    return Math.round((Number(val) || 0) * 1000) / 1000;
  }

  function formatRulerTime(sec) {
    const safe = Math.max(0, Number(sec) || 0);
    const mins = Math.floor(safe / 60);
    const rem = safe - mins * 60;
    const whole = Math.floor(rem);
    const frac = Math.round((rem - whole) * 10);
    const base = `${String(mins).padStart(2, "0")}:${String(whole).padStart(2, "0")}`;
    return frac > 0 && frac < 10 ? `${base}.${frac}` : base;
  }

  function formatShortTime(sec) {
    const ms = Math.max(0, Math.round((Number(sec) || 0) * 1000));
    const m = Math.floor(ms / 60000);
    const s = Math.floor((ms % 60000) / 1000);
    const d = Math.floor((ms % 1000) / 100);
    return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}.${d}`;
  }

  function splitTextProportionally(text, ratio) {
    const trimmed = String(text || "").trim();
    if (!trimmed) return ["", ""];
    const chars = Array.from(trimmed);
    if (chars.length <= 1) return [trimmed, ""];

    const targetIdx = clamp(Math.round(chars.length * ratio), 1, chars.length - 1);

    // Try splitting near targetIdx on whitespace or punctuation first
    const breakChars = new Set([" ", "\n", "។", "៕", "，", "。", "、", ",", ".", "?", "!", ";", ":", "？", "！"]);
    const maxRadius = Math.max(2, Math.floor(chars.length * 0.25));
    let bestSplit = -1;

    for (let offset = 0; offset <= maxRadius; offset++) {
      const right = targetIdx + offset;
      const left = targetIdx - offset;
      if (right < chars.length - 1 && breakChars.has(chars[right])) {
        bestSplit = right + 1;
        break;
      }
      if (left > 0 && breakChars.has(chars[left])) {
        bestSplit = left + 1;
        break;
      }
    }

    const splitAt = bestSplit > 0 ? bestSplit : targetIdx;
    const leftText = chars.slice(0, splitAt).join("").trim();
    const rightText = chars.slice(splitAt).join("").trim();
    if (!leftText) return [trimmed, ""];
    if (!rightText) return [leftText, leftText];
    return [leftText, rightText];
  }

  class NLETimeline {
    constructor(opts) {
      this.viewport = opts.viewport;
      this.stage = opts.stage;
      this.rulerCanvas = opts.rulerCanvas;
      this.rulerRow = opts.rulerRow;
      this.filmstripLane = opts.filmstripLane;
      this.voiceClipsLane = opts.voiceClipsLane;
      this.overlayAudioLane = opts.overlayAudioLane || null;
      this.bgmCanvas = opts.bgmCanvas;
      this.subtitlesLane = opts.subtitlesLane;
      this.playheadEl = opts.playheadEl;

      // Callbacks
      this.getVoiceBadgeLabel = typeof opts.getVoiceBadgeLabel === "function" ? opts.getVoiceBadgeLabel : null;
      this.onSelectSegment = opts.onSelectSegment || (() => {});
      this.onSegmentTimingChanged = opts.onSegmentTimingChanged || (() => {});
      this.onSegmentsSplit = opts.onSegmentsSplit || (() => {});
      this.onSegmentDeleted = opts.onSegmentDeleted || (() => {});
      this.onSelectOverlayClip = opts.onSelectOverlayClip || (() => {});
      this.onOverlayClipChanged = opts.onOverlayClipChanged || (() => {});
      this.onVideoEditsChanged = opts.onVideoEditsChanged || (() => {});
      this.onSeek = opts.onSeek || (() => {});
      this.onScrubStart = opts.onScrubStart || (() => {});
      this.onScrubEnd = opts.onScrubEnd || (() => {});
      this.onZoomChanged = opts.onZoomChanged || (() => {});

      // Project & Visual State
      this.durationSec = 30;
      this.fps = 30;
      this.pxPerSec = 85;
      this.stageWidth = 1200;

      this.segments = [];
      this.overlayClips = [];
      this.speakers = [];
      this.speakerColorMap = new Map();
      this.filmstripFrames = [];
      this.backgroundPeaks = [];

      this.selectedSegId = null;
      this.selectedOverlayId = null;
      this.playheadSec = 0;
      this.snapEnabled = true;

      this.bgmVolume = 0.92;
      this.bgmMuted = false;
      this.vocalsMuted = false;
      this.overlayMuted = false;

      // Loop Clip visual range
      this.loopRange = { active: false, start: 0, end: 0 };

      // V1 Video Trim & Cut State
      this.videoTrimStart = 0;
      this.videoTrimEnd = null; // null => full durationSec
      this.videoCuts = []; // [{ start, end }]
      this.selectedCutIdx = -1;

      // Active Drag State
      this.drag = null;

      // Create Snap Guide element inside stage
      this.snapGuideEl = document.createElement("div");
      this.snapGuideEl.className = "tl-snap-guide hidden";
      this.stage.appendChild(this.snapGuideEl);

      // Clip DOM lookup maps for 60fps drag updates
      this._voiceClipEls = new Map();
      this._overlayClipEls = new Map();
      this._subBlockEls = new Map();

      this._bindGlobalEvents();
      this._updateStageWidth();
      this.renderAll();
    }

    // ================= COORDINATE HELPERS =================
    timeToX(sec) {
      return Math.max(0, (Number(sec) || 0) * this.pxPerSec);
    }

    xToTime(px) {
      return clamp((Number(px) || 0) / Math.max(1, this.pxPerSec), 0, this.durationSec);
    }

    clientXToTime(clientX) {
      const rect = this.stage.getBoundingClientRect();
      const localX = clientX - rect.left;
      return this.xToTime(localX);
    }

    getEffectiveVideoTrimEnd() {
      if (
        this.videoTrimEnd === null ||
        this.videoTrimEnd === undefined ||
        this.videoTrimEnd <= 0 ||
        this.videoTrimEnd >= this.durationSec - 0.02
      ) {
        return this.durationSec;
      }
      return clamp(this.videoTrimEnd, this.videoTrimStart + MIN_VIDEO_WINDOW, this.durationSec);
    }

    getVideoEdits() {
      const trimEnd = this.getEffectiveVideoTrimEnd();
      return {
        video_trim_start: round3(this.videoTrimStart),
        video_trim_end: trimEnd >= this.durationSec - 0.02 ? null : round3(trimEnd),
        video_cuts: this.videoCuts.map((c) => ({ start: round3(c.start), end: round3(c.end) })),
      };
    }

    getEffectiveOutputDuration() {
      const trimIn = clamp(this.videoTrimStart, 0, Math.max(0, this.durationSec - 0.1));
      const trimOut = this.getEffectiveVideoTrimEnd();
      const cuts = this._normalizeCuts(this.videoCuts, trimIn, trimOut);
      let cutTotal = 0;
      for (const c of cuts) {
        cutTotal += Math.max(0, c.end - c.start);
      }
      return Math.max(0.1, round3(trimOut - trimIn - cutTotal));
    }

    hasActiveVideoEdits() {
      const trimOut = this.getEffectiveVideoTrimEnd();
      return (
        this.videoTrimStart > 0.02 ||
        trimOut < this.durationSec - 0.02 ||
        this.videoCuts.length > 0
      );
    }

    _normalizeCuts(rawCuts, minT = 0, maxT = this.durationSec) {
      const sorted = (rawCuts || [])
        .map((c) => ({
          start: round3(clamp(Number(c.start) || 0, minT, maxT)),
          end: round3(clamp(Number(c.end) || 0, minT, maxT)),
        }))
        .filter((c) => c.end - c.start >= MIN_CUT_DURATION)
        .sort((a, b) => a.start - b.start);

      const merged = [];
      for (const c of sorted) {
        if (merged.length && c.start <= merged[merged.length - 1].end + 0.02) {
          merged[merged.length - 1].end = Math.max(merged[merged.length - 1].end, c.end);
        } else {
          merged.push(c);
        }
      }
      return merged;
    }

    // ================= PUBLIC API =================
    setProjectData(data) {
      if (typeof data.durationSec === "number" && data.durationSec > 0) {
        this.durationSec = data.durationSec;
      }
      if (typeof data.fps === "number" && data.fps > 0) {
        this.fps = data.fps;
      }
      if (Array.isArray(data.speakers)) {
        this.speakers = data.speakers;
        this.speakerColorMap.clear();
        data.speakers.forEach((sp, i) => this.speakerColorMap.set(sp.speaker_id, i % 5));
      }
      if (Array.isArray(data.segments)) {
        this.segments = data.segments;
        // Ensure every segment has orig_start / orig_end recorded
        this.segments.forEach((seg) => {
          if (seg.orig_start === undefined || seg.orig_start === null) seg.orig_start = seg.start;
          if (seg.orig_end === undefined || seg.orig_end === null) seg.orig_end = seg.end;
          if (!this.speakerColorMap.has(seg.speaker_id)) {
            this.speakerColorMap.set(seg.speaker_id, this.speakerColorMap.size % 5);
          }
        });
      }
      if (Array.isArray(data.filmstripFrames)) {
        this.filmstripFrames = data.filmstripFrames;
      }
      if (Array.isArray(data.backgroundPeaks)) {
        this.backgroundPeaks = data.backgroundPeaks;
      }
      if (typeof data.bgmVolume === "number") {
        this.bgmVolume = data.bgmVolume;
      }
      if (typeof data.bgmMuted === "boolean") {
        this.bgmMuted = data.bgmMuted;
      }
      if (typeof data.vocalsMuted === "boolean") {
        this.vocalsMuted = data.vocalsMuted;
      }
      if (Array.isArray(data.overlayClips)) {
        this.overlayClips = data.overlayClips;
      }
      if (typeof data.overlayMuted === "boolean") {
        this.overlayMuted = data.overlayMuted;
      }
      if (data.selectedOverlayId !== undefined) {
        this.selectedOverlayId = data.selectedOverlayId;
      }
      if (data.selectedSegId !== undefined) {
        this.selectedSegId = data.selectedSegId;
      }
      if (typeof data.videoTrimStart === "number") {
        this.videoTrimStart = clamp(data.videoTrimStart, 0, Math.max(0, this.durationSec - MIN_VIDEO_WINDOW));
      }
      if (data.videoTrimEnd !== undefined) {
        this.videoTrimEnd =
          data.videoTrimEnd === null || data.videoTrimEnd <= 0 || data.videoTrimEnd >= this.durationSec - 0.02
            ? null
            : clamp(data.videoTrimEnd, this.videoTrimStart + MIN_VIDEO_WINDOW, this.durationSec);
      }
      if (Array.isArray(data.videoCuts)) {
        this.videoCuts = this._normalizeCuts(data.videoCuts, 0, this.durationSec);
        this.selectedCutIdx = -1;
      }

      this._updateStageWidth();
      this.renderAll();
    }

    setSegments(segments, selectedSegId = this.selectedSegId) {
      this.segments = segments || [];
      this.selectedSegId = selectedSegId;
      this.segments.forEach((seg) => {
        if (seg.orig_start === undefined || seg.orig_start === null) seg.orig_start = seg.start;
        if (seg.orig_end === undefined || seg.orig_end === null) seg.orig_end = seg.end;
        if (!this.speakerColorMap.has(seg.speaker_id)) {
          this.speakerColorMap.set(seg.speaker_id, this.speakerColorMap.size % 5);
        }
      });
      this.renderVoiceAndSubtitleTracks();
      this.renderBgmTrack();
    }

    setSelectedSegment(segId, scrollIntoView = false) {
      this.selectedSegId = segId;
      this._voiceClipEls.forEach((el, id) => {
        el.classList.toggle("selected", id === segId);
      });
      this._subBlockEls.forEach((el, id) => {
        el.classList.toggle("selected", id === segId);
      });
      if (scrollIntoView) {
        const seg = this.segments.find((s) => s.id === segId);
        if (seg) {
          this._ensureTimeVisible(seg.start, true);
        }
      }
    }

    setPlayhead(sec, autoFollow = false) {
      this.playheadSec = clamp(Number(sec) || 0, 0, this.durationSec);
      const x = this.timeToX(this.playheadSec);
      this.playheadEl.style.left = `${x}px`;
      if (autoFollow) {
        this._ensureTimeVisible(this.playheadSec, false);
      }
    }

    setSnap(enabled) {
      this.snapEnabled = Boolean(enabled);
    }

    setBgmVisualState(volume, muted) {
      this.bgmVolume = Number(volume) || 0;
      this.bgmMuted = Boolean(muted);
      this.renderBgmTrack();
    }

    setVocalsVisualState(muted) {
      this.vocalsMuted = Boolean(muted);
      this.voiceClipsLane.classList.toggle("lane-muted", this.vocalsMuted);
    }

    setOverlayClips(clips, selectedOverlayId = this.selectedOverlayId) {
      this.overlayClips = Array.isArray(clips) ? clips : [];
      this.selectedOverlayId = selectedOverlayId;
      this.renderOverlayAudioTrack();
    }

    setSelectedOverlayClip(clipId, scrollIntoView = false) {
      this.selectedOverlayId = clipId;
      this._overlayClipEls.forEach((el, id) => {
        el.classList.toggle("selected", id === clipId);
      });
      if (scrollIntoView && clipId) {
        const clip = this.overlayClips.find((c) => c.id === clipId);
        if (clip) {
          this._ensureTimeVisible(clip.start, true);
        }
      }
    }

    setOverlayVisualState(muted) {
      this.overlayMuted = Boolean(muted);
      if (this.overlayAudioLane) {
        this.overlayAudioLane.classList.toggle("lane-muted", this.overlayMuted);
      }
    }

    _getOverlayEffectiveWindow(clip) {
      const fullDur = Math.max(0.15, Number(clip?.duration) || 0.15);
      const trimStart = clamp(Number(clip?.trim_start) || 0, 0, Math.max(0, fullDur - MIN_CLIP_DURATION));
      const rawEnd = clip?.trim_end;
      const trimEnd =
        rawEnd === null || rawEnd === undefined || Number(rawEnd) <= 0 || Number(rawEnd) >= fullDur - 0.01
          ? fullDur
          : clamp(Number(rawEnd), trimStart + MIN_CLIP_DURATION, fullDur);
      const effDur = Math.max(MIN_CLIP_DURATION, trimEnd - trimStart);
      return { fullDur, trimStart, trimEnd, effDur };
    }

    setLoopRange(start, end, active) {
      this.loopRange = {
        active: Boolean(active && end > start),
        start: Number(start) || 0,
        end: Number(end) || 0,
      };
      this.renderRuler();
    }

    setVideoEdits({ video_trim_start, video_trim_end, video_cuts }) {
      this.videoTrimStart = clamp(Number(video_trim_start) || 0, 0, Math.max(0, this.durationSec - MIN_VIDEO_WINDOW));
      this.videoTrimEnd =
        video_trim_end === null || video_trim_end === undefined || video_trim_end <= 0 || video_trim_end >= this.durationSec - 0.02
          ? null
          : clamp(Number(video_trim_end), this.videoTrimStart + MIN_VIDEO_WINDOW, this.durationSec);
      this.videoCuts = this._normalizeCuts(video_cuts || [], 0, this.durationSec);
      this.selectedCutIdx = -1;
      this.renderFilmstripTrack();
      this.renderRuler();
    }

    setVideoTrimInAtPlayhead() {
      const trimOut = this.getEffectiveVideoTrimEnd();
      const nextIn = round3(clamp(this.playheadSec, 0, Math.max(0, trimOut - MIN_VIDEO_WINDOW)));
      this.videoTrimStart = nextIn;
      this.videoCuts = this._normalizeCuts(this.videoCuts, this.videoTrimStart, trimOut);
      this.renderFilmstripTrack();
      this.renderRuler();
      this.onVideoEditsChanged(this.getVideoEdits(), true);
      return nextIn;
    }

    setVideoTrimOutAtPlayhead() {
      const nextOut = round3(clamp(this.playheadSec, this.videoTrimStart + MIN_VIDEO_WINDOW, this.durationSec));
      this.videoTrimEnd = nextOut >= this.durationSec - 0.02 ? null : nextOut;
      const trimOut = this.getEffectiveVideoTrimEnd();
      this.videoCuts = this._normalizeCuts(this.videoCuts, this.videoTrimStart, trimOut);
      this.renderFilmstripTrack();
      this.renderRuler();
      this.onVideoEditsChanged(this.getVideoEdits(), true);
      return trimOut;
    }

    addVideoCutAtPlayhead(defaultSpanSec = 2.5) {
      const trimIn = this.videoTrimStart;
      const trimOut = this.getEffectiveVideoTrimEnd();
      if (trimOut - trimIn < MIN_CUT_DURATION * 2) {
        return { ok: false, reason: "Active video range is too short to add a cut." };
      }
      let start = clamp(this.playheadSec, trimIn, trimOut - MIN_CUT_DURATION);
      let end = clamp(start + defaultSpanSec, start + MIN_CUT_DURATION, trimOut);
      if (end - start < MIN_CUT_DURATION) {
        start = Math.max(trimIn, trimOut - defaultSpanSec);
        end = trimOut;
      }
      this.videoCuts = this._normalizeCuts([...this.videoCuts, { start, end }], trimIn, trimOut);
      this.selectedCutIdx = this.videoCuts.findIndex((c) => Math.abs(c.start - start) < 0.05 || (start >= c.start && start <= c.end));
      this.renderFilmstripTrack();
      this.renderRuler();
      this.onVideoEditsChanged(this.getVideoEdits(), true);
      return { ok: true, start: round3(start), end: round3(end) };
    }

    addVideoCutRange(start, end) {
      const trimIn = this.videoTrimStart;
      const trimOut = this.getEffectiveVideoTrimEnd();
      const s = round3(clamp(Math.min(start, end), trimIn, trimOut));
      const e = round3(clamp(Math.max(start, end), trimIn, trimOut));
      if (e - s < MIN_CUT_DURATION) {
        return { ok: false, reason: "Cut section must be at least 0.15s long." };
      }
      this.videoCuts = this._normalizeCuts([...this.videoCuts, { start: s, end: e }], trimIn, trimOut);
      this.renderFilmstripTrack();
      this.renderRuler();
      this.onVideoEditsChanged(this.getVideoEdits(), true);
      return { ok: true, start: s, end: e };
    }

    removeVideoCut(index) {
      if (index < 0 || index >= this.videoCuts.length) return false;
      this.videoCuts.splice(index, 1);
      this.selectedCutIdx = -1;
      this.renderFilmstripTrack();
      this.renderRuler();
      this.onVideoEditsChanged(this.getVideoEdits(), true);
      return true;
    }

    resetVideoEdits() {
      this.videoTrimStart = 0;
      this.videoTrimEnd = null;
      this.videoCuts = [];
      this.selectedCutIdx = -1;
      this.renderFilmstripTrack();
      this.renderRuler();
      this.onVideoEditsChanged(this.getVideoEdits(), true);
    }

    setZoom(nextPxPerSec, anchorClientX = null) {
      const clamped = clamp(Number(nextPxPerSec) || 85, MIN_PX_PER_SEC, MAX_PX_PER_SEC);
      if (Math.abs(clamped - this.pxPerSec) < 0.05) return this.pxPerSec;

      // Preserve viewport anchor time when zooming
      const vpRect = this.viewport.getBoundingClientRect();
      const anchorOffsetPx =
        anchorClientX !== null
          ? clamp(anchorClientX - vpRect.left, 0, vpRect.width)
          : clamp(this.timeToX(this.playheadSec) - this.viewport.scrollLeft, 0, vpRect.width);
      const anchorTime = this.xToTime(this.viewport.scrollLeft + anchorOffsetPx);

      this.pxPerSec = clamped;
      this._updateStageWidth();
      this.renderAll();

      const nextScrollLeft = Math.max(0, this.timeToX(anchorTime) - anchorOffsetPx);
      this.viewport.scrollLeft = nextScrollLeft;
      this.onZoomChanged(Math.round(this.pxPerSec));
      return this.pxPerSec;
    }

    zoomToFit() {
      const vpWidth = Math.max(300, this.viewport.clientWidth - 24);
      const targetPx = clamp(vpWidth / Math.max(1, this.durationSec), MIN_PX_PER_SEC, MAX_PX_PER_SEC);
      this.pxPerSec = targetPx;
      this._updateStageWidth();
      this.renderAll();
      this.viewport.scrollLeft = 0;
      this.onZoomChanged(Math.round(this.pxPerSec));
      return Math.round(this.pxPerSec);
    }

    splitSelectedAtPlayhead() {
      const t = round3(this.playheadSec);
      let seg = this.segments.find((s) => s.id === this.selectedSegId);
      if (!seg || !(t > seg.start + MIN_CLIP_DURATION && t < seg.end - MIN_CLIP_DURATION)) {
        // Fallback: check if any clip spans the red playhead
        seg = this.segments.find((s) => t > s.start + MIN_CLIP_DURATION && t < s.end - MIN_CLIP_DURATION);
      }
      if (!seg) {
        return {
          ok: false,
          reason: "Place the red playhead inside a clip (at least 0.15s from its edges) before splitting.",
        };
      }

      const ratio = (t - seg.start) / Math.max(0.01, seg.end - seg.start);
      const [kmLeft, kmRight] = splitTextProportionally(seg.km_text || "", ratio);
      const [srcLeft, srcRight] = splitTextProportionally(seg.source_text || seg.zh_text || "", ratio);

      const maxId = this.segments.reduce((m, s) => Math.max(m, Number(s.id) || 0), 0);
      const newId = maxId + 1;
      const oldEnd = seg.end;
      const oldOrigEnd = seg.orig_end ?? oldEnd;

      const segA = {
        ...seg,
        end: t,
        km_text: kmLeft,
        source_text: srcLeft,
        zh_text: srcLeft,
        aligned_audio_relpath: null,
      };
      const segB = {
        ...seg,
        id: newId,
        start: t,
        end: oldEnd,
        orig_start: t,
        orig_end: oldOrigEnd,
        trim_start_sec: 0,
        trim_end_sec: 0,
        km_text: kmRight,
        source_text: srcRight,
        zh_text: srcRight,
        raw_tts_audio_relpath: null,
        tts_audio_relpath: null,
        tts_duration_sec: null,
        aligned_audio_relpath: null,
        applied_atempo: null,
        waveform_peaks: null,
      };

      const nextList = [];
      for (const item of this.segments) {
        if (item.id === seg.id) {
          nextList.push(segA, segB);
        } else {
          nextList.push(item);
        }
      }
      nextList.sort((a, b) => a.start - b.start);
      this.segments = nextList;
      this.selectedSegId = newId;
      this.renderVoiceAndSubtitleTracks();
      this.renderBgmTrack();
      this.onSegmentsSplit(this.segments, newId);
      return { ok: true, newSegId: newId };
    }

    deleteSelectedClip(ripple = false) {
      if (this.segments.length <= 1) {
        return { ok: false, reason: "Cannot delete the last remaining clip on the timeline." };
      }
      const idx = this.segments.findIndex((s) => s.id === this.selectedSegId);
      if (idx === -1) {
        return { ok: false, reason: "Select a clip on A1 • Khmer Dub to delete." };
      }
      const removed = this.segments[idx];
      const removedDur = Math.max(0, removed.end - removed.start);
      this.segments.splice(idx, 1);

      if (ripple && removedDur > 0) {
        for (let i = idx; i < this.segments.length; i++) {
          const s = this.segments[i];
          const dur = s.end - s.start;
          s.start = round3(Math.max(0, s.start - removedDur));
          s.end = round3(s.start + dur);
        }
      }

      const nextSeg = this.segments[Math.min(idx, this.segments.length - 1)] || null;
      this.selectedSegId = nextSeg ? nextSeg.id : null;
      this.renderVoiceAndSubtitleTracks();
      this.renderBgmTrack();
      this.onSegmentDeleted(this.segments, this.selectedSegId);
      return { ok: true, nextSegId: this.selectedSegId };
    }

    resetSelectedClipTiming() {
      const seg = this.segments.find((s) => s.id === this.selectedSegId);
      if (!seg) return false;
      const origS = seg.orig_start !== undefined && seg.orig_start !== null ? Number(seg.orig_start) : seg.start;
      const origE = seg.orig_end !== undefined && seg.orig_end !== null ? Number(seg.orig_end) : seg.end;
      seg.start = round3(Math.max(0, origS));
      seg.end = round3(Math.max(seg.start + MIN_CLIP_DURATION, origE));
      seg.trim_start_sec = 0;
      seg.trim_end_sec = 0;
      this.segments.sort((a, b) => a.start - b.start);
      this.renderVoiceAndSubtitleTracks();
      this.renderBgmTrack();
      this.onSegmentTimingChanged(seg, true);
      return true;
    }

    // ================= SNAP ENGINE =================
    _computeSnap(rawSec, excludeSegId = null) {
      if (!this.snapEnabled) {
        return { sec: round3(rawSec), snapped: false };
      }
      const thresholdSec = SNAP_PIXEL_THRESHOLD / Math.max(1, this.pxPerSec);
      const candidates = [0, this.durationSec, this.playheadSec, this.videoTrimStart, this.getEffectiveVideoTrimEnd()];

      for (const c of this.videoCuts) {
        candidates.push(c.start, c.end);
      }
      for (const seg of this.segments) {
        if (seg.id === excludeSegId) continue;
        candidates.push(seg.start, seg.end);
      }

      // Grid tick snap
      const gridStep = this.pxPerSec >= 110 ? 0.25 : this.pxPerSec >= 45 ? 0.5 : this.pxPerSec >= 18 ? 1.0 : 5.0;
      const nearestGrid = Math.round(rawSec / gridStep) * gridStep;
      candidates.push(nearestGrid);

      let best = rawSec;
      let bestDist = thresholdSec;
      let snapped = false;
      for (const cand of candidates) {
        const d = Math.abs(rawSec - cand);
        if (d <= bestDist) {
          bestDist = d;
          best = cand;
          snapped = true;
        }
      }
      return { sec: round3(clamp(best, 0, this.durationSec)), snapped };
    }

    _showSnapGuide(sec) {
      this.snapGuideEl.style.left = `${this.timeToX(sec)}px`;
      this.snapGuideEl.classList.remove("hidden");
    }

    _hideSnapGuide() {
      this.snapGuideEl.classList.add("hidden");
    }

    // ================= RENDERING =================
    _updateStageWidth() {
      const vpW = this.viewport ? this.viewport.clientWidth : 1000;
      this.stageWidth = Math.max(vpW, Math.ceil((this.durationSec + 1.5) * this.pxPerSec));
      this.stage.style.width = `${this.stageWidth}px`;
    }

    renderAll() {
      this.renderRuler();
      this.renderFilmstripTrack();
      this.renderVoiceAndSubtitleTracks();
      this.renderOverlayAudioTrack();
      this.renderBgmTrack();
      this.setPlayhead(this.playheadSec, false);
    }

    renderRuler() {
      const canvas = this.rulerCanvas;
      if (!canvas) return;
      const height = 28;
      const width = this.stageWidth;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      // Guard canvas max pixel width for very long videos at extreme zoom
      const maxCanvasCss = 15000;
      const renderW = Math.min(width, maxCanvasCss);

      canvas.width = Math.round(renderW * dpr);
      canvas.height = Math.round(height * dpr);
      canvas.style.width = `${renderW}px`;
      canvas.style.height = `${height}px`;

      const ctx = canvas.getContext("2d");
      if (!ctx) return;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, renderW, height);

      // Background
      ctx.fillStyle = "#0d111a";
      ctx.fillRect(0, 0, renderW, height);

      // Loop Range Highlight on Ruler
      if (this.loopRange.active && this.loopRange.end > this.loopRange.start) {
        const lx = this.timeToX(this.loopRange.start);
        const lw = Math.max(4, this.timeToX(this.loopRange.end) - lx);
        ctx.fillStyle = "rgba(245, 158, 11, 0.25)";
        ctx.fillRect(lx, 0, lw, height);
        ctx.fillStyle = "#f59e0b";
        ctx.fillRect(lx, 0, lw, 3);
      }

      // V1 Trim Out-of-bounds dim on Ruler
      const trimIn = this.videoTrimStart;
      const trimOut = this.getEffectiveVideoTrimEnd();
      if (trimIn > 0.02) {
        ctx.fillStyle = "rgba(239, 68, 68, 0.14)";
        ctx.fillRect(0, 0, this.timeToX(trimIn), height);
      }
      if (trimOut < this.durationSec - 0.02) {
        const ox = this.timeToX(trimOut);
        ctx.fillStyle = "rgba(239, 68, 68, 0.14)";
        ctx.fillRect(ox, 0, Math.max(0, renderW - ox), height);
      }

      // Choose clean major/minor tick intervals
      const majorCandidates = [0.5, 1, 2, 5, 10, 15, 30, 60, 120];
      let majorSec = 5;
      for (const c of majorCandidates) {
        if (c * this.pxPerSec >= 68) {
          majorSec = c;
          break;
        }
      }
      const minorDivs = majorSec >= 10 ? 5 : majorSec >= 2 ? 4 : 2;
      const minorSec = majorSec / minorDivs;

      ctx.strokeStyle = "rgba(148, 163, 184, 0.28)";
      ctx.lineWidth = 1;
      ctx.font = '500 10px "JetBrains Mono", monospace';
      ctx.fillStyle = "#94a3b8";
      ctx.textBaseline = "top";

      const maxTime = Math.min(this.durationSec + 2, renderW / this.pxPerSec);
      const totalSteps = Math.ceil(maxTime / minorSec);
      for (let i = 0; i <= totalSteps; i++) {
        const t = i * minorSec;
        const x = Math.round(t * this.pxPerSec) + 0.5;
        if (x > renderW) break;
        const isMajor = i % minorDivs === 0;
        ctx.beginPath();
        ctx.moveTo(x, isMajor ? 10 : 19);
        ctx.lineTo(x, height);
        ctx.stroke();

        if (isMajor) {
          ctx.fillText(formatRulerTime(t), x + 4, 3);
        }
      }

      // Trim In / Out green bracket pins on ruler
      if (trimIn > 0.02) {
        const ix = this.timeToX(trimIn);
        ctx.fillStyle = "#10b981";
        ctx.fillRect(ix - 1, 0, 2, height);
      }
      if (trimOut < this.durationSec - 0.02) {
        const ox = this.timeToX(trimOut);
        ctx.fillStyle = "#10b981";
        ctx.fillRect(ox - 1, 0, 2, height);
      }
    }

    renderFilmstripTrack() {
      const lane = this.filmstripLane;
      if (!lane) return;
      lane.innerHTML = "";

      const videoPxW = Math.max(40, this.timeToX(this.durationSec));
      const stripBar = document.createElement("div");
      stripBar.className = "v1-strip-base";
      stripBar.style.left = "0px";
      stripBar.style.width = `${videoPxW}px`;
      lane.appendChild(stripBar);

      // Filmstrip thumbnails
      if (this.filmstripFrames.length) {
        const frag = document.createDocumentFragment();
        for (const fr of this.filmstripFrames) {
          const tile = document.createElement("div");
          tile.className = "filmstrip-tile";
          const left = this.timeToX(fr.time_sec);
          const width = Math.max(12, this.timeToX(fr.span_sec || 2) + 1);
          tile.style.left = `${left}px`;
          tile.style.width = `${width}px`;
          const img = document.createElement("img");
          img.src = fr.url;
          img.alt = "";
          img.loading = "lazy";
          img.draggable = false;
          tile.appendChild(img);
          frag.appendChild(tile);
        }
        lane.appendChild(frag);
      }

      // V1 Active Window + Trim Masks + Draggable Trim In/Out Handles
      const trimIn = clamp(this.videoTrimStart, 0, Math.max(0, this.durationSec - MIN_VIDEO_WINDOW));
      const trimOut = this.getEffectiveVideoTrimEnd();
      const inX = this.timeToX(trimIn);
      const outX = this.timeToX(trimOut);

      // Left Trimmed-Out Mask
      if (inX > 1) {
        const leftMask = document.createElement("div");
        leftMask.className = "v1-trim-mask v1-trim-mask-left";
        leftMask.style.left = "0px";
        leftMask.style.width = `${inX}px`;
        leftMask.title = `Trimmed out (00:00.0 – ${formatShortTime(trimIn)})`;
        lane.appendChild(leftMask);
      }

      // Right Trimmed-Out Mask
      if (videoPxW - outX > 1) {
        const rightMask = document.createElement("div");
        rightMask.className = "v1-trim-mask v1-trim-mask-right";
        rightMask.style.left = `${outX}px`;
        rightMask.style.width = `${Math.max(0, videoPxW - outX)}px`;
        rightMask.title = `Trimmed out (${formatShortTime(trimOut)} – ${formatShortTime(this.durationSec)})`;
        lane.appendChild(rightMask);
      }

      // Active Video Border Highlight
      const activeFrame = document.createElement("div");
      activeFrame.className = "v1-active-window";
      activeFrame.style.left = `${inX}px`;
      activeFrame.style.width = `${Math.max(8, outX - inX)}px`;
      lane.appendChild(activeFrame);

      // Cut Regions on V1
      this.videoCuts.forEach((cut, idx) => {
        const cLeft = this.timeToX(cut.start);
        const cWidth = Math.max(14, this.timeToX(cut.end) - cLeft);
        const cutEl = document.createElement("div");
        cutEl.className = `v1-cut-region${idx === this.selectedCutIdx ? " selected" : ""}`;
        cutEl.style.left = `${cLeft}px`;
        cutEl.style.width = `${cWidth}px`;
        cutEl.dataset.cutIdx = String(idx);
        cutEl.title = `Cut Video Section (${formatShortTime(cut.start)} → ${formatShortTime(
          cut.end
        )}) • Drag edges to adjust or click × to restore`;

        const hLeft = document.createElement("div");
        hLeft.className = "v1-cut-handle v1-cut-handle-left";
        const hRight = document.createElement("div");
        hRight.className = "v1-cut-handle v1-cut-handle-right";

        const label = document.createElement("span");
        label.className = "v1-cut-label";
        label.textContent = `✂ ${formatShortTime(cut.start)}–${formatShortTime(cut.end)}`;

        const rmBtn = document.createElement("button");
        rmBtn.type = "button";
        rmBtn.className = "v1-cut-remove-btn";
        rmBtn.textContent = "×";
        rmBtn.title = "Remove this cut section";
        rmBtn.addEventListener("mousedown", (e) => e.stopPropagation());
        rmBtn.addEventListener("click", (e) => {
          e.stopPropagation();
          this.removeVideoCut(idx);
        });

        cutEl.appendChild(hLeft);
        cutEl.appendChild(label);
        cutEl.appendChild(rmBtn);
        cutEl.appendChild(hRight);

        hLeft.addEventListener("mousedown", (e) => {
          e.stopPropagation();
          e.preventDefault();
          this.selectedCutIdx = idx;
          this.drag = {
            type: "v1-cut-left",
            cutIdx: idx,
            startX: e.clientX,
            origStart: cut.start,
            origEnd: cut.end,
          };
        });
        hRight.addEventListener("mousedown", (e) => {
          e.stopPropagation();
          e.preventDefault();
          this.selectedCutIdx = idx;
          this.drag = {
            type: "v1-cut-right",
            cutIdx: idx,
            startX: e.clientX,
            origStart: cut.start,
            origEnd: cut.end,
          };
        });
        cutEl.addEventListener("mousedown", (e) => {
          if (e.target === rmBtn || e.target === hLeft || e.target === hRight) return;
          e.stopPropagation();
          e.preventDefault();
          this.selectedCutIdx = idx;
          this.drag = {
            type: "v1-cut-move",
            cutIdx: idx,
            startX: e.clientX,
            origStart: cut.start,
            origEnd: cut.end,
          };
          this.renderFilmstripTrack();
        });

        lane.appendChild(cutEl);
      });

      // Draggable Left Trim-In Handle
      const inHandle = document.createElement("div");
      inHandle.className = "v1-trim-handle v1-trim-handle-in";
      inHandle.style.left = `${inX}px`;
      inHandle.title = `Drag to trim Video Start (In: ${formatShortTime(trimIn)})`;
      inHandle.innerHTML = `<span class="v1-handle-grip"></span>`;
      inHandle.addEventListener("mousedown", (e) => {
        e.stopPropagation();
        e.preventDefault();
        this.drag = {
          type: "v1-trim-in",
          startX: e.clientX,
          origVal: trimIn,
        };
      });
      lane.appendChild(inHandle);

      // Draggable Right Trim-Out Handle
      const outHandle = document.createElement("div");
      outHandle.className = "v1-trim-handle v1-trim-handle-out";
      outHandle.style.left = `${Math.max(8, outX - 10)}px`;
      outHandle.title = `Drag to trim Video End (Out: ${formatShortTime(trimOut)})`;
      outHandle.innerHTML = `<span class="v1-handle-grip"></span>`;
      outHandle.addEventListener("mousedown", (e) => {
        e.stopPropagation();
        e.preventDefault();
        this.drag = {
          type: "v1-trim-out",
          startX: e.clientX,
          origVal: trimOut,
        };
      });
      lane.appendChild(outHandle);
    }

    renderVoiceAndSubtitleTracks() {
      const vLane = this.voiceClipsLane;
      const sLane = this.subtitlesLane;
      if (!vLane || !sLane) return;

      vLane.innerHTML = "";
      sLane.innerHTML = "";
      this._voiceClipEls.clear();
      this._subBlockEls.clear();
      vLane.classList.toggle("lane-muted", this.vocalsMuted);

      const vFrag = document.createDocumentFragment();
      const sFrag = document.createDocumentFragment();

      for (const seg of this.segments) {
        const left = this.timeToX(seg.start);
        const width = Math.max(18, this.timeToX(Math.max(MIN_CLIP_DURATION, seg.end - seg.start)));
        const spkIdx = this.speakerColorMap.get(seg.speaker_id) ?? 0;
        const isSelected = seg.id === this.selectedSegId;
        const hasAudio = Boolean(seg.tts_audio_relpath || seg.aligned_audio_relpath);

        // --- Track 2: Voice Clip Element ---
        const clipEl = document.createElement("div");
        clipEl.className = `tl-voice-clip spk-${spkIdx}${isSelected ? " selected" : ""}`;
        clipEl.style.left = `${left}px`;
        clipEl.style.width = `${width}px`;
        clipEl.dataset.segId = String(seg.id);

        // Top Badges
        const topBar = document.createElement("div");
        topBar.className = "clip-top-badges";

        const dot = document.createElement("span");
        dot.className = hasAudio ? "clip-ready-dot" : "clip-draft-dot";
        dot.title = hasAudio ? "48kHz Khmer audio ready" : "Draft (not yet synthesized)";
        topBar.appendChild(dot);

        const spkShort = String(seg.speaker_id || "S1").replace("SPEAKER_", "S");
        const spkTag = document.createElement("span");
        spkTag.textContent = spkShort;
        topBar.appendChild(spkTag);

        if (seg.emotion && seg.emotion !== "Neutral") {
          const emoTag = document.createElement("span");
          emoTag.className = "clip-mini-tag";
          emoTag.textContent = seg.emotion;
          topBar.appendChild(emoTag);
        }

        const badgeLabel = this.getVoiceBadgeLabel
          ? this.getVoiceBadgeLabel(seg)
          : (() => {
              const vp = String(seg.voice_profile || "clone");
              if (vp.startsWith("preset:")) return vp.slice(7).replace(/_/g, " ");
              if (vp.startsWith("custom:")) return "Custom";
              if (vp.startsWith("bank:")) return `🎭 ${vp.split(":").pop()}`;
              return "";
            })();
        if (badgeLabel) {
          const vTag = document.createElement("span");
          vTag.className = "clip-mini-tag";
          vTag.textContent = badgeLabel;
          vTag.title = `Voice: ${badgeLabel}`;
          topBar.appendChild(vTag);
        }

        // Waveform Canvas
        const wfCanvas = document.createElement("canvas");
        wfCanvas.className = "clip-waveform-canvas";
        this._drawClipWaveform(wfCanvas, seg.waveform_peaks, width, hasAudio);

        // Bottom Khmer Text
        const textBar = document.createElement("div");
        textBar.className = "clip-bottom-text";
        textBar.textContent = (seg.km_text || seg.source_text || "").trim() || "(empty)";

        // Edge Trim Handles
        const leftHandle = document.createElement("div");
        leftHandle.className = "clip-edge-handle clip-handle-left";
        leftHandle.title = "Drag to adjust clip start time";
        const rightHandle = document.createElement("div");
        rightHandle.className = "clip-edge-handle clip-handle-right";
        rightHandle.title = "Drag to adjust clip end time";

        clipEl.appendChild(leftHandle);
        clipEl.appendChild(topBar);
        clipEl.appendChild(wfCanvas);
        clipEl.appendChild(textBar);
        clipEl.appendChild(rightHandle);

        // Mouse Interactions on Voice Clip
        leftHandle.addEventListener("mousedown", (e) => {
          e.stopPropagation();
          e.preventDefault();
          this._startClipDrag("clip-trim-left", seg, e.clientX);
        });
        rightHandle.addEventListener("mousedown", (e) => {
          e.stopPropagation();
          e.preventDefault();
          this._startClipDrag("clip-trim-right", seg, e.clientX);
        });
        clipEl.addEventListener("mousedown", (e) => {
          if (e.target === leftHandle || e.target === rightHandle) return;
          e.stopPropagation();
          e.preventDefault();
          this._startClipDrag("clip-move", seg, e.clientX);
        });
        clipEl.addEventListener("dblclick", (e) => {
          e.stopPropagation();
          this.setPlayhead(seg.start, false);
          this.onSeek(seg.start);
        });

        this._voiceClipEls.set(seg.id, clipEl);
        vFrag.appendChild(clipEl);

        // --- Track 4: Synced Subtitle Block ---
        const subEl = document.createElement("div");
        subEl.className = `tl-sub-block${isSelected ? " selected" : ""}`;
        subEl.style.left = `${left}px`;
        subEl.style.width = `${width}px`;
        subEl.dataset.segId = String(seg.id);
        subEl.textContent = (seg.km_text || "").trim() || "…";
        subEl.title = `${formatShortTime(seg.start)} → ${formatShortTime(seg.end)}\n${seg.km_text || ""}`;

        subEl.addEventListener("mousedown", (e) => {
          e.stopPropagation();
          if (this.selectedSegId !== seg.id) {
            this.setSelectedSegment(seg.id, false);
          }
          this.onSelectSegment(seg.id);
        });
        subEl.addEventListener("dblclick", (e) => {
          e.stopPropagation();
          this.setPlayhead(seg.start, false);
          this.onSeek(seg.start);
        });

        this._subBlockEls.set(seg.id, subEl);
        sFrag.appendChild(subEl);
      }

      vLane.appendChild(vFrag);
      sLane.appendChild(sFrag);
    }

    renderOverlayAudioTrack() {
      const lane = this.overlayAudioLane;
      if (!lane) return;
      lane.innerHTML = "";
      this._overlayClipEls.clear();
      lane.classList.toggle("lane-muted", this.overlayMuted);

      if (!this.overlayClips.length) return;

      const frag = document.createDocumentFragment();
      for (const clip of this.overlayClips) {
        const win = this._getOverlayEffectiveWindow(clip);
        const clipStart = Math.max(0, Number(clip.start) || 0);
        const visibleDur = Math.max(
          MIN_CLIP_DURATION,
          Math.min(win.effDur, Math.max(MIN_CLIP_DURATION, this.durationSec - clipStart))
        );
        const left = this.timeToX(clipStart);
        const width = Math.max(24, this.timeToX(visibleDur));
        const isSelected = clip.id === this.selectedOverlayId;
        const isMuted = Boolean(clip.muted);

        const clipEl = document.createElement("div");
        clipEl.className = `tl-overlay-clip${isSelected ? " selected" : ""}${isMuted ? " clip-muted" : ""}`;
        clipEl.style.left = `${left}px`;
        clipEl.style.width = `${width}px`;
        clipEl.dataset.overlayId = String(clip.id);
        clipEl.title = `${clip.name} • Start: ${formatShortTime(clipStart)} • In/Out: ${win.trimStart.toFixed(
          2
        )}s–${win.trimEnd.toFixed(2)}s • Vol: ${Math.round((Number(clip.volume) || 0) * 100)}%${
          isMuted ? " [MUTED]" : ""
        } • Alt+Drag to Slip`;

        const topBar = document.createElement("div");
        topBar.className = "overlay-clip-top";

        const nameSpan = document.createElement("span");
        nameSpan.className = "overlay-clip-name";
        nameSpan.textContent = `${isMuted ? "🔇" : "🎵"} ${clip.name || "Sound"}`;

        const badges = document.createElement("span");
        badges.className = "overlay-clip-badges";
        const volTag = document.createElement("span");
        volTag.className = "clip-mini-tag";
        volTag.textContent = isMuted ? "MUTED" : `${Math.round((Number(clip.volume) || 0) * 100)}%`;
        const durTag = document.createElement("span");
        durTag.className = "clip-mini-tag";
        durTag.textContent = `${win.effDur.toFixed(1)}s`;
        badges.appendChild(volTag);
        badges.appendChild(durTag);

        topBar.appendChild(nameSpan);
        topBar.appendChild(badges);

        const wfCanvas = document.createElement("canvas");
        wfCanvas.className = "overlay-clip-waveform";
        let slicedPeaks = clip.waveform_peaks;
        if (Array.isArray(slicedPeaks) && slicedPeaks.length > 4) {
          const i0 = Math.floor((win.trimStart / win.fullDur) * slicedPeaks.length);
          const i1 = Math.max(i0 + 2, Math.ceil((win.trimEnd / win.fullDur) * slicedPeaks.length));
          slicedPeaks = slicedPeaks.slice(i0, i1);
        }
        this._drawOverlayWaveform(wfCanvas, slicedPeaks, width, Number(clip.volume) || 0);
        clipEl._wfCanvas = wfCanvas;

        const leftHandle = document.createElement("div");
        leftHandle.className = "clip-edge-handle clip-handle-left";
        leftHandle.dataset.edge = "left";
        leftHandle.title = "Drag to trim clip start";
        const rightHandle = document.createElement("div");
        rightHandle.className = "clip-edge-handle clip-handle-right";
        rightHandle.dataset.edge = "right";
        rightHandle.title = "Drag to trim clip end";

        clipEl.appendChild(leftHandle);
        clipEl.appendChild(topBar);
        clipEl.appendChild(wfCanvas);
        clipEl.appendChild(rightHandle);

        leftHandle.addEventListener("mousedown", (e) => {
          e.stopPropagation();
          e.preventDefault();
          this._startOverlayDrag("overlay-trim-left", clip, e.clientX);
        });
        rightHandle.addEventListener("mousedown", (e) => {
          e.stopPropagation();
          e.preventDefault();
          this._startOverlayDrag("overlay-trim-right", clip, e.clientX);
        });
        clipEl.addEventListener("mousedown", (e) => {
          if (e.target === leftHandle || e.target === rightHandle) return;
          e.stopPropagation();
          e.preventDefault();
          const dragType = e.altKey ? "overlay-slip" : "overlay-move";
          if (dragType === "overlay-slip") {
            clipEl.classList.add("slip-dragging");
          }
          this._startOverlayDrag(dragType, clip, e.clientX);
        });
        clipEl.addEventListener("dblclick", (e) => {
          e.stopPropagation();
          this.setPlayhead(clipStart, false);
          this.onSeek(clipStart);
        });

        this._overlayClipEls.set(clip.id, clipEl);
        frag.appendChild(clipEl);
      }

      lane.appendChild(frag);
    }

    _drawOverlayWaveform(canvas, peaks, cssWidth, volume) {
      const w = Math.max(16, Math.min(2400, Math.round(cssWidth)));
      const h = 32;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);

      const ctx = canvas.getContext("2d");
      if (!ctx) return;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);

      const mid = h / 2;
      const gainScale = clamp(Math.max(0.2, volume * 1.4), 0.2, 1.35);
      ctx.fillStyle = "rgba(233, 213, 255, 0.48)";

      if (Array.isArray(peaks) && peaks.length > 0) {
        const barStep = Math.max(2, w / peaks.length);
        const barW = Math.max(1, barStep * 0.68);
        for (let i = 0; i < peaks.length; i++) {
          const amp = clamp((Number(peaks[i]) || 0) * gainScale, 0.05, 1.0);
          const barH = Math.max(2, amp * (h - 4));
          const x = (i / peaks.length) * w;
          ctx.fillRect(x, mid - barH / 2, barW, barH);
        }
      } else {
        ctx.strokeStyle = "rgba(233, 213, 255, 0.35)";
        ctx.beginPath();
        ctx.moveTo(4, mid);
        ctx.lineTo(w - 4, mid);
        ctx.stroke();
      }
    }

    _drawClipWaveform(canvas, peaks, cssWidth, hasAudio) {
      const w = Math.max(16, Math.min(2400, Math.round(cssWidth)));
      const h = 42;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);

      const ctx = canvas.getContext("2d");
      if (!ctx) return;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);

      const mid = h / 2;
      ctx.fillStyle = hasAudio ? "rgba(255, 255, 255, 0.38)" : "rgba(255, 255, 255, 0.14)";

      if (Array.isArray(peaks) && peaks.length > 0) {
        const barStep = Math.max(2, w / peaks.length);
        const barW = Math.max(1, barStep * 0.68);
        for (let i = 0; i < peaks.length; i++) {
          const amp = clamp(Number(peaks[i]) || 0, 0.04, 1.0);
          const barH = Math.max(2, amp * (h - 6));
          const x = (i / peaks.length) * w;
          ctx.fillRect(x, mid - barH / 2, barW, barH);
        }
      } else {
        // Subtle dashed centerline for unsynthesized draft clips
        ctx.strokeStyle = "rgba(255, 255, 255, 0.22)";
        ctx.setLineDash([3, 3]);
        ctx.beginPath();
        ctx.moveTo(4, mid);
        ctx.lineTo(w - 4, mid);
        ctx.stroke();
      }
    }

    renderBgmTrack() {
      const canvas = this.bgmCanvas;
      if (!canvas) return;
      const height = 68;
      const maxCanvasCss = 15000;
      const renderW = Math.min(this.stageWidth, maxCanvasCss);
      const dpr = Math.min(window.devicePixelRatio || 1, 2);

      canvas.width = Math.round(renderW * dpr);
      canvas.height = Math.round(height * dpr);
      canvas.style.width = `${renderW}px`;
      canvas.style.height = `${height}px`;

      const ctx = canvas.getContext("2d");
      if (!ctx) return;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, renderW, height);

      // Subtle speech ducking zones background
      for (const seg of this.segments) {
        const sx = this.timeToX(seg.start);
        const sw = Math.max(2, this.timeToX(seg.end - seg.start));
        ctx.fillStyle = "rgba(59, 130, 246, 0.07)";
        ctx.fillRect(sx, 0, sw, height);
      }

      const mid = height / 2;
      ctx.strokeStyle = "rgba(148, 163, 184, 0.14)";
      ctx.beginPath();
      ctx.moveTo(0, mid);
      ctx.lineTo(renderW, mid);
      ctx.stroke();

      const peaks = this.backgroundPeaks;
      if (!peaks || !peaks.length) return;

      const videoW = Math.min(renderW, this.timeToX(this.durationSec));
      const gainScale = this.bgmMuted ? 0.22 : clamp(this.bgmVolume, 0.08, 1.5);
      ctx.fillStyle = this.bgmMuted ? "rgba(100, 116, 139, 0.42)" : "rgba(16, 185, 129, 0.62)";

      const stepPx = videoW / peaks.length;
      const barW = Math.max(1, stepPx * 0.72);
      for (let i = 0; i < peaks.length; i++) {
        const amp = clamp((Number(peaks[i]) || 0) * gainScale, 0.03, 1.0);
        const barH = Math.max(2, amp * (height - 10));
        const x = i * stepPx;
        ctx.fillRect(x, mid - barH / 2, barW, barH);
      }
    }

    // ================= INTERACTIVE DRAGGING & SCRUBBING =================
    _startClipDrag(type, seg, clientX) {
      if (this.selectedSegId !== seg.id) {
        this.setSelectedSegment(seg.id, false);
        this.onSelectSegment(seg.id);
      }
      this.drag = {
        type,
        seg,
        startX: clientX,
        origStart: seg.start,
        origEnd: seg.end,
        moved: false,
      };
    }

    _startOverlayDrag(type, clip, clientX) {
      if (this.selectedOverlayId !== clip.id) {
        this.setSelectedOverlayClip(clip.id, false);
      }
      this.onSelectOverlayClip(clip.id);
      const win = this._getOverlayEffectiveWindow(clip);
      this.drag = {
        type,
        clip,
        startX: clientX,
        origStart: Number(clip.start) || 0,
        origTrimStart: win.trimStart,
        origTrimEnd: win.trimEnd,
        fullDur: win.fullDur,
        moved: false,
      };
    }

    _startScrub(clientX) {
      const sec = this.clientXToTime(clientX);
      this.drag = { type: "scrub" };
      this.onScrubStart();
      this.setPlayhead(sec, false);
      this.onSeek(sec);
    }

    _bindGlobalEvents() {
      // Ruler click & drag scrubbing
      this.rulerRow.addEventListener("mousedown", (e) => {
        if (e.button !== 0) return;
        e.preventDefault();
        this._startScrub(e.clientX);
      });

      // Red Playhead head dragging
      const playheadHead = this.playheadEl.querySelector(".tl-playhead-head");
      if (playheadHead) {
        playheadHead.addEventListener("mousedown", (e) => {
          if (e.button !== 0) return;
          e.stopPropagation();
          e.preventDefault();
          this._startScrub(e.clientX);
        });
      }

      // Filmstrip lane: Shift+Drag paints a new cut section; plain click scrubs
      this.filmstripLane.addEventListener("mousedown", (e) => {
        if (e.button !== 0) return;
        if (e.target.closest(".v1-trim-handle") || e.target.closest(".v1-cut-region")) return;
        e.preventDefault();
        if (e.shiftKey) {
          const anchorT = clamp(this.clientXToTime(e.clientX), this.videoTrimStart, this.getEffectiveVideoTrimEnd());
          const previewEl = document.createElement("div");
          previewEl.className = "v1-cut-region v1-cut-preview";
          previewEl.style.left = `${this.timeToX(anchorT)}px`;
          previewEl.style.width = "2px";
          this.filmstripLane.appendChild(previewEl);
          this.drag = { type: "v1-cut-paint", anchorT, currentT: anchorT, previewEl };
        } else {
          this._startScrub(e.clientX);
        }
      });

      // Clicking empty space in A1, A2, A3, or SUB lanes scrubs playhead
      [this.voiceClipsLane, this.overlayAudioLane, this.bgmCanvas?.parentElement, this.subtitlesLane].forEach((lane) => {
        if (!lane) return;
        lane.addEventListener("mousedown", (e) => {
          if (e.button !== 0) return;
          if (
            e.target.closest(".tl-voice-clip") ||
            e.target.closest(".tl-overlay-clip") ||
            e.target.closest(".tl-sub-block")
          ) {
            return;
          }
          e.preventDefault();
          this._startScrub(e.clientX);
        });
      });

      // Ctrl/Cmd + Mouse Wheel zoom over timeline
      this.viewport.addEventListener(
        "wheel",
        (e) => {
          if (e.ctrlKey || e.metaKey) {
            e.preventDefault();
            const factor = e.deltaY < 0 ? 1.15 : 0.87;
            this.setZoom(this.pxPerSec * factor, e.clientX);
          }
        },
        { passive: false }
      );

      // Window mousemove & mouseup
      window.addEventListener("mousemove", (e) => this._onMouseMove(e));
      window.addEventListener("mouseup", () => this._onMouseUp());
      window.addEventListener("resize", () => {
        this._updateStageWidth();
        this.renderRuler();
        this.renderBgmTrack();
      });
    }

    _onMouseMove(e) {
      if (!this.drag) return;
      const d = this.drag;

      if (d.type === "scrub") {
        const sec = this.clientXToTime(e.clientX);
        this.setPlayhead(sec, false);
        this.onSeek(sec);
        return;
      }

      if (d.type === "clip-move" || d.type === "clip-trim-left" || d.type === "clip-trim-right") {
        const dx = e.clientX - d.startX;
        if (Math.abs(dx) > 2) d.moved = true;
        if (!d.moved) return;

        const dt = dx / Math.max(1, this.pxPerSec);
        const seg = d.seg;
        let snappedAt = null;

        if (d.type === "clip-move") {
          const dur = d.origEnd - d.origStart;
          const rawStart = clamp(d.origStart + dt, 0, Math.max(0, this.durationSec - dur));
          const snapL = this._computeSnap(rawStart, seg.id);
          const snapR = this._computeSnap(rawStart + dur, seg.id);

          let finalStart = rawStart;
          if (snapL.snapped && (!snapR.snapped || Math.abs(snapL.sec - rawStart) <= Math.abs(snapR.sec - (rawStart + dur)))) {
            finalStart = clamp(snapL.sec, 0, Math.max(0, this.durationSec - dur));
            snappedAt = finalStart;
          } else if (snapR.snapped) {
            finalStart = clamp(snapR.sec - dur, 0, Math.max(0, this.durationSec - dur));
            snappedAt = finalStart + dur;
          }
          seg.start = round3(finalStart);
          seg.end = round3(finalStart + dur);
        } else if (d.type === "clip-trim-left") {
          const maxStart = d.origEnd - MIN_CLIP_DURATION;
          const rawStart = clamp(d.origStart + dt, 0, maxStart);
          const snap = this._computeSnap(rawStart, seg.id);
          seg.start = round3(clamp(snap.sec, 0, maxStart));
          if (snap.snapped) snappedAt = seg.start;
        } else if (d.type === "clip-trim-right") {
          const minEnd = d.origStart + MIN_CLIP_DURATION;
          const rawEnd = clamp(d.origEnd + dt, minEnd, this.durationSec);
          const snap = this._computeSnap(rawEnd, seg.id);
          seg.end = round3(clamp(snap.sec, minEnd, this.durationSec));
          if (snap.snapped) snappedAt = seg.end;
        }

        if (snappedAt !== null) this._showSnapGuide(snappedAt);
        else this._hideSnapGuide();

        // Live 60fps DOM update for clip + subtitle block
        const left = this.timeToX(seg.start);
        const width = Math.max(18, this.timeToX(seg.end - seg.start));
        const clipEl = this._voiceClipEls.get(seg.id);
        if (clipEl) {
          clipEl.style.left = `${left}px`;
          clipEl.style.width = `${width}px`;
        }
        const subEl = this._subBlockEls.get(seg.id);
        if (subEl) {
          subEl.style.left = `${left}px`;
          subEl.style.width = `${width}px`;
        }

        this.onSegmentTimingChanged(seg, false);
        return;
      }

      if (
        d.type === "overlay-move" ||
        d.type === "overlay-trim-left" ||
        d.type === "overlay-trim-right" ||
        d.type === "overlay-slip"
      ) {
        const dx = e.clientX - d.startX;
        if (Math.abs(dx) > 2) d.moved = true;
        if (!d.moved) return;

        const dt = dx / Math.max(1, this.pxPerSec);
        const clip = d.clip;
        let snappedAt = null;

        if (d.type === "overlay-move") {
          const effDur = Math.max(MIN_CLIP_DURATION, d.origTrimEnd - d.origTrimStart);
          const rawStart = clamp(d.origStart + dt, 0, Math.max(0, this.durationSec - 0.1));
          const snapL = this._computeSnap(rawStart, null);
          let finalStart = rawStart;
          if (snapL.snapped) {
            finalStart = clamp(snapL.sec, 0, Math.max(0, this.durationSec - 0.1));
            snappedAt = finalStart;
          }
          clip.start = round3(finalStart);
          const clipEl = this._overlayClipEls.get(clip.id);
          if (clipEl) {
            clipEl.style.left = `${this.timeToX(clip.start)}px`;
            const visDur = Math.max(
              MIN_CLIP_DURATION,
              Math.min(effDur, Math.max(MIN_CLIP_DURATION, this.durationSec - clip.start))
            );
            clipEl.style.width = `${Math.max(24, this.timeToX(visDur))}px`;
          }
        } else if (d.type === "overlay-slip") {
          const winLen = Math.max(MIN_CLIP_DURATION, d.origTrimEnd - d.origTrimStart);
          const maxTrimStart = Math.max(0, d.fullDur - winLen);
          const nextTrimStart = round3(clamp(d.origTrimStart + dt, 0, maxTrimStart));
          const nextTrimEnd = round3(Math.min(d.fullDur, nextTrimStart + winLen));
          clip.trim_start = nextTrimStart;
          clip.trim_end = nextTrimEnd >= d.fullDur - 0.01 ? null : nextTrimEnd;
          const clipEl = this._overlayClipEls.get(clip.id);
          if (clipEl && clipEl._wfCanvas && Array.isArray(clip.waveform_peaks) && clip.waveform_peaks.length > 4) {
            const i0 = Math.floor((nextTrimStart / d.fullDur) * clip.waveform_peaks.length);
            const i1 = Math.max(i0 + 2, Math.ceil((nextTrimEnd / d.fullDur) * clip.waveform_peaks.length));
            const width = clipEl.clientWidth || 60;
            this._drawOverlayWaveform(
              clipEl._wfCanvas,
              clip.waveform_peaks.slice(i0, i1),
              width,
              Number(clip.volume) || 0
            );
          }
        } else if (d.type === "overlay-trim-left") {
          const maxShift = d.origTrimEnd - d.origTrimStart - MIN_CLIP_DURATION;
          const minShift = Math.max(-d.origTrimStart, -d.origStart);
          const shift = clamp(dt, minShift, maxShift);
          clip.start = round3(Math.max(0, d.origStart + shift));
          clip.trim_start = round3(Math.max(0, d.origTrimStart + shift));
          const effDur = Math.max(MIN_CLIP_DURATION, d.origTrimEnd - clip.trim_start);
          const clipEl = this._overlayClipEls.get(clip.id);
          if (clipEl) {
            clipEl.style.left = `${this.timeToX(clip.start)}px`;
            const visDur = Math.max(
              MIN_CLIP_DURATION,
              Math.min(effDur, Math.max(MIN_CLIP_DURATION, this.durationSec - clip.start))
            );
            clipEl.style.width = `${Math.max(24, this.timeToX(visDur))}px`;
          }
        } else if (d.type === "overlay-trim-right") {
          const nextEnd = clamp(d.origTrimEnd + dt, d.origTrimStart + MIN_CLIP_DURATION, d.fullDur);
          clip.trim_end = nextEnd >= d.fullDur - 0.02 ? null : round3(nextEnd);
          const effEnd = clip.trim_end === null ? d.fullDur : clip.trim_end;
          const effDur = Math.max(MIN_CLIP_DURATION, effEnd - d.origTrimStart);
          const clipEl = this._overlayClipEls.get(clip.id);
          if (clipEl) {
            const visDur = Math.max(
              MIN_CLIP_DURATION,
              Math.min(effDur, Math.max(MIN_CLIP_DURATION, this.durationSec - clip.start))
            );
            clipEl.style.width = `${Math.max(24, this.timeToX(visDur))}px`;
          }
        }

        if (snappedAt !== null) this._showSnapGuide(snappedAt);
        else this._hideSnapGuide();

        this.onOverlayClipChanged(clip, false);
        return;
      }

      if (d.type === "v1-trim-in") {
        const dt = (e.clientX - d.startX) / Math.max(1, this.pxPerSec);
        const trimOut = this.getEffectiveVideoTrimEnd();
        const raw = clamp(d.origVal + dt, 0, Math.max(0, trimOut - MIN_VIDEO_WINDOW));
        const snap = this._computeSnap(raw);
        this.videoTrimStart = round3(clamp(snap.sec, 0, Math.max(0, trimOut - MIN_VIDEO_WINDOW)));
        if (snap.snapped) this._showSnapGuide(this.videoTrimStart);
        else this._hideSnapGuide();
        this.renderFilmstripTrack();
        this.renderRuler();
        this.onVideoEditsChanged(this.getVideoEdits(), false);
        return;
      }

      if (d.type === "v1-trim-out") {
        const dt = (e.clientX - d.startX) / Math.max(1, this.pxPerSec);
        const raw = clamp(d.origVal + dt, this.videoTrimStart + MIN_VIDEO_WINDOW, this.durationSec);
        const snap = this._computeSnap(raw);
        const val = round3(clamp(snap.sec, this.videoTrimStart + MIN_VIDEO_WINDOW, this.durationSec));
        this.videoTrimEnd = val >= this.durationSec - 0.02 ? null : val;
        if (snap.snapped) this._showSnapGuide(val);
        else this._hideSnapGuide();
        this.renderFilmstripTrack();
        this.renderRuler();
        this.onVideoEditsChanged(this.getVideoEdits(), false);
        return;
      }

      if (d.type === "v1-cut-left" || d.type === "v1-cut-right" || d.type === "v1-cut-move") {
        const cut = this.videoCuts[d.cutIdx];
        if (!cut) return;
        const dt = (e.clientX - d.startX) / Math.max(1, this.pxPerSec);
        const trimIn = this.videoTrimStart;
        const trimOut = this.getEffectiveVideoTrimEnd();
        let snappedAt = null;

        if (d.type === "v1-cut-left") {
          const raw = clamp(d.origStart + dt, trimIn, d.origEnd - MIN_CUT_DURATION);
          const snap = this._computeSnap(raw);
          cut.start = round3(clamp(snap.sec, trimIn, d.origEnd - MIN_CUT_DURATION));
          if (snap.snapped) snappedAt = cut.start;
        } else if (d.type === "v1-cut-right") {
          const raw = clamp(d.origEnd + dt, d.origStart + MIN_CUT_DURATION, trimOut);
          const snap = this._computeSnap(raw);
          cut.end = round3(clamp(snap.sec, d.origStart + MIN_CUT_DURATION, trimOut));
          if (snap.snapped) snappedAt = cut.end;
        } else if (d.type === "v1-cut-move") {
          const span = d.origEnd - d.origStart;
          const rawS = clamp(d.origStart + dt, trimIn, Math.max(trimIn, trimOut - span));
          const snap = this._computeSnap(rawS);
          const finalS = clamp(snap.sec, trimIn, Math.max(trimIn, trimOut - span));
          cut.start = round3(finalS);
          cut.end = round3(finalS + span);
          if (snap.snapped) snappedAt = cut.start;
        }

        if (snappedAt !== null) this._showSnapGuide(snappedAt);
        else this._hideSnapGuide();
        this.renderFilmstripTrack();
        this.onVideoEditsChanged(this.getVideoEdits(), false);
        return;
      }

      if (d.type === "v1-cut-paint") {
        const trimIn = this.videoTrimStart;
        const trimOut = this.getEffectiveVideoTrimEnd();
        const cur = clamp(this.clientXToTime(e.clientX), trimIn, trimOut);
        const snap = this._computeSnap(cur);
        d.currentT = clamp(snap.sec, trimIn, trimOut);
        const s = Math.min(d.anchorT, d.currentT);
        const end = Math.max(d.anchorT, d.currentT);
        d.previewEl.style.left = `${this.timeToX(s)}px`;
        d.previewEl.style.width = `${Math.max(4, this.timeToX(end - s))}px`;
      }
    }

    _onMouseUp() {
      if (!this.drag) return;
      const d = this.drag;
      this.drag = null;
      this._hideSnapGuide();

      if (d.type === "scrub") {
        this.onScrubEnd(this.playheadSec);
        return;
      }

      if (d.type === "clip-move" || d.type === "clip-trim-left" || d.type === "clip-trim-right") {
        if (d.moved) {
          this.segments.sort((a, b) => a.start - b.start);
          this.renderVoiceAndSubtitleTracks();
          this.renderBgmTrack();
          this.onSegmentTimingChanged(d.seg, true);
        }
        return;
      }

      if (
        d.type === "overlay-move" ||
        d.type === "overlay-trim-left" ||
        d.type === "overlay-trim-right" ||
        d.type === "overlay-slip"
      ) {
        const el = this._overlayClipEls.get(d.clip.id);
        if (el) el.classList.remove("slip-dragging");
        if (d.moved) {
          this.renderOverlayAudioTrack();
          this.onOverlayClipChanged(d.clip, true);
        }
        return;
      }

      if (
        d.type === "v1-trim-in" ||
        d.type === "v1-trim-out" ||
        d.type === "v1-cut-left" ||
        d.type === "v1-cut-right" ||
        d.type === "v1-cut-move"
      ) {
        this.videoCuts = this._normalizeCuts(this.videoCuts, this.videoTrimStart, this.getEffectiveVideoTrimEnd());
        this.renderFilmstripTrack();
        this.renderRuler();
        this.onVideoEditsChanged(this.getVideoEdits(), true);
        return;
      }

      if (d.type === "v1-cut-paint") {
        d.previewEl.remove();
        if (Math.abs(d.currentT - d.anchorT) >= MIN_CUT_DURATION) {
          this.addVideoCutRange(d.anchorT, d.currentT);
        }
      }
    }

    _ensureTimeVisible(sec, center = false) {
      if (!this.viewport) return;
      const x = this.timeToX(sec);
      const vpW = this.viewport.clientWidth;
      const scrollL = this.viewport.scrollLeft;
      const margin = 48;

      if (center) {
        if (x < scrollL + margin || x > scrollL + vpW - margin) {
          this.viewport.scrollLeft = Math.max(0, x - vpW * 0.3);
        }
      } else {
        if (x < scrollL || x > scrollL + vpW - margin) {
          this.viewport.scrollLeft = Math.max(0, x - vpW * 0.18);
        }
      }
    }
  }

  window.NLETimeline = NLETimeline;
})();
