export const STROKE_KINDS = ['ground', 'slice', 'volley', 'lob', 'overhead', 'drop', 'serve'];
export const VALID_SIDES = new Set(['near', 'far']);
export const VALID_SOURCES = new Set(['real', 'synthetic']);

const DRIFT_WARN_SLOPE_DEV = 0.005;
const DRIFT_HIGH_SLOPE_DEV = 0.15;
const RATE_JUMP_WARN = 0.02;
const RESIDUAL_WARN_MS = 60;
const SHORT_SPAN_S = 3;
const MIN_COVERAGE_RATIO = 0.25;
const LINK_CORRECTION_THRESHOLD_S = 0.05;

export function roundTime(seconds, digits = 4) {
  if (!Number.isFinite(seconds)) return 0;
  const factor = 10 ** digits;
  const rounded = Math.round(seconds * factor) / factor;
  return Object.is(rounded, -0) ? 0 : rounded;
}

export function clampTime(seconds, duration) {
  if (!Number.isFinite(seconds)) return 0;
  const nonNegative = Math.max(0, seconds);
  if (Number.isFinite(duration) && duration > 0) {
    return Math.min(duration, nonNegative);
  }
  return nonNegative;
}

export function stepFrameTime(currentTime, deltaFrames, fps, duration) {
  const safeFps = Number.isFinite(fps) && fps > 0 ? fps : 30;
  return clampTime(roundTime(currentTime + deltaFrames / safeFps, 4), duration);
}

export function sortAndValidateAnchors(rawAnchors) {
  if (!Array.isArray(rawAnchors)) {
    return { sorted: [], valid: false, errors: [{ index: -1, reason: 'Anchors must be an array.' }], segments: [] };
  }

  const normalized = [];
  const errors = [];

  for (let i = 0; i < rawAnchors.length; i++) {
    const pair = rawAnchors[i];
    const b = Array.isArray(pair) ? pair[0] : pair?.b;
    const p = Array.isArray(pair) ? pair[1] : pair?.p;
    if (!Number.isFinite(b) || !Number.isFinite(p) || b < 0 || p < 0) {
      errors.push({ index: i, reason: `Anchor #${i + 1} has invalid negative or non-finite time.` });
      continue;
    }
    normalized.push([b, p]);
  }

  const sorted = normalized.slice().sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const segments = [];

  for (let i = 1; i < sorted.length; i++) {
    const [b0, p0] = sorted[i - 1];
    const [b1, p1] = sorted[i];
    if (b1 <= b0) {
      errors.push({
        index: i,
        reason: `Anchor #${i + 1} broadcast time (${b1.toFixed(3)}s) must be strictly greater than #${i} (${b0.toFixed(3)}s).`,
      });
      continue;
    }
    if (p1 <= p0) {
      errors.push({
        index: i,
        reason: `Anchor #${i + 1} POV time (${p1.toFixed(3)}s) must strictly increase after #${i} (${p0.toFixed(3)}s).`,
      });
      continue;
    }
    const db = b1 - b0;
    const dp = p1 - p0;
    const slope = dp / db;
    segments.push({
      index: i - 1,
      b0,
      p0,
      b1,
      p1,
      db,
      dp,
      slope,
      driftMsPerSec: (slope - 1) * 1000,
    });
  }

  return {
    sorted,
    valid: errors.length === 0,
    errors,
    segments,
  };
}

function interpolatePiecewise(sorted, t, fromIdx, toIdx) {
  if (!Number.isFinite(t) || sorted.length === 0) return null;
  if (sorted.length === 1) {
    const offset = sorted[0][toIdx] - sorted[0][fromIdx];
    return {
      time: Math.max(0, t + offset),
      slope: 1,
      extrapolated: true,
      segmentIndex: -1,
      mode: 'offset',
    };
  }

  let segIdx = 0;
  let extrapolated = false;
  if (t < sorted[0][fromIdx]) {
    segIdx = 0;
    extrapolated = true;
  } else if (t > sorted[sorted.length - 1][fromIdx]) {
    segIdx = sorted.length - 2;
    extrapolated = true;
  } else {
    while (segIdx < sorted.length - 2 && t > sorted[segIdx + 1][fromIdx]) {
      segIdx++;
    }
  }

  const a = sorted[segIdx];
  const b = sorted[segIdx + 1];
  const span = b[fromIdx] - a[fromIdx];
  if (span <= 0) return null;
  const slope = (b[toIdx] - a[toIdx]) / span;
  const mapped = a[toIdx] + (t - a[fromIdx]) * slope;
  return {
    time: Math.max(0, mapped),
    slope,
    extrapolated,
    segmentIndex: segIdx,
    mode: 'piecewise',
  };
}

export function mapBroadcastToPov(anchors, broadcastTime) {
  const { sorted, valid } = sortAndValidateAnchors(anchors);
  if (!valid || sorted.length === 0) return null;
  return interpolatePiecewise(sorted, broadcastTime, 0, 1);
}

export function mapPovToBroadcast(anchors, povTime) {
  const { sorted, valid } = sortAndValidateAnchors(anchors);
  if (!valid || sorted.length === 0) return null;
  return interpolatePiecewise(sorted, povTime, 1, 0);
}

export function fitGlobalLine(sorted) {
  const n = sorted.length;
  if (n < 2) return null;
  let sumB = 0;
  let sumP = 0;
  for (const [b, p] of sorted) {
    sumB += b;
    sumP += p;
  }
  const meanB = sumB / n;
  const meanP = sumP / n;

  let num = 0;
  let den = 0;
  for (const [b, p] of sorted) {
    const db = b - meanB;
    num += db * (p - meanP);
    den += db * db;
  }
  if (den <= 0) return null;

  const slope = num / den;
  const intercept = meanP - slope * meanB;
  let maxResidualMs = 0;
  let worstIndex = 0;
  const residualsMs = sorted.map(([b, p], i) => {
    const errMs = (p - (slope * b + intercept)) * 1000;
    if (Math.abs(errMs) >= Math.abs(maxResidualMs)) {
      maxResidualMs = Math.abs(errMs);
      worstIndex = i;
    }
    return errMs;
  });

  return { slope, intercept, maxResidualMs, worstIndex, residualsMs };
}

export function normalizeStrokes(rawStrokes) {
  if (!Array.isArray(rawStrokes)) return [];
  return rawStrokes
    .filter((s) => s && Number.isFinite(s.t) && s.t >= 0 && typeof s.kind === 'string' && s.kind.trim())
    .map((s) => ({ t: roundTime(s.t, 4), kind: s.kind.trim() }))
    .sort((a, b) => a.t - b.t || a.kind.localeCompare(b.kind));
}

export function analyzeSyncQuality(state) {
  const warnings = [];
  const session = typeof state.session === 'string' ? state.session.trim() : '';
  const broadcast = typeof state.broadcast === 'string' ? state.broadcast.trim() : '';
  const pov = typeof state.pov === 'string' ? state.pov.trim() : '';
  const hfov = Number(state.hfov);
  const broadcastDuration = Number(state.broadcastDuration) || 0;
  const povDuration = Number(state.povDuration) || 0;

  if (!broadcast) {
    warnings.push({ severity: 'error', code: 'missing-broadcast', message: 'Import a local broadcast video.' });
  }
  if (!pov) {
    warnings.push({ severity: 'error', code: 'missing-pov', message: 'Import a local POV video.' });
  }
  if (!session) {
    warnings.push({ severity: 'error', code: 'missing-session', message: 'Enter a session identifier.' });
  }
  if (!VALID_SIDES.has(state.side)) {
    warnings.push({ severity: 'error', code: 'invalid-side', message: 'Side must be near or far.' });
  }
  if (!VALID_SOURCES.has(state.source)) {
    warnings.push({ severity: 'error', code: 'invalid-source', message: 'Source must be real or synthetic.' });
  }
  if (!Number.isFinite(hfov) || hfov <= 0 || hfov >= 180) {
    warnings.push({ severity: 'error', code: 'invalid-hfov', message: 'HFOV must be between 1 and 179 degrees.' });
  }

  const anchorCheck = sortAndValidateAnchors(state.anchors || []);
  for (const err of anchorCheck.errors) {
    warnings.push({ severity: 'error', code: 'non-monotonic-anchors', message: err.reason });
  }

  const sorted = anchorCheck.sorted;
  if (sorted.length < 2) {
    warnings.push({
      severity: 'error',
      code: 'need-two-anchors',
      message: `Mark at least 2 increasing matched moments (currently ${sorted.length}).`,
    });
  }

  if (broadcastDuration > 0 || povDuration > 0) {
    sorted.forEach(([b, p], idx) => {
      if (broadcastDuration > 0 && b > broadcastDuration + 0.05) {
        warnings.push({
          severity: 'warn',
          code: 'anchor-past-end',
          message: `Anchor #${idx + 1} broadcast time (${b.toFixed(2)}s) exceeds video duration (${broadcastDuration.toFixed(2)}s).`,
        });
      }
      if (povDuration > 0 && p > povDuration + 0.05) {
        warnings.push({
          severity: 'warn',
          code: 'anchor-past-end',
          message: `Anchor #${idx + 1} POV time (${p.toFixed(2)}s) exceeds video duration (${povDuration.toFixed(2)}s).`,
        });
      }
    });
  }

  let meanRate = null;
  let skewMsPerSec = null;
  let linearResidualMs = null;
  let coveragePct = null;

  if (anchorCheck.valid && sorted.length >= 2) {
    const first = sorted[0];
    const last = sorted[sorted.length - 1];
    const totalB = last[0] - first[0];
    const totalP = last[1] - first[1];
    meanRate = totalP / totalB;
    skewMsPerSec = (meanRate - 1) * 1000;

    if (broadcastDuration > 0) {
      coveragePct = Math.min(100, (totalB / broadcastDuration) * 100);
      if ((broadcastDuration >= 6 && totalB < SHORT_SPAN_S) || coveragePct < MIN_COVERAGE_RATIO * 100) {
        warnings.push({
          severity: 'warn',
          code: 'narrow-span',
          message: `Anchors cover ${totalB.toFixed(2)}s (${coveragePct.toFixed(0)}% of broadcast). Wider anchor spread reduces extrapolation drift.`,
        });
      }
    }

    for (let i = 0; i < anchorCheck.segments.length; i++) {
      const seg = anchorCheck.segments[i];
      const dev = Math.abs(seg.slope - 1);
      if (dev > DRIFT_HIGH_SLOPE_DEV) {
        warnings.push({
          severity: 'warn',
          code: 'extreme-rate',
          message: `Segment #${i + 1}–#${i + 2} rate is ${seg.slope.toFixed(4)}× (${seg.driftMsPerSec.toFixed(1)} ms/s). Check for mismatched moment or slow-motion clip.`,
        });
      } else if (dev > DRIFT_WARN_SLOPE_DEV) {
        warnings.push({
          severity: 'warn',
          code: 'clock-drift',
          message: `Segment #${i + 1}–#${i + 2} clock drift is ${seg.driftMsPerSec >= 0 ? '+' : ''}${seg.driftMsPerSec.toFixed(1)} ms/s (${(dev * 100).toFixed(2)}%).`,
        });
      }

      if (i > 0) {
        const prev = anchorCheck.segments[i - 1];
        const jump = Math.abs(seg.slope - prev.slope);
        if (jump > RATE_JUMP_WARN) {
          warnings.push({
            severity: 'warn',
            code: 'rate-jump',
            message: `Rate jumps by ${(jump * 100).toFixed(2)}% across anchor #${i + 1}. Verify frame alignment there.`,
          });
        }
      }
    }

    const fit = fitGlobalLine(sorted);
    if (fit) {
      linearResidualMs = fit.maxResidualMs;
      if (fit.maxResidualMs > RESIDUAL_WARN_MS) {
        warnings.push({
          severity: 'warn',
          code: 'nonlinear-residual',
          message: `Non-linear drift / VFR jitter: anchor #${fit.worstIndex + 1} deviates ${fit.maxResidualMs.toFixed(1)} ms from linear fit.`,
        });
      }
    }

    const strokes = normalizeStrokes(state.strokes || []);
    const outsideCount = strokes.filter((s) => s.t < first[0] - 1e-4 || s.t > last[0] + 1e-4).length;
    if (outsideCount > 0) {
      warnings.push({
        severity: 'warn',
        code: 'extrapolated-strokes',
        message: `${outsideCount} stroke(s) lie outside [${first[0].toFixed(2)}s, ${last[0].toFixed(2)}s] and rely on extrapolated sync.`,
      });
    }
  }

  const hasError = warnings.some((w) => w.severity === 'error');
  const hasWarn = warnings.some((w) => w.severity === 'warn');

  if (!hasError && !hasWarn) {
    warnings.push({
      severity: 'ok',
      code: 'sync-clean',
      message: 'Sync calibrated with increasing anchors and low clock residual.',
    });
  }

  return {
    status: hasError ? 'error' : hasWarn ? 'warning' : 'ready',
    canExport: !hasError,
    anchorCheck,
    metrics: {
      anchorCount: sorted.length,
      meanRate,
      skewMsPerSec,
      linearResidualMs,
      coveragePct,
    },
    warnings,
  };
}

export function buildManifest(state) {
  const diagnostics = analyzeSyncQuality(state);
  const manifest = {
    session: (state.session || '').trim() || 'session-01',
    side: VALID_SIDES.has(state.side) ? state.side : 'near',
    source: VALID_SOURCES.has(state.source) ? state.source : 'real',
    broadcast: (state.broadcast || '').trim() || 'filename.mp4',
    pov: (state.pov || '').trim() || 'filename.mp4',
    hfov: Number.isFinite(Number(state.hfov)) && Number(state.hfov) > 0 ? Number(state.hfov) : 90,
    anchors: diagnostics.anchorCheck.sorted.map(([b, p]) => [roundTime(b, 4), roundTime(p, 4)]),
    strokes: normalizeStrokes(state.strokes || []),
  };

  return {
    ok: diagnostics.canExport,
    manifest,
    diagnostics,
  };
}

function formatTimecode(seconds) {
  if (!Number.isFinite(seconds) || seconds < 0) return '0.000s';
  return `${seconds.toFixed(3)}s`;
}

function createStudioController() {
  const $ = (id) => document.getElementById(id);

  const els = {
    sessionInput: $('session-input'),
    sideGroup: $('side-group'),
    sourceGroup: $('source-group'),
    hfovInput: $('hfov-input'),
    downloadTop: $('download-top'),
    statusBanner: $('status-banner'),

    linkToggle: $('link-toggle'),
    masterPlay: $('master-play'),
    masterRate: $('master-rate'),
    masterStepM5: $('master-step-m5'),
    masterStepM1: $('master-step-m1'),
    masterStepP1: $('master-step-p1'),
    masterStepP5: $('master-step-p5'),
    masterScrub: $('master-scrub'),
    masterMarkers: $('master-markers'),
    masterTime: $('master-time'),
    markAnchor: $('mark-anchor'),
    strokeKind: $('stroke-kind'),
    markStroke: $('mark-stroke'),

    anchorsCount: $('anchors-count'),
    anchorsList: $('anchors-list'),
    diagBadge: $('diag-badge'),
    diagMetrics: $('diag-metrics'),
    diagWarnings: $('diag-warnings'),
    strokePills: $('stroke-pills'),
    strokesCount: $('strokes-count'),
    strokesList: $('strokes-list'),
    manifestStatus: $('manifest-status'),
    manifestPreview: $('manifest-preview'),
    copyJson: $('copy-json'),
    downloadJson: $('download-json'),
  };

  const decks = {
    broadcast: {
      key: 'broadcast',
      video: $('broadcast-video'),
      fileInput: $('broadcast-file'),
      drop: $('broadcast-drop'),
      empty: $('broadcast-empty'),
      name: $('broadcast-name'),
      meta: $('broadcast-meta'),
      fps: $('broadcast-fps'),
      mute: $('broadcast-mute'),
      hud: $('broadcast-hud'),
      play: $('broadcast-play'),
      scrub: $('broadcast-scrub'),
      time: $('broadcast-time'),
      steps: [
        [$('broadcast-step-m5'), -5],
        [$('broadcast-step-m1'), -1],
        [$('broadcast-step-p1'), 1],
        [$('broadcast-step-p5'), 5],
      ],
      objectUrl: null,
      loaded: false,
      duration: 0,
    },
    pov: {
      key: 'pov',
      video: $('pov-video'),
      fileInput: $('pov-file'),
      drop: $('pov-drop'),
      empty: $('pov-empty'),
      name: $('pov-name'),
      meta: $('pov-meta'),
      fps: $('pov-fps'),
      mute: $('pov-mute'),
      hud: $('pov-hud'),
      play: $('pov-play'),
      scrub: $('pov-scrub'),
      time: $('pov-time'),
      steps: [
        [$('pov-step-m5'), -5],
        [$('pov-step-m1'), -1],
        [$('pov-step-p1'), 1],
        [$('pov-step-p5'), 5],
      ],
      objectUrl: null,
      loaded: false,
      duration: 0,
    },
  };

  const state = {
    session: 'session-01',
    sessionEdited: false,
    side: 'near',
    source: 'real',
    broadcast: '',
    pov: '',
    hfov: 90,
    anchors: [],
    strokes: [],
    linked: true,
    linkedPlaying: false,
    playbackRate: 1,
    activeStrokeKind: 'ground',
  };

  let rafId = null;
  let bannerTimer = null;

  function showBanner(message, tone = 'info') {
    if (!message) {
      els.statusBanner.hidden = true;
      return;
    }
    els.statusBanner.textContent = message;
    els.statusBanner.className = `banner${tone === 'warn' ? ' warn' : tone === 'error' ? ' error' : ''}`;
    els.statusBanner.hidden = false;
    clearTimeout(bannerTimer);
    bannerTimer = setTimeout(() => {
      els.statusBanner.hidden = true;
    }, 4500);
  }

  function deckFps(deck) {
    const val = Number(deck.fps.value);
    return Number.isFinite(val) && val > 0 ? val : 30;
  }

  function pauseDeck(deck) {
    if (!deck.video.paused) deck.video.pause();
  }

  function stopLinkedPlayback() {
    state.linkedPlaying = false;
    if (rafId !== null) {
      cancelAnimationFrame(rafId);
      rafId = null;
    }
    pauseDeck(decks.broadcast);
    pauseDeck(decks.pov);
    renderTransportState();
  }

  function seekDeckTo(deck, targetSeconds) {
    if (!deck.loaded) return;
    const clamped = clampTime(targetSeconds, deck.duration);
    deck.video.currentTime = clamped;
    renderDeckHud(deck);
  }

  function syncPovToBroadcast(broadcastTime) {
    if (!state.linked || !decks.pov.loaded) return null;
    const mapped = mapBroadcastToPov(state.anchors, broadcastTime);
    if (!mapped) return null;
    const clamped = clampTime(mapped.time, decks.pov.duration);
    decks.pov.video.currentTime = clamped;
    renderDeckHud(decks.pov);
    return { ...mapped, time: clamped };
  }

  function stepDeckFrames(deck, deltaFrames) {
    if (!deck.loaded) return;
    stopLinkedPlayback();
    const target = stepFrameTime(deck.video.currentTime, deltaFrames, deckFps(deck), deck.duration);
    seekDeckTo(deck, target);
    if (deck.key === 'broadcast' && state.linked) {
      syncPovToBroadcast(target);
    }
    renderTimelineAndHud();
  }

  function stepMasterFrames(deltaFrames) {
    if (!decks.broadcast.loaded) return;
    stopLinkedPlayback();
    const targetB = stepFrameTime(
      decks.broadcast.video.currentTime,
      deltaFrames,
      deckFps(decks.broadcast),
      decks.broadcast.duration,
    );
    seekDeckTo(decks.broadcast, targetB);
    if (state.linked) {
      syncPovToBroadcast(targetB);
    } else if (decks.pov.loaded) {
      const targetP = stepFrameTime(decks.pov.video.currentTime, deltaFrames, deckFps(decks.pov), decks.pov.duration);
      seekDeckTo(decks.pov, targetP);
    }
    renderTimelineAndHud();
  }

  async function toggleLinkedPlayback() {
    if (state.linkedPlaying) {
      stopLinkedPlayback();
      return;
    }
    if (!decks.broadcast.loaded || !decks.pov.loaded) {
      showBanner('Import both broadcast and POV videos before linked playback.', 'warn');
      return;
    }
    if (state.anchors.length === 0) {
      showBanner('Mark at least 1 matched anchor (2+ recommended) before linked playback.', 'warn');
      return;
    }
    const mapped = mapBroadcastToPov(state.anchors, decks.broadcast.video.currentTime);
    if (!mapped) {
      showBanner('Resolve invalid anchor order before linked playback.', 'error');
      return;
    }

    decks.pov.video.currentTime = clampTime(mapped.time, decks.pov.duration);
    decks.broadcast.video.playbackRate = state.playbackRate;
    decks.pov.video.playbackRate = Math.min(16, Math.max(0.0625, state.playbackRate * mapped.slope));

    state.linkedPlaying = true;
    renderTransportState();

    try {
      await Promise.all([decks.broadcast.video.play(), decks.pov.video.play()]);
    } catch (err) {
      stopLinkedPlayback();
      showBanner(`Playback blocked: ${err?.message || 'unable to start media playback'}.`, 'error');
      return;
    }

    const tick = () => {
      if (!state.linkedPlaying) return;
      const bTime = decks.broadcast.video.currentTime;
      const next = mapBroadcastToPov(state.anchors, bTime);
      if (!next || decks.broadcast.video.ended || decks.pov.video.ended) {
        stopLinkedPlayback();
        return;
      }
      const targetPovRate = Math.min(16, Math.max(0.0625, state.playbackRate * next.slope));
      if (Math.abs(decks.pov.video.playbackRate - targetPovRate) > 0.002) {
        decks.pov.video.playbackRate = targetPovRate;
      }
      const clampedPov = clampTime(next.time, decks.pov.duration);
      if (!decks.pov.video.seeking && Math.abs(decks.pov.video.currentTime - clampedPov) > LINK_CORRECTION_THRESHOLD_S) {
        decks.pov.video.currentTime = clampedPov;
      }
      renderTimelineAndHud();
      rafId = requestAnimationFrame(tick);
    };
    rafId = requestAnimationFrame(tick);
  }

  function loadVideoFile(deck, file) {
    if (!file) return;
    stopLinkedPlayback();
    if (deck.objectUrl) {
      URL.revokeObjectURL(deck.objectUrl);
    }
    deck.objectUrl = URL.createObjectURL(file);
    deck.loaded = false;
    deck.duration = 0;
    deck.video.src = deck.objectUrl;
    deck.video.load();
    deck.name.textContent = file.name;
    deck.meta.textContent = 'Loading local metadata…';
    deck.empty.hidden = true;

    if (deck.key === 'broadcast') {
      state.broadcast = file.name;
      if (!state.sessionEdited) {
        const stem = file.name.replace(/\.[^.]+$/, '').trim();
        if (stem) {
          state.session = stem;
          els.sessionInput.value = stem;
        }
      }
    } else {
      state.pov = file.name;
    }

    renderAll();
  }

  function renderDeckHud(deck) {
    const t = deck.loaded ? deck.video.currentTime : 0;
    const frame = Math.round(t * deckFps(deck));
    const prefix = deck.key === 'broadcast' ? 'B' : 'P';
    deck.hud.textContent = `${prefix} ${formatTimecode(t)} · F${frame}`;
    deck.time.textContent = formatTimecode(t);
    if (deck.loaded) {
      deck.scrub.value = String(clampTime(t, deck.duration));
    }
    deck.play.textContent = deck.video.paused ? 'Play' : 'Pause';
  }

  function renderTimelineAndHud() {
    renderDeckHud(decks.broadcast);
    renderDeckHud(decks.pov);

    const bTime = decks.broadcast.loaded ? decks.broadcast.video.currentTime : 0;
    if (decks.broadcast.loaded) {
      els.masterScrub.value = String(clampTime(bTime, decks.broadcast.duration));
    }
    const mapped = state.anchors.length > 0 ? mapBroadcastToPov(state.anchors, bTime) : null;
    els.masterTime.textContent = mapped
      ? `B ${formatTimecode(bTime)} → P ${formatTimecode(mapped.time)}`
      : `B ${formatTimecode(bTime)} → P —`;
  }

  function renderTimelineMarkers() {
    const dur = decks.broadcast.duration;
    if (!dur || dur <= 0) {
      els.masterMarkers.innerHTML = '';
      return;
    }
    const ticks = [];
    for (const [b] of state.anchors) {
      const pct = Math.min(100, Math.max(0, (b / dur) * 100));
      ticks.push(`<span class="marker-tick marker-anchor" style="left:${pct.toFixed(3)}%" title="Anchor ${b.toFixed(3)}s"></span>`);
    }
    for (const s of state.strokes) {
      const pct = Math.min(100, Math.max(0, (s.t / dur) * 100));
      ticks.push(`<span class="marker-tick marker-stroke" style="left:${pct.toFixed(3)}%" title="${s.kind} @ ${s.t.toFixed(3)}s"></span>`);
    }
    els.masterMarkers.innerHTML = ticks.join('');
  }

  function renderTransportState() {
    for (const deck of [decks.broadcast, decks.pov]) {
      const enabled = deck.loaded;
      deck.play.disabled = !enabled;
      deck.scrub.disabled = !enabled;
      for (const [btn] of deck.steps) btn.disabled = !enabled;
    }

    const bothLoaded = decks.broadcast.loaded && decks.pov.loaded;
    els.markAnchor.disabled = !bothLoaded;
    els.markStroke.disabled = !decks.broadcast.loaded;
    els.masterScrub.disabled = !decks.broadcast.loaded;
    for (const btn of [els.masterStepM5, els.masterStepM1, els.masterStepP1, els.masterStepP5]) {
      btn.disabled = !decks.broadcast.loaded;
    }
    els.masterPlay.disabled = !(bothLoaded && state.anchors.length >= 1);
    els.masterPlay.textContent = state.linkedPlaying ? 'Pause Linked' : 'Play Linked';
    els.masterPlay.classList.toggle('on', state.linkedPlaying);

    els.linkToggle.classList.toggle('on', state.linked);
    els.linkToggle.setAttribute('aria-pressed', String(state.linked));
    els.linkToggle.textContent = state.linked ? 'Linked: ON' : 'Linked: OFF';
  }

  function renderAnchorsList(diagnostics) {
    const { sorted, segments } = diagnostics.anchorCheck;
    const count = sorted.length;
    els.anchorsCount.textContent =
      count >= 2 ? `${count} anchors · ready` : `${count} anchor${count === 1 ? '' : 's'} · need ≥ 2`;
    els.anchorsCount.className = `pill ${count >= 2 && diagnostics.anchorCheck.valid ? 'pill-ok' : 'pill-warn'}`;

    if (state.anchors.length === 0) {
      els.anchorsList.innerHTML = '<div class="empty-list">No anchors marked yet.</div>';
      return;
    }

    const ordered = state.anchors
      .map((pair, origIndex) => ({ b: pair[0], p: pair[1], origIndex }))
      .sort((a, b) => a.b - b.b || a.p - b.p);

    const rows = ordered.map((item, idx) => {
      const prev = idx > 0 ? ordered[idx - 1] : null;
      const badOrder = prev && (item.b <= prev.b || item.p <= prev.p);
      const seg = idx > 0 ? segments.find((s) => s.index === idx - 1) : null;
      const segText = seg
        ? `seg ${seg.slope.toFixed(4)}× (${seg.driftMsPerSec >= 0 ? '+' : ''}${seg.driftMsPerSec.toFixed(1)} ms/s)`
        : badOrder
          ? 'non-increasing order'
          : 'baseline origin';

      return `
        <div class="item-row${badOrder ? ' invalid' : ''}">
          <div class="item-main">
            <strong>#${idx + 1} · B ${item.b.toFixed(3)}s ↔ P ${item.p.toFixed(3)}s</strong>
            <small>${segText}</small>
          </div>
          <div class="item-btns">
            <button type="button" data-anchor-action="jump" data-idx="${item.origIndex}" title="Jump both decks">Go</button>
            <button type="button" data-anchor-action="nudge-m1" data-idx="${item.origIndex}" title="Nudge POV -1f">P−1f</button>
            <button type="button" data-anchor-action="nudge-p1" data-idx="${item.origIndex}" title="Nudge POV +1f">P+1f</button>
            <button type="button" class="btn-del" data-anchor-action="del" data-idx="${item.origIndex}" title="Remove anchor">✕</button>
          </div>
        </div>
      `;
    });

    els.anchorsList.innerHTML = rows.join('');
  }

  function renderDiagnostics(diagnostics) {
    const badgeMap = {
      ready: ['READY', 'pill-ok'],
      warning: ['DRIFT WARN', 'pill-warn'],
      error: ['INCOMPLETE', 'pill-bad'],
    };
    const [label, cls] = badgeMap[diagnostics.status];
    els.diagBadge.textContent = label;
    els.diagBadge.className = `pill ${cls}`;

    const m = diagnostics.metrics;
    const rateText = m.meanRate !== null ? `${m.meanRate.toFixed(4)}×` : '—';
    const resText = m.linearResidualMs !== null ? `${m.linearResidualMs.toFixed(1)} ms` : '—';
    const covText = m.coveragePct !== null ? `${m.coveragePct.toFixed(0)}%` : '—';

    els.diagMetrics.innerHTML = `
      <div class="metric"><small>Anchors</small><strong>${m.anchorCount} / 2+</strong></div>
      <div class="metric"><small>Mean Rate</small><strong>${rateText}</strong></div>
      <div class="metric"><small>Linear Residual</small><strong>${resText}</strong></div>
      <div class="metric"><small>Coverage</small><strong>${covText}</strong></div>
    `;

    els.diagWarnings.innerHTML = diagnostics.warnings
      .map((w) => `<li class="sev-${w.severity}">${escapeHtml(w.message)}</li>`)
      .join('');
  }

  function renderStrokesList() {
    const sorted = normalizeStrokes(state.strokes);
    els.strokesCount.textContent = `${sorted.length} stroke${sorted.length === 1 ? '' : 's'}`;

    if (sorted.length === 0) {
      els.strokesList.innerHTML = '<div class="empty-list">No strokes labeled yet.</div>';
      return;
    }

    const rows = state.strokes
      .map((s, origIndex) => ({ ...s, origIndex }))
      .sort((a, b) => a.t - b.t || a.kind.localeCompare(b.kind))
      .map((item, idx) => {
        const mapped = mapBroadcastToPov(state.anchors, item.t);
        const povText = mapped ? `P ${mapped.time.toFixed(3)}s${mapped.extrapolated ? ' (extrap)' : ''}` : 'POV unmapped';
        const options = STROKE_KINDS.map(
          (k) => `<option value="${k}"${k === item.kind ? ' selected' : ''}>${k}</option>`,
        ).join('');
        return `
          <div class="item-row">
            <div class="item-main">
              <strong>#${idx + 1} · B ${item.t.toFixed(3)}s</strong>
              <small>${povText}</small>
            </div>
            <div class="item-btns">
              <select class="row-select" data-stroke-kind="${item.origIndex}" aria-label="Stroke kind">${options}</select>
              <button type="button" data-stroke-action="jump" data-idx="${item.origIndex}">Go</button>
              <button type="button" class="btn-del" data-stroke-action="del" data-idx="${item.origIndex}">✕</button>
            </div>
          </div>
        `;
      });

    els.strokesList.innerHTML = rows.join('');
  }

  function renderManifest(result) {
    els.manifestPreview.textContent = JSON.stringify(result.manifest, null, 2);
    els.downloadTop.disabled = !result.ok;
    els.downloadJson.disabled = !result.ok;
    if (result.ok) {
      els.manifestStatus.textContent = `Valid manifest ready (${result.manifest.anchors.length} anchors, ${result.manifest.strokes.length} strokes).`;
    } else {
      const firstErr = result.diagnostics.warnings.find((w) => w.severity === 'error');
      els.manifestStatus.textContent = firstErr ? firstErr.message : 'Complete required fields and ≥2 increasing anchors to export.';
    }
  }

  function renderAll() {
    const result = buildManifest({
      ...state,
      broadcastDuration: decks.broadcast.duration,
      povDuration: decks.pov.duration,
    });
    renderTransportState();
    renderTimelineAndHud();
    renderTimelineMarkers();
    renderAnchorsList(result.diagnostics);
    renderDiagnostics(result.diagnostics);
    renderStrokesList();
    renderManifest(result);
    return result;
  }

  function addCurrentAnchor() {
    if (!decks.broadcast.loaded || !decks.pov.loaded) {
      showBanner('Import both broadcast and POV videos before marking an anchor.', 'warn');
      return;
    }
    const b = roundTime(decks.broadcast.video.currentTime, 4);
    const p = roundTime(decks.pov.video.currentTime, 4);

    const candidate = [...state.anchors, [b, p]];
    const check = sortAndValidateAnchors(candidate);
    if (!check.valid) {
      showBanner(check.errors[0].reason, 'error');
      return;
    }
    state.anchors = candidate;
    showBanner(`Marked anchor #${state.anchors.length}: B ${b.toFixed(3)}s ↔ P ${p.toFixed(3)}s.`, 'info');
    renderAll();
  }

  function addCurrentStroke() {
    if (!decks.broadcast.loaded) {
      showBanner('Import the broadcast video before labeling strokes.', 'warn');
      return;
    }
    const t = roundTime(decks.broadcast.video.currentTime, 4);
    const kind = state.activeStrokeKind;
    state.strokes = [...state.strokes, { t, kind }];
    showBanner(`Labeled ${kind} stroke at B ${t.toFixed(3)}s.`, 'info');
    renderAll();
  }

  function setStrokeKind(kind) {
    if (!STROKE_KINDS.includes(kind)) return;
    state.activeStrokeKind = kind;
    els.strokeKind.value = kind;
    for (const btn of els.strokePills.querySelectorAll('button')) {
      btn.classList.toggle('on', btn.dataset.kind === kind);
    }
  }

  function downloadManifestJson() {
    const result = renderAll();
    if (!result.ok) {
      showBanner('Manifest is incomplete. Resolve red errors before downloading.', 'error');
      return;
    }
    const json = JSON.stringify(result.manifest, null, 2) + '\n';
    const blob = new Blob([json], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'session.json';
    document.body.append(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    showBanner(`Downloaded ${a.download} (${result.manifest.session}).`, 'info');
  }

  function wireDeck(deck) {
    deck.fileInput.addEventListener('change', (e) => {
      const file = e.target.files?.[0];
      if (file) loadVideoFile(deck, file);
    });

    deck.drop.addEventListener('dragover', (e) => {
      e.preventDefault();
      deck.drop.classList.add('dragover');
    });
    deck.drop.addEventListener('dragleave', () => {
      deck.drop.classList.remove('dragover');
    });
    deck.drop.addEventListener('drop', (e) => {
      e.preventDefault();
      deck.drop.classList.remove('dragover');
      const file = e.dataTransfer?.files?.[0];
      if (file) loadVideoFile(deck, file);
    });

    deck.video.addEventListener('loadedmetadata', () => {
      deck.loaded = true;
      deck.duration = Number.isFinite(deck.video.duration) ? deck.video.duration : 0;
      deck.scrub.max = String(deck.duration);
      deck.scrub.value = '0';
      const res = deck.video.videoWidth && deck.video.videoHeight
        ? `${deck.video.videoWidth}×${deck.video.videoHeight}`
        : 'Video ready';
      deck.meta.textContent = `${res} · ${deck.duration.toFixed(2)}s`;
      if (deck.key === 'broadcast') {
        els.masterScrub.max = String(deck.duration);
        els.masterScrub.value = '0';
      }
      renderAll();
    });

    deck.video.addEventListener('timeupdate', () => {
      if (!state.linkedPlaying) renderTimelineAndHud();
    });
    deck.video.addEventListener('seeked', () => {
      if (!state.linkedPlaying) renderTimelineAndHud();
    });
    deck.video.addEventListener('play', () => renderDeckHud(deck));
    deck.video.addEventListener('pause', () => renderDeckHud(deck));
    deck.video.addEventListener('ended', () => {
      if (state.linkedPlaying) stopLinkedPlayback();
      else renderDeckHud(deck);
    });

    deck.play.addEventListener('click', () => {
      if (!deck.loaded) return;
      stopLinkedPlayback();
      if (deck.video.paused) {
        deck.video.playbackRate = state.playbackRate;
        deck.video.play().catch(() => {});
      } else {
        deck.video.pause();
      }
    });

    deck.mute.addEventListener('click', () => {
      deck.video.muted = !deck.video.muted;
      deck.mute.textContent = deck.video.muted ? 'Muted' : 'Audio ON';
      deck.mute.classList.toggle('on', !deck.video.muted);
    });

    deck.fps.addEventListener('change', () => {
      renderDeckHud(deck);
    });

    deck.scrub.addEventListener('input', () => {
      if (!deck.loaded) return;
      stopLinkedPlayback();
      const target = Number(deck.scrub.value);
      seekDeckTo(deck, target);
      if (deck.key === 'broadcast' && state.linked) {
        syncPovToBroadcast(target);
      }
      renderTimelineAndHud();
    });

    for (const [btn, delta] of deck.steps) {
      btn.addEventListener('click', () => stepDeckFrames(deck, delta));
    }
  }

  wireDeck(decks.broadcast);
  wireDeck(decks.pov);

  els.sessionInput.addEventListener('input', () => {
    state.sessionEdited = true;
    state.session = els.sessionInput.value;
    renderAll();
  });

  els.sideGroup.addEventListener('click', (e) => {
    const btn = e.target.closest('button[data-side]');
    if (!btn) return;
    state.side = btn.dataset.side;
    for (const b of els.sideGroup.querySelectorAll('button')) {
      b.classList.toggle('on', b === btn);
    }
    renderAll();
  });

  els.sourceGroup.addEventListener('click', (e) => {
    const btn = e.target.closest('button[data-source]');
    if (!btn) return;
    state.source = btn.dataset.source;
    for (const b of els.sourceGroup.querySelectorAll('button')) {
      b.classList.toggle('on', b === btn);
    }
    renderAll();
  });

  els.hfovInput.addEventListener('input', () => {
    state.hfov = Number(els.hfovInput.value);
    renderAll();
  });

  els.linkToggle.addEventListener('click', () => {
    state.linked = !state.linked;
    if (!state.linked && state.linkedPlaying) {
      stopLinkedPlayback();
    } else if (state.linked && decks.broadcast.loaded) {
      syncPovToBroadcast(decks.broadcast.video.currentTime);
    }
    renderAll();
  });

  els.masterPlay.addEventListener('click', () => {
    toggleLinkedPlayback();
  });

  els.masterRate.addEventListener('change', () => {
    state.playbackRate = Number(els.masterRate.value) || 1;
    if (state.linkedPlaying) {
      decks.broadcast.video.playbackRate = state.playbackRate;
      const mapped = mapBroadcastToPov(state.anchors, decks.broadcast.video.currentTime);
      if (mapped) {
        decks.pov.video.playbackRate = Math.min(16, Math.max(0.0625, state.playbackRate * mapped.slope));
      }
    }
  });

  els.masterStepM5.addEventListener('click', () => stepMasterFrames(-5));
  els.masterStepM1.addEventListener('click', () => stepMasterFrames(-1));
  els.masterStepP1.addEventListener('click', () => stepMasterFrames(1));
  els.masterStepP5.addEventListener('click', () => stepMasterFrames(5));

  els.masterScrub.addEventListener('input', () => {
    if (!decks.broadcast.loaded) return;
    stopLinkedPlayback();
    const targetB = Number(els.masterScrub.value);
    seekDeckTo(decks.broadcast, targetB);
    if (state.linked) {
      syncPovToBroadcast(targetB);
    }
    renderTimelineAndHud();
  });

  els.markAnchor.addEventListener('click', addCurrentAnchor);
  els.markStroke.addEventListener('click', addCurrentStroke);

  els.strokeKind.addEventListener('change', () => setStrokeKind(els.strokeKind.value));
  els.strokePills.addEventListener('click', (e) => {
    const btn = e.target.closest('button[data-kind]');
    if (btn) setStrokeKind(btn.dataset.kind);
  });

  els.anchorsList.addEventListener('click', (e) => {
    const btn = e.target.closest('button[data-anchor-action]');
    if (!btn) return;
    const idx = Number(btn.dataset.idx);
    const pair = state.anchors[idx];
    if (!pair) return;

    const action = btn.dataset.anchorAction;
    if (action === 'del') {
      state.anchors = state.anchors.filter((_, i) => i !== idx);
      renderAll();
      return;
    }
    if (action === 'jump') {
      stopLinkedPlayback();
      seekDeckTo(decks.broadcast, pair[0]);
      seekDeckTo(decks.pov, pair[1]);
      renderTimelineAndHud();
      return;
    }
    if (action === 'nudge-m1' || action === 'nudge-p1') {
      const delta = action === 'nudge-p1' ? 1 : -1;
      const nextP = stepFrameTime(pair[1], delta, deckFps(decks.pov), decks.pov.duration);
      const nextAnchors = state.anchors.map((a, i) => (i === idx ? [a[0], nextP] : a));
      const check = sortAndValidateAnchors(nextAnchors);
      if (!check.valid) {
        showBanner(check.errors[0].reason, 'error');
        return;
      }
      state.anchors = nextAnchors;
      if (decks.pov.loaded) seekDeckTo(decks.pov, nextP);
      renderAll();
    }
  });

  els.strokesList.addEventListener('click', (e) => {
    const btn = e.target.closest('button[data-stroke-action]');
    if (!btn) return;
    const idx = Number(btn.dataset.idx);
    const stroke = state.strokes[idx];
    if (!stroke) return;

    if (btn.dataset.strokeAction === 'del') {
      state.strokes = state.strokes.filter((_, i) => i !== idx);
      renderAll();
    } else if (btn.dataset.strokeAction === 'jump') {
      stopLinkedPlayback();
      seekDeckTo(decks.broadcast, stroke.t);
      if (state.linked) syncPovToBroadcast(stroke.t);
      renderTimelineAndHud();
    }
  });

  els.strokesList.addEventListener('change', (e) => {
    const sel = e.target.closest('select[data-stroke-kind]');
    if (!sel) return;
    const idx = Number(sel.dataset.strokeKind);
    if (!state.strokes[idx]) return;
    state.strokes = state.strokes.map((s, i) => (i === idx ? { ...s, kind: sel.value } : s));
    renderAll();
  });

  els.copyJson.addEventListener('click', async () => {
    const result = renderAll();
    const text = JSON.stringify(result.manifest, null, 2);
    try {
      await navigator.clipboard.writeText(text);
      showBanner('Copied manifest JSON to clipboard.', 'info');
    } catch {
      showBanner('Clipboard permission unavailable; use Download JSON.', 'warn');
    }
  });

  els.downloadTop.addEventListener('click', downloadManifestJson);
  els.downloadJson.addEventListener('click', downloadManifestJson);

  document.addEventListener('keydown', (e) => {
    const tag = document.activeElement?.tagName;
    if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA') {
      if (e.key === 'Escape') document.activeElement.blur();
      return;
    }

    if (e.code === 'Space') {
      e.preventDefault();
      if (decks.broadcast.loaded && decks.pov.loaded && state.anchors.length >= 1) {
        toggleLinkedPlayback();
      } else if (decks.broadcast.loaded) {
        decks.broadcast.play.click();
      }
    } else if (e.key === 'ArrowLeft') {
      e.preventDefault();
      stepMasterFrames(e.shiftKey ? -5 : -1);
    } else if (e.key === 'ArrowRight') {
      e.preventDefault();
      stepMasterFrames(e.shiftKey ? 5 : 1);
    } else if (e.key === '[') {
      e.preventDefault();
      stepDeckFrames(decks.pov, -1);
    } else if (e.key === ']') {
      e.preventDefault();
      stepDeckFrames(decks.pov, 1);
    } else if (e.key === 'm' || e.key === 'M') {
      e.preventDefault();
      addCurrentAnchor();
    } else if (e.key === 's' || e.key === 'S') {
      e.preventDefault();
      addCurrentStroke();
    }
  });

  renderAll();
}

function escapeHtml(str) {
  return String(str)
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;');
}

if (typeof document !== 'undefined' && document.getElementById('broadcast-video')) {
  createStudioController();
}
