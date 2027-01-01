import { createScene } from './scene.js';
import {
  CORNER_LABELS,
  HEAD_ASSUMPTIONS,
  MARK_TIME_EPS,
  addCalibrationCorner,
  buildRenderFrame,
  clearHeadTrack,
  createDemoState,
  createVideoState,
  extractPatch,
  markAtCurrentTime,
  matchPatch,
  pushUndo,
  resetCorners,
  sampleHeadTrack,
  undoLast,
  upsertTrackedHeadPoint,
} from './tracking.js';

const STEP_S = 0.033;
const TRACK_MAX_DURATION_S = 6;
const TRACK_MIN_CONFIDENCE = 0.45;
const WORK_MAX_WIDTH = 480;
const CORNER_TAGS = ['FL', 'FR', 'NR', 'NL'];
const DEMO_HELP =
  'Open a fixed-camera clip with all four doubles corners visible. Your video stays on this device.';

const $ = (sel) => document.querySelector(sel);

const els = {
  file: $('#file'),
  name: $('#name'),
  near: $('#near'),
  far: $('#far'),
  view: $('#view'),
  tag: $('#tag'),
  play: $('#play'),
  seek: $('#seek'),
  time: $('#time'),
  stats: $('#stats'),
  help: $('#help'),
  source: $('#source'),
  video: $('#source video'),
  marks: $('#marks'),
  edit: $('#edit'),
  prev: $('#prev'),
  next: $('#next'),
  undo: $('#undo'),
  mode: $('#mode'),
  height: $('#height'),
  count: $('#count'),
  spin: $('#spin'),
  force: $('#force'),
  demo: $('#demo'),
};

const { render: renderScene } = createScene(els.view);
const workCanvas = document.createElement('canvas');
const workCtx = workCanvas.getContext('2d', { willReadFrequently: true });

let state = createDemoState();
let videoObjectUrl = null;
let trackingAbort = null;
let statusMessage = '';
let lastRafMs = 0;

// Dynamically extend #edit with head-tracking modes, actions, status, and assumptions.
function buildDynamicEditControls() {
  const headOptions = [
    ['nearHead', 'Near player \u00b7 head (track)'],
    ['farHead', 'Far player \u00b7 head (track)'],
  ];
  for (const [value, label] of headOptions) {
    if (!els.mode.querySelector(`option[value="${value}"]`)) {
      const opt = document.createElement('option');
      opt.value = value;
      opt.textContent = label;
      els.mode.append(opt);
    }
  }

  const headBox = document.createElement('div');
  headBox.id = 'head-controls';
  headBox.style.cssText = 'display:flex;flex-direction:column;gap:8px;margin-top:4px;';
  headBox.innerHTML = `
    <div class="bar">
      <button id="track-head" type="button">Track head</button>
      <button id="clear-head" type="button">Clear head</button>
      <button id="reset-corners" type="button">Reset corners</button>
    </div>
    <p id="head-status"></p>
    <details id="head-assumptions" style="font-size:12px;color:var(--muted);">
      <summary style="cursor:pointer;">Head &amp; eye height assumptions</summary>
      <small style="display:block;margin-top:4px;line-height:1.4;"></small>
    </details>
  `;
  els.edit.append(headBox);

  const controls = {
    trackHead: headBox.querySelector('#track-head'),
    clearHead: headBox.querySelector('#clear-head'),
    resetCorners: headBox.querySelector('#reset-corners'),
    headStatus: headBox.querySelector('#head-status'),
    assumptionsText: headBox.querySelector('#head-assumptions small'),
  };
  controls.assumptionsText.textContent = HEAD_ASSUMPTIONS;
  return controls;
}

const dyn = buildDynamicEditControls();

function activeHeadSide() {
  if (els.mode.value === 'nearHead' || els.mode.value === 'near') return 'near';
  if (els.mode.value === 'farHead' || els.mode.value === 'far') return 'far';
  return state.side;
}

function getVideoContentRect() {
  const rect = els.marks.getBoundingClientRect();
  const vw = els.video.videoWidth;
  const vh = els.video.videoHeight;
  if (!vw || !vh || !rect.width || !rect.height) {
    return { left: rect.left, top: rect.top, width: rect.width, height: rect.height };
  }
  if (getComputedStyle(els.video).objectFit !== 'contain') {
    return { left: rect.left, top: rect.top, width: rect.width, height: rect.height };
  }
  const videoAspect = vw / vh;
  const boxAspect = rect.width / rect.height;
  if (boxAspect > videoAspect) {
    const width = rect.height * videoAspect;
    return { left: rect.left + (rect.width - width) / 2, top: rect.top, width, height: rect.height };
  }
  const height = rect.width / videoAspect;
  return { left: rect.left, top: rect.top + (rect.height - height) / 2, width: rect.width, height };
}

function syncMarksCanvasSize() {
  const w = els.marks.clientWidth;
  const h = els.marks.clientHeight;
  if (!w || !h) return;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const targetW = Math.round(w * dpr);
  const targetH = Math.round(h * dpr);
  if (els.marks.width !== targetW || els.marks.height !== targetH) {
    els.marks.width = targetW;
    els.marks.height = targetH;
  }
}

function drawOverlay() {
  if (els.source.hidden) return;
  syncMarksCanvasSize();
  const ctx = els.marks.getContext('2d');
  const cw = els.marks.width;
  const ch = els.marks.height;
  ctx.clearRect(0, 0, cw, ch);
  if (!cw || !ch) return;

  const box = getVideoContentRect();
  const markRect = els.marks.getBoundingClientRect();
  const ox = markRect.width ? ((box.left - markRect.left) / markRect.width) * cw : 0;
  const oy = markRect.height ? ((box.top - markRect.top) / markRect.height) * ch : 0;
  const bw = markRect.width ? (box.width / markRect.width) * cw : cw;
  const bh = markRect.height ? (box.height / markRect.height) * ch : ch;
  const toPx = (u, v) => [ox + u * bw, oy + v * bh];

  // Court calibration corners and quad.
  if (state.corners.length > 0) {
    ctx.save();
    if (state.corners.length === 4) {
      ctx.beginPath();
      state.corners.forEach(([u, v], i) => {
        const [px, py] = toPx(u, v);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.closePath();
      ctx.strokeStyle = 'rgba(74, 222, 128, 0.85)';
      ctx.lineWidth = 2;
      ctx.stroke();
    }
    ctx.font = '600 11px system-ui, sans-serif';
    state.corners.forEach(([u, v], i) => {
      const [px, py] = toPx(u, v);
      ctx.fillStyle = '#22c55e';
      ctx.beginPath();
      ctx.arc(px, py, 5, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = '#090d16';
      ctx.fillRect(px + 7, py - 9, 22, 14);
      ctx.fillStyle = '#f8fafc';
      ctx.fillText(CORNER_TAGS[i], px + 9, py + 2);
    });
    ctx.restore();
  }

  const projector = state.camera?.toImage ? state.camera : state.projector;
  const frame = buildRenderFrame(state);

  // Projected feet and ball positions at current t.
  if (projector) {
    const drawCourtMarker = (sampleArr, color, label) => {
      const uv = projector.toImage(sampleArr[0], sampleArr[1]);
      if (!uv) return null;
      const [px, py] = toPx(uv[0], uv[1]);
      ctx.save();
      ctx.strokeStyle = color;
      ctx.fillStyle = color;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(px, py, 5, 0, Math.PI * 2);
      ctx.stroke();
      ctx.font = '600 11px system-ui, sans-serif';
      ctx.fillText(label, px + 7, py + 4);
      ctx.restore();
      return [px, py];
    };

    const nearFeetPx = state.tracks.near.length
      ? drawCourtMarker(frame.payload.near, '#38bdf8', 'N')
      : null;
    const farFeetPx = state.tracks.far.length
      ? drawCourtMarker(frame.payload.far, '#f472b6', 'F')
      : null;
    if (state.tracks.ball.length) {
      drawCourtMarker(frame.payload.ball, '#facc15', 'B');
    }

    // Tracked heads and plumb lines to feet.
    const drawHead = (playerSide, feetPx) => {
      const hs = sampleHeadTrack(state.headTracks[playerSide], state.t);
      if (!hs) return;
      const [hx, hy] = toPx(hs.u, hs.v);
      ctx.save();
      if (feetPx) {
        ctx.setLineDash([4, 3]);
        ctx.strokeStyle = 'rgba(255, 255, 255, 0.55)';
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.moveTo(hx, hy);
        ctx.lineTo(feetPx[0], feetPx[1]);
        ctx.stroke();
        ctx.setLineDash([]);
      }
      const isManual = hs.source === 'manual' && hs.exact;
      ctx.strokeStyle = isManual ? '#f59e0b' : '#22d3ee';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(hx, hy, 7, 0, Math.PI * 2);
      ctx.moveTo(hx - 11, hy);
      ctx.lineTo(hx + 11, hy);
      ctx.moveTo(hx, hy - 11);
      ctx.lineTo(hx, hy + 11);
      ctx.stroke();
      ctx.restore();
    };

    drawHead('near', nearFeetPx);
    drawHead('far', farFeetPx);
  } else {
    // Still render head crosshairs even if projector is unavailable.
    for (const playerSide of ['near', 'far']) {
      const hs = sampleHeadTrack(state.headTracks[playerSide], state.t);
      if (!hs) continue;
      const [hx, hy] = toPx(hs.u, hs.v);
      ctx.save();
      ctx.strokeStyle = hs.source === 'manual' ? '#f59e0b' : '#22d3ee';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(hx, hy, 7, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
    }
  }
}

function updateStats(frame) {
  const { payload, headEstimate, headSample, hasFeetTrack } = frame;
  const player = payload.side === 'near' ? payload.near : payload.far;

  let eyeText = '1.64 m (default)';
  let dxText = '0.00 m';
  if (headEstimate) {
    eyeText = `${headEstimate.eyeHeight.toFixed(2)} m`;
    dxText = `${headEstimate.dx >= 0 ? '+' : ''}${headEstimate.dx.toFixed(2)} m`;
  } else if (headSample && !hasFeetTrack) {
    eyeText = 'Mark feet';
    dxText = 'Mark feet';
  }

  const items = [
    ['Ball speed', `${payload.ball[3].toFixed(1)} km/h`],
    ['Ball height', `${payload.ball[2].toFixed(2)} m`],
    [`${payload.side === 'near' ? 'Near' : 'Far'} speed`, `${player[3].toFixed(1)} km/h`],
    ['Eye height', eyeText],
    ['Lateral offset', dxText],
    ['Hits', `${payload.hits.near.length} / ${payload.hits.far.length}`],
  ];

  els.stats.replaceChildren(
    ...items.map(([label, value]) => {
      const box = document.createElement('div');
      const small = document.createElement('small');
      const strong = document.createElement('strong');
      small.textContent = label;
      strong.textContent = value;
      box.append(small, strong);
      return box;
    })
  );
}

function updateUI(frame) {
  const isNear = state.side === 'near';
  els.near.classList.toggle('on', isNear);
  els.far.classList.toggle('on', !isNear);
  els.tag.textContent = isNear ? '01 \u00A0 / \u00A0 NEAR COURT' : '02 \u00A0 / \u00A0 FAR COURT';

  els.play.classList.toggle('on', state.playing);
  els.play.textContent = state.playing ? 'Pause' : 'Play';

  els.seek.max = String(state.duration);
  els.seek.value = String(state.t);
  els.time.textContent = `${state.t.toFixed(2)} / ${state.duration.toFixed(2)} s`;

  const sign = state.spin > 0 ? '+' : '';
  els.force.textContent = `${sign}${state.spin.toFixed(1)} m/s\u00b2`;

  const modeNeedsHeight = ['nearHit', 'farHit', 'ball'].includes(els.mode.value);
  els.height.disabled = !modeNeedsHeight;

  if (state.sourceMode === 'video') {
    if (statusMessage) {
      els.help.textContent = statusMessage;
    } else if (state.corners.length < 4) {
      const idx = state.corners.length;
      els.help.textContent = `Step ${idx + 1}/4: Click ${CORNER_LABELS[idx]} on the video.`;
    } else if (els.mode.value === 'nearHead' || els.mode.value === 'farHead') {
      els.help.textContent =
        'Click player eye level to anchor and auto-track forward. Scrub and click again to correct drift.';
    } else {
      els.help.textContent = 'Click video at current time to mark the selected element.';
    }

    const totalHits = state.hits.near.length + state.hits.far.length;
    els.count.textContent =
      `${state.corners.length}/4 corners \u00b7 Near ${state.tracks.near.length} \u00b7 ` +
      `Far ${state.tracks.far.length} \u00b7 Ball ${state.tracks.ball.length} \u00b7 ` +
      `Hits ${totalHits} \u00b7 Head N:${state.headTracks.near.length} F:${state.headTracks.far.length}`;

    els.undo.disabled = state.undoStack.length === 0;
    dyn.resetCorners.disabled = state.corners.length === 0;

    const headSide = activeHeadSide();
    const headPts = state.headTracks[headSide];
    dyn.trackHead.textContent = trackingAbort ? 'Stop tracking' : 'Track head';
    dyn.trackHead.disabled = !trackingAbort && (state.corners.length < 4 || headPts.length === 0);
    dyn.clearHead.disabled = headPts.length === 0;

    if (trackingAbort) {
      dyn.headStatus.textContent = `Tracking ${headSide} head... ${headPts.length} pts`;
    } else if (state.corners.length === 4 && !state.camera) {
      dyn.headStatus.textContent = '3D camera depth unavailable (corners lack perspective); head offset stays 0.';
    } else if (frame.headEstimate) {
      const { eyeHeight, dx } = frame.headEstimate;
      dyn.headStatus.textContent =
        `${state.side} eye ${eyeHeight.toFixed(2)} m \u00b7 dx ${dx >= 0 ? '+' : ''}${dx.toFixed(2)} m`;
    } else if (headPts.length > 0 && !frame.hasFeetTrack) {
      dyn.headStatus.textContent = `${headSide} head: ${headPts.length} pts (mark feet to estimate eye/dx)`;
    } else {
      dyn.headStatus.textContent = `${headSide} head: ${headPts.length} pts`;
    }
  } else {
    els.help.textContent = DEMO_HELP;
  }
}

function renderAll() {
  const frame = buildRenderFrame(state);
  renderScene(frame.payload);
  updateStats(frame);
  updateUI(frame);
  drawOverlay();
}

function stopTracking() {
  if (trackingAbort) {
    trackingAbort.abort();
    trackingAbort = null;
  }
}

function pausePlayback() {
  state.playing = false;
  if (state.sourceMode === 'video' && !els.video.paused) {
    els.video.pause();
  }
}

function seekVideo(targetTime) {
  const clamped = Math.max(0, Math.min(state.duration, targetTime));
  state.t = clamped;
  if (state.sourceMode !== 'video') {
    renderAll();
    return Promise.resolve();
  }
  if (Math.abs(els.video.currentTime - clamped) < 0.001 && els.video.readyState >= 2) {
    renderAll();
    return Promise.resolve();
  }
  return new Promise((resolve) => {
    let settled = false;
    const done = () => {
      if (settled) return;
      settled = true;
      els.video.removeEventListener('seeked', done);
      clearTimeout(timer);
      renderAll();
      resolve();
    };
    const timer = setTimeout(done, 400);
    els.video.addEventListener('seeked', done, { once: true });
    els.video.currentTime = clamped;
  });
}

function captureWorkFrame() {
  const vw = els.video.videoWidth;
  const vh = els.video.videoHeight;
  if (!vw || !vh) return null;
  const scale = Math.min(1, WORK_MAX_WIDTH / vw);
  const w = Math.max(32, Math.round(vw * scale));
  const h = Math.max(32, Math.round(vh * scale));
  if (workCanvas.width !== w || workCanvas.height !== h) {
    workCanvas.width = w;
    workCanvas.height = h;
  }
  workCtx.drawImage(els.video, 0, 0, w, h);
  const img = workCtx.getImageData(0, 0, w, h);
  return { width: w, height: h, rgba: img.data };
}

async function runHeadTracking(playerSide, anchorTime) {
  stopTracking();
  if (state.sourceMode !== 'video' || !els.video.videoWidth) return;

  const track = state.headTracks[playerSide];
  const anchor =
    track.find((p) => Math.abs(p.t - anchorTime) < MARK_TIME_EPS) ||
    track.filter((p) => p.t <= anchorTime + MARK_TIME_EPS).at(-1);
  if (!anchor) return;

  pausePlayback();
  const controller = new AbortController();
  trackingAbort = controller;
  const { signal } = controller;
  statusMessage = '';

  await seekVideo(anchor.t);
  if (signal.aborted) return;

  const firstFrame = captureWorkFrame();
  if (!firstFrame) {
    trackingAbort = null;
    renderAll();
    return;
  }

  const { width, height } = firstFrame;
  const patchRadius = Math.max(7, Math.round(width * 0.022));
  const searchRadius = Math.max(16, Math.round(width * 0.045));
  let currX = anchor.u * width;
  let currY = anchor.v * height;
  const anchorPatch = extractPatch(firstFrame.rgba, width, height, currX, currY, patchRadius);
  if (!anchorPatch) {
    statusMessage = 'Click closer to the head interior (patch too near edge or flat).';
    trackingAbort = null;
    renderAll();
    return;
  }

  let prevPatch = anchorPatch;
  let vx = 0;
  let vy = 0;
  let pushedTrackUndo = false;

  const nextManual = track.find((p) => p.source === 'manual' && p.t > anchor.t + MARK_TIME_EPS);
  const endT = Math.min(
    state.duration,
    anchor.t + TRACK_MAX_DURATION_S,
    nextManual ? nextManual.t - MARK_TIME_EPS : state.duration
  );

  for (let t = anchor.t + STEP_S; t <= endT + 1e-4; t += STEP_S) {
    if (signal.aborted) break;
    await seekVideo(Math.min(endT, t));
    if (signal.aborted) break;

    const frame = captureWorkFrame();
    if (!frame) break;

    const predX = currX + vx * 0.6;
    const predY = currY + vy * 0.6;
    const match = matchPatch(anchorPatch, prevPatch, frame.rgba, frame.width, frame.height, predX, predY, searchRadius);
    if (!match || match.confidence < TRACK_MIN_CONFIDENCE) {
      statusMessage = `Head track paused at ${state.t.toFixed(2)} s (low match confidence); click head to correct.`;
      break;
    }

    vx = match.x - currX;
    vy = match.y - currY;
    currX = match.x;
    currY = match.y;

    const nextPatch = extractPatch(frame.rgba, frame.width, frame.height, currX, currY, patchRadius);
    if (nextPatch) prevPatch = nextPatch;

    if (!pushedTrackUndo) {
      pushUndo(state);
      pushedTrackUndo = true;
    }
    upsertTrackedHeadPoint(state.headTracks[playerSide], state.t, currX / width, currY / height, match.confidence);
    renderAll();
  }

  if (trackingAbort === controller) {
    trackingAbort = null;
  }
  renderAll();
}

function loadDemo() {
  stopTracking();
  pausePlayback();
  if (videoObjectUrl) {
    URL.revokeObjectURL(videoObjectUrl);
    videoObjectUrl = null;
  }
  els.video.removeAttribute('src');
  els.video.load();
  els.source.hidden = true;
  els.edit.hidden = true;
  els.name.textContent = 'Sample rally';
  statusMessage = '';
  state = createDemoState();
  els.spin.value = '0';
  renderAll();
}

function loadVideoFile(file) {
  stopTracking();
  pausePlayback();
  if (videoObjectUrl) URL.revokeObjectURL(videoObjectUrl);
  videoObjectUrl = URL.createObjectURL(file);
  statusMessage = '';

  els.name.textContent = file.name.replace(/\.[^.]+$/, '') || file.name;
  els.source.hidden = false;
  els.edit.hidden = false;
  state = createVideoState(0, 16 / 9);
  els.spin.value = '0';

  els.video.src = videoObjectUrl;
  els.video.onloadedmetadata = () => {
    const aspect = els.video.videoHeight ? els.video.videoWidth / els.video.videoHeight : 16 / 9;
    state.duration = Number.isFinite(els.video.duration) ? els.video.duration : 0;
    state.aspect = aspect;
    seekVideo(0);
  };
  renderAll();
}

// Event bindings
els.file.addEventListener('change', () => {
  const file = els.file.files?.[0];
  if (file) loadVideoFile(file);
  els.file.value = '';
});

els.demo.addEventListener('click', loadDemo);

els.near.addEventListener('click', () => {
  state.side = 'near';
  renderAll();
});

els.far.addEventListener('click', () => {
  state.side = 'far';
  renderAll();
});

els.play.addEventListener('click', () => {
  stopTracking();
  if (state.playing) {
    pausePlayback();
    renderAll();
    return;
  }
  if (state.duration > 0 && state.t >= state.duration - 0.01) {
    state.t = 0;
    if (state.sourceMode === 'video') els.video.currentTime = 0;
  }
  state.playing = true;
  lastRafMs = performance.now();
  if (state.sourceMode === 'video') {
    els.video.play().catch(() => {
      state.playing = false;
      renderAll();
    });
  }
  renderAll();
});

els.seek.addEventListener('input', () => {
  stopTracking();
  pausePlayback();
  seekVideo(Number(els.seek.value));
});

els.prev.addEventListener('click', () => {
  stopTracking();
  pausePlayback();
  seekVideo(state.t - STEP_S);
});

els.next.addEventListener('click', () => {
  stopTracking();
  pausePlayback();
  seekVideo(state.t + STEP_S);
});

els.undo.addEventListener('click', () => {
  stopTracking();
  statusMessage = '';
  if (undoLast(state)) renderAll();
});

els.mode.addEventListener('change', () => {
  statusMessage = '';
  renderAll();
});

els.spin.addEventListener('input', () => {
  state.spin = Number(els.spin.value);
  renderAll();
});

els.marks.addEventListener('click', (event) => {
  if (state.sourceMode !== 'video') return;
  stopTracking();
  pausePlayback();

  const box = getVideoContentRect();
  if (!box.width || !box.height) return;
  const u = (event.clientX - box.left) / box.width;
  const v = (event.clientY - box.top) / box.height;
  if (u < 0 || u > 1 || v < 0 || v > 1) return;

  statusMessage = '';
  const result = markAtCurrentTime(state, els.mode.value, state.t, u, v, Number(els.height.value));
  if (!result.ok) {
    statusMessage = result.error;
    renderAll();
    return;
  }

  renderAll();

  if (result.kind === 'head') {
    runHeadTracking(result.playerSide, result.t);
  }
});

dyn.trackHead.addEventListener('click', () => {
  if (trackingAbort) {
    stopTracking();
    renderAll();
    return;
  }
  const playerSide = activeHeadSide();
  if (!state.headTracks[playerSide].length) return;
  runHeadTracking(playerSide, state.t);
});

dyn.clearHead.addEventListener('click', () => {
  stopTracking();
  statusMessage = '';
  if (clearHeadTrack(state, activeHeadSide())) renderAll();
});

dyn.resetCorners.addEventListener('click', () => {
  stopTracking();
  statusMessage = '';
  if (resetCorners(state)) renderAll();
});

els.video.addEventListener('ended', () => {
  state.playing = false;
  state.t = state.duration;
  renderAll();
});

window.addEventListener('resize', drawOverlay);

window.addEventListener('keydown', (event) => {
  const tag = event.target?.tagName;
  if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA') return;
  if (event.code === 'Space') {
    event.preventDefault();
    els.play.click();
  } else if (state.sourceMode === 'video' && event.code === 'ArrowLeft') {
    event.preventDefault();
    els.prev.click();
  } else if (state.sourceMode === 'video' && event.code === 'ArrowRight') {
    event.preventDefault();
    els.next.click();
  }
});

function tick(nowMs) {
  if (state.playing) {
    if (state.sourceMode === 'demo') {
      const dt = lastRafMs ? Math.min(0.1, (nowMs - lastRafMs) / 1000) : 0;
      state.t = state.duration > 0 ? (state.t + dt) % state.duration : 0;
      renderAll();
    } else if (!els.video.paused) {
      state.t = els.video.currentTime;
      renderAll();
    }
  }
  lastRafMs = nowMs;
  requestAnimationFrame(tick);
}

renderAll();
requestAnimationFrame(tick);
