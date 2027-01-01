import { contactsFor, calibrate, corners as defaultCorners, demo, sample } from './model.js';

export const NOMINAL_EYE_HEIGHT_M = 1.64;
export const BALL_RADIUS_M = 0.033;
export const MARK_TIME_EPS = 0.015;
export const ZERO_HEAD = Object.freeze({ dx: 0, dy: 0, yaw: 0, pitch: 0 });
export const CORNER_LABELS = Object.freeze([
  'Far-left doubles corner',
  'Far-right doubles corner',
  'Near-right doubles corner',
  'Near-left doubles corner',
]);
export const HEAD_ASSUMPTIONS =
  'Assumptions: fixed centered pinhole camera (principal point at frame center, square pixels, zero lens distortion); head lies at the feet depth plane Z (vertical torso); click eye level; nominal standing eye height is 1.64 m (dy = eye - 1.64 m); yaw and pitch are 0 rad when unobserved.';

const DEFAULT_SAMPLE = Object.freeze({
  near: [0, 12.5, 0, 0],
  far: [0, -12.5, 0, 0],
  ball: [0, 0, BALL_RADIUS_M, 0],
});

function solveLinear(A, b) {
  const n = b.length;
  const M = A.map((row, i) => [...row, b[i]]);
  for (let col = 0; col < n; col++) {
    let pivot = col;
    for (let r = col + 1; r < n; r++) {
      if (Math.abs(M[r][col]) > Math.abs(M[pivot][col])) pivot = r;
    }
    [M[col], M[pivot]] = [M[pivot], M[col]];
    const div = M[col][col];
    if (Math.abs(div) < 1e-10) return null;
    for (let k = col; k <= n; k++) M[col][k] /= div;
    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const factor = M[r][col];
      for (let k = col; k <= n; k++) M[r][k] -= factor * M[col][k];
    }
  }
  return M.map((row) => row[n]);
}

function dot(a, b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

function cross(a, b) {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

function normalize(v) {
  const len = Math.hypot(v[0], v[1], v[2]);
  if (len < 1e-12) return null;
  return [v[0] / len, v[1] / len, v[2] / len];
}

// Compute forward homography mapping court (x, z) to normalized image (u, v).
export function createCourtProjector(points, aspect = 16 / 9, cornersList = defaultCorners) {
  if (!Array.isArray(points) || points.length !== 4) return null;
  const rows = [];
  const rhs = [];
  for (let i = 0; i < 4; i++) {
    const [x, z] = cornersList[i];
    const [u, v] = points[i];
    const uc = (u - 0.5) * aspect;
    const vc = v - 0.5;
    rows.push([x, z, 1, 0, 0, 0, -uc * x, -uc * z]);
    rhs.push(uc);
    rows.push([0, 0, 0, x, z, 1, -vc * x, -vc * z]);
    rhs.push(vc);
  }
  const m = solveLinear(rows, rhs);
  if (!m) return null;
  const [m00, m01, m02, m10, m11, m12, m20, m21] = m;

  function toImage(x, z) {
    const denom = m20 * x + m21 * z + 1;
    if (Math.abs(denom) < 1e-9) return null;
    const uc = (m00 * x + m01 * z + m02) / denom;
    const vc = (m10 * x + m11 * z + m12) / denom;
    return [uc / aspect + 0.5, vc + 0.5];
  }

  return { m, aspect, toImage };
}

// Estimate pinhole camera extrinsics and focal length from 4 planar court corners.
// Assumes principal point at frame center (0.5, 0.5), square pixels, and no lens distortion.
export function estimateCameraFromCorners(points, aspect = 16 / 9, cornersList = defaultCorners) {
  const proj = createCourtProjector(points, aspect, cornersList);
  if (!proj) return null;
  const [m00, m01, m02, m10, m11, m12, m20, m21] = proj.m;

  const A1 = m20 * m21;
  const B1 = -(m00 * m01 + m10 * m11);
  const A2 = m20 * m20 - m21 * m21;
  const B2 = -(m00 * m00 + m10 * m10 - m01 * m01 - m11 * m11);
  const denom = A1 * A1 + A2 * A2;
  if (denom < 1e-10) return null;

  const f2 = (A1 * B1 + A2 * B2) / denom;
  if (!Number.isFinite(f2) || f2 <= 0.01) return null;
  const f = Math.sqrt(f2);

  const v1 = [m00 / f, m10 / f, m20];
  const v3 = [m01 / f, m11 / f, m21];
  const vt = [m02 / f, m12 / f, 1];

  const s = (Math.hypot(...v1) + Math.hypot(...v3)) / 2;
  if (s < 1e-9) return null;

  const r1 = normalize(v1);
  if (!r1) return null;
  const proj13 = dot(v3, r1);
  const r3 = normalize([v3[0] - proj13 * r1[0], v3[1] - proj13 * r1[1], v3[2] - proj13 * r1[2]]);
  if (!r3) return null;
  const r2 = normalize(cross(r3, r1));
  if (!r2) return null;

  const t = [vt[0] / s, vt[1] / s, vt[2] / s];
  const C = [-dot(r1, t), -dot(r2, t), -dot(r3, t)];

  // Reject inverted or ground-level solutions from self-intersecting corner clicks.
  if (!Number.isFinite(C[1]) || C[1] <= 0.25) return null;

  return { f, aspect, r1, r2, r3, t, C, toImage: proj.toImage };
}

// Intersect the head pixel ray with the vertical plane Z = feetZ.
export function estimateHeadOffset(camera, feetXZ, headUV) {
  if (!camera || !feetXZ || !headUV) return null;
  const [xf, zf] = feetXZ;
  const [uh, vh] = headUV;
  const dCam = [((uh - 0.5) * camera.aspect) / camera.f, (vh - 0.5) / camera.f, 1];
  const { r1, r2, r3, C } = camera;
  const dw = [
    r1[0] * dCam[0] + r1[1] * dCam[1] + r1[2] * dCam[2],
    r2[0] * dCam[0] + r2[1] * dCam[1] + r2[2] * dCam[2],
    r3[0] * dCam[0] + r3[1] * dCam[1] + r3[2] * dCam[2],
  ];
  if (Math.abs(dw[2]) < 1e-6) return null;
  const lambda = (zf - C[2]) / dw[2];
  if (lambda <= 0) return null;

  const xHead = C[0] + lambda * dw[0];
  const yHead = C[1] + lambda * dw[1];
  if (!Number.isFinite(xHead) || !Number.isFinite(yHead) || yHead < 0.2 || yHead > 3.0) {
    return null;
  }

  const dx = Math.max(-2.0, Math.min(2.0, xHead - xf));
  const eyeHeight = Math.max(0.3, Math.min(2.6, yHead));
  return {
    dx,
    dy: eyeHeight - NOMINAL_EYE_HEIGHT_M,
    yaw: 0,
    pitch: 0,
    eyeHeight,
  };
}

// Interpolate a sorted head track [{t, u, v, source, confidence}] at time t.
export function sampleHeadTrack(headTrack, t) {
  if (!headTrack || headTrack.length === 0) return null;
  if (headTrack.length === 1) {
    const p = headTrack[0];
    return { u: p.u, v: p.v, source: p.source, exact: Math.abs(p.t - t) < 0.02 };
  }
  const idx = headTrack.findIndex((p) => p.t > t);
  if (idx === 0) {
    const p = headTrack[0];
    return { u: p.u, v: p.v, source: p.source, exact: Math.abs(p.t - t) < 0.02 };
  }
  if (idx === -1) {
    const p = headTrack[headTrack.length - 1];
    return { u: p.u, v: p.v, source: p.source, exact: Math.abs(p.t - t) < 0.02 };
  }
  const a = headTrack[idx - 1];
  const b = headTrack[idx];
  const dt = b.t - a.t;
  const alpha = dt > 1e-6 ? (t - a.t) / dt : 0;
  return {
    u: a.u + (b.u - a.u) * alpha,
    v: a.v + (b.v - a.v) * alpha,
    source: alpha < 0.5 ? a.source : b.source,
    exact: false,
  };
}

// Extract zero-mean normalized RGB patch around integer pixel (cx, cy).
export function extractPatch(rgba, width, height, cx, cy, radius) {
  const rx = Math.round(cx);
  const ry = Math.round(cy);
  if (rx - radius < 0 || ry - radius < 0 || rx + radius >= width || ry + radius >= height) {
    return null;
  }
  const size = radius * 2 + 1;
  const n = size * size;
  const vals = new Float32Array(n * 3);
  let meanR = 0;
  let meanG = 0;
  let meanB = 0;
  let k = 0;
  for (let dy = -radius; dy <= radius; dy++) {
    const rowOff = (ry + dy) * width;
    for (let dx = -radius; dx <= radius; dx++) {
      const i = (rowOff + (rx + dx)) * 4;
      const r = rgba[i];
      const g = rgba[i + 1];
      const b = rgba[i + 2];
      vals[k] = r;
      vals[k + n] = g;
      vals[k + 2 * n] = b;
      meanR += r;
      meanG += g;
      meanB += b;
      k++;
    }
  }
  meanR /= n;
  meanG /= n;
  meanB /= n;
  let normSq = 0;
  for (let i = 0; i < n; i++) {
    const dr = vals[i] - meanR;
    const dg = vals[i + n] - meanG;
    const db = vals[i + 2 * n] - meanB;
    vals[i] = dr;
    vals[i + n] = dg;
    vals[i + 2 * n] = db;
    normSq += dr * dr + dg * dg + db * db;
  }
  const norm = Math.sqrt(normSq);
  if (norm < 1e-3) return null;
  const inv = 1 / norm;
  for (let i = 0; i < vals.length; i++) vals[i] *= inv;
  return { radius, size, vals };
}

function scorePatchAt(patch, rgba, width, cx, cy) {
  const { radius, size, vals } = patch;
  const n = size * size;
  let sumR = 0;
  let sumG = 0;
  let sumB = 0;
  let sumSqR = 0;
  let sumSqG = 0;
  let sumSqB = 0;
  let dotSum = 0;
  let k = 0;
  for (let dy = -radius; dy <= radius; dy++) {
    const rowOff = (cy + dy) * width;
    for (let dx = -radius; dx <= radius; dx++) {
      const i = (rowOff + (cx + dx)) * 4;
      const r = rgba[i];
      const g = rgba[i + 1];
      const b = rgba[i + 2];
      sumR += r;
      sumG += g;
      sumB += b;
      sumSqR += r * r;
      sumSqG += g * g;
      sumSqB += b * b;
      dotSum += r * vals[k] + g * vals[k + n] + b * vals[k + 2 * n];
      k++;
    }
  }
  const varSum =
    sumSqR - (sumR * sumR) / n + (sumSqG - (sumG * sumG) / n) + (sumSqB - (sumB * sumB) / n);
  if (varSum <= 1e-3) return 0;
  return dotSum / Math.sqrt(varSum);
}

function parabolicOffset(left, center, right) {
  const denom = 2 * (left - 2 * center + right);
  if (Math.abs(denom) < 1e-6) return 0;
  return Math.max(-0.5, Math.min(0.5, (left - right) / denom));
}

// Match template patch in RGBA frame around (predX, predY) using two-stage ZNCC.
export function matchPatch(anchorPatch, prevPatch, rgba, width, height, predX, predY, searchRadius = 22) {
  if (!anchorPatch) return null;
  const r = anchorPatch.radius;
  const minX = r + 1;
  const maxX = width - r - 2;
  const minY = r + 1;
  const maxY = height - r - 2;
  if (minX > maxX || minY > maxY) return null;

  const px = Math.max(minX, Math.min(maxX, Math.round(predX)));
  const py = Math.max(minY, Math.min(maxY, Math.round(predY)));
  const x0 = Math.max(minX, px - searchRadius);
  const x1 = Math.min(maxX, px + searchRadius);
  const y0 = Math.max(minY, py - searchRadius);
  const y1 = Math.min(maxY, py + searchRadius);
  const distNorm = searchRadius * searchRadius + 1;

  const evalCandidate = (cx, cy) => {
    const sAnchor = scorePatchAt(anchorPatch, rgba, width, cx, cy);
    const raw = prevPatch ? 0.65 * sAnchor + 0.35 * scorePatchAt(prevPatch, rgba, width, cx, cy) : sAnchor;
    const d2 = (cx - predX) * (cx - predX) + (cy - predY) * (cy - predY);
    return { raw, penalized: raw - 0.03 * (d2 / distNorm) };
  };

  let bestX = px;
  let bestY = py;
  let bestPen = -Infinity;
  let bestRaw = -1;

  for (let cy = y0; cy <= y1; cy += 2) {
    for (let cx = x0; cx <= x1; cx += 2) {
      const { raw, penalized } = evalCandidate(cx, cy);
      if (penalized > bestPen) {
        bestPen = penalized;
        bestRaw = raw;
        bestX = cx;
        bestY = cy;
      }
    }
  }

  const fx0 = Math.max(minX, bestX - 2);
  const fx1 = Math.min(maxX, bestX + 2);
  const fy0 = Math.max(minY, bestY - 2);
  const fy1 = Math.min(maxY, bestY + 2);
  const grid = new Map();

  for (let cy = fy0; cy <= fy1; cy++) {
    for (let cx = fx0; cx <= fx1; cx++) {
      const { raw, penalized } = evalCandidate(cx, cy);
      grid.set(`${cx},${cy}`, penalized);
      if (penalized > bestPen) {
        bestPen = penalized;
        bestRaw = raw;
        bestX = cx;
        bestY = cy;
      }
    }
  }

  const getNeighbor = (nx, ny) => {
    if (nx < minX || nx > maxX || ny < minY || ny > maxY) return undefined;
    const key = `${nx},${ny}`;
    if (grid.has(key)) return grid.get(key);
    return evalCandidate(nx, ny).penalized;
  };

  const sL = getNeighbor(bestX - 1, bestY);
  const sR = getNeighbor(bestX + 1, bestY);
  const sU = getNeighbor(bestX, bestY - 1);
  const sD = getNeighbor(bestX, bestY + 1);
  const subX = sL !== undefined && sR !== undefined ? parabolicOffset(sL, bestPen, sR) : 0;
  const subY = sU !== undefined && sD !== undefined ? parabolicOffset(sU, bestPen, sD) : 0;

  return {
    x: bestX + subX,
    y: bestY + subY,
    confidence: Math.max(-1, Math.min(1, bestRaw)),
  };
}

function cloneTracks(tracks) {
  return {
    near: tracks.near.map((p) => [...p]),
    far: tracks.far.map((p) => [...p]),
    ball: tracks.ball.map((p) => [...p]),
  };
}

function cloneHits(hits) {
  return { near: [...hits.near], far: [...hits.far] };
}

function cloneHeadTracks(headTracks) {
  return {
    near: headTracks.near.map((p) => ({ ...p })),
    far: headTracks.far.map((p) => ({ ...p })),
  };
}

function snapshotState(state) {
  return {
    corners: state.corners.map((c) => [...c]),
    tracks: cloneTracks(state.tracks),
    hits: cloneHits(state.hits),
    headTracks: cloneHeadTracks(state.headTracks),
  };
}

function recomputeCalibration(state) {
  if (state.corners.length === 4) {
    state.toCourt = calibrate(state.corners);
    state.projector = createCourtProjector(state.corners, state.aspect);
    state.camera = estimateCameraFromCorners(state.corners, state.aspect);
  } else {
    state.toCourt = null;
    state.projector = null;
    state.camera = null;
  }
}

export function createDemoState() {
  return {
    sourceMode: 'demo',
    duration: 4.44,
    aspect: 16 / 9,
    t: 0,
    side: 'near',
    spin: 0,
    playing: true,
    corners: [],
    toCourt: null,
    projector: null,
    camera: null,
    tracks: cloneTracks(demo),
    hits: cloneHits(demo.hits),
    headTracks: { near: [], far: [] },
    undoStack: [],
  };
}

export function createVideoState(duration = 0, aspect = 16 / 9) {
  return {
    sourceMode: 'video',
    duration: Number.isFinite(duration) && duration > 0 ? duration : 0,
    aspect: Number.isFinite(aspect) && aspect > 0 ? aspect : 16 / 9,
    t: 0,
    side: 'near',
    spin: 0,
    playing: false,
    corners: [],
    toCourt: null,
    projector: null,
    camera: null,
    tracks: { near: [], far: [], ball: [] },
    hits: { near: [], far: [] },
    headTracks: { near: [], far: [] },
    undoStack: [],
  };
}

export function pushUndo(state) {
  state.undoStack.push(snapshotState(state));
}

export function undoLast(state) {
  const prev = state.undoStack.pop();
  if (!prev) return false;
  state.corners = prev.corners;
  state.tracks = prev.tracks;
  state.hits = prev.hits;
  state.headTracks = prev.headTracks;
  recomputeCalibration(state);
  return true;
}

export function resetCorners(state) {
  if (state.corners.length === 0) return false;
  pushUndo(state);
  state.corners = [];
  recomputeCalibration(state);
  return true;
}

export function addCalibrationCorner(state, u, v) {
  if (state.corners.length >= 4) return { ok: false, error: 'All four corners are already marked.' };
  pushUndo(state);
  state.corners.push([u, v]);
  if (state.corners.length === 4) {
    try {
      recomputeCalibration(state);
    } catch (err) {
      undoLast(state);
      return { ok: false, error: err?.message || 'Mark four distinct court corners.' };
    }
  }
  return { ok: true, count: state.corners.length };
}

function upsertSample(track, entry) {
  const idx = track.findIndex((p) => Math.abs(p[0] - entry[0]) < MARK_TIME_EPS);
  if (idx >= 0) track[idx] = entry;
  else {
    track.push(entry);
    track.sort((a, b) => a[0] - b[0]);
  }
}

function upsertTime(list, t) {
  const idx = list.findIndex((v) => Math.abs(v - t) < MARK_TIME_EPS);
  if (idx >= 0) list[idx] = t;
  else {
    list.push(t);
    list.sort((a, b) => a - b);
  }
}

// Insert a manual head anchor at t and drop stale auto-tracked points until the next manual anchor.
export function setManualHeadPoint(headTrack, t, u, v) {
  const nextManual = headTrack.find((p) => p.source === 'manual' && p.t > t + MARK_TIME_EPS);
  const cutoff = nextManual ? nextManual.t : Infinity;
  const filtered = headTrack.filter((p) => {
    if (Math.abs(p.t - t) < MARK_TIME_EPS) return false;
    if (p.source === 'tracked' && p.t > t && p.t < cutoff) return false;
    return true;
  });
  filtered.push({ t, u, v, source: 'manual', confidence: 1 });
  filtered.sort((a, b) => a.t - b.t);
  return filtered;
}

export function upsertTrackedHeadPoint(headTrack, t, u, v, confidence) {
  const existingIdx = headTrack.findIndex((p) => Math.abs(p.t - t) < MARK_TIME_EPS);
  if (existingIdx >= 0) {
    if (headTrack[existingIdx].source === 'manual') return false;
    headTrack[existingIdx] = { t, u, v, source: 'tracked', confidence };
    return true;
  }
  headTrack.push({ t, u, v, source: 'tracked', confidence });
  headTrack.sort((a, b) => a.t - b.t);
  return true;
}

export function clearHeadTrack(state, playerSide) {
  if (!state.headTracks[playerSide]?.length) return false;
  pushUndo(state);
  state.headTracks[playerSide] = [];
  return true;
}

export function markAtCurrentTime(state, editMode, t, u, v, ballHeight = 1) {
  if (state.corners.length < 4) {
    return addCalibrationCorner(state, u, v);
  }
  if (editMode === 'nearHead' || editMode === 'farHead') {
    const playerSide = editMode === 'nearHead' ? 'near' : 'far';
    pushUndo(state);
    state.headTracks[playerSide] = setManualHeadPoint(state.headTracks[playerSide], t, u, v);
    return { ok: true, kind: 'head', playerSide, t };
  }
  if (!state.toCourt) return { ok: false, error: 'Calibrate four corners first.' };

  const [x, z] = state.toCourt(u, v);
  if (!Number.isFinite(x) || !Number.isFinite(z)) {
    return { ok: false, error: 'Point projects outside court plane.' };
  }
  const h = Math.max(BALL_RADIUS_M, Math.min(15, Number.isFinite(ballHeight) ? ballHeight : 1));
  pushUndo(state);

  switch (editMode) {
    case 'near':
      upsertSample(state.tracks.near, [t, x, z, 0]);
      break;
    case 'far':
      upsertSample(state.tracks.far, [t, x, z, 0]);
      break;
    case 'bounce':
      upsertSample(state.tracks.ball, [t, x, z, BALL_RADIUS_M]);
      break;
    case 'nearHit':
      upsertSample(state.tracks.ball, [t, x, z, h]);
      upsertTime(state.hits.near, t);
      break;
    case 'farHit':
      upsertSample(state.tracks.ball, [t, x, z, h]);
      upsertTime(state.hits.far, t);
      break;
    case 'ball':
      upsertSample(state.tracks.ball, [t, x, z, h]);
      break;
    default:
      undoLast(state);
      return { ok: false, error: `Unknown mode: ${editMode}` };
  }
  return { ok: true, kind: editMode, x, z, t };
}

export function buildRenderFrame(state) {
  const near = state.tracks.near.length ? sample(state.tracks.near, state.t, 0, false) : [...DEFAULT_SAMPLE.near];
  const far = state.tracks.far.length ? sample(state.tracks.far, state.t, 0, false) : [...DEFAULT_SAMPLE.far];
  const ball = state.tracks.ball.length
    ? sample(state.tracks.ball, state.t, state.spin, true)
    : [...DEFAULT_SAMPLE.ball];

  const activeFeet = state.side === 'near' ? near : far;
  const hasFeetTrack = state.tracks[state.side].length > 0;
  const headSample = sampleHeadTrack(state.headTracks[state.side], state.t);

  let headEstimate = null;
  if (state.camera && hasFeetTrack && headSample) {
    headEstimate = estimateHeadOffset(state.camera, [activeFeet[0], activeFeet[1]], [headSample.u, headSample.v]);
  }

  const head = headEstimate
    ? { dx: headEstimate.dx, dy: headEstimate.dy, yaw: headEstimate.yaw, pitch: headEstimate.pitch }
    : { ...ZERO_HEAD };

  return {
    payload: {
      near,
      far,
      ball,
      side: state.side,
      t: state.t,
      hits: state.hits,
      contacts: contactsFor(state.tracks, state.hits, (side, t) => {
        const mark = sampleHeadTrack(state.headTracks[side], t)
        if (!state.camera || !mark) return null
        return estimateHeadOffset(state.camera, sample(state.tracks[side], t), [mark.u, mark.v])
      }),
      head,
    },
    headEstimate,
    headSample,
    hasFeetTrack,
  };
}
