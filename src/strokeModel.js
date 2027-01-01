const JOINT_NAMES = ['rw', 'lw', 're', 'le', 'rs', 'ls'];
const N_JOINTS = JOINT_NAMES.length;
const N_COORDS = N_JOINTS * 2;
const MIN_DT_S = 1e-4;

const DEFAULT_HYPERPARAMS = {
  minObsConf: 0.2,
  protectConfLow: 0.45,
  cleanProtectConf: 0.65,
  protectConfHigh: 0.8,
  obsSigma: [0.007, 0.007, 0.01, 0.01, 0.008, 0.008],
  temporalLambda: 1.5e-3,
  shoulderSmoothLambda: 8.0e-5,
  windowInnerS: 0.42,
  windowOuterS: 0.52,
};

const DEFAULT_PHASE_BINS = [
  [-0.55, -0.25],
  [-0.25, -0.08],
  [-0.08, 0.08],
  [0.08, 0.25],
  [0.25, 0.55],
];

const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
const lerp = (a, b, t) => a + (b - a) * t;
const smoothstep = (e0, e1, x) => {
  const u = clamp((x - e0) / (e1 - e0), 0, 1);
  return u * u * (3 - 2 * u);
};

function parseJoint(raw) {
  if (Array.isArray(raw) && raw.length >= 3) {
    const r = Number(raw[0]);
    const h = Number(raw[1]);
    const c = Number(raw[2]);
    if (Number.isFinite(r) && Number.isFinite(h) && Number.isFinite(c) && c > 0) {
      return [r, h, clamp(c, 0, 1)];
    }
    return [0, 0, 0];
  }
  if (raw && typeof raw === 'object') {
    const r = Number(raw.right);
    const h = Number(raw.height);
    const c = Number(raw.confidence);
    if (Number.isFinite(r) && Number.isFinite(h) && Number.isFinite(c) && c > 0) {
      return [r, h, clamp(c, 0, 1)];
    }
  }
  return [0, 0, 0];
}

function cloneSamples(samples) {
  return samples.map((s) => {
    if (!s || typeof s !== 'object') return s;
    const out = { ...s };
    if (Number.isFinite(s.t)) out.t = Number(s.t);
    for (let j = 0; j < N_JOINTS; j++) {
      const name = JOINT_NAMES[j];
      out[name] = parseJoint(s[name]);
    }
    return out;
  });
}

function isValidModel(model) {
  return Boolean(
    model &&
      typeof model === 'object' &&
      Array.isArray(model.timeGrid) &&
      model.timeGrid.length >= 2 &&
      model.priors &&
      typeof model.priors === 'object' &&
      model.priors.global &&
      Array.isArray(model.priors.global.mean) &&
      Array.isArray(model.priors.global.spatialPrec)
  );
}

function normalizeContacts(contacts, side) {
  let raw = [];
  if (Array.isArray(contacts)) {
    raw = contacts;
  } else if (contacts && typeof contacts === 'object' && side && Array.isArray(contacts[side])) {
    raw = contacts[side];
  }
  const out = [];
  for (let i = 0; i < raw.length; i++) {
    const c = raw[i];
    if (!c || typeof c !== 'object' || !Number.isFinite(c.t)) continue;
    const hand = String(c.hand || '').toLowerCase() === 'backhand' ? 'backhand' : 'forehand';
    const kind = String(c.kind || 'ground').toLowerCase();
    const twoHanded =
      typeof c.twoHanded === 'boolean' ? c.twoHanded : hand === 'backhand' && (kind === 'ground' || kind === 'lob');
    out.push({ t: Number(c.t), hand, kind, twoHanded });
  }
  out.sort((a, b) => a.t - b.t);
  return out;
}

function selectPrior(model, contact) {
  const th = contact.twoHanded ? 1 : 0;
  const keys = [
    `${contact.kind}|${contact.hand}|${th}`,
    `${contact.kind}|${contact.hand}`,
    `${contact.hand}|${th}`,
    `${contact.hand}`,
    'global',
  ];
  for (let i = 0; i < keys.length; i++) {
    const p = model.priors[keys[i]];
    if (p) return p;
  }
  return model.priors.global;
}

// Symmetric pentadiagonal penalized smoothing spline (matches armTrack.js).
function solvePentadiagonalSpline(times, y, w, lam) {
  const n = times.length;
  if (n === 0) return new Float64Array(0);
  if (n === 1) return Float64Array.from(y);
  if (n === 2) {
    if (w[0] > 0 && w[1] > 0) return Float64Array.from(y);
    const v = w[0] > 0 ? y[0] : w[1] > 0 ? y[1] : 0;
    return new Float64Array([v, v]);
  }

  const d = new Float64Array(n);
  const u1 = new Float64Array(n - 1);
  const u2 = new Float64Array(n - 2);
  const rhs = new Float64Array(n);

  for (let i = 0; i < n; i++) {
    d[i] = w[i] + 1e-10;
    rhs[i] = w[i] * y[i];
  }

  for (let k = 1; k < n - 1; k++) {
    const h0 = Math.max(MIN_DT_S, times[k] - times[k - 1]);
    const h1 = Math.max(MIN_DT_S, times[k + 1] - times[k]);
    const mk = 0.5 * (h0 + h1);
    const ak = 1 / h0;
    const ck = 1 / h1;
    const bk = -(ak + ck);
    const alpha = lam / mk;

    d[k - 1] += alpha * ak * ak;
    d[k] += alpha * bk * bk;
    d[k + 1] += alpha * ck * ck;
    u1[k - 1] += alpha * ak * bk;
    u1[k] += alpha * bk * ck;
    u2[k - 1] += alpha * ak * ck;
  }

  const D = new Float64Array(n);
  const l1 = new Float64Array(n - 1);
  const l2 = new Float64Array(n - 2);

  for (let i = 0; i < n; i++) {
    let diag = d[i];
    if (i >= 1) diag -= l1[i - 1] * l1[i - 1] * D[i - 1];
    if (i >= 2) diag -= l2[i - 2] * l2[i - 2] * D[i - 2];
    D[i] = Math.max(1e-12, diag);
    if (i + 1 < n) {
      let off1 = u1[i];
      if (i >= 1) off1 -= l2[i - 1] * l1[i - 1] * D[i - 1];
      l1[i] = off1 / D[i];
    }
    if (i + 2 < n) {
      l2[i] = u2[i] / D[i];
    }
  }

  const z = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let val = rhs[i];
    if (i >= 1) val -= l1[i - 1] * z[i - 1];
    if (i >= 2) val -= l2[i - 2] * z[i - 2];
    z[i] = val;
  }

  const x = new Float64Array(n);
  for (let i = n - 1; i >= 0; i--) {
    let val = z[i] / D[i];
    if (i + 1 < n) val -= l1[i] * x[i + 1];
    if (i + 2 < n) val -= l2[i] * x[i + 2];
    x[i] = val;
  }
  return x;
}

function solveLinearSystem(A, b) {
  const m = b.length;
  const mat = Array.from({ length: m }, (_, i) => {
    const row = new Float64Array(m + 1);
    for (let j = 0; j < m; j++) row[j] = A[i][j];
    row[m] = b[i];
    return row;
  });

  for (let col = 0; col < m; col++) {
    let piv = col;
    let best = Math.abs(mat[col][col]);
    for (let r = col + 1; r < m; r++) {
      const v = Math.abs(mat[r][col]);
      if (v > best) {
        best = v;
        piv = r;
      }
    }
    if (piv !== col) {
      const tmp = mat[col];
      mat[col] = mat[piv];
      mat[piv] = tmp;
    }
    const diag = Math.abs(mat[col][col]) < 1e-12 ? (mat[col][col] >= 0 ? 1e-12 : -1e-12) : mat[col][col];
    for (let k = col; k <= m; k++) mat[col][k] /= diag;
    for (let r = 0; r < m; r++) {
      if (r === col) continue;
      const factor = mat[r][col];
      if (factor === 0) continue;
      for (let k = col; k <= m; k++) mat[r][k] -= factor * mat[col][k];
    }
  }

  const out = new Float64Array(m);
  for (let i = 0; i < m; i++) out[i] = mat[i][m];
  return out;
}

// Solve (P + diag(w)) * e = rhs AND extract diagonal of (P + diag(w))^-1 in one Gauss-Jordan pass.
function solvePrecisionAndDiagInv(P, w, rhs) {
  const aug = Array.from({ length: N_COORDS }, (_, i) => {
    const row = new Float64Array(2 * N_COORDS + 1);
    for (let j = 0; j < N_COORDS; j++) {
      row[j] = P[i][j];
    }
    row[i] += w[i];
    row[N_COORDS + i] = 1;
    row[2 * N_COORDS] = rhs[i];
    return row;
  });

  for (let col = 0; col < N_COORDS; col++) {
    let piv = col;
    let best = Math.abs(aug[col][col]);
    for (let r = col + 1; r < N_COORDS; r++) {
      const v = Math.abs(aug[r][col]);
      if (v > best) {
        best = v;
        piv = r;
      }
    }
    if (piv !== col) {
      const tmp = aug[col];
      aug[col] = aug[piv];
      aug[piv] = tmp;
    }
    const diag = Math.abs(aug[col][col]) < 1e-12 ? 1e-12 : aug[col][col];
    for (let k = col; k <= 2 * N_COORDS; k++) aug[col][k] /= diag;
    for (let r = 0; r < N_COORDS; r++) {
      if (r === col) continue;
      const factor = aug[r][col];
      if (factor === 0) continue;
      for (let k = col; k <= 2 * N_COORDS; k++) aug[r][k] -= factor * aug[col][k];
    }
  }

  const e = new Float64Array(N_COORDS);
  const diagVar = new Float64Array(N_COORDS);
  for (let i = 0; i < N_COORDS; i++) {
    e[i] = aug[i][2 * N_COORDS];
    diagVar[i] = Math.max(1e-5, aug[i][N_COORDS + i]);
  }
  return { e, diagVar };
}

function estimateShoulderMid(slice, minConf, smoothLambda) {
  const n = slice.length;
  const times = new Float64Array(n);
  let halfR = 0;
  let halfH = 0;
  let halfW = 0;

  for (let i = 0; i < n; i++) {
    times[i] = slice[i].t;
    const rs = slice[i].rs;
    const ls = slice[i].ls;
    if (rs[2] >= minConf && ls[2] >= minConf) {
      const w = Math.min(rs[2], ls[2]) ** 2;
      halfR += w * 0.5 * (rs[0] - ls[0]);
      halfH += w * 0.5 * (rs[1] - ls[1]);
      halfW += w;
    }
  }
  if (halfW > 0) {
    halfR /= halfW;
    halfH /= halfW;
  } else {
    halfR = 0.12;
    halfH = 0;
  }

  const rawR = new Float64Array(n);
  const rawH = new Float64Array(n);
  const wArr = new Float64Array(n);
  let totalW = 0;

  for (let i = 0; i < n; i++) {
    const rs = slice[i].rs;
    const ls = slice[i].ls;
    const cr = rs[2];
    const cl = ls[2];
    if (cr >= minConf && cl >= minConf) {
      rawR[i] = 0.5 * (rs[0] + ls[0]);
      rawH[i] = 0.5 * (rs[1] + ls[1]);
      wArr[i] = Math.min(cr, cl) ** 2;
    } else if (cr >= minConf) {
      rawR[i] = rs[0] - halfR;
      rawH[i] = rs[1] - halfH;
      wArr[i] = 0.25 * cr * cr;
    } else if (cl >= minConf) {
      rawR[i] = ls[0] + halfR;
      rawH[i] = ls[1] + halfH;
      wArr[i] = 0.25 * cl * cl;
    }
    totalW += wArr[i];
  }

  if (totalW <= 0) {
    return {
      r: new Float64Array(n),
      h: new Float64Array(n).fill(1.33),
    };
  }

  return {
    r: solvePentadiagonalSpline(times, rawR, wArr, smoothLambda),
    h: solvePentadiagonalSpline(times, rawH, wArr, smoothLambda),
  };
}

function interpGrid2D(gridTable, dts, timeGrid) {
  const n = dts.length;
  const t0 = timeGrid[0];
  const step = timeGrid[1] - timeGrid[0];
  const maxIdx = timeGrid.length - 1;
  const out = new Float64Array(n * N_COORDS);

  for (let i = 0; i < n; i++) {
    const pos = clamp((dts[i] - t0) / step, 0, maxIdx);
    const lo = Math.min(Math.floor(pos), maxIdx - 1);
    const u = pos - lo;
    const row0 = gridTable[lo];
    const row1 = gridTable[lo + 1];
    const base = i * N_COORDS;
    for (let c = 0; c < N_COORDS; c++) {
      out[base + c] = row0[c] * (1 - u) + row1[c] * u;
    }
  }
  return out;
}

function phaseBinIndex(dt, phaseBins) {
  for (let b = 0; b < phaseBins.length; b++) {
    if (dt >= phaseBins[b][0] && dt <= phaseBins[b][1]) return b;
  }
  return dt < phaseBins[0][0] ? 0 : phaseBins.length - 1;
}

function interpSpatialPrec(spatialPrec, dt, phaseBins) {
  const kMax = Math.min(spatialPrec.length, phaseBins.length);
  if (kMax <= 1) return spatialPrec[0];
  if (dt <= 0.5 * (phaseBins[0][0] + phaseBins[0][1])) return spatialPrec[0];
  const lastC = 0.5 * (phaseBins[kMax - 1][0] + phaseBins[kMax - 1][1]);
  if (dt >= lastC) return spatialPrec[kMax - 1];
  for (let b = 0; b < kMax - 1; b++) {
    const c0 = 0.5 * (phaseBins[b][0] + phaseBins[b][1]);
    const c1 = 0.5 * (phaseBins[b + 1][0] + phaseBins[b + 1][1]);
    if (dt >= c0 && dt <= c1) {
      const u = (dt - c0) / Math.max(1e-6, c1 - c0);
      const P0 = spatialPrec[b];
      const P1 = spatialPrec[b + 1];
      const out = new Array(N_COORDS);
      for (let r = 0; r < N_COORDS; r++) {
        const row = new Float64Array(N_COORDS);
        for (let c = 0; c < N_COORDS; c++) {
          row[c] = P0[r][c] * (1 - u) + P1[r][c] * u;
        }
        out[r] = row;
      }
      return out;
    }
  }
  return spatialPrec[kMax - 1];
}

function completeWindow(slice, contact, model) {
  const hp = { ...DEFAULT_HYPERPARAMS, ...(model.hyperparams || {}) };
  const phaseBins = Array.isArray(model.phaseBins) && model.phaseBins.length ? model.phaseBins : DEFAULT_PHASE_BINS;
  const timeGrid = model.timeGrid;
  const gridStep = Math.max(MIN_DT_S, timeGrid[1] - timeGrid[0]);
  const n = slice.length;

  const times = new Float64Array(n);
  const dts = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    times[i] = slice[i].t;
    dts[i] = slice[i].t - contact.t;
  }

  const dtSpan = new Float64Array(n).fill(gridStep);
  if (n >= 2) {
    dtSpan[0] = Math.max(MIN_DT_S, times[1] - times[0]);
    dtSpan[n - 1] = Math.max(MIN_DT_S, times[n - 1] - times[n - 2]);
    for (let i = 1; i < n - 1; i++) {
      dtSpan[i] = Math.max(MIN_DT_S, 0.5 * (times[i + 1] - times[i - 1]));
    }
  }

  const shMid = estimateShoulderMid(slice, hp.minObsConf, hp.shoulderSmoothLambda);
  const rawPos = new Float64Array(n * N_COORDS);
  const rawConf = new Float64Array(n * N_JOINTS);
  const trust = new Float64Array(n * N_JOINTS);
  const outlierScore = new Float64Array(n * N_JOINTS);

  for (let i = 0; i < n; i++) {
    const item = slice[i];
    const shR = shMid.r[i];
    const shH = shMid.h[i];
    for (let j = 0; j < N_JOINTS; j++) {
      const [r, h, c] = item[JOINT_NAMES[j]];
      rawPos[i * N_COORDS + 2 * j] = r - shR;
      rawPos[i * N_COORDS + 2 * j + 1] = h - shH;
      rawConf[i * N_JOINTS + j] = c;
      trust[i * N_JOINTS + j] = c > hp.minObsConf ? Math.pow(smoothstep(hp.minObsConf, hp.protectConfHigh, c), 1.5) : 0;
    }

    // Attenuate non-high-confidence wrist glitches that violate reach limits.
    const pairs = [
      [0, 4, 2],
      [1, 5, 3],
    ];
    for (let p = 0; p < pairs.length; p++) {
      const [wr, sh, el] = pairs[p];
      const cw = rawConf[i * N_JOINTS + wr];
      if (cw > hp.minObsConf && cw < hp.protectConfHigh && rawConf[i * N_JOINTS + sh] >= 0.4) {
        const dSh = Math.hypot(
          rawPos[i * N_COORDS + 2 * wr] - rawPos[i * N_COORDS + 2 * sh],
          rawPos[i * N_COORDS + 2 * wr + 1] - rawPos[i * N_COORDS + 2 * sh + 1]
        );
        if (dSh > 0.85) {
          outlierScore[i * N_JOINTS + wr] = Math.max(outlierScore[i * N_JOINTS + wr], 0.95);
          trust[i * N_JOINTS + wr] *= 0.05;
        } else if (rawConf[i * N_JOINTS + el] >= 0.4) {
          const dEl = Math.hypot(
            rawPos[i * N_COORDS + 2 * wr] - rawPos[i * N_COORDS + 2 * el],
            rawPos[i * N_COORDS + 2 * wr + 1] - rawPos[i * N_COORDS + 2 * el + 1]
          );
          if (dEl > 0.5) {
            outlierScore[i * N_JOINTS + wr] = Math.max(outlierScore[i * N_JOINTS + wr], 0.95);
            trust[i * N_JOINTS + wr] *= 0.05;
          }
        }
      }
    }
  }

  const prior = selectPrior(model, contact);
  const meanSeq = interpGrid2D(prior.mean, dts, timeGrid);

  // Downweight temporal-jump outliers below protectConfHigh against stronger neighbor residuals.
  if (n >= 3) {
    for (let j = 0; j < N_JOINTS; j++) {
      for (let i = 0; i < n; i++) {
        const c = rawConf[i * N_JOINTS + j];
        if (c <= hp.minObsConf || c >= hp.protectConfHigh) continue;
        const anchorMin = Math.max(0.6, c);
        let li = -1;
        for (let k = i - 1; k >= 0; k--) {
          if (rawConf[k * N_JOINTS + j] >= anchorMin && times[i] - times[k] <= 0.28) {
            li = k;
            break;
          }
        }
        let ri = -1;
        for (let k = i + 1; k < n; k++) {
          if (rawConf[k * N_JOINTS + j] >= anchorMin && times[k] - times[i] <= 0.28) {
            ri = k;
            break;
          }
        }
        if (li >= 0 && ri >= 0) {
          const u = (times[i] - times[li]) / Math.max(1e-6, times[ri] - times[li]);
          const liR = rawPos[li * N_COORDS + 2 * j] - meanSeq[li * N_COORDS + 2 * j];
          const liH = rawPos[li * N_COORDS + 2 * j + 1] - meanSeq[li * N_COORDS + 2 * j + 1];
          const riR = rawPos[ri * N_COORDS + 2 * j] - meanSeq[ri * N_COORDS + 2 * j];
          const riH = rawPos[ri * N_COORDS + 2 * j + 1] - meanSeq[ri * N_COORDS + 2 * j + 1];
          const predR = meanSeq[i * N_COORDS + 2 * j] + lerp(liR, riR, u);
          const predH = meanSeq[i * N_COORDS + 2 * j + 1] + lerp(liH, riH, u);
          const dtGap = times[ri] - times[li];
          const tol = (0.09 + 1.05 * dtGap) * (0.8 + 0.45 * smoothstep(0.3, hp.protectConfHigh, c));
          const dev = Math.hypot(
            rawPos[i * N_COORDS + 2 * j] - predR,
            rawPos[i * N_COORDS + 2 * j + 1] - predH
          );
          if (dev > tol) {
            const s = smoothstep(tol, tol * 1.8, dev);
            outlierScore[i * N_JOINTS + j] = Math.max(outlierScore[i * N_JOINTS + j], s);
            trust[i * N_JOINTS + j] *= 1 - 0.95 * s;
          }
        }
      }
    }
  }

  const trajPrior = Float64Array.from(meanSeq);

  const obsW = new Float64Array(n * N_COORDS);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < N_JOINTS; j++) {
      const tr = trust[i * N_JOINTS + j];
      const sig = hp.obsSigma[j] ?? 0.02;
      const wVal = (tr * tr) / (sig * sig);
      obsW[i * N_COORDS + 2 * j] = wVal;
      obsW[i * N_COORDS + 2 * j + 1] = wVal;
    }
  }

  // Step 1: Global trajectory PCA MAP projection (continuous-time weighted)
  const modes = Array.isArray(prior.pcaModes) ? prior.pcaModes : [];
  const pcaVar = Array.isArray(prior.pcaVar) ? prior.pcaVar : [];
  const M = Math.min(modes.length, pcaVar.length);
  if (M > 0) {
    const USeq = new Array(M);
    for (let m = 0; m < M; m++) {
      USeq[m] = interpGrid2D(modes[m], dts, timeGrid);
    }
    const A = Array.from({ length: M }, () => new Float64Array(M));
    const b = new Float64Array(M);
    for (let m = 0; m < M; m++) {
      A[m][m] = 1 / Math.max(1e-4, pcaVar[m]);
    }
    for (let i = 0; i < n; i++) {
      const dtScale = dtSpan[i] / gridStep;
      const base = i * N_COORDS;
      for (let c = 0; c < N_COORDS; c++) {
        const idx = base + c;
        const w = obsW[idx] * dtScale;
        if (w <= 0) continue;
        const res = rawPos[idx] - meanSeq[idx];
        for (let m1 = 0; m1 < M; m1++) {
          const u1 = USeq[m1][idx];
          b[m1] += w * u1 * res;
          for (let m2 = m1; m2 < M; m2++) {
            A[m1][m2] += w * u1 * USeq[m2][idx];
          }
        }
      }
    }
    for (let m1 = 0; m1 < M; m1++) {
      for (let m2 = 0; m2 < m1; m2++) {
        A[m1][m2] = A[m2][m1];
      }
    }
    const z = solveLinearSystem(A, b);
    for (let m = 0; m < M; m++) {
      const maxZ = 3 * Math.sqrt(Math.max(1e-4, pcaVar[m]));
      z[m] = clamp(z[m], -maxZ, maxZ);
    }
    const totalLen = n * N_COORDS;
    for (let idx = 0; idx < totalLen; idx++) {
      let delta = 0;
      for (let m = 0; m < M; m++) delta += USeq[m][idx] * z[m];
      trajPrior[idx] += delta;
    }
  }

  // Step 2: Frame-by-frame cross-joint spatial Gaussian MAP on residual
  const eSpatial = Array.from({ length: N_COORDS }, () => new Float64Array(n));
  const wtTemporal = Array.from({ length: N_COORDS }, () => new Float64Array(n));
  const varPost = new Float64Array(n * N_COORDS);
  const wi = new Float64Array(N_COORDS);
  const rhs = new Float64Array(N_COORDS);

  for (let i = 0; i < n; i++) {
    const P = interpSpatialPrec(prior.spatialPrec, dts[i], phaseBins);
    const base = i * N_COORDS;
    for (let c = 0; c < N_COORDS; c++) {
      wi[c] = obsW[base + c];
      rhs[c] = wi[c] * (rawPos[base + c] - trajPrior[base + c]);
    }
    const { e, diagVar } = solvePrecisionAndDiagInv(P, wi, rhs);
    for (let c = 0; c < N_COORDS; c++) {
      eSpatial[c][i] = e[c];
      wtTemporal[c][i] = dtSpan[i] / diagVar[c];
      varPost[base + c] = diagVar[c];
    }
  }

  // Step 3: Temporal residual spline bridging anchors and cross-joint predictions
  const posOut = new Float64Array(n * N_COORDS);
  const confOut = new Float64Array(n * N_JOINTS);

  for (let c = 0; c < N_COORDS; c++) {
    const eSmooth = solvePentadiagonalSpline(times, eSpatial[c], wtTemporal[c], hp.temporalLambda);
    const isHeight = c & 1;
    for (let i = 0; i < n; i++) {
      const sh = isHeight ? shMid.h[i] : shMid.r[i];
      posOut[i * N_COORDS + c] = trajPrior[i * N_COORDS + c] + eSmooth[i] + sh;
    }
  }

  for (let i = 0; i < n; i++) {
    for (let j = 0; j < N_JOINTS; j++) {
      const vR = varPost[i * N_COORDS + 2 * j];
      const vH = varPost[i * N_COORDS + 2 * j + 1];
      const sigmaXY = Math.sqrt(0.5 * (vR + vH));
      let minDt = 0.5;
      for (let k = 0; k < n; k++) {
        if (rawConf[k * N_JOINTS + j] >= 0.55 && outlierScore[k * N_JOINTS + j] < 0.5) {
          const d = Math.abs(times[k] - times[i]);
          if (d < minDt) minDt = d;
        }
      }
      confOut[i * N_JOINTS + j] = clamp(
        0.76 * Math.exp(-sigmaXY / 0.22) * Math.exp(-minDt / 0.22),
        0.2,
        0.78
      );
    }
  }

  return { pos: posOut, conf: confOut, anom: outlierScore };
}

function interpIndexedJoint(indexed, targetT, jname, minConf) {
  const m = indexed.length;
  if (m === 0) return null;
  let lo = 0;
  let hi = m - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (indexed[mid].sample.t < targetT) lo = mid + 1;
    else hi = mid;
  }
  const idx = lo;
  if (Math.abs(indexed[idx].sample.t - targetT) <= 0.015) {
    const v = indexed[idx].sample[jname];
    return v[2] >= minConf ? v : null;
  }
  if (idx === 0) return null;
  const a = indexed[idx - 1].sample;
  const b = indexed[idx].sample;
  if (b.t - a.t > 0.09) return null;
  const va = a[jname];
  const vb = b[jname];
  if (va[2] < minConf || vb[2] < minConf) return null;
  const u = (targetT - a.t) / (b.t - a.t);
  return [lerp(va[0], vb[0], u), lerp(va[1], vb[1], u), Math.min(va[2], vb[2])];
}

function shoulderMidAt(indexed, targetT, minConf = 0.35) {
  const rs = interpIndexedJoint(indexed, targetT, 'rs', minConf);
  const ls = interpIndexedJoint(indexed, targetT, 'ls', minConf);
  if (rs && ls) return [0.5 * (rs[0] + ls[0]), 0.5 * (rs[1] + ls[1])];
  if (rs) return [rs[0] - 0.12, rs[1]];
  if (ls) return [ls[0] + 0.12, ls[1]];
  return null;
}

function scorePeerStroke(indexed, contact, peer, gapLoT, gapHiT) {
  let sqSum = 0;
  let wSum = 0;
  for (let dt = -0.44; dt <= 0.441; dt += 0.04) {
    const tC = contact.t + dt;
    const tP = peer.t + dt;
    const shC = shoulderMidAt(indexed, tC);
    const shP = shoulderMidAt(indexed, tP);
    if (!shC || !shP) continue;
    const inGap = tC >= gapLoT && tC <= gapHiT;
    const joints = inGap ? ['re', 'le'] : ['rw', 'lw', 're', 'le'];
    for (let j = 0; j < joints.length; j++) {
      const jn = joints[j];
      const vC = interpIndexedJoint(indexed, tC, jn, 0.5);
      const vP = interpIndexedJoint(indexed, tP, jn, 0.5);
      if (!vC || !vP) continue;
      const dr = vC[0] - shC[0] - (vP[0] - shP[0]);
      const dh = vC[1] - shC[1] - (vP[1] - shP[1]);
      sqSum += dr * dr + dh * dh;
      wSum += 1;
    }
  }
  if (wSum < 4) return 0;
  return Math.exp(-(sqSum / wSum) / 0.03);
}

function findAnchorPair(indexed, k, baseT, maxLeftS, maxRightS, isAnchor) {
  let li = -1;
  for (let i = k - 1; i >= 0 && baseT - indexed[i].sample.t <= maxLeftS; i--) {
    if (isAnchor(i)) { li = i; break; }
  }
  let ri = -1;
  for (let i = k + 1; i < indexed.length && indexed[i].sample.t - baseT <= maxRightS; i++) {
    if (isAnchor(i)) { ri = i; break; }
  }
  return [li, ri];
}

function computePeerCurvature(scoredPeers, dtL, dtK, dtR, u, relAt) {
  let pLr = 0, pLh = 0, pLw = 0;
  let pKr = 0, pKh = 0, pKw = 0;
  let pRr = 0, pRh = 0, pRw = 0;
  for (let sp = 0; sp < scoredPeers.length; sp++) {
    const [peer, pw] = scoredPeers[sp];
    const vL = relAt(peer.t + dtL);
    if (vL) { pLr += pw * vL[0]; pLh += pw * vL[1]; pLw += pw; }
    const vK = relAt(peer.t + dtK);
    if (vK) { pKr += pw * vK[0]; pKh += pw * vK[1]; pKw += pw; }
    const vR = relAt(peer.t + dtR);
    if (vR) { pRr += pw * vR[0]; pRh += pw * vR[1]; pRw += pw; }
  }
  const minPw = Math.min(pLw, pKw, pRw);
  if (minPw <= 0.1) return null;
  const qualScale = minPw / (minPw + 0.25);
  return [
    qualScale * (pKr / pKw - lerp(pLr / pLw, pRr / pRw, u)),
    qualScale * (pKh / pKw - lerp(pLh / pLw, pRh / pRw, u)),
  ];
}

function blendWindowSample(rawTriple, slot, accR, accH, accConf, accAnom, accW, hp, cleanHigh) {
  const [rr, rh, rc] = rawTriple;
  const wSum = accW[slot];
  if (wSum <= 0 || rc >= hp.protectConfHigh) return [rr, rh, rc, 0];
  const normW = Math.min(1, wSum);
  const predR = accR[slot] / wSum;
  const predH = accH[slot] / wSum;
  const predC = accConf[slot] / wSum;
  const anom = accAnom[slot] / wSum;
  if (rc <= hp.minObsConf) {
    return [predR, predH, clamp(Math.max(rc, predC * normW), 0, 1), anom];
  }
  const protect = smoothstep(hp.protectConfLow, cleanHigh, rc) * (1 - anom);
  const effW = normW * (1 - protect);
  return [
    lerp(rr, predR, effW),
    lerp(rh, predH, effW),
    clamp(lerp(rc, Math.max(rc, predC), effW), 0, 1),
    anom,
  ];
}

/**
 * Apply a learned stroke motion completion model to one player side's arm samples
 * using contacts from contactsFor(). Returns a new array suitable for prepareArmTrack().
 * When model is absent or invalid, returns a new unmutated copy of samples.
 */
export function applyStrokeModel(samples, contacts, model, side) {
  if (!Array.isArray(samples) || samples.length === 0) return [];
  if (!isValidModel(model)) return cloneSamples(samples);

  const normContacts = normalizeContacts(contacts, side);
  if (normContacts.length === 0) return cloneSamples(samples);

  const hp = { ...DEFAULT_HYPERPARAMS, ...(model.hyperparams || {}) };
  const outerS = hp.windowOuterS ?? 0.52;
  const innerS = hp.windowInnerS ?? 0.42;
  const cleanHigh = hp.cleanProtectConf ?? hp.protectConfHigh;

  const cloned = cloneSamples(samples);
  const indexed = [];
  for (let i = 0; i < cloned.length; i++) {
    const s = cloned[i];
    if (s && typeof s === 'object' && Number.isFinite(s.t)) {
      indexed.push({ origIdx: i, sample: s });
    }
  }
  if (indexed.length === 0) return cloned;

  indexed.sort((a, b) => a.sample.t - b.sample.t);
  const m = indexed.length;
  const accR = new Float64Array(m * N_JOINTS);
  const accH = new Float64Array(m * N_JOINTS);
  const accConf = new Float64Array(m * N_JOINTS);
  const accAnom = new Float64Array(m * N_JOINTS);
  const accW = new Float64Array(m * N_JOINTS);

  for (let ci = 0; ci < normContacts.length; ci++) {
    const contact = normContacts[ci];
    if (model.enabledKinds && !model.enabledKinds.includes(contact.kind)) continue;
    const tMin = contact.t - outerS;
    const tMax = contact.t + outerS;

    // Locate slice indices overlapping [tMin, tMax]
    let lo = 0;
    let hi = m;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (indexed[mid].sample.t < tMin) lo = mid + 1;
      else hi = mid;
    }
    const startIdx = lo;
    let endIdx = startIdx;
    while (endIdx < m && indexed[endIdx].sample.t <= tMax) endIdx++;
    if (endIdx <= startIdx) continue;

    const slice = new Array(endIdx - startIdx);
    for (let k = startIdx; k < endIdx; k++) {
      slice[k - startIdx] = indexed[k].sample;
    }

    const { pos, conf, anom } = completeWindow(slice, contact, model);
    for (let k = startIdx; k < endIdx; k++) {
      const local = k - startIdx;
      const wWin = 1 - smoothstep(innerS, outerS, Math.abs(slice[local].t - contact.t));
      if (wWin <= 0) continue;
      for (let j = 0; j < N_JOINTS; j++) {
        const slot = k * N_JOINTS + j;
        const lslot = local * N_JOINTS + j;
        accR[slot] += wWin * pos[local * N_COORDS + 2 * j];
        accH[slot] += wWin * pos[local * N_COORDS + 2 * j + 1];
        accConf[slot] += wWin * conf[lslot];
        accAnom[slot] += wWin * anom[lslot];
        accW[slot] += wWin;
      }
    }
  }

  const findNearestEnabledContact = (t) => {
    let best = null;
    let bestIdx = -1;
    let bestDist = Infinity;
    for (let ci = 0; ci < normContacts.length; ci++) {
      const nc = normContacts[ci];
      if (model.enabledKinds && !model.enabledKinds.includes(nc.kind)) continue;
      const d = Math.abs(t - nc.t);
      if (d < bestDist) {
        bestDist = d;
        best = nc;
        bestIdx = ci;
      }
    }
    return best ? { contact: best, idx: bestIdx } : null;
  };

  const peerScoreCache = new Map();
  const getScoredPeers = (nearestC, nearestCi, loT, hiT) => {
    const cacheKey = `${nearestCi}|${loT.toFixed(3)}|${hiT.toFixed(3)}`;
    let scoredPeers = peerScoreCache.get(cacheKey);
    if (!scoredPeers) {
      scoredPeers = [];
      for (let ci = 0; ci < normContacts.length; ci++) {
        const peer = normContacts[ci];
        if (
          peer === nearestC ||
          peer.kind !== nearestC.kind ||
          peer.hand !== nearestC.hand ||
          peer.twoHanded !== nearestC.twoHanded ||
          Math.abs(peer.t - nearestC.t) < 0.8
        ) continue;
        const pw = scorePeerStroke(indexed, nearestC, peer, loT, hiT);
        if (pw >= 1e-3) scoredPeers.push([peer, pw]);
      }
      peerScoreCache.set(cacheKey, scoredPeers);
    }
    return scoredPeers;
  };

  // Compute completed elbow positions first (and bridge missing elbows via shoulder-relative + peer kinematics).
  const completedEl = [new Array(m), new Array(m)];
  for (let el = 0; el < 2; el++) {
    const j = el + 2;
    const jname = JOINT_NAMES[j];
    for (let k = 0; k < m; k++) {
      completedEl[el][k] = blendWindowSample(
        indexed[k].sample[jname],
        k * N_JOINTS + j,
        accR,
        accH,
        accConf,
        accAnom,
        accW,
        hp,
        cleanHigh
      );
    }

    // Bridge hidden/outlier elbows using shoulder-relative anchors on both sides + peer elbow curvature.
    const isElAnchor = (idx) => {
      const s = indexed[idx].sample;
      const eAnom = accW[idx * N_JOINTS + j] > 0 ? accAnom[idx * N_JOINTS + j] / accW[idx * N_JOINTS + j] : 0;
      return s[jname][2] >= 0.45 && eAnom < 0.5 && shoulderMidAt(indexed, s.t, 0.35) !== null;
    };
    const relElAt = (t) => {
      const e = interpIndexedJoint(indexed, t, jname, 0.5);
      const sh = shoulderMidAt(indexed, t, 0.35);
      return e && sh ? [e[0] - sh[0], e[1] - sh[1]] : null;
    };
    for (let k = 0; k < m; k++) {
      const slot = k * N_JOINTS + j;
      const wSum = accW[slot];
      if (wSum <= 0) continue;
      const base = indexed[k].sample;
      const rc = base[jname][2];
      const anom = accAnom[slot] / wSum;
      if (rc > hp.minObsConf && anom < 0.5) continue;
      const shK = shoulderMidAt(indexed, base.t, 0.35);
      if (!shK) continue;

      const [li, ri] = findAnchorPair(indexed, k, base.t, 0.85, 0.85, isElAnchor);
      if (li < 0 || ri < 0) continue;

      const sL = indexed[li].sample;
      const sR = indexed[ri].sample;
      const gapS = sR.t - sL.t;
      if (gapS <= 1e-6 || gapS > 1.0) continue;
      const shL = shoulderMidAt(indexed, sL.t, 0.35);
      const shR = shoulderMidAt(indexed, sR.t, 0.35);
      const u = (base.t - sL.t) / gapS;

      let predElR = shK[0] + lerp(sL[jname][0] - shL[0], sR[jname][0] - shR[0], u);
      let predElH = shK[1] + lerp(sL[jname][1] - shL[1], sR[jname][1] - shR[1], u);

      const nearest = findNearestEnabledContact(base.t);
      if (nearest) {
        const scoredPeers = getScoredPeers(nearest.contact, nearest.idx, sL.t + 0.01, sR.t - 0.01);
        const curv = computePeerCurvature(
          scoredPeers,
          sL.t - nearest.contact.t,
          base.t - nearest.contact.t,
          sR.t - nearest.contact.t,
          u,
          relElAt
        );
        if (curv) {
          predElR += curv[0];
          predElH += curv[1];
        }
      }

      const bridgeW = 1 - smoothstep(0.35, 0.95, gapS);
      const minDt = Math.min(base.t - sL.t, sR.t - base.t);
      const bridgeC = clamp(0.75 * Math.exp(-minDt / 1.4), 0.45, 0.75);
      const cur = completedEl[el][k];
      const nextR = lerp(cur[0], predElR, bridgeW);
      const nextH = lerp(cur[1], predElH, bridgeW);
      const nextC = lerp(cur[2], Math.max(cur[2], bridgeC), bridgeW);
      completedEl[el][k] = [nextR, nextH, nextC, cur[3]];
      accR[slot] = wSum * nextR;
      accH[slot] = wSum * nextH;
      accConf[slot] = wSum * nextC;
    }
  }

  // Rally-wide forearm bridge for gaps within enabled contact windows (searches across slice boundaries).
  for (let wr = 0; wr < 2; wr++) {
    const wName = JOINT_NAMES[wr];
    const eName = JOINT_NAMES[wr + 2];
    const elArr = completedEl[wr];
    const isAnchor = (idx, minWConf) => {
      const s = indexed[idx].sample;
      const wAnom = accW[idx * N_JOINTS + wr] > 0 ? accAnom[idx * N_JOINTS + wr] / accW[idx * N_JOINTS + wr] : 0;
      const e = elArr[idx];
      return (
        s[wName][2] >= minWConf &&
        wAnom < 0.5 &&
        e[2] >= 0.35 &&
        e[3] < 0.5 &&
        Math.hypot(s[wName][0] - e[0], s[wName][1] - e[1]) <= 0.5
      );
    };
    const relForearmAt = (t) => {
      const w = interpIndexedJoint(indexed, t, wName, 0.55);
      const e = interpIndexedJoint(indexed, t, eName, 0.45);
      return w && e ? [w[0] - e[0], w[1] - e[1]] : null;
    };

    for (let k = 0; k < m; k++) {
      const slot = k * N_JOINTS + wr;
      const wSum = accW[slot];
      if (wSum <= 0) continue;
      const base = indexed[k].sample;
      const rc = base[wName][2];
      const anom = accAnom[slot] / wSum;
      if (rc > hp.minObsConf && anom < 0.5) continue;
      const elK = elArr[k];
      if (elK[2] < 0.25) continue;

      let [li, ri] = findAnchorPair(indexed, k, base.t, 0.9, 0.9, (i) => isAnchor(i, 0.5));
      if (li < 0) [li] = findAnchorPair(indexed, k, base.t, 0.6, 0, (i) => isAnchor(i, 0.35));
      if (ri < 0) [, ri] = findAnchorPair(indexed, k, base.t, 0, 0.6, (i) => isAnchor(i, 0.35));
      if (li < 0 || ri < 0) continue;

      const sL = indexed[li].sample;
      const sR = indexed[ri].sample;
      const elL = elArr[li];
      const elR = elArr[ri];
      const gapS = sR.t - sL.t;
      if (gapS <= 1e-6 || gapS > 1.2) continue;

      const u = (base.t - sL.t) / gapS;
      const fLr = sL[wName][0] - elL[0];
      const fLh = sL[wName][1] - elL[1];
      const fRr = sR[wName][0] - elR[0];
      const fRh = sR[wName][1] - elR[1];
      let predElR = elK[0] + lerp(fLr, fRr, u);
      let predElH = elK[1] + lerp(fLh, fRh, u);

      // On longer gaps or strong peer matches, use matched strokes of the same player to restore swing curvature.
      const gapAlpha = smoothstep(0.18, 0.48, gapS);
      if (gapAlpha > 0) {
        const nearest = findNearestEnabledContact(base.t);
        if (nearest) {
          const scoredPeers = getScoredPeers(nearest.contact, nearest.idx, sL.t + 0.01, sR.t - 0.01);
          const curv = computePeerCurvature(
            scoredPeers,
            sL.t - nearest.contact.t,
            base.t - nearest.contact.t,
            sR.t - nearest.contact.t,
            u,
            relForearmAt
          );
          if (curv) {
            predElR += gapAlpha * curv[0];
            predElH += gapAlpha * curv[1];
          }
        }
      }

      const elQual = smoothstep(0.25, 0.6, elK[2]);
      const bridgeW = (1 - smoothstep(0.45, 1.2, gapS)) * elQual;
      const minDt = Math.min(base.t - sL.t, sR.t - base.t);
      const bridgeC = clamp(0.79 * Math.exp(-minDt / 1.6), 0.55, 0.79);

      const curR = accR[slot] / wSum;
      const curH = accH[slot] / wSum;
      const curC = accConf[slot] / wSum;
      accR[slot] = wSum * lerp(curR, predElR, bridgeW);
      accH[slot] = wSum * lerp(curH, predElH, bridgeW);
      accConf[slot] = wSum * lerp(curC, Math.max(curC, bridgeC), bridgeW);
    }
  }

  for (let k = 0; k < m; k++) {
    const base = indexed[k].sample;
    const outSample = { t: base.t };
    for (let j = 0; j < N_JOINTS; j++) {
      const jname = JOINT_NAMES[j];
      const blended = blendWindowSample(base[jname], k * N_JOINTS + j, accR, accH, accConf, accAnom, accW, hp, cleanHigh);
      outSample[jname] = [blended[0], blended[1], blended[2]];
    }
    cloned[indexed[k].origIdx] = outSample;
  }

  return cloned;
}
