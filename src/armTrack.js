const JOINT_NAMES = ['rw', 'lw', 're', 'le', 'rs', 'ls'];

// Per-joint spline regularization (s^4) and IRLS outlier thresholds (m).
// Higher lambda corresponds to a lower cutoff frequency; swing proximity relaxes lambda to preserve whip peaks.
const JOINT_PROFILES = {
  rw: { lambdaIdle: 8.0e-6, lambdaSwing: 1.0e-7, tauIdle: 0.08, tauSwing: 0.24 },
  lw: { lambdaIdle: 8.0e-6, lambdaSwing: 1.0e-7, tauIdle: 0.08, tauSwing: 0.24 },
  re: { lambdaIdle: 1.4e-5, lambdaSwing: 3.0e-7, tauIdle: 0.06, tauSwing: 0.16 },
  le: { lambdaIdle: 1.4e-5, lambdaSwing: 3.0e-7, tauIdle: 0.06, tauSwing: 0.16 },
  rs: { lambdaIdle: 3.0e-5, lambdaSwing: 1.2e-6, tauIdle: 0.045, tauSwing: 0.1 },
  ls: { lambdaIdle: 3.0e-5, lambdaSwing: 1.2e-6, tauIdle: 0.045, tauSwing: 0.1 },
};

const CONF_DECAY_TAU_S = 0.22;
const CONF_SUPPORT_RADIUS_S = 0.65;
const MIN_DT_S = 1e-4;

const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
const lerp = (a, b, t) => a + (b - a) * t;
const smoothstep = (e0, e1, x) => {
  const u = clamp((x - e0) / (e1 - e0), 0, 1);
  return u * u * (3 - 2 * u);
};

function parseJointTriple(raw) {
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

function normalizeAndSortSamples(samples) {
  if (!Array.isArray(samples) || samples.length === 0) return [];
  const parsed = [];
  for (let i = 0; i < samples.length; i++) {
    const s = samples[i];
    if (!s || typeof s !== 'object' || !Number.isFinite(s.t)) continue;
    const item = { t: Number(s.t) };
    for (let j = 0; j < JOINT_NAMES.length; j++) {
      const name = JOINT_NAMES[j];
      item[name] = parseJointTriple(s[name]);
    }
    parsed.push(item);
  }
  if (parsed.length <= 1) return parsed;

  parsed.sort((a, b) => a.t - b.t);
  // Collapse near-duplicate timestamps so every interval dt > MIN_DT_S.
  const deduped = [parsed[0]];
  for (let i = 1; i < parsed.length; i++) {
    const cur = parsed[i];
    const prev = deduped[deduped.length - 1];
    if (cur.t - prev.t < MIN_DT_S) {
      for (let j = 0; j < JOINT_NAMES.length; j++) {
        const name = JOINT_NAMES[j];
        const cp = prev[name][2];
        const cc = cur[name][2];
        if (cc > cp) prev[name] = cur[name];
      }
    } else {
      deduped.push(cur);
    }
  }
  return deduped;
}

function normalizeContactTimes(contacts) {
  if (!Array.isArray(contacts) || contacts.length === 0) return [];
  const times = [];
  for (let i = 0; i < contacts.length; i++) {
    const c = contacts[i];
    const t = typeof c === 'number' ? c : c && typeof c === 'object' ? Number(c.t) : NaN;
    if (Number.isFinite(t)) times.push(t);
  }
  times.sort((a, b) => a - b);
  return times;
}

function computeContactSwingWeights(times, contactTimes) {
  const n = times.length;
  const weights = new Float64Array(n);
  if (contactTimes.length === 0) return weights;
  let ci = 0;
  for (let i = 0; i < n; i++) {
    const t = times[i];
    while (ci + 1 < contactTimes.length && Math.abs(contactTimes[ci + 1] - t) <= Math.abs(contactTimes[ci] - t)) {
      ci++;
    }
    const dt = t - contactTimes[ci];
    // Protect fast drive/follow [-0.28, +0.34]s while fading smoothly out to [-0.45, +0.52]s.
    const w = dt <= 0 ? 1 - smoothstep(0.12, 0.45, -dt) : 1 - smoothstep(0.14, 0.52, dt);
    weights[i] = w;
  }
  return weights;
}

function computeCoherentMotionBoost(times, rx, hy, conf, baseSwing) {
  const n = times.length;
  const out = new Float64Array(baseSwing);
  if (n < 3) return out;
  for (let i = 1; i < n - 1; i++) {
    if (conf[i - 1] < 0.4 || conf[i] < 0.4 || conf[i + 1] < 0.4) continue;
    const dt0 = times[i] - times[i - 1];
    const dt1 = times[i + 1] - times[i];
    const vx0 = (rx[i] - rx[i - 1]) / dt0;
    const vy0 = (hy[i] - hy[i - 1]) / dt0;
    const vx1 = (rx[i + 1] - rx[i]) / dt1;
    const vy1 = (hy[i + 1] - hy[i]) / dt1;
    const dot = vx0 * vx1 + vy0 * vy1;
    // Require consecutive steps to agree in direction so single-frame spikes get zero boost.
    if (dot > 0) {
      const s0 = Math.hypot(vx0, vy0);
      const s1 = Math.hypot(vx1, vy1);
      const cohSpeed = Math.min(s0, s1) * (dot / Math.max(1e-6, s0 * s1));
      const boost = smoothstep(1.6, 4.2, cohSpeed) * 0.85;
      if (boost > out[i]) out[i] = boost;
    }
  }
  return out;
}

// Solve symmetric pentadiagonal penalized smoothing spline:
// min sum_i w[i]*(x[i]-y[i])^2 + sum_{k=1}^{n-2} (lambda[k]/m_k)*(a_k*x[k-1]+b_k*x[k]+c_k*x[k+1])^2.
function solvePentadiagonalSpline(times, y, w, lambdaAt) {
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
    const h0 = times[k] - times[k - 1];
    const h1 = times[k + 1] - times[k];
    const mk = 0.5 * (h0 + h1);
    const ak = 1 / h0;
    const ck = 1 / h1;
    const bk = -(ak + ck);
    const alpha = lambdaAt[k] / mk;

    d[k - 1] += alpha * ak * ak;
    d[k] += alpha * bk * bk;
    d[k + 1] += alpha * ck * ck;
    u1[k - 1] += alpha * ak * bk;
    u1[k] += alpha * bk * ck;
    u2[k - 1] += alpha * ak * ck;
  }

  // LDL^T factorization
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

function reconstructConfidence(times, rawConf, irlsRatio) {
  const n = times.length;
  const eff = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    eff[i] = rawConf[i] * (0.35 + 0.65 * Math.sqrt(irlsRatio[i]));
  }
  const env = new Float64Array(n);
  const invTau2 = 1 / (CONF_DECAY_TAU_S * CONF_DECAY_TAU_S);

  for (let i = 0; i < n; i++) {
    const ti = times[i];
    let best = eff[i];
    for (let k = i - 1; k >= 0; k--) {
      const dt = ti - times[k];
      if (dt > CONF_SUPPORT_RADIUS_S) break;
      const v = eff[k] * Math.exp(-(dt * dt) * invTau2);
      if (v > best) best = v;
    }
    for (let k = i + 1; k < n; k++) {
      const dt = times[k] - ti;
      if (dt > CONF_SUPPORT_RADIUS_S) break;
      const v = eff[k] * Math.exp(-(dt * dt) * invTau2);
      if (v > best) best = v;
    }
    env[i] = clamp(best, 0, 1);
  }
  return env;
}

// Compute Fritsch-Carlson monotone piecewise cubic Hermite (PCHIP) derivatives.
function computePchipSlopes(times, vals) {
  const n = times.length;
  const d = new Float64Array(n);
  if (n <= 1) return d;
  if (n === 2) {
    const slope = (vals[1] - vals[0]) / (times[1] - times[0]);
    d[0] = slope;
    d[1] = slope;
    return d;
  }

  const h = new Float64Array(n - 1);
  const delta = new Float64Array(n - 1);
  for (let i = 0; i < n - 1; i++) {
    h[i] = times[i + 1] - times[i];
    delta[i] = (vals[i + 1] - vals[i]) / h[i];
  }

  for (let i = 1; i < n - 1; i++) {
    const d0 = delta[i - 1];
    const d1 = delta[i];
    if (d0 === 0 || d1 === 0 || (d0 > 0) !== (d1 > 0)) {
      d[i] = 0;
    } else {
      const w1 = 2 * h[i] + h[i - 1];
      const w2 = h[i] + 2 * h[i - 1];
      d[i] = (w1 + w2) / (w1 / d0 + w2 / d1);
    }
  }

  const edgeSlope = (h0, h1, m0, m1) => {
    let s = ((2 * h0 + h1) * m0 - h0 * m1) / (h0 + h1);
    if ((s > 0) !== (m0 > 0)) s = 0;
    else if ((m0 > 0) !== (m1 > 0) && Math.abs(s) > 3 * Math.abs(m0)) s = 3 * m0;
    return s;
  };
  d[0] = edgeSlope(h[0], h[1], delta[0], delta[1]);
  d[n - 1] = edgeSlope(h[n - 2], h[n - 3], delta[n - 2], delta[n - 3]);
  return d;
}

function evalPchipSegment(times, vals, slopes, i, t) {
  const h = times[i + 1] - times[i];
  const u = (t - times[i]) / h;
  const u2 = u * u;
  const u3 = u2 * u;
  const h00 = 2 * u3 - 3 * u2 + 1;
  const h10 = u3 - 2 * u2 + u;
  const h01 = -2 * u3 + 3 * u2;
  const h11 = u3 - u2;
  return h00 * vals[i] + h10 * h * slopes[i] + h01 * vals[i + 1] + h11 * h * slopes[i + 1];
}

function buildJointCurve(times, sorted, jointName, contactSwing) {
  const n = times.length;
  const profile = JOINT_PROFILES[jointName];
  const rawR = new Float64Array(n);
  const rawH = new Float64Array(n);
  const rawC = new Float64Array(n);

  let validCount = 0;
  let lastValid = -1;
  for (let i = 0; i < n; i++) {
    const [r, h, c] = sorted[i][jointName];
    rawR[i] = r;
    rawH[i] = h;
    rawC[i] = c;
    if (c > 0) {
      validCount++;
      lastValid = i;
    }
  }

  if (validCount === 0) {
    return null;
  }

  if (validCount === 1) {
    const r0 = rawR[lastValid];
    const h0 = rawH[lastValid];
    const irlsOne = new Float64Array(n).fill(1);
    const confEnv = reconstructConfidence(times, rawC, irlsOne);
    const rArr = new Float64Array(n).fill(r0);
    const hArr = new Float64Array(n).fill(h0);
    return {
      r: rArr,
      h: hArr,
      c: confEnv,
      dr: new Float64Array(n),
      dh: new Float64Array(n),
      dc: computePchipSlopes(times, confEnv),
    };
  }

  const swing = computeCoherentMotionBoost(times, rawR, rawH, rawC, contactSwing);
  const spanW = new Float64Array(n);
  const lambdaAt = new Float64Array(n);
  const w1 = new Float64Array(n);

  for (let i = 0; i < n; i++) {
    const dtSpan =
      i === 0
        ? times[1] - times[0]
        : i === n - 1
          ? times[n - 1] - times[n - 2]
          : 0.5 * (times[i + 1] - times[i - 1]);
    spanW[i] = dtSpan;
    lambdaAt[i] = lerp(profile.lambdaIdle, profile.lambdaSwing, swing[i]);
    const confTerm = rawC[i] > 0 ? smoothstep(0.05, 0.85, rawC[i]) : 0;
    w1[i] = dtSpan * confTerm * confTerm;
  }

  // Pass 1: confidence-weighted penalized smoothing spline (zero lag)
  const r1 = solvePentadiagonalSpline(times, rawR, w1, lambdaAt);
  const h1 = solvePentadiagonalSpline(times, rawH, w1, lambdaAt);

  // Pass 2: IRLS outlier attenuation (suppresses spikes while protecting swings)
  const w2 = new Float64Array(n);
  const irlsRatio = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    if (w1[i] <= 0) {
      w2[i] = 0;
      irlsRatio[i] = 1;
      continue;
    }
    const err = Math.hypot(r1[i] - rawR[i], h1[i] - rawH[i]);
    const tau = lerp(profile.tauIdle, profile.tauSwing, swing[i]) * (0.65 + 0.35 * rawC[i]);
    const ratio = err <= tau ? 1 : 1 / (1 + Math.pow((err - tau) / tau, 2) * 4);
    irlsRatio[i] = ratio;
    w2[i] = w1[i] * ratio;
  }

  const r2 = solvePentadiagonalSpline(times, rawR, w2, lambdaAt);
  const h2 = solvePentadiagonalSpline(times, rawH, w2, lambdaAt);
  const confEnv = reconstructConfidence(times, rawC, irlsRatio);

  return {
    r: r2,
    h: h2,
    c: confEnv,
    dr: computePchipSlopes(times, r2),
    dh: computePchipSlopes(times, h2),
    dc: computePchipSlopes(times, confEnv),
  };
}

function findInterval(times, t) {
  let lo = 0;
  let hi = times.length - 2;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (t < times[mid]) hi = mid - 1;
    else if (t > times[mid + 1]) lo = mid + 1;
    else return mid;
  }
  return clamp(lo, 0, times.length - 2);
}

/**
 * Prepare a zero-lag, confidence-weighted, swing-protected continuous arm trajectory
 * from discrete arm samples and contact events (from contactsFor).
 * Returns a function(t) yielding {t, rw, lw, re, le, rs, ls} triples in arms.json format.
 */
export function prepareArmTrack(samples, contacts = []) {
  const sorted = normalizeAndSortSamples(samples);
  if (sorted.length === 0) {
    return (t) => {
      const tt = Number.isFinite(t) ? Number(t) : 0;
      return {
        t: tt,
        rw: [0, 0, 0],
        lw: [0, 0, 0],
        re: [0, 0, 0],
        le: [0, 0, 0],
        rs: [0, 0, 0],
        ls: [0, 0, 0],
      };
    };
  }

  if (sorted.length === 1) {
    const only = sorted[0];
    return (t) => {
      const tt = Number.isFinite(t) ? Number(t) : only.t;
      return {
        t: tt,
        rw: [...only.rw],
        lw: [...only.lw],
        re: [...only.re],
        le: [...only.le],
        rs: [...only.rs],
        ls: [...only.ls],
      };
    };
  }

  const n = sorted.length;
  const times = new Float64Array(n);
  for (let i = 0; i < n; i++) times[i] = sorted[i].t;

  const contactTimes = normalizeContactTimes(contacts);
  const contactSwing = computeContactSwingWeights(times, contactTimes);

  const curves = {};
  for (let j = 0; j < JOINT_NAMES.length; j++) {
    const name = JOINT_NAMES[j];
    curves[name] = buildJointCurve(times, sorted, name, contactSwing);
  }

  const tMin = times[0];
  const tMax = times[n - 1];

  return (t) => {
    const tt = Number.isFinite(t) ? Number(t) : tMin;
    const out = { t: tt };

    if (tt <= tMin) {
      for (let j = 0; j < JOINT_NAMES.length; j++) {
        const name = JOINT_NAMES[j];
        const cur = curves[name];
        out[name] = cur ? [cur.r[0], cur.h[0], cur.c[0]] : [0, 0, 0];
      }
      return out;
    }
    if (tt >= tMax) {
      const last = n - 1;
      for (let j = 0; j < JOINT_NAMES.length; j++) {
        const name = JOINT_NAMES[j];
        const cur = curves[name];
        out[name] = cur ? [cur.r[last], cur.h[last], cur.c[last]] : [0, 0, 0];
      }
      return out;
    }

    const seg = findInterval(times, tt);
    for (let j = 0; j < JOINT_NAMES.length; j++) {
      const name = JOINT_NAMES[j];
      const cur = curves[name];
      if (!cur) {
        out[name] = [0, 0, 0];
      } else {
        const r = evalPchipSegment(times, cur.r, cur.dr, seg, tt);
        const h = evalPchipSegment(times, cur.h, cur.dh, seg, tt);
        const c = clamp(evalPchipSegment(times, cur.c, cur.dc, seg, tt), 0, 1);
        out[name] = [r, h, c];
      }
    }
    return out;
  };
}
