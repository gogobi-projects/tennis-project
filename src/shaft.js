const MIN_DT_S = 1e-4;
const MIN_RAW_CONF = 0.12;
const NEIGHBOR_RADIUS_S = 0.28;
const NEIGHBOR_SIGMA_S = 0.115;
const MIN_NEIGHBOR_WEIGHT = 0.035;
const ROTATION_CANDIDATES = [-8, -4, 0, 4, 8];
const ROTATION_PENALTY = 0.007;

const FIT_RADIUS_S = 0.24;
const POS_TAU_S = 0.080;
const VEL_TAU_S = 0.12;
const POS_RIDGE_LAMBDA = 0.0045;
const VEL_RIDGE_LAMBDA = 0.014;
const MAX_OMEGA_RAD_S = 14;

const MAX_BRIDGE_GAP_S = 0.46;
const EDGE_RADIUS_S = 0.18;
const BRIDGE_RADIUS_S = 0.25;
const BLEND_TAU_S = 0.085;
const VEL_RELAX_TAU_S = 0.12;
const HERMITE_FADE_MIN_S = 0.14;
const HERMITE_FADE_MAX_S = 0.26;

const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
const lerp = (a, b, t) => a + (b - a) * t;
const smoothstep = (e0, e1, x) => {
  const u = clamp((x - e0) / (e1 - e0), 0, 1);
  return u * u * (3 - 2 * u);
};
const wrapAngle = (a) => Math.atan2(Math.sin(a), Math.cos(a));

function parseShaftSample(raw) {
  if (!raw || typeof raw !== 'object') return null;
  const t = Number(raw.t);
  const right = Number(raw.right);
  const up = Number(raw.up);
  const confidence = Number(raw.confidence);
  if (!Number.isFinite(t) || !Number.isFinite(right) || !Number.isFinite(up) || !Number.isFinite(confidence)) {
    return null;
  }
  if (confidence <= 0) return null;
  const len = Math.hypot(right, up);
  if (len <= 1e-6) return null;
  const ur = right / len;
  const uu = up / len;
  return {
    t,
    right: ur,
    up: uu,
    theta: Math.atan2(uu, ur),
    confidence: clamp(confidence, 0, 1),
  };
}

function normalizeAndSortSamples(samples) {
  if (!Array.isArray(samples) || samples.length === 0) return [];
  const parsed = [];
  for (let i = 0; i < samples.length; i++) {
    const entry = parseShaftSample(samples[i]);
    if (entry) parsed.push(entry);
  }
  if (parsed.length <= 1) return parsed;

  let sorted = true;
  for (let i = 1; i < parsed.length; i++) {
    if (parsed[i].t < parsed[i - 1].t) {
      sorted = false;
      break;
    }
  }
  if (!sorted) parsed.sort((a, b) => a.t - b.t);

  const deduped = [parsed[0]];
  for (let i = 1; i < parsed.length; i++) {
    const cur = parsed[i];
    const prev = deduped[deduped.length - 1];
    if (cur.t - prev.t < MIN_DT_S) {
      if (cur.confidence > prev.confidence) deduped[deduped.length - 1] = cur;
    } else {
      deduped.push(cur);
    }
  }
  return deduped;
}

function computeEffectiveConfidences(parsed) {
  const n = parsed.length;
  const baseW = new Float64Array(n);
  const inlier1 = new Float64Array(n);
  const effConf = new Float64Array(n);

  for (let i = 0; i < n; i++) {
    baseW[i] = smoothstep(MIN_RAW_CONF, 0.55, parsed[i].confidence);
  }

  const scoreSample = (i, weights, selfWeight, rMin, rMax) => {
    const ti = parsed[i].t;
    const thI = parsed[i].theta;
    const neighbors = [];
    let nbW = 0;

    for (let j = i - 1; j >= 0; j--) {
      const dt = parsed[j].t - ti;
      if (-dt > NEIGHBOR_RADIUS_S) break;
      const w = Math.exp(-0.5 * (dt / NEIGHBOR_SIGMA_S) ** 2) * weights[j];
      if (w > 0) {
        neighbors.push({ dt, w, theta: parsed[j].theta });
        nbW += w;
      }
    }
    for (let j = i + 1; j < n; j++) {
      const dt = parsed[j].t - ti;
      if (dt > NEIGHBOR_RADIUS_S) break;
      const w = Math.exp(-0.5 * (dt / NEIGHBOR_SIGMA_S) ** 2) * weights[j];
      if (w > 0) {
        neighbors.push({ dt, w, theta: parsed[j].theta });
        nbW += w;
      }
    }

    const supportW = smoothstep(MIN_NEIGHBOR_WEIGHT, 0.32, nbW);
    if (supportW <= 0) return 0;

    // Suppress isolated 1-frame flip spikes when flanking neighbors agree smoothly.
    let spikeAtten = 1;
    if (i > 0 && i < n - 1) {
      let li = i - 1;
      while (li >= 0 && weights[li] <= 0.15) li--;
      let ri = i + 1;
      while (ri < n && weights[ri] <= 0.15) ri++;
      if (li >= 0 && ri < n) {
        const dtL = ti - parsed[li].t;
        const dtR = parsed[ri].t - ti;
        if (dtL <= 0.16 && dtR <= 0.16) {
          const dLR = wrapAngle(parsed[ri].theta - parsed[li].theta);
          if (Math.abs(dLR) < 1.65) {
            const predTh = parsed[li].theta + (dtL / (dtL + dtR)) * dLR;
            spikeAtten = 1 - smoothstep(1.25, 1.85, Math.abs(wrapAngle(thI - predTh)));
          }
        }
      }
    }
    if (spikeAtten <= 0) return 0;

    let bestScore = 0;
    let bestPenalized = -Infinity;
    const sumW = selfWeight + nbW;
    const cosI = parsed[i].right;
    const sinI = parsed[i].up;

    for (let k = 0; k < ROTATION_CANDIDATES.length; k++) {
      const omega = ROTATION_CANDIDATES[k];
      let sumR = selfWeight * cosI;
      let sumU = selfWeight * sinI;
      for (let m = 0; m < neighbors.length; m++) {
        const nb = neighbors[m];
        const ang = nb.theta - omega * nb.dt;
        sumR += nb.w * Math.cos(ang);
        sumU += nb.w * Math.sin(ang);
      }
      const lenS = Math.hypot(sumR, sumU);
      if (lenS <= 1e-6) continue;
      const rFull = lenS / sumW;
      const align = (cosI * sumR + sinI * sumU) / lenS;
      const score = supportW * spikeAtten * smoothstep(0.05, 0.5, align) * smoothstep(rMin, rMax, rFull);
      const penalized = score - (omega === 0 ? 0 : ROTATION_PENALTY * omega * omega);
      if (penalized > bestPenalized) {
        bestPenalized = penalized;
        bestScore = score;
      }
    }
    return bestScore;
  };

  for (let i = 0; i < n; i++) {
    if (baseW[i] > 0) inlier1[i] = scoreSample(i, baseW, baseW[i], 0.3, 0.62);
  }

  const refinedW = new Float64Array(n);
  for (let i = 0; i < n; i++) refinedW[i] = baseW[i] * inlier1[i];

  for (let i = 0; i < n; i++) {
    if (refinedW[i] > 0) {
      effConf[i] = parsed[i].confidence * scoreSample(i, refinedW, refinedW[i], 0.32, 0.64);
    }
  }

  return effConf;
}

function fitBidirectionalKnots(active) {
  const n = active.length;
  const times = new Float64Array(n);
  const thetaHat = new Float64Array(n);
  const omegaHat = new Float64Array(n);
  const conf = new Float64Array(n);

  for (let i = 0; i < n; i++) {
    times[i] = active[i].t;
    conf[i] = active[i].confidence;
  }

  for (let i = 0; i < n; i++) {
    const ti = times[i];
    const pts = [{ dt: 0, dth: 0, c: conf[i] }];

    for (const dir of [-1, 1]) {
      let prevTh = active[i].theta;
      let prevT = ti;
      let acc = 0;
      for (let j = i + dir; j >= 0 && j < n; j += dir) {
        if (Math.abs(times[j] - prevT) > MAX_BRIDGE_GAP_S || Math.abs(times[j] - ti) > FIT_RADIUS_S) {
          break;
        }
        acc += wrapAngle(active[j].theta - prevTh);
        prevTh = active[j].theta;
        prevT = times[j];
        pts.push({ dt: times[j] - ti, dth: acc, c: conf[j] });
      }
    }

    // Two-pass IRLS ridge linear fit for smoothed knot angle.
    let b0 = 0;
    let om = 0;
    for (let pass = 0; pass < 2; pass++) {
      let s0 = 0;
      let s1 = 0;
      let s2 = 0;
      let sy = 0;
      let s1y = 0;
      for (let k = 0; k < pts.length; k++) {
        const p = pts[k];
        let w = p.c * Math.exp(-0.5 * (p.dt / POS_TAU_S) ** 2);
        if (pass === 1) {
          const r = Math.abs(p.dth - (b0 + om * p.dt));
          if (r > 0.35) w *= 0.35 / r;
        }
        s0 += w;
        s1 += w * p.dt;
        s2 += w * p.dt * p.dt;
        sy += w * p.dth;
        s1y += w * p.dt * p.dth;
      }
      const a00 = s0 + 1e-9;
      const a01 = s1;
      const a11 = s2 + POS_RIDGE_LAMBDA;
      const det = a00 * a11 - a01 * a01;
      b0 = clamp((a11 * sy - a01 * s1y) / det, -0.5, 0.5);
      om = clamp((a00 * s1y - a01 * sy) / det, -MAX_OMEGA_RAD_S, MAX_OMEGA_RAD_S);
    }
    thetaHat[i] = wrapAngle(active[i].theta + b0);

    // Broader ridge linear fit for angular velocity at knot i.
    let s0 = 0;
    let s1 = 0;
    let s2 = 0;
    let sy = 0;
    let s1y = 0;
    for (let k = 0; k < pts.length; k++) {
      const p = pts[k];
      let w = p.c * Math.exp(-0.5 * (p.dt / VEL_TAU_S) ** 2);
      const r = Math.abs(p.dth - (b0 + om * p.dt));
      if (r > 0.45) w *= 0.45 / r;
      s0 += w;
      s1 += w * p.dt;
      s2 += w * p.dt * p.dt;
      sy += w * p.dth;
      s1y += w * p.dt * p.dth;
    }
    const a00 = s0 + 1e-9;
    const a01 = s1;
    const a11 = s2 + VEL_RIDGE_LAMBDA;
    const det = a00 * a11 - a01 * a01;
    omegaHat[i] = clamp((a00 * s1y - a01 * sy) / det, -MAX_OMEGA_RAD_S, MAX_OMEGA_RAD_S);
  }

  return { times, thetaHat, omegaHat, conf };
}

function lowerBound(times, t) {
  let lo = 0;
  let hi = times.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (times[mid] < t) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

/**
 * Prepare a smooth, confidence-weighted, outlier-resistant shaft evaluator from sparse
 * 25fps projected shaft cues {t, right, up, confidence} using bidirectional temporal fitting.
 * Returns a function(t) yielding {right, up, confidence} or null when cues are absent/isolated/ambiguous.
 */
export function prepareShaft(samples) {
  const parsed = normalizeAndSortSamples(samples);
  if (parsed.length < 2) {
    return () => null;
  }

  const effConf = computeEffectiveConfidences(parsed);
  const active = [];
  for (let i = 0; i < parsed.length; i++) {
    if (effConf[i] > 1e-3) {
      active.push({
        t: parsed[i].t,
        right: parsed[i].right,
        up: parsed[i].up,
        theta: parsed[i].theta,
        confidence: effConf[i],
      });
    }
  }
  if (active.length < 2) {
    return () => null;
  }

  const { times, thetaHat, omegaHat, conf } = fitBidirectionalKnots(active);
  const n = times.length;

  return (t) => {
    if (!Number.isFinite(t)) return null;
    const idx = lowerBound(times, t);
    const hasL = idx > 0;
    const hasR = idx < n;
    const dtL = hasL ? t - times[idx - 1] : Infinity;
    const dtR = hasR ? times[idx] - t : Infinity;

    if (hasL && hasR && times[idx] - times[idx - 1] <= MAX_BRIDGE_GAP_S) {
      const iL = idx - 1;
      const iR = idx;
      const g = times[iR] - times[iL];
      const u = g > 1e-7 ? clamp(dtL / g, 0, 1) : 0;
      const u2 = u * u;
      const u3 = u2 * u;
      const h01 = 3 * u2 - 2 * u3;
      const h10 = u - 2 * u2 + u3;
      const h11 = u3 - u2;
      const delta = wrapAngle(thetaHat[iR] - thetaHat[iL]);

      const secant = g > 1e-4 ? delta / g : 0;
      const gapDamp = smoothstep(0.08, MAX_BRIDGE_GAP_S, g) * 0.6;
      const thHerm =
        thetaHat[iL] +
        delta * h01 +
        g * (h10 * lerp(omegaHat[iL], secant, gapDamp) + h11 * lerp(omegaHat[iR], secant, gapDamp));

      const wL = conf[iL] * Math.exp(-0.5 * (dtL / BLEND_TAU_S) ** 2) * (1 - h01);
      const wR = conf[iR] * Math.exp(-0.5 * (dtR / BLEND_TAU_S) ** 2) * h01;
      const alpha = wL + wR > 1e-12 ? wR / (wL + wR) : h01;
      const omEffL = lerp(omegaHat[iL], secant, 1 - Math.exp(-dtL / VEL_RELAX_TAU_S));
      const omEffR = lerp(omegaHat[iR], secant, 1 - Math.exp(-dtR / VEL_RELAX_TAU_S));
      const thFwd = thetaHat[iL] + omEffL * dtL;
      const thBwd = thetaHat[iL] + delta - omEffR * dtR;
      const thGauss = lerp(thFwd, thBwd, alpha);

      const wideW = smoothstep(HERMITE_FADE_MIN_S, HERMITE_FADE_MAX_S, g);
      const th = lerp(thHerm, thGauss, wideW);
      const mixC = lerp(h01, alpha, wideW);

      const dMin = Math.min(dtL, dtR);
      const bridgeGate = 1 - smoothstep(0.24, MAX_BRIDGE_GAP_S, g);
      const radiusEff = lerp(EDGE_RADIUS_S, BRIDGE_RADIUS_S, bridgeGate);
      const distEnv = 1 - smoothstep(0.02, radiusEff, dMin);
      const angleAmbig = g > 0.08 ? 1 - 0.5 * smoothstep(2.4, 3.05, Math.abs(delta)) * smoothstep(0.08, 0.2, dMin) : 1;
      const outConf = clamp(lerp(conf[iL], conf[iR], mixC) * distEnv * angleAmbig, 0, 1);
      if (outConf <= 1e-3) return null;

      return {
        right: Math.cos(th),
        up: Math.sin(th),
        confidence: outConf,
      };
    }

    // One-sided cluster edge: hold smoothed boundary direction with smooth confidence taper (no velocity extrapolation).
    const dt = Math.min(dtL, dtR);
    if (dt > EDGE_RADIUS_S) return null;
    const ni = dtL <= dtR ? idx - 1 : idx;
    const outConf = clamp(conf[ni] * (1 - smoothstep(0.02, EDGE_RADIUS_S, dt)), 0, 1);
    if (outConf <= 1e-3) return null;

    return {
      right: Math.cos(thetaHat[ni]),
      up: Math.sin(thetaHat[ni]),
      confidence: outConf,
    };
  };
}
