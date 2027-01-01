const MIN_DT_S = 1e-4;
const MIN_RAW_CONF = 0.12;
const NEIGHBOR_RADIUS_S = 0.24;
const NEIGHBOR_SIGMA_S = 0.095;
const EVAL_RADIUS_S = 0.18;
const EVAL_TAU_S = 0.05;

const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
const smoothstep = (e0, e1, x) => {
  const u = clamp((x - e0) / (e1 - e0), 0, 1);
  return u * u * (3 - 2 * u);
};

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
  return {
    t,
    right: right / len,
    up: up / len,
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
    let nbW = 0;
    let sumW = selfWeight;
    let sumR = selfWeight * parsed[i].right;
    let sumU = selfWeight * parsed[i].up;

    const add = (j, dt) => {
      const w = Math.exp(-0.5 * (dt / NEIGHBOR_SIGMA_S) ** 2) * weights[j];
      if (w <= 0) return;
      nbW += w;
      sumW += w;
      sumR += w * parsed[j].right;
      sumU += w * parsed[j].up;
    };

    for (let j = i - 1; j >= 0; j--) {
      const dt = ti - parsed[j].t;
      if (dt > NEIGHBOR_RADIUS_S) break;
      add(j, dt);
    }
    for (let j = i + 1; j < n; j++) {
      const dt = parsed[j].t - ti;
      if (dt > NEIGHBOR_RADIUS_S) break;
      add(j, dt);
    }

    const supportW = smoothstep(0.08, 0.35, nbW);
    const lenS = Math.hypot(sumR, sumU);
    if (supportW <= 0 || lenS <= 1e-6) return 0;

    const rFull = lenS / sumW;
    const align = (parsed[i].right * sumR + parsed[i].up * sumU) / lenS;
    return supportW * smoothstep(0.05, 0.5, align) * smoothstep(rMin, rMax, rFull);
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
 * 25fps projected shaft cues {t, right, up, confidence}.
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
        confidence: effConf[i],
      });
    }
  }
  if (active.length < 2) {
    return () => null;
  }

  const n = active.length;
  const times = new Float64Array(n);
  const right = new Float64Array(n);
  const up = new Float64Array(n);
  const conf = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    times[i] = active[i].t;
    right[i] = active[i].right;
    up[i] = active[i].up;
    conf[i] = active[i].confidence;
  }

  return (t) => {
    if (!Number.isFinite(t)) return null;
    const idx = lowerBound(times, t);

    let sumW = 0;
    let sumR = 0;
    let sumU = 0;
    let confNum = 0;
    let missProd = 1;

    const accum = (j, dt) => {
      const k = Math.exp(-0.5 * (dt / EVAL_TAU_S) ** 2) * (1 - smoothstep(EVAL_RADIUS_S * 0.65, EVAL_RADIUS_S, dt));
      const w = k * conf[j];
      if (w <= 0) return;
      sumW += w;
      sumR += w * right[j];
      sumU += w * up[j];
      confNum += w * conf[j];
      const env = 1 - smoothstep(0.02, EVAL_RADIUS_S, dt);
      missProd *= 1 - env;
    };

    for (let j = idx - 1; j >= 0; j--) {
      const dt = t - times[j];
      if (dt > EVAL_RADIUS_S) break;
      accum(j, dt);
    }
    for (let j = idx; j < n; j++) {
      const dt = times[j] - t;
      if (dt > EVAL_RADIUS_S) break;
      accum(j, dt);
    }

    if (sumW <= 1e-6) return null;
    const norm = Math.hypot(sumR, sumU);
    if (norm <= 1e-6) return null;

    const rEval = norm / sumW;
    const coherence = smoothstep(0.35, 0.65, rEval);
    const distEnv = 1 - missProd;
    const outConf = clamp((confNum / sumW) * coherence * distEnv, 0, 1);
    if (outConf <= 1e-3) return null;

    return {
      right: sumR / norm,
      up: sumU / norm,
      confidence: outConf,
    };
  };
}
