import assert from 'node:assert/strict';
import { readFileSync, writeFileSync } from 'node:fs';
import { evaluatePlayerArmPose } from '../src/armPose.js';
import { prepareArmTrack } from '../src/armTrack.js';
import { prepareMotion } from '../src/motion.js';
import { computeSwingState } from '../src/scene.js';
import { prepareShaft } from '../src/shaft.js';

const FPS = 25;
const DT_25 = 1 / FPS;
const MASK_WIDTHS = [1, 2, 3, 4, 5, 6];

function readJson(relPath) {
  return JSON.parse(readFileSync(new URL(`../${relPath}`, import.meta.url), 'utf8').replace(/^\uFEFF/, ''));
}

function normalizeVec(r) {
  const len = Math.hypot(r.right, r.up);
  return { t: r.t, right: r.right / len, up: r.up / len, confidence: r.confidence };
}

function angDiffDeg(a, b) {
  const dot = Math.max(-1, Math.min(1, a.right * b.right + a.up * b.up));
  return (Math.acos(dot) * 180) / Math.PI;
}

function summarize(values) {
  if (values.length === 0) return { count: 0, mean: NaN, med: NaN, p90: NaN, p95: NaN, p99: NaN, max: NaN, rmse: NaN };
  const sorted = values.slice().sort((a, b) => a - b);
  let sum = 0;
  let sumSq = 0;
  for (let i = 0; i < sorted.length; i++) {
    sum += sorted[i];
    sumSq += sorted[i] * sorted[i];
  }
  const q = (p) => sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * p))];
  return {
    count: sorted.length,
    mean: sum / sorted.length,
    med: q(0.5),
    p90: q(0.9),
    p95: q(0.95),
    p99: q(0.99),
    max: sorted[sorted.length - 1],
    rmse: Math.sqrt(sumSq / sorted.length),
  };
}

/**
 * Identify reliable interior observations in racket.json whose local trajectory is smooth
 * (high confidence, close neighbors on both sides, consistent with geodesic midpoint interpolation).
 */
function findReliableIndices(arr) {
  const indices = [];
  for (let i = 1; i < arr.length - 1; i++) {
    const cur = arr[i];
    const prev = arr[i - 1];
    const next = arr[i + 1];
    if (cur.confidence < 0.70 || prev.confidence < 0.60 || next.confidence < 0.60) continue;
    const dtPrev = cur.t - prev.t;
    const dtNext = next.t - cur.t;
    if (dtPrev > 0.13 || dtNext > 0.13) continue;
    const a0 = Math.atan2(prev.up, prev.right);
    const dTheta = Math.atan2(
      prev.right * next.up - prev.up * next.right,
      prev.right * next.right + prev.up * next.up
    );
    const expAngle = a0 + (dtPrev / (dtPrev + dtNext)) * dTheta;
    const interpErr = angDiffDeg(cur, { right: Math.cos(expAngle), up: Math.sin(expAngle) });
    if (interpErr <= 35 && angDiffDeg(prev, next) <= 130) {
      indices.push(i);
    }
  }
  return indices;
}

/**
 * Build deterministic held-out occlusion cases from reliable observations.
 * For each reliable anchor and mask width W in [1..6] frames, masks [loT, hiT]
 * when flanking observations remain within 0.32s on both sides, and evaluates on
 * every reliable observation inside [loT, hiT].
 */
function buildHeldOutCases(rawSamples, widthFrames) {
  const arr = rawSamples.map(normalizeVec);
  const reliableSet = new Set(findReliableIndices(arr));
  const cases = [];
  const halfLeft = Math.floor((widthFrames - 1) / 2) * DT_25 + 0.015;
  const halfRight = Math.ceil((widthFrames - 1) / 2) * DT_25 + 0.015;

  for (const idx of reliableSet) {
    const anchor = arr[idx];
    const loT = anchor.t - halfLeft;
    const hiT = anchor.t + halfRight;
    const masked = rawSamples.filter((s) => s.t < loT || s.t > hiT);
    const hasBefore = masked.some((s) => s.t < loT && loT - s.t <= 0.32);
    const hasAfter = masked.some((s) => s.t > hiT && s.t - hiT <= 0.32);
    if (!hasBefore || !hasAfter) continue;

    const targets = [];
    for (let j = 0; j < arr.length; j++) {
      if (arr[j].t >= loT && arr[j].t <= hiT && reliableSet.has(j)) {
        targets.push(arr[j]);
      }
    }
    if (targets.length > 0) {
      cases.push({ anchorT: anchor.t, loT, hiT, masked, targets });
    }
  }
  return cases;
}

function evaluateHeldOut(racket) {
  const byWidth = new Map();
  for (const w of MASK_WIDTHS) byWidth.set(w, { total: 0, covered: 0, errs: [], confs: [] });
  const overall = { total: 0, covered: 0, errs: [], confs: [] };
  const bySide = {
    near: { total: 0, covered: 0, errs: [], confs: [] },
    far: { total: 0, covered: 0, errs: [], confs: [] },
  };
  const records = [];

  for (const side of ['near', 'far']) {
    const raw = racket[side];
    for (const w of MASK_WIDTHS) {
      const bucketW = byWidth.get(w);
      const cases = buildHeldOutCases(raw, w);
      for (const c of cases) {
        const fn = prepareShaft(c.masked);
        for (const tgt of c.targets) {
          const id = `${side}:${w}:${c.anchorT}:${tgt.t}`;
          overall.total++;
          bucketW.total++;
          bySide[side].total++;
          const pred = fn(tgt.t);
          if (pred) {
            const err = angDiffDeg(pred, tgt);
            overall.covered++;
            overall.errs.push(err);
            overall.confs.push(pred.confidence);
            bucketW.covered++;
            bucketW.errs.push(err);
            bucketW.confs.push(pred.confidence);
            bySide[side].covered++;
            bySide[side].errs.push(err);
            bySide[side].confs.push(pred.confidence);
            records.push({ id, w, side, err, conf: pred.confidence });
          } else {
            records.push({ id, w, side, err: null, conf: 0 });
          }
        }
      }
    }
  }
  return { overall, bySide, byWidth, records };
}

function evaluateRallyCoverageAndJitter(racket, corrected, arms, strokes) {
  const data = { ...corrected, arms, racket, strokes };
  const motion = {
    near: prepareMotion(data, 'near', prepareArmTrack),
    far: prepareMotion(data, 'far', prepareArmTrack),
  };
  const contacts = motion.near(5).contacts;

  const results = {};
  for (const side of ['near', 'far']) {
    const sign = side === 'near' ? 1 : -1;
    const raw = racket[side];
    const fn = prepareShaft(raw);

    // 1. Contact preservation (exact string-ball contact in FP and 3P)
    let maxContactMiss = 0;
    for (const c of contacts[side]) {
      const frame = motion[side](c.t);
      const sw = computeSwingState(contacts[side], c.t, frame[side], frame.ball, -sign);
      for (const firstPerson of [true, false]) {
        const pose = evaluatePlayerArmPose(sw, frame.head.dy, c.t, frame.arms[side], { firstPerson });
        const miss = Math.hypot(
          frame[side][0] + frame.head.dx + sign * pose.facePos.x - frame.ball[0],
          frame.head.dy + pose.facePos.y - frame.ball[2],
          frame[side][1] + sign * pose.facePos.z - frame.ball[1]
        );
        if (miss > maxContactMiss) maxContactMiss = miss;
        assert.ok(miss < 1e-6, `${side} contact miss at t=${c.t} (fp=${firstPerson}): ${miss}`);
      }
    }

    // 2. Swing window coverage & natural short-gap coverage
    let swingFrames = 0;
    let swingCovered = 0;
    for (const c of contacts[side]) {
      const f0 = Math.round((c.t - 0.45) * FPS);
      const f1 = Math.round((c.t + 0.60) * FPS);
      for (let f = f0; f <= f1; f++) {
        swingFrames++;
        if (fn(f / FPS)) swingCovered++;
      }
    }

    let naturalGapMidTotal = 0;
    let naturalGapMidCovered = 0;
    for (let i = 1; i < raw.length; i++) {
      const df = Math.round((raw[i].t - raw[i - 1].t) * FPS);
      if (df >= 2 && df <= 7) {
        naturalGapMidTotal++;
        if (fn(0.5 * (raw[i - 1].t + raw[i].t))) naturalGapMidCovered++;
      }
    }

    // 3. 50fps shaft jitter, 200fps max step, and integrated 50fps faceQuat jitter
    const t0 = raw[0].t;
    const t1 = raw[raw.length - 1].t;
    const shaftSteps50 = [];
    const confSteps50 = [];
    const poseQuatSteps50 = [];
    let prevShaft = null;
    let prevPose = null;

    for (let t = t0; t <= t1 + 1e-6; t += 0.02) {
      const curShaft = fn(t);
      if (prevShaft && curShaft) {
        shaftSteps50.push(angDiffDeg(prevShaft, curShaft));
        confSteps50.push(Math.abs(curShaft.confidence - prevShaft.confidence));
      }
      prevShaft = curShaft;

      const frame = motion[side](t);
      const sw = computeSwingState(contacts[side], t, frame[side], frame.ball, -sign);
      const pose = evaluatePlayerArmPose(sw, frame.head.dy, t, frame.arms[side], { firstPerson: true });
      if (prevPose) {
        poseQuatSteps50.push((pose.faceQuat.angleTo(prevPose.faceQuat) * 180) / Math.PI);
      }
      prevPose = pose;
    }

    const shaftSteps200 = [];
    let prev200 = null;
    for (let t = t0; t <= t1 + 1e-6; t += 0.005) {
      const cur200 = fn(t);
      if (prev200 && cur200) {
        shaftSteps200.push(angDiffDeg(prev200, cur200));
      }
      prev200 = cur200;
    }

    // 4. False extrapolation on long gaps (> 0.60s) in racket.json and past cluster ends
    let longGapTotal = 0;
    let longGapFalseExt = 0;
    for (let i = 1; i < raw.length; i++) {
      const gap = raw[i].t - raw[i - 1].t;
      if (gap >= 0.70) {
        longGapTotal++;
        if (fn(0.5 * (raw[i - 1].t + raw[i].t)) !== null) longGapFalseExt++;
      }
    }
    const beyondStart = fn(t0 - 0.30) !== null ? 1 : 0;
    const beyondEnd = fn(t1 + 0.30) !== null ? 1 : 0;

    results[side] = {
      maxContactMiss,
      swingFrames,
      swingCovered,
      naturalGapMidTotal,
      naturalGapMidCovered,
      shaftSteps50: summarize(shaftSteps50),
      confSteps50: summarize(confSteps50),
      shaftSteps200: summarize(shaftSteps200),
      poseQuatSteps50: summarize(poseQuatSteps50),
      longGapTotal,
      longGapFalseExt,
      boundaryFalseExt: beyondStart + beyondEnd,
    };
  }
  return results;
}

function evaluateSyntheticGuards() {
  // Isolated single detections & alternating contradictory bursts must stay null
  const isoFn = prepareShaft([
    { t: 1.0, right: 0.5, up: 0.866, confidence: 0.9 },
    { t: 1.04, right: 0.5, up: 0.866, confidence: 0.9 },
    { t: 1.08, right: 0.5, up: 0.866, confidence: 0.9 },
    { t: 3.5, right: -0.9, up: 0.436, confidence: 0.98 },
  ]);
  assert.equal(isoFn(3.5), null, 'isolated detection leaked');
  assert.equal(isoFn(1.5), null, 'extrapolated far past cluster end');
  assert.equal(isoFn(0.6), null, 'extrapolated far before cluster start');

  const ambFn = prepareShaft([
    { t: 4.0, right: 1, up: 0, confidence: 0.85 },
    { t: 4.04, right: -1, up: 0, confidence: 0.85 },
    { t: 4.08, right: 1, up: 0, confidence: 0.85 },
    { t: 4.12, right: -1, up: 0, confidence: 0.85 },
  ]);
  for (let t = 3.9; t <= 4.25; t += 0.02) {
    assert.equal(ambFn(t), null, `ambiguous alternating burst leaked at t=${t.toFixed(2)}`);
  }
}

function fmtPct(num, den) {
  return den ? `${((num / den) * 100).toFixed(1)}%` : 'n/a';
}

function main() {
  const args = process.argv.slice(2);
  let dumpPath = null;
  let comparePath = null;
  for (let i = 0; i < args.length; i++) {
    if (args[i] === '--dump') dumpPath = args[++i];
    else if (args[i] === '--compare') comparePath = args[++i];
  }

  const racket = readJson('racket.json');
  const corrected = readJson('corrected.json');
  const arms = readJson('arms.json');
  const strokes = readJson('checks/stroke-types.json');

  evaluateSyntheticGuards();
  const heldOut = evaluateHeldOut(racket);
  const rally = evaluateRallyCoverageAndJitter(racket, corrected, arms, strokes);

  if (dumpPath) {
    writeFileSync(dumpPath, JSON.stringify({ records: heldOut.records, rally }));
  }

  console.log('=== Held-Out Masked Reliable racket.json Evaluation ===');
  const ovStats = summarize(heldOut.overall.errs);
  console.log(
    `OVERALL  samples=${heldOut.overall.total}  covered=${heldOut.overall.covered} (${fmtPct(heldOut.overall.covered, heldOut.overall.total)})` +
      `  mean=${ovStats.mean.toFixed(2)}deg  med=${ovStats.med.toFixed(2)}deg  p90=${ovStats.p90.toFixed(2)}deg  rmse=${ovStats.rmse.toFixed(2)}deg`
  );
  for (const side of ['near', 'far']) {
    const b = heldOut.bySide[side];
    const st = summarize(b.errs);
    console.log(
      `  ${side.padEnd(5)}  samples=${b.total}  covered=${b.covered} (${fmtPct(b.covered, b.total)})` +
        `  mean=${st.mean.toFixed(2)}deg  med=${st.med.toFixed(2)}deg  p90=${st.p90.toFixed(2)}deg  rmse=${st.rmse.toFixed(2)}deg`
    );
  }
  console.log('\nBy occlusion mask width (25fps frames):');
  for (const w of MASK_WIDTHS) {
    const b = heldOut.byWidth.get(w);
    const st = summarize(b.errs);
    console.log(
      `  mask=${w}f (${String(w * 40).padStart(3)}ms)  samples=${String(b.total).padStart(3)}  covered=${String(b.covered).padStart(3)} (${fmtPct(b.covered, b.total).padStart(5)})` +
        `  mean=${st.mean.toFixed(2).padStart(6)}deg  med=${st.med.toFixed(2).padStart(6)}deg  p90=${st.p90.toFixed(2).padStart(6)}deg  rmse=${st.rmse.toFixed(2).padStart(6)}deg`
    );
  }

  console.log('\n=== Real Rally Coverage, Jitter, Contacts, Extrapolation ===');
  for (const side of ['near', 'far']) {
    const r = rally[side];
    console.log(
      `${side.padEnd(5)}  contactMaxMiss=${r.maxContactMiss.toExponential(2)}m` +
        `  swingCov=${r.swingCovered}/${r.swingFrames} (${fmtPct(r.swingCovered, r.swingFrames)})` +
        `  natGapMidCov=${r.naturalGapMidCovered}/${r.naturalGapMidTotal} (${fmtPct(r.naturalGapMidCovered, r.naturalGapMidTotal)})`
    );
    console.log(
      `       shaftStep50(deg): mean=${r.shaftSteps50.mean.toFixed(2)} p95=${r.shaftSteps50.p95.toFixed(2)} p99=${r.shaftSteps50.p99.toFixed(2)} max=${r.shaftSteps50.max.toFixed(2)}` +
        `  | 200fps max=${r.shaftSteps200.max.toFixed(2)}deg`
    );
    console.log(
      `       confStep50: mean=${r.confSteps50.mean.toFixed(3)} p99=${r.confSteps50.p99.toFixed(3)} max=${r.confSteps50.max.toFixed(3)}` +
        `  | poseQuatStep50(deg): mean=${r.poseQuatSteps50.mean.toFixed(2)} p99=${r.poseQuatSteps50.p99.toFixed(2)} max=${r.poseQuatSteps50.max.toFixed(2)}`
    );
    console.log(
      `       falseExtrap: longGaps=${r.longGapFalseExt}/${r.longGapTotal}  beyondBounds=${r.boundaryFalseExt}/2`
    );
  }

  if (comparePath) {
    const base = JSON.parse(readFileSync(comparePath, 'utf8'));
    const baseMap = new Map(base.records.map((r) => [r.id, r]));
    const baseBothErrs = [];
    const curBothErrs = [];
    let gained = 0;
    let lost = 0;
    let improved = 0;
    for (const r of heldOut.records) {
      const b = baseMap.get(r.id);
      if (!b) continue;
      if (b.err !== null && r.err !== null) {
        baseBothErrs.push(b.err);
        curBothErrs.push(r.err);
        if (r.err < b.err - 1e-6) improved++;
      } else if (b.err === null && r.err !== null) {
        gained++;
      } else if (b.err !== null && r.err === null) {
        lost++;
      }
    }
    const bs = summarize(baseBothErrs);
    const cs = summarize(curBothErrs);
    console.log('\n=== Paired Comparison vs Baseline (identical held-out samples) ===');
    console.log(
      `  bothCovered=${baseBothErrs.length}  gained=${gained}  lost=${lost}  improved=${improved}/${baseBothErrs.length}`
    );
    console.log(
      `  on identical covered: baseMean=${bs.mean.toFixed(2)}deg -> curMean=${cs.mean.toFixed(2)}deg` +
        ` | baseMed=${bs.med.toFixed(2)} -> curMed=${cs.med.toFixed(2)}` +
        ` | baseP90=${bs.p90.toFixed(2)} -> curP90=${cs.p90.toFixed(2)}` +
        ` | baseRmse=${bs.rmse.toFixed(2)} -> curRmse=${cs.rmse.toFixed(2)}`
    );
  }
}

main();
