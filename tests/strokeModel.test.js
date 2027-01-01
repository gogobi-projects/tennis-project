import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { after, describe, it } from 'node:test';
import { prepareArmTrack } from '../src/armTrack.js';
import { contactsFor } from '../src/model.js';
import { applyStrokeModel } from '../src/strokeModel.js';

const JOINT_KEYS = ['rw', 'lw', 're', 'le', 'rs', 'ls'];

// Generate a physically plausible curved swing clip relative to a varying shoulder height.
function makeSyntheticClip({
  id,
  source,
  side = 'near',
  kind = 'ground',
  hand = 'forehand',
  twoHanded = false,
  fps = 25,
  shoulderHeight = 1.32,
  reachBias = 0,
  heightBias = 0,
  poison = false,
}) {
  const dir = hand === 'forehand' ? 1 : -1;
  const frames = [];
  const step = 1 / fps;
  for (let t = -0.5; t <= 0.5 + 1e-6; t += step) {
    const tt = Number(t.toFixed(4));
    const crouch = -0.08 * Math.exp(-0.5 * (tt / 0.18) ** 2);
    const shY = shoulderHeight + crouch;
    const shX = 0.04 * Math.sin(tt * 3);
    const yaw = -dir * 0.4 * Math.sin(tt * Math.PI);
    const shHalf = 0.18 * Math.cos(yaw);

    // Curved whip arc in shoulder-relative space (fails straight linear interpolation)
    const whip = Math.exp(-0.5 * ((tt - 0.02) / 0.14) ** 2);
    const sweep = Math.sin(tt * 4.2);
    let rwR = dir * (0.28 * sweep + 0.34 * whip) + reachBias;
    let rwH = shY - 0.34 + 0.28 * Math.sin((tt + 0.22) * 3.1) + 0.18 * whip + heightBias;
    const reR = 0.55 * rwR + dir * 0.12;
    const reH = shY - 0.16 + 0.42 * (rwH - (shY - 0.2));

    let lwR = twoHanded ? rwR - dir * 0.06 : -dir * 0.22 + 0.05 * Math.cos(tt * 3);
    let lwH = twoHanded ? rwH + 0.05 : shY - 0.28 + 0.06 * Math.sin(tt * 2);
    const leR = 0.55 * lwR - dir * 0.1;
    const leH = shY - 0.16 + 0.45 * (lwH - (shY - 0.2));

    if (poison) {
      rwR = 42.0;
      rwH = -15.0;
      lwR = -35.0;
      lwH = 25.0;
    }

    frames.push({
      t: tt,
      rw: [Number(rwR.toFixed(4)), Number(rwH.toFixed(4)), 0.94],
      lw: [Number(lwR.toFixed(4)), Number(lwH.toFixed(4)), 0.92],
      re: [Number(reR.toFixed(4)), Number(reH.toFixed(4)), 0.96],
      le: [Number(leR.toFixed(4)), Number(leH.toFixed(4)), 0.95],
      rs: [Number((shX + shHalf).toFixed(4)), Number(shY.toFixed(4)), 0.99],
      ls: [Number((shX - shHalf).toFixed(4)), Number(shY.toFixed(4)), 0.99],
    });
  }
  return { id, source, side, kind, hand, twoHanded, frames };
}

function buildSyntheticDataset() {
  const clips = [];
  const sources = [
    'Match A · Paris',
    'Match B · Rome',
    'Match C · Madrid',
    'Match D · Vienna',
    'Match E · Shanghai',
    'Match F · London',
  ];

  for (let s = 0; s < sources.length; s++) {
    const source = sources[s];
    const fps = s % 2 === 0 ? 25 : 30;
    const shH = 1.24 + (s % 3) * 0.08;
    const reach = (s - 2.5) * 0.025;
    clips.push(
      makeSyntheticClip({
        id: `ext-${s}-fh1`,
        source,
        side: 'near',
        kind: 'ground',
        hand: 'forehand',
        twoHanded: false,
        fps,
        shoulderHeight: shH,
        reachBias: reach,
        heightBias: 0.02 * ((s % 2) - 0.5),
      }),
      makeSyntheticClip({
        id: `ext-${s}-fh2`,
        source,
        side: 'far',
        kind: 'ground',
        hand: 'forehand',
        twoHanded: false,
        fps,
        shoulderHeight: shH + 0.04,
        reachBias: -reach * 0.5,
      }),
      makeSyntheticClip({
        id: `ext-${s}-bh2h`,
        source,
        side: s % 2 === 0 ? 'near' : 'far',
        kind: 'ground',
        hand: 'backhand',
        twoHanded: true,
        fps,
        shoulderHeight: shH,
        reachBias: reach,
      }),
      makeSyntheticClip({
        id: `ext-${s}-slice`,
        source,
        side: 'near',
        kind: 'slice',
        hand: 'backhand',
        twoHanded: false,
        fps,
        shoulderHeight: shH - 0.03,
      })
    );
  }

  // Add poisoned ao-* and Sinner vs Rune Melbourne clips that MUST be excluded.
  clips.push(
    makeSyntheticClip({
      id: 'ao-01',
      source: 'Sinner vs Rune · Melbourne',
      side: 'near',
      kind: 'ground',
      hand: 'forehand',
      twoHanded: false,
      poison: true,
    }),
    makeSyntheticClip({
      id: 'custom-melbourne-id',
      source: 'Sinner vs Rune · Melbourne',
      side: 'far',
      kind: 'ground',
      hand: 'backhand',
      twoHanded: true,
      poison: true,
    }),
    makeSyntheticClip({
      id: 'ao-99',
      source: 'Other Source Label',
      side: 'near',
      kind: 'ground',
      hand: 'forehand',
      twoHanded: false,
      poison: true,
    })
  );

  return clips;
}

describe('train_strokes.py and applyStrokeModel end-to-end', () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'tennis-pov-stroke-model-'));
  const posesPath = path.join(tmpDir, 'poses.json');
  const modelPath = path.join(tmpDir, 'stroke-model.json');
  const dataset = buildSyntheticDataset();
  fs.writeFileSync(posesPath, JSON.stringify(dataset), 'utf8');

  execFileSync('python', ['analysis/train_strokes.py', '--input', posesPath, '--output', modelPath], {
    cwd: process.cwd(),
    stdio: 'pipe',
  });
  const model = JSON.parse(fs.readFileSync(modelPath, 'utf8'));

  after(() => {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  });

  it('excludes all ao-* and Sinner-Rune Melbourne clips and exposes clean trainingIds', () => {
    assert.ok(Array.isArray(model.trainingIds));
    assert.equal(model.trainingIds.length, 24);
    assert.equal(model.excludedCount, 3);
    assert.ok(!model.trainingIds.some((id) => id.startsWith('ao-')));
    assert.ok(!model.trainingIds.includes('custom-melbourne-id'));
    assert.ok(!model.sources.some((s) => /melbourne/i.test(s) || (/sinner/i.test(s) && /rune/i.test(s))));

    // Poisoned coordinates (42, -15) must not leak into any learned prior mean.
    for (const prior of Object.values(model.priors)) {
      for (const row of prior.mean) {
        for (const val of row) {
          assert.ok(Math.abs(val) < 2.0, `unexpected poisoned mean value: ${val}`);
        }
      }
    }
  });

  it('validates held-out source-grouped masked wrist CV better than linear and spline baselines', () => {
    const v = model.validation;
    assert.equal(v.nSources, 6);
    assert.ok(v.nWindows > 40);
    assert.ok(v.nMaskedFrames > 200);
    assert.equal(v.highConfMaxDriftCm, 0);
    assert.ok(
      v.modelMeanCm < v.linearMeanCm,
      `expected model (${v.modelMeanCm} cm) to beat linear (${v.linearMeanCm} cm)`
    );
    assert.ok(
      v.modelMeanCm < v.splineMeanCm,
      `expected model (${v.modelMeanCm} cm) to beat spline (${v.splineMeanCm} cm)`
    );
  });

  it('returns an unmutated copy when model is absent or invalid', () => {
    const clip = makeSyntheticClip({ id: 'q', source: 'unseen', hand: 'forehand' });
    const samples = clip.frames.map((f) => ({ ...f, t: f.t + 10.0 }));
    const snap = JSON.stringify(samples);
    const contacts = [{ t: 10.0, hand: 'forehand', kind: 'ground', twoHanded: false }];

    for (const badModel of [null, undefined, {}, { timeGrid: [0] }]) {
      const out = applyStrokeModel(samples, contacts, badModel, 'near');
      assert.notEqual(out, samples);
      assert.notEqual(out[0], samples[0]);
      assert.notEqual(out[0].rw, samples[0].rw);
      assert.deepEqual(out, samples);
    }
    assert.equal(JSON.stringify(samples), snap);
    assert.deepEqual(applyStrokeModel([], contacts, model, 'near'), []);
  });

  it('completes occluded and low-confidence wrists smoothly while protecting high-confidence detections', () => {
    const heldOut = makeSyntheticClip({
      id: 'unseen-match',
      source: 'Unseen Tournament',
      side: 'near',
      kind: 'ground',
      hand: 'forehand',
      twoHanded: false,
      shoulderHeight: 1.4,
      reachBias: 0.03,
    });

    const contactT = 12.5;
    const gtSamples = heldOut.frames.map((f) => ({ ...f, t: Number((f.t + contactT).toFixed(4)) }));
    const masked = gtSamples.map((f) => {
      const dt = f.t - contactT;
      const copy = {
        t: f.t,
        rw: [...f.rw],
        lw: [...f.lw],
        re: [...f.re],
        le: [...f.le],
        rs: [...f.rs],
        ls: [...f.ls],
      };
      // Occlude rw around contact [-0.14, +0.14] and inject a low-conf outlier at dt = -0.20
      if (dt >= -0.14 && dt <= 0.14) {
        copy.rw = [0, 0, 0];
      } else if (Math.abs(dt + 0.2) < 0.025) {
        copy.rw = [copy.rw[0] - 0.55, copy.rw[1] + 0.45, 0.15];
      }
      return copy;
    });

    // Build contacts via contactsFor() to verify exact integration contract.
    const tracks = {
      near: [
        [10.0, 0.0, 12.0, 0],
        [15.0, 0.0, 12.0, 0],
      ],
      far: [
        [10.0, 0.0, -12.0, 0],
        [15.0, 0.0, -12.0, 0],
      ],
      ball: [
        [12.0, 0.5, 11.2, 1.0],
        [13.0, 0.5, 11.2, 1.0],
      ],
    };
    const contacts = contactsFor(tracks, { near: [contactT], far: [] }, () => ({ dx: 0, dy: 0 }), [
      { t: contactT, side: 'near', hand: 'forehand', kind: 'ground', twoHanded: false },
    ]);

    const completed = applyStrokeModel(masked, contacts, model, 'near');
    assert.equal(completed.length, masked.length);

    let modErrSum = 0;
    let linErrSum = 0;
    let maskedCount = 0;
    const preAnchor = gtSamples.find((s) => Math.abs(s.t - (contactT - 0.24)) < 0.025);
    const postAnchor = gtSamples.find((s) => Math.abs(s.t - (contactT + 0.2)) < 0.025);

    for (let i = 0; i < gtSamples.length; i++) {
      const s = completed[i];
      const gt = gtSamples[i];
      const raw = masked[i];
      assert.equal(s.t, gt.t);
      for (const k of JOINT_KEYS) {
        assert.equal(s[k].length, 3);
        assert.ok(s[k].every(Number.isFinite));
        assert.ok(s[k][2] >= 0 && s[k][2] <= 1);
      }

      // High-confidence detections (c >= 0.80) must be preserved identically.
      if (raw.rw[2] >= 0.8) {
        assert.deepEqual(s.rw, raw.rw);
      }

      // Occluded/low-confidence wrist frames must be completed cleanly and beat linear baseline.
      const dt = gt.t - contactT;
      if (dt >= -0.14 && dt <= 0.14) {
        assert.ok(s.rw[2] >= 0.35, `expected meaningful completed confidence, got ${s.rw[2]}`);
        const modErr = Math.hypot(s.rw[0] - gt.rw[0], s.rw[1] - gt.rw[1]);
        const u = (gt.t - preAnchor.t) / (postAnchor.t - preAnchor.t);
        const linR = preAnchor.rw[0] + (postAnchor.rw[0] - preAnchor.rw[0]) * u;
        const linH = preAnchor.rw[1] + (postAnchor.rw[1] - preAnchor.rw[1]) * u;
        const linErr = Math.hypot(linR - gt.rw[0], linH - gt.rw[1]);
        modErrSum += modErr;
        linErrSum += linErr;
        maskedCount++;
      }
    }

    assert.ok(maskedCount >= 5);
    assert.ok(
      modErrSum < linErrSum * 0.75,
      `expected >=25% improvement over linear baseline: model=${(modErrSum / maskedCount).toFixed(3)} vs linear=${(linErrSum / maskedCount).toFixed(3)}`
    );

    // Output must pass cleanly into prepareArmTrack with smooth 50fps trajectory.
    const trackFn = prepareArmTrack(completed, contacts.near);
    let prev = null;
    for (let t = contactT - 0.45; t <= contactT + 0.45; t += 0.02) {
      const cur = trackFn(t);
      assert.ok(cur.rw.every(Number.isFinite));
      if (prev) {
        const step = Math.hypot(cur.rw[0] - prev.rw[0], cur.rw[1] - prev.rw[1]);
        assert.ok(step < 0.08, `unexpected wrist discontinuity ${step.toFixed(4)} m at t=${t.toFixed(2)}`);
      }
      prev = cur;
    }
  });

  it('handles overlapping contacts and preserves order on unsorted samples', () => {
    const clipA = makeSyntheticClip({ id: 'a', source: 'x', hand: 'forehand' });
    const clipB = makeSyntheticClip({ id: 'b', source: 'x', hand: 'backhand', twoHanded: true });
    const samples = [
      ...clipA.frames.slice(0, 12).map((f) => ({ ...f, t: Number((f.t + 5.0).toFixed(4)) })),
      ...clipB.frames.slice(10).map((f) => ({ ...f, t: Number((f.t + 5.45).toFixed(4)) })),
    ];
    samples[6].rw = [0, 0, 0];
    samples[15].lw = [0, 0, 0];

    const reversed = samples.slice().reverse();
    const contacts = [
      { t: 5.0, hand: 'forehand', kind: 'ground', twoHanded: false },
      { t: 5.45, hand: 'backhand', kind: 'ground', twoHanded: true },
    ];
    const outRev = applyStrokeModel(reversed, contacts, model, 'near');
    assert.equal(outRev.length, reversed.length);
    for (let i = 0; i < reversed.length; i++) {
      assert.equal(outRev[i].t, reversed[i].t);
      for (const k of JOINT_KEYS) {
        assert.ok(outRev[i][k].every(Number.isFinite));
      }
    }
  });

  it('rejects low/medium-confidence temporal glitches while preserving clean strong observations', () => {
    const heldOut = makeSyntheticClip({
      id: 'gating-check',
      source: 'Unseen Tournament',
      side: 'near',
      kind: 'ground',
      hand: 'forehand',
      twoHanded: false,
      shoulderHeight: 1.36,
      reachBias: 0.02,
    });
    const contactT = 8.0;
    const gtSamples = heldOut.frames.map((f) => ({ ...f, t: Number((f.t + contactT).toFixed(4)) }));
    const contacts = [{ t: contactT, hand: 'forehand', kind: 'ground', twoHanded: false }];

    // 1. Clean medium-confidence (c = 0.68) and high-confidence (c = 0.88) samples must stay preserved.
    const cleanMid = gtSamples.map((f) => ({
      ...f,
      rw: [f.rw[0], f.rw[1], Math.abs(f.t - contactT) <= 0.25 ? 0.68 : f.rw[2]],
    }));
    const cleanOut = applyStrokeModel(cleanMid, contacts, model, 'near');
    for (let i = 0; i < cleanMid.length; i++) {
      assert.ok(
        Math.hypot(cleanOut[i].rw[0] - cleanMid[i].rw[0], cleanOut[i].rw[1] - cleanMid[i].rw[1]) < 1e-6,
        `expected clean c=${cleanMid[i].rw[2]} wrist to be preserved`
      );
    }

    // 2. Single-frame non-reach glitch at c=0.65 near contact must be attenuated and repaired.
    const glitchIdx = gtSamples.findIndex((f) => Math.abs(f.t - contactT) < 0.025);
    const singleGlitch = gtSamples.map((f, idx) =>
      idx === glitchIdx
        ? { ...f, rw: [f.rw[0] + 0.35, f.rw[1] - 0.25, 0.65] }
        : { ...f, rw: [...f.rw] }
    );
    const singleOut = applyStrokeModel(singleGlitch, contacts, model, 'near');
    const rawErr = Math.hypot(
      singleGlitch[glitchIdx].rw[0] - gtSamples[glitchIdx].rw[0],
      singleGlitch[glitchIdx].rw[1] - gtSamples[glitchIdx].rw[1]
    );
    const fixedErr = Math.hypot(
      singleOut[glitchIdx].rw[0] - gtSamples[glitchIdx].rw[0],
      singleOut[glitchIdx].rw[1] - gtSamples[glitchIdx].rw[1]
    );
    assert.ok(
      fixedErr < rawErr * 0.4,
      `expected single glitch err (${fixedErr.toFixed(3)}m) < 40% of raw (${rawErr.toFixed(3)}m)`
    );

    // 3. Multi-frame low-confidence glitch burst (c=0.35) must be repaired.
    const burstMasked = gtSamples.map((f) => {
      const dt = f.t - contactT;
      if (dt >= -0.08 && dt <= 0.08) {
        return { ...f, rw: [f.rw[0] + 0.3, f.rw[1] - 0.2, 0.35] };
      }
      return { ...f, rw: [...f.rw] };
    });
    const burstOut = applyStrokeModel(burstMasked, contacts, model, 'near');
    for (let i = 0; i < gtSamples.length; i++) {
      const dt = gtSamples[i].t - contactT;
      if (dt >= -0.08 && dt <= 0.08) {
        const err = Math.hypot(burstOut[i].rw[0] - gtSamples[i].rw[0], burstOut[i].rw[1] - gtSamples[i].rw[1]);
        assert.ok(err < 0.2, `expected burst frame dt=${dt} repaired (<0.20m), got ${err.toFixed(3)}m`);
      }
    }
  });

  it('calibrates lower confidence deep in occlusion gaps and improves masked wrist over Python baseline', () => {
    const clip = makeSyntheticClip({
      id: 'parity-check',
      source: 'Unseen Parity',
      side: 'near',
      kind: 'ground',
      hand: 'forehand',
      twoHanded: false,
      shoulderHeight: 1.34,
    });
    const maskedFrames = clip.frames.map((f) => ({
      ...f,
      rw: f.t >= -0.2 && f.t <= 0.2 ? [0, 0, 0] : [...f.rw],
    }));

    const jsOut = applyStrokeModel(
      maskedFrames,
      [{ t: 0, hand: 'forehand', kind: 'ground', twoHanded: false }],
      model,
      'near'
    );

    // Gap center confidence should be lower than gap edge confidence near observed anchors.
    const edgeSample = jsOut.find((f) => f.t >= -0.2 && Math.abs(f.t + 0.18) < 0.025);
    const centerSample = jsOut.find((f) => Math.abs(f.t) < 0.025);
    assert.ok(edgeSample && centerSample);
    assert.ok(
      centerSample.rw[2] < edgeSample.rw[2],
      `expected center conf (${centerSample.rw[2].toFixed(3)}) < edge conf (${edgeSample.rw[2].toFixed(3)})`
    );
    assert.ok(edgeSample.rw[2] < 0.8 && centerSample.rw[2] >= 0.35);

    // Unmasked joints inside untapered region (|t| <= 0.40) match Python complete_clip_window,
    // while masked rw beats linear interpolation across the 400ms gap.
    const pyScript = [
      'import json, sys',
      'sys.path.insert(0, "analysis")',
      'import train_strokes as ts',
      `model = json.load(open(${JSON.stringify(modelPath)}))`,
      `frames = json.loads(${JSON.stringify(JSON.stringify(maskedFrames))})`,
      'contact = {"t": 0.0, "kind": "ground", "hand": "forehand", "twoHanded": False}',
      'pos, conf = ts.complete_clip_window(frames, contact, model)',
      'print(json.dumps({"pos": pos.tolist(), "conf": conf.tolist()}))',
    ].join('\n');
    const pyRes = JSON.parse(execFileSync('python', ['-c', pyScript], { cwd: process.cwd(), encoding: 'utf8' }));
    const preA = clip.frames.find((f) => f.t < -0.2 && Math.abs(f.t + 0.22) < 0.025);
    const postA = clip.frames.find((f) => f.t > 0.2 && Math.abs(f.t - 0.22) < 0.025);
    let jsMaskedErr = 0;
    let linMaskedErr = 0;
    let maskedN = 0;
    for (let i = 0; i < maskedFrames.length; i++) {
      if (Math.abs(maskedFrames[i].t) > 0.4) continue;
      if (maskedFrames[i].t >= -0.2 && maskedFrames[i].t <= 0.2) {
        const gt = clip.frames[i];
        const u = (gt.t - preA.t) / (postA.t - preA.t);
        const lr = preA.rw[0] + (postA.rw[0] - preA.rw[0]) * u;
        const lh = preA.rw[1] + (postA.rw[1] - preA.rw[1]) * u;
        jsMaskedErr += Math.hypot(jsOut[i].rw[0] - gt.rw[0], jsOut[i].rw[1] - gt.rw[1]);
        linMaskedErr += Math.hypot(lr - gt.rw[0], lh - gt.rw[1]);
        maskedN++;
      }
      for (let j = 1; j < JOINT_KEYS.length; j++) {
        const k = JOINT_KEYS[j];
        assert.ok(Math.abs(jsOut[i][k][0] - pyRes.pos[i][2 * j]) < 1e-5, `r mismatch at i=${i}, ${k}`);
        assert.ok(Math.abs(jsOut[i][k][1] - pyRes.pos[i][2 * j + 1]) < 1e-5, `h mismatch at i=${i}, ${k}`);
        assert.ok(Math.abs(jsOut[i][k][2] - pyRes.conf[i][j]) < 1e-5, `c mismatch at i=${i}, ${k}`);
      }
    }
    assert.ok(maskedN >= 9);
    assert.ok(
      jsMaskedErr < linMaskedErr * 0.75,
      `expected bridged rw error (${(jsMaskedErr / maskedN).toFixed(4)}m) < 75% of linear (${(linMaskedErr / maskedN).toFixed(4)}m)`
    );
  });

  it('uses same-player observed movement across longer contiguous gaps and occluded elbows', () => {
    const peerA = makeSyntheticClip({
      id: 'rally-peer-a',
      source: 'Unseen Rally',
      side: 'near',
      kind: 'ground',
      hand: 'forehand',
      twoHanded: false,
      shoulderHeight: 1.42,
      reachBias: 0.14,
      heightBias: 0.08,
    });
    const peerB = makeSyntheticClip({
      id: 'rally-peer-b',
      source: 'Unseen Rally',
      side: 'near',
      kind: 'ground',
      hand: 'forehand',
      twoHanded: false,
      shoulderHeight: 1.42,
      reachBias: 0.14,
      heightBias: 0.08,
    });
    const target = makeSyntheticClip({
      id: 'rally-target',
      source: 'Unseen Rally',
      side: 'near',
      kind: 'ground',
      hand: 'forehand',
      twoHanded: false,
      shoulderHeight: 1.42,
      reachBias: 0.14,
      heightBias: 0.08,
    });

    const shiftFrames = (frames, offsetT) =>
      frames.map((f) => ({
        t: Number((f.t + offsetT).toFixed(4)),
        rw: [...f.rw],
        lw: [...f.lw],
        re: [...f.re],
        le: [...f.le],
        rs: [...f.rs],
        ls: [...f.ls],
      }));

    const gtTarget = shiftFrames(target.frames, 10.0);
    const rallyFull = [
      ...shiftFrames(peerA.frames, 4.0),
      ...gtTarget,
      ...shiftFrames(peerB.frames, 16.0),
    ];
    const rallyContacts = [
      { t: 4.0, hand: 'forehand', kind: 'ground', twoHanded: false },
      { t: 10.0, hand: 'forehand', kind: 'ground', twoHanded: false },
      { t: 16.0, hand: 'forehand', kind: 'ground', twoHanded: false },
    ];

    // 1. Contiguous 11-frame (440ms) wrist gap at target contact [9.80, 10.20].
    const longMasked = rallyFull.map((f) =>
      f.t >= 9.8 && f.t <= 10.2 ? { ...f, rw: [0, 0, 0] } : { ...f, rw: [...f.rw] }
    );
    const singleOnly = applyStrokeModel(
      longMasked.filter((f) => f.t >= 9.4 && f.t <= 10.6),
      [rallyContacts[1]],
      model,
      'near'
    );
    const rallyOut = applyStrokeModel(longMasked, rallyContacts, model, 'near');

    let rallyErr = 0;
    let singleErr = 0;
    let gapCount = 0;
    for (let i = 0; i < rallyFull.length; i++) {
      const f = rallyFull[i];
      if (f.t < 9.4 || f.t > 10.6) continue;
      if (longMasked[i].rw[2] >= 0.8) {
        assert.deepEqual(rallyOut[i].rw, longMasked[i].rw);
      }
      if (f.t >= 9.8 && f.t <= 10.2) {
        rallyErr += Math.hypot(rallyOut[i].rw[0] - f.rw[0], rallyOut[i].rw[1] - f.rw[1]);
        const sMatch = singleOnly.find((s) => Math.abs(s.t - f.t) < 1e-6);
        singleErr += Math.hypot(sMatch.rw[0] - f.rw[0], sMatch.rw[1] - f.rw[1]);
        gapCount++;
      }
    }
    assert.equal(gapCount, 10);
    assert.ok(
      rallyErr <= singleErr + 1e-4 && rallyErr / gapCount < 0.08,
      `expected rally 10-frame wrist MAE (${(rallyErr / gapCount).toFixed(3)}m) <= single (${(singleErr / gapCount).toFixed(3)}m) and <0.08m`
    );

    // 2. Contiguous 6-frame (240ms) gap with BOTH rw and re occluded.
    const bothMasked = rallyFull.map((f) =>
      f.t >= 9.88 && f.t <= 10.12 ? { ...f, rw: [0, 0, 0], re: [0, 0, 0] } : { ...f, rw: [...f.rw], re: [...f.re] }
    );
    const bothOut = applyStrokeModel(bothMasked, rallyContacts, model, 'near');
    let bothErr = 0;
    let bothN = 0;
    for (let i = 0; i < rallyFull.length; i++) {
      const f = rallyFull[i];
      if (f.t >= 9.88 && f.t <= 10.12) {
        bothErr += Math.hypot(bothOut[i].rw[0] - f.rw[0], bothOut[i].rw[1] - f.rw[1]);
        bothN++;
      }
    }
    assert.equal(bothN, 6);
    assert.ok(bothErr / bothN < 0.1, `expected rw+re 6-frame gap MAE < 0.10m, got ${(bothErr / bothN).toFixed(3)}m`);
  });

  it('improves contiguous longer gaps on corrected.json while preserving high-confidence observations and contacts', () => {
    const data = JSON.parse(fs.readFileSync('corrected.json', 'utf8').replace(/^\uFEFF/, ''));
    const deployed = JSON.parse(fs.readFileSync('stroke-model.json', 'utf8'));
    const contacts = contactsFor(
      data,
      data.hits,
      (side, t) => ({
        dx: (() => {
          const track = data[side + 'Head'];
          const idx = track.findIndex((p) => p[0] >= t);
          return idx <= 0 ? track[0][1] : track[idx][1];
        })(),
      }),
      data.strokes
    );

    for (const side of ['near', 'far']) {
      const orig = data.arms[side];
      const completed = applyStrokeModel(structuredClone(orig), structuredClone(contacts[side]), deployed, side);
      for (let i = 0; i < orig.length; i++) {
        for (const k of JOINT_KEYS) {
          if (orig[i][k][2] >= 0.8) {
            assert.deepEqual(completed[i][k], orig[i][k]);
          }
        }
      }
    }

    // Check 9-frame (360ms) contiguous wrist gaps across groundstroke contact windows.
    let baseSum = 0;
    let modelSum = 0;
    let count = 0;
    for (const side of ['near', 'far']) {
      const orig = data.arms[side];
      const sideContacts = contacts[side];
      for (const c of sideContacts) {
        if (c.kind !== 'ground') continue;
        let mid = 0;
        let best = Infinity;
        for (let i = 0; i < orig.length; i++) {
          const d = Math.abs(orig[i].t - c.t);
          if (d < best) { best = d; mid = i; }
        }
        const lo = Math.max(0, mid - 4);
        const hi = Math.min(orig.length - 1, mid + 4);
        const masked = orig.map((p, i) =>
          i >= lo && i <= hi
            ? { t: p.t, rw: [0, 0, 0], lw: [0, 0, 0], re: [...p.re], le: [...p.le], rs: [...p.rs], ls: [...p.ls] }
            : { t: p.t, rw: [...p.rw], lw: [...p.lw], re: [...p.re], le: [...p.le], rs: [...p.rs], ls: [...p.ls] }
        );
        const baseTrack = prepareArmTrack(structuredClone(masked), structuredClone(sideContacts));
        const completed = applyStrokeModel(structuredClone(masked), structuredClone(sideContacts), deployed, side);
        const modelTrack = prepareArmTrack(completed, structuredClone(sideContacts));
        for (let i = lo; i <= hi; i++) {
          for (const w of ['rw', 'lw']) {
            const gt = orig[i][w];
            if (gt[2] < 0.55) continue;
            const bp = baseTrack(orig[i].t)[w];
            const mp = modelTrack(orig[i].t)[w];
            baseSum += Math.hypot(bp[0] - gt[0], bp[1] - gt[1]) * 100;
            modelSum += Math.hypot(mp[0] - gt[0], mp[1] - gt[1]) * 100;
            count++;
          }
        }
      }
    }
    const baseMae = baseSum / count;
    const modelMae = modelSum / count;
    assert.ok(count > 350);
    assert.ok(
      modelMae < baseMae * 0.65,
      `expected 9-frame contact gap MAE (${modelMae.toFixed(2)}cm) < 65% of baseline (${baseMae.toFixed(2)}cm)`
    );
  });
});
