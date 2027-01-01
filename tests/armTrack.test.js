import assert from 'node:assert/strict';
import fs from 'node:fs';
import { describe, it } from 'node:test';
import * as THREE from 'three';
import {
  EYE_HEIGHT,
  SWING_DRIVE_S,
  SWING_END_S,
  SWING_FOLLOW_S,
  SWING_PREP_S,
  evaluatePlayerArmPose,
} from '../src/armPose.js';
import { prepareArmTrack } from '../src/armTrack.js';
import { contactsFor, sample } from '../src/model.js';

const JOINT_KEYS = ['rw', 'lw', 're', 'le', 'rs', 'ls'];

function clamp(v, lo, hi) {
  return Math.min(hi, Math.max(lo, v));
}

function smoothstep(e0, e1, x) {
  const u = clamp((x - e0) / (e1 - e0), 0, 1);
  return u * u * (3 - 2 * u);
}

function classifyPhase(dt) {
  if (dt < -SWING_PREP_S || dt > SWING_END_S) return { phase: 'ready', amount: 0 };
  if (dt < -SWING_DRIVE_S) return { phase: 'prep', amount: smoothstep(-SWING_PREP_S, -SWING_DRIVE_S, dt) };
  if (dt <= 0) return { phase: 'drive', amount: clamp((dt + SWING_DRIVE_S) / SWING_DRIVE_S, 0, 1) };
  if (dt <= SWING_FOLLOW_S) return { phase: 'follow', amount: clamp(dt / SWING_FOLLOW_S, 0, 1) };
  return { phase: 'recover', amount: smoothstep(SWING_FOLLOW_S, SWING_END_S, dt) };
}

// Local swing state evaluator mirroring scene.js for independent armPose/armTrack verification.
function evalSwingState(contacts, t) {
  const inWindow = [];
  for (let i = 0; i < contacts.length; i++) {
    const dt = t - contacts[i].t;
    if (dt >= -SWING_PREP_S && dt <= SWING_END_S) {
      inWindow.push({ contact: contacts[i], dt });
    }
  }
  if (inWindow.length === 0) {
    return { active: false, dt: 0, phase: 'ready', amount: 0, contact: null, blendNext: null };
  }
  let primary = inWindow[0];
  let secondary = null;
  let blend = 0;
  if (inWindow.length >= 2) {
    let idx = 0;
    for (let i = 0; i < inWindow.length - 1; i++) {
      if (t >= inWindow[i].contact.t && t <= inWindow[i + 1].contact.t) {
        idx = i;
        break;
      }
      if (Math.abs(inWindow[i + 1].dt) < Math.abs(inWindow[idx].dt)) idx = i;
    }
    const a = inWindow[idx];
    const b = inWindow[idx + 1];
    const gap = Math.max(1e-4, b.contact.t - a.contact.t);
    let bs = Math.max(a.contact.t + Math.min(0.08, gap * 0.15), b.contact.t - SWING_PREP_S);
    let be = Math.min(b.contact.t - Math.min(0.14, gap * 0.25), a.contact.t + SWING_END_S);
    if (bs >= be) {
      bs = a.contact.t + gap * 0.4;
      be = a.contact.t + gap * 0.6;
    }
    blend = smoothstep(bs, be, t);
    if (blend <= 0) primary = a;
    else if (blend >= 1) {
      primary = b;
      blend = 0;
    } else {
      primary = a;
      secondary = b;
    }
  }
  const pInfo = classifyPhase(primary.dt);
  const sInfo = secondary ? classifyPhase(secondary.dt) : null;
  return {
    active: true,
    dt: primary.dt,
    hand: primary.contact.hand,
    kind: primary.contact.kind,
    twoHanded: primary.contact.twoHanded,
    phase: pInfo.phase,
    amount: pInfo.amount,
    contact: primary.contact,
    blendNext: secondary
      ? {
          contact: secondary.contact,
          dt: secondary.dt,
          hand: secondary.contact.hand,
          kind: secondary.contact.kind,
          twoHanded: secondary.contact.twoHanded,
          phase: sInfo.phase,
          amount: sInfo.amount,
          blend,
        }
      : null,
  };
}

describe('prepareArmTrack reconstruction properties', () => {
  it('returns valid arms.json triples and handles empty, single, unsorted, duplicate, and out-of-range inputs', () => {
    const emptyFn = prepareArmTrack([], []);
    const emptySample = emptyFn(2.5);
    assert.equal(emptySample.t, 2.5);
    for (const k of JOINT_KEYS) {
      assert.deepEqual(emptySample[k], [0, 0, 0]);
    }

    const singleFn = prepareArmTrack([
      { t: 1.0, rw: [0.3, 1.1, 0.9], lw: [-0.2, 1.0, 0.8], re: [0.2, 1.0, 0.9], le: [-0.2, 1.0, 0.9], rs: [0.2, 1.3, 0.95], ls: [-0.2, 1.3, 0.95] },
    ]);
    assert.deepEqual(singleFn(4.0).rw, [0.3, 1.1, 0.9]);
    assert.equal(singleFn(4.0).t, 4.0);

    // Unsorted + duplicate timestamps should not mutate caller input or produce NaN.
    const raw = [
      { t: 0.08, rw: [0.3, 1.0, 0.9], lw: [0, 0, 0], re: [0.2, 1.0, 0.9], le: [0, 0, 0], rs: [0.2, 1.3, 0.9], ls: [-0.2, 1.3, 0.9] },
      { t: 0.0, rw: [0.1, 1.0, 0.9], lw: [0, 0, 0], re: [0.1, 1.0, 0.9], le: [0, 0, 0], rs: [0.2, 1.3, 0.9], ls: [-0.2, 1.3, 0.9] },
      { t: 0.04, rw: [0.2, 1.0, 0.4], lw: [0, 0, 0], re: [0.15, 1.0, 0.9], le: [0, 0, 0], rs: [0.2, 1.3, 0.9], ls: [-0.2, 1.3, 0.9] },
      { t: 0.04, rw: [0.2, 1.0, 0.9], lw: [0, 0, 0], re: [0.15, 1.0, 0.9], le: [0, 0, 0], rs: [0.2, 1.3, 0.9], ls: [-0.2, 1.3, 0.9] },
    ];
    const snapshot = JSON.stringify(raw);
    const fn = prepareArmTrack(raw, []);
    assert.equal(JSON.stringify(raw), snapshot);
    for (const t of [-1, 0, 0.02, 0.04, 0.06, 0.08, 5, NaN]) {
      const s = fn(t);
      assert.ok(Number.isFinite(s.t));
      assert.deepEqual(s.lw, [0, 0, 0]);
      for (const k of JOINT_KEYS) {
        assert.equal(s[k].length, 3);
        assert.ok(s[k].every(Number.isFinite));
      }
    }
  });

  it('reconstructs fast swings without phase lag and preserves peak amplitude', () => {
    const contactT = 2.0;
    const samples = [];
    for (let i = 0; i <= 100; i++) {
      const t = i * 0.04;
      const dt = t - contactT;
      // Sharp fast 120ms wrist whip peaking at t = 2.00 s
      const whip = Math.exp(-0.5 * (dt / 0.08) ** 2);
      const rwR = 0.1 + 0.55 * whip;
      const rwH = 0.95 + 0.35 * whip;
      samples.push({
        t,
        rw: [rwR, rwH, 0.95],
        lw: [-0.2, 1.0, 0.95],
        re: [0.15 + 0.25 * whip, 1.05, 0.95],
        le: [-0.25, 1.1, 0.95],
        rs: [0.2, 1.35, 0.98],
        ls: [-0.2, 1.35, 0.98],
      });
    }
    const trackFn = prepareArmTrack(samples, [{ t: contactT, right: 0.65, forward: 0.55, height: 1.3, hand: 'forehand', kind: 'ground', twoHanded: false }]);

    // Peak must occur at contactT (zero lag) and retain >96% of peak excursion.
    let bestT = -1;
    let bestR = -Infinity;
    for (let t = 1.6; t <= 2.4; t += 0.005) {
      const s = trackFn(t);
      if (s.rw[0] > bestR) {
        bestR = s.rw[0];
        bestT = t;
      }
    }
    assert.ok(Math.abs(bestT - contactT) <= 0.01, `expected zero lag at ${contactT}, peaked at ${bestT}`);
    assert.ok(bestR > 0.63, `fast swing peak flattened: got ${bestR.toFixed(3)} vs 0.650`);
  });

  it('uses confidence to suppress spikes and bridge short dropouts while decaying long unobserved gaps', () => {
    const samples = [];
    for (let i = 0; i <= 100; i++) {
      const t = i * 0.04;
      const baseR = 0.15 + 0.05 * Math.sin(t * 2);
      const baseH = 1.0 + 0.04 * Math.cos(t * 2);
      let rw = [baseR, baseH, 0.95];
      // Single-frame outlier spike outside swing
      if (i === 20) rw = [0.65, 1.45, 0.9];
      // Short 2-frame dropout (0.08 s)
      if (i === 40 || i === 41) rw = [0, 0, 0];
      // Long 1.0 s unobserved gap (indices 60..84)
      if (i >= 60 && i <= 84) rw = [0, 0, 0];
      samples.push({
        t,
        rw,
        lw: [-0.2, 1.0, 0.95],
        re: [0.15, 1.05, 0.95],
        le: [-0.22, 1.08, 0.95],
        rs: [0.2, 1.35, 0.98],
        ls: [-0.2, 1.35, 0.98],
      });
    }
    const trackFn = prepareArmTrack(samples, []);

    // Outlier at t = 0.80 s (i=20) is attenuated near base trajectory.
    const atSpike = trackFn(0.8);
    assert.ok(Math.abs(atSpike.rw[0] - (0.15 + 0.05 * Math.sin(1.6))) < 0.06, `spike leaked: rw.r=${atSpike.rw[0]}`);

    // Short 2-frame dropout at t = 1.62 s stays smooth and retains high reconstructed confidence.
    const atShortGap = trackFn(1.62);
    assert.ok(Math.abs(atShortGap.rw[0] - (0.15 + 0.05 * Math.sin(3.24))) < 0.04);
    assert.ok(atShortGap.rw[2] > 0.75, `short gap confidence dropped too low: ${atShortGap.rw[2]}`);

    // Middle of 1.0 s missing gap (t = 2.88 s) decays confidence down toward 0.
    const atLongGap = trackFn(2.88);
    assert.ok(atLongGap.rw[2] < 0.15, `expected low confidence in long unobserved gap, got ${atLongGap.rw[2]}`);

    // Continuous at 50fps sub-frames with no velocity jumps at 25fps knots.
    let prev = null;
    for (let t = 0.2; t <= 2.2; t += 0.02) {
      const cur = trackFn(t);
      if (prev) {
        const step = Math.hypot(cur.rw[0] - prev.rw[0], cur.rw[1] - prev.rw[1]);
        assert.ok(step < 0.025, `discontinuous rw step ${step.toFixed(4)} m at t=${t.toFixed(2)}`);
      }
      prev = cur;
    }
  });
});

describe('50fps verification on actual arms.json and corrected.json', () => {
  it('reduces racket angular jitter and contact snapping while keeping exact contact, wrist fidelity, and zero clipping', () => {
    const corr = JSON.parse(fs.readFileSync(new URL('../corrected.json', import.meta.url), 'utf8'));
    const armsFile = JSON.parse(fs.readFileSync(new URL('../arms.json', import.meta.url), 'utf8'));
    const headAt = (side, t) => {
      const [dx, dy] = sample(corr[`${side}Head`], t);
      return { dx, dy };
    };
    const contacts = contactsFor(corr, corr.hits, headAt, corr.strokes);
    const eye = new THREE.Vector3(0, EYE_HEIGHT, 0);

    for (const side of ['near', 'far']) {
      const sign = side === 'near' ? 1 : -1;
      const rawMap = new Map(armsFile[side].map((p) => [Math.round(p.t * 25), p]));
      const trackFn = prepareArmTrack(armsFile[side], contacts[side]);

      // 1. Exact string contact coincidence across all contacts in both FP and 3P.
      for (const c of contacts[side]) {
        const player = sample(corr[side], c.t);
        const ball = sample(corr.ball, c.t, 0, true);
        const head = headAt(side, c.t);
        const sw = evalSwingState(contacts[side], c.t);
        const arm = trackFn(c.t);
        for (const firstPerson of [true, false]) {
          const p = evaluatePlayerArmPose(sw, head.dy, c.t, arm, { firstPerson }).facePos;
          const miss = Math.hypot(
            player[0] + head.dx + sign * p.x - ball[0],
            head.dy + p.y - ball[2],
            player[1] + sign * p.z - ball[1]
          );
          assert.ok(miss < 1e-6, `${side} at t=${c.t} (fp=${firstPerson}) missed contact by ${miss} m`);
        }
      }

      // 2. Compare 50fps pose smoothness, grip continuity, clipping, and wrist fidelity.
      const dt = 0.02;
      const t0 = armsFile[side][0].t;
      const t1 = armsFile[side].at(-1).t;

      let prevPose = null;
      let prevVel = null;
      const quatSteps = [];
      let maxAccel = 0;
      let maxLeftStep = 0;
      let baselineSwingWristErr = 0;
      let fittedSwingWristErr = 0;
      let swingWristFrames = 0;

      for (let t = t0; t <= t1 + 1e-6; t += dt) {
        const head = headAt(side, t);
        const sw = evalSwingState(contacts[side], t);
        const arm = trackFn(t);
        const pose = evaluatePlayerArmPose(sw, head.dy, t, arm, { firstPerson: true });

        // Zero head/camera clipping
        for (const [label, pt] of [
          ['facePos', pose.facePos],
          ['rightWrist', pose.rightWrist],
          ['leftWrist', pose.leftWrist],
          ['rightElbow', pose.rightElbow],
          ['leftElbow', pose.leftElbow],
        ]) {
          const dist = pt.distanceTo(eye);
          assert.ok(dist >= 0.22, `${side} ${label} clipped eye sphere (${dist.toFixed(3)} m) at t=${t.toFixed(2)}`);
        }

        // Wrist fidelity against high-confidence raw tracker in swing windows
        if (Math.abs(t * 25 - Math.round(t * 25)) < 1e-4) {
          const raw = rawMap.get(Math.round(t * 25));
          if (raw && raw.rw[2] > 0.5 && sw.active) {
            const procPose = evaluatePlayerArmPose(sw, head.dy, t, null, { firstPerson: true });
            baselineSwingWristErr += Math.hypot(procPose.rightWrist.x - raw.rw[0], procPose.rightWrist.y + head.dy - raw.rw[1]);
            fittedSwingWristErr += Math.hypot(pose.rightWrist.x - raw.rw[0], pose.rightWrist.y + head.dy - raw.rw[1]);
            swingWristFrames++;
          }
        }

        if (prevPose) {
          const qDeg = (pose.faceQuat.angleTo(prevPose.faceQuat) * 180) / Math.PI;
          quatSteps.push(qDeg);
          const lStep = Math.abs(pose.leftOnRacket - prevPose.leftOnRacket);
          if (lStep > maxLeftStep) maxLeftStep = lStep;
          const vel = pose.facePos.clone().sub(prevPose.facePos).divideScalar(dt);
          if (prevVel) {
            const accel = vel.distanceTo(prevVel) / dt;
            if (accel > maxAccel) maxAccel = accel;
          }
          prevVel = vel;
        }
        prevPose = pose;
      }

      quatSteps.sort((a, b) => a - b);
      const meanQuatDeg = quatSteps.reduce((s, v) => s + v, 0) / quatSteps.length;
      const p99QuatDeg = quatSteps[Math.floor(quatSteps.length * 0.99)];
      const maxQuatDeg = quatSteps.at(-1);

      assert.ok(meanQuatDeg < 4.0, `${side} mean angular step too high: ${meanQuatDeg.toFixed(2)} deg`);
      assert.ok(p99QuatDeg < 26.0, `${side} p99 angular step too high: ${p99QuatDeg.toFixed(2)} deg`);
      assert.ok(maxQuatDeg < 55.0, `${side} max angular jump too high: ${maxQuatDeg.toFixed(2)} deg`);
      assert.ok(maxAccel < 800, `${side} max racket acceleration too high: ${maxAccel.toFixed(1)} m/s^2`);
      assert.ok(maxLeftStep < 0.5, `${side} abrupt leftOnRacket snap: ${maxLeftStep.toFixed(3)}`);
      assert.ok(
        swingWristFrames > 100 && fittedSwingWristErr < baselineSwingWristErr * 0.55,
        `${side} wrist fidelity did not improve strongly over procedural baseline`
      );
    }
  });
});
