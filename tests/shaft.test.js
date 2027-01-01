import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { chromium } from 'playwright';
import * as THREE from 'three';
import { createServer } from 'vite';
import {
  EYE_HEIGHT,
  RACKET_FACE_OFFSET_Y,
  evaluatePlayerArmPose,
} from '../src/armPose.js';
import {
  computePovPose,
  computeSwingState,
  evaluateFirstPersonPose,
  normalizeState,
} from '../src/scene.js';
import { prepareShaft } from '../src/shaft.js';

function shaftAxisFromQuat(quat) {
  return new THREE.Vector3(0, 1, 0).applyQuaternion(quat).normalize();
}

function angleDeg(a, b) {
  return (a.angleTo(b) * 180) / Math.PI;
}

function projAngleDeg(axis3, shaft2) {
  const len = Math.hypot(axis3.x, axis3.y);
  if (len < 1e-6) return 0;
  const dot = Math.min(1, Math.max(-1, (axis3.x * shaft2.right + axis3.y * shaft2.up) / len));
  return (Math.acos(dot) * 180) / Math.PI;
}

describe('prepareShaft signal reconstruction and robustness', () => {
  it('handles absent, malformed, unsorted, duplicate, and non-unit inputs without mutating caller data', () => {
    for (const empty of [null, undefined, [], [{ t: 1.0, right: 0, up: 0, confidence: 0.9 }], [{ t: 1.0, right: 0.6, up: 0.8, confidence: 0 }]]) {
      const fn = prepareShaft(empty);
      assert.equal(fn(1.0), null);
      assert.equal(fn(NaN), null);
    }

    const raw = [
      { t: 1.08, right: 3, up: 4, confidence: 0.9 },
      { t: 1.0, right: 0.6, up: 0.8, confidence: 0.9 },
      { t: 1.04, right: 0.6, up: 0.8, confidence: 0.3 },
      { t: 1.04, right: 6, up: 8, confidence: 0.95 },
      { t: 1.04, right: NaN, up: 1, confidence: 0.9 },
    ];
    const snapshot = JSON.stringify(raw);
    const fn = prepareShaft(raw);
    assert.equal(JSON.stringify(raw), snapshot);

    const out = fn(1.04);
    assert.ok(out);
    assert.ok(Math.abs(Math.hypot(out.right, out.up) - 1) < 1e-6);
    assert.ok(Math.abs(out.right - 0.6) < 1e-3);
    assert.ok(Math.abs(out.up - 0.8) < 1e-3);
    assert.ok(out.confidence > 0.85 && out.confidence <= 1);
    assert.equal(fn(NaN), null);
  });

  it('ignores isolated single detections and ambiguous contradictory bursts', () => {
    // Single isolated cue
    const singleFn = prepareShaft([{ t: 2.0, right: 0.7, up: 0.7, confidence: 0.95 }]);
    assert.equal(singleFn(2.0), null);

    // Valid cluster at t=1.0..1.16 plus isolated outlier at t=3.5
    const withIsolated = [
      { t: 1.0, right: 0.5, up: 0.866, confidence: 0.9 },
      { t: 1.04, right: 0.5, up: 0.866, confidence: 0.9 },
      { t: 1.08, right: 0.5, up: 0.866, confidence: 0.9 },
      { t: 3.5, right: -0.9, up: 0.436, confidence: 0.98 },
    ];
    const isoFn = prepareShaft(withIsolated);
    assert.ok(isoFn(1.04));
    assert.equal(isoFn(3.5), null);

    // Ambiguous alternating opposite detections
    const ambiguous = [
      { t: 4.0, right: 1, up: 0, confidence: 0.85 },
      { t: 4.04, right: -1, up: 0, confidence: 0.85 },
      { t: 4.08, right: 1, up: 0, confidence: 0.85 },
      { t: 4.12, right: -1, up: 0, confidence: 0.85 },
    ];
    const ambFn = prepareShaft(ambiguous);
    for (let t = 3.9; t <= 4.25; t += 0.02) {
      assert.equal(ambFn(t), null, `expected ambiguous burst ignored at t=${t.toFixed(2)}`);
    }
  });

  it('rejects outlier spikes inside clusters, tracks smooth/sparse trajectories, and tapers without jumps', () => {
    const samples = [];
    const trueDir = (t) => {
      const ang = 0.35 + 1.8 * (t - 2.0);
      return { right: Math.cos(ang), up: Math.sin(ang) };
    };
    // Sparse 25fps cluster (drop t=2.12 and t=2.24; inject 180-deg flip outlier at t=2.08)
    for (let i = 0; i <= 10; i++) {
      const t = 1.88 + i * 0.04;
      if (Math.abs(t - 2.12) < 1e-4 || Math.abs(t - 2.24) < 1e-4) continue;
      const d = trueDir(t);
      if (Math.abs(t - 2.08) < 1e-4) {
        samples.push({ t, right: -d.right, up: -d.up, confidence: 0.95 });
      } else {
        samples.push({ t, right: d.right, up: d.up, confidence: 0.9 });
      }
    }

    const fn = prepareShaft(samples);

    // At the outlier timestamp t=2.08 and missing dropout t=2.12, direction matches smooth truth.
    for (const tCheck of [2.08, 2.12]) {
      const est = fn(tCheck);
      const exp = trueDir(tCheck);
      assert.ok(est, `expected bridged estimate at t=${tCheck}`);
      const dot = est.right * exp.right + est.up * exp.up;
      assert.ok(dot > 0.96, `outlier/gap leaked at t=${tCheck}: dot=${dot.toFixed(3)}`);
    }

    // Confidence tapers smoothly at cluster edges and becomes null beyond support.
    assert.equal(fn(1.6), null);
    assert.equal(fn(2.6), null);
    let prev = null;
    for (let t = 1.65; t <= 2.55; t += 0.02) {
      const cur = fn(t);
      if (prev && cur) {
        const angStep = Math.acos(Math.min(1, Math.max(-1, cur.right * prev.right + cur.up * prev.up)));
        assert.ok(angStep < 0.12, `angular jump ${angStep.toFixed(3)} rad at t=${t.toFixed(2)}`);
        assert.ok(Math.abs(cur.confidence - prev.confidence) < 0.3, `confidence jump at t=${t.toFixed(2)}`);
      }
      prev = cur;
    }
  });

  it('bridges fast rotating short occlusions across angle wraparound without false extrapolation on long gaps', () => {
    // Rotating swing passing through +/-pi across a 4-frame (160ms) occlusion at t=5.12..5.24,
    // plus a second separate cluster starting 0.72s later (must remain unbridged).
    const omega = 8.5; // rad/s (~97 deg across the 0.20s interval between observed flanks)
    const dirAt = (t) => {
      const ang = Math.PI - 0.5 + omega * (t - 5.18);
      return { right: Math.cos(ang), up: Math.sin(ang) };
    };
    const samples = [];
    for (let i = 0; i <= 14; i++) {
      const t = 4.92 + i * 0.04;
      if (t >= 5.11 && t <= 5.25) continue; // 4-frame occlusion
      samples.push({ t, ...dirAt(t), confidence: 0.9 });
    }
    for (let i = 0; i < 4; i++) {
      samples.push({ t: 6.2 + i * 0.04, right: 0, up: 1, confidence: 0.9 });
    }

    const fn = prepareShaft(samples);

    for (const t of [5.12, 5.16, 5.18, 5.2, 5.24]) {
      const est = fn(t);
      const exp = dirAt(t);
      assert.ok(est, `expected bridged cue inside short occlusion at t=${t}`);
      const errDeg = (Math.acos(Math.min(1, Math.max(-1, est.right * exp.right + est.up * exp.up))) * 180) / Math.PI;
      assert.ok(errDeg < 14, `excessive error ${errDeg.toFixed(1)} deg at t=${t}`);
    }

    // Long unobserved gap (>0.7s) and far beyond cluster bounds must return null (no false extrapolation).
    assert.equal(fn(5.84), null);
    assert.equal(fn(4.7), null);
    assert.equal(fn(6.55), null);

    // Smooth at 200fps across entry, occlusion, and exit.
    let prev = null;
    for (let t = 4.8; t <= 5.6; t += 0.005) {
      const cur = fn(t);
      if (prev && cur) {
        const step = Math.acos(Math.min(1, Math.max(-1, cur.right * prev.right + cur.up * prev.up)));
        assert.ok(step < 0.08, `200fps angular step ${step.toFixed(3)} rad at t=${t.toFixed(3)}`);
      }
      prev = cur;
    }
  });
});

describe('normalization, absent cues, and orientation error reduction on known trajectories', () => {
  it('preserves rawState.arms[side].shaft through normalizeState and produces zero alteration when cues are absent', () => {
    const rawWithShaft = {
      side: 'near',
      t: 3.0,
      near: [0, 13, 0, 0],
      far: [0, -13, 0, 0],
      ball: [0.5, 12.4, 1.0, 20],
      arms: {
        near: { t: 3.0, rw: [0.3, 1.0, 0.9], shaft: { right: 0.8, up: 0.6, confidence: 0.9 } },
        far: { t: 3.0, shaft: { right: -3, up: 4, confidence: 0.75 } },
      },
      contacts: { near: [], far: [] },
    };
    const state = normalizeState(rawWithShaft);
    assert.ok(state.arms.near.shaft);
    assert.ok(Math.abs(state.arms.near.shaft.right - 0.8) < 1e-9);
    assert.ok(Math.abs(state.arms.near.shaft.up - 0.6) < 1e-9);
    assert.equal(state.arms.near.shaft.confidence, 0.9);
    assert.ok(state.arms.far.shaft);
    assert.ok(Math.abs(state.arms.far.shaft.right - -0.6) < 1e-9);
    assert.ok(Math.abs(state.arms.far.shaft.up - 0.8) < 1e-9);
    assert.equal(state.arms.far.shaft.confidence, 0.75);

    // Absent / zero-conf / filtered-out cues leave pose bit-identical
    const contact = { t: 3.0, right: 0.6, forward: 0.56, height: 1.05, hand: 'forehand', kind: 'ground', twoHanded: false };
    const isolatedShaftFn = prepareShaft([{ t: 3.0, right: 0.9, up: 0.2, confidence: 0.95 }]);
    for (const dt of [-0.25, 0, 0.2]) {
      const t = 3.0 + dt;
      const sw = computeSwingState([contact], t, [0, 13, 0, 0], [0, 12, 1, 0], -1);
      for (const fp of [true, false]) {
        const base = evaluatePlayerArmPose(sw, 0, t, { t, rw: [0.35, 1.0, 0.8] }, { firstPerson: fp });
        const withNull = evaluatePlayerArmPose(
          sw,
          0,
          t,
          { t, rw: [0.35, 1.0, 0.8], shaft: isolatedShaftFn(t) },
          { firstPerson: fp }
        );
        const withZero = evaluatePlayerArmPose(
          sw,
          0,
          t,
          { t, rw: [0.35, 1.0, 0.8], shaft: { right: 1, up: 0, confidence: 0 } },
          { firstPerson: fp }
        );
        assert.equal(base.facePos.distanceTo(withNull.facePos), 0);
        assert.equal(base.faceQuat.angleTo(withNull.faceQuat), 0);
        assert.equal(base.facePos.distanceTo(withZero.facePos), 0);
        assert.equal(base.faceQuat.angleTo(withZero.faceQuat), 0);
      }
    }
  });

  it('reduces 3D and 2D racket orientation error on known sparse trajectories for both rigs while preserving contact and anatomy', () => {
    const contact = { t: 4.0, right: 0.58, forward: 0.56, height: 1.04, hand: 'forehand', kind: 'ground', twoHanded: false };
    const player = [0, 13, 0, 1.2];
    const ball = [0.58, 12.44, 1.04, 24];

    // Known ground-truth 3D shaft trajectory differing significantly (~35-50 deg) from procedural prediction
    const trueAxisAt = (t) => {
      const dt = t - contact.t;
      const baseSw = computeSwingState([contact], t, player, ball, -1);
      const baseAxis = shaftAxisFromQuat(evaluatePlayerArmPose(baseSw, 0, t, null, { firstPerson: false }).faceQuat);
      // Apply a smooth realistic stylistic wrist-layback / steeper-whip offset around Z (~42 deg)
      const tilt = 0.72 * Math.exp(-0.5 * (dt / 0.32) ** 2);
      return baseAxis.clone().applyAxisAngle(new THREE.Vector3(0, 0, 1), -tilt).normalize();
    };

    // Sample sparse 25fps projected 2D cues (skipping every 3rd frame, depth Z unavailable)
    const samples = [];
    for (let i = 0; i <= 24; i++) {
      const t = 3.56 + i * 0.04;
      if (i % 3 === 1) continue;
      const ax = trueAxisAt(t);
      const r = Math.hypot(ax.x, ax.y);
      samples.push({ t, right: ax.x / r, up: ax.y / r, confidence: 0.92 });
    }
    const shaftFn = prepareShaft(samples);

    for (const firstPerson of [true, false]) {
      let baseErr3D = 0;
      let cueErr3D = 0;
      let baseErr2D = 0;
      let cueErr2D = 0;
      let count = 0;
      let prevPose = null;

      for (let t = 3.56; t <= 4.52; t += 0.02) {
        const sw = computeSwingState([contact], t, player, ball, -1);
        const cue = shaftFn(t);
        const basePose = evaluatePlayerArmPose(sw, 0, t, null, { firstPerson });
        const cuePose = evaluatePlayerArmPose(sw, 0, t, { t, shaft: cue }, { firstPerson });

        const gt = trueAxisAt(t);
        const baseAx = shaftAxisFromQuat(basePose.faceQuat);
        const cueAx = shaftAxisFromQuat(cuePose.faceQuat);

        if (cue && cue.confidence > 0.5) {
          baseErr3D += angleDeg(baseAx, gt);
          cueErr3D += angleDeg(cueAx, gt);
          baseErr2D += projAngleDeg(baseAx, cue);
          cueErr2D += projAngleDeg(cueAx, cue);
          count++;
        }

        // Prevent jumps at 50fps and verify smooth continuity at 200fps
        if (prevPose) {
          const stepDeg = (cuePose.faceQuat.angleTo(prevPose.faceQuat) * 180) / Math.PI;
          assert.ok(stepDeg < 28, `orientation jump ${stepDeg.toFixed(2)} deg (fp=${firstPerson}) at t=${t.toFixed(2)}`);
        }
        prevPose = cuePose;

        // Plausible anatomy & FP eye clearance
        const upperR = cuePose.rightShoulder.distanceTo(cuePose.rightElbow);
        const foreR = cuePose.rightElbow.distanceTo(cuePose.rightWrist);
        assert.ok(upperR >= 0.25 && upperR <= 0.36, `implausible upper arm ${upperR.toFixed(3)}`);
        assert.ok(foreR >= 0.22 && foreR <= 0.33, `implausible forearm ${foreR.toFixed(3)}`);
        if (firstPerson) {
          const eye = new THREE.Vector3(0, EYE_HEIGHT, 0);
          assert.ok(cuePose.facePos.distanceTo(eye) >= 0.22);
          assert.ok(cuePose.rightWrist.distanceTo(eye) >= 0.22);
        }
      }

      // Fine 200fps (0.005s) check across onset, middle, and offset
      let prevFine = null;
      for (let t = 3.56; t <= 4.52; t += 0.005) {
        const sw = computeSwingState([contact], t, player, ball, -1);
        const finePose = evaluatePlayerArmPose(sw, 0, t, { t, shaft: shaftFn(t) }, { firstPerson });
        if (prevFine) {
          assert.ok(finePose.faceQuat.angleTo(prevFine.faceQuat) < 0.16, `200fps jump at t=${t.toFixed(3)}`);
        }
        prevFine = finePose;
      }

      assert.ok(count > 25);
      assert.ok(cueErr3D < baseErr3D * 0.45, `fp=${firstPerson}: 3D error did not drop enough (${cueErr3D.toFixed(1)} vs ${baseErr3D.toFixed(1)})`);
      assert.ok(cueErr2D < baseErr2D * 0.45, `fp=${firstPerson}: 2D error did not drop enough (${cueErr2D.toFixed(1)} vs ${baseErr2D.toFixed(1)})`);

      // Exact contact center preserved at dt = 0
      const swAt = computeSwingState([contact], contact.t, player, ball, -1);
      const poseAt = evaluatePlayerArmPose(swAt, 0, contact.t, { t: contact.t, shaft: shaftFn(contact.t) }, { firstPerson });
      assert.ok(poseAt.facePos.distanceTo(new THREE.Vector3(contact.right, contact.height, -contact.forward)) < 1e-6);
    }

    // Confidence weighting: higher confidence pulls closer to cue than lower confidence
    const tTest = 3.85;
    const sw = computeSwingState([contact], tTest, player, ball, -1);
    const gtCue = { right: 0.88, up: -0.47 };
    const lowPose = evaluatePlayerArmPose(sw, 0, tTest, { t: tTest, shaft: { ...gtCue, confidence: 0.25 } });
    const highPose = evaluatePlayerArmPose(sw, 0, tTest, { t: tTest, shaft: { ...gtCue, confidence: 0.95 } });
    assert.ok(
      projAngleDeg(shaftAxisFromQuat(highPose.faceQuat), gtCue) <
        projAngleDeg(shaftAxisFromQuat(lowPose.faceQuat), gtCue) - 20
    );

    // Works alongside wrist cues (rw) and keeps 2-handed backhand anatomy & grip intact
    const bhContact = { t: 6.0, right: -0.54, forward: 0.55, height: 0.96, hand: 'backhand', kind: 'ground', twoHanded: true };
    const bhSw = computeSwingState([bhContact], 6.0, player, ball, -1);
    const bhCue = { right: -0.82, up: -0.57, confidence: 0.92 };
    const bhBase = evaluatePlayerArmPose(bhSw, 0, 6.0, { t: 6.0, rw: [-0.24, 1.15, 0.9], lw: [-0.2, 1.12, 0.9] });
    const bhWithShaft = evaluatePlayerArmPose(bhSw, 0, 6.0, {
      t: 6.0,
      rw: [-0.24, 1.15, 0.9],
      lw: [-0.2, 1.12, 0.9],
      shaft: bhCue,
    });
    assert.ok(
      projAngleDeg(shaftAxisFromQuat(bhWithShaft.faceQuat), bhCue) <
        projAngleDeg(shaftAxisFromQuat(bhBase.faceQuat), bhCue) * 0.35
    );
    assert.ok(bhWithShaft.facePos.distanceTo(new THREE.Vector3(bhContact.right, bhContact.height, -bhContact.forward)) < 1e-6);
    const upperL = bhWithShaft.leftShoulder.distanceTo(bhWithShaft.leftElbow);
    const foreL = bhWithShaft.leftElbow.distanceTo(bhWithShaft.leftWrist);
    assert.ok(upperL >= 0.25 && upperL <= 0.36, `implausible 2HBH left upper arm ${upperL.toFixed(3)}`);
    assert.ok(foreL >= 0.22 && foreL <= 0.33, `implausible 2HBH left forearm ${foreL.toFixed(3)}`);

    // Opposite/180-deg flipped cue is ignored without flipping racket upside down
    const baseAt = evaluatePlayerArmPose(sw, 0, tTest, null);
    const baseAx = shaftAxisFromQuat(baseAt.faceQuat);
    const flippedPose = evaluatePlayerArmPose(sw, 0, tTest, {
      t: tTest,
      shaft: { right: -baseAx.x, up: -baseAx.y, confidence: 0.95 },
    });
    assert.ok(angleDeg(shaftAxisFromQuat(flippedPose.faceQuat), baseAx) < 1e-3);
  });

  it('integrates rawState.arms[side].shaft through normalizeState into both WebGL rigs for near and far', async () => {
    const server = await createServer({
      server: { host: '127.0.0.1', port: 0 },
      logLevel: 'silent',
    });
    await server.listen();
    const baseUrl = server.resolvedUrls.local[0];

    let browser;
    for (const args of [['--enable-unsafe-swiftshader'], ['--use-gl=angle', '--use-angle=d3d11']]) {
      try {
        browser = await chromium.launch({ headless: true, args });
        const probe = await browser.newPage({ viewport: { width: 320, height: 180 } });
        const ok = await probe.evaluate(() => {
          const c = document.createElement('canvas');
          return Boolean(c.getContext('webgl2') || c.getContext('webgl'));
        });
        await probe.close();
        if (ok) break;
        await browser.close();
        browser = null;
      } catch {
        browser = null;
      }
    }
    assert.ok(browser, 'WebGL browser unavailable');

    try {
      const page = await browser.newPage({ viewport: { width: 320, height: 180 } });
      await page.goto(baseUrl);
      await page.setContent(`
        <!doctype html>
        <html><body style="margin:0;background:#000">
          <div id="stage" style="width:320px;height:180px"></div>
        </body></html>
      `);

      const report = await page.evaluate(async () => {
        const THREE_MOD = await import('/node_modules/three/build/three.module.js');
        const { createScene, RACKET_FACE_OFFSET_Y } = await import('/src/scene.js');
        const { prepareShaft } = await import('/src/shaft.js');

        const api = createScene(document.getElementById('stage'));

        const nearSamples = [
          { t: 1.92, right: 0.82, up: -0.57, confidence: 0.95 },
          { t: 1.96, right: 0.82, up: -0.57, confidence: 0.95 },
          { t: 2.0, right: 0.82, up: -0.57, confidence: 0.95 },
          { t: 2.04, right: 0.82, up: -0.57, confidence: 0.95 },
        ];
        const farSamples = [
          { t: 1.92, right: -0.82, up: -0.57, confidence: 0.95 },
          { t: 1.96, right: -0.82, up: -0.57, confidence: 0.95 },
          { t: 2.0, right: -0.82, up: -0.57, confidence: 0.95 },
          { t: 2.04, right: -0.82, up: -0.57, confidence: 0.95 },
        ];
        const nearShaft = prepareShaft(nearSamples);
        const farShaft = prepareShaft(farSamples);

        const inspect = (t, withCues) => {
          const raw = {
            side: 'near',
            t,
            near: [0, 13, 0, 0],
            far: [0, -12, 0, 0],
            ball: [0.6, 12.44, 1.05, 22],
            contacts: {
              near: [{ t: 2.0, right: 0.6, forward: 0.56, height: 1.05, hand: 'forehand', kind: 'ground', twoHanded: false }],
              far: [{ t: 2.0, right: -0.55, forward: 0.56, height: 1.02, hand: 'backhand', kind: 'ground', twoHanded: true }],
            },
            arms: withCues
              ? {
                  near: { t, shaft: nearShaft(t) },
                  far: { t, shaft: farShaft(t) },
                }
              : {},
          };
          api.render(raw);
          api.scene.updateMatrixWorld(true);

          const povAxis = new THREE_MOD.Vector3(0, 1, 0)
            .applyQuaternion(api.povRig.racket.getWorldQuaternion(new THREE_MOD.Quaternion()))
            .normalize();
          const oppAxis = new THREE_MOD.Vector3(0, 1, 0)
            .applyQuaternion(api.opponent.oppRacket.getWorldQuaternion(new THREE_MOD.Quaternion()))
            .normalize();
          const povFace = new THREE_MOD.Vector3(0, RACKET_FACE_OFFSET_Y, 0).applyMatrix4(api.povRig.racket.matrixWorld);
          const oppFace = new THREE_MOD.Vector3(0, RACKET_FACE_OFFSET_Y, 0).applyMatrix4(api.opponent.oppRacket.matrixWorld);
          return {
            povAxis: povAxis.toArray(),
            oppAxis: oppAxis.toArray(),
            povFace: povFace.toArray(),
            oppFace: oppFace.toArray(),
          };
        };

        const baseAt = inspect(2.0, false);
        const cueAt = inspect(2.0, true);
        api.dispose();
        return { baseAt, cueAt };
      });

      // Near player (FP): +right = +X; cue (0.82, -0.57) lowers racket head vs baseline (~0.94, 0.32).
      const povBase2D = Math.hypot(report.baseAt.povAxis[0], report.baseAt.povAxis[1]);
      const povCue2D = Math.hypot(report.cueAt.povAxis[0], report.cueAt.povAxis[1]);
      const povBaseErr = Math.acos(
        Math.min(1, (report.baseAt.povAxis[0] * 0.82 + report.baseAt.povAxis[1] * -0.57) / povBase2D)
      );
      const povCueErr = Math.acos(
        Math.min(1, (report.cueAt.povAxis[0] * 0.82 + report.cueAt.povAxis[1] * -0.57) / povCue2D)
      );
      assert.ok(povCueErr < povBaseErr * 0.25, `FP shaft error did not drop: ${povCueErr} vs ${povBaseErr}`);

      // Far player (opponent): +right = -X in world space; cue (-0.82, -0.57) in far-player-right maps to (+0.82, -0.57) in world.
      const oppBase2D = Math.hypot(-report.baseAt.oppAxis[0], report.baseAt.oppAxis[1]);
      const oppCue2D = Math.hypot(-report.cueAt.oppAxis[0], report.cueAt.oppAxis[1]);
      const oppBaseErr = Math.acos(
        Math.min(1, (-report.baseAt.oppAxis[0] * -0.82 + report.baseAt.oppAxis[1] * -0.57) / oppBase2D)
      );
      const oppCueErr = Math.acos(
        Math.min(1, (-report.cueAt.oppAxis[0] * -0.82 + report.cueAt.oppAxis[1] * -0.57) / oppCue2D)
      );
      assert.ok(oppCueErr < oppBaseErr * 0.25, `Opponent shaft error did not drop: ${oppCueErr} vs ${oppBaseErr}`);

      // Exact world contact centers preserved for both rigs
      const povMiss = Math.hypot(
        report.cueAt.povFace[0] - 0.6,
        report.cueAt.povFace[1] - 1.05,
        report.cueAt.povFace[2] - 12.44
      );
      const oppMiss = Math.hypot(
        report.cueAt.oppFace[0] - 0.55,
        report.cueAt.oppFace[1] - 1.02,
        report.cueAt.oppFace[2] - -11.44
      );
      assert.ok(povMiss < 1e-4, `FP contact missed by ${povMiss}`);
      assert.ok(oppMiss < 1e-4, `Opponent contact missed by ${oppMiss}`);
    } finally {
      if (browser) await browser.close();
      await server.close();
    }
  });
});
