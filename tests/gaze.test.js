import assert from 'node:assert/strict';
import fs from 'node:fs';
import { describe, it } from 'node:test';
import { chromium } from 'playwright';
import * as THREE from 'three';
import { createServer } from 'vite';
import { contactsFor, sample } from '../src/model.js';
import {
  RACKET_FACE_OFFSET_Y,
  computePovPose,
  computeSwingState,
  evaluateFirstPersonPose,
  normalizeState,
} from '../src/scene.js';

const EYE_HEIGHT = 1.64;

function buildLookAroundWindow(d, t, side) {
  const getSample = (tau) => {
    const near = sample(d.near, tau, 0, false);
    const far = sample(d.far, tau, 0, false);
    const ball = sample(d.ball, tau, 0, true);
    const [ndx, ndy] = sample(d.nearHead, tau);
    const [fdx, fdy] = sample(d.farHead, tau);
    const head =
      side === 'far' ? { dx: fdx, dy: fdy, yaw: 0, pitch: 0 } : { dx: ndx, dy: ndy, yaw: 0, pitch: 0 };
    return { t: tau, near, far, ball, head };
  };
  const lookAround = [];
  for (let k = -10; k <= 10; k++) {
    lookAround.push(getSample(t + k * 0.02));
  }
  return lookAround;
}

function measureSeriesMetrics(poses, dt) {
  const wrapDiff = (a, b) => Math.atan2(Math.sin(a - b), Math.cos(a - b));
  const vels = [];
  const accs = [];
  const jerks = [];
  for (let i = 1; i < poses.length; i++) {
    vels.push([
      (poses[i].p - poses[i - 1].p) / dt,
      wrapDiff(poses[i].y, poses[i - 1].y) / dt,
      (poses[i].r - poses[i - 1].r) / dt,
    ]);
  }
  for (let i = 1; i < vels.length; i++) {
    accs.push([0, 1, 2].map((k) => (vels[i][k] - vels[i - 1][k]) / dt));
  }
  for (let i = 1; i < accs.length; i++) {
    jerks.push(Math.hypot(...[0, 1, 2].map((k) => (accs[i][k] - accs[i - 1][k]) / dt)));
  }
  const rms = (arr) => Math.sqrt(arr.reduce((s, v) => s + v * v, 0) / arr.length);
  return {
    maxYawRate: Math.max(...vels.map((v) => Math.abs(v[1]))),
    maxPitchRate: Math.max(...vels.map((v) => Math.abs(v[0]))),
    maxRollRate: Math.max(...vels.map((v) => Math.abs(v[2]))),
    maxRoll: Math.max(...poses.map((p) => Math.abs(p.r))),
    jerkRMS: rms(jerks),
    jerkMax: Math.max(...jerks),
  };
}

describe('deterministic lookAround smoothing and API fallback', () => {
  it('produces identical poses regardless of evaluation order or unsorted lookAround and preserves exact eyes', () => {
    const contacts = [{ t: 3.0, right: 0.62, forward: 0.52, height: 1.05, hand: 'forehand', kind: 'ground' }];
    const lookAround = [];
    for (let k = -10; k <= 10; k++) {
      const tau = 2.9 + k * 0.02;
      lookAround.push({
        t: tau,
        near: [-0.8 + k * 0.01, 13.0, 0, 1.5],
        far: [0.5, -12.5, 0, 1.0],
        ball: [0.2 + k * 0.05, 11.2 + (tau < 3.0 ? (tau - 3.0) * 18 : -(tau - 3.0) * 22), 1.05, 25],
        head: { dx: 0.19, dy: -0.21, yaw: 0, pitch: 0 },
      });
    }
    const center = lookAround[10];
    const baseRaw = {
      ...center,
      side: 'near',
      contacts: { near: contacts, far: [] },
      lookAround,
    };

    const poseA = computePovPose(normalizeState(baseRaw));
    const poseReversed = computePovPose(normalizeState({ ...baseRaw, lookAround: lookAround.slice().reverse() }));
    const poseNoLook = computePovPose(normalizeState({ ...baseRaw, lookAround: undefined }));

    assert.deepEqual(poseA, poseReversed);
    // Exact eyes remain untouched regardless of lookAround
    assert.ok(Math.abs(poseA.eye[0] - (center.near[0] + 0.19)) < 1e-9);
    assert.ok(Math.abs(poseA.eye[1] - (EYE_HEIGHT - 0.21)) < 1e-9);
    assert.ok(Math.abs(poseA.eye[2] - center.near[1]) < 1e-9);
    assert.deepEqual(poseA.eye, poseNoLook.eye);

    // Explicit head.yaw / head.pitch still add cleanly on top of smoothed gaze
    const withHeadAngles = computePovPose(
      normalizeState({ ...baseRaw, head: { dx: 0.19, dy: -0.21, yaw: 0.06, pitch: -0.04 } })
    );
    assert.ok(Math.abs(withHeadAngles.rotation[1] - poseA.rotation[1] - 0.06) < 1e-9);
    assert.ok(Math.abs(withHeadAngles.rotation[0] - poseA.rotation[0] - -0.04) < 1e-9);
  });

  it('tracks high lobs smoothly upward without clipping at low pitch bounds', () => {
    const t = 45.2;
    const lookAround = [];
    for (let k = -10; k <= 10; k++) {
      const tau = t + k * 0.02;
      lookAround.push({
        t: tau,
        near: [0.1, 8.5, 0, 1.0],
        far: [0.2, -12.0, 0, 0.5],
        ball: [1.7, 2.1, 14.0, 12],
        head: { dx: 0, dy: 0, yaw: 0, pitch: 0 },
      });
    }
    const pose = computePovPose(
      normalizeState({
        ...lookAround[10],
        side: 'near',
        lookAround,
      })
    );
    assert.ok(pose.gazePitch > 0.45, `expected upward lob gazePitch > 0.45, got ${pose.gazePitch}`);
  });
});

describe('corrected.json 50fps gaze smoothing, visibility, and exact contact fidelity', () => {
  it('cuts angular jerk dramatically and improves ball and racket visibility on corrected.json', () => {
    const d = JSON.parse(fs.readFileSync(new URL('../corrected.json', import.meta.url), 'utf8'));
    const contacts = contactsFor(d, d.hits, (side, t) => ({ dx: sample(d[side + 'Head'], t)[0] }), d.strokes);
    const armsMap = {
      near: new Map(d.arms.near.map((p) => [Math.round(p.t * 25), p])),
      far: new Map(d.arms.far.map((p) => [Math.round(p.t * 25), p])),
    };

    const dt = 0.02;
    const cam = new THREE.PerspectiveCamera(68, 16 / 9, 0.08, 220);
    cam.rotation.order = 'YXZ';

    for (const side of ['near', 'far']) {
      const smoothedPoses = [];
      const unsmoothedPoses = [];
      let ballVis = 0;
      let ballFwdVis = 0;
      let ballFwdTot = 0;
      let racketVis = 0;
      let total = 0;

      for (let t = 5.5; t <= 58.0 + 1e-6; t += dt) {
        const lookAround = buildLookAroundWindow(d, t, side);
        const center = lookAround[10];
        const [ndx, ndy] = sample(d.nearHead, t);
        const [fdx, fdy] = sample(d.farHead, t);
        const frame = Math.round(t * 25);
        const raw = {
          ...center,
          side,
          hits: d.hits,
          contacts,
          headOffsets: { near: { dx: ndx, dy: ndy }, far: { dx: fdx, dy: fdy } },
          arms: { near: armsMap.near.get(frame), far: armsMap.far.get(frame) },
          lookAround,
        };

        const st = normalizeState(raw);
        const pov = computePovPose(st);
        const povNoLook = computePovPose(normalizeState({ ...raw, lookAround: undefined }));

        smoothedPoses.push({ p: pov.rotation[0], y: pov.rotation[1], r: pov.rotation[2] });
        unsmoothedPoses.push({ p: povNoLook.rotation[0], y: povNoLook.rotation[1], r: povNoLook.rotation[2] });

        cam.position.set(...pov.eye);
        cam.rotation.set(...pov.rotation);
        cam.updateMatrixWorld(true);
        cam.matrixWorldInverse.copy(cam.matrixWorld).invert();

        const bNdc = new THREE.Vector3(st.ball[0], Math.max(0.042, st.ball[2]), st.ball[1]).project(cam);
        const inBall = Math.abs(bNdc.x) <= 1 && Math.abs(bNdc.y) <= 1 && bNdc.z > -1 && bNdc.z < 1;
        if (inBall) ballVis++;
        if ((st.ball[1] - pov.eye[2]) * pov.forwardSign > 0.15) {
          ballFwdTot++;
          if (inBall) ballFwdVis++;
        }

        const player = side === 'far' ? st.far : st.near;
        const sw = computeSwingState(st.contacts[side], st.t, player, st.ball, pov.forwardSign);
        const ap = evaluateFirstPersonPose(sw, pov.eye[1] - EYE_HEIGHT, st.t, st.arms[side]);
        const facePos = ap.facePos.clone();
        const readyMix = Math.min(1, Math.max(0, ap.readyVisibleMix || 0));
        if (readyMix > 0) {
          const pivot = new THREE.Vector3(0, EYE_HEIGHT, 0);
          const viewQ = new THREE.Quaternion().setFromEuler(
            new THREE.Euler(pov.gazePitch * 0.85 * readyMix, -pov.gazeYawRight * 0.85 * readyMix, 0, 'YXZ')
          );
          facePos.sub(pivot).applyQuaternion(viewQ).add(pivot);
          const fullCamQ = new THREE.Quaternion().setFromEuler(
            new THREE.Euler(pov.gazePitch, -pov.gazeYawRight, 0, 'YXZ')
          );
          const camRel = facePos.clone().sub(pivot).applyQuaternion(fullCamQ.clone().invert());
          const camDepth = -camRel.z;
          if (camDepth > 0.25 && camRel.y < -0.56 * camDepth) {
            camRel.y = camRel.y + (-0.56 * camDepth - camRel.y) * readyMix;
            facePos.copy(pivot).add(camRel.applyQuaternion(fullCamQ));
          }
        }
        const root = new THREE.Group();
        root.position.set(pov.eye[0], pov.eye[1] - EYE_HEIGHT, pov.eye[2]);
        root.rotation.set(0, pov.forwardSign > 0 ? Math.PI : 0, 0);
        root.updateMatrixWorld(true);
        const rNdc = facePos.applyMatrix4(root.matrixWorld).project(cam);
        if (Math.abs(rNdc.x) <= 1 && Math.abs(rNdc.y) <= 1 && rNdc.z > -1 && rNdc.z < 1) {
          racketVis++;
        }
        total++;
      }

      const smoothed = measureSeriesMetrics(smoothedPoses, dt);
      const unsmoothed = measureSeriesMetrics(unsmoothedPoses, dt);
      const ballPct = (ballVis / total) * 100;
      const ballFwdPct = (ballFwdVis / ballFwdTot) * 100;
      const racketPct = (racketVis / total) * 100;

      // Verify dramatic angular jerk reduction over unsmoothed fallback
      assert.ok(
        smoothed.jerkRMS < unsmoothed.jerkRMS * 0.35,
        `${side} jerkRMS not sufficiently reduced: ${smoothed.jerkRMS.toFixed(1)} vs ${unsmoothed.jerkRMS.toFixed(1)}`
      );
      assert.ok(
        smoothed.jerkRMS < 45,
        `${side} expected jerkRMS < 45 rad/s^3, got ${smoothed.jerkRMS.toFixed(1)}`
      );
      assert.ok(
        smoothed.jerkMax < 350,
        `${side} expected jerkMax < 350 rad/s^3, got ${smoothed.jerkMax.toFixed(1)}`
      );
      assert.ok(smoothed.maxRoll <= 0.013, `${side} roll too large: ${smoothed.maxRoll}`);
      assert.ok(ballPct >= 95.5, `${side} ball visibility too low: ${ballPct.toFixed(1)}%`);
      assert.ok(ballFwdPct >= 98.5, `${side} forward ball visibility too low: ${ballFwdPct.toFixed(1)}%`);
      assert.ok(racketPct >= 92.0, `${side} racket visibility too low: ${racketPct.toFixed(1)}%`);
    }

    // Verify exact contact coincidence is preserved (no faking contact)
    for (const side of ['near', 'far']) {
      const rightSign = side === 'far' ? -1 : 1;
      const forwardSign = side === 'far' ? 1 : -1;
      for (const c of contacts[side]) {
        const lookAround = buildLookAroundWindow(d, c.t, side);
        const raw = { ...lookAround[10], side, hits: d.hits, contacts, lookAround };
        const st = normalizeState(raw);
        const pov = computePovPose(st);
        const player = side === 'far' ? st.far : st.near;
        const sw = computeSwingState(st.contacts[side], st.t, player, st.ball, pov.forwardSign);
        const ap = evaluateFirstPersonPose(sw, pov.eye[1] - EYE_HEIGHT, st.t);
        assert.equal(ap.readyVisibleMix || 0, 0, `${side} readyVisibleMix must be 0 at contact t=${c.t}`);
        const root = new THREE.Group();
        root.position.set(pov.eye[0], pov.eye[1] - EYE_HEIGHT, pov.eye[2]);
        root.rotation.set(0, forwardSign > 0 ? Math.PI : 0, 0);
        root.updateMatrixWorld(true);
        const worldFace = ap.facePos.clone().applyMatrix4(root.matrixWorld);
        const expected = new THREE.Vector3(
          pov.eye[0] + c.right * rightSign,
          c.height,
          pov.eye[2] + c.forward * forwardSign
        );
        assert.ok(worldFace.distanceTo(expected) < 1e-6, `${side} contact missed at t=${c.t}`);
      }
    }
  });
});

describe('WebGL deterministic trail, lob ready framing, and contact fidelity', () => {
  it('renders deterministic frames with lookAround and keeps ready racket framed during high lobs', async () => {
    const server = await createServer({ server: { host: '127.0.0.1', port: 0 }, logLevel: 'silent' });
    await server.listen();
    const baseUrl = server.resolvedUrls.local[0];

    let browser;
    for (const args of [['--enable-unsafe-swiftshader'], ['--use-gl=angle', '--use-angle=d3d11']]) {
      try {
        browser = await chromium.launch({ headless: true, args });
        const probe = await browser.newPage({ viewport: { width: 640, height: 360 } });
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
      const page = await browser.newPage({ viewport: { width: 640, height: 360 } });
      const errors = [];
      page.on('pageerror', (e) => errors.push(e.message));
      await page.goto(`${baseUrl}/checks/export.html`, { waitUntil: 'domcontentloaded' });
      await page.setContent(`
        <!doctype html>
        <html><body style="margin:0;background:#000">
          <div id="stage" style="width:640px;height:360px"></div>
        </body></html>
      `);

      const report = await page.evaluate(async () => {
        const THREE_MOD = await import('/node_modules/three/build/three.module.js');
        const { createScene, RACKET_FACE_OFFSET_Y } = await import('/src/scene.js');

        const stage = document.getElementById('stage');
        const api = createScene(stage);
        const canvas = stage.querySelector('canvas');

        const makeLobState = (tBase) => {
          const lookAround = [];
          for (let k = -10; k <= 10; k++) {
            const tau = tBase + k * 0.02;
            lookAround.push({
              t: tau,
              near: [0, 12.0, 0, 1.0],
              far: [0, -12.0, 0, 0.5],
              ball: [1.1, 2.0 + (tau - tBase) * 6.0, 10.5, 14],
              head: { dx: 0, dy: 0, yaw: 0, pitch: 0 },
            });
          }
          return { ...lookAround[10], side: 'near', lookAround };
        };

        const lobA = makeLobState(4.0);
        const lobOther = makeLobState(9.0);
        api.render(lobA);
        const firstUrl = canvas.toDataURL('image/png');
        api.scene.updateMatrixWorld(true);
        const povFace = new THREE_MOD.Vector3(0, RACKET_FACE_OFFSET_Y, 0).applyMatrix4(api.povRig.racket.matrixWorld);
        const povGrip = new THREE_MOD.Vector3(0, 0.075, 0).applyMatrix4(api.povRig.racket.matrixWorld);
        const camDistFace = povFace.clone().applyMatrix4(api.camera.matrixWorldInverse).length();
        const camDistGrip = povGrip.clone().applyMatrix4(api.camera.matrixWorldInverse).length();
        const ndcFace = povFace.clone().project(api.camera).toArray();

        api.render(lobOther);
        api.render(lobA);
        const secondUrl = canvas.toDataURL('image/png');

        // A tracked racket shouldn't turn just because the eye follows a lob.
        const arms = { near: { shaft: { right: -.2, up: .98, confidence: 1 } } };
        api.render({ ...lobA, arms });
        const high = api.povRig.racketAnchor.quaternion.clone();
        const low = lobA.lookAround.map(s => ({ ...s, ball: [-4, 0, .7, 14] }));
        api.render({ ...low[10], side: 'near', lookAround: low, arms });
        const gazeInducedTurn = high.angleTo(api.povRig.racketAnchor.quaternion);

        api.dispose();
        return {
          gazeInducedTurn,
          deterministicPixels: firstUrl === secondUrl,
          ndcFace,
          camDistFace,
          camDistGrip,
        };
      });

      assert.deepEqual(errors, []);
      assert.ok(report.gazeInducedTurn < 1e-6, 'gaze changed tracked racket orientation');
      assert.equal(report.deterministicPixels, true, 'expected identical rendered pixels across seek with lookAround');
      const [nx, ny, nz] = report.ndcFace;
      assert.ok(Math.abs(nx) <= 1 && Math.abs(ny) <= 1 && nz > -1 && nz < 1, `lob ready racket out of frustum: ${report.ndcFace}`);
      assert.ok(report.camDistFace >= 0.3 && report.camDistGrip >= 0.22);
    } finally {
      if (browser) await browser.close();
      await server.close();
    }
  });
});
