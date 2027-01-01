import assert from 'node:assert/strict';
import fs from 'node:fs';
import { describe, it } from 'node:test';
import { chromium } from 'playwright';
import * as THREE from 'three';
import { createServer } from 'vite';
import {
  EYE_HEIGHT,
  RACKET_FACE_OFFSET_Y,
  SWING_DRIVE_S,
  SWING_END_S,
  SWING_FOLLOW_S,
  SWING_PREP_S,
  evaluatePlayerArmPose,
} from '../src/armPose.js';
import { prepareArmTrack } from '../src/armTrack.js';
import { computeGroundstrokeMetrics } from '../src/groundstroke.js';
import { contactsFor, sample } from '../src/model.js';
import { computeSwingState, evaluateFirstPersonPose } from '../src/scene.js';

function readJson(relPath) {
  return JSON.parse(fs.readFileSync(new URL(`../${relPath}`, import.meta.url), 'utf8'));
}

describe('groundstroke biomechanics and variants across 26 Melbourne examples', () => {
  it('models unit turn, high takeback, racket drop, forward path, and distinct variants for FH, 2HBH, and 1HBH', () => {
    const evalCurve = (contact, dt) => {
      const sw = computeSwingState([contact], contact.t + dt, [0, 13, 0, 0], [0, 12, 1, 0], -1);
      return evaluatePlayerArmPose(sw, 0, contact.t + dt, null, { firstPerson: false });
    };

    // 1. Forehand unit turn -> high takeback -> racket drop -> forward path
    const fhNeutral = { t: 10.0, right: 0.53, forward: 0.46, height: 0.93, hand: 'forehand', kind: 'ground', twoHanded: false };
    const fhTurn = evalCurve(fhNeutral, -0.28);
    const fhDrop = evalCurve(fhNeutral, -0.11);
    const fhAt = evalCurve(fhNeutral, 0.0);
    const fhFinish = evalCurve(fhNeutral, 0.22);
    const fhRecover = evalCurve(fhNeutral, 0.52);

    assert.ok(fhTurn.torsoYaw < -0.35, `expected strong FH unit turn coil, got ${fhTurn.torsoYaw}`);
    assert.ok(fhTurn.facePos.y > fhDrop.facePos.y + 0.35, 'expected high takeback loop dropping into the slot');
    assert.ok(fhDrop.facePos.y < fhAt.facePos.y - 0.1, 'expected racket drop below contact plane');
    assert.ok(fhFinish.torsoYaw > 0.2, `expected torso rotation into FH finish, got ${fhFinish.torsoYaw}`);
    assert.ok(fhRecover.leftOnRacket > 0.4, 'expected off-hand returning to throat in recovery');

    // 2. Forehand variants avoid the same generic canned ending
    const fhWhip = { t: 10.0, right: 0.28, forward: 1.19, height: 0.73, hand: 'forehand', kind: 'ground', twoHanded: false };
    const fhAcross = { t: 10.0, right: 1.02, forward: 0.25, height: 1.44, hand: 'forehand', kind: 'ground', twoHanded: false };

    const finNeutral = evalCurve(fhNeutral, 0.22);
    const finWhip = evalCurve(fhWhip, 0.22);
    const finAcross = evalCurve(fhAcross, 0.22);

    assert.ok(computeGroundstrokeMetrics(fhWhip).whipW > 0.6);
    assert.ok(computeGroundstrokeMetrics(fhAcross).acrossFlatW > 0.8);
    assert.ok(finWhip.facePos.x > finNeutral.facePos.x + 0.2, 'stretched low-forward FH should finish on hitting side (buggy whip)');
    assert.ok(finWhip.facePos.y > finAcross.facePos.y + 0.15, 'buggy-whip finish should rise higher than high/wide chest wrap');
    assert.ok(finWhip.facePos.distanceTo(finAcross.facePos) > 0.4, 'expected distinct 3D finish positions across FH variants');
    assert.ok(finAcross.faceQuat.angleTo(finWhip.faceQuat) > 0.3, 'expected distinct finish racket orientations across FH variants');

    // 3. Two-handed vs one-handed backhand mechanics and variants
    const bh2HLow = { t: 10.0, right: -0.67, forward: 1.3, height: 0.48, hand: 'backhand', kind: 'ground', twoHanded: true };
    const bh2HHigh = { t: 10.0, right: -0.55, forward: 0.85, height: 1.24, hand: 'backhand', kind: 'ground', twoHanded: true };
    const bh1H = { t: 10.0, right: -0.36, forward: 1.45, height: 1.05, hand: 'backhand', kind: 'ground', twoHanded: false };

    const bh2HTurn = evalCurve(bh2HLow, -0.28);
    const bh2HDrop = evalCurve(bh2HLow, -0.11);
    const bh2HLowFin = evalCurve(bh2HLow, 0.22);
    const bh2HHighFin = evalCurve(bh2HHigh, 0.22);

    assert.ok(bh2HTurn.torsoYaw > 0.4, 'expected 2HBH shoulder coil');
    assert.ok(bh2HDrop.facePos.y < bh2HTurn.facePos.y - 0.3, 'expected 2HBH takeback dropping into slot');
    assert.equal(bh2HTurn.leftOnRacket, 1);
    assert.equal(bh2HDrop.leftOnRacket, 1);
    assert.equal(bh2HLowFin.leftOnRacket, 1);
    assert.ok(bh2HLowFin.facePos.x > 0.15 && bh2HLowFin.rightWrist.y > 1.2, 'expected high over-right-shoulder 2HBH finish');
    assert.ok(bh2HLowFin.torsoYaw < -0.1, 'expected 2HBH torso rotation into finish');
    assert.ok(bh2HLowFin.faceQuat.angleTo(bh2HHighFin.faceQuat) > 0.15, 'expected distinct 2HBH finish angles by contact height/reach');

    const bh1HTurn = evalCurve(bh1H, -0.28);
    const bh1HDrop = evalCurve(bh1H, -0.11);
    const bh1HAt = evalCurve(bh1H, 0.0);
    const bh1HFin = evalCurve(bh1H, 0.22);

    assert.ok(bh1HTurn.leftOnRacket > 0.85, '1HBH should retain non-dominant hand on throat through unit turn');
    assert.equal(bh1HDrop.leftOnRacket, 0, '1HBH should release off-hand before forward drive');
    assert.equal(bh1HAt.leftOnRacket, 0);
    assert.ok(bh1HFin.torsoYaw > 0.12, '1HBH finish should keep chest sideways');
    assert.ok(bh1HFin.leftOffPos.z > 0.1, '1HBH finish should extend off-arm backward for counter-balance');
  });

  it('preserves exact contact, smoothness, arm lengths, and wrist-cue tracking on all 26 AO groundstrokes', () => {
    const corr = readJson('corrected.json');
    const arms = readJson('arms.json');
    const strokes = readJson('checks/stroke-types.json');
    const groundStrokes = strokes.filter((s) => s.kind === 'ground');
    assert.equal(groundStrokes.length, 26);

    const headAt = (side, t) => {
      const [dx, dy] = sample(corr[`${side}Head`], t);
      return { dx, dy };
    };
    const contacts = contactsFor(corr, corr.hits, headAt, strokes);
    const armTracks = {
      near: prepareArmTrack(arms.near, contacts.near),
      far: prepareArmTrack(arms.far, contacts.far),
    };
    const eye = new THREE.Vector3(0, EYE_HEIGHT, 0);

    let baselineErr = 0;
    let fittedErr = 0;
    let measuredSamples = 0;

    for (const s of groundStrokes) {
      const c = contacts[s.side].find((x) => Math.abs(x.t - s.t) < 0.05);
      assert.ok(c, `missing contact for ${s.side} at ${s.t}`);

      const sign = s.side === 'near' ? 1 : -1;
      const forwardSign = -sign;
      const player = sample(corr[s.side], c.t);
      const ball = sample(corr.ball, c.t, 0, true);
      const head = headAt(s.side, c.t);
      const swAt = computeSwingState(contacts[s.side], c.t, player, ball, forwardSign);
      const armAt = armTracks[s.side](c.t);

      // Exact world-space string contact coincidence with and without measured arms in FP and 3P.
      for (const firstPerson of [true, false]) {
        for (const armInput of [null, armAt]) {
          const pose = evaluatePlayerArmPose(swAt, head.dy, c.t, armInput, { firstPerson });
          const miss = Math.hypot(
            player[0] + head.dx + sign * pose.facePos.x - ball[0],
            head.dy + pose.facePos.y - ball[2],
            player[1] + sign * pose.facePos.z - ball[1]
          );
          assert.ok(miss < 1e-6, `${s.side} t=${c.t} fp=${firstPerson} missed contact by ${miss}`);
        }
      }

      // C1 velocity continuity through contact (dt = 0) and smooth 50fps sweep across [-0.45, +0.60].
      const eps = 0.0005;
      const pBefore = evaluateFirstPersonPose(
        computeSwingState(contacts[s.side], c.t - eps, player, ball, forwardSign),
        head.dy,
        c.t - eps,
        armTracks[s.side](c.t - eps)
      ).facePos;
      const pAt = evaluateFirstPersonPose(swAt, head.dy, c.t, armAt).facePos;
      const pAfter = evaluateFirstPersonPose(
        computeSwingState(contacts[s.side], c.t + eps, player, ball, forwardSign),
        head.dy,
        c.t + eps,
        armTracks[s.side](c.t + eps)
      ).facePos;

      const vIn = pAt.clone().sub(pBefore).divideScalar(eps);
      const vOut = pAfter.clone().sub(pAt).divideScalar(eps);
      assert.ok(vIn.distanceTo(vOut) < 0.45, `velocity discontinuity ${vIn.distanceTo(vOut).toFixed(3)} at t=${c.t}`);

      let prev = null;
      for (let dt = -SWING_PREP_S; dt <= SWING_END_S + 1e-6; dt += 0.02) {
        const tt = c.t + dt;
        const h = headAt(s.side, tt);
        const sw = computeSwingState(contacts[s.side], tt, sample(corr[s.side], tt), sample(corr.ball, tt, 0, true), forwardSign);
        const arm = armTracks[s.side](tt);
        const pose = evaluateFirstPersonPose(sw, h.dy, tt, arm);

        for (const pt of [pose.facePos, pose.rightWrist, pose.leftWrist, pose.rightElbow, pose.leftElbow]) {
          assert.ok(pt.distanceTo(eye) >= 0.22, `head clipping on ${s.side} at t=${tt.toFixed(2)}`);
        }

        const pose3p = evaluatePlayerArmPose(sw, h.dy, tt, arm, { firstPerson: false });
        const upperR = pose3p.rightShoulder.distanceTo(pose3p.rightElbow);
        const foreR = pose3p.rightElbow.distanceTo(pose3p.rightWrist);
        const rDist = pose3p.rightShoulder.distanceTo(pose3p.rightWrist);
        assert.ok(upperR >= 0.24 && foreR >= 0.22, `collapsed 3P arm at t=${tt.toFixed(2)}`);
        if (rDist <= 0.57) {
          assert.ok(upperR <= 0.36 && foreR <= 0.33, `implausible unstretched arm ${upperR.toFixed(3)}/${foreR.toFixed(3)} at t=${tt.toFixed(2)}`);
        }

        if (prev) {
          const maxPosStep = Math.max(0.36, 0.35 * Math.hypot(c.right, c.forward));
          assert.ok(pose.facePos.distanceTo(prev.facePos) < maxPosStep, `position jump at t=${tt.toFixed(2)}`);
          assert.ok(pose.faceQuat.angleTo(prev.faceQuat) < 0.95, `angular jump at t=${tt.toFixed(2)}`);
        }
        prev = pose;

        if (arm.rw[2] > 0.5) {
          const proc = evaluateFirstPersonPose(sw, h.dy, tt, null);
          baselineErr += Math.hypot(proc.rightWrist.x - arm.rw[0], proc.rightWrist.y + h.dy - arm.rw[1]);
          fittedErr += Math.hypot(pose.rightWrist.x - arm.rw[0], pose.rightWrist.y + h.dy - arm.rw[1]);
          measuredSamples++;
        }
      }
    }

    assert.ok(measuredSamples > 500);
    assert.ok(
      fittedErr < baselineErr * 0.55,
      `expected measured arm cues to cut wrist deviation >45%: ${(baselineErr / measuredSamples * 100).toFixed(1)}cm -> ${(fittedErr / measuredSamples * 100).toFixed(1)}cm`
    );
  });

  it('renders actual Melbourne groundstroke samples in WebGL with distinct variant frames', async () => {
    const corr = readJson('corrected.json');
    const arms = readJson('arms.json');
    const strokes = readJson('checks/stroke-types.json');

    const server = await createServer({ server: { host: '127.0.0.1', port: 0 }, logLevel: 'silent' });
    await server.listen();
    const baseUrl = server.resolvedUrls.local[0];

    let browser;
    for (const args of [['--enable-unsafe-swiftshader'], ['--use-gl=angle', '--use-angle=d3d11']]) {
      try {
        browser = await chromium.launch({ headless: true, args });
        const probe = await browser.newPage({ viewport: { width: 640, height: 360 } });
        const ok = await probe.evaluate(() => Boolean(document.createElement('canvas').getContext('webgl')));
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
      await page.goto(baseUrl);
      await page.setContent(`
        <!doctype html>
        <html><body style="margin:0;background:#000">
          <div id="stage" style="width:640px;height:360px"></div>
        </body></html>
      `);

      const report = await page.evaluate(
        async ({ corr, arms, strokes }) => {
          const THREE_MOD = await import('/node_modules/three/build/three.module.js');
          const { createScene, RACKET_FACE_OFFSET_Y } = await import('/src/scene.js');
          const { prepareMotion } = await import('/src/motion.js');
          const { prepareArmTrack } = await import('/src/armTrack.js');

          const data = { ...corr, arms, strokes };
          const motionNear = prepareMotion(data, 'near', prepareArmTrack);
          const motionFar = prepareMotion(data, 'far', prepareArmTrack);
          const stage = document.getElementById('stage');
          const api = createScene(stage);
          const canvas = stage.querySelector('canvas');

          const sampleFrame = (motion, t) => {
            const st = motion(t);
            api.render(st);
            api.scene.updateMatrixWorld(true);
            const povFace = new THREE_MOD.Vector3(0, RACKET_FACE_OFFSET_Y, 0).applyMatrix4(api.povRig.racket.matrixWorld);
            const oppBox = new THREE_MOD.Box3().setFromObject(api.opponent.root);
            const copy = document.createElement('canvas');
            copy.width = 160;
            copy.height = 90;
            const ctx = copy.getContext('2d');
            ctx.drawImage(canvas, 0, 0, 160, 90);
            const px = ctx.getImageData(0, 0, 160, 90).data;
            let luma = 0;
            for (let i = 0; i < px.length; i += 4) luma += px[i] + px[i + 1] + px[i + 2];
            return {
              povFace: povFace.toArray(),
              ball: st.ball.slice(0, 3),
              oppMinY: oppBox.min.y,
              meanLuma: luma / (160 * 90 * 3),
              bytes: Array.from(px.slice(0, 4800)),
            };
          };

          // Real Melbourne groundstrokes: ao-02 (2HBH), ao-06 (whip FH), ao-08 (wrap FH), ao-23 (1HBH)
          const ao02Contact = sampleFrame(motionNear, 8.605);
          const ao06Finish = sampleFrame(motionNear, 13.772 + 0.2);
          const ao08Finish = sampleFrame(motionNear, 16.657 + 0.2);
          const ao23Contact = sampleFrame(motionFar, 36.36);

          let fhVariantDiff = 0;
          for (let i = 0; i < ao06Finish.bytes.length; i++) {
            fhVariantDiff += Math.abs(ao06Finish.bytes[i] - ao08Finish.bytes[i]);
          }

          api.dispose();
          return { ao02Contact, ao06Finish, ao08Finish, ao23Contact, fhVariantDiff };
        },
        { corr, arms, strokes }
      );

      assert.deepEqual(errors, []);
      assert.ok(report.ao02Contact.meanLuma > 10);
      assert.ok(report.ao23Contact.meanLuma > 10);
      assert.ok(report.ao02Contact.oppMinY >= -0.05);
      assert.ok(report.ao23Contact.oppMinY >= -0.05);

      const miss02 = Math.hypot(
        report.ao02Contact.povFace[0] - report.ao02Contact.ball[0],
        report.ao02Contact.povFace[1] - report.ao02Contact.ball[2],
        report.ao02Contact.povFace[2] - report.ao02Contact.ball[1]
      );
      const miss23 = Math.hypot(
        report.ao23Contact.povFace[0] - report.ao23Contact.ball[0],
        report.ao23Contact.povFace[1] - report.ao23Contact.ball[2],
        report.ao23Contact.povFace[2] - report.ao23Contact.ball[1]
      );
      assert.ok(miss02 < 1e-4, `ao-02 contact miss=${miss02}`);
      assert.ok(miss23 < 1e-4, `ao-23 contact miss=${miss23}`);
      assert.ok(report.fhVariantDiff > 2000, `expected visible difference between ao-06 and ao-08 finishes, got ${report.fhVariantDiff}`);
    } finally {
      if (browser) await browser.close();
      await server.close();
    }
  });
});
