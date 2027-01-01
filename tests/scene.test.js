import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { chromium } from 'playwright';
import * as THREE from 'three';
import { createServer } from 'vite';
import {
  RACKET_FACE_OFFSET_Y,
  computePovPose,
  computeSwingState,
  evaluateFirstPersonPose,
  evaluatePlayerArmPose,
  normalizeState,
} from '../src/scene.js';

const EYE_HEIGHT = 1.64;

describe('normalizeState contacts and head offsets', () => {
  it('normalizes and sorts contacts while retaining head offsets', () => {
    const state = normalizeState({
      side: 'far',
      t: 12.5,
      near: [1, 13, 0, 2],
      far: [-1, -13, 0, 3],
      ball: [0, 0, 1.2, 20],
      head: { dx: 0.18, dy: -0.22, yaw: 0.05, pitch: -0.04 },
      contacts: {
        near: [
          { t: 14.0, right: 0.55, forward: 0.6, height: 1.05, hand: 'forehand' },
          { t: 10.0, right: -0.45, forward: 0.5, height: 0.9, hand: 'backhand' },
        ],
        far: [{ t: 12.5, right: 0.62, forward: 0.58, height: 1.12, hand: 'forehand' }],
      },
    });

    assert.equal(state.side, 'far');
    assert.deepEqual(state.head, { dx: 0.18, dy: -0.22, yaw: 0.05, pitch: -0.04 });
    assert.equal(state.contacts.near.length, 2);
    assert.equal(state.contacts.near[0].t, 10.0);
    assert.equal(state.contacts.near[0].hand, 'backhand');
    assert.equal(state.contacts.near[1].t, 14.0);
    assert.equal(state.contacts.far[0].right, 0.62);
  });
});

describe('computeSwingState stability with state.contacts', () => {
  it('never changes stroke hand or targets mid-swing even when live ball darts across court', () => {
    const contacts = [
      { t: 2.0, right: -0.52, forward: 0.58, height: 0.94, hand: 'backhand' },
      { t: 4.5, right: 0.64, forward: 0.62, height: 1.18, hand: 'forehand' },
    ];
    const player = [0, 13, 0, 1.5];

    // Sweep across the backhand swing while live ball jumps from far right to far left and back
    for (let t = 1.56; t <= 2.59; t += 0.02) {
      const wildBallX = Math.sin((t - 2.0) * 14) * 4.0;
      const wildBallZ = t < 2.0 ? 13 - (2.0 - t) * 20 : 13 - (t - 2.0) * 25;
      const sw = computeSwingState(contacts, t, player, [wildBallX, wildBallZ, 1.8, 35], -1);
      assert.equal(sw.active, true, `expected active at t=${t.toFixed(2)}`);
      assert.equal(sw.hand, 'backhand', `hand flipped at t=${t.toFixed(2)}`);
      assert.equal(sw.targetRight, -0.52);
      assert.equal(sw.targetForward, 0.58);
      assert.equal(sw.targetHeight, 0.94);
    }

    // Sweep across the forehand swing while ball crosses behind/left of player
    for (let t = 4.06; t <= 5.09; t += 0.02) {
      const sw = computeSwingState(contacts, t, player, [-3.5, 14.5, 0.4, 30], -1);
      assert.equal(sw.active, true);
      assert.equal(sw.hand, 'forehand');
      assert.equal(sw.targetRight, 0.64);
      assert.equal(sw.targetForward, 0.62);
      assert.equal(sw.targetHeight, 1.18);
    }
  });
});

describe('pose continuity and natural stroke kinematics', () => {
  it('produces continuous poses across transitions and overlapping consecutive hits', () => {
    // Tight 0.68 s gap between a forehand and a 2-handed backhand
    const contacts = [
      { t: 10.0, right: 0.62, forward: 0.56, height: 1.02, hand: 'forehand' },
      { t: 10.68, right: -0.54, forward: 0.54, height: 0.92, hand: 'backhand' },
    ];
    const player = [0, 14, 0, 2.0];
    const ball = [0, 10, 1.0, 20];

    let prev = null;
    const step = 0.005;
    for (let t = 9.45; t <= 11.4; t += step) {
      const sw = computeSwingState(contacts, t, player, ball, -1);
      const pose = evaluateFirstPersonPose(sw, 0, t);
      if (prev) {
        const posStep = pose.facePos.distanceTo(prev.facePos);
        const quatStep = pose.faceQuat.angleTo(prev.faceQuat);
        const yawStep = Math.abs(pose.torsoYaw - prev.torsoYaw);
        const gripMixStep = Math.abs(pose.leftOnRacket - prev.leftOnRacket);
        const gripYStep = Math.abs(pose.leftGripY - prev.leftGripY);
        assert.ok(posStep < 0.09, `position jump ${posStep.toFixed(4)}m at t=${t.toFixed(3)}`);
        assert.ok(quatStep < 0.16, `orientation jump ${quatStep.toFixed(4)}rad at t=${t.toFixed(3)}`);
        assert.ok(yawStep < 0.06, `torsoYaw jump ${yawStep.toFixed(4)} at t=${t.toFixed(3)}`);
        assert.ok(gripMixStep < 0.06, `leftOnRacket jump ${gripMixStep.toFixed(4)} at t=${t.toFixed(3)}`);
        assert.ok(gripYStep < 0.02, `leftGripY jump ${gripYStep.toFixed(4)} at t=${t.toFixed(3)}`);
      }
      prev = pose;
    }

    // Verify velocity continuity through contact (dt = 0)
    const swBefore = computeSwingState(contacts, 10.0 - 0.002, player, ball, -1);
    const swAt = computeSwingState(contacts, 10.0, player, ball, -1);
    const swAfter = computeSwingState(contacts, 10.0 + 0.002, player, ball, -1);
    const pBefore = evaluateFirstPersonPose(swBefore, 0, 10.0 - 0.002).facePos;
    const pAt = evaluateFirstPersonPose(swAt, 0, 10.0).facePos;
    const pAfter = evaluateFirstPersonPose(swAfter, 0, 10.0 + 0.002).facePos;
    const vIn = pAt.clone().sub(pBefore).divideScalar(0.002);
    const vOut = pAfter.clone().sub(pAt).divideScalar(0.002);
    assert.ok(vIn.length() > 2.0, 'expected non-zero swing speed into contact');
    assert.ok(vIn.distanceTo(vOut) < 0.6, `expected C1 velocity continuity, diff=${vIn.distanceTo(vOut)}`);
  });

  it('uses 2-handed grip on backhands and releases off-hand on forehands', () => {
    const bh = [{ t: 2.0, right: -0.5, forward: 0.55, height: 0.95, hand: 'backhand' }];
    for (const dt of [-0.11, 0, 0.25]) {
      const sw = computeSwingState(bh, 2.0 + dt, [0, 13, 0, 0], [0, 12, 1, 0], -1);
      const pose = evaluateFirstPersonPose(sw, 0, 2.0 + dt);
      assert.equal(pose.leftOnRacket, 1, `expected left hand on racket during 2HBH dt=${dt}`);
      assert.ok(pose.leftGripY > 0.1 && pose.leftGripY < 0.22, `expected upper-handle 2HBH grip y, got ${pose.leftGripY}`);
    }

    const fh = [{ t: 5.0, right: 0.6, forward: 0.55, height: 1.05, hand: 'forehand' }];
    for (const dt of [-0.08, 0, 0.25]) {
      const sw = computeSwingState(fh, 5.0 + dt, [0, 13, 0, 0], [0, 12, 1, 0], -1);
      const pose = evaluateFirstPersonPose(sw, 0, 5.0 + dt);
      assert.equal(pose.leftOnRacket, 0, `expected off-hand released during forehand dt=${dt}`);
    }
  });
});

describe('exact contact coincidence and head offset retention', () => {
  it('places racket face center exactly at contact in world space for near and far with head offsets', () => {
    for (const side of ['near', 'far']) {
      const forwardSign = side === 'far' ? 1 : -1;
      const rightSign = -forwardSign;
      for (const hand of ['forehand', 'backhand']) {
        const contact = {
          t: 3.0,
          right: hand === 'forehand' ? 0.68 : -0.58,
          forward: 0.62,
          height: hand === 'forehand' ? 1.24 : 0.72,
          hand,
        };
        const raw = {
          side,
          t: 3.0,
          near: [-1.8, 14.2, 0, 1.4],
          far: [2.1, -13.6, 0, 1.2],
          ball: [0, 0, contact.height, 25],
          head: { dx: 0.23, dy: -0.28, yaw: 0.04, pitch: -0.03 },
          contacts: { [side]: [contact] },
        };
        const state = normalizeState(raw);
        const pov = computePovPose(state);
        const player = side === 'far' ? state.far : state.near;

        // Verify head offsets are retained in POV eye & rotation
        assert.ok(Math.abs(pov.eye[0] - (player[0] + 0.23)) < 1e-9);
        assert.ok(Math.abs(pov.eye[1] - (EYE_HEIGHT - 0.28)) < 1e-9);
        const zeroHeadPov = computePovPose(normalizeState({ ...raw, head: { dx: 0, dy: 0, yaw: 0, pitch: 0 } }));
        // Note: dx also shifts gaze slightly; yaw/pitch offset adds directly when dx=0
        const yawOnlyPov = computePovPose(normalizeState({ ...raw, head: { dx: 0.23, dy: -0.28, yaw: 0, pitch: 0 } }));
        assert.ok(Math.abs(pov.rotation[1] - yawOnlyPov.rotation[1] - 0.04) < 1e-9);
        assert.ok(Math.abs(pov.rotation[0] - yawOnlyPov.rotation[0] - -0.03) < 1e-9);
        assert.ok(Number.isFinite(zeroHeadPov.rotation[0]));

        // Build scene-equivalent transform hierarchy and verify string bed center hits exact contact
        const sw = computeSwingState(state.contacts[side], state.t, player, state.ball, pov.forwardSign);
        const rootPosY = pov.eye[1] - EYE_HEIGHT;
        const pose = evaluateFirstPersonPose(sw, rootPosY, state.t);

        const root = new THREE.Group();
        root.position.set(pov.eye[0], rootPosY, pov.eye[2]);
        root.rotation.set(0, forwardSign > 0 ? Math.PI : 0, 0);

        const anchor = new THREE.Group();
        anchor.position.copy(pose.facePos);
        anchor.quaternion.copy(pose.faceQuat);
        const racket = new THREE.Group();
        racket.position.set(0, -RACKET_FACE_OFFSET_Y, 0);
        anchor.add(racket);
        root.add(anchor);
        root.updateMatrixWorld(true);

        const actualFaceWorld = new THREE.Vector3(0, RACKET_FACE_OFFSET_Y, 0).applyMatrix4(racket.matrixWorld);
        const expectedFaceWorld = new THREE.Vector3(
          pov.eye[0] + contact.right * rightSign,
          contact.height,
          pov.eye[2] + contact.forward * forwardSign
        );
        const missDist = actualFaceWorld.distanceTo(expectedFaceWorld);
        assert.ok(missDist < 1e-6, `${side} ${hand} missed contact by ${missDist} m`);

        // Racket face normal should face down-court toward the net
        const worldNormal = new THREE.Vector3(0, 0, 1).applyQuaternion(
          anchor.getWorldQuaternion(new THREE.Quaternion())
        );
        const forwardAxis = new THREE.Vector3(0, 0, forwardSign);
        assert.ok(
          Math.abs(worldNormal.dot(forwardAxis)) > 0.9,
          `${side} ${hand} string bed not facing forward: dot=${worldNormal.dot(forwardAxis)}`
        );
      }
    }
  });
});

describe('camera gaze stability and sleeve clearance', () => {
  it('avoids camera gaze whipping on fast close-range passes and wide baseline shots', () => {
    // Wide player near left sideline hitting a ball at x=-5.0, z=13.8 (close pass)
    const wideClose = computePovPose(
      normalizeState({
        side: 'near',
        t: 24.4,
        near: [-4.47, 14.38, 0, 3.0],
        far: [2.5, -13.0, 0, 1.0],
        ball: [-4.95, 13.78, 0.95, 30],
        head: { dx: 0.23, dy: -0.55, yaw: 0, pitch: 0 },
      })
    );
    // Gaze should NOT whip to the right when ball is 0.71 m to the player's left
    assert.ok(wideClose.gazeYawRight <= 0.02, `expected gaze toward left or straight, got ${wideClose.gazeYawRight}`);

    // Sweep an incoming 38 m/s cross-court shot passing within 0.5 m of the player
    let prev = null;
    const dt = 0.02;
    for (let u = 0; u <= 1.0; u += 0.02) {
      const bz = -12 + u * 26.8; // passes eyeZ=14.5 at end
      const bx = 3.0 - u * 4.5;
      const by = 1.1;
      const pose = computePovPose(
        normalizeState({
          side: 'near',
          t: u,
          near: [-1.0, 14.5, 0, 1.5],
          far: [2.0, -13.0, 0, 1.0],
          ball: [bx, bz, by, 38],
        })
      );
      if (prev) {
        const yawRate = Math.abs(pose.rotation[1] - prev.rotation[1]) / dt;
        const pitchRate = Math.abs(pose.rotation[0] - prev.rotation[0]) / dt;
        assert.ok(yawRate < 1.2, `camera yaw whipped at ${yawRate.toFixed(2)} rad/s at u=${u.toFixed(2)}`);
        assert.ok(pitchRate < 1.0, `camera pitch whipped at ${pitchRate.toFixed(2)} rad/s at u=${u.toFixed(2)}`);
      }
      prev = pose;
    }
  });

  it('keeps shoulder/sleeve below eye sightline to avoid sleeve occlusion', () => {
    const contacts = [
      { t: 1.0, right: 0.65, forward: 0.55, height: 1.35, hand: 'forehand' },
      { t: 3.0, right: -0.55, forward: 0.55, height: 1.35, hand: 'backhand' },
    ];
    for (let t = 0.5; t <= 3.7; t += 0.02) {
      const sw = computeSwingState(contacts, t, [0, 14, 0, 0], [0, 13, 1.2, 0], -1);
      const pose = evaluateFirstPersonPose(sw, 0, t);
      const shoulderY = EYE_HEIGHT - 0.31;
      const gripPos = new THREE.Vector3(0, 0.075, 0)
        .add(new THREE.Vector3(0, -RACKET_FACE_OFFSET_Y, 0))
        .applyQuaternion(pose.faceQuat)
        .add(pose.facePos);
      // Midpoint elbow is clamped <= EYE_HEIGHT - 0.34 in rig; verify shoulder & elbow stay well below eye
      assert.ok(shoulderY <= EYE_HEIGHT - 0.3);
      assert.ok(gripPos.y < EYE_HEIGHT - 0.12, `grip rose near eye line (${gripPos.y.toFixed(2)}) at t=${t.toFixed(2)}`);
    }
  });
});

describe('arms normalization, headOffsets, and stroke kind metadata', () => {
  it('normalizes rawState.arms, rawState.headOffsets, and contact kind/twoHanded with confidence fallbacks', () => {
    const state = normalizeState({
      side: 'near',
      t: 5.0,
      near: [0.5, 13.0, 0, 1.2],
      far: [-0.8, -13.0, 0, 1.5],
      headOffsets: { near: { dx: 0.14, dy: -0.18 }, far: { dx: -0.21, dy: -0.12 } },
      arms: {
        near: {
          t: 5.0,
          rw: [0.42, 1.15, 0.92],
          lw: [-0.18, 1.2, 0],
          re: [0.35, 1.02, 0.8],
          le: null,
          rs: [0.22, 1.35, 1.4],
          ls: [NaN, 1.35, 0.9],
        },
        far: {
          t: 5.0,
          rw: [-0.35, 1.85, 0.88],
        },
      },
      contacts: {
        near: [{ t: 5.0, right: 0.5, forward: 0.55, height: 1.0, hand: 'backhand', kind: 'slice', twoHanded: false }],
        far: [{ t: 5.4, right: 0.3, forward: 0.4, height: 2.15, hand: 'forehand', kind: 'overhead', twoHanded: false }],
      },
    });

    assert.deepEqual(state.headOffsets.near, { dx: 0.14, dy: -0.18 });
    assert.deepEqual(state.headOffsets.far, { dx: -0.21, dy: -0.12 });
    assert.equal(state.head.dx, 0.14);
    assert.equal(state.head.dy, -0.18);

    assert.deepEqual(state.arms.near.rw, { right: 0.42, height: 1.15, confidence: 0.92 });
    assert.equal(state.arms.near.lw.confidence, 0);
    assert.equal(state.arms.near.le.confidence, 0);
    assert.equal(state.arms.near.rs.confidence, 1);
    assert.equal(state.arms.near.ls.confidence, 0);
    assert.deepEqual(state.arms.far.rw, { right: -0.35, height: 1.85, confidence: 0.88 });
    assert.equal(state.arms.far.re.confidence, 0);

    assert.equal(state.contacts.near[0].kind, 'slice');
    assert.equal(state.contacts.near[0].twoHanded, false);
    assert.equal(state.contacts.far[0].kind, 'overhead');
    assert.equal(state.contacts.far[0].twoHanded, false);
  });
});

describe('measured joints, wrist-driven racket orientation, and stroke kinds', () => {
  it('strongly tracks measured joints during prep/follow/recovery while preserving exact contact and C1 continuity', () => {
    const contact = { t: 4.0, right: 0.62, forward: 0.56, height: 1.08, hand: 'forehand', kind: 'ground', twoHanded: false };
    const highArm = {
      t: 4.0,
      rw: [0.46, 1.48, 0.95],
      lw: [-0.28, 1.25, 0.9],
      re: [0.44, 1.22, 0.92],
      le: [-0.32, 1.1, 0.85],
      rs: [0.22, 1.34, 0.9],
      ls: [-0.2, 1.33, 0.9],
    };
    const lowArm = {
      ...highArm,
      rw: [0.42, 0.78, 0.95],
      re: [0.34, 0.98, 0.92],
    };

    // During prep (-0.28 s) and recovery (+0.52 s), measured wrist height strongly moves the pose.
    for (const dt of [-0.28, 0.52]) {
      const sw = computeSwingState([contact], 4.0 + dt, [0, 13, 0, 0], [0, 12, 1, 0], -1);
      const pHigh = evaluateFirstPersonPose(sw, 0, 4.0 + dt, highArm);
      const pLow = evaluateFirstPersonPose(sw, 0, 4.0 + dt, lowArm);
      assert.ok(
        pHigh.rightWrist.y - pLow.rightWrist.y > 0.25,
        `expected strong wrist response at dt=${dt}, got delta=${(pHigh.rightWrist.y - pLow.rightWrist.y).toFixed(3)}`
      );
      assert.ok(
        pHigh.facePos.y - pLow.facePos.y > 0.2,
        `expected racket to follow measured wrist at dt=${dt}, got delta=${(pHigh.facePos.y - pLow.facePos.y).toFixed(3)}`
      );
    }

    // At contact (dt = 0), racket face center stays exact and shaft aligns toward measured wrist.
    const swAt = computeSwingState([contact], 4.0, [0, 13, 0, 0], [0, 12, 1, 0], -1);
    const poseAtHigh = evaluateFirstPersonPose(swAt, 0, 4.0, highArm);
    const poseAtLow = evaluateFirstPersonPose(swAt, 0, 4.0, lowArm);
    assert.ok(poseAtHigh.facePos.distanceTo(new THREE.Vector3(0.62, 1.08, -0.56)) < 1e-6);
    assert.ok(poseAtLow.facePos.distanceTo(new THREE.Vector3(0.62, 1.08, -0.56)) < 1e-6);
    // High wrist holds racket pointing down toward ball; low wrist holds racket pointing up toward ball.
    assert.ok(poseAtHigh.rightWrist.y > poseAtLow.rightWrist.y + 0.2, 'wrist-driven contact angle did not reflect rw height');

    // Velocity continuity through contact with active measured arms.
    const swBefore = computeSwingState([contact], 4.0 - 0.002, [0, 13, 0, 0], [0, 12, 1, 0], -1);
    const swAfter = computeSwingState([contact], 4.0 + 0.002, [0, 13, 0, 0], [0, 12, 1, 0], -1);
    const pB = evaluateFirstPersonPose(swBefore, 0, 4.0 - 0.002, lowArm).facePos;
    const pA = evaluateFirstPersonPose(swAfter, 0, 4.0 + 0.002, lowArm).facePos;
    const vIn = poseAtLow.facePos.clone().sub(pB).divideScalar(0.002);
    const vOut = pA.clone().sub(poseAtLow.facePos).divideScalar(0.002);
    assert.ok(vIn.distanceTo(vOut) < 0.7, `expected C1 velocity continuity with arms, diff=${vIn.distanceTo(vOut)}`);
  });

  it('enforces plausible arm lengths even when raw joints are noisy or over-extended', () => {
    const contact = { t: 2.0, right: 0.6, forward: 0.55, height: 1.05, hand: 'forehand', kind: 'ground', twoHanded: false };
    const extremeArms = {
      t: 1.7,
      rw: [1.65, 2.35, 1.0],
      lw: [-1.4, 0.2, 1.0],
      re: [1.2, 1.9, 1.0],
      le: [-0.9, 0.5, 1.0],
      rs: [0.22, 1.33, 1.0],
      ls: [-0.22, 1.33, 1.0],
    };
    const sw = computeSwingState([contact], 1.7, [0, 13, 0, 0], [0, 12, 1, 0], -1);
    const pose = evaluatePlayerArmPose(sw, 0, 1.7, extremeArms, { firstPerson: false });
    const upperLenR = pose.rightShoulder.distanceTo(pose.rightElbow);
    const foreLenR = pose.rightElbow.distanceTo(pose.rightWrist);
    const upperLenL = pose.leftShoulder.distanceTo(pose.leftElbow);
    const foreLenL = pose.leftElbow.distanceTo(pose.leftWrist);
    assert.ok(upperLenR >= 0.25 && upperLenR <= 0.36, `implausible right upper arm ${upperLenR}`);
    assert.ok(foreLenR >= 0.22 && foreLenR <= 0.33, `implausible right forearm ${foreLenR}`);
    assert.ok(upperLenL >= 0.25 && upperLenL <= 0.36, `implausible left upper arm ${upperLenL}`);
    assert.ok(foreLenL >= 0.22 && foreLenL <= 0.33, `implausible left forearm ${foreLenL}`);
  });

  it('distinguishes all six stroke kinds and one-handed vs two-handed strokes', () => {
    const evalKind = (kind, hand = 'forehand', twoHanded = false, height = 1.0) => {
      const contact = { t: 3.0, right: hand === 'forehand' ? 0.55 : -0.52, forward: 0.58, height, hand, kind, twoHanded };
      const swPrep = computeSwingState([contact], 3.0 - 0.11, [0, 13, 0, 0], [0, 12, 1, 0], -1);
      const swAt = computeSwingState([contact], 3.0, [0, 13, 0, 0], [0, 12, 1, 0], -1);
      const swFollow = computeSwingState([contact], 3.0 + 0.4, [0, 13, 0, 0], [0, 12, 1, 0], -1);
      return {
        prep: evaluatePlayerArmPose(swPrep, 0, 3.0 - 0.11),
        at: evaluatePlayerArmPose(swAt, 0, 3.0),
        follow: evaluatePlayerArmPose(swFollow, 0, 3.0 + 0.4),
      };
    };

    const slice = evalKind('slice', 'backhand', false, 1.0);
    const lob = evalKind('lob', 'forehand', false, 0.95);
    const overhead = evalKind('overhead', 'forehand', false, 2.2);
    const volley = evalKind('volley', 'forehand', false, 1.15);
    const drop = evalKind('drop', 'forehand', false, 1.0);
    const ground = evalKind('ground', 'forehand', false, 1.0);

    // Slice moves high-to-low with open face.
    assert.ok(slice.prep.facePos.y > slice.at.facePos.y + 0.2);
    assert.ok(slice.follow.facePos.y < slice.at.facePos.y);
    const sliceNormal = new THREE.Vector3(0, 0, 1).applyQuaternion(slice.at.faceQuat);
    assert.ok(sliceNormal.y > 0.2, `expected open slice face, got y=${sliceNormal.y}`);

    // Lob moves low-to-high with steeply open face.
    assert.ok(lob.prep.facePos.y < lob.at.facePos.y);
    assert.ok(lob.follow.facePos.y > lob.at.facePos.y + 0.35);
    const lobNormal = new THREE.Vector3(0, 0, 1).applyQuaternion(lob.at.faceQuat);
    assert.ok(lobNormal.y > 0.35, `expected steeply open lob face, got y=${lobNormal.y}`);

    // Overhead reaches high and whips downward across body.
    assert.ok(overhead.prep.facePos.y > 1.45);
    assert.ok(overhead.follow.facePos.y < overhead.at.facePos.y - 0.6);

    // Volley & drop are more compact in takeback depth than groundstroke.
    assert.ok(-volley.prep.facePos.z > -ground.prep.facePos.z + 0.1, 'volley takeback should stay farther in front');
    assert.ok(-drop.prep.facePos.z > -ground.prep.facePos.z + 0.08, 'drop takeback should stay compact in front');

    // 1H backhand vs 2H backhand grip & counter-balance arm.
    const bh1H = evalKind('ground', 'backhand', false, 0.96);
    const bh2H = evalKind('ground', 'backhand', true, 0.96);
    assert.equal(bh1H.at.leftOnRacket, 0);
    assert.equal(bh2H.at.leftOnRacket, 1);
    assert.ok(bh1H.follow.leftOffPos.z > 0.05, '1HBH should extend off-hand back for counter-balance');
  });

  it('prevents first-person camera clipping even with adversarial arm joints near eye', () => {
    const contact = { t: 6.0, right: 0.52, forward: 0.56, height: 1.1, hand: 'forehand', kind: 'ground', twoHanded: false };
    const eyeSpaceArms = {
      t: 5.8,
      rw: [0.02, EYE_HEIGHT, 1.0],
      lw: [-0.02, EYE_HEIGHT, 1.0],
      re: [0.04, EYE_HEIGHT - 0.02, 1.0],
      le: [-0.04, EYE_HEIGHT - 0.02, 1.0],
      rs: [0.18, EYE_HEIGHT - 0.1, 1.0],
      ls: [-0.18, EYE_HEIGHT - 0.1, 1.0],
    };
    const eye = new THREE.Vector3(0, EYE_HEIGHT, 0);
    for (const dt of [-0.6, -0.35, -0.2, 0.25, 0.5]) {
      const sw = computeSwingState([contact], 6.0 + dt, [0, 13, 0, 0], [0, 12, 1, 0], -1);
      const pose = evaluateFirstPersonPose(sw, 0, 6.0 + dt, eyeSpaceArms);
      for (const [label, pt] of [
        ['rightWrist', pose.rightWrist],
        ['leftWrist', pose.leftWrist],
        ['rightElbow', pose.rightElbow],
        ['leftElbow', pose.leftElbow],
        ['facePos', pose.facePos],
      ]) {
        assert.ok(pt.distanceTo(eye) >= 0.22, `${label} clipped eye sphere (${pt.distanceTo(eye).toFixed(3)} m) at dt=${dt}`);
      }
    }
  });
});

describe('actual WebGL rendering of first-person and opponent strokes', () => {
  it('renders distinct strokes, exact contacts, grounded opponent, and unclipped visible racket in WebGL', async () => {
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
      await page.goto(baseUrl);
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

        const readFrameStats = () => {
          const copy = document.createElement('canvas');
          copy.width = 160;
          copy.height = 90;
          const ctx = copy.getContext('2d');
          ctx.drawImage(canvas, 0, 0, 160, 90);
          const data = ctx.getImageData(0, 0, 160, 90).data;
          let sum = 0;
          for (let i = 0; i < data.length; i += 4) sum += data[i] + data[i + 1] + data[i + 2];
          return { meanLuma: sum / (160 * 90 * 3), data: Array.from(data.slice(0, 4000)) };
        };

        const renderAndInspect = (rawState) => {
          api.render(rawState);
          api.scene.updateMatrixWorld(true);
          const oppFace = new THREE_MOD.Vector3(0, RACKET_FACE_OFFSET_Y, 0).applyMatrix4(
            api.opponent.oppRacket.matrixWorld
          );
          const povFace = new THREE_MOD.Vector3(0, RACKET_FACE_OFFSET_Y, 0).applyMatrix4(
            api.povRig.racket.matrixWorld
          );
          const povGrip = new THREE_MOD.Vector3(0, 0.075, 0).applyMatrix4(api.povRig.racket.matrixWorld);
          const camLocalFace = povFace.clone().applyMatrix4(api.camera.matrixWorldInverse);
          const camLocalGrip = povGrip.clone().applyMatrix4(api.camera.matrixWorldInverse);
          const ndcFace = povFace.clone().project(api.camera);
          const oppBox = new THREE_MOD.Box3().setFromObject(api.opponent.root);
          const stats = readFrameStats();
          return {
            oppFace: oppFace.toArray(),
            povFace: povFace.toArray(),
            camDistFace: camLocalFace.length(),
            camDistGrip: camLocalGrip.length(),
            ndcFace: ndcFace.toArray(),
            oppMinY: oppBox.min.y,
            meanLuma: stats.meanLuma,
            sampleBytes: stats.data,
          };
        };

        // 1. Opponent exact contact with headOffsets + arms + crouch.
        const oppContact = { t: 2.0, right: -0.56, forward: 0.58, height: 1.02, hand: 'backhand', kind: 'slice', twoHanded: false };
        const resOppContact = renderAndInspect({
          side: 'near',
          t: 2.0,
          near: [0, 12.5, 0, 0],
          far: [1.4, -11.8, 0, 1.8],
          ball: [1.4 - 0.16 + 0.56, -11.8 + 0.58, 1.02, 24],
          headOffsets: { near: { dx: 0.05, dy: 0 }, far: { dx: -0.16, dy: -0.22 } },
          arms: {
            far: {
              t: 2.0,
              rw: [-0.36, 1.15, 0.95],
              lw: [-0.15, 1.1, 0.8],
              re: [-0.22, 1.12, 0.9],
              le: [-0.24, 1.05, 0.8],
              rs: [-0.18, 1.24, 0.9],
              ls: [0.22, 1.22, 0.9],
            },
          },
          contacts: { near: [], far: [oppContact] },
        });

        // 2. First-person exact contact with headOffsets + arms, plus ready visibility with low wrist.
        const povContact = { t: 5.0, right: 0.64, forward: 0.56, height: 1.12, hand: 'forehand', kind: 'ground', twoHanded: false };
        const resPovContact = renderAndInspect({
          side: 'near',
          t: 5.0,
          near: [-1.2, 13.0, 0, 1.5],
          far: [0.5, -12.5, 0, 1.0],
          ball: [-1.2 + 0.2 + 0.64, 13.0 - 0.56, 1.12, 26],
          headOffsets: { near: { dx: 0.2, dy: -0.14 }, far: { dx: 0, dy: 0 } },
          arms: {
            near: {
              t: 5.0,
              rw: [0.42, 0.86, 0.95],
              re: [0.34, 0.98, 0.9],
              rs: [0.2, 1.2, 0.9],
            },
          },
          contacts: { near: [povContact], far: [] },
        });

        const resReadyLowArm = renderAndInspect({
          side: 'near',
          t: 8.0,
          near: [0, 13.0, 0, 0],
          far: [0, -12.5, 0, 0],
          ball: [0, -2.0, 1.0, 20],
          headOffsets: { near: { dx: 0, dy: 0 }, far: { dx: 0, dy: 0 } },
          arms: {
            near: {
              t: 8.0,
              rw: [0.25, 0.72, 0.95],
              lw: [-0.2, 0.75, 0.95],
              re: [0.28, 0.95, 0.9],
              le: [-0.28, 0.96, 0.9],
            },
          },
          contacts: { near: [], far: [] },
        });

        // 3. Compare rendered pixels between opponent overhead prep vs slice follow.
        const resOppOverhead = renderAndInspect({
          side: 'near',
          t: 10.0 - 0.11,
          near: [0, 12.5, 0, 0],
          far: [0, -8.5, 0, 0.5],
          ball: [0.2, -8.1, 2.25, 18],
          contacts: {
            near: [],
            far: [{ t: 10.0, right: -0.2, forward: 0.4, height: 2.25, hand: 'forehand', kind: 'overhead', twoHanded: false }],
          },
        });
        const resOppSlice = renderAndInspect({
          side: 'near',
          t: 10.0 + 0.3,
          near: [0, 12.5, 0, 0],
          far: [0, -8.5, 0, 0.5],
          ball: [0.2, -8.1, 0.85, 18],
          contacts: {
            near: [],
            far: [{ t: 10.0, right: -0.2, forward: 0.4, height: 0.9, hand: 'backhand', kind: 'slice', twoHanded: false }],
          },
        });

        let pixelDiff = 0;
        for (let i = 0; i < resOppOverhead.sampleBytes.length; i++) {
          pixelDiff += Math.abs(resOppOverhead.sampleBytes[i] - resOppSlice.sampleBytes[i]);
        }

        // 4. Opponent prep driven strongly by arms.far vs confidence=0 fallback.
        const oppPrepContact = { t: 12.0, right: 0.55, forward: 0.55, height: 1.05, hand: 'forehand', kind: 'ground', twoHanded: false };
        const resOppArmHigh = renderAndInspect({
          side: 'near',
          t: 11.75,
          near: [0, 12.5, 0, 0],
          far: [0, -10.5, 0, 0.4],
          ball: [0, 0, 1.2, 20],
          arms: { far: { t: 11.75, rw: [0.45, 1.65, 0.95], re: [0.38, 1.42, 0.9], rs: [0.2, 1.35, 0.9] } },
          contacts: { near: [], far: [oppPrepContact] },
        });
        const resOppArmLow = renderAndInspect({
          side: 'near',
          t: 11.75,
          near: [0, 12.5, 0, 0],
          far: [0, -10.5, 0, 0.4],
          ball: [0, 0, 1.2, 20],
          arms: { far: { t: 11.75, rw: [0.45, 0.8, 0.95], re: [0.38, 1.02, 0.9], rs: [0.2, 1.35, 0.9] } },
          contacts: { near: [], far: [oppPrepContact] },
        });
        const resOppZeroConf = renderAndInspect({
          side: 'near',
          t: 11.75,
          near: [0, 12.5, 0, 0],
          far: [0, -10.5, 0, 0.4],
          ball: [0, 0, 1.2, 20],
          arms: { far: { t: 11.75, rw: [0.45, 2.5, 0], re: [0.38, 2.2, 0] } },
          contacts: { near: [], far: [oppPrepContact] },
        });

        // 5. First-person overhead stroke stays clear of camera near plane.
        const resPovOverhead = renderAndInspect({
          side: 'near',
          t: 15.0 - 0.11,
          near: [0, 13.0, 0, 0],
          far: [0, -12.5, 0, 0],
          ball: [0.2, 12.5, 2.2, 15],
          contacts: {
            near: [{ t: 15.0, right: 0.25, forward: 0.42, height: 2.2, hand: 'forehand', kind: 'overhead', twoHanded: false }],
            far: [],
          },
        });

        api.dispose();
        return {
          resOppContact,
          resPovContact,
          resReadyLowArm,
          pixelDiff,
          resOppArmHigh,
          resOppArmLow,
          resOppZeroConf,
          resPovOverhead,
        };
      });

      assert.deepEqual(errors, []);
      assert.ok(report.resOppContact.meanLuma > 10, 'rendered scene should not be blank');

      // Opponent world contact coincidence with far headOffset (-0.16) and rightSign (-1):
      // expected x = 1.4 + (-0.16) + (-0.56)*(-1) = 1.80, y = 1.02, z = -11.8 + 0.58 = -11.22
      const oppErr = Math.hypot(
        report.resOppContact.oppFace[0] - 1.8,
        report.resOppContact.oppFace[1] - 1.02,
        report.resOppContact.oppFace[2] - -11.22
      );
      assert.ok(oppErr < 1e-4, `opponent contact missed by ${oppErr} m`);
      assert.ok(report.resOppContact.oppMinY >= -0.05, `opponent sank into court: minY=${report.resOppContact.oppMinY}`);

      // First-person world contact coincidence with near headOffset (0.20) and arms:
      // expected x = -1.2 + 0.20 + 0.64 = -0.36, y = 1.12, z = 13.0 - 0.56 = 12.44
      const povErr = Math.hypot(
        report.resPovContact.povFace[0] - -0.36,
        report.resPovContact.povFace[1] - 1.12,
        report.resPovContact.povFace[2] - 12.44
      );
      assert.ok(povErr < 1e-4, `first-person contact missed by ${povErr} m`);
      assert.ok(report.resPovContact.camDistGrip >= 0.22, 'POV grip clipped camera sphere');

      // Ready pose with low measured arm keeps racket visible inside camera frustum.
      const [nx, ny, nz] = report.resReadyLowArm.ndcFace;
      assert.ok(Math.abs(nx) <= 1.0 && Math.abs(ny) <= 1.0 && nz > -1 && nz < 1, `ready racket out of frustum: ${[nx, ny, nz]}`);
      assert.ok(report.resReadyLowArm.camDistFace >= 0.3 && report.resReadyLowArm.camDistGrip >= 0.22);

      // Actual rendered pixels differ visibly across opponent stroke kinds/phases.
      assert.ok(report.pixelDiff > 500, `expected visible pixel diff between opponent overhead and slice, got ${report.pixelDiff}`);

      // Opponent measured arms move rendered racket strongly; zero-confidence falls back cleanly.
      assert.ok(
        report.resOppArmHigh.oppFace[1] - report.resOppArmLow.oppFace[1] > 0.35,
        'expected opponent racket height to respond strongly to arms.far'
      );
      assert.ok(Number.isFinite(report.resOppZeroConf.oppFace[1]) && report.resOppZeroConf.oppFace[1] < 1.8);

      // First-person overhead clears camera head sphere.
      assert.ok(report.resPovOverhead.camDistFace >= 0.24 && report.resPovOverhead.camDistGrip >= 0.22);
    } finally {
      if (browser) await browser.close();
      await server.close();
    }
  });
});
