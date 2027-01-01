import assert from 'node:assert/strict';
import test from 'node:test';
import { corners } from '../src/model.js';
import {
  BALL_RADIUS_M,
  NOMINAL_EYE_HEIGHT_M,
  ZERO_HEAD,
  addCalibrationCorner,
  buildRenderFrame,
  clearHeadTrack,
  createDemoState,
  createVideoState,
  estimateCameraFromCorners,
  estimateHeadOffset,
  extractPatch,
  markAtCurrentTime,
  matchPatch,
  resetCorners,
  setManualHeadPoint,
  undoLast,
  upsertTrackedHeadPoint,
} from '../src/tracking.js';

function makePinholeCamera(camPos, target, focalNorm, aspect) {
  const fwd = [target[0] - camPos[0], target[1] - camPos[1], target[2] - camPos[2]];
  const fLen = Math.hypot(...fwd);
  const zAxis = fwd.map((v) => v / fLen); // cam +Z

  const worldUp = [0, 1, 0];
  // right = zAxis x worldUp
  const rRaw = [
    zAxis[1] * worldUp[2] - zAxis[2] * worldUp[1],
    zAxis[2] * worldUp[0] - zAxis[0] * worldUp[2],
    zAxis[0] * worldUp[1] - zAxis[1] * worldUp[0],
  ];
  const rLen = Math.hypot(...rRaw);
  const xAxis = rRaw.map((v) => v / rLen); // cam +X (right)
  // cam +Y (down) = zAxis x xAxis
  const yAxis = [
    zAxis[1] * xAxis[2] - zAxis[2] * xAxis[1],
    zAxis[2] * xAxis[0] - zAxis[0] * xAxis[2],
    zAxis[0] * xAxis[1] - zAxis[1] * xAxis[0],
  ];

  return function project([X, Y, Z]) {
    const p = [X - camPos[0], Y - camPos[1], Z - camPos[2]];
    const xc = p[0] * xAxis[0] + p[1] * xAxis[1] + p[2] * xAxis[2];
    const yc = p[0] * yAxis[0] + p[1] * yAxis[1] + p[2] * yAxis[2];
    const zc = p[0] * zAxis[0] + p[1] * zAxis[1] + p[2] * zAxis[2];
    const uc = (xc / zc) * focalNorm;
    const vc = (yc / zc) * focalNorm;
    return [uc / aspect + 0.5, vc + 0.5];
  };
}

test('3D camera recovery and head offset estimation match ground truth for centered and angled TV cameras', () => {
  const aspect = 16 / 9;
  for (const [camPos, target, f] of [
    [[0, 9.5, 25], [0, 0, -1], 1.35],
    [[3.2, 11.0, 27], [-0.4, 0, 0.5], 1.5],
  ]) {
    const project = makePinholeCamera(camPos, target, f, aspect);
    const cornerUV = corners.map(([x, z]) => project([x, 0, z]));
    const cam = estimateCameraFromCorners(cornerUV, aspect);
    assert.ok(cam, 'camera calibration should succeed');
    assert.ok(Math.abs(cam.f - f) < 1e-4, `focal mismatch: ${cam.f} vs ${f}`);
    assert.ok(Math.abs(cam.C[1] - camPos[1]) < 1e-3, `cam height mismatch: ${cam.C[1]} vs ${camPos[1]}`);

    // Near player leaning right by +0.28 m with eye height 1.52 m.
    const feetNear = [-1.4, 12.1];
    const headNearUV = project([feetNear[0] + 0.28, 1.52, feetNear[1]]);
    const estNear = estimateHeadOffset(cam, feetNear, headNearUV);
    assert.ok(estNear);
    assert.ok(Math.abs(estNear.dx - 0.28) < 1e-3, `near dx ${estNear.dx}`);
    assert.ok(Math.abs(estNear.eyeHeight - 1.52) < 1e-3, `near eye ${estNear.eyeHeight}`);
    assert.ok(Math.abs(estNear.dy - (1.52 - NOMINAL_EYE_HEIGHT_M)) < 1e-3);
    assert.equal(estNear.yaw, 0);
    assert.equal(estNear.pitch, 0);

    // Far player leaning left by -0.34 m with eye height 1.78 m.
    const feetFar = [1.8, -12.4];
    const headFarUV = project([feetFar[0] - 0.34, 1.78, feetFar[1]]);
    const estFar = estimateHeadOffset(cam, feetFar, headFarUV);
    assert.ok(estFar);
    assert.ok(Math.abs(estFar.dx - -0.34) < 1e-3, `far dx ${estFar.dx}`);
    assert.ok(Math.abs(estFar.eyeHeight - 1.78) < 1e-3, `far eye ${estFar.eyeHeight}`);
  }
});

test('local ZNCC patch tracker locates shifted head under brightness change and rejects occlusion', () => {
  const w = 160;
  const h = 120;
  const renderHeadFrame = (cx, cy, brightnessShift = 0, occluded = false) => {
    const rgba = new Uint8ClampedArray(w * h * 4);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const i = (y * w + x) * 4;
        // Court background texture
        let r = 35 + ((x * 3 + y * 5) % 12);
        let g = 95 + ((x + y) % 10);
        let b = 60;
        if (!occluded) {
          const dx = x - cx;
          const dy = y - cy;
          const d2 = dx * dx + dy * dy;
          if (d2 <= 36) {
            // Distinct skin/cap head pattern
            r = dy < -1 ? 235 : 210;
            g = dy < -1 ? 235 : 165;
            b = dy < -1 ? 240 : 130;
            if (Math.abs(dx) <= 2 && Math.abs(dy - 1) <= 1) {
              r = 45;
              g = 35;
              b = 30;
            }
          }
        }
        rgba[i] = Math.max(0, Math.min(255, r + brightnessShift));
        rgba[i + 1] = Math.max(0, Math.min(255, g + brightnessShift));
        rgba[i + 2] = Math.max(0, Math.min(255, b + brightnessShift));
        rgba[i + 3] = 255;
      }
    }
    return rgba;
  };

  const f0 = renderHeadFrame(60, 50, 0);
  const anchor = extractPatch(f0, w, h, 60, 50, 7);
  assert.ok(anchor);

  const f1 = renderHeadFrame(66.4, 52.2, 25);
  const m1 = matchPatch(anchor, anchor, f1, w, h, 61, 50, 18);
  assert.ok(m1);
  assert.ok(Math.abs(m1.x - 66.4) < 0.8, `expected x ~66.4, got ${m1.x}`);
  assert.ok(Math.abs(m1.y - 52.2) < 0.8, `expected y ~52.2, got ${m1.y}`);
  assert.ok(m1.confidence > 0.75, `expected high confidence, got ${m1.confidence}`);

  const fOcc = renderHeadFrame(66, 52, 0, true);
  const mOcc = matchPatch(anchor, anchor, fOcc, w, h, 66, 52, 18);
  assert.ok(mOcc);
  assert.ok(mOcc.confidence < 0.45, `expected low confidence on occlusion, got ${mOcc.confidence}`);
});

test('calibration, rally marks, head correction replacement, and undo work end to end', () => {
  const aspect = 16 / 9;
  const project = makePinholeCamera([0, 10, 26], [0, 0, 0], 1.4, aspect);
  const state = createVideoState(5.0, aspect);

  // Collinear 4th corner fails and rolls back cleanly.
  assert.equal(addCalibrationCorner(state, 0.2, 0.2).ok, true);
  assert.equal(addCalibrationCorner(state, 0.8, 0.2).ok, true);
  assert.equal(addCalibrationCorner(state, 0.5, 0.2).ok, true);
  const bad = addCalibrationCorner(state, 0.9, 0.2);
  assert.equal(bad.ok, false);
  assert.equal(state.corners.length, 3);

  // Undo back to 0, then calibrate real corners.
  while (undoLast(state)) {}
  assert.equal(state.corners.length, 0);
  for (const [x, z] of corners) {
    const [u, v] = project([x, 0, z]);
    assert.equal(addCalibrationCorner(state, u, v).ok, true);
  }
  assert.ok(state.toCourt);
  assert.ok(state.camera);

  // Mark feet, bounce, and hit.
  const nearUV = project([-1.0, 0, 12.0]);
  const hitUV = project([-0.8, 0, 11.5]);
  const bounceUV = project([1.2, 0, -7.0]);
  assert.equal(markAtCurrentTime(state, 'near', 1.0, nearUV[0], nearUV[1]).ok, true);
  assert.equal(markAtCurrentTime(state, 'nearHit', 1.0, hitUV[0], hitUV[1], 1.15).ok, true);
  assert.equal(markAtCurrentTime(state, 'bounce', 1.8, bounceUV[0], bounceUV[1], 5).ok, true);

  assert.equal(state.hits.near.length, 1);
  assert.equal(state.tracks.ball[1][3], BALL_RADIUS_M);

  // Mark manual head anchor at t=1.0, add tracked frames, then correct at t=1.2.
  const headUV = project([-1.0 + 0.22, 1.54, 12.0]);
  assert.equal(markAtCurrentTime(state, 'nearHead', 1.0, headUV[0], headUV[1]).ok, true);
  upsertTrackedHeadPoint(state.headTracks.near, 1.1, headUV[0], headUV[1], 0.9);
  upsertTrackedHeadPoint(state.headTracks.near, 1.2, headUV[0] + 0.05, headUV[1], 0.85);
  upsertTrackedHeadPoint(state.headTracks.near, 1.3, headUV[0] + 0.08, headUV[1], 0.8);

  state.t = 1.0;
  const frame = buildRenderFrame(state);
  assert.ok(Math.abs(frame.payload.head.dx - 0.22) < 0.01);
  assert.ok(Math.abs(frame.payload.head.dy - (1.54 - NOMINAL_EYE_HEIGHT_M)) < 0.01);

  // Manual correction at t=1.2 strips later stale tracked points (1.3) while keeping 1.1.
  state.headTracks.near = setManualHeadPoint(state.headTracks.near, 1.2, headUV[0], headUV[1]);
  assert.deepEqual(
    state.headTracks.near.map((p) => [p.t, p.source]),
    [
      [1.0, 'manual'],
      [1.1, 'tracked'],
      [1.2, 'manual'],
    ]
  );

  // Demo state outputs zero head offsets.
  const demoState = createDemoState();
  const demoFrame = buildRenderFrame(demoState);
  assert.deepEqual(demoFrame.payload.head, ZERO_HEAD);

  assert.equal(clearHeadTrack(state, 'near'), true);
  assert.equal(state.headTracks.near.length, 0);
  assert.equal(undoLast(state), true);
  assert.equal(state.headTracks.near.length, 3);
  assert.equal(resetCorners(state), true);
  assert.equal(state.corners.length, 0);
  assert.equal(undoLast(state), true);
  assert.equal(state.corners.length, 4);
});

