import { readFileSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import * as THREE from 'three';
import { EYE_HEIGHT, RACKET_FACE_OFFSET_Y, RACKET_GRIP_Y, solveTwoBoneIK } from '../src/armPose.js';
import { prepareArmTrack } from '../src/armTrack.js';
import { prepareMotion } from '../src/motion.js';
import {
  computePovPose,
  computeSwingState,
  evaluateFirstPersonPose,
  evaluatePlayerArmPose,
  normalizeState,
} from '../src/scene.js';

const FPS = 50;
const DT = 1 / FPS;
const FLIP_WARN_DEG = 25;
const FLIP_SEVERE_DEG = 45;
const SHAFT_MISMATCH_DEG = 45;
const SHAFT_INVERT_DEG = 135;
const WRIST_BEND_WARN_DEG = 105;
const WRIST_BEND_SEVERE_DEG = 135;
const MAX_ANAT_REACH_M = 0.62;
const MIN_PROJ_LEN = 0.2;
const MIN_SHAFT_CONF = 0.25;

const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
const lerp = (a, b, t) => a + (b - a) * t;
const radToDeg = (r) => (r * 180) / Math.PI;
const smoothstep = (e0, e1, x) => {
  const u = clamp((x - e0) / (e1 - e0), 0, 1);
  return u * u * (3 - 2 * u);
};

function readJson(filePath) {
  return JSON.parse(readFileSync(resolve(filePath), 'utf8').replace(/^\uFEFF/, ''));
}

function summarize(values) {
  if (!values.length) {
    return { count: 0, mean: 0, med: 0, p95: 0, p99: 0, max: 0 };
  }
  const sorted = values.slice().sort((a, b) => a - b);
  let sum = 0;
  for (let i = 0; i < sorted.length; i++) sum += sorted[i];
  const q = (p) => sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * p))];
  return {
    count: sorted.length,
    mean: sum / sorted.length,
    med: q(0.5),
    p95: q(0.95),
    p99: q(0.99),
    max: sorted[sorted.length - 1],
  };
}

function angleBetweenDeg(a, b, doubleSided = false) {
  const d = clamp(a.dot(b), -1, 1);
  return radToDeg(Math.acos(doubleSided ? Math.abs(d) : d));
}

/**
 * Replicate povRig.update() in src/scene.js exactly in player-root local space
 * (+X = player's right, +Y = up, -Z = toward net).
 */
function evalPovRenderPose(state, t) {
  const pov = computePovPose(state);
  const side = state.side;
  const player = state[side];
  const contacts = state.contacts[side].length ? state.contacts[side] : state.hits[side];
  const swing = computeSwingState(contacts, t, player, state.ball, pov.forwardSign);
  const rootPosY = pov.eye[1] - EYE_HEIGHT;
  const armSample = state.arms[side];
  const pose = evaluateFirstPersonPose(swing, rootPosY, t, armSample);

  const facePos = pose.facePos.clone();
  const faceQuat = pose.faceQuat.clone();
  const leftOffPos = pose.leftOffPos.clone();
  let rightElbow = pose.rightElbow.clone();

  const readyMix = clamp(pose.readyVisibleMix || 0, 0, 1);
  if (readyMix > 0) {
    const followGain = 0.85 * readyMix;
    const gPitch = pov.gazePitch || 0;
    const gYawR = pov.gazeYawRight || 0;
    const viewPivot = new THREE.Vector3(0, EYE_HEIGHT, 0);
    const viewQuat = new THREE.Quaternion().setFromEuler(
      new THREE.Euler(gPitch * followGain, -gYawR * followGain, 0, 'YXZ')
    );

    facePos.sub(viewPivot).applyQuaternion(viewQuat).add(viewPivot);
    const tracked = smoothstep(0.08, 0.85, armSample?.shaft?.confidence ?? 0);
    faceQuat.premultiply(viewQuat.clone().slerp(new THREE.Quaternion(), tracked));

    const fullCamQuat = new THREE.Quaternion().setFromEuler(new THREE.Euler(gPitch, -gYawR, 0, 'YXZ'));
    const invCamQuat = fullCamQuat.clone().invert();
    const camRel = facePos.clone().sub(viewPivot).applyQuaternion(invCamQuat);
    const camDepth = -camRel.z;
    if (camDepth > 0.25 && camRel.y < -0.56 * camDepth) {
      camRel.y = lerp(camRel.y, -0.56 * camDepth, readyMix);
      facePos.copy(viewPivot).add(camRel.applyQuaternion(fullCamQuat));
    }

    const gripLocal = new THREE.Vector3(0, RACKET_GRIP_Y - RACKET_FACE_OFFSET_Y, 0)
      .applyQuaternion(faceQuat)
      .add(facePos);
    const reHint = rightElbow.clone().sub(viewPivot).applyQuaternion(viewQuat).add(viewPivot);
    rightElbow = solveTwoBoneIK(pose.rightShoulder, gripLocal, reHint);
  }

  const axisY = new THREE.Vector3(0, 1, 0).applyQuaternion(faceQuat).normalize();
  const faceNormal = new THREE.Vector3(0, 0, 1).applyQuaternion(faceQuat).normalize();
  const gripPos = facePos.clone().addScaledVector(axisY, RACKET_GRIP_Y - RACKET_FACE_OFFSET_Y);

  return {
    swing,
    pose,
    facePos,
    faceQuat,
    axisY,
    faceNormal,
    shoulder: pose.rightShoulder.clone(),
    elbow: rightElbow,
    wrist: gripPos,
  };
}

/**
 * Replicate opponent.update() in src/scene.js exactly in opponent-root local space
 * (+X = opponent's right, +Y = up, -Z = toward net).
 */
function evalOppRenderPose(stateForOppView, oppSide, t) {
  const pov = computePovPose(stateForOppView);
  const opp = stateForOppView[oppSide];
  const oppForwardSign = -pov.forwardSign;
  const oppRightSign = -oppForwardSign;
  const contacts = stateForOppView.contacts[oppSide].length
    ? stateForOppView.contacts[oppSide]
    : stateForOppView.hits[oppSide];
  const swing = computeSwingState(contacts, t, opp, stateForOppView.ball, oppForwardSign);

  const oppHeadOffset = stateForOppView.headOffsets[oppSide];
  const headDx = oppHeadOffset && Number.isFinite(oppHeadOffset.dx) ? oppHeadOffset.dx : 0;
  const headDy = oppHeadOffset && Number.isFinite(oppHeadOffset.dy) ? oppHeadOffset.dy : 0;
  const eyeOffsetLocalX = headDx * oppRightSign;

  const pose = evaluatePlayerArmPose(swing, opp[2], t, stateForOppView.arms[oppSide], {
    firstPerson: false,
    shoulderOffsetY: headDy * 0.7,
  });

  const bodyTurn = pose.torsoYaw * 1.4;
  const swingDip = swing.active ? 0.04 : 0;
  const strideAmp = clamp((opp[3] || 0) / 5.5, 0, 0.55);
  const hipsY = clamp(0.9 - swingDip + Math.abs(Math.cos(t * 10)) * 0.03 * strideAmp + headDy * 0.55, 0.68, 1.05);
  const shoulderMidX = eyeOffsetLocalX + (pose.rightShoulder.x + pose.leftShoulder.x) * 0.5;
  const ubX = clamp(shoulderMidX * 0.75, -0.34, 0.34);
  const ubRz = clamp((pose.rightShoulder.y - pose.leftShoulder.y) * 0.55, -0.25, 0.25);

  const ubGroup = new THREE.Group();
  ubGroup.position.set(ubX, hipsY, 0);
  ubGroup.rotation.set(0, bodyTurn, ubRz, 'XYZ');
  const shNode = new THREE.Group();
  shNode.position.set(0.23, 0.48, 0);
  ubGroup.add(shNode);
  ubGroup.updateMatrixWorld(true);
  const shoulderLocal = new THREE.Vector3().setFromMatrixPosition(shNode.matrixWorld);

  const facePos = new THREE.Vector3(eyeOffsetLocalX + pose.facePos.x, pose.facePos.y, pose.facePos.z);
  const faceQuat = pose.faceQuat.clone();
  const axisY = new THREE.Vector3(0, 1, 0).applyQuaternion(faceQuat).normalize();
  const faceNormal = new THREE.Vector3(0, 0, 1).applyQuaternion(faceQuat).normalize();
  const gripPos = facePos.clone().addScaledVector(axisY, RACKET_GRIP_Y - RACKET_FACE_OFFSET_Y);

  const elbowHint = new THREE.Vector3(
    eyeOffsetLocalX + pose.rightElbow.x,
    pose.rightElbow.y,
    pose.rightElbow.z
  );
  const elbowLocal = solveTwoBoneIK(shoulderLocal, gripPos, elbowHint);

  return {
    swing,
    pose,
    facePos,
    faceQuat,
    axisY,
    faceNormal,
    shoulder: shoulderLocal,
    elbow: elbowLocal,
    wrist: gripPos,
    eyeOffsetLocalX,
  };
}

function ballVelLocal(motionFn, tPre, tPost, sign) {
  const f0 = motionFn(tPre);
  const f1 = motionFn(tPost);
  const v = new THREE.Vector3(
    (f1.ball[0] - f0.ball[0]) * sign,
    f1.ball[2] - f0.ball[2],
    (f1.ball[1] - f0.ball[1]) * sign
  );
  return v.lengthSq() > 1e-8 ? v.normalize() : null;
}

function auditSideRig(data, motionOwn, motionOppView, side, rigKind, tStart, tEnd) {
  const sign = side === 'near' ? 1 : -1;
  const contacts = motionOwn(5).contacts[side];
  const nFrames = Math.round((tEnd - tStart) * FPS) + 1;

  const contactReports = [];
  for (const c of contacts) {
    const raw = (rigKind === 'pov' ? motionOwn : motionOppView)(c.t);
    const st = normalizeState(raw);
    const res = rigKind === 'pov' ? evalPovRenderPose(st, c.t) : evalOppRenderPose(st, side, c.t);
    const bOut = ballVelLocal(motionOwn, c.t, c.t + 0.04, sign);
    const targetNormal = c.faceNormal ? new THREE.Vector3().fromArray(c.faceNormal).normalize() : null;

    const faceNormErrDeg = targetNormal ? angleBetweenDeg(res.faceNormal, targetNormal, true) : null;
    const faceNormSignedDeg = targetNormal ? angleBetweenDeg(res.faceNormal, targetNormal, false) : null;
    const outBallErrDeg = bOut ? angleBetweenDeg(res.faceNormal, bOut, true) : null;

    const sh = st.arms[side]?.shaft;
    const r2 = Math.hypot(res.axisY.x, res.axisY.y);
    const shaftErrDeg =
      sh && sh.confidence >= MIN_SHAFT_CONF && r2 >= MIN_PROJ_LEN
        ? radToDeg(Math.acos(clamp((res.axisY.x * sh.right + res.axisY.y * sh.up) / r2, -1, 1)))
        : null;

    const forearm = res.wrist.clone().sub(res.elbow);
    const fLen = forearm.length();
    const uLen = res.elbow.distanceTo(res.shoulder);
    const reach = res.shoulder.distanceTo(res.wrist);
    const wristBendDeg = fLen > 1e-4 ? angleBetweenDeg(forearm.clone().divideScalar(fLen), res.axisY, false) : 0;

    contactReports.push({
      t: Number(c.t.toFixed(3)),
      kind: c.kind,
      hand: c.hand,
      twoHanded: Boolean(c.twoHanded),
      faceNormal: res.faceNormal.toArray().map((x) => Number(x.toFixed(4))),
      targetNormal: targetNormal ? targetNormal.toArray().map((x) => Number(x.toFixed(4))) : null,
      faceNormErrDeg: faceNormErrDeg !== null ? Number(faceNormErrDeg.toFixed(2)) : null,
      faceNormSignedDeg: faceNormSignedDeg !== null ? Number(faceNormSignedDeg.toFixed(2)) : null,
      outBallErrDeg: outBallErrDeg !== null ? Number(outBallErrDeg.toFixed(2)) : null,
      shaftErrDeg: shaftErrDeg !== null ? Number(shaftErrDeg.toFixed(2)) : null,
      wristBendDeg: Number(wristBendDeg.toFixed(2)),
      reach: Number(reach.toFixed(3)),
      upperLen: Number(uLen.toFixed(3)),
      foreLen: Number(fLen.toFixed(3)),
    });
  }

  const frames = [];
  let prevQuat = null;
  let prevAxis = null;
  let prevNorm = null;

  for (let i = 0; i < nFrames; i++) {
    const t = Number((tStart + i * DT).toFixed(2));
    const raw = (rigKind === 'pov' ? motionOwn : motionOppView)(t);
    const st = normalizeState(raw);
    const res = rigKind === 'pov' ? evalPovRenderPose(st, t) : evalOppRenderPose(st, side, t);

    let quatStepDeg = 0;
    let axisStepDeg = 0;
    let normStepDeg = 0;
    if (prevQuat) {
      quatStepDeg = radToDeg(res.faceQuat.angleTo(prevQuat));
      axisStepDeg = angleBetweenDeg(res.axisY, prevAxis, false);
      normStepDeg = angleBetweenDeg(res.faceNormal, prevNorm, false);
    }
    prevQuat = res.faceQuat.clone();
    prevAxis = res.axisY.clone();
    prevNorm = res.faceNormal.clone();

    const sh = st.arms[side]?.shaft;
    const r2 = Math.hypot(res.axisY.x, res.axisY.y);
    let shaftErrDeg = null;
    if (sh && sh.confidence >= MIN_SHAFT_CONF && r2 >= MIN_PROJ_LEN) {
      shaftErrDeg = radToDeg(Math.acos(clamp((res.axisY.x * sh.right + res.axisY.y * sh.up) / r2, -1, 1)));
    }

    const forearm = res.wrist.clone().sub(res.elbow);
    const fLen = forearm.length();
    const uLen = res.elbow.distanceTo(res.shoulder);
    const reach = res.shoulder.distanceTo(res.wrist);
    const wristBendDeg = fLen > 1e-4 ? angleBetweenDeg(forearm.clone().divideScalar(fLen), res.axisY, false) : 0;

    let trackedWristErr = null;
    const rw = st.arms[side]?.rw;
    if (rw && rw.confidence >= 0.5) {
      const localWristX = rigKind === 'opp' ? res.wrist.x - res.eyeOffsetLocalX : res.wrist.x;
      trackedWristErr = Math.hypot(localWristX - rw.right, res.wrist.y + st[side][2] - rw.height);
    }

    const backwardNormal = res.faceNormal.z > 0.15;
    const downwardNormal = res.faceNormal.y < -0.55;
    const edgeOnActive = res.swing.active && Math.abs(res.swing.dt) <= 0.08 && Math.abs(res.faceNormal.z) < 0.35;

    frames.push({
      t,
      active: res.swing.active,
      kind: res.swing.kind || 'ready',
      phase: res.swing.phase,
      nz: Number(res.faceNormal.z.toFixed(3)),
      ny: Number(res.faceNormal.y.toFixed(3)),
      backwardNormal,
      downwardNormal,
      edgeOnActive,
      quatStepDeg: Number(quatStepDeg.toFixed(2)),
      axisStepDeg: Number(axisStepDeg.toFixed(2)),
      normStepDeg: Number(normStepDeg.toFixed(2)),
      shaftErrDeg: shaftErrDeg !== null ? Number(shaftErrDeg.toFixed(2)) : null,
      wristBendDeg: Number(wristBendDeg.toFixed(2)),
      reach: Number(reach.toFixed(3)),
      upperLen: Number(uLen.toFixed(3)),
      foreLen: Number(fLen.toFixed(3)),
      trackedWristErr: trackedWristErr !== null ? Number(trackedWristErr.toFixed(3)) : null,
    });
  }

  const contactNormErrs = contactReports.map((c) => c.faceNormErrDeg).filter((x) => x !== null);
  const contactOutErrs = contactReports.map((c) => c.outBallErrDeg).filter((x) => x !== null);
  const shaftErrs = frames.map((f) => f.shaftErrDeg).filter((x) => x !== null);
  const shaftErrsActive = frames.filter((f) => f.active && f.shaftErrDeg !== null).map((f) => f.shaftErrDeg);
  const quatSteps = frames.slice(1).map((f) => f.quatStepDeg);
  const wristBends = frames.map((f) => f.wristBendDeg);
  const reaches = frames.map((f) => f.reach);
  const wristDeviations = frames.map((f) => f.trackedWristErr).filter((x) => x !== null);

  const summary = {
    contactsCount: contactReports.length,
    contactFaceNormErr: summarize(contactNormErrs),
    contactOutBallErr: summarize(contactOutErrs),
    backwardNormalFrames: frames.filter((f) => f.backwardNormal).length,
    downwardNormalFrames: frames.filter((f) => f.downwardNormal).length,
    edgeOnActiveFrames: frames.filter((f) => f.edgeOnActive).length,
    shaftMismatch: {
      ...summarize(shaftErrs),
      over45: shaftErrs.filter((x) => x > SHAFT_MISMATCH_DEG).length,
      over135: shaftErrs.filter((x) => x > SHAFT_INVERT_DEG).length,
      activeOver45: shaftErrsActive.filter((x) => x > SHAFT_MISMATCH_DEG).length,
      activeTotal: shaftErrsActive.length,
    },
    flips: {
      ...summarize(quatSteps),
      over25: quatSteps.filter((x) => x > FLIP_WARN_DEG).length,
      over45: quatSteps.filter((x) => x > FLIP_SEVERE_DEG).length,
    },
    wrist: {
      bend: summarize(wristBends),
      bendOver105: wristBends.filter((x) => x > WRIST_BEND_WARN_DEG).length,
      bendOver135: wristBends.filter((x) => x > WRIST_BEND_SEVERE_DEG).length,
      reach: summarize(reaches),
      overReach: reaches.filter((x) => x > MAX_ANAT_REACH_M).length,
      trackedErrCm: summarize(wristDeviations.map((x) => x * 100)),
    },
  };

  return { summary, contacts: contactReports, frames };
}

function topWorst(items, scoreFn, n = 5) {
  return items
    .map((item) => ({ item, score: scoreFn(item) }))
    .filter((x) => x.score !== null && x.score > 0)
    .sort((a, b) => b.score - a.score)
    .slice(0, n)
    .map((x) => x.item);
}

function printReport(audit) {
  console.log(`=== Orientation Audit (${audit.input} @ ${audit.fps}fps, ${audit.tStart.toFixed(2)}-${audit.tEnd.toFixed(2)}s, ${audit.frameCount} frames) ===`);
  for (const side of ['near', 'far']) {
    for (const rig of ['pov', 'opp']) {
      const { summary: s, contacts, frames } = audit.sides[side][rig];
      console.log(`\n[${side.toUpperCase()} | ${rig.toUpperCase()}]`);
      console.log(
        `  Contacts (${s.contactsCount}): faceNormalErr mean=${s.contactFaceNormErr.mean.toFixed(1)}deg p95=${s.contactFaceNormErr.p95.toFixed(1)}deg max=${s.contactFaceNormErr.max.toFixed(1)}deg` +
          ` | bOutErr mean=${s.contactOutBallErr.mean.toFixed(1)}deg max=${s.contactOutBallErr.max.toFixed(1)}deg`
      );
      console.log(
        `  Normal anomalies (50fps): backward(nz>0.15)=${s.backwardNormalFrames}  downward(ny<-0.55)=${s.downwardNormalFrames}  edgeOnActive(|nz|<0.35)=${s.edgeOnActiveFrames}`
      );
      console.log(
        `  Shaft mismatch (conf>=${MIN_SHAFT_CONF}): n=${s.shaftMismatch.count}  mean=${s.shaftMismatch.mean.toFixed(1)}deg  p95=${s.shaftMismatch.p95.toFixed(1)}deg  max=${s.shaftMismatch.max.toFixed(1)}deg` +
          `  >45deg=${s.shaftMismatch.over45} (active ${s.shaftMismatch.activeOver45}/${s.shaftMismatch.activeTotal})  >135deg=${s.shaftMismatch.over135}`
      );
      console.log(
        `  Excessive flips (50fps): mean=${s.flips.mean.toFixed(1)}deg/f  p95=${s.flips.p95.toFixed(1)}  p99=${s.flips.p99.toFixed(1)}  max=${s.flips.max.toFixed(1)}deg/f (${(s.flips.max * FPS).toFixed(0)}deg/s)` +
          `  >25deg=${s.flips.over25}  >45deg=${s.flips.over45}`
      );
      console.log(
        `  Wrist anatomy: bend mean=${s.wrist.bend.mean.toFixed(1)}deg  p95=${s.wrist.bend.p95.toFixed(1)}  max=${s.wrist.bend.max.toFixed(1)}deg` +
          `  >105deg=${s.wrist.bendOver105}  >135deg=${s.wrist.bendOver135}` +
          ` | reach max=${s.wrist.reach.max.toFixed(2)}m (>${MAX_ANAT_REACH_M}m=${s.wrist.overReach})` +
          ` | rwDev mean=${s.wrist.trackedErrCm.mean.toFixed(1)}cm`
      );

      const worstContacts = topWorst(contacts, (c) => c.faceNormErrDeg, 3);
      if (worstContacts.length) {
        console.log(
          '  Worst contact normals: ' +
            worstContacts
              .map((c) => `t=${c.t.toFixed(3)}(${c.kind}/${c.hand}:${c.faceNormErrDeg}deg,out=${c.outBallErrDeg}deg,reach=${c.reach}m)`)
              .join(' ; ')
        );
      }
      const worstFlips = topWorst(frames, (f) => f.quatStepDeg, 5);
      console.log(
        '  Worst flips (t@deg/f): ' +
          worstFlips.map((f) => `${f.t.toFixed(2)}@${f.quatStepDeg}deg(${f.kind}:${f.phase})`).join(', ')
      );
      const worstShaft = topWorst(frames, (f) => f.shaftErrDeg, 5);
      console.log(
        '  Worst shaft (t@deg):   ' +
          worstShaft.map((f) => `${f.t.toFixed(2)}@${f.shaftErrDeg}deg(${f.kind}:${f.phase})`).join(', ')
      );
      const worstWrist = topWorst(frames, (f) => f.wristBendDeg, 5);
      console.log(
        '  Worst wrist (t@deg):   ' +
          worstWrist.map((f) => `${f.t.toFixed(2)}@${f.wristBendDeg}deg/r=${f.reach}m(${f.kind}:${f.phase})`).join(', ')
      );
      const worstNormal = topWorst(frames, (f) => (f.backwardNormal || f.downwardNormal ? f.nz - f.ny : 0), 4);
      if (worstNormal.length) {
        console.log(
          '  Worst bad normal:      ' +
            worstNormal.map((f) => `${f.t.toFixed(2)}@(ny=${f.ny},nz=${f.nz},${f.kind}:${f.phase})`).join(', ')
        );
      }
    }
  }
}

function fmtDelta(a, b, unit = '', digits = 1) {
  const d = b - a;
  const sign = d >= 0 ? '+' : '';
  return `${a.toFixed(digits)} -> ${b.toFixed(digits)}${unit} (${sign}${d.toFixed(digits)}${unit})`;
}

function printComparison(base, cur) {
  console.log('\n=== Paired Before vs After Comparison ===');
  for (const side of ['near', 'far']) {
    for (const rig of ['pov', 'opp']) {
      const b = base.sides[side][rig];
      const c = cur.sides[side][rig];
      const bs = b.summary;
      const cs = c.summary;

      let flipImproved = 0;
      let flipRegressed = 0;
      let shaftImproved = 0;
      let shaftRegressed = 0;
      let wristImproved = 0;
      let wristRegressed = 0;
      const n = Math.min(b.frames.length, c.frames.length);
      for (let i = 0; i < n; i++) {
        const bf = b.frames[i];
        const cf = c.frames[i];
        if (bf.quatStepDeg > FLIP_WARN_DEG || cf.quatStepDeg > FLIP_WARN_DEG) {
          if (cf.quatStepDeg < bf.quatStepDeg - 1) flipImproved++;
          else if (cf.quatStepDeg > bf.quatStepDeg + 1) flipRegressed++;
        }
        if (bf.shaftErrDeg !== null && cf.shaftErrDeg !== null && (bf.shaftErrDeg > SHAFT_MISMATCH_DEG || cf.shaftErrDeg > SHAFT_MISMATCH_DEG)) {
          if (cf.shaftErrDeg < bf.shaftErrDeg - 1) shaftImproved++;
          else if (cf.shaftErrDeg > bf.shaftErrDeg + 1) shaftRegressed++;
        }
        if (bf.wristBendDeg > WRIST_BEND_WARN_DEG || cf.wristBendDeg > WRIST_BEND_WARN_DEG) {
          if (cf.wristBendDeg < bf.wristBendDeg - 1) wristImproved++;
          else if (cf.wristBendDeg > bf.wristBendDeg + 1) wristRegressed++;
        }
      }

      console.log(`\n[${side.toUpperCase()} | ${rig.toUpperCase()}]`);
      console.log(`  Contact normal mean: ${fmtDelta(bs.contactFaceNormErr.mean, cs.contactFaceNormErr.mean, 'deg')} | max: ${fmtDelta(bs.contactFaceNormErr.max, cs.contactFaceNormErr.max, 'deg')}`);
      console.log(`  Bad normals (back/down): ${bs.backwardNormalFrames}/${bs.downwardNormalFrames} -> ${cs.backwardNormalFrames}/${cs.downwardNormalFrames}`);
      console.log(`  Shaft mismatch >45deg: ${bs.shaftMismatch.over45} -> ${cs.shaftMismatch.over45} (mean ${fmtDelta(bs.shaftMismatch.mean, cs.shaftMismatch.mean, 'deg')}) [imp=${shaftImproved} reg=${shaftRegressed}]`);
      console.log(`  Flips >25deg: ${bs.flips.over25} -> ${cs.flips.over25} | max: ${fmtDelta(bs.flips.max, cs.flips.max, 'deg')} [imp=${flipImproved} reg=${flipRegressed}]`);
      console.log(`  Wrist bend >105deg: ${bs.wrist.bendOver105} -> ${cs.wrist.bendOver105} | max: ${fmtDelta(bs.wrist.bend.max, cs.wrist.bend.max, 'deg')} | overReach: ${bs.wrist.overReach} -> ${cs.wrist.overReach} [imp=${wristImproved} reg=${wristRegressed}]`);
    }
  }
}

function main() {
  const args = process.argv.slice(2);
  let inputPath = 'ground-trained.json';
  let dumpPath = null;
  let comparePath = null;
  for (let i = 0; i < args.length; i++) {
    if (args[i] === '--input') inputPath = args[++i];
    else if (args[i] === '--dump') dumpPath = args[++i];
    else if (args[i] === '--compare') comparePath = args[++i];
    else throw new Error(`Unknown argument: ${args[i]}`);
  }

  const data = readJson(inputPath);
  const tStart = Math.max(data.near[0][0], data.far[0][0], data.arms.near[0].t, data.arms.far[0].t);
  const tEnd = Math.min(data.near.at(-1)[0], data.far.at(-1)[0], data.arms.near.at(-1).t, data.arms.far.at(-1).t);
  const motionNear = prepareMotion(data, 'near', prepareArmTrack);
  const motionFar = prepareMotion(data, 'far', prepareArmTrack);

  const audit = {
    input: inputPath,
    fps: FPS,
    tStart: Number(tStart.toFixed(2)),
    tEnd: Number(tEnd.toFixed(2)),
    frameCount: Math.round((tEnd - tStart) * FPS) + 1,
    sides: {
      near: {
        pov: auditSideRig(data, motionNear, motionFar, 'near', 'pov', tStart, tEnd),
        opp: auditSideRig(data, motionNear, motionFar, 'near', 'opp', tStart, tEnd),
      },
      far: {
        pov: auditSideRig(data, motionFar, motionNear, 'far', 'pov', tStart, tEnd),
        opp: auditSideRig(data, motionFar, motionNear, 'far', 'opp', tStart, tEnd),
      },
    },
  };

  if (dumpPath) {
    writeFileSync(resolve(dumpPath), JSON.stringify(audit));
  }

  printReport(audit);
  if (comparePath) {
    const base = readJson(comparePath);
    printComparison(base, audit);
  }
}

main();
