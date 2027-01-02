import * as THREE from 'three';
import { evaluateGroundstrokePose } from './groundstroke.js';

export const EYE_HEIGHT = 1.64;
export const RACKET_FACE_OFFSET_Y = 0.495;
export const RACKET_GRIP_Y = 0.075;
export const RACKET_2HBH_Y = 0.165;
export const RACKET_THROAT_Y = 0.255;

export const SWING_PREP_S = 0.45;
export const SWING_DRIVE_S = 0.11;
export const SWING_FOLLOW_S = 0.4;
export const SWING_RECOVER_S = 0.2;
export const SWING_END_S = SWING_FOLLOW_S + SWING_RECOVER_S;

export const VALID_STROKE_KINDS = new Set(['ground', 'volley', 'slice', 'lob', 'overhead', 'drop']);

const UPPER_ARM_LEN = 0.3;
const FOREARM_LEN = 0.27;
const MAX_ARM_REACH = UPPER_ARM_LEN + FOREARM_LEN - 0.005;
const SHOULDER_HALF_W = 0.21;
const SHOULDER_BASE_Y = EYE_HEIGHT - 0.31;
const RACKET_SHAFT_LEN = RACKET_FACE_OFFSET_Y - RACKET_GRIP_Y;
const HEAD_CLEARANCE_RADIUS = 0.25;

const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
const lerp = (a, b, t) => a + (b - a) * t;
const smoothstep = (e0, e1, x) => {
  const u = clamp((x - e0) / (e1 - e0), 0, 1);
  return u * u * (3 - 2 * u);
};

const _tmpV1 = new THREE.Vector3();
const _tmpV2 = new THREE.Vector3();
const _tmpV3 = new THREE.Vector3();
const _tmpM4 = new THREE.Matrix4();
const _tmpQ1 = new THREE.Quaternion();

function slerpUnitVec(a, b, w) {
  if (w <= 0) return a.clone();
  if (w >= 1) return b.clone();
  const dot = clamp(a.dot(b), -1, 1);
  if (dot > 0.9995) {
    return a.clone().lerp(b, w).normalize();
  }
  if (dot < -0.9995) {
    // Pick a deterministic orthogonal axis for 180-degree turns so lerp never collapses to 0.
    const ortho = Math.abs(a.y) < 0.9 ? _tmpV3.set(0, 1, 0) : _tmpV3.set(1, 0, 0);
    const axis = _tmpV2.crossVectors(a, ortho).normalize();
    return a.clone().applyAxisAngle(axis, Math.PI * w);
  }
  const theta = Math.acos(dot) * w;
  const rel = b.clone().addScaledVector(a, -dot).normalize();
  return a.clone().multiplyScalar(Math.cos(theta)).addScaledVector(rel, Math.sin(theta)).normalize();
}

export function makeRacketQuat(axisY, faceNormalHint) {
  const y = axisY.clone().normalize();
  const z = faceNormalHint.clone().addScaledVector(y, -faceNormalHint.dot(y));
  if (z.lengthSq() < 1e-6) {
    const fallback = Math.abs(y.z) < 0.9 ? _tmpV1.set(0, 0, -1) : _tmpV1.set(1, 0, 0);
    z.copy(fallback).addScaledVector(y, -fallback.dot(y));
  }
  z.normalize();
  const x = _tmpV2.crossVectors(y, z).normalize();
  _tmpM4.makeBasis(x, y, z);
  return new THREE.Quaternion().setFromRotationMatrix(_tmpM4);
}

export function normalizeJoint(rawJoint) {
  if (!Array.isArray(rawJoint) || rawJoint.length < 3) {
    return { right: 0, height: 0, confidence: 0 };
  }
  const right = Number(rawJoint[0]);
  const height = Number(rawJoint[1]);
  const conf = Number(rawJoint[2]);
  if (!Number.isFinite(right) || !Number.isFinite(height) || !Number.isFinite(conf) || conf <= 0) {
    return { right: 0, height: 0, confidence: 0 };
  }
  return { right, height, confidence: clamp(conf, 0, 1) };
}

export function normalizeShaft(rawShaft) {
  if (!rawShaft || typeof rawShaft !== 'object') return null;
  const rawR = Array.isArray(rawShaft) ? rawShaft[0] : rawShaft.right;
  const rawU = Array.isArray(rawShaft) ? rawShaft[1] : rawShaft.up;
  const rawC = Array.isArray(rawShaft) ? rawShaft[2] : rawShaft.confidence;
  const right = Number(rawR);
  const up = Number(rawU);
  const conf = Number(rawC);
  if (!Number.isFinite(right) || !Number.isFinite(up) || !Number.isFinite(conf) || conf <= 0) {
    return null;
  }
  const len = Math.hypot(right, up);
  if (len <= 1e-6) return null;
  return { right: right / len, up: up / len, confidence: clamp(conf, 0, 1) };
}

export function normalizeArmSample(rawArm, fallbackT = 0) {
  if (!rawArm || typeof rawArm !== 'object') return null;
  return {
    t: Number.isFinite(rawArm.t) ? Number(rawArm.t) : fallbackT,
    rw: normalizeJoint(rawArm.rw),
    lw: normalizeJoint(rawArm.lw),
    re: normalizeJoint(rawArm.re),
    le: normalizeJoint(rawArm.le),
    rs: normalizeJoint(rawArm.rs),
    ls: normalizeJoint(rawArm.ls),
    shaft: normalizeShaft(rawArm.shaft),
  };
}

export function normalizeContact(c) {
  const n = c.faceNormal;
  const validNormal = Array.isArray(n) && n.length === 3 && n.every(Number.isFinite)
    && n[2] < 0 && Math.abs(Math.hypot(...n) - 1) < 1e-4;
  const hand = c.hand === 'backhand' ? 'backhand' : 'forehand';
  const kind = VALID_STROKE_KINDS.has(c.kind) ? c.kind : 'ground';
  const twoHanded =
    typeof c.twoHanded === 'boolean'
      ? c.twoHanded
      : hand === 'backhand' && (kind === 'ground' || kind === 'lob');
  return {
    t: Number(c.t),
    ...(validNormal ? { faceNormal: n } : {}),
    right: Number.isFinite(c.right) ? Number(c.right) : 0,
    forward: Number.isFinite(c.forward) ? Number(c.forward) : 0.55,
    height: Number.isFinite(c.height) ? Number(c.height) : 1.0,
    hand,
    kind,
    twoHanded,
  };
}

// Declarative stroke descriptors keyed by non-ground contact.kind so all stroke shapes
// share one continuous evaluation path without scattered conditionals.
const STROKE_PROFILES = {
  volley: {
    velScale: 0.65,
    loopDip: 0,
    wristCockRad: 0.58,
    prepRight: (c, dir) => dir * clamp(Math.max(0.26, Math.abs(c.right) * 0.82), 0.24, 0.64),
    prepHeight: (cY) => clamp(cY + 0.12, 1.0, 1.56),
    prepForward: (c) => clamp(c.forward - 0.12, 0.34, 0.54),
    prepAxisY: (dir) => new THREE.Vector3(0.18 * dir, 0.95, -0.22),
    prepNormal: (dir) => new THREE.Vector3(-0.22 * dir, 0.24, -0.94),
    prepTorsoYaw: (dir) => -0.14 * dir,
    contactAxisY: (c, dir) => {
      const heightNorm = clamp((c.height - 0.6) / 1.0, 0, 1);
      return new THREE.Vector3(0.55 * dir, 0.58, -0.2)
        .lerp(new THREE.Vector3(0.18 * dir, 0.96, -0.15), heightNorm)
        .normalize();
    },
    contactNormal: (dir) => new THREE.Vector3(0.06 * dir, 0.22, -0.97),
    contactTorsoYaw: (dir) => 0.04 * dir,
    followRight: (c) => c.right * 0.72,
    followHeight: (cY) => clamp(cY + 0.04, 0.96, 1.56),
    followForward: (c) => clamp(c.forward + 0.14, 0.56, 0.84),
    followAxisY: (dir) => new THREE.Vector3(0.08 * dir, 0.92, -0.36),
    followNormal: (dir) => new THREE.Vector3(-0.1 * dir, 0.26, -0.96),
    followTorsoYaw: (dir) => 0.1 * dir,
  },
  slice: {
    velScale: 0.95,
    loopDip: 0,
    wristCockRad: 0.54,
    prepRight: (c, dir) => dir * clamp(Math.max(0.38, dir * c.right + 0.12), 0.34, 0.78),
    prepHeight: (cY) => clamp(Math.max(cY + 0.34, 1.38), 1.24, 1.72),
    prepForward: (c) => clamp(c.forward - 0.26, 0.12, 0.38),
    prepAxisY: (dir) => new THREE.Vector3(0.28 * dir, 0.92, 0.22),
    prepNormal: (dir) => new THREE.Vector3(-0.48 * dir, 0.3, -0.82),
    prepTorsoYaw: (dir) => -0.28 * dir,
    contactAxisY: (c, dir) => {
      const heightNorm = clamp((c.height - 0.55) / 1.0, 0, 1);
      return new THREE.Vector3(0.78 * dir, 0.2, 0.45)
        .lerp(new THREE.Vector3(0.38 * dir, 0.76, 0.42), heightNorm)
        .normalize();
    },
    contactNormal: (dir) => new THREE.Vector3(0.05 * dir, 0.36, -0.93),
    contactTorsoYaw: (dir) => 0.04 * dir,
    followRight: (c, dir) => clamp(c.right * 0.4 - dir * 0.12, -0.55, 0.55),
    followHeight: (cY) => clamp(cY - 0.14, 0.78, 1.28),
    followForward: (c) => clamp(c.forward + 0.12, 0.54, 0.78),
    followAxisY: (dir) => new THREE.Vector3(-0.22 * dir, 0.62, -0.74),
    followNormal: (dir) => new THREE.Vector3(-0.14 * dir, 0.46, -0.87),
    followTorsoYaw: (dir) => 0.14 * dir,
  },
  lob: {
    velScale: 1.15,
    loopDip: 0.05,
    wristCockRad: 0.3,
    prepRight: (c, dir) => dir * clamp(Math.max(0.36, dir * c.right + 0.14), 0.34, 0.8),
    prepHeight: (cY) => clamp(cY - 0.24, 0.54, 1.18),
    prepForward: (c) => clamp(c.forward - 0.24, 0.14, 0.4),
    prepAxisY: (dir) => new THREE.Vector3(0.45 * dir, 0.62, 0.36),
    prepNormal: (dir) => new THREE.Vector3(-0.55 * dir, 0.45, -0.7),
    prepTorsoYaw: (dir) => -0.28 * dir,
    contactAxisY: (c, dir) => {
      const heightNorm = clamp((c.height - 0.55) / 1.0, 0, 1);
      return new THREE.Vector3(0.74 * dir, 0.24, 0.48)
        .lerp(new THREE.Vector3(0.32 * dir, 0.76, 0.46), heightNorm)
        .normalize();
    },
    contactNormal: (dir) => new THREE.Vector3(0.04 * dir, 0.48, -0.88),
    contactTorsoYaw: (dir) => 0.05 * dir,
    followRight: (_c, dir) => -dir * 0.22,
    followHeight: (cY) => clamp(cY + 0.52, 1.5, 1.9),
    followForward: () => 0.52,
    followAxisY: (dir) => new THREE.Vector3(-0.22 * dir, 0.94, 0.16),
    followNormal: (dir) => new THREE.Vector3(-0.3 * dir, 0.52, -0.8),
    followTorsoYaw: (dir) => 0.2 * dir,
  },
  overhead: {
    velScale: 1.25,
    loopDip: 0,
    wristCockRad: 0.22,
    prepRight: (c, dir) => dir * clamp(Math.max(0.26, Math.abs(c.right) + 0.08), 0.26, 0.58),
    prepHeight: (cY) => clamp(cY - 0.18, 1.48, 1.95),
    prepForward: (c) => clamp(c.forward - 0.36, 0.06, 0.28),
    prepAxisY: (dir) => new THREE.Vector3(0.22 * dir, 0.92, 0.32),
    prepNormal: (dir) => new THREE.Vector3(-0.62 * dir, 0.1, -0.78),
    prepTorsoYaw: (dir) => -0.34 * dir,
    contactAxisY: (_c, dir) => new THREE.Vector3(0.14 * dir, 0.98, -0.1).normalize(),
    contactNormal: (dir) => new THREE.Vector3(0.05 * dir, -0.16, -0.98),
    contactTorsoYaw: (dir) => 0.08 * dir,
    followRight: (_c, dir) => -dir * 0.28,
    followHeight: (cY) => clamp(cY - 0.74, 0.94, 1.42),
    followForward: () => 0.52,
    followAxisY: (dir) => new THREE.Vector3(-0.46 * dir, 0.64, -0.61),
    followNormal: (dir) => new THREE.Vector3(-0.5 * dir, -0.35, -0.79),
    followTorsoYaw: (dir) => 0.24 * dir,
  },
  drop: {
    velScale: 0.45,
    loopDip: 0,
    wristCockRad: 0.5,
    prepRight: (c, dir) => dir * clamp(Math.max(0.28, dir * c.right + 0.08), 0.26, 0.64),
    prepHeight: (cY) => clamp(cY + 0.16, 1.05, 1.54),
    prepForward: (c) => clamp(c.forward - 0.12, 0.32, 0.48),
    prepAxisY: (dir) => new THREE.Vector3(0.24 * dir, 0.9, -0.25),
    prepNormal: (dir) => new THREE.Vector3(-0.28 * dir, 0.36, -0.89),
    prepTorsoYaw: (dir) => -0.16 * dir,
    contactAxisY: (c, dir) => {
      const heightNorm = clamp((c.height - 0.55) / 1.0, 0, 1);
      return new THREE.Vector3(0.58 * dir, 0.42, -0.2)
        .lerp(new THREE.Vector3(0.25 * dir, 0.92, -0.2), heightNorm)
        .normalize();
    },
    contactNormal: (dir) => new THREE.Vector3(0.04 * dir, 0.38, -0.92),
    contactTorsoYaw: (dir) => 0.03 * dir,
    followRight: (c) => c.right * 0.78,
    followHeight: (cY) => clamp(cY - 0.05, 0.82, 1.3),
    followForward: (c) => clamp(c.forward + 0.1, 0.52, 0.76),
    followAxisY: (dir) => new THREE.Vector3(0.06 * dir, 0.82, -0.56),
    followNormal: (dir) => new THREE.Vector3(-0.08 * dir, 0.48, -0.87),
    followTorsoYaw: (dir) => 0.08 * dir,
  },
};

function evaluateReadyPose(t) {
  const breathe = Math.sin(t * 3.2) * 0.008;
  return {
    facePos: new THREE.Vector3(0.11, EYE_HEIGHT - 0.34 + breathe, -0.58),
    faceQuat: makeRacketQuat(new THREE.Vector3(-0.24, 0.88, -0.41), new THREE.Vector3(0.74, 0.15, -0.67)),
    torsoYaw: 0,
    leftOnRacket: 1,
    leftGripY: RACKET_THROAT_Y,
    leftOffPos: new THREE.Vector3(-0.24, EYE_HEIGHT - 0.44, -0.44),
    wristCockRad: 0.45,
    kind: 'ground',
    hand: 'forehand',
    twoHanded: false,
  };
}

function evaluateSingleProceduralPose(contact, dt, rootPosY, t) {
  const ready = evaluateReadyPose(t);
  if (dt < -SWING_PREP_S || dt > SWING_END_S) return ready;

  const kind = VALID_STROKE_KINDS.has(contact.kind) ? contact.kind : 'ground';
  if (kind === 'ground') {
    return evaluateGroundstrokePose(contact, dt, rootPosY, ready, {
      prepS: SWING_PREP_S,
      driveS: SWING_DRIVE_S,
      followS: SWING_FOLLOW_S,
      endS: SWING_END_S,
      eyeH: EYE_HEIGHT,
      twoHandY: RACKET_2HBH_Y,
      throatY: RACKET_THROAT_Y,
      makeRacketQuat,
    });
  }

  const isFH = contact.hand === 'forehand';
  const dir = isFH ? 1 : -1;
  const twoH = Boolean(contact.twoHanded);
  const prof = STROKE_PROFILES[kind];

  const contactLocalY = contact.height - rootPosY;
  const contactPos = new THREE.Vector3(contact.right, contactLocalY, -contact.forward);
  const contactAxisY = prof.contactAxisY(contact, dir, twoH);
  const contactQuat = makeRacketQuat(contactAxisY, prof.contactNormal(dir, twoH));

  const prepPos = new THREE.Vector3(
    prof.prepRight(contact, dir, twoH),
    prof.prepHeight(contactLocalY),
    -prof.prepForward(contact)
  );
  const prepQuat = makeRacketQuat(prof.prepAxisY(dir, twoH), prof.prepNormal(dir, twoH));

  const followPos = new THREE.Vector3(
    prof.followRight(contact, dir, twoH),
    prof.followHeight(contactLocalY),
    -prof.followForward(contact)
  );
  const followQuat = makeRacketQuat(prof.followAxisY(dir, twoH), prof.followNormal(dir, twoH));

  const prepTorsoYaw = prof.prepTorsoYaw(dir, twoH);
  const contactTorsoYaw = prof.contactTorsoYaw(dir, twoH);
  const followTorsoYaw = prof.followTorsoYaw(dir, twoH);

  const d1 = _tmpV1.copy(contactPos).sub(prepPos);
  const d2 = _tmpV2.copy(followPos).sub(contactPos);
  const contactVel = new THREE.Vector3();
  if (d1.lengthSq() > 1e-6 && d2.lengthSq() > 1e-6) {
    const vMag = Math.min(
      (prof.velScale * d1.length()) / SWING_DRIVE_S,
      (prof.velScale * d2.length()) / SWING_FOLLOW_S
    );
    const vDir = _tmpV3.copy(d1).normalize().add(d2.clone().normalize());
    if (vDir.lengthSq() > 1e-6) {
      contactVel.copy(vDir.normalize().multiplyScalar(vMag));
    }
  }

  // Distinct 1H backhand / slice counter-balance off-arm (extends back-left) vs forehand balance (forward-left).
  const offBalancePrep = isFH
    ? new THREE.Vector3(-0.24, EYE_HEIGHT - 0.44, -0.46)
    : new THREE.Vector3(-0.28, EYE_HEIGHT - 0.4, -0.22);
  const offBalanceFollow = isFH
    ? new THREE.Vector3(-0.27, EYE_HEIGHT - 0.48, -0.34)
    : new THREE.Vector3(-0.34, EYE_HEIGHT - 0.42, 0.16);

  if (dt < -SWING_DRIVE_S) {
    const u = smoothstep(-SWING_PREP_S, -SWING_DRIVE_S, dt);
    const facePos = ready.facePos.clone().lerp(prepPos, u);
    facePos.y -= prof.loopDip * Math.sin(Math.PI * u);
    return {
      facePos,
      faceQuat: ready.faceQuat.clone().slerp(prepQuat, u),
      torsoYaw: lerp(0, prepTorsoYaw, u),
      leftOnRacket: twoH ? 1 : 1 - smoothstep(-SWING_PREP_S, -0.22, dt),
      leftGripY: twoH ? lerp(RACKET_THROAT_Y, RACKET_2HBH_Y, u) : RACKET_THROAT_Y,
      leftOffPos: offBalancePrep.clone(),
      wristCockRad: prof.wristCockRad,
      readyVisibleMix: 1 - smoothstep(-SWING_PREP_S, -0.29, dt),
      kind,
      hand: contact.hand,
      twoHanded: twoH,
    };
  }

  if (dt <= 0) {
    const u = clamp((dt + SWING_DRIVE_S) / SWING_DRIVE_S, 0, 1);
    const u2 = u * u;
    const u3 = u2 * u;
    const h00 = 2 * u3 - 3 * u2 + 1;
    const h01 = -2 * u3 + 3 * u2;
    const h11 = u3 - u2;
    const facePos = prepPos
      .clone()
      .multiplyScalar(h00)
      .addScaledVector(contactPos, h01)
      .addScaledVector(contactVel, h11 * SWING_DRIVE_S);
    return {
      facePos,
      faceQuat: prepQuat.clone().slerp(contactQuat, u2),
      torsoYaw: lerp(prepTorsoYaw, contactTorsoYaw, u2),
      leftOnRacket: twoH ? 1 : 0,
      leftGripY: twoH ? RACKET_2HBH_Y : RACKET_THROAT_Y,
      leftOffPos: offBalancePrep.clone().lerp(offBalanceFollow, u),
      wristCockRad: prof.wristCockRad * (1 - 0.5 * u),
      kind,
      hand: contact.hand,
      twoHanded: twoH,
    };
  }

  if (dt <= SWING_FOLLOW_S) {
    const u = clamp(dt / SWING_FOLLOW_S, 0, 1);
    const u2 = u * u;
    const u3 = u2 * u;
    const h00 = 2 * u3 - 3 * u2 + 1;
    const h10 = u3 - 2 * u2 + u;
    const h01 = -2 * u3 + 3 * u2;
    const facePos = contactPos
      .clone()
      .multiplyScalar(h00)
      .addScaledVector(contactVel, h10 * SWING_FOLLOW_S)
      .addScaledVector(followPos, h01);
    const qU = 1 - (1 - u) * (1 - u);
    return {
      facePos,
      faceQuat: contactQuat.clone().slerp(followQuat, qU),
      torsoYaw: lerp(contactTorsoYaw, followTorsoYaw, qU),
      leftOnRacket: twoH ? 1 : 0,
      leftGripY: twoH ? RACKET_2HBH_Y : RACKET_THROAT_Y,
      leftOffPos: offBalanceFollow.clone(),
      wristCockRad: prof.wristCockRad * 0.5,
      kind,
      hand: contact.hand,
      twoHanded: twoH,
    };
  }

  const u = smoothstep(SWING_FOLLOW_S, SWING_END_S, dt);
  return {
    facePos: followPos.clone().lerp(ready.facePos, u),
    faceQuat: followQuat.clone().slerp(ready.faceQuat, u),
    torsoYaw: lerp(followTorsoYaw, 0, u),
    leftOnRacket: twoH ? 1 : u,
    leftGripY: twoH ? lerp(RACKET_2HBH_Y, RACKET_THROAT_Y, u) : RACKET_THROAT_Y,
    leftOffPos: offBalanceFollow.clone().lerp(ready.leftOffPos, u),
    wristCockRad: lerp(prof.wristCockRad * 0.5, ready.wristCockRad, u),
    readyVisibleMix: u,
    kind,
    hand: contact.hand,
    twoHanded: twoH,
  };
}

function evaluateProceduralSwing(swing, rootPosY, t) {
  if (!swing || !swing.active || !swing.contact) {
    return { ...evaluateReadyPose(t), readyVisibleMix: 1 };
  }
  const pA = evaluateSingleProceduralPose(swing.contact, swing.dt, rootPosY, t);
  if (pA.readyVisibleMix === undefined) pA.readyVisibleMix = 0;
  if (!swing.blendNext || swing.blendNext.blend <= 0) {
    return pA;
  }
  const pB = evaluateSingleProceduralPose(swing.blendNext.contact, swing.blendNext.dt, rootPosY, t);
  if (pB.readyVisibleMix === undefined) pB.readyVisibleMix = 0;
  const b = swing.blendNext.blend;
  return {
    facePos: pA.facePos.lerp(pB.facePos, b),
    faceQuat: pA.faceQuat.slerp(pB.faceQuat, b),
    torsoYaw: lerp(pA.torsoYaw, pB.torsoYaw, b),
    leftOnRacket: lerp(pA.leftOnRacket, pB.leftOnRacket, b),
    leftGripY: lerp(pA.leftGripY, pB.leftGripY, b),
    leftOffPos: pA.leftOffPos.lerp(pB.leftOffPos, b),
    wristCockRad: lerp(pA.wristCockRad, pB.wristCockRad, b),
    readyVisibleMix: lerp(pA.readyVisibleMix, pB.readyVisibleMix, b),
    kind: b < 0.5 ? pA.kind : pB.kind,
    hand: b < 0.5 ? pA.hand : pB.hand,
    twoHanded: b < 0.5 ? pA.twoHanded : pB.twoHanded,
  };
}

const confWeight = (c) => smoothstep(0.12, 0.85, clamp(c || 0, 0, 1));

function clampWristReach(shoulder, wrist, maxReach = MAX_ARM_REACH) {
  const delta = wrist.clone().sub(shoulder);
  const dist = delta.length();
  if (dist < 1e-6) {
    return shoulder.clone().add(new THREE.Vector3(0, -0.1, -0.12));
  }
  if (dist > maxReach) {
    return shoulder.clone().addScaledVector(delta, maxReach / dist);
  }
  if (dist < 0.14) {
    return shoulder.clone().addScaledVector(delta, 0.14 / dist);
  }
  return wrist.clone();
}

export function solveTwoBoneIK(shoulder, wrist, elbowHint, upperLen = UPPER_ARM_LEN, foreLen = FOREARM_LEN) {
  const sw = wrist.clone().sub(shoulder);
  const rawDist = sw.length();
  const minDist = Math.abs(upperLen - foreLen) + 0.02;
  const maxDist = upperLen + foreLen - 0.002;

  // If target exceeds nominal anatomical reach (e.g. an extreme contact), scale bone lengths
  // slightly instead of snapping or detaching the hand from the racket grip.
  let l1 = upperLen;
  let l2 = foreLen;
  if (rawDist > maxDist) {
    const stretch = rawDist / maxDist;
    l1 *= stretch;
    l2 *= stretch;
  }

  const d = Math.max(minDist, rawDist);
  const dir = rawDist > 1e-6 ? sw.divideScalar(rawDist) : new THREE.Vector3(0, -0.4, -0.9).normalize();

  const a = clamp((l1 * l1 - l2 * l2 + d * d) / (2 * d), -l1, l1);
  const h = Math.sqrt(Math.max(0, l1 * l1 - a * a));

  const toHint = elbowHint.clone().sub(shoulder);
  const perp = toHint.addScaledVector(dir, -toHint.dot(dir));
  const perpLen = perp.length();
  const sideBias = lerp(-0.45, 0.45, smoothstep(-0.3, 0.3, dir.x));
  const fallback = _tmpV1.set(sideBias, -0.88, 0.22);
  fallback.addScaledVector(dir, -fallback.dot(dir));
  if (fallback.lengthSq() < 1e-6) {
    fallback.set(0, 0, 1).addScaledVector(dir, -dir.z);
  }
  fallback.normalize();

  if (perpLen < 1e-4) {
    perp.copy(fallback);
  } else {
    perp.divideScalar(perpLen);
    if (perpLen < 0.08) {
      const hintTrust = smoothstep(0.004, 0.08, perpLen);
      perp.copy(slerpUnitVec(fallback, perp, hintTrust));
      perp.addScaledVector(dir, -perp.dot(dir));
      if (perp.lengthSq() < 1e-6) perp.copy(fallback);
      else perp.normalize();
    }
  }

  return shoulder.clone().addScaledVector(dir, a).addScaledVector(perp, h);
}

function enforceHeadClearance(point, sxHint, minRadius = HEAD_CLEARANCE_RADIUS) {
  const eye = _tmpV1.set(0, EYE_HEIGHT, 0);
  const out = point.clone();
  const delta = out.clone().sub(eye);
  const dist = delta.length();
  const softOuter = minRadius + 0.05;
  if (dist < softOuter) {
    const pushDir =
      dist > 1e-4 ? delta.clone().divideScalar(dist) : new THREE.Vector3(sxHint * 0.45, -0.5, -0.74).normalize();
    const u = smoothstep(softOuter, 0, dist);
    const targetDist = Math.max(dist, minRadius);
    const pushed = eye.clone().addScaledVector(pushDir, lerp(dist, targetDist, u));
    out.lerp(pushed, u);
  }
  // Keep points from drifting behind the head center right at eye height where they clip the near plane.
  if (out.z > -0.16 && out.y > EYE_HEIGHT - 0.24 && Math.abs(out.x) < 0.26) {
    const u = smoothstep(-0.2, -0.1, out.z);
    out.z = lerp(out.z, -0.18, u);
  }
  return out;
}

function applyFirstPersonVisibilityAndClipping(pose, lockW, finalAxisY, leftGripY) {
  const outFace = pose.facePos.clone();

  // Keep racket in foreground camera frustum during ready/recovery when measured arms drop low or pull back.
  const keepVisibleWeight = (1 - lockW) * clamp(pose.readyVisibleMix || 0, 0, 1);
  if (keepVisibleWeight > 0) {
    const visZ = Math.min(outFace.z, -0.5);
    const depth = -visZ;
    const visX = clamp(outFace.x, -0.85 * depth, 0.85 * depth);
    const visY = Math.max(outFace.y, EYE_HEIGHT - 0.52 * depth);
    outFace.x = lerp(outFace.x, visX, keepVisibleWeight);
    outFace.y = lerp(outFace.y, visY, keepVisibleWeight);
    outFace.z = lerp(outFace.z, visZ, keepVisibleWeight);
  }
  // Keep active swing takeback/follow-through racket face within peripheral FP horizontal FOV without altering contact or height.
  const periphW = smoothstep(0.65, 1.0, 1 - lockW) * 0.65;
  if (periphW > 0) {
    const pZ = Math.min(outFace.z, -0.44);
    const pDepth = -pZ;
    const pX = clamp(outFace.x, -0.86 * pDepth, 0.86 * pDepth);
    outFace.x = lerp(outFace.x, pX, periphW);
    outFace.z = lerp(outFace.z, pZ, periphW);
  }

  // Push non-contact-locked racket away from camera head clearance sphere, and keep a tight
  // inner safety shield outside the exact contact instant (|dt| < 0.03) so follow-throughs never clip.
  if (lockW < 1) {
    const clearedFace = enforceHeadClearance(outFace, 1, 0.34);
    outFace.lerp(clearedFace, 1 - lockW);
    const gripCheck = outFace.clone().addScaledVector(finalAxisY, -RACKET_SHAFT_LEN);
    const clearedGrip = enforceHeadClearance(gripCheck, 1, HEAD_CLEARANCE_RADIUS);
    const gripShift = clearedGrip.sub(gripCheck);
    outFace.addScaledVector(gripShift, 1 - lockW);
  }
  const innerClearW = pose.innerClearWeight ?? 1;
  if (innerClearW > 0) {
    const pushInner = (pt, minR) => {
      const eye = _tmpV1.set(0, EYE_HEIGHT, 0);
      const delta = pt.clone().sub(eye);
      const dist = delta.length();
      if (dist < minR) {
        const pushDir = dist > 1e-4 ? delta.divideScalar(dist) : new THREE.Vector3(0.45, -0.5, -0.74).normalize();
        const target = eye.clone().addScaledVector(pushDir, minR);
        pt.lerp(target, innerClearW);
      }
    };
    pushInner(outFace, 0.245);
    const gripCheck = outFace.clone().addScaledVector(finalAxisY, -RACKET_SHAFT_LEN);
    const gripTarget = gripCheck.clone();
    pushInner(gripTarget, 0.24);
    outFace.addScaledVector(gripTarget.sub(gripCheck), 1);
  }

  pose.facePos.copy(outFace);
  pose.rightWrist = outFace.clone().addScaledVector(finalAxisY, -RACKET_SHAFT_LEN);
  const leftGripTarget = outFace.clone().addScaledVector(finalAxisY, leftGripY - RACKET_FACE_OFFSET_Y);
  pose.leftWrist = enforceHeadClearance(
    pose.leftOffPos.clone().lerp(leftGripTarget, pose.leftOnRacket),
    -1,
    HEAD_CLEARANCE_RADIUS
  );
}

function blendPredictedShaftWithCue(
  predAxisY,
  shaft,
  procFacePos,
  measRW,
  faceDriveWeight,
  rightShoulder,
  leftShoulder,
  leftOnRacket,
  leftGripY,
  firstPerson,
  lockW
) {
  if (!shaft) return predAxisY;
  const shaftConfW = smoothstep(0.08, 0.85, shaft.confidence);
  if (shaftConfW <= 0) return predAxisY;

  const rPred = Math.hypot(predAxisY.x, predAxisY.y);
  const projW = smoothstep(0.14, 0.36, rPred);
  if (projW <= 0) return predAxisY;

  const dot2D = (predAxisY.x * shaft.right + predAxisY.y * shaft.up) / rPred;
  const alignGuard = smoothstep(-0.75, 0.65, dot2D);
  if (alignGuard <= 0) return predAxisY;

  // Lift 2D cue onto the predicted depth component so foreshortening stays consistent.
  const targetAxisY = new THREE.Vector3(rPred * shaft.right, rPred * shaft.up, predAxisY.z).normalize();

  const gripForAxis = (axisY) => {
    const face =
      faceDriveWeight > 0
        ? procFacePos.clone().lerp(measRW.clone().addScaledVector(axisY, RACKET_SHAFT_LEN), faceDriveWeight)
        : procFacePos;
    return { face, grip: face.clone().addScaledVector(axisY, -RACKET_SHAFT_LEN) };
  };

  const cand = gripForAxis(targetAxisY);
  const pred = gripForAxis(predAxisY);
  const candDist = rightShoulder.distanceTo(cand.grip);
  const predDist = rightShoulder.distanceTo(pred.grip);

  let anatomyGuard = 1;
  const overExtend =
    smoothstep(0, 0.06, candDist - predDist) *
    smoothstep(MAX_ARM_REACH + 0.18, MAX_ARM_REACH + 0.36, candDist);
  anatomyGuard *= 1 - overExtend;

  const underReach =
    smoothstep(0, 0.06, predDist - candDist) *
    (1 - smoothstep(0.08, 0.14, candDist));
  anatomyGuard *= 1 - underReach;

  const twoHandW = smoothstep(0.35, 0.75, leftOnRacket);
  if (twoHandW > 0) {
    const leftOff = leftGripY - RACKET_FACE_OFFSET_Y;
    const candLDist = leftShoulder.distanceTo(cand.face.clone().addScaledVector(targetAxisY, leftOff));
    const predLDist = leftShoulder.distanceTo(pred.face.clone().addScaledVector(predAxisY, leftOff));
    const leftOver =
      twoHandW *
      smoothstep(0, 0.06, candLDist - predLDist) *
      smoothstep(MAX_ARM_REACH + 0.18, MAX_ARM_REACH + 0.36, candLDist);
    anatomyGuard *= 1 - leftOver;
  }
  if (firstPerson && lockW > 0.25) {
    const eyeDist = Math.hypot(cand.grip.x, cand.grip.y - EYE_HEIGHT, cand.grip.z);
    anatomyGuard *= lerp(1, smoothstep(0.18, 0.25, eyeDist), smoothstep(0.25, 0.75, lockW));
  }

  const shaftWeight = 0.85 * shaftConfW * projW * alignGuard * anatomyGuard;
  return shaftWeight > 0 ? slerpUnitVec(predAxisY, targetAxisY, shaftWeight) : predAxisY;
}

/**
 * Evaluate full biomechanical stroke pose (racket + shoulders + elbows + wrists) in player-local space.
 * Local +X = player's right (relative to tracked eye x), +Y = height - rootPosY, -Z = forward.
 */
export function evaluatePlayerArmPose(swing, rootPosY = 0, t = 0, rawArmSample = null, options = {}) {
  const firstPerson = Boolean(options.firstPerson);
  const shoulderOffsetY = Number.isFinite(options.shoulderOffsetY) ? Number(options.shoulderOffsetY) : 0;
  const armSample =
    rawArmSample && typeof rawArmSample === 'object'
      ? Array.isArray(rawArmSample.rw) ||
        Array.isArray(rawArmSample.lw) ||
        Array.isArray(rawArmSample.re) ||
        Array.isArray(rawArmSample.le) ||
        Array.isArray(rawArmSample.rs) ||
        Array.isArray(rawArmSample.ls) ||
        !rawArmSample.rw
        ? normalizeArmSample(rawArmSample, t)
        : rawArmSample
      : null;
  const proc = evaluateProceduralSwing(swing, rootPosY, t);

  const gripLocalOffset = new THREE.Vector3(0, RACKET_GRIP_Y - RACKET_FACE_OFFSET_Y, 0);
  const procGripPos = proc.facePos.clone().add(gripLocalOffset.clone().applyQuaternion(proc.faceQuat));
  const procAxisY = new THREE.Vector3(0, 1, 0).applyQuaternion(proc.faceQuat).normalize();
  const procNormal = new THREE.Vector3(0, 0, 1).applyQuaternion(proc.faceQuat).normalize();

  // Base procedural shoulders from torsoYaw.
  const procShoulderY = SHOULDER_BASE_Y + shoulderOffsetY;
  const procRS = new THREE.Vector3(
    Math.cos(proc.torsoYaw) * SHOULDER_HALF_W,
    procShoulderY,
    0.02 - Math.sin(proc.torsoYaw) * 0.1
  );
  const procLS = new THREE.Vector3(
    -Math.cos(proc.torsoYaw) * SHOULDER_HALF_W,
    procShoulderY,
    0.02 + Math.sin(proc.torsoYaw) * 0.1
  );

  // Compute exact contact lock weight (1 at dt=0 with 0 derivative, 0 outside [-0.25, +0.30]),
  // blended across overlapping contacts so primaryEntry handoff is continuous without snapping.
  const isSingleContact = Boolean(swing && swing.active && swing.contact);
  const blend = swing?.blendNext ? clamp(swing.blendNext.blend, 0, 1) : 0;
  const evalLock = (dt) => 1 - smoothstep(0, dt <= 0 ? 0.18 : 0.22, Math.abs(dt));
  const evalNear = (dt) => 1 - smoothstep(0, 0.22, Math.abs(dt));
  const evalInnerClear = (dt) => smoothstep(0, 0.012, Math.abs(dt));
  const evalPrepZ = (dt) =>
    lerp(-0.02, 0.08, smoothstep(-SWING_PREP_S, -0.32, dt) * (1 - smoothstep(-0.22, -0.04, dt)));
  const lockA = isSingleContact ? evalLock(swing.dt) : 0;
  const lockB = swing?.blendNext ? evalLock(swing.blendNext.dt) : 0;
  const lockW = lerp(lockA, lockB, blend);
  const nearA = isSingleContact ? evalNear(swing.dt) : 0;
  const nearB = swing?.blendNext ? evalNear(swing.blendNext.dt) : 0;
  const nearContactW = lerp(nearA, nearB, blend);
  const innerClearA = isSingleContact ? evalInnerClear(swing.dt) : 1;
  const innerClearB = swing?.blendNext ? evalInnerClear(swing.blendNext.dt) : 1;
  const innerClearWeight = lerp(innerClearA, innerClearB, blend);
  const prepZA = isSingleContact ? evalPrepZ(swing.dt) : -0.02;
  const prepZB = swing?.blendNext ? evalPrepZ(swing.blendNext.dt) : -0.02;
  const elbowDepthBiasZ = lerp(prepZA, prepZB, blend);

  let rightShoulder = procRS.clone();
  let leftShoulder = procLS.clone();
  let torsoYaw = proc.torsoYaw;

  let wRW = 0;
  let wLW = 0;
  let wRE = 0;
  let wLE = 0;
  let measRW = procGripPos.clone();
  let unclampedRW = procGripPos.clone();
  let measLW = proc.leftOffPos.clone();
  let measRE = null;
  let measLE = null;
  const rawRightShoulder = rightShoulder.clone();

  if (armSample) {
    const wRS = confWeight(armSample.rs.confidence);
    const wLS = confWeight(armSample.ls.confidence);
    wRW = confWeight(armSample.rw.confidence);
    wLW = confWeight(armSample.lw.confidence);
    wRE = confWeight(armSample.re.confidence);
    wLE = confWeight(armSample.le.confidence);

    if (wRS > 0) {
      rightShoulder.x = lerp(procRS.x, armSample.rs.right, wRS * 0.78);
      rightShoulder.y = lerp(procRS.y, armSample.rs.height - rootPosY, wRS * 0.78);
    }
    if (wLS > 0) {
      leftShoulder.x = lerp(procLS.x, armSample.ls.right, wLS * 0.78);
      leftShoulder.y = lerp(procLS.y, armSample.ls.height - rootPosY, wLS * 0.78);
    }

    // Clamp shoulder span to plausible human proportions around midpoint.
    const sMid = rightShoulder.clone().add(leftShoulder).multiplyScalar(0.5);
    const sVec = rightShoulder.clone().sub(leftShoulder);
    const sSpan = Math.hypot(sVec.x, sVec.y);
    if (sSpan > 0.48 || sSpan < 0.26) {
      const targetSpan = clamp(sSpan, 0.26, 0.48);
      const scale = sSpan > 1e-4 ? targetSpan / sSpan : 1;
      rightShoulder.x = sMid.x + sVec.x * 0.5 * scale;
      rightShoulder.y = sMid.y + sVec.y * 0.5 * scale;
      leftShoulder.x = sMid.x - sVec.x * 0.5 * scale;
      leftShoulder.y = sMid.y - sVec.y * 0.5 * scale;
    }
    rawRightShoulder.copy(rightShoulder);
    if (firstPerson) {
      rightShoulder.y = Math.min(rightShoulder.y, EYE_HEIGHT - 0.27);
      leftShoulder.y = Math.min(leftShoulder.y, EYE_HEIGHT - 0.27);
    }

    if (wRW > 0) {
      unclampedRW = new THREE.Vector3(
        lerp(procGripPos.x, armSample.rw.right, wRW * 0.92),
        lerp(procGripPos.y, armSample.rw.height - rootPosY, wRW * 0.92),
        procGripPos.z
      );
      measRW = clampWristReach(rawRightShoulder, unclampedRW);
    }

    if (wLW > 0) {
      const rawLW = new THREE.Vector3(
        lerp(proc.leftOffPos.x, armSample.lw.right, wLW * 0.92),
        lerp(proc.leftOffPos.y, armSample.lw.height - rootPosY, wLW * 0.92),
        proc.leftOffPos.z
      );
      measLW = clampWristReach(leftShoulder, rawLW);
    }

    if (wRE > 0) {
      measRE = new THREE.Vector3(
        armSample.re.right,
        armSample.re.height - rootPosY,
        lerp(rawRightShoulder.z, measRW.z, 0.45) + elbowDepthBiasZ + 0.06
      );
    }
    if (wLE > 0) {
      measLE = new THREE.Vector3(
        armSample.le.right,
        armSample.le.height - rootPosY,
        lerp(leftShoulder.z, measLW.z, 0.45) + 0.05
      );
    }
  }

  // Solve provisional right elbow from unclamped shoulder so FP sleeve clamping never flips elbow pole.
  const isOverhead = proc.kind === 'overhead';
  const defaultRightElbowHint = rawRightShoulder
    .clone()
    .lerp(measRW, 0.48)
    .add(new THREE.Vector3(0.06, isOverhead ? 0.08 : -0.11, 0.08));
  const rightElbowHint = measRE ? defaultRightElbowHint.clone().lerp(measRE, wRE * 0.78) : defaultRightElbowHint;
  if (measRE && !isOverhead) {
    const chordMidY = 0.5 * (rawRightShoulder.y + measRW.y);
    const maxNonOverheadY = chordMidY - 0.04;
    if (rightElbowHint.y > maxNonOverheadY) {
      const genuineHigh = smoothstep(rawRightShoulder.y - 0.02, rawRightShoulder.y + 0.1, measRE.y);
      rightElbowHint.y = lerp(maxNonOverheadY, rightElbowHint.y, genuineHigh);
    }
  }
  const provRightElbow = solveTwoBoneIK(rawRightShoulder, measRW, rightElbowHint);

  // Wrist-driven racket orientation:
  // - Near contact, aim shaft smoothly from measured wrist toward exact contact position.
  // - Away from contact, blend measured forearm direction (guarded against backward inversion & folded-arm spin).
  let finalAxisY = procAxisY.clone();
  if (wRW > 0) {
    const foreDir = measRW.clone().sub(provRightElbow);
    const reachDist = rawRightShoulder.distanceTo(measRW);
    const armExtensionW = smoothstep(0.14, 0.28, reachDist);
    if (foreDir.lengthSq() > 1e-6 && armExtensionW > 0) {
      foreDir.normalize();
      const backGuard = smoothstep(0.05, 0.45, foreDir.z) * (1 - smoothstep(0.15, 0.55, procAxisY.z));
      if (backGuard > 0) {
        foreDir.z = lerp(foreDir.z, Math.min(foreDir.z, 0.05), backGuard);
        if (foreDir.lengthSq() > 1e-6) foreDir.normalize();
      }
      const minCockY = isOverhead ? -0.6 : -0.1;
      const cockedAxis = new THREE.Vector3(
        foreDir.x,
        clamp(foreDir.y + proc.wristCockRad * 1.35, minCockY, 0.94),
        foreDir.z
      ).normalize();
      const angleGuard = smoothstep(-0.5, 0.7, procAxisY.dot(cockedAxis));
      const awayWeight = wRW * 0.72 * (1 - nearContactW) * armExtensionW * angleGuard;
      finalAxisY = slerpUnitVec(finalAxisY, cockedAxis, awayWeight);
    }
    if (nearContactW > 0) {
      // Use unclampedRW so forward reach clamping doesn't create a synthetic -Z gap toward distant contacts.
      const toContact = proc.facePos.clone().sub(unclampedRW);
      const toContactLen = toContact.length();
      const lenW = smoothstep(0.22, 0.38, toContactLen);
      if (lenW > 0 && toContactLen > 1e-4) {
        const contactDrivenAxis = toContact.divideScalar(toContactLen);
        const alignW = smoothstep(-0.45, 0.65, contactDrivenAxis.dot(procAxisY));
        finalAxisY = slerpUnitVec(finalAxisY, contactDrivenAxis, wRW * 0.72 * nearContactW * lenW * alignW);
      }
    }
  }

  // Determine leftOnRacket continuously using confidence gating in ready/recover.
  let leftOnRacket = proc.leftOnRacket;
  const readyVisibleMix = clamp(proc.readyVisibleMix || 0, 0, 1);
  const gripConfW = smoothstep(0.1, 0.5, Math.min(wRW, wLW));
  if (readyVisibleMix > 0 && gripConfW > 0) {
    const wristSep2D = Math.hypot(armSample.rw.right - armSample.lw.right, armSample.rw.height - armSample.lw.height);
    const measuredTwoHand = 1 - smoothstep(0.16, 0.42, wristSep2D);
    leftOnRacket = lerp(leftOnRacket, measuredTwoHand, readyVisibleMix * gripConfW);
  }

  const faceDriveWeight = wRW * 0.9 * (1 - lockW);
  const shaftCue = normalizeShaft(armSample?.shaft);
  finalAxisY = blendPredictedShaftWithCue(
    finalAxisY,
    shaftCue,
    proc.facePos,
    measRW,
    faceDriveWeight,
    rightShoulder,
    leftShoulder,
    leftOnRacket,
    proc.leftGripY,
    firstPerson,
    lockW
  );

  // Parallel-transport procedural face normal onto finalAxisY so face roll never hits a gimbal singularity.
  const normalHint =
    procAxisY.dot(finalAxisY) > -0.95
      ? procNormal.clone().applyQuaternion(_tmpQ1.setFromUnitVectors(procAxisY, finalAxisY))
      : procNormal;
  const faceQuat = makeRacketQuat(finalAxisY, normalHint);

  // Apply the smallest rotation toward the collision impulse. Either side of
  // the strings can hit the ball. Avoid twisting a wrist through a half-turn.
  const alignImpact = (contact, weight) => {
    if (!contact?.faceNormal || weight <= 0) return;
    const target = new THREE.Vector3().fromArray(contact.faceNormal);
    const normal = new THREE.Vector3(0, 0, 1).applyQuaternion(faceQuat);
    const dot = normal.dot(target);
    if (!Number.isFinite(dot) || Math.abs(dot) < .1) return;
    if (dot < 0) target.negate();
    // Keep the observed screen-plane shaft bearing. Solve only its depth
    // from shaft dot normal = 0 before aligning the strings.
    const projected = Math.hypot(finalAxisY.x, finalAxisY.y);
    if (projected < .1 || Math.abs(target.z) < .1) return;
    const axis = finalAxisY.clone();
    axis.z = -(axis.x * target.x + axis.y * target.y) / target.z;
    axis.normalize();
    const desired = makeRacketQuat(axis, target);
    const correction = desired.multiply(faceQuat.clone().invert());
    // The tangential component of the impulse is unknown. Keep some of the
    // stroke-specific tilt, especially on brushing groundstrokes.
    const gain = contact.kind === 'ground' ? .55 : .75;
    const delta = new THREE.Quaternion().rotateTowards(correction, Math.PI / 3);
    delta.slerp(new THREE.Quaternion(), 1 - gain * weight * smoothstep(.1,.4,Math.abs(dot)));
    faceQuat.premultiply(delta);
    finalAxisY.applyQuaternion(delta);
  };
  // The collision constrains orientation only around impact. Release the
  // normal before the wrist rolls over in the follow-through.
  const impactWeight = dt => 1 - smoothstep(0, .10, Math.abs(dt));
  if (isSingleContact) alignImpact(swing.contact, impactWeight(swing.dt) * (1 - blend));
  if (blend > 0) alignImpact(swing.blendNext.contact, impactWeight(swing.blendNext.dt) * blend);

  // Compute wrist-driven racket face position, smoothly locking onto exact contact at dt = 0 (C1).
  const armFacePos = measRW.clone().addScaledVector(finalAxisY, RACKET_SHAFT_LEN);
  const facePos = proc.facePos.clone().lerp(armFacePos, faceDriveWeight);

  const leftOffPos = wLW > 0 ? proc.leftOffPos.clone().lerp(measLW, wLW * 0.9) : proc.leftOffPos.clone();

  const pose = {
    facePos,
    faceQuat,
    torsoYaw,
    leftOnRacket,
    leftGripY: proc.leftGripY,
    leftOffPos,
    rightShoulder,
    leftShoulder,
    rightElbow: provRightElbow,
    leftElbow: leftShoulder.clone(),
    rightWrist: measRW.clone(),
    leftWrist: leftOffPos.clone(),
    readyVisibleMix: proc.readyVisibleMix,
    innerClearWeight,
    kind: proc.kind,
  };

  // Recompute exact wrist targets from final facePos & faceQuat.
  const gripTarget = facePos.clone().addScaledVector(finalAxisY, -RACKET_SHAFT_LEN);
  const leftRacketOffsetY = proc.leftGripY - RACKET_FACE_OFFSET_Y;
  const leftGripTarget = facePos.clone().addScaledVector(finalAxisY, leftRacketOffsetY);
  const leftTarget = leftOffPos.clone().lerp(leftGripTarget, leftOnRacket);

  // If grip is beyond shoulder reach at contact, allow subtle shoulder lean toward the ball.
  const rDist = rightShoulder.distanceTo(gripTarget);
  if (rDist > MAX_ARM_REACH) {
    const excess = Math.min(0.14, rDist - MAX_ARM_REACH);
    const leanDir = gripTarget.clone().sub(rightShoulder).normalize();
    rightShoulder.addScaledVector(leanDir, excess);
  }

  pose.rightWrist = gripTarget;
  pose.leftWrist = leftTarget;

  // Solve final 2-bone IK elbows with updated wrist targets.
  const finalREHint = rightShoulder
    .clone()
    .lerp(gripTarget, 0.48)
    .add(new THREE.Vector3(0.06, isOverhead ? 0.08 : -0.11, 0.08));
  if (measRE) finalREHint.lerp(measRE, wRE * 0.78);
  pose.rightElbow = solveTwoBoneIK(rightShoulder, gripTarget, finalREHint);

  const finalLEHint = leftShoulder
    .clone()
    .lerp(leftTarget, 0.48)
    .add(new THREE.Vector3(-0.06, -0.11, 0.07));
  if (measLE) finalLEHint.lerp(measLE, wLE * 0.78);
  pose.leftElbow = solveTwoBoneIK(leftShoulder, leftTarget, finalLEHint);

  if (firstPerson) {
    applyFirstPersonVisibilityAndClipping(pose, lockW, finalAxisY, proc.leftGripY);
    const reHint = pose.rightElbow.clone();
    const leHint = pose.leftElbow.clone();
    pose.rightElbow = solveTwoBoneIK(pose.rightShoulder, pose.rightWrist, reHint);
    pose.leftElbow = solveTwoBoneIK(pose.leftShoulder, pose.leftWrist, leHint);
    const clearElbow = (elbow, sx) => {
      const e = enforceHeadClearance(elbow, sx, 0.26);
      const wx = 1 - smoothstep(0.2, 0.28, Math.abs(e.x));
      const wz = smoothstep(-0.5, -0.4, e.z) * (1 - smoothstep(0.06, 0.14, e.z));
      const wy = smoothstep(EYE_HEIGHT - 0.32, EYE_HEIGHT - 0.24, e.y);
      const wBox = wx * wz * wy;
      if (wBox > 0) {
        const overheadMix = isOverhead ? 1 : smoothstep(EYE_HEIGHT - 0.12, EYE_HEIGHT, e.y);
        const clearedX = sx * Math.max(0.26, Math.abs(e.x));
        const clearedY = Math.min(e.y, EYE_HEIGHT - 0.28);
        e.x = lerp(e.x, lerp(e.x, clearedX, overheadMix), wBox);
        e.y = lerp(e.y, lerp(clearedY, e.y, overheadMix), wBox);
      }
      return enforceHeadClearance(e, sx, 0.26);
    };
    pose.rightElbow = clearElbow(pose.rightElbow, 1);
    pose.leftElbow = clearElbow(pose.leftElbow, -1);
  }

  return pose;
}
