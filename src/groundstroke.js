import * as THREE from 'three';

const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
const lerp = (a, b, t) => a + (b - a) * t;
const smoothstep = (e0, e1, x) => {
  const u = clamp((x - e0) / (e1 - e0), 0, 1);
  return u * u * (3 - 2 * u);
};

// Groundstroke timing offsets relative to contact (dt = 0) inside the outer swing window.
const T_TURN = -0.28;
const T_FINISH = 0.23;

function hermiteVec3(p0, v0, p1, v1, u, dur) {
  const u2 = u * u;
  const u3 = u2 * u;
  const h00 = 2 * u3 - 3 * u2 + 1;
  const h10 = u3 - 2 * u2 + u;
  const h01 = -2 * u3 + 3 * u2;
  const h11 = u3 - u2;
  return p0
    .clone()
    .multiplyScalar(h00)
    .addScaledVector(v0, h10 * dur)
    .addScaledVector(p1, h01)
    .addScaledVector(v1, h11 * dur);
}

function hermiteScalar(p0, v0, p1, v1, u, dur) {
  const u2 = u * u;
  const u3 = u2 * u;
  const h00 = 2 * u3 - 3 * u2 + 1;
  const h10 = u3 - 2 * u2 + u;
  const h01 = -2 * u3 + 3 * u2;
  const h11 = u3 - u2;
  return h00 * p0 + h10 * dur * v0 + h01 * p1 + h11 * dur * v1;
}

/**
 * Compute continuous biomechanical variant descriptors from contact geometry.
 */
export function computeGroundstrokeMetrics(contact, rootPosY = 0) {
  const isFH = contact.hand === 'forehand';
  const dir = isFH ? 1 : -1;
  const twoH = !isFH && Boolean(contact.twoHanded);
  const modeKey = isFH ? 'forehand' : twoH ? 'backhand2H' : 'backhand1H';
  const cY = contact.height - rootPosY;

  const heightNorm = clamp((contact.height - 0.5) / 0.95, 0, 1);
  const lowW = 1 - smoothstep(0.65, 1.02, contact.height);
  const highW = smoothstep(1.12, 1.44, contact.height);
  const reach = Math.hypot(contact.right, contact.forward);
  const reachW = smoothstep(0.92, 1.48, reach);
  const wideW = smoothstep(0.62, 1.0, Math.abs(contact.right));
  const fwdStretchW = smoothstep(0.85, 1.38, contact.forward);
  const jammedW = 1 - smoothstep(0.06, 0.4, contact.forward);

  const whipW = isFH
    ? clamp((1 - smoothstep(0.68, 1.06, contact.height)) * smoothstep(0.75, 1.18, contact.forward) * (1 - 0.6 * wideW), 0, 1)
    : 0;
  const acrossFlatW = isFH ? clamp(Math.max(highW, wideW * 0.85) * (1 - whipW), 0, 1) : 0;
  const compactJammedW = isFH ? clamp(jammedW * (1 - lowW * 0.5), 0, 1) : 0;
  const compact2HW = twoH ? clamp(Math.max(reachW * 0.75, jammedW), 0, 1) : 0;

  return {
    isFH,
    dir,
    twoH,
    modeKey,
    cY,
    heightNorm,
    lowW,
    highW,
    reach,
    reachW,
    wideW,
    fwdStretchW,
    jammedW,
    whipW,
    acrossFlatW,
    compactJammedW,
    compact2HW,
  };
}

// Declarative groundstroke pose tables keyed by mode ('forehand' | 'backhand2H' | 'backhand1H').
const GROUND_MODES = {
  forehand: {
    velScale: 1.18,
    turn: (m) => ({
      pos: new THREE.Vector3(
        lerp(0.28, 0.36, m.wideW) * (1 - 0.18 * m.jammedW),
        clamp(lerp(1.5, 1.62, m.highW) - 0.12 * m.lowW, 1.36, 1.66),
        -clamp(lerp(0.46, 0.36, m.reachW), 0.34, 0.5)
      ),
      axisY: new THREE.Vector3(0.22 - 0.04 * m.wideW, 0.85 - 0.06 * m.highW, 0.44 + 0.06 * m.reachW).normalize(),
      normal: new THREE.Vector3(-0.6, -0.12, -0.79),
      torsoYaw: -lerp(0.5, 0.38, m.jammedW),
      wristCockRad: 0.42,
    }),
    drop: (m, c) => ({
      pos: new THREE.Vector3(
        clamp(Math.max(0.36, c.right * 0.65 + 0.1), 0.34, 0.64),
        clamp(m.cY - lerp(0.16, 0.04, m.highW) - 0.05 * m.lowW, 0.66, 1.4),
        -clamp(c.forward - 0.28, 0.18, 0.33)
      ),
      axisY: new THREE.Vector3(0.64, lerp(0.16, 0.42, m.highW), 0.5 - 0.1 * m.wideW).normalize(),
      normal: new THREE.Vector3(-0.44, -0.18, -0.88),
      torsoYaw: -lerp(0.4, 0.3, m.jammedW),
      wristCockRad: 0.42,
    }),
    contact: (m) => ({
      axisY: new THREE.Vector3(
        lerp(0.78, 0.36, m.heightNorm) + 0.14 * m.wideW,
        lerp(-0.5, 0.68, m.heightNorm) - 0.14 * m.wideW,
        -0.08 - 0.04 * m.fwdStretchW
      ).normalize(),
      normal: new THREE.Vector3(0.08, 0.12, -0.99),
      torsoYaw: lerp(0.1, 0.02, m.wideW),
      wristCockRad: 0.28,
    }),
    finish: (m) => {
      // Blend across neutral over-shoulder wrap, stretched low-forward buggy whip, and high/wide across-chest drive.
      const basePos = new THREE.Vector3(-0.28, clamp(m.cY + 0.42, 1.52, 1.66), -0.46);
      const whipPos = new THREE.Vector3(0.14, 1.72, -0.46);
      const acrossPos = new THREE.Vector3(-0.3, clamp(1.42 - 0.1 * m.compactJammedW, 1.26, 1.48), -0.48);
      const pos = basePos.lerp(acrossPos, m.acrossFlatW).lerp(whipPos, m.whipW);

      const baseAxis = new THREE.Vector3(-0.36, 0.62, 0.7).normalize();
      const whipAxis = new THREE.Vector3(-0.1, 0.88, 0.46).normalize();
      const acrossAxis = new THREE.Vector3(-0.5, 0.44 - 0.14 * m.compactJammedW, 0.74).normalize();
      const axisY = baseAxis.lerp(acrossAxis, m.acrossFlatW).lerp(whipAxis, m.whipW).normalize();

      const baseNormal = new THREE.Vector3(-0.52, -0.22, -0.82);
      const whipNormal = new THREE.Vector3(-0.24, -0.24, -0.94);
      const acrossNormal = new THREE.Vector3(-0.58, -0.18, -0.79);
      const normal = baseNormal.lerp(acrossNormal, m.acrossFlatW).lerp(whipNormal, m.whipW).normalize();

      const torsoYaw = lerp(lerp(0.32, 0.36, m.acrossFlatW), 0.18, m.whipW);
      return { pos, axisY, normal, torsoYaw, wristCockRad: 0.24 };
    },
    settle: (m) => ({
      pos: new THREE.Vector3(
        lerp(-0.08, 0.08, m.whipW),
        clamp(lerp(1.34, 1.46, m.whipW) - 0.06 * m.compactJammedW, 1.26, 1.5),
        -0.54
      ),
      axisY: new THREE.Vector3(lerp(-0.26, -0.14, m.whipW), 0.84, 0.32).normalize(),
      normal: new THREE.Vector3(-0.28, -0.06, -0.96),
      torsoYaw: lerp(0.15, 0.08, m.whipW),
      wristCockRad: 0.34,
    }),
    leftOnRacket: (dt, prepS, followS, endS) => {
      if (dt < -0.16) return 1 - smoothstep(-prepS, -0.16, dt);
      if (dt <= followS) return 0;
      return smoothstep(followS, endS, dt);
    },
    leftGripY: (dt, prepS, followS, endS, gripConst) => {
      void dt;
      void prepS;
      void followS;
      void endS;
      return gripConst.throatY;
    },
    offArm: (dt, eyeH, readyOffPos) => {
      const prepOff = new THREE.Vector3(-0.24, eyeH - 0.44, -0.46);
      const followOff = new THREE.Vector3(-0.27, eyeH - 0.48, -0.34);
      if (dt < -0.11) return prepOff;
      if (dt <= 0) return prepOff.clone().lerp(followOff, (dt + 0.11) / 0.11);
      if (dt <= 0.4) return followOff;
      return followOff.clone().lerp(readyOffPos, smoothstep(0.4, 0.6, dt));
    },
  },

  backhand2H: {
    velScale: 1.15,
    turn: (m) => ({
      pos: new THREE.Vector3(
        -lerp(0.26, 0.34, m.wideW),
        clamp(lerp(1.34, 1.48, m.highW) - 0.1 * m.lowW, 1.22, 1.52),
        -clamp(lerp(0.42, 0.34, m.reachW), 0.32, 0.46)
      ),
      axisY: new THREE.Vector3(-0.3, 0.78, 0.52).normalize(),
      normal: new THREE.Vector3(0.54, -0.1, -0.84),
      torsoYaw: lerp(0.58, 0.44, m.jammedW),
      wristCockRad: 0.4,
    }),
    drop: (m, c) => ({
      pos: new THREE.Vector3(
        -clamp(lerp(0.32, 0.42, m.wideW), 0.3, 0.44),
        clamp(m.cY - lerp(0.14, 0.04, m.highW) - 0.04 * m.lowW, 0.62, 1.24),
        -clamp(c.forward - 0.24, 0.24, 0.34)
      ),
      axisY: new THREE.Vector3(-0.48, lerp(0.24, 0.48, m.highW), 0.58).normalize(),
      normal: new THREE.Vector3(0.4, -0.18, -0.9),
      torsoYaw: lerp(0.5, 0.38, m.jammedW),
      wristCockRad: 0.4,
    }),
    contact: (m) => ({
      axisY: new THREE.Vector3(lerp(-0.76, -0.36, m.heightNorm), lerp(-0.4, 0.76, m.heightNorm), -0.08).normalize(),
      normal: new THREE.Vector3(-0.08, 0.12, -0.99),
      torsoYaw: 0.08,
      wristCockRad: 0.25,
    }),
    finish: (m) => ({
      pos: new THREE.Vector3(
        lerp(0.28, 0.22, m.compact2HW),
        clamp(lerp(1.66, 1.5, m.highW) - 0.08 * m.compact2HW + 0.06 * m.lowW, 1.46, 1.74),
        -lerp(0.44, 0.48, m.compact2HW)
      ),
      axisY: new THREE.Vector3(
        lerp(0.14, 0.36, m.highW),
        lerp(0.64, 0.32, m.highW) - 0.08 * m.compact2HW,
        lerp(0.75, 0.85, m.highW) - 0.06 * m.compact2HW
      ).normalize(),
      normal: new THREE.Vector3(lerp(0.44, 0.58, m.highW), -0.22, -lerp(0.87, 0.78, m.highW)).normalize(),
      torsoYaw: -lerp(0.26, 0.16, m.compact2HW),
      wristCockRad: 0.3,
    }),
    settle: () => ({
      pos: new THREE.Vector3(0.16, 1.46, -0.56),
      axisY: new THREE.Vector3(0.06, 0.82, 0.46).normalize(),
      normal: new THREE.Vector3(0.38, -0.06, -0.92),
      torsoYaw: -0.08,
      wristCockRad: 0.36,
    }),
    leftOnRacket: () => 1,
    leftGripY: (dt, prepS, followS, endS, gripConst) => {
      if (dt < -0.11) return lerp(gripConst.throatY, gripConst.twoHandY, smoothstep(-prepS, -0.11, dt));
      if (dt <= followS) return gripConst.twoHandY;
      return lerp(gripConst.twoHandY, gripConst.throatY, smoothstep(followS, endS, dt));
    },
    offArm: (dt, eyeH, readyOffPos) => {
      void dt;
      void eyeH;
      return readyOffPos.clone();
    },
  },

  backhand1H: {
    velScale: 1.2,
    turn: (m) => ({
      pos: new THREE.Vector3(
        -lerp(0.34, 0.44, m.wideW),
        clamp(lerp(1.44, 1.64, m.highW) - 0.1 * m.lowW, 1.3, 1.68),
        -clamp(lerp(0.34, 0.24, m.reachW), 0.22, 0.4)
      ),
      axisY: new THREE.Vector3(-0.26, 0.84, 0.44).normalize(),
      normal: new THREE.Vector3(0.58, -0.1, -0.81),
      torsoYaw: 0.62,
      wristCockRad: 0.42,
    }),
    drop: (m, c) => ({
      pos: new THREE.Vector3(
        -clamp(lerp(0.38, 0.52, m.wideW), 0.36, 0.54),
        clamp(m.cY - lerp(0.16, 0.04, m.highW), 0.56, 1.26),
        -clamp(c.forward - 0.24, 0.18, 0.36)
      ),
      axisY: new THREE.Vector3(-0.5, lerp(0.18, 0.42, m.highW), 0.58).normalize(),
      normal: new THREE.Vector3(0.42, -0.18, -0.89),
      torsoYaw: 0.54,
      wristCockRad: 0.42,
    }),
    contact: (m) => ({
      axisY: new THREE.Vector3(
        lerp(-0.76, -0.32, m.heightNorm),
        lerp(-0.44, 0.74, m.heightNorm),
        -0.12 - 0.06 * m.fwdStretchW
      ).normalize(),
      normal: new THREE.Vector3(-0.08, 0.12, -0.99),
      torsoYaw: 0.28,
      wristCockRad: 0.25,
    }),
    finish: (m) => ({
      pos: new THREE.Vector3(
        lerp(0.32, 0.38, m.reachW),
        clamp(lerp(1.64, 1.48, m.reachW) + 0.08 * m.highW, 1.4, 1.74),
        -lerp(0.46, 0.56, m.reachW)
      ),
      axisY: new THREE.Vector3(0.28, lerp(0.9, 0.76, m.reachW), lerp(-0.24, -0.38, m.reachW)).normalize(),
      normal: new THREE.Vector3(0.5, -0.18, -0.85),
      torsoYaw: 0.18,
      wristCockRad: 0.24,
    }),
    settle: () => ({
      pos: new THREE.Vector3(0.22, 1.42, -0.52),
      axisY: new THREE.Vector3(0.14, 0.88, -0.38).normalize(),
      normal: new THREE.Vector3(0.42, -0.15, -0.89),
      torsoYaw: 0.08,
      wristCockRad: 0.32,
    }),
    leftOnRacket: (dt, prepS, followS, endS) => {
      void prepS;
      if (dt < -0.12) return 1 - smoothstep(-0.26, -0.12, dt);
      if (dt <= followS) return 0;
      return smoothstep(followS, endS, dt);
    },
    leftGripY: (dt, prepS, followS, endS, gripConst) => {
      void dt;
      void prepS;
      void followS;
      void endS;
      return gripConst.throatY;
    },
    offArm: (dt, eyeH, readyOffPos) => {
      const prepOff = new THREE.Vector3(-0.28, eyeH - 0.38, -0.24);
      const followOff = new THREE.Vector3(-0.36, eyeH - 0.4, 0.22);
      const settleOff = new THREE.Vector3(-0.34, eyeH - 0.42, 0.16);
      if (dt < -0.11) return prepOff;
      if (dt <= 0) return prepOff.clone().lerp(followOff, (dt + 0.11) / 0.11);
      if (dt <= T_FINISH) return followOff;
      if (dt <= 0.4) return followOff.clone().lerp(settleOff, smoothstep(T_FINISH, 0.4, dt));
      return settleOff.clone().lerp(readyOffPos, smoothstep(0.4, 0.6, dt));
    },
  },
};

/**
 * Evaluate multi-stage procedural groundstroke pose (ready -> turn -> drop -> contact -> finish -> settle -> ready)
 * with continuous C1 velocity at contact and smooth phase boundaries.
 */
export function evaluateGroundstrokePose(contact, dt, rootPosY, readyPose, ctx) {
  const { prepS, driveS, followS, endS, eyeH, twoHandY, throatY, makeRacketQuat } = ctx;
  const m = computeGroundstrokeMetrics(contact, rootPosY);
  const mode = GROUND_MODES[m.modeKey];

  const turn = mode.turn(m, contact);
  const drop = mode.drop(m, contact);
  const cSpec = mode.contact(m, contact);
  const finish = mode.finish(m, contact);
  const settle = mode.settle(m, contact);

  const contactPos = new THREE.Vector3(contact.right, m.cY, -contact.forward);
  const turnQuat = makeRacketQuat(turn.axisY, turn.normal);
  const dropQuat = makeRacketQuat(drop.axisY, drop.normal);
  const contactQuat = makeRacketQuat(cSpec.axisY, cSpec.normal);
  const finishQuat = makeRacketQuat(finish.axisY, finish.normal);
  const settleQuat = makeRacketQuat(settle.axisY, settle.normal);

  // Smooth intermediate velocities at unit-turn peak and follow-through apex so curves stay fluid.
  const turnDur = T_TURN - -prepS;
  const dropDur = -driveS - T_TURN;
  const turnVel = drop.pos
    .clone()
    .sub(readyPose.facePos)
    .multiplyScalar(0.55 / (prepS - driveS));
  const turnYawVel = (0.55 * (drop.torsoYaw - readyPose.torsoYaw)) / (prepS - driveS);

  const d1 = contactPos.clone().sub(drop.pos);
  const d2 = finish.pos.clone().sub(contactPos);
  const contactVel = new THREE.Vector3();
  if (d1.lengthSq() > 1e-6 && d2.lengthSq() > 1e-6) {
    const vMag = Math.min((mode.velScale * d1.length()) / driveS, (mode.velScale * d2.length()) / T_FINISH);
    const vDir = d1.clone().normalize().add(d2.clone().normalize());
    if (vDir.lengthSq() > 1e-6) {
      contactVel.copy(vDir.normalize().multiplyScalar(vMag));
    }
  }

  const settleDur = followS - T_FINISH;
  const finishVel = settle.pos
    .clone()
    .sub(finish.pos)
    .multiplyScalar(0.35 / settleDur);
  const finishYawVel = (0.35 * (settle.torsoYaw - finish.torsoYaw)) / settleDur;

  const gripConst = { twoHandY, throatY };
  const leftOnRacket = mode.leftOnRacket(dt, prepS, followS, endS);
  const leftGripY = mode.leftGripY(dt, prepS, followS, endS, gripConst);
  const leftOffPos = mode.offArm(dt, eyeH, readyPose.leftOffPos);

  if (dt < T_TURN) {
    const u = clamp((dt + prepS) / turnDur, 0, 1);
    const qU = smoothstep(-prepS, T_TURN, dt);
    return {
      facePos: hermiteVec3(readyPose.facePos, new THREE.Vector3(), turn.pos, turnVel, u, turnDur),
      faceQuat: readyPose.faceQuat.clone().slerp(turnQuat, qU),
      torsoYaw: hermiteScalar(readyPose.torsoYaw, 0, turn.torsoYaw, turnYawVel, u, turnDur),
      leftOnRacket,
      leftGripY,
      leftOffPos,
      wristCockRad: lerp(readyPose.wristCockRad, turn.wristCockRad, qU),
      readyVisibleMix: 1 - smoothstep(-prepS, -0.29, dt),
      kind: 'ground',
      hand: contact.hand,
      twoHanded: m.twoH,
    };
  }

  if (dt < -driveS) {
    const u = clamp((dt - T_TURN) / dropDur, 0, 1);
    const qU = smoothstep(T_TURN, -driveS, dt);
    return {
      facePos: hermiteVec3(turn.pos, turnVel, drop.pos, new THREE.Vector3(), u, dropDur),
      faceQuat: turnQuat.clone().slerp(dropQuat, qU),
      torsoYaw: hermiteScalar(turn.torsoYaw, turnYawVel, drop.torsoYaw, 0, u, dropDur),
      leftOnRacket,
      leftGripY,
      leftOffPos,
      wristCockRad: lerp(turn.wristCockRad, drop.wristCockRad, qU),
      readyVisibleMix: 1 - smoothstep(-prepS, -0.29, dt),
      kind: 'ground',
      hand: contact.hand,
      twoHanded: m.twoH,
    };
  }

  if (dt <= 0) {
    const u = clamp((dt + driveS) / driveS, 0, 1);
    const qU = lerp(u, u * u, 0.35);
    return {
      facePos: hermiteVec3(drop.pos, new THREE.Vector3(), contactPos, contactVel, u, driveS),
      faceQuat: dropQuat.clone().slerp(contactQuat, qU),
      torsoYaw: lerp(drop.torsoYaw, cSpec.torsoYaw, qU),
      leftOnRacket,
      leftGripY,
      leftOffPos,
      wristCockRad: lerp(drop.wristCockRad, cSpec.wristCockRad, u),
      readyVisibleMix: 0,
      kind: 'ground',
      hand: contact.hand,
      twoHanded: m.twoH,
    };
  }

  if (dt <= T_FINISH) {
    const u = clamp(dt / T_FINISH, 0, 1);
    const qU = lerp(u, 1 - (1 - u) * (1 - u), 0.4);
    return {
      facePos: hermiteVec3(contactPos, contactVel, finish.pos, finishVel, u, T_FINISH),
      faceQuat: contactQuat.clone().slerp(finishQuat, qU),
      torsoYaw: hermiteScalar(cSpec.torsoYaw, 0, finish.torsoYaw, finishYawVel, u, T_FINISH),
      leftOnRacket,
      leftGripY,
      leftOffPos,
      wristCockRad: lerp(cSpec.wristCockRad, finish.wristCockRad, qU),
      readyVisibleMix: 0,
      kind: 'ground',
      hand: contact.hand,
      twoHanded: m.twoH,
    };
  }

  if (dt <= followS) {
    const u = clamp((dt - T_FINISH) / settleDur, 0, 1);
    const qU = smoothstep(T_FINISH, followS, dt);
    return {
      facePos: hermiteVec3(finish.pos, finishVel, settle.pos, new THREE.Vector3(), u, settleDur),
      faceQuat: finishQuat.clone().slerp(settleQuat, qU),
      torsoYaw: hermiteScalar(finish.torsoYaw, finishYawVel, settle.torsoYaw, 0, u, settleDur),
      leftOnRacket,
      leftGripY,
      leftOffPos,
      wristCockRad: lerp(finish.wristCockRad, settle.wristCockRad, qU),
      readyVisibleMix: 0,
      kind: 'ground',
      hand: contact.hand,
      twoHanded: m.twoH,
    };
  }

  const u = smoothstep(followS, endS, dt);
  return {
    facePos: settle.pos.clone().lerp(readyPose.facePos, u),
    faceQuat: settleQuat.clone().slerp(readyPose.faceQuat, u),
    torsoYaw: lerp(settle.torsoYaw, readyPose.torsoYaw, u),
    leftOnRacket,
    leftGripY,
    leftOffPos,
    wristCockRad: lerp(settle.wristCockRad, readyPose.wristCockRad, u),
    readyVisibleMix: u,
    kind: 'ground',
    hand: contact.hand,
    twoHanded: m.twoH,
  };
}
