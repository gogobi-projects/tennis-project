import * as THREE from 'three';
import { computeGazePose, normalizeLookAround } from './gaze.js';
import {
  EYE_HEIGHT,
  RACKET_FACE_OFFSET_Y,
  RACKET_GRIP_Y,
  SWING_DRIVE_S,
  SWING_END_S,
  SWING_FOLLOW_S,
  SWING_PREP_S,
  evaluatePlayerArmPose,
  normalizeArmSample,
  normalizeContact,
  solveTwoBoneIK,
} from './armPose.js';

const COURT_HALF_W = 5.485;
const SINGLES_HALF_W = 4.115;
const COURT_HALF_L = 11.885;
const SERVICE_L = 6.4;
const NET_POST_X = 6.399;
const NET_POST_H = 1.07;
const NET_CENTER_H = 0.914;
const APRON_HALF_W = 9.5;
const APRON_HALF_L = 18.5;
const BALL_RADIUS = 0.042;
const TRAIL_WINDOW_S = 0.16;
const TRAIL_CAPACITY = 20;
export { RACKET_FACE_OFFSET_Y, evaluatePlayerArmPose };

const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
const lerp = (a, b, t) => a + (b - a) * t;
const smoothstep = (e0, e1, x) => {
  const u = clamp((x - e0) / (e1 - e0), 0, 1);
  return u * u * (3 - 2 * u);
};

function normalizeContacts(rawContacts) {
  if (!Array.isArray(rawContacts)) return [];
  const out = [];
  for (let i = 0; i < rawContacts.length; i++) {
    const c = rawContacts[i];
    if (!c || typeof c !== 'object' || !Number.isFinite(c.t)) continue;
    out.push(normalizeContact(c));
  }
  out.sort((a, b) => a.t - b.t);
  return out;
}

function normalizeHeadOffset(rawOffset, fallbackDx = 0, fallbackDy = 0) {
  const dx = rawOffset && Number.isFinite(rawOffset.dx) ? Number(rawOffset.dx) : fallbackDx;
  const dy = rawOffset && Number.isFinite(rawOffset.dy) ? Number(rawOffset.dy) : fallbackDy;
  return { dx, dy };
}

export function normalizeState(raw = {}) {
  const sample4 = (arr, fallback) =>
    Array.isArray(arr) && arr.length >= 3
      ? [Number(arr[0]) || 0, Number(arr[1]) || 0, Number(arr[2]) || 0, Number(arr[3]) || 0]
      : fallback;
  const side = raw.side === 'far' ? 'far' : 'near';
  const t = Number.isFinite(raw.t) ? raw.t : 0;
  const rawHead = raw.head && typeof raw.head === 'object' ? raw.head : {};
  const rawOffsets = raw.headOffsets && typeof raw.headOffsets === 'object' ? raw.headOffsets : {};
  const hits = raw.hits && typeof raw.hits === 'object' ? raw.hits : {};
  const contacts = raw.contacts && typeof raw.contacts === 'object' ? raw.contacts : {};
  const rawArms = raw.arms && typeof raw.arms === 'object' ? raw.arms : {};

  const headFallbackDx = Number.isFinite(rawHead.dx) ? Number(rawHead.dx) : 0;
  const headFallbackDy = Number.isFinite(rawHead.dy) ? Number(rawHead.dy) : 0;
  const headOffsets = {
    near: normalizeHeadOffset(rawOffsets.near, side === 'near' ? headFallbackDx : 0, side === 'near' ? headFallbackDy : 0),
    far: normalizeHeadOffset(rawOffsets.far, side === 'far' ? headFallbackDx : 0, side === 'far' ? headFallbackDy : 0),
  };

  const activeOffset = headOffsets[side];
  const headDx =
    Number.isFinite(rawHead.dx) && (rawHead.dx !== 0 || !Number.isFinite(rawOffsets[side]?.dx))
      ? Number(rawHead.dx)
      : activeOffset.dx;
  const headDy =
    Number.isFinite(rawHead.dy) && (rawHead.dy !== 0 || !Number.isFinite(rawOffsets[side]?.dy))
      ? Number(rawHead.dy)
      : activeOffset.dy;

  return {
    near: sample4(raw.near, [0, 12.5, 0, 0]),
    far: sample4(raw.far, [0, -12.5, 0, 0]),
    ball: sample4(raw.ball, [0, 0, 1, 0]),
    side,
    t,
    hits: {
      near: Array.isArray(hits.near) ? hits.near.filter(Number.isFinite).slice().sort((a, b) => a - b) : [],
      far: Array.isArray(hits.far) ? hits.far.filter(Number.isFinite).slice().sort((a, b) => a - b) : [],
    },
    contacts: {
      near: normalizeContacts(contacts.near),
      far: normalizeContacts(contacts.far),
    },
    arms: {
      near: normalizeArmSample(rawArms.near, t),
      far: normalizeArmSample(rawArms.far, t),
    },
    headOffsets,
    head: {
      dx: headDx,
      dy: headDy,
      yaw: Number(rawHead.yaw) || 0,
      pitch: Number(rawHead.pitch) || 0,
    },
    lookAround: normalizeLookAround(raw.lookAround),
  };
}

function resolveContactList(contactsOrHits, player, ball, forwardSign) {
  if (!Array.isArray(contactsOrHits) || contactsOrHits.length === 0) return [];
  const rightSign = -forwardSign;
  const fallbackRight = clamp((ball[0] - player[0]) * rightSign, -0.85, 0.95);
  const fallbackFwd = clamp((ball[1] - player[1]) * forwardSign, 0.45, 1.15);
  const fallbackHeight = clamp(ball[2], 0.35, 2.0);
  const fallbackHand = fallbackRight < -0.18 ? 'backhand' : 'forehand';

  const out = [];
  for (let i = 0; i < contactsOrHits.length; i++) {
    const item = contactsOrHits[i];
    if (item && typeof item === 'object' && Number.isFinite(item.t)) {
      out.push(normalizeContact(item));
    } else if (Number.isFinite(item)) {
      out.push(
        normalizeContact({
          t: Number(item),
          right: fallbackRight,
          forward: fallbackFwd,
          height: fallbackHeight,
          hand: fallbackHand,
          kind: 'ground',
        })
      );
    }
  }
  out.sort((a, b) => a.t - b.t);
  return out;
}

function classifyPhase(dt) {
  if (dt < -SWING_PREP_S || dt > SWING_END_S) {
    return { phase: 'ready', amount: 0 };
  }
  if (dt < -SWING_DRIVE_S) {
    return { phase: 'prep', amount: smoothstep(-SWING_PREP_S, -SWING_DRIVE_S, dt) };
  }
  if (dt <= 0) {
    return { phase: 'drive', amount: clamp((dt + SWING_DRIVE_S) / SWING_DRIVE_S, 0, 1) };
  }
  if (dt <= SWING_FOLLOW_S) {
    return { phase: 'follow', amount: clamp(dt / SWING_FOLLOW_S, 0, 1) };
  }
  return { phase: 'recover', amount: smoothstep(SWING_FOLLOW_S, SWING_END_S, dt) };
}

export function computeSwingState(contactsOrHits, t, player = [0, 0, 0, 0], ball = [0, 0, 1, 0], forwardSign = -1) {
  const contacts = resolveContactList(contactsOrHits, player, ball, forwardSign);
  const inWindow = [];
  for (let i = 0; i < contacts.length; i++) {
    const dt = t - contacts[i].t;
    if (dt >= -SWING_PREP_S && dt <= SWING_END_S) {
      inWindow.push({ contact: contacts[i], dt });
    }
  }

  if (inWindow.length === 0) {
    const rightSign = -forwardSign;
    const ballLocalRight = (ball[0] - player[0]) * rightSign;
    const ballLocalFwd = (ball[1] - player[1]) * forwardSign;
    const ballHeight = clamp(ball[2], 0.35, 2.0);
    return {
      active: false,
      dt: 0,
      hand: ballLocalRight < -0.25 ? 'backhand' : 'forehand',
      phase: 'ready',
      amount: 0,
      targetRight: clamp(ballLocalRight, -0.8, 0.9),
      targetForward: clamp(ballLocalFwd, 0.55, 1.15),
      targetFwd: clamp(ballLocalFwd, 0.55, 1.15),
      targetHeight: ballHeight,
      contact: null,
      blendNext: null,
    };
  }

  let primaryEntry = inWindow[0];
  let secondaryEntry = null;
  let blend = 0;

  if (inWindow.length >= 2) {
    // Pick the two most recent overlapping contacts around t and blend smoothly across their gap.
    let idx = 0;
    for (let i = 0; i < inWindow.length - 1; i++) {
      if (t >= inWindow[i].contact.t && t <= inWindow[i + 1].contact.t) {
        idx = i;
        break;
      }
      if (Math.abs(inWindow[i + 1].dt) < Math.abs(inWindow[idx].dt)) {
        idx = i;
      }
    }
    const a = inWindow[idx];
    const b = inWindow[idx + 1];
    const gap = Math.max(1e-4, b.contact.t - a.contact.t);
    let blendStart = Math.max(a.contact.t + Math.min(0.08, gap * 0.15), b.contact.t - SWING_PREP_S);
    let blendEnd = Math.min(b.contact.t - Math.min(0.14, gap * 0.25), a.contact.t + SWING_END_S);
    if (blendStart >= blendEnd) {
      blendStart = a.contact.t + gap * 0.4;
      blendEnd = a.contact.t + gap * 0.6;
    }
    blend = smoothstep(blendStart, blendEnd, t);
    if (blend <= 0) {
      primaryEntry = a;
    } else if (blend >= 1) {
      primaryEntry = b;
      blend = 0;
    } else {
      primaryEntry = a;
      secondaryEntry = b;
    }
  }

  const pInfo = classifyPhase(primaryEntry.dt);
  const c = primaryEntry.contact;
  const sInfo = secondaryEntry ? classifyPhase(secondaryEntry.dt) : null;

  return {
    active: true,
    dt: primaryEntry.dt,
    hand: c.hand,
    kind: c.kind,
    twoHanded: c.twoHanded,
    phase: pInfo.phase,
    amount: pInfo.amount,
    targetRight: c.right,
    targetForward: c.forward,
    targetFwd: c.forward,
    targetHeight: c.height,
    contact: c,
    blendNext: secondaryEntry
      ? {
          contact: secondaryEntry.contact,
          dt: secondaryEntry.dt,
          hand: secondaryEntry.contact.hand,
          kind: secondaryEntry.contact.kind,
          twoHanded: secondaryEntry.contact.twoHanded,
          phase: sInfo.phase,
          amount: sInfo.amount,
          targetRight: secondaryEntry.contact.right,
          targetForward: secondaryEntry.contact.forward,
          targetHeight: secondaryEntry.contact.height,
          blend,
        }
      : null,
  };
}

export function computePovPose(state) {
  return computeGazePose(state);
}

function makeCanvas(w, h) {
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  return [c, c.getContext('2d')];
}

function createCourtTexture(baseHex, speckAlpha = 0.06) {
  const [c, ctx] = makeCanvas(512, 512);
  ctx.fillStyle = baseHex;
  ctx.fillRect(0, 0, 512, 512);
  let seed = 1337;
  const rand = () => {
    seed = (seed * 16807) % 2147483647;
    return (seed - 1) / 2147483646;
  };
  for (let i = 0; i < 18000; i++) {
    const x = rand() * 512;
    const y = rand() * 512;
    const light = rand() > 0.5 ? 255 : 0;
    ctx.fillStyle = `rgba(${light},${light},${light},${rand() * speckAlpha})`;
    ctx.fillRect(x, y, 2, 2);
  }
  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(6, 10);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function createNetTexture() {
  const [c, ctx] = makeCanvas(128, 128);
  ctx.clearRect(0, 0, 128, 128);
  ctx.strokeStyle = 'rgba(22, 28, 36, 0.88)';
  ctx.lineWidth = 4;
  const step = 16;
  for (let i = 0; i <= 128; i += step) {
    ctx.beginPath();
    ctx.moveTo(i, 0);
    ctx.lineTo(i, 128);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(0, i);
    ctx.lineTo(128, i);
    ctx.stroke();
  }
  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(54, 4);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function createBallTexture() {
  const [c, ctx] = makeCanvas(256, 128);
  ctx.fillStyle = '#e5ee34';
  ctx.fillRect(0, 0, 256, 128);
  let seed = 4242;
  const rand = () => {
    seed = (seed * 16807) % 2147483647;
    return (seed - 1) / 2147483646;
  };
  for (let i = 0; i < 1600; i++) {
    ctx.fillStyle = rand() > 0.5 ? 'rgba(244, 250, 112, 0.22)' : 'rgba(190, 204, 22, 0.18)';
    ctx.fillRect(rand() * 256, rand() * 128, 2, 2);
  }
  ctx.strokeStyle = '#f8fafc';
  ctx.lineWidth = 6;
  ctx.beginPath();
  for (let i = 0; i <= 256; i += 4) {
    const u = (i / 256) * Math.PI * 2;
    const y = 64 + Math.sin(u * 2) * 34;
    if (i === 0) ctx.moveTo(i, y);
    else ctx.lineTo(i, y);
  }
  ctx.stroke();
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function createSkyTexture() {
  const [c, ctx] = makeCanvas(32, 256);
  const g = ctx.createLinearGradient(0, 0, 0, 256);
  g.addColorStop(0.0, '#0f2854');
  g.addColorStop(0.28, '#2563a8');
  g.addColorStop(0.44, '#7db4e8');
  g.addColorStop(0.52, '#fde4c4');
  g.addColorStop(0.6, '#1e324a');
  g.addColorStop(1.0, '#0f172a');
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, 32, 256);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function createStringTexture() {
  const [c, ctx] = makeCanvas(256, 256);
  ctx.clearRect(0, 0, 256, 256);
  ctx.strokeStyle = 'rgba(241, 245, 249, 0.85)';
  ctx.lineWidth = 2.6;
  const mains = 16;
  const crosses = 19;
  for (let i = 1; i <= mains; i++) {
    const x = (i / (mains + 1)) * 256;
    ctx.beginPath();
    ctx.moveTo(x, 0);
    ctx.lineTo(x, 256);
    ctx.stroke();
  }
  for (let j = 1; j <= crosses; j++) {
    const y = (j / (crosses + 1)) * 256;
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(256, y);
    ctx.stroke();
  }
  ctx.strokeStyle = 'rgba(217, 255, 43, 0.45)';
  ctx.lineWidth = 5;
  ctx.beginPath();
  ctx.arc(128, 128, 34, 0, Math.PI * 2);
  ctx.stroke();

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function addCourtLine(group, mat, x1, z1, x2, z2, width = 0.05) {
  const len = Math.hypot(x2 - x1, z2 - z1);
  const geo = new THREE.PlaneGeometry(width, len);
  const mesh = new THREE.Mesh(geo, mat);
  mesh.rotation.x = -Math.PI / 2;
  mesh.rotation.z = Math.atan2(x2 - x1, z2 - z1);
  mesh.position.set((x1 + x2) / 2, 0.004, (z1 + z2) / 2);
  mesh.receiveShadow = true;
  group.add(mesh);
}

function buildCourtAndStadium(scene) {
  const group = new THREE.Group();

  // Sky dome
  const sky = new THREE.Mesh(
    new THREE.SphereGeometry(120, 24, 24),
    new THREE.MeshBasicMaterial({ map: createSkyTexture(), side: THREE.BackSide, fog: false })
  );
  group.add(sky);

  // Outer stadium floor
  const outerFloor = new THREE.Mesh(
    new THREE.PlaneGeometry(140, 140),
    new THREE.MeshStandardMaterial({ color: 0x16212c, roughness: 0.95 })
  );
  outerFloor.rotation.x = -Math.PI / 2;
  outerFloor.position.y = -0.015;
  outerFloor.receiveShadow = true;
  group.add(outerFloor);

  // Green apron
  const apron = new THREE.Mesh(
    new THREE.PlaneGeometry(APRON_HALF_W * 2, APRON_HALF_L * 2),
    new THREE.MeshStandardMaterial({
      map: createCourtTexture('#1d614a', 0.06),
      roughness: 0.82,
      metalness: 0.02,
    })
  );
  apron.rotation.x = -Math.PI / 2;
  apron.receiveShadow = true;
  group.add(apron);

  // Blue inner court
  const innerCourt = new THREE.Mesh(
    new THREE.PlaneGeometry(COURT_HALF_W * 2, COURT_HALF_L * 2),
    new THREE.MeshStandardMaterial({
      map: createCourtTexture('#245c9c', 0.055),
      roughness: 0.78,
      metalness: 0.03,
    })
  );
  innerCourt.rotation.x = -Math.PI / 2;
  innerCourt.position.y = 0.002;
  innerCourt.receiveShadow = true;
  group.add(innerCourt);

  // Crisp 5 cm ITF white lines
  const lineMat = new THREE.MeshStandardMaterial({
    color: 0xf8fafc,
    roughness: 0.65,
    polygonOffset: true,
    polygonOffsetFactor: -1,
  });
  const lw = 0.05;
  const baseW = 0.075;
  // Baselines
  addCourtLine(group, lineMat, -COURT_HALF_W - lw / 2, -COURT_HALF_L, COURT_HALF_W + lw / 2, -COURT_HALF_L, baseW);
  addCourtLine(group, lineMat, -COURT_HALF_W - lw / 2, COURT_HALF_L, COURT_HALF_W + lw / 2, COURT_HALF_L, baseW);
  // Doubles sidelines
  addCourtLine(group, lineMat, -COURT_HALF_W, -COURT_HALF_L, -COURT_HALF_W, COURT_HALF_L, lw);
  addCourtLine(group, lineMat, COURT_HALF_W, -COURT_HALF_L, COURT_HALF_W, COURT_HALF_L, lw);
  // Singles sidelines
  addCourtLine(group, lineMat, -SINGLES_HALF_W, -COURT_HALF_L, -SINGLES_HALF_W, COURT_HALF_L, lw);
  addCourtLine(group, lineMat, SINGLES_HALF_W, -COURT_HALF_L, SINGLES_HALF_W, COURT_HALF_L, lw);
  // Service lines
  addCourtLine(group, lineMat, -SINGLES_HALF_W - lw / 2, -SERVICE_L, SINGLES_HALF_W + lw / 2, -SERVICE_L, lw);
  addCourtLine(group, lineMat, -SINGLES_HALF_W - lw / 2, SERVICE_L, SINGLES_HALF_W + lw / 2, SERVICE_L, lw);
  // Center service line
  addCourtLine(group, lineMat, 0, -SERVICE_L, 0, SERVICE_L, lw);
  // Center marks
  addCourtLine(group, lineMat, 0, -COURT_HALF_L, 0, -COURT_HALF_L + 0.12, lw);
  addCourtLine(group, lineMat, 0, COURT_HALF_L - 0.12, 0, COURT_HALF_L, lw);

  // Net posts & catenary net assembly
  const postMat = new THREE.MeshStandardMaterial({ color: 0x163026, roughness: 0.4, metalness: 0.55 });
  const capMat = new THREE.MeshStandardMaterial({ color: 0xcbd5e1, roughness: 0.3, metalness: 0.8 });
  for (const sx of [-1, 1]) {
    const post = new THREE.Mesh(new THREE.CylinderGeometry(0.045, 0.045, NET_POST_H, 16), postMat);
    post.position.set(sx * NET_POST_X, NET_POST_H / 2, 0);
    post.castShadow = true;
    group.add(post);

    const cap = new THREE.Mesh(new THREE.CylinderGeometry(0.052, 0.052, 0.04, 16), capMat);
    cap.position.set(sx * NET_POST_X, NET_POST_H + 0.015, 0);
    group.add(cap);
  }

  const netSegments = 48;
  const netGeo = new THREE.PlaneGeometry(NET_POST_X * 2, 1, netSegments, 4);
  const posAttr = netGeo.attributes.position;
  for (let i = 0; i < posAttr.count; i++) {
    const x = posAttr.getX(i);
    const v = posAttr.getY(i) + 0.5;
    const u = x / NET_POST_X;
    const topH = NET_CENTER_H + (NET_POST_H - NET_CENTER_H) * (u * u);
    posAttr.setY(i, 0.02 + v * (topH - 0.07));
  }
  netGeo.computeVertexNormals();
  const netMesh = new THREE.Mesh(
    netGeo,
    new THREE.MeshStandardMaterial({
      map: createNetTexture(),
      transparent: true,
      alphaTest: 0.15,
      side: THREE.DoubleSide,
      roughness: 0.85,
    })
  );
  netMesh.castShadow = true;
  group.add(netMesh);

  // Net headband (catenary curve)
  const tapeGeo = new THREE.PlaneGeometry(NET_POST_X * 2, 0.065, netSegments, 1);
  const tapeAttr = tapeGeo.attributes.position;
  for (let i = 0; i < tapeAttr.count; i++) {
    const x = tapeAttr.getX(i);
    const v = tapeAttr.getY(i);
    const u = x / NET_POST_X;
    const topH = NET_CENTER_H + (NET_POST_H - NET_CENTER_H) * (u * u);
    tapeAttr.setY(i, topH - 0.032 + v);
  }
  tapeGeo.computeVertexNormals();
  const tapeMesh = new THREE.Mesh(
    tapeGeo,
    new THREE.MeshStandardMaterial({ color: 0xf8fafc, roughness: 0.6, side: THREE.DoubleSide })
  );
  tapeMesh.castShadow = true;
  group.add(tapeMesh);

  // Center strap
  const strap = new THREE.Mesh(
    new THREE.BoxGeometry(0.05, NET_CENTER_H, 0.025),
    new THREE.MeshStandardMaterial({ color: 0xf1f5f9, roughness: 0.7 })
  );
  strap.position.set(0, NET_CENTER_H / 2, 0);
  group.add(strap);

  // Perimeter padded boards & windscreen walls
  const wallMat = new THREE.MeshStandardMaterial({ color: 0x0f2740, roughness: 0.82 });
  const trimMat = new THREE.MeshStandardMaterial({ color: 0x22c55e, roughness: 0.6 });
  const fenceMat = new THREE.MeshStandardMaterial({ color: 0x0b1a2b, roughness: 0.9, transparent: true, opacity: 0.9 });

  const addWall = (w, h, d, x, y, z, ry = 0) => {
    const wall = new THREE.Mesh(new THREE.BoxGeometry(w, h, d), wallMat);
    wall.position.set(x, y, z);
    wall.rotation.y = ry;
    wall.receiveShadow = true;
    wall.castShadow = true;
    group.add(wall);

    const stripe = new THREE.Mesh(new THREE.BoxGeometry(w + 0.01, 0.1, d + 0.01), trimMat);
    stripe.position.set(x, y + h / 2 - 0.08, z);
    stripe.rotation.y = ry;
    group.add(stripe);
  };

  // Back walls & windscreens
  for (const sz of [-1, 1]) {
    addWall(APRON_HALF_W * 2, 1.05, 0.28, 0, 0.525, sz * (APRON_HALF_L + 0.14));
    const screen = new THREE.Mesh(new THREE.BoxGeometry(APRON_HALF_W * 2, 1.85, 0.08), fenceMat);
    screen.position.set(0, 1.98, sz * (APRON_HALF_L + 0.14));
    group.add(screen);
  }
  // Side low walls
  for (const sx of [-1, 1]) {
    addWall(0.24, 0.95, APRON_HALF_L * 2, sx * (APRON_HALF_W + 0.12), 0.475, 0);
  }

  // Umpire chair at x = -6.9, z = 0
  const alumMat = new THREE.MeshStandardMaterial({ color: 0xcbd5e1, roughness: 0.35, metalness: 0.7 });
  const umpire = new THREE.Group();
  umpire.position.set(-6.9, 0, 0);
  for (const lx of [-0.32, 0.32]) {
    for (const lz of [-0.38, 0.38]) {
      const leg = new THREE.Mesh(new THREE.CylinderGeometry(0.025, 0.025, 2.05, 8), alumMat);
      leg.position.set(lx, 1.025, lz);
      leg.castShadow = true;
      umpire.add(leg);
    }
  }
  const seat = new THREE.Mesh(new THREE.BoxGeometry(0.68, 0.08, 0.76), wallMat);
  seat.position.set(0, 2.02, 0);
  seat.castShadow = true;
  umpire.add(seat);
  const back = new THREE.Mesh(new THREE.BoxGeometry(0.08, 0.55, 0.72), wallMat);
  back.position.set(-0.3, 2.32, 0);
  umpire.add(back);
  group.add(umpire);

  // Player benches on opposite side
  for (const sz of [-1, 1]) {
    const bench = new THREE.Mesh(new THREE.BoxGeometry(0.55, 0.45, 2.1), wallMat);
    bench.position.set(7.4, 0.225, sz * 3.1);
    bench.castShadow = true;
    bench.receiveShadow = true;
    group.add(bench);
  }

  // Stadium tiered bowl & corner floodlights
  const tierMat = new THREE.MeshStandardMaterial({ color: 0x162436, roughness: 0.9 });
  const seatMat = new THREE.MeshStandardMaterial({ color: 0x1e3a5f, roughness: 0.85 });
  for (let tier = 0; tier < 3; tier++) {
    const h = 1.6 + tier * 1.45;
    const distZ = APRON_HALF_L + 3.2 + tier * 2.2;
    const distX = APRON_HALF_W + 3.4 + tier * 2.2;
    for (const sz of [-1, 1]) {
      const stand = new THREE.Mesh(new THREE.BoxGeometry(APRON_HALF_W * 2 + 8 + tier * 3, 1.4, 2.1), tier % 2 ? tierMat : seatMat);
      stand.position.set(0, h, sz * distZ);
      group.add(stand);
    }
    for (const sx of [-1, 1]) {
      const stand = new THREE.Mesh(new THREE.BoxGeometry(2.1, 1.4, APRON_HALF_L * 2 + 4 + tier * 3), tier % 2 ? tierMat : seatMat);
      stand.position.set(sx * distX, h, 0);
      group.add(stand);
    }
  }

  const poleMat = new THREE.MeshStandardMaterial({ color: 0x334155, roughness: 0.5, metalness: 0.6 });
  const lampMat = new THREE.MeshBasicMaterial({ color: 0xfff8e7 });
  for (const sx of [-1, 1]) {
    for (const sz of [-1, 1]) {
      const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.18, 0.28, 17, 10), poleMat);
      pole.position.set(sx * 16.5, 8.5, sz * 25.5);
      group.add(pole);

      const bank = new THREE.Mesh(new THREE.BoxGeometry(2.4, 1.1, 0.4), lampMat);
      bank.position.set(sx * 16.5, 17.0, sz * 25.5);
      bank.lookAt(0, 0, 0);
      group.add(bank);
    }
  }

  scene.add(group);
}

function buildStrungRacket(accentColor = 0xd9ff2b) {
  const racket = new THREE.Group();
  const frameMat = new THREE.MeshStandardMaterial({ color: 0x111827, roughness: 0.32, metalness: 0.65 });
  const accentMat = new THREE.MeshStandardMaterial({ color: accentColor, roughness: 0.4, metalness: 0.2 });
  const gripMat = new THREE.MeshStandardMaterial({ color: 0x1e293b, roughness: 0.85 });

  // Handle + butt cap (extends from y = 0 to y = 0.19 along racket +Y)
  const grip = new THREE.Mesh(new THREE.CylinderGeometry(0.016, 0.018, 0.19, 12), gripMat);
  grip.position.y = 0.095;
  grip.castShadow = true;
  racket.add(grip);

  const cap = new THREE.Mesh(new THREE.CylinderGeometry(0.02, 0.019, 0.018, 12), accentMat);
  cap.position.y = 0.005;
  racket.add(cap);

  // V-throat shaft
  for (const sx of [-1, 1]) {
    const throat = new THREE.Mesh(new THREE.CylinderGeometry(0.009, 0.011, 0.16, 8), frameMat);
    throat.position.set(sx * 0.036, 0.26, 0);
    throat.rotation.z = -sx * 0.34;
    throat.castShadow = true;
    racket.add(throat);
  }

  // Oval hoop centered at y = 0.49 (half-width 0.132 m, half-height 0.172 m)
  const hoopCenterY = 0.495;
  const hoopPts = [];
  const segs = 40;
  for (let i = 0; i <= segs; i++) {
    const a = (i / segs) * Math.PI * 2;
    hoopPts.push(new THREE.Vector3(Math.cos(a) * 0.132, hoopCenterY + Math.sin(a) * 0.172, 0));
  }
  const hoopCurve = new THREE.CatmullRomCurve3(hoopPts, true);
  const hoopGeo = new THREE.TubeGeometry(hoopCurve, 44, 0.011, 10, true);
  const hoop = new THREE.Mesh(hoopGeo, frameMat);
  hoop.castShadow = true;
  racket.add(hoop);

  // Accent arcs hugging the exact oval hoop geometry
  for (const [startA, endA] of [
    [-0.65, 0.65],
    [Math.PI - 0.65, Math.PI + 0.65],
  ]) {
    const arcPts = [];
    for (let i = 0; i <= 16; i++) {
      const a = lerp(startA, endA, i / 16);
      arcPts.push(new THREE.Vector3(Math.cos(a) * 0.132, hoopCenterY + Math.sin(a) * 0.172, 0));
    }
    const arcCurve = new THREE.CatmullRomCurve3(arcPts, false);
    const arc = new THREE.Mesh(new THREE.TubeGeometry(arcCurve, 16, 0.0122, 8, false), accentMat);
    racket.add(arc);
  }

  // Translucent 16x19 string bed inside the oval
  const stringGeo = new THREE.CircleGeometry(1, 32);
  stringGeo.scale(0.125, 0.165, 1);
  const stringBed = new THREE.Mesh(
    stringGeo,
    new THREE.MeshBasicMaterial({
      map: createStringTexture(),
      transparent: true,
      side: THREE.DoubleSide,
      depthWrite: false,
    })
  );
  stringBed.position.y = hoopCenterY;
  racket.add(stringBed);

  return racket;
}

export function evaluateFirstPersonPose(swing, rootPosY = 0, t = 0, armSample = null) {
  return evaluatePlayerArmPose(swing, rootPosY, t, armSample, { firstPerson: true });
}

function buildFirstPersonRig(scene) {
  const root = new THREE.Group();
  const skinMat = new THREE.MeshStandardMaterial({ color: 0xd99b78, roughness: 0.65 });
  const sleeveMat = new THREE.MeshStandardMaterial({ color: 0x0f172a, roughness: 0.72 });
  const bandMat = new THREE.MeshStandardMaterial({ color: 0xf8fafc, roughness: 0.75 });

  const makeArm = (sx) => {
    const shoulder = new THREE.Group();
    shoulder.position.set(sx * 0.22, EYE_HEIGHT - 0.31, 0.02);

    const sleeve = new THREE.Mesh(new THREE.CapsuleGeometry(0.044, 0.09, 6, 12), sleeveMat);
    sleeve.rotation.x = Math.PI / 2;
    sleeve.position.z = 0.06;
    shoulder.add(sleeve);

    const bicep = new THREE.Mesh(new THREE.CapsuleGeometry(0.038, 0.14, 6, 12), skinMat);
    bicep.rotation.x = Math.PI / 2;
    bicep.position.z = 0.16;
    bicep.castShadow = true;
    shoulder.add(bicep);

    const elbow = new THREE.Group();
    elbow.position.set(0, 0, 0.24);
    shoulder.add(elbow);

    const forearm = new THREE.Mesh(new THREE.CapsuleGeometry(0.037, 0.2, 6, 12), skinMat);
    forearm.rotation.x = Math.PI / 2;
    forearm.position.z = 0.12;
    forearm.castShadow = true;
    elbow.add(forearm);

    const wristBand = new THREE.Mesh(new THREE.CylinderGeometry(0.034, 0.034, 0.052, 12), bandMat);
    wristBand.rotation.x = Math.PI / 2;
    wristBand.position.z = 0.21;
    elbow.add(wristBand);

    const hand = new THREE.Mesh(new THREE.SphereGeometry(0.04, 12, 10), skinMat);
    hand.scale.set(0.9, 0.75, 1.15);
    hand.position.z = 0.255;
    hand.castShadow = true;
    elbow.add(hand);

    root.add(shoulder);
    return { shoulder, sleeve, bicep, elbow, forearm, wristBand, hand };
  };

  const rightArm = makeArm(1);
  const leftArm = makeArm(-1);

  const racket = buildStrungRacket(0xd9ff2b);
  racket.position.set(0, -RACKET_FACE_OFFSET_Y, 0);
  const racketAnchor = new THREE.Group();
  racketAnchor.add(racket);
  root.add(racketAnchor);

  scene.add(root);

  const elbowWorld = new THREE.Vector3();
  const wristWorld = new THREE.Vector3();
  const shoulderWorld = new THREE.Vector3();
  const gripTarget = new THREE.Vector3();
  const leftRacketTarget = new THREE.Vector3();
  const leftOffWorld = new THREE.Vector3();

  const pointArm = (arm, shoulderLocal, elbowLocal, wristWorldTarget) => {
    arm.shoulder.position.copy(shoulderLocal);
    shoulderWorld.copy(shoulderLocal).applyMatrix4(root.matrixWorld);
    elbowWorld.copy(elbowLocal).applyMatrix4(root.matrixWorld);
    wristWorld.copy(wristWorldTarget);

    arm.shoulder.lookAt(elbowWorld);
    const upperLen = Math.max(0.14, shoulderWorld.distanceTo(elbowWorld));
    const foreLen = Math.max(0.12, elbowWorld.distanceTo(wristWorld));

    const sleeveLen = Math.min(0.11, upperLen * 0.42);
    arm.sleeve.position.z = sleeveLen * 0.5;
    arm.sleeve.scale.y = sleeveLen / 0.15;

    const bicepLen = Math.max(0.06, upperLen - sleeveLen * 0.75);
    arm.bicep.position.z = sleeveLen * 0.75 + bicepLen * 0.5;
    arm.bicep.scale.y = bicepLen / 0.2;

    arm.elbow.position.set(0, 0, upperLen);
    arm.shoulder.updateMatrixWorld(true);
    arm.elbow.lookAt(wristWorld);

    arm.forearm.position.z = foreLen * 0.46;
    arm.forearm.scale.set(1, foreLen / 0.28, 1);
    arm.wristBand.position.z = Math.max(0.08, foreLen - 0.05);
    arm.hand.position.z = foreLen;
  };

  const viewPivot = new THREE.Vector3(0, EYE_HEIGHT, 0);
  const viewEuler = new THREE.Euler(0, 0, 0, 'YXZ');
  const viewQuat = new THREE.Quaternion();
  const viewRel = new THREE.Vector3();

  function update(player, swing, forwardSign, t, armSample = null, pov = null) {
    root.position.set(player[0], player[2], player[1]);
    root.rotation.set(0, forwardSign > 0 ? Math.PI : 0, 0);

    const pose = evaluateFirstPersonPose(swing, player[2], t, armSample);
    const facePos = pose.facePos.clone();
    const faceQuat = pose.faceQuat.clone();
    const leftOffPos = pose.leftOffPos.clone();
    let rightElbow = pose.rightElbow;
    let leftElbow = pose.leftElbow;

    // Keep ready/recovery racket naturally framed when looking up at lobs or turning laterally,
    // strictly gated by readyVisibleMix (0 throughout active drive, contact, and follow-through).
    const readyMix = pov ? clamp(pose.readyVisibleMix || 0, 0, 1) : 0;
    if (readyMix > 0) {
      const followGain = 0.85 * readyMix;
      const gPitch = pov.gazePitch || 0;
      const gYawR = pov.gazeYawRight || 0;
      viewEuler.set(gPitch * followGain, -gYawR * followGain, 0, 'YXZ');
      viewQuat.setFromEuler(viewEuler);

      viewRel.copy(facePos).sub(viewPivot).applyQuaternion(viewQuat);
      facePos.copy(viewPivot).add(viewRel);
      // Framing the hands must not turn a tracked racket with the camera.
      const tracked = THREE.MathUtils.smoothstep(armSample?.shaft?.confidence ?? 0, 0.08, 0.85);
      faceQuat.premultiply(viewQuat.clone().slerp(new THREE.Quaternion(), tracked));

      // Keep ready racket inside the bottom of the vertical FOV even during steep upward lobs.
      const fullCamQuat = new THREE.Quaternion().setFromEuler(new THREE.Euler(gPitch, -gYawR, 0, 'YXZ'));
      const invCamQuat = fullCamQuat.clone().invert();
      const camRel = facePos.clone().sub(viewPivot).applyQuaternion(invCamQuat);
      const camDepth = -camRel.z;
      if (camDepth > 0.25 && camRel.y < -0.56 * camDepth) {
        camRel.y = lerp(camRel.y, -0.56 * camDepth, readyMix);
        facePos.copy(viewPivot).add(camRel.applyQuaternion(fullCamQuat));
      }

      viewRel.copy(leftOffPos).sub(viewPivot).applyQuaternion(viewQuat);
      leftOffPos.copy(viewPivot).add(viewRel);

      const gripLocal = new THREE.Vector3(0, RACKET_GRIP_Y - RACKET_FACE_OFFSET_Y, 0)
        .applyQuaternion(faceQuat)
        .add(facePos);
      const reHint = rightElbow.clone().sub(viewPivot).applyQuaternion(viewQuat).add(viewPivot);
      rightElbow = solveTwoBoneIK(pose.rightShoulder, gripLocal, reHint);

      const leftGripLocal = new THREE.Vector3(0, pose.leftGripY - RACKET_FACE_OFFSET_Y, 0)
        .applyQuaternion(faceQuat)
        .add(facePos);
      const leftTargetLocal = leftOffPos.clone().lerp(leftGripLocal, pose.leftOnRacket);
      const leHint = leftElbow.clone().sub(viewPivot).applyQuaternion(viewQuat).add(viewPivot);
      leftElbow = solveTwoBoneIK(pose.leftShoulder, leftTargetLocal, leHint);
    }

    racketAnchor.position.copy(facePos);
    racketAnchor.quaternion.copy(faceQuat);
    root.updateMatrixWorld(true);

    gripTarget.set(0, RACKET_GRIP_Y, 0).applyMatrix4(racket.matrixWorld);
    pointArm(rightArm, pose.rightShoulder, rightElbow, gripTarget);

    leftRacketTarget.set(0, pose.leftGripY, 0).applyMatrix4(racket.matrixWorld);
    leftOffWorld.copy(leftOffPos).applyMatrix4(root.matrixWorld);
    leftOffWorld.lerp(leftRacketTarget, pose.leftOnRacket);
    pointArm(leftArm, pose.leftShoulder, leftElbow, leftOffWorld);
  }

  return { root, racket, racketAnchor, update };
}

function buildOpponent(scene) {
  const root = new THREE.Group();
  const jerseyMat = new THREE.MeshStandardMaterial({ color: 0xef4444, roughness: 0.65 });
  const shortsMat = new THREE.MeshStandardMaterial({ color: 0x0f172a, roughness: 0.78 });
  const skinMat = new THREE.MeshStandardMaterial({ color: 0xd99b78, roughness: 0.65 });
  const shoeMat = new THREE.MeshStandardMaterial({ color: 0xf8fafc, roughness: 0.55 });
  const capMat = new THREE.MeshStandardMaterial({ color: 0xf8fafc, roughness: 0.6 });

  const hips = new THREE.Group();
  hips.position.y = 0.92;
  root.add(hips);

  const upperBody = new THREE.Group();
  hips.add(upperBody);

  const torso = new THREE.Mesh(new THREE.CapsuleGeometry(0.17, 0.36, 6, 12), jerseyMat);
  torso.position.y = 0.32;
  torso.castShadow = true;
  upperBody.add(torso);

  const pelvis = new THREE.Mesh(new THREE.BoxGeometry(0.32, 0.18, 0.2), shortsMat);
  pelvis.position.y = 0.04;
  pelvis.castShadow = true;
  hips.add(pelvis);

  const head = new THREE.Group();
  head.position.y = 0.66;
  const skull = new THREE.Mesh(new THREE.SphereGeometry(0.115, 14, 12), skinMat);
  skull.castShadow = true;
  head.add(skull);
  const cap = new THREE.Mesh(new THREE.SphereGeometry(0.12, 14, 10, 0, Math.PI * 2, 0, Math.PI * 0.55), capMat);
  cap.position.y = 0.015;
  head.add(cap);
  const brim = new THREE.Mesh(new THREE.BoxGeometry(0.16, 0.02, 0.12), capMat);
  brim.position.set(0, 0.03, -0.11);
  head.add(brim);
  upperBody.add(head);

  const makeLeg = (sx) => {
    const leg = new THREE.Group();
    leg.position.set(sx * 0.11, 0, 0);
    const upper = new THREE.Mesh(new THREE.CapsuleGeometry(0.068, 0.36, 6, 10), shortsMat);
    upper.position.y = -0.22;
    upper.castShadow = true;
    leg.add(upper);
    const lower = new THREE.Mesh(new THREE.CapsuleGeometry(0.05, 0.36, 6, 10), skinMat);
    lower.position.y = -0.62;
    lower.castShadow = true;
    leg.add(lower);
    const shoe = new THREE.Mesh(new THREE.BoxGeometry(0.11, 0.08, 0.25), shoeMat);
    shoe.position.set(0, -0.86, -0.04);
    shoe.castShadow = true;
    leg.add(shoe);
    hips.add(leg);
    return leg;
  };
  const leftLeg = makeLeg(-1);
  const rightLeg = makeLeg(1);

  const makeOppArm = (sx) => {
    const shoulder = new THREE.Group();
    shoulder.position.set(sx * 0.23, 0.48, 0);
    const upper = new THREE.Mesh(new THREE.CapsuleGeometry(0.046, 0.22, 6, 10), skinMat);
    upper.rotation.x = Math.PI / 2;
    upper.position.z = 0.13;
    upper.castShadow = true;
    shoulder.add(upper);

    const elbow = new THREE.Group();
    elbow.position.z = 0.26;
    shoulder.add(elbow);

    const fore = new THREE.Mesh(new THREE.CapsuleGeometry(0.038, 0.2, 6, 10), skinMat);
    fore.rotation.x = Math.PI / 2;
    fore.position.z = 0.12;
    fore.castShadow = true;
    elbow.add(fore);

    const hand = new THREE.Mesh(new THREE.SphereGeometry(0.04, 10, 8), skinMat);
    hand.position.z = 0.25;
    hand.castShadow = true;
    elbow.add(hand);

    upperBody.add(shoulder);
    return { shoulder, upper, elbow, fore, hand };
  };

  const rightArm = makeOppArm(1);
  const leftArm = makeOppArm(-1);

  const oppRacket = buildStrungRacket(0xef4444);
  oppRacket.position.set(0, -RACKET_FACE_OFFSET_Y, 0);
  const oppRacketAnchor = new THREE.Group();
  oppRacketAnchor.add(oppRacket);
  root.add(oppRacketAnchor);

  scene.add(root);

  const shoulderPos = new THREE.Vector3();
  const elbowHintWorld = new THREE.Vector3();
  const elbowPos = new THREE.Vector3();
  const gripWorld = new THREE.Vector3();
  const lGripWorld = new THREE.Vector3();
  const lOffWorld = new THREE.Vector3();

  const pointOppArm = (arm, elbowHintLocal, eyeOffsetLocalX, wristWorld) => {
    arm.shoulder.getWorldPosition(shoulderPos);
    elbowHintWorld.set(eyeOffsetLocalX + elbowHintLocal.x, elbowHintLocal.y, elbowHintLocal.z).applyMatrix4(root.matrixWorld);
    elbowPos.copy(solveTwoBoneIK(shoulderPos, wristWorld, elbowHintWorld));

    arm.shoulder.lookAt(elbowPos);
    const upperLen = Math.max(0.14, shoulderPos.distanceTo(elbowPos));
    const foreLen = Math.max(0.12, elbowPos.distanceTo(wristWorld));
    arm.upper.position.z = upperLen * 0.5;
    arm.upper.scale.y = upperLen / 0.28;
    arm.elbow.position.set(0, 0, upperLen);
    arm.shoulder.updateMatrixWorld(true);
    arm.elbow.lookAt(wristWorld);
    arm.fore.position.z = foreLen * 0.46;
    arm.fore.scale.y = foreLen / 0.26;
    arm.hand.position.z = foreLen;
  };

  function update(opp, swing, oppForwardSign, t, ball, oppArms = null, oppHeadOffset = null) {
    root.position.set(opp[0], opp[2], opp[1]);
    const baseRotY = oppForwardSign > 0 ? Math.PI : 0;
    const oppRightSign = -oppForwardSign;
    const headDx = oppHeadOffset && Number.isFinite(oppHeadOffset.dx) ? oppHeadOffset.dx : 0;
    const headDy = oppHeadOffset && Number.isFinite(oppHeadOffset.dy) ? oppHeadOffset.dy : 0;
    const eyeOffsetLocalX = headDx * oppRightSign;

    const speed = opp[3];
    const strideAmp = clamp(speed / 5.5, 0, 0.55);
    const stride = Math.sin(t * 10) * strideAmp;
    leftLeg.rotation.x = stride;
    rightLeg.rotation.x = -stride;

    const pose = evaluatePlayerArmPose(swing, opp[2], t, oppArms, {
      firstPerson: false,
      shoulderOffsetY: headDy * 0.7,
    });
    const bodyTurn = pose.torsoYaw * 1.4;
    const swingDip = swing.active ? 0.04 : 0;
    hips.position.y = clamp(0.9 - swingDip + Math.abs(Math.cos(t * 10)) * 0.03 * strideAmp + headDy * 0.55, 0.68, 1.05);
    const legScaleY = clamp(hips.position.y / 0.9, 0.75, 1.15);
    leftLeg.scale.y = legScaleY;
    rightLeg.scale.y = legScaleY;

    // Lean upper body toward tracked head/shoulders while keeping feet grounded on court.
    const shoulderMidX = eyeOffsetLocalX + (pose.rightShoulder.x + pose.leftShoulder.x) * 0.5;
    upperBody.position.x = clamp(shoulderMidX * 0.75, -0.34, 0.34);
    upperBody.rotation.z = clamp((pose.rightShoulder.y - pose.leftShoulder.y) * 0.55, -0.25, 0.25);

    // Head looks toward the ball independently of shoulder coil.
    const dx = ball[0] - (opp[0] + headDx);
    const dz = ball[1] - opp[1];
    const headYaw = clamp(Math.atan2(dx * oppRightSign, Math.max(1, dz * oppForwardSign)), -0.75, 0.75);
    head.rotation.y = -headYaw - bodyTurn;

    root.rotation.y = baseRotY;
    upperBody.rotation.y = bodyTurn;

    oppRacketAnchor.position.set(eyeOffsetLocalX + pose.facePos.x, pose.facePos.y, pose.facePos.z);
    oppRacketAnchor.quaternion.copy(pose.faceQuat);
    root.updateMatrixWorld(true);

    gripWorld.set(0, RACKET_GRIP_Y, 0).applyMatrix4(oppRacket.matrixWorld);
    pointOppArm(rightArm, pose.rightElbow, eyeOffsetLocalX, gripWorld);

    lGripWorld.set(0, pose.leftGripY, 0).applyMatrix4(oppRacket.matrixWorld);
    lOffWorld.set(eyeOffsetLocalX + pose.leftOffPos.x, pose.leftOffPos.y, pose.leftOffPos.z).applyMatrix4(root.matrixWorld);
    lOffWorld.lerp(lGripWorld, pose.leftOnRacket);
    pointOppArm(leftArm, pose.leftElbow, eyeOffsetLocalX, lOffWorld);
  }

  return { root, oppRacket, oppRacketAnchor, update };
}

function buildBallAndTrail(scene) {
  const ballMat = new THREE.MeshStandardMaterial({
    map: createBallTexture(),
    emissive: 0xc2d419,
    emissiveIntensity: 0.18,
    roughness: 0.7,
  });
  const ballMesh = new THREE.Mesh(new THREE.SphereGeometry(BALL_RADIUS, 20, 16), ballMat);
  ballMesh.castShadow = true;
  scene.add(ballMesh);

  // Contact shadow disc on court
  const shadowMesh = new THREE.Mesh(
    new THREE.CircleGeometry(0.11, 20),
    new THREE.MeshBasicMaterial({ color: 0x050911, transparent: true, opacity: 0.42, depthWrite: false })
  );
  shadowMesh.rotation.x = -Math.PI / 2;
  shadowMesh.position.y = 0.006;
  scene.add(shadowMesh);

  // Subtle bounce pulse ring
  const bounceRing = new THREE.Mesh(
    new THREE.RingGeometry(0.08, 0.125, 24),
    new THREE.MeshBasicMaterial({ color: 0xe5ee34, transparent: true, opacity: 0, side: THREE.DoubleSide, depthWrite: false })
  );
  bounceRing.rotation.x = -Math.PI / 2;
  bounceRing.position.y = 0.007;
  scene.add(bounceRing);

  // Restrained rolling trail with per-vertex alpha fade from tail to ball
  const positions = new Float32Array(TRAIL_CAPACITY * 3);
  const colors = new Float32Array(TRAIL_CAPACITY * 4);
  const trailGeo = new THREE.BufferGeometry();
  trailGeo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  trailGeo.setAttribute('color', new THREE.BufferAttribute(colors, 4));
  const trailLine = new THREE.Line(
    trailGeo,
    new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, depthWrite: false })
  );
  trailLine.frustumCulled = false;
  scene.add(trailLine);

  let samples = [];
  let lastT = null;
  let lastBounce = null;

  function update(ball, t, lookAround = null) {
    const [bx, bz, by] = ball;
    ballMesh.position.set(bx, Math.max(BALL_RADIUS, by), bz);
    ballMesh.rotation.x = t * 4.5;
    ballMesh.rotation.z = t * 2.7;

    const hRatio = clamp(by / 4.0, 0, 1);
    const sScale = lerp(0.85, 2.2, hRatio);
    shadowMesh.position.set(bx, 0.006, bz);
    shadowMesh.scale.set(sScale, sScale, 1);
    shadowMesh.material.opacity = lerp(0.45, 0.08, hRatio);

    if (by <= 0.085 && (!lastBounce || Math.abs(t - lastBounce.t) > 0.25)) {
      lastBounce = { x: bx, z: bz, t };
    }
    if (lastBounce && t >= lastBounce.t && t - lastBounce.t < 0.24) {
      const u = (t - lastBounce.t) / 0.24;
      bounceRing.position.set(lastBounce.x, 0.007, lastBounce.z);
      bounceRing.scale.setScalar(1 + u * 1.4);
      bounceRing.material.opacity = (1 - u) * 0.28;
    } else {
      bounceRing.material.opacity = 0;
    }

    const sampleY = Math.max(BALL_RADIUS, by);
    if (Array.isArray(lookAround) && lookAround.length > 0) {
      samples = [];
      for (let i = 0; i < lookAround.length; i++) {
        const s = lookAround[i];
        if (s.t <= t + 1e-6 && t - s.t <= TRAIL_WINDOW_S) {
          samples.push({ t: s.t, x: s.ball[0], y: Math.max(BALL_RADIUS, s.ball[2]), z: s.ball[1] });
        }
      }
      if (samples.length === 0 || Math.abs(samples[samples.length - 1].t - t) > 1e-4) {
        samples.push({ t, x: bx, y: sampleY, z: bz });
      }
      samples = samples.slice(-TRAIL_CAPACITY);
    } else {
      if (lastT === null || t < lastT || t - lastT > 0.18) {
        samples = [];
      }
      if (lastT !== null && Math.abs(t - lastT) < 1e-6 && samples.length > 0) {
        samples[samples.length - 1] = { t, x: bx, y: sampleY, z: bz };
      } else {
        samples.push({ t, x: bx, y: sampleY, z: bz });
      }
      samples = samples.filter((s) => t - s.t <= TRAIL_WINDOW_S).slice(-TRAIL_CAPACITY);
    }
    lastT = t;

    const count = samples.length;
    const denom = Math.max(1, count - 1);
    for (let i = 0; i < count; i++) {
      const s = samples[i];
      positions[i * 3] = s.x;
      positions[i * 3 + 1] = s.y;
      positions[i * 3 + 2] = s.z;
      const frac = count > 1 ? i / denom : 1;
      const fade = frac * frac * 0.3;
      colors[i * 4] = 0.9;
      colors[i * 4 + 1] = 0.93;
      colors[i * 4 + 2] = 0.24;
      colors[i * 4 + 3] = fade;
    }
    trailGeo.setDrawRange(0, count);
    trailGeo.attributes.position.needsUpdate = true;
    trailGeo.attributes.color.needsUpdate = true;
  }

  return { update };
}

export function createScene(container) {
  const scene = new THREE.Scene();
  scene.fog = new THREE.FogExp2(0x7ca2c9, 0.0075);

  const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.05;
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  container.appendChild(renderer.domElement);

  const camera = new THREE.PerspectiveCamera(68, 16 / 9, 0.08, 220);
  camera.rotation.order = 'YXZ';

  // Lights
  const hemi = new THREE.HemisphereLight(0xdbeafe, 0x1d4d3a, 0.9);
  scene.add(hemi);

  const sun = new THREE.DirectionalLight(0xfff4df, 2.2);
  sun.position.set(-14, 22, -16);
  sun.castShadow = true;
  sun.shadow.mapSize.set(2048, 2048);
  sun.shadow.camera.near = 4;
  sun.shadow.camera.far = 75;
  sun.shadow.camera.left = -16;
  sun.shadow.camera.right = 16;
  sun.shadow.camera.top = 24;
  sun.shadow.camera.bottom = -24;
  sun.shadow.bias = -0.0004;
  scene.add(sun);

  const rim = new THREE.DirectionalLight(0x93c5fd, 0.55);
  rim.position.set(16, 12, 18);
  scene.add(rim);

  buildCourtAndStadium(scene);
  const povRig = buildFirstPersonRig(scene);
  const opponent = buildOpponent(scene);
  const ballSystem = buildBallAndTrail(scene);

  let lastRawState = null;

  const resize = () => {
    const w = container.clientWidth || 960;
    const h = container.clientHeight || 540;
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.setSize(w, h, false);
    if (lastRawState) render(lastRawState);
  };
  resize();

  const ro = typeof ResizeObserver === 'function' ? new ResizeObserver(resize) : null;
  if (ro) ro.observe(container);
  window.addEventListener('resize', resize);

  function render(rawState) {
    lastRawState = rawState;
    const state = normalizeState(rawState);
    const pov = computePovPose(state);

    camera.position.set(pov.eye[0], pov.eye[1], pov.eye[2]);
    camera.rotation.set(pov.rotation[0], pov.rotation[1], pov.rotation[2]);

    const player = state.side === 'far' ? state.far : state.near;
    const opp = state.side === 'far' ? state.near : state.far;
    const oppSide = state.side === 'far' ? 'near' : 'far';

    const playerContacts = state.contacts[state.side].length ? state.contacts[state.side] : state.hits[state.side];
    const oppContacts = state.contacts[oppSide].length ? state.contacts[oppSide] : state.hits[oppSide];

    const playerSwing = computeSwingState(playerContacts, state.t, player, state.ball, pov.forwardSign);
    const oppSwing = computeSwingState(oppContacts, state.t, opp, state.ball, -pov.forwardSign);

    povRig.update(
      [pov.eye[0], player[1], pov.eye[1] - EYE_HEIGHT],
      playerSwing,
      pov.forwardSign,
      state.t,
      state.arms[state.side],
      pov
    );
    opponent.update(
      opp,
      oppSwing,
      -pov.forwardSign,
      state.t,
      state.ball,
      state.arms[oppSide],
      state.headOffsets[oppSide]
    );
    ballSystem.update(state.ball, state.t, state.lookAround);

    renderer.render(scene, camera);
  }

  function dispose() {
    if (ro) ro.disconnect();
    window.removeEventListener('resize', resize);
    renderer.dispose();
    if (renderer.domElement.parentNode === container) {
      container.removeChild(renderer.domElement);
    }
  }

  return { render, dispose, scene, camera, povRig, opponent };
}
