import { EYE_HEIGHT } from './armPose.js';

const LOOK_AROUND_HALF_WIN_S = 0.2;
const LOOK_AROUND_FLAT_FRAC = 0.45;

const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
const lerp = (a, b, t) => a + (b - a) * t;

// C2-continuous quintic interpolation avoids second-derivative kinks that spike angular jerk.
const smootherstep = (e0, e1, x) => {
  const u = clamp((x - e0) / (e1 - e0), 0, 1);
  return u * u * u * (u * (u * 6 - 15) + 10);
};

// Smooth C-infinity floor >= `floor` so close-range passes do not divide by zero.
const softFloor = (x, floor, knee = 1.0) => {
  const d = x - floor;
  return floor + 0.5 * (d + Math.hypot(d, knee));
};

// Smooth C2 range saturation that keeps linear tracking inside the inner zone and rounds the limits.
const softRange = (x, lo, hi, margin = 0.16) => {
  const mid = 0.5 * (lo + hi);
  const half = 0.5 * (hi - lo);
  const inner = Math.max(0, half - margin);
  const d = x - mid;
  if (Math.abs(d) <= inner) return x;
  return mid + Math.sign(d) * (inner + margin * Math.tanh((Math.abs(d) - inner) / margin));
};

const tukeyCosineWeight = (u) => {
  const a = Math.abs(u);
  if (a >= 1) return 0;
  if (a <= LOOK_AROUND_FLAT_FRAC) return 1;
  return 0.5 * (1 + Math.cos((Math.PI * (a - LOOK_AROUND_FLAT_FRAC)) / (1 - LOOK_AROUND_FLAT_FRAC)));
};

function sample4(arr, fallback) {
  return Array.isArray(arr) && arr.length >= 3
    ? [Number(arr[0]) || 0, Number(arr[1]) || 0, Number(arr[2]) || 0, Number(arr[3]) || 0]
    : fallback;
}

export function normalizeLookAround(rawLookAround) {
  if (!Array.isArray(rawLookAround) || rawLookAround.length === 0) return null;
  const out = [];
  for (let i = 0; i < rawLookAround.length; i++) {
    const s = rawLookAround[i];
    if (!s || typeof s !== 'object' || !Number.isFinite(s.t)) continue;
    const rawHead = s.head && typeof s.head === 'object' ? s.head : {};
    out.push({
      t: Number(s.t),
      near: sample4(s.near, [0, 12.5, 0, 0]),
      far: sample4(s.far, [0, -12.5, 0, 0]),
      ball: sample4(s.ball, [0, 0, 1, 0]),
      head: {
        dx: Number.isFinite(rawHead.dx) ? Number(rawHead.dx) : 0,
        dy: Number.isFinite(rawHead.dy) ? Number(rawHead.dy) : 0,
        yaw: Number(rawHead.yaw) || 0,
        pitch: Number(rawHead.pitch) || 0,
      },
    });
  }
  if (out.length === 0) return null;
  out.sort((a, b) => a.t - b.t);
  return out;
}

function resolveGazeContacts(state) {
  const side = state.side === 'far' ? 'far' : 'near';
  const contacts = state.contacts?.[side];
  return Array.isArray(contacts) ? contacts : [];
}

function computeSampleGazeDir(sample, side, forwardSign, rightSign, contacts) {
  const player = side === 'far' ? sample.far : sample.near;
  const opp = side === 'far' ? sample.near : sample.far;
  const head = sample.head || { dx: 0, dy: 0 };

  const ex = player[0] + head.dx;
  const ey = player[2] + EYE_HEIGHT + head.dy;
  const ez = player[1];

  const bRight = (sample.ball[0] - ex) * rightSign;
  const bUp = sample.ball[2] - ey;
  const bFwd = (sample.ball[1] - ez) * forwardSign;

  const oRight = (opp[0] - ex) * rightSign;
  const oUp = 1.15 - ey;
  const oFwd = Math.max(4.0, (opp[1] - ez) * forwardSign);

  const anchorRight = (0 - ex) * rightSign * 0.16;
  const anchorUp = 1.15 - ey;
  const anchorFwd = 14.0;

  // Taper ball pursuit smoothly near the body when no contact is active so fast passing shots
  // do not whip the camera yaw, while preserving full pursuit across the court.
  const farTaper = smootherstep(0.6, 6.5, bFwd);
  const ballWeight = lerp(0.42, 0.85, farTaper);

  const effFwdYaw = softFloor(bFwd, 2.2, 1.0);
  const effFwdPitch = softFloor(bFwd, 2.6, 1.1);
  const effRight = lerp(softRange(bRight, -1.5, 1.5, 0.45), bRight, smootherstep(0.5, 3.2, bFwd));

  const oppMix = 0.24 * smootherstep(2.0, 14.0, bFwd);
  const baseRight = lerp(anchorRight, oRight, oppMix);
  const baseUp = lerp(anchorUp, oUp, oppMix);
  const baseFwd = lerp(anchorFwd, oFwd, oppMix);

  const ballLenYaw = Math.hypot(effRight, bUp, effFwdYaw);
  const ballLenPitch = Math.hypot(effRight, bUp, effFwdPitch);
  const baseLen = Math.hypot(baseRight, baseUp, baseFwd);

  let dx = lerp(baseRight / baseLen, effRight / ballLenYaw, ballWeight);
  let dy = lerp(baseUp / baseLen, bUp / ballLenPitch, ballWeight);
  let dz = lerp(baseFwd / baseLen, effFwdYaw / ballLenYaw, ballWeight);

  // Smooth gaze anticipation into contact and quiet-eye hold through the strike.
  for (let i = 0; i < contacts.length; i++) {
    const c = contacts[i];
    const cdt = sample.t - c.t;
    if (cdt <= -0.5 || cdt >= 0.44) continue;
    const env = cdt < 0 ? smootherstep(-0.5, -0.04, cdt) : 1 - smootherstep(0.02, 0.44, cdt);
    if (env <= 0) continue;

    const cRight = softRange(c.right, -1.5, 1.5, 0.45);
    const cUp = c.height - ey;
    const cFwdYaw = softFloor(c.forward, 1.65, 0.85);
    const cFwdPitch = softFloor(c.forward, 1.8, 0.95);
    const cLenYaw = Math.hypot(cRight, cUp, cFwdYaw);
    const cLenPitch = Math.hypot(cRight, cUp, cFwdPitch);

    const mix = env * 0.82;
    dx = lerp(dx, cRight / cLenYaw, mix);
    dy = lerp(dy, cUp / cLenPitch, mix);
    dz = lerp(dz, cFwdYaw / cLenYaw, mix);
  }

  const len = Math.hypot(dx, dy, dz) || 1;
  return [dx / len, dy / len, dz / len];
}

export function computeGazePose(state) {
  const { near, far, side, t, head } = state;
  const player = side === 'far' ? far : near;
  const forwardSign = side === 'far' ? 1 : -1;
  const rightSign = -forwardSign;
  const speed = player[3] || 0;
  const hasHeadVertical = Math.abs(head.dy) > 1e-4;
  const bob = hasHeadVertical ? 0 : Math.sin(t * 10.5) * 0.012 * clamp(speed / 4.2, 0, 1);

  const eyeX = player[0] + head.dx;
  const eyeY = player[2] + EYE_HEIGHT + head.dy + bob;
  const eyeZ = player[1];

  const lookAround = Array.isArray(state.lookAround) && state.lookAround.length > 0 ? state.lookAround : null;
  const contacts = resolveGazeContacts(state);

  let gx = 0;
  let gy = 0;
  let gz = 0;
  let wSum = 0;

  if (lookAround) {
    for (let i = 0; i < lookAround.length; i++) {
      const s = lookAround[i];
      const u = (s.t - t) / LOOK_AROUND_HALF_WIN_S;
      const w = tukeyCosineWeight(u);
      if (w <= 0) continue;
      const [sx, sy, sz] = computeSampleGazeDir(s, side, forwardSign, rightSign, contacts);
      gx += sx * w;
      gy += sy * w;
      gz += sz * w;
      wSum += w;
    }
  }

  if (wSum > 0) {
    gx /= wSum;
    gy /= wSum;
    gz /= wSum;
  } else {
    [gx, gy, gz] = computeSampleGazeDir(state, side, forwardSign, rightSign, contacts);
  }

  const gazeYawRight = softRange(Math.atan2(gx, gz), -0.72, 0.72, 0.16);
  const gazePitch = softRange(Math.atan2(gy, Math.hypot(gx, gz)), -0.44, 0.68, 0.14);

  const baseYaw = side === 'far' ? Math.PI : 0;
  const yaw = baseYaw - gazeYawRight + head.yaw;
  const pitch = gazePitch + head.pitch;
  const roll = softRange(-gazeYawRight * 0.012, -0.012, 0.012, 0.004);

  return {
    eye: [eyeX, eyeY, eyeZ],
    rotation: [pitch, yaw, roll],
    forwardSign,
    gazeYawRight,
    gazePitch,
  };
}
