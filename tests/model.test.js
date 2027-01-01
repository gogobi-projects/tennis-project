import { describe, it } from 'node:test'
import assert from 'node:assert/strict'
import { corners, calibrate, sample, demo } from '../src/model.js'

function assertClose(actual, expected, eps = 1e-6, label = '') {
  assert.ok(
    Number.isFinite(actual) && Math.abs(actual - expected) <= eps,
    `${label ? label + ': ' : ''}expected ${expected} ± ${eps}, got ${actual}`
  )
}

function assertPointClose(actual, expected, eps = 1e-6, label = '') {
  assert.equal(actual.length, expected.length, `${label} length mismatch`)
  for (let i = 0; i < expected.length; i++) {
    assertClose(actual[i], expected[i], eps, `${label}[${i}]`)
  }
}

// Project a court point (x, z) through a true projective camera matrix for testing.
function makePerspectiveCamera({ fx = 1200, fy = 1200, cx = 960, cy = 540, camZ = 22, camY = 6, pitch = 0.28 }) {
  const cos = Math.cos(pitch), sin = Math.sin(pitch)
  return (x, z) => {
    const dx = x
    const dy = -camY
    const dz = z - camZ
    // Camera looks toward -z (pitch tilts downward toward court)
    const xc = dx
    const yc = cos * dy - sin * dz
    const zc = -sin * dy - cos * dz
    return [cx + fx * (xc / zc), cy - fy * (yc / zc)]
  }
}

describe('court projection (corners and calibrate)', () => {
  it('defines standard doubles court corners in metres', () => {
    assert.deepEqual(corners, [
      [-5.485, -11.885],
      [5.485, -11.885],
      [5.485, 11.885],
      [-5.485, 11.885],
    ])
  })

  it('maps an axis-aligned rectangle accurately', () => {
    const project = calibrate([[0, 0], [100, 0], [100, 200], [0, 200]])
    for (const [i, [u, v]] of [[0, 0], [100, 0], [100, 200], [0, 200]].entries()) {
      assertPointClose(project(u, v), corners[i], 1e-9, `corner ${i}`)
    }
    assertPointClose(project(50, 100), [0, 0], 1e-9, 'court center')
    assertPointClose(project(75, 50), [5.485 / 2, -11.885 / 2], 1e-9, 'quarter point')
  })

  it('recovers true court coordinates from a 3D perspective trapezoid', () => {
    const cam = makePerspectiveCamera({})
    const imageCorners = corners.map(([x, z]) => cam(x, z))
    const project = calibrate(imageCorners)

    for (const [i, [u, v]] of imageCorners.entries()) {
      assertPointClose(project(u, v), corners[i], 1e-6, `perspective corner ${i}`)
    }

    // Net center and singles service-line intersections should invert projective foreshortening
    const targets = [
      [0, 0],
      [-4.115, -6.4],
      [4.115, -6.4],
      [0, 6.4],
      [2.5, 9.5],
    ]
    for (const [x, z] of targets) {
      const [u, v] = cam(x, z)
      assertPointClose(project(u, v), [x, z], 1e-6, `court (${x}, ${z})`)
    }
  })

  it('calibrates when the vanishing line passes through image origin (0, 0)', () => {
    // True projection: x = 10*u/v, z = 10/v - 20, so v = 0 is the horizon through (0, 0)
    const cam = (x, z) => [(x * 1) / (z + 20), 10 / (z + 20)]
    const imageCorners = corners.map(([x, z]) => cam(x, z))
    const project = calibrate(imageCorners)

    for (const [i, [u, v]] of imageCorners.entries()) {
      assertPointClose(project(u, v), corners[i], 1e-6, `horizon corner ${i}`)
    }
    const [u0, v0] = cam(0, 0)
    assertPointClose(project(u0, v0), [0, 0], 1e-6, 'horizon origin net center')
  })

  it('calibrates across rotated orientations and extreme coordinate scales', () => {
    const rotated = [[200, 0], [200, 100], [0, 100], [0, 0]]
    const rotProj = calibrate(rotated)
    for (const [i, [u, v]] of rotated.entries()) {
      assertPointClose(rotProj(u, v), corners[i], 1e-9, `rotated corner ${i}`)
    }

    for (const scale of [1e-10, 1e7]) {
      const pts = [[0, 0], [scale, 0], [scale, 2 * scale], [0, 2 * scale]]
      const p = calibrate(pts)
      assertPointClose(p(0.5 * scale, scale), [0, 0], 1e-7, `scale ${scale} center`)
      assertPointClose(p(scale, 0), corners[1], 1e-7, `scale ${scale} corner 1`)
    }
  })
})

describe('player speed (sample with ball = false)', () => {
  it('interpolates position linearly and computes 3D speed in km/h', () => {
    // 3m lateral + 4m depth = 5m in 2s => 2.5 m/s = 9.0 km/h
    const track = [[1, 0, 0, 0], [3, 3, 4, 0]]
    assertPointClose(sample(track, 2), [1.5, 2, 0, 9.0], 1e-9, 'midpoint')
    assertPointClose(sample(track, 1.5), [0.75, 1, 0, 9.0], 1e-9, 'quarter')
  })

  it('ignores spin when ball is false', () => {
    const track = [[0, 0, 0, 1], [1, 2, 0, 1]]
    assertPointClose(sample(track, 0.5, 8, false), [1, 0, 1, 7.2], 1e-9)
    assertPointClose(sample(track, 0.5, -5, false), [1, 0, 1, 7.2], 1e-9)
  })

  it('produces plausible court positions and speeds for demo player tracks', () => {
    const [x, z, y, speed] = sample(demo.near, 0.6)
    assertClose(x, -0.5, 1e-9)
    assertClose(z, 12.8, 1e-9)
    assertClose(y, 0, 1e-9)
    assertClose(speed, Math.hypot(3, -0.4) / 1.2 * 3.6, 1e-9)
  })
})

describe('ball flight and spin (sample with ball = true)', () => {
  it('computes parabolic gravity arc and speed when spin is 0', () => {
    // Symmetric arc over dt = 2s from y=1 to y=1 => apex at t=1 is 1 + 9.81*4/8 = 5.905 m
    // Horizontal vx = 10 m/s = 36 km/h, vy(1) = 0
    const track = [[0, 0, 0, 1], [2, 20, 0, 1]]
    const [x, z, y, speed] = sample(track, 1, 0, true)
    assertClose(x, 10, 1e-9)
    assertClose(z, 0, 1e-9)
    assertClose(y, 1 + (9.81 * 4) / 8, 1e-9)
    assertClose(speed, 36, 1e-9)

    // Symmetric times around midpoint have equal height and speed
    const left = sample(track, 0.4, 0, true)
    const right = sample(track, 1.6, 0, true)
    assertClose(left[2], right[2], 1e-9, 'symmetric height')
    assertClose(left[3], right[3], 1e-9, 'symmetric speed')
  })

  it('models topspin (positive spin) and backspin (negative spin)', () => {
    const track = [[0, 0, -10, 1], [1, 0, 10, 1]]
    const flatMid = sample(track, 0.5, 0, true)
    const topspinMid = sample(track, 0.5, 5, true)
    const backspinMid = sample(track, 0.5, -5, true)

    // Stronger downward acceleration bows the trajectory higher between fixed endpoints
    assert.ok(topspinMid[2] > flatMid[2], 'topspin requires higher arc between fixed endpoints')
    assert.ok(backspinMid[2] < flatMid[2], 'backspin produces flatter arc between fixed endpoints')
    assertClose(topspinMid[2], 1 + ((9.81 + 5) * 1) / 8, 1e-9)
    assertClose(backspinMid[2], 1 + ((9.81 - 5) * 1) / 8, 1e-9)

    // At launch (t=0), topspin has higher vertical speed component than flat/backspin
    const flatStart = sample(track, 0, 0, true)
    const topspinStart = sample(track, 0, 5, true)
    const backspinStart = sample(track, 0, -5, true)
    assert.ok(topspinStart[3] > flatStart[3])
    assert.ok(backspinStart[3] < flatStart[3])
  })

  it('clears the net on demo ball shots', () => {
    // First shot goes from z=12 at t=0 to z=-8 at t=0.78; z=0 occurs at t = 0.78 * 12/20 = 0.468
    const [, zAtNet, yAtNet] = sample(demo.ball, 0.468, 0, true)
    assertClose(zAtNet, 0, 1e-9)
    assert.ok(yAtNet > 0.914, `expected net clearance > 0.914m, got ${yAtNet}`)
  })
})

describe('sample endpoints and clamping', () => {
  const track = [[1, 0, 0, 0], [3, 6, 0, 0], [5, 6, 8, 0]]

  it('preserves segment speed at start endpoint and end endpoint without dropping to 0', () => {
    const start = sample(track, 1)
    assertPointClose(start, [0, 0, 0, 10.8], 1e-9, 'start endpoint')

    const end = sample(track, 5)
    assertPointClose(end, [6, 8, 0, 14.4], 1e-9, 'end endpoint')

    // Continuous limit from the interior into the end endpoint
    const nearEnd = sample(track, 5 - 1e-6)
    assertClose(end[3], nearEnd[3], 1e-4, 'end speed continuity')
  })

  it('evaluates demo tracks at t = 4.44 without sudden zero speed', () => {
    const nearEnd = sample(demo.near, 4.44)
    const nearJustBefore = sample(demo.near, 4.43999)
    assertClose(nearEnd[3], nearJustBefore[3], 1e-3, 'demo.near end speed')
    assert.ok(nearEnd[3] > 1, 'demo.near end speed should be non-zero')

    const ballEnd = sample(demo.ball, 4.44, 0, true)
    const ballJustBefore = sample(demo.ball, 4.43999, 0, true)
    assertClose(ballEnd[3], ballJustBefore[3], 1e-2, 'demo.ball end speed')
    assert.ok(ballEnd[3] > 10, 'demo.ball end speed should be non-zero')
  })

  it('evaluates interior knot continuously in position with outgoing segment speed', () => {
    const knot = sample(track, 3)
    assertPointClose(knot, [6, 0, 0, 14.4], 1e-9, 'interior knot')
  })

  it('clamps strictly outside the track range with zero speed', () => {
    assertPointClose(sample(track, 0), [0, 0, 0, 0], 1e-9, 'before start')
    assertPointClose(sample(track, 6), [6, 8, 0, 0], 1e-9, 'after end')
  })

  it('handles single-point tracks safely', () => {
    const single = [[2, 3, 4, 1]]
    assertPointClose(sample(single, 1), [3, 4, 1, 0], 1e-9, 'before single')
    assertPointClose(sample(single, 2), [3, 4, 1, 0], 1e-9, 'at single')
    assertPointClose(sample(single, 3), [3, 4, 1, 0], 1e-9, 'after single')
  })
})

describe('degenerate inputs', () => {
  it('returns [0, 0, 0, 0] safely for empty or missing tracks', () => {
    assert.deepEqual(sample([], 0), [0, 0, 0, 0])
    assert.deepEqual(sample([], 2.5, 4, true), [0, 0, 0, 0])
    assert.deepEqual(sample(null, 1), [0, 0, 0, 0])
    assert.deepEqual(sample(undefined, 1, 0, true), [0, 0, 0, 0])
  })

  it('does not produce NaN or Infinity for duplicate timestamps or non-finite t', () => {
    const dupOnly = [[1, 2, 3, 0], [1, 4, 5, 0]]
    const r1 = sample(dupOnly, 1, 0, true)
    assert.ok(r1.every(Number.isFinite), `expected finite result, got ${r1}`)
    assertClose(r1[3], 0, 1e-9)

    const dupAtEnd = [[0, 0, 0, 0], [1, 3, 0, 0], [1, 5, 0, 0]]
    const r2 = sample(dupAtEnd, 1, 0, true)
    assert.ok(r2.every(Number.isFinite), `expected finite result, got ${r2}`)

    const dupMid = [[0, 0, 0, 0], [1, 3, 0, 0], [1, 5, 0, 0], [2, 8, 0, 0]]
    const r3 = sample(dupMid, 1.5, 0, false)
    assertPointClose(r3, [6.5, 0, 0, 10.8], 1e-9, 'after duplicate mid')
    assertPointClose(sample(dupMid, 1, 0, false), [5, 0, 0, 10.8], 1e-9, 'at duplicate mid')

    const nanT = sample(demo.near, NaN)
    assert.deepEqual(nanT, [0, 0, 0, 0])

    const nanSpin = sample([[0, 0, 0, 1], [2, 20, 0, 1]], 1, NaN, true)
    assertClose(nanSpin[2], 1 + (9.81 * 4) / 8, 1e-9, 'NaN spin defaults to 0')
  })

  it('handles unsorted track timestamps without mutating caller array', () => {
    const unsorted = [[2, 4, 0, 0], [0, 0, 0, 0], [1, 2, 0, 0]]
    const snapshot = structuredClone(unsorted)
    assertPointClose(sample(unsorted, 1.5), [3, 0, 0, 7.2], 1e-9, 'unsorted midpoint')
    assert.deepEqual(unsorted, snapshot, 'caller track should not be mutated')
  })

  it('rejects malformed, duplicate, or collinear points in calibrate', () => {
    const invalidCases = [
      [],
      null,
      undefined,
      [[0, 0], [1, 0], [1, 1]],
      [[0, 0], [1, 0], [1, 1], [0, 1], [0.5, 0.5]],
      [[0, 0], [1, 0], [1, 1], [NaN, 1]],
      [[0, 0], [1, 0], [1, 1], [Infinity, 1]],
      [[0, 0], [1]],
      // Duplicates
      [[0, 0], [0, 0], [1, 1], [0, 1]],
      [[5, 5], [5, 5], [5, 5], [5, 5]],
      // 3 collinear (every 3-of-4 subset, including off-origin lines)
      [[0, 0], [1, 0], [2, 0], [0, 1]],
      [[0, 0], [1, 0], [0, 1], [2, 0]],
      [[0, 0], [0, 1], [1, 0], [2, 0]],
      [[0, 1], [0, 0], [1, 0], [2, 0]],
      [[1, 0], [0, 1], [0.5, 0.5], [2, 2]],
      // All 4 collinear
      [[0, 0], [1, 1], [2, 2], [3, 3]],
      [[0, 0], [1e6, 0], [2e6, 0], [3e6, 0]],
    ]
    for (const pts of invalidCases) {
      assert.throws(
        () => calibrate(pts),
        { message: 'Mark four distinct court corners.' },
        `expected calibrate to throw for ${JSON.stringify(pts)}`
      )
    }
  })
})
