import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { contactsFor, sample } from '../src/model.js';
import { prepareArmTrack } from '../src/armTrack.js';

const JOINTS = ['rw', 'lw', 're', 'le', 'rs', 'ls'];
const WRISTS = ['rw', 'lw'];
const PHASES = [
  ['preparation', -0.24],
  ['contact', 0],
  ['followthrough', 0.24],
];
const CONF_THRESHOLD = 0.55;
const WINDOW_HALF_FRAMES = 2; // 5 frames at 25 fps = 200 ms
const FORBIDDEN_TRAIN_ID = /(?<![a-z0-9])ao[-_]|sinner.*rune|rune.*sinner|(?<![a-z])rune(?![a-z])|melbourne/i;

function parseArgs(argv) {
  let baseline = false;
  const positional = [];
  for (const arg of argv) {
    if (arg === '--baseline') baseline = true;
    else positional.push(arg);
  }
  return {
    baseline,
    dataPath: positional[0] ?? 'corrected.json',
    modelPath: positional[1] ?? 'stroke-model.json',
  };
}

function readJson(path) {
  return JSON.parse(readFileSync(path, 'utf8').replace(/^\uFEFF/, ''));
}

function validateModel(model) {
  assert.ok(model && typeof model === 'object', 'Model JSON must be an object');
  assert.ok(
    Array.isArray(model.trainingIds) && model.trainingIds.length > 0,
    'Model stroke-model.json must include a non-empty trainingIds array'
  );
  for (const rawId of model.trainingIds) {
    const id = String(rawId);
    assert.ok(
      !FORBIDDEN_TRAIN_ID.test(id),
      `Model trainingIds must exclude ao-* and Sinner Rune (found "${id}")`
    );
  }
}

function validateCompletedSamples(completed, expected) {
  assert.ok(Array.isArray(completed), 'applyStrokeModel must return an array');
  assert.equal(completed.length, expected.length, 'applyStrokeModel changed sample count');
  for (let i = 0; i < expected.length; i++) {
    assert.equal(completed[i].t, expected[i].t, `Timestamp mismatch at index ${i}`);
    for (const joint of JOINTS) {
      const triple = completed[i][joint];
      assert.ok(
        Array.isArray(triple) && triple.length === 3 && triple.every(Number.isFinite),
        `Invalid ${joint} triple at index ${i}`
      );
    }
  }
}

function findNearestIndex(samples, targetT) {
  let bestIdx = 0;
  let bestDist = Infinity;
  for (let i = 0; i < samples.length; i++) {
    const d = Math.abs(samples[i].t - targetT);
    if (d < bestDist) {
      bestDist = d;
      bestIdx = i;
    }
  }
  return bestIdx;
}

function maskWristWindow(samples, lo, hi) {
  const masked = samples.map((p, i) => {
    if (i >= lo && i <= hi) {
      return {
        t: p.t,
        rw: [0, 0, 0],
        lw: [0, 0, 0],
        re: [...p.re],
        le: [...p.le],
        rs: [...p.rs],
        ls: [...p.ls],
      };
    }
    return {
      t: p.t,
      rw: [...p.rw],
      lw: [...p.lw],
      re: [...p.re],
      le: [...p.le],
      rs: [...p.rs],
      ls: [...p.ls],
    };
  });
  for (let i = lo; i <= hi; i++) {
    assert.deepEqual(masked[i].rw, [0, 0, 0]);
    assert.deepEqual(masked[i].lw, [0, 0, 0]);
  }
  return masked;
}

function emptyBucket() {
  return { count: 0, baseSum: 0, modelSum: 0, changed: 0, improved: 0 };
}

function addSample(bucket, baseErr, modelErr, changed) {
  bucket.count++;
  bucket.baseSum += baseErr;
  bucket.modelSum += modelErr;
  if (changed) bucket.changed++;
  if (modelErr < baseErr - 1e-6) bucket.improved++;
}

function formatBucket(label, b) {
  const baseMae = b.baseSum / b.count;
  const modelMae = b.modelSum / b.count;
  const delta = modelMae - baseMae;
  const sign = delta >= 0 ? '+' : '';
  return `${label.padEnd(36)} n=${String(b.count).padStart(4)}  base=${baseMae.toFixed(2).padStart(6)} cm  model=${modelMae.toFixed(2).padStart(6)} cm  delta=${(sign + delta.toFixed(2)).padStart(7)} cm  chg=${String(b.changed).padStart(4)}  win=${String(b.improved).padStart(4)}`;
}

function printSection(title, entries) {
  console.log(`\n${title}`);
  for (const [label, bucket] of entries) {
    console.log(formatBucket(label, bucket));
  }
}

async function main() {
  const { baseline, dataPath, modelPath } = parseArgs(process.argv.slice(2));
  const data = readJson(dataPath);

  let model = null;
  let applyStrokeModel;
  if (baseline) {
    applyStrokeModel = (samples) => samples;
    console.log(`Held-out evaluation (BASELINE mode, no model): data=${dataPath}`);
  } else {
    model = readJson(modelPath);
    validateModel(model);
    const mod = await import('../src/strokeModel.js');
    assert.equal(
      typeof mod.applyStrokeModel,
      'function',
      '../src/strokeModel.js must export named applyStrokeModel'
    );
    applyStrokeModel = mod.applyStrokeModel;
    console.log(
      `Held-out evaluation: data=${dataPath}, model=${modelPath}, trainingIds=${model.trainingIds.length} (ao-* & Sinner Rune excluded)`
    );
  }

  const contacts = contactsFor(
    data,
    data.hits,
    (side, t) => ({ dx: sample(data[side + 'Head'], t)[0] }),
    data.strokes
  );

  const overall = emptyBucket();
  const byPhase = new Map();
  const byShotType = new Map();
  const byPhaseShot = new Map();
  const byWrist = new Map();

  for (const side of ['near', 'far']) {
    const original = data.arms[side];
    const sideContacts = contacts[side];

    for (const contact of sideContacts) {
      const shotType = `${contact.hand} ${contact.kind} ${contact.twoHanded ? '2H' : '1H'}`;

      for (const [phase, offset] of PHASES) {
        const mid = findNearestIndex(original, contact.t + offset);
        const lo = Math.max(0, mid - WINDOW_HALF_FRAMES);
        const hi = Math.min(original.length - 1, mid + WINDOW_HALF_FRAMES);
        const masked = maskWristWindow(original, lo, hi);

        const baseTrack = prepareArmTrack(structuredClone(masked), structuredClone(sideContacts));
        const completed = applyStrokeModel(
          structuredClone(masked),
          structuredClone(sideContacts),
          model ? structuredClone(model) : null,
          side
        );
        validateCompletedSamples(completed, masked);
        const modelTrack = prepareArmTrack(completed, structuredClone(sideContacts));

        for (let i = lo; i <= hi; i++) {
          const origFrame = original[i];
          const basePred = baseTrack(origFrame.t);
          const modelPred = modelTrack(origFrame.t);

          for (const wrist of WRISTS) {
            const truth = origFrame[wrist];
            if (truth[2] < CONF_THRESHOLD) continue;

            const baseErr = Math.hypot(basePred[wrist][0] - truth[0], basePred[wrist][1] - truth[1]) * 100;
            const modelErr = Math.hypot(modelPred[wrist][0] - truth[0], modelPred[wrist][1] - truth[1]) * 100;
            const changed = Math.hypot(modelPred[wrist][0] - basePred[wrist][0], modelPred[wrist][1] - basePred[wrist][1]) > 1e-6;

            addSample(overall, baseErr, modelErr, changed);
            for (const [map, key] of [
              [byPhase, phase],
              [byShotType, shotType],
              [byPhaseShot, `${phase} | ${shotType}`],
              [byWrist, wrist],
            ]) {
              let b = map.get(key);
              if (!b) {
                b = emptyBucket();
                map.set(key, b);
              }
              addSample(b, baseErr, modelErr, changed);
            }
          }
        }
      }
    }
  }

  assert.ok(overall.count > 0, 'No confident held-out wrist points found');
  printSection('Overall', [['all held-out confident wrists', overall]]);
  printSection('By wrist', [...byWrist.entries()]);
  printSection('By phase', [...byPhase.entries()]);
  printSection(
    'By shot type',
    [...byShotType.entries()].sort((a, b) => b[1].count - a[1].count)
  );
  printSection('By phase / shot type', [...byPhaseShot.entries()]);

  console.log('\nChanged real samples (unmasked corrected.json)');
  const totals = { frames: 0, joints: 0, changedJoints: 0, wrists: 0, changedWrists: 0, confWrists: 0, changedConfWrists: 0 };
  for (const side of ['near', 'far']) {
    const original = data.arms[side];
    const sideContacts = contacts[side];
    const realCompleted = applyStrokeModel(
      structuredClone(original),
      structuredClone(sideContacts),
      model ? structuredClone(model) : null,
      side
    );
    validateCompletedSamples(realCompleted, original);

    let changedJoints = 0;
    let changedWrists = 0;
    let confWrists = 0;
    let changedConfWrists = 0;
    for (let i = 0; i < original.length; i++) {
      for (const joint of JOINTS) {
        const diff = realCompleted[i][joint].some((v, k) => Math.abs(v - original[i][joint][k]) > 1e-6);
        if (diff) changedJoints++;
        if (joint === 'rw' || joint === 'lw') {
          if (diff) changedWrists++;
          if (original[i][joint][2] >= CONF_THRESHOLD) {
            confWrists++;
            if (diff) changedConfWrists++;
          }
        }
      }
    }
    const totalJoints = original.length * JOINTS.length;
    const totalWrists = original.length * WRISTS.length;
    totals.frames += original.length;
    totals.joints += totalJoints;
    totals.changedJoints += changedJoints;
    totals.wrists += totalWrists;
    totals.changedWrists += changedWrists;
    totals.confWrists += confWrists;
    totals.changedConfWrists += changedConfWrists;
    console.log(
      `${side.padEnd(6)} frames=${original.length}  changedJoints=${changedJoints}/${totalJoints}  changedWrists=${changedWrists}/${totalWrists}  changedConfWrists=${changedConfWrists}/${confWrists}`
    );
  }
  console.log(
    `total  frames=${totals.frames}  changedJoints=${totals.changedJoints}/${totals.joints}  changedWrists=${totals.changedWrists}/${totals.wrists}  changedConfWrists=${totals.changedConfWrists}/${totals.confWrists}`
  );
}

await main();
