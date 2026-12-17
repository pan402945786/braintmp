'use strict';

const assert = require('node:assert/strict');
const crypto = require('node:crypto');
const { RNG, makeEpisode } = require('./ten_neuron_context_experiment');
const { seedFor, feedWindow } = require('./route_growth_trial');
const { episodeWork, parameterCount } = require('./route_growth_study');
const { birth } = require('./residual_growth');
const { DifferentiationPredictor, clone, configureRates, score } = require('./route_differentiation_model');

const VERSION = '4D:v1';
const COUNTS = Object.freeze({ smoke: 3, calibration: 20, development: 40 });
const C = Object.freeze({ widths: [3, 4, 5, 6], rates: [0.0075, 0.015], qs: [0.60, 0.75], noise: 0.04,
  oldWindows: 120, newWindows: 64, trainSize: 60, qualificationWindows: [112, 116, 120], qualificationSize: 200,
  qualificationAccuracy: 0.98, qualificationLoss: 0.08, calibrationStable: 18, developmentStable: 36,
  heldSize: 400, checkpoints: [0, 1, 4, 8, 16, 32, 48, 64], speedWindows: 32,
  birthSize: 100, birthTolerance: 1e-10, diagnosticSize: 200, diagnosticWindows: [0, 32, 64],
  parentShare: 0.75, oldFactor: 0.25, bootstrapSeed: 44017, resamples: 10000, intervalIndices: [249, 9749],
  minimumInterference: 0.05, minimumDifferential: 0.02, minimumKAccuracy: 0.80, minimumFAccuracy: 0.90,
  minimumProtection: 0.02, noninferiorityMargin: 0.02, minimumCDAccuracy: 0.90, highAccuracy: 0.95 });
const SMOKE_SETTINGS = Object.freeze({ H: C.widths[0], eta: C.rates[0], q: C.qs[0] });
const PRIMARY = Object.freeze({ task: 'C', comparison: 'CD vs ZD, equal episode count',
  pairedDirections: ['F_ZD - F_CD', 'U_CD - U_ZD', 'E_CD - E_ZD'], population: 'common pre-branch A-qualified seeds' });
const TASKS = ['A', 'A-prime', 'B', 'C', 'N'];
const ARMS = ['K', 'S', 'Z', 'ZD', 'CU', 'CD', 'F', 'FS'];
const SHORT_ARMS = ['K', 'S', 'ZD', 'CD'];
const DIAGNOSTIC_ARMS = ['Z', 'ZD', 'CU', 'CD'];
const ROUTES = Array.from({ length: 4 }, (_, i) => makeEpisode(new RNG(1), i).targets);
const digest = value => crypto.createHash('sha256').update(JSON.stringify(value)).digest('hex');
const sum = values => values.reduce((a, b) => a + b, 0);
const mean = values => sum(values) / values.length;

function seeds(stage) {
  assert(Object.hasOwn(COUNTS, stage), 'unknown stage');
  return Array.from({ length: COUNTS[stage] }, (_, i) => seedFor(20261214, `${VERSION}:${stage}:${i}`));
}

function grid() {
  return C.widths.flatMap(H => C.rates.map(eta => ({ H, eta })));
}

function streamsFor(seed) {
  const ledger = {};
  const used = new Set();
  const stream = key => {
    if (!Object.hasOwn(ledger, key)) {
      const result = seedFor(seed, `${VERSION}:data:${key}`);
      assert(!used.has(result), `random stream collision at ${key}`);
      used.add(result);
      ledger[key] = result;
    }
    return ledger[key];
  };
  return { stream, ledger };
}

function clue(i, task, q) {
  const vector = [0, 0, 0, 0, 0];
  if (task === 'B') vector[i + 2] = 1;
  else if (task === 'C' || task === 'N') {
    const norm = Math.sqrt(q ** 2 + (1 - q) ** 2);
    vector[i] = q / norm;
    vector[i + 2] = (1 - q) / norm;
  } else vector[i] = task === 'A-prime' ? 0.8 : 1;
  return vector;
}

function separation(q) {
  const pairs = [0, 1].flatMap(i => [0, 1].map(j =>
    Math.max(...clue(i, 'A', q).map((x, k) => Math.abs(x - clue(j, 'C', q)[k])))));
  const distance = Math.min(...pairs);
  assert(distance > 2 * C.noise, 'A and C cue supports overlap');
  return { minLInfinity: distance, twiceNoise: 2 * C.noise, margin: distance - 2 * C.noise };
}

function dataset(stream, purpose, task, size, q) {
  assert(size > 0 && size % 2 === 0);
  assert(TASKS.includes(task));
  const family = ['B', 'C', 'N'].includes(task) ? 'BCN' : task;
  const key = `${purpose}:${family}`;
  const order = new RNG(stream(`${key}:order`));
  const noise = new RNG(stream(`${key}:noise`));
  const labels = task === 'N' ? new RNG(stream(`${key}:N-labels`)) : null;
  const entries = Array.from({ length: size }, (_, i) => Number(i >= size / 2));
  for (let i = size - 1; i > 0; i--) {
    const j = order.int(0, i);
    [entries[i], entries[j]] = [entries[j], entries[i]];
  }
  return entries.map(i => {
    const { inputs } = makeEpisode(noise, i, C.noise);
    inputs[0][i] -= 1;
    const cue = clue(i, task, q);
    for (let k = 0; k < cue.length; k++) inputs[0][k] += cue[k];
    const route = family === 'BCN' ? i + 2 : i;
    const targets = labels ? Array.from({ length: 12 }, () => labels.int(0, 2)) : ROUTES[route].slice();
    return { inputs, targets };
  });
}

function qualify(checks) {
  return checks.length === C.qualificationWindows.length && checks.every((point, i) =>
    point.window === C.qualificationWindows[i] && point.accuracy >= C.qualificationAccuracy && point.loss <= C.qualificationLoss);
}

const isFiniteModel = model => [model.inputWeights, model.recurrentWeights, model.outputWeights,
  [model.hiddenBias, model.outputBias]].every(matrix => matrix.every(row => row.every(Number.isFinite)));

function pretrain({ H, eta }, stream, heldOld) {
  const model = new DifferentiationPredictor(H, stream('initialization'));
  const initial = clone(model);
  const curve = [];
  const qualification = [];
  const trainHashes = [];
  for (let window = 1; window <= C.oldWindows; window++) {
    const episodes = dataset(stream, `train:old:${window}`, 'A', C.trainSize);
    trainHashes.push(digest(episodes));
    curve.push(feedWindow(model, episodes, eta));
    assert(isFiniteModel(model), `non-finite A model at window ${window}`);
    if (C.qualificationWindows.includes(window)) {
      const check = dataset(stream, `qualification:${window}`, 'A', C.qualificationSize);
      qualification.push({ window, ...score(model, check), dataHash: digest(check) });
    }
  }
  const count = C.oldWindows * C.trainSize;
  return { H, eta, initial, final: model, curve, qualification, stable: qualify(qualification),
    heldOld: score(model, heldOld), trainHashes, training: { count, work: count * episodeWork(H, true), peak: parameterCount(H) } };
}

function parentUnit(model) {
  const norm = i => sum(model.outputWeights.map(row => row[i] * row[i]));
  let parent = 0;
  for (let i = 1; i < model.activeNeurons; i++) if (norm(i) > norm(parent)) parent = i;
  return parent;
}

function exactCopy(model, parent) {
  const child = model.activeNeurons;
  assert(parent >= 0 && parent < child);
  const indices = Array.from({ length: child + 1 }, (_, i) => i === child ? parent : i);
  const scale = indices.map((_, i) => i === parent ? C.parentShare : i === child ? 1 - C.parentShare : 1);
  const copy = clone(model);
  copy.activeNeurons = child + 1;
  copy.inputWeights = indices.map(i => model.inputWeights[i].slice());
  copy.hiddenBias = indices.map(i => model.hiddenBias[i]);
  copy.recurrentWeights = indices.map(i => indices.map((j, column) => scale[column] * model.recurrentWeights[i][j]));
  copy.outputWeights = model.outputWeights.map(row => indices.map((j, column) => scale[column] * row[j]));
  return copy;
}

function predictionShift(reference, candidate, episodes) {
  let max = 0;
  for (const { inputs } of episodes) {
    const a = reference.predict(inputs);
    const b = candidate.predict(inputs);
    for (let t = 0; t < 12; t++) for (let k = 0; k < 3; k++) max = Math.max(max, Math.abs(a[t][k] - b[t][k]));
  }
  return max;
}

function createBranch(source, arm, eta, parent, birthSeed, birthData, H) {
  const child = source.activeNeurons;
  const copied = arm === 'CU' || arm === 'CD';
  const grew = DIAGNOSTIC_ARMS.includes(arm);
  const model = copied ? exactCopy(source, parent) : clone(source);
  const action = { type: 'none' };
  if (grew) {
    if (!copied) birth(model, 'zero', birthSeed);
    Object.assign(action, { type: copied ? 'copy' : 'zero', window: 0, child, parent,
      ...(copied ? { parentShare: C.parentShare } : { seed: birthSeed }) });
    action.shift = Object.fromEntries(Object.entries(birthData).map(([task, episodes]) =>
      [task, predictionShift(source, model, episodes)]));
    assert(Object.values(action.shift).every(value => value <= C.birthTolerance), `birth prediction changed: ${JSON.stringify(action)}`);
  }
  assert.equal(model.activeNeurons, ['K', 'S'].includes(arm) ? H : H + 1);
  const factor = ['S', 'FS', 'ZD', 'CD'].includes(arm) ? C.oldFactor : 1;
  const rateChild = arm === 'ZD' || arm === 'CD' ? child : null;
  configureRates(model, eta, factor, rateChild);
  return { model, action, rate: { eta, oldFactor: factor, child: rateChild } };
}

function diagnostic(model, tasks) {
  const result = {};
  for (const [task, episodes] of Object.entries(tasks)) {
    const baseline = score(model, episodes);
    const D = Array.from({ length: model.activeNeurons }, (_, unit) => {
      const masked = clone(model);
      const saved = [];
      for (const row of [...masked.recurrentWeights, ...masked.outputWeights]) {
        saved.push(row[unit]);
        row[unit] = 0;
      }
      const disabled = score(masked, episodes);
      [...masked.recurrentWeights, ...masked.outputWeights].forEach((row, index) => { row[unit] = saved[index]; });
      assert.equal(predictionShift(model, masked, episodes), 0, 'ablation restoration changed probabilities');
      return disabled.loss - baseline.loss;
    });
    result[task] = { baseline, D };
  }
  return result;
}

function forwardWork(width) {
  return 12 * (2 * (width * width + 8 * width) + width + 15);
}

function budgetPlan(H, width, type) {
  const unitWork = episodeWork(width, true);
  const birthWork = type === 'none' ? 0 : parameterCount(H + 1) + (type === 'copy' ? 6 * H + 2 * (H + 1 + 3) : 0);
  const fullCount = C.newWindows * C.trainSize;
  const limit = fullCount * episodeWork(H, true);
  const count = Math.min(fullCount, Math.floor((limit - birthWork) / unitWork));
  assert(count > 0 && count * unitWork + birthWork <= limit);
  return { limit, count, unitWork, birthWork, fullCount, peak: parameterCount(width) };
}

function runBranch({ old, arm, task, H, eta, inputs, parent = null, birthSeed = null, birthData, diagnosticData }) {
  const { model, action, rate } = createBranch(old.final, arm, eta, parent, birthSeed, birthData, H);
  const initial = clone(model);
  const plan = budgetPlan(H, model.activeNeurons, action.type);
  const { heldOld, held, heldC, train } = inputs;
  const trajectory = [];
  const ablations = [];
  const curve = [];
  let matched;
  let count = 0;
  const evaluate = window => {
    if (C.checkpoints.includes(window)) trajectory.push({ window, old: score(model, heldOld), next: score(model, held) });
    if (diagnosticData && C.diagnosticWindows.includes(window)) ablations.push({ window, ...diagnostic(model, diagnosticData) });
  };
  const budgetSnapshot = candidate => {
    matched = { count: plan.count, work: plan.count * plan.unitWork + plan.birthWork,
      old: score(candidate, heldOld), C: score(candidate, heldC) };
    matched.utilization = matched.work / plan.limit;
  };
  evaluate(0);
  for (let window = 1; window <= C.newWindows; window++) {
    const episodes = train[window - 1];
    const split = plan.count - count;
    const sameWindow = split > 0 && split < episodes.length ? {
      length: episodes.length,
      *[Symbol.iterator]() {
        for (let i = 0; i < episodes.length; i++) {
          if (i === split) budgetSnapshot(model);
          yield episodes[i];
        }
      },
    } : episodes;
    curve.push(feedWindow(model, sameWindow, eta));
    assert(isFiniteModel(model), `non-finite ${task}/${arm} model at window ${window}`);
    count += episodes.length;
    if (count === plan.count) budgetSnapshot(model);
    evaluate(window);
  }
  assert.equal(count, plan.fullCount);
  assert(matched);
  const final = trajectory.at(-1);
  const metrics = { F: final.old.loss - old.heldOld.loss,
    U: mean(curve.slice(0, C.speedWindows).map(point => point.delayedLoss)), E: final.next.loss,
    maxF: Math.max(...trajectory.map(point => point.old.loss - old.heldOld.loss)),
    oldAccuracy: final.old.accuracy, accuracy: final.next.accuracy,
    allPreUpdateLoss: mean(curve.map(point => point.delayedLoss)) };
  const birthForward = action.type === 'none' ? 0 : 2 * C.birthSize * (forwardWork(H) + forwardWork(H + 1));
  const ablationForward = ablations.length * 2 * C.diagnosticSize * (1 + 3 * model.activeNeurons) * forwardWork(model.activeNeurons);
  return { arm, task, action, rate, initial, final: model, curve, trajectory, metrics, ablations,
    budget: { ...plan, sameDataWork: count * plan.unitWork + plan.birthWork,
      totalWork: old.training.work + count * plan.unitWork + plan.birthWork, matched,
      diagnostics: { birthForward, ablationForward } } };
}

function context(seed) {
  const { stream, ledger } = streamsFor(seed);
  const heldOld = dataset(stream, 'held:old', 'A', C.heldSize);
  const dataHashes = { heldOld: digest(heldOld) };
  const taskInputs = (task, q) => {
    const held = dataset(stream, 'held:next', task, C.heldSize, q);
    const train = Array.from({ length: C.newWindows }, (_, i) => dataset(stream, `train:next:${i + 1}`, task, C.trainSize, q));
    const key = ['C', 'N'].includes(task) ? `${task}:${q}` : task;
    dataHashes[key] = { held: digest(held), train: train.map(digest) };
    return { heldOld, held, train };
  };
  return { stream, ledger, heldOld, dataHashes, taskInputs };
}

function develop(seed, { H, eta, q }) {
  const { stream, ledger, heldOld, dataHashes, taskInputs } = context(seed);
  const old = pretrain({ H, eta }, stream, heldOld);
  const wide = pretrain({ H: H + 1, eta }, stream, heldOld);
  const parent = parentUnit(old.final);
  const birthSeed = stream('birth:Z:1');
  const diagnostics = (purpose, size) => Object.fromEntries(['A', 'C'].map(task =>
    [task, dataset(stream, purpose, task, size, q)]));
  const birthData = diagnostics('diagnostic:birth', C.birthSize);
  const diagnosticData = diagnostics('diagnostic:ablation', C.diagnosticSize);
  dataHashes.birth = Object.fromEntries(Object.entries(birthData).map(([key, value]) => [key, digest(value)]));
  dataHashes.ablation = Object.fromEntries(Object.entries(diagnosticData).map(([key, value]) => [key, digest(value)]));
  const c = taskInputs('C', q);
  const branches = {};
  for (const task of TASKS) {
    const inputs = { ...(task === 'C' ? c : taskInputs(task, q)), heldC: c.held };
    branches[task] = Object.fromEntries((task === 'C' ? ARMS : SHORT_ARMS).map(arm => [arm, runBranch({
      old: ['F', 'FS'].includes(arm) ? wide : old, arm, task, H, eta, inputs, parent, birthSeed, birthData,
      diagnosticData: task === 'C' && DIAGNOSTIC_ARMS.includes(arm) ? diagnosticData : null,
    })]));
  }
  return { seed, settings: { H, eta, q }, old, wide, parent, child: H, branches, streams: ledger, dataHashes };
}

function calibrationA(seed) {
  const { stream, ledger, heldOld, dataHashes } = context(seed);
  return { seed, pretraining: grid().map(settings => pretrain(settings, stream, heldOld)),
    tasks: [], extraPretraining: [], streams: ledger, dataHashes };
}

function calibrationTasks(row, eligible) {
  const { seed } = row;
  const { stream, ledger, heldOld, dataHashes, taskInputs } = context(seed);
  const b = eligible.length ? taskInputs('B') : null;
  const inputsC = eligible.length ? C.qs.map(q => taskInputs('C', q)) : [];
  for (const index of eligible) {
    const old = row.pretraining[index];
    if (!old.stable) continue;
    old.final = clone(old.final);
    const { H, eta } = old;
    let wide = row.pretraining.find(candidate => candidate.H === H + 1 && candidate.eta === eta);
    if (!wide) {
      wide = pretrain({ H: H + 1, eta }, stream, heldOld);
      row.extraPretraining.push(wide);
    }
    wide.final = clone(wide.final);
    const run = (source, arm, task, inputs, heldC) => runBranch({ old: source, arm, task, H, eta,
      inputs: { ...inputs, heldC } });
    // Reuse the B model, with an extra budget endpoint score on each candidate C.
    // K uses the full stream under the common budget, so its final snapshot is that endpoint.
    const B = run(old, 'K', 'B', b, inputsC[0].held);
    B.budget.matched.CByQ = Object.fromEntries(C.qs.map((q, i) => [q, score(B.final, inputsC[i].held)]));
    row.tasks.push({ index, B, candidates: C.qs.map((q, i) => ({ q,
      K: run(old, 'K', 'C', inputsC[i], inputsC[i].held), F: run(wide, 'F', 'C', inputsC[i], inputsC[i].held),
    })) });
  }
  row.streams = { ...row.streams, ...ledger };
  assert.equal(new Set(Object.values(row.streams)).size, Object.keys(row.streams).length, 'random stream collision across calibration phases');
  Object.assign(row.dataHashes, dataHashes);
  return row;
}

module.exports = { VERSION, COUNTS, C, PRIMARY, SMOKE_SETTINGS, TASKS, ARMS, SHORT_ARMS, DIAGNOSTIC_ARMS,
  seeds, grid, digest, sum, mean, streamsFor, clue, separation, dataset, qualify, pretrain, parentUnit, exactCopy,
  predictionShift, diagnostic, budgetPlan, createBranch, runBranch, develop, calibrationA, calibrationTasks };
