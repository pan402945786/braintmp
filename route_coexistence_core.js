'use strict';

const assert = require('node:assert/strict');
const { C, clue, dataset, digest, mean, qualify } = require('./route_differentiation_core');
const { DifferentiationPredictor, clone, score } = require('./route_differentiation_model');
const { episodeWork } = require('./route_growth_study');
const { seedFor, feedWindow } = require('./route_growth_trial');
const { RNG } = require('./ten_neuron_context_experiment');

const VERSION = '4F:v1';
const settings = {
  H: 4, eta: 0.015, q: 0.60, noise: 0.04, trainSize: 60, oldWindows: 120, newWindows: 64,
  totalWindows: 184, oldEpisodes: 7200, newEpisodes: 3840, updates: 11040, ticks: 12,
  jointBlocks: 8, jointBlockWindows: 23, jointWindowCounts: [[13, 40], [10, 38]],
  seedCount: 40, qualificationWindows: [112, 116, 120], qualificationSize: 200,
  qualificationAccuracy: 0.98, qualificationLoss: 0.08, plateauCenter: 17 / 22, plateauTolerance: 0.005,
  heldSize: 400, diagnosticPairs: 200, dualAccuracy: 0.90,
  evalWindows: [0, 120, 121, 124, 128, 136, 152, 168, 176, 180, 184],
  diagnosticWindows: [0, 120, 121, 124, 128, 136, 152, 168, 184],
  stabilityWindows: [176, 180, 184], speedWindows: 32,
  stableRequired: 36, jointRequired: 32, minNetPairs: 8, intervalLowerStrict: 0,
  bootstrap: { seed: 46017, resamples: 10000, indices: [249, 9749] },
  growth: false, taskHead: false, freezes: false, additionalMemory: false,
};
const groups = { jointAC: 'C', sequentialAC: 'C', jointAB: 'B', sequentialAB: 'B' };
const sequence = length => Array.from({ length }, (_, i) => i);

function shuffle(values, rng) {
  for (let i = values.length - 1; i > 0; i--) {
    const j = rng.int(0, i);
    [values[i], values[j]] = [values[j], values[i]];
  }
  return values;
}

function streamBook(seed) {
  const ledger = {};
  const used = new Set([seed]);
  function stream(key) {
    if (!Object.hasOwn(ledger, key)) {
      const value = seedFor(seed, `${VERSION}:${key}`);
      assert(!used.has(value), `stream collision at ${seed}/${key}`);
      ledger[key] = value;
      used.add(value);
    }
    return ledger[key];
  }
  return { ledger, stream };
}

function jointPlan(stream) {
  const windows = [];
  const quotaRng = new RNG(stream('joint:window-counts'));
  const slotRng = new RNG(stream('joint:slots'));
  for (let block = 0; block < settings.jointBlocks; block++) {
    const quotas = settings.jointWindowCounts.flatMap(([count, old]) => Array(count).fill(old));
    assert.equal(quotas.length, settings.jointBlockWindows);
    assert.equal(quotas.reduce((total, old) => total + old, 0), 900);
    for (const old of shuffle(quotas, quotaRng)) {
      windows.push(shuffle(Array.from({ length: settings.trainSize }, (_, i) => i < old ? 'A' : 'next'), slotRng));
    }
  }
  return windows;
}

function episodes(stream, purpose, task, size) {
  return dataset(stream, purpose, task, size, settings.q);
}

function assertCuePair(a, b, route, taskA, taskB) {
  assert.deepEqual(a.inputs.slice(1), b.inputs.slice(1));
  const from = clue(route, taskA, settings.q);
  const to = clue(route, taskB, settings.q);
  assert(a.inputs[0].every((value, k) => Math.abs((b.inputs[0][k] - value) - (to[k] - from[k])) < 1e-12));
}

function assertPairedNewData(B, C) {
  assert.equal(B.length, C.length);
  for (const [i, b] of B.entries()) {
    const route = Number(b.inputs[0][3] > b.inputs[0][2]);
    assert(b.inputs[0][route + 2] > 0.9);
    assert.deepEqual(b.targets, C[i].targets);
    assertCuePair(b, C[i], route, 'B', 'C');
  }
}

function diagnosticSet(stream, split) {
  const purpose = `diagnostic:${split}`;
  // All three tasks deliberately use the same route and noise draws within this split.
  const pairedStream = key => stream(key.replace(/:A:(order|noise)$/, ':BCN:$1'));
  const [A, B, C] = ['A', 'B', 'C'].map(task => episodes(pairedStream, purpose, task, settings.diagnosticPairs));
  const data = A.map((a, i) => {
    const b = B[i];
    const c = C[i];
    const route = Number(a.inputs[0][1] > a.inputs[0][0]);
    assert(a.inputs[0][route] > 0.9);
    for (const [task, item] of [['B', b], ['C', c]]) {
      assertCuePair(a, item, route, 'A', task);
      assert(a.targets.slice(1).every((target, t) => target !== item.targets[t + 1]));
    }
    assert.deepEqual(b.targets, c.targets);
    return { route, A: a, B: b, C: c };
  });
  assert.equal(data.filter(row => row.route === 0).length, settings.diagnosticPairs / 2);
  return data;
}

function diagnosticsData(stream) {
  const fit = diagnosticSet(stream, 'fit');
  const test = diagnosticSet(stream, 'test');
  const rng = new RNG(stream('diagnostic:shuffled-fit-labels'));
  const labelsByRoute = [0, 1].map(() => shuffle(Array.from({ length: settings.diagnosticPairs }, (_, i) => i % 2), rng));
  const progress = [0, 0];
  const shuffledLabels = fit.map(({ route }) => {
    const start = progress[route];
    progress[route] += 2;
    return labelsByRoute[route].slice(start, start + 2);
  });
  assert(progress.every(count => count === settings.diagnosticPairs));
  return { fit, test, shuffledLabels };
}

const argmax = probabilities => probabilities.indexOf(Math.max(...probabilities));
function tracePairs(model, data, task) {
  return data.map(({ route, A, [task]: next }) => ({ route, sides: [A, next].map(episode => {
    // The inherited forward pass has the same arithmetic as predict and exposes hidden states.
    const { hidden, probabilities } = model.forward(episode);
    assert(hidden.every(row => row.every(Number.isFinite)) && probabilities.every(row => row.every(Number.isFinite)),
      'non-finite diagnostic forward pass');
    return { hidden, predictions: probabilities.map(argmax), targets: episode.targets };
  }) }));
}

const squaredDistance = (a, b) => a.reduce((sum, x, i) => sum + (x - b[i]) ** 2, 0);
function centersAt(fit, tick, shuffledLabels = null) {
  const centers = [0, 1].map(() => [0, 1].map(() => ({ count: 0, state: Array(settings.H).fill(0) })));
  for (const [i, { route, sides }] of fit.entries()) {
    for (const [side, observation] of sides.entries()) {
      const label = shuffledLabels ? shuffledLabels[i][side] : side;
      const center = centers[route][label];
      center.count++;
      observation.hidden[tick].forEach((value, unit) => { center.state[unit] += value; });
    }
  }
  return centers.map(pair => pair.map(center => {
    assert.equal(center.count, fit.length / 2);
    return center.state.map(value => value / center.count);
  }));
}

function scoreProbe(state, centers, label) {
  const same = squaredDistance(state, centers[label]);
  const other = squaredDistance(state, centers[1 - label]);
  return same === other ? 0.5 : Number(same < other);
}

function diagnose(model, { fit, test, shuffledLabels }, task) {
  const fitTrace = tracePairs(model, fit, task);
  const testTrace = tracePairs(model, test, task);
  const byRoute = [0, 1].map(route => testTrace.filter(row => row.route === route));
  return sequence(settings.ticks).map(tick => {
    const centers = centersAt(fitTrace, tick);
    const shuffled = centersAt(fitTrace, tick, shuffledLabels);
    let probe = 0, shuffledProbe = 0, across = 0, withinA = 0, withinNext = 0;
    let samePrediction = 0, bothCorrect = 0, oldPredictsNew = 0;
    for (const [route, rows] of byRoute.entries()) {
      for (const [i, { sides: [a, next] }] of rows.entries()) {
        const aState = a.hidden[tick], nextState = next.hidden[tick];
        const neighbor = rows[(i + 1) % rows.length].sides;
        probe += scoreProbe(aState, centers[route], 0) + scoreProbe(nextState, centers[route], 1);
        shuffledProbe += scoreProbe(aState, shuffled[route], 0) + scoreProbe(nextState, shuffled[route], 1);
        across += Math.sqrt(squaredDistance(aState, nextState));
        withinA += Math.sqrt(squaredDistance(aState, neighbor[0].hidden[tick]));
        withinNext += Math.sqrt(squaredDistance(nextState, neighbor[1].hidden[tick]));
        samePrediction += Number(a.predictions[tick] === next.predictions[tick]);
        bothCorrect += Number(a.predictions[tick] === a.targets[tick] && next.predictions[tick] === next.targets[tick]);
        oldPredictsNew += Number(a.predictions[tick] === next.targets[tick]);
      }
    }
    const n = testTrace.length;
    return { tick, probe: probe / (2 * n), shuffledProbe: shuffledProbe / (2 * n), acrossDistance: across / n,
      withinADistance: withinA / n, withinNextDistance: withinNext / n, samePrediction: samePrediction / n,
      bothCorrect: bothCorrect / n, oldPredictsNew: oldPredictsNew / n };
  });
}

function record(model, point, window, held, diagnostic, task) {
  if (settings.evalWindows.includes(window)) {
    const A = score(model, held.A), next = score(model, held[task]);
    point.scores.push({ window, A, next, minAccuracy: Math.min(A.accuracy, next.accuracy) });
    point.models[window] = structuredClone(model);
  }
  if (settings.diagnosticWindows.includes(window)) point.diagnostics.push({ window, ticks: diagnose(model, diagnostic, task) });
}

function runSeed(seed) {
  assert.equal(settings.noise, C.noise);
  const { ledger, stream } = streamBook(seed);
  const initial = new DifferentiationPredictor(settings.H, stream('initialization'));
  const training = Object.fromEntries(['A', 'B', 'C'].map(task => {
    const isOld = task === 'A';
    return [task, sequence(isOld ? settings.oldWindows : settings.newWindows).map(i =>
      episodes(stream, `train:${isOld ? 'old' : 'next'}:${i + 1}`, task, settings.trainSize))];
  }));
  const held = Object.fromEntries(['A', 'B', 'C'].map(task => [task, episodes(stream, 'held', task, settings.heldSize)]));
  training.B.forEach((data, i) => assertPairedNewData(data, training.C[i]));
  assertPairedNewData(held.B, held.C);
  const qualificationData = Object.fromEntries(settings.qualificationWindows.map(window =>
    [window, episodes(stream, `qualification:${window}`, 'A', settings.qualificationSize)]));
  const diagnostic = diagnosticsData(stream);
  const plan = jointPlan(stream);
  const row = { seed, streams: ledger, initial: structuredClone(initial), jointPlan: plan.map(slots => slots.map(slot => slot === 'A' ? 'A' : 'N').join('')), qualification: [], oldCurve: [], arms: {}, dataHashes: {
      training: Object.fromEntries(Object.entries(training).map(([task, windows]) => [task, windows.map(digest)])),
      held: Object.fromEntries(Object.entries(held).map(([task, data]) => [task, digest(data)])),
      diagnostic: Object.fromEntries(Object.entries(diagnostic).map(([part, data]) => [part, digest(data)])),
    } };
  const old = clone(initial);
  training.A.forEach((data, i) => {
    const window = i + 1;
    row.oldCurve.push({ window, ...feedWindow(old, data, settings.eta) });
    if (Object.hasOwn(qualificationData, window)) {
      const check = qualificationData[window];
      row.qualification.push({ window, ...score(old, check), dataHash: digest(check) });
    }
  });
  row.stable = qualify(row.qualification);
  row.plateau = row.qualification.every(({ accuracy }) => Math.abs(accuracy - settings.plateauCenter) <= settings.plateauTolerance);
  row.oldFinal = structuredClone(old);

  for (const [name, task] of Object.entries(groups)) {
    const joint = name.startsWith('joint');
    const arm = { task, joint, scores: [], diagnostics: [], models: {}, curve: [] };
    const model = clone(initial);
    const flat = [training.A.flat(), training[task].flat()];
    const consumed = [[], []];
    const counts = [0, 0];
    let updates = 0;
    record(model, arm, 0, held, diagnostic, task);
    for (let window = 1; window <= settings.totalWindows; window++) {
      let slots;
      if (joint) slots = plan[window - 1];
      else slots = Array(settings.trainSize).fill(window <= settings.oldWindows ? 'A' : 'next');
      const data = slots.map(slot => {
        const side = slot === 'A' ? 0 : 1;
        const example = flat[side][counts[side]++];
        assert(example, `training list exhausted at ${name}/${window}`);
        consumed[side].push(example);
        return example;
      });
      updates += data.length;
      if (joint || window > settings.oldWindows) {
        arm.curve.push({ window, dataHash: digest(data), ...feedWindow(model, data, settings.eta) });
      } else {
        assert.equal(digest(data), row.dataHashes.training.A[window - 1]);
        arm.curve.push({ ...row.oldCurve[window - 1], dataHash: row.dataHashes.training.A[window - 1] });
        if (window === settings.oldWindows) Object.assign(model, structuredClone(old));
      }
      assert.equal(model.activeNeurons, settings.H);
      record(model, arm, window, held, diagnostic, task);
    }
    assert.deepEqual(counts, [settings.oldEpisodes, settings.newEpisodes]);
    assert.equal(updates, settings.updates);
    consumed.forEach((data, side) => assert(data.every((item, i) => item === flat[side][i])));
    arm.budget = { A: counts[0], next: counts[1], updates, work: updates * episodeWork(settings.H, true),
      episodeHashes: { A: digest(consumed[0]), next: digest(consumed[1]) } };
    if (!joint) {
      const baseline = arm.scores.find(p => p.window === settings.oldWindows).A.loss;
      const final = arm.scores.at(-1);
      arm.FUE = { F: final.A.loss - baseline, U: mean(arm.curve.slice(settings.oldWindows,
        settings.oldWindows + settings.speedWindows).map(p => p.delayedLoss)), E: final.next.loss };
    }
    row.arms[name] = arm;
  }
  return row;
}

module.exports = { VERSION, settings, groups, sequence, streamBook, jointPlan, diagnosticsData, tracePairs, runSeed };
