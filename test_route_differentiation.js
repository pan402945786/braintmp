'use strict';

const assert = require('node:assert/strict');
const test = require('node:test');
const { RecurrentPredictor, RNG, makeEpisode } = require('./ten_neuron_context_experiment');
const { feedWindow } = require('./route_growth_trial');
const { episodeWork, parameterCount } = require('./route_growth_study');
const { C, grid, seeds, streamsFor, clue, separation, dataset, qualify, pretrain, parentUnit, exactCopy,
  predictionShift, diagnostic, budgetPlan, runBranch } = require('./route_differentiation_core');
const { DifferentiationPredictor, clone, configureRates, score } = require('./route_differentiation_model');
const { paired, taskGate, calibrationSummary } = require('./route_differentiation_analysis');
const { seedAudit } = require('./route_differentiation_experiment');

const modelWeights = m => JSON.parse(JSON.stringify(m));
const flat = m => [...m.hiddenBias, ...m.outputBias, ...m.inputWeights.flat(), ...m.recurrentWeights.flat(), ...m.outputWeights.flat()];
const close = (a, b, tol = 1e-13) => assert(Math.abs(a - b) <= tol, `${a} differs from ${b}`);

function tinyCase() {
  const model = new DifferentiationPredictor(3, 42);
  const { stream } = streamsFor(195);
  const data = task => dataset(stream, 'test', task, 20, 0.6);
  return { model, data };
}

test('same eta exactly matches reference predictions, full BPTT, observations and every weight', () => {
  for (const width of [3, 4, 5, 6, 7]) {
    const ref = new RecurrentPredictor(width, 811);
    const fast = new DifferentiationPredictor(width, 811);
    const stream = new RNG(981);
    for (let i = 0; i < 27; i++) {
      const episode = makeEpisode(stream, i % 5);
      assert.deepEqual(ref.forward(episode).probabilities, fast.predict(episode.inputs).map(row => Array.from(row)));
      const a = { delayedLoss: 0, delayedCorrect: 0 };
      const b = { ...a };
      const eta = i % 2 ? 0.015 : 0.0075;
      configureRates(fast, eta, 1, null);
      assert.equal(ref.trainEpisode(episode, eta, a), fast.trainEpisode(episode, eta, b));
      assert.deepEqual(a, b);
      assert.deepEqual(modelWeights(ref), modelWeights(fast));
    }
  }
});

test('grouped single step and cloned updater apply the old/new rates on every parameter', () => {
  const { model, data } = tinyCase();
  const c = 3;
  const base = exactCopy(model, 1);
  const eta = 0.015;
  const uniform = clone(base);
  configureRates(base, eta, 0.25, c);
  const grouped = clone(base);
  const episode = data('C')[0];
  uniform.trainEpisode(episode, eta);
  grouped.trainEpisode(episode, eta);
  const check = (a, b, g, full, nonzero = false) => {
    if (nonzero) assert.notEqual(a, b);
    close(g, a + (b - a) * (full ? 1 : 0.25));
  };
  for (let i = 0; i <= c; i++) {
    check(base.hiddenBias[i], uniform.hiddenBias[i], grouped.hiddenBias[i], i === c);
    base.inputWeights[i].forEach((a, j) => check(a, uniform.inputWeights[i][j], grouped.inputWeights[i][j], i === c));
    base.recurrentWeights[i].forEach((a, j) => check(a, uniform.recurrentWeights[i][j], grouped.recurrentWeights[i][j],
      i === c || j === c, true));
  }
  for (let k = 0; k < 3; k++) {
    check(base.outputBias[k], uniform.outputBias[k], grouped.outputBias[k], false);
    base.outputWeights[k].forEach((a, j) => check(a, uniform.outputWeights[k][j], grouped.outputWeights[k][j], j === c));
  }
});

test('exact copy splits the parent self-loop and can differentiate after one episode', () => {
  const { model, data } = tinyCase();
  model.recurrentWeights[1][1] = 0.52;
  const before = modelWeights(model);
  const p = 1;
  const c = 3;
  const copy = exactCopy(model, p);
  for (const i of [p, c]) {
    assert.equal(copy.recurrentWeights[i][p], 0.75 * model.recurrentWeights[p][p]);
    assert.equal(copy.recurrentWeights[i][c], 0.25 * model.recurrentWeights[p][p]);
  }
  assert.deepEqual(copy.inputWeights[p], copy.inputWeights[c]);
  assert.deepEqual(modelWeights(model), before);
  for (const task of ['A', 'C']) assert(predictionShift(model, copy, data(task)) <= 1e-10);
  // Even the uniform rate arm may diverge because the outgoing shares are unequal.
  copy.trainEpisode(data('C')[0], 0.015);
  assert.notDeepEqual(copy.inputWeights[p], copy.inputWeights[c]);
  for (const row of model.outputWeights) row.fill(0.25);
  assert.equal(parentUnit(model), 0);
});

test('B, C and N pair episode order and noise while N changes only labels', () => {
  const { model, data } = tinyCase();
  const [B, mixed, N] = ['B', 'C', 'N'].map(data);
  assert.equal(B.filter(e => e.inputs[0][2] > 0.5).length, B.length / 2);
  assert.deepEqual(B.map(e => e.targets), mixed.map(e => e.targets));
  assert.notDeepEqual(N.map(e => e.targets), mixed.map(e => e.targets));
  assert.deepEqual(mixed.map(e => e.inputs), N.map(e => e.inputs));
  for (let index = 0; index < B.length; index++) {
    assert.deepEqual(Object.keys(B[index]), ['inputs', 'targets']);
    assert.deepEqual(B[index].inputs.slice(1), mixed[index].inputs.slice(1));
    const i = Number(B[index].inputs[0][3] > 0.5);
    for (let k = 0; k < 5; k++) close(B[index].inputs[0][k] - clue(i, 'B')[k], mixed[index].inputs[0][k] - clue(i, 'C', 0.6)[k]);
  }
  assert(C.qs.every(q => separation(q).margin > 0));
  assert.equal(model.activeNeurons, 3);
});

test('A qualification uses three independent A data sets and ignores held-out labels', () => {
  const seed = 4881;
  const { stream } = streamsFor(seed);
  const held = dataset(stream, 'held:old', 'A', C.heldSize);
  const relabeled = held.map(e => ({ ...e, targets: e.targets.map(t => (t + 1) % 3) }));
  const settings = { H: 3, eta: 0.0075 };
  const a = pretrain(settings, stream, held);
  const b = pretrain(settings, streamsFor(seed).stream, relabeled);
  assert.deepEqual(a.final, b.final);
  assert.deepEqual(a.curve, b.curve);
  assert.deepEqual(a.qualification, b.qualification);
  assert.notDeepEqual(a.heldOld, b.heldOld);
  assert.equal(a.stable, b.stable);
  assert.equal(new Set(a.qualification.map(p => p.dataHash)).size, 3);
  assert.equal(a.curve.length, 120);
  const pass = C.qualificationWindows.map(window => ({ window, loss: 0.08, accuracy: 0.98 }));
  assert(qualify(pass));
  assert(!qualify(pass.with(1, { ...pass[1], accuracy: 0.97999 })));
  assert(!qualify(pass.with(2, { ...pass[2], loss: 0.08001 })));
});

test('matched budget captures exact last whole episode and scoring cannot affect training', () => {
  const { model, data } = tinyCase();
  const { stream } = streamsFor(20426);
  const time = ['A', 'C'];
  const probe = Object.fromEntries(time.map(task => [task, data(task)]));
  const mutate = list => list.map(e => ({ ...e, targets: e.targets.map(t => (t + 1) % 3) }));
  const H = 3;
  const eta = 0.0075;
  const q = 0.6;
  const train = Array.from({ length: C.newWindows }, (_, i) => dataset(stream, `train:${i}`, 'C', C.trainSize, q));
  const old = { final: model, heldOld: score(model, probe.A), training: { work: 123 } };
  const inputs = { heldOld: probe.A, held: probe.C, heldC: probe.C, train };
  const options = { old, H, eta, arm: 'CD', task: 'C', inputs, parent: parentUnit(model), birthData: probe };
  const branch = runBranch(options);
  const altered = runBranch({ ...options, inputs: { ...inputs, heldOld: mutate(probe.A), held: mutate(probe.C) } });
  assert.deepEqual(altered.final, branch.final);
  assert.deepEqual(altered.curve, branch.curve);
  assert.notDeepEqual(altered.trajectory, branch.trajectory);
  const limit = 3840 * episodeWork(H, true);
  const overhead = parameterCount(H + 1) + 6 * H + 2 * (H + 1 + 3);
  const widthWork = episodeWork(H + 1, true);
  const n = Math.floor((limit - overhead) / widthWork);
  assert.notEqual(n % C.trainSize, 0);
  const manual = clone(branch.initial);
  feedWindow(manual, train.flat().slice(0, n), eta);
  assert.equal(branch.budget.matched.count, n);
  assert.equal(branch.budget.matched.work, overhead + n * widthWork);
  assert.deepEqual(branch.budget.matched.old, score(manual, probe.A));
  assert.deepEqual(branch.budget.matched.C, score(manual, probe.C));
  assert.equal(branch.budget.totalWork, 123 + overhead + 3840 * widthWork);
  assert.equal(budgetPlan(H, H, 'none').count, 3840);
});

test('source-column and readout ablations restore predictions and all original weights', () => {
  const { model, data } = tinyCase();
  const before = flat(model);
  const episodes = { A: data('A'), C: data('C') };
  const result = diagnostic(model, episodes);
  const manual = clone(model);
  [...manual.recurrentWeights, ...manual.outputWeights].forEach(row => { row[0] = 0; });
  assert.equal(result.A.D[0], score(manual, episodes.A).loss - score(model, episodes.A).loss);
  assert.deepEqual(flat(model), before);
  assert.deepEqual(result, diagnostic(model, episodes));
});

test('calibration and paired statistics can be independently reconstructed from seed rows', () => {
  const values = [-0.1, 0.06, 0.06, 0.16];
  const rng = new RNG(44017);
  const samples = [];
  for (let i = 0; i < 10000; i++) {
    const draws = Array.from({ length: 4 }, () => values[Math.floor(rng.next() * 4)]);
    samples.push(draws.reduce((a, b) => a + b) / 4);
  }
  samples.sort((a, b) => a - b);
  assert.deepEqual(paired(values), { n: 4, mean: 0.045, median: 0.06,
    interval: [samples[249], samples[9749]], positive: 3, negative: 1, equal: 0 });
  const rawBranch = (F, accuracy) => ({ metrics: { F, accuracy },
    trajectory: C.checkpoints.map(window => ({ window, old: { loss: F, accuracy }, next: { loss: 0.17, accuracy } })) });
  const rows = Array.from({ length: 20 }, (_, i) => ({ seed: i,
    pretraining: grid().map((_, j) => ({ stable: j !== 0 || i < 17,
      qualification: C.qualificationWindows.map(window => ({ window, accuracy: 1, loss: 0.05 })) })),
    tasks: grid().map((_, index) => ({ index, B: rawBranch(0.05, 0.92), candidates: C.qs.map((q, j) => ({ q,
      K: rawBranch(j === 0 ? 0.06 : 0.09, 0.85), F: rawBranch(0.13, 0.96) })) })) }));
  const summary = calibrationSummary(rows);
  assert.deepEqual(summary.selected, { H: 3, eta: 0.015, q: 0.75 });
  assert.equal(summary.settings[0].eligible, false);
  assert.equal(summary.settings[1].candidates[0].passed, false);
  const gate = taskGate(rows.map(r => ({ B: r.tasks[1].B, ...r.tasks[1].candidates[1] })));
  assert(gate.passes);
  close(gate.means.F_C_minus_B, 0.04);
});

test('declared stage seeds and recorded historical runs have no collisions', () => {
  const all = ['smoke', 'calibration'].flatMap(seeds);
  assert.equal(new Set(all).size, 23);
  assert.equal(seedAudit('calibration').plannedCount, 23);
});
