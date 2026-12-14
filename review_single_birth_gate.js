'use strict';

// Exploratory diagnostics on the frozen Dec 14 paired runs. No file writes.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const { createHash } = require('node:crypto');
const path = require('node:path');
const { RecurrentPredictor } = require('./ten_neuron_context_experiment');
const { seedFor, feedWindow, fork, mean } = require('./route_growth_trial');
const { episodes } = require('./route_residual_experiment');
const { birth, residualSamples, fitResidualUnit, scoreResidualUnit } = require('./residual_growth');

const dir = path.join(__dirname, 'runs/adaptive-growth/2026-12-14-single-birth-gate-followup');
const read = file => JSON.parse(fs.readFileSync(path.join(dir, file), 'utf8'));
const protocol = read('protocol.json');
const summary = read('summary.json');
const c = protocol.config;
for (const [file, digest] of Object.entries(protocol.sourceHashes)) {
  assert.equal(createHash('sha256').update(fs.readFileSync(path.join(__dirname, file))).digest('hex'), digest, file);
}
const rows = protocol.seedList.map(seed => {
  const row = read(`seed-${seed}.json`);
  assert.equal(row.seed, seed);
  return row;
});
assert.equal(rows.length, summary.n);

function replay(seed, environment, arms) {
  const data = (key, size = c.trainSize) => episodes(seedFor(seed, key), size, environment);
  const keep = new RecurrentPredictor(c.otherWidth, seedFor(seed, 'init'));
  const t = c.fixedBirth;
  for (let i = 1; i <= t; i++) feedWindow(keep, data(`train:${i}`), c.learningRate);
  const fit = residualSamples(keep, data(`fit:${t}`, c.fitSize));
  const { unit } = fitResidualUnit(keep, fit.samples);
  const validation = residualSamples(keep, data(`validation:${t}`, c.validationSize));
  const score = scoreResidualUnit(validation.samples, unit);
  const logged = arms.gate002Zero.probes.find(probe => probe.window === t);
  assert.equal(score.gain, logged.gain);
  assert.equal(score.signal, logged.signal);
  const zero = fork(keep);
  birth(zero, 'zero', seedFor(seed, `birth:${t}`));
  const test = data('test', c.evaluationSize);
  const scoreTest = model => model.evaluate(test, false, true).delayedLoss;
  const differences = [];
  let test32;
  for (let window = t + 1; window <= c.epochs; window++) {
    const batch = data(`train:${window}`);
    const delta = feedWindow(keep, batch, c.learningRate).delayedLoss - feedWindow(zero, batch, c.learningRate).delayedLoss;
    if (window <= t + 32) differences.push(delta);
    if (window === t + 32) test32 = scoreTest(keep) - scoreTest(zero);
  }
  assert.equal(scoreTest(keep), arms.keep.end.loss);
  assert.equal(scoreTest(zero), arms.fixedZero.end.loss);
  const gate = arms.gate002Zero;
  return { seed, window: gate.birth?.window ?? null, early32: mean(differences), late8: mean(differences.slice(-8)),
    test32, testFinal: arms.keep.end.loss - arms.fixedZero.end.loss,
    timingGain: arms.fixedZero.end.loss - gate.end.loss, saved: 1 - gate.end.work / arms.fixedZero.end.work };
}

function describe(group) {
  if (!group.length) return null;
  const stats = Object.fromEntries(['early32', 'late8', 'test32', 'testFinal', 'timingGain'].map(field => {
    const values = group.map(row => row[field]);
    return [field, { mean: mean(values), useful: values.filter(x => x >= c.minimumGain).length,
      wins: values.filter(x => x > 0).length }];
  }));
  return { n: group.length, ...stats, saved: mean(group.map(row => row.saved)) };
}

for (const env of ['structured', 'mixed']) {
  const pairs = rows.map(row => replay(row.seed, env, row.environments[env].arms));
  const total = describe(pairs);
  assert.equal(total.timingGain.mean, summary.environments[env].comparisons.gate002ZeroVsFixedZero.end.lossGain.mean);
  const groups = { total, at8: describe(pairs.filter(row => row.window === c.fixedBirth)),
    notAt8: describe(pairs.filter(row => row.window !== c.fixedBirth)),
    later: describe(pairs.filter(row => row.window > c.fixedBirth)), never: describe(pairs.filter(row => row.window === null)) };
  const leaveOneOut = pairs.map(row => mean(pairs.filter(other => other !== row).map(other => other.timingGain)));
  console.log(JSON.stringify({ env, groups, leaveOneOut: [Math.min(...leaveOneOut), Math.max(...leaveOneOut)], pairs }));
}
