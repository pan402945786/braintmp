'use strict';

const assert = require('node:assert/strict');
const test = require('node:test');
const { RecurrentPredictor } = require('./ten_neuron_context_experiment');
const { createDataset } = require('./route_growth_study');
const { fork, matchSolvedTrials } = require('./route_growth_trial');
const { birth, fitResidualUnit, residualSamples, scoreResidualUnit } = require('./residual_growth');
const { episodes } = require('./route_residual_experiment');
const { dynamicData } = require('./route_lifecycle_experiment');
const { TrialUnits } = require('./route_trial_units');

const training = createDataset(100, 30, 'standard');
const validation = createDataset(200, 60, 'standard');

function trainSmallModel() {
  const model = new RecurrentPredictor(3, 33);
  for (let round = 0; round < 5; round++) {
    for (const episode of training) model.trainEpisode(episode);
  }
  return model;
}

test('frozen residual score equals the widened model loss gain on a different batch', () => {
  const model = trainSmallModel();
  const { unit } = fitResidualUnit(model, residualSamples(model, training).samples);
  const observed = scoreResidualUnit(residualSamples(model, validation).samples, unit);
  const widened = fork(model);
  birth(widened, 'residual', 42, unit);
  const actual = model.evaluate(validation, false, true).delayedLoss - widened.evaluate(validation, false, true).delayedLoss;
  assert.ok(Math.abs(actual - observed.gain) < 1e-12);
  assert.equal(widened.activeNeurons, model.activeNeurons + 1);
});

test('label-independent shifts contribute zero signal against the permutation null', () => {
  const unit = { connections: [[0, 1]], bias: 0, center: 0, readout: [0.4, -0.4, 0] };
  const samples = [-1, 1].flatMap((value) => [0, 1, 2].map((target) =>
    ({ features: [value], probability: [0.2, 0.3, 0.5], target })));
  assert.ok(Math.abs(scoreResidualUnit(samples, unit).signal) < 1e-12);
});

test('zero birth preserves predictions and copy splits recurrent as well as readout weights', () => {
  const model = trainSmallModel();
  const zero = fork(model);
  const copy = fork(model);
  const newborn = model.activeNeurons;
  birth(zero, 'zero', 42);
  const { parent } = birth(copy, 'copy', 42);
  assert.deepEqual(zero.forward(validation[0]).probabilities, model.forward(validation[0]).probabilities);
  for (const [before, after] of [[model.recurrentWeights, copy.recurrentWeights], [model.outputWeights, copy.outputWeights]]) {
    for (let row = 0; row < before.length; row++) {
      assert.equal(after[row][parent], before[row][parent] / 2);
      assert.equal(after[row][newborn], after[row][parent]);
    }
  }
  assert.equal(copy.recurrentWeights[newborn][parent], copy.recurrentWeights[parent][parent]);
  assert.equal(copy.recurrentWeights[newborn][newborn], copy.recurrentWeights[parent][parent]);
});

test('structured, mixed and noise environments share cues but alter only their labels', () => {
  const clean = episodes(3145, 60, 'structured');
  const inputs = clean.map((episode) => episode.inputs);
  const labels = clean.flatMap((episode) => episode.targets);
  const mismatch = (data) => data.flatMap((episode) => episode.targets).filter((label, index) => label !== labels[index]).length;
  const mixed = episodes(3145, 60, 'mixed');
  const noise = episodes(3145, 60, 'noise');
  assert.deepEqual(mixed.map((episode) => episode.inputs), inputs);
  assert.deepEqual(noise.map((episode) => episode.inputs), inputs);
  assert.ok(mismatch(mixed) > 0 && mismatch(mixed) < mismatch(noise));
});

test('a fixed branch can supply a solved match at the treatment pre-birth width', () => {
  const solvedEpisodes = createDataset(100, 60, 'standard').map((episode) => ({ ...episode, targets: Array(12).fill(0) }));
  const windows = Array.from({ length: 24 }, () => solvedEpisodes);
  const matches = matchSolvedTrials(7, windows, solvedEpisodes, [{ epoch: 2, width: 2 }]);
  assert.equal(matches.length, 1);
  assert.equal(matches[0].treatmentEpoch, 2);
  assert.equal(matches[0].width, 2);
  assert.ok(matches[0].epoch >= 2);
  assert.equal(matches[0].source, 'parallel-fixed');
});

test('dormancy compacts dense training and restoring a saved unit recovers its predictions', () => {
  const model = trainSmallModel();
  const trials = new TrialUnits(model, 2);
  const { unit } = fitResidualUnit(model, residualSamples(model, training).samples);
  const first = trials.add(4, 71, unit);
  const second = trials.add(8, 72, unit);
  assert.equal(trials.add(12, 73, unit), null);
  for (const episode of training) model.trainEpisode(episode);
  const original = model.forward(validation[0]).probabilities;
  const masked = trials.without(first).forward(validation[0]).probabilities;
  trials.sleep(first);
  assert.equal(trials.model.activeNeurons, 4);
  assert.deepEqual(trials.model.forward(validation[0]).probabilities, masked);
  assert.ok(trials.archiveParameters() > 0);
  trials.wake(first, trials.restored(first));
  assert.deepEqual(trials.active, [0, 1, 2, second, first]);
  const recovered = trials.model.forward(validation[0]).probabilities;
  for (let time = 0; time < recovered.length; time++) {
    for (let label = 0; label < recovered[time].length; label++) {
      assert.ok(Math.abs(recovered[time][label] - original[time][label]) < 1e-12);
    }
  }
});

test('dynamic phases restore the same tasks and replace only the noise-phase labels', () => {
  const seed = 251;
  assert.deepEqual(dynamicData(seed, 'A', 60), dynamicData(seed, 'E', 60));
  assert.deepEqual(dynamicData(seed, 'C', 60), dynamicData(seed, 'F', 60));
  const complex = dynamicData(seed, 'C', 60);
  const noise = dynamicData(seed, 'D', 60);
  assert.deepEqual(noise.map(({ inputs }) => inputs), complex.map(({ inputs }) => inputs));
  assert.notDeepEqual(noise.map(({ targets }) => targets), complex.map(({ targets }) => targets));
});
