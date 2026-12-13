'use strict';

const assert = require('node:assert/strict');
const test = require('node:test');
const { RecurrentPredictor, makeDataset } = require('./ten_neuron_context_experiment');
const { makeGrowthController } = require('./growth_controller');
const { SETTINGS, createDataset, datasets, episodeWork, train } = require('./route_growth_study');

const solved = { loss: 0.001, delayedLoss: 0.001, delayedAccuracy: 1 };
const plateau = { loss: 0.6, delayedLoss: 0.6, delayedAccuracy: 0.7 };

test('S and D suppress growth at target and restart after two bad windows', () => {
  for (const method of ['S', 'D']) {
    const controller = makeGrowthController(method, { epochs: 50 });
    for (let epoch = 1; epoch <= 12; epoch++) {
      const decision = controller(epoch, 2, solved);
      assert.equal(decision.grow, false);
      assert.equal(decision.paused, epoch >= 3);
    }
    assert.equal(controller(13, 2, plateau).paused, true);
    assert.deepEqual(controller(14, 2, plateau).events, ['restart']);
    for (let epoch = 15; epoch <= 21; epoch++) assert.equal(controller(epoch, 2, plateau).grow, false);
    assert.equal(controller(22, 2, plateau).grow, method === 'D');
  }
});

test('D respects cooldown, capacity, and the minimum remaining training time', () => {
  const controller = makeGrowthController('D', { epochs: 25 });
  for (let epoch = 1; epoch <= 7; epoch++) assert.equal(controller(epoch, 2, plateau).grow, false);
  assert.equal(controller(8, 2, plateau).grow, true);
  for (let epoch = 9; epoch < 16; epoch++) assert.equal(controller(epoch, 3, plateau).grow, false);
  assert.deepEqual(controller(16, 10, plateau).events, ['capacity']);
  assert.deepEqual(controller(19, 3, plateau).events, ['insufficient-time']);
});

test('instrumented training uses the same predictions and weight update as historical training', () => {
  const [episode] = makeDataset(7, 1);
  const original = new RecurrentPredictor(5, 7);
  const instrumented = new RecurrentPredictor(5, 7);
  const expected = original.evaluate([episode], false, true);
  const metrics = { delayedLoss: 0, delayedCorrect: 0 };
  assert.equal(instrumented.trainEpisode(episode, 0.015, metrics, true), original.trainEpisode(episode));
  assert.deepEqual(instrumented, original);
  assert.ok(Math.abs(metrics.delayedLoss / 11 - expected.delayedLoss) < 1e-12);
  assert.equal(metrics.delayedCorrect / 11, expected.delayedAccuracy);
  assert.ok(metrics.gradientNorm > 0);
});

test('held-out labels cannot affect growth or budget-matched model state', () => {
  const data = datasets(81, 'standard', 20);
  const protocol = { seed: 81, method: 'D', settings: { ...SETTINGS, epochs: 24 }, budget: episodeWork(2, true) * 61 };
  const first = train({ ...protocol, data });
  const evaluation = data.evaluation.map((entry) => ({ ...entry, targets: entry.targets.map((label) => (label + 1) % 3) }));
  const second = train({ ...protocol, data: { ...data, evaluation } });
  assert.deepEqual(first.structure, second.structure);
  assert.equal(first.work, second.work);
  assert.equal(first.serializedModelBytes, second.serializedModelBytes);
  assert.equal(first.matched.episodes, 60); // The first controller update also consumes work.
  assert.ok(first.matched.work <= protocol.budget);
  assert.notEqual(first.evaluation.delayedLoss, second.evaluation.delayedLoss);
});

test('noise stream consumes fresh labels exactly once per training episode', () => {
  const data = datasets(4, 'noise', 20);
  data.train = createDataset(17, 180, 'noise');
  assert.equal(train({ seed: 4, method: 'fixed', freshEpisodes: true, data,
    settings: { ...SETTINGS, epochs: 3 } }).episodes, 180);
});
