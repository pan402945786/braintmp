'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const { config, budget, observeShift, shiftStream, runShift } = require('./route_adaptation_experiment');
const { RecurrentPredictor } = require('./ten_neuron_context_experiment');
const { seedFor, feedWindow } = require('./route_growth_trial');
const { episodeWork, parameterCount } = require('./route_growth_study');
const { birth } = require('./residual_growth');

test('shift controls share the entire pre-switch stream and the noise arm changes only the old labels', () => {
  const main = shiftStream(4815, 'new-routes');
  const noise = shiftStream(4815, 'noise');
  const stable = shiftStream(4815, 'stable');
  const n = main.switchWindow;
  assert.equal(noise.switchWindow, n);
  assert.equal(stable.switchWindow, n);
  assert.deepEqual(main.train.slice(0, n), stable.train.slice(0, n));
  assert.deepEqual(noise.train.slice(0, n), stable.train.slice(0, n));
  assert.deepEqual(noise.train[n].map(e => e.inputs), stable.train[n].map(e => e.inputs));
  assert.notDeepEqual(noise.train[n].map(e => e.targets), stable.train[n].map(e => e.targets));
  assert.equal(new Set(main.train[n].map(e => e.context)).size, 5);
  assert.equal(new Set(stable.train[n].map(e => e.context)).size, 2);
});

test('shift observer requires repeated evidence and rejects chance-level accuracy', () => {
  const healthy = { delayedLoss: 0.45, delayedAccuracy: 0.8 };
  const signal = { delayedLoss: 0.65, delayedAccuracy: 0.62 };
  const chance = { delayedLoss: 1.1, delayedAccuracy: 1 / 3 };
  const history = Array(config.firstCheck - 2).fill(healthy);
  assert.equal(observeShift([...history, healthy, signal]), false);
  assert.equal(observeShift([...history, chance, chance]), false);
  assert.equal(observeShift([...history, signal, signal]), true);
});

test('scheduled growth records exactly the affordable training prefix without changing equal-data training', () => {
  const seed = 2574;
  const stream = shiftStream(seed, 'new-routes');
  const scheduledWindow = 8;
  const run = runShift(seed, stream, { grow: true, scheduledWindow });
  const prefix = scheduledWindow * config.batch;
  const beforeBirth = prefix * episodeWork(2, true) + parameterCount(3);
  const matched = prefix + Math.floor((budget - beforeBirth) / episodeWork(3, true));
  assert.equal(run.matchedBudget.exposure, matched);
  assert.equal(run.matchedBudget.work, beforeBirth + (matched - prefix) * episodeWork(3, true));
  const flat = stream.train.flat();
  const model = new RecurrentPredictor(2, seedFor(seed, 'shift:init'));
  feedWindow(model, flat.slice(0, prefix), config.rate);
  birth(model, 'zero', seedFor(seed, 'shift:birth:1'));
  feedWindow(model, flat.slice(prefix, matched), config.rate);
  assert.equal(run.matchedBudget.postLoss, model.evaluate(stream.holdout, false, true).delayedLoss);
  feedWindow(model, flat.slice(matched), config.rate);
  assert.equal(run.full.postLoss, model.evaluate(stream.holdout, false, true).delayedLoss);
});
