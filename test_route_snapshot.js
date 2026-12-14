'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const { trial, specialization } = require('./route_snapshot_experiment');
const { classify, checkAtProposal } = require('./review_plateau_veto');
const { RecurrentPredictor } = require('./ten_neuron_context_experiment');
const { episodes } = require('./route_residual_experiment');

test('veto errors use the actual proposal and include exact threshold as useful', () => {
  const rows = [[0.02, true], [0.01, true], [0.03, false], [-0.1, false], [0, false]]
    .map(([benefit, allow]) => ({ benefit, allow }));
  const result = classify(rows, 'allow', 0.02);
  assert.equal(result.usefulAllowed, 1);
  assert.equal(result.missedVeto, 1);
  assert.equal(result.correctVeto, 2);
  assert.equal(result.falseVeto, 1);
  assert(Math.abs(result.gainVsPlateau - 0.014) < 1e-10);
});

test('one proposal uses one fit and validation batch without modifying the model', () => {
  const model = new RecurrentPredictor(2, 17);
  const before = structuredClone(model);
  const score = checkAtProposal(model, episodes(80, 30, 'mixed'), episodes(81, 60, 'mixed'), 0.002);
  assert.equal(score.extraEpisodes, 90);
  assert(score.work > 0);
  assert.deepEqual(structuredClone(model), before);
});

test('route separation removes the shared time course and leaves model unchanged', () => {
  const model = new RecurrentPredictor(2, 19);
  const data = episodes(91, 10, 'structured');
  const before = structuredClone(model);
  const shared = data.map(ep => ({ ...ep, inputs: data[0].inputs }));
  assert(specialization(model, shared).every(u => u.separation < 1e-12));
  assert(specialization(model, data).some(u => u.separation > 1e-5));
  assert.deepEqual(structuredClone(model), before);
});

test('delayed birth and next snapshot use the same initialization and global endpoint', () => {
  const { records: [a, b] } = trial(17261, 'mixed', [8, 16]);
  assert.deepEqual(a.arms.Z.input, a.arms.T.input);
  assert.equal(a.arms.T.birthWindow, b.arms.Z.birthWindow);
  assert.equal(a.arms.T.loss180, b.arms.Z.loss180);
  assert.equal(a.arms.K.loss180, b.arms.K.loss180);
  assert.equal(a.arms.Z.extraEpisodes, 0);
  assert.equal(a.arms.R.extraEpisodes, 30);
  assert.equal(a.arms.K.work, a.arms['K-LR'].work);
  assert(a.arms.T.work < a.arms.Z.work);
  assert(a.arms.R.work > a.arms.Z.work);
  assert(Math.abs(a.arms.R.immediateGain - a.state.gain) < 1e-10);
  assert.equal(a.arms.Z.immediateGain, 0);
});
