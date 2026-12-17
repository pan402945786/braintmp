'use strict';

// Post-hoc evaluation only. No training or modifications to the archived models.
const assert = require('node:assert/strict');
const { dataset, digest, mean } = require('./route_differentiation_core');
const { streamBook } = require('./route_coexistence_core');
const { score, DifferentiationPredictor } = require('./route_differentiation_model');
const root = './runs/adaptive-growth/4f-v1-development/';
const rows = require(root + 'protocol.json').seedList.map(s => require(root + `seed-${s}.json`));
const blocks = { X: ['inputWeights'], R: ['recurrentWeights'], B: ['hiddenBias'], O: ['outputWeights', 'outputBias'] };
const keys = Object.keys(blocks);
const scores = [];

for (const row of rows) {
  const held = {};
  for (const task of ['A', 'B', 'C']) {
    held[task] = dataset(streamBook(row.seed).stream, 'held', task, 400, 0.6);
    assert.equal(digest(held[task]), row.dataHashes.held[task]);
  }
  for (const task of ['C', 'B']) for (const window of [121, 184]) {
    const arm = row.arms[`sequentialA${task}`];
    for (let mask = 0; mask < 16; mask++) {
      const model = Object.assign(Object.create(DifferentiationPredictor.prototype), arm.models[window]);
      const restored = keys.filter((_, bit) => mask & (1 << bit));
      for (const group of restored) for (const key of blocks[group]) model[key] = row.oldFinal[key];
      const A = score(model, held.A), next = score(model, held[task]);
      if (mask === 0 || mask === 15) {
        const expected = arm.scores.find(p => p.window === (mask === 0 ? window : 120));
        assert.deepEqual(A, expected.A);
        assert.deepEqual(next, expected.next);
      }
      scores.push({ seed: row.seed, stable: row.stable, task, window, restored: restored.join('') || 'none', A, next });
    }
  }
}

const summary = [];
for (const subset of ['all', 'stable']) {
  const population = scores.filter(p => subset === 'all' || p.stable);
  const byCondition = new Map();
  for (const p of population) {
    const key = `${p.task}/${p.window}/${p.restored}`;
    if (!byCondition.has(key)) byCondition.set(key, []);
    byCondition.get(key).push(p);
  }
  for (const [condition, items] of byCondition) {
    assert.equal(items.length, subset === 'all' ? 40 : 36);
    summary.push({ subset, condition, n: items.length,
      A: mean(items.map(p => p.A.accuracy)), next: mean(items.map(p => p.next.accuracy)),
      dual: items.filter(p => Math.min(p.A.accuracy, p.next.accuracy) >= 0.90).length });
  }
}
console.log(JSON.stringify({ blocks, summary, scores }));
