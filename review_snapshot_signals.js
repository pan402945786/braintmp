'use strict';

const fs = require('node:fs');
const path = require('node:path');
const assert = require('node:assert/strict');
const { createHash } = require('node:crypto');
const { mean } = require('./route_growth_trial');
const { summarize } = require('./route_snapshot_experiment');

const dir = path.resolve(process.argv[2] ?? path.join(__dirname, 'runs/adaptive-growth/2026-12-14-3a-snapshot-development'));
const read = name => JSON.parse(fs.readFileSync(path.join(dir, name), 'utf8'));
const { config: c, seedList, sourceHashes } = read('protocol.json');
for (const [file, hash] of Object.entries(sourceHashes)) {
  assert.equal(createHash('sha256').update(fs.readFileSync(path.join(__dirname, file))).digest('hex'), hash, file);
}
const rows = seedList.map(seed => read(`seed-${seed}.json`));
assert.deepEqual(summarize(rows), read('summary.json'));

// Compare different seeds at the SAME decision window, not different ages of one model.
function concordance(points, feature, target) {
  let agreement = 0;
  let n = 0;
  for (let i = 0; i < points.length; i++) {
    for (let j = 0; j < i; j++) {
      const dy = target(points[i].arms) - target(points[j].arms);
      if (dy === 0) continue;
      const dx = feature(points[i].state) - feature(points[j].state);
      agreement += dx === 0 ? 0.5 : Number(dx * dy > 0);
      n++;
    }
  }
  return n ? agreement / n : null;
}

const features = { probeScore: s => s.probeScore, loss: s => s.loss, progress: s => s.progress,
  saturation: s => s.saturation, separation: s => mean(s.units.map(u => u.separation)) };
const targets = { grow: a => a.K.loss180 - a.Z.loss180, now: a => a.T.loss180 - a.Z.loss180,
  vsLowerRate: a => a['K-LR'].loss180 - a.Z.loss180 };
const result = {};
for (const env of c.environments) {
  const records = rows.flatMap(row => row[env].records);
  const ranks = {};
  for (const [outcome, target] of Object.entries(targets)) {
    ranks[outcome] = {};
    for (const [name, feature] of Object.entries(features)) {
      const at = c.snapshots.map(t => concordance(records.filter(r => r.t === t), feature, target));
      ranks[outcome][name] = { mean: mean(at), at };
    }
  }
  const arms = {};
  for (const arm of ['Z', 'R', 'T']) {
    const useful = (row, key) => row.arms.K[key] - row.arms[arm][key] >= c.cutoff;
    const strong = records.filter(row => useful(row, 'loss180'));
    const newborn = row => row.arms[arm].units180.at(-1);
    arms[arm] = { total: records.length, useful180: strong.length,
      alsoUseful32: strong.filter(row => useful(row, 'loss32')).length,
      alsoUsefulStream32: strong.filter(row => useful(row, 'stream32')).length,
      costlyKnockoutDespiteLowGain: records.filter(row => !useful(row, 'loss180') && mean(newborn(row).knockout) >= c.cutoff).length,
      separation: mean(records.map(row => newborn(row).separation)),
      cleanGain: env === 'mixed' ? mean(records.map(row => row.arms[arm].cleanAccuracy180 - row.arms.K.cleanAccuracy180)) : null,
      extraWork: mean(records.map(row => row.arms[arm].work / row.arms.K.work - 1)) };
  }
  result[env] = { ranks, arms };
}
console.log(JSON.stringify(result, null, 2));
