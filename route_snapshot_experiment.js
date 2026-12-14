'use strict';

const assert = require('node:assert/strict');
const crypto = require('node:crypto');
const fs = require('node:fs');
const path = require('node:path');
const { parseArgs } = require('node:util');
const { Worker, isMainThread, workerData, parentPort } = require('node:worker_threads');
const { RecurrentPredictor, RNG } = require('./ten_neuron_context_experiment');
const { seedFor, feedWindow, fork, mean } = require('./route_growth_trial');
const { episodeWork, parameterCount } = require('./route_growth_study');
const { episodes } = require('./route_residual_experiment');
const { birth, fitResidualUnit, residualSamples, scoreResidualUnit } = require('./residual_growth');
const { collectWork } = require('./review_plateau_veto');

const C = Object.freeze({ snapshots: [8, 16, 32, 64, 96, 128], epochs: 180, delay: 8, short: 32,
  size: 60, width: 2, rate: 0.015, fitSize: 30, validationSize: 60, testSize: 500, diagnosticSize: 100,
  environments: ['mixed', 'structured'], arms: ['K', 'K-LR', 'Z', 'R', 'T'], seeds: 30, cutoff: 0.02 });

// After removing the common time course, compare each unit's five route profiles.
function specialization(model, data) {
  const groups = Array.from({ length: 5 }, (_, route) => data.filter(ep => ep.context === route));
  const hidden = groups.map(group => group.map(ep => model.forward(ep).hidden.slice(1)));
  const loss = m => groups.map(group => m.evaluate(group, false, true).delayedLoss);
  const base = loss(model);
  return model.hiddenBias.map((_, u) => {
    const profiles = hidden.map(group => group[0].map((_, t) => mean(group.map(sample => sample[t][u]))));
    const common = profiles[0].map((_, t) => mean(profiles.map(profile => profile[t])));
    const routeRms = profiles.map(profile => Math.sqrt(mean(profile.map((x, t) => (x - common[t]) ** 2))));
    const blocked = fork(model);
    for (const row of [...blocked.recurrentWeights, ...blocked.outputWeights]) row[u] = 0;
    const knockout = loss(blocked).map((x, route) => x - base[route]);
    return { routeRms, separation: Math.sqrt(mean(routeRms.map(x => x ** 2))), knockout };
  });
}

function trial(seed, environment, snapshots = C.snapshots) {
  const data = (key, size) => episodes(seedFor(seed, key), size, environment);
  const train = Array.from({ length: C.epochs }, (_, i) => data(`train:${i + 1}`, C.size));
  const test = data('test', C.testSize);
  const clean = environment === 'mixed' ? episodes(seedFor(seed, 'test'), C.testSize, 'structured') : null;
  const diagnostic = data('diagnostic', C.diagnosticSize);
  const init = seedFor(seed, 'birth:ordinal:1');
  const parent = new RecurrentPredictor(C.width, seedFor(seed, 'init'));
  const score = m => m.evaluate(test, false, true).delayedLoss;
  const final = m => {
    const metrics = m.evaluate(test, false, true);
    return { loss180: metrics.delayedLoss, accuracy180: metrics.delayedAccuracy,
      cleanAccuracy180: clean && m.evaluate(clean, false, true).delayedAccuracy, units180: specialization(m, diagnostic) };
  };
  const saved = new Map();
  const history = [];
  const needed = new Set(snapshots.flatMap(t => [t, t + C.delay, t + C.short]));
  for (let i = 1; i <= C.epochs; i++) {
    history.push(feedWindow(parent, train[i - 1], C.rate).delayedLoss);
    if (needed.has(i)) saved.set(i, fork(parent));
  }
  const baseline = final(parent);
  const unchangedWork = C.epochs * C.size * episodeWork(C.width, true);
  const records = snapshots.map(t => {
    const snapshot = saved.get(t);
    const calibration = residualSamples(snapshot, data(`fit:${t}`, C.fitSize));
    const fitted = fitResidualUnit(snapshot, calibration.samples);
    const validation = residualSamples(snapshot, data(`validation:${t}`, C.validationSize));
    const signal = scoreResidualUnit(validation.samples, fitted.unit);
    const fitWork = collectWork(C.width, C.fitSize) + fitted.work;
    const state = { loss: validation.loss, accuracy: validation.accuracy,
      progress: mean(history.slice(t - 8, t - 4)) - mean(history.slice(t - 4, t)),
      saturation: mean(validation.samples.flatMap(s => s.features.slice(0, C.width).map(x => Number(Math.abs(x) >= 0.95)))),
      gain: signal.gain, signal: signal.signal, probeScore: Math.min(signal.gain, signal.signal),
      offlineProbeWork: fitWork + collectWork(C.width, C.validationSize) + signal.work,
      offlineProbeEpisodes: C.fitSize + C.validationSize, units: specialization(snapshot, diagnostic) };
    const K = { ...baseline, loss32: score(saved.get(t + C.short)), work: unchangedWork, extraEpisodes: 0,
      immediateGain: 0, stream32: mean(history.slice(t, t + C.short)) };
    const arms = { K };
    for (const arm of ['K-LR', 'Z', 'R', 'T']) {
      const start = arm === 'T' ? t + C.delay : t;
      const model = fork(saved.get(start));
      const rate = arm === 'K-LR' ? C.rate / 2 : C.rate;
      const expanded = arm !== 'K-LR';
      let input = null;
      let immediateGain = 0;
      let work = unchangedWork;
      if (expanded) {
        birth(model, arm === 'R' ? 'residual' : 'zero', init, arm === 'R' ? fitted.unit : null);
        input = model.inputWeights.at(-1).slice();
        const compare = data(`validation:${start}`, C.validationSize);
        immediateGain = saved.get(start).evaluate(compare, false, true).delayedLoss - model.evaluate(compare, false, true).delayedLoss;
        assert(Math.abs(immediateGain - (arm === 'R' ? signal.gain : 0)) < 1e-10);
        work += parameterCount(C.width + 1) + (C.epochs - start) * C.size *
          (episodeWork(C.width + 1, true) - episodeWork(C.width, true));
        if (arm === 'R') work += fitWork + 2 * (fitted.unit.connections.length + fitted.unit.readout.length);
      }
      const stream = history.slice(t, start);
      let loss32;
      for (let w = start + 1; w <= C.epochs; w++) {
        const m = feedWindow(model, train[w - 1], rate);
        if (w <= t + C.short) stream.push(m.delayedLoss);
        if (w === t + C.short) loss32 = score(model);
      }
      assert.equal(stream.length, C.short);
      arms[arm] = { ...final(model), loss32, stream32: mean(stream), immediateGain, work, input,
        birthWindow: expanded ? start : null, extraEpisodes: arm === 'R' ? C.fitSize : 0 };
    }
    assert.deepEqual(arms.Z.input, arms.T.input);
    return { t, state, arms };
  });
  return { seed, environment, init, records };
}

function paired(values) {
  const rng = new RNG(314159);
  const boot = Array.from({ length: 10000 }, () => mean(values.map(() => values[rng.int(0, values.length - 1)])));
  boot.sort((a, b) => a - b);
  return { n: values.length, mean: mean(values), interval: values.length > 1 ? [boot[249], boot[9749]] : null };
}

function summarize(rows) {
  const groups = Object.fromEntries(C.environments.map(env => {
    const perSeed = rows.map(row => row[env].records);
    const comparisons = [['K', 'Z'], ['K', 'K-LR'], ['K', 'R'], ['K', 'T'], ['T', 'Z'], ['K-LR', 'Z'], ['Z', 'R']];
    const contrasts = Object.fromEntries(comparisons.map(([control, treatment]) => {
      const metrics = ['loss180', 'loss32', 'stream32'].map(metric => [metric, paired(perSeed.map(records =>
        mean(records.map(({ arms }) => arms[control][metric] - arms[treatment][metric]))))]);
      return [`${treatment}_vs_${control}`, Object.fromEntries(metrics)];
    }));
    const bySnapshot = C.snapshots.map((t, i) => {
      const points = perSeed.map(records => records[i]);
      const arms = Object.fromEntries(C.arms.map(arm => {
        const deltas = points.map(({ arms }) => arms.K.loss180 - arms[arm].loss180);
        return [arm, { gain180: mean(deltas), useful180: deltas.filter(x => x >= C.cutoff).length,
          meanLoss180: mean(points.map(x => x.arms[arm].loss180)), meanWork: mean(points.map(x => x.arms[arm].work)) }];
      }));
      return { t, arms };
    });
    return [env, { contrasts, bySnapshot }];
  }));
  return groups;
}

async function main() {
  const { values, positionals } = parseArgs({ allowPositionals: true, options: {
    workers: { type: 'string', default: '4' }, smoke: { type: 'boolean' } } });
  const workers = Number(values.workers);
  assert(positionals.length === 1 && Number.isInteger(workers) && workers > 0);
  const profile = values.smoke ? 'smoke' : 'development';
  const seedList = Array.from({ length: values.smoke ? 1 : C.seeds }, (_, i) => seedFor(20261214, `3A:${profile}:${i}`));
  const files = ['route_snapshot_experiment.js', 'review_plateau_veto.js', 'route_residual_experiment.js', 'residual_growth.js',
    'route_growth_trial.js', 'route_growth_study.js', 'growth_controller.js', 'ten_neuron_context_experiment.js'];
  const sourceHashes = Object.fromEntries(files.map(file => [file, crypto.createHash('sha256')
    .update(fs.readFileSync(path.join(__dirname, file))).digest('hex')]));
  const dir = path.resolve(positionals[0]);
  fs.mkdirSync(path.dirname(dir), { recursive: true });
  fs.mkdirSync(dir);
  const write = (name, obj) => fs.writeFileSync(path.join(dir, name), `${JSON.stringify(obj, null, 2)}\n`, { flag: 'wx' });
  write('protocol.json', { profile, config: C, seedList, sourceHashes, node: process.version,
    primary: 'mixed K.loss180 - Z.loss180; mean across six snapshots within each seed, then paired seed bootstrap',
    secondary: 'loss32 and stream32 relative to snapshot, plus all other contrasts. No selection on short horizon.',
    costs: 'Training and required initialization only. Offline probes are shared, charged separately, and not needed by Z/T. R includes fit cost. Holdout and diagnostic evaluation excluded.' });
  const rows = Array(seedList.length);
  let next = 0;
  await Promise.all(Array.from({ length: Math.min(workers, rows.length) }, async () => {
    while (next < rows.length) {
      const index = next++;
      const seed = seedList[index];
      const row = await new Promise((resolve, reject) => {
        const worker = new Worker(__filename, { workerData: seed });
        worker.once('error', reject);
        worker.once('message', resolve);
        worker.once('exit', code => reject(new Error(`Seed ${seed} exited before returning data (code ${code})`)));
      });
      rows[index] = row;
      write(`seed-${seed}.json`, row);
      console.log(`Completed seed ${seed}`);
    }
  }));
  write('summary.json', summarize(rows));
}

if (require.main === module) {
  if (isMainThread) main().catch(error => { console.error(error); process.exitCode = 1; });
  else {
    parentPort.postMessage(Object.fromEntries(C.environments.map(env => [env, trial(workerData, env)])));
    parentPort.close();
  }
}

module.exports = { trial, specialization, summarize };
