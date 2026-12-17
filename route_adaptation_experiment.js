'use strict';

const assert = require('node:assert/strict');
const crypto = require('node:crypto');
const fs = require('node:fs');
const path = require('node:path');
const { Worker, isMainThread, workerData, parentPort } = require('node:worker_threads');
const { parseArgs } = require('node:util');
const { RecurrentPredictor, RNG } = require('./ten_neuron_context_experiment');
const { episodeWork, parameterCount } = require('./route_growth_study');
const { episodes } = require('./route_residual_experiment');
const { seedFor, fork, feedWindow, mean } = require('./route_growth_trial');
const { birth } = require('./residual_growth');

const config = Object.freeze({
  windows: 180, batch: 60, testSize: 500, snapshots: [8, 16, 32, 64, 96, 128],
  rate: 0.015, lowerRate: 0.0075, budgetWindowsAtWidth3: 144,
  switchRange: [48, 96], baselineWindows: 8, confirmWindows: 2, firstCheck: 16,
  maxReferenceLoss: 0.85, lossIncrease: 0.09, minimumAccuracy: 0.42,
  minimumBenefit: 0.02, calibrationSeeds: 10, evaluationSeeds: 30,
});
const fixed = {
  'fixed2': { width: 2 }, 'fixed2-LR': { width: 2, lowRate: true },
  'fixed3': { width: 3 }, 'fixed3-LR': { width: 3, lowRate: true },
};
const budget = config.budgetWindowsAtWidth3 * config.batch * episodeWork(3, true);
const environments = ['new-routes', 'noise', 'stable'];

function paired(values) {
  const rng = new RNG(391667);
  const samples = Array.from({ length: 10000 }, () =>
    mean(values.map(() => values[rng.int(0, values.length - 1)]))).sort((a, b) => a - b);
  return { mean: mean(values), interval: [samples[249], samples[9749]], positive: values.filter(x => x > 0).length };
}

function factorial(seed, environment) {
  const { windows, batch, snapshots, rate, lowerRate, testSize } = config;
  const initial = new RecurrentPredictor(2, seedFor(seed, 'factorial:init'));
  const birthSeed = seedFor(seed, 'factorial:birth:1');
  const train = Array.from({ length: windows }, (_, i) => episodes(seedFor(seed, `factorial:train:${i}`), batch, environment));
  const holdout = episodes(seedFor(seed, 'factorial:test'), testSize, environment);
  const saved = new Map();
  for (let i = 0; i < windows; i++) {
    feedWindow(initial, train[i], rate);
    if (snapshots.includes(i + 1)) saved.set(i + 1, fork(initial));
  }
  const measure = model => model.evaluate(holdout, false, true).delayedLoss;
  const keep = measure(initial);
  return Array.from(saved, ([window, snapshot]) => {
    const losses = { K: keep };
    for (const [arm, grow, lower] of [['K-LR', false, true], ['Z', true, false], ['Z-LR', true, true]]) {
      const model = fork(snapshot);
      if (grow) birth(model, 'zero', birthSeed);
      for (let i = window; i < windows; i++) feedWindow(model, train[i], lower ? lowerRate : rate);
      losses[arm] = measure(model);
    }
    return { window, losses };
  });
}

function shiftStream(seed, environment) {
  const switchWindow = new RNG(seedFor(seed, 'shift:time')).int(...config.switchRange);
  const split = switchWindow * config.batch;
  const data = (key, size, state) => {
    const randomSeed = seedFor(seed, `shift:${key}`);
    if (state === 'new-routes') return episodes(randomSeed, size, 'structured');
    const old = episodes(randomSeed, size * 5 / 2, 'structured').filter(episode => episode.context < 2);
    if (state === 'noise') {
      const rng = new RNG(seedFor(randomSeed, 'random-labels'));
      for (const episode of old) episode.targets = episode.targets.map(() => rng.int(0, 2));
    }
    return old;
  };
  const train = Array.from({ length: config.windows }, (_, i) =>
    data(`train:${i}`, config.batch, i < switchWindow ? 'stable' : environment));
  return { train, split, switchWindow, holdout: data('test', config.testSize, environment),
    oldHoldout: data('old-test', config.testSize, 'stable') };
}

// Uses only completed batches. The accounting charges a conservative fixed
// 96 units per check for slices, aggregates, comparisons and bookkeeping.
function observeShift(history) {
  if (history.length < config.firstCheck) return false;
  const previous = history.slice(-config.baselineWindows - config.confirmWindows, -config.confirmWindows);
  const reference = mean(previous.map(x => x.delayedLoss));
  return reference <= config.maxReferenceLoss && history.slice(-config.confirmWindows).every(x =>
    x.delayedLoss - reference >= config.lossIncrease && x.delayedAccuracy >= config.minimumAccuracy);
}

function runShift(seed, stream, spec) {
  const model = new RecurrentPredictor(spec.width ?? 2, seedFor(seed, 'shift:init'));
  let rate = spec.lowRate ? config.lowerRate : config.rate;
  let work = 0;
  let exposure = 0;
  let decisionWindow = null;
  let matchedBudget;
  const history = [];
  const measure = () => ({
    work, exposure, width: model.activeNeurons, decisionWindow,
    ...Object.fromEntries([['post', stream.holdout], ['old', stream.oldHoldout]].flatMap(([name, data]) => {
      const { delayedLoss, delayedAccuracy } = model.evaluate(data, false, true);
      return [[`${name}Loss`, delayedLoss], [`${name}Accuracy`, delayedAccuracy]];
    })),
  });
  const apply = window => {
    const cost = spec.grow ? parameterCount(3) : 0;
    if (!matchedBudget && work + cost > budget) matchedBudget = measure();
    if (spec.grow) birth(model, 'zero', seedFor(seed, 'shift:birth:1'));
    if (spec.lower) rate = config.lowerRate;
    work += cost;
    decisionWindow = window;
  };
  for (const [i, window] of stream.train.entries()) {
    const episodeCost = episodeWork(model.activeNeurons, true);
    let metrics;
    if (!matchedBudget && work + window.length * episodeCost > budget) {
      const count = Math.floor((budget - work) / episodeCost);
      const prefix = count > 0 ? feedWindow(model, window.slice(0, count), rate) : null;
      work += count * episodeCost;
      exposure += count;
      matchedBudget = measure();
      // Continue the identical sequence to capture the equal-data endpoint.
      const remaining = window.slice(count);
      const suffix = feedWindow(model, remaining, rate);
      metrics = prefix ? Object.fromEntries(Object.keys(suffix).map(key =>
        [key, (prefix[key] * count + suffix[key] * remaining.length) / window.length])) : suffix;
      work += remaining.length * episodeCost;
      exposure += remaining.length;
    } else {
      metrics = feedWindow(model, window, rate);
      work += window.length * episodeCost;
      exposure += window.length;
    }
    if (decisionWindow !== null || i + 1 === config.windows) continue;
    if (spec.adaptive) {
      history.push(metrics);
      if (!matchedBudget && work + 96 > budget) matchedBudget = measure();
      work += 96;
      if (observeShift(history)) apply(i + 1);
    } else if (i + 1 === spec.scheduledWindow) {
      apply(i + 1);
    }
  }
  const full = measure();
  return { matchedBudget: matchedBudget ?? full, full };
}

function shiftTrial(seed, schedules) {
  const result = {};
  for (const environment of environments) {
    const stream = shiftStream(seed, environment);
    const specs = {
      ...fixed,
      'early-growth': { grow: true, scheduledWindow: 8 },
      'online-growth': { grow: true, adaptive: true },
      'online-LR': { lower: true, adaptive: true },
      'online-growth-LR': { grow: true, lower: true, adaptive: true },
    };
    if (schedules) {
      const rng = new RNG(seedFor(seed, 'independent-date-control'));
      specs['matched-schedule'] = { grow: true, scheduledWindow: schedules[rng.int(0, schedules.length - 1)] };
      if (environment === 'new-routes') specs['known-switch'] = { grow: true, scheduledWindow: stream.switchWindow };
    }
    result[environment] = { switchWindow: stream.switchWindow,
      arms: Object.fromEntries(Object.entries(specs).map(([name, spec]) => [name, runShift(seed, stream, spec)])) };
  }
  return result;
}

function summarize(rows, chosenFixed) {
  const factorialSummary = {};
  const contrasts = {
    'lower-at-width2': l => l.K - l['K-LR'],
    'grow-normal-rate': l => l.K - l.Z,
    'grow-lower-rate': l => l['K-LR'] - l['Z-LR'],
    'lower-at-width3': l => l.Z - l['Z-LR'],
    'growth-vs-lower': l => l['K-LR'] - l.Z,
    interaction: l => (l['K-LR'] - l['Z-LR']) - (l.K - l.Z),
  };
  for (const environment of ['mixed', 'structured']) {
    const seeds = rows.map(r => r.factorial[environment]);
    factorialSummary[environment] = {
      losses: Object.fromEntries(Object.keys(seeds[0][0].losses).map(arm =>
        [arm, mean(seeds.map(points => mean(points.map(p => p.losses[arm]))))])),
      contrasts: Object.fromEntries(Object.entries(contrasts).map(([name, delta]) =>
        [name, paired(seeds.map(points => mean(points.map(p => delta(p.losses)))))])),
      byWindow: config.snapshots.map((window, i) => ({ window, growthVsLower: mean(seeds.map(points =>
        contrasts['growth-vs-lower'](points[i].losses))) })),
    };
  }
  const shifts = Object.fromEntries(environments.map(environment => {
    const seeds = rows.map(row => row.shift[environment]);
    const arms = Object.fromEntries(Object.keys(seeds[0].arms).map(name => [name,
      Object.fromEntries(['matchedBudget', 'full'].map(endpoint => {
        const outcomes = seeds.map(r => r.arms[name][endpoint]);
        const events = outcomes.flatMap((o, i) => o.decisionWindow === null ? [] : [o.decisionWindow - seeds[i].switchWindow]);
        const averages = Object.fromEntries(['postLoss', 'oldLoss', 'postAccuracy', 'oldAccuracy', 'work', 'exposure', 'width']
          .map(key => [key, mean(outcomes.map(o => o[key]))]));
        return [endpoint, { ...averages, actions: events.length, births: outcomes.filter(o => o.width > 2 && o.decisionWindow !== null).length,
          beforeSwitch: events.filter(delay => delay < 0).length, meanDelay: events.length ? mean(events) : null }];
      }))]));
    const comparison = (candidate, control, endpoint) => paired(seeds.map(r =>
      r.arms[control][endpoint].postLoss - r.arms[candidate][endpoint].postLoss));
    const comparisons = Object.fromEntries(['matchedBudget', 'full'].map(endpoint => [endpoint,
      Object.fromEntries(['matched-schedule', chosenFixed, 'early-growth', 'online-LR', 'online-growth-LR']
        .map(control => [control, comparison('online-growth', control, endpoint)]))]));
    return [environment, { arms, onlineGrowthVs: comparisons }];
  }));
  return { chosenFixed, factorial: factorialSummary, shift: shifts };
}

async function main() {
  const { positionals, values } = parseArgs({ allowPositionals: true, options: {
    workers: { type: 'string', default: '8' }, smoke: { type: 'boolean' },
  } });
  const workers = Number(values.workers);
  assert(positionals.length === 1 && Number.isInteger(workers) && workers > 0);
  const dir = path.resolve(positionals[0]);
  fs.mkdirSync(path.dirname(dir), { recursive: true });
  fs.mkdirSync(dir);
  const save = (name, value) => fs.writeFileSync(path.join(dir, name), `${JSON.stringify(value, null, 2)}\n`, { flag: 'wx' });
  const profile = values.smoke ? 'smoke' : 'development';
  const seeds = (stage, n) => Array.from({ length: values.smoke ? 1 : n }, (_, i) => seedFor(20261214, `3BC:${profile}:${stage}:${i}`));
  const calibration = seeds('calibration', config.calibrationSeeds);
  const evaluation = seeds('evaluation', config.evaluationSeeds);
  assert.equal(new Set([...calibration, ...evaluation]).size, calibration.length + evaluation.length);
  const files = ['route_adaptation_experiment.js', 'ten_neuron_context_experiment.js', 'route_growth_study.js',
    'growth_controller.js', 'route_growth_trial.js', 'route_residual_experiment.js', 'residual_growth.js'];
  const sourceHashes = Object.fromEntries(files.map(file => [file, crypto.createHash('sha256')
    .update(fs.readFileSync(path.join(__dirname, file))).digest('hex')]));
  save('protocol.json', { profile, config, budget, calibration, evaluation, sourceHashes, node: process.version,
    factorialPrimary: 'mixed K-LR minus Z at window 180, averaged across six snapshots within seed',
    shiftPrimary: 'new-routes matched-schedule minus online-growth after the common budget; mean at least 0.02 and paired 95% lower bound above zero',
    fixedSelection: 'lowest calibration loss on new-routes in common budget among widths 2/3 and rates 0.015/0.0075',
    matchedSchedule: 'sample an independent absolute action date including no action from calibration online-growth in new-routes, reused across environments',
    costs: 'shared common training arithmetic estimate, 96 units per monitored batch and parameter count per birth; held-out scoring excluded',
  });
  async function run(seedList, schedules) {
    let next = 0;
    const rows = Array(seedList.length);
    await Promise.all(Array.from({ length: Math.min(workers, rows.length) }, async () => {
      while (next < rows.length) {
        const index = next++;
        const seed = seedList[index];
        const row = await new Promise((resolve, reject) => {
          const worker = new Worker(__filename, { workerData: { seed, schedules } });
          worker.once('message', resolve);
          worker.once('error', reject);
          worker.once('exit', code => reject(new Error(`Seed ${seed} exited before producing results (${code})`)));
        });
        rows[index] = row;
        save(`seed-${seed}.json`, row);
        console.log(`${schedules ? 'evaluation' : 'calibration'} ${index + 1}/${rows.length} (${seed})`);
      }
    }));
    return rows;
  }
  const tuning = await run(calibration, null);
  const calibrationFixed = Object.fromEntries(Object.keys(fixed).map(arm => [arm,
    mean(tuning.map(r => r.shift['new-routes'].arms[arm].matchedBudget.postLoss))]));
  const chosenFixed = Object.keys(fixed).sort((a, b) => calibrationFixed[a] - calibrationFixed[b])[0];
  const schedules = tuning.map(r => r.shift['new-routes'].arms['online-growth'].matchedBudget.decisionWindow);
  save('selection.json', { calibrationFixed, chosenFixed, schedules });
  const results = await run(evaluation, schedules);
  save('summary.json', summarize(results, chosenFixed));
}

if (require.main === module) {
  if (isMainThread) main().catch(error => { console.error(error); process.exitCode = 1; });
  else {
    const { seed, schedules } = workerData;
    const result = { seed, shift: shiftTrial(seed, schedules) };
    if (schedules) result.factorial = Object.fromEntries(['mixed', 'structured'].map(e => [e, factorial(seed, e)]));
    parentPort.postMessage(result);
    parentPort.close();
  }
}

module.exports = { config, budget, observeShift, shiftStream, runShift, factorial, summarize };
