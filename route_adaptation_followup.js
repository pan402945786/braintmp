'use strict';

const assert = require('node:assert/strict');
const crypto = require('node:crypto');
const fs = require('node:fs');
const path = require('node:path');
const { parseArgs } = require('node:util');
const { Worker, isMainThread, workerData, parentPort } = require('node:worker_threads');
const { RNG } = require('./ten_neuron_context_experiment');
const { seedFor, mean } = require('./route_growth_trial');
const { budget, config, runShift, shiftStream } = require('./route_adaptation_experiment');

const repetitions = 40;
const threshold = 0.02;

function run(seed, schedule) {
  const environments = ['new-routes', 'noise', 'stable'];
  return { seed, environments: Object.fromEntries(environments.map(environment => {
    const stream = shiftStream(seed, environment);
    const methods = {
      'online-growth-LR': { grow: true, lower: true, adaptive: true },
      'matched-growth-LR': { grow: true, lower: true, scheduledWindow: schedule },
      'early-growth-LR': { grow: true, lower: true, scheduledWindow: 8 },
      'fixed2-LR': { width: 2, lowRate: true },
      'fixed3-LR': { width: 3, lowRate: true },
    };
    if (environment === 'new-routes') {
      methods['online-growth'] = { grow: true, adaptive: true };
      methods['online-LR'] = { lower: true, adaptive: true };
      methods['known-switch-growth-LR'] = { grow: true, lower: true, scheduledWindow: stream.switchWindow };
    }
    return [environment, { switchWindow: stream.switchWindow,
      methods: Object.fromEntries(Object.entries(methods).map(([name, spec]) => [name, runShift(seed, stream, spec)])) }];
  })) };
}

function interval(values) {
  const rng = new RNG(58241);
  const draws = Array.from({ length: 10000 }, () =>
    mean(values.map(() => values[rng.int(0, values.length - 1)]))).sort((a, b) => a - b);
  return { mean: mean(values), interval: [draws[249], draws[9749]], positive: values.filter(value => value > 0).length };
}

function summarize(rows) {
  const result = Object.fromEntries(Object.keys(rows[0].environments).map(environment => {
    const records = rows.map(row => row.environments[environment]);
    const byEndpoint = ['matchedBudget', 'full'].map(endpoint => {
      const methods = Object.fromEntries(Object.keys(records[0].methods).map(name => {
        const outcomes = records.map(record => record.methods[name][endpoint]);
        const delays = outcomes.flatMap((outcome, i) => outcome.decisionWindow === null ? [] :
          [outcome.decisionWindow - records[i].switchWindow]);
        const averages = Object.fromEntries(['postLoss', 'oldLoss', 'postAccuracy', 'work', 'exposure']
          .map(key => [key, mean(outcomes.map(x => x[key]))]));
        return [name, { ...averages, births: outcomes.filter(x => x.width > 2 && x.decisionWindow !== null).length,
          beforeSwitch: delays.filter(delay => delay < 0).length, delays }];
      }));
      const onlineGrowthLR = 'online-growth-LR';
      const comparisons = Object.fromEntries(Object.keys(methods).filter(name => name !== onlineGrowthLR)
        .map(control => [control, interval(records.map(({ methods: trials }) =>
          trials[control][endpoint].postLoss - trials[onlineGrowthLR][endpoint].postLoss))]));
      return [endpoint, { methods, comparisons }];
    });
    return [environment, Object.fromEntries(byEndpoint)];
  }));
  const primary = result['new-routes'].matchedBudget.comparisons['matched-growth-LR'];
  return { primary: { ...primary, passed: primary.mean >= threshold && primary.interval[0] > 0 }, environments: result };
}

async function main() {
  const { positionals, values } = parseArgs({ allowPositionals: true,
    options: { workers: { type: 'string', default: '8' } } });
  const workers = Number(values.workers);
  assert(positionals.length === 2 && Number.isInteger(workers) && workers > 0);
  const previous = path.resolve(positionals[0]);
  const directory = path.resolve(positionals[1]);
  const read = file => JSON.parse(fs.readFileSync(path.join(previous, file), 'utf8'));
  const previousProtocol = read('protocol.json');
  const hash = file => crypto.createHash('sha256').update(fs.readFileSync(file)).digest('hex');
  for (const [file, value] of Object.entries(previousProtocol.sourceHashes)) assert.equal(hash(path.join(__dirname, file)), value);
  const dates = read('selection.json').schedules;
  assert(dates.length === config.calibrationSeeds);
  const seeds = Array.from({ length: repetitions }, (_, i) => seedFor(20261214, `3BC:combined-followup:${i}`));
  assert.equal(seeds.length, new Set(seeds).size);
  assert(seeds.every(seed => ![...previousProtocol.calibration, ...previousProtocol.evaluation].includes(seed)));
  const scheduleBySeed = Object.fromEntries(seeds.map(seed => [seed, dates[new RNG(seedFor(seed, 'followup-schedule')).int(0, dates.length - 1)]]));
  fs.mkdirSync(path.dirname(directory), { recursive: true });
  fs.mkdirSync(directory);
  const save = (file, value) => fs.writeFileSync(path.join(directory, file), `${JSON.stringify(value, null, 2)}\n`, { flag: 'wx' });
  const sources = { ...previousProtocol.sourceHashes, [path.basename(__filename)]: hash(__filename) };
  save('protocol.json', { seeds, config, budget, sources, scheduleBySeed, node: process.version,
    calibrationSource: path.relative(__dirname, previous), calibrationHash: hash(path.join(previous, 'selection.json')),
    primary: 'new-routes matched-growth-LR minus online-growth-LR at the common compute cap',
    success: { minimumMeanLossReduction: threshold, lowerBootstrapBoundAboveZero: true },
    interpretation: 'Independent development follow-up. Fixed models and all other contrasts are secondary.',
  });
  let next = 0;
  const rows = Array(seeds.length);
  await Promise.all(Array.from({ length: Math.min(workers, seeds.length) }, async () => {
    while (next < seeds.length) {
      const index = next++;
      const seed = seeds[index];
      const row = await new Promise((resolve, reject) => {
        const worker = new Worker(__filename, { workerData: { seed, schedule: scheduleBySeed[seed] } });
        worker.once('message', resolve);
        worker.once('error', reject);
        worker.once('exit', code => reject(new Error(`Seed ${seed} exited before producing results (${code})`)));
      });
      rows[index] = row;
      save(`seed-${seed}.json`, row);
      console.log(`evaluation ${index + 1}/${seeds.length} (${seed})`);
    }
  }));
  save('summary.json', summarize(rows));
}

if (require.main === module) {
  if (isMainThread) main().catch(error => { console.error(error); process.exitCode = 1; });
  else {
    parentPort.postMessage(run(workerData.seed, workerData.schedule));
    parentPort.close();
  }
}

module.exports = { summarize };
