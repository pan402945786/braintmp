'use strict';

const assert = require('node:assert/strict');
const { createHash } = require('node:crypto');
const fs = require('node:fs');
const path = require('node:path');
const { parseArgs } = require('node:util');
const { isMainThread, parentPort, Worker, workerData } = require('node:worker_threads');
const { RecurrentPredictor, RNG } = require('./ten_neuron_context_experiment');
const { SETTINGS, episodeWork, parameterCount } = require('./route_growth_study');
const { feedWindow, fork, mean, seedFor } = require('./route_growth_trial');
const { PARAMETERS, makeGrowthController } = require('./growth_controller');
const { episodes } = require('./route_residual_experiment');
const { birth, residualSamples, fitResidualUnit, scoreResidualUnit } = require('./residual_growth');

const CONFIG = Object.freeze({ ...SETTINGS, evaluationSize: 500, probeEvery: 4, fixedBirth: 8,
  minFollowup: 32, positiveChecks: 2, fitSize: 30, validationSize: 60, warmup: 60,
  solvedWidth: 5, otherWidth: 2, seeds: 30, resamples: 10000, minimumGain: 0.02 });
const ENVIRONMENTS = ['structured', 'mixed', 'noise', 'solved'];
const ARMS = {
  keep: {}, fixedZero: { style: 'zero' }, fixedResidual: { style: 'residual' },
  gate020Zero: { threshold: 0.020, style: 'zero' }, gate020Residual: { threshold: 0.020, style: 'residual' },
  gate002Zero: { threshold: 0.002, style: 'zero' }, gate002Residual: { threshold: 0.002, style: 'residual' },
  plateauZero: { plateau: true, style: 'zero' },
};
const COMPARISONS = {
  gate002ZeroVsFixedZero: ['fixedZero', 'gate002Zero'],
  gate002ResidualVsFixedResidual: ['fixedResidual', 'gate002Residual'],
  gate002ZeroVsGate020Zero: ['gate020Zero', 'gate002Zero'],
  gate002ResidualVsGate020Residual: ['gate020Residual', 'gate002Residual'],
  gate002ResidualVsGate002Zero: ['gate002Zero', 'gate002Residual'],
  fixedResidualVsFixedZero: ['fixedZero', 'fixedResidual'],
  gate002ZeroVsKeep: ['keep', 'gate002Zero'],
  gate002ResidualVsKeep: ['keep', 'gate002Residual'],
  fixedZeroVsKeep: ['keep', 'fixedZero'],
};

function collect(model, data) {
  const width = model.activeNeurons;
  const work = data.length * (12 * (2 * (width ** 2 + 8 * width) + width + 15) + 11 * 9);
  return { ...residualSamples(model, data), work };
}

function targetMet({ accuracy, loss }) {
  return accuracy >= PARAMETERS.targetAccuracy && loss <= PARAMETERS.targetLoss;
}

function targetMetrics(model, data) {
  const { delayedAccuracy: accuracy, delayedLoss: loss } = model.evaluate(data, false, true);
  return { accuracy, loss };
}

function runEnvironment(seed, environment) {
  const c = CONFIG;
  // Share a keyed input stream across arms and across environments with the same cue design.
  const data = (stream, count, kind = environment) => episodes(seedFor(seed, stream), count, kind);
  const makeWindows = (stream, n) => Array.from({ length: n }, (_, i) => data(`${stream}:${i + 1}`, c.trainSize));
  const training = makeWindows('train', c.epochs);
  const evaluation = data('test', c.evaluationSize);
  const cleanTest = environment === 'mixed' ? data('test', c.evaluationSize, 'structured') : null;
  const startWidth = environment === 'solved' ? c.solvedWidth : c.otherWidth;
  const initial = new RecurrentPredictor(startWidth, seedFor(seed, 'init'));
  const warmup = environment === 'solved' ? makeWindows('warmup', c.warmup) : [];
  for (const batch of warmup) feedWindow(initial, batch);
  const entry = warmup.length ? targetMetrics(initial, data('entry', c.evaluationSize)) : null;
  const warmupWork = warmup.length * c.trainSize * episodeWork(startWidth, true);
  const budget = c.trainSize * (c.fixedBirth * episodeWork(startWidth, true) +
    (c.epochs - c.fixedBirth) * episodeWork(startWidth + 1, true)) + parameterCount(startWidth + 1);
  const fitData = new Map();
  const validData = new Map();
  const batchAt = (cache, stream, window, size) => {
    if (!cache.has(window)) cache.set(window, data(`${stream}:${window}`, size));
    return cache.get(window);
  };

  function run(arm) {
    const model = fork(initial);
    const observe = arm.plateau ? makeGrowthController('D', { epochs: c.epochs }) : null;
    let work = 0;
    let exposure = 0;
    let extraEpisodes = 0;
    let streak = 0;
    let budgetState = null;
    let birthEvent = null;
    const probes = [];
    const capture = () => {
      budgetState = { work, exposure, extraEpisodes, width: model.activeNeurons,
        birthWindow: birthEvent?.window ?? null, model: fork(model) };
    };
    const charge = (amount, extra = 0) => {
      if (!budgetState && work + amount > budget) capture();
      work += amount;
      extraEpisodes += extra;
    };
    for (const [i, batch] of training.entries()) {
      const window = i + 1;
      const rate = episodeWork(model.activeNeurons, true);
      let metrics;
      if (!budgetState && work + batch.length * rate > budget) {
        const take = Math.floor((budget - work) / rate);
        const head = take > 0 ? feedWindow(model, batch.slice(0, take)) : null;
        work += take * rate;
        exposure += take;
        capture();
        const tail = feedWindow(model, batch.slice(take));
        work += (batch.length - take) * rate;
        exposure += batch.length - take;
        metrics = head ? Object.fromEntries(Object.keys(tail).map(field => [field,
          (head[field] * take + tail[field] * (batch.length - take)) / batch.length])) : tail;
      } else {
        metrics = feedWindow(model, batch);
        work += batch.length * rate;
        exposure += batch.length;
      }
      if (!arm.style || birthEvent || window > c.epochs - c.minFollowup) continue;
      let fitted = null;
      let grow = window === c.fixedBirth;
      if (observe) {
        const decision = observe(window, model.activeNeurons, metrics);
        charge(decision.work);
        grow = decision.grow;
      }
      const fit = () => {
        const sample = collect(model, batchAt(fitData, 'fit', window, c.fitSize));
        const result = fitResidualUnit(model, sample.samples);
        charge(sample.work + result.work, c.fitSize);
        return result.unit;
      };
      if (arm.threshold !== undefined) {
        if (window % c.probeEvery) continue;
        fitted = fit();
        const validation = collect(model, batchAt(validData, 'validation', window, c.validationSize));
        const score = scoreResidualUnit(validation.samples, fitted);
        charge(validation.work + score.work, c.validationSize);
        const atTarget = targetMet(validation);
        const positive = score.gain >= arm.threshold && score.signal >= arm.threshold;
        streak = !atTarget && positive ? streak + 1 : 0;
        grow = window >= c.fixedBirth && streak >= c.positiveChecks;
        probes.push({ window, gain: score.gain, signal: score.signal, positive, atTarget });
      }
      if (grow) {
        if (arm.style === 'residual' && !fitted) fitted = fit();
        const residualWork = arm.style === 'residual' ? 2 * (fitted.connections.length + fitted.readout.length) : 0;
        charge(parameterCount(model.activeNeurons + 1) + residualWork);
        birth(model, arm.style, seedFor(seed, `birth:${window}`), fitted);
        birthEvent = { window, width: model.activeNeurons, style: arm.style };
      }
    }
    if (!budgetState) capture();
    assert(budgetState.work <= budget);
    assert.equal(exposure, training.length * c.trainSize);
    const score = predictor => ({ ...targetMetrics(predictor, evaluation),
      cleanAccuracy: cleanTest && targetMetrics(predictor, cleanTest).accuracy });
    const { model: budgetModel, ...budgetRecord } = budgetState;
    return { end: { work, exposure, extraEpisodes, width: model.activeNeurons, ...score(model) },
      budget: { ...budgetRecord, ...score(budgetModel) }, birth: birthEvent, probes };
  }

  const arms = Object.fromEntries(Object.entries(ARMS).map(([name, arm]) => [name, run(arm)]));
  assert.equal(arms.fixedZero.end.work, budget);
  assert.equal(arms.fixedZero.budget.exposure, arms.fixedZero.end.exposure);
  for (const pair of [['gate020Zero', 'gate020Residual'], ['gate002Zero', 'gate002Residual']]) {
    assert.deepEqual(arms[pair[0]].probes, arms[pair[1]].probes);
    assert.equal(arms[pair[0]].birth?.window, arms[pair[1]].birth?.window);
  }
  for (const branch of Object.values(arms)) {
    if (!branch.birth) assert.equal(branch.end.loss, arms.keep.end.loss);
  }
  return { startWidth, warmupWork, entry, budget, arms };
}

function runSeed(seed) {
  return { seed, environments: Object.fromEntries(ENVIRONMENTS.map(name => [name, runEnvironment(seed, name)])) };
}

function paired(values) {
  const rng = new RNG(20261214);
  const samples = Array.from({ length: CONFIG.resamples }, () =>
    mean(values.map(() => values[rng.int(0, values.length - 1)]))).sort((a, b) => a - b);
  const n = values.length;
  return { mean: mean(values), interval95: n > 1 ? [samples[249], samples[9749]] : null,
    positive: values.filter(x => x > 0).length, tied: values.filter(x => x === 0).length };
}

function summarize(rows) {
  const armStats = (branches, point) => {
    const fields = ['accuracy', 'loss', 'work', 'exposure', 'extraEpisodes', 'width'];
    if (branches[0][point].cleanAccuracy !== null) fields.push('cleanAccuracy');
    return Object.fromEntries(fields.map(field => [field, mean(branches.map(b => b[point][field]))]));
  };
  return Object.fromEntries(ENVIRONMENTS.map(environment => {
    const groups = rows.map(row => row.environments[environment]);
    const arms = Object.fromEntries(Object.keys(ARMS).map(name => {
      const branches = groups.map(group => group.arms[name]);
      const birthWindows = branches.flatMap(b => b.birth ? [b.birth.window] : []).sort((a, b) => a - b);
      return [name, { births: birthWindows.length, birthWindows,
        birthsOnVerifiedSolved: environment === 'solved'
          ? groups.filter(g => targetMet(g.entry) && g.arms[name].birth).length : null,
        end: armStats(branches, 'end'), budget: armStats(branches, 'budget') }];
    }));
    const comparisons = Object.fromEntries(Object.entries(COMPARISONS).map(([name, [control, treatment]]) => {
      return [name, Object.fromEntries(['end', 'budget'].map(point => {
        const differences = field => paired(groups.map(({ arms }) => {
          const a = arms[control][point][field];
          const b = arms[treatment][point][field];
          return field === 'loss' ? a - b : b - a;
        }));
        return [point, { lossGain: differences('loss'), accuracyGain: differences('accuracy') }];
      }))];
    }));
    return [environment, { arms, comparisons, budget: groups[0].budget,
      verifiedSolved: environment === 'solved' ? groups.filter(g => targetMet(g.entry)).length : null }];
  }));
}

async function main() {
  const { values, positionals } = parseArgs({ allowPositionals: true, options: {
    workers: { type: 'string', default: '1' }, smoke: { type: 'boolean', default: false },
  } });
  const workers = Number(values.workers);
  assert(positionals.length === 1 && Number.isInteger(workers) && workers >= 1,
    'Usage: node route_gate_experiment.js OUTPUT_DIRECTORY [--workers N] [--smoke]');
  const out = path.resolve(positionals[0]);
  const profile = values.smoke ? 'smoke' : 'followup';
  const seedList = Array.from({ length: values.smoke ? 1 : CONFIG.seeds }, (_, index) =>
    seedFor(20261214, `single-birth-gate-v1:${profile}:${index}`));
  const historical = ['development', 'residual-development', 'lifecycle-v2-development'].flatMap(name => {
    const file = path.join(__dirname, 'runs', 'adaptive-growth', `2026-12-13-${name}`, 'protocol.json');
    return fs.existsSync(file) ? JSON.parse(fs.readFileSync(file, 'utf8')).seedList : [];
  });
  assert.equal(new Set(seedList).size, seedList.length);
  assert(seedList.every(seed => !historical.includes(seed)));
  const sources = ['route_gate_experiment.js', 'route_residual_experiment.js', 'route_growth_study.js',
    'route_growth_trial.js', 'ten_neuron_context_experiment.js', 'residual_growth.js', 'growth_controller.js'];
  const sourceHashes = Object.fromEntries(sources.map(file => [file,
    createHash('sha256').update(fs.readFileSync(path.join(__dirname, file))).digest('hex')]));
  fs.mkdirSync(path.dirname(out), { recursive: true });
  fs.mkdirSync(out);
  const write = (file, value) => fs.writeFileSync(path.join(out, file), `${JSON.stringify(value, null, 2)}\n`, { flag: 'wx' });
  write('protocol.json', { profile, seedList, config: CONFIG, arms: ARMS, environments: ENVIRONMENTS, sourceHashes,
    primary: { environment: 'structured', comparison: 'gate002ZeroVsFixedZero', endpoint: 'end.lossGain',
      minimumGain: CONFIG.minimumGain, intervalLowerBoundGreaterThan: 0 },
    budget: 'Estimated policy work after common warmup, capped at full fixedZero work. Budget snapshots end at a completed training episode or controller operation. Held-out observation scores are excluded.',
    controller: PARAMETERS, runtime: { node: process.version, workers } });
  console.log(`Frozen ${profile} protocol for ${seedList.length} seeds in ${out}`);
  const rows = Array(seedList.length);
  let next = 0;
  let complete = 0;
  await Promise.all(Array.from({ length: Math.min(workers, seedList.length) }, async () => {
    while (next < seedList.length) {
      const index = next++;
      const seed = seedList[index];
      const row = await new Promise((resolve, reject) => {
        const worker = new Worker(__filename, { workerData: seed });
        worker.once('message', resolve);
        worker.once('error', reject);
        worker.once('exit', code => {
          if (code !== 0) reject(new Error(`Seed ${seed} worker exited with status ${code}`));
        });
      });
      rows[index] = row;
      write(`seed-${seed}.json`, row);
      console.log(`Completed ${++complete}/${seedList.length} seeds (${seed})`);
    }
  }));
  write('summary.json', { n: rows.length, environments: summarize(rows) });
}

if (isMainThread) main().catch(error => { console.error(error); process.exitCode = 1; });
else {
  parentPort.postMessage(runSeed(workerData));
  // route_growth_study also registers a listener when loaded inside a worker.
  parentPort.close();
}
