'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const crypto = require('node:crypto');
const { RNG, RecurrentPredictor } = require('./ten_neuron_context_experiment');
const { createDataset, episodeWork, parameterCount, SETTINGS } = require('./route_growth_study');
const { makeGrowthController, PARAMETERS } = require('./growth_controller');
const { feedWindow, fork, mean, seedFor, shouldAccept } = require('./route_growth_trial');
const { birth, fitResidualUnit, residualSamples, scoreResidualUnit } = require('./residual_growth');

const ENVIRONMENTS = ['solved', 'structured', 'noise', 'mixed'];
const METHODS = ['fixedStart', 'fixed10', 'plateau', 'residual'];
const STYLES = ['keep', 'random', 'zero', 'copy', 'residual'];
const CHECKPOINTS = [0, 1, 4, 8, 16, 32];
const PROTOCOL = Object.freeze({
  ...SETTINGS, probeEvery: 4, minBirthEpoch: 8, cooldown: 8,
  fitSize: 30, validationSize: 60, minimumProbeGain: 0.02, positiveProbes: 2,
  mixedNoiseRate: 0.5, solvedWidth: 5, solvedWarmup: 60, birthWidths: [2, 5], oldTaskWindows: 24,
  newTaskWarmup: 4, maturationWindows: 32,
});

function episodes(seed, size, environment) {
  if (environment === 'solved') return createDataset(seed, size, 'simple');
  const data = createDataset(seed, size, 'standard');
  if (environment === 'structured') return data;
  assert.ok(environment === 'noise' || environment === 'mixed');
  const mask = new RNG(seedFor(seed, 'noise-mask'));
  const labels = new RNG(seedFor(seed, 'noise-labels'));
  for (const episode of data) {
    episode.targets = episode.targets.map((label) => (environment === 'noise' || mask.next() < PROTOCOL.mixedNoiseRate)
      ? labels.int(0, 2) : label);
  }
  return data;
}

function freshWindows(seed, environment, stream, count) {
  return Array.from({ length: count }, (_, index) =>
    episodes(seedFor(seed, `${stream}:${index + 1}`), SETTINGS.trainSize, environment));
}

function collect(model, data) {
  // Use the existing dense forward work estimate and count residual-monitor arithmetic separately.
  const width = model.activeNeurons;
  const forwardWork = 12 * (2 * (width ** 2 + 8 * width) + width + 15);
  return { ...residualSamples(model, data), work: data.length * (forwardWork + 11 * 9) };
}

function isSolved(metrics) {
  return metrics.accuracy >= PARAMETERS.targetAccuracy && metrics.loss <= PARAMETERS.targetLoss;
}

function run2A(seed, environment) {
  const training = freshWindows(seed, environment, '2A:train', PROTOCOL.epochs);
  const evaluationSeed = seedFor(seed, '2A:evaluation');
  const evaluation = episodes(evaluationSeed, PROTOCOL.evaluationSize, environment);
  const cleanEvaluation = environment === 'mixed' ? episodes(evaluationSeed, PROTOCOL.evaluationSize, 'structured') : null;
  const warmup = freshWindows(seed, environment, '2A:warmup', environment === 'solved' ? PROTOCOL.solvedWarmup : 0);
  const startWidth = environment === 'solved' ? PROTOCOL.solvedWidth : 2;
  const entryValidation = environment === 'solved'
    ? episodes(seedFor(seed, '2A:entry-validation'), PROTOCOL.validationSize, environment) : null;
  const methods = Object.fromEntries(METHODS.map((method) => {
    const model = new RecurrentPredictor(method === 'fixed10' ? 10 : startWidth, seedFor(seed, '2A:init'));
    const observe = makeGrowthController('D', { epochs: PROTOCOL.epochs });
    const births = [];
    const probes = [];
    let work = 0;
    let probeWork = 0;
    let consecutive = 0;
    let lastBirth = 0;
    for (const window of warmup) {
      feedWindow(model, window);
      work += window.length * episodeWork(model.activeNeurons, true);
    }
    const entry = entryValidation && model.evaluate(entryValidation, false, true);
    const enteredSolved = entry && isSolved({ accuracy: entry.delayedAccuracy, loss: entry.delayedLoss });
    for (let epoch = 1; epoch <= training.length; epoch++) {
      const window = training[epoch - 1];
      const metrics = feedWindow(model, window);
      work += window.length * episodeWork(model.activeNeurons, true);
      if (method === 'plateau') {
        const decision = observe(epoch, model.activeNeurons, metrics);
        work += decision.work;
        if (decision.grow) {
          model.grow(seedFor(seed, `2A:birth:${epoch}`));
          work += parameterCount(model.activeNeurons);
          births.push({ epoch, width: model.activeNeurons, atTarget: decision.atTarget });
        }
      }
      if (method !== 'residual' || model.activeNeurons >= PARAMETERS.maxWidth ||
          epoch % PROTOCOL.probeEvery !== 0 || epoch > training.length - PROTOCOL.cooldown) continue;
      const fit = collect(model, episodes(seedFor(seed, `2A:fit:${epoch}`), PROTOCOL.fitSize, environment));
      const { unit, work: fitWork } = fitResidualUnit(model, fit.samples);
      // The chosen unit is frozen before the independent, later probe batch is opened.
      const validation = collect(model, episodes(seedFor(seed, `2A:validate:${epoch}`), PROTOCOL.validationSize, environment));
      const { gain, signal, work: scoreWork } = scoreResidualUnit(validation.samples, unit);
      probeWork += fit.work + fitWork + validation.work + scoreWork;
      const atTarget = isSolved(validation);
      const positive = gain >= PROTOCOL.minimumProbeGain && signal >= PROTOCOL.minimumProbeGain;
      consecutive = !atTarget && positive ? consecutive + 1 : 0;
      const grow = consecutive >= PROTOCOL.positiveProbes && epoch >= PROTOCOL.minBirthEpoch &&
        epoch - lastBirth >= PROTOCOL.cooldown;
      probes.push({ epoch, width: model.activeNeurons, gain, signal, positive, atTarget, grow, accuracy: validation.accuracy,
        loss: validation.loss, trainingAtTarget: isSolved({ accuracy: metrics.delayedAccuracy, loss: metrics.delayedLoss }) });
      if (grow) {
        birth(model, 'residual', seedFor(seed, `2A:birth:${epoch}`), unit);
        work += parameterCount(model.activeNeurons) + 2 * unit.connections.length + 2 * unit.readout.length;
        lastBirth = epoch;
        consecutive = 0;
        births.push({ epoch, width: model.activeNeurons, atTarget, validationGain: gain });
      }
    }
    return [method, { width: model.activeNeurons, births, probes, entry, enteredSolved, work: work + probeWork, probeWork,
      evaluation: model.evaluate(evaluation, false, true),
      cleanEvaluation: cleanEvaluation && model.evaluate(cleanEvaluation, false, true) }];
  }));
  return { seed, environment, startWidth, methods };
}

function byRoute(data) {
  return [0, 1, 2, 3, 4].map((route) => data.filter((episode) => episode.context === route));
}

function routeScores(model, groups) {
  return groups.map((group) => model.evaluate(group, false, true));
}

function ablation(model, groups, baseline) {
  return Array.from({ length: model.activeNeurons }, (_, unit) => {
    const masked = fork(model);
    for (const row of [...masked.recurrentWeights, ...masked.outputWeights]) row[unit] = 0;
    return routeScores(masked, groups).map((score, route) => score.delayedLoss - baseline[route].delayedLoss);
  });
}

function run2B(seed, width) {
  const model = new RecurrentPredictor(width, seedFor(seed, '2B:init'));
  for (let window = 1; window <= PROTOCOL.oldTaskWindows; window++) {
    const oldRoutes = episodes(seedFor(seed, `2B:old:${window}`), 150, 'structured').filter(({ context }) => context < 2);
    feedWindow(model, oldRoutes);
  }
  const groups = byRoute(episodes(seedFor(seed, '2B:evaluation'), PROTOCOL.evaluationSize, 'structured'));
  const oldBeforeExposure = mean(routeScores(model, groups).slice(0, 2).map((score) => score.delayedAccuracy));
  for (const window of freshWindows(seed, 'structured', '2B:new-warmup', PROTOCOL.newTaskWarmup)) feedWindow(model, window);
  const calibration = collect(model, episodes(seedFor(seed, '2B:calibration'), PROTOCOL.fitSize, 'structured'));
  const fitted = fitResidualUnit(model, calibration.samples);
  const windows = freshWindows(seed, 'structured', '2B:train', PROTOCOL.maturationWindows);
  const branches = {};
  for (const style of STYLES) {
    const branch = fork(model);
    const initialization = style === 'keep' ? null : birth(branch, style, seedFor(seed, '2B:birth'), fitted.unit);
    const checkpoints = {};
    const curve = [];
    let work = style === 'residual' ? calibration.work + fitted.work : 0;
    if (initialization) work += parameterCount(branch.activeNeurons);
    // Prespecified equal data and birth schedule. Evaluation is observation only.
    for (let window = 0; window <= windows.length; window++) {
      if (window > 0) {
        curve.push(feedWindow(branch, windows[window - 1]).delayedLoss);
        work += windows[window - 1].length * episodeWork(branch.activeNeurons, true);
      }
      if (CHECKPOINTS.includes(window)) checkpoints[window] = routeScores(branch, groups);
    }
    const final = checkpoints[windows.length];
    const knockout = ablation(branch, groups, final);
    const gains = curve.map((value, index) => style === 'keep' ? 0 : branches.keep.curve[index] - value);
    branches[style] = { initialization, width: branch.activeNeurons, checkpoints, curve, knockout, work,
      acceptAt8: shouldAccept(gains.slice(4, 8)), lateGain: mean(gains.slice(-8)),
      oldAccuracyDrop: oldBeforeExposure - mean(final.slice(0, 2).map((score) => score.delayedAccuracy)) };
  }
  return { seed, width, oldBeforeExposure, branches };
}

function interval(values) {
  const rng = new RNG(3519071);
  const resamples = Array.from({ length: 5000 }, () => mean(values.map(() => values[rng.int(0, values.length - 1)])));
  resamples.sort((a, b) => a - b);
  return values.length > 1 ? [resamples[124], resamples[4874]] : null;
}

function summarize2A(runs) {
  return Object.fromEntries(ENVIRONMENTS.map((environment) => {
    const rows = runs.filter((run) => run.environment === environment);
    return [environment, Object.fromEntries(METHODS.map((method) => {
      const entries = rows.map((row) => row.methods[method]);
      const probes = entries.flatMap((entry) => entry.probes);
      return [method, { accuracy: mean(entries.map((entry) => entry.evaluation.delayedAccuracy)),
        attained95: entries.filter((entry) => entry.evaluation.delayedAccuracy >= 0.95).length,
        loss: mean(entries.map((entry) => entry.evaluation.delayedLoss)), width: mean(entries.map((entry) => entry.width)),
        netGrowth: entries.reduce((sum, entry) => sum + entry.births.length, 0),
        atTargetBirths: entries.flatMap((entry) => entry.births).filter((entry) => entry.atTarget).length,
        cleanAccuracy: environment === 'mixed' ? mean(entries.map((entry) => entry.cleanEvaluation.delayedAccuracy)) : null,
        enteredSolved: environment === 'solved' ? entries.filter((entry) => entry.enteredSolved).length : null,
        birthsOnVerifiedSolved: environment === 'solved'
          ? entries.filter((entry) => entry.enteredSolved).reduce((sum, entry) => sum + entry.births.length, 0) : null,
        probeCount: probes.length, positiveProbes: probes.filter((entry) => entry.positive).length,
        meanWork: mean(entries.map((entry) => entry.work)), meanProbeWork: mean(entries.map((entry) => entry.probeWork)),
        savingsVsFixed10: mean(rows.map((row) => 1 - row.methods[method].work / row.methods.fixed10.work)) }];
    }))];
  }));
}

const loss = (scores) => mean(scores.map((score) => score.delayedLoss));
const accuracy = (scores) => mean(scores.map((score) => score.delayedAccuracy));

function summarize2B(runs) {
  return Object.fromEntries(PROTOCOL.birthWidths.map((width) => {
    const rows = runs.filter((run) => run.width === width);
    return [width, Object.fromEntries(STYLES.map((style) => {
      const paired = rows.map(({ branches }) => loss(branches.keep.checkpoints[32]) - loss(branches[style].checkpoints[32]));
      const entries = rows.map(({ branches }) => branches[style]);
      const lateUseful = entries.filter((entry) => entry.lateGain >= 0.02);
      const newUnitByRoute = style === 'keep' ? null : [0, 1, 2, 3, 4].map((route) =>
        mean(entries.map((entry) => entry.knockout[width][route])));
      return [style, { accuracy: mean(entries.map((entry) => accuracy(entry.checkpoints[32]))),
        oldAccuracyDrop: mean(entries.map((entry) => entry.oldAccuracyDrop)),
        checkpointGains: Object.fromEntries(CHECKPOINTS.map((checkpoint) => [checkpoint, mean(rows.map(({ branches }) =>
          loss(branches.keep.checkpoints[checkpoint]) - loss(branches[style].checkpoints[checkpoint])))])),
        finalGainInterval95: interval(paired), lateUseful: lateUseful.length,
        earlyDetected: lateUseful.filter((entry) => entry.acceptAt8).length, newUnitByRoute,
        meanWork: mean(entries.map((entry) => entry.work)) }];
    }))];
  }));
}

function main([directory, option, ...extra]) {
  assert.ok(directory && extra.length === 0 && (!option || option === '--smoke'),
    'Usage: node route_residual_experiment.js OUTPUT_DIRECTORY [--smoke]');
  const profile = option === '--smoke' ? 'smoke' : 'development';
  const seedList = Array.from({ length: profile === 'smoke' ? 1 : 10 },
    (_, index) => seedFor(20261213, `residual-v1:${profile}:${index}`));
  const sourceHashes = Object.fromEntries(['route_residual_experiment.js', 'residual_growth.js', 'route_growth_trial.js',
    'route_growth_study.js', 'growth_controller.js', 'ten_neuron_context_experiment.js'].map((file) =>
    [file, crypto.createHash('sha256').update(fs.readFileSync(path.join(__dirname, file))).digest('hex')]));
  fs.mkdirSync(path.dirname(path.resolve(directory)), { recursive: true });
  fs.mkdirSync(directory);
  const write = (file, data) => fs.writeFileSync(path.join(directory, file), `${JSON.stringify(data, null, 2)}\n`, { flag: 'wx' });
  write('protocol.json', { profile, seedList, settings: PROTOCOL, environments: ENVIRONMENTS, methods: METHODS,
    styles: STYLES, checkpoints: CHECKPOINTS, sourceHashes });
  const runs2A = [];
  const runs2B = [];
  for (const seed of seedList) {
    const a = ENVIRONMENTS.map((environment) => run2A(seed, environment));
    const b = PROTOCOL.birthWidths.map((width) => run2B(seed, width));
    write(`seed-${seed}.json`, { seed, runs2A: a, runs2B: b });
    runs2A.push(...a);
    runs2B.push(...b);
    console.log(`Experiments 2A and 2B complete for seed ${seed}`);
  }
  write('summary.json', { experiment2A: summarize2A(runs2A), experiment2B: summarize2B(runs2B) });
}

if (require.main === module) main(process.argv.slice(2));

module.exports = { episodes, run2A, run2B };
