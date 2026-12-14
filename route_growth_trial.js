'use strict';

const assert = require('node:assert/strict');
const crypto = require('node:crypto');
const fs = require('node:fs');
const path = require('node:path');
const { RecurrentPredictor, RNG } = require('./ten_neuron_context_experiment');
const { SETTINGS, createDataset, datasets, episodeWork } = require('./route_growth_study');
const { PARAMETERS, makeGrowthController } = require('./growth_controller');

const HORIZON = 16;
const WARMUP = 4;
const MAX_TRIALS = 3;

function seedFor(base, stream) {
  return crypto.createHash('sha256').update(`${base}:${stream}`).digest().readUInt32LE(0) || 1;
}

function fork(model) {
  return Object.assign(Object.create(RecurrentPredictor.prototype), structuredClone(model));
}

function feedWindow(model, episodes, learningRate = SETTINGS.learningRate) {
  const observations = { delayedLoss: 0, delayedCorrect: 0 };
  let loss = 0;
  for (const episode of episodes) loss += model.trainEpisode(episode, learningRate, observations);
  return { loss: loss / episodes.length, delayedLoss: observations.delayedLoss / (episodes.length * 11),
    delayedAccuracy: observations.delayedCorrect / (episodes.length * 11) };
}

function runTrial(model, windows, birthSeed, evaluation) {
  const original = fork(model);
  const growth = fork(model);
  const zeroOutputGrowth = fork(model);
  growth.grow(birthSeed);
  zeroOutputGrowth.grow(birthSeed);
  for (const row of zeroOutputGrowth.outputWeights) row[model.activeNeurons] = 0;
  const before = original.forward(windows[0][0]).probabilities;
  const predictionShift = (candidate) => Math.max(...candidate.forward(windows[0][0]).probabilities
    .flatMap((row, time) => row.map((value, label) => Math.abs(value - before[time][label]))));
  const initialShift = { G: predictionShift(growth), Z: predictionShift(zeroOutputGrowth) };
  assert.ok(initialShift.Z < 1e-10);
  const unchangedWork = HORIZON * SETTINGS.trainSize * episodeWork(model.activeNeurons, true);
  const wideEpisodes = Math.floor(unchangedWork / episodeWork(zeroOutputGrowth.activeNeurons, true));
  const matchedGrowth = fork(zeroOutputGrowth);
  feedWindow(matchedGrowth, windows.flat().slice(0, wideEpisodes));
  const lowerRate = fork(model);
  const lowerRateCurve = windows.map((episodes) => feedWindow(lowerRate, episodes, SETTINGS.learningRate / 2).delayedLoss);
  const results = Object.fromEntries(Object.entries({ K: original, G: growth, Z: zeroOutputGrowth }).map(([name, branch]) => {
    const curve = windows.map((episodes) => feedWindow(branch, episodes).delayedLoss);
    return [name, { curve, loss: mean(curve.slice(WARMUP)), work: windows.length * SETTINGS.trainSize * episodeWork(branch.activeNeurons, true) }];
  }));
  const learnedOutput = zeroOutputGrowth.outputWeights.some((row) => row[model.activeNeurons] !== 0);
  assert.ok(learnedOutput);
  const pairedGain = results.K.loss - results.Z.loss;
  const trialGains = results.K.curve.slice(4, 8).map((loss, i) => loss - results.Z.curve[i + 4]);
  const newUnit = model.activeNeurons;
  const readoutNorm = (unit) => Math.hypot(...zeroOutputGrowth.outputWeights.map((row) => row[unit]));
  const controlUnit = Array.from({ length: newUnit }, (_, unit) => unit).reduce((best, unit) =>
    Math.abs(readoutNorm(unit) - readoutNorm(newUnit)) < Math.abs(readoutNorm(best) - readoutNorm(newUnit)) ? unit : best, 0);
  const score = (branch) => branch.evaluate(evaluation, false, true).delayedLoss;
  const unblocked = score(zeroOutputGrowth);
  const blockedLoss = (unit) => {
    const branch = fork(zeroOutputGrowth);
    for (const row of branch.recurrentWeights) row[unit] = 0;
    for (const row of branch.outputWeights) row[unit] = 0;
    return score(branch);
  };
  const newUnitPenalty = blockedLoss(newUnit) - unblocked;
  const oldUnitPenalty = blockedLoss(controlUnit) - unblocked;
  assert.equal(score(zeroOutputGrowth), unblocked);
  return { initialShift, learnedOutput, results, pairedGain, wouldKeepAfter8: shouldAccept(trialGains),
    matched: { budget: unchangedWork, wideEpisodes, work: wideEpisodes * episodeWork(zeroOutputGrowth.activeNeurons, true),
      gain: score(original) - score(matchedGrowth) },
    lowerRateGain: mean(lowerRateCurve.slice(WARMUP)) - results.Z.loss,
    blocking: { newUnit, controlUnit, newUnitPenalty, oldUnitPenalty } };
}

const mean = (items) => items.reduce((sum, value) => sum + value, 0) / items.length;
const shouldAccept = (gains) => gains.filter((gain) => gain > 0).length >= 3 && mean(gains) >= 0.02;

function getStream(seed, scenario) {
  const data = datasets(seed, scenario, SETTINGS.evaluationSize);
  const fresh = scenario === 'noise'
    ? createDataset(seedFor(seed, 'fresh-noise-stream'), SETTINGS.trainSize * SETTINGS.epochs, scenario)
    : null;
  const windows = Array.from({ length: SETTINGS.epochs }, (_, index) => fresh
    ? fresh.slice(index * SETTINGS.trainSize, (index + 1) * SETTINGS.trainSize) : data.train);
  return { windows, evaluation: data.evaluation };
}

function matchSolvedTrials(seed, windows, evaluation, trials) {
  const matches = [];
  for (const treatment of trials) {
    if (treatment.width >= PARAMETERS.maxWidth) continue;
    // A fixed-width branch can reach target at the width the treatment had before birth.
    const model = new RecurrentPredictor(treatment.width, seedFor(seed, 'initialization'));
    for (let epoch = 1; epoch <= windows.length - HORIZON; epoch++) {
      const metrics = feedWindow(model, windows[epoch - 1]);
      if (epoch < treatment.epoch || metrics.delayedAccuracy < PARAMETERS.targetAccuracy ||
          metrics.delayedLoss > PARAMETERS.targetLoss) continue;
      matches.push({ epoch, width: treatment.width, treatmentEpoch: treatment.epoch,
        source: 'parallel-fixed', metrics, ...runTrial(model, windows.slice(epoch, epoch + HORIZON),
          seedFor(seed, `solved-birth:${treatment.width}:${epoch}`), evaluation) });
      break;
    }
  }
  return matches;
}

function replay(seed, scenario, trace) {
  const { windows, evaluation } = getStream(seed, scenario);
  const model = new RecurrentPredictor(2, seedFor(seed, 'initialization'));
  const scheduledGrowth = new Set(trace.structure.filter((event) => event.grow).map((event) => event.epoch));
  const trials = [];
  for (let epoch = 1; epoch <= SETTINGS.epochs; epoch++) {
    feedWindow(model, windows[epoch - 1]);
    const birthSeed = seedFor(seed, `birth:${epoch}`);
    if (epoch <= SETTINGS.epochs - HORIZON) {
      const trial = () => ({ epoch, width: model.activeNeurons,
        ...runTrial(model, windows.slice(epoch, epoch + HORIZON), birthSeed, evaluation) });
      if (scheduledGrowth.has(epoch) && trials.length < MAX_TRIALS) trials.push(trial());
    }
    if (scheduledGrowth.has(epoch)) model.grow(birthSeed);
  }
  assert.deepEqual(model.evaluate(evaluation, false, true), trace.evaluation, 'Replay diverged from the recorded development run');
  const solved = scenario === 'standard' ? matchSolvedTrials(seed, windows, evaluation, trials) : [];
  return { seed, scenario, trials, solved };
}

function online(seed, scenario, trace, horizon) {
  const { windows, evaluation } = getStream(seed, scenario);
  let model = new RecurrentPredictor(2, seedFor(seed, 'initialization'));
  const observe = makeGrowthController('D', { epochs: SETTINGS.epochs });
  const history = [];
  let trial = null;
  let work = 0;
  for (let index = 0; index < windows.length; index++) {
    const episodes = windows[index];
    const epoch = index + 1;
    const metrics = feedWindow(model, episodes);
    work += episodes.length * episodeWork(model.activeNeurons, true);
    if (trial) {
      const alternative = feedWindow(trial.model, episodes);
      trial.gains.push(metrics.delayedLoss - alternative.delayedLoss);
      work += episodes.length * episodeWork(trial.model.activeNeurons, true) + 1;
      if (trial.gains.length === horizon) {
        const gains = trial.gains.slice(-4);
        const accepted = shouldAccept(gains);
        work += 12;
        if (accepted) model = trial.model;
        history.push({ started: trial.started, decided: epoch, accepted, gains, width: model.activeNeurons, work });
        trial = null;
      }
      continue;
    }
    const decision = observe(epoch, model.activeNeurons, metrics);
    work += decision.work;
    if (decision.grow && SETTINGS.epochs - epoch >= horizon) {
      const candidate = fork(model);
      candidate.grow(seedFor(seed, `birth:${epoch}`));
      for (const row of candidate.outputWeights) row[model.activeNeurons] = 0;
      work += 2 * (candidate.activeNeurons ** 2 + 9 * candidate.activeNeurons + 3);
      trial = { model: candidate, started: epoch, gains: [] };
    }
  }
  assert.equal(trial, null);
  return { seed, scenario, evaluation: model.evaluate(evaluation, false, true), width: model.activeNeurons, work, history,
    baseline: { accuracy: trace.evaluation.delayedAccuracy, width: trace.width, work: trace.work } };
}

function summarize(runs) {
  const trials = runs.flatMap((row) => row.trials);
  const seedMeans = runs.filter((row) => row.trials.length).map((row) => mean(row.trials.map((trial) => trial.pairedGain)));
  if (!seedMeans.length) return { seeds: runs.length, seedsWithTrials: 0, trials: 0 };
  const rng = new RNG(55424);
  const bootstrap = Array.from({ length: 10000 }, () => mean(seedMeans.map(() => seedMeans[rng.int(0, seedMeans.length - 1)]))).sort((a, b) => a - b);
  return { seeds: runs.length, seedsWithTrials: seedMeans.length, trials: trials.length,
    meanPairedGain: mean(seedMeans), interval95: [bootstrap[249], bootstrap[9749]],
    earlyAccepted: trials.filter((trial) => trial.wouldKeepAfter8).length,
    meanInitialShiftG: mean(trials.map((trial) => trial.initialShift.G)),
    meanInitialShiftZ: mean(trials.map((trial) => trial.initialShift.Z)),
    meanAddedTrainingWork: mean(trials.map((trial) => trial.results.Z.work / trial.results.K.work - 1)),
    meanMatchedGain: mean(runs.filter((row) => row.trials.length).map((row) => mean(row.trials.map((trial) => trial.matched.gain)))),
    meanLowerRateGain: mean(runs.filter((row) => row.trials.length).map((row) => mean(row.trials.map((trial) => trial.lowerRateGain)))),
    meanNewUnitPenalty: mean(trials.map((trial) => trial.blocking.newUnitPenalty)),
    meanOldUnitPenalty: mean(trials.map((trial) => trial.blocking.oldUnitPenalty)),
    solvedMatches: runs.flatMap((row) => row.solved).length,
    solvedMeanGain: runs.some((row) => row.solved.length) ? mean(runs.flatMap((row) => row.solved.map((trial) => trial.pairedGain))) : null };
}

function main() {
  assert.ok(process.argv[2], 'Provide the development run directory');
  const directory = path.resolve(process.argv[2]);
  const read = (name) => JSON.parse(fs.readFileSync(path.join(directory, name), 'utf8'));
  const source = read('protocol.json');
  assert.equal(source.profile, 'development');
  for (const [file, hash] of Object.entries(source.sourceHashes)) {
    const actual = crypto.createHash('sha256').update(fs.readFileSync(path.join(__dirname, file))).digest('hex');
    assert.equal(actual, hash, `${file} differs from the development run`);
  }
  const onlineMode = process.argv.includes('--online');
  const longTrial = process.argv.includes('--online-long');
  const horizon = longTrial ? HORIZON : 8;
  const runs = [];
  for (const seed of source.seedList) {
    const growth = read(`growth-${seed}.json`);
    for (const [scenario, methods] of Object.entries({ standard: growth.main, noise: growth.stress.noise })) {
      const trace = methods.find((entry) => entry.method === 'D');
      runs.push(onlineMode || longTrial ? online(seed, scenario, trace, horizon) : replay(seed, scenario, trace));
    }
    console.log(`Trial replay complete for seed ${seed}`);
  }
  const summarizeOnline = (rows) => ({
    accuracy: mean(rows.map((row) => row.evaluation.delayedAccuracy)),
    attained95: rows.filter((row) => row.evaluation.delayedAccuracy >= 0.95).length,
    meanWidth: mean(rows.map((row) => row.width)),
    attempted: rows.reduce((sum, row) => sum + row.history.length, 0),
    accepted: rows.reduce((sum, row) => sum + row.history.filter((trial) => trial.accepted).length, 0),
    meanWork: mean(rows.map((row) => row.work)),
    meanWorkDifference: mean(rows.map((row) => row.work / row.baseline.work - 1)),
  });
  const summary = Object.fromEntries(['standard', 'noise'].map((scenario) => [scenario,
    (onlineMode || longTrial ? summarizeOnline : summarize)(runs.filter((row) => row.scenario === scenario))]));
  const file = longTrial ? 'online-long-diagnostic.json' : onlineMode ? 'online-diagnostic.json' : 'trial-diagnostic-fixed-matches.json';
  const protocol = onlineMode || longTrial ? { horizon, scoredWindows: 4 } : { horizon: HORIZON, warmup: WARMUP, maxTrials: MAX_TRIALS, solvedSource: 'parallel-fixed' };
  fs.writeFileSync(path.join(directory, file), `${JSON.stringify({ ...protocol, summary, runs }, null, 2)}\n`, { flag: 'wx' });
  console.log(JSON.stringify(summary, null, 2));
}

if (require.main === module) main();

module.exports = { feedWindow, fork, matchSolvedTrials, mean, seedFor, shouldAccept };
