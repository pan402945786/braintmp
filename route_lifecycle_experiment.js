'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const crypto = require('node:crypto');
const { RNG, RecurrentPredictor, makeEpisode } = require('./ten_neuron_context_experiment');
const { episodeWork, parameterCount } = require('./route_growth_study');
const { PARAMETERS, makeGrowthController } = require('./growth_controller');
const { feedWindow, mean, seedFor } = require('./route_growth_trial');
const { episodes } = require('./route_residual_experiment');
const { fitResidualUnit, residualSamples, scoreResidualUnit } = require('./residual_growth');
const { TrialUnits } = require('./route_trial_units');

const PHASES = ['A', 'B', 'C', 'D', 'E', 'F'];
const METHODS = ['fixed2', 'fixed10', 'plateau', 'residualLife', 'plateauLife'];
const LIMITS = [1, 2, 3];
const WINDOW = 60;
const CONFIG = Object.freeze({ phaseWindows: 60, trialWindows: 64, birthOpportunities: [4, 8, 12, 16, 20, 24, 28, 32],
  probeEvery: 4, fitSize: 30, validationSize: 60, evaluationSize: 200, gainThreshold: 0.02, survivalGain: 0.01,
  minAge: 8, maxAge: 32, positiveChecks: 2, idleChecks: 3, recoveryAccuracy: 0.95, recoveryChecks: 2 });

function evaluate(model, data) {
  return model.evaluate(data, false, true);
}

function evaluationWork(width, size) {
  return size * (12 * (2 * (width ** 2 + 8 * width) + width + 15) + 11 * 9);
}

function targetMet(metrics) {
  return metrics.delayedAccuracy >= PARAMETERS.targetAccuracy && metrics.delayedLoss <= PARAMETERS.targetLoss;
}

function fit(model, data) {
  const result = fitResidualUnit(model, residualSamples(model, data).samples);
  return { unit: result.unit, work: evaluationWork(model.activeNeurons, data.length) + result.work };
}

function inspectUnits(trials, epoch, data, events, allowMatureSleep) {
  let work = 0;
  if (![...trials.units.values()].some((unit) => unit.state !== 'dormant')) return work;
  let reference = evaluate(trials.model, data);
  work += evaluationWork(trials.model.activeNeurons, data.length);
  for (const [id, unit] of trials.units) {
    if (unit.state === 'dormant' || (unit.state === 'mature' && !allowMatureSleep)) continue;
    const masked = trials.without(id);
    const maskedScore = evaluate(masked, data);
    const gain = maskedScore.delayedLoss - reference.delayedLoss;
    work += evaluationWork(masked.activeNeurons, data.length);
    unit.lastGain = gain;
    unit.useful = gain >= CONFIG.survivalGain ? unit.useful + 1 : 0;
    unit.idle = gain < CONFIG.survivalGain / 2 ? unit.idle + 1 : 0;
    const age = epoch - unit.born;
    if (unit.state === 'immature' && age >= CONFIG.minAge && unit.useful >= CONFIG.positiveChecks) {
      unit.state = 'mature';
      unit.idle = 0;
      events.push({ epoch, type: 'mature', id, age, gain });
      continue;
    }
    if ((unit.state === 'immature' && age >= CONFIG.maxAge) ||
        (unit.state === 'mature' && unit.idle >= CONFIG.idleChecks)) {
      trials.sleep(id);
      reference = maskedScore;
      work += parameterCount(masked.activeNeurons + 1);
      events.push({ epoch, type: 'sleep', id, age, gain });
    }
  }
  return work;
}

function run2C(seed, limit) {
  const model = new RecurrentPredictor(2, seedFor(seed, '2C:init'));
  const trials = new TrialUnits(model, limit);
  const evaluation = episodes(seedFor(seed, '2C:evaluation'), CONFIG.evaluationSize, 'structured');
  const events = [];
  let work = 0;
  let peakImmature = 0;
  let peakParameters = parameterCount(model.activeNeurons);
  for (let epoch = 1; epoch <= CONFIG.trialWindows; epoch++) {
    feedWindow(model, episodes(seedFor(seed, `2C:train:${epoch}`), WINDOW, 'structured'));
    work += WINDOW * episodeWork(model.activeNeurons, true);
    if (epoch % CONFIG.probeEvery === 0) {
      const validation = episodes(seedFor(seed, `2C:validation:${epoch}`), CONFIG.validationSize, 'structured');
      work += inspectUnits(trials, epoch, validation, events, false);
    }
    if (CONFIG.birthOpportunities.includes(epoch)) {
      if (trials.count('immature') >= limit) {
        events.push({ epoch, type: 'full' });
      } else {
        const fitted = fit(model, episodes(seedFor(seed, `2C:fit:${epoch}`), CONFIG.fitSize, 'structured'));
        const id = trials.add(epoch, seedFor(seed, `2C:birth:${epoch}`), fitted.unit);
        work += fitted.work + parameterCount(model.activeNeurons);
        events.push({ epoch, type: 'birth', id });
      }
    }
    peakImmature = Math.max(peakImmature, trials.count('immature'));
    peakParameters = Math.max(peakParameters, parameterCount(model.activeNeurons) + trials.archiveParameters());
  }
  assert.equal(trials.count('immature'), 0);
  const mature = [...trials.units].filter(([, unit]) => unit.state === 'mature').map(([id]) => id);
  const finalScore = evaluate(model, evaluation);
  const finalWidth = model.activeNeurons;
  let jointGain = null;
  let interaction = null;
  if (mature.length >= 2) {
    const base = finalScore.delayedLoss;
    const individual = mature.map((id) => evaluate(trials.without(id), evaluation).delayedLoss - base);
    for (const id of mature) trials.sleep(id);
    jointGain = evaluate(model, evaluation).delayedLoss - base;
    interaction = jointGain - individual.reduce((sum, gain) => sum + gain, 0);
  }
  return { seed, limit, events, work, peakImmature, peakParameters, jointGain, interaction, width: finalWidth, evaluation: finalScore };
}

function dynamicData(seed, phase, size) {
  const rng = new RNG(seedFor(seed, 'cues'));
  const conditions = new RNG(seedFor(seed, 'route-condition'));
  const labels = new RNG(seedFor(seed, 'noise-labels'));
  const routes = phase === 'A' || phase === 'E' ? 2 : phase === 'B' ? 4 : 5;
  const order = Array.from({ length: size }, (_, index) => index % routes);
  for (let index = size - 1; index > 0; index--) {
    const other = rng.int(0, index);
    [order[index], order[other]] = [order[other], order[index]];
  }
  return order.map((route) => {
    const episode = makeEpisode(rng, route);
    const conditional = conditions.int(0, 1);
    if (route === 4) {
      episode.inputs[0][0] += conditional ? 0.7 : -0.7;
      if (conditional) episode.targets = episode.targets.map((label, time) => (label + Math.floor(time / 2) + 1) % 3);
    }
    if (phase === 'D') episode.targets = episode.targets.map(() => labels.int(0, 2));
    return episode;
  });
}

function tryWake(trials, calibration, validation, epoch, events) {
  const sleeping = [...trials.units].filter(([, unit]) => unit.state === 'dormant');
  if (sleeping.length === 0 || trials.model.activeNeurons >= PARAMETERS.maxWidth) return { work: 0, woke: false };
  const reference = evaluate(trials.model, calibration).delayedLoss;
  let work = evaluationWork(trials.model.activeNeurons, calibration.length);
  let best = null;
  for (const [id] of sleeping) {
    const restored = trials.restored(id);
    const gain = reference - evaluate(restored, calibration).delayedLoss;
    work += evaluationWork(restored.activeNeurons, calibration.length) + parameterCount(restored.activeNeurons);
    if (gain >= CONFIG.gainThreshold && (best === null || gain > best.gain)) best = { id, restored, gain };
  }
  if (best === null) return { work, woke: false };
  const gain = evaluate(trials.model, validation).delayedLoss - evaluate(best.restored, validation).delayedLoss;
  work += evaluationWork(trials.model.activeNeurons, validation.length) + evaluationWork(best.restored.activeNeurons, validation.length);
  if (gain < CONFIG.gainThreshold) return { work, woke: false };
  trials.wake(best.id, best.restored);
  events.push({ epoch, type: 'wake', id: best.id, gain });
  return { work, woke: true };
}

function run2E(seed, method) {
  const initial = new RecurrentPredictor(method === 'fixed10' ? 10 : 2, seedFor(seed, '2E:init'));
  const trials = new TrialUnits(initial, 3);
  const lifecycle = method.endsWith('Life');
  const plateau = method.startsWith('plateau');
  const epochs = PHASES.length * CONFIG.phaseWindows;
  const observe = makeGrowthController('D', { epochs });
  const results = {};
  const allEvents = [];
  const oldEvaluation = dynamicData(seedFor(seed, '2E:old-eval'), 'A', CONFIG.evaluationSize);
  let consecutive = 0;
  let lastChange = 0;
  for (const [index, phase] of PHASES.entries()) {
    const evaluationPhase = phase === 'F' ? 'C' : phase;
    const evaluation = dynamicData(seedFor(seed, `2E:evaluation:${evaluationPhase}`), evaluationPhase, CONFIG.evaluationSize);
    const curve = [];
    const events = [];
    let work = 0;
    let consecutiveAtTarget = 0;
    let recovery = null;
    let peakParameters = parameterCount(trials.model.activeNeurons) + trials.archiveParameters();
    const startWidth = trials.model.activeNeurons;
    for (let window = 1; window <= CONFIG.phaseWindows; window++) {
      const epoch = index * CONFIG.phaseWindows + window;
      const seedAt = (channel) => seedFor(seed, `2E:${channel}:${epoch}`);
      const training = dynamicData(seedAt('train'), phase, WINDOW);
      const metrics = feedWindow(trials.model, training);
      work += WINDOW * episodeWork(trials.model.activeNeurons, true);
      const decision = plateau ? observe(epoch, trials.model.activeNeurons, metrics) : null;
      if (decision) work += decision.work;
      if (method === 'plateau' && decision.grow) {
        trials.model.grow(seedAt('birth'));
        work += parameterCount(trials.model.activeNeurons);
        events.push({ epoch, type: 'birth', width: trials.model.activeNeurons });
      }
      const probe = epoch % CONFIG.probeEvery === 0;
      const canCreate = epoch <= epochs - CONFIG.maxAge && epoch - lastChange >= CONFIG.probeEvery;
      if (lifecycle && (probe || (decision?.grow && canCreate))) {
        const validation = dynamicData(seedAt('validation'), phase, CONFIG.validationSize);
        if (probe) {
          const beforeInspection = trials.model.activeNeurons;
          work += inspectUnits(trials, epoch, validation, events, true);
          if (trials.model.activeNeurons !== beforeInspection) consecutive = 0;
        }
        if (canCreate && trials.model.activeNeurons < PARAMETERS.maxWidth) {
          const calibration = dynamicData(seedAt('fit'), phase, CONFIG.fitSize);
          const scores = residualSamples(trials.model, validation);
          work += evaluationWork(trials.model.activeNeurons, validation.length);
          const atTarget = targetMet({ delayedAccuracy: scores.accuracy, delayedLoss: scores.loss });
          if (!atTarget) {
            const wake = tryWake(trials, calibration, validation, epoch, events);
            work += wake.work;
            if (wake.woke) {
              lastChange = epoch;
              consecutive = 0;
            } else if (trials.count('immature') < trials.limit && (!plateau || decision.grow)) {
              const fitted = fit(trials.model, calibration);
              work += fitted.work;
              if (!plateau) {
                const { gain, signal, work: scoreWork } = scoreResidualUnit(scores.samples, fitted.unit);
                work += scoreWork;
                consecutive = gain >= CONFIG.gainThreshold && signal >= CONFIG.gainThreshold ? consecutive + 1 : 0;
              }
              if (plateau || consecutive >= CONFIG.positiveChecks) {
                const id = trials.add(epoch, seedAt('birth'), fitted.unit);
                work += parameterCount(trials.model.activeNeurons);
                events.push({ epoch, type: 'birth', id, width: trials.model.activeNeurons });
                lastChange = epoch;
                consecutive = 0;
              }
            }
          } else {
            consecutive = 0;
          }
        }
      }
      peakParameters = Math.max(peakParameters, parameterCount(trials.model.activeNeurons) + trials.archiveParameters());
      if (probe) {
        const score = evaluate(trials.model, evaluation);
        curve.push({ window, ...score });
        consecutiveAtTarget = score.delayedAccuracy >= CONFIG.recoveryAccuracy ? consecutiveAtTarget + 1 : 0;
        if (recovery === null && consecutiveAtTarget >= CONFIG.recoveryChecks) recovery = { episodes: window * WINDOW, work };
      }
    }
    results[phase] = { startWidth, endWidth: trials.model.activeNeurons, curve, peakParameters, exposure: CONFIG.phaseWindows * WINDOW,
      evaluation: curve.at(-1), oldEvaluation: evaluate(trials.model, oldEvaluation), recovery, work, events };
    allEvents.push(...events);
  }
  return { seed, method, phases: results, allEvents, work: Object.values(results).reduce((sum, phase) => sum + phase.work, 0) };
}

function summarize(rows2C, rows2E) {
  const eventCount = (entries, type) => entries.filter((entry) => entry.type === type).length;
  const experiment2C = Object.fromEntries(LIMITS.map((limit) => {
    const rows = rows2C.filter((row) => row.limit === limit);
    const events = rows.flatMap((row) => row.events);
    return [limit, { accuracy: mean(rows.map((row) => row.evaluation.delayedAccuracy)),
      loss: mean(rows.map((row) => row.evaluation.delayedLoss)), meanWork: mean(rows.map((row) => row.work)),
      meanPeakParameters: mean(rows.map((row) => row.peakParameters)), peakImmature: Math.max(...rows.map((row) => row.peakImmature)),
      births: eventCount(events, 'birth'), matured: eventCount(events, 'mature'), slept: eventCount(events, 'sleep'),
      jointTests: rows.filter((row) => row.jointGain !== null).length }];
  }));
  const experiment2E = Object.fromEntries(METHODS.map((method) => {
    const rows = rows2E.filter((row) => row.method === method);
    const pairs = rows.filter(({ phases }) => phases.C.recovery && phases.F.recovery);
    return [method, { phases: Object.fromEntries(PHASES.map((phase) => {
      const entries = rows.map((row) => row.phases[phase]);
      const events = entries.flatMap((entry) => entry.events);
      return [phase, { accuracy: mean(entries.map((entry) => entry.evaluation.delayedAccuracy)),
        oldAccuracy: mean(entries.map((entry) => entry.oldEvaluation.delayedAccuracy)),
        finalWidth: mean(entries.map((entry) => entry.endWidth)), meanPeakParameters: mean(entries.map((entry) => entry.peakParameters)),
        recovered: entries.filter((entry) => entry.recovery).length, births: eventCount(events, 'birth'),
        matured: eventCount(events, 'mature'), slept: eventCount(events, 'sleep'), woke: eventCount(events, 'wake') }];
    })), savingsVsFixed10: mean(rows.map((row) => 1 - row.work / rows2E.find((peer) => peer.seed === row.seed && peer.method === 'fixed10').work)),
    meanOldAccuracyDropAtoC: mean(rows.map(({ phases }) => phases.A.oldEvaluation.delayedAccuracy - phases.C.oldEvaluation.delayedAccuracy)),
    pairedRecovery: pairs.length, recoveryWorkSavings: pairs.length ? mean(pairs.map(({ phases }) => 1 - phases.F.recovery.work / phases.C.recovery.work)) : null,
    recoveryEpisodeSavings: pairs.length ? mean(pairs.map(({ phases }) => 1 - phases.F.recovery.episodes / phases.C.recovery.episodes)) : null }];
  }));
  return { experiment2C, experiment2E };
}

function main([directory, option, ...extra]) {
  assert.ok(directory && extra.length === 0 && (!option || option === '--smoke'), 'Usage: node route_lifecycle_experiment.js OUTPUT_DIRECTORY [--smoke]');
  const profile = option === '--smoke' ? 'smoke' : 'development';
  const seedList = Array.from({ length: profile === 'smoke' ? 1 : 10 }, (_, index) => seedFor(20261213, `lifecycle-v1:${profile}:${index}`));
  const sourceHashes = Object.fromEntries(['route_lifecycle_experiment.js', 'route_trial_units.js', 'route_residual_experiment.js',
    'residual_growth.js', 'route_growth_trial.js', 'route_growth_study.js', 'growth_controller.js', 'ten_neuron_context_experiment.js']
    .map((file) => [file, crypto.createHash('sha256').update(fs.readFileSync(path.join(__dirname, file))).digest('hex')]));
  fs.mkdirSync(path.dirname(path.resolve(directory)), { recursive: true });
  fs.mkdirSync(directory);
  const write = (file, data) => fs.writeFileSync(path.join(directory, file), `${JSON.stringify(data, null, 2)}\n`, { flag: 'wx' });
  write('protocol.json', { profile, seedList, sourceHashes, config: CONFIG, methods: METHODS, phases: PHASES, limits: LIMITS });
  const rows2C = [];
  const rows2E = [];
  for (const seed of seedList) {
    const runs2C = LIMITS.map((limit) => run2C(seed, limit));
    const runs2E = METHODS.map((method) => run2E(seed, method));
    write(`seed-${seed}.json`, { seed, runs2C, runs2E });
    rows2C.push(...runs2C);
    rows2E.push(...runs2E);
    console.log(`Experiments 2C and 2E complete for seed ${seed}`);
  }
  write('summary.json', summarize(rows2C, rows2E));
}

if (require.main === module) main(process.argv.slice(2));

module.exports = { dynamicData };
