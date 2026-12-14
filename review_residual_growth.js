'use strict';

// Post-hoc, read-only checks of the two December 13 development runs.
const assert = require('node:assert/strict');
const { createHash } = require('node:crypto');
const fs = require('node:fs');
const path = require('node:path');
const { RecurrentPredictor, RNG } = require('./ten_neuron_context_experiment');
const { mean, seedFor, fork, feedWindow } = require('./route_growth_trial');
const { episodes } = require('./route_residual_experiment');
const { fitResidualUnit, residualSamples, scoreResidualUnit, birth } = require('./residual_growth');
const { dynamicData } = require('./route_lifecycle_experiment');

function load(name) {
  const dir = path.join(__dirname, 'runs', 'adaptive-growth', `2026-12-13-${name}-development`);
  const read = file => JSON.parse(fs.readFileSync(path.join(dir, file), 'utf8'));
  const protocol = read('protocol.json');
  for (const [file, hash] of Object.entries(protocol.sourceHashes)) {
    assert.equal(createHash('sha256').update(fs.readFileSync(path.join(__dirname, file))).digest('hex'), hash, file);
  }
  const rows = protocol.seedList.map(seed => read(`seed-${seed}.json`));
  return { protocol, rows };
}

function paired(deltas) {
  const rng = new RNG(20261214);
  const samples = Array.from({ length: 10000 }, () => mean(deltas.map(() => deltas[rng.int(0, deltas.length - 1)])));
  samples.sort((a, b) => a - b);
  return { n: deltas.length, mean: mean(deltas), interval: [samples[249], samples[9749]],
    wins: deltas.filter(x => x > 0).length, deltas };
}

const residual = load('residual');
const life = load('lifecycle-v2');
const p = residual.protocol.settings;
const cfg = life.protocol.config;

function firstHit(row, threshold) {
  const { probes, births } = row.methods.residual;
  assert.equal(births.length, 0);
  let streak = 0;
  for (const probe of probes) {
    streak = !probe.atTarget && Math.min(probe.gain, probe.signal) >= threshold ? streak + 1 : 0;
    if (streak >= p.positiveProbes && probe.epoch >= Math.max(p.minBirthEpoch, p.cooldown)) return probe;
  }
  return null;
}

function replay(row, hit, end = hit.epoch + p.maturationWindows) {
  const { seed, startWidth, environment } = row;
  const data = (channel, size) => episodes(seedFor(seed, `2A:${channel}`), size, environment);
  const model = new RecurrentPredictor(startWidth, seedFor(seed, '2A:init'));
  const t = hit.epoch;
  assert.ok(t + p.maturationWindows <= end && end <= p.epochs);
  for (let i = 1; i <= t; i++) feedWindow(model, data(`train:${i}`, p.trainSize));
  const fit = residualSamples(model, data(`fit:${t}`, p.fitSize));
  const { unit } = fitResidualUnit(model, fit.samples);
  const validation = residualSamples(model, data(`validate:${t}`, p.validationSize));
  const score = scoreResidualUnit(validation.samples, unit);
  assert.equal(score.gain, hit.gain);
  assert.equal(score.signal, hit.signal);
  const future = Array.from({ length: end - t }, (_, i) => data(`train:${t + i + 1}`, p.trainSize));
  const evaluation = data('evaluation', p.evaluationSize);
  const results = {};
  for (const style of ['keep', 'zero', 'residual']) {
    const branch = fork(model);
    if (style !== 'keep') birth(branch, style, seedFor(seed, `2A:birth:${t}`), unit);
    const curve = future.map(batch => feedWindow(branch, batch).delayedLoss);
    results[style] = { lateLoss: mean(curve.slice(-8)), ...branch.evaluate(evaluation, false, true) };
  }
  return { seed, t, results };
}

function gates(environment) {
  const rows = residual.rows.map(r => r.runs2A.find(row => row.environment === environment));
  const counts = [0.02, 0.01, 0.005, 0.002].map(th => [th, rows.filter(row => firstHit(row, th)).length]);
  const schedule = [];
  const trials = rows.flatMap(row => {
    const hit = firstHit(row, 0.002);
    if (!hit) return [];
    const trial = replay(row, hit);
    const atEight = row.methods.residual.probes.find(x => x.epoch === 8);
    const early = hit === atEight ? trial : replay(row, atEight, hit.epoch + p.maturationWindows);
    assert.deepEqual(early.results.keep, trial.results.keep);
    schedule.push(early);
    return [trial];
  });
  if (!trials.length) return { counts };
  const compare = (style, metric) => paired(trials.map(({ results }) => results.keep[metric] - results[style][metric]));
  // Match the global endpoint within each seed, conditional on triggering.
  const contrast = style => paired(trials.map((trial, i) =>
    schedule[i].results[style].lateLoss - trial.results[style].lateLoss));
  return { counts, epochs: trials.map(x => x.t), seeds: trials.map(x => x.seed),
    zeroVsEpoch8: contrast('zero'), residualVsEpoch8: contrast('residual'),
    zeroVsResidualLate: paired(trials.map(x => x.results.residual.lateLoss - x.results.zero.lateLoss)),
    zeroLate: compare('zero', 'lateLoss'), residualLate: compare('residual', 'lateLoss'),
    zeroFinal: compare('zero', 'delayedLoss'), residualFinal: compare('residual', 'delayedLoss') };
}

function initialization(width) {
  const branches = residual.rows.map(row => row.runs2B.find(run => run.width === width).branches);
  const loss = branch => mean(branch.checkpoints[32].map(x => x.delayedLoss));
  return { residualVsZero: paired(branches.map(b => loss(b.zero) - loss(b.residual))),
    zeroVsKeep: paired(branches.map(b => loss(b.keep) - loss(b.zero))),
    residualVsKeep: paired(branches.map(b => loss(b.keep) - loss(b.residual))),
    oldAccuracyVsKeep: paired(branches.map(b => b.keep.oldAccuracyDrop - b.residual.oldAccuracyDrop)) };
}

function fixedReplay(row, rate) {
  const { seed } = row;
  const saved = row.runs2E.find(r => r.method === 'fixed10').phases;
  const model = new RecurrentPredictor(10, seedFor(seed, '2E:init'));
  const results = {};
  for (const [index, phase] of life.protocol.phases.entries()) {
    const evalPhase = phase === 'F' ? 'C' : phase;
    const evaluation = dynamicData(seedFor(seed, `2E:evaluation:${evalPhase}`), evalPhase, cfg.evaluationSize);
    let streak = 0;
    let hit = null;
    let accuracy;
    const size = saved[phase].exposure / cfg.phaseWindows;
    for (let w = 1; w <= cfg.phaseWindows; w++) {
      const epoch = index * cfg.phaseWindows + w;
      feedWindow(model, dynamicData(seedFor(seed, `2E:train:${epoch}`), phase, size), rate);
      if (w % cfg.probeEvery) continue;
      accuracy = model.evaluate(evaluation, false, true).delayedAccuracy;
      streak = accuracy >= cfg.recoveryAccuracy ? streak + 1 : 0;
      if (streak >= cfg.recoveryChecks && hit === null) hit = w * size;
      if (rate === p.learningRate) assert.equal(accuracy, saved[phase].curve[w / cfg.probeEvery - 1].delayedAccuracy);
    }
    if (rate === p.learningRate) assert.equal(hit, saved[phase].recovery?.episodes ?? null);
    results[phase] = { accuracy, hit };
  }
  return results;
}

function baseline(rate) {
  const rows = life.rows.map(row => fixedReplay(row, rate));
  const byPhase = Object.fromEntries(life.protocol.phases.map(phase => [phase, {
    accuracy: mean(rows.map(r => r[phase].accuracy)), reached: rows.filter(r => r[phase].hit !== null).length,
    final95: rows.filter(r => r[phase].accuracy >= cfg.recoveryAccuracy).length }]));
  return { rate, byPhase, pairs: rows.filter(r => r.C.hit !== null && r.F.hit !== null).length, rows };
}

const output = { environments: Object.fromEntries(residual.protocol.environments.map(env => [env, gates(env)])),
  byWidth: Object.fromEntries(p.birthWidths.map(width => [width, initialization(width)])),
  baseline: [baseline(p.learningRate), baseline(p.learningRate / 2)] };
console.log(JSON.stringify(output, null, 2));
