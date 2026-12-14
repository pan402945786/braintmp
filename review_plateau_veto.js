'use strict';

const assert = require('node:assert/strict');
const crypto = require('node:crypto');
const path = require('node:path');
const fs = require('node:fs');
const { RecurrentPredictor } = require('./ten_neuron_context_experiment');
const { seedFor, mean, feedWindow } = require('./route_growth_trial');
const { makeGrowthController, PARAMETERS } = require('./growth_controller');
const { episodes } = require('./route_residual_experiment');
const { residualSamples, fitResidualUnit, scoreResidualUnit } = require('./residual_growth');
const { episodeWork, parameterCount } = require('./route_growth_study');

function collectWork(width, n) {
  return n * (12 * (2 * (width ** 2 + 8 * width) + width + 15) + 11 * 9);
}

// One on-demand check. No additional labels or model updates outside this call.
function checkAtProposal(model, fitData, validationData, threshold) {
  const fit = fitResidualUnit(model, residualSamples(model, fitData).samples);
  const validation = residualSamples(model, validationData);
  const { gain, signal, work } = scoreResidualUnit(validation.samples, fit.unit);
  const atTarget = validation.accuracy >= PARAMETERS.targetAccuracy && validation.loss <= PARAMETERS.targetLoss;
  const extraEpisodes = fitData.length + validationData.length;
  return { gain, signal, atTarget, allow: !atTarget && Math.min(gain, signal) >= threshold, extraEpisodes,
    work: collectWork(model.activeNeurons, extraEpisodes) + fit.work + work };
}

function classify(rows, field, minGain) {
  const allowed = rows.filter(row => row[field]);
  const vetoed = rows.filter(row => !row[field]);
  const useful = group => group.filter(row => row.benefit >= minGain).length;
  return { allowed: allowed.length, usefulAllowed: useful(allowed), missedVeto: allowed.length - useful(allowed),
    correctVeto: vetoed.length - useful(vetoed), falseVeto: useful(vetoed),
    gainVsKeep: mean(rows.map(row => row[field] ? row.benefit : 0)),
    gainVsPlateau: mean(rows.map(row => row[field] ? 0 : -row.benefit)) };
}

function replay(row, env, protocol) {
  const { config: c, arms: { gate002Zero: { threshold } } } = protocol;
  const { arms } = row.environments[env];
  const { plateauZero, keep, gate020Zero } = arms;
  const t = plateauZero.birth.window;
  const input = (stream, size) => episodes(seedFor(row.seed, stream), size, env);
  const model = new RecurrentPredictor(c.otherWidth, seedFor(row.seed, 'init'));
  const observe = makeGrowthController('D', { epochs: c.epochs });
  let controllerWork = 0;
  for (let i = 1; i <= t; i++) {
    const metrics = feedWindow(model, input(`train:${i}`, c.trainSize), c.learningRate);
    const decision = observe(i, model.activeNeurons, metrics);
    controllerWork += decision.work;
    assert.equal(decision.grow, i === t);
  }
  const check = checkAtProposal(model, input(`fit:${t}`, c.fitSize), input(`validation:${t}`, c.validationSize), threshold);
  // 0.020 never grew, so its pre-birth probes are observations of the unchanged branch.
  assert.equal(gate020Zero.birth, null);
  const available = gate020Zero.probes.filter(p => p.window <= t);
  const recent = available.slice(-c.positiveChecks);
  assert.equal(recent.length, c.positiveChecks);
  if (recent.at(-1).window === t) {
    assert.equal(recent.at(-1).gain, check.gain);
    assert.equal(recent.at(-1).signal, check.signal);
  }
  const scheduled = recent.every(p => !p.atTarget && Math.min(p.gain, p.signal) >= threshold);
  const expected = controllerWork + parameterCount(c.otherWidth + 1) + c.trainSize *
    (t * episodeWork(c.otherWidth, true) + (c.epochs - t) * episodeWork(c.otherWidth + 1, true));
  assert.equal(expected, plateauZero.end.work);
  return { seed: row.seed, t, benefit: keep.end.loss - plateauZero.end.loss,
    cleanAccuracyGain: env === 'mixed' ? plateauZero.end.cleanAccuracy - keep.end.cleanAccuracy : null,
    score: Math.min(check.gain, check.signal), check, single: check.allow, scheduled,
    scheduledWindows: recent.map(p => p.window), keepWork: keep.end.work, plateauWork: plateauZero.end.work,
    standaloneGateWork: arms.gate002Zero.end.work, standaloneGateGain: keep.end.loss - arms.gate002Zero.end.loss,
    singleWork: check.work + (check.allow ? plateauZero.end.work : keep.end.work + controllerWork) };
}

function summarize(rows, cutoff, threshold) {
  const counts = group => ({ n: group.length, harmfulOrTied: group.filter(x => x.benefit <= 0).length,
    smallPositive: group.filter(x => x.benefit > 0 && x.benefit < cutoff).length,
    useful: group.filter(x => x.benefit >= cutoff).length, meanGain: group.length ? mean(group.map(x => x.benefit)) : null });
  const byWindow = Object.fromEntries([...new Set(rows.map(x => x.t))].map(t => [t, counts(rows.filter(x => x.t === t))]));
  const bins = [-Infinity, 0, threshold, 2 * threshold, Infinity];
  const byScore = bins.slice(1).map((max, i) => ({ range: `[${bins[i]},${max})`,
    ...counts(rows.filter(x => x.score >= bins[i] && x.score < max)) }));
  const costs = Object.fromEntries(['keepWork', 'plateauWork', 'standaloneGateWork', 'singleWork'].map(field =>
    [field, mean(rows.map(x => x[field]))]));
  const rules = Object.fromEntries(['single', 'scheduled'].map(field => [field, {
    minimumGain: classify(rows, field, cutoff), positiveOnly: classify(rows, field, Number.MIN_VALUE) }]));
  return { ...counts(rows), byWindow, byScore, rules, costs, standaloneGateGain: mean(rows.map(x => x.standaloneGateGain)) };
}

function main() {
  const base = '2026-12-14-single-birth-gate-followup';
  const dir = path.join(__dirname, 'runs/adaptive-growth', base);
  const read = name => JSON.parse(fs.readFileSync(path.join(dir, name), 'utf8'));
  const protocol = read('protocol.json');
  for (const [file, digest] of Object.entries(protocol.sourceHashes)) {
    assert.equal(crypto.createHash('sha256').update(fs.readFileSync(path.join(__dirname, file))).digest('hex'), digest, file);
  }
  const seeds = protocol.seedList.map(seed => read(`seed-${seed}.json`));
  const report = { base, cutoff: protocol.config.minimumGain, threshold: protocol.arms.gate002Zero.threshold };
  for (const env of ['mixed', 'noise', 'structured']) {
    const rows = seeds.map(row => replay(row, env, protocol));
    report[env] = { summary: summarize(rows, report.cutoff, report.threshold), rows };
  }
  const json = JSON.stringify(report, null, 2);
  if (process.argv[2]) fs.writeFileSync(process.argv[2], `${json}\n`, { flag: 'wx' });
  else console.log(json);
}

if (require.main === module) main();
module.exports = { classify, checkAtProposal, collectWork };
