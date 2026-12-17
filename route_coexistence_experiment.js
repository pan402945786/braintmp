'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { parseArgs } = require('node:util');
const { isMainThread, parentPort, Worker, workerData } = require('node:worker_threads');
const { digest, qualify, separation } = require('./route_differentiation_core');
const { seedFor } = require('./route_growth_trial');
const { episodeWork } = require('./route_growth_study');
const { sha, save, load, seedFile } = require('./route_differentiation_experiment');
const { VERSION, settings, groups, sequence, streamBook, jointPlan, diagnosticsData, tracePairs, runSeed } = require('./route_coexistence_core');
const { summarize, report } = require('./route_coexistence_analysis');

const sources = ['experiment_4f_coexistence.md', 'route_coexistence_experiment.js', 'route_coexistence_core.js',
  'route_coexistence_analysis.js', 'route_differentiation_core.js', 'route_differentiation_model.js',
  'route_differentiation_experiment.js', 'route_differentiation_analysis.js', 'route_differentiation_report.js',
  'route_growth_trial.js', 'route_growth_study.js', 'ten_neuron_context_experiment.js', 'residual_growth.js', 'growth_controller.js'];
const sourceHashes = () => Object.fromEntries(sources.map(file => [file, sha(path.join(__dirname, file))]));
const seedList = stage => sequence(stage === 'smoke' ? 2 : settings.seedCount)
  .map(i => seedFor(20261214, `${VERSION}:${stage}:${i}`));

function historicSeeds(excluded) {
  const seen = new Set();
  let manifests = 0;
  const seedKey = /^(seed|seeds|randomSeed|baseSeed|seedList|development|calibration|evaluation|evaluatedSeeds|evaluationSeeds|calibrationSeeds)$/i;
  function add(item) {
    if (Number.isInteger(item) && item > 0 && item <= 0xffffffff) seen.add(item);
  }
  function collect(object) {
    if (!object || typeof object !== 'object') return;
    for (const [key, item] of Object.entries(object)) {
      if (seedKey.test(key)) Array.isArray(item) ? item.forEach(add) : add(item);
      collect(item);
    }
  }
  function walk(directory) {
    if (directory === excluded) return;
    for (const entry of fs.readdirSync(directory, { withFileTypes: true })) {
      if (entry.isSymbolicLink() || entry.name === 'browser-qa-profile') continue;
      const file = path.join(directory, entry.name);
      if (entry.isDirectory()) walk(file);
      if (entry.isDirectory() || entry.name.endsWith('.json')) {
        const match = /^(?:seed-|A-)?(\d+)(?:\.json)?$/.exec(entry.name);
        if (match) add(Number(match[1]));
      }
      if (entry.isFile() && /^(protocol|summary|manifest|selection)\.json$/i.test(entry.name)) {
        collect(load(file));
        manifests++;
      }
    }
  }
  walk(path.join(__dirname, 'runs'));
  collect(load(path.join(__dirname, 'predictive_growth_results.json')));
  return { manifests, seedList: [...seen].sort((a, b) => a - b) };
}

function protocolFor(stage, workers, history) {
  const seeds = seedList(stage);
  const prior = new Set(history.seedList);
  assert.equal(new Set(seeds).size, seeds.length);
  assert(seeds.every(seed => !prior.has(seed)), '4F seed matches historical run');
  assert(!seedList('smoke').some(seed => seedList('development').includes(seed)));
  return {
    version: VERSION, stage, settings, groups, seedList: seeds, node: process.version, workers,
    sourceHashes: sourceHashes(), cueSeparation: separation(settings.q),
    seedAudit: { historicalManifests: history.manifests, historicalUniqueSeeds: prior.size,
      historicalSeedsHash: digest(history.seedList), overlap: 0 },
    analysis: {
      primary: 'all-seed paired jointAC minus sequentialAC terminal dual-pass rate (both delayed accuracies >= 0.90)',
      qualifiedSubset: 'same seeds across arms, both sequential arms share identical pretrain, require three checks',
      functionalReplacement: 'sequential, A-qualified and only next task passes at window 184',
      interval: 'percentile bootstrap of whole seeds including ties; fixed seed and zero-based indices in settings',
      sustained: 'dual-pass at each of windows 176, 180, 184',
      distance: 'Euclidean; paired across tasks; adjacent independent noise draws within each task and route, cyclic',
      probe: 'separate nearest-centroid fits by route and tick; held-out test pairs; ties count half',
      shuffledControl: 'permute fit labels within route; identical permutation per seed across tasks, schedules and checkpoints',
      loss: 'held and qualification score delayed ticks 1–11; training full ticks 0–11; FUE matches 4D',
    },
    training: { rule: 'four arms share initialization; sequential arms reuse completed A trajectory; AB and AC share new-task route and noise draws',
      stop: '184 windows for all seeds and groups; fail on invalid pairing, non-finite numbers or random-stream collision',
      episodeWorkPerArm: settings.updates * episodeWork(settings.H, true) },
  };
}

function auditRow(row, seed, usedStreams) {
  assert.equal(row.seed, seed);
  assert.deepEqual(row.jointPlan, jointPlan(streamBook(seed).stream).map(slots => slots.map(slot => slot === 'A' ? 'A' : 'N').join('')));
  assert.deepEqual(row.qualification.map(p => p.window), settings.qualificationWindows);
  assert.equal(row.stable, qualify(row.qualification));
  assert.equal(row.plateau, row.qualification.every(p => Math.abs(p.accuracy - settings.plateauCenter) <= settings.plateauTolerance));
  for (const [key, stream] of Object.entries(row.streams)) {
    assert.equal(stream, seedFor(seed, `${VERSION}:${key}`));
    assert(!usedStreams.has(stream), `random stream collision at ${seed}/${key}`);
    usedStreams.add(stream);
  }
  const dataHashes = [...Object.values(row.dataHashes.training).flat(), ...Object.values(row.dataHashes.held),
    ...Object.values(row.dataHashes.diagnostic), ...row.qualification.map(p => p.dataHash)];
  assert.equal(new Set(dataHashes).size, dataHashes.length, 'duplicate dataset digest');
  assert.deepEqual(Object.keys(row.arms), Object.keys(groups));
  assert.equal(row.oldCurve.length, settings.oldWindows);
  for (const [name, arm] of Object.entries(row.arms)) {
    assert.equal(arm.task, groups[name]);
    const counterpart = row.arms[arm.joint ? `sequentialA${arm.task}` : `jointA${arm.task}`];
    assert.deepEqual(arm.budget, counterpart.budget, `unmatched training data or budget for ${name}`);
    assert.deepEqual([arm.budget.A, arm.budget.next, arm.budget.updates, arm.budget.work],
      [settings.oldEpisodes, settings.newEpisodes, settings.updates, settings.updates * episodeWork(settings.H, true)]);
    assert.deepEqual(arm.curve.map(p => p.window), sequence(settings.totalWindows).map(i => i + 1));
    assert.deepEqual(arm.scores.map(p => p.window), settings.evalWindows);
    assert.deepEqual(Object.keys(arm.models).map(Number), settings.evalWindows);
    assert(Object.values(arm.models).every(model => model.activeNeurons === settings.H));
    assert.deepEqual(arm.models[0], row.initial);
    assert.deepEqual(arm.diagnostics.map(p => p.window), settings.diagnosticWindows);
    assert(arm.diagnostics.every(p => p.ticks.every((t, i) => t.tick === i) && p.ticks.length === settings.ticks));
    if (!arm.joint) {
      assert.deepEqual(arm.models[settings.oldWindows], row.oldFinal);
      assert.deepEqual(arm.curve.map(p => p.dataHash), [...row.dataHashes.training.A, ...row.dataHashes.training[arm.task]]);
    }
  }
  assert.deepEqual(row.arms.jointAC.budget.episodeHashes.A, row.arms.jointAB.budget.episodeHashes.A);
  assert.equal(row.arms.sequentialAC.budget.episodeHashes.A, row.arms.sequentialAB.budget.episodeHashes.A);
  assert(!JSON.stringify(row).includes(':null'), 'non-finite value or unexpected null in seed record');
}

function workerSeed(seed, active) {
  return new Promise((resolve, reject) => {
    const worker = new Worker(__filename, { workerData: seed });
    active.add(worker);
    worker.once('message', resolve);
    worker.once('error', reject);
    worker.once('exit', code => {
      active.delete(worker);
      reject(new Error(`seed ${seed} exited without result (code ${code})`));
    });
  });
}

async function run(directory, stage, workers) {
  const parent = path.dirname(directory);
  fs.mkdirSync(parent, { recursive: true });
  assert(!fs.existsSync(directory), `output already exists: ${directory}`);
  const protocol = protocolFor(stage, workers, historicSeeds(directory));
  fs.mkdirSync(directory);
  const protocolFile = path.join(directory, 'protocol.json');
  save(protocolFile, protocol);
  const { seedList: seeds } = protocol;
  const usedStreams = new Set(seeds);
  const rows = new Array(seeds.length);
  const active = new Set();
  let next = 0, completed = 0;
  let failure = null;
  try {
    await Promise.all(Array.from({ length: Math.min(workers, seeds.length) }, async () => {
      while (!failure && next < rows.length) {
        const index = next++;
        try {
          const row = await workerSeed(seeds[index], active);
          if (failure) return;
          auditRow(row, seeds[index], usedStreams);
          save(seedFile(directory, row.seed), row);
          rows[index] = row;
          console.log(`${++completed}/${rows.length} seed ${row.seed}`);
        } catch (error) {
          if (!failure) {
            failure = error;
            await Promise.allSettled([...active].map(worker => worker.terminate()));
          }
        }
      }
    }));
    if (failure) throw failure;
    assert.deepEqual(protocol.sourceHashes, sourceHashes(), 'source changed during the experiment');
    const summary = summarize(rows, stage);
    save(path.join(directory, 'summary.json'), { ...summary, protocolHash: sha(protocolFile) });
    fs.writeFileSync(path.join(directory, 'report.zh-CN.md'), report(summary), { flag: 'wx' });
  } catch (error) {
    save(path.join(directory, 'error.json'), { message: error.message, stack: error.stack, completed });
    throw error;
  }
}

function review(directory) {
  const protocolFile = path.join(directory, 'protocol.json');
  const protocol = load(protocolFile);
  assert(['smoke', 'development'].includes(protocol.stage));
  assert.equal(protocol.version, VERSION);
  assert.deepEqual(protocol.seedList, seedList(protocol.stage));
  assert.deepEqual(protocol.sourceHashes, sourceHashes());
  assert.deepEqual(protocol.settings, settings);
  assert.deepEqual(protocol.groups, groups);
  const prior = new Set(historicSeeds(directory).seedList);
  assert(protocol.seedList.every(seed => !prior.has(seed)), '4F seed matches an archived run');
  const rows = protocol.seedList.map(seed => load(seedFile(directory, seed)));
  assert.equal(fs.readdirSync(directory).filter(file => /^seed-\d+\.json$/.test(file)).length, rows.length);
  const streams = new Set(protocol.seedList);
  rows.forEach((row, index) => auditRow(row, protocol.seedList[index], streams));
  const summary = summarize(rows, protocol.stage);
  const summaryFile = path.join(directory, 'summary.json');
  assert.deepEqual(load(summaryFile), { ...summary, protocolHash: sha(protocolFile) });
  assert.equal(fs.readFileSync(path.join(directory, 'report.zh-CN.md'), 'utf8'), report(summary));
  const replayed = rows[0];
  assert.deepEqual(runSeed(replayed.seed), replayed, `replay diverged on seed ${replayed.seed}`);
  const result = { reviewed: rows.length, uniqueRandomStreams: streams.size - rows.length,
    replayedSeed: replayed.seed, replayedGroups: Object.keys(groups), replayMatched: true,
    protocolHash: sha(protocolFile), summaryHash: sha(summaryFile) };
  const resultFile = path.join(directory, 'review.json');
  if (fs.existsSync(resultFile)) assert.deepEqual(load(resultFile), result);
  else save(resultFile, result);
  console.log(JSON.stringify(result));
}

function exportTrace(directory, { seed, group, window, output }) {
  const protocol = load(path.join(directory, 'protocol.json'));
  assert.deepEqual(protocol.sourceHashes, sourceHashes());
  assert(protocol.seedList.includes(seed) && Object.hasOwn(groups, group) && settings.diagnosticWindows.includes(window));
  assert(output, '--trace requires --output <new JSON file>');
  const { DifferentiationPredictor } = require('./route_differentiation_model');
  const row = load(seedFile(directory, seed));
  const snapshot = row.arms[group].models[window];
  const model = Object.assign(Object.create(DifferentiationPredictor.prototype), snapshot);
  const { fit, test, shuffledLabels } = diagnosticsData(streamBook(seed).stream);
  const task = groups[group];
  assert.equal(digest(fit), row.dataHashes.diagnostic.fit);
  assert.equal(digest(test), row.dataHashes.diagnostic.test);
  save(output, { seed, group, task, window, sideOrder: ['A', task], tickCount: settings.ticks,
    fit: tracePairs(model, fit, task), test: tracePairs(model, test, task), shuffledLabels });
}

async function main() {
  const { values } = parseArgs({ options: { output: { type: 'string' }, workers: { type: 'string', default: '1' },
    smoke: { type: 'boolean' }, review: { type: 'string' }, trace: { type: 'string' }, seed: { type: 'string' },
    group: { type: 'string' }, window: { type: 'string' } } });
  assert(!(values.review && (values.output || values.trace || values.smoke)));
  if (values.review) review(path.resolve(values.review));
  else if (values.trace) exportTrace(path.resolve(values.trace), { ...values, seed: Number(values.seed), window: Number(values.window) });
  else {
    assert(values.output, 'use --output <new run directory> or --review <run directory>');
    const workers = Number(values.workers);
    assert(Number.isSafeInteger(workers) && workers > 0, '--workers must be a positive integer');
    await run(path.resolve(values.output), values.smoke ? 'smoke' : 'development', workers);
  }
}

if (!isMainThread && require.main === module) {
  parentPort.postMessage(runSeed(workerData));
  parentPort.close();
} else if (require.main === module) main().catch(error => { console.error(error); process.exitCode = 1; });
