'use strict';

const assert = require('node:assert/strict');
const crypto = require('node:crypto');
const fs = require('node:fs');
const path = require('node:path');
const { parseArgs } = require('node:util');
const { fork: spawnWorker } = require('node:child_process');
const { VERSION, COUNTS, C, PRIMARY, SMOKE_SETTINGS, grid, seeds, separation, calibrationA, calibrationTasks, develop } = require('./route_differentiation_core');
const { calibrationSummary, developmentSummary } = require('./route_differentiation_analysis');
const { report } = require('./route_differentiation_report');

const SOURCES = ['experiment_4_functional_differentiation.md', 'route_differentiation_experiment.js',
  'route_differentiation_core.js', 'route_differentiation_model.js', 'route_differentiation_analysis.js',
  'route_differentiation_report.js', 'review_route_differentiation.js', 'test_route_differentiation.js',
  'route_growth_study.js', 'route_growth_trial.js', 'growth_controller.js', 'residual_growth.js', 'ten_neuron_context_experiment.js'];
const sha = file => crypto.createHash('sha256').update(fs.readFileSync(file)).digest('hex');
const sourceHashes = () => Object.fromEntries(SOURCES.map(file => [file, sha(path.join(__dirname, file))]));
const load = file => JSON.parse(fs.readFileSync(file, 'utf8').replace(/^\uFEFF/, ''));
const save = (file, value) => fs.writeFileSync(file, `${JSON.stringify(value, null, 2)}\n`, { flag: 'wx' });
const seedFile = (directory, seed) => path.join(directory, `seed-${seed}.json`);

function historicSeeds() {
  const collected = new Set();
  let manifests = 0;
  const add = seed => {
    if (Number.isInteger(seed) && seed > 0 && seed <= 0xffffffff) collected.add(seed);
  };
  const collect = value => {
    if (!value || typeof value !== 'object') return;
    for (const [key, item] of Object.entries(value)) {
      if (/^(seed|randomSeed|baseSeed)$/i.test(key)) add(item);
      if (/^(seedList|seeds|calibration|evaluation|development|evaluationSeeds|calibrationSeeds)$/i.test(key) && Array.isArray(item)) item.forEach(add);
      collect(item);
    }
  };
  const walk = directory => {
    const protocol = path.join(directory, 'protocol.json');
    if (fs.existsSync(protocol) && load(protocol).version === VERSION) return;
    for (const entry of fs.readdirSync(directory, { withFileTypes: true })) {
      if (entry.isSymbolicLink() || entry.name === 'browser-qa-profile' || /^4d-v1-/i.test(entry.name)) continue;
      const named = /^(?:seed-)?([0-9]+)(?:\.json)?$/.exec(entry.name);
      if (named && (entry.isDirectory() || entry.name.endsWith('.json'))) add(Number(named[1]));
      const file = path.join(directory, entry.name);
      if (entry.isDirectory()) walk(file);
      else if (/^(protocol|summary|manifest)\.json$/i.test(entry.name)) {
        const manifest = load(file);
        if (manifest.version === VERSION) continue;
        collect(manifest);
        manifests++;
      }
    }
  };
  walk(path.join(__dirname, 'runs'));
  collect(load(path.join(__dirname, 'predictive_growth_results.json')));
  return { count: collected.size, manifests, seeds: [...collected].sort((a, b) => a - b) };
}

function seedAudit(stage) {
  const prior = historicSeeds();
  const through = Object.keys(COUNTS).slice(0, Object.keys(COUNTS).indexOf(stage) + 1);
  const planned = through.flatMap(seeds);
  assert.equal(planned.length, new Set(planned).size, 'duplicate 4D experiment seed');
  const historic = new Set(prior.seeds);
  assert(planned.every(seed => !historic.has(seed)), '4D seed collides with historical run');
  return { historyCount: prior.count, historicalManifests: prior.manifests, historicalSeedsSHA: hashList(prior.seeds),
    auditedStages: through, plannedCount: planned.length };
}

const hashList = list => crypto.createHash('sha256').update(JSON.stringify(list)).digest('hex');

function validateSelection(file, hashes) {
  assert(file, 'development requires --selection');
  const selection = load(file);
  assert(selection.version === VERSION && selection.selected && selection.stage === 'calibration', 'calibration did not pass');
  assert.deepEqual(selection.sourceHashes, hashes);
  assert.equal(selection.analysisHash, hashes['route_differentiation_analysis.js']);
  assert.deepEqual(selection.constants, C);
  assert.deepEqual(selection.primary, PRIMARY);
  const directory = path.dirname(file);
  const protocol = load(path.join(directory, 'protocol.json'));
  assert.deepEqual(protocol.seedList, seeds('calibration'));
  assert.deepEqual(protocol.sourceHashes, hashes);
  assert.equal(protocol.stage, 'calibration');
  const rows = protocol.seedList.map(seed => load(seedFile(directory, seed)));
  const recomputed = calibrationSummary(rows);
  assert.deepEqual(recomputed, selection.calibration);
  assert.deepEqual(recomputed.selected, selection.selected);
  assert.equal(selection.protocolHash, sha(path.join(directory, 'protocol.json')));
  assert.equal(selection.summaryHash, sha(path.join(directory, 'summary.json')));
  return selection;
}

function execute(job) {
  switch (job.phase) {
    case 'calibration-A': return calibrationA(job.seed);
    case 'calibration-tasks': return calibrationTasks(job.row, job.eligible);
    default: return develop(job.seed, job.settings);
  }
}

async function runWorkers(jobs, count, onDone) {
  let next = 0;
  let done = 0;
  const rows = Array(jobs.length);
  // The historical study registers an IPC listener whenever imported in a Worker thread.
  const workers = Array.from({ length: Math.min(jobs.length, count) }, () =>
    spawnWorker(__filename, ['--internal-worker'], { serialization: 'advanced', windowsHide: true }));
  try {
    await Promise.all(workers.map(worker => new Promise((resolve, reject) => {
      let index;
      function send() {
        index = next++;
        if (index >= jobs.length) resolve();
        else worker.send(jobs[index], error => { if (error) reject(error); });
      }
      worker.on('error', reject);
      worker.on('exit', code => reject(new Error(`worker exited (${code})`)));
      worker.on('message', ({ row, error }) => {
        const job = jobs[index];
        if (error) { reject(new Error(`${job.phase}, seed ${job.seed}\n${error}`)); return; }
        try {
          assert.equal(row.seed, job.seed);
          onDone(row);
          rows[index] = row;
          console.log(`${job.phase} ${++done}/${jobs.length} seed ${row.seed}`);
          send();
        } catch (failure) { reject(failure); }
      });
      send();
    })));
  } finally {
    await Promise.all(workers.map(worker => {
      if (worker.exitCode !== null || worker.signalCode !== null) return Promise.resolve();
      return new Promise(resolve => {
        worker.once('exit', resolve);
        worker.kill();
      });
    }));
  }
  return rows;
}

async function main() {
  const { values } = parseArgs({ options: { stage: { type: 'string' }, workers: { type: 'string', default: '1' },
    output: { type: 'string' }, selection: { type: 'string' } } });
  const { stage } = values;
  assert(Object.hasOwn(COUNTS, stage) && values.output, 'supply --stage smoke|calibration|development --output <new directory>');
  const workers = Number(values.workers);
  assert(Number.isSafeInteger(workers) && workers > 0);
  assert(stage === 'development' || !values.selection);
  const hashes = sourceHashes();
  const selectionFile = values.selection && path.resolve(values.selection);
  const selection = stage === 'development' ? validateSelection(selectionFile, hashes) : null;
  const audit = seedAudit(stage);
  const output = path.resolve(values.output);
  const seedList = seeds(stage);
  const settings = selection?.selected ?? (stage === 'smoke' ? SMOKE_SETTINGS : null);
  const protocol = { version: VERSION, stage, constants: C, primary: PRIMARY, seedList, seedAudit: audit, workers,
    settings, sourceHashes: hashes, node: process.version, qualification: 'all three independent A checks; fixed 120 windows',
    calibration: '>=18/20 stable plus four task gates, first passing by H, eta, q; K and F only',
    development: 'all 40 run; >=36 stable plus reproduction of all four task gates for mechanism decision',
    cueSeparation: C.qs.map(q => ({ q, ...separation(q) })),
    budget: { unit: 'estimated arithmetic/comparison work', training: 'episodeWork(width,true)',
      limit: '64*60*episodeWork(H,true)', growth: 'parameterCount(H+1); copy also +6H+2(H+1+3)',
      diagnosis: 'separate forward work, includes checking restoration' },
    ...(selection ? { selection: { file: path.relative(output, selectionFile), hash: sha(selectionFile) } } : {}) };
  fs.mkdirSync(path.dirname(output), { recursive: true });
  fs.mkdirSync(output);
  save(path.join(output, 'protocol.json'), protocol);
  try {
    let summary;
    if (stage === 'calibration') {
      const aRows = await runWorkers(seedList.map(seed => ({ phase: 'calibration-A', seed })), workers,
        row => save(path.join(output, `A-${row.seed}.json`), row));
      const eligible = grid().flatMap((_, i) => aRows.filter(row => row.pretraining[i].stable).length >= C.calibrationStable ? [i] : []);
      console.log(`A stable counts: ${grid().map((_, i) => aRows.filter(row => row.pretraining[i].stable).length).join(', ')}; eligible indices: ${eligible}`);
      const rows = eligible.length ? await runWorkers(aRows.map(row => ({ phase: 'calibration-tasks', seed: row.seed, row, eligible })),
        workers, row => save(seedFile(output, row.seed), row)) : aRows;
      if (!eligible.length) rows.forEach(row => save(seedFile(output, row.seed), row));
      summary = calibrationSummary(rows);
    } else {
      const rows = await runWorkers(seedList.map(seed => ({ phase: stage, seed, settings })), workers,
        row => save(seedFile(output, row.seed), row));
      summary = developmentSummary(rows, stage);
    }
    save(path.join(output, 'summary.json'), summary);
    if (stage === 'calibration') save(path.join(output, 'selection.json'), {
      version: VERSION, stage, selected: summary.selected, reason: summary.decision, constants: C, primary: PRIMARY,
      analysisHash: hashes['route_differentiation_analysis.js'], sourceHashes: hashes, calibration: summary,
      protocolHash: sha(path.join(output, 'protocol.json')), summaryHash: sha(path.join(output, 'summary.json')),
    });
    fs.writeFileSync(path.join(output, 'report.zh-CN.md'), report(summary, protocol), { flag: 'wx' });
    console.log(JSON.stringify(summary.decision));
  } catch (error) {
    save(path.join(output, 'error.json'), { message: error.message, stack: error.stack });
    throw error;
  }
}

if (require.main === module) {
  if (process.send && process.argv[2] === '--internal-worker') process.on('message', job => {
    try { process.send({ row: execute(job) }); }
    catch (error) { process.send({ error: error.stack }); }
  });
  else main().catch(error => { console.error(error); process.exitCode = 1; });
}

module.exports = { sha, sourceHashes, seedAudit, load, save, seedFile, validateSelection };
