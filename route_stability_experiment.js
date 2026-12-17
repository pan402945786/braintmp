'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { parseArgs } = require('node:util');
const { isMainThread, parentPort, Worker, workerData } = require('node:worker_threads');
const { C, dataset, digest } = require('./route_differentiation_core');
const { DifferentiationPredictor, score } = require('./route_differentiation_model');
const { seedFor, feedWindow } = require('./route_growth_trial');
const { sha, load, save, seedFile } = require('./route_differentiation_experiment');

const VERSION = '4E:v1';
const settings = {
  task: 'A', H: 4, eta: 0.015, q: 0.60, noise: 0.04, growth: false,
  seedCount: 40, stableRequired: 36, trainSize: 60, checkSize: 200,
  accuracy: 0.98, loss: 0.08, plateauCenter: 17 / 22, plateauTolerance: 0.005,
};
const checkpoints = { 120: [112, 116, 120], 240: [232, 236, 240] };
const sources = ['experiment_4e_stability.md', 'route_stability_experiment.js', 'route_differentiation_core.js',
  'route_differentiation_model.js', 'route_differentiation_experiment.js', 'route_differentiation_analysis.js',
  'route_differentiation_report.js', 'route_growth_trial.js', 'route_growth_study.js', 'ten_neuron_context_experiment.js',
  'residual_growth.js', 'growth_controller.js'];
const sourceHashes = () => Object.fromEntries(sources.map(file => [file, sha(path.join(__dirname, file))]));
const seedList = () => Array.from({ length: settings.seedCount }, (_, i) => seedFor(20261214, `${VERSION}:${i}`));
const passes = p => p.accuracy >= settings.accuracy && p.loss <= settings.loss;
const nearPlateau = p => Math.abs(p.accuracy - settings.plateauCenter) <= settings.plateauTolerance;

function historicSeeds(excludedDirectory) {
  const found = new Set();
  let manifests = 0;
  const seedKey = /^(seed|randomSeed|baseSeed|seedList|seeds|calibration|evaluation|development|evaluationSeeds|calibrationSeeds)$/i;
  function add(seed) {
    if (Number.isInteger(seed) && seed > 0 && seed <= 0xffffffff) found.add(seed);
  }
  function collect(value) {
    if (!value || typeof value !== 'object') return;
    if (Array.isArray(value)) {
      value.forEach(collect);
      return;
    }
    for (const [key, item] of Object.entries(value)) {
      if (seedKey.test(key)) Array.isArray(item) ? item.forEach(add) : add(item);
      collect(item);
    }
  }
  function walk(dir) {
    if (dir === excludedDirectory) return;
    for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
      if (entry.isSymbolicLink() || entry.name === 'browser-qa-profile') continue;
      const file = path.join(dir, entry.name);
      const match = /^(?:seed-|A-)?(\d+)(?:\.json)?$/.exec(entry.name);
      if (match && (entry.isDirectory() || entry.name.endsWith('.json'))) add(Number(match[1]));
      if (entry.isDirectory()) walk(file);
      else if (/^(protocol|summary|manifest|selection)\.json$/i.test(entry.name)) {
        collect(load(file));
        manifests++;
      }
    }
  }
  walk(path.join(__dirname, 'runs'));
  collect(load(path.join(__dirname, 'predictive_growth_results.json')));
  return { manifests, seeds: [...found].sort((a, b) => a - b) };
}

function runSeed(seed, stop = 240) {
  assert(Object.hasOwn(checkpoints, stop));
  assert.equal(settings.noise, C.noise);
  const streams = {};
  const usedStreams = new Set();
  function stream(key) {
    assert(!Object.hasOwn(streams, key), `reused stream name: ${key}`);
    const value = seedFor(seed, `${VERSION}:${key}`);
    assert(!usedStreams.has(value), `stream collision: ${seed}, ${key}`);
    usedStreams.add(value);
    streams[key] = value;
    return value;
  }
  const model = new DifferentiationPredictor(settings.H, stream('initialization'));
  const row = { seed, streams, initial: structuredClone(model), curve: [], checks: [], models: {} };
  const checkWindows = new Set(Object.values(checkpoints).flat());
  const dataHashes = new Set();
  function freshData(purpose, size) {
    const episodes = dataset(stream, purpose, settings.task, size, settings.q);
    const dataHash = digest(episodes);
    assert(!dataHashes.has(dataHash), `reused data: ${seed}, ${purpose}`);
    dataHashes.add(dataHash);
    return { episodes, dataHash };
  }
  for (let window = 1; window <= stop; window++) {
    const train = freshData(`train:old:${window}`, settings.trainSize);
    row.curve.push({ window, dataHash: train.dataHash, ...feedWindow(model, train.episodes, settings.eta) });
    assert.equal(model.activeNeurons, settings.H);
    if (checkWindows.has(window)) {
      const check = freshData(`qualification:${window}`, settings.checkSize);
      row.checks.push({ window, dataHash: check.dataHash, ...score(model, check.episodes) });
    }
    if (Object.hasOwn(checkpoints, window)) row.models[window] = structuredClone(model);
  }
  return row;
}

function summarize(rows) {
  const transitions = { stableBoth: [], recovered: [], regressed: [], unstableBoth: [] };
  const groups = {};
  for (const [end, windows] of Object.entries(checkpoints)) {
    const metrics = rows.map(row => ({ seed: row.seed, points: row.checks.filter(p => windows.includes(p.window)) }));
    metrics.forEach(({ points }) => assert.deepEqual(points.map(p => p.window), windows));
    const ids = predicate => metrics.filter(predicate).map(row => row.seed);
    const stable = ids(({ points }) => points.every(passes));
    groups[end] = {
      stable, metTarget: stable.length >= settings.stableRequired,
      plateau: ids(({ points }) => points.every(nearPlateau)),
      terminalNearPlateau: ids(({ points }) => nearPlateau(points.at(-1))),
      singleCheckPasses: windows.map((window, i) => ({ window, count: ids(({ points }) => passes(points[i])).length })),
    };
  }
  const early = groups[120];
  const late = groups[240];
  for (const { seed } of rows) {
    const wasStable = early.stable.includes(seed);
    const isStable = late.stable.includes(seed);
    const category = wasStable ? (isStable ? 'stableBoth' : 'regressed') : (isStable ? 'recovered' : 'unstableBoth');
    transitions[category].push(seed);
  }
  return { version: VERSION, n: rows.length, groups, transitions,
    plateauTransitions: {
      persisted: early.plateau.filter(seed => late.plateau.includes(seed)),
      recovered: early.plateau.filter(seed => late.stable.includes(seed)),
      emerged: late.plateau.filter(seed => !early.plateau.includes(seed)),
    } };
}

function report(summary, rows) {
  const { n, groups, transitions, plateauTransitions } = summary;
  const early = groups[120];
  const late = groups[240];
  const stableBoth = transitions.stableBoth.length;
  const recovered = transitions.recovered.length;
  const regressed = transitions.regressed.length;
  const unstableBoth = transitions.unstableBoth.length;
  const describe = p => `${(100 * p.accuracy).toFixed(2)}% / ${p.loss.toFixed(5)}`;
  const exceptional = new Set([...transitions.recovered, ...transitions.regressed, ...transitions.unstableBoth]);
  return [
    '# 实验 4E｜任务 A 稳定性与训练停滞验证', '',
    `120 窗组有 **${early.stable.length}/${n}** 学稳，240 窗组有 **${late.stable.length}/${n}** 学稳。预设门槛为 ${settings.stableRequired}/${n}，两组分别${early.metTarget ? '达标' : '未达标'}、${late.metTarget ? '达标' : '未达标'}。`, '',
    `40 个新种子逐一配对。两组共用初始化和前 120 窗训练。宽度固定 H=4，学习率固定 0.015，训练任务为 A。学稳要求是在对应的三个独立检查点均达到准确率 ≥98% 和损失 ≤0.08 nat/拍。`, '',
    '| 120 窗状态 | 240 窗学稳 | 240 窗未学稳 |', '| --- | ---: | ---: |',
    `| 学稳 | ${stableBoth} | ${regressed} |`, `| 未学稳 | ${recovered} | ${unstableBoth} |`, '',
    `原本未学稳的种子中有 **${recovered}/${n - early.stable.length}** 在延长组学稳。原本学稳的种子中有 **${regressed}/${early.stable.length}** 在延长组失去资格。`, '',
    '| 指标 | 120 窗组 | 240 窗组 |', '| --- | ---: | ---: |',
    `| 三次检查分别达标的种子数 | ${early.singleCheckPasses.map(p => p.count).join(' / ')} | ${late.singleCheckPasses.map(p => p.count).join(' / ')} |`,
    `| 三次准确率均处于 77.27% 附近 | ${early.plateau.length}/${n} | ${late.plateau.length}/${n} |`,
    `| 终点准确率处于 77.27% 附近 | ${early.terminalNearPlateau.length}/${n} | ${late.terminalNearPlateau.length}/${n} |`, '',
    `停滞的描述性定义为准确率在 17/22 的 ±0.5 个百分点内。120 窗组的停滞种子中，${plateauTransitions.persisted.length} 个在延长组仍停滞，${plateauTransitions.recovered.length} 个学稳。240 窗组新增 ${plateauTransitions.emerged.length} 个符合停滞定义的种子。`, '',
    '## 至少一组未学稳的种子', '', '每格为延迟准确率 / nat/拍。', '',
    '| 种子 | 112 窗 | 116 窗 | 120 窗 | 232 窗 | 236 窗 | 240 窗 |', '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ...rows.filter(row => exceptional.has(row.seed)).map(row => `| ${row.seed} | ${row.checks.map(describe).join(' | ')} |`), '',
    '[锁定协议](protocol.json) · [汇总与种子清单](summary.json)', '',
  ].join('\n');
}

function workerFor(seed) {
  return new Promise((resolve, reject) => {
    const worker = new Worker(__filename, { workerData: seed });
    let row;
    worker.once('message', result => { row = result; });
    worker.once('error', reject);
    worker.once('exit', code => {
      if (code === 0 && row?.seed === seed) resolve(row);
      else reject(new Error(`seed ${seed}: worker exited with code ${code}`));
    });
  });
}

async function run(directory, workers) {
  const seeds = seedList();
  assert.equal(new Set(seeds).size, settings.seedCount);
  const history = historicSeeds(directory);
  const prior = new Set(history.seeds);
  assert(seeds.every(seed => !prior.has(seed)), '4E seeds overlap archived run seeds');
  fs.mkdirSync(path.dirname(directory), { recursive: true });
  fs.mkdirSync(directory);
  const protocolFile = path.join(directory, 'protocol.json');
  save(protocolFile, { version: VERSION, settings, checkpoints, seedList: seeds, node: process.version, workers,
    seedAudit: { manifests: history.manifests, count: prior.size, seedsHash: digest(history.seeds), overlap: 0 },
    sourceHashes: sourceHashes(), pairRule: 'one trajectory, snapshot at 120 and stop at 240',
    qualificationRule: 'all three independent checks must meet both inclusive thresholds',
    plateauRule: 'all three checks in the prespecified accuracy band; descriptive only',
    stopRule: 'all 40 trajectories run to exactly 240 windows, no outcome-dependent changes',
  });
  let next = 0;
  let completed = 0;
  let failure;
  const rows = new Array(seeds.length);
  await Promise.all(Array.from({ length: Math.min(workers, seeds.length) }, async () => {
    while (!failure && next < seeds.length) {
      const index = next++;
      try {
        const row = await workerFor(seeds[index]);
        save(seedFile(directory, row.seed), row);
        rows[index] = row;
        console.log(`${++completed}/${seeds.length} seed ${row.seed}`);
      } catch (error) {
        failure ??= error;
      }
    }
  }));
  if (failure) {
    save(path.join(directory, 'error.json'), { message: failure.message, stack: failure.stack });
    throw failure;
  }
  const summary = summarize(rows);
  fs.writeFileSync(path.join(directory, 'report.zh-CN.md'), report(summary, rows), { flag: 'wx' });
  save(path.join(directory, 'summary.json'), { ...summary, protocolHash: sha(protocolFile) });
}

function review(directory) {
  const protocolFile = path.join(directory, 'protocol.json');
  const protocol = load(protocolFile);
  assert.equal(protocol.version, VERSION);
  assert.deepEqual(protocol.settings, settings);
  assert.deepEqual(protocol.checkpoints, checkpoints);
  assert.deepEqual(protocol.sourceHashes, sourceHashes());
  assert.deepEqual(protocol.seedList, seedList());
  const archived = new Set(historicSeeds(directory).seeds);
  assert(protocol.seedList.every(seed => !archived.has(seed)));
  const rows = protocol.seedList.map(seed => load(seedFile(directory, seed)));
  const files = fs.readdirSync(directory).filter(file => /^seed-\d+\.json$/.test(file));
  assert.equal(files.length, settings.seedCount);
  for (const [i, row] of rows.entries()) {
    assert.equal(row.seed, protocol.seedList[i]);
    assert.deepEqual(row.curve.map(p => p.window), Array.from({ length: 240 }, (_, j) => j + 1));
    assert.deepEqual(row.checks.map(p => p.window), Object.values(checkpoints).flat());
    assert.deepEqual(Object.keys(row.models), Object.keys(checkpoints));
    assert([row.initial, ...Object.values(row.models)].every(model => model.activeNeurons === settings.H));
    const allData = [...row.curve, ...row.checks];
    assert.equal(new Set(allData.map(p => p.dataHash)).size, allData.length);
    assert.equal(Object.keys(row.streams).length, 1 + 2 * allData.length);
    assert.equal(new Set(Object.values(row.streams)).size, Object.keys(row.streams).length);
    for (const [key, value] of Object.entries(row.streams)) assert.equal(value, seedFor(row.seed, `${VERSION}:${key}`));
  }
  const summary = summarize(rows);
  assert.deepEqual(load(path.join(directory, 'summary.json')), { ...summary, protocolHash: sha(protocolFile) });
  const replayed = [rows[0], rows.find(row => summary.groups[120].plateau.includes(row.seed))].filter(Boolean);
  for (const row of new Set(replayed)) {
    assert.deepEqual(runSeed(row.seed), row);
    const short = runSeed(row.seed, 120);
    assert.deepEqual(short.initial, row.initial);
    assert.deepEqual(short.models[120], row.models[120]);
    assert.deepEqual(short.curve, row.curve.slice(0, 120));
    assert.deepEqual(short.checks, row.checks.slice(0, 3));
  }
  const result = { reviewed: rows.length, replayedSeedList: [...new Set(replayed)].map(row => row.seed),
    identical120WindowReplay: true, protocolHash: sha(protocolFile), summaryHash: sha(path.join(directory, 'summary.json')) };
  const file = path.join(directory, 'review.json');
  if (fs.existsSync(file)) assert.deepEqual(load(file), result);
  else save(file, result);
  console.log(JSON.stringify(result));
}

async function main() {
  const { values } = parseArgs({ options: { output: { type: 'string' }, workers: { type: 'string', default: '1' },
    review: { type: 'string' } } });
  assert(Boolean(values.output) !== Boolean(values.review), 'use --output <new directory> or --review <run directory>');
  if (values.review) review(path.resolve(values.review));
  else {
    const workers = Number(values.workers);
    assert(Number.isSafeInteger(workers) && workers > 0, '--workers must be a positive integer');
    await run(path.resolve(values.output), workers);
  }
}

if (!isMainThread) {
  // Imported training modules also listen on this port. Close it after sending our only result.
  parentPort.postMessage(runSeed(workerData));
  parentPort.close();
}
else if (require.main === module) main().catch(error => { console.error(error); process.exitCode = 1; });
