'use strict';

const assert = require('node:assert/strict');
const crypto = require('node:crypto');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { parseArgs } = require('node:util');
const { isMainThread, parentPort, Worker } = require('node:worker_threads');
const { RecurrentPredictor, RNG, makeEpisode } = require('./ten_neuron_context_experiment');
const { PARAMETERS, makeGrowthController } = require('./growth_controller');

const SETTINGS = Object.freeze({ epochs: 180, trainSize: 60, evaluationSize: 200, learningRate: 0.015 });
const FIXED_WIDTHS = [2, 3, 4, 5, 6, 7, 8, 9, 10];
const SOURCE_FILES = ['route_growth_study.js', 'growth_controller.js', 'ten_neuron_context_experiment.js'];
const TICKS = 12;
const DELAYED_TICKS = TICKS - 1;

function streamSeed(base, stream) {
  const hash = crypto.createHash('sha256').update(`${base}:${stream}`).digest();
  return hash.readUInt32LE(0) || 1;
}

function createDataset(seed, size, scenario = 'standard') {
  const contexts = scenario === 'simple' ? 2 : 5;
  assert.equal(size % contexts, 0);
  const rng = new RNG(streamSeed(seed, 'inputs'));
  const labels = new RNG(streamSeed(seed, 'labels'));
  const order = Array.from({ length: size }, (_, i) => i % contexts);
  for (let i = size - 1; i > 0; i--) {
    const j = rng.int(0, i);
    [order[i], order[j]] = [order[j], order[i]];
  }
  return order.map((context) => {
    const episode = makeEpisode(rng, context, scenario === 'simple' ? 0 : 0.04);
    if (scenario === 'noise') episode.targets = Array.from({ length: TICKS }, () => labels.int(0, 2));
    return episode;
  });
}

function datasets(seed, scenario, evaluationSize) {
  return {
    train: createDataset(streamSeed(seed, 'training'), SETTINGS.trainSize, scenario),
    control: createDataset(streamSeed(seed, 'historical-controller-only'), 80, scenario),
    evaluation: createDataset(streamSeed(seed, 'held-out-development'), evaluationSize, scenario),
  };
}

function parameterCount(width) {
  return width * width + 9 * width + 3;
}

// Estimated weighted arithmetic and comparison counts for the loops that run at each width.
// Allocation, pseudorandom draws and diagnostic logging are reflected only in wall-clock time.
function forwardWork(width) {
  return TICKS * (2 * (width * width + 8 * width) + width + 15);
}

function episodeWork(width, monitors = false) {
  const backward = TICKS * (2 * width * width + 24 * width + 9) + (TICKS - 1) * 2 * width * width;
  const update = 2 * parameterCount(width);
  return forwardWork(width) + backward + update + (monitors ? 3 * DELAYED_TICKS : 0);
}

function train({ seed, method, width = 2, data, settings = SETTINGS, budget, schedule, diagnostics = false, freshEpisodes = false }) {
  const { epochs, learningRate } = settings;
  const model = new RecurrentPredictor(width, streamSeed(seed, 'initialization'));
  const fixed = method === 'fixed';
  const old = method === 'Old';
  const monitored = !fixed && !old && method !== 'T';
  const controller = fixed ? null : makeGrowthController(method, { epochs, schedule });
  const history = [];
  const structure = [];
  let work = 0;
  let episodes = 0;
  let matched;
  let trainMs = 0;
  const snapshot = () => ({ model: structuredClone(model), work, episodes });

  for (let epoch = 1; epoch <= epochs; epoch++) {
    const started = performance.now();
    const widthBefore = model.activeNeurons;
    const perEpisode = episodeWork(widthBefore, monitored);
    const observations = { delayedLoss: 0, delayedCorrect: 0 };
    const windowSize = freshEpisodes ? settings.trainSize : data.train.length;
    const offset = freshEpisodes ? (epoch - 1) * windowSize : 0;
    let loss = 0;
    for (let index = 0; index < windowSize; index++) {
      if (budget !== undefined && !matched && work + perEpisode > budget) matched = snapshot();
      const instrument = diagnostics && index === windowSize - 1;
      loss += model.trainEpisode(data.train[offset + index], learningRate, monitored || instrument ? observations : null, instrument);
      work += perEpisode;
      episodes++;
    }
    let observed = {
      loss: loss / windowSize,
      delayedLoss: monitored ? observations.delayedLoss / (windowSize * DELAYED_TICKS) : null,
      delayedAccuracy: monitored ? observations.delayedCorrect / (windowSize * DELAYED_TICKS) : null,
    };
    if (controller) {
      if (old) {
        const evaluationWork = data.control.length * (forwardWork(widthBefore) + 5 * TICKS);
        if (budget !== undefined && !matched && work + evaluationWork > budget) matched = snapshot();
        observed = model.evaluate(data.control, false, true);
        work += evaluationWork;
      }
      const decision = controller(epoch, widthBefore, observed);
      const overhead = decision.work + (decision.grow ? parameterCount(widthBefore + 1) - parameterCount(widthBefore) : 0);
      if (budget !== undefined && !matched && work + overhead > budget) matched = snapshot();
      work += overhead;
      if (decision.grow) model.grow(streamSeed(seed, `birth:${epoch}`));
      if (decision.events.length) {
        structure.push({ epoch, episodes, work, widthBefore, widthAfter: model.activeNeurons, ...decision, ...observed });
      }
    }
    trainMs += performance.now() - started;
    if (!Number.isFinite(loss)) throw new Error(`Non-finite training loss in ${method}, seed ${seed}, epoch ${epoch}`);
    if (diagnostics) {
      history.push({ epoch, episodes, work, width: model.activeNeurons, ...observed,
        gradientNorm: observations.gradientNorm, saturation: observations.saturation,
        evaluation: model.evaluate(data.evaluation, false, true) });
    }
  }

  const count = parameterCount(model.activeNeurons);
  const result = {
    method, width: model.activeNeurons, parameters: count, parametersFloat32Bytes: count * 4,
    serializedModelBytes: Buffer.byteLength(JSON.stringify(model)),
    episodes, work, trainMs, evaluation: model.evaluate(data.evaluation, false, true), structure, history,
  };
  if (budget !== undefined) {
    const state = matched || snapshot();
    const restored = Object.assign(Object.create(RecurrentPredictor.prototype), state.model);
    result.matched = { work: state.work, episodes: state.episodes, width: restored.activeNeurons,
      evaluation: restored.evaluate(data.evaluation, false, true) };
  }
  if (fixed && width === 10 && diagnostics) {
    const rng = new RNG(streamSeed(seed, 'mismatch'));
    const cues = data.evaluation.map((episode) => episode.inputs[0]);
    for (let i = cues.length - 1; i > 0; i--) {
      const j = rng.int(0, i);
      [cues[i], cues[j]] = [cues[j], cues[i]];
    }
    const mismatch = data.evaluation.map((episode, i) => ({
      ...episode, inputs: [cues[i], ...episode.inputs.slice(1)],
    }));
    result.negativeControls = {
      resetMemory: model.evaluate(data.evaluation, true, true),
      mismatch: model.evaluate(mismatch, false, true),
    };
  }
  return result;
}

function runJob({ stage, seed, evaluationSize, budget, schedule, diagnostics }) {
  const data = datasets(seed, 'standard', evaluationSize);
  const run = (options) => train({ seed, data, ...options });
  if (stage === 'widths') {
    const widths = FIXED_WIDTHS.map((width) => run({ method: 'fixed', width, budget, diagnostics: true }));
    const tuning = [];
    if (diagnostics) {
      for (const width of [2, 5, 10]) {
        for (const learningRate of [0.0075, 0.03]) {
          tuning.push({ learningRate, epochs: SETTINGS.epochs,
            ...run({ method: 'fixed', width, settings: { ...SETTINGS, learningRate } }) });
        }
        tuning.push({ learningRate: SETTINGS.learningRate, epochs: 2 * SETTINGS.epochs,
          ...run({ method: 'fixed', width, settings: { ...SETTINGS, epochs: 2 * SETTINGS.epochs } }) });
      }
    }
    return { seed, widths, tuning };
  }
  if (stage === 'growth') {
    const main = ['Old', 'P', 'S', 'D'].map((method) => run({ method, budget, diagnostics: true }));
    const stress = {};
    if (diagnostics) {
      for (const scenario of ['simple', 'noise']) {
        const scenarioData = datasets(seed, scenario, evaluationSize);
        if (scenario === 'noise') {
          scenarioData.train = createDataset(streamSeed(seed, 'fresh-noise-stream'), SETTINGS.trainSize * SETTINGS.epochs, scenario);
        }
        stress[scenario] = ['fixed', 'P', 'S', 'D'].map((method) => train({
          seed, method, data: scenarioData, freshEpisodes: scenario === 'noise',
        }));
      }
    }
    return { seed, main, stress };
  }
  return { seed, scheduled: run({ method: 'T', budget, schedule, diagnostics: true }) };
}

const mean = (values) => values.reduce((sum, value) => sum + value, 0) / values.length;
function quantile(sorted, q) {
  const position = (sorted.length - 1) * q;
  const lower = Math.floor(position);
  return sorted[lower] + (position - lower) * (sorted[Math.ceil(position)] - sorted[lower]);
}
function interval(values, seed) {
  const rng = new RNG(seed);
  const simulations = Array.from({ length: 10000 }, () => {
    let sum = 0;
    for (let i = 0; i < values.length; i++) sum += values[rng.int(0, values.length - 1)];
    return sum / values.length;
  }).sort((a, b) => a - b);
  return { mean: mean(values), median: quantile(values.slice().sort((a, b) => a - b), 0.5),
    interval95: [quantile(simulations, 0.025), quantile(simulations, 0.975)], values };
}

function summarize(rows) {
  const accuracy = rows.map((row) => row.evaluation.delayedAccuracy);
  return {
    meanAccuracy: mean(accuracy), meanLoss: mean(rows.map((row) => row.evaluation.delayedLoss)),
    attained95: accuracy.filter((value) => value >= 0.95).length,
    meanWidth: mean(rows.map((row) => row.width)), meanWork: mean(rows.map((row) => row.work)),
    maxWidthRuns: rows.filter((row) => row.width === 10).length,
    meanGrowEvents: mean(rows.map((row) => row.structure.filter((event) => event.grow).length)),
    growthAtTarget: rows.reduce((sum, row) => sum + row.structure.filter((event) => event.grow && event.atTarget).length, 0),
    growthWhilePaused: rows.reduce((sum, row) => sum + row.structure.filter((event) => event.grow && event.paused).length, 0),
    meanMatchedAccuracy: rows[0].matched ? mean(rows.map((row) => row.matched.evaluation.delayedAccuracy)) : null,
    meanMatchedEpisodes: rows[0].matched ? mean(rows.map((row) => row.matched.episodes)) : null,
  };
}

async function runStage(stage, jobs, workers, save) {
  if (workers === 1) return jobs.map((job) => {
    const result = runJob({ stage, ...job });
    save(stage, result);
    return result;
  });
  const results = new Array(jobs.length);
  let nextIndex = 0;
  await Promise.all(Array.from({ length: Math.min(workers, jobs.length) }, async () => {
    const worker = new Worker(__filename);
    try {
      while (nextIndex < jobs.length) {
        const index = nextIndex++;
        const result = await new Promise((resolve, reject) => {
          worker.once('message', (message) => {
            worker.off('error', reject);
            if (message.error) reject(new Error(message.error));
            else resolve(message.result);
          });
          worker.once('error', reject);
          worker.postMessage({ stage, ...jobs[index] });
        });
        results[index] = result;
        save(stage, result);
      }
    } finally {
      await worker.terminate();
    }
  }));
  return results;
}

async function main() {
  const { values } = parseArgs({ options: { profile: { type: 'string', default: 'development' },
    workers: { type: 'string', default: '1' }, output: { type: 'string' } } });
  const profile = values.profile;
  assert(['smoke', 'development'].includes(profile), 'Supported profiles: smoke, development');
  const count = profile === 'smoke' ? 3 : 10;
  const workers = Number(values.workers);
  assert(Number.isInteger(workers) && workers >= 1);
  const output = path.resolve(values.output || path.join(__dirname, 'runs', 'adaptive-growth', `${profile}-${Date.now()}`));
  fs.mkdirSync(path.dirname(output), { recursive: true });
  fs.mkdirSync(output);
  const seedList = Array.from({ length: count }, (_, i) => streamSeed(20261213, `${profile}:${i}`));
  // Use the preselected historical candidate F5 as a common work budget to avoid choosing a budget after seeing this run.
  const budget = SETTINGS.epochs * SETTINGS.trainSize * episodeWork(5);
  const write = (name, payload) => fs.writeFileSync(path.join(output, name), `${JSON.stringify(payload, null, 2)}\n`);
  write('protocol.json', { profile, seedList, settings: SETTINGS, controller: PARAMETERS, workers, budget,
    budgetBasis: '180 epochs at fixed width 5', node: process.version, cpu: os.cpus()[0].model,
    sourceHashes: Object.fromEntries(SOURCE_FILES.map((file) => [file, crypto.createHash('sha256').update(fs.readFileSync(path.join(__dirname, file))).digest('hex')])) });
  const save = (stage, result) => {
    write(`${stage}-${result.seed}.json`, result);
    console.log(`${stage} seed ${result.seed} complete`);
  };
  const jobs = seedList.map((seed) => ({ seed, evaluationSize: SETTINGS.evaluationSize, budget, diagnostics: profile === 'development' }));
  const widths = await runStage('widths', jobs, workers, save);
  const fixed = Object.fromEntries(FIXED_WIDTHS.map((width, i) => [width, summarize(widths.map((row) => row.widths[i]))]));
  const selectedFixed = FIXED_WIDTHS.find((width) => fixed[width].attained95 >= 0.8 * count) ?? null;
  const memoryDrop = mean(widths.map(({ widths: rows }) => rows.at(-1).evaluation.delayedAccuracy - rows.at(-1).negativeControls.resetMemory.delayedAccuracy));
  const mismatchDrop = mean(widths.map(({ widths: rows }) => rows.at(-1).evaluation.delayedAccuracy - rows.at(-1).negativeControls.mismatch.delayedAccuracy));
  const gate = fixed[10].attained95 >= 0.8 * count && memoryDrop >= 0.2;
  const tuning = widths[0].tuning.map(({ width, epochs, learningRate }, i) => ({
    width, epochs, learningRate, ...summarize(widths.map((row) => row.tuning[i])),
  }));
  write('width-summary.json', { fixed, selectedFixed, gate, memoryDrop, mismatchDrop, tuning });
  console.log(`width gate=${gate}, selected fixed width=${selectedFixed}`);
  if (!gate && profile === 'development') return;
  const growth = await runStage('growth', jobs, workers, save);
  const dynamicEpochs = growth.map((row) => row.main.find((run) => run.method === 'D').structure.filter((event) => event.grow).map((event) => event.epoch));
  const growthCount = Math.round(quantile(dynamicEpochs.map((list) => list.length).sort((a, b) => a - b), 0.5));
  const schedule = Array.from({ length: growthCount }, (_, index) => Math.round(quantile(dynamicEpochs
    .map((list) => list[index]).filter(Number.isFinite).sort((a, b) => a - b), 0.5)));
  write('development-schedule.json', { schedule, dynamicEpochs });
  const scheduled = await runStage('schedule', jobs.map((job) => ({ ...job, schedule })), workers, save);
  const methods = Object.fromEntries(['Old', 'P', 'S', 'D', 'T'].map((method) => [method, summarize(growth.map((row, index) =>
    method === 'T' ? scheduled[index].scheduled : row.main.find((run) => run.method === method)))]));
  const differences = (left, right) => {
    const pairs = growth.map(({ main }) => [main.find((row) => row.method === left), main.find((row) => row.method === right)]);
    return {
      accuracy: interval(pairs.map(([a, b]) => a.evaluation.delayedAccuracy - b.evaluation.delayedAccuracy), 3588),
      workSavings: interval(pairs.map(([a, b]) => 1 - a.work / b.work), 3589),
    };
  };
  const stress = Object.fromEntries(Object.keys(growth[0].stress).map((scenario) => [scenario,
    Object.fromEntries(growth[0].stress[scenario].map(({ method }, i) => [method, summarize(growth.map((row) => row.stress[scenario][i]))]))]));
  const summary = { profile, count, budget, fixed, selectedFixed, gate, memoryDrop, mismatchDrop, tuning, schedule,
    methods, comparisons: { DvsP: differences('D', 'P'), SvsP: differences('S', 'P'), DvsS: differences('D', 'S') }, stress };
  write('summary.json', summary);
  console.log(`Results saved to ${output}`);
}

if (!isMainThread) {
  parentPort.on('message', (job) => {
    try { parentPort.postMessage({ result: runJob(job) }); }
    catch (error) { parentPort.postMessage({ error: error.stack }); }
  });
} else if (require.main === module) {
  main().catch((error) => { console.error(error); process.exitCode = 1; });
}

module.exports = { SETTINGS, createDataset, datasets, episodeWork, parameterCount, train };
