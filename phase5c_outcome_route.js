'use strict';

const assert = require('node:assert/strict');
const crypto = require('node:crypto');
const fs = require('node:fs');
const path = require('node:path');

const alphabet = 5;
const length = 4;
const tokens = alphabet * length;
const width = 64;
const names = ['copy', 'reverse', 'left', 'increment', 'swap'];
const count = names.length;
const inputSize = tokens + count;
const trainPrograms = [
  ['copy', 'reverse'], ['left', 'copy'], ['reverse', 'swap'], ['swap', 'reverse'],
  ['left', 'swap'], ['swap', 'left'], ['copy', 'increment'], ['increment', 'copy'],
  ['increment', 'swap'], ['swap', 'increment'],
];
const testPrograms = [
  ['reverse', 'left'], ['left', 'reverse'],
  ['increment', 'reverse'], ['left', 'increment'],
  ['reverse', 'left', 'swap'], ['left', 'reverse', 'increment'],
  ['swap', 'reverse', 'left', 'increment'], ['increment', 'left', 'swap', 'reverse'],
];
const protocol = {
  seeds: [671, 672, 673, 674, 675, 676, 677, 678, 679, 680],
  split: [400, 100, 125], alphabet, length, width, names,
  sourceEpochs: 80, sourceRate: 0.035, routerEpochs: 120, routerRate: 0.13,
  examplesPerProgram: [1, 4, 16, 64],
  noiseFloor: 0.001,
  trainPrograms, testPrograms,
  design: 'A shared module learns single operations. Random opaque prompt indices and module indices are independent. Routing learns from full sequence equality with the final answer only. Sequence length and step count are supplied. All fits use fixed budgets without test-based selection.',
  codeSha256: crypto.createHash('sha256').update(fs.readFileSync(__filename)).digest('hex'),
};

function random(seed) {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6D2B79F5) | 0;
    let value = Math.imul(state ^ (state >>> 15), 1 | state);
    value = (value + Math.imul(value ^ (value >>> 7), 61 | value)) ^ value;
    return ((value ^ (value >>> 14)) >>> 0) / 4294967296;
  };
}

function shuffle(items, rng) {
  for (let i = items.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [items[i], items[j]] = [items[j], items[i]];
  }
  return items;
}

const sequences = Array.from({ length: alphabet ** length }, (_, id) =>
  Array.from({ length }, (_, position) => Math.floor(id / alphabet ** position) % alphabet));
const ids = sequences.map((_, id) => id);
const tokenIndices = sequences.map(sequence => sequence.map((symbol, position) => position * alphabet + symbol));
const encode = symbols => symbols.reduce((id, symbol, position) => id + symbol * alphabet ** position, 0);

// Ground truth is used to build examples and to score predictions.
function reference(id, operation) {
  const x = sequences[id];
  switch (operation) {
    case 'copy': return id;
    case 'reverse': return encode([x[3], x[2], x[1], x[0]]);
    case 'left': return encode([x[1], x[2], x[3], x[0]]);
    case 'increment': return encode(x.map(symbol => (symbol + 1) % alphabet));
    case 'swap': return encode([x[1], x[0], x[2], x[3]]);
    default: throw Error(`Unknown operation ${operation}`);
  }
}

class Module {
  constructor(seed) {
    const rng = random(seed);
    const weights = (n, fan) => Float64Array.from({ length: n }, () => (2 * rng() - 1) * Math.sqrt(6 / fan));
    this.input = weights(width * inputSize, width + inputSize);
    this.hiddenBias = new Float64Array(width);
    this.output = weights(width * tokens, width + tokens);
    this.outputBias = new Float64Array(tokens);
    this.hidden = new Float64Array(width);
    this.logits = new Float64Array(tokens);
    this.outputGradient = new Float64Array(tokens);
    this.hiddenGradient = new Float64Array(width);
  }

  forward(id, module) {
    const [a, b, c, d] = tokenIndices[id];
    for (let j = 0; j < width; j++) {
      const base = j * inputSize;
      this.hidden[j] = Math.tanh(this.hiddenBias[j] + this.input[base + a] + this.input[base + b] +
        this.input[base + c] + this.input[base + d] + this.input[base + tokens + module]);
    }
    for (let k = 0; k < tokens; k++) {
      let value = this.outputBias[k];
      for (let j = 0; j < width; j++) value += this.output[k * width + j] * this.hidden[j];
      this.logits[k] = value;
    }
  }

  learn(id, module, expected) {
    this.forward(id, module);
    const target = sequences[expected];
    const rate = protocol.sourceRate;
    const gradient = this.outputGradient;
    for (let position = 0; position < length; position++) {
      const offset = position * alphabet;
      let max = -Infinity;
      let sum = 0;
      for (let v = 0; v < alphabet; v++) max = Math.max(max, this.logits[offset + v]);
      for (let v = 0; v < alphabet; v++) {
        gradient[offset + v] = Math.exp(this.logits[offset + v] - max);
        sum += gradient[offset + v];
      }
      for (let v = 0; v < alphabet; v++) {
        gradient[offset + v] = (gradient[offset + v] / sum - Number(v === target[position])) / length;
      }
    }
    this.hiddenGradient.fill(0);
    for (let k = 0; k < tokens; k++) {
      this.outputBias[k] -= rate * gradient[k];
      for (let j = 0; j < width; j++) {
        const index = k * width + j;
        this.hiddenGradient[j] += this.output[index] * gradient[k];
        this.output[index] -= rate * gradient[k] * this.hidden[j];
      }
    }
    const [a, b, c, d] = tokenIndices[id];
    for (let j = 0; j < width; j++) {
      const base = j * inputSize;
      const change = rate * this.hiddenGradient[j] * (1 - this.hidden[j] ** 2);
      this.hiddenBias[j] -= change;
      for (const index of [a, b, c, d, tokens + module]) this.input[base + index] -= change;
    }
  }

  predict(id, module) {
    this.forward(id, module);
    assert.ok(this.logits.every(Number.isFinite), 'Model logits must be finite');
    let prediction = 0;
    for (let position = 0; position < length; position++) {
      const offset = position * alphabet;
      let best = 0;
      for (let v = 1; v < alphabet; v++) if (this.logits[offset + v] > this.logits[offset + best]) best = v;
      prediction += best * alphabet ** position;
    }
    return prediction;
  }

  weights() {
    return Object.fromEntries(['input', 'hiddenBias', 'output', 'outputBias'].map(key => [key, Array.from(this[key])]));
  }
}

function library(model) {
  const cache = new Int16Array(sequences.length * count).fill(-1);
  let forwards = 0;
  return {
    run(id, route) {
      for (const module of route) {
        const index = id * count + module;
        if (cache[index] === -1) {
          cache[index] = model.predict(id, module);
          forwards++;
        }
        id = cache[index];
      }
      return id;
    },
    forwards: () => forwards,
  };
}

const pairs = names.flatMap((_, first) => names.map((_, second) => [first, second]));
const indexMap = permutation => Object.fromEntries(permutation.map((name, index) => [name, index]));
const table = () => names.map(() => Array(count).fill(0));
const argmax = values => values.indexOf(Math.max(...values));
const compose = (id, program) => program.reduce(reference, id);
const key = program => program.join('>');

function probabilities(logits) {
  const maximum = Math.max(...logits);
  const values = logits.map(value => Math.exp(value - maximum));
  const sum = values.reduce((total, value) => total + value, 0);
  return values.map(value => value / sum);
}

// The optimizer takes opaque prompt IDs and the indices of routes whose outputs match the demonstration.
function fit(rows, seed, tied) {
  const weights = [table(), table()];
  const rng = random(seed);
  const rate = protocol.routerRate;
  for (let epoch = 0; epoch < protocol.routerEpochs; epoch++) {
    for (const { prompt, matching } of shuffle(rows.slice(), rng)) {
      if (matching.length === 0) continue;
      const first = weights[0][prompt[0]];
      const second = weights[Number(!tied)][prompt[1]];
      const p = probabilities(first);
      const q = probabilities(second);
      const massFirst = Array(count).fill(0);
      const massSecond = Array(count).fill(0);
      let mass = 0;
      for (const index of matching) {
        const [i, j] = pairs[index];
        const weight = p[i] * q[j];
        massFirst[i] += weight;
        massSecond[j] += weight;
        mass += weight;
      }
      const normalizer = protocol.noiseFloor + mass;
      for (let i = 0; i < count; i++) {
        first[i] += rate * (massFirst[i] - mass * p[i]) / normalizer;
        second[i] += rate * (massSecond[i] - mass * q[i]) / normalizer;
      }
    }
  }
  return weights;
}

function predictRoute(weights, prompt, tied) {
  return prompt.map((code, slot) => argmax(weights[tied ? 0 : slot][code]));
}

function demonstrations(bank, samples, countPerProgram) {
  return samples.flatMap(({ prompt, examples }) => examples.slice(0, countPerProgram).map(({ x, y }) => ({
    prompt,
    matching: pairs.flatMap((pair, index) => bank.run(x, pair) === y ? [index] : []),
  })));
}

function evaluate(bank, data, program, route) {
  let hits = 0;
  let tokensCorrect = 0;
  let sensitive = 0;
  let sensitiveHits = 0;
  for (const x of data) {
    const got = bank.run(x, route);
    const want = compose(x, program);
    const correct = Number(got === want);
    hits += correct;
    tokensCorrect += sequences[got].filter((value, position) => value === sequences[want][position]).length;
    if (want !== compose(x, program.slice().reverse())) {
      sensitive++;
      sensitiveHits += correct;
    }
  }
  return { sequence: hits / data.length, token: tokensCorrect / (data.length * length), sensitive, sensitiveHits };
}

function uniformAccuracy(bank, data, program) {
  const routes = Array.from({ length: count ** program.length }, (_, index) =>
    program.map((_, slot) => Math.floor(index / count ** slot) % count));
  let hits = 0;
  for (const x of data) {
    const y = compose(x, program);
    for (const route of routes) hits += Number(bank.run(x, route) === y);
  }
  return hits / (data.length * routes.length);
}

function runSeed(seed) {
  const split = shuffle(ids.slice(), random(seed + 80000));
  const train = split.slice(0, 400);
  const test = split.slice(500);
  const modules = indexMap(shuffle(names.slice(), random(seed + 81000)));
  const aliases = indexMap(shuffle(names.slice(), random(seed + 82000)));
  const model = new Module(seed);
  const randomModel = new Module(seed);
  const examples = train.flatMap(x => names.map(name => [x, modules[name], reference(x, name)]));
  const rng = random(seed + 83000);
  for (let epoch = 0; epoch < protocol.sourceEpochs; epoch++) {
    for (const [x, module, y] of shuffle(examples, rng)) model.learn(x, module, y);
  }
  const bank = library(model);
  const randomBank = library(randomModel);
  const samples = trainPrograms.map((program, index) => ({
    prompt: program.map(name => aliases[name]),
    examples: shuffle(train.slice(), random(seed + 85000 + index)).slice(0, Math.max(...protocol.examplesPerProgram))
      .map(x => ({ x, y: compose(x, program) })),
  }));
  const budgets = protocol.examplesPerProgram.map(countPerProgram => {
    const rows = demonstrations(bank, samples, countPerProgram);
    const randomRows = demonstrations(randomBank, samples, countPerProgram);
    const weights = fit(rows, seed + 84000, true);
    const untied = fit(rows, seed + 84000, false);
    const randomWeights = fit(randomRows, seed + 84000, true);
    return {
      finalAnswerExamples: rows.length,
      unmatched: rows.filter(row => row.matching.length === 0).length,
      multipleMatches: rows.filter(row => row.matching.length > 1).length,
      randomUnmatched: randomRows.filter(row => row.matching.length === 0).length,
      weights, untied, randomWeights,
    };
  });
  const trainingCalls = { trained: bank.forwards(), random: randomBank.forwards() };
  const programs = Object.fromEntries(testPrograms.map(program => {
    const prompt = program.map(name => aliases[name]);
    const oracle = program.map(name => modules[name]);
    return [key(program), {
      oracle: evaluate(bank, test, program, oracle),
      uniform: uniformAccuracy(bank, test, program),
      budgets: budgets.map(({ weights, untied, randomWeights }) => {
        const route = predictRoute(weights, prompt, true);
        const untiedRoute = program.length === 2 ? predictRoute(untied, prompt, false) : null;
        return {
          learned: evaluate(bank, test, program, route), route,
          exactRoute: route.every((module, i) => module === oracle[i]),
          untied: program.length === 2 ? evaluate(bank, test, program, untiedRoute) : null,
          randomLibrary: evaluate(randomBank, test, program, predictRoute(randomWeights, prompt, true)),
          shuffledPromptOrder: evaluate(bank, test, program, predictRoute(weights, prompt.slice().reverse(), true)),
        };
      }),
    }];
  }));
  const primitives = Object.fromEntries(names.map(name => [name, evaluate(bank, test, [name], [modules[name]])]));
  assert.notDeepEqual(model.weights(), randomModel.weights(), 'Source training must change the weights');
  return { seed, modules, aliases, primitives, trainingCalls, budgets, programs, weights: model.weights() };
}

function main() {
  const out = process.argv[2] || 'runs/phase5/5c-outcome-route-v1';
  const seeds = process.argv[3] === '--smoke' ? protocol.seeds.slice(0, 1) : protocol.seeds;
  assert.ok(trainPrograms.every(program => !testPrograms.some(test => key(test) === key(program))));
  assert.equal(ids.filter(id => compose(id, ['reverse', 'left']) !== compose(id, ['left', 'reverse'])).length, 600);
  fs.mkdirSync(path.dirname(out), { recursive: true });
  fs.mkdirSync(out);
  const config = { ...protocol, seeds };
  fs.writeFileSync(path.join(out, 'protocol.json'), JSON.stringify(config, null, 2));
  const results = [];
  for (const seed of seeds) {
    const row = runSeed(seed);
    const { weights, ...metrics } = row;
    results.push(metrics);
    fs.writeFileSync(path.join(out, `seed-${seed}.json`), JSON.stringify({ weights, ...metrics }));
    console.log(seed, Object.fromEntries(Object.entries(row.programs).map(([name, stats]) =>
      [name, stats.budgets.map(budget => Number(budget.learned.sequence.toFixed(3)))])));
  }
  fs.writeFileSync(path.join(out, 'results.json'), JSON.stringify({ config, results }, null, 2));
}

main();

