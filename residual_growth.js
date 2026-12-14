'use strict';

const { mean } = require('./route_growth_trial');

function residualSamples(model, episodes) {
  const samples = [];
  let loss = 0;
  let correct = 0;
  for (const episode of episodes) {
    const { hidden, probabilities } = model.forward(episode);
    for (let time = 1; time < episode.inputs.length; time++) {
      const target = episode.targets[time];
      const probability = probabilities[time];
      loss -= Math.log(Math.max(probability[target], 1e-12));
      const prediction = probability.indexOf(Math.max(...probability));
      correct += Number(prediction === target);
      samples.push({ features: [...hidden[time - 1], ...episode.inputs[time]], probability, target });
    }
  }
  return { samples, loss: loss / samples.length, accuracy: correct / samples.length };
}

function activation(features, { connections, bias }) {
  let value = bias;
  for (const [index, weight] of connections) value += weight * features[index];
  return Math.tanh(value);
}

function fitResidualUnit(model, samples) {
  const width = model.activeNeurons;
  const candidates = [];
  for (let unit = 0; unit < width; unit++) {
    for (const bias of [-0.5, 0, 0.5]) candidates.push({ connections: [[unit, 1.5]], bias });
    for (let other = unit + 1; other < width; other++) {
      for (const sign of [-1, 1]) candidates.push({ connections: [[unit, 1], [other, sign]], bias: 0 });
    }
  }
  for (let input = 0; input < model.inputWeights[0].length; input++) {
    candidates.push({ connections: [[width + input, 1]], bias: 0 });
  }
  const labels = model.outputBias.length;
  const residual = samples.map(({ probability, target }) => probability.map((value, label) => Number(label === target) - value));
  const averageResidual = model.outputBias.map((_, label) => mean(residual.map((row) => row[label])));
  let best = null;
  let work = samples.length * labels * 5;
  for (const candidate of candidates) {
    let total = 0;
    let squared = 0;
    const covariance = Array(labels).fill(0);
    for (let index = 0; index < samples.length; index++) {
      const value = activation(samples[index].features, candidate);
      total += value;
      squared += value * value;
      for (let label = 0; label < labels; label++) covariance[label] += value * residual[index][label];
    }
    const variance = Math.max(0, squared / samples.length - (total / samples.length) ** 2);
    const center = total / samples.length;
    const centeredCovariance = covariance.map((sum, label) => sum / samples.length - center * averageResidual[label]);
    // Stabilize near-constant features and bound the initial logit shift.
    const readout = centeredCovariance.map((value) => Math.max(-0.45, Math.min(0.45, value / (variance + 0.02))));
    const fitScore = readout.reduce((sum, value, label) => sum + 2 * value * centeredCovariance[label] - variance * value ** 2, 0);
    work += samples.length * (2 * candidate.connections.length + 4 + 2 * labels) + 40;
    if (best === null || fitScore > best.fitScore) best = { ...candidate, center, readout, fitScore };
  }
  return { unit: best, work };
}

function scoreResidualUnit(samples, unit) {
  let gain = 0;
  const labelCounts = Array(unit.readout.length).fill(0);
  const correctionTotals = Array(unit.readout.length).fill(0);
  let targetCorrection = 0;
  for (const { features, probability, target } of samples) {
    const centered = activation(features, unit) - unit.center;
    const correction = unit.readout.map((value) => value * centered);
    const normalizer = probability.reduce((sum, value, label) => sum + value * Math.exp(correction[label]), 0);
    targetCorrection += correction[target];
    gain += correction[target] - Math.log(normalizer);
    labelCounts[target]++;
    for (let label = 0; label < correction.length; label++) correctionTotals[label] += correction[label];
  }
  // Subtract the gain expected if validation labels were randomly permuted across positions.
  // The log normalizer is independent of the observed label and cancels in the difference.
  const permutedCorrection = correctionTotals.reduce((sum, value, label) =>
    sum + value * labelCounts[label] / samples.length, 0);
  return { gain: gain / samples.length, signal: (targetCorrection - permutedCorrection) / samples.length,
    work: samples.length * (2 * unit.connections.length + 9 + 5 * unit.readout.length) };
}

function birth(model, style, seed, unit = null) {
  if (!['random', 'zero', 'copy', 'residual'].includes(style) || (style === 'residual' && unit === null)) {
    throw new Error(`Missing or invalid birth settings for ${style}`);
  }
  const index = model.activeNeurons;
  model.grow(seed);
  if (style === 'random') return { unit: index };
  if (style === 'zero') {
    for (const row of model.outputWeights) row[index] = 0;
    return { unit: index };
  }
  if (style === 'copy') {
    const outputStrength = (i) => Math.hypot(...model.outputWeights.map((row) => row[i]));
    let parent = 0;
    for (let i = 1; i < index; i++) if (outputStrength(i) > outputStrength(parent)) parent = i;
    const perturbation = model.inputWeights[index];
    model.inputWeights[index] = model.inputWeights[parent].map((weight, input) => weight + perturbation[input] / 8);
    model.hiddenBias[index] = model.hiddenBias[parent];
    model.recurrentWeights[index] = model.recurrentWeights[parent].slice();
    // Split the parent's outgoing recurrent and readout weights between its two copies.
    for (const row of [...model.recurrentWeights, ...model.outputWeights]) {
      row[parent] /= 2;
      row[index] = row[parent];
    }
    return { unit: index, parent };
  }
  model.inputWeights[index].fill(0);
  model.hiddenBias[index] = unit.bias;
  for (const [connection, weight] of unit.connections) {
    if (connection < index) model.recurrentWeights[index][connection] = weight;
    else model.inputWeights[index][connection - index] = weight;
  }
  for (let label = 0; label < model.outputWeights.length; label++) {
    model.outputWeights[label][index] = unit.readout[label];
    model.outputBias[label] -= unit.readout[label] * unit.center;
  }
  return { unit: index, incoming: unit.connections };
}

module.exports = { birth, fitResidualUnit, residualSamples, scoreResidualUnit };
