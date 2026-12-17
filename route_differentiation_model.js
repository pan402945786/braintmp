'use strict';

const assert = require('node:assert/strict');
const { RecurrentPredictor } = require('./ten_neuron_context_experiment');
const { fork } = require('./route_growth_trial');

const TICKS = 12;
const INPUTS = 5;
const OUTPUTS = 3;
const workspace = new WeakMap();
const rates = new WeakMap();
const zeros = n => new Float64Array(n);

function buffers(model) {
  const h = model.activeNeurons;
  if (workspace.get(model)?.h !== h) workspace.set(model, {
    h, states: Array.from({ length: TICKS }, () => zeros(h)),
    probabilities: Array.from({ length: TICKS }, () => zeros(OUTPUTS)),
    initial: zeros(h), input: zeros(h * INPUTS), recurrent: zeros(h * h),
    hiddenBias: zeros(h), output: zeros(OUTPUTS * h), outputBias: zeros(OUTPUTS),
    hiddenGradient: zeros(h), previousGradient: zeros(h),
  });
  return workspace.get(model);
}

function argmax(row) {
  let result = 0;
  for (let k = 1; k < OUTPUTS; k++) if (row[k] > row[result]) result = k;
  return result;
}

class DifferentiationPredictor extends RecurrentPredictor {
  // Match the reference arithmetic order while reusing episode-local scratch space.
  predict(inputs) {
    const { h, states, probabilities, initial } = buffers(this);
    for (let t = 0; t < TICKS; t++) {
      const current = states[t];
      const previous = t === 0 ? initial : states[t - 1];
      for (let i = 0; i < h; i++) {
        let value = this.hiddenBias[i];
        for (let j = 0; j < INPUTS; j++) value += this.inputWeights[i][j] * inputs[t][j];
        for (let j = 0; j < h; j++) value += this.recurrentWeights[i][j] * previous[j];
        current[i] = Math.tanh(value);
      }
      const row = probabilities[t];
      for (let k = 0; k < OUTPUTS; k++) {
        let logit = this.outputBias[k];
        for (let i = 0; i < h; i++) logit += this.outputWeights[k][i] * current[i];
        row[k] = logit;
      }
      const max = Math.max(row[0], row[1], row[2]);
      let total = 0;
      for (let k = 0; k < OUTPUTS; k++) total += (row[k] = Math.exp(row[k] - max));
      assert(Number.isFinite(total) && total > 0, 'non-finite prediction');
      for (let k = 0; k < OUTPUTS; k++) row[k] /= total;
    }
    return probabilities;
  }

  trainEpisode(episode, eta = 0.015, observations = null) {
    const probabilities = this.predict(episode.inputs);
    const { h, states, initial, input, recurrent, hiddenBias, output, outputBias } = buffers(this);
    let { hiddenGradient, previousGradient } = buffers(this);
    for (const gradient of [input, recurrent, hiddenBias, output, outputBias, previousGradient]) gradient.fill(0);
    let loss = 0;
    for (let t = TICKS - 1; t >= 0; t--) {
      const target = episode.targets[t];
      const row = probabilities[t];
      const state = states[t];
      const stepLoss = -Math.log(Math.max(row[target], 1e-12));
      loss += stepLoss;
      if (observations && t > 0) {
        observations.delayedLoss += stepLoss;
        observations.delayedCorrect += Number(argmax(row) === target);
      }
      for (let k = 0; k < OUTPUTS; k++) {
        const delta = row[k] - Number(target === k);
        outputBias[k] += delta;
        for (let i = 0; i < h; i++) {
          output[k * h + i] += delta * state[i];
          previousGradient[i] += delta * this.outputWeights[k][i];
        }
      }
      const source = t === 0 ? initial : states[t - 1];
      hiddenGradient.fill(0);
      for (let i = 0; i < h; i++) {
        const delta = previousGradient[i] * (1 - state[i] * state[i]);
        for (let j = 0; j < h; j++) {
          recurrent[i * h + j] += delta * source[j];
          if (t > 0) hiddenGradient[j] += delta * this.recurrentWeights[i][j];
        }
        hiddenBias[i] += delta;
        for (let j = 0; j < INPUTS; j++) input[i * INPUTS + j] += delta * episode.inputs[t][j];
      }
      [hiddenGradient, previousGradient] = [previousGradient, hiddenGradient];
    }
    assert(Number.isFinite(loss), 'non-finite training loss');
    const group = rates.get(this);
    assert(!group || group.eta === eta, 'configured learning rate mismatch');
    for (let i = 0; i < h; i++) {
      const unitRate = group?.units[i] ?? eta;
      this.hiddenBias[i] -= unitRate * hiddenBias[i];
      for (let j = 0; j < INPUTS; j++) this.inputWeights[i][j] -= unitRate * input[i * INPUTS + j];
      for (let j = 0; j < h; j++) {
        this.recurrentWeights[i][j] -= (group?.edges[i * h + j] ?? eta) * recurrent[i * h + j];
      }
    }
    for (let k = 0; k < OUTPUTS; k++) {
      this.outputBias[k] -= (group?.bias ?? eta) * outputBias[k];
      for (let i = 0; i < h; i++) this.outputWeights[k][i] -= (group?.units[i] ?? eta) * output[k * h + i];
    }
    for (const row of [this.hiddenBias, this.outputBias, ...this.inputWeights, ...this.recurrentWeights, ...this.outputWeights]) {
      assert(row.every(Number.isFinite), 'non-finite weight after episode update');
    }
    return loss / TICKS;
  }
}

function clone(model) {
  const copy = Object.setPrototypeOf(fork(model), DifferentiationPredictor.prototype);
  if (rates.has(model)) rates.set(copy, rates.get(model));
  return copy;
}

function configureRates(model, eta, oldFactor, child = null) {
  const h = model.activeNeurons;
  const bias = oldFactor * eta;
  const units = Array.from({ length: h }, (_, i) => i === child ? eta : bias);
  const edges = Array.from({ length: h * h }, (_, i) =>
    Math.floor(i / h) === child || i % h === child ? eta : bias);
  rates.set(model, { eta, units, edges, bias });
}

function score(model, dataset) {
  let total = 0;
  let correct = 0;
  for (const episode of dataset) {
    const probabilities = model.predict(episode.inputs);
    for (let t = 1; t < TICKS; t++) {
      total -= Math.log(Math.max(probabilities[t][episode.targets[t]], 1e-12));
      correct += Number(argmax(probabilities[t]) === episode.targets[t]);
    }
  }
  const count = dataset.length * (TICKS - 1);
  assert(count > 0 && Number.isFinite(total), 'non-finite evaluation loss');
  return { loss: total / count, accuracy: correct / count };
}

module.exports = { DifferentiationPredictor, clone, configureRates, score };
