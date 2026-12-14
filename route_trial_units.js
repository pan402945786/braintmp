'use strict';

const { fork } = require('./route_growth_trial');
const { birth } = require('./residual_growth');

function extractUnit(model, active, id) {
  const index = active.indexOf(id);
  return {
    input: model.inputWeights[index].slice(),
    bias: model.hiddenBias[index],
    incoming: new Map(active.map((source, column) => [source, model.recurrentWeights[index][column]])),
    outgoing: new Map(active.map((target, row) => [target, model.recurrentWeights[row][index]])),
    readout: model.outputWeights.map((row) => row[index]),
  };
}

function removeUnit(model, index) {
  model.inputWeights.splice(index, 1);
  model.hiddenBias.splice(index, 1);
  model.recurrentWeights.splice(index, 1);
  for (const row of [...model.recurrentWeights, ...model.outputWeights]) row.splice(index, 1);
  model.activeNeurons--;
}

class TrialUnits {
  constructor(model, limit) {
    this.model = model;
    this.limit = limit;
    this.active = Array.from({ length: model.activeNeurons }, (_, index) => index);
    this.nextId = this.active.length;
    this.units = new Map();
  }

  count(state) {
    return [...this.units.values()].filter((unit) => unit.state === state).length;
  }

  add(epoch, seed, fittedUnit) {
    if (this.count('immature') >= this.limit) return null;
    const id = this.nextId++;
    birth(this.model, 'residual', seed, fittedUnit);
    this.active.push(id);
    this.units.set(id, { state: 'immature', born: epoch, useful: 0, idle: 0, lastGain: null });
    return id;
  }

  without(id) {
    const masked = fork(this.model);
    removeUnit(masked, this.active.indexOf(id));
    return masked;
  }

  sleep(id) {
    const unit = this.units.get(id);
    unit.weights = extractUnit(this.model, this.active, id);
    removeUnit(this.model, this.active.indexOf(id));
    this.active.splice(this.active.indexOf(id), 1);
    unit.state = 'dormant';
  }

  restored(id) {
    const { weights } = this.units.get(id);
    const model = fork(this.model);
    model.inputWeights.push(weights.input.slice());
    model.hiddenBias.push(weights.bias);
    const links = (direction, reverse, other) => weights[direction].get(other) ?? this.units.get(other)?.record?.[reverse].get(id) ?? 0;
    for (const [index, other] of this.active.entries()) model.recurrentWeights[index].push(links('outgoing', 'incoming', other));
    model.recurrentWeights.push([...this.active.map((other) => links('incoming', 'outgoing', other)), weights.incoming.get(id)]);
    for (const [label, row] of model.outputWeights.entries()) row.push(weights.readout[label]);
    model.activeNeurons++;
    return model;
  }

  wake(id, restored) {
    const unit = this.units.get(id);
    this.model = restored;
    this.active.push(id);
    unit.state = 'mature';
    unit.record = unit.weights;
    delete unit.weights;
    unit.idle = 0;
  }

  archiveParameters() {
    return [...this.units.values()].reduce((sum, { weights, record }) => {
      const saved = weights ?? record;
      return sum + (saved ? saved.input.length + saved.incoming.size + saved.outgoing.size + saved.readout.length + 1 : 0);
    }, 0);
  }
}

module.exports = { TrialUnits };
