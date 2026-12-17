'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { episodeWork, parameterCount } = require('./route_growth_study');
const { DifferentiationPredictor, clone, score } = require('./route_differentiation_model');
const { VERSION, C, PRIMARY, TASKS, ARMS, SHORT_ARMS, DIAGNOSTIC_ARMS, seeds, grid, digest, mean, streamsFor, dataset,
  qualify, parentUnit, createBranch, calibrationA, calibrationTasks, develop } = require('./route_differentiation_core');
const { calibrationSummary, developmentSummary } = require('./route_differentiation_analysis');
const { sha, sourceHashes, seedAudit, load, save, seedFile, validateSelection } = require('./route_differentiation_experiment');

const asJSON = value => JSON.parse(JSON.stringify(value));

function finiteTree(value) {
  assert(value !== null, 'unexpected null in numeric record');
  if (typeof value === 'number') assert(Number.isFinite(value));
  if (typeof value === 'object') Object.values(value).forEach(finiteTree);
}

function validModel(model, width) {
  assert.deepEqual(Object.keys(model).sort(), ['activeNeurons', 'hiddenBias', 'inputWeights', 'outputBias', 'outputWeights', 'recurrentWeights']);
  assert.equal(model.activeNeurons, width);
  const matrix = (rows, n, m) => assert(rows.length === n && rows.every(row => row.length === m && row.every(Number.isFinite)));
  matrix(model.inputWeights, width, 5);
  matrix(model.recurrentWeights, width, width);
  matrix(model.outputWeights, 3, width);
  matrix([model.outputBias], 1, 3);
  matrix([model.hiddenBias], 1, width);
}

function recheck(seed, saved) {
  const { stream, ledger } = streamsFor(seed);
  const readData = (purpose, task, size, q) => dataset(stream, purpose, task, size, q);
  const oldHeld = readData('held:old', 'A', C.heldSize);
  assert.equal(digest(oldHeld), saved.heldOld);
  const trainHashes = Array.from({ length: C.oldWindows }, (_, i) => digest(readData(`train:old:${i + 1}`, 'A', C.trainSize)));
  const checkHashes = C.qualificationWindows.map(window => digest(readData(`qualification:${window}`, 'A', C.qualificationSize)));
  const initialSeed = stream('initialization');
  return { stream, ledger, oldHeld, readData, trainHashes, checkHashes, initialSeed,
    verifyTask(task, q) {
      const key = ['N', 'C'].includes(task) ? `${task}:${q}` : task;
      const held = readData('held:next', task, C.heldSize, q);
      assert.equal(digest(held), saved[key].held);
      assert.deepEqual(Array.from({ length: C.newWindows }, (_, i) => digest(readData(`train:next:${i + 1}`, task, C.trainSize, q))), saved[key].train);
      return held;
    } };
}

function auditOld(old, data, width, eta) {
  assert.equal(old.H, width);
  assert.equal(old.eta, eta);
  validModel(old.initial, width);
  validModel(old.final, width);
  assert.deepEqual(old.initial, asJSON(new DifferentiationPredictor(width, data.initialSeed)));
  assert.deepEqual(old.heldOld, score(clone(old.final), data.oldHeld));
  assert.equal(old.curve.length, C.oldWindows);
  assert.deepEqual(old.qualification.map(p => p.dataHash), data.checkHashes);
  assert.deepEqual(old.qualification.map(p => p.window), C.qualificationWindows);
  assert.deepEqual(old.trainHashes, data.trainHashes);
  assert.equal(old.stable, qualify(old.qualification));
  const count = C.oldWindows * C.trainSize;
  assert.deepEqual(old.training, { count, work: count * episodeWork(width, true), peak: parameterCount(width) });
  finiteTree(old);
}

function auditBranch(branch, source, data, held, heldC, H, eta, task, arm, birthInputs = null) {
  assert.equal(branch.task, task);
  assert.equal(branch.arm, arm);
  const grow = DIAGNOSTIC_ARMS.includes(arm);
  const wide = grow || arm === 'F' || arm === 'FS';
  const width = H + Number(wide);
  validModel(branch.initial, width);
  validModel(branch.final, width);
  const p = grow ? birthInputs.parent : null;
  const expected = createBranch(clone(source.final), arm, eta, p, birthInputs?.seed, birthInputs?.episodes, H);
  assert.deepEqual(branch.initial, asJSON(expected.model));
  assert.deepEqual(branch.rate, expected.rate);
  assert.deepEqual(branch.action, expected.action);
  assert.deepEqual(branch.trajectory.map(p => p.window), C.checkpoints);
  assert.deepEqual(branch.ablations.map(p => p.window), task === 'C' && grow ? C.diagnosticWindows : []);
  for (const point of branch.ablations) for (const key of ['A', 'C']) assert.equal(point[key].D.length, width);
  const checkEndpoint = (field, model) => {
    assert.deepEqual(field.old, score(model, data.oldHeld));
    assert.deepEqual(field.next, score(model, held));
  };
  const final = clone(branch.final);
  checkEndpoint(branch.trajectory[0], expected.model);
  checkEndpoint(branch.trajectory.at(-1), final);
  assert.equal(branch.curve.length, C.newWindows);
  const end = branch.trajectory.at(-1);
  const gain = source.heldOld.loss;
  assert.deepEqual(branch.metrics, { F: end.old.loss - gain,
    U: mean(branch.curve.slice(0, C.speedWindows).map(p => p.delayedLoss)), E: end.next.loss,
    maxF: Math.max(...branch.trajectory.map(p => p.old.loss - gain)), oldAccuracy: end.old.accuracy, accuracy: end.next.accuracy,
    allPreUpdateLoss: mean(branch.curve.map(p => p.delayedLoss)) });
  const b = branch.budget;
  const n = C.newWindows * C.trainSize;
  const widthWork = episodeWork(width, true);
  const birthWork = grow ? parameterCount(width) + (arm.startsWith('C') ? 6 * H + 2 * (width + 3) : 0) : 0;
  assert.equal(b.limit, n * episodeWork(H, true));
  assert.equal(b.unitWork, widthWork);
  assert.equal(b.birthWork, birthWork);
  assert.equal(b.fullCount, n);
  assert.equal(b.sameDataWork, n * widthWork + birthWork);
  assert.equal(b.totalWork, source.training.work + b.sameDataWork);
  assert.equal(b.peak, parameterCount(width));
  assert(b.count <= n && b.matched.work <= b.limit);
  assert(b.count === n || b.matched.work + widthWork > b.limit);
  assert.equal(b.matched.count, b.count);
  assert.equal(b.matched.work, b.count * widthWork + birthWork);
  assert.equal(b.matched.utilization, b.matched.work / b.limit);
  if (b.count === n) {
    assert.deepEqual(b.matched.old, end.old);
    assert.deepEqual(b.matched.C, score(final, heldC));
  }
  const forward = h => 12 * (2 * (h * h + 8 * h) + h + 15);
  assert.deepEqual(b.diagnostics, { birthForward: grow ? 2 * C.birthSize * (forward(H) + forward(width)) : 0,
    ablationForward: branch.ablations.length * 2 * C.diagnosticSize * (1 + 3 * width) * forward(width) });
  finiteTree({ ...branch, rate: branch.rate.eta });
}

function auditDevelopment(row, settings) {
  assert.deepEqual(row.settings, settings);
  const { H, eta, q } = settings;
  const data = recheck(row.seed, row.dataHashes);
  auditOld(row.old, data, H, eta);
  auditOld(row.wide, data, H + 1, eta);
  assert.equal(row.parent, parentUnit(row.old.final));
  assert.equal(row.child, H);
  const birthInputs = { parent: row.parent, seed: data.stream('birth:Z:1'), episodes: {} };
  for (const [name, size] of [['birth', C.birthSize], ['ablation', C.diagnosticSize]]) for (const task of ['A', 'C']) {
    const episodes = data.readData(`diagnostic:${name}`, task, size, q);
    assert.equal(digest(episodes), row.dataHashes[name][task]);
    if (name === 'birth') birthInputs.episodes[task] = episodes;
  }
  const held = Object.fromEntries(TASKS.map(task => [task, data.verifyTask(task, q)]));
  assert.deepEqual(row.streams, data.ledger);
  assert.deepEqual(Object.keys(row.branches), TASKS);
  for (const task of TASKS) {
    assert.deepEqual(Object.keys(row.branches[task]), task === 'C' ? ARMS : SHORT_ARMS);
    for (const [arm, branch] of Object.entries(row.branches[task]))
      auditBranch(branch, ['F', 'FS'].includes(arm) ? row.wide : row.old, data, held[task], held.C, H, eta, task, arm, birthInputs);
  }
  for (const [left, right] of [['Z', 'ZD'], ['CU', 'CD']]) assert.deepEqual(row.branches.C[left].initial, row.branches.C[right].initial);
}

function auditCalibration(row, eligible) {
  const data = recheck(row.seed, row.dataHashes);
  const expectedGrid = grid();
  assert.equal(row.pretraining.length, expectedGrid.length);
  expectedGrid.forEach(({ H, eta }, index) => auditOld(row.pretraining[index], data, H, eta));
  const expectedIndices = eligible.filter(i => row.pretraining[i].stable);
  assert.deepEqual(row.tasks.map(t => t.index), expectedIndices);
  const extras = expectedIndices.map(i => expectedGrid[i]).filter(({ H, eta }) => !expectedGrid.some(x => x.H === H + 1 && x.eta === eta));
  assert.equal(row.extraPretraining.length, extras.length);
  extras.forEach(({ H, eta }, i) => auditOld(row.extraPretraining[i], data, H + 1, eta));
  if (eligible.length) {
    const B = data.verifyTask('B');
    const Cs = C.qs.map(q => data.verifyTask('C', q));
    for (const task of row.tasks) {
      const old = row.pretraining[task.index];
      const { H, eta } = old;
      const wide = [...row.pretraining, ...row.extraPretraining].find(x => x.H === H + 1 && x.eta === eta);
      auditBranch(task.B, old, data, B, Cs[0], H, eta, 'B', 'K');
      assert.deepEqual(task.candidates.map(x => x.q), C.qs);
      for (const [i, { q, K, F }] of task.candidates.entries()) {
        assert.deepEqual(task.B.budget.matched.CByQ[q], score(clone(task.B.final), Cs[i]));
        auditBranch(K, old, data, Cs[i], Cs[i], H, eta, 'C', 'K');
        auditBranch(F, wide, data, Cs[i], Cs[i], H, eta, 'C', 'F');
      }
    }
  }
  assert.deepEqual(row.streams, data.ledger);
}

function review(directory) {
  const registry = path.join(directory, 'protocol.json');
  const protocol = load(registry);
  const { stage, settings, seedList } = protocol;
  assert.equal(protocol.version, VERSION);
  assert(!fs.existsSync(path.join(directory, 'error.json')), 'run has an error record');
  assert.deepEqual(protocol.sourceHashes, sourceHashes());
  assert.deepEqual(protocol.constants, C);
  assert.deepEqual(protocol.primary, PRIMARY);
  assert.deepEqual(seedList, seeds(stage));
  assert.deepEqual(protocol.seedAudit, seedAudit(stage));
  if (stage === 'development') {
    const selection = path.resolve(directory, protocol.selection.file);
    assert.equal(protocol.selection.hash, sha(selection));
    assert.deepEqual(settings, validateSelection(selection, protocol.sourceHashes).selected);
  }
  const files = fs.readdirSync(directory).filter(file => /^seed-\d+\.json$/.test(file));
  assert.equal(files.length, seedList.length);
  const rows = seedList.map(seed => {
    const row = load(seedFile(directory, seed));
    assert.equal(row.seed, seed);
    return row;
  });
  let replayed;
  let summary;
  if (stage === 'calibration') {
    const eligible = grid().flatMap((_, i) => rows.filter(r => r.pretraining[i].stable).length >= C.calibrationStable ? [i] : []);
    rows.forEach(row => {
      auditCalibration(row, eligible);
      const phaseA = load(path.join(directory, `A-${row.seed}.json`));
      assert.deepEqual(row.pretraining, phaseA.pretraining);
    });
    summary = calibrationSummary(rows);
    const selection = load(path.join(directory, 'selection.json'));
    assert.deepEqual(selection.calibration, summary);
    assert.deepEqual(selection.selected, summary.selected);
    assert.equal(selection.reason, summary.decision);
    assert.deepEqual(selection.sourceHashes, protocol.sourceHashes);
    assert.equal(selection.analysisHash, protocol.sourceHashes['route_differentiation_analysis.js']);
    assert.equal(selection.protocolHash, sha(registry));
    assert.equal(selection.summaryHash, sha(path.join(directory, 'summary.json')));
    const reference = rows[0];
    const a = calibrationA(reference.seed);
    assert.deepEqual(asJSON(eligible.length ? calibrationTasks(a, eligible) : a), reference);
    replayed = reference.seed;
  } else {
    rows.forEach(row => auditDevelopment(row, settings));
    summary = developmentSummary(rows, stage);
    assert.deepEqual(asJSON(develop(seedList[0], settings)), rows[0]);
    replayed = seedList[0];
  }
  assert.deepEqual(summary, load(path.join(directory, 'summary.json')));
  return { stage, seedsReviewed: seedList.length, replayed, status: 'passed', sourceHashesVerified: true,
    seedStreamsVerified: true, startAndFinalScoresVerified: true, budgetVerified: true, summaryRecomputed: true };
}

if (require.main === module) {
  try {
    const directory = path.resolve(process.argv[2]);
    const result = review(directory);
    const file = path.join(directory, 'review.json');
    if (!fs.existsSync(file)) save(file, result);
    else assert.deepEqual(result, load(file));
    console.log(JSON.stringify(result));
  } catch (error) { console.error(error); process.exitCode = 1; }
}

module.exports = { review, auditDevelopment, auditCalibration };
