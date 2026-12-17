'use strict';

const assert = require('node:assert/strict');
const { RNG } = require('./ten_neuron_context_experiment');
const { C, TASKS, ARMS, SHORT_ARMS, DIAGNOSTIC_ARMS, grid, mean } = require('./route_differentiation_core');

function paired(values) {
  if (!values.length) return null;
  assert(values.every(Number.isFinite));
  const n = values.length;
  const sorted = values.slice().sort((a, b) => a - b);
  const rng = new RNG(C.bootstrapSeed);
  const samples = Array.from({ length: C.resamples }, () => {
    let total = 0;
    for (let i = 0; i < n; i++) total += values[rng.int(0, n - 1)];
    return total / n;
  }).sort((a, b) => a - b);
  return { n, mean: mean(values), median: (sorted[(n - 1) >> 1] + sorted[n >> 1]) / 2,
    interval: C.intervalIndices.map(i => samples[i]), positive: values.filter(x => x > 0).length,
    negative: values.filter(x => x < 0).length, equal: values.filter(x => x === 0).length };
}

function taskGate(rows) {
  if (!rows.length) return { n: 0, passes: false, checks: null, means: null };
  const means = { F_C: mean(rows.map(r => r.K.metrics.F)), F_B: mean(rows.map(r => r.B.metrics.F)),
    F_C_minus_B: mean(rows.map(r => r.K.metrics.F - r.B.metrics.F)),
    KAccuracy: mean(rows.map(r => r.K.metrics.accuracy)), FAccuracy: mean(rows.map(r => r.F.metrics.accuracy)) };
  const checks = { interference: means.F_C >= C.minimumInterference, differential: means.F_C_minus_B >= C.minimumDifferential,
    KLearnable: means.KAccuracy >= C.minimumKAccuracy, FLearnable: means.FAccuracy >= C.minimumFAccuracy };
  return { n: rows.length, means, checks, passes: Object.values(checks).every(Boolean) };
}

function learningCurve(branches) {
  return branches[0].trajectory.map(({ window }, i) => {
    const points = branches.map(branch => branch.trajectory[i]);
    return { window, oldLoss: mean(points.map(p => p.old.loss)), oldAccuracy: mean(points.map(p => p.old.accuracy)),
      loss: mean(points.map(p => p.next.loss)), accuracy: mean(points.map(p => p.next.accuracy)) };
  });
}

function calibrationSummary(rows) {
  const settings = grid().map(({ H, eta }, index) => {
    const pretraining = rows.map(row => row.pretraining[index]);
    const stable = rows.filter(row => row.pretraining[index].stable);
    const eligible = stable.length >= C.calibrationStable;
    const qualification = C.qualificationWindows.map((window, i) => {
      const points = pretraining.map(row => row.qualification[i]);
      return { window, loss: mean(points.map(p => p.loss)), accuracy: mean(points.map(p => p.accuracy)),
        passed: points.filter(p => p.accuracy >= C.qualificationAccuracy && p.loss <= C.qualificationLoss).length };
    });
    const candidates = C.qs.map((q, qi) => {
      if (!eligible) return { q, passed: false, reason: ['A_unstable'] };
      const pairs = stable.map(row => row.tasks.find(task => task.index === index)).map(task =>
        ({ B: task.B, K: task.candidates[qi].K, F: task.candidates[qi].F }));
      const gate = taskGate(pairs);
      const reason = Object.entries(gate.checks).filter(([, yes]) => !yes).map(([name]) => name);
      return { q, passed: gate.passes, reason, gate, curves: Object.fromEntries(['B', 'K', 'F'].map(arm =>
        [arm, learningCurve(pairs.map(pair => pair[arm]))])) };
    });
    return { H, eta, stable: stable.length, eligible, qualification, candidates };
  });
  const first = settings.flatMap(({ H, eta, candidates }) => candidates.filter(x => x.passed).map(({ q }) => ({ H, eta, q })))[0];
  return { stage: 'calibration', n: rows.length, settings, selected: first ?? null,
    decision: first ? 'first_passing_in_H_eta_q_order' : 'stop_no_passing_setting' };
}

function means(objectList) {
  return Object.fromEntries(Object.keys(objectList[0]).map(key => [key, mean(objectList.map(item => item[key]))]));
}

const metricKeys = ['F', 'U', 'E'];

function compare(rows, left, right, main = false) {
  const differences = rows.map(({ seed, branches: { C: branches } }) => ({ seed,
    ...Object.fromEntries(metricKeys.map(key => [key, key === 'F' && main
      ? branches[right].metrics[key] - branches[left].metrics[key]
      : branches[left].metrics[key] - branches[right].metrics[key]])) }));
  return { direction: { F: main ? `${right}-${left}` : `${left}-${right}`, U: `${left}-${right}`, E: `${left}-${right}` },
    differences, statistics: Object.fromEntries(metricKeys.map(key => [key, paired(differences.map(row => row[key]))])) };
}

function diagnosis(rows, arm) {
  const points = rows.map(row => {
    const times = row.branches.C[arm].ablations.map(point => {
      const cells = { parentA: point.A.D[row.parent], parentC: point.C.D[row.parent],
        childA: point.A.D[row.child], childC: point.C.D[row.child] };
      return { window: point.window, ...cells, S: (cells.childC - cells.childA) - (cells.parentC - cells.parentA) };
    });
    const end = times.at(-1);
    return { seed: row.seed, times, parentPreference: end.parentA - end.parentC, childPreference: end.childC - end.childA,
      deltaS: end.S - times[0].S };
  });
  const cells = ['parentA', 'parentC', 'childA', 'childC', 'S'];
  return { points, byWindow: C.diagnosticWindows.map((window, i) => ({ window,
    ...Object.fromEntries(cells.map(key => [key, paired(points.map(row => row.times[i][key]))])) })),
    changes: Object.fromEntries(cells.map(key => [key, paired(points.map(row => row.times.at(-1)[key] - row.times[0][key]))])),
    contrasts: Object.fromEntries(['parentPreference', 'childPreference', 'deltaS'].map(key => [key, paired(points.map(row => row[key]))])) };
}

function aggregate(rows) {
  if (!rows.length) return null;
  const arms = {};
  for (const task of TASKS) {
    arms[task] = {};
    for (const arm of task === 'C' ? ARMS : SHORT_ARMS) {
      const branches = rows.map(row => row.branches[task][arm]);
      arms[task][arm] = { metrics: means(branches.map(branch => branch.metrics)), curve: learningCurve(branches),
        highAccuracy: branches.filter(b => b.metrics.accuracy >= C.highAccuracy).length / rows.length,
        preUpdateCurve: branches[0].curve.map((_, i) => means(branches.map(b => b.curve[i]))),
        cost: means(branches.map(({ budget: b }) => ({ count: b.fullCount, work: b.sameDataWork, totalWork: b.totalWork,
          peak: b.peak, matchedCount: b.matched.count, matchedWork: b.matched.work, utilization: b.matched.utilization,
          matchedOldLoss: b.matched.old.loss, matchedOldAccuracy: b.matched.old.accuracy,
          matchedCLoss: b.matched.C.loss, matchedCAccuracy: b.matched.C.accuracy, ...b.diagnostics }))) };
    }
  }
  const primary = compare(rows, 'CD', 'ZD', true);
  const { F, U, E } = primary.statistics;
  const cdAccuracy = arms.C.CD.metrics.accuracy;
  primary.checks = { protection: F.mean >= C.minimumProtection && F.interval[0] > 0,
    speed: U.interval[1] < C.noninferiorityMargin, quality: E.interval[1] < C.noninferiorityMargin && cdAccuracy >= C.minimumCDAccuracy };
  primary.passes = Object.values(primary.checks).every(Boolean);
  primary.failureCounts = {
    protectionBelowThreshold: primary.differences.filter(d => d.F < C.minimumProtection).length,
    speedAtOrAboveMargin: primary.differences.filter(d => d.U >= C.noninferiorityMargin).length,
    qualityAtOrAboveMargin: primary.differences.filter(d => d.E >= C.noninferiorityMargin).length,
    CDAccuracyBelowMinimum: rows.filter(r => r.branches.C.CD.metrics.accuracy < C.minimumCDAccuracy).length,
  };
  return { n: rows.length,
    start: { H: means(rows.map(row => row.old.heldOld)), wide: means(rows.map(row => row.wide.heldOld)) },
    taskGate: taskGate(rows.map(row => ({ B: row.branches.B.K, K: row.branches.C.K, F: row.branches.C.F }))), arms, primary,
    secondary: Object.fromEntries([['ZD', 'Z'], ['CD', 'CU'], ['CD', 'S'], ['CD', 'F'], ['CD', 'FS']].map(([a, b]) =>
      [`${a}-${b}`, compare(rows, a, b)])),
    diagnostics: Object.fromEntries(DIAGNOSTIC_ARMS.map(arm => [arm, diagnosis(rows, arm)])) };
}

function developmentSummary(rows, stage) {
  assert(stage === 'smoke' || stage === 'development');
  const stable = rows.filter(row => row.old.stable);
  const all = aggregate(rows);
  const qualified = aggregate(stable);
  const taskMatched = stage === 'development' && stable.length >= C.developmentStable && qualified.taskGate.passes;
  const primaryPassed = taskMatched ? qualified.primary.passes : null;
  const specializationSupported = primaryPassed === true && Object.values(qualified.diagnostics.CD.contrasts)
    .every(x => x.mean > 0 && x.interval[0] > 0);
  return { stage, settings: rows[0].settings, n: rows.length, stable: stable.length,
    qualifiedSeeds: stable.map(row => row.seed), all, qualified,
    decision: { taskMatched, primaryPassed, specializationSupported: primaryPassed === true ? specializationSupported : null } };
}

module.exports = { paired, taskGate, calibrationSummary, developmentSummary };
