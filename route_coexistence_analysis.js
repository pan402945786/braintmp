'use strict';

const assert = require('node:assert/strict');
const { mean } = require('./route_differentiation_core');
const { RNG } = require('./ten_neuron_context_experiment');
const { VERSION, settings, groups } = require('./route_coexistence_core');

const passes = score => score.accuracy >= settings.dualAccuracy;
const dual = point => passes(point.A) && passes(point.next);
const last = row => row.scores.at(-1);
const pct = value => `${(100 * value).toFixed(1)}%`;
const pp = value => `${value > 0 ? '+' : ''}${(100 * value).toFixed(1)}`;
const fmt = value => value.toFixed(3);
const count = (rows, test) => rows.filter(test).length;
const average = (rows, select) => mean(rows.map(select));

function pairComparison(rows, joint, sequential) {
  if (!rows.length) return null;
  const cells = { both: 0, jointOnly: 0, sequentialOnly: 0, neither: 0 };
  const differences = rows.map(row => {
    const one = dual(last(row.arms[joint]));
    const two = dual(last(row.arms[sequential]));
    cells[one ? (two ? 'both' : 'jointOnly') : (two ? 'sequentialOnly' : 'neither')]++;
    return Number(one) - Number(two);
  });
  const netPairs = cells.jointOnly - cells.sequentialOnly;
  const rng = new RNG(settings.bootstrap.seed);
  const draws = Array.from({ length: settings.bootstrap.resamples }, () => {
    let net = 0;
    for (let i = 0; i < rows.length; i++) net += differences[rng.int(0, rows.length - 1)];
    return net / rows.length;
  }).sort((a, b) => a - b);
  return { ...cells, netPairs, difference: netPairs / rows.length, interval: settings.bootstrap.indices.map(i => draws[i]) };
}

function aggregateDiagnostics(arms) {
  return arms[0].diagnostics.map(({ window, ticks }, i) => ({ window, ticks: ticks.map(({ tick, ...metrics }, j) => ({
    tick, ...Object.fromEntries(Object.keys(metrics).map(key => [key, average(arms, arm => arm.diagnostics[i].ticks[j][key])])),
  })) }));
}

function population(rows) {
  if (!rows.length) return null;
  const arms = Object.fromEntries(Object.keys(groups).map(name => {
    const values = rows.map(row => row.arms[name]);
    const final = values.map(last);
    const scores = values[0].scores.map(({ window }, i) => ({ window,
      A: { accuracy: average(values, arm => arm.scores[i].A.accuracy), loss: average(values, arm => arm.scores[i].A.loss) },
      next: { accuracy: average(values, arm => arm.scores[i].next.accuracy), loss: average(values, arm => arm.scores[i].next.loss) },
      minAccuracy: average(values, arm => arm.scores[i].minAccuracy), dual: count(values, arm => dual(arm.scores[i])),
    }));
    return [name, {
      final: { ...scores.at(-1), onlyA: count(final, p => passes(p.A) && !passes(p.next)),
        onlyNext: count(final, p => !passes(p.A) && passes(p.next)), neither: count(final, p => !passes(p.A) && !passes(p.next)) },
      stableDual: count(values, arm => arm.scores.filter(p => settings.stabilityWindows.includes(p.window)).every(dual)),
      scores, diagnostics: aggregateDiagnostics(values),
      ...(values[0].FUE ? { FUE: Object.fromEntries(['F', 'U', 'E'].map(key => [key, average(values, arm => arm.FUE[key])])) } : {}),
    }];
  }));
  return { n: rows.length, arms, comparisons: {
    AC: pairComparison(rows, 'jointAC', 'sequentialAC'), AB: pairComparison(rows, 'jointAB', 'sequentialAB'),
  } };
}

function summarize(rows, stage) {
  const stable = rows.filter(row => row.stable);
  const all = population(rows);
  const qualified = population(stable);
  const gate = stage === 'development' ? {
    oldStable: stable.length >= settings.stableRequired,
    jointAC: all.arms.jointAC.final.dual >= settings.jointRequired,
    jointAB: all.arms.jointAB.final.dual >= settings.jointRequired,
    sequentialAC: all.arms.sequentialAC.final.dual >= settings.jointRequired,
    margin: all.comparisons.AC.netPairs >= settings.minNetPairs,
    interval: all.comparisons.AC.interval[0] > settings.intervalLowerStrict,
  } : null;
  return { version: VERSION, stage, evaluatedSeeds: rows.map(row => row.seed), stableSeeds: stable.map(row => row.seed),
    plateauSeeds: rows.filter(row => row.plateau).map(row => row.seed), qualification: settings.qualificationWindows.map((window, i) => ({
      window, pass: count(rows, row => row.qualification[i].accuracy >= settings.qualificationAccuracy &&
        row.qualification[i].loss <= settings.qualificationLoss),
      plateau: count(rows, row => Math.abs(row.qualification[i].accuracy - settings.plateauCenter) <= settings.plateauTolerance),
    })), gate, all, qualified };
}

const labels = { jointAC: '联合 AC', sequentialAC: '顺序 AC', jointAB: '联合 AB', sequentialAB: '顺序 AB' };
function populationTable(pop) {
  if (!pop) return ['本子集为空。'];
  return [
    '| 组别 | A 平均准确率 | 新任务平均准确率 | 逐种子较低准确率的均值 | 双达标 | 末三点均双达标 | 仅 A | 仅新任务 | 均未达标 | A / 新任务平均损失 |',
    '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ...Object.entries(pop.arms).map(([name, { final, stableDual }]) =>
      `| ${labels[name]} | ${pct(final.A.accuracy)} | ${pct(final.next.accuracy)} | ${pct(final.minAccuracy)} | ${final.dual}/${pop.n} | ${stableDual}/${pop.n} | ${final.onlyA} | ${final.onlyNext} | ${final.neither} | ${fmt(final.A.loss)} / ${fmt(final.next.loss)} |`),
    '',
    '| 任务对 | 两组都达标 | 仅联合达标 | 仅顺序达标 | 两组都未双达标 | 联合减顺序（百分点） | 95% 配对区间（百分点） |',
    '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ...Object.entries(pop.comparisons).map(([task, x]) =>
      `| ${task} | ${x.both} | ${x.jointOnly} | ${x.sequentialOnly} | ${x.neither} | ${pp(x.difference)} | [${x.interval.map(pp).join(', ')}] |`),
    '',
    '| 顺序组 | F 旧任务末损失减切换前 | U 新任务最初 32 窗更新前平均损失 | E 新任务末损失 |',
    '| --- | ---: | ---: | ---: |',
    ...Object.entries(pop.arms).filter(([, arm]) => arm.FUE).map(([name, { FUE }]) =>
      `| ${labels[name]} | ${fmt(FUE.F)} | ${fmt(FUE.U)} | ${fmt(FUE.E)} |`),
  ];
}

function decision(summary) {
  const { gate, qualified } = summary;
  const text = [];
  if (!gate.oldStable) text.push('A 学稳门槛未过。顺序干扰的解释优先查看切换前学稳子集，并保留全体种子配对结果。');
  if (gate.jointAC && gate.sequentialAC) text.push('两种 AC 日程均过共存门槛。下一步按计划复核与 4D 的差异。');
  else if (gate.jointAC && gate.margin && gate.interval && qualified?.arms.sequentialAC.final.onlyNext > 0) {
    text.push('联合 AC 达到共存门槛，顺序差异过线，且部分切换前 A 学稳的种子出现功能替换。可依据逐拍结果选取一个环节检验因果。');
  } else if (!gate.jointAC && gate.jointAB) {
    text.push('联合 AB 过线而联合 AC 未过线。下一步优先检查相似入口条件下的联合优化。');
  } else if (!gate.jointAC && !gate.jointAB) {
    text.push('两个联合组均未过线。按计划优先检查共同训练日程、优化停滞与表达能力。一次训练配置的失败不足以判定 H=4 的理论容量。');
  } else text.push('联合 AC 过共存门槛。顺序差异和功能替换证据按各自判据报告。');
  return text;
}

function report(summary) {
  const { all, gate, qualified } = summary;
  const jointAC = all.arms.jointAC;
  const sequentialAC = all.arms.sequentialAC;
  const names = Object.keys(groups);
  const status = state => state ? '通过' : '未通过';
  return [
    `# 实验 4F · ${summary.stage === 'smoke' ? '工程试跑' : '开发实验'}`, '',
    `H=4，学习率 0.015。${all.n} 个四组配对种子，每组每个种子完成 184 窗和 11,040 次更新。评分覆盖第 1–11 拍。`, '',
    ...(gate ? [
      '## 预设判据', '',
      '| 判据 | 实测 | 判断 |', '| --- | ---: | --- |',
      `| 顺序 A 预训练学稳 ≥36/40 | ${summary.stableSeeds.length}/${all.n} | ${status(gate.oldStable)} |`,
      `| 联合 AC 双达标 ≥32/40 | ${jointAC.final.dual}/${all.n} | ${status(gate.jointAC)} |`,
      `| 联合 AC 减顺序 AC ≥20 个百分点 | ${pp(all.comparisons.AC.difference)} | ${status(gate.margin)} |`,
      `| 95% 配对区间下界 >0 | ${pp(all.comparisons.AC.interval[0])} 个百分点 | ${status(gate.interval)} |`, '',
    ] : ['正式判据仅适用于 40 种子的开发实验。', '']),
    `三次资格检查均位于 17/22 ±0.5 个百分点的种子有 ${summary.plateauSeeds.length}/${all.n} 个。`, '',
    '## 末窗功能', '', ...populationTable(all), '',
    `## 切换前 A 学稳子集（${summary.stableSeeds.length}/${all.n}）`, '', ...populationTable(qualified), '',
    '子集对四组使用相同种子。顺序组中仅新任务达标的末窗归为功能替换。', '',
    '## A 准确率轨迹（全体种子均值）', '',
    '| 总窗 | ' + names.map(name => labels[name]).join(' | ') + ' |', '| ---: | ---: | ---: | ---: | ---: |',
    ...settings.evalWindows.map((window, i) => `| ${window} | ${names.map(name => pct(all.arms[name].scores[i].A.accuracy)).join(' | ')} |`), '',
    '## 末窗逐拍诊断（全体种子均值）', '',
    '最近中心判别按入口编号和拍次拟合，使用独立检验对。第 0 拍是入口拍，功能达标准确率只含延迟拍。完整距离、打乱标签基线和输出指标见 `summary.json`。', '',
    '| 拍 | 联合 AC 判别 | 顺序 AC 判别 | 联合 AC 两侧都对 | 顺序 AC 两侧都对 | 联合 AB 判别 | 顺序 AB 判别 |',
    '| ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ...jointAC.diagnostics.at(-1).ticks.map((p, i) => {
      const seq = sequentialAC.diagnostics.at(-1).ticks[i];
      return `| ${p.tick} | ${pct(p.probe)} | ${pct(seq.probe)} | ${pct(p.bothCorrect)} | ${pct(seq.bothCorrect)} | ${pct(all.arms.jointAB.diagnostics.at(-1).ticks[i].probe)} | ${pct(all.arms.sequentialAB.diagnostics.at(-1).ticks[i].probe)} |`;
    }), '',
    '逐拍结果只定位可读性与输出的关系。最近中心判别不足以检验全部可读信息。跨任务距离使用同噪声配对，同任务距离使用同入口下不同噪声的邻对。', '',
    ...(gate ? ['## 按预设规则判读', '', ...decision(summary), ''] : []),
    '逐种子 JSON 包含评分、逐拍指标、模型快照和数据哈希。`protocol.json` 记录运行前规则。`review.json` 记录复核与完整回放。', '',
  ].join('\n');
}

module.exports = { pairComparison, summarize, report };
