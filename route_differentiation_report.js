'use strict';

const { C, ARMS, DIAGNOSTIC_ARMS } = require('./route_differentiation_core');

const f = n => Number.isFinite(n) ? n.toFixed(5) : '—';
const pct = n => Number.isFinite(n) ? `${(100 * n).toFixed(2)}%` : '—';
const interval = stat => `${f(stat.mean)} [${stat.interval.map(f).join(', ')}]`;
const status = value => value === true ? '通过' : value === false ? '未通过' : '未判定';
const reasons = { A_unstable: 'A 学稳不足', interference: 'C 的遗忘低于门槛', differential: 'C 相对 B 的额外遗忘低于门槛',
  KLearnable: 'K 的 C 学习不足', FLearnable: '固定宽网络 F 的 C 学习不足' };

function table(header, rows) {
  const line = cells => `| ${cells.join(' | ')} |`;
  return [line(header), line(header.map(() => '---')), ...rows.map(line)].join('\n');
}

function taskCurves(series) {
  return table(['窗', ...Object.keys(series)], C.checkpoints.map((window, i) => [window,
    ...Object.values(series).map(points => `${f(points[i].loss)} / ${pct(points[i].accuracy)}`)]));
}

function calibrationReport(summary) {
  const rows = summary.settings.flatMap(({ H, eta, stable, candidates }) => candidates.map(({ q, passed, reason, gate }) => {
    const m = gate?.means;
    return [H, eta, q.toFixed(2), `${stable}/${summary.n}`, f(m?.F_C), f(m?.F_B), f(m?.F_C_minus_B),
      pct(m?.KAccuracy), pct(m?.FAccuracy), passed ? '通过' : reason.map(key => reasons[key]).join('、')];
  }));
  const selected = summary.selected;
  const eligible = summary.settings.filter(x => x.eligible).length;
  const pretraining = table(['H', 'η', '第 112 窗', '第 116 窗', '第 120 窗', '三次都通过'], summary.settings.map(x =>
    [x.H, x.eta, ...x.qualification.map(q => `${q.passed}/${summary.n}，${pct(q.accuracy)}，${f(q.loss)}`), `${x.stable}/${summary.n}`]));
  const curves = summary.settings.flatMap(s => s.candidates.filter(x => x.curves).map(x =>
    [`#### H=${s.H}，η=${s.eta}，q=${x.q}`, taskCurves({ 'K 学 B': x.curves.B, 'K 学 C': x.curves.K, 'F 学 C': x.curves.F })])).flat();
  return [selected ? `校准通过。按 H、η、q 的升序锁定 H=${selected.H}、η=${selected.eta}、q=${selected.q}。` :
    '校准未通过。按协议在校准结束后停止。',
  '## 1. A 是否学稳',
  `20 个独立种子在每套 H、η 下完整训练 120 窗。${eligible}/8 套达到 18/20 的资格门槛。下表单窗列依次为通过数、20 种子平均延迟准确率与损失。`,
  pretraining, '## 2. C 是否有可测干扰',
  '校准要求 K 的 C 遗忘至少 0.05 nat/拍，C 相对 B 的额外遗忘至少 0.02 nat/拍，且 K、F 的 C 末窗准确率分别至少 80% 和 90%。仅汇总通过 A 资格的共同种子。',
  table(['H', 'η', 'q', 'A 学稳', 'F_K,C', 'F_K,B', 'F_K,C − F_K,B', 'K C 准确率', 'F C 准确率', '判定'], rows),
  ...(eligible ? ['各检查点显示新任务留出损失（nat/拍）及延迟准确率。', ...curves] :
    ['A 资格门槛阻止了 B、C 分支运行。表中的空项表示缺少估计。']),
  ...(selected ? [] : ['## 3–6. 机制、减速、阻断与成本',
    '40 种子开发实验及其机制比较、阻断诊断、阶段预算比较均按校准门槛停止。冒烟数据仅用于验收流水线。',
    '## 下一步实验',
    eligible ? '另立协议，用新种子比较 B、C 的入口相似度与新旧任务梯度方向，验证两者是否形成可区分的干扰。' :
      '另立一轮 A 可学性实验，用新种子比较旧任务的训练长度，预注册资格判据，复测三次独立检查的稳定性。'])];
}

function comparisonTable(group) {
  return table(['比较', 'F 的差值方向与均值 [95% 区间]', 'U 的差值方向与均值 [95% 区间]', 'E 的差值方向与均值 [95% 区间]'],
    [['CD 对 ZD（主）', group.primary], ...Object.entries(group.secondary)].map(([name, pair]) =>
      [name, ...['F', 'U', 'E'].map(key => `${pair.direction[key]} ${interval(pair.statistics[key])}`)]));
}

function population(name, g) {
  if (!g) return [`### ${name}`, '共同种子数为零。'];
  return [`### ${name}（${g.n} 种子）`,
    `A 末快照的平均损失、准确率分别为 H ${f(g.start.H.loss)} / ${pct(g.start.H.accuracy)}，H+1 ${f(g.start.wide.loss)} / ${pct(g.start.wide.accuracy)}。`,
    table(['方法', 'F', 'U', 'E', 'C 末准确率', '≥95% 比例'], ARMS.map(arm => {
      const a = g.arms.C[arm];
      return [arm, f(a.metrics.F), f(a.metrics.U), f(a.metrics.E), pct(a.metrics.accuracy), pct(a.highAccuracy)];
    })), comparisonTable(g),
    table(['主比较指标', '中位数', '正/负/同'], Object.entries(g.primary.statistics).map(([key, stat]) =>
      [key, f(stat.median), `${stat.positive}/${stat.negative}/${stat.equal}`])),
    `逐种子触及失败条件的计数分别为保护增量不足 ${g.primary.failureCounts.protectionBelowThreshold}，速度差达到界值 ${g.primary.failureCounts.speedAtOrAboveMargin}，最终损失差达到界值 ${g.primary.failureCounts.qualityAtOrAboveMargin}，CD 最终准确率不足 ${g.primary.failureCounts.CDAccuracyBelowMinimum}。`,
    `三项聚合判据分别为保护${status(g.primary.checks.protection)}，速度${status(g.primary.checks.speed)}，终点质量${status(g.primary.checks.quality)}。`];
}

function developmentReport(s) {
  if (s.stage === 'smoke') {
    const births = s.all.arms.C.CD.cost;
    return ['3 个冒烟种子完整执行两个阶段及所有分流。冒烟设置固定为候选网格首项。',
      `A 学稳 ${s.stable}/${s.n}，该数字只描述冒烟。CD 主终点训练 ${births.count} 个片段，共同预算端点训练 ${births.matchedCount} 个片段，预算利用率 ${pct(births.utilization)}。`,
      '逐种子记录包含出生前后预测差、阻断恢复检查、评分轨迹和成本。运行复核入口可查看独立完整种子回放。'];
  }
  const { qualified: q, all, decision: d } = s;
  const g = q ?? all;
  const gate = g.taskGate.means;
  const reduced = g.secondary['CD-S'].statistics;
  const sNoWorse = ['F', 'U', 'E'].every(key => reduced[key].mean >= 0);
  const next = !d.taskMatched ? '另立协议，在独立种子上复测 C 与 B 的可区分干扰和 A 的稳定性。' :
    !d.primaryPassed ? '另立协议，固定出生时点和结构，在独立种子上单独检验旧参数与新增参数的学习率分配。' :
      !d.specializationSupported ? '另立协议，在独立种子上复核复制出边比例及其对阻断差值的影响。' :
        '另立协议，固定出生时点和结构，用独立种子比较基于训练梯度冲突、读出范数和随机选取的母单元。';
  return [`设置为 H=${s.settings.H}、η=${s.settings.eta}、q=${s.settings.q}。40 个独立开发种子全部纳入全体结果。`,
    '## 1. A 是否学稳', `${s.stable}/${s.n} 个种子通过三次 A 检查，资格条件要求至少 36 个。`,
    '## 2. C 是否有可测干扰',
    `${q ? '共同种子' : '全体种子'}中 K 的平均 C 遗忘为 ${f(gate.F_C)}，平均 B 遗忘为 ${f(gate.F_B)}，种子内差值均值为 ${f(gate.F_C_minus_B)} nat/拍。K、F 的 C 末窗准确率为 ${pct(gate.KAccuracy)}、${pct(gate.FAccuracy)}。开发任务匹配${status(d.taskMatched)}。`,
    '新任务留出损失（nat/拍）及延迟准确率。',
    taskCurves({ 'K 学 B': g.arms.B.K.curve, 'K 学 C': g.arms.C.K.curve, 'F 学 C': g.arms.C.F.curve,
      'ZD 学 C': g.arms.C.ZD.curve, 'CD 学 C': g.arms.C.CD.curve }),
    '## 3. 复制是否更保护旧能力且学得动新任务',
    `主比较判定为${status(d.primaryPassed)}。种子内差值按整对重采样 10,000 次。次要比较和阻断均为探索分析。`,
    ...population('A 学稳共同种子', q), ...population('全体种子', all),
    '## 4. 只降学习率能否做到',
    `S 对 CD 的三项均值${sNoWorse ? '均不差，结果不支持生长为必要条件' : '至少一项更差，需结合对应配对区间解释'}。S 与两种大网络的比较均使用同片段数。`,
    '## 5. 阻断是否支持母子分工',
    `预期分工证据${d.specializationSupported === true ? '达到探索门槛' : '未达到判定条件'}。四格及 S 以种子为单位给出均值和 95% 区间。`,
    ...DIAGNOSTIC_ARMS.flatMap(arm => {
      const diag = g.diagnostics[arm];
      return [`### ${arm}`, table(['窗', '母 A', '母 C', '子 A', '子 C', 'S'],
        [...diag.byWindow, { window: '64−0', ...diag.changes }].map(point =>
          [point.window, ...['parentA', 'parentC', 'childA', 'childC', 'S'].map(key => interval(point[key]))])),
      `末窗母单元 A 偏好 ${interval(diag.contrasts.parentPreference)}，子单元 C 偏好 ${interval(diag.contrasts.childPreference)}，分化变化 ${interval(diag.contrasts.deltaS)}。`];
    }),
    '## 6. 固定宽度对照和代价',
    '工作量为约定的近似值。共同预算只覆盖第二阶段，表中预算端点评分与同片段数的主比较分别报告。',
    table(['方法', '第二阶段片段', '第二阶段工作量', '全程工作量', '峰值权重', '预算内片段', '预算利用率', '预算端点 A / C 损失', '出生 / 阻断诊断工作量'],
      ARMS.map(arm => {
        const b = g.arms.C[arm].cost;
        return [arm, b.count, Math.round(b.work), Math.round(b.totalWork), b.peak, b.matchedCount, pct(b.utilization),
          `${f(b.matchedOldLoss)} / ${f(b.matchedCLoss)}`, `${Math.round(b.birthForward)} / ${Math.round(b.ablationForward)}`];
      })), '## 下一步实验', next];
}

function report(summary, protocol) {
  const stageText = { smoke: '冒烟', calibration: '校准', development: '开发' };
  return [`# 实验 4D v1 · ${stageText[summary.stage]}报告`,
    '2026-12-14。实验使用 5 输入、3 输出、12 拍的 tanh 循环网络，评分计第 1 至 11 拍。',
    ...(summary.stage === 'calibration' ? calibrationReport(summary) : developmentReport(summary)),
    '## 审计材料',
    `种子核对覆盖 ${protocol.seedAudit.historyCount} 个历史种子及 ${protocol.seedAudit.plannedCount} 个已开放的 4D 种子。两组 A/C 线索的噪声支持间隔为 ${protocol.cueSeparation.map(x => f(x.margin)).join('、')}。`,
    '阶段参数和哈希见 [protocol.json](protocol.json)。汇总和学习曲线见 [summary.json](summary.json)。逐种子记录与报告同目录。复核结果见 [review.json](review.json)。',
    ...(summary.stage === 'calibration' ? ['校准选择及分析哈希见 [selection.json](selection.json)。'] : []),
    ''].join('\n\n');
}

module.exports = { report };
