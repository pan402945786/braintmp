'use strict';

const PARAMETERS = Object.freeze({
  maxWidth: 10, patience: 8, minimumImprovement: 0.003,
  targetAccuracy: 0.98, targetLoss: 0.05, pauseAfter: 3,
  restartAccuracy: 0.95, restartLoss: 0.10, restartAfter: 2,
  comparisonWindows: 4, relativeImprovement: 0.02,
});

function makeGrowthController(method, { epochs, schedule = [] }) {
  let best = Infinity;
  let stale = 0;
  let good = 0;
  let bad = 0;
  let paused = false;
  let regressions = 0;
  const recent = [];
  const settings = PARAMETERS;
  const guarded = method === 'S' || method === 'D';

  return function observe(epoch, width, metrics) {
    const events = [];
    const atTarget = metrics.delayedAccuracy >= settings.targetAccuracy && metrics.delayedLoss <= settings.targetLoss;
    const result = (proposal = null, work = 1) => {
      if (proposal && width >= settings.maxWidth) events.push('capacity');
      else if (proposal && epoch >= epochs) events.push('end-of-training');
      else if (proposal && method === 'D' && epochs - epoch < settings.patience) events.push('insufficient-time');
      else if (proposal) {
        events.push('grow');
        stale = 0;
        regressions = 0;
        recent.length = 0;
      }
      return { grow: events.includes('grow'), paused, atTarget, events, proposal, work };
    };

    if (method === 'T') return result(schedule.includes(epoch) ? 'schedule' : null, schedule.length + 1);
    if (guarded) {
      if (paused) {
        const needsCapacity = metrics.delayedAccuracy < settings.restartAccuracy || metrics.delayedLoss > settings.restartLoss;
        bad = needsCapacity ? bad + 1 : 0;
        if (bad >= settings.restartAfter) {
          paused = false;
          good = bad = stale = regressions = 0;
          best = Infinity;
          recent.length = 0;
          events.push('restart');
        }
        return result(null, 6);
      }
      good = atTarget ? good + 1 : 0;
      if (good >= settings.pauseAfter) {
        paused = true;
        events.push('pause');
      }
    }

    if (method !== 'D') {
      if (metrics.loss < best - settings.minimumImprovement) {
        best = metrics.loss;
        stale = 0;
      } else {
        stale++;
      }
      return result(!paused && (!guarded || !atTarget) && stale >= settings.patience ? 'plateau' : null, guarded ? 10 : 4);
    }

    const half = settings.comparisonWindows;
    recent.push({ loss: metrics.delayedLoss, atTarget });
    if (recent.length > 2 * half) recent.shift();
    if (paused || atTarget || recent.length < 2 * half) return result(null, 9);
    const first = recent.slice(0, half);
    const last = recent.slice(half);
    const average = (windows) => windows.reduce((sum, entry) => sum + entry.loss, 0) / windows.length;
    const previousLoss = average(first);
    const progress = (previousLoss - average(last)) / Math.max(previousLoss, settings.targetLoss);
    if (progress < 0) {
      regressions++;
      if (regressions === 2) events.push('regression');
    } else {
      regressions = 0;
    }
    return result(progress >= 0 && progress < settings.relativeImprovement && last.every((entry) => !entry.atTarget)
      ? 'relative-plateau' : null, 28);
  };
}

module.exports = { PARAMETERS, makeGrowthController };
