// Conditional volatility / SNR exposure scaling with a cost-aware L1 no-trade
// zone directly on the untouched head book. Compresses portfolio variance
// (Sharpe denominator) during high-vol / thin-depth hours while damping
// micro-turnover in expensive pools.
import { distance, grossOf } from './descent.js';
import { SYMBOLS } from './universe.js';

const { abs, exp, log, max, min, sign, sqrt, trunc, LN2 } = Math;
const N = SYMBOLS.length;
const GRID = 1e6;
const AIM = 0.089;
const HISTORY = 60;
const PER_HOUR = 0.135;
const EARLY_RATE = 0.138;
const ADVANCE = 2.4;
const REPAY = 336;
const STEP = 0.30;

const VOL_ELAST = 0.42;
const SNR_ELAST = 0.14;
const COST_ELAST = 0.08;
const SCALE_SMOOTH = 0.55;
const S_MIN = 0.60;
const S_MAX = 1.35;
const BAND_K = 0.010;
const BAND_CAP = 0.035;
const F_BASE = 1 - exp(-LN2 / 120);

const clip = (x, lo, hi) => (x < lo ? lo : x > hi ? hi : x);
const vector = () => new Float64Array(N);

function portfolioStats(book, tide, own, currents, costs, pred, idio) {
  const B = pred.beta;
  const mktVar = 0.78 * (0.92 * pred.mktP) + 0.12 * own.market + 0.10 * tide.market;
  let portBeta = 0, idioVar = 0, portMu = 0, gross = 0, costSum = 0;

  for (let i = 0; i < N; i++) {
    const b2 = B[i] * B[i];
    const vPred = 1.32 * pred.varP[i] + 0.15 * mktVar * b2;
    idio[i] = 0.78 * vPred + 0.12 * own.own[i] + 0.10 * tide.own[i];
    const baseDrift = 0.30 * tide.drift[i] + 0.25 * own.drift[i] + 0.25 * own.nextDrift[i] + 0.20 * currents.drift[i];
    const mu = 0.58 * pred.mu[i] + 0.42 * baseDrift + 0.5 * (idio[i] + mktVar * b2);
    const wi = book[i];
    const aw = abs(wi);
    gross += aw;
    costSum += aw * costs[i];
    portBeta += B[i] * wi;
    idioVar += idio[i] * wi * wi;
    portMu += mu * wi;
  }

  const pairCov = 0.75 * pred.pairLink * sqrt(idio[2] * idio[5]);
  const portVar = max(1e-10, mktVar * portBeta * portBeta + idioVar + 2 * pairCov * book[2] * book[5]);
  const portSd = sqrt(portVar);
  const unitSd = portSd / max(0.15, gross);
  const unitSnr = portMu / max(1e-6, portSd);
  const avgCost = costSum / max(0.05, gross);
  return { gross, unitSd, unitSnr, avgCost };
}

function applyDeadband(w, book, prevOut, costs, idio, scale, bandMult) {
  for (let i = 0; i < N; i++) {
    const target = scale * book[i];
    const band = min(BAND_CAP, bandMult * BAND_K * (costs[i] / max(0.002, sqrt(idio[i]))));
    const diff = target - prevOut[i];
    const ad = abs(diff);
    w[i] = ad <= band ? prevOut[i] : prevOut[i] + sign(diff) * (ad - band);
  }
}

function projectAndQuantize(w, book, prevOut, limit) {
  const g = grossOf(w);
  if (g > 1) {
    const inv = 1 / g;
    for (let i = 0; i < N; i++) w[i] *= inv;
  }
  const far = distance(w, book);
  if (far > limit && far > 0) {
    const share = limit / far;
    for (let i = 0; i < N; i++) w[i] = book[i] + share * (w[i] - book[i]);
  }
  let g2 = 0;
  for (let i = 0; i < N; i++) {
    w[i] = trunc(w[i] * GRID) / GRID;
    g2 += abs(w[i]);
  }
  const shrink = g2 > 1 ? 1 / g2 : 1;
  const out = {};
  for (let i = 0; i < N; i++) {
    const units = trunc(w[i] * shrink * GRID);
    prevOut[i] = units / GRID;
    if (units !== 0) out[SYMBOLS[i]] = prevOut[i];
  }
  return out;
}

export function createVolScale() {
  const book = vector(), idio = vector(), w = vector(), prevOut = vector();
  let hours = 0, spent = 0, logS = 0;
  let logSdBase = 0, snrBase = 0, logCostBase = 0, hasBase = false;

  function decide(tide, own, currents, costs, headRef, pred) {
    for (let i = 0; i < N; i++) book[i] = headRef[SYMBOLS[i]] || 0;
    const { gross, unitSd, unitSnr, avgCost } = portfolioStats(book, tide, own, currents, costs, pred, idio);
    const lSd = log(max(1e-5, unitSd));
    const lCost = log(max(1e-6, avgCost));

    if (!hasBase) {
      logSdBase = lSd;
      snrBase = unitSnr;
      logCostBase = lCost;
      hasBase = true;
    } else {
      logSdBase += F_BASE * (lSd - logSdBase);
      snrBase += F_BASE * (unitSnr - snrBase);
      logCostBase += F_BASE * (lCost - logCostBase);
    }

    const dVol = clip(lSd - logSdBase, -1.2, 1.2);
    const dSnr = clip((unitSnr - snrBase) / 0.12, -1.5, 1.5);
    const dCost = clip(lCost - logCostBase, -1.0, 1.0);
    const rawLogS = gross < 1e-4 ? 0 : -VOL_ELAST * dVol + SNR_ELAST * dSnr - COST_ELAST * dCost;
    logS = hours === 0 ? rawLogS : logS + SCALE_SMOOTH * (rawLogS - logS);

    const n = hours + 1;
    const room = EARLY_RATE * hours + 2.5 - spent;
    const credit = ADVANCE * max(0, 1 - (n / REPAY) ** 3);
    const available = PER_HOUR * n + credit - spent;
    const limit = min(STEP, max(0, min(available, room + EARLY_RATE)));

    const pace = (HISTORY * AIM + spent) / (HISTORY + hours);
    const gain = clip(exp(-1.8 * (pace / AIM - 1)), 0.25, 2.2);
    const scale = clip(exp(gain * logS), S_MIN, S_MAX);
    const bandMult = clip(gain, 0.35, 1.8);

    applyDeadband(w, book, prevOut, costs, idio, scale, bandMult);
    const out = projectAndQuantize(w, book, prevOut, limit);
    spent += distance(prevOut, book);
    hours++;
    return out;
  }

  return { decide };
}
