// Cross-sectional pool depth-level tilt and gradual flat-entry ramp directly
// on top of the untouched head book. Captures persistent relative liquidity
// level (log c_depth[0] vs each symbol's own long-window running mean after
// stripping common market liquidity jumps) while smoothing the j=0 entry shock.
import { cheapest, distance, grossOf, settle } from './descent.js';
import { SYMBOLS } from './universe.js';

const { abs, exp, log, max, min, sqrt, trunc, LN2 } = Math;
const N = SYMBOLS.length;
const GRID = 1e6;
const WINDOW = 504;
const HORIZON = 14;

const AIM = 0.088;
const HISTORY = 60;
const PER_HOUR = 0.094;
const EARLY_RATE = 0.095;
const ADVANCE = 0.6;
const REPAY = 168;
const STEP_INIT = 0.35;
const STEP_NORM = 0.18;

const RAMP = [0.58, 0.82, 0.94];
const DEPTH_ALPHA = 0.032;
const TRACK_RISK = 165;
const COST_IMP = 1.4;
const COST_MULT = 1.05;
const BASE_RATE = 0.00010;

const JUMP_THRESH = 0.08;
const LONG_WIN = 240;
const VAR_PRIOR = 0.0225;
const Z_CLIP = 3.0;
const SMOOTH_F = 1 - exp(-LN2 / 3);

const vec = () => new Float64Array(N);

function mid8(src, buf) {
  for (let i = 0; i < N; i++) {
    const val = src[i];
    let p = i - 1;
    while (p >= 0 && buf[p] > val) {
      buf[p + 1] = buf[p];
      p--;
    }
    buf[p + 1] = val;
  }
  return 0.5 * (buf[3] + buf[4]);
}

function createDepthLevel() {
  const prevC = vec(), gapBuf = vec(), sortBuf = vec();
  const meanD = vec(), varD = new Float64Array(N).fill(VAR_PRIOR);
  const zRaw = vec(), level = vec();
  let mktShift = 0, obs = 0;

  function observe(bars) {
    let filled = false;
    if (obs > 0) {
      for (let i = 0; i < N; i++) gapBuf[i] = log(bars[i].o_depth[0]) - prevC[i];
      const jump = mid8(gapBuf, sortBuf);
      if (abs(jump) > JUMP_THRESH) mktShift += jump;
    }
    let zMean = 0;
    const rate = obs > 0 ? 1 / min(LONG_WIN, obs + 1) : 1;
    const vRate = 1 / min(LONG_WIN, obs + 48);
    for (let i = 0; i < N; i++) {
      const b = bars[i];
      if (b.filled) filled = true;
      const lc = log(b.c_depth[0]);
      prevC[i] = lc;
      const adj = lc - mktShift;
      if (obs === 0) {
        meanD[i] = adj;
      } else {
        const diff = adj - meanD[i];
        meanD[i] += rate * diff;
        varD[i] += vRate * (min(diff * diff, 9 * varD[i]) - varD[i]);
      }
      const z = (adj - meanD[i]) / sqrt(max(0.0025, varD[i]));
      zRaw[i] = z < -Z_CLIP ? -Z_CLIP : z > Z_CLIP ? Z_CLIP : z;
      zMean += zRaw[i] / N;
    }
    for (let i = 0; i < N; i++) {
      const rel = zRaw[i] - zMean;
      level[i] = obs === 0 ? rel : level[i] + (filled ? 0.25 * SMOOTH_F : SMOOTH_F) * (rel - level[i]);
    }
    obs++;
  }

  return { observe, level };
}

function buildProblem(st, tide, own, costs, pred, level, hours) {
  const { Q, a, book, held, trade, idio } = st;
  const B = pred.beta;
  const mktVar = 0.75 * (0.92 * pred.mktP) + 0.15 * own.market + 0.10 * tide.market;
  const horizon = max(1, min(hours === 0 ? 0.8 * HORIZON : HORIZON, WINDOW - hours));
  const ramp = hours < RAMP.length ? RAMP[hours] : 1;

  for (let i = 0; i < N; i++) {
    const b2 = B[i] * B[i];
    const vPred = 1.32 * pred.varP[i] + 0.15 * mktVar * b2;
    idio[i] = 0.75 * vPred + 0.15 * own.own[i] + 0.10 * tide.own[i];
    trade[i] = (COST_MULT * costs[i]) / horizon;
  }

  const pairCov = 0.75 * pred.pairLink * sqrt(idio[2] * idio[5]);
  for (let i = 0; i < N; i++) {
    const row = i * N;
    const imp = COST_IMP * costs[i];
    let pull = 0;
    for (let j = 0; j < N; j++) {
      const pair = (i === 2 && j === 5) || (i === 5 && j === 2) ? pairCov : 0;
      const cov = (i === j ? idio[i] : pair) + mktVar * B[i] * B[j];
      const qij = TRACK_RISK * cov;
      Q[row + j] = qij + (i === j ? imp : 0);
      pull += qij * (ramp * book[j]);
    }
    const alpha = DEPTH_ALPHA * level[i] * sqrt(idio[i]);
    a[i] = alpha + pull + imp * held[i];
  }
}

function finalizeWeights(wBuf, book, prevOut, limit) {
  const g = grossOf(wBuf);
  if (g > 1) {
    const inv = 1 / g;
    for (let i = 0; i < N; i++) wBuf[i] *= inv;
  }
  const far = distance(wBuf, book);
  if (far > limit && far > 0) {
    const share = limit / far;
    for (let i = 0; i < N; i++) wBuf[i] = book[i] + share * (wBuf[i] - book[i]);
  }
  let gFinal = 0;
  for (let i = 0; i < N; i++) {
    const bUnits = trunc(book[i] * GRID);
    const dUnits = trunc((wBuf[i] - bUnits / GRID) * GRID);
    prevOut[i] = (bUnits + dUnits) / GRID;
    gFinal += abs(prevOut[i]);
  }
  const shrink = gFinal > 1 ? 1 / gFinal : 1;
  const out = {};
  for (let i = 0; i < N; i++) {
    const units = trunc(prevOut[i] * shrink * GRID);
    prevOut[i] = units / GRID;
    if (units !== 0) out[SYMBOLS[i]] = prevOut[i];
  }
  return out;
}

export function createDepthTilt() {
  const depth = createDepthLevel();
  const held = vec(), book = vec(), trade = vec(), idio = vec();
  const a = vec(), Q = new Float64Array(N * N);
  const wBuf = vec(), prevOut = vec();
  const st = { Q, a, held, trade, book, idio };
  let hours = 0, spent = 0;

  function decide(tide, own, costs, headRef, pred) {
    for (let i = 0; i < N; i++) book[i] = headRef[SYMBOLS[i]] || 0;
    buildProblem(st, tide, own, costs, pred, depth.level, hours);

    const n = hours + 1;
    const room = EARLY_RATE * hours + 0.6 - spent;
    const credit = ADVANCE * max(0, 1 - (n / REPAY) ** 3);
    const available = PER_HOUR * n + credit - spent;
    const stepCap = hours < RAMP.length ? STEP_INIT : STEP_NORM;
    const limit = min(stepCap, max(0, min(available, room + EARLY_RATE)));
    const reserve = max(0, min(room, 2 * available));
    const premium = 1 + 1.5 * exp(-reserve / 0.5);
    const pace = (HISTORY * AIM + spent) / (HISTORY + hours);
    const rateExp = max(-2.5, min(3.5, 2.2 * (pace / AIM - 1)));
    const price = BASE_RATE * exp(rateExp) * premium;

    wBuf.set(held);
    cheapest(wBuf, (more) => settle(wBuf, st, price + more), (x) => distance(x, book) <= limit);

    const out = finalizeWeights(wBuf, book, prevOut, limit);
    held.set(prevOut);
    spent += distance(prevOut, book);
    hours++;
    return out;
  }

  return { observe: depth.observe, decide };
}
