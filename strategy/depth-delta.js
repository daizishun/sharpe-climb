// Zero-lag delta-space pool depth-level tilt on the untouched head book.
// Trading friction is charged strictly on delta_t - delta_{t-1} (by anchoring
// settle's held vector at headRef + prevDelta), so the portfolio tracks every
// headRef rebalance with zero lag while spending the move budget purely on
// persistent cross-sectional depth-level deviations.
import { cheapest, distance, grossOf, settle } from './descent.js';
import { SYMBOLS } from './universe.js';

const { abs, exp, log, max, min, sqrt, trunc, LN2 } = Math;
const N = SYMBOLS.length;
const GRID = 1e6;
const HORIZON = 36;

const AIM = 0.088;
const HISTORY = 60;
const PER_HOUR = 0.094;
const EARLY_RATE = 0.094;
const ADVANCE = 0.25;
const REPAY = 168;
const STEP_CAP = 0.16;

const DEPTH_ALPHA = 0.028;
const TRACK_RISK = 160;
const IMP_D = 0.35;
const BASE_RATE = 0.00006;

const JUMP_THRESH = 0.08;
const LONG_WIN = 240;
const VAR_INIT = 0.0225;
const Z_CLIP = 3.0;
const ALPHA_SM = 1 - exp(-LN2 / 3);

const zeros = () => new Float64Array(N);

function median8(arr, tmp) {
  for (let i = 0; i < N; i++) {
    const x = arr[i];
    let j = i - 1;
    while (j >= 0 && tmp[j] > x) {
      tmp[j + 1] = tmp[j];
      j--;
    }
    tmp[j + 1] = x;
  }
  return 0.5 * (tmp[3] + tmp[4]);
}

function createDepthTracker() {
  const prevLogC = zeros(), jumpBuf = zeros(), sortBuf = zeros();
  const mu = zeros(), v = new Float64Array(N).fill(VAR_INIT);
  const zBuf = zeros(), level = zeros();
  let shift = 0, count = 0;

  function observe(bars) {
    let filled = false;
    if (count > 0) {
      for (let i = 0; i < N; i++) jumpBuf[i] = log(bars[i].o_depth[0]) - prevLogC[i];
      const jmp = median8(jumpBuf, sortBuf);
      if (abs(jmp) > JUMP_THRESH) shift += jmp;
    }
    const mRate = count > 0 ? 1 / min(LONG_WIN, count + 1) : 1;
    const vRate = 1 / min(LONG_WIN, count + 48);
    let zAvg = 0;
    for (let i = 0; i < N; i++) {
      const b = bars[i];
      if (b.filled) filled = true;
      const lc = log(b.c_depth[0]);
      prevLogC[i] = lc;
      const adj = lc - shift;
      if (count === 0) {
        mu[i] = adj;
      } else {
        const err = adj - mu[i];
        mu[i] += mRate * err;
        v[i] += vRate * (min(err * err, 9 * v[i]) - v[i]);
      }
      const z = (adj - mu[i]) / sqrt(max(0.0025, v[i]));
      zBuf[i] = z < -Z_CLIP ? -Z_CLIP : z > Z_CLIP ? Z_CLIP : z;
      zAvg += zBuf[i] / N;
    }
    const step = filled ? 0.25 * ALPHA_SM : ALPHA_SM;
    for (let i = 0; i < N; i++) {
      const rel = zBuf[i] - zAvg;
      level[i] = count === 0 ? rel : level[i] + step * (rel - level[i]);
    }
    count++;
  }

  return { observe, level };
}

function setupDeltaQp(st, tide, own, costs, pred, level) {
  const { Q, a, book, held, trade, idio, prevDelta } = st;
  const B = pred.beta;
  const mktVar = 0.75 * (0.92 * pred.mktP) + 0.15 * own.market + 0.10 * tide.market;

  for (let i = 0; i < N; i++) {
    const b2 = B[i] * B[i];
    const vPred = 1.32 * pred.varP[i] + 0.15 * mktVar * b2;
    idio[i] = 0.75 * vPred + 0.15 * own.own[i] + 0.10 * tide.own[i];
    // Anchor at book + prevDelta so |w - held| == |delta_t - delta_{t-1}| (zero lag on headRef).
    held[i] = book[i] + prevDelta[i];
    trade[i] = costs[i] / HORIZON;
  }

  const pairCov = 0.75 * pred.pairLink * sqrt(idio[2] * idio[5]);
  for (let i = 0; i < N; i++) {
    const row = i * N;
    const imp = IMP_D * costs[i];
    let pull = 0;
    for (let j = 0; j < N; j++) {
      const pair = (i === 2 && j === 5) || (i === 5 && j === 2) ? pairCov : 0;
      const cov = (i === j ? idio[i] : pair) + mktVar * B[i] * B[j];
      const qij = TRACK_RISK * cov;
      Q[row + j] = qij + (i === j ? imp : 0);
      pull += qij * book[j];
    }
    a[i] = DEPTH_ALPHA * level[i] * sqrt(idio[i]) + pull + imp * held[i];
  }
}

function quantizeDelta(wBuf, book, outVec, prevDelta, limit) {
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
  let gSum = 0;
  for (let i = 0; i < N; i++) {
    const bU = trunc(book[i] * GRID);
    const dU = trunc((wBuf[i] - bU / GRID) * GRID);
    outVec[i] = (bU + dU) / GRID;
    gSum += abs(outVec[i]);
  }
  const shrink = gSum > 1 ? 1 / gSum : 1;
  const out = {};
  for (let i = 0; i < N; i++) {
    const units = trunc(outVec[i] * shrink * GRID);
    const wi = units / GRID;
    outVec[i] = wi;
    prevDelta[i] = wi - book[i];
    if (units !== 0) out[SYMBOLS[i]] = wi;
  }
  return out;
}

export function createDepthDelta() {
  const tracker = createDepthTracker();
  const held = zeros(), book = zeros(), trade = zeros(), idio = zeros();
  const a = zeros(), Q = new Float64Array(N * N);
  const prevDelta = zeros(), wBuf = zeros(), outVec = zeros();
  const st = { Q, a, held, trade, book, idio, prevDelta };
  let hours = 0, spent = 0;

  function decide(tide, own, costs, headRef, pred) {
    for (let i = 0; i < N; i++) book[i] = headRef[SYMBOLS[i]] || 0;
    setupDeltaQp(st, tide, own, costs, pred, tracker.level);

    const n = hours + 1;
    const room = EARLY_RATE * hours + ADVANCE - spent;
    const credit = ADVANCE * max(0, 1 - (n / REPAY) ** 3);
    const available = PER_HOUR * n + credit - spent;
    const limit = min(STEP_CAP, max(0, min(available, room + EARLY_RATE)));
    const reserve = max(0, min(room, 2 * available));
    const premium = 1 + 1.5 * exp(-reserve / 0.4);
    const pace = (HISTORY * AIM + spent) / (HISTORY + hours);
    const rateExp = max(-2.5, min(3.5, 2.2 * (pace / AIM - 1)));
    const price = BASE_RATE * exp(rateExp) * premium;

    wBuf.set(held);
    cheapest(wBuf, (more) => settle(wBuf, st, price + more), (x) => distance(x, book) <= limit);

    const out = quantizeDelta(wBuf, book, outVec, prevDelta, limit);
    spent += distance(outVec, book);
    hours++;
    return out;
  }

  return { observe: tracker.observe, decide };
}
