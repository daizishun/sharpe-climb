// Zero-lag delta-space depth-level tilt with total-portfolio covariance risk.
// Uses causal expanding + 240h rolling mean of log(c_depth[0]) (cross-sectionally
// demeaned, fixed scale) and adds RISK_W * Cov to Q without offsetting a, so
// tilts respect the existing portfolio's marginal variance (Cov * book) and keep
// mean gross near ~0.70 while strictly bounding move <= 0.094.
import { cheapest, distance, grossOf, settle } from './descent.js';
import { SYMBOLS } from './universe.js';

const { abs, exp, log, max, min, sqrt, trunc } = Math;
const N = SYMBOLS.length;
const GRID = 1e6;
const WIN = 240;
const HORIZON = 32;

const AIM = 0.088;
const HISTORY = 60;
const PER_HOUR = 0.094;
const EARLY_RATE = 0.094;
const ADVANCE = 0.25;
const REPAY = 168;
const STEP_CAP = 0.16;

const DEPTH_ALPHA = 0.048;
const TRACK_RISK = 160;
const RISK_W = 24;
const IMP_D = 0.30;
const BASE_RATE = 0.00005;

const DEPTH_SCALE = 0.16;
const Z_CLIP = 3.0;

const zeros = () => new Float64Array(N);

function createCausalDepth() {
  const ring = new Float64Array(WIN * N);
  const winSum = zeros(), expSum = zeros();
  const raw = zeros(), level = zeros();
  let count = 0;

  function observe(bars) {
    const slot = count % WIN;
    const wLen = count < WIN ? count + 1 : WIN;
    let avg = 0;
    for (let i = 0; i < N; i++) {
      const lc = log(bars[i].c_depth[0]);
      const idx = slot * N + i;
      if (count >= WIN) winSum[i] -= ring[idx];
      ring[idx] = lc;
      winSum[i] += lc;
      expSum[i] += lc;
      const mean240 = winSum[i] / wLen;
      const meanExp = expSum[i] / (count + 1);
      raw[i] = lc - 0.5 * (mean240 + meanExp);
      avg += raw[i] / N;
    }
    for (let i = 0; i < N; i++) {
      const z = (raw[i] - avg) / DEPTH_SCALE;
      level[i] = z < -Z_CLIP ? -Z_CLIP : z > Z_CLIP ? Z_CLIP : z;
    }
    count++;
  }

  return { observe, level };
}

function buildQp(st, tide, own, costs, pred, level) {
  const { Q, a, book, held, trade, idio, prevDelta } = st;
  const B = pred.beta;
  const mktVar = 0.75 * (0.92 * pred.mktP) + 0.15 * own.market + 0.10 * tide.market;

  for (let i = 0; i < N; i++) {
    const b2 = B[i] * B[i];
    const vPred = 1.32 * pred.varP[i] + 0.15 * mktVar * b2;
    idio[i] = 0.75 * vPred + 0.15 * own.own[i] + 0.10 * tide.own[i];
    held[i] = book[i] + prevDelta[i];
    trade[i] = costs[i] / HORIZON;
  }

  const pairCov = 0.75 * pred.pairLink * sqrt(idio[2] * idio[5]);
  const totalRisk = TRACK_RISK + RISK_W;
  for (let i = 0; i < N; i++) {
    const row = i * N;
    const imp = IMP_D * costs[i];
    let trackPull = 0;
    for (let j = 0; j < N; j++) {
      const pair = (i === 2 && j === 5) || (i === 5 && j === 2) ? pairCov : 0;
      const cov = (i === j ? idio[i] : pair) + mktVar * B[i] * B[j];
      // Total Q includes RISK_W * cov, while trackPull only carries TRACK_RISK * cov * book.
      Q[row + j] = totalRisk * cov + (i === j ? imp : 0);
      trackPull += TRACK_RISK * cov * book[j];
    }
    a[i] = DEPTH_ALPHA * level[i] * sqrt(idio[i]) + trackPull + imp * held[i];
  }
}

function quantizeStep(wBuf, book, outVec, prevDelta, limit) {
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

export function createDepthCov() {
  const depth = createCausalDepth();
  const held = zeros(), book = zeros(), trade = zeros(), idio = zeros();
  const a = zeros(), Q = new Float64Array(N * N);
  const prevDelta = zeros(), wBuf = zeros(), outVec = zeros();
  const st = { Q, a, held, trade, book, idio, prevDelta };
  let hours = 0, spent = 0;

  function decide(tide, own, costs, headRef, pred) {
    for (let i = 0; i < N; i++) book[i] = headRef[SYMBOLS[i]] || 0;
    buildQp(st, tide, own, costs, pred, depth.level);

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

    const out = quantizeStep(wBuf, book, outVec, prevDelta, limit);
    spent += distance(outVec, book);
    hours++;
    return out;
  }

  return { observe: depth.observe, decide };
}
