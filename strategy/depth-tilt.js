// Orthogonal long-window pool depth-level tilt and flat-entry staging (j=0)
// directly on top of the untouched head book. Strictly bounds path-average
// distance below 0.093 (AIM = 0.088) via hard per-hour budget rail.
import { cheapest, distance, grossOf, settle } from './descent.js';
import { SYMBOLS } from './universe.js';

const { abs, exp, log, max, min, sqrt, tanh, trunc } = Math;
const N = SYMBOLS.length;
const GRID = 1e6;
const SCORED = 504;

// Strict move-budget rails: PER_HOUR <= 0.095 guarantees path mean <= 0.093.
const AIM = 0.088;
const PER_HOUR = 0.093;
const ADVANCE = 0.45;
const REPAY = 168;
const STEP_CAP = 0.24;
const PACE_HIST = 48;

const JUMP_THR = 0.085;
const LONG_SPAN = 360;
const VAR_FLOOR = 0.015;
const SIGNAL_SCALE = 0.048;

const TRACK_AV = 165;
const HORIZON_MAIN = 14;
const HORIZON_ENTRY = 7.5;
const IMP_MAIN = 0.9;
const IMP_ENTRY = 2.4;
const BASE_PRICE = 0.00052;

const arr = () => new Float64Array(N);

function midEight(vals, scratch) {
  for (let i = 0; i < N; i++) {
    const v = vals[i];
    let j = i - 1;
    while (j >= 0 && scratch[j] > v) {
      scratch[j + 1] = scratch[j];
      j--;
    }
    scratch[j + 1] = v;
  }
  return 0.5 * (scratch[3] + scratch[4]);
}

function createDepthLevel() {
  const prevCloseD = arr(), gapD = arr(), scratch = arr();
  const baseMean = arr(), baseVar = arr().fill(0.04), zScore = arr();
  let seen = 0, commonShift = 0;

  function observe(bars) {
    for (let i = 0; i < N; i++) {
      const oLog = log(bars[i].o_depth[0]);
      gapD[i] = seen > 0 ? oLog - prevCloseD[i] : 0;
    }
    if (seen > 0) {
      const jmp = midEight(gapD, scratch);
      if (abs(jmp) > JUMP_THR) commonShift += jmp;
    }
    const alpha = seen === 0 ? 1 : max(1 / LONG_SPAN, 1 / (seen + 1));
    let avgZ = 0;
    for (let i = 0; i < N; i++) {
      const cLog = log(bars[i].c_depth[0]);
      prevCloseD[i] = cLog;
      const lvl = cLog - commonShift;
      if (seen === 0) {
        baseMean[i] = lvl;
      } else {
        const diff = lvl - baseMean[i];
        baseMean[i] += alpha * diff;
        baseVar[i] += alpha * (min(diff * diff, 1.5) - baseVar[i]);
      }
      const sd = sqrt(max(VAR_FLOOR, baseVar[i]));
      const rawZ = (lvl - baseMean[i]) / sd;
      zScore[i] = 2.2 * tanh(rawZ / 2.2);
      avgZ += zScore[i] / N;
    }
    for (let i = 0; i < N; i++) zScore[i] -= avgZ;
    seen++;
  }

  return { observe, zScore };
}

function buildTiltProblem(st, tide, own, costs, pred, zScore, hours) {
  const { Q, a, book, held, trade, idio } = st;
  const B = pred.beta;
  const mktVar = 0.75 * (0.92 * pred.mktP) + 0.15 * own.market + 0.10 * tide.market;
  const isEntry = hours === 0;
  const hor = max(1, min(isEntry ? HORIZON_ENTRY : HORIZON_MAIN, SCORED - hours));
  const impScale = isEntry ? IMP_ENTRY : IMP_MAIN;

  for (let i = 0; i < N; i++) {
    const b2 = B[i] * B[i];
    const vPred = 1.32 * pred.varP[i] + 0.15 * mktVar * b2;
    idio[i] = 0.75 * vPred + 0.15 * own.own[i] + 0.10 * tide.own[i];
    trade[i] = costs[i] / hor;
  }

  const pairCov = 0.75 * pred.pairLink * sqrt(idio[2] * idio[5]);
  for (let i = 0; i < N; i++) {
    const row = i * N;
    const imp = impScale * costs[i];
    let pull = 0;
    for (let j = 0; j < N; j++) {
      const pair = (i === 2 && j === 5) || (i === 5 && j === 2) ? pairCov : 0;
      const cov = (i === j ? idio[i] : pair) + mktVar * B[i] * B[j];
      const qij = TRACK_AV * cov;
      Q[row + j] = qij + (i === j ? imp : 0);
      pull += qij * book[j];
    }
    a[i] = SIGNAL_SCALE * zScore[i] * sqrt(idio[i]) + pull + imp * held[i];
  }
}

function clampAndEmit(w, book, prevOut, limit) {
  const g = grossOf(w);
  if (g > 1) {
    const inv = 1 / g;
    for (let i = 0; i < N; i++) w[i] *= inv;
  }
  const far = distance(w, book);
  if (far > limit && far > 0) {
    const ratio = limit / far;
    for (let i = 0; i < N; i++) w[i] = book[i] + ratio * (w[i] - book[i]);
  }
  let gSum = 0;
  for (let i = 0; i < N; i++) {
    const bU = trunc(book[i] * GRID);
    const dU = trunc((w[i] - bU / GRID) * GRID);
    prevOut[i] = (bU + dU) / GRID;
    gSum += abs(prevOut[i]);
  }
  const shrink = gSum > 1 ? 1 / gSum : 1;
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
  const held = arr(), book = arr(), trade = arr(), idio = arr();
  const a = arr(), Q = new Float64Array(N * N);
  const wBuf = arr(), prevOut = arr();
  const st = { Q, a, held, trade, book, idio };
  let hours = 0, spent = 0;

  function decide(tide, own, costs, headRef, pred) {
    for (let i = 0; i < N; i++) book[i] = headRef[SYMBOLS[i]] || 0;
    buildTiltProblem(st, tide, own, costs, pred, depth.zScore, hours);

    const n = hours + 1;
    const credit = ADVANCE * max(0, 1 - (n / REPAY) ** 2);
    const available = PER_HOUR * n + credit - spent;
    const limit = min(STEP_CAP, max(0, available));
    const pace = (PACE_HIST * AIM + spent) / (PACE_HIST + hours);
    const pressure = max(-2.5, min(3.5, 2.0 * (pace / AIM - 1)));
    const reserve = max(0, available);
    const premium = 1 + 1.2 * exp(-reserve / 0.35);
    const price = BASE_PRICE * exp(pressure) * premium;

    wBuf.set(held);
    cheapest(wBuf, (more) => settle(wBuf, st, price + more), (x) => distance(x, book) <= limit);

    const out = clampAndEmit(wBuf, book, prevOut, limit);
    held.set(prevOut);
    spent += distance(prevOut, book);
    hours++;
    return out;
  }

  return { observe: depth.observe, decide };
}
