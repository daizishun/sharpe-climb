// Open-to-open execution alignment and signed 5-minute opening-gap tilt.
// Preserves the untouched head book (joint-step + refine + reconcile) as the
// tracking center and spends the move budget solely on the orthogonal residual
// between open-to-open execution returns and close-to-close model returns.
import { cheapest, distance, grossOf, settle } from './descent.js';
import { SYMBOLS } from './universe.js';

const { abs, exp, max, min, log, sqrt, trunc, LN2 } = Math;
const N = SYMBOLS.length;
const GRID = 1e6;
const WINDOW = 504;
const HORIZON = 12;

const AIM = 0.088;
const HISTORY = 60;
const PER_HOUR = 0.125;
const EARLY_RATE = 0.128;
const ADVANCE = 2.0;
const REPAY = 336;
const STEP = 0.25;

const TRACK_RISK = 185;
const COST_IMP = 1.6;
const COST_MULT = 1.1;
const BASE_RATE = 0.00018;

const GAP_SCALE = sqrt(1 / 12);
const BODY_SCALE = sqrt(11 / 12);
const F6 = 1 - exp(-LN2 / 6);
const F18 = 1 - exp(-LN2 / 18);

const W_O2O_DIFF = 0.14;
const W_GAP_FLOW = 0.055;
const W_BODY_DIFF = 0.065;
const W_GAP_REV = 0.045;

const vec = () => new Float64Array(N);
const psi = (z) => z / (1 + 0.25 * z * z);

function stripMarket(raw, betas, ownVar, out) {
  let num = 0, den = 1e-12;
  for (let i = 0; i < N; i++) {
    const w = betas[i] / max(1e-9, ownVar[i]);
    num += w * raw[i];
    den += w * betas[i];
  }
  const mkt = num / den;
  for (let i = 0; i < N; i++) out[i] = raw[i] - betas[i] * mkt;
}

function createGapTracker() {
  const prevO = vec(), prevC = vec(), curO = vec(), curC = vec();
  const rOO = vec(), rCC = vec(), rGap = vec(), rBody = vec();
  const eOO = vec(), eCC = vec(), eGap = vec(), eBody = vec();
  const emaOO = vec(), emaCC = vec(), emaGap = vec(), emaBody = vec(), emaCC6 = vec();
  const gapRev = vec(), signal = vec();
  let ready = false;

  function observe(bars, tide) {
    let filled = false;
    for (let i = 0; i < N; i++) {
      const b = bars[i];
      curO[i] = log(b.o);
      curC[i] = log(b.c);
      if (b.filled) filled = true;
    }
    if (ready && !filled && tide) {
      for (let i = 0; i < N; i++) {
        rOO[i] = curO[i] - prevO[i];
        rCC[i] = curC[i] - prevC[i];
        rGap[i] = curO[i] - prevC[i] - rCC[i] / 12;
        rBody[i] = curC[i] - curO[i];
      }
      stripMarket(rOO, tide.betas, tide.own, eOO);
      stripMarket(rCC, tide.betas, tide.own, eCC);
      stripMarket(rGap, tide.betas, tide.own, eGap);
      stripMarket(rBody, tide.betas, tide.own, eBody);

      let meanSig = 0;
      for (let i = 0; i < N; i++) {
        const sd = sqrt(max(1e-9, tide.own[i]));
        const zOO = psi(eOO[i] / sd);
        const zCC = psi(eCC[i] / sd);
        const zGap = psi(eGap[i] / (GAP_SCALE * sd));
        const zBody = psi(eBody[i] / (BODY_SCALE * sd));

        emaOO[i] += F18 * (zOO - emaOO[i]);
        emaCC[i] += F18 * (zCC - emaCC[i]);
        emaGap[i] += F18 * (zGap - emaGap[i]);
        emaBody[i] += F6 * (zBody - emaBody[i]);
        emaCC6[i] += F6 * (zCC - emaCC6[i]);

        // Reversal term activates when opening gap disagrees with the 55-min body.
        const disagree = zGap * zBody < 0 ? zGap : 0.25 * zGap;
        gapRev[i] = disagree;
        const s = W_O2O_DIFF * (emaOO[i] - emaCC[i])
          + W_GAP_FLOW * emaGap[i]
          + W_BODY_DIFF * (emaBody[i] - emaCC6[i])
          - W_GAP_REV * gapRev[i];
        signal[i] = s;
        meanSig += s / N;
      }
      for (let i = 0; i < N; i++) signal[i] -= meanSig;
    } else if (filled) {
      for (let i = 0; i < N; i++) signal[i] *= 0.85;
    }
    prevO.set(curO);
    prevC.set(curC);
    ready = true;
  }

  return { observe, signal };
}

function buildDeltaProblem(st, tide, own, costs, pred, signal, hours) {
  const { Q, a, book, held, trade, idio } = st;
  const B = pred.beta;
  const mktVar = 0.75 * (0.92 * pred.mktP) + 0.15 * own.market + 0.10 * tide.market;
  const horizon = max(1, min(hours === 0 ? 0.8 * HORIZON : HORIZON, WINDOW - hours));

  for (let i = 0; i < N; i++) {
    const b2 = B[i] * B[i];
    const vPred = 1.32 * pred.varP[i] + 0.15 * mktVar * b2;
    idio[i] = 0.75 * vPred + 0.15 * own.own[i] + 0.10 * tide.own[i];
    const costScale = hours === 0 ? 0.65 * COST_MULT : COST_MULT;
    trade[i] = (costScale * costs[i]) / horizon;
  }

  const pairCov = 0.75 * pred.pairLink * sqrt(idio[2] * idio[5]);
  for (let i = 0; i < N; i++) {
    const row = i * N;
    const imp = COST_IMP * costs[i];
    let trackPull = 0;
    for (let j = 0; j < N; j++) {
      const pair = (i === 2 && j === 5) || (i === 5 && j === 2) ? pairCov : 0;
      const cov = (i === j ? idio[i] : pair) + mktVar * B[i] * B[j];
      const qij = TRACK_RISK * cov;
      Q[row + j] = qij + (i === j ? imp : 0);
      trackPull += qij * book[j];
    }
    a[i] = signal[i] * sqrt(idio[i]) + trackPull + imp * held[i];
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
  // Truncate delta toward book so quantization never expands distance past limit.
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

export function createOpenGap() {
  const tracker = createGapTracker();
  const held = vec(), book = vec(), trade = vec(), idio = vec();
  const a = vec(), Q = new Float64Array(N * N);
  const wBuf = vec(), prevOut = vec();
  const st = { Q, a, held, trade, book, idio };
  let hours = 0, spent = 0;

  function decide(tide, own, costs, headRef, pred) {
    for (let i = 0; i < N; i++) book[i] = headRef[SYMBOLS[i]] || 0;
    buildDeltaProblem(st, tide, own, costs, pred, tracker.signal, hours);

    const n = hours + 1;
    const room = EARLY_RATE * hours + 2.2 - spent;
    const credit = ADVANCE * max(0, 1 - (n / REPAY) ** 3);
    const available = PER_HOUR * n + credit - spent;
    const limit = min(STEP, max(0, min(available, room + EARLY_RATE)));
    const reserve = max(0, min(room, 2 * available));
    const premium = 1 + 1.4 * exp(-reserve / 0.9);
    const pace = (HISTORY * AIM + spent) / (HISTORY + hours);
    const rateExp = max(-2.5, min(3.0, 1.6 * (pace / AIM - 1)));
    const price = BASE_RATE * exp(rateExp) * premium;

    wBuf.set(held);
    cheapest(wBuf, (more) => settle(wBuf, st, price + more), (x) => distance(x, book) <= limit);

    const out = finalizeWeights(wBuf, book, prevOut, limit);
    held.set(prevOut);
    spent += distance(prevOut, book);
    hours++;
    return out;
  }

  return { observe: tracker.observe, decide };
}
