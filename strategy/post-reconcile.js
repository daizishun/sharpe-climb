// Post-reconciliation layer operating directly on the untouched head book.
// Keeps full head state intact so the distance controller targets the exact
// move budget, while correcting flat-entry anchoring, full market-factor risk
// pricing, Jensen convexity on log drifts, and cost-proportional trade friction.
import { cheapest, distance, grossOf, settle } from './descent.js';
import { SYMBOLS } from './universe.js';

const { abs, exp, log, max, min, pow, sqrt, trunc, LN2 } = Math;
const N = SYMBOLS.length;
const GRID = 1e6;
const WINDOW = 504;
const HORIZON = 14;
const COST_MULT = 1.15;
const AVERSION = 175;
const TRACKING = 45;
const IMPACT_C = 1.8;
const IMPACT_V = 60;
const RATE = 0.0014;
const HISTORY = 60;
const AIM = 0.090;
const PER_HOUR = 0.135;
const EARLY_RATE = 0.138;
const ADVANCE = 2.6;
const REPAY = 336;
const STEP = 0.32;
const DEADBAND = 0.002;
const MARKET_W = 0.075;
const FAST_CALM_W = 0.00012;
const DISP_W = 0.055;
const COST_TILT = 0.25;
const VOL_EXP = 0.22;
const BETAS = [0.54, 1.49, 0.85, 1.14, 1.2, 0.86, 0.69, 1.23];
const BETA_SQ = BETAS.reduce((s, b) => s + b * b, 0);
const fade = (hl) => 1 - exp(-LN2 / hl);
const F3 = fade(3), F24 = fade(24), F168 = fade(168);
const vector = () => new Float64Array(N);

function createExtra() {
  const lrFast = vector(), lrSlow = vector(), fastCalm = vector();
  const prevClose = vector(), close = vector(), width = vector(), own = vector();
  let started = false, marketDrift = 0, dispMean = 0, dispVar = 1e-6, dispersion = 0;

  function observe(bars) {
    let widthMean = 0, inside = 0;
    for (let i = 0; i < N; i++) {
      const b = bars[i], c = log(b.c), o = log(b.o);
      const tall = log(b.h / b.l), body = c - o;
      close[i] = c;
      width[i] = log(max(0.0005, sqrt(max(1e-9, 0.5 * tall * tall - (2 * LN2 - 1) * body * body))));
      widthMean += width[i] / N;
      inside += BETAS[i] * body;
    }
    let top = 0;
    for (let i = 0; i < N; i++) {
      const rel = width[i] - widthMean;
      lrFast[i] += F3 * (rel - lrFast[i]);
      lrSlow[i] += F24 * (rel - lrSlow[i]);
      fastCalm[i] = -(lrFast[i] - lrSlow[i]);
      if (started) top += BETAS[i] * (close[i] - prevClose[i]);
    }
    const clipped = max(-0.03, min(0.03, inside / BETA_SQ));
    marketDrift = started ? marketDrift + F24 * (clipped - marketDrift) : clipped;
    const mkt = top / BETA_SQ;
    let ownMean = 0;
    for (let i = 0; i < N; i++) {
      own[i] = started ? (close[i] - prevClose[i]) - BETAS[i] * mkt : 0;
      ownMean += own[i] / N;
    }
    let sq = 0;
    for (let i = 0; i < N; i++) sq += (own[i] - ownMean) ** 2 / N;
    const spread = sqrt(sq);
    if (!started) dispMean = spread;
    dispersion = (spread - dispMean) / sqrt(max(dispVar, 1e-12));
    dispMean += F168 * (spread - dispMean);
    dispVar += F168 * ((spread - dispMean) ** 2 - dispVar);
    prevClose.set(close);
    started = true;
  }

  return {
    observe,
    fastCalm,
    get marketDrift() { return marketDrift; },
    get dispersion() { return dispersion; },
  };
}

function buildProblem(st, tide, own, currents, costs, pred, hours) {
  const { Q, a, book, held, trade, idio, extra } = st;
  const horizon = max(1, min(hours === 0 ? 0.8 * HORIZON : HORIZON, WINDOW - hours));
  const mktVar = 0.72 * (0.92 * pred.mktP) + 0.16 * own.market + 0.12 * tide.market;
  const discount = 1 - DISP_W * max(-2, min(3, extra.dispersion));
  const B = pred.beta;

  for (let i = 0; i < N; i++) {
    const b2 = B[i] * B[i];
    const vPred = 1.32 * pred.varP[i] + 0.15 * mktVar * b2;
    idio[i] = 0.75 * vPred + 0.15 * own.own[i] + 0.10 * tide.own[i];
    const baseDrift = 0.28 * tide.drift[i] + 0.24 * own.drift[i] + 0.26 * own.nextDrift[i] + 0.22 * currents.drift[i];
    const logMu = 0.62 * pred.mu[i] + 0.38 * baseDrift;
    const rawMu = discount * logMu + MARKET_W * B[i] * extra.marketDrift + FAST_CALM_W * extra.fastCalm[i];
    a[i] = rawMu + 0.5 * (idio[i] + mktVar * b2);
    trade[i] = (COST_MULT * costs[i]) / horizon;
  }

  const pairCov = 0.75 * pred.pairLink * sqrt(idio[2] * idio[5]);
  for (let i = 0; i < N; i++) {
    const row = i * N;
    const impact = IMPACT_C * costs[i] + IMPACT_V * idio[i];
    const pull = TRACKING * idio[i];
    for (let j = 0; j < N; j++) {
      const pair = (i === 2 && j === 5) || (i === 5 && j === 2) ? pairCov : 0;
      const cov = (i === j ? idio[i] : pair) + mktVar * B[i] * B[j];
      Q[row + j] = AVERSION * cov + (i === j ? pull + impact : 0);
    }
    a[i] += pull * book[i] + impact * held[i];
  }
  return mktVar;
}

function quantizeAndDeadband(target, prevOut, hasPrev) {
  let gross = 0;
  for (let i = 0; i < N; i++) {
    let v = trunc(target[i] * GRID) / GRID;
    if (hasPrev && abs(v - prevOut[i]) < DEADBAND) v = prevOut[i];
    else if (!hasPrev && abs(v) < DEADBAND) v = 0;
    target[i] = v;
    gross += abs(v);
  }
  const scale = gross > 1 ? 1 / gross : 1;
  const out = {};
  for (let i = 0; i < N; i++) {
    const units = trunc(target[i] * scale * GRID);
    prevOut[i] = units / GRID;
    if (units !== 0) out[SYMBOLS[i]] = prevOut[i];
  }
  return out;
}

export function createPostReconcile() {
  const extra = createExtra();
  const held = vector(), book = vector(), trade = vector(), idio = vector();
  const a = vector(), Q = new Float64Array(N * N);
  const away = vector(), awayBuf = vector(), prevOut = vector(), wBuf = vector();
  const st = { Q, a, held, trade, book, idio, extra };
  let hours = 0, spent = 0;

  function fillAway(costs, mktVar, limit, room, available) {
    let logMean = 0;
    for (let i = 0; i < N; i++) logMean += log(max(1e-6, costs[i])) / N;
    const meanCost = exp(logMean);
    const reserve = max(0, min(room, 2 * available));
    const premium = 1 + 1.3 * exp(-reserve / 0.95);
    const pace = (HISTORY * AIM + spent) / (HISTORY + hours);
    const volK = max(0.85, min(1.5, pow(mktVar / 5.5e-5, VOL_EXP)));
    const base = RATE * AIM * exp(1.35 * (pace / AIM - 1)) * volK * premium;
    for (let i = 0; i < N; i++) away[i] = base * pow(max(1e-6, costs[i]) / meanCost, COST_TILT);
  }

  function decide(tide, own, currents, costs, headRef, pred) {
    for (let i = 0; i < N; i++) book[i] = headRef[SYMBOLS[i]] || 0;
    const mktVar = buildProblem(st, tide, own, currents, costs, pred, hours);
    const n = hours + 1;
    const room = EARLY_RATE * hours + 2.5 - spent;
    const credit = ADVANCE * max(0, 1 - (n / REPAY) ** 3);
    const available = PER_HOUR * n + credit - spent;
    const limit = min(STEP, max(0, min(available, room + EARLY_RATE)));
    fillAway(costs, mktVar, limit, room, available);

    wBuf.set(held);
    cheapest(wBuf, (more) => {
      for (let i = 0; i < N; i++) awayBuf[i] = away[i] + more;
      return settle(wBuf, st, awayBuf);
    }, (x) => distance(x, book) <= limit);

    const target = grossOf(wBuf) <= 1 ? wBuf : book;
    const far = distance(target, book), use = min(limit, far);
    const share = far > 0 ? use / far : 0;
    for (let i = 0; i < N; i++) held[i] = book[i] + share * (target[i] - book[i]);

    const out = quantizeAndDeadband(held, prevOut, hours > 0);
    held.set(prevOut);
    spent += distance(prevOut, book);
    hours++;
    return out;
  }

  return { observe: extra.observe, decide };
}
