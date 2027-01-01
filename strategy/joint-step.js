import { createCurrents } from './currents.js';
import { createReconciliation } from './reconcile.js';
import { settle } from './descent.js';
import { createFeatState } from './feat-state.js';
import { SYMBOLS } from './universe.js';

const { abs, exp, log, max, min, pow, sqrt, trunc, LN2 } = Math;
const M = SYMBOLS.length;
const GRID = 1000000;
const TIDE = 0.31;
const OWN = 0.32;
const OWN_NEXT = 0.28;
const CURRENTS = 0.17;
const TRUST = 0.17;
const AVERSION = 220;
const DEPARTURE = 50;
const SHARED = 0.27;
const HOLD = 15;
const AWAY = 0.0001063;
const PACE = 0.118;
const PACE_HOURS = 48;
const LEAN = 1;

const W_ENS = 0.05;
const W_BASE_V = 0.1;
const V_JENSEN = 1.32;
const W_BASE_F = 0.15;
const F_JENSEN = 0.92;
const FIRST_STEP = 0.15;
const RISK = 148;
const PULL = 122;
const L2_TRADE = 160;
const R_AWAY = 6.5;
const R_BACK = 13;
const P0 = 0.00016;
const P_VOL = -0.85;
const SPAN = 5;
const CAP = 0.48;
const BOOST = 0.025;
const SLOPE = -0.3;
const RES_BASE = 1.1;
const RES_DYN = 4;
const RES_DECAY = 135;

function kink(s, v, m, b, c, p, g) {
  let x = m, y = 0, z = -b;
  if (x > y) { [x, y] = [y, x]; [c, p] = [p, c]; }
  if (g > 0) {
    if (y > z) { [z, y] = [y, z]; [g, p] = [p, g]; }
    if (x > y) { [y, x] = [x, y]; [p, c] = [c, p]; }
  }
  let t = s + c + p + g;
  if (t < v * x) return t / v;
  t -= 2 * c;
  if (t <= v * x) return x;
  if (t < v * y) return t / v;
  t -= 2 * p;
  if (t <= v * y) return y;
  if (g > 0) {
    if (t < v * z) return t / v;
    t -= 2 * g;
    if (t <= v * z) return z;
  }
  return t / v;
}

function runDescent(d, u, h, B, a, v, fee, pr, sF, sC, gPen) {
  let ex = 0;
  for (let i = 0; i < M; i++) ex += B[i] * d[i];
  for (let l = 0; l < 10; l++) {
    let diff = 0;
    for (let q = 0; q < M; q++) {
      const i = l & 1 ? 7 - q : q;
      const x = d[i];
      const off = ex - B[i] * x;
      const pairTerm = i === 2 ? sC * d[5] : i === 5 ? sC * d[2] : 0;
      const y = kink(a[i] - sF * B[i] * off - pairTerm, v[i], u[i], h[i], fee[i], pr[i], gPen);
      ex = off + B[i] * y;
      d[i] = y;
      diff += abs(y - x);
    }
    if (diff < 1e-6) break;
  }
  let gross = 0;
  for (let i = 0; i < M; i++) gross += abs(h[i] + d[i]);
  return gross;
}

function projectGross(d, u, h, B, a, v, fee, pr, sF, sC) {
  let gross = runDescent(d, u, h, B, a, v, fee, pr, sF, sC, 0);
  if (gross <= 1.00001) return gross;
  let lo = 0, hi = 0.00015;
  for (let l = 0; l < 10; l++) {
    gross = runDescent(d, u, h, B, a, v, fee, pr, sF, sC, hi);
    if (gross < 1) break;
    lo = hi;
    hi *= 2;
  }
  for (let l = 0; l < 9; l++) {
    const mid = 0.5 * (lo + hi);
    gross = runDescent(d, u, h, B, a, v, fee, pr, sF, sC, mid);
    if (abs(gross - 1) < 1e-5) break;
    if (gross > 1) lo = mid;
    else hi = mid;
  }
  return gross;
}


const MARKET = 0.09, FAST_CALM = 0.00013, DISPERSION = 0.055;
const VOL_EXP = 0.25, COST_REF = 0.0065, COST_HOUR = 1, COST_AWAY = -0.2, DEADBAND = 0.0026;
const BETAS = [0.54, 1.49, 0.85, 1.14, 1.2, 0.86, 0.69, 1.23];
const fade = (halfLife) => 1 - exp(-LN2 / halfLife);
function createExtra() {
  const lrFast = new Float64Array(M), lrSlow = new Float64Array(M), fastCalm = new Float64Array(M);
  let prevClose = null, marketDrift = 0, started = false, dispMean = 0, dispVar = 0, dispersion = 0;
  return {
    fastCalm,
    get marketDrift() { return marketDrift; },
    get dispersion() { return dispersion; },
    observe(bars) {
      const close = bars.map((b) => log(b.c));
      const width = bars.map((b) => {
        const tall = log(b.h / b.l), body = log(b.c / b.o);
        return log(max(0.0005, sqrt(max(1e-9, 0.5 * tall * tall - (2 * LN2 - 1) * body * body))));
      });
      const widthMean = width.reduce((s, x) => s + x, 0) / M;
      let inside = 0, squares = 0;
      for (let i = 0; i < M; i++) {
        inside += BETAS[i] * (close[i] - log(bars[i].o));
        squares += BETAS[i] * BETAS[i];
        lrFast[i] += fade(3) * ((width[i] - widthMean) - lrFast[i]);
        lrSlow[i] += fade(24) * ((width[i] - widthMean) - lrSlow[i]);
        fastCalm[i] = -(lrFast[i] - lrSlow[i]);
      }
      const clipped = max(-0.03, min(0.03, inside / squares));
      marketDrift = started ? marketDrift + fade(24) * (clipped - marketDrift) : clipped;
      const moves = prevClose ? close.map((x, i) => x - prevClose[i]) : new Array(M).fill(0);
      let top = 0;
      for (let i = 0; i < M; i++) top += BETAS[i] * moves[i];
      const market = top / squares, own = moves.map((x, i) => x - BETAS[i] * market);
      const ownMean = own.reduce((s, x) => s + x, 0) / M;
      const spread = sqrt(own.reduce((s, x) => s + (x - ownMean) ** 2, 0) / M);
      if (!started) { dispMean = spread; dispVar = 1e-6; }
      dispersion = (spread - dispMean) / sqrt(max(dispVar, 1e-12));
      dispMean += fade(168) * (spread - dispMean);
      dispVar += fade(168) * ((spread - dispMean) ** 2 - dispVar);
      prevClose = close; started = true;
    },
  };
}

export function createJointStep() {
  const reconcile = createReconciliation();
  const currents = createCurrents(), feat = createFeatState(), extra = createExtra();
  const Q = new Float64Array(M * M), a = new Float64Array(M), book = new Float64Array(M), w = new Float64Array(M);
  const trade = new Float64Array(M), barsArr = new Array(M);
  const prevW = new Float64Array(M), h = new Float64Array(M), V = new Float64Array(M), D = new Float64Array(M);
  const u = new Float64Array(M), d = new Float64Array(M), fee = new Float64Array(M), pr = new Float64Array(M);
  const ra = new Float64Array(M), rv = new Float64Array(M);
  let held = null, used = PACE_HOURS * PACE, hours = PACE_HOURS, rUsed = 0, rt = 0, prevOut = null;

  function weigh(tide, own) {
    const discount = 1 - DISPERSION * max(-2, min(3, extra.dispersion));
    for (let i = 0; i < M; i++) {
      const apart = 0.5 * (tide.own[i] + own.own[i]);
      let ai = discount * (TIDE * tide.drift[i] + OWN * own.drift[i] + OWN_NEXT * own.nextDrift[i] + CURRENTS * currents.drift[i])
        + MARKET * tide.betas[i] * extra.marketDrift + FAST_CALM * extra.fastCalm[i] + DEPARTURE * apart * book[i];
      const tb = tide.betas[i] * tide.market, ob = own.beta[i] * own.market, row = i * M;
      for (let j = 0; j < M; j++) {
        const market = tb * tide.betas[j] + ob * own.beta[j];
        const risk = AVERSION * (0.5 * SHARED * market + (i === j ? apart : 0));
        Q[row + j] = risk + (i === j ? DEPARTURE * apart : 0);
        ai += TRUST * risk * book[j];
      }
      a[i] = ai;
    }
  }

  function move() {
    let gross = 0, far = 0;
    for (let i = 0; i < M; i++) {
      w[i] = book[i] + LEAN * (held[i] - book[i]);
      gross += abs(w[i]);
    }
    const scale = gross > 1 ? 1 / gross : 1, ans = new Array(M);
    for (let i = 0; i < M; i++) {
      ans[i] = trunc(w[i] * scale * GRID) / GRID;
      far += abs(ans[i] - book[i]);
    }
    used += far;
    hours++;
    if (prevOut) for (let i = 0; i < M; i++) if (abs(ans[i] - prevOut[i]) < DEADBAND) ans[i] = prevOut[i];
    let kept = 0;
    for (let i = 0; i < M; i++) kept += abs(ans[i]);
    const shrink = kept > 1 ? 1 / kept : 1, out = {};
    prevOut = ans.map((x) => trunc(x * shrink * GRID) / GRID);
    for (let i = 0; i < M; i++) if (prevOut[i] !== 0) out[SYMBOLS[i]] = prevOut[i];
    return out;
  }

  function refine(pred, answer, tide, own, costs) {
    const Fv = (1 - W_BASE_F) * pred.mktP * F_JENSEN + W_BASE_F * (0.55 * own.market + 0.45 * tide.market);
    const B = pred.beta;
    let exH = 0;
    for (let i = 0; i < M; i++) {
      h[i] = answer[SYMBOLS[i]] || 0;
      exH += h[i] * B[i];
      const b2 = B[i] * B[i];
      const vPred = pred.varP[i] * V_JENSEN + FIRST_STEP * Fv * b2;
      V[i] = (1 - W_BASE_V) * vPred + W_BASE_V * own.own[i];
      const baseEns = TIDE * tide.drift[i] + OWN * own.drift[i] + OWN_NEXT * own.nextDrift[i] + CURRENTS * currents.drift[i];
      D[i] = (1 - W_ENS) * pred.mu[i] + W_ENS * baseEns + 0.5 * (V[i] + Fv * b2);
    }
    const av = RISK + PULL, sF = av * Fv, link = 0.75 * pred.pairLink * sqrt(V[2] * V[5]), sC = av * link;
    const price = P0 * exp(max(-3, min(3, (rUsed - PACE * rt) / SPAN)));
    for (let i = 0; i < M; i++) {
      u[i] = prevW[i] - h[i];
      d[i] = u[i];
      const kk = costs[i] * pow(costs[i] / 0.006, SLOPE);
      let ca = kk / R_AWAY, cb = kk / R_BACK;
      if (rt === 0) ca = cb = kk * BOOST;
      else if (abs(u[i]) < 1e-7) cb = ca;
      const shift = (u[i] < 0 ? -1 : 1) * (ca - cb) * 0.5;
      fee[i] = (ca + cb) * 0.5;
      const totV = V[i] + Fv * B[i] * B[i];
      const grad = h[i] * V[i] + Fv * exH * B[i] + link * (i === 2 ? h[5] : i === 5 ? h[2] : 0);
      ra[i] = D[i] - RISK * grad - shift + L2_TRADE * V[i] * u[i];
      rv[i] = av * totV + L2_TRADE * V[i];
      pr[i] = price * max(0.25, min(4, pow(sqrt(totV) / 0.0085, P_VOL)));
    }
    const gross = projectGross(d, u, h, B, ra, rv, fee, pr, sF, sC);
    let dist = 0;
    const gDiv = max(1, gross);
    for (let i = 0; i < M; i++) {
      d[i] = (h[i] + d[i]) / gDiv - h[i];
      dist += abs(d[i]);
    }
    const reserve = RES_BASE + RES_DYN * exp(-(rt + 1) / RES_DECAY);
    const room = min(CAP, max(0, (rt + 1) * PACE + reserve - rUsed));
    const share = min(1, room / max(dist, 1e-10));
    const out = {};
    for (let i = 0; i < M; i++) {
      const units = trunc((h[i] + share * d[i]) * GRID);
      const wi = units / GRID;
      prevW[i] = wi;
      rUsed += abs(wi - h[i]);
      if (units !== 0) out[SYMBOLS[i]] = wi;
    }
    rt++;
    return out;
  }

  return (hour, answer, { tide, own }, costs) => {
    reconcile.observe(hour);
    for (let i = 0; i < M; i++) barsArr[i] = hour.bars[SYMBOLS[i]];
    currents.observe(barsArr);
    extra.observe(barsArr);
    const pred = feat.step(hour, tide, own, currents);
    if (!own) return answer;
    for (let i = 0; i < M; i++) { book[i] = answer[SYMBOLS[i]] || 0; trade[i] = costs[i] / HOLD; }
    weigh(tide, own);
    const from = held ?? book, pace = used / hours / PACE;
    const volK = max(0.85, min(1.6, pow(tide.market / 5.59e-5, VOL_EXP)));
    let logMean = 0;
    for (let i = 0; i < M; i++) logMean += log(costs[i]) / M;
    const meanCost = exp(logMean), awayBase = AWAY * pace * pace * volK * pow(meanCost / COST_REF, COST_HOUR);
    const away = costs.map((c) => awayBase * pow(c / meanCost, COST_AWAY));
    const next = settle(Float64Array.from(from), { Q, a, held: held ?? new Float64Array(M), trade, book }, away);
    let base = answer;
    if (next.every(Number.isFinite)) {
      held = next;
      base = move();
    }
    return reconcile.decide(tide, own, currents, costs, refine(pred, base, tide, own, costs), pred);
  };
}
