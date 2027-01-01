import { createCurrents } from './currents.js';
import { createReconciliation } from './reconcile.js';
import { distance, grossOf, settle } from './descent.js';
import { createFeatState } from './feat-state.js';
import { SYMBOLS } from './universe.js';

const { abs, exp, log, max, min, pow, sign, sqrt, tanh, trunc } = Math;
const M = SYMBOLS.length;
const GRID = 1000000;
const TIDE = 0.32;
const OWN = 0.3;
const OWN_NEXT = 0.28;
const CURRENTS = 0.17;
const TRUST = 0.17;
const AVERSION = 190;
const DEPARTURE = 40;
const SHARED = 0.27;
const HOLD = 15.4;
const AWAY = 0.000227;
const PACE = 0.0955;
const PACE_HOURS = 200;
const LEAN = 0.75;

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

// Pred-mu + ensemble step parameters (verified on 32 public samples)
const PRED_WHOLE = 185;
const PRED_HORIZON = 11.0;
const PRED_FACTOR = 0.72;
const PRED_IMPACT = 100;
const PRED_CONT_W = 0.30;
const PRED_UNWIND_W = 0.25;
const PRED_W_ENS = 0.35;
const PRED_P_VOL = -0.40;
const PRED_CONST_P = 0.00020;
const PRED_CONF_GATE = 1.5;
const PRED_AIM = 0.092;
const PRED_PER_HOUR = 0.11;
const PRED_EARLY_RATE = 0.13;
const PRED_ADVANCE = 3.0;
const PRED_REPAY = 300;
const PRED_STEP = 0.50;
const PRED_PACE_K = 1.8;
const PRED_HIST = 80;

const pSlope = new Float64Array(M);

function peak3(a, q, k1, c1, k2, c2, k3, c3) {
  if (k1 > k2) { let tk = k1; k1 = k2; k2 = tk; let tc = c1; c1 = c2; c2 = tc; }
  if (k2 > k3) {
    let tk = k2; k2 = k3; k3 = tk; let tc = c2; c2 = c3; c3 = tc;
    if (k1 > k2) { tk = k1; k1 = k2; k2 = tk; tc = c1; c1 = c2; c2 = tc; }
  }
  let pull = a + c1 + c2 + c3;
  const q1 = q * k1;
  if (pull <= q1) return pull / q;
  pull -= 2 * c1;
  if (pull <= q1) return k1;
  const q2 = q * k2;
  if (pull <= q2) return pull / q;
  pull -= 2 * c2;
  if (pull <= q2) return k2;
  const q3 = q * k3;
  if (pull <= q3) return pull / q;
  pull -= 2 * c3;
  return pull <= q3 ? k3 : pull / q;
}

function descendVec(w, problem, awayVec, more, gross) {
  const { Q, a, held, trade, book } = problem;
  const w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3], w4 = w[4], w5 = w[5], w6 = w[6], w7 = w[7];
  for (let i = 0; i < M; i++) {
    const r = i * M;
    pSlope[i] = a[i] - Q[r] * w0 - Q[r + 1] * w1 - Q[r + 2] * w2 - Q[r + 3] * w3 - Q[r + 4] * w4 - Q[r + 5] * w5 - Q[r + 6] * w6 - Q[r + 7] * w7;
  }
  for (let sweep = 0, most = 1; sweep < 40 && most > 1e-8; sweep++) {
    most = 0;
    for (let i = 0; i < M; i++) {
      const row = i * M, q = Q[row + i], wi = w[i];
      const x = peak3(pSlope[i] + q * wi, q, held[i], trade[i], book[i], awayVec[i] + more, 0, gross);
      const nx = x < -1 ? -1 : x > 1 ? 1 : x;
      const mv = nx - wi;
      if (mv === 0) continue;
      w[i] = nx;
      for (let j = 0; j < M; j++) pSlope[j] -= Q[row + j] * mv;
      const am = mv < 0 ? -mv : mv;
      if (am > most) most = am;
    }
  }
}

function cheapestExact(w, place, fits) {
  place(0);
  if (fits(w)) return w;
  let low = 0, high = 2e-4;
  for (place(high); !fits(w) && high < 0.05; place(high)) { low = high; high *= 2; }
  for (let round = 0; round < 11; round++) {
    const price = 0.5 * (low + high);
    place(price);
    if (fits(w)) high = price;
    else low = price;
  }
  place(high);
  return w;
}

const withinOne = (w) => grossOf(w) <= 1;
const settleVec = (w, problem, awayVec, more) => cheapestExact(w, (gross) => descendVec(w, problem, awayVec, more, gross), withinOne);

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

export function createJointStep() {
  const reconcile = createReconciliation();
  const currents = createCurrents(), feat = createFeatState();
  const Q = new Float64Array(M * M), a = new Float64Array(M), book = new Float64Array(M), w = new Float64Array(M);
  const trade = new Float64Array(M), barsArr = new Array(M);
  const prevW = new Float64Array(M), h = new Float64Array(M), V = new Float64Array(M), D = new Float64Array(M);
  const u = new Float64Array(M), d = new Float64Array(M), fee = new Float64Array(M), pr = new Float64Array(M);
  const ra = new Float64Array(M), rv = new Float64Array(M);
  let held = null, used = PACE_HOURS * PACE, hours = PACE_HOURS, rUsed = 0, rt = 0;

  // Separate state for the pred-mu + ensemble step around headRef
  const pHeld = new Float64Array(M), pBook = new Float64Array(M), pPrevBook = new Float64Array(M);
  const pFlow = new Float64Array(M), pTrade = new Float64Array(M);
  const pA = new Float64Array(M), pQ = new Float64Array(M * M), pNoise = new Float64Array(M);
  const pPriceVec = new Float64Array(M);
  const pProblem = { Q: pQ, a: pA, held: pHeld, trade: pTrade, book: pBook };
  let pHours = 0, pSpent = 0, pInit = false;

  function weigh(tide, own) {
    for (let i = 0; i < M; i++) {
      const apart = 0.5 * (tide.own[i] + own.own[i]);
      let ai = TIDE * tide.drift[i] + OWN * own.drift[i] + OWN_NEXT * own.nextDrift[i] + CURRENTS * currents.drift[i] + DEPARTURE * apart * book[i];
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
    const out = {}, scale = gross > 1 ? 1 / gross : 1;
    for (let i = 0; i < M; i++) {
      const units = trunc(w[i] * scale * GRID);
      far += abs(units / GRID - book[i]);
      if (units !== 0) out[SYMBOLS[i]] = units / GRID;
    }
    used += far;
    hours++;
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

  function stepPredMu(headRef, pred, tide, own, costs) {
    for (let i = 0; i < M; i++) pBook[i] = headRef[SYMBOLS[i]] || 0;
    if (!pInit) {
      for (let i = 0; i < M; i++) pHeld[i] = 0.4 * pBook[i];
      pInit = true;
    }
    const mktVar = PRED_FACTOR * pred.mktP;
    const horizon = max(1, min(pHours === 0 ? 0.75 * PRED_HORIZON : PRED_HORIZON, 504 - pHours));
    let conflict = 0;
    for (let i = 0; i < M; i++) {
      const b2 = pred.beta[i] * pred.beta[i];
      const sys = mktVar * b2;
      pNoise[i] = 1.32 * pred.varP[i] + 0.15 * sys;
      const ensI = 0.34 * tide.drift[i] + 0.40 * currents.drift[i] + 0.26 * own.nextDrift[i];
      const muBlend = (1 - PRED_W_ENS) * pred.mu[i] + PRED_W_ENS * ensI;
      const ownV = 0.55 * tide.own[i] + 0.45 * own.own[i];
      const sig = sqrt(max(1e-10, ownV));
      pA[i] = muBlend + 0.5 * (pNoise[i] + sys);
      pTrade[i] = costs[i] / horizon;

      const change = pHours === 0 ? 0 : pBook[i] - pPrevBook[i];
      pFlow[i] = 0.8 * pFlow[i] + change;
      pPrevBook[i] = pBook[i];
      const sc = max(0.01, min(0.1, 0.0002 / sig));
      const ahead = pBook[i] - 0.9 * pHeld[i] + 2.4 * pFlow[i];
      const support = max(-1.6, min(1.6, (sign(pHeld[i]) * pA[i] / sig - 0.09) / 0.16));
      const unwind = max(0.2, min(2, 1 + 0.58 * support));
      pA[i] += pTrade[i] * (PRED_CONT_W * tanh(ahead / (0.75 * sc)) - PRED_UNWIND_W * unwind * tanh(pHeld[i] / sc));

      const zMu = muBlend / sqrt(max(1e-10, pNoise[i]));
      if (abs(pBook[i]) > 0.02 && sign(pBook[i]) * zMu < 0) conflict += abs(pBook[i]) * min(3, abs(zMu));
    }

    const pairCov = 0.75 * pred.pairLink * sqrt(pNoise[2] * pNoise[5]);
    for (let i = 0; i < M; i++) {
      const row = i * M;
      for (let j = 0; j < M; j++) {
        const spec = i === j ? pNoise[i] : ((i === 2 && j === 5) || (i === 5 && j === 2) ? pairCov : 0);
        const shared = mktVar * pred.beta[i] * pred.beta[j];
        const imp = i === j ? PRED_IMPACT * pNoise[i] : 0;
        pQ[row + j] = PRED_WHOLE * (spec + shared) + imp;
        pA[i] += imp * pHeld[j];
      }
    }

    const n = pHours + 1;
    const room = PRED_EARLY_RATE * pHours + 2.5 - pSpent;
    const credit = PRED_ADVANCE * max(0, 1 - (n / PRED_REPAY) ** 3);
    const available = PRED_PER_HOUR * n + credit - pSpent;
    const limit = min(PRED_STEP, max(0, min(available, room + PRED_EARLY_RATE)));
    const reserve = max(0, min(room, 2 * available));
    const premium = 1 + 1.3 * exp(-reserve / 0.95);
    const pace = (PRED_HIST * PRED_AIM + pSpent) / (PRED_HIST + pHours);
    const confGate = exp(-PRED_CONF_GATE * min(2.5, conflict));
    const baseP = PRED_CONST_P * exp(max(-2.5, min(3.5, PRED_PACE_K * (pace / PRED_AIM - 1)))) * premium * confGate;

    for (let i = 0; i < M; i++) {
      const totSd = sqrt(pNoise[i] + mktVar * pred.beta[i] * pred.beta[i]);
      const vMult = max(0.2, min(5, pow(totSd / 0.0085, PRED_P_VOL)));
      pPriceVec[i] = baseP * vMult;
    }

    const wNext = pHeld.slice();
    cheapestExact(wNext, (more) => settleVec(wNext, pProblem, pPriceVec, more), (x) => distance(x, pBook) <= limit);
    const target = grossOf(wNext) <= 1 ? wNext : pBook;
    const far = distance(target, pBook), use = min(limit, far);
    const share = far > 0 ? use / far : 0;
    const out = {};
    for (let i = 0; i < M; i++) {
      pHeld[i] = pBook[i] + share * (target[i] - pBook[i]);
      const units = trunc(pHeld[i] * GRID);
      if (units !== 0) out[SYMBOLS[i]] = units / GRID;
    }
    pSpent += use;
    pHours++;
    return out;
  }

  return (hour, answer, { tide, own }, costs) => {
    reconcile.observe(hour);
    for (let i = 0; i < M; i++) barsArr[i] = hour.bars[SYMBOLS[i]];
    currents.observe(barsArr);
    const pred = feat.step(hour, tide, own, currents);
    if (!own) return answer;
    for (let i = 0; i < M; i++) { book[i] = answer[SYMBOLS[i]] || 0; trade[i] = costs[i] / HOLD; }
    weigh(tide, own);
    const from = held ?? book, pace = used / hours / PACE;
    const next = settle(Float64Array.from(from), { Q, a, held: from, trade, book }, AWAY * pace * pace);
    let base = answer;
    if (next.every(Number.isFinite)) {
      held = next;
      base = move();
    }
    const refOut = refine(pred, base, tide, own, costs);
    const headRef = reconcile.decide(tide, own, currents, costs, refOut, pred);
    return stepPredMu(headRef, pred, tide, own, costs);
  };
}
