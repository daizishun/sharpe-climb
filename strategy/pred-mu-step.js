import { distance, grossOf } from './descent.js';
import { SYMBOLS } from './universe.js';

const { abs, exp, max, min, pow, sign, sqrt, tanh, trunc } = Math;
const M = SYMBOLS.length;
const GRID = 1000000;
const MEGA = [0, 2, 5, 6], MEME = [1, 3, 4, 7];

const PRED_WHOLE = 185, PRED_HORIZON = 10.5, PRED_FACTOR = 0.72, PRED_IMPACT = 140;
const PRED_CONT_W = 0.30, PRED_UNWIND_W = 0.25, PRED_W_ENS = 0.50, PRED_P_VOL = -0.40;
const PRED_CONST_P = 0.00020, CONF_GATE = 1.5, PRED_SNR_TILT = 0.30;
const PRED_AIM = 0.094, PRED_PER_HOUR = 0.112, PRED_EARLY_RATE = 0.135;
const PRED_ADVANCE = 3.0, PRED_REPAY = 300, PRED_STEP = 0.50, PRED_PACE_K = 1.8, PRED_HIST = 80;
const ALPHA_HEAD = 0.20;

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
  pull -= 2 * c1; if (pull <= q1) return k1;
  const q2 = q * k2;
  if (pull <= q2) return pull / q;
  pull -= 2 * c2; if (pull <= q2) return k2;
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
    if (fits(w)) high = price; else low = price;
  }
  place(high);
  return w;
}

const withinOne = (w) => grossOf(w) <= 1;
const settleVec = (w, problem, awayVec, more) => cheapestExact(w, (gross) => descendVec(w, problem, awayVec, more, gross), withinOne);

export function createPredMuStep() {
  const pHeld = new Float64Array(M), pBook = new Float64Array(M), pPrevBook = new Float64Array(M);
  const pFlow = new Float64Array(M), pTrade = new Float64Array(M);
  const pA = new Float64Array(M), pQ = new Float64Array(M * M), pNoise = new Float64Array(M), pPriceVec = new Float64Array(M);
  const pProblem = { Q: pQ, a: pA, held: pHeld, trade: pTrade, book: pBook };
  let pHours = 0, pSpent = 0, pInit = false;

  function step(headRef, pred, tide, own, currents, costs) {
    for (let i = 0; i < M; i++) pBook[i] = (1 - ALPHA_HEAD) * (headRef[SYMBOLS[i]] || 0);
    if (!pInit) { for (let i = 0; i < M; i++) pHeld[i] = 0.4 * pBook[i]; pInit = true; }
    const mktVar = PRED_FACTOR * pred.mktP;
    const horizon = max(1, min(pHours === 0 ? 0.75 * PRED_HORIZON : PRED_HORIZON, 504 - pHours));
    let conflict = 0;
    for (let i = 0; i < M; i++) {
      const b2 = pred.beta[i] * pred.beta[i], sys = mktVar * b2;
      pNoise[i] = 1.32 * pred.varP[i] + 0.15 * sys;
      const ensI = 0.34 * tide.drift[i] + 0.40 * currents.drift[i] + 0.26 * own.nextDrift[i];
      const muBlend = (1 - PRED_W_ENS) * pred.mu[i] + PRED_W_ENS * ensI;
      const ownV = 0.55 * tide.own[i] + 0.45 * own.own[i], sig = sqrt(max(1e-10, ownV));
      const zMu = muBlend / sqrt(max(1e-10, pNoise[i]));
      const snrBoost = exp(PRED_SNR_TILT * min(1.5, max(-0.5, abs(zMu) - 0.3)));
      pA[i] = snrBoost * muBlend + 0.5 * (pNoise[i] + sys);
      pTrade[i] = costs[i] / horizon;

      const change = pHours === 0 ? 0 : pBook[i] - pPrevBook[i];
      pFlow[i] = 0.8 * pFlow[i] + change; pPrevBook[i] = pBook[i];
      const sc = max(0.01, min(0.1, 0.0002 / sig));
      const ahead = pBook[i] - 0.9 * pHeld[i] + 2.4 * pFlow[i];
      const support = max(-1.6, min(1.6, (sign(pHeld[i]) * pA[i] / sig - 0.09) / 0.16));
      const unwind = max(0.2, min(2, 1 + 0.58 * support));
      pA[i] += pTrade[i] * (PRED_CONT_W * tanh(ahead / (0.75 * sc)) - PRED_UNWIND_W * unwind * tanh(pHeld[i] / sc));
      if (abs(pBook[i]) > 0.02 && sign(pBook[i]) * zMu < 0) conflict += abs(pBook[i]) * min(3, abs(zMu));
    }
    const pairCov = 0.75 * pred.pairLink * sqrt(pNoise[2] * pNoise[5]);
    for (let i = 0; i < M; i++) {
      const row = i * M;
      for (let j = 0; j < M; j++) {
        let spec = i === j ? pNoise[i] : ((i === 2 && j === 5) || (i === 5 && j === 2) ? pairCov : 0);
        if (i !== j) {
          const sPair = sqrt(pNoise[i] * pNoise[j]);
          if (MEGA.includes(i) && MEGA.includes(j)) spec += 0.08 * sPair;
          else if (MEME.includes(i) && MEME.includes(j)) spec -= 0.08 * sPair;
        }
        const shared = mktVar * pred.beta[i] * pred.beta[j];
        const imp = i === j ? PRED_IMPACT * pNoise[i] : 0;
        pQ[row + j] = PRED_WHOLE * (spec + shared) + imp;
        pA[i] += imp * pHeld[j];
      }
    }
    const n = pHours + 1, room = PRED_EARLY_RATE * pHours + 2.5 - pSpent;
    const credit = PRED_ADVANCE * max(0, 1 - (n / PRED_REPAY) ** 3);
    const available = PRED_PER_HOUR * n + credit - pSpent;
    const limit = min(PRED_STEP, max(0, min(available, room + PRED_EARLY_RATE)));
    const reserve = max(0, min(room, 2 * available));
    const premium = 1 + 1.3 * exp(-reserve / 0.95);
    const pace = (PRED_HIST * PRED_AIM + pSpent) / (PRED_HIST + pHours);
    const baseP = PRED_CONST_P * exp(max(-2.5, min(3.5, PRED_PACE_K * (pace / AIM_SAFE(pace) - 1)))) * premium * exp(-CONF_GATE * min(2.5, conflict));
    for (let i = 0; i < M; i++) {
      const totSd = sqrt(pNoise[i] + mktVar * pred.beta[i] * pred.beta[i]);
      pPriceVec[i] = baseP * max(0.2, min(5, pow(totSd / 0.0085, PRED_P_VOL)));
    }
    const wNext = pHeld.slice();
    cheapestExact(wNext, (more) => settleVec(wNext, pProblem, pPriceVec, more), (x) => distance(x, pBook) <= limit);
    const target = grossOf(wNext) <= 1 ? wNext : pBook;
    const far = distance(target, pBook), use = min(limit, far), share = far > 0 ? use / far : 0;
    const out = {};
    for (let i = 0; i < M; i++) {
      pHeld[i] = pBook[i] + share * (target[i] - pBook[i]);
      const units = trunc(pHeld[i] * GRID);
      if (units !== 0) out[SYMBOLS[i]] = units / GRID;
    }
    pSpent += use; pHours++;
    return out;
  }
  return { step };
}
function AIM_SAFE() { return PRED_AIM; }
