import { distance, grossOf } from './descent.js';
import { SYMBOLS } from './universe.js';

const { abs, exp, log, max, min, pow, sign, sqrt, tanh, trunc } = Math;
const M = SYMBOLS.length;
const GRID = 1000000;

const WHOLE = 170, HORIZON = 11.0, FACTOR = 0.72, IMPACT = 120, COST_IMP = 0.5;
const CONT_W = 0.30, UNWIND_W = 0.25, W_ENS = 0.48, P_VOL = -0.40, P_BETA = -0.50;
const CONST_P = 0.000174, CONF_GATE = 1.5, SNR_TILT = 0.20, RES_GATE = 1.2, SYM_SNR_P = 0.6;
const AIM = 0.094, PER_HOUR = 0.112, EARLY_RATE = 0.132, PATH_VOL_NORM = 0.50;
const ADVANCE = 8.0, REPAY = 300, STEP = 0.80, PACE_K = 0.5, HIST = 80;
const W_MKT24 = 0.04, W_DEP12 = 0.03, W_DEPOC = 0.025, W_RNG = 0.025, JENSEN_K = 0.60;
const FLOW_DECAY = 0.65, PAIR_MULT = 1.25, PAIR_CAP = 0.95;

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

export function createOrthoStep() {
  const prevC = new Float64Array(M), prevDep = new Float64Array(M);
  const emaR24 = new Float64Array(M), emaDep12 = new Float64Array(M), emaDepOC12 = new Float64Array(M);
  const emaRng6 = new Float64Array(M), emaRng48 = new Float64Array(M);
  const dep12 = new Float64Array(M), depOC12 = new Float64Array(M), rngRat = new Float64Array(M);
  const pHeld = new Float64Array(M), pBook = new Float64Array(M), pPrevBook = new Float64Array(M);
  const pFlow = new Float64Array(M), pTrade = new Float64Array(M), zArr = new Float64Array(M);
  const pA = new Float64Array(M), pQ = new Float64Array(M * M), pNoise = new Float64Array(M), pPriceVec = new Float64Array(M);
  const pProblem = { Q: pQ, a: pA, held: pHeld, trade: pTrade, book: pBook };
  let barIdx = 0, pHours = 0, pSpent = 0, pInit = false, emaMktSd = 0.0085;

  function observe(hour) {
    for (let i = 0; i < M; i++) {
      const b = hour.bars[SYMBOLS[i]];
      const lc = log(b.c), d0 = log(max(1, b.c_depth[0])), do0 = log(max(1, b.o_depth[0]));
      const r = barIdx > 0 ? lc - prevC[i] : 0;
      const dc = barIdx > 0 ? d0 - prevDep[i] : 0;
      const doc = d0 - do0;
      const rng = log(max(1e-6, b.h / b.l));
      if (barIdx === 0) {
        emaRng6[i] = rng; emaRng48[i] = rng;
      } else {
        emaR24[i] = 0.96 * emaR24[i] + 0.04 * r;
        emaDep12[i] = 0.92 * emaDep12[i] + 0.08 * dc;
        emaDepOC12[i] = 0.92 * emaDepOC12[i] + 0.08 * doc;
        emaRng6[i] = 0.83 * emaRng6[i] + 0.17 * rng;
        emaRng48[i] = 0.98 * emaRng48[i] + 0.02 * rng;
      }
      prevC[i] = lc; prevDep[i] = d0;
    }
    barIdx++;
  }

  function step(headRef, pred, tide, own, currents, costs) {
    let m24 = 0, md12 = 0, mdoc12 = 0, mrng = 0;
    for (let i = 0; i < M; i++) {
      pBook[i] = headRef[SYMBOLS[i]] || 0;
      m24 += emaR24[i] / M; md12 += emaDep12[i] / M; mdoc12 += emaDepOC12[i] / M;
      dep12[i] = emaDep12[i]; depOC12[i] = emaDepOC12[i];
      rngRat[i] = log(max(1e-6, emaRng6[i]) / max(1e-6, emaRng48[i]));
      mrng += rngRat[i] / M;
    }
    for (let i = 0; i < M; i++) { dep12[i] -= md12; depOC12[i] -= mdoc12; rngRat[i] -= mrng; }
    if (!pInit) { for (let i = 0; i < M; i++) pHeld[i] = 0.4 * pBook[i]; pInit = true; }

    const mktVar = FACTOR * pred.mktP;
    const horizon = max(1, min(pHours === 0 ? 0.75 * HORIZON : HORIZON, 504 - pHours));
    const mktSd = sqrt(max(1e-10, 0.72 * pred.mktP));
    emaMktSd = pHours === 0 ? mktSd : 0.985 * emaMktSd + 0.015 * mktSd;
    const m24Sig = tanh(m24 / (0.25 * mktSd));
    let conflict = 0, resonance = 0;

    for (let i = 0; i < M; i++) {
      const b2 = pred.beta[i] * pred.beta[i], sys = mktVar * b2;
      pNoise[i] = 1.32 * pred.varP[i] + 0.15 * sys;
      const sdI = sqrt(max(1e-10, pNoise[i]));
      const ensI = 0.34 * tide.drift[i] + 0.40 * currents.drift[i] + 0.26 * own.nextDrift[i];
      let muBlend = (1 - W_ENS) * pred.mu[i] + W_ENS * ensI;

      const d12Sig = tanh(dep12[i] / 0.04);
      muBlend += (W_MKT24 * m24Sig * pred.beta[i] + W_DEP12 * d12Sig) * sdI;
      muBlend += (W_DEPOC * tanh(depOC12[i] / 0.03) + W_RNG * tanh(rngRat[i] / 0.4)) * sdI;
      if (m24Sig * d12Sig > 0) resonance += abs(m24Sig * d12Sig) / M;

      const ownV = 0.55 * tide.own[i] + 0.45 * own.own[i], sig = sqrt(max(1e-10, ownV));
      const zMu = muBlend / sdI;
      zArr[i] = abs(zMu);
      const snrBoost = exp(SNR_TILT * min(1.5, max(-0.5, zArr[i] - 0.3)));
      pA[i] = snrBoost * muBlend + JENSEN_K * (pNoise[i] + sys);
      pTrade[i] = costs[i] / horizon;

      const change = pHours === 0 ? 0 : pBook[i] - pPrevBook[i];
      pFlow[i] = FLOW_DECAY * pFlow[i] + change; pPrevBook[i] = pBook[i];
      const sc = max(0.01, min(0.1, 0.0002 / sig));
      const ahead = pBook[i] - 0.9 * pHeld[i] + 2.4 * pFlow[i];
      const support = max(-1.6, min(1.6, (sign(pHeld[i]) * pA[i] / sig - 0.09) / 0.16));
      const unwind = max(0.2, min(2, 1 + 0.58 * support));
      pA[i] += pTrade[i] * (CONT_W * tanh(ahead / (0.75 * sc)) - UNWIND_W * unwind * tanh(pHeld[i] / sc));
      if (abs(pBook[i]) > 0.02 && sign(pBook[i]) * zMu < 0) conflict += abs(pBook[i]) * min(3, zArr[i]);
    }

    const pairCov = min(PAIR_CAP, PAIR_MULT * pred.pairLink) * sqrt(pNoise[2] * pNoise[5]);
    for (let i = 0; i < M; i++) {
      const row = i * M;
      for (let j = 0; j < M; j++) {
        const spec = i === j ? pNoise[i] : ((i === 2 && j === 5) || (i === 5 && j === 2) ? pairCov : 0);
        const shared = mktVar * pred.beta[i] * pred.beta[j];
        const impM = max(0.3, min(3, pow(costs[i] / 0.005, COST_IMP)));
        const imp = i === j ? IMPACT * impM * pNoise[i] : 0;
        pQ[row + j] = WHOLE * (spec + shared) + imp;
        pA[i] += imp * pHeld[j];
      }
    }

    const n = pHours + 1, room = EARLY_RATE * pHours + 2.5 - pSpent;
    const credit = ADVANCE * max(0, 1 - (n / REPAY) ** 3);
    const available = PER_HOUR * n + credit - pSpent;
    const limit = min(STEP, max(0, min(available, room + EARLY_RATE)));
    const reserve = max(0, min(room, 2 * available));
    const premium = 1 + 1.3 * exp(-reserve / 0.95);
    const pace = (HIST * AIM + pSpent) / (HIST + pHours);
    const rGate = exp(-RES_GATE * resonance * 3);
    const baseP = CONST_P * exp(max(-2.5, min(3.5, PACE_K * (pace / AIM - 1)))) * premium * exp(-CONF_GATE * min(2.5, conflict)) * rGate;
    const volRef = PATH_VOL_NORM * emaMktSd + (1 - PATH_VOL_NORM) * 0.0085;
    for (let i = 0; i < M; i++) {
      const totSd = sqrt(pNoise[i] + mktVar * pred.beta[i] * pred.beta[i]);
      let pm = max(0.2, min(5, pow(totSd / volRef, P_VOL)));
      pm *= exp(-SYM_SNR_P * max(-0.5, min(1.5, zArr[i] - 0.30)));
      pm *= max(0.25, min(4.0, pow(max(0.2, pred.beta[i]), P_BETA)));
      pPriceVec[i] = baseP * pm;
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
  return { observe, step };
}
