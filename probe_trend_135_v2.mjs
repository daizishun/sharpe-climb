import path from 'node:path';
import { readSamples } from './tools/backtest.mjs';
import { booksOf, collectDecisions, judgePaths } from './tools/engine.mjs';
import { createStrategy } from './strategy/index.js';
import { distance, grossOf } from './strategy/descent.js';
import { SYMBOLS } from './strategy/universe.js';

const { abs, exp, log, max, min, pow, sign, sqrt, tanh, trunc } = Math;
const N = SYMBOLS.length;
const GRID = 1e6;
const root = import.meta.dirname;
const markets = readSamples(path.join(root, 'data/samples'));

const slope = new Float64Array(N);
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
  for (let i = 0; i < N; i++) {
    const r = i * N;
    slope[i] = a[i] - Q[r] * w0 - Q[r + 1] * w1 - Q[r + 2] * w2 - Q[r + 3] * w3 - Q[r + 4] * w4 - Q[r + 5] * w5 - Q[r + 6] * w6 - Q[r + 7] * w7;
  }
  for (let sweep = 0, most = 1; sweep < 40 && most > 1e-8; sweep++) {
    most = 0;
    for (let i = 0; i < N; i++) {
      const row = i * N, q = Q[row + i], wi = w[i];
      const x = peak3(slope[i] + q * wi, q, held[i], trade[i], book[i], awayVec[i] + more, 0, gross);
      const nx = x < -1 ? -1 : x > 1 ? 1 : x;
      const mv = nx - wi;
      if (mv === 0) continue;
      w[i] = nx;
      for (let j = 0; j < N; j++) slope[j] -= Q[row + j] * mv;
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

const t0 = Date.now();
const headBooks = [];
const traces = [];

for (let p = 0; p < markets.length; p++) {
  const mkt = markets[p];
  const strat = createStrategy();
  const pathTrace = [];
  let cap = null;
  globalThis.__captureHook = (obj) => { cap = obj; };

  const prevC = new Float64Array(N), prevDep = new Float64Array(N);
  const emaR24 = new Float64Array(N), emaR36 = new Float64Array(N);
  const emaDep6 = new Float64Array(N), emaDep12 = new Float64Array(N);
  let barIdx = 0;

  const answers = collectDecisions(() => ({
    onBar(hour) {
      cap = null;
      const headRef = strat.onBar(hour) || {};
      const bars = SYMBOLS.map((s) => hour.bars[s]);
      for (let i = 0; i < N; i++) {
        const b = bars[i];
        const lc = log(b.c);
        const r = barIdx > 0 ? lc - prevC[i] : 0;
        const d0 = log(max(1, b.c_depth[0]));
        const dc = barIdx > 0 ? d0 - prevDep[i] : 0;
        if (barIdx > 0) {
          emaR24[i] = 0.96 * emaR24[i] + 0.04 * r;
          emaR36[i] = 0.972 * emaR36[i] + 0.028 * r;
          emaDep6[i] = 0.83 * emaDep6[i] + 0.17 * dc;
          emaDep12[i] = 0.92 * emaDep12[i] + 0.08 * dc;
        }
        prevC[i] = lc; prevDep[i] = d0;
      }

      if (cap) {
        const headBook = new Float64Array(N), ens = new Float64Array(N);
        const dep6 = new Float64Array(N), dep12 = new Float64Array(N);
        let m24 = 0, m36 = 0, md6 = 0, md12 = 0;
        for (let i = 0; i < N; i++) {
          headBook[i] = headRef[SYMBOLS[i]] || 0;
          ens[i] = 0.34 * cap.tide.drift[i] + 0.40 * cap.currents.drift[i] + 0.26 * cap.own.nextDrift[i];
          m24 += emaR24[i] / N; m36 += emaR36[i] / N;
          md6 += emaDep6[i] / N; md12 += emaDep12[i] / N;
          dep6[i] = emaDep6[i]; dep12[i] = emaDep12[i];
        }
        for (let i = 0; i < N; i++) { dep6[i] -= md6; dep12[i] -= md12; }
        pathTrace.push({
          book: headBook,
          costs: Float64Array.from(cap.costs),
          mu: Float64Array.from(cap.pred.mu),
          ens,
          varP: Float64Array.from(cap.pred.varP),
          mktP: cap.pred.mktP,
          beta: Float64Array.from(cap.pred.beta),
          pairLink: cap.pred.pairLink,
          tideOwn: Float64Array.from(cap.tide.own),
          ownOwn: Float64Array.from(cap.own.own),
          dep6, dep12, m24, m36,
        });
      } else {
        pathTrace.push(null);
      }
      barIdx++;
      return headRef;
    },
  }), mkt);
  globalThis.__captureHook = null;
  headBooks.push(booksOf(mkt, answers));
  traces.push({ answers, pathTrace });
}
const recSec = ((Date.now() - t0) / 1000).toFixed(1);

function evalConfig(cfg) {
  const {
    name,
    WHOLE = 185,
    HORIZON = 11.0,
    FACTOR = 0.55,
    IMPACT = 130,
    CONT_W = 0.30,
    UNWIND_W = 0.25,
    W_ENS = 0.45,
    P_VOL = -0.40,
    CONST_P = 0.00020,
    CONF_GATE = 1.5,
    SNR_TILT = 0.30,
    AIM = 0.093,
    PER_HOUR = 0.11,
    EARLY_RATE = 0.13,
    ADVANCE = 3.0,
    REPAY = 300,
    STEP = 0.50,
    PACE_K = 1.8,
    HIST = 80,
    W_MKT24 = 0.04,
    W_DEP12 = 0.03,
    W_DEP6 = 0.0,
    RES_GATE = 0.6,
    SYM_RES_P = 0.0,    // >0: lower priceVec[i] when m24Sig & d12Sig agree on symbol i
    SYM_CON_P = 0.0,    // >0: lower priceVec[i] when muBlend & (m24Sig + d12Sig) agree on symbol i
    SYM_REV_P = 0.0,    // >0: raise priceVec[i] when muBlend & ens disagree on symbol i
    MKT_SCALE = 0.25,
  } = cfg;

  const candBooks = [];
  for (let p = 0; p < markets.length; p++) {
    const mkt = markets[p];
    const { answers: headAns, pathTrace } = traces[p];
    const candAns = new Array(headAns.length);

    const pHeld = new Float64Array(N), pBook = new Float64Array(N), pPrevBook = new Float64Array(N);
    const pFlow = new Float64Array(N), pTrade = new Float64Array(N);
    const pA = new Float64Array(N), pQ = new Float64Array(N * N), pNoise = new Float64Array(N), pPriceVec = new Float64Array(N);
    const pProblem = { Q: pQ, a: pA, held: pHeld, trade: pTrade, book: pBook };

    let hours = 0, spent = 0;
    for (let t = 0; t < pathTrace.length; t++) {
      const tr = pathTrace[t];
      if (!tr) { candAns[t] = headAns[t]; continue; }
      pBook.set(tr.book);
      if (hours === 0) for (let i = 0; i < N; i++) pHeld[i] = 0.4 * pBook[i];

      const mktVar = FACTOR * tr.mktP;
      const horizon = max(1, min(hours === 0 ? 0.75 * HORIZON : HORIZON, 504 - hours));
      const mktSd = sqrt(max(1e-10, 0.72 * tr.mktP));
      const m24Sig = tanh(tr.m24 / (MKT_SCALE * mktSd));
      const symRes = new Float64Array(N), symCon = new Float64Array(N), symDis = new Float64Array(N);
      let conflict = 0, resonance = 0;

      for (let i = 0; i < N; i++) {
        const b2 = tr.beta[i] * tr.beta[i], sys = mktVar * b2;
        pNoise[i] = 1.32 * tr.varP[i] + 0.15 * sys;
        const sdI = sqrt(max(1e-10, pNoise[i]));
        let muBlend = (1 - W_ENS) * tr.mu[i] + W_ENS * tr.ens[i];

        const d12Sig = tanh(tr.dep12[i] / 0.04);
        const d6Sig = tanh(tr.dep6[i] / 0.05);
        const ortho = W_MKT24 * m24Sig * tr.beta[i] + W_DEP12 * d12Sig + W_DEP6 * d6Sig;
        muBlend += ortho * sdI;

        if (m24Sig * d12Sig > 0) {
          const rVal = abs(m24Sig * d12Sig);
          resonance += rVal / N;
          symRes[i] = rVal;
        }
        const zMu = muBlend / sdI;
        if (zMu * ortho > 0) symCon[i] = min(1.5, abs(zMu) * (abs(m24Sig) + abs(d12Sig)));
        if (tr.mu[i] * tr.ens[i] < 0) symDis[i] = 1;

        const ownV = 0.55 * tr.tideOwn[i] + 0.45 * tr.ownOwn[i], sig = sqrt(max(1e-10, ownV));
        const snrBoost = SNR_TILT === 0 ? 1 : exp(SNR_TILT * min(1.5, max(-0.5, abs(zMu) - 0.3)));
        pA[i] = snrBoost * muBlend + 0.5 * (pNoise[i] + sys);
        pTrade[i] = tr.costs[i] / horizon;

        const change = hours === 0 ? 0 : pBook[i] - pPrevBook[i];
        pFlow[i] = 0.8 * pFlow[i] + change; pPrevBook[i] = pBook[i];
        const sc = max(0.01, min(0.1, 0.0002 / sig));
        const ahead = pBook[i] - 0.9 * pHeld[i] + 2.4 * pFlow[i];
        const support = max(-1.6, min(1.6, (sign(pHeld[i]) * pA[i] / sig - 0.09) / 0.16));
        const unwind = max(0.2, min(2, 1 + 0.58 * support));
        pA[i] += pTrade[i] * (CONT_W * tanh(ahead / (0.75 * sc)) - UNWIND_W * unwind * tanh(pHeld[i] / sc));
        if (abs(pBook[i]) > 0.02 && sign(pBook[i]) * zMu < 0) conflict += abs(pBook[i]) * min(3, abs(zMu));
      }

      const pairCov = 0.75 * tr.pairLink * sqrt(pNoise[2] * pNoise[5]);
      for (let i = 0; i < N; i++) {
        const row = i * N;
        for (let j = 0; j < N; j++) {
          const spec = i === j ? pNoise[i] : ((i === 2 && j === 5) || (i === 5 && j === 2) ? pairCov : 0);
          const shared = mktVar * tr.beta[i] * tr.beta[j];
          const imp = i === j ? IMPACT * pNoise[i] : 0;
          pQ[row + j] = WHOLE * (spec + shared) + imp;
          pA[i] += imp * pHeld[j];
        }
      }

      const n = hours + 1, room = EARLY_RATE * hours + 2.5 - spent;
      const credit = ADVANCE * max(0, 1 - (n / REPAY) ** 3);
      const available = PER_HOUR * n + credit - spent;
      const limit = min(STEP, max(0, min(available, room + EARLY_RATE)));
      const reserve = max(0, min(room, 2 * available));
      const premium = 1 + 1.3 * exp(-reserve / 0.95);
      const pace = (HIST * AIM + spent) / (HIST + hours);
      const rGate = RES_GATE === 0 ? 1 : exp(-RES_GATE * resonance * 3);
      const baseP = CONST_P * exp(max(-2.5, min(3.5, PACE_K * (pace / AIM - 1)))) * premium * exp(-CONF_GATE * min(2.5, conflict)) * rGate;
      for (let i = 0; i < N; i++) {
        const totSd = sqrt(pNoise[i] + mktVar * tr.beta[i] * tr.beta[i]);
        let pm = max(0.2, min(5, pow(totSd / 0.0085, P_VOL)));
        if (SYM_RES_P !== 0) pm *= exp(-SYM_RES_P * symRes[i]);
        if (SYM_CON_P !== 0) pm *= exp(-SYM_CON_P * symCon[i]);
        if (SYM_REV_P !== 0) pm *= exp(SYM_REV_P * symDis[i]);
        pPriceVec[i] = baseP * pm;
      }
      const wNext = pHeld.slice();
      cheapestExact(wNext, (more) => settleVec(wNext, pProblem, pPriceVec, more), (x) => distance(x, pBook) <= limit);
      const target = grossOf(wNext) <= 1 ? wNext : pBook;
      const far = distance(target, pBook), use = min(limit, far), share = far > 0 ? use / far : 0;
      const out = new Array(N);
      for (let i = 0; i < N; i++) {
        pHeld[i] = pBook[i] + share * (target[i] - pBook[i]);
        out[i] = trunc(pHeld[i] * GRID);
      }
      spent += use; hours++;
      candAns[t] = out;
    }
    candBooks.push(booksOf(mkt, candAns));
  }

  const j = judgePaths(markets, headBooks, candBooks, { maxMove: 0.10 });
  const evenIdx = markets.map((_, i) => i).filter((i) => i % 2 === 0);
  const oddIdx = markets.map((_, i) => i).filter((i) => i % 2 === 1);
  const jE = judgePaths(evenIdx.map((i) => markets[i]), evenIdx.map((i) => headBooks[i]), evenIdx.map((i) => candBooks[i]), { maxMove: 0.10 });
  const jO = judgePaths(oddIdx.map((i) => markets[i]), oddIdx.map((i) => headBooks[i]), oddIdx.map((i) => candBooks[i]), { maxMove: 0.10 });
  return {
    name,
    delta: +j.test.delta.toFixed(3),
    se: +j.test.se.toFixed(3),
    d2x: +j.costs.delta_stress.toFixed(3),
    move: +j.move.moved.toFixed(4),
    gross: +j.arms.candidate.mean_gross.toFixed(3),
    turnR: +j.costs.turnover_ratio.toFixed(3),
    even: +jE.test.delta.toFixed(3),
    evMove: +jE.move.moved.toFixed(4),
    ev2x: +jE.costs.delta_stress.toFixed(3),
    odd: +jO.test.delta.toFixed(3),
    od2x: +jO.costs.delta_stress.toFixed(3),
  };
}

const configs = [
  { name: 'RG06_P18_ref', RES_GATE: 0.6, CONST_P: 0.00018, AIM: 0.094, PER_HOUR: 0.112, EARLY_RATE: 0.132 },
  { name: 'RG12_P22', RES_GATE: 1.2, CONST_P: 0.00022 },
  { name: 'RG18_P26', RES_GATE: 1.8, CONST_P: 0.00026 },
  { name: 'RG25_P30', RES_GATE: 2.5, CONST_P: 0.00030 },
  { name: 'SR08_P21', RES_GATE: 0.6, SYM_RES_P: 0.8, CONST_P: 0.00021 },
  { name: 'SR15_P24', RES_GATE: 0.6, SYM_RES_P: 1.5, CONST_P: 0.00024 },
  { name: 'SC08_P22', RES_GATE: 0.6, SYM_CON_P: 0.8, CONST_P: 0.00022 },
  { name: 'SC15_P28', RES_GATE: 0.6, SYM_CON_P: 1.5, CONST_P: 0.00028 },
  { name: 'SD05_P16', RES_GATE: 0.6, SYM_REV_P: 0.5, CONST_P: 0.00016 },
  { name: 'SD10_P14', RES_GATE: 0.6, SYM_REV_P: 1.0, CONST_P: 0.00014 },
  { name: 'RG15_SR10_P28', RES_GATE: 1.5, SYM_RES_P: 1.0, CONST_P: 0.00028 },
  { name: 'RG15_SC08_SD05_P26', RES_GATE: 1.5, SYM_CON_P: 0.8, SYM_REV_P: 0.5, CONST_P: 0.00026 },
  { name: 'RG15_P24_DEP6_02', RES_GATE: 1.5, CONST_P: 0.00024, W_DEP6: 0.02, W_DEP12: 0.02 },
  { name: 'RG15_P24_I145_E48', RES_GATE: 1.5, CONST_P: 0.00024, IMPACT: 145, W_ENS: 0.48 },
  { name: 'RG15_P24_F62_I130', RES_GATE: 1.5, CONST_P: 0.00024, FACTOR: 0.62, IMPACT: 130 },
  { name: 'RG15_P24_F68_I120', RES_GATE: 1.5, CONST_P: 0.00024, FACTOR: 0.68, IMPACT: 120 },
];

const results = configs.map(evalConfig);
results.sort((a, b) => b.delta - a.delta);
console.log(JSON.stringify({ recSec, totalSec: ((Date.now() - t0) / 1000).toFixed(1), results }, null, 2));
