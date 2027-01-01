import path from 'node:path';
import { readSamples } from './tools/backtest.mjs';
import { booksOf, collectDecisions, judgePaths } from './tools/engine.mjs';
import { createStrategy } from './strategy/index.js';
import { distance, grossOf } from './strategy/descent.js';
import { SYMBOLS } from './strategy/universe.js';

const { abs, exp, log, max, min, pow, sign, sqrt, tanh, trunc } = Math;
const N = SYMBOLS.length;
const GRID = 1e6;
const MEGA = [0, 2, 5, 6], MEME = [1, 3, 4, 7];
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

const trendKeys = ['mkt_r6', 'mkt_r12', 'mkt_r24', 'mkt_r36', 'mkt_r48', 'btc_r24', 'sol_r24', 'eth_r24', 'mkt_dep12', 'mkt_dep24', 'own_r24_ts'];
const trendSh = Object.fromEntries(trendKeys.map((k) => [k, []]));

for (let p = 0; p < markets.length; p++) {
  const mkt = markets[p];
  const strat = createStrategy();
  const pathTrace = [];
  let cap = null;
  globalThis.__captureHook = (obj) => { cap = obj; };

  const prevC = new Float64Array(N), prevDep = new Float64Array(N);
  const emaR6 = new Float64Array(N), emaR12 = new Float64Array(N), emaR24 = new Float64Array(N);
  const emaR36 = new Float64Array(N), emaR48 = new Float64Array(N);
  const emaDep12 = new Float64Array(N), emaDep24 = new Float64Array(N);
  const emaV24 = new Float64Array(N).fill(1e-4);
  let barIdx = 0;

  const sigBuf = Object.fromEntries(trendKeys.map((k) => [k, []]));
  const openBuf = [];

  const answers = collectDecisions(() => ({
    onBar(hour) {
      cap = null;
      const headRef = strat.onBar(hour) || {};
      const bars = SYMBOLS.map((s) => hour.bars[s]);
      const rCC = new Float64Array(N), depChg = new Float64Array(N);
      for (let i = 0; i < N; i++) {
        const b = bars[i];
        const lc = log(b.c);
        rCC[i] = barIdx > 0 ? lc - prevC[i] : 0;
        const d0 = log(max(1, b.c_depth[0]));
        depChg[i] = barIdx > 0 ? d0 - prevDep[i] : 0;
        if (barIdx > 0) {
          emaR6[i] = 0.83 * emaR6[i] + 0.17 * rCC[i];
          emaR12[i] = 0.92 * emaR12[i] + 0.08 * rCC[i];
          emaR24[i] = 0.96 * emaR24[i] + 0.04 * rCC[i];
          emaR36[i] = 0.972 * emaR36[i] + 0.028 * rCC[i];
          emaR48[i] = 0.98 * emaR48[i] + 0.02 * rCC[i];
          emaDep12[i] = 0.92 * emaDep12[i] + 0.08 * depChg[i];
          emaDep24[i] = 0.96 * emaDep24[i] + 0.04 * depChg[i];
          emaV24[i] = 0.96 * emaV24[i] + 0.04 * rCC[i] * rCC[i];
        }
        prevC[i] = lc; prevDep[i] = d0;
      }

      if (cap) {
        const headBook = new Float64Array(N), ens = new Float64Array(N);
        const dep12 = new Float64Array(N), dep24 = new Float64Array(N), r24 = new Float64Array(N);
        let m6 = 0, m12 = 0, m24 = 0, m36 = 0, m48 = 0, md12 = 0, md24 = 0;
        for (let i = 0; i < N; i++) {
          headBook[i] = headRef[SYMBOLS[i]] || 0;
          ens[i] = 0.34 * cap.tide.drift[i] + 0.40 * cap.currents.drift[i] + 0.26 * cap.own.nextDrift[i];
          m6 += emaR6[i] / N; m12 += emaR12[i] / N; m24 += emaR24[i] / N;
          m36 += emaR36[i] / N; m48 += emaR48[i] / N;
          md12 += emaDep12[i] / N; md24 += emaDep24[i] / N;
          dep12[i] = emaDep12[i]; dep24[i] = emaDep24[i];
          r24[i] = emaR24[i] / sqrt(max(1e-8, emaV24[i]));
        }
        for (let i = 0; i < N; i++) { dep12[i] -= md12; dep24[i] -= md24; }

        sigBuf.mkt_r6.push(m6); sigBuf.mkt_r12.push(m12); sigBuf.mkt_r24.push(m24);
        sigBuf.mkt_r36.push(m36); sigBuf.mkt_r48.push(m48);
        sigBuf.btc_r24.push(emaR24[0]); sigBuf.sol_r24.push(emaR24[5]); sigBuf.eth_r24.push(emaR24[6]);
        sigBuf.mkt_dep12.push(md12); sigBuf.mkt_dep24.push(md24);
        sigBuf.own_r24_ts.push(Float64Array.from(r24));
        openBuf.push(Float64Array.from(bars, (b) => b.o));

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
          dep12, dep24, r24, m6, m12, m24, m48, md12, md24, btc24: emaR24[0],
        });
      } else {
        pathTrace.push(null);
      }
      barIdx++;
      return headRef;
    },
  }), mkt);
  globalThis.__captureHook = null;

  for (const k of trendKeys) {
    const rets = [];
    for (let i = 0; i < openBuf.length - 2; i++) {
      if (k === 'own_r24_ts') {
        let pRet = 0;
        const v = sigBuf[k][i];
        for (let s = 0; s < N; s++) pRet += sign(v[s]) * (openBuf[i + 2][s] / openBuf[i + 1][s] - 1) / N;
        rets.push(pRet);
      } else {
        let rM = 0;
        for (let s = 0; s < N; s++) rM += (openBuf[i + 2][s] / openBuf[i + 1][s] - 1) / N;
        rets.push(sign(sigBuf[k][i]) * rM);
      }
    }
    const mean = rets.reduce((a, b) => a + b, 0) / rets.length;
    const sd = sqrt(rets.reduce((a, b) => a + (b - mean) ** 2, 0) / (rets.length - 1));
    trendSh[k].push(sd > 0 ? (mean / sd) * sqrt(8760) : 0);
  }

  headBooks.push(booksOf(mkt, answers));
  traces.push({ answers, pathTrace });
}
const recSec = ((Date.now() - t0) / 1000).toFixed(1);

const trendReport = {};
for (const k of trendKeys) {
  const arr = trendSh[k];
  const m = arr.reduce((a, b) => a + b, 0) / arr.length;
  const sd = sqrt(arr.reduce((a, b) => a + (b - m) ** 2, 0) / (arr.length - 1));
  const ev = arr.filter((_, i) => i % 2 === 0).reduce((a, b) => a + b, 0) / 16;
  const od = arr.filter((_, i) => i % 2 === 1).reduce((a, b) => a + b, 0) / 16;
  trendReport[k] = { meanSh: +m.toFixed(2), t: +(m / (sd / sqrt(arr.length))).toFixed(2), ev: +ev.toFixed(2), od: +od.toFixed(2) };
}

function evalConfig(cfg) {
  const {
    name,
    WHOLE = 185,
    HORIZON = 11.0,
    FACTOR = 0.72,
    IMPACT = 100,
    CONT_W = 0.30,
    UNWIND_W = 0.25,
    W_ENS = 0.35,
    P_VOL = -0.40,
    CONST_P = 0.00020,
    CONF_GATE = 1.5,
    SNR_TILT = 0.30,
    CLUSTER_K = 0.0,
    AIM = 0.092,
    PER_HOUR = 0.11,
    EARLY_RATE = 0.13,
    ADVANCE = 3.0,
    REPAY = 300,
    STEP = 0.50,
    PACE_K = 1.8,
    HIST = 80,
    // Orthogonal positive trend & depth momentum levers:
    W_MKT24 = 0.0,    // market 24h positive trend (applied * beta[i] * sdI)
    W_MKT12 = 0.0,    // market 12h positive trend
    W_OWN24 = 0.0,    // per-symbol 24h positive trend (time-series)
    W_DEP12 = 0.0,    // cross-sectional 12h depth change
    W_MKTDEP = 0.0,   // market-wide depth change
    TILT_BETA = true, // multiply market trend by beta[i]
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
      const mktSd = sqrt(max(1e-10, mktVar));
      const m24Sig = tanh(tr.m24 / (0.25 * mktSd));
      const m12Sig = tanh(tr.m12 / (0.35 * mktSd));
      const mdSig = tanh(tr.md12 / 0.02);
      let conflict = 0;

      for (let i = 0; i < N; i++) {
        const b2 = tr.beta[i] * tr.beta[i], sys = mktVar * b2;
        pNoise[i] = 1.32 * tr.varP[i] + 0.15 * sys;
        const sdI = sqrt(max(1e-10, pNoise[i]));
        let muBlend = (1 - W_ENS) * tr.mu[i] + W_ENS * tr.ens[i];

        const bMult = TILT_BETA ? tr.beta[i] : 1;
        if (W_MKT24 !== 0) muBlend += W_MKT24 * m24Sig * bMult * sdI;
        if (W_MKT12 !== 0) muBlend += W_MKT12 * m12Sig * bMult * sdI;
        if (W_OWN24 !== 0) muBlend += W_OWN24 * tanh(tr.r24[i] / 0.35) * sdI;
        if (W_DEP12 !== 0) muBlend += W_DEP12 * tanh(tr.dep12[i] / 0.04) * sdI;
        if (W_MKTDEP !== 0) muBlend += W_MKTDEP * mdSig * bMult * sdI;

        const ownV = 0.55 * tr.tideOwn[i] + 0.45 * tr.ownOwn[i], sig = sqrt(max(1e-10, ownV));
        const zMu = muBlend / sdI;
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
          let spec = i === j ? pNoise[i] : ((i === 2 && j === 5) || (i === 5 && j === 2) ? pairCov : 0);
          if (i !== j && CLUSTER_K !== 0) {
            const sPair = sqrt(pNoise[i] * pNoise[j]);
            if (MEGA.includes(i) && MEGA.includes(j)) spec += CLUSTER_K * sPair;
            else if (MEME.includes(i) && MEME.includes(j)) spec -= CLUSTER_K * sPair;
          }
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
      const baseP = CONST_P * exp(max(-2.5, min(3.5, PACE_K * (pace / AIM - 1)))) * premium * exp(-CONF_GATE * min(2.5, conflict));
      for (let i = 0; i < N; i++) {
        const totSd = sqrt(pNoise[i] + mktVar * tr.beta[i] * tr.beta[i]);
        pPriceVec[i] = baseP * max(0.2, min(5, pow(totSd / 0.0085, P_VOL)));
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
    ev2x: +jE.costs.delta_stress.toFixed(3),
    odd: +jO.test.delta.toFixed(3),
    od2x: +jO.costs.delta_stress.toFixed(3),
  };
}

const configs = [
  { name: 'ref_snr_v2' },
  { name: 'MKT24_+004', W_MKT24: 0.04 },
  { name: 'MKT24_+008', W_MKT24: 0.08 },
  { name: 'MKT24_+015', W_MKT24: 0.15 },
  { name: 'MKT24_+015_noB', W_MKT24: 0.15, TILT_BETA: false },
  { name: 'MKT12_+008', W_MKT12: 0.08 },
  { name: 'OWN24_+005', W_OWN24: 0.05 },
  { name: 'OWN24_+010', W_OWN24: 0.10 },
  { name: 'OWN24_+018', W_OWN24: 0.18 },
  { name: 'DEP12_+004', W_DEP12: 0.04 },
  { name: 'MKTDEP_+006', W_MKTDEP: 0.06 },
  { name: 'OWN24_010_DEP12_004', W_OWN24: 0.10, W_DEP12: 0.04 },
  { name: 'MKT24_010_OWN24_008_DEP12_004', W_MKT24: 0.10, W_OWN24: 0.08, W_DEP12: 0.04 },
  { name: 'MKT24_015_DEP12_004_E45_I130', W_MKT24: 0.15, W_DEP12: 0.04, W_ENS: 0.45, IMPACT: 130 },
  { name: 'OWN24_015_E45_I130_CK08', W_OWN24: 0.15, W_ENS: 0.45, IMPACT: 130, CLUSTER_K: 0.08 },
  { name: 'MKT24_020_OWN24_012_E45_I130', W_MKT24: 0.20, W_OWN24: 0.12, W_ENS: 0.45, IMPACT: 130 },
];

const results = configs.map(evalConfig);
results.sort((a, b) => b.delta - a.delta);
console.log(JSON.stringify({ recSec, totalSec: ((Date.now() - t0) / 1000).toFixed(1), trendReport, results }, null, 2));
