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

// Step 1: Unbiased (no path-demeaning) Sharpe check for time-series signals
const tsKeys = ['mkt_r24', 'mkt_r48', 'mkt_r72', 'mkt_r168', 'mkt_r336'];
const tsSharpes = Object.fromEntries(tsKeys.map((k) => [k, []]));

for (let p = 0; p < markets.length; p++) {
  const mkt = markets[p];
  const strat = createStrategy();
  const pathTrace = [];
  let cap = null;
  globalThis.__captureHook = (obj) => { cap = obj; };

  const prevC = new Float64Array(N), prevDep = new Float64Array(N);
  const emaDep6 = new Float64Array(N), emaDep12 = new Float64Array(N), emaDep24 = new Float64Array(N);
  const emaR4 = new Float64Array(N), emaR24 = new Float64Array(N), emaR48 = new Float64Array(N);
  const emaR72 = new Float64Array(N), emaR168 = new Float64Array(N), emaR336 = new Float64Array(N);
  const maxC48 = new Float64Array(N), maxH24 = new Float64Array(N), minL24 = new Float64Array(N);
  const emaPeg120 = { v: 0, init: false };
  let barIdx = 0;

  const tsBuf = Object.fromEntries(tsKeys.map((k) => [k, []]));
  const openBuf = [];

  const answers = collectDecisions(() => ({
    onBar(hour) {
      cap = null;
      const headRef = strat.onBar(hour) || {};
      const bars = SYMBOLS.map((s) => hour.bars[s]);
      const rCC = new Float64Array(N), depChg = new Float64Array(N);
      for (let i = 0; i < N; i++) {
        const b = bars[i];
        const lc = log(b.c), lh = log(b.h), ll = log(b.l);
        rCC[i] = barIdx > 0 ? lc - prevC[i] : 0;
        const d0 = log(max(1, b.c_depth[0]));
        depChg[i] = barIdx > 0 ? d0 - prevDep[i] : 0;
        if (barIdx === 0) {
          maxC48[i] = lc; maxH24[i] = lh; minL24[i] = ll;
        } else {
          emaDep6[i] = 0.83 * emaDep6[i] + 0.17 * depChg[i];
          emaDep12[i] = 0.92 * emaDep12[i] + 0.08 * depChg[i];
          emaDep24[i] = 0.96 * emaDep24[i] + 0.04 * depChg[i];
          emaR4[i] = 0.75 * emaR4[i] + 0.25 * rCC[i];
          emaR24[i] = 0.96 * emaR24[i] + 0.04 * rCC[i];
          emaR48[i] = 0.98 * emaR48[i] + 0.02 * rCC[i];
          emaR72[i] = 0.986 * emaR72[i] + 0.014 * rCC[i];
          emaR168[i] = 0.994 * emaR168[i] + 0.006 * rCC[i];
          emaR336[i] = 0.997 * emaR336[i] + 0.003 * rCC[i];
          maxC48[i] = max(lc, maxC48[i] - 0.002);
          maxH24[i] = max(lh, maxH24[i] - 0.004);
          minL24[i] = min(ll, minL24[i] + 0.004);
        }
        prevC[i] = lc; prevDep[i] = d0;
      }
      const peg = log(bars[2].c / bars[5].c);
      if (!emaPeg120.init) { emaPeg120.v = peg; emaPeg120.init = true; }
      else emaPeg120.v = (119 * emaPeg120.v + peg) / 120;

      if (cap) {
        const headBook = new Float64Array(N), ens = new Float64Array(N);
        const dd48 = new Float64Array(N), hd24 = new Float64Array(N), rangePos24 = new Float64Array(N);
        const dep6 = new Float64Array(N), dep12 = new Float64Array(N), pegSig = new Float64Array(N);
        let m24 = 0, m48 = 0, m72 = 0, m168 = 0, m336 = 0;
        let ddM = 0, hdM = 0, d6M = 0, d12M = 0;
        for (let i = 0; i < N; i++) {
          headBook[i] = headRef[SYMBOLS[i]] || 0;
          ens[i] = 0.34 * cap.tide.drift[i] + 0.40 * cap.currents.drift[i] + 0.26 * cap.own.nextDrift[i];
          dd48[i] = log(bars[i].c) - maxC48[i]; ddM += dd48[i] / N;
          hd24[i] = log(bars[i].c) - maxH24[i]; hdM += hd24[i] / N;
          const span = max(1e-4, maxH24[i] - minL24[i]);
          rangePos24[i] = (log(bars[i].c) - minL24[i]) / span - 0.5;
          dep6[i] = emaDep6[i]; d6M += dep6[i] / N;
          dep12[i] = emaDep12[i]; d12M += dep12[i] / N;
          m24 += emaR24[i] / N; m48 += emaR48[i] / N; m72 += emaR72[i] / N; m168 += emaR168[i] / N; m336 += emaR336[i] / N;
        }
        // Cross-sectionally demeaned orthogonal signals
        for (let i = 0; i < N; i++) {
          dd48[i] -= ddM; hd24[i] -= hdM; dep6[i] -= d6M; dep12[i] -= d12M;
        }
        pegSig[2] = -(peg - emaPeg120.v); pegSig[5] = (peg - emaPeg120.v);

        const rank4 = new Float64Array(N);
        const idx4 = Array.from({ length: N }, (_, i) => i).sort((a, b) => emaR4[a] - emaR4[b]);
        idx4.forEach((symIdx, r) => { rank4[symIdx] = (r - 3.5) / 3.5; });

        tsBuf.mkt_r24.push(-m24); tsBuf.mkt_r48.push(-m48); tsBuf.mkt_r72.push(-m72);
        tsBuf.mkt_r168.push(-m168); tsBuf.mkt_r336.push(-m336);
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
          dd48, hd24, rangePos24, dep6, dep12, pegSig, rank4, m168, m48,
        });
      } else {
        pathTrace.push(null);
      }
      barIdx++;
      return headRef;
    },
  }), mkt);
  globalThis.__captureHook = null;

  // Unbiased raw Sharpe of each TS reversal signal (without subtracting path mean of y)
  for (const k of tsKeys) {
    const rets = [];
    for (let i = 0; i < openBuf.length - 2; i++) {
      let rM = 0;
      for (let s = 0; s < N; s++) rM += (openBuf[i + 2][s] / openBuf[i + 1][s] - 1) / N;
      rets.push(sign(tsBuf[k][i]) * rM);
    }
    const mean = rets.reduce((a, b) => a + b, 0) / rets.length;
    const sd = sqrt(rets.reduce((a, b) => a + (b - mean) ** 2, 0) / (rets.length - 1));
    tsSharpes[k].push(sd > 0 ? (mean / sd) * sqrt(8760) : 0);
  }

  headBooks.push(booksOf(mkt, answers));
  traces.push({ answers, pathTrace });
}
const recSec = ((Date.now() - t0) / 1000).toFixed(1);

const tsCheck = {};
for (const k of tsKeys) {
  const arr = tsSharpes[k];
  const m = arr.reduce((a, b) => a + b, 0) / arr.length;
  const sd = sqrt(arr.reduce((a, b) => a + (b - m) ** 2, 0) / (arr.length - 1));
  const ev = arr.filter((_, i) => i % 2 === 0).reduce((a, b) => a + b, 0) / 16;
  const od = arr.filter((_, i) => i % 2 === 1).reduce((a, b) => a + b, 0) / 16;
  tsCheck[k] = { meanSh: +m.toFixed(2), t: +(m / (sd / sqrt(arr.length))).toFixed(2), ev: +ev.toFixed(2), od: +od.toFixed(2) };
}

// Step 2: Test adding orthogonal signals on top of b75ab33 (snr-v2, +1.153)
function evalOrtho(cfg) {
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
    AIM = 0.092,
    PER_HOUR = 0.11,
    EARLY_RATE = 0.13,
    ADVANCE = 3.0,
    REPAY = 300,
    STEP = 0.50,
    PACE_K = 1.8,
    HIST = 80,
    // Orthogonal signal weights (in units of local sdI):
    W_DD48 = 0.0,
    W_HD24 = 0.0,
    W_RP24 = 0.0,
    W_DEP6 = 0.0,
    W_DEP12 = 0.0,
    W_PEG = 0.0,
    W_RANK4 = 0.0,
    W_MKT168 = 0.0,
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
      let conflict = 0;

      for (let i = 0; i < N; i++) {
        const b2 = tr.beta[i] * tr.beta[i], sys = mktVar * b2;
        pNoise[i] = 1.32 * tr.varP[i] + 0.15 * sys;
        const sdI = sqrt(max(1e-10, pNoise[i]));
        let muBlend = (1 - W_ENS) * tr.mu[i] + W_ENS * tr.ens[i];

        // Add orthogonal signals (scaled naturally)
        if (W_DD48 !== 0) muBlend += W_DD48 * tanh(tr.dd48[i] / 0.05) * sdI;
        if (W_HD24 !== 0) muBlend += W_HD24 * tanh(tr.hd24[i] / 0.04) * sdI;
        if (W_RP24 !== 0) muBlend += W_RP24 * tr.rangePos24[i] * sdI;
        if (W_DEP6 !== 0) muBlend += W_DEP6 * tanh(tr.dep6[i] / 0.05) * sdI;
        if (W_DEP12 !== 0) muBlend += W_DEP12 * tanh(tr.dep12[i] / 0.04) * sdI;
        if (W_PEG !== 0) muBlend += W_PEG * tanh(tr.pegSig[i] / 0.004) * sdI;
        if (W_RANK4 !== 0) muBlend += W_RANK4 * tr.rank4[i] * sdI;
        if (W_MKT168 !== 0) muBlend += W_MKT168 * tanh(-tr.m168 / 0.001) * sdI;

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
  { name: 'DD48_-003', W_DD48: -0.03 },
  { name: 'DD48_-006', W_DD48: -0.06 },
  { name: 'HD24_-003', W_HD24: -0.03 },
  { name: 'HD24_-006', W_HD24: -0.06 },
  { name: 'RP24_-004', W_RP24: -0.04 },
  { name: 'DEP6_+003', W_DEP6: 0.03 },
  { name: 'DEP6_+006', W_DEP6: 0.06 },
  { name: 'DEP12_+004', W_DEP12: 0.04 },
  { name: 'PEG_+003', W_PEG: 0.03 },
  { name: 'RANK4_+002', W_RANK4: 0.02 },
  { name: 'MKT168_+004', W_MKT168: 0.04 },
  { name: 'MKT168_+008', W_MKT168: 0.08 },
  { name: 'COMBO_CS_1', W_DD48: -0.04, W_HD24: -0.03, W_DEP6: 0.04, W_PEG: 0.03 },
  { name: 'COMBO_CS_2', W_DD48: -0.06, W_HD24: -0.05, W_DEP6: 0.06, W_PEG: 0.04, W_RANK4: 0.02 },
  { name: 'COMBO_ALL', W_DD48: -0.04, W_HD24: -0.03, W_DEP6: 0.04, W_PEG: 0.03, W_MKT168: 0.05 },
];

const results = configs.map(evalOrtho);
results.sort((a, b) => b.delta - a.delta);
console.log(JSON.stringify({ recSec, totalSec: ((Date.now() - t0) / 1000).toFixed(1), tsCheck, results }, null, 2));
