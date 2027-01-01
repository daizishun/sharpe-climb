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

function descendVec(w, problem, awayVec, more, gross, wCap) {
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
      const nx = x < -wCap ? -wCap : x > wCap ? wCap : x;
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
const settleVec = (w, problem, awayVec, more, wCap) => cheapestExact(w, (gross) => descendVec(w, problem, awayVec, more, gross, wCap), withinOne);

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
  const emaR24 = new Float64Array(N), emaDep12 = new Float64Array(N), emaDepOC12 = new Float64Array(N);
  const emaRng6 = new Float64Array(N), emaRng48 = new Float64Array(N);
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
        const do0 = log(max(1, b.o_depth[0]));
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

      if (cap) {
        const headBook = new Float64Array(N), ens = new Float64Array(N);
        const dep12 = new Float64Array(N), depOC12 = new Float64Array(N), rngRat = new Float64Array(N);
        let m24 = 0, md12 = 0, mdoc12 = 0, mrng = 0;
        for (let i = 0; i < N; i++) {
          headBook[i] = headRef[SYMBOLS[i]] || 0;
          ens[i] = 0.34 * cap.tide.drift[i] + 0.40 * cap.currents.drift[i] + 0.26 * cap.own.nextDrift[i];
          m24 += emaR24[i] / N; md12 += emaDep12[i] / N; mdoc12 += emaDepOC12[i] / N;
          dep12[i] = emaDep12[i]; depOC12[i] = emaDepOC12[i];
          rngRat[i] = log(max(1e-6, emaRng6[i]) / max(1e-6, emaRng48[i])); mrng += rngRat[i] / N;
        }
        for (let i = 0; i < N; i++) {
          dep12[i] -= md12; depOC12[i] -= mdoc12; rngRat[i] -= mrng;
        }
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
          dep12, depOC12, rngRat, m24,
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
    freePace = true,
    symSnr = true,
    costImp = true,
    CONST_P = 0.000168,
    ALPHA = 1.0,
    W_CAP = 1.0,
    D_CAP = 1.0,
    SYM_SNR_P_VAL = 0.6,
  } = cfg;

  const WHOLE = costImp ? 170 : 175;
  const COST_IMP = costImp ? 0.5 : 0.0;
  const PACE_K = freePace ? 0.5 : 1.8;
  const ADVANCE = freePace ? 8.0 : 3.0;
  const STEP = freePace ? 0.80 : 0.50;
  const SYM_SNR_P = symSnr ? SYM_SNR_P_VAL : 0.0;

  const HORIZON = 11.0, FACTOR = 0.72, IMPACT = 120;
  const CONT_W = 0.30, UNWIND_W = 0.25, W_ENS = 0.48, P_VOL = -0.40;
  const CONF_GATE = 1.5, SNR_TILT = 0.20, RES_GATE = 1.2;
  const AIM = 0.094, PER_HOUR = 0.112, EARLY_RATE = 0.132, REPAY = 300, HIST = 80;
  const W_MKT24 = 0.04, W_DEP12 = 0.03, W_DEPOC = 0.025, W_RNG = 0.025, JENSEN_K = 0.60;

  const candBooks = [];
  for (let p = 0; p < markets.length; p++) {
    const mkt = markets[p];
    const { answers: headAns, pathTrace } = traces[p];
    const candAns = new Array(headAns.length);

    const pHeld = new Float64Array(N), pBook = new Float64Array(N), pPrevBook = new Float64Array(N);
    const pFlow = new Float64Array(N), pTrade = new Float64Array(N), zArr = new Float64Array(N);
    const pA = new Float64Array(N), pQ = new Float64Array(N * N), pNoise = new Float64Array(N), pPriceVec = new Float64Array(N);
    const pProblem = { Q: pQ, a: pA, held: pHeld, trade: pTrade, book: pBook };

    let hours = 0, spent = 0;
    for (let t = 0; t < pathTrace.length; t++) {
      const tr = pathTrace[t];
      if (!tr) { candAns[t] = headAns[t]; continue; }
      pBook.set(tr.book);
      if (hours === 0) for (let i = 0; i < N; i++) pHeld[i] = 0.4 * pBook[i];

      const mktSd = sqrt(max(1e-10, 0.72 * tr.mktP));
      const m24Sig = tanh(tr.m24 / (0.25 * mktSd));
      const mktVar = FACTOR * tr.mktP;
      const horizon = max(1, min(hours === 0 ? 0.75 * HORIZON : HORIZON, 504 - hours));
      let conflict = 0, resonance = 0;

      for (let i = 0; i < N; i++) {
        const b2 = tr.beta[i] * tr.beta[i], sys = mktVar * b2;
        pNoise[i] = 1.32 * tr.varP[i] + 0.15 * sys;
        const sdI = sqrt(max(1e-10, pNoise[i]));
        let muBlend = (1 - W_ENS) * tr.mu[i] + W_ENS * tr.ens[i];

        const d12Sig = tanh(tr.dep12[i] / 0.04);
        muBlend += (W_MKT24 * m24Sig * tr.beta[i] + W_DEP12 * d12Sig) * sdI;
        muBlend += (W_DEPOC * tanh(tr.depOC12[i] / 0.03) + W_RNG * tanh(tr.rngRat[i] / 0.4)) * sdI;
        if (m24Sig * d12Sig > 0) resonance += abs(m24Sig * d12Sig) / N;

        const ownV = 0.55 * tr.tideOwn[i] + 0.45 * tr.ownOwn[i], sig = sqrt(max(1e-10, ownV));
        const zMu = muBlend / sdI;
        zArr[i] = abs(zMu);
        const snrBoost = exp(SNR_TILT * min(1.5, max(-0.5, zArr[i] - 0.3)));
        pA[i] = snrBoost * muBlend + JENSEN_K * (pNoise[i] + sys);
        pTrade[i] = tr.costs[i] / horizon;

        const change = hours === 0 ? 0 : pBook[i] - pPrevBook[i];
        pFlow[i] = 0.8 * pFlow[i] + change; pPrevBook[i] = pBook[i];
        const sc = max(0.01, min(0.1, 0.0002 / sig));
        const ahead = pBook[i] - 0.9 * pHeld[i] + 2.4 * pFlow[i];
        const support = max(-1.6, min(1.6, (sign(pHeld[i]) * pA[i] / sig - 0.09) / 0.16));
        const unwind = max(0.2, min(2, 1 + 0.58 * support));
        pA[i] += pTrade[i] * (CONT_W * tanh(ahead / (0.75 * sc)) - UNWIND_W * unwind * tanh(pHeld[i] / sc));
        if (abs(pBook[i]) > 0.02 && sign(pBook[i]) * zMu < 0) conflict += abs(pBook[i]) * min(3, zArr[i]);
      }

      const pairCov = 0.75 * tr.pairLink * sqrt(pNoise[2] * pNoise[5]);
      for (let i = 0; i < N; i++) {
        const row = i * N;
        for (let j = 0; j < N; j++) {
          const spec = i === j ? pNoise[i] : ((i === 2 && j === 5) || (i === 5 && j === 2) ? pairCov : 0);
          const shared = mktVar * tr.beta[i] * tr.beta[j];
          const impM = COST_IMP === 0 ? 1 : max(0.3, min(3, pow(tr.costs[i] / 0.005, COST_IMP)));
          const imp = i === j ? IMPACT * impM * pNoise[i] : 0;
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
      const rGate = exp(-RES_GATE * resonance * 3);
      const baseP = CONST_P * exp(max(-2.5, min(3.5, PACE_K * (pace / AIM - 1)))) * premium * exp(-CONF_GATE * min(2.5, conflict)) * rGate;
      for (let i = 0; i < N; i++) {
        const totSd = sqrt(pNoise[i] + mktVar * tr.beta[i] * tr.beta[i]);
        let pm = max(0.2, min(5, pow(totSd / 0.0085, P_VOL)));
        if (SYM_SNR_P !== 0) pm *= exp(-SYM_SNR_P * max(-0.5, min(1.5, zArr[i] - 0.30)));
        pPriceVec[i] = baseP * pm;
      }
      const wNext = pHeld.slice();
      cheapestExact(wNext, (more) => settleVec(wNext, pProblem, pPriceVec, more, W_CAP), (x) => distance(x, pBook) <= limit);
      const target = grossOf(wNext) <= 1 ? wNext : pBook;
      const far = distance(target, pBook), use = min(limit, far), share = far > 0 ? use / far : 0;
      const wTmp = new Float64Array(N);
      let gTmp = 0;
      for (let i = 0; i < N; i++) {
        let wi = pBook[i] + share * (target[i] - pBook[i]);
        if (D_CAP < 1.0) {
          const dv = wi - pBook[i];
          if (dv > D_CAP) wi = pBook[i] + D_CAP;
          else if (dv < -D_CAP) wi = pBook[i] - D_CAP;
        }
        wTmp[i] = wi;
        gTmp += abs(wi);
      }
      const scG = gTmp > 1 ? 1 / gTmp : 1;
      const out = new Array(N);
      for (let i = 0; i < N; i++) {
        pHeld[i] = wTmp[i] * scG;
        const wOut = ALPHA < 1.0 ? pBook[i] + ALPHA * (pHeld[i] - pBook[i]) : pHeld[i];
        out[i] = trunc(wOut * GRID);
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
    odMove: +jO.move.moved.toFixed(4),
    od2x: +jO.costs.delta_stress.toFixed(3),
  };
}

const ablation = [
  { name: '000_base_8129a12', freePace: false, symSnr: false, costImp: false, CONST_P: 0.000195 },
  { name: '100_FreePace',     freePace: true,  symSnr: false, costImp: false, CONST_P: 0.000195 },
  { name: '010_SymSNR',       freePace: false, symSnr: true,  costImp: false, CONST_P: 0.000185 },
  { name: '001_CostImp',      freePace: false, symSnr: false, costImp: true,  CONST_P: 0.000185 },
  { name: '110_FP+SNR',       freePace: true,  symSnr: true,  costImp: false, CONST_P: 0.000178 },
  { name: '101_FP+CI',        freePace: true,  symSnr: false, costImp: true,  CONST_P: 0.000185 },
  { name: '011_SNR+CI',       freePace: false, symSnr: true,  costImp: true,  CONST_P: 0.000172 },
  { name: '111_full_67f140c', freePace: true,  symSnr: true,  costImp: true,  CONST_P: 0.000168 },
];

const structural = [
  { name: 'ALPHA_0.96', ALPHA: 0.96 },
  { name: 'ALPHA_0.94', ALPHA: 0.94 },
  { name: 'ALPHA_0.92', ALPHA: 0.92 },
  { name: 'ALPHA_0.90', ALPHA: 0.90 },
  { name: 'ALPHA_0.85', ALPHA: 0.85 },
  { name: 'ALPHA_0.80', ALPHA: 0.80 },
  { name: 'ALPHA_0.75', ALPHA: 0.75 },
  { name: 'WCAP_0.30', W_CAP: 0.30 },
  { name: 'WCAP_0.25', W_CAP: 0.25 },
  { name: 'WCAP_0.20', W_CAP: 0.20 },
  { name: 'DCAP_0.08', D_CAP: 0.08 },
  { name: 'DCAP_0.06', D_CAP: 0.06 },
  { name: 'DCAP_0.05', D_CAP: 0.05 },
  { name: 'DCAP_0.04', D_CAP: 0.04 },
  { name: 'P180_lowMove', CONST_P: 0.000180 },
  { name: 'P185_lowMove', CONST_P: 0.000185 },
];

const abRes = ablation.map(evalConfig);
const stRes = structural.map(evalConfig);
console.log(JSON.stringify({ recSec, totalSec: ((Date.now() - t0) / 1000).toFixed(1), ablation: abRes, structural: stRes }, null, 2));
