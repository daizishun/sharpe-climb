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

  const prevC = new Float64Array(N), prevDep = new Float64Array(N), prevD1 = new Float64Array(N);
  const emaR24 = new Float64Array(N), emaDep12 = new Float64Array(N), emaDepOC12 = new Float64Array(N);
  const emaRng6 = new Float64Array(N), emaRng48 = new Float64Array(N);
  const emaPkV = new Float64Array(N).fill(1e-4);
  const emaIdio12 = new Float64Array(N), emaIdio24 = new Float64Array(N), emaIdio48 = new Float64Array(N);
  const emaAsym12 = new Float64Array(N), emaRetOC12 = new Float64Array(N), emaD1Chg12 = new Float64Array(N);
  const resCov = new Float64Array(N * N);
  const resVar = new Float64Array(N).fill(1e-4);
  let emaDisp = 0.01;
  let barIdx = 0;

  const answers = collectDecisions(() => ({
    onBar(hour) {
      cap = null;
      const headRef = strat.onBar(hour) || {};
      const bars = SYMBOLS.map((s) => hour.bars[s]);
      const rArr = new Float64Array(N);
      let rMkt = 0;
      for (let i = 0; i < N; i++) {
        const b = bars[i];
        const lc = log(b.c);
        rArr[i] = barIdx > 0 ? lc - prevC[i] : 0;
        rMkt += rArr[i] / N;
      }
      let disp = 0;
      for (let i = 0; i < N; i++) disp += (rArr[i] - rMkt) ** 2 / N;
      disp = sqrt(disp);
      if (barIdx > 0) emaDisp = 0.96 * emaDisp + 0.04 * disp;

      const betaNow = cap ? cap.pred.beta : null;
      const resid = new Float64Array(N);
      for (let i = 0; i < N; i++) {
        const b = bars[i];
        const lc = log(b.c), lo = log(b.o), lh = log(b.h), ll = log(b.l);
        const d0 = log(max(1, b.c_depth[0])), do0 = log(max(1, b.o_depth[0]));
        const d1 = b.c_depth.length > 1 ? log(max(1, b.c_depth[1])) - d0 : 0;
        const dc = barIdx > 0 ? d0 - prevDep[i] : 0;
        const d1c = barIdx > 0 ? d1 - prevD1[i] : 0;
        const doc = d0 - do0;
        const roc = lc - lo;
        const rng = log(max(1e-6, b.h / b.l));
        const pkV = (rng * rng) / (4 * Math.LN2);
        const asym = (lh - lo) - (lo - ll);
        const bi = betaNow ? betaNow[i] : 1;
        resid[i] = rArr[i] - bi * rMkt;

        if (barIdx === 0) {
          emaRng6[i] = rng; emaRng48[i] = rng; emaPkV[i] = max(1e-6, pkV);
        } else {
          emaR24[i] = 0.96 * emaR24[i] + 0.04 * rArr[i];
          emaDep12[i] = 0.92 * emaDep12[i] + 0.08 * dc;
          emaDepOC12[i] = 0.92 * emaDepOC12[i] + 0.08 * doc;
          emaRetOC12[i] = 0.92 * emaRetOC12[i] + 0.08 * roc;
          emaD1Chg12[i] = 0.92 * emaD1Chg12[i] + 0.08 * d1c;
          emaRng6[i] = 0.83 * emaRng6[i] + 0.17 * rng;
          emaRng48[i] = 0.98 * emaRng48[i] + 0.02 * rng;
          emaPkV[i] = 0.85 * emaPkV[i] + 0.15 * pkV;
          emaIdio12[i] = 0.92 * emaIdio12[i] + 0.08 * resid[i];
          emaIdio24[i] = 0.96 * emaIdio24[i] + 0.04 * resid[i];
          emaIdio48[i] = 0.98 * emaIdio48[i] + 0.02 * resid[i];
          emaAsym12[i] = 0.92 * emaAsym12[i] + 0.08 * asym;
          resVar[i] = 0.985 * resVar[i] + 0.015 * resid[i] * resid[i];
        }
        prevC[i] = lc; prevDep[i] = d0; prevD1[i] = d1;
      }
      if (barIdx > 0) {
        for (let i = 0; i < N; i++) {
          const row = i * N;
          for (let j = 0; j < N; j++) {
            resCov[row + j] = 0.985 * resCov[row + j] + 0.015 * resid[i] * resid[j];
          }
        }
      }

      if (cap) {
        const headBook = new Float64Array(N), ens = new Float64Array(N);
        const dep12 = new Float64Array(N), depOC12 = new Float64Array(N), rngRat = new Float64Array(N);
        const idio12 = new Float64Array(N), idio24 = new Float64Array(N), idio48 = new Float64Array(N);
        const asym12 = new Float64Array(N), absorb12 = new Float64Array(N), d1Chg12 = new Float64Array(N);
        const rCorr = new Float64Array(N * N);
        let m24 = 0, md12 = 0, mdoc12 = 0, mrng = 0, mi12 = 0, mi24 = 0, mi48 = 0, mas = 0, mab = 0, md1 = 0;
        for (let i = 0; i < N; i++) {
          headBook[i] = headRef[SYMBOLS[i]] || 0;
          ens[i] = 0.34 * cap.tide.drift[i] + 0.40 * cap.currents.drift[i] + 0.26 * cap.own.nextDrift[i];
          m24 += emaR24[i] / N; md12 += emaDep12[i] / N; mdoc12 += emaDepOC12[i] / N;
          dep12[i] = emaDep12[i]; depOC12[i] = emaDepOC12[i];
          rngRat[i] = log(max(1e-6, emaRng6[i]) / max(1e-6, emaRng48[i])); mrng += rngRat[i] / N;
          idio12[i] = emaIdio12[i]; mi12 += idio12[i] / N;
          idio24[i] = emaIdio24[i]; mi24 += idio24[i] / N;
          idio48[i] = emaIdio48[i]; mi48 += idio48[i] / N;
          asym12[i] = emaAsym12[i] / max(1e-4, emaRng48[i]); mas += asym12[i] / N;
          absorb12[i] = emaDepOC12[i] / max(1e-3, emaRng6[i]) - 0.5 * emaRetOC12[i] / max(1e-3, emaRng6[i]); mab += absorb12[i] / N;
          d1Chg12[i] = emaD1Chg12[i]; md1 += d1Chg12[i] / N;
          for (let j = 0; j < N; j++) {
            const denom = sqrt(max(1e-12, resVar[i] * resVar[j]));
            rCorr[i * N + j] = max(-0.85, min(0.85, resCov[i * N + j] / denom));
          }
        }
        for (let i = 0; i < N; i++) {
          dep12[i] -= md12; depOC12[i] -= mdoc12; rngRat[i] -= mrng;
          idio12[i] -= mi12; idio24[i] -= mi24; idio48[i] -= mi48;
          asym12[i] -= mas; absorb12[i] -= mab; d1Chg12[i] -= md1;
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
          pkV: Float64Array.from(emaPkV),
          rCorr, idio12, idio24, idio48, asym12, absorb12, d1Chg12,
          dispRat: disp / max(1e-5, emaDisp),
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
    WHOLE = 175,
    HORIZON = 11.0,
    FACTOR = 0.72,
    IMPACT = 120,
    CONT_W = 0.30,
    UNWIND_W = 0.25,
    W_ENS = 0.48,
    P_VOL = -0.40,
    CONST_P = 0.000195,
    CONF_GATE = 1.5,
    SNR_TILT = 0.20,
    RES_GATE = 1.2,
    AIM = 0.094,
    PER_HOUR = 0.112,
    EARLY_RATE = 0.132,
    ADVANCE = 3.0,
    REPAY = 300,
    STEP = 0.50,
    PACE_K = 1.8,
    HIST = 80,
    W_MKT24 = 0.04,
    W_DEP12 = 0.03,
    W_DEPOC = 0.025,
    W_RNG = 0.025,
    JENSEN_K = 0.60,
    // New structural & orthogonal levers:
    COV_SHRINK = 0.0,   // online EWMA residual correlation matrix in Q
    PK_BLEND = 0.0,     // blend fast Parkinson var into pNoise
    W_IDIO12 = 0.0,
    W_IDIO24 = 0.0,
    W_IDIO48 = 0.0,
    W_ASYM = 0.0,
    W_ABSORB = 0.0,
    W_D1 = 0.0,
    DISP_GATE = 0.0,    // lower baseP when cross-sectional dispersion is high
    COST_IMP = 0.0,     // scale IMPACT by (costs[i]/0.005)^COST_IMP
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
      const m24Sig = tanh(tr.m24 / (0.25 * mktSd));
      let conflict = 0, resonance = 0;

      for (let i = 0; i < N; i++) {
        const b2 = tr.beta[i] * tr.beta[i], sys = mktVar * b2;
        const baseN = 1.32 * tr.varP[i] + 0.15 * sys;
        pNoise[i] = PK_BLEND === 0 ? baseN : (1 - PK_BLEND) * baseN + PK_BLEND * tr.pkV[i];
        const sdI = sqrt(max(1e-10, pNoise[i]));
        let muBlend = (1 - W_ENS) * tr.mu[i] + W_ENS * tr.ens[i];

        const d12Sig = tanh(tr.dep12[i] / 0.04);
        muBlend += (W_MKT24 * m24Sig * tr.beta[i] + W_DEP12 * d12Sig) * sdI;
        muBlend += (W_DEPOC * tanh(tr.depOC12[i] / 0.03) + W_RNG * tanh(tr.rngRat[i] / 0.4)) * sdI;
        if (W_IDIO12 !== 0) muBlend += W_IDIO12 * tanh(tr.idio12[i] / (0.3 * sdI)) * sdI;
        if (W_IDIO24 !== 0) muBlend += W_IDIO24 * tanh(tr.idio24[i] / (0.25 * sdI)) * sdI;
        if (W_IDIO48 !== 0) muBlend += W_IDIO48 * tanh(tr.idio48[i] / (0.2 * sdI)) * sdI;
        if (W_ASYM !== 0) muBlend += W_ASYM * tanh(tr.asym12[i] / 0.3) * sdI;
        if (W_ABSORB !== 0) muBlend += W_ABSORB * tanh(tr.absorb12[i] / 2.0) * sdI;
        if (W_D1 !== 0) muBlend += W_D1 * tanh(tr.d1Chg12[i] / 0.03) * sdI;
        if (m24Sig * d12Sig > 0) resonance += abs(m24Sig * d12Sig) / N;

        const ownV = 0.55 * tr.tideOwn[i] + 0.45 * tr.ownOwn[i], sig = sqrt(max(1e-10, ownV));
        const zMu = muBlend / sdI;
        const snrBoost = SNR_TILT === 0 ? 1 : exp(SNR_TILT * min(1.5, max(-0.5, abs(zMu) - 0.3)));
        pA[i] = snrBoost * muBlend + JENSEN_K * (pNoise[i] + sys);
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
          if (i !== j && COV_SHRINK !== 0 && !((i === 2 && j === 5) || (i === 5 && j === 2))) {
            spec += COV_SHRINK * tr.rCorr[row + j] * sqrt(pNoise[i] * pNoise[j]);
          }
          const shared = mktVar * tr.beta[i] * tr.beta[j];
          const impM = COST_IMP === 0 ? 1 : max(0.4, min(2.5, pow(tr.costs[i] / 0.005, COST_IMP)));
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
      const dGate = DISP_GATE === 0 ? 1 : exp(-DISP_GATE * max(-1, min(1.5, tr.dispRat - 1)));
      const baseP = CONST_P * exp(max(-2.5, min(3.5, PACE_K * (pace / AIM - 1)))) * premium * exp(-CONF_GATE * min(2.5, conflict)) * rGate * dGate;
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
    evMove: +jE.move.moved.toFixed(4),
    ev2x: +jE.costs.delta_stress.toFixed(3),
    odd: +jO.test.delta.toFixed(3),
    od2x: +jO.costs.delta_stress.toFixed(3),
  };
}

const configs = [
  { name: 'ref_8129a12' },
  { name: 'COV_015', COV_SHRINK: 0.15 },
  { name: 'COV_035', COV_SHRINK: 0.35 },
  { name: 'PK_015', PK_BLEND: 0.15 },
  { name: 'PK_030', PK_BLEND: 0.30 },
  { name: 'IDIO12_+0025', W_IDIO12: 0.025 },
  { name: 'IDIO12_-0025', W_IDIO12: -0.025 },
  { name: 'IDIO24_+0025', W_IDIO24: 0.025 },
  { name: 'IDIO48_+0025', W_IDIO48: 0.025 },
  { name: 'ASYM_+0025', W_ASYM: 0.025 },
  { name: 'ASYM_-0025', W_ASYM: -0.025 },
  { name: 'ABSORB_+0025', W_ABSORB: 0.025 },
  { name: 'D1_+0025', W_D1: 0.025 },
  { name: 'DISP_G_+04', DISP_GATE: 0.4 },
  { name: 'DISP_G_-04', DISP_GATE: -0.4 },
  { name: 'COST_IMP_+05', COST_IMP: 0.5 },
];

const results = configs.map(evalConfig);
results.sort((a, b) => b.delta - a.delta);
console.log(JSON.stringify({ recSec, totalSec: ((Date.now() - t0) / 1000).toFixed(1), results }, null, 2));
