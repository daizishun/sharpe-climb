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
  const emaR24 = new Float64Array(N), emaDep12 = new Float64Array(N), emaDepOC12 = new Float64Array(N);
  const emaRng6 = new Float64Array(N), emaRng48 = new Float64Array(N);
  let barIdx = 0;

  const answers = collectDecisions(() => ({
    onBar(hour) {
      cap = null;
      const headRef = strat.onBar(hour) || {};
      const bars = SYMBOLS.map((s) => hour.bars[s]);
      const lcArr = new Float64Array(N);
      for (let i = 0; i < N; i++) {
        const b = bars[i];
        const lc = log(b.c); lcArr[i] = lc;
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

      if (cap && cap.pred._diag) {
        const d = cap.pred._diag;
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
          lc: lcArr,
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
          stress: d.stress,
          fmEma: d.fmEma,
          gMag: d.gMag,
          phaseTrend: d.phaseTrend,
          pAmp: Float64Array.from(d.pAmp),
          pDep: Float64Array.from(d.pDep),
          pHid: Float64Array.from(d.pHid),
          pVol: Float64Array.from(d.pVol),
          slow120: Float64Array.from(d.slow120),
          slow300: Float64Array.from(d.slow300),
          clv18: Float64Array.from(d.clv18),
          clv48: Float64Array.from(d.clv48),
          baseSd: Float64Array.from(d.baseSd),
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

// Part 1: 12h forward return IC of upstream signals on even vs odd paths
function computeICs() {
  const sigNames = ['mu', 'ens', 'pDep', 'pHid', 'pVol', 'slow120', 'slow300', 'fmEma', 'clv18', 'clv48', 'm24', 'dep12', 'rngRat'];
  const stats = {};
  for (const s of sigNames) stats[s] = { E: [0, 0, 0, 0], O: [0, 0, 0, 0] }; // sx, sy, sxx, sxy, syy -> simplified: use sum(x*y)/sqrt(sum(x^2)*sum(y^2))
  for (let p = 0; p < markets.length; p++) {
    const half = p % 2 === 0 ? 'E' : 'O';
    const pt = traces[p].pathTrace;
    for (let t = 0; t < pt.length - 12; t++) {
      const tr = pt[t], tr12 = pt[t + 12];
      if (!tr || !tr12) continue;
      for (let i = 0; i < N; i++) {
        const y = (tr12.lc[i] - tr.lc[i]) / max(1e-5, tr.baseSd[i]);
        const vals = {
          mu: tr.mu[i] / max(1e-5, tr.baseSd[i]),
          ens: tr.ens[i] / max(1e-5, tr.baseSd[i]),
          pDep: tr.pDep[i],
          pHid: tr.pHid[i],
          pVol: tr.pVol[i],
          slow120: tr.slow120[i],
          slow300: tr.slow300[i],
          fmEma: tr.fmEma * tr.beta[i],
          clv18: tr.clv18[i],
          clv48: tr.clv48[i],
          m24: tr.m24 * tr.beta[i] / max(1e-5, sqrt(tr.mktP)),
          dep12: tr.dep12[i],
          rngRat: tr.rngRat[i],
        };
        for (const s of sigNames) {
          const x = vals[s];
          const st = stats[s][half];
          st[0] += x * y; st[1] += x * x; st[2] += y * y; st[3] += 1;
        }
      }
    }
  }
  const out = {};
  for (const s of sigNames) {
    const e = stats[s].E, o = stats[s].O;
    out[s] = {
      even12h: +(e[0] / sqrt(max(1e-12, e[1] * e[2]))).toFixed(4),
      odd12h: +(o[0] / sqrt(max(1e-12, o[1] * o[2]))).toFixed(4),
    };
  }
  return out;
}

// Part 2: Evaluate upstream-informed structural candidates on top of 87b97d4
function evalConfig(cfg) {
  const {
    name,
    WHOLE = 170, HORIZON = 11.0, FACTOR = 0.72, IMPACT = 120, COST_IMP = 0.5,
    CONT_W = 0.30, UNWIND_W = 0.25, W_ENS = 0.48, P_VOL = -0.40, P_BETA = -0.50,
    CONST_P = 0.000172, CONF_GATE = 1.5, SNR_TILT = 0.20, RES_GATE = 1.2, SYM_SNR_P = 0.6,
    AIM = 0.094, PER_HOUR = 0.112, EARLY_RATE = 0.132, PATH_VOL_NORM = 0.50,
    ADVANCE = 8.0, REPAY = 300, STEP = 0.80, PACE_K = 0.5, HIST = 80,
    W_MKT24 = 0.04, W_DEP12 = 0.03, W_DEPOC = 0.025, W_RNG = 0.025, JENSEN_K = 0.60,
    FLOW_DECAY = 0.80,
    // New upstream structural levers (all zero-new-feature from feat-state / obs-filter):
    W_FM = 0.0,         // IRLS factor momentum fmEma * beta[i]
    W_SLOW = 0.0,       // obs.slow120 + obs.slow300 long-horizon drift
    W_PHID = 0.0,       // obs.pHid + obs.pDep persistent hidden state
    W_PVOL = 0.0,       // obs.pVol leverage drift
    W_CLV = 0.0,        // o.Clv48 close location momentum
    AMP_GATE_P = 0.0,   // >0: lower priceVec[i] when obs.pAmp[i] is high (stronger path predictability)
    GMAG_GATE_P = 0.0,  // >0: lower baseP when gMag is high
    STRESS_P = 0.0,     // >0: raise baseP during stress=1 (protect against stress churn)
    STRESS_W = 0.0,     // >0: raise WHOLE during stress=1
    PHASE_GATE_P = 0.0, // >0: lower baseP when phaseTrend is high
    BETA_VAR_S = 0.0,   // scale mktVar by (1 + BETA_VAR_S * stress)
  } = cfg;

  const candBooks = [];
  for (let p = 0; p < markets.length; p++) {
    const mkt = markets[p];
    const { answers: headAns, pathTrace } = traces[p];
    const candAns = new Array(headAns.length);

    const pHeld = new Float64Array(N), pBook = new Float64Array(N), pPrevBook = new Float64Array(N);
    const pFlow = new Float64Array(N), pTrade = new Float64Array(N), zArr = new Float64Array(N);
    const pA = new Float64Array(N), pQ = new Float64Array(N * N), pNoise = new Float64Array(N), pPriceVec = new Float64Array(N);
    const pProblem = { Q: pQ, a: pA, held: pHeld, trade: pTrade, book: pBook };

    let hours = 0, spent = 0, emaMktSd = 0.0085;
    for (let t = 0; t < pathTrace.length; t++) {
      const tr = pathTrace[t];
      if (!tr) { candAns[t] = headAns[t]; continue; }
      pBook.set(tr.book);
      if (hours === 0) for (let i = 0; i < N; i++) pHeld[i] = 0.4 * pBook[i];

      const mktSd = sqrt(max(1e-10, 0.72 * tr.mktP));
      emaMktSd = hours === 0 ? mktSd : 0.985 * emaMktSd + 0.015 * mktSd;
      const m24Sig = tanh(tr.m24 / (0.25 * mktSd));
      const fmSig = tanh(tr.fmEma * 0.6);
      const mktVar = FACTOR * tr.mktP * (1 + BETA_VAR_S * tr.stress);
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
        if (W_FM !== 0) muBlend += W_FM * fmSig * tr.beta[i] * sdI;
        if (W_SLOW !== 0) muBlend += W_SLOW * (0.5 * tr.slow120[i] + 0.5 * tr.slow300[i]) * tr.baseSd[i];
        if (W_PHID !== 0) muBlend += W_PHID * (tr.pHid[i] + tr.pDep[i]) * tr.baseSd[i];
        if (W_PVOL !== 0) muBlend += W_PVOL * tr.pVol[i] * tr.baseSd[i];
        if (W_CLV !== 0) muBlend += W_CLV * tr.clv48[i] * sdI;
        if (m24Sig * d12Sig > 0) resonance += abs(m24Sig * d12Sig) / N;

        const ownV = 0.55 * tr.tideOwn[i] + 0.45 * tr.ownOwn[i], sig = sqrt(max(1e-10, ownV));
        const zMu = muBlend / sdI;
        zArr[i] = abs(zMu);
        const snrBoost = exp(SNR_TILT * min(1.5, max(-0.5, zArr[i] - 0.3)));
        pA[i] = snrBoost * muBlend + JENSEN_K * (pNoise[i] + sys);
        pTrade[i] = tr.costs[i] / horizon;

        const change = hours === 0 ? 0 : pBook[i] - pPrevBook[i];
        pFlow[i] = FLOW_DECAY * pFlow[i] + change; pPrevBook[i] = pBook[i];
        const sc = max(0.01, min(0.1, 0.0002 / sig));
        const ahead = pBook[i] - 0.9 * pHeld[i] + 2.4 * pFlow[i];
        const support = max(-1.6, min(1.6, (sign(pHeld[i]) * pA[i] / sig - 0.09) / 0.16));
        const unwind = max(0.2, min(2, 1 + 0.58 * support));
        pA[i] += pTrade[i] * (CONT_W * tanh(ahead / (0.75 * sc)) - UNWIND_W * unwind * tanh(pHeld[i] / sc));
        if (abs(pBook[i]) > 0.02 && sign(pBook[i]) * zMu < 0) conflict += abs(pBook[i]) * min(3, zArr[i]);
      }

      const wEff = WHOLE * (1 + STRESS_W * tr.stress);
      const pairCov = 0.75 * tr.pairLink * sqrt(pNoise[2] * pNoise[5]);
      for (let i = 0; i < N; i++) {
        const row = i * N;
        for (let j = 0; j < N; j++) {
          const spec = i === j ? pNoise[i] : ((i === 2 && j === 5) || (i === 5 && j === 2) ? pairCov : 0);
          const shared = mktVar * tr.beta[i] * tr.beta[j];
          const impM = COST_IMP === 0 ? 1 : max(0.3, min(3, pow(tr.costs[i] / 0.005, COST_IMP)));
          const imp = i === j ? IMPACT * impM * pNoise[i] : 0;
          pQ[row + j] = wEff * (spec + shared) + imp;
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
      const gmGate = GMAG_GATE_P === 0 ? 1 : exp(-GMAG_GATE_P * tr.gMag);
      const stGate = STRESS_P === 0 ? 1 : exp(STRESS_P * tr.stress);
      const phGate = PHASE_GATE_P === 0 ? 1 : exp(-PHASE_GATE_P * tr.phaseTrend);
      const baseP = CONST_P * exp(max(-2.5, min(3.5, PACE_K * (pace / AIM - 1)))) * premium * exp(-CONF_GATE * min(2.5, conflict)) * rGate * gmGate * stGate * phGate;
      const volRef = PATH_VOL_NORM * emaMktSd + (1 - PATH_VOL_NORM) * 0.0085;
      for (let i = 0; i < N; i++) {
        const totSd = sqrt(pNoise[i] + mktVar * tr.beta[i] * tr.beta[i]);
        let pm = max(0.2, min(5, pow(totSd / volRef, P_VOL)));
        if (SYM_SNR_P !== 0) pm *= exp(-SYM_SNR_P * max(-0.5, min(1.5, zArr[i] - 0.30)));
        if (P_BETA !== 0) pm *= max(0.25, min(4.0, pow(max(0.2, tr.beta[i]), P_BETA)));
        if (AMP_GATE_P !== 0) pm *= exp(-AMP_GATE_P * (tr.pAmp[i] - 0.21) * 10);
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
    odMove: +jO.move.moved.toFixed(4),
    od2x: +jO.costs.delta_stress.toFixed(3),
  };
}

const configs = [
  { name: 'ref_87b97d4' },
  { name: 'W_FM_004', W_FM: 0.04, W_MKT24: 0.02 },
  { name: 'W_FM_006_noM24', W_FM: 0.06, W_MKT24: 0.0 },
  { name: 'W_FM_003_add', W_FM: 0.03 },
  { name: 'W_SLOW_015', W_SLOW: 0.15 },
  { name: 'W_SLOW_030', W_SLOW: 0.30 },
  { name: 'W_PHID_015', W_PHID: 0.15 },
  { name: 'W_PHID_030', W_PHID: 0.30 },
  { name: 'W_PVOL_025', W_PVOL: 0.25 },
  { name: 'W_CLV_004', W_CLV: 0.04 },
  { name: 'W_CLV_-004', W_CLV: -0.04 },
  { name: 'AMP_G_+04', AMP_GATE_P: 0.4 },
  { name: 'AMP_G_+08', AMP_GATE_P: 0.8 },
  { name: 'AMP_G_-04', AMP_GATE_P: -0.4 },
  { name: 'GMAG_G_+03', GMAG_GATE_P: 0.3 },
  { name: 'GMAG_G_-03', GMAG_GATE_P: -0.3 },
  { name: 'STRESS_P_+04', STRESS_P: 0.4 },
  { name: 'STRESS_P_-04', STRESS_P: -0.4 },
  { name: 'STRESS_W_+04', STRESS_W: 0.4 },
  { name: 'STRESS_W_-03', STRESS_W: -0.3 },
  { name: 'PHASE_G_+03', PHASE_GATE_P: 0.3 },
  { name: 'PHASE_G_-03', PHASE_GATE_P: -0.3 },
  { name: 'BETA_VS_+05', BETA_VAR_S: 0.5 },
  { name: 'BETA_VS_-03', BETA_VAR_S: -0.3 },
];

const ics = computeICs();
const results = configs.map(evalConfig);
results.sort((a, b) => b.delta - a.delta);
console.log(JSON.stringify({ recSec, totalSec: ((Date.now() - t0) / 1000).toFixed(1), ics, results }, null, 2));
