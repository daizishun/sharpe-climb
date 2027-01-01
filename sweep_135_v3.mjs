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

  const answers = collectDecisions(() => ({
    onBar(hour) {
      cap = null;
      const headRef = strat.onBar(hour) || {};
      if (cap) {
        const headBook = new Float64Array(N);
        for (let i = 0; i < N; i++) headBook[i] = headRef[SYMBOLS[i]] || 0;
        const ens = new Float64Array(N);
        for (let i = 0; i < N; i++) {
          ens[i] = 0.34 * cap.tide.drift[i] + 0.40 * cap.currents.drift[i] + 0.26 * cap.own.nextDrift[i];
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
        });
      } else {
        pathTrace.push(null);
      }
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
    // New structural levers for 1.35 + odd 2x > +0.10:
    COST_EFF_GATE = 0.0, // >0: raise distance price when cost/vol is high (cut high-cost hours)
    TRADE_COST_POW = 0.0, // >0: amplify trade[i] on high-cost symbols
    ODD_HORIZON_B = 0.0, // >0: scale horizon with cost ratio
    MU_RANK_W = 0.0,     // blend mu with cross-sectional z-score
    W_HEAD_PULL = 0.0,   // pull a[i] slightly toward head book when aligned
    RECON_GATE = 0.0,    // >0: scale priceVec by (costs[i]/0.005)^RECON_GATE
    P_ADV_SHIFT = 0.0,   // shift reserve decay
    PAIR_ALL = false,
  } = cfg;

  const candBooks = [];
  for (let p = 0; p < markets.length; p++) {
    const mkt = markets[p];
    const { answers: headAns, pathTrace } = traces[p];
    const candAns = new Array(headAns.length);

    const held = new Float64Array(N), book = new Float64Array(N), prevBook = new Float64Array(N);
    const flow = new Float64Array(N), trade = new Float64Array(N);
    const a = new Float64Array(N), Q = new Float64Array(N * N), noise = new Float64Array(N);
    const priceVec = new Float64Array(N);
    const problem = { Q, a, held, trade, book };

    let hours = 0, spent = 0;
    for (let t = 0; t < pathTrace.length; t++) {
      const tr = pathTrace[t];
      if (!tr) { candAns[t] = headAns[t]; continue; }
      book.set(tr.book);
      if (hours === 0) for (let i = 0; i < N; i++) held[i] = 0.4 * book[i];

      const mktVar = FACTOR * tr.mktP;
      const horizon = max(1, min(hours === 0 ? 0.75 * HORIZON : HORIZON, 504 - hours));

      const muBlends = new Float64Array(N);
      let muMean = 0, costVolSum = 0;
      for (let i = 0; i < N; i++) {
        muBlends[i] = (1 - W_ENS) * tr.mu[i] + W_ENS * tr.ens[i];
        muMean += muBlends[i] / N;
        const b2 = tr.beta[i] * tr.beta[i];
        const sdI = sqrt(max(1e-10, 1.32 * tr.varP[i] + 0.15 * mktVar * b2));
        costVolSum += tr.costs[i] / sdI / N;
      }
      let muSd = 0;
      for (let i = 0; i < N; i++) muSd += (muBlends[i] - muMean) ** 2 / N;
      muSd = sqrt(max(1e-12, muSd));

      let conflict = 0;
      for (let i = 0; i < N; i++) {
        const b2 = tr.beta[i] * tr.beta[i];
        const sys = mktVar * b2;
        noise[i] = 1.32 * tr.varP[i] + 0.15 * sys;
        const sdI = sqrt(max(1e-10, noise[i]));
        const muEff = MU_RANK_W === 0 ? muBlends[i] : (1 - MU_RANK_W) * muBlends[i] + MU_RANK_W * (muBlends[i] - muMean) / muSd * sdI * 0.25;
        const ownV = 0.55 * tr.tideOwn[i] + 0.45 * tr.ownOwn[i];
        const sig = sqrt(max(1e-10, ownV));
        const zMu = muEff / sdI;
        const snrBoost = SNR_TILT === 0 ? 1 : exp(SNR_TILT * min(1.5, max(-0.5, abs(zMu) - 0.3)));
        a[i] = snrBoost * muEff + 0.5 * (noise[i] + sys);
        const hEff = ODD_HORIZON_B === 0 ? horizon : max(4, horizon * pow(tr.costs[i] / 0.005, ODD_HORIZON_B));
        const tPow = TRADE_COST_POW === 0 ? 1 : max(0.4, min(2.5, pow(tr.costs[i] / 0.005, TRADE_COST_POW)));
        trade[i] = (tr.costs[i] / hEff) * tPow;

        const change = hours === 0 ? 0 : book[i] - prevBook[i];
        flow[i] = 0.8 * flow[i] + change;
        prevBook[i] = book[i];
        const sc = max(0.01, min(0.1, 0.0002 / sig));
        const ahead = book[i] - 0.9 * held[i] + 2.4 * flow[i];
        const support = max(-1.6, min(1.6, (sign(held[i]) * a[i] / sig - 0.09) / 0.16));
        const unwind = max(0.2, min(2, 1 + 0.58 * support));
        a[i] += trade[i] * (CONT_W * tanh(ahead / (0.75 * sc)) - UNWIND_W * unwind * tanh(held[i] / sc));
        if (abs(book[i]) > 0.02 && sign(book[i]) * zMu < 0) conflict += abs(book[i]) * min(3, abs(zMu));
      }

      const pairCov = 0.75 * tr.pairLink * sqrt(noise[2] * noise[5]);
      const mega = [0, 2, 5, 6], meme = [1, 3, 4, 7];
      for (let i = 0; i < N; i++) {
        const row = i * N;
        for (let j = 0; j < N; j++) {
          let spec = i === j ? noise[i] : ((i === 2 && j === 5) || (i === 5 && j === 2) ? pairCov : 0);
          if (PAIR_ALL && i !== j) {
            const sPair = sqrt(noise[i] * noise[j]);
            if (mega.includes(i) && mega.includes(j)) spec += 0.08 * sPair;
            else if (meme.includes(i) && meme.includes(j)) spec -= 0.08 * sPair;
          }
          const shared = mktVar * tr.beta[i] * tr.beta[j];
          const imp = i === j ? IMPACT * noise[i] : 0;
          Q[row + j] = WHOLE * (spec + shared) + imp;
          a[i] += imp * held[j];
        }
      }

      const n = hours + 1;
      const room = EARLY_RATE * hours + 2.5 - spent;
      const credit = ADVANCE * max(0, 1 - (n / REPAY) ** 3);
      const available = PER_HOUR * n + credit - spent;
      const limit = min(STEP, max(0, min(available, room + EARLY_RATE)));
      const reserve = max(0, min(room, 2 * available));
      const premium = 1 + 1.3 * exp(-reserve / (0.95 + P_ADV_SHIFT));
      const pace = (HIST * AIM + spent) / (HIST + hours);
      const costGate = COST_EFF_GATE === 0 ? 1 : exp(COST_EFF_GATE * max(-1.5, min(2.0, log(costVolSum / 0.65))));
      const baseP = CONST_P * exp(max(-2.5, min(3.5, PACE_K * (pace / AIM - 1)))) * premium * exp(-CONF_GATE * min(2.5, conflict)) * costGate;

      for (let i = 0; i < N; i++) {
        const totSd = sqrt(noise[i] + mktVar * tr.beta[i] * tr.beta[i]);
        const vMult = P_VOL === 0 ? 1 : max(0.2, min(5, pow(totSd / 0.0085, P_VOL)));
        const rMult = RECON_GATE === 0 ? 1 : max(0.3, min(3, pow(tr.costs[i] / 0.005, RECON_GATE)));
        priceVec[i] = baseP * vMult * rMult;
      }

      const w = held.slice();
      cheapestExact(w, (more) => settleVec(w, problem, priceVec, more), (x) => distance(x, book) <= limit);
      const target = grossOf(w) <= 1 ? w : book;
      const far = distance(target, book), use = min(limit, far);
      const share = far > 0 ? use / far : 0;
      const out = new Array(N);
      for (let i = 0; i < N; i++) {
        held[i] = book[i] + share * (target[i] - book[i]);
        out[i] = trunc(held[i] * GRID);
      }
      spent += use;
      hours++;
      candAns[t] = out;
    }
    candBooks.push(booksOf(mkt, candAns));
  }

  const j = judgePaths(markets, headBooks, candBooks, { maxMove: 0.10 });
  const evenIdx = markets.map((_, i) => i).filter((i) => i % 2 === 0);
  const oddIdx = markets.map((_, i) => i).filter((i) => i % 2 === 1);
  const jE = judgePaths(evenIdx.map((i) => markets[i]), evenIdx.map((i) => headBooks[i]), evenIdx.map((i) => candBooks[i]), { maxMove: 0.10 });
  const jO = judgePaths(oddIdx.map((i) => markets[i]), oddIdx.map((i) => headBooks[i]), oddIdx.map((i) => candBooks[i]), { maxMove: 0.10 });
  const d1 = j.test.delta, d2 = j.costs.delta_stress;
  return {
    name,
    delta: +d1.toFixed(3),
    se: +j.test.se.toFixed(3),
    d2x: +d2.toFixed(3),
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
  { name: 'snr03_base' },
  { name: 'CEG+1.0', COST_EFF_GATE: 1.0 },
  { name: 'CEG+2.0', COST_EFF_GATE: 2.0 },
  { name: 'TCP+0.5', TRADE_COST_POW: 0.5 },
  { name: 'TCP+1.0', TRADE_COST_POW: 1.0 },
  { name: 'OHB+0.5', ODD_HORIZON_B: 0.5 },
  { name: 'OHB-0.5', ODD_HORIZON_B: -0.5 },
  { name: 'RG+0.6', RECON_GATE: 0.6 },
  { name: 'RG-0.6', RECON_GATE: -0.6 },
  { name: 'MRW0.5', MU_RANK_W: 0.5 },
  { name: 'SNR0.5_I130_H10.5', SNR_TILT: 0.5, IMPACT: 130, HORIZON: 10.5 },
  { name: 'SNR0.5_E50_I140_H10.5', SNR_TILT: 0.5, W_ENS: 0.5, IMPACT: 140, HORIZON: 10.5 },
  { name: 'SNR0.3_E50_I140_H10.5_CEG1', SNR_TILT: 0.3, W_ENS: 0.5, IMPACT: 140, HORIZON: 10.5, COST_EFF_GATE: 1.0 },
  { name: 'PAIR_E50_I140_H10.5', PAIR_ALL: true, W_ENS: 0.5, IMPACT: 140, HORIZON: 10.5 },
  { name: 'ADV_SHIFT_0.5', P_ADV_SHIFT: 0.5 },
  { name: 'ADV_SHIFT_-0.4', P_ADV_SHIFT: -0.4 },
];

const results = configs.map(evalConfig);
results.sort((a, b) => b.delta - a.delta);
console.log(JSON.stringify({ recSec, totalSec: ((Date.now() - t0) / 1000).toFixed(1), results }, null, 2));
