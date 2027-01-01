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
    if (fits(w)) high = price;
    else low = price;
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
          tideDrift: Float64Array.from(cap.tide.drift),
          ownDrift: Float64Array.from(cap.own.drift),
          ownNext: Float64Array.from(cap.own.nextDrift),
          currDrift: Float64Array.from(cap.currents.drift),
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
    WHOLE = 165,
    HORIZON = 11.0,
    FACTOR = 0.72,
    IMPACT = 100,
    AIM = 0.092,
    PER_HOUR = 0.098,
    EARLY_RATE = 0.12,
    ADVANCE = 2.0,
    REPAY = 300,
    STEP = 0.45,
    VAR_MULT = 1.32,
    CONT_W = 0.30,
    UNWIND_W = 0.25,
    W_ENS = 0.35,
    P_VOL = -0.4,
    CONST_P = 0.0, // if > 0, use pure Lagrange shadow price CONST_P * exp(PACE_K * (pace/AIM - 1))
    PACE_K = 1.5,
    HIST = 100,
    UNCAPPED = false,
    BACK_BOOST = 0.0, // extra linear pull when reducing abs(w - book)
    HOLD_ZERO = false,
    SCALE_MKT = 0.0, // scale WHOLE by (mktSd / 0.007)^SCALE_MKT
    JENSEN = 0.5,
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
      if (hours === 0) for (let i = 0; i < N; i++) held[i] = HOLD_ZERO ? 0 : 0.4 * book[i];

      const mktVar = FACTOR * tr.mktP;
      const horizon = max(1, min(hours === 0 ? 0.75 * HORIZON : HORIZON, 504 - hours));
      const mktSd = sqrt(max(1e-10, mktVar));
      const effWhole = SCALE_MKT === 0 ? WHOLE : WHOLE * max(0.5, min(2.0, pow(mktSd / 0.007, SCALE_MKT)));

      for (let i = 0; i < N; i++) {
        const b2 = tr.beta[i] * tr.beta[i];
        const sys = mktVar * b2;
        noise[i] = VAR_MULT * tr.varP[i] + 0.15 * sys;
        const muBlend = (1 - W_ENS) * tr.mu[i] + W_ENS * tr.ens[i];
        const ownV = 0.55 * tr.tideOwn[i] + 0.45 * tr.ownOwn[i];
        const sig = sqrt(max(1e-10, ownV));
        a[i] = muBlend + JENSEN * (noise[i] + sys);
        trade[i] = tr.costs[i] / horizon;

        const change = hours === 0 ? 0 : book[i] - prevBook[i];
        flow[i] = 0.8 * flow[i] + change;
        prevBook[i] = book[i];
        const sc = max(0.01, min(0.1, 0.0002 / sig));
        const ahead = book[i] - 0.9 * held[i] + 2.4 * flow[i];
        const support = max(-1.6, min(1.6, (sign(held[i]) * a[i] / sig - 0.09) / 0.16));
        const unwind = max(0.2, min(2, 1 + 0.58 * support));
        a[i] += trade[i] * (CONT_W * tanh(ahead / (0.75 * sc)) - UNWIND_W * unwind * tanh(held[i] / sc));
        if (BACK_BOOST > 0) {
          const dev = held[i] - book[i];
          if (abs(dev) > 1e-6) a[i] -= BACK_BOOST * trade[i] * sign(dev);
        }
      }

      const pairCov = 0.75 * tr.pairLink * sqrt(noise[2] * noise[5]);
      for (let i = 0; i < N; i++) {
        const row = i * N;
        for (let j = 0; j < N; j++) {
          const spec = i === j ? noise[i] : ((i === 2 && j === 5) || (i === 5 && j === 2) ? pairCov : 0);
          const shared = mktVar * tr.beta[i] * tr.beta[j];
          const imp = i === j ? IMPACT * noise[i] : 0;
          Q[row + j] = effWhole * (spec + shared) + imp;
          a[i] += imp * held[j];
        }
      }

      let limit = 2.0, baseP = 0;
      if (!UNCAPPED) {
        const n = hours + 1;
        const room = EARLY_RATE * hours + 2.0 - spent;
        const credit = ADVANCE * max(0, 1 - (n / REPAY) ** 3);
        const available = PER_HOUR * n + credit - spent;
        limit = min(STEP, max(0, min(available, room + EARLY_RATE)));
        const reserve = max(0, min(room, 2 * available));
        const premium = 1 + 1.3 * exp(-reserve / 0.9);
        const pace = (HIST * AIM + spent) / (HIST + hours);
        const p0 = CONST_P > 0 ? CONST_P : 0.0012 * 1.2 * AIM;
        baseP = p0 * exp(max(-2.5, min(3.5, PACE_K * (pace / AIM - 1)))) * premium;
      }
      for (let i = 0; i < N; i++) {
        const totSd = sqrt(noise[i] + mktVar * tr.beta[i] * tr.beta[i]);
        const vMult = P_VOL === 0 ? 1 : max(0.2, min(5, pow(totSd / 0.0085, P_VOL)));
        priceVec[i] = baseP * vMult;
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
  const firstIdx = markets.map((_, i) => i).slice(0, 16);
  const lastIdx = markets.map((_, i) => i).slice(16);
  const jE = judgePaths(evenIdx.map((i) => markets[i]), evenIdx.map((i) => headBooks[i]), evenIdx.map((i) => candBooks[i]), { maxMove: 0.10 });
  const jO = judgePaths(oddIdx.map((i) => markets[i]), oddIdx.map((i) => headBooks[i]), oddIdx.map((i) => candBooks[i]), { maxMove: 0.10 });
  const jF = judgePaths(firstIdx.map((i) => markets[i]), firstIdx.map((i) => headBooks[i]), firstIdx.map((i) => candBooks[i]), { maxMove: 0.10 });
  const jL = judgePaths(lastIdx.map((i) => markets[i]), lastIdx.map((i) => headBooks[i]), lastIdx.map((i) => candBooks[i]), { maxMove: 0.10 });
  const d1 = j.test.delta, d2 = j.costs.delta_stress;
  return {
    name,
    delta: +d1.toFixed(3),
    se: +j.test.se.toFixed(3),
    t256: +((d1 - 1.0) / (j.test.se / sqrt(8))).toFixed(2),
    grossD: +(2 * d1 - d2).toFixed(3),
    d2x: +d2.toFixed(3),
    move: +j.move.moved.toFixed(4),
    gross: +j.arms.candidate.mean_gross.toFixed(3),
    turnR: +j.costs.turnover_ratio.toFixed(3),
    costR: +(j.arms.candidate.cost_per_path / j.arms.head.cost_per_path).toFixed(3),
    even: +jE.test.delta.toFixed(3),
    odd: +jO.test.delta.toFixed(3),
    f16: +jF.test.delta.toFixed(3),
    l16: +jL.test.delta.toFixed(3),
  };
}

const configs = [
  { name: 'UNCAPPED_E35_F72_I100_H11', UNCAPPED: true },
  { name: 'UNCAPPED_E35_F72_I100_H11_W130', UNCAPPED: true, WHOLE: 130 },
  { name: 'UNCAPPED_E35_F72_I100_H11_W110', UNCAPPED: true, WHOLE: 110 },
  { name: 'LAG_P0004_PK15', CONST_P: 0.0004, PACE_K: 1.5 },
  { name: 'LAG_P0006_PK15', CONST_P: 0.0006, PACE_K: 1.5 },
  { name: 'LAG_P0008_PK15', CONST_P: 0.0008, PACE_K: 1.5 },
  { name: 'LAG_P0006_PK15_W140', CONST_P: 0.0006, PACE_K: 1.5, WHOLE: 140 },
  { name: 'LAG_P0006_PK15_W130', CONST_P: 0.0006, PACE_K: 1.5, WHOLE: 130 },
  { name: 'LAG_P0006_PK15_PV0', CONST_P: 0.0006, PACE_K: 1.5, P_VOL: 0 },
  { name: 'LAG_P0006_PK15_PV-08', CONST_P: 0.0006, PACE_K: 1.5, P_VOL: -0.8 },
  { name: 'LAG_P0006_PK15_SM+05', CONST_P: 0.0006, PACE_K: 1.5, SCALE_MKT: 0.5 },
  { name: 'LAG_P0006_PK15_SM-05', CONST_P: 0.0006, PACE_K: 1.5, SCALE_MKT: -0.5 },
  { name: 'LAG_P0006_PK15_BB20', CONST_P: 0.0006, PACE_K: 1.5, BACK_BOOST: 0.20 },
  { name: 'LAG_P0006_PK15_J0', CONST_P: 0.0006, PACE_K: 1.5, JENSEN: 0.0 },
  { name: 'LAG_P0006_PK15_HZ', CONST_P: 0.0006, PACE_K: 1.5, HOLD_ZERO: true },
  { name: 'LAG_P0005_PK08_ADV4', CONST_P: 0.0005, PACE_K: 0.8, ADVANCE: 4.0, EARLY_RATE: 0.14, PER_HOUR: 0.105 },
];

const results = configs.map(evalConfig);
results.sort((a, b) => b.delta - a.delta);
console.log(JSON.stringify({ recSec, totalSec: ((Date.now() - t0) / 1000).toFixed(1), results }, null, 2));
