import path from 'node:path';
import { readSamples } from './tools/backtest.mjs';
import { booksOf, collectDecisions, judgePaths } from './tools/engine.mjs';
import { createStrategy } from './strategy/index.js';
import { createTide } from './strategy/tide.js';
import { createOwnDrifts } from './strategy/own-drift.js';
import { createCurrents } from './strategy/currents.js';
import { createFeatState } from './strategy/feat-state.js';
import { cheapest, distance, grossOf, settle } from './strategy/descent.js';
import { FEE_BPS, REFERENCE_TRADE_USDC, SLIPPAGE_BPS, SYMBOLS } from './strategy/universe.js';

const { exp, log, max, min, sign, sqrt, tanh, trunc } = Math;
const N = SYMBOLS.length;
const GRID = 1e6;
const root = import.meta.dirname;
const markets = readSamples(path.join(root, 'data/samples'));

function estimateCost(symbol, bar) {
  const fee = FEE_BPS[symbol] ?? 4;
  let impact = 0;
  for (const depth of bar.c_depth) {
    if (depth > 0) impact += REFERENCE_TRADE_USDC / depth;
  }
  return (fee + SLIPPAGE_BPS) / 10000 + impact;
}

// 1. Pre-record head decisions and upstream readings for all 32 markets
const t0 = Date.now();
const headBooks = [];
const traces = [];

for (let p = 0; p < markets.length; p++) {
  const mkt = markets[p];
  const strat = createStrategy();
  const tide = createTide();
  const readOwn = createOwnDrifts();
  const currents = createCurrents();
  const feat = createFeatState();
  const barsArr = new Array(N);
  const pathTrace = [];

  const answers = collectDecisions(() => ({
    onBar(hour) {
      const headRef = strat.onBar(hour) || {};
      const costs = new Float64Array(N);
      for (let i = 0; i < N; i++) {
        barsArr[i] = hour.bars[SYMBOLS[i]];
        costs[i] = estimateCost(SYMBOLS[i], barsArr[i]);
      }
      tide.observe(barsArr);
      const own = readOwn(hour);
      currents.observe(barsArr);
      const pred = feat.step(hour, tide, own, currents);
      if (own) {
        const book = new Float64Array(N);
        for (let i = 0; i < N; i++) book[i] = headRef[SYMBOLS[i]] || 0;
        pathTrace.push({
          book,
          costs,
          mu: Float64Array.from(pred.mu),
          varP: Float64Array.from(pred.varP),
          mktP: pred.mktP,
          beta: Float64Array.from(pred.beta),
          pairLink: pred.pairLink,
          tideOwn: Float64Array.from(tide.own),
          tideMkt: tide.market,
          tideBeta: Float64Array.from(tide.betas),
          ownOwn: Float64Array.from(own.own),
          ownMkt: own.market,
          ownBeta: Float64Array.from(own.beta),
        });
      } else {
        pathTrace.push(null);
      }
      return headRef;
    },
  }), mkt);

  headBooks.push(booksOf(mkt, answers));
  traces.push({ answers, pathTrace });
}
const recSec = ((Date.now() - t0) / 1000).toFixed(1);

// 2. Evaluate a candidate pred-step config on all 32 markets
function evalConfig(cfg) {
  const {
    name,
    WHOLE = 140,
    TRACKING = 80,
    HORIZON = 12,
    FACTOR = 0.92,
    IMPACT = 60,
    HEDGE = 0.12,
    RATE = 0.0012,
    AIM = 0.088,
    PER_HOUR = 0.098,
    EARLY_RATE = 0.11,
    ADVANCE = 1.2,
    REPAY = 240,
    STEP = 0.25,
    VAR_MULT = 1.32,
    CONT_W = 0.15,
    UNWIND_W = 0.15,
    INIT_HELD = 0.5,
    MU_SCALE = 1.0,
    PAIR_W = 0.75,
  } = cfg;

  const candBooks = [];
  for (let p = 0; p < markets.length; p++) {
    const mkt = markets[p];
    const { answers: headAns, pathTrace } = traces[p];
    const candAns = new Array(pathTrace.length);

    const held = new Float64Array(N);
    const book = new Float64Array(N);
    const prevBook = new Float64Array(N);
    const flow = new Float64Array(N);
    const trade = new Float64Array(N);
    const a = new Float64Array(N);
    const Q = new Float64Array(N * N);
    const noise = new Float64Array(N);
    const problem = { Q, a, held, trade, book };

    let hours = 0, spent = 0;
    for (let t = 0; t < pathTrace.length; t++) {
      const tr = pathTrace[t];
      if (!tr) {
        candAns[t] = headAns[t];
        continue;
      }
      book.set(tr.book);
      if (hours === 0) {
        for (let i = 0; i < N; i++) held[i] = INIT_HELD * book[i];
      }

      const mktVar = FACTOR * tr.mktP;
      const horizon = max(1, min(hours === 0 ? 0.8 * HORIZON : HORIZON, 504 - hours));

      for (let i = 0; i < N; i++) {
        const b2 = tr.beta[i] * tr.beta[i];
        const sys = mktVar * b2;
        noise[i] = VAR_MULT * tr.varP[i] + 0.15 * sys;
        const arith = MU_SCALE * tr.mu[i] + 0.5 * (noise[i] + sys);
        const ownV = 0.5 * (tr.tideOwn[i] + tr.ownOwn[i]);
        const sig = sqrt(max(1e-10, noise[i]));

        // trade cost
        trade[i] = tr.costs[i] / horizon;

        // continuation
        const change = hours === 0 ? 0 : book[i] - prevBook[i];
        flow[i] = 0.8 * flow[i] + change;
        prevBook[i] = book[i];
        const sc = max(0.01, min(0.1, 0.0002 / sqrt(max(1e-10, ownV))));
        const ahead = book[i] - 0.9 * held[i] + 2.2 * flow[i];
        const cont = CONT_W * tanh(ahead / (0.75 * sc)) - UNWIND_W * tanh(held[i] / sc);

        a[i] = arith + trade[i] * cont;
      }

      const pairCov = PAIR_W * tr.pairLink * sqrt(noise[2] * noise[5]);
      for (let i = 0; i < N; i++) {
        const row = i * N;
        for (let j = 0; j < N; j++) {
          const spec = i === j ? noise[i] : ((i === 2 && j === 5) || (i === 5 && j === 2) ? pairCov : 0);
          const shared = mktVar * tr.beta[i] * tr.beta[j];
          const pull = TRACKING * ((i === j ? noise[i] : 0) + HEDGE * shared);
          const imp = i === j ? IMPACT * noise[i] : 0;
          Q[row + j] = WHOLE * (spec + shared) + pull + imp;
          a[i] += pull * book[j] + imp * held[j];
        }
      }

      const n = hours + 1;
      const room = EARLY_RATE * hours + 1.5 - spent;
      const credit = ADVANCE * max(0, 1 - (n / REPAY) ** 3);
      const available = PER_HOUR * n + credit - spent;
      const limit = min(STEP, max(0, min(available, room + EARLY_RATE)));
      const reserve = max(0, min(room, 2 * available));
      const premium = 1 + 1.3 * exp(-reserve / 0.8);
      const pace = (60 * AIM + spent) / (60 + hours);
      const price = RATE * AIM * exp(max(-2, min(3, 1.5 * (pace / AIM - 1)))) * premium;

      const w = held.slice();
      cheapest(w, (more) => settle(w, problem, price + more), (x) => distance(x, book) <= limit);
      const target = grossOf(w) <= 1 ? w : book;
      const far = distance(target, book), use = min(limit, far);
      const share = far > 0 ? use / far : 0;
      const out = {};
      for (let i = 0; i < N; i++) {
        held[i] = book[i] + share * (target[i] - book[i]);
        const v = trunc(held[i] * GRID);
        if (v) out[SYMBOLS[i]] = v / GRID;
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

  return {
    name,
    delta: +j.test.delta.toFixed(3),
    se: +j.test.se.toFixed(3),
    t: +j.test.t.toFixed(2),
    move: +j.move.moved.toFixed(4),
    gross: +j.arms.candidate.mean_gross.toFixed(3),
    turnR: +j.costs.turnover_ratio.toFixed(3),
    d2x: +j.costs.delta_stress.toFixed(3),
    even: +jE.test.delta.toFixed(3),
    odd: +jO.test.delta.toFixed(3),
  };
}

const configs = [
  { name: 'base_W140_T80_H12', WHOLE: 140, TRACKING: 80, HORIZON: 12 },
  { name: 'W150_T60_H12', WHOLE: 150, TRACKING: 60, HORIZON: 12 },
  { name: 'W150_T40_H12', WHOLE: 150, TRACKING: 40, HORIZON: 12 },
  { name: 'W165_T50_H10', WHOLE: 165, TRACKING: 50, HORIZON: 10 },
  { name: 'W180_T40_H10', WHOLE: 180, TRACKING: 40, HORIZON: 10 },
  { name: 'W165_T50_H14', WHOLE: 165, TRACKING: 50, HORIZON: 14 },
  { name: 'W150_T60_H12_noCont', WHOLE: 150, TRACKING: 60, HORIZON: 12, CONT_W: 0, UNWIND_W: 0 },
  { name: 'W165_T50_H10_I30', WHOLE: 165, TRACKING: 50, HORIZON: 10, IMPACT: 30 },
  { name: 'W165_T50_H10_I100', WHOLE: 165, TRACKING: 50, HORIZON: 10, IMPACT: 100 },
  { name: 'W165_T50_H10_V155', WHOLE: 165, TRACKING: 50, HORIZON: 10, VAR_MULT: 1.55 },
  { name: 'W140_T30_H10_R06', WHOLE: 140, TRACKING: 30, HORIZON: 10, RATE: 0.0006 },
  { name: 'W160_T30_H9_R08', WHOLE: 160, TRACKING: 30, HORIZON: 9, RATE: 0.0008 },
];

const results = configs.map(evalConfig);
console.log(JSON.stringify({ recSec, totalSec: ((Date.now() - t0) / 1000).toFixed(1), results }, null, 2));
