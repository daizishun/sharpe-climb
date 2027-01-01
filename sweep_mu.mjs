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

const { exp, max, min, sqrt, trunc } = Math;
const root = import.meta.dirname;
const markets = readSamples(path.join(root, 'data/samples'));
const N = SYMBOLS.length;
const GRID = 1e6;

function estimateCost(symbol, bar) {
  const fee = FEE_BPS[symbol] ?? 4;
  let impact = 0;
  for (const depth of bar.c_depth) {
    if (depth > 0) impact += REFERENCE_TRADE_USDC / depth;
  }
  return (fee + SLIPPAGE_BPS) / 10000 + impact;
}

// 1. Run head + upstream once across all 32 markets and cache inputs.
const t0 = Date.now();
const cached = [];
const headBooks = [];
let firstOwnBar = -1, scoredLen = 0, totalBars = 0;

for (let p = 0; p < markets.length; p++) {
  const mkt = markets[p];
  const strat = createStrategy();
  const tide = createTide();
  const readOwnDrifts = createOwnDrifts();
  const currents = createCurrents();
  const feat = createFeatState();
  const barsArr = new Array(N);
  const steps = [];
  let barIdx = 0;

  const headAns = collectDecisions(() => ({
    onBar(h) {
      const outW = strat.onBar(h) || {};
      const costs = new Float64Array(N);
      for (let i = 0; i < N; i++) {
        barsArr[i] = h.bars[SYMBOLS[i]];
        costs[i] = estimateCost(SYMBOLS[i], barsArr[i]);
      }
      tide.observe(barsArr);
      const oRead = readOwnDrifts(h);
      currents.observe(barsArr);
      const pred = feat.step(h, tide, oRead, currents);
      if (oRead && firstOwnBar < 0) firstOwnBar = barIdx;
      steps.push(oRead ? {
        hasOwn: true,
        headAns: outW,
        book: Float64Array.from(SYMBOLS, (s) => outW[s] || 0),
        costs,
        mu: Float64Array.from(pred.mu),
        varP: Float64Array.from(pred.varP),
        mktP: pred.mktP,
        beta: Float64Array.from(pred.beta),
        pairLink: pred.pairLink,
      } : { hasOwn: false, headAns: outW });
      barIdx++;
      return outW;
    },
  }), mkt);

  if (p === 0) { scoredLen = headAns.length; totalBars = steps.length; }
  cached.push({ steps, headLen: headAns.length });
  headBooks.push(booksOf(mkt, headAns));
}
const cacheSec = ((Date.now() - t0) / 1000).toFixed(1);

// 2. Fast simulator for cost-aware step from headRef toward pred.mu
function runConfig(cfg) {
  const { whole, track, factor, horizon, impact, aim, rate, muScale = 1.0 } = cfg;
  const candBooks = new Array(markets.length);

  for (let p = 0; p < markets.length; p++) {
    const { steps, headLen } = cached[p];
    const allAns = new Array(steps.length);
    const held = new Float64Array(N), trade = new Float64Array(N), noise = new Float64Array(N);
    const a = new Float64Array(N), Q = new Float64Array(N * N), w = new Float64Array(N);
    let hours = 0, spent = 0;

    for (let t = 0; t < steps.length; t++) {
      const s = steps[t];
      if (!s.hasOwn) {
        allAns[t] = s.headAns;
        continue;
      }
      const { book, costs, mu, varP, mktP, beta, pairLink } = s;
      if (hours === 0) {
        for (let i = 0; i < N; i++) held[i] = book[i];
      }
      const mktV = 0.92 * mktP;
      for (let i = 0; i < N; i++) {
        const sys = mktV * beta[i] * beta[i];
        noise[i] = 1.32 * varP[i] + 0.15 * sys;
        a[i] = muScale * (mu[i] + 0.5 * (noise[i] + sys));
        trade[i] = costs[i] / horizon;
      }
      const pairCov = 0.75 * pairLink * sqrt(noise[2] * noise[5]);
      for (let i = 0; i < N; i++) {
        const row = i * N;
        const imp = impact * noise[i];
        const trk = track * noise[i];
        for (let j = 0; j < N; j++) {
          const spec = i === j ? noise[i] : ((i === 2 && j === 5) || (i === 5 && j === 2)) ? pairCov : 0;
          const shared = mktV * beta[i] * beta[j];
          Q[row + j] = whole * (spec + factor * shared) + (i === j ? trk + imp : 0);
        }
        a[i] += trk * book[i] + imp * held[i];
      }

      const n = hours + 1;
      const room = 0.105 * hours + 1.2 - spent;
      const credit = 1.2 * max(0, 1 - (n / 240) ** 3);
      const available = 0.095 * n + credit - spent;
      const limit = min(0.25, max(0, min(available, room + 0.105)));
      const reserve = max(0, min(room, 2 * available));
      const premium = 1 + 1.3 * exp(-reserve / 0.6);
      const pace = (60 * aim + spent) / (60 + hours);
      const price = rate * aim * exp(max(-2.5, min(3.5, 2.0 * (pace / aim - 1)))) * premium;

      w.set(held);
      const prob = { Q, a, held, trade, book };
      cheapest(w, (more) => settle(w, prob, price + more), (x) => distance(x, book) <= limit);
      const target = grossOf(w) <= 1 ? w : book;
      const far = distance(target, book), use = min(limit, far);
      const share = far > 0 ? use / far : 0;
      const out = {};
      for (let i = 0; i < N; i++) {
        const val = book[i] + share * (target[i] - book[i]);
        const u = trunc(val * GRID);
        held[i] = u / GRID;
        if (u !== 0) out[SYMBOLS[i]] = held[i];
      }
      spent += distance(held, book);
      hours++;
      allAns[t] = out;
    }
    const scoredAns = allAns.slice(steps.length - headLen);
    candBooks[p] = booksOf(markets[p], scoredAns);
  }

  const all = judgePaths(markets, headBooks, candBooks, { maxMove: 0.1 });
  const evenIdx = markets.map((_, i) => i).filter((i) => i % 2 === 0);
  const oddIdx = markets.map((_, i) => i).filter((i) => i % 2 === 1);
  const ev = judgePaths(evenIdx.map((i) => markets[i]), evenIdx.map((i) => headBooks[i]), evenIdx.map((i) => candBooks[i]), { maxMove: 0.1 });
  const od = judgePaths(oddIdx.map((i) => markets[i]), oddIdx.map((i) => headBooks[i]), oddIdx.map((i) => candBooks[i]), { maxMove: 0.1 });

  return {
    name: cfg.name,
    delta: +all.test.delta.toFixed(3),
    se: +all.test.se.toFixed(3),
    move: +all.move.moved.toFixed(4),
    gross: +all.arms.candidate.mean_gross.toFixed(3),
    turnR: +all.costs.turnover_ratio.toFixed(3),
    d2x: +all.costs.delta_stress.toFixed(3),
    even: +ev.test.delta.toFixed(3),
    odd: +od.test.delta.toFixed(3),
    ev2x: +ev.costs.delta_stress.toFixed(3),
    od2x: +od.costs.delta_stress.toFixed(3),
  };
}

const configs = [
  { name: 'W150_T80_H12_F09', whole: 150, track: 80, factor: 0.90, horizon: 12, impact: 90, aim: 0.088, rate: 0.0012 },
  { name: 'W160_T60_H12_F09', whole: 160, track: 60, factor: 0.90, horizon: 12, impact: 90, aim: 0.088, rate: 0.0012 },
  { name: 'W170_T50_H10_F09', whole: 170, track: 50, factor: 0.90, horizon: 10, impact: 90, aim: 0.088, rate: 0.0012 },
  { name: 'W150_T50_H14_F09', whole: 150, track: 50, factor: 0.90, horizon: 14, impact: 90, aim: 0.088, rate: 0.0012 },
  { name: 'W180_T40_H12_F10', whole: 180, track: 40, factor: 1.00, horizon: 12, impact: 90, aim: 0.088, rate: 0.0012 },
  { name: 'W140_T40_H09_F08', whole: 140, track: 40, factor: 0.80, horizon: 9, impact: 110, aim: 0.088, rate: 0.0012 },
  { name: 'W160_T40_H08_F09', whole: 160, track: 40, factor: 0.90, horizon: 8, impact: 120, aim: 0.088, rate: 0.0012 },
  { name: 'W160_T40_H16_F09', whole: 160, track: 40, factor: 0.90, horizon: 16, impact: 60, aim: 0.088, rate: 0.0012 },
];

const results = configs.map(runConfig);
console.log(JSON.stringify({ cacheSec, firstOwnBar, scoredLen, totalBars, totalSec: ((Date.now() - t0) / 1000).toFixed(1), results }, null, 2));
