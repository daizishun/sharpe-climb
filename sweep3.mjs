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

const { exp, log, max, min, sqrt, tanh, trunc } = Math;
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
        const ens = new Float64Array(N);
        for (let i = 0; i < N; i++) {
          ens[i] = 0.34 * tide.drift[i] + 0.40 * currents.drift[i] + 0.26 * own.nextDrift[i];
        }
        pathTrace.push({
          book,
          costs,
          mu: Float64Array.from(pred.mu),
          ens,
          varP: Float64Array.from(pred.varP),
          mktP: pred.mktP,
          beta: Float64Array.from(pred.beta),
          pairLink: pred.pairLink,
          tideOwn: Float64Array.from(tide.own),
          tideMkt: tide.market,
          ownOwn: Float64Array.from(own.own),
          ownMkt: own.market,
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

function evalConfig(cfg) {
  const {
    name,
    WHOLE = 160,
    TRACKING = 0,
    HORIZON = 12,
    FACTOR = 0.92,
    IMPACT = 0,
    HEDGE = 0.10,
    RATE = 0.0012,
    AIM = 0.091,
    PER_HOUR = 0.096,
    EARLY_RATE = 0.105,
    ADVANCE = 1.0,
    REPAY = 240,
    STEP = 0.25,
    VAR_MULT = 1.32,
    CONT_W = 0.15,
    UNWIND_W = 0.15,
    INIT_HELD = 0.4,
    W_ENS = 0.0,
    MU_SCALE = 1.0,
    JENSEN = 0.5,
    PAIR_W = 0.75,
    RATIO_EXP = 0.0,
  } = cfg;

  const candBooks = [];
  for (let p = 0; p < markets.length; p++) {
    const mkt = markets[p];
    const { answers: headAns, pathTrace } = traces[p];
    const candAns = new Array(headAns.length);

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
      const horizon = max(1, min(hours === 0 ? 0.75 * HORIZON : HORIZON, 504 - hours));

      for (let i = 0; i < N; i++) {
        const b2 = tr.beta[i] * tr.beta[i];
        const sys = mktVar * b2;
        noise[i] = VAR_MULT * tr.varP[i] + 0.15 * sys;
        const muBlend = (1 - W_ENS) * MU_SCALE * tr.mu[i] + W_ENS * tr.ens[i];
        const arith = muBlend + JENSEN * (noise[i] + sys);
        const ownV = 0.5 * (tr.tideOwn[i] + tr.ownOwn[i]);
        const sig = sqrt(max(1e-10, ownV));
        const ratio = max(-1, min(1, log(tr.costs[i] / sig) - 0.4));
        trade[i] = (tr.costs[i] / horizon) * exp(RATIO_EXP * ratio);

        const change = hours === 0 ? 0 : book[i] - prevBook[i];
        flow[i] = 0.8 * flow[i] + change;
        prevBook[i] = book[i];
        const sc = max(0.01, min(0.1, 0.0002 / sig));
        const ahead = book[i] - 0.9 * held[i] + 2.4 * flow[i];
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
      const price = RATE * AIM * exp(max(-2.5, min(3.5, 1.8 * (pace / AIM - 1)))) * premium;

      const w = held.slice();
      cheapest(w, (more) => settle(w, problem, price + more), (x) => distance(x, book) <= limit);
      const target = grossOf(w) <= 1 ? w : book;
      const far = distance(target, book), use = min(limit, far);
      const share = far > 0 ? use / far : 0;
      const out = new Array(M);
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
    grossD: +(2 * d1 - d2).toFixed(3),
    costD: +(d2 - d1).toFixed(3),
    d2x: +d2.toFixed(3),
    move: +j.move.moved.toFixed(4),
    gross: +j.arms.candidate.mean_gross.toFixed(3),
    turnR: +j.costs.turnover_ratio.toFixed(3),
    even: +jE.test.delta.toFixed(3),
    odd: +jO.test.delta.toFixed(3),
  };
}

const M = N;
const configs = [
  { name: 'pure_W160_T0_I0_H12', WHOLE: 160, TRACKING: 0, IMPACT: 0, HORIZON: 12 },
  { name: 'pure_W180_T0_I0_H12', WHOLE: 180, TRACKING: 0, IMPACT: 0, HORIZON: 12 },
  { name: 'pure_W200_T0_I0_H12', WHOLE: 200, TRACKING: 0, IMPACT: 0, HORIZON: 12 },
  { name: 'pure_W160_T0_I0_H11', WHOLE: 160, TRACKING: 0, IMPACT: 0, HORIZON: 11 },
  { name: 'pure_W160_T0_I0_H14', WHOLE: 160, TRACKING: 0, IMPACT: 0, HORIZON: 14 },
  { name: 'pure_W160_T0_I20_H12', WHOLE: 160, TRACKING: 0, IMPACT: 20, HORIZON: 12 },
  { name: 'pure_W160_T20_I20_H12', WHOLE: 160, TRACKING: 20, IMPACT: 20, HORIZON: 12 },
  { name: 'pure_W160_T0_I0_H12_noC', WHOLE: 160, TRACKING: 0, IMPACT: 0, HORIZON: 12, CONT_W: 0, UNWIND_W: 0 },
  { name: 'pure_W160_T0_I0_H12_C25', WHOLE: 160, TRACKING: 0, IMPACT: 0, HORIZON: 12, CONT_W: 0.25, UNWIND_W: 0.25 },
  { name: 'pure_W160_T0_I0_H12_F07', WHOLE: 160, TRACKING: 0, IMPACT: 0, HORIZON: 12, FACTOR: 0.70 },
  { name: 'pure_W160_T0_I0_H12_F11', WHOLE: 160, TRACKING: 0, IMPACT: 0, HORIZON: 12, FACTOR: 1.10 },
  { name: 'pure_W160_T0_I0_H12_V15', WHOLE: 160, TRACKING: 0, IMPACT: 0, HORIZON: 12, VAR_MULT: 1.50 },
  { name: 'pure_W160_T0_I0_H12_E20', WHOLE: 160, TRACKING: 0, IMPACT: 0, HORIZON: 12, W_ENS: 0.20 },
  { name: 'pure_W160_T0_I0_H12_RE-38', WHOLE: 160, TRACKING: 0, IMPACT: 0, HORIZON: 12, RATIO_EXP: -0.38 },
  { name: 'pure_W140_T0_I0_H12_M12', WHOLE: 140, TRACKING: 0, IMPACT: 0, HORIZON: 12, MU_SCALE: 1.2 },
  { name: 'pure_W180_T20_I30_H11_F09', WHOLE: 180, TRACKING: 20, IMPACT: 30, HORIZON: 11, FACTOR: 0.92 },
];

const results = configs.map(evalConfig);
results.sort((a, b) => b.delta - a.delta);
console.log(JSON.stringify({ recSec, totalSec: ((Date.now() - t0) / 1000).toFixed(1), results }, null, 2));
