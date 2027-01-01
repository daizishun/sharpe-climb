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
    TRACKING = 40,
    HORIZON = 11.5,
    FACTOR = 0.92,
    IMPACT = 160,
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
    MU_EMA = 1.0, // 1.0 = no smoothing; 0.5 = 2h ema
    W_ENS = 0.0,
    STR_W = 0.0, // dynamic aversion from signal strength
    CYC_W = 0.0, // dynamic price cycle
    P_INV_SD = 0.0, // scale price by market sd
    UNCAPPED = false,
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
    const muSm = new Float64Array(N);
    const trade = new Float64Array(N);
    const a = new Float64Array(N);
    const Q = new Float64Array(N * N);
    const noise = new Float64Array(N);
    const problem = { Q, a, held, trade, book };

    let hours = 0, spent = 0, strength = 0, cycle = 0;
    for (let t = 0; t < pathTrace.length; t++) {
      const tr = pathTrace[t];
      if (!tr) {
        candAns[t] = headAns[t];
        continue;
      }
      book.set(tr.book);
      if (hours === 0) {
        for (let i = 0; i < N; i++) {
          held[i] = 0.4 * book[i];
          muSm[i] = tr.mu[i];
        }
      } else {
        for (let i = 0; i < N; i++) {
          muSm[i] += MU_EMA * (tr.mu[i] - muSm[i]);
        }
      }

      const mktVar = FACTOR * tr.mktP;
      const horizon = max(1, min(hours === 0 ? 0.75 * HORIZON : HORIZON, 504 - hours));

      let energy = 0;
      for (let i = 0; i < N; i++) {
        const b2 = tr.beta[i] * tr.beta[i];
        const sys = mktVar * b2;
        noise[i] = VAR_MULT * tr.varP[i] + 0.15 * sys;
        const muBlend = (1 - W_ENS) * muSm[i] + W_ENS * tr.ens[i];
        const arith = muBlend + 0.5 * (noise[i] + sys);
        const sig = sqrt(max(1e-10, noise[i]));
        energy += (arith / sig) ** 2 / N;
        a[i] = arith;
      }
      const lvl = max(-2.5, min(2.5, (sqrt(energy) - 0.12) / 0.047));
      strength += (lvl - strength) / 120;
      const aversion = WHOLE * exp(-STR_W * strength);

      for (let i = 0; i < N; i++) {
        const ownV = 0.5 * (tr.tideOwn[i] + tr.ownOwn[i]);
        const sig = sqrt(max(1e-10, ownV));
        trade[i] = tr.costs[i] / horizon;

        const change = hours === 0 ? 0 : book[i] - prevBook[i];
        flow[i] = 0.8 * flow[i] + change;
        prevBook[i] = book[i];
        const sc = max(0.01, min(0.1, 0.0002 / sig));
        const ahead = book[i] - 0.9 * held[i] + 2.4 * flow[i];
        const support = max(-1.6, min(1.6, (sign(held[i]) * a[i] / sig - 0.09) / 0.16));
        const unwind = max(0.2, min(2, 1 + 0.58 * support));
        const cont = CONT_W * tanh(ahead / (0.75 * sc)) - UNWIND_W * unwind * tanh(held[i] / sc);
        a[i] += trade[i] * cont;
      }

      const pairCov = 0.75 * tr.pairLink * sqrt(noise[2] * noise[5]);
      for (let i = 0; i < N; i++) {
        const row = i * N;
        for (let j = 0; j < N; j++) {
          const spec = i === j ? noise[i] : ((i === 2 && j === 5) || (i === 5 && j === 2) ? pairCov : 0);
          const shared = mktVar * tr.beta[i] * tr.beta[j];
          const pull = TRACKING * ((i === j ? noise[i] : 0) + HEDGE * shared);
          const imp = i === j ? IMPACT * noise[i] : 0;
          Q[row + j] = aversion * (spec + shared) + pull + imp;
          a[i] += pull * book[j] + imp * held[j];
        }
      }

      const load = max(-1, min(1, log(1e-7 + tr.tideMkt / 0.00005)));
      const grossB = max(-1.4, min(1.4, (grossOf(book) - 0.7) * 3));
      const cycT = 0.08 * load - 0.075 * grossB;
      cycle += (cycT - cycle) / min(60, 10 + hours);

      const n = hours + 1;
      const room = UNCAPPED ? 10 : EARLY_RATE * hours + 1.5 - spent;
      const credit = UNCAPPED ? 10 : ADVANCE * max(0, 1 - (n / REPAY) ** 3);
      const available = UNCAPPED ? 10 : PER_HOUR * n + credit - spent;
      const limit = UNCAPPED ? 2.0 : min(STEP, max(0, min(available, room + EARLY_RATE)));
      const reserve = max(0, min(room, 2 * available));
      const premium = UNCAPPED ? 1 : 1 + 1.3 * exp(-reserve / 0.8);
      const pace = (60 * AIM + spent) / (60 + hours);
      const mktSd = sqrt(max(1e-10, mktVar));
      const sdFactor = P_INV_SD === 0 ? 1 : Math.pow(mktSd / 0.007, P_INV_SD);
      const price = UNCAPPED ? 0 : RATE * AIM * exp(CYC_W * cycle + max(-2.5, min(3.5, 1.8 * (pace / AIM - 1)))) * premium * sdFactor;

      const w = held.slice();
      cheapest(w, (more) => settle(w, problem, price + more), (x) => distance(x, book) <= limit);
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

const configs = [
  { name: 'UNCAPPED_W150_T0_I100_H12', WHOLE: 150, TRACKING: 0, IMPACT: 100, HORIZON: 12, UNCAPPED: true },
  { name: 'UNCAPPED_W150_T0_I160_H10', WHOLE: 150, TRACKING: 0, IMPACT: 160, HORIZON: 10, UNCAPPED: true },
  { name: 'base_W160_T40_I160_H115', WHOLE: 160, TRACKING: 40, IMPACT: 160, HORIZON: 11.5 },
  { name: 'ema07_W160_T40_I160_H115', WHOLE: 160, TRACKING: 40, IMPACT: 160, HORIZON: 11.5, MU_EMA: 0.7 },
  { name: 'ema05_W160_T40_I160_H115', WHOLE: 160, TRACKING: 40, IMPACT: 160, HORIZON: 11.5, MU_EMA: 0.5 },
  { name: 'ema035_W160_T40_I160_H115', WHOLE: 160, TRACKING: 40, IMPACT: 160, HORIZON: 11.5, MU_EMA: 0.35 },
  { name: 'ema05_W160_T40_I80_H12', WHOLE: 160, TRACKING: 40, IMPACT: 80, HORIZON: 12, MU_EMA: 0.5 },
  { name: 'ema05_W160_T20_I80_H11', WHOLE: 160, TRACKING: 20, IMPACT: 80, HORIZON: 11, MU_EMA: 0.5 },
  { name: 'ens15_W160_T40_I160_H115', WHOLE: 160, TRACKING: 40, IMPACT: 160, HORIZON: 11.5, W_ENS: 0.15 },
  { name: 'str12_W160_T40_I160_H115', WHOLE: 160, TRACKING: 40, IMPACT: 160, HORIZON: 11.5, STR_W: 0.12 },
  { name: 'str12_cyc1_W160_T40_I160', WHOLE: 160, TRACKING: 40, IMPACT: 160, HORIZON: 11.5, STR_W: 0.12, CYC_W: 1.0 },
  { name: 'psd+05_W160_T40_I160', WHOLE: 160, TRACKING: 40, IMPACT: 160, HORIZON: 11.5, P_INV_SD: 0.5 },
  { name: 'psd-05_W160_T40_I160', WHOLE: 160, TRACKING: 40, IMPACT: 160, HORIZON: 11.5, P_INV_SD: -0.5 },
  { name: 'W150_T50_I140_H11_STR12', WHOLE: 150, TRACKING: 50, IMPACT: 140, HORIZON: 11, STR_W: 0.12 },
  { name: 'W145_T50_I180_H11_STR15', WHOLE: 145, TRACKING: 50, IMPACT: 180, HORIZON: 11, STR_W: 0.15 },
];

const results = configs.map(evalConfig);
results.sort((a, b) => b.delta - a.delta);
console.log(JSON.stringify({ recSec, totalSec: ((Date.now() - t0) / 1000).toFixed(1), results }, null, 2));
