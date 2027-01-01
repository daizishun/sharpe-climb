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
const root = import.meta.dirname;
const markets = readSamples(path.join(root, 'data/samples'));
const N = SYMBOLS.length;
const GRID = 1e6;
const clip = (x, w) => max(-w, min(w, x));

function estimateCost(symbol, bar) {
  const fee = FEE_BPS[symbol] ?? 4;
  let impact = 0;
  for (const depth of bar.c_depth) {
    if (depth > 0) impact += REFERENCE_TRADE_USDC / depth;
  }
  return (fee + SLIPPAGE_BPS) / 10000 + impact;
}

const t0 = Date.now();
const cached = [];
const headBooks = [];
for (let p = 0; p < markets.length; p++) {
  const mkt = markets[p];
  const strat = createStrategy();
  const tide = createTide();
  const readOwnDrifts = createOwnDrifts();
  const currents = createCurrents();
  const feat = createFeatState();
  const barsArr = new Array(N);
  const steps = [];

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
        ownOwn: Float64Array.from(oRead.own),
        tideOwn: Float64Array.from(tide.own),
        ownMkt: oRead.market,
        tideMkt: tide.market,
      } : { hasOwn: false, headAns: outW });
      return outW;
    },
  }), mkt);
  cached.push(steps);
  headBooks.push(booksOf(mkt, headAns));
}
const cacheSec = ((Date.now() - t0) / 1000).toFixed(1);

function runConfig(cfg) {
  const {
    whole, track, factor, horizon, impact, aim = 0.091, rate = 0.0010,
    useCont = false, useStr = false, useRatio = false, h0Zero = false,
    varMix = 0,
  } = cfg;
  const candBooks = new Array(markets.length);

  for (let p = 0; p < markets.length; p++) {
    const steps = cached[p];
    const held = new Float64Array(N), trade = new Float64Array(N), noise = new Float64Array(N);
    const a = new Float64Array(N), Q = new Float64Array(N * N), w = new Float64Array(N);
    const prevBook = new Float64Array(N), flow = new Float64Array(N);
    let hours = 0, spent = 0, strength = 0, t = 0;

    const ans = collectDecisions(() => ({
      onBar() {
        const s = steps[t++];
        if (!s.hasOwn) return s.headAns;
        const { book, costs, mu, varP, mktP, beta, pairLink } = s;
        if (hours === 0) {
          for (let i = 0; i < N; i++) held[i] = h0Zero ? 0 : book[i];
        }
        const mktV = varMix > 0
          ? (1 - varMix) * 0.92 * mktP + varMix * (0.55 * s.ownMkt + 0.45 * s.tideMkt)
          : 0.92 * mktP;
        let energy = 0;
        for (let i = 0; i < N; i++) {
          const sys = mktV * beta[i] * beta[i];
          const vPred = 1.32 * varP[i] + 0.15 * sys;
          noise[i] = varMix > 0 ? (1 - varMix) * vPred + varMix * s.ownOwn[i] : vPred;
          a[i] = mu[i] + 0.5 * (noise[i] + sys);
          const sd = sqrt(noise[i]);
          energy += (a[i] / sd) ** 2 / N;
        }
        const lvl = clip((sqrt(energy) - 0.12) / 0.047, 2.5);
        strength += (lvl - strength) / 120;
        const av = useStr ? whole * exp(-0.12 * strength) : whole;
        const hor = max(1, min(hours === 0 ? 0.75 * horizon : horizon, 504 - hours));

        const pairCov = 0.75 * pairLink * sqrt(noise[2] * noise[5]);
        for (let i = 0; i < N; i++) {
          const sd = sqrt(noise[i]);
          const ratio = useRatio ? clip(log(costs[i] / sd) - 0.4, 1) : 0;
          trade[i] = (costs[i] / hor) * (useRatio ? exp(-0.3 * ratio) : 1);
          if (useCont) {
            const chg = hours === 0 ? 0 : book[i] - prevBook[i];
            flow[i] = 0.8 * flow[i] + chg;
            prevBook[i] = book[i];
            const support = clip((sign(held[i]) * a[i] / sd - 0.09) / 0.16, 1.6);
            const unwind = max(0.2, min(2, 1 + 0.58 * support));
            const sc = max(0.01, min(0.1, 0.0002 / sd));
            const ahead = book[i] - 0.9 * held[i] + 2.6 * flow[i];
            a[i] += trade[i] * (0.16 * tanh(ahead / (0.75 * sc)) - 0.18 * unwind * tanh(held[i] / sc));
          }
          const row = i * N;
          const imp = impact * noise[i];
          const trk = track * noise[i];
          for (let j = 0; j < N; j++) {
            const spec = i === j ? noise[i] : ((i === 2 && j === 5) || (i === 5 && j === 2)) ? pairCov : 0;
            const shared = mktV * beta[i] * beta[j];
            Q[row + j] = av * (spec + factor * shared) + (i === j ? trk + imp : 0);
          }
          a[i] += trk * book[i] + imp * held[i];
        }

        const n = hours + 1;
        const room = 0.11 * hours + 1.5 - spent;
        const credit = 1.5 * max(0, 1 - (n / 240) ** 3);
        const available = 0.096 * n + credit - spent;
        const limit = min(0.28, max(0, min(available, room + 0.11)));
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
        return out;
      },
    }), markets[p]);
    candBooks[p] = booksOf(markets[p], ans);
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
    t: +(all.test.delta / all.test.se).toFixed(2),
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
  { name: 'W160_T60_I40_H11_F09', whole: 160, track: 60, impact: 40, horizon: 11, factor: 0.90 },
  { name: 'W160_T40_I40_H11_F09', whole: 160, track: 40, impact: 40, horizon: 11, factor: 0.90 },
  { name: 'W160_T20_I40_H11_F09', whole: 160, track: 20, impact: 40, horizon: 11, factor: 0.90 },
  { name: 'W160_T0_I40_H11_F09', whole: 160, track: 0, impact: 40, horizon: 11, factor: 0.90 },
  { name: 'W175_T30_I30_H10.5_F095', whole: 175, track: 30, impact: 30, horizon: 10.5, factor: 0.95 },
  { name: 'W175_T30_I0_H10.5_F095', whole: 175, track: 30, impact: 0, horizon: 10.5, factor: 0.95 },
  { name: 'W165_T40_I40_H11_Cont', whole: 165, track: 40, impact: 40, horizon: 11, factor: 0.90, useCont: true },
  { name: 'W165_T40_I40_H11_Str', whole: 165, track: 40, impact: 40, horizon: 11, factor: 0.90, useStr: true },
  { name: 'W165_T40_I40_H11_Ratio', whole: 165, track: 40, impact: 40, horizon: 11, factor: 0.90, useRatio: true },
  { name: 'W165_T40_I40_H11_All', whole: 165, track: 40, impact: 40, horizon: 11, factor: 0.90, useCont: true, useStr: true, varMix: 0.1 },
  { name: 'W190_T20_I20_H10_F10', whole: 190, track: 20, impact: 20, horizon: 10, factor: 1.00 },
  { name: 'W150_T20_I20_H11_F09_A093', whole: 150, track: 20, impact: 20, horizon: 11, factor: 0.90, aim: 0.093 },
];

const results = configs.map(runConfig);
console.log(JSON.stringify({ cacheSec, totalSec: ((Date.now() - t0) / 1000).toFixed(1), results }, null, 2));
