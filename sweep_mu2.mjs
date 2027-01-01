import path from 'node:path';
import { readSamples } from './tools/backtest.mjs';
import { booksOf, collectDecisions, judgePaths } from './tools/engine.mjs';
import { createStrategy } from './strategy/index.js';
import { createTide } from './strategy/tide.js';
import { createOwnDrifts } from './strategy/own-drift.js';
import { createCurrents } from './strategy/currents.js';
import { createFeatState } from './strategy/feat-state.js';
import { FEE_BPS, REFERENCE_TRADE_USDC, SLIPPAGE_BPS, SYMBOLS } from './strategy/universe.js';

const { abs, exp, max, min, pow, sqrt, trunc } = Math;
const root = import.meta.dirname;
const markets = readSamples(path.join(root, 'data/samples'));
const M = SYMBOLS.length;
const GRID = 1e6;

function estimateCost(symbol, bar) {
  const fee = FEE_BPS[symbol] ?? 4;
  let impact = 0;
  for (const depth of bar.c_depth) {
    if (depth > 0) impact += REFERENCE_TRADE_USDC / depth;
  }
  return (fee + SLIPPAGE_BPS) / 10000 + impact;
}

function kink(s, v, m, b, c, p, g) {
  let x = m, y = 0, z = -b;
  if (x > y) { [x, y] = [y, x]; [c, p] = [p, c]; }
  if (g > 0) {
    if (y > z) { [z, y] = [y, z]; [g, p] = [p, g]; }
    if (x > y) { [y, x] = [x, y]; [p, c] = [c, p]; }
  }
  let t = s + c + p + g;
  if (t < v * x) return t / v;
  t -= 2 * c;
  if (t <= v * x) return x;
  if (t < v * y) return t / v;
  t -= 2 * p;
  if (t <= v * y) return y;
  if (g > 0) {
    if (t < v * z) return t / v;
    t -= 2 * g;
    if (t <= v * z) return z;
  }
  return t / v;
}

function runDescent(d, u, h, B, a, v, fee, pr, sF, sC, gPen) {
  let ex = 0;
  for (let i = 0; i < M; i++) ex += B[i] * d[i];
  for (let l = 0; l < 10; l++) {
    let diff = 0;
    for (let q = 0; q < M; q++) {
      const i = l & 1 ? 7 - q : q;
      const x = d[i];
      const off = ex - B[i] * x;
      const pairTerm = i === 2 ? sC * d[5] : i === 5 ? sC * d[2] : 0;
      const y = kink(a[i] - sF * B[i] * off - pairTerm, v[i], u[i], h[i], fee[i], pr[i], gPen);
      ex = off + B[i] * y;
      d[i] = y;
      diff += abs(y - x);
    }
    if (diff < 1e-6) break;
  }
  let gross = 0;
  for (let i = 0; i < M; i++) gross += abs(h[i] + d[i]);
  return gross;
}

function projectGross(d, u, h, B, a, v, fee, pr, sF, sC) {
  let gross = runDescent(d, u, h, B, a, v, fee, pr, sF, sC, 0);
  if (gross <= 1.00001) return gross;
  let lo = 0, hi = 0.00015;
  for (let l = 0; l < 10; l++) {
    gross = runDescent(d, u, h, B, a, v, fee, pr, sF, sC, hi);
    if (gross < 1) break;
    lo = hi;
    hi *= 2;
  }
  for (let l = 0; l < 9; l++) {
    const mid = 0.5 * (lo + hi);
    gross = runDescent(d, u, h, B, a, v, fee, pr, sF, sC, mid);
    if (abs(gross - 1) < 1e-5) break;
    if (gross > 1) lo = mid;
    else hi = mid;
  }
  return gross;
}

// 1. Cache head + upstream once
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
  const barsArr = new Array(M);
  const steps = [];

  const headAns = collectDecisions(() => ({
    onBar(h) {
      const outW = strat.onBar(h) || {};
      const costs = new Float64Array(M);
      for (let i = 0; i < M; i++) {
        barsArr[i] = h.bars[SYMBOLS[i]];
        costs[i] = estimateCost(SYMBOLS[i], barsArr[i]);
      }
      tide.observe(barsArr);
      const oRead = readOwnDrifts(h);
      currents.observe(barsArr);
      const pred = feat.step(h, tide, oRead, currents);
      if (oRead) {
        const baseEns = new Float64Array(M);
        for (let i = 0; i < M; i++) {
          baseEns[i] = 0.32 * tide.drift[i] + 0.3 * oRead.drift[i] + 0.28 * oRead.nextDrift[i] + 0.17 * currents.drift[i];
        }
        steps.push({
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
          ownMkt: oRead.market,
          tideMkt: tide.market,
          baseEns,
        });
      } else {
        steps.push({ hasOwn: false, headAns: outW });
      }
      return outW;
    },
  }), mkt);
  cached.push(steps);
  headBooks.push(booksOf(mkt, headAns));
}
const cacheSec = ((Date.now() - t0) / 1000).toFixed(1);

// 2. Refine-style asymmetric cost + vol-scaled move price on top of headRef
function runRefineCfg(cfg) {
  const {
    risk, pull, l2, rAway, rBack, p0, pVol, slope = -0.3,
    pace = 0.092, wEns = 0.05, muBoost = 1.0,
  } = cfg;
  const candBooks = new Array(markets.length);

  for (let p = 0; p < markets.length; p++) {
    const steps = cached[p];
    const prevW = new Float64Array(M), h = new Float64Array(M), V = new Float64Array(M), D = new Float64Array(M);
    const u = new Float64Array(M), d = new Float64Array(M), fee = new Float64Array(M), pr = new Float64Array(M);
    const ra = new Float64Array(M), rv = new Float64Array(M);
    let rUsed = 0, rt = 0, t = 0;

    const ans = collectDecisions(() => ({
      onBar() {
        const s = steps[t++];
        if (!s.hasOwn) return s.headAns;
        const Fv = 0.85 * s.mktP * 0.92 + 0.15 * (0.55 * s.ownMkt + 0.45 * s.tideMkt);
        const B = s.beta;
        let exH = 0;
        for (let i = 0; i < M; i++) {
          h[i] = s.book[i];
          exH += h[i] * B[i];
          const b2 = B[i] * B[i];
          const vPred = s.varP[i] * 1.32 + 0.15 * Fv * b2;
          V[i] = 0.9 * vPred + 0.1 * s.ownOwn[i];
          D[i] = muBoost * ((1 - wEns) * s.mu[i] + wEns * s.baseEns[i]) + 0.5 * (V[i] + Fv * b2);
        }
        const av = risk + pull, sF = av * Fv, link = 0.75 * s.pairLink * sqrt(V[2] * V[5]), sC = av * link;
        const price = p0 * exp(max(-3, min(3, (rUsed - pace * rt) / 5)));
        for (let i = 0; i < M; i++) {
          u[i] = rt === 0 ? 0 : prevW[i] - h[i];
          d[i] = u[i];
          const kk = s.costs[i] * pow(s.costs[i] / 0.006, slope);
          let ca = kk / rAway, cb = kk / rBack;
          if (rt === 0) ca = cb = kk * 0.025;
          else if (abs(u[i]) < 1e-7) cb = ca;
          const shift = (u[i] < 0 ? -1 : 1) * (ca - cb) * 0.5;
          fee[i] = (ca + cb) * 0.5;
          const totV = V[i] + Fv * B[i] * B[i];
          const grad = h[i] * V[i] + Fv * exH * B[i] + link * (i === 2 ? h[5] : i === 5 ? h[2] : 0);
          ra[i] = D[i] - risk * grad - shift + l2 * V[i] * u[i];
          rv[i] = av * totV + l2 * V[i];
          pr[i] = price * max(0.25, min(4, pow(sqrt(totV) / 0.0085, pVol)));
        }
        const gross = projectGross(d, u, h, B, ra, rv, fee, pr, sF, sC);
        let dist = 0;
        const gDiv = max(1, gross);
        for (let i = 0; i < M; i++) {
          d[i] = (h[i] + d[i]) / gDiv - h[i];
          dist += abs(d[i]);
        }
        const reserve = 1.0 + 3.0 * exp(-(rt + 1) / 135);
        const room = min(0.45, max(0, (rt + 1) * pace + reserve - rUsed));
        const share = min(1, room / max(dist, 1e-10));
        const out = {};
        for (let i = 0; i < M; i++) {
          const units = trunc((h[i] + share * d[i]) * GRID);
          const wi = units / GRID;
          prevW[i] = wi;
          rUsed += abs(wi - h[i]);
          if (units !== 0) out[SYMBOLS[i]] = wi;
        }
        rt++;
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
  { name: 'R148_P122_L160_6.5_13', risk: 148, pull: 122, l2: 160, rAway: 6.5, rBack: 13, p0: 0.00016, pVol: -0.85 },
  { name: 'R155_P90_L140_7_14', risk: 155, pull: 90, l2: 140, rAway: 7.0, rBack: 14, p0: 0.00016, pVol: -0.85 },
  { name: 'R165_P70_L120_7_14', risk: 165, pull: 70, l2: 120, rAway: 7.0, rBack: 14, p0: 0.00016, pVol: -0.85 },
  { name: 'R165_P70_L120_9_18', risk: 165, pull: 70, l2: 120, rAway: 9.0, rBack: 18, p0: 0.00016, pVol: -0.85 },
  { name: 'R155_P60_L100_8_16', risk: 155, pull: 60, l2: 100, rAway: 8.0, rBack: 16, p0: 0.00018, pVol: -0.85 },
  { name: 'R155_P60_L100_8_16_PV0', risk: 155, pull: 60, l2: 100, rAway: 8.0, rBack: 16, p0: 0.00018, pVol: 0.0 },
  { name: 'R160_P50_L120_6_12_B115', risk: 160, pull: 50, l2: 120, rAway: 6.0, rBack: 12, p0: 0.00018, pVol: -0.85, muBoost: 1.15 },
  { name: 'R175_P40_L150_6_12_B125', risk: 175, pull: 40, l2: 150, rAway: 6.0, rBack: 12, p0: 0.00020, pVol: -0.85, muBoost: 1.25 },
  { name: 'R150_P40_L100_10_20', risk: 150, pull: 40, l2: 100, rAway: 10.0, rBack: 20, p0: 0.00018, pVol: -0.85 },
  { name: 'R180_P50_L180_7_14_B12', risk: 180, pull: 50, l2: 180, rAway: 7.0, rBack: 14, p0: 0.00018, pVol: -0.85, muBoost: 1.2 },
];

const results = configs.map(runRefineCfg);
console.log(JSON.stringify({ cacheSec, totalSec: ((Date.now() - t0) / 1000).toFixed(1), results }, null, 2));
