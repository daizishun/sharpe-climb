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
const M = SYMBOLS.length;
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

// Same exact kink + coordinate descent + gross projection from joint-step.js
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
  for (let l = 0; l < 12; l++) {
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
  const barsArr = new Array(M);
  const pathTrace = [];

  const answers = collectDecisions(() => ({
    onBar(hour) {
      const headRef = strat.onBar(hour) || {};
      const costs = new Float64Array(M);
      for (let i = 0; i < M; i++) {
        barsArr[i] = hour.bars[SYMBOLS[i]];
        costs[i] = estimateCost(SYMBOLS[i], barsArr[i]);
      }
      tide.observe(barsArr);
      const own = readOwn(hour);
      currents.observe(barsArr);
      const pred = feat.step(hour, tide, own, currents);
      if (own) {
        const book = new Float64Array(M);
        for (let i = 0; i < M; i++) book[i] = headRef[SYMBOLS[i]] || 0;
        const baseEns = new Float64Array(M);
        for (let i = 0; i < M; i++) {
          baseEns[i] = 0.32 * tide.drift[i] + 0.3 * own.drift[i] + 0.28 * own.nextDrift[i] + 0.17 * currents.drift[i];
        }
        pathTrace.push({
          book,
          costs,
          mu: Float64Array.from(pred.mu),
          varP: Float64Array.from(pred.varP),
          mktP: pred.mktP,
          beta: Float64Array.from(pred.beta),
          pairLink: pred.pairLink,
          ownOwn: Float64Array.from(own.own),
          ownMkt: own.market,
          tideMkt: tide.market,
          baseEns,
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

function evalRefineStyle(cfg) {
  const {
    name,
    RISK = 155,
    PULL = 80,
    L2_TRADE = 120,
    R_AWAY = 6.5,
    R_BACK = 13.0,
    P0 = 0.00018,
    P_VOL = -0.85,
    PACE = 0.091,
    SPAN = 5,
    CAP = 0.35,
    SLOPE = -0.3,
    W_ENS = 0.05,
    BOOST = 0.03,
    RES_BASE = 0.8,
    RES_DYN = 2.0,
    RES_DECAY = 135,
    MU_MULT = 1.0,
    V_JENSEN = 1.32,
  } = cfg;

  const candBooks = [];
  for (let p = 0; p < markets.length; p++) {
    const mkt = markets[p];
    const { answers: headAns, pathTrace } = traces[p];
    const offset = pathTrace.length - headAns.length;
    const candAns = new Array(headAns.length);

    const prevW = new Float64Array(M), h = new Float64Array(M), V = new Float64Array(M), D = new Float64Array(M);
    const u = new Float64Array(M), d = new Float64Array(M), fee = new Float64Array(M), pr = new Float64Array(M);
    const ra = new Float64Array(M), rv = new Float64Array(M);
    let rUsed = 0, rt = 0;

    for (let t = 0; t < pathTrace.length; t++) {
      const tr = pathTrace[t];
      let out = null;
      if (tr) {
        const Fv = 0.85 * tr.mktP * 0.92 + 0.15 * (0.55 * tr.ownMkt + 0.45 * tr.tideMkt);
        const B = tr.beta;
        let exH = 0;
        for (let i = 0; i < M; i++) {
          h[i] = tr.book[i];
          exH += h[i] * B[i];
          const b2 = B[i] * B[i];
          const vPred = tr.varP[i] * V_JENSEN + 0.15 * Fv * b2;
          V[i] = 0.9 * vPred + 0.1 * tr.ownOwn[i];
          D[i] = (1 - W_ENS) * MU_MULT * tr.mu[i] + W_ENS * tr.baseEns[i] + 0.5 * (V[i] + Fv * b2);
        }
        const av = RISK + PULL, sF = av * Fv, link = 0.75 * tr.pairLink * sqrt(V[2] * V[5]), sC = av * link;
        const price = P0 * exp(max(-3, min(3, (rUsed - PACE * rt) / SPAN)));
        for (let i = 0; i < M; i++) {
          u[i] = prevW[i] - h[i];
          d[i] = u[i];
          const kk = tr.costs[i] * pow(tr.costs[i] / 0.006, SLOPE);
          let ca = kk / R_AWAY, cb = kk / R_BACK;
          if (rt === 0) ca = cb = kk * BOOST;
          else if (abs(u[i]) < 1e-7) cb = ca;
          const shift = (u[i] < 0 ? -1 : 1) * (ca - cb) * 0.5;
          fee[i] = (ca + cb) * 0.5;
          const totV = V[i] + Fv * B[i] * B[i];
          const grad = h[i] * V[i] + Fv * exH * B[i] + link * (i === 2 ? h[5] : i === 5 ? h[2] : 0);
          ra[i] = D[i] - RISK * grad - shift + L2_TRADE * V[i] * u[i];
          rv[i] = av * totV + L2_TRADE * V[i];
          pr[i] = price * max(0.25, min(4, pow(sqrt(totV) / 0.0085, P_VOL)));
        }
        const gross = projectGross(d, u, h, B, ra, rv, fee, pr, sF, sC);
        let dist = 0;
        const gDiv = max(1, gross);
        for (let i = 0; i < M; i++) {
          d[i] = (h[i] + d[i]) / gDiv - h[i];
          dist += abs(d[i]);
        }
        const reserve = RES_BASE + RES_DYN * exp(-(rt + 1) / RES_DECAY);
        const room = min(CAP, max(0, (rt + 1) * PACE + reserve - rUsed));
        const share = min(1, room / max(dist, 1e-10));
        out = {};
        for (let i = 0; i < M; i++) {
          const units = trunc((h[i] + share * d[i]) * GRID);
          const wi = units / GRID;
          prevW[i] = wi;
          rUsed += abs(wi - h[i]);
          if (units !== 0) out[SYMBOLS[i]] = wi;
        }
        rt++;
      }
      if (t >= offset) candAns[t - offset] = out ?? headAns[t - offset];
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
    first16: +jF.test.delta.toFixed(3),
    last16: +jL.test.delta.toFixed(3),
  };
}

const configs = [
  { name: 'R155_P80_L120', RISK: 155, PULL: 80, L2_TRADE: 120 },
  { name: 'R148_P60_L160', RISK: 148, PULL: 60, L2_TRADE: 160 },
  { name: 'R148_P40_L160', RISK: 148, PULL: 40, L2_TRADE: 160 },
  { name: 'R165_P40_L160', RISK: 165, PULL: 40, L2_TRADE: 160 },
  { name: 'R155_P40_L200', RISK: 155, PULL: 40, L2_TRADE: 200 },
  { name: 'R155_P40_L160_RA5_RB10', RISK: 155, PULL: 40, L2_TRADE: 160, R_AWAY: 5.5, R_BACK: 10.5 },
  { name: 'R155_P40_L160_RA8_RB15', RISK: 155, PULL: 40, L2_TRADE: 160, R_AWAY: 8.0, R_BACK: 15.0 },
  { name: 'R155_P40_L160_PV0', RISK: 155, PULL: 40, L2_TRADE: 160, P_VOL: 0 },
  { name: 'R155_P40_L160_PV-12', RISK: 155, PULL: 40, L2_TRADE: 160, P_VOL: -1.2 },
  { name: 'R135_P30_L160', RISK: 135, PULL: 30, L2_TRADE: 160 },
  { name: 'R155_P25_L180_P0_25', RISK: 155, PULL: 25, L2_TRADE: 180, P0: 0.00025 },
  { name: 'R155_P25_L180_M115', RISK: 155, PULL: 25, L2_TRADE: 180, MU_MULT: 1.15 },
];

const results = configs.map(evalRefineStyle);
console.log(JSON.stringify({ recSec, totalSec: ((Date.now() - t0) / 1000).toFixed(1), results }, null, 2));
