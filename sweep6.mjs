import path from 'node:path';
import { readSamples } from './tools/backtest.mjs';
import { booksOf, collectDecisions, judgePaths } from './tools/engine.mjs';
import { createStrategy } from './strategy/index.js';
import { createTide } from './strategy/tide.js';
import { createOwnDrifts } from './strategy/own-drift.js';
import { createCurrents } from './strategy/currents.js';
import { createFeatState } from './strategy/feat-state.js';
import { distance, grossOf } from './strategy/descent.js';
import { FEE_BPS, REFERENCE_TRADE_USDC, SLIPPAGE_BPS, SYMBOLS } from './strategy/universe.js';

const { abs, exp, log, max, min, pow, sign, sqrt, tanh, trunc } = Math;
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

// Per-symbol distance price version of descent.js settle
function placeVec(x, lo, hi, b, t, p, g) {
  let k1 = lo, k2 = hi, c1 = t, c2 = p;
  if (k1 > k2) { [k1, k2] = [k2, k1]; [c1, c2] = [c2, c1]; }
  const k3 = 0;
  let a = k1, m = k2, z = k3, ca = c1, cm = c2, cz = g;
  if (m > z) { [m, z] = [z, m]; [cm, cz] = [cz, cm]; }
  if (a > m) { [a, m] = [m, a]; [ca, cm] = [cm, ca]; }
  if (m > z) { [m, z] = [z, m]; [cm, cz] = [cz, cm]; }
  let s = b + ca + cm + cz;
  if (s < x * a) return s / x;
  s -= 2 * ca;
  if (s <= x * a) return a;
  if (s < x * m) return s / x;
  s -= 2 * cm;
  if (s <= x * m) return m;
  if (s < x * z) return s / x;
  s -= 2 * cz;
  if (s <= x * z) return z;
  return s / x;
}

function settleVec(w, { Q, a, held, trade, book }, priceVec, more = 0) {
  for (let pass = 0; pass < 40; pass++) {
    let moved = 0;
    for (let i = 0; i < N; i++) {
      const row = i * N, diag = Q[row + i];
      let b = a[i];
      for (let j = 0; j < N; j++) if (j !== i) b -= Q[row + j] * w[j];
      const next = placeVec(diag, held[i], book[i], b, trade[i], priceVec[i] + more, 0);
      moved += abs(next - w[i]);
      w[i] = next;
    }
    if (moved < 1e-7) break;
  }
  if (grossOf(w) <= 1.00001) return w;
  let lo = 0, hi = 0.0002;
  for (let k = 0; k < 10; k++) {
    for (let pass = 0; pass < 25; pass++) {
      let moved = 0;
      for (let i = 0; i < N; i++) {
        const row = i * N, diag = Q[row + i];
        let b = a[i];
        for (let j = 0; j < N; j++) if (j !== i) b -= Q[row + j] * w[j];
        const next = placeVec(diag, held[i], book[i], b, trade[i], priceVec[i] + more, hi);
        moved += abs(next - w[i]);
        w[i] = next;
      }
      if (moved < 1e-6) break;
    }
    if (grossOf(w) <= 1) break;
    lo = hi; hi *= 2;
  }
  for (let k = 0; k < 10; k++) {
    const mid = 0.5 * (lo + hi);
    for (let pass = 0; pass < 25; pass++) {
      let moved = 0;
      for (let i = 0; i < N; i++) {
        const row = i * N, diag = Q[row + i];
        let b = a[i];
        for (let j = 0; j < N; j++) if (j !== i) b -= Q[row + j] * w[j];
        const next = placeVec(diag, held[i], book[i], b, trade[i], priceVec[i] + more, mid);
        moved += abs(next - w[i]);
        w[i] = next;
      }
      if (moved < 1e-6) break;
    }
    if (grossOf(w) > 1) lo = mid; else hi = mid;
  }
  return w;
}

function cheapestVec(w, solve, ok) {
  const start = w.slice();
  if (ok(solve(0))) return w;
  let lo = 0, hi = 0.0002;
  for (let k = 0; k < 12; k++) {
    w.set(start);
    if (ok(solve(hi))) break;
    lo = hi; hi *= 2;
  }
  for (let k = 0; k < 10; k++) {
    const mid = 0.5 * (lo + hi);
    w.set(start);
    if (ok(solve(mid))) hi = mid; else lo = mid;
  }
  w.set(start);
  return solve(hi);
}

const t0 = Date.now();
const headBooks = [];
const traces = [];
let depthSample = null;

for (let p = 0; p < markets.length; p++) {
  const mkt = markets[p];
  const strat = createStrategy();
  const tide = createTide();
  const readOwn = createOwnDrifts();
  const currents = createCurrents();
  const feat = createFeatState();
  const barsArr = new Array(N);
  const pathTrace = [];
  const ringD = new Float64Array(240 * N), sumD240 = new Float64Array(N), sumDExp = new Float64Array(N);
  let barIdx = 0;

  const answers = collectDecisions(() => ({
    onBar(hour) {
      const headRef = strat.onBar(hour) || {};
      const costs = new Float64Array(N);
      for (let i = 0; i < N; i++) {
        barsArr[i] = hour.bars[SYMBOLS[i]];
        costs[i] = estimateCost(SYMBOLS[i], barsArr[i]);
      }
      if (p === 0 && barIdx === 200) {
        depthSample = SYMBOLS.map((s, i) => ({ s, c_depth: barsArr[i].c_depth, o_depth: barsArr[i].o_depth }));
      }
      const slot = barIdx % 240, wLen = barIdx < 240 ? barIdx + 1 : 240;
      const depLvl = new Float64Array(N);
      let dAvg = 0;
      for (let i = 0; i < N; i++) {
        const lc = log(barsArr[i].c_depth[0]);
        const idx = slot * N + i;
        if (barIdx >= 240) sumD240[i] -= ringD[idx];
        ringD[idx] = lc; sumD240[i] += lc; sumDExp[i] += lc;
        depLvl[i] = lc - 0.5 * (sumD240[i] / wLen + sumDExp[i] / (barIdx + 1));
        dAvg += depLvl[i] / N;
      }
      for (let i = 0; i < N; i++) depLvl[i] = max(-3, min(3, (depLvl[i] - dAvg) / 0.16));
      barIdx++;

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
          book, costs, depLvl,
          mu: Float64Array.from(pred.mu),
          ens,
          varP: Float64Array.from(pred.varP),
          mktP: pred.mktP,
          beta: Float64Array.from(pred.beta),
          pairLink: pred.pairLink,
          tideOwn: Float64Array.from(tide.own),
          ownOwn: Float64Array.from(own.own),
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
    MU_EMA = 1.0,
    W_ENS = 0.15,
    P_VOL = 0.0,
    P_COST = 0.0,
    DEP_W = 0.0,
  } = cfg;

  const candBooks = [];
  for (let p = 0; p < markets.length; p++) {
    const mkt = markets[p];
    const { answers: headAns, pathTrace } = traces[p];
    const candAns = new Array(headAns.length);

    const held = new Float64Array(N), book = new Float64Array(N), prevBook = new Float64Array(N);
    const flow = new Float64Array(N), muSm = new Float64Array(N), trade = new Float64Array(N);
    const a = new Float64Array(N), Q = new Float64Array(N * N), noise = new Float64Array(N);
    const priceVec = new Float64Array(N);
    const problem = { Q, a, held, trade, book };

    let hours = 0, spent = 0;
    for (let t = 0; t < pathTrace.length; t++) {
      const tr = pathTrace[t];
      if (!tr) { candAns[t] = headAns[t]; continue; }
      book.set(tr.book);
      if (hours === 0) {
        for (let i = 0; i < N; i++) { held[i] = 0.4 * book[i]; muSm[i] = tr.mu[i]; }
      } else {
        for (let i = 0; i < N; i++) muSm[i] += MU_EMA * (tr.mu[i] - muSm[i]);
      }

      const mktVar = FACTOR * tr.mktP;
      const horizon = max(1, min(hours === 0 ? 0.75 * HORIZON : HORIZON, 504 - hours));

      for (let i = 0; i < N; i++) {
        const b2 = tr.beta[i] * tr.beta[i];
        const sys = mktVar * b2;
        noise[i] = VAR_MULT * tr.varP[i] + 0.15 * sys;
        const muBlend = (1 - W_ENS) * muSm[i] + W_ENS * tr.ens[i];
        const ownV = 0.5 * (tr.tideOwn[i] + tr.ownOwn[i]);
        const sig = sqrt(max(1e-10, ownV));
        a[i] = muBlend + 0.5 * (noise[i] + sys) + DEP_W * tr.depLvl[i] * sqrt(noise[i]);
        trade[i] = tr.costs[i] / horizon;

        const change = hours === 0 ? 0 : book[i] - prevBook[i];
        flow[i] = 0.8 * flow[i] + change;
        prevBook[i] = book[i];
        const sc = max(0.01, min(0.1, 0.0002 / sig));
        const ahead = book[i] - 0.9 * held[i] + 2.4 * flow[i];
        const support = max(-1.6, min(1.6, (sign(held[i]) * a[i] / sig - 0.09) / 0.16));
        const unwind = max(0.2, min(2, 1 + 0.58 * support));
        a[i] += trade[i] * (CONT_W * tanh(ahead / (0.75 * sc)) - UNWIND_W * unwind * tanh(held[i] / sc));
      }

      const pairCov = 0.75 * tr.pairLink * sqrt(noise[2] * noise[5]);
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
      const baseP = RATE * AIM * exp(max(-2.5, min(3.5, 1.8 * (pace / AIM - 1)))) * premium;
      for (let i = 0; i < N; i++) {
        const totSd = sqrt(noise[i] + mktVar * tr.beta[i] * tr.beta[i]);
        const vMult = P_VOL === 0 ? 1 : max(0.25, min(4, pow(totSd / 0.0085, P_VOL)));
        const cMult = P_COST === 0 ? 1 : max(0.3, min(3, pow(tr.costs[i] / 0.005, P_COST)));
        priceVec[i] = baseP * vMult * cMult;
      }

      const w = held.slice();
      cheapestVec(w, (more) => settleVec(w, problem, priceVec, more), (x) => distance(x, book) <= limit);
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
  { name: 'base_ens15', W_ENS: 0.15 },
  { name: 'ens25', W_ENS: 0.25 },
  { name: 'ens35', W_ENS: 0.35 },
  { name: 'ens15_PV-08', W_ENS: 0.15, P_VOL: -0.8 },
  { name: 'ens15_PV+08', W_ENS: 0.15, P_VOL: 0.8 },
  { name: 'ens15_PC+08', W_ENS: 0.15, P_COST: 0.8 },
  { name: 'ens15_PC-08', W_ENS: 0.15, P_COST: -0.8 },
  { name: 'ens15_ema07_I120', W_ENS: 0.15, MU_EMA: 0.7, IMPACT: 120 },
  { name: 'ens15_ema06_I100_H12', W_ENS: 0.15, MU_EMA: 0.6, IMPACT: 100, HORIZON: 12 },
  { name: 'ens15_dep015', W_ENS: 0.15, DEP_W: 0.015 },
  { name: 'ens15_W140_T40_I160', W_ENS: 0.15, WHOLE: 140, TRACKING: 40, IMPACT: 160 },
  { name: 'ens15_W130_T50_I180', W_ENS: 0.15, WHOLE: 130, TRACKING: 50, IMPACT: 180 },
  { name: 'ens15_W150_T30_I140_PC+05', W_ENS: 0.15, WHOLE: 150, TRACKING: 30, IMPACT: 140, P_COST: 0.5 },
  { name: 'ens25_ema07_I120_PC+05', W_ENS: 0.25, MU_EMA: 0.7, IMPACT: 120, P_COST: 0.5 },
];

const results = configs.map(evalConfig);
results.sort((a, b) => b.delta - a.delta);
console.log(JSON.stringify({ recSec, totalSec: ((Date.now() - t0) / 1000).toFixed(1), depthSample, results }, null, 2));
