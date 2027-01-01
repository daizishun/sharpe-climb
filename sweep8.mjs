import path from 'node:path';
import { readSamples } from './tools/backtest.mjs';
import { booksOf, collectDecisions, judgePaths } from './tools/engine.mjs';
import { createStrategy } from './strategy/index.js';
import { createTide } from './strategy/tide.js';
import { createOwnDrifts } from './strategy/own-drift.js';
import { createCurrents } from './strategy/currents.js';
import { createFeatState } from './strategy/feat-state.js';
import { createSignal } from './strategy/relative-signal.js';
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

// Replicate reconcile.js readings to expose signal + pulse
const BASE = [0.00596, 0.01339, 0.00652, 0.01294, 0.01182, 0.00695, 0.00608, 0.01056].map((s) => s * s);
const LOADING = [0.54, 1.49, 0.85, 1.14, 1.2, 0.86, 0.69, 1.23];
const NOISE = [0.0033, 0.006, 0.0022, 0.0062, 0.0067, 0.00215, 0.00265, 0.005].map((s) => s * s);
const PRECISION = LOADING.reduce((sum, b, i) => sum + b * b / NOISE[i], 0);
const UPDATE = 1 - exp(-1 / 11);
const clip = (x, width) => max(-width, min(width, x));
const surprise = (x) => clip(0.5 * log(0.05 + x), 1.6);

function createReadings() {
  const lastOpen = new Float64Array(N), lastClose = new Float64Array(N), moves = new Float64Array(N), raw = new Float64Array(N);
  const slow = BASE.slice(), ranges = BASE.slice();
  const variance = LOADING.map((b, i) => 0.000045 * b * b + NOISE[i]);
  let scale = 0.000045 + 1 / PRECISION, elapsed = 0;
  const cross = LOADING.map((b) => scale * b);
  const reading = { signal: createSignal(LOADING, NOISE), market: 0, beta: new Float64Array(N), pulse: new Float64Array(N) };
  function observe(hour) {
    let level = 0, total = 0;
    for (let i = 0; i < N; i++) {
      const bar = hour.bars[SYMBOLS[i]];
      const high = log(bar.h / bar.o), low = log(bar.l / bar.o), end = log(bar.c / bar.o);
      const gap = lastClose[i] ? log(bar.o / lastClose[i]) - log(bar.c / lastClose[i]) / 12 : 0;
      const opening = 13.09 * gap * gap;
      const span = max(0, high * (high - end) + low * (low - end)) / 0.5566;
      const joint = 0.8 * span + 0.2 * opening;
      const range = 0.5 * (high - low) ** 2 - 0.386 * end * end;
      reading.signal.moves[i] = lastClose[i] ? log(bar.c / lastClose[i]) : 0;
      reading.signal.candle(i, bar, span, opening, range);
      const score = 0.33 * (surprise(joint / slow[i]) + surprise(opening / slow[i])) + 0.34 * surprise(range / ranges[i]);
      slow[i] += (min(joint, 12 * BASE[i]) - slow[i]) / 144;
      ranges[i] += (min(range, 12 * BASE[i]) - ranges[i]) / 144;
      raw[i] = bar.filled ? 0 : score;
      total += raw[i];
      moves[i] = elapsed ? clip(bar.o / lastOpen[i] - 1, 3.8 * sqrt(variance[i])) : 0;
      level += LOADING[i] * moves[i] / NOISE[i];
      lastOpen[i] = bar.o; lastClose[i] = bar.c;
    }
    reading.signal.observe(hour.bars);
    const market = level / PRECISION, rate = elapsed ? 1 / min(168, elapsed + 72) : 0;
    reading.market += 0.025 * (clip(market, 0.012) - reading.market);
    scale += rate * (market * market - scale);
    for (let i = 0; i < N; i++) {
      reading.pulse[i] += UPDATE * (raw[i] - total / N - reading.pulse[i]);
      variance[i] += rate * (moves[i] * moves[i] - variance[i]);
      cross[i] += rate * (moves[i] * market - cross[i]);
      reading.beta[i] = cross[i] / scale - 0.07 * NOISE[i] / variance[i];
    }
    elapsed++;
  }
  return { observe, reading };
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
  const { observe: obsRead, reading } = createReadings();
  const barsArr = new Array(N);
  const pathTrace = [];

  const answers = collectDecisions(() => ({
    onBar(hour) {
      const headRef = strat.onBar(hour) || {};
      obsRead(hour);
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
          const drift = 0.34 * tide.drift[i] + 0.40 * currents.drift[i] + 0.26 * own.nextDrift[i];
          ens[i] = 0.91 * drift + 0.09 * reading.signal.drift[i];
        }
        pathTrace.push({
          book, costs,
          mu: Float64Array.from(pred.mu),
          ens,
          varP: Float64Array.from(pred.varP),
          mktP: pred.mktP,
          beta: Float64Array.from(pred.beta),
          pairLink: pred.pairLink,
          tideOwn: Float64Array.from(tide.own),
          tideBeta: Float64Array.from(tide.betas),
          tideMkt: tide.market,
          ownOwn: Float64Array.from(own.own),
          ownBeta: Float64Array.from(own.beta),
          ownMkt: own.market,
          pulse: Float64Array.from(reading.pulse),
          sigPulse: Float64Array.from(reading.signal.pulse),
          sigSurge: Float64Array.from(reading.signal.surge),
          readMkt: reading.market,
          readBeta: Float64Array.from(reading.beta),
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
    AIM = 0.093,
    PER_HOUR = 0.098,
    EARLY_RATE = 0.11,
    ADVANCE = 1.2,
    REPAY = 240,
    STEP = 0.30,
    VAR_MULT = 1.32,
    CONT_W = 0.15,
    UNWIND_W = 0.15,
    W_ENS = 0.15,
    P_VOL = -0.5,
    PACE_K = 1.8,
    BASE_MULT = 1.0,
    USE_REC_COV = false,
    USE_PULSE = false,
    MKT_SIG = 0.0,
    ASYM_TRADE = false,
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

      for (let i = 0; i < N; i++) {
        const b2 = tr.beta[i] * tr.beta[i];
        const sys = mktVar * b2;
        noise[i] = VAR_MULT * tr.varP[i] + 0.15 * sys;
        const ownV = 0.55 * tr.tideOwn[i] + 0.45 * tr.ownOwn[i];
        const sig = sqrt(max(1e-10, ownV));
        const gap = clip(log(tr.tideOwn[i] / tr.ownOwn[i]), 1.6);
        let ensI = tr.ens[i];
        if (USE_PULSE) {
          ensI = ensI * exp(-0.035 * gap - clip(0.45 * tr.pulse[i], 0.55)) + clip(-0.04 * tr.pulse[i], 0.25) * sig;
        }
        const arith = tr.mu[i] + 0.5 * (noise[i] + sys);
        a[i] = (1 - W_ENS) * arith + W_ENS * ensI + MKT_SIG * tr.tideBeta[i] * tr.readMkt;

        if (ASYM_TRADE) {
          const ratio = clip(log(tr.costs[i] / sig) - 0.4, 1);
          const shock = 0.12 * tr.sigPulse[i] + 0.25 * tr.pulse[i];
          trade[i] = (tr.costs[i] / horizon) * exp(-0.38 * ratio - shock);
          a[i] *= exp(-0.04 * ratio);
        } else {
          trade[i] = tr.costs[i] / horizon;
        }

        const change = hours === 0 ? 0 : book[i] - prevBook[i];
        flow[i] = 0.8 * flow[i] + change;
        prevBook[i] = book[i];
        const sc = max(0.01, min(0.1, 0.0002 / sig));
        const ahead = book[i] - 0.9 * held[i] + 2.4 * flow[i];
        const support = clip((sign(held[i]) * a[i] / sig - 0.09) / 0.16, 1.6);
        const unwind = max(0.2, min(2, 1 + 0.58 * support));
        a[i] += trade[i] * (CONT_W * tanh(ahead / (0.75 * sc)) - UNWIND_W * unwind * tanh(held[i] / sc));
      }

      const pairCov = 0.75 * tr.pairLink * sqrt(noise[2] * noise[5]);
      const mktHist = 0.44 * tr.tideMkt + 0.56 * tr.ownMkt;
      for (let i = 0; i < N; i++) {
        const row = i * N;
        const idio = 0.44 * tr.tideOwn[i] + 0.56 * tr.ownOwn[i];
        const gap = clip(log(tr.tideOwn[i] / tr.ownOwn[i]), 1.6);
        const tilt = clip(-0.08 * gap + 0.06 * tr.sigSurge[i] + 0.15 * tr.sigPulse[i], 0.75);
        const adjusted = idio * exp(0.5 * tr.pulse[i] + tilt);
        for (let j = 0; j < N; j++) {
          const local = i === j ? noise[i] : ((i === 2 && j === 5) || (i === 5 && j === 2) ? pairCov : 0);
          let spec, shared;
          if (USE_REC_COV) {
            const stable = tr.tideBeta[i] * tr.tideBeta[j] * tr.tideMkt;
            const learned = tr.ownBeta[i] * tr.ownBeta[j] * tr.ownMkt;
            const common = 0.44 * stable + 0.56 * learned;
            spec = 0.23 * (i === j ? adjusted : 0) + 0.77 * local;
            const fitted = tr.readBeta[i] * tr.readBeta[j] * mktHist;
            const recent = 0.65 * common + 0.35 * fitted;
            shared = recent + 0.77 * (mktVar * tr.beta[i] * tr.beta[j] - recent);
          } else {
            spec = local;
            shared = mktVar * tr.beta[i] * tr.beta[j];
          }
          const pull = TRACKING * ((i === j ? noise[i] : 0) + HEDGE * shared);
          const imp = i === j ? IMPACT * spec : 0;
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
      const baseP = BASE_MULT * RATE * AIM * exp(max(-2.5, min(3.5, PACE_K * (pace / AIM - 1)))) * premium;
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
  { name: 'base_PV-05_A93', P_VOL: -0.5, AIM: 0.093 },
  { name: 'PV-05_REC_COV', P_VOL: -0.5, USE_REC_COV: true },
  { name: 'PV-05_PULSE', P_VOL: -0.5, USE_PULSE: true },
  { name: 'PV-05_REC_COV_PULSE', P_VOL: -0.5, USE_REC_COV: true, USE_PULSE: true, MKT_SIG: 0.04 },
  { name: 'PV-05_ASYM_TRADE', P_VOL: -0.5, ASYM_TRADE: true },
  { name: 'PV-05_ALL_REC', P_VOL: -0.5, USE_REC_COV: true, USE_PULSE: true, MKT_SIG: 0.04, ASYM_TRADE: true },
  { name: 'PV-06_T20_I140_H12', P_VOL: -0.6, TRACKING: 20, IMPACT: 140, HORIZON: 12 },
  { name: 'PV-06_T10_I160_H115', P_VOL: -0.6, TRACKING: 10, IMPACT: 160, HORIZON: 11.5 },
  { name: 'PV-06_T0_I160_H115_BM13', P_VOL: -0.6, TRACKING: 0, IMPACT: 160, HORIZON: 11.5, BASE_MULT: 1.3 },
  { name: 'PV-06_T0_I160_H115_BM16', P_VOL: -0.6, TRACKING: 0, IMPACT: 160, HORIZON: 11.5, BASE_MULT: 1.6 },
  { name: 'PV-06_W145_T30_I160_H115', P_VOL: -0.6, WHOLE: 145, TRACKING: 30, IMPACT: 160, HORIZON: 11.5 },
  { name: 'PV-06_W175_T30_I160_H115', P_VOL: -0.6, WHOLE: 175, TRACKING: 30, IMPACT: 160, HORIZON: 11.5 },
  { name: 'PV-06_W160_T30_I140_H12_E05', P_VOL: -0.6, WHOLE: 160, TRACKING: 30, IMPACT: 140, HORIZON: 12, W_ENS: 0.05 },
  { name: 'PV-06_W160_T30_I140_H12_E25', P_VOL: -0.6, WHOLE: 160, TRACKING: 30, IMPACT: 140, HORIZON: 12, W_ENS: 0.25 },
  { name: 'PV-06_REC_COV_T20_W155', P_VOL: -0.6, USE_REC_COV: true, TRACKING: 20, WHOLE: 155 },
  { name: 'PV-06_REC_COV_PULSE_T20_W155', P_VOL: -0.6, USE_REC_COV: true, USE_PULSE: true, MKT_SIG: 0.04, TRACKING: 20, WHOLE: 155 },
];

const results = configs.map(evalConfig);
results.sort((a, b) => b.delta - a.delta);
console.log(JSON.stringify({ recSec, totalSec: ((Date.now() - t0) / 1000).toFixed(1), results }, null, 2));
