import path from 'node:path';
import { readSamples } from './tools/backtest.mjs';
import { booksOf, collectDecisions, judgePaths } from './tools/engine.mjs';
import { createStrategy } from './strategy/index.js';
import { createSignal } from './strategy/relative-signal.js';
import { distance, grossOf } from './strategy/descent.js';
import { SYMBOLS } from './strategy/universe.js';

const { abs, exp, log, max, min, pow, sign, sqrt, tanh, trunc } = Math;
const N = SYMBOLS.length;
const GRID = 1e6;
const root = import.meta.dirname;
const markets = readSamples(path.join(root, 'data/samples'));

// Exact mirror of descent.js with per-symbol awayVec[i]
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

// Reconcile readings (exact copy of reconcile.js)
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
  const { observe: obsRead, reading } = createReadings();
  const pathTrace = [];
  let cap = null;
  globalThis.__captureHook = (obj) => { cap = obj; };

  const answers = collectDecisions(() => ({
    onBar(hour) {
      obsRead(hour);
      cap = null;
      const headRef = strat.onBar(hour) || {};
      if (cap) {
        const refBook = new Float64Array(N), headBook = new Float64Array(N);
        for (let i = 0; i < N; i++) {
          refBook[i] = cap.refOut[SYMBOLS[i]] || 0;
          headBook[i] = headRef[SYMBOLS[i]] || 0;
        }
        pathTrace.push({
          refBook, headBook,
          costs: Float64Array.from(cap.costs),
          mu: Float64Array.from(cap.pred.mu),
          varP: Float64Array.from(cap.pred.varP),
          mktP: cap.pred.mktP,
          beta: Float64Array.from(cap.pred.beta),
          pairLink: cap.pred.pairLink,
          tideDrift: Float64Array.from(cap.tide.drift),
          tideOwn: Float64Array.from(cap.tide.own),
          tideBeta: Float64Array.from(cap.tide.betas),
          tideMkt: cap.tide.market,
          ownNext: Float64Array.from(cap.own.nextDrift),
          ownOwn: Float64Array.from(cap.own.own),
          ownBeta: Float64Array.from(cap.own.beta),
          ownMkt: cap.own.market,
          currDrift: Float64Array.from(cap.currents.drift),
          sigDrift: Float64Array.from(reading.signal.drift),
          sigPulse: Float64Array.from(reading.signal.pulse),
          sigSurge: Float64Array.from(reading.signal.surge),
          pulse: Float64Array.from(reading.pulse),
          readMkt: reading.market,
          readBeta: Float64Array.from(reading.beta),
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

// Mode A: Direct modification of reconcile.js (book = refBook, measured vs headBooks!)
function evalDirectReconcile(cfg) {
  const {
    name,
    MU_W = 0.33,
    WHOLE = 135,
    TRACKING = 102,
    FACTOR = 0.65,
    IMPACT = 95,
    HORIZON = 13,
    AIM = 0.091,
    RATE = 0.00157,
    PER_HOUR = 0.14,
    EARLY_RATE = 0.142,
    P_VOL = 0.0,
    CONT_W = 0.16,
    UNWIND_W = 0.18,
    ANCHOR_HEAD = false, // if true, track headBook instead of refBook
    LIMIT_HEAD = false,  // if true, distance constraint is vs headBook
  } = cfg;

  const candBooks = [];
  for (let p = 0; p < markets.length; p++) {
    const mkt = markets[p];
    const { answers: headAns, pathTrace } = traces[p];
    const candAns = new Array(headAns.length);

    const held = new Float64Array(N), book = new Float64Array(N), prevBook = new Float64Array(N);
    const flow = new Float64Array(N), trade = new Float64Array(N);
    const a = new Float64Array(N), Q = new Float64Array(N * N), noise = new Float64Array(N);
    const sigma = new Float64Array(N), gap = new Float64Array(N), priceVec = new Float64Array(N);
    const problem = { Q, a, held, trade, book };

    let hours = 0, spent = 0, cycle = 0, strength = 0;
    for (let t = 0; t < pathTrace.length; t++) {
      const tr = pathTrace[t];
      if (!tr) { candAns[t] = headAns[t]; continue; }
      book.set(ANCHOR_HEAD ? tr.headBook : tr.refBook);
      const refForDist = LIMIT_HEAD ? tr.headBook : book;
      if (hours === 0) for (let i = 0; i < N; i++) held[i] = 0.4 * book[i];

      const load = clip(log(1e-7 + tr.tideMkt / 0.00005), 1);
      const grossB = clip((grossOf(book) - 0.7) * 3, 1.4);
      const cycT = 0.08 * load - 0.075 * grossB;
      cycle += (cycT - cycle) / min(60, 10 + hours);

      const factor = 0.92 * tr.mktP;
      const horizon = max(1, min(hours === 0 ? 0.75 * HORIZON : HORIZON, 504 - hours));
      let energy = 0;
      for (let i = 0; i < N; i++) {
        sigma[i] = sqrt(0.55 * tr.tideOwn[i] + 0.45 * tr.ownOwn[i]);
        gap[i] = clip(log(tr.tideOwn[i] / tr.ownOwn[i]), 1.6);
        const drift = 0.34 * tr.tideDrift[i] + 0.4 * tr.currDrift[i] + 0.26 * tr.ownNext[i];
        const mixed = 0.91 * drift + 0.09 * tr.sigDrift[i];
        a[i] = mixed * exp(-0.035 * gap[i] - clip(0.45 * tr.pulse[i], 0.55));
        a[i] += clip(-0.04 * tr.pulse[i], 0.25) * sigma[i];
        const systematic = factor * tr.beta[i] * tr.beta[i];
        noise[i] = 1.32 * tr.varP[i] + 0.15 * systematic;
        const arithmetic = tr.mu[i] + 0.5 * (noise[i] + systematic);
        a[i] += MU_W * (arithmetic - a[i]) + 0.04 * tr.tideBeta[i] * tr.readMkt;
        energy += (a[i] / sigma[i]) ** 2 / N;
      }
      const lvl = clip((sqrt(energy) - 0.12) / 0.047, 2.5);
      strength += (lvl - strength) / 120;
      const aversion = WHOLE * exp(-0.12 * strength);
      const mktHist = 0.44 * tr.tideMkt + 0.56 * tr.ownMkt;

      for (let i = 0; i < N; i++) {
        const support = clip((sign(held[i]) * a[i] / sigma[i] - 0.09) / 0.16, 1.6);
        const unwind = max(0.2, min(2, 1 + 0.58 * support));
        const ratio = clip(log(tr.costs[i] / sigma[i]) - 0.4, 1);
        const shock = 0.12 * tr.sigPulse[i] + 0.25 * tr.pulse[i];
        trade[i] = (tr.costs[i] / horizon) * exp(-0.38 * ratio - shock);
        a[i] *= exp(-0.04 * ratio);

        const change = hours === 0 ? 0 : book[i] - prevBook[i];
        flow[i] = 0.8 * flow[i] + change;
        prevBook[i] = book[i];
        const sc = max(0.01, min(0.1, 0.0002 / sqrt(tr.tideOwn[i])));
        const ahead = book[i] - 0.9 * held[i] + 2.6 * flow[i];
        a[i] += trade[i] * (CONT_W * tanh(ahead / (0.75 * sc)) - UNWIND_W * unwind * tanh(held[i] / sc));

        const idio = 0.44 * tr.tideOwn[i] + 0.56 * tr.ownOwn[i];
        const tilt = clip(-0.08 * gap[i] + 0.06 * tr.sigSurge[i] + 0.15 * tr.sigPulse[i], 0.75);
        const adjusted = idio * exp(0.5 * tr.pulse[i] + tilt);
        const pairCov = 0.75 * tr.pairLink * sqrt(noise[2] * noise[5]);
        for (let j = 0; j < N; j++) {
          const stable = tr.tideBeta[i] * tr.tideBeta[j] * tr.tideMkt;
          const learned = tr.ownBeta[i] * tr.ownBeta[j] * tr.ownMkt;
          const common = 0.44 * stable + 0.56 * learned;
          const local = i === j ? noise[i] : ((i === 2 && j === 5) || (i === 5 && j === 2) ? pairCov : 0);
          const specific = 0.23 * (i === j ? adjusted : 0) + 0.77 * local;
          const fitted = tr.readBeta[i] * tr.readBeta[j] * mktHist;
          const recent = 0.65 * common + 0.35 * fitted;
          const shared = recent + 0.77 * (factor * tr.beta[i] * tr.beta[j] - recent);
          const tracked = i === j ? idio : 0;
          const pull = TRACKING * (tracked + 0.09 * common);
          const imp = i === j ? IMPACT * specific : 0;
          Q[i * N + j] = aversion * (specific + FACTOR * shared) + pull + imp;
          a[i] += pull * book[j] + imp * held[j];
        }
      }

      const n = hours + 1;
      const room = EARLY_RATE * hours + 2.5 - spent;
      const credit = 3 * max(0, 1 - (n / 336) ** 3);
      const available = PER_HOUR * n + credit - spent;
      const limit = min(0.35, max(0, min(available, room + EARLY_RATE)));
      const reserve = max(0, min(room, 2 * available));
      const premium = 1 + 1.3 * exp(-reserve / 0.95);
      const pace = (60 * AIM + spent) / (60 + hours);
      const baseP = RATE * AIM * exp(clip(cycle, 0.6) + 1.33 * (pace / AIM - 1)) * premium;
      for (let i = 0; i < N; i++) {
        const totSd = sqrt(noise[i] + factor * tr.beta[i] * tr.beta[i]);
        priceVec[i] = baseP * (P_VOL === 0 ? 1 : max(0.25, min(4, pow(totSd / 0.0085, P_VOL))));
      }

      const w = held.slice();
      cheapestExact(w, (more) => settleVec(w, problem, priceVec, more), (x) => distance(x, refForDist) <= limit);
      const target = grossOf(w) <= 1 ? w : refForDist;
      const far = distance(target, refForDist), use = min(limit, far);
      const share = far > 0 ? use / far : 0;
      const out = new Array(N);
      for (let i = 0; i < N; i++) {
        held[i] = refForDist[i] + share * (target[i] - refForDist[i]);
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
  { name: 'sanity_head_clone', MU_W: 0.33 },
  { name: 'direct_MU60', MU_W: 0.60 },
  { name: 'direct_MU80', MU_W: 0.80 },
  { name: 'direct_MU100', MU_W: 1.00 },
  { name: 'direct_MU100_T50', MU_W: 1.00, TRACKING: 50 },
  { name: 'direct_MU100_T20', MU_W: 1.00, TRACKING: 20 },
  { name: 'direct_MU100_T0_A14', MU_W: 1.00, TRACKING: 0, AIM: 0.14, PER_HOUR: 0.18 },
  { name: 'direct_MU100_T0_A16', MU_W: 1.00, TRACKING: 0, AIM: 0.16, PER_HOUR: 0.22 },
  { name: 'direct_MU85_T20_W150_H11', MU_W: 0.85, TRACKING: 20, WHOLE: 150, HORIZON: 11, AIM: 0.15, PER_HOUR: 0.20 },
  { name: 'direct_MU100_T0_W150_H11_PV-05', MU_W: 1.00, TRACKING: 0, WHOLE: 150, HORIZON: 11, AIM: 0.15, PER_HOUR: 0.20, P_VOL: -0.5 },
  { name: 'direct_MU85_T0_W155_H115_F08_PV-04', MU_W: 0.85, TRACKING: 0, WHOLE: 155, HORIZON: 11.5, FACTOR: 0.80, AIM: 0.16, PER_HOUR: 0.22, P_VOL: -0.4 },
  { name: 'direct_MU100_T0_W160_H11_F08_C25_U22', MU_W: 1.00, TRACKING: 0, WHOLE: 160, HORIZON: 11, FACTOR: 0.80, CONT_W: 0.25, UNWIND_W: 0.22, AIM: 0.16, PER_HOUR: 0.22, P_VOL: -0.4 },
  // Also test limiting directly against headBook while using reconcile's full signal & cov!
  { name: 'headLim_MU80_T0_W155_H115_PV-04', MU_W: 0.80, TRACKING: 0, WHOLE: 155, HORIZON: 11.5, FACTOR: 0.72, AIM: 0.092, PER_HOUR: 0.097, EARLY_RATE: 0.11, P_VOL: -0.4, ANCHOR_HEAD: true, LIMIT_HEAD: true },
  { name: 'headLim_MU65_T0_W160_H11_C28_U24', MU_W: 0.65, TRACKING: 0, WHOLE: 160, HORIZON: 11.0, FACTOR: 0.72, CONT_W: 0.28, UNWIND_W: 0.24, AIM: 0.092, PER_HOUR: 0.097, EARLY_RATE: 0.11, P_VOL: -0.4, ANCHOR_HEAD: true, LIMIT_HEAD: true },
];

const results = configs.map(evalDirectReconcile);
results.sort((a, b) => b.delta - a.delta);
console.log(JSON.stringify({ recSec, totalSec: ((Date.now() - t0) / 1000).toFixed(1), results }, null, 2));
