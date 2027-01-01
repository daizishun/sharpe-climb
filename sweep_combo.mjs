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

function corr(x, y) {
  let sx = 0, sy = 0, sxx = 0, syy = 0, sxy = 0, n = x.length;
  for (let i = 0; i < n; i++) {
    sx += x[i]; sy += y[i]; sxx += x[i] * x[i]; syy += y[i] * y[i]; sxy += x[i] * y[i];
  }
  const vx = sxx - (sx * sx) / n, vy = syy - (sy * sy) / n;
  return vx > 1e-18 && vy > 1e-18 ? (sxy - (sx * sy) / n) / sqrt(vx * vy) : 0;
}

function residCorr(x, y, z) {
  let sz = 0, szz = 0, sx = 0, sy = 0, sxz = 0, syz = 0, n = x.length;
  for (let i = 0; i < n; i++) {
    sz += z[i]; szz += z[i] * z[i]; sx += x[i]; sy += y[i]; sxz += x[i] * z[i]; syz += y[i] * z[i];
  }
  const vz = szz - (sz * sz) / n;
  const bx = vz > 1e-18 ? (sxz - (sx * sz) / n) / vz : 0;
  const by = vz > 1e-18 ? (syz - (sy * sz) / n) / vz : 0;
  const ax = sx / n - bx * (sz / n), ay = sy / n - by * (sz / n);
  const rx = new Float64Array(n), ry = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    rx[i] = x[i] - (ax + bx * z[i]);
    ry[i] = y[i] - (ay + by * z[i]);
  }
  return corr(rx, ry);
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

// Part 1: Cache traces + scan extra causal signals
const t0 = Date.now();
const headBooks = [];
const traces = [];
const extraNames = [
  'gap_co_1', 'gap_co_6', 'ret_oc_1', 'ret_1h', 'ret_3h', 'ret_6h',
  'ret_48h', 'ret_168h', 'mu_div_sd', 'mu_tanh', 'ens_minus_mu', 'hl_ratio', 'fill_cnt'
];
const extraIC = Object.fromEntries(extraNames.map((k) => [k, []]));

for (let p = 0; p < markets.length; p++) {
  const mkt = markets[p];
  const strat = createStrategy();
  const tide = createTide();
  const readOwn = createOwnDrifts();
  const currents = createCurrents();
  const feat = createFeatState();
  const barsArr = new Array(N);
  const pathTrace = [];

  // Causal empirical 8x8 covariance tracker (EWMA half-life ~72h, decay 0.99)
  const covEmp = new Float64Array(N * N);
  const varCal = new Float64Array(N).fill(1);
  const prevC = new Float64Array(N), prevO = new Float64Array(N);
  const emaGap6 = new Float64Array(N), ema3 = new Float64Array(N), ema6 = new Float64Array(N);
  const ema48 = new Float64Array(N), ema168 = new Float64Array(N);
  let barIdx = 0;

  const capExtras = [];

  const answers = collectDecisions(() => ({
    onBar(hour) {
      const headRef = strat.onBar(hour) || {};
      const costs = new Float64Array(N);
      const rOO = new Float64Array(N), rCC = new Float64Array(N), gapCO = new Float64Array(N), rOC = new Float64Array(N), hl = new Float64Array(N);
      for (let i = 0; i < N; i++) {
        barsArr[i] = hour.bars[SYMBOLS[i]];
        costs[i] = estimateCost(SYMBOLS[i], barsArr[i]);
        const lo = log(barsArr[i].o), lc = log(barsArr[i].c);
        rOO[i] = barIdx > 0 ? lo - prevO[i] : 0;
        rCC[i] = barIdx > 0 ? lc - prevC[i] : 0;
        gapCO[i] = barIdx > 0 ? lo - prevC[i] : 0;
        rOC[i] = lc - lo;
        hl[i] = log(barsArr[i].h / barsArr[i].l);
        emaGap6[i] = 0.85 * emaGap6[i] + 0.15 * gapCO[i];
        ema3[i] = 0.72 * ema3[i] + 0.28 * rCC[i];
        ema6[i] = 0.85 * ema6[i] + 0.15 * rCC[i];
        ema48[i] = 0.98 * ema48[i] + 0.02 * rCC[i];
        ema168[i] = 0.994 * ema168[i] + 0.006 * rCC[i];
        prevO[i] = lo; prevC[i] = lc;
      }

      if (barIdx > 0) {
        // Clip returns at 4% to keep empirical covariance robust
        const rc = new Float64Array(N);
        for (let i = 0; i < N; i++) rc[i] = max(-0.04, min(0.04, rOO[i]));
        const alpha = barIdx < 24 ? 1 / barIdx : 0.014;
        for (let i = 0; i < N; i++) {
          const row = i * N;
          for (let j = 0; j < N; j++) {
            covEmp[row + j] += alpha * (rc[i] * rc[j] - covEmp[row + j]);
          }
        }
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
        // Update causal per-symbol varCal using realized rCC^2 vs pred.varP + mktP*b^2
        if (barIdx > 10) {
          for (let i = 0; i < N; i++) {
            const predTot = max(1e-8, 1.32 * pred.varP[i] + 0.92 * pred.mktP * pred.beta[i] * pred.beta[i]);
            const rat = min(5, (rOO[i] * rOO[i]) / predTot);
            varCal[i] = 0.985 * varCal[i] + 0.015 * rat;
          }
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
          ownOwn: Float64Array.from(own.own),
          covEmp: Float64Array.from(covEmp),
          varCal: Float64Array.from(varCal),
        });
        capExtras.push({
          openP: Float64Array.from(barsArr, (b) => b.o),
          mu: Float64Array.from(pred.mu),
          sigs: {
            gap_co_1: gapCO, gap_co_6: Float64Array.from(emaGap6), ret_oc_1: rOC,
            ret_1h: rCC, ret_3h: Float64Array.from(ema3), ret_6h: Float64Array.from(ema6),
            ret_48h: Float64Array.from(ema48), ret_168h: Float64Array.from(ema168),
            mu_div_sd: Float64Array.from({ length: N }, (_, i) => pred.mu[i] / sqrt(max(1e-10, pred.varP[i]))),
            mu_tanh: Float64Array.from({ length: N }, (_, i) => tanh(pred.mu[i] / (0.002 + sqrt(max(1e-10, pred.varP[i])) * 0.2))),
            ens_minus_mu: Float64Array.from({ length: N }, (_, i) => ens[i] - pred.mu[i]),
            hl_ratio: hl,
            fill_cnt: Float64Array.from(barsArr, (b) => b.filled ? 1 : 0),
          },
        });
      } else {
        pathTrace.push(null);
      }
      barIdx++;
      return headRef;
    },
  }), mkt);

  // Compute residual ICs vs pred.mu for extra features
  const xs = Object.fromEntries(extraNames.map((k) => [k, []]));
  const mus = [], ys = [];
  for (let idx = 0; idx < capExtras.length - 2; idx++) {
    const cur = capExtras[idx], h1 = capExtras[idx + 1], h2 = capExtras[idx + 2];
    let rM = 0, muM = 0;
    const rN = new Float64Array(N);
    for (let i = 0; i < N; i++) {
      rN[i] = log(h2.openP[i] / h1.openP[i]);
      rM += rN[i] / N; muM += cur.mu[i] / N;
    }
    for (let i = 0; i < N; i++) { ys.push(rN[i] - rM); mus.push(cur.mu[i] - muM); }
    for (const k of extraNames) {
      let m = 0; for (let i = 0; i < N; i++) m += cur.sigs[k][i] / N;
      for (let i = 0; i < N; i++) xs[k].push(cur.sigs[k][i] - m);
    }
  }
  for (const k of extraNames) extraIC[k].push(residCorr(xs[k], ys, mus));

  headBooks.push(booksOf(mkt, answers));
  traces.push({ answers, pathTrace });
}
const recSec = ((Date.now() - t0) / 1000).toFixed(1);

const icReport = {};
for (const k of extraNames) {
  const arr = extraIC[k], n = arr.length;
  const mean = arr.reduce((a, b) => a + b, 0) / n;
  const v = arr.reduce((a, b) => a + (b - mean) ** 2, 0) / (n - 1);
  icReport[k] = { vs_mu: +mean.toFixed(4), t: +(mean / sqrt(v / n)).toFixed(2) };
}

function evalConfig(cfg) {
  const {
    name,
    WHOLE = 165,
    HORIZON = 11.0,
    FACTOR = 0.72,
    IMPACT = 120,
    RATE = 0.0012,
    AIM = 0.092,
    PER_HOUR = 0.097,
    EARLY_RATE = 0.11,
    ADVANCE = 1.2,
    REPAY = 240,
    STEP = 0.35,
    VAR_MULT = 1.32,
    CONT_W = 0.30,
    UNWIND_W = 0.25,
    W_ENS = 0.35,
    P_VOL = -0.4,
    PACE_K = 3.0,
    BASE_MULT = 1.2,
    EMP_COV = 0.0,
    VCAL_W = 0.0,
    SHRINK_PAIR = 0.75,
    MU_CLIP = 0.0,
    GROSS_PEN = 0.0,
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
        const calMult = VCAL_W === 0 ? 1 : (1 - VCAL_W) + VCAL_W * max(0.5, min(2.0, tr.varCal[i]));
        noise[i] = (VAR_MULT * tr.varP[i] + 0.15 * sys) * calMult;
        let muI = tr.mu[i];
        if (MU_CLIP > 0) {
          const s = sqrt(noise[i]);
          muI = s * MU_CLIP * tanh(muI / (s * MU_CLIP));
        }
        const muBlend = (1 - W_ENS) * muI + W_ENS * tr.ens[i];
        const ownV = 0.55 * tr.tideOwn[i] + 0.45 * tr.ownOwn[i];
        const sig = sqrt(max(1e-10, ownV));
        a[i] = muBlend + 0.5 * (noise[i] + sys);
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

      const pairCov = SHRINK_PAIR * tr.pairLink * sqrt(noise[2] * noise[5]);
      for (let i = 0; i < N; i++) {
        const row = i * N;
        for (let j = 0; j < N; j++) {
          const spec = i === j ? noise[i] : ((i === 2 && j === 5) || (i === 5 && j === 2) ? pairCov : 0);
          const shared = mktVar * tr.beta[i] * tr.beta[j];
          const modCov = spec + shared;
          const covIJ = EMP_COV === 0 ? modCov : (1 - EMP_COV) * modCov + EMP_COV * tr.covEmp[row + j];
          const imp = i === j ? IMPACT * noise[i] : 0;
          Q[row + j] = WHOLE * covIJ + imp;
          a[i] += imp * held[j];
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
    t256: +((d1 - 1.0) / (j.test.se / Math.sqrt(8))).toFixed(2),
    grossD: +(2 * d1 - d2).toFixed(3),
    d2x: +d2.toFixed(3),
    move: +j.move.moved.toFixed(4),
    gross: +j.arms.candidate.mean_gross.toFixed(3),
    turnR: +j.costs.turnover_ratio.toFixed(3),
    even: +jE.test.delta.toFixed(3),
    odd: +jO.test.delta.toFixed(3),
    f16: +jF.test.delta.toFixed(3),
    l16: +jL.test.delta.toFixed(3),
  };
}

const configs = [
  { name: 'base_H11_I120' },
  { name: 'EMP_COV_15', EMP_COV: 0.15 },
  { name: 'EMP_COV_30', EMP_COV: 0.30 },
  { name: 'EMP_COV_50', EMP_COV: 0.50 },
  { name: 'VCAL_30', VCAL_W: 0.30 },
  { name: 'VCAL_60', VCAL_W: 0.60 },
  { name: 'EMP30_VCAL30', EMP_COV: 0.30, VCAL_W: 0.30 },
  { name: 'PAIR_10', SHRINK_PAIR: 1.0 },
  { name: 'MU_CLIP_04', MU_CLIP: 0.4 },
  { name: 'MU_CLIP_06', MU_CLIP: 0.6 },
  { name: 'AIM95_PH99', AIM: 0.095, PER_HOUR: 0.099 },
  { name: 'AIM95_PH99_I100_H11', AIM: 0.095, PER_HOUR: 0.099, IMPACT: 100, HORIZON: 11.0 },
  { name: 'AIM95_PH99_EMP25_I100', AIM: 0.095, PER_HOUR: 0.099, EMP_COV: 0.25, IMPACT: 100 },
  { name: 'W155_I100_H108_E35', WHOLE: 155, IMPACT: 100, HORIZON: 10.8, W_ENS: 0.35 },
  { name: 'W175_I100_H108_E35', WHOLE: 175, IMPACT: 100, HORIZON: 10.8, W_ENS: 0.35 },
  { name: 'W165_I100_H108_E35_PV-05', WHOLE: 165, IMPACT: 100, HORIZON: 10.8, W_ENS: 0.35, P_VOL: -0.5 },
];

const results = configs.map(evalConfig);
results.sort((a, b) => b.delta - a.delta);
console.log(JSON.stringify({ recSec, totalSec: ((Date.now() - t0) / 1000).toFixed(1), icReport, results }, null, 2));
