import path from 'node:path';
import { readSamples } from './tools/backtest.mjs';
import { booksOf, collectDecisions, judgePaths } from './tools/engine.mjs';
import { createStrategy } from './strategy/index.js';
import { distance, grossOf } from './strategy/descent.js';
import { SYMBOLS } from './strategy/universe.js';

const { abs, exp, log, max, min, pow, sign, sqrt, tanh, trunc } = Math;
const N = SYMBOLS.length;
const GRID = 1e6;
const root = import.meta.dirname;
const markets = readSamples(path.join(root, 'data/samples'));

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

const t0 = Date.now();
const headBooks = [];
const traces = [];

for (let p = 0; p < markets.length; p++) {
  const mkt = markets[p];
  const strat = createStrategy();
  const pathTrace = [];
  let cap = null;
  globalThis.__captureHook = (obj) => { cap = obj; };

  const answers = collectDecisions(() => ({
    onBar(hour) {
      cap = null;
      const headRef = strat.onBar(hour) || {};
      if (cap) {
        const headBook = new Float64Array(N);
        for (let i = 0; i < N; i++) headBook[i] = headRef[SYMBOLS[i]] || 0;
        const ens = new Float64Array(N);
        for (let i = 0; i < N; i++) {
          ens[i] = 0.34 * cap.tide.drift[i] + 0.40 * cap.currents.drift[i] + 0.26 * cap.own.nextDrift[i];
        }
        pathTrace.push({
          book: headBook,
          costs: Float64Array.from(cap.costs),
          mu: Float64Array.from(cap.pred.mu),
          ens,
          varP: Float64Array.from(cap.pred.varP),
          mktP: cap.pred.mktP,
          beta: Float64Array.from(cap.pred.beta),
          pairLink: cap.pred.pairLink,
          tideOwn: Float64Array.from(cap.tide.own),
          ownOwn: Float64Array.from(cap.own.own),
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

function evalConfig(cfg) {
  const {
    name,
    WHOLE = 185,
    HORIZON = 11.0,
    FACTOR = 0.72,
    IMPACT = 100,
    CONT_W = 0.30,
    UNWIND_W = 0.25,
    W_ENS = 0.35,
    P_VOL = -0.40,
    CONST_P = 0.00020,
    CONF_GATE = 1.5,
    AIM = 0.092,
    PER_HOUR = 0.11,
    EARLY_RATE = 0.13,
    ADVANCE = 3.0,
    REPAY = 300,
    STEP = 0.50,
    PACE_K = 1.8,
    HIST = 80,
    // New levers to break 1.35:
    ALPHA_MU = 1.0,      // scale mu+ens before QP
    PREM_AMP = 1.3,      // reserve premium amplitude
    HOLD_BLEND = 0.4,    // initial held fraction
    VAR_CAP_M = 1.32,    // varP multiplier
    SYS_CAP_M = 0.15,    // sys in noise
    JENSEN_M = 0.5,      // jensen multiplier
    PAIR_M = 0.75,       // pairLink multiplier
    PAIR_ALL = false,    // add negative meme-pair & positive mega-pair shrinkage
    MU_SNR_TILT = 0.0,   // boost alpha where |mu|/sd is high
    HEAD_DECAY = 0.0,    // gently pull book toward 0 when over-exposed
    COST_POW = 0.0,      // trade[i] *= (costs/0.005)^COST_POW
    SIG_POWER = 0.0,     // priceVec[i] *= (mu/sd)^SIG_POWER
    BUDGET_MODE = 'pace',// 'pace' | 'front' | 'back'
    MAX_MOVE = 0.10,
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
      for (let i = 0; i < N; i++) {
        book[i] = HEAD_DECAY === 0 ? tr.book[i] : tr.book[i] * (1 - HEAD_DECAY * max(0, grossOf(tr.book) - 0.75));
      }
      if (hours === 0) for (let i = 0; i < N; i++) held[i] = HOLD_BLEND * book[i];

      const mktVar = FACTOR * tr.mktP;
      const horizon = max(1, min(hours === 0 ? 0.75 * HORIZON : HORIZON, 504 - hours));
      let conflict = 0;
      for (let i = 0; i < N; i++) {
        const b2 = tr.beta[i] * tr.beta[i];
        const sys = mktVar * b2;
        noise[i] = VAR_CAP_M * tr.varP[i] + SYS_CAP_M * sys;
        const ensI = tr.ens[i];
        const muBlend = (1 - W_ENS) * tr.mu[i] + W_ENS * ensI;
        const ownV = 0.55 * tr.tideOwn[i] + 0.45 * tr.ownOwn[i];
        const sig = sqrt(max(1e-10, ownV));
        const zMu = muBlend / sqrt(max(1e-10, noise[i]));
        const snrBoost = MU_SNR_TILT === 0 ? 1 : exp(MU_SNR_TILT * min(1.5, max(-0.5, abs(zMu) - 0.3)));
        a[i] = ALPHA_MU * snrBoost * muBlend + JENSEN_M * (noise[i] + sys);
        const cMult = COST_POW === 0 ? 1 : max(0.3, min(3, pow(tr.costs[i] / 0.005, COST_POW)));
        trade[i] = (tr.costs[i] / horizon) * cMult;

        const change = hours === 0 ? 0 : book[i] - prevBook[i];
        flow[i] = 0.8 * flow[i] + change;
        prevBook[i] = book[i];
        const sc = max(0.01, min(0.1, 0.0002 / sig));
        const ahead = book[i] - 0.9 * held[i] + 2.4 * flow[i];
        const support = max(-1.6, min(1.6, (sign(held[i]) * a[i] / sig - 0.09) / 0.16));
        const unwind = max(0.2, min(2, 1 + 0.58 * support));
        a[i] += trade[i] * (CONT_W * tanh(ahead / (0.75 * sc)) - UNWIND_W * unwind * tanh(held[i] / sc));

        if (abs(book[i]) > 0.02 && sign(book[i]) * zMu < 0) conflict += abs(book[i]) * min(3, abs(zMu));
      }

      const pairCov = PAIR_M * tr.pairLink * sqrt(noise[2] * noise[5]);
      for (let i = 0; i < N; i++) {
        const row = i * N;
        for (let j = 0; j < N; j++) {
          let spec = i === j ? noise[i] : ((i === 2 && j === 5) || (i === 5 && j === 2) ? pairCov : 0);
          if (PAIR_ALL && i !== j) {
            const sPair = sqrt(noise[i] * noise[j]);
            // Mega cap positive cluster (0,2,5,6): gentle positive off-diag
            const mega = [0, 2, 5, 6];
            const meme = [1, 3, 4, 7];
            if (mega.includes(i) && mega.includes(j)) spec += 0.08 * sPair;
            else if (meme.includes(i) && meme.includes(j)) spec -= 0.08 * sPair;
          }
          const shared = mktVar * tr.beta[i] * tr.beta[j];
          const imp = i === j ? IMPACT * noise[i] : 0;
          Q[row + j] = WHOLE * (spec + shared) + imp;
          a[i] += imp * held[j];
        }
      }

      const n = hours + 1;
      const effAim = BUDGET_MODE === 'front' ? (hours < 252 ? AIM * 1.15 : AIM * 0.85)
        : BUDGET_MODE === 'back' ? (hours < 252 ? AIM * 0.85 : AIM * 1.15) : AIM;
      const room = EARLY_RATE * hours + 2.5 - spent;
      const credit = ADVANCE * max(0, 1 - (n / REPAY) ** 3);
      const available = PER_HOUR * n + credit - spent;
      const limit = min(STEP, max(0, min(available, room + EARLY_RATE)));
      const reserve = max(0, min(room, 2 * available));
      const premium = 1 + PREM_AMP * exp(-reserve / 0.95);
      const pace = (HIST * effAim + spent) / (HIST + hours);
      const confGate = exp(-CONF_GATE * min(2.5, conflict));
      const baseP = CONST_P * exp(max(-2.5, min(3.5, PACE_K * (pace / effAim - 1)))) * premium * confGate;

      for (let i = 0; i < N; i++) {
        const totSd = sqrt(noise[i] + mktVar * tr.beta[i] * tr.beta[i]);
        const vMult = P_VOL === 0 ? 1 : max(0.2, min(5, pow(totSd / 0.0085, P_VOL)));
        const snr = abs(a[i]) / max(1e-6, totSd);
        const sMult = SIG_POWER === 0 ? 1 : max(0.3, min(3, pow(max(0.05, snr) / 0.25, SIG_POWER)));
        priceVec[i] = baseP * vMult * sMult;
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

  const j = judgePaths(markets, headBooks, candBooks, { maxMove: MAX_MOVE });
  const evenIdx = markets.map((_, i) => i).filter((i) => i % 2 === 0);
  const oddIdx = markets.map((_, i) => i).filter((i) => i % 2 === 1);
  const jE = judgePaths(evenIdx.map((i) => markets[i]), evenIdx.map((i) => headBooks[i]), evenIdx.map((i) => candBooks[i]), { maxMove: MAX_MOVE });
  const jO = judgePaths(oddIdx.map((i) => markets[i]), oddIdx.map((i) => headBooks[i]), oddIdx.map((i) => candBooks[i]), { maxMove: MAX_MOVE });
  const d1 = j.test.delta, d2 = j.costs.delta_stress;
  return {
    name,
    delta: +d1.toFixed(3),
    se: +j.test.se.toFixed(3),
    grossD: +(2 * d1 - d2).toFixed(3),
    d2x: +d2.toFixed(3),
    move: +j.move.moved.toFixed(4),
    gross: +j.arms.candidate.mean_gross.toFixed(3),
    turnR: +j.costs.turnover_ratio.toFixed(3),
    even: +jE.test.delta.toFixed(3),
    odd: +jO.test.delta.toFixed(3),
  };
}

const configs = [
  { name: 'ref_1104' },
  { name: 'AMU_125', ALPHA_MU: 1.25 },
  { name: 'AMU_150', ALPHA_MU: 1.50 },
  { name: 'AMU_200', ALPHA_MU: 2.00 },
  { name: 'SNR_TILT_03', MU_SNR_TILT: 0.3 },
  { name: 'SNR_TILT_06', MU_SNR_TILT: 0.6 },
  { name: 'PAIR_ALL_W185', PAIR_ALL: true },
  { name: 'PAIR_ALL_W220', PAIR_ALL: true, WHOLE: 220 },
  { name: 'SIG_P_-05', SIG_POWER: -0.5 },
  { name: 'SIG_P_-10', SIG_POWER: -1.0 },
  { name: 'BUD_FRONT', BUDGET_MODE: 'front' },
  { name: 'BUD_BACK', BUDGET_MODE: 'back' },
  { name: 'W220_I80_C38_U28', WHOLE: 220, IMPACT: 80, CONT_W: 0.38, UNWIND_W: 0.28 },
  { name: 'W250_I60_C42_U30', WHOLE: 250, IMPACT: 60, CONT_W: 0.42, UNWIND_W: 0.30 },
  { name: 'COST_POW_-04', COST_POW: -0.4 },
  { name: 'PREM_05_P14', PREM_AMP: 0.5, CONST_P: 0.00014 },
];

const results = configs.map(evalConfig);
results.sort((a, b) => b.delta - a.delta);
console.log(JSON.stringify({ recSec, totalSec: ((Date.now() - t0) / 1000).toFixed(1), results }, null, 2));
