import path from 'node:path';
import { readSamples } from './tools/backtest.mjs';
import { booksOf, collectDecisions, judgePaths } from './tools/engine.mjs';
import { createStrategy } from './strategy/index.js';
import { distance, grossOf } from './strategy/descent.js';
import { SYMBOLS } from './strategy/universe.js';

const { abs, exp, log, max, min, pow, sign, sqrt, tanh, trunc } = Math;
const N = SYMBOLS.length;
const GRID = 1e6;
const MEGA = [0, 2, 5, 6], MEME = [1, 3, 4, 7];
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
  pull -= 2 * c1; if (pull <= q1) return k1;
  const q2 = q * k2;
  if (pull <= q2) return pull / q;
  pull -= 2 * c2; if (pull <= q2) return k2;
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
    if (fits(w)) high = price; else low = price;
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
    HORIZON = 10.5,
    FACTOR = 0.72,
    IMPACT = 140,
    CONT_W = 0.30,
    UNWIND_W = 0.25,
    W_ENS = 0.50,
    P_VOL = -0.40,
    CONST_P = 0.00020,
    CONF_GATE = 1.5,
    SNR_TILT = 0.30,
    CLUSTER_K = 0.08,
    AIM = 0.094,
    PER_HOUR = 0.112,
    EARLY_RATE = 0.135,
    ADVANCE = 3.0,
    REPAY = 300,
    STEP = 0.50,
    PACE_K = 1.8,
    HIST = 80,
    // Nonlinear compression & dynamic move throttle:
    TANH_Z = 0.0,       // >0: compress zMu via TANH_Z * tanh(zMu / TANH_Z)
    SOFT_DEAD = 0.0,    // >0: suppress tiny zMu below threshold
    SNR_THR_P = 0.0,    // >0: lower distance price when mean |zMu| is high
    PAIR_THR_P = 0.0,   // >0: lower distance price when pair (2,5) aligns with mu
    HOLD_THR_P = 0.0,   // >0: throttle move when pHeld already aligns with book
    ALPHA_HEAD = 0.0,   // 0..0.4: blend headBook with zero/sign-aligned anchor
    MU_SIGN_BOOST = 0.0,// >0: boost a[i] when mu[i] and ens[i] agree in sign
    VOL_REL_P = 0.0,    // scale priceVec by (costs/0.005)^VOL_REL_P
  } = cfg;

  const candBooks = [];
  for (let p = 0; p < markets.length; p++) {
    const mkt = markets[p];
    const { answers: headAns, pathTrace } = traces[p];
    const candAns = new Array(headAns.length);

    const pHeld = new Float64Array(N), pBook = new Float64Array(N), pPrevBook = new Float64Array(N);
    const pFlow = new Float64Array(N), pTrade = new Float64Array(N);
    const pA = new Float64Array(N), pQ = new Float64Array(N * N), pNoise = new Float64Array(N), pPriceVec = new Float64Array(N);
    const pProblem = { Q: pQ, a: pA, held: pHeld, trade: pTrade, book: pBook };

    let hours = 0, spent = 0;
    for (let t = 0; t < pathTrace.length; t++) {
      const tr = pathTrace[t];
      if (!tr) { candAns[t] = headAns[t]; continue; }
      for (let i = 0; i < N; i++) pBook[i] = (1 - ALPHA_HEAD) * tr.book[i];
      if (hours === 0) for (let i = 0; i < N; i++) pHeld[i] = 0.4 * pBook[i];

      const mktVar = FACTOR * tr.mktP;
      const horizon = max(1, min(hours === 0 ? 0.75 * HORIZON : HORIZON, 504 - hours));
      let conflict = 0, snrSum = 0, alignCnt = 0;

      for (let i = 0; i < N; i++) {
        const b2 = tr.beta[i] * tr.beta[i], sys = mktVar * b2;
        pNoise[i] = 1.32 * tr.varP[i] + 0.15 * sys;
        const sdI = sqrt(max(1e-10, pNoise[i]));
        let muBlend = (1 - W_ENS) * tr.mu[i] + W_ENS * tr.ens[i];
        let zMu = muBlend / sdI;
        if (SOFT_DEAD > 0 && abs(zMu) < SOFT_DEAD) zMu *= (abs(zMu) / SOFT_DEAD) ** 2;
        if (TANH_Z > 0) zMu = TANH_Z * tanh(zMu / TANH_Z);
        muBlend = zMu * sdI;
        if (MU_SIGN_BOOST > 0 && tr.mu[i] * tr.ens[i] > 0) muBlend *= (1 + MU_SIGN_BOOST);

        const ownV = 0.55 * tr.tideOwn[i] + 0.45 * tr.ownOwn[i], sig = sqrt(max(1e-10, ownV));
        const snrBoost = SNR_TILT === 0 ? 1 : exp(SNR_TILT * min(1.5, max(-0.5, abs(zMu) - 0.3)));
        pA[i] = snrBoost * muBlend + 0.5 * (pNoise[i] + sys);
        pTrade[i] = tr.costs[i] / horizon;

        const change = hours === 0 ? 0 : pBook[i] - pPrevBook[i];
        pFlow[i] = 0.8 * pFlow[i] + change; pPrevBook[i] = pBook[i];
        const sc = max(0.01, min(0.1, 0.0002 / sig));
        const ahead = pBook[i] - 0.9 * pHeld[i] + 2.4 * pFlow[i];
        const support = max(-1.6, min(1.6, (sign(pHeld[i]) * pA[i] / sig - 0.09) / 0.16));
        const unwind = max(0.2, min(2, 1 + 0.58 * support));
        pA[i] += pTrade[i] * (CONT_W * tanh(ahead / (0.75 * sc)) - UNWIND_W * unwind * tanh(pHeld[i] / sc));
        if (abs(pBook[i]) > 0.02 && sign(pBook[i]) * zMu < 0) conflict += abs(pBook[i]) * min(3, abs(zMu));
        snrSum += abs(zMu) / N;
        if (pHeld[i] * pBook[i] > 0 && abs(pHeld[i] - pBook[i]) < 0.03) alignCnt++;
      }

      const pairCov = 0.75 * tr.pairLink * sqrt(pNoise[2] * pNoise[5]);
      for (let i = 0; i < N; i++) {
        const row = i * N;
        for (let j = 0; j < N; j++) {
          let spec = i === j ? pNoise[i] : ((i === 2 && j === 5) || (i === 5 && j === 2) ? pairCov : 0);
          if (i !== j && CLUSTER_K !== 0) {
            const sPair = sqrt(pNoise[i] * pNoise[j]);
            if (MEGA.includes(i) && MEGA.includes(j)) spec += CLUSTER_K * sPair;
            else if (MEME.includes(i) && MEME.includes(j)) spec -= CLUSTER_K * sPair;
          }
          const shared = mktVar * tr.beta[i] * tr.beta[j];
          const imp = i === j ? IMPACT * pNoise[i] : 0;
          pQ[row + j] = WHOLE * (spec + shared) + imp;
          pA[i] += imp * pHeld[j];
        }
      }

      const n = hours + 1, room = EARLY_RATE * hours + 2.5 - spent;
      const credit = ADVANCE * max(0, 1 - (n / REPAY) ** 3);
      const available = PER_HOUR * n + credit - spent;
      const limit = min(STEP, max(0, min(available, room + EARLY_RATE)));
      const reserve = max(0, min(room, 2 * available));
      const premium = 1 + 1.3 * exp(-reserve / 0.95);
      const pace = (HIST * AIM + spent) / (HIST + hours);
      const snrGate = SNR_THR_P === 0 ? 1 : exp(-SNR_THR_P * max(-1.5, min(1.5, snrSum - 0.6)));
      const pairGate = PAIR_THR_P === 0 ? 1 : exp(-PAIR_THR_P * min(2, abs(tr.pairLink) * 2));
      const holdGate = HOLD_THR_P === 0 ? 1 : exp(HOLD_THR_P * max(0, alignCnt - 3));
      const baseP = CONST_P * exp(max(-2.5, min(3.5, PACE_K * (pace / AIM - 1)))) * premium * exp(-CONF_GATE * min(2.5, conflict)) * snrGate * pairGate * holdGate;
      for (let i = 0; i < N; i++) {
        const totSd = sqrt(pNoise[i] + mktVar * tr.beta[i] * tr.beta[i]);
        const rMult = VOL_REL_P === 0 ? 1 : max(0.3, min(3, pow(tr.costs[i] / 0.005, VOL_REL_P)));
        pPriceVec[i] = baseP * max(0.2, min(5, pow(totSd / 0.0085, P_VOL))) * rMult;
      }
      const wNext = pHeld.slice();
      cheapestExact(wNext, (more) => settleVec(wNext, pProblem, pPriceVec, more), (x) => distance(x, pBook) <= limit);
      const target = grossOf(wNext) <= 1 ? wNext : pBook;
      const far = distance(target, pBook), use = min(limit, far), share = far > 0 ? use / far : 0;
      const out = new Array(N);
      for (let i = 0; i < N; i++) {
        pHeld[i] = pBook[i] + share * (target[i] - pBook[i]);
        out[i] = trunc(pHeld[i] * GRID);
      }
      spent += use; hours++;
      candAns[t] = out;
    }
    candBooks.push(booksOf(mkt, candAns));
  }

  const j = judgePaths(markets, headBooks, candBooks, { maxMove: 0.10 });
  const evenIdx = markets.map((_, i) => i).filter((i) => i % 2 === 0);
  const oddIdx = markets.map((_, i) => i).filter((i) => i % 2 === 1);
  const jE = judgePaths(evenIdx.map((i) => markets[i]), evenIdx.map((i) => headBooks[i]), evenIdx.map((i) => candBooks[i]), { maxMove: 0.10 });
  const jO = judgePaths(oddIdx.map((i) => markets[i]), oddIdx.map((i) => headBooks[i]), oddIdx.map((i) => candBooks[i]), { maxMove: 0.10 });
  return {
    name,
    delta: +j.test.delta.toFixed(3),
    se: +j.test.se.toFixed(3),
    d2x: +j.costs.delta_stress.toFixed(3),
    move: +j.move.moved.toFixed(4),
    gross: +j.arms.candidate.mean_gross.toFixed(3),
    turnR: +j.costs.turnover_ratio.toFixed(3),
    even: +jE.test.delta.toFixed(3),
    evMove: +jE.move.moved.toFixed(4),
    ev2x: +jE.costs.delta_stress.toFixed(3),
    odd: +jO.test.delta.toFixed(3),
    od2x: +jO.costs.delta_stress.toFixed(3),
  };
}

const configs = [
  { name: 'base_pair' },
  { name: 'TZ_12', TANH_Z: 1.2 },
  { name: 'TZ_08', TANH_Z: 0.8 },
  { name: 'SD_035', SOFT_DEAD: 0.35 },
  { name: 'SD_06', SOFT_DEAD: 0.60 },
  { name: 'MSB_02', MU_SIGN_BOOST: 0.20 },
  { name: 'MSB_-02', MU_SIGN_BOOST: -0.20 },
  { name: 'STP_10', SNR_THR_P: 1.0 },
  { name: 'PTP_10', PAIR_THR_P: 1.0 },
  { name: 'HTP_02', HOLD_THR_P: 0.20 },
  { name: 'AH_01', ALPHA_HEAD: 0.10 },
  { name: 'AH_02', ALPHA_HEAD: 0.20 },
  { name: 'VRP_-05', VOL_REL_P: -0.5 },
  { name: 'TZ10_MSB02_A88', TANH_Z: 1.0, MU_SIGN_BOOST: 0.2, AIM: 0.088, PER_HOUR: 0.104 },
  { name: 'TZ10_VRP-05_A88', TANH_Z: 1.0, VOL_REL_P: -0.5, AIM: 0.088, PER_HOUR: 0.104 },
  { name: 'SD05_MSB02_HTP02_A88', SOFT_DEAD: 0.5, MU_SIGN_BOOST: 0.2, HOLD_THR_P: 0.2, AIM: 0.088, PER_HOUR: 0.104 },
];

const results = configs.map(evalConfig);
results.sort((a, b) => b.delta - a.delta);
console.log(JSON.stringify({ recSec, totalSec: ((Date.now() - t0) / 1000).toFixed(1), results }, null, 2));
