import { cheapest, distance, grossOf, settleVec } from './descent.js';
import { SYMBOLS } from './universe.js';

const { abs, exp, log, max, min, pow, sign, sqrt, tanh, trunc } = Math;
const M = SYMBOLS.length;
const GRID = 1000000;

const WHOLE = 170, HORIZON = 11.0, FACTOR = 0.72, IMPACT = 120, COST_IMP = 0.5;
const CONT_W = 0.30, UNWIND_W = 0.25, W_ENS = 0.48, P_VOL = -0.40, P_BETA = -0.50;
const CONST_P = 0.000174, CONF_GATE = 1.5, SNR_TILT = 0.20, RES_GATE = 1.2, SYM_SNR_P = 0.6;
const AIM = 0.094, PER_HOUR = 0.112, EARLY_RATE = 0.132, PATH_VOL_NORM = 0.50;
const ADVANCE = 8.0, REPAY = 300, STEP = 0.80, PACE_K = 0.5, HIST = 80;
const W_MKT24 = 0.04, W_DEP12 = 0.03, W_DEPOC = 0.025, W_RNG = 0.025, JENSEN_K = 0.60;
const FLOW_DECAY = 0.65, PAIR_MULT = 1.25, PAIR_CAP = 0.95;

const clamp = (x, lo, hi) => max(lo, min(hi, x));
const vec = () => new Float64Array(M);

function syncCrossSection(st, headRef) {
  let m24 = 0, md12 = 0, mdoc12 = 0, mrng = 0;
  for (let i = 0; i < M; i++) {
    st.pBook[i] = headRef[SYMBOLS[i]] || 0;
    m24 += st.emaR24[i] / M;
    md12 += st.emaDep12[i] / M;
    mdoc12 += st.emaDepOC12[i] / M;
    st.dep12[i] = st.emaDep12[i];
    st.depOC12[i] = st.emaDepOC12[i];
    st.rngRat[i] = log(max(1e-6, st.emaRng6[i]) / max(1e-6, st.emaRng48[i]));
    mrng += st.rngRat[i] / M;
  }
  for (let i = 0; i < M; i++) {
    st.dep12[i] -= md12;
    st.depOC12[i] -= mdoc12;
    st.rngRat[i] -= mrng;
  }
  return m24;
}

function addFlowPressure(st, i, sig) {
  const bk = st.pBook[i], hd = st.pHeld[i];
  const delta = st.pHours === 0 ? 0 : bk - st.pPrevBook[i];
  st.pFlow[i] = FLOW_DECAY * st.pFlow[i] + delta;
  st.pPrevBook[i] = bk;
  const band = clamp(0.0002 / sig, 0.01, 0.1);
  const support = clamp((sign(hd) * st.pA[i] / sig - 0.09) / 0.16, -1.6, 1.6);
  const unwind = clamp(1 + 0.58 * support, 0.2, 2);
  const lead = bk - 0.9 * hd + 2.4 * st.pFlow[i];
  st.pA[i] += st.pTrade[i] * (CONT_W * tanh(lead / (0.75 * band)) - UNWIND_W * unwind * tanh(hd / band));
}

function buildDrift(st, pred, tide, own, currents, costs, mktVar, horizon, m24Sig) {
  let conflict = 0, resonance = 0;
  for (let i = 0; i < M; i++) {
    const b2 = pred.beta[i] * pred.beta[i], sys = mktVar * b2;
    st.pNoise[i] = 1.32 * pred.varP[i] + 0.15 * sys;
    const sdI = sqrt(max(1e-10, st.pNoise[i]));
    const ensI = 0.34 * tide.drift[i] + 0.40 * currents.drift[i] + 0.26 * own.nextDrift[i];
    const d12Sig = tanh(st.dep12[i] / 0.04);
    let mu = (1 - W_ENS) * pred.mu[i] + W_ENS * ensI;
    mu += (W_MKT24 * m24Sig * pred.beta[i] + W_DEP12 * d12Sig) * sdI;
    mu += (W_DEPOC * tanh(st.depOC12[i] / 0.03) + W_RNG * tanh(st.rngRat[i] / 0.4)) * sdI;
    if (m24Sig * d12Sig > 0) resonance += abs(m24Sig * d12Sig) / M;

    const zMu = mu / sdI;
    st.zArr[i] = abs(zMu);
    st.pA[i] = exp(SNR_TILT * clamp(st.zArr[i] - 0.3, -0.5, 1.5)) * mu + JENSEN_K * (st.pNoise[i] + sys);
    st.pTrade[i] = costs[i] / horizon;

    const sig = sqrt(max(1e-10, 0.55 * tide.own[i] + 0.45 * own.own[i]));
    addFlowPressure(st, i, sig);
    if (abs(st.pBook[i]) > 0.02 && sign(st.pBook[i]) * zMu < 0) conflict += abs(st.pBook[i]) * min(3, st.zArr[i]);
  }
  return { conflict, resonance };
}

function buildMatrix(st, pred, costs, mktVar) {
  const pairCov = min(PAIR_CAP, PAIR_MULT * pred.pairLink) * sqrt(st.pNoise[2] * st.pNoise[5]);
  for (let i = 0; i < M; i++) {
    const row = i * M;
    const impDiag = IMPACT * clamp(pow(costs[i] / 0.005, COST_IMP), 0.3, 3) * st.pNoise[i];
    for (let j = 0; j < M; j++) {
      let spec = 0;
      if (i === j) spec = st.pNoise[i];
      else if ((i === 2 && j === 5) || (i === 5 && j === 2)) spec = pairCov;
      const shared = mktVar * pred.beta[i] * pred.beta[j];
      const imp = i === j ? impDiag : 0;
      st.pQ[row + j] = WHOLE * (spec + shared) + imp;
      st.pA[i] += imp * st.pHeld[j];
    }
  }
}

function buildPrices(st, pred, mktVar, conflict, resonance) {
  const nextHr = st.pHours + 1;
  const earlyRoom = EARLY_RATE * st.pHours + 2.5 - st.pSpent;
  const allowance = PER_HOUR * nextHr + ADVANCE * max(0, 1 - (nextHr / REPAY) ** 3) - st.pSpent;
  const limit = min(STEP, max(0, min(allowance, earlyRoom + EARLY_RATE)));
  const premium = 1 + 1.3 * exp(-max(0, min(earlyRoom, 2 * allowance)) / 0.95);
  const paceRatio = ((HIST * AIM + st.pSpent) / (HIST + st.pHours)) / AIM - 1;
  const gates = exp(-CONF_GATE * min(2.5, conflict)) * exp(-RES_GATE * resonance * 3);
  const baseP = CONST_P * exp(clamp(PACE_K * paceRatio, -2.5, 3.5)) * premium * gates;
  const volRef = PATH_VOL_NORM * st.emaMktSd + (1 - PATH_VOL_NORM) * 0.0085;
  for (let i = 0; i < M; i++) {
    const totSd = sqrt(st.pNoise[i] + mktVar * pred.beta[i] * pred.beta[i]);
    const volM = clamp(pow(totSd / volRef, P_VOL), 0.2, 5);
    const snrM = exp(-SYM_SNR_P * clamp(st.zArr[i] - 0.30, -0.5, 1.5));
    const betaM = clamp(pow(max(0.2, pred.beta[i]), P_BETA), 0.25, 4.0);
    st.pPriceVec[i] = baseP * volM * snrM * betaM;
  }
  return limit;
}

function solveAndEmit(st, limit) {
  const wNext = st.pHeld.slice();
  cheapest(wNext, (more) => settleVec(wNext, st.pProblem, st.pPriceVec, more), (x) => distance(x, st.pBook) <= limit);
  const target = grossOf(wNext) <= 1 ? wNext : st.pBook;
  const far = distance(target, st.pBook);
  const use = min(limit, far);
  const share = far > 0 ? use / far : 0;
  const out = {};
  for (let i = 0; i < M; i++) {
    st.pHeld[i] = st.pBook[i] + share * (target[i] - st.pBook[i]);
    const units = trunc(st.pHeld[i] * GRID);
    if (units !== 0) out[SYMBOLS[i]] = units / GRID;
  }
  st.pSpent += use;
  st.pHours++;
  return out;
}

export function createOrthoStep() {
  const pHeld = vec(), pBook = vec(), pTrade = vec(), pA = vec(), pQ = new Float64Array(M * M);
  const st = {
    prevC: vec(), prevDep: vec(), emaR24: vec(), emaDep12: vec(), emaDepOC12: vec(),
    emaRng6: vec(), emaRng48: vec(), dep12: vec(), depOC12: vec(), rngRat: vec(),
    pHeld, pBook, pPrevBook: vec(), pFlow: vec(), pTrade, zArr: vec(),
    pA, pQ, pNoise: vec(), pPriceVec: vec(),
    pProblem: { Q: pQ, a: pA, held: pHeld, trade: pTrade, book: pBook },
    barIdx: 0, pHours: 0, pSpent: 0, pInit: false, emaMktSd: 0.0085,
  };

  function observe(hour) {
    for (let i = 0; i < M; i++) {
      const b = hour.bars[SYMBOLS[i]];
      const lc = log(b.c), d0 = log(max(1, b.c_depth[0])), do0 = log(max(1, b.o_depth[0]));
      const rng = log(max(1e-6, b.h / b.l));
      if (st.barIdx === 0) {
        st.emaRng6[i] = rng;
        st.emaRng48[i] = rng;
      } else {
        st.emaR24[i] = 0.96 * st.emaR24[i] + 0.04 * (lc - st.prevC[i]);
        st.emaDep12[i] = 0.92 * st.emaDep12[i] + 0.08 * (d0 - st.prevDep[i]);
        st.emaDepOC12[i] = 0.92 * st.emaDepOC12[i] + 0.08 * (d0 - do0);
        st.emaRng6[i] = 0.83 * st.emaRng6[i] + 0.17 * rng;
        st.emaRng48[i] = 0.98 * st.emaRng48[i] + 0.02 * rng;
      }
      st.prevC[i] = lc;
      st.prevDep[i] = d0;
    }
    st.barIdx++;
  }

  function step(headRef, pred, tide, own, currents, costs) {
    const m24 = syncCrossSection(st, headRef);
    if (!st.pInit) {
      for (let i = 0; i < M; i++) st.pHeld[i] = 0.4 * st.pBook[i];
      st.pInit = true;
    }
    const mktVar = FACTOR * pred.mktP;
    const horizon = max(1, min(st.pHours === 0 ? 0.75 * HORIZON : HORIZON, 504 - st.pHours));
    const mktSd = sqrt(max(1e-10, 0.72 * pred.mktP));
    st.emaMktSd = st.pHours === 0 ? mktSd : 0.985 * st.emaMktSd + 0.015 * mktSd;
    const m24Sig = tanh(m24 / (0.25 * mktSd));
    const { conflict, resonance } = buildDrift(st, pred, tide, own, currents, costs, mktVar, horizon, m24Sig);
    buildMatrix(st, pred, costs, mktVar);
    const limit = buildPrices(st, pred, mktVar, conflict, resonance);
    return solveAndEmit(st, limit);
  }

  return { observe, step };
}
