import fs from 'node:fs';
import path from 'node:path';
import { marketOfSample } from './tools/engine.mjs';
import { createStrategy } from './strategy/index.js';
import { createTide } from './strategy/tide.js';
import { createOwnDrift } from './strategy/own-drift.js';
import { createCurrents } from './strategy/currents.js';
import { createFeatState } from './strategy/feat-state.js';
import { SYMBOLS } from './strategy/universe.js';

const root = import.meta.dirname;
const sampleDir = path.join(root, 'data/samples');
const files = fs.readdirSync(sampleDir).filter((f) => f.endsWith('.json')).sort();
const N = SYMBOLS.length;

function corr(x, y) {
  let sx = 0, sy = 0, sxx = 0, syy = 0, sxy = 0, n = x.length;
  for (let i = 0; i < n; i++) {
    sx += x[i]; sy += y[i]; sxx += x[i] * x[i]; syy += y[i] * y[i]; sxy += x[i] * y[i];
  }
  const vx = sxx - (sx * sx) / n, vy = syy - (sy * sy) / n;
  return vx > 1e-18 && vy > 1e-18 ? (sxy - (sx * sy) / n) / Math.sqrt(vx * vy) : 0;
}

function residCorr(x, y, z) {
  // residualize both x and y on z (pooled)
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

// Track residual correlation matrix across 8 symbols
const pairXY = Array.from({ length: N }, () => new Float64Array(N));
const pairN = { count: 0 };

const sigNames = [
  'pred_mu', 'w_head', 'tide_drift', 'own_drift', 'curr_drift',
  'dep_240', 'dep_exp', 'dep_gap_cum', 'dep_step_cum', 'dep_o_minus_c',
  'cost_rel', 'clv_24', 'ret_oo_24', 'ret_cc_24', 'vol_rel_24'
];
const perPath = Object.fromEntries(sigNames.map((k) => [k, { raw: [], rMu: [], rW: [] }]));
let sampleBarKeys = null, sampleMeta = null;

// Variance accuracy stats
let varCount = 0, sumLogErr = 0, sumSqLogErr = 0, sumRealV = 0, sumPredV = 0;
let mktCount = 0, sumMktReal = 0, sumMktPred = 0;

for (let p = 0; p < files.length; p++) {
  const raw = JSON.parse(fs.readFileSync(path.join(sampleDir, files[p]), 'utf8'));
  const mkt = marketOfSample(raw);
  const hours = mkt.hours;
  if (p === 0) {
    sampleMeta = { nFiles: files.length, nHours: hours.length, start: mkt.start, keys: Object.keys(mkt) };
    sampleBarKeys = Object.keys(hours[0].bars[SYMBOLS[0]]);
  }
  const strat = createStrategy();
  const tide = createTide();
  const own = createOwnDrift();
  const currents = createCurrents();
  const feat = createFeatState();

  const xs = Object.fromEntries(sigNames.map((k) => [k, []]));
  const ys = [];

  // causal trackers
  const ringD = new Float64Array(240 * N), sumD240 = new Float64Array(N), sumDExp = new Float64Array(N);
  const gapCum = new Float64Array(N), stepCum = new Float64Array(N), prevCDep = new Float64Array(N);
  const clv24 = new Float64Array(N), costEma = new Float64Array(N), volEma24 = new Float64Array(N), volEma168 = new Float64Array(N);
  const prevO = new Float64Array(N), prevC = new Float64Array(N), roo24 = new Float64Array(N), rcc24 = new Float64Array(N);
  const barsArr = new Array(N);

  for (let t = 0; t < hours.length - 2; t++) {
    const h = hours[t];
    const isScored = t >= mkt.start;
    const outW = strat.step(h) || {};
    const tRead = tide.observe(h);
    const oRead = own.observe(h, tRead);
    for (let i = 0; i < N; i++) barsArr[i] = h.bars[SYMBOLS[i]];
    currents.observe(barsArr);
    const pred = feat.step(h, tRead, oRead, currents);

    // update causal trackers
    const slot = t % 240, wLen = t < 240 ? t + 1 : 240;
    const gaps = new Float64Array(N);
    for (let i = 0; i < N; i++) {
      const b = barsArr[i];
      const lc = Math.log(b.c_depth[0]), lo = Math.log(b.o_depth[0]);
      if (t > 0) gaps[i] = lo - prevCDep[i];
      stepCum[i] += lc - lo;
      prevCDep[i] = lc;
      const idx = slot * N + i;
      if (t >= 240) sumD240[i] -= ringD[idx];
      ringD[idx] = lc; sumD240[i] += lc; sumDExp[i] += lc;
      const dhl = Math.log(b.h / b.l);
      const clv = dhl > 1e-9 ? (2 * Math.log(b.c) - Math.log(b.h) - Math.log(b.l)) / dhl : 0;
      clv24[i] = t === 0 ? clv : 0.96 * clv24[i] + 0.04 * clv;
      const ro = t > 0 ? Math.log(b.o / prevO[i]) : 0;
      const rc = t > 0 ? Math.log(b.c / prevC[i]) : 0;
      roo24[i] = 0.96 * roo24[i] + 0.04 * ro;
      rcc24[i] = 0.96 * rcc24[i] + 0.04 * rc;
      const v2 = rc * rc;
      volEma24[i] = t === 0 ? v2 : 0.96 * volEma24[i] + 0.04 * v2;
      volEma168[i] = t === 0 ? v2 : 0.994 * volEma168[i] + 0.006 * v2;
      const cProxy = 1 / b.c_depth[0];
      costEma[i] = t === 0 ? cProxy : 0.99 * costEma[i] + 0.01 * cProxy;
      prevO[i] = b.o; prevC[i] = b.c;
    }
    const sortedG = Array.from(gaps).sort((a, b) => a - b);
    const medG = 0.5 * (sortedG[3] + sortedG[4]);
    for (let i = 0; i < N; i++) gapCum[i] += gaps[i] - medG;

    if (!isScored || !oRead) continue;

    // next-hour real open-to-open return: log(o[t+2] / o[t+1])
    const h1 = hours[t + 1], h2 = hours[t + 2];
    const rNext = new Float64Array(N);
    let rMean = 0;
    for (let i = 0; i < N; i++) {
      rNext[i] = Math.log(h2.bars[SYMBOLS[i]].o / h1.bars[SYMBOLS[i]].o);
      rMean += rNext[i] / N;
    }

    // market factor and idiosyncratic residuals of rNext
    let num = 0, den = 0;
    for (let i = 0; i < N; i++) { num += pred.beta[i] * rNext[i]; den += pred.beta[i] * pred.beta[i]; }
    const fm = num / Math.max(1e-9, den);
    mktCount++; sumMktReal += fm * fm; sumMktPred += pred.mktP;
    const eNext = new Float64Array(N);
    for (let i = 0; i < N; i++) {
      eNext[i] = rNext[i] - pred.beta[i] * fm;
      const rv = eNext[i] * eNext[i], pv = pred.varP[i];
      varCount++; sumRealV += rv; sumPredV += pv;
      const le = Math.log(Math.max(1e-9, rv) / Math.max(1e-9, pv));
      sumLogErr += le; sumSqLogErr += le * le;
    }
    pairN.count++;
    for (let i = 0; i < N; i++) {
      const zi = Math.max(-4, Math.min(4, eNext[i] / Math.sqrt(Math.max(1e-10, pred.varP[i]))));
      for (let j = i; j < N; j++) {
        const zj = Math.max(-4, Math.min(4, eNext[j] / Math.sqrt(Math.max(1e-10, pred.varP[j]))));
        pairXY[i][j] += zi * zj;
      }
    }

    // Cross-sectionally demean signals and record
    const rawVals = {
      pred_mu: Float64Array.from(pred.mu),
      w_head: Float64Array.from(SYMBOLS, (s) => outW[s] || 0),
      tide_drift: Float64Array.from(tRead.drift),
      own_drift: Float64Array.from(oRead.drift),
      curr_drift: Float64Array.from(currents.drift),
      dep_240: Float64Array.from({ length: N }, (_, i) => prevCDep[i] - sumD240[i] / wLen),
      dep_exp: Float64Array.from({ length: N }, (_, i) => prevCDep[i] - sumDExp[i] / (t + 1)),
      dep_gap_cum: Float64Array.from(gapCum),
      dep_step_cum: Float64Array.from(stepCum),
      dep_o_minus_c: Float64Array.from({ length: N }, (_, i) => Math.log(barsArr[i].c_depth[0] / barsArr[i].o_depth[0])),
      cost_rel: Float64Array.from({ length: N }, (_, i) => Math.log((1 / barsArr[i].c_depth[0]) / Math.max(1e-12, costEma[i]))),
      clv_24: Float64Array.from(clv24),
      ret_oo_24: Float64Array.from(roo24),
      ret_cc_24: Float64Array.from(rcc24),
      vol_rel_24: Float64Array.from({ length: N }, (_, i) => Math.log((volEma24[i] + 1e-8) / (volEma168[i] + 1e-8))),
    };
    for (const k of sigNames) {
      let m = 0; for (let i = 0; i < N; i++) m += rawVals[k][i] / N;
      for (let i = 0; i < N; i++) xs[k].push(rawVals[k][i] - m);
    }
    for (let i = 0; i < N; i++) ys.push(rNext[i] - rMean);
  }

  for (const k of sigNames) {
    perPath[k].raw.push(corr(xs[k], ys));
    perPath[k].rMu.push(residCorr(xs[k], ys, xs.pred_mu));
    perPath[k].rW.push(residCorr(xs[k], ys, xs.w_head));
  }
}

function stats(arr) {
  const n = arr.length;
  const mean = arr.reduce((a, b) => a + b, 0) / n;
  const v = arr.reduce((a, b) => a + (b - mean) ** 2, 0) / (n - 1);
  const t = mean / Math.sqrt(v / n);
  const pos = arr.filter((x) => x > 0).length;
  return { mean: +mean.toFixed(4), t: +t.toFixed(2), pos };
}

const icSummary = {};
for (const k of sigNames) {
  icSummary[k] = {
    raw: stats(perPath[k].raw),
    vs_mu: stats(perPath[k].rMu),
    vs_w: stats(perPath[k].rW),
  };
}

// Residual pair correlations > 0.08
const topPairs = [];
for (let i = 0; i < N; i++) {
  for (let j = i + 1; j < N; j++) {
    const c = pairXY[i][j] / Math.sqrt(pairXY[i][i] * pairXY[j][j]);
    if (Math.abs(c) > 0.06) topPairs.push({ pair: `${SYMBOLS[i]}-${SYMBOLS[j]}`, i, j, corr: +c.toFixed(4) });
  }
}
topPairs.sort((a, b) => Math.abs(b.corr) - Math.abs(a.corr));

console.log(JSON.stringify({
  sampleMeta,
  sampleBarKeys,
  varRatio: +(sumRealV / sumPredV).toFixed(4),
  mktVarRatio: +(sumMktReal / sumMktPred).toFixed(4),
  topPairs,
  icSummary,
}, null, 2));
