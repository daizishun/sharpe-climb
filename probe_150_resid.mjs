import path from 'node:path';
import { readSamples } from './tools/backtest.mjs';
import { collectDecisions } from './tools/engine.mjs';
import { createStrategy } from './strategy/index.js';
import { SYMBOLS } from './strategy/universe.js';

const { abs, log, max, min, sign, sqrt, tanh } = Math;
const N = SYMBOLS.length;
const root = import.meta.dirname;
const markets = readSamples(path.join(root, 'data/samples'));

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

const sigNames = [
  'dep_oc_6h', 'dep_oc_24h', 'dep_oc_48h', 'dep_accel_6_24', 'dep_chg_24h', 'dep_chg_48h',
  'dep_oc_x_sret', 'dep_oc_per_ret', 'dep_slope_oc',
  'rng_3_24', 'rng_12_72', 'rng_6_168', 'rng_x_sret12', 'rng_x_sret24', 'rng_x_smu',
  'ker_12h', 'ker_24h', 'ker_48h', 'pk_cc_rat',
  'sol_lead_3h', 'sol_lead_6h', 'btc_lead_3h', 'btc_lead_6h',
  'own_next_minus_own', 'tide_minus_curr', 'mu_minus_ens',
  'vol_of_vol', 'hl_asym_24h', 'oc_eff_12h',
];

const res812IC = Object.fromEntries(sigNames.map((k) => [k, []]));
const rawIC = Object.fromEntries(sigNames.map((k) => [k, []]));

const t0 = Date.now();
for (let p = 0; p < markets.length; p++) {
  const mkt = markets[p];
  const strat = createStrategy();
  let cap = null;
  globalThis.__captureHook = (obj) => { cap = obj; };

  const prevC = new Float64Array(N), prevDep = new Float64Array(N);
  const emaR3 = new Float64Array(N), emaR6 = new Float64Array(N), emaR12 = new Float64Array(N), emaR24 = new Float64Array(N), emaR48 = new Float64Array(N);
  const emaAbsR12 = new Float64Array(N).fill(0.01), emaAbsR24 = new Float64Array(N).fill(0.01), emaAbsR48 = new Float64Array(N).fill(0.01);
  const emaDep6 = new Float64Array(N), emaDep12 = new Float64Array(N), emaDep24 = new Float64Array(N), emaDep48 = new Float64Array(N);
  const emaDepOC6 = new Float64Array(N), emaDepOC12 = new Float64Array(N), emaDepOC24 = new Float64Array(N), emaDepOC48 = new Float64Array(N);
  const emaDepOCS = new Float64Array(N), emaDepOCPR = new Float64Array(N), emaSlopeOC = new Float64Array(N);
  const emaRng3 = new Float64Array(N), emaRng6 = new Float64Array(N), emaRng12 = new Float64Array(N);
  const emaRng24 = new Float64Array(N), emaRng48 = new Float64Array(N), emaRng72 = new Float64Array(N), emaRng168 = new Float64Array(N);
  const emaPkV = new Float64Array(N).fill(1e-4), emaCCV = new Float64Array(N).fill(1e-4);
  const emaRngSq = new Float64Array(N).fill(1e-4), emaAsym24 = new Float64Array(N), emaOCEff = new Float64Array(N);
  let barIdx = 0;
  const rows = [];

  collectDecisions(() => ({
    onBar(hour) {
      cap = null;
      const headRef = strat.onBar(hour) || {};
      const bars = SYMBOLS.map((s) => hour.bars[s]);
      const rArr = new Float64Array(N);
      for (let i = 0; i < N; i++) {
        const b = bars[i];
        const lc = log(b.c), lo = log(b.o), lh = log(b.h), ll = log(b.l);
        const r = barIdx > 0 ? lc - prevC[i] : 0;
        rArr[i] = r;
        const roc = lc - lo;
        const d0 = log(max(1, b.c_depth[0])), do0 = log(max(1, b.o_depth[0]));
        const dc = barIdx > 0 ? d0 - prevDep[i] : 0;
        const doc = d0 - do0;
        const slopeOC = (b.c_depth.length > 1 && b.o_depth.length > 1)
          ? (log(max(1, b.c_depth[1])) - d0) - (log(max(1, b.o_depth[1])) - do0) : 0;
        const rng = log(max(1e-6, b.h / b.l));
        const pkV = (rng * rng) / (4 * Math.LN2);
        const asym = (lh - lo) - (lo - ll);
        const ocEff = roc / max(1e-4, rng);

        if (barIdx === 0) {
          emaRng3[i] = emaRng6[i] = emaRng12[i] = emaRng24[i] = emaRng48[i] = emaRng72[i] = emaRng168[i] = rng;
          emaPkV[i] = max(1e-6, pkV); emaRngSq[i] = rng * rng;
        } else {
          emaR3[i] = 0.67 * emaR3[i] + 0.33 * r;
          emaR6[i] = 0.83 * emaR6[i] + 0.17 * r;
          emaR12[i] = 0.92 * emaR12[i] + 0.08 * r;
          emaR24[i] = 0.96 * emaR24[i] + 0.04 * r;
          emaR48[i] = 0.98 * emaR48[i] + 0.02 * r;
          emaAbsR12[i] = 0.92 * emaAbsR12[i] + 0.08 * abs(r);
          emaAbsR24[i] = 0.96 * emaAbsR24[i] + 0.04 * abs(r);
          emaAbsR48[i] = 0.98 * emaAbsR48[i] + 0.02 * abs(r);
          emaDep6[i] = 0.83 * emaDep6[i] + 0.17 * dc;
          emaDep12[i] = 0.92 * emaDep12[i] + 0.08 * dc;
          emaDep24[i] = 0.96 * emaDep24[i] + 0.04 * dc;
          emaDep48[i] = 0.98 * emaDep48[i] + 0.02 * dc;
          emaDepOC6[i] = 0.83 * emaDepOC6[i] + 0.17 * doc;
          emaDepOC12[i] = 0.92 * emaDepOC12[i] + 0.08 * doc;
          emaDepOC24[i] = 0.96 * emaDepOC24[i] + 0.04 * doc;
          emaDepOC48[i] = 0.98 * emaDepOC48[i] + 0.02 * doc;
          emaDepOCS[i] = 0.92 * emaDepOCS[i] + 0.08 * (doc * sign(roc));
          emaDepOCPR[i] = 0.92 * emaDepOCPR[i] + 0.08 * (doc / (abs(roc) + 0.005));
          emaSlopeOC[i] = 0.92 * emaSlopeOC[i] + 0.08 * slopeOC;
          emaRng3[i] = 0.67 * emaRng3[i] + 0.33 * rng;
          emaRng6[i] = 0.83 * emaRng6[i] + 0.17 * rng;
          emaRng12[i] = 0.92 * emaRng12[i] + 0.08 * rng;
          emaRng24[i] = 0.96 * emaRng24[i] + 0.04 * rng;
          emaRng48[i] = 0.98 * emaRng48[i] + 0.02 * rng;
          emaRng72[i] = 0.986 * emaRng72[i] + 0.014 * rng;
          emaRng168[i] = 0.994 * emaRng168[i] + 0.006 * rng;
          emaPkV[i] = 0.92 * emaPkV[i] + 0.08 * pkV;
          emaCCV[i] = 0.92 * emaCCV[i] + 0.08 * r * r;
          emaRngSq[i] = 0.96 * emaRngSq[i] + 0.04 * rng * rng;
          emaAsym24[i] = 0.96 * emaAsym24[i] + 0.04 * asym;
          emaOCEff[i] = 0.92 * emaOCEff[i] + 0.08 * ocEff;
        }
        prevC[i] = lc; prevDep[i] = d0;
      }

      if (cap) {
        // Compute exact 8129a12 muBlend for residualization
        const mu812 = new Float64Array(N);
        const dep12 = new Float64Array(N), depOC12 = new Float64Array(N), rngRat = new Float64Array(N);
        let m24 = 0, md12 = 0, mdoc12 = 0, mrng = 0;
        for (let i = 0; i < N; i++) {
          m24 += emaR24[i] / N; md12 += emaDep12[i] / N; mdoc12 += emaDepOC12[i] / N;
          dep12[i] = emaDep12[i]; depOC12[i] = emaDepOC12[i];
          rngRat[i] = log(max(1e-6, emaRng6[i]) / max(1e-6, emaRng48[i])); mrng += rngRat[i] / N;
        }
        for (let i = 0; i < N; i++) { dep12[i] -= md12; depOC12[i] -= mdoc12; rngRat[i] -= mrng; }
        const mktSd = sqrt(max(1e-10, 0.72 * cap.pred.mktP));
        const m24Sig = tanh(m24 / (0.25 * mktSd));
        const ens = new Float64Array(N);
        for (let i = 0; i < N; i++) {
          const b2 = cap.pred.beta[i] * cap.pred.beta[i], sys = 0.72 * cap.pred.mktP * b2;
          const sdI = sqrt(max(1e-10, 1.32 * cap.pred.varP[i] + 0.15 * sys));
          ens[i] = 0.34 * cap.tide.drift[i] + 0.40 * cap.currents.drift[i] + 0.26 * cap.own.nextDrift[i];
          mu812[i] = 0.52 * cap.pred.mu[i] + 0.48 * ens[i]
            + (0.04 * m24Sig * cap.pred.beta[i] + 0.03 * tanh(dep12[i] / 0.04)
            + 0.025 * tanh(depOC12[i] / 0.03) + 0.025 * tanh(rngRat[i] / 0.4)) * sdI;
        }

        const sigs = {};
        sigs.dep_oc_6h = Float64Array.from(emaDepOC6);
        sigs.dep_oc_24h = Float64Array.from(emaDepOC24);
        sigs.dep_oc_48h = Float64Array.from(emaDepOC48);
        sigs.dep_accel_6_24 = Float64Array.from({ length: N }, (_, i) => emaDep6[i] - emaDep24[i]);
        sigs.dep_chg_24h = Float64Array.from(emaDep24);
        sigs.dep_chg_48h = Float64Array.from(emaDep48);
        sigs.dep_oc_x_sret = Float64Array.from(emaDepOCS);
        sigs.dep_oc_per_ret = Float64Array.from(emaDepOCPR);
        sigs.dep_slope_oc = Float64Array.from(emaSlopeOC);
        sigs.rng_3_24 = Float64Array.from({ length: N }, (_, i) => log(max(1e-6, emaRng3[i]) / max(1e-6, emaRng24[i])));
        sigs.rng_12_72 = Float64Array.from({ length: N }, (_, i) => log(max(1e-6, emaRng12[i]) / max(1e-6, emaRng72[i])));
        sigs.rng_6_168 = Float64Array.from({ length: N }, (_, i) => log(max(1e-6, emaRng6[i]) / max(1e-6, emaRng168[i])));
        sigs.rng_x_sret12 = Float64Array.from({ length: N }, (_, i) => rngRat[i] * sign(emaR12[i]));
        sigs.rng_x_sret24 = Float64Array.from({ length: N }, (_, i) => rngRat[i] * sign(emaR24[i]));
        sigs.rng_x_smu = Float64Array.from({ length: N }, (_, i) => rngRat[i] * sign(mu812[i]));
        sigs.ker_12h = Float64Array.from({ length: N }, (_, i) => emaR12[i] / max(1e-5, emaAbsR12[i]));
        sigs.ker_24h = Float64Array.from({ length: N }, (_, i) => emaR24[i] / max(1e-5, emaAbsR24[i]));
        sigs.ker_48h = Float64Array.from({ length: N }, (_, i) => emaR48[i] / max(1e-5, emaAbsR48[i]));
        sigs.pk_cc_rat = Float64Array.from({ length: N }, (_, i) => log(max(1e-8, emaPkV[i]) / max(1e-8, emaCCV[i])));
        const isMeme = [false, true, false, true, true, false, false, true];
        sigs.sol_lead_3h = Float64Array.from({ length: N }, (_, i) => isMeme[i] ? (emaR3[5] - emaR3[i]) : 0);
        sigs.sol_lead_6h = Float64Array.from({ length: N }, (_, i) => isMeme[i] ? (emaR6[5] - emaR6[i]) : 0);
        sigs.btc_lead_3h = Float64Array.from({ length: N }, (_, i) => i === 0 ? 0 : (emaR3[0] - emaR3[i]));
        sigs.btc_lead_6h = Float64Array.from({ length: N }, (_, i) => i === 0 ? 0 : (emaR6[0] - emaR6[i]));
        sigs.own_next_minus_own = Float64Array.from({ length: N }, (_, i) => cap.own.nextDrift[i] - cap.own.drift[i]);
        sigs.tide_minus_curr = Float64Array.from({ length: N }, (_, i) => cap.tide.drift[i] - cap.currents.drift[i]);
        sigs.mu_minus_ens = Float64Array.from({ length: N }, (_, i) => cap.pred.mu[i] - ens[i]);
        sigs.vol_of_vol = Float64Array.from({ length: N }, (_, i) => sqrt(max(0, emaRngSq[i] - emaRng24[i] * emaRng24[i])) / max(1e-4, emaRng24[i]));
        sigs.hl_asym_24h = Float64Array.from({ length: N }, (_, i) => emaAsym24[i] / max(1e-4, emaRng24[i]));
        sigs.oc_eff_12h = Float64Array.from(emaOCEff);

        rows.push({ openP: Float64Array.from(bars, (b) => b.o), mu812, sigs });
      }
      barIdx++;
      return headRef;
    },
  }), mkt);
  globalThis.__captureHook = null;

  const xs = Object.fromEntries(sigNames.map((k) => [k, []]));
  const m8s = [], ys = [];
  for (let idx = 0; idx < rows.length - 2; idx++) {
    const cur = rows[idx], h1 = rows[idx + 1], h2 = rows[idx + 2];
    let rM = 0, mM = 0;
    const rN = new Float64Array(N);
    for (let i = 0; i < N; i++) {
      rN[i] = log(h2.openP[i] / h1.openP[i]);
      rM += rN[i] / N; mM += cur.mu812[i] / N;
    }
    for (let i = 0; i < N; i++) { ys.push(rN[i] - rM); m8s.push(cur.mu812[i] - mM); }
    for (const k of sigNames) {
      let m = 0; for (let i = 0; i < N; i++) m += cur.sigs[k][i] / N;
      for (let i = 0; i < N; i++) xs[k].push(cur.sigs[k][i] - m);
    }
  }
  for (const k of sigNames) {
    rawIC[k].push(corr(xs[k], ys));
    res812IC[k].push(residCorr(xs[k], ys, m8s));
  }
}

function summarize(arr) {
  const n = arr.length;
  const m = arr.reduce((a, b) => a + b, 0) / n;
  const v = arr.reduce((a, b) => a + (b - m) ** 2, 0) / (n - 1);
  const t = v > 1e-18 ? m / sqrt(v / n) : 0;
  const ev = arr.filter((_, i) => i % 2 === 0).reduce((a, b) => a + b, 0) / 16;
  const od = arr.filter((_, i) => i % 2 === 1).reduce((a, b) => a + b, 0) / 16;
  return { mean: +m.toFixed(4), t: +t.toFixed(2), ev: +ev.toFixed(4), od: +od.toFixed(4) };
}

const table = sigNames.map((k) => ({
  name: k,
  raw: summarize(rawIC[k]),
  vs_812: summarize(res812IC[k]),
})).sort((a, b) => abs(b.vs_812.t) - abs(a.vs_812.t));

console.log(JSON.stringify({ sec: ((Date.now() - t0) / 1000).toFixed(1), top: table.slice(0, 18) }, null, 2));
