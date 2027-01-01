import path from 'node:path';
import { readSamples } from './tools/backtest.mjs';
import { booksOf, collectDecisions, simulate } from './tools/engine.mjs';
import { createStrategy } from './strategy/index.js';
import { SYMBOLS } from './strategy/universe.js';

const { abs, log, max, min, sign, sqrt, cos, sin, PI } = Math;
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

// Inspect exact schema of market, hour, and bar
let schemaSample = null;
const sigNames = [
  'jito_sol_peg_24', 'jito_sol_peg_72', 'jito_sol_peg_168',
  'btc_lead_1h', 'sol_lead_1h', 'eth_lead_1h', 'mega_lead_1h', 'mega_lead_3h',
  'vol_surge_1h', 'vol_ret_inter', 'amihud_1h',
  'dep_chg_1h', 'dep_chg_6h', 'dep_oc_ratio',
  'tail_rev_3s', 'tail_rev_2s', 'cs_rank_1h', 'cs_rank_4h', 'cs_rank_12h',
  'skew_24h', 'kurt_24h', 'drawdown_48h', 'high_dist_24h',
  'funding_sin8', 'funding_cos8', 'utc_sin24', 'utc_cos24', 'weekend_x_ret',
  'btc_eth_spread_24', 'meme_vs_mega_6h', 'meme_vs_mega_24h',
];
const rawIC = Object.fromEntries(sigNames.map((k) => [k, []]));
const resMuIC = Object.fromEntries(sigNames.map((k) => [k, []]));
const resHeadIC = Object.fromEntries(sigNames.map((k) => [k, []]));

// Also diagnose head PnL by symbol and by UTC hour
const symPnl = new Float64Array(N), symCost = new Float64Array(N), symGross = new Float64Array(N);
const utcPnl = new Float64Array(24), utcCnt = new Float64Array(24);
let totalHours = 0;

const t0 = Date.now();
for (let p = 0; p < markets.length; p++) {
  const mkt = markets[p];
  const strat = createStrategy();
  let cap = null;
  globalThis.__captureHook = (obj) => { cap = obj; };

  const prevC = new Float64Array(N), prevO = new Float64Array(N), prevDep = new Float64Array(N);
  const emaPeg24 = { v: 0, init: false }, emaPeg72 = { v: 0, init: false }, emaPeg168 = { v: 0, init: false };
  const emaBtcEth = { v: 0, init: false };
  const emaVol = new Float64Array(N), emaDep6 = new Float64Array(N);
  const emaR3 = new Float64Array(N), emaR4 = new Float64Array(N), emaR6 = new Float64Array(N), emaR12 = new Float64Array(N), emaR24 = new Float64Array(N);
  const emaV24 = new Float64Array(N), emaR3_24 = new Float64Array(N), emaR4_24 = new Float64Array(N);
  const maxC48 = new Float64Array(N), maxH24 = new Float64Array(N);
  let barIdx = 0;
  const rows = [];

  const answers = collectDecisions(() => ({
    onBar(hour) {
      if (!schemaSample && barIdx === 10) {
        schemaSample = {
          hourKeys: Object.keys(hour),
          time: hour.time,
          barKeys: Object.keys(hour.bars[SYMBOLS[0]]),
          sampleBar0: hour.bars[SYMBOLS[0]],
          sampleBar1: hour.bars[SYMBOLS[1]],
        };
      }
      cap = null;
      const headRef = strat.onBar(hour) || {};
      const bars = SYMBOLS.map((s) => hour.bars[s]);
      const rCC = new Float64Array(N), rOC = new Float64Array(N), depLog = new Float64Array(N), depChg = new Float64Array(N), depOC = new Float64Array(N);
      const volLog = new Float64Array(N);

      for (let i = 0; i < N; i++) {
        const b = bars[i];
        const lc = log(b.c), lo = log(b.o);
        rCC[i] = barIdx > 0 ? lc - prevC[i] : 0;
        rOC[i] = lc - lo;
        const d0 = log(max(1, b.c_depth[0]));
        const do0 = log(max(1, b.o_depth[0]));
        depLog[i] = d0;
        depChg[i] = barIdx > 0 ? d0 - prevDep[i] : 0;
        depOC[i] = d0 - do0;
        const vVal = b.v ?? b.vol ?? b.volume ?? 0;
        volLog[i] = log(1 + max(0, vVal));

        if (barIdx === 0) {
          emaVol[i] = volLog[i];
          emaV24[i] = 1e-4;
          maxC48[i] = lc;
          maxH24[i] = log(b.h);
        } else {
          emaVol[i] = 0.95 * emaVol[i] + 0.05 * volLog[i];
          emaDep6[i] = 0.83 * emaDep6[i] + 0.17 * depChg[i];
          emaR3[i] = 0.67 * emaR3[i] + 0.33 * rCC[i];
          emaR4[i] = 0.75 * emaR4[i] + 0.25 * rCC[i];
          emaR6[i] = 0.83 * emaR6[i] + 0.17 * rCC[i];
          emaR12[i] = 0.92 * emaR12[i] + 0.08 * rCC[i];
          emaR24[i] = 0.96 * emaR24[i] + 0.04 * rCC[i];
          emaV24[i] = 0.96 * emaV24[i] + 0.04 * rCC[i] * rCC[i];
          emaR3_24[i] = 0.96 * emaR3_24[i] + 0.04 * (rCC[i] ** 3);
          emaR4_24[i] = 0.96 * emaR4_24[i] + 0.04 * (rCC[i] ** 4);
          maxC48[i] = max(lc, maxC48[i] - 0.002);
          maxH24[i] = max(log(b.h), maxH24[i] - 0.004);
        }
        prevC[i] = lc; prevO[i] = lo; prevDep[i] = d0;
      }

      // SYMBOLS: 0:CBBTC, 1:FARTCOIN, 2:JITOSOL, 3:POPCAT, 4:RAY, 5:SOL, 6:WETH, 7:WIF
      const peg = log(bars[2].c / bars[5].c);
      if (!emaPeg24.init) { emaPeg24.v = peg; emaPeg72.v = peg; emaPeg168.v = peg; emaPeg24.init = emaPeg72.init = emaPeg168.init = true; }
      else {
        emaPeg24.v = (23 * emaPeg24.v + peg) / 24;
        emaPeg72.v = (71 * emaPeg72.v + peg) / 72;
        emaPeg168.v = (167 * emaPeg168.v + peg) / 168;
      }
      const btcEth = log(bars[0].c / bars[6].c);
      if (!emaBtcEth.init) { emaBtcEth.v = btcEth; emaBtcEth.init = true; }
      else emaBtcEth.v = (23 * emaBtcEth.v + btcEth) / 24;

      if (cap) {
        const tsMs = typeof hour.time === 'number' ? (hour.time > 1e12 ? hour.time : hour.time * 1000) : Date.parse(hour.time);
        const dt = new Date(tsMs);
        const uHr = dt.getUTCHours(), dow = dt.getUTCDay();
        const isWknd = (dow === 0 || dow === 6) ? 1 : 0;

        const book = new Float64Array(N);
        for (let i = 0; i < N; i++) book[i] = headRef[SYMBOLS[i]] || 0;

        const sigs = {};
        // 1. JITOSOL-SOL peg reversion (only on idx 2 & 5)
        const mkPeg = (dev) => { const a = new Float64Array(N); a[2] = -dev; a[5] = dev; return a; };
        sigs.jito_sol_peg_24 = mkPeg(peg - emaPeg24.v);
        sigs.jito_sol_peg_72 = mkPeg(peg - emaPeg72.v);
        sigs.jito_sol_peg_168 = mkPeg(peg - emaPeg168.v);

        // 2. Lead-lag: mega returns predicting laggards (mega minus own return)
        const mega1 = (rCC[0] + rCC[5] + rCC[6]) / 3;
        const mega3 = (emaR3[0] + emaR3[5] + emaR3[6]) / 3;
        sigs.btc_lead_1h = Float64Array.from({ length: N }, (_, i) => i === 0 ? 0 : rCC[0] - rCC[i]);
        sigs.sol_lead_1h = Float64Array.from({ length: N }, (_, i) => i === 5 ? 0 : rCC[5] - rCC[i]);
        sigs.eth_lead_1h = Float64Array.from({ length: N }, (_, i) => i === 6 ? 0 : rCC[6] - rCC[i]);
        sigs.mega_lead_1h = Float64Array.from({ length: N }, (_, i) => mega1 - rCC[i]);
        sigs.mega_lead_3h = Float64Array.from({ length: N }, (_, i) => mega3 - emaR3[i]);

        // 3. Volume / Depth change
        sigs.vol_surge_1h = Float64Array.from({ length: N }, (_, i) => volLog[i] - emaVol[i]);
        sigs.vol_ret_inter = Float64Array.from({ length: N }, (_, i) => (volLog[i] - emaVol[i]) * rCC[i]);
        sigs.amihud_1h = Float64Array.from({ length: N }, (_, i) => abs(rCC[i]) / max(1, volLog[i]));
        sigs.dep_chg_1h = Float64Array.from(depChg);
        sigs.dep_chg_6h = Float64Array.from(emaDep6);
        sigs.dep_oc_ratio = Float64Array.from(depOC);

        // 4. Tail reversal & cross-sectional rank
        sigs.tail_rev_3s = Float64Array.from({ length: N }, (_, i) => {
          const z = rCC[i] / sqrt(max(1e-8, emaV24[i]));
          return abs(z) > 2.5 ? -sign(z) * (abs(z) - 2.5) : 0;
        });
        sigs.tail_rev_2s = Float64Array.from({ length: N }, (_, i) => {
          const z = rCC[i] / sqrt(max(1e-8, emaV24[i]));
          return abs(z) > 1.8 ? -sign(z) * (abs(z) - 1.8) : 0;
        });
        const rankOf = (arr) => {
          const idx = Array.from({ length: N }, (_, i) => i).sort((a, b) => arr[a] - arr[b]);
          const out = new Float64Array(N);
          idx.forEach((symIdx, r) => { out[symIdx] = (r - 3.5) / 3.5; });
          return out;
        };
        sigs.cs_rank_1h = rankOf(rCC);
        sigs.cs_rank_4h = rankOf(emaR4);
        sigs.cs_rank_12h = rankOf(emaR12);

        // 5. Higher moments & drawdown
        sigs.skew_24h = Float64Array.from({ length: N }, (_, i) => emaR3_24[i] / pow(max(1e-8, emaV24[i]), 1.5));
        sigs.kurt_24h = Float64Array.from({ length: N }, (_, i) => emaR4_24[i] / max(1e-12, emaV24[i] * emaV24[i]));
        sigs.drawdown_48h = Float64Array.from({ length: N }, (_, i) => log(bars[i].c) - maxC48[i]);
        sigs.high_dist_24h = Float64Array.from({ length: N }, (_, i) => log(bars[i].c) - maxH24[i]);

        // 6. Calendar / funding cycle x beta or ret
        const bArr = cap.pred.beta;
        sigs.funding_sin8 = Float64Array.from({ length: N }, (_, i) => sin(2 * PI * (uHr % 8) / 8) * bArr[i]);
        sigs.funding_cos8 = Float64Array.from({ length: N }, (_, i) => cos(2 * PI * (uHr % 8) / 8) * bArr[i]);
        sigs.utc_sin24 = Float64Array.from({ length: N }, (_, i) => sin(2 * PI * uHr / 24) * bArr[i]);
        sigs.utc_cos24 = Float64Array.from({ length: N }, (_, i) => cos(2 * PI * uHr / 24) * bArr[i]);
        sigs.weekend_x_ret = Float64Array.from({ length: N }, (_, i) => isWknd * rCC[i]);

        // 7. Cluster / Pair spreads
        const be = new Float64Array(N); be[0] = -(btcEth - emaBtcEth.v); be[6] = btcEth - emaBtcEth.v;
        sigs.btc_eth_spread_24 = be;
        const meme6 = (emaR6[1] + emaR6[3] + emaR6[4] + emaR6[7]) / 4;
        const mega6 = (emaR6[0] + emaR6[2] + emaR6[5] + emaR6[6]) / 4;
        const meme24 = (emaR24[1] + emaR24[3] + emaR24[4] + emaR24[7]) / 4;
        const mega24 = (emaR24[0] + emaR24[2] + emaR24[5] + emaR24[6]) / 4;
        const isMeme = [false, true, false, true, true, false, false, true];
        sigs.meme_vs_mega_6h = Float64Array.from({ length: N }, (_, i) => (isMeme[i] ? -1 : 1) * (meme6 - mega6));
        sigs.meme_vs_mega_24h = Float64Array.from({ length: N }, (_, i) => (isMeme[i] ? -1 : 1) * (meme24 - mega24));

        rows.push({
          openP: Float64Array.from(bars, (b) => b.o),
          mu: Float64Array.from(cap.pred.mu),
          book,
          uHr,
          sigs,
        });
      }
      barIdx++;
      return headRef;
    },
  }), mkt);
  globalThis.__captureHook = null;

  // Compute raw IC, resid vs mu, resid vs head book (cross-sectional demeaned)
  const xs = Object.fromEntries(sigNames.map((k) => [k, []]));
  const mus = [], heads = [], ys = [];
  for (let idx = 0; idx < rows.length - 2; idx++) {
    const cur = rows[idx], h1 = rows[idx + 1], h2 = rows[idx + 2];
    let rM = 0, muM = 0, hM = 0;
    const rN = new Float64Array(N);
    for (let i = 0; i < N; i++) {
      rN[i] = log(h2.openP[i] / h1.openP[i]);
      rM += rN[i] / N; muM += cur.mu[i] / N; hM += cur.book[i] / N;
      symPnl[i] += cur.book[i] * (h2.openP[i] / h1.openP[i] - 1);
      symGross[i] += abs(cur.book[i]);
    }
    let hrPnl = 0;
    for (let i = 0; i < N; i++) hrPnl += cur.book[i] * (h2.openP[i] / h1.openP[i] - 1);
    utcPnl[cur.uHr] += hrPnl;
    utcCnt[cur.uHr] += 1;
    totalHours++;

    for (let i = 0; i < N; i++) {
      ys.push(rN[i] - rM);
      mus.push(cur.mu[i] - muM);
      heads.push(cur.book[i] - hM);
    }
    for (const k of sigNames) {
      let m = 0; for (let i = 0; i < N; i++) m += cur.sigs[k][i] / N;
      for (let i = 0; i < N; i++) xs[k].push(cur.sigs[k][i] - m);
    }
  }
  for (const k of sigNames) {
    rawIC[k].push(corr(xs[k], ys));
    resMuIC[k].push(residCorr(xs[k], ys, mus));
    resHeadIC[k].push(residCorr(xs[k], ys, heads));
  }
}

function summarize(arr) {
  const n = arr.length;
  const m = arr.reduce((a, b) => a + b, 0) / n;
  const v = arr.reduce((a, b) => a + (b - m) ** 2, 0) / (n - 1);
  const t = v > 1e-18 ? m / sqrt(v / n) : 0;
  const ev = arr.filter((_, i) => i % 2 === 0);
  const od = arr.filter((_, i) => i % 2 === 1);
  const mE = ev.reduce((a, b) => a + b, 0) / ev.length;
  const mO = od.reduce((a, b) => a + b, 0) / od.length;
  return { mean: +m.toFixed(4), t: +t.toFixed(2), ev: +mE.toFixed(4), od: +mO.toFixed(4) };
}

const icTable = sigNames.map((k) => ({
  name: k,
  raw: summarize(rawIC[k]),
  vs_mu: summarize(resMuIC[k]),
  vs_head: summarize(resHeadIC[k]),
})).sort((a, b) => abs(b.vs_mu.t) - abs(a.vs_mu.t));

const symDiag = SYMBOLS.map((s, i) => ({
  s,
  meanGross: +(symGross[i] / totalHours).toFixed(4),
  annPnlBps: +((symPnl[i] / totalHours) * 8760 * 100).toFixed(1),
}));

const utcDiag = Array.from({ length: 24 }, (_, h) => ({
  h,
  bps: utcCnt[h] > 0 ? +((utcPnl[h] / utcCnt[h]) * 10000).toFixed(2) : 0,
}));

console.log(JSON.stringify({
  sec: ((Date.now() - t0) / 1000).toFixed(1),
  schemaSample,
  topICs: icTable.slice(0, 18),
  symDiag,
  utcDiag,
}, null, 2));
