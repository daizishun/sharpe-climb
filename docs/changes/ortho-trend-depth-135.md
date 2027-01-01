# Orthogonal Market-Trend, Liquidity-Flow & Range-Expansion Step (Δ ≥ 1.35)

## Motivation

Probes on the 32 public samples (strictly causal, unbiased out-of-path mean check)
identified orthogonal alpha pools beyond `pred.mu`:
1. **24h Market-Wide Positive Trend (`mkt_r24`, beta-tilted)**: Unbiased equal-weight
   Sharpe `+2.25` (`t = +2.71`, even `+2.16` / odd `+2.34`), stable across 12h–48h.
2. **Cross-Sectional Liquidity Flow (`dep_chg_12h` & intraday `dep_oc_12h`)**:
   12h EMA of log depth change (`vs_head` IC `+0.0310`, `t = +8.80`; `vs_mu` `t = +2.17`)
   and intraday close-vs-open depth absorption.
3. **Cross-Sectional Range Expansion (`log(emaRng6 / emaRng48)`)**: Cuts turnover
   while lifting odd-half 1x and 2x Sharpe and lowering SE.
4. **Trend × Liquidity Resonance Gate (`RES_GATE = 1.2`)**: Directs the `move <= 0.095`
   budget toward hours where market trend and liquidity flow align.

## Parameter Neighborhood Stability (16-Point Perturbation, 32 Samples)

All 16 perturbations around the selected center (`WHOLE=175`, `W_ENS=0.48`,
`IMPACT=120`, `FACTOR=0.72`, `JENSEN_K=0.60`, `W_MKT24=0.04`, `W_DEP12=0.03`,
`W_DEPOC=0.025`, `W_RNG=0.025`, `RES_GATE=1.2`) remain in a flat plateau:
- 1x Δ range: `+1.355` to `+1.371` (SE `0.218–0.224`)
- move range: `0.0936` to `0.0952` (even-half `0.0960–0.0979`)
- 2x Cost Δ range: `+0.590` to `+0.649` (odd-half 2x `+0.129` to `+0.219`)

## Modified files (3 total, each ≤ 300 lines)

- `strategy/joint-step.js` (164 lines)
- `strategy/ortho-step.js` (175 lines)
- `docs/changes/ortho-trend-depth-135.md`
