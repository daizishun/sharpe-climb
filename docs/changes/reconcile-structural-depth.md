# Structural fixes and native causal depth-level signal inside `reconcile.js`

## Motivation

Adding a 4th outer layer on top of `reconcile.js` (`feat/depth-cov-book`)
turned gross delta positive (`+0.318`) via the verified causal depth-level
signal (`+0.0395` residual IC, `t = +8.66`), but stacking a separate optimizer
on top of `reconcile.js` inflated turnover by `+11.5%` (`Cost Δ = -0.722`),
wiping out the gross gain.

Rather than adding an outer layer, this change edits `strategy/reconcile.js`
directly so the verified depth-level signal and three internal structural fixes
are jointly priced inside `reconcile.js`'s native L1 no-trade zone and full
risk-aversion QP—with zero extra turnover layer and only 1 strategy file
modified.

## Changes in `strategy/reconcile.js`

1. **True flat-entry anchor at `j = 0`**: Replaces `held[i] = 0.4 * book[i]`
   with `held.fill(0)` on scored hour 0, pricing the true one-time entry cost
   from flat (`8.5%` of total path cost in head) and smoothing the initial
   entry shock across the first few hours.
2. **Market-factor risk pricing (`FACTOR: 0.65 -> 0.90`)**: Prices 90% of
   common market variance (instead of 65%) to reduce uncompensated net-beta
   variance during high-volatility regimes (Q5 vol drag).
3. **Remove backwards cost discount on shallow/volatile pools**: Replaces
   `exp(-0.38 * ratio - shock)` in `trade[i]` with `exp(+0.15 * ratio)`, so
   expensive/shallow pools (Q1 depth) and high-volatility shocks are charged
   slightly stricter rather than discounted turnover thresholds.
4. **Native causal depth-level alpha (`DEPTH_W = 0.032`)**: Computes the exact
   causal 240h rolling + expanding relative `log(c_depth[0])` level
   (cross-sectionally demeaned, fixed scale `0.16`, clipped to `[-3, 3]`) inside
   `createReadings()` and adds `DEPTH_W * depth[i] * sigma[i]` directly into
   `forecast()`, where `reconcile.js`'s own `trade[i]` deadband and `WHOLE = 135`
   covariance matrix automatically gate turnover and risk.

## Modified files (2 total)

- `strategy/reconcile.js` (267 lines, single-file structural update)
- `docs/changes/reconcile-structural-depth.md` (this note)
