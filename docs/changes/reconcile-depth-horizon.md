# Scaled smoothed depth-level alpha + tighter turnover horizon in `reconcile.js`

## Motivation

Single-variable ablations on `main` (`7f07327`) showed:
- `HORIZON: 13 -> 11.5` preserved 1x Sharpe (`-0.001`) while strongly improving
  2x-cost Sharpe (`+0.453`) via lower turnover.
- Causal depth-level alpha (`DEPTH_W = 0.025`) gave positive 1x Sharpe
  (`+0.024`) but negative 2x-cost Sharpe (`-0.287`) due to added turnover.
- `FACTOR` and `j = 0` zero-entry contributed negatively or negligibly.

This quick validation tests combining only the two constructive levers:
1. Lower-scale, 6h-smoothed causal depth-level alpha (`DEPTH_W = 0.018`).
2. Tighter trade horizon (`HORIZON = 11.0`) to keep turnover below head and
   verify the 1x/2x ceiling inside `reconcile.js`.

## Modified files (2 total)

- `strategy/reconcile.js`
- `docs/changes/reconcile-depth-horizon.md`
