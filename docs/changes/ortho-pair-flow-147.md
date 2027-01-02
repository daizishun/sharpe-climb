# SOL-JITOSOL Residual Pair Covariance & Shorter Book-Flow Decay (Δ = +1.470, 2x = +0.931)

## Motivation

Two zero-new-feature structural upgrades in `strategy/ortho-step.js` (with solver
reuse via `strategy/descent.js`) lift odd-half Sharpe past `+1.11` and thicken 2x
cost resilience while keeping `move` lower and passing all static quality gates:

1. **Remove Double-Discounting on SOL-JITOSOL Pair Covariance (`PAIR_MULT = 1.25`, capped at `0.95`)**:
   Upstream `obs-filter.js` clips `pred.pairLink` at `0.80`; multiplying by `0.75`
   in `ortho-step.js` capped twin-asset residual correlation at `0.60`. Restoring
   `min(0.95, 1.25 * pred.pairLink)` lifts odd-half 1x by `+0.052` (`+1.060 -> +1.112`).
2. **Shorter Book-Flow Extrapolation Memory (`FLOW_DECAY = 0.65` vs `0.80`)**:
   Reduces over-extrapolation churn on choppy low-gross paths, lowering turnover
   (`0.949x -> 0.944x`), lowering SE (`0.216 -> 0.212`), and raising 2x cost Δ
   (`+0.854 -> +0.931`, odd 2x `+0.504 -> +0.631`).

## Static-Gate Equivalent Refactor (vs `c714fce`)

- Reuses `cheapest` and a vector-penalty `settleVec` directly from `strategy/descent.js`
  instead of duplicating coordinate-descent/bisection helpers (`0%` new-line duplication).
- Splits `ortho-step.js` `step()` into focused helpers (`syncCrossSection`,
  `addFlowPressure`, `buildDrift`, `buildMatrix`, `buildPrices`, `solveAndEmit`) so
  every function has cyclomatic complexity `<= 11` (gate limit `20`).
- Minimal 4-line hook in `strategy/joint-step.js` over `main` (`7f07327`).
- Bit-for-bit identical decisions and backtest metrics to `c714fce`.

## Modified Files (4 total, each <= 300 lines)

- `strategy/descent.js` (97 lines)
- `strategy/joint-step.js` (225 lines)
- `strategy/ortho-step.js` (182 lines)
- `docs/changes/ortho-pair-flow-147.md`
