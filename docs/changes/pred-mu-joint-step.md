# Pred-mu + ensemble L1-move-budgeted reconciliation step

## Motivation

Upstream diagnostics on the 32 public sample paths showed a large residual IC
gap (`+0.0896`, `t = +11.97`, 32/32 positive) between `pred.mu` and the
reference `head` book. Rather than adding new overfitted features or changing
`reconcile.js` internal weights, `strategy/joint-step.js` applies a
deterministic, per-symbol volatility-weighted L1-budgeted reconciliation step
around `reconcile.decide()` toward `pred.mu` blended with `0.35` of the
causal drift ensemble (`tide` + `currents` + `own.nextDrift`), with
conflict-gated move pacing and `IMPACT = 100` quadratic turnover damping.

## Modified files (2 total)

- `strategy/joint-step.js`
- `docs/changes/pred-mu-joint-step.md`
