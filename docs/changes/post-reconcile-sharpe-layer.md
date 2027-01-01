# Post-reconciliation Sharpe layer on the untouched head book

The previous attempt (`ours-rejected-v1`) modified `joint-step.js` two layers
upstream of the final output and loosened `reconcile.js`, leaving the final
distance against the head uncontrolled and spending move budget on upstream
perturbations that `refine` and `reconcile` partially overrode.

Instead, this change keeps `joint-step`, `refine`, and `reconcile` identical to
`main` (`7f073277`) so the reference book `headRef` is the exact head portfolio
at every hour, and adds a single post-reconciliation layer
(`strategy/post-reconcile.js`) directly targeting the move budget (`AIM = 0.090`)
around `headRef`.

## Structural fixes in `strategy/post-reconcile.js`

1. **Exact flat-entry anchor**: At scored hour 0, holdings start at zero rather
   than `reconcile.js`'s `0.4 * book` prior, charging the true one-time entry
   cost from flat.
2. **Full market-factor covariance (`FACTOR = 1.0`)**: `reconcile.js` discounts
   common market variance to `0.65`, leaving uncompensated net beta variance in
   the portfolio. Pricing 100% of market covariance plus the SOL/JITOSOL pair
   link compresses portfolio volatility (the Sharpe denominator).
3. **Full-weight convexity-corrected alpha blend**: Restores primary weight
   (`0.62`) to `feat-state.js`'s `pred.mu` blended with `tide`, `own`,
   `own.nextDrift`, and `currents`, applies the full Jensen convexity term
   `+0.5 * totalVar` across all log-drift sources (missing on 67% of drift in
   `reconcile.js`), and carries over the orthogonal intrabar `marketDrift`,
   `fastCalm`, and cross-sectional `dispersion` discount.
4. **Cost-proportional friction & fixed cost-tilt sign**: Replaces
   `reconcile.js`'s variance-only quadratic impact and backwards cost discount
   (`exp(-0.38 * ratio - shock)`) with a linear fee at `1.15x` cost over horizon,
   a cost-proportional quadratic impact penalty (`1.8 * costs[i]`), a `0.002`
   deadband, and a positive `(costs[i] / meanCost)^+0.25` distance-price tilt so
   move budget is spent on cheaper, deeper pools and conserved in thin pools.

## Modified files (4 total)

- `strategy/descent.js` (per-symbol `away[i] ?? away` support)
- `strategy/joint-step.js` (4-line hook into `post-reconcile.js`, leaving head
  state untouched)
- `strategy/post-reconcile.js` (new post-reconcile optimizer)
- `docs/changes/post-reconcile-sharpe-layer.md` (this note)

*(Run `node tools/backtest.mjs` and `node tools/verify.mjs` locally to record
sample Sharpe, SE, move, 2x-cost delta, and split-half metrics before
submitting.)*
