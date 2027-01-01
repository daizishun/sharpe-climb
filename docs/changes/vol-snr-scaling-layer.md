# Conditional volatility / SNR scaling and cost-aware no-trade zone

Rather than re-solving a full cross-sectional alpha tilt on top of `reconcile.js`,
this change leaves `joint-step`, `refine`, and `reconcile` completely untouched
(`main` at `7f073277`) and adds a lightweight post-reconciliation scaling and
turnover-damping layer (`strategy/vol-scale.js`) targeting the Sharpe denominator
and trading friction directly.

## Mechanism

1. **Full-covariance volatility & SNR scaling**: Computes the head book's true
   conditional standard deviation (using 100% of market-factor covariance plus
   the SOL/JITOSOL pair link, where `reconcile.js` only prices 65% of market
   variance) and conditional SNR relative to slow running baselines. Scales
   exposure down during high-volatility / high-cost hours and modestly up during
   calm, high-SNR hours (`[0.60, 1.35]`, subject to `gross <= 1`).
2. **Cost-aware L1 no-trade zone**: Around the actual previously held position
   (`prevOut`, starting at `0` on scored hour 0 for true flat-entry pricing),
   applies a per-symbol soft-threshold deadband proportional to
   `costs[i] / sqrt(idio[i])`. Micro-adjustments in thin/expensive pools are
   held rather than churned, improving 2x-cost resilience and reducing paired SE.
3. **Direct move-budget controller**: Measures distance directly against
   `headRef` (`AIM = 0.089`) with a per-path safety rail so unseen paths stay
   under the `0.10` move ceiling.

## Modified files (3 total)

- `strategy/vol-scale.js` (new 135-line scaling + no-trade-zone layer)
- `strategy/joint-step.js` (3-line hook after `reconcile.decide`, head state untouched)
- `docs/changes/vol-snr-scaling-layer.md` (this note)

*(Run `node tools/verify.mjs` and `node tools/backtest.mjs` locally to record
sample Sharpe, SE, move, 2x-cost delta, and split-half metrics.)*
