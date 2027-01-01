# Causal depth-level tilt with total-portfolio covariance risk

## Motivation

Strict causal probes on the 32 public samples confirmed that relative pool depth
level (`log(c_depth[0])` minus each symbol's own causal 240h / expanding mean,
cross-sectionally demeaned) is a genuine orthogonal alpha pool against `main`
(`7f07327`):

- Causal 240h rolling mean + cross-sectional demean: residual IC `+0.0395`,
  per-path mean `+0.0446` (`t = +8.66`, 31/32 paths positive; even/odd
  `+0.0443 / +0.0352`).
- Expanding history mean + cross-sectional demean: residual IC `+0.0381`
  (`t = +8.64`, 32/32 paths positive).

The previous zero-lag delta ablation (`feat/depth-delta-tilt`) eliminated the
cost-lag distortion (`Cost Δ = +0.016`) but omitted the total-portfolio risk
gradient `RISK_W * (Cov * book)`, pushing `mean gross` from `0.703` to `0.737`
and inflating the Sharpe denominator.

## Mechanism (`strategy/depth-cov.js`)

1. **Exact causal depth-level signal**: Replaces the EMA/variance-normalized
   proxy with an exact 50/50 blend of the 240h causal ring-buffer mean and the
   expanding history mean of `log(c_depth[0])`, cross-sectionally demeaned and
   scaled by a fixed dimensionless constant (`0.16`, clipped to `[-3, 3]`)—no
   lagged smoothing or noisy variance division.
2. **Total-portfolio risk term (`Q += RISK_W * Cov`)**: Adds `RISK_W = 24` onto
   `Q` while keeping `trackPull = TRACK_RISK * Cov * book` in `a` (without
   adding `RISK_W * Cov * book`), directly pricing `2 * delta' Cov book` so
   tilts avoid inflating existing portfolio variance and anchor `mean gross`
   near `~0.70`.
3. **Zero-lag delta friction & strict move cap**: Keeps `held = book + prevDelta`
   (zero lag on `headRef` rebalances), raises `DEPTH_ALPHA = 0.048` to utilize
   the move budget (`AIM = 0.088`, hard cap `PER_HOUR = 0.094`), and quantizes
   deltas toward `book`.

## Modified files (3 total)

- `strategy/depth-cov.js` (new 152-line module)
- `strategy/joint-step.js` (4-line hook calling `depthCov.observe` and `depthCov.decide`)
- `docs/changes/depth-level-cov-risk.md` (this note)
