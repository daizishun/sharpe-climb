# Zero-lag delta-space pool depth-level tilt

## Motivation & Attribution

Previous outer-layer attempts (`feat/post-reconcile-v2`, `feat/open-gap-alignment`,
and `feat/depth-level-tilt`) all showed the same signature: large cost savings
(`+0.6` to `+1.15` Sharpe) paired with severe gross decay (`-2.5` to `-3.3`
Sharpe). The root cause was placing L1/L2 trading friction on total weights `w`
against `w_{t-1}`: the resulting deadband exceeded the incremental alpha gradient
and caused the outer layer to lag `headRef`'s rebalances by 1–2 hours, spending
the `0.09` move budget on slowing down `headRef` rather than expressing the
orthogonal signal.

## Mechanism (`strategy/depth-delta.js`)

This branch performs a clean ablation of the strongest orthogonal pool found in
the diagnostic probes—within-symbol standardized `log(c_depth[0])` level
(`+0.0290` residual IC vs `headRef`, `t = 6.15`, 26/32 paths positive, `0.08`
correlation with head weights)—without `j = 0` entry ramping:

1. **Zero-lag delta-space friction**: Sets the `settle` no-trade anchor to
   `held = headRef + prevDelta` so `|w - held| = |delta_t - delta_{t-1}|`.
   Every rebalance of `headRef` is passed through with zero lag; friction only
   damps high-frequency jitter in the persistent depth-level overlay itself
   (`HORIZON = 36`, `IMP_D = 0.35`).
2. **Causal jump-stripped depth level**: Strips market-wide liquidity jumps via
   the cross-sectional median of `log(o_depth[0]) - prev_log(c_depth[0])`,
   standardizes each symbol's adjusted `log(c_depth[0])` against its own
   240-hour running mean and variance, clips to `[-3, 3]`, cross-sectionally
   demeans (zero net market-beta shift), and applies a 3-hour smoothing filter.
3. **Strict move guardrail**: `AIM = 0.088`, `PER_HOUR = 0.094` (`<= 0.095`),
   `EARLY_RATE = 0.094`, `ADVANCE = 0.25` (repaid over 168h), and toward-`book`
   delta quantization guarantee 504-hour mean move stays strictly under `0.094`.

## Modified files (3 total)

- `strategy/depth-delta.js` (new 164-line zero-lag delta optimizer)
- `strategy/joint-step.js` (4-line hook calling `depthDelta.observe` and `depthDelta.decide`)
- `docs/changes/depth-delta-tilt.md` (this note)
