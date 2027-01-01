# Long-window pool depth-level tilt with flat-entry staging

## Motivation

Read-only diagnostics on the 32 public samples against `main` (`7f07327`)
revealed two large, largely untapped pools orthogonal to the current head book:

1. **Long-window pool depth level (`log c_depth[0]`)**: Relative to each
   pool's own path baseline (after removing market-wide liquidity jumps), pool
   depth level has a within-asset residual IC of `+0.0290` (`t = 6.15`, 26/32
   paths positive) against `head`'s holdings, with only `0.08` correlation to
   `head` weights. Existing modules (`feat-state.js`, `currents.js`) focus on
   short-horizon depth *changes* (`log(c/o)`), which carry much weaker residual
   signal (`+0.0086`), while `relative-signal.js` receives only a small share
   of the final `reconcile.js` drift blend.
2. **Scored hour-0 flat-entry cost (`j = 0`)**: The first scored hour accounts
   for `8.5%` of total path cost (`~30x` the hourly rate of subsequent hours)
   because `reconcile.js` initializes its no-trade center at `0.4 * book`
   instead of flat (`0`), entering expensive/marginal positions from flat
   without charging the true one-way entry hurdle.

## Mechanism (`strategy/depth-tilt.js`)

The entire `head` stack (`joint-step` + `refine` + `reconcile`) is left
untouched so `headRef` is exact at every hour. A lightweight incremental layer
runs directly on `headRef`:

1. **Jump-adjusted long-window depth z-score**: Strips common market-wide
   liquidity jumps (`|median(log(o_depth[0]) - prev_log_c_depth[0])| > 0.085`),
   tracks each symbol's expanding/360h running mean and variance of
   `log(c_depth[0])`, smoothly bounds via `tanh`, and cross-sectionally
   demeans so net market beta is preserved.
2. **Flat-entry staging at `j = 0`**: Starts `held = 0` at `hours === 0` with
   a tighter entry cost horizon (`HORIZON_ENTRY = 7.5`, `IMP_ENTRY = 2.4`) so
   expensive or low-conviction initial entries are shaved/staged over the first
   few hours while strong positions enter immediately.
3. **Hard move-budget rail (`PER_HOUR = 0.093`, `AIM = 0.088`)**: A small
   front-loaded `ADVANCE = 0.45` (repaid by hour `168`) allows hour-0 entry
   staging up to `STEP_CAP = 0.24`, while mathematically guaranteeing path-mean
   `move <= 0.093` on every 504-hour path. Quantization truncates the delta
   toward `headRef` so rounding never expands `move`.

## Generalization rationale

- Zero symbol-specific fitted weights, zero time-of-day dummies, and full
  cross-sectional demeaning.
- Directly targets two structural properties of the market/execution engine
  (pool depth level vs. own baseline and true flat entry at `j = 0`), with
  explicitly bounded move budget (`<= 0.093`).

## Modified files (3 total)

- `strategy/depth-tilt.js` (new 166-line module)
- `strategy/joint-step.js` (4-line hook calling `depthTilt.observe` and
  `depthTilt.decide`, leaving `head` state intact)
- `docs/changes/depth-level-tilt-and-flat-entry.md` (this note)
