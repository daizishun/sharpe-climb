# Open-to-open execution alignment and signed 5-minute opening-gap tilt

## Motivation

In `tools/engine.mjs`, target weights emitted at the close of hour $t$ execute
at the next hour's open (`bar.o`, five minutes into hour $t+1$) and earn the
open-to-open return $\log(o_{t+2} / o_{t+1})$. However, the drift models in
`main` (`tide.js`, `own-drift.js`, `currents.js`, `feat-state.js`) are all
fitted to close-to-close returns $\log(c_{t+1} / c_t)$, and `reconcile.js` /
`feat-state.js` use the 5-minute opening gap only in squared form for variance
estimation.

This change introduces a single orthogonal structural layer
(`strategy/open-gap.js`) directly on top of the untouched `head` book
(`joint-step` + `refine` + `reconcile`):

1. **Open-to-open vs. close-to-close idiosyncratic drift differential**:
   Strips the common market move via precision-weighted cross-sectional
   regression using `tide.betas` and `tide.own`, then tracks the robust
   Student-t filtered difference between open-to-open and close-to-close
   idiosyncratic returns (`emaOO - emaCC`, 18h half-life).
2. **Signed 5-minute opening-gap flow & disagreement reversal**:
   Computes the signed 5-minute opening gap relative to the linear hourly path
   (`log(o/prev_c) - r_cc/12`), normalized by its theoretical $\sqrt{1/12}$
   volatility scale, alongside the 55-minute body (`log(c/o)`). Combines
   persistent cross-sectional gap flow with a reversal term when the opening
   gap contradicts the subsequent 55-minute body, and cross-sectionally
   demeans the resulting alpha so net market beta is unchanged.
3. **Pure delta optimization centered on `headRef` with strict move bound**:
   Maximizes the incremental open-gap alpha minus tracking-error variance
   against `headRef`, linear and quadratic cost penalties (starting from flat
   `held = 0` on scored hour 0), and an adaptive L1 distance price targeting
   `AIM = 0.088`. Quantization truncates the delta toward `headRef` after the
   gross and distance projections so rounding never pushes `move` past `limit`.

## Generalization rationale

- Reuses zero existing alpha terms and introduces no asset-specific fitted
  weights or time-of-day dummies; every component is dimensionless,
  cross-sectionally demeaned, and Student-t bounded.
- Leaves all upstream head state (`joint-step`, `refine`, `reconcile`) intact
  so the `headRef` tracking center is exact and the move budget is spent solely
  on the orthogonal execution-alignment signal.

## Modified files (3 total)

- `strategy/open-gap.js` (new 179-line module)
- `strategy/joint-step.js` (4-line hook calling `openGap.observe` and `openGap.decide`)
- `docs/changes/open-to-open-gap-alignment.md` (this note)
