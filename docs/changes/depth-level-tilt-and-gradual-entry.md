# Cross-sectional depth-level tilt and gradual flat-entry ramp

## Motivation

Diagnostic probes on the 32 public samples against `main` (`7f07327`) identified
two large, nearly orthogonal recovery pools untouched by the current head:

1. **Relative pool depth level (`log c_depth[0]` vs own history)**: Within-symbol
   standardized log depth level has `+0.0421` within-path IC and `+0.0290`
   residual IC against the head portfolio (`t = 6.15`, 26/32 paths positive,
   correlation with head weights only `0.08`). Existing head layers weight
   short-horizon depth *changes* (which are weak, `+0.0066` IC) or give depth
   level minimal weight inside `reconcile.js`.
2. **First-hour (`j = 0`) flat-entry shock**: At scored hour `0`, the head
   portfolio jumps immediately from flat (`0`) to `~0.62` gross because
   `reconcile.js` anchors `held = 0.4 * book`. That single hour absorbs `8.5%`
   of total path cost (`-0.00377` net vs `+0.00039` in subsequent hours),
   creating a sharp return variance spike—especially under 2x costs.

## Mechanism (`strategy/depth-tilt.js`)

Keeps `joint-step`, `refine`, and `reconcile` 100% untouched so `headRef` is the
exact head book at every hour, and adds a single bounded outer optimizer:

1. **Causal jump-stripped depth level**: On every closed bar (warm-up + scored),
   strips market-wide liquidity jumps via the cross-sectional median of
   `log(o_depth[0]) - prev_log(c_depth[0])`, tracks each symbol's own
   long-window (`240h`) running mean and variance of adjusted `log(c_depth[0])`,
   clips and cross-sectionally demeans the z-score (preserving net market beta),
   and applies a light 3h smoothing filter.
2. **Gradual flat-entry ramp (`j = 0, 1, 2`)**: Starts `held` at true zero on
   `j = 0` and ramps the quadratic tracking center (`0.58 -> 0.82 -> 0.94 -> 1.0`)
   while charging real `costs[i]`, smoothing the entry variance shock at `<0.001`
   average move cost over 504 hours.
3. **Hard move-budget guardrail (`PER_HOUR = 0.094`)**: Targets `AIM = 0.088`
   with `PER_HOUR = 0.094`, `EARLY_RATE = 0.095`, small repayable advance
   (`0.6` over `168h`), and toward-`headRef` delta quantization so mean move
   cannot exceed `0.094` on any 504-hour path.

## Modified files (3 total)

- `strategy/depth-tilt.js` (new 170-line module)
- `strategy/joint-step.js` (4-line hook calling `depthTilt.observe` and `depthTilt.decide`)
- `docs/changes/depth-level-tilt-and-gradual-entry.md` (this note)
