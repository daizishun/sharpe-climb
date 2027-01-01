# Undiluted causal depth-level alpha and tightened trade friction inside `reconcile.js`

## Attribution of `feat/reconcile-structural-depth` (`34839ab`)

`34839ab` was the first candidate to turn positive (`Δ = +0.019`, `move = 0.0632`),
but suffered from two exact implementation flaws:

1. **Inverted `ratio` sign cut `trade[i]` by ~36%**: Because `costs[i] / sigma[i]`
   averages `~0.64`, `ratio = log(costs[i] / sigma[i]) - 0.4` is strongly negative
   (`~ -0.84`). Changing `exp(-0.38 * ratio - shock)` to `exp(+0.15 * ratio)`
   dropped the trade multiplier from `~1.38` to `~0.88`, inflating turnover by
   `+4.3%` and turning 2x-cost delta negative (`-0.101`).
2. **Depth-level signal was diluted by 33% and under-weighted**: Adding
   `0.032 * depth[i] * sigma[i]` *before* `a[i] += 0.33 * (arithmetic - a[i])`
   shrunk its effective weight to `0.0214`, leaving `move = 0.0632` well below
   the `~0.09` budget.

## Changes in `strategy/reconcile.js`

1. **Undiluted causal depth-level alpha (`DEPTH_W = 0.068`)**: Moves the exact
   causal 240h + expanding relative depth-level term *after* the `0.33` blend
   in `forecast()`, giving ~3x effective strength without extra outer layers.
2. **Restore `ratio` sign and tighten trade friction**: Restores `-0.38 * ratio`,
   replaces `-shock` with `+0.15 * max(0, shock)` (never discounting trade
   thresholds during volatility spikes), and tightens `HORIZON` from `13` to
   `11.5` to pull turnover below head (`< 1.0x`) and lift 2x-cost delta.
3. **Retain `j = 0` flat entry & rebalance risk/budget**: Keeps `held.fill(0)`
   at scored hour 0, sets `FACTOR = 0.85`, `WHOLE = 142` (anchoring mean gross
   near `~0.70`), and relaxes `TRACKING` slightly (`102 -> 92`) so the stronger
   depth signal uses `~0.08–0.09` move.

## Modified files (2 total)

- `strategy/reconcile.js` (269 lines)
- `docs/changes/reconcile-depth-v2.md` (this note)
