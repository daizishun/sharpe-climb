# Free-Pace SNR-Weighted Orthogonal Trend & Liquidity Step (Δ = +1.418, 2x = +0.830)

## Motivation

Building on `feat/ortho-trend-depth-135` (`8129a12`, Δ = +1.371, 2x = +0.646),
three structural optimizer upgrades push the Pareto frontier outward in both 1x
Sharpe gain and 2x cost resilience while keeping `move <= 0.095`:

1. **Free-Pace Lagrange Budget Allocation (`PACE_K: 1.8 -> 0.5`, `ADVANCE: 3.0 -> 8.0`, `STEP: 0.50 -> 0.80`)**:
   Relaxes uniform per-hour `move` rationing so the solver concentrates budget
   into high-conviction/resonance hours and stays quiet in low-SNR hours.
2. **Per-Symbol SNR Distance Pricing (`SYM_SNR_P = 0.6`, centered at `|zMu| = 0.30`)**:
   Lowers the L1 departure shadow price on high-SNR symbols and raises it on
   noisy symbols, improving per-unit `move` efficiency and lowering SE.
3. **Cost-Weighted Impact Damping (`COST_IMP = 0.5`, `WHOLE = 170`)**:
   Scales quadratic turnover damping by `(costs[i] / 0.005)^0.5`, cutting
   wasteful churn on expensive symbols and doubling odd-half 2x resilience.

## Parameter Neighborhood Stability (32 Public Samples)

Around the selected center (`SS06_P168`: `SYM_SNR_P=0.6`, `CONST_P=0.000168`,
`COST_IMP=0.5`, `WHOLE=170`, `PACE_K=0.5`, `W_ENS=0.48`), perturbations across
`SYM_SNR_P ∈ [0.4, 0.6]`, `CONST_P ∈ [0.000168, 0.000180]`, `PACE_K ∈ [0.4, 0.5]`,
`COST_IMP ∈ [0.5, 0.6]`, and `W_ENS ∈ [0.48, 0.50]` stay on a wide flat plateau:
- 1x Δ: `+1.394` to `+1.418` (SE `0.208–0.215`)
- move: `0.0913` to `0.0948` (even-half `0.0952–0.0983`)
- 2x Cost Δ: `+0.810` to `+0.833` (odd-half 2x `+0.433` to `+0.473`)

## Modified files (3 total, each ≤ 300 lines)

- `strategy/joint-step.js` (164 lines)
- `strategy/ortho-step.js` (198 lines)
- `docs/changes/ortho-freepace-142.md`
