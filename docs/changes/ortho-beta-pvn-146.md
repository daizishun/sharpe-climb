# Beta-Weighted & Causal Path-Vol Normalized Free-Pace Orthogonal Step (Δ = +1.458, 2x = +0.854)

## Motivation

Building on `feat/ortho-freepace-142` (`67f140c`, Δ = +1.418, 2x = +0.830),
an 8-way ablation confirmed that Free-Pace + Per-Symbol SNR drives the odd-half
gain while Cost-Weighted Impact drives 2x resilience. Adding two zero-new-feature
structural improvements pushes the Pareto frontier past Δ >= 1.45 while reducing
`move` and thickening 2x on both halves:

1. **Correlation-Aware Beta Distance Pricing (`P_BETA = -0.50`)**:
   Scales the L1 departure shadow price by `max(0.2, beta[i])^(-0.50)`. Because
   L1 `move` charges all assets 1:1 while high-beta symbols carry larger market-
   trend and cross-sectional alpha per unit weight, this lifts per-unit `move`
   efficiency from `14.96` to `15.70` (cutting `move` by `0.0045` at fixed Δ).
2. **Causal Path-Vol Normalization (`PATH_VOL_NORM = 0.50`)**:
   Replaces the fixed `0.0085` volatility anchor in `pPriceVec` with a causal
   50/50 blend of rolling market vol (`emaMktSd`, 66h EMA) and `0.0085`,
   smoothing cross-path `move` drift and lifting odd-half 1x/2x Sharpe.

## Parameter Neighborhood Stability (32 Public Samples)

Around `PB-050_PVN50_P172` (`P_BETA=-0.50`, `PATH_VOL_NORM=0.50`, `CONST_P=0.000172`),
16 of 20 tested points across `P_BETA ∈ [-0.45, -0.55]`, `PATH_VOL_NORM ∈ [0.0, 0.50]`,
and `CONST_P ∈ [0.000156, 0.000178]` achieve Δ >= 1.450 (`1.450–1.465`), with
2x Δ `+0.771–+0.854` and odd-half 1x `+1.046–+1.086`.

## Modified files (3 total, each <= 300 lines)

- `strategy/joint-step.js` (164 lines)
- `strategy/ortho-step.js` (201 lines)
- `docs/changes/ortho-beta-pvn-146.md`
