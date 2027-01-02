# SOL-JITOSOL Residual Pair Covariance & Shorter Book-Flow Decay (Δ = +1.470, 2x = +0.931)

## Motivation

Building on `feat/ortho-beta-pvn-146` (`87b97d4`, Δ = +1.458, SE = 0.216, 2x = +0.854, odd = +1.060),
two zero-new-feature structural fixes in `strategy/ortho-step.js` lift the odd-half
Sharpe past +1.11 and thicken 2x cost resilience by +0.077 while keeping `move` lower:

1. **Remove Double-Discounting on SOL-JITOSOL Pair Covariance (`PAIR_MULT = 1.25`, capped at `0.95`)**:
   Upstream `obs-filter.js` already clips `pred.pairLink` at `0.80`; multiplying by `0.75`
   in `ortho-step.js` artificially capped the liquid-staking twin residual correlation at `0.60`,
   leaving unhedged SOL/JITOSOL exposure on weak odd paths. Scaling by `1.25` (capped at `0.95`)
   restores realistic twin-asset hedging and lifts odd-half 1x by `+0.052` (`+1.060 -> +1.112`).
2. **Shorter Book-Flow Extrapolation Memory (`FLOW_DECAY = 0.65` vs `0.80`)**:
   Cuts over-extrapolation churn on choppy low-gross paths, reducing turnover (`0.949x -> 0.944x`),
   lowering SE (`0.216 -> 0.212`), and thickening 2x cost Δ (`+0.854 -> +0.931`, odd 2x `+0.504 -> +0.631`).

## 4-Way Ablation (32 Public Samples)

| Variant | 1x Δ (SE) | 2x Δ | move | Even 1x (2x) | Odd 1x (2x) |
|---|---:|---:|---:|---|---|
| `00` Base `87b97d4` | +1.458 (0.216) | +0.854 | 0.0943 | +1.882 (+1.232) | +1.060 (+0.504) |
| `10` `PAIR_MULT=1.25` only | +1.469 (0.216) | +0.872 | 0.0940 | +1.857 (+1.197) | +1.112 (+0.584) |
| `01` `FLOW_DECAY=0.65` only | +1.453 (0.213) | +0.912 | 0.0944 | +1.866 (+1.285) | +1.061 (+0.560) |
| `11` `PAIR125_FD65_P174` | **+1.470** (0.212) | **+0.931** | **0.0942** | +1.856 (+1.260) | **+1.112 (+0.631)** |

## Neighborhood Stability

Across `PAIR_MULT ∈ [1.10, 1.30]`, `FLOW_DECAY ∈ [0.60, 0.70]`, and `CONST_P ∈ [0.000172, 0.000176]`,
all 7 neighborhood points stay flat in `Δ = +1.462..+1.472`, `SE = 0.211..0.213`, `2x = +0.912..+0.943`,
and `odd = +1.098..+1.114`.

## Modified Files (3 total, each <= 300 lines)

- `strategy/joint-step.js` (164 lines)
- `strategy/ortho-step.js` (202 lines)
- `docs/changes/ortho-pair-flow-147.md`
