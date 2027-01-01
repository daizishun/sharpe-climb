# Sharpe Sprint Summary (Target: Δ ≥ 1.35)

Date: 2027-01-02 (AEDT)
Repository: `daizishun/sharpe-climb` (base `main` @ `7f0732778f08141d10b1b0e3d21fbd107882589e`)
Scope: Documentation-only summary commit (no `make.fun` submission).

## Candidate Ledger (32 Public Samples)

| Branch / Probe | Commit | 1x Δ (SE) | move | mean gross | 2x Cost Δ | Split-Half (Even / Odd) | Status |
|---|---|---:|---:|---:|---:|---|---|
| `feat/pred-mu-snr-v2` | `b75ab3382bdaebc7ce0bc95bb191a9b5210348ef` | +1.153 (0.279) | 0.0939 | 0.647 | +0.447 | +1.604 / +0.699 (odd 2x +0.008) | Highest compliant 1x Δ (< 1.35) |
| `feat/pred-mu-pair-robust` | `0db5a994fdaa5fab023768359d97301bce1fc886` | +1.081 (0.302) | 0.0988 | 0.639 | +0.742 | +1.354 / +0.813 (odd 2x +0.544) | Thickest 2x cost margin (even move 0.1017) |
| `feat/pred-mu-135-climb` | `97c75ab10a7f494566be9f22ef631d29e79a620c` | +1.371 (0.276) | 0.1962 | 0.544 | +1.203 | +1.703 / +1.042 | Exceeds 1.35, fails `move <= 0.10` |
| `sweep_strict_135` (`probe/upstream-diag`) | `fa91b5a9118a4b999b57b95f09040748f7f875da` | +0.828 (0.258) | 0.0887 | 0.648 | +0.400 | +1.000 / +0.658 | Strict head-anchored baseline (< 1.35) |

## Key Findings

1. **Direct `reconcile.js` overrides & 13 extra K-line features** did not yield durable gains; `feat-state.js` 104-feature signals remain the primary alpha source.
2. **Constraint boundary**: Under strict `headRef` anchoring and `move <= 0.10`, 32-sample in-sample Δ plateaus around `1.08–1.15`.
3. **Reaching Δ >= 1.35** required shrinking the `headRef` anchor (`ALPHA_HEAD = 0.20` in `feat/pred-mu-135-climb`), which pushed Δ to `+1.371` and 2x Cost Δ to `+1.203`, but raised `move` to `0.1962` (violating `move <= 0.10`).

## Next Decision

- Do **not** submit `make.fun` automatically.
- Pick between `feat/pred-mu-snr-v2` (higher 1x Δ, thinner odd-half 2x), `feat/pred-mu-pair-robust` (thicker 2x, tighter even-half move), or further upstream/constraint redesign.
