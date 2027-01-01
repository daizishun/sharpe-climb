# Pred-mu pair-cluster + ensemble cost-resilient step

## Motivation

Builds on `feat/pred-mu-snr-v2` (`+1.153`) to strengthen odd-half 2x cost
margin and move utilization while keeping every file well under 300 lines:
- Add mega/meme residual cluster covariance adjustments (`+0.08` / `-0.08`)
- Raise `PRED_W_ENS` to `0.50` and `PRED_IMPACT` to `140` with `PRED_HORIZON = 10.5`
- Lift move budget pacing (`PRED_AIM = 0.094`, `PRED_PER_HOUR = 0.112`)

## Modified files (3 total)

- `strategy/joint-step.js`
- `strategy/pred-mu-step.js`
- `docs/changes/pred-mu-pair-robust.md`
