# Pred-mu SNR-tilted L1-budgeted reconciliation step (v2)

## Motivation

Builds on `feat/pred-mu-joint-step` (`+1.104`) by adding a gentle SNR tilt
(`PRED_SNR_TILT = 0.30`) toward high-conviction `pred.mu` hours/symbols,
lifting 32-sample in-sample delta to `+1.153` (`2x cost delta +0.447`,
`move 0.0939`, split-half `+1.604 / +0.699`). Logic is split cleanly into
`strategy/pred-mu-step.js` so each file stays well under 300 lines.

## Modified files (3 total)

- `strategy/joint-step.js`
- `strategy/pred-mu-step.js`
- `docs/changes/pred-mu-snr-v2.md`
