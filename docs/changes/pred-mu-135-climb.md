# Pred-mu anchor-scaled step (1.35+ target candidate)

## Motivation

`sweep_135_v6.mjs` found that scaling the `headRef` anchor (`ALPHA_HEAD = 0.20`)
lifts 32-sample in-sample delta from `+1.081` to `+1.371` (`2x cost delta
+1.203`, `mean gross 0.544`, `turnover_ratio 0.766`, split-half `+1.703 / +1.042`).
Split cleanly into `strategy/joint-step.js` + `strategy/pred-mu-step.js`.

## Modified files (3 total)

- `strategy/joint-step.js`
- `strategy/pred-mu-step.js`
- `docs/changes/pred-mu-135-climb.md`
