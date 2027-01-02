# Stop-Loss Archive: `main` @ `7f07327`

- **Date**: 2027-01-02 (AEDT)
- **Repo / Base Branch / Commit**: `daizishun/sharpe-climb` / `main` / `7f0732778f08141d10b1b0e3d21fbd107882589e`
- **Scope**: 32 backtest samples (sandbox `run_sandbox(inline_node)`, no push to `main`, no `make.fun` submission)
- **Final Ruling Ref**: Muse `om_x100b7cba98a030a0ed3ae944190fdee` (2027-01-02 23:28 AEDT)

## 1. Decision & Archive Status

- **Action**: **Close current signal pool / candidate set**; do not submit any version to `make.fun`, do not re-run backtest confirmation.
- **Baseline Retention**: Retain `FULL` strictly as a control reference; permanently close the `challenger.js` direction.
- **Target Gap**: Base `RP14+PC-05+0.5×R0008` (`Δ +0.307`, `z 5.16`, `2x +0.252`, `move 0.0487`, `gross 0.716`, `18/32`, even/odd `+0.373/+0.254`) remains far below `Δ ≥ 1.35` / `1.50+`.

## 2. Full Experiment Matrix (7 Routes vs. Base `Δ +0.307`)

| # | Route / Representative Probe | Δ (1x) | 2x Δ | move | Disposition & Reason |
|---:|---|---:|---:|---:|---|
| 0 | Base `RP14+PC-05+0.5×R0008` | `+0.307` | `+0.252` | `0.0487` | Reference base (do not submit standalone) |
| 1 | Proxy stacking (`trend/flow/drift/currents`) | `+0.361` (best `single_drift`)<br>`+0.113 ~ +0.201` (pairs) | `drift +0.505`, `trend +0.077`, `currents -0.272`, pairs negative | `0.0570 ~ 0.0719` | **Rejected**: `drift` only `5/32`; pairs collinear & 2x degraded |
| 2 | `pair.js` (90 lines, `pairMult=1.2`) | `+0.282` (same-script base `+0.263`) | `+0.235` | `0.0487` | **Stop-loss**: incremental `+0.019 < +0.30`, win rate dropped `21/32 → 19/32` |
| 3 | `challenger.js` (192 lines, `chalBlend=0.5`) | `-1.150` | `-1.608` | `0.1587` | **Permanently closed**: `0/32`, even/odd both negative, `move > 0.10` |
| 4 | `drift-phases.js` (269 lines, `IN_STRESS=0.2`) | `+0.275` | `+0.178` | `0.0520` | **Stop-loss**: incremental `-0.032 < +0.30`, ~2.7% stressed coverage |
| 5 | `anchor.js` (109 lines, `w=0.25`) | `+0.345` | `+0.276` | `0.0790` | **Stop-loss**: incremental `+0.038 < +0.30`, `z 2.65`, `10/32`, fold 1 `-0.016` |
| 6 | New signal pool (raw → normalized sweep) | Raw `-23.043 ~ -0.622`<br>Best `cost_carry z` `+0.390` | Raw negative<br>Best `+0.274` | Raw `0.1638+`<br>Best `0.0678` | **Pool closed**: missed `+0.60` dead-line (`xs_mom_6h` `0/32`, `low_vol_tilt` degraded) |
| 7 | Turnover + horizon/decay | `deadband_0.005`: `+0.334`<br>`h24_dec180_flow0.88`: `-0.478` | `deadband`: `+0.371`<br>`h24`: `-2.871` | `deadband`: `0.0523`<br>`h24`: `0.1175` | **Closed**: `deadband` is marginal only; longer horizon/slower decay backfired |

## 3. Critical Lessons (Must Carry Forward)

1. **Severe `FULL` Platform Decay (`+1.470 → +0.337`)**: Local sample gains on `FULL` (`Δ +1.470`) decayed to `+0.337` on the platform and were rejected. Do not chase in-sample spikes or treat `FULL` as a submission target; keep it strictly as a control reference.
2. **Policy Rejection on Complexity / Duplication**: Prior candidates triggered policy rejections due to per-file size (`≤ 300` lines), cyclomatic/structural complexity, and code duplication. Always audit file length, modularity, and duplication before proposing or pushing changes.
3. **Scale & Coupling Fragility**: Unaligned cross-sectional tilts blow up `move` (`0.16+`) and flip `2x` negative; `z`-normalized `cost_carry` stayed bounded under `±30%` perturbations (`≤ 0.021` drop) but still fell short of `+0.60` and `1.35/1.50+`.
4. **Turnover Controls Are Cost Cushions, Not Alpha**: `deadband_0.005` improves `2x` (`+0.252 → +0.371`) with minimal `Δ` lift (`+0.334`), while `h24_dec180_flow0.88` severely degrades both `Δ` (`-0.478`) and `2x` (`-2.871`).

## 4. Restart Gate for Future Work

- Do not stack proxies or fine-tune coefficients on `main` (`7f07327`).
- Before writing full code for any structural new signal, report and pass all four items:
  1. Mechanism hypothesis
  2. Same-sign split-half with small gap
  3. `2x > 0`
  4. `move ≤ 0.10`
- Enforce immediate stop-loss if first-round incremental `Δ < +0.30`.
