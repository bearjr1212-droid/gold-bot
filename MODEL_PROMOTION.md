# Model promotion and validation

## Artifacts

Per symbol a training run produces:

- `{symbol}_swing_model.onnx` — the deployed model.
- `{symbol}_swing_model.json` — feature order, label horizon, calibration, and
  training-window metadata.
- `{symbol}_swing_model.validation.json` — purged walk-forward folds, one-shot
  chronological holdout metrics, cost source, and label assumptions.
- `ONNX_MANIFEST.json` — SHA-256 and size for every ONNX artifact.

The live contract is exactly ten float32 features in this order:
`direction, ema_gap_pct, rsi_norm, atr_norm, spread_norm, hour_norm,
mom_slope_norm, vol_regime, spread_trend, ema_distance_pct`.
Evaluation-only feature subsets (such as the constant-spread base8 subset)
must not be exported.

## Promotion checklist

1. Training succeeds without exceptions and writes a validation report.
2. The report shows purged walk-forward folds and a one-shot chronological
   holdout. The holdout must not have been used to select the configuration
   or confidence threshold.
3. Labels include horizon-expiry exits; simulations use actual entry/exit
   prices, risk-normalized R (win = target/stop R, loss = -1R), and explicit
   spread, slippage, and commission.
4. The ONNX model loads, has one `[batch, 1]` float32 output, and produces
   finite predictions on the ten-feature contract.
5. The classifier is calibrated on held-out data (chronological folds, or
   cross-validated for the final all-data model).
6. The manifest is regenerated and `verify_manifest` reports no problems.
7. The dashboard/EA loads the promoted model only after the checksum check.

## No-edge rule

A positive in-sample or walk-forward AUC is not sufficient. Do not promote a
model for live trading when the one-shot holdout net expectancy after realistic
costs is negative or when the holdout has too few trades to be informative.
Record the holdout result in the validation report and reject the candidate
rather than selecting it from the same data used for tuning.

## M1/M5 scalper data requirement

The proposed 5–25 minute scalpers need M1 (or tick) execution data plus M5/M15
confirmation data. This repository currently contains M15 CSV history only; no
M1 or M5 feed is present. The trainer is configurable for faster/slower EMA,
RSI, and ATR periods (`--fast-ema`, `--slow-ema`, `--rsi-period`,
`--atr-period`) and supports short horizons in bars, but it does not fabricate
missing lower-timeframe data. A dual-timeframe EA should not be enabled until
M1 execution and M5/M15 confirmation data are supplied and validated with the
same purged, cost-inclusive protocol. On a netting account, opposite-direction
positions are correlated and may modify/close the existing position rather
than opening a separate one.

## Reject criteria

- Missing or empty validation report.
- Non-finite predictions or input schema mismatch.
- Checksum mismatch or missing manifest entry.
- Holdout net expectancy at or below zero after costs, or insufficient holdout
  trades to judge the result.
- Degraded held-out metrics relative to the prior accepted model by more than
  the configured tolerance.

## Deployment order

Update `ONNX_MANIFEST.json` first, verify it, then swap the `.onnx` file and
re-verify. Keep the previous manifest until the new model passes a smoke test.