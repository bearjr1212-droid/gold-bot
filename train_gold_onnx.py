#!/usr/bin/env python3
"""
Train a 6-feature XAUUSD confidence regressor and export a single-output ONNX model.

CSV requirements:
  timestamp/time/date/datetime, open, high, low, close
Optional column: spread

Feature order:
  [direction, ema_gap_pct, rsi_norm, atr_norm, spread_norm, hour_norm]
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# skl2onnx still imports the experimental imputer path; silence that noise.
warnings.filterwarnings(
    "ignore",
    message="Since version 1.10, it is not needed to import enable_iterative_imputer anymore.*",
    category=UserWarning,
)
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType


FEATURE_NAMES = [
    "direction", "ema_gap_pct", "rsi_norm",
    "atr_norm", "spread_norm", "hour_norm",
]


def find_column(df: pd.DataFrame, candidates: tuple[str, ...]) -> str:
    lowered = {str(c).strip().lower(): c for c in df.columns}
    for candidate in candidates:
        if candidate in lowered:
            return lowered[candidate]
    raise ValueError(f"Missing required column. Expected one of: {candidates}")


def ema(series: pd.Series, period: int) -> pd.Series:
    """iMA MODE_EMA: SMA seed, then k = 2 / (period + 1)."""
    values = series.to_numpy(dtype=float)
    out = np.full(len(values), np.nan)
    if period <= 1:
        return series.astype(float)
    if len(values) < period:
        return pd.Series(out, index=series.index)
    out[period - 1] = float(np.mean(values[:period]))
    k = 2.0 / (period + 1.0)
    keep = 1.0 - k
    for i in range(period, len(values)):
        out[i] = values[i] * k + out[i - 1] * keep
    return pd.Series(out, index=series.index)


def rsi(close: pd.Series, period: int) -> pd.Series:
    """iRSI: SMA of the first `period` changes, then Wilder smoothing."""
    delta = close.diff().to_numpy(dtype=float)
    gain = np.where(np.isnan(delta), 0.0, np.maximum(delta, 0.0))
    loss = np.where(np.isnan(delta), 0.0, np.maximum(-delta, 0.0))
    out = np.full(len(close), np.nan)
    if period < 1 or len(close) <= period:
        return pd.Series(out, index=close.index)

    avg_gain = float(np.mean(gain[1:period + 1]))
    avg_loss = float(np.mean(loss[1:period + 1]))

    def reading(avg_g: float, avg_l: float) -> float:
        if avg_l == 0.0:
            return 100.0 if avg_g > 0.0 else 50.0
        return 100.0 - (100.0 / (1.0 + avg_g / avg_l))

    out[period] = reading(avg_gain, avg_loss)
    for i in range(period + 1, len(close)):
        avg_gain = (avg_gain * (period - 1) + gain[i]) / period
        avg_loss = (avg_loss * (period - 1) + loss[i]) / period
        out[i] = reading(avg_gain, avg_loss)
    return pd.Series(out, index=close.index)


def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int) -> pd.Series:
    """iATR: TR from the previous close, SMA seed, then Wilder smoothing."""
    high_v = high.to_numpy(dtype=float)
    low_v = low.to_numpy(dtype=float)
    close_v = close.to_numpy(dtype=float)
    previous = np.empty_like(close_v)
    previous[0] = close_v[0]
    previous[1:] = close_v[:-1]
    true_range = np.maximum(high_v, previous) - np.minimum(low_v, previous)
    true_range[0] = 0.0
    out = np.full(len(close_v), np.nan)
    if period < 1 or len(close_v) <= period:
        return pd.Series(out, index=close.index)
    out[period] = float(np.mean(true_range[1:period + 1]))
    for i in range(period + 1, len(close_v)):
        out[i] = out[i - 1] + (true_range[i] - out[i - 1]) / period
    return pd.Series(out, index=close.index)


def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [str(column).strip().lower() for column in df.columns]

    time_col = find_column(df, ("timestamp", "time", "date", "datetime"))
    timestamps = pd.to_datetime(df[time_col], utc=True, errors="coerce")
    open_col = find_column(df, ("open",))
    high_col = find_column(df, ("high",))
    low_col = find_column(df, ("low",))
    close_col = find_column(df, ("close",))

    result = pd.DataFrame({
        "timestamp": timestamps,
        "open": pd.to_numeric(df[open_col], errors="coerce"),
        "high": pd.to_numeric(df[high_col], errors="coerce"),
        "low": pd.to_numeric(df[low_col], errors="coerce"),
        "close": pd.to_numeric(df[close_col], errors="coerce"),
    })

    try:
        spread_col = find_column(df, ("spread",))
        result["spread"] = pd.to_numeric(df[spread_col], errors="coerce")
    except ValueError:
        result["spread"] = 0.0

    result = result.dropna().sort_values("timestamp").drop_duplicates("timestamp")
    if len(result) < 500:
        raise ValueError("At least 500 valid rows are required.")
    return result.reset_index(drop=True)


def triple_barrier_labels(
    close: pd.Series,
    atr_values: pd.Series,
    horizon: int,
    sl_multiplier: float,
    tp_multiplier: float,
) -> tuple[np.ndarray, np.ndarray]:
    prices = close.to_numpy(dtype=float)
    volatility = atr_values.to_numpy(dtype=float)
    count = len(prices)
    buy = np.zeros(count, dtype=np.int8)
    sell = np.zeros(count, dtype=np.int8)

    for i in range(count - horizon):
        if not np.isfinite(volatility[i]) or volatility[i] <= 0:
            continue
        stop = sl_multiplier * volatility[i]
        target = tp_multiplier * volatility[i]
        start = prices[i]

        for j in range(i + 1, min(i + horizon + 1, count)):
            buy_hit_target = prices[j] >= start + target
            buy_hit_stop = prices[j] <= start - stop
            if buy_hit_target or buy_hit_stop:
                buy[i] = int(buy_hit_target and not buy_hit_stop)
                break

        for j in range(i + 1, min(i + horizon + 1, count)):
            sell_hit_target = prices[j] <= start - target
            sell_hit_stop = prices[j] >= start + stop
            if sell_hit_target or sell_hit_stop:
                sell[i] = int(sell_hit_target and not sell_hit_stop)
                break

    return buy, sell


def build_features(
    df: pd.DataFrame,
    fast_period: int,
    slow_period: int,
    rsi_period: int,
    atr_period: int,
    max_spread: float,
) -> tuple[np.ndarray, np.ndarray]:
    fast = ema(df["close"], fast_period)
    slow = ema(df["close"], slow_period)
    rsi_values = rsi(df["close"], rsi_period)
    atr_values = atr(df["high"], df["low"], df["close"], atr_period)

    # MQL5 evaluates bar 1 (the last completed bar), not bar 0.
    completed_fast = fast.shift(1)
    completed_slow = slow.shift(1)
    completed_rsi = rsi_values.shift(1)
    completed_atr = atr_values.shift(1)
    completed_close = df["close"].shift(1)

    common = pd.DataFrame({
        "ema_gap_pct": (
            (completed_fast - completed_slow) /
            completed_slow.replace(0.0, np.nan)
        ) * 100.0,
        "rsi_norm": (completed_rsi - 50.0) / 50.0,
        "atr_norm": (
            completed_atr / completed_slow.replace(0.0, np.nan)
        ) * 100.0,
        "spread_norm": df["spread"].clip(lower=0.0) / max(max_spread, 0.01),
        "hour_norm": df["timestamp"].dt.hour.astype(float) / 23.0,
    })

    buy_label, sell_label = triple_barrier_labels(
        df["close"], atr_values, 24, 1.5, 3.0
    )
    buy_label = np.concatenate(([0], buy_label[:-1]))
    sell_label = np.concatenate(([0], sell_label[:-1]))

    buy_mask = (
        (fast.shift(2) <= slow.shift(2)) &
        (completed_fast > completed_slow) &
        (completed_rsi > 50.0) &
        (completed_rsi < 72.0) &
        (completed_close > completed_fast)
    ).to_numpy(dtype=bool)

    sell_mask = (
        (fast.shift(2) >= slow.shift(2)) &
        (completed_fast < completed_slow) &
        (completed_rsi < 50.0) &
        (completed_rsi > 28.0) &
        (completed_close < completed_fast)
    ).to_numpy(dtype=bool)

    buy = common.copy()
    buy["direction"] = 1.0
    buy["label"] = buy_label
    buy["_row"] = np.arange(len(buy))
    buy = buy.loc[buy_mask]

    sell = common.copy()
    sell["direction"] = -1.0
    sell["label"] = sell_label
    sell["_row"] = np.arange(len(sell))
    sell = sell.loc[sell_mask]

    data = pd.concat([buy, sell], ignore_index=True).sort_values(
        "_row", kind="stable"
    )
    data = data.replace([np.inf, -np.inf], np.nan).dropna()
    X = data[FEATURE_NAMES].to_numpy(dtype=np.float32)
    y = data["label"].to_numpy(dtype=np.int64)
    return X, y


def chronological_split(X: np.ndarray, y: np.ndarray, test_fraction: float):
    split = int(len(X) * (1.0 - test_fraction))
    return X[:split], X[split:], y[:split], y[split:]


def export_onnx(model, path: Path) -> None:
    """Write the EA contract: float input [batch, 6] -> float output [batch, 1]."""
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx_model = convert_sklearn(
        model,
        initial_types=[("features", FloatTensorType([None, 6]))],
        target_opset=17,
    )
    path.write_bytes(onnx_model.SerializeToString())
    validate_onnx_contract(path)


def validate_onnx_contract(path: Path) -> None:
    import onnxruntime as ort

    session = ort.InferenceSession(path.read_bytes())
    inputs = session.get_inputs()
    outputs = session.get_outputs()
    if len(inputs) != 1 or list(inputs[0].shape) != [None, 6]:
        raise RuntimeError(f"ONNX input must be [batch, 6], got {inputs!r}")
    if len(outputs) != 1 or list(outputs[0].shape) != [None, 1]:
        raise RuntimeError(f"ONNX output must be [batch, 1], got {outputs!r}")
    if inputs[0].type != "tensor(float)" or outputs[0].type != "tensor(float)":
        raise RuntimeError("ONNX tensors must be float32 for the MQL5 EA.")
    sample = np.zeros((1, 6), dtype=np.float32)
    result = session.run(None, {inputs[0].name: sample})[0]
    if result.shape != (1, 1) or not np.isfinite(result).all():
        raise RuntimeError(f"ONNX dry-run returned {result!r}")


def select_training_window(
    df: pd.DataFrame,
    days: int,
    history_months: int,
    month_step: int,
) -> pd.DataFrame:
    latest_timestamp = df["timestamp"].max()
    if history_months > 0:
        if month_step < 1:
            raise SystemExit("--month-step must be at least 1.")
        cutoff = latest_timestamp.replace(
            day=1, hour=0, minute=0, second=0, microsecond=0
        ) - pd.DateOffset(months=history_months)
        window = df[df["timestamp"] >= cutoff].copy()
        latest_month_index = latest_timestamp.year * 12 + latest_timestamp.month - 1
        month_numbers = (
            window["timestamp"].dt.year * 12 +
            window["timestamp"].dt.month - 1
        )
        keep = (latest_month_index - month_numbers) % month_step == 0
        return window.loc[keep].copy()

    week_start = latest_timestamp - pd.to_timedelta(days, unit="D")
    return df[df["timestamp"] >= week_start].copy()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True, type=Path)
    parser.add_argument("--out", type=Path, default=Path("gold_swing_model.onnx"))
    parser.add_argument("--test-fraction", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--days",
        type=int,
        default=7,
        help="Train on this many most recent days in the CSV.",
    )
    parser.add_argument(
        "--quick",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use fewer boosted iterations for a fast training run.",
    )
    parser.add_argument(
        "--history-months",
        type=int,
        default=0,
        help="Instead of --days, use this many months of history.",
    )
    parser.add_argument(
        "--month-step",
        type=int,
        default=3,
        help="Keep every Nth month within --history-months.",
    )
    args = parser.parse_args()
    if not 0.05 <= args.test_fraction < 0.50:
        raise SystemExit("--test-fraction must be between 0.05 and 0.49.")
    if args.days < 1:
        raise SystemExit("--days must be at least 1.")
    if args.history_months < 0:
        raise SystemExit("--history-months cannot be negative.")

    df = load_data(args.csv)
    df = select_training_window(
        df,
        days=args.days,
        history_months=args.history_months,
        month_step=args.month_step,
    )
    if len(df) < 100:
        raise ValueError(
            f"--days={args.days} leaves only {len(df)} rows; provide denser or longer data."
        )

    X, y = build_features(
        df,
        fast_period=21,
        slow_period=50,
        rsi_period=14,
        atr_period=14,
        max_spread=0.60,
    )
    if len(y) == 0:
        raise ValueError(
            "No EMA-crossover candidates in the selected window. "
            "Use a longer --days or --history-months range."
        )
    if len(np.unique(y)) != 2:
        raise ValueError("Training data has fewer than two target classes.")

    X_train, X_test, y_train, y_test = chronological_split(
        X, y, args.test_fraction
    )
    if len(X_train) == 0 or len(X_test) == 0:
        raise ValueError(
            f"Not enough crossover samples ({len(X)}) for "
            f"--test-fraction {args.test_fraction}."
        )
    model = make_pipeline(
        StandardScaler(),
        HistGradientBoostingRegressor(
            learning_rate=0.05,
            max_iter=80 if args.quick else 250,
            max_leaf_nodes=31,
            l2_regularization=1.0,
            random_state=args.seed,
        ),
    )
    model.fit(X_train, y_train)

    probabilities = np.clip(model.predict(X_test), 0.0, 1.0)
    print(
        f"Date range: {df['timestamp'].min().isoformat()} "
        f"to {df['timestamp'].max().isoformat()}"
    )
    print(
        f"Source rows: {len(df)} | Candidates: {len(X)} "
        f"| Train: {len(X_train)} | Test: {len(X_test)}"
    )
    print(f"Positive rate: {float(y.mean()):.4f}")
    if len(np.unique(y_test)) < 2:
        print("ROC-AUC: n/a (test fold has a single class)")
        print("PR-AUC: n/a (test fold has a single class)")
    else:
        print(f"ROC-AUC: {roc_auc_score(y_test, probabilities):.4f}")
        print(f"PR-AUC: {average_precision_score(y_test, probabilities):.4f}")
    print(f"Brier score: {brier_score_loss(y_test, probabilities):.4f}")

    export_onnx(model, args.out)

    metadata = {
        "feature_names": FEATURE_NAMES,
        "input_shape": [1, 6],
        "output_shape": [1, 1],
        "model_type": "hist_gradient_boosting_regressor",
        "fast_ema_period": 21,
        "slow_ema_period": 50,
        "rsi_period": 14,
        "atr_period": 14,
        "atr_sl_multiplier": 1.5,
        "atr_tp_multiplier": 3.0,
        "triple_barrier_horizon": 24,
        "max_spread": 0.60,
        "target_opset": 17,
    }
    metadata_path = args.out.with_suffix(".json")
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Wrote {args.out}")
    print(f"Wrote {metadata_path}")


if __name__ == "__main__":
    main()
