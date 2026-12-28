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
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
)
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

    has_spread_column = True
    try:
        spread_col = find_column(df, ("spread",))
        result["spread"] = pd.to_numeric(df[spread_col], errors="coerce")
    except ValueError:
        has_spread_column = False
        result["spread"] = 0.0

    result = result.dropna().sort_values("timestamp").drop_duplicates("timestamp")
    if len(result) < 500:
        raise ValueError("At least 500 valid rows are required.")
    result = result.reset_index(drop=True)
    result.attrs["spread_available"] = has_spread_column
    return result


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
    if horizon < 1:
        raise ValueError("horizon must be at least 1")
    sample_count = count - horizon
    if sample_count <= 0:
        return buy, sell

    start = prices[:sample_count]
    stop = sl_multiplier * volatility[:sample_count]
    target = tp_multiplier * volatility[:sample_count]
    valid = np.isfinite(volatility[:sample_count]) & (volatility[:sample_count] > 0)
    buy_resolved = np.zeros(sample_count, dtype=bool)
    sell_resolved = np.zeros(sample_count, dtype=bool)

    for offset in range(1, horizon + 1):
        future = prices[offset:offset + sample_count]

        buy_active = valid & ~buy_resolved
        buy_target = future >= start + target
        buy_stop = future <= start - stop
        buy_hit = buy_active & (buy_target | buy_stop)
        buy[:sample_count][buy_hit] = (buy_target & ~buy_stop)[buy_hit]
        buy_resolved |= buy_hit

        sell_active = valid & ~sell_resolved
        sell_target = future <= start - target
        sell_stop = future >= start + stop
        sell_hit = sell_active & (sell_target | sell_stop)
        sell[:sample_count][sell_hit] = (sell_target & ~sell_stop)[sell_hit]
        sell_resolved |= sell_hit

    return buy, sell


def build_features(
    df: pd.DataFrame,
    fast_period: int,
    slow_period: int,
    rsi_period: int,
    atr_period: int,
    max_spread: float,
    include_validation_data: bool = False,
) -> tuple[np.ndarray, ...]:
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

    buy_rows = np.flatnonzero(buy_mask)
    sell_rows = np.flatnonzero(sell_mask)
    rows = np.concatenate((buy_rows, sell_rows))
    directions = np.concatenate((
        np.ones(len(buy_rows), dtype=np.float32),
        -np.ones(len(sell_rows), dtype=np.float32),
    ))
    labels = np.concatenate((buy_label[buy_rows], sell_label[sell_rows]))
    order = np.argsort(rows, kind="stable")
    rows = rows[order]
    directions = directions[order]
    labels = labels[order]

    common_features = common[
        [name for name in FEATURE_NAMES if name != "direction"]
    ].to_numpy(dtype=np.float32)
    X = np.column_stack((directions, common_features[rows])).astype(
        np.float32,
        copy=False,
    )
    spread_prices = df["spread"].clip(lower=0.0).to_numpy(dtype=np.float64)[rows]
    atr_prices = completed_atr.to_numpy(dtype=np.float64)[rows]
    valid_rows = (
        np.isfinite(X).all(axis=1)
        & np.isfinite(spread_prices)
        & np.isfinite(atr_prices)
    )
    X = X[valid_rows]
    y = labels[valid_rows].astype(np.int64)
    if include_validation_data:
        validation_data = np.column_stack((
            rows[valid_rows],
            spread_prices[valid_rows],
            atr_prices[valid_rows],
        ))
        return X, y, validation_data
    return X, y


def chronological_split(X: np.ndarray, y: np.ndarray, test_fraction: float):
    split = int(len(X) * (1.0 - test_fraction))
    return X[:split], X[split:], y[:split], y[split:]


def walk_forward_splits(
    X: np.ndarray,
    y: np.ndarray,
    folds: int,
    event_rows: np.ndarray | None = None,
    purge_bars: int = 0,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    if folds < 2:
        raise ValueError("--walk-folds must be at least 2.")
    if purge_bars < 0:
        raise ValueError("purge_bars cannot be negative.")
    if event_rows is not None and len(event_rows) != len(X):
        raise ValueError("event_rows must have the same length as X")
    test_size = max(10, len(X) // (folds + 1))
    splits = []
    for fold in range(folds):
        test_end = len(X) - (folds - 1 - fold) * test_size
        test_start = test_end - test_size
        if test_start >= len(X):
            continue
        test_indices = np.arange(test_start, test_end)
        if event_rows is None:
            train_indices = np.arange(test_start)
        else:
            cutoff = event_rows[test_start] - purge_bars
            train_indices = np.flatnonzero(event_rows < cutoff)
        if len(train_indices) < 50:
            continue
        splits.append((
            X[train_indices],
            X[test_indices],
            y[train_indices],
            y[test_indices],
            test_indices,
        ))
    if len(splits) != folds:
        raise ValueError(
            f"Only {len(splits)} of {folds} walk-forward folds have enough "
            "purged training samples."
        )
    return splits


def cost_adjusted_expectancy(
    y: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
    target_r: float,
    stop_r: float,
    roundtrip_cost_r: float,
) -> float:
    trade_mask = probabilities >= threshold
    if not trade_mask.any():
        return float("nan")
    outcomes = y[trade_mask].astype(np.float64)
    pnl = outcomes * (target_r - roundtrip_cost_r)
    pnl += (1.0 - outcomes) * (-stop_r - roundtrip_cost_r)
    return float(pnl.mean())


def expected_calibration_error(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    bins: int = 10,
) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    error = 0.0
    for index in range(bins):
        if index == bins - 1:
            mask = (probabilities >= edges[index]) & (probabilities <= edges[index + 1])
        else:
            mask = (probabilities >= edges[index]) & (probabilities < edges[index + 1])
        if mask.any():
            error += mask.mean() * abs(
                float(y_true[mask].mean()) - float(probabilities[mask].mean())
            )
    return float(error)


def simulate_non_overlapping_trades(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    event_rows: np.ndarray,
    spread_prices: np.ndarray,
    atr_prices: np.ndarray,
    threshold: float,
    stop_r: float,
    target_r: float,
    slippage_price_per_side: float,
    commission_r_per_roundtrip: float,
    horizon_bars: int,
) -> dict[str, float | int]:
    order = np.argsort(event_rows, kind="stable")
    selected = []
    last_entry_row = -horizon_bars
    cursor = 0
    while cursor < len(order):
        row = event_rows[order[cursor]]
        same_row = []
        while cursor < len(order) and event_rows[order[cursor]] == row:
            candidate = order[cursor]
            if probabilities[candidate] >= threshold:
                same_row.append(candidate)
            cursor += 1
        if same_row and row >= last_entry_row + horizon_bars:
            chosen = max(same_row, key=lambda index: probabilities[index])
            if atr_prices[chosen] > 0:
                selected.append(chosen)
                last_entry_row = row

    returns = []
    total_cost = 0.0
    for index in selected:
        risk_price = atr_prices[index] * stop_r
        cost_r = (
            spread_prices[index] + 2.0 * slippage_price_per_side
        ) / risk_price + commission_r_per_roundtrip
        result_r = target_r if y_true[index] == 1 else -stop_r
        returns.append(result_r - cost_r)
        total_cost += cost_r

    equity = 0.0
    peak = 0.0
    max_drawdown = 0.0
    for result_r in returns:
        equity += result_r
        peak = max(peak, equity)
        max_drawdown = max(max_drawdown, peak - equity)
    positive = sum(value for value in returns if value > 0)
    negative = -sum(value for value in returns if value < 0)
    return {
        "trades": len(returns),
        "total_net_r": float(sum(returns)),
        "expectancy_r": float(np.mean(returns)) if returns else float("nan"),
        "win_rate": (
            float(np.mean(np.asarray(returns) > 0)) if returns else float("nan")
        ),
        "profit_factor": positive / negative if negative > 0 else float("inf"),
        "max_drawdown_r": float(max_drawdown),
        "total_cost_r": float(total_cost),
    }


def json_safe(value):
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_safe(item) for item in value]
    if isinstance(value, (float, np.floating)) and not math.isfinite(float(value)):
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    return value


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
        "--walk-folds",
        type=int,
        default=3,
        help="Number of expanding-window out-of-sample validation folds.",
    )
    parser.add_argument(
        "--slippage-price-per-side",
        type=float,
        default=0.0,
        help="Slippage per side in symbol price units; set from broker demo data.",
    )
    parser.add_argument(
        "--commission-r-per-roundtrip",
        type=float,
        default=0.0,
        help="Round-trip commission converted to R using your broker's contract specs.",
    )
    parser.add_argument(
        "--validation-report",
        type=Path,
        default=None,
        help="JSON output path for the walk-forward report.",
    )
    parser.add_argument(
        "--confidence-threshold",
        type=float,
        default=0.60,
        help="Probability threshold used for cost-adjusted trade simulation.",
    )
    parser.add_argument(
        "--target-r-multiple",
        type=float,
        default=3.0,
        help="Assumed target return in R multiples for cost-adjusted metrics.",
    )
    parser.add_argument(
        "--stop-r-multiple",
        type=float,
        default=1.5,
        help="Assumed stop loss return in R multiples for cost-adjusted metrics.",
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
    if args.walk_folds < 2:
        raise SystemExit("--walk-folds must be at least 2.")
    if not math.isfinite(args.slippage_price_per_side) or args.slippage_price_per_side < 0:
        raise SystemExit("--slippage-price-per-side cannot be negative.")
    if not math.isfinite(args.commission_r_per_roundtrip) or args.commission_r_per_roundtrip < 0:
        raise SystemExit("--commission-r-per-roundtrip cannot be negative.")
    if not 0.0 <= args.confidence_threshold <= 1.0:
        raise SystemExit("--confidence-threshold must be between 0 and 1.")
    if (
        not math.isfinite(args.target_r_multiple)
        or not math.isfinite(args.stop_r_multiple)
        or args.target_r_multiple <= 0
        or args.stop_r_multiple <= 0
    ):
        raise SystemExit("--target-r-multiple and --stop-r-multiple must be positive.")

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

    X, y, validation_data = build_features(
        df,
        fast_period=21,
        slow_period=50,
        rsi_period=14,
        atr_period=14,
        max_spread=0.60,
        include_validation_data=True,
    )
    event_rows = validation_data[:, 0].astype(np.int64)
    spread_prices = validation_data[:, 1]
    atr_prices = validation_data[:, 2]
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

    spread_available = bool(df.attrs.get("spread_available", False))
    spread_available = spread_available and bool(np.any(spread_prices > 0.0))
    if not spread_available:
        print(
            "WARNING: spread-aware trading metrics are disabled; "
            "provide nonzero broker spread history in the CSV."
        )
    if args.slippage_price_per_side == 0.0:
        print("WARNING: slippage is assumed to be zero.")
    if args.commission_r_per_roundtrip == 0.0:
        print("WARNING: commission is assumed to be zero.")

    fold_reports = []
    print("Walk-forward validation:")
    for fold_number, (wx_train, wx_test, wy_train, wy_test, test_indices) in enumerate(
        walk_forward_splits(
            X,
            y,
            args.walk_folds,
            event_rows=event_rows,
            purge_bars=24,
        ),
        start=1,
    ):
        walk_model = make_pipeline(
            StandardScaler(),
            HistGradientBoostingRegressor(
                learning_rate=0.05,
                max_iter=80 if args.quick else 250,
                max_leaf_nodes=31,
                l2_regularization=1.0,
                random_state=args.seed,
            ),
        )
        if len(np.unique(wy_train)) < 2 or len(np.unique(wy_test)) < 2:
            print(f"  Fold {fold_number}: n/a (fold has a single class)")
            fold_reports.append({
                "fold": fold_number,
                "train_samples": len(wx_train),
                "test_samples": len(wx_test),
                "status": "single_class_fold",
            })
            continue
        walk_model.fit(wx_train, wy_train)
        walk_probabilities = np.clip(walk_model.predict(wx_test), 0.0, 1.0)
        fold_brier = brier_score_loss(wy_test, walk_probabilities)
        fold_auc = roc_auc_score(wy_test, walk_probabilities)
        ece = expected_calibration_error(wy_test, walk_probabilities)
        fold = {
            "fold": fold_number,
            "train_samples": len(wx_train),
            "test_samples": len(wx_test),
            "roc_auc": float(fold_auc),
            "brier_score": float(fold_brier),
            "expected_calibration_error": ece,
        }
        if spread_available:
            trade_metrics = simulate_non_overlapping_trades(
                wy_test,
                walk_probabilities,
                event_rows[test_indices],
                spread_prices[test_indices],
                atr_prices[test_indices],
                args.confidence_threshold,
                args.stop_r_multiple,
                args.target_r_multiple,
                args.slippage_price_per_side,
                args.commission_r_per_roundtrip,
                horizon_bars=24,
            )
            fold.update(trade_metrics)
            print(
                f"  Fold {fold_number}: ROC-AUC={fold_auc:.4f} "
                f"Brier={fold_brier:.4f} ECE={ece:.4f} "
                f"trades={trade_metrics['trades']} "
                f"net={trade_metrics['total_net_r']:.4f}R "
                f"expectancy={trade_metrics['expectancy_r']:.4f}R "
                f"maxDD={trade_metrics['max_drawdown_r']:.4f}R "
                f"PF={trade_metrics['profit_factor']:.4f}"
            )
        else:
            print(
                f"  Fold {fold_number}: ROC-AUC={fold_auc:.4f} "
                f"Brier={fold_brier:.4f} ECE={ece:.4f}; "
                "spread-adjusted trade metrics unavailable"
            )
        fold_reports.append(fold)

    report_path = args.validation_report or args.out.with_suffix(".validation.json")
    report = {
        "date_range": {
            "start": df["timestamp"].min().isoformat(),
            "end": df["timestamp"].max().isoformat(),
        },
        "spread_data_available": spread_available,
        "walk_forward_folds": fold_reports,
        "assumptions": {
            "confidence_threshold": args.confidence_threshold,
            "target_r_multiple": args.target_r_multiple,
            "stop_r_multiple": args.stop_r_multiple,
            "slippage_price_per_side": args.slippage_price_per_side,
            "commission_r_per_roundtrip": args.commission_r_per_roundtrip,
            "spread_source": "CSV broker history" if spread_available else None,
            "purge_bars": 24,
            "non_overlapping_trade_horizon_bars": 24,
            "negative_labels_assumed_full_stop_loss": True,
        },
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(json_safe(report), indent=2, allow_nan=False),
        encoding="utf-8",
    )
    print(f"Wrote walk-forward report {report_path}")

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
        "walk_folds": args.walk_folds,
        "slippage_price_per_side": args.slippage_price_per_side,
        "commission_r_per_roundtrip": args.commission_r_per_roundtrip,
        "confidence_threshold": args.confidence_threshold,
        "target_r_multiple": args.target_r_multiple,
        "stop_r_multiple": args.stop_r_multiple,
    }
    metadata_path = args.out.with_suffix(".json")
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Wrote {args.out}")
    print(f"Wrote {metadata_path}")


if __name__ == "__main__":
    main()
