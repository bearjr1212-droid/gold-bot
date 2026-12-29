#!/usr/bin/env python3
"""
Train a 10-feature XAUUSD confidence model and export a single-output ONNX model.

CSV requirements:
  timestamp/time/date/datetime, open, high, low, close
Optional column: spread

Feature order (exactly ten, in this order):
  direction, ema_gap_pct, rsi_norm, atr_norm, spread_norm, hour_norm,
  mom_slope_norm, vol_regime, spread_trend, ema_distance_pct

Labels are chronological triple-barrier outcomes measured from the fill bar.
Unresolved trades are closed at the horizon open and included when
``include_expiry`` is enabled (the trainer/tuner enable this).  Trade returns
are risk-normalized by the ATR stop distance, and simulations use actual exit
prices so gaps and partial moves are reflected.
"""

from __future__ import annotations

import argparse
import json
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from sklearn.frozen import FrozenEstimator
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
    "mom_slope_norm", "vol_regime", "spread_trend", "ema_distance_pct",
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
    open: pd.Series,
    high: pd.Series,
    low: pd.Series,
    atr_values: pd.Series,
    horizon: int,
    sl_multiplier: float,
    tp_multiplier: float,
    intrabar: bool = True,
    include_expiry: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Chronological first-touch triple barrier on the fill bar.

    Index ``i`` is the fill bar (entry at ``open[i]``); ``atr_values[i]`` is
    the ATR measured on the signal bar before the fill.  Intrabar highs/lows
    are respected when ``intrabar`` is true.  A bar that touches both
    barriers is resolved as a stop (conservative).  Gap opens are filled at
    the open price, including an adverse gap through a stop.

    Returns ``(buy, sell, buy_resolved, sell_resolved, buy_exit, sell_exit)``.
    The label is 1 when the exit is favorable for that direction and 0 when
    it is not.  ``*_exit`` is the actual fill price (barrier level, gap open,
    or horizon expiry open) and is NaN when no exit is defined.

    When ``include_expiry`` is true, a trade that reaches the horizon without
    a barrier is closed at ``open[i + horizon]`` and labelled from that real
    exit.  When false, unresolved trades keep a zero label and a NaN exit so
    callers can filter them out.  ``label_mode="close"`` callers should pass
    ``intrabar=False`` and supply closing prices as high/low; the path then
    uses opening gaps plus close-only barrier checks (no intrabar path).
    """
    open_v = open.to_numpy(dtype=float)
    high_v = high.to_numpy(dtype=float)
    low_v = low.to_numpy(dtype=float)
    volatility = atr_values.to_numpy(dtype=float)
    count = len(open_v)
    buy = np.zeros(count, dtype=np.int8)
    sell = np.zeros(count, dtype=np.int8)
    buy_resolved = np.zeros(count, dtype=bool)
    sell_resolved = np.zeros(count, dtype=bool)
    buy_exit = np.full(count, np.nan, dtype=float)
    sell_exit = np.full(count, np.nan, dtype=float)
    if horizon < 1:
        raise ValueError("horizon must be at least 1")
    if count < 2:
        return buy, sell, buy_resolved, sell_resolved, buy_exit, sell_exit

    valid = np.isfinite(volatility) & (volatility > 0.0)
    last_fill = count - horizon
    for i in range(last_fill + 1):
        if not valid[i]:
            continue
        entry = open_v[i]
        if not math.isfinite(entry) or entry <= 0.0:
            continue
        stop_distance = sl_multiplier * volatility[i]
        target_distance = tp_multiplier * volatility[i]
        if stop_distance <= 0.0 or target_distance <= 0.0:
            continue
        buy_stop = entry - stop_distance
        buy_target = entry + target_distance
        sell_stop = entry + stop_distance
        sell_target = entry - target_distance
        end = min(i + horizon, count)

        if intrabar:
            for j in range(i, end):
                o = open_v[j]
                h = high_v[j]
                l = low_v[j]
                if not (math.isfinite(o) and math.isfinite(h) and math.isfinite(l)):
                    continue
                if not buy_resolved[i]:
                    if o >= buy_target:
                        buy_exit[i] = o
                        buy_resolved[i] = True
                    elif o <= buy_stop:
                        buy_exit[i] = o
                        buy_resolved[i] = True
                    elif h >= buy_target and l <= buy_stop:
                        buy_exit[i] = buy_stop
                        buy_resolved[i] = True
                    elif h >= buy_target:
                        buy_exit[i] = buy_target
                        buy_resolved[i] = True
                    elif l <= buy_stop:
                        buy_exit[i] = buy_stop
                        buy_resolved[i] = True
                if not sell_resolved[i]:
                    if o <= sell_target:
                        sell_exit[i] = o
                        sell_resolved[i] = True
                    elif o >= sell_stop:
                        sell_exit[i] = o
                        sell_resolved[i] = True
                    elif l <= sell_target and h >= sell_stop:
                        sell_exit[i] = sell_stop
                        sell_resolved[i] = True
                    elif l <= sell_target:
                        sell_exit[i] = sell_target
                        sell_resolved[i] = True
                    elif h >= sell_stop:
                        sell_exit[i] = sell_stop
                        sell_resolved[i] = True
                if buy_resolved[i] and sell_resolved[i]:
                    break
        else:
            # Open gaps plus close-only barrier checks.  High/low are closes.
            for j in range(i, end):
                o = open_v[j]
                close = high_v[j]
                if not (math.isfinite(o) and math.isfinite(close)):
                    continue
                if not buy_resolved[i]:
                    if o >= buy_target:
                        buy_exit[i] = o
                        buy_resolved[i] = True
                    elif o <= buy_stop:
                        buy_exit[i] = o
                        buy_resolved[i] = True
                    elif close >= buy_target:
                        buy_exit[i] = close
                        buy_resolved[i] = True
                    elif close <= buy_stop:
                        buy_exit[i] = close
                        buy_resolved[i] = True
                if not sell_resolved[i]:
                    if o <= sell_target:
                        sell_exit[i] = o
                        sell_resolved[i] = True
                    elif o >= sell_stop:
                        sell_exit[i] = o
                        sell_resolved[i] = True
                    elif close <= sell_target:
                        sell_exit[i] = close
                        sell_resolved[i] = True
                    elif close >= sell_stop:
                        sell_exit[i] = close
                        sell_resolved[i] = True
                if buy_resolved[i] and sell_resolved[i]:
                    break

        if include_expiry:
            if not buy_resolved[i] and i + horizon < count:
                expiry = open_v[i + horizon]
                if math.isfinite(expiry) and expiry > 0.0:
                    buy_exit[i] = expiry
                    buy_resolved[i] = True
            if not sell_resolved[i] and i + horizon < count:
                expiry = open_v[i + horizon]
                if math.isfinite(expiry) and expiry > 0.0:
                    sell_exit[i] = expiry
                    sell_resolved[i] = True

        if buy_resolved[i]:
            buy[i] = int(buy_exit[i] > entry)
        if sell_resolved[i]:
            sell[i] = int(sell_exit[i] < entry)
    return buy, sell, buy_resolved, sell_resolved, buy_exit, sell_exit


def build_features(
    df: pd.DataFrame,
    fast_period: int,
    slow_period: int,
    rsi_period: int,
    atr_period: int,
    max_spread: float,
    horizon: int = 24,
    sl_multiplier: float = 1.5,
    tp_multiplier: float = 3.0,
    label_mode: str = "intrabar",
    candidate_mode: str = "crossover",
    days: int = 0,
    history_months: int = 0,
    month_step: int = 1,
    include_validation_data: bool = False,
) -> tuple[np.ndarray, ...]:
    fast = ema(df["close"], fast_period)
    slow = ema(df["close"], slow_period)
    rsi_values = rsi(df["close"], rsi_period)
    atr_values = atr(df["high"], df["low"], df["close"], atr_period)
    long_atr = atr(df["high"], df["low"], df["close"], 50)
    spread_series = df["spread"].clip(lower=0.0)

    # Indicators and labels are always computed on continuous data.  Date and
    # month filters are applied to candidate rows afterwards so month_step
    # never removes bars before warm-up/indicator calculation.
    row_keep = np.ones(len(df), dtype=bool)
    if days > 0:
        cutoff = df["timestamp"].max() - pd.Timedelta(days=days)
        row_keep &= (df["timestamp"] >= cutoff).to_numpy()
    if history_months > 0:
        cutoff = df["timestamp"].max().replace(
            day=1, hour=0, minute=0, second=0, microsecond=0
        ) - pd.DateOffset(months=history_months)
        row_keep &= (df["timestamp"] >= cutoff).to_numpy()
    if month_step > 1 and history_months > 0:
        month_numbers = (
            df["timestamp"].dt.year * 12 + df["timestamp"].dt.month - 1
        )
        latest_month = int(month_numbers.max())
        row_keep &= ((latest_month - month_numbers) % month_step == 0).to_numpy()

    # MQL5 evaluates bar 1 (the last completed bar), not bar 0.
    completed_fast = fast.shift(1)
    completed_slow = slow.shift(1)
    completed_rsi = rsi_values.shift(1)
    completed_atr = atr_values.shift(1)
    completed_long_atr = long_atr.shift(1)
    completed_close = df["close"].shift(1)
    completed_spread = spread_series.shift(1)

    common = pd.DataFrame({
        "ema_gap_pct": (
            (completed_fast - completed_slow) /
            completed_slow.replace(0.0, np.nan)
        ) * 100.0,
        "rsi_norm": (completed_rsi - 50.0) / 50.0,
        "atr_norm": (
            completed_atr / completed_slow.replace(0.0, np.nan)
        ) * 100.0,
        "spread_norm": spread_series / max(max_spread, 0.01),
        "hour_norm": df["timestamp"].dt.hour.astype(float) / 23.0,
        "mom_slope_norm": (
            (completed_fast - completed_fast.shift(5)) /
            completed_atr.replace(0.0, np.nan)
        ),
        "vol_regime": (
            completed_atr / completed_long_atr.replace(0.0, np.nan)
        ).clip(0.25, 4.0),
        "spread_trend": (
            (spread_series - completed_spread) / max(max_spread, 0.01)
        ),
        "ema_distance_pct": (
            (completed_close - completed_slow) /
            completed_slow.replace(0.0, np.nan)
        ) * 100.0,
    })

    if label_mode == "intrabar":
        label_high = df["high"]
        label_low = df["low"]
    elif label_mode == "close":
        label_high = df["close"]
        label_low = df["close"]
    else:
        raise ValueError("label_mode must be 'intrabar' or 'close'.")
    buy_label, sell_label, buy_resolved, sell_resolved, buy_exit, sell_exit = (
        triple_barrier_labels(
            df["open"],
            label_high,
            label_low,
            atr_values.shift(1),
            horizon,
            sl_multiplier,
            tp_multiplier,
            intrabar=(label_mode == "intrabar"),
            include_expiry=True,
        )
    )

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

    if candidate_mode == "crossover":
        buy_rows = np.flatnonzero(buy_mask)
        sell_rows = np.flatnonzero(sell_mask)
    elif candidate_mode == "all":
        valid_state = (
            np.isfinite(completed_fast.to_numpy(dtype=float))
            & np.isfinite(completed_slow.to_numpy(dtype=float))
            & np.isfinite(completed_rsi.to_numpy(dtype=float))
            & np.isfinite(completed_atr.to_numpy(dtype=float))
            & np.isfinite(completed_close.to_numpy(dtype=float))
        )
        buy_rows = np.flatnonzero(
            valid_state & (completed_fast > completed_slow).to_numpy()
        )
        sell_rows = np.flatnonzero(
            valid_state & (completed_fast < completed_slow).to_numpy()
        )
    else:
        raise ValueError("candidate_mode must be 'crossover' or 'all'.")
    buy_rows = buy_rows[row_keep[buy_rows]]
    sell_rows = sell_rows[row_keep[sell_rows]]
    rows = np.concatenate((buy_rows, sell_rows))
    directions = np.concatenate((
        np.ones(len(buy_rows), dtype=np.float32),
        -np.ones(len(sell_rows), dtype=np.float32),
    ))
    labels = np.where(
        directions > 0,
        buy_label[rows],
        sell_label[rows],
    )
    resolved = np.where(
        directions > 0,
        buy_resolved[rows],
        sell_resolved[rows],
    )
    order = np.argsort(rows, kind="stable")
    rows = rows[order]
    directions = directions[order]
    labels = labels[order]
    resolved = resolved[order]

    common_features = common[
        [name for name in FEATURE_NAMES if name != "direction"]
    ].to_numpy(dtype=np.float32)
    X = np.column_stack((directions, common_features[rows])).astype(
        np.float32,
        copy=False,
    )
    spread_prices = df["spread"].clip(lower=0.0).to_numpy(dtype=np.float64)[rows]
    atr_prices = completed_atr.to_numpy(dtype=np.float64)[rows]
    entry_prices = df["open"].to_numpy(dtype=float)[rows]
    exits = np.where(
        directions > 0, buy_exit[rows], sell_exit[rows]
    )
    target_prices = (
        entry_prices + np.where(directions > 0, 1.0, -1.0)
        * tp_multiplier * atr_prices
    )
    target_hit = np.isclose(exits, target_prices, rtol=0.0, atol=1e-12)
    valid_rows = (
        np.isfinite(X).all(axis=1)
        & np.isfinite(spread_prices)
        & np.isfinite(atr_prices)
        & np.isfinite(entry_prices)
        & np.isfinite(exits)
        & resolved
    )
    X = X[valid_rows]
    y = labels[valid_rows].astype(np.int64)
    if include_validation_data:
        validation_data = np.column_stack((
            rows[valid_rows].astype(np.float64),
            spread_prices[valid_rows],
            atr_prices[valid_rows],
            entry_prices[valid_rows],
            exits[valid_rows],
            directions[valid_rows],
            labels[valid_rows],
            target_hit[valid_rows].astype(np.float64),
        ))
        return X, y, validation_data
    return X, y


def chronological_split(
    X: np.ndarray,
    y: np.ndarray,
    test_fraction: float,
    event_rows: np.ndarray | None = None,
    purge_bars: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    split = int(len(X) * (1.0 - test_fraction))
    if event_rows is None:
        train_end = split
        test_indices = np.arange(split, len(X))
    else:
        if len(event_rows) != len(X):
            raise ValueError("event_rows must have the same length as X")
        if purge_bars < 0:
            raise ValueError("purge_bars cannot be negative.")
        cutoff = event_rows[split] - purge_bars
        train_end = int(np.searchsorted(event_rows, cutoff, side="left"))
        test_indices = np.arange(split, len(X))
    if train_end <= 0 or train_end > split:
        raise ValueError(
            "Purged split leaves no training samples before the holdout or "
            "includes holdout rows; use a smaller test fraction or horizon."
        )
    return X[:train_end], X[test_indices], y[:train_end], y[test_indices], test_indices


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


def resolve_spread_prices(
    spread_prices: np.ndarray,
    assumed_spread: float,
) -> tuple[np.ndarray, str]:
    """Use CSV spreads when any positive value exists, else the assumption."""
    available = bool(
        np.any(np.isfinite(spread_prices) & (spread_prices > 0.0))
    )
    if available:
        return spread_prices, "csv"
    if assumed_spread > 0.0:
        return (
            np.full_like(spread_prices, assumed_spread, dtype=float),
            "assumed",
        )
    return spread_prices, "none"


def cost_adjusted_expectancy(
    y: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
    target_r: float,
    stop_r: float,
    roundtrip_cost_r: float,
) -> float:
    """Mean cost-adjusted R for trades above ``threshold``.

    Gross returns are risk-normalized: a target hit pays ``target_r / stop_r``
    R and a stop loss costs exactly 1R.  ``roundtrip_cost_r`` must already be
    expressed in R using the same stop distance.
    """
    trade_mask = probabilities >= threshold
    if not trade_mask.any():
        return float("nan")
    outcomes = y[trade_mask].astype(np.float64)
    win_r = target_r / stop_r
    pnl = outcomes * (win_r - roundtrip_cost_r)
    pnl += (1.0 - outcomes) * (-1.0 - roundtrip_cost_r)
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
    entry_prices: np.ndarray | None = None,
    exit_prices: np.ndarray | None = None,
    directions: np.ndarray | None = None,
) -> dict[str, float | int]:
    """Simulate non-overlapping trades and report R-based metrics.

    When entry/exit/direction arrays are supplied, each trade's R is computed
    from its actual fill prices and the ATR-scaled stop distance.  This
    captures gaps, partial moves, and horizon-expiry exits instead of
    assuming every winner pays exactly ``target_r`` and every loser loses
    exactly ``stop_r``.  Without those arrays, barrier fills are assumed at
    the configured target/stop and returns are risk-normalized
    (``target_r / stop_r`` for a win, ``-1`` for a loss).
    """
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

    selected_array = np.asarray(selected, dtype=np.int64)
    risk_price = atr_prices[selected_array] * stop_r
    if entry_prices is None:
        win_r = target_r / stop_r
        result_r = np.where(y_true[selected_array] == 1, win_r, -1.0)
    else:
        result_r = (
            directions[selected_array]
            * (exit_prices[selected_array] - entry_prices[selected_array])
            / risk_price
        )
    cost_r = (
        spread_prices[selected_array] + 2.0 * slippage_price_per_side
    ) / risk_price + commission_r_per_roundtrip
    returns = result_r - cost_r
    total_cost = float(cost_r.sum())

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
        "expectancy_r": float(np.mean(returns)) if returns.size else float("nan"),
        "win_rate": (
            float(np.mean(np.asarray(returns) > 0)) if len(returns) else float("nan")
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


def make_model(
    model_type: str = "regressor",
    *,
    quick: bool = True,
    seed: int = 42,
    max_iter: int | None = None,
    max_leaf_nodes: int = 31,
    learning_rate: float = 0.05,
    l2_regularization: float = 1.0,
):
    if model_type not in {"regressor", "classifier"}:
        raise ValueError("model_type must be 'regressor' or 'classifier'.")
    if max_iter is None:
        max_iter = 80 if quick else 250
    if model_type == "classifier":
        estimator = HistGradientBoostingClassifier(
            learning_rate=learning_rate,
            max_iter=max_iter,
            max_leaf_nodes=max_leaf_nodes,
            l2_regularization=l2_regularization,
            random_state=seed,
        )
    else:
        estimator = HistGradientBoostingRegressor(
            learning_rate=learning_rate,
            max_iter=max_iter,
            max_leaf_nodes=max_leaf_nodes,
            l2_regularization=l2_regularization,
            random_state=seed,
        )
    return make_pipeline(StandardScaler(), estimator)


def predict_probability(model, X: np.ndarray) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return np.clip(model.predict_proba(X)[:, 1], 0.0, 1.0)
    return np.clip(model.predict(X), 0.0, 1.0)


def _is_classifier(model) -> bool:
    if hasattr(model, "classes_"):
        return True
    if hasattr(model, "steps") and model.steps:
        return hasattr(model.steps[-1][1], "classes_")
    return False


def _model_feature_count(model) -> int:
    if hasattr(model, "n_features_in_"):
        return int(model.n_features_in_)
    if hasattr(model, "calibrated_classifiers_") and model.calibrated_classifiers_:
        return _model_feature_count(model.calibrated_classifiers_[0].estimator)
    if hasattr(model, "steps") and model.steps:
        return _model_feature_count(model.steps[-1][1])
    return len(FEATURE_NAMES)


def make_calibrated_classifier(
    X_train: np.ndarray,
    y_train: np.ndarray,
    *,
    quick: bool = True,
    seed: int = 42,
    max_iter: int | None = None,
    max_leaf_nodes: int = 31,
    learning_rate: float = 0.05,
    l2_regularization: float = 1.0,
    calibration_fraction: float = 0.2,
    method: str = "isotonic",
    chronological: bool = True,
):
    """Return a probability classifier calibrated on held-out data.

    Chronological mode fits the base estimator on the first portion of the
    training rows and isotonic regression on the later portion.  The
    cross-validated mode is used for the final all-data model so every row
    contributes to fitting.  Both produce a ``predict_proba`` classifier that
    can be exported to ONNX.
    """
    if len(y_train) < 200:
        model = make_model(
            "classifier",
            quick=quick,
            seed=seed,
            max_iter=max_iter,
            max_leaf_nodes=max_leaf_nodes,
            learning_rate=learning_rate,
            l2_regularization=l2_regularization,
        )
        model.fit(X_train, y_train)
        return model
    if chronological:
        split = int(len(X_train) * (1.0 - calibration_fraction))
        split = max(100, min(split, len(X_train) - 100))
        base = make_model(
            "classifier",
            quick=quick,
            seed=seed,
            max_iter=max_iter,
            max_leaf_nodes=max_leaf_nodes,
            learning_rate=learning_rate,
            l2_regularization=l2_regularization,
        ).fit(X_train[:split], y_train[:split])
        calibrator = CalibratedClassifierCV(
            estimator=FrozenEstimator(base),
            method=method,
            cv=None,
        )
        calibrator.fit(X_train[split:], y_train[split:])
        return calibrator
    base = make_model(
        "classifier",
        quick=quick,
        seed=seed,
        max_iter=max_iter,
        max_leaf_nodes=max_leaf_nodes,
        learning_rate=learning_rate,
        l2_regularization=l2_regularization,
    )
    return CalibratedClassifierCV(base, method=method, cv=3).fit(X_train, y_train)


def _select_positive_class(onnx_model, class_index: int = 1):
    """Reduce a two-output classifier to a single [batch, 1] probability."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    probability_name = None
    for output in onnx_model.graph.output:
        if output.type.tensor_type.elem_type != TensorProto.FLOAT:
            continue
        dimensions = output.type.tensor_type.shape.dim
        if len(dimensions) == 2 and dimensions[-1].dim_value == 2:
            probability_name = output.name
            break
    if probability_name is None:
        raise RuntimeError(
            "Classifier ONNX export did not produce a [batch, 2] probability "
            f"output; outputs={[(o.name, o.type) for o in onnx_model.graph.output]}"
        )

    index_name = "positive_class_index"
    if not any(initial.name == index_name for initial in onnx_model.graph.initializer):
        onnx_model.graph.initializer.append(
            numpy_helper.from_array(
                np.array([class_index], dtype=np.int64), index_name
            )
        )
    probability_name_out = "positive_probability"
    onnx_model.graph.node.append(
        helper.make_node(
            "Gather",
            [probability_name, index_name],
            [probability_name_out],
            axis=1,
        )
    )
    del onnx_model.graph.output[:]
    onnx_model.graph.output.append(
        helper.make_tensor_value_info(
            probability_name_out, TensorProto.FLOAT, [None, 1]
        )
    )
    return onnx_model


def export_onnx(
    model,
    path: Path,
    feature_names: tuple[str, ...] | list[str] | None = None,
) -> None:
    """Write the EA contract: float input [batch, N] -> float output [batch, 1].

    Only the full ten-feature contract may be exported.  Evaluation-only
    feature subsets (for example the constant-spread base8 subset) are not
    valid live models because the MQL5 EA feeds ten features.
    """
    if feature_names is None:
        feature_names = FEATURE_NAMES
    if list(feature_names) != list(FEATURE_NAMES):
        raise ValueError(
            "ONNX export requires the full ten-feature contract; "
            "evaluation-only feature subsets are not exportable."
        )
    if _model_feature_count(model) != len(FEATURE_NAMES):
        raise ValueError(
            "ONNX export requires the full ten-feature contract; "
            f"the model expects {_model_feature_count(model)} features."
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    n_features = len(FEATURE_NAMES)
    options = None
    if _is_classifier(model):
        options = {id(model): {"zipmap": False, "output_class_labels": False}}
    if options is None:
        onnx_model = convert_sklearn(
            model,
            initial_types=[("features", FloatTensorType([None, n_features]))],
            target_opset=17,
        )
    else:
        onnx_model = convert_sklearn(
            model,
            initial_types=[("features", FloatTensorType([None, n_features]))],
            target_opset=17,
            options=options,
        )
        onnx_model = _select_positive_class(onnx_model)
    path.write_bytes(onnx_model.SerializeToString())
    validate_onnx_contract(path)
    import model_integrity

    model_integrity.write_manifest(path.parent, path.parent / "ONNX_MANIFEST.json")


def validate_onnx_contract(path: Path) -> None:
    import onnxruntime as ort

    session = ort.InferenceSession(path.read_bytes())
    inputs = session.get_inputs()
    outputs = session.get_outputs()
    n_features = len(FEATURE_NAMES)
    if len(inputs) != 1 or list(inputs[0].shape) != [None, n_features]:
        raise RuntimeError(f"ONNX input must be [batch, {n_features}], got {inputs!r}")
    if len(outputs) != 1 or list(outputs[0].shape) != [None, 1]:
        raise RuntimeError(f"ONNX output must be [batch, 1], got {outputs!r}")
    if inputs[0].type != "tensor(float)" or outputs[0].type != "tensor(float)":
        raise RuntimeError("ONNX tensors must be float32 for the MQL5 EA.")
    sample = np.zeros((1, len(FEATURE_NAMES)), dtype=np.float32)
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
        default=0,
        help="Train on this many most recent days in the CSV (0 = all rows).",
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
        "--horizon",
        type=int,
        default=24,
        help="Triple-barrier horizon in bars (24 = 6 hours on M15).",
    )
    parser.add_argument(
        "--sl-multiplier",
        type=float,
        default=1.5,
        help="Stop distance in ATR multiples used for labels.",
    )
    parser.add_argument(
        "--tp-multiplier",
        type=float,
        default=3.0,
        help="Target distance in ATR multiples used for labels.",
    )
    parser.add_argument(
        "--assumed-spread-usd",
        type=float,
        default=0.0,
        help="Bid-ask spread per round trip in price units, used for cost "
        "simulation when the CSV spread is zero or unavailable.",
    )
    parser.add_argument(
        "--label-mode",
        choices=["intrabar", "close"],
        default="intrabar",
        help="Use high/low for barrier touches (intrabar) or a close-only path.",
    )
    parser.add_argument(
        "--model-type",
        choices=["regressor", "classifier"],
        default="classifier",
        help="Train a calibrated classifier (default) or a regression model.",
    )
    parser.add_argument(
        "--calibrate",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Calibrate classifier probabilities on held-out data.",
    )
    parser.add_argument("--max-iter", type=int, default=None)
    parser.add_argument("--max-leaf-nodes", type=int, default=31)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--l2-regularization", type=float, default=1.0)
    parser.add_argument("--fast-ema", type=int, default=21)
    parser.add_argument("--slow-ema", type=int, default=50)
    parser.add_argument("--rsi-period", type=int, default=14)
    parser.add_argument("--atr-period", type=int, default=14)
    parser.add_argument(
        "--month-step",
        type=int,
        default=1,
        help="Keep every Nth month within --history-months (1 = all months).",
    )
    args = parser.parse_args()
    if not 0.05 <= args.test_fraction < 0.50:
        raise SystemExit("--test-fraction must be between 0.05 and 0.49.")
    if args.days < 0:
        raise SystemExit("--days cannot be negative.")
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
    if args.horizon < 1:
        raise SystemExit("--horizon must be at least 1.")
    if not math.isfinite(args.sl_multiplier) or args.sl_multiplier <= 0:
        raise SystemExit("--sl-multiplier must be positive.")
    if not math.isfinite(args.tp_multiplier) or args.tp_multiplier <= 0:
        raise SystemExit("--tp-multiplier must be positive.")
    if not math.isfinite(args.assumed_spread_usd) or args.assumed_spread_usd < 0:
        raise SystemExit("--assumed-spread-usd cannot be negative.")
    if args.max_iter is not None and args.max_iter < 1:
        raise SystemExit("--max-iter must be positive when set.")
    if args.max_leaf_nodes < 2:
        raise SystemExit("--max-leaf-nodes must be at least 2.")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        raise SystemExit("--learning-rate must be positive.")
    if not math.isfinite(args.l2_regularization) or args.l2_regularization < 0:
        raise SystemExit("--l2-regularization cannot be negative.")
    if args.fast_ema < 2 or args.slow_ema <= args.fast_ema:
        raise SystemExit("--fast-ema must be >= 2 and less than --slow-ema.")
    if args.rsi_period < 2 or args.atr_period < 2:
        raise SystemExit("--rsi-period and --atr-period must be at least 2.")

    df = load_data(args.csv)
    if len(df) < 100:
        raise ValueError(
            f"Need at least 100 rows; the CSV has {len(df)}. "
            "Provide denser or longer data."
        )

    # Indicators/labels are computed on continuous data; date/month filtering
    # happens inside build_features after warm-up calculation.
    X, y, validation_data = build_features(
        df,
        fast_period=args.fast_ema,
        slow_period=args.slow_ema,
        rsi_period=args.rsi_period,
        atr_period=args.atr_period,
        max_spread=0.60,
        horizon=args.horizon,
        sl_multiplier=args.sl_multiplier,
        tp_multiplier=args.tp_multiplier,
        label_mode=args.label_mode,
        days=args.days,
        history_months=args.history_months,
        month_step=args.month_step,
        include_validation_data=True,
    )
    event_rows = validation_data[:, 0].astype(np.int64)
    spread_prices = validation_data[:, 1]
    atr_prices = validation_data[:, 2]
    entry_prices = validation_data[:, 3]
    exit_prices = validation_data[:, 4]
    directions = validation_data[:, 5]
    target_hit = validation_data[:, 7]
    if len(y) == 0:
        raise ValueError(
            "No EMA-crossover candidates in the selected window. "
            "Use a longer --days or --history-months range."
        )
    if len(np.unique(y)) != 2:
        raise ValueError("Training data has fewer than two target classes.")

    X_train, X_test, y_train, y_test, holdout_rows = chronological_split(
        X,
        y,
        args.test_fraction,
        event_rows=event_rows,
        purge_bars=args.horizon,
    )
    if len(X_train) == 0 or len(X_test) == 0:
        raise ValueError(
            f"Not enough crossover samples ({len(X)}) for "
            f"--test-fraction {args.test_fraction}."
        )

    spread_csv_available = bool(df.attrs.get("spread_available", False))
    spread_csv_available = spread_csv_available and bool(np.any(spread_prices > 0.0))
    assumed_spread = max(0.0, args.assumed_spread_usd)
    if assumed_spread > 0.0 and not spread_csv_available:
        spread_prices = np.full_like(spread_prices, assumed_spread)
        spread_costs_source = "assumed"
    elif spread_csv_available:
        spread_costs_source = "csv"
    else:
        spread_costs_source = "none"
    trade_costs_available = spread_costs_source != "none"
    if not trade_costs_available:
        print(
            "WARNING: cost-aware trading metrics are disabled; provide nonzero "
            "broker spread history in the CSV or set --assumed-spread-usd."
        )
    if args.slippage_price_per_side == 0.0:
        print("WARNING: slippage is assumed to be zero.")
    if args.commission_r_per_roundtrip == 0.0:
        print("WARNING: commission is assumed to be zero.")

    def fitted_model(
        train_X: np.ndarray,
        train_y: np.ndarray,
        *,
        chronological_calibration: bool,
    ):
        if args.model_type == "classifier" and args.calibrate:
            return make_calibrated_classifier(
                train_X,
                train_y,
                quick=args.quick,
                seed=args.seed,
                max_iter=args.max_iter,
                max_leaf_nodes=args.max_leaf_nodes,
                learning_rate=args.learning_rate,
                l2_regularization=args.l2_regularization,
                chronological=chronological_calibration,
            )
        model = make_model(
            args.model_type,
            quick=args.quick,
            seed=args.seed,
            max_iter=args.max_iter,
            max_leaf_nodes=args.max_leaf_nodes,
            learning_rate=args.learning_rate,
            l2_regularization=args.l2_regularization,
        )
        model.fit(train_X, train_y)
        return model

    def trade_metrics_for(
        probabilities: np.ndarray,
        test_rows: np.ndarray,
    ) -> dict[str, float | int] | None:
        if not trade_costs_available:
            return None
        return simulate_non_overlapping_trades(
            y[test_rows],
            probabilities,
            event_rows[test_rows],
            spread_prices[test_rows],
            atr_prices[test_rows],
            args.confidence_threshold,
            args.stop_r_multiple,
            args.target_r_multiple,
            args.slippage_price_per_side,
            args.commission_r_per_roundtrip,
            horizon_bars=args.horizon,
            entry_prices=entry_prices[test_rows],
            exit_prices=exit_prices[test_rows],
            directions=directions[test_rows],
        )

    fold_reports = []
    print("Walk-forward validation:")
    for fold_number, (wx_train, wx_test, wy_train, wy_test, test_indices) in enumerate(
        walk_forward_splits(
            X,
            y,
            args.walk_folds,
            event_rows=event_rows,
            purge_bars=args.horizon,
        ),
        start=1,
    ):
        if len(np.unique(wy_train)) < 2 or len(np.unique(wy_test)) < 2:
            print(f"  Fold {fold_number}: n/a (fold has a single class)")
            fold_reports.append({
                "fold": fold_number,
                "train_samples": len(wx_train),
                "test_samples": len(wx_test),
                "status": "single_class_fold",
            })
            continue
        walk_model = fitted_model(
            wx_train,
            wy_train,
            chronological_calibration=True,
        )
        walk_probabilities = predict_probability(walk_model, wx_test)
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
        trade_metrics = trade_metrics_for(walk_probabilities, test_indices)
        if trade_metrics is not None:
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

    holdout_model = fitted_model(
        X_train,
        y_train,
        chronological_calibration=True,
    )
    holdout_probabilities = predict_probability(holdout_model, X_test)
    holdout_metrics = {
        "train_samples": len(X_train),
        "test_samples": len(X_test),
        "roc_auc": (
            float(roc_auc_score(y_test, holdout_probabilities))
            if len(np.unique(y_test)) == 2 else None
        ),
        "pr_auc": (
            float(average_precision_score(y_test, holdout_probabilities))
            if len(np.unique(y_test)) == 2 else None
        ),
        "brier_score": float(brier_score_loss(y_test, holdout_probabilities)),
        "expected_calibration_error": expected_calibration_error(
            y_test, holdout_probabilities
        ),
    }
    holdout_trades = trade_metrics_for(holdout_probabilities, holdout_rows)
    if holdout_trades is not None:
        holdout_metrics.update(holdout_trades)

    report_path = args.validation_report or args.out.with_suffix(".validation.json")
    report = {
        "date_range": {
            "start": df["timestamp"].iloc[int(event_rows.min())].isoformat(),
            "end": df["timestamp"].iloc[int(event_rows.max())].isoformat(),
        },
        "spread_data_available": spread_csv_available,
        "spread_costs_source": spread_costs_source,
        "assumed_spread_usd": assumed_spread,
        "resolved_only_labels": False,
        "include_expiry_exits": True,
        "purge_bars": args.horizon,
        "walk_forward_folds": fold_reports,
        "holdout": holdout_metrics,
        "assumptions": {
            "confidence_threshold": args.confidence_threshold,
            "target_r_multiple": args.target_r_multiple,
            "stop_r_multiple": args.stop_r_multiple,
            "slippage_price_per_side": args.slippage_price_per_side,
            "commission_r_per_roundtrip": args.commission_r_per_roundtrip,
            "assumed_spread_usd": assumed_spread,
            "spread_source": (
                "CSV broker history"
                if spread_csv_available
                else "assumed" if assumed_spread > 0.0 else None
            ),
            "purge_bars": args.horizon,
            "non_overlapping_trade_horizon_bars": args.horizon,
            "resolved_only_labels": False,
            "include_expiry_exits": True,
            "label_mode": args.label_mode,
            "candidate_mode": "crossover",
        },
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(json_safe(report), indent=2, allow_nan=False),
        encoding="utf-8",
    )
    print(f"Wrote walk-forward report {report_path}")

    final_model = fitted_model(
        X,
        y,
        chronological_calibration=False,
    )
    print(
        f"Date range: {df['timestamp'].iloc[int(event_rows.min())].isoformat()} "
        f"to {df['timestamp'].iloc[int(event_rows.max())].isoformat()}"
    )
    print(
        f"Source rows: {len(df)} | Candidate trades: {len(X)} "
        f"| Purged train: {len(X_train)} | Holdout: {len(X_test)}"
    )
    print(f"Positive rate: {float(y.mean()):.4f}")
    print(
        f"Holdout ROC-AUC: {holdout_metrics['roc_auc']} | "
        f"Brier: {holdout_metrics['brier_score']:.4f} | "
        f"ECE: {holdout_metrics['expected_calibration_error']:.4f}"
    )
    if holdout_trades is not None:
        print(
            f"Holdout trades={holdout_trades['trades']} "
            f"net={holdout_trades['total_net_r']:.4f}R "
            f"expectancy={holdout_trades['expectancy_r']:.4f}R "
            f"maxDD={holdout_trades['max_drawdown_r']:.4f}R"
        )

    export_onnx(final_model, args.out)

    metadata = {
        "feature_names": FEATURE_NAMES,
        "input_shape": [1, len(FEATURE_NAMES)],
        "output_shape": [1, 1],
        "model_type": args.model_type,
        "calibration": (
            "isotonic_chronological_folds_cv_final"
            if args.model_type == "classifier" and args.calibrate
            else "none"
        ),
        "fast_ema_period": args.fast_ema,
        "slow_ema_period": args.slow_ema,
        "rsi_period": args.rsi_period,
        "atr_period": args.atr_period,
        "atr_sl_multiplier": args.sl_multiplier,
        "atr_tp_multiplier": args.tp_multiplier,
        "triple_barrier_horizon": args.horizon,
        "label_mode": args.label_mode,
        "include_expiry_exits": True,
        "resolved_only_labels": False,
        "purge_bars": args.horizon,
        "trained_on_all_data": True,
        "holdout_metrics": holdout_metrics,
        "target_hit_rate": float(target_hit.mean()),
        "max_iter": args.max_iter if args.max_iter is not None else (80 if args.quick else 250),
        "max_leaf_nodes": args.max_leaf_nodes,
        "learning_rate": args.learning_rate,
        "l2_regularization": args.l2_regularization,
        "max_spread": 0.60,
        "target_opset": 17,
        "walk_folds": args.walk_folds,
        "slippage_price_per_side": args.slippage_price_per_side,
        "commission_r_per_roundtrip": args.commission_r_per_roundtrip,
        "assumed_spread_usd": assumed_spread,
        "spread_costs_source": spread_costs_source,
        "confidence_threshold": args.confidence_threshold,
        "target_r_multiple": args.target_r_multiple,
        "stop_r_multiple": args.stop_r_multiple,
    }
    metadata_path = args.out.with_suffix(".json")
    metadata_path.write_text(
        json.dumps(json_safe(metadata), indent=2, allow_nan=False),
        encoding="utf-8",
    )
    print(f"Wrote {args.out}")
    print(f"Wrote {metadata_path}")


if __name__ == "__main__":
    main()
