#!/usr/bin/env python3
"""Summarize broker-exported demo forward trades and execution failures."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pandas as pd


REQUIRED_COLUMNS = {
    "timestamp",
    "execution_status",
    "gross_pnl",
    "commission",
    "swap",
    "spread_cost",
    "slippage_cost",
}


def analyze_demo_log(
    frame: pd.DataFrame,
    initial_equity: float,
    pnl_basis: str = "broker_fill",
) -> dict:
    missing = REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")
    if frame.empty:
        raise ValueError("The demo log contains no rows")
    if pnl_basis not in {"broker_fill", "mid_price"}:
        raise ValueError("pnl_basis must be 'broker_fill' or 'mid_price'")
    if not math.isfinite(initial_equity) or initial_equity <= 0:
        raise ValueError("initial_equity must be finite and greater than zero")

    data = frame.copy()
    data["timestamp"] = pd.to_datetime(data["timestamp"], utc=True, errors="coerce")
    if data["timestamp"].isna().any():
        raise ValueError("Every row must have a valid timestamp")
    data["execution_status"] = data["execution_status"].astype(str).str.strip().str.lower()
    allowed_statuses = {"filled", "partial", "rejected", "error", "cancelled"}
    unknown = set(data["execution_status"]) - allowed_statuses
    if unknown:
        raise ValueError(f"Unknown execution statuses: {', '.join(sorted(unknown))}")

    money_columns = [
        "gross_pnl", "commission", "swap", "spread_cost", "slippage_cost"
    ]
    for column in money_columns:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    filled = data["execution_status"].isin({"filled", "partial"})
    if data.loc[filled, money_columns].isna().any().any():
        raise ValueError("Filled trades require numeric P&L, commission, swap, spread, and slippage")
    data.loc[~filled, money_columns] = 0.0
    for column in ("spread_cost", "slippage_cost"):
        if (data.loc[filled, column] < 0).any():
            raise ValueError(f"{column} must be a nonnegative cost")

    data = data.sort_values("timestamp", kind="stable")
    data["net_pnl"] = data["gross_pnl"] + data["commission"] + data["swap"]
    if pnl_basis == "mid_price":
        data["net_pnl"] -= data["spread_cost"] + data["slippage_cost"]
    realized = data.loc[filled].copy()
    cumulative = realized["net_pnl"].cumsum() + initial_equity
    peaks = cumulative.cummax().clip(lower=initial_equity)
    drawdowns = peaks - cumulative
    losses = realized["net_pnl"].to_numpy(dtype=float)

    loss_streak = max_loss_streak = 0
    for pnl in losses:
        loss_streak = loss_streak + 1 if pnl < 0 else 0
        max_loss_streak = max(max_loss_streak, loss_streak)

    gains = float(realized.loc[realized["net_pnl"] > 0, "net_pnl"].sum())
    losses_abs = float(-realized.loc[realized["net_pnl"] < 0, "net_pnl"].sum())
    net = float(realized["net_pnl"].sum())
    trade_count = len(realized)
    max_dd = float(drawdowns.max()) if len(drawdowns) else 0.0
    return {
        "period_start": data["timestamp"].min().isoformat(),
        "period_end": data["timestamp"].max().isoformat(),
        "initial_equity": float(initial_equity),
        "pnl_basis": pnl_basis,
        "spread_slippage_embedded_in_gross_pnl": pnl_basis == "broker_fill",
        "attempts": int(len(data)),
        "filled_or_partial": int(trade_count),
        "rejected": int((data["execution_status"] == "rejected").sum()),
        "errors": int((data["execution_status"] == "error").sum()),
        "cancelled": int((data["execution_status"] == "cancelled").sum()),
        "gross_pnl": float(realized["gross_pnl"].sum()),
        "commission": float(realized["commission"].sum()),
        "swap": float(realized["swap"].sum()),
        "spread_cost": float(realized["spread_cost"].sum()),
        "slippage_cost": float(realized["slippage_cost"].sum()),
        "net_pnl": net,
        "expectancy_per_trade": net / trade_count if trade_count else None,
        "win_rate": (
            float((realized["net_pnl"] > 0).mean()) if trade_count else None
        ),
        "profit_factor": gains / losses_abs if losses_abs else None,
        "max_drawdown": max_dd,
        "max_drawdown_pct": max_dd / initial_equity * 100.0,
        "max_consecutive_losses": int(max_loss_streak),
        "failure_rows": data.loc[
            ~filled,
            ["timestamp", "execution_status"]
            + (["failure_reason"] if "failure_reason" in data.columns else []),
        ].astype(str).to_dict(orient="records"),
        "drawdown_scope": "realized trade equity; excludes open-position drawdown",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True, type=Path)
    parser.add_argument("--initial-equity", required=True, type=float)
    parser.add_argument(
        "--pnl-basis",
        choices=("broker_fill", "mid_price"),
        default="broker_fill",
        help="Broker fills already include spread/slippage; use mid_price only when gross_pnl does not.",
    )
    parser.add_argument("--out", type=Path, default=Path("demo_forward_report.json"))
    args = parser.parse_args()

    report = analyze_demo_log(
        pd.read_csv(args.csv), args.initial_equity, args.pnl_basis
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(report, indent=2, allow_nan=False))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
