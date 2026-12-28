#!/usr/bin/env python3
"""
Normalize the MT5-exported CSV timestamps to the terminal's server timezone
so training features (hour_norm) match the EA's MqlDateTime (server time).

Usage:
    python normalize_csv.py --csv XAUUSD_M15.csv --server-tz "UTC+3" --out XAUUSD_M15_server.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True, type=Path)
    parser.add_argument(
        "--server-tz",
        required=True,
        help="IANA or fixed-offset tz, e.g. 'UTC+3', 'Europe/Moscow', 'America/New_York'.",
    )
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    df.columns = [str(c).strip().lower() for c in df.columns]

    time_col = None
    for candidate in ("timestamp", "time", "date", "datetime"):
        if candidate in df.columns:
            time_col = candidate
            break
    if time_col is None:
        raise SystemExit("No timestamp column found.")

    ts = pd.to_datetime(df[time_col], utc=True, errors="coerce").dt.tz_convert(args.server_tz)
    df[time_col] = ts.dt.strftime("%Y.%m.%d %H:%M")

    out = args.out or args.csv.with_suffix(".server.csv")
    df.to_csv(out, index=False)
    print(f"Wrote {out} ({len(df)} rows, tz={args.server_tz})")


if __name__ == "__main__":
    main()
