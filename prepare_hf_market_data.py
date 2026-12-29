#!/usr/bin/env python3
"""Stream broker-history bars from Hugging Face into CSV and Arrow datasets."""
from __future__ import annotations

import argparse
import csv
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


FIELD_ALIASES = {
    "timestamp": ("timestamp", "time", "date", "datetime"),
    "open": ("open",),
    "high": ("high",),
    "low": ("low",),
    "close": ("close",),
}


def normalize_row(row: dict) -> dict[str, str | float]:
    lowered = {str(key).strip().lower(): value for key, value in row.items()}
    normalized = {}
    for output, candidates in FIELD_ALIASES.items():
        key = next((candidate for candidate in candidates if candidate in lowered), None)
        if key is None:
            raise ValueError(f"source row missing {output}")
        value = lowered[key]
        if output == "timestamp":
            if isinstance(value, (int, float)):
                unit = "s" if abs(value) < 100_000_000_000 else "ms"
                timestamp = pd.to_datetime(value, unit=unit, utc=True, errors="coerce")
            else:
                timestamp = pd.to_datetime(value, utc=True, errors="coerce")
            if pd.isna(timestamp):
                raise ValueError(f"invalid source timestamp: {value!r}")
            normalized[output] = timestamp.isoformat()
        else:
            number = float(value)
            if not math.isfinite(number):
                raise ValueError(f"invalid {output} value: {value!r}")
            normalized[output] = number

    if normalized["high"] < max(normalized["open"], normalized["close"]):
        raise ValueError("source high is below open or close")
    if normalized["low"] > min(normalized["open"], normalized["close"]):
        raise ValueError("source low is above open or close")
    return normalized


def prepare_symbol(
    repo_id: str,
    revision: str,
    source_format: str,
    symbol: str,
    timeframe: str,
    max_rows: int,
    output_dir: Path,
) -> int:
    from datasets import Dataset, load_dataset

    if source_format == "gold-jsonl":
        timeframe_name = {"M1": "1m", "M5": "5m", "M15": "15m"}[timeframe]
        source_file = f"XAU_{timeframe_name}_data.jsonl"
        source_url = (
            f"https://huggingface.co/datasets/{repo_id}/resolve/"
            f"{revision}/{source_file}"
        )
        from retry import retry

        def load_source():
            return load_dataset(
                "json",
                data_files=source_url,
                split="train",
                streaming=True,
            )

        source = retry(load_source, attempts=3, base_delay=1.0)
    else:
        source_file = f"{symbol}/{symbol}_{timeframe}.parquet"
        from retry import retry

        def load_dataset_source():
            return load_dataset(
                repo_id,
                data_files=source_file,
                split="train",
                streaming=True,
                revision=revision,
            )

        source = retry(load_dataset_source, attempts=3, base_delay=1.0)
    csv_path = output_dir / f"{symbol}_{timeframe}.csv"
    columns = ["timestamp", "open", "high", "low", "close"]
    row_count = 0
    last_timestamp = None
    output_dir.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=columns)
        writer.writeheader()
        for source_row in source:
            row = normalize_row(source_row)
            if last_timestamp is not None and row["timestamp"] < last_timestamp:
                raise ValueError(
                    f"{repo_id}:{source_file} is not chronological near row {row_count + 1}"
                )
            writer.writerow(row)
            last_timestamp = row["timestamp"]
            row_count += 1
            if row_count >= max_rows:
                break

    if row_count == 0:
        raise ValueError(f"No records returned for {repo_id}:{source_file}")
    arrow_path = output_dir / f"{symbol}_{timeframe}_dataset"
    Dataset.from_csv(str(csv_path)).save_to_disk(str(arrow_path))
    provenance = {
        "source_dataset": repo_id,
        "revision": revision,
        "source_file": source_file,
        "source_format": source_format,
        "rows_written": row_count,
        "timeframe": timeframe,
        "spread_available": False,
        "license_checked_by_user": True,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (output_dir / f"{symbol}_{timeframe}.provenance.json").write_text(
        json.dumps(provenance, indent=2),
        encoding="utf-8",
    )
    return row_count


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset-repo",
        default="zhh001/xauusd-gold-price-historical-data-2004-2025",
        help="Hugging Face dataset repository ID.",
    )
    parser.add_argument(
        "--revision",
        default="main",
        help="Hugging Face branch, tag, or commit; use a commit for reproducible data.",
    )
    parser.add_argument("--symbols", nargs="+", default=["XAUUSD"])
    parser.add_argument(
        "--timeframe",
        choices=("M1", "M5", "M15"),
        default="M1",
    )
    parser.add_argument(
        "--source-format",
        choices=("gold-jsonl", "forex-parquet"),
        default="gold-jsonl",
        help="Use the existing XAU JSONL source or the FX parquet dataset layout.",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=5_000_000,
        help="Maximum rows per symbol; fewer rows are kept if the source is shorter.",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("data/huggingface"))
    parser.add_argument(
        "--confirm-rights",
        action="store_true",
        help="Confirm that you checked the dataset terms and are permitted to use the data.",
    )
    args = parser.parse_args()
    if not args.confirm_rights:
        raise SystemExit(
            "Check the Hugging Face dataset card and terms first, then pass --confirm-rights."
        )
    if args.max_rows < 500:
        raise SystemExit("--max-rows must be at least 500 for the trainer.")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for symbol in args.symbols:
        count = prepare_symbol(
            args.dataset_repo,
            args.revision,
            args.source_format,
            symbol.upper(),
            args.timeframe,
            args.max_rows,
            args.out_dir,
        )
        print(
            f"{symbol.upper()} {args.timeframe}: wrote {count:,} real source rows "
            f"from {args.dataset_repo} ({args.revision}); no synthetic padding added."
        )
        print(f"CSV: {args.out_dir / f'{symbol.upper()}_{args.timeframe}.csv'}")
        print(
            "No spread was synthesized; cost-aware validation requires broker spread "
            "history to be added separately."
        )


if __name__ == "__main__":
    main()
