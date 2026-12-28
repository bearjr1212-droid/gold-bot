import argparse
import json
import csv
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument(
    "--cache",
    type=Path,
    required=True,
    help="Snapshot directory containing XAU_15m_data.jsonl, XAU_5m_data.jsonl, and XAU_1m_data.jsonl",
)
parser.add_argument("--out-dir", type=Path, default=Path("."))
args = parser.parse_args()
cache = args.cache.resolve()
args.out_dir.mkdir(parents=True, exist_ok=True)

for tf_name, out_name in [("XAU_15m_data.jsonl", "XAUUSD_M15.csv"), ("XAU_5m_data.jsonl", "XAUUSD_M5.csv"), ("XAU_1m_data.jsonl", "XAUUSD_M1.csv")]:
    src = cache / tf_name
    dst = args.out_dir / out_name
    if not src.exists():
        print(f"SKIP {tf_name}: not found")
        continue
    with open(src) as fin, open(dst, "w", newline="") as fout:
        writer = csv.writer(fout)
        writer.writerow(["timestamp", "open", "high", "low", "close", "spread"])
        count = 0
        for line in fin:
            row = json.loads(line)
            writer.writerow([
                row["Date"],
                row["Open"],
                row["High"],
                row["Low"],
                row["Close"],
                0.0,
            ])
            count += 1
    print(f"Wrote {dst} with {count} rows")
