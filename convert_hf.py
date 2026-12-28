import json
import csv
import sys
from pathlib import Path

cache = Path(r"C:\Users\bearj\.cache\huggingface\hub\datasets--zhh001--xauusd-gold-price-historical-data-2004-2025\snapshots\888e158eec6404407a5ff5a3ba0ad1632f140225")

for tf_name, out_name in [("XAU_15m_data.jsonl", "XAUUSD_M15.csv"), ("XAU_5m_data.jsonl", "XAUUSD_M5.csv"), ("XAU_1m_data.jsonl", "XAUUSD_M1.csv")]:
    src = cache / tf_name
    dst = Path(out_name)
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
