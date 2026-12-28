import json
from pathlib import Path

path = Path(r"C:\Users\bearj\.cache\huggingface\hub\datasets--zhh001--xauusd-gold-price-historical-data-2004-2025\snapshots\888e158eec6404407a5ff5a3ba0ad1632f140225\XAU_15m_data.jsonl")
with open(path) as f:
    for i, line in zip(range(5), f):
        print(line.strip())
