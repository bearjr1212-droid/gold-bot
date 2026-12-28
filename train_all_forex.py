import subprocess
import argparse
from pathlib import Path
from datasets import load_dataset
import pandas as pd

symbols = [
    "EURUSD", "GBPUSD", "USDJPY", "USDCHF", "AUDUSD", "NZDUSD", "USDCAD",
    "EURJPY", "EURGBP", "EURAUD", "EURNZD", "EURCHF", "EURCAD",
    "GBPJPY", "GBPAUD", "GBPNZD", "GBPCHF", "GBPCAD",
    "AUDJPY", "AUDNZD", "AUDCHF", "AUDCAD",
    "NZDJPY", "CHFJPY", "CADJPY", "CADCHF",
    "NZDCAD", "NZDCHF", "XAUUSD", "XAGUSD",
]

parser = argparse.ArgumentParser()
parser.add_argument("--out-dir", type=Path, default=Path("."))
parser.add_argument("--history-months", type=int, default=24)
parser.add_argument("--symbols", nargs="*", default=symbols)
args = parser.parse_args()

args.out_dir.mkdir(parents=True, exist_ok=True)

for symbol in args.symbols:
    csv_path = args.out_dir / f"{symbol}_M15.csv"
    model_path = args.out_dir / f"{symbol.lower()}_swing_model.onnx"
    if model_path.exists():
        print(f"SKIP {symbol}: model exists")
        continue
    print(f"DOWNLOAD {symbol}")
    ds = load_dataset("Yllvar/fx-historical-data", data_files=f"{symbol}/{symbol}_M15.parquet", split="train")
    df = ds.to_pandas()
    df = df.rename(columns={"Time": "timestamp", "Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"})
    df["spread"] = 0.0
    df[["timestamp", "open", "high", "low", "close", "spread"]].to_csv(csv_path, index=False)
    print(f"TRAIN {symbol}")
    subprocess.run(
        [
            "python",
            "train_gold_onnx.py",
            "--csv",
            str(csv_path),
            "--out",
            str(model_path),
            "--history-months",
            str(args.history_months),
        ],
        check=True,
    )
print("DONE")
