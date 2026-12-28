import subprocess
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

for symbol in symbols:
    csv_path = Path(f"{symbol}_M15.csv")
    model_path = Path(f"{symbol.lower()}_swing_model.onnx")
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
        ["python", "train_gold_onnx.py", "--csv", str(csv_path), "--out", str(model_path), "--history-months", "24"],
        check=True,
    )
print("DONE")
PY