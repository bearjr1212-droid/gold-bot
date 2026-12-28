import argparse
import json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("path", nargs="?", type=Path)
parser.add_argument("--rows", type=int, default=5)
args = parser.parse_args()
path = args.path
if path is None:
    raise SystemExit("Provide the JSONL path as a positional argument.")
with open(path) as f:
    for i, line in zip(range(args.rows), f):
        print(line.strip())
