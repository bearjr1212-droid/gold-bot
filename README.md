# GoldSwing AI MQL5 EA

Files:

- `GoldSwing_HighRisk_4K_AI.mq5`: MQL5 Expert Advisor.
- `train_gold_onnx.py`: triple-barrier data builder and ONNX exporter.
- `requirements.txt`: Python dependencies.

This is a speculative trading tool, not a guarantee of profit or investment advice.
Test in Strategy Tester and demo mode before any live use.

## Python setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python train_gold_onnx.py --csv XAUUSD_M15.csv --out gold_swing_model.onnx
```

The default is a quick 7-day run based on the newest timestamps in the CSV:

```bash
python train_gold_onnx.py --csv XAUUSD_M15.csv --days 7 --quick
python train_gold_onnx.py --csv XAUUSD_M15.csv --days 7 --no-quick
```

For a two-year history sampled quarterly (one month every 3 months):

```bash
python train_gold_onnx.py --csv XAUUSD_M15.csv \
  --history-months 24 --month-step 3 --quick
```

Required CSV columns:

- `timestamp` (or `time`, `date`, `datetime`)
- `open`
- `high`
- `low`
- `close`

Optional: `spread`

The exporter creates a model with input `[1,6]` and a single continuous output
`[1,1]`. The EA clamps that value to `[0,1]` and uses it as the confidence score.

Training data is restricted to the same EMA-crossover, RSI, and close filters used
by the EA. Indicators are evaluated on the last completed candle, matching MQL5
bar 1 behavior.

Feature order:

```text
[direction, ema_gap_pct, rsi_norm, atr_norm, spread_norm, hour_norm]
```

Run trainer checks with:

```bash
python test_trainer.py
```

## MetaTrader setup

1. Compile the `.mq5` file in MetaEditor.
2. Copy `gold_swing_model.onnx` to `MQL5/Files/`.
3. Attach the EA to XAUUSD at the timeframe used for training.
4. Disable `UseONNXModel` for initial EA-only testing.
5. Validate with historical and forward testing before live use.

### Export broker history for training

1. Copy `ExportGoldHistory.mq5` into the terminal's `MQL5/Scripts` folder.
2. Open it in MetaEditor and compile it.
3. In MT5, open the broker's gold symbol (including any suffix) on M15, then run
   `ExportGoldHistory` from Navigator → Scripts.
4. Set `ExportSymbol` to the exact broker symbol if needed, `ExportDays` to `730`,
   and `OutputFile` to a CSV filename. Let MT5 download the historical bars.
5. Find the CSV via File → Open Data Folder → `MQL5/Files`, then attach it here.

The export uses broker server timestamps and converts spread points into price
units. Make sure MT5 has loaded the full requested date range; the script reports
the number of bars copied and warns if history appears incomplete.

The optional native economic-calendar filter pauses around matching scheduled
events (USD, high importance by default). It does not predict unscheduled news or
market direction. Calendar access can be unavailable in the Strategy Tester or
when the terminal has no calendar connection; `CalendarFailClosed` controls whether
such errors block new entries. For a test run without calendar data, disable
`UseEconomicCalendarFilter` and separately account for the news blackout in the
test assumptions.
"# gold-bot" 
