# GoldSwing AI MQL5 EA

Files:

- `GoldSwing_HighRisk_4K_AI.mq5`: MQL5 Expert Advisor.
- `train_gold_onnx.py`: triple-barrier data builder and ONNX exporter.
- `requirements.txt`: Python dependencies.

This is a speculative trading tool, not a guarantee of profit or investment advice.
Test in Strategy Tester and demo mode before any live use.

## Local web dashboard

The browser dashboard runs on the same Windows computer as the MetaTrader 5
terminal and keeps the terminal API bound to loopback. It is not a hosted or
multi-user service:

```powershell
python web_app.py
```

Open `http://127.0.0.1:8765`. Orders start locked. Unlocking requires an explicit
confirmation; each manual order has a second confirmation and requires positive
stop-loss and take-profit distances in the symbol's price units. The server
validates volume against broker limits, builds protective prices from the live
quote, checks broker stop levels, and calls MT5 `order_check` before sending.
The kill switch blocks new manual orders and writes `LOCKED` to
`MQL5/Files/GoldBotKillSwitch.txt`. The EA's `UseExternalKillSwitch` input is on
by default and fails closed if the file is absent; unlocking allows new EA
entries but does not close existing positions. Keep the dashboard and terminal
on the trusted local machine; do not expose this service through a proxy or
public network.

The native GUI remains available through `mt5_gui.c` and `mt5_bridge.py`. A
per-terminal lock prevents the web dashboard and native GUI from controlling
the same MT5 terminal at the same time.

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

Training now emits an expanding-window walk-forward report next to the model.
Each fold trains only on earlier samples and purges the 24-bar label horizon
before its test segment. It reports ROC-AUC, Brier score, expected calibration
error, and (when spread history exists) a conservative non-overlapping trade
sequence with net R, expectancy, profit factor, and max drawdown. Set the
slippage per side in symbol price units and round-trip commission in R using
your broker's contract specifications:

```bash
python train_gold_onnx.py --csv XAUUSD_M15.csv --history-months 24 \
  --slippage-price-per-side 0.05 --commission-r-per-roundtrip 0.02 \
  --validation-report reports/xauusd_walk_forward.json
```

These are historical estimates, not independent proof of profitability. The
simulation assumes losing labels reach the full stop and serializes candidate
trades for 24 bars. Forward results must be collected on the actual broker demo
account and analyzed separately:

```bash
python analyze_demo_forward.py --csv demo_trades.csv \
  --initial-equity 10000 --out reports/demo_forward.json
```

The demo CSV must have `timestamp`, `execution_status`, `gross_pnl`,
`commission`, `swap`, `spread_cost`, and `slippage_cost` columns. P&L,
commission, and swap use broker-reported signed account-currency values;
spread and slippage costs are nonnegative account-currency estimates. By
default, broker-fill P&L already includes spread/slippage through execution
prices, so the report shows those costs but does not subtract them twice. Use
`--pnl-basis mid_price` only if gross P&L was computed before those costs. Use
one row per filled/partial trade or rejected/error/cancelled order attempt. The report
includes net results, drawdown, loss streaks, costs, and failed execution rows;
its drawdown is realized-only and excludes open-position drawdown.

Required CSV columns:

- `timestamp` (or `time`, `date`, `datetime`)
- `open`
- `high`
- `low`
- `close`

Optional: `spread`

For cost-aware validation, provide nonzero historical `spread` values in price
units from the same broker/symbol. Missing or all-zero spread data disables the
cost-adjusted trading simulation rather than treating trading as free.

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

### Prepare a Hugging Face candle dataset

`prepare_hf_market_data.py` streams real OHLC bars from the existing
`zhh001/xauusd-gold-price-historical-data-2004-2025` Hugging Face dataset and
writes both a trainer-ready CSV and a Hugging Face Arrow dataset. It defaults to XAUUSD M1 and caps output
at five million actual rows per symbol; it never pads with synthetic candles.
That is a five-million-bar data cap, not a five-million-weight neural network:
the current ONNX trainer remains the existing six-feature gradient-boosting
regressor and does not yet learn candlestick-image or sequence patterns.
Check the source dataset card and confirm its terms before use:

```bash
python prepare_hf_market_data.py --revision <immutable-commit> \
  --symbols XAUUSD --timeframe M1 \
  --max-rows 5000000 --confirm-rights
python train_gold_onnx.py --csv data/huggingface/XAUUSD_M1.csv \
  --history-months 24 --no-quick --out models/xauusd_m1.onnx
```

Use `--source-format forex-parquet --dataset-repo Yllvar/fx-historical-data`
for the parquet layout used by `train_all_forex.py`. The gold source may contain
fewer than five million records; the script reports the actual count. Neither
source supplies broker-specific
spread, slippage, or commission assumptions, so those must be collected from the
chosen broker before treating cost-adjusted results as evidence. HF access must
be available from the machine running the downloader.

Portable utility options:

```bash
python convert_hf.py --cache /path/to/huggingface/snapshot --out-dir data
python inspect_jsonl.py /path/to/XAU_15m_data.jsonl --rows 5
python train_all_forex.py --out-dir data --history-months 24 --symbols EURUSD XAUUSD
```

Set `MT5_DIR`, `GOLDSWING_EA_SOURCE`, `GOLDSWING_WORK_DIR`, and optionally
`MT5_MQL5_ROOT` for `run_gold_sweep.ps1`.

## MetaTrader setup

On Windows, compile the EA against an installed MetaTrader 5 terminal:

```powershell
$env:MT5_DIR = "C:\Program Files\MetaTrader 5"
.\scripts\compile_mql5.ps1
```

For a non-default terminal data location, also set `MT5_MQL5_ROOT` to that
terminal's `MQL5` data directory.

GitHub Actions runs the Python test suite and a Windows MetaEditor compile on
pushes and pull requests. The Windows job downloads the official MetaQuotes
installer, verifies its Authenticode signer, compiles the EA, and uploads the
`.ex5` as a workflow artifact.

1. Copy `gold_swing_model.onnx` to `MQL5/Files/`.
2. Attach the EA to XAUUSD at the timeframe used for training.
3. Disable `UseONNXModel` for initial EA-only testing.
4. Validate with historical and forward testing before live use.

With `VerboseDebugLogs` enabled, the EA reports spread and signal state once
per new bar that passes the entry filters, throttles skip reasons to five
minutes, and logs ONNX scores/errors and trade retcodes. Calendar query
failures continue to follow `CalendarFailClosed`; calendar results are retried
after one hour. If terminal history is unavailable, the EA skips new entries
while continuing its position-management checks.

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
