#!/usr/bin/env python3
"""Walk-forward tuner for the gold ONNX strategy.

Builds corrected triple-barrier labels once per (label mode, horizon, R:R),
then compares feature sets and model families on purged expanding-window
folds.  Selection uses walk-forward metrics only; the final chronological
holdout is evaluated once for the selected configuration.

Cost assumptions are explicit: spread is per round trip in price units,
slippage is per side, and commission is in R per round trip.  Trades use
actual entry/exit prices and risk-normalized R, including horizon-expiry
exits and adverse gaps.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

import train_gold_onnx as trainer


@dataclass
class Dataset:
    X: np.ndarray
    y: np.ndarray
    event_rows: np.ndarray
    spread: np.ndarray
    atr: np.ndarray
    entry: np.ndarray
    exit: np.ndarray
    direction: np.ndarray
    target_hit: np.ndarray
    spread_source: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, default=Path("models/XAUUSD_M15.csv"))
    parser.add_argument("--history-months", type=int, default=60)
    parser.add_argument("--month-step", type=int, default=1)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--holdout-fraction", type=float, default=0.20)
    parser.add_argument("--threshold", type=float, default=0.60)
    parser.add_argument("--spread-usd", type=float, default=0.35)
    parser.add_argument("--slippage-per-side", type=float, default=0.05)
    parser.add_argument("--commission-r", type=float, default=0.02)
    parser.add_argument("--min-trades", type=int, default=20)
    parser.add_argument("--fast-ema", type=int, default=21)
    parser.add_argument("--slow-ema", type=int, default=50)
    parser.add_argument("--rsi-period", type=int, default=14)
    parser.add_argument("--atr-period", type=int, default=14)
    parser.add_argument("--quick", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--calibrate", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--out", type=Path, default=Path("tuning_results.json"))
    return parser.parse_args()


def build_dataset(
    csv: Path,
    history_months: int,
    month_step: int,
    horizon: int,
    sl: float,
    tp: float,
    label_mode: str,
    candidate_mode: str,
    spread_usd: float,
    fast_ema: int,
    slow_ema: int,
    rsi_period: int,
    atr_period: int,
) -> Dataset:
    df = trainer.load_data(csv)
    X, y, validation = trainer.build_features(
        df,
        fast_period=fast_ema,
        slow_period=slow_ema,
        rsi_period=rsi_period,
        atr_period=atr_period,
        max_spread=0.60,
        horizon=horizon,
        sl_multiplier=sl,
        tp_multiplier=tp,
        label_mode=label_mode,
        candidate_mode=candidate_mode,
        days=0,
        history_months=history_months,
        month_step=month_step,
        include_validation_data=True,
    )
    spread, source = trainer.resolve_spread_prices(validation[:, 1], spread_usd)
    return Dataset(
        X=X,
        y=y,
        event_rows=validation[:, 0].astype(np.int64),
        spread=spread,
        atr=validation[:, 2],
        entry=validation[:, 3],
        exit=validation[:, 4],
        direction=validation[:, 5],
        target_hit=validation[:, 7],
        spread_source=source,
    )


def chronological_holdout_rows(
    event_rows: np.ndarray,
    holdout_fraction: float,
    purge_bars: int,
) -> tuple[np.ndarray, np.ndarray]:
    split = int(len(event_rows) * (1.0 - holdout_fraction))
    if split <= 0 or split >= len(event_rows):
        raise ValueError("Holdout fraction leaves no train or test samples.")
    cutoff = event_rows[split] - purge_bars
    train_end = int(np.searchsorted(event_rows, cutoff, side="left"))
    if train_end <= 0 or train_end > split:
        raise ValueError(
            "Holdout split leaves no training samples before the holdout or "
            "includes holdout rows."
        )
    return np.arange(train_end), np.arange(split, len(event_rows))


def fit_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    model_kwargs: dict,
    args: argparse.Namespace,
):
    if args.calibrate and model_kwargs.get("model_type") == "classifier":
        return trainer.make_calibrated_classifier(
            X_train,
            y_train,
            quick=args.quick,
            max_iter=model_kwargs.get("max_iter"),
            max_leaf_nodes=model_kwargs.get("max_leaf_nodes", 31),
            learning_rate=model_kwargs.get("learning_rate", 0.05),
            l2_regularization=model_kwargs.get("l2_regularization", 1.0),
            chronological=True,
        )
    model = trainer.make_model(**model_kwargs)
    model.fit(X_train, y_train)
    return model


def simulate(
    dataset: Dataset,
    probabilities: np.ndarray,
    rows: np.ndarray,
    args: argparse.Namespace,
    horizon: int,
    sl: float,
    tp: float,
    threshold: float | None = None,
) -> dict[str, float | int]:
    return trainer.simulate_non_overlapping_trades(
        dataset.y[rows],
        probabilities,
        dataset.event_rows[rows],
        dataset.spread[rows],
        dataset.atr[rows],
        args.threshold if threshold is None else threshold,
        sl,
        tp,
        args.slippage_per_side,
        args.commission_r,
        horizon_bars=horizon,
        entry_prices=dataset.entry[rows],
        exit_prices=dataset.exit[rows],
        directions=dataset.direction[rows],
    )


def evaluate_walk_forward(
    dataset: Dataset,
    model_kwargs: dict,
    args: argparse.Namespace,
    rows: np.ndarray,
    horizon: int,
    sl: float,
    tp: float,
) -> dict:
    splits = trainer.walk_forward_splits(
        dataset.X[rows],
        dataset.y[rows],
        args.folds,
        event_rows=dataset.event_rows[rows],
        purge_bars=horizon,
    )
    fold_data = []
    for wx_train, wx_test, wy_train, wy_test, test_indices in splits:
        if len(np.unique(wy_train)) < 2 or len(np.unique(wy_test)) < 2:
            continue
        model = fit_model(wx_train, wy_train, model_kwargs, args)
        probabilities = trainer.predict_probability(model, wx_test)
        absolute_test = rows[test_indices]
        fold_data.append((wy_test, probabilities, absolute_test))

    def aggregate(threshold: float) -> dict:
        fold_rows = []
        for y_test, probabilities, absolute_test in fold_data:
            trade_metrics = simulate(
                dataset,
                probabilities,
                absolute_test,
                args,
                horizon,
                sl,
                tp,
                threshold=threshold,
            )
            fold_rows.append({
                "roc_auc": float(roc_auc_score(y_test, probabilities)),
                "pr_auc": float(average_precision_score(y_test, probabilities)),
                "brier": float(brier_score_loss(y_test, probabilities)),
                "ece": trainer.expected_calibration_error(y_test, probabilities),
                "trades": int(trade_metrics["trades"]),
                "expectancy_r": float(trade_metrics["expectancy_r"]),
                "total_net_r": float(trade_metrics["total_net_r"]),
                "max_drawdown_r": float(trade_metrics["max_drawdown_r"]),
            })

        aucs = [row["roc_auc"] for row in fold_rows if np.isfinite(row["roc_auc"])]
        total_trades = int(sum(row["trades"] for row in fold_rows))
        total_net_r = float(sum(row["total_net_r"] for row in fold_rows))
        aggregate_expectancy = (
            total_net_r / total_trades if total_trades > 0 else float("nan")
        )
        ex = [
            row["expectancy_r"]
            for row in fold_rows
            if np.isfinite(row["expectancy_r"])
        ]
        return {
            "folds": fold_rows,
            "walk_forward_mean_auc": float(np.mean(aucs)) if aucs else float("nan"),
            "walk_forward_min_auc": float(np.min(aucs)) if aucs else float("nan"),
            "walk_forward_mean_expectancy_r": (
                float(np.mean(ex)) if ex else float("nan")
            ),
            "walk_forward_aggregate_expectancy_r": aggregate_expectancy,
            "total_trades": total_trades,
            "total_net_r": total_net_r,
        }

    default_metrics = aggregate(args.threshold)
    best_threshold = args.threshold
    best_metrics = default_metrics
    best_key = None
    for threshold in np.arange(0.45, 0.76, 0.01):
        metrics = aggregate(float(threshold))
        if (
            metrics["total_trades"] >= args.min_trades
            and np.isfinite(metrics["walk_forward_aggregate_expectancy_r"])
        ):
            key = (
                metrics["walk_forward_aggregate_expectancy_r"],
                metrics["walk_forward_mean_auc"],
            )
            if best_key is None or key > best_key:
                best_key = key
                best_threshold = float(threshold)
                best_metrics = metrics

    result = dict(best_metrics)
    result["threshold"] = best_threshold
    result["default_threshold"] = args.threshold
    result["default_threshold_metrics"] = default_metrics
    result["threshold_source"] = (
        "walk_forward" if best_threshold != args.threshold else "configured"
    )
    return result


def evaluate_holdout(
    dataset: Dataset,
    model_kwargs: dict,
    args: argparse.Namespace,
    selection_rows: np.ndarray,
    holdout_rows: np.ndarray,
    horizon: int,
    sl: float,
    tp: float,
    threshold: float,
) -> dict:
    model = fit_model(
        dataset.X[selection_rows],
        dataset.y[selection_rows],
        model_kwargs,
        args,
    )
    probabilities = trainer.predict_probability(model, dataset.X[holdout_rows])
    y_test = dataset.y[holdout_rows]
    result = {
        "samples": int(len(holdout_rows)),
        "positive_rate": float(y_test.mean()),
        "roc_auc": (
            float(roc_auc_score(y_test, probabilities))
            if len(np.unique(y_test)) == 2 else None
        ),
        "pr_auc": (
            float(average_precision_score(y_test, probabilities))
            if len(np.unique(y_test)) == 2 else None
        ),
        "brier": float(brier_score_loss(y_test, probabilities)),
        "ece": trainer.expected_calibration_error(y_test, probabilities),
    }
    result.update(
        simulate(
            dataset,
            probabilities,
            holdout_rows,
            args,
            horizon,
            sl,
            tp,
            threshold=threshold,
        )
    )
    result["threshold"] = threshold
    return result


def main() -> None:
    args = parse_args()
    if args.fast_ema < 2 or args.slow_ema <= args.fast_ema:
        raise SystemExit("--fast-ema must be >= 2 and less than --slow-ema.")
    if args.rsi_period < 2 or args.atr_period < 2:
        raise SystemExit("--rsi-period and --atr-period must be at least 2.")
    experiments = [
        # label_mode, horizon, sl, tp, model_kwargs, candidate_mode
        ("intrabar", 24, 1.5, 3.0, {"model_type": "classifier"}, "crossover"),
        ("intrabar", 12, 1.5, 3.0, {"model_type": "classifier"}, "crossover"),
        ("intrabar", 6, 1.5, 3.0, {"model_type": "classifier"}, "crossover"),
        ("intrabar", 24, 1.0, 2.0, {"model_type": "classifier"}, "crossover"),
        ("close", 24, 1.5, 3.0, {"model_type": "classifier"}, "crossover"),
        ("intrabar", 24, 1.5, 3.0, {"model_type": "regressor"}, "crossover"),
        ("intrabar", 24, 1.5, 3.0, {"model_type": "classifier"}, "all"),
    ]
    dataset_cache: dict[tuple, Dataset] = {}
    results = []
    splits: dict[tuple, tuple] = {}
    cache_keys: list[tuple] = []

    for (
        label_mode,
        horizon,
        sl,
        tp,
        model_kwargs,
        candidate_mode,
    ) in experiments:
        started = time.time()
        cache_key = (
            label_mode,
            horizon,
            sl,
            tp,
            candidate_mode,
            args.fast_ema,
            args.slow_ema,
            args.rsi_period,
            args.atr_period,
        )
        if cache_key not in dataset_cache:
            dataset_cache[cache_key] = build_dataset(
                args.csv,
                args.history_months,
                args.month_step,
                horizon,
                sl,
                tp,
                label_mode,
                candidate_mode,
                args.spread_usd,
                args.fast_ema,
                args.slow_ema,
                args.rsi_period,
                args.atr_period,
            )
        dataset = dataset_cache[cache_key]
        selection_rows, holdout_rows = chronological_holdout_rows(
            dataset.event_rows, args.holdout_fraction, horizon
        )
        walk_forward = evaluate_walk_forward(
            dataset, model_kwargs, args, selection_rows, horizon, sl, tp
        )
        result = {
            "config": {
                "label_mode": label_mode,
                "horizon": horizon,
                "sl": sl,
                "tp": tp,
                "model_kwargs": model_kwargs,
                "candidate_mode": candidate_mode,
            },
            "data": {
                "samples": int(len(dataset.X)),
                "positive_rate": float(dataset.y.mean()),
                "selection_samples": int(len(selection_rows)),
                "holdout_samples": int(len(holdout_rows)),
                "spread_source": dataset.spread_source,
            },
            "walk_forward": walk_forward,
        }
        results.append(result)
        splits[cache_key] = (dataset, model_kwargs, selection_rows, holdout_rows)
        cache_keys.append(cache_key)
        print(
            f"{label_mode:8s} {candidate_mode:9s} h={horizon:3d} {sl:.1f}/{tp:.1f} "
            f"{model_kwargs['model_type']:10s} "
            f"n={result['data']['samples']:6d} "
            f"pos={result['data']['positive_rate']:.3f} "
            f"wfAUC={walk_forward['walk_forward_mean_auc']:.4f} "
            f"wfExp={walk_forward['walk_forward_aggregate_expectancy_r']:+.4f}R "
            f"trades={walk_forward['total_trades']:4d} "
            f"({time.time() - started:.1f}s)"
        )

    feasible = [
        result
        for result in results
        if result["walk_forward"]["total_trades"] >= args.min_trades
        and np.isfinite(result["walk_forward"]["walk_forward_aggregate_expectancy_r"])
    ]
    if feasible:
        selected = max(
            feasible,
            key=lambda result: (
                result["walk_forward"]["walk_forward_aggregate_expectancy_r"],
                result["walk_forward"]["walk_forward_mean_auc"],
            ),
        )
        selection_rule = "highest aggregate purged walk-forward net expectancy among configs with enough trades"
    else:
        selected = max(
            results,
            key=lambda result: (
                result["walk_forward"]["walk_forward_mean_auc"],
                result["walk_forward"]["walk_forward_aggregate_expectancy_r"]
                if np.isfinite(result["walk_forward"]["walk_forward_aggregate_expectancy_r"])
                else -1e9,
            ),
        )
        selection_rule = "no config met the trade minimum; highest mean walk-forward AUC"

    selected_index = next(
        index for index, result in enumerate(results) if result is selected
    )
    dataset, model_kwargs, selection_rows, holdout_rows = splits[
        cache_keys[selected_index]
    ]
    holdout = evaluate_holdout(
        dataset,
        model_kwargs,
        args,
        selection_rows,
        holdout_rows,
        selected["config"]["horizon"],
        selected["config"]["sl"],
        selected["config"]["tp"],
        threshold=float(selected["walk_forward"]["threshold"]),
    )

    output = {
        "selection_policy": selection_rule,
        "holdout_used_for_selection": False,
        "selected": {
            "config": selected["config"],
            "data": selected["data"],
            "walk_forward": selected["walk_forward"],
            "final_holdout": holdout,
        },
        "experiments": results,
        "notes": [
            "Walk-forward folds purge training events within the label horizon of the test start.",
            "The confidence threshold is selected on walk-forward data only; the holdout uses that threshold once.",
            "The final chronological holdout is evaluated once for the selected config and never used for selection.",
            "Labels include horizon-expiry exits; simulations use actual entry/exit prices and risk-normalized R.",
            f"Spread source: {dataset.spread_source} (CSV when nonzero, otherwise --spread-usd).",
        ],
    }
    args.out.write_text(
        json.dumps(output, indent=2, default=float), encoding="utf-8"
    )
    print(f"Selected: {selected['config']}")
    print(
        f"Final holdout: threshold={holdout['threshold']:.2f} "
        f"AUC={holdout['roc_auc']} "
        f"expectancy={holdout['expectancy_r']:+.4f}R "
        f"trades={holdout['trades']} net={holdout['total_net_r']:+.4f}R"
    )
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()