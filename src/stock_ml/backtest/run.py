from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from stock_ml.common.config import AppConfig, load_config
from stock_ml.common.io import read_parquet, write_json
from stock_ml.train.run import train_pipeline


def build_backtest_summary(predictions: pd.DataFrame, threshold: float) -> dict:
    frame = predictions.copy()
    frame["trade_date"] = pd.to_datetime(frame["trade_date"])
    selected = frame.loc[frame["prob_up"] >= threshold].copy()
    selected = selected.dropna(subset=["next_return"]).copy()

    if selected.empty:
        summary = {
            "trades": 0,
            "avg_daily_return": 0.0,
            "cumulative_return": 0.0,
            "win_rate": 0.0,
            "max_drawdown": 0.0,
        }
        return summary

    daily_returns = (
        selected.groupby("trade_date")["next_return"]
        .mean()
        .sort_index()
    )
    equity = (1 + daily_returns).cumprod()
    rolling_max = equity.cummax()
    drawdown = equity / rolling_max - 1.0

    summary = {
        "trades": int(len(selected)),
        "signal_days": int(len(daily_returns)),
        "avg_daily_return": float(daily_returns.mean()),
        "cumulative_return": float(equity.iloc[-1] - 1.0),
        "win_rate": float((selected["next_return"] > 0).mean()),
        "max_drawdown": float(drawdown.min()),
    }
    return summary


def _ensure_predictions(config: AppConfig, train_feature_source: str | None = None) -> pd.DataFrame:
    prediction_path = Path(config.prediction_path)
    if train_feature_source is not None:
        train_pipeline(config, feature_source=train_feature_source)
    elif not prediction_path.exists():
        raise FileNotFoundError(
            f"Predictions not found at {prediction_path}. Run train.run first or pass --train-feature-source."
        )
    return read_parquet(prediction_path)


def run_backtest(config: AppConfig, train_feature_source: str | None = None) -> dict:
    predictions = _ensure_predictions(config, train_feature_source=train_feature_source)
    summary = build_backtest_summary(
        predictions,
        config.backtest.probability_threshold,
    )
    write_json(summary, config.backtest_report_path)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate a simple backtest summary.")
    parser.add_argument("--config", default="config.yaml", help="Path to YAML config.")
    parser.add_argument(
        "--train-feature-source",
        choices=["parquet", "clickhouse"],
        default=None,
        help="Optional training feature source. When set, rebuild features and retrain before backtesting.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = load_config(args.config)
    summary = run_backtest(config, train_feature_source=args.train_feature_source)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
