from __future__ import annotations

from pathlib import Path

import pandas as pd

from stock_ml.backtest.run import build_backtest_summary
from stock_ml.common.config import load_config
from stock_ml.train.run import _time_split


def _dataset() -> pd.DataFrame:
    rows = []
    for day in range(20):
        for idx, symbol in enumerate(["sh.600000", "sz.000001"]):
            rows.append(
                {
                    "trade_date": pd.Timestamp("2024-01-01") + pd.Timedelta(days=day),
                    "symbol": symbol,
                    "feature_a": day + idx,
                    "feature_b": day * 0.1,
                    "label": int((day + idx) % 2 == 0),
                    "next_return": 0.01 if day % 2 == 0 else -0.005,
                }
            )
    return pd.DataFrame(rows)


def test_time_split_respects_date_order() -> None:
    config = load_config(Path(__file__).resolve().parents[1] / "config.yaml")
    train_df, valid_df, test_df = _time_split(
        _dataset(),
        config.train.train_ratio,
        config.train.valid_ratio,
    )

    assert train_df["trade_date"].max() < valid_df["trade_date"].min()
    assert valid_df["trade_date"].max() < test_df["trade_date"].min()


def test_backtest_summary_counts_trades_and_returns() -> None:
    predictions = pd.DataFrame(
        {
            "trade_date": pd.to_datetime(["2024-01-01", "2024-01-01", "2024-01-02"]),
            "symbol": ["a", "b", "a"],
            "prob_up": [0.7, 0.4, 0.8],
            "next_return": [0.02, -0.01, 0.03],
        }
    )

    summary = build_backtest_summary(predictions, threshold=0.55)
    assert summary["trades"] == 2
    assert summary["cumulative_return"] > 0
