from __future__ import annotations

from pathlib import Path

import pandas as pd

from stock_ml.common.config import load_config
from stock_ml.features.build import build_features_from_daily


def _sample_daily() -> pd.DataFrame:
    rows = []
    for offset in range(80):
        rows.append(
            {
                "trade_date": pd.Timestamp("2024-01-01") + pd.Timedelta(days=offset),
                "symbol": "sh.600000",
                "open": 10 + offset * 0.1,
                "high": 10.2 + offset * 0.1,
                "low": 9.8 + offset * 0.1,
                "close": 10.1 + offset * 0.1,
                "pre_close": 10 + offset * 0.1,
                "volume": 1000 + offset * 10,
                "amount": 10000 + offset * 100,
                "turn": 1.0 + offset * 0.01,
            }
        )
    return pd.DataFrame(rows)


def test_build_features_from_daily_generates_label_and_core_features() -> None:
    config = load_config(Path(__file__).resolve().parents[1] / "config.yaml")
    featured = build_features_from_daily(_sample_daily(), config)

    assert not featured.empty
    assert {"label", "next_return", "macd", "rsi_14", "return_5d"}.issubset(featured.columns)
    assert set(featured["label"].dropna().unique()).issubset({0, 1})
