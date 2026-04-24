from __future__ import annotations

import pandas as pd

from stock_ml.features.build_symbol_multiperiod import (
    build_symbol_multiperiod_features,
    build_symbol_multiperiod_wide_features,
)


def _sample_bars() -> pd.DataFrame:
    rows = []
    for frequency in ["d", "60", "w"]:
        for offset in range(80):
            if frequency == "w" and offset % 5 != 0:
                continue
            base = 10 + offset * 0.1 + (0.5 if frequency == "60" else 0.0)
            rows.append(
                {
                    "symbol": "sh.600000",
                    "frequency": frequency,
                    "trade_time": pd.Timestamp("2024-01-01") + pd.Timedelta(days=offset),
                    "trade_date": pd.Timestamp("2024-01-01") + pd.Timedelta(days=offset),
                    "open": base,
                    "high": base + 0.2,
                    "low": base - 0.2,
                    "close": base + 0.1,
                    "pre_close": base - 0.05,
                    "volume": 1000 + offset * 10,
                    "amount": 10000 + offset * 100,
                    "turn": 1.0 + offset * 0.01,
                }
            )
    return pd.DataFrame(rows)


def test_build_symbol_multiperiod_features_generates_indicators_for_each_frequency() -> None:
    featured = build_symbol_multiperiod_features(_sample_bars(), ma_windows=[5, 10, 20, 60])

    assert not featured.empty
    assert set(featured["frequency"].unique()) == {"d", "60", "w"}
    assert {
        "ma_5",
        "ma_gap_20",
        "macd_dif",
        "macd_dea",
        "macd_hist",
        "kdj_k",
        "kdj_d",
        "kdj_j",
        "boll_mid",
        "boll_upper",
        "boll_lower",
        "boll_width",
    }.issubset(featured.columns)

    daily = featured.loc[featured["frequency"] == "d"]
    hourly = featured.loc[featured["frequency"] == "60"]
    assert daily["ma_5"].notna().any()
    assert hourly["boll_mid"].notna().any()


def test_build_symbol_multiperiod_wide_features_aligns_non_daily_frequencies() -> None:
    featured = build_symbol_multiperiod_features(_sample_bars(), ma_windows=[5, 10, 20, 60])
    wide = build_symbol_multiperiod_wide_features(featured, base_frequency="d")

    assert not wide.empty
    assert "d_close" in wide.columns
    assert "60_macd_dif" in wide.columns
    assert "w_boll_mid" in wide.columns
    assert "60_trade_time" in wide.columns
    assert "w_trade_time" in wide.columns
    assert len(wide) == len(featured.loc[featured["frequency"] == "d"])
    assert wide["60_trade_time"].notna().any()
    assert wide["w_trade_time"].notna().any()
