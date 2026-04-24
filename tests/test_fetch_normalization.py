from __future__ import annotations

import pandas as pd

from stock_ml.data.fetch import (
    _filter_a_share_equities,
    _normalize_adjust_factors,
    _normalize_bars,
)


def test_normalize_bars_for_daily_frequency_keeps_expected_columns() -> None:
    raw = pd.DataFrame(
        {
            "date": ["2024-01-02"],
            "code": ["sh.600000"],
            "open": ["10.0"],
            "high": ["10.5"],
            "low": ["9.8"],
            "close": ["10.2"],
            "preclose": ["9.9"],
            "volume": ["1000"],
            "amount": ["10000"],
            "turn": ["1.2"],
            "tradestatus": ["1"],
            "pctChg": ["3.0"],
            "isST": ["0"],
        }
    )
    bars = _normalize_bars(raw, "d")

    assert list(bars[["symbol", "frequency"]].iloc[0]) == ["sh.600000", "d"]
    assert "trade_time" in bars.columns
    assert "trade_date" in bars.columns
    assert bars["pre_close"].iloc[0] == 9.9


def test_normalize_adjust_factors_maps_baostock_columns() -> None:
    raw = pd.DataFrame(
        {
            "code": ["sh.600000"],
            "dividOperateDate": ["2024-01-10"],
            "foreAdjustFactor": ["1.01"],
            "backAdjustFactor": ["0.99"],
            "adjustFactor": ["1.00"],
        }
    )
    factors = _normalize_adjust_factors(raw)

    assert factors["symbol"].iloc[0] == "sh.600000"
    assert factors["fore_adjust_factor"].iloc[0] == 1.01
    assert str(factors["trade_date"].iloc[0]) == "2024-01-10"


def test_filter_a_share_equities_excludes_indexes_and_keeps_stocks() -> None:
    raw = pd.DataFrame(
        {
            "symbol": ["sh.000001", "sh.600000", "sz.000001", "sz.399001"],
            "code_name": ["上证综合指数", "浦发银行", "平安银行", "深证成指"],
            "trade_status": [1, 1, 1, 1],
            "market": ["sh", "sh", "sz", "sz"],
            "source": ["baostock"] * 4,
            "ingested_at": pd.to_datetime(["2024-01-01"] * 4),
        }
    )

    filtered = _filter_a_share_equities(raw)

    assert filtered["symbol"].tolist() == ["sh.600000", "sz.000001"]
