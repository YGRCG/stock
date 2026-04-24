from __future__ import annotations

from pathlib import Path

import pandas as pd

from stock_ml.common.config import load_config
from stock_ml.backtest.run_symbol_wide import run_symbol_wide_backtest


def _predictions() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "trade_date": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]),
            "symbol": ["sh.600000", "sh.600000", "sh.600000"],
            "label": [1, 0, 1],
            "next_return": [0.02, -0.01, 0.03],
            "prob_up": [0.7, 0.2, 0.8],
            "prediction": [1, 0, 1],
        }
    )


def test_run_symbol_wide_backtest_from_predictions(tmp_path: Path) -> None:
    config = load_config(Path(__file__).resolve().parents[1] / "config.yaml")
    prediction_path = tmp_path / "predictions.parquet"
    report_path = tmp_path / "backtest.json"
    _predictions().to_parquet(prediction_path, index=False)

    summary = run_symbol_wide_backtest(
        config=config,
        prediction_path=prediction_path,
        report_output=report_path,
        threshold=0.55,
    )

    assert summary["trades"] == 2
    assert summary["cumulative_return"] > 0
    assert summary["prediction_path"] == str(prediction_path.resolve())
    assert report_path.exists()
