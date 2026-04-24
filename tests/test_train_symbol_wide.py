from __future__ import annotations

from pathlib import Path

import pandas as pd

from stock_ml.common.config import load_config
from stock_ml.train.run_symbol_wide import prepare_symbol_wide_dataset, train_symbol_wide_pipeline


def _wide_dataset() -> pd.DataFrame:
    rows = []
    for day in range(80):
        trade_date = pd.Timestamp("2024-01-01") + pd.Timedelta(days=day)
        cycle = [100.0, 101.5, 99.5, 102.0]
        d_close = cycle[day % len(cycle)] + day * 0.05
        direction = 1 if (day + 1) % len(cycle) in {1, 3} else -1
        rows.append(
            {
                "trade_date": trade_date,
                "symbol": "sh.600000",
                "d_close": d_close,
                "d_open": d_close - 0.3,
                "d_ma_5": d_close - 0.1,
                "d_macd_dif": direction * 0.5 + day * 0.01,
                "d_kdj_k": 50 + direction * 10,
                "60_close": d_close + 0.2,
                "60_macd_dif": direction * 0.4 + day * 0.01,
                "w_boll_mid": d_close - 0.5,
            }
        )
    return pd.DataFrame(rows)


def test_prepare_symbol_wide_dataset_generates_target_columns() -> None:
    prepared = prepare_symbol_wide_dataset(_wide_dataset(), base_frequency="d", forecast_horizon=1)

    assert not prepared.empty
    assert {"next_return", "label"}.issubset(prepared.columns)
    assert prepared["next_return"].notna().all()
    assert set(prepared["label"].dropna().unique()).issubset({0, 1})


def test_train_symbol_wide_pipeline_writes_outputs(tmp_path: Path) -> None:
    config = load_config(Path(__file__).resolve().parents[1] / "config.yaml")
    dataset_path = tmp_path / "symbol_wide.parquet"
    model_path = tmp_path / "symbol_wide.pkl"
    metrics_path = tmp_path / "symbol_wide_metrics.json"
    prediction_path = tmp_path / "symbol_wide_predictions.parquet"
    feature_importance_path = tmp_path / "symbol_wide_feature_importance.parquet"
    _wide_dataset().to_parquet(dataset_path, index=False)

    metrics = train_symbol_wide_pipeline(
        config=config,
        dataset_path=dataset_path,
        model_output=model_path,
        metrics_output=metrics_path,
        prediction_output=prediction_path,
        feature_importance_output=feature_importance_path,
    )

    assert metrics["symbol"] == "sh.600000"
    assert metrics["feature_count"] > 0
    assert metrics["top_features"]
    assert model_path.exists()
    assert metrics_path.exists()
    assert prediction_path.exists()
    assert feature_importance_path.exists()
