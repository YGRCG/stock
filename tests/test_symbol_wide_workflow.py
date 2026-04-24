from __future__ import annotations

from pathlib import Path

import pandas as pd

from stock_ml.common.config import load_config
from stock_ml.pipeline.run_symbol_wide_workflow import run_symbol_wide_workflow


def _bars() -> pd.DataFrame:
    rows = []
    for frequency in ["d", "60", "w"]:
        for offset in range(80):
            if frequency == "w" and offset % 5 != 0:
                continue
            base = [100.0, 101.5, 99.5, 102.0][offset % 4] + offset * 0.05
            if frequency == "60":
                base += 0.2
            rows.append(
                {
                    "symbol": "sh.600000",
                    "frequency": frequency,
                    "trade_time": pd.Timestamp("2024-01-01") + pd.Timedelta(days=offset),
                    "trade_date": pd.Timestamp("2024-01-01") + pd.Timedelta(days=offset),
                    "open": base - 0.3,
                    "high": base + 0.2,
                    "low": base - 0.2,
                    "close": base,
                    "pre_close": base - 0.1,
                    "volume": 1000 + offset * 10,
                    "amount": 10000 + offset * 100,
                    "turn": 1.0 + offset * 0.01,
                }
            )
    return pd.DataFrame(rows)


def test_run_symbol_wide_workflow_writes_all_outputs(tmp_path: Path, monkeypatch) -> None:
    config = load_config(Path(__file__).resolve().parents[1] / "config.yaml")

    def fake_run_build(**_kwargs):
        return _bars()

    monkeypatch.setattr(
        "stock_ml.pipeline.run_symbol_wide_workflow.run_build",
        fake_run_build,
    )

    result = run_symbol_wide_workflow(
        config=config,
        symbol="sh.600000",
        dataset_output=tmp_path / "dataset.parquet",
        model_output=tmp_path / "model.pkl",
        metrics_output=tmp_path / "metrics.json",
        prediction_output=tmp_path / "predictions.parquet",
        feature_importance_output=tmp_path / "feature_importance.parquet",
        report_output=tmp_path / "backtest.json",
        markdown_report_output=tmp_path / "summary.md",
        html_report_output=tmp_path / "summary.html",
    )

    assert result["symbol"] == "sh.600000"
    assert Path(result["dataset_path"]).exists()
    assert Path(result["model_path"]).exists()
    assert Path(result["metrics_path"]).exists()
    assert Path(result["prediction_path"]).exists()
    assert Path(result["feature_importance_path"]).exists()
    assert Path(result["backtest_report_path"]).exists()
    assert Path(result["markdown_report_path"]).exists()
    assert Path(result["html_report_path"]).exists()
    assert "Top Features" in Path(result["markdown_report_path"]).read_text(encoding="utf-8")
    html_report = Path(result["html_report_path"]).read_text(encoding="utf-8")
    assert "<h2>Top Features</h2>" in html_report
    assert "<h2>Charts</h2>" in html_report
    assert "<svg" in html_report
    assert "threshold 0.55" in html_report
    assert "2024-" in html_report
