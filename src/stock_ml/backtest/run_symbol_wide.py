from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from stock_ml.backtest.run import build_backtest_summary
from stock_ml.common.config import AppConfig, load_config
from stock_ml.common.io import read_parquet, write_json
from stock_ml.train.run_symbol_wide import train_symbol_wide_pipeline


def _default_report_path(config: AppConfig, dataset_path: Path) -> Path:
    return config.root_path / config.train.reports_dir / f"{dataset_path.stem}_backtest.json"


def _default_prediction_path(config: AppConfig, dataset_path: Path) -> Path:
    return config.root_path / config.train.reports_dir / f"{dataset_path.stem}_predictions.parquet"


def _ensure_predictions(
    config: AppConfig,
    prediction_path: str | Path | None = None,
    dataset_path: str | Path | None = None,
    base_frequency: str = "d",
    forecast_horizon: int = 1,
) -> tuple[pd.DataFrame, Path]:
    if prediction_path is not None:
        resolved_prediction_path = Path(prediction_path).resolve()
    elif dataset_path is not None:
        resolved_dataset_path = Path(dataset_path).resolve()
        resolved_prediction_path = _default_prediction_path(config, resolved_dataset_path)
        train_symbol_wide_pipeline(
            config=config,
            dataset_path=resolved_dataset_path,
            base_frequency=base_frequency,
            forecast_horizon=forecast_horizon,
            prediction_output=resolved_prediction_path,
        )
    else:
        raise ValueError("Either prediction_path or dataset_path must be provided.")

    if not resolved_prediction_path.exists():
        raise FileNotFoundError(
            f"Predictions not found at {resolved_prediction_path}. Run train.run_symbol_wide first or pass --dataset-path."
        )
    return read_parquet(resolved_prediction_path), resolved_prediction_path


def run_symbol_wide_backtest(
    config: AppConfig,
    prediction_path: str | Path | None = None,
    dataset_path: str | Path | None = None,
    base_frequency: str = "d",
    forecast_horizon: int = 1,
    report_output: str | Path | None = None,
    threshold: float | None = None,
) -> dict:
    predictions, resolved_prediction_path = _ensure_predictions(
        config=config,
        prediction_path=prediction_path,
        dataset_path=dataset_path,
        base_frequency=base_frequency,
        forecast_horizon=forecast_horizon,
    )
    report_path = (
        Path(report_output).resolve()
        if report_output
        else _default_report_path(
            config,
            Path(dataset_path).resolve() if dataset_path else resolved_prediction_path,
        )
    )
    summary = build_backtest_summary(
        predictions,
        threshold if threshold is not None else config.backtest.probability_threshold,
    )
    summary["prediction_path"] = str(resolved_prediction_path)
    write_json(summary, report_path)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a single-symbol time-series backtest from wide multiperiod predictions."
    )
    parser.add_argument("--config", default="config.yaml", help="Path to YAML config.")
    parser.add_argument("--prediction-path", default=None, help="Existing predictions parquet path.")
    parser.add_argument("--dataset-path", default=None, help="Wide dataset path. When set, retrains before backtesting.")
    parser.add_argument("--base-frequency", default="d", help="Base frequency used when retraining from dataset.")
    parser.add_argument("--forecast-horizon", type=int, default=1, help="Prediction horizon in base-frequency bars.")
    parser.add_argument("--report-output", default=None, help="Optional backtest report output path.")
    parser.add_argument("--threshold", type=float, default=None, help="Optional probability threshold override.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = load_config(args.config)
    summary = run_symbol_wide_backtest(
        config=config,
        prediction_path=args.prediction_path,
        dataset_path=args.dataset_path,
        base_frequency=args.base_frequency,
        forecast_horizon=args.forecast_horizon,
        report_output=args.report_output,
        threshold=args.threshold,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
