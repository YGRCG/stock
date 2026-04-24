from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline

from stock_ml.common.config import AppConfig, load_config
from stock_ml.common.io import ensure_parent, read_parquet, write_json, write_parquet


EXCLUDED_COLUMNS = {
    "trade_date",
    "symbol",
    "label",
    "next_return",
}


def _time_split(df: pd.DataFrame, train_ratio: float, valid_ratio: float) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    unique_dates = np.sort(df["trade_date"].unique())
    total = len(unique_dates)
    train_end = max(1, int(total * train_ratio))
    valid_end = max(train_end + 1, int(total * (train_ratio + valid_ratio)))

    train_dates = unique_dates[:train_end]
    valid_dates = unique_dates[train_end:valid_end]
    test_dates = unique_dates[valid_end:]
    if len(valid_dates) == 0 or len(test_dates) == 0:
        raise ValueError("Not enough dates to create train/valid/test splits.")

    train_df = df[df["trade_date"].isin(train_dates)].copy()
    valid_df = df[df["trade_date"].isin(valid_dates)].copy()
    test_df = df[df["trade_date"].isin(test_dates)].copy()
    return train_df, valid_df, test_df


def _feature_columns(df: pd.DataFrame) -> list[str]:
    return [
        col
        for col in df.columns
        if col not in EXCLUDED_COLUMNS and pd.api.types.is_numeric_dtype(df[col])
    ]


def _make_lgbm(random_state: int) -> Pipeline:
    try:
        from lightgbm import LGBMClassifier
    except ImportError as exc:
        raise RuntimeError(
            "lightgbm is not installed. Run `uv sync --extra dev` first."
        ) from exc

    model = LGBMClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=-1,
        num_leaves=31,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=random_state,
        verbose=-1,
    )
    pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("model", model),
        ]
    )
    pipeline.set_output(transform="pandas")
    return pipeline


def _make_logistic(random_state: int) -> Pipeline:
    model = LogisticRegression(max_iter=500, random_state=random_state)
    pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("model", model),
        ]
    )
    pipeline.set_output(transform="pandas")
    return pipeline


def _evaluate(y_true: pd.Series, probability: np.ndarray, threshold: float) -> dict[str, float]:
    prediction = (probability >= threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, prediction)),
        "precision": float(precision_score(y_true, prediction, zero_division=0)),
        "recall": float(recall_score(y_true, prediction, zero_division=0)),
        "f1": float(f1_score(y_true, prediction, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probability)),
    }


def prepare_symbol_wide_dataset(
    wide: pd.DataFrame,
    base_frequency: str = "d",
    forecast_horizon: int = 1,
) -> pd.DataFrame:
    if wide.empty:
        raise ValueError("Wide dataframe is empty.")

    close_column = f"{base_frequency}_close"
    if close_column not in wide.columns:
        raise ValueError(f"Required base close column is missing: {close_column}")

    prepared = wide.copy().sort_values("trade_date").reset_index(drop=True)
    prepared["trade_date"] = pd.to_datetime(prepared["trade_date"])
    prepared["symbol"] = prepared.get("symbol", "unknown")

    next_return = prepared[close_column].shift(-forecast_horizon) / prepared[close_column] - 1.0
    prepared["next_return"] = next_return
    prepared["label"] = (next_return > 0).astype("Int64")
    prepared = prepared.dropna(subset=["next_return", "label"]).reset_index(drop=True)
    return prepared


def _default_model_path(config: AppConfig, dataset_path: Path) -> Path:
    return config.root_path / config.train.model_dir / f"{dataset_path.stem}_lgbm.pkl"


def _default_metrics_path(config: AppConfig, dataset_path: Path) -> Path:
    return config.root_path / config.train.reports_dir / f"{dataset_path.stem}_metrics.json"


def _default_prediction_path(config: AppConfig, dataset_path: Path) -> Path:
    return config.root_path / config.train.reports_dir / f"{dataset_path.stem}_predictions.parquet"


def _default_feature_importance_path(config: AppConfig, dataset_path: Path) -> Path:
    return config.root_path / config.train.reports_dir / f"{dataset_path.stem}_feature_importance.parquet"


def _feature_importance_frame(model: Pipeline, feature_cols: list[str]) -> pd.DataFrame:
    estimator = model.named_steps["model"]
    importances = getattr(estimator, "feature_importances_", None)
    if importances is None:
        raise ValueError("Model does not expose feature_importances_.")

    frame = pd.DataFrame(
        {
            "feature": feature_cols,
            "importance": importances,
        }
    )
    frame["abs_importance_rank"] = frame["importance"].rank(method="dense", ascending=False).astype(int)
    return frame.sort_values(["importance", "feature"], ascending=[False, True]).reset_index(drop=True)


def train_symbol_wide_pipeline(
    config: AppConfig,
    dataset_path: str | Path,
    base_frequency: str = "d",
    forecast_horizon: int = 1,
    model_output: str | Path | None = None,
    metrics_output: str | Path | None = None,
    prediction_output: str | Path | None = None,
    feature_importance_output: str | Path | None = None,
) -> dict:
    dataset_path = Path(dataset_path).resolve()
    wide = read_parquet(dataset_path)
    df = prepare_symbol_wide_dataset(
        wide=wide,
        base_frequency=base_frequency,
        forecast_horizon=forecast_horizon,
    )

    symbol_count = df["symbol"].nunique()
    if symbol_count != 1:
        raise ValueError(f"Expected a single symbol in wide dataset, got {symbol_count}.")

    train_df, valid_df, test_df = _time_split(
        df,
        config.train.train_ratio,
        config.train.valid_ratio,
    )
    feature_cols = _feature_columns(df)
    if not feature_cols:
        raise ValueError("No numeric feature columns available for training.")

    x_train = train_df[feature_cols]
    y_train = train_df["label"].astype(int)
    x_valid = valid_df[feature_cols]
    y_valid = valid_df["label"].astype(int)
    x_test = test_df[feature_cols]
    y_test = test_df["label"].astype(int)

    lgbm = _make_lgbm(config.train.random_state)
    lgbm.fit(x_train, y_train)

    logistic = _make_logistic(config.train.random_state)
    logistic.fit(x_train, y_train)

    valid_proba = lgbm.predict_proba(x_valid)[:, 1]
    test_proba = lgbm.predict_proba(x_test)[:, 1]
    baseline_valid_proba = logistic.predict_proba(x_valid)[:, 1]
    baseline_test_proba = logistic.predict_proba(x_test)[:, 1]

    predictions = test_df[["trade_date", "symbol", "label", "next_return"]].copy()
    predictions["prob_up"] = test_proba
    predictions["prediction"] = (
        predictions["prob_up"] >= config.train.probability_threshold
    ).astype(int)
    feature_importance = _feature_importance_frame(lgbm, feature_cols)

    metrics = {
        "dataset_path": str(dataset_path),
        "symbol": str(df["symbol"].iloc[0]),
        "forecast_horizon": int(forecast_horizon),
        "base_frequency": base_frequency,
        "train_rows": int(len(train_df)),
        "valid_rows": int(len(valid_df)),
        "test_rows": int(len(test_df)),
        "feature_count": int(len(feature_cols)),
        "threshold": float(config.train.probability_threshold),
        "valid_metrics": _evaluate(
            y_valid,
            valid_proba,
            config.train.probability_threshold,
        ),
        "test_metrics": _evaluate(
            y_test,
            test_proba,
            config.train.probability_threshold,
        ),
        "baseline_valid_metrics": _evaluate(
            y_valid,
            baseline_valid_proba,
            config.train.probability_threshold,
        ),
        "baseline_test_metrics": _evaluate(
            y_test,
            baseline_test_proba,
            config.train.probability_threshold,
        ),
        "top_features": feature_importance.head(10).to_dict(orient="records"),
    }

    resolved_model_path = Path(model_output).resolve() if model_output else _default_model_path(config, dataset_path)
    resolved_metrics_path = Path(metrics_output).resolve() if metrics_output else _default_metrics_path(config, dataset_path)
    resolved_prediction_path = (
        Path(prediction_output).resolve()
        if prediction_output
        else _default_prediction_path(config, dataset_path)
    )
    resolved_feature_importance_path = (
        Path(feature_importance_output).resolve()
        if feature_importance_output
        else _default_feature_importance_path(config, dataset_path)
    )

    ensure_parent(resolved_model_path)
    with resolved_model_path.open("wb") as handle:
        pickle.dump(
            {
                "model": lgbm,
                "features": feature_cols,
                "metrics": metrics,
            },
            handle,
        )
    write_json(metrics, resolved_metrics_path)
    write_parquet(predictions, resolved_prediction_path)
    write_parquet(feature_importance, resolved_feature_importance_path)
    return metrics


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a single-symbol time-series model from a wide multiperiod feature table.")
    parser.add_argument("--config", default="config.yaml", help="Path to YAML config.")
    parser.add_argument("--dataset-path", required=True, help="Path to the wide multiperiod parquet dataset.")
    parser.add_argument("--base-frequency", default="d", help="Base frequency used to derive the target column.")
    parser.add_argument("--forecast-horizon", type=int, default=1, help="Prediction horizon in base-frequency bars.")
    parser.add_argument("--model-output", default=None, help="Optional model output path.")
    parser.add_argument("--metrics-output", default=None, help="Optional metrics JSON output path.")
    parser.add_argument("--prediction-output", default=None, help="Optional predictions parquet output path.")
    parser.add_argument("--feature-importance-output", default=None, help="Optional feature importance parquet output path.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = load_config(args.config)
    metrics = train_symbol_wide_pipeline(
        config=config,
        dataset_path=args.dataset_path,
        base_frequency=args.base_frequency,
        forecast_horizon=args.forecast_horizon,
        model_output=args.model_output,
        metrics_output=args.metrics_output,
        prediction_output=args.prediction_output,
        feature_importance_output=args.feature_importance_output,
    )
    print(json.dumps(metrics["test_metrics"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
