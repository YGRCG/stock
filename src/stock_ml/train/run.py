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
from stock_ml.features.build import run_feature_build, run_feature_build_from_clickhouse


EXCLUDED_COLUMNS = {
    "trade_time",
    "trade_date",
    "symbol",
    "frequency",
    "source",
    "ingested_at",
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


def _ensure_dataset(config: AppConfig, feature_source: str | None = None) -> pd.DataFrame:
    dataset_path = Path(config.dataset_path)
    if feature_source == "clickhouse":
        return run_feature_build_from_clickhouse(config)
    if feature_source == "parquet":
        return run_feature_build(config)
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {dataset_path}. Run features.build first or pass --feature-source."
        )
    return read_parquet(dataset_path)


def train_pipeline(config: AppConfig, feature_source: str | None = None) -> dict:
    df = _ensure_dataset(config, feature_source=feature_source)
    df["trade_date"] = pd.to_datetime(df["trade_date"])

    train_df, valid_df, test_df = _time_split(
        df,
        config.train.train_ratio,
        config.train.valid_ratio,
    )
    feature_cols = _feature_columns(df)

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

    metrics = {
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
    }

    ensure_parent(config.model_path)
    with config.model_path.open("wb") as handle:
        pickle.dump(
            {
                "model": lgbm,
                "features": feature_cols,
                "metrics": metrics,
            },
            handle,
        )
    write_json(metrics, config.metrics_path)
    write_parquet(predictions, config.prediction_path)
    return metrics


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train baseline classifiers.")
    parser.add_argument("--config", default="config.yaml", help="Path to YAML config.")
    parser.add_argument(
        "--feature-source",
        choices=["parquet", "clickhouse"],
        default=None,
        help="Optional feature source. When set, rebuild the dataset before training.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = load_config(args.config)
    metrics = train_pipeline(config, feature_source=args.feature_source)
    print(json.dumps(metrics["test_metrics"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
