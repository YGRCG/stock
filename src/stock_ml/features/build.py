from __future__ import annotations

"""构建日线机器学习特征。

特征数量说明：
- 这里只统计派生特征列，不包含 `open`、`close` 等原始行情列，
  也不包含目标列 `next_return` 和 `label`。
- 特征总数 = 11 + 5 * len(config.features.windows)。
- 在默认配置 `windows=[3, 5, 10, 20]` 下，本模块会构建 31 个特征。
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from stock_ml.common.clickhouse import create_client, query_bars
from stock_ml.common.config import AppConfig, load_config
from stock_ml.common.io import write_parquet


BASE_COLUMNS = [
    "trade_date",
    "symbol",
    "open",
    "high",
    "low",
    "close",
    "pre_close",
    "volume",
    "amount",
    "turn",
]


def _load_daily_frames(raw_daily_path: Path) -> pd.DataFrame:
    files = sorted(raw_daily_path.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(
            f"No raw daily files found under {raw_daily_path}. Run fetch first."
        )
    frames = [pd.read_parquet(path) for path in files]
    daily = pd.concat(frames, ignore_index=True)
    daily["trade_date"] = pd.to_datetime(daily["trade_date"])
    return daily.sort_values(["symbol", "trade_date"]).reset_index(drop=True)


def _safe_divide(left: pd.Series, right: pd.Series) -> pd.Series:
    values = left / right.replace(0, np.nan)
    return values.replace([np.inf, -np.inf], np.nan)


def build_features_from_daily(daily: pd.DataFrame, config: AppConfig) -> pd.DataFrame:
    if daily.empty:
        raise ValueError("Daily dataframe is empty.")

    frames: list[pd.DataFrame] = []
    windows = config.features.windows

    for symbol, group in daily.groupby("symbol", sort=True):
        group = group.copy().sort_values("trade_date")
        group["return_1d"] = group["close"].pct_change()
        group["gap_return"] = _safe_divide(group["open"] - group["pre_close"], group["pre_close"])
        group["intraday_return"] = _safe_divide(group["close"] - group["open"], group["open"])
        group["high_low_spread"] = _safe_divide(group["high"] - group["low"], group["low"])

        for window in windows:
            rolling_close = group["close"].rolling(window)
            rolling_volume = group["volume"].rolling(window)
            group[f"return_{window}d"] = group["close"].pct_change(window)
            group[f"volatility_{window}d"] = group["return_1d"].rolling(window).std()
            group[f"ma_ratio_{window}d"] = _safe_divide(
                group["close"], rolling_close.mean()
            ) - 1.0
            group[f"volume_ratio_{window}d"] = _safe_divide(
                group["volume"], rolling_volume.mean()
            )
            group[f"turn_mean_{window}d"] = group["turn"].rolling(window).mean()

        ema_fast = group["close"].ewm(span=12, adjust=False).mean()
        ema_slow = group["close"].ewm(span=26, adjust=False).mean()
        macd = ema_fast - ema_slow
        signal = macd.ewm(span=9, adjust=False).mean()
        group["macd"] = macd
        group["macd_signal"] = signal
        group["macd_hist"] = macd - signal

        delta = group["close"].diff()
        gain = delta.clip(lower=0).rolling(14).mean()
        loss = (-delta.clip(upper=0)).rolling(14).mean()
        rs = _safe_divide(gain, loss)
        group["rsi_14"] = 100 - (100 / (1 + rs))

        low_min = group["low"].rolling(9).min()
        high_max = group["high"].rolling(9).max()
        group["kdj_k"] = 100 * _safe_divide(group["close"] - low_min, high_max - low_min)
        group["kdj_d"] = group["kdj_k"].rolling(3).mean()
        group["kdj_j"] = 3 * group["kdj_k"] - 2 * group["kdj_d"]

        next_return = group["close"].shift(-1) / group["close"] - 1.0
        group["next_return"] = next_return
        group["label"] = (next_return > 0).astype("Int64")
        frames.append(group)

    featured = pd.concat(frames, ignore_index=True)
    featured = featured.dropna(subset=["label"])
    featured = featured.loc[
        featured.groupby("symbol").cumcount() >= config.features.min_history
    ].copy()
    featured = featured.sort_values(["trade_date", "symbol"]).reset_index(drop=True)
    return featured


def run_feature_build(config: AppConfig) -> pd.DataFrame:
    daily = _load_daily_frames(config.raw_daily_path)
    featured = build_features_from_daily(daily, config)
    write_parquet(featured, config.feature_path)
    write_parquet(featured, config.dataset_path)
    return featured


def run_feature_build_from_clickhouse(config: AppConfig) -> pd.DataFrame:
    client = create_client(config)
    try:
        daily = query_bars(
            client,
            config,
            frequency="d",
            start_date=config.data.start_date,
            end_date=config.data.end_date,
        )
    finally:
        client.close()
    if daily.empty:
        raise FileNotFoundError("No daily rows found in ClickHouse for the configured date range.")
    featured = build_features_from_daily(daily, config)
    write_parquet(featured, config.feature_path)
    write_parquet(featured, config.dataset_path)
    return featured


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build ML features from daily data.")
    parser.add_argument("--config", default="config.yaml", help="Path to YAML config.")
    parser.add_argument(
        "--source",
        choices=["parquet", "clickhouse"],
        default="parquet",
        help="Feature input source. Use clickhouse to read daily bars directly from ClickHouse.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = load_config(args.config)
    if args.source == "clickhouse":
        featured = run_feature_build_from_clickhouse(config)
    else:
        featured = run_feature_build(config)
    print(f"Built features for {featured['symbol'].nunique()} symbols.")


if __name__ == "__main__":
    main()
