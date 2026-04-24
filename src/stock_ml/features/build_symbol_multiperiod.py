from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from stock_ml.common.clickhouse import create_client
from stock_ml.common.config import AppConfig, load_config
from stock_ml.common.io import write_parquet


def _table_name(database: str, source: str) -> str:
    if source == "raw":
        return f"{database}.bars_raw"
    if source == "forward":
        return f"{database}.bars_forward_adjusted"
    if source == "backward":
        return f"{database}.bars_backward_adjusted"
    raise ValueError(f"Unsupported source: {source}")


def _safe_divide(left: pd.Series, right: pd.Series) -> pd.Series:
    values = left / right.replace(0, np.nan)
    return values.replace([np.inf, -np.inf], np.nan)


def _parse_windows(raw: str) -> list[int]:
    values = [int(item.strip()) for item in raw.split(",") if item.strip()]
    if not values:
        raise ValueError("Expected at least one window value.")
    return values


def query_symbol_bars(
    client,
    config: AppConfig,
    symbol: str,
    frequency: str,
    source: str,
    start_date: str | None = None,
    end_date: str | None = None,
) -> pd.DataFrame:
    table = _table_name(config.database.database, source)
    sql = f"""
        SELECT
            symbol,
            trade_time,
            trade_date,
            frequency,
            open,
            high,
            low,
            close,
            pre_close,
            volume,
            amount,
            turn,
            trade_status,
            pct_chg,
            is_st
        FROM {table}
        WHERE symbol = %(symbol)s
          AND frequency = %(frequency)s
    """
    parameters: dict[str, str] = {
        "symbol": symbol,
        "frequency": frequency,
    }
    if start_date:
        sql += " AND trade_date >= toDate(%(start_date)s)"
        parameters["start_date"] = start_date
    if end_date:
        sql += " AND trade_date <= toDate(%(end_date)s)"
        parameters["end_date"] = end_date
    sql += " ORDER BY trade_time"

    frame = client.query_df(sql, parameters=parameters)
    if frame.empty:
        return frame
    frame["trade_time"] = pd.to_datetime(frame["trade_time"])
    frame["trade_date"] = pd.to_datetime(frame["trade_date"])
    return frame


def build_symbol_multiperiod_features(
    bars: pd.DataFrame,
    ma_windows: list[int],
    kdj_window: int = 9,
    kdj_signal_window: int = 3,
    boll_window: int = 20,
    boll_std: float = 2.0,
) -> pd.DataFrame:
    if bars.empty:
        raise ValueError("Bars dataframe is empty.")

    required_columns = {
        "symbol",
        "frequency",
        "trade_time",
        "trade_date",
        "open",
        "high",
        "low",
        "close",
        "pre_close",
        "volume",
        "amount",
        "turn",
    }
    missing = required_columns.difference(bars.columns)
    if missing:
        raise ValueError(f"Bars dataframe is missing columns: {sorted(missing)}")

    frames: list[pd.DataFrame] = []
    for frequency, group in bars.groupby("frequency", sort=False):
        group = group.copy().sort_values("trade_time").reset_index(drop=True)
        group["price_return_1"] = group["close"].pct_change()

        for window in ma_windows:
            rolling_close = group["close"].rolling(window)
            group[f"ma_{window}"] = rolling_close.mean()
            group[f"ma_gap_{window}"] = _safe_divide(group["close"], group[f"ma_{window}"]) - 1.0

        ema_fast = group["close"].ewm(span=12, adjust=False).mean()
        ema_slow = group["close"].ewm(span=26, adjust=False).mean()
        macd_dif = ema_fast - ema_slow
        macd_dea = macd_dif.ewm(span=9, adjust=False).mean()
        group["macd_dif"] = macd_dif
        group["macd_dea"] = macd_dea
        group["macd_hist"] = macd_dif - macd_dea

        low_min = group["low"].rolling(kdj_window).min()
        high_max = group["high"].rolling(kdj_window).max()
        rsv = 100 * _safe_divide(group["close"] - low_min, high_max - low_min)
        group["kdj_k"] = rsv.ewm(alpha=1 / kdj_signal_window, adjust=False).mean()
        group["kdj_d"] = group["kdj_k"].ewm(alpha=1 / kdj_signal_window, adjust=False).mean()
        group["kdj_j"] = 3 * group["kdj_k"] - 2 * group["kdj_d"]

        boll_mid = group["close"].rolling(boll_window).mean()
        boll_std_series = group["close"].rolling(boll_window).std()
        group["boll_mid"] = boll_mid
        group["boll_upper"] = boll_mid + boll_std * boll_std_series
        group["boll_lower"] = boll_mid - boll_std * boll_std_series
        group["boll_width"] = _safe_divide(
            group["boll_upper"] - group["boll_lower"],
            group["boll_mid"],
        )

        group["frequency"] = frequency
        frames.append(group)

    featured = pd.concat(frames, ignore_index=True)
    featured = featured.sort_values(["trade_time", "frequency"]).reset_index(drop=True)
    return featured


def _feature_columns(frame: pd.DataFrame) -> list[str]:
    excluded = {
        "symbol",
        "frequency",
        "trade_time",
        "trade_date",
        "open",
        "high",
        "low",
        "close",
        "pre_close",
        "volume",
        "amount",
        "turn",
        "trade_status",
        "pct_chg",
        "is_st",
    }
    return [column for column in frame.columns if column not in excluded]


def build_symbol_multiperiod_wide_features(featured: pd.DataFrame, base_frequency: str = "d") -> pd.DataFrame:
    if featured.empty:
        raise ValueError("Featured dataframe is empty.")

    base = featured.loc[featured["frequency"] == base_frequency].copy()
    if base.empty:
        raise ValueError(f"Base frequency {base_frequency!r} is missing from featured dataframe.")

    base = base.sort_values("trade_date").reset_index(drop=True)
    base = base.rename(
        columns={
            "trade_time": f"{base_frequency}_trade_time",
            "open": f"{base_frequency}_open",
            "high": f"{base_frequency}_high",
            "low": f"{base_frequency}_low",
            "close": f"{base_frequency}_close",
            "pre_close": f"{base_frequency}_pre_close",
            "volume": f"{base_frequency}_volume",
            "amount": f"{base_frequency}_amount",
            "turn": f"{base_frequency}_turn",
            "pct_chg": f"{base_frequency}_pct_chg",
        }
    )

    for frequency in sorted(featured["frequency"].dropna().unique()):
        if frequency == base_frequency:
            continue

        current = featured.loc[featured["frequency"] == frequency].copy()
        if current.empty:
            continue

        current = current.sort_values(["trade_date", "trade_time"]).reset_index(drop=True)
        current = current.groupby("trade_date", as_index=False).last()

        rename_map = {
            "trade_time": f"{frequency}_trade_time",
            "open": f"{frequency}_open",
            "high": f"{frequency}_high",
            "low": f"{frequency}_low",
            "close": f"{frequency}_close",
            "pre_close": f"{frequency}_pre_close",
            "volume": f"{frequency}_volume",
            "amount": f"{frequency}_amount",
            "turn": f"{frequency}_turn",
            "pct_chg": f"{frequency}_pct_chg",
        }
        for column in _feature_columns(current):
            rename_map[column] = f"{frequency}_{column}"

        current = current.drop(columns=["symbol", "frequency", "trade_status", "is_st"], errors="ignore")
        current = current.rename(columns=rename_map)
        current = current.sort_values("trade_date").reset_index(drop=True)

        base = pd.merge_asof(
            base,
            current,
            on="trade_date",
            direction="backward",
        )

    return base.sort_values("trade_date").reset_index(drop=True)


def _default_output_path(config: AppConfig, symbol: str) -> Path:
    safe_symbol = symbol.replace(".", "_")
    return config.processed_path / f"{safe_symbol}_multiperiod_features.parquet"


def _default_wide_output_path(config: AppConfig, symbol: str) -> Path:
    safe_symbol = symbol.replace(".", "_")
    return config.processed_path / f"{safe_symbol}_multiperiod_features_wide.parquet"


def run_build(
    config: AppConfig,
    symbol: str,
    frequencies: list[str],
    source: str,
    ma_windows: list[int],
    start_date: str | None = None,
    end_date: str | None = None,
) -> pd.DataFrame:
    client = create_client(config)
    try:
        frames = []
        for frequency in frequencies:
            frame = query_symbol_bars(
                client=client,
                config=config,
                symbol=symbol,
                frequency=frequency,
                source=source,
                start_date=start_date,
                end_date=end_date,
            )
            if not frame.empty:
                frames.append(frame)
    finally:
        client.close()

    if not frames:
        raise FileNotFoundError(
            f"No bars found for symbol={symbol}, frequencies={frequencies}, source={source}."
        )

    bars = pd.concat(frames, ignore_index=True)
    return build_symbol_multiperiod_features(bars=bars, ma_windows=ma_windows)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build one symbol's multiperiod features with MA, MACD, KDJ, and Bollinger Bands."
    )
    parser.add_argument("--symbol", required=True, help="Baostock symbol, for example sh.600000.")
    parser.add_argument("--config", default="config.yaml", help="Path to YAML config.")
    parser.add_argument(
        "--source",
        choices=["raw", "forward", "backward"],
        default="forward",
        help="Select raw bars, forward-adjusted view, or backward-adjusted view.",
    )
    parser.add_argument(
        "--frequencies",
        default=None,
        help="Comma-separated frequencies. Defaults to config.data.frequencies.",
    )
    parser.add_argument(
        "--ma-windows",
        default="5,10,20,60",
        help="Comma-separated moving-average windows, for example 5,10,20,60.",
    )
    parser.add_argument(
        "--layout",
        choices=["long", "wide"],
        default="long",
        help="Output long table by frequency or wide table aligned to the base frequency.",
    )
    parser.add_argument(
        "--base-frequency",
        default="d",
        help="Base frequency used for wide layout alignment. Default is d.",
    )
    parser.add_argument("--start-date", default=None, help="Optional start date in YYYY-MM-DD.")
    parser.add_argument("--end-date", default=None, help="Optional end date in YYYY-MM-DD.")
    parser.add_argument("--output", default=None, help="Optional parquet output path.")
    parser.add_argument("--summary", action="store_true", help="Print rows per frequency summary.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = load_config(args.config)
    frequencies = (
        [item.strip() for item in args.frequencies.split(",") if item.strip()]
        if args.frequencies
        else config.data.frequencies
    )
    ma_windows = _parse_windows(args.ma_windows)

    featured = run_build(
        config=config,
        symbol=args.symbol,
        frequencies=frequencies,
        source=args.source,
        ma_windows=ma_windows,
        start_date=args.start_date,
        end_date=args.end_date,
    )

    output = (
        build_symbol_multiperiod_wide_features(featured, base_frequency=args.base_frequency)
        if args.layout == "wide"
        else featured
    )
    output_path = Path(args.output).resolve() if args.output else (
        _default_wide_output_path(config, args.symbol)
        if args.layout == "wide"
        else _default_output_path(config, args.symbol)
    )
    write_parquet(output, output_path)

    print(f"Built multiperiod {args.layout} features for {args.symbol}: {len(output)} rows.")
    print(f"Saved to {output_path}")
    if args.summary:
        if args.layout == "wide":
            print(output.notna().sum().sort_index().to_string())
        else:
            summary = output.groupby("frequency").size().sort_index()
            print(summary.to_string())


if __name__ == "__main__":
    main()
