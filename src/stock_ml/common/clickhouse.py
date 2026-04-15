from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from stock_ml.common.config import AppConfig


@dataclass(slots=True)
class ClickHouseLoadResult:
    symbols_rows: int = 0
    bars_rows: int = 0
    adjust_factor_rows: int = 0


def load_clickhouse_client():
    try:
        import clickhouse_connect
    except ImportError as exc:
        raise RuntimeError(
            "clickhouse-connect is not installed. Run `pip install -e .[dev]` first."
        ) from exc
    return clickhouse_connect


def create_client(config: AppConfig):
    clickhouse_connect = load_clickhouse_client()
    return clickhouse_connect.get_client(
        host=config.database.host,
        port=config.database.port,
        username=config.database.username,
        password=config.database.password,
        database=config.database.database,
        secure=config.database.secure,
    )


def ensure_database(client, config: AppConfig) -> None:
    client.command(f"CREATE DATABASE IF NOT EXISTS {config.database.database}")


def ensure_schema(client, config: AppConfig) -> None:
    ensure_database(client, config)
    client.command(
        f"""
        CREATE TABLE IF NOT EXISTS {config.database.database}.{config.database.symbols_table} (
            symbol String,
            code_name String,
            trade_status Nullable(Int8),
            market String,
            source String,
            ingested_at DateTime64(3)
        )
        ENGINE = ReplacingMergeTree(ingested_at)
        ORDER BY (symbol)
        """
    )
    client.command(
        f"""
        CREATE TABLE IF NOT EXISTS {config.database.database}.{config.database.bars_table} (
            symbol String,
            trade_time DateTime,
            trade_date Date,
            frequency LowCardinality(String),
            open Nullable(Float64),
            high Nullable(Float64),
            low Nullable(Float64),
            close Nullable(Float64),
            pre_close Nullable(Float64),
            volume Nullable(Float64),
            amount Nullable(Float64),
            turn Nullable(Float64),
            trade_status Nullable(Int8),
            pct_chg Nullable(Float64),
            is_st Nullable(Int8),
            source String,
            ingested_at DateTime64(3)
        )
        ENGINE = ReplacingMergeTree(ingested_at)
        PARTITION BY toYYYYMM(trade_time)
        ORDER BY (frequency, symbol, trade_time)
        """
    )
    client.command(
        f"""
        CREATE TABLE IF NOT EXISTS {config.database.database}.{config.database.adjust_factors_table} (
            symbol String,
            trade_date Date,
            fore_adjust_factor Nullable(Float64),
            back_adjust_factor Nullable(Float64),
            adjust_factor Nullable(Float64),
            source String,
            ingested_at DateTime64(3)
        )
        ENGINE = ReplacingMergeTree(ingested_at)
        PARTITION BY toYYYYMM(trade_date)
        ORDER BY (symbol, trade_date)
        """
    )
    if config.database.create_views:
        client.command(
            f"""
            CREATE VIEW IF NOT EXISTS {config.database.database}.bars_forward_adjusted AS
            SELECT
                b.symbol,
                b.trade_time,
                b.trade_date,
                b.frequency,
                b.open * af.fore_adjust_factor AS open,
                b.high * af.fore_adjust_factor AS high,
                b.low * af.fore_adjust_factor AS low,
                b.close * af.fore_adjust_factor AS close,
                b.pre_close * af.fore_adjust_factor AS pre_close,
                b.volume,
                b.amount,
                b.turn,
                b.trade_status,
                b.pct_chg,
                b.is_st
            FROM {config.database.database}.{config.database.bars_table} AS b
            LEFT JOIN {config.database.database}.{config.database.adjust_factors_table} AS af
                ON b.symbol = af.symbol AND b.trade_date = af.trade_date
            """
        )
        client.command(
            f"""
            CREATE VIEW IF NOT EXISTS {config.database.database}.bars_backward_adjusted AS
            SELECT
                b.symbol,
                b.trade_time,
                b.trade_date,
                b.frequency,
                b.open * af.back_adjust_factor AS open,
                b.high * af.back_adjust_factor AS high,
                b.low * af.back_adjust_factor AS low,
                b.close * af.back_adjust_factor AS close,
                b.pre_close * af.back_adjust_factor AS pre_close,
                b.volume,
                b.amount,
                b.turn,
                b.trade_status,
                b.pct_chg,
                b.is_st
            FROM {config.database.database}.{config.database.bars_table} AS b
            LEFT JOIN {config.database.database}.{config.database.adjust_factors_table} AS af
                ON b.symbol = af.symbol AND b.trade_date = af.trade_date
            """
        )


def _delete_existing_bars(client, config: AppConfig, symbol: str, frequency: str, min_time: str, max_time: str) -> None:
    client.command(
        f"""
        ALTER TABLE {config.database.database}.{config.database.bars_table}
        DELETE WHERE symbol = %(symbol)s
          AND frequency = %(frequency)s
          AND trade_time >= toDateTime(%(min_time)s)
          AND trade_time <= toDateTime(%(max_time)s)
        """,
        parameters={
            "symbol": symbol,
            "frequency": frequency,
            "min_time": min_time,
            "max_time": max_time,
        },
    )


def _delete_existing_adjust_factors(client, config: AppConfig, symbol: str, min_date: str, max_date: str) -> None:
    client.command(
        f"""
        ALTER TABLE {config.database.database}.{config.database.adjust_factors_table}
        DELETE WHERE symbol = %(symbol)s
          AND trade_date >= toDate(%(min_date)s)
          AND trade_date <= toDate(%(max_date)s)
        """,
        parameters={
            "symbol": symbol,
            "min_date": min_date,
            "max_date": max_date,
        },
    )


def insert_symbols(client, config: AppConfig, symbols: pd.DataFrame) -> int:
    if symbols.empty:
        return 0
    frame = symbols.copy()
    frame = frame[["symbol", "code_name", "trade_status", "market", "source", "ingested_at"]]
    client.insert_df(
        f"{config.database.database}.{config.database.symbols_table}",
        frame,
    )
    return len(frame)


def insert_bars(client, config: AppConfig, bars: pd.DataFrame) -> int:
    if bars.empty:
        return 0
    frame = bars.copy()
    symbol = str(frame["symbol"].iloc[0])
    frequency = str(frame["frequency"].iloc[0])
    _delete_existing_bars(
        client,
        config,
        symbol=symbol,
        frequency=frequency,
        min_time=frame["trade_time"].min().strftime("%Y-%m-%d %H:%M:%S"),
        max_time=frame["trade_time"].max().strftime("%Y-%m-%d %H:%M:%S"),
    )
    client.insert_df(
        f"{config.database.database}.{config.database.bars_table}",
        frame,
    )
    return len(frame)


def insert_adjust_factors(client, config: AppConfig, factors: pd.DataFrame) -> int:
    if factors.empty:
        return 0
    frame = factors.copy()
    symbol = str(frame["symbol"].iloc[0])
    _delete_existing_adjust_factors(
        client,
        config,
        symbol=symbol,
        min_date=frame["trade_date"].min().strftime("%Y-%m-%d"),
        max_date=frame["trade_date"].max().strftime("%Y-%m-%d"),
    )
    client.insert_df(
        f"{config.database.database}.{config.database.adjust_factors_table}",
        frame,
    )
    return len(frame)
