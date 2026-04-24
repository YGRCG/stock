from __future__ import annotations

import argparse

from stock_ml.common.clickhouse import create_client
from stock_ml.common.config import load_config


def _table_name(database: str, source: str) -> str:
    if source == "raw":
        return f"{database}.bars_raw"
    if source == "forward":
        return f"{database}.bars_forward_adjusted"
    if source == "backward":
        return f"{database}.bars_backward_adjusted"
    raise ValueError(f"Unsupported source: {source}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Query one symbol's bar data from ClickHouse.")
    parser.add_argument("--symbol", required=True, help="Baostock symbol, for example sh.600000.")
    parser.add_argument("--frequency", required=True, help="Frequency such as d, w, m, 5, 15, 30, 60.")
    parser.add_argument(
        "--source",
        choices=["raw", "forward", "backward"],
        default="raw",
        help="Select raw bars, forward-adjusted view, or backward-adjusted view.",
    )
    parser.add_argument("--start-date", default=None, help="Optional start date in YYYY-MM-DD.")
    parser.add_argument("--end-date", default=None, help="Optional end date in YYYY-MM-DD.")
    parser.add_argument("--limit", type=int, default=20, help="Number of rows to return.")
    parser.add_argument(
        "--order",
        choices=["asc", "desc"],
        default="desc",
        help="Sort order by trade_time.",
    )
    parser.add_argument("--config", default="config.yaml", help="Path to YAML config.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = load_config(args.config)
    client = create_client(config)
    try:
        table = _table_name(config.database.database, args.source)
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
        parameters: dict[str, str | int] = {
            "symbol": args.symbol,
            "frequency": args.frequency,
            "limit": args.limit,
        }
        if args.start_date:
            sql += " AND trade_date >= toDate(%(start_date)s)"
            parameters["start_date"] = args.start_date
        if args.end_date:
            sql += " AND trade_date <= toDate(%(end_date)s)"
            parameters["end_date"] = args.end_date
        sql += f" ORDER BY trade_time {args.order.upper()} LIMIT %(limit)s"

        frame = client.query_df(sql, parameters=parameters)
    finally:
        client.close()

    if frame.empty:
        print("No rows found.")
        return

    print(frame.to_string(index=False))


if __name__ == "__main__":
    main()
