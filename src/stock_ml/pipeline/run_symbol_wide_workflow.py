from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

import pandas as pd

from stock_ml.backtest.run_symbol_wide import run_symbol_wide_backtest
from stock_ml.common.config import AppConfig, load_config
from stock_ml.common.io import read_parquet, write_parquet, write_text
from stock_ml.features.build_symbol_multiperiod import (
    _default_wide_output_path,
    _parse_windows,
    build_symbol_multiperiod_wide_features,
    run_build,
)
from stock_ml.train.run_symbol_wide import (
    _default_feature_importance_path,
    _default_metrics_path,
    _default_model_path,
    _default_prediction_path,
    train_symbol_wide_pipeline,
)


def _default_backtest_report_path(config: AppConfig, dataset_path: Path) -> Path:
    return config.root_path / config.train.reports_dir / f"{dataset_path.stem}_backtest.json"


def _default_markdown_report_path(config: AppConfig, dataset_path: Path) -> Path:
    return config.root_path / config.train.reports_dir / f"{dataset_path.stem}_summary.md"


def _default_html_report_path(config: AppConfig, dataset_path: Path) -> Path:
    return config.root_path / config.train.reports_dir / f"{dataset_path.stem}_summary.html"


def _format_metric_lines(metrics: dict[str, float]) -> list[str]:
    return [f"- `{name}`: {value:.6f}" for name, value in metrics.items()]


def _build_markdown_report(
    symbol: str,
    source: str,
    frequencies: list[str],
    ma_windows: list[int],
    base_frequency: str,
    forecast_horizon: int,
    metrics: dict,
    summary: dict,
    paths: dict[str, str],
) -> str:
    lines = [
        f"# {symbol} Single-Symbol Wide Workflow Report",
        "",
        "## Run Setup",
        f"- `source`: {source}",
        f"- `frequencies`: {', '.join(frequencies)}",
        f"- `ma_windows`: {', '.join(str(window) for window in ma_windows)}",
        f"- `base_frequency`: {base_frequency}",
        f"- `forecast_horizon`: {forecast_horizon}",
        "",
        "## Train Test Metrics",
        f"- `train_rows`: {metrics['train_rows']}",
        f"- `valid_rows`: {metrics['valid_rows']}",
        f"- `test_rows`: {metrics['test_rows']}",
        f"- `feature_count`: {metrics['feature_count']}",
        f"- `threshold`: {metrics['threshold']}",
    ]
    lines.extend(_format_metric_lines(metrics["test_metrics"]))
    lines.extend(
        [
            "",
            "## Backtest Summary",
            f"- `trades`: {summary['trades']}",
            f"- `signal_days`: {summary.get('signal_days', 0)}",
            f"- `avg_daily_return`: {summary['avg_daily_return']:.6f}",
            f"- `cumulative_return`: {summary['cumulative_return']:.6f}",
            f"- `win_rate`: {summary['win_rate']:.6f}",
            f"- `max_drawdown`: {summary['max_drawdown']:.6f}",
            "",
            "## Top Features",
        ]
    )
    for item in metrics.get("top_features", [])[:10]:
        lines.append(
            f"- `{item['feature']}`: importance={item['importance']}, rank={item['abs_importance_rank']}"
        )
    lines.extend(["", "## Outputs"])
    for name, value in paths.items():
        lines.append(f"- `{name}`: {value}")
    lines.append("")
    return "\n".join(lines)


def _build_kv_cards(title: str, rows: list[tuple[str, str]]) -> str:
    items = "\n".join(
        f"<div class='kv'><span>{html.escape(label)}</span><strong>{html.escape(value)}</strong></div>"
        for label, value in rows
    )
    return f"<section class='panel'><h2>{html.escape(title)}</h2><div class='kv-grid'>{items}</div></section>"


def _chart_svg(
    series: pd.Series,
    stroke: str,
    fill: str,
    title: str,
    x_labels: tuple[str, str] | None = None,
    reference_value: float | None = None,
    reference_label: str | None = None,
) -> str:
    clean = series.dropna().reset_index(drop=True)
    if clean.empty:
        return "<div class='chart-empty'>No data</div>"
    width = 760
    height = 260
    padding_left = 52
    padding_right = 18
    padding_top = 18
    padding_bottom = 34
    values = clean.astype(float)
    min_value = float(values.min())
    max_value = float(values.max())
    if reference_value is not None:
        min_value = min(min_value, reference_value)
        max_value = max(max_value, reference_value)
    value_span = max(max_value - min_value, 1e-12)
    plot_width = width - padding_left - padding_right
    plot_height = height - padding_top - padding_bottom
    points = []
    for idx, value in enumerate(values):
        x = padding_left + plot_width * (idx / max(len(values) - 1, 1))
        y = height - padding_bottom - plot_height * ((float(value) - min_value) / value_span)
        points.append(f"{x:.2f},{y:.2f}")
    baseline = height - padding_bottom - plot_height * ((0.0 - min_value) / value_span)
    baseline = max(padding_top, min(height - padding_bottom, baseline))
    area_points = " ".join(
        [f"{padding_left:.2f},{height - padding_bottom:.2f}"]
        + points
        + [f"{width - padding_right:.2f},{height - padding_bottom:.2f}"]
    )
    y_ticks = [min_value, (min_value + max_value) / 2.0, max_value]
    y_tick_lines = []
    for tick in y_ticks:
        y = height - padding_bottom - plot_height * ((tick - min_value) / value_span)
        y_tick_lines.append(
            f'<line x1="{padding_left}" y1="{y:.2f}" x2="{width - padding_right}" y2="{y:.2f}" class="grid" />'
            f'<text x="{padding_left - 8}" y="{y + 4:.2f}" class="axis-label axis-label-left">{tick:.4f}</text>'
        )
    reference_line = ""
    if reference_value is not None:
        ref_y = height - padding_bottom - plot_height * ((reference_value - min_value) / value_span)
        reference_line = (
            f'<line x1="{padding_left}" y1="{ref_y:.2f}" x2="{width - padding_right}" y2="{ref_y:.2f}" class="reference" />'
            f'<text x="{width - padding_right - 4}" y="{ref_y - 6:.2f}" class="axis-label axis-label-right">'
            f'{html.escape(reference_label or f"ref {reference_value:.4f}")}</text>'
        )
    left_label = html.escape(x_labels[0]) if x_labels else "start"
    right_label = html.escape(x_labels[1]) if x_labels else "end"
    return f"""
    <figure class="chart">
      <figcaption>{html.escape(title)}</figcaption>
      <svg viewBox="0 0 {width} {height}" role="img" aria-label="{html.escape(title)}">
        <line x1="{padding_left}" y1="{padding_top}" x2="{padding_left}" y2="{height - padding_bottom}" class="axis-strong" />
        <line x1="{padding_left}" y1="{height - padding_bottom}" x2="{width - padding_right}" y2="{height - padding_bottom}" class="axis-strong" />
        {''.join(y_tick_lines)}
        <line x1="{padding_left}" y1="{baseline:.2f}" x2="{width - padding_right}" y2="{baseline:.2f}" class="axis" />
        {reference_line}
        <polygon points="{area_points}" fill="{fill}" opacity="0.24"></polygon>
        <polyline points="{' '.join(points)}" fill="none" stroke="{stroke}" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"></polyline>
        <text x="{padding_left}" y="{height - 10:.2f}" class="axis-label">{left_label}</text>
        <text x="{width - padding_right}" y="{height - 10:.2f}" class="axis-label axis-label-right">{right_label}</text>
      </svg>
      <div class="chart-meta">
        <span>min: {min_value:.6f}</span>
        <span>max: {max_value:.6f}</span>
        <span>points: {len(values)}</span>
      </div>
    </figure>
    """


def _build_chart_section(predictions: pd.DataFrame, threshold: float) -> str:
    frame = predictions.copy()
    if frame.empty:
        return "<section class='panel full'><h2>Charts</h2><div class='chart-empty'>No predictions available</div></section>"

    frame["trade_date"] = pd.to_datetime(frame["trade_date"])
    frame = frame.sort_values("trade_date").reset_index(drop=True)
    prob_series = frame["prob_up"].astype(float)
    prob_labels = (
        frame["trade_date"].iloc[0].strftime("%Y-%m-%d"),
        frame["trade_date"].iloc[-1].strftime("%Y-%m-%d"),
    )

    selected = frame.loc[frame["prob_up"] >= threshold].dropna(subset=["next_return"]).copy()
    if selected.empty:
        equity = pd.Series([1.0], name="equity")
        equity_labels = prob_labels
    else:
        daily_returns = selected.groupby("trade_date")["next_return"].mean().sort_index()
        equity = (1.0 + daily_returns).cumprod()
        equity_labels = (
            daily_returns.index[0].strftime("%Y-%m-%d"),
            daily_returns.index[-1].strftime("%Y-%m-%d"),
        )

    return f"""
    <section class="panel full">
      <h2>Charts</h2>
      <div class="chart-grid">
        {_chart_svg(
            prob_series,
            "#9a3412",
            "#f9caa7",
            "Prediction Probability",
            x_labels=prob_labels,
            reference_value=threshold,
            reference_label=f"threshold {threshold:.2f}",
        )}
        {_chart_svg(
            equity.reset_index(drop=True),
            "#0f766e",
            "#9fe5df",
            "Signal-Day Equity Curve",
            x_labels=equity_labels,
        )}
      </div>
    </section>
    """


def _build_html_report(
    symbol: str,
    source: str,
    frequencies: list[str],
    ma_windows: list[int],
    base_frequency: str,
    forecast_horizon: int,
    metrics: dict,
    summary: dict,
    paths: dict[str, str],
    chart_section: str,
) -> str:
    top_feature_rows = "\n".join(
        "<tr>"
        f"<td>{html.escape(str(item['feature']))}</td>"
        f"<td>{html.escape(str(item['importance']))}</td>"
        f"<td>{html.escape(str(item['abs_importance_rank']))}</td>"
        "</tr>"
        for item in metrics.get("top_features", [])[:10]
    )
    output_rows = "\n".join(
        f"<tr><td>{html.escape(name)}</td><td><code>{html.escape(value)}</code></td></tr>"
        for name, value in paths.items()
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{html.escape(symbol)} Workflow Report</title>
  <style>
    :root {{
      --bg: #f4efe6;
      --panel: #fffdf8;
      --ink: #1f2933;
      --muted: #6b7280;
      --line: #d6d0c4;
      --accent: #9a3412;
      --accent-soft: #fde6d8;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: Georgia, "Times New Roman", serif;
      color: var(--ink);
      background:
        radial-gradient(circle at top left, #fff6ea 0, transparent 28%),
        linear-gradient(180deg, #f8f3ea 0%, var(--bg) 100%);
    }}
    .page {{
      max-width: 1120px;
      margin: 0 auto;
      padding: 32px 20px 48px;
    }}
    .hero {{
      background: linear-gradient(135deg, #fff8ef, #fce7d6);
      border: 1px solid var(--line);
      border-radius: 24px;
      padding: 28px;
      box-shadow: 0 12px 30px rgba(31, 41, 51, 0.08);
    }}
    h1, h2 {{ margin: 0 0 14px; }}
    h1 {{
      font-size: clamp(2rem, 4vw, 3.6rem);
      line-height: 0.95;
      letter-spacing: -0.03em;
    }}
    .sub {{
      color: var(--muted);
      max-width: 760px;
      font-size: 1.05rem;
    }}
    .grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
      gap: 18px;
      margin-top: 22px;
    }}
    .panel {{
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 20px;
      padding: 20px;
      box-shadow: 0 10px 24px rgba(31, 41, 51, 0.05);
    }}
    .kv-grid {{
      display: grid;
      gap: 10px;
    }}
    .kv {{
      display: flex;
      justify-content: space-between;
      gap: 16px;
      padding: 10px 12px;
      border-radius: 12px;
      background: #fffaf2;
      border: 1px solid #efe5d6;
    }}
    .kv span {{ color: var(--muted); }}
    .full {{
      margin-top: 18px;
    }}
    .chart-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
      gap: 16px;
    }}
    .chart {{
      margin: 0;
      padding: 14px;
      border-radius: 16px;
      background: #fffaf2;
      border: 1px solid #efe5d6;
    }}
    .chart figcaption {{
      margin-bottom: 10px;
      font-weight: 700;
      color: var(--accent);
    }}
    .chart svg {{
      width: 100%;
      height: auto;
      display: block;
      background:
        linear-gradient(180deg, rgba(154, 52, 18, 0.05), rgba(154, 52, 18, 0)),
        #fff;
      border-radius: 12px;
    }}
    .axis {{
      stroke: #d6d0c4;
      stroke-width: 1.5;
      stroke-dasharray: 4 6;
    }}
    .axis-strong {{
      stroke: #c6bca9;
      stroke-width: 1.6;
    }}
    .grid {{
      stroke: #efe5d6;
      stroke-width: 1;
    }}
    .reference {{
      stroke: #9a3412;
      stroke-width: 1.6;
      stroke-dasharray: 8 6;
      opacity: 0.7;
    }}
    .axis-label {{
      fill: #6b7280;
      font-size: 11px;
    }}
    .axis-label-left {{
      text-anchor: end;
    }}
    .axis-label-right {{
      text-anchor: end;
    }}
    .chart-meta {{
      display: flex;
      gap: 12px;
      flex-wrap: wrap;
      margin-top: 10px;
      color: var(--muted);
      font-size: 0.9rem;
    }}
    .chart-empty {{
      padding: 32px 18px;
      border-radius: 14px;
      background: #fffaf2;
      border: 1px dashed #d6d0c4;
      color: var(--muted);
      text-align: center;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 0.95rem;
    }}
    th, td {{
      text-align: left;
      padding: 10px 12px;
      border-bottom: 1px solid #eee4d6;
      vertical-align: top;
    }}
    th {{
      color: var(--accent);
      font-weight: 700;
    }}
    code {{
      font-family: "SFMono-Regular", Consolas, monospace;
      font-size: 0.88em;
      word-break: break-all;
    }}
    .pill {{
      display: inline-block;
      margin: 6px 8px 0 0;
      padding: 6px 10px;
      border-radius: 999px;
      background: var(--accent-soft);
      color: var(--accent);
      font-size: 0.92rem;
    }}
    @media (max-width: 720px) {{
      .page {{ padding: 18px 14px 28px; }}
      .hero, .panel {{ border-radius: 18px; }}
      .kv {{ flex-direction: column; }}
    }}
  </style>
</head>
<body>
  <main class="page">
    <section class="hero">
      <p class="pill">Single-Symbol Workflow</p>
      <h1>{html.escape(symbol)}</h1>
      <p class="sub">Build wide multiperiod features, train a time-series model, run backtest, and summarize the main outputs in one place.</p>
      <div>
        <span class="pill">source: {html.escape(source)}</span>
        <span class="pill">frequencies: {html.escape(", ".join(frequencies))}</span>
        <span class="pill">MA: {html.escape(", ".join(str(window) for window in ma_windows))}</span>
        <span class="pill">base: {html.escape(base_frequency)}</span>
        <span class="pill">horizon: {forecast_horizon}</span>
      </div>
    </section>
    <section class="grid">
      {_build_kv_cards("Train Split", [
          ("train_rows", str(metrics["train_rows"])),
          ("valid_rows", str(metrics["valid_rows"])),
          ("test_rows", str(metrics["test_rows"])),
          ("feature_count", str(metrics["feature_count"])),
          ("threshold", str(metrics["threshold"])),
      ])}
      {_build_kv_cards("Test Metrics", [
          (name, f"{value:.6f}") for name, value in metrics["test_metrics"].items()
      ])}
      {_build_kv_cards("Backtest Summary", [
          ("trades", str(summary["trades"])),
          ("signal_days", str(summary.get("signal_days", 0))),
          ("avg_daily_return", f"{summary['avg_daily_return']:.6f}"),
          ("cumulative_return", f"{summary['cumulative_return']:.6f}"),
          ("win_rate", f"{summary['win_rate']:.6f}"),
          ("max_drawdown", f"{summary['max_drawdown']:.6f}"),
      ])}
    </section>
    <section class="panel full">
      <h2>Top Features</h2>
      <table>
        <thead>
          <tr><th>Feature</th><th>Importance</th><th>Rank</th></tr>
        </thead>
        <tbody>
          {top_feature_rows}
        </tbody>
      </table>
    </section>
    {chart_section}
    <section class="panel full">
      <h2>Outputs</h2>
      <table>
        <thead>
          <tr><th>Name</th><th>Path</th></tr>
        </thead>
        <tbody>
          {output_rows}
        </tbody>
      </table>
    </section>
  </main>
</body>
</html>
"""


def run_symbol_wide_workflow(
    config: AppConfig,
    symbol: str,
    source: str = "forward",
    frequencies: list[str] | None = None,
    ma_windows: list[int] | None = None,
    base_frequency: str = "d",
    forecast_horizon: int = 1,
    start_date: str | None = None,
    end_date: str | None = None,
    dataset_output: str | Path | None = None,
    model_output: str | Path | None = None,
    metrics_output: str | Path | None = None,
    prediction_output: str | Path | None = None,
    feature_importance_output: str | Path | None = None,
    report_output: str | Path | None = None,
    markdown_report_output: str | Path | None = None,
    html_report_output: str | Path | None = None,
    threshold: float | None = None,
) -> dict:
    resolved_frequencies = frequencies if frequencies is not None else config.data.frequencies
    resolved_ma_windows = ma_windows if ma_windows is not None else [5, 10, 20, 60]

    featured = run_build(
        config=config,
        symbol=symbol,
        frequencies=resolved_frequencies,
        source=source,
        ma_windows=resolved_ma_windows,
        start_date=start_date,
        end_date=end_date,
    )
    wide = build_symbol_multiperiod_wide_features(featured, base_frequency=base_frequency)
    dataset_path = Path(dataset_output).resolve() if dataset_output else _default_wide_output_path(config, symbol)
    write_parquet(wide, dataset_path)

    metrics = train_symbol_wide_pipeline(
        config=config,
        dataset_path=dataset_path,
        base_frequency=base_frequency,
        forecast_horizon=forecast_horizon,
        model_output=model_output,
        metrics_output=metrics_output,
        prediction_output=prediction_output,
        feature_importance_output=feature_importance_output,
    )
    summary = run_symbol_wide_backtest(
        config=config,
        dataset_path=dataset_path,
        prediction_path=(
            Path(prediction_output).resolve()
            if prediction_output
            else _default_prediction_path(config, dataset_path)
        ),
        base_frequency=base_frequency,
        forecast_horizon=forecast_horizon,
        report_output=report_output,
        threshold=threshold,
    )

    model_path = str(Path(model_output).resolve() if model_output else _default_model_path(config, dataset_path))
    metrics_path = str(Path(metrics_output).resolve() if metrics_output else _default_metrics_path(config, dataset_path))
    prediction_path = str(Path(prediction_output).resolve() if prediction_output else _default_prediction_path(config, dataset_path))
    feature_importance_path = str(
        Path(feature_importance_output).resolve()
        if feature_importance_output
        else _default_feature_importance_path(config, dataset_path)
    )
    backtest_report_path = str(
        Path(report_output).resolve()
        if report_output
        else _default_backtest_report_path(config, dataset_path)
    )
    markdown_report_path = (
        Path(markdown_report_output).resolve()
        if markdown_report_output
        else _default_markdown_report_path(config, dataset_path)
    )
    html_report_path = (
        Path(html_report_output).resolve()
        if html_report_output
        else _default_html_report_path(config, dataset_path)
    )
    predictions = read_parquet(Path(prediction_path))
    output_paths = {
        "dataset_path": str(dataset_path),
        "model_path": model_path,
        "metrics_path": metrics_path,
        "prediction_path": prediction_path,
        "feature_importance_path": feature_importance_path,
        "backtest_report_path": backtest_report_path,
        "markdown_report_path": str(markdown_report_path),
        "html_report_path": str(html_report_path),
    }
    write_text(
        _build_markdown_report(
            symbol=symbol,
            source=source,
            frequencies=resolved_frequencies,
            ma_windows=resolved_ma_windows,
            base_frequency=base_frequency,
            forecast_horizon=forecast_horizon,
            metrics=metrics,
            summary=summary,
            paths=output_paths,
        ),
        markdown_report_path,
    )
    write_text(
        _build_html_report(
            symbol=symbol,
            source=source,
            frequencies=resolved_frequencies,
            ma_windows=resolved_ma_windows,
            base_frequency=base_frequency,
            forecast_horizon=forecast_horizon,
            metrics=metrics,
            summary=summary,
            paths=output_paths,
            chart_section=_build_chart_section(
                predictions=predictions,
                threshold=threshold if threshold is not None else config.backtest.probability_threshold,
            ),
        ),
        html_report_path,
    )

    return {
        "symbol": symbol,
        "dataset_path": str(dataset_path),
        "model_path": model_path,
        "metrics_path": metrics_path,
        "prediction_path": prediction_path,
        "feature_importance_path": feature_importance_path,
        "backtest_report_path": backtest_report_path,
        "markdown_report_path": str(markdown_report_path),
        "html_report_path": str(html_report_path),
        "train_metrics": metrics["test_metrics"],
        "backtest_summary": summary,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build, train, and backtest a single-symbol wide multiperiod workflow."
    )
    parser.add_argument("--symbol", required=True, help="Baostock symbol, for example sh.600000.")
    parser.add_argument("--config", default="config.yaml", help="Path to YAML config.")
    parser.add_argument(
        "--source",
        choices=["raw", "forward", "backward"],
        default="forward",
        help="Select raw bars, forward-adjusted view, or backward-adjusted view.",
    )
    parser.add_argument("--frequencies", default=None, help="Comma-separated frequencies. Defaults to config.data.frequencies.")
    parser.add_argument("--ma-windows", default="5,10,20,60", help="Comma-separated moving-average windows.")
    parser.add_argument("--base-frequency", default="d", help="Base frequency used for wide alignment and target generation.")
    parser.add_argument("--forecast-horizon", type=int, default=1, help="Prediction horizon in base-frequency bars.")
    parser.add_argument("--start-date", default=None, help="Optional start date in YYYY-MM-DD.")
    parser.add_argument("--end-date", default=None, help="Optional end date in YYYY-MM-DD.")
    parser.add_argument("--dataset-output", default=None, help="Optional wide dataset output path.")
    parser.add_argument("--model-output", default=None, help="Optional model output path.")
    parser.add_argument("--metrics-output", default=None, help="Optional metrics JSON output path.")
    parser.add_argument("--prediction-output", default=None, help="Optional predictions parquet output path.")
    parser.add_argument("--feature-importance-output", default=None, help="Optional feature importance parquet output path.")
    parser.add_argument("--report-output", default=None, help="Optional backtest report output path.")
    parser.add_argument("--markdown-report-output", default=None, help="Optional markdown summary report output path.")
    parser.add_argument("--html-report-output", default=None, help="Optional HTML summary report output path.")
    parser.add_argument("--threshold", type=float, default=None, help="Optional probability threshold override for backtest.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = load_config(args.config)
    result = run_symbol_wide_workflow(
        config=config,
        symbol=args.symbol,
        source=args.source,
        frequencies=(
            [item.strip() for item in args.frequencies.split(",") if item.strip()]
            if args.frequencies
            else None
        ),
        ma_windows=_parse_windows(args.ma_windows),
        base_frequency=args.base_frequency,
        forecast_horizon=args.forecast_horizon,
        start_date=args.start_date,
        end_date=args.end_date,
        dataset_output=args.dataset_output,
        model_output=args.model_output,
        metrics_output=args.metrics_output,
        prediction_output=args.prediction_output,
        feature_importance_output=args.feature_importance_output,
        report_output=args.report_output,
        markdown_report_output=args.markdown_report_output,
        html_report_output=args.html_report_output,
        threshold=args.threshold,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
