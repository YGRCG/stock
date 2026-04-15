# Stock ML Pipeline

Baseline project for downloading A-share multi-frequency market data, storing raw bars and adjust factors in ClickHouse, building tabular features, training a next-day up/down classifier, and generating a simple backtest summary.

## Quick Start

1. Install dependencies:

```bash
pip install -e .[dev]
```

2. Start ClickHouse locally:

```bash
docker compose up -d
```

3. Download a small sample first:

```bash
python -m stock_ml.data.fetch --limit 50 --frequencies d,5,15
```

4. Build features:

```bash
python -m stock_ml.features.build
```

5. Train the baseline model:

```bash
python -m stock_ml.train.run
```

6. Generate a simple backtest summary:

```bash
python -m stock_ml.backtest.run
```

Raw bar caches are written under `data/raw/bars/<frequency>/`, adjust-factor caches under `data/raw/adjust_factors/`, and ClickHouse stores the main research tables. Model outputs are written under `models/` and `reports/`.
