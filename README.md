# Stock ML Pipeline

Baseline project for downloading A-share multi-frequency market data, storing raw bars and adjust factors in ClickHouse, building tabular features, training a next-day up/down classifier, and generating a simple backtest summary.

## Single-Symbol Wide Workflow

If you want to run the newer single-symbol multi-frequency wide-table workflow, see:

- [docs/symbol-wide-workflow-guide.md](docs/symbol-wide-workflow-guide.md)

That guide covers:

- generating one symbol's multi-frequency source data
- building the wide feature table
- training the single-symbol time-series model
- running backtest
- exporting Markdown and HTML reports
- using the one-command end-to-end workflow

Quick example:

```bash
uv run python -m stock_ml.pipeline.run_symbol_wide_workflow \
  --symbol sh.600000 \
  --source forward \
  --html-report-output reports/sh_600000_summary.html
```

## Quick Start

1. Install dependencies:

```bash
uv sync --extra dev
```

2. Start ClickHouse locally:

```bash
mkdir -p /data/stock/clickhouse /data/stock/clickhouse-logs
docker-compose up -d
```

The ClickHouse container uses Linux host-mounted directories under `/data/stock/` so data and logs survive container recreation.
The local setup uses the ClickHouse credentials defined in `docker-compose.yml` and `config.yaml`, so keep those two files aligned when changing users or passwords.

If `docker-compose up -d` fails with `permission denied while trying to connect to the docker API at unix:///var/run/docker.sock`, fix the local Docker daemon access first. On a standard Linux setup, the current user should be in the `docker` group and `/var/run/docker.sock` should typically be owned by `root:docker`.

Typical recovery steps:

```bash
sudo usermod -aG docker "$USER"
sudo systemctl restart docker
newgrp docker
```

Then verify:

```bash
id
ls -l /var/run/docker.sock
docker-compose up -d
```

3. Download a small sample first:

```bash
uv run python -m stock_ml.data.fetch --limit 50 --frequencies d,5,15
```

This command writes sample bar caches under `data/raw/bars/`, and also loads the same rows into ClickHouse.

To fetch all configured frequencies for a single stock:

```bash
uv run python -m stock_ml.data.fetch_symbol sh.600000
```

You can also limit frequencies explicitly:

```bash
uv run python -m stock_ml.data.fetch_symbol sh.600000 --frequencies d,5,15,30,60
```

To fetch all major frequencies and print the per-frequency ClickHouse summary right away:

```bash
uv run python -m stock_ml.data.fetch_symbol sh.600000 --frequencies 5,15,30,60,d,w,m --summary
```

4. Build features:

```bash
uv run python -m stock_ml.features.build
```

If you want to skip local raw daily parquet files and read directly from ClickHouse instead:

```bash
uv run python -m stock_ml.features.build --source clickhouse
```

5. Train the baseline model:

```bash
uv run python -m stock_ml.train.run
```

If you want training to rebuild the dataset directly from ClickHouse first:

```bash
uv run python -m stock_ml.train.run --feature-source clickhouse
```

6. Generate a simple backtest summary:

```bash
uv run python -m stock_ml.backtest.run
```

If you want backtest to retrain from ClickHouse first and then generate the summary:

```bash
uv run python -m stock_ml.backtest.run --train-feature-source clickhouse
```

To query one symbol directly from ClickHouse:

```bash
uv run python -m stock_ml.query.symbol_bars --symbol sh.600000 --frequency d --source raw --limit 20
```

Raw bar caches are written under `data/raw/bars/<frequency>/`, adjust-factor caches under `data/raw/adjust_factors/`, and ClickHouse stores the main research tables. Model outputs are written under `models/` and `reports/`.

`uv` will create and manage the local virtual environment automatically. The default environment is `.venv/` under the repository root.

## Current Baseline Flow

The currently verified local flow is:

1. `uv sync --extra dev`
2. `docker-compose up -d`
3. `uv run python -m stock_ml.data.fetch --limit 50 --frequencies d,5,15`
4. `uv run python -m stock_ml.features.build --source clickhouse`
5. `uv run python -m stock_ml.train.run`
6. `uv run python -m stock_ml.backtest.run`

Or, if you want training to rebuild features from ClickHouse in one step:

5. `uv run python -m stock_ml.train.run --feature-source clickhouse`
6. `uv run python -m stock_ml.backtest.run`

Or, if you want one command from ClickHouse-backed training through backtest:

5. `uv run python -m stock_ml.backtest.run --train-feature-source clickhouse`

Notes:

- `docker-compose.yml` and `config.yaml` must keep the same ClickHouse username and password
- the local ClickHouse container currently uses `stock_ml / stock_ml_pass`
- `features.build` now supports `--source clickhouse` for direct reads from `bars_raw`
- `train.run` excludes non-numeric fields from model features
- `backtest.run --train-feature-source clickhouse` will rebuild features, retrain, and then generate the summary
- `backtest.run` drops rows with missing `next_return` before computing cumulative returns
