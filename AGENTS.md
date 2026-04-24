# Repository Guidelines

## Project Structure & Module Organization
The repository contains a Python pipeline for A-share data ingestion, feature building, training, and backtesting. Keep the top level minimal and place new code by responsibility.

Recommended layout:

- `src/` for production code
- `tests/` for automated tests
- `docs/` for design notes and operational runbooks
- `assets/` for static files such as sample data, images, or reference materials
- `data/` only for local caches or debug artifacts, not the primary ClickHouse store

Prefer small, focused modules. Mirror `src/` paths inside `tests/` where practical, for example `src/pricing/feed.py` with `tests/pricing/test_feed.py`.

## Build, Test, and Development Commands
The project uses Python with `uv` for environment and dependency management, plus Docker Compose for local ClickHouse.

Common commands:

- `uv sync --extra dev` to create or update the local virtual environment with dev dependencies
- `mkdir -p /data/stock/clickhouse /data/stock/clickhouse-logs` to create Linux host directories for persistent ClickHouse storage
- `docker-compose up -d` to start the local ClickHouse service
- `uv run python -m stock_ml.data.fetch --limit 50 --frequencies d,5,15` to fetch a small sample into local parquet caches and ClickHouse
- `uv run python -m stock_ml.data.fetch_symbol sh.600000 --frequencies 5,15,30,60,d,w,m --summary` to fetch all major frequencies for one stock and print a ClickHouse summary
- `uv run python -m stock_ml.features.build --source clickhouse` to build daily features directly from ClickHouse
- `uv run python -m stock_ml.features.build_symbol_multiperiod --symbol sh.600000 --source forward --layout wide --summary` to build one stock's all-frequency wide feature table aligned to daily bars with MA, MACD, KDJ, and Bollinger Bands
- `uv run python -m stock_ml.train.run_symbol_wide --dataset-path data/processed/sh_600000_multiperiod_features_wide.parquet` to train a single-symbol time-series model from the wide multiperiod feature table
- `uv run python -m stock_ml.train.run_symbol_wide --dataset-path data/processed/sh_600000_multiperiod_features_wide.parquet --feature-importance-output reports/sh_600000_feature_importance.parquet` to train a single-symbol time-series model and export feature importance
- `uv run python -m stock_ml.backtest.run_symbol_wide --dataset-path data/processed/sh_600000_multiperiod_features_wide.parquet` to retrain and backtest a single-symbol time-series model from the wide multiperiod feature table
- `uv run python -m stock_ml.pipeline.run_symbol_wide_workflow --symbol sh.600000 --source forward` to build wide multiperiod features from ClickHouse, train the single-symbol model, and run backtest in one command
- `uv run python -m stock_ml.pipeline.run_symbol_wide_workflow --symbol sh.600000 --source forward --markdown-report-output reports/sh_600000_summary.md` to run the full single-symbol workflow and export a Markdown summary report
- `uv run python -m stock_ml.pipeline.run_symbol_wide_workflow --symbol sh.600000 --source forward --html-report-output reports/sh_600000_summary.html` to run the full single-symbol workflow and export an HTML summary report
- `uv run python -m stock_ml.train.run --feature-source clickhouse` to rebuild features from ClickHouse and train in one step
- `uv run python -m stock_ml.backtest.run --train-feature-source clickhouse` to rebuild features, retrain, and backtest in one step
- `uv run pytest` to run the automated test suite
- `uv run python -m stock_ml.features.build` to execute repository Python entry points inside the managed environment
- `git status` to inspect local changes

If Docker commands fail with `permission denied` on `/var/run/docker.sock`, fix host Docker permissions before treating it as a repository issue. The expected Linux baseline is a running Docker daemon, the current user added to the `docker` group, and a Docker socket owned by `root:docker`.

If you change the runtime or local service workflow, update this section in the same change.

## Coding Style & Naming Conventions
Use consistent, language-idiomatic defaults once code is introduced. Until a formatter is chosen:

- Use 4 spaces for indentation in source files
- Use descriptive file and module names
- Prefer `snake_case` for Python-style modules and tests
- Prefer `PascalCase` for class names and `camelCase` only where the language ecosystem expects it

Adopt an autoformatter and linter early, then treat their output as authoritative.

## Testing Guidelines
Create tests alongside each new feature or bug fix. Place test files under `tests/` and name them after the unit under test, such as `test_orders.py` or `orders.spec.ts`, depending on the stack selected.

Do not merge behavior changes without a repeatable local test command. If no automated framework exists yet, include manual verification steps in the pull request.

## Commit & Pull Request Guidelines
This branch has no commit history yet, so establish a simple convention now:

- Write commit subjects in the imperative mood, for example `Add initial pricing parser`
- Keep the subject line concise and focused on one change
- Separate unrelated work into different commits when possible

Pull requests should describe the change, list validation performed, and link any relevant issue. Include screenshots only for UI or report output changes.

## Agent-Specific Notes
Keep repository guidance current. If you add structure, tooling, or workflow rules, update this file in the same change so future contributors are not forced to infer project standards.

For ClickHouse on Linux, prefer host-mounted persistent storage under `/data/stock/` rather than keeping the primary database files inside the repository tree.
Keep `docker-compose.yml` and `config.yaml` aligned for ClickHouse credentials. The current local baseline uses `stock_ml / stock_ml_pass`.
