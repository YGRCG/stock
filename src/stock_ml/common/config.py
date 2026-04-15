from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(slots=True)
class DataConfig:
    root_dir: str
    raw_dir: str
    processed_dir: str
    symbols_file: str
    raw_partition_dir: str
    adjust_factor_dir: str
    start_date: str
    end_date: str | None
    adjustflag: str
    frequencies: list[str]
    fetch_adjust_factors: bool
    use_cache: bool


@dataclass(slots=True)
class DatabaseConfig:
    engine: str
    host: str
    port: int
    username: str
    password: str
    database: str
    secure: bool
    batch_size: int
    symbols_table: str
    bars_table: str
    adjust_factors_table: str
    create_views: bool


@dataclass(slots=True)
class FeaturesConfig:
    feature_file: str
    windows: list[int]
    min_history: int


@dataclass(slots=True)
class TrainConfig:
    model_dir: str
    reports_dir: str
    dataset_file: str
    model_file: str
    metrics_file: str
    prediction_file: str
    random_state: int
    train_ratio: float
    valid_ratio: float
    probability_threshold: float


@dataclass(slots=True)
class BacktestConfig:
    report_file: str
    probability_threshold: float
    hold_days: int


@dataclass(slots=True)
class AppConfig:
    data: DataConfig
    database: DatabaseConfig
    features: FeaturesConfig
    train: TrainConfig
    backtest: BacktestConfig
    config_path: Path

    @property
    def root_path(self) -> Path:
        return self.config_path.parent.resolve()

    @property
    def data_root(self) -> Path:
        return self.root_path / self.data.root_dir

    @property
    def raw_path(self) -> Path:
        return self.data_root / self.data.raw_dir

    @property
    def raw_daily_path(self) -> Path:
        return self.raw_bar_path("d")

    def raw_bar_path(self, frequency: str) -> Path:
        return self.raw_path / self.data.raw_partition_dir / frequency

    @property
    def adjust_factor_path(self) -> Path:
        return self.raw_path / self.data.adjust_factor_dir

    @property
    def processed_path(self) -> Path:
        return self.data_root / self.data.processed_dir

    @property
    def symbols_path(self) -> Path:
        return self.raw_path / self.data.symbols_file

    @property
    def feature_path(self) -> Path:
        return self.processed_path / self.features.feature_file

    @property
    def dataset_path(self) -> Path:
        return self.processed_path / self.train.dataset_file

    @property
    def model_path(self) -> Path:
        return self.root_path / self.train.model_dir / self.train.model_file

    @property
    def metrics_path(self) -> Path:
        return self.root_path / self.train.reports_dir / self.train.metrics_file

    @property
    def prediction_path(self) -> Path:
        return self.root_path / self.train.reports_dir / self.train.prediction_file

    @property
    def backtest_report_path(self) -> Path:
        return self.root_path / self.train.reports_dir / self.backtest.report_file


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def load_config(config_path: str | Path = "config.yaml") -> AppConfig:
    path = Path(config_path).resolve()
    raw = _load_yaml(path)
    return AppConfig(
        data=DataConfig(**raw["data"]),
        database=DatabaseConfig(**raw["database"]),
        features=FeaturesConfig(**raw["features"]),
        train=TrainConfig(**raw["train"]),
        backtest=BacktestConfig(**raw["backtest"]),
        config_path=path,
    )
