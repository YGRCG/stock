# 单股票多周期宽表工作流指南

本文档说明如何在本仓库中完成以下流程：

1. 准备环境和 ClickHouse
2. 抓取单只股票多周期数据
3. 构建多周期宽表特征
4. 训练单股票时序模型
5. 运行回测
6. 生成 Markdown / HTML 报告
7. 使用一键工作流串联全流程

本文聚焦当前新增的单股票时序链路，不覆盖原有的多股票横截面训练流程。

## 1. 环境准备

先同步 Python 依赖：

```bash
uv sync --extra dev
```

如果是第一次在 Linux 上启动本地 ClickHouse，先准备宿主机目录：

```bash
mkdir -p /data/stock/clickhouse /data/stock/clickhouse-logs
```

启动 ClickHouse：

```bash
docker-compose up -d
```

如果 `docker-compose up -d` 报 `/var/run/docker.sock` 权限问题，先修复本机 Docker 权限，不要把它当成仓库代码问题。

## 2. 生成单股票原始数据

以 `sh.600000` 为例，抓取主要周期数据并写入本地缓存和 ClickHouse：

```bash
uv run python -m stock_ml.data.fetch_symbol sh.600000 \
  --frequencies 5,15,30,60,d,w,m \
  --summary
```

说明：

- `5,15,30,60,d,w,m` 分别表示 5 分钟、15 分钟、30 分钟、60 分钟、日线、周线、月线
- `--summary` 会打印该股票当前写入情况，便于快速确认数据是否齐全

如果你只想抓一个较短区间，先检查 `config.yaml` 里的：

- `data.start_date`
- `data.end_date`

## 3. 构建多周期宽表特征

### 3.1 推荐：直接构建宽表

```bash
uv run python -m stock_ml.features.build_symbol_multiperiod \
  --symbol sh.600000 \
  --source forward \
  --layout wide \
  --summary
```

默认输出文件：

```text
data/processed/sh_600000_multiperiod_features_wide.parquet
```

说明：

- `--source forward` 使用前复权视图，通常更适合训练
- `--layout wide` 表示按日线主表对齐成宽表
- 默认会读取 `config.yaml` 中 `data.frequencies` 定义的周期
- 默认均线窗口是 `5,10,20,60`

### 3.2 常用可选参数

指定周期：

```bash
uv run python -m stock_ml.features.build_symbol_multiperiod \
  --symbol sh.600000 \
  --source forward \
  --layout wide \
  --frequencies 15,60,d,w,m
```

指定均线窗口：

```bash
uv run python -m stock_ml.features.build_symbol_multiperiod \
  --symbol sh.600000 \
  --source forward \
  --layout wide \
  --ma-windows 5,20,60,120
```

指定时间范围：

```bash
uv run python -m stock_ml.features.build_symbol_multiperiod \
  --symbol sh.600000 \
  --source forward \
  --layout wide \
  --start-date 2020-01-01 \
  --end-date 2025-12-31
```

### 3.3 宽表里包含什么

当前会按不同周期生成并对齐以下指标：

- 均线：`ma_5`、`ma_10`、`ma_20`、`ma_60`
- 均线偏离：`ma_gap_*`
- MACD：`macd_dif`、`macd_dea`、`macd_hist`
- KDJ：`kdj_k`、`kdj_d`、`kdj_j`
- 布林线：`boll_mid`、`boll_upper`、`boll_lower`、`boll_width`

宽表列会带周期前缀，例如：

- `d_close`
- `60_macd_dif`
- `w_boll_mid`

## 4. 训练单股票时序模型

使用宽表训练：

```bash
uv run python -m stock_ml.train.run_symbol_wide \
  --dataset-path data/processed/sh_600000_multiperiod_features_wide.parquet
```

默认行为：

- 使用 `d_close` 自动生成未来 1 个基准周期的 `next_return`
- 根据 `next_return > 0` 生成二分类标签 `label`
- 按时间顺序划分训练集、验证集、测试集
- 训练 LightGBM 主模型
- 同时训练 LogisticRegression 基线模型用于对比

默认输出：

```text
models/sh_600000_multiperiod_features_wide_lgbm.pkl
reports/sh_600000_multiperiod_features_wide_metrics.json
reports/sh_600000_multiperiod_features_wide_predictions.parquet
reports/sh_600000_multiperiod_features_wide_feature_importance.parquet
```

### 4.1 常用参数

指定预测步长：

```bash
uv run python -m stock_ml.train.run_symbol_wide \
  --dataset-path data/processed/sh_600000_multiperiod_features_wide.parquet \
  --forecast-horizon 3
```

指定特征重要性输出路径：

```bash
uv run python -m stock_ml.train.run_symbol_wide \
  --dataset-path data/processed/sh_600000_multiperiod_features_wide.parquet \
  --feature-importance-output reports/sh_600000_feature_importance.parquet
```

## 5. 运行单股票回测

### 5.1 基于宽表数据直接训练并回测

```bash
uv run python -m stock_ml.backtest.run_symbol_wide \
  --dataset-path data/processed/sh_600000_multiperiod_features_wide.parquet
```

### 5.2 基于已存在预测结果直接回测

```bash
uv run python -m stock_ml.backtest.run_symbol_wide \
  --prediction-path reports/sh_600000_multiperiod_features_wide_predictions.parquet
```

回测输出是一个 JSON 摘要，默认类似：

```text
reports/sh_600000_multiperiod_features_wide_backtest.json
```

回测摘要里当前包含：

- `trades`
- `signal_days`
- `avg_daily_return`
- `cumulative_return`
- `win_rate`
- `max_drawdown`

## 6. 生成报告

### 6.1 Markdown 报告

```bash
uv run python -m stock_ml.pipeline.run_symbol_wide_workflow \
  --symbol sh.600000 \
  --source forward \
  --markdown-report-output reports/sh_600000_summary.md
```

### 6.2 HTML 报告

```bash
uv run python -m stock_ml.pipeline.run_symbol_wide_workflow \
  --symbol sh.600000 \
  --source forward \
  --html-report-output reports/sh_600000_summary.html
```

HTML 报告当前包含：

- 运行参数
- 训练测试指标
- 回测摘要
- Top 特征
- 关键输出文件路径
- 测试集预测概率曲线
- 信号日净值曲线

报告是纯静态文件，不依赖额外前端服务。

## 7. 推荐：一条命令跑完整流程

如果你希望从 ClickHouse 中读取单股票多周期数据，自动完成宽表构建、训练、回测和报告生成，直接用：

```bash
uv run python -m stock_ml.pipeline.run_symbol_wide_workflow \
  --symbol sh.600000 \
  --source forward
```

常见增强写法：

```bash
uv run python -m stock_ml.pipeline.run_symbol_wide_workflow \
  --symbol sh.600000 \
  --source forward \
  --frequencies 5,15,30,60,d,w,m \
  --ma-windows 5,10,20,60 \
  --start-date 2020-01-01 \
  --end-date 2025-12-31 \
  --html-report-output reports/sh_600000_summary.html
```

该命令会自动完成：

1. 从 ClickHouse 读取这只股票的多周期数据
2. 生成宽表特征 parquet
3. 训练模型
4. 导出预测和特征重要性
5. 生成回测结果
6. 生成 Markdown / HTML 报告

## 8. 关键输出文件说明

单股票 `sh.600000` 的默认产物通常包括：

```text
data/processed/sh_600000_multiperiod_features_wide.parquet
models/sh_600000_multiperiod_features_wide_lgbm.pkl
reports/sh_600000_multiperiod_features_wide_metrics.json
reports/sh_600000_multiperiod_features_wide_predictions.parquet
reports/sh_600000_multiperiod_features_wide_feature_importance.parquet
reports/sh_600000_multiperiod_features_wide_backtest.json
reports/sh_600000_multiperiod_features_wide_summary.md
reports/sh_600000_multiperiod_features_wide_summary.html
```

## 9. 快速排错

### 9.1 找不到 ClickHouse 数据

如果构建宽表时报：

```text
No bars found for symbol=...
```

优先检查：

1. 这只股票是否已经执行过 `fetch_symbol`
2. `--source` 是否和你的 ClickHouse 视图一致
3. `config.yaml` 中的时间范围是否把数据过滤掉了

### 9.2 训练时报样本太少

如果时间切分后无法生成训练/验证/测试集，通常是因为：

- 数据区间太短
- 周期太少
- 有效样本被大量空值或目标列截断

先扩大抓取时间区间，再重跑宽表构建。

### 9.3 HTML 报告生成了但图表太短

这通常说明测试集很短，或者阈值过滤后信号日很少。可尝试：

- 延长训练数据时间区间
- 调整 `config.yaml` 中的 `train.probability_threshold`
- 使用更长的 `forecast_horizon` 前先确认样本是否足够

## 10. 最小可复现实例

如果你只想快速验证整条链路是否能跑通，可以按这个顺序执行：

```bash
uv sync --extra dev
docker-compose up -d
uv run python -m stock_ml.data.fetch_symbol sh.600000 --frequencies 5,15,30,60,d,w,m --summary
uv run python -m stock_ml.pipeline.run_symbol_wide_workflow --symbol sh.600000 --source forward --html-report-output reports/sh_600000_summary.html
```

跑完后优先检查：

- `reports/*.json`
- `reports/*.parquet`
- `reports/*.html`

其中 `reports/sh_600000_summary.html` 适合直接打开看最终结果。
