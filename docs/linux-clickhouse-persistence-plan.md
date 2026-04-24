# Linux 上基于 ClickHouse 的数据持久化方案

## 目标

基于当前项目的 `ClickHouse` 数据规划，在 Linux 环境中落地一个适合长期保存 A 股行情与复权因子数据的方案。核心目标如下：

- 使用单机 `ClickHouse` 作为主存储
- 使用宿主机持久化卷，确保容器重建后数据不丢失
- 保留原始不复权行情与复权因子，避免研究口径漂移
- 支持增量更新、重复导入去重和长期历史回放
- 为后续特征工程、训练和回测提供统一查询入口

## 方案结论

推荐采用以下结构：

- 部署方式：`Docker + 单机 ClickHouse`
- 数据保留：宿主机目录持久化，历史数据长期保留
- 数据分层：原始行情层、复权因子层、研究视图层
- 写入方式：批量写入，按业务键去重
- 更新方式：增量更新优先，不默认全量重建
- 备份策略：宿主机定时备份 ClickHouse 数据目录

该方案与现有 `docs/clickhouse-data-plan.md` 保持一致，继续遵循“原始层存不复权 + 因子层单独存储 + 研究层按需派生复权价格”的设计。

## 部署结构

Linux 上建议使用 Docker 运行单节点 ClickHouse，并将数据库目录和日志目录挂载到宿主机。

推荐结构：

- 容器内数据目录：`/var/lib/clickhouse`
- 容器内日志目录：`/var/log/clickhouse-server`
- 宿主机数据目录：`/data/stock/clickhouse`
- 宿主机日志目录：`/data/stock/clickhouse-logs`

推荐原因：

- 容器删除或重建后，宿主机上的历史数据仍然保留
- 数据目录独立于代码仓库，更适合长期运行
- 日志与数据分离，便于排查故障和监控磁盘使用

## Docker 持久化建议

建议在 `docker-compose.yml` 中保持固定版本镜像，并为服务开启自动重启：

- 使用固定镜像版本，例如 `clickhouse/clickhouse-server:24.8`
- 增加 `restart: unless-stopped`
- 使用宿主机绝对路径挂载数据卷和日志卷

示例配置：

```yaml
services:
  clickhouse:
    image: clickhouse/clickhouse-server:24.8
    container_name: stock-clickhouse
    restart: unless-stopped
    ports:
      - "8123:8123"
      - "9000:9000"
    environment:
      CLICKHOUSE_DB: stock_ml
      CLICKHOUSE_USER: stock_ml
      CLICKHOUSE_PASSWORD: stock_ml_pass
    volumes:
      - /data/stock/clickhouse:/var/lib/clickhouse
      - /data/stock/clickhouse-logs:/var/log/clickhouse-server
```

宿主机目录建议提前创建：

```bash
mkdir -p /data/stock/clickhouse
mkdir -p /data/stock/clickhouse-logs
```

## 数据模型

建议继续使用当前项目中已经规划的三层模型。

### 1. `security_master`

保存证券基础信息：

- `symbol`
- `code_name`
- `trade_status`
- `market`
- `source`
- `ingested_at`

### 2. `bars_raw`

保存多周期不复权 K 线事实数据：

- `symbol`
- `trade_time`
- `trade_date`
- `frequency`
- `open`
- `high`
- `low`
- `close`
- `pre_close`
- `volume`
- `amount`
- `turn`
- `trade_status`
- `pct_chg`
- `is_st`
- `source`
- `ingested_at`

建议：

- 分区键：`toYYYYMM(trade_time)`
- 排序键：`(frequency, symbol, trade_time)`
- 业务唯一键：`symbol + frequency + trade_time`

### 3. `adjust_factors`

保存复权因子：

- `symbol`
- `trade_date`
- `fore_adjust_factor`
- `back_adjust_factor`
- `adjust_factor`
- `source`
- `ingested_at`

建议：

- 分区键：`toYYYYMM(trade_date)`
- 排序键：`(symbol, trade_date)`
- 业务唯一键：`symbol + trade_date`

### 4. 研究层视图

通过视图按需生成：

- `bars_forward_adjusted`
- `bars_backward_adjusted`

视图由 `bars_raw` 与 `adjust_factors` 关联生成，不把复权结果作为唯一事实表保存。

## 数据保留策略

当前项目不建议对行情事实表和复权因子表设置自动过期删除。

原因如下：

- 历史行情是模型训练和回测的基础资产
- 复权逻辑依赖完整历史数据
- 删除旧数据会影响特征重算与策略重放
- 当前数据规模在单机 ClickHouse 下可控

建议策略：

- `bars_raw` 永久保存
- `adjust_factors` 永久保存
- 不启用默认 TTL 删除历史数据
- 仅在用户明确要求时清理中间缓存或调试产物

## 入库与更新策略

采集与入库建议保持以下原则：

- K 线统一保存不复权数据
- 复权因子独立抓取并入库
- 所有写入使用批量插入
- 重复抓取时按业务键覆盖相同时间范围
- 默认执行增量更新，不做全量重建

适合当前项目的实现方式：

- 对 `bars_raw` 按 `symbol + frequency + 时间范围` 删除后重写
- 对 `adjust_factors` 按 `symbol + 日期范围` 删除后重写
- 继续使用 `ReplacingMergeTree` 管理最终可见版本

这种方式简单直接，适合研究型单机部署，也便于排查重复导入问题。

## 备份方案

长期保存数据的关键不只是容器持久化，还包括宿主机级别的备份。

建议至少执行以下策略：

- 每天定时备份 ClickHouse 数据目录
- 额外备份表结构或初始化 SQL
- 保留最近 7 天的日备份
- 保留最近 4 周的周备份
- 保留最近 3 个月的月备份

最低配做法：

- 使用 `tar` 或 `rsync` 备份 `/data/stock/clickhouse`
- 备份到另一块磁盘、NAS 或远程对象存储

后续如果数据量增长，可以引入更正式的备份工具，例如：

- `clickhouse-backup`
- `rsync + cron`
- 同步到对象存储

## 运维建议

为了保证 Linux 上长期稳定运行，建议补充以下运维约束：

- 使用固定 ClickHouse 镜像版本，避免自动升级带来行为变化
- 定期检查数据盘剩余空间
- 定期检查 ClickHouse 日志
- 避免把数据库目录放在系统盘的高风险临时路径下
- 使用开机自启策略，保证宿主机重启后服务恢复

如果后续数据量继续扩大，再评估：

- 更细粒度的分区策略
- 多磁盘或独立数据盘
- 主从复制或多副本方案

当前阶段不建议过早引入集群复杂度。

## 与当前项目的对应关系

当前仓库已经具备该方案的基础骨架：

- `docker-compose.yml` 已包含 ClickHouse 单机服务
- `src/stock_ml/common/clickhouse.py` 已包含建库、建表、建视图和批量写入逻辑
- `docs/clickhouse-data-plan.md` 已定义原始层、因子层和研究视图层的总体设计
- `src/stock_ml/features/build.py` 已支持从 ClickHouse 直接读取日线构建特征

因此，当前最合适的推进方式是：

1. 保持 ClickHouse 为唯一长期主存储
2. 将宿主机挂载路径调整为 Linux 上的长期数据目录
3. 保持原始行情与复权因子分表存储
4. 后续特征工程、训练和回测统一从 ClickHouse 查询

当前推荐的本地执行顺序：

1. `uv sync --extra dev`
2. `mkdir -p /data/stock/clickhouse /data/stock/clickhouse-logs`
3. `docker-compose up -d`
4. `uv run python -m stock_ml.data.fetch --limit 50 --frequencies d,5,15`
5. `uv run python -m stock_ml.features.build --source clickhouse`
6. `uv run python -m stock_ml.train.run`
7. `uv run python -m stock_ml.backtest.run`

## 结论

对于当前项目，Linux 上最稳妥的 ClickHouse 数据保留方案是：

使用单机 Docker ClickHouse，依赖宿主机目录持久化保存历史数据，以 `bars_raw + adjust_factors + adjusted views` 的结构组织数据，采用增量覆盖写入和定时备份的方式保证长期可用性。

这套方案实现简单，和当前代码结构兼容，足以支撑后续研究、训练与回测阶段的持续演进。
