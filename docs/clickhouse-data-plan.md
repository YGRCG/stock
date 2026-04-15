# ClickHouse 版 A股多周期行情与复权因子入库方案

## 概述

数据库主方案选用 `ClickHouse`，部署方式固定为 `Docker` 本地单节点。目标是将当前基于 Parquet 的研究型数据链路升级为：下载 A 股多周期“不复权”K 线、下载复权因子、统一写入 ClickHouse，并提供前复权/后复权派生视图，供后续特征工程和模型训练直接查询。

ClickHouse 作为列式分析数据库，更适合大批量行情写入、聚合查询和时序分析。当前阶段以研究和训练为主，不引入额外的服务化数据库。

## 总体设计

核心原则如下：

- 原始行情只保存 `adjustflag='3'` 的不复权数据。
- 复权因子单独保存，不与原始行情混存。
- 前复权和后复权价格通过研究层视图派生，不作为唯一事实来源。
- 日线、周线、月线、分钟线使用统一事实表，通过 `frequency` 区分。
- Parquet 仅作为调试或缓存产物，不再作为长期主存储。

## 部署方案

使用本地 Docker 运行单节点 ClickHouse，建议增加 `docker-compose.yml` 或等价启动脚本。配置中需要新增数据库连接信息：

- `database.engine=clickhouse`
- `database.host`
- `database.port`
- `database.database`
- `database.user`
- `database.password`
- `database.batch_size`

数据库文件和日志需挂载到本地卷，避免容器重建后数据丢失。

## 数据模型

建议建立以下对象：

### 1. `security_master`

保存证券基础信息：

- `symbol`
- `code_name`
- `trade_status`
- `market`
- `source`
- `ingested_at`

### 2. `bars_raw`

保存多周期不复权 K 线事实数据，关键字段至少包括：

- `symbol`
- `trade_time`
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

- 排序键：`(frequency, symbol, trade_time)`
- 分区键：`toYYYYMM(trade_time)`
- 业务去重键：`symbol + frequency + trade_time`

### 3. `adjust_factors`

保存复权因子数据，保留 baostock 原始返回字段，至少包括：

- `symbol`
- `trade_date`
- 复权因子相关字段
- `source`
- `ingested_at`

建议业务去重键为：`symbol + trade_date`

### 4. 研究层视图

提供两个派生视图：

- `bars_forward_adjusted`
- `bars_backward_adjusted`

研究层通过 `bars_raw` 与 `adjust_factors` 关联，生成前复权和后复权价格序列。

## 采集与入库流程

采集流程拆分为四段：

1. 拉取证券列表
2. 拉取多周期不复权 K 线
3. 拉取复权因子
4. 批量写入 ClickHouse

第一期周期范围按 baostock 实际支持执行，至少覆盖：

- `d`
- `w`
- `m`
- `5`
- `15`
- `30`
- `60`

入库规则固定如下：

- K 线统一使用 `adjustflag='3'`
- 复权因子使用 `query_adjust_factor`
- 使用批量插入，不逐行写入
- 重复抓取时按业务键去重
- 增量更新优先，不做默认全量重建

## 代码改造建议

当前代码只支持单一 `frequency` 和单一 `adjustflag`，且落盘为 Parquet。需要改造为：

- 配置层新增 `data.frequencies`
- 配置层新增 `data.fetch_adjust_factors`
- 增加 ClickHouse 写入层
- 下载脚本支持多周期循环抓取
- 新增复权因子采集入口
- 特征工程和训练入口改为从 ClickHouse 查询数据

建议新的程序入口保持职责清晰：

- `fetch symbols`
- `fetch bars --frequencies ... --adjustflag 3`
- `fetch adjust-factors`
- `load clickhouse`
- `build adjusted views`

## 测试与验收

至少验证以下场景：

- 同一股票同一周期重复导入后无重复业务记录
- 日/周/月/分钟周期可以从同一事实表正确筛选
- 原始 K 线与复权因子可按交易日正确关联
- 前复权/后复权视图生成的价格序列连续且无未来数据引用
- 50 只股票的多周期数据可以成功写入 ClickHouse
- 增量更新只补新数据，不破坏历史
- 特征构建入口可直接从 ClickHouse 读取指定周期数据集

## 结论

当前项目的数据库主方案定为 `ClickHouse`。实现上应坚持“原始层存不复权 + 因子层单独存储 + 研究层按需派生复权价格”的结构，这样后续做特征工程、模型训练和回测时更稳，也便于扩展更多周期和更多数据源。
