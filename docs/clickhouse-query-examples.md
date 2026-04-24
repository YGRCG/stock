# ClickHouse 查询示例

本文档整理当前项目中最常用的 ClickHouse 查询示例，便于快速查看：

- 原始不复权行情
- 前复权 / 后复权视图
- 复权因子
- 同一股票的原始价格与复权价格对比

默认数据库为 `stock_ml`。

## 连接 ClickHouse

交互式连接：

```bash
docker-compose exec clickhouse clickhouse-client --user stock_ml --password stock_ml_pass
```

单条命令执行：

```bash
docker-compose exec -T clickhouse clickhouse-client --user stock_ml --password stock_ml_pass --query "SELECT 1"
```

## 查看数据库与表

查看数据库：

```sql
SHOW DATABASES;
```

查看当前项目的表和视图：

```sql
SHOW TABLES FROM stock_ml;
```

查看 `bars_forward_adjusted` 的定义：

```sql
SHOW CREATE TABLE stock_ml.bars_forward_adjusted;
```

查看 `bars_backward_adjusted` 的定义：

```sql
SHOW CREATE TABLE stock_ml.bars_backward_adjusted;
```

## 查看原始不复权行情

查看 `bars_raw` 总行数：

```sql
SELECT count() FROM stock_ml.bars_raw;
```

查看最近 20 条原始行情：

```sql
SELECT
    symbol,
    trade_time,
    trade_date,
    frequency,
    close,
    volume
FROM stock_ml.bars_raw
ORDER BY trade_time DESC
LIMIT 20;
```

查看某只股票的日线原始行情：

```sql
SELECT
    symbol,
    trade_date,
    frequency,
    open,
    high,
    low,
    close,
    pre_close
FROM stock_ml.bars_raw
WHERE symbol = 'sh.600000' AND frequency = 'd'
ORDER BY trade_date DESC
LIMIT 20;
```

查看某只股票的 15 分钟原始行情：

```sql
SELECT
    symbol,
    trade_time,
    open,
    high,
    low,
    close,
    volume
FROM stock_ml.bars_raw
WHERE symbol = 'sh.600000' AND frequency = '15'
ORDER BY trade_time DESC
LIMIT 50;
```

## 查看复权因子

查看复权因子总行数：

```sql
SELECT count() FROM stock_ml.adjust_factors;
```

查看复权因子样例：

```sql
SELECT
    symbol,
    trade_date,
    fore_adjust_factor,
    back_adjust_factor,
    adjust_factor
FROM stock_ml.adjust_factors
ORDER BY symbol, trade_date
LIMIT 20;
```

查看某只股票的复权因子：

```sql
SELECT
    symbol,
    trade_date,
    fore_adjust_factor,
    back_adjust_factor,
    adjust_factor
FROM stock_ml.adjust_factors
WHERE symbol = 'sh.600000'
ORDER BY trade_date DESC
LIMIT 20;
```

## 查看前复权和后复权价格

查看某只股票的前复权日线：

```sql
SELECT
    symbol,
    trade_date,
    frequency,
    open,
    high,
    low,
    close,
    pre_close
FROM stock_ml.bars_forward_adjusted
WHERE symbol = 'sh.600000' AND frequency = 'd'
ORDER BY trade_date DESC
LIMIT 20;
```

查看某只股票的后复权日线：

```sql
SELECT
    symbol,
    trade_date,
    frequency,
    open,
    high,
    low,
    close,
    pre_close
FROM stock_ml.bars_backward_adjusted
WHERE symbol = 'sh.600000' AND frequency = 'd'
ORDER BY trade_date DESC
LIMIT 20;
```

## 对比原始价格、前复权价格、后复权价格

这是最常用的对比查询。

```sql
SELECT
    b.symbol,
    b.trade_date,
    b.close AS raw_close,
    f.close AS forward_close,
    bw.close AS backward_close
FROM stock_ml.bars_raw AS b
LEFT JOIN stock_ml.bars_forward_adjusted AS f
    ON b.symbol = f.symbol
   AND b.trade_date = f.trade_date
   AND b.frequency = f.frequency
LEFT JOIN stock_ml.bars_backward_adjusted AS bw
    ON b.symbol = bw.symbol
   AND b.trade_date = bw.trade_date
   AND b.frequency = bw.frequency
WHERE b.symbol = 'sh.600000'
  AND b.frequency = 'd'
ORDER BY b.trade_date DESC
LIMIT 30;
```

## 对比原始价格、复权因子和复权价格

如果需要把因子一起看出来，用下面这条：

```sql
SELECT
    b.symbol,
    b.trade_date,
    b.close AS raw_close,
    af.fore_adjust_factor,
    af.back_adjust_factor,
    f.close AS forward_close,
    bw.close AS backward_close
FROM stock_ml.bars_raw AS b
LEFT JOIN stock_ml.adjust_factors AS af
    ON b.symbol = af.symbol
   AND b.trade_date = af.trade_date
LEFT JOIN stock_ml.bars_forward_adjusted AS f
    ON b.symbol = f.symbol
   AND b.trade_date = f.trade_date
   AND b.frequency = f.frequency
LEFT JOIN stock_ml.bars_backward_adjusted AS bw
    ON b.symbol = bw.symbol
   AND b.trade_date = bw.trade_date
   AND b.frequency = bw.frequency
WHERE b.symbol = 'sh.600000'
  AND b.frequency = 'd'
ORDER BY b.trade_date DESC
LIMIT 30;
```

## 终端直接执行示例

不进入 ClickHouse 交互界面，直接在终端执行原始价格与复权价格对比：

```bash
docker-compose exec -T clickhouse clickhouse-client --user stock_ml --password stock_ml_pass --query "
SELECT
    b.symbol,
    b.trade_date,
    b.close AS raw_close,
    f.close AS forward_close,
    bw.close AS backward_close
FROM stock_ml.bars_raw AS b
LEFT JOIN stock_ml.bars_forward_adjusted AS f
    ON b.symbol = f.symbol
   AND b.trade_date = f.trade_date
   AND b.frequency = f.frequency
LEFT JOIN stock_ml.bars_backward_adjusted AS bw
    ON b.symbol = bw.symbol
   AND b.trade_date = bw.trade_date
   AND b.frequency = bw.frequency
WHERE b.symbol = 'sh.600000'
  AND b.frequency = 'd'
ORDER BY b.trade_date DESC
LIMIT 30
"
```

## 推荐起手查询

如果只是快速确认数据是否正常，建议先执行以下三条：

1. 查看原始行情总数

```sql
SELECT count() FROM stock_ml.bars_raw;
```

2. 查看复权因子总数

```sql
SELECT count() FROM stock_ml.adjust_factors;
```

3. 查看某只股票原始价格与复权价格对比

```sql
SELECT
    b.symbol,
    b.trade_date,
    b.close AS raw_close,
    f.close AS forward_close,
    bw.close AS backward_close
FROM stock_ml.bars_raw AS b
LEFT JOIN stock_ml.bars_forward_adjusted AS f
    ON b.symbol = f.symbol
   AND b.trade_date = f.trade_date
   AND b.frequency = f.frequency
LEFT JOIN stock_ml.bars_backward_adjusted AS bw
    ON b.symbol = bw.symbol
   AND b.trade_date = bw.trade_date
   AND b.frequency = bw.frequency
WHERE b.symbol = 'sh.600000'
  AND b.frequency = 'd'
ORDER BY b.trade_date DESC
LIMIT 30;
```
