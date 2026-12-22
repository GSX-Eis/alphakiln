# Bar 数据契约、DuckDB 分钟接入与前瞻标签

[English](bar_data_and_storage.en.md) · 简体中文

> 所属主契约：[时序研究契约总览](../TIME_SERIES_CONTRACT.md) · 同系列专题：[连续期货与方案 B 因子值](futures_and_factor_values.md) · [FactorBase 与 PIT 契约](factor_base_and_pit.md) · [按 Bar 评估 CLI 与结果入库](evaluation_cli_and_results_db.md)

## Bar、因子值与时间

`Bar` 为 frozen dataclass，字段为 `instrument_id, timestamp_utc, frequency,
open, high, low, close, volume, source, data_version`。
`timestamp_utc` 始终表示 **Bar 开始时间**；无日历的 `Bar.bar_end_utc` 为名义宽度。
频率统一由 `utils.time_axis.Frequency` 解析，接受 `1/5/15/30/60min` 及其
`m` 别名、`1h`、`daily/1d`。原始拼写保留在 Bar 键中。
实际结束和可知时间必须取 `BarSchedule`，尤其是跨休息、段末不足整桶与 Session 日频。
旧 Bar 结构契约仍通过 `Frequency.contract_duration` 接受任意正 Timedelta（如 `1ns`）；
这不表示对应宽度支持交易网格，网格解析仍使用上述显式别名集合。
资产、来源和数据版本必须为非空字符串；OHLCV 必须为实数（不接受布尔值或数字字符串）；
成交量必须有限且非负。结构错误抛 `ContractValidationError(ValueError)`。

标量时间接受 `datetime` 或 `pd.Timestamp`，必须携带 UTC 时区；
接受 UTC 及其显式别名 `Etc/UTC`。naive、NaT、时间字符串、非 UTC 时区均拒绝，
即使当地时间恰好是零偏移也不自动转换。
表级时间列须已解析为 `datetime64[任意精度, UTC]`（同样接受 `Etc/UTC`），且无 NaT。
CSV 读取器负责显式解析输入，契约校验函数不隐式转换任何列。

价格异常在构造与表级结构校验时保留，通过 `Bar.has_valid_prices` 和
`invalid_price_mask(df)` 暴露。异常包括非有限值、任意价格 ≤ 0、
`high < max(open, close)`、`low > min(open, close)` 或 `low > high`。
下游将这些异常映射为 `invalid_price`，不通过删除原始行来隐藏异常。
`invalid_price_mask` 返回与输入行索引一致的布尔 Series，True 表示异常。

`FactorValue(timestamp_utc, instrument_id, factor_value)` 也是 frozen dataclass。
因子值允许 NaN；缺行或 NaN 由后续标签模块记为 `factor_missing`。±inf 与非实数类型拒绝。

## 表级校验

| 函数 | 必须包含的列 | 唯一键与排序顺序 |
|---|---|---|
| `validate_bar_frame` | `Bar` 的全部字段 | `(instrument_id, timestamp_utc, frequency)` |
| `validate_factor_frame` | `FactorValue` 的全部字段 | `(timestamp_utc, instrument_id)` |

两者检查完整列、字段类型、UTC 时间与唯一键。重复键抛
`DuplicateKeyError(ContractValidationError)`，错误信息列出重复键值。
频率是 Bar 键的一部分，原始频率字符串保留，不进行单位或拼写归一化。
未排序输入按键稳定排序，返回独立副本；值、行数、列、原行索引及额外列均保留，
不修改调用方 DataFrame。实现使用列级向量运算，不逐行构造记录。
空表须保留正确列类型；数值列采用实数数值 dtype，
价格/因子列支持 nullable 数值缺失，成交量不允许缺失。

## 标准 CSV、视图与 Bar 可用性

`read_bar_csv(path)` / `read_factor_csv(path)` 从包入口导出，同时支持单标的与多标的
分钟级输入，可供 `time_series` / `cross_sectional` 两种分析模式共用。
CSV 必须包含上述表级必需列；额外列保留。时间文本采用 ISO 日期及时间，显式携带
`Z`、`+00:00` 或 `+0000`，支持不同写法混合及纳秒精度。naive、非零偏移、
空值和非法日期统一抛 `ContractValidationError`，不将非 UTC 输入自动换算。
解析结果固定为 `datetime64[ns, UTC]`，始终表示 Bar 开始时间。
数值列由 CSV 解析器识别类型，布尔值不能当数值使用；资产代码等文本列按字符串读取，
保留 `000001` 的前导零。空表的必需数值列为 `float64`，文本列为 string。
随后复用 `validate_bar_frame` / `validate_factor_frame`，按唯一键稳定排序，
重置 `RangeIndex(0, len(frame))`。重复键报错列出具体键值；坏价格与 NaN 因子原样保留。

`filter_bars_by_view(bars, calendar, view='ETH')` 按 `SessionCalendar.session_at`
筛选 Bar 开始时间，ETH/RTH 分段完全来自日历。传入的日历必须适用于表内全部标的，
跨市场输入先按日历分组。返回表重新排序/重置索引，保留调用方 attrs，不修改原表。
读取 Bar CSV 时（或无元数据的表首次筛选时）即记录原始覆盖，**先于视图筛选**：

| attrs 键 | 含义 |
|---|---|
| `raw_coverage_start_utc` / `raw_coverage_end_utc` | 原始表最早/最晚 Bar 开始时间，空表为 NaT |
| `raw_coverage_by_instrument` | 标的 → `(最早时间, 最晚时间)` |
| `raw_coverage_by_key` | `(标的, 原始频率字符串)` → `(最早时间, 最晚时间)` |
| `session_view` / `calendar_hash` | 已筛选的视图及日历身份 |

覆盖取时间极值，与文件物理行顺序无关；RTH 尾部或全部 Bar 被筛掉时仍保留原覆盖。
重复同视图筛选保留元数据；更换视图或日历须从原始表开始。改变原始数据行后，调用方
必须重新读取或清除旧 attrs，不能把旧覆盖边界当作新数据集边界。

`BarAvailability(bars, calendar, view='ETH')` 快照观测键与原始覆盖，
可接受原始表或同视图/日历的筛选表。供后续标签器调用
`status(instrument_id, timestamp_utc, frequency)`：

| 返回值 | 判定 |
|---|---|
| `market_closed` | 日历所选视图无有效时段，无应有 Bar（含维护、午休、节假日、提前收盘后） |
| `observed` | 该日历网格的 Bar 已存在，价格异常不影响存在性 |
| `missing_bar` | 应有 Bar 未观测到，时间 ≤ 该标的/频率的原始覆盖末端 |
| `insufficient_history` | 应有 Bar 超出原始覆盖末端，或该标的/频率完全无输入 |

查询时间必须是 UTC；时段内不在 `expected_bar_opens` 网格的时间抛
`ContractValidationError`，日历覆盖越界继续抛 `CalendarCoverageError`。
先判休市再判数据尾部，不从实际行情反推会话，也不补价、插值或顺延。
此接口只报告单根 Bar 的可用性；标签跨会话和多原因优先级仍由阶段 3 处理。

## DuckDB 分钟数据接入（阶段 5.1）

`data_pipeline.loaders.market_bar_importer.import_market_bars(connection, bars, metadata)`
仅使用调用方显式传入的连接，不打开默认数据库。元数据和 Bar 物理表在一个
`import_transaction` 中建表、插入并推进缓存 revision；重复 Bar 主键或任一步失败
全部回滚。既有品种元数据须完全一致，不允许改变历史 Bar 的解释；新增批次为追加，
不覆盖旧键。价格异常保留给下游 `invalid_price` 判断。

阶段 6.2 的存储、目录与读取规则见下节。阶段 5 的 `market_bars` 保留为兼容快照，
以支持既有调用方直接 SQL 修改旧表；新管线不依赖该快照，旧快照上的修改不传播到新表。
旧 Python importer 的 `legacy_compatibility=True` 保留此行为；国内期货旧调用未指定
策略时只写旧表和元数据，不写分频率表、目录或质量表。新 CLI 固定使用
`legacy_compatibility=False`，不写旧快照，缺少期货策略即报错；`derive` 也强制策略。

`instrument_metadata` 主键为 `instrument_id`，包含 `asset_class, exchange, timezone,
contract_expiry, price_adjustment, point_value, rth_reference_calendar`。
另有可空列 `calendar_id, product_root, contract_month`（月份为 `YYYY-MM`）。
导入器在显式连接的事务中用幂等 `ALTER TABLE ADD COLUMN IF NOT EXISTS` 补列；
旧行保持 null，reader 也兼容尚未迁移的旧表。国内期货按显式 `calendar_id` 或
`config/markets/cn_futures/calendar.yaml` 的品种根解析。海外期货品种根须同时声明
`calendar_id` 与 `rth_reference_calendar`。
股票 `point_value` 缺列时默认为 1；期货须声明到期月份/日期、正乘数，复权只能为
`none`，Bar 的 `factor` 仅可为 null 或 1。原始导入不接收连续/主力代码；
连续派生读取见阶段 6.4a。
`market_bars` 的主键为 `(instrument_id, timestamp_utc, frequency)`，时间以
TIMESTAMPTZ 存储 UTC Bar 开始时间；除标准 Bar 字段外保留 `money, factor`。

`ExternalBarSourceSpec` 与 `adapt_external_bars(data, spec, metadata=..., frequency=...,
source=..., data_version=..., instrument_id=...)` 接受 DataFrame 或 CSV。以下语义
缺失即报错：`timestamp_anchor`（bar_start/bar_end）、`source_timezone`（IANA）、
`volume_mode`（interval/cumulative_session）、源列名到标准列名的 `column_mapping`。
映射必须覆盖 `timestamp, open, high, low, close, volume`；品种可映射为
`instrument_id` 或以参数指定。bar_end 减一个频率；naive 仅按显式非 UTC 时区
本地化，DST 歧义/不存在时间拒绝。声明 UTC 时输入必须显式带零偏移；带偏移时间
须与声明时区在该时点的偏移一致。累计量仅在 `(instrument_id, session_id)` 内
按时间差分，首根取自身，时段内倒退、缺量或网格缺口均拒绝；跨自然日夜盘仍属
同一 session。转换结果 attrs 标记 `external_bar_conversion=True` 及规范化语义，
重复转换标记和已满足完整 Bar schema 的输入均拒绝。导出/重读自定义 CSV 时
调用方须保存转换语义；attrs 不是 CSV 格式的一部分。

`utils.bars.source.MarketBarReader(connection=...)`（`BarSource` 别名）借用连接；
`MarketBarReader(duckdb_path=...)` 只读打开文件并支持 context manager。
`read_bars(instrument_ids, frequency, start_utc=None, end_utc=None, view='ETH',
calendar=None)` 的时间上下界均包含端点，按 UTC Bar 开始时间筛选。
默认从品种元数据推导日历，参考市场来自 `rth_reference_calendar`。未声明品种根的
旧 CME 合约继续使用 CME Globex Equity，XSHE 使用 XSHG，其他非期货交易所使用同名
PMC 日历。调用方也可传入日历。
推导范围按原始数据的当地日期前补 1 天、后补 7 天，覆盖夜盘归属与标签边界。
`get_calendars(bars)` 从 raw coverage 复建相同的日历；`get_instrument_metadata(ids)`
提供原始元数据查询。

查询后先记录四个 `raw_coverage_*` attrs，再按各品种日历筛选 ETH/RTH。
相同日历使用单一 `calendar_hash`，多日历时该属性为 `{instrument_id: hash}`，
标签器按各品种分别验证，不能把跨市场数据绑定至单一错误日历。
`build_availability(bars, view=...)` 返回单品种的 `BarAvailability`，多品种返回
`{instrument_id: BarAvailability}`。`read_market_bars` 为便捷读取函数。

旧表入口为 `read_legacy_price_table(source_table, instrument_ids, ...)`，或
`read_bars(..., source_table=...)`，均只查询、不迁移、不改结构、不复权。
`price_data_5m` 的清晰兼容预设为 `legacy_tz='Asia/Shanghai'`、
`legacy_timestamp_anchor='bar_end'`；其他来源必须按真实语义覆盖参数。
`price_data_daily` 以 `1d` 标准结构返回，UTC 时间代表本地午夜的日期标识，
不作日内 ETH/RTH 筛选，不用于分钟标签器。两者保留 `money/factor` 等额外列；
`data_version` 默认 `legacy_unversioned`，冻结研究须显式传入版本。
现有 `DuckDBAdapter.fetch_price_data` 不变；FactorBase 双模式接口见下文阶段 5.2。

## 阶段 6.2：频率目录、直取、离线构建与质量

`Frequency.table_name` 唯一决定 `market_bars_1min/5min/15min/30min/60min/1d` 名称。
新 CLI 向各频率物理表写入；Python 兼容入口在策略允许时同时保存上述阶段 5 快照。
派生写入仅影响目标频率表。
标准列外增加 `n_source_bars, n_expected_bars, is_complete`。原始导入每根为 1/1/true；
派生计数按源频率槽位，短于名义宽度但符合日历的段末桶仍可 complete。

`utils.bars.catalog.BarCatalog` 读取配置及库内 `bar_catalog`，初始化和解析均无 DDL。
配置 `price_tables` 自动声明股票原生 daily/5m；daily 时间语义为当地午夜日期标识与
PIT 复权列，5m 为上海时区 bar_end。登记不要求创建数据库或改写价格表。
数据库条目按数据集、频率、表、品种保存 native/derived、源频率/版本、策略、
calendar_hash、build_id、代码版本、覆盖 Session 范围与扫描状态。同频率原生优先，
同级多表报歧义；股票配置不作用于期货。旧表只有实际存在时才参与连接上的解析。

`utils.bars.source.BarSource(connection=... | duckdb_path=...)` 借用连接或只读打开显式文件。
`read(instruments, frequency, start, end, view)` 接受含端点 UTC 开始时间，或含端点的
Session 日期。按目录直接 SQL 取表，旧 5m 只做时间列平移；不读取更细频率、不聚合。
频率不存在或覆盖不足抛 `MissingBarDataError(ValueError)`，消息包含 frequency、
可用频率与 `build-bars --db ...` 建议。`attrs['build_ids']` 按品种与 Session 绑定构建身份。
旧 daily 保留当地午夜日期标识，不解释为可执行的日内开始时间。
start/end 可各自省略；旧表的每个日期边界独立按上海当地日期核验覆盖。
跨品种合并时保留视图筛选前的四个 raw_coverage 属性，RTH 全空也不丢失原始覆盖；
真正没有原始行时全局边界为 NaT。重建日历和标签使用同一份原始覆盖。

```bash
python3 -m tools.agent_harness.cli build-bars --db work/input.duckdb \
  --source 5min --targets 15min,60min --instruments A --start 2026-01-06 --end 2026-01-08
python3 -m tools.agent_harness.cli audit-bars --db work/input.duckdb
python3 -m tools.agent_harness.cli import-bars --db work/input.duckdb \
  --bars canonical.csv --metadata instruments.json --derive 15min,60min
```

`import-bars` 的 metadata 为 JSON 记录数组；CSV 必须已符合标准 UTC Bar 契约。
Python importer 也接受 `derive=(...)`；先提交原始导入，再执行离线构建，派生失败不撤销
已成功的原始导入。build/audit/import 全部要求显式 `--db`，不选择默认生产库。
国内期货必须加 `--bucket-strategy segment_anchored|session_clock`，不猜默认策略。
所有源槽位和目标边界均取 `BarSchedule`，每个目标边界必须落在源边界上。
SQL GROUP BY 完成 OHLC、volume/money 和 Session factor 归约，Session factor 不一致报错。
原生目标拒绝派生，`--check-only` 只读输出收盘差、成交量差和缺失日，不写数据表。

`bar_build_log` 以频率、品种、Session 保存源内容哈希、映射/策略/代码/日历身份、版本
及 build_id；完全相同的重跑不写入，源变化只重建相关 Session、版本加一。
不同 Session 可以来自不同构建，研究使用读出 attrs 的逐 Session build_id 绑定。
当前表保存最新构建，旧 build_id 是追踪身份，不提供历史版本 Bar 的自动回放。

`bar_quality` 键为 `(frequency, instrument_id, session_id)`，含应有/实有数量、
`complete|partial|missing_session`、不完整桶数及 UTC Session 包络。
importer 扫描受影响 Session，build 扫描新构建 Session，audit 可扫描旧表；
旧日频表审计支持 start/end 日期子区间：先筛选范围，再映射开市 Session。
范围内若有非交易日记录，审计在写入前明确报错；范围外的记录不参与该次审计。
数据缺口不补行、不补价。只读登记的旧表为 `unscanned`，每张表仅记一次 info。
每次 `BarSource.read` 覆盖质量标记范围时发一条合并的 `BarDataQualityWarning`
并记录 warning 日志，列出频率、品种、缺失 Session、不完整桶数和示例日期。
`BarAvailability(..., bucket_strategy=...)` 将 `is_complete=False` 当作 `missing_bar`。
Bar 评估要求内嵌因子的当前信号桶完整，包括 FactorBase 从同批 Bar 计算的因子。
连续合约的内嵌信号也读取输入快照的完整性，持有窗口仍检查具体合约行情。
独立因子由调用方按实际发布时间对齐，可使用不完整的行情桶作为信号键。
信号之后到退出为止的缺桶或不完整桶只影响所涉及的持有期标签。
没有完整性列时沿用观测到的 Bar。
所有命令仅获准在隔离的合成库中验证；生产库、旧原生价格表不在写入范围。

## 市场库日历和数据可用性

市场库的 `market_db_profile` 声明 `calendar_coverage` 和 `market_rules`。
`calendar_coverage` 是包含首尾的本地交易日期范围。导入验证 Bar 所属交易时段，
Slot 声明的日期范围须落在库覆盖内。UTC Bar 键仍由对应 Session 网格定义。
绑定 Slot 时，`st_filter`、`price_limit` 和 `t_plus` 必须与 provider 的
内置成交规则一致。任一字段不匹配会报 `MARKET_DB_PROFILE_INVALID`，错误包含字段、
声明值与实现值。通过 sidecar 接管的旧库执行相同检查。研究产物用 `db_id`
和 `profile_hash` 绑定该配置版本。

| Slot provider | `st_filter` | `price_limit` | `t_plus` |
| --- | --- | --- | --- |
| `jq_ashare_local` | `true` | `true` | `1` |
| `cn_futures`、`global_futures` | `false` | `false` | `0` |
| 声明式 provider，如 `duckdb_table` | 辅助源映射后提供 `is_st` 时为 `true`，其余为 `false` | `false` | `0` |

这三个字段描述现有执行能力。A 股成交掩码仍通过 `exclude_st` 参数选择历史 ST 标记，
按买卖方向比较行情涨跌停价，并在提供 `entry_session_id` 时按入场与当前 Session
执行 T+1。期货掩码核对交易时段与活跃合约、到期日和交割月。声明式 Slot 按交易时段
及可选的自定义 `tradable` 掩码核对。对已绑定市场库的声明式 Slot，绑定时读取
`aux_features` 的列结构并应用 `column_mapping`，以有效的 `is_st` 列核对 ST
能力。VectorBT 默认买单筛选使用交易时点前可用的 ST 标记，调用方可显式传入
`require_non_st=False`。

`bars_per_session` 是目前唯一由 `market_rules` 直接驱动执行层的字段。VectorBT
按匹配的日内频率读取它计算年化，缺省时从日历网格估算。日频和周频分别使用年交易日数
和每年 52 周。

`CrossMarketAttachSpec.db_ids` 预留多库读取接口。未来实现应逐库验证 profile，
使用只读 DuckDB `ATTACH`，在各自日历上生成 UTC 的 `available_at_utc`。对每个
决策时间，as-of 对齐仅匹配可用时间小于等于该时刻的最新观测。当前截面预处理
拒绝混用不同物理库或市场域。 [市场库操作指南](../MARKET_DATABASE_GUIDE.md)

## 剔除原因与固定优先级

`ExclusionReason` 是字符串 Enum，固定优先级如下：

| 优先级 | 枚举值 | 口径 |
|---|---|---|
| 1 | `factor_missing` | 因子缺行或值为 NaN |
| 2 | `insufficient_history` | 标签所需的未来 Bar 超出数据覆盖末端，即“末尾数据不足” |
| 3 | `session_boundary` | 标签违反所选会话/视图边界 |
| 4 | `missing_bar` | 数据覆盖范围内缺少应有 Bar |
| 5 | `invalid_price` | 参与计算的 Bar 存在价格异常 |

数据覆盖范围内的缺口必须记为 `missing_bar`，不记为 `insufficient_history`。
Bar 缺失/覆盖判断由上述接口提供，标签级原因合并由 `BarReturnLabeler` 完成。
每条记录只能计一个主原因，多个条件同时为真时取最高优先级。

`primary_exclusion_reason(flags)` 接受原因到布尔值的映射，未提供的原因视为 False，
返回 `ExclusionReason` 或 None。
`primary_exclusion_reasons(flags_df)` 要求五个以枚举值命名的布尔列（支持 Enum 列名），
不允许缺列、空值、整数代替布尔值；返回名为 `exclusion_reason` 的 Series，
保留索引，每行是枚举值或 None。`EXCLUSION_PRIORITY` 暴露固定顺序。

## 标签记录与单位

`LabelRecord` 为 frozen dataclass，包含以下字段：

| 字段 | 含义 |
|---|---|
| `instrument_id, frequency` | 资产与 Bar 频率 |
| `entry_offset_bars, horizon_bars` | 入场偏移 k ≥ 1，持有长度 h ≥ 1，均为整数 |
| `signal_timestamp` | 信号 Bar t 的开始时间 |
| `signal_available_at` | 信号 Bar t 的结束时间，即可知时刻 |
| `entry_timestamp` | Bar t+k 的开始时间 |
| `exit_bar_timestamp` | Bar t+k+h−1 的开始时间 |
| `exit_timestamp` | 实际退出时间，为退出 Bar 的结束时间 |
| `entry_price, exit_price` | 入场、退出价格 |
| `price_change_points` | 退出价 − 入场价，单位为价格点 |
| `return_pct` | `(exit_price / entry_price − 1) × 100`，单位为百分比 |
| `status, exclusion_reason` | `valid` 或 `excluded`，以及唯一主剔除原因 |

必须满足 `valid ⇔ exclusion_reason is None`；excluded 的原因必须是
`ExclusionReason` 实例。所有已提供时间必须为 UTC，并满足以下顺序。
无日历的构造保留原名义宽度等式；使用 `LabelRecord.from_schedule(schedule, **fields)` 时，
开始时间须命中槽位，两个结束时间改为校验槽位真实结束时间。
`schedule` 仅为该构造方法的校验参数，不进入 dataclass 字段；标签器自动传入相同网格。

```text
signal_available_at == signal_timestamp + frequency
signal_available_at <= entry_timestamp <= exit_bar_timestamp < exit_timestamp
exit_timestamp == exit_bar_timestamp + frequency
```

valid 记录要求全部时间、价格与收益字段齐全；价格有限且 > 0，
点差及百分比收益均须与价格算术一致，绝对容差 1e-9，相对容差 0。
例如信号 14:30Z、k=1、h=5，入场 14:31Z open=101，退出 Bar 14:35Z close=106，
实际退出 14:36Z：点差是 5，`return_pct` 是 **4.9504950495…**。

excluded 记录仍须提供信号开始时间和可知时刻；入场/退出时间、价格、点差与收益
可以逐字段为 None。已提供的时间仍校验 UTC 和能够判定的顺序/等式；
已提供价格仍检查实数类型，但允许 NaN、非正值来保留异常证据。
k/h 对交易时段中应有 Bar 序号的映射由 `BarReturnLabeler` 完成，不能简单用墙上时间
乘法替代会话日历；有日历时由构造方法校验真实槽位结束。

## 按 Bar 前瞻标签

```python
from backtest_and_analysis.time_series import BarReturnLabeler

labeler = BarReturnLabeler(calendar, entry_offset_bars=1,
                          horizons=(1, 5, 15, 60), view='ETH')
per_bar_labels = labeler.label(bars, factors)
records = labeler.label_records(bars, factors, signal_timestamps=['2026-12-01T14:30Z'])
```

`calendar` 接受单个 `SessionCalendar` 或 `instrument_id -> SessionCalendar` 映射。
每个 `(instrument_id, frequency)` 独立绑定所属日历、所选视图和原始覆盖末端。
同一信号截面内其他标的的缺口、坏价格、因子缺失与尾部不足不会影响本标的；
输出可按 `instrument_id` 交给时序评估，或按 `signal_timestamp` 交给分钟级截面评估。
标签器不推断评估模式，也不计算 IC 或分组统计。

`entry_offset_bars=k` 为正整数；`horizons` 接受单个正整数或非空、不重复的正整数序列，
均拒绝布尔值。支持 `view='ETH'|'RTH'`；具体合约入口只接受
`boundary_policy='same_session'`，连续入口的显式跨 Session 模式见阶段 6.4a。
`bucket_strategy` 传给 `BarSchedule`，国内期货必须显式指定。
因子表通过 `(timestamp_utc, instrument_id)` 关联，缺行或 NaN 记 `factor_missing`。
不传因子表时读取 Bar 的 `factor_value` 列，两者均未提供时报错。

仅原始行情中位于所选视图应有网格上的 Bar 作为候选；可用 `signal_timestamps`
进一步过滤。该参数接受 UTC 时间序列或带 UTC 的时间文本，不接受 naive/NaT。
视图外信号不进入候选长表，也不计为剔除；时段内偏离频率网格的 Bar 报错。
按日历应有 Bar 序列定位入场 `t+k`、退出 Bar `t+k+h-1`，不对行情行号做 shift。
改变 k 仅平移入场/退出位置，不改变持有 h 根 Bar 的长度。
午休、同一交易日会话内的中断不计 Bar；ETH 可跨越 RTH 开收盘，不能跨交易日会话。

尾部不足通过底层完整 ETH 网格的 `t+k+h-1` 与各标的/频率原始覆盖末端比较，
超出日历网格也记尾部不足；随后按所选视图判断是否跨会话。故 RTH 收盘后仍有原始
行情时可以是 `session_boundary`，而非 `insufficient_history`。
行情内 `[t+1, t+k+h-1]` 任一应有 Bar 缺失即触发 `missing_bar`；
持有窗口 `[t+k, t+k+h-1]` 任一 OHLC 异常即触发 `invalid_price`，包括中间 Bar。
缺失不补价、不缩短持有期、不跳过缺口顺延；并发原因按上述固定优先级合并。

实现按标的/频率、会话和持有长度分组，候选窗口用索引映射与前缀和向量计算。
`label` 返回全部 15 个 `LabelRecord` 字段的长表，按标的、频率、信号时间、持有长度排序。
剔除行保留信号与可知时间，入场/退出时间置 `NaT`，价格/点差/收益置 `NaN`；
`label_records` 仅在序列化时逐条构造契约记录，将这些空值转为 `None`。
输入表及 attrs 均不修改；同视图/日历已筛选表须保留 `raw_coverage_by_key`，
更换视图或日历必须从原始行情重新开始。
