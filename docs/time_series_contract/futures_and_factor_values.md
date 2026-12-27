# 连续期货换月与分钟因子值存储（方案 B）

[English](futures_and_factor_values.en.md) · 简体中文

> 所属主契约：[时序研究契约总览](../TIME_SERIES_CONTRACT.md) · 同系列专题：[Bar 数据与前瞻标签](bar_data_and_storage.md) · [FactorBase 与 PIT 契约](factor_base_and_pit.md) · [按 Bar 评估 CLI 与结果入库](evaluation_cli_and_results_db.md)

## 阶段 6.4b：国内期货分桶推荐与本地验证

按阶段 6.4b 批准的方案 A，`BarSchedule` 保留“国内期货未显式指定 `bucket_strategy` 就报错”的行为不变，
同时在 `utils.time_axis`（`utils/time_axis/futures.py`）写入项目级推荐值
`RECOMMENDED_DOMESTIC_FUTURES_BUCKET_STRATEGY = 'segment_anchored'` 与辅助接口
`recommended_bucket_strategy(product_root=None)`，供调用方显式传入（`config/markets/cn_futures/calendar.yaml`
保持纯粹的品种日历映射结构不变；股票与 CME 行为不变）。

- **三种口径说明**：项目内采用 `segment_anchored`（推荐，桶不跨休息、可用时间清晰、与股票一致）
  与 `session_clock`（显式可选，除尾桶外等长）；天勤 `3600.parquet` 使用的自然整点切分记为第三种外部口径，
  仅用于 `work/` 交叉核对，不进入生产分桶。
- **聚宽 `1m` 时间戳语义与本地验证**：对只读外接盘 `2025-04-02 .. 2025-05-09`（每品种 24 Session）
  实证聚宽 `1m` 的 `datetime` 为上海时区 **Bar 结束时间**；6 品种（`CU/AU/M/TA/IF/SC`）144/144 Session
  根数与 `expected_bar_opens` 精确匹配，周末/节前/AU・SC 跨午夜归属 32/32 通过，两套策略 `build-bars`
  冒烟 48/48 组完整率 `1.0`；`TA/M` 非换月日 `1d` 与天勤 `86400.parquet` 在 `high/low/close/volume/open_interest`
  上 45/45 精确一致（天勤无 `money` 列；部分日期仅 `open` 有集合竞价口径差），按自然整点脚本重聚合可对齐全部
  316 个同交易日 60m 桶边界。`CU/AU/IF/SC` 无第二数据源，仅完成自洽检查。
- **未来聚宽对齐约定**：以后如需将国内期货信号部署到聚宽或与聚宽回测对齐，须按
  `quantation-alignment` 流程单独核对聚宽原生 Bar 口径。

## 阶段 6.4a：国内期货连续合约

分频率 `market_bars_{1min,5min,15min,60min,1d}` 在写入时幂等执行
`ALTER TABLE ... ADD COLUMN IF NOT EXISTS open_interest DOUBLE`，允许 NULL。
importer 的该列可选，缺省写 NULL；提供时必须为有限、非负实数或 NULL。
离线构建取桶内按时间排序的最后一根源 Bar 的持仓量，最后值 NULL 时仍为 NULL，
不会回找先前非空值。只读入口不迁移：旧表无该列时读取结果也不含该列。
`price_data_daily`、`price_data_5m`、阶段 5 单表 `market_bars` 的结构与写入契约不变。
原始导入仍拒绝 CONT、MAIN、888、000 等连续/主力代码，只存具体合约。

### 离线换月决定

```bash
python3 -m tools.agent_harness.cli build-roll-schedule --db work/input.duckdb \
  --product-roots CU,AU --start 2026-01-06 --end 2026-01-30 \
  --rule max_oi --confirm-days 1 --forward-only
```

必须显式传库路径，只写该库的 `futures_roll_schedule`，不修改原始 Bar。
`--no-forward-only` 允许切回近月。`confirm_days` 为正整数；默认规则如下：

1. 每个有效 Session t 的决定，只读 t-1 及更早的 Session 收盘。
   新合约须在截至 t-1 的连续 N 个交易 Session 收盘均为最大持仓量，才在 t 开盘切换。
   N 默认 1；当日持仓量交叉不在当日生效。
2. 优先选已登记的 `market_bars_1d`。没有该日频数据集时，选已登记的最细分钟频率，
   取该 Session 的最后一个应有槽位；缺少收盘槽位不能使用更早的报价。
   已登记日频但缺行/NULL 时直接失败，不用分钟源掩盖缺口。
   每个决定 Session、每个合约采用的源表写入 `rule_params.oi_sources`。
3. 持仓量相同按 `contract_month` 升序（近月优先），同月再按 `instrument_id` 升序。
   `forward_only=True` 默认只向严格更远月份切换，领先者回到近月时保留现合约。
4. 品种已注册、未到期的具体合约组成候选全集，必须有 `contract_month`，共享日历。
   不从缺失报价推断尚未上市。决定所需持仓量 NULL、缺 Session、收盘桶不完整均报错，
   指明 `product_root`、Session、合约；批次校验后统一事务写入。
   首次建表时，`max_oi` 和 `max_volume` 取确认窗口中最近一个已完成决策 Session 的领先者作为初始主力。
   仍对整个窗口校验缺失数据，并在 `oi_sources` 或 `volume_sources` 中记录源表。
   后续增量从上一 Session 的 `to_contract` 延续，沿用连续确认、换月方向和到期规则。
   对 `confirm_days > 1` 的旧表从首日重建时，首日合约及 `source_hash` 可能变化。

表每天保存一条决定（无切换也保存），主键 `(product_root, effective_session_id)`：

| 列 | 类型/含义 |
| --- | --- |
| product_root | VARCHAR，品种根 |
| effective_session_id | VARCHAR，生效交易日 YYYY-MM-DD |
| decision_session_id | VARCHAR，最后决定交易日，数据库约束必须早于生效日 |
| from_contract / to_contract | VARCHAR，前一状态/当前合约；初始 from 为 NULL |
| rule / rule_params | VARCHAR / JSON，规则、N、向远月开关、平局规则及逐合约源表 |
| from_open_interest / to_open_interest | DOUBLE，`max_oi` 决定时两个合约的持仓量，初始 from 为 NULL。其他规则保留 NULL |
| source_hash | VARCHAR，决定输入、策略参数和换月状态的 SHA256 |
| version / build_id | BIGINT / VARCHAR，该品种 × Session 的版本和构建身份 |
| code_version / code_version_source | VARCHAR，复用 `utils.code_version.resolve_code_version` |

相同输入不重写，输入变化后版本加一并产生新 build_id。重建较早区间时也重算已保存的
后续决定，避免旧状态残留；源输入或前一合约未变的后续行保留版本与身份。
补充新的未到期合约后须重建所需区间，不能沿用新 Session 缺失的持仓量。

`--rule max_volume` 比较所有候选合约在整个 ETH Session 的成交量。优先采用完整日线，
否则汇总覆盖同一 Session 所有应有槽位的完整日内 Bar。普通换月沿用确认窗口、
方向约束和排序规则。候选合约必须在生效日尚未到期，现合约到期时采用最近已收盘
Session 的有效候选中成交量最高者。

`--rule days_before_expiry` 默认于前月到期前 5 个交易 Session 的开盘切换到下一
未到期合约，距离从到期日或此前最后一个交易日倒数。Python 调用可传
`DaysBeforeExpiry(days=N)`，也可向 `build_roll_schedule(..., rule=...)` 提供自定义
`RollPolicy`。插槽按解析后的策略校验已存的提前交易日参数，策略字符串对应默认值 5。
策略只能通过决定窗口内的已收盘 Session 观察价格、成交量和持仓量。
每个品种只保存一条策略链。更换策略名称须从已保存的首个生效 Session 重建。

### 国内和全球期货插槽

`slots.cn_futures.build_cn_futures_slot` 与 `slots.global_futures.build_global_futures_slot`
各绑定一个品种根、明确的 Session 日期覆盖和已有的换月计划。两者接受
`view='ETH'` 或 `'RTH'`，并读取登记过的日频和日内 Bar。RTH 只投影开合边界与
实体 Bar 一致的 RTH 桶。对同一品种的多个实体合约可在一次请求内读取。

日历网格、信号与执行共用公开时间键。日内键为桶开始时间，日线键为 Session 收盘时间。
日线存储仍使用 Session 开盘时间，`available_at_utc` 独立记录桶结束时间。
信号只采用截至 `as_of_utc` 已收盘的 Bar 和已生效的换月。调整模式为 `none`、
`ratio_back`、`panama_canal`。输出区间结束后、锚点前生效的换月也会回溯调整该区间，
调整采用决定日的实体合约收盘价。执行读取始终返回未复权实体价格，并标记
`concrete_instrument_id`。持仓跨换月时可直接传入该实体 ID。

辅助特征的 `open_interest` 采用最近一个已收盘 Session 的持仓量，允许为覆盖首日回看
区间之前的 Session。
`days_to_expiry` 按 Session 日期计算自然日距离。可交易掩码默认屏蔽到期日及之后的
Session，`exclude_delivery_month=True` 可屏蔽 `contract_month` 指定的整个交割月。
缺少精确到期日的历史合约按到期月最后一日处理。

### 连续视图、调整与标签

`utils.bars.continuous.ContinuousBarSource` 借用连接或只读打开显式库，
`read(product_root, frequency, start, end, view='ETH', *, adjust)` 按每日决定拼接具体合约。
日期界限指交易 Session，UTC 界限指 Bar 开始时点，均含端点；不聚合、不降频回退、
不写回任何表。缺频率、缺决定、所选合约整 Session 无 Bar 抛 `MissingBarDataError`，
消息含 frequency；部分桶仍按原质量规则返回并警告。
`instrument_id` 为品种根，另含 `contract_id`、`session_id`、`is_roll_session`。
切换 Session 的所有行标 True。质量告警按实际合约汇总。同次输入使用同一分桶策略；
国内期货分钟默认策略仍待 6.4b 核对。

`adjust` 必须显式指定，缺失或非法值报错，无默认值：

- `none`：原价拼接。
- `ratio_back_adjust`：以决定日两合约收盘之比 `close_new / close_old` 逐次乘到此前 OHLC。
- `diff_back_adjust`：以决定日两收盘之差 `close_new - close_old` 逐次加到此前 OHLC。

收盘源遵循上述日频优先/分钟收盘规则。只调 open/high/low/close，
volume、money、open_interest、factor 不变。锚定本次请求 end，只使用到 end 已生效的
切换；end 之后的决定、价格与切换不能影响请求内任何值。这与日频 PIT 的端点锚定原则
一致，未授权全历史锚定。回归用增删未来切换证明逐值不变。

`BarReturnLabeler(..., continuous_source=source)` 检测 `contract_id` 后，
按每个信号的起点合约重新读取原始价格，整个前瞻窗口保持该合约；既不使用调整后价格，
也不使用下一合约补洞。原合约窗口内缺 Bar/不完整桶为 `missing_bar`。
缺少原始 source 时拒绝给连续视图打标签。默认仍是 `same_session`；连续入口可显式选
`boundary_policy='cross_session'` 检查跨 Session、跨换月窗口，旧入口不接受此选项。

因子使用 `factor_bridge.continuous_factor_input(source, configuration)`，配置须含
`product_root/frequency/start/end/adjust`。时序 Harness 接受以下配置替代 bars_csv，
只读开库、用同一原始合约标签管线评估，把库文件 SHA256 绑定到结果身份：

```json
{
  "analysis_mode": "time_series",
  "continuous_futures": {
    "db": "work/input.duckdb", "product_root": "CU", "frequency": "5min",
    "start": "2026-01-06", "end": "2026-01-30", "view": "ETH", "adjust": "none"
  },
  "factors_csv": "work/factors.csv", "horizons": [5],
  "boundary_policy": "same_session"
}
```

旧原始具体合约 CSV/FactorBase 入口沿用 `price_adjustment='none'` 元数据契约。
`utils/factor_core/cache.py` 通过显式声明的 `READER_SOURCE_DEPENDENCIES` 清单与
`factor_core/*.py` 源码字节实时计算 SHA-256 缓存身份。

本契约定义阶段 2–5 共用的数据结构与结构校验，入口为
`backtest_and_analysis.time_series`。契约与 CSV 层依赖标准库、NumPy 与 pandas，
日历由 `utils.session_calendar.SessionCalendar`（PMC + 版本化修正）提供。
CSV 读取仅加载调用方指定文件，不执行研究任务、不修改数据库或研究状态。

## 阶段 6.5b：分钟因子值入库（`market_factor_values`，方案 B）

默认存储方案（阶段 6.5a 选定）由模块 [`utils/market_factor/`](../../utils/market_factor/) 实现，采用 **Hive 分区 Parquet + `fcntl.flock` 保护的只追加 JSONL 账本 + DuckDB 只读视图**。零引入 SQLite（遵循 DuckDB-only 约束），零改动日频 `factor_values`、`factor_analysis_results`、`price_data_daily`、`price_data_5m` 及既有 Parquet 导出。

> **POSIX 锁说明**：写入串行锁使用 `fcntl.flock`（`.ledger.lock`），仅支持 POSIX 宿主（macOS / Linux）。只读端（`read_factor_values`、`list_identities`、`create_view`、`verify_store`）不获取写锁，写进程持锁期间读进程可立即无锁读取已提交分片。

### 物理布局与表结构

`MarketFactorValueStore(root)` 必须显式传入 `root` 目录，不设默认路径：

- 分区数据：`parquet_data/factor_id=<factor_id>/frequency=<frequency>/year_month=<YYYY-MM>/part-*.parquet`（ZSTD 压缩，写入前按 `(factor_identity_hash, instrument_id, timestamp_utc)` 排序，默认 `row_group_size=65536`）。
- 身份账本：`identities.jsonl`（只追加，对应 `factor_value_identities`）。
- 批次账本：`batches.jsonl`（只追加，记录 `status='committed'` 批次及其分片清单与 Session 计数）。
- 逻辑列（13 个核心列）：
  - `factor_id`（`VARCHAR NOT NULL`，非空单段安全路径标识）、`factor_identity_hash`（64 位小写 SHA256）、`frequency`（`Frequency.canonical`）、`session_view`（`ETH`/`RTH`）、`instrument_id`、`timestamp_utc`（UTC Bar 开始时间，SQL 类型为 `TIMESTAMP_NS`）、`session_id`（`YYYY-MM-DD`，须与 `SessionCalendar.session_at` 一致）、`factor_value`（`DOUBLE`，允许 `NaN`，严格拒绝 `±inf`）、`source_build_id`（非空）、`calendar_hash`（64 位 SHA256）、`code_version`、`created_at`（UTC 创建时间，SQL 类型为 `TIMESTAMP_NS`）、`batch_id`；视图另含 `year_month`。

### DuckDB SQL 视图升级与时间比较

`market_factor_values` 视图的 `timestamp_utc` 和 `created_at` 均以 `TIMESTAMP_NS` 表示 UTC 时间，空视图也使用这两个类型。DuckDB 1.5.3 的 `TIMESTAMPTZ` 只有微秒精度。`TIMESTAMP_NS` 本身没有时区字段，直接与 `TIMESTAMPTZ` 比较会受会话 `TimeZone` 影响。Python 的 `read_factor_values` 返回带 UTC 时区的 `datetime64[ns, UTC]`，闭区间上下界均按纳秒比较。

升级已有持久视图时，先更新使用旧 `TIMESTAMPTZ` 谓词或连接条件的查询，再以可写连接刷新保存该视图的 DuckDB 文件。传入原因子库根目录和原视图名。刷新以 `CREATE OR REPLACE VIEW` 重新绑定当前已提交分片，可在刷新后使用 `DESCRIBE market_factor_values` 核对类型。Parquet 和账本可原样使用。后续有新批次时，再运行同一刷新调用即可让持久视图看到新增分片。

```python
import duckdb
from utils.market_factor import MarketFactorValueStore

store = MarketFactorValueStore("/path/to/factor-store")
with duckdb.connect("/path/to/views.duckdb") as con:
    store.create_view(con, view_name="market_factor_values")
```

SQL 的比较和连接可统一使用 UTC epoch 纳秒，适用于任意会话时区。

```sql
-- 带时区参数精确到微秒时，绑定含 UTC 偏移的值，例如 2026-01-04T20:30:00-05:00。
SELECT * FROM market_factor_values
WHERE epoch_ns(timestamp_utc) = epoch_ns(CAST(? AS TIMESTAMPTZ));

-- 纳秒参数绑定整数 UTC epoch 纳秒，例如 1767576600000000001。
SELECT * FROM market_factor_values
WHERE epoch_ns(timestamp_utc) = CAST(? AS BIGINT);

-- 行情表的 Bar 起点是 TIMESTAMPTZ，按同一品种和同一时间点连接。
SELECT f.* FROM market_factor_values AS f
JOIN market_bars AS b
  ON f.instrument_id = b.instrument_id
 AND f.frequency = b.frequency
 AND epoch_ns(f.timestamp_utc) = epoch_ns(b.timestamp_utc);
```

闭区间可用 `BETWEEN` 比较同样归一后的两个上下界。固定的 UTC 纳秒时间也可直接使用同类型的字面量，例如 `TIMESTAMP_NS '2026-01-05 01:30:00.000000001'`。现有 Bar 列的微秒精度决定了可精确连接的时刻，整分钟 Bar 只命中整分钟因子键。

### 身份计算与冻结粒度约定

`compute_factor_identity_hash(...)` 对包含以下字段的规范 JSON（`sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False`）取 UTF-8 SHA256（schema `"market_factor_identity.v1"`）：

1. `factor_id`、`factor_class`（全限定名 + MRO/桥接/类源码 `source_sha256`）、`params`（`_get_cache_inputs()` 严格 JSON 参数及辅助 DataFrame 摘要）；
2. `frequency`、`output_frequency`、`session_view`、`analysis_mode`、`bucket_strategy`；
3. `calendar_hash`（单值或逐标的 `{instrument_id: hash}`）与可选 `rth_reference_calendar`；
4. `source_identity`（数据源元信息、`data_version`、`source_build_id`，连续合约另含 `adjust` 与 `roll_build_ids`）；
5. `code_version`（`resolve_code_version()`）。

**冻结粒度约定（6.5b）：**
1. **增量追加时保持身份不变的字段**：只要因子定义（`factor_id`、`factor_class`、`source_sha256`、`params`）、网格参数（`frequency`、`output_frequency`、`session_view`、`analysis_mode`、`bucket_strategy`）、代码版本（`code_version`）、日历区间（`calendar_hash`）与数据源版本（`source_dataset_version` / 显式 `data_version`）保持不变，在 `identity_scope="incremental"` 下按 Session 增量追加新交易日将保持同一 `factor_identity_hash`，同时每行与 `batches.jsonl` 仍忠实记录逐 `(instrument_id, session_id)` 的 `source_build_id`。
2. **上游 `build-bars` 重建导致 `source_build_id` 变化**：
   - 在默认 `identity_scope="exact"` 下，逐 Session `source_build_id` 直接锁入 `factor_identity_hash`，上游重建会自动生成新版本 `factor_identity_hash`（与旧版本在同一 `factor_id` 下共存）。
   - 在 `identity_scope="incremental"` 下，对**已写入的同一 `(instrument_id, session_id)`**，若上游 `source_build_id` 发生变化，写入器以 `strict_source_build_id=True` **拒绝写入**（即使因子数值未变），防止同一身份下静默混入不同构建来源；调用方须以新身份版本重算。
3. **日历区间扩大时的 `calendar_hash` 处理**：`SessionCalendar.calendar_hash` 包含声明区间 `[start, end]`，扩大区间必然改变 `calendar_hash` 并产生新 `factor_identity_hash`。增量追加流水线必须在初始化时固定覆盖整个研究周期的 `SessionCalendar` 区间（如 `XSHG` 默认区间或显式年度/生命周期区间），不得逐日扩大日历边界；若确需扩大区间，按新版本身份处理。

### 写前校验、按位幂等/冲突与发布可见性

- **无 `UPDATE`/`DELETE` 接口**：`MarketFactorValueStore` 仅暴露 `append_factor_values(...) -> FactorWriteReceipt`，不提供任何 `update`/`delete`/`overwrite` 接口。
- **写前校验**：单批只允许唯一 `(factor_identity_hash, factor_id, frequency, session_view)`；批内主键 `(factor_identity_hash, instrument_id, timestamp_utc)` 重复即拒绝（`DuplicateKeyError`）；`±inf`、naive 或非 UTC 时间戳、非法频率/视图均拒绝；每次非空写入均强制传入 `calendar`（CLI 强制 `--calendar`），逐条校验 `session_id == SessionCalendar.session_at(timestamp_utc, session_view).session_date`；首次登记的 `factor_identity_hash` 必须附带可复核的 `identity_record`（对 `identity_payload_json` 规范 JSON 重算 SHA256 与 `factor_identity_hash` 一致），缺失或校验不通过即拒绝，绝不写入占位身份。
- **浮点按位比较与 DuckDB `NaN`/`NULL` 归一**：`canonical_float_bits` 将所有 `NaN`/`NULL` 统一映射为规范缺失哨兵（`0x7FF8000000000000`），将 `-0.0` 规范为 `+0.0`，并对 `1-ULP` 差异严格敏感；幂等与冲突检测严格按逻辑主键 `(factor_identity_hash, instrument_id, timestamp_utc)` 对齐（按时间戳范围/分区扫描候选分片，不以 `session_id` 集合交集跳过冲突检查）；DuckDB SQL 对比同步使用 `sql_canonical_float`（`NULLIF(..., CAST('nan' AS DOUBLE))`）。同身份同值重写入为纯 no-op（`inserted=0`）；任意键发生值冲突（含 `1-ULP`、`NaN`↔有限数）整批拒绝（`FactorValueConflictError`，含 `factor_id`、`factor_identity_hash`、`conflict_count` 及至多 5 条示例），异常路径同步清理本次未入账的目标分片，零部分写入。
- **原子发布与只读可见性**：数据先写入 `.staging-*`，再 `os.replace` 进入 `parquet_data/`，随后在 `LOCK_EX` 下依次追加 `identities.jsonl` 与 `batches.jsonl` 提交记录（若账本末尾存在未以换行结束的半行，读端视为尚未提交并照常返回已提交行，后续写入在持锁下截断该未提交尾残余后继续追加，中段损坏行仍直接报错）。`read_factor_values` 与 `create_view` **只读取 `batches.jsonl` 中已提交的分片路径列表**（使用 `hive_types={'factor_id': 'VARCHAR', 'frequency': 'VARCHAR', 'year_month': 'VARCHAR'}`），绝不通配扫描未提交分片或 `.staging-*`。只按 `factor_identity_hash` 查询时，先通过账本反查 `(factor_id, frequency)` 并注入分区过滤条件，仅扫描目标分区。`verify_store()` 只读核对账本与磁盘分片，报告任何未提交分片、`.staging` 残留、缺片、行数不一致、未登记身份或损坏/未换行残留账本行。
- **FactorBase 无侵入集成**：`save_bar_factor_values(factor, store, ...)` 不改动 `utils/factor_base.py`。不假定 `factor.market_bars.attrs['build_ids']` 存在，优先读显式入参，其次 `attrs`，否则主动只读查询 `bar_build_log` / `bar_catalog.build_id`；均不可得时明确报错，绝不静默写空串。
- **后续月度分片合并接口约束**：若后续增加已封闭月份碎分片压缩合并，只能读取同 `(factor_id, frequency, year_month)` 下已提交分片生成合并后新分片并原子更新账本记录，不得改变任何逻辑行内容或覆盖/丢失批审计记录（6.5b 不实施合并）。

### CLI 入口

```bash
python3 -m tools.agent_harness.cli write-factor-values --factor-values-store work/store \
  --input work/factors.csv --factor-id alpha_001 --frequency 15min \
  --analysis-mode time_series --bucket-strategy segment_anchored --calendar XSHG \
  --calendar-start 2026-01-05 --calendar-end 2026-01-05 --source-build-id build-1
python3 -m tools.agent_harness.cli read-factor-values --factor-values-store work/store \
  --factor-identity-hash <sha256> --list-identities
python3 -m tools.agent_harness.cli verify-factor-values --factor-values-store work/store
```

三者均强制传 `--factor-values-store <dir>`，支持 `--dry-run` / `--json-out`，遵循 `EVAL_POLICY.md` 退出码（`0` 成功/dry-run，`2` 前置校验失败，`3` 执行失败，`4` 冲突拒绝或 `verify_store()` 校验未通过）。

## MarketSlot 与因子值仓库

`time-series-analysis` 和 `single-factor-analysis` 可以用同一份 JSON 按 Slot 配置评测。
`slot` 或 `slot_config` 接受内联 SlotConfig 对象或 YAML/JSON 路径，
`--slot` 接受配置路径。使用 `slot_id` 或 `--slot-id` 可以核验实例 ID。
仅指定 `jq_ashare_local` ID 时采用该原生 Slot 的默认配置。
原生 Slot 通过 `slot_db` 打开只读行情快照。声明式 Slot 的相对源路径基于 SlotConfig 文件
所在目录，内联配置可用 `slot_base_dir` 指定基准目录。

同时设置 `factor_store_root`、`factor_id`、`frequency`、`start_date`、
`end_date` 和 `analysis_mode`。日期是含首尾的 Session 标签，`frequency` 缺省为
`1d`，可评测周期取决于 Slot 提供的数据。`instruments` 可收窄到指定标的。
存在同一 Slot、周期及因子 ID 的多个已登记身份时，需提供 `factor_identity_hash`。
因子值的配置哈希、日历和 UTC 键须与 Slot 一致。配置可通过
`entry_offset_bars`、`execution_profile` 和 `apply_tradability_mask`
指定执行偏移、覆盖配置及是否启用可交易性屏蔽。评测价格受请求日期边界约束。
Slot 模式支持 `--results-db` 持久化，`read-bar-evaluations --slot-id <id>` 按已发布的 Slot 过滤。
`jq_ashare_local` 的日频评测沿用价格表的历史静态复权价，保留成交端点，PIT 信号视图的 `factor` 独立处理。
缺省 `entry_offset_bars` 为 1，可以显式设置为 0。日频截面摘要在
`splits.<split>.turnover.1d` 提供交易日收盘 UTC、分位编号及逐日分位换手率。
