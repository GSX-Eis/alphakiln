# 自定义市场 slot.yaml 接入与 DeployTarget 导出指南

[English](CUSTOM_MARKET_AND_DEPLOY_GUIDE.en.md) · 简体中文

## 声明并导入行情

以 [Crypto 24/7 样例](../examples/declarative_crypto/slot.yaml) 为起点（导入 MarketDB 时参照 [import_slot.yaml](../examples/declarative_crypto/import_slot.yaml) 与 [market_db.yaml](../examples/declarative_crypto/market_db.yaml)）。
相对路径按配置文件目录解析。配置应覆盖研究所需 Session 和标的，
并声明时间戳口径和数据版本。

~~~yaml
schema_version: 1
slot_id: crypto_example
market_domain: custom:crypto
calendar:
  provider: custom_sessions
  options:
    calendar_id: crypto_utc
    start: "2026-01-03"
    end: "2026-01-31"
    custom_sessions:
      timezone: UTC
      weekdays: [0, 1, 2, 3, 4, 5, 6]
      segments:
        - {open: "00:00", close: "00:00", open_day_offset: 0, close_day_offset: 1}
bar_feed:
  provider: csv_files
  options:
    paths: [bars.csv]
    exchange: SPOT
    frequency: 1h
    timestamp_anchor: bar_end
    source_timezone: UTC
    volume_mode: interval
    data_version: sample-v1
    column_mapping: {symbol: instrument_id, time: timestamp, open: open, high: high, low: low, close: close, volume: volume}
universe:
  provider: static
  options:
    instruments:
      BTC-USD.SPOT: {asset_class: crypto, currency: USD}
      ETH-USD.SPOT: {asset_class: crypto, currency: USD}
    universes:
      spot: [BTC-USD.SPOT, ETH-USD.SPOT]
aux_features: {provider: none}
microstructure: {provider: open}
execution_profile:
  entry_price_field: open
  exit_price_field: close
  min_entry_offset_bars: 1
  exit_adjustment: 0
  return_unit: decimal
  gap_rule: endpoints_only
  boundary_policy: cross_session
  allow_short: true
~~~

准备包含配置列名的本地 `bars.csv`（使用带交易所后缀的 `BTC-USD.SPOT` 等标识）。以下为**仓库根目录直接可复制运行**的内置样例三步流程（初始化 MarketDB → 导入并派生 `2h` Bar → Python 读取 Slot）：

~~~sh
mkdir -p work
python3 -m tools.agent_harness.cli market-db init \
  --profile examples/declarative_crypto/market_db.yaml --db work/crypto-bars.duckdb
python3 -m tools.agent_harness.cli import-bars \
  --manifest examples/declarative_crypto/import_slot.yaml \
  --db work/crypto-bars.duckdb --derive 2h
~~~

~~~python
import pandas as pd
from slots import build_slot_from_config
from utils.time_axis import Frequency

slot = build_slot_from_config("examples/declarative_crypto/import_slot.yaml")
bars = slot.bar_feed.read_execution_bars(
    ["BTC-USD.SPOT"], Frequency.parse("1h"),
    start_utc=pd.Timestamp("2026-01-03T00:00:00Z"),
    end_utc=pd.Timestamp("2026-01-03T03:00:00Z"),
)
~~~

若改用上方自定义模板，将配置和行情分别保存为 `work/my_crypto/slot.yaml` 与 `work/my_crypto/bars.csv`（完整评测和合成需覆盖多个 Session 的行情及有效因子值），并将 `--manifest` 指向 `work/my_crypto/slot.yaml`、`build_slot_from_config("work/my_crypto/slot.yaml")` 即可。

检查导入返回的覆盖和缺口计数。声明式 Slot 按自身的 `bar_feed` 读取输入。
导入的 DuckDB 可以用于审计。若希望 Slot 从 DuckDB 取数，在配置中显式选择
`duckdb_table` 数据源并声明路径和表。

## 计算、评测与合成

将现有 `FactorBase` 子类绑定到同一 Slot，然后写入方案 B 存储。示例中的
`Momentum` 和 `Reversal` 代表项目中已实现的两个因子类。

~~~python
from slots import build_slot_from_config
from utils.market_factor import MarketFactorValueStore

slot = build_slot_from_config("work/my_crypto/slot.yaml")
store = MarketFactorValueStore("work/crypto-factors")
for factor_type, name in [(Momentum, "momentum"), (Reversal, "reversal")]:
    factor = factor_type(
        None, name, "2026-01-03", "2026-01-31", slot=slot,
        stock_pool=["BTC-USD.SPOT", "ETH-USD.SPOT"], data_frequency="1h",
        analysis_mode="time_series",
    )
    print(factor.save_bar_factor_values(store).factor_identity_hash)
~~~

在 `evaluation.json` 设置相同的 Slot、日期和因子身份。时间序列模式按标的
评测。截面模式要求每个信号时刻覆盖足够的可用标的。

~~~json
{
  "slot_config": "work/my_crypto/slot.yaml",
  "slot_id": "crypto_example",
  "factor_store_root": "work/crypto-factors",
  "factor_id": "momentum",
  "start_date": "2026-01-03",
  "end_date": "2026-01-31",
  "frequency": "1h",
  "analysis_mode": "time_series",
  "horizons": [1, 6],
  "n_quantiles": 2
}
~~~

~~~sh
python3 -m tools.agent_harness.cli time-series-analysis \
  --config evaluation.json --output-dir work/crypto-evaluation
~~~

存在多个已登记身份时，评测用 `factor_identity_hash` 固定选择。检查
`bar_evaluation.v2` 的有效计数、剔除原因和统计量，再配置合成。
以下 `synthesis.json` 使用同一日期范围和两个因子。

~~~json
{
  "analysis_period": {"start_date": "2026-01-03", "end_date": "2026-01-31"},
  "factor_groups": {"all": {"factors": ["momentum", "reversal"]}},
  "synthesis_methods": {
    "mix": {"method": "weighted_sum", "factor_group": "all",
            "weights": {"momentum": 0.7, "reversal": 0.3},
            "preprocess": {"ALL": "raw_zscore"}}
  },
  "performance_evaluation": {
    "top_k_strategy": {"enabled": true, "top_k": 1, "holding_period": 6, "rebalance_freq": "bar"}
  },
  "output_settings": {"composite_factor_prefix": "crypto"}
}
~~~

~~~sh
python3 -m tools.agent_harness.cli factor-synthesis \
  --config synthesis.json --slot-config work/my_crypto/slot.yaml --slot-id crypto_example \
  --factor-values-store work/crypto-factors --frequency 1h --run-id crypto
~~~

从成功结果的 `metrics.strategy_bundle.bundle_dir` 取得 bundle 路径。
若配置生成多个候选，从 `metrics.strategy_bundles` 按评测和试验身份选择。
检查 VectorBT 交易数、净值和回测收益，以及 bundle 中锁定的因子身份和执行配置。

## 导出信号

`target_positions` 包含调仓决策时间 `timestamp_utc`、对应 `session_id`、
`instrument_id` 和 `target_weight`，以 Parquet 或 JSONL 提供。需要按当前
持仓计算首期差额时，传入 `--current-positions`，内容为标的到当前权重的
JSON 对象。若 bundle 已绑定目标仓位文件，可省略 `--target-positions`。

从 VectorBT 调仓审计生成开盘仓位时，使用 `target_instructions.csv` 的
`decision_target_weight`。该字段用指令金额除以执行前按开盘价标记的模拟组合净值，
缺少在仓标的的开盘价或净值无效时留空。旧字段 `target_weight` 用于收盘估值诊断。
导出时间使用执行 Bar 的 UTC 开盘时间，跨夜期货使用所属 Session 的开盘时间。

~~~sh
python3 -m tools.agent_harness.cli export-strategy --target signal_export \
  --bundle-dir "$BUNDLE" --output-dir work/signal-candidate --target-positions positions.parquet

python3 -m tools.agent_harness.cli verify-target-alignment --target signal_export \
  --bundle-dir "$BUNDLE" --artifact-dir work/signal-candidate --reference-positions positions.parquet
~~~

用 `deploy_manifest.json` 核对仓位 Parquet、JSONL 和 `trade_orders.jsonl` 的
SHA-256。提供参考仓位可额外比较目标权重。
两条 Harness 命令均输出 `execution_result.v1`。在 `metrics.deploy_manifest`
查看导出清单，在 `metrics.alignment_report` 查看核验项和差异。

### `signal_export.v2` 市场库身份导出

导出和校验 `signal_export.v2`（含 `market_identity` 四字段：`db_id`、`profile_hash`、
`calendar_hash`、`slot_id`）时，必须同时传入 `--market-db <db_id>`（来自
`QUANT_DATA_BINDINGS.market_dbs`）和 `--slot` / `--slot-config`：

~~~sh
python3 -m tools.agent_harness.cli export-strategy --target signal_export \
  --bundle-dir "$BUNDLE" --output-dir work/signal-candidate \
  --target-positions positions.parquet --market-db cn_futures_v1 --slot path/to/slot.yaml

python3 -m tools.agent_harness.cli verify-target-alignment --target signal_export \
  --bundle-dir "$BUNDLE" --artifact-dir work/signal-candidate \
  --market-db cn_futures_v1 --slot path/to/slot.yaml
~~~

只提供其中一个参数、目标 `db_id` 不存在或 slot 配置无法加载时会 fail-closed 报错，
不降级为 v1。两个参数均省略时保持历史 `signal_export.v1` 兼容默认行为；外部回测入口
`backtest` 仅接收 `signal_export.v2`，遇到 v1 包需按上述参数重新导出。

## 导出聚宽候选

用 A 股 `jq_ashare_local` 的独立 `weighted_sum` bundle，且执行配置仅做多。
因子源和特征必须能映射到当前聚宽离线编译契约。必要时可为导出重复指定
`--factor-file` 并提供 `--requirements` JSON。

~~~sh
python3 -m tools.agent_harness.cli export-strategy --target jq_cloud \
  --bundle-dir "$ASHARE_BUNDLE" --output-dir work/jq-candidate

python3 -m tools.agent_harness.cli verify-target-alignment --target jq_cloud \
  --bundle-dir "$ASHARE_BUNDLE" --artifact-dir work/jq-candidate \
  --trusted-manifest-hash "$TRUSTED_MANIFEST_HASH" \
  --replay-inputs replay.json --reference-factors factors.parquet --reference-positions weights.json
~~~

`replay.json` 包含 `stocks`、ISO `asof` 和按聚宽周期代码索引的
`bars_by_frequency`（例如 `daily` 对应含 `date`、`code` 和所需行情列的记录数组）。
参考因子 Parquet 按标的代码索引，每个因子占一列。
`TRUSTED_MANIFEST_HASH` 取自本地可信编译的导出结果
`metrics.deploy_manifest.manifest_hash`。把该值单独保存在可信运行记录中，
再用于核验收到的候选目录。候选目录内的副本只用于校验文件完整性。
虚拟重放会执行已认证的候选 Python，编译时应只选可信的因子源码。
`weights.json` 是标的代码到目标权重的对象。结果给出候选语法、加载、
运行预算和虚拟云端因子与持仓检查。核验后由人工复核交接。

## 方案 A1 双轨回测后端选择指南

从 `signal_export.v2` 进入正式回测（`python3 -m tools.agent_harness.cli backtest`）时，AlphaKiln 采用 **方案 A1 双轨架构**，各后端职责清晰且按能力矩阵 fail-closed 校验，绝不静默降级：

| 后端 (`--backend`) | 定位与运行时 | 适用市场与能力边界 | 典型配置 / 入口 |
| --- | --- | --- | --- |
| `vectorbt_native` | 内置向量化引擎（无隔离环境依赖） | A 股 / 美股 ETF 等常规日频/Bar 组合研究与快速回测 | 默认非期货/无显式规则路由 |
| `nautilus` | `nautilus_trader==1.231.0`（独立 Python 3.12 锁文件子进程，见 `tools/backtest_backends/nautilus/pyproject.toml`；当前适配层使用 `NETTING` + `MARGIN` 账户语义） | 国内期货（`FuturesContract`、平今、涨跌停、保证金）、CME 期货、加密现货（`CurrencyPair` 分数手 `qty_step`）、加密交割期货（`CryptoFuture` 分数手）、股票（`Equity`）、多 Venue 隔离（`venue_capitals`）与流式 L2 撮合；支持 `--strategy-ref` 与 `--strategy-params`（不支持线性永续资金费、逐仓隔离钱包或标记价 MMR 强平） | 先运行 `backend-env sync nautilus`，再运行 `backtest --backend nautilus` |
| `crypto_perp_native` | AlphaKiln 原生确定性线性永续引擎（`tools/backtest_backends/crypto_perp_native/`） | USDT 本位线性永续（`linear_perp`），支持两种运行模式：① **声明式目标权重模式**：1h/4h/8h 标记价资金费（`funding_rates`）、逐仓/全仓标记价 MMR 强平（强制要求 `mark_and_index_bars`）、因果 L2 盘口定量（`l2_reference_price`，不读 `bars.open`）、常规单附加压测滑点（`slippage_overrides`）与多 Venue 资金隔离（`venue_capitals`）；② **`--strategy-ref` 事件驱动模式**：只读因果 `PerpContext`、`pit_events`、`schedule_timer`、可选 IOC `limit_price` 与 `on_liquidation` 回调（内置合成参考策略 `multi_event_hedge:MultiEventHedgeStrategy`） | 在 `--config` 中声明 `backtest.rules_path` 并运行 `backtest --backend crypto_perp_native --config ...`（事件驱动模式追加 `--strategy-ref multi_event_hedge:MultiEventHedgeStrategy --strategy-params ...`） |
| 外部导入 `execution_record.v2` | 自有仿真器或纯链上 DeFi 执行器直出 5 表账本 | 任何未内置的外部撮合或纯链上策略（如将链上 Gas 写入 `cashflows(kind="gas")`），需具备同源 `signal_export.v2`、对应快照、可只读解析的匹配 MarketDB 及可信正数 `initial_capital`，统一交由 `tools.backtest_backends.importer.import_execution_record` 做来源哈希、撮合价格/L2 VWAP、持仓连续性、现金守恒与 I5 目标权重核验 | `write_execution_record(...)` + `import_execution_record(..., signal_pack=..., snapshot_manifest=..., market_db=..., options=ImportVerificationOptions(initial_capital=...))` |
| `vnpy` | 静态注册占位（`implemented=False`） | 调用时 fail-closed 抛 `BackendNotImplementedError`，不自动回退到其他引擎 | — |

在 `crypto_perp_native` 中，IOC 订单的 `limit_price` 约束加滑点前的原始可成交报价。引擎对符合限价的报价另加滑点，因此最终买入价可能高于限价，卖出价可能低于限价。

### 3 级确定性后端路由与 Fail-Closed 边界

`backtest` 子命令按以下优先级解析后端（`tools/agent_harness/handlers/backtest.py`）：

1. **显式指定**：CLI `--backend`（或配置 `backtest.backend`）优先，随即按 Slot、标的与 `execution_rules.v1` 执行能力校验，不匹配即 fail-closed 报错；
2. **声明式规则路由**：未显式指定 `--backend` 但提供 `backtest.rules_path`（`execution_rules.v1`）时，若涉及 `linear_perp` 且启用 `funding_rate` / `isolated_cross_mmr` / `mark_price` 则路由至 `crypto_perp_native`，否则校验并路由至 `nautilus`；
3. **默认兜底**：未提供显式规则时，国内期货 Slot 路由至 `nautilus`，其余默认 `vectorbt_native`。

**3 项 Fail-Closed 契约预留**：币本位反向永续（`instrument_kind="inverse_perp"` / `pnl_model="inverse"`）与期权（`instrument_kind="option"`）在 `utils/slots/contracts.py` 与各回测引擎中显式拒收；纯链上 DeFi 仅通过外部导入标准 `execution_record.v2` 接入。

~~~yaml
# work/my_perp/backtest.yaml（显式绑定执行规则与所需辅助快照表）
backtest:
  rules_path: config/markets/crypto_binance_um_perp/rules.yaml
  aux_tables:
    mark_and_index_bars: mark_and_index_bars
    funding_rates: funding_rates
~~~

> 注意：必须通过 `--config` 传入包含 `backtest.rules_path` 的配置文件；省略 `--config` 时 `_load_explicit_rules` 返回 `None`，将回退到默认零费率且跳过 `settlement_hours` 资金费时段过滤。此外，`crypto_perp_native` 强制要求快照含 `mark_and_index_bars`（当 `backtest.aux_tables` 未显式指定时，若匹配 MarketDB 存在同名主表会自动发现；启用资金费或 `fill_model.kind="l2_orderbook"` 时需同步准备 `funding_rates` / `orderbook_l2`）。

~~~sh
# 1. 首次使用 Nautilus 后端前同步独立 Python 3.12 锁文件环境
python3 -m tools.agent_harness.cli backend-env sync nautilus

# 2. 对 v2 信号包执行声明式永续回测（显式传入 --config 加载 rules_path 与辅助表）
python3 -m tools.agent_harness.cli backtest \
  --bundle work/signal-candidate \
  --backend crypto_perp_native \
  --config work/my_perp/backtest.yaml \
  --slot work/my_perp/slot.yaml \
  --initial-capital 10000

# 3. 使用内置合成多事件参考策略运行 crypto_perp_native 事件驱动回测（要求 fill_model=l2_orderbook）
python3 -m tools.agent_harness.cli backtest \
  --bundle work/signal-candidate \
  --backend crypto_perp_native \
  --strategy-ref multi_event_hedge:MultiEventHedgeStrategy \
  --strategy-params work/my_perp/strategy_params.json \
  --config work/my_perp/backtest.yaml \
  --slot work/my_perp/slot.yaml \
  --initial-capital 12000
~~~

### 外部策略白名单授权、L2 滑点口径与外盘输出精准保护

- **跨引擎共享策略加载与权限收敛（`tools/backtest_backends/strategy_loader.py`）**：
  - 默认仅允许加载仓内内置策略目录（`tools/backtest_backends/nautilus/strategies/` 与 `tools/backtest_backends/crypto_perp_native/strategies/`）；
  - 外部策略根目录**只能由操作者环境变量 `ALPHAKILN_STRATEGY_ROOTS`**（按系统路径分隔符分隔）授权；任务配置 `backtest.allowed_strategy_roots` **只能缩小允许范围、严禁提权扩权**（出现未在环境变量授权内的根直接 fail-closed 拒收）；
  - 低信任入口（如 `tools/_mcp_worker.py` / MCP Server）强制硬关闭外部策略加载（仅允许仓内内置策略）；
  - 全程通过纯词法归一化 + `dir_fd`（`O_DIRECTORY | O_NOFOLLOW`）防符号链接逃逸，仅执行与 `run_key` / `record.json` 绑定的同源 SHA-256 字节，并将外部策略路径与诊断信息从公开产物中脱敏。
- **`l2_reference_price`、`slippage_overrides` 与事件模式 I5 口径**：
  - `backtest.l2_reference_price`（`"bbo_directional"` 默认或 `"mid"`）决定 `crypto_perp_native` + `l2_orderbook` 模式下的因果预下单定量参考价（彻底不读 `bars.open`）；
  - `backtest.slippage_overrides`（仅支持 `crypto_perp_native`）支持按合约或 `(contract_id, side)` 叠加附加 L2 压测滑点，优先级固定为 **`(contract_id, side) > contract_id > 全局 slippage_rate`**；**仅作用于常规策略单，对 `liq-close-*` 强平单豁免**（强平单独立收取 `liquidation_fee_rate`），且 `costs.slippage` 仅为备忘列绝不二次扣减；
  - `crypto_perp_native --strategy-ref` 事件驱动模式要求 `fill_model="l2_orderbook"` 及完整 `orderbook_l2` / `mark_and_index_bars` 覆盖；导入器的目标权重 I5 对账在该模式下显式标为 `status="not_applicable"`（`max_abs_deviation=None`，绝不伪造 `0.0`），若同时配置 `backtest.gate.max_abs_weight_deviation` 将在预检阶段 fail-closed 拒收（五项结构/账本守恒与 CB-5 强平核验仍 100% 执行）。
- **外盘输出精准保护（`utils/protected_paths.py`）**：
  - 精确禁止直接写入或清理文件系统根（`/`）及外部卷挂载根（如 `/Volumes` 与一级卷根），但**放行外部卷下的合法可写子目录**；
  - 对仓内只读目录、`QUANT_DATA_BINDINGS` 绑定数据库及 sidecar（`.wal`/`.shm`/`.tmp`/`.journal`）、当次输入（`--market-db`/`--bundle`/配置/规则/策略源码与参数）以及环境变量 **`QUANT_PROTECTED_READONLY_ROOTS`**（向后兼容 **`QUANT_PROTECTED_ROOTS`**）声明的只读根执行双向重叠与 `dir_fd` 锚定防覆写保护。

如需评估单钱包下不同资金规模的 `qty_step` 离散化、`min_notional` 拒单与 L2 冲击，调用 `tools.agent_harness.handlers.backtest_batch.run_capital_batch(...)` 按资金档位独立批跑（严禁线性缩放净值曲线；因 `run_capital_batch` 按档位覆写 `initial_capital`，显式多 Venue `venue_capitals` 配置应通过独立 `backtest` 调用验证）。

## `execution_record.v1 -> v2` 迁移指南

### 1. `v1` 退役策略（Fail-Closed，不向后兼容）

`execution_record.v1` 已正式退役。`utils/contracts/execution_record.py` 在读取或校验任何 `schema_version: "execution_record.v1"` 产物（或缺少 `cashflows` 表的目录）时，会立即抛出 `RetiredExecutionRecordError`（`ExecutionRecordError` 子类）并拒绝导入。历史 `v1` 产物不可自动升级，需按 `execution_record.v2` 重新生成。

### 2. `record.json` 与 5 表 PyArrow Schema

`execution_record.v2` 目录由 `record.json` 与 **5 张必选 Parquet 表**组成（即使策略无任何资金费/分红/强平现金流，也必须写出合法 0 行 `cashflows.parquet`，可用 `utils.contracts.execution_record.empty_cashflows_table()` 生成）：

- **`record.json`**：`schema_version` 固定为 `"execution_record.v2"`；必填 `bundle_hash`、`signal_file_sha256`、`snapshot_manifest_sha256`、`backend_id`（`vectorbt_native` / `nautilus` / `vnpy` / `crypto_perp_native`）、`backend_version`、`backend_config_sha256` 及 `tables`（5 张表各自的相对文件名 `file` 与 64 位 `sha256`）；可选 `strategy_source_sha256`、`strategy_params_sha256`、`periods_per_year`（正有限浮点数，如 `252.0` / `365.0`）与 `calendar_id`。

| 表名 | 主键 / 顺序约束 | 必选列与类型（PyArrow） |
| --- | --- | --- |
| `fills.parquet` | `fill_id` 非空唯一；`timestamp_utc` 单调非减 | `fill_id: string`, `timestamp_utc: timestamp[ns, tz=UTC]`, `instrument_id: string`, `side: string` (`BUY`/`SELL`), `qty: float64`, `price: float64`, `multiplier: float64 (>0)`, `fee: float64`, 可空 `leg_id: string`, `spread_group_id: string` |
| `daily_positions.parquet` | `(session_date, instrument_id)` 唯一；`session_date` 单调非减 | `session_date: string (YYYY-MM-DD)`, `instrument_id: string`, `qty: float64`（与 `fills.qty` 同单位） |
| `equity.parquet` | `timestamp_utc` 严格递增唯一；`session_date` 单调非减 | `timestamp_utc: timestamp[ns, tz=UTC]`, `session_date: string`, `equity: float64`, `pnl: float64` |
| `costs.parquet` | `session_date` 唯一单调非减 | `session_date: string`, `commission: float64`, `slippage: float64`（仅作归因备忘列）, `other: float64`（同 Session 与 `cashflows` 严格互斥） |
| `cashflows.parquet` | `cashflow_id` 非空唯一；`timestamp_utc` / `session_date` 单调非减 | `cashflow_id: string`, `timestamp_utc: timestamp[ns, tz=UTC]`, `session_date: string`, 可空 `instrument_id: string`, 可空 `venue: string`, `kind: string ∈ {funding, dividend, borrow_fee, gas, liquidation, interest, other}`, `amount: float64`, `currency: string`, `fx_rate_to_base: float64 (>0)` |

### 3. 现金守恒公式与导入验真口径（`tools/backtest_backends/importer.py`）

`import_execution_record` 在 `_check_equity_mtm` 中对每个交易 Session $s$ 独立复算毛盈亏、净盈亏与期末权益：

$$\text{gross\_pnl}_s = \sum_{i \in \text{held}} q_{i, s-1}\,(P_{i,s} - P_{i,s-1})\,M_i + \sum_{f \in \text{fills}_s} q_f^{\text{signed}}\,(P_{f,s} - P_f)\,M_f$$

$$\text{net\_pnl}_s = \text{gross\_pnl}_s - \sum_{f \in \text{fills}_s} \text{fee}_f - \text{costs.other}_s + \sum_{c \in \text{cashflows}_s} \text{amount}_c \cdot \text{fx\_rate\_to\_base}_c$$

$$E_s = E_0 + \sum_{k \le s} \text{net\_pnl}_k$$

关键变更与防漂移护栏：

1. **移除滑点双扣**：成交价 $P_f$ 已包含滑点影响，`costs.slippage` 仅为归因备忘列，**不再从 $\text{net\_pnl}_s$ 二次扣除**。
2. **`costs.other` 与 `cashflows` 严格互斥**：同一 `session_date` 上若存在非零 `costs.other` 且同时存在 `cashflows` 记录，导入器 fail-closed 拒收；新 writer 应将资金费、分红、借券费、强平费、Gas 等统一记入 `cashflows` 并令 `costs.other = 0.0`。
3. **同币种与无损累计**：当前导入器对 `cashflows.currency != base_currency` 或 `fx_rate_to_base != 1.0` 执行 fail-closed；累计净值使用 `math.fsum` 从 $E_0$ 逐日累加，防止大本金跨 Session 浮点 ULP 漂移。
4. **分口径容差**：余额核对容差严格按浮点 ULP 计算 $\text{bal\_tol} = \max(\text{equity\_atol},\; 4 \cdot \max(\text{ulp}(E_{s-1}), \text{ulp}(E_s)))$（不使用粗粒度 `rel_tol * equity`）；日度 `pnl` 与 `costs.commission` 仅按增量/费用本身量级应用 `equity_rtol`。
5. **双向完整性与因果时钟**：对资金费（`funding_rates`）和强平费（`liq-*` 成交与 `cashflows(kind="liquidation")`）执行双向 1-to-1 完整性与金额校验，并按 `bar_open` / `bar_close` / `l2_orderbook` 因果撮合时钟与午夜半开归属校验每笔成交和 I5 目标权重偏差。

### 4. 从 `v1` 迁移到 `v2` 与外部导入验真的操作清单

1. 准备完整验真前置输入：同源 `signal_export.v2` 信号包（`signal_pack`）、基于该信号包与匹配 Slot 导出的只读 Parquet 快照（`snapshot_manifest`，通过 `export_backtest_snapshot` 生成）、可只读解析的匹配 `MarketDB`（直接向 `market_db` 传入匹配的 DuckDB 文件路径，或通过 `data_bindings["market_dbs"]` 绑定显式 `market_db` / 默认取自 `signal_pack` 的 `db_id`；`slot` 仅用于提供日历与核验身份，**不可替代** MarketDB 路径或 `market_dbs` 绑定），以及可信正有限值 **`initial_capital`**（省略 `initial_capital` 会以 `equity_mismatch` fail-closed 拒收）；
2. 将 writer 切换为 `utils.contracts.execution_record.write_execution_record(...)`，传入 `cashflows`（无现金流策略传 `None` 或 `empty_cashflows_table()`）并按需写入 `periods_per_year` 与 `calendar_id`；
3. 确认滑点仅体现在 `fills.price` 与备忘列 `costs.slippage` 中，未在 `equity` / `pnl` 中重复扣除；并将原塞入 `costs.other` 的分红、资金费、强平费、Gas 等拆分迁移至 `cashflows.parquet`（对应 `kind`），同日 `costs.other` 置为 `0.0`；
4. 调用 `import_execution_record(..., options=ImportVerificationOptions(...))` 完成验收，确认 `record_schema`、`provenance_mismatch`、`fill_outside_bar_range`、`position_continuity`、`equity_mismatch` 五项检查全部通过。验证配置统一通过冻结数据类 `ImportVerificationOptions` 传入；若账本使用 L2 撮合或标记价估值，必须在 `options` 中显式设置匹配的 `fill_model`（`"bar"` / `"bar_open"` / `"bar_close"` / `"l2_orderbook"`）与 `valuation_price_source`（`"bar_close"` / `"mark_price"`）（以及按需设置 `carry_model_kind`、`funding_settlement_hours`、`liquidation_fee_rate`、`venue_capitals`）：

~~~python
from tools.backtest_backends.importer import ImportVerificationOptions, import_execution_record

result = import_execution_record(
    "work/external_record_v2",
    signal_pack="work/signal-candidate",
    snapshot_manifest="work/snapshot_run/job/snapshot/manifest.json",
    market_db="crypto_binance_um_perp_v1",
    data_bindings={"market_dbs": {"crypto_binance_um_perp_v1": "work/perp.duckdb"}},
    slot=slot,
    options=ImportVerificationOptions(
        initial_capital=10_000.0,
        fill_model="bar_open",               # L2 账本传 "l2_orderbook"，收盘撮合传 "bar_close"
        valuation_price_source="mark_price",  # 常规 bar 估值传 "bar_close"
    ),
)
assert result.ok, (result.failed_check_id, result.error)
~~~
