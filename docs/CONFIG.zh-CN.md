# single-factor-analysis 配置参考

[English](CONFIG.md) · 简体中文

命令：

```bash
alphakiln single-factor-analysis --config config/demo.json --output-dir outputs/my-analysis
```

配置采用 UTF-8 JSON 对象。相对 `--config` 路径从当前工作目录解析；配置内所有路径相对该配置文件所在目录解析。绝对路径保持其含义。

## 必填键

| 键 | 类型与含义 |
| --- | --- |
| `input_csv` | 非空字符串，日频行情 CSV；必含 `date`、`stock_code`、`close` |
| `factor_file` | 非空字符串，可信 Python 因子文件路径 |
| `factor_class` | 非空字符串，精确选择一个因子类 |
| `calendar_file` 或 `calendar_duckdb_path` | 必须且只能设置其中一个有效路径。前者为含 `sessions`、`start_date`、`end_date`、`calendar_id` 的日历 JSON；后者为已导入的交易日历 DuckDB |

## 可选键与默认值

| 键 | 默认值 | 校验 |
| --- | --- | --- |
| `output_dir` | `outputs/daily/run-*/` | 非空字符串。省略时每次分配独立目录。CLI `--output-dir` 优先 |
| `periods` | `[1, 5, 10]` | 非空列表，每项必须为正整数，布尔值不接受 |
| `execution_lag` | `1` | 非负整数，布尔值不接受 |
| `n_quantiles` | `5` | 至少为 2 的整数，布尔值不接受 |

未列出的键不会被此 CLI 使用，也没有严格未知键拒绝；请检查拼写。此配置不接受研究调度器的任意训练参数。

CLI `--output-dir` 优先于配置 `output_dir`，并相对**当前工作目录**解析；配置 `output_dir` 相对**配置文件目录**解析。已有输出目录会被拒绝，即使为空。传入 `--overwrite` 可更新结果文件，目录中的其他文件会保留。配置和命令行均省略输出目录时，CLI 在当前工作目录下分配独立目录。

## 校验与执行顺序

1. 解析 CLI 参数，读取配置文件，解析 JSON 并要求顶层为对象。
2. 检查 `input_csv`、`factor_file`、`factor_class`。配置指定 `output_dir` 时也会校验，除非已有 CLI 输出路径。
3. 依次检查 `periods`、`execution_lag`、`n_quantiles` 的类型和值。
4. 解析显式输出路径，默认拒绝已存在路径。
5. 要求恰好一个日历来源，加载并验证日历（行情自身不能定义交易日）。示例日历只是虚构市场。
6. 读取行情，依次校验必填列、非空、日期（无空值、无时区、午夜）、股票键、重复键以及 `close`/`factor` 为有限正数（缺省 `factor=1`）。随后检查至少有两个标的并验证日历覆盖。
7. 加载可信因子文件并精确选择一个类。在内存 DuckDB 中计算因子，然后评估前向收益 `price[t + lag + period] / price[t + lag] - 1`。
8. 要求 IC 结果可用，最后发布结果，以 `summary.json` 作为完成标记。

常见配置/文件/计算错误由 CLI 输出 `Analysis failed: ...`，非零退出；JSON 成功摘要在 stdout。单标的输入还会在 stdout 返回 `error.code = insufficient_cross_section_assets`，stderr 提示改用多标的行情或使用 Bar 数据运行 `time-series-analysis --analysis-mode time_series`。构建器和版本化读取示例的错误合同分别见 [聚宽构建](JOINQUANT.zh-CN.md) 和 [版本化读取](CANONICAL_DATA_READS.zh-CN.md)。

---

# 市场配置包与执行规则配置（`config/markets/`）

人工维护的市场配置包位于 `config/markets/<market>/`，采用严格 YAML 格式，由 `utils/config/schemas/markets.py` 与 `utils/contracts/execution_rules.py` 通过 Pydantic v2（`extra="forbid"`、`frozen=True`）校验（另见 [配置目录布局](../config/README.md)）。

## `execution_rules.v1` 与 5 项正交能力轴

`utils/contracts/execution_rules.py`（`ExecutionRulesConfig` / `ExecutionRuleSet`）取代了已移除的 `slots/cn_futures/rules.py` 模块，沿 5 项正交能力轴表达市场执行规则：

| 能力轴 | 字段 | 允许取值与约束 |
| --- | --- | --- |
| 手续费 | `fee_model` | `kind ∈ {"offset_schedule", "maker_taker", "flat_bps"}`（默认 `"offset_schedule"`）、`supports_close_today`（布尔）、`stamp_duty_sell_rate`（`>= 0`） |
| 保证金 | `margin_model` | `kind ∈ {"none", "portfolio_margin", "futures_margin", "isolated_cross_mmr"}`（默认 `"futures_margin"`）、`liquidation_price_source ∈ {"bar_close", "mark_price"}`（默认 `"bar_close"`） |
| 持仓成本/资金费 | `carry_model` | `kind ∈ {"none", "funding_rate", "borrow_dividend"}`（默认 `"none"`）、`settlement_hours`（可选，`[1, 24]` 整数元组） |
| 涨跌停 | `price_limit_model` | `enabled`（布尔，默认 `true`）、`limit_reference ∈ {"prev_close", "none"}`。`enabled=true` 时 `products`/`defaults` 必须声明 `limit_pct ∈ (0, 1)`；`enabled=false` 时 `limit_reference` 默认为 `"none"` 且禁止提供 `limit_pct` |
| 撮合方式 | `fill_model` | `kind ∈ {"bar_open", "bar_close", "l2_orderbook"}`（默认 `"bar_open"`）、`t_plus`（`>= 0` 整数，默认 `0`） |

附加契约规则：

- **4 级确定性解析（`ExecutionRuleSet.resolve()`）**：① 显式 `contracts[contract_id]`；② `products` 中按显式 `product_root` 查找；③ `defaults` 中按 `instrument_kind` 查找（`spot`、`dated_futures`、`linear_perp`、`inverse_perp`、`option`、`equity`、`futures`）；④ **仅当**显式启用 `product_root_inference: prefix_alpha` 时才按字母前缀正则推导（默认 `"none"`）。
- **单条目字段**：`fee_mode ∈ {"per_lot", "notional_rate"}`、`fee_open`、`fee_close`、`fee_close_today`、`margin_rate ∈ (0, 1]`、可选 `maintenance_margin_rate`（须满足 `maintenance_margin_rate <= margin_rate`）、`tick_size > 0`、可选 `point_value > 0` 与按需声明的 `limit_pct`。
- **旧版 `cn_futures_rules.v1` 已退役（fail-closed）**：`parse_execution_rules()` 仅接受 `schema_version: execution_rules.v1`，对旧版 `cn_futures_rules.v1` 载荷一律 fail-closed 拒收（包括 `config/markets/cn_futures/rules.yaml`，现已直接声明 `schema_version: execution_rules.v1`）。

## `MarketDbProfile` 币种扩展与内置 24/7 UTC 日历

- **币种代码（`utils/market_db/profile.py`、`utils/config/schemas/markets.py`）**：`MarketDbProfile.currency` 接受匹配 `^[A-Z]{3,8}$` 的 3–8 位大写字母代码，在保留 3 位法币 ISO 代码（`CNY`、`USD`）及历史 `XUT` 的同时，原生支持加密计价/结算币种（`USDT`、`USDC`、`BUSD` 等）。
- **内置 24/7 UTC 日历（`utils/session_calendar.py`）**：`BUILTIN_CALENDAR_IDS` 提供 `UTC_24X7` 与 `BINANCE_UTC`，定义精确的 7 天 UTC 半开 `[00:00, 次日 00:00)` 会话（`weekdays: 0..6`、`timezone: UTC`）。市场 `database.yaml` 可直接声明 `calendar_source: builtin` 与 `calendar_id: UTC_24X7`（或 `BINANCE_UTC`），无需重复编写 `custom_sessions` 或依赖外部日历包。

## 合成市场配置模板（`config/markets/`）

`config/markets/` 下全部市场模板均采用合成标识与合成参数（不含真实交易所数据源或私有参数）：

| 配置包目录 | `db_id` | 日历（`source`） | 币种 | 规则 Schema / 要点 |
| --- | --- | --- | --- | --- |
| `config/markets/cn_equity/` | `cn_equity_jq_v1` | `XSHG`（`local_crosschecked`） | `CNY` | `calendar.yaml`、`data_access.yaml`、`database.yaml`、`universes.yaml` |
| `config/markets/us_equity/` | `us_equity_fixture_v1` | `XNYS`（`pmc`） | `USD` | `database.yaml`（`XNYS`/`XNAS`，T+0） |
| `config/markets/cn_futures/` | `cn_futures_v1` | `CN_FUTURES`（`instrument_metadata`） | `CNY` | `calendar.yaml`、`database.yaml`、`rules.yaml`（`execution_rules.v1`，`product_root_inference: prefix_alpha`，`supports_close_today: true`） |
| `config/markets/cme_futures/` | `cme_futures_v1` | `CMEGlobex_Equity`（`pmc`） | `USD` | `database.yaml`、`rules.yaml`（`execution_rules.v1`，`dated_futures`，`per_lot` + `notional_rate`） |
| `config/markets/global_futures/` | `global_futures_v1` | `CMEGlobex_Equity`（`pmc`） | `USD` | `database.yaml`（`CME`/`CBOT`/`NYMEX`/`COMEX`） |
| `config/markets/crypto_binance_spot_v1/` | `crypto_binance_spot_v1` | `BINANCE_UTC`（`custom_sessions`） | `XUT` | `database.yaml`（现货 Bar） |
| `config/markets/crypto_binance_um_perp/` | `crypto_binance_um_perp_v1` | `UTC_24X7`（`builtin`） | `USDT` | `database.yaml`、`rules.yaml`（`execution_rules.v1`，`linear_perp`，`isolated_cross_mmr`，`mark_price`，8h `funding_rate`） |
| `config/markets/crypto_multi_venue/` | `crypto_multi_venue_v1` | `UTC_24X7`（`builtin`） | `USDT` | `database.yaml`、`rules.yaml`（`execution_rules.v1`，多 Venue `BINANCE` + `SYNVENUE` 分 Venue 费率覆写） |

共享日历覆写位于 `config/markets/_shared/calendar_overrides.yaml`，公开指数/学术市场库配置位于 `config/markets/cn_index_akshare_v1/` 与 `config/markets/kf_us_portfolios_v1/`。

## 回测后端配置键与环境变量（`backtest` Harness）

调用 `python3 -m tools.agent_harness.cli backtest --config <file>` 时，`backtest` 映射支持以下执行与安全配置键：

| 配置键 / 环境变量 | 适用范围与默认值 | 契约与校验 |
| --- | --- | --- |
| `backtest.l2_reference_price` | `crypto_perp_native` + `l2_orderbook`，默认 `"bbo_directional"` | 允许 `"bbo_directional"` 或 `"mid"`。决定声明式下单定量使用的因果扫单前 L2 参考价（绝不回退读取 `bars.open`）。纳入 `run_key` 哈希。 |
| `backtest.slippage_overrides` | 仅 `crypto_perp_native`，默认 `None` | 可选映射：`contract_id -> rate`、`(contract_id, side) -> rate` 或 `contract_id -> {"BUY", "SELL", "DEFAULT"}`。解析优先级：`(contract_id, side) > contract_id > backtest.slippage_rate`。费率须有限且 `>= 0`（`SELL` 或合约级默认须 `< 1.0`）。**仅作用于常规策略成交**（叠加在 L2 VWAP 之上）；**对 `liq-close-*` 强平单豁免**。纳入 `run_key` 哈希。 |
| `backtest.venue_capitals` | `nautilus` / `crypto_perp_native`，默认 `None` | `{venue: positive_capital}` 映射，各项之和必须等于 `initial_capital`。隔离各 Venue 钱包，避免单一 Venue 强平波及其他 Venue。须通过独立 `backtest` 调用验证（勿经 `run_capital_batch`，因其按资金档覆写 `initial_capital`）。 |
| `backtest.allowed_strategy_roots` | 搭配 `--strategy-ref` 的 `nautilus` / `crypto_perp_native`，默认 `None` | 可选外部策略目录列表，**只能收窄**操作者环境变量 `ALPHAKILN_STRATEGY_ROOTS` 授权的范围（若任一条目超出 `ALPHAKILN_STRATEGY_ROOTS` 或环境变量未设置则 fail-closed 拒收）。 |
| `backtest.gate.max_abs_weight_deviation` | 仅声明式模式 | 与 `--backend crypto_perp_native --strategy-ref` 同时配置时在预检阶段 fail-closed（`EXIT_PRECONDITION = 2`），因事件驱动模式的目标权重 I5 对账显式标为 `status="not_applicable"`。 |
| `ALPHAKILN_STRATEGY_ROOTS` | 操作者环境变量，默认为空 | 以系统路径分隔符（`os.pathsep`）分隔的外部策略授权根目录列表，供受信任的本机 CLI 运行使用。为空时仅允许仓内内置策略目录。在低信任 MCP 入口（`tools/_mcp_worker.py`）中硬关闭。 |
| `QUANT_PROTECTED_READONLY_ROOTS` / `QUANT_PROTECTED_ROOTS` | 操作者环境变量，默认为空 | 以系统路径分隔符分隔的额外只读根目录列表，禁止写入与递归清理（保留 `QUANT_PROTECTED_ROOTS` 作为兼容别名）。与精确根保护（`/` 及外部卷挂载根 `/Volumes` 与一级卷根，同时放行其下可写子目录）、`QUANT_DATA_BINDINGS` 库与 sidecar、仓内只读资产及当次输入共同生效（`utils/protected_paths.py`）。 |
