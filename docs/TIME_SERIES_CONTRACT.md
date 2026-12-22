# 时序研究契约

[English](TIME_SERIES_CONTRACT.en.md) · 简体中文

本文件是仓库分钟级与日频时序研究契约的总览入口，涵盖标准 Bar/因子数据结构、UTC 时间轴、DuckDB 存储、连续期货、FactorBase 双模式接入、`bar_evaluation.v2` 评估 CLI 与 `bar_evaluation_*` 结果入库。核心全局约定：`timestamp_utc` 始终表示 **Bar 开始时间**（UTC 显式时区）；存储层坚持 DuckDB-only，零引入 SQLite；所有评估入口显式声明 `analysis_mode`（`time_series` 或 `cross_sectional`）。详细规范按专题拆分至 [`docs/time_series_contract/`](time_series_contract/)。

## 专题导航

| 专题子文档 | 覆盖章节与核心契约 |
| --- | --- |
| [Bar 数据、DuckDB 分钟接入与前瞻标签](time_series_contract/bar_data_and_storage.md) | [Bar、因子值与时间](time_series_contract/bar_data_and_storage.md#bar因子值与时间)、[表级校验](time_series_contract/bar_data_and_storage.md#表级校验)、[标准 CSV、视图与 Bar 可用性](time_series_contract/bar_data_and_storage.md#标准-csv视图与-bar-可用性)、[DuckDB 分钟数据接入（阶段 5.1）](time_series_contract/bar_data_and_storage.md#duckdb-分钟数据接入阶段-51)、[阶段 6.2 频率目录与质量](time_series_contract/bar_data_and_storage.md#阶段-62频率目录直取离线构建与质量)、[市场库日历和数据可用性](time_series_contract/bar_data_and_storage.md#市场库日历和数据可用性)、[剔除原因与固定优先级](time_series_contract/bar_data_and_storage.md#剔除原因与固定优先级)、[标签记录与单位](time_series_contract/bar_data_and_storage.md#标签记录与单位)、[按 Bar 前瞻标签](time_series_contract/bar_data_and_storage.md#按-bar-前瞻标签) |
| [连续期货换月与分钟因子值存储（方案 B）](time_series_contract/futures_and_factor_values.md) | [阶段 6.4b 国内期货分桶推荐](time_series_contract/futures_and_factor_values.md#阶段-64b国内期货分桶推荐与本地验证)、[阶段 6.4a 国内期货连续合约](time_series_contract/futures_and_factor_values.md#阶段-64a国内期货连续合约)、[阶段 6.5b 分钟因子值入库（`market_factor_values`）](time_series_contract/futures_and_factor_values.md#阶段-65b分钟因子值入库market_factor_values方案-b)、[MarketSlot 与因子值仓库](time_series_contract/futures_and_factor_values.md#marketslot-与因子值仓库) |
| [FactorBase 双模式接入、PIT 复权与时序扩展契约](time_series_contract/factor_base_and_pit.md) | [FactorBase 双模式接入（阶段 5.2）](time_series_contract/factor_base_and_pit.md#factorbase-双模式接入阶段-52)、[从方案 B 到部署输出](time_series_contract/factor_base_and_pit.md#从方案-b-到部署输出)、[后续挖掘、合成与训练扩展边界](time_series_contract/factor_base_and_pit.md#后续挖掘合成与训练扩展边界)、[A 股真 PIT 复权契约](time_series_contract/factor_base_and_pit.md#a-股真-pit-复权契约)、[时序标准化滞后上限（`max_staleness`）](time_series_contract/factor_base_and_pit.md#时序标准化滞后上限与确认日历契约max_staleness) |
| [按 Bar 评估 CLI、产物契约与结果入库](time_series_contract/evaluation_cli_and_results_db.md) | [按 Bar 评估与 CLI](time_series_contract/evaluation_cli_and_results_db.md#按-bar-评估与-cli)、[时序深度诊断报告](time_series_contract/evaluation_cli_and_results_db.md#时序深度诊断报告)、[统一引擎参数](time_series_contract/evaluation_cli_and_results_db.md#统一引擎参数)、[`bar_evaluation.v2` 产物契约](time_series_contract/evaluation_cli_and_results_db.md#bar_evaluationv2-产物契约)、[TrialLedger 候选登记与校正](time_series_contract/evaluation_cli_and_results_db.md#trialledger-候选登记与校正)、[身份绑定](time_series_contract/evaluation_cli_and_results_db.md#身份绑定)、[阶段 6.6 Bar 评估结果入库（`bar_evaluation_*`）](time_series_contract/evaluation_cli_and_results_db.md#阶段-66bar-评估结果入库bar_evaluation_--results-db只读查询与监控)、[旧 v1 DuckDB 显式迁移](time_series_contract/evaluation_cli_and_results_db.md#旧-v1-duckdb-的显式迁移) |

## 新旧模块边界

`AlphalensRunner`、`TimeSeriesEvaluator` 与 `BarCrossSectionalEvaluator` 是
[统一评测引擎](EVALUATION_ENGINE.md)的兼容入口。`ForwardReturnsCalculator`
在统一标签层选择日频收盘到收盘约定，Bar 使用开盘到收盘约定。股票日频
`TradingCalendar` 沿用原接口与冻结 fingerprint，见[交易日历](TRADING_CALENDAR.md)。
评测入口显式指定 `analysis_mode`。时序研究逐品种沿时间计算 IC，截面研究
在同一信号时刻沿资产计算 IC。

日频 A 股因子可在 `calculate_factor(data)` 内调用
`factors._shared.panel_ops.build_factor_daily_wide_panel(self, data, fields)`。原始行情通过现有
`_fetch_raw_data(["close", "paused"], table_name="price_data")` 等调用读取，并沿用
批内共享读取、成交额归一化和 PIT 复权路径。宽表投影使用传入的长表值。
同批日频请求的来源版本、日期范围、股票集合与行键一致时，共享上下文复用已缓存字段，
只补读缺列。扩展后的面板仍计入现有批缓存预算。
调用方可用 `start_date`、`end_date` 声明实际计算区间，例如包含预热的窗口。
PIT 重放时，若输入附带 `pit_as_of`，宽表右端最多到该日。

字段与掩码的行取自当前 slot 日历区间内的交易日，列为本次请求的股票代码排序。
各字段是 `float64`，缺失观测保留 NaN；各表的 `attrs['calendar_hash']`
取自同一 slot。掩码是 `bool`，仅当股票在当期池内且行情明确标记 `paused=0`
时为 True。它表达日频可交易观测；方向性买卖限制由执行层处理。
动态池评测的字段面板可保留池并集行情，截面计算应使用按分期成员表计算的当日掩码。
整日无观测、股票上市前及退市后的缺失行均保留坐标并标为 False。
停牌时保留输入中的字段值，缺失值不填充。因子内核负责选择按可交易观测或按交易日计窗口。

## 日频合成调仓计划

`build_rebalance_plan` 接收覆盖预热、训练和模拟的有效日期。调用方按市场日历和
股票池调仓规则生成日期，按升序传入唯一、无时区的日频会话日期，并在完整序列上
指定固定锚点和显式正整数 `holding_period`。计划从锚点开始按有效日期序号计步，
下游按窗口切片。计划版本随结果返回，输入摘要只绑定完整日期序列、锚点与步长。
计划日沿用 `ExecutionScheduler` 的调仓与成交时序边界。跳月日期仍计入步长，
停开仓与强制平仓继续由标签和模拟各自应用已有跳月规则。

日频无时区、动态池、启用 Top-K 且实际使用下一调仓开盘或收盘标签的试验，
在 `metrics.synthesis_diagnostics` 下记录 `rebalance_plan_comparison`。
此诊断适用于默认日期来源及无策略、质量筛选或外部仓位插件的路径。首次分数复用检查一栏
记录进入检查时会采用的候选计划，是否请求及门控结果有独立字段。差异在标签
覆盖与模拟真实会话的交集中计算，区间为首末差异日。影子计划在标签候选日期轴上
规划，使用标签覆盖范围外的模拟候选会话补齐。命中准备快照时，诊断在原始因子
面板的日期范围上恢复标签候选计划，使用快照中的既有标签。若缺少显式步长或候选
计划不可用，对应诊断状态说明原因。该诊断只作用于默认模式。

在 `performance_evaluation.top_k_strategy` 设置 `"rebalance_plan": "unified"`
可启用统一计划，同时必须显式给出正整数 `holding_period`。旧模式省略步长时，
标签使用 1，模拟和首日复用检查使用 5。删除开关即可恢复旧模式和原缓存身份。

统一模式适用于日频、无时区、动态池、启用 Top-K 的 Lasso、LightGBM 和
Size-Conditional ElasticNet 合成，且标签为 `next_rebalance_open` 或
`next_rebalance_close`。固定周期标签、加权求和、静态池、盘中、旧包复用及
外部日期或相关插件会被拒绝。
统一模式支持 `complete_period`，以及 `unit: week` 且 `session > 0` 的 `query_window` 排期。

有效候选日取覆盖预热、训练和模拟的动态池生效日与交易日历的交集，首个有效日
是固定锚点。标签按面板窗口截取，模拟、首日复用检查和零成本基准共用模拟切片。
周度股票池按已验证的完整交易周定日，窗口截断不会提前调仓。模拟与基准
沿用该计划准备时生成的股票池，并保留窗口开始时已生效的成员。
没有闭合退出的标签保持缺失，训练仍要求退出早于切分点。回测结果中的
`rebalance_plan.planned_rebalance_dates` 记录计划日，`actual_fill_dates`
记录成交日，包括规则触发的平仓。计划 `version` 和 `input_digest` 随回测、
策略包及基准输出，并区分合成缓存和固定基准缓存。固定基准缓存身份同时
包含插槽执行配置和生效的买卖费率、滑点。

## 验证

`tests/test_time_series_contracts.py` 验证输入、排序、重复键诊断、
全部 32 种剔除原因组合、标签时间、百分比单位及身份稳定性。
CSV 和标签分别由 `tests/test_time_series_csv_reader.py` 与
`tests/test_bar_return_labeler.py` 覆盖。
CLI 双模式合成演示和失败重试见 `tests/test_time_series_cli_end_to_end.py`。
`tests/test_time_series_acceptance.py` 与 `tests/test_bar_evaluation_store.py` 校验上述契约；`bar_evaluation.v2` 与可选 `bar_evaluation_portfolio_metrics`（只展示、不进门禁的 8 项描述性指标）兼容细则见 [按 Bar 评估 CLI、产物契约与结果入库](time_series_contract/evaluation_cli_and_results_db.md#阶段-66bar-评估结果入库bar_evaluation_--results-db只读查询与监控)。
冻结合成数据集见 `tests/fixtures/time_series/README.md`。

## 验收测试清单

以下测试位于 `tests/test_time_series_acceptance.py`，只通过
`tests/time_series_acceptance_support.py` 调用待实现能力。
阶段 2 的 19 例、阶段 3 的 14 例及阶段 4 的 2 例均已接线并移除 xfail，真实通过。
手算预期为 `tests/fixtures/time_series/expected_*.json`，经本阶段验收后冻结；
阶段 2–4 只接线适配层并移除标记，不得修改预期，修改须经维护者审批。

| 测试名（参数化场景） | 场景 | 归属阶段 | 当前状态 |
|---|---|---|---|
| `test_session_membership`（9例） | RTH开收盘、ETH维护休市及23:00下一交易日 | 2 | passed |
| `test_expected_bar_grid`（4例） | 半开小窗口、RTH开盘、ETH维护无应有Bar | 2 | passed |
| `test_eth_rth_view`（2例） | 同一输入的ETH/RTH候选集合 | 2 | passed |
| `test_csv_duplicate_keys`（2例） | Bar与因子重复键必须拒绝 | 2 | passed |
| `test_csv_unsorted_matches_sorted`（2例） | Bar与因子乱序稳定排序、逐列值及UTC解析一致 | 2 | passed |
| `test_label_scenarios[valid_five-RTH]` | 101→106、五Bar、百分比及实际退出时间 | 3 | passed |
| `test_label_scenarios[rth_boundary-RTH]` | 跨21:00 RTH收盘 | 3 | passed |
| `test_label_scenarios[eth_boundary-ETH]` | 跨22:00–23:00维护休市 | 3 | passed |
| `test_label_scenarios[missing_bar-RTH]` | 会话内缺一根，不补价/缩短/顺延 | 3 | passed |
| `test_label_scenarios[invalid_zero-RTH/invalid_nan-RTH]`（2例） | 持有期中间Bar收盘为0或NaN | 3 | passed |
| `test_label_scenarios[insufficient_history-RTH]` | 最后四根信号均超过覆盖末端 | 3 | passed |
| `test_label_scenarios[factor_nan-RTH/factor_absent-RTH]`（2例） | 价格完整但因子NaN或缺行 | 3 | passed |
| `test_label_scenarios[factor_and_gap-RTH]` | 因子缺失与缺Bar并发，仅记factor_missing | 3 | passed |
| `test_label_scenarios[tail_and_boundary-ETH]` | 末尾不足与跨会话并发，仅记insufficient_history | 3 | passed |
| `test_label_scenarios[view_difference-ETH/view_difference-RTH]`（2例） | 14:27信号ETH有效、RTH不出现在长表 | 3 | passed |
| `test_unsorted_labels_match_sorted` | 乱序输入标签逐行等于排序输入 | 3 | passed |
| `test_end_to_end_counts`（2例） | 同一夹具ETH为4有效/5剔除，RTH为1有效/5剔除 | 4 | passed |

共35个参数化验收用例：35 passed，0 xfailed（阶段2为19、阶段3为14、阶段4为2）。
夹具自检 `tests/test_time_series_fixtures.py` 的57个用例现在必须通过，不标记xfail；
它们校验SYNTHETIC身份、全部29条LabelRecord、手算收益、主原因优先级与原始异常证据。
验收使用合成行情与显式覆盖的 PMC 日历；阶段 4 已实现双模式评估与 CLI，
保持现有日频横截面模块独立。
