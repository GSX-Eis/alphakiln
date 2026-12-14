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
