# 统一评测引擎

[English](EVALUATION_ENGINE.en.md) · 简体中文

收益标签由交易约定决定，评测轴由研究问题决定。日频标签和 Bar 标签都可用于截面或时序评测。评测按因子、频率、持有期和样本切分分别报告，价格与时间输入遵循仓库既有契约。 [时序研究契约](TIME_SERIES_CONTRACT.md) · [交易日历](TRADING_CALENDAR.md) · [评测政策](EVAL_POLICY.zh-CN.md)

## 专题导航与目录

详细契约按主题拆分至 [`docs/evaluation_engine/`](evaluation_engine/)，主入口保留核心公式概览、导航表及第 6 节校准锚点索引：

| 专题子文档 | 覆盖章节 | 核心契约摘要 |
| --- | --- | --- |
| [数学公式与统计规范](evaluation_engine/formulas_and_statistics.md) | [§1](evaluation_engine/formulas_and_statistics.md#1-前瞻收益标签)–[§5](evaluation_engine/formulas_and_statistics.md#5-方向准确率)、[§7](evaluation_engine/formulas_and_statistics.md#7-不可估计状态)–[§8](evaluation_engine/formulas_and_statistics.md#8-兼容行为与有意差异)、[§17](evaluation_engine/formulas_and_statistics.md#17-跨度回归原语spanning-regression)–[§18](evaluation_engine/formulas_and_statistics.md#18-描述性组合指标只展示不进门禁) | 前瞻收益标签、成对有效样本与秩、截面评估与 HAC、单品种时序评估与块 Bootstrap、方向准确率、不可估计状态、兼容差异、`evaluate_spanning_regression`、8 项描述性组合指标 |
| [区间校准、夹具与性能基线](evaluation_engine/calibration_and_benchmarks.md) | [§6](evaluation_engine/calibration_and_benchmarks.md#6-重叠收益反例与区间校准)、[§9](evaluation_engine/calibration_and_benchmarks.md#9-夹具索引)、[§10](evaluation_engine/calibration_and_benchmarks.md#10-性能基线)、[§16](evaluation_engine/calibration_and_benchmarks.md#16-s7-时序诊断与-nq-1min-验收) | 重叠收益反例与区间校准（`§6.1`–`§6.3`）、夹具索引、S2-B / S6-B 性能基线与门禁、S7 时序诊断与 NQ 1min 合成验收 |
| [内核接口与评测入口](evaluation_engine/interfaces_and_entrypoints.md) | [§11](evaluation_engine/interfaces_and_entrypoints.md#11-内核接口)–[§15](evaluation_engine/interfaces_and_entrypoints.md#15-统一评测入口) | NumPy 内核接口、截面/时序统计接口、训练与样本外切分（Purging / `align_released_features`）、`EvaluationEngine` 与 Bar 单趟开关 |

### 章节索引

- [1. 前瞻收益标签](evaluation_engine/formulas_and_statistics.md#1-前瞻收益标签)
- [2. 成对有效样本与秩](evaluation_engine/formulas_and_statistics.md#2-成对有效样本与秩)
- [3. 截面评估](evaluation_engine/formulas_and_statistics.md#3-截面评估)
- [4. 单品种时序评估](evaluation_engine/formulas_and_statistics.md#4-单品种时序评估)
- [5. 方向准确率](evaluation_engine/formulas_and_statistics.md#5-方向准确率)
- [6. 重叠收益反例与区间校准](#6-重叠收益反例与区间校准)（详文见 [calibration_and_benchmarks.md](evaluation_engine/calibration_and_benchmarks.md#6-重叠收益反例与区间校准)）
- [7. 不可估计状态](evaluation_engine/formulas_and_statistics.md#7-不可估计状态)
- [8. 兼容行为与有意差异](evaluation_engine/formulas_and_statistics.md#8-兼容行为与有意差异)
- [9. 夹具索引](evaluation_engine/calibration_and_benchmarks.md#9-夹具索引)
- [10. 性能基线](evaluation_engine/calibration_and_benchmarks.md#10-性能基线)
- [11. 内核接口](evaluation_engine/interfaces_and_entrypoints.md#11-内核接口)
- [12. 截面统计接口](evaluation_engine/interfaces_and_entrypoints.md#12-截面统计接口)
- [13. 时序统计接口](evaluation_engine/interfaces_and_entrypoints.md#13-时序统计接口)
- [14. 训练与样本外评测接口](evaluation_engine/interfaces_and_entrypoints.md#14-训练与样本外评测接口)
- [15. 统一评测入口](evaluation_engine/interfaces_and_entrypoints.md#15-统一评测入口)
- [16. S7 时序诊断与 NQ 1min 验收](evaluation_engine/calibration_and_benchmarks.md#16-s7-时序诊断与-nq-1min-验收)
- [17. 跨度回归原语（Spanning Regression）](evaluation_engine/formulas_and_statistics.md#17-跨度回归原语spanning-regression)
- [18. 描述性组合指标（只展示、不进门禁）](evaluation_engine/formulas_and_statistics.md#18-描述性组合指标只展示不进门禁)

## 核心公式概览

- **前瞻收益**：日频 $r^{\mathrm{daily}}_{t,h}=C_{t+k+h}/C_{t+k}-1$（$k\ge 0$，收盘至收盘）；Bar $r^{\mathrm{bar,pct}}_{t,h}=100\,(C_{t+k+h-1}/O_{t+k}-1)$（$k\ge 1$，开盘至收盘）。统计计算统一折算为小数收益 $r$。
- **有效样本与秩**：仅统计有限 `(factor, return)` 配对；Spearman IC 使用平均秩且仅在至少 `min_samples` 个有限样本且因子与收益均非常数时可估（日频默认 2，Bar 默认 3）。
- **区间下限与可用性**：持有期 $h$ 重叠要求 `HAC 滞后 >= h - 1` 与 `块长 >= h`；`reason`（可估计性）与 `calibration_status`（校准域匹配）相互独立，`interval_usability` 显式区分 `descriptive_stats_usable` 与 `significance_interpretation_usable`。

## 6. 重叠收益反例与区间校准

针对持有期重叠，最低要求 `HAC 滞后 ≥ h−1` 与 `块长 ≥ h`，并在固定种子与预设容差下通过合成校准验证覆盖率。完整反例推导、表征数据与校准规则见 [区间校准、夹具与性能基线 §6](evaluation_engine/calibration_and_benchmarks.md#6-重叠收益反例与区间校准) 与 [评测政策](EVAL_POLICY.zh-CN.md)。

### 6.1 一次性合成校准

由 `python3 -m tools.benchmarks.eval_engine_coverage_calibration` 与 [REGISTERED_CALIBRATIONS](../backtest_and_analysis/evaluation/calibration.py) 冻结 14 组固定窗口配置（`independent_null`、`ar1_null`、`overlap_null`、`positive_effect`、`negative_effect`，截面 HAC `N=512, A=32` 与时序 MBB `N=512, B=399`），用于 `resolve_interval_calibration()` 与 `tests/test_eval_engine_calibration_status.py` 锚点引用校验（`report_ref="docs/EVALUATION_ENGINE.md#61-一次性合成校准"`）。完整校准表、误差容限及解释规则见 [§6.1 一次性合成校准完整规范](evaluation_engine/calibration_and_benchmarks.md#61-一次性合成校准)。

### 6.2 择优的尝试账本与多重检验

全部候选 `(factor_id, horizon)` 在查看结果前登记至 `calibration.TrialLedger`，整族原始 p 值齐备且通过校准门控后执行 Holm / BH 校正。完整账本字段与门控细节见 [§6.2 择优的尝试账本与多重检验](evaluation_engine/calibration_and_benchmarks.md#62-择优的尝试账本与多重检验)。

### 6.3 自适应适用域与独立校准

自适应 HAC（`cs_hac_adaptive_v1`）与时序块 Bootstrap（`ts_bootstrap_v2`）按方法版本、有效样本、网格长度、缺失比例与宽度匹配已登记适用域 manifest。完整适用域列表与复验索引见 [§6.3 自适应适用域与独立校准](evaluation_engine/calibration_and_benchmarks.md#63-自适应适用域与独立校准)。
