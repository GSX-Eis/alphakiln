# 统一评测引擎：内核接口与评测入口

[English](interfaces_and_entrypoints.en.md) · 简体中文

> 所属主契约：[统一评测引擎总览](../EVALUATION_ENGINE.md) · 同系列专题：[数学公式与统计规范](formulas_and_statistics.md) · [区间校准、夹具与性能基线](calibration_and_benchmarks.md)

## 11. 内核接口

`backtest_and_analysis.evaluation.panel.EvaluationPanel.from_long` 接收按
`(datetime, asset)` 排列的唯一二级索引。因子列默认叫 `factor`，可用
`factor_column` 指定，其余每列对应一个持有期。输出为日期 × 资产的
`float64` 因子和收益数组。数值列须能无损转换为 `float64`，无法无损
转换时按列报错。`returns[h]` 与 `valid[h]` 按持有期访问。
`valid[h]` 仅在因子和该期收益均有限的位置为真。缺行在面板中填
`NaN`。省略网格时，日期升序、资产按首次出现顺序排列。调用方可传入
完整的 `datetimes` 与 `assets` 并指定轴顺序，保留整行缺失的应有槽位。
`to_long()` 按原行列顺序还原已观测键和值，数值列为 `float64`。

`backtest_and_analysis.evaluation.kernels` 的 `axis=1` 沿资产做截面计算，
`axis=0` 沿时间做时序计算。可选的 `valid` 是同形布尔数组。

| 接口 | 输入及返回 |
| --- | --- |
| `average_rank(factor, returns, *, axis, valid)` | 使用两数组的成对有限样本，返回两个与输入同形的平均秩数组。未参与的单元为 `NaN`。 |
| `pearson(factor, returns, *, axis, valid, min_samples)`、`spearman(...)` | 返回沿计算轴规约的一维 `values`、`counts`、`reasons`。默认 `min_samples=2`，由评测入口按第 2 节传入适用门槛。可估计时原因是 `None`，其余值为 `NaN`。样本不足优先于恒定，因子和收益同时恒定时返回 `constant_factor`。 |
| `quantile_buckets(factor, n_quantiles, *, axis, valid)` | 用有限因子和可选的信号可用掩码切桶。返回同形的 `labels`、将计算轴替换为 `n_quantiles + 1` 的 `edges`，以及一维实际桶数 `n_bins`。桶号从 1 开始，0 表示未分桶。边界按 `pd.qcut(labels=False, retbins=True, duplicates='drop')` 的右闭、含最小端点规则编号，未使用的边界槽位填 `NaN`。直接传入内核时，插值先按因子原始类型计算相邻差，溢出时沿用参照的边界及桶号。第 3 节的至少两桶门槛由调用方用 `n_bins` 判断。 |
| `bucket_sums(values, labels, n_buckets, *, axis, valid)` | 用 `np.bincount` 汇总有限、有效且有桶号的值。返回 `sums` 和 `counts`，计算轴替换为长度 `n_buckets` 的桶轴，顺序为 1 至 `n_buckets`。空桶的和与计数均为 0。 |

截面分桶时把信号可用掩码传给 `quantile_buckets`，再用 `valid[h]`
与同一组桶号调用 `bucket_sums`。

## 12. 截面统计接口

`backtest_and_analysis.evaluation.cross_section.evaluate_cross_section` 接收
`EvaluationPanel`。调用方按时间升序传入完整应有信号网格，缺行保留为
空槽位。可选的 `signal_valid` 是与因子同形的布尔资产池及信号可用掩码。
分桶、秩自相关与换手率使用信号时刻的有效因子。每个持有期的 IC、
分桶收益与方向准确率进一步使用该持有期的 `panel.valid[h]`。

```python
from backtest_and_analysis.evaluation.cross_section import evaluate_cross_section

result = evaluate_cross_section(
    panel,
    frequency="daily",
    hac_lag=4,
    n_quantiles=5,
    return_mode="cross_section_excess",
)
```

默认 `ic_method="spearman"`，也可使用 `"pearson"`。日频默认
`min_samples=2`，指定 `frequency="bar"` 时默认 3。两者均可覆盖。
`n_quantiles` 默认为 5，要求至少为 2。`return_mode` 默认为 `"raw"`，
也可选择 `"cross_section_excess"`。`low_quantile` 与
`high_quantile` 默认为第 1 桶和请求的最高桶，可显式指定。
`direction` 默认为 `+1`，也可取 `-1`，用于方向准确率。
直接调用 `evaluate_cross_section` 时，`hac_lag` 默认为 `"auto"`，也接受非负整数
或逐持有期窗口映射。自动滞后按当前持有期应用 `h - 1` 的下界。直接传入整数为
最终固定窗口，调用方负责满足各期下界。各期共用 `alpha`，默认 0.05。
[统一入口](#15-统一评测入口)收到整数时为每期取 `max(hac_lag, h - 1)`。
可选布尔开关 `resolve_calibration` 默认为 `False`，保持现有输出逐字段不变（自适应 HAC 的 `hac.calibration_status` 保持未解析初始态 `"uncalibrated"`，且 `horizons[h].interval_usability` 为 `None`）。显式传入 `resolve_calibration=True` 时，函数对每个持有期内部调用 `evaluate_interval_usability(...)`（`frequency="daily"` 时将 `"1D"`/`"5d"` 等映射为正整数步长，非正整数或自定义键传 `horizon=None`；自适应 HAC 自动传入有限 IC 掩码宽度 `np.where(np.isfinite(ic.values), ic.counts, 0)`，固定滞后传 `ic.counts`，且不改变返回的 `horizons[h].ic.counts` 原值），挂载完整结果至 `horizons[h].interval_usability`，并同步更新 `horizons[h].hac` 的 `calibration_status` 与 `calibration_evidence`。

| 结果字段 | 形状与含义 |
| --- | --- |
| `quantiles`、`quantile_reasons` | 分桶边界、时间 × 资产的桶号、逐时点实际桶数和状态。实际桶数不足 2 时，该行桶号为 0，状态为 `unable_to_form_quantiles`。 |
| `rank_autocorrelation` | 逐时点结果。先在每个信号截面内取平均秩，再对相隔 `diagnostic_period` 个网格槽位的共同资产算 Pearson 相关。 |
| `turnover` | 时间 × 请求桶数，列按桶号升序。分子是当前桶中新进入的资产数，分母是当前桶资产数。`diagnostic_period` 默认为 1。任一端没有该桶的成员时为 `NaN`。 |
| `horizons[h].ic`、`ic_summary` | 随网格对齐的 IC、有效配对数和原因码，及时间等权汇总。 |
| `horizons[h].hac` | IC 均值方差、置信区间端点、有效 IC 和网格槽位数。 `pair_counts` 长度为 `L`，位置 `i` 对应滞后 `i + 1`，超出网格的滞后计为 0。默认（`resolve_calibration=False`）下自适应 HAC 的 `calibration_status` 为未解析初始态 `"uncalibrated"`，开启 `resolve_calibration=True` 后同步更新为解析结果。 |
| `horizons[h].interval_usability` | `resolve_calibration=False` 时为 `None`；开启 `resolve_calibration=True` 时保存 `evaluate_interval_usability(...)` 返回的完整 `IntervalUsability`（含域校准状态、证据及不匹配原因）。 |
| `horizons[h].bucket_returns`、`bucket_counts`、`bucket_summary` | 时间 × 请求桶数的当期桶均值和样本数，以及以桶号为键的时间等权均值、描述性标准误、有效时点数及原因。 |
| `horizons[h].spread`、`spread_summary` | 同时点配对的高桶减低桶价差序列，以及对应时间等权汇总。 |
| `horizons[h].direction`、`direction_by_bucket` | 总体及以桶号为键的命中率、上涨基准率、提升、汇总计数和原因。 |

已按时间网格排好的 IC 向量也可直接传给 `bartlett_hac(ic, lag=L, alpha=0.05)`，
其中非有限项占据原网格槽位。结果用 `NaN` 表示缺失数值，原因优先级见第 7 节。

## 13. 时序统计接口

`backtest_and_analysis.evaluation.time_series.evaluate_time_series` 每次接收
一个频率、一个切分的 `EvaluationPanel`，持有期键为正整数网格步数。
`panel.datetimes` 按时间升序覆盖应有信号网格，缺数据的应有槽位仍占位置。
品种的预期网格不同时，可在面板中传入各品种网格的并集，并用同形布尔掩码
`expected_grid` 标出各品种自身的应有槽位。可选的同形布尔掩码
`signal_valid` 标出信号可用性。IC、分布与方向统计还应用各持有期的
`panel.valid[h]`。切分与标签清除由调用方在构建面板和掩码时完成。

`holding_intervals[h]` 为同形的 `(entry_timestamp, exit_timestamp)`
两个 NumPy `datetime64` 数组，时区感知的输入应先统一转换为 UTC。
有效配对必须有真实、正长度的持仓区间。相位组按实际入场时间检查
`[entry_timestamp, exit_timestamp)`，首尾相接合法，重叠抛出
`AssertionError` 并给出品种、持有期和偏移。

```python
from backtest_and_analysis.evaluation.time_series import evaluate_time_series

result = evaluate_time_series(
    panel,
    holding_intervals,
    block_length=12,
    seed=791,
    n_boot=999,
    min_valid_replicates=900,
)
```

`block_length` 默认为 `"auto"`，按各持有期的 `h` 限制块长下界。显式整数块长
必须满足所有持有期的下界。每个品种用记录的种子在自身网格上重采样。
默认 `alpha=0.05`、`min_samples=3`、`ic_method="spearman"`、`direction=+1`。
`ic_method="pearson"` 时，点估计和相位 IC 使用 Pearson，bootstrap 仍对应
另行报告的 `spearman_ic`。

单切分统计接口可直接在传入的面板上对各品种的可用因子单独切
`n_quantiles=5` 个分位桶，
结果记录实际桶数和边界。未形成两个分位区间时，桶号为 0，返回
`unable_to_form_quantiles`。也可传入同形整数 `bucket_labels`，
其中 0 表示未分桶，1 至 `n_quantiles` 是已声明的桶号，保留空桶。
外部分桶的边界槽位为 `NaN`。缺少收益标签的信号保留桶号。

| 结果字段 | 含义 |
| --- | --- |
| `horizons[h].instruments[asset].ic`、`spearman_ic` | 当前品种全部成对有效时点的 IC、配对数和原因码。共用内核的三个数组各有一个元素。 |
| `bootstrap` | Spearman 区间端点、网格大小、块长、种子、复制次数、有效复制数、最少有效复制数、`alpha`、置信水平 `1 - alpha` 和原因码。 |
| `returns`、`returns_by_bucket` | 总体及各桶的样本数、等权均值、样本标准误和线性插值的 `p5`、`p25`、`p50`、`p75`、`p95`。尾均值包括等于阈值的观测，对应 `mean_le_p5`、`mean_le_p25`、`mean_ge_p75`、`mean_ge_p95`。总体无观测时为 `insufficient_samples`，空桶为 `empty_bucket`，只有一条观测时仅标准误缺失。 |
| `direction`、`direction_by_bucket` | 按第 5 节规则计算的总体及各桶方向准确率、上涨基准率、提升、命中数、分母与上涨数。 |
| `non_overlapping_ic` | 以 `0` 至 `h - 1` 为键的相位 IC、配对数和原因码，包含空相位。 |
| `horizons[h].ic_summary`、`non_overlapping_ic_summary` | 总体或逐相位的品种总数、有效 IC 数、品种等权均值及中位数。没有有效 IC 时为 `no_valid_instruments`。 |

## 14. 训练与样本外评测接口

`backtest_and_analysis.evaluation.split.evaluate_splits` 接收面板、
`SplitConfig` 或同字段字典，以及沿面板时间轴排列的完整、升序、有时区的
`signal_available_at`。按频率选用真实信号可用时间。Bar 面板键若为开盘
时间，须另外传入可用时刻。多市场可用时间不同时，调用方先按可用时间对齐
面板。资产轴与应有时间网格由调用方预先确定。

- `exit_timestamps[h]` 使用与面板同形的 UTC `datetime64` 数组。日频由
  `DailyReturnLabels.scheduled_exit_dates(h)` 取得每个信号交易日的
  计划退出日期，再映射到已核验的交易日收盘时间。调用方按面板轴对齐。
  Bar 通过 `label_forward_returns(..., include_scheduled_exit=True)`
  取得 `scheduled_exit_timestamp`，它在安排好的退出价缺失时仍有值。
  Bar 的时间与覆盖边界按标签入口的会话网格及覆盖范围处理。
- `mode="cross_section"` 使用 `per_cross_section`。`mode="time_series"`
  使用 `fitted_on_train`，还须传入同形、同持有期键的
  `entry_timestamps`。时序持有期键用正整数。统计沿用面板的收益单位，
  已有参数沿用第 12、13 节的名称。
- 输出以 `train` 和 `oos` 为键，各自提供 `statistics`、逐持有期对齐的
  `valid` 与 `split_purged_count`，以及 `quantile_scheme`、`fit_identity`。
  时序拟合身份支持字符串或整数品种标识。
- `align_released_features` 在单一品种与高周期特征流内执行第 2 节门控，
  以低周期信号可用时间为结果索引。输入含 `high_tf_bar_end`、特征自身的
  `signal_available_at` 及特征列。无任何已发布 Bar 时输出缺失。

## 15. 统一评测入口

`EvaluationEngine` 接收已对齐、已标注的 `EvaluationPanel`。每个面板对应
日频或一种 Bar 频率。统一接口按传入收益量纲计算，持有期键用网格步数。
直接构造跨频率研究面板时使用小数收益。`evaluate_bars()` 传入百分数收益，
使主契约中的标准表、切分和诊断沿用同一单位。
标签计算仍按第 1 节选择日频或 Bar 的执行约定。

```python
from backtest_and_analysis.evaluation import EvaluationEngine

run = EvaluationEngine("cross_sectional", frequency="daily").evaluate(
    panel, quantile_scheme="per_cross_section",
    return_mode="cross_section_excess", hac_lag=4,
)
daily = run.splits["full"].statistics
```

`EngineResult.splits` 在全样本时包含 `full`，切分时包含 `train` 和 `oos`。
每个切分带有统计结果、逐持有期有效掩码、清除计数、分位方案和拟合身份。
日频时序可将 `DailyReturnLabels.returns` 的 `"1D"`、`"5D"` 等列直接并入
因子面板。收益、有效掩码与成交时间映射都按正整数交易日步数匹配，接受整数与
`D/d` 后缀的等价键。同一映射内的重复别名会报错。统计结果、掩码和清除计数
统一输出整数键，日频截面沿用输入键。分割仍使用实际收盘可用时间，日频收益
沿用收盘到收盘的小数口径。连续期货的开盘到收盘标签按 Bar 网格计算百分数收益，
跨 session 时需显式提供连续合约源，并按信号所在的原合约取成交价格。
[`QuantileScheme`](../../backtest_and_analysis/evaluation/quantiles.py) 支持
`per_cross_section` 和 `fitted_on_train`。
`cross_sectional` 采用 `per_cross_section`，支持 `raw` 和
`cross_section_excess`。截面结果含 HAC 区间、分桶收益、价差、秩自相关、
换手和方向准确率。时间序列 `time_series` 采用 `raw`，有训练切分时用
`fitted_on_train`，也可给全样本计算传入已冻结的 `quantile_fit`。
全样本时序未传入冻结拟合时切描述性分位，`quantile_scheme` 和
`fit_identity` 为 `None`。

训练与样本外切分的时间戳和掩码沿用第 14 节的约定。全样本时序推断使用
`entry_timestamps` 和 `exit_timestamps`，输出块 bootstrap 区间、条件收益
分布和已验证的非重叠诊断。省略两个持仓时间戳时，`intervals_verified` 为
`False`，相位 IC 按网格位置抽取，bootstrap 区间的原因码为
`holding_intervals_unavailable`。截面持有期使用整数网格步数，日频也支持
`"5D"` 这类键。统一入口的 `hac_lag` 默认 `"auto"`，逐持有期使用 `h - 1`
结构下界。显式整数固定为 `max(hac_lag, h - 1)`。需要直接指定逐期滞后时，使用
[截面统计接口](#12-截面统计接口)。时序 `block_length` 默认 `"auto"`，各持有期以
`h` 为下界。种子为 0，复制 999 次，至少 900 次有效。

日频 runner 字典沿用旧 Spearman 舍入和 pandas 样本标准差，
并保留唯一 IC 作为 IR。分位主路径由引擎计算当日截面超额收益的逐桶均值和逐桶
标准误，标准误为桶内样本标准差除以样本数的平方根，少于两条观测时为缺失。
runner 的显式回退开关返回原始逐桶均值和旧版宽表。

日频 runner 引擎路径在 `result["ic"].attrs["hac_inference"]` 按持有期输出
HAC 校准与可用性元数据。旧 `newey_west_mean_test(values, max_lag)`
二元组和由其生成的月度 `ic_t_stat`、`ic_p_value` 保留为未校准的描述性
诊断量。可计算时可查阅这些数值，显著性解释不可用。

### Bar 单趟评估和功能开关

`evaluate_bars()` 先生成标签，再由统一引擎一次处理每个评估分组。
轻量运行按频率和持有期处理观察样本，标准时序 IC 表取候选序列的第 0 相位。
时序描述性分位按有效标签分桶，索引连续，收益以百分数发布。
请求推断或诊断时，时序按频率和标的分组，截面按频率分组。每组调用一次
`EvaluationEngine.evaluate()`，从同一 `EngineResult` 组装 `descriptive` 标准表及
`splits` 网格统计。时序推断检查应有网格的所有相位及实际持仓区间。诊断渲染
读取该结果中的推断统计。

| `EvaluationEngine.evaluate()` 开关 | 作用 | Bar 用法 |
| --- | --- | --- |
| `all_non_overlapping_phases` | 时序默认检查全部 `h` 个相位，设为 `False` 时仅计算第 0 相位 | 标准时序表使用第 0 相位，网格推断使用全部相位 |
| `signal_diagnostics` | 截面默认计算秩自相关和分桶换手，设为 `False` 时跳过 | Bar 截面关闭 |
| `return_diagnostics` | 默认计算方向准确率及时序收益分布或截面分桶时间均值、价差等明细 | 轻量表关闭额外明细，网格推断开启 |

Bar Python API 和 Harness 通过 `split`、`bootstrap`、`hac_lag`、
`calibration_scenario`、`trial_selection` 等显式选项请求推断，详见
[参数表](../time_series_contract/evaluation_cli_and_results_db.md#统一引擎参数)。
`EvaluationResult.ic_inference` 按 `(frequency, horizon_bars, instrument_id)`
提供标准表 IC 的可用性，截面键的 `instrument_id` 为 `None`。
轻量时序缺少经验证的持仓区间，Bootstrap 区间不可用，IC 仍可作为描述性统计。
`summary.json` 将标准表可用性、网格推断样本的区间及门控、候选账本一并发布为
[`bar_evaluation.v2`](../time_series_contract/evaluation_cli_and_results_db.md#bar_evaluationv2-产物契约)。
