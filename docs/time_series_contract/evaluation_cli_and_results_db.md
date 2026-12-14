# 按 Bar 评估 CLI、产物契约与结果入库（`bar_evaluation_*`）

[English](evaluation_cli_and_results_db.en.md) · 简体中文

> 所属主契约：[时序研究契约总览](../TIME_SERIES_CONTRACT.md) · 同系列专题：[Bar 数据与前瞻标签](bar_data_and_storage.md) · [连续期货与方案 B 因子值](futures_and_factor_values.md) · [FactorBase 与 PIT 契约](factor_base_and_pit.md)

## 按 Bar 评估与 CLI

`TimeSeriesEvaluator(analysis_mode='time_series')` 按标的、频率、持有长度独立计算
Spearman IC（平均秩处理同值），再汇总各资产 IC 的均值和中位数。
标准 IC 表的 `non_overlapping_ic` 先按候选信号时间排序、每隔 h 根取样，再筛选有效记录；
不能先删除剔除行再取步长。默认 `min_ic_samples=3`，常数因子、常数收益及样本不足
分别报告 `constant_factor`、`constant_return`、`insufficient_samples`，IC 为空。
全样本 `qcut(..., duplicates='drop')` 不打散同值，报告实际组数，分组固定标为
`quantile_scope='full_sample_descriptive_only', descriptive_only=true`，不能作为可交易分组规则。

`BarCrossSectionalEvaluator(analysis_mode='cross_sectional')` 在同一
`(frequency, horizon_bars, signal_timestamp)` 上只用 `status='valid'` 标的算截面 IC，
沿时间等权汇总 `mean_ic, median_ic, std_ic, icir, positive_ic_ratio`。
标准差使用 `ddof=1`，少于两个有效截面或标准差为零时 ICIR 为空。
默认 `min_cross_section_size=3`；标的不足、常数因子或常数收益报告对应不可算状态。
每截面的候选/有效/剔除数与状态保存在评估摘要的 `cross_sections`。
分位组按截面先计算、再等权汇总，范围为 `cross_sectional_time_aggregated`。
重复值导致某些截面组数减少时，高分位组只汇总实际存在该组的截面；消费时同时检查
`cross_section_count`、`min_actual_quantiles`、`max_actual_quantiles`，不能假设各组覆盖相同。
轻量与推断运行的标准表均报告上述全样本描述性统计。启用推断后，同次摘要也报告应有网格上的统计与候选证据。

```bash
python3 -m tools.agent_harness.cli time-series-analysis --config work/minute-bars/nq.json
# 同一 Bar 配置也可经 single-factor-analysis --config 分流
```

配置为 JSON 对象，可直接使用顶层字段，或放在 `time_series_analysis` 对象中
（块内同名字段优先；块内选择 `calendar` 或 `calendar_by_instrument` 时也替换顶层的
另一种日历配置）。NQ 合成行情示例：

```json
{
  "analysis_mode": "time_series",
  "bars_csv": "work/minute-bars/nq.csv",
  "calendar": "NQ",
  "start_date": "2026-12-01",
  "end_date": "2026-12-02",
  "view": "ETH",
  "horizons": [1, 5, 15, 60],
  "entry_offset_bars": 1,
  "n_quantiles": 5,
  "min_ic_samples": 3
}
```

行情内提供 `factor_value` 即可；独立因子文件用 `factors_csv` 指定，按
`(timestamp_utc, instrument_id)` 关联，也接受 `(timestamp, symbol)` 别名。
同时提供独立因子文件时以该文件为准，缺因子不回填行情内的值。
每个外部值须在其对应信号 Bar 的实际结束时刻已经可得。评估入口拒绝携带
`signal_available_at[_utc]`、`available_at[_utc]`、`published_at[_utc]` 或
`high_tf_bar_end` 的待对齐因子表。按品种将原始特征的 Bar 结束和发布时间提供给
`backtest_and_analysis.evaluation.split.align_released_features`，以下游日历
的实际信号 Bar 结束时间查询可用值，再按信号 Bar 开始时间和品种提交因子值。
横截面将 `analysis_mode` 改为 `cross_sectional`，可配置 `min_cross_section_size`。
多市场可用 `"calendar_by_instrument": {"NQZ26": "NQ", "000001": "XSHG"}`
代替 `calendar`；每个标的必须有映射，共用声明的 `start_date/end_date` 覆盖。
NQ/ES 要求显式覆盖日期；XSHG 未声明时沿用其已验证默认覆盖。
ETH/RTH 由日历决定，视图外信号不进入候选或剔除计数。日历越界拒绝执行。

`--bars-csv, --factors-csv, --analysis-mode, --view, --calendar, --horizons 1,5,15,60,
--entry-offset-bars, --n-quantiles` 覆盖配置；`--calendar` 覆盖整个标的映射。
CSV 路径及配置 `output_dir` 相对仓库根目录解析（不相对配置文件目录）；
命令行 `--output-dir` 相对调用方工作目录解析。输入仅限调用方指定的本地 CSV。
`single-factor-analysis` 在配置中出现 `bars_csv`、存在 `time_series_analysis` 块、
顶层显式声明 `analysis_mode='time_series'`，或命令行指定 `--bars-csv` /
`--analysis-mode time_series` 时分流。缺少 CSV 的显式 Bar 请求在该分支报前置校验失败；
空块或非法块也由 Bar 分支校验，不转交日频执行。未声明这些 Bar 意图的配置继续执行
原日频入口，包括仅含 `analysis_mode='cross_sectional'` 的配置。
Bar 模式始终必须显式指定；缺失/非法分别返回 `missing_analysis_mode` /
`invalid_analysis_mode`（退出码 2），绝不按标的数推断。

复用 Harness 的 `--run-id, --output-root, --json-out, --dry-run, --fake-result,
--timeout-sec`。dry-run/fake 不读 CSV、不清理评估产物；真实执行受子进程超时约束。
默认评估目录为本次 attempt 的 `evaluation/`；`--output-dir`（或配置 `output_dir`）
可覆盖，若与 Harness attempt 或其运行级目录相同，则仍使用 attempt 的 `evaluation/`，
避免覆盖任一级包装器摘要。目标为普通文件或完成标记为目录时返回结构化前置错误
（退出码 2），不删除用户文件或递归删除目录；清理异常记录在 `error.details` 中。
预演、模拟及实际执行均在写摘要前校验 `--json-out`。指向评估产物时返回退出码 2，
保留已有产物与完成标记。`diagnostics_report.csv`、`diagnostics_report.md` 和
已退役的旁路文件名均作为保留路径参与碰撞校验。若输出目录含旧旁路文件，选用新目录
重跑，以保留原有历史证据。
默认 Harness 摘要和运行级导航遵循 `docs/PUBLIC_SCOPE.md 的 Harness 输出布局`。

| 标准文件 | 内容 / Harness artifact_type |
|---|---|
| `per_bar_labels.csv` | 全部候选 LabelRecord 字段和因子值 / `per_bar_labels` |
| `ic_by_horizon.csv` | 时序逐资产及汇总 IC，或沿时间汇总的截面 IC / `ic_by_horizon` |
| `quantile_stats.csv` | 分位组样本数、平均/中位收益、正收益比例及实际组数 / `quantile_stats` |
| `summary.json` | 配置、身份、标准统计、切分推断、门控与候选账本 / `evaluation_summary` |

CSV 时间为 ISO8601 UTC `Z`，JSON 不可算数值为 null。四文件各自登记绝对路径与
SHA256，核心摘要复制到 Harness `metrics`。评估 `summary.json` 最后原子发布，作为唯一
完成标记；与 Harness 顶层 `summary.json` 分离。通过路径校验后，真实重试在读取 CSV 前
清理显式目标的旧完成标记。即使配置解析失败，也会清理 `--output-dir` 显式指定的标记。
执行失败或超时会撤销完成标记。旧 CSV 可留作诊断，须配合当前完成标记消费。

### 时序深度诊断报告

使用 `time-series-analysis --config <path> --diagnostics-report`，或设置 JSON 布尔字段
`"diagnostics_report": true`。该选项适用于 `time_series`，诊断直接复用当次评估的应有网格统计。
全样本报告采用 `time_series_diagnostics.v1`。配置训练/OOS 切分后采用
`time_series_diagnostics.v2`。评估 `summary.json` 和 Harness
`metrics.diagnostics_report` 携带同一报告，切分诊断 CSV 增加
`split`、`split_purged_count` 两列，Markdown 分别展示训练和 OOS。
候选和剔除计数基于清除前的标签，清除数单列报告。`diagnostics_report.csv`
和 `diagnostics_report.md` 分别以 `diagnostics_report_csv` 和
`diagnostics_report_markdown` 登记 SHA256，在完成标记之前发布。
CSV 的 `scope` 为 `overall`、`bucket` 或 `offset`，
`index` 依次为空、从 1 开始的桶号或从 0 开始的网格偏移。
JSON 用 null、CSV 用空字段、Markdown 用破折号表示不可计算的数值。
显式 `--results-db` 持久化主契约标准统计及推断字段，诊断报告作为发布产物保留。

对每组标的和频率，所选视图的应有网格从首个到末个候选信号，包含中间缺 Bar 的槽位。
各持有期在该网格上报告全部 `0..h-1` 个偏移的有效样本数、Spearman IC 与状态，
并核对实际持仓区间在各偏移内互不重叠。候选及剔除计数沿用标准 LabelRecord 分类。
块 bootstrap 在网格上重采样，按有效配对重新排名。缺省自动选块，各持有期以自身的 `h` 为下界。
可通过 `bootstrap.block_length` 显式配置，解释区间时以报告逐持有期记录的
`bootstrap.block_length` 实际值为准。未配置切分时，即使指定了块长，全样本
诊断仍采用 `time_series_diagnostics.v1`。其他默认值为种子 0、999 次抽样、
至少 900 次有效重复和双侧 95% 区间。
全局及各描述性分位桶均报告方向命中数、分母、上涨基准率、提升，
以及条件收益 P5/P25/P50/P75/P95 和四个尾部均值；`diagnostics_report.return_unit`
与 `diagnostics_report.md` 首行（`Returns are in {return_unit}.`）严格跟随评估的
`return_unit`（CSV 默认 `percent`，Slot 按执行剖面发布 `percent` 或 `decimal`）。
全样本 v1 报告使用描述性分桶。训练/OOS 验收见[统一评测引擎第 16 节](../evaluation_engine/calibration_and_benchmarks.md#16-s7-时序诊断与-nq-1min-验收)。
S7 的 NQ 1min 报告标记 `real_market_data_used=false`。真实 NQ 1min 在外置盘挂载后补跑。

### 统一引擎参数

[`evaluate_bars()`](../../backtest_and_analysis/time_series/evaluator.py) 接收原始 Bar、
可选因子长表、`BarReturnLabeler` 和显式 `analysis_mode`。通过标签器和交易日历构造
应有网格、信号可用时刻，以及逐持有期的 `entry_timestamps` 和 `exit_timestamps`，
再交给 [`EvaluationEngine.evaluate()`](../../backtest_and_analysis/evaluation/engine.py)。
推断按时序的 `(frequency, instrument_id)` 或截面的 `frequency` 分组，
每组只调用一次引擎，标准表与切分统计由该次返回值组装。轻量运行可直接基于观察样本
出表；预计算标签可交给对应模式的描述性评估器。

| 参数 | Python API 与 JSON 配置语义 |
| --- | --- |
| `split` | `train_end` 与 `oos_start` 两个带时区的边界。Python API 也接受 `SplitConfig`。 |
| `bootstrap` | 仅时序。支持 `block_length`（缺省 `"auto"`，可指定正整数）、`n_boot`（默认 999；自适应 v2 校准域要求 `>= 999`）、`seed`、`min_valid_replicates`（默认 900；自适应 v2 校准域要求 `>= 900`）和区间 `alpha`。 |
| `hac_lag` | 仅截面。缺省 `"auto"`，可指定非负整数以固定 Bartlett HAC 窗口。可估区间的各期滞后至少为 `h - 1`。 |
| `direction`、`standardization` | 方向缺省为 1。可选标准化仅用于时序训练/OOS 切分。 |
| `calibration_scenario` | 显式声明依赖场景，供区间按方法匹配已登记的校准依据。自适应 HAC 的独立场景名为 `iid`，固定 HAC 使用 `independent_null`。 |
| `trial_selection` | 配置候选族的 `method` 和 `alpha`，默认 `holm`、0.05。 |
| `factor_id` | 账本中的候选因子标识，默认为 `factor_value`。单独设置此字段只指定候选标识。 |

配置中的 `split`、`bootstrap`、`hac_lag`、`direction`、`standardization`、
`calibration_scenario`、`trial_selection` 中任一项为非 null 即请求应有网格推断和账本。
有效的空对象（如 `"trial_selection": {}`）采用该项默认设置。Python 调用方也可传入
预登记的 `trial_family`。仅请求诊断（Python `diagnostics=True` 或 Harness
`diagnostics_report`）时有 `full` 推断统计，`trial_ledger` 为 `null`。

截面按频率和信号实际可用时刻对齐，于每个截面使用 `per_cross_section` 分桶。
时序全样本使用 `full_sample_descriptive_only`。时序切分采用 `fitted_on_train`，
每个频率和标的在训练期冻结分位边界、方向及可选标准化参数，训练和 OOS
复用同一 `fit_identity`。样本外极端值进入端点桶，空桶保留编号。

切分按日历上的实际信号可用时刻对齐。不完整的当前 Bar 上的内嵌因子以缺失值输出，
并排除在训练拟合和截面分桶之外。当前可得的因子即使缺少某个未来持有期的收益，
仍参与信号分桶和训练拟合。训练候选的计划退出晚于首个 OOS 应有信号的
`signal_available_at` 时按持有期清除。退出恰好等于边界时保留。即便退出价缺失，
跨界的计划退出仍计入清除数。各评估面板的训练与 OOS 段都须包含应有信号。
时序区间使用持仓时间验证各非重叠相位，块重采样保留网格缺口并在每次复制中重排
有效配对。自动块长须覆盖当前持有期的 `h`。显式整数块长须满足所有持有期下界。切分与推断细节见
[统一评测引擎](../evaluation_engine/interfaces_and_entrypoints.md#14-训练与样本外评测接口)。

### bar_evaluation.v2 产物契约

[`inference.py`](../../backtest_and_analysis/time_series/inference.py) 组装推断统计和候选族。
[`artifacts.py`](../../backtest_and_analysis/time_series/artifacts.py) 始终将
`result_schema_version="bar_evaluation.v2"` 写入评估 `summary.json` 和 `result_identity`。
Harness 复制摘要字段至 `metrics`（配置见冻结的 `config/resolved.json`）。

- 顶层含 `analysis_mode`、`frequency`、`return_unit`、
  `config`、`data_identity`、`calendar_identity`、`result_identity`、
  `ic_by_horizon`、`quantile_stats`、`cross_sections`、`exclusion_summary`、`portfolio_metrics`（可选描述性组合指标数组，旧产物缺省视为 `[]`）。
  `interval_usability` 是按频率、持有期和标的标注的标准 IC 表可用性。请求诊断时
  摘要还包含 `diagnostics_report`。
- CSV 评测发布 `frequency="bar"` 与 `return_unit="percent"`。Slot 评测发布实际周期及
  执行档案的收益单位，`data_identity` 记录 `slot_id`、`slot_config_hash`、
  `slot_data_fingerprint`、`sources`、`data_versions` 及行情覆盖范围。
  Slot 的标签 CSV 包含原始成交端点和 `entry_return_price`、`exit_return_price`。
  `return_pct` 和收益统计列依照 `return_unit` 解释。入库按收益端点校验收益率，
  原始成交价格继续记录在 `entry_price`、`exit_price`。
- `evaluate_bars()` 在 `calendar_identity` 中记录分桶策略，以及单个或逐标的日历的
  覆盖日期和 RTH 参考日历。即使 Python 发布时省略 `config`，入库仍可在日历哈希
  匹配后从标签重建应有网格，复算与缺口有关的 HAC 统计和校准观测。
  入库校验和运行表共用同一个分桶策略。旧产物未记录策略时按发布配置回退，
  与产物或其他配置项冲突的显式策略会导致拒收。
  产物记录 `null` 而发布配置显式指定策略时，入库按已核验日历和标签的实际频率
  确认 `BarSchedule` 的默认策略，并仅在配置与默认值一致时记录该值。
  标签为空时，使用摘要 `data_identity` 中通过产物哈希校验的原始输入标的与频率。
- 轻量评估的 `splits={}`、`trial_ledger=null`。推断的 `splits` 为 `full`
  或 `train` 与 `oos`。每段提供 `train_end`、
  `oos_start`、`quantile_scheme`、`fit_identity`、逐持有期 `split_purged_count`
  和 `horizons` 统计行。每行记录实际 Bar 频率、持有期和 UTC 网格边界，以及
  对应的 IC、分桶、方向和区间。时序行还含 `intervals_verified` 和各非重叠相位，
  `instrument_ic_summaries` 汇总各频率及持有期的多标的 IC 和逐相位 IC。
- `hac` 或 `bootstrap` 中的 `reason` 说明能否估计。
  `calibration_status` 默认为 `uncalibrated`。当声明的场景、估计方法、实际
  窗口、应有样本数和标称覆盖率匹配已登记依据时，报告 `calibrated_pass` 或
  `calibrated_fail` 及 `calibration_evidence`。当自适应区间返回 `uncalibrated` 时，
  `calibration_mismatch_reasons` 记录观测不可构建原因或最接近已登记域的未通过条件
  （`calibrated_pass` 时为 `null`）。每行的 `interval_usability`
  独立报告 `descriptive_stats_usable` 与 `significance_interpretation_usable`。
  后者还须满足区间可估计及登记校准的样本完整性、复制数等适用条件。
  `calibrated_pass` 仅表示命中已验证的合成适用域（Registered Synthetic Calibration Domain）。
  该结论不自动外推到超出校准矩阵前提的真实市场重尾跳跃或信息性缺失场景。
  证据与门控见[评测政策](../EVAL_POLICY.zh-CN.md#统一评测引擎)和
  [校准登记](../evaluation_engine/calibration_and_benchmarks.md#61-一次性合成校准)。
- UTC 时间序列化为 ISO8601，无法计算的数值以 JSON `null` 表示，保留相应原因码。

### TrialLedger 候选登记与校正

请求带账本的推断时，在评估前登记配置中的全部 `(factor_id, horizon)` 候选，切分时使用
训练期统计，全样本运行则使用 `full`。Python 调用方可在查看结果前创建包含
全部因子与持有期的 `BarTrialFamily`，再将同一实例作为 `trial_family` 随每个
因子的 `factor_id` 传入。每次只记录该因子本次已登记的持有期。共享族首次成功
记录时绑定全样本或训练窗口。复用时训练边界须按 UTC 一致。手工记录应使用独立候选族。

`trial_ledger` 提供 `method`、`alpha`、`split`、`attempt_count`、
`selection_complete` 和 `best`。逐候选记录统计量、观测数 `n_observations`
（`n_effective` 为同值旧字段）、区间、原始 `p_value`、审计校正
`adjusted_p_value`、推断校正 `inference_adjusted_p_value`、推断实际使用的 `p_value_for_adjustment`、
`p_value_truncated_to_certified_alpha`、`certified_p_value_alphas`、`significant`、
结构化解释 `significance_reason`（`pending_candidates` / `raw_p_value_unavailable` /
`not_inference_eligible` / `certified_alpha_floor_exceeds_family_alpha` /
`inference_adjusted_p_value_exceeds_alpha` / `null`）、`significance_detail` 和
`reason`。单流截面候选的原始 p 值由 HAC 区间的分布计算。`p_value_method` 记录
`two_sided_student_t_hac`（自动窗口，有效自由度）或 `two_sided_normal_hac`（固定窗口）。
显著性解释仍受校准门控。自适应 HAC 依据方法版本和可核验的网格、缺失模式、截面宽度等观测匹配
已登记适用域。已为 `ts_boot_adaptive_v2` 登记合成适用域，区间须匹配
登记条件才可获得 `calibrated_pass`。时序区间仍不提供独立尾部检验的原始 p 值，
同一候选涉及多个评估流时也不自动合并原始 p 值。
未评测和缺原始 p 值的候选分别列入 `pending_candidates` 和
`missing_p_value_candidates`。整族均有原始 p 值时才执行 Holm 或 BH 校正并报告
最优候选。详见[尝试账本与多重检验](../evaluation_engine/calibration_and_benchmarks.md#62-择优的尝试账本与多重检验)。

### 身份绑定

`ResultIdentity` 为 frozen dataclass，字段如下：

| 字段 | 含义 |
|---|---|
| `config_hash` | 冻结配置的 SHA256 |
| `input_file_hashes` | 输入文件名/路径 → SHA256 映射 |
| `calendar_hash` | 冻结日历的 SHA256 |
| `code_version` | 代码版本，非空字符串 |
| `result_schema_version` | 结果结构版本，非空字符串 |

哈希字段采用 64 位小写十六进制字符串。文件映射在构造时复制为只读映射，
避免外部字典变化导致身份漂移；路径按调用方提供的原始字符串绑定。
`sha256_file(path)` 分块读取原始文件字节，无写入。
`identity_hash()` 将全部字段转为 JSON（递归键排序、紧凑分隔符、ASCII 转义），
对 UTF-8 字节计算 SHA256；输入映射插入顺序不影响结果，任一字段变化会改变身份。
CLI 的 `config_hash` 绑定合并命令行覆盖后的配置，递归排序、紧凑 JSON 编码；
`input_file_hashes` 使用解析后的绝对 CSV 路径，并在评估前后复查源文件未变化。
`code_version` 取 Git HEAD。已跟踪文件相对 HEAD 有未提交差异时附加 `-dirty`。
`backtest_and_analysis/`、`factor_synthesis/`、`factors/`、`data_pipeline/`、
`utils/` 或 `tools/` 下有未跟踪且未被 Git 忽略的 `.py` 文件时也附加 `-dirty`。
正式证据应使用已提交版本。`calendar_hash` 来自真实日历身份（含覆盖、依赖版本和修正表），
多市场不同日历时绑定整个映射，`result_schema_version` 使用评估器当前格式版本。

## 阶段 6.6：Bar 评估结果入库（`bar_evaluation_*`、`--results-db`、只读查询与监控）

由模块 [`utils/bar_evaluation/`](../../utils/bar_evaluation/)、嵌入式只读看板 [`tools/dashboard/`](../../tools/dashboard/) 与只读兼容监控页 [`utils/bar_evaluation_app.py`](../../utils/bar_evaluation_app.py) 实现。零引入 SQLite，零改动日频 `factor_analysis_results`、`factor_values`、`price_data_daily`、`price_data_5m` 及既有缓存键。

### 表结构与双模式兼容性

结果写入显式指定的 DuckDB。首次写入时创建以下六张 Bar 表（前四张为核心 `_BASE_TABLES`），其他表保留原样。

1. **`bar_evaluation_runs`**（每次评估一行，主键 `identity_hash VARCHAR PRIMARY KEY`，即 `result_identity.identity_hash`）：
   - 模式与网格：`analysis_mode`、`frequency`（单频率存单值字符串如 `'1min'`；多频率存规范 JSON 数组）、`view`、`boundary_policy`、`bucket_strategy`、`calendar_id`、`calendar_hash`；
   - 身份与版本：`config_hash`、`input_file_hashes`（JSON）、`data_identity`（JSON，如实记录来源、`data_versions` 及已存在的 `build_id`/`build_ids`/`roll_build_ids`/`continuous_futures`，不编造缺失字段）、`code_version`、`code_version_source`、`result_schema_version`；
   - 统计与产物存证：`exclusion_summary`（JSON）、`summary_path`、`summary_sha256`、`per_bar_labels_path`、`per_bar_labels_sha256`、`ic_by_horizon_path`、`ic_by_horizon_sha256`、`quantile_stats_path`、`quantile_stats_sha256`、`run_id`、`ingested_at_utc`（`TIMESTAMPTZ`）。
   - v2 新增可空列 `has_split BOOLEAN` 表示是否使用 train/OOS，
     `split_config_json VARCHAR` 保存各段除 `horizons` 外的元数据，
     `trial_ledger_json VARCHAR` 保存候选账本，
     `calibration_summary_json VARCHAR` 保存标准表的 `interval_usability`。只读查询将 JSON 文本解码。
   - `per_bar_labels.csv` **不入库**，仅在 `bar_evaluation_runs` 记录路径与 SHA256。
2. **`bar_evaluation_ic`**（主键 `(identity_hash, row_index)`）：
   - 采用**列取并集 + 可空 + `analysis_mode` 列**结构，同时容纳 `time_series`（`TS_IC_COLUMNS`）与 `cross_sectional`（`CS_IC_COLUMNS`）两种模式；非当前模式的专属列存为 `NULL`。
3. **`bar_evaluation_quantiles`**（主键 `(identity_hash, row_index)`）：
   - 采用**列取并集 + 可空 + `analysis_mode` 列**结构，同时容纳 `TS_QUANTILE_COLUMNS` 与 `CS_QUANTILE_COLUMNS`；非当前模式的专属列存为 `NULL`。
4. **`bar_evaluation_cross_sections`**（主键 `(identity_hash, row_index)`）：
   - 对应 `CS_COLUMNS`，仅 `cross_sectional` 模式有行（`signal_timestamp TIMESTAMPTZ NOT NULL`），`time_series` 模式写入 0 行。

5. **`bar_evaluation_split_metrics`**（主键由 `identity_hash VARCHAR` 和 `row_index BIGINT` 组成）
   - 每行对应 `summary.json` 中一个 split 的一条 horizon 统计。`split`、`frequency`、
     `interval_method`、`calibration_status` 为非空 `VARCHAR`，`instrument_id VARCHAR`
     在截面行为空。`horizon_bars`、`split_purged_count`、`n_observations` 为非空 `BIGINT`。
   - `ic`、`n_dependence_adjusted`、`interval_lower`、`interval_upper` 为可空 `DOUBLE`。
     `ic_reason`、`p_value_method` 为可空 `VARCHAR`。`descriptive_stats_usable` 和
     `significance_interpretation_usable` 为非空 `BOOLEAN`。`p_value`、`adjusted_p_value`、
     `inference_adjusted_p_value` 为可空 `DOUBLE`，`significant` 为可空 `BOOLEAN`。
   - `fit_identity_json VARCHAR` 保存可用的训练拟合身份，`metrics_json VARCHAR NOT NULL`
     保存该行完整统计和校准证据。两列以 JSON 文本存储。候选能唯一对应评估流时，
     在候选选择段保存其校正 p 值和显著性判定。轻量评估在此表写入 0 行。
6. **`bar_evaluation_portfolio_metrics`**（主键 `(identity_hash, row_index)`，可选向后兼容增量表，不纳入 `_BASE_TABLES`）：
   - 记录只展示、不进门禁的 8 项描述性组合指标：按 `split`（`full` / `train` / `oos`，不新开 OOS）、`frequency`、`scope`（`cross_sectional` / `per_instrument` / `multi_instrument_summary`）与 `instrument_id` 存储 `horizon_bars`（固定为 `1`，含缺失 `h=1` 占位行）、`book`、`capital_base`、`status`、`n_days`、`n_periods`、`sharpe`、`returns`、`drawdown`、`turnover`、`margin_bps`、`fitness`、`long_count_{mean,median,min}`、`short_count_{mean,median,min}`、`yearly_json` 与 `count_series_json`；入库时强制核验 `frequency`、`instrument_id`（时序逐标的）归属已验真的 `per_bar_labels.csv` / `ic_by_horizon` 评测流。
   - **向后兼容**：已有 v2 库尚未含该表时，只读查询返回空列表 `[]` 不报错；写入新 run 时若库已满足 v2 schema，则自动校验并创建该表后原子入库；旧 `summary.json` 缺 `portfolio_metrics` 字段时正常入库 0 行。A 股多数标的无法做空下，多空类指标仅用于信号质量描述，不作为可实现收益或晋升依据。

### 旧 v1 DuckDB 的显式迁移

写入仅接受已发布的 `bar_evaluation.v2` 产物。写入前核对 DuckDB 主 schema 的必需表、
列类型和主键。v1 库缺少 v2 列或表时，写入事务回滚，Harness 返回退出码 `2`
并提示迁移。包含原四张表的 v1 库仍可只读查询，新增运行列以 `null` 返回，推断行为空。

1. 暂停结果库写入，关闭连接，并保留已关闭的旧库快照。
2. 在显式指定的现有库或其工作副本上执行迁移。

   ```bash
   python -c 'import sys; from utils.bar_evaluation import migrate_bar_evaluation_db; migrate_bar_evaluation_db(sys.argv[1])' work/bar-evaluation/results.duckdb
   ```

3. 用 `read-bar-evaluations` 复核历史 identity 和行，用 `monitor-refresh` 检查
   `bar_evaluation_split_metrics` 已存在，并核对旧运行新增的列为 `null`。验收后恢复 v2 写入。

迁移在同一库的独占写锁下验证原四表及主键，单事务添加可空列和 split 表，且可重复执行。
旧记录的版本与产物散列保持原值，历史行不会回填推断。校验或 DDL 失败时事务回滚。
迁移已提交后如需回到旧库，关闭连接后从迁移前快照恢复。先保留已迁移库以保存任何
后续 v2 写入，避免恢复旧快照时丢失该批证据。

### 写入规则、锁选择与幂等/冲突语义

- **写锁选择理由**：写入串行锁沿用 `utils.duckdb_results_writer.acquire_exclusive_write_conn`（基于 `<db>.write.lock` 的 `fcntl.flock` + DuckDB 文件锁重试 + `_reject_sqlite_file`），而不使用 `utils.data_store.write_store`，因为 `write_store` 会创建并更新 `meta.*` 编目与缓存版本表，违背阶段 6.6“只管理 `bar_evaluation_*` 表、不碰库内其他任何表”的隔离边界。库被其他进程占用时沿用该重试/等待机制，不静默跳过。
- **发布校验**：入库前只读取已发布产物（`summary.json` 及三个 CSV 均须存在）。调用方必须通过 `artifacts` 或 `expected_hashes` 提供 Harness 发布的全部四份 SHA256，缺失或格式非法立即拒绝；重新计算四文件 `sha256_file` 并与其核对一致，校验 `ResultIdentity.identity_hash()` 复算一致，并核对 CSV 与 `summary.json` 的统计、计数和身份一致，同时校验切分网格、区间和候选账本。取得写锁后再次核验四文件未在解析或等待期间改变；任一核对失败立即拒绝。
- **持久化目标校验**：已有目标必须是带原生 DuckDB 文件头（偏移 8 的 `DUCK` 标识）的普通文件；CSV、JSON、空文件及其他非原生格式在开库前以退出码 `2` 拒绝，原文件不变。扩展名不作为判断依据。取得写连接后，必须由 `current_database()` 与 `PRAGMA database_list` 确认当前活动库对应显式指定的持久化文件，拒绝内存库或其他库的连接，再开始写入事务。普通目标前置条件失败仍撤销评估完成标记。
- **单事务原子性**：建表、幂等/冲突检查与五张表的 `INSERT` 在同一个 DuckDB `BEGIN TRANSACTION ... COMMIT` 事务内完成；任一步异常立即 `ROLLBACK`，不留任何残留行。不提供任何 `UPDATE`/`DELETE` 接口。
- **幂等与冲突检测**：比较时对 `DOUBLE` 的 `NaN`/`NULL` 统一归一（`-0.0` 归为 `+0.0`，按 IEEE-754 位模式比对），JSON 字段按解析后的结构比对。同一 `identity_hash` 下语义字段（含 4 份 SHA256 与配置/数据/日历身份）及 `bar_evaluation_ic`、`bar_evaluation_quantiles`、`bar_evaluation_cross_sections` 和 `bar_evaluation_split_metrics` 全部行完全一致时为纯 no-op（`status='noop'`，各表行数不变，`ingested_at_utc` 与 `run_id` 保留首次记录）；任一字段或指标存在差异即抛出 `BarEvaluationConflictError(ValueError)` 并回滚。

### CLI 参数优先级、退出码与页面启动

- **`--results-db` 参数与优先级**：
  - `time-series-analysis` 与分流至 Bar 路径的 `single-factor-analysis` 均支持可选 `--results-db <path>`，也可在配置 JSON（顶层或 `time_series_analysis` 块）中写 `results_db`。
  - 两者同时存在时，**命令行 `--results-db` 优先**（按调用方工作目录解析），配置 `results_db` 按仓库根目录解析。`results_db` 在传给子进程 `tools/agent_harness/time_series_analysis.py` 前从 `resolved.json` 剥离，不进入 `config_hash` 计算；未传 `--results-db` 且配置未声明 `results_db` 时，照常发布 `bar_evaluation.v2` 产物，不创建 DuckDB 文件。
  - 日频 `single-factor-analysis` 保留历史因子计算、股票池和 `execution_result.v1`。显式传入 `--results-db` 时，将同一次运行的因子与价格快照交给默认 A 股 Slot，按因子和股票池发布并写入五表。各次写入结果见 `metrics.results_db.runs`，单组同时提供 `identity_hash` 和 `status`。
    - 日频入口走 Slot 截面默认已启用自适应 HAC 与单因子 Holm 账本，并在 `data_identity.pool_name` 记录非空股票池名供看板归池；
    - 支持通过日频配置 JSON（顶层或 `analysis_settings` 块，后者优先）透传截面推断覆盖项（`hac_lag`、`calibration_scenario`、`trial_selection`、`direction`、`split`；仅时序参数 `bootstrap`/`standardization` 会被 `evaluate_slot` 显式拒绝并撤销完成标记），未声明的键不进入 `config_hash`。
  - 子进程评估成功后由父进程入库：成功时 Harness `metrics["results_db"]` 记录 `path`、`identity_hash` 与 `status`（`inserted` 或 `noop`）。
  - **输出路径隔离**：在任何完成标记清理、子进程发布、Harness/JSON 镜像写入之前，拒绝结果库与四份评估产物、Harness attempt/run summary、`config/resolved.json`、`output_bindings.json`、`--json-out` 重合（包括符号链接、硬链接和文件/目录祖先冲突）。命令行及配置指定的库均受保护；dry-run、fake-result、只读查询以及日频兼容路径也不能通过镜像覆盖库。路径冲突返回退出码 `2`，仅向 stdout 返回失败 JSON，**不写错误镜像、Harness 文件，也不删除完成标记**。
  - 写库失败时按现有规则撤销 `evaluation/summary.json`，并按 `EVAL_POLICY.md` 返回区分写库原因的失败结果：
    - 退出码 `2`（`bar_evaluation_store_precondition_failed`）：路径非法、旧库 schema、非 DuckDB 文件或发布产物/SHA256 校验失败；
    - 退出码 `4`（`bar_evaluation_store_conflict`）：同 `identity_hash` 内容冲突（`BarEvaluationConflictError`）；
    - 退出码 `3`（`bar_evaluation_store_write_failed`）：其他 DuckDB 写入执行异常。
- **只读查询与监控**：
  - `read-bar-evaluations --results-db <path>` 支持 `--identity-hash`、`--analysis-mode`、`--frequency`、`--calendar-id`、`--start-utc`、`--end-utc`（按 `ingested_at_utc` 闭区间过滤，接受 `YYYY-MM-DD` 或带时区 UTC 时间）与 `--json-out`。以 DuckDB `read_only=True` 打开。库不存在、为非 DuckDB 文件或缺少原四张必需表时返回退出码 `2`。
  - 推断筛选支持 `--split {full,train,oos}`、`--calibration-status {uncalibrated,calibrated_pass,calibrated_fail}`，
    以及 `--descriptive-stats-usable`、`--significance-interpretation-usable`、`--has-trial-ledger`
    和对应的 `--no-...` 形式。匹配的运行返回标准表和筛选后的 split 行。
    没有推断行的轻量运行可按标准表的校准可用性匹配，指定 split 时只匹配推断行。
  - `monitor-refresh --database-path <path>` 在 `metrics.bar_evaluation` 报告五张表各自的
    `exists` 和 `row_count`，以及 `run_count`、`latest_ingested_at_utc`。
    `all_tables_exist` 检查原四表，因此兼容旧库。空库或没有 Bar 表的库仍可返回
    退出码 `0`，此时 `any_table_exists=false`。
- **只读看板页面启动方式**：
  - **嵌入式 AlphaKiln 终端（FastAPI + 离线预构建 SPA）**：
    ```bash
    python3 -m tools.dashboard --results-db work/results.duckdb
    # 或通过环境变量（命令行 --results-db 优先于环境变量）：
    QUANT_BAR_RESULTS_DB=work/results.duckdb python3 -m tools.dashboard
    # 仅执行只读预检并输出 JSON（不启动 uvicorn）：
    python3 -m tools.dashboard --check-only --results-db work/results.duckdb
    ```
    默认仅绑定回环地址 `127.0.0.1:8765`，严格以 `read_only=True` 打开 DuckDB（零写入、零自动迁移、保留原库字节 SHA-256），仅暴露只读 `GET` API 与离线 `tools/dashboard/static/` 静态资源（终端零 Node.js 依赖、零外链 CDN）。
  - **历史兼容 Streamlit 页面**：
    ```bash
    streamlit run utils/bar_evaluation_app.py -- --results-db work/results.duckdb
    # 或通过环境变量（命令行 --results-db 优先于环境变量）：
    QUANT_BAR_RESULTS_DB=work/results.duckdb streamlit run utils/bar_evaluation_app.py
    ```
    页面按评估模式、频率、日历和运行筛选，展示原始统计、身份、候选账本和按 split
    分组的 IC、区间、校准与显著性门控。页面及查询以 `read_only=True` 打开库，
    导入模块不触发数据库连接。
