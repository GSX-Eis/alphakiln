# 评测政策（Evaluation Policy）

[English](EVAL_POLICY.md) · 简体中文

## 统一评测引擎

- 使用信号可知时钟（signal availability clock）划分训练样本与样本外（OOS）样本。针对每个预测期（horizon），剔除实际退出时刻晚于首个预期 OOS 信号可知时刻的训练标签，保留恰好落在该边界上的退出。日频退出映射至计划交易时段收盘，Bar 退出映射至计划 Bar 结束时刻，并考虑提前休市情况。保留各预测期的资格计数与净化（purge）计数，包括退出价格缺失的计划跨界样本。
- 截面评估使用基于信号时刻股票池及有限可用因子的 `per_cross_section`，缺失未来标签会影响有效样本对计数。时序切分使用 `fitted_on_train`，仅在训练集上冻结分箱边界、方向与任何标准化参数，并对训练集与 OOS 报告相同的 `fit_identity`。全样本时序分箱仅作描述统计。
- 在查看结果前先冻结置信水平、时间网格与统计推断配置。截面均值 IC 在完整网格上使用 Bartlett HAC，滞后阶数不少于 `h - 1`。时序 Spearman IC 使用长度不少于 `h` 的成对移动分块（paired moving blocks），保留缺失槽位并在每次重抽样中重新排序。记录随机种子、重抽样次数及最小有效计数。
  选择开启的 `ts_boot_adaptive_v3_p` 基于同一学生化枢轴量（studentized pivots）报告诊断性双侧 P 值，要求至少 9,999 次请求重抽样、90% 有效重抽样比例以及匹配的预登记单标的实验设计。在将该法用于候选筛选前，需分别在 0.05、0.01 与 0.0025 水平上验证原始 P 值的第一类错误（size）。
  该验证合并了来自 warp-speed 截断与评测抽样的蒙特卡洛不确定性，162 行零假设阈值构成一个 1% 水平的 Holm 检验族。要求每个单侧 99% 第一类错误率上界不超过 1.5α，各 `(T, α)` 内合并的第一类错误率不超过 1.1α，且正负双向效应的检验功效（power）均至少达到 80%。需执行预登记的生产 P 值等价性抽检，且仅应用预登记的范围缩减规则。
  须在独立、序列相关及重叠合成零假设下按预设容差验证覆盖率（coverage），同时验证已知正负效应。报告覆盖率失败项及测试配置。冻结的 AR(1) 模拟在滞后 16、块长 17 处低于容差。
- 区间校准状态默认为 `uncalibrated`。仅当方法、场景、有效窗口、预期网格长度和名义覆盖率匹配时，才可解析已登记的校准证据；历史域要求显式声明场景，下方两个自适应域也接受省略场景。提出统计显著性结论要求区间可估计、具备适用证据并达到 `calibrated_pass`，同时通过研究门禁与多重检验门禁。冻结的覆盖率证据要求 HAC 具备完整 IC 网格，且 moving-block Bootstrap 具备完整因子-收益样本对网格及 399 次请求且全部有效的重抽样。有限描述性统计量应独立报告。历史旧版日频 HAC 的 t 值与 p 值仅作未校准诊断量处理。
- 在查看结果前，将同一次筛选中尝试的所有因子/预测期组合全部登记到 `TrialLedger`，记录每次尝试的统计量、样本量、原始 P 值与可用区间，并在账本中保留缺失 P 值的记录。仅当所有已登记 P 值均可用且完成调整后，才报告入选检验。任意相依结构下使用 Holm 控制族错误率（FWER）；独立或合适正相依下使用 BH 控制错误发现率（FDR）。原始 P 值必须具备适用于对应方法、实验设计与筛选阈值的校准证据。选择开启的时序 v3 P 值在其既有单标的域内仍属诊断性质。确认性重校准在 `T=512, h=20, α=0.0025` 的高斯独立零假设下未通过硬性上界，处于已登记回退范围之外。须报告完整检验族及多重检验调整结果。
- 打开真实 OOS 数据前必须满足适用的暴露协议（exposure protocol）。记录数据溯源信息，并严格区分合成数据工程验收与真实 OOS 证据。
- 针对扩展截面 HAC 研究，模拟前先冻结精确的 `N`、`T`、预测期与 `alpha` 水平。要求每个零假设单元的单侧 99% 精确二项分布上界不超过 1.5α；对完整预登记零假设族上的双侧名义水平检验在 1% 水平应用 Holm 校正。要求每个 `(N, T, α)` 的合并零假设拒绝率不超过 1.1α，且每个带符号对照组的功效达到 80%。仅应用预登记收窄规则并保留原始 Holm 结果。所得证据覆盖三种已登记高斯零假设场景下 `T=1024`、`N ∈ {256, 1024}`、`h ∈ {1, 20}`、`α ∈ {0.01, 0.05}` 的完整等宽 Spearman 网格。对这些新增域，审计保留已发布区间及其原始解析 P 值；用于筛选时，计算预登记 95% 区间对应的 P 值并向上取整至最小受支持阈值（若超过 0.05 则取 1）。95% 或 99% 区间可配对任一受支持的族 alpha。更早的登记记录保留其既有门禁。
  上述扩展截面 Adaptive HAC（`T=1024`、`N ∈ {256, 1024}`）留存检验水平证据见包内清单 [cs_hac_adaptive_v1_size.json](../backtest_and_analysis/evaluation/calibration_data/cs_hac_adaptive_v1_size.json)（原始历史 `cs_hac_calibration.py` 与预登记输入未随公开仓库分发，无法直接按原始脚本重跑）；S5 自适应截面 HAC 覆盖率证据见 [cs_hac_adaptive_v1_coverage.json](../backtest_and_analysis/evaluation/calibration_data/cs_hac_adaptive_v1_coverage.json)；S3 时序自适应 Bootstrap v2 覆盖率证据见 [ts_bootstrap_v2_coverage.json](../backtest_and_analysis/evaluation/calibration_data/ts_bootstrap_v2_coverage.json)。如需在本地复现 §6.1 固定窗口（`T=512`、`N=32`、Bartlett HAC 与移动块 Bootstrap）的通用合成覆盖率校准，可运行 `python3 -m tools.benchmarks.eval_engine_coverage_calibration --output work/coverage_calibration.json`（该脚本对应 §6.1 固定窗口校准，而非上述扩展域历史研究；`reports/` 仅为本地运行输出目录，不随公开仓库提交）。

- **路线 B（Route B）**：默认实证自适应场景（区间中 `calibration_scenario=None`；观测中为 `generalized_empirical`）由独立预登记的合成研究支撑，而非打开真实 OOS 数据获得。仅以下留存域通过认证：

  | 方法 / 域 | 必要设计条件 | 排除示例 |
  | --- | --- | --- |
  | `cs_hac_adaptive_v1:generalized_empirical` | Spearman，`T ≥ 4096`，`n_valid ≥ 3648`，`N_min ≥ 32`（允许时变宽度），缺失 `≤ 10%`，离散 `h ∈ {1, 5}`，`h/n_valid ≤ 0.0013706140350877192`，`effective_df ≥ 98.6773`，95% 区间（`α=0.05`）；P 值增补（`α=0.01`）在相同网格/宽度/持有期域上还要求 `effective_df ≥ 94.2712` | `T ≤ 4095`（仅在 `2048 ≤ T ≤ 4095` 且满足中样本条件时落入 `mid_sample`），`N_min ≤ 31`，`h ∈ {2, 3, 4}` 或 `h ≥ 6`（含 `20/21`），缺失 `> 10%`，99% 区间（`α=0.01`），`< 0.01` 筛选（`α=0.005`），更低自由度或过高持有期占比 |
  | `cs_hac_adaptive_v1:generalized_empirical:mid_sample` | Spearman，`2048 ≤ T ≤ 4095`，`n_valid ≥ 1824`，`N_min ≥ 32`（允许时变宽度），缺失 `≤ 10%`，离散 `h ∈ {1, 5}`，`h/n_valid ≤ 0.0027412280701754384`，`effective_df ≥ 56.0868`，95% 区间（`α=0.05`）；`TrialLedger` 筛选仅支持 `(0.05,)`（`T=2048` 下 `α=0.01` 在 `2/23` 个 `overlap_null` `h=5` 格未通过） | `T ≤ 2047`，`T ≥ 4096`（严格由 `generalized_empirical` 处理，绝不穿透至 `mid_sample`），`N_min ≤ 31`，`h ∈ {2, 3, 4}` 或 `h ≥ 6`，缺失 `> 10%`，`α=0.01` 区间或 `TrialLedger` `α=0.01` 筛选，更低自由度或过高持有期占比；真实数据 `AR(0.99)` `h=1` 误判率偏高问题仍未解决 |
  | `ts_boot_adaptive_v2:generalized_empirical` | 单标的 Spearman，`T ≥ 256`，`n_valid ≥ 256`，缺失 `≤ 20%`，整数 `h=1–60`，`h/n_valid ≤ 0.049019607843137254`，`effective_blocks ≥ 5.3333`，`α=0.05`，已核验持仓区间，请求复制 `≥ 999` 且配置最少有效复制 `≥ 900`；实际有效复制同时满足配置下限与 `≥ 90%`，每复制最少配对数精确等于 `4` | `T ≤ 255`，`n_valid ≤ 255`，`h ≥ 61`，缺失 `> 20%`，有效块不足，持有期占比过高，未核验区间或有效复制不足 |

  原始网格计数与有效计数严格区分；允许包括 `other` 在内的常规缺失模式，不得压缩剔除。HAC 认证严格由阶段 1C 在离散持有期 `h ∈ {1, 5}` 上的直接零假设与正负对照组证据支撑；`h ∈ {20, 21}` 在阶段 1C 网格实测后未获保留，而 `h ∈ {2, 3, 4}` 及其他 `h ≥ 6` 未直接测试，因此 `{1, 5}` 之外的全部持有期均保持未校准（fail-closed）。阶段 1C 将 10,000 次 Size 重复与 500 次覆盖率重复分开，并保留原始完整族 Holm 结果。HAC 未认证 Regime 切换 / GARCH 压力场景；显式命名未登记场景一律 fail-closed。数值谓词不从实证数据诊断生成过程，通过谓词不代表对任意相依结构有效。Bootstrap v2 阶段 1B 留存证据涵盖上述压力特征，但仅覆盖区间，不认证 `ts_boot_adaptive_v3_p`。在已登记域之外，即便原始 P 值很小也没有显著性资格；在认证域内零效应也无需显著。HAC 筛选门禁对同时满足阶段 1C `α=0.05` 区间域与独立预登记 `α=0.01` P 值增补的观测支持族 `α ∈ {0.01, 0.05}`（`TrialLedger` 在两项谓词均通过时保守离散至 `(0.01, 0.05)`，否则保守回退至 `(0.05,)`，原始解析 P 值仅作审计保留；低于 `0.01` 尾阈值的筛选仍需独立预登记的更小 `alpha` 研究）。

  冻结证据（源报告与规范清单 SHA-256；文件字节哈希在注册表与完整性测试中独立绑定）：

  | 清单 | 预登记提交 | 源报告 SHA-256 | 清单 SHA-256 |
  | --- | --- | --- | --- |
  | [阶段 1B Bootstrap](../backtest_and_analysis/evaluation/calibration_data/ts_bootstrap_v2_generalized.json) | `779c2621026428cef8d050e24d844f9ccd8f2032` | `96694286babfe2f194eaecea5f53ea8ad78c2441034eee95e2a52f0367c53267` | `75676bc740c02bd62ebfd04f91ff85eb554c0dfa46f9ce5d632f7399b2a3ddea` |
  | [阶段 1C HAC](../backtest_and_analysis/evaluation/calibration_data/cs_hac_adaptive_v1_large_sample.json) | `ba1fbe8292a2913d4d8b95cb417e55e86db0b8e3` | `02bd88f9c43ef5324ef00e167d12cb45a20d17b575cbb1350b7a4db808d66a36` | `ba98a7e64f03002e5669489350816c2011705f4ffa6234b7012950089af91e3c` |
  | [阶段 1C HAC α=0.01 增补](../backtest_and_analysis/evaluation/calibration_data/cs_hac_adaptive_v1_large_sample_alpha001.json) | `4af2866bbd23e9deb1660122e7a97c2351d51d85` | `a73d906c40540cd2466cf0ac65ec1d0298ee9ce312bae3b57fcb8a1ba442c543` | `963dedf3273b54b5780ed322e575bda760d615d9735afca78e0e42264d6ec9ec` |
  | [中样本 HAC（2048 ≤ T ≤ 4095，α=0.05；`file_sha256=de98d277be53c8d114d7fd020d13bbfe63557fc0724391d8d60df4199c60fac4`）](../backtest_and_analysis/evaluation/calibration_data/cs_hac_adaptive_v1_mid_sample.json) | `4f9f73c3b4270b3b625cf0bc65adf435c84a9be4` | `07c3802980f7c9ed108ea5d68dc5bee8e39604eaa9744585281fe5a68cbce414` | `7d60e6792173e76eaad5ff55c39e76b7473b0c53a71b7eb580504f45c413a0bc` |

  全部三份历史覆盖率/检验水平清单及其显式注册保持不变。回放时，绑定在可信历史源码身份上的归档产物维持原有可用性结论，严禁事后追认既有结果的统计显著性。

公式、校准结果与测试夹具链接见 [统一评测引擎](EVALUATION_ENGINE.md)。

## 补充幅度门禁（`backtest_and_analysis/evaluation/gates/`）

- 样本内均值 IC 下限（`is_mean_ic`）与治理刷新窗口均值 IC 下限（`window_mean_ic`）仅是**效应量下限**，**不是**统计显著性检验（`is_significance_test=False`）。两者共用同一底层估计器（`backtest_and_analysis.evaluation.cross_section._ic_summary`），在 `CHECK_REGISTRY` 与 `SUPPORTED_PROTOCOLS` 中注册于 `("supplementary_magnitude", "supplementary_magnitude.v1")`。
- 两者仅消费评测引擎已产出的日频 IC 证据（从均值分母剔除非有限观测，显式报告 `n_valid`、`n_total`、`n_missing` 与 `min_valid_cross_sections`；因上游 DuckDB 等写入方可能省略缺失 IC 日期，`n_total` 反映输入证据中存在的行数），按方向符号 `direction ∈ {+1, -1}` 校验 `signed_mean_ic > min_is_mean_ic` 或 `signed_mean_ic > min_window_mean_ic`。
- `is_mean_ic` 省略 `direction` 时默认 `+1`；与旧版自动翻号不同，反向因子必须显式传入 `direction=-1`。
- `window_mean_ic` 面向样本外治理刷新窗口（检查名、阈值键、原因码与 `statistics` 中均不含 `IS` 命名），调用方**必须**在 `gate_request.v1` 中显式提供冻结的 `direction ∈ {+1, -1}`；省略或使用隐式翻号一律 fail-closed（`GateValidationError`）。
- 样本量前置条件（`thresholds.min_valid_cross_sections`）：每份 `gate_request.v1` 必须显式提供正整数 `thresholds.min_valid_cross_sections`（`>= 1`；`bool`/`float`/`str`/`<= 0`/`None`/缺失均抛出 `GateValidationError`）。当 `n_valid == 0` 时判定 `evidence_blocked`（`no_valid_cross_sections`）；当 `0 < n_valid < min_valid_cross_sections` 时判定 `evidence_blocked`（`insufficient_valid_cross_sections`，CLI `EXIT_PRECONDITION=2`），并在 `details`/`statistics`/`thresholds_applied` 回显 `n_valid` 与 `min_valid_cross_sections`；当 `n_valid == min_valid_cross_sections` 时进入均值 IC 下限检查。执行仓库不内置 `min_valid_cross_sections` 的数值默认值。
- 门禁内部既不执行 `h - 1` 尾部净化也不执行 `min_stocks` 过滤；调用方必须传入已净化的 `window.end` 边界，并知晓与 Harness `mean IC` 的四项已文档化差异（浮点 ULP 舍入、`n_valid`/`n_total`/`n_missing` 口径、显式 `direction` 以及上游净化/最少股票数过滤）。
- 对于 `bar_evaluation_summary`（`bar_evaluation.v2`），`is_mean_ic` 与 `window_mean_ic` 对每个匹配的 `signal_timestamp` 截面等权，并按时间戳自身的日历日期过滤 `window` `[start, end]`（窗口内存在多频率时须显式指定 `frequency`）。
- `is_mean_ic` 与 `window_mean_ic` 均不改变任何已登记校准域；在不启用 `ic_significance` 时，裁决报告 `calibration_status="not_applicable"` 且 `is_significance_test=False`。
- 阈值（`thresholds.min_is_mean_ic`、`thresholds.min_window_mean_ic`、`thresholds.min_valid_cross_sections`）**均无内置默认值**，须由调用方在 `gate_request.v1` 中显式提供（缺失或非法一律 fail-closed）。
- **已校准自适应 HAC 显著性检查（`ic_significance` / E6）**：
  - 与 `is_mean_ic`、`window_mean_ic` 一并注册于 `CHECK_REGISTRY` 与 `SUPPORTED_PROTOCOLS[("supplementary_magnitude", "supplementary_magnitude.v1")]`，可单独运行或与 `is_mean_ic` 组合运行。
  - 从 `window.period` / `input_ref` 解析整数 `horizon`，读取逐日截面宽度（`bar_evaluation.v2` `valid_count` / `valid_instruments`；超出 `np.intp` 范围的宽度会为 `ic_significance` 标记 `width_issue` 而不影响 `is_mean_ic` / `window_mean_ic`），直接调用 `bartlett_hac(..., lag="auto")`、`evaluate_interval_usability(...)` 与 `hac_p_value(...)`，不改动任何已登记域或 `calibration_data/` 清单。缺失宽度或非法/缺失 `horizon` 一律 fail-closed 为 `uncalibrated` 并给出显式 `calibration_mismatch_reasons`。
  - **权威日频交易日历网格契约（`I2`）**：
    - **仅 `bar_evaluation_summary`（`bar_evaluation.v2`）** 可将 `ic_significance` 认证为 `calibrated_pass`：必须满足日频（`Frequency.parse(freq).kind == "session"`，即 `"1d"` 或 `"daily"`）、每交易日唯一映射、逐日有效截面宽度（`valid_count` / `valid_instruments`）以及经哈希校验的 `calendar_identity`，以便 `matching_calendars` 重建完整预期 `SessionCalendar` 网格并将缺省全缺失交易日补为 `NaN`（`width=0`）。非日频或不可解析频率、同日重复观测、或缺失/不可验 `calendar_identity` 一律 fail-closed 为 `status="uncalibrated"`（`is_mean_ic` 与 `window_mean_ic` 保持观测行语义不变）。
    - **表格类输入（`daily_ic_csv`、`daily_ic_json`、`duckdb_factor_analysis`）在 `ic_significance` 上恒定 fail-closed 为 `status="uncalibrated"`**（`calendar_grid_unverifiable: <kind> lacks verifiable calendar_identity for ic_significance`），因其不携带经哈希校验的交易所日历元数据；`is_mean_ic` 与 `window_mean_ic` 在全部四种输入上保持既有观测行行为。
  - **双侧推断**：`ic_significance` 始终报告双侧区间 `[lower, upper]` 与双侧原始 p 值（`p_value_method="two_sided_student_t_hac"`、`sidedness="two_sided"`），反映数据驱动方向选择。
  - **通过与状态语义**：仅当 `n_valid >= min_valid_cross_sections`、`interval.reason is None`、`calibration_status == "calibrated_pass"`（`significance_interpretation_usable == True`）且 `raw_p_value < alpha`（双侧区间不含 `0`；`thresholds.alpha` 默认 `0.05`）时通过。当 `n_valid >= min_valid_cross_sections` 且 `direction="auto_from_is_mean_ic"` 遇到精确零均值 IC 时判为 `status="rejected"`（`zero_mean_ic_direction_undefined`），同时保留真实 `calibration_status` 与 `calibration_mismatch_reasons`。未校准设计返回机器可读的 `status="uncalibrated"`（`GateCheckResult.status`、`GateVerdict.status`，CLI `EXIT_QUALITY_GATE=4`），区别于 `rejected` 与 `evidence_blocked`（`EXIT_PRECONDITION=2`）。验证 `bar_evaluation.v2` 日历网格后若因 `n_valid < min_valid_cross_sections` 触发 `evidence_blocked`，`grid_size` 与 `n_missing` 仍保留已验证日历网格长度。
  - **裁决与 `TrialLedger` 载荷**：`checks["ic_significance"].details` 与 `verdict.statistics` 输出 `calibration_status`、`calibration_mismatch_reasons`、`raw_p_value`、`p_value_method`、`sidedness`、`interval`、`n_valid`、`grid_size`、`horizon`、`adaptive_observation`、`calibration_evidence` 与 `interval_usability`（即使在 `evidence_blocked` 或未验证输入下也保留全部字段，不可用统计量置 `null`、状态置 `"uncalibrated"`），供 Harness 账本持久化与 `TrialLedger` 校正（E7）直接消费。
- **样本内均值 IC 方向解析（`D3`）**：
  - `gate_request.v1` 支持 `direction ∈ {1, -1, "auto_from_is_mean_ic"}`。设为 `"auto_from_is_mean_ic"` 时，`raw_mean_ic > 0` 解析为 `1`，`raw_mean_ic < 0` 解析为 `-1`，`raw_mean_ic == 0` 判为 `status="rejected"`（`zero_mean_ic_direction_undefined`）。`conventions`、`checks[*].details` 与 `verdict.statistics` 均记录 `resolved_direction`（`1 | -1 | None`）与 `direction_source`（`"explicit"` 或 `"is_mean_ic_sign"`）。
  - 治理刷新检查 `window_mean_ic` **禁止** `"auto_from_is_mean_ic"`，必须显式提供 `direction ∈ {1, -1}`（否则 fail-closed 抛 `GateValidationError`）。
- **持久化 `TrialLedger` 检验族与 CLI 校正（`trial_family.v1` / `trial-ledger-adjust` / E7）**：
  - 无状态包装器 `python3 -m tools.agent_harness.cli trial-ledger-adjust --family <path> [--method {holm,bh}] [--alpha <float>] [--output-root <dir>] [--run-id <id>] [--json-out <path>] [--dry-run]` 读取 `trial_family.v1` JSON 并直接调用 `backtest_and_analysis.evaluation.calibration.TrialLedger`，不重复实现 Holm/BH 也不修改任何已登记校准域。
  - **`trial_family.v1` 顶层字段**：`schema_version`（`"trial_family.v1"`）、`family_id`（非空字符串）、`pool_id`（可选字符串或 `null`）、`method`（`"holm"` | `"bh"`，默认 `"holm"`，CLI `--method` 在双向校验后可覆写）、`alpha`（`(0, 1)` 有限浮点数，默认 `0.05`，CLI `--alpha` 在双向校验后可覆写）、`members`（非空数组，`(factor_id, horizon)` 键唯一）。
  - **成员字段**（与 `Trial` 及 `gate-evaluate` `verdict.statistics` 对齐）：`factor_id`（非空字符串）、`horizon`（正整数）、`status`（`"completed"` | `"pending"` | `"failed"` | `"terminal_uninferable"`，默认 `"completed"`）、`statistic`（或 `raw_mean_ic`）、`n_effective`（或 `n_valid`）、`raw_p_value`（或 `p_value`，`[0, 1]` 或 `null`）、`p_value_method`（如 `"two_sided_student_t_hac"` 或 `null`）、`interval`（`[lower, upper]` 或 `null`）、`calibration_status`（`"calibrated_pass"` | `"calibrated_fail"` | `"uncalibrated"` | `null`）、`reason`（可选字符串或 `null`）与 `interval_usability`（匹配 `interval_usability_payload`，严格校验 `reason`、`calibration_status`、`descriptive_stats_usable`、`significance_interpretation_usable` 的键与类型，以及可选的 `calibration_evidence`、`adaptive_observation`、`verified_horizon`、`calibration_mismatch_reasons`）。
  - **防伪造与不完整族门禁**：重建后的 `IntervalUsability`、`CalibrationEvidence` 与 `AdaptiveCalibrationObservation` 由 `Trial.inference_eligible(...)` 与 `TrialLedger.select_best(...)` 原生核验；格式非法或伪造/不合资格的成员降级为未校准并保留在 `attempt_count` 分母中以 `p = 1.0` 参与校正（`inference_eligible=False`、`significant=False`）。终态不可推断成员（显式 `status="terminal_uninferable"` 且具备有限 `statistic`、`n_effective >= 1`、非空 `reason` 及非 `calibrated_pass` 校准状态）以保守 `p = 1.0` 占位保留在分母中，同时保持 `raw_p_value=null` 与 `audit_adjusted_p_value=null`。任一 `pending` 成员、任一 `status="failed"` 成员（即便携带部分 `statistic`/`n_effective >= 1`/`reason`）、任一 `raw_p_value=null` 的 `completed` 成员、或缺少必填证据的 `terminal_uninferable` 成员均阻塞筛选（`selection_ready=False`、`best=None`、全员 `significant=False`，退出码 `EXIT_PRECONDITION=2`）。输出包含 `execution_result.v1` JSON 及带 SHA-256 的 `trial_ledger_adjustment.v1` 产物，记录 `audit_adjusted_p_value`、`inference_adjusted_p_value`、`inference_eligible`、`participated_as_p_one`、`terminal_uninferable`、`significant`、`p_value_for_adjustment`、`p_value_truncated_to_certified_alpha`、`certified_p_value_alphas` 与 `significance_reason`。

### 分层因子门禁协议（`gate_request.v2` / `gate_verdict.v2`）

- **三层架构**：
  - *硬性不可配置层*：因果门禁（`causal_gate.py`）以及 Harness 内容完整性 / 路径监管 / 运行中篡改检查不可通过配置 profile 关闭或绕过。
  - *强制不可配置记账与 OOS 校验边界*：`TrialLedger` 多重检验登记（`trial-ledger-adjust`）与 OOS 暴露声明（每当任一检查指向 `segment="oos"` / `metric="oos_retention"` 或 `window`/`full` 跨越 OOS 切分边界时，必须提供 `allow_oos=True`、非空 `oos_exposure_ref` 以及可选的 `oos_exposure_sha256` 上游凭证摘要）强制生效。因执行仓库相对外部治理账本无状态，包装器 fail-closed 校验声明并将不可变审计字段 `allow_oos`、`oos_accessed`、`oos_exposure_ref`、`oos_exposure_sha256` 持久化至 `GateVerdictV2`（`gate_verdict`）、`evidence.json` 与 `execution_result.metrics`，由上游编排系统核对治理账本中是否存在对应条目。
  - *始终计算、不单独阻塞*：顶层 `calibration_status` 始终输出（`calibrated_pass` / `calibrated_fail` / `uncalibrated` / `not_applicable`），不单独覆写裁决；`ic_significance` 仅在配置为 `mode="block"` 时阻塞。
  - *可配置白名单指标*：`profiles.py`（`ALLOWED_V2_METRICS`）准入 IC/样本指标（`mean_ic`、`is_mean_ic`、`window_mean_ic`、`ic_significance`、`valid_cross_sections`、`icir`、`positive_ic_ratio`）、分层/覆盖/留存（`long_short_spread`、`quantile_monotonicity`、`coverage`、`oos_retention`）、换手/自相关（`quantile_turnover`、`rank_autocorrelation`）、组合诊断（`sharpe`、`drawdown`、`turnover`、`margin_bps`、`worst_year_sharpe`、`positive_year_ratio`、`long_count_median`、`long_count_min`、`short_count_median`、`short_count_min`）与池相关性（`max_pool_correlation`）。刻意排除 `returns` 与 `fitness`（触发 `GateValidationError`）。单列日频 IC 输入（`daily_ic_csv`、`daily_ic_json`）在非相关性检查间至多绑定一个唯一 `horizon`。
- **具名 Profile 机制**：
  - 调用方仅可通过 `profile` 名称选择用户配置的 `config/gate_profiles/` 目录下经审阅的 profile（禁止路径穿越；该目录不随公有仓库预置）。在 `gate_request.v2` 内联 `thresholds` / `threshold_overrides` / `overrides` / `checks` 或在 `inputs` 中传入未知字段一律 fail-closed（`GateValidationError`）。
  - `load_gate_profile` 通过单次字节读取绑定 `profile_sha256`，拒绝非有限 JSON 常量，在执行期拒绝任何 `threshold: null` 未配置模板，并要求每条已配置阈值均带非空 `provenance`（`source_type` + `ref`，可选 `sha256`）。
- **`indeterminate` 状态、`EXIT_INDETERMINATE = 5`、`auto_from_is_mean_ic` 语义与 `v1` 兼容**：
  - 在 `gate_request.v2` 下，`mode="advisory"` 失败或缺失指标记录于 `checks` 与 `advisory_findings`，不改变裁决。在 `mode="block"` 下，缺失/非有限指标、未验证切分、缺失/不完整分位数桶（`quantile_monotonicity` 要求连续 `1..K` 有限桶与 `requested_quantiles`/`n_quantiles` 匹配）或 `ic_significance == "uncalibrated"`（含零有效截面的 `bar_evaluation_*`）解析为 `status="indeterminate"`（优先级：`evidence_blocked > rejected > indeterminate > passed`）并返回 CLI 退出码 `EXIT_INDETERMINATE = 5`。
  - 在 `gate_request.v2` 的 `direction="auto_from_is_mean_ic"` 下：观测到有限样本内均值 IC 恰好为 `0.0` 时保留 `status="rejected"`（`zero_mean_ic_direction_undefined`，`EXIT_QUALITY_GATE = 4`，与 `v1` 一致）；完全缺失样本内有效 IC 观测时，方向依赖检查在 `bar_evaluation_*` 上判为 `status="indeterminate"`（`no_valid_cross_sections`，`EXIT_INDETERMINATE = 5`），在 `daily_ic_*` / `duckdb_factor_analysis` 上判为 `evidence_blocked`。
  - 下游兼容：`gate_request.v1` 完整保留原有输出字段与退出码（`0`/`2`/`3`/`4`），不受 `v2` 的 `indeterminate` / 退出码 `5` 影响。
- **组合指标约定与持久化缺口**：
  - 全部 8 组组合指标均要求 `horizon == 1`（否则 `GateValidationError`），核对已记录的 `evaluation_direction`（`summary.config` / DuckDB 运行配置，未记录默认 `+1`）与 `resolved_direction` 一致（不一致判 `indeterminate` `portfolio_direction_mismatch`），并输出 `conventions: {"horizon_1_only": true, "gross_return": true, "assumes_shorting": true, "evaluation_direction": ...}`（仅持有期 1、毛值、假设可做空）。
  - 持久化缺口：`rank_autocorrelation` 未在 `bar_evaluation` / `summary.json` 中持久化，`quantile_turnover` 默认也不持久化；缺失时 `block` 检查返回 `indeterminate`（绝不返回 `passed`），`advisory` 检查在 `advisory_findings` 中记录 `indeterminate`。
- **`max_pool_correlation`（`correlation.py`）**：
  - 复用 [daily_spearman.py](../backtest_and_analysis/evaluation/daily_spearman.py) 的流式引擎（`DailyCrossSectionalSpearmanAccumulator`，在满足 `>= min_common_entities` 且 `>= min_valid_periods` 的有效日期上对每日截面 Spearman 等权求均），支持 `<` / `<=`，支持只读 DuckDB（`connect_read_only_with_retry`、`.wal` fail-closed、单次 SHA-256）或截取在 `[window.start, window.end]` 内的 JSON/CSV 面板。
  - `checks[*].details` 与顶层 `statistics` 均输出 `reference_pool_identity`（`pool_id`、排序后的 `reference_factors`、`reference_set_sha256`、`source_kind`、`source_sha256`、`window`、`correlation_mode="daily_cross_sectional_spearman"`、`min_common_entities`、`min_valid_periods`）；`checks[*].details` 另含 `observed_max_abs_corr`、`unestimable_factors` 与 `per_factor_summary`。若任一可估计参考因子已突破上限则 fail-closed 判 `rejected`；否则任一非空 `unestimable_factors`、空参考池或有效周期不足均判 `indeterminate`（绝不判 `passed`）。
- **具名 Profile 推荐表**（模板阈值在人工审定前均保持 `null`）：

  | Profile | 分段 | Block 检查 | Advisory 检查 | 阈值状态 |
  | --- | --- | --- | --- | --- |
  | `exploration` | `is` | `is_mean_ic`（`>`）、`valid_cross_sections`（`>=`） | `ic_significance`（`alpha`）、`icir`（`>=`）、`sharpe`（`>=`, h=1） | `null`（待定） |
  | `synthesis_candidate` | `is` | `is_mean_ic`、`valid_cross_sections`、`ic_significance`、`icir`、`coverage`、`max_pool_correlation`（`<=`） | `positive_ic_ratio`、`long_short_spread`、`quantile_monotonicity`、`quantile_turnover`、`sharpe`、`drawdown`、`turnover`（`between`）、`margin_bps`、`worst_year_sharpe`、`positive_year_ratio`、`long_count_median`、`short_count_median` | `null`（待定） |
  | `promotion_candidate` | `train` / `oos` | `is_mean_ic`、`valid_cross_sections`、`ic_significance`、`icir`、`positive_ic_ratio`、`long_short_spread`、`quantile_monotonicity`、`coverage`、`oos_retention`（`oos`，须 `allow_oos`）、`sharpe`、`drawdown`、`turnover`、`margin_bps`、`long_count_min`、`short_count_min`、`max_pool_correlation`（`<=`） | `quantile_turnover`、`rank_autocorrelation`、`worst_year_sharpe`、`positive_year_ratio` | `null`（待定） |

### VectorBT 回测比率状态

VectorBT 回测摘要将 Sharpe、Calmar 与 Sortino 保留为数值字段或 JSON `null`，并在 `metric_status` 中记录对应条目。每条包含 `status`、`reason`、有限收益观测数（`n_obs`）以及传给 VectorBT 年化约定的 `basis.freq` 与 `basis.year_freq`。Sharpe 与 Sortino 至少需要两条观测。带 `status: valid` 的有限零属于有效测量值。`undefined` 与 `insufficient_sample` 状态允许回测完成，但将该比率排除出排序、分位数分布与数值门禁；计算 `error` 则导致回测失败。

读取器可使用旧记录中的有限非零比率；无状态标注的裸零按 `legacy_unknown` 读取并排除出对比，原始记录保持不变。StrategyBundle v1 在可选字段 `performance_summary.metric_status` 中为不可用比率写入状态条目；Sharpe 为 `null` 时必须有匹配条目。仅当三项比率均有效时，清单与绑定执行快照保持字节一致；混合结果下两者均记录不可用比率及其状态。裸零在同试验结构化结果补齐状态前保持歧义。

## 动态年化口径（`252` 与 `365`）

VectorBT、`execution_record.v2`、组合后处理与看板中的年化夏普、年化收益及年化元数据均源自单一交易日历真源：

- **`utils.session_calendar.calendar_annual_sessions(cal)`**：检查日历 `ETH` 中的活跃星期日：
  - **7 天日历**（`UTC_24X7`、`BINANCE_UTC`、24/7 加密货币）→ **`365.0`** 个交易会话/年；
  - **`<= 5` 天日历**（`XSHG`、`XNYS`、`CMEGlobex_Equity`、国内期货）→ **`252.0`** 个交易会话/年；
  - **6 天日历** → 按比例 `365.0 * 6 / 7`。
- **解析优先级（`backtest_and_analysis/execution_record/metrics.py`）**：`_resolve_annual_trading_days(annual_trading_days, session_calendar=...)` 按 显式正有限 `annual_trading_days` > `calendar_annual_sessions(session_calendar)` > 默认 `252.0`（`ANNUAL_TRADING_DAYS`）解析。`execution_record.v2` 在 `record.json` 中持久化可选的 `periods_per_year` 与 `calendar_id`，使下游读取器与看板保持一致的日历基准。
- **VectorBT 对齐（`factor_synthesis/vectorbt_adapter/slot_provider.py`）**：`SlotDataProvider.annualization_spec()` 由 `calendar_annual_sessions(cal)` 与 `bars_per_session` 推导 `(vbt_freq, year_freq, bars_per_year)`（日频 `"365D"` / `"252D"`，周频 `"52W"`，日内频率取精确 `pd.Timedelta`）。

## 组合后处理（`portfolio_analysis` 与多资金档批跑）

基于 `execution_record.v2` 的纯函数组合诊断位于 `backtest_and_analysis/execution_record/portfolio_analysis.py`，配套的独立多资金档编排器位于 `tools/agent_harness/handlers/backtest_batch.py`：

- **事件级 `drop-Top-k`（`analyze_drop_top_k`）**：
  - **事件键优先级**：`fills.spread_group_id` > 显式 `fill_event_map` > 自动平仓往返（`rt:<instrument>:<seq>`，将反手拆分为独立平仓与开仓腿）。现金流通过 `cashflow_event_map` 归属，未指定时按 `cashflow.timestamp_utc` 时刻的在途事件敞口按比例分摊。
  - **前缀不变性（`I1`）**：排序事件前严格在 `<= window_end` 截断记录（仅保留 `window_start` 之前的成交用于追踪持仓成本基数）。
  - **`mode="attribution"`（事后会计归因）**：从日度 PnL 中扣除 Top-$k$ 事件的已实现交易 PnL、费用与现金流并调整 `fills` / `daily_positions`，不重跑仿真器。因未重新模拟路径依赖的资金/保证金效应或多日盯市变化，明确标注为归因而非反事实。
  - **`mode="counterfactual_rerun"`（真实反事实）**：要求传入独立重跑的 `counterfactual_record` 与稳定事件 ID（`fills.spread_group_id` 或 `fill_event_map`；反事实模式下禁止自动往返事件）。计算 `adjusted_metrics` 前 fail-closed 核验被剔除事件未出现在 `counterfactual_record` 中。
  - **共享持仓强平边界**：当未分组的 `liq-*` 成交或强平现金流平掉同一标的上多个具名事件组并发持有的共享仓位时，`analyze_drop_top_k` fail-closed 抛出 `ValueError`，绝不捏造近似分摊。
- **事件驱动 `--strategy-ref` I5 口径（`crypto_perp_native`）**：
  - 因事件驱动策略经 `PerpContext.submit_order` 提交离散订单而非维护声明式 `target_weight` 快照，`import_execution_record` 将目标权重对账显式报为 `status="not_applicable"` 且 `max_abs_deviation=None`（绝不伪造 `0.0`），同时配置 `backtest.gate.max_abs_weight_deviation` 将在预检阶段 fail-closed（`EXIT_PRECONDITION = 2`）。
  - 全部五项结构/账本守恒校验（schema、来源哈希、因果撮合/L2 VWAP + 常规单滑点边界、持仓连续性、现金守恒）与 CB-5 强平校验保持严格执行。
- **冻结时间轴 Delta Sharpe（`compute_delta_sharpe`）**：
  - 将 `candidate` 与 `benchmark`（`ExecutionRecord` 或 `pd.Series`）统一对齐到同一**冻结声明式 `SessionCalendar` 时间轴**（如 24/7 策略用 `UTC_24X7`，股票/期货用对应交易所日历），再以一致的 `calendar_annual_sessions(session_calendar)` 计算 `ΔSR = SR(blended) - SR(benchmark)`。
  - 校验 `calendar_id` 一致性与 `equity.timestamp_utc` 在冻结日历上的归属（含末日 UTC `1d` 收盘锚点）。
  - 支持 `rebalance ∈ {"daily", "buy_and_hold"}` 与 `missing_policy ∈ {"propagate_nan", "raise", "pairwise"}`。在 `propagate_nan` 或 `buy_and_hold` 下遇缺失观测 fail-closed 返回 `status="missing_observations"`（区别于 `"ok"`、`"ok_pairwise_excluded_missing"` 与 `"insufficient_variance"`）。
- **独立多资金档批跑（`tools.agent_harness.handlers.backtest_batch.run_capital_batch`）**：
  - **按资金档位各自运行一次独立回测**（默认 `DEFAULT_CAPITAL_TIERS = (1000.0, 2000.0, 10000.0, 20000.0)`），返回结构化 `CapitalBatchResult` 对比表（`sharpe`、`returns`、`drawdown`、`turnover`、`fill_count`、`min_notional_rejected_count`、`annual_trading_days`）。
  - 绝不跨资金档线性缩放净值曲线，保留各档位下非线性的 `qty_step` 离散化、`min_qty` / `min_notional` 拒单与 L2 盘口深度冲击。因 `run_capital_batch` 按档覆写 `initial_capital`，显式多 Venue `venue_capitals` 配置（各项之和须等于 `initial_capital`）应通过独立 `backtest` 调用执行。

## 退出码语义
- `0`
  执行成功或预演（dry-run）成功
- `2`
  前置条件失败，如缺少数据库、配置或对齐证据
- `3`
  执行失败，如子进程非零退出或超时
- `4`
  质量门禁失败
- `5`
  门禁不确定结果（仅 `gate_request.v2` `EXIT_INDETERMINATE`；`gate_request.v1` 对 `uncalibrated` 保持退出码 `4`）

## 必填 JSON 字段
每个包装器命令均输出：
- `ok`
- `command`
- `summary`
- `artifacts`
- `metrics`
- `warnings`
- `exit_code`

失败时还会额外输出：
- `error.code`
- `error.message`
- `error.details`
