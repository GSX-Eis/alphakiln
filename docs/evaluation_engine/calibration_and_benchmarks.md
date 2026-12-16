# 统一评测引擎：区间校准、夹具索引、性能基线与 NQ 验收

[English](calibration_and_benchmarks.en.md) · 简体中文

> 所属主契约：[统一评测引擎总览](../EVALUATION_ENGINE.md) · 同系列专题：[数学公式与统计规范](formulas_and_statistics.md) · [内核接口与评测入口](interfaces_and_entrypoints.md)

## 6. 重叠收益反例与区间校准

针对持有期重叠，采用 `HAC 滞后 ≥ h−1` 和 `块长 ≥ h` 作为必要的最低配置。依赖也可能来自因子、价格和缺失机制，达到下限后仍须校准区间覆盖率。

设独立单步收益 $\varepsilon_t$ 方差为 1，$Y_t=\sum_{j=0}^4\varepsilon_{t-j}$。总体自协方差由重叠项给出，$\gamma_\ell=\max(5-|\ell|,0)$。理论长期方差为

$$
\gamma_0 + 2\sum_{\ell=1}^4\gamma_\ell
= 5 + 2(4+3+2+1) = 25.
$$

即使直接使用精确总体自协方差，$L=4$ 的 Bartlett 权重仍会衰减每个非零滞后项，结果为

$$
5 + 2\sum_{\ell=1}^4(1-\ell/5)\gamma_\ell
= 5 + 2(16+9+4+1)/5 = 17.
$$

覆盖率验收应在固定种子和预设容差下检查独立、有自相关、持有期重叠的合成序列，并用已知正负效应检验方向。分析实际报告所用的滞后与块长。 [评测政策](../EVAL_POLICY.zh-CN.md)

### 6.1 一次性合成校准

运行 `python3 -m tools.benchmarks.eval_engine_coverage_calibration --output work/coverage_calibration.json` 可在本地复现第 6.1 节固定窗口（`T=512`、`N=32`，Bartlett HAC 与移动块 bootstrap）合成覆盖率模拟（若省略 `--output` 则写入默认本地 `reports/` 输出目录，该目录不随公开仓库提交；第 6.3 节后续自适应域的独立清单见 `backtest_and_analysis/evaluation/calibration_data/`）。
主种子为 791823。每组使用 512 个无缺失的应有时点，截面有 32 个独立
资产且每配置模拟 2,000 次，单品种时序每配置模拟 500 次且每次区间用
399 个移动块 bootstrap 复制。重叠格使用五步前瞻收益和独立于收益的
AR(1) 因子。自相关格的因子和收益为相互独立的 AR(1)，系数均为 0.8。
正负格采用同期 Pearson 相关为 ±0.35 的高斯对。

各配置的标称覆盖率为 95%。模拟前固定逐配置容差为 3 倍标称蒙特卡洛
标准误，截面标准误约 0.49 个百分点（容差 ±1.46），时序约 0.97 个百分点
（容差 ±2.92）。分母为全部模拟次数，本次所有区间均可估计。
截面覆盖目标为 32 资产样本 Spearman 的总体期望（正负格约 ±0.3261），
时序覆盖目标为总体 Spearman（正负格约 ±0.3360）。

| 合成场景 | 截面最低滞后 → 覆盖率 | 截面建议滞后 → 覆盖率 | 时序最短块长 → 覆盖率 | 时序建议块长 → 覆盖率 |
| --- | ---: | ---: | ---: | ---: |
| 独立零效应 | 0 → 94.15% | 0 → 94.15% | 1 → 94.00% | 1 → 94.00% |
| AR(1) 零效应 | 0 → **65.25%** | 16 → **92.45%** | 1 → **62.00%** | 17 → **91.40%** |
| 五步重叠零效应 | 4 → **91.95%** | 16 → 93.75% | 5 → **91.60%** | 17 → 93.20% |
| 正效应 | 0 → 94.85% | 0 → 94.85% | 1 → 93.80% | 1 → 93.80% |
| 负效应 | 0 → 95.20% | 0 → 95.20% | 1 → 96.80% | 1 → 96.80% |

粗体表示低于预设容差。同一配置只计算一次。正负效应在该网格上
均达到 100% 点估计符号正确率和 100% 区间方向检出率，双侧区间均排除零。

对本次独立场景，使用下限 $L=h-1$、$b=h$。对本次五步重叠场景，
建议采用 $L=\max(h-1,16)$、$b=\max(h,17)$。相同窗口在 AR(1) 场景
仍覆盖不足。AR(1) 两个建议窗口均未达标。用于推断前，按实际样本长度、依赖和缺失机制
重新登记配置并在独立合成随机流校准。

校准登记由 §6.1 的 14 个唯一配置组成，可通过
[REGISTERED_CALIBRATIONS](../../backtest_and_analysis/evaluation/calibration.py) 审计。
每条冻结的 `CalibrationEvidence` 记录场景、方法、窗口、应有时点数、标称与观测
覆盖率、容差、是否达标及报告引用。`HACInterval` 和 `BootstrapInterval`
通过 `calibration_status` 和 `calibration_evidence` 表示登记结果。
两字段默认是 `uncalibrated` 和 `None`。`reason` 独立记录当前区间能否估计。
对于自适应 HAC（`cs_hac_adaptive_v1`），`evaluate_cross_section` 默认（`resolve_calibration=False`）仅构造未解析的初始 `HACInterval`（`calibration_status="uncalibrated"`、`calibration_evidence=None`）；需通过 `resolve_calibration=True` 或手动调用 `evaluate_interval_usability(..., cross_section_sizes=np.where(np.isfinite(rh.ic.values), rh.ic.counts, 0))`（自适应 HAC 须用有限 IC 掩码后的截面宽度，固定滞后传 `rh.ic.counts`）完成域校准解析。

固定窗口登记的调用方须按实际依赖显式声明 `calibration_scenario`（自适应实证默认路径见 §6.3）。登记场景包括
`independent_null`、`ar1_null`、`overlap_null`、`positive_effect` 和
`negative_effect`。`resolve_interval_calibration()` 按场景、实际区间方法
（截面 Spearman IC 均值的 Bartlett HAC 或时序 Spearman 的移动块重排名）、
实际滞后或块长、应有网格长度及标称覆盖率精确匹配。截面用 `grid_size`，
时序用各品种的应有网格长度。切分后逐段匹配，网格内缺失槽位仍计入长度。
匹配时按登记记录返回 `calibrated_pass` 或 `calibrated_fail`。场景未声明、
参数未匹配或没有登记依据时返回 `uncalibrated`。状态描述已登记的合成配置。

`evaluate_interval_usability()` 用区间的实际方法、窗口、应有网格长度和标称覆盖率
重新核对依据。缺失、与登记内容不符或与登记状态矛盾的依据按 `uncalibrated` 报告。
匹配的登记状态仍保留，当前样本是否符合冻结覆盖设计在显著性判定时检查。

- `descriptive_stats_usable` 在点估计有限且无点估计失败原因时为 `True`。
  例如只有一个有效截面时仍可描述 IC 均值，即使 ICIR 和 HAC 区间不可估计。
- `significance_interpretation_usable` 要求区间可估计、登记状态为
  `calibrated_pass` 且覆盖依据适用。§6.1 的 HAC 要求每个应有槽位都有有效 IC。
  移动块 Bootstrap 要求所有应有槽位都有有效因子收益对，且请求次数与有效复制次数
  均等于登记的 399 次。未满足适用条件时仍可报告可计算的 IC 与区间。
  调用方还须核对场景及其余估计设置的适用性。择优须满足第 6.2 节的多重检验要求。

#### 时序 Bootstrap 双侧 P 值

用 `bootstrap: {p_value: true}`（Bar 配置）或 `p_value=True`（时序引擎）
启用 `ts_boot_adaptive_v3_p`。它沿用 v2 的原样本标准误、抽样、区间算法和随机流。
原假设为 $\rho = 0$，令 $t_{obs}=z/se$，其中 $se$ 为原样本
`fisher_z_standard_error`。把已用于区间的每个有效枢轴
$t^*=(z^*-z)/se^*$ 代入双侧尾部计数，得到
$p=(1+\#\{|t^*|\ge |t_{obs}|\})/(1+B_{valid})$。区间使用其自身的标称
覆盖率，P 值直接使用枢轴。

启用后默认请求 9,999 次复制且要求至少 9,000 次有效。诊断范围采用预登记的
五个场景，要求核验持仓区间、完整的单品种网格 $T\in\{512,1024\}$、
$h\in\{1,5,20\}$、95% 区间、至少 4 个有效块，以及每复制最少配对数等于 4。
每个单品种区间发布 `p_value` 和 `p_value_reason`。缺失时的原因码如下。

- `insufficient_replicates_for_pvalue` 表示请求数小于 9,999、有效数未达到区间要求，
  或有效比例低于 90%。
- `bootstrap_interval_unestimable` 表示区间因其他原因无法估计。
- `outside_pvalue_calibration_domain` 表示场景或设计超出预登记诊断范围。
- `multi_asset_pvalue_undefined` 用于多品种汇总。每个品种自己的区间可以报告诊断值。

脚本实现可查阅 [tools/benchmarks/ts_bootstrap_pvalue_calibration.py](../../tools/benchmarks/ts_bootstrap_pvalue_calibration.py)（需用户自行传入 `--design`、`--preregistration-commit`、`--code-commit`、`--mode` 与 `--output` 等前置参数；历史私有预登记 JSON 未随公开仓库分发，因此无法在不提供自建冻结设计的情况下直接重跑原历史任务）。包内保留的 `ts_boot_adaptive_v2` 95% 区间覆盖证据见 [ts_bootstrap_v2_coverage.json](../../backtest_and_analysis/evaluation/calibration_data/ts_bootstrap_v2_coverage.json)，独立可运行的公开合成自适应冒烟基准可执行 `python3 -m tools.benchmarks.adaptive_inference_calibration --profile v2_boot --quick --output work/adaptive_v2_boot.json`（`reports/` 仅为本地运行输出目录，不随公开仓库提交）。

#### 时序 P 值确认性重校准

独立的路线诊断在 T=512 的九个零效应格合并得到 5.1117% 的拒绝率，
低于预登记的 5.25% 路线 A 门槛。随后换用独立种子，主矩阵使用
T ∈ {512, 1024, 2048}、h ∈ {1, 5, 20} 和 α ∈ {0.05, 0.01, 0.0025}，
并加入方差标准化 t(4)、GARCH(1,1) 和泊松跳空。T=4096 仅做耗时试算。

对每个零效应格，用 delta 法合并 warp-speed 临界值与独立评估样本的
蒙特卡洛方差。单侧 99% 拒绝率上界必须 ≤ 1.5α。全部 162 个零效应阈值
组成一个 Holm 族，家族误判失败率目标为 1%。每个 (T, α) 的合并拒绝率
必须 ≤ 1.1α，每个正负对照格的同向功效必须 ≥ 80%。另以每样本 9,999 次
复制抽查六个合成配置的生产 P 值在 α=0.05 的拒绝率。

独立高斯零效应的 T=512、h=20、α=0.0025 格拒绝率为 0.314%，
单侧 99% 上界 0.3840% 超过 0.375% 硬上限。该格在排除失败新增特征后
仍属于存留范围，超出预登记允许移除的 T=512、α=0.05 配置。
本轮重校准未通过，v3 P 值继续在其原有单品种诊断范围内发布。
脚本实现可查阅 [tools/benchmarks/ts_pvalue_recalibration.py](../../tools/benchmarks/ts_pvalue_recalibration.py) 与 [tools/benchmarks/ts_pvalue_confirmatory.py](../../tools/benchmarks/ts_pvalue_confirmatory.py)（分别要求已提交 `--design` 与上游 `--checkpoint`/`--diagnostic` 输入；历史私有预登记输入未随公开仓库分发，无法在未提供自建冻结设计时直接重跑原历史确认性实验）。独立可运行的公开合成基准可执行 `python3 -m tools.benchmarks.adaptive_inference_calibration --profile v2_boot --quick --output work/adaptive_v2_boot.json`（`reports/` 仅为本地运行输出目录，不随公开仓库提交）。

### 6.2 择优的尝试账本与多重检验

在查看结果前，将参与同一次选择的全部 `(factor_id, horizon)` 传给
`calibration.TrialLedger`。每个候选调用一次 `record(key, Trial(...))`，
保留统计量、原始检验 p 值、观测数、区间以及 `evaluate_interval_usability()`
返回的校准适用性。无原始 p 值或区间的尝试也要登记，可用 `ledger.records`
取回。候选缺记录或缺原始 p 值时，账本暂停多重校正和择优
（`select_best` 抛错，Bar 产物列出缺失候选）。时序 v3 区间附带的 P 值来自
重采样枢轴。时序 P 值确认性重校准未达到预登记的硬上限要求。
v3 继续用于诊断，`evaluate_interval_usability()` 返回 `uncalibrated`，
Bar 候选账本的时序 P 值仍为空。

- `adjusted_p_value` 按完整登记族校正原始 p，仅供审计。
- `inference_adjusted_p_value` 用于判定。旧固定窗口域的族阈值最多为区间
  标称错误率，旧 S5 自适应 HAC 域要求 95% 区间和 0.05 的族阈值。
  扩展截面 HAC 域的区间可取 95% 或 99%，族阈值独立取 0.05 或 0.01。
  该域按 §6.3 的预登记口径生成择优 p 值。其余候选以 1 参加校正，
  保留完整分母，并返回空的推断 p 值。
- `significant` 要求候选通过上述门禁，且推断校正 p 值不大于
  登记阈值 `alpha`。`best` 是显著候选中原始 p 最小者，原始 p 并列按
  登记顺序；无显著候选时为 null。
- Bar 产物的 `selection_complete` 表示原始 p 已齐且完成校正。
  `n_observations` 在时序中为有效配对数，在截面中为有效截面数。
  `n_effective` 继续作为旧字段保留相同整数，`n_dependence_adjusted`
  目前为 null（没有估计依赖调整后的样本量）。
- 公开账本按候选键核对持有期。手工登记调用
  `evaluate_interval_usability(..., horizon=h, cross_section_sizes=sizes)`，
  固定滞后传 `rh.ic.counts`（各槽实际有效配对数），自适应 HAC（`hac.bandwidth_method != "fixed"`）须先按有限 IC 掩码：`sizes = np.where(np.isfinite(rh.ic.values), rh.ic.counts, 0)`。旧固定窗口域和旧 S5 核心域要求
  32 个资产，S5 泛化域允许第 6.3 节登记的恒定宽度 32–64。扩展截面 HAC 域
  只登记恒定宽度 256 或 1024，且要求完整网格。时序使用区间内的有效配对及重采样数。`verified_horizon`
  只在提供并通过设计检查后生成，必须与候选键和登记场景的持有期一致。
  设计信息缺失或不匹配的候选仍进入审计校正。调用方负责确认实际依赖与声明场景匹配。

`adjust_pvalues(p_values, method=...)` 按输入顺序返回调整后 p 值。
Holm (`holm`) 在原始 p 值有效时控制族错误率（FWER），允许检验间
任意依赖。Benjamini–Hochberg (`bh`) 控制错误发现率（FDR），要求检验
独立或满足适用的正依赖条件。候选依赖结构未知时用 Holm。
账本核对登记清单，完整清单由发起选择的调用方提供。

可运行公开基准脚本
[tools/benchmarks/trial_ledger_calibration.py](../../tools/benchmarks/trial_ledger_calibration.py)复现独立合成压力实验。脚本输出各场景的覆盖率和多重检验结果。

### 6.3 自适应适用域与独立校准

自适应校准按方法版本和声明的依赖场景匹配登记域。核对项包括有效样本数、
网格长度、缺失模式及比例、该域登记的标称覆盖率和持有期结构下界。早期
自适应域登记 95% 区间，扩展截面 HAC 域登记 95% 和 99% 区间。截面还须核对
Spearman IC 的有效槽宽与有效自由度。时序还须核对持仓区间、有效块数、
申请复制数及有效复制数和比例。未获认证或超出适用域的观测保持 `uncalibrated`，
在 `TrialLedger.select_best()` 中以 p=1 参与推断校正。

`evaluation.v2` 保存 `interval_usability.adaptive_observation`。登记证据绑定版本、
适用域 ID 和报告 SHA-256。截面候选的账本门控核对观测数、持有期、区间端点和
按产物区间标称覆盖率重算的 Student t 双侧审计 p 值，包括登记阈值处的边界。
Bar 入库按可信的登记前源码版本复验扩展截面 HAC 域涉及的冻结适用性，新产物按当前
登记复验。时序 v3 的诊断 P 值见 §6.1。原 14 项固定窗口登记按 §6.1 解释。

S4 用根种子 `93620261120` 对 160 个覆盖格和 4 个相关候选族执行历史联合门禁。
该次验证有 19 个泛化覆盖格欠覆盖，`iid` 混合族 BH FWER 为 8.60%，当时两法均未登记。

S5 用独立根种子 `93620261125` 对 88 个覆盖格和 4 个相关候选族每格重复 500 次，
按方法独立判定。HAC 的 8 个核心格、54 个泛化格、2 个方向判据和 4 个相关族全部通过。
混合族 BH 用 FDR 判定，FWER 随报告提供。`iid` 混合族的 BH FDR 为 3.22%，FWER 为 8.80%。
Bootstrap 的 8 个核心格和 2 个方向判据通过，18 个泛化格中有 3 个覆盖 460/500，
低于逐格下限 461/500。S5 整体判定为失败，HAC 依独立门禁获准登记。

- S5 为 `cs_hac_adaptive_v1` 登记 8 个核心域和 1 个泛化域。核心场景为 `iid`、`strong_ar`、
  `overlap`、`gaps`、`heteroskedastic`、`combined`、`positive_effect` 和
  `negative_effect`，使用固定 `T=512, N=32` 及对应持有期与精确缺口模式。
  泛化场景 `generalized_ar_heteroskedastic` 要求 `256 ≤ T ≤ 1024`、有效槽的恒定
  宽度 `32 ≤ N ≤ 64`、至少 180 个有效槽、缺失率至多 30% 和有效自由度至少 4。
  支持 `h ∈ {1, 5, 20}`，缺口模式为 `none`、`periodic_17_3` 或 `periodic_17_5`。
  匹配且估计有效时返回 `calibrated_pass`，账本用已绑定的双侧 p 值进行显著性判定。
  `T=128`、`N=16` 或其他超域观测保持 `uncalibrated`。
扩展截面 HAC 域对完整截面网格的 `cs_hac_adaptive_v1` 双侧解析 P 值做了独立预登记。
矩阵覆盖离散的 `N ∈ {32, 64, 256, 1024}`、`T ∈ {256, 512, 1024}`、
`h ∈ {1, 5, 20}` 和 `α ∈ {0.05, 0.01, 0.0025}`，加入单位方差 t4 和
GARCH(1,1) 的零效应及正负对照。单格以单侧 99% Clopper–Pearson 上界
检验 `size ≤ 1.5α`，用双侧精确二项检验对全部 540 个零效应格做 1% Holm
校正。每个 `(N, T, α)` 合并零效应拒绝率须 `≤ 1.1α`，每格正负对照的同向
功效须至少 80%。退路沿用全族 Holm 结论，只可保留通过的预设离散水平组合。
完整矩阵未通过。按预登记退路排除 t4 和 GARCH，追加的证据只适用于显式声明
`independent_null`、`ar1_null` 或 `overlap_null` 的完整恒宽 Spearman 网格。
适用档位为 `N ∈ {256, 1024}`、`T=1024`、`h ∈ {1, 20}` 和
`α ∈ {0.01, 0.05}`。原有 S5 和固定窗口证据沿用各自的域。
对本次追加域，账本审计校正使用产物原始解析 P 值。择优用同一个统计量、HAC
方差和自由度，按预登记的 95% 区间口径重算 P 值，再取大于等于该值的最小
登记档，超过 0.05 时使用 1。95% 或 99% 区间的端点均按原口径保留。
家族阈值独立取 0.05 或 0.01。
可运行公开基准脚本 [tools/benchmarks/eval_engine_coverage_calibration.py](../../tools/benchmarks/eval_engine_coverage_calibration.py) ·
[包内保留摘要](../../backtest_and_analysis/evaluation/calibration_data/cs_hac_adaptive_v1_size.json)

- S5 自适应 HAC 包内覆盖摘要见
  [cs_hac_adaptive_v1_coverage.json](../../backtest_and_analysis/evaluation/calibration_data/cs_hac_adaptive_v1_coverage.json)。

- `ts_boot_adaptive_v1` 登记 0 域，生产一律返回 `uncalibrated`。
  `T=128` 和 `T=256` 同时低于 S5 泛化候选域的 `T=512` 下界。
- `ts_boot_adaptive_v2` 在 S3 校准中以独立根种子完成每格 500 次复验，8 个核心格、
  18 个泛化格及正负方向判据全部通过，登记 8 个核心域和 1 个泛化域。核心沿用上述
  8 个场景名，每域精确绑定 `T=512`、单品种及对应的持有期与缺口模式。
  泛化域 `generalized_ar_heteroskedastic` 仅支持单品种的 `T ∈ {512, 1024}`、
  `h ∈ {1, 5, 20}` 与缺口模式 `none`、`periodic_17_3`、`periodic_17_5`，
  至少 360 个有效配对、缺失率至多 30%。泛化域证据取偏离 95% 最大的
  `3:008` 格，覆盖 462/500。
  所有域要求验证持仓区间和精确缺口位置，至少 4 个有效块，请求复制数至少 999，
  配置的最少有效复制数至少 900，有效复制同时达到配置下限与 90%，每复制最少配对数
  精确等于 4。域内且估计有效的观测回读为 `calibrated_pass` 并绑定 `verified_horizon`。
  域外、缺少核验字段或声明与观测不符的区间保持 `uncalibrated`。v2 的登记覆盖区间，
  v3 的 P 值诊断及其单独的发布门禁见 §6.1–§6.2。

#### 路线 B：一般化实证适用域

阶段 1B / 1C 的预登记合成 Monte Carlo 证据独立按方法判定，完整矩阵并非全部通过。
[阶段 1B Bootstrap manifest](../../backtest_and_analysis/evaluation/calibration_data/ts_bootstrap_v2_generalized.json)
保留 22/26 格；[阶段 1C HAC manifest](../../backtest_and_analysis/evaluation/calibration_data/cs_hac_adaptive_v1_large_sample.json)
保留 46/200 格（每个保留边界须有直接零假设 Size 证据及双向检验力）；增补
[阶段 1C HAC α=0.01 manifest](../../backtest_and_analysis/evaluation/calibration_data/cs_hac_adaptive_v1_large_sample_alpha001.json)
保留 46/46 格（25,000 次零假设重抽样，补充 `α=0.01` P 值阈值）。
[阶段 1B HAC manifest](../../backtest_and_analysis/evaluation/calibration_data/cs_hac_adaptive_v1_generalized.json)
仅供审计：其部分长持有期仅有非零效应支持，不作为注册依据。
两份预登记及各 manifest 的 `preregistration_commit`、`source_report_sha256`、
`manifest_sha256` 精确值见 [评估政策](../EVAL_POLICY.zh-CN.md) 表。

| 登记域（Spearman，α=0.05） | 精确必要条件 |
| --- | --- |
| `cs_hac_adaptive_v1:generalized_empirical` | T ≥ 4096；n_valid ≥ 3648；有效截面 N_min ≥ 32（允许时变宽度，无上界）；缺失 ≤ 10%；离散持有期 h ∈ {1, 5}；h/n_valid ≤ 0.0013706140350877192；effective_df ≥ 98.6773 |
| `cs_hac_adaptive_v1:generalized_empirical:mid_sample` | 2048 ≤ T ≤ 4095；n_valid ≥ 1824；有效截面 N_min ≥ 32（允许时变宽度，无上界）；缺失 ≤ 10%；离散持有期 h ∈ {1, 5}；h/n_valid ≤ 0.0027412280701754384；effective_df ≥ 56.0868（仅 α=0.05，`TrialLedger` 严格离散至 `(0.05,)`；`α=0.01` 在 `overlap_null`/`fixed_32`/`h=5` 2 格未通过 1% Holm） |
| `ts_boot_adaptive_v2:generalized_empirical` | 单品种 T ≥ 256；n_valid ≥ 256；缺失 ≤ 20%；整数 1 ≤ h ≤ 60；h/n_valid ≤ 0.049019607843137254；effective_blocks ≥ 5.3333；intervals_verified=True；请求复制 ≥ 999、配置最少有效复制 ≥ 900、实际有效复制 ≥ 配置下限且 ≥ 90%，每复制最少配对数 = 4 |

`generalized_empirical` 与 Bootstrap v2 无 T 上界；`cs_hac_adaptive_v1:generalized_empirical:mid_sample` 通过 [T=2048 中样本 HAC manifest](../../backtest_and_analysis/evaluation/calibration_data/cs_hac_adaptive_v1_mid_sample.json) 保留 `23/46` 格并严格限定 `2048 ≤ T ≤ 4095`（在已认证的 T ≥ 4096 下端内插，绝不向 T < 2048 外推，且 `T ≥ 4096` 保持既有判定与 mismatch reasons 逐项不变）。`α=0.01` 在 `T=2048` 虽 23 格覆盖率均达标但 `overlap_null` `fixed_32` `h=5`（`random_sparse_10` 与 `contiguous_block_10`）未过 1% Holm，故 `mid_sample` 域不开放 `α=0.01`（`TrialLedger` 仅支持 `(0.05,)`）。适用限制：真实收益高自相关（如 `0.99`）且 `h=1` 的噪声因子误判率仍约为标称值两倍，本域不解决该现象。回放保护（`utils/bar_evaluation/replay_guards.py` / `interval_validation.py`）对 pre-源码快照产出的 `2048 ≤ T ≤ 4095` 历史 `uncalibrated` 归档维持历史结论，不追认显著性。原始网格 T 保留空槽；`other` 不要求 mod-17 周期，
显式 `periodic_17_*` 的 HAC 掩码仍必须精确一致。HAC 的最小宽度取有效截面，
不能用平均宽度替代。HAC h ∈ {20, 21}（已在阶段 1C 网格实测但未获保留）及 h ∈ {2, 3, 4} 或其他 h≥6（未纳入阶段 1C
直接零假设与检验力网格）均保持 Fail-Closed `uncalibrated`，T<4096 不获 `generalized_empirical` 认证、T<2048 均不获认证（仅 2048 ≤ T ≤ 4095 且满足 `mid_sample` 条件时获该域 `α=0.05` 区间认证），`mid_sample` 的 `α=0.01`（及各域 `α=0.01` 区间）、
缺失>10% 或 df 不足均不获认证；regime-switching/GARCH 压力不在 HAC
保留证据中（该数值谓词不自动识别 DGP）。Bootstrap T<256、n_valid<256、
h≥61、缺失>20%、持有期占比或有效块数超界、未验证持仓区间均不获认证。
不外推至 `ts_boot_adaptive_v3_p`。

区间上的 `calibration_scenario=None` 保持原值；仅在观测构造时映射为
`generalized_empirical`。显式空串或未知场景仍 Fail-Closed，既有显式场景
与三份历史 manifest 原样保留。回读按可信登记前源码身份（覆盖 `f64b32e8` 与 `bafdf138` 及祖先）还原旧声明，不给历史
产物追认新证据；对原本即 `uncalibrated` 且缺失观测字段的旧纯描述产物亦允许无显著性兼容回放；当前产物核对观测、证据与 `calibration_scenario` 键的全部字段（包括 `uncalibrated` 经验观测）。
`evaluate_interval_usability` 决定校准状态，不以原始 P 值替代域核验。
HAC（`cs_hac_adaptive_v1:generalized_empirical`）在 `TrialLedger` 的家族校正中，当观测同时满足 Phase 1C 与 `α=0.01` 增补域条件时按 `(0.01, 0.05)` 保守离散化调整 P 值（95% 区间口径 P 值 `<= 0.01` 取 `0.01`、`<= 0.05` 取 `0.05`，否则取 `1.0`；越出 `α=0.01` 增补域边界或缺少自适应观测时保守回退 `(0.05,)`；原始解析 P 值原样保留仅供审计；`< 0.01` 尾部选优仍须另行独立预登记更小 `alpha` 研究）；
零信号不因域内而自动显著，域外即使原始 P 值极小也不显著。
Bootstrap v2 仅认证区间，无可用于账本选优的 P 值。

可运行公开基准脚本
[tools/benchmarks/adaptive_inference_calibration.py](../../tools/benchmarks/adaptive_inference_calibration.py)复现自适应区间的合成覆盖率和多重检验实验。
[Bootstrap v2 包内覆盖摘要](../../backtest_and_analysis/evaluation/calibration_data/ts_bootstrap_v2_coverage.json)

## 9. 夹具索引

- [`tests/test_eval_engine_s0_labels.py`](../../tests/test_eval_engine_s0_labels.py) 覆盖两种标签的相同价格反例、缺 Bar、提前收市、夏令时切换和期货换月。
- [`tests/test_eval_engine_s4_unified_labels.py`](../../tests/test_eval_engine_s4_unified_labels.py) 通过统一入口验证相同价格反例的成交时间、价格及单位，并将日频结果逐值比对到重构前的冻结输出。
- [`tests/test_alphalens_runner_correctness.py`](../../tests/test_alphalens_runner_correctness.py) 验证日频两资产的 30 个有效截面均保留 IC。

S0-B 的数值反例见 [`tests/test_eval_engine_s0_counterexamples.py`](../../tests/test_eval_engine_s0_counterexamples.py)。

| 反例 | 用例 | 固定预期 |
| --- | --- | --- |
| 缺失与排名 | `test_spearman_ranks_only_pairwise_valid_observations` | 成对有效后排名得到 0.5，先给全列因子排名得到 0.3273268354。 |
| 持有期独立性 | `test_missing_five_day_labels_do_not_change_one_day_statistics` | 删除 5 日标签后，1 日 IC、样本数、分桶收益和不可估计状态逐时点一致。旧路径会在清洗时去掉常数因子截面，夹具同时保留该截面的成对样本数和原因码供统一结果验收。 |
| 原始及截面超额分桶收益 | `test_legacy_quantile_return_response_to_common_shift` | 加同一常数后，旧 Alphalens 主路径的超额桶收益不变，强制回退的原始桶收益平移同一常数。 |
| 时间权重及价差配对 | `test_quantile_time_weights_and_paired_spread_standard_error` | 时间等权得到 3%，混合 12 条观测得到 5%。同一时点配对后的价差均值为 4%，描述性标准误为 2%。 |
| 单一有效截面的 ICIR | `test_single_valid_daily_ic_legacy_ir_and_frozen_icir` | 旧 IR 为唯一 IC（+1），统一结果期望缺失并带 `insufficient_valid_cross_sections`，对应第 8 节的有意差异。 |
| 方向准确率 | `test_directional_accuracy_uses_same_denominator_for_hits_and_up_baseline` | 全看多的命中率和上涨基准率均为 80%，提升为 0。零信号弃权，零收益进入分母且不命中。 |
| HAC | `test_bartlett_lag_four_understates_five_step_long_run_variance`、`test_hac_preserves_missing_slots_in_lag_one_products` | 五项重叠收益的理论长期方差为 25，四阶 Bartlett 值为 17。缺失反例的一阶 Bartlett 均值方差在保留网格时为 0.03125，压紧后为 0.015625。 |

| 阶段 | 回归入口与夹具 |
| --- | --- |
| S1 | [Alphalens 参照测试](../../tests/test_eval_engine_s1_alphalens_ref.py)、[日频主路径与回退快照](../../tests/test_eval_engine_s1_runner_golden.py)、[合成日频快照](../../tests/fixtures/eval_engine/baseline/synthetic.json)、[性能基准脚本](../../tools/benchmarks/eval_engine_baseline.py)。S1-B 私有 Harness 合成回放的结果见第 10.2 节。 |
| S2 | [面板与内核逐值对照](../../tests/test_eval_engine_s2_kernels.py)、[内核性能门禁脚本](../../tools/benchmarks/eval_engine_kernels.py)。 |
| S3 | [截面统计](../../tests/test_eval_engine_s3_cross_section.py)、[时序统计](../../tests/test_eval_engine_s3_time_series.py)、[合成校准及尝试账本](../../tests/test_eval_engine_s3_calibration.py)。 |
| S4 | [日频标签端点冻结值](../../tests/fixtures/eval_engine/baseline/s4_forward_returns.json)。 |
| S5 | [无前视篡改测试](../../tests/test_eval_engine_s5_no_lookahead.py)。 |
| S6 | [统一入口与旧适配器](../../tests/test_eval_engine_s6a_adapters.py)、[Harness 和聚宽构建回归](../../tests/test_eval_engine_s6_zero_regression.py)。 |
| S7 | [时序诊断与合成 NQ 验收](../../tests/test_eval_engine_s7_ts_diagnostics_nq_acceptance.py)、[冻结夹具](../../tests/fixtures/eval_engine/ts_diagnostics_contract/README.md)。 |

## 10. 性能基线

基线基准在 S1-B 验收版本上测量旧评测入口。三组输入均使用种子 791 生成，每隔 113 个因子值设为缺失。日频使用合成交易日和 `ForwardReturnsCalculator` 生成 1 日收益，分钟评测使用 `BarReturnLabeler` 生成同 Session 的 Bar 收益。单品种 NQ 使用 2020–2025 年 `CME Globex Equity` 的 ETH 1 分钟网格，扣除日历中的休市和中断，并评测 1、5、15 和 60 根 Bar 的持有期。

下面是 S1-C 在 S1-B 验收版本上生成旧入口基线时使用的命令。

```sh
python3 -m tools.benchmarks.eval_engine_baseline
```

在当前版本运行这条命令会调用当前适配器。所得耗时仅代表当前版本，历史门禁仍需使用
S1-C 冻结产物。

每个方法在新的进程中串行运行三次。墙钟从评测调用开始，包含旧入口的清洗、IC、分桶及其默认诊断，输入生成与标签计算在计时之前完成。SciPy 参照对每个持有期先取成对有效样本，再在截面路径用 `groupby(date).apply(spearmanr)`、在时序路径沿整个 NQ 序列计算 IC。脚本核对每期有效配对数、能估计 IC 的截面或品种数和 IC 均值，旧入口与参照的 IC 均值绝对误差上限为 `1e-12`。日频先核对每个有限因子都有唯一的有限标签，再用 `AlphalensRunner` 的 `max_loss=0` 校验清洗后完整保留这些配对。

峰值内存使用子进程 `resource.getrusage(RUSAGE_SELF).ru_maxrss`，统一换算为字节，覆盖导入、造数和评测。JSON 另记评测开始前的峰值。遇到超时，JSON 保留已完成的尝试，并用 `timeout_stage` 区分准备和评测。准备超时的尝试将评测耗时和两项 RSS 留空。如果另一方法已完成准备，该场景仍有经测得的输入规模和有效配对数。评测超时保留已测得的评测耗时与 RSS，IC 和该方法的耗时中位数留空。若评测进程需要强制终止，评测前已实测的 RSS 可作为下界。

2026-11-18 在 Apple M2 上完成全部 18 次运行。环境为 Python 3.12.7、NumPy 1.26.4、pandas 2.3.3。表中时间取三次中位数，RSS 取每种方法的三次最大值。

| 场景 | 时点 × 资产 × 持有期数 | 成对有效样本数 | 旧入口 / SciPy（秒） | 旧入口 / SciPy 峰值 RSS（MiB） |
| --- | ---: | --- | ---: | ---: |
| 日频截面 | 1,000 × 2,000 × 1 | 1,982,300 | 21.376 / 0.992 | 807.2 / 683.2 |
| 分钟截面 | 60,000 × 50 × 1 | 2,971,272 | 105.673 / 32.916 | 2,068.8 / 1,843.7 |
| NQ 1min 时序 | 2,127,150 × 1 × 4 | 2,106,787 / 2,100,635 / 2,085,269 / 2,016,090（1 / 5 / 15 / 60 根） | 36.332 / 2.897 | 3,740.3 / 3,785.6 |

两组截面的 IC 均值逐次一致，NQ 的最大绝对差为 `5.55e-17`。NQ 旧入口的内存峰值在造数阶段已达到。公开检出可运行 `python3 -m tools.benchmarks.eval_engine_baseline --output work/perf_baseline.json` 在本地输出目录生成基线 JSON（省略 `--output` 时默认写入本地 `reports/` 输出目录，该目录不随公开仓库提交），或用随仓库分发的 [tools/benchmarks/eval_engine_kernels.py](../../tools/benchmarks/eval_engine_kernels.py) 与合成夹具运行第 10.1 节的冒烟。

### 10.1 S2-B NumPy 内核性能门禁

在公开仓库根目录可运行合成冒烟。它将三组小样本的内核结果与实时 SciPy 计算
对照，无需冻结基线，并跳过全尺寸性能门槛。

```sh
python3 -m tools.benchmarks.eval_engine_kernels --smoke
```

如需按全尺寸基线复现，先在本地工作目录生成基线 JSON，再通过 `--baseline` 传入（`reports/` 仅为默认本地运行输出目录，不随公开仓库提交）：

```sh
python3 -m tools.benchmarks.eval_engine_baseline --output work/perf_baseline.json
python3 -m tools.benchmarks.eval_engine_kernels --baseline work/perf_baseline.json
```

正式运行使用同一批合成输入生成器，逐场景核对规模、标签元数据和预计算配对数。
每次运行都用内核返回的计数逐持有期比对 S1-C SciPy 参照，要求配对数和可估计
IC 组数相等、IC 均值绝对误差不超过 `1e-12`。墙钟与 S1-C 一样从已有标签开始。
S2-B 计入将标签整理为数组以及全部持有期的 Spearman。两个截面场景还计入五分位
分配和桶内求和及计数。合成 Bar 输入是稠密网格，可依照造数顺序重排为数组。
S1-C 的旧入口另包含清洗、完整分桶统计和默认诊断。NQ 门禁计量单品种时序
Spearman。训练期分位拟合见第 14 节。

墙钟和进程峰值 RSS 采用 S1-C 的三次独立进程串行口径。另起进程用
`tracemalloc` 记录五分位分配期间新增的峰值分配量，已有面板不计入该列。
NQ 的内存剖析在时间轴上做全样本描述性分位分配。三组合成因子值均为一般
数量级的有限值或缺失值，分位计算走正常有序边界路径，极值导致的无序边界
分支未在此基准触发。

2026-11-18 的最终复测与 S1-C 机器和版本信息一致。时间取三次中位数，进程
RSS 取三次最大值，分位分配采用单独的内存采样。

| 场景 | 成对有效样本数（按持有期） | S1-C 旧入口 / SciPy（秒） | S2-B（秒） | 门槛（秒） | 旧入口 / S2-B 峰值 RSS（MiB） | S2-B 分位分配峰值（MiB） |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 日频 1,000 × 2,000 | 1,982,300 | 21.376 / 0.992 | 0.524 | 21.376 | 807.2 / 617.8 | 113.2 |
| 分钟截面 60,000 × 50 | 2,971,272 | 105.673 / 32.916 | 0.557 | 1.000 | 2,068.8 / 2,498.5 | 201.8 |
| NQ 1min 2,127,150 × 1 × 4 | 2,106,787 / 2,100,635 / 2,085,269 / 2,016,090 | 36.332 / 2.897 | 2.137 | 3.000 | 3,740.3 / 3,748.0 | 119.7 |

最终复测三项均通过，成对样本数和可估计 IC 组数逐次逐持有期一致，最大 IC
均值绝对误差为 `1.055e-15`。最终三组的进程峰值 RSS 均在准备阶段达到。
首轮 NQ 中位数为 3.353 秒，后两轮为 2.410 和 2.137 秒。
额外一次 NQ CPU 剖析中排名耗时 1.950 秒，占评测阶段的约 94%，其中
`argsort` 占 1.446 秒。逐次数据和剖析随内核门禁运行归档。
门禁产物名为 `perf_kernels_20261118.json`。

### 10.2 S6-B 端到端门禁

如需按全尺寸基线运行端到端基准，先在本地工作目录生成基线 JSON，再通过 `--baseline` 传入（`reports/` 仅为默认本地运行输出目录，不随公开仓库提交）；也可运行第 10.1 节的合成内核冒烟：

```sh
python3 -m tools.benchmarks.eval_engine_baseline --output work/perf_baseline.json
python3 -m tools.benchmarks.eval_engine_e2e --baseline work/perf_baseline.json
```

从 S1-C 的预计算标签开始计时，运行切换后的日频、Bar 截面与 Bar 时序三个适配器。
计入输入校验、面板整理、统计和旧接口产物格式化。每个场景在独立进程中测三次，
记录单次耗时、峰值 RSS、输入规模、有效配对数、可估计 IC 组数和 IC 均值。
配对数和可估计组数须与 S1-C 逐持有期相等，IC 均值绝对误差须在 `1e-12` 内。
日频同时由 `max_loss=0` 校验评测入口保留了输入配对。

2026-11-19 在 Apple M2 上完成最终九次运行，墙钟耗时 138.36 秒，退出码 0。
表中为评测调用耗时（秒）。

| 场景 | 三次耗时 | 中位数 | 上限 |
| --- | ---: | ---: | ---: |
| 日频截面 | 3.791172、3.634596、3.511918 | 3.634596 | 21.375780 |
| 分钟截面 | 0.593254、0.555982、0.590985 | 0.590985 | 1.000000 |
| NQ 1min 时序 | 1.756502、1.778434、1.837921 | 1.778434 | 3.000000 |

三项速度门禁均通过。九次运行的逐持有期配对数和可估计 IC 组数与 S1-C
逐项一致，IC 均值最大绝对差为 `8.604e-16`。Bar 的完整标签表、排除统计和
其他 v1 字段均在计时内生成。最终产物为 `perf_s6_e2e_20261119_r5.json`。

S1-A 合成日频主路径与回退路径均通过 `1e-12` 比对。普通 float32 保留按日
单精度去均值的舍入，pandas 可空 `Float32` 沿用原始收益回退和空标准误。
S1-B 合成 Harness 复跑的三个窗口入选因子与顺序完全一致，九个权重的最大绝对
误差为 0。固定输入下，聚宽构建生成的 126,151 字节单文件通过 S6-A SHA-256
比对。S0–S6 和受影响调用方的 30 文件回归为 802 项通过、2 项跳过，已开启 S1-B
合成复跑。跳过的两项分别为真实日频主路径和强制回退，均需外置库挂载后验证。

## 16. S7 时序诊断与 NQ 1min 验收

时序诊断夹具以仓库内已确认的输入行、标准 Bar 输出字段和数学预期为依据。
`time-series-analysis --config <path> --diagnostics-report` 通过 Harness
发布 `time_series_diagnostics.v1`、`diagnostics_report.csv` 和 `diagnostics_report.md`，
同时发布四个标准 Bar 文件。切分报告使用 `time_series_diagnostics.v2`。
诊断 JSON 内嵌评估 `summary.json`。测试核对文件哈希、退出时间、剔除守恒、
同一时序组的条件收益、方向计数、全部网格相位和移动块重排名。
报告字段与发布时序见 [时序研究契约](../time_series_contract/evaluation_cli_and_results_db.md#时序深度诊断报告)。
诊断报告在每个持有期的 `interval_usability` 中附加校准状态、依据和两项可用性，
并在 Markdown 区间表后逐品种和持有期展示判定。全样本诊断 CSV 列与
`bootstrap` 字段沿用 S7 的诊断契约。

NQ 1min 的 S7 结果来自固定种子的**合成工程验收**，报告标记
`real_market_data_used=false`。训练为 2020–2025 年，OOS 为 2026 年。
以 CME Globex Equity 应有分钟网格生成 ETH 输入，RTH 与 NYSE 会话取交集。
每种视图分别用清除后的 1 Bar 训练 IC 确定方向，以训练信号拟合五分位
和 z-score 参数。各视图的 OOS 复用对应训练拟合身份。持有期为 1、5、15、
60 根，区间用 240 Bar 块做 99 次移动块重排名，用于工程验收。

| 视图 | 训练网格槽位 | OOS 网格槽位 |
| --- | ---: | ---: |
| ETH | 2,127,150 | 354,825 |
| RTH | 585,960 | 97,530 |

合成年界处于休市间隔，`same_session` 标签的实际跨界清除数为 0。
独立边界夹具覆盖退出等于首个 OOS 可用信号时刻时保留、晚一根时清除。
[合成报告生成器](../../tests/fixtures/eval_engine/ts_diagnostics_contract/nq_1min.py)
输出 JSON 和 Markdown，并记录数据及拟合身份。
真实 NQ 1min 在外置盘挂载、数据覆盖核验后，按已冻结的边界和评测政策补跑。
