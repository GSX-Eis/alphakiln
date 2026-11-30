# 评测政策（Evaluation Policy）

[English](EVAL_POLICY.md) · 简体中文

## 统一评测引擎

- 使用信号可知时钟（signal availability clock）划分训练样本与样本外（OOS）样本。针对每个预测期（horizon），剔除实际退出时刻晚于首个预期 OOS 信号可知时刻的训练标签，保留恰好落在该边界上的退出。日频退出映射至计划交易时段收盘，Bar 退出映射至计划 Bar 结束时刻，并考虑提前休市情况。保留各预测期的资格计数与净化（purge）计数，包括退出价格缺失的计划跨界样本。
- 截面评估使用基于信号时刻股票池及有限可用因子的 `per_cross_section`，缺失未来标签会影响有效样本对计数。时序切分使用 `fitted_on_train`，仅在训练集上冻结分箱边界、方向与任何标准化参数，并对训练集与 OOS 报告相同的 `fit_identity`。全样本时序分箱仅作描述统计。
- 在查看结果前先冻结置信水平、时间网格与统计推断配置。截面均值 IC 在完整网格上使用 Bartlett HAC，滞后阶数不少于 `h - 1`。时序 Spearman IC 使用长度不少于 `h` 的成对移动分块（paired moving blocks），保留缺失槽位并在每次重抽样中重新排序。记录随机种子、重抽样次数及最小有效计数。
  选择开启的 `ts_boot_adaptive_v3_p` 基于同一学生化枢轴量（studentized pivots）报告诊断性双侧 P 值，要求至少 9,999 次请求重抽样、90% 有效重抽样比例以及匹配的预登记单标的实验设计。在将该法用于候选筛选前，需分别在 0.05、0.01 与 0.0025 水平上验证原始 P 值的第一类错误（size）。
  该验证合并了来自 warp-speed 截断与评测抽样的蒙特卡洛不确定性，162 行零假设阈值构成一个 1% 水平的 Holm 检验族。要求每个单侧 99% 第一类错误率上界不超过 1.5α，各 `(T, α)` 内合并的第一类错误率不超过 1.1α，且正负双向效应的检验功效（power）均至少达到 80%。需执行预登记的生产 P 值等价性抽检，且仅应用预登记的范围缩减规则。
  须在独立、序列相关及重叠合成零假设下按预设容差验证覆盖率（coverage），同时验证已知正负效应。报告覆盖率失败项及测试配置。冻结的 AR(1) 模拟在滞后 16、块长 17 处低于容差。
- 区间校准状态默认为 `uncalibrated`。仅当存在显式声明的相依性场景以及与之匹配的方法、有效窗口、预期网格长度和名义覆盖率时，才可解析已登记的校准证据。提出统计显著性结论要求区间可估计、具备适用证据并达到 `calibrated_pass`，同时通过研究门禁与多重检验门禁。冻结的覆盖率证据要求 HAC 具备完整 IC 网格，且 moving-block Bootstrap 具备完整因子-收益样本对网格及 399 次请求且全部有效的重抽样。有限描述性统计量应独立报告。历史旧版日频 HAC 的 t 值与 p 值仅作未校准诊断量处理。
- 在查看结果前，将同一次筛选中尝试的所有因子/预测期组合全部登记到 `TrialLedger`，记录每次尝试的统计量、样本量、原始 P 值与可用区间，并在账本中保留缺失 P 值的记录。仅当所有已登记 P 值均可用且完成调整后，才报告入选检验。任意相依结构下使用 Holm 控制族错误率（FWER）；独立或合适正相依下使用 BH 控制错误发现率（FDR）。原始 P 值必须具备适用于对应方法、实验设计与筛选阈值的校准证据。选择开启的时序 v3 P 值在其既有单标的域内仍属诊断性质。确认性重校准在 `T=512, h=20, α=0.0025` 的高斯独立零假设下未通过硬性上界，处于已登记回退范围之外。须报告完整检验族及多重检验调整结果。
- 打开真实 OOS 数据前必须满足适用的暴露协议（exposure protocol）。记录数据溯源信息，并严格区分合成数据工程验收与真实 OOS 证据。
- 针对扩展截面 HAC 研究，模拟前先冻结精确的 `N`、`T`、预测期与 `alpha` 水平。要求每个零假设单元的单侧 99% 精确二项分布上界不超过 1.5α；对完整预登记零假设族上的双侧名义水平检验在 1% 水平应用 Holm 校正。要求每个 `(N, T, α)` 的合并零假设拒绝率不超过 1.1α，且每个带符号对照组的功效达到 80%。仅应用预登记收窄规则并保留原始 Holm 结果。所得证据覆盖三种已登记高斯零假设场景下 `T=1024`、`N ∈ {256, 1024}`、`h ∈ {1, 20}`、`α ∈ {0.01, 0.05}` 的完整等宽 Spearman 网格。对这些新增域，审计保留已发布区间及其原始解析 P 值；用于筛选时，计算预登记 95% 区间对应的 P 值并向上取整至最小受支持阈值（若超过 0.05 则取 1）。95% 或 99% 区间可配对任一受支持的族 alpha。更早的登记记录保留其既有门禁。
  上述扩展截面 Adaptive HAC（`T=1024`、`N ∈ {256, 1024}`）留存检验水平证据见包内清单 [cs_hac_adaptive_v1_size.json](../backtest_and_analysis/evaluation/calibration_data/cs_hac_adaptive_v1_size.json)（原始历史 `cs_hac_calibration.py` 与预登记输入未随公开仓库分发，无法直接按原始脚本重跑）；S5 自适应截面 HAC 覆盖率证据见 [cs_hac_adaptive_v1_coverage.json](../backtest_and_analysis/evaluation/calibration_data/cs_hac_adaptive_v1_coverage.json)；S3 时序自适应 Bootstrap v2 覆盖率证据见 [ts_bootstrap_v2_coverage.json](../backtest_and_analysis/evaluation/calibration_data/ts_bootstrap_v2_coverage.json)。如需在本地复现 §6.1 固定窗口（`T=512`、`N=32`、Bartlett HAC 与移动块 Bootstrap）的通用合成覆盖率校准，可运行 `python3 -m tools.benchmarks.eval_engine_coverage_calibration --output work/coverage_calibration.json`（该脚本对应 §6.1 固定窗口校准，而非上述扩展域历史研究；`reports/` 仅为本地运行输出目录，不随公开仓库提交）。

公式、校准结果与测试夹具链接见[统一评测引擎](EVALUATION_ENGINE.md)。

## 退出码语义
- `0`
  执行成功或预演（dry-run）成功
- `2`
  前置条件失败，如缺少数据库、配置或对齐证据
- `3`
  执行失败，如子进程非零退出或超时
- `4`
  质量门禁失败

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
