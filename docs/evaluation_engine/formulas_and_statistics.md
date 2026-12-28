# 统一评测引擎：数学公式、截面/时序统计与状态规范

[English](formulas_and_statistics.en.md) · 简体中文

> 所属主契约：[统一评测引擎总览](../EVALUATION_ENGINE.md) · 同系列专题：[区间校准、夹具与性能基线](calibration_and_benchmarks.md) · [内核接口与评测入口](interfaces_and_entrypoints.md)

## 1. 前瞻收益标签

令 $t$ 为信号所在的交易日或 Bar 序号，$k$ 为整数入场偏移，$h\ge 1$ 为整数持有期。下标使用日历应有序列上的位置。

| 标签 | 入场时间及价格 | 退出时间及价格 | 输出 |
| --- | --- | --- | --- |
| 日频，$k\ge 0$ | $t+k$ 交易日收盘，收盘价 $C_{t+k}$ | $t+k+h$ 交易日收盘，收盘价 $C_{t+k+h}$ | `hD`，单位为小数 |
| Bar，$k\ge 1$ | 第 $t+k$ 根 Bar 开始时间，开盘价 $O_{t+k}$ | 第 $t+k+h-1$ 根 Bar 实际结束时间，收盘价 $C_{t+k+h-1}$ | `return_pct`，单位为百分数 |

$$
r^{\mathrm{daily}}_{t,h}=\frac{C_{t+k+h}}{C_{t+k}}-1,\qquad
r^{\mathrm{bar,pct}}_{t,h}=100\left(\frac{C_{t+k+h-1}}{O_{t+k}}-1\right).
$$

日频收益仍归到信号日 $t$ 和资产键。`ForwardReturnsCalculator` 接收收盘价序列，输出日期键和收益列。入场、退出用无时区的交易日键表示，其成交时刻均为交易所当日实际收盘。`execution_lag=0` 表示信号日收盘入场，使用者须确保信号在该成交时刻可用。

在现有 `BarReturnLabeler` 中，信号键 `signal_timestamp` 为信号 Bar 开始的 UTC 时刻，`signal_available_at` 为信号 Bar 实际结束的 UTC 时刻。`entry_timestamp` 为入场 Bar 开始，`exit_bar_timestamp` 为退出 Bar 开始，`exit_timestamp` 为退出 Bar 实际结束。成交价格分别记为 `entry_price` 和 `exit_price`。`price_change_points` 等于退出价减入场价，单位为价格点。

跨标签的统计公式统一使用小数收益 $r$，即 `return_pct / 100` 用于 Bar；Bar 标签原字段仍用百分数。IC、ICIR 与方向命中率不随收益单位的正比例缩放改变。收益、价差及收益标准误对外报告时须标明单位。

### 交易日历、缺口与换月

- 日频沿核验过的开市日推进。休市日不占位，提前收市日仍占一个交易日。应有交易日即使没有任何观测也保留位置。入场或退出收盘价缺失则该标签缺失。日频公式只要求两端收盘价齐全，缺少中间收盘价时仍使用原定两端。
- Bar 按资产、频率、所选 ETH/RTH 视图在交易所应有网格上推进。休市、午休和交易时段中断不占槽位。提前收市以该交易日历规定的实际边界为准，桶的结束时间取调度结果。夏令时按交易所时区生成时段后转换为 UTC，同一当地时刻的 UTC 偏移可随会话改变。
- 只有所选视图网格上已观测的信号 Bar 才进入标签候选。信号 Bar 完全缺行时，该资产、频率和时点在各持有期均产生零条标签记录，候选数和剔除数均不增加。该槽位仍属于应有网格。
- 已观测但标为不完整（`is_complete=False`）的信号 Bar 进入候选，触发 `missing_bar` 判定。对已进入的候选，覆盖范围内 $[t+1,t+k+h-1]$ 中任一应有 Bar 缺行或不完整也触发 `missing_bar`。原定入场和退出槽位始终由 $k,h$ 决定。持有窗口 $[t+k,t+k+h-1]$ 的异常 OHLC 触发 `invalid_price`。覆盖末端不足触发 `insufficient_history`，违反所选会话边界触发 `session_boundary`（默认 `same_session`）。每条候选按 `factor_missing`、`insufficient_history`、`session_boundary`、`missing_bar`、`invalid_price` 的顺序取首个命中的原因，剔除数只计一次。
- 连续期货的信号绑定信号时刻的具体合约。只有连续合约入口可显式启用 `cross_session`。跨换月窗口仍读取信号合约原始 Bar 的入场开盘价与退出收盘价。换月价差不计入盈亏，信号合约缺一根仍按缺口规则处理。连续图上的拼接价或复权价可构造因子，标签价格取自原始合约。日频收盘标签若用于期货，也须先按信号合约取得同一合约的两端原始收盘价。使用旧日频计算器时，按具体合约提供收盘序列，再由调用方按各信号的合约选取对应标签。

同一组手算价格在 $k=h=1$ 时给出两个结果。$t+1$ 开盘 100、收盘 105，$t+2$ 收盘 103.95。日频成交于两个交易日的收盘，$103.95/105-1=-0.01$。Bar 成交于 $t+1$ 同一根 Bar 的开盘和收盘，$100(105/100-1)=+5.0$。

### 统一标签入口

`backtest_and_analysis.evaluation.labels.label_forward_returns` 要求调用方显式传入成交约定、入场偏移 `entry_offset` 和持有期 `horizons`。`ExecutionConvention.CLOSE_TO_CLOSE` 对应日频收盘到收盘，`ExecutionConvention.OPEN_TO_CLOSE` 对应 Bar 开盘到收盘。每种约定定义成交价格字段、允许的最小入场偏移、退出 Bar 或交易日相对入场的网格偏移、收益单位和缺口规则。两种约定的 `horizons` 均接受正整数或由正整数组成的非空可迭代对象，包括一次性迭代器。

- 日频接收以日期和资产为键的收盘价序列，沿用显式日历、价格序列属性、默认交易日历的选择顺序。`DailyReturnLabels.returns` 是以 `(date, asset)` 为索引的 `1D/5D/…` 小数收益表。`DailyReturnLabels.endpoints(horizon)` 按需返回该持有期有效信号的 `entry_date`、`exit_date`、`entry_price` 和 `exit_price`。两个日期字段使用交易日键。
- Bar 入口接收 Bar 表与会话日历，可指定因子表、信号时点、视图、会话边界、分桶及连续合约源，返回 `BarReturnLabeler.label` 的标准长表。Bar 表包含实际成交时刻、价格、百分数收益和剔除原因。视图、网格和换月逻辑由 `BarReturnLabeler` 处理。
- `ForwardReturnsCalculator.calculate_forward_returns` 调用统一标签层的日频实现并返回 `DailyReturnLabels.returns`。计算器的 `periods` 仍要求可迭代对象，旧 `BarReturnLabeler` 的 `horizons` 仍要求整数或序列。缓存继续使用原来的收益表格式，查询成交端点走统一入口。

## 2. 成对有效样本与秩

在信号时点 $t$，$U_t$ 是当时已知的候选资产池，$x_{ti}$ 是可用因子值，$r_{ti,h}$ 是第 $h$ 个标签。每个持有期独立建立掩码。

$$
M_{ti,h}=\mathbf 1\{i\in U_t,\ x_{ti}\text{ 有限且可用},\
                      r_{ti,h}\text{ 有限且标签有效}\}.
$$

信号须属于当前切分。训练样本的真实退出时间须早于或等于下一切分的首个信号时刻。任一持有期的缺失只影响其自身掩码。截面按时点取出有效数组，时序按单品种沿时间取出有效数组，两者均在取出成对样本后分别排名，并列取平均秩。

$$
\operatorname{IC}(x,r)=
\operatorname{Corr}_{\rm Pearson}(\operatorname{rank}_{\rm avg}(x),
                                  \operatorname{rank}_{\rm avg}(r)).
$$

有效因子与收益各自必须有变异。IC 的最低成对样本数沿用各入口的默认口径。

| 入口 | 默认门槛 |
| --- | --- |
| 日频截面（`AlphalensRunner` 兼容口径） | 同一交易日至少 2 个有效资产。旧路径清洗后若有 2 对且因子与收益各自非恒定，保留该截面的 IC。 |
| Bar 截面（`BarCrossSectionalEvaluator`） | 同一信号时点至少 3 个有效资产（`min_cross_section_size=3`）。 |
| 单品种时序（`TimeSeriesEvaluator`） | 至少 3 个有效时点（`min_ic_samples=3`）。 |

输入不足或常数时按第 7 节给出状态。

### 训练与样本外切分

`split: {train_end, oos_start}` 要求 `train_end < oos_start`。训练取信号可用时间
不晚于 `train_end` 的槽位，样本外取不早于 `oos_start` 的槽位，中间的槽位不参与
评测。日频面板也可以用交易日作为两个边界，此时按交易日归属切分。两段各自在
应有网格上计算统计量，保留段内缺失槽位。

每个持有期以训练信号对应的实际成交退出时刻和首个样本外应有信号的
`signal_available_at` 比较。提供 `expected_grid` 时，首个应有信号时刻取
至少一个品种有应有槽位的首行，即使该行因子缺失。退出早于或等于该时刻时
保留有效收益，晚于该时刻时清除。训练和样本外在相等的端点共享这笔已知收盘价。清除计数
`split_purged_count[h]` 统计可用训练信号中本期计划退出越界的键，计划退出
时刻由标签日历给出，因此越界价格后来缺失时计数仍保持一致。每个持有期独立
清除，信号自身仍可参与分桶拟合。日频用退出交易日的实际收盘时间，Bar
用退出 Bar 的实际结束时间，均包括日历规定的提前收市。

### 多周期特征发布时间

低周期信号只可使用同时满足 `high_tf_bar_end <= signal_available_at`
和特征自身发布时间不晚于当前信号的高周期 Bar。恰好收盘时已发布的特征
可以使用，延迟发布的特征在到达发布时间后可用。已发布的 Bar 中选择收盘
时间最新的一根，较旧 Bar 的延迟到达不会覆盖更新的已知值。时间比较统一到
纳秒精度，保留低周期信号的原始时间索引。

## 3. 截面评估

一个截面是同一信号时点的跨资产样本。在每个时点独立计算 $I_t=\operatorname{IC}(x_t,r_{t,h})$。有效 IC 时点集合为 $V$，$n=|V|$。时点等权，截面内样本数单独报告。

$$
\bar I=\frac1n\sum_{t\in V} I_t,\qquad
s_I=\sqrt{\frac{\sum_{t\in V}(I_t-\bar I)^2}{n-1}},\qquad
\mathrm{ICIR}=\frac{\bar I}{s_I}.
$$

中位 IC 取 $\{I_t:t\in V\}$ 的中位数，正 IC 比例取 $\#\{t\in V:I_t>0\}/n$。$n=1$ 可报告均值、中位数与正值比例。标准差和 ICIR 需要 $n\ge2$，ICIR 还要求 $s_I>0$。

### 分桶收益与多空价差

截面分桶默认采用 `per_cross_section`。每个 $t$ 只用 $U_t$ 内当时可用的有限因子值，以 `pd.qcut(..., duplicates='drop')` 的等分位数规则形成右闭区间，含最小端点。相同因子值同桶，重复边界合并，桶按因子值从低到高自 1 编号，并报告实际桶数。标签缺失或持有期变化不触发重切桶。常数因子或无法形成至少两个桶的截面不给出分桶统计。

令 $S_{t,h}=\{i:M_{ti,h}=1\}$，$S_{q,t,h}$ 为其中位于桶 $q$ 的资产，$n_{q,t,h}=|S_{q,t,h}|$。截面基准为当前持有期所有成对有效资产的等权均值。

$$
\bar r_{t,h}=\frac{\sum_{i\in S_{t,h}}r_{ti,h}}{|S_{t,h}|},\qquad
B^{\rm raw}_{q,t,h}=\frac{\sum_{i\in S_{q,t,h}}r_{ti,h}}{n_{q,t,h}},\qquad
B^{\rm excess}_{q,t,h}=B^{\rm raw}_{q,t,h}-\bar r_{t,h}.
$$

同日所有有效资产收益加同一个常数时，原始桶收益平移该常数，截面超额桶收益保持原值。分桶结果须声明 `raw` 或 `cross_section_excess` 口径。旧日频主路径调用 `Alphalens.mean_return_by_quantile(by_date=True)`，沿用默认 `demeaned=True`，在旧清洗样本上先减当日截面均值。手工回退对当日桶内原始收益直接取均值。两条旧路径的差异已登记于第 8 节。 [Alphalens 实现](https://github.com/quantopian/alphalens/blob/master/alphalens/performance.py)

令 $V_q=\{t:n_{q,t,h}>0\}$。对每个桶按时间等权取 $\bar B_q=|V_q|^{-1}\sum_{t\in V_q}B_{q,t,h}$，并报告 $|V_q|$。例如两时点同桶资产数分别为 2 和 10，桶均收益为 0% 和 6%，时间等权结果为 3%。

多空价差按指定的高桶 $q_H$ 与低桶 $q_L$ 计算。默认使用请求的最高桶与最低桶。在二者同一时点均有有效收益时计算 $D_t=B_{q_H,t,h}-B_{q_L,t,h}$，按配对时点等权取 $\bar D$ 并报告配对时点数 $m$。描述性标准误为 $s_D/\sqrt m$，其中 $s_D$ 是配对价差的样本标准差（`ddof=1`）。单桶跨时点标准误同样用桶均值序列的样本标准差除以有效时点数的平方根。至少需要两个时点才能给出相应标准误。

### IC 均值的 HAC 置信区间

统一入口默认使用 `cs_hac_adaptive_v1`。它在完整时间网格上做 AR(1) 预白化，
以间隔幂处理跨缺口转移，依据加权创新选取 Bartlett 滞后。滞后下界为各持有期的
`h - 1`。去均值后的二次型经矩修正，区间与双侧 p 值共用 Student t 分布和有效自由度。
`HACInterval` 报告版本、实际滞后、预白化系数、有效自由度、临界值和缺口模式。
显式整数窗口使用以下固定 Bartlett HAC。

时间轴是预先冻结的应有信号网格（交易日或按日历定义的 Bar 槽位）。跨市场截面取预先绑定的各市场网格的并集。计划休市不占位，网格内无有效 IC 的槽位仍占位。设网格大小为 $N$，$m_t=\mathbf 1\{t\in V\}$，构造中心化得分

$$
z_t=\begin{cases}I_t-\bar I & m_t=1,\\ 0 & m_t=0.\end{cases}
$$

这里的零是缺失观测对协方差乘积的零贡献。IC 序列中的该值仍为缺失。给定分析预先指定的 Bartlett 滞后 $L$，按原网格索引（从 1 开始） 计算

$$
\widehat{\operatorname{Var}}(\bar I)=
\frac{1}{n^2}
\left[
\sum_{t=1}^{N}z_t^2+
2\sum_{\ell=1}^{L}
 \left(1-\frac{\ell}{L+1}\right)\sum_{t=\ell+1}^{N} z_t z_{t-\ell}
\right].
$$

滞后 $\ell$ 的内和只由相隔 $\ell$ 个网格位置的有效配对贡献。逐滞后记录有效配对数，禁止先 `dropna` 再计算邻接关系。$n<2$、$L\ge N$ 或方差非有限、非正时，区间按第 7 节标为缺失。其余情况用正态近似构造 $1-\alpha$ 区间 $\bar I\pm\Phi^{-1}(1-\alpha/2)\sqrt{\widehat{\operatorname{Var}}(\bar I)}$。缺失时该区间针对观测 IC 的均值，依赖性与观测机制仍需满足推断条件。 [Datta 与 Du，缺失观测下的 HAC](https://www.federalreserve.gov/pubs/ifdp/2012/1060/ifdp1060.htm)

## 4. 单品种时序评估

在固定品种、频率、持有期和切分内，样本是沿应有时间网格的因子—收益对。每个有效时点权重相同。点估计为在全部有效时点上一次计算的 Spearman IC。

有训练/OOS 切分时，时序分桶采用 `fitted_on_train`。用训练期可用且有限的因子值计算 $j/Q$（$j=0,\ldots,Q$）经验分位点，按排序后的位置 $(n-1)j/Q$ 线性插值，去掉重复边界。至少须得到两个区间。报告实际桶数，冻结内部分界，并将应用时两外端延伸至 $-\infty$ 与 $+\infty$。内部分界上的值进入左侧桶（右闭约定）。样本外超出训练值域的值进入端点桶，空桶保留原编号及零计数。应用时不重新拟合或编号。每桶在当前切分内用有有效标签的时点计算收益等权均值等统计，标签缺失不改变桶号。

方向 `d` 和可选标准化随分位拟合结果冻结。方向为调用方预先确定的
`+1` 或 `-1`，默认 `+1`。若用数据选择方向，选择过程须局限于训练样本。
标准化按品种使用与训练分位相同的因子样本，可选 `zscore`（均值、总体标准差）
或 `median_mad`（中位数、未缩放的绝对偏差中位数）。常数样本以该常数
为精确中心，零尺度以 1 代替。
标准化是正尺度仿射变换，IC 与分桶继续在原量纲上计算，以保留原有的秩、
并列值与精确分界。方向准确率使用标准化后的符号，直接比较因子值与冻结中心。
启用标准化且品种无可用训练因子时，该品种无法拟合分桶，方向信号弃权。

训练和样本外结果各自附带同一个 `fit_identity` 内容。身份字段包含方案与
版本、请求桶数、方向、标准化方法，以及每个品种的有限训练边界、中心和尺度。
`sha256` 由这些字段按键排序、紧凑分隔的 UTF-8 JSON 计算，哈希字段本身
不参与计算。实际应用边界由训练内部分界和延伸端点确定。截面方案逐时点分桶，
`fit_identity` 为 `None`。

### IC 的块 bootstrap 置信区间

统一入口默认使用 `ts_boot_adaptive_v2`。它用标准化秩乘积的依赖结构选择块长，
以当前持有期的 `h` 为下界。圆形块复制保留缺口并重新排名。原样本在保留缺口的
网格上用经自由度校正的平顶窗估计 Fisher-z 标准误，平顶谱底未过护栏时回退到
经自由度校正的 Bartlett 估计。复制样本用独立完整块的贡献及残块权重估计标准误，Fisher-z 尺度的
学生化枢轴经反演后给出 Spearman 区间。默认请求 999 次复制，至少 900 次有效。
`BootstrapInterval` 报告版本、抽样与区间方法、实际块长、有效块数和复制计数。
校准实验的实现与参数见 [tools/benchmarks/adaptive_inference_calibration.py](../../tools/benchmarks/adaptive_inference_calibration.py)。
显式整数块长使用以下移动块百分位区间。

在该品种当前切分的应有网格上做移动块 bootstrap。设网格有 $N$ 个槽位，原始 IC 可估计且 $h\le b<N$ 时，取长度 $b$ 的连续块。从 $N-b+1$ 个可用起点均匀有放回抽取 $\lceil N/b\rceil$ 个块，连接后截取前 $N$ 个槽位。因子、收益和有效掩码共同移动，缺失槽位占据原块位置，块不跨切分边界，也不循环拼接原序列首尾。

每次重采样在拼接后的全样本上重新取成对有效子集、计算两套平均秩，并重算一个完整的 Spearman IC。无有效统计量的复制记为无效并计数。预先记录块长、随机种子、重复次数、最少有效复制数（至少为 2）及置信水平。达到最少有效复制数后，以有效复制 IC 的 $\alpha/2$ 与 $1-\alpha/2$ 经验分位点（线性插值）作为区间端点，否则区间缺失。点估计仍来自原始样本。原始 IC 缺失时，其区间沿用同一缺失原因。

非重叠诊断按应有信号 Bar 网格测试全部 $h$ 个起始偏移。每组先按网格相位选样，再应用该持有期有效掩码，逐组报告样本数和 IC。每组用实际入场与退出时间校验半开持仓区间互不相交。

## 5. 方向准确率

因子先应用预先冻结的方向 $d\in\{-1,+1\}$，默认 $+1$。信号 $s=\operatorname{sgn}(d(x-c))$，未标准化时 $c=0$，启用训练标准化时 $c$ 为冻结中心。$s=+1$ 为多，$s=-1$ 为空，$s=0$ 为弃权。命中率与上涨基准率使用同一分母。成对有效且非弃权的样本集合记为 $A$，零收益纳入分母，既不命中也不计上涨。

$$
N_{\rm dir}=|A|,\qquad
H=\sum_{a\in A}\mathbf 1\{s_a r_a>0\},\qquad
U=\sum_{a\in A}\mathbf 1\{r_a>0\}.
$$

$$
\mathrm{accuracy}=\frac{H}{N_{\rm dir}},\qquad
\mathrm{up\_baseline}=\frac{U}{N_{\rm dir}},\qquad
\mathrm{lift}=\mathrm{accuracy}-\mathrm{up\_baseline}.
$$

提升按命中率减上涨基准率计，以百分点表示时乘 100。时序在单品种有效样本上直接用上述公式。截面先逐时点求命中率与上涨基准率，再对分母为正的时点等权平均，提升用二者的汇总差。汇总同时报告逐时点计数求和得到的命中数、分母及上涨数。按桶报告时先限定同一桶，再用相同规则。例如有效收益有 80% 上涨且每条均看多，命中率为 80%，提升为 0 个百分点。

## 7. 不可估计状态

不可估计的指标返回缺失值（表格 `NaN`，JSON `null`），并带有原因码及可用计数。计数为零是有效的计数结果。只让该指标缺失，它依赖的独立统计量仍可报告。

| 情形 | 原因码 |
| --- | --- |
| 截面成对有效资产数低于阈值 | `insufficient_cross_section` |
| 时序成对有效时点数低于阈值 | `insufficient_samples` |
| 样本数达标但因子恒定 / 收益恒定 | `constant_factor` / `constant_return`，同时恒定时取前者 |
| 截面汇总没有有效 IC | `no_valid_cross_sections` |
| 仅一个有效截面的 ICIR 和样本标准差 | `insufficient_valid_cross_sections`（有效截面不足） |
| 有效 IC 序列的样本标准差为零，ICIR 缺失 | `zero_ic_std` |
| 未形成两个分位区间 | `unable_to_form_quantiles` |
| 桶无有效观测 / 多空没有同一时点配对 | `empty_bucket` / `no_paired_bucket_returns` |
| 描述性收益标准误只有一个时点 | `insufficient_time_points` |
| HAC 无法估计 | `insufficient_valid_cross_sections`（少于两个有效 IC）、`insufficient_hac_grid`（$L\ge N$）或 `degenerate_hac_variance`（估计方差非有限或非正），按此顺序 |
| 网格无法提供至少两个块起点（$b\ge N$） / 有效复制不足 | `insufficient_bootstrap_grid` / `insufficient_bootstrap_replicates` |
| 方向准确率分母为零 | `no_directional_samples` |

## 8. 兼容行为与有意差异

| 项目 | 旧路径行为 | 统一定义或处理 |
| --- | --- | --- |
| 仅一个有效 IC 时的日频 IR（有意差异） | `AlphalensRunner` 将唯一 IC 填入 IR | 统一结果的 ICIR 缺失，原因 `insufficient_valid_cross_sections`。旧格式适配器的兼容行为单独验证。 |
| 日频 NumPy 无符号入场偏移（旧缺陷修复） | 旧版位移计算可使 `np.uint8(1)` 取负回绕为 255，使用错误的入场价或错误的有效信号键。 | 日频先验证偏移，再转为 Python 整数，使位移和成交端点使用同一个偏移。旧缓存键无法区分相同数值的偏移类型，新计算使用 `forward_returns.v4` 缓存键。 |
| 截面分桶收益口径 | 旧日频主路径默认减当日截面均值，手工回退用原始均值 | 第 3 节明确两种口径，结果声明所用口径。 |

## 17. 跨度回归原语（Spanning Regression）

[`evaluate_spanning_regression`](../../backtest_and_analysis/evaluation/spanning.py)（由
[`backtest_and_analysis.evaluation`](../../backtest_and_analysis/evaluation/__init__.py) 导出）提供轻量、零新增
Core 依赖的跨度回归增量 $\alpha$ 检验，直接支持 `pd.Series` / `pd.DataFrame`（按严格单调递增且唯一索引交集对齐）
或等长 `np.ndarray`（如 `CrossSectionHorizon.spread`），不改动 `EvaluationEngine` 签名或 `bar_evaluation.v2` /
DuckDB schema。

- **模型与推断口径**：对有效样本（过滤任一非有限行后记 `n_total` / `n_valid` / `n_dropped`）做列归一化 QR OLS 回归
  $y_t = \alpha + \mathbf{b}_t^\top \boldsymbol{\beta} + e_t$，并在正交 $\mathbf{Q}$ 空间计算
  Bartlett Newey–West (1987) 渐近三明治协方差（`use_correction=False`）与 Student-$t$ 检验
  （$\mathrm{df} = n_{\text{valid}} - (k + 1)$）。`hac_lag="auto"` 使用聚合归一化得分上的 Newey–West (1994)
  自动带宽（`bandwidth_method="nw94"`，pilot `floor(4 * (n / 100)^(2/9))`）；非负整数 `hac_lag` 使用固定滞后
  （`bandwidth_method="fixed"`）。
- **返回结构 `SpanningRegressionResult`（冻结 dataclass，含 `to_dict()`）**：包含截距检验（`alpha`、
  `annualized_alpha`、`alpha_se`、`alpha_t_stat`、`alpha_p_value`、`alpha_ci_lower`、`alpha_ci_upper`）、
  基准暴露（`betas`、`beta_se`、`beta_t_stats`、`beta_p_values`）、拟合与信息比（`r_squared`、`adj_r_squared`、
  `residual_std`、`appraisal_ratio`、`annualized_appraisal_ratio`、`target_sharpe`、单基准 `benchmark_sharpe`）
  及元信息（`hac_lag`、`bandwidth_method`、`n_total`、`n_valid`、`n_dropped`、`alpha_level`、`reason`、
  `calibration_status`）。提供正数 `annualization` 时，`annualized_alpha = alpha * annualization`，
  `annualized_appraisal_ratio`、`target_sharpe` 与单基准 `benchmark_sharpe` 同步乘以 $\sqrt{\text{annualization}}$。
- **校准声明**：`calibration_status` 固定为 `"uncalibrated"`（未声称合成覆盖率校准）。
- **Fail-Closed 退化 `reason`**：遇异常输入时不编造 0，返回 `reason` 且全部估计量为 `np.nan`：
  `non_monotonic_index`（非单调或重复索引）、`insufficient_sample`（`n_valid <= k + 1`）、
  `collinear_or_constant_benchmark`（基准含常数列或秩亏）、`insufficient_hac_lag_sample`（固定 `hac_lag >= n_valid`）、
  `constant_target`（目标收益恒定或全零）与 `degenerate_hac_variance`（零残差或非正/非有限 HAC 方差）。

组合外部学术示例（不进入核心引擎与存储 schema）：横截面 Fama–MacBeth 示例见
[`examples/fama_macbeth_cross_section.py`](../../examples/fama_macbeth_cross_section.py)，基于可选 `[synthesis]`
依赖 `scikit-learn` 的二分类概率校准与负偏态陷阱示例见
[`examples/directional_classification_metrics.py`](../../examples/directional_classification_metrics.py)。

## 18. 描述性组合指标（只展示、不进门禁）

[`backtest_and_analysis/evaluation/portfolio_metrics.py`](../../backtest_and_analysis/evaluation/portfolio_metrics.py)
计算 8 项描述性组合指标，用于看板展示信号组合特征。**所有指标均为毛值（不扣交易成本）、不参与任何晋升门禁、校准验证或 `TrialLedger` 多重检验**；在 A 股多数标的无法做空的前提下，多空类指标仅描述信号质量，不等于可实现收益。

- **收益单位归一化与 1 期前瞻收益**：输入 `return_unit == "percent"` 时先除以 `100.0` 转为小数收益再计算；固定读取步长为 `1` 的 horizon（`1` / `"1D"` / `"1d"`），缺失时返回 `status="horizon_1_not_present"` 与空标量。
- **多空权重构造（截面路径，日频 & 分钟 Bar）**：仅依赖信号时点合格池 `eligible[t]`（`isfinite(factor) & signal_valid`，严禁依赖未来收益是否有限以保 `I1`）。对 `direction * factor` 在 `eligible[t]` 内截面去均值并缩放至 $\sum_i |w_{t,i}| = 1$（`book = 1.0`，多空各 `0.5`，`capital_base = book / 2 = 0.5`；样本不足 2 或常数行记 `0`）。逐期成交额 `bar_turnover[0] = NaN`、$t\ge 1$ 为 $\sum_i |w_{t,i}-w_{t-1,i}|$（出池/停牌归零及重入均计成交）。计算单期收益 `bar_pnl[t]` 时：当期全部非零权重标的均具备有效有限 1 期前瞻收益（`paired[t]`）时直接取精确内积 $\sum_i w_{t,i} r_{t,i}$；若仅部分非零权重标的缺失前瞻收益，`w[t]` / 换手 / 多空只数保持不变（严守 `I1`），`bar_pnl[t]` 在 `paired[t]` 内按多/空腿各自重归一化（$L = \sum_{w_{t,i}>0,\,i\in \text{paired}} w_{t,i}$、$S = \sum_{w_{t,i}<0,\,i\in \text{paired}} (-w_{t,i})$，当 $L > 0$ 且 $S > 0$ 时取 $0.5 \sum_{\text{pos}} w_{t,i} r_{t,i} / L + 0.5 \sum_{\text{neg}} w_{t,i} r_{t,i} / S$，保持精确 `+0.5 / -0.5` 资金中性且不翻转存续标的符号）；若任一腿在 `paired[t]` 中为空（$L = 0$ 或 $S = 0$）则 fail-closed 保留 `bar_pnl[t] = NaN`；当期无非零权重且存在 `paired[t]` 时记 `0.0`。
- **时序路径（逐资产计算再汇总）**：复用引擎既有方向信号（含 `direction` 与仅训练集拟合的 `quantile_fit` 标准化）取仓位 $p_{t,j} \in \{-1, 0, +1\}$（`book = 1.0`，`capital_base = 1.0`）。逐资产独立按各自声明式 `SessionCalendar` 归属日计算 6 项标量指标与分年度拆解；多资产汇总 `multi_instrument_summary` 对各标量与各自然年指标取有限资产等权均值，`n_days` 与年度 `n_days` 取各资产有效 PnL 归属日并集基数；`long_count[t]` / `short_count[t]` 在共同时钟按期求和（`n_periods > 5000` 压缩为 `daily_mean` 时，若多日历在重叠 UTC 时点归属日冲突或合并非单调，仅汇总只数序列按 UTC 日期分桶，不改写各资产日历）。
- **日聚合与自然年口径（`I2` 一致）**：按调用方传入的声明式 `session_dates`（`YYYY-MM-DD`，来自 `SessionCalendar` / `_SlotEvaluationGrid` / `BarReturnLabeler`）将日内 Bar PnL 与成交额求和为日 PnL 与日成交额，无有效 PnL 日不生成幽灵日；自然年取 `int(session_date[:4])`，每年累计 PnL 从 `0.0` 起算回撤。
- **8 项指标定义**：
  1. `Sharpe`：$\mathrm{mean}(\text{daily\_pnl}) / \mathrm{std}_{ddof=1}(\text{daily\_pnl}) \times \sqrt{252}$（需 `n_days >= 2` 且非恒定）。
  2. `Returns`：$\mathrm{mean}(\text{daily\_pnl}) \times 252 / \text{capital\_base}$。
  3. `Drawdown`：$\max_t (\max_{0 \le s \le t} \text{cum}_s - \text{cum}_t) / \text{capital\_base}$（$\text{cum}_0 = 0$，非负小数）。
  4. `Turnover`：$\mathrm{mean}(\text{daily\_turnover}) / \text{book}$。
  5. `Margin (bps)`：$\sum \text{daily\_pnl} / \sum \text{daily\_turnover} \times 10\,000$（总成交额需为正）。
  6. `Fitness`（参考值）：$\text{Sharpe} \times \sqrt{|\text{Returns}| / \max(\text{Turnover}, 0.125)}$。
  7. `Yearly`：按自然年分别计算 `(n_days, sharpe, returns, turnover, drawdown)`。
  8. `Long / Short Count`：逐期多空持仓只数的 `mean` / `median` / `min` 摘要及序列（超过 `5000` 期时序列按 `session_dates` 压缩为 `daily_mean` 粒度）。
