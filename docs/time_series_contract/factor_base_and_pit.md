# FactorBase 双模式接入、PIT 复权与时序扩展契约

[English](factor_base_and_pit.en.md) · 简体中文

> 所属主契约：[时序研究契约总览](../TIME_SERIES_CONTRACT.md) · 同系列专题：[Bar 数据与前瞻标签](bar_data_and_storage.md) · [连续期货与方案 B 因子值](futures_and_factor_values.md) · [按 Bar 评估 CLI 与结果入库](evaluation_cli_and_results_db.md)

## FactorBase 双模式接入（阶段 5.2）

阶段 6.3 的写法分流只由 `FactorFrequencyRoute.resolve` 决定，解析唯一来自
`Frequency.parse`；`data_frequency` 始终保留调用方原值。构造不触发价格读取。

| 写法类别 | 示例 | 构造 / 云端 | 本地读取 |
| --- | --- | --- | --- |
| canonical 分钟 | `1min/5min/15min/30min/60min` | 必须显式 `analysis_mode`；不加载本地配置 | BarSource，UTC Bar + Session 网格 |
| canonical Session | `1d` | 必须显式 `analysis_mode` | BarSource 的 Session panel，保留阶段 5 的 daily/PIT 计算输出 |
| legacy | `daily/1m/5m/15m/30m/60m/1h` | 不因频率校验报错；云端原写法不变 | BarSource 目录解析，保留旧 panel 的列、SQL、时区、PIT 和缓存 |
| legacy 显式模式特例 | `5m` + `analysis_mode` | 新 Bar 接口 | 与 canonical `5min` 的网格路径相同 |
| invalid | `5M/None/空串/2min` | 构造保留原值，不提前拒绝 | 读取时报包含 `frequency` 的 `ValueError` |

`1h` 属于 legacy，`30min` 属于 canonical；模式不能从标的数推断。
`DataAccessConfig.price(frequency)` 对外仍只接受配置中的旧键，未扩大别名范围。
FactorBase 的价格读取通过 `BarSource.read_panel`（兼容 panel）或 `BarSource.read`
（分钟网格）进入统一来源边界；没有读取时聚合或较细频率回退。
`read_panel` 委托原 adapter 的 SQL/Parquet/缓存查询，并且每次读取检查已登记的质量。
阶段 5 的 `market_bars` 快照可独立于新表编辑；FactorBase 显式选择
`legacy_snapshot=True` 时按标的检查目标 canonical 频率是否确有快照行，且目录项不能为
`derived`。仅命中的标的读取快照；派生表、未写快照的标的和只有旧别名行的情况
仍按目录直取规范分频率表。混合来源合并时保留各标的原始覆盖和日历属性。
普通 BarSource 调用不会启用此兼容选择，也不会绕过期货缺少分桶策略的错误。

非 Parquet panel 读取会核验配置物理表实际存在，并查询库内目录；配置中的旧表名
不遮蔽新导入的同频率表。Parquet 数据集仍按配置与原 adapter 的源策略读取。
panel 读取先校验日期和字段；目录 Bar 投影沿用 borrowed panel 的键字段剔除与去重
规则。空池返回日期类型明确的空 panel，无连接则给出包含 frequency 的连接错误。
分钟金额归一化使用 Frequency
的种类/分钟数映射到原 PIT helper 支持的频率，保留显式 paused/零金额语义；
`utils/pit.py` 与冻结云端输入不变。

日频与 Bar 缓存的源码身份在 `utils/factor_core/cache.py` 中基于 `factor_base.py`、
`factor_core/*.py` 与显式声明清单 `READER_SOURCE_DEPENDENCIES` 的当前字节直接计算 SHA-256
摘要（编辑任一依赖文件均立即触发缓存失效）；原数据、参数、配置、PIT、
日历指纹与子类源码仍参与原 v3 键。未重写既有缓存文件或历史哈希。
聚宽构建使用 `targets/jq_cloud/_runtime/` 中冻结的两份云端源码。
本地重构不会自动改变云端部署产物。

`_bars_per_day` 通过 XSHG 完整参考 Session（2026-01-05）的 `BarSchedule` 和
`Lookback(sessions=1)` 得到 240/48/16/8/4。旧 `requirements.daily.min_days` 与
`requirements.5m.min_bars` 经 `Lookback` 校验，再按同一参考 Session 换算为日数。
这是旧股票配置的完整交易日单位，不用于估计国内期货或提前收市日。

CSV 评估版本固定从代码根目录取 `git -C <root> rev-parse HEAD`，只接受根目录自身的
Git 元数据（含 worktree `.git` 文件），不向父目录搜仓库。无 Git 时依次使用
`QUANTATION_CODE_VERSION`、已安装分发包 `alphakiln` 的版本、`unknown`。
结果 `result_identity.code_version_source` 记录 `git/env/package/unknown`；Git 已跟踪文件
有差异时版本附 `-dirty`。该字段作为来源说明，不改变已有 ResultIdentity 哈希字段。

`FactorBase` 新增 `analysis_mode, session_view, output_frequency, label_config,
data_version, source_revision, session_calendar` 参数。旧 `daily`、未声明模式的
`5m` 调用保留原日频因子路径；`1d` 是旧日频数据入口的别名，新接口要求显式模式。
`1min`、`5min` 等正整数分钟频率必须声明 `time_series` 或 `cross_sectional`，
显式声明模式的 `5m` 接入分钟路径并读取 `5min`。模式绝不根据标的数量推断。
`session_view` 默认为 `ETH`；分钟输出频率须匹配输入，或以 `daily`/`1d`
要求 Session 日频截面输出；不隐式重采样成另一分钟频率。

分钟子类实现 `calculate_factor(data)`，使用 `_fetch_market_bars()` 提供的完整应有
网格；此路径自动读取 `market_bars`，不调用旧 `_get_raw_data_for_factor`。
网格包含 UTC `timestamp_utc`、`instrument_id`、交易日字符串 `session_id`、OHLCV
和 `observed`。`start_date/end_date` 指含端点的 **Session 日期**，不是 UTC 自然日。
日历可显式绑定单个 `SessionCalendar` 或标的字典，否则按元数据构造。
`data_version` 非空时校验读取的每条 Bar 版本，混用版本直接报错。
分钟接入保留源价格，不套用旧日频 PIT 调整；股票应由冻结来源明确复权语义，
期货仍仅支持 `price_adjustment='none'` 的单一到期合约。

```python
class MinuteMean(FactorBase):
    def calculate_factor(self, data):
        values = self.session_rolling(data, 'close', 5)
        return data[['timestamp_utc', 'instrument_id']].assign(factor_value=values)

    def _get_cache_inputs(self):
        return {'window': 5}

factor = MinuteMean(connection, 'minute_mean', '2026-09-01', '2026-09-02',
                    stock_pool=['600000.XSHG'], data_frequency='1min',
                    analysis_mode='time_series', session_view='ETH',
                    label_config={'horizons': [1, 5, 15, 60]}, data_version='v1')
long = factor.get_bar_factor_frame()
from backtest_and_analysis.time_series import evaluate_bar_factor

result = evaluate_bar_factor(factor, n_quantiles=5)
```

> **破坏性变化提示**：为消除底层 `utils` 对上层 `backtest_and_analysis` 的反向隐式导入依赖，`FactorBase.evaluate_bar_factor(...)` 不再自动加载默认评测器（未显式传入 `evaluator` 回调时会直接抛出 `RuntimeError`）。外部脚本与研究代码请统一使用公开模块入口 `from backtest_and_analysis.time_series import evaluate_bar_factor` 并调用 `evaluate_bar_factor(factor, ...)`。

`session_rolling(data, column, window, min_periods=None, within_session=True,
warmup_sessions=0, warmup_bars=0, aggregation='mean')` 在桥接模块中也可直接导入。
`min_periods=None` 等于完整窗口。必须传完整网格，不传压缩后的观测 Bar。
网格来自 `expected_bar_opens`，缺 Bar、整段缺失会话、缺失收盘槽位都保留 NaN；
不 ffill、不插值。日内滚动按 `(instrument_id, session_id)` 隔离，跨自然日夜盘
仍在同一组；午休/维护休市没有应有 Bar，因此不占缺失槽位。
`within_session=False` 允许跨 Session 滚动，但仍按应有槽位计算，完整窗口有缺口
即输出 NaN。预热按每个标的从所请求范围首个 Session 开始计数：前
`warmup_sessions` 个交易时段、前 `warmup_bars` 个应有槽位均置 NaN，二者取并集。
需要评估起点前预热时，应把请求范围前移足够交易时段，再显式裁剪正式评估区间；
框架不自动猜测历史长度，也不按自然日或实际观测行数计数。

| 模式 | 接口与输出 | 评估接入 |
|---|---|---|
| A 分钟时序 | `get_bar_factor_frame()` → `(timestamp_utc, instrument_id, factor_value)` | `BarReturnLabeler` + `TimeSeriesEvaluator` |
| B 分钟截面 | 同一长表，显式 `cross_sectional` | `BarReturnLabeler` + `BarCrossSectionalEvaluator` |
| C Session 日频截面 | `output_frequency='1d'` 后 `get_factor_values()` → `DatetimeIndex(name='date') × stock_code` | `AlphalensRunner.run(daily_factor, factor.get_session_daily_pricing())` |

分钟 `get_factor_values()` 返回 UTC 宽表（索引名 `date` 保留旧缓存约定），
`bar_factor_frame(wide)` 无损转成长表，NaN 不丢失。长表输出通过
`validate_factor_frame`，重复键、非 UTC、无穷值报错。缺省输出覆盖整个网格，
缺行情槽位因子固定为 NaN。
`get_bar_factor_frame()` 也将当前源 Bar 不完整的派生值置为 NaN，供 Python 和
三列 CSV 回放共用。标签候选仍仅为观测 Bar。
`evaluate_bar_factor` 从同一次读取快照生成因子、标签和评估；`label_config`
直接传给标签器（`horizons, entry_offset_bars, boundary_policy`），视图来自
`session_view`。若走 Harness CLI，写出 `market_bars` 和长表 CSV，使用既有
`time-series-analysis --config ...`；产物目录仍由 Harness 绑定。

日频聚合默认取每个 Session 的最后应有槽位，不用 `groupby.last` 跳过 NaN。
`session_daily_frame(..., aggregation=...)` 可显式选择日内均值等聚合。
`get_session_daily_pricing()` 从同一网格取 Session 收盘，返回
`MultiIndex(asset, date)` 的 Series 并绑定共享 `TradingCalendar`；不同日历的
资产拒绝混成一个日频横截面，应分别评估。日频标签/IC/分层规则全部沿用现有
`AlphalensRunner` 和 `ForwardReturnsCalculator`。

缓存继续使用显式 `_get_cache_inputs()`，未声明完整依赖则禁用缓存。身份绑定
模式、原始输入/输出频率字符串、视图、全部资产和品种元数据摘要、数据版本、
源 revision、逐标的 calendar hash / RTH 参考日历、标签参数、因子自身参数与额外
输入、原始网格内容及实现源码。旧因子缺少新增属性时按 None 处理；不能跨视图、
频率、模式、版本或标签定义复用。同样的底层数据仅切换 ETH/RTH 也必须重算。

## 从方案 B 到部署输出

因子值的 `timestamp_utc` 和 `session_id` 由 Slot 的 `BarSchedule`
共同确定。日频键为 Session 收盘，日内键为 Bar 开盘。日内信号最早在
Bar 可用时刻进入决策，成交端点按 Slot 执行视图和 `ExecutionProfile` 解析。
原生期货的合约绑定以有效 Session 的换月决定为准。

合成按 Slot、周期和 `factor_identity_hash` 读取方案 B v2 因子值。
`StrategyBundle` 绑定 Slot 配置、日历、数据指纹、执行参数、因子身份、
模型、回测收益及执行结果。导出前由 `verify_strategy_bundle` 校验
所有引用和 SHA-256，再由目标检查兼容性。

`signal_export` 输入调仓决策的 UTC 时间戳、对应 `session_id`、
`instrument_id` 和 `target_weight`。多空权限来自 bundle，订单差额
按显式当前持仓或目标定义的回放状态计算。`jq_cloud` 按冻结的聚宽
适配器和候选运行时重放因子值及目标仓位。两类输出都在
`deploy_manifest.json` 绑定 bundle 哈希和每个产物的 SHA-256。

## 后续挖掘、合成与训练扩展边界

以下为后续实现必须遵守的接口规范，本阶段不启动挖掘、训练或 OOS 研究。

1. **因子挖掘（Symbolic / DSO Mining）**：消费唯一键为
   `(timestamp_utc, instrument_id)` 的完整网格、`session_id`、逐标的日历和
   `observed` 掩码；算子输出标准因子长表。`shift`、rolling、滞后算子必须明确
   是否允许跨 Session，并按应有网格操作，禁止在观测行上盲目 shift。
   适应度明确指定模式：时序逐标的报告 full / non-overlapping IC，优先使用冻结
   非重叠口径；截面按每个 timestamp 计算跨标的 IC、ICIR 与分层覆盖。
   训练内选择方向、算子参数和适应度阈值，保留全部试验与缺失原因计数。
2. **因子合成（Factor Synthesis）**：分钟表采用
   `(timestamp_utc, instrument_id, factor_name)`，日频采用
   `(date, instrument_id, factor_name)`；先校验模式、Session、视图、频率、版本和
   标签身份一致，再按键对齐。缺失保留并报告，不用 inner join 隐藏缺口。
   截面去极值/标准化仅在同一 timestamp（或 Session 日期）跨标的进行；
   时序仅按单标的已知历史窗口 trailing 估计，不得使用全样本均值/方差/分位点。
   权重和变换参数只能在训练集拟合，验证与测试复用冻结参数。
3. **模型训练（Model Training）**：输入特征键、可知时间与 `LabelRecord` 的
   `signal_timestamp, signal_available_at, entry_timestamp, exit_timestamp,
   horizon_bars, status` 同时保留。excluded 记录不进入监督目标。特征必须在
   `signal_available_at` 已知；绝不能只按 `signal_timestamp` 切训练/验证/测试。

**Purging（重叠清除）**：把样本信息区间视为
`[signal_available_at, exit_timestamp)`。验证/测试保护区间从首个应有信号
的可用时刻开始，结束于该折最大实际退出时间。清除信息区间与保护区间相交
的训练标签。对于验证段之前的训练样本，逐持有期保留
`train.exit_timestamp <= val_first_signal_available_at` 的有效标签。
若交叉验证允许验证段之后的训练样本，也须检查它们与上述保护区间的相交。
使用 UTC 实际退出时间，跨午休或维护时段时按交易日历取退出 Bar 的结束时刻。

**Embargo（隔离带）**：验证/测试最后信号之后，先等待该折最大实际
`exit_timestamp`，再施加不少于配置 `embargo_bars` 的应有 Bar 隔离，或明确配置
的 `embargo_timedelta`。之后才允许样本重新进入后续训练；边界检查使用
`signal_available_at`。Bar 隔离按各资产所选视图的 `SessionCalendar` 推进，不计
午休/维护/周末为应有 Bar；多资产共享模型采取覆盖所有资产退出和隔离截止的
保守共同截止。先 Purge 再 Embargo，两者不互相替代。每折保存边界、标签配置、
日历/数据身份、剔除样本键与原因，审查测试集在调参期间保持隔离。

分钟 DuckDB 接口和本地评估不打包到聚宽云端单文件策略；构建器沿用本地读取隔离规则，
将这些方法替换为明确报错，既有日频与旧 `5m` 聚宽适配路径保持原行为。

## A 股真 PIT 复权契约

在 A 股 `pit_enabled=True` 路径上，真 PIT 复权计算契约以**目标决策日 $T$ 的复权因子 $f_T$ 为锚点**，保证对所有因子（含非尺度不变 `I7` 因子）与聚宽云端 `get_price(..., end_date=T, fq='pre')` 语义逐点一致且零前视、零下载日基准依赖：

1. **目标日锚定公式与 `PriceScale.BACKWARD_PIT`**：
   - 对每个目标决策日 $T$，仅传入 $\tau \le T$ 的因果历史切片并标记 `attrs["pit_as_of"] = T` 与 `PriceScale.BACKWARD_PIT`（`price_adjusted=True`、`price_adjustment_mode="pit_factor_end"`）：
     $$P^{(T)}_\tau = P^{\text{raw}}_\tau \cdot \frac{f_\tau}{f_T}, \qquad V^{(T)}_\tau = V^{\text{raw}}_\tau \cdot \frac{f_T}{f_\tau}, \qquad \text{money}^{(T)}_\tau = \text{money}^{\text{raw}}_\tau$$
   - 目标日当日严格满足 $P^{(T)}_T = P^{\text{raw}}_T$、$V^{(T)}_T = V^{\text{raw}}_T$；仅提取目标日 $T$ 截面因子值拼装最终输出。
   - 因因子比值 $f_\tau / f_T$ 抵消任意全局正基准常数 $c_i > 0$，计算结果与 DuckDB `factor` 列的下载日基准（`fq='pre'` vs `fq='post'`）无关。
2. **回看窗口与停牌锚点边界**：
   - `pit_window=None` 时必须传入完整因果前缀（$\tau \le T$），不得按短默认窗口静默截断长回看或递归因子；显式传入正整数 `pit_window` 时仅保留最新 `pit_window` 个交易日 $\le T$（非正整数或布尔值 fail-closed 报错）。
   - 个股在目标日 $T$ 停牌或无当日行情行时，严格按该股在 $\le T$ 最后一条可观测记录 $\tau_{\max}(T) \le T$ 的 $f_{\tau_{\max}(T)}$ 锚定，严禁读取 $> T$ 的未来除权因子；可观测行缺失或非正 `factor` 维持 fail-closed。
   - 保留 `pit_enabled=False` 原始未复权行为不变（含显式 `price_adjustment='none'` 豁免）。
3. **价格尺度隔离与跨模块分界**：
   - `ExecutionView` 与 `tradability_mask`（涨跌停、停牌、`close` 阈值过滤）继续强制 `PriceScale.RAW`；已复权帧再次传入复权函数保持幂等，尺度属性冲突 fail-closed 抛出 `PriceScaleError`。
   - `factor_synthesis/core/factor_data_loader.py` 的 `apply_pit_adjustment_factor_end` / `apply_pit_adjustment_factor_end_df` 仅用于前向收益率比值（$P_{t+k}/P_t - 1$ 对 per-stock 常数 $c_i$ 与区间末端 $f_{\text{end}}$ 不变）与回测收益路径，严禁用于非 `I7` 因子计算。
   - `factor_mining/symbolic/data_loader.py` 的批量训练面板显式声明并校验 `PriceScale.FORWARD_FACTOR`（拒绝静默传入 `backward_pit` 或非法 `pit_adjustment.mode`），并通过 `verify_symbolic_pit_scale_invariance` 护栏检测非 `I7` 表达式在 per-stock $c_i > 0$ 扰动及逐日 `apply_pit_adjustment` 参考下的数值漂移。

## 时序标准化滞后上限与确认日历契约（`max_staleness`）

在 `time_series_zscore` 与 `time_series_rank` 时序预处理全链路（`utils/strategy_kernel.py`、`factor_synthesis/pipeline/preprocessing.py`、`factor_synthesis/core/factor_ops.py`、`factor_synthesis/orchestration/rolling_runner.py`、`factor_synthesis/vectorbt_adapter/equity_runner/target_weights.py`）中，滞后上限 `max_staleness` 遵循以下统一契约：

1. **默认值与配置别名**：
   - 默认值 `DEFAULT_TS_MAX_STALENESS = 30`（交易日），仅允许严格早于目标观测时点 $t$ 且与 $t$ 间隔 $\le \text{max\_staleness}$ 个交易日的单列有效观测进入滚动窗口；有效历史数不足 `min_periods` 时输出 `NaN`。
   - 参数解析按等价别名集合 `_ts_max_staleness` / `ts_max_staleness` / `max_staleness` 统一解析；多别名同时出现且取值冲突、合成外层配置与 `preprocess` / `preprocessing` 块配置冲突、或传入 `bool`/浮点/非正整数/`max_staleness < min_periods` 时一律 fail-closed 抛 `ValueError`。
   - 合成配置中的 `"preprocess"` 与 `"preprocessing"` 别名在训练窗口解析（`_resolve_data_window`）、weighted_sum 回溯补数（`_backfill_weighted_sum_ts`）及各合成方法间保持完全一致。
2. **显式关闭约定**：
   - 默认不得关闭 `max_staleness`（缺省或 `None` 均取 `30`）；仅当配置显式传入字符串 `"none"` 或 `"unbounded"`（大小写无关）时，才关闭滞后交易日上限，回退到按单列有效观测条数滚动。
3. **完整确认日历覆盖与 fail-closed 护栏**：
   - `utils/strategy_kernel.py` 在将观测日期 `ref_s` union 到参考轴前，先提取未 union 的外部确认日历覆盖边界 `[td_min, td_max]`；仅当 `confirmed=True`、日历非空且滚动窗口两端观测日期满足 `td_min <= d_arr[start]` 且 `d_arr[i] <= td_max` 时，该窗口的交易日间隔才视为已由权威日历确认。
   - 若日历为空或任一观测端落在 `[td_min, td_max]` 之外，即使调用方传入了残缺 `trading_dates` 或 `_confirmed_dates=True`，该窗口仍强制走未确认间隔上界护栏：当工作日/自然日间隔上界超过 `staleness_limit` 时 fail-closed 抛 `ValueError`（若数学上界 `<= staleness_limit` 则不误伤）。
   - `preprocess_synthesis_features` 主动核验 `history`（仅取 `<= frame.max()` 观测）与 `frame` 的 `_ts_trading_dates` 和 UTC `_ts_session_map` 是否覆盖完整 `[min(hist_le_frame, frame), frame.max]` 区间，未覆盖时通过 `_resolve_ts_calendar_spec` 扩展并将完整日历与会话映射回写 `frame.attrs`；`apply_feature_preprocessing` 优先选用覆盖完整范围的单一日历来源，严禁拼接两段可能存在断层的残缺日历。
