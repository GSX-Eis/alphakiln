# 快速上手指南（简体中文）

[English](GETTING_STARTED_EN.md) · 简体中文

一页精简指南，带你完成 **AlphaKiln** 安装、接入自己的 CSV 或 DuckDB 数据、编写自定义 `FactorBase` 因子、运行防前视因果门禁，以及解读评测输出。

## 1. 环境与极速安装（使用 `uv` 约 4 秒）

- **支持 Python 版本**：macOS、Linux 或 Windows 上的 **3.11–3.13**（可选 `[qlib]` extra 限 `<3.13`）。
- 从本地克隆仓库安装到独立虚拟环境（`--seed` 确保需要使用 `python3 -m pip` 时环境中带有 `pip`）：

```bash
git clone https://github.com/GSX-Eis/alphakiln.git
cd alphakiln

uv venv --python 3.12 --seed
source .venv/bin/activate
uv pip install '.[markets,synthesis,viz]'
```

标准 `pip` 同样可用：`python3 -m venv .venv && source .venv/bin/activate && python3 -m pip install '.[markets,synthesis,viz]'`。如需 VectorBT 策略回测请追加 `[backtest]`，如需 stdio MCP 服务请追加 `[mcp]`。

## 2. 接入自己的数据（CSV 或 DuckDB）

### 方式 A：快速日频 CSV（`single-factor-analysis`）

准备一份包含**至少 2 个标的**（`stock_code`）的 CSV，必含列为 `date`（`YYYY-MM-DD`，无时区）、`stock_code`、`close`（有限正数 `> 0`），以及可选的 `factor`（缺省为 `1.0`）。

你还需要一份**覆盖 CSV 中全部日期的交易日历 JSON**（含 `calendar_id`、`start_date`、`end_date` 和 `sessions` 列表——格式见 [demo_calendar.json](../config/demo_calendar.json)；注意 `demo_calendar.json` 本身仅覆盖合成日期 `2020-01-02`..`2020-09-09`）。`my_config.json` 中的相对路径按**配置文件所在目录**解析，因此建议将 `my_config.json`、`my_prices.csv`、`my_factor.py` 与 `my_calendar.json` 放在同一目录：

```json
{
  "input_csv": "my_prices.csv",
  "factor_file": "my_factor.py",
  "factor_class": "MyMomentum",
  "calendar_file": "my_calendar.json",
  "periods": [1, 5, 10],
  "execution_lag": 1,
  "n_quantiles": 5
}
```

在可写工作目录执行预检与正式运行：

```bash
alphakiln single-factor-analysis --config my_work/my_config.json --dry-run
alphakiln single-factor-analysis --config my_work/my_config.json > result.json
```

### 方式 B：持久化 DuckDB 或自定义市场

- **将日频 / 5 分钟 CSV 导入 DuckDB**：
  ```bash
  python3 -m data_pipeline.loaders.price_data_to_duckdb \
    --data-dir ./data/import/price_data --db-path ./data/market.duckdb
  ```
- **在 Python 中直接读取你的 DuckDB**（传入 `data_bindings={}` 以免环境变量 `QUANT_DATA_BINDINGS` 覆盖你的路径）：
  ```python
  from utils.duckdb_adapter import get_data_adapter

  adapter = get_data_adapter(duckdb_path="data/market.duckdb", data_bindings={})
  try:
      prices = adapter.fetch_price_data(["000001.XSHE"], "2026-01-05", "2026-01-09", ["close"])
  finally:
      adapter.close()
  ```
- **美股、加密货币或任意自定义日历**：声明版本化 `slot.yaml` + `market-db init` + `import-bars`（参见 [DATA_IMPORT.zh-CN.md](DATA_IMPORT.zh-CN.md)、[MARKET_DATABASE_GUIDE.md](MARKET_DATABASE_GUIDE.md) 与 [CUSTOM_MARKET_AND_DEPLOY_GUIDE.md](CUSTOM_MARKET_AND_DEPLOY_GUIDE.md)）。
- **公开学术数据集**：通过 [PUBLIC_MARKET_DATABASES.md](PUBLIC_MARKET_DATABASES.md) 与 [French 快速上手 Notebook](../examples/french_quickstart.ipynb) 构建 Kenneth French 49 行业组合数据库。

## 3. 编写自定义 `FactorBase` 因子

继承 `utils.factor_base.FactorBase` 并实现 `_get_raw_data_for_factor` 与 `calculate_factor`（参见 [momentum.py](../examples/momentum.py)、[FACTOR_INTERFACE.zh-CN.md](FACTOR_INTERFACE.zh-CN.md) 与 [FACTOR_TEMPLATE.zh-CN.md](FACTOR_TEMPLATE.zh-CN.md)）：

```python
import pandas as pd
from utils.factor_base import FactorBase


class MyMomentum(FactorBase):
    CAUSAL_VECTORIZED = True

    def _get_cache_inputs(self):
        return {"lookback": 10}

    def _get_raw_data_for_factor(self) -> pd.DataFrame:
        return self._fetch_raw_data(["close"], table_name="price_data_daily")

    def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
        time_col = "date" if "date" in data else "timestamp_utc"
        inst_col = "code" if "code" in data else "instrument_id"
        prices = data.pivot(index=time_col, columns=inst_col, values="close").sort_index()
        return prices.pct_change(periods=10, fill_method=None)
```

> **长历史数据库加速提示（如 Kenneth French）：** 在长历史库上运行自写因子时，先调用 `verify_factor_causality(factor, on_failure="reject", apply_to_factor=True)` 开启 `vectorized` 模式并限定日期窗口（如 `2022-01-03..2026-09-30`），避免退回 1963 年起 15,918 天的全量 `pit_replay`（可将数分钟耗时降至约十几秒）。

## 4. 运行因果门禁与解读评测输出

`alphakiln single-factor-analysis` 会自动运行 `verify_factor_causality(..., on_failure="reject")`。`time-series-analysis` **仅在传入 `factor_file` 时**自动运行因果门禁（预计算的 `factors_csv` 或已落库的 `factor_values` 无法仅凭评测证明无前瞻）。

如需针对 `MarketDB` 在 Python 或 Harness CLI 中独立调用因果门禁（请先按 [PUBLIC_MARKET_DATABASES.md](PUBLIC_MARKET_DATABASES.md) 建库，在命令前缀绑定 `QUANT_DATA_BINDINGS`，并传入提取器生成的冻结 slot JSON）：

```python
from tools.agent_harness.causal_gate import verify_factor_causality

gate = verify_factor_causality(factor, on_failure="reject", apply_to_factor=True)
assert gate.ok  # gate.resolved_mode == "vectorized"
```

```bash
python3 -m data_pipeline.extractors.public_markets.french \
  --work-dir work/french --db work/french/market.duckdb

QUANT_DATA_BINDINGS='{"market_dbs":{"kf_us_portfolios_v1":"work/french/market.duckdb"}}' \
  python3 -m tools.agent_harness.cli verify-factor-causality \
    --factor my_work/my_factor.py --factor-class MyMomentum \
    --slot "$PWD/work/french/slots/kf_us_portfolios_v1_1d.json" \
    --market-db kf_us_portfolios_v1 --start-date 2022-01-03 --end-date 2026-09-30 \
    --frequency 1d --analysis-mode cross_sectional
```

> 提示：请在仓库根目录运行并传入绝对 `--slot` 路径（`"$PWD/..."`），因为 `verify-factor-causality` 会相对 `--factor` 所在目录（`my_work/`）解析相对 `--slot` 路径。

### 解读核心输出字段

| 字段 | 含义 |
| --- | --- |
| `ok` | 布尔成功标志（`true` / `false`） |
| `exit_code` | 整数状态码：`0` 成功，`1` 执行或依赖错误，`2` 输入或前置条件错误，`4` 质量或因果门禁拒收 |
| `causal_gate.status` / `resolved_mode` | `"passed"`（`"vectorized"`）与 `"failed_rejected"`（存在前瞻或截断违约） |
| `ic_mean` / `mean_spearman_ic` | 在 `single-factor-analysis` 中，`ic_mean` 为按预测期映射（如 `{"1": ..., "5": ...}`）；在 `time-series-analysis` 中，`mean_spearman_ic` / `ic.mean` 按标的（时序）或预测期（截面）报告 |
| `ic_observations` / `sample_count` | 每个预测期的有效观测数（`ic_observations`）或每个预测期/标的的样本数（`sample_count`） |
| `calibration_status` | `"calibrated_pass"`、`"calibrated_fail"` 或 `"uncalibrated"`（参见 [EVAL_POLICY.zh-CN.md](EVAL_POLICY.zh-CN.md)）；非空原始 `p_value` **并不**等价于 `"calibrated_pass"` |
| `adaptive_hac` / `trial_ledger` | 截面运行报告 Adaptive HAC `t_stat` 与原始 `p_value` 及 Holm 校正；单标的时间序列 Bootstrap 按设计返回区间且 `p_value: null`（[AI_WORKFLOW_SHOWCASE.zh-CN.md](AI_WORKFLOW_SHOWCASE.zh-CN.md)） |
| `output_dir` | 包含 `summary.json`、`ic.csv` 与 `factor_values.csv` 的输出目录 |

延伸阅读：[README.zh-CN.md](../README.zh-CN.md) · [LOCAL_WORKFLOW.zh-CN.md](LOCAL_WORKFLOW.zh-CN.md) · [EVALUATION_ENGINE.md](EVALUATION_ENGINE.md)
