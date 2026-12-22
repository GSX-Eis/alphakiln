<div align="center">

# AlphaKiln

**给量化研究者和 AI Agent 用的本地策略研发框架——从发现信号、严格体检、组合合成到模拟回测，一套流程跑到底。**

**100% 本地离线运行 · 零数据上传、零遥测 · 每一条结论都可追溯、可复现** *（仅在你主动下载 `[markets]` 公开数据时联网）*

[English](README.md) · 简体中文

[![CI](https://img.shields.io/github/actions/workflow/status/GSX-Eis/alphakiln/ci.yml?branch=main&label=CI)](https://github.com/GSX-Eis/alphakiln/actions/workflows/ci.yml?query=branch%3Amain)
[![PyPI](https://img.shields.io/pypi/v/alphakiln?color=blue)](https://pypi.org/project/alphakiln/)
![Python 3.11–3.13](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue)
[![Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

</div>

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/architecture-zh-dark.svg">
    <img src="docs/assets/architecture-zh-light.svg" width="100%" alt="AlphaKiln 架构图，从 AI Agent 经 CLI 契约和量化核心到本地证据与只读看板">
  </picture>
</div>

## 先筛掉靠运气的回测，再谈真钱

回测做得漂亮很容易——把历史数据反复试错几百次，总能碰出一条“发大财”的曲线。AlphaKiln 做的事很直接：在投入真金白银前，拦截偷看未来的漏洞并校正多次试错，只让通过前视检查和多重检验校正的候选进入下一步。

<div align="center">
  <img src="docs/assets/screening-proof-zh.png" width="100%" alt="AlphaKiln Gate 事前拦截对比（2022–2026，起始 $10k）：结构校验策略（$16.0k，OOS +67.1%）与跌破本金的未校准候选（$9.7k 与 $7.2k）">
</div>

> 基于币安公开历史数据的回测演示，不构成投资建议。

### 四步把好策略关

1. **自动找候选信号**：不用纯靠拍脑袋手调公式，自动探索候选信号并输出干净独立的因子代码（`FactorBase` 模块）。
2. **防作弊、防靠运气**：自动拦截“偷看未来数据”的漏洞，把登记进 `TrialLedger` 的试验次数记在账上，避免拿撞大运当真本事。
3. **把好信号合成策略**：去掉彼此重复的信号，把过关的因子稳健组合，打包成可追溯的冻结策略包（`StrategyBundle`）。
4. **同一套口径做回测**：研究和回测共用同一套时间线与交易规则，避免“研究赚翻、一跑回测全变样”。

### 为什么选择 AlphaKiln

- **不拿漂亮回测糊弄你**：内置 **Causal Gate**、**Purged OOS**、**Adaptive HAC**、**Moving-Block Bootstrap v2**、**TrialLedger (Holm / BH)** 与 `calibration_status` 门禁；登记的每次试错都计入成本，经不住多重检验或未完成校准的候选直接标记为不显著或未校准。
- **研究口径和执行口径一致**：用统一的 `ExecutionScheduler` 执行时钟与本地 DuckDB 契约打通日频截面与分钟 Bar 全链路，信号生成、成交、手续费与日历从头到尾只有一套标准。
- **生来就能交给 AI 跑，且每一步有账可查**：每条命令提供严格 JSON 输出、`--dry-run` 预检计划、确定性退出码与本地 stdio MCP 服务，AI 迭代再快也不会把口径跑乱。

<details>
<summary>给专业研究员看：底层统计检验、引擎明细与入口索引</summary>

- **1. 因子挖掘（`[mining]`：`torch`、`deap`）**：**PyTorch DSO**（策略搜索 + 结构先验）+ **DEAP GP**（遗传规划融合）+ **QuantaAlpha** 提案门禁 → 自动编译为独立可审计的 `FactorBase` 模块。入口：`symbolic-factor-mining` · [run_symbolic_factor_mining.py](run_symbolic_factor_mining.py)
- **2. 因子评测与抗过拟合（`Core`）**：日频截面 & 分钟 Bar 统一评测（**Rank IC / ICIR**、分层多空、方向命中率），**Causal Gate**（未来函数拦截）+ **Purged OOS** + **Adaptive HAC** + **Moving-Block Bootstrap v2** + **TrialLedger (Holm / BH)** + `calibration_status`。入口：`single-factor-analysis` / `time-series-analysis` · [评测政策](docs/EVAL_POLICY.zh-CN.md) · [评测引擎](docs/EVALUATION_ENGINE.md)
- **3. 因子合成（`[synthesis]`）**：**Weighted Sum · LASSO · ElasticNet · LightGBM**（扩展支持 Ridge / PCA / Dynamic Blend / Size-Conditional），滚动净化切分 + 近似 DSR / 相关性约束预筛 → 固化为 SHA-256 `StrategyBundle`。入口：`factor-synthesis` · [合成指南](docs/SYNTHESIS.zh-CN.md)
- **4. 本地回测（`[backtest]`）**：**VectorBT + DuckDB** 本地回测引擎，与评测/合成共用 `ExecutionScheduler` 执行时钟，支持股票截面组合与单账户期货合约执行（Session 换月、保证金上限、整手取整），可导出跨市场 `signal_export` / `jq_cloud` 并离线对齐核验。入口：`export-strategy` / `verify-target-alignment` · [自定义市场与部署指南](docs/CUSTOM_MARKET_AND_DEPLOY_GUIDE.md) · [聚宽运行工具链](docs/JOINQUANT.zh-CN.md)

</details>

### 与主流开源生态的互补定位

AlphaKiln 旨在与现有开源量化工具**互补协作**而非替代——在外围统一补齐共享执行时钟、因果与带校准门控的评测引擎，以及面向 AI Agent 的确定性 CLI/MCP 执行面。

| 生态工具 | 集成方式 | 协作分工 |
| --- | --- | --- |
| [VectorBT](https://github.com/polakowo/vectorbt) | **底层复用（`[backtest]`）** | 驱动本地组合回测，统一绑定 `ExecutionScheduler` 时钟与 DuckDB 契约 |
| [Alphalens](https://github.com/quantopian/alphalens) | **心智对齐并扩展** | 保留日频截面因子分析心智，补齐防前视、Bootstrap 与多重检验门禁 |
| [Qlib](https://github.com/microsoft/qlib) | **适配器互通（`[qlib]`）** | 将 Qlib 模型与数据集接入我们的因果门禁及带校准门控的评测管线 |
| [RD-Agent](https://github.com/microsoft/RD-Agent) | **上游编排 + 执行面** | RD-Agent 负责假设演化编排，AlphaKiln 提供确定性 JSON CLI 与 MCP 校验 |
| [TradingAgents](https://github.com/TauricResearch/TradingAgents) | **信号维度互补** | 将多 Agent 文本/基本面信号与本地 PIT 数值因子流水线配合使用 |

## 因子包下载

当前因子包共包含 **100 个因子**，对所有人免费开放，包含因子代码与定义，不含因子值数据。

**[下载最新版因子包](https://github.com/GSX-Eis/alphakiln/releases/latest)**

如果它对你有帮助，欢迎点右上角 ⭐ Star 收藏本项目。有新版时会发布在 Releases，点 Watch → Custom → Releases 可以收到通知。

## 60 秒快速开始

> **运行环境与平台**：**Python 3.11–3.13**（`[qlib]` 因上游 `pyqlib` wheel 限制仍限 Python `<3.13`）。Linux CI 覆盖 Python 3.11–3.13，macOS 本地可用；Windows 端已具备跨平台文件锁（`utils/file_lock.py`）与原生 Windows CI 覆盖，重型可选扩展推荐在 **WSL2** 或 Linux 下运行。接入自有 CSV/DuckDB 数据与自定义因子请参阅[中文入门指南](docs/GETTING_STARTED.zh-CN.md)。

在独立虚拟环境中通过 PyPI 安装，推荐使用 `uv`（约 4 秒完成安装）：

```bash
uv venv --python 3.12 --seed && source .venv/bin/activate
uv pip install 'alphakiln[synthesis,backtest,viz]'
```

使用 `pip` 或从源码开发安装：

```bash
# pip 安装
python3 -m venv .venv && source .venv/bin/activate
python3 -m pip install 'alphakiln[synthesis,backtest,viz]'

# 源码开发安装
git clone https://github.com/GSX-Eis/alphakiln.git && cd alphakiln
uv pip install '.[synthesis,backtest,viz]'
```

<details>
<summary>按需扩展依赖速查（Optional extras）</summary>

核心包保持精简，按需安装对应扩展即可（`python3 -m pip install 'alphakiln[<extra>]'`，源码开发可使用 `'.[<extra>]'`）：

| Extra | 启用能力 | 安装命令 |
| --- | --- | --- |
| `Core` | 日频与分钟 Bar 评测、因果门禁、`import-demo`、`mining-demo`、`read-bar-evaluations`、DuckDB 存储 | `python3 -m pip install 'alphakiln'` |
| `[mining]` | PyTorch DSO 策略搜索与 DEAP GP 符号挖掘（`symbolic-factor-mining`） | `python3 -m pip install 'alphakiln[mining]'` |
| `[synthesis]` | LASSO / ElasticNet / LightGBM / PCA / 动态混合与 `factor-synthesis-demo` | `python3 -m pip install 'alphakiln[synthesis]'` |
| `[backtest]` | VectorBT 本地组合回测引擎与 `backtest-demo` | `python3 -m pip install 'alphakiln[backtest]'` |
| `[markets]` | 公开基准数据抓取器（Kenneth French、Binance Vision、AKShare） | `python3 -m pip install 'alphakiln[markets]'` |
| `[viz,mcp]` | FastAPI + uvicorn 只读研究看板（`dashboard`，`tools/dashboard/`）与 Stdio MCP 服务（`alphakiln-mcp`） | `python3 -m pip install 'alphakiln[viz,mcp]'` |
| `[legacy-viz]` | 旧版 Streamlit Bar 评测页面（`utils/bar_evaluation_app.py`） | `python3 -m pip install 'alphakiln[legacy-viz]'` |
| `[qlib]` | Qlib 适配器（`pyqlib`、`filelock`） | `python3 -m pip install 'alphakiln[qlib]'` |
| `[acceleration]` | Numba 内核加速 | `python3 -m pip install 'alphakiln[acceleration]'` |
| `[dev]` | 测试套件（`pytest`、`pytest-xdist`、`alphalens-reloaded`） | `python3 -m pip install 'alphakiln[dev]'` |
| `[all]` | 全量可选扩展（取决于平台 Torch/Qlib wheel 可用性） | `python3 -m pip install 'alphakiln[all]'` |

</details>

在可写目录运行覆盖 5 大研发阶段（数据导入、因子挖掘、因子评测、因子合成、本地回测）的独立合成演示。各命令基于独立合成夹具运行（仅 `read-bar-evaluations` 与 `dashboard` 复用 `bar-demo` 产出的 DuckDB）；`backtest-demo` 首次冷启动编译 VectorBT/Numba 缓存约 20–25 秒，热缓存核心执行 `< 1` 秒：

```bash
alphakiln import-demo > import.json
alphakiln mining-demo > mining.json
alphakiln daily-demo > daily.json
alphakiln bar-demo > bar.json
alphakiln factor-synthesis-demo --method weighted_sum > synthesis.json
alphakiln backtest-demo > backtest.json
db="$(python3 -c 'import json; print(json.load(open("bar.json"))["metrics"]["results_db"]["path"])')"
alphakiln read-bar-evaluations --results-db "$db" > bar-read.json
alphakiln dashboard --results-db "$db" --dry-run
# 去掉 --dry-run 即可在 http://127.0.0.1:8501 打开只读看板
```

<details>
<summary>查看合成 Bar 演示的 1-Bar 周期诊断输出示例</summary>

```json
{
  "ok": true,
  "exit_code": 0,
  "metrics": {
    "diagnostics_report": {
      "schema": "time_series_diagnostics.v1",
      "horizons": [
        {
          "horizon_bars": 1,
          "ic": {"sample_count": 239, "spearman_ic": 0.5012956647093985, "reason": null},
          "bootstrap": {
            "block_length": 27,
            "n_boot": 999,
            "valid_replicates": 999,
            "lower": 0.46960199268106917,
            "upper": 0.5448401913479641,
            "reason": null
          },
          "interval_usability": {"descriptive_stats_usable": true}
        }
      ]
    }
  },
  "next_actions": ["Pass metrics.results_db.path to read-bar-evaluations --results-db."]
}
```

</details>

[AI 研究战报](docs/AI_WORKFLOW_SHOWCASE.zh-CN.md) 展示多个候选如何经历预检、校准与试验门禁、合成、示例回测及 DuckDB 回查。

## AlphaKiln 看板

![AlphaKiln 因子空间界面，右侧快速概览抽屉已展开](docs/assets/dashboard-factor-space-zh.png)

*因子空间与右侧快速概览抽屉。合成示例数据。*

因子空间汇总所选因子池的评测结果。顶部卡片按校准结果统计数量，点击 Rank IC 分布直方图中的柱体可将表格筛选到对应区间。表格每行展示 Rank IC、ICIR、置信区间、可解释显著性时的多重检验推断调整 p 值、OOS 留存、覆盖率与校准状态；当同一页同时包含 Holm 与 BH 结果时，列标题保持通用名称，单元格提示标注具体方法。点击“展开筛选面板”可打开已保存视图，以及 `analysis_mode`、`calibration_status` 与频率分面筛选。

单击任意行可展开右侧快速概览抽屉，查看推断指标与多周期 IC 衰减：截面结果在有数据时列出 Train 与 OOS 行，时序结果列出当前切分下的逐资产 IC。其余标签页分别展示样本剔除原因、TrialLedger 摘要、组合指标与来源校验状态。双击行可打开完整因子详情页。复核标记（入选、观察、存疑、归档）仅保存在本机浏览器，不写入 TrialLedger。

看板为只读模式，需安装 `[viz]` 扩展。使用 `alphakiln dashboard --results-db "$db"` 即可打开任意评测 DuckDB（合成演示流程见 [60 秒快速开始](#60-秒快速开始)）。

## AI Agent 与 CLI 接口

### Agent Skill 与 Claude Code 插件

将完整的 [Factor Research Skill](skills/factor-research/SKILL.md) 目录连同参考文件复制到客户端的 skills 目录。使用 Claude Code 时，可在源码根目录执行 `claude --plugin-dir .` 加载[插件清单](.claude-plugin/plugin.json)，再调用 `/alphakiln:factor-research`。项目约定见 [AGENTS.md](AGENTS.md) 和 [CLAUDE.md](CLAUDE.md)。

### Stdio MCP 服务

确保 MCP 客户端的 PATH 可找到 `uvx`。将以下配置加入 Claude Desktop、Cursor、Claude Code 或 Windsurf 的 `mcpServers`，即可直接从 PyPI 启动（源码开发仅将包名 `alphakiln` 替换为 `/path/to/alphakiln` 并保留 `[mcp,synthesis,backtest]`）：

```json
{
  "mcpServers": {
    "alphakiln": {
      "command": "uvx",
      "args": ["--python", "3.12", "--from", "alphakiln[mcp,synthesis,backtest]", "alphakiln-mcp"]
    }
  }
}
```

服务在本机运行，提供 **17 个 stdio MCP 工具**（`destructiveHint: false`，输入使用绝对路径）。参见 [CLI 与 MCP 映射](skills/factor-research/references/cli_contract.md)。

### 双层 CLI（`alphakiln` 与完整 Harness）

所有命令均输出严格 JSON 并支持 `--dry-run` 预检：

- **公开 Agent CLI（`alphakiln`）**：11 个高频命令——闭环演示（`import-demo`、`mining-demo`、`daily-demo`、`bar-demo`、`factor-synthesis-demo`、`backtest-demo`）、本地数据评测（`single-factor-analysis`、`time-series-analysis`）、DuckDB 回查（`read-bar-evaluations`）、远程 Colab 任务管理（`remote` `status` / `collect` / `cancel`）与看板（`dashboard`），支持 `--compact` 单行 JSON。详见 [CLI 与 MCP 映射](skills/factor-research/references/cli_contract.md)。
- **完整研究后端（`python3 -m tools.agent_harness.cli`）**：28 个子命令，面向外部编排器与多市场管线，同时提供三个独立主脚本（[run_analysis_main.py](run_analysis_main.py)、[run_factor_synthesis.py](run_factor_synthesis.py)、[run_symbolic_factor_mining.py](run_symbolic_factor_mining.py)）。详见[公开范围](docs/PUBLIC_SCOPE.zh-CN.md)。

<details>
<summary>展开查看完整 Harness 后端 28 个子命令、导出核验命令与远程禁用开关</summary>

| 分组 | 子命令 |
| --- | --- |
| **市场库与行情治理** | `market-db`（`init` / `adopt` / `show` / `migrate-profile`）、`import-bars`、`build-bars`、`audit-bars`、`build-roll-schedule` |
| **因子值存储** | `write-factor-values`、`read-factor-values`、`verify-factor-values` |
| **评测、因果门禁与回查** | `single-factor-analysis`、`time-series-analysis`、`verify-factor-causality`、`compare-factor-revisions`、`gate-evaluate`、`trial-ledger-adjust`、`read-bar-evaluations` |
| **符号挖掘与筛选** | `symbolic-factor-mining`、`quanta-alpha-realize`、`parent-factor-screen` |
| **合成与部署对齐** | `factor-synthesis`、`export-strategy`、`verify-target-alignment`、`alignment-run` |
| **远程 Colab 执行** | `remote`（`status` / `collect` / `cancel`）、`remote-snapshot`、`remote-job`、`remote-bundle` |
| **监控与运维** | `monitor-refresh`、`outputs-gc` |

远程入口软件层禁用开关：设置 `ALPHAKILN_DISABLE_REMOTE=1` 或在 `alphakiln.toml` / `ALPHAKILN_CONFIG` 中配置 `[remote] disabled = true`，可在不触达 `remote_dir` 的前提下直接拒绝 `--executor colab`、`remote*` 子命令及 MCP 远程参数/工具（返回 `remote_execution_disabled`）。

```bash
# 从 StrategyBundle 导出并核验跨市场目标仓位与交易指令
python3 -m tools.agent_harness.cli export-strategy --target signal_export \
  --bundle-dir "$BUNDLE_DIR" --output-dir work/signal-candidate
python3 -m tools.agent_harness.cli verify-target-alignment --target signal_export \
  --bundle-dir "$BUNDLE_DIR" --artifact-dir work/signal-candidate
```

</details>

<details>
<summary>复制研究提示词（Research Prompt）</summary>

```text
使用 Factor Research Skill，在新建的可写目录运行 AI 研究战报。
先锁定假设、候选、切分和筛选规则，只使用合成数据。逐项预检，
分开记录 stdout 和 stderr，并报告 IC、样本量、缺失原因、校准状态
和完整试验家族。仅将符合合成回测条件的候选纳入组合。核对 DuckDB
和看板启动计划，列出未通过的候选、产物路径和能否声称统计显著。
```

</details>

## 多市场数据与公开基准

### 声明式多市场接入（`slot.yaml`）

无需编写 Python 适配器，通过版本化的 `slot.yaml` 即可接入本地 [CSV、Parquet 或 DuckDB](docs/DATA_IMPORT.zh-CN.md) 行情，同时也内置主流市场原生适配器：

| 市场类型 | 支持范围 | 接入方式 | 参考 |
| --- | --- | --- | --- |
| **A 股（日频 / 分钟）** | XSHG / XSHE，含 PIT 复权与微观结构规则 | 原生 `jq_ashare_local` 或 CSV / DuckDB | [本地流程](docs/LOCAL_WORKFLOW.zh-CN.md) · [股票池接口](docs/STOCK_POOLS.md) |
| **美股 / 全球指数** | XNYS / XNAS，支持 PMC 核验日历与夏令时 | 声明式 `slot.yaml` + MarketDB Profile | [市场库指南](docs/MARKET_DATABASE_GUIDE.md) · [配置参考](docs/CONFIG.zh-CN.md) |
| **国内外期货** | CME / SHFE / INE / DCE / CZCE / CFFEX / GFEX（ETH/RTH 与 Session 换月） | 原生 `cn_futures` / `global_futures` 或声明式 `slot.yaml` | [NQ 1min ETH/RTH 示例](examples/nq_intraday_futures/README.md) · [交易日历](docs/TRADING_CALENDAR.md) |
| **Crypto 24/7 及自定义市场** | 任意时区、24/7 会话及资金费率等辅助特征 | 零代码声明式 `slot.yaml` | [Crypto 示例](examples/declarative_crypto/README.md) · [自定义市场与部署指南](docs/CUSTOM_MARKET_AND_DEPLOY_GUIDE.md) |

<details>
<summary>源码开箱示例：NQ 1min 期货 ETH/RTH 评测与全套多会话报告</summary>

在克隆后的源码根目录运行以下单合约 `1min` 期货样例（`NQZ26` 搭配 `CMEGlobex_Equity` `ETH` / `RTH` 双视图；仅传 `--output-dir` 会自动将旁路元数据隔离至输出目录旁，保持仓库根干净），详见 [NQ 1min ETH/RTH 示例](examples/nq_intraday_futures/README.md)：

```bash
alphakiln time-series-analysis --config examples/nq_intraday_futures/eval_eth.json --output-dir /tmp/nq-eth-eval
alphakiln time-series-analysis --config examples/nq_intraday_futures/eval_rth.json --output-dir /tmp/nq-rth-eval

# 一次性产出全套多会话端到端报告（Train/OOS、多周期 PIT 5m/15m -> 1m 对齐、Bootstrap、Holm 与 DuckDB 回读）：
python3 examples/nq_intraday_futures/run_full_report_example.py --output-dir /tmp/nq-full-report
```

</details>

### 公开基准端到端验证（`[markets]`，无需 AI 助手）

安装 `alphakiln[markets]` 即可直接抓取、SHA-256 冻结并重建三套带版本化 Profile（强制单库隔离）的公开基准 DuckDB：

- **Kenneth R. French**：49 行业组合 + FF3 日频序列（1963 年起）
- **Binance Vision**：10 个 USDT 现货交易对 `1min` 及派生 `1d` Bar
- **AKShare**：A 股宽基指数与申万一级行业日频指数

直接运行 CLI 即可跑通 49 行业 12–1 个月动量因子全流程（约 4 分钟；也可运行 [Notebook](examples/french_quickstart.ipynb)）：

```bash
python3 -m pip install 'alphakiln[markets,synthesis]'
python3 -m data_pipeline.extractors.public_markets.french \
  --work-dir work/french --db work/french/market.duckdb
python3 -m examples.french_industry_momentum \
  --work-dir work/french --plot-out work/french/evaluation-result.png
```

![Kenneth French 49 US Industry Portfolios 12-1 Month Momentum Evaluation](docs/assets/evaluation-result.png)

> 依据[评测政策](docs/EVAL_POLICY.zh-CN.md)，`causal_gate.ok` 仅证明无前视泄漏；由于 49 行业截面不在预注册校准网格内，门禁保守输出 `calibration_status: "uncalibrated"` 并抑制 `significant: true`（非 p 值计算错误），左侧净值图仅为无交易成本的描述性分层。

<details>
<summary>展开查看 49 行业动量真实运行 JSON 诊断输出（1d / 5d / 20d）</summary>

```json
{
  "ok": true,
  "dataset": "kf_us_portfolios_v1",
  "evaluation_scope": "exploratory_diagnostic_uncalibrated",
  "factor": "industry_momentum_252_21",
  "start_date": "2022-01-03",
  "end_date": "2026-09-30",
  "instruments": 49,
  "causal_gate": {"ok": true, "status": "passed", "resolved_mode": "vectorized"},
  "horizons": [
    {
      "horizon_bars": 1,
      "valid_cross_sections": 1189,
      "mean_spearman_ic": 0.031506513858631645,
      "adaptive_hac": {"lag": 16, "t_stat": 4.3228540587243085, "p_value": 3.52900069524004e-05},
      "holm": {"method": "holm", "adjusted_p_value": 0.00010587002085720121, "significant": false},
      "interval_usability": {"calibration_status": "uncalibrated", "descriptive_stats_usable": true, "significance_interpretation_usable": false}
    },
    {
      "horizon_bars": 5,
      "valid_cross_sections": 1185,
      "mean_spearman_ic": 0.039823043141307156,
      "adaptive_hac": {"lag": 49, "t_stat": 2.8490549593115566, "p_value": 0.00728710591904723},
      "holm": {"method": "holm", "adjusted_p_value": 0.01457421183809446, "significant": false},
      "interval_usability": {"calibration_status": "uncalibrated", "descriptive_stats_usable": true, "significance_interpretation_usable": false}
    },
    {
      "horizon_bars": 20,
      "valid_cross_sections": 1170,
      "mean_spearman_ic": 0.03989647653933368,
      "adaptive_hac": {"lag": 33, "t_stat": 1.2695351729658155, "p_value": 0.21002508753263233},
      "holm": {"method": "holm", "adjusted_p_value": 0.21002508753263233, "significant": false},
      "interval_usability": {"calibration_status": "uncalibrated", "descriptive_stats_usable": true, "significance_interpretation_usable": false}
    }
  ]
}
```

</details>

Binance / AKShare 完整重建命令、快照校验与上游数据条款见[公开数据市场库](docs/PUBLIC_MARKET_DATABASES.md)。若在企业自签 CA 代理环境下抓取公开数据遇到 SSL 证书报错，请先设置 `export REQUESTS_CA_BUNDLE=/path/to/ca.pem`。

### 规模化 Bar 与因子持久化存储

当研究从单次 CSV 扩展到多因子、多频率规模时，行情与期货换月表可写入受 Profile 校验的 DuckDB 市场库；大规模因子值可通过 `MarketFactorValueStore`（Hive 分区 Parquet + 只追加 JSONL 账本 + DuckDB 只读视图）进行跨频率写入、身份哈希回查与完整性核验。详见[时序与存储契约](docs/TIME_SERIES_CONTRACT.md)、[因子接口](docs/FACTOR_INTERFACE.zh-CN.md)、[最小因子模板](docs/FACTOR_TEMPLATE.zh-CN.md)、[数据与评估语义](docs/SEMANTICS.zh-CN.md)、[缓存失效](docs/CACHE_INVALIDATION.zh-CN.md)与[显式版本读取](docs/CANONICAL_DATA_READS.zh-CN.md)。

## 试用与反馈

欢迎[提交 Issue](https://github.com/GSX-Eis/alphakiln/issues/new/choose)报告问题、请求市场日历或数据契约，或分享 AI 工作流（请使用合成或脱敏样例）。参见[贡献指南](CONTRIBUTING.md)、[安全说明](SECURITY.md)与[变更日志](CHANGELOG.md)。

采用 [Apache License 2.0](LICENSE)。归属信息见 [NOTICE](NOTICE)。
