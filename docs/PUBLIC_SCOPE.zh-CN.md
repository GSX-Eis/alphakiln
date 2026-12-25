# 公开范围

[English](PUBLIC_SCOPE.md) · 简体中文

保留：本地 CSV→DuckDB 导入、单因子评估、因子扩展接口、DuckDB 存储、PIT 价格调整、显式股票池过滤机制、缓存和结果写入。

合成部分保留：LASSO、Ridge、ElasticNet、Quantile ElasticNet、PCA、LightGBM、固定权重、动态混合、市值条件合成；因子预筛选、特征与目标预处理、样本加权、交叉验证、诊断和组合权重接口。详见 [合成算法](SYNTHESIS.zh-CN.md)。

不包含：已有研究因子、个人合成实验配置、研究结果和已训练模型、专项实验脚本、真实行情、生产策略、自动登录上传及私有监控界面。合成目录中绑定具体研究项目的脚本也不导出。

示例因子、合成数据和演示参数是公开版教学材料；保留测试中的小型合成输入与测试参数用于验证算法，不是个人实验配置。个人研究配置排除；公开 `config/` 目录包含教学示例、需求/字段映射，以及 `config/markets/` 下经 Pydantic 严格校验的 YAML 市场配置包（见 [配置目录布局](../config/README.md) 与 [配置参考](CONFIG.zh-CN.md)）。

教学示例可执行单因子 CLI、Bar/导入演示以及全部七种合成方法（`weighted_sum`、`pca`、`lasso`、`ridge`、`elasticnet`、`quantile_elasticnet`、`lightgbm`）。`factor-synthesis-demo` 基于合成价格面板构造因果特征，并使用交易日历推导的真实前瞻收益与 `label_exit_dates`；严格退出隔离契约保持不变，缺少经核验的 `label_exit_dates` 时监督/PCA 合成管线仍会严格抛出 `LabelIsolationError`。Qlib 原生运行时、MPS 加速、真实数据接入、实盘交易与云端执行不在本版本验收范围内。

## 多市场覆盖与 Fail-Closed 预留边界

AlphaKiln 通过 `execution_rules.v1`（`utils/contracts/execution_rules.py`）声明的 5 项正交能力轴（`fee_model`、`margin_model`、`carry_model`、`price_limit_model`、`fill_model`）、定点数分数手规格（`utils/slots/contracts.py` 中的 `InstrumentSpec.qty_step` / `Decimal`）、声明式日历（`utils/session_calendar.py`）以及统一的 5 表 `execution_record.v2` 账本（`utils/contracts/execution_record.py`）对各市场执行语义建模。

### 生产级覆盖的核心市场（8 类合成回归矩阵）

全部 8 类核心市场均在 `tests/test_all_markets_e2e.py` 中具备端到端合成回归覆盖；其中 7 类随仓附带 `config/markets/` 纯合成 YAML 配置包，加密货币交割期货在 `tests/test_all_markets_e2e.py` 中使用内联合成合约规格：

| # | 核心市场 | 配置包 / 日历 | 执行与结算范围 | 已验证可执行后端 |
| --- | --- | --- | --- | --- |
| 1 | 中国 A 股 | `config/markets/cn_equity/`（`XSHG`，252/年） | T+1、涨跌停、ST/停牌过滤、卖出印花税、除权除息 PIT 向后复权（`BACKWARD_PIT`），分红现金流通过外部 `execution_record.v2` `cashflows.parquet` 导入验真 | `vectorbt_native`（`slots/jq_ashare_local/` + `VectorBTBacktestRunner`；`nautilus` 对 `t_plus != 0` 与 `stamp_duty_sell_rate > 0` fail-closed 拒收，仅支持 T+0 且无印花税的 `Equity`） |
| 2 | 美股与 ETF | `config/markets/us_equity/`（`XNYS`，252/年） | T+0、美元结算、无日涨跌停 | `vectorbt_native` / `nautilus`（`Equity`，T+0，`stamp_duty_sell_rate=0`） |
| 3 | 国内商品与股指期货 | `config/markets/cn_futures/`（`CN_FUTURES`，PMC 中国期货日历，252/年） | 夜盘/日盘会话、Session 边界换月、`close_today` 平今费率、保证金与涨跌停 | `nautilus`（`FuturesContract`）/ `vectorbt_native` |
| 4 | 全球 / CME 期货 | `config/markets/cme_futures/`、`config/markets/global_futures/`（`CMEGlobex_Equity`，252/年） | ETH/RTH 交集、美元 `per_lot` 或 `notional_rate`、多交易所（`CME`/`CBOT`/`NYMEX`/`COMEX`） | `nautilus`（`FuturesContract`） |
| 5 | 加密货币现货 | `config/markets/crypto_binance_spot_v1/`（`BINANCE_UTC` / `UTC_24X7`，365/年） | 24/7 UTC 半开会话、分数手 `qty_step`、`min_qty` / `min_notional` | `nautilus`（`CurrencyPair`）/ `vectorbt_native` |
| 6 | 加密货币 USDT 本位线性永续 | `config/markets/crypto_binance_um_perp/`（`UTC_24X7`，365/年） | `linear_perp`、1h/4h/8h 标记价资金费（`funding_rates`）、逐仓/全仓标记价 MMR 强平（`mark_and_index_bars`）、L2 盘口扫单 | `crypto_perp_native` |
| 7 | 加密货币交割期货 | 内联合成 `UTC_24X7` 规格（`dated_futures`，365/年） | 带显式到期日的分数手 `qty_step` 交割合约 | `nautilus`（`CryptoFuture`） |
| 8 | 跨交易所多 Venue 加密资产 | `config/markets/crypto_multi_venue/`（`UTC_24X7`，365/年） | 统一 UTC 日历与基准结算币种（`USDT`）、分 Venue 资金隔离（`venue_capitals`） | 随仓 `config/markets/crypto_multi_venue/rules.yaml`（`funding_rate` / `mark_price`）由 `crypto_perp_native` 执行；`nautilus` 仅支持无资金费规则（`carry_model.kind="none"`、`liquidation_price_source="bar_close"`） |

- **明确不在支持范围**：港股及非美/非中的欧亚期货不在本版本支持范围内。

### Fail-Closed 契约预留（3 项边界）

1. **币本位反向永续（`instrument_kind="inverse_perp"`、`pnl_model="inverse"`）**：在 `utils/slots/contracts.py`（`UNSUPPORTED_INSTRUMENT_KINDS`、`UNSUPPORTED_PNL_MODELS`）中显式声明，在 `crypto_perp_native`、`nautilus` 及后端路由中 fail-closed 拒收，不静默降级为线性模型。
2. **期权（`instrument_kind="option"`）**：在 `UNSUPPORTED_INSTRUMENT_KINDS` 中声明，所有内置与外部回测后端统一 fail-closed 拒收。
3. **纯链上 DeFi（仅支持外部导入）**：不内置 AMM/链上仿真器；外部仿真器可输出标准 5 表 `execution_record.v2`（将 Gas 费记入 `cashflows` 的 `kind="gas"`），并通过 `tools.backtest_backends.importer.import_execution_record` 完成账本验真。

双轨后端选型（`nautilus_trader==1.231.0`、`crypto_perp_native` 与外部 `execution_record.v2` 导入）及 `execution_record.v1 -> v2` 迁移指南见 [自定义市场与部署指南](CUSTOM_MARKET_AND_DEPLOY_GUIDE.md)。

## 公开入口

wheel 包仅暴露 `alphakiln` 与 `alphakiln-mcp` 两个控制台入口（旧别名 `jq-factor-lab*` / `factorpilot*` 与旧环境变量回退 `QUANTATION_OUTPUTS_DIR` / `FACTORPILOT_ROOT` 已彻底退役，统一使用 `ALPHAKILN_OUTPUTS_DIR`、`ALPHAKILN_ROOT`、`ALPHAKILN_REMOTE_DIR`、`ALPHAKILN_DISABLE_REMOTE` 与 `ALPHAKILN_STRATEGY_ROOTS`）。`alphakiln` 提供 11 个顶层命令（`import-demo`、`mining-demo`、`daily-demo`、`bar-demo`、`factor-synthesis-demo`、`backtest-demo`、`single-factor-analysis`、`time-series-analysis`、`read-bar-evaluations`、`remote`（`status` / `collect` / `cancel`）与 `dashboard`），遵循严格 JSON、预检和退出码契约（`0`/`1`/`2`/`3`/`4`/`5`）。`[viz]` 提供本机回环地址上的只读 Bar DuckDB 看板（默认 `127.0.0.1:8765`，由外置预构建的只读静态包 `tools/dashboard/static/` 提供页面；本 Python 仓库不维护 Node/Vite/React 前端源码，也不包含 Streamlit 查看器），`[mcp]` 暴露 17 个基于同一本地契约的 stdio MCP 工具。详见 [CLI 与 MCP 映射](../skills/factor-research/references/cli_contract.md)。

## 开发源头与 CI 门禁

`GSX-Eis/alphakiln` 直接在本公有仓库内开发维护，不存在外部单向同步流水线；日常 PR 合入 `dev` 分支，发版时再将 `dev` 合入 `main`。[GitHub Actions CI](../.github/workflows/ci.yml) 在每次 PR 与推送上必跑 `leak-guard`，并在推送 `main`、指向 `main` 的 PR 及 `workflow_dispatch` 上运行完整矩阵（`checks`、`tests`、`windows-checks`、`frontend`、`ci-gate`）：

- `leak-guard`：运行 `scripts/public_leak_guard.py`（全量跟踪文件、提交范围与基线后提交作者/提交者 noreply 邮箱白名单校验）及 Gitleaks 密钥扫描；
- `checks` 与 `windows-checks`：构建 wheel/sdist（`scripts/` 已移出 wheel）、`twine check --strict` 与隔离 wheel Quickstart（含 Linux MCP stdio 冒烟与 Windows 契约子集及原生文件锁/发布替换/标准回测 CLI 端到端验证）；
- `tests`：Python 3.11–3.13 × 4 分片 pytest 矩阵，由 `tools/ci_shard_selector.py` 确定性均衡分片并开启 `--durations=20`（支持 `workflow_dispatch` 开启 `run_slow_suite=true`），其中 Python 3.12 产出独立的 `--collect-only` 与执行结果证据；
- `frontend`：基于 `alphakiln bar-demo` 与仓库自带的 `tools/dashboard/static/` 只读看板，使用锁定精确版本的 Playwright Chromium 执行真实浏览器冒烟（`scripts/dashboard_smoke.mjs`）；
- `ci-gate`：聚合校验全部必需作业结果，并通过 `tools/test_baseline_gate.py` 对照 `tests/baseline_failures.json` 强制执行零失败测试基线棘轮。

## 研究后端

公开版同时包含外部编排器（例如 Task Manager）调用的研究后端：

- `tools/agent_harness/cli.py`：结构化 JSON 包装，暴露 31 个公开子命令——`market-db`、`import-bars`、`build-bars`、`audit-bars`、`build-roll-schedule`、`write-factor-values`、`read-factor-values`、`verify-factor-values`、`single-factor-analysis`、`time-series-analysis`、`verify-factor-causality`、`compare-factor-revisions`、`gate-evaluate`、`trial-ledger-adjust`、`read-bar-evaluations`、`backfill-bar-neutralization`、`factor-synthesis`、`symbolic-factor-mining`、`quanta-alpha-realize`、`parent-factor-screen`、`alignment-run`、`export-strategy`、`verify-target-alignment`、`backtest`、`backend-env`、`remote`、`remote-snapshot`、`remote-job`、`remote-bundle`、`monitor-refresh` 和 `outputs-gc`（支持通过 `ALPHAKILN_DISABLE_REMOTE=1` 或配置文件 `[remote] disabled = true` 在软件层入口拦截远程执行，不触达 `remote_dir`）。教学 CLI 位于 `tools/demo_cli.py`。
- `run_analysis_main.py`、`run_factor_synthesis.py`、`run_symbolic_factor_mining.py` 及其依赖的 `backtest_and_analysis`（含 `execution_record/metrics.py` 与 `execution_record/portfolio_analysis.py`）、`factor_synthesis`（含 VectorBT 适配与 `strategy_bundle`）、`factor_mining/symbolic`、`slots`（含 `utils/slots` 与 `utils/market_db`）、`targets`（含 `jq_cloud` 与 `signal_export`）与 `tools/backtest_backends`（`nautilus` 1.231.0 适配、`crypto_perp_native` 确定性永续引擎、只读快照导出器与 `execution_record.v2` fail-closed 导入器）。
- `tools/alignment/` 的本地对齐与证据校验工具，以及其余审阅过的 `data_pipeline/loaders` 与公开数据源 `data_pipeline/extractors/public_markets`（`scripts/` 仅保留仓库级维护与 CI 辅助脚本，不再打包进 wheel）。`alignment-run --factor` 使用 `targets.jq_cloud.build_strategy` 打包，并默认直接从因子类自身契约（`FACTOR_CONTRACT` / `WARMUP_SESSIONS` / `REQUIRED_HISTORY_WINDOW`）执行本地兼容性预检，不再硬依赖 `config/factors/requirements.yaml`（该文件收口为 `export-strategy --target jq_cloud` 等导出策略包或显式 `--requirements` 专属依赖）。独立的 `prepare_cloud_dumper` 工具（`tools.alignment.prepare_cloud_dumper`）需要通过 `--source` 传入自备的云端因子生产脚本（支持可选 `--requirements` 或 `--factor-file`）。源文件须在模块顶层或 `main()` 函数体中直接用字符串字面量各赋值一次 `start_date` 和 `end_date`。指定 `--target-date` 时，生成文件的两个日期均设为该日。
- 后端的默认门槛和参数按源码原样公开。

后端需要调用者自备 DuckDB 数据库、因子文件和运行配置；数据库默认路径为 `./data/duckdb/`。VectorBT 回测、PyTorch DSO/DEAP GP 符号挖掘与公开数据源提取分别需要可选依赖 `backtest`、`mining` 与 `markets`。对齐流程的浏览器上传、下载辅助脚本不在本仓库中。Regime 研究命令不公开。

数据导入与多市场接入见 [本地数据导入](DATA_IMPORT.zh-CN.md)、[市场库契约](MARKET_DATABASE_GUIDE.md)、[公开数据市场库](PUBLIC_MARKET_DATABASES.md) 与 [自定义市场与部署指南](CUSTOM_MARKET_AND_DEPLOY_GUIDE.md)。只保留经过审阅的 loaders 与公开数据源重建脚本 `data_pipeline/extractors/public_markets`；私有批量下载器、登录、JQData 本地 SDK 和旧在线复权类不包含在公开版本中。

## Harness 输出布局

`time-series-analysis` 默认在 `outputs/agent_harness/time-series-analysis/<run-id>/attempts/<execution-id>/` 保存每次调用。`--output-root` 改变根目录，重复 run-id 仍生成独立 attempt。attempt 的 `summary.json` 是包装器摘要，run 目录的同名文件是最近一次调用的导航。

Bar 评估默认写入 attempt 下的 `evaluation/`：`per_bar_labels.csv`、`ic_by_horizon.csv`、`quantile_stats.csv` 与 `summary.json`。评估的 `summary.json` 最后原子写入，作为四文件完整发布的完成标记；失败时旧 CSV 不能单独作为成功证据。`--output-dir` 或配置中的 `output_dir` 可指定评估目录，但不能覆盖包装器摘要。具体路径规则、哈希和失败契约见 [分钟研究契约](TIME_SERIES_CONTRACT.md)。教学 CLI 的独立布局见 [配置参考](CONFIG.zh-CN.md)。

公开控制台 `alphakiln time-series-analysis` 和 `alphakiln read-bar-evaluations` 的显式 CLI 路径参数（`--config`、`--output-dir`、`--output-root`、`--results-db`、`--factor`、`--bars-csv`、`--factors-csv`、`--slot`）以及 Bar 配置中的目标路径（`output_dir`、`results_db`）按进程当前工作目录解析；配置文件中的输入/资源路径优先按配置文件所在目录（`config_path.parent`）解析（Bar 配置下若该目录缺失则回退当前工作目录并输出 stderr 告警）。写库后可用相同的相对路径回查。使用 `--output-root`（或 `ALPHAKILN_OUTPUTS_DIR`）指定 Harness 输出、临时文件和缓存的根目录，默认使用当前工作目录下的 `outputs/agent_harness`。显式评估目录已存在时需要 `--overwrite`。

分钟评估从代码根目录自己的 Git 元数据读取版本。无 Git 元数据时，依次使用 `QUANTATION_CODE_VERSION`、已安装的 `alphakiln` 分发包版本或 `unknown`。通过 `result_identity.code_version_source` 核对所用来源。

聚宽运行工具链保留 JQFactorAdapter 和单文件构建器，以及共享的因子执行、价格 PIT 和信号计算模块。运行时可以调用聚宽 API；本地打包无需联网。基础映射仅使用原始公开字段名，不附带个人资金流衍生参数。详见 [聚宽运行](JOINQUANT.zh-CN.md)。
