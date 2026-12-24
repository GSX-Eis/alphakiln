# 公开范围

[English](PUBLIC_SCOPE.md) · 简体中文

保留：本地 CSV→DuckDB 导入、单因子评估、因子扩展接口、DuckDB 存储、PIT 价格调整、显式股票池过滤机制、缓存和结果写入。

合成部分保留：LASSO、Ridge、ElasticNet、Quantile ElasticNet、PCA、LightGBM、固定权重、动态混合、市值条件合成；因子预筛选、特征与目标预处理、样本加权、交叉验证、诊断和组合权重接口。详见 [合成算法](SYNTHESIS.zh-CN.md)。

不包含：已有研究因子、个人合成实验配置、研究结果和已训练模型、专项实验脚本、真实行情、生产策略、自动登录上传及私有监控界面。合成目录中绑定具体研究项目的脚本也不导出。

示例因子、合成数据和演示参数是公开版教学材料；保留测试中的小型合成输入与测试参数用于验证算法，不是个人实验配置。个人研究配置排除；公开 config 包含教学示例和需求/字段映射，以及通用 data_access.json、stock_pool.json、trading_calendar.json、calendar_overrides.json。

教学示例可执行单因子 CLI、Bar/导入演示以及全部七种合成方法（`weighted_sum`、`pca`、`lasso`、`ridge`、`elasticnet`、`quantile_elasticnet`、`lightgbm`）。`factor-synthesis-demo` 基于合成价格面板构造因果特征，并使用交易日历推导的真实前瞻收益与 `label_exit_dates`；严格退出隔离契约保持不变，缺少经核验的 `label_exit_dates` 时监督/PCA 合成管线仍会严格抛出 `LabelIsolationError`。Qlib 原生运行时、MPS 加速、真实数据接入、完整交易回测和云端执行没有在本版本中验收。

## 公开入口

`alphakiln` 提供 11 个顶层命令（`import-demo`、`mining-demo`、`daily-demo`、`bar-demo`、`factor-synthesis-demo`、`backtest-demo`、`single-factor-analysis`、`time-series-analysis`、`read-bar-evaluations`、`remote`（`status` / `collect` / `cancel`）与 `dashboard`），遵循严格 JSON、预检和退出码契约。`[viz]` 提供本机回环地址上的只读 Bar DuckDB 看板（由随包分发的 `tools/dashboard/static/` 静态产物提供页面），`[mcp]` 暴露 17 个基于同一本地契约的 stdio MCP 工具。详见 [CLI 与 MCP 映射](../skills/factor-research/references/cli_contract.md)。

## 开发源头与 CI 门禁

`GSX-Eis/alphakiln` 直接在本公有仓库内开发维护，不存在外部单向同步流水线；日常 PR 合入 `dev` 分支，发版时再将 `dev` 合入 `main`。每次 PR 及推送至 `dev` / `main` 均由 [GitHub Actions CI](../.github/workflows/ci.yml) 执行完整门禁校验：

- `leak-guard`：运行 `scripts/public_leak_guard.py`（全量跟踪文件、提交范围与提交邮箱校验）及 Gitleaks 密钥扫描；
- `checks` 与 `windows-checks`：构建 wheel/sdist、`twine check --strict` 与隔离 wheel Quickstart（含 Linux MCP stdio 冒烟与 Windows 契约子集）；
- `tests`：Python 3.11–3.13 × 4 分片 pytest 矩阵（支持 `workflow_dispatch` 开启 `run_slow_suite=true`），其中 Python 3.12 产出独立的 `--collect-only` 与执行结果证据；
- `frontend`：基于 `alphakiln bar-demo` 与仓库自带的 `tools/dashboard/static/` 只读看板，执行 Playwright Chromium 真实浏览器冒烟（`scripts/dashboard_smoke.mjs`）；
- `ci-gate`：聚合校验全部必需作业结果，并通过 `tools/test_baseline_gate.py` 对照 `tests/baseline_failures.json` 强制执行零失败测试基线棘轮。

## 研究后端

公开版同时包含外部编排器（例如 Task Manager）调用的研究后端：

- `tools/agent_harness/cli.py`：结构化 JSON 包装，暴露 28 个公开子命令——`market-db`、`import-bars`、`build-bars`、`audit-bars`、`build-roll-schedule`、`write-factor-values`、`read-factor-values`、`verify-factor-values`、`single-factor-analysis`、`time-series-analysis`、`verify-factor-causality`、`compare-factor-revisions`、`gate-evaluate`、`trial-ledger-adjust`、`read-bar-evaluations`、`factor-synthesis`、`symbolic-factor-mining`、`quanta-alpha-realize`、`parent-factor-screen`、`alignment-run`、`export-strategy`、`verify-target-alignment`、`remote`、`remote-snapshot`、`remote-job`、`remote-bundle`、`monitor-refresh` 和 `outputs-gc`（支持通过 `ALPHAKILN_DISABLE_REMOTE=1` 或配置文件 `[remote] disabled = true` 在软件层入口拦截远程执行，不触达 `remote_dir`）。教学 CLI 位于 `tools/demo_cli.py`。
- `run_analysis_main.py`、`run_factor_synthesis.py`、`run_symbolic_factor_mining.py` 及其依赖的 `backtest_and_analysis`、`factor_synthesis`（含 VectorBT 适配与 `strategy_bundle`）、`factor_mining/symbolic`、`slots`（含 `utils/slots` 与 `utils/market_db`）、`targets`（含 `jq_cloud` 与 `signal_export`）。
- `scripts/alignment/` 的本地对齐与证据校验工具，以及其余审阅过的 `data_pipeline/loaders` 与公开数据源 `data_pipeline/extractors/public_markets`。`alignment-run --factor` 使用 `scripts.build_jq_strategy` 打包，并默认直接从因子类自身契约（`FACTOR_CONTRACT` / `WARMUP_SESSIONS` / `REQUIRED_HISTORY_WINDOW`）执行本地兼容性预检，不再硬依赖 `config/factors/requirements.yaml`（该文件收口为 `export-strategy --target jq_cloud` 等导出策略包或显式 `--requirements` 专属依赖）。独立的 `prepare_cloud_dumper` 工具需要通过 `--source` 传入自备的云端因子生产脚本（支持可选 `--requirements` 或 `--factor-file`）。源文件须在模块顶层或 `main()` 函数体中直接用字符串字面量各赋值一次 `start_date` 和 `end_date`。指定 `--target-date` 时，生成文件的两个日期均设为该日。
- 后端的默认门槛和参数按源码原样公开。

后端需要调用者自备 DuckDB 数据库、因子文件和运行配置；数据库默认路径为 `./data/duckdb/`。VectorBT 回测、PyTorch DSO/DEAP GP 符号挖掘与公开数据源提取分别需要可选依赖 `backtest`、`mining` 与 `markets`。对齐流程的浏览器上传、下载辅助脚本不在本仓库中。Regime 研究命令不公开。

数据导入与多市场接入见 [本地数据导入](DATA_IMPORT.zh-CN.md)、[市场库契约](MARKET_DATABASE_GUIDE.md)、[公开数据市场库](PUBLIC_MARKET_DATABASES.md) 与 [自定义市场与部署指南](CUSTOM_MARKET_AND_DEPLOY_GUIDE.md)。只保留经过审阅的 loaders 与公开数据源重建脚本 `data_pipeline/extractors/public_markets`；私有批量下载器、登录、JQData 本地 SDK 和旧在线复权类不包含在公开版本中。

## Harness 输出布局

`time-series-analysis` 默认在 `outputs/agent_harness/time-series-analysis/<run-id>/attempts/<execution-id>/` 保存每次调用。`--output-root` 改变根目录，重复 run-id 仍生成独立 attempt。attempt 的 `summary.json` 是包装器摘要，run 目录的同名文件是最近一次调用的导航。

Bar 评估默认写入 attempt 下的 `evaluation/`：`per_bar_labels.csv`、`ic_by_horizon.csv`、`quantile_stats.csv` 与 `summary.json`。评估的 `summary.json` 最后原子写入，作为四文件完整发布的完成标记；失败时旧 CSV 不能单独作为成功证据。`--output-dir` 或配置中的 `output_dir` 可指定评估目录，但不能覆盖包装器摘要。具体路径规则、哈希和失败契约见 [分钟研究契约](TIME_SERIES_CONTRACT.md)。教学 CLI 的独立布局见 [配置参考](CONFIG.zh-CN.md)。

公开控制台 `alphakiln time-series-analysis` 和 `alphakiln read-bar-evaluations` 以进程的当前工作目录解析相对路径，包括配置文件及其中的 Bar 输入、输出目录和 `results_db`。写库后可用相同的相对路径回查。使用 `--output-root` 指定 Harness 输出、临时文件和缓存的根目录，默认使用当前工作目录下的 `outputs/agent_harness`。显式评估目录已存在时需要 `--overwrite`。

分钟评估从代码根目录自己的 Git 元数据读取版本。无 Git 元数据时，依次使用 `QUANTATION_CODE_VERSION`、已安装的 `alphakiln` 分发包版本或 `unknown`。通过 `result_identity.code_version_source` 核对所用来源。

聚宽运行工具链保留 JQFactorAdapter 和单文件构建器，以及共享的因子执行、价格 PIT 和信号计算模块。运行时可以调用聚宽 API；本地打包无需联网。基础映射仅使用原始公开字段名，不附带个人资金流衍生参数。详见 [聚宽运行](JOINQUANT.zh-CN.md)。
