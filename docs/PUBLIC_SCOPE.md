# Public Scope

English · [简体中文](PUBLIC_SCOPE.zh-CN.md)

Included: local CSV-to-DuckDB import, single-factor evaluation, factor extension interfaces, DuckDB storage, PIT price adjustment, explicit stock-pool filtering mechanisms, caching, and result writing.

Synthesis includes: LASSO, Ridge, ElasticNet, Quantile ElasticNet, PCA, LightGBM, fixed weights, dynamic blend, and size-conditional synthesis; factor preselection, feature and target preprocessing, sample weighting, cross-validation, diagnostics, and portfolio weight interfaces. See [Synthesis Algorithms](SYNTHESIS.md).

Excluded: existing research factors, personal synthesis experiment configs, research results and trained models, ad hoc experiment scripts, real market data, production strategies, automated login/upload, and private monitoring UIs. Scripts under synthesis bound to specific research projects are also excluded.

Example factors, synthetic data, and demo parameters are teaching materials for the public release; small synthetic inputs and test parameters in tests are retained to verify algorithms and are not personal experiment configs. Personal research configs are excluded; the public `config` directory contains teaching examples, requirement/field mappings, and general `data_access.json`, `stock_pool.json`, `trading_calendar.json`, and `calendar_overrides.json`.

The teaching examples execute the single-factor CLI, bar/import demos, and all seven synthesis methods (`weighted_sum`, `pca`, `lasso`, `ridge`, `elasticnet`, `quantile_elasticnet`, `lightgbm`). `factor-synthesis-demo` derives causal features from a synthetic price panel with trading-calendar-derived forward returns and `label_exit_dates`; strict isolation remains enforced, and supervised or PCA synthesis pipelines without verified `label_exit_dates` continue raising `LabelIsolationError` before training. Native Qlib runtime, MPS acceleration, real data onboarding, full trading backtests, and cloud execution have not been accepted in this release.

## Public Entry Points

`alphakiln` exposes 11 top-level commands (`import-demo`, `mining-demo`, `daily-demo`, `bar-demo`, `factor-synthesis-demo`, `backtest-demo`, `single-factor-analysis`, `time-series-analysis`, `read-bar-evaluations`, `remote` (`status` / `collect` / `cancel`), and `dashboard`) with strict JSON, preflight, and exit-code contracts. `[viz]` provides a read-only Bar DuckDB dashboard on loopback addresses (served from the bundled static assets under `tools/dashboard/static/`), and `[mcp]` exposes 17 stdio MCP tools over the same local contracts. See [CLI & MCP Mapping](../skills/factor-research/references/cli_contract.md).

## Development Source & CI Gates

`GSX-Eis/alphakiln` is developed directly in this public repository with no external release-sync pipeline; pull requests target `dev` and release cuts merge `dev` into `main`. Every pull request and push to `dev` or `main` is verified by [GitHub Actions CI](../.github/workflows/ci.yml):

- `leak-guard`: runs `scripts/public_leak_guard.py` (tracked files, commit ranges, and author/committer email checks) and Gitleaks secret scanning;
- `checks` & `windows-checks`: wheel/sdist build, `twine check --strict`, isolated wheel Quickstart (including MCP stdio smoke on Linux and Windows contract subset);
- `tests`: 4-shard pytest matrix across Python 3.11–3.13 (plus optional `workflow_dispatch` `run_slow_suite=true`), with Python 3.12 producing independent `--collect-only` and execution evidence;
- `frontend`: runs a real-browser Playwright Chromium smoke check (`scripts/dashboard_smoke.mjs`) against the bundled `tools/dashboard/static/` read-only dashboard using `alphakiln bar-demo`;
- `ci-gate`: aggregates all required jobs and enforces the zero-failure baseline ratchet (`tools/test_baseline_gate.py` against `tests/baseline_failures.json`).

## Research Backend

The public release also includes the research backend invoked by external orchestrators (such as Task Manager):

- `tools/agent_harness/cli.py`: structured JSON wrappers exposing 28 public subcommands — `market-db`, `import-bars`, `build-bars`, `audit-bars`, `build-roll-schedule`, `write-factor-values`, `read-factor-values`, `verify-factor-values`, `single-factor-analysis`, `time-series-analysis`, `verify-factor-causality`, `compare-factor-revisions`, `gate-evaluate`, `trial-ledger-adjust`, `read-bar-evaluations`, `factor-synthesis`, `symbolic-factor-mining`, `quanta-alpha-realize`, `parent-factor-screen`, `alignment-run`, `export-strategy`, `verify-target-alignment`, `remote`, `remote-snapshot`, `remote-job`, `remote-bundle`, `monitor-refresh`, and `outputs-gc` (software-level remote entry-point disable switch via `ALPHAKILN_DISABLE_REMOTE=1` or `[remote] disabled = true` in config, without touching `remote_dir`). The teaching CLI lives in `tools/demo_cli.py`.
- `run_analysis_main.py`, `run_factor_synthesis.py`, `run_symbolic_factor_mining.py`, and their supporting packages `backtest_and_analysis`, `factor_synthesis` (including the VectorBT adapter and `strategy_bundle`), `factor_mining/symbolic`, `slots` (including `utils/slots` and `utils/market_db`), and `targets` (including `jq_cloud` and `signal_export`).
- Local alignment and evidence verification tools in `scripts/alignment/`, as well as the reviewed `data_pipeline/loaders` and public data extractors `data_pipeline/extractors/public_markets`. `alignment-run --factor` packages with `scripts.build_jq_strategy` and runs local compatibility preflight directly from the factor class's own contract (`FACTOR_CONTRACT` / `WARMUP_SESSIONS` / `REQUIRED_HISTORY_WINDOW`) without requiring `config/factors/requirements.yaml` (which is scoped to export bundles such as `export-strategy --target jq_cloud`, or optional explicit `--requirements`). The standalone `prepare_cloud_dumper` tool requires passing a self-supplied cloud factor producer script via `--source` (with optional `--requirements` or `--factor-file`). Source files must assign `start_date` and `end_date` once each directly as string literals at module top level or inside `main()`. When `--target-date` is specified, both dates in the generated file are set to that day.
- Default thresholds and parameters of the backend are published as-is in source code.

The backend requires caller-supplied DuckDB databases, factor files, and run configs; the default database directory is `./data/duckdb/`. VectorBT backtesting, PyTorch DSO/DEAP GP symbolic mining, and public market data extraction require optional extras `backtest`, `mining`, and `markets` respectively. Browser upload and download helper scripts for alignment workflows are not in this repository. Regime research commands are not public.

For data import and multi-market onboarding, see [Local Data Import](DATA_IMPORT.md), [Market Database Guide](MARKET_DATABASE_GUIDE.en.md), [Public Market Databases](PUBLIC_MARKET_DATABASES.en.md), and [Custom Market & Deploy Guide](CUSTOM_MARKET_AND_DEPLOY_GUIDE.en.md). Only reviewed loaders and public data rebuild scripts in `data_pipeline/extractors/public_markets` are retained; private bulk downloaders, login helpers, local JQData SDK, and legacy online adjustment classes are not included in the public release.

## Harness Output Layout

`time-series-analysis` saves each invocation by default under `outputs/agent_harness/time-series-analysis/<run-id>/attempts/<execution-id>/`. `--output-root` changes the root directory, and repeated `run-id`s still create separate attempts. An attempt's `summary.json` is the wrapper summary, while the same-named file in the run directory points to the latest invocation.

Bar evaluation writes by default to `evaluation/` inside the attempt: `per_bar_labels.csv`, `ic_by_horizon.csv`, `quantile_stats.csv`, and `summary.json`. The evaluation `summary.json` is atomically written last as the completion marker for full publication of all four files; on failure, stale CSVs must not be used alone as success evidence. `--output-dir` or `output_dir` in the config can specify the evaluation directory, but cannot overwrite the wrapper summary. See [Time-Series Research Contract](TIME_SERIES_CONTRACT.en.md) for path rules, hashes, and failure contracts, and [Configuration Reference](CONFIG.md) for the teaching CLI's standalone layout.

The public console commands `alphakiln time-series-analysis` and `alphakiln read-bar-evaluations` resolve relative paths—including config files and the Bar inputs, output directories, and `results_db` referenced inside them—against the process's current working directory. After writing to the database, query back with the same relative path. Use `--output-root` to specify the root directory for Harness outputs, temporary files, and caches, defaulting to `outputs/agent_harness` under the current working directory. `--overwrite` is required when an explicit evaluation directory already exists.

Minute evaluation reads version metadata from the code root's own Git metadata. When Git metadata is unavailable, it falls back in order to `QUANTATION_CODE_VERSION`, the installed `alphakiln` distribution version, or `unknown`. Check the source used via `result_identity.code_version_source`.

The JoinQuant runtime toolchain retains `JQFactorAdapter`, the single-file builder, and shared factor execution, price PIT, and signal calculation modules. Runtime execution can invoke JoinQuant APIs; local bundling requires no network access. The base mapping includes only raw public field names without personal money-flow derived parameters. See [JoinQuant Runtime Toolchain](JOINQUANT.md).
