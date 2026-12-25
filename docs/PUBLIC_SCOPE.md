# Public Scope

English · [简体中文](PUBLIC_SCOPE.zh-CN.md)

Included: local CSV-to-DuckDB import, single-factor evaluation, factor extension interfaces, DuckDB storage, PIT price adjustment, explicit stock-pool filtering mechanisms, caching, and result writing.

Synthesis includes: LASSO, Ridge, ElasticNet, Quantile ElasticNet, PCA, LightGBM, fixed weights, dynamic blend, and size-conditional synthesis; factor preselection, feature and target preprocessing, sample weighting, cross-validation, diagnostics, and portfolio weight interfaces. See [Synthesis Algorithms](SYNTHESIS.md).

Excluded: existing research factors, personal synthesis experiment configs, research results and trained models, ad hoc experiment scripts, real market data, production strategies, automated login/upload, and private monitoring UIs. Scripts under synthesis bound to specific research projects are also excluded.

Example factors, synthetic data, and demo parameters are teaching materials for the public release; small synthetic inputs and test parameters in tests are retained to verify algorithms and are not personal experiment configs. Personal research configs are excluded; the public `config/` directory contains teaching examples, requirement/field mappings, and strict Pydantic-validated YAML market packages under `config/markets/` (see [Configuration Layout](../config/README.md) and [Configuration Reference](CONFIG.md)).

The teaching examples execute the single-factor CLI, bar/import demos, and all seven synthesis methods (`weighted_sum`, `pca`, `lasso`, `ridge`, `elasticnet`, `quantile_elasticnet`, `lightgbm`). `factor-synthesis-demo` derives causal features from a synthetic price panel with trading-calendar-derived forward returns and `label_exit_dates`; strict isolation remains enforced, and supervised or PCA synthesis pipelines without verified `label_exit_dates` continue raising `LabelIsolationError` before training. Native Qlib runtime, MPS acceleration, real market data onboarding, live trading, and cloud execution remain outside this release.

## Multi-Market Coverage & Fail-Closed Reservations

AlphaKiln models market execution through 5 orthogonal capability axes (`fee_model`, `margin_model`, `carry_model`, `price_limit_model`, `fill_model`) declared in `execution_rules.v1` (`utils/contracts/execution_rules.py`), fractional fixed-point sizing (`InstrumentSpec.qty_step` / `Decimal` in `utils/slots/contracts.py`), declarative calendars (`utils/session_calendar.py`), and a unified 5-table `execution_record.v2` ledger (`utils/contracts/execution_record.py`).

### Production-Covered Core Markets (8 Synthetic-Verified Matrix)

All 8 core markets have end-to-end synthetic regression coverage in `tests/test_all_markets_e2e.py`; 7 ship with pure synthetic YAML packages under `config/markets/`, while crypto dated delivery futures uses an inline synthetic contract spec in `tests/test_all_markets_e2e.py:965`:

| # | Core Market | Config Package / Calendar | Execution & Settlement Scope | Verified Executable Backend(s) |
| --- | --- | --- | --- | --- |
| 1 | CN A-share equities | `config/markets/cn_equity/` (`XSHG`, 252/yr) | T+1, price limits, ST/suspension filters, sell stamp duty, PIT backward adjustment for splits (`BACKWARD_PIT`), dividend cashflows verified via external `execution_record.v2` `cashflows.parquet` import | `vectorbt_native` (`slots/jq_ashare_local/` + `VectorBTBacktestRunner`; `nautilus` rejects `t_plus != 0` and `stamp_duty_sell_rate > 0` fail-closed and only supports T+0 `Equity` without stamp duty) |
| 2 | US equities & ETFs | `config/markets/us_equity/` (`XNYS`, 252/yr) | T+0, USD settlement, no daily price limits | `vectorbt_native` / `nautilus` (`Equity`, T+0, `stamp_duty_sell_rate=0`) |
| 3 | CN domestic futures | `config/markets/cn_futures/` (`CN_FUTURES`, PMC China futures, 252/yr) | Night/day sessions, session-boundary rolls, `close_today` fee schedule, margin & price limits | `nautilus` (`FuturesContract`) / `vectorbt_native` |
| 4 | Global / CME futures | `config/markets/cme_futures/`, `config/markets/global_futures/` (`CMEGlobex_Equity`, 252/yr) | ETH/RTH intersection, USD `per_lot` or `notional_rate`, multi-exchange (`CME`/`CBOT`/`NYMEX`/`COMEX`) | `nautilus` (`FuturesContract`) |
| 5 | Crypto spot | `config/markets/crypto_binance_spot_v1/` (`BINANCE_UTC` / `UTC_24X7`, 365/yr) | 24/7 UTC half-open sessions, fractional `qty_step`, `min_qty` / `min_notional` | `nautilus` (`CurrencyPair`) / `vectorbt_native` |
| 6 | Crypto USDT-margined linear perpetuals | `config/markets/crypto_binance_um_perp/` (`UTC_24X7`, 365/yr) | `linear_perp`, 1h/4h/8h mark-price funding (`funding_rates`), isolated/cross mark-price MMR liquidation (`mark_and_index_bars`), L2 orderbook sweep | `crypto_perp_native` |
| 7 | Crypto dated delivery futures | Inline synthetic `UTC_24X7` spec (`tests/test_all_markets_e2e.py:965`, `dated_futures`, 365/yr) | Fractional `qty_step` delivery contracts with explicit expiry | `nautilus` (`CryptoFuture`) |
| 8 | Cross-exchange multi-venue crypto | `config/markets/crypto_multi_venue/` (`UTC_24X7`, 365/yr) | Single UTC calendar & base settlement currency (`USDT`), per-venue capital isolation (`venue_capitals`) | `crypto_perp_native` for shipped `config/markets/crypto_multi_venue/rules.yaml` (`funding_rate` / `mark_price`, `tests/test_all_markets_e2e.py:1537`); `nautilus` only with funding-free rules (`carry_model.kind="none"`, `liquidation_price_source="bar_close"`) |

- **Explicitly out of scope**: Hong Kong equities and non-US/non-CN Euro-Asian futures are not supported in this release.

### Fail-Closed Contract Reservations (3 Reserved Boundaries)

1. **Coin-margined inverse perpetuals (`instrument_kind="inverse_perp"`, `pnl_model="inverse"`)**: Declared in `utils/slots/contracts.py` (`UNSUPPORTED_INSTRUMENT_KINDS`, `UNSUPPORTED_PNL_MODELS`) and rejected fail-closed across `crypto_perp_native`, `nautilus`, and backend routing without silent linear fallback.
2. **Options (`instrument_kind="option"`)**: Declared in `UNSUPPORTED_INSTRUMENT_KINDS` and rejected fail-closed across all native and external backtest backends.
3. **Pure on-chain DeFi (external import only)**: No built-in AMM/on-chain simulator is shipped; external simulators may emit a standard 5-table `execution_record.v2` (recording gas fees in `cashflows` with `kind="gas"`) and verify accounting through `tools.backtest_backends.importer.import_execution_record`.

See [Custom Market & Deploy Guide](CUSTOM_MARKET_AND_DEPLOY_GUIDE.md) for dual-track backend selection (`nautilus_trader==1.231.0` vs `crypto_perp_native` vs external `execution_record.v2` import) and the `execution_record.v1 -> v2` migration guide.

## Public Entry Points

The wheel exposes only `alphakiln` and `alphakiln-mcp` (legacy CLI aliases `jq-factor-lab*` / `factorpilot*` and legacy env fallbacks `QUANTATION_OUTPUTS_DIR` / `FACTORPILOT_ROOT` are retired; use `ALPHAKILN_OUTPUTS_DIR`, `ALPHAKILN_ROOT`, `ALPHAKILN_REMOTE_DIR`, `ALPHAKILN_DISABLE_REMOTE`, and `ALPHAKILN_STRATEGY_ROOTS`). `alphakiln` exposes 11 top-level commands (`import-demo`, `mining-demo`, `daily-demo`, `bar-demo`, `factor-synthesis-demo`, `backtest-demo`, `single-factor-analysis`, `time-series-analysis`, `read-bar-evaluations`, `remote` (`status` / `collect` / `cancel`), and `dashboard`) with strict JSON, preflight, and exit-code contracts (`0`/`1`/`2`/`3`/`4`/`5`). `[viz]` provides a read-only Bar DuckDB dashboard on loopback addresses (default `127.0.0.1:8765`, served from the external pre-built read-only static bundle under `tools/dashboard/static/`; no Node/Vite/React frontend source or Streamlit viewer is maintained in this Python repository), and `[mcp]` exposes 17 stdio MCP tools over the same local contracts. See [CLI & MCP Mapping](../skills/factor-research/references/cli_contract.md).

## Development Source & CI Gates

`GSX-Eis/alphakiln` is developed directly in this public repository with no external release-sync pipeline; pull requests target `dev` and release cuts merge `dev` into `main`. [GitHub Actions CI](../.github/workflows/ci.yml) runs `leak-guard` on every pull request and push (and runs the full `checks`, `tests`, `windows-checks`, `frontend`, and `ci-gate` matrix on pushes to `main`, pull requests targeting `main`, and `workflow_dispatch`):

- `leak-guard`: runs `scripts/public_leak_guard.py` (tracked files, commit ranges, and post-baseline author/committer noreply email allowlist checks) and Gitleaks secret scanning;
- `checks` & `windows-checks`: wheel/sdist build (`scripts/` excluded from wheel), `twine check --strict`, isolated wheel Quickstart (including MCP stdio smoke on Linux and Windows contract subset + native file-lock/publish-replace/standard backtest CLI E2E);
- `tests`: 4-shard pytest matrix across Python 3.11–3.13 selected by `tools/ci_shard_selector.py` with `--durations=20` (plus optional `workflow_dispatch` `run_slow_suite=true`), with Python 3.12 producing independent `--collect-only` and execution evidence;
- `frontend`: runs a real-browser Playwright Chromium smoke check (pinned `playwright` version, `scripts/dashboard_smoke.mjs`) against the bundled `tools/dashboard/static/` read-only dashboard using `alphakiln bar-demo`;
- `ci-gate`: aggregates all required jobs and enforces the zero-failure baseline ratchet (`tools/test_baseline_gate.py` against `tests/baseline_failures.json`).

## Research Backend

The public release also includes the research backend invoked by external orchestrators (such as Task Manager):

- `tools/agent_harness/cli.py`: structured JSON wrappers exposing 31 public subcommands — `market-db`, `import-bars`, `build-bars`, `audit-bars`, `build-roll-schedule`, `write-factor-values`, `read-factor-values`, `verify-factor-values`, `single-factor-analysis`, `time-series-analysis`, `verify-factor-causality`, `compare-factor-revisions`, `gate-evaluate`, `trial-ledger-adjust`, `read-bar-evaluations`, `backfill-bar-neutralization`, `factor-synthesis`, `symbolic-factor-mining`, `quanta-alpha-realize`, `parent-factor-screen`, `alignment-run`, `export-strategy`, `verify-target-alignment`, `backtest`, `backend-env`, `remote`, `remote-snapshot`, `remote-job`, `remote-bundle`, `monitor-refresh`, and `outputs-gc` (software-level remote entry-point disable switch via `ALPHAKILN_DISABLE_REMOTE=1` or `[remote] disabled = true` in config, without touching `remote_dir`). The teaching CLI lives in `tools/demo_cli.py`.
- `run_analysis_main.py`, `run_factor_synthesis.py`, `run_symbolic_factor_mining.py`, and their supporting packages `backtest_and_analysis` (including `execution_record/metrics.py` and `execution_record/portfolio_analysis.py`), `factor_synthesis` (including the VectorBT adapter and `strategy_bundle`), `factor_mining/symbolic`, `slots` (including `utils/slots` and `utils/market_db`), `targets` (including `jq_cloud` and `signal_export`), and `tools/backtest_backends` (`nautilus` 1.231.0 adapter, `crypto_perp_native` deterministic perpetual engine, read-only snapshot exporter, and `execution_record.v2` fail-closed importer).
- Local alignment and evidence verification tools in `tools/alignment/`, as well as the reviewed `data_pipeline/loaders` and public data extractors `data_pipeline/extractors/public_markets` (`scripts/` is kept for repository-only maintenance/CI helpers and is excluded from the built wheel). `alignment-run --factor` packages with `targets.jq_cloud.build_strategy` and runs local compatibility preflight directly from the factor class's own contract (`FACTOR_CONTRACT` / `WARMUP_SESSIONS` / `REQUIRED_HISTORY_WINDOW`) without requiring `config/factors/requirements.yaml` (which is scoped to export bundles such as `export-strategy --target jq_cloud`, or optional explicit `--requirements`). The standalone `prepare_cloud_dumper` tool (`tools.alignment.prepare_cloud_dumper`) requires passing a self-supplied cloud factor producer script via `--source` (with optional `--requirements` or `--factor-file`). Source files must assign `start_date` and `end_date` once each directly as string literals at module top level or inside `main()`. When `--target-date` is specified, both dates in the generated file are set to that day.
- Default thresholds and parameters of the backend are published as-is in source code.

The backend requires caller-supplied DuckDB databases, factor files, and run configs; the default database directory is `./data/duckdb/`. VectorBT backtesting, PyTorch DSO/DEAP GP symbolic mining, and public market data extraction require optional extras `backtest`, `mining`, and `markets` respectively. Browser upload and download helper scripts for alignment workflows are not in this repository. Regime research commands are not public.

For data import and multi-market onboarding, see [Local Data Import](DATA_IMPORT.md), [Market Database Guide](MARKET_DATABASE_GUIDE.en.md), [Public Market Databases](PUBLIC_MARKET_DATABASES.en.md), and [Custom Market & Deploy Guide](CUSTOM_MARKET_AND_DEPLOY_GUIDE.en.md). Only reviewed loaders and public data rebuild scripts in `data_pipeline/extractors/public_markets` are retained; private bulk downloaders, login helpers, local JQData SDK, and legacy online adjustment classes are not included in the public release.

## Harness Output Layout

`time-series-analysis` saves each invocation by default under `outputs/agent_harness/time-series-analysis/<run-id>/attempts/<execution-id>/`. `--output-root` changes the root directory, and repeated `run-id`s still create separate attempts. An attempt's `summary.json` is the wrapper summary, while the same-named file in the run directory points to the latest invocation.

Bar evaluation writes by default to `evaluation/` inside the attempt: `per_bar_labels.csv`, `ic_by_horizon.csv`, `quantile_stats.csv`, and `summary.json`. The evaluation `summary.json` is atomically written last as the completion marker for full publication of all four files; on failure, stale CSVs must not be used alone as success evidence. `--output-dir` or `output_dir` in the config can specify the evaluation directory, but cannot overwrite the wrapper summary. See [Time-Series Research Contract](TIME_SERIES_CONTRACT.en.md) for path rules, hashes, and failure contracts, and [Configuration Reference](CONFIG.md) for the teaching CLI's standalone layout.

The public console commands `alphakiln time-series-analysis` and `alphakiln read-bar-evaluations` resolve explicit CLI path flags (`--config`, `--output-dir`, `--output-root`, `--results-db`, `--factor`, `--bars-csv`, `--factors-csv`, `--slot`) and Bar config destination paths (`output_dir`, `results_db`) against the process's current working directory, while config input/resource paths resolve relative to `config_path.parent` first (with a legacy CWD fallback and stderr warning for Bar configs when absent under `config_path.parent`). After writing to the database, query back with the same relative path. Use `--output-root` (or `ALPHAKILN_OUTPUTS_DIR`) to specify the root directory for Harness outputs, temporary files, and caches, defaulting to `outputs/agent_harness` under the current working directory. `--overwrite` is required when an explicit evaluation directory already exists.

Minute evaluation reads version metadata from the code root's own Git metadata. When Git metadata is unavailable, it falls back in order to `QUANTATION_CODE_VERSION`, the installed `alphakiln` distribution version, or `unknown`. Check the source used via `result_identity.code_version_source`.

The JoinQuant runtime toolchain retains `JQFactorAdapter`, the single-file builder, and shared factor execution, price PIT, and signal calculation modules. Runtime execution can invoke JoinQuant APIs; local bundling requires no network access. The base mapping includes only raw public field names without personal money-flow derived parameters. See [JoinQuant Runtime Toolchain](JOINQUANT.md).
