# Changelog

## Unreleased

### Added & Changed

- Return-based sample weights now respect empty top and full bottom quantiles. Active softmax weighting requires a finite positive temperature even on singleton dates.
- The CLI and MCP now validate wait times for local daily and time-series analyses and accept unused remote options even when remote execution is disabled.

- **Precise Output-Path Protection & `dir_fd` Hardening (`utils/protected_paths.py`)**:
  - Replaced coarse external volume blocking across `backtest`, `deploy`, `gates`, `_mcp_worker`, `jq_cloud/compiler.py`, and `neutralization_backfill.py` with exact-root protection (`/` and external volume mount roots) paired with bidirectional read-only overlap protection for repository assets, `QUANT_DATA_BINDINGS` DBs + sidecars, per-run inputs, and `QUANT_PROTECTED_READONLY_ROOTS` (with backward-compatible `QUANT_PROTECTED_ROOTS`).
  - Upgraded `launcher.py`, `snapshot.py`, `targets/signal_export/exporter.py`, and `targets/jq_cloud/compiler.py` to anchored `dir_fd` (`O_DIRECTORY | O_NOFOLLOW`) preflight, FIFO-safe regular-file reads, full snapshot content verification, mode-preserving rollbacks, and inode-bound cleanup.
- **Causal L2 Sizing & Configurable Regular-Order Stress Slippage (`crypto_perp_native` & `importer.py`)**:
  - Eliminated `bars.open` lookahead in `crypto_perp_native` `l2_orderbook` mode via causal `L2OrderbookStream.top_of_book` sizing (`backtest.l2_reference_price ∈ {"bbo_directional", "mid"}`, default `"bbo_directional"`) and aligned `importer.py` I5 reference pricing.
  - Added `backtest.slippage_overrides` (`(contract_id, side) > contract_id > slippage_rate`) stacked on top of L2 VWAP for regular strategy fills only (exempt on `liq-close-*` liquidation fills; `costs.slippage` remains memo-only without double deduction) with bidirectional `importer.py` VWAP verification and `run_key` hashing.
- **Shared Whitelisted Strategy Loader (`tools/backtest_backends/strategy_loader.py`)**:
  - Extracted cross-engine whitelisted strategy loading shared by `nautilus` and `crypto_perp_native` using pure lexical normalization, anchored `dir_fd` walks, verified-bytes execution via `importlib.util.spec_from_file_location`, operator-only authorization (`ALPHAKILN_STRATEGY_ROOTS`), narrow-only `backtest.allowed_strategy_roots`, hard-disabled external loading in MCP (`tools/_mcp_worker.py`), and path/diagnostics redaction.
- **Event-Driven `crypto_perp_native --strategy-ref` Kernel & Synthetic Reference Strategy**:
  - Added synchronous read-only `CryptoPerpStrategy` / `PerpContext` (`tools/backtest_backends/crypto_perp_native/strategy.py`), `pit_events` causal delivery, `schedule_timer`, optional level-capped IOC `limit_price`, shared-position liquidation boundaries (fail-closed per-group `analyze_drop_top_k` on ungrouped shared liquidation), and explicit `status="not_applicable"` I5 weight reconciliation (rejecting `gate.max_abs_weight_deviation` at preflight).
  - Added the built-in synthetic multi-event perpetual hedge reference strategy `MultiEventHedgeStrategy` (`tools/backtest_backends/crypto_perp_native/strategies/multi_event_hedge.py`) with full-chain synthetic E2E coverage (multi-capital `run_capital_batch`, standalone multi-venue `venue_capitals` isolation, 3-event shared-hedge collision, online `-35%` L2 fill-price stop-loss, 168h expiry timers, liquidation/stop-loss race, and `analyze_drop_top_k` true counterfactual rerun parity in `tests/test_crypto_perp_event_strategy_e2e.py`).

## v0.7.0

Released 2026-12-24.

### Breaking Changes

- **`execution_record.v1` Retired (Fail-Closed) & Upgraded to 5-Table `execution_record.v2`**: `execution_record.v1` is retired without backward compatibility; reading or importing `v1` artifacts (or `v2` directories missing `cashflows.parquet`) now raises `RetiredExecutionRecordError` (`utils/contracts/execution_record.py`). All internal writers now emit 5-table `execution_record.v2` (`fills`, `daily_positions`, `equity`, `costs`, `cashflows`, plus optional `periods_per_year` and `calendar_id` in `record.json`). See the migration guide in [docs/CUSTOM_MARKET_AND_DEPLOY_GUIDE.md](docs/CUSTOM_MARKET_AND_DEPLOY_GUIDE.md).
- **`slots/cn_futures/rules.py` Removed & Replaced by `utils/contracts/execution_rules.py`**: Execution rules migrated to generic Pydantic v2 `execution_rules.v1` across 5 orthogonal capability axes (`fee_model`, `margin_model`, `carry_model`, `price_limit_model`, `fill_model`), eliminating hardcoded regex root inference by default (`product_root_inference: none`). Legacy `cn_futures_rules.v1` YAML files remain temporarily loadable through a thin compatibility shim that emits `DeprecationWarning`.

### Added & Changed

- **Dual-Track Backtest Backends (Plan A1)**:
  - De-hardcoded the isolated `nautilus_trader==1.231.0` backend (`tools/backtest_backends/nautilus/`) to support CN futures (`FuturesContract`), CME futures, crypto spot (`CurrencyPair`), crypto dated delivery futures (`CryptoFuture` with fractional `qty_step`), equities (`Equity`), cross-exchange multi-venue execution, and streaming L2 orderbook matching.
  - Added the deterministic USDT-margined linear perpetual engine `crypto_perp_native` (`tools/backtest_backends/crypto_perp_native/engine.py`) supporting 1h/4h/8h mark-price funding, isolated/cross mark-price MMR liquidation, streaming L2 book sweeps, and multi-venue capital isolation (`venue_capitals`).
  - Added 3-tier deterministic backend routing in `tools/agent_harness/handlers/backtest.py` with fail-closed capability checks and explicit fail-closed reservations for `inverse_perp` (`pnl_model="inverse"`), `option`, and external-import-only DeFi workflows.
- **Ledger Reconciliation & Auxiliary Snapshot PIT Contracts**:
  - Updated `tools/backtest_backends/importer.py` cash conservation to stop double-deducting `costs.slippage` (memo column only), enforce mutual exclusivity between `costs.other` and `cashflows` per session, accumulate equity via `math.fsum` with ULP-based balance tolerances, verify bidirectional funding/liquidation cashflows, enforce causal `bar_open`/`bar_close`/`l2_orderbook` fill clocks, and align midnight `[00:00, next 00:00)` half-open session ownership.
  - Added 4 optional auxiliary snapshot roles (`funding_rates`, `mark_and_index_bars`, `orderbook_l2`, `pit_events`) with nanosecond UTC `available_at_utc` PIT cutoffs and lossless `int64`-nanosecond streaming L2 external sorting in `tools/backtest_backends/snapshot.py`.
- **Calendars, Dynamic Annualization & Fractional Sizing**:
  - Added built-in 24/7 UTC calendars `UTC_24X7` and `BINANCE_UTC` (`calendar_source: builtin`) and `calendar_annual_sessions()` (`365.0` for 7-day calendars, `252.0` for `<= 5`-day calendars) in `utils/session_calendar.py`, propagated through `SlotDataProvider.annualization_spec()`, `execution_record/metrics.py`, `portfolio_analysis.py`, and the dashboard.
  - Expanded `MarketDbProfile.currency` to `^[A-Z]{3,8}$` (`USDT`, `USDC`, etc.), generalized `InstrumentSpec` to fractional `Decimal` `qty_step` / `min_qty` / `min_notional` (`quantize_order_qty`), and fixed `signal_export.v2` instrument regex handling for digit-free crypto tickers.
- **Portfolio Post-Processing & Multi-Capital Batching**:
  - Added `backtest_and_analysis/execution_record/portfolio_analysis.py` with event-level `analyze_drop_top_k()` (distinguishing post-hoc `attribution` from independently re-simulated `counterfactual_rerun`) and `compute_delta_sharpe()` on a single frozen declarative calendar axis.
  - Added `tools/agent_harness/handlers/backtest_batch.py` (`run_capital_batch`) to run independent per-capital backtests without linear equity scaling.
- **Synthetic 8-Core-Market Configs & E2E Matrix**:
  - Added pure synthetic market configuration packages `config/markets/cme_futures/`, `config/markets/crypto_binance_um_perp/`, and `config/markets/crypto_multi_venue/`, plus full-matrix E2E regression covering all 8 core markets, 3 fail-closed reservations, and quantitative invariants `I1`–`I7` in `tests/test_all_markets_e2e.py`.

Try the offline demos from the [Quickstart](README.md#60-second-quickstart) or [share feedback](https://github.com/GSX-Eis/alphakiln/issues/new/choose) with synthetic or sanitized examples.

## v0.6.0

Released 2026-12-22.

- **YAML Configuration System**: Moved hand-maintained configuration to strict YAML validated by Pydantic v2 schemas (`utils/config/`), with `extends` composition, duplicate-key and timestamp rejection, `canonical_hash` identities, and config tree linting. Market packages now live under `config/markets/<market>/` (`database.yaml`, `calendar.yaml`, `data_access.yaml`, `universes.yaml`, `rules.yaml`, `slots/*.yaml`) with shared calendar overrides in `config/markets/_shared/calendar_overrides.yaml`; evaluation defaults and gate profiles, symbolic mining templates, synthesis presets, signal export defaults and Harness runtime settings moved to `config/evaluation/`, `config/factors/mining/`, `config/synthesis/presets/`, `config/targets/signal_export/` and `config/runtime/`. Factor data requirements are now declared in `config/factors/requirements.yaml`.
- **External Backtest Backends & `execution_record.v1`**: Added the `execution_record.v1` contract (`utils/contracts/execution_record.py`) and shared record metrics (`backtest_and_analysis/execution_record/`), the `backtest` and `backend-env` Harness commands (`tools/agent_harness/handlers/backtest.py`), a static backend registry with lockfile-hashed isolated environments and a subprocess job launcher (`tools/backtest_backends/`), an optional NautilusTrader runner for CN futures, and shared CN futures execution rules for fees, price limits, margin and session grids (`slots/cn_futures/rules.py`, `config/markets/cn_futures/rules.yaml`).
- **Single-Factor 4-Mode Neutralization & Instant TearSheet Switching**: Added `raw`, `industry`, `market_cap` and `both` neutralization variants computed in one pass from shared exposures (`factor_synthesis/core/single_factor_neutralization.py`), the zero-recompute `backfill-bar-neutralization` command (`tools/agent_harness/neutralization_backfill.py`), 4-mode evaluation storage with legacy result-store compatibility, and a dashboard TearSheet strip that switches between prefetched variants without a new request and overlays the four IC curves (`tools/dashboard/`).
- **PIT Neutralization & Wide-Panel Speedups**: Neutralization now winsorizes before point-in-time regression (including MAD winsorization), samples each date against its own PIT pool, supports a configurable `min_stocks` threshold, and uses vectorized FWL market-feature neutralization; daily wide panels align to the Slot calendar with a pool tradability mask and shared batch field loading.
- **Unified Rebalance Plan & Signal Export Verification**: Added an opt-in unified rebalance plan shared by labels, the main simulation and the zero-cost benchmark (`factor_synthesis/orchestration/rebalance_plan.py`), `signal_export.v2` with concrete futures contracts, spread legs and market identity, and layered (L1-L4) signal export verification reports (`targets/signal_export/`).
- **MCP Pydantic v2 Contracts**: The five MCP-exposed Harness commands now validate inputs against Pydantic v2 contracts with exported JSON Schemas (`tools/agent_harness/contracts.py`, `tools/mcp_server.py`).
- **Fixes**: VectorBT Sharpe, Calmar and Sortino distinguish valid zero, undefined, insufficient-sample and error states; cached backtest records bind to the config digest; weighted-sum synthesis keeps its small-sample standardization; forward-fill state no longer depends on `data_start_date`; and JoinQuant export rewrites PEP 604 annotations for the cloud runtime.

Try the offline demos from the [Quickstart](README.md#60-second-quickstart) or [share feedback](https://github.com/GSX-Eis/alphakiln/issues/new/choose) with synthetic or sanitized examples.

## v0.5.0

Released 2026-12-16.

- **Evaluation Gates v2 (`gate_request.v2`)**: Added the generic configurable gate protocol (`backtest_and_analysis/evaluation/gates/generic.py`), named profile schema validation (`profiles.py`), read-only `max_pool_correlation` redundancy checks (`correlation.py`), and `EXIT_INDETERMINATE = 5` across `tools/agent_harness/handlers/gates.py`, `tools/agent_harness/runner.py`, and `docs/EVAL_POLICY.md`.
- **Mid-Sample Calibration & Inference Hardening**: Added the `cs_hac_adaptive_v1` `T=2048` mid-sample calibration domain (`backtest_and_analysis/evaluation/calibration_data/cs_hac_adaptive_v1_mid_sample.json`, `calibration.py`), replay-safe interval validation (`utils/bar_evaluation/interval_validation.py`, `replay_guards.py`), and session-calendar isolation for cross-sectional split windows (`backtest_and_analysis/evaluation/split.py`, `cross_section.py`, `time_series.py`).
- **Descriptive Portfolio Metrics & DuckDB Storage**: Added descriptive portfolio metrics (`backtest_and_analysis/evaluation/portfolio_metrics.py`) with backward-compatible `bar_evaluation_portfolio_metrics` validation, ingestion, and read-only queries (`utils/bar_evaluation/portfolio_validation.py`, `schema.py`, `ingest.py`, `query.py`, `readonly_facade.py`).
- **Daily Cross-Sectional Spearman & `--results-db` Inference Passthrough**: Added the shared daily cross-sectional Spearman backend (`backtest_and_analysis/evaluation/daily_spearman.py`, `docs/DASHBOARD_CORRELATION_METHODOLOGY.md`) and inference option passthrough for `single-factor-analysis --results-db` (`tools/agent_harness/time_series_analysis.py`, `docs/time_series_contract/evaluation_cli_and_results_db.md`).
- **Factor Framework Contracts & Managed Data Flow**: Added declarative rebalance-pool execution contracts (`_get_rebalance_pool_spec` / `validate_rebalance_pool_spec` in `utils/factor_core/execution.py`), `managed_output`-backed PIT chunk replay (`utils/pit_replay.py`, `utils/contracts/execution_result.py`), and `causal_gate.py` / `causal_gate_cache.py` enhancements.
- **Dashboard Redesign**: Added bilingual EN/ZH UI switching, collapsible filter sidebar with Saved Views and `rank_ic_min`/`rank_ic_max`/`anomaly_only` filters, interactive Rank IC distribution histogram, quick-overview factor drawer, multi-factor batch comparison, Correlation & Cluster Map view, and Tear Sheet calibration reasons & descriptive portfolio metrics (`tools/dashboard/app.py`, `data_adapter.py`, `analytics.py`, `tools/dashboard/static/`).
- **Bilingual README & Dashboard Showcase**: Refreshed `README.md` and `README.zh-CN.md` with dedicated Dashboard sections and bilingual screenshots (`docs/assets/dashboard-factor-space.png`, `docs/assets/dashboard-factor-space-zh.png`, `docs/assets/screening-proof.png`, `docs/assets/screening-proof-zh.png`).

Try the offline demos from the [Quickstart](README.md#60-second-quickstart) or [share feedback](https://github.com/GSX-Eis/alphakiln/issues/new/choose) with synthetic or sanitized examples.

## v0.4.1

Released 2026-12-10.

- **Modular Analysis Runner**: Refactored `run_analysis_main.py` into focused `backtest_and_analysis/analysis_runner/` modules while preserving public entry points and behavior.
- **17-Tool MCP & Persistent Worker**: Expanded `tools/mcp_server.py` from 12 to 17 tools (adding `run_factor_synthesis`, `export_strategy`, `manage_market_db`, `verify_factor_causality`, and `evaluate_gate`), backed by a persistent in-process worker (`tools/_mcp_worker.py`) with fail-closed input caching, bounded path resolution, and `[dev,mcp]` optional-extra handling in `tests/test_public_mcp.py`.
- **Python 3.13, NumPy 2.x & Native Windows Support**: Relaxed dependency constraints to `requires-python = ">=3.11,<3.14"` and `numpy<3` (keeping `[qlib]` on `<3.13` and `numpy<2`), added native `windows-latest` CI coverage, and handled Windows `errno.EINVAL` broken-pipe flushes cleanly in `tools/demo_cli.py`.
- **Unified CLI Output & Path Contracts**: Aligned Daily and Bar CLI envelope and relative-path contracts across `tools/demo_cli.py` and `skills/factor-research/references/cli_contract.md`, and removed the `--harness-root` CLI option from `alphakiln dashboard` to stay aligned with `tools.dashboard.cli`.
- **Documentation & Subcommand Synchronization**: Split oversized English and Chinese contract docs (`docs/TIME_SERIES_CONTRACT*.md`, `docs/EVALUATION_ENGINE*.md`) into topic-focused references and synchronized CLI command counts across `README.md` and `README.zh-CN.md`.
- **Synthesis, Causal Warmup & Dashboard Fixes**: Updated LightGBM 4.7+ callback compatibility with deterministic rank tie-breaking in `factor_synthesis/`, added causal warmup stability and `FactorBase` improvements, and hardened `tools/dashboard/` startup stability.

Try the offline demos from the [Quickstart](README.md#60-second-quickstart) or [share feedback](https://github.com/GSX-Eis/alphakiln/issues/new/choose) with synthetic or sanitized examples.

## v0.4.0

- **Causal Gate v2 & Fail-Closed Judgment Cache**: Replaced redundant $O(T^2)$ per-date PIT replays in `backtest_and_analysis/evaluation/causal_gate.py` with constant-factor single-anchor verification and sampled PIT scale-invariance checks (`causal_fast_path_gate.v2`), paired with source/contract-fingerprinted disk caching (`backtest_and_analysis/evaluation/causal_gate_cache.py`).
- **`FactorContract` & One-Pass PIT Execution**: Added `utils/contracts/factor_contract.py` (`lookback_sessions`, `price_scale_invariant`, `required_fields`, `required_tables`) and routed scale-invariant causal factors to single-pass PIT evaluation (`one_pass`) while supporting windowed and same-anchor segmented PIT replay (`utils/pit_replay.py`, `factor-v5` cache keys).
- **Batch Single-Factor Pipeline Speedup**: Added read-only batch-shared market/price/returns preloading (`utils/batch_shared_data.py`), process-parallel batch execution (`run_analysis_main.py`), vectorized Scheme B calendar validation and compact identity ledgers (`utils/market_factor/`), and DuckDB cross-platform locking (`utils/duckdb_lock.py`).
- **Vectorized Factor Synthesis & Backtest**: Eliminated DataFrame `attrs` deepcopy overhead, vectorized cross-sectional feature preprocessing, added run-scoped wide-panel caching with backtest reuse, switched synthesis evaluation to the unified evaluation engine (`backtest_and_analysis/evaluation/`), and vectorized equity/futures scoring and tradability masks (`factor_synthesis/vectorbt_adapter/equity_runner/vectorized_scoring.py`).
- **Evaluation Gates, Large-Sample HAC & Packaging Hardening**: Added supplementary `gate-evaluate` checks (`backtest_and_analysis/evaluation/gates/`, `tools/agent_harness/handlers/gates.py`), large-sample HAC `alpha=0.01` calibration manifest, `[legacy-viz]` optional extra split, and explicit CLI/MCP remote-disabled guards.

Try the offline demos from the [Quickstart](README.md#60-second-quickstart) or [share feedback](https://github.com/GSX-Eis/alphakiln/issues/new/choose) with synthetic or sanitized examples.

## v0.3.1

- Colab remote execution (`--executor colab`): added optional `--executor {local,colab}` support to `single-factor-analysis` and `time-series-analysis` in both `alphakiln` CLI (`alphakiln remote status|collect|cancel`) and `alphakiln-mcp` (`get_remote_job_status`, `collect_remote_job`, `cancel_remote_job`), backed by `tools/remote/colab_worker.ipynb` with Drive lease coordination and deterministic snapshot import/export while keeping default `--executor local` unchanged.
- Empirical calibration manifests and replay compatibility: decoupled generalized and large-sample adaptive HAC and block-bootstrap calibration manifests (`backtest_and_analysis/evaluation/calibration_data/`) with preserved historical SHA replay compatibility.
- Factor spanning regression and academic examples: added `evaluate_spanning_regression` (`backtest_and_analysis/evaluation/spanning.py`) alongside offline examples for Fama-MacBeth cross-sectional regressions (`examples/fama_macbeth_cross_section.py`) and directional classification metrics (`examples/directional_classification_metrics.py`).
- Embedded offline AlphaKiln Dashboard: added a read-only FastAPI + static SPA dashboard (`tools/dashboard`, launched via `alphakiln dashboard` with `--check-only` / `--dry-run`) under the `[viz]` extra with zero external CDN or telemetry requests.

Try the offline demos from the [Quickstart](README.md#60-second-quickstart) or [share feedback](https://github.com/GSX-Eis/alphakiln/issues/new/choose) with synthetic or sanitized examples.

## v0.3.0

- Brand & package rename: renamed the public project and distribution from **JQ Factor Lab** (`jq-factor-lab`, `GSX-Eis/jq-factor-lab`) to **AlphaKiln** (`alphakiln`, `GSX-Eis/alphakiln`), introducing `alphakiln` and `alphakiln-mcp` as primary entry points while preserving legacy CLI/MCP compatibility aliases.
- Causal gate diagnostics and cross-sectional inference: aligned `CausalFastPathGateError` exit code to `4` with structured `causal_gate` diagnostics, and added per-period `causal_gate`, cross-sectional Adaptive HAC (`nw94_prewhitened`), and Holm multiple-testing p-values to `single-factor-analysis`.
- MCP protocol compliance: set `isError=True` on failed tool invocations while preserving structured JSON error payloads, and updated all 9 MCP tool annotations to `destructiveHint=False` (`read_bar_evaluations` remains `readOnlyHint=True`).
- Modular architecture and numerical stability: decoupled shared contracts in `utils/contracts/`, extracted shared factor primitives (`factors/_shared/`) with numerically stable `ts_zscore`, verified zero cross-package circular imports with sub-second architecture boundary guards, and simplified public export transform rules.
- Public market loaders and offline documentation: added AKShare `index_spot_sw` / `index_realtime_sw` fallback compatibility (`akshare>=1.14,<2`), routed Kenneth French database build progress logs strictly to `stderr`, clarified 100% local offline / zero-telemetry positioning and ecosystem complementarity in the READMEs, and removed stale `reports/` archive references from public documentation.

Try the offline demos from the [Quickstart](README.md#60-second-quickstart) or [share feedback](https://github.com/GSX-Eis/alphakiln/issues/new/choose) with synthetic or sanitized examples.

## v0.2.0

- Unified execution scheduling and causal gates: aligned `ExecutionScheduler` cadence, added a point-in-time replay fast path and declarative data-slot query pushdown, tightened Parquet as-of precision, and enforced strict causal fast-path gate diagnostics across the CLI and MCP server.
- Futures execution and synthesis-replay parity: added single-account futures contract execution with margin-rate liquidity caps, unified LASSO missing-sample and intercept scoring parity with bundle replay, enforced capacity parity guards, and kept regime-bounded weights within verified contracts.
- Market data normalization and validation: unified intraday turnover units and paused-bar turnover normalization, enforced DuckDB path market-identity validation in [the local workflow](docs/LOCAL_WORKFLOW.md) and [data import guide](docs/DATA_IMPORT.md), and added declarative slot `--dry-run` parity verification.
- Agent Harness and framework reliability: added content-level result assertions (`tools/agent_harness/result_content.py`), deterministic experiment identity hashing, caller-relative public CLI path resolution, and sharded public CI checks.

Try the offline demos from the [Quickstart](README.md#60-second-quickstart) or [share feedback](https://github.com/GSX-Eis/alphakiln/issues/new/choose) with synthetic or sanitized examples.

## v0.1.0

- The unified evaluation engine supports multi-asset daily cross-sections and single-instrument minute/Bar time series. The Bar CLI emits `diagnostics_report` with sample counts, Spearman IC and reasons for undefined metrics, and can store and query evaluations in DuckDB.
- Trading calendars cover XSHG, CME and NYSE via pandas-market-calendars. The [calendar guide](docs/TRADING_CALENDAR.md) describes session alignment and verification.
- The public CLI ships two offline synthetic demos for the daily and Bar workflows. Python 3.11 and 3.12 use a lean core install, with development and research dependencies available as extras.
- The [English Quickstart](README.md), [简体中文快速开始](README.zh-CN.md), and [AGENTS.md](AGENTS.md) / [CLAUDE.md](CLAUDE.md) show how to screen a factor, read structured metrics and state a reproducible screening decision.
- GitHub Actions runs the public test suite, builds and checks the source distribution and wheel, and smoke-tests the installed wheel on both supported Python versions.
- Local research uses the documented [CSV, Parquet and DuckDB contracts](docs/DATA_IMPORT.md). The [JoinQuant builder](docs/JOINQUANT.md) packages a strategy for offline use. Real market data, trained models, automated login or upload, and cloud or live trading validation are outside this release.

Both READMEs show the version from the public main branch. After the first PyPI release, switch the version badges to `img.shields.io/pypi/v/alphakiln`.

The distributions include the Apache 2.0 license and attribution notice.

Try the offline demos from the [Quickstart](README.md#60-second-quickstart), then [share feedback](https://github.com/GSX-Eis/alphakiln/issues/new/choose). The issue chooser has forms for bug reports, market calendar and data contract requests, and AI factor research showcases. Use synthetic or sanitized examples and keep real market data and credentials out of public issues.
