# Changelog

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
