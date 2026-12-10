# Time-Series Research Contract

English · [简体中文](TIME_SERIES_CONTRACT.md)

This document is the overview entry point for minute-level and daily time-series research contracts, covering standard Bar/factor schemas, UTC timelines, DuckDB storage, continuous futures, FactorBase dual-mode integration, the `bar_evaluation.v2` evaluation CLI, and `bar_evaluation_*` results ingestion. Global invariants: `timestamp_utc` always denotes **Bar start time** (explicit UTC timezone); storage is DuckDB-only with zero SQLite introduced; and every evaluation entry point explicitly declares `analysis_mode` (`time_series` or `cross_sectional`). Detailed specifications are split by topic under [`docs/time_series_contract/`](time_series_contract/).

## Topic Navigation

| Topic Sub-Document | Covered Sections and Core Contracts |
| --- | --- |
| [Bar Data, DuckDB Minute Ingestion, and Forward Labels](time_series_contract/bar_data_and_storage.en.md) | [Bars, Factor Values, and Timestamps](time_series_contract/bar_data_and_storage.en.md#bars-factor-values-and-timestamps), [Table-Level Validation](time_series_contract/bar_data_and_storage.en.md#table-level-validation), [Standard CSV, Views, and Bar Availability](time_series_contract/bar_data_and_storage.en.md#standard-csv-views-and-bar-availability), [DuckDB Minute Data Ingestion (Stage 5.1)](time_series_contract/bar_data_and_storage.en.md#duckdb-minute-data-ingestion-stage-51), [Stage 6.2 Frequency Catalog & Quality](time_series_contract/bar_data_and_storage.en.md#stage-62-frequency-catalog-direct-reads-offline-derivation-and-quality), [Market Database Calendars & Availability](time_series_contract/bar_data_and_storage.en.md#market-database-calendars-and-data-availability), [Exclusion Reasons and Fixed Priority](time_series_contract/bar_data_and_storage.en.md#exclusion-reasons-and-fixed-priority), [Label Records and Units](time_series_contract/bar_data_and_storage.en.md#label-records-and-units), [Bar-Level Forward Labeling](time_series_contract/bar_data_and_storage.en.md#bar-level-forward-labeling) |
| [Continuous Futures Rolls and Minute Factor Storage (Option B)](time_series_contract/futures_and_factor_values.en.md) | [Stage 6.4b Domestic Futures Bucketing](time_series_contract/futures_and_factor_values.en.md#stage-64b-domestic-futures-bucketing-recommendation-and-local-verification), [Stage 6.4a Continuous Contracts](time_series_contract/futures_and_factor_values.en.md#stage-64a-domestic-futures-continuous-contracts), [Stage 6.5b Minute Factor Storage (`market_factor_values`)](time_series_contract/futures_and_factor_values.en.md#stage-65b-minute-factor-value-storage-market_factor_values-option-b), [MarketSlot and Factor Value Store](time_series_contract/futures_and_factor_values.en.md#marketslot-and-factor-value-store) |
| [FactorBase Dual-Mode Integration & Extension Boundaries](time_series_contract/factor_base_and_pit.en.md) | [FactorBase Dual-Mode Integration (Stage 5.2)](time_series_contract/factor_base_and_pit.en.md#factorbase-dual-mode-integration-stage-52), [From Option B to Deployment Outputs](time_series_contract/factor_base_and_pit.en.md#from-option-b-to-deployment-outputs), [Extension Boundaries for Mining, Synthesis, and Training](time_series_contract/factor_base_and_pit.en.md#extension-boundaries-for-future-mining-synthesis-and-training) |
| [Bar Evaluation CLI, Artifact Contracts, and Results Ingestion](time_series_contract/evaluation_cli_and_results_db.en.md) | [Bar-Level Evaluation and CLI](time_series_contract/evaluation_cli_and_results_db.en.md#bar-level-evaluation-and-cli), [In-Depth Time-Series Diagnostics Report](time_series_contract/evaluation_cli_and_results_db.en.md#in-depth-time-series-diagnostics-report), [Unified Engine Parameters](time_series_contract/evaluation_cli_and_results_db.en.md#unified-engine-parameters), [`bar_evaluation.v2` Artifact Contract](time_series_contract/evaluation_cli_and_results_db.en.md#bar_evaluationv2-artifact-contract), [TrialLedger Candidate Registration](time_series_contract/evaluation_cli_and_results_db.en.md#trialledger-candidate-registration-and-adjustment), [Identity Binding](time_series_contract/evaluation_cli_and_results_db.en.md#identity-binding), [Stage 6.6 Bar Evaluation Ingestion (`bar_evaluation_*`)](time_series_contract/evaluation_cli_and_results_db.en.md#stage-66-bar-evaluation-ingestion-bar_evaluation_---results-db-read-only-query--monitoring), [Explicit Migration of Legacy v1 DuckDB](time_series_contract/evaluation_cli_and_results_db.en.md#explicit-migration-of-legacy-v1-duckdb) |

## Legacy and New Module Boundaries

`AlphalensRunner`, `TimeSeriesEvaluator`, and `BarCrossSectionalEvaluator` are compatibility entry points to the [Unified Evaluation Engine](EVALUATION_ENGINE.en.md). `ForwardReturnsCalculator` selects the daily close-to-close convention in the unified label layer, while Bars use the open-to-close convention. Equity daily `TradingCalendar` preserves its existing interface and frozen fingerprint; see [Trading Calendar](TRADING_CALENDAR.en.md). Evaluation entry points specify `analysis_mode` explicitly. Time-series studies compute IC along time per asset, while cross-sectional studies compute IC across assets at the same signal timestamp.

## Verification

`tests/test_time_series_contracts.py` validates inputs, sorting, duplicate-key diagnostics, all 32 exclusion-reason combinations, label timestamps, percentage units, and identity stability. CSV reading and labeling are covered by `tests/test_time_series_csv_reader.py` and `tests/test_bar_return_labeler.py`, respectively. Dual-mode CLI synthetic demos and failure retries are in `tests/test_time_series_cli_end_to_end.py`. Ingestion, legacy DB migration, and calibration-gate round-trips are in `tests/test_bar_evaluation_store.py`. Frozen synthetic datasets are documented in `tests/fixtures/time_series/README.md`.

## Acceptance Test Checklist

The tests below reside in `tests/test_time_series_acceptance.py` and invoke target capabilities solely through `tests/time_series_acceptance_support.py`. All 19 Stage 2 cases, 14 Stage 3 cases, and 2 Stage 4 cases are wired up with `xfail` removed and pass genuinely. Hand-calculated expectations live in `tests/fixtures/time_series/expected_*.json` and were frozen after acceptance of this stage; Stages 2–4 only wired adapter layers and removed markers—expectations must not be modified without Owner's approval.

| Test Name (Parametrized Scenarios) | Scenario | Stage | Current Status |
|---|---|---|---|
| `test_session_membership` (9 cases) | RTH open/close, ETH maintenance break, and 23:00 next trading day | 2 | passed |
| `test_expected_bar_grid` (4 cases) | Half-open sub-windows, RTH open, ETH maintenance with no expected Bar | 2 | passed |
| `test_eth_rth_view` (2 cases) | ETH/RTH candidate sets for identical input | 2 | passed |
| `test_csv_duplicate_keys` (2 cases) | Bar and factor duplicate keys must be rejected | 2 | passed |
| `test_csv_unsorted_matches_sorted` (2 cases) | Unsorted Bar and factor inputs stably sort, matching column values and UTC parsing | 2 | passed |
| `test_label_scenarios[valid_five-RTH]` | 101→106, five Bars, percent return, and actual exit time | 3 | passed |
| `test_label_scenarios[rth_boundary-RTH]` | Crossing 21:00 RTH close | 3 | passed |
| `test_label_scenarios[eth_boundary-ETH]` | Crossing 22:00–23:00 maintenance break | 3 | passed |
| `test_label_scenarios[missing_bar-RTH]` | Missing one Bar in session; no padding, shortening, or carry-forward | 3 | passed |
| `test_label_scenarios[invalid_zero-RTH/invalid_nan-RTH]` (2 cases) | Intermediate Bar close in holding period is 0 or NaN | 3 | passed |
| `test_label_scenarios[insufficient_history-RTH]` | Last four signals all exceed coverage end | 3 | passed |
| `test_label_scenarios[factor_nan-RTH/factor_absent-RTH]` (2 cases) | Prices complete while factor is NaN or row absent | 3 | passed |
| `test_label_scenarios[factor_and_gap-RTH]` | Missing factor concurrent with missing Bar; records only `factor_missing` | 3 | passed |
| `test_label_scenarios[tail_and_boundary-ETH]` | Insufficient tail concurrent with cross-session; records only `insufficient_history` | 3 | passed |
| `test_label_scenarios[view_difference-ETH/view_difference-RTH]` (2 cases) | 14:27 signal valid in ETH and absent from RTH long table | 3 | passed |
| `test_unsorted_labels_match_sorted` | Unsorted input labels match sorted input row-by-row | 3 | passed |
| `test_end_to_end_counts` (2 cases) | Same fixture yields 4 valid / 5 excluded in ETH, 1 valid / 5 excluded in RTH | 4 | passed |

Total 35 parametrized acceptance cases: 35 passed, 0 xfailed (19 in Stage 2, 14 in Stage 3, 2 in Stage 4). The 57 fixture self-check cases in `tests/test_time_series_fixtures.py` must now pass without `xfail`; they verify the `SYNTHETIC` identity, all 29 `LabelRecord` rows, hand-calculated returns, primary-reason priority, and raw anomaly evidence. Acceptance uses synthetic quotes and an explicitly covered PMC calendar; Stage 4 implemented dual-mode evaluation and CLI while keeping existing daily cross-sectional modules independent.
