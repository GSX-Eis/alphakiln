# FactorBase Dual-Mode Integration, PIT Adjustment, and Time-Series Extension Contracts

English · [简体中文](factor_base_and_pit.md)

> Main contract: [Time-Series Research Contract Overview](../TIME_SERIES_CONTRACT.en.md) · Related topics: [Bar Data & Forward Labels](bar_data_and_storage.en.md) · [Continuous Futures & Option B Factor Values](futures_and_factor_values.en.md) · [Bar Evaluation CLI & Results DB](evaluation_cli_and_results_db.en.md)

## FactorBase Dual-Mode Integration (Stage 5.2)

Stage 6.3 syntax routing is decided solely by `FactorFrequencyRoute.resolve`, with parsing exclusively from `Frequency.parse`; `data_frequency` always preserves the caller's original string. Construction does not trigger price reads.

| Syntax Category | Examples | Construction / Cloud | Local Read |
| --- | --- | --- | --- |
| canonical minute | `1min/5min/15min/30min/60min` | Must specify `analysis_mode` explicitly; does not load local config | `BarSource`, UTC Bar + Session grid |
| canonical session | `1d` | Must specify `analysis_mode` explicitly | `BarSource` session panel, preserving Stage 5 daily/PIT compute output |
| legacy | `daily/1m/5m/15m/30m/60m/1h` | Does not error on frequency check; cloud legacy syntax unchanged | `BarSource` catalog resolution, preserving legacy panel columns, SQL, timezone, PIT, and cache |
| legacy explicit-mode special case | `5m` + `analysis_mode` | New Bar interface | Same grid path as canonical `5min` |
| invalid | `5M/None/""/2min` | Construction preserves original value without early rejection | Raises `ValueError` containing `frequency` on read |

`1h` is legacy, and `30min` is canonical; mode cannot be inferred from asset count. `DataAccessConfig.price(frequency)` externally still accepts only legacy keys from config without expanding aliases. FactorBase price reads enter the unified source boundary via `BarSource.read_panel` (compatibility panel) or `BarSource.read` (minute grid), with no read-time aggregation or finer-frequency fallback. `read_panel` delegates to the original adapter's SQL/Parquet/cache queries and checks registered quality on every read. Stage 5 `market_bars` snapshots may be edited independently of new tables; when FactorBase explicitly sets `legacy_snapshot=True`, it checks per instrument whether the target canonical frequency actually has snapshot rows and ensures the catalog entry is not `derived`. Only matching instruments read the snapshot; derived tables, instruments without snapshot rows, and cases with only legacy alias rows still read canonical per-frequency tables directly via the catalog. When merging mixed sources, each instrument retains its original coverage and calendar attributes. Ordinary `BarSource` calls never enable this compatibility option and never bypass the error for futures missing a bucketing strategy.

Non-Parquet panel reads verify that configured physical tables exist and query the in-DB catalog; legacy table names in config do not shadow newly imported same-frequency tables. Parquet datasets continue reading per config and original adapter source policy. Panel reads validate dates and columns first; catalog Bar projections retain the borrowed panel's key-field exclusion and deduplication rules. Empty pools return a properly date-typed empty panel, and missing connections raise a connection error mentioning `frequency`. Minute money normalization maps `Frequency` kind/minutes to frequencies supported by legacy PIT helpers, preserving explicit paused/zero-amount semantics; `utils/pit.py` and frozen cloud inputs are unchanged.

Legacy daily cache source identity records one strict equivalence mapping in `utils/legacy_cache_identity.json`: only when current `FactorBase` and extracted read/frequency/window dependencies all match audited SHA256 digests does it map to the audited baseline's source digest. Any other source edits restore normal invalidation, while original data, parameters, config, PIT, calendar fingerprint, and subclass source still participate in the original v3 key. Neither existing cache files nor historical hashes are rewritten. JoinQuant builds use the two frozen cloud sources in `targets/jq_cloud/_runtime/`; local refactoring does not automatically alter cloud deployment artifacts.

`_bars_per_day` derives 240/48/16/8/4 via `BarSchedule` and `Lookback(sessions=1)` on the full XSHG reference session (`2026-01-05`). Legacy `requirements.daily.min_days` and `requirements.5m.min_bars` are validated through `Lookback` and converted to days on the same reference session. These are full trading-day units for legacy equity config and are not used to estimate domestic futures or early-close days.

CSV evaluation versions take `git -C <root> rev-parse HEAD` strictly from the code root, accepting only the root directory's own Git metadata (including worktree `.git` files) without searching parent directories. Without Git, it falls back in order to `QUANTATION_CODE_VERSION`, installed distribution `alphakiln` version, or `unknown`. Result `result_identity.code_version_source` records `git/env/package/unknown`; `-dirty` is appended when Git-tracked files have diffs. This field serves as provenance metadata and does not alter existing `ResultIdentity` hash fields.

`FactorBase` adds parameters `analysis_mode, session_view, output_frequency, label_config, data_version, source_revision, session_calendar`. Legacy `daily` and mode-undeclared `5m` calls preserve the legacy daily factor path; `1d` is an alias for the legacy daily data entry point, and the new interface requires explicit mode. Positive-integer minute frequencies such as `1min` and `5min` must declare `time_series` or `cross_sectional`, and mode-declared `5m` enters the minute path and reads `5min`. Mode is never inferred from instrument count. `session_view` defaults to `ETH`; minute output frequency must match input or use `daily`/`1d` to request session daily cross-sectional output, without implicit resampling to another minute frequency.

Minute subclasses implement `calculate_factor(data)` using the complete expected grid supplied by `_fetch_market_bars()`; this path reads `market_bars` automatically without calling legacy `_get_raw_data_for_factor`. The grid contains UTC `timestamp_utc`, `instrument_id`, trading-day string `session_id`, OHLCV, and `observed`. `start_date/end_date` denote inclusive **session dates**, not UTC calendar days. Calendars can be bound explicitly as a single `SessionCalendar` or per-instrument dict, or constructed from metadata otherwise. When `data_version` is non-empty, every read Bar's version is validated and mixed versions raise an error directly. Minute ingestion preserves source prices without applying legacy daily PIT adjustments; equities should specify adjustment semantics via frozen sources, while futures still support only single expiring contracts with `price_adjustment='none'`.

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

> **Breaking change note**: To eliminate reverse implicit import dependencies from low-level `utils` into `backtest_and_analysis`, `FactorBase.evaluate_bar_factor(...)` no longer auto-registers a default evaluator and raises `RuntimeError` unless an explicit `evaluator` callback is supplied. Callers should use the public module entry point `from backtest_and_analysis.time_series import evaluate_bar_factor` and invoke `evaluate_bar_factor(factor, ...)`.

`session_rolling(data, column, window, min_periods=None, within_session=True, warmup_sessions=0, warmup_bars=0, aggregation='mean')` can also be imported directly from the bridge module. `min_periods=None` equals the full window. The full grid—not compressed observed Bars—must be passed. The grid comes from `expected_bar_opens`, keeping `NaN` for missing Bars, entire missing sessions, and missing close slots without forward-filling or interpolating. Intraday rolling is isolated by `(instrument_id, session_id)`, so night sessions crossing calendar midnight remain in the same group; midday/maintenance breaks have no expected Bars and occupy no missing slots. `within_session=False` allows rolling across sessions, still operating on expected slots and outputting `NaN` whenever the full window has a gap. Warmup counts per instrument from the first requested session: the first `warmup_sessions` trading sessions and first `warmup_bars` expected slots are set to `NaN`, taking their union. When pre-evaluation warmup is needed, shift the requested start back by enough trading sessions and then explicitly slice the formal evaluation interval; the framework neither guesses history length nor counts by calendar days or observed row counts.

| Mode | Interface and Output | Evaluation Integration |
|---|---|---|
| A: Minute time series | `get_bar_factor_frame()` → `(timestamp_utc, instrument_id, factor_value)` | `BarReturnLabeler` + `TimeSeriesEvaluator` |
| B: Minute cross-section | Same long table, explicit `cross_sectional` | `BarReturnLabeler` + `BarCrossSectionalEvaluator` |
| C: Session daily cross-section | `output_frequency='1d'` then `get_factor_values()` → `DatetimeIndex(name='date') × stock_code` | `AlphalensRunner.run(daily_factor, factor.get_session_daily_pricing())` |

Minute `get_factor_values()` returns a UTC wide table (preserving index name `date` for legacy cache compatibility), and `bar_factor_frame(wide)` converts losslessly to a long table without dropping `NaN`. Long-table outputs pass `validate_factor_frame`, rejecting duplicate keys, non-UTC timestamps, and infinite values. Default outputs cover the entire grid, fixing factor values to `NaN` on missing quote slots. `get_bar_factor_frame()` also sets derived values on incomplete current source Bars to `NaN`, shared by Python and three-column CSV replay. Label candidates remain observed Bars only. `evaluate_bar_factor` produces factors, labels, and evaluation from the same read snapshot; `label_config` forwards directly to the labeler (`horizons, entry_offset_bars, boundary_policy`), with view from `session_view`. For Harness CLI, write out `market_bars` and long-table CSVs and use `time-series-analysis --config ...`; artifact directories remain bound by the Harness.

Daily aggregation defaults to taking the last expected slot of each session rather than `groupby.last` skipping `NaN`. `session_daily_frame(..., aggregation=...)` can explicitly select intraday mean or other aggregations. `get_session_daily_pricing()` extracts session closes from the same grid, returning a `MultiIndex(asset, date)` Series bound to the shared `TradingCalendar`; instruments on different calendars are rejected from mixing into one daily cross-section and must be evaluated separately. Daily label/IC/quantile rules follow existing `AlphalensRunner` and `ForwardReturnsCalculator` completely.

Caching continues using explicit `_get_cache_inputs()`, disabling caching when dependencies are not fully declared. Identity binds mode, raw input/output frequency strings, view, all instruments and instrument-metadata digests, data version, source revision, per-instrument calendar hash / RTH reference calendar, label parameters, factor parameters and extra inputs, raw grid content, and implementation source. Legacy factors lacking new attributes treat them as `None`; caches cannot be reused across views, frequencies, modes, versions, or label definitions. Even toggling only ETH/RTH on identical underlying data must trigger recomputation.

## From Option B to Deployment Outputs

Factor values' `timestamp_utc` and `session_id` are jointly determined by the Slot's `BarSchedule`: daily keys are session closes and intraday keys are Bar opens. Intraday signals enter decisions no earlier than the Bar availability timestamp, and execution endpoints are resolved by the Slot's execution view and `ExecutionProfile`. Contract binding for native futures follows the roll schedule effective at each session.

Synthesis reads Option B v2 factor values by Slot, frequency, and `factor_identity_hash`. `StrategyBundle` binds Slot config, calendar, data fingerprint, execution parameters, factor identities, model, backtest returns, and execution results. Prior to export, `verify_strategy_bundle` validates all references and SHA-256 digests before targets check compatibility.

`signal_export` takes rebalance decision UTC timestamps, corresponding `session_id`, `instrument_id`, and `target_weight`. Long/short permissions come from the bundle, and order deltas are computed from explicit current positions or target-defined replay state. `jq_cloud` replays factor values and target positions using the frozen JoinQuant adapter and candidate runtime. Both output targets bind bundle hash and per-artifact SHA-256 digests in `deploy_manifest.json`.

## Extension Boundaries for Future Mining, Synthesis, and Training

The following interface specifications must be followed by future implementations; no mining, training, or OOS research is launched at this stage.

1. **Factor Mining (Symbolic / DSO Mining)**: Consumes the complete grid keyed uniquely by `(timestamp_utc, instrument_id)`, `session_id`, per-instrument calendars, and the `observed` mask; operators output standard factor long tables. `shift`, rolling, and lag operators must explicitly specify whether cross-session operation is permitted and operate on the expected grid—blindly shifting over observed rows is forbidden. Fitness explicitly specifies mode: time series reports full / non-overlapping IC per instrument with priority on the frozen non-overlapping convention; cross-section computes cross-instrument IC, ICIR, and quantile coverage at each timestamp. Direction, operator parameters, and fitness thresholds are selected within training, preserving all trials and missingness-reason counts.
2. **Factor Synthesis (Factor Synthesis)**: Minute tables use `(timestamp_utc, instrument_id, factor_name)` and daily tables use `(date, instrument_id, factor_name)`; mode, session, view, frequency, version, and label identity consistency are validated first before aligning by key. Missingness is preserved and reported rather than hidden via inner joins. Cross-sectional winsorization/standardization operates strictly across instruments at the same timestamp (or session date); time series estimates trailing statistics strictly over known historical windows per instrument without using full-sample mean/variance/quantiles. Weights and transform parameters may be fitted only on the training set, with validation and test reusing frozen parameters.
3. **Model Training (Model Training)**: Input feature keys, availability timestamps, and `LabelRecord` fields `signal_timestamp, signal_available_at, entry_timestamp, exit_timestamp, horizon_bars, status` are retained together. Excluded records do not enter supervised targets. Features must be known at `signal_available_at`; train/val/test must never be split solely by `signal_timestamp`.

**Purging (Overlap Removal)**: Treat a sample's information span as `[signal_available_at, exit_timestamp)`. A validation/test protection interval starts at the first expected signal's availability time and ends at that fold's maximum actual exit time. Purge training labels whose information span intersects the protection interval. For training samples prior to a validation fold, retain valid labels per horizon where `train.exit_timestamp <= val_first_signal_available_at`. When cross-validation permits training samples after a validation fold, also check their intersection with the protection interval above. Use UTC actual exit timestamps; across midday or maintenance breaks, take the exit Bar's end time from the trading calendar.

**Embargo (Buffer Zone)**: After the last validation/test signal, wait until that fold's maximum actual `exit_timestamp`, then enforce an embargo of at least the configured `embargo_bars` expected Bars or explicitly configured `embargo_timedelta` before allowing samples to re-enter subsequent training; boundary checks use `signal_available_at`. Bar embargoes advance along each asset's `SessionCalendar` under the selected view without counting midday breaks, maintenance breaks, or weekends as expected Bars; shared multi-asset models use a conservative common cutoff covering all assets' exit and embargo deadlines. Purge first and then Embargo; neither substitutes for the other. Each fold saves boundaries, label configs, calendar/data identities, and purged/excluded sample keys and reasons; held-out test sets remain isolated during tuning.

Minute DuckDB interfaces and local evaluation are not packaged into JoinQuant cloud single-file strategies; the builder retains local-read isolation rules, replacing those methods with explicit errors while preserving existing behavior for legacy daily and legacy `5m` JoinQuant adaptation paths.
