# Bar Data Contract, DuckDB Minute Ingestion, and Forward Labels

English · [简体中文](bar_data_and_storage.md)

> Main contract: [Time-Series Research Contract Overview](../TIME_SERIES_CONTRACT.en.md) · Related topics: [Continuous Futures & Option B Factor Values](futures_and_factor_values.en.md) · [FactorBase & PIT Integration](factor_base_and_pit.en.md) · [Bar Evaluation CLI & Results DB](evaluation_cli_and_results_db.en.md)

## Bars, Factor Values, and Timestamps

`Bar` is a frozen dataclass with fields `instrument_id, timestamp_utc, frequency, open, high, low, close, volume, source, data_version`. `timestamp_utc` always denotes **Bar start time**; calendar-free `Bar.bar_end_utc` is the nominal width. Frequencies are parsed uniformly by `utils.time_axis.Frequency`, accepting `1/5/15/30/60min` and their `m` aliases, `1h`, and `daily/1d`. Original spelling is preserved in Bar keys. Actual end and availability times must come from `BarSchedule`, especially across breaks, short end-of-segment buckets, and session daily Bars. The legacy Bar structural contract still accepts arbitrary positive Timedeltas (such as `1ns`) via `Frequency.contract_duration`; this does not imply trading-grid support for that width, and grid parsing still uses the explicit alias set above. Asset, source, and data version must be non-empty strings; OHLCV must be real numbers (booleans and numeric strings rejected); volume must be finite and non-negative. Structural errors raise `ContractValidationError(ValueError)`.

Scalar timestamps accept `datetime` or `pd.Timestamp` and must carry a UTC timezone, accepting `UTC` and its explicit alias `Etc/UTC`. Naive timestamps, `NaT`, timestamp strings, and non-UTC timezones are rejected without automatic conversion even when local time happens to have zero offset. Table-level timestamp columns must already be parsed as `datetime64[any precision, UTC]` (likewise accepting `Etc/UTC`) with no `NaT`. CSV readers are responsible for explicit input parsing; contract validation functions do not implicitly coerce any column.

Price anomalies are preserved during construction and table-level structural validation, exposed via `Bar.has_valid_prices` and `invalid_price_mask(df)`. Anomalies include non-finite values, any price ≤ 0, `high < max(open, close)`, `low > min(open, close)`, or `low > high`. Downstream stages map these anomalies to `invalid_price` rather than hiding them by dropping raw rows. `invalid_price_mask` returns a boolean Series aligned with the input row index, where True marks anomalies.

`FactorValue(timestamp_utc, instrument_id, factor_value)` is also a frozen dataclass. Factor values permit `NaN`; missing rows or `NaN` are recorded downstream as `factor_missing`. `±inf` and non-real types are rejected.

## Table-Level Validation

| Function | Required Columns | Unique Key and Sort Order |
|---|---|---|
| `validate_bar_frame` | All fields of `Bar` | `(instrument_id, timestamp_utc, frequency)` |
| `validate_factor_frame` | All fields of `FactorValue` | `(timestamp_utc, instrument_id)` |

Both check complete columns, field types, UTC timestamps, and unique keys. Duplicate keys raise `DuplicateKeyError(ContractValidationError)` with an error message listing duplicate key values. Frequency is part of the Bar key; raw frequency strings are preserved without unit or spelling normalization. Unsorted inputs are stably sorted by key and return an independent copy; values, row counts, columns, original row index, and extra columns are all preserved without mutating the caller's DataFrame. Implementation uses columnar vectorized operations without row-by-row record construction. Empty tables must preserve proper column types: numeric columns use real numeric dtypes, price/factor columns support nullable numeric missingness, and volume does not permit missing values.

## Standard CSV, Views, and Bar Availability

`read_bar_csv(path)` and `read_factor_csv(path)` are exported from the package entry point and support both single-asset and multi-asset minute-level inputs, shared across `time_series` and `cross_sectional` analysis modes. CSVs must contain the required table-level columns above; extra columns are preserved. Timestamp text uses ISO date and time with explicit `Z`, `+00:00`, or `+0000`, supporting mixed formats and nanosecond precision. Naive timestamps, non-zero offsets, empty values, and invalid dates uniformly raise `ContractValidationError` without converting non-UTC inputs automatically. Parsed results are fixed to `datetime64[ns, UTC]` and always denote Bar start time. Numeric columns are typed by the CSV parser, and booleans cannot be used as numbers; text columns such as asset codes are read as strings, preserving leading zeros like `000001`. For empty tables, required numeric columns have dtype `float64` and text columns are strings. It then reuses `validate_bar_frame` / `validate_factor_frame`, stably sorts by unique key, and resets to `RangeIndex(0, len(frame))`. Duplicate keys raise an error listing concrete key values; bad prices and `NaN` factors are preserved verbatim.

`filter_bars_by_view(bars, calendar, view='ETH')` filters Bar start times via `SessionCalendar.session_at`, with ETH/RTH segmentation derived entirely from the calendar. The passed calendar must apply to all instruments in the table; multi-market inputs are grouped by calendar first. Returned tables are re-sorted/re-indexed, preserving caller `attrs` without mutating the original table. Raw coverage is recorded when reading Bar CSVs (or on first filtering of metadata-free tables), **prior to view filtering**:

| attrs Key | Meaning |
|---|---|
| `raw_coverage_start_utc` / `raw_coverage_end_utc` | Earliest / latest Bar start time in the raw table (`NaT` for empty tables) |
| `raw_coverage_by_instrument` | instrument → `(earliest_time, latest_time)` |
| `raw_coverage_by_key` | `(instrument, raw_frequency_string)` → `(earliest_time, latest_time)` |
| `session_view` / `calendar_hash` | Filtered view and calendar identity |

Coverage takes temporal extrema independent of physical row order in the file; even when RTH tails or all Bars are filtered out, raw coverage is retained. Repeated filtering under the same view preserves metadata; changing view or calendar must start from the raw table. After modifying raw data rows, callers must re-read or clear stale `attrs` rather than treating stale coverage bounds as bounds of the new dataset.

`BarAvailability(bars, calendar, view='ETH')` snapshots observed keys and raw coverage, accepting either raw tables or tables filtered under the same view/calendar, and exposes `status(instrument_id, timestamp_utc, frequency)` for downstream labelers:

| Return Value | Verdict |
|---|---|
| `market_closed` | Calendar has no active segment for the selected view, so no Bar is expected (including maintenance, midday breaks, holidays, and post-early-close) |
| `observed` | Bar on this calendar grid exists; price anomalies do not affect existence |
| `missing_bar` | Expected Bar is unobserved, with timestamp ≤ raw coverage end of that instrument/frequency |
| `insufficient_history` | Expected Bar exceeds raw coverage end, or that instrument/frequency has no input at all |

Query timestamps must be UTC; timestamps inside a session that do not lie on the `expected_bar_opens` grid raise `ContractValidationError`, and calendar coverage overruns continue to raise `CalendarCoverageError`. Market closure is checked before data tail; sessions are never inferred from actual market quotes, nor are prices filled, interpolated, or carried forward. This interface reports only single-Bar availability; cross-session labeling and multi-reason priority remain handled by Stage 3.

## DuckDB Minute Data Ingestion (Stage 5.1)

`data_pipeline.loaders.market_bar_importer.import_market_bars(connection, bars, metadata)` uses only the connection passed explicitly by the caller and never opens a default database. Metadata and physical Bar tables are created, inserted, and have cache revisions advanced inside one `import_transaction`; duplicate Bar primary keys or any step failure rolls back everything. Existing instrument metadata must match identically, disallowing reinterpretation of historical Bars; new batches append without overwriting existing keys. Price anomalies are preserved for downstream `invalid_price` checks.

Stage 6.2 storage, catalog, and read rules appear in the next section. Stage 5 `market_bars` is retained as a compatibility snapshot so existing callers modifying the legacy table via raw SQL keep working; the new pipeline does not rely on this snapshot, and edits to the legacy snapshot do not propagate to new tables. Legacy Python importer `legacy_compatibility=True` retains this behavior; legacy domestic futures calls without a specified strategy write only the legacy table and metadata, without writing per-frequency tables, catalog, or quality tables. The new CLI fixes `legacy_compatibility=False`, does not write the legacy snapshot, and errors when a futures strategy is missing; `derive` also enforces the strategy.

`instrument_metadata` is keyed by `instrument_id` and includes `asset_class, exchange, timezone, contract_expiry, price_adjustment, point_value, rth_reference_calendar`, plus nullable columns `calendar_id, product_root, contract_month` (month as `YYYY-MM`). Inside an explicit-connection transaction, the importer idempotently adds columns with `ALTER TABLE ADD COLUMN IF NOT EXISTS`; old rows remain null, and readers are compatible with unmigrated legacy tables. Domestic futures resolve by explicit `calendar_id` or product root in `config/markets/cn_futures/calendar.yaml`. Overseas futures product roots must declare both `calendar_id` and `rth_reference_calendar`. Stock `point_value` defaults to 1 when omitted; futures must declare expiry month/date and a positive multiplier, adjustment may only be `none`, and Bar `factor` may only be null or 1. Raw ingestion rejects continuous/dominant codes; see Stage 6.4a for continuous-derived reads. The primary key of `market_bars` is `(instrument_id, timestamp_utc, frequency)`, storing UTC Bar start times as `TIMESTAMPTZ` and keeping `money, factor` alongside standard Bar fields.

`ExternalBarSourceSpec` and `adapt_external_bars(data, spec, metadata=..., frequency=..., source=..., data_version=..., instrument_id=...)` accept a DataFrame or CSV. Missing any of the following semantics raises an error: `timestamp_anchor` (`bar_start`/`bar_end`), `source_timezone` (IANA), `volume_mode` (`interval`/`cumulative_session`), and `column_mapping` from source columns to standard columns. The mapping must cover `timestamp, open, high, low, close, volume`; instrument may be mapped as `instrument_id` or passed as an argument. `bar_end` subtracts one frequency step; naive timestamps are localized only by explicit non-UTC timezones, rejecting DST ambiguous/nonexistent times. When UTC is declared, inputs must explicitly carry zero offset; offset-bearing timestamps must match the declared timezone's offset at that instant. Cumulative volume is differenced chronologically only within `(instrument_id, session_id)` (first bar takes itself), rejecting intra-session decreases, missing volume, or grid gaps; night sessions crossing midnight belong to the same session. Converted `attrs` record `external_bar_conversion=True` and canonicalized semantics; duplicate conversion tags and inputs already matching the full Bar schema are rejected. Callers exporting/re-reading custom CSVs must preserve conversion semantics separately, as `attrs` is not part of CSV format.

`utils.market_bar_reader.MarketBarReader(connection=...)` borrows a connection; `MarketBarReader(duckdb_path=...)` opens the file read-only and supports context managers. `read_bars(instrument_ids, frequency, start_utc=None, end_utc=None, view='ETH', calendar=None)` uses inclusive time bounds and filters by UTC Bar start time. By default, calendars are derived from instrument metadata with reference market from `rth_reference_calendar`: legacy CME contracts without declared product roots continue using CME Globex Equity, XSHE uses XSHG, and other non-futures exchanges use same-named PMC calendars; callers may also pass a calendar. Derived ranges pad 1 local day before and 7 local days after raw data dates to cover night-session assignment and label boundaries. `get_calendars(bars)` reconstructs the same calendars from raw coverage; `get_instrument_metadata(ids)` provides raw metadata lookup.

After querying, four `raw_coverage_*` attrs are recorded first before filtering ETH/RTH per instrument calendar. Shared calendars use a single `calendar_hash`, while multiple calendars set this attribute to `{instrument_id: hash}`; labelers validate per instrument rather than binding cross-market data to a single wrong calendar. `build_availability(bars, view=...)` returns `BarAvailability` for single instruments or `{instrument_id: BarAvailability}` for multiple instruments. `read_market_bars` is a convenience read helper.

Legacy table entry points are `read_legacy_price_table(source_table, instrument_ids, ...)` or `read_bars(..., source_table=...)`, both read-only without migrating, altering schema, or adjusting prices. Explicit compatibility presets for `price_data_5m` are `legacy_tz='Asia/Shanghai'` and `legacy_timestamp_anchor='bar_end'`; other sources must override parameters to match true semantics. `price_data_daily` returns in `1d` standard layout where UTC timestamps represent local-midnight date identifiers, without intraday ETH/RTH filtering and without entering the minute labeler. Both retain extra columns such as `money/factor`; `data_version` defaults to `legacy_unversioned`, and frozen studies must pass versions explicitly. Existing `DuckDBAdapter.fetch_price_data` is unchanged; FactorBase dual-mode integration appears below under Stage 5.2.

## Stage 6.2: Frequency Catalog, Direct Reads, Offline Derivation, and Quality

`Frequency.table_name` uniquely determines the names `market_bars_1min/5min/15min/30min/60min/1d`. The new CLI writes to physical per-frequency tables; Python compatibility entry points also save the Stage 5 snapshot above when strategy permits. Derived writes touch only the target frequency table. Standard columns are augmented with `n_source_bars, n_expected_bars, is_complete`: raw ingestion sets `1/1/true` per row, while derived counts follow source-frequency slots so short end-of-segment buckets matching the calendar can still be `is_complete=true`.

`utils.bar_catalog.BarCatalog` reads configuration and in-DB `bar_catalog`, with zero DDL during initialization or resolution. Config `price_tables` automatically declares stock native daily/5m: daily semantics are local-midnight date identifiers with PIT adjustment columns, and 5m is Shanghai-timezone `bar_end`. Registration requires neither creating a database nor rewriting price tables. Database entries store native/derived, source frequency/version, strategy, `calendar_hash`, `build_id`, code version, covered session span, and scan status by dataset, frequency, table, and instrument. Native takes precedence at the same frequency, and multiple same-tier tables report ambiguity; stock config does not apply to futures. Legacy tables participate in connection-based resolution only when physically present.

`utils.bar_source.BarSource(connection=... | duckdb_path=...)` borrows a connection or opens an explicit file read-only. `read(instruments, frequency, start, end, view)` accepts inclusive UTC start timestamps or inclusive session dates. It queries the cataloged table directly via SQL (applying only timestamp shifting for legacy 5m), without reading finer frequencies or aggregating. Missing frequency or insufficient coverage raises `MissingBarDataError(ValueError)` mentioning `frequency`, available frequencies, and `build-bars --db ...` guidance. `attrs['build_ids']` binds build identities per instrument and session. Legacy daily preserves local-midnight date identifiers and is not interpreted as executable intraday start times. `start`/`end` may each be omitted; each date bound on legacy tables is verified against coverage in Shanghai local dates independently. Cross-instrument merges preserve the four `raw_coverage` attributes prior to view filtering, never losing raw coverage even when RTH is empty; global bounds are `NaT` only when zero raw rows exist. Calendar reconstruction and labeling use the same raw coverage.

```bash
python3 -m tools.agent_harness.cli build-bars --db work/input.duckdb \
  --source 5min --targets 15min,60min --instruments A --start 2026-01-06 --end 2026-01-08
python3 -m tools.agent_harness.cli audit-bars --db work/input.duckdb
python3 -m tools.agent_harness.cli import-bars --db work/input.duckdb \
  --bars canonical.csv --metadata instruments.json --derive 15min,60min
```

`import-bars` expects metadata as a JSON array of records, and the CSV must already conform to the standard UTC Bar contract. The Python importer also accepts `derive=(...)`: it commits raw ingestion first and then runs offline derivation, so derivation failure never rolls back already-committed raw ingestion. `build`/`audit`/`import` all require an explicit `--db` and never select a default production database. Domestic futures require `--bucket-strategy segment_anchored|session_clock` without guessing defaults. All source slots and target boundaries come from `BarSchedule`, and every target boundary must align to a source boundary. SQL `GROUP BY` aggregates OHLC, volume/money, and session factor, erroring if session factor is inconsistent. Native targets reject derivation, and `--check-only` performs read-only output of close/volume differences and missing days without writing data tables.

`bar_build_log` stores source content hash, mapping/strategy/code/calendar identity, version, and `build_id` by frequency, instrument, and session; identical reruns do not write, while source changes rebuild only affected sessions and increment version. Different sessions can come from different builds, and research uses the per-session `build_id` bindings read in `attrs`. Current tables store the latest build; older `build_id` values serve as tracking identities without automatic replay of historical Bar versions.

`bar_quality` is keyed by `(frequency, instrument_id, session_id)`, containing expected/actual counts, `complete|partial|missing_session`, incomplete bucket count, and UTC session envelope. The importer scans affected sessions, `build` scans newly built sessions, and `audit` can scan legacy tables; legacy daily table auditing supports a `start`/`end` date sub-range by filtering the range first and mapping open sessions. Non-trading-day records within range raise an explicit error before writing; out-of-range records do not participate in that audit. Data gaps are never padded with rows or prices. Read-only registered legacy tables are marked `unscanned`, emitting one info log per table. Whenever `BarSource.read` spans quality-flagged ranges, it emits one consolidated `BarDataQualityWarning` and warning log listing frequency, instrument, missing sessions, incomplete bucket counts, and sample dates. `BarAvailability(..., bucket_strategy=...)` treats `is_complete=False` as `missing_bar`. Bar evaluation requires the current signal bucket of embedded factors to be complete, including factors computed by `FactorBase` from the same Bars. Embedded signals on continuous contracts also read completeness from the input snapshot, while holding windows still check concrete-contract quotes. External factors aligned by the caller to actual release timestamps may use incomplete market buckets as signal keys. Missing or incomplete buckets from after the signal through exit affect only the affected holding-period labels. When completeness columns are absent, observed Bars are used as-is. All commands are authorized for verification only on isolated synthetic databases; production databases and legacy native price tables are out of write scope.

## Market Database Calendars and Data Availability

A market database's `market_db_profile` declares `calendar_coverage` and `market_rules`. `calendar_coverage` is an inclusive local trading-date range. Ingestion validates the trading session each Bar belongs to, and a Slot's declared date range must fall within the database's coverage. UTC Bar keys remain defined by the corresponding session grid. When binding a Slot, `st_filter`, `price_limit`, and `t_plus` must match the provider's built-in execution rules; mismatch on any field raises `MARKET_DB_PROFILE_INVALID` detailing the field, declared value, and implemented value. Legacy databases adopted via sidecars run the same check. Research artifacts bind the profile version using `db_id` and `profile_hash`.

| Slot provider | `st_filter` | `price_limit` | `t_plus` |
| --- | --- | --- | --- |
| `jq_ashare_local` | `true` | `true` | `1` |
| `cn_futures`, `global_futures` | `false` | `false` | `0` |
| Declarative provider, e.g. `duckdb_table` | `true` when `is_st` is provided after auxiliary source mapping; `false` otherwise | `false` | `0` |

These three fields describe existing execution capabilities. The A-share execution mask still selects historical ST flags via `exclude_st`, compares quote limit-up/limit-down prices by buy/sell side, and enforces T+1 by entry vs current session when `entry_session_id` is provided. Futures masks check trading sessions along with active contracts, expiry dates, and delivery months. Declarative Slots check trading sessions and an optional custom `tradable` mask. For declarative Slots bound to a market database, binding reads the schema of `aux_features` and applies `column_mapping`, checking ST capability via a valid `is_st` column. VectorBT buy-order filtering defaults to using ST flags available prior to the trade timestamp; callers can explicitly pass `require_non_st=False`.

`bars_per_session` is currently the only `market_rules` field that directly drives the execution layer. VectorBT reads it at the matching intraday frequency to compute annualization, estimating from the calendar grid when omitted; daily and weekly frequencies use annual trading days and 52 weeks per year respectively.

`CrossMarketAttachSpec.db_ids` reserves a multi-database read interface. Future implementations should validate each database's profile individually, use read-only DuckDB `ATTACH`, and generate UTC `available_at_utc` on each calendar. For each decision timestamp, as-of alignment matches only the latest observation whose available time is less than or equal to that instant. Current cross-sectional preprocessing rejects mixing different physical databases or market domains. [Market Database Guide](../MARKET_DATABASE_GUIDE.en.md)

## Exclusion Reasons and Fixed Priority

`ExclusionReason` is a string Enum with the following fixed priority order:

| Priority | Enum Value | Definition |
|---|---|---|
| 1 | `factor_missing` | Factor row is missing or value is `NaN` |
| 2 | `insufficient_history` | Future Bars required for the label exceed data coverage end ("insufficient tail data") |
| 3 | `session_boundary` | Label violates the selected session/view boundary |
| 4 | `missing_bar` | Expected Bar is missing within data coverage |
| 5 | `invalid_price` | Participating Bar has a price anomaly |

Gaps inside data coverage must be recorded as `missing_bar`, not `insufficient_history`. Bar missingness and coverage judgments come from the interfaces above, while label-level reason merging is performed by `BarReturnLabeler`. Each record counts only one primary reason; when multiple conditions hold simultaneously, the highest priority wins.

`primary_exclusion_reason(flags)` accepts a mapping from reason to boolean, treats omitted reasons as False, and returns `ExclusionReason` or `None`. `primary_exclusion_reasons(flags_df)` requires five boolean columns named by the enum values (supporting Enum column names), disallowing missing columns, nulls, or integers in place of booleans; it returns a Series named `exclusion_reason` preserving the index, with each row holding an enum value or `None`. `EXCLUSION_PRIORITY` exposes the fixed order.

## Label Records and Units

`LabelRecord` is a frozen dataclass with the following fields:

| Field | Meaning |
|---|---|
| `instrument_id, frequency` | Asset and Bar frequency |
| `entry_offset_bars, horizon_bars` | Entry offset $k \ge 1$, holding length $h \ge 1$, both integers |
| `signal_timestamp` | Start time of signal Bar $t$ |
| `signal_available_at` | End time of signal Bar $t$ (availability timestamp) |
| `entry_timestamp` | Start time of Bar $t+k$ |
| `exit_bar_timestamp` | Start time of Bar $t+k+h-1$ |
| `exit_timestamp` | Actual exit time (end time of exit Bar) |
| `entry_price, exit_price` | Entry and exit prices |
| `price_change_points` | Exit price − entry price, in price points |
| `return_pct` | `(exit_price / entry_price − 1) × 100`, in percent |
| `status, exclusion_reason` | `valid` or `excluded`, plus unique primary exclusion reason |

`valid ⇔ exclusion_reason is None` must hold; excluded reasons must be `ExclusionReason` instances. All provided timestamps must be UTC and satisfy the ordering below. Calendar-free construction retains nominal width equalities; when using `LabelRecord.from_schedule(schedule, **fields)`, start times must hit grid slots and both end times validate against the slot's true end time instead. `schedule` is only a validation argument for that constructor and does not become a dataclass field; the labeler passes the same grid automatically.

```text
signal_available_at == signal_timestamp + frequency
signal_available_at <= entry_timestamp <= exit_bar_timestamp < exit_timestamp
exit_timestamp == exit_bar_timestamp + frequency
```

Valid records require all timestamp, price, and return fields; prices must be finite and $> 0$, and point change and percent return must agree arithmetically with prices within absolute tolerance `1e-9` and relative tolerance `0`. For example, for signal `14:30Z`, $k=1$, $h=5$, entry `14:31Z` open=101, exit Bar `14:35Z` close=106, and actual exit `14:36Z`: point change is 5 and `return_pct` is **4.9504950495…**.

Excluded records must still provide `signal_timestamp` and `signal_available_at`; entry/exit timestamps, prices, point change, and return may each be `None`. Any provided timestamps still validate UTC and decidable ordering/equalities; any provided prices still check real numeric type while permitting `NaN` and non-positive values to preserve anomaly evidence. Mapping `k`/`h` onto expected Bar indices inside trading sessions is handled by `BarReturnLabeler` rather than naive wall-clock multiplication; when a calendar is provided, the constructor validates true slot end times.

## Bar-Level Forward Labeling

```python
from backtest_and_analysis.time_series import BarReturnLabeler

labeler = BarReturnLabeler(calendar, entry_offset_bars=1,
                          horizons=(1, 5, 15, 60), view='ETH')
per_bar_labels = labeler.label(bars, factors)
records = labeler.label_records(bars, factors, signal_timestamps=['2026-12-01T14:30Z'])
```

`calendar` accepts a single `SessionCalendar` or an `instrument_id -> SessionCalendar` mapping. Each `(instrument_id, frequency)` independently binds its calendar, selected view, and raw coverage end. Gaps, bad prices, missing factors, and insufficient tails on other instruments in the same signal cross-section do not affect this instrument; outputs can be handed to time-series evaluation by `instrument_id` or to minute-level cross-sectional evaluation by `signal_timestamp`. The labeler does not infer evaluation mode and computes neither IC nor quantile statistics.

`entry_offset_bars=k` is a positive integer; `horizons` accepts a single positive integer or a non-empty, duplicate-free sequence of positive integers, rejecting booleans in all cases. `view='ETH'|'RTH'` is supported; concrete-contract entry points accept only `boundary_policy='same_session'`, while explicit cross-session mode for continuous entry points is described in Stage 6.4a. `bucket_strategy` is forwarded to `BarSchedule` and must be specified explicitly for domestic futures. The factor table joins on `(timestamp_utc, instrument_id)`, recording missing rows or `NaN` as `factor_missing`. When no factor table is passed, the `factor_value` column on Bars is read; omitting both raises an error.

Only Bars in raw quotes that lie on the selected view's expected grid become candidates; `signal_timestamps` can filter further, accepting UTC timestamp sequences or UTC-tagged timestamp strings while rejecting naive/`NaT`. Signals outside the view never enter the candidate long table and are not counted as exclusions; Bars inside a session that deviate from the frequency grid raise an error. Entry `t+k` and exit Bar `t+k+h-1` are located along the calendar's expected Bar sequence rather than shifting by quote row indices. Changing `k` shifts only entry/exit positions without changing the `h`-Bar holding length. Midday breaks and breaks inside the same trading-day session do not count as Bars; ETH can span RTH open/close but cannot cross a trading-day session.

Insufficient history is determined by comparing `t+k+h-1` on the underlying complete ETH grid against each `(instrument, frequency)`'s raw coverage end, and exceeding the calendar grid also counts as insufficient history; next, cross-session status is checked under the selected view. Hence, when raw quotes continue past RTH close, the reason can be `session_boundary` rather than `insufficient_history`. Missing any expected Bar in `[t+1, t+k+h-1]` inside quotes triggers `missing_bar`; any OHLC anomaly in the holding window `[t+k, t+k+h-1]`, including intermediate Bars, triggers `invalid_price`. Gaps are never padded, holding periods are never shortened, and gaps are never skipped over; concurrent reasons merge under the fixed priority above.

The implementation groups by `(instrument, frequency)`, session, and holding length, computing candidate windows via index mapping and prefix-sum vectors. `label` returns a long table of all 15 `LabelRecord` fields sorted by instrument, frequency, signal timestamp, and holding length. Excluded rows preserve signal and availability timestamps, setting entry/exit timestamps to `NaT` and prices/points/returns to `NaN`; `label_records` constructs contract records item-by-item only upon serialization, converting those null values to `None`. Neither input tables nor `attrs` are mutated; tables already filtered by the same view/calendar must retain `raw_coverage_by_key`, and changing view or calendar must start again from raw quotes.
