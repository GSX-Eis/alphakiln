# Continuous Futures Rolls and Minute Factor Value Storage (Option B)

English · [简体中文](futures_and_factor_values.md)

> Main contract: [Time-Series Research Contract Overview](../TIME_SERIES_CONTRACT.en.md) · Related topics: [Bar Data & Forward Labels](bar_data_and_storage.en.md) · [FactorBase & PIT Integration](factor_base_and_pit.en.md) · [Bar Evaluation CLI & Results DB](evaluation_cli_and_results_db.en.md)

## Stage 6.4b: Domestic Futures Bucketing Recommendation and Local Verification

Under Option A approved at Stage 6.4b, `BarSchedule` preserves the behavior of "raising an error when `bucket_strategy` is not explicitly specified for domestic futures", while `utils.time_axis` (`utils/time_axis/futures.py`) records the project-level recommendation `RECOMMENDED_DOMESTIC_FUTURES_BUCKET_STRATEGY = 'segment_anchored'` and helper `recommended_bucket_strategy(product_root=None)` for callers to pass explicitly (`config/markets/cn_futures/calendar.yaml` retains its pure product-calendar mapping structure; equity and CME behavior is unchanged).

- **Three bucketing conventions**: Internally the project uses `segment_anchored` (recommended: buckets do not cross breaks, availability times are clean, consistent with equities) and `session_clock` (explicit opt-in: equal width except trailing bucket). Natural clock-hour splitting used by TianQin `3600.parquet` is noted as a third external convention, used only for `work/` cross-checking and not entering production bucketing.
- **JoinQuant `1m` timestamp semantics and local verification**: On external read-only data for `2025-04-02 .. 2025-05-09` (24 sessions per product), JoinQuant `1m` `datetime` was empirically confirmed as **Bar end time** in `Asia/Shanghai`. Across 6 products (`CU/AU/M/TA/IF/SC`), 144/144 session bar counts matched `expected_bar_opens` exactly, 32/32 weekend/pre-holiday/AU·SC midnight-crossing assignments passed, and two-strategy `build-bars` smoke tests achieved `1.0` completeness across 48/48 groups. Non-roll-day `1d` for `TA/M` matched TianQin `86400.parquet` identically on `high/low/close/volume/open_interest` across 45/45 checks (TianQin lacks `money`; some dates differ only on `open` due to call-auction convention), and re-aggregating via natural-hour script aligned all 316 same-trading-day 60m bucket boundaries. `CU/AU/IF/SC` lacked a second data source and completed self-consistency checks only.
- **Future JoinQuant alignment convention**: If domestic futures signals are later deployed to JoinQuant or aligned against JoinQuant backtests, native JoinQuant Bar conventions must be verified separately under the `quantation-alignment` workflow.

## Stage 6.4a: Domestic Futures Continuous Contracts

Per-frequency tables `market_bars_{1min,5min,15min,60min,1d}` idempotently run `ALTER TABLE ... ADD COLUMN IF NOT EXISTS open_interest DOUBLE` on write, allowing NULL. The column is optional in the importer and defaults to NULL; when provided, it must be a finite, non-negative real number or NULL. Offline derivation takes the open interest of the last time-ordered source Bar in the bucket; when that last value is NULL, it stays NULL without looking back to earlier non-null values. Read-only entry points do not migrate: reading legacy tables without this column returns results without this column. Structures and write contracts of `price_data_daily`, `price_data_5m`, and Stage 5 single-table `market_bars` are unchanged. Raw ingestion still rejects continuous/dominant codes such as CONT, MAIN, 888, and 000, storing concrete contracts only.

### Offline Roll Decisions

```bash
python3 -m tools.agent_harness.cli build-roll-schedule --db work/input.duckdb \
  --product-roots CU,AU --start 2026-01-06 --end 2026-01-30 \
  --rule max_oi --confirm-days 1 --forward-only
```

The database path must be passed explicitly; only `futures_roll_schedule` in that database is written, without modifying raw Bars. `--no-forward-only` allows rolling back to nearer months. `confirm_days` is a positive integer; default rules are:

1. Decisions for each valid session `t` read only closes from session `t-1` and earlier. A new contract must hold the largest open interest at close for `N` consecutive trading sessions ending at `t-1` to switch at the open of `t`. `N` defaults to 1; intraday open-interest crossovers do not take effect on the same day.
2. Registered `market_bars_1d` is preferred. When that daily dataset is absent, the finest registered minute frequency is chosen and the last expected slot of that session is taken; missing close slots cannot fall back to earlier quotes. When daily is registered but has a missing row or NULL, it fails directly rather than masking gaps with minute sources. The source table used per decision session and contract is recorded in `rule_params.oi_sources`.
3. Equal open interest breaks ties by ascending `contract_month` (near month first), then ascending `instrument_id`. `forward_only=True` defaults to rolling strictly to farther months, retaining the current contract if a nearer month regains the lead.
4. The candidate universe comprises all registered, unexpired concrete contracts for the product, which must have `contract_month` and share the calendar. Unlisted status is never inferred from missing quotes. NULL open interest needed for a decision, missing sessions, or incomplete close buckets all error, naming `product_root`, session, and contract; batches are validated and written in a single transaction.
   On the first build, `max_oi` and `max_volume` select the leader of the latest completed decision session in the confirmation window. Both rules still check the entire window for missing data and record source tables in `oi_sources` or `volume_sources`. Incremental builds continue from the prior session's `to_contract` under the existing confirmation, direction and expiry rules. Rebuilding an older schedule from its first session with `confirm_days > 1` may change the initial contract and `source_hash`.

The table stores one decision per day (even when no roll occurs), keyed by `(product_root, effective_session_id)`:

| Column | Type / Meaning |
| --- | --- |
| product_root | VARCHAR, product root |
| effective_session_id | VARCHAR, effective trading day YYYY-MM-DD |
| decision_session_id | VARCHAR, last decision trading day; DB constraint requires earlier than effective day |
| from_contract / to_contract | VARCHAR, prior state / current contract; initial `from` is NULL |
| rule / rule_params | VARCHAR / JSON, rule, N, forward-only flag, tie-break rule, and per-contract source tables |
| from_open_interest / to_open_interest | DOUBLE, open interest of both contracts under `max_oi`; initial `from` is NULL. NULL under other rules |
| source_hash | VARCHAR, SHA256 of decision inputs, policy params, and roll state |
| version / build_id | BIGINT / VARCHAR, version and build identity for this product × session |
| code_version / code_version_source | VARCHAR, reuses `utils.code_version.resolve_code_version` |

Identical inputs do not rewrite; input changes increment version and yield a new `build_id`. Rebuilding an earlier range also recomputes saved subsequent decisions to prevent stale state; subsequent rows whose source inputs and prior contract are unchanged preserve their version and identity. After adding new unexpired contracts, rebuild the required span rather than reusing missing open interest from new sessions.

`--rule max_volume` compares volume across all candidate contracts over the full ETH session. Complete daily bars are preferred; otherwise complete intraday Bars covering all expected slots of the same session are aggregated. Normal rolls follow the confirmation window, direction constraint, and tie-break rules. Candidates must be unexpired on the effective date; when the active contract expires, the valid candidate with highest volume in the most recent closed session is chosen.

`--rule days_before_expiry` defaults to switching at the open 5 trading sessions before the prior month's expiry to the next unexpired contract, counting backward from expiry or the last trading day prior to it. Python callers can pass `DaysBeforeExpiry(days=N)` or supply a custom `RollPolicy` to `build_roll_schedule(..., rule=...)`. Slots validate stored lead-days parameters against the parsed policy; the string policy corresponds to default 5. Policies may observe prices, volume, and open interest only through closed sessions in the decision window. Each product stores only one policy chain; changing the policy name requires rebuilding from the earliest saved effective session.

### Domestic and Global Futures Slots

`slots.cn_futures.build_cn_futures_slot` and `slots.global_futures.build_global_futures_slot` each bind a product root, explicit session date coverage, and an existing roll schedule. Both accept `view='ETH'` or `'RTH'` and read registered daily and intraday Bars. RTH projects only RTH buckets whose open/close boundaries align with concrete Bars. Multiple concrete contracts for the same product can be read in a single request.

Calendar grids, signals, and execution share public time keys. Intraday keys are bucket start times, and daily keys are session close times. Daily storage still uses session open times, with `available_at_utc` recording bucket end time separately. Signals use only Bars closed up to `as_of_utc` and rolls already in effect. Adjustment modes are `none`, `ratio_back`, and `panama_canal`. Rolls effective after the output range ends and before the anchor also back-adjust that range using concrete-contract close prices on the decision day. Execution reads always return unadjusted concrete prices tagged with `concrete_instrument_id`. Positions crossing a roll can pass that concrete ID directly.

The auxiliary feature `open_interest` takes open interest from the most recent closed session, allowing lookback to sessions prior to the first coverage day. `days_to_expiry` computes calendar-day distance by session date. The tradable mask disables sessions on and after expiry by default, and `exclude_delivery_month=True` disables the entire delivery month specified by `contract_month`. Historical contracts lacking an exact expiry date are treated as expiring on the last day of the expiry month.

### Continuous Views, Adjustments, and Labels

`utils.continuous_bars.ContinuousBarSource` borrows a connection or opens an explicit database read-only, and `read(product_root, frequency, start, end, view='ETH', *, adjust)` stitches concrete contracts according to daily decisions. Date bounds mean trading sessions and UTC bounds mean Bar start times, both inclusive; no aggregation, downsampling fallback, or table writes occur. Missing frequency, missing schedule, or an entire session without Bars for the selected contract raises `MissingBarDataError` naming `frequency`; partial buckets are still returned with warnings under existing quality rules. `instrument_id` is the product root, accompanied by `contract_id`, `session_id`, and `is_roll_session`. All rows in a roll session are marked True. Quality warnings are aggregated per concrete contract. A single input uses a single bucketing strategy; domestic futures intraday default strategy remains subject to 6.4b alignment.

`adjust` must be specified explicitly; missing or invalid values raise an error with no default:

- `none`: raw price stitching.
- `ratio_back_adjust`: multiplies prior OHLC successively by `close_new / close_old` from the decision-day closes of the two contracts.
- `diff_back_adjust`: adds `close_new - close_old` from the decision-day closes successively to prior OHLC.

Close sources follow the daily-first / minute-close rule above. Only open/high/low/close are adjusted; volume, money, open_interest, and factor remain unchanged. Anchored to the current request's `end`, only rolls effective up to `end` are used; decisions, prices, and rolls after `end` cannot affect any value in the request. This matches daily PIT's endpoint-anchoring principle, and full-history anchoring is unauthorized. Regressions prove bitwise invariance when adding or removing future rolls.

When `BarReturnLabeler(..., continuous_source=source)` detects `contract_id`, it re-reads raw prices from each signal's starting contract and keeps that contract across the entire forward window, using neither adjusted prices nor the next contract to fill holes. Missing Bars or incomplete buckets in the original contract's window become `missing_bar`. Without an original source, labeling a continuous view is rejected. Default remains `same_session`; the continuous entry point can explicitly select `boundary_policy='cross_session'` to inspect cross-session, cross-roll windows, whereas legacy entry points reject this option.

Factors use `factor_bridge.continuous_factor_input(source, configuration)`, where config must include `product_root/frequency/start/end/adjust`. The time-series Harness accepts the following config in place of `bars_csv`, opening the database read-only, evaluating with the same concrete-contract labeling pipeline, and binding the DB file SHA256 into result identity:

```json
{
  "analysis_mode": "time_series",
  "continuous_futures": {
    "db": "work/input.duckdb", "product_root": "CU", "frequency": "5min",
    "start": "2026-01-06", "end": "2026-01-30", "view": "ETH", "adjust": "none"
  },
  "factors_csv": "work/factors.csv", "horizons": [5],
  "boundary_policy": "same_session"
}
```

Legacy raw concrete-contract CSV/FactorBase entry points retain the `price_adjustment='none'` metadata contract. Only the checksum of `bar_catalog.py` in the legacy cache mapping is updated here: the sole change in that file is adding columns on write, while legacy catalog resolution and legacy price reads remain identical; baseline identity is unchanged, and legacy daily cache byte contracts are verified by regression.

This contract defines the data structures and structural validations shared across Stages 2–5, exposed at `backtest_and_analysis.time_series`. The contract and CSV layers depend only on the standard library, NumPy, and pandas, with calendars provided by `utils.session_calendar.SessionCalendar` (PMC + versioned overrides). CSV readers load only caller-specified files and neither execute research tasks nor modify databases or research state.

## Stage 6.5b: Minute Factor Value Storage (`market_factor_values`, Option B)

The default storage scheme (selected for Stage 6.5a) is implemented by [`utils/market_factor/`](../../utils/market_factor/__init__.py) using **Hive-partitioned Parquet + `fcntl.flock`-protected append-only JSONL ledgers + DuckDB read-only views**. Zero SQLite introduced (following the DuckDB-only storage contract), and zero changes to daily `factor_values`, `factor_analysis_results`, `price_data_daily`, `price_data_5m`, or existing Parquet exports.

> **POSIX Lock Note**: Write serialization uses `fcntl.flock` (`.ledger.lock`) and supports POSIX hosts (macOS / Linux) only. Readers (`read_factor_values`, `list_identities`, `create_view`, `verify_store`) do not acquire write locks; while a writer holds the lock, readers can immediately read committed shards lock-free.

### Physical Layout and Table Schema

`MarketFactorValueStore(root)` requires an explicit `root` directory with no default path:

- Partitioned data: `parquet_data/factor_id=<factor_id>/frequency=<frequency>/year_month=<YYYY-MM>/part-*.parquet` (ZSTD-compressed, sorted by `(factor_identity_hash, instrument_id, timestamp_utc)` before writing, default `row_group_size=65536`).
- Identity ledger: `identities.jsonl` (append-only, corresponding to `factor_value_identities`).
- Batch ledger: `batches.jsonl` (append-only, recording `status='committed'` batches with their shard manifests and session counts).
- Logical columns (13 core columns):
  - `factor_id` (`VARCHAR NOT NULL`, non-empty single-segment safe path identifier), `factor_identity_hash` (64-char lowercase SHA256), `frequency` (`Frequency.canonical`), `session_view` (`ETH`/`RTH`), `instrument_id`, `timestamp_utc` (UTC Bar start time, SQL type `TIMESTAMP_NS`), `session_id` (`YYYY-MM-DD`, must match `SessionCalendar.session_at`), `factor_value` (`DOUBLE`, allows `NaN`, strictly rejects `±inf`), `source_build_id` (non-empty), `calendar_hash` (64-char SHA256), `code_version`, `created_at` (UTC creation time, SQL type `TIMESTAMP_NS`), `batch_id`; the view additionally includes `year_month`.

### DuckDB SQL View Upgrade and Time Comparisons

Both `timestamp_utc` and `created_at` in the `market_factor_values` view represent UTC time as `TIMESTAMP_NS`, including in empty views. DuckDB 1.5.3 `TIMESTAMPTZ` has only microsecond precision. `TIMESTAMP_NS` itself has no timezone field, so comparing directly with `TIMESTAMPTZ` is affected by session `TimeZone`. In Python, `read_factor_values` returns UTC-aware `datetime64[ns, UTC]`, and closed-interval bounds compare at nanosecond precision.

When upgrading an existing persistent view, first update queries using legacy `TIMESTAMPTZ` predicates or join conditions, then refresh the DuckDB file storing the view using a writable connection by passing the original factor store root and view name. Refreshing rebinds currently committed shards via `CREATE OR REPLACE VIEW`; types can be verified afterward with `DESCRIBE market_factor_values`. Parquet files and ledgers can be used as-is. When new batches arrive later, run the same refresh call again so the persistent view sees the newly added shards.

```python
import duckdb
from utils.market_factor_store import MarketFactorValueStore

store = MarketFactorValueStore("/path/to/factor-store")
with duckdb.connect("/path/to/views.duckdb") as con:
    store.create_view(con, view_name="market_factor_values")
```

SQL comparisons and joins can uniformly use UTC epoch nanoseconds, working across any session timezone.

```sql
-- For timezone-aware parameters at microsecond precision, bind a value with UTC offset, e.g. 2026-01-04T20:30:00-05:00.
SELECT * FROM market_factor_values
WHERE epoch_ns(timestamp_utc) = epoch_ns(CAST(? AS TIMESTAMPTZ));

-- For nanosecond parameters, bind an integer UTC epoch nanosecond value, e.g. 1767576600000000001.
SELECT * FROM market_factor_values
WHERE epoch_ns(timestamp_utc) = CAST(? AS BIGINT);

-- Bar start timestamps in market_bars are TIMESTAMPTZ; join on the same instrument and timestamp.
SELECT f.* FROM market_factor_values AS f
JOIN market_bars AS b
  ON f.instrument_id = b.instrument_id
 AND f.frequency = b.frequency
 AND epoch_ns(f.timestamp_utc) = epoch_ns(b.timestamp_utc);
```

Closed intervals can use `BETWEEN` comparing two similarly normalized bounds. Fixed UTC nanosecond timestamps can also directly use same-type literals such as `TIMESTAMP_NS '2026-01-05 01:30:00.000000001'`. The microsecond precision of existing Bar columns determines exact joinable timestamps; whole-minute Bars hit only whole-minute factor keys.

### Identity Computation and Freeze Granularity Conventions

`compute_factor_identity_hash(...)` computes UTF-8 SHA256 (schema `"market_factor_identity.v1"`) over canonical JSON (`sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False`) containing the following fields:

1. `factor_id`, `factor_class` (fully qualified name + MRO/bridge/class source `source_sha256`), `params` (`_get_cache_inputs()` strict JSON params and auxiliary DataFrame digests);
2. `frequency`, `output_frequency`, `session_view`, `analysis_mode`, `bucket_strategy`;
3. `calendar_hash` (single hash or per-instrument `{instrument_id: hash}`) and optional `rth_reference_calendar`;
4. `source_identity` (data source metadata, `data_version`, `source_build_id`; continuous contracts also include `adjust` and `roll_build_ids`);
5. `code_version` (`resolve_code_version()`).

**Freeze granularity conventions (6.5b):**
1. **Fields kept invariant during incremental append**: As long as factor definition (`factor_id`, `factor_class`, `source_sha256`, `params`), grid parameters (`frequency`, `output_frequency`, `session_view`, `analysis_mode`, `bucket_strategy`), code version (`code_version`), calendar span (`calendar_hash`), and source dataset version (`source_dataset_version` / explicit `data_version`) remain unchanged, incrementally appending new trading sessions under `identity_scope="incremental"` preserves the same `factor_identity_hash`, while each row and `batches.jsonl` still faithfully record per-`(instrument_id, session_id)` `source_build_id`.
2. **Upstream `build-bars` rebuild changing `source_build_id`**:
   - Under the default `identity_scope="exact"`, per-session `source_build_id` is hashed directly into `factor_identity_hash`, so upstream rebuilds automatically produce a new `factor_identity_hash` version (coexisting under the same `factor_id` alongside older versions).
   - Under `identity_scope="incremental"`, for an **already-written `(instrument_id, session_id)`**, if upstream `source_build_id` changes, the writer rejects the write with `strict_source_build_id=True` (even if factor values did not change), preventing different build origins from silently mixing under one identity; callers must recompute under a new identity version.
3. **Handling `calendar_hash` when expanding calendar range**: `SessionCalendar.calendar_hash` includes the declared span `[start, end]`, so expanding the span inevitably alters `calendar_hash` and creates a new `factor_identity_hash`. Incremental append pipelines must fix a `SessionCalendar` span covering the entire research horizon at initialization (e.g., default `XSHG` span or an explicit annual/lifecycle span) and must not expand calendar bounds day by day; if expansion is genuinely needed, treat it as a new identity version.

### Pre-Write Validation, Bitwise Idempotency/Conflict, and Atomic Visibility

- **No `UPDATE`/`DELETE` interface**: `MarketFactorValueStore` exposes only `append_factor_values(...) -> FactorWriteReceipt`, providing no `update`, `delete`, or `overwrite` interfaces.
- **Pre-write validation**: A single batch permits only a unique `(factor_identity_hash, factor_id, frequency, session_view)`. Duplicate primary keys `(factor_identity_hash, instrument_id, timestamp_utc)` within a batch are rejected (`DuplicateKeyError`). `±inf`, naive or non-UTC timestamps, and invalid frequencies/views are rejected. Every non-empty write requires `calendar` (CLI enforces `--calendar`) and validates `session_id == SessionCalendar.session_at(timestamp_utc, session_view).session_date` row by row. First registration of a `factor_identity_hash` must include a verifiable `identity_record` (recomputing SHA256 of canonical `identity_payload_json` matches `factor_identity_hash`); missing or failing verification is rejected immediately, never writing placeholder identities.
- **Bitwise float comparison and DuckDB `NaN`/`NULL` normalization**: `canonical_float_bits` maps all `NaN`/`NULL` values uniformly to the canonical missing sentinel (`0x7FF8000000000000`), normalizes `-0.0` to `+0.0`, and is strictly sensitive to `1-ULP` differences. Idempotency and conflict detection align strictly by logical primary key `(factor_identity_hash, instrument_id, timestamp_utc)` (scanning candidate shards by timestamp range/partition without skipping conflict checks via `session_id` set intersection). DuckDB SQL comparisons use `sql_canonical_float` (`NULLIF(..., CAST('nan' AS DOUBLE))`). Rewriting identical values under the same identity is a pure no-op (`inserted=0`). Any key value conflict (including `1-ULP` or `NaN`↔finite) rejects the whole batch (`FactorValueConflictError` with `factor_id`, `factor_identity_hash`, `conflict_count`, and up to 5 examples), and error paths clean up uncommitted target shards for zero partial writes.
- **Atomic publication and read-only visibility**: Data is written first to `.staging-*`, moved via `os.replace` into `parquet_data/`, and then committed by appending to `identities.jsonl` and `batches.jsonl` in order under `LOCK_EX` (if a trailing unterminated partial line exists in a ledger, readers treat it as uncommitted and return committed rows normally, while subsequent writers truncate the uncommitted trailing fragment under lock before appending; mid-file corrupted lines still error directly). `read_factor_values` and `create_view` **read only the committed shard path list in `batches.jsonl`** (using `hive_types={'factor_id': 'VARCHAR', 'frequency': 'VARCHAR', 'year_month': 'VARCHAR'}`) and never glob-scan uncommitted shards or `.staging-*`. Queries filtering only by `factor_identity_hash` look up `(factor_id, frequency)` via the ledger first and inject partition filters to scan only target partitions. `verify_store()` performs read-only verification of ledgers vs on-disk shards and reports any uncommitted shards, `.staging` remnants, missing shards, row count mismatches, unregistered identities, or corrupted/unterminated ledger lines.
- **Non-intrusive FactorBase integration**: `save_bar_factor_values(factor, store, ...)` does not modify `utils/factor_base.py`. It does not assume `factor.market_bars.attrs['build_ids']` exists: it reads explicit arguments first, then `attrs`, otherwise actively queries `bar_build_log` / `bar_catalog.build_id` read-only; if none is available, it errors explicitly and never silently writes empty strings.
- **Future monthly shard compaction constraint**: If compaction of small shards in closed months is added later, it may only read committed shards under the same `(factor_id, frequency, year_month)` to produce a new compacted shard and atomically update the ledger record, without altering any logical row content or overwriting/losing batch audit records (not implemented in 6.5b).

### CLI Entry Points

```bash
python3 -m tools.agent_harness.cli write-factor-values --factor-values-store work/store \
  --input work/factors.csv --factor-id alpha_001 --frequency 15min \
  --analysis-mode time_series --bucket-strategy segment_anchored --calendar XSHG \
  --calendar-start 2026-01-05 --calendar-end 2026-01-05 --source-build-id build-1
python3 -m tools.agent_harness.cli read-factor-values --factor-values-store work/store \
  --factor-identity-hash <sha256> --list-identities
python3 -m tools.agent_harness.cli verify-factor-values --factor-values-store work/store
```

All three require `--factor-values-store <dir>`, support `--dry-run` / `--json-out`, and follow `EVAL_POLICY.md` exit codes (`0` success/dry-run, `2` precondition failure, `3` execution failure, `4` conflict rejection or `verify_store()` failure).

## MarketSlot and Factor Value Store

Both `time-series-analysis` and `single-factor-analysis` can evaluate against Slot configs using the same JSON. `slot` or `slot_config` accepts an inline `SlotConfig` object or a YAML/JSON path, and `--slot` accepts a config path. `slot_id` or `--slot-id` verifies the instance ID. Passing only the `jq_ashare_local` ID uses that native Slot's default configuration. Native Slots open read-only quote snapshots via `slot_db`. Relative source paths in declarative Slots resolve relative to the directory containing the `SlotConfig` file, while inline configs can specify a base directory with `slot_base_dir`.

Set `factor_store_root`, `factor_id`, `frequency`, `start_date`, `end_date`, and `analysis_mode` together. Dates are inclusive session labels, `frequency` defaults to `1d`, and evaluable frequencies depend on data provided by the Slot. `instruments` narrows the run to specified instruments. When multiple registered identities exist for the same Slot, frequency, and factor ID, `factor_identity_hash` must be provided. The factor values' config hash, calendar, and UTC keys must match the Slot. Configs can specify execution offset, profile overrides, and tradability masking via `entry_offset_bars`, `execution_profile`, and `apply_tradability_mask`. Evaluation prices are bounded by the requested date range. Slot mode supports `--results-db` persistence, and `read-bar-evaluations --slot-id <id>` filters by published Slot. Daily evaluation on `jq_ashare_local` retains historical static adjusted prices from price tables and preserves execution endpoints, while `factor` on the PIT signal view is handled independently. Default `entry_offset_bars` is 1 and may be explicitly set to 0. Daily cross-sectional summaries provide trading-day close UTC, quantile labels, and per-day quantile turnover in `splits.<split>.turnover.1d`.
