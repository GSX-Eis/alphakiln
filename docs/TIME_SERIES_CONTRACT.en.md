# Time-Series Research Contract

English · [简体中文](TIME_SERIES_CONTRACT.md)

## Stage 6.6: Bar Evaluation Ingestion (`bar_evaluation_*`, `--results-db`, Read-Only Query & Monitoring)

Implemented by [`utils/bar_evaluation/`](../utils/bar_evaluation/__init__.py) and the read-only monitoring page [`utils/bar_evaluation_app.py`](../utils/bar_evaluation_app.py). Zero SQLite introduced, and zero changes to daily `factor_analysis_results`, `factor_values`, `price_data_daily`, `price_data_5m`, or existing cache keys.

### Schema and Dual-Mode Compatibility

Results are written to an explicitly specified DuckDB database. On first write, the following five Bar tables are created; all other tables remain untouched.

1. **`bar_evaluation_runs`** (one row per evaluation; primary key `identity_hash VARCHAR PRIMARY KEY`, i.e., `result_identity.identity_hash`):
   - Mode & grid: `analysis_mode`, `frequency` (single frequency stored as a string such as `'1min'`; multiple frequencies as a canonical JSON array), `view`, `boundary_policy`, `bucket_strategy`, `calendar_id`, `calendar_hash`;
   - Identity & version: `config_hash`, `input_file_hashes` (JSON), `data_identity` (JSON faithfully recording source, `data_versions`, and existing `build_id`/`build_ids`/`roll_build_ids`/`continuous_futures` without fabricating missing fields), `code_version`, `code_version_source`, `result_schema_version`;
   - Statistics & artifact evidence: `exclusion_summary` (JSON), `summary_path`, `summary_sha256`, `per_bar_labels_path`, `per_bar_labels_sha256`, `ic_by_horizon_path`, `ic_by_horizon_sha256`, `quantile_stats_path`, `quantile_stats_sha256`, `run_id`, `ingested_at_utc` (`TIMESTAMPTZ`).
   - v2 adds nullable columns `has_split BOOLEAN` indicating whether train/OOS splitting was used, `split_config_json VARCHAR` storing per-split metadata excluding `horizons`, `trial_ledger_json VARCHAR` storing the candidate ledger, and `calibration_summary_json VARCHAR` storing standard-table `interval_usability`. Read-only queries decode the JSON text.
   - `per_bar_labels.csv` is **not ingested** into the database; only its path and SHA256 are recorded in `bar_evaluation_runs`.
2. **`bar_evaluation_ic`** (primary key `(identity_hash, row_index)`):
   - Uses a **union-of-columns + nullable + `analysis_mode` column** layout to accommodate both `time_series` (`TS_IC_COLUMNS`) and `cross_sectional` (`CS_IC_COLUMNS`) modes; columns exclusive to the inactive mode are stored as `NULL`.
3. **`bar_evaluation_quantiles`** (primary key `(identity_hash, row_index)`):
   - Uses a **union-of-columns + nullable + `analysis_mode` column** layout to accommodate both `TS_QUANTILE_COLUMNS` and `CS_QUANTILE_COLUMNS`; columns exclusive to the inactive mode are stored as `NULL`.
4. **`bar_evaluation_cross_sections`** (primary key `(identity_hash, row_index)`):
   - Corresponds to `CS_COLUMNS`; rows are populated only in `cross_sectional` mode (`signal_timestamp TIMESTAMPTZ NOT NULL`), while `time_series` mode writes 0 rows.
5. **`bar_evaluation_split_metrics`** (primary key `(identity_hash VARCHAR, row_index BIGINT)`):
   - Each row corresponds to one horizon statistic of one split in `summary.json`. `split`, `frequency`, `interval_method`, and `calibration_status` are non-null `VARCHAR`; `instrument_id VARCHAR` is null on cross-sectional rows. `horizon_bars`, `split_purged_count`, and `n_observations` are non-null `BIGINT`.
   - `ic`, `n_dependence_adjusted`, `interval_lower`, and `interval_upper` are nullable `DOUBLE`. `ic_reason` and `p_value_method` are nullable `VARCHAR`. `descriptive_stats_usable` and `significance_interpretation_usable` are non-null `BOOLEAN`. `p_value`, `adjusted_p_value`, `inference_adjusted_p_value` are nullable `DOUBLE`, and `significant` is nullable `BOOLEAN`.
   - `fit_identity_json VARCHAR` stores the available training fit identity, and `metrics_json VARCHAR NOT NULL` stores the full statistics and calibration evidence for that row; both columns are stored as JSON text. When a candidate uniquely corresponds to an evaluation stream, its adjusted p-value and significance verdict are saved on the candidate-selection split. Lightweight evaluations write 0 rows to this table.

### Explicit Migration of Legacy v1 DuckDB

Ingestion accepts only published `bar_evaluation.v2` artifacts. Before writing, it verifies required tables, column types, and primary keys in the DuckDB main schema. When a v1 database lacks v2 columns or tables, the write transaction rolls back and the Harness returns exit code `2` with a migration prompt. v1 databases containing the original four tables can still be queried read-only, returning `null` for newly added run columns and empty inference rows.

1. Pause writes to the results database, close connections, and keep a snapshot of the closed legacy database.
2. Run migration on the explicitly specified existing database or a working copy of it:

   ```bash
   python -c 'import sys; from utils.bar_evaluation_store import migrate_bar_evaluation_db; migrate_bar_evaluation_db(sys.argv[1])' work/bar-evaluation/results.duckdb
   ```

3. Verify historical identities and rows with `read-bar-evaluations`, verify with `monitor-refresh` that `bar_evaluation_split_metrics` exists, and confirm newly added columns on legacy runs are `null`. Resume v2 writes after verification.

Under an exclusive write lock on the same database, migration validates the original four tables and primary keys, adds the nullable columns and split table in a single transaction, and is idempotent. Existing record versions and artifact hashes remain unchanged, and historical rows are not backfilled with inference. Any validation or DDL failure rolls back the transaction. If reverting to the legacy database after migration commits, close connections and restore from the pre-migration snapshot; preserve the migrated database first to retain any subsequent v2 writes so that evidence is not lost upon snapshot restore.

### Write Rules, Lock Selection, and Idempotency/Conflict Semantics

- **Rationale for write-lock choice**: Write serialization reuses `utils.duckdb_results_writer.acquire_exclusive_write_conn` (`fcntl.flock` on `<db>.write.lock` + DuckDB file-lock retry + `_reject_sqlite_file`) instead of `utils.data_store.write_store`, because `write_store` creates and updates `meta.*` catalog and cache-version tables, violating Stage 6.6's isolation boundary of "managing only `bar_evaluation_*` tables and touching no other table in the database". When the database is held by another process, it follows that retry/wait mechanism without silently skipping.
- **Publication verification**: Before ingestion, only published artifacts (`summary.json` and all three CSVs must exist) are read. Callers must supply all four Harness-published SHA256 digests via `artifacts` or `expected_hashes`; missing or malformed digests are rejected immediately. It recomputes `sha256_file` on all four files and matches them, verifies `ResultIdentity.identity_hash()` recomputation, checks consistency of statistics, counts, and identities between CSVs and `summary.json`, and validates split grids, intervals, and candidate ledgers. After acquiring the write lock, it re-verifies that the four files did not change during parsing or waiting; any mismatch is rejected immediately.
- **Persistence target validation**: An existing target must be a regular file with a native DuckDB header (`DUCK` signature at offset 8); CSV, JSON, empty files, and other non-native formats are rejected with exit code `2` before opening the database, leaving the original file untouched. File extension is not used as the criterion. After acquiring the write connection, `current_database()` and `PRAGMA database_list` must confirm that the active database corresponds to the explicitly specified persistent file, rejecting in-memory or other databases before starting the write transaction. Precondition failures on regular targets still revoke the evaluation completion marker.
- **Single-transaction atomicity**: Table creation, idempotency/conflict checking, and `INSERT` across all five tables execute inside one DuckDB `BEGIN TRANSACTION ... COMMIT` transaction; any error immediately executes `ROLLBACK`, leaving zero residual rows. No `UPDATE` or `DELETE` interfaces are provided.
- **Idempotency and conflict detection**: Comparisons normalize `DOUBLE` `NaN`/`NULL` uniformly (`-0.0` normalized to `+0.0`, compared by IEEE-754 bit pattern) and compare JSON fields by parsed structure. When all semantic fields under the same `identity_hash` (including the 4 SHA256 digests and config/data/calendar identities) and all rows in `bar_evaluation_ic`, `bar_evaluation_quantiles`, `bar_evaluation_cross_sections`, and `bar_evaluation_split_metrics` match completely, the operation is a pure no-op (`status='noop'`, table row counts unchanged, initial `ingested_at_utc` and `run_id` preserved). Any difference in any field or metric raises `BarEvaluationConflictError(ValueError)` and rolls back.

### CLI Argument Precedence, Exit Codes, and Dashboard Startup

- **`--results-db` argument and precedence**:
  - Both `time-series-analysis` and `single-factor-analysis` routed to the Bar path support optional `--results-db <path>`, or `results_db` in config JSON (top-level or inside the `time_series_analysis` block).
  - When both are present, **CLI `--results-db` takes precedence** (resolved relative to the caller's working directory), while config `results_db` resolves relative to the repository root. `results_db` is stripped from `resolved.json` before passing to the subprocess `tools/agent_harness/time_series_analysis.py` so it does not affect `config_hash`. When neither `--results-db` nor config `results_db` is specified, `bar_evaluation.v2` artifacts are published normally without creating a DuckDB file.
  - Daily `single-factor-analysis` preserves legacy factor calculation, stock pool, and `execution_result.v1`. When `--results-db` is explicitly passed, the factor and price snapshot from the same run are handed to the default A-share Slot, published per factor and stock pool, and written to the five tables. Per-write outcomes appear in `metrics.results_db.runs`, and a single group also provides `identity_hash` and `status`.
  - After subprocess evaluation succeeds, the parent process performs ingestion: on success, Harness `metrics["results_db"]` records `path`, `identity_hash`, and `status` (`inserted` or `noop`).
  - **Output path isolation**: Before any completion-marker cleanup, subprocess publishing, or Harness/JSON mirror writes, the results DB is rejected if it collides with the four evaluation artifacts, Harness attempt/run summary, `config/resolved.json`, `output_bindings.json`, or `--json-out` (including symlinks, hardlinks, and file/directory ancestor conflicts). Both CLI- and config-specified databases are protected; dry-run, fake-result, read-only queries, and daily compatibility paths likewise cannot overwrite the database via mirrors. Path conflicts return exit code `2`, emit failure JSON to stdout only, and **write no error mirrors or Harness files and do not delete completion markers**.
  - On DB write failure, `evaluation/summary.json` is revoked per existing rules, and distinct failure codes per `EVAL_POLICY.md` are returned:
    - Exit code `2` (`bar_evaluation_store_precondition_failed`): invalid path, legacy DB schema, non-DuckDB file, or published artifact/SHA256 verification failure;
    - Exit code `4` (`bar_evaluation_store_conflict`): content conflict under the same `identity_hash` (`BarEvaluationConflictError`);
    - Exit code `3` (`bar_evaluation_store_write_failed`): other DuckDB write execution errors.
- **Read-only queries and monitoring**:
  - `read-bar-evaluations --results-db <path>` supports `--identity-hash`, `--analysis-mode`, `--frequency`, `--calendar-id`, `--start-utc`, `--end-utc` (closed interval filter on `ingested_at_utc`, accepting `YYYY-MM-DD` or timezone-aware UTC timestamps), and `--json-out`. Opens DuckDB with `read_only=True`. Missing database, non-DuckDB file, or missing original four required tables returns exit code `2`.
  - Inference filters support `--split {full,train,oos}`, `--calibration-status {uncalibrated,calibrated_pass,calibrated_fail}`, as well as `--descriptive-stats-usable`, `--significance-interpretation-usable`, `--has-trial-ledger`, and their corresponding `--no-...` forms. Matching runs return standard tables and filtered split rows. Lightweight runs without inference rows can match on standard-table calibration usability; when `--split` is specified, only inference rows match.
  - `monitor-refresh --database-path <path>` reports per-table `exists` and `row_count` for all five tables under `metrics.bar_evaluation`, plus `run_count` and `latest_ingested_at_utc`. `all_tables_exist` checks the original four tables for backward compatibility with legacy databases. Empty databases or databases without Bar tables still return exit code `0` with `any_table_exists=false`.
- **Legacy read-only Streamlit viewer startup (`[legacy-viz]`)**:
  ```bash
  streamlit run utils/bar_evaluation_app.py -- --results-db work/results.duckdb
  # Or via environment variable (CLI --results-db takes precedence over environment variable):
  QUANT_BAR_RESULTS_DB=work/results.duckdb streamlit run utils/bar_evaluation_app.py
  ```
  The page filters by evaluation mode, frequency, calendar, and run, displaying raw statistics, identities, candidate ledgers, and per-split ICs, intervals, calibration, and significance gates. Both the page and queries open the database with `read_only=True`; importing the module does not trigger a database connection.

## Stage 6.5b: Minute Factor Value Storage (`market_factor_values`, Option B)

The default storage scheme (selected for Stage 6.5a) is implemented by [`utils/market_factor/`](../utils/market_factor/__init__.py) using **Hive-partitioned Parquet + `fcntl.flock`-protected append-only JSONL ledgers + DuckDB read-only views**. Zero SQLite introduced (following the DuckDB-only storage contract), and zero changes to daily `factor_values`, `factor_analysis_results`, `price_data_daily`, `price_data_5m`, or existing Parquet exports.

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

## Stage 6.4b: Domestic Futures Bucketing Recommendation and Local Verification

Under Option A approved at Stage 6.4b, `BarSchedule` preserves the behavior of "raising an error when `bucket_strategy` is not explicitly specified for domestic futures", while `utils.time_axis` (`utils/time_axis/futures.py`) records the project-level recommendation `RECOMMENDED_DOMESTIC_FUTURES_BUCKET_STRATEGY = 'segment_anchored'` and helper `recommended_bucket_strategy(product_root=None)` for callers to pass explicitly (`config/futures_calendar_map.json` retains its pure product-calendar mapping structure; equity and CME behavior is unchanged).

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
4. The candidate universe comprises all registered, unexpired concrete contracts for the product, which must have `contract_month` and share the calendar. Unlisted status is never inferred from missing quotes. NULL open interest needed for a decision, missing sessions, or incomplete close buckets all error, naming `product_root`, session, and contract; batches are validated and written in a single transaction. Initial state takes the leader in the earliest session of the first confirmation window before applying N-day confirmation and forward-only constraints; subsequent incremental runs continue from the prior session's `to_contract`.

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

## Legacy and New Module Boundaries

`AlphalensRunner`, `TimeSeriesEvaluator`, and `BarCrossSectionalEvaluator` are compatibility entry points to the [Unified Evaluation Engine](EVALUATION_ENGINE.en.md). `ForwardReturnsCalculator` selects the daily close-to-close convention in the unified label layer, while Bars use the open-to-close convention. Equity daily `TradingCalendar` preserves its existing interface and frozen fingerprint; see [Trading Calendar](TRADING_CALENDAR.en.md). Evaluation entry points specify `analysis_mode` explicitly. Time-series studies compute IC along time per asset, while cross-sectional studies compute IC across assets at the same signal timestamp.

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

`instrument_metadata` is keyed by `instrument_id` and includes `asset_class, exchange, timezone, contract_expiry, price_adjustment, point_value, rth_reference_calendar`, plus nullable columns `calendar_id, product_root, contract_month` (month as `YYYY-MM`). Inside an explicit-connection transaction, the importer idempotently adds columns with `ALTER TABLE ADD COLUMN IF NOT EXISTS`; old rows remain null, and readers are compatible with unmigrated legacy tables. Domestic futures resolve by explicit `calendar_id` or product root in `config/futures_calendar_map.json`. Overseas futures product roots must declare both `calendar_id` and `rth_reference_calendar`. Stock `point_value` defaults to 1 when omitted; futures must declare expiry month/date and a positive multiplier, adjustment may only be `none`, and Bar `factor` may only be null or 1. Raw ingestion rejects continuous/dominant codes; see Stage 6.4a for continuous-derived reads. The primary key of `market_bars` is `(instrument_id, timestamp_utc, frequency)`, storing UTC Bar start times as `TIMESTAMPTZ` and keeping `money, factor` alongside standard Bar fields.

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

## Bar-Level Evaluation and CLI

`TimeSeriesEvaluator(analysis_mode='time_series')` computes Spearman IC (average ranks for ties) independently per instrument, frequency, and holding length, then aggregates mean and median across instrument ICs. In the standard IC table, `non_overlapping_ic` sorts by candidate signal timestamp and samples every `h` Bars first, then filters valid records—never dropping excluded rows before striding. Default `min_ic_samples=3`; constant factor, constant return, and insufficient samples report `constant_factor`, `constant_return`, and `insufficient_samples` respectively with IC set to null. Full-sample `qcut(..., duplicates='drop')` does not break ties, reports actual bucket count, and fixes quantile scope to `quantile_scope='full_sample_descriptive_only', descriptive_only=true`, so it must not be used as a tradable bucketing rule.

`BarCrossSectionalEvaluator(analysis_mode='cross_sectional')` computes cross-sectional IC using only `status='valid'` instruments at each `(frequency, horizon_bars, signal_timestamp)`, then equal-weights across time to report `mean_ic, median_ic, std_ic, icir, positive_ic_ratio`. Standard deviation uses `ddof=1`; ICIR is null when fewer than two valid cross-sections exist or standard deviation is zero. Default `min_cross_section_size=3`; insufficient instruments, constant factor, or constant return report the corresponding unestimable state. Per-cross-section candidate/valid/excluded counts and statuses are saved in `cross_sections` of the evaluation summary. Quantile buckets are computed per cross-section and equal-weighted over time with scope `cross_sectional_time_aggregated`. When duplicate values reduce the bucket count in some cross-sections, higher buckets aggregate only across cross-sections where that bucket actually exists; consumers should inspect `cross_section_count`, `min_actual_quantiles`, and `max_actual_quantiles` rather than assuming uniform coverage across buckets. Both lightweight and inference runs report the full-sample descriptive statistics above in standard tables; when inference is enabled, the same summary also reports expected-grid statistics and candidate evidence.

```bash
python3 -m tools.agent_harness.cli time-series-analysis --config work/minute-bars/nq.json
# The same Bar config can also be routed via single-factor-analysis --config
```

Configs are JSON objects using either top-level fields or a `time_series_analysis` block (fields inside the block take precedence over identically named top-level fields; choosing `calendar` or `calendar_by_instrument` inside the block also replaces the alternative top-level calendar setting). NQ synthetic quote example:

```json
{
  "analysis_mode": "time_series",
  "bars_csv": "work/minute-bars/nq.csv",
  "calendar": "NQ",
  "start_date": "2026-12-01",
  "end_date": "2026-12-02",
  "view": "ETH",
  "horizons": [1, 5, 15, 60],
  "entry_offset_bars": 1,
  "n_quantiles": 5,
  "min_ic_samples": 3
}
```

Quotes may supply `factor_value` inline; separate factor files are specified via `factors_csv` and joined on `(timestamp_utc, instrument_id)` (also accepting `(timestamp, symbol)` aliases). When an external factor file is provided, it takes precedence and missing factors do not fall back to quote values. Every external value must already be available at its signal Bar's actual end timestamp; evaluation entry points reject unaligned factor tables carrying `signal_available_at[_utc]`, `available_at[_utc]`, `published_at[_utc]`, or `high_tf_bar_end`. Provide raw feature Bar end and release timestamps per instrument to `backtest_and_analysis.evaluation.split.align_released_features`, query available values at the downstream calendar's actual signal Bar end timestamps, and submit factor values keyed by signal Bar start timestamp and instrument. For cross-section, change `analysis_mode` to `cross_sectional` and optionally configure `min_cross_section_size`. Multi-market configs can replace `calendar` with `"calendar_by_instrument": {"NQZ26": "NQ", "000001": "XSHG"}`; every instrument must be mapped, sharing the declared `start_date/end_date` coverage. NQ/ES require explicit coverage dates; XSHG falls back to its verified default coverage when undeclared. ETH/RTH is determined by the calendar, and out-of-view signals do not enter candidate or exclusion counts. Calendar coverage overruns reject execution.

`--bars-csv, --factors-csv, --analysis-mode, --view, --calendar, --horizons 1,5,15,60, --entry-offset-bars, --n-quantiles` override config values; `--calendar` overrides the entire instrument mapping. CSV paths and config `output_dir` resolve relative to the repository root (not relative to the config file directory); CLI `--output-dir` resolves relative to the caller's working directory. Inputs are restricted to caller-specified local CSVs. `single-factor-analysis` routes to the Bar path when `bars_csv` appears in config, a `time_series_analysis` block exists, top-level `analysis_mode='time_series'` is declared, or `--bars-csv` / `--analysis-mode time_series` is passed on the CLI. Explicit Bar requests missing CSVs fail precondition validation on that branch; empty or invalid blocks are also validated by the Bar branch without falling back to daily execution. Configs declaring none of these Bar intents continue on the legacy daily entry point, including configs containing only `analysis_mode='cross_sectional'`. In Bar mode, `analysis_mode` must always be specified explicitly; missing or invalid values return `missing_analysis_mode` or `invalid_analysis_mode` (exit code 2) and are never inferred from asset count.

Harness options `--run-id, --output-root, --json-out, --dry-run, --fake-result, --timeout-sec` are reused. Dry-run and fake runs neither read CSVs nor clean up evaluation artifacts; real execution is bounded by subprocess timeout. Default evaluation directory is `evaluation/` under the current attempt; `--output-dir` (or config `output_dir`) overrides it, except if it equals the Harness attempt directory or its run-level directory, in which case attempt `evaluation/` is still used to avoid overwriting wrapper summaries at any level. Targets that are regular files or completion markers that are directories return structured precondition errors (exit code 2) without deleting user files or recursively removing directories; cleanup exceptions are recorded in `error.details`. Preview, fake, and real executions all validate `--json-out` before writing summaries; pointing at an evaluation artifact returns exit code 2 while preserving existing artifacts and completion markers. `diagnostics_report.csv`, `diagnostics_report.md`, and retired sidecar filenames also participate in collision checks as reserved paths; if an output directory contains legacy sidecar files, choose a new directory for reruns to preserve historical evidence. Default Harness summaries and run-level navigation follow the Harness output layout in `docs/PUBLIC_SCOPE.md`.

| Standard File | Content / Harness `artifact_type` |
|---|---|
| `per_bar_labels.csv` | All candidate `LabelRecord` fields and factor values / `per_bar_labels` |
| `ic_by_horizon.csv` | Per-asset and summary IC for time series, or time-aggregated IC for cross-section / `ic_by_horizon` |
| `quantile_stats.csv` | Quantile bucket sample counts, mean/median returns, positive return ratio, and actual bucket count / `quantile_stats` |
| `summary.json` | Config, identity, standard statistics, split inference, gates, and candidate ledger / `evaluation_summary` |

CSV timestamps are ISO8601 UTC `Z`, and uncomputable numbers in JSON are `null`. Each of the four files records its absolute path and SHA256, and core summaries are copied to Harness `metrics`. Evaluation `summary.json` is published last atomically as the sole completion marker, separate from top-level Harness `summary.json`. After path checks pass, real retries clean the explicit target's stale completion marker before reading CSVs; even if config parsing fails, `--output-dir`'s explicit marker is cleaned. Execution failures or timeouts revoke the completion marker. Old CSVs may remain for diagnostics and must be consumed together with the current completion marker.

### In-Depth Time-Series Diagnostics Report

Use `time-series-analysis --config <path> --diagnostics-report`, or set the JSON boolean field `"diagnostics_report": true`. This option applies to `time_series`, and diagnostics directly reuse the expected-grid statistics of that evaluation. Full-sample reports use `time_series_diagnostics.v1`, and configs with a train/OOS split use `time_series_diagnostics.v2`. Both evaluation `summary.json` and Harness `metrics.diagnostics_report` carry the same report; split diagnostic CSVs add `split` and `split_purged_count` columns, and Markdown displays train and OOS separately. Candidate and exclusion counts are based on pre-purge labels, with purge counts reported separately. `diagnostics_report.csv` and `diagnostics_report.md` register SHA256 digests under `diagnostics_report_csv` and `diagnostics_report_markdown` and are published before the completion marker. CSV `scope` values are `overall`, `bucket`, or `offset`, with `index` correspondingly empty, 1-based bucket number, or 0-based grid offset. Uncomputable numbers are represented as `null` in JSON, empty fields in CSV, and dashes in Markdown. Explicit `--results-db` persists main-contract standard statistics and inference fields, while diagnostic reports remain as published artifacts.

For each `(instrument, frequency)` pair, the selected view's expected grid spans from the first to the last candidate signal, including intermediate missing-Bar slots. On that grid, each holding period reports valid sample counts, Spearman IC, and statuses across all `0..h-1` offsets, verifying that actual holding intervals do not overlap within each offset. Candidate and exclusion counts follow standard `LabelRecord` classification. Block bootstrap resamples on the grid and re-ranks on valid pairs. By default, block length is chosen automatically with lower bound `h` per holding period; it may be set explicitly via `bootstrap.block_length`, and interval interpretation should use the actual `bootstrap.block_length` recorded per horizon in the report. Without a split config, even when block length is specified, full-sample diagnostics still use `time_series_diagnostics.v1`. Other defaults are seed 0, 999 draws, at least 900 valid replicates, and two-sided 95% intervals. Overall and each descriptive quantile bucket report directional hits, denominators, up-baseline rate, lift, conditional return percentiles P5/P25/P50/P75/P95, and the four tail means; `diagnostics_report.return_unit` and the first line of `diagnostics_report.md` (`Returns are in {return_unit}.`) strictly follow the evaluation's `return_unit` (CSV defaults to `percent`, while Slot publishes `percent` or `decimal` per its execution profile). Full-sample v1 reports use descriptive buckets; train/OOS acceptance is detailed in [Unified Evaluation Engine Section 16](EVALUATION_ENGINE.en.md#16-s7-time-series-diagnostics-and-nq-1min-acceptance). S7 NQ 1min reports mark `real_market_data_used=false`; real NQ 1min runs are backfilled once the external drive is mounted.

### MarketSlot and Factor Value Store

Both `time-series-analysis` and `single-factor-analysis` can evaluate against Slot configs using the same JSON. `slot` or `slot_config` accepts an inline `SlotConfig` object or a YAML/JSON path, and `--slot` accepts a config path. `slot_id` or `--slot-id` verifies the instance ID. Passing only the `jq_ashare_local` ID uses that native Slot's default configuration. Native Slots open read-only quote snapshots via `slot_db`. Relative source paths in declarative Slots resolve relative to the directory containing the `SlotConfig` file, while inline configs can specify a base directory with `slot_base_dir`.

Set `factor_store_root`, `factor_id`, `frequency`, `start_date`, `end_date`, and `analysis_mode` together. Dates are inclusive session labels, `frequency` defaults to `1d`, and evaluable frequencies depend on data provided by the Slot. `instruments` narrows the run to specified instruments. When multiple registered identities exist for the same Slot, frequency, and factor ID, `factor_identity_hash` must be provided. The factor values' config hash, calendar, and UTC keys must match the Slot. Configs can specify execution offset, profile overrides, and tradability masking via `entry_offset_bars`, `execution_profile`, and `apply_tradability_mask`. Evaluation prices are bounded by the requested date range. Slot mode supports `--results-db` persistence, and `read-bar-evaluations --slot-id <id>` filters by published Slot. Daily evaluation on `jq_ashare_local` retains historical static adjusted prices from price tables and preserves execution endpoints, while `factor` on the PIT signal view is handled independently. Default `entry_offset_bars` is 1 and may be explicitly set to 0. Daily cross-sectional summaries provide trading-day close UTC, quantile labels, and per-day quantile turnover in `splits.<split>.turnover.1d`.

### Market Database Calendars and Data Availability

A market database's `market_db_profile` declares `calendar_coverage` and `market_rules`. `calendar_coverage` is an inclusive local trading-date range. Ingestion validates the trading session each Bar belongs to, and a Slot's declared date range must fall within the database's coverage. UTC Bar keys remain defined by the corresponding session grid. When binding a Slot, `st_filter`, `price_limit`, and `t_plus` must match the provider's built-in execution rules; mismatch on any field raises `MARKET_DB_PROFILE_INVALID` detailing the field, declared value, and implemented value. Legacy databases adopted via sidecars run the same check. Research artifacts bind the profile version using `db_id` and `profile_hash`.

| Slot provider | `st_filter` | `price_limit` | `t_plus` |
| --- | --- | --- | --- |
| `jq_ashare_local` | `true` | `true` | `1` |
| `cn_futures`, `global_futures` | `false` | `false` | `0` |
| Declarative provider, e.g. `duckdb_table` | `true` when `is_st` is provided after auxiliary source mapping; `false` otherwise | `false` | `0` |

These three fields describe existing execution capabilities. The A-share execution mask still selects historical ST flags via `exclude_st`, compares quote limit-up/limit-down prices by buy/sell side, and enforces T+1 by entry vs current session when `entry_session_id` is provided. Futures masks check trading sessions along with active contracts, expiry dates, and delivery months. Declarative Slots check trading sessions and an optional custom `tradable` mask. For declarative Slots bound to a market database, binding reads the schema of `aux_features` and applies `column_mapping`, checking ST capability via a valid `is_st` column. VectorBT buy-order filtering defaults to using ST flags available prior to the trade timestamp; callers can explicitly pass `require_non_st=False`.

`bars_per_session` is currently the only `market_rules` field that directly drives the execution layer. VectorBT reads it at the matching intraday frequency to compute annualization, estimating from the calendar grid when omitted; daily and weekly frequencies use annual trading days and 52 weeks per year respectively.

`CrossMarketAttachSpec.db_ids` reserves a multi-database read interface. Future implementations should validate each database's profile individually, use read-only DuckDB `ATTACH`, and generate UTC `available_at_utc` on each calendar. For each decision timestamp, as-of alignment matches only the latest observation whose available time is less than or equal to that instant. Current cross-sectional preprocessing rejects mixing different physical databases or market domains. [Market Database Guide](MARKET_DATABASE_GUIDE.en.md)

### From Option B to Deployment Outputs

Factor values' `timestamp_utc` and `session_id` are jointly determined by the Slot's `BarSchedule`: daily keys are session closes and intraday keys are Bar opens. Intraday signals enter decisions no earlier than the Bar availability timestamp, and execution endpoints are resolved by the Slot's execution view and `ExecutionProfile`. Contract binding for native futures follows the roll schedule effective at each session.

Synthesis reads Option B v2 factor values by Slot, frequency, and `factor_identity_hash`. `StrategyBundle` binds Slot config, calendar, data fingerprint, execution parameters, factor identities, model, backtest returns, and execution results. Prior to export, `verify_strategy_bundle` validates all references and SHA-256 digests before targets check compatibility.

`signal_export` takes rebalance decision UTC timestamps, corresponding `session_id`, `instrument_id`, and `target_weight`. Long/short permissions come from the bundle, and order deltas are computed from explicit current positions or target-defined replay state. `jq_cloud` replays factor values and target positions using the frozen JoinQuant adapter and candidate runtime. Both output targets bind bundle hash and per-artifact SHA-256 digests in `deploy_manifest.json`.

### Unified Engine Parameters

[`evaluate_bars()`](../backtest_and_analysis/time_series/evaluator.py) takes raw Bars, an optional factor long table, `BarReturnLabeler`, and an explicit `analysis_mode`. Using the labeler and trading calendar, it constructs the expected grid, signal availability timestamps, and per-horizon `entry_timestamps` and `exit_timestamps`, then passes them to [`EvaluationEngine.evaluate()`](../backtest_and_analysis/evaluation/engine.py). Inference groups by `(frequency, instrument_id)` for time series or `frequency` for cross-section, calling the engine once per group and assembling both standard tables and split statistics from that single return value. Lightweight runs produce tables directly from observed samples; precomputed labels can be passed to the mode-matched descriptive evaluator.

| Parameter | Python API & JSON Config Semantics |
| --- | --- |
| `split` | Two timezone-aware bounds `train_end` and `oos_start`. Python API also accepts `SplitConfig`. |
| `bootstrap` | Time series only. Supports `block_length` (defaults to `"auto"`, or a positive integer), `n_boot` (default 999), `seed`, `min_valid_replicates` (default 900), and interval `alpha`. |
| `hac_lag` | Cross-section only. Defaults to `"auto"`, or a non-negative integer for a fixed Bartlett HAC window. Estimable intervals require per-horizon lag at least `h - 1`. |
| `direction`, `standardization` | Direction defaults to 1. Optional standardization applies only to time-series train/OOS splits. |
| `calibration_scenario` | Explicitly declares the dependence scenario so intervals match registered calibration evidence by method. The independent scenario for adaptive HAC is named `iid`, whereas fixed HAC uses `independent_null`. |
| `trial_selection` | Configures `method` and `alpha` for the candidate family, defaulting to `holm` and `0.05`. |
| `factor_id` | Candidate factor identifier in the ledger, defaulting to `factor_value`. Setting this field alone specifies only the candidate identifier. |

Any non-null entry among `split`, `bootstrap`, `hac_lag`, `direction`, `standardization`, `calibration_scenario`, or `trial_selection` in config requests expected-grid inference and the ledger. Valid empty objects (such as `"trial_selection": {}`) adopt that option's defaults. Python callers may also pass a pre-registered `trial_family`. Requesting diagnostics alone (Python `diagnostics=True` or Harness `diagnostics_report`) produces `full` inference statistics with `trial_ledger` set to `null`.

Cross-section aligns by frequency and actual signal availability time, using `per_cross_section` bucketing at each cross-section. Full-sample time series uses `full_sample_descriptive_only`. Split time series uses `fitted_on_train`, freezing quantile edges, direction, and optional standardization parameters on the training split per `(frequency, instrument)` and reusing the same `fit_identity` for train and OOS. Out-of-sample extreme values enter endpoint buckets, and empty buckets keep their numbering.

Splits align by actual signal availability time on the calendar. Embedded factors on incomplete current Bars are emitted as missing values and excluded from training fits and cross-sectional bucketing. Currently available factors lacking some future holding-period return still participate in signal bucketing and training fits. Training candidates whose scheduled exit is later than the first expected OOS signal's `signal_available_at` are purged per holding period; exits exactly at the boundary are kept. Even when the exit price is missing, boundary-crossing scheduled exits still count toward purges. Both train and OOS segments in every evaluation panel must contain expected signals. Time-series intervals verify each non-overlapping phase using holding intervals, and block resampling preserves grid gaps while re-ranking valid pairs in every replicate. Automatic block length must cover the current horizon's `h`; explicit integer block lengths must satisfy the lower bound across all horizons. Details on splitting and inference appear in [Unified Evaluation Engine](EVALUATION_ENGINE.en.md#14-train-and-out-of-sample-evaluation-interface).

### bar_evaluation.v2 Artifact Contract

[`inference.py`](../backtest_and_analysis/time_series/inference.py) assembles inference statistics and candidate families. [`artifacts.py`](../backtest_and_analysis/time_series/artifacts.py) always writes `result_schema_version="bar_evaluation.v2"` into evaluation `summary.json` and `result_identity`. The Harness copies summary fields into `metrics` (see frozen `config/resolved.json` for config).

- Top-level keys include `analysis_mode`, `frequency`, `return_unit`, `config`, `data_identity`, `calendar_identity`, `result_identity`, `ic_by_horizon`, `quantile_stats`, `cross_sections`, and `exclusion_summary`. `interval_usability` labels usability of the standard IC table by frequency, horizon, and instrument. When diagnostics are requested, the summary also includes `diagnostics_report`.
- CSV evaluations publish `frequency="bar"` and `return_unit="percent"`. Slot evaluations publish actual frequency and the execution profile's return unit, while `data_identity` records `slot_id`, `slot_config_hash`, `slot_data_fingerprint`, `sources`, `data_versions`, and quote coverage spans. Slot label CSVs contain raw execution endpoints along with `entry_return_price` and `exit_return_price`. `return_pct` and return-stat columns are interpreted per `return_unit`. Ingestion validates return rates from return endpoints while retaining raw execution prices in `entry_price` and `exit_price`.
- `evaluate_bars()` records `bucket_strategy`, covered dates, and RTH reference calendars for single or per-instrument calendars in `calendar_identity`. Even when `config` is omitted in Python publishing, ingestion can reconstruct the expected grid from labels once `calendar_hash` matches, recomputing gap-sensitive HAC statistics and calibration observations. Ingestion validation and run tables share the same bucketing strategy. When legacy artifacts omit strategy, ingestion falls back to publication config; explicit strategies conflicting with the artifact or other config items cause rejection. When an artifact records `null` while publication config specifies a strategy explicitly, ingestion determines `BarSchedule`'s default strategy from the verified calendar and actual label frequency, recording it only if config matches the default. When labels are empty, raw input instruments and frequencies verified via artifact hashes in summary `data_identity` are used.
- Lightweight evaluations emit `splits={}` and `trial_ledger=null`. Inference `splits` contains `full`, or `train` and `oos`. Each split provides `train_end`, `oos_start`, `quantile_scheme`, `fit_identity`, per-horizon `split_purged_count`, and `horizons` statistic rows. Each row records actual Bar frequency, holding period, and UTC grid bounds, along with corresponding IC, buckets, direction, and intervals. Time-series rows also include `intervals_verified` and non-overlapping phases, while `instrument_ic_summaries` aggregates multi-instrument ICs and per-phase ICs per frequency and horizon.
- `reason` inside `hac` or `bootstrap` explains estimability. `calibration_status` defaults to `uncalibrated`. When the declared scenario, estimation method, actual window, expected sample count, and nominal coverage match registered evidence, `calibrated_pass` or `calibrated_fail` and `calibration_evidence` are reported. Each row's `interval_usability` independently reports `descriptive_stats_usable` and `significance_interpretation_usable`. The latter also requires the interval to be estimable and registered calibration applicability conditions such as sample completeness and replicate counts to be met. `calibrated_pass` indicates only a match to a Registered Synthetic Calibration Domain; that conclusion does not automatically extrapolate to real-market heavy-tailed jumps or informative missingness outside calibration-matrix assumptions. See [Evaluation Policy](EVAL_POLICY.md#unified-evaluation-engine) and [Calibration Registry](EVALUATION_ENGINE.en.md#61-one-off-synthetic-calibration) for evidence and gates.
- UTC timestamps serialize as ISO8601, and uncomputable numeric values are represented as JSON `null` with corresponding reason codes retained.

### TrialLedger Candidate Registration and Adjustment

When requesting inference with a ledger, register all `(factor_id, horizon)` candidates in the config before evaluation—using training-split statistics when split, or `full` for full-sample runs. Python callers can create a `BarTrialFamily` covering all factors and horizons before inspecting results, then pass the same instance as `trial_family` with each factor's `factor_id`. Each call records only the horizons registered for that factor in that run. A shared family binds the full-sample or training window upon its first successful record; subsequent reuses must match training bounds in UTC. Manual recording should use a standalone candidate family.

`trial_ledger` provides `method`, `alpha`, `split`, `attempt_count`, `selection_complete`, and `best`. Per-candidate entries record the statistic, observation count `n_observations` (`n_effective` is the same value as a legacy field), interval, raw `p_value`, audit-adjusted `adjusted_p_value`, inference-adjusted `inference_adjusted_p_value`, `significant`, and `reason`. Raw p-values for single-stream cross-sectional candidates are computed from the HAC interval's distribution; `p_value_method` records `two_sided_student_t_hac` (auto window, effective degrees of freedom) or `two_sided_normal_hac` (fixed window). Significance interpretation remains subject to calibration gating. Adaptive HAC matches registered applicability domains by method version and verifiable observations such as grid, missingness pattern, and cross-section width. Synthetic applicability domains are registered for `ts_boot_adaptive_v2`, so intervals must match registered conditions to obtain `calibrated_pass`. Time-series intervals still do not provide raw p-values for independent tail testing, nor are raw p-values automatically combined when a single candidate spans multiple evaluation streams. Unevaluated candidates and candidates lacking raw p-values are listed in `pending_candidates` and `missing_p_value_candidates`, respectively. Holm or BH adjustment and `best` reporting run only when the entire family has raw p-values. See [Trial Ledger and Multiple Testing](EVALUATION_ENGINE.en.md#62-trial-ledger-and-multiple-testing-for-selection).

### Identity Binding

`ResultIdentity` is a frozen dataclass with the following fields:

| Field | Meaning |
|---|---|
| `config_hash` | SHA256 of frozen config |
| `input_file_hashes` | Input filename/path → SHA256 mapping |
| `calendar_hash` | SHA256 of frozen calendar |
| `code_version` | Code version, non-empty string |
| `result_schema_version` | Result schema version, non-empty string |

Hash fields are 64-character lowercase hexadecimal strings. File mappings are copied into read-only mappings upon construction to prevent identity drift from external dict mutations; paths bind using the raw strings supplied by the caller. `sha256_file(path)` reads raw file bytes in chunks without writing. `identity_hash()` serializes all fields to JSON (recursive key sorting, compact separators, ASCII escaping) and computes SHA256 over UTF-8 bytes; insertion order of input mappings does not affect the result, while changing any field alters the identity. CLI `config_hash` binds the config after merging CLI overrides using recursively sorted, compact JSON encoding; `input_file_hashes` uses resolved absolute CSV paths and re-checks before and after evaluation that source files did not change. `code_version` reads Git `HEAD`; if tracked files have uncommitted diffs relative to `HEAD`, `-dirty` is appended. If untracked `.py` files not ignored by Git exist under `backtest_and_analysis/`, `factor_synthesis/`, `factors/`, `data_pipeline/`, `utils/`, or `tools/`, `-dirty` is also appended. Official evidence should use committed versions. `calendar_hash` comes from the true calendar identity (including coverage, dependency versions, and override tables), binding the entire mapping when multiple markets use different calendars; `result_schema_version` uses the evaluator's current format version.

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
result = factor.evaluate_bar_factor(n_quantiles=5)
```

`session_rolling(data, column, window, min_periods=None, within_session=True, warmup_sessions=0, warmup_bars=0, aggregation='mean')` can also be imported directly from the bridge module. `min_periods=None` equals the full window. The full grid—not compressed observed Bars—must be passed. The grid comes from `expected_bar_opens`, keeping `NaN` for missing Bars, entire missing sessions, and missing close slots without forward-filling or interpolating. Intraday rolling is isolated by `(instrument_id, session_id)`, so night sessions crossing calendar midnight remain in the same group; midday/maintenance breaks have no expected Bars and occupy no missing slots. `within_session=False` allows rolling across sessions, still operating on expected slots and outputting `NaN` whenever the full window has a gap. Warmup counts per instrument from the first requested session: the first `warmup_sessions` trading sessions and first `warmup_bars` expected slots are set to `NaN`, taking their union. When pre-evaluation warmup is needed, shift the requested start back by enough trading sessions and then explicitly slice the formal evaluation interval; the framework neither guesses history length nor counts by calendar days or observed row counts.

| Mode | Interface and Output | Evaluation Integration |
|---|---|---|
| A: Minute time series | `get_bar_factor_frame()` → `(timestamp_utc, instrument_id, factor_value)` | `BarReturnLabeler` + `TimeSeriesEvaluator` |
| B: Minute cross-section | Same long table, explicit `cross_sectional` | `BarReturnLabeler` + `BarCrossSectionalEvaluator` |
| C: Session daily cross-section | `output_frequency='1d'` then `get_factor_values()` → `DatetimeIndex(name='date') × stock_code` | `AlphalensRunner.run(daily_factor, factor.get_session_daily_pricing())` |

Minute `get_factor_values()` returns a UTC wide table (preserving index name `date` for legacy cache compatibility), and `bar_factor_frame(wide)` converts losslessly to a long table without dropping `NaN`. Long-table outputs pass `validate_factor_frame`, rejecting duplicate keys, non-UTC timestamps, and infinite values. Default outputs cover the entire grid, fixing factor values to `NaN` on missing quote slots. `get_bar_factor_frame()` also sets derived values on incomplete current source Bars to `NaN`, shared by Python and three-column CSV replay. Label candidates remain observed Bars only. `evaluate_bar_factor` produces factors, labels, and evaluation from the same read snapshot; `label_config` forwards directly to the labeler (`horizons, entry_offset_bars, boundary_policy`), with view from `session_view`. For Harness CLI, write out `market_bars` and long-table CSVs and use `time-series-analysis --config ...`; artifact directories remain bound by the Harness.

Daily aggregation defaults to taking the last expected slot of each session rather than `groupby.last` skipping `NaN`. `session_daily_frame(..., aggregation=...)` can explicitly select intraday mean or other aggregations. `get_session_daily_pricing()` extracts session closes from the same grid, returning a `MultiIndex(asset, date)` Series bound to the shared `TradingCalendar`; instruments on different calendars are rejected from mixing into one daily cross-section and must be evaluated separately. Daily label/IC/quantile rules follow existing `AlphalensRunner` and `ForwardReturnsCalculator` completely.

Caching continues using explicit `_get_cache_inputs()`, disabling caching when dependencies are not fully declared. Identity binds mode, raw input/output frequency strings, view, all instruments and instrument-metadata digests, data version, source revision, per-instrument calendar hash / RTH reference calendar, label parameters, factor parameters and extra inputs, raw grid content, and implementation source. Legacy factors lacking new attributes treat them as `None`; caches cannot be reused across views, frequencies, modes, versions, or label definitions. Even toggling only ETH/RTH on identical underlying data must trigger recomputation.

## Extension Boundaries for Future Mining, Synthesis, and Training

The following interface specifications must be followed by future implementations; no mining, training, or OOS research is launched at this stage.

1. **Factor Mining (Symbolic / DSO Mining)**: Consumes the complete grid keyed uniquely by `(timestamp_utc, instrument_id)`, `session_id`, per-instrument calendars, and the `observed` mask; operators output standard factor long tables. `shift`, rolling, and lag operators must explicitly specify whether cross-session operation is permitted and operate on the expected grid—blindly shifting over observed rows is forbidden. Fitness explicitly specifies mode: time series reports full / non-overlapping IC per instrument with priority on the frozen non-overlapping convention; cross-section computes cross-instrument IC, ICIR, and quantile coverage at each timestamp. Direction, operator parameters, and fitness thresholds are selected within training, preserving all trials and missingness-reason counts.
2. **Factor Synthesis (Factor Synthesis)**: Minute tables use `(timestamp_utc, instrument_id, factor_name)` and daily tables use `(date, instrument_id, factor_name)`; mode, session, view, frequency, version, and label identity consistency are validated first before aligning by key. Missingness is preserved and reported rather than hidden via inner joins. Cross-sectional winsorization/standardization operates strictly across instruments at the same timestamp (or session date); time series estimates trailing statistics strictly over known historical windows per instrument without using full-sample mean/variance/quantiles. Weights and transform parameters may be fitted only on the training set, with validation and test reusing frozen parameters.
3. **Model Training (Model Training)**: Input feature keys, availability timestamps, and `LabelRecord` fields `signal_timestamp, signal_available_at, entry_timestamp, exit_timestamp, horizon_bars, status` are retained together. Excluded records do not enter supervised targets. Features must be known at `signal_available_at`; train/val/test must never be split solely by `signal_timestamp`.

**Purging (Overlap Removal)**: Treat a sample's information span as `[signal_available_at, exit_timestamp)`. A validation/test protection interval starts at the first expected signal's availability time and ends at that fold's maximum actual exit time. Purge training labels whose information span intersects the protection interval. For training samples prior to a validation fold, retain valid labels per horizon where `train.exit_timestamp <= val_first_signal_available_at`. When cross-validation permits training samples after a validation fold, also check their intersection with the protection interval above. Use UTC actual exit timestamps; across midday or maintenance breaks, take the exit Bar's end time from the trading calendar.

**Embargo (Buffer Zone)**: After the last validation/test signal, wait until that fold's maximum actual `exit_timestamp`, then enforce an embargo of at least the configured `embargo_bars` expected Bars or explicitly configured `embargo_timedelta` before allowing samples to re-enter subsequent training; boundary checks use `signal_available_at`. Bar embargoes advance along each asset's `SessionCalendar` under the selected view without counting midday breaks, maintenance breaks, or weekends as expected Bars; shared multi-asset models use a conservative common cutoff covering all assets' exit and embargo deadlines. Purge first and then Embargo; neither substitutes for the other. Each fold saves boundaries, label configs, calendar/data identities, and purged/excluded sample keys and reasons; held-out test sets remain isolated during tuning.

Minute DuckDB interfaces and local evaluation are not packaged into JoinQuant cloud single-file strategies; the builder retains local-read isolation rules, replacing those methods with explicit errors while preserving existing behavior for legacy daily and legacy `5m` JoinQuant adaptation paths.
