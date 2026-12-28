# Local Data Import

English · [简体中文](DATA_IMPORT.zh-CN.md)

The importers in this section only read files already saved locally and write them into a caller-specified DuckDB database. The importers include no JoinQuant downloaders, login logic, SDK dependencies, or online adjustment APIs; no JoinQuant account connection is required. Common JoinQuant fields and security code formats are preserved to facilitate importing existing exports.

## Entry Points

Run from the repository root, with paths supplied by the user. Place your own files in the `data/import` directories below first; the repository ships with no market or research data.

```bash
# Daily and 5-minute market data: place under daily/ and 5m/ in the input root
python3 -m data_pipeline.loaders.price_data_to_duckdb --data-dir ./data/import/price_data --db-path ./data/market.duckdb

# Existing factor CSVs: one file per security
python3 -m data_pipeline.loaders.factor_data_to_duckdb --csv-dir ./data/import/factors --db-path ./data/market.duckdb

# Auxiliary data: example uses security master; --help lists other datasets
python3 -m data_pipeline.loaders.portfolio_data_to_duckdb --dataset security_master --source ./data/import/security_master --db ./data/market.duckdb

# Index constituents
python3 -m data_pipeline.loaders.import_index_constituents_duckdb --csv ./data/import/index_constituents.csv --db ./data/market.duckdb

# Financial statements: caller supplies the schema contract
python3 -m data_pipeline.loaders.import_raw_financial_statements_duckdb --statement income --source ./data/import/financials --schema-contract ./data/import/financial_schema.json --db ./data/market.duckdb
```

## Input Conventions

| Importer | Input | Target Table |
| --- | --- | --- |
| Market prices | `<stock_code>.csv` under `daily/` and `5m/`; fields `date`, `open`, `close`, `high`, `low`, `volume`, `money`, adjustment `factor`; daily also includes `paused`, `high_limit`, `low_limit`, `pre_close` | `price_data_daily`, `price_data_5m` |
| Factors | `<stock_code>.csv`, `date` plus factor columns; security code comes from the filename | `factor_data` |
| Auxiliary data | Filenames and fields defined by `DATASETS`; includes security master, valuation, style, industry, index prices, and event data | Corresponding dataset tables |
| Index constituents | `date`, `stock_code`, `index_code` | `index_constituents` |
| Financial statements | `raw_<statement>_statement_YYYY.csv` under `income/`, `balance/`, `cashflow/`; fields declared by the JSON contract | `raw_<statement>_statement_events` |

Example financial schema contract: `{"income": {"columns": ["id", "code", "pub_date", "end_date", "revenue"]}}`, where `id` is the primary key, `pub_date` is the publication date, `code` is the security code, and `end_date` is the reporting period end date. The importer converts types by field category and does not retain date cutoffs from private experiments.

Price and factor CSVs may use existing naming such as `000001.XSHE.csv`. The public release ships no real security data; tests use fictional securities and synthetic values.

## Repeated Imports and Error Handling

If a price or factor directory contains no processable CSVs, the command exits non-zero; if all completed price files are skipped by checkpoint resumption, that remains a valid operation. Each input file must independently contain the required header and cannot rely on another file in the same batch. For index constituents, `date` must be parseable, and `stock_code` and `index_code` must be non-empty after trimming whitespace; a file with a valid header but zero records cannot be used to clear existing data.

Price imports retain the recovery mechanism tracked by frequency/filename: already-recorded files are skipped and are not automatically re-imported when file contents change. To rebuild revised prices in full, import into a new database; do not treat this recovery mechanism as an automatic incremental update service. Factors and index constituents update by primary key; auxiliary data merges according to each dataset's primary key or deduplication rules.

Transactions are scoped per frequency directory for prices, per directory run for factors, per dataset for auxiliary data, and per file run for index constituents; an import exception reported to the caller rolls back that operation. A multi-dataset command is not a single global transaction, so earlier successful operations remain committed. `--replace` explicitly clears the target table before re-importing only in importers that support it, and failures do not leave a cleared table behind.

For financial statements, table creation and import for each statement happen within a single transaction; column names and types of an existing table are validated before writing, column order may differ, and inserts match by column name. Failures leave no newly created table behind. If the database already contains an incompatible legacy schema, retrying reports a schema mismatch and preserves the existing data; back up, inspect fields, and migrate first, or import into a new database.

CSV parsing errors are no longer silently ignored; each dataset preserves its existing field type conversions and missing primary-key/publication-date filtering rules. A successful import does not replace full data-quality auditing; verify import statistics against the source files.

## Usage Boundaries

This adds local DuckDB importers while keeping existing table schemas readable by analysis and synthesis modules. The single-factor CSV demo and synthetic algorithm demo remain standalone entry points and do not automatically switch to a newly imported database; actual analysis callers must explicitly specify the database path or data bindings. [The full local research workflow](LOCAL_WORKFLOW.md) demonstrates how an imported DuckDB connects to factors, synthesis, and bundling.

Downloaders, private paths, account credentials, experiment configs, real market data, and specialized frozen backfill workflows are not exported. Run logs, databases, and Parquet outputs should go under ignored `data/` or `outputs/` directories.

## Database Formats

Local execution supports DuckDB only; Parquet is read through DuckDB. SQLite is never automatically read, converted, or used as a fallback. Existing SQLite files must be exported to CSV or Parquet with external tools and imported into a new DuckDB file; renaming file extensions does not convert formats. Data-binding mode never switches to another data source after an empty query.

## Adapter Data Source Selection

`get_data_adapter()` and direct `DuckDBAdapter()` construction follow the same rules:

| Parameter | Behavior |
| --- | --- |
| `data_bindings=None` (default) | Reads bindings from `QUANT_DATA_BINDINGS` in the current process; falls back to plain paths when no environment binding is configured. |
| `data_bindings={}` | Explicitly disables environment bindings and uses the supplied plain paths. |
| Non-empty `data_bindings` | Uses the specified `input_db` and data versions; queries require valid `inputs` table versions. |
| Bindings + `duckdb_path` | The path must match the binding's declared `input_db`; unknown paths raise an error instead of silently overriding. The legacy non-empty `sources` alias contract is retired. |
| Bindings + `parquet_dir` | Raises `ValueError`. Remove `parquet_dir` to use bindings, or pass `{}` explicitly to use plain paths. |

For example, explicitly read your own database or Parquet without inheriting environment bindings:

```python
from utils.duckdb_adapter import get_data_adapter

adapter = get_data_adapter(duckdb_path="data/prices.duckdb", data_bindings={})
# Parquet mode: get_data_adapter(parquet_dir="data/parquet", data_bindings={})
try:
    prices = adapter.fetch_price_data(["000001.XSHE"], "2026-01-05", "2026-01-06", ["close"])
finally:
    adapter.close()
```

Parquet directories follow the existing partition layout: `<parquet_dir>/<table>/year=YYYY/month=M/*.parquet`. Without bindings, when both DuckDB and Parquet are configured, you must explicitly pass `source_policy="duckdb_then_parquet_on_empty"`, otherwise construction fails. With that policy set, price, factor, and general table queries check DuckDB first and only try Parquet if the query succeeds with zero rows; pass a single path when a single source is desired. Execution failures such as missing tables or columns in DuckDB raise immediately without falling back to Parquet; corrupt Parquet files or query failures also raise. Callers that previously relied on DuckDB missing-table fallback should select the Parquet source explicitly.

The factory function returns `None` when neither bindings nor paths are given; direct adapter construction requires at least one source. Both local read modes depend on DuckDB, so the factory checks that dependency even when no source is passed.

When you already have versioned storage, check the current prices, frozen prices, and frozen factor paths via [Minimal Verification of Explicit Versioned Reads](CANONICAL_DATA_READS.md); no legacy path aliases or full-database copies are needed.

Binding mode accepts only the contract-declared physical database path and explicit table versions. Both `database_path` and `results_database_path` in `FactorReader` must match `output_db`. When reproducing historical results, keep the original `table/version`, point the read path to the contract-declared physical database, and remove `sources` rather than switching to the latest version. Different versions of one table use separate bindings or explicit table aliases. Unbound plain DuckDB file reads remain supported, and filenames do not have to be `input.duckdb` or `output.duckdb`.

## DuckDB Connection Resources

Plain-file, version-bound, and Parquet modes share a connection budget defaulting to a `3GB` memory limit and `2` threads. Override via environment variables before creating connections:

```bash
export QUANT_DATA_STORE_MEMORY_LIMIT=4GB
export QUANT_DATA_STORE_THREADS=2
```

The legacy `QUANTATION_DUCKDB_MEMORY_LIMIT` is no longer effective; use `QUANT_DATA_STORE_MEMORY_LIMIT` instead. The memory limit is a DuckDB query budget—it does not pre-allocate that memory and is not a process-wide Python memory cap.

The adapter opens a connection on the first query and reuses it afterward; changing environment variables does not reconfigure an existing connection. `close()` both closes the connection and clears the query cache, and may be called repeatedly; the next query reconnects and reads again. Prior behavior that retained cached entries across `close()` has been removed.

Cache keys preserve full tuples of stocks and fields along with table name, date range, and input-binding digest; stock order does not affect cache hits, while field order does. Supported import commits advance the database revision token; readers check it before hitting cache and clear query and stock-pool caches when it changes. Built-in Parquet exports carry publish markers, while unmanaged directories do not reuse cross-call caches. Read-only connections still need to be released before cross-process writes. See [Cache Invalidation and Harness Boundaries](CACHE_INVALIDATION.md). To execute every query fresh, construct the adapter with `use_cache=False`.

Reopening after `close()` continues using the originally specified input versions and never auto-switches to the latest version; create a new adapter with updated bindings when another version is needed.

Failures during resource configuration or version initialization raise an error, close the temporary connection, and do not store a partially initialized connection; after fixing the configuration, you can retry with the same adapter.

## General SQL Entry Point

`DuckDBAdapter.execute_sql(sql, params=None)` runs low-level SQL on the current connection, supporting positional and named parameters:

```python
df = adapter.execute_sql(
    "SELECT stock_code, close FROM price_data_daily WHERE stock_code = ?",
    [stock_code],
)
df = adapter.execute_sql("SELECT $stock AS stock_code", {"stock": stock_code})
```

Parameters pass values and cannot substitute table or column names. Results preserve the raw SQL column names, and valid zero-row queries preserve column structure; connection, query, and parameter errors propagate directly instead of returning empty tables.

This entry point performs no panel-config mapping, date/stock key normalization, result caching, or automatic source fallback; Parquet files must be read explicitly in SQL. It reuses the adapter connection and supports `PRAGMA` and `SET`, so session settings affect subsequent calls. A read-only input database file does not mean the connection session itself is immutable.

## Daily Query Range and SQL Parameters

`fetch_price_data()`, `fetch_factor_data()`, and `fetch_table_data()` accept `YYYY-MM-DD` date arguments covering full days from `00:00:00` on the start date through before `00:00:00` on the day after the end date. Date rules are no longer selected by the special name `price_data_5m`; `price_data_5m` and `main.price_data_5m` in DuckDB follow the same time-range rule.

DATE, TIMESTAMP, and canonical ISO date-string columns written by importers are supported; non-canonical text dates are not auto-repaired. Query values (stocks, dates, and Parquet paths) use parameter binding, and DuckDB table/column identifiers are properly quoted and escaped. Stock codes containing single quotes and field names containing double quotes are queried literally.

With DuckDB alone, a valid query with no matching rows returns an empty table. When reading Parquet or explicitly falling back to Parquet, missing table directories raise an error, and existing directories with unreadable or unparseable files also raise.

## Market Read Frequencies and Empty Results

The `frequency` passed to `fetch_price_data()` must match a key in the read config. The default config provides exact `daily` and `5m`; by default, `1m`, `5M`, empty strings, and `None` raise explicitly even when the stock list is empty, rather than defaulting to daily. `FactorBase` preserves the raw frequency passed in, and local price reads validate similarly instead of silently rewriting unknown frequencies to daily; the JoinQuant adapter's additional minute-frequency range is outside this narrowing scope.

`fields=None` reads the six columns `open, close, high, low, volume, money` by default without automatically adding `factor` or other fields. `fields=[]` reads only date and stock keys. Price entry points consistently return `date, code` plus the requested columns; empty stock lists and unmatched empty queries preserve this column structure; missing Parquet table directories raise, with `date` typed as datetime. Dtypes of empty business columns are not guaranteed to match non-empty results.

When data is present, sorting by `code`/`date` and cached-copy semantics are preserved; cache keys are computed once, and empty results remain uncached.


## Local Panel Read Configuration

`DuckDBAdapter`, `get_data_adapter`, and `FactorBase` accept `data_config_path`.
When unspecified, `config/markets/cn_equity/data_access.yaml` bundled with the source and package is loaded independently of the current working directory.
Custom files must provide a complete configuration and are not implicitly merged with the default file.

The configuration defines frequency-to-table mappings, price aliases, factor input tables, date/stock keys per table, Parquet subdirectories, and default fields.
`price_aliases` must be provided explicitly; legacy custom configs must add this field (use `{}` if no aliases are needed). Default aliases are not implicitly inherited.
Database paths are still passed via `duckdb_path`, and frozen data versions via `data_bindings`.
Configs must not contain credentials, experiment parameters, research results, or private feature lists. Custom configs are maintained by users and are excluded from framework distribution files.

```python
from utils.duckdb_adapter import get_data_adapter

reader = get_data_adapter(
    duckdb_path="data/input.duckdb",
    data_config_path="config/markets/cn_equity/data_access.yaml",
    data_bindings={},
)
try:
    frame = reader.fetch_factor_data(
        ["DEMO.A"], "2026-01-01", "2026-01-31", fields=["my_feature"]
    )
finally:
    reader.close()
```

Field rules: `fields=None` uses the table's configured defaults; if none are configured, an error is raised.
By default, `factor_data` presets no financial fields because its columns depend on the imported files.
`fields=[]` reads only date and stock keys; explicit fields override defaults, and missing fields raise an error.
All three panel entry points (prices, factors, general tables) return `date/code/<requested_fields>` sorted by stock and date; empty results keep the same column layout.
Custom input keys are uniformly renamed to `date/code`, so other business columns must not collide with those two output names.

When only one source is provided, it is read directly. When both DuckDB and Parquet are provided, `source_policy="duckdb_then_parquet_on_empty"` must be passed explicitly: fallback happens only when DuckDB succeeds with zero rows; partial results are never stitched, and query errors propagate directly.
Non-empty bindings still cannot be combined with Parquet. Missing tables, missing fields, missing directories, empty data directories, corrupt files, and inverted date ranges are all errors.
Valid queries with no matching records or month partitions return an empty table. Parquet record dates must match their `year/month` partitions; queries themselves do not perform full-dataset consistency scans.
Explicitly requested `year/month` columns are preserved.

The read config is fixed when the adapter is created; create a new adapter after modifying the file. Use `reader.data_config.as_dict()` to save the effective config, and preserve that content rather than only the config path for reproducibility. `FactorBase` calculation caches include the effective config.
In-session result caches do not automatically detect external data edits; call `close()` before re-reading after updating data, or disable query caching.
When query caching is enabled, normal queries automatically cache non-empty results within capacity without separate preloading. Cache hits match on the full query key and do not automatically reuse subsets of stocks, dates, or fields.

This configuration applies to local panel reads. Table configuration for stock-pool filtering remains governed by its `fundamental_table`/`price_table` parameters; JoinQuant cloud reads go through its API without local JSON. Fields, windows, and PIT parameters explicitly declared by existing factors are not overridden by default read fields.


## Available Stock Discovery

`reader.get_available_stocks(start_date, end_date, min_records=10)` returns sorted stock codes meeting the record-count threshold in the `daily` price dataset over the date range. Table names, date columns, stock columns, Parquet subdirectories, and the price panel share the same config; DuckDB, frozen bindings, and Parquet are supported. The end date covers the full day; inverted ranges or invalid dates raise an error.

`min_records` must be a positive integer counting record rows rather than distinct trading days. If a query succeeds and no stocks meet the threshold, `[]` is returned; missing tables, missing fields, and file errors propagate upward. Dual sources fall back to Parquet only when DuckDB succeeds with zero rows across the date range: if the primary source has records but none reach the threshold, an empty list is returned without falling back to Parquet or merging sources. This entry point does not cache results.


## Index Constituent Reads

`reader.fetch_index_constituents(index_code, date)` queries an exact-date snapshot and returns a sorted, deduplicated list of stock codes.
It does not automatically use the most recent prior date's constituents. The index identifier and date use SQL parameter binding; the identifier must be a non-empty string and the date must be a valid `YYYY-MM-DD`.
A successful query with no matching records returns `[]`; missing tables, missing fields, missing or empty directories, corrupt files, or binding errors all raise exceptions.

The default read config includes:

```json
"index_constituents": {
  "table": "index_constituents",
  "index_column": "index_code"
}
```

Here `table` references an entry in `tables`, from which the date column, stock column, and Parquet subdirectory are taken.
Update these settings when changing physical tables or column names without editing code. Custom configs that only use price/factor panels may omit the entire `index_constituents` section; calling index reads when omitted explicitly requests the missing configuration instead of guessing table names.

Reads support DuckDB, frozen version bindings, and Parquet. Parquet supports both `index_constituents/data.parquet` exported by the importer and partitioned files beneath it, using recursive file queries and date filters without assuming `year/month` partitions always exist. Dual sources follow the explicit `duckdb_then_parquet_on_empty` policy—falling back only when DuckDB succeeds with zero rows, never switching after query errors, and never stitching partial results.

Dynamic stock pools use the same index-reading logic and accept `data_config_path`; the legacy `index_constituents_table` explicit parameter can still specify the table name. Monthly, weekly, and specific-date entry points all enforce index constraints: valid empty snapshots produce an empty stock pool rather than returning an unfiltered list; index read exceptions propagate to the caller. Specific-date filtering applies the index constraint first before limiting stock count.
Currently one filter request supports only a single `index_code == "<identifier>"` condition; unsupported operators, null values, and duplicate index conditions raise an error.
Existing fundamental query date/lag policies retain their interfaces, with index queries matching the snapshot date actually passed to each entry point.

The index read API itself does not cache. The stock pool manager caches only successful, non-empty constituent sets and returns copies; failures and empty snapshots do not pollute that cache.
Other stock pool manager caches continue following session rules; create a new manager after updating input data.

## Configuration Boundaries for Analysis Readers

`FactorLoader.load_factor_from_file()` and `load_all_factors()` accept additional keyword arguments and forward them unchanged to the factor constructor, including `duckdb_path`, `parquet_dir`, `data_config_path`, and `source_policy`. Dual sources still require an explicit policy.

`PriceFetcher` used for return labels reads DuckDB only; its retained `parquet_dir` parameter does not participate in reads and provides no Parquet fallback. Omitting `data_config_path` likewise loads the default `config/markets/cn_equity/data_access.yaml`, while passing a path uses that file. Price tables and date/security keys are resolved by `DataAccessConfig.resolve_price()` under the effective config: first look up `price_aliases` to get the frequency, then find the physical table via `price_tables`; non-aliases select the dataset by literal table name and determine frequency from `price_tables`. Default aliases are as follows (one field within the complete config):

```json
"price_aliases": {
  "price_data": "daily",
  "price_data_daily": "daily",
  "price_data_5m": "5m"
}
```

Aliases take precedence over legacy tables of the same name, so changing the physical table mapped to `daily`/`5m` reads the new table. Aliases cannot point to unconfigured frequencies; the same physical table cannot be registered under multiple frequencies; and an alias cannot shadow the physical table name of another frequency. Literal tables without a registered frequency retain the original behavior of taking the daily last close. Outputs remain a `close` Series indexed by `(asset, date)`, with intraday data still taking the daily last close. Label prices must be prepared in DuckDB.

When a dynamic stock pool receives both a borrowed connection and explicit data source arguments (path, bindings, or source policy), it creates a reader from the explicit data source and enforces full source validation and fallback rules. Passing only a connection uses that connection; the manager does not close the caller's borrowed connection.

When a stock-chunk probe fails, the base class restores the full stock universe and computes over the full time window rather than switching to time chunking. The adapter's adjustment-anchor query uses the same table, date/security keys, frozen version, and source policy as prices and supports Parquet; anchors are aggregated inside DuckDB, empty prices yield no anchor, and invalid adjustment factors on observed prices raise an error.

`PriceFetcher` standardizes its database argument on the required `duckdb_path`, accepting a plain file path string or `Path`, and no longer accepts `db_conn_str`, `db_backend`, or `duckdb:///...` connection URIs. Example:

```python
reader = PriceFetcher(duckdb_path="data/input.duckdb", price_table="price_data_daily")
try:
    prices = reader.fetch(["000001.XSHE"], "2024-01-01", "2024-01-31")
finally:
    reader.close()
```

## Trading calendar

Import an independently verified calendar into the input DuckDB before using stock-pool schedules, forward returns or Qlib exports. Price observations do not define exchange sessions. See [Trading calendar](TRADING_CALENDAR.en.md) for the import receipt, coverage, version bindings and Parquet-only usage.

## Minute Bar Import and Reads

`data_pipeline.loaders.market_bar_importer.import_market_bars(connection, bars, metadata)` uses a caller-provided DuckDB connection to import `instrument_metadata` and `market_bars` in a single transaction; duplicate keys or any write failure roll back. Inputs must specify UTC Bar start timestamps, frequency, source, and data version; futures must be single-expiry contracts with declared multipliers, and continuous/dominant contracts are not accepted.

External files must first use `ExternalBarSourceSpec` / `adapt_external_bars` to explicitly declare source timezone, start/end timestamp semantics, interval/session cumulative volume, and column mappings before submitting canonical structures. Never guess timezone, price adjustment, or cumulative volume semantics.

`utils.market_bar_reader.MarketBarReader(connection=...)` borrows a connection, while `MarketBarReader(duckdb_path=...)` opens the file read-only and works as a context manager. `read_bars` filters ETH/RTH using `SessionCalendar` and preserves raw coverage and per-instrument calendar identity; missing Bars are not price-filled. Legacy tables are read via `read_legacy_price_table` without migrating or overwriting the original tables. For full schemas, conversion validation, legacy presets, and dual-mode evaluation, see [Time-Series Research Contract](TIME_SERIES_CONTRACT.en.md).

## Optional Auxiliary Snapshot Tables & Nanosecond PIT Cutoffs

When exporting read-only Parquet snapshots for external backtest backends (`tools.backtest_backends.snapshot.export_backtest_snapshot`), the manifest recognizes 5 explicit table roles (`BACKTEST_SNAPSHOT_ROLES`): the required primary role `bars`, plus 4 optional auxiliary roles (`AUX_SNAPSHOT_ROLES`). Each auxiliary role binds at most one table in the snapshot manifest, is resolved strictly by its explicit `role` field (never guessed by filename), and is windowed directly on UTC nanosecond clocks without `BarSchedule` grid filtering.

### Four Clock Contracts (`SNAPSHOT_CLOCK_CONTRACT`)

- **`market_clock`**: `timestamp_utc` (bar start, UTC ns) and `end_utc` (bar end, UTC ns).
- **`settlement_clock`**: `timestamp_utc` / `settlement_ts_utc` (UTC ns settlement instant).
- **`event_clock`**: `event_ts_utc` (UTC ns event occurrence instant).
- **`knowledge_clock`**: `available_at_utc` (UTC ns point-in-time availability instant, strictly `<= cutoff_utc`).

### Auxiliary Table Schemas and PIT Cutoff Rules

| Role (`aux_tables` key) | Required Columns | Optional Columns | PIT Truncation & Ordering Contract |
| --- | --- | --- | --- |
| `funding_rates` | `instrument_id`, `timestamp_utc`, `funding_rate` (finite, non-null) | `settlement_ts_utc`, `available_at_utc` | Keeps rows with `start_utc <= timestamp_utc <= cutoff_utc`, `settlement_ts_utc <= cutoff_utc`, and `available_at_utc <= cutoff_utc`. In simulation and `importer.py`, `available_at_utc <= settlement_ts_utc` is enforced and conflicting duplicate `(instrument_id, settlement_ts)` rates fail closed. |
| `mark_and_index_bars` | `instrument_id`, `timestamp_utc`, `mark_close` (or `close`) | `end_utc`, `available_at_utc`, `mark_open`/`mark_high`/`mark_low` (or `open`/`high`/`low`) | Whenever OHLC range columns are present, `end_utc` is required (`end_utc > timestamp_utc`). Filtered by `end_utc <= bar_end_cutoff_utc` and `available_at_utc <= bar_end_cutoff_utc`; bars become causally visible only at `max(end_utc, available_at_utc)` so unfinished mark bars cannot leak ahead. |
| `orderbook_l2` | `instrument_id`, `timestamp_utc`, monotonic sequence (`sequence` / `seq` / `update_id`), plus wide (`bid_prices`, `bid_sizes`, `ask_prices`, `ask_sizes`) or long (`side`, `price`, `size`) | `available_at_utc` | Effective visibility clock is `eff_avail_ns = max(timestamp_utc, available_at_utc)` (or `timestamp_utc` when `available_at_utc` is omitted; an `available_at_utc` earlier than `timestamp_utc` never exposes a future book early). Streamed from DuckDB in $O(\#\text{instruments})$ memory and losslessly external-sorted via `int64` nanoseconds by `(eff_avail_ns, timestamp_utc_ns, instrument_id)` (preserving nanosecond precision without `TIMESTAMPTZ` microsecond truncation). For long-format L2 frames, frame visibility uses the atomic `MAX(max(timestamp_utc, available_at_utc))` across all levels sharing `(instrument_id, timestamp_utc)` while preserving per-level `available_at_utc`. Out-of-order timestamps or sequence gaps fail closed. |
| `pit_events` | `event_ts_utc`, `available_at_utc` | `instrument_id` (nullable for market-wide events), event payload columns | Filtered strictly by `available_at_utc <= cutoff_utc` and `(available_at_utc >= start_utc OR event_ts_utc >= start_utc)`; rows with `instrument_id` matching the snapshot instruments or `NULL` are retained. |

### Nanosecond `available_at_utc` Normalization

- All PIT timestamp columns (`timestamp_utc`, `end_utc`, `settlement_ts_utc`, `event_ts_utc`, `available_at_utc`) are normalized to Arrow `timestamp[ns, tz=UTC]` (`pa.timestamp("ns", tz="UTC")`).
- Null timestamps in PIT columns and timezone-naive timestamps (other than explicit DuckDB `TIMESTAMP_NS` UTC columns) fail closed with `SnapshotExportError`.
- On read/verification (`tools/backtest_backends/importer.py`), `L2OrderbookStream` consumes the externally sorted L2 Parquet in bounded $O(\#\text{instruments})$ memory, advances visibility strictly on the effective clock `max(timestamp_utc, available_at_utc)` (using `timestamp_utc` when `available_at_utc` is absent, and the per-frame maximum across all levels for long-format L2), and deducts swept depth at most once per book sequence.

## Retired Rolling Adjustment Intermediate-Column APIs

On 2026-10-26, `utils.pit_adjustment.add_rolling_pit_columns()` and its exports were removed without a compatibility wrapper.
No business entry point in the current repository called this function; it only produced intermediate `price × factor` columns and did not handle rolling windows, calculation cutoffs, or per-window adjustment. Legacy calls will fail on import and must be updated explicitly.

Standard factors continue using `FactorBase`'s existing adjustment pipeline. Standalone code needing equivalent window adjustment can inspect `utils.pit.apply_pit_adjustment()`: it modifies prices and volumes on a copy, anchoring by default to each stock's last valid adjustment factor within the window rather than acting as a drop-in replacement that emits `pit_*` columns. Callers must supply unadjusted prices and valid adjustment factors, truncate the window at the calculation cutoff, and never re-apply it to prices already adjusted by the framework.

On the same date, the entire legacy `utils.pit_adjustment` module was removed, including strategy base classes, legacy DuckDB/JQ adjusters, exception classes, strategy constants, and the `create_pit_adjuster()` factory, without compatibility imports.

In the synthesis readers, `get_pricing_data()`, `get_open_price_data()`, and `get_complete_price_data()` also removed `pit_adjuster`, `pit_base_date`, `pit_base_date_mode`, and legacy helper calls. The adjustment switch is unified on `pit_enabled`, still computed via `factor_end`. `future_periods` in `get_pricing_data()` must be passed by keyword so legacy positional arguments are not misinterpreted as forward trading-day counts.

## Strict PIT Contract for Synthesis Prices

The two `apply_pit_adjustment_factor_end*` functions in `factor_synthesis.core.factor_data_loader` continue using `price × factor / factor_end`. Each stock's anchor is its latest price record inside the window; input order does not affect the anchor, and output preserves the price index order. Callers must pass unadjusted prices and matching factors and never adjust twice.

- Positions with a price must have a numeric, finite `factor > 0`; `1` is no longer filled in, and numeric strings or booleans are rejected.
- Positions without a price remain missing, do not require a factor, and are not used to select the anchor. A valid `factor` itself may be `1`.
- Series inputs use a named 2-level index `(asset, date)` or `(stock_code, date)` (level order may vary); wide tables use a date index and stock columns. Dates must be a timezone-naive, non-missing `DatetimeIndex`, and `(stock, date)` keys cannot be duplicated.
- Invalid inputs or numeric overflow raise `PITValidationError` containing sample bad stocks and dates; unadjusted prices are never returned.

Before intraday aggregation, readers validate price-present records so aggregation cannot skip bad factors; factors without price records do not participate in selecting the daily last value. Once PIT is enabled in `get_pricing_data()`, `get_open_price_data()`, `get_complete_price_data()`, or training return computation, a missing `factor` column, database query failure, or any failed batch propagates upward; PIT is never silently disabled and partial batches are never returned. Valid queries with zero price observations still return the existing contract's empty result.

Explicitly setting `pit_enabled=False` still reads raw prices and preserves the existing non-PIT fallback behavior. When encountering data errors, fix the input data rather than disabling PIT to let a job continue.

## Stock-Pool Schema Queries and Caching

`DynamicStockPoolManager` caches table schemas only for successful reads. Missing tables, broken connections, or other structural query errors preserve the table name and original exception instead of turning into a cached empty field list; once the data source is fixed, the same instance can be retried. `validate_filters()` keeps its boolean return signature, returning `False` and logging the error on schema query failures; stock selection raises on required schema failures and does not cache that pool result.

The fundamental table supplies candidate stocks; the price table schema is read only when filter or sort fields are absent from the fundamental table. Selections using only fundamental or index conditions do not require creating unused price tables. Index constituents remain validated through their dedicated entry point.
Successful schema caches invalidate with the import revision token; fields, constituents, and final pools refresh together. After direct manual SQL edits, invalidate explicitly or create a new manager. Switching sources or bindings still requires creating a new instance.

## Import Transactions and Target-Column Conventions

`INSERT` statements for prices, index constituents, and Portfolio datasets use explicit target columns so physical table column order no longer dictates field placement; Portfolio whole-row `EXCEPT` deduplication compares identical column sets in identical order. Existing primary keys and deduplication semantics remain unchanged, and already-stored data is not migrated or rewritten. Verify table schemas against dataset contracts before using legacy databases.

Price imports no longer swallow errors from `factor` column migration or reading/writing `import_progress`. Existing case variants of `Factor` do not create duplicate columns; CSV extensions are recognized case-insensitively, and duplicate non-empty headers are rejected explicitly. `import_directory` commits data, progress, and revision token per directory call and rolls back on failure; callers invoking `import_csv_file` directly must still explicitly start and commit or roll back transactions. When first using an existing price database, verify the progress table has the four columns `file_name`, `imported`, `record_count`, and `import_date`.

Daily factor updates distinguish between "source file lacks the column" and "source file explicitly writes `NULL`": missing columns keep existing values, while explicit `NULL` clears the corresponding values. Each file updates according to its own column set instead of inferring missing columns from batch-union `NULL`s.
Factor Parquet exports support paths containing single quotes.

Each Portfolio dataset commits independently; `--dataset all` is not a single transaction. The statutory cash claim dataset `statutory_cash_claim_events` defaults to `dividend_lowvol_wide/statutory_cash_claims` under the data root so running `all` no longer fails for a missing default mapping. Resource configuration errors also close any newly created connection.

Raw financial statements commit per statement: data, revision token, two indexes, and summary query now execute within one transaction. Index or summary failures, as well as interrupts, roll back that statement; other already-committed statements are not rolled back. These fixes do not auto-repair historical data and do not change existing date windows, category enums, or CSV extra-field contracts.

## Dividend versions and disclosure dates

Run `python3 -m data_pipeline.loaders.import_dividend_events_duckdb --csv events.csv --db market.duckdb` or replace `--csv events.csv` with `--source directory` to load all `dividend_events_*.csv` partitions together.

Events are partitioned deterministically by explicit `event_id` when present, otherwise by `(stock_code, report_date)` with a causal per-bucket lifecycle state machine and bidirectional `NULL <-> named` canonical `bonus_type` slot matching. On read (without rewriting stored rows or SHA-256 `version_key` hashes), `canonical_bonus_type` serves as the single source of truth driving both DuckDB SQL bucketing/`QUALIFY` (via a read-only parameterized map) and the Python state machine: it applies full Unicode NFKC and whitespace folding, strips leading 4-digit year prefixes (including optional `年` when followed by non-empty period text while preserving bare 4-digit years such as `'2023'`), folds controlled period synonyms into five canonical buckets (`'年度分红'`, `'中期分红'`, `'一季度分红'`, `'三季度分红'`, `'特别分红'`), treats generic period-less labels (`'现金分红'`, `'派息'`, `'权益分派'`, etc.) as `NULL` wildcards, and keeps normalized unknown literals unchanged; raw `frame['bonus_type']` is preserved while `resolved_bonus_types` emits canonical period labels causally forward per slot. Standalone same-day `NULL` and named proposals occupy independent slots, and later named disclosures prefer a unique exact-type open slot before wildcard fallback (`NULL` disclosures against multiple open slots still flag `ambiguous_event_link`). Cross-day hijacking of an originally `NULL` slot by competing named disclosures and undated named cancellations targeting an already implemented ex-dated `NULL` slot also fail visibly with `history_coverage="ambiguous_event_link"`. Proposal stages (`board_plan` / `shareholders_plan`) match only on anchors already disclosed by `effective_pub_date` and never use an undisclosed future `a_ex_dividend_date` to split or merge open proposals. Combined rows in the same bucket sharing the same proposal date without a distinct `bonus_type`, `event_id`, or standalone proposal snapshot therefore collapse into one provisional proposal before implementation (`history_coverage="combined_stage_gap"`) and separate once each event's own implementation and `a_ex_dividend_date` become visible; supply distinct `bonus_type` or `event_id` values when two same-day proposals must stay separate before implementation. If an ex-date is supplied without an implementation date, the source must already have disclosed it at the proposal stage; otherwise leave it null until disclosure. A later implementation cannot change the assignment of earlier disclosures, and multiple open proposals in a bucket that cannot be uniquely linked fail visibly with `history_coverage="ambiguous_event_link"`. The compatibility snapshot still requires an ex-date and orders by descending implementation date, source ID, cancellation date and version key (nulls last).

- Rows without proposals keep the legacy SHA-256 key over the JSON array of event fields, implementation date and cancellation date (ISO dates or null). For proposals the key also distinguishes the plan dates, notes, progress and payout terms. Equal keys must agree on all business fields or the transaction rolls back. Within a batch the largest source ID wins.
- The first upgrade rekeys old proposal rows and their `meta.dividend_snapshot_backfill` references atomically. Only an identical replay of a marked snapshot copy can fill a missing source ID. Missing proposals and overwritten versions cannot be reconstructed from old snapshots or history. Reimport original partitions where available.
- Pass the **signal day D** to `utils.jq_ashare_local.read_dividend_events_asof(connection, asof_date)`. Each board, shareholder, implementation and cancellation DATE becomes available at local midnight **the following day**. The same rule applies to financial publication dates. Do not subtract another day. The caller's session grid determines the first usable bar.
- Select one latest disclosure per event before summing. Cancellation wins a same-day tie and remains visible for audit, but no longer contributes to payouts. A combined record can supply an earlier proposal when no standalone version exists. Resolve repeated clocks for each payout before assigning provisional plans, regardless of file order or batch boundaries. Prefer standalone terms. For combined rows, compare later shareholder, implementation and cancellation dates in that order, preferring an absent later stage and then the earliest date. There is only one set of numeric terms per source row, so supply separate versions for changes in terms.
- Inspect `source_table` and `history_coverage`. `recorded_versions` describes recorded history only. `combined_stage_gap` means at least one earlier stage uses a combined row whose original terms cannot be verified independently. `legacy_history_gap` flags upgraded history that may lack proposals. `snapshot_fallback` means only the surviving snapshot was available.
