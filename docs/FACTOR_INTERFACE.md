# Factor Interface

English · [简体中文](FACTOR_INTERFACE.zh-CN.md)

Factors inherit from `utils.factor_base.FactorBase` and implement the two methods below. See [Minimal Factor Template](FACTOR_TEMPLATE.md) for the complete skeleton and synthetic-data checks, and [momentum.py](../examples/momentum.py) for an existing runnable teaching implementation.

| Method | Responsibility | Input / Output |
|---|---|---|
| `_get_raw_data_for_factor(self)` | Declare required fields and fetch data | Returns a long DataFrame containing `date`, `code`, and the required fields |
| `calculate_factor(self, data)` | Compute the caller-defined factor | Receives the long DataFrame and returns a numeric wide DataFrame (dates × stocks) |

The output must be a `pd.DataFrame` whose index is a unique, ascending `pd.DatetimeIndex` named `date`, whose columns are unique string stock codes, and whose values are numeric, keeping `NaN` for uncomputable observations without producing infinite values. Regular and unfiltered computation entry points reject `None`, Series, arrays, lists, and scalars with `ValueError`, rather than dropping the index for positional conversion, broadcasting scalars, or converting format errors into empty results. Empty results should explicitly return an empty DataFrame.

## Output Format Compatibility Boundaries

The canonical output is a dates × stocks wide table. The base class's regular, unfiltered, and rebalance-window computation entry points share format validation:

- If the date index lacks the name `date`, it is added; string dates may be parsed into date types. Existing row/column alignment is preserved without flattening the wide table or requiring cell counts to equal raw record counts.
- A long table with exactly the three columns `date`, `code`, and `factor` is pivoted by date and stock keys; raw row order may differ.
- Legacy single-column value tables are converted positionally only when using a unique numeric row index that matches the raw data's row index identically. New factors should return the canonical wide table directly.
- Duplicate date/stock columns, missing dates, non-string stock columns, and ambiguous 2D tables raise `ValueError` rather than masking format errors with an empty table. An empty output still indicates no computable data.

A Series with date/stock keys should be explicitly converted by the factor implementation into a dates × stocks wide table or a three-column long table; keyless arrays should have their labels bound by known dimensions in the code that produces them, as the base class does not infer their meaning. Calling `calculate_factor()` directly bypasses base-class format checks, so implementations themselves should return a canonical wide table.

## Stock-Chunk Independence Contract

The generic `get_factor_values_unfiltered_chunked(chunk_size)` computes as a whole by default. Only when a concrete factor class explicitly defines `STOCK_CHUNK_INDEPENDENT = True` itself and uses the base class's unfiltered entry point is 5-minute stock chunking attempted; a parent class declaration does not automatically authorize subclasses. This declaration promises that adding or removing other stocks does not alter factor values, date ranges, or valid observations for the retained stocks—it must never be used for cross-sectional ranking, demeaning, regressions, or other cross-stock algorithms, nor added merely because a single probe passed.

Declared factors must still pass the existing data probe check. `stock_chunk_mode='verified'` only means declared and probe-passed, not a proof of independence across all datasets. Undeclared classes or overridden unfiltered entry points retain the full stock list and time range, record `fallback_full`, and do not auto-switch to time chunking (which may increase memory usage). The stock probe, subsequent chunk computation, and fallback path all share an outer `finally` block that restores the original stock list; interrupts and exceptions propagate. When the stock probe fails, the full stock universe is likewise restored and computed over the full time window, recording `fallback_full`. Generic time-chunk fallback has been removed; existing factor-specific chunking methods retain their own window and PIT constraints.

In two-stage `_get_factor_values_from_prepared_stock_chunks()`, `prepare_chunk` extracts per-chunk features only, while cross-stock operations run inside `calculate_prepared` after merging. If a factor requires a minimum row count on full input, pass `min_total_rows` explicitly consistently with the full computation entry point; the default `0` imposes no extra limit. This threshold is checked against the cumulative raw row count across all chunks rather than per chunk during preprocessing, so changing chunk size cannot alter outputs. Before unified computation, the full original stock list is restored while keeping the unfiltered computation mode. Performance telemetry is recorded fresh on each chunked execution; empty returns, exceptions, and interrupts preserve completed row counts and elapsed time, exceptions propagate, and original stocks and filter state are restored on exit.

## Reading and Execution

For daily prices, call `_fetch_raw_data(fields=["close", "factor"], table_name="price_data_daily")`. Databases normally store `stock_code`, which the base class exposes as `code`. Add fields such as `volume` or `money` as required by your algorithm; those fields must exist in the local database. The teaching CSV entry point of the public single-factor CLI constructs only its supported price columns, so do not assume arbitrary fields are always readable there.

Normally run via `get_factor_values(force_recalculate=True)`, which handles fetching, applying PIT adjustments when enabled, invoking computation, and formatting outputs. Calling `calculate_factor(data)` directly executes only subclass logic without reading from a database or applying adjustments, making it suitable for pure computation unit tests.

When PIT is enabled, any non-empty input containing price or volume fields handled by the shared adjustment implementation must also include the configured adjustment factor column; missing that column raises explicitly. Empty tables and inputs with no adjustable fields (such as pure financial metrics or amount-only inputs) pass through unchanged; present adjustment factor columns remain subject to existing validity checks.

Performance records from `get_factor_values_unfiltered()` preserve durations for executed stages, including failed stages, and total duration covers early returns and exception exits. Unexecuted stages are not zero-filled. `pit_seconds` records the duration of the adjustment call, not a flag indicating successful adjustment.

Run the teaching example in the [README](../README.md) first. To plug in a custom factor, copy the example analysis config, update `factor_file`, `factor_class`, `input_csv`, and `output_dir`, and invoke `alphakiln single-factor-analysis --config <config-path>`. Paths inside the config resolve relative to the config file, while CLI `--output-dir` resolves relative to the current working directory. Omit the output directory to isolate each run, or pass `--overwrite` for an explicit directory to update its result files.

## `requirements` Declaration

`config/factors/requirements.yaml` is scoped exclusively to export bundles (`export-strategy --target jq_cloud` and builds with explicit `--requirements`). See [the existing declarations](../config/factors/requirements.yaml): under `factors`, key by class name, set `requirements`, and specify fields and history length per frequency.

| Location | Meaning |
|---|---|
| `factors.<ClassName>.requirements.daily.fields` | Required daily fields, including `factor` needed for price adjustment |
| `factors.<ClassName>.requirements.daily.min_days` | Required history days, determined by algorithm dependencies |
| `factors.<ClassName>.requirements.5m.fields` | Required 5-minute fields |
| `factors.<ClassName>.requirements.5m.min_bars` | Required history Bar count; not calendar days |

No generic research window or performance threshold is provided. Lengths should cover lag and warm-up needs; declarations do not automatically implement rolling computation and cannot guarantee sufficient data or absence of lookahead. Single-factor analysis (when `factor_history_start_date` is configured) and `alignment-run` do not read `config/factors/requirements.yaml`; instead, declare warmup and input requirements directly on the factor class via `FACTOR_CONTRACT` (`lookback_sessions` / `required_fields`), `WARMUP_SESSIONS`, or `REQUIRED_HISTORY_WINDOW`. During JoinQuant export builds, pass the export manifest explicitly via `--requirements` (when omitted in public mode, the builder derives requirements from the factor class's own contract)—see [JoinQuant Packaging](JOINQUANT.md) for details.

This template covers daily price inputs only. Minute Bars can be integrated via `FactorBase.get_bar_factor_frame()` and `evaluate_bar_factor()`, and explicitly evaluated via Harness `time-series-analysis` using `time_series` or `cross_sectional` mode. See [Time-Series Research Contract](TIME_SERIES_CONTRACT.en.md) for `1min`/`5min` trading sessions, complete grids, warm-up, session-daily aggregation, and label definitions; legacy `5m` paths should be verified separately from the new Bar interface. Multi-source or financial factors still require verifying point-in-time availability and field mappings. See [Data Semantics](SEMANTICS.md) for adjustment, money vs. volume, missing values, and window conventions.

Locally, the base class uses DuckDB: pass `duckdb_path`, versioned data bindings, or an in-memory `duckdb.DuckDBPyConnection`. The default is `db_backend="duckdb"`; legacy `auto` is merely an alias for DuckDB with no backend fallback. `get_price_data()` uses the same data source. JoinQuant cloud reads remain handled by the adapter and do not require DuckDB in the cloud.

## Stock Pools

The base class constructor parameter and instance attribute use `stock_pools_by_period`, mapping dates to lists of stock codes. The legacy parameter and attribute `monthly_stock_pools` remain supported; both names on an instance reference the same mapping. Only one of the two parameters may be passed at construction. `JQFactorAdapter.run_factor()` likewise accepts both parameter names and rejects passing both simultaneously.

Fixed stock pools still use `stock_pool` with `use_dynamic_pool=False`. Precomputed stock pools use `stock_pools_by_period` with `use_dynamic_pool=True`, requiring no `stock_filters` and creating no pool manager; if filters are also supplied, the precomputed history takes precedence. Only when no precomputed history is provided and pools must be generated by rules are filters required and `DynamicStockPoolManager` instantiated.

When generating pools by rules, filter/source validation errors or exceptions during generation abort factor construction rather than falling back to an empty pool. An index snapshot that reads cleanly with zero members is a valid empty pool. Construction failures close internally created readers, while caller-supplied connections remain managed by the caller.

All keys in the same dictionary must follow one canonical format:

- `YYYY-MM`: active only within the specified calendar month. When a month is missing, no stocks are available in that month and the prior month's pool does not carry forward.
- `YYYY-MM-DD`: active starting on that date until just before the next key date; the last period continues through the end of the input data. No stocks are available before the first period.

Raw-row filtering, wide-table output filtering, and `get_stock_pool_for_date()` share these interval rules. Mixed formats, unpadded dates, or invalid dates raise an error; an empty list indicates no available stocks for that period. When the entire dynamic pool dictionary is empty, the existing "no dynamic filtering" behavior is preserved, and single-date queries return the fixed pool.

Fixed pools are represented by the shared filter function as an unbounded interval so warm-up history is not truncated; regular fixed-pool entry points remain unchanged. Internal unfiltered reads and PIT replay temporarily disabling dynamic filtering will not accidentally switch to fixed-pool filtering either.

At the result stage, out-of-pool values are set to `NaN` while retaining all input dates and stock columns; at the raw-data stage, out-of-pool records are removed. Date keys here represent effective dates and do not guarantee weekly rebalancing frequency. PIT rebalance-window replay has independent data-fetch and output timestamp rules not superseded by this result-filtering note.

## Calculation Cache

`cache_dir` caches factor calculation outputs. Concrete factor classes must explicitly implement `_get_cache_inputs()` declaring all factor parameters and extra data dependencies; the base class no longer automatically collects arbitrary instance or class attributes. If undeclared, returning `None`, or containing inputs that cannot be reliably serialized, computation proceeds normally with this cache layer disabled and a warning logged. Subclasses must explicitly redeclare or override this method so newly added parameters are not omitted by a parent's declaration.

A factor that depends only on raw data can declare:

```python
def _get_cache_inputs(self):
    return {"window": int(self.window), "scale": float(self.scale)}
```

The return value is a string-keyed dictionary whose values are JSON-native parameters (including nested dicts and lists) or top-level DataFrames. Dates should be explicitly converted to ISO strings, and NumPy scalars to Python scalars; if an array is genuinely an independent parameter, declare its dtype, shape, and list contents. Sets should be sorted before conversion, and path strings represent only the path—changes to external file contents are not automatically detected from a path string. Tuples, non-string dict keys, and unknown objects cannot be relied upon for implicit conversion. Constants fixed in source code are captured by the source digest; mutable class attributes and module-level globals must have their current values read inside the declaration.

If computation also reads event tables, read that data before checking the cache and return the corresponding DataFrame; `calculate_factor` must consume that same snapshot. Clear previous event snapshots on each raw-data fetch so stale in-memory data is not returned when dependencies are declared. Do not declare only table names, file paths, or timestamps lacking immutability guarantees. Dependency read failures must raise exceptions rather than masking failures with cached results; return `None` if complete dependencies cannot be confirmed.

The base class additionally hashes the raw DataFrame, framework date/stock-pool/PIT settings, normalized `StockFilter` conditions, data bindings, inheritance chain, shared PIT implementation source, and pandas/NumPy versions. DataFrames use a streaming pickle protocol 4 content digest covering values, order, index, dtype, categorical info, and `attrs`; changes in serialized representation may cause extra cache misses. Logs, diagnostic counters, connections, and undeclared internal runtime caches do not participate in identity. Implementation changes in external helper modules are not automatically covered by the class source digest; declare their versions or content digests explicitly.

New keys use the `factor-v3-` prefix and do not read legacy v2 calculation caches; old files are not deleted automatically. Cache hits skip factor computation only, not fetching raw data or extra dependencies. `force_recalculate=True` bypasses result cache hits and updates available caches, without clearing fetch caches in other layers. Unfiltered replay, DuckDB fetch caches, and synthesis caches have their own rules not managed by this interface.

If `StockFilter` `in`/`not_in` conditions use `set`/`frozenset`, the cache identity records members stably sorted by their JSON representation without mutating the original condition; members must be representable as finite JSON values. Lists, tuples, and condition lists preserve their original order. This handling applies only to these stock filter conditions and does not alter `_get_cache_inputs()` requirements for custom parameters.

Calculation caches are written first to a unique temporary directory inside the cache directory and, once completely written and closed, atomically published to the target `.pkl` path via `os.replace()`. On write or replace failure, any prior cache is preserved and ordinary failures only log warnings; normal exception exits clean up temporary files. A forcibly killed process may leave temporary directories behind, which readers will not treat as valid caches. This mechanism guarantees atomic visibility of complete files without claiming power-loss durability; concurrent writes to the same key take the last successful replacement.

Before a cache hit is accepted, result structure is validated: it must be a non-empty DataFrame with a unique, NaT-free `DatetimeIndex` named `date` and unique non-empty string stock columns. Invalid caches log a warning, recompute as a miss, and atomically replace the old file upon success rather than attempting to coerce invalid caches into valid outputs. Existing valid results preserve order, timezone, intraday timestamps, dtypes, `attrs`, and all-NaN columns. This is structural validation and does not prove that format-valid numbers are mathematically correct.
