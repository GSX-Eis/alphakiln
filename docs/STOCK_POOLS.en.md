# Unified Stock Pool Interface

English · [简体中文](STOCK_POOLS.md)

All periods share `DynamicStockPoolManager.get_stock_pools_for_period()`. Internally the manager keeps a single `_select_stock_pool()` handling candidate sets, fundamental conditions, status conditions, index constituents, percentiles, sorting, and stock limits. Periods only determine the dates on which it is invoked.

## Usage

```python
pools = manager.get_stock_pools_for_period(
    '2026-01-01', '2026-06-30', filters,
    schedule={
        'unit': 'month',
        'interval': 1,
        'session': 1,
        'short_period': 'last_session',
        'include_previous': True,
    },
    sort_by='val_market_cap', ascending=True, max_stocks=100,
)
```

`FactorBase` accepts the same `pool_schedule` dictionary; synthesis configs use `stock_pool.schedule`. Both pass it to the unified entry point, where an explicit `schedule` takes precedence over legacy `rebalance_schedule`/`rebalance_period_months`.

- Third trading day of each week: `{"unit":"week","session":3}`.
- First trading day of each month: `{"unit":"month","session":1}`.
- Last trading day of each month: `{"unit":"month","session":-1}`.
- First trading day of each quarter: `{"unit":"month","interval":3,"anchor":"2026-01-01","session":1}`.
- Biweekly: `{"unit":"week","interval":2,"anchor":"2026-01-05","session":3}`.
- Specified months: `{"unit":"month","months":[5,9,11],"session":1}`. This defines dates only and does not assert financial statement publication.

`interval` must be a positive integer; when greater than `1`, a fixed `anchor` is required. `session` is 1-based and also supports negative positions from the end, but cannot be `0`. Short periods default to selecting the last trading day; `short_period` can be `skip` or `raise`. All dates come from the standalone database trading calendar and cannot be guessed from weekdays or price rows.

Backfilling the initial effective pool at period start also obeys `short_period`: `raise` forbids skipping across an earlier rebalance period with fewer than the specified trading days and silently reusing an older pool; `skip` permits skipping. If a normal rebalance already occurred after the short period, the earlier short period does not affect the initial pool. When an initial pool is not requested, short periods before the query range are not checked.

Explicit schedules default to `boundary=complete_period`: select dates within complete calendar weeks/months first, then clip to the query range; insufficient calendar coverage raises an error. `include_previous` defaults to `true`, including the most recent prior rebalance date when an active pool already exists at the start of the range. Missing calendar coverage for that historical period requires completing the calendar rather than fabricating an initial pool. Set to `false` if only new rebalance events inside the range are needed.

Outputs are always effective dates `YYYY-MM-DD` → sorted stock lists. Each pool applies from its key date until just before the next key; an empty list is a valid empty pool and must not be interpreted as unrestricted stocks. `YYYY-MM` keys are never returned.

## Compatibility Boundaries for Legacy Weekly Configs

Existing `rebalance_schedule='weekly'` continues working without config changes. It goes through the same date generator and selector, while retaining legacy `boundary=query_window`, `include_previous=false`, and weekly third-trading-day / short-week-last-day settings. This preserves date results when an old query window clips a half-week. Do not misrepresent that date list as a fixed weekly rebalance schedule independent of the query window.

Switching from legacy `weekly` to explicit `schedule={"unit":"week"}` enables complete-period and initial-pool rules, so half-week boundaries may change. This change requires explicit verification and does not happen automatically on code upgrades.

Monthly, quarterly, and `report_based` no longer use a "lagged month-end unified snapshot." They invoke the same selection rules as weekly on the actual effective date—an explicit strategy-semantic change, so legacy monthly research results are not promised to stay identical. Legacy `quarterly` names still use `rebalance_period_months` (default `1`); configure `month`/`interval=3`/`anchor` for explicit quarterly schedules. Legacy `report_based` maps to the first trading day of months 5, 9, and 11. Explicit `lag_months > 0` in non-weekly modes now raises an error; `None`/`0` are accepted without performing monthly snapshot lag. Legacy weekly mode still ignores this previously unused parameter.

Retired methods: `get_monthly_stock_pool`, `_get_weekly_stock_pool_with_lag`, `get_stock_pool_for_specific_date`. Callers migrate to the unified period entry point; direct single-date calculation uses `_select_stock_pool` internally without maintaining a second selection implementation. `get_weekly_run_dates` remains for existing date consumers and performs no stock selection.

Legacy month-end helper methods `get_last_trading_day` and `test_filter_individually` have been removed with no callers in the repository. Month-end rebalancing uses `schedule={"unit":"month","session":-1}`; diagnosing current stock selection uses unified filter logs rather than querying a separate condition set at calendar month-end.

## Data Point-in-Time and Field Configuration

Default rules live in `config/markets/cn_equity/universes.yaml`, and managers accept `pool_config_path` for an alternate file. Configs are read when creating the manager; create a new manager after modifications, and cached managers during synthesis require clearing instance caches or restarting jobs.

To preserve existing weekly results, default rules faithfully continue prior logic:

- Fundamental fields are identified by configured prefixes and explicit field sets; candidate stocks and fundamental conditions use the most recent **data-present date** strictly earlier than `T`. This is not guaranteed to be the previous trading day on the calendar.
- Fundamental snapshot dates uniformly return `YYYY-MM-DD`; daily `DATE` or midnight `TIMESTAMP` values read via DataFrames do not carry `00:00:00` into logs or subsequent date conditions; missing history still returns null and is handled by the `missing_previous` policy.
- If no prior fundamental snapshot exists, `missing_previous=same_day` defaults to using `T`; this preserves legacy behavior and does not imply all fields on day `T` are knowable at market open. Set `raise` when strict rejection is required.
- Status conditions and index constituents use `T`, with `close` in status comparisons mapped to `open` via field-alias configuration. Sort fields and percentiles do not apply this alias, continuing legacy weekly rules.
- Percentiles run after intersecting regular conditions and index constituents, computed across the remaining candidates in configured order. Fundamental fields use prior snapshots; price-table fields use `T`; other fundamental-table fields follow the prior-snapshot rule. This is not a market-wide rank and guarantees no strict stock-count ratio.
- `selection.source_priority` centrally defines source precedence: regular status conditions default to `["fundamental", "price"]`, non-fundamental percentiles default to `["price", "fundamental"]`, and sorting defaults to `["fundamental", "price"]`. Fundamental conditions and fundamental percentiles always use the fundamental table. Each condition resolves independently, and sources never shift because other conditions or sort fields are added.
- Status conditions apply left-hand field aliases first before validating all required columns and selecting the table. For example, `close < high_limit` selects the table using `open` and `high_limit` without requiring raw `close` to exist. All fields required by a single condition must reside in the same table; when both tables satisfy it, the configured priority chooses the table without cross-table joins. Sorting and percentiles do not apply status aliases.
- Numeric comparison right-hand values accept numbers, numeric strings, simple field names (such as `high_limit`), and explicit single-quoted string literals. Boolean fields keep existing string/integer compatibility; strings in `in`, `like`, and prefix matching continue literal handling. Compound SQL expressions are outside this condition interface and raise explicitly.
- Values for `in`/`not_in` must be non-empty `list`/`tuple`/`set`/`frozenset` (arrays in JSON config). Write a single code as `["000001.XSHE"]` rather than passing a bare string so it is not split into characters; dicts, generators, and empty sets are rejected. Existing SQL formatting of set elements is unchanged.
- Single quotes inside set elements, `LIKE` patterns, and prefixes are escaped by the SQL literal quoting function. `like`/`not_like` keep SQL wildcard semantics (`%` matches any length, `_` matches a single character); `starts_with`/`not_starts_with` match literal prefixes so `%`, `_`, and `!` inside prefixes are no longer interpreted as patterns.
- Prefix conditions accept only a string or a non-empty list of strings; multiple positive prefixes combine with `OR`, and multiple negative prefixes combine with `AND`. Empty lists or non-string elements raise before querying; an empty-string prefix still matches all non-NULL strings, preserving existing behavior. Field references and explicit SQL string literals in ordinary comparisons keep their contracts.
- Boolean field `==`/`!=` accepts only integers `0`/`1`, `False`/`True`, and strings `"0"`/`"1"`/`"false"`/`"true"`/`"False"`/`"True"`, including corresponding NumPy integer/boolean scalars. Float arguments (even `0.0`/`1.0`) and other invalid values raise before SQL generation rather than silently interpreting `!= 2` as false. Boolean columns support only `BOOLEAN`, integer, and the text representations above—not float storage; this interface does not alter database column types. Valid boolean comparisons never treat `NULL` as false.
- Fallback to the next configured source occurs only when the inspected schema lacks required fields; missing source tables, read failures, or missing data on the target date never trigger silent source switching. Zero matching rows on an ordinary condition query still represent an empty pool; percentiles with no computable values raise an error.
- When legacy custom stock-pool rule files omit `source_priority`, that newly added section is inherited from the bundled default config without modifying user files; existing rebalance parameters, filter conditions, and fundamental classification rules remain valid. Recreate the manager after config changes.

This refactoring does not replace data-producer point-in-time availability contracts. In particular, it must not be used to claim all day-`T` fields are tradable intraday; stricter PIT rules must be changed and verified separately.

## Errors, Caching, and Reproducibility

Missing fields, invalid/inverted ranges, out-of-bounds percentiles, query errors, missing candidate snapshots, and lack of computable percentile values all raise errors. Empty results after valid condition filtering still return an empty list. Sorting runs only on the actual source table; legacy behavior that ignored failed sorts is removed. Synthesis entry points also propagate exceptions so failures are never treated as the whole market.

Pool selection caches key by actual dates, conditions, sorting, limits, and fetch strategy—decoupled from period scheduling—and use the existing input revision token invalidation mechanism. Automated analysis pool snapshots include contract and strategy-config identity, invalidating old auto-caches; explicitly frozen hash-verified historical snapshots are never rewritten. The string/prefix fix updated the auto-snapshot contract from `resolved-selection-v2` to `literal-filters-v3` to avoid reusing results from old matching rules. Filter logs record original conditions, mapped actual conditions, tables used, and dates.

Verification covers legacy weekly synthetic-data output baselines, short/half weeks, complete periods and initial pools, cross-year anchors, month-end/quarterly schedules, consistency across frequencies on identical dates, failure propagation, import cache invalidation, and config forwarding in `FactorBase` and synthesis entry points.

## Filter Diagnostic Logs

With `QUANT_DEBUG_OUTPUTS=1` and `QUANT_DIAGNOSTICS_DIR` set, the selector appends the current unified format to `pool_filter_log.txt` in that directory. When the directory is unbound, output goes to the null device without creating files. Logging occurs only after actual computation succeeds; cache hits and mid-computation failures write no new selection logs, and file write failures emit only a warning without altering selection results.

Logs display the rebalance date, actual fundamental snapshot date, original conditions, actual conditions, source tables, filter dates, percentile thresholds, and before/after counts. Removed lists are labeled `REMOVED_SAMPLES (<sample_count> of <total_removed>)` with at most 20 stocks per step; final counts reflect sorting and `max_stocks` limits, though those two steps do not currently emit separate breakdowns. Fundamental snapshot dates are no longer labeled `T-1`, avoiding the misconception that they are always the prior trading day.

Logs accept only the unified selector's `trading_date`/`fundamental_date` and `removed_samples` format; legacy monthly `date`/`year_month` and `removed_stocks` fallbacks have been removed. Percentile helpers return threshold info only, while removal counts and samples are logged by the unified selector.

## Compatibility Boundaries of the Source-Resolution Fix

On 2026-10-28, fixes were applied for selecting tables by raw fields before mapping status fields and for percentile sources shifting when other conditions probed the price schema. Default precedence keeps fundamental-first for ordinary conditions/sorting and price-first for non-fundamental percentiles. When both tables share a column name with different values, unstable legacy percentile results cannot be treated as a compatibility promise. To pin percentiles to the fundamental source, set `source_priority.percentile` to `["fundamental", "price"]` in custom rules. Percentiles still compute sequentially on remaining candidates; threshold formulas, rebalance dates, and count truncation remain unchanged. Historical frozen configs, results, and explicit pool snapshots are not rewritten.


## Effective-Date Membership Resolution Interface

`utils.stock_pool_membership.StockPoolMembership` provides a standalone interface for callers requiring a strict membership contract:

```python
from utils.stock_pool_membership import StockPoolMembership

membership = StockPoolMembership({
    "2026-01-05": ["000001.XSHE", "000002.XSHE"],
    "2026-01-12": [],
})
filtered = membership.filter_wide(values)  # index=date, columns=stock
sql_members = membership.daily_frame(trading_dates)  # date, stock_code
coverage = membership.coverage(trading_dates)  # has_pool, member_count
```

Mappings must be non-empty, keys must be zero-padded valid `YYYY-MM-DD` strings, and members must be lists or tuples of unique, non-empty stock code strings; stock codes with leading/trailing whitespace raise an error rather than auto-trimming. `[]` on an effective date denotes an explicit empty pool; missing the entire history mapping raises an error. Members apply over `[effective_date, next_effective_date)`, carrying the last period forward with no members before the first effective date and no backfilling from future pools.

`filter_wide` preserves original rows, columns, and order—including all-NaN columns—setting only out-of-pool cells to `NaN` without mutating caller inputs; duplicate stock columns raise an error. `daily_frame` expands only requested date batches with unique `(date, stock_code)` rows, requiring normalized ascending unique dates. Dates must be parseable, NaT-free, and timezone-naive; numeric dates (int, float, bool) are rejected so they are never interpreted as timestamp offsets. This interface parses local calendar dates without querying the trading calendar. Empty batches return an empty table with explicit date/stock dtypes that can still be registered in DuckDB.

`coverage` reports expected member counts, does not represent actual price completeness, and performs no price filling, zero-filling, or coverage thresholding. When historical returns or rolling benchmarks need pre-entry data, compute historical series first before filtering by current members. Wide tables are processed by membership intervals without allocating an extra full-history boolean mask; SQL callers should pass current date chunks.

This is a new interface for explicit opt-in by callers. Existing `apply_date_level_pool_filter_to_wide_df` keeps its contract and has not been replaced repository-wide. Long-table helpers remain implemented separately, supporting legacy `YYYY-MM` and parseable date keys sorted by actual date; missing history, duplicate effective dates, invalid or duplicate members, and missing `date`/`stock_code` index levels raise errors. `[]` for a period is valid, out-of-pool rows are dropped, and original row order, values, and duplicate observations are preserved. Stock indexes still match via temporary string conversion as before without changing the returned index.


In the synthesis entry point `apply_dynamic_stock_pool_filter`, `start_date` and `end_date` may be omitted independently: only the missing bound is inferred from the panel while an explicitly passed bound is kept. When both are provided, they forward directly to the stock pool manager; when both are omitted, the panel's date range is used. Parameters control pool generation and do not slice the factor panel; when filtering is disabled or the panel is empty, the input is returned directly.

`build_stock_filters` validates custom configs before initializing the base condition manager: `stock_pool` must be a mapping, `filters` must be a list or tuple, and each item must be a mapping with non-empty string `field` and `operator`. Errors include item index rather than silently skipping malformed conditions. Omitting `filters` or passing `[]` still means no custom conditions; valid conditions preserve order with basic conditions first. Supported operators, value types, and data fields remain validated downstream during selection rather than duplicated in the constructor.

`get_all_pool_stocks` aggregates only the union of members across periods within the requested range and does not accept `skip_months`. That legacy parameter was used solely for diagnostic logs; removing it leaves the stock union and selection rules unchanged. `calendar_filters.skip_months`, `apply_to_training`, `apply_to_evaluation`, and `apply_to_backtest` in synthesis configs continue being consumed by their respective stages; skipped months must not be emulated by deleting pool effective dates, because those members can carry into subsequent unskipped dates and warm-up reads may still require those stocks.

The prediction-period entry point `compute_predict_period_dynamic_pools` reuses `build_stock_filters(include_basic=False)`, retaining the "custom conditions only" policy and raising explicitly on invalid configs. Dates still start at training end date plus 1 calendar day and end after the configured calendar-day offset; default weekly and upstream truncation rules remain unchanged. Returns `None` when dynamic pools are disabled; raises when enabled with trading days but no active periods; preserves explicit `[]` periods as empty member sets. If the entire window consists of closed market days in the local trading calendar, `{predict_start_date: set()}` is returned to indicate no predictable members for that window rather than misclassifying a valid holiday tail window as a selection failure or lifting filtering.

### Empty Results for Top-K Candidate Pools

`compute_dynamic_pools_for_topk` returns `{}` when dynamic filtering is disabled; when enabled and the generator returns no active periods, it checks the requested range against the same trading calendar: raising if trading days exist, or returning `{start_date: []}` for a pure holiday range so the backtester does not interpret an empty map as unrestricted candidate stocks. Existing non-empty mappings remain untouched, including explicitly empty member lists for a period and stock ordering.

This entry point does not accept `skip_months`; skip-month rules are handled separately by the backtester's `calendar_filters`, while candidate pools retain full effective history. Candidate pool `max_stocks` and final portfolio `top_k` belong to two separate steps.

### Skip-Month Filtering in Training and Evaluation

`apply_skip_months` validates dates on non-empty DataFrames/Series when skip-month rules are enabled: MultiIndex inputs must have exactly one `date` level; single-level indexes allow date types or parseable date strings. Numeric dates, missing dates/`NaT`, and unparseable dates are rejected. Failures raise directly rather than returning unfiltered data; valid inputs preserve original index, row order, and values while removing matched rows by position. `None`, empty objects, and unset rules retain their existing no-op behavior. Rule parsing and backtest position liquidation remain handled by their respective modules.

Skip-month rules are strictly parsed by `parse_skip_rules`: `None` or an empty sequence means no skipping; the container must be an iterable collection of rules (JSON arrays), never a bare string, bytes, dict, or scalar. Entries accept only integers `1`–`12` (or integer strings) or valid `MM-DD:MM-DD` windows, rejecting floats and booleans; invalid entries report their position instead of warning and dropping. Windows support whitespace, zero-padding, cross-year spans, and deduplication; month-day validation uses leap-year rules so `02-29` is allowed while nonexistent dates like `02-30` are rejected. Parsing and matching results for valid configs are unchanged.

Rebalance parsing uniformly validates the final merged `unit`: both explicit configs and legacy templates may use only `week` or `month`, with missing or misspelled values failing before querying the calendar. Legacy `quarterly` month intervals and fixed anchors, as well as legacy `weekly` query-window boundary semantics, remain unchanged.

When computing factors per period, an explicit empty pool (e.g., `"2024-01-05": []`) remains an effective-date boundary indicating no member signals are generated from that date until the next period. Daily mode must terminate the prior period at that boundary and carry forward the empty-pool state when output starts inside an empty-pool period rather than falling back to an earlier non-empty pool. Computation skips the empty pool itself; single-point rebalance mode still generates no signals for empty pools.

Non-empty raw tables read during per-period computation must have parseable, non-missing `date` and non-missing, non-blank `code`. Validation failures raise `ValueError` directly rather than dropping bad rows and continuing, or converting missing stock codes to strings for history-window selection. Date conversion, stock-code stringification, and sorting on valid inputs preserve existing rules; raw tables are not mutated in place, and temporary fetch ranges and pool state are still restored on failure.

Per-period computation outputs pass through unified DataFrame contract validation before checking emptiness; empty Series, `None`, etc. cannot represent normal empty results. After normalizing non-empty outputs to midnight dates, each day must have exactly one row, otherwise raising explicitly rather than auto-selecting or aggregating multiple same-day rows. Single-timestamp-per-day inputs still normalize to that day as before without mutating the returned table in place. `combine_duplicate_dates` handles only date overlaps when merging outputs across different periods and does not relax the single-row-per-day requirement of a single computation.
