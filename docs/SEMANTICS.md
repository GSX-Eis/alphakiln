# Data and Evaluation Semantics

English · [简体中文](SEMANTICS.zh-CN.md)

This document explains interface conventions and boundaries callers must confirm. See [Factor Interface](FACTOR_INTERFACE.md) for factor implementation, [Data Import](DATA_IMPORT.md) for local file fields, and [JoinQuant Toolchain](JOINQUANT.md) for cloud inputs and packaging.

## Date and Stock Keys

- Daily `date` represents actual trading days; weekends and holidays are never artificially filled. Minute inputs retain Bar timestamps and cannot be truncated to dates as unique keys.
- Local CSVs and database tables typically use `stock_code`, whereas factor calculation long tables use `code`. `(date, code)` must be unique within the same frequency; duplicate records must be traced to their source or explicitly aggregated rather than arbitrarily keeping the last row.
- Stock codes are strings preserving leading zeros and market suffixes. Standardize identifiers before joining across sources; never assume identical digits across different markets represent the same security.
- Unify exchange timezones and Bar timestamp semantics before converting to timezone-naive dates or timestamps used by interfaces; never mask timezone offsets by naively stripping timezone info. The daily template accepts only timezone-naive trading dates without intraday times.
- Financial `end_date` is the reporting period end date, while `pub_date` is a critical input for point-in-time availability. Joining directly on `end_date` against historical prices can introduce lookahead bias; imports store dates without automatically guaranteeing point-in-time filtering on all queries.

## Adjustment, Money, and Volume

The price field `factor` is the cumulative price adjustment factor, not a strategy factor score. The public single-factor CLI defaults this column to `1` when absent; only interpret this as "no corporate actions" if the data source genuinely needs no adjustment, rather than treating missing real adjustment data as unadjusted.

`FactorBase` uses the [shared PIT implementation](../utils/pit.py): sorted per stock, anchored to the last valid adjustment factor within the input window (some call paths accept an explicit anchor). Let the ratio be `r = factor / factor_end`: prices are multiplied by `r`, `volume` is divided by `r`, and `money` stays unchanged. Valid price rows must have finite positive adjustment factors. When a non-empty input includes price or volume columns, missing the entire `factor` column raises `ValueError` (`pit_factor_column_missing`), so price-based factors should declare this field explicitly. Empty tables return directly; inputs containing no adjustable price or volume columns (such as amount-only inputs) pass through unchanged when `factor` is absent. Filling `1` when missing in the public CLI is entry-point behavior, not a fallback in that underlying function.

`money` denotes turnover/amount and `volume` denotes share/contract volume; the two are not interchangeable. Source currency and share/lot units must be verified by the importer. When deriving prices from `money / volume`, unify units first and clarify zero-volume, missing-value, and adjustment stages; never mix raw prices with adjusted volumes. `amount → money` and `turnover → volume` in the adapter are specific input conventions and do not apply to all external vendors.

Calling `calculate_factor(data)` directly does not auto-adjust. Never apply the same ratio twice to already-adjusted prices. Evaluation labels in the daily CLI use `close * factor`, which is not on the same numeric scale as the base class's window-anchored prices. Factors depending on absolute prices or volumes especially need to check both paths.

Window-end anchoring is not equivalent to automatic day-by-day historical replay. If appending future data to full history shifts the anchor, historical outputs can change; truncate point-by-point, unify anchor policies, and run prefix-invariance tests. Adjustment itself also does not substitute for point-in-time availability checks on other inputs.

## Missing Values, Ordering, and Windows

- Missing prices, halts, pre-listing dates, and insufficient warm-up periods must not be uniformly zero-filled. Keep `NaN` and document the algorithm's valid-sample rule; zero volume is a valid observation only when the source explicitly indicates actual zero trading volume.
- Never backfill historical missing values from future values. Forward-filling also requires defining maximum gap length, cross-session boundaries, and whether fields may carry over.
- Sort stably by stock and time before computing, and isolate groups when computing per stock. Roll wide tables after sorting by date to avoid bleeding one stock's window into the next.
- `rolling(n)` counts `n` observation rows, whereas time windows such as `rolling("7D")` represent calendar time. Missing Bars in a wide table still occupy rows; dropping missing rows in a long table before rolling per stock can produce different results. Define `min_periods`, boundary inclusivity, and aggregation denominators explicitly.
- The meaning of `shift(1)` depends on the axis and date sequence; "one row" cannot unconditionally be interpreted as "one calendar day." Cross-day intraday windows also require trading-session and Bar-count conventions.
- Cross-sectional ranking and standardization should operate on stocks available at that timestamp with explicit handling of missing values and ties. Database return order must never serve as an implicit ranking input.

## Evaluation and Execution Boundaries

- Given signal date `T`, execution lag `L`, and holding period `P`, the label is `price[T+L+P] / price[T+L] - 1`. Trailing observations lacking a complete price window are excluded from the corresponding horizon's evaluation.
- `AlphalensRunner.run` and `run_analysis` share the same execution lag and real trading-day conventions; omitting `periods`/`quantiles` in the latter inherits instance settings without extending price series.
- IC computes Spearman correlation on raw factor values without random jitter. Quantile binning runs strictly on each day's cross section with ties kept in the same bin; when ties cluster at boundaries, fewer bins than requested may be produced, and constant cross sections are skipped. Appending future data does not alter historical bins.
- The CLI does not simulate open fills, slippage, commissions, price limits, or position sizing, so IC and quantile returns must not be treated as tradable portfolio returns.
- The underlying Alphalens adapter may return empty placeholder results upon analysis failure; the public CLI rejects results with no valid-date IC and exits non-zero.
- Synthesis algorithms retain their respective time-splitting, preprocessing, and cross-validation interfaces; see [Synthesis Algorithms](SYNTHESIS.md) for limitations.
- Pickle files in caches must only be trusted files generated by yourself; never load caches provided by untrusted third parties.
- DuckDB is pinned to version `1.5.3` to match the versioned data fingerprint contract.


## Turnover and Empty Bars

Local daily factor fetching applies explicit `paused` status prior to PIT: rows with `paused=1` and `money=0` become missing, while normal trading zero-amount, non-zero-amount, and existing missing values are preserved. Even when only `money` is requested, `paused` is read and then dropped, so narrow and wide field requests obey the same rule. Custom daily turnover data sources must supply `paused`; the low-level raw data reader still returns stored values.

Minute Bars do not infer halts from `volume=0`. The same empty-amount rule applies only when the source explicitly supplies `paused`; minute sources without `paused` preserve zero amounts on valid `factor` rows. Price anchors follow the same observation rules.
This release's turnover semantics are versioned `source-money-v3`; new cache identities do not overwrite old results.
Sampled local real daily data has been accepted, while field-by-field parity against authenticated JoinQuant daily/minute data has not been accepted.
