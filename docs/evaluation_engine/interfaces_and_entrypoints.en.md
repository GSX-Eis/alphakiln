# Unified Evaluation Engine: Kernel Interfaces and Evaluation Entry Points

English · [简体中文](interfaces_and_entrypoints.md)

> Main contract: [Unified Evaluation Engine Overview](../EVALUATION_ENGINE.en.md) · Related topics: [Formulas and Statistics](formulas_and_statistics.en.md) · [Interval Calibration, Fixtures, and Baselines](calibration_and_benchmarks.en.md)

## 11. Kernel Interfaces

`backtest_and_analysis.evaluation.panel.EvaluationPanel.from_long` accepts a unique two-level index ordered by `(datetime, asset)`. The factor column defaults to `factor` (configurable via `factor_column`), and each remaining column corresponds to a holding period. Output consists of `float64` factor and return arrays of shape date × asset. Numeric columns must convert losslessly to `float64`, raising a per-column error if lossless conversion fails. `returns[h]` and `valid[h]` are accessed by holding period. `valid[h]` is true only where both the factor and that horizon's return are finite. Missing rows are filled with `NaN` in the panel. When the grid is omitted, dates are sorted ascending and assets follow first-appearance order. Callers can pass complete `datetimes` and `assets` and specify axis order, preserving expected slots whose entire rows are missing. `to_long()` restores observed keys and values in original row/column order with `float64` numeric columns.

In `backtest_and_analysis.evaluation.kernels`, `axis=1` computes cross-sectionally along assets, and `axis=0` computes time-series along time. Optional `valid` is a boolean array of the same shape.

| Interface | Inputs and Returns |
| --- | --- |
| `average_rank(factor, returns, *, axis, valid)` | Uses pairwise finite samples from both arrays and returns two average-rank arrays of the same shape as inputs. Non-participating cells are `NaN`. |
| `pearson(factor, returns, *, axis, valid, min_samples)`, `spearman(...)` | Returns 1D `values`, `counts`, and `reasons` reduced along the computation axis. Defaults to `min_samples=2`; evaluation entry points pass their applicable thresholds per Section 2. `reasons` is `None` when estimable and `values` is `NaN` otherwise. Insufficient samples takes precedence over constant values; when both factor and returns are constant, `constant_factor` is returned. |
| `quantile_buckets(factor, n_quantiles, *, axis, valid)` | Buckets using finite factor values and an optional signal-availability mask. Returns same-shaped `labels`, `edges` with the computation axis replaced by `n_quantiles + 1`, and 1D actual bucket counts `n_bins`. Bucket labels are 1-based, with 0 indicating unbucketed. Edges are numbered under the right-closed, minimum-endpoint-inclusive rule of `pd.qcut(labels=False, retbins=True, duplicates='drop')`, with unused edge slots filled with `NaN`. When passed directly to the kernel, interpolation computes adjacent differences in the factor's original dtype first and falls back to reference edges and labels on overflow. The Section 3 requirement of at least two buckets is checked by callers via `n_bins`. |
| `bucket_sums(values, labels, n_buckets, *, axis, valid)` | Aggregates finite, valid, bucketed values via `np.bincount`. Returns `sums` and `counts`, with the computation axis replaced by a bucket axis of length `n_buckets` ordered from 1 to `n_buckets`. Empty buckets have sum and count equal to 0. |

For cross-sectional bucketing, pass the signal-availability mask to `quantile_buckets`, then call `bucket_sums` with `valid[h]` and the same bucket labels.

## 12. Cross-Sectional Statistics Interface

`backtest_and_analysis.evaluation.cross_section.evaluate_cross_section` accepts an `EvaluationPanel`. Callers pass the complete expected signal grid in ascending time order, keeping empty slots for missing rows. Optional `signal_valid` is a boolean universe and signal-availability mask matching factor shape. Bucketing, rank autocorrelation, and turnover use valid factors at signal time. Each holding period's IC, bucket returns, and directional accuracy further use that horizon's `panel.valid[h]`.

```python
from backtest_and_analysis.evaluation.cross_section import evaluate_cross_section

result = evaluate_cross_section(
    panel,
    frequency="daily",
    hac_lag=4,
    n_quantiles=5,
    return_mode="cross_section_excess",
)
```

Defaults are `ic_method="spearman"` (or `"pearson"`), `min_samples=2` for daily and `3` when `frequency="bar"` (both overridable). `n_quantiles` defaults to 5 and must be at least 2. `return_mode` defaults to `"raw"` and also accepts `"cross_section_excess"`. `low_quantile` and `high_quantile` default to bucket 1 and the highest requested bucket and may be specified explicitly. `direction` defaults to `+1` (or `-1`) for directional accuracy. When calling `evaluate_cross_section` directly, `hac_lag` defaults to `"auto"` and also accepts a non-negative integer or a per-horizon window mapping. Auto lag applies a lower bound of `h - 1` per holding period. A directly passed integer is used as the fixed window verbatim; the caller is responsible for satisfying per-horizon lower bounds. All horizons share `alpha`, defaulting to 0.05. When [Unified Evaluation Entry Point](#15-unified-evaluation-entry-point) receives an integer, it uses `max(hac_lag, h - 1)` per horizon.

| Result Field | Shape and Meaning |
| --- | --- |
| `quantiles`, `quantile_reasons` | Bucket edges, time × asset bucket labels, per-timestamp actual bucket counts, and status. When actual bucket count is below 2, that row's labels are 0 and status is `unable_to_form_quantiles`. |
| `rank_autocorrelation` | Per-timestamp result. Computes average ranks within each signal cross-section first, then computes Pearson correlation across common assets separated by `diagnostic_period` grid slots. |
| `turnover` | Time × requested buckets, columns ordered ascending by bucket number. Numerator is the number of newly entered assets in the current bucket; denominator is the current bucket asset count. `diagnostic_period` defaults to 1. Returns `NaN` when either endpoint has no members in that bucket. |
| `horizons[h].ic`, `ic_summary` | Grid-aligned IC, valid pair counts, reason codes, and time-equal-weighted summary. |
| `horizons[h].hac` | Variance of mean IC, confidence interval endpoints, valid ICs, and grid slot count. `pair_counts` has length `L`, where position `i` corresponds to lag `i + 1`; lags exceeding the grid count as 0. |
| `horizons[h].bucket_returns`, `bucket_counts`, `bucket_summary` | Time × requested buckets of per-period bucket means and sample counts, plus bucket-keyed time-equal-weighted means, descriptive standard errors, valid timestamp counts, and reasons. |
| `horizons[h].spread`, `spread_summary` | Same-timestamp paired high-minus-low bucket spread series and corresponding time-equal-weighted summary. |
| `horizons[h].direction`, `direction_by_bucket` | Overall and bucket-keyed hit rate, up-baseline rate, lift, aggregated counts, and reasons. |

An IC vector already aligned to the time grid may also be passed directly to `bartlett_hac(ic, lag=L, alpha=0.05)`, where non-finite entries occupy their original grid slots. Results represent missing numeric values with `NaN`, and reason precedence follows Section 7.

## 13. Time-Series Statistics Interface

`backtest_and_analysis.evaluation.time_series.evaluate_time_series` accepts an `EvaluationPanel` for one frequency and one split at a time, with holding-period keys as positive integer grid steps. `panel.datetimes` covers the expected signal grid in ascending time order, and expected slots without data still occupy positions. When assets have different expected grids, the union of asset grids may be passed in the panel alongside a same-shaped boolean mask `expected_grid` marking each asset's own expected slots. Optional same-shaped boolean mask `signal_valid` marks signal availability. IC, distribution, and directional statistics also apply each horizon's `panel.valid[h]`. Splitting and label purging are performed by the caller when constructing the panel and masks.

`holding_intervals[h]` consists of two same-shaped NumPy `datetime64` arrays `(entry_timestamp, exit_timestamp)`; timezone-aware inputs should be converted to UTC beforehand. Valid pairs must have real, positive-length holding intervals. Phase groups check `[entry_timestamp, exit_timestamp)` by actual entry time; back-to-back abutment is valid, while overlap raises `AssertionError` reporting the asset, holding period, and offset.

```python
from backtest_and_analysis.evaluation.time_series import evaluate_time_series

result = evaluate_time_series(
    panel,
    holding_intervals,
    block_length=12,
    seed=791,
    n_boot=999,
    min_valid_replicates=900,
)
```

`block_length` defaults to `"auto"`, constraining the block-length lower bound by each holding period's `h`. An explicit integer block length must satisfy the lower bound for all holding periods. Each asset resamples on its own grid using the recorded seed. Defaults are `alpha=0.05`, `min_samples=3`, `ic_method="spearman"`, and `direction=+1`. When `ic_method="pearson"`, point estimates and phase ICs use Pearson while bootstrap still corresponds to the separately reported `spearman_ic`.

The single-split statistics interface can bucket each asset's available factors independently into `n_quantiles=5` quantile buckets on the passed panel, recording actual bucket counts and edges. When fewer than two quantile intervals are formed, bucket labels are 0 and `unable_to_form_quantiles` is returned. Alternatively, a same-shaped integer array `bucket_labels` may be passed, where 0 means unbucketed and 1 through `n_quantiles` are declared bucket labels, preserving empty buckets. Edge slots for external bucketing are `NaN`. Signals missing return labels keep their bucket labels.

| Result Field | Meaning |
| --- | --- |
| `horizons[h].instruments[asset].ic`, `spearman_ic` | IC, pair count, and reason code over all pairwise valid timestamps for the current asset. Each of the three arrays from the shared kernel has one element. |
| `bootstrap` | Spearman interval endpoints, grid size, block length, seed, replicate count, valid replicate count, minimum valid replicates, `alpha`, confidence level `1 - alpha`, and reason code. |
| `returns`, `returns_by_bucket` | Overall and per-bucket sample count, equal-weighted mean, sample standard error, and linearly interpolated `p5`, `p25`, `p50`, `p75`, `p95`. Tail means include observations equal to the threshold, corresponding to `mean_le_p5`, `mean_le_p25`, `mean_ge_p75`, `mean_ge_p95`. Overall with no observations is `insufficient_samples`; empty buckets are `empty_bucket`; with a single observation only standard error is missing. |
| `direction`, `direction_by_bucket` | Overall and per-bucket directional accuracy, up-baseline rate, lift, hit count, denominator, and up count computed per Section 5 rules. |
| `non_overlapping_ic` | Phase ICs, pair counts, and reason codes keyed by `0` through `h - 1`, including empty phases. |
| `horizons[h].ic_summary`, `non_overlapping_ic_summary` | Overall or per-phase total asset count, valid IC count, asset-equal-weighted mean, and median. When no valid ICs exist, returns `no_valid_instruments`. |

## 14. Train and Out-of-Sample Evaluation Interface

`backtest_and_analysis.evaluation.split.evaluate_splits` takes a panel, a `SplitConfig` or dict with matching fields, and a complete, ascending, timezone-aware `signal_available_at` aligned along the panel's time axis. True signal availability time is chosen per frequency. If a Bar panel is keyed by open time, availability timestamps must be passed separately. When availability times differ across markets, callers align the panel by availability time first. The asset axis and expected time grid are predetermined by the caller.

- `exit_timestamps[h]` uses a panel-shaped UTC `datetime64` array. For daily, `DailyReturnLabels.scheduled_exit_dates(h)` obtains each signal trading day's scheduled exit date and maps it to the verified trading-day close time, aligned by the caller to the panel axis. For Bar, `label_forward_returns(..., include_scheduled_exit=True)` yields `scheduled_exit_timestamp`, which remains populated even when the scheduled exit price is missing. Bar timestamps and coverage boundaries follow the label entry point's session grid and coverage scope.
- `mode="cross_section"` uses `per_cross_section`. `mode="time_series"` uses `fitted_on_train` and additionally requires `entry_timestamps` with the same shape and holding-period keys. Time-series holding-period keys use positive integers. Statistics retain the panel's return unit, and existing parameters retain their names from Sections 12 and 13.
- Output is keyed by `train` and `oos`, each providing `statistics`, per-horizon aligned `valid` and `split_purged_count`, plus `quantile_scheme` and `fit_identity`. Time-series fit identity supports string or integer asset identifiers.
- `align_released_features` enforces Section 2 gating within a single asset and high-timeframe feature stream, indexing results by low-timeframe signal availability time. Inputs contain `high_tf_bar_end`, the feature's own `signal_available_at`, and feature columns. Outputs are missing when no Bar has been released yet.

## 15. Unified Evaluation Entry Point

`EvaluationEngine` accepts aligned, labeled `EvaluationPanel` inputs. Each panel corresponds to daily or a single Bar frequency. The unified interface computes in the passed return unit, with holding-period keys as grid steps. Cross-frequency research panels constructed directly use decimal returns. `evaluate_bars()` passes percent returns so that standard tables, splits, and diagnostics in the main contract share the same unit. Label computation still selects the daily or Bar execution convention per Section 1.

```python
from backtest_and_analysis.evaluation import EvaluationEngine

run = EvaluationEngine("cross_sectional", frequency="daily").evaluate(
    panel, quantile_scheme="per_cross_section",
    return_mode="cross_section_excess", hac_lag=4,
)
daily = run.splits["full"].statistics
```

`EngineResult.splits` contains `full` for full-sample runs, or `train` and `oos` when split. Each split carries statistics, per-horizon valid masks, purge counts, quantile scheme, and fit identity. Daily time series can merge columns such as `"1D"` and `"5D"` from `DailyReturnLabels.returns` directly into the factor panel. Returns, valid masks, and execution timestamp mappings match by positive integer trading-day steps, accepting equivalent integer or `D/d`-suffixed keys; duplicate aliases within the same mapping raise an error. Statistics, masks, and purge counts output integer keys uniformly, whereas daily cross-section retains input keys. Splitting still uses actual close availability time, and daily returns retain the close-to-close decimal convention. Continuous futures open-to-close labels compute percent returns on the Bar grid; cross-session requires explicitly supplying the continuous-contract source and fetching execution prices from each signal's original contract. [`QuantileScheme`](../../backtest_and_analysis/evaluation/quantiles.py) supports `per_cross_section` and `fitted_on_train`. `cross_sectional` uses `per_cross_section` and supports `raw` and `cross_section_excess`. Cross-sectional results include HAC intervals, bucket returns, spreads, rank autocorrelation, turnover, and directional accuracy. `time_series` uses `raw`, uses `fitted_on_train` when split on training, or accepts a frozen `quantile_fit` for full-sample computation. Full-sample time series without a frozen fit switches to descriptive quantiles with `quantile_scheme` and `fit_identity` set to `None`.

Timestamps and masks for train/out-of-sample splits follow Section 14 conventions. Full-sample time-series inference uses `entry_timestamps` and `exit_timestamps`, outputting block bootstrap intervals, conditional return distributions, and verified non-overlapping diagnostics. When the two holding timestamps are omitted, `intervals_verified` is `False`, phase ICs sample by grid position, and the bootstrap interval reason code is `holding_intervals_unavailable`. Cross-sectional holding periods use integer grid steps, and daily also supports keys like `"5D"`. On the unified entry point, `hac_lag` defaults to `"auto"`, using the structural lower bound `h - 1` per holding period; explicit integers are clamped to `max(hac_lag, h - 1)`. When per-horizon lags must be specified directly, use [Cross-Sectional Statistics Interface](#12-cross-sectional-statistics-interface). Time-series `block_length` defaults to `"auto"` with lower bound `h` per horizon, seed 0, 999 replicates, and minimum 900 valid.

The daily runner dictionary preserves legacy Spearman rounding and pandas sample standard deviation, and retains a sole IC as IR. The quantile primary path uses the engine to compute per-bucket means and per-bucket standard errors of same-day cross-section excess returns, where standard error is the in-bucket sample standard deviation divided by the square root of sample count, missing when fewer than two observations exist. The runner's explicit fallback switch returns raw per-bucket means and the legacy wide table.

The daily runner engine path outputs per-horizon HAC calibration and usability metadata in `result["ic"].attrs["hac_inference"]`. The legacy `newey_west_mean_test(values, max_lag)` tuple and the monthly `ic_t_stat` / `ic_p_value` generated from it are retained as uncalibrated descriptive diagnostics; these values may be inspected when computable, but significance interpretation is not usable.

### Bar Single-Pass Evaluation and Feature Switches

`evaluate_bars()` generates labels first and then processes each evaluation group once through the unified engine. Lightweight runs process observed samples by frequency and holding period, and the standard time-series IC table takes phase 0 of the candidate sequence. Time-series descriptive quantiles bucket by valid labels with contiguous indexing, and returns are published in percent. When inference or diagnostics are requested, time series groups by `(frequency, instrument_id)` and cross-section groups by `frequency`. Each group calls `EvaluationEngine.evaluate()` once and assembles both `descriptive` standard tables and `splits` grid statistics from the same `EngineResult`. Time-series inference checks all phases of the expected grid and actual holding intervals. Diagnostic rendering reads inference statistics from that result.

| `EvaluationEngine.evaluate()` Switch | Effect | Bar Usage |
| --- | --- | --- |
| `all_non_overlapping_phases` | Time series defaults to checking all `h` phases; when `False`, computes only phase 0 | Standard time-series table uses phase 0; grid inference uses all phases |
| `signal_diagnostics` | Cross-section defaults to computing rank autocorrelation and bucket turnover; skipped when `False` | Disabled for Bar cross-section |
| `return_diagnostics` | Defaults to computing directional accuracy and time-series return distributions or cross-sectional bucket time means, spreads, etc. | Lightweight tables disable extra details; grid inference enables them |

The Bar Python API and Harness request inference through explicit options such as `split`, `bootstrap`, `hac_lag`, `calibration_scenario`, and `trial_selection`; see [Parameters Table](../time_series_contract/evaluation_cli_and_results_db.en.md#unified-engine-parameters). `EvaluationResult.ic_inference` provides standard-table IC usability keyed by `(frequency, horizon_bars, instrument_id)`, with `instrument_id` equal to `None` for cross-sectional keys. Lightweight time series lacks verified holding intervals, so bootstrap intervals are unavailable while IC remains usable as a descriptive statistic. `summary.json` publishes standard-table usability, grid-inference sample intervals and gates, and candidate ledgers together as [`bar_evaluation.v2`](../time_series_contract/evaluation_cli_and_results_db.en.md#bar_evaluationv2-artifact-contract).
