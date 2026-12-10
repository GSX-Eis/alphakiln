# Unified Evaluation Engine: Mathematical Formulas, Cross-Sectional/Time-Series Statistics, and State Specifications

English · [简体中文](formulas_and_statistics.md)

> Main contract: [Unified Evaluation Engine Overview](../EVALUATION_ENGINE.en.md) · Related topics: [Interval Calibration, Fixtures, and Baselines](calibration_and_benchmarks.en.md) · [Kernel Interfaces and Entry Points](interfaces_and_entrypoints.en.md)

## 1. Forward Return Labels

Let $t$ be the trading day or Bar index where the signal occurs, $k$ be the integer entry offset, and $h\ge 1$ be the integer holding period. Subscripts use positions on the expected calendar sequence.

| Label | Entry Time and Price | Exit Time and Price | Output |
| --- | --- | --- | --- |
| Daily, $k\ge 0$ | Close of trading day $t+k$, close price $C_{t+k}$ | Close of trading day $t+k+h$, close price $C_{t+k+h}$ | `hD`, in decimal |
| Bar, $k\ge 1$ | Start time of Bar $t+k$, open price $O_{t+k}$ | Actual end time of Bar $t+k+h-1$, close price $C_{t+k+h-1}$ | `return_pct`, in percent |

$$
r^{\mathrm{daily}}_{t,h}=\frac{C_{t+k+h}}{C_{t+k}}-1,\qquad
r^{\mathrm{bar,pct}}_{t,h}=100\left(\frac{C_{t+k+h-1}}{O_{t+k}}-1\right).
$$

Daily returns are still attributed to signal date $t$ and the asset key. `ForwardReturnsCalculator` takes a close-price series and outputs date keys and return columns. Entry and exit are represented by timezone-naive trading-day keys, whose execution timestamps are both the exchange's actual close on that day. `execution_lag=0` indicates entry at the signal day's close; the caller must ensure that the signal is available at that execution timestamp.

In the existing `BarReturnLabeler`, the signal key `signal_timestamp` is the UTC start time of the signal Bar, and `signal_available_at` is the UTC actual end time of the signal Bar. `entry_timestamp` is the start of the entry Bar, `exit_bar_timestamp` is the start of the exit Bar, and `exit_timestamp` is the actual end of the exit Bar. Execution prices are recorded as `entry_price` and `exit_price`, respectively. `price_change_points` equals exit price minus entry price, in price points.

Statistical formulas across labels uniformly use decimal returns $r$, i.e. `return_pct / 100` for Bar; the original Bar label fields still use percent. IC, ICIR, and directional hit rate are invariant to positive proportional scaling of returns. Units must be stated explicitly when reporting returns, spreads, and return standard errors externally.

### Trading Calendars, Gaps, and Contract Rolls

- Daily labels advance along verified open trading days. Market holidays do not occupy slots, while early-close days still occupy one trading day. An expected trading day retains its position even if no observations exist. If either the entry or exit close price is missing, that label is missing. The daily formula requires only both endpoint close prices; when intermediate close prices are missing, the originally scheduled endpoints are still used.
- Bar labels advance on the exchange's expected grid by asset, frequency, and the selected ETH/RTH view. Market holidays, midday breaks, and session maintenance breaks do not occupy slots. Early closes follow the actual boundaries defined by the trading calendar, and bucket end times come from the schedule result. Daylight saving time generates sessions in the exchange timezone and then converts to UTC; the UTC offset for the same local time can change across sessions.
- Only observed signal Bars on the selected view's grid enter label candidacy. When a signal Bar row is completely absent, that asset, frequency, and timestamp produce zero label records across all holding periods, and neither candidate counts nor exclusion counts increase. That slot still belongs to the expected grid.
- Observed signal Bars marked incomplete (`is_complete=False`) enter candidacy and trigger `missing_bar`. For candidates that have entered, if any expected Bar in the covered range $[t+1,t+k+h-1]$ is absent or incomplete, `missing_bar` is also triggered. The originally scheduled entry and exit slots are always determined by $k,h$. Abnormal OHLC in the holding window $[t+k,t+k+h-1]$ triggers `invalid_price`. Insufficient data past coverage end triggers `insufficient_history`, and violating the selected session boundary triggers `session_boundary` (default `same_session`). Each candidate takes the first matched reason in the order `factor_missing`, `insufficient_history`, `session_boundary`, `missing_bar`, `invalid_price`, and exclusion counts are counted only once.
- Signals for continuous futures bind to the concrete contract at the signal timestamp. Only the continuous-contract entry point can explicitly enable `cross_session`. Windows crossing a contract roll still read the entry open price and exit close price from the raw Bars of the signal's contract. Roll price differences are not included in PnL, and a missing Bar in the signal contract is still handled under gap rules. Stitched or back-adjusted prices on continuous charts may be used to construct factors, while label prices are taken from the raw concrete contract. When daily close labels are used for futures, both endpoint raw close prices must likewise be fetched from the same contract as the signal. When using the legacy daily calculator, provide close series per concrete contract and let the caller select the corresponding labels per signal's contract.

The same set of hand-calculated prices yields two results at $k=h=1$: $t+1$ open 100, close 105, and $t+2$ close 103.95. Daily executes at the close of two trading days: $103.95/105-1=-0.01$. Bar executes at the open and close of the same Bar $t+1$: $100(105/100-1)=+5.0$.

### Unified Label Entry Point

`backtest_and_analysis.evaluation.labels.label_forward_returns` requires callers to pass the execution convention, entry offset `entry_offset`, and holding periods `horizons` explicitly. `ExecutionConvention.CLOSE_TO_CLOSE` corresponds to daily close-to-close, and `ExecutionConvention.OPEN_TO_CLOSE` corresponds to Bar open-to-close. Each convention defines the execution price fields, minimum allowed entry offset, grid offset of exit Bar or trading day relative to entry, return unit, and gap rules. For both conventions, `horizons` accepts a positive integer or a non-empty iterable of positive integers, including one-shot iterators.

- Daily accepts a close-price series keyed by date and asset, following the selection order: explicit calendar, price-series attributes, default trading calendar. `DailyReturnLabels.returns` is a decimal return table (`1D/5D/…`) indexed by `(date, asset)`. `DailyReturnLabels.endpoints(horizon)` returns `entry_date`, `exit_date`, `entry_price`, and `exit_price` on demand for valid signals at that horizon. Both date fields use trading-day keys.
- The Bar entry point accepts a Bar table and session calendar, with optional factor table, signal timestamps, view, session boundary, bucketing strategy, and continuous-contract source, returning the standard long table of `BarReturnLabeler.label`. The Bar table includes actual execution timestamps, prices, percent returns, and exclusion reasons. View, grid, and roll logic are handled by `BarReturnLabeler`.
- `ForwardReturnsCalculator.calculate_forward_returns` calls the unified label layer's daily implementation and returns `DailyReturnLabels.returns`. The calculator's `periods` still requires an iterable, and legacy `BarReturnLabeler`'s `horizons` still requires an int or sequence. Caching continues to use the original return-table format, while querying execution endpoints goes through the unified entry point.

## 2. Pairwise Valid Samples and Ranks

At signal timestamp $t$, $U_t$ is the candidate asset universe known at that time, $x_{ti}$ is the available factor value, and $r_{ti,h}$ is the $h$-th label. A mask is built independently for each holding period.

$$
M_{ti,h}=\mathbf 1\{i\in U_t,\ x_{ti}\text{ finite and available},\
                      r_{ti,h}\text{ finite and label valid}\}.
$$

Signals must belong to the current split. The true exit time of a training sample must be earlier than or equal to the first signal timestamp of the next split. Missingness in any holding period affects only its own mask. Cross-sectional evaluation extracts valid arrays by timestamp, and time-series evaluation extracts valid arrays along time per single asset; both rank the extracted pairwise valid samples separately, assigning average rank to ties.

$$
\operatorname{IC}(x,r)=
\operatorname{Corr}_{\rm Pearson}(\operatorname{rank}_{\rm avg}(x),
                                  \operatorname{rank}_{\rm avg}(r)).
$$

Both valid factor values and returns must each have non-zero variation. Minimum pairwise sample counts for IC follow each entry point's default convention.

| Entry Point | Default Threshold |
| --- | --- |
| Daily cross-section (`AlphalensRunner` compatibility convention) | At least 2 valid assets on the same trading day. On the legacy path, if 2 pairs remain after cleaning and both factor and return are non-constant, that cross-section's IC is retained. |
| Bar cross-section (`BarCrossSectionalEvaluator`) | At least 3 valid assets at the same signal timestamp (`min_cross_section_size=3`). |
| Single-asset time series (`TimeSeriesEvaluator`) | At least 3 valid timestamps (`min_ic_samples=3`). |

When inputs are insufficient or constant, status codes are reported per Section 7.

### Train and Out-of-Sample Splits

`split: {train_end, oos_start}` requires `train_end < oos_start`. Training takes slots whose signal availability time is no later than `train_end`, out-of-sample takes slots no earlier than `oos_start`, and slots in between do not participate in evaluation. Daily panels may also use trading days as both boundaries, in which case splits are assigned by trading day. Both segments compute statistics on their own expected grids, preserving missing slots inside each segment.

For each holding period, the actual execution exit timestamp of each training signal is compared against the `signal_available_at` of the first expected out-of-sample signal. When `expected_grid` is provided, the first expected signal timestamp is the first row where at least one asset has an expected slot, even if that row's factor is missing. Valid returns are retained if exit is earlier than or equal to that timestamp, and purged if later than that timestamp. At equal endpoints, train and out-of-sample share that known close price. The purge count `split_purged_count[h]` counts keys among available training signals whose scheduled exit crosses the boundary in this horizon; scheduled exit times are given by the label calendar, so counts remain consistent even if the crossing exit price is later missing. Purging is applied independently per holding period, and the signal itself can still participate in quantile fitting. Daily uses the actual close time of the exit trading day, and Bar uses the actual end time of the exit Bar, both including calendar-defined early closes.

### Multi-Timeframe Feature Release Time

Low-timeframe signals may use only high-timeframe Bars that satisfy both `high_tf_bar_end <= signal_available_at` and feature release time no later than the current signal. Features released exactly at the close are available, and delayed features become available after their release timestamp is reached. Among released Bars, the one with the latest close time is selected; delayed arrival of an older Bar never overwrites a newer known value. Time comparisons are unified to nanosecond precision while preserving the original time index of the low-timeframe signal.

## 3. Cross-Sectional Evaluation

A cross-section is the cross-asset sample at a single signal timestamp. $I_t=\operatorname{IC}(x_t,r_{t,h})$ is computed independently at each timestamp. The set of valid IC timestamps is $V$, with $n=|V|$. Timestamps are equally weighted, and per-cross-section sample counts are reported separately.

$$
\bar I=\frac1n\sum_{t\in V} I_t,\qquad
s_I=\sqrt{\frac{\sum_{t\in V}(I_t-\bar I)^2}{n-1}},\qquad
\mathrm{ICIR}=\frac{\bar I}{s_I}.
$$

Median IC takes the median of $\{I_t:t\in V\}$, and positive IC ratio takes $\#\{t\in V:I_t>0\}/n$. At $n=1$, mean, median, and positive ratio can be reported. Standard deviation and ICIR require $n\ge2$, and ICIR further requires $s_I>0$.

### Quantile Bucket Returns and Long-Short Spreads

Cross-sectional bucketing defaults to `per_cross_section`. Each $t$ uses only finite available factor values within $U_t$, forming right-closed intervals including the minimum endpoint using the equal-quantile rule of `pd.qcut(..., duplicates='drop')`. Identical factor values stay in the same bucket, duplicate edges are merged, buckets are numbered starting from 1 from low to high factor value, and the actual bucket count is reported. Missing labels or changing holding periods do not trigger re-bucketing. Cross-sections with constant factors or where at least two buckets cannot be formed yield no bucket statistics.

Let $S_{t,h}=\{i:M_{ti,h}=1\}$, let $S_{q,t,h}$ be the subset of assets in bucket $q$, and $n_{q,t,h}=|S_{q,t,h}|$. The cross-sectional benchmark is the equal-weighted mean of all pairwise valid assets in the current holding period.

$$
\bar r_{t,h}=\frac{\sum_{i\in S_{t,h}}r_{ti,h}}{|S_{t,h}|},\qquad
B^{\rm raw}_{q,t,h}=\frac{\sum_{i\in S_{q,t,h}}r_{ti,h}}{n_{q,t,h}},\qquad
B^{\rm excess}_{q,t,h}=B^{\rm raw}_{q,t,h}-\bar r_{t,h}.
$$

Adding the same constant to all valid asset returns on the same day shifts raw bucket returns by that constant while leaving cross-section excess bucket returns unchanged. Bucket results must declare either the `raw` or `cross_section_excess` convention. The legacy daily primary path calls `Alphalens.mean_return_by_quantile(by_date=True)`, inheriting the default `demeaned=True`, which subtracts that day's cross-sectional mean on the legacy cleaned sample. The manual fallback takes the mean of raw returns within the bucket on that day directly. Differences between the two legacy paths are recorded in Section 8. [Alphalens Implementation](https://github.com/quantopian/alphalens/blob/master/alphalens/performance.py)

Let $V_q=\{t:n_{q,t,h}>0\}$. Each bucket takes the time-equal-weighted mean $\bar B_q=|V_q|^{-1}\sum_{t\in V_q}B_{q,t,h}$ and reports $|V_q|$. For example, if two timestamps have 2 and 10 assets in the same bucket with bucket mean returns of 0% and 6%, the time-equal-weighted result is 3%.

Long-short spreads are computed between the specified high bucket $q_H$ and low bucket $q_L$, defaulting to the highest and lowest requested buckets. Whenever both have valid returns at the same timestamp, $D_t=B_{q_H,t,h}-B_{q_L,t,h}$ is computed; the equal-weighted mean $\bar D$ over paired timestamps and the paired timestamp count $m$ are reported. The descriptive standard error is $s_D/\sqrt m$, where $s_D$ is the sample standard deviation (`ddof=1`) of the paired spread series. Single-bucket standard errors across timestamps likewise use the sample standard deviation of the bucket mean series divided by the square root of valid timestamps. At least two timestamps are required to report these standard errors.

### HAC Confidence Intervals for Mean IC

The unified entry point defaults to `cs_hac_adaptive_v1`. It performs AR(1) prewhitening on the intact time grid, handles across-gap transitions with gap-length powers, and selects the Bartlett lag from the weighted innovations. The lag lower bound is `h - 1` for each holding period. The demeaned quadratic form receives a moment correction, and both the interval and the two-sided p-value share the Student t distribution and effective degrees of freedom. `HACInterval` reports the version, actual lag, prewhitening coefficient, effective degrees of freedom, critical value, and gap mode. Explicit integer windows use the fixed Bartlett HAC below.

The time axis is the pre-frozen expected signal grid (trading days or calendar-defined Bar slots). Multi-market cross-sections take the union of the pre-bound market grids. Scheduled closures do not occupy slots, while slots on the grid without a valid IC still occupy slots. Let the grid size be $N$ and $m_t=\mathbf 1\{t\in V\}$, and construct centered scores:

$$
z_t=\begin{cases}I_t-\bar I & m_t=1,\\ 0 & m_t=0.\end{cases}
$$

Here, zero represents the zero contribution of a missing observation to covariance products; the value in the IC series remains missing. Given the pre-specified Bartlett lag $L$, compute along the original grid index (1-based):

$$
\widehat{\operatorname{Var}}(\bar I)=
\frac{1}{n^2}
\left[
\sum_{t=1}^{N}z_t^2+
2\sum_{\ell=1}^{L}
 \left(1-\frac{\ell}{L+1}\right)\sum_{t=\ell+1}^{N} z_t z_{t-\ell}
\right].
$$

The inner sum at lag $\ell$ receives contributions only from valid pairs separated by $\ell$ grid positions. Valid pair counts are recorded per lag; calling `dropna` before computing adjacency is forbidden. When $n<2$, $L\ge N$, or the variance is non-finite or non-positive, the interval is marked missing per Section 7. Otherwise, the $1-\alpha$ interval is constructed via normal approximation as $\bar I\pm\Phi^{-1}(1-\alpha/2)\sqrt{\widehat{\operatorname{Var}}(\bar I)}$. When observations are missing, this interval targets the mean of observed ICs, and dependence and missingness mechanisms must still satisfy inference conditions. [Datta and Du, HAC with Missing Observations](https://www.federalreserve.gov/pubs/ifdp/2012/1060/ifdp1060.htm)

## 4. Single-Asset Time-Series Evaluation

Within a fixed asset, frequency, holding period, and split, the sample consists of factor–return pairs along the expected time grid. Every valid timestamp has equal weight. The point estimate is the Spearman IC computed once across all valid timestamps.

When a train/OOS split is present, time-series bucketing uses `fitted_on_train`. Empirical quantiles at $j/Q$ ($j=0,\ldots,Q$) are computed from finite available training factor values via linear interpolation at sorted positions $(n-1)j/Q$, with duplicate edges removed. At least two intervals must be obtained. The actual bucket count is reported, interior edges are frozen, and both outer ends extend to $-\infty$ and $+\infty$ at application time. Values on an interior edge fall into the left bucket (right-closed convention). Out-of-sample values outside the training range enter the endpoint buckets, and empty buckets keep their original numbering and zero counts. No refitting or renumbering occurs at application time. Each bucket computes metrics such as equal-weighted return mean over timestamps with valid labels in the current split; missing labels do not alter bucket labels.

Direction `d` and optional standardization are frozen alongside the quantile fit result. Direction is `+1` or `-1` pre-determined by the caller, defaulting to `+1`. If data is used to select direction, selection must be restricted to the training sample. Standardization uses the same per-asset training factor sample as quantile fitting, supporting `zscore` (mean, population standard deviation) or `median_mad` (median, unscaled median absolute deviation). A constant sample uses that constant as the exact center and replaces zero scale with 1. Standardization is a positive-scale affine transform; IC and bucketing continue to be computed on the original scale so that original ranks, ties, and exact edges remain intact. Directional accuracy uses the sign after standardization, directly comparing the factor value against the frozen center. When standardization is enabled and an asset has no available training factors, that asset cannot fit buckets and its directional signal abstains.

Train and out-of-sample results each carry the same `fit_identity` payload. Identity fields include scheme and version, requested bucket count, direction, standardization method, and per-asset finite training edges, center, and scale. `sha256` is computed over the UTF-8 JSON of these fields with sorted keys and compact separators, excluding the hash field itself. Actual application edges are determined by the frozen interior edges and extended endpoints. The cross-sectional scheme buckets per timestamp, with `fit_identity` equal to `None`.

### Block Bootstrap Confidence Intervals for IC

The unified entry point defaults to `ts_boot_adaptive_v2`. It selects block length from the dependence structure of standardized rank products, bounded below by the current holding period `h`. Circular block replicates preserve gaps and re-rank. The original sample estimates the Fisher-z standard error on the gap-preserving grid using a flat-top window with degrees-of-freedom correction, falling back to a degrees-of-freedom-corrected Bartlett estimate if the flat-top spectral floor fails the guardrail. Replicate samples estimate standard errors from complete independent blocks and residual block weights, and the studentized pivot on the Fisher-z scale is inverted to yield the Spearman interval. By default 999 replicates are requested with at least 900 valid. `BootstrapInterval` reports the version, sampling and interval methods, actual block length, effective block count, and replicate counts. Calibration implementation and parameters are in [tools/benchmarks/adaptive_inference_calibration.py](../../tools/benchmarks/adaptive_inference_calibration.py). Explicit integer block lengths use the moving-block percentile interval below.

Moving-block bootstrap is performed on the expected grid of that asset in the current split. Let the grid have $N$ slots; when the original IC is estimable and $h\le b<N$, contiguous blocks of length $b$ are taken. $\lceil N/b\rceil$ blocks are drawn uniformly with replacement from the $N-b+1$ available starting positions, concatenated, and truncated to the first $N$ slots. Factors, returns, and valid masks move together, missing slots occupy their original block positions, and blocks neither cross split boundaries nor wrap around the ends of the original series.

Each resample re-extracts the pairwise valid subset on the concatenated full sample, computes both sets of average ranks, and recomputes a complete Spearman IC. Replicates without a valid statistic are marked invalid and counted. Block length, random seed, replicate count, minimum valid replicates (at least 2), and confidence level are recorded upfront. Once the minimum valid replicates threshold is met, empirical quantiles at $\alpha/2$ and $1-\alpha/2$ of valid replicate ICs (linear interpolation) serve as interval endpoints; otherwise the interval is missing. The point estimate still comes from the original sample. When the original IC is missing, its interval inherits the same missingness reason.

Non-overlapping diagnostics test all $h$ starting offsets along the expected signal Bar grid. Each group samples by grid phase first, then applies that holding period's valid mask, reporting sample count and IC per group. Each group verifies using actual entry and exit times that half-open holding intervals are mutually disjoint.

## 5. Directional Accuracy

The factor first applies the pre-frozen direction $d\in\{-1,+1\}$, defaulting to $+1$. Signal $s=\operatorname{sgn}(d(x-c))$, where $c=0$ when unstandardized and $c$ is the frozen center when training standardization is enabled. $s=+1$ is long, $s=-1$ is short, and $s=0$ abstains. Hit rate and up-baseline rate use the same denominator. Let $A$ be the set of pairwise valid and non-abstaining samples; zero returns are included in the denominator and count as neither a hit nor an up observation.

$$
N_{\rm dir}=|A|,\qquad
H=\sum_{a\in A}\mathbf 1\{s_a r_a>0\},\qquad
U=\sum_{a\in A}\mathbf 1\{r_a>0\}.
$$

$$
\mathrm{accuracy}=\frac{H}{N_{\rm dir}},\qquad
\mathrm{up\_baseline}=\frac{U}{N_{\rm dir}},\qquad
\mathrm{lift}=\mathrm{accuracy}-\mathrm{up\_baseline}.
$$

Lift is hit rate minus up-baseline rate, multiplied by 100 when expressed in percentage points. Time series applies these formulas directly on the single asset's valid sample. Cross-section computes hit rate and up-baseline rate per timestamp first, takes the equal-weighted mean over timestamps with positive denominator, and computes lift as the difference of those summary averages. Summaries also report the summed hit counts, denominators, and up counts across timestamps. When reporting by bucket, restrict to the same bucket first and apply the same rules. For instance, if 80% of valid returns are positive and every signal is long, accuracy is 80% and lift is 0 percentage points.

## 7. Unestimable States

Unestimable metrics return a missing value (`NaN` in tables, `null` in JSON), accompanied by a reason code and available counts. A zero count is a valid count result. Only that metric is marked missing; independent statistics on which it does not depend can still be reported.

| Condition | Reason Code |
| --- | --- |
| Cross-sectional pairwise valid asset count below threshold | `insufficient_cross_section` |
| Time-series pairwise valid timestamp count below threshold | `insufficient_samples` |
| Sample count meets threshold but factor is constant / return is constant | `constant_factor` / `constant_return`; if both are constant, the former takes precedence |
| No valid IC in cross-sectional summary | `no_valid_cross_sections` |
| ICIR and sample std when only one valid cross-section exists | `insufficient_valid_cross_sections` |
| Sample std of valid IC series is zero; ICIR is missing | `zero_ic_std` |
| Failed to form two quantile intervals | `unable_to_form_quantiles` |
| Bucket has no valid observations / long-short has no same-timestamp pairs | `empty_bucket` / `no_paired_bucket_returns` |
| Descriptive return standard error has only one timestamp | `insufficient_time_points` |
| HAC unestimable | `insufficient_valid_cross_sections` (fewer than two valid ICs), `insufficient_hac_grid` ($L\ge N$), or `degenerate_hac_variance` (estimated variance non-finite or non-positive), in this order |
| Grid cannot provide at least two block start positions ($b\ge N$) / insufficient valid replicates | `insufficient_bootstrap_grid` / `insufficient_bootstrap_replicates` |
| Directional accuracy denominator is zero | `no_directional_samples` |

## 8. Compatibility Behavior and Intentional Differences

| Item | Legacy Path Behavior | Unified Definition or Handling |
| --- | --- | --- |
| Daily IR with only one valid IC (intentional difference) | `AlphalensRunner` fills the sole IC into IR | Unified result has missing ICIR with reason `insufficient_valid_cross_sections`. Compatibility behavior of legacy-format adapters is verified separately. |
| Daily NumPy unsigned entry offset (legacy bug fix) | Legacy shift logic could negate `np.uint8(1)` and wrap around to 255, using a wrong entry price or wrong valid signal key. | Daily validates the offset first and casts to Python `int`, so shift and execution endpoints use the same offset. Old cache keys could not distinguish offset types of equal numeric value; new computations use `forward_returns.v4` cache keys. |
| Cross-sectional quantile return convention | Legacy daily primary path subtracts same-day cross-sectional mean by default; manual fallback uses raw mean | Section 3 specifies both conventions, and results declare which convention is used. |
