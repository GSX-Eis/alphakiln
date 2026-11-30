# Unified Evaluation Engine

English · [简体中文](EVALUATION_ENGINE.md)

Return labels are determined by trading conventions, and the evaluation axis is determined by the research question. Both daily labels and Bar labels can be used for cross-sectional or time-series evaluation. Evaluations are reported separately by factor, frequency, holding period, and sample split, while price and time inputs follow the repository's existing contracts. [Time-Series Research Contract](TIME_SERIES_CONTRACT.en.md) · [Trading Calendar](TRADING_CALENDAR.en.md) · [Evaluation Policy](EVAL_POLICY.md)

## Table of Contents

- [1. Forward Return Labels](#1-forward-return-labels)
- [2. Pairwise Valid Samples and Ranks](#2-pairwise-valid-samples-and-ranks)
- [3. Cross-Sectional Evaluation](#3-cross-sectional-evaluation)
- [4. Single-Asset Time-Series Evaluation](#4-single-asset-time-series-evaluation)
- [5. Directional Accuracy](#5-directional-accuracy)
- [6. Overlapping Return Counterexamples and Interval Calibration](#6-overlapping-return-counterexamples-and-interval-calibration)
- [7. Unestimable States](#7-unestimable-states)
- [8. Compatibility Behavior and Intentional Differences](#8-compatibility-behavior-and-intentional-differences)
- [9. Fixture Index](#9-fixture-index)
- [10. Performance Baselines](#10-performance-baselines)
- [11. Kernel Interfaces](#11-kernel-interfaces)
- [12. Cross-Sectional Statistics Interface](#12-cross-sectional-statistics-interface)
- [13. Time-Series Statistics Interface](#13-time-series-statistics-interface)
- [14. Train and Out-of-Sample Evaluation Interface](#14-train-and-out-of-sample-evaluation-interface)
- [15. Unified Evaluation Entry Point](#15-unified-evaluation-entry-point)
- [16. S7 Time-Series Diagnostics and NQ 1min Acceptance](#16-s7-time-series-diagnostics-and-nq-1min-acceptance)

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

The unified entry point defaults to `ts_boot_adaptive_v2`. It selects block length from the dependence structure of standardized rank products, bounded below by the current holding period `h`. Circular block replicates preserve gaps and re-rank. The original sample estimates the Fisher-z standard error on the gap-preserving grid using a flat-top window with degrees-of-freedom correction, falling back to a degrees-of-freedom-corrected Bartlett estimate if the flat-top spectral floor fails the guardrail. Replicate samples estimate standard errors from complete independent blocks and residual block weights, and the studentized pivot on the Fisher-z scale is inverted to yield the Spearman interval. By default 999 replicates are requested with at least 900 valid. `BootstrapInterval` reports the version, sampling and interval methods, actual block length, effective block count, and replicate counts. Calibration implementation and parameters are in [tools/benchmarks/adaptive_inference_calibration.py](../tools/benchmarks/adaptive_inference_calibration.py). Explicit integer block lengths use the moving-block percentile interval below.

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

## 6. Overlapping Return Counterexamples and Interval Calibration

For holding-period overlap, `HAC lag ≥ h−1` and `block_length ≥ h` are adopted as necessary minimum configurations. Dependence can also originate from factors, prices, and missingness mechanisms, so interval coverage must still be calibrated after meeting the lower bounds.

Let independent single-step innovations $\varepsilon_t$ have variance 1, and $Y_t=\sum_{j=0}^4\varepsilon_{t-j}$. Population autocovariance is given by the overlap terms, $\gamma_\ell=\max(5-|\ell|,0)$. The theoretical long-run variance is

$$
\gamma_0 + 2\sum_{\ell=1}^4\gamma_\ell
= 5 + 2(4+3+2+1) = 25.
$$

Even when using the exact population autocovariances directly, Bartlett weights at $L=4$ attenuate every non-zero lag term, yielding

$$
5 + 2\sum_{\ell=1}^4(1-\ell/5)\gamma_\ell
= 5 + 2(16+9+4+1)/5 = 17.
$$

Coverage acceptance should check independent, autocorrelated, and overlapping-horizon synthetic series under fixed seeds and predetermined tolerances, and test direction using known positive and negative effects. Analyze the lags and block lengths actually used in reporting. [Evaluation Policy](EVAL_POLICY.md)

### 6.1 One-Off Synthetic Calibration

Run `python3 -m tools.benchmarks.eval_engine_coverage_calibration --output work/coverage_calibration.json` to reproduce this Section 6.1 fixed-window synthetic coverage simulation (`T=512`, `N=32`, Bartlett HAC and moving-block bootstrap; omitting `--output` writes to a local `reports/` runtime directory, which is not committed to the public repository). Note that the separate S5 / extended adaptive `cs_hac_adaptive_v1` manifests in `backtest_and_analysis/evaluation/calibration_data/` belong to Section 6.3 rather than this fixed-window run. The master seed is 791823. Each cell uses 512 missing-free expected timestamps; cross-section has 32 independent assets with 2,000 simulations per configuration, and single-asset time series runs 500 simulations per configuration using 399 moving-block bootstrap replicates per interval. The overlap cell uses five-step forward returns and an AR(1) factor independent of returns. The autocorrelated cell uses mutually independent AR(1) factors and returns, both with coefficient 0.8. Positive and negative cells use Gaussian pairs with contemporaneous Pearson correlation $\pm 0.35$.

Nominal coverage for each configuration is 95%. Per-configuration tolerances were fixed before simulation at 3× nominal Monte Carlo standard error: roughly 0.49 percentage points for cross-section (tolerance ±1.46) and roughly 0.97 percentage points for time series (tolerance ±2.92). The denominator is the total number of simulations; all intervals were estimable in this run. Cross-sectional coverage targets the population expectation of 32-asset sample Spearman (about $\pm 0.3261$ in positive/negative cells), and time-series coverage targets population Spearman (about $\pm 0.3360$ in positive/negative cells).

| Synthetic Scenario | CS Min Lag → Coverage | CS Recommended Lag → Coverage | TS Min Block → Coverage | TS Recommended Block → Coverage |
| --- | ---: | ---: | ---: | ---: |
| Independent Null | 0 → 94.15% | 0 → 94.15% | 1 → 94.00% | 1 → 94.00% |
| AR(1) Null | 0 → **65.25%** | 16 → **92.45%** | 1 → **62.00%** | 17 → **91.40%** |
| Five-Step Overlap Null | 4 → **91.95%** | 16 → 93.75% | 5 → **91.60%** | 17 → 93.20% |
| Positive Effect | 0 → 94.85% | 0 → 94.85% | 1 → 93.80% | 1 → 93.80% |
| Negative Effect | 0 → 95.20% | 0 → 95.20% | 1 → 96.80% | 1 → 96.80% |

Bold entries denote coverage below the predetermined tolerance. Each configuration was evaluated once. Positive and negative effects achieved 100% point-estimate sign accuracy and 100% interval directional detection on this grid, with two-sided intervals excluding zero in every simulation.

For this independent scenario, the lower bounds $L=h-1$ and $b=h$ are used. For this five-step overlap scenario, $L=\max(h-1,16)$ and $b=\max(h,17)$ are recommended. Those same windows still under-cover in the AR(1) scenario; neither recommended window met tolerance for AR(1). Before using for inference, re-register configurations according to actual sample length, dependence, and missingness mechanism, and calibrate on independent synthetic random streams.

The calibration registry consists of the 14 unique configurations from §6.1 and can be audited via [REGISTERED_CALIBRATIONS](../backtest_and_analysis/evaluation/calibration.py). Each frozen `CalibrationEvidence` records scenario, method, window, expected timestamps, nominal and observed coverage, tolerance, pass status, and report reference. `HACInterval` and `BootstrapInterval` express registration outcomes through `calibration_status` and `calibration_evidence`. Both fields default to `uncalibrated` and `None`. `reason` independently records whether the current interval is estimable.

Callers must explicitly declare `calibration_scenario` according to actual dependence. Registered scenarios include `independent_null`, `ar1_null`, `overlap_null`, `positive_effect`, and `negative_effect`. `resolve_interval_calibration()` matches exactly on scenario, actual interval method (Bartlett HAC for cross-sectional mean Spearman IC or moving-block re-ranking for time-series Spearman), actual lag or block length, expected grid length, and nominal coverage. Cross-section uses `grid_size`, and time series uses each asset's expected grid length. After splitting, each segment is matched individually, and missing slots on the grid still count toward length. When matched, `calibrated_pass` or `calibrated_fail` is returned according to the registered record; when scenario is undeclared, parameters do not match, or no registered evidence exists, `uncalibrated` is returned. The status describes the registered synthetic configuration.

`evaluate_interval_usability()` re-verifies the evidence against the interval's actual method, window, expected grid length, and nominal coverage. Evidence that is missing, mismatches the registered content, or contradicts the registered status is reported as `uncalibrated`. The matched registration status is preserved, and whether the current sample conforms to the frozen coverage design is checked at significance judgment time.

- `descriptive_stats_usable` is `True` whenever the point estimate is finite and has no point-estimate failure reason. For example, mean IC can still be described with a single valid cross-section even when ICIR and HAC intervals are unestimable.
- `significance_interpretation_usable` requires the interval to be estimable, registration status to be `calibrated_pass`, and coverage evidence to be applicable. §6.1 HAC requires every expected slot to have a valid IC. Moving-block bootstrap requires all expected slots to have valid factor-return pairs, and both requested and valid replicate counts to equal the registered 399. When applicability conditions are unmet, computable ICs and intervals may still be reported. Callers must also verify suitability of the scenario and remaining estimation settings. Candidate selection must satisfy the multiple-testing requirements of Section 6.2.

#### Time-Series Bootstrap Two-Sided P-Value

Enable `ts_boot_adaptive_v3_p` with `bootstrap: {p_value: true}` (Bar config) or `p_value=True` (time-series engine). It inherits v2's original-sample standard error, sampling, interval algorithm, and random stream. Under the null hypothesis $\rho = 0$, let $t_{obs}=z/se$, where $se$ is the original sample's `fisher_z_standard_error`. Plugging each valid pivot already used for the interval, $t^*=(z^*-z)/se^*$, into the two-sided tail count yields $p=(1+\#\{|t^*|\ge |t_{obs}|\})/(1+B_{valid})$. The interval uses its own nominal coverage, while the P-value uses the pivots directly.

When enabled, it defaults to requesting 9,999 replicates and requires at least 9,000 valid. The diagnostic scope covers the five pre-registered scenarios, requiring verified holding intervals, complete single-asset grids with $T\in\{512,1024\}$, $h\in\{1,5,20\}$, 95% intervals, at least 4 effective blocks, and minimum pairs per replicate equal to 4. Each single-asset interval publishes `p_value` and `p_value_reason`. Reason codes when missing are:

- `insufficient_replicates_for_pvalue`: requested replicates below 9,999, valid count below interval requirement, or valid fraction below 90%.
- `bootstrap_interval_unestimable`: interval is unestimable for another reason.
- `outside_pvalue_calibration_domain`: scenario or design lies outside the pre-registered diagnostic domain.
- `multi_asset_pvalue_undefined`: used on multi-asset summaries. Each asset's own interval may report the diagnostic value.

The simulation script implementation is inspectable in [`tools/benchmarks/ts_bootstrap_pvalue_calibration.py`](../tools/benchmarks/ts_bootstrap_pvalue_calibration.py) (requires user-frozen `--design`, `--preregistration-commit`, `--code-commit`, `--mode`, and `--output`; historical private preregistration inputs are not distributed in the public repository, so that exact historical run cannot be re-executed directly without your own frozen design). Retained `ts_boot_adaptive_v2` 95% coverage evidence ships in [`ts_bootstrap_v2_coverage.json`](../backtest_and_analysis/evaluation/calibration_data/ts_bootstrap_v2_coverage.json), and you can run a standalone synthetic adaptive smoke benchmark via `python3 -m tools.benchmarks.adaptive_inference_calibration --profile v2_boot --quick --output work/adaptive_v2_boot.json` (`reports/` is only a local runtime output directory and is not committed to the public repository).

#### Time-Series P-Value Confirmatory Recalibration

Independent route diagnostics pooled across the nine null cells at T=512 yielded a 5.1117% rejection rate, below the pre-registered 5.25% Route A gate. Switching to independent seeds, the main matrix evaluated T ∈ {512, 1024, 2048}, h ∈ {1, 5, 20}, and α ∈ {0.05, 0.01, 0.0025}, adding variance-standardized t(4), GARCH(1,1), and Poisson jump-gaps. T=4096 was timed only in a trial run.

For each null cell, warp-speed critical values and independent evaluation sample Monte Carlo variances were combined via the delta method. One-sided 99% rejection-rate upper bounds had to be ≤ 1.5α. All 162 null thresholds formed one Holm family targeting a 1% family-wise false failure rate. Each (T, α) pooled rejection rate had to be ≤ 1.1α, and directional power in every positive/negative control cell had to be ≥ 80%. Production P-value rejection rates at α=0.05 were additionally spot-checked on six synthetic configurations at 9,999 replicates per sample.

In the independent Gaussian null cell at T=512, h=20, α=0.0025, the rejection rate was 0.314%, with a one-sided 99% upper bound of 0.3840% exceeding the 0.375% hard ceiling. Even after excluding failed newly added features, this cell remained in the surviving scope, exceeding the pre-registered removal allowance limited to T=512, α=0.05 configurations. This recalibration round did not pass, and the v3 P-value continues to be published within its original single-asset diagnostic scope.
The recalibration scripts are inspectable in [`tools/benchmarks/ts_pvalue_recalibration.py`](../tools/benchmarks/ts_pvalue_recalibration.py) and [`tools/benchmarks/ts_pvalue_confirmatory.py`](../tools/benchmarks/ts_pvalue_confirmatory.py) (each requires committed `--design` JSON and upstream `--checkpoint` / `--diagnostic` inputs; historical private preregistration artifacts are not distributed in the public repository, so that historical confirmatory run cannot be re-executed directly without user-frozen inputs). For a standalone public synthetic benchmark, run `python3 -m tools.benchmarks.adaptive_inference_calibration --profile v2_boot --quick --output work/adaptive_v2_boot.json` (`reports/` is only a local runtime output directory and is not committed to the public repository).

### 6.2 Trial Ledger and Multiple Testing for Selection

Before viewing results, pass all `(factor_id, horizon)` candidates participating in the same selection to `calibration.TrialLedger`. Call `record(key, Trial(...))` once per candidate, retaining the statistic, raw test p-value, observation count, interval, and calibration usability returned by `evaluate_interval_usability()`. Trials lacking a raw p-value or interval must still be registered and can be retrieved via `ledger.records`. When any candidate lacks a record or a raw p-value, the ledger pauses multiple-testing adjustment and selection (`select_best` raises an error, and Bar artifacts list the missing candidates). The P-value attached to time-series v3 intervals comes from resample pivots. Because the confirmatory recalibration did not meet the pre-registered hard ceiling, v3 remains diagnostic, `evaluate_interval_usability()` returns `uncalibrated`, and time-series P-values in the Bar candidate ledger remain null.

- `adjusted_p_value` adjusts raw p-values across the full registered family, for audit only.
- `inference_adjusted_p_value` is used for decisions. The legacy fixed-window domain allows family thresholds up to the interval nominal error rate, while the legacy S5 adaptive HAC domain requires 95% intervals and a 0.05 family threshold. The extended cross-sectional HAC domain accepts 95% or 99% intervals, with family thresholds independently set to 0.05 or 0.01; this domain generates selection p-values under the pre-registered rules of §6.3. All other candidates enter adjustment with p=1, preserving the full denominator and returning null for inference p-value.
- `significant` requires the candidate to pass the gates above and have an inference-adjusted p-value no greater than the registered threshold `alpha`. `best` is the significant candidate with the smallest raw p-value, breaking ties by registration order; null when no candidate is significant.
- `selection_complete` in Bar artifacts indicates all raw p-values are present and adjustment finished. `n_observations` is the valid pair count in time series and the valid cross-section count in cross-section. `n_effective` retains the same integer as a legacy field, and `n_dependence_adjusted` is currently null (dependence-adjusted effective sample size is not estimated).
- The public ledger checks holding periods against candidate keys. Manual registration calls `evaluate_interval_usability(..., horizon=h, cross_section_sizes=counts)`, where `counts` in cross-section is the actual valid pair count per slot. Legacy fixed-window and legacy S5 core domains require 32 assets, while the S5 generalized domain allows constant widths 32–64 registered in Section 6.3. The extended cross-sectional domain registers only constant widths 256 or 1024 and requires a complete grid. Time series uses the valid pairs and resample counts within the interval. `verified_horizon` is produced only when design info is supplied and passes design checks, and must match the holding period of the candidate key and registered scenario. Candidates with missing or mismatched design info still enter audit adjustment. The caller is responsible for confirming that actual dependence matches the declared scenario.

`adjust_pvalues(p_values, method=...)` returns adjusted p-values in input order. Holm (`holm`) controls the family-wise error rate (FWER) whenever raw p-values are valid, allowing arbitrary dependence across tests. Benjamini–Hochberg (`bh`) controls the false discovery rate (FDR) and requires tests to be independent or satisfy applicable positive-dependence conditions. Use Holm when candidate dependence structure is unknown. The ledger verifies the registered manifest, and the full manifest is supplied by the caller initiating selection.

Run the public benchmark script [tools/benchmarks/trial_ledger_calibration.py](../tools/benchmarks/trial_ledger_calibration.py) to reproduce the independent synthetic stress experiments. The script outputs per-scenario coverage and multiple-testing results.

### 6.3 Adaptive Applicability Domains and Independent Calibration

Adaptive calibration matches registered domains by method version and declared dependence scenario. Checked items include valid sample count, grid length, missingness pattern and fraction, nominal coverage registered for that domain, and holding-period structural lower bounds. Early adaptive domains register 95% intervals, while the extended cross-sectional domain registers 95% and 99% intervals. Cross-section also checks effective slot width and effective degrees of freedom of Spearman IC. Time series also checks holding intervals, effective block count, requested replicates, and valid replicate count and fraction. Observations that are uncertified or outside the applicability domain stay `uncalibrated` and enter inference adjustment with p=1 in `TrialLedger.select_best()`.

`evaluation.v2` stores `interval_usability.adaptive_observation`. Registration evidence binds version, applicability domain ID, and report SHA-256. Ledger gating for cross-sectional candidates checks observation count, holding period, interval endpoints, and the Student t two-sided audit p-value recomputed at the artifact interval's nominal coverage, including boundary cases at registered thresholds. Bar ingestion re-verifies frozen applicability for the extended cross-sectional domain against trusted pre-registration source versions, while new artifacts verify against the current registration. See §6.1 for time-series v3 diagnostic P-values, and §6.1 for interpretation of the original 14 fixed-window registrations.

S4 ran a historical joint gate with root seed `93620261120` over 160 coverage cells and 4 correlated candidate families. That run had 19 under-covered generalized coverage cells and an `iid` mixed-family BH FWER of 8.60%; neither method was registered at that time.

S5 used independent root seed `93620261125` across 88 coverage cells and 4 correlated candidate families with 500 replicates per cell, judged independently per method. All 8 core cells, 54 generalized cells, 2 directional criteria, and 4 correlated families passed for HAC. Mixed-family BH was judged by FDR, with FWER reported alongside; the `iid` mixed-family BH FDR was 3.22% and FWER was 8.80%. Bootstrap passed its 8 core cells and 2 directional criteria, while 3 of 18 generalized cells covered 460/500, below the per-cell floor of 461/500. S5 overall was judged failed, while HAC was approved for registration under the independent gate.

- S5 registers 8 core domains and 1 generalized domain for `cs_hac_adaptive_v1`. Core scenarios are `iid`, `strong_ar`, `overlap`, `gaps`, `heteroskedastic`, `combined`, `positive_effect`, and `negative_effect`, using fixed `T=512, N=32` with corresponding holding periods and exact gap patterns. The generalized scenario `generalized_ar_heteroskedastic` requires `256 ≤ T ≤ 1024`, constant valid-slot width `32 ≤ N ≤ 64`, at least 180 valid slots, missingness rate at most 30%, and effective degrees of freedom at least 4. Supported holding periods are `h ∈ {1, 5, 20}`, with gap patterns `none`, `periodic_17_3`, or `periodic_17_5`. When matched and estimable, it returns `calibrated_pass`, and the ledger uses the bound two-sided p-value for significance judgment. `T=128`, `N=16`, or other out-of-domain observations remain `uncalibrated`.
An independent pre-registration evaluated `cs_hac_adaptive_v1` two-sided analytical P-values on complete cross-sectional grids. The matrix covered discrete `N ∈ {32, 64, 256, 1024}`, `T ∈ {256, 512, 1024}`, `h ∈ {1, 5, 20}`, and `α ∈ {0.05, 0.01, 0.0025}`, adding unit-variance t4 and GARCH(1,1) null effects plus positive and negative controls. Individual cells tested `size ≤ 1.5α` via one-sided 99% Clopper–Pearson upper bounds, with 1% Holm adjustment via two-sided exact binomial tests across all 540 null cells. Each `(N, T, α)` pooled null rejection rate had to be `≤ 1.1α`, and directional power in each positive/negative control cell had to be at least 80%. The fallback follows the family-wide Holm conclusion and retains only passing pre-specified discrete level combinations.
The full matrix did not pass. Following the pre-registered fallback excluding t4 and GARCH, the supplemental evidence applies only to complete constant-width Spearman grids explicitly declaring `independent_null`, `ar1_null`, or `overlap_null`. Applicable levels are `N ∈ {256, 1024}`, `T=1024`, `h ∈ {1, 20}`, and `α ∈ {0.01, 0.05}`. Existing S5 and fixed-window evidence continue to use their respective domains. For this supplemental domain, ledger audit adjustment uses the artifact's raw analytical P-value. Selection recomputes the P-value from the same statistic, HAC variance, and degrees of freedom under the pre-registered 95% interval convention, takes the smallest registered level greater than or equal to that value, and uses 1 when above 0.05. Endpoints of 95% or 99% intervals are preserved under their original convention. Family thresholds are independently 0.05 or 0.01.
Run the public benchmark script [tools/benchmarks/eval_engine_coverage_calibration.py](../tools/benchmarks/eval_engine_coverage_calibration.py) · [in-package retained summary](../backtest_and_analysis/evaluation/calibration_data/cs_hac_adaptive_v1_size.json)

- See [cs_hac_adaptive_v1_coverage.json](../backtest_and_analysis/evaluation/calibration_data/cs_hac_adaptive_v1_coverage.json) for the S5 adaptive HAC in-package coverage summary.

- `ts_boot_adaptive_v1` registers 0 domains and always returns `uncalibrated` in production. Both `T=128` and `T=256` fall below the `T=512` lower bound of the S5 generalized candidate domain.
- `ts_boot_adaptive_v2` completed 500 replicates per cell under an independent root seed in S3 calibration; all 8 core cells, 18 generalized cells, and positive/negative directional criteria passed, registering 8 core domains and 1 generalized domain. Core domains follow the 8 scenario names above, each strictly bound to `T=512`, single asset, and the corresponding holding period and gap pattern. The generalized domain `generalized_ar_heteroskedastic` supports only single-asset `T ∈ {512, 1024}`, `h ∈ {1, 5, 20}`, and gap patterns `none`, `periodic_17_3`, `periodic_17_5`, with at least 360 valid pairs and missingness rate at most 30%. The generalized domain evidence comes from the cell with largest deviation from 95%, `3:008`, with 462/500 coverage. All domains require verified holding intervals and exact gap positions, at least 4 effective blocks, at least 999 requested replicates, configured minimum valid replicates at least 900, valid replicates meeting both the configured floor and 90%, and minimum pairs per replicate equal to exactly 4. In-domain and estimable observations read back as `calibrated_pass` and bind `verified_horizon`. Intervals outside the domain, missing verification fields, or where declaration disagrees with observation remain `uncalibrated`. See §6.1–§6.2 for v2's registered coverage intervals and v3's P-value diagnostics and separate release gate.

Run the public benchmark script [tools/benchmarks/adaptive_inference_calibration.py](../tools/benchmarks/adaptive_inference_calibration.py) to reproduce the synthetic coverage and multiple-testing experiments for adaptive intervals. [Bootstrap v2 in-package coverage summary](../backtest_and_analysis/evaluation/calibration_data/ts_bootstrap_v2_coverage.json)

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

## 9. Fixture Index

- [`tests/test_eval_engine_s0_labels.py`](../tests/test_eval_engine_s0_labels.py) covers identical-price counterexamples for both label types, missing Bars, early closes, DST transitions, and futures contract rolls.
- [`tests/test_eval_engine_s4_unified_labels.py`](../tests/test_eval_engine_s4_unified_labels.py) verifies execution timestamps, prices, and units for the same price counterexamples via the unified entry point, and checks daily results value-by-value against frozen pre-refactor output.
- [`tests/test_alphalens_runner_correctness.py`](../tests/test_alphalens_runner_correctness.py) verifies that all 30 valid cross-sections of daily two-asset data retain their ICs.

Numerical counterexamples for S0-B are in [`tests/test_eval_engine_s0_counterexamples.py`](../tests/test_eval_engine_s0_counterexamples.py).

| Counterexample | Test Case | Frozen Expectation |
| --- | --- | --- |
| Missingness and ranking | `test_spearman_ranks_only_pairwise_valid_observations` | Ranking after pairwise validity yields 0.5; ranking the full factor column beforehand yields 0.3273268354. |
| Holding-period independence | `test_missing_five_day_labels_do_not_change_one_day_statistics` | Removing 5-day labels leaves 1-day IC, sample counts, bucket returns, and unestimable states identical at every timestamp. The legacy path drops constant-factor cross-sections during cleaning; the fixture preserves that cross-section's pairwise sample count and reason code for unified result acceptance. |
| Raw and cross-section excess bucket returns | `test_legacy_quantile_return_response_to_common_shift` | Adding the same constant leaves excess bucket returns on the legacy Alphalens primary path unchanged, while raw bucket returns on the forced fallback shift by that constant. |
| Time weighting and spread pairing | `test_quantile_time_weights_and_paired_spread_standard_error` | Time-equal weighting yields 3%, whereas pooling 12 observations yields 5%. The mean of same-timestamp paired spreads is 4%, with descriptive standard error 2%. |
| ICIR for a single valid cross-section | `test_single_valid_daily_ic_legacy_ir_and_frozen_icir` | Legacy IR is the sole IC (+1); unified result expects missing with `insufficient_valid_cross_sections`, corresponding to the intentional difference in Section 8. |
| Directional accuracy | `test_directional_accuracy_uses_same_denominator_for_hits_and_up_baseline` | All-long hit rate and up-baseline rate are both 80%, giving 0 lift. Zero signals abstain; zero returns enter the denominator and do not hit. |
| HAC | `test_bartlett_lag_four_understates_five_step_long_run_variance`, `test_hac_preserves_missing_slots_in_lag_one_products` | Theoretical long-run variance of five-step overlapping returns is 25, while order-4 Bartlett gives 17. Order-1 Bartlett mean variance on the missingness counterexample is 0.03125 when preserving the grid, versus 0.015625 after compacting. |

| Stage | Regression Entry Points and Fixtures |
| --- | --- |
| S1 | [Alphalens reference tests](../tests/test_eval_engine_s1_alphalens_ref.py), [daily primary path and fallback snapshots](../tests/test_eval_engine_s1_runner_golden.py), [synthetic daily snapshot](../tests/fixtures/eval_engine/baseline/synthetic.json), [performance benchmark script](../tools/benchmarks/eval_engine_baseline.py). S1-B private Harness synthetic replay results are in Section 10.2. |
| S2 | [Panel and kernel value-by-value checks](../tests/test_eval_engine_s2_kernels.py), [kernel performance gate script](../tools/benchmarks/eval_engine_kernels.py). |
| S3 | [Cross-sectional statistics](../tests/test_eval_engine_s3_cross_section.py), [time-series statistics](../tests/test_eval_engine_s3_time_series.py), [synthetic calibration and trial ledger](../tests/test_eval_engine_s3_calibration.py). |
| S4 | [Daily label endpoint frozen values](../tests/fixtures/eval_engine/baseline/s4_forward_returns.json). |
| S5 | [No-lookahead tamper tests](../tests/test_eval_engine_s5_no_lookahead.py). |
| S6 | [Unified entry point and legacy adapters](../tests/test_eval_engine_s6a_adapters.py), [Harness and JoinQuant build regressions](../tests/test_eval_engine_s6_zero_regression.py). |
| S7 | [Time-series diagnostics and synthetic NQ acceptance](../tests/test_eval_engine_s7_ts_diagnostics_nq_acceptance.py), [frozen fixture](../tests/fixtures/eval_engine/ts_diagnostics_contract/README.md). |

## 10. Performance Baselines

Baseline benchmarks measured legacy evaluation entry points on the S1-B accepted version. All three inputs were generated with seed 791, setting every 113th factor value to missing. Daily used synthetic trading days and `ForwardReturnsCalculator` to generate 1-day returns; minute evaluation used `BarReturnLabeler` to generate same-session Bar returns. Single-asset NQ used the 2020–2025 `CME Globex Equity` ETH 1-minute grid with calendar holidays and maintenance breaks excluded, evaluating holding periods of 1, 5, 15, and 60 Bars.

Below is the command S1-C used to generate legacy entry-point baselines on the S1-B accepted version.

```sh
python3 -m tools.benchmarks.eval_engine_baseline
```

Running this command on the current version calls the current adapters. Resulting timings represent only the current version; historical gates still require the S1-C frozen artifact.

Each method ran serially three times in fresh processes. Wall-clock timing started at the evaluation call, covering legacy cleaning, IC, bucketing, and default diagnostics; input generation and label calculation finished before timing started. The SciPy reference extracted pairwise valid samples per holding period, then computed IC via `groupby(date).apply(spearmanr)` on the cross-sectional path and across the entire NQ series on the time-series path. The script checked per-horizon valid pair counts, counts of cross-sections or assets with estimable IC, and mean IC, with an upper bound of `1e-12` on absolute mean IC error between legacy entry points and the reference. Daily first verified that every finite factor had a unique finite label, then used `AlphalensRunner` with `max_loss=0` to verify that cleaning retained all pairs intact.

Peak memory used `resource.getrusage(RUSAGE_SELF).ru_maxrss` in the subprocess converted uniformly to bytes, covering imports, data generation, and evaluation. JSON also recorded peak RSS prior to evaluation start. On timeout, JSON preserved completed trials and used `timeout_stage` to distinguish preparation from evaluation. Timed-out preparation trials left evaluation elapsed time and both RSS metrics null; if the other method finished preparation, the scenario still recorded measured input size and valid pair count. Timed-out evaluation preserved measured evaluation elapsed time and RSS while leaving IC and that method's median time null. If an evaluation process required forced termination, pre-evaluation measured RSS served as a lower bound.

All 18 runs completed on 2026-11-18 on Apple M2 with Python 3.12.7, NumPy 1.26.4, and pandas 2.3.3. Times in the table are medians of three runs, and RSS values are maxima across three runs per method.

| Scenario | Timestamps × Assets × Horizons | Pairwise Valid Samples | Legacy / SciPy (s) | Legacy / SciPy Peak RSS (MiB) |
| --- | ---: | --- | ---: | ---: |
| Daily CS | 1,000 × 2,000 × 1 | 1,982,300 | 21.376 / 0.992 | 807.2 / 683.2 |
| Minute CS | 60,000 × 50 × 1 | 2,971,272 | 105.673 / 32.916 | 2,068.8 / 1,843.7 |
| NQ 1min TS | 2,127,150 × 1 × 4 | 2,106,787 / 2,100,635 / 2,085,269 / 2,016,090 (1 / 5 / 15 / 60 Bars) | 36.332 / 2.897 | 3,740.3 / 3,785.6 |

Mean ICs in both cross-sections matched run-for-run, and NQ's maximum absolute difference was `5.55e-17`. Peak memory of the legacy NQ entry point was already reached during data generation. Run `python3 -m tools.benchmarks.eval_engine_baseline --output work/perf_baseline.json` locally to generate your own baseline JSON (or omit `--output` to write under a local `reports/` runtime directory, which is not committed to the public repository), or run the Section 10.1 smoke test using [`tools/benchmarks/eval_engine_kernels.py`](../tools/benchmarks/eval_engine_kernels.py) and the synthetic fixtures distributed with the repository.

### 10.1 S2-B NumPy Kernel Performance Gate

Synthetic smoke testing can be run at the public repository root. It compares kernel results on three small samples against live SciPy computation without needing a frozen baseline and skips full-scale performance thresholds.

```sh
python3 -m tools.benchmarks.eval_engine_kernels --smoke
```

To run the full-scale kernel benchmark against your own local baseline (`reports/` is only a default local runtime output directory and is not committed to the public repository), generate the baseline and pass it via `--baseline`:

```sh
python3 -m tools.benchmarks.eval_engine_baseline --output work/perf_baseline.json
python3 -m tools.benchmarks.eval_engine_kernels --baseline work/perf_baseline.json
```

Official runs use the same synthetic input generators, checking scale, label metadata, and precomputed pair counts per scenario. Each run compares kernel-returned counts per holding period against the S1-C SciPy reference, requiring equal pair counts, equal counts of estimable IC groups, and absolute mean IC error within `1e-12`. Like S1-C, wall-clock timing starts from pre-existing labels. S2-B includes arranging labels into arrays and computing Spearman across all holding periods; the two cross-sectional scenarios also include quintile assignment and in-bucket sums and counts. Synthetic Bar inputs form a dense grid and can be reshaped into arrays in generation order. S1-C's legacy entry points additionally included cleaning, full bucket statistics, and default diagnostics. The NQ gate measures single-asset time-series Spearman; training-period quantile fitting is covered in Section 14.

Wall-clock time and process peak RSS follow S1-C's three-independent-process serial convention. A separate process uses `tracemalloc` to record additional peak allocation during quintile assignment, excluding the pre-existing panel from that column. NQ memory profiling runs full-sample descriptive quintile assignment along the time axis. All three synthetic factor arrays contain finite values of ordinary magnitude or missing values; quantile computation follows the normal ordered-edge path, and extreme-value disordered-edge branches are not triggered in this benchmark.

Final re-testing on 2026-11-18 used the same machine and version setup as S1-C. Times are medians of three runs, process RSS values are maxima of three runs, and quantile allocation used separate memory sampling.

| Scenario | Pairwise Valid Samples (by Horizon) | S1-C Legacy / SciPy (s) | S2-B (s) | Gate (s) | Legacy / S2-B Peak RSS (MiB) | S2-B Quantile Alloc Peak (MiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Daily 1,000 × 2,000 | 1,982,300 | 21.376 / 0.992 | 0.524 | 21.376 | 807.2 / 617.8 | 113.2 |
| Minute CS 60,000 × 50 | 2,971,272 | 105.673 / 32.916 | 0.557 | 1.000 | 2,068.8 / 2,498.5 | 201.8 |
| NQ 1min 2,127,150 × 1 × 4 | 2,106,787 / 2,100,635 / 2,085,269 / 2,016,090 | 36.332 / 2.897 | 2.137 | 3.000 | 3,740.3 / 3,748.0 | 119.7 |

All three final re-tests passed; pairwise sample counts and estimable IC group counts matched per run and per holding period, with maximum absolute mean IC error `1.055e-15`. Process peak RSS for all three final runs was reached during preparation. The first NQ median was 3.353 s, and the subsequent two rounds were 2.410 s and 2.137 s. In an additional NQ CPU profile, ranking took 1.950 s, accounting for ~94% of the evaluation stage, of which `argsort` took 1.446 s. Per-run data and profiles were archived with the kernel gate run. The gate artifact is named `perf_kernels_20261118.json`.

### 10.2 S6-B End-to-End Gate

To run the full-scale end-to-end benchmark against your own local baseline (`reports/` is only a default local runtime output directory and is not committed to the public repository), generate the baseline and pass it via `--baseline` (or run the Section 10.1 synthetic kernel smoke test):

```sh
python3 -m tools.benchmarks.eval_engine_baseline --output work/perf_baseline.json
python3 -m tools.benchmarks.eval_engine_e2e --baseline work/perf_baseline.json
```

Timing starts from S1-C's precomputed labels and runs the switched daily, Bar cross-sectional, and Bar time-series adapters. It includes input validation, panel assembly, statistics, and legacy artifact formatting. Each scenario is measured three times in independent processes, recording per-run elapsed time, peak RSS, input scale, valid pair counts, estimable IC group counts, and mean ICs. Pair counts and estimable group counts must match S1-C per holding period, and absolute mean IC error must stay within `1e-12`. Daily also verifies via `max_loss=0` that the evaluation entry point preserves input pairs.

Final nine runs completed on 2026-11-19 on Apple M2 in 138.36 s wall-clock time with exit code 0. The table shows evaluation call times (seconds).

| Scenario | Three Run Times | Median | Ceiling |
| --- | ---: | ---: | ---: |
| Daily CS | 3.791172, 3.634596, 3.511918 | 3.634596 | 21.375780 |
| Minute CS | 0.593254, 0.555982, 0.590985 | 0.590985 | 1.000000 |
| NQ 1min TS | 1.756502, 1.778434, 1.837921 | 1.778434 | 3.000000 |

All three speed gates passed. Per-horizon pair counts and estimable IC group counts across all nine runs matched S1-C item-by-item, with maximum absolute mean IC difference `8.604e-16`. Full Bar label tables, exclusion statistics, and other v1 fields were generated within the timed window. The final artifact is `perf_s6_e2e_20261119_r5.json`.

Both the S1-A synthetic daily primary path and fallback path passed `1e-12` comparison. Plain float32 preserves per-day single-precision demeaning rounding, while pandas nullable `Float32` retains the raw-return fallback and null standard error. S1-B synthetic Harness replay matched selected factors and ordering identically across three windows, with maximum absolute error 0 across nine weights. Under fixed inputs, the 126,151-byte single-file JoinQuant build passed S6-A SHA-256 comparison. The 30-file regression across S0–S6 and affected callers yielded 802 passed and 2 skipped, with S1-B synthetic replay enabled. The two skipped tests cover the real daily primary path and forced fallback, both requiring an external drive mount for verification.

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

`EngineResult.splits` contains `full` for full-sample runs, or `train` and `oos` when split. Each split carries statistics, per-horizon valid masks, purge counts, quantile scheme, and fit identity. Daily time series can merge columns such as `"1D"` and `"5D"` from `DailyReturnLabels.returns` directly into the factor panel. Returns, valid masks, and execution timestamp mappings match by positive integer trading-day steps, accepting equivalent integer or `D/d`-suffixed keys; duplicate aliases within the same mapping raise an error. Statistics, masks, and purge counts output integer keys uniformly, whereas daily cross-section retains input keys. Splitting still uses actual close availability time, and daily returns retain the close-to-close decimal convention. Continuous futures open-to-close labels compute percent returns on the Bar grid; cross-session requires explicitly supplying the continuous-contract source and fetching execution prices from each signal's original contract. [`QuantileScheme`](../backtest_and_analysis/evaluation/quantiles.py) supports `per_cross_section` and `fitted_on_train`. `cross_sectional` uses `per_cross_section` and supports `raw` and `cross_section_excess`. Cross-sectional results include HAC intervals, bucket returns, spreads, rank autocorrelation, turnover, and directional accuracy. `time_series` uses `raw`, uses `fitted_on_train` when split on training, or accepts a frozen `quantile_fit` for full-sample computation. Full-sample time series without a frozen fit switches to descriptive quantiles with `quantile_scheme` and `fit_identity` set to `None`.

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

The Bar Python API and Harness request inference through explicit options such as `split`, `bootstrap`, `hac_lag`, `calibration_scenario`, and `trial_selection`; see [Parameters Table](TIME_SERIES_CONTRACT.en.md#unified-engine-parameters). `EvaluationResult.ic_inference` provides standard-table IC usability keyed by `(frequency, horizon_bars, instrument_id)`, with `instrument_id` equal to `None` for cross-sectional keys. Lightweight time series lacks verified holding intervals, so bootstrap intervals are unavailable while IC remains usable as a descriptive statistic. `summary.json` publishes standard-table usability, grid-inference sample intervals and gates, and candidate ledgers together as [`bar_evaluation.v2`](TIME_SERIES_CONTRACT.en.md#bar_evaluationv2-artifact-contract).

## 16. S7 Time-Series Diagnostics and NQ 1min Acceptance

Time-series diagnostic fixtures are grounded in confirmed repository input rows, standard Bar output fields, and mathematical expectations. `time-series-analysis --config <path> --diagnostics-report` publishes `time_series_diagnostics.v1`, `diagnostics_report.csv`, and `diagnostics_report.md` via the Harness alongside the four standard Bar files. Split reports use `time_series_diagnostics.v2`. Diagnostic JSON embeds the evaluation `summary.json`. Tests check file hashes, exit times, exclusion conservation, conditional returns for the same time-series group, directional counts, all grid phases, and moving-block re-ranking. Report fields and publishing sequence are specified in [Time-Series Research Contract](TIME_SERIES_CONTRACT.en.md#in-depth-time-series-diagnostics-report). Diagnostic reports attach calibration status, evidence, and both usability flags under each holding period's `interval_usability`, and display verdicts per asset and horizon after the Markdown interval table. Full-sample diagnostic CSV columns and `bootstrap` fields follow the S7 diagnostic contract.

S7 results for NQ 1min come from fixed-seed **synthetic engineering acceptance**, and reports mark `real_market_data_used=false`. Training spans 2020–2025 and OOS spans 2026. ETH inputs are generated on the CME Globex Equity expected 1-minute grid, and RTH intersects with NYSE sessions. Each view determines direction from purged 1-Bar training IC and fits quintile edges and z-score parameters on training signals. Each view's OOS reuses its corresponding training fit identity. Holding periods are 1, 5, 15, and 60 Bars, and intervals run 99 moving-block re-rankings with 240-Bar blocks for engineering acceptance.

| View | Training Grid Slots | OOS Grid Slots |
| --- | ---: | ---: |
| ETH | 2,127,150 | 354,825 |
| RTH | 585,960 | 97,530 |

Synthetic year boundaries fall inside market closures, so `same_session` labels have 0 actual cross-boundary purges. Separate boundary fixtures cover retention when exit equals the first OOS available signal timestamp and purging when one Bar later. The [synthetic report generator](../tests/fixtures/eval_engine/ts_diagnostics_contract/nq_1min.py) outputs JSON and Markdown and records data and fit identities. Real NQ 1min runs are backfilled under the frozen boundaries and evaluation policy after the external drive is mounted and data coverage is verified.
