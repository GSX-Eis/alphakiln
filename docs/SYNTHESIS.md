# Synthesis Algorithms

English · [简体中文](SYNTHESIS.zh-CN.md)

This module exports reusable implementations without personal experiment configs, research data, or pre-trained models. Numeric algorithm defaults and synthetic test fixtures are preserved; they do not represent recommended trading parameters.

To connect local import, factor computation, synthesis, price return labels, and JoinQuant bundling end-to-end, run [Local Research Workflow](LOCAL_WORKFLOW.md) first. The synthetic price-panel example below is for standalone familiarization with the algorithm interfaces.

## Runnable Example

```bash
python3 -m pip install '.[synthesis]'
alphakiln factor-synthesis-demo --method weighted_sum
```

`weighted_sum` is the default method; omitting `--method` also runs it. All seven synthesis methods (`weighted_sum`, `pca`, `lasso`, `ridge`, `elasticnet`, `quantile_elasticnet`, and `lightgbm`) run end-to-end in this demo. `synthetic_price_panel` and `synthetic_panel` construct 12 fictional instruments across 110 business days (`SYNTHETIC_DEMO` `TradingCalendar`), derive 4 causal price features (`panel_date_alignment = "raw_signal"`), and compute next-session close-to-close forward returns with verified `label_exit_dates` via `UnifiedReturnLabeler`. `weighted_sum` performs no training, retains a one-period signal lag, and writes `scores.csv`, `summary.json`, and the run's weight description; the other six methods pass the calendar-derived `label_exit_dates` to their pipelines and write `scores.csv` and `summary.json`. By default each run allocates an isolated directory. When specifying an existing directory explicitly, pass `--overwrite` to update the demo files.

By default, `weighted_score` treats missing values in a partially observed row as zero and keeps the original weights. It omits rows where all selected values are missing. A missing column named in the weights raises an error.

Strict isolation remains enforced across all supervised and PCA synthesis pipelines (`pca`, `lasso`, `ridge`, `elasticnet`, `quantile_elasticnet`, and `lightgbm`). When a pipeline is called on an artificial or unaligned response without verified `label_exit_dates` (or with same-day or incomplete exit mappings), `LabelIsolationError` is explicitly raised before entering training or creating output directories. Although PCA does not fit the response, its pipeline likewise requires a strictly windowed exit context; no pipeline bypasses that check or fabricates exit dates.

When end-to-end factor computation and teaching price labels are needed, `examples/local_factor_workflow.py` also produces forward returns via an explicit `TUTORIAL_SYNTHETIC` calendar and real label computation paths. Teaching demos prove only that the interfaces run, and should not be taken as strict CV acceptance across models. When integrating training methods yourself, pass a real producer's exit mapping or a sourced full trading calendar and valid horizons. Historical outputs are preserved and never rewritten.

## Experiment semantics version 3

New rolling experiments write `experiment_semantics_version: 3` in `algorithm_model_evidence.json` (also per synthesis), `lasso_model_selection_*.json`, the LightGBM `model_index_*.json` and the embedded LightGBM index. Return exports record the same field in `*.metadata.json`. Read a missing field as historical semantics with `metadata.get("experiment_semantics_version", 1)`. Versions 1 and 2 remain readable without migration. File format versions and the `strict_label_exit_v2` label isolation contract stay unchanged. Compare runs within a semantics version or retrain before comparing versions.

| Affected experiments | What can change on rerun |
| --- | --- |
| `lasso.yaml` and its `elasticnet.yaml` extension | Both retain IC selection on cross-sectionally ranked targets and daily decay. Each inner training fold now determines eligible features and fitted transforms. Linear outer-fold reports use full timestamps, the declared annualization frequency and the initial equity for drawdown. |
| `lightgbm.yaml` | The preset evaluates ten candidates across five expanding, purged folds before the final early-stopping window. Candidate and final fits use the same native objective, ranking groups, early stopping and feature ordering. The grid overrides the fixed learning rate, depth, leaf count and child sample count during search. Top-4 scores use original forward returns. The allowed train–validation gap is 0.0 in decimal return units. Selected parameters, scores and predictions can change. |
| Supervised and size-conditional models | Missingness, feature selection, target clipping and weighting use eligible training keys. Return metrics and IC-based weights use aligned raw returns even when labels are clipped or ranked. Positive half-life takes precedence over decay. IC and target losses keep their target definitions. CV R² now gives 1 for a perfect nonconstant prediction even at scale `1e-10`, and 0 for constant truth. The `score_weighted` excess threshold stays at `1e-8`. |
| Equity and futures backtests | Daily, weekly and monthly intraday schedules use the first executable bar of the designated calendar session. Annual returns compound by session year, including overnight sessions. Drawdown includes the first loss relative to initial equity. |

Lasso outer folds record `annual_return_status` as `ok`, `bankrupt`, `empty` or `overflow`. Annual return is null unless the status is `ok`. Any nonpositive NAV makes a fold bankrupt even if it recovers. The worst fold is the bankrupt fold with the deepest drawdown, breaking ties by earliest fold number. Otherwise the lowest finite annual return wins.

Writers require integer semantics version 3 on existing evidence (including each synthesis), selection, standalone and embedded LightGBM indexes, and return metadata before replacing them or their companion files. Use a fresh output directory or trial name for historical runs.

### Training options

- Set `lasso_n_jobs` to a nonzero integer for LassoCV, ElasticNetCV and joblib grid scoring. The default and demo use one worker. Negative values follow joblib conventions. Legacy JSON and Python accept `cv_n_jobs` when `lasso_n_jobs` is absent. An explicit `lasso_n_jobs` wins on conflict. Omit `lasso_backend` because no backend selector exists.
- Linear `param_search_metric: gt_score` requires Lasso or ElasticNet CV with truncated reranking. Set `eval_truncate_bottom_pct` strictly between 0 and 1, keep `rerank_top_m` positive and leave support stability disabled. LightGBM uses its own `lgb_param_search_metric`.
- LightGBM supports only `adaptive_grid` for `lgb_search_strategy`, even when search is disabled. Omit the selector to use that strategy. The preset uses `label_type: rank_pct` for LambdaRank. Regression target transforms apply only to regression, and `label_top_k` applies only to `topk_vs_rest`. The search uses `lgb_param_search_top_k`. Supply monotonic directions by feature name in `monotone_constraints`. With `linear_tree=true`, LightGBM constrains splits only. The fitted linear functions inside leaves can violate monotonicity.
- Strict preset YAML rejects legacy `cv_n_jobs` and runtime-only options. In JSON or Python set `target_winsorize` and `sample_weight_ic_based` on the method, and `rebalance_freq` under `performance_evaluation.top_k_strategy`. Unsupported selectors and search metrics raise errors at configuration validation.

## Modules

| Directory or File | Capabilities |
| --- | --- |
| `pipeline/` | LASSO, ElasticNet, Ridge, Quantile Regression, PCA, LightGBM, fixed weights, size-conditional synthesis, dynamic blend, sample weighting |
| `preselection/` | IC/IR, distance correlation, time-series CV, stability selection, hierarchical clustering, Barra grouping, volatility consistency, Knockoff, portfolio marginal screening, and MI implementations |
| `qlib_adapter/` | Linear/tree model wrappers, data conversion, panel-grouped purge/embargo CV, preprocessors, custom objectives, and evaluation metrics |
| `core/` | Factor and price reads, adjustment, label computation, cross-sectional preprocessing, stock-pool and calendar filtering |
| `diagnostics/` | Collinearity, VIF, condition number, and weight/selection-set stability |
| `weighting/`, `portfolio_plugins.py` | General weighting and portfolio constraint extension interfaces |
| `factor_composer.py`, `factor_reader.py`, `composite_factor_base.py` | Legacy composer, data reader, and factor base integration interfaces |

Barra grouping requires caller-supplied group configurations. MI is registered at package initialization and can be retrieved via `get_preselection_strategy("mi")`, consistent with other preselection entry points.

## Stock Keys and Weight Constraints

Qlib conversion preserves original stock key mappings, and model outputs restore the caller's codes and prediction order. Duplicate `(date, stock_code)` keys, as well as aliases mapping to the same internal security such as `600000.SH` and `600000.XSHG`, raise an error; mixed aliases across dates must also be unified before input. When using converters directly, pass `original_index` to restore original formatting.

`score`, `rank`, and `softmax` allocate weights across stocks selected by `top_pct`: first reserving `min_weight` per stock, then allocating remaining capital by strategy preference while capping stocks at `max_weight`; if remaining preferences are all zero, allocate equally. Final weights sum to 1 and obey upper and lower bounds. If the selected count `N` does not satisfy `N * min_weight <= 1 <= N * max_weight`, an explicit error is returned; adjust selection count or constraints rather than automatically breaching bounds. Identical scores follow the same rule instead of degenerating to 100% in one stock.

## Dependencies and Verification Boundaries

The `synthesis` extra provides scikit-learn, `dcor`, LightGBM, and visualization tools. Core dependencies provide NumPy, Pandas, and SciPy. The `qlib` extra installs native Qlib. Ordinary linear models and the native LightGBM fallback path do not require Qlib. The MPS solver requires PyTorch with MPS support and is not included in this verification.

Current algorithm behavior and parameters are preserved as-is. Different implementations do not share identical train/validation splitting and interval conventions: for example, the PCA pipeline subtracts `target_period` in calendar days whereas linear pipelines use trading-date boundaries; `FactorComposer` now schedules on the full trading calendar and filters training and validation samples by actual label observability; other model branches must be checked individually. Before using real forward return labels, check label exit dates, training cutoff dates, and preprocessing fit scope per interface. Public examples prove only that the interface runs, not that all algorithms are lookahead-free or live-trading ready.

Running `python3 -m pytest -q` covers public `tests/` and the tests retained in each synthesis module. Full verification requires installing `dev,synthesis`; without LightGBM, end-to-end tests for that method are skipped. Native Qlib, GPU/MPS, real market data, full trading backtests, deployment, and Windows are not verified.

In this macOS verification run, 12 BLAS thread-limit tests were skipped because the underlying runtime library does not expose controllable thread pools, and 1 real-database test was skipped as declared. Remaining tests use synthetic inputs without connecting to private databases.

## Dynamic Stock Pool Failures and Empty Results

`core.pool_manager.apply_dynamic_stock_pool_filter()` propagates data source, date, and selection exceptions when dynamic pools are enabled rather than treating failures as successful unfiltered results. Valid empty member pools or empty period mappings return an empty panel; inputs are returned unchanged only when dynamic filtering is explicitly disabled. Callers must halt or explicitly record failures rather than publishing unconstrained results.

## DuckDB Result Storage

`ResultWriter` and `FactorReader` use DuckDB. `ResultWriter.write()` replaces that factor's analysis results by default, preserving full-recompute semantics; incremental batched analysis must explicitly pass `date_range=(start, end)`, replacing old groups within that range while preserving other dates. SQLite result files are no longer used as a fallback source.

## Qlib Interface Retirement and Retraining Compatibility

The unreferenced `FactorBinConverter` and `bin_converter` module have been removed; in-memory conversion continues using `DataConverter`. Module-level convenience functions `pearson_ic_loss`, `cross_sectional_ic_loss`, `ic_eval_metric`, `sharpe_surrogate_loss`, `sharpe_eval_metric`, and `compute_cv_metric` were also removed. External callers must migrate to the corresponding objective and metric classes and cannot continue importing those names.

Sharpe training objectives fixed gradient epsilon and clipping behavior. Retraining `sharpe_surrogate` or `topk_sharpe` with old configs may change models, predictions, and Sharpe results; saved models and historical results are not rewritten. Date sorting in native LightGBM Datasets reorders features, labels, and weights in sync; already-sorted inputs keep identical results. The Sharpe evaluation callback requires a native Dataset and cannot be used as an sklearn-style callback.

## Dataset Interface and Scoring Compatibility Updates

Unreferenced `CVMetricEvaluator.evaluate_from_index`, `FactorPilotDataset.feature_names`, `FactorPilotDataset.get_segment_index`, and `FactorPilotDataset.get_original_index_for_segment` have been removed without compatibility shims. `FactorSynthesisHandler`, `FactorSynthesisHandlerStandalone`, and the `data_handler` module were also retired; shared processors, `DataConverter`, `FactorPilotDataset`, and model wrappers remain. External calls or imports referencing removed names will fail.

Reverse security conversion raises `ValueError` on `None`, `NaN`, `pd.NA`, empty strings, or whitespace-only keys. Constructing `FactorPilotDataset` directly and requesting labels fetches labels by the full keys of selected features while preserving row order; duplicate keys or missing labels for selected keys raise `ValueError` instead of filling or aggregating. Existing `NaN` label values are preserved, feature-only paths add no label restrictions, and aligned factory paths remain unchanged.

Single-day or zero-valid-date long-short returns cannot compute sample standard deviation, so Sharpe scoring returns unusable score `-inf` instead of `NaN`; multi-day formulas, annualization, and returning `0` for low standard deviation are unchanged. The existing fallback of selecting the first candidate when all candidates are invalid remains unchanged.

LGB search passes the total planned candidate count into the CV evaluator, counting failed candidates as well, so multi-candidate DSR scores and parameter selections may change. This change does not rewrite historical results. LGB train/validation and non-pooled Linear `net_topk_dsr` scoring now receive security identities, so non-zero-cost net DSR search scores and parameter selections may change; zero-cost and other metrics remain unchanged. Cost rates, turnover formulas, date sampling, and default evaluation contracts remain unchanged; pooled configs may still fall back to non-pooled when the baseline is non-finite.

### Interpretation Boundaries of Approximate DSR

`deflated_sharpe` and `net_topk_dsr` (sharing the same core) are existing approximate ranking scores whose finite values lie in `[0, 1]`, and are **not calibrated statistical confidence probabilities**. Calculations and configs remain compatible:

- Let `N` be the planned candidate count, `T` be `n_obs`, and `s` be unannualized return mean / sample std. The reference threshold is `0` when `N <= 1`, otherwise `norm.ppf(1 - 1 / N) / sqrt(T)`; at `N = 2`, the threshold remains `0`, imposing no extra penalty relative to a single trial.
- Variance is approximated as `(1 + 0.5*s² - skew*s + (kurtosis-3)*s²/4) / T` with denominator `n_obs`. Non-finite variances or those `< 1e-8` are clamped to `1e-8`, then scored with `norm.cdf((s - threshold) / sqrt(variance))`.
- This clamping can saturate short samples to `1` and must not be interpreted as "100% significant." Fewer than 2 returns or non-finite final scores return `-inf`; standard deviations `< 1e-8` return `0`. Skewness is `0` when `T <= 2`, and non-excess kurtosis is `3` when `T <= 3`.

The current implementation does not estimate cross-candidate Sharpe dispersion or the effective number of independent trials and must not claim full implementation of paper-level probability calibration. New statistical designs require separate evaluation and must not silently replace existing config behavior or rerun historical experiments.

## Preselection Behavior and Version Tag Updates

Unexpected computation errors in `DCor` workers, correlation caches, CV validation, and distribution statistics now propagate to the caller rather than masquerading as missing candidates or unfiltered success; existing `None` paths for insufficient samples remain. Knockoff FDR accepts only finite `[0, 1]` values, hierarchical clustering cluster count must be a finite positive integer (accepting integer-valued `float`), and unknown CV metrics raise `ValueError`. Barra threshold alias conflicts retain existing precedence while emitting a warning.

The following approved changes may alter selection outputs on reruns, with version tags reported; historical results and frozen hashes are not rewritten.

| Change | Report Tag |
| --- | --- |
| Barra top-up, ICIR/DCor floor, and DCorCV inner/outer floors obey correlation caps first, allowing shortfall | `fallback_correlation_version=cap_first_v2` |
| DCorCV preselects and decorrelates each fold using training data only, including inner top-3; final full-window selection retained | `fold_train_only_v2` |
| DCor/DCorCV preserves input candidate priority after thresholding; sets, metrics, and thresholds unchanged | `threshold_order_version=input_priority_v2` |
| Single-fold validation end is bounded inside the valid window without crossing holdout start; empty folds use no-fold path; purge/gap/labels unchanged | `cv_split_version=holdout_bounded_v2` |
| CV diagnostics reset on every `select` and return current folds, scores, and optimal thresholds | `cv_diagnostics_v2` |
| Dates are sorted before sampling with a local RNG; non-sampled inputs unchanged | `sampling_version=sorted_dates_v2` |
| Gaussian/TimeSeries knockoff resets old reports on every `select` | `report_lifecycle_version=per_call_v2` |
| Non-PSD 2C-S is rejected with `ValueError`, without dimension reduction or formula substitution | `covariance_validation_version=psd_guard_v2` |
| Clustering distance mode is independent of `n_clusters` threshold; other strict small-input boundaries retained | `distance_gate_version=distance_independent_v2` |
| `count` mode enforces `max_factors` at all exits by metric priority; `distance` mode does not truncate and floor does not expand candidate pool | `count_limit_version=all_exits_v2` |

Unreferenced `FactorDistributionAnalyzer.from_config_dict` has been removed without a compatibility shim; external direct calls will fail. Per-cluster error propagation in strict mode, e-value definitions for time-series knockoff, effective sample rules for hierarchical clustering, and event preprocessing in `quantile_elasticnet` are outside this batch of changes. Configured factor counts may shrink at runtime due to missingness or preselection; this neither proves historical experiments were affected nor triggers rerunning them.

## Qlib Search, Alignment, and Quantile Regression Updates

`QlibLinearWrapper.get_coefficients_df()` has been retired without a compatibility shim; external calls will fail.
`model_info` returned by current training still contains coefficients and selection results.

The following changes may alter parameters, models, or predictions obtained by retraining with old configs; saved experiment results, models, and hashes are not rewritten:

- `RidgeCV` uses explicitly constructed purged folds preserving the original purge length; raises `ValueError` when no usable folds exist.
- Non-pooled search filters non-finite per-fold and aggregated scores and refuses parameter selection when no valid candidates remain.
- `ElasticNet` rerank restores axes by the actual fitted `l1`/`alpha` grid to avoid squeeze-induced axis misinterpretation; default and single-axis grid candidates and selections may change.
- `Lasso`/`ElasticNet` rerank and custom final refit honor `lasso_tol`; default tolerance is unchanged, while explicit non-default tolerances may change models.
- `stable-support` aligns labels by full keys of selected features so reversed or interleaved labels get correct row order; duplicate or missing keys on label paths raise `ValueError`, while normal factory paths are unchanged.
- Quantile IRLS checks changes in both coefficients and intercept rather than stopping early before intercept convergence; current objective and solver remain.
- Quantile CV raises `ValueError` before final refit when there are no folds or no finite winning score; partial-fold averaging and finite tie-breaking rules are preserved.

`pinball_loss` requires 1D equal-length labels and predictions, otherwise raising `ValueError` to prevent broadcasting erroneous losses.
Existing handling of 1D equal-length inputs and empty arrays is unchanged. Existing report metadata fields for Quantile and ElasticNet were not adjusted in this update.

## Preselection Statistical Contracts and Error-Handling Updates

Hierarchical clustering strict mode now propagates computation errors from distance metrics, per-cluster representatives, and preselection backends; missing required metric columns raise explicitly.
`PreSelectionCache.get_dcor()` adds optional `raise_on_error=False`, explicitly enabled by strict callers while preserving default behavior.
Scalar metrics, bootstrap, and correlation preselection in `Stability`, as well as MI calculation/correlation filtering errors, no longer masquerade as successful empty results or retain all candidates.
Existing return paths for insufficient samples and unauthorized fallback paths in normal mode are preserved.

The following contracts may alter statistical or selection results in new runs; historical results, frozen configs, and hashes are not rewritten:

| Change | Version Tag and Boundaries |
| --- | --- |
| Time-series Knockoff e-value denominator counts `W <= -threshold` under the current threshold; original negative-count diagnostic retained | `e_value_version=threshold_negative_v2` |
| Hierarchical clustering uses common non-missing factor/label pairs (at least 10 pairs); IC drops days with fewer than 10 pairs or constant cross sections instead of fabricating zero-IC days, routing to existing rejection paths when no valid metrics exist | `metric_sample_version=pairwise10_valid_days_v2` |
| Stability IC/IR unifies common-sample and constant-cross-section handling, using sample std `ddof=1` for IR; insufficient valid days retain existing rejection rules | `metric_sample_version=pairwise10_ddof1_v2` |
| `event_driven` factors in `quantile_elasticnet` default to `winsorize_zscore`; explicit overrides still take precedence | Log `preprocess_default_version=quantile_linear_v2` |
| MI floor candidates also obey correlation caps, allowing fewer than `fallback_top_n` | `fallback_correlation_version=cap_first_v2` |
| MI greedily decorrelates by passed metric priority; rows exceeding 20,000 use local `seed=42` sampling | `input_priority_v2`, `local_rng42_v2` |

Hierarchical clustering distance computation no longer resets global random state, with distance matrices unchanged; explicit `sampling_mode` in preselection is passed through with unchanged defaults and reported as `sampling_mode_v2`.
`Stability`, `MI`, and `Portfolio` reset reports at every `select` entry, including `disabled`, empty-input, and strict failure paths; report tag `per_call_v2`.
Stability diagnostic `selection_count` rounds before casting to `int` (`rounded_count_v2`) without altering probabilities or selection outputs.
`bootstrap` iteration count must be positive, and `Portfolio` turnover cost must be finite and non-negative.

Retired internal methods without compatibility shims: hierarchical clustering `_select_representative_factors`, and `Stability` `_compute_dcor_for_all_factors` and `_filter_by_correlation`.
Direct external calls to these methods will fail. Stability's actual main path has always run `_pre_filter_by_correlation` iterating by metric priority; the previously published `correlation_filter_version=input_priority_v2` is retained and does not imply prior output changes in Stability's main path.

## Input Bindings, Storage Interfaces, and Synthesis Diagnostics Updates

Factor values and pool results write by explicit column names, allowing physical table column order to differ. Legacy result-database protection checks the full factor name set and identifies tables and columns under DuckDB's ASCII case rules. Readers preserve the caller's input bindings; failed writer candidates do not replace an installed instance.

The following unreferenced interfaces have been removed without compatibility shims; external imports or calls will fail:

- `MonthlyFactorResultWriter` and its module, `write_monthly_factor_results`.
- `get_duckdb_results_writer`, `ResultWriter.close`, `DuckDBResultsWriter.close`.
- `FactorReader.get_factor_statistics`, `FactorReader.close_connections`.
- `CompositeFactorBase.resynthesize`.

Pool result chains, shared statistics, `monthly_factor_output_table` config, and legacy tables remain; actual database connections still close per their existing lifecycle. Historical databases and persisted experiment results are not auto-migrated.

Factor caches use `factors_v3` and `processed_calendar_v3`: frozen binding identities include actual relations, raw caches are shared by factor set, and processed caches distinguish ordered factor lists. Old cache files remain. Price queries escape single quotes in stock names, and date boundaries preserve the existing contract.

Legacy `FactorComposer` rejects factor names conflicting with structural fields `date`, `stock`, and `target_return`. Auto-PCA reselects dimensionality per training window; explicit dimensionality keeps existing behavior. Feature importances and explained variances come from isolated diagnostic snapshots of each successful synthesis result, mapped in actual training feature order and no longer overwritten by later fits.

Factor correlations in `CompositeFactorBase` align on common `(date, stock)` keys before pairwise deletion of missing values, continuing to use Pearson; misaligned missingness may yield results different from earlier versions. Complete data and identical missingness masks remain unchanged.

`ic` in `FactorComposer.evaluate_performance` is now the equal-weighted mean of daily cross-sectional Spearman correlations: each day requires at least two valid stock pairs and non-constant values on both sides. `ir` is the valid-day IC mean divided by sample standard deviation (`ddof=1`), defined only when at least two valid days exist with standard deviation `> 0`, otherwise missing without annualization or zero-filling. Adds `ic_version=daily_cross_section_v1`; MSE/R2 retain their existing definitions. This changes future IC/IR values; historical metrics and frozen hashes are not rewritten.

## Qlib Metadata and Unreferenced Component Removals

Quantile search metadata records the actual best pinball score, final IRLS iterations, actual split count, total candidate grid count, and count of candidates with finite contributing scores. Partial-fold aggregation rules remain unchanged; predictions remain unchanged, while evidence hashes for new runs change and existing evidence is not rewritten.

`GaussRankProcessor`, `LimitedFillnaProcessor`, `PITFactorCalculator`, `create_pit_calculator_from_config`, and the PIT module have been removed. External imports of these names will fail. Actively used `PerFactorPreprocessor` (including `gauss_rank` mode), `PostCSStandardizeProcessor`, `BlendWithOriginalProcessor`, and pipeline helpers remain.
MI is registered at package init and accessible via the strategy factory; behavior of these interfaces does not indicate acceptance of historical experiments.


## Preselection and Pipeline Contract Updates

Portfolio's normal fallback first preserves mandatory factors present in the input columns and deduplicates them, then fills up to the greater of the original target count and the mandatory count in original column order; the normal scoring path also preserves mandatory factors without valid scores and records `no_valid_score`. Non-existent columns are still skipped, and explicit empty return under `empty_on_missing_baseline` takes precedence. Version tag `mandatory_selection_version=present_mandatory_v2`.

Volatility's sample threshold and `n_obs` accumulate only finite factor/label pairs on valid IC dates for that factor, keeping the existing minimum of 3 pairs per day (`bucket_sample_version=valid_ic_finite_pairs_v2`). Floor candidates also obey correlation caps within the original candidate pool, allowing shortfall and logging it rather than expanding the pool; disabled strategies still return all columns (`fallback_correlation_version=cap_first_v2`). Reports and diagnostics reset on every call, and duplicate full indexes raise `ValueError` instead of aggregating or deduplicating.

Daily RankIC and signal correlation in `DynamicBlend` take common finite pairs first, requiring at least 10 pairs and non-constant sides before computing Spearman; signed IC, equal-weighted valid days, cross-day `ddof=1`, and insufficient-day fallback are retained (`sample_contract_version=finite_pairs_10_v2`). Non-finite IC mean or std emits explicit failure diagnostics and falls back to `base_ratio`, preserving raw statistics (`diagnostic_version=finite_statistics_v2`). Empty Top-K inputs keep empty index structure; non-empty rules remain unchanged.

PCA training and prediction share the preprocessing configuration resolved during training; `preprocessing` takes precedence on conflict while legacy `preprocess` configs remain compatible (`preprocessing_version=shared_config_v2`). Lasso and LightGBM distribution analyses both forward `max_sample_dates` and `use_vectorized` (defaulting to `100`/`True`, version `distribution_config_version=sampling_controls_v2`). LightGBM post-processing report default is corrected to actual behavior `False`; the zero-gamma branch adds actual selection diagnostics without altering signals.

Computation exceptions in PCA, Lasso, LightGBM, and related filtering/blending paths now propagate rather than masquerading as empty, equal-weight, or static success; if rolling callers do not catch them, any window exception terminates the run. Existing fallbacks for explicit insufficient samples, missing models, or zero coefficients remain. Non-finite configs or actually used weights and parent baseline values are rejected.

The unreferenced `factor_synthesis.pipeline.custom_objectives` module has been deleted along with six legacy functions without compatibility shims; external imports will fail. Actively used `QlibCustomObjectives` remains.

The version and approved sample/floor changes above affect only future runs; historical experiment results and frozen hashes are not rewritten or auto-recomputed. Exit-date interfaces, short-history cutoff schemes, and `topk_ic_pct` passthrough in LightGBM are outside this batch of changes.


## Composer Trading Calendar and Observable Labels

`FactorComposer.synthesize_factors` now requires explicit keyword arguments `target_available_at` and `trading_calendar`. The former must share the same unique row/column axes as the return table, and the latter must be non-empty, non-missing, unique, and ordered; calling with the old signature raises an error. `CompositeFactorBase` already constructs both arguments from the actual future observations used by labels.

`training_window` and `update_frequency` count along the full trading calendar and exclude the current date from the training window; supervised training uses only labels observable by the current close (`available_at <= cutoff`). `min_observations` is the cleaned sample row count, and `min_training_dates` is the count of distinct training dates. Lasso/Ridge validation groups by complete dates and excludes unobservable training labels, fitting scaling and outlier handling on training folds only; LightGBM uses time-tail validation. PCA requires no future labels. When fitting fails, the latest successful model and scaler carry forward, or prediction is skipped if none succeeded; `training_history` records attempts, actual training days, and carry-forwards. This alters future training and predictions without rewriting historical results.

`get_pricing_data` uses a half-open upper bound at next-day midnight for minute data, covering all Bars on the end date; end-date contracts for other price and training-label entry points were not unified in this change. Observed non-positive or non-finite prices/adjustment factors are rejected in the approved label and ratio entry points, while missing values keep their existing contracts. Preprocessing parameter errors and real data access exceptions no longer silently fall back; valid small-sample, constant, or binning-degeneracy fallbacks remain. Residual outputs for single-date and empty inputs now retain `Series` shape.

## LightGBM, JoinQuant Reads, and Build-Check Updates

LightGBM search accepts only finite training, validation, and final scores, with summaries drawn from the same winning record; enabling search without a finite winner errors explicitly rather than falling back to default-parameter training. Native ranking training stably sorts by date, permuting features, labels, and weights together. Prediction reorders by the training feature list; missing, extra, duplicate columns, or a missing training feature list all error.

The L1 objective explicitly uses `native`/`mae`; the Qlib backend explicitly accepts `bagging_freq`, `min_child_samples`, and `random_state`. Retraining with old configs may produce different models; existing models, experiment results, and frozen hashes are not rewritten.

When all batches of a valuation query are empty, existing continuous fundamental fallback applies while keeping strict rules; partial empty batches are not backfilled and no retries are added. Rolling money flow fetches required prior history first before trimming back to requested dates and stocks; insufficient history stays `NaN`. Rolling windows sum finite values independently to avoid floating-point cancellation from cumulative subtraction. Pure `custom` queries with extended windows and valid start dates keep the full range rather than truncating to 120 rows. Large minute fetches chunk along existing API boundaries; injected field contracts map and deduplicate vendor factor names.

The builder rejects same-named top-level non-import bindings across different dependency modules, even when their definition text is identical. Conflict-free, diamond, and same-source repeated imports keep existing behavior.

`QlibLGBWrapper.load_model`, `JQFactorAdapter.set_get_factor_values`, and `JQFactorAdapter.set_pit_mode` are retired without compatibility shims; external calls will fail. Existing deployed strategy artifacts are not modified here; newly built strategies will adopt the data-reading behavior above, while replacing production strategies still requires human review.

## Joint Input Isolation, Calendar Caching, and Interface Retirements

Training folds use actual label exit dates and require exits strictly earlier than validation start; PCA's training window also obeys this same isolation context. Callers must pass a real producer's exit mapping, or a sourced full trading calendar and valid horizons, raising `LabelIsolationError` when missing or inconsistent. Inner isolation is determined by actual exits rather than legacy embargo-count parameters; `target_period`'s role in scoring and outer reports remains. This exception propagates through preselection, diagnostics, and the runner to halt the run rather than continuing to subsequent methods; ordinary diagnostic errors continue recording per existing contracts. The teaching example with synthetic same-day targets allows only the fixed-weight method and explicitly rejects the other six methods.

Size neutralization shifts by one day along the verified trading calendar of the full research window without forward-filling or fetching out-of-window warm-up. Prepared snapshots use `v4`, with identity covering the actual label contract and ordered session digest within the window; cache hits restore the six panels' indexes, `Series` attributes, and actual exit contexts, rebuilding when source revisions or in-window calendars change. Legacy namespaces remain.

Diagnostics add the output field `stability_switch_version="window_count_v2"`. Switching stability is defined by comparing switch counts strictly greater than `N * 0.5` where `N` is the actual weight window count. Diagnostics lacking common samples report `insufficient`; this is not passing all diagnostics. Historical diagnostics, experiment results, and frozen hashes are not rewritten or rerun.

This batch removes unreferenced interfaces and legacy implementations without compatibility shims: `FactorBase.prepare_for_alphalens`, standalone aggregations, `mul`/`sub`/`add`/`divide`/`max`/`min`, and nine math-format wrappers; `core` missing-rate/size-neutralization/label-mode and next-open wrappers, `rank`/`rank_zscore`; corresponding consumerless proxies in `main`; `PostCSStandardizeProcessor`, `BlendWithOriginalProcessor`, and corresponding post-processing/blend exports in `pipeline`; `DynamicStockPoolManager`'s `get_all_trade_days_from_db` wrapper, `create_common_filter_sets`, `_validate_index_constituents_table`, and `get_available_fields`; the retired `lasso_mps_solver` module; and `temporary_output`, `ensure_dirs`, `get_path_info`, and `ensure_qlib_initialized` wrappers. External code importing, calling, or overriding these interfaces will fail. Surviving calendar, stock-pool selection, PCA standardization, standalone Lasso blending, and real Alphalens analysis remain. Existing cloud strategies are not rebuilt or deployed; updates require separate human approval.
