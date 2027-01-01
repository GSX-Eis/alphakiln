# Evaluation Policy

English · [简体中文](EVAL_POLICY.zh-CN.md)

## Unified Evaluation Engine

- Use the signal availability clock to assign train and OOS samples. For each
  horizon, purge training labels whose actual exit is later than the first
  expected OOS signal's availability. Keep exits at that boundary. Map daily
  exits to the scheduled trading-session close and Bar exits to the scheduled
  Bar end, accounting for early closes. Keep each horizon's eligibility and
  purge counts, including scheduled crossings whose exit prices are missing.
- Use `per_cross_section` with the signal-time universe and finite available
  factors. Missing future labels affect valid-pair counts. Use
  `fitted_on_train` for a time-series split. Freeze edges, direction and any
  standardization from training only and report the same `fit_identity` for
  train and OOS. Full-sample time-series bins are descriptive.
- Freeze the confidence level, time grid and inference settings before viewing
  outcomes. For cross-sectional mean IC use Bartlett HAC on the intact grid,
  with lag at least `h - 1`. For time-series Spearman IC use paired moving
  blocks of length at least `h`, preserving missing slots and reranking
  each replicate. Record the seed, replicate count and minimum valid count.
  The opt-in `ts_boot_adaptive_v3_p` reports a diagnostic two-sided P value
  from the same studentized pivots. It requires at least 9,999 requested
  replicates, 90% valid replicates and a matching preregistered single-asset
  design. Validate raw P-value size separately at 0.05, 0.01 and 0.0025 before
  using this method for candidate selection.
  The confirmatory recalibration combines Monte Carlo uncertainty from the warp-speed cutoff
  and evaluation draws. The 162 null threshold rows form one Holm family
  at 1%. Require each one-sided 99% size upper bound to be at most 1.5α,
  size pooled within each (T, α) to be at most 1.1α, and directional
  power of at least 80% for both effect signs. Require the preregistered
  production P-value equivalence spot check and apply only preregistered
  scope reductions.
  Validate coverage against independent, serially correlated and overlapping
  synthetic nulls with a predetermined tolerance, plus known positive and
  negative effects. Report coverage failures and the tested settings. The
  frozen AR(1) simulation fell below tolerance at lag 16 and block length 17.
- Default interval calibration to `uncalibrated`. Resolve registered evidence
  only for a matching method, scenario, effective window, expected grid length
  and nominal coverage. Historical domains require explicit scenarios; the two
  adaptive domains below also accept an absent scenario. A significance
  claim requires an estimable interval and applicable evidence for
  `calibrated_pass`, plus the research and multiple-testing gates. The frozen
  coverage evidence requires a complete grid of ICs for HAC and a complete
  grid of factor-return pairs with 399 requested and valid replicates for
  moving-block Bootstrap. Report finite descriptive statistics independently.
  Treat legacy daily HAC t and p values as uncalibrated diagnostics.
- Register every factor/horizon tried in one selection in `TrialLedger` before
  inspecting outcomes. Record the statistic, sample count, raw p value and
  available interval for each attempt. Keep missing p values in the ledger.
  Report a selected test only after every registered p value is available and
  adjusted. Use Holm for family-wise error control under arbitrary dependence,
  or BH for false discovery rate control under independence or suitable
  positive dependence. Raw P values require calibration applicable to the
  method, design and selection threshold. The opt-in time-series v3 P value
  stays diagnostic in its existing single-asset domain. The recalibration
  confirmation failed the hard upper bound for the Gaussian independent
  null at T=512, h=20 and α=0.0025, outside the registered fallback.
  Report the complete family and the adjustment results.
- Require the applicable exposure protocol before opening real OOS data. Record
  data provenance and distinguish synthetic engineering acceptance from real
  OOS evidence.
- For the extended cross-sectional HAC study, freeze exact N, T, horizon
  and alpha levels before simulation. Require each null cell's one-sided
  99% exact binomial upper bound to be at most 1.5α. Apply Holm at 1% to
  the two-sided nominal-size tests over the full preregistered null family.
  Require the pooled null rejection rate for each (N, T, α) to be at most
  1.1α and each signed control's power to reach 80%. Apply only the
  preregistered narrowing rule and retain the original Holm results.
  The resulting evidence covers complete constant-width Spearman grids at
  T=1024, N in {256, 1024}, h in {1, 20}, and α in {0.01, 0.05}, in the three
  registered Gaussian null scenarios. For these new domains, the audit retains
  the published interval and its raw analytic P value. For selection, compute
  the preregistered 95% interval's P value and round it up to the smallest
  supported threshold, or use 1 if it exceeds 0.05. A 95% or 99% interval may
  be paired with either supported family alpha. Earlier registrations retain
  their gates.
  See `cs_hac_adaptive_v1_size.json` for retained extended cross-sectional HAC
  size evidence (`T=1024`, `N in {256, 1024}`; the historical private
  `cs_hac_calibration.py` script and preregistration are not in the public
  distribution), `cs_hac_adaptive_v1_coverage.json` for S5 adaptive HAC
  coverage, and `ts_bootstrap_v2_coverage.json` for S3 adaptive Bootstrap v2
  coverage. To reproduce the general Section 6.1 fixed-window (`T=512`,
  `N=32`, Bartlett HAC and moving-block bootstrap) coverage study locally,
  run `python3 -m tools.benchmarks.eval_engine_coverage_calibration --output work/coverage_calibration.json`
  (`reports/` is a local runtime output directory only, not committed to the public repository), alongside the
  package-local calibration manifests
  ([cs_hac_adaptive_v1_coverage.json](../backtest_and_analysis/evaluation/calibration_data/cs_hac_adaptive_v1_coverage.json),
  [ts_bootstrap_v2_coverage.json](../backtest_and_analysis/evaluation/calibration_data/ts_bootstrap_v2_coverage.json),
  [cs_hac_adaptive_v1_size.json](../backtest_and_analysis/evaluation/calibration_data/cs_hac_adaptive_v1_size.json)).

- **Route B:** the default empirical adaptive scenario
  (`calibration_scenario=None` in the interval; `generalized_empirical` in the
  observation) is supported by independently preregistered synthetic studies,
  not by opening real OOS data. Only the following retained domains are certified:

  | Method / domain | Required design | Excluded examples |
  | --- | --- | --- |
  | `cs_hac_adaptive_v1:generalized_empirical` | Spearman, T ≥ 4096, n_valid ≥ 3648, N_min ≥ 32 (variable width permitted), missing ≤ 10%, discrete h ∈ {1, 5}, h/n_valid ≤ 0.0013706140350877192, effective_df ≥ 98.6773, 95% interval (`α=0.05`); P-value addendum (`α=0.01`) also requires effective_df ≥ 94.2712 on the same grid/width/horizon domain | T ≤ 4095 (falls back to `mid_sample` only if `2048 ≤ T ≤ 4095` and its bounds hold), N_min ≤ 31, h ∈ {2, 3, 4} or h ≥ 6 (including 20/21), missing > 10%, 99% interval (`α=0.01`), selection `< 0.01` (`α=0.005`), lower df or excessive horizon ratio |
  | `cs_hac_adaptive_v1:generalized_empirical:mid_sample` | Spearman, 2048 ≤ T ≤ 4095, n_valid ≥ 1824, N_min ≥ 32 (variable width permitted), missing ≤ 10%, discrete h ∈ {1, 5}, h/n_valid ≤ 0.0027412280701754384, effective_df ≥ 56.0868, 95% interval (`α=0.05`); `TrialLedger` selection supports `(0.05,)` only (`α=0.01` failed 2/23 `overlap_null` `h=5` cells at T=2048) | T ≤ 2047, T ≥ 4096 (handled strictly by `generalized_empirical`, never penetrates to `mid_sample`), N_min ≤ 31, h ∈ {2, 3, 4} or h ≥ 6, missing > 10%, `α=0.01` interval or `TrialLedger` `α=0.01` selection, lower df or excessive horizon ratio; real-data `AR(0.99)` `h=1` excess FPR remains unaddressed |
  | `ts_boot_adaptive_v2:generalized_empirical` | Single-asset Spearman, T ≥ 256, n_valid ≥ 256, missing ≤ 20%, integer h=1–60, h/n_valid ≤ 0.049019607843137254, effective_blocks ≥ 5.3333, α=0.05, verified holding intervals, ≥999 requested and ≥900 configured minimum valid replicates; actual valid replicates ≥ configured minimum and ≥90%, exactly 4 minimum pairs per replicate | T ≤ 255, n_valid ≤ 255, h ≥ 61, missing > 20%, insufficient blocks, excessive horizon ratio, unverified intervals or insufficient replicates |

  Grid and valid counts are distinct; general missing patterns including
  `other` are permitted, not compressed away. HAC certification is supported
  by Phase 1C's direct zero-effect and signed-control evidence strictly at
  discrete horizons h ∈ {1, 5}; h ∈ {20, 21} were tested on the Phase 1C grid
  and not retained, while intermediate horizons h ∈ {2, 3, 4} and other h ≥ 6
  were not directly tested on the Phase 1C null/power grid. All horizons outside
  {1, 5} remain uncalibrated (fail-closed).
  Phase 1C separates 10,000 size repetitions and 500 coverage repetitions
  and retains the original full-family Holm results. Regime-switching/GARCH
  pressure is not certified for HAC; explicitly naming an unregistered scenario
  fails closed. The numerical predicate does not diagnose these processes from
  empirical data; passing it is not a guarantee for arbitrary dependence.
  Bootstrap v2 Phase 1B retained evidence includes these pressure features,
  but covers intervals only and does not certify `ts_boot_adaptive_v3_p`.
  Outside a registered domain there is no significance eligibility, even
  when the raw P value is small. A null effect need not be significant inside
  a certified domain. The HAC selection gate supports family α ∈ `{0.01, 0.05}`
  for observations satisfying both the Phase 1C `α=0.05` interval domain and the
  separate preregistered `α=0.01` P-value addendum (`TrialLedger` conservatively
  discretizes its selection P value to `(0.01, 0.05)` when both predicates pass,
  and falls back conservatively to `(0.05,)` otherwise, retaining the raw
  analytic P value for audit only; selecting candidates at `< 0.01` tail
  thresholds still requires a separate preregistered smaller `alpha` study).

  Frozen evidence (source report and canonical manifest SHA-256; file-byte
  hashes are independently bound in the registry and integrity tests):

  | Manifest | Preregistration commit | Source report SHA-256 | Manifest SHA-256 |
  | --- | --- | --- | --- |
  | [Phase 1B Bootstrap](../backtest_and_analysis/evaluation/calibration_data/ts_bootstrap_v2_generalized.json) | `779c2621026428cef8d050e24d844f9ccd8f2032` | `96694286babfe2f194eaecea5f53ea8ad78c2441034eee95e2a52f0367c53267` | `75676bc740c02bd62ebfd04f91ff85eb554c0dfa46f9ce5d632f7399b2a3ddea` |
  | [Phase 1C HAC](../backtest_and_analysis/evaluation/calibration_data/cs_hac_adaptive_v1_large_sample.json) | `ba1fbe8292a2913d4d8b95cb417e55e86db0b8e3` | `02bd88f9c43ef5324ef00e167d12cb45a20d17b575cbb1350b7a4db808d66a36` | `ba98a7e64f03002e5669489350816c2011705f4ffa6234b7012950089af91e3c` |
  | [Phase 1C HAC α=0.01 addendum](../backtest_and_analysis/evaluation/calibration_data/cs_hac_adaptive_v1_large_sample_alpha001.json) | `4af2866bbd23e9deb1660122e7a97c2351d51d85` | `a73d906c40540cd2466cf0ac65ec1d0298ee9ce312bae3b57fcb8a1ba442c543` | `963dedf3273b54b5780ed322e575bda760d615d9735afca78e0e42264d6ec9ec` |
  | [Mid-Sample HAC (2048 ≤ T ≤ 4095, α=0.05; `file_sha256=de98d277be53c8d114d7fd020d13bbfe63557fc0724391d8d60df4199c60fac4`)](../backtest_and_analysis/evaluation/calibration_data/cs_hac_adaptive_v1_mid_sample.json) | `4f9f73c3b4270b3b625cf0bc65adf435c84a9be4` | `07c3802980f7c9ed108ea5d68dc5bee8e39604eaa9744585281fe5a68cbce414` | `7d60e6792173e76eaad5ff55c39e76b7473b0c53a71b7eb580504f45c413a0bc` |

  All three historical coverage/size manifests and their explicit registrations
  remain unchanged. On replay, artifacts pinned to trusted pre-empirical
  source identities retain their historical usability; no retrospective
  upgrade of a prior significance claim is permitted.

See [Unified Evaluation Engine](EVALUATION_ENGINE.en.md) for formulas, calibration
results and fixture links.

## Supplementary Magnitude Gates (`backtest_and_analysis/evaluation/gates/`)

- The IS mean IC floor (`is_mean_ic`) and governance/refresh-window mean IC floor (`window_mean_ic`) are **effect-size floors** only; they are **not** statistical significance tests (`is_significance_test=False`). Both checks share the same underlying estimator (`backtest_and_analysis.evaluation.cross_section._ic_summary`) and are registered under `("supplementary_magnitude", "supplementary_magnitude.v1")` in `CHECK_REGISTRY` and `SUPPORTED_PROTOCOLS`.
- They operate exclusively on daily IC evidence already emitted by the evaluation engine (excluding non-finite observations from the mean denominator and reporting `n_valid`, `n_total`, `n_missing`, and `min_valid_cross_sections` explicitly; `n_total` reflects rows present in the supplied evidence because upstream writers such as DuckDB may omit missing-IC dates), using a directional sign `direction ∈ {+1, -1}` (`signed_mean_ic > min_is_mean_ic` or `signed_mean_ic > min_window_mean_ic`).
- For `is_mean_ic`, `direction` defaults to `+1` when omitted; unlike legacy auto sign-flipping, inverse factors must explicitly pass `direction=-1`.
- For `window_mean_ic` (intended for post-IS governance refresh windows, with no `IS` naming in check name, threshold key, reason codes, or `statistics`), callers **must** explicitly supply frozen `direction ∈ {+1, -1}` in the `gate_request.v1` payload; omitting `direction` or using implicit sign inversion fails closed (`GateValidationError`).
- Sample-sufficiency precondition (`thresholds.min_valid_cross_sections`): every `gate_request.v1` must explicitly provide `thresholds.min_valid_cross_sections` as a positive integer (`>= 1`; `bool`, `float`, `str`, `<= 0`, `None`, or missing fail closed with `GateValidationError`). When `n_valid == 0`, the verdict returns `evidence_blocked` (`no_valid_cross_sections`); when `0 < n_valid < min_valid_cross_sections`, the verdict returns `evidence_blocked` (`insufficient_valid_cross_sections`, CLI `EXIT_PRECONDITION=2`) and echoes `n_valid` and `min_valid_cross_sections` in `details`, `statistics`, and `thresholds_applied`; when `n_valid == min_valid_cross_sections`, evaluation proceeds to the mean IC floor check. No numeric default for `min_valid_cross_sections` is built into the execution repository.
- The gate applies neither `h - 1` tail purging nor `min_stocks` filtering internally; callers must pass an already-purged `window.end` boundary and account for the four documented parity differences against Harness `mean IC` (floating-point ULP rounding, `n_valid`/`n_total`/`n_missing` reporting, explicit `direction`, and upstream purge/stock-count filtering).
- For `bar_evaluation_summary` (`bar_evaluation.v2`), `is_mean_ic` and `window_mean_ic` weight each matching `signal_timestamp` cross-section equally and filter `window` `[start, end]` by the timestamp's own calendar date (requiring an explicit `frequency` when multiple frequencies appear in-window).
- Neither `is_mean_ic` nor `window_mean_ic` alters any registered calibration domain; when run without `ic_significance`, gate verdicts report `calibration_status="not_applicable"` and `is_significance_test=False`.
- Thresholds (`thresholds.min_is_mean_ic`, `thresholds.min_window_mean_ic`, and `thresholds.min_valid_cross_sections`) have **no built-in default** and must be supplied explicitly by the caller in `gate_request.v1` (missing or invalid thresholds fail closed).
- **Calibrated adaptive HAC significance check (`ic_significance`, / E6)**:
  - Registered alongside `is_mean_ic` and `window_mean_ic` in `CHECK_REGISTRY` and `SUPPORTED_PROTOCOLS[("supplementary_magnitude", "supplementary_magnitude.v1")]`; may run standalone or combined with `is_mean_ic`.
  - Resolves integer `horizon` from `window.period` / `input_ref` and per-day cross-section widths (`bar_evaluation.v2` `valid_count` / `valid_instruments`; widths outside representable `np.intp` bounds set `width_issue` for `ic_significance` without affecting `is_mean_ic` / `window_mean_ic`), calling `bartlett_hac(..., lag="auto")`, `evaluate_interval_usability(...)`, and `hac_p_value(...)` without modifying any registered domain or `calibration_data/` manifest. Missing widths or invalid/missing horizons fail closed to `uncalibrated` with explicit `calibration_mismatch_reasons`.
  - **Authoritative daily calendar grid contract (`I2`)**:
    - **Only `bar_evaluation_summary` (`bar_evaluation.v2`)** can certify `ic_significance` as `calibrated_pass`: it must satisfy daily frequency (`Frequency.parse(freq).kind == "session"`, i.e., `"1d"` or `"daily"`), unique mapping per trading session, valid per-day cross-section widths (`valid_count` / `valid_instruments`), and a hash-verified `calendar_identity` so `matching_calendars` reconstructs the full expected `SessionCalendar` grid and pads any omitted all-missing sessions as `NaN` (`width=0`). Non-daily or unparseable frequencies, duplicate same-day observations, or unverifiable/missing `calendar_identity` fail closed to `status="uncalibrated"` (while `is_mean_ic` and `window_mean_ic` retain observed-row semantics unchanged).
    - **Tabular inputs (`daily_ic_csv`, `daily_ic_json`, `duckdb_factor_analysis`) always fail closed to `status="uncalibrated"` on `ic_significance`** (`calendar_grid_unverifiable: <kind> lacks verifiable calendar_identity for ic_significance`), because these tabular tables carry no hash-verified exchange calendar metadata; `is_mean_ic` and `window_mean_ic` keep their existing observed-row behavior across all four input kinds.
  - **Two-sided inference**: `ic_significance` always reports a two-sided interval `[lower, upper]` and two-sided raw p-value (`p_value_method="two_sided_student_t_hac"`, `sidedness="two_sided"`), reflecting data-driven direction selection.
  - **Passing & status semantics**: Passes only when `n_valid >= min_valid_cross_sections`, `interval.reason is None`, `calibration_status == "calibrated_pass"` (`significance_interpretation_usable == True`), and `raw_p_value < alpha` (two-sided interval excludes `0`; `thresholds.alpha` defaults to `0.05`). Once `n_valid >= min_valid_cross_sections`, `direction="auto_from_is_mean_ic"` with exact zero mean IC resolves to `status="rejected"` (`zero_mean_ic_direction_undefined`) while retaining true `calibration_status` and `calibration_mismatch_reasons`. Uncalibrated designs return machine-readable `status="uncalibrated"` (`GateCheckResult.status`, `GateVerdict.status`, CLI `EXIT_QUALITY_GATE=4`), distinct from `rejected` and `evidence_blocked` (`EXIT_PRECONDITION=2`). When `evidence_blocked` occurs after verifying a `bar_evaluation.v2` calendar grid (`n_valid < min_valid_cross_sections`), `grid_size` and `n_missing` retain the verified calendar grid length.
  - **Verdict & TrialLedger payload**: `checks["ic_significance"].details` and `verdict.statistics` emit `calibration_status`, `calibration_mismatch_reasons`, `raw_p_value`, `p_value_method`, `sidedness`, `interval`, `n_valid`, `grid_size`, `horizon`, `adaptive_observation`, `calibration_evidence`, and `interval_usability` (retaining all fields with `null` unavailable statistics and `"uncalibrated"` status even on `evidence_blocked` or unverified inputs) for direct consumption by Harness ledger persistence and `TrialLedger` adjustment (E7).
- **IS-mean-IC direction resolution (`D3`)**:
  - `gate_request.v1` supports `direction ∈ {1, -1, "auto_from_is_mean_ic"}`. When `direction == "auto_from_is_mean_ic"`, `raw_mean_ic > 0` resolves to `1`, `raw_mean_ic < 0` resolves to `-1`, and `raw_mean_ic == 0` fails with `status="rejected"` (`zero_mean_ic_direction_undefined`). Both `conventions`, `checks[*].details`, and `verdict.statistics` report `resolved_direction` (`1 | -1 | None`) and `direction_source` (`"explicit"` vs `"is_mean_ic_sign"`).
  - Governance refresh check `window_mean_ic` **forbids** `"auto_from_is_mean_ic"` and requires explicit `direction ∈ {1, -1}` (fails closed with `GateValidationError`).
- **Persisted TrialLedger Family & CLI Adjustment (`trial_family.v1` / `trial-ledger-adjust`, / E7)**:
  - Stateless wrapper `python3 -m tools.agent_harness.cli trial-ledger-adjust --family <path> [--method {holm,bh}] [--alpha <float>] [--output-root <dir>] [--run-id <id>] [--json-out <path>] [--dry-run]` reads a `trial_family.v1` JSON file and executes `backtest_and_analysis.evaluation.calibration.TrialLedger` directly without reimplementing Holm/BH or altering any registered calibration domain.
  - **`trial_family.v1` top-level fields**: `schema_version` (`"trial_family.v1"`), `family_id` (non-empty string), `pool_id` (optional string or `null`), `method` (`"holm"` | `"bh"`, default `"holm"`, CLI `--method` may override after validating both), `alpha` (finite float in `(0, 1)`, default `0.05`, CLI `--alpha` may override after validating both), `members` (non-empty array with unique `(factor_id, horizon)` keys).
  - **Member fields** (aligned with `Trial` and `gate-evaluate` `verdict.statistics`): `factor_id` (non-empty string), `horizon` (positive int), `status` (`"completed"` | `"pending"` | `"failed"` | `"terminal_uninferable"`, default `"completed"`), `statistic` (or `raw_mean_ic`), `n_effective` (or `n_valid`), `raw_p_value` (or `p_value`, in `[0, 1]` or `null`), `p_value_method` (e.g. `"two_sided_student_t_hac"` or `null`), `interval` (`[lower, upper]` or `null`), `calibration_status` (`"calibrated_pass"` | `"calibrated_fail"` | `"uncalibrated"` | `null`), `reason` (optional string or `null`), and `interval_usability` (matching `interval_usability_payload`, requiring exact keys and types for `reason`, `calibration_status`, `descriptive_stats_usable`, `significance_interpretation_usable`, plus optional `calibration_evidence`, `adaptive_observation`, `verified_horizon`, `calibration_mismatch_reasons`).
  - **Anti-spoofing & incomplete-family gating**: Reconstructed `IntervalUsability`, `CalibrationEvidence`, and `AdaptiveCalibrationObservation` objects are verified natively by `Trial.inference_eligible(...)` and `TrialLedger.select_best(...)`; invalid/malformed `interval_usability` payloads or ineligible/spoofed members downgrade to uncalibrated and remain in `attempt_count` with `p = 1.0` (`inference_eligible=False`, `significant=False`). Terminal uninferable attempts (explicit `status="terminal_uninferable"` with finite `statistic`, `n_effective >= 1`, non-empty `reason`, and non-`calibrated_pass` calibration/usability status) remain in the denominator via conservative `p = 1.0` ledger placeholders while keeping `raw_p_value=null` and `audit_adjusted_p_value=null`. Any `pending` member, any `status="failed"` member (even when carrying partial `statistic`, `n_effective >= 1`, or `reason`), any `completed` member with `raw_p_value=null`, or any `terminal_uninferable` member lacking `statistic`, `n_effective >= 1`, `reason`, or non-`calibrated_pass` status blocks selection (`selection_ready=False`, `best=None`, `significant=False` for all members, exit code `EXIT_PRECONDITION=2`). Outputs emit `execution_result.v1` JSON plus a SHA-256-hashed `trial_ledger_adjustment.v1` artifact containing `audit_adjusted_p_value`, `inference_adjusted_p_value`, `inference_eligible`, `participated_as_p_one`, `terminal_uninferable`, `significant`, `p_value_for_adjustment`, `p_value_truncated_to_certified_alpha`, `certified_p_value_alphas`, and `significance_reason`.

### Layered Factor Gate Protocol (`gate_request.v2` / `gate_verdict.v2`)

The causal gate starts with `causal_gate_window_years` (default `2.0`, any finite positive number, or `"full"`). Warmup precedes the comparison window. Insufficient evidence triggers expansion up to full history, then rejection if still insufficient. Detected violations fail immediately. Cache reuse requires the same requested window and verification dates.

- **Three-layer architecture**:
  - *Hard non-configurable*: causal gates (`causal_gate.py`) and Harness content-integrity / path-custody / mid-flight tamper checks cannot be disabled or bypassed by profile config.
  - *Mandatory non-configurable accounting & OOS verification boundary*: `TrialLedger` multiplicity registration (`trial-ledger-adjust`) and OOS exposure declaration (`allow_oos=True` + non-empty `oos_exposure_ref`, plus optional `oos_exposure_sha256` digest binding the upstream ledger credential, whenever any check targets `segment="oos"` / `metric="oos_retention"` or `window`/`full` crosses split OOS boundaries) remain mandatory. Because this execution repository is stateless with respect to external governance ledgers, the wrapper enforces the declaration fail-closed and persists immutable `allow_oos`, `oos_accessed`, `oos_exposure_ref`, and `oos_exposure_sha256` audit fields into `GateVerdictV2` (`gate_verdict`), `evidence.json`, and `execution_result.metrics`, while upstream `task_manager` verifies that the referenced exposure entry actually exists in the governance ledger.
  - *Always computed, never standalone-blocking*: top-level `calibration_status` is always emitted (`calibrated_pass` / `calibrated_fail` / `uncalibrated` / `not_applicable`) without overriding the verdict on its own; `ic_significance` blocks only when configured with `mode="block"`.
  - *Configurable whitelist metrics*: `profiles.py` (`ALLOWED_V2_METRICS`) admits IC/sample metrics (`mean_ic`, `is_mean_ic`, `window_mean_ic`, `ic_significance`, `valid_cross_sections`, `icir`, `positive_ic_ratio`), quantile/coverage/retention (`long_short_spread`, `quantile_monotonicity`, `coverage`, `oos_retention`), turnover/autocorrelation (`quantile_turnover`, `rank_autocorrelation`), portfolio diagnostics (`sharpe`, `drawdown`, `turnover`, `margin_bps`, `worst_year_sharpe`, `positive_year_ratio`, `long_count_median`, `long_count_min`, `short_count_median`, `short_count_min`), and pool correlation (`max_pool_correlation`). `returns` and `fitness` are intentionally excluded (`GateValidationError`). Single-column daily IC inputs (`daily_ic_csv`, `daily_ic_json`) may bind at most one unique horizon across non-correlation checks.
- **Named profile mechanism**:
  - Callers select a reviewed repository profile in `config/gate_profiles/` (user-configured profile directory, not bundled in the public repository) solely by `profile` name (no path traversal). Inline `thresholds` / `threshold_overrides` / `overrides` / `checks` in `gate_request.v2` and unknown fields in `inputs` source references fail closed (`GateValidationError`).
  - `load_gate_profile` binds `profile_sha256` from a single byte read, rejects non-finite JSON constants, rejects any `threshold: null` unconfigured template at execution time, and requires non-empty `provenance` (`source_type` + `ref`, optional `sha256`) for every configured threshold.
- **`indeterminate` status, `EXIT_INDETERMINATE = 5`, `auto_from_is_mean_ic` semantics, and `v1` parity**:
  - Under `gate_request.v2`, `mode="advisory"` failures/missing metrics are recorded in `checks` and `advisory_findings` without changing the verdict. Under `mode="block"`, missing/non-finite metrics, unverified splits, missing/incomplete quantile buckets (`quantile_monotonicity` requires full contiguous `1..K` finite buckets matching `requested_quantiles`/`n_quantiles`), or `ic_significance == "uncalibrated"` (including `bar_evaluation_*` with zero valid cross-sections) resolve to `status="indeterminate"` (precedence: `evidence_blocked > rejected > indeterminate > passed`) and CLI exit code `EXIT_INDETERMINATE = 5`.
  - Under `direction="auto_from_is_mean_ic"` in `gate_request.v2`: an observed finite in-sample mean IC equal to `0.0` retains `status="rejected"` (`zero_mean_ic_direction_undefined`, `EXIT_QUALITY_GATE = 4`, matching `v1`), whereas completely missing in-sample valid IC observations resolve direction-dependent checks to `status="indeterminate"` (`no_valid_cross_sections`, `EXIT_INDETERMINATE = 5`) on `bar_evaluation_*` (and `evidence_blocked` on `daily_ic_*` / `duckdb_factor_analysis`).
  - Downstream check (`task_manager`): `task_manager`'s `gateway/validator.py` strictly validates `gate_verdict.v1` and `{"passed", "rejected", "redundant", "watch", "evidence_blocked", "uncalibrated"}`, while `services/factor_gate.py` and `services/factor_refresh.py` send `gate_request.v1`. Therefore `gate_request.v1` preserves identical output fields and exit codes (`0`/`2`/`3`/`4`).
- **portfolio metrics conventions & persistence gaps**:
  - All 8 portfolio metric families require `horizon == 1` (`GateValidationError` otherwise), verify that recorded `evaluation_direction` (`summary.config` / DuckDB run config; unrecorded defaults to `+1`) agrees with `resolved_direction` (else `indeterminate` `portfolio_direction_mismatch`), and emit `conventions: {"horizon_1_only": true, "gross_return": true, "assumes_shorting": true, "evaluation_direction": ...}` ("仅持有期 1、毛值、假设可做空").
  - Persistence gaps: `rank_autocorrelation` is not persisted in `bar_evaluation` / `summary.json`, and `quantile_turnover` is not persisted by default; when absent, `block` checks return `indeterminate` (never `passed`), and `advisory` checks log `indeterminate` in `advisory_findings`.
- **`max_pool_correlation` (`correlation.py`)**:
  - Reuses the streaming engine in [daily_spearman.py](../backtest_and_analysis/evaluation/daily_spearman.py) (`DailyCrossSectionalSpearmanAccumulator`, equal-weight mean of daily cross-sectional Spearman across valid dates with `>= min_common_entities` and `>= min_valid_periods`), operators `<` / `<=`, read-only DuckDB (`connect_read_only_with_retry`, `.wal` fail-closed, single SHA-256) or JSON/CSV panels truncated in `[window.start, window.end]`.
  - Both `checks[*].details` and top-level `statistics` emit `reference_pool_identity` (`pool_id`, sorted `reference_factors`, `reference_set_sha256`, `source_kind`, `source_sha256`, `window`, `correlation_mode="daily_cross_sectional_spearman"`, `min_common_entities`, `min_valid_periods`); `checks[*].details` also records `observed_max_abs_corr`, `unestimable_factors`, and `per_factor_summary`. If any estimable reference factor already violates the upper threshold, the check fails closed as `rejected`; otherwise any non-empty `unestimable_factors`, empty pool, or insufficient valid periods yields `indeterminate` (`reference_factor_unestimable` when any declared reference factor has `abs_corr=None`, never `passed`).
- **Named profile recommendation table** (all thresholds stay `null` in repo templates until approved by human owner alongside `noise_benchmark.py` (private calibration helper) percentiles):

  | Profile | Segment | Block checks | Advisory checks | Threshold status |
  | --- | --- | --- | --- | --- |
  | `exploration` | `is` | `is_mean_ic` (`>`), `valid_cross_sections` (`>=`) | `ic_significance` (`alpha`), `icir` (`>=`), `sharpe` (`>=`, h=1) | `null` (pending) |
  | `synthesis_candidate` | `is` | `is_mean_ic`, `valid_cross_sections`, `ic_significance`, `icir`, `coverage`, `max_pool_correlation` (`<=`) | `positive_ic_ratio`, `long_short_spread`, `quantile_monotonicity`, `quantile_turnover`, `sharpe`, `drawdown`, `turnover` (`between`), `margin_bps`, `worst_year_sharpe`, `positive_year_ratio`, `long_count_median`, `short_count_median` | `null` (pending) |
  | `promotion_candidate` | `train` / `oos` | `is_mean_ic`, `valid_cross_sections`, `ic_significance`, `icir`, `positive_ic_ratio`, `long_short_spread`, `quantile_monotonicity`, `coverage`, `oos_retention` (`oos`, requires `allow_oos`), `sharpe`, `drawdown`, `turnover`, `margin_bps`, `long_count_min`, `short_count_min`, `max_pool_correlation` (`<=`) | `quantile_turnover`, `rank_autocorrelation`, `worst_year_sharpe`, `positive_year_ratio` | `null` (pending) |

### VectorBT Backtest Ratio Status

VectorBT backtest summaries keep Sharpe, Calmar and Sortino as numeric fields or
JSON `null`, with the corresponding entries in `metric_status`. An entry
carries `status`, `reason`, the number of finite returns (`n_obs`), and
`basis.freq` and `basis.year_freq` as passed to the existing VectorBT
annualization convention. Sharpe and Sortino require two observations.
A finite zero with `status: valid` is a measurement.
The `undefined` and `insufficient_sample` statuses allow backtest completion
and exclude the ratio from rankings, percentile distributions and numeric
gates. A calculation `error` fails the backtest.

Readers may use finite nonzero ratios from old records. A bare zero with no
status is read as `legacy_unknown` and excluded from comparison. The original
records stay intact. StrategyBundle v1 writes status entries for unavailable
ratios in its optional `performance_summary.metric_status`. A null Sharpe
requires a matching entry. The manifest and bound execution snapshot remain
byte-identical only when all three ratios are valid. In mixed results, both
artifacts record the unavailable ratios and their status. A bare zero stays
ambiguous until a structured result for the same trial supplies its status.

## Dynamic Annualization (`252` vs `365`)

Annualized Sharpe, annualized return, and annualization metadata across VectorBT, `execution_record.v2`, portfolio post-processing, and the dashboard derive from a single calendar source of truth:

- **`utils.session_calendar.calendar_annual_sessions(cal)`**: Inspects the calendar's active weekdays in `ETH`:
  - **7-day calendars** (`UTC_24X7`, `BINANCE_UTC`, 24/7 crypto) → **`365.0`** sessions/year;
  - **`<= 5`-day calendars** (`XSHG`, `XNYS`, `CMEGlobex_Equity`, CN futures) → **`252.0`** sessions/year;
  - **6-day calendars** → proportional `365.0 * 6 / 7`.
- **Resolution precedence (`backtest_and_analysis/execution_record/metrics.py`)**: `_resolve_annual_trading_days(annual_trading_days, session_calendar=...)` applies explicit positive finite `annual_trading_days` > `calendar_annual_sessions(session_calendar)` > `252.0` default (`ANNUAL_TRADING_DAYS`). `execution_record.v2` persists optional `periods_per_year` and `calendar_id` in `record.json` so downstream readers and the dashboard preserve the exact calendar basis.
- **VectorBT alignment (`factor_synthesis/vectorbt_adapter/slot_provider.py`)**: `SlotDataProvider.annualization_spec()` derives `(vbt_freq, year_freq, bars_per_year)` from `calendar_annual_sessions(cal)` and `bars_per_session` (`"365D"` / `"252D"` for daily, `"52W"` for weekly, and exact `pd.Timedelta` for intraday frequencies).

## Portfolio Post-Processing (`portfolio_analysis` & Multi-Capital Batch)

Pure-function portfolio diagnostics on `execution_record.v2` live in `backtest_and_analysis/execution_record/portfolio_analysis.py`, paired with the independent multi-capital orchestrator in `tools/agent_harness/handlers/backtest_batch.py`:

- **Event-level `drop-Top-k` (`analyze_drop_top_k`)**:
  - **Event key priority**: `fills.spread_group_id` > explicit `fill_event_map` > automatic close-out round-trip (`rt:<instrument>:<seq>`, splitting position reversals into separate close and open legs). Cashflows attribute via `cashflow_event_map`, or else proportionally to active event exposure at `cashflow.timestamp_utc`.
  - **Prefix invariance (`I1`)**: The record is truncated strictly at `<= window_end` before ranking events (retaining fills prior to `window_start` only for cost-basis tracking).
  - **`mode="attribution"` (post-hoc accounting attribution)**: Subtracts the Top-$k$ events' realized trading PnL, fees, and cashflows from daily PnL and adjusts `fills` / `daily_positions` without re-running the simulator. Because it does not re-simulate path-dependent capital/margin effects or multi-day mark-to-market shifts, it is explicitly labeled as attribution rather than a counterfactual.
  - **`mode="counterfactual_rerun"` (true counterfactual)**: Requires an independently re-simulated `counterfactual_record` and stable event IDs (`fills.spread_group_id` or `fill_event_map`; automatic round-trip events fail closed in counterfactual mode). Verifies fail-closed that none of the dropped events appear in `counterfactual_record` before computing `adjusted_metrics`.
  - **Shared-position liquidation boundary**: When an ungrouped `liq-*` fill or liquidation/`insurance_fund` cashflow closes a shared position held concurrently by multiple named event groups on the same instrument, `analyze_drop_top_k` fails closed (`ValueError`) instead of fabricating an approximate per-group split.
- **Isolated liquidation insurance-fund cap (`crypto_perp_native` & `_checks_ledger`)**:
  - In isolated margin mode, `crypto_perp_native` records `metadata.liquidation_accounting="isolated_insurance_cap_v1"` and caps each leg's total liquidation debit (`realized_pnl - fee - liquidation_fee`) at its `iso_margin` by crediting an explicit positive `insurance_fund` cashflow whenever `shortfall > 1e-12` (`ISOLATED_INSURANCE_SHORTFALL_EPS`, decoupled from caller `equity_atol` which continues to govern amount reconciliation), while preserving true execution prices/fees and leaving healthy legs and free margin intact (`_bankrupted` triggers only when `wallet <= 1e-12` with zero remaining open legs on that venue). Legacy records with `liquidation_accounting=None` remain backward-compatible on import.
- **Event-driven `--strategy-ref` I5 policy (`crypto_perp_native`)**:
  - Because event-driven strategies submit discrete orders via `PerpContext.submit_order` rather than tracking declarative `target_weight` snapshots, `import_execution_record` reports target-weight reconciliation explicitly as `status="not_applicable"` with `max_abs_deviation=None` (never `0.0`), and configuring `backtest.gate.max_abs_weight_deviation` fails closed at preflight (`EXIT_PRECONDITION = 2`).
  - All five structural/ledger conservation checks (schema, provenance, causal fill/L2 VWAP + regular-order slippage bounds, position continuity, cash conservation) and CB-5 liquidation verification remain strictly enforced.
- **Frozen-axis Delta Sharpe (`compute_delta_sharpe`)**:
  - Computes `ΔSR = SR(blended) - SR(benchmark)` after aligning both `candidate` and `benchmark` (`ExecutionRecord` or `pd.Series`) onto one **frozen declarative `SessionCalendar` axis** (such as `UTC_24X7` for 24/7 UTC strategies or an exchange calendar for equities/futures), using `calendar_annual_sessions(session_calendar)` uniformly across candidate, benchmark, and blended Sharpe.
  - Validates `calendar_id` agreement and `equity.timestamp_utc` ownership on the frozen calendar (including final-day UTC `1d` close anchors).
  - Supports `rebalance ∈ {"daily", "buy_and_hold"}` and `missing_policy ∈ {"propagate_nan", "raise", "pairwise"}`. Missing observations fail closed to `status="missing_observations"` under `propagate_nan` or `buy_and_hold` (distinct from `"ok"`, `"ok_pairwise_excluded_missing"`, and `"insufficient_variance"`).
- **Independent multi-capital batch runner (`tools.agent_harness.handlers.backtest_batch.run_capital_batch`)**:
  - Runs **one independent backtest per capital tier** (default `DEFAULT_CAPITAL_TIERS = (1000.0, 2000.0, 10000.0, 20000.0)`) and returns a structured `CapitalBatchResult` comparison table (`sharpe`, `returns`, `drawdown`, `turnover`, `fill_count`, `min_notional_rejected_count`, `annual_trading_days`).
  - Never linearly scales equity curves across capitals, preserving nonlinear `qty_step` quantization, `min_qty` / `min_notional` rejections, and L2 orderbook depth impact at each capital tier. Because `run_capital_batch` overrides `initial_capital` per tier, explicit multi-venue `venue_capitals` configs (whose sum must equal `initial_capital`) should be executed via standalone `backtest` invocations rather than `run_capital_batch`.

## Exit Code Semantics
- `0`
  Success or dry-run success
- `2`
  Precondition failure such as missing database, config, or alignment evidence
- `3`
  Execution failure such as subprocess non-zero or timeout
- `4`
  Quality gate failure
- `5`
  Indeterminate gate outcome (`gate_request.v2` `EXIT_INDETERMINATE` only; `gate_request.v1` keeps `4` for `uncalibrated`)

## Required JSON Fields
Every wrapper emits:
- `ok`
- `command`
- `summary`
- `artifacts`
- `metrics`
- `warnings`
- `exit_code`

Failures also emit:
- `error.code`
- `error.message`
- `error.details`

## Comparing statistics across modules

| Quantity | Module | Convention |
| --- | --- | --- |
| Cross-sectional scale | `evaluation/quantiles.py` | Robust scaling uses the unscaled median absolute deviation (MAD). Standard scaling uses population standard deviation (`ddof=0`). |
| Cross-sectional scale | `factor_ops` and `panel_ops` | Robust scaling uses `1.4826 × MAD`. Standard scaling uses sample standard deviation (`ddof=1`). Thresholds expressed in these units differ from quantile thresholds. |
| Annual return and drawdown | `execution_record/metrics.py` | Simple annual return is mean daily PnL times annual trading days divided by fixed `capital_base`. Drawdown is the gap from the running peak of cumulative PnL (including initial zero) divided by the same capital base. |
| IR with one valid IC | `AlphalensRunner` | The legacy dictionary reports the single IC as IR for compatibility. |
| IR with one valid IC | `EvaluationEngine` | Mean IC remains available. Sample standard deviation and IR are `NaN` with reason `insufficient_valid_cross_sections`. |
