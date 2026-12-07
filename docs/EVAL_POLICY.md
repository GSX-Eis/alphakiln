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

  | Method / domain | Required design (no grid-length upper bound) | Excluded examples |
  | --- | --- | --- |
  | `cs_hac_adaptive_v1:generalized_empirical` | Spearman, T ≥ 4096, n_valid ≥ 3648, N_min ≥ 32 (variable width permitted), missing ≤ 10%, discrete h ∈ {1, 5}, h/n_valid ≤ 0.0013706140350877192, effective_df ≥ 98.6773, 95% interval (`α=0.05`); P-value addendum (`α=0.01`) also requires effective_df ≥ 94.2712 on the same grid/width/horizon domain | T ≤ 4095, N_min ≤ 31, h ∈ {2, 3, 4} or h ≥ 6 (including 20/21), missing > 10%, 99% interval (`α=0.01`), selection `< 0.01` (`α=0.005`), lower df or excessive horizon ratio |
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
  | [Phase 1B HAC (retained for audit, not registered)](../backtest_and_analysis/evaluation/calibration_data/cs_hac_adaptive_v1_generalized.json) | `779c2621026428cef8d050e24d844f9ccd8f2032` | `96694286babfe2f194eaecea5f53ea8ad78c2441034eee95e2a52f0367c53267` | `659179c32f316f4a84e8c0a0bd1cce71b74b90fed166ee661eb19dff3d6d05d2` |

  All three historical coverage/size manifests and their explicit registrations
  remain unchanged. On replay, artifacts pinned to trusted pre-empirical
  source identities retain their historical usability; no retrospective
  upgrade of a prior significance claim is permitted.

See [Unified Evaluation Engine](EVALUATION_ENGINE.en.md) for formulas, calibration
results and fixture links.

## Supplementary Magnitude Gates (`backtest_and_analysis/evaluation/gates/`)

- The IS mean IC floor (`is_mean_ic`) is an **effect-size floor** only; it is **not** a statistical significance test (`is_significance_test=False`).
- It operates exclusively on in-sample daily IC evidence already emitted by the evaluation engine (excluding non-finite observations from the mean denominator and reporting `n_valid`, `n_total`, and `n_missing` explicitly; `n_total` reflects rows present in the supplied evidence because upstream writers such as DuckDB may omit missing-IC dates), using an explicit directional sign `direction ∈ {+1, -1}` (`signed_mean_ic > min_is_mean_ic`).
- `direction` defaults to `+1` when omitted; unlike Harness `factor_admission` auto sign-flipping, inverse factors must explicitly pass `direction=-1`.
- The gate applies neither `h - 1` tail purging nor `min_stocks` filtering internally; callers must pass an already-purged `window.end` boundary and account for the four documented parity differences against Harness `mean IC` (floating-point ULP rounding, `n_valid`/`n_total`/`n_missing` reporting, explicit `direction`, and upstream purge/stock-count filtering).
- For `bar_evaluation_summary` (`bar_evaluation.v2`), `is_mean_ic` weights each matching `signal_timestamp` cross-section equally and filters `window` `[start, end]` by the timestamp's own calendar date (requiring an explicit `frequency` when multiple frequencies appear in-window).
- It does not touch any registered calibration domain and does not alter or replace the semantics of `calibration_status` (`uncalibrated | calibrated_pass | calibrated_fail`); gate verdicts report `calibration_status="not_applicable"`.
- Thresholds such as `thresholds.min_is_mean_ic` have **no built-in default** and must be supplied explicitly by the caller in `gate_request.v1` (missing or invalid thresholds fail closed).

## Exit Code Semantics
- `0`
  Success or dry-run success
- `2`
  Precondition failure such as missing database, config, or alignment evidence
- `3`
  Execution failure such as subprocess non-zero or timeout
- `4`
  Quality gate failure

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
