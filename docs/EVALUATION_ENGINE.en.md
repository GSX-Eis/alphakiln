# Unified Evaluation Engine

English · [简体中文](EVALUATION_ENGINE.md)

Return labels are determined by trading conventions, and the evaluation axis is determined by the research question. Both daily labels and Bar labels can be used for cross-sectional or time-series evaluation. Evaluations are reported separately by factor, frequency, holding period, and sample split, while price and time inputs follow the repository's existing contracts. [Time-Series Research Contract](TIME_SERIES_CONTRACT.en.md) · [Trading Calendar](TRADING_CALENDAR.en.md) · [Evaluation Policy](EVAL_POLICY.md)

## Topic Navigation and Table of Contents

Detailed contracts are split by topic under [`docs/evaluation_engine/`](evaluation_engine/), while this overview retains core formula summaries, navigation tables, and Section 6 calibration anchor summaries:

| Topic Sub-Document | Covered Sections | Core Contract Summary |
| --- | --- | --- |
| [Mathematical Formulas and Statistics](evaluation_engine/formulas_and_statistics.en.md) | [§1](evaluation_engine/formulas_and_statistics.en.md#1-forward-return-labels)–[§5](evaluation_engine/formulas_and_statistics.en.md#5-directional-accuracy), [§7](evaluation_engine/formulas_and_statistics.en.md#7-unestimable-states)–[§8](evaluation_engine/formulas_and_statistics.en.md#8-compatibility-behavior-and-intentional-differences) | Forward return labels, pairwise valid samples and ranks, cross-sectional evaluation & HAC, single-asset time-series evaluation & block bootstrap, directional accuracy, unestimable states, compatibility differences |
| [Interval Calibration, Fixtures, and Performance Baselines](evaluation_engine/calibration_and_benchmarks.en.md) | [§6](evaluation_engine/calibration_and_benchmarks.en.md#6-overlapping-return-counterexamples-and-interval-calibration), [§9](evaluation_engine/calibration_and_benchmarks.en.md#9-fixture-index), [§10](evaluation_engine/calibration_and_benchmarks.en.md#10-performance-baselines), [§16](evaluation_engine/calibration_and_benchmarks.en.md#16-s7-time-series-diagnostics-and-nq-1min-acceptance) | Overlapping return counterexamples and interval calibration (`§6.1`–`§6.3`), fixture index, S2-B / S6-B performance baselines and gates, S7 time-series diagnostics and NQ 1min acceptance |
| [Kernel Interfaces and Evaluation Entry Points](evaluation_engine/interfaces_and_entrypoints.en.md) | [§11](evaluation_engine/interfaces_and_entrypoints.en.md#11-kernel-interfaces)–[§15](evaluation_engine/interfaces_and_entrypoints.en.md#15-unified-evaluation-entry-point) | NumPy kernel interfaces, cross-sectional/time-series statistics interfaces, train/OOS splits (Purging / `align_released_features`), `EvaluationEngine` and Bar single-pass switches |

### Section Index

- [1. Forward Return Labels](evaluation_engine/formulas_and_statistics.en.md#1-forward-return-labels)
- [2. Pairwise Valid Samples and Ranks](evaluation_engine/formulas_and_statistics.en.md#2-pairwise-valid-samples-and-ranks)
- [3. Cross-Sectional Evaluation](evaluation_engine/formulas_and_statistics.en.md#3-cross-sectional-evaluation)
- [4. Single-Asset Time-Series Evaluation](evaluation_engine/formulas_and_statistics.en.md#4-single-asset-time-series-evaluation)
- [5. Directional Accuracy](evaluation_engine/formulas_and_statistics.en.md#5-directional-accuracy)
- [6. Overlapping Return Counterexamples and Interval Calibration](#6-overlapping-return-counterexamples-and-interval-calibration) (full text in [calibration_and_benchmarks.en.md](evaluation_engine/calibration_and_benchmarks.en.md#6-overlapping-return-counterexamples-and-interval-calibration))
- [7. Unestimable States](evaluation_engine/formulas_and_statistics.en.md#7-unestimable-states)
- [8. Compatibility Behavior and Intentional Differences](evaluation_engine/formulas_and_statistics.en.md#8-compatibility-behavior-and-intentional-differences)
- [9. Fixture Index](evaluation_engine/calibration_and_benchmarks.en.md#9-fixture-index)
- [10. Performance Baselines](evaluation_engine/calibration_and_benchmarks.en.md#10-performance-baselines)
- [11. Kernel Interfaces](evaluation_engine/interfaces_and_entrypoints.en.md#11-kernel-interfaces)
- [12. Cross-Sectional Statistics Interface](evaluation_engine/interfaces_and_entrypoints.en.md#12-cross-sectional-statistics-interface)
- [13. Time-Series Statistics Interface](evaluation_engine/interfaces_and_entrypoints.en.md#13-time-series-statistics-interface)
- [14. Train and Out-of-Sample Evaluation Interface](evaluation_engine/interfaces_and_entrypoints.en.md#14-train-and-out-of-sample-evaluation-interface)
- [15. Unified Evaluation Entry Point](evaluation_engine/interfaces_and_entrypoints.en.md#15-unified-evaluation-entry-point)
- [16. S7 Time-Series Diagnostics and NQ 1min Acceptance](evaluation_engine/calibration_and_benchmarks.en.md#16-s7-time-series-diagnostics-and-nq-1min-acceptance)

## Core Formulas Overview

- **Forward returns**: Daily $r^{\mathrm{daily}}_{t,h}=C_{t+k+h}/C_{t+k}-1$ ($k\ge 0$, close-to-close); Bar $r^{\mathrm{bar,pct}}_{t,h}=100\,(C_{t+k+h-1}/O_{t+k}-1)$ ($k\ge 1$, open-to-close). Statistical formulas uniformly use decimal returns $r$.
- **Valid samples and ranks**: Only finite `(factor, return)` pairs participate; Spearman IC uses average ranks and is estimable only with at least `min_samples` finite pairs where both factor and return vary (daily default 2, Bar default 3).
- **Interval lower bounds and usability**: Holding-period overlap requires `HAC lag >= h - 1` and `block_length >= h`; `reason` (estimability) and `calibration_status` (domain match) are independent, and `interval_usability` separately reports `descriptive_stats_usable` and `significance_interpretation_usable`.

## 6. Overlapping Return Counterexamples and Interval Calibration

For holding-period overlap, `HAC lag ≥ h−1` and `block_length ≥ h` are required as necessary minimum bounds, and empirical coverage is calibrated under fixed seeds and predetermined tolerances. See [Interval Calibration, Fixtures, and Baselines §6](evaluation_engine/calibration_and_benchmarks.en.md#6-overlapping-return-counterexamples-and-interval-calibration) and [Evaluation Policy](EVAL_POLICY.md) for full derivations, tables, and rules.

### 6.1 One-Off Synthetic Calibration

Reproduced by `python3 -m tools.benchmarks.eval_engine_coverage_calibration --output work/coverage_calibration.json` with [REGISTERED_CALIBRATIONS](../backtest_and_analysis/evaluation/calibration.py) freezing 14 fixed-window configurations (`independent_null`, `ar1_null`, `overlap_null`, `positive_effect`, `negative_effect`; cross-section HAC `N=512, A=32` and time-series MBB `N=512, B=399`). See [§6.1 One-Off Synthetic Calibration](evaluation_engine/calibration_and_benchmarks.en.md#61-one-off-synthetic-calibration) for the complete calibration table, tolerances, and usability rules.

### 6.2 Trial Ledger and Multiple Testing for Selection

Register all `(factor_id, horizon)` candidates in `calibration.TrialLedger` before viewing results; Holm / BH adjustment runs only when raw p-values are complete and calibration gates pass. See [§6.2 Trial Ledger and Multiple Testing](evaluation_engine/calibration_and_benchmarks.en.md#62-trial-ledger-and-multiple-testing-for-selection) for full ledger and gating details.

### 6.3 Adaptive Applicability Domains and Independent Calibration

Adaptive HAC (`cs_hac_adaptive_v1`) and block bootstrap (`ts_boot_adaptive_v2`) match registered applicability manifests by method version, effective sample size, grid length, missingness pattern/rate, and cross-section width. See [§6.3 Adaptive Applicability Domains](evaluation_engine/calibration_and_benchmarks.en.md#63-adaptive-applicability-domains-and-independent-calibration) for full domain specifications.
