"""Synthetic interval coverage and selection across a registered family of trials."""

from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field, replace
from fractions import Fraction
from math import asin, ceil, isclose, isfinite, pi, sqrt
from numbers import Real
from typing import Literal, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.stats import t as student_t

from .kernels import _positive_int, spearman
from .types import (
    BOOTSTRAP_V1,
    BOOTSTRAP_V2,
    AdaptiveCalibrationObservation,
    BootstrapInterval,
    CalibrationEvidence,
    CalibrationMethod,
    CalibrationStatus,
    DEFAULT_BOOTSTRAP_REPLICATES,
    DEFAULT_MIN_VALID_REPLICATES,
    P_VALUE_BOOTSTRAP_REPLICATES,
    FloatArray,
    HACInterval,
    ICMethod,
    IntervalUsability,
)

EMPIRICAL_DEFAULT_SCENARIO = "generalized_empirical"

_ALPHA = 0.05
_NOMINAL_COVERAGE = 1 - _ALPHA
_TOLERANCE_MCSE = 3
_REGISTERED_BOOTSTRAP_REPLICATES = 399
_REGISTERED_CROSS_SECTION_ASSETS = 32


@dataclass(frozen=True)
class _Scenario:
    horizon: int = 1
    factor_ar: float = 0.0
    return_ar: float = 0.0
    pearson_rho: float = 0.0


_SCENARIOS = {
    "independent_null": _Scenario(),
    "ar1_null": _Scenario(factor_ar=0.8, return_ar=0.8),
    "overlap_null": _Scenario(horizon=5, factor_ar=0.8),
    "positive_effect": _Scenario(pearson_rho=0.35),
    "negative_effect": _Scenario(pearson_rho=-0.35),
}


def bootstrap_pvalue_reason(interval: BootstrapInterval) -> str | None:
    """Check the preregistered diagnostic design and finite-replicate budget."""
    if interval.reason == "insufficient_bootstrap_replicates":
        return "insufficient_replicates_for_pvalue"
    if interval.reason is not None:
        return "bootstrap_interval_unestimable"
    if (interval.n_boot < P_VALUE_BOOTSTRAP_REPLICATES
            or 10 * interval.valid_replicates < 9 * interval.n_boot):
        return "insufficient_replicates_for_pvalue"
    if (
        not isinstance(interval.calibration_scenario, str) or interval.calibration_scenario not in _SCENARIOS
        or interval.grid_size not in (512, 1024)
        or interval.min_block_length not in (1, 5, 20) or interval.missing_pattern != "none"
        or interval.min_pairs_per_replicate != 4 or interval.alpha != _ALPHA
        or not _finite_real(interval.effective_blocks) or interval.effective_blocks < 4
    ):
        return "outside_pvalue_calibration_domain"
    return None


def _gaussian_series(
    rng: np.random.Generator, n_times: int, n_assets: int, ar: float,
) -> FloatArray:
    values = rng.standard_normal((n_times, n_assets))
    if ar:
        values[1:] *= sqrt(1 - ar**2)
        for i in range(1, n_times):
            values[i] += ar * values[i - 1]
    return values


def synthetic_sample(
    scenario: str, rng: np.random.Generator, *, n_times: int, n_assets: int,
) -> tuple[FloatArray, FloatArray]:
    """Generate paired Gaussian factors and forward returns on a dense signal grid."""
    if scenario not in _SCENARIOS:
        raise ValueError(f"Unknown calibration scenario {scenario!r}")
    n_times = _positive_int(n_times, "n_times")
    n_assets = _positive_int(n_assets, "n_assets")
    spec = _SCENARIOS[scenario]
    factor = _gaussian_series(rng, n_times, n_assets, spec.factor_ar)
    returns = _gaussian_series(rng, n_times + spec.horizon - 1, n_assets, spec.return_ar)
    if spec.horizon > 1:
        returns = np.lib.stride_tricks.sliding_window_view(returns, spec.horizon, axis=0).sum(axis=-1)
    if spec.pearson_rho:
        rho = spec.pearson_rho
        returns = rho * factor + sqrt(1 - rho**2) * returns
    return factor, returns


def _coverage_mcse(repetitions: int) -> float:
    return sqrt(_NOMINAL_COVERAGE * _ALPHA / repetitions)


def coverage_passes(covered: int, repetitions: int) -> bool:
    """Apply the predeclared per-cell tolerance to the count of covering intervals."""
    repetitions = _positive_int(repetitions, "repetitions")
    covered = _positive_int(covered, "covered", minimum=0)
    if covered > repetitions:
        raise ValueError("covered must be <= repetitions")
    # Square the frozen 95% ± 3 MCSE inequality to keep both boundaries exact.
    return (20 * covered - 19 * repetitions)**2 <= 171 * repetitions


def _registered_evidence(
    method: CalibrationMethod, scenario: str, window: int, covered: int,
) -> CalibrationEvidence:
    repetitions = 2000 if method == "cross_section_hac" else 500
    return CalibrationEvidence(
        scenario=scenario, method=method, window=window, sample_size=512,
        nominal_coverage=_NOMINAL_COVERAGE, observed_coverage=covered / repetitions,
        tolerance=_TOLERANCE_MCSE * _coverage_mcse(repetitions),
        passes=coverage_passes(covered, repetitions),
        report_ref="docs/EVALUATION_ENGINE.md#61-一次性合成校准",
        bootstrap_replicates=_REGISTERED_BOOTSTRAP_REPLICATES if method == "time_series_mbb" else None,
    )


# Frozen coverage counts from §6.1, seed 791823. All simulated intervals were estimable.
REGISTERED_CALIBRATIONS = (
    _registered_evidence("cross_section_hac", "independent_null", 0, 1883),
    _registered_evidence("cross_section_hac", "ar1_null", 0, 1305),
    _registered_evidence("cross_section_hac", "ar1_null", 16, 1849),
    _registered_evidence("cross_section_hac", "overlap_null", 4, 1839),
    _registered_evidence("cross_section_hac", "overlap_null", 16, 1875),
    _registered_evidence("cross_section_hac", "positive_effect", 0, 1897),
    _registered_evidence("cross_section_hac", "negative_effect", 0, 1904),
    _registered_evidence("time_series_mbb", "independent_null", 1, 470),
    _registered_evidence("time_series_mbb", "ar1_null", 1, 310),
    _registered_evidence("time_series_mbb", "ar1_null", 17, 457),
    _registered_evidence("time_series_mbb", "overlap_null", 5, 458),
    _registered_evidence("time_series_mbb", "overlap_null", 17, 466),
    _registered_evidence("time_series_mbb", "positive_effect", 1, 469),
    _registered_evidence("time_series_mbb", "negative_effect", 1, 484),
)
_CALIBRATION_BY_KEY = {
    (row.scenario, row.method, row.window, row.sample_size, row.nominal_coverage): row
    for row in REGISTERED_CALIBRATIONS
}


def resolve_interval_calibration(
    *, scenario: str | None, method: CalibrationMethod, window: int, sample_size: int,
    nominal_coverage: float,
) -> tuple[CalibrationStatus, CalibrationEvidence | None]:
    """Look up the explicitly declared scenario and the exact interval settings."""
    evidence = _CALIBRATION_BY_KEY.get((scenario, method, window, sample_size, nominal_coverage))
    if evidence is None:
        return "uncalibrated", None
    return ("calibrated_pass" if evidence.passes else "calibrated_fail"), evidence


@dataclass(frozen=True)
class AdaptiveCalibrationDomain:
    domain_id: str
    method_version: str
    scenario: str
    grid_size_min: int
    grid_size_max: int | None
    min_n_valid: int
    max_missing_fraction: float
    missing_patterns: tuple[str, ...] | None
    horizons: tuple[int, ...] | None
    cross_section_width_min: int | None
    cross_section_width_max: int | None
    min_effective_df: float | None
    min_effective_blocks: float | None
    min_n_boot: int | None
    min_valid_replicates: int | None
    min_valid_fraction: float | None
    min_pairs_per_replicate: int | None
    nominal_coverage: float
    report_ref: str
    report_sha256: str
    coverage_cell_ids: tuple[str, ...]
    covered: int
    repetitions: int
    grid_sizes: tuple[int, ...] | None = None
    alpha: float = _ALPHA
    max_horizon: int | None = None
    max_horizon_fraction: float | None = None
    allow_variable_width: bool = False


_PATTERN_GAPS = {"none": 0, "periodic_17_3": 3, "periodic_17_5": 5}
_MISSING_PATTERNS = (*_PATTERN_GAPS, "other")


def _expected_mask(size: int, pattern: str) -> npt.NDArray[np.bool_]:
    return np.arange(size) % 17 < 17 - _PATTERN_GAPS[pattern]


def _finite_real(value: object) -> bool:
    return isinstance(value, Real) and not isinstance(value, (bool, np.bool_)) and isfinite(value)


def _bootstrap_observation_shape(observation: AdaptiveCalibrationObservation) -> bool:
    o = observation
    counts = (
        o.grid_size, o.n_valid, o.horizon, o.window, o.structural_minimum, o.n_boot,
        o.min_valid_replicates, o.valid_replicates, o.min_pairs_per_replicate,
    )
    if not all(isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_)) for v in counts):
        return False
    se = o.fisher_z_standard_error
    return (
        isinstance(o.scenario, str) and bool(o.scenario.strip())
        and isinstance(o.missing_pattern, str) and o.missing_pattern in _MISSING_PATTERNS
        and 4 <= o.n_valid <= o.grid_size and 1 <= o.horizon == o.structural_minimum <= o.window
        and 4 <= o.min_pairs_per_replicate <= o.n_valid
        and 2 <= o.min_valid_replicates <= o.valid_replicates <= o.n_boot
        and _finite_real(o.alpha) and 0 < o.alpha < 1 and o.alpha / 2 > 0
        and _finite_real(o.effective_blocks) and o.effective_blocks > 0
        and o.cross_section_width_min is None and o.cross_section_width_max is None
        and o.effective_df is None and o.hac_variance is None
        and (_finite_real(se) and se > 0 if o.method_version == BOOTSTRAP_V2[0] else se is None)
    )


def _adaptive_calibration_observation(
    interval: HACInterval | BootstrapInterval, *, point_estimate: float, horizon: int,
    ic_method: ICMethod | None, point_reason: str | None = None,
    cross_section_sizes: npt.ArrayLike | None = None, intervals_verified: bool = False,
) -> AdaptiveCalibrationObservation | None:
    scenario = (EMPIRICAL_DEFAULT_SCENARIO if interval.calibration_scenario is None
                else interval.calibration_scenario)
    if (
        ic_method != "spearman" or not isinstance(scenario, str)
        or not scenario or not isinstance(interval.missing_pattern, str)
        or interval.missing_pattern not in _MISSING_PATTERNS or point_reason is not None
        or interval.reason is not None or not isfinite(point_estimate)
        or not isfinite(interval.lower) or not isfinite(interval.upper) or interval.lower > interval.upper
        or isinstance(interval.grid_size, (bool, np.bool_))
        or not isinstance(interval.grid_size, (int, np.integer)) or interval.grid_size <= 0
    ):
        return None
    common = dict(
        scenario=scenario, grid_size=int(interval.grid_size),
        horizon=horizon, missing_pattern=interval.missing_pattern, alpha=interval.alpha,
    )
    if isinstance(interval, HACInterval):
        if (
            interval.method_version != "cs_hac_adaptive_v1" or interval.bandwidth_method != "nw94_prewhitened"
            or interval.min_lag is None or interval.effective_df is None
            or cross_section_sizes is None or np.ma.is_masked(cross_section_sizes)
        ):
            return None
        sizes = np.asarray(cross_section_sizes)
        if sizes.shape != (interval.grid_size,) or sizes.dtype.kind not in "iu" or np.any(sizes < 0):
            return None
        valid = sizes > 0
        pattern = interval.missing_pattern
        if (
            not valid.any() or int(valid.sum()) != interval.n_valid
            or (pattern == "none") != (interval.n_valid == interval.grid_size)
            or (pattern in _PATTERN_GAPS and not np.array_equal(valid, _expected_mask(interval.grid_size, pattern)))
        ):
            return None
        return AdaptiveCalibrationObservation(
            method_version=interval.method_version, n_valid=interval.n_valid, window=interval.lag,
            structural_minimum=interval.min_lag,
            cross_section_width_min=int(sizes[valid].min()), cross_section_width_max=int(sizes[valid].max()),
            effective_df=interval.effective_df, hac_variance=interval.variance, effective_blocks=None,
            n_boot=None, min_valid_replicates=None, valid_replicates=None, min_pairs_per_replicate=None,
            **common,
        )
    tags = (interval.method_version, interval.block_length_method, interval.resample_method, interval.interval_method)
    se = interval.fisher_z_standard_error
    if (
        intervals_verified is not True or tags not in (BOOTSTRAP_V1, BOOTSTRAP_V2)
        or not all(_finite_real(v) for v in (point_estimate, interval.lower, interval.upper, se))
        or not -1 <= point_estimate <= 1 or not -1 <= interval.lower <= interval.upper <= 1 or se <= 0
    ):
        return None
    observation = AdaptiveCalibrationObservation(
        method_version=interval.method_version, n_valid=interval.n_valid_pairs, window=interval.block_length,
        structural_minimum=interval.min_block_length, cross_section_width_min=None, cross_section_width_max=None,
        effective_df=None, hac_variance=None, effective_blocks=interval.effective_blocks,
        n_boot=interval.n_boot, min_valid_replicates=interval.min_valid_replicates,
        valid_replicates=interval.valid_replicates, min_pairs_per_replicate=interval.min_pairs_per_replicate,
        fisher_z_standard_error=se if tags == BOOTSTRAP_V2 else None,
        **common,
    )
    return observation if _bootstrap_observation_shape(observation) else None


def _adaptive_domain_mismatches(
    domain: AdaptiveCalibrationDomain, observation: AdaptiveCalibrationObservation,
) -> tuple[str, ...]:
    o = observation
    integers = (o.grid_size, o.n_valid, o.horizon, o.window, o.structural_minimum)
    if any(isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) for value in integers):
        return ("invalid_observation_counts",)
    size, n = int(o.grid_size), int(o.n_valid)
    if not 0 < n <= size:
        return ("invalid_observation_counts",)
    if domain.method_version == BOOTSTRAP_V2[0] and not _bootstrap_observation_shape(o):
        return ("invalid_bootstrap_observation",)
    if not isinstance(o.missing_pattern, str) or o.missing_pattern not in _MISSING_PATTERNS:
        return ("missing_pattern",)
    gaps = _PATTERN_GAPS.get(o.missing_pattern)
    periods, remainder = divmod(size, 17)
    expected_n = None if gaps is None else periods * (17 - gaps) + min(remainder, 17 - gaps)
    checks = {
        "method_version": o.method_version == domain.method_version,
        "scenario": o.scenario == domain.scenario,
        "grid_size": (
            size in domain.grid_sizes if domain.grid_sizes is not None
            else domain.grid_size_min <= size and (domain.grid_size_max is None or size <= domain.grid_size_max)
        ),
        "n_valid": n >= domain.min_n_valid and (n == expected_n if gaps is not None else n < size),
        "missing_fraction": (size - n) / size <= domain.max_missing_fraction,
        "missing_pattern": domain.missing_patterns is None or o.missing_pattern in domain.missing_patterns,
        "horizon": (
            (o.horizon in domain.horizons if domain.horizons is not None
             else 1 <= o.horizon <= domain.max_horizon)
            and (domain.max_horizon_fraction is None or o.horizon / n <= domain.max_horizon_fraction)
        ),
        "nominal_coverage": o.alpha == domain.alpha and 1 - o.alpha == domain.nominal_coverage,
    }
    if domain.min_effective_df is not None:
        checks.update(
            structural_minimum=o.structural_minimum == o.horizon - 1,
            window=o.horizon - 1 <= o.window <= (size - 1) // 4,
            cross_section_width=(
                isinstance(o.cross_section_width_min, (int, np.integer))
                and isinstance(o.cross_section_width_max, (int, np.integer))
                and not isinstance(o.cross_section_width_min, (bool, np.bool_))
                and not isinstance(o.cross_section_width_max, (bool, np.bool_))
                and domain.cross_section_width_min <= o.cross_section_width_min <= o.cross_section_width_max
                and (domain.allow_variable_width or o.cross_section_width_min == o.cross_section_width_max)
                and (domain.cross_section_width_max is None or o.cross_section_width_max <= domain.cross_section_width_max)
            ),
            effective_df=isinstance(o.effective_df, Real) and domain.min_effective_df <= o.effective_df <= n - 1,
            hac_variance=isinstance(o.hac_variance, Real) and isfinite(o.hac_variance) and o.hac_variance > 0,
        )
    else:
        boot_counts = (o.n_boot, o.min_valid_replicates, o.valid_replicates, o.min_pairs_per_replicate)
        if any(isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) for value in boot_counts):
            return ("invalid_bootstrap_counts",)
        requested, minimum, valid, pairs = map(int, boot_counts)
        fraction = Fraction(str(domain.min_valid_fraction))
        checks.update(
            structural_minimum=o.structural_minimum == o.horizon,
            window=o.horizon <= o.window <= min(n // 4, ceil(min(3 * sqrt(size), size / 3))),
            effective_blocks=(
                o.window > 0 and isinstance(o.effective_blocks, Real)
                and o.effective_blocks >= domain.min_effective_blocks
                and isclose(o.effective_blocks, n / o.window, rel_tol=1e-12, abs_tol=0)
            ),
            n_boot=requested >= domain.min_n_boot,
            min_valid_replicates=minimum >= domain.min_valid_replicates,
            valid_replicates=minimum <= valid <= requested,
            valid_fraction=requested > 0 and valid * fraction.denominator >= requested * fraction.numerator,
            min_pairs_per_replicate=pairs == domain.min_pairs_per_replicate,
        )
    return tuple(key for key, passed in checks.items() if not passed)


def _candidate_adaptive_domain(
    *, cross_section: bool, scenario: str, horizon: int, gap: int, s5: bool = False, v2_boot: bool = False,
) -> AdaptiveCalibrationDomain:
    generalized = scenario == "generalized_ar_heteroskedastic"
    mode = "none" if gap == 0 else f"periodic_17_{gap}"
    core_valid = int(_expected_mask(512, mode).sum())
    if cross_section:
        version = "cs_hac_adaptive_v1"
    else:
        version = BOOTSTRAP_V2[0] if v2_boot else BOOTSTRAP_V1[0]
    grid_min, valid_min, width_min = (128, 90, 16)
    if s5 or v2_boot:
        grid_min, valid_min, width_min = (256, 180, 32) if cross_section else (512, 360, 32)
    return AdaptiveCalibrationDomain(
        domain_id=f"{version}:{scenario}", method_version=version, scenario=scenario,
        grid_size_min=grid_min if generalized else 512, grid_size_max=1024 if generalized else 512,
        min_n_valid=valid_min if generalized else core_valid,
        max_missing_fraction=.30 if generalized else 1 - core_valid / 512,
        missing_patterns=tuple(_PATTERN_GAPS) if generalized else (mode,),
        horizons=(1, 5, 20) if generalized else (horizon,),
        cross_section_width_min=(width_min if generalized else 32) if cross_section else None,
        cross_section_width_max=(64 if generalized else 32) if cross_section else None,
        min_effective_df=4 if cross_section else None, min_effective_blocks=None if cross_section else 4,
        min_n_boot=None if cross_section else DEFAULT_BOOTSTRAP_REPLICATES,
        min_valid_replicates=None if cross_section else DEFAULT_MIN_VALID_REPLICATES,
        min_valid_fraction=None if cross_section else .9,
        min_pairs_per_replicate=None if cross_section else 4,
        nominal_coverage=_NOMINAL_COVERAGE, report_ref="", report_sha256="",
        coverage_cell_ids=(), covered=0, repetitions=0,
        grid_sizes=(512, 1024) if v2_boot and generalized else None,
    )


_CS_HAC_SIZE_REPORT = "backtest_and_analysis/evaluation/calibration_data/cs_hac_adaptive_v1_size.json"
CS_HAC_SIZE_REPORT = _CS_HAC_SIZE_REPORT
_CS_HAC_SIZE_ALPHAS = (.01, .05)
_CS_HAC_LARGE_SAMPLE_REPORT = "backtest_and_analysis/evaluation/calibration_data/cs_hac_adaptive_v1_large_sample.json"
CS_HAC_LARGE_SAMPLE_REPORT = _CS_HAC_LARGE_SAMPLE_REPORT
_CS_HAC_LARGE_SAMPLE_ALPHA001_REPORT = (
    "backtest_and_analysis/evaluation/calibration_data/cs_hac_adaptive_v1_large_sample_alpha001.json"
)
_CS_HAC_MID_SAMPLE_REPORT = "backtest_and_analysis/evaluation/calibration_data/cs_hac_adaptive_v1_mid_sample.json"
CS_HAC_MID_SAMPLE_REPORT = _CS_HAC_MID_SAMPLE_REPORT
_CERTIFIED_HAC_PVALUE_ALPHAS = {
    _CS_HAC_SIZE_REPORT: _CS_HAC_SIZE_ALPHAS,
    _CS_HAC_LARGE_SAMPLE_REPORT: (.01, .05),
    _CS_HAC_LARGE_SAMPLE_ALPHA001_REPORT: (.01, .05),
    _CS_HAC_MID_SAMPLE_REPORT: (_ALPHA,),
}

# Retained null cells at T=1024. Counts are ordered by _CS_HAC_SIZE_ALPHAS.
_CS_HAC_SIZE_COUNTS = (
    ("independent_null", 256, 1, (217, 1042)),
    ("independent_null", 256, 20, (225, 1036)),
    ("independent_null", 1024, 1, (180, 842)),
    ("independent_null", 1024, 20, (178, 864)),
    ("ar1_null", 256, 1, (223, 1083)),
    ("ar1_null", 256, 20, (208, 1005)),
    ("ar1_null", 1024, 1, (180, 856)),
    ("ar1_null", 1024, 20, (161, 803)),
    ("overlap_null", 256, 1, (202, 972)),
    ("overlap_null", 256, 20, (224, 1029)),
    ("overlap_null", 1024, 1, (182, 829)),
    ("overlap_null", 1024, 20, (148, 826)),
)
_CS_HAC_SIZE_REPETITIONS = {256: 20000, 1024: 16000}


# S5 released cross-section HAC. Bootstrap v2 was separately released.
REGISTERED_ADAPTIVE_CALIBRATIONS: tuple[AdaptiveCalibrationDomain, ...] = tuple(
    replace(
        _candidate_adaptive_domain(cross_section=True, scenario=scenario, horizon=horizon, gap=gap, s5=True),
        report_ref="backtest_and_analysis/evaluation/calibration_data/cs_hac_adaptive_v1_coverage.json",
        report_sha256="d0828711fcee509b781cd240057b9f0ab36fc539b01acc3d2c6be004e4122f88",
        coverage_cell_ids=cell_ids,
        covered=covered,
        repetitions=500,
    )
    for scenario, horizon, gap, cell_ids, covered in (
        ("iid", 1, 0, ("0:000",), 465),
        ("strong_ar", 1, 0, ("0:001",), 479),
        ("overlap", 5, 0, ("0:002",), 478),
        ("gaps", 1, 3, ("0:003",), 472),
        ("heteroskedastic", 1, 0, ("0:004",), 470),
        ("combined", 5, 3, ("0:005",), 478),
        ("positive_effect", 1, 0, ("0:006",), 468),
        ("negative_effect", 1, 0, ("0:007",), 480),
        ("generalized_ar_heteroskedastic", 1, 0, tuple(f"2:{index:03d}" for index in range(54)), 461),
    )
) + tuple(
    replace(
        _candidate_adaptive_domain(cross_section=False, scenario=scenario, horizon=horizon, gap=gap, v2_boot=True),
        report_ref="backtest_and_analysis/evaluation/calibration_data/ts_bootstrap_v2_coverage.json",
        report_sha256="9d63d9272b172b1aa3efa8368f0207df2f0b42b95f38f226dd6c5355b50c50b7",
        coverage_cell_ids=cell_ids,
        covered=covered,
        repetitions=500,
    )
    for scenario, horizon, gap, cell_ids, covered in (
        ("iid", 1, 0, ("1:000",), 477),
        ("strong_ar", 1, 0, ("1:001",), 468),
        ("overlap", 5, 0, ("1:002",), 467),
        ("gaps", 1, 3, ("1:003",), 477),
        ("heteroskedastic", 1, 0, ("1:004",), 479),
        ("combined", 5, 3, ("1:005",), 471),
        ("positive_effect", 1, 0, ("1:006",), 477),
        ("negative_effect", 1, 0, ("1:007",), 471),
        ("generalized_ar_heteroskedastic", 1, 0, tuple(f"3:{index:03d}" for index in range(18)), 462),
    )
) + tuple(
    replace(
        _candidate_adaptive_domain(cross_section=True, scenario=scenario, horizon=horizon, gap=0),
        domain_id=f"cs_hac_adaptive_v1:{scenario}:nere1280:{width}:1024:{horizon}:{alpha}",
        grid_size_min=1024,
        grid_size_max=1024,
        min_n_valid=1024,
        cross_section_width_min=width,
        cross_section_width_max=width,
        min_effective_df=1,
        nominal_coverage=1 - alpha,
        report_ref=_CS_HAC_SIZE_REPORT,
        report_sha256="d6529bfe5cb92aa737b6c1e75c42f95a6458072564863d535ec679c5054f8234",
        coverage_cell_ids=(f"{scenario}:{width}:1024:{horizon}:{alpha}",),
        covered=_CS_HAC_SIZE_REPETITIONS[width] - rejected,
        repetitions=_CS_HAC_SIZE_REPETITIONS[width],
        alpha=alpha,
    )
    for scenario, width, horizon, counts in _CS_HAC_SIZE_COUNTS
    for alpha, rejected in zip(_CS_HAC_SIZE_ALPHAS, counts, strict=True)
)


_CS_HAC_LARGE_SAMPLE_ALPHA001_DOMAIN = AdaptiveCalibrationDomain(
    domain_id="cs_hac_adaptive_v1:generalized_empirical:alpha001", method_version="cs_hac_adaptive_v1",
    scenario=EMPIRICAL_DEFAULT_SCENARIO, grid_size_min=4096, grid_size_max=None,
    min_n_valid=3648, max_missing_fraction=.1, missing_patterns=None, horizons=(1, 5),
    max_horizon=5, max_horizon_fraction=0.0013706140350877192,
    cross_section_width_min=32, cross_section_width_max=None, allow_variable_width=True,
    min_effective_df=94.2712, min_effective_blocks=None, min_n_boot=None,
    min_valid_replicates=None, min_valid_fraction=None, min_pairs_per_replicate=None,
    nominal_coverage=.95, covered=461, repetitions=500, alpha=.01,
    report_ref=_CS_HAC_LARGE_SAMPLE_ALPHA001_REPORT,
    report_sha256="fab4fd73bc29ae83b31502f0affa7137f72ef3d770f339fdffacf272237c4a0d",
    coverage_cell_ids=tuple(str(i) for i in range(46)),
)

# Frozen Phase 1C HAC / Phase 1B Bootstrap retained evidence.
# Cell IDs are zero-based indices into each manifest's cells array.
REGISTERED_ADAPTIVE_CALIBRATIONS += (
    AdaptiveCalibrationDomain(
        domain_id="cs_hac_adaptive_v1:generalized_empirical", method_version="cs_hac_adaptive_v1",
        scenario=EMPIRICAL_DEFAULT_SCENARIO, grid_size_min=4096, grid_size_max=None,
        min_n_valid=3648, max_missing_fraction=.1, missing_patterns=None, horizons=(1, 5),
        max_horizon=5, max_horizon_fraction=0.0013706140350877192,
        cross_section_width_min=32, cross_section_width_max=None, allow_variable_width=True,
        min_effective_df=98.6773, min_effective_blocks=None, min_n_boot=None,
        min_valid_replicates=None, min_valid_fraction=None, min_pairs_per_replicate=None,
        nominal_coverage=.95, covered=487, repetitions=500,
        report_ref=_CS_HAC_LARGE_SAMPLE_REPORT,
        report_sha256="2dd909b6b467fb41d66c0389c3df32f3df7ec00a4efaeaa00da239d04e0d7fe7",
        coverage_cell_ids=tuple(str(i) for i in (*range(0, 56, 2), 104, 106, *range(120, 152, 2))),
    ),
    _CS_HAC_LARGE_SAMPLE_ALPHA001_DOMAIN,
    AdaptiveCalibrationDomain(
        domain_id="cs_hac_adaptive_v1:generalized_empirical:mid_sample",
        method_version="cs_hac_adaptive_v1",
        scenario=EMPIRICAL_DEFAULT_SCENARIO,
        grid_size_min=2048,
        grid_size_max=4095,
        min_n_valid=1824,
        max_missing_fraction=.1,
        missing_patterns=None,
        horizons=(1, 5),
        max_horizon=5,
        max_horizon_fraction=0.0027412280701754384,
        cross_section_width_min=32,
        cross_section_width_max=None,
        allow_variable_width=True,
        min_effective_df=56.0868,
        min_effective_blocks=None,
        min_n_boot=None,
        min_valid_replicates=None,
        min_valid_fraction=None,
        min_pairs_per_replicate=None,
        nominal_coverage=.95,
        covered=463,
        repetitions=500,
        report_ref=_CS_HAC_MID_SAMPLE_REPORT,
        report_sha256="de98d277be53c8d114d7fd020d13bbfe63557fc0724391d8d60df4199c60fac4",
        coverage_cell_ids=tuple(str(i) for i in range(0, 46, 2)),
    ),
    AdaptiveCalibrationDomain(
        domain_id="ts_boot_adaptive_v2:generalized_empirical", method_version=BOOTSTRAP_V2[0],
        scenario=EMPIRICAL_DEFAULT_SCENARIO, grid_size_min=256, grid_size_max=None,
        min_n_valid=256, max_missing_fraction=.2, missing_patterns=None, horizons=None,
        max_horizon=60, max_horizon_fraction=0.049019607843137254,
        cross_section_width_min=None, cross_section_width_max=None, min_effective_df=None,
        min_effective_blocks=5.3333, min_n_boot=999, min_valid_replicates=900,
        min_valid_fraction=.9, min_pairs_per_replicate=4, nominal_coverage=.95, covered=464, repetitions=500,
        report_ref="backtest_and_analysis/evaluation/calibration_data/ts_bootstrap_v2_generalized.json",
        report_sha256="c58dc36288241cafc415518a7b2142623245c259e56a0ad316c3ac68ae171beb",
        coverage_cell_ids=tuple(str(i) for i in range(26) if i not in (2, 14, 18, 19)),
    ),
)


def _registered_adaptive_evidence(
    observation: AdaptiveCalibrationObservation | None,
    *,
    include_mid_sample: bool = True,
) -> CalibrationEvidence | None:
    if observation is None:
        return None
    for domain in REGISTERED_ADAPTIVE_CALIBRATIONS:
        if not include_mid_sample and domain.report_ref == _CS_HAC_MID_SAMPLE_REPORT:
            continue
        # P-value-only addenda certify tail cutoffs on 95% intervals rather than (1-alpha) CIs.
        if not isclose(1.0 - domain.alpha, domain.nominal_coverage, rel_tol=0.0, abs_tol=1e-12):
            continue
        if _adaptive_domain_mismatches(domain, observation):
            continue
        cross_section = domain.method_version == "cs_hac_adaptive_v1"
        method: CalibrationMethod = "cross_section_hac_adaptive" if cross_section else "time_series_bootstrap_adaptive"
        return CalibrationEvidence(
            scenario=observation.scenario, method=method, window=observation.window,
            sample_size=observation.grid_size, bootstrap_replicates=observation.n_boot,
            nominal_coverage=domain.nominal_coverage, observed_coverage=domain.covered / domain.repetitions,
            tolerance=(.5 * domain.alpha if domain.report_ref == _CS_HAC_SIZE_REPORT
                       else _TOLERANCE_MCSE * _coverage_mcse(domain.repetitions)),
            passes=True, report_ref=domain.report_ref, method_version=domain.method_version,
            domain_id=domain.domain_id, report_sha256=domain.report_sha256,
        )
    return None


registered_adaptive_evidence = _registered_adaptive_evidence

_PRE_NERE2018_LARGE_SAMPLE_SHA = "ee6d4bb87ff1e2b555e1ac5ca27dc09dee884736a15a54c20b1f3e826115db04"
PRE_NERE2018_LARGE_SAMPLE_SHA = _PRE_NERE2018_LARGE_SAMPLE_SHA
_EQUIVALENT_HISTORICAL_MANIFEST_SHA256: dict[tuple[str, str], frozenset[str]] = {
    (
        "cs_hac_adaptive_v1:generalized_empirical",
        _CS_HAC_LARGE_SAMPLE_REPORT,
    ): frozenset({_PRE_NERE2018_LARGE_SAMPLE_SHA}),
    (
        "ts_boot_adaptive_v2:generalized_empirical",
        "backtest_and_analysis/evaluation/calibration_data/ts_bootstrap_v2_generalized.json",
    ): frozenset({"9435d5ca2ceb0f2f58b4861272021fa035f689755b7ff61fa32139e1c995c1d5"}),
}


def adaptive_evidence_matches(
    actual: CalibrationEvidence | None,
    expected: CalibrationEvidence | None,
) -> bool:
    """Accept exact current evidence or verified pre-sanitization manifest SHA-256 digests."""
    if actual is None or expected is None:
        return actual is None and expected is None
    if actual == expected:
        return True
    if not (
        isinstance(actual.domain_id, str)
        and isinstance(actual.report_ref, str)
        and isinstance(actual.report_sha256, str)
    ):
        return False
    historical = _EQUIVALENT_HISTORICAL_MANIFEST_SHA256.get((actual.domain_id, actual.report_ref))
    return (
        historical is not None
        and actual.report_sha256 in historical
        and replace(actual, report_sha256=expected.report_sha256) == expected
    )


def _adaptive_observation_unbuildable_reasons(
    interval: HACInterval | BootstrapInterval, *, point_estimate: float, point_reason: str | None,
    horizon: int | None, cross_section_sizes: npt.ArrayLike | None,
    ic_method: ICMethod | None, intervals_verified: bool,
) -> tuple[str, ...]:
    reasons: list[str] = []
    if horizon is None:
        reasons.append("horizon: missing (required for adaptive domain calibration)")
    if ic_method != "spearman":
        reasons.append(f"ic_method: {ic_method!r} != 'spearman'")
    scenario = (EMPIRICAL_DEFAULT_SCENARIO if interval.calibration_scenario is None
                else interval.calibration_scenario)
    if not isinstance(scenario, str) or not scenario:
        reasons.append(f"scenario: invalid calibration_scenario {interval.calibration_scenario!r}")
    if not isinstance(interval.missing_pattern, str) or interval.missing_pattern not in _MISSING_PATTERNS:
        reasons.append(f"missing_pattern: {interval.missing_pattern!r} not in {_MISSING_PATTERNS}")
    if point_reason is not None:
        reasons.append(f"point_estimate_unavailable: {point_reason}")
    elif not isfinite(point_estimate):
        reasons.append("point_estimate_unavailable: point_estimate is not finite")
    if interval.reason is not None:
        if isinstance(interval, BootstrapInterval) and interval.reason == "insufficient_bootstrap_replicates":
            reasons.append(
                f"interval_unavailable: {interval.reason} "
                f"(n_boot={interval.n_boot}, valid_replicates={interval.valid_replicates}, "
                f"min_valid_replicates={interval.min_valid_replicates})"
            )
        else:
            reasons.append(f"interval_unavailable: {interval.reason}")
    elif not isfinite(interval.lower) or not isfinite(interval.upper) or interval.lower > interval.upper:
        reasons.append("interval_bounds_invalid: interval bounds must be finite and ordered")
    valid_grid = (
        not isinstance(interval.grid_size, (bool, np.bool_))
        and isinstance(interval.grid_size, (int, np.integer))
        and interval.grid_size > 0
    )
    if not valid_grid:
        reasons.append("grid_size: invalid non-positive grid_size")
    if isinstance(interval, HACInterval):
        if (
            interval.method_version != "cs_hac_adaptive_v1" or interval.bandwidth_method != "nw94_prewhitened"
            or interval.min_lag is None or interval.effective_df is None
        ):
            reasons.append(
                "hac_observation_incomplete: requires cs_hac_adaptive_v1, nw94_prewhitened, min_lag, and effective_df"
            )
        if cross_section_sizes is None or np.ma.is_masked(cross_section_sizes):
            reasons.append("cross_section_sizes: missing or masked")
        elif valid_grid:
            sizes = np.asarray(cross_section_sizes)
            valid = sizes > 0 if sizes.shape == (interval.grid_size,) and sizes.dtype.kind in "iu" else None
            pattern = interval.missing_pattern
            if (
                valid is None or np.any(sizes < 0) or not valid.any() or int(valid.sum()) != interval.n_valid
                or (pattern == "none") != (interval.n_valid == interval.grid_size)
                or (pattern in _PATTERN_GAPS and not np.array_equal(valid, _expected_mask(interval.grid_size, pattern)))
            ):
                reasons.append("cross_section_sizes: shape, dtype, valid count, or missing_pattern mismatch")
    else:
        tags = (interval.method_version, interval.block_length_method, interval.resample_method, interval.interval_method)
        if intervals_verified is not True:
            reasons.append("intervals_verified: False (holding intervals not verified)")
        if tags not in (BOOTSTRAP_V1, BOOTSTRAP_V2):
            reasons.append(
                f"method_version: {interval.method_version!r} is not a calibrated adaptive bootstrap version"
            )
        elif not reasons:
            reasons.append("bootstrap_observation_invalid: observation counts or parameters out of valid shape")
    return tuple(reasons) if reasons else ("adaptive_observation_unavailable",)


def _format_adaptive_domain_mismatches(
    domain: AdaptiveCalibrationDomain,
    observation: AdaptiveCalibrationObservation,
    mismatches: tuple[str, ...],
) -> tuple[str, ...]:
    o = observation
    formatted: list[str] = []
    for key in mismatches:
        if key == "grid_size":
            if domain.grid_sizes is not None:
                formatted.append(f"grid_size: {o.grid_size} not in {list(domain.grid_sizes)}")
            elif o.grid_size < domain.grid_size_min:
                formatted.append(f"grid_size: {o.grid_size} < min_grid_size={domain.grid_size_min}")
            else:
                formatted.append(f"grid_size: {o.grid_size} > max_grid_size={domain.grid_size_max}")
        elif key == "n_valid":
            formatted.append(
                f"n_valid: {o.n_valid} (min_n_valid={domain.min_n_valid}, missing_pattern={o.missing_pattern!r})"
            )
        elif key == "missing_fraction":
            frac = (o.grid_size - o.n_valid) / o.grid_size
            formatted.append(f"missing_fraction: {frac:.4g} > max_missing_fraction={domain.max_missing_fraction}")
        elif key == "missing_pattern":
            allowed = list(domain.missing_patterns) if domain.missing_patterns is not None else []
            formatted.append(f"missing_pattern: {o.missing_pattern!r} not in {allowed}")
        elif key == "horizon":
            parts = []
            if domain.horizons is not None and o.horizon not in domain.horizons:
                parts.append(f"{o.horizon} not in allowed horizons={list(domain.horizons)}")
            elif domain.max_horizon is not None and not 1 <= o.horizon <= domain.max_horizon:
                parts.append(f"{o.horizon} > max_horizon={domain.max_horizon}")
            if domain.max_horizon_fraction is not None and o.horizon / o.n_valid > domain.max_horizon_fraction:
                parts.append(
                    f"horizon/n_valid={o.horizon / o.n_valid:.6g} > max_horizon_fraction={domain.max_horizon_fraction}"
                )
            formatted.append(f"horizon: {'; '.join(parts)}" if parts else f"horizon: {o.horizon} outside domain")
        elif key == "nominal_coverage":
            formatted.append(f"nominal_coverage: alpha={o.alpha} != domain alpha={domain.alpha}")
        elif key == "structural_minimum":
            expected_min = o.horizon - 1 if domain.min_effective_df is not None else o.horizon
            formatted.append(f"structural_minimum: {o.structural_minimum} != {expected_min}")
        elif key == "window":
            formatted.append(
                f"window: {o.window} outside adaptive window bounds for horizon={o.horizon}, grid_size={o.grid_size}"
            )
        elif key == "cross_section_width":
            max_w = domain.cross_section_width_max if domain.cross_section_width_max is not None else "inf"
            formatted.append(
                f"cross_section_width: [{o.cross_section_width_min}, {o.cross_section_width_max}] "
                f"outside [{domain.cross_section_width_min}, {max_w}] "
                f"(allow_variable_width={domain.allow_variable_width})"
            )
        elif key == "effective_df":
            if _finite_real(o.effective_df):
                formatted.append(
                    f"effective_df: {o.effective_df:.4g} outside "
                    f"[min_effective_df={domain.min_effective_df}, {o.n_valid - 1}]"
                )
            else:
                formatted.append(f"effective_df: {o.effective_df} < min_effective_df={domain.min_effective_df}")
        elif key == "hac_variance":
            formatted.append(f"hac_variance: {o.hac_variance} must be finite and > 0")
        elif key == "effective_blocks":
            parts = []
            if not _finite_real(o.effective_blocks) or o.window <= 0:
                parts.append(f"invalid value {o.effective_blocks} (window={o.window})")
            else:
                if o.effective_blocks < domain.min_effective_blocks:
                    parts.append(f"{o.effective_blocks:.4g} < min_effective_blocks={domain.min_effective_blocks}")
                expected_blocks = o.n_valid / o.window
                if not isclose(o.effective_blocks, expected_blocks, rel_tol=1e-12, abs_tol=0):
                    parts.append(
                        f"{o.effective_blocks:.4g} != n_valid/window={expected_blocks:.4g} ({o.n_valid}/{o.window})"
                    )
            formatted.append(f"effective_blocks: {'; '.join(parts)}")
        elif key == "n_boot":
            formatted.append(f"n_boot: {o.n_boot} < min_n_boot={domain.min_n_boot}")
        elif key == "min_valid_replicates":
            formatted.append(
                f"min_valid_replicates: {o.min_valid_replicates} < "
                f"domain min_valid_replicates={domain.min_valid_replicates}"
            )
        elif key == "valid_replicates":
            formatted.append(
                f"valid_replicates: {o.valid_replicates} outside [{o.min_valid_replicates}, {o.n_boot}]"
            )
        elif key == "valid_fraction":
            formatted.append(
                f"valid_fraction: {o.valid_replicates}/{o.n_boot} < min_valid_fraction={domain.min_valid_fraction}"
            )
        elif key == "min_pairs_per_replicate":
            formatted.append(
                f"min_pairs_per_replicate: {o.min_pairs_per_replicate} != {domain.min_pairs_per_replicate}"
            )
        else:
            formatted.append(f"{key}: failed domain check for {domain.domain_id}")
    return tuple(formatted)


def _adaptive_calibration_mismatch_reasons(
    interval: HACInterval | BootstrapInterval, *, point_estimate: float, point_reason: str | None,
    horizon: int | None, cross_section_sizes: npt.ArrayLike | None,
    ic_method: ICMethod | None, intervals_verified: bool,
    observation: AdaptiveCalibrationObservation | None,
    include_mid_sample: bool = True,
) -> tuple[str, ...]:
    if observation is None:
        return _adaptive_observation_unbuildable_reasons(
            interval, point_estimate=point_estimate, point_reason=point_reason,
            horizon=horizon, cross_section_sizes=cross_section_sizes,
            ic_method=ic_method, intervals_verified=intervals_verified,
        )
    same_method = [
        d for d in REGISTERED_ADAPTIVE_CALIBRATIONS
        if d.method_version == observation.method_version
        and isclose(1.0 - d.alpha, d.nominal_coverage, rel_tol=0.0, abs_tol=1e-12)
        and (include_mid_sample or d.report_ref != _CS_HAC_MID_SAMPLE_REPORT)
    ]
    if not same_method:
        return (f"method_version: {observation.method_version!r} has no registered adaptive calibration domains",)
    same_scenario = [d for d in same_method if d.scenario == observation.scenario]
    if not same_scenario:
        return (f"scenario: {observation.scenario!r} has no registered domain for {observation.method_version}",)
    candidates = []
    for index, domain in enumerate(same_scenario):
        mismatches = _adaptive_domain_mismatches(domain, observation)
        horizon_bad = (
            (domain.horizons is not None and observation.horizon not in domain.horizons)
            or (domain.max_horizon is not None and observation.horizon > domain.max_horizon)
        )
        rank = (
            "grid_size" in mismatches,
            len(mismatches),
            observation.alpha != domain.alpha,
            horizon_bad,
            "nominal_coverage" in mismatches,
            index,
        )
        candidates.append((rank, domain, mismatches))
    _, best_domain, best_mismatches = min(candidates, key=lambda item: item[0])
    return _format_adaptive_domain_mismatches(best_domain, observation, best_mismatches)


def evaluate_interval_usability(
    interval: HACInterval | BootstrapInterval, *, point_estimate: float, point_reason: str | None = None,
    horizon: int | None = None, cross_section_sizes: npt.ArrayLike | None = None,
    ic_method: ICMethod | None = None, intervals_verified: bool = False,
    _include_mid_sample: bool = True,
) -> IntervalUsability:
    """Assess usability and bind a horizon when the full registered design was checked."""
    if horizon is not None:
        horizon = _positive_int(horizon, "horizon")
    point_usable = point_reason is None and isfinite(point_estimate)
    adaptive = interval.method_version is not None or (
        interval.bandwidth_method != "fixed" if isinstance(interval, HACInterval) else (
            interval.block_length_method != "fixed" or interval.resample_method != "moving_block"
            or interval.interval_method != "percentile"
        )
    )
    if adaptive:
        observation = None if horizon is None else _adaptive_calibration_observation(
            interval, point_estimate=point_estimate, point_reason=point_reason, horizon=horizon,
            ic_method=ic_method, cross_section_sizes=cross_section_sizes, intervals_verified=intervals_verified,
        )
        evidence = _registered_adaptive_evidence(observation, include_mid_sample=_include_mid_sample)
        mismatch_reasons = (
            None if evidence is not None
            else _adaptive_calibration_mismatch_reasons(
                interval, point_estimate=point_estimate, point_reason=point_reason, horizon=horizon,
                cross_section_sizes=cross_section_sizes, ic_method=ic_method,
                intervals_verified=intervals_verified, observation=observation,
                include_mid_sample=_include_mid_sample,
            )
        )
        return IntervalUsability(
            reason=interval.reason,
            calibration_status="uncalibrated" if evidence is None else "calibrated_pass",
            calibration_evidence=evidence,
            descriptive_stats_usable=point_usable,
            significance_interpretation_usable=evidence is not None,
            verified_horizon=horizon if evidence is not None else None,
            adaptive_observation=observation,
            calibration_mismatch_reasons=mismatch_reasons,
        )
    design_supplied = horizon is not None
    verified_horizon = None
    status: CalibrationStatus = "uncalibrated"
    evidence = None
    applicable = False
    candidate = interval.calibration_evidence
    if isinstance(candidate, CalibrationEvidence):
        method: CalibrationMethod
        if isinstance(interval, HACInterval):
            method, window = "cross_section_hac", interval.lag
            design_supplied = design_supplied and cross_section_sizes is not None
            applicable = interval.n_valid == interval.grid_size and (
                cross_section_sizes is None
                or (
                    np.shape(cross_section_sizes) == (interval.grid_size,)
                    and not np.ma.is_masked(cross_section_sizes)
                    and bool(np.all(np.asarray(cross_section_sizes) == _REGISTERED_CROSS_SECTION_ASSETS))
                )
            )
        else:
            method, window = "time_series_mbb", interval.block_length
            applicable = (
                interval.n_valid_pairs == interval.grid_size
                and interval.n_boot == interval.valid_replicates == candidate.bootstrap_replicates
            )
        registered_status, registered_evidence = resolve_interval_calibration(
            scenario=candidate.scenario, method=method, window=window,
            sample_size=interval.grid_size, nominal_coverage=1 - interval.alpha,
        )
        if candidate == registered_evidence and interval.calibration_status == registered_status:
            status, evidence = registered_status, registered_evidence
            applicable = applicable and (horizon is None or horizon == _SCENARIOS[candidate.scenario].horizon)
            if applicable and design_supplied:
                verified_horizon = horizon

    return IntervalUsability(
        reason=interval.reason,
        calibration_status=status,
        calibration_evidence=evidence,
        descriptive_stats_usable=point_usable,
        significance_interpretation_usable=(
            point_usable and interval.reason is None and status == "calibrated_pass" and applicable
        ),
        verified_horizon=verified_horizon,
    )


@dataclass
class _CoverageCounts:
    covered: int = 0
    point_sign_correct: int = 0
    correct_direction: int = 0
    rejects_zero: int = 0

    def add(self, point: float, lower: float, upper: float, truth: float) -> None:
        self.covered += lower <= truth <= upper
        self.point_sign_correct += (truth > 0 and point > 0) or (truth < 0 and point < 0)
        self.correct_direction += (truth > 0 and lower > 0) or (truth < 0 and upper < 0)
        self.rejects_zero += lower > 0 or upper < 0


def calibrate_coverage(
    *, seed: int = 791823, cross_section_repetitions: int = 2000,
    time_series_repetitions: int = 500, n_times: int = 512, n_assets: int = _REGISTERED_CROSS_SECTION_ASSETS,
    n_boot: int = _REGISTERED_BOOTSTRAP_REPLICATES,
) -> dict:
    """Run the fixed synthetic scenarios through the S3-A and S3-B interval estimators."""
    from .cross_section import bartlett_hac
    from .time_series import _bootstrap_spearman

    seed = _positive_int(seed, "seed", minimum=0)
    n_times = _positive_int(n_times, "n_times", minimum=18)
    n_assets = _positive_int(n_assets, "n_assets", minimum=3)
    n_boot = _positive_int(n_boot, "n_boot", minimum=2)
    repetitions = {
        "cross_section_hac": _positive_int(cross_section_repetitions, "cross_section_repetitions"),
        "time_series_mbb": _positive_int(time_series_repetitions, "time_series_repetitions"),
    }
    cells = []
    seed_streams = iter(np.random.SeedSequence(seed).spawn(len(repetitions) * len(_SCENARIOS)))
    for method, m in repetitions.items():
        cross_section = method == "cross_section_hac"
        mcse = _coverage_mcse(m)
        for scenario, spec in _SCENARIOS.items():
            child = next(seed_streams)
            rng = np.random.default_rng(child)
            minimum = spec.horizon - int(cross_section)
            dependent = bool(spec.factor_ar or spec.return_ar or spec.horizon > 1)
            recommended = max(minimum, 16 if cross_section else 17) if dependent else minimum
            windows = tuple(dict.fromkeys((minimum, recommended)))
            rho = spec.pearson_rho
            half_angle = asin(rho / 2)
            if cross_section:
                # The HAC target is the expected finite-cross-section sample Spearman.
                truth = 6 * (asin(rho) + (n_assets - 2) * half_angle) / (pi * (n_assets + 1))
            else:
                truth = 6 * half_angle / pi

            counts = {window: _CoverageCounts() for window in windows}
            unavailable = {window: Counter() for window in windows}
            valid = np.ones(n_times, dtype=bool)
            for _ in range(m):
                x, y = synthetic_sample(
                    scenario, rng, n_times=n_times, n_assets=n_assets if cross_section else 1,
                )
                ic = spearman(x, y, axis=1 if cross_section else 0, min_samples=3)
                point = float(ic.values.mean())
                draw_seed = 0 if cross_section else int(rng.integers(2**63))
                for window in windows:
                    if cross_section:
                        interval = bartlett_hac(ic.values, lag=window, alpha=_ALPHA)
                    else:
                        interval = _bootstrap_spearman(
                            x[:, 0], y[:, 0], valid, point=ic, min_samples=3,
                            block_length=window, seed=draw_seed, n_boot=n_boot,
                            min_valid_replicates=n_boot, alpha=_ALPHA,
                        )
                    if interval.reason is not None:
                        unavailable[window][interval.reason] += 1
                    counts[window].add(point, interval.lower, interval.upper, truth)

            for window, count in counts.items():
                within_tolerance = coverage_passes(count.covered, m)
                cells.append({
                    "method": method,
                    "scenario": scenario,
                    **asdict(spec),
                    "seed_spawn_key": list(child.spawn_key),
                    "M": m,
                    "window": window,
                    "minimum_window": minimum,
                    "recommended_window": recommended,
                    "true_ic": truth,
                    "covered": count.covered,
                    "unavailable_intervals": dict(unavailable[window]),
                    "coverage": count.covered / m,
                    "mcse_at_nominal": mcse,
                    "tolerance": _TOLERANCE_MCSE * mcse,
                    "within_tolerance": within_tolerance,
                    "passes": within_tolerance and not unavailable[window],
                    "point_sign_correct_rate": count.point_sign_correct / m if truth else None,
                    "correct_direction_rate": count.correct_direction / m if truth else None,
                    "reject_zero_rate": count.rejects_zero / m,
                })
    return {
        "seed": seed,
        "n_times": n_times,
        "n_cross_section_assets": n_assets,
        "n_boot": n_boot,
        "nominal_coverage": _NOMINAL_COVERAGE,
        "tolerance_mcse_multiple": _TOLERANCE_MCSE,
        "cells": cells,
    }


Correction = Literal["holm", "bh"]
TrialKey = tuple[str, int]


def adjust_pvalues(p_values: npt.ArrayLike, *, method: Correction) -> FloatArray:
    """Return adjusted p-values in input order for Holm FWER or BH FDR control."""
    if method not in ("holm", "bh"):
        raise ValueError("method must be 'holm' or 'bh'")
    if np.ma.is_masked(p_values):
        raise ValueError("p_values must not contain masked values")
    values = np.asarray(p_values)
    if (values.ndim != 1 or not values.size or values.dtype.kind not in "iuf"
            or not np.all((0 <= values) & (values <= 1))):
        raise ValueError("p_values must be a nonempty vector of finite values in [0, 1]")
    values = values.astype(float, copy=False)
    order = np.argsort(values, kind="stable")
    sorted_p = values[order]
    if method == "holm":
        adjusted = np.maximum.accumulate(sorted_p * np.arange(values.size, 0, -1))
    else:
        # Scale the input's exact integer ratio so only the final division rounds.
        scaled = np.empty_like(sorted_p)
        for index, p_value in enumerate(sorted_p):
            numerator, denominator = p_value.as_integer_ratio()
            scaled[index] = (numerator * values.size) / (denominator * (index + 1))
        adjusted = np.minimum.accumulate(scaled[::-1])[::-1]
    result = np.empty_like(values)
    result[order] = np.minimum(adjusted, 1)
    return result


def _hac_test_at_alpha(
    statistic: float, observation: AdaptiveCalibrationObservation, alpha: float,
) -> tuple[float, float, float]:
    from .cross_section import student_t_hac_p_value

    df, variance = observation.effective_df, observation.hac_variance
    assert df is not None and variance is not None
    half_width = float(student_t.isf(alpha / 2, df)) * sqrt(variance)
    lower, upper = statistic - half_width, statistic + half_width
    return lower, upper, student_t_hac_p_value(statistic, variance, df, alpha, lower, upper)


@dataclass(frozen=True)
class Trial:
    """One attempt; the legacy n_effective field counts observed pairs or sections."""

    statistic: float | None
    p_value: float | None
    n_effective: int
    interval: tuple[float, float] | None = None
    interval_usability: IntervalUsability | None = None
    p_value_method: str | None = None

    @property
    def n_observations(self) -> int:
        return self.n_effective

    def inference_eligible(
        self, *, horizon: int, alpha: float, _allow_large_sample_alpha001: bool = True,
    ) -> bool:
        use = self.interval_usability
        if (
            self.p_value is None or self.interval is None or use is None or use.reason is not None
            or not use.descriptive_stats_usable or not use.significance_interpretation_usable
            or use.calibration_status != "calibrated_pass" or use.verified_horizon != horizon
            or not isinstance(use.calibration_evidence, CalibrationEvidence) or not use.calibration_evidence.passes
        ):
            return False
        evidence = use.calibration_evidence
        observation = use.adaptive_observation
        if observation is not None or self.p_value_method == "two_sided_student_t_hac":
            levels = self._certified_p_value_alphas(
                _allow_large_sample_alpha001=_allow_large_sample_alpha001,
            ) or (_ALPHA,)
            if (
                not isinstance(observation, AdaptiveCalibrationObservation)
                or observation.horizon != horizon or observation.n_valid != self.n_observations
                or alpha not in levels or self.p_value_method != "two_sided_student_t_hac"
                or evidence.method != "cross_section_hac_adaptive"
                or not adaptive_evidence_matches(evidence, _registered_adaptive_evidence(observation))
                or self.statistic is None
            ):
                return False
            interval_alpha = observation.alpha
            lower, upper, expected = _hac_test_at_alpha(self.statistic, observation, interval_alpha)
            actual = self.p_value
            return (
                isclose(actual, expected, rel_tol=1e-12, abs_tol=0.0)
                and (actual < interval_alpha) == (expected < interval_alpha)
                and (actual > interval_alpha) == (expected > interval_alpha)
                and all((actual <= level) == (expected <= level) for level in levels)
                and isclose(self.interval[0], lower, rel_tol=1e-12, abs_tol=0.0)
                and isclose(self.interval[1], upper, rel_tol=1e-12, abs_tol=0.0)
            )
        return (
            evidence.sample_size == self.n_observations
            and 1 - alpha >= evidence.nominal_coverage and evidence in REGISTERED_CALIBRATIONS
            and horizon == _SCENARIOS[evidence.scenario].horizon
        )

    def _certified_p_value_alphas(
        self, *, _allow_large_sample_alpha001: bool = True,
    ) -> tuple[float, ...] | None:
        use = self.interval_usability
        if use is None or not isinstance(use.calibration_evidence, CalibrationEvidence):
            return None
        evidence = use.calibration_evidence
        levels = _CERTIFIED_HAC_PVALUE_ALPHAS.get(evidence.report_ref)
        if evidence.report_ref == _CS_HAC_LARGE_SAMPLE_REPORT:
            if not _allow_large_sample_alpha001:
                return (_ALPHA,)
            obs = use.adaptive_observation
            if not (
                isinstance(obs, AdaptiveCalibrationObservation)
                and not _adaptive_domain_mismatches(
                    replace(_CS_HAC_LARGE_SAMPLE_ALPHA001_DOMAIN, alpha=_ALPHA),
                    obs,
                )
            ):
                return (_ALPHA,)
        return levels

    def _adjustment_p_value_detail(
        self, *, _allow_large_sample_alpha001: bool = True,
    ) -> tuple[float, bool, tuple[float, ...] | None, float]:
        assert self.p_value is not None and self.interval_usability is not None
        levels = self._certified_p_value_alphas(
            _allow_large_sample_alpha001=_allow_large_sample_alpha001,
        )
        if levels is not None:
            observation = self.interval_usability.adaptive_observation
            assert observation is not None and self.statistic is not None
            # Registered size studies used the 95% interval to evaluate all thresholds.
            _, _, reference_p = _hac_test_at_alpha(self.statistic, observation, _ALPHA)
            effective_p = next((level for level in levels if reference_p <= level), 1.)
            truncated = effective_p in levels and reference_p < effective_p
            return effective_p, truncated, levels, reference_p
        return self.p_value, False, None, self.p_value

    def _p_value_for_adjustment(self) -> float:
        return self._adjustment_p_value_detail()[0]

    def __post_init__(self) -> None:
        _positive_int(self.n_effective, "n_effective", minimum=0)
        if self.interval_usability is not None and not isinstance(self.interval_usability, IntervalUsability):
            raise TypeError("interval_usability must be an IntervalUsability")
        if self.statistic is not None and not np.isfinite(self.statistic):
            raise ValueError("statistic must be finite or None")
        if self.p_value is not None and not 0 <= self.p_value <= 1:
            raise ValueError("p_value must be in [0, 1] or None")
        if self.interval is not None:
            if (not isinstance(self.interval, tuple) or len(self.interval) != 2
                    or not np.isfinite(self.interval).all() or self.interval[0] > self.interval[1]):
                raise ValueError("interval must be a pair of ordered finite bounds")
        if self.p_value is not None or self.interval is not None:
            if self.statistic is None or not self.n_effective:
                raise ValueError("inference requires a statistic and at least one observation")


class AdjustedTrial(NamedTuple):
    """Audit adjustment and gated significance decision."""

    key: TrialKey
    trial: Trial
    adjusted_p_value: float
    significant: bool


@dataclass(frozen=True)
class TrialSignificanceExplanation:
    p_value_for_adjustment: float | None
    p_value_truncated_to_certified_alpha: bool
    certified_p_value_alphas: tuple[float, ...] | None
    significance_reason: str | None


@dataclass(frozen=True)
class TrialSelection:
    best: TrialKey | None
    method: Correction
    alpha: float
    trials: tuple[AdjustedTrial, ...]
    inference_adjusted_p_values: dict[TrialKey, float] = field(default_factory=dict)
    significance_explanations: dict[TrialKey, TrialSignificanceExplanation] = field(default_factory=dict)

    @property
    def attempt_count(self) -> int:
        return len(self.trials)


class TrialLedger:
    """Register the complete candidate family before recording its evaluated trials."""

    def __init__(self, candidates: Iterable[TrialKey]) -> None:
        self._candidates = tuple(candidates)
        if not self._candidates:
            raise ValueError("Register at least one candidate")
        for key in self._candidates:
            if (not isinstance(key, tuple) or len(key) != 2
                    or not isinstance(key[0], str) or not key[0].strip()):
                raise ValueError("Each candidate must be a (factor, horizon) pair")
            _positive_int(key[1], "horizon")
        self._expected = frozenset(self._candidates)
        if len(self._expected) != len(self._candidates):
            raise ValueError("Candidate keys must be unique")
        self._trials: dict[TrialKey, Trial] = {}

    def record(self, key: TrialKey, trial: Trial) -> None:
        if key not in self._expected:
            raise ValueError(f"Unregistered candidate {key!r}")
        if key in self._trials:
            raise ValueError(f"Trial already recorded for {key!r}")
        if not isinstance(trial, Trial):
            raise TypeError("trial must be a Trial")
        self._trials[key] = trial

    @property
    def records(self) -> dict[TrialKey, Trial]:
        """Snapshot recorded attempts, including trials with unavailable inference."""
        return self._trials.copy()

    def select_best(
        self,
        *,
        method: Correction,
        alpha: float = 0.05,
        _pre_alpha001_keys: frozenset[TrialKey] = frozenset(),
    ) -> TrialSelection:
        """Return audit adjustments and select among eligible, significant candidates."""
        if not 0 < alpha < 1:
            raise ValueError("alpha must be in (0, 1)")
        missing = self._expected - self._trials.keys()
        if missing:
            raise ValueError(f"Missing trial records for {sorted(missing)!r}")

        p_values = []
        for key in self._candidates:
            p_value = self._trials[key].p_value
            if p_value is None:
                raise ValueError(f"Missing raw p-value for {key!r}")
            p_values.append(p_value)
        adjusted = adjust_pvalues(p_values, method=method)
        eligible = [
            self._trials[key].inference_eligible(
                horizon=key[1], alpha=alpha, _allow_large_sample_alpha001=key not in _pre_alpha001_keys,
            )
            for key in self._candidates
        ]
        details = [
            self._trials[key]._adjustment_p_value_detail(
                _allow_large_sample_alpha001=key not in _pre_alpha001_keys,
            ) if usable
            else (
                1.,
                False,
                self._trials[key]._certified_p_value_alphas(
                    _allow_large_sample_alpha001=key not in _pre_alpha001_keys,
                ),
                1.,
            )
            for key, usable in zip(self._candidates, eligible, strict=True)
        ]
        # Keep every registered hypothesis in the denominator, without borrowing evidence
        # from the raw p-values of ineligible candidates.
        inference = adjust_pvalues([
            detail[0] if usable else 1.
            for detail, usable in zip(details, eligible, strict=True)
        ], method=method)
        untruncated_inference = (
            adjust_pvalues([
                detail[3] if usable else 1.
                for detail, usable in zip(details, eligible, strict=True)
            ], method=method)
            if any(
                usable and detail[1] and float(q) > alpha
                for detail, usable, q in zip(details, eligible, inference, strict=True)
            )
            else None
        )
        trials = tuple(
            AdjustedTrial(key, self._trials[key], float(p), bool(usable and q <= alpha))
            for key, p, q, usable in zip(self._candidates, adjusted, inference, eligible, strict=True)
        )
        winners = [(p, index) for index, (p, row) in enumerate(zip(p_values, trials, strict=True))
                   if row.significant]
        winner = self._candidates[min(winners)[1]] if winners else None
        inference_adjusted = {
            key: float(q) for key, q, usable in zip(self._candidates, inference, eligible, strict=True) if usable
        }
        explanations: dict[TrialKey, TrialSignificanceExplanation] = {}
        for index, (key, usable, detail, q) in enumerate(
            zip(self._candidates, eligible, details, inference, strict=True)
        ):
            eff_p, truncated, levels, _ = detail
            if not usable:
                explanations[key] = TrialSignificanceExplanation(None, False, levels, "not_inference_eligible")
            elif float(q) <= alpha:
                explanations[key] = TrialSignificanceExplanation(float(eff_p), truncated, levels, None)
            elif truncated and untruncated_inference is not None and float(untruncated_inference[index]) <= alpha:
                explanations[key] = TrialSignificanceExplanation(
                    float(eff_p), True, levels, "certified_alpha_floor_exceeds_family_alpha",
                )
            else:
                explanations[key] = TrialSignificanceExplanation(
                    float(eff_p), truncated, levels, "inference_adjusted_p_value_exceeds_alpha",
                )
        return TrialSelection(winner, method, alpha, trials, inference_adjusted, explanations)


def trial_significance_explanation(
    trial: Trial | None,
    *,
    key: TrialKey,
    selection: TrialSelection | None,
    method: Correction,
    alpha: float,
    reason: str | None = None,
    pending_count: int = 0,
    missing_count: int = 0,
    _allow_large_sample_alpha001: bool = True,
) -> tuple[float | None, bool, list[float] | None, str | None, str | None]:
    """Return structured significance explanation fields and detail for a ledger candidate."""
    if trial is None:
        return None, False, None, "pending_candidates", "candidate has not been evaluated yet"
    if trial.p_value is None:
        levels = trial._certified_p_value_alphas(
            _allow_large_sample_alpha001=_allow_large_sample_alpha001,
        )
        alphas = list(levels) if levels is not None else None
        return None, False, alphas, "raw_p_value_unavailable", f"raw p-value unavailable ({reason or 'raw_p_value_unavailable'})"
    if selection is None:
        levels = trial._certified_p_value_alphas(
            _allow_large_sample_alpha001=_allow_large_sample_alpha001,
        )
        alphas = list(levels) if levels is not None else None
        return (
            None, False, alphas, "pending_candidates",
            f"waiting for family candidates before multiple-testing adjustment "
            f"(pending={pending_count}, missing_p={missing_count})",
        )
    exp = selection.significance_explanations[key]
    p_for_adj = exp.p_value_for_adjustment
    alphas = list(exp.certified_p_value_alphas) if exp.certified_p_value_alphas is not None else None
    sig_reason = exp.significance_reason
    inference_adj_p = selection.inference_adjusted_p_values.get(key)
    if sig_reason is None:
        sig_detail: str | None = None
    elif sig_reason == "not_inference_eligible":
        use = trial.interval_usability
        if use is None:
            sig_detail = "candidate has no interval_usability"
        elif use.calibration_status != "calibrated_pass":
            sig_detail = (
                f"candidate is {use.calibration_status} ({'; '.join(use.calibration_mismatch_reasons)})"
                if use.calibration_mismatch_reasons else f"candidate is {use.calibration_status}"
            )
        elif alphas is not None and alpha not in alphas:
            sig_detail = f"family alpha={alpha:g} is not in certified p-value alphas {alphas}"
        else:
            sig_detail = "candidate failed inference eligibility checks (horizon, interval, or p-value contract)"
    elif sig_reason == "certified_alpha_floor_exceeds_family_alpha":
        assert p_for_adj is not None and inference_adj_p is not None
        sig_detail = (
            f"raw p-value {trial.p_value:.3g} was floored to certified alpha {p_for_adj:g} "
            f"(certified={alphas}); {method}-adjusted {inference_adj_p:.3g} > alpha={alpha:g}"
        )
    else:
        assert p_for_adj is not None and inference_adj_p is not None
        sig_detail = (
            f"{method}-adjusted inference p-value {inference_adj_p:.3g} > alpha={alpha:g} "
            f"(p_value_for_adjustment={p_for_adj:.3g})"
        )
    return p_for_adj, exp.p_value_truncated_to_certified_alpha, alphas, sig_reason, sig_detail
