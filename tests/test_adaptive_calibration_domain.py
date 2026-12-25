"""Frozen adaptive calibration benchmark, applicability and trial binding."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from hashlib import sha256
from itertools import cycle, product
import json
from math import inf, nextafter, sqrt
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from scipy.stats import t

from backtest_and_analysis.evaluation import EvaluationEngine, evaluate_interval_usability
from backtest_and_analysis.evaluation import calibration
from backtest_and_analysis.evaluation.calibration import Trial, TrialLedger
from backtest_and_analysis.evaluation.cross_section import bartlett_hac, evaluate_cross_section, hac_p_value
from backtest_and_analysis.evaluation.time_series import evaluate_time_series
from backtest_and_analysis.evaluation.panel import EvaluationPanel
from backtest_and_analysis.evaluation.types import (
    BOOTSTRAP_V1, BOOTSTRAP_V2, BootstrapInterval, HACInterval, interval_usability_payload,
)
from backtest_and_analysis.time_series.inference import (
    BarTrialFamily, _cross_section_rows, _read_trial_usability, _record_trials, _time_series_rows,
)
from backtest_and_analysis.time_series.artifacts import _json_value
from tools.benchmarks import adaptive_inference_calibration as benchmark


def test_registered_adaptive_calibration_reports_match_frozen_hashes() -> None:
    for domain in calibration.REGISTERED_ADAPTIVE_CALIBRATIONS:
        report = Path(__file__).resolve().parents[1] / domain.report_ref
        assert report.is_file(), f"{domain.domain_id}: missing calibration report {domain.report_ref}"
        assert sha256(report.read_bytes()).hexdigest() == domain.report_sha256, domain.domain_id


@pytest.mark.slow
def test_quick_cli_emits_all_preregistered_cells(tmp_path: Path) -> None:
    output = tmp_path / "quick.json"
    subprocess.run(
        [sys.executable, "-m", "tools.benchmarks.adaptive_inference_calibration", "--quick",
         "--output", str(output), "--workers", "1"],
        check=True, timeout=180,
    )
    report = json.loads(output.read_text())
    assert (report["seed"], report["repetitions"], report["release_passes"]) == (93673, 3, None)
    assert (report["fixed_boot"], report["adaptive_boot"], report["adaptive_min_valid"]) == (19, 19, 18)
    ids = [f"{section}:{i:03d}" for section, count in enumerate((8, 8, 108, 36)) for i in range(count)]
    assert [row["cell_id"] for row in report["coverage"]] == ids
    assert [row["cell_id"] for row in report["multiplicity"]] == [f"4:{i:03d}" for i in range(4)]
    assert [row["n_alternatives"] for row in report["multiplicity"]] == [0, 2, 0, 2]
    for row in report["coverage"]:
        auto = row["adaptive"]
        assert auto["unavailable_count"] == 0
        assert sum(auto["selected_windows"].values()) == 3
        if row["method"] == "hac":
            assert auto["in_domain_count"] == 3
        else:
            assert auto["in_domain_count"] == 0
            assert set(auto["out_of_domain_reasons"]) == {"n_boot", "min_valid_replicates"}


@pytest.mark.slow
def test_s5_quick_cli_preserves_matrix_and_resumes_by_cell(tmp_path: Path) -> None:
    output = tmp_path / "adaptive-calibration-s5-quick.json"
    command = [
        sys.executable, "-m", "tools.benchmarks.adaptive_inference_calibration",
        "--profile", "s5", "--quick", "--output", str(output), "--workers", "2",
    ]
    subprocess.run(command, check=True, timeout=180)
    original = output.read_bytes()
    report = json.loads(original)
    assert (report["benchmark_profile"], report["seed"], report["repetitions"]) == ("s5", 93679, 3)
    assert (report["fixed_boot"], report["adaptive_boot"], report["adaptive_min_valid"]) == (19, 19, 18)
    assert all(report[key] is None for key in ("release_passes", "hac_release_passes", "bootstrap_release_passes"))
    rows = report["coverage"] + report["multiplicity"]
    counts = (8, 8, 54, 18, 4)
    assert [row["cell_id"] for row in rows] == [
        f"{section}:{index:03d}" for section, count in enumerate(counts) for index in range(count)
    ]
    for row in rows:
        assert row["seed_spawn_prefix"] == list(map(int, row["cell_id"].split(":")))
    design_fields = ("n_times", "n_assets", "horizon", "gap")
    assert [tuple(row[field] for field in design_fields) for row in rows[16:70]] == list(
        product((256, 512, 1024), (32, 64), (1, 5, 20), (0, 3, 5))
    )
    assert [tuple(row[field] for field in design_fields) for row in rows[70:88]] == list(
        product((512, 1024), (1,), (1, 5, 20), (0, 3, 5))
    )
    assert [(row["scenario"], row["n_alternatives"]) for row in rows[88:]] == list(
        product(("iid", "combined"), (0, 2))
    )
    for row in rows[88:]:
        auto = row["adaptive"]
        assert auto["in_domain_count"] == 3 and auto["unavailable_families"] == 0
        assert "fwer" in auto["methods"]["bh"]

    with pytest.raises(subprocess.CalledProcessError):
        subprocess.run([*command, "--resume"], check=True, timeout=30, capture_output=True)
    output.unlink()
    checkpoints = output.with_suffix(".cells")
    manifest = checkpoints / "profile.json"
    saved_manifest = manifest.read_bytes()
    manifest.write_text(json.dumps(json.loads(saved_manifest) | {"seed": 93673}))
    mismatch = subprocess.run([*command, "--resume"], timeout=30, capture_output=True, text=True)
    assert mismatch.returncode != 0 and "Checkpoint profile does not match" in mismatch.stderr
    manifest.write_bytes(saved_manifest)
    retained = checkpoints / "0:000.json"
    retained_mtime = retained.stat().st_mtime_ns
    pending = checkpoints / "2:053.json"
    pending.unlink()
    swapped = checkpoints / "2:000.json"
    saved_cell = swapped.read_bytes()
    s4_cell = next(cell for cell in benchmark._matrix() if cell.cell_id == swapped.stem)
    s4_result = benchmark._run_cell(s4_cell, benchmark.QUICK, False)
    assert (s4_result["n_times"], s4_result["n_assets"]) == (128, 16)
    saved_row = json.loads(saved_cell)
    for foreign_cell in (
        s4_result,
        saved_row | {"n_assets": 16},
        saved_row | {"run_fingerprint": "0" * 64},
    ):
        benchmark.write_json(swapped, foreign_cell)
        mismatch = subprocess.run([*command, "--resume"], timeout=60, capture_output=True, text=True)
        assert mismatch.returncode != 0 and "Checkpoint data does not match frozen cell 2:000" in mismatch.stderr
        assert not pending.exists() and not output.exists()
    swapped.write_bytes(saved_cell)
    subprocess.run([*command, "--resume"], check=True, timeout=60)
    assert retained.stat().st_mtime_ns == retained_mtime
    assert output.read_bytes() == original


def test_s5_mixed_family_only_gates_bh_fdr(monkeypatch: pytest.MonkeyPatch) -> None:
    # Two true discoveries and a BH-only false discovery per family.
    for s5 in (False, True):
        p_values = cycle((.001, .001, .02, 1., 1., 1.))
        monkeypatch.setattr(benchmark, "hac_p_value", lambda *_: (next(p_values), "test"))
        row = benchmark._family(
            benchmark.Cell(4, 1, benchmark.CORE[0], n_alternatives=2),
            replace(benchmark.S5_QUICK, seed=42, repetitions=4), s5=s5,
        )
        bh = row["adaptive"]["methods"]["bh"]
        assert bh["fwer"] == 1. and bh["fdr"] == 1 / 3
        assert not bh["fwer_passes"] and bh["fdr_passes"]
        assert row["passes"] is s5


@pytest.mark.parametrize(("failed_section", "gates"), [(4, (False, True)), (3, (True, False))])
def test_s5_release_gate_is_independent_per_method(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failed_section: int, gates: tuple[bool, bool],
) -> None:
    def stub_cell(cell: benchmark.Cell, profile: benchmark.Profile, s5: bool) -> dict:
        assert s5 and profile.seed == 43
        return dict(
            **asdict(cell.design), n_alternatives=cell.n_alternatives,
            cell_id=cell.cell_id, seed_spawn_prefix=[cell.section, cell.index],
            repetitions=profile.repetitions, passes=(cell.section, cell.index) != (failed_section, 0),
        )

    # Exercise report aggregation without drawing from the acceptance seed.
    monkeypatch.setattr(benchmark, "S5_FORMAL", replace(benchmark.S5_FORMAL, seed=43))
    monkeypatch.setattr(benchmark, "ProcessPoolExecutor", ThreadPoolExecutor)
    monkeypatch.setattr(benchmark, "_run_cell", stub_cell)
    report = benchmark.run_benchmark(quick=False, output=tmp_path / "formal.json", workers=2, profile_name="s5")
    assert (report["hac_release_passes"], report["bootstrap_release_passes"]) == gates
    assert report["release_passes"] is False


@pytest.fixture
def evidence_registry(monkeypatch: pytest.MonkeyPatch) -> tuple[calibration.AdaptiveCalibrationDomain, ...]:
    # Fixture observations exercise the gate without asserting any empirical release.
    domains = tuple(replace(
        calibration._candidate_adaptive_domain(
            cross_section=cross_section, scenario="generalized_ar_heteroskedastic", horizon=1, gap=0,
            v2_boot=not cross_section,
        ),
        report_ref="fixture.json", report_sha256="a" * 64, coverage_cell_ids=("2:000" if cross_section else "3:000",),
        covered=475, repetitions=500,
    ) for cross_section in (True, False))
    monkeypatch.setattr(calibration, "REGISTERED_ADAPTIVE_CALIBRATIONS", domains)
    return domains


@pytest.fixture
def hac() -> HACInterval:
    point, variance, df = .4, .01, 12
    width = float(t.isf(.025, df)) * sqrt(variance)
    return HACInterval(
        512, 512, 5, .05, np.array([511, 510, 509, 508, 507]), variance,
        point - width, point + width, None,
        method_version="cs_hac_adaptive_v1", missing_pattern="none",
        calibration_scenario="generalized_ar_heteroskedastic", bandwidth_method="nw94_prewhitened",
        min_lag=4, effective_df=df,
    )


@pytest.fixture
def bootstrap() -> BootstrapInterval:
    return BootstrapInterval(
        512, 5, 0, 1000, 900, 900, .05, -.1, .2, None, n_valid_pairs=512,
        method_version=BOOTSTRAP_V2[0], missing_pattern="none",
        calibration_scenario="generalized_ar_heteroskedastic", block_length_method="ppw2009",
        resample_method="circular_block", interval_method=BOOTSTRAP_V2[-1], min_block_length=5,
        min_pairs_per_replicate=4, effective_blocks=512 / 5, fisher_z_standard_error=.02,
    )


def test_candidate_domains_use_full_audit_observations(evidence_registry, hac, bootstrap) -> None:
    for interval, domain in zip((hac, bootstrap), evidence_registry, strict=True):
        use = evaluate_interval_usability(
            interval, point_estimate=.4, horizon=5, cross_section_sizes=np.full(512, 32),
            ic_method="spearman", intervals_verified=True,
        )
        evidence = use.calibration_evidence
        assert use.calibration_status == "calibrated_pass"
        assert use.verified_horizon == 5 and use.significance_interpretation_usable
        assert evidence.domain_id == domain.domain_id and evidence.report_sha256 == domain.report_sha256
        assert evidence.sample_size == 512 and evidence.window == 5
        assert use.adaptive_observation.n_valid == 512


@pytest.mark.parametrize(("patch", "width", "horizon", "ic_method"), [
    ({"method_version": "cs_hac_adaptive_v2"}, 32, 5, "spearman"),
    ({"bandwidth_method": "fixed"}, 32, 5, "spearman"),
    ({"calibration_scenario": None}, 32, 5, "spearman"),
    ({"grid_size": 127, "n_valid": 127}, 32, 5, "spearman"),
    ({"grid_size": 1025, "n_valid": 1025}, 32, 5, "spearman"),
    ({"n_valid": 89}, 32, 5, "spearman"),
    ({"missing_pattern": "other"}, 32, 5, "spearman"),
    ({"missing_pattern": "periodic_17_3"}, 32, 5, "spearman"),
    ({"effective_df": nextafter(4., 0.)}, 32, 5, "spearman"),
    ({"effective_df": 512}, 32, 5, "spearman"),
    ({"variance": float("nan")}, 32, 5, "spearman"),
    ({"alpha": .04}, 32, 5, "spearman"),
    ({"upper": -1.}, 32, 5, "spearman"),
    ({"min_lag": 3}, 32, 5, "spearman"),
    ({"lag": 3}, 32, 5, "spearman"),
    ({"lag": 128}, 32, 5, "spearman"),
    ({}, 15, 5, "spearman"),
    ({}, 65, 5, "spearman"),
    ({}, None, 5, "spearman"),
    ({}, 32, 2, "spearman"),
    ({}, 32, None, "spearman"),
    ({}, 32, 5, "pearson"),
])
def test_hac_outside_domain_fails_closed(evidence_registry, hac, patch, width, horizon, ic_method) -> None:
    interval = replace(hac, **patch)
    sizes = None if width is None else np.full(interval.grid_size, width)
    use = evaluate_interval_usability(
        interval, point_estimate=.4, horizon=horizon, cross_section_sizes=sizes, ic_method=ic_method,
    )
    assert use.calibration_status == "uncalibrated"
    assert use.calibration_evidence is None and use.verified_horizon is None
    assert not use.significance_interpretation_usable


def test_hac_width_must_be_constant_across_effective_grid(evidence_registry, hac) -> None:
    widths = np.full(hac.grid_size, 32)
    widths[0] = 31
    use = evaluate_interval_usability(
        hac, point_estimate=.4, horizon=5, cross_section_sizes=widths, ic_method="spearman",
    )
    assert use.adaptive_observation.cross_section_width_min == 31
    assert use.adaptive_observation.cross_section_width_max == 32
    assert not use.significance_interpretation_usable


@pytest.mark.parametrize(("patch", "verified"), [
    ({"method_version": BOOTSTRAP_V1[0]}, True),
    ({"fisher_z_standard_error": None}, True),
    ({"fisher_z_standard_error": True}, True),
    ({"fisher_z_standard_error": inf}, True),
    ({"grid_size": 768, "n_valid_pairs": 768, "effective_blocks": 768 / 5}, True),
    ({"resample_method": "moving_block"}, True),
    ({"interval_method": "percentile"}, True),
    ({"n_valid_pairs": None}, True),
    ({"fisher_z_standard_error": 0.}, True),
    ({"effective_blocks": 3.99}, True),
    ({"effective_blocks": 6.}, True),
    ({"block_length": 4, "effective_blocks": 128}, True),
    ({"block_length": 69, "effective_blocks": 512 / 69}, True),
    ({"min_block_length": 4}, True),
    ({"n_boot": 998}, True),
    ({"min_valid_replicates": 899}, True),
    ({"min_valid_replicates": 901}, True),
    ({"valid_replicates": 1001}, True),
    ({"n_boot": 1001}, True),
    ({"min_pairs_per_replicate": 5}, True),
    ({}, False),
])
def test_bootstrap_outside_domain_fails_closed(evidence_registry, bootstrap, patch, verified) -> None:
    use = evaluate_interval_usability(
        replace(bootstrap, **patch), point_estimate=.1, horizon=5,
        ic_method="spearman", intervals_verified=verified,
    )
    assert use.calibration_status == "uncalibrated"
    assert use.calibration_evidence is None and not use.significance_interpretation_usable


def test_generalized_domain_rejects_high_missing_fraction(evidence_registry, hac) -> None:
    size = 135
    valid = np.arange(size) % 17 < 12
    assert 1 - valid.sum() / size < .30
    # A synthetic stricter boundary exercises the independent missing-fraction check.
    domain = replace(evidence_registry[0], max_missing_fraction=.25)
    interval = replace(hac, grid_size=size, n_valid=int(valid.sum()), missing_pattern="periodic_17_5")
    use = evaluate_interval_usability(
        interval, point_estimate=.4, horizon=5, ic_method="spearman",
        cross_section_sizes=np.where(valid, 32, 0),
    )
    assert calibration._adaptive_domain_mismatches(domain, use.adaptive_observation) == ("missing_fraction",)


def test_unregistered_interval_cannot_reuse_fixed_evidence(monkeypatch, hac) -> None:
    monkeypatch.setattr(calibration, "REGISTERED_ADAPTIVE_CALIBRATIONS", ())
    fixed = calibration.REGISTERED_CALIBRATIONS[0]
    forged = replace(hac, lag=0, min_lag=0, calibration_status="calibrated_pass", calibration_evidence=fixed)
    use = evaluate_interval_usability(
        forged, point_estimate=.4, horizon=1, cross_section_sizes=np.full(512, 32), ic_method="spearman",
    )
    assert use.calibration_status == "uncalibrated"
    assert use.calibration_evidence is None and use.adaptive_observation is not None
    p, method = hac_p_value(forged, .4)
    trial = Trial(.4, p, 512, (forged.lower, forged.upper), use, method)
    key = ("factor", 1)
    ledger = TrialLedger([key])
    ledger.record(key, trial)
    result = ledger.select_best(method="holm")
    assert result.best is None and key not in result.inference_adjusted_p_values
    assert result.trials[0].adjusted_p_value == p


@pytest.mark.parametrize(("direction", "offset"), [(d, i) for d in (-1, 1) for i in (-1, 0, 1)])
def test_adaptive_trial_binds_p_value_at_and_around_exact_endpoint(evidence_registry, hac, direction, offset) -> None:
    half = float(t.isf(.025, hac.effective_df)) * sqrt(hac.variance)
    point = direction * (half if not offset else nextafter(half, 0 if offset < 0 else inf))
    interval = replace(hac, lower=point - half, upper=point + half)
    use = evaluate_interval_usability(
        interval, point_estimate=point, horizon=5, cross_section_sizes=np.full(512, 32), ic_method="spearman",
    )
    p, method = hac_p_value(interval, point)
    trial = Trial(point, p, 512, (interval.lower, interval.upper), use, method)
    assert (p > .05, p == .05, p < .05) == (offset < 0, offset == 0, offset > 0)
    assert trial.inference_eligible(horizon=5, alpha=.05)
    if not offset:
        for target in (0., 1.):
            assert not replace(trial, p_value=nextafter(.05, target)).inference_eligible(horizon=5, alpha=.05)


def _v2_hac_row(
    *, horizon: int = 1, legacy: bool = False, grid: tuple[int, int] | None = None, perfect_rank: bool = False,
) -> dict:
    rng = np.random.default_rng(11)
    periods, assets = grid if grid is not None else ((512, 32) if legacy else (128, 16))
    index = pd.MultiIndex.from_product([pd.date_range("2025-01-06", periods=periods, freq="min"), range(assets)])
    x = rng.normal(size=len(index))
    returns = x if perfect_rank else .35 * x + rng.normal(size=len(index))
    panel = EvaluationPanel.from_long(pd.DataFrame({"factor": x, horizon: returns}, index=index))
    stats = EvaluationEngine("cross_sectional").evaluate(
        panel, calibration_scenario="positive_effect" if legacy else "generalized_ar_heteroskedastic",
        hac_lag=0 if legacy else "auto",
    ).splits["full"].statistics
    row, = json.loads(json.dumps(_json_value(_cross_section_rows(stats, "1min")), allow_nan=False))
    return row


@pytest.mark.parametrize("method", ["cs_hac_adaptive_v1", BOOTSTRAP_V2[0]])
def test_empirical_registry_matches_retained_manifest(method):
    domain, = (d for d in calibration.REGISTERED_ADAPTIVE_CALIBRATIONS
               if d.domain_id == f"{method}:generalized_empirical")
    manifest = json.loads((Path(__file__).resolve().parents[1] / domain.report_ref).read_bytes())
    scope = manifest["retained_domain"]
    assert (domain.grid_size_min, domain.grid_size_max) == (scope["T_min"], scope["T_max"])
    assert domain.allow_variable_width == scope["allow_variable_width"]
    assert domain.missing_patterns is None
    if method == "cs_hac_adaptive_v1":
        assert domain.horizons == tuple(scope["horizons"]) == (1, 5)
    else:
        assert domain.horizons is None
    assert domain.max_missing_fraction == scope["max_missing_fraction"]
    assert domain.max_horizon == scope["max_horizon"]
    assert domain.max_horizon_fraction == scope["max_horizon_fraction"]
    assert domain.min_effective_df == scope["min_effective_df"]
    assert domain.min_effective_blocks == scope["min_effective_blocks"]
    assert [domain.alpha] == scope["alphas"]
    retained = [(str(i), row) for i, row in enumerate(manifest["cells"]) if row["retained"]]
    assert domain.coverage_cell_ids == tuple(i for i, _ in retained)
    assert domain.min_n_valid == min(row["min_n_valid"] for _, row in retained)
    assert domain.covered == max((row["covered"] for _, row in retained), key=lambda c: abs(c - 475))
    assert all(row["passes"] for _, row in retained)


# exercise the empirical default through the real estimator and trial gate,
# not only through fabricated applicability observations.
@pytest.mark.parametrize(("size", "h", "effect", "gap_fraction", "min_width", "alpha", "passed"), [
    (15665, 1, .4, .05, 45, .05, True),
    (15665, 5, .4, .05, 45, .05, True),
    (15665, 1, 0., .05, 45, .05, True),
    (15665, 5, 0., .05, 45, .05, True),
    (15665, 2, .4, .05, 45, .05, False),
    (15665, 3, .4, .05, 45, .05, False),
    (15665, 4, .4, .05, 45, .05, False),
    (15665, 20, .4, .05, 45, .05, False),
    (15665, 21, .4, .01, 45, .05, False),
    (15665, 1, .4, .11, 45, .05, False),
    (2047, 1, .4, .05, 45, .05, False),
    (15665, 1, .4, .05, 31, .05, False),
    (15665, 1, .4, .05, 45, .01, False),
    (15665, 1, "cyclic", .05, 45, .05, False),
], ids=["h1-signal", "h5-signal", "h1-null", "h5-null", "h2", "h3", "h4", "h20", "h21",
        "missing", "short-grid", "one-narrow-section", "alpha-01", "low-df"])
def test_french_like_empirical_hac(size, h, effect, gap_fraction, min_width, alpha, passed):
    rng = np.random.default_rng(1938)
    factor, noise = rng.normal(size=(2, size, 49))
    # Cyclic dependence drives the adaptive effective df below the certified floor
    # despite a strong nonzero mean and a small raw P value.
    slope = (.4 + 1.2 * np.cos(np.arange(size) * 2 * np.pi / 5))[:, None] if effect == "cyclic" else effect
    returns = slope * factor + noise
    widths = rng.integers(45, 50, size=size)
    gaps = rng.choice(size, int(size * gap_fraction), replace=False)
    widths[gaps] = 0
    widths[np.flatnonzero(widths)[0]] = min_width
    factor[np.arange(49)[None, :] >= widths[:, None]] = np.nan
    index = pd.MultiIndex.from_product([pd.bdate_range("1960-01-01", periods=size), range(49)])
    panel = EvaluationPanel.from_long(pd.DataFrame({"factor": factor.ravel(), h: returns.ravel()}, index=index))
    result = evaluate_cross_section(panel, frequency="bar", alpha=alpha,
                                    signal_diagnostics=False, return_diagnostics=False).horizons[h]
    interval, point = result.hac, result.ic_summary.mean
    assert interval.reason is None and interval.calibration_scenario is None
    assert interval.missing_pattern == "other" and interval.grid_size == size
    assert interval.n_valid == size - len(gaps)
    assert (interval.effective_df < 98.6773) == (effect == "cyclic")
    np.testing.assert_array_equal(result.ic.counts, widths)
    np.testing.assert_array_equal(np.flatnonzero(~np.isfinite(result.ic.values)), np.sort(gaps))
    use = evaluate_interval_usability(interval, point_estimate=point, horizon=h,
                                      cross_section_sizes=result.ic.counts, ic_method="spearman")
    assert use.calibration_status == ("calibrated_pass" if passed else "uncalibrated")
    assert use.significance_interpretation_usable is passed
    assert use.descriptive_stats_usable
    observation = use.adaptive_observation
    assert observation.scenario == calibration.EMPIRICAL_DEFAULT_SCENARIO
    assert (observation.cross_section_width_min, observation.cross_section_width_max) == (min_width, 49)
    p, method = hac_p_value(interval, point)
    assert method == "two_sided_student_t_hac"
    assert (p < alpha) == bool(effect)  # distinguish raw power from calibration eligibility
    key = ("french-like", h)
    ledger = TrialLedger([key])
    ledger.record(key, Trial(point, p, interval.n_valid, (interval.lower, interval.upper), use, method))
    selection = ledger.select_best(method="holm", alpha=alpha)
    significant = passed and bool(effect)
    assert selection.trials[0].significant is significant
    assert selection.best == (key if significant else None)
    assert (key in selection.inference_adjusted_p_values) is passed
    assert ledger.select_best(method="holm", alpha=.01).trials[0].significant is significant
    assert not ledger.select_best(method="holm", alpha=.005).trials[0].significant


@pytest.mark.parametrize("verified", [True, False])
def test_binance_like_empirical_bootstrap(verified):
    size, h = 512, 21
    rng = np.random.default_rng(1938)
    factor, noise = rng.normal(size=(2, size))
    returns = .4 * factor + noise
    gaps = rng.choice(size, 25, replace=False)
    factor[gaps] = np.nan
    times = pd.date_range("2025-01-01", periods=size, freq="15min")
    index = pd.MultiIndex.from_product([times, ["asset"]])
    panel = EvaluationPanel.from_long(pd.DataFrame({"factor": factor, h: returns}, index=index))
    entry = times.to_numpy()[:, None]
    intervals = {h: (entry, entry + np.timedelta64(h * 15, "m"))}
    result = evaluate_time_series(panel, intervals if verified else None,
                                  all_non_overlapping_phases=False, return_diagnostics=False)
    instrument = result.horizons[h].instruments["asset"]
    interval = instrument.bootstrap
    assert result.intervals_verified is verified
    assert interval.calibration_scenario is None
    assert interval.grid_size == size and interval.n_valid_pairs == size - len(gaps)
    assert interval.missing_pattern == "other"
    if verified:
        assert interval.reason is None
        assert interval.n_boot == 999 and interval.valid_replicates >= 900
    else:
        assert interval.reason == "holding_intervals_unavailable"
        assert interval.n_boot == interval.valid_replicates == 0
    use = evaluate_interval_usability(interval, point_estimate=instrument.ic.values[0],
                                      horizon=h, ic_method="spearman", intervals_verified=result.intervals_verified)
    assert use.calibration_status == ("calibrated_pass" if verified else "uncalibrated")
    assert use.significance_interpretation_usable is verified
    assert use.descriptive_stats_usable
    assert (use.calibration_evidence is not None) is verified
    if verified:
        assert use.adaptive_observation.scenario == calibration.EMPIRICAL_DEFAULT_SCENARIO
        assert interval.effective_blocks >= 5.3333
    # v2 certifies an interval, not a selectable P value.
    assert interval.p_value is None
    assert not Trial(instrument.ic.values[0], None, interval.n_valid_pairs,
                     (interval.lower, interval.upper) if verified else None,
                     use).inference_eligible(horizon=h, alpha=.05)


@pytest.mark.parametrize(("size", "n", "h", "patch", "min_width", "passed"), [
    (4096, 3700, 1, {}, 32, True),
    (4096, 3687, 5, {}, 32, True),
    (15665, 14500, 5, {}, 32, True),
    (10000, 9000, 5, {}, 32, True),
    (2047, 1900, 1, {}, 32, False),
    (4096, 3700, 1, {}, 31, False),
    (10000, 8999, 1, {}, 32, False),
    (4096, 3647, 5, {}, 32, False),
    (4096, 3700, 2, {}, 32, False),
    (4096, 3700, 3, {}, 32, False),
    (4096, 3700, 4, {}, 32, False),
    (15665, 14500, 2, {}, 32, False),
    (4096, 3700, 6, {}, 32, False),
    (15665, 14500, 20, {}, 32, False),
    (15665, 14500, 21, {}, 32, False),
    (4096, 3700, 1, {"effective_df": nextafter(98.6773, 0.)}, 32, False),
    (4096, 3700, 1, {"alpha": .01}, 32, False),
    (4096, 3700, 1, {"calibration_scenario": "typo_unknown"}, 32, False),
    (4096, 3700, 1, {"calibration_scenario": ""}, 32, False),
    (4096, 3700, 1, {"calibration_scenario": "gaps"}, 32, False),
    (4096, 3700, 1, {"missing_pattern": "periodic_17_3"}, 32, False),
    (4096, 3700, 1, {"missing_pattern": "none"}, 32, False),
    (4096, 3700, 1, {"n_valid": 3701}, 32, False),
])
def test_empirical_hac_default_domain(hac, size, n, h, patch, min_width, passed):
    widths = np.full(size, 100)
    widths[1:size - n + 1] = 0
    widths[0] = min_width
    interval = replace(
        hac, **(dict(grid_size=size, n_valid=n, missing_pattern="other", calibration_scenario=None,
                    min_lag=h - 1, lag=h - 1, effective_df=98.6773) | patch),
    )
    half_width = float(t.isf(interval.alpha / 2, interval.effective_df)) * sqrt(interval.variance)
    interval = replace(interval, lower=.4 - half_width, upper=.4 + half_width)
    use = evaluate_interval_usability(
        interval, point_estimate=.4, horizon=h, cross_section_sizes=widths, ic_method="spearman",
    )
    assert use.significance_interpretation_usable is passed
    assert use.calibration_status == ("calibrated_pass" if passed else "uncalibrated")
    if not passed:
        assert use.calibration_evidence is None
        if "effective_df" in patch:
            p, method = hac_p_value(interval, .4)
            assert p < .05
            key = ("low-df", h)
            ledger = TrialLedger([key])
            ledger.record(key, Trial(.4, p, n, (interval.lower, interval.upper), use, method))
            selection = ledger.select_best(method="holm", alpha=.05)
            assert not selection.trials[0].significant and selection.best is None
        return
    assert interval.calibration_scenario is None
    assert use.adaptive_observation.cross_section_width_min == min_width
    assert use.adaptive_observation.cross_section_width_max == 100
    assert use.adaptive_observation.scenario == calibration.EMPIRICAL_DEFAULT_SCENARIO
    p, method = hac_p_value(interval, .4)
    key = ("empirical", h)
    ledger = TrialLedger([key])
    ledger.record(key, Trial(.4, p, n, (interval.lower, interval.upper), use, method))
    assert ledger.select_best(method="holm", alpha=.05).best == key
    assert ledger.select_best(method="holm", alpha=.01).best == key
    assert ledger.select_best(method="holm", alpha=.005).best is None
    row = {"horizon_bars": h, "p_value_method": method}
    raw, declared = asdict(interval), interval_usability_payload(use)
    def read(raw):
        return _read_trial_usability(row, raw, declared, mode="cross_sectional", count=n,
                                     has_bounds=True, point_usable=True)
    assert read(raw) == use
    assert read(raw | {"calibration_scenario": ""}).calibration_status == "uncalibrated"
    assert read({k: v for k, v in raw.items() if k != "calibration_scenario"}).calibration_status == "uncalibrated"
    family = BarTrialFamily([key])
    row.update(ic={"mean": .4, "n_valid": n, "reason": None}, hac=raw,
               p_value=p, interval_usability=declared)
    _record_trials(family, [row], keys=(key,), mode="cross_sectional", window=("full", None))
    assert family.report()["best"] == key


@pytest.mark.parametrize(("family_size", "target_p", "method", "expected_significant", "floored_p"), [
    (1, .008, "holm", True, .01),
    (5, .008, "holm", True, .01),
    (6, .008, "holm", False, .01),
    (6, .008, "bh", False, .01),
    (20, .002, "holm", False, .01),
    (20, .002, "bh", False, .01),
    (2, .02, "holm", False, .05),
])
def test_empirical_hac_rounds_selection_p_value_to_certified_alpha(
    hac, family_size: int, target_p: float, method: str, expected_significant: bool, floored_p: float,
) -> None:
    size, df, variance = 4096, 150.0, 0.01
    widths = np.full(size, 32)
    half_width = float(t.isf(.025, df)) * sqrt(variance)
    base = replace(
        hac, grid_size=size, n_valid=size, lag=0, min_lag=0, pair_counts=np.array([], dtype=int),
        variance=variance, missing_pattern="none", calibration_scenario=None, effective_df=df,
    )

    def make_trial(point: float) -> Trial:
        interval = replace(base, lower=point - half_width, upper=point + half_width)
        use = evaluate_interval_usability(
            interval, point_estimate=point, horizon=1, cross_section_sizes=widths, ic_method="spearman",
        )
        assert use.calibration_status == "calibrated_pass"
        p, p_method = hac_p_value(interval, point)
        return Trial(point, p, size, (interval.lower, interval.upper), use, p_method)

    signal_point = float(t.isf(target_p / 2, df)) * sqrt(variance)
    signal = make_trial(signal_point)
    assert signal.p_value == pytest.approx(target_p, rel=1e-9) and signal.p_value < .05
    keys = [("signal", 1), *((f"null_{i}", 1) for i in range(1, family_size))]
    ledger = TrialLedger(keys)
    ledger.record(keys[0], signal)
    for key in keys[1:]:
        ledger.record(key, make_trial(0.))
    selection = ledger.select_best(method=method, alpha=.05)
    assert selection.trials[0].adjusted_p_value == pytest.approx(min(1., family_size * signal.p_value), rel=1e-12)
    assert selection.trials[0].significant is expected_significant
    assert selection.best == (keys[0] if expected_significant else None)
    assert selection.inference_adjusted_p_values[keys[0]] == pytest.approx(min(1., floored_p * family_size))


@pytest.mark.parametrize(("n", "ratio_rejected"), [(3648, False), (3647, True)])
def test_empirical_hac_discrete_horizon_also_checks_ratio(n: int, ratio_rejected: bool) -> None:
    seq = np.random.default_rng(2003).normal(.2, .1, 4096)
    seq[n:] = np.nan
    interval = bartlett_hac(seq, lag="auto", min_lag=4, calibration_scenario=None)
    use = evaluate_interval_usability(
        interval, point_estimate=float(np.nanmean(seq)), horizon=5,
        cross_section_sizes=np.where(np.isfinite(seq), 32, 0), ic_method="spearman",
    )
    domain, = (d for d in calibration.REGISTERED_ADAPTIVE_CALIBRATIONS
               if d.domain_id == "cs_hac_adaptive_v1:generalized_empirical")
    assert use.calibration_status == "uncalibrated"
    reasons = calibration._adaptive_domain_mismatches(domain, use.adaptive_observation)
    assert ("horizon" in reasons) is ratio_rejected


@pytest.mark.parametrize(("size", "n", "h", "patch", "verified", "passed"), [
    (256, 256, 1, {}, True, True),
    *((17664, 14500, h, {}, True, True) for h in (1, 5, 10, 20, 21, 60)),
    (1000, 800, 1, {}, True, True),
    (255, 255, 1, {}, True, False),
    (256, 255, 1, {}, True, False),
    (1000, 799, 1, {}, True, False),
    (17664, 14500, 61, {}, True, False),
    (1024, 1024, 60, {}, True, False),
    (256, 256, 21, {}, True, False),
    (256, 256, 1, {"effective_blocks": nextafter(5.3333, 0.)}, True, False),
    (256, 256, 1, {}, False, False),
    (256, 256, 1, {"n_boot": 998}, True, False),
    (256, 256, 1, {"valid_replicates": 899}, True, False),
    (256, 256, 1, {"n_boot": 1001}, True, False),
    (256, 256, 1, {"min_pairs_per_replicate": 5}, True, False),
    (256, 256, 1, {"alpha": .01}, True, False),
    (256, 256, 1, {"calibration_scenario": ""}, True, False),
    (256, 256, 1, {"calibration_scenario": "typo_unknown"}, True, False),
])
def test_empirical_bootstrap_default_domain(bootstrap, size, n, h, patch, verified, passed):
    interval = replace(bootstrap, **(dict(
        grid_size=size, n_valid_pairs=n, min_block_length=h, block_length=h, effective_blocks=n / h,
        missing_pattern="none" if size == n else "other", calibration_scenario=None,
    ) | patch))
    use = evaluate_interval_usability(interval, point_estimate=.1, horizon=h,
                                      ic_method="spearman", intervals_verified=verified)
    assert use.calibration_status == ("calibrated_pass" if passed else "uncalibrated")
    assert use.significance_interpretation_usable is passed
    if not passed:
        assert use.calibration_evidence is None
        return
    assert interval.calibration_scenario is None
    assert use.adaptive_observation.scenario == calibration.EMPIRICAL_DEFAULT_SCENARIO
    row = {"horizon_bars": h, "intervals_verified": True, "ic": {"spearman_ic": .1}}
    raw, declared = asdict(interval), interval_usability_payload(use)
    def read(raw):
        return _read_trial_usability(row, raw, declared, mode="time_series", count=n,
                                     has_bounds=True, point_usable=True)
    assert read(raw) == use
    assert read(raw | {"calibration_scenario": ""}).calibration_status == "uncalibrated"
    assert read({k: v for k, v in raw.items() if k != "calibration_scenario"}).calibration_status == "uncalibrated"


def test_empirical_hac_prefix_and_reentry_preserve_grid():
    from backtest_and_analysis.evaluation.kernels import spearman

    size = 4200
    rng = np.random.default_rng(74)
    x, noise = rng.normal(size=(2, size + 100, 64))
    y = .3 * x + noise
    x[:size:19] = np.nan  # entire missing slots, nonperiodic_17
    x[1:size:2, 32:] = np.nan  # exit / reenter the same assets

    def prefix(x, y, stop):
        ic = spearman(x[:stop], y[:stop], axis=1, min_samples=3)
        interval = bartlett_hac(ic.values, lag="auto", min_lag=0)
        sizes = np.where(np.isfinite(ic.values), ic.counts, 0)
        use = evaluate_interval_usability(interval, point_estimate=np.nanmean(ic.values),
                                          horizon=1, cross_section_sizes=sizes, ic_method="spearman")
        return ic, interval, use

    for stop in (4096, size):
        expected, interval, use = prefix(x[:stop], y[:stop], stop)
        altered_x, altered_y = x.copy(), y.copy()
        altered_x[stop:, 1:] = np.nan
        altered_y[stop:] = 1e6
        actual, changed, readback = prefix(altered_x, altered_y, stop)
        np.testing.assert_array_equal(actual.values, expected.values)
        np.testing.assert_array_equal(actual.counts, expected.counts)
        np.testing.assert_array_equal(changed.pair_counts, interval.pair_counts)
        assert changed.grid_size == stop and changed.n_valid == stop - len(range(0, stop, 19))
        assert (changed.lower, changed.upper, changed.effective_df) == (interval.lower, interval.upper, interval.effective_df)
        assert readback == use and use.calibration_status == "calibrated_pass"
        assert use.adaptive_observation.missing_pattern == "other"
        assert (use.adaptive_observation.cross_section_width_min, use.adaptive_observation.cross_section_width_max) == (32, 64)
    x[1, 31] = np.nan
    assert prefix(x, y, size)[2].calibration_status == "uncalibrated"


@pytest.mark.parametrize("stop", [300, 512])
def test_empirical_bootstrap_prefix_keeps_missing_slots(stop):
    from backtest_and_analysis.evaluation.kernels import spearman
    from backtest_and_analysis.evaluation.time_series import _bootstrap_spearman

    x, noise = np.random.default_rng(16).normal(size=(2, 550))
    y = .3 * x + noise
    x[::23] = np.nan

    def prefix(x, y):
        a, b = x[:stop], y[:stop]
        point = spearman(a[:, None], b[:, None], axis=0, min_samples=4)
        interval = _bootstrap_spearman(a, b, np.isfinite(a) & np.isfinite(b),
                                       point=point, min_samples=4)
        use = evaluate_interval_usability(interval, point_estimate=point.values[0], horizon=1,
                                          ic_method="spearman", intervals_verified=True)
        return point.values[0], interval, use

    expected = prefix(x[:stop], y[:stop])
    x[stop:] = np.nan
    y[stop:] = 1e6
    assert prefix(x, y) == expected
    _, interval, use = expected
    assert use.calibration_status == "calibrated_pass"
    assert interval.grid_size == stop and interval.n_valid_pairs == stop - len(range(0, stop, 23))
    assert use.adaptive_observation.missing_pattern == "other"


def test_s5_production_registry_is_bound_to_formal_hac_evidence() -> None:
    report_ref = "backtest_and_analysis/evaluation/calibration_data/cs_hac_adaptive_v1_coverage.json"
    *core, generalized = (
        domain for domain in calibration.REGISTERED_ADAPTIVE_CALIBRATIONS
        if domain.method_version == "cs_hac_adaptive_v1"
        and domain.report_ref == report_ref
    )
    report_bytes = (Path(__file__).resolve().parents[1] / report_ref).read_bytes()
    digest = sha256(report_bytes).hexdigest()
    report = json.loads(report_bytes)
    assert report["manifest_sha256"] == sha256(
        json.dumps({k: v for k, v in report.items() if k != "manifest_sha256"},
                   sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    assert report["source_report_sha256"] == "b56486d13112787bff507143f56bbc82413112d05bc73dac4c79889321242d62"
    assert report["total_cells"] == 88 and report["registered_cells"] == len(report["coverage"]) == 62
    assert report["hac_release_passes"] is True and report["repetitions"] == 500
    rows = {row["cell_id"]: row for row in report["coverage"]}
    assert [domain.scenario for domain in core] == [design.scenario for design in benchmark.CORE]
    assert generalized.scenario == "generalized_ar_heteroskedastic"
    for index, domain in enumerate(core):
        design = benchmark.CORE[index]
        assert domain.coverage_cell_ids == (f"0:{index:03d}",)
        assert domain.grid_size_min == domain.grid_size_max == 512
        assert domain.cross_section_width_min == domain.cross_section_width_max == 32
        assert domain.horizons == (design.horizon,)
        assert domain.min_n_valid == (422 if design.gap else 512)
        assert domain.max_missing_fraction == 1 - domain.min_n_valid / 512
    assert (generalized.grid_size_min, generalized.grid_size_max) == (256, 1024)
    assert (generalized.cross_section_width_min, generalized.cross_section_width_max) == (32, 64)
    assert generalized.min_n_valid == 180 and generalized.max_missing_fraction == .30
    assert generalized.horizons == (1, 5, 20)
    assert generalized.missing_patterns == ("none", "periodic_17_3", "periodic_17_5")
    assert generalized.coverage_cell_ids == tuple(f"2:{index:03d}" for index in range(54))
    assert [domain.covered for domain in (*core, generalized)] == [465, 479, 478, 472, 470, 478, 468, 480, 461]
    for domain in (*core, generalized):
        assert domain.method_version == "cs_hac_adaptive_v1"
        assert domain.min_effective_df == 4.0 and domain.repetitions == report["repetitions"]
        assert domain.report_ref == report_ref
        assert domain.report_sha256 == digest
        support = [rows[cell_id] for cell_id in domain.coverage_cell_ids]
        assert all(row["passes"] is True and row["scenario"] == domain.scenario for row in support)
        weakest = min(support, key=lambda row: (-abs(row["covered"] - 475), row["cell_id"]))
        assert domain.covered == weakest["covered"]
    assert len(calibration.REGISTERED_CALIBRATIONS) == 14


@pytest.mark.parametrize(("grid", "mismatches"), [
    ((256, 32), ()), ((128, 32), ("grid_size", "n_valid")), ((512, 16), ("cross_section_width",)),
])
def test_s5_production_hac_domain_through_v2_and_trial_ledger(grid, mismatches) -> None:
    row = _v2_hac_row(grid=grid)
    use = row["interval_usability"]
    assert row["hac"]["reason"] is None and row["p_value"] < .05
    assert use["adaptive_observation"]["grid_size"] == grid[0]
    assert use["adaptive_observation"]["cross_section_width_min"] == grid[1]
    domain = calibration._candidate_adaptive_domain(
        cross_section=True, scenario="generalized_ar_heteroskedastic", horizon=1, gap=0, s5=True,
    )
    observation = calibration.AdaptiveCalibrationObservation(**use["adaptive_observation"])
    reasons = calibration._adaptive_domain_mismatches(domain, observation)
    assert reasons == mismatches
    eligible = not mismatches
    assert use["calibration_status"] == ("calibrated_pass" if eligible else "uncalibrated")
    assert use["significance_interpretation_usable"] is eligible
    if eligible:
        assert use["calibration_evidence"]["domain_id"] == domain.domain_id
        assert use["calibration_evidence"]["observed_coverage"] == 461 / 500
    else:
        assert use["calibration_evidence"] is None
    key = ("candidate", 1)
    family = BarTrialFamily([key])
    _record_trials(family, [row], keys=(key,), mode="cross_sectional", window=("full", None))
    report = family.report()
    candidate, = report["candidates"]
    assert report["best"] == (key if eligible else None)
    assert candidate["inference_adjusted_p_value"] == (row["p_value"] if eligible else None)


def test_s3_production_registry_is_bound_to_formal_bootstrap_evidence() -> None:
    report_ref = "backtest_and_analysis/evaluation/calibration_data/ts_bootstrap_v2_coverage.json"
    *core, generalized = (
        domain for domain in calibration.REGISTERED_ADAPTIVE_CALIBRATIONS
        if domain.report_ref == report_ref
    )
    assert [domain.scenario for domain in core] == [design.scenario for design in benchmark.CORE]
    assert generalized.scenario == "generalized_ar_heteroskedastic"
    assert generalized.grid_sizes == (512, 1024)
    assert generalized.horizons == (1, 5, 20)
    assert generalized.missing_patterns == ("none", "periodic_17_3", "periodic_17_5")
    assert generalized.coverage_cell_ids == tuple(f"3:{index:03d}" for index in range(18))
    assert all(domain.report_ref == report_ref for domain in (*core, generalized))
    report_bytes = (Path(__file__).resolve().parents[1] / generalized.report_ref).read_bytes()
    digest = sha256(report_bytes).hexdigest()
    report = json.loads(report_bytes)
    assert report["manifest_sha256"] == sha256(
        json.dumps({k: v for k, v in report.items() if k != "manifest_sha256"},
                   sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    assert report["source_report_sha256"] == "f6ffd98efb29cd155589b24cb8396214ddab505d119139ac4a5c5b2b97370dc7"
    assert report["run_fingerprint"] == "52d85917443f9b134e121e636d71be144eb8f5c40960e4080161df04c669ca84"
    assert len(report["coverage"]) == report["registered_cells"] == report["total_cells"] == 26
    assert report["bootstrap_release_passes"] is True and report["repetitions"] == 500
    rows = {row["cell_id"]: row for row in report["coverage"]}
    for index, domain in enumerate(core):
        row = rows[f"1:{index:03d}"]
        assert domain.coverage_cell_ids == (row["cell_id"],)
        assert domain.grid_size_min == domain.grid_size_max == row["n_times"]
        assert domain.horizons == (row["horizon"],)
        assert domain.missing_patterns == (("none" if row["gap"] == 0 else f"periodic_17_{row['gap']}"),)
    for domain in (*core, generalized):
        assert domain.report_sha256 == digest and domain.repetitions == report["repetitions"]
        support = [rows[cell_id] for cell_id in domain.coverage_cell_ids]
        assert all(row["passes"] is True and row["scenario"] == domain.scenario for row in support)
        weakest = min(support, key=lambda row: (-abs(row["covered"] - 475), row["cell_id"]))
        assert domain.covered == weakest["covered"]
    assert not any(domain.method_version == BOOTSTRAP_V1[0] for domain in calibration.REGISTERED_ADAPTIVE_CALIBRATIONS)


@pytest.mark.parametrize("size", [128, 256, 512, 768, 1024])
def test_v2_production_bootstrap_domain_on_verified_grid(size: int) -> None:
    x, noise = np.random.default_rng(64).normal(size=(2, size))
    dates = pd.date_range("2025-01-06", periods=size, freq="D")
    index = pd.MultiIndex.from_product([dates, ["A"]], names=["datetime", "asset"])
    panel = EvaluationPanel.from_long(pd.DataFrame({"factor": x, "5D": .35 * x + noise}, index=index))
    entries = dates.to_numpy()[:, None]
    scenario = "generalized_ar_heteroskedastic"
    result = EvaluationEngine("time_series", "daily").evaluate(
        panel, entry_timestamps={5: entries}, exit_timestamps={5: entries + np.timedelta64(5, "D")},
        calibration_scenario=scenario,
    ).splits["full"].statistics
    row, = json.loads(json.dumps(_json_value(_time_series_rows(result, "A", "1D")), allow_nan=False))
    raw = row["bootstrap"]
    assert raw["reason"] is None and raw["n_valid_pairs"] == size
    declared = row["interval_usability"]

    def read(interval, usability):
        return _read_trial_usability(
            row, interval, usability, mode="time_series", count=size, has_bounds=True, point_usable=True,
        )

    eligible = size in (512, 1024)
    use = read(raw, declared)
    assert use.calibration_status == ("calibrated_pass" if eligible else "uncalibrated")
    assert use.significance_interpretation_usable is eligible
    assert use.verified_horizon == (5 if eligible else None)
    if eligible:
        assert use.calibration_evidence.domain_id == f"{BOOTSTRAP_V2[0]}:{scenario}"
        assert use.calibration_evidence.observed_coverage == 462 / 500
        for changed in (
            raw | {"fisher_z_standard_error": raw["fisher_z_standard_error"] * 2},
            {key: value for key, value in raw.items() if key != "min_pairs_per_replicate"},
        ):
            assert read(changed, declared).calibration_status == "uncalibrated"
        for changes in ({"min_pairs_per_replicate": 5}, {"missing_pattern": "other"}):
            outside = replace(BootstrapInterval(**raw), **changes)
            outside_use = evaluate_interval_usability(
                outside, point_estimate=row["ic"]["spearman_ic"], horizon=5,
                ic_method="spearman", intervals_verified=True,
            )
            assert outside_use.calibration_status == "uncalibrated"
            assert read(asdict(outside), interval_usability_payload(outside_use)).calibration_status == "uncalibrated"

    key = ("candidate", 5)
    family = BarTrialFamily([key])
    _record_trials(family, [row], keys=(key,), mode="time_series", window=("full", None))
    assert family.report()["best"] is None
    trial = Trial(row["ic"]["spearman_ic"], None, size, (raw["lower"], raw["upper"]), use)
    ledger = TrialLedger([key])
    ledger.record(key, trial)
    with pytest.raises(ValueError, match="Missing raw p-value"):
        ledger.select_best(method="holm")


def test_v2_evidence_round_trip_selects_and_rejects_tampering(evidence_registry) -> None:
    row = _v2_hac_row()
    assert row["interval_usability"]["calibration_status"] == "calibrated_pass"
    keys = (("matching", 1), ("wrong_sha", 1), ("wrong_p", 1), ("fixed_p_method", 1), ("wrong_variance", 1))
    family = BarTrialFamily(keys)
    for key in keys:
        candidate = json.loads(json.dumps(row))
        use = candidate["interval_usability"]
        if key[0] == "wrong_sha":
            use["calibration_evidence"]["report_sha256"] = "b" * 64
        if key[0] == "wrong_p":
            candidate["p_value"] /= 2
        if key[0] == "fixed_p_method":
            candidate["p_value_method"] = "two_sided_normal_hac"
        if key[0] == "wrong_variance":
            use["adaptive_observation"]["hac_variance"] *= 2
        _record_trials(family, [candidate], keys=(key,), mode="cross_sectional", window=("full", None))
    report = family.report()
    assert report["best"] == keys[0]
    assert report["candidates"][0]["interval_usability"] == row["interval_usability"]
    assert [c["significant"] for c in report["candidates"]] == [True, False, False, False, False]
    assert all(c["inference_adjusted_p_value"] is None for c in report["candidates"][1:])


@pytest.mark.parametrize(("section", "field", "value"), [
    ("hac", "method_version", "unknown"),
    ("hac", "calibration_scenario", "iid"),
    ("hac", "grid_size", 129),
    ("hac", "n_valid", 127),
    ("hac", "lag", -1),
    ("hac", "min_lag", 1),
    ("hac", "variance", 1.),
    ("hac", "variance", None),
    ("hac", "effective_df", 3.),
    ("hac", "alpha", .1),
    ("hac", "missing_pattern", "periodic_17_3"),
    ("hac", "bandwidth_method", "fixed"),
    ("hac", "reason", "variance_unavailable"),
    ("ic", "n_valid", 127),
])
def test_v2_hac_conflicting_fields_disqualify_candidate(evidence_registry, section, field, value) -> None:
    row = _v2_hac_row()
    assert row["interval_usability"]["calibration_status"] == "calibrated_pass"
    suspect = json.loads(json.dumps(row))
    assert suspect[section][field] != value
    suspect[section][field] = value
    suspect_key, valid_key = ("suspect", 1), ("valid", 1)
    family = BarTrialFamily([suspect_key, valid_key])
    for key, candidate in ((suspect_key, suspect), (valid_key, row)):
        _record_trials(family, [candidate], keys=(key,), mode="cross_sectional", window=("full", None))

    report = family.report()
    assert report["best"] == valid_key
    rejected, accepted = report["candidates"]
    assert rejected["p_value"] == row["p_value"]
    assert rejected["statistic"] == row["ic"]["mean"]
    assert rejected["interval_usability"]["descriptive_stats_usable"]
    assert rejected["interval_usability"]["calibration_status"] == "uncalibrated"
    assert rejected["inference_adjusted_p_value"] is None
    assert accepted["inference_adjusted_p_value"] == 2 * row["p_value"]


@pytest.mark.parametrize(("section", "field"), [("hac", "effective_df"), ("adaptive_observation", "n_valid")])
def test_v2_missing_hac_field_clears_calibration_claim(evidence_registry, section, field) -> None:
    row = _v2_hac_row()
    assert row["interval_usability"]["calibration_status"] == "calibrated_pass"
    payload = row["hac"] if section == "hac" else row["interval_usability"][section]
    del payload[field]
    key = ("missing", 1)
    family = BarTrialFamily([key])
    _record_trials(family, [row], keys=(key,), mode="cross_sectional", window=("full", None))
    report = family.report()
    candidate, = report["candidates"]
    assert report["selection_complete"] and report["best"] is None
    assert candidate["interval_usability"]["calibration_status"] == "uncalibrated"
    assert candidate["interval_usability"]["descriptive_stats_usable"]
    assert candidate["inference_adjusted_p_value"] is None


@pytest.mark.parametrize(("path", "replacement"), [
    (("interval_usability", "calibration_evidence", "report_ref"), None),
    (("interval_usability", "calibration_evidence", "report_sha256"), None),
    (("interval_usability", "calibration_evidence"), None),
    (("hac", "lower"), None),
    (("hac", "upper"), None),
    (("hac", "reason"), None),
    (("interval_usability", "calibration_status"), None),
    (("interval_usability", "reason"), None),
    (("interval_usability", "significance_interpretation_usable"), None),
    (("interval_usability", "descriptive_stats_usable"), None),
    (("interval_usability", "verified_horizon"), None),
    (("interval_usability", "verified_horizon"), 2),
    (("interval_usability", "verified_horizon"), True),
    pytest.param(("horizon_bars",), True, id="boolean-row-horizon"),
    pytest.param(("horizon_bars",), 1.0, id="float-row-horizon"),
    (("interval_usability",), None),
])
def test_v2_incomplete_production_evidence_preserves_family(path: tuple[str, ...], replacement: int | float | None) -> None:
    complete = _v2_hac_row(grid=(256, 32))
    assert complete["interval_usability"]["calibration_status"] == "calibrated_pass"
    incomplete = json.loads(json.dumps(complete))
    target = incomplete
    for part in path[:-1]:
        target = target[part]
    if replacement is None:
        del target[path[-1]]
    else:
        target[path[-1]] = replacement
    bad_key, good_key = ("incomplete", 1), ("complete", 1)
    family = BarTrialFamily([bad_key, good_key])
    for key, row in ((bad_key, incomplete), (good_key, complete)):
        _record_trials(family, [row], keys=(key,), mode="cross_sectional", window=("full", None))

    report = family.report()
    assert report["selection_complete"] and report["attempt_count"] == 2
    assert report["best"] == good_key
    rejected, accepted = report["candidates"]
    assert rejected["statistic"] == complete["ic"]["mean"]
    assert rejected["n_observations"] == complete["ic"]["n_valid"]
    assert rejected["p_value"] == complete["p_value"]
    assert rejected["inference_adjusted_p_value"] is None and not rejected["significant"]
    use = rejected["interval_usability"]
    assert use["descriptive_stats_usable"]
    assert use["calibration_status"] == "uncalibrated" and use["calibration_evidence"] is None
    assert not use["significance_interpretation_usable"] and use["verified_horizon"] is None
    assert accepted["inference_adjusted_p_value"] == 2 * complete["p_value"] and accepted["significant"]


def test_v2_missing_declaration_preserves_zero_std_ic_mean() -> None:
    row = _v2_hac_row(grid=(256, 32), perfect_rank=True)
    ic = row["ic"]
    assert (ic["mean"], ic["n_valid"], ic["icir"], ic["reason"]) == (1.0, 256, None, "zero_ic_std")
    assert row["interval_usability"]["descriptive_stats_usable"]
    del row["interval_usability"]

    key = ("zero-std", 1)
    family = BarTrialFamily([key])
    _record_trials(family, [row], keys=(key,), mode="cross_sectional", window=("full", None))
    report = family.report()
    candidate, = report["candidates"]
    assert candidate["statistic"] == 1.0 and candidate["n_observations"] == 256
    use = candidate["interval_usability"]
    assert use["descriptive_stats_usable"] and use["calibration_status"] == "uncalibrated"
    assert not use["significance_interpretation_usable"] and report["best"] is None


@pytest.mark.parametrize("damage", ["missing_df", "zero_ic_count"])
def test_v2_incomplete_observation_preserves_family_with_legacy_report(damage: str) -> None:
    incomplete = _v2_hac_row(horizon=5)
    use = incomplete["interval_usability"]
    assert use["calibration_status"] == "uncalibrated"
    count = incomplete["hac"]["n_valid"]
    assert count == use["adaptive_observation"]["n_valid"] == incomplete["ic"]["n_valid"] == 128
    if damage == "missing_df":
        del use["adaptive_observation"]["effective_df"]
    else:
        incomplete["ic"]["n_valid"] = 0

    legacy = _v2_hac_row(legacy=True)
    del legacy["interval_usability"]["adaptive_observation"]
    for field in ("method_version", "calibration_scenario", "bandwidth_method", "min_lag",
                  "missing_pattern", "effective_df", "prewhitening_ar1", "critical_value"):
        del legacy["hac"][field]
    del legacy["p_value_method"]
    assert legacy["interval_usability"]["calibration_status"] == "calibrated_pass"

    incomplete_key, legacy_key = ("incomplete", 5), ("legacy", 1)
    keys = (incomplete_key, legacy_key)
    family = BarTrialFamily(keys)
    _record_trials(family, [incomplete, legacy], keys=keys, mode="cross_sectional", window=("full", None))

    report = family.report()
    assert report["selection_complete"] and report["attempt_count"] == 2
    assert report["pending_candidates"] == []
    assert report["best"] == legacy_key
    rejected, accepted = report["candidates"]
    assert rejected["p_value"] == incomplete["p_value"]
    assert rejected["statistic"] == incomplete["ic"]["mean"]
    assert rejected["n_observations"] == count
    assert rejected["interval_usability"]["descriptive_stats_usable"]
    assert rejected["interval_usability"]["calibration_status"] == "uncalibrated"
    assert rejected["interval_usability"]["adaptive_observation"] is None
    assert rejected["inference_adjusted_p_value"] is None
    assert accepted["inference_adjusted_p_value"] == 2 * legacy["p_value"]


@pytest.mark.parametrize("field", ["cross_section_width_min", "cross_section_width_max"])
def test_v2_null_hac_width_clears_calibration_claim(evidence_registry, field: str) -> None:
    row = _v2_hac_row()
    use = row["interval_usability"]
    assert use["calibration_status"] == "calibrated_pass"
    assert use["adaptive_observation"][field] == 16
    use["adaptive_observation"][field] = None

    key = ("incomplete_width", 1)
    family = BarTrialFamily([key])
    _record_trials(family, [row], keys=(key,), mode="cross_sectional", window=("full", None))
    report = family.report()
    candidate, = report["candidates"]
    assert report["selection_complete"] and report["attempt_count"] == 1
    assert candidate["p_value"] == row["p_value"]
    assert candidate["statistic"] == row["ic"]["mean"]
    assert candidate["n_observations"] == row["ic"]["n_valid"]
    assert candidate["inference_adjusted_p_value"] is None and report["best"] is None
    readback = candidate["interval_usability"]
    assert readback["descriptive_stats_usable"]
    assert readback["calibration_status"] == "uncalibrated"
    assert readback["calibration_evidence"] is None
    assert not readback["significance_interpretation_usable"]


def test_time_series_interval_pass_does_not_supply_a_trial_p_value(evidence_registry, bootstrap) -> None:
    use = evaluate_interval_usability(
        bootstrap, point_estimate=.1, horizon=5, ic_method="spearman", intervals_verified=True,
    )
    assert use.significance_interpretation_usable
    assert not Trial(.1, None, 512, (-.1, .2), use).inference_eligible(horizon=5, alpha=.05)


def test_bootstrap_read_requires_exact_v2_observation_and_evidence(evidence_registry, bootstrap):
    use = evaluate_interval_usability(
        bootstrap, point_estimate=.1, horizon=5, ic_method="spearman", intervals_verified=True,
    )
    raw_use = interval_usability_payload(use)
    interval = asdict(bootstrap)
    row = {"horizon_bars": 5, "intervals_verified": True,
           "ic": {"sample_count": 512, "spearman_ic": .1, "reason": None}}

    def read(row, interval, payload):
        return _read_trial_usability(
            row, interval, payload, mode="time_series", count=row["ic"]["sample_count"],
            has_bounds=True, point_usable=True,
        )

    assert read(row, interval, raw_use) == use
    for field in (
        "method_version", "block_length_method", "resample_method", "interval_method", "calibration_scenario",
        "grid_size", "n_valid_pairs", "block_length", "min_block_length", "min_pairs_per_replicate",
        "n_boot", "min_valid_replicates", "valid_replicates", "alpha", "effective_blocks", "missing_pattern",
        "fisher_z_standard_error", "reason",
    ):
        incomplete = {key: value for key, value in interval.items() if key != field}
        assert read(row, incomplete, raw_use).calibration_status == "uncalibrated"
    for changed_row, changed_interval, changed_use in (
        (row | {"intervals_verified": 1}, interval, raw_use),
        (row | {"horizon_bars": 5.0}, interval, raw_use),
        (row, interval | {"grid_size": 512.0}, raw_use),
        (row, interval | {"min_block_length": True}, raw_use),
        (row, interval | {"alpha": np.nan}, raw_use),
        (row, interval | {"fisher_z_standard_error": .03}, raw_use),
        (row, interval | {"lower": -1.01}, raw_use),
        (row, interval, raw_use | {"adaptive_observation": None}),
        (row, interval, raw_use | {"calibration_evidence": raw_use["calibration_evidence"] | {"report_sha256": "b" * 64}}),
        (row, interval, raw_use | {"adaptive_observation": raw_use["adaptive_observation"] | {"n_valid": 512.0}}),
        (row, interval, raw_use | {"significance_interpretation_usable": False}),
    ):
        downgraded = read(changed_row, changed_interval, changed_use)
        assert downgraded.calibration_status == "uncalibrated"
        assert downgraded.calibration_evidence is downgraded.verified_horizon is None
        assert downgraded.descriptive_stats_usable and not downgraded.significance_interpretation_usable
    assert use.adaptive_observation.fisher_z_standard_error == .02


@pytest.mark.parametrize(("recorded_count", "corroborated"), [(0, True), (512.0, True), (511, True), (0, False)])
def test_trial_family_reads_conflicting_bootstrap_sample_count(
    evidence_registry, bootstrap, recorded_count, corroborated,
):
    keys = (("candidate", 1), ("candidate", 5))
    rows = []
    for _, horizon in keys:
        interval = replace(bootstrap, min_block_length=horizon)
        use = evaluate_interval_usability(
            interval, point_estimate=.1, horizon=horizon, ic_method="spearman", intervals_verified=True,
        )
        assert use.calibration_status == "calibrated_pass"
        rows.append({
            "horizon_bars": horizon, "intervals_verified": True, "bootstrap": asdict(interval),
            "ic": {"sample_count": 512 if horizon == 1 else recorded_count, "spearman_ic": .1, "reason": None},
            "interval_usability": interval_usability_payload(use),
        })
    if not corroborated:
        rows[1]["interval_usability"]["adaptive_observation"]["n_valid"] = 510
    family = BarTrialFamily(keys)
    _record_trials(family, rows, keys=keys, mode="time_series", window=("full", None))
    valid, conflicted = family.report()["candidates"]
    assert valid["interval_usability"]["calibration_status"] == "calibrated_pass"
    assert valid["n_observations"] == 512 and valid["interval"] == (-.1, .2)
    assert conflicted["n_observations"] == (512 if corroborated else 0)
    assert conflicted["statistic"] == .1 and conflicted["reason"] == "inconsistent_sample_count"
    assert conflicted["interval"] is None
    use = conflicted["interval_usability"]
    assert use["descriptive_stats_usable"] is True and use["calibration_status"] == "uncalibrated"
    assert use["significance_interpretation_usable"] is False
    assert use["calibration_evidence"] is use["verified_horizon"] is None


@pytest.mark.slow
@pytest.mark.parametrize(
    "corruption", ["zero_coverage", "fixed_zero_coverage", "in_domain", "budget_reasons", "valid_fraction"],
)
def test_v2_quick_cli_resume_rejects_impossible_counts(tmp_path, monkeypatch, corruption):
    output = tmp_path / "quick.json"
    monkeypatch.setenv("QUANTATION_CODE_VERSION", "a" * 40)
    monkeypatch.setattr(benchmark, "ProcessPoolExecutor", ThreadPoolExecutor)
    benchmark.run_benchmark(quick=True, output=output, workers=2, profile_name="v2_boot")
    checkpoints = output.with_suffix(".cells")
    path = checkpoints / "1:000.json"
    pending = checkpoints / "3:017.json"
    pending.unlink()
    row = json.loads(path.read_text())
    adaptive = row["adaptive"]
    if corruption in ("zero_coverage", "fixed_zero_coverage"):
        estimate = adaptive if corruption == "zero_coverage" else row["fixed"][0]
        assert estimate["unavailable_count"] == 0
        estimate["rejects_zero"] = (estimate["rejects_zero"] + 1) % 4
    elif corruption == "in_domain":
        adaptive.update(in_domain_count=3, in_domain_covered=adaptive["covered"], out_of_domain_count=0,
                        domain_passes=True, out_of_domain_reasons={})
    elif corruption == "budget_reasons":
        adaptive["out_of_domain_reasons"].pop("n_boot")
    else:
        adaptive["out_of_domain_reasons"]["valid_fraction"] = row["repetitions"]
    benchmark.write_json(path, row)
    result = subprocess.run(
        [sys.executable, "-m", "tools.benchmarks.adaptive_inference_calibration", "--profile", "v2_boot",
         "--quick", "--resume", "--output", str(output), "--workers", "1"],
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode != 0 and "does not match frozen cell 1:000" in result.stderr
    assert not pending.exists() and not output.exists()


def test_v2_cli_writes_report_to_symlink_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = tmp_path.resolve()
    report_path = Path("reports/quick.json")
    target = repo / report_path
    alias = repo / "alias.json"
    alias.symlink_to(report_path)
    monkeypatch.chdir(repo)
    monkeypatch.setattr(benchmark, "REPO_ROOT", repo)
    monkeypatch.setattr(benchmark, "_matrix", lambda **_: [])
    monkeypatch.setenv("QUANTATION_CODE_VERSION", "a" * 40)
    monkeypatch.setattr(sys, "argv", ["benchmark", "--profile", "v2_boot", "--quick", "--output", alias.name])

    benchmark.main()

    assert alias.is_symlink() and alias.resolve() == target
    assert target.is_file()
    report = json.loads(target.read_text())
    checkpoint = json.loads((target.with_suffix(".cells") / "profile.json").read_text())
    assert report["output"] == checkpoint["output"] == report_path.as_posix()


@pytest.mark.parametrize("absolute", [False, True], ids=["relative", "absolute"])
def test_v2_repo_output_is_normalized_and_resumes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, absolute: bool,
) -> None:
    repo = tmp_path.resolve()
    cwd = repo / "work"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    monkeypatch.setattr(benchmark, "REPO_ROOT", repo)
    monkeypatch.setenv("QUANTATION_CODE_VERSION", "a" * 40)
    monkeypatch.setattr(benchmark, "ProcessPoolExecutor", ThreadPoolExecutor)
    report_path = Path("reports/quick.json")
    relative_output = Path("..") / report_path
    absolute_output = repo / report_path
    output, resume_output = (absolute_output, relative_output) if absolute else (relative_output, absolute_output)
    options = dict(quick=True, workers=2, profile_name="v2_boot")

    report = benchmark.run_benchmark(output=output, **options)
    manifest = absolute_output.with_suffix(".cells") / "profile.json"
    assert json.loads(manifest.read_text())["output"] == report["output"] == report_path.as_posix()
    assert benchmark.run_benchmark(output=resume_output, resume=True, **options) == report


def test_v2_quick_profile_checkpoint_binds_matrix_and_budget(tmp_path, monkeypatch):
    output = tmp_path / "quick.json"
    monkeypatch.setenv("QUANTATION_CODE_VERSION", "a" * 40)
    monkeypatch.setattr(benchmark, "ProcessPoolExecutor", ThreadPoolExecutor)
    options = dict(quick=True, output=output, workers=2, profile_name="v2_boot")
    report = benchmark.run_benchmark(**options)
    assert report["release_passes"] is report["bootstrap_release_passes"] is None
    assert report["multiplicity"] == []
    rows = report["coverage"]
    assert [row["cell_id"] for row in rows] == [
        *(f"1:{i:03}" for i in range(8)), *(f"3:{i:03}" for i in range(18)),
    ]
    assert [tuple(row[key] for key in ("n_times", "horizon", "gap")) for row in rows[8:]] == list(
        product((512, 1024), (1, 5, 20), (0, 3, 5))
    )
    assert all(row["passes"] is None and row["n_assets"] == 1 for row in rows)
    assert all(row["adaptive"]["unavailable_count"] == 0 for row in rows)
    assert all(row["adaptive"]["out_of_domain_reasons"] == {"n_boot": 3, "min_valid_replicates": 3} for row in rows)
    assert [[r["window"] for r in row["fixed"]] for row in rows[:8]] == [
        [1], [1, 17], [5, 17], [1], [1], [17], [1], [1],
    ]
    checkpoints = output.with_suffix(".cells")
    manifest = checkpoints / "profile.json"
    metadata = json.loads(manifest.read_text())
    fingerprint = sha256(json.dumps(metadata, sort_keys=True).encode("utf-8")).hexdigest()
    assert report["run_fingerprint"] == fingerprint
    assert metadata["output"] == report["output"] == str(output.resolve())
    assert metadata["source_revision"] == "a" * 40
    assert (metadata["seed"], metadata["repetitions"], metadata["adaptive_boot"],
            metadata["adaptive_min_valid"], metadata["fixed_boot"], metadata["fixed_min_valid"]) == (
        1538543278954444760, 3, 19, 18, 19, 19,
    )
    with pytest.raises(FileExistsError):
        benchmark.run_benchmark(**options)
    cell = checkpoints / "1:000.json"
    saved = json.loads(cell.read_text())
    other = checkpoints / "3:017.json"
    other.unlink()
    for patch in (
        {"run_fingerprint": "b" * 64}, {"seed_spawn_prefix": [1, 1]}, {"n_assets": True}, {"passes": False},
        {"adaptive_boot": 20}, {"adaptive": saved["adaptive"] | {"covered": True}},
        {"adaptive": saved["adaptive"] | {"in_domain_covered": 4}},
    ):
        benchmark.write_json(cell, saved | patch)
        with pytest.raises(ValueError, match="does not match frozen cell"):
            benchmark.run_benchmark(**options, resume=True)
        assert not other.exists()
    cell.write_text("{")
    with pytest.raises(ValueError, match="does not match frozen cell"):
        benchmark.run_benchmark(**options, resume=True)
    benchmark.write_json(cell, saved)
    foreign = checkpoints / "0:000.json"
    benchmark.write_json(foreign, saved)
    with pytest.raises(ValueError, match="outside the frozen matrix"):
        benchmark.run_benchmark(**options, resume=True)
    foreign.unlink()
    benchmark.write_json(manifest, metadata | {"source_revision": "b" * 40})
    with pytest.raises(ValueError, match="Checkpoint profile does not match"):
        benchmark.run_benchmark(**options, resume=True)
    benchmark.write_json(manifest, metadata)
    mtime = cell.stat().st_mtime_ns
    assert benchmark.run_benchmark(**options, resume=True) == report
    assert cell.stat().st_mtime_ns == mtime and other.is_file()
    benchmark.write_json(output, report)
    with pytest.raises(FileExistsError):
        benchmark.run_benchmark(**options, resume=True)


def test_sanitized_manifest_preserves_historical_hac_evidence() -> None:
    from dataclasses import asdict
    import numpy as np
    from backtest_and_analysis.evaluation.calibration import evaluate_interval_usability
    from backtest_and_analysis.evaluation.cross_section import bartlett_hac
    from backtest_and_analysis.evaluation.types import interval_usability_payload
    from backtest_and_analysis.time_series.inference import _read_trial_usability
    from backtest_and_analysis.bar_evaluation.interval_validation import _usability

    x = np.random.default_rng(1931).normal(.2, .1, 4096)
    interval = bartlett_hac(x, lag="auto", min_lag=0, calibration_scenario=None)
    use = evaluate_interval_usability(
        interval, point_estimate=float(x.mean()), horizon=1,
        cross_section_sizes=np.full(x.size, 45), ic_method="spearman")
    assert use.calibration_status == "calibrated_pass"
    payload = interval_usability_payload(use)
    payload["calibration_evidence"]["report_sha256"] = (
        "ee6d4bb87ff1e2b555e1ac5ca27dc09dee884736a15a54c20b1f3e826115db04")
    replay = _read_trial_usability({"horizon_bars": 1}, asdict(interval), payload,
                                 mode="cross_sectional", count=4096,
                                 has_bounds=True, point_usable=True)
    assert replay.calibration_status == "calibrated_pass"
    assert replay.significance_interpretation_usable is True
    assert _usability(payload, "metrics.hac", 1).calibration_status == "calibrated_pass"


@pytest.mark.parametrize(("mode", "old_sha", "new_sha", "swapped_sha"), [
    (
        "cross_sectional",
        "ee6d4bb87ff1e2b555e1ac5ca27dc09dee884736a15a54c20b1f3e826115db04",
        "2dd909b6b467fb41d66c0389c3df32f3df7ec00a4efaeaa00da239d04e0d7fe7",
        "9435d5ca2ceb0f2f58b4861272021fa035f689755b7ff61fa32139e1c995c1d5",
    ),
    (
        "time_series",
        "9435d5ca2ceb0f2f58b4861272021fa035f689755b7ff61fa32139e1c995c1d5",
        "c58dc36288241cafc415518a7b2142623245c259e56a0ad316c3ac68ae171beb",
        "ee6d4bb87ff1e2b555e1ac5ca27dc09dee884736a15a54c20b1f3e826115db04",
    ),
], ids=["hac-n2018", "bootstrap-n2018"])
def test_sanitized_manifest_historical_sha_compat_and_rejection(mode, old_sha, new_sha, swapped_sha) -> None:
    from backtest_and_analysis.evaluation.kernels import spearman
    from backtest_and_analysis.evaluation.time_series import _bootstrap_spearman
    from backtest_and_analysis.bar_evaluation.interval_validation import _usability
    from backtest_and_analysis.bar_evaluation.schema import BarEvaluationIntegrityError

    rng = np.random.default_rng(1938)
    if mode == "cross_sectional":
        ics = rng.normal(.2, .1, 4096)
        point = float(ics.mean())
        interval = bartlett_hac(ics, lag="auto", min_lag=0, calibration_scenario=None)
        use = evaluate_interval_usability(
            interval, point_estimate=point, horizon=1,
            cross_section_sizes=np.full(ics.size, 45), ic_method="spearman",
        )
        row = {"horizon_bars": 1}
        count, field = 4096, "metrics.hac"
    else:
        x, noise = rng.normal(size=(2, 512))
        y = .3 * x + noise
        pt = spearman(x[:, None], y[:, None], axis=0, min_samples=4)
        point = float(pt.values[0])
        interval = _bootstrap_spearman(x, y, np.ones(512, dtype=bool), point=pt, min_samples=4)
        use = evaluate_interval_usability(
            interval, point_estimate=point, horizon=1,
            ic_method="spearman", intervals_verified=True,
        )
        row = {"horizon_bars": 1, "intervals_verified": True, "ic": {"spearman_ic": point}}
        count, field = 512, "metrics.bootstrap"

    assert use.calibration_status == "calibrated_pass"
    assert use.calibration_evidence is not None and use.calibration_evidence.report_sha256 == new_sha

    payload = interval_usability_payload(use)
    payload["calibration_evidence"]["report_sha256"] = old_sha
    replay = _read_trial_usability(row, asdict(interval), payload, mode=mode, count=count,
                                 has_bounds=True, point_usable=True)
    assert replay.calibration_status == "calibrated_pass"
    assert replay.significance_interpretation_usable is True
    assert replay.calibration_evidence is not None and replay.calibration_evidence.report_sha256 == old_sha
    validated = _usability(payload, field, 1)
    assert validated == replay

    if mode == "cross_sectional":
        p, method = hac_p_value(interval, point)
        ledger = TrialLedger([("factor", 1)])
        ledger.record(("factor", 1), Trial(point, p, count, (interval.lower, interval.upper), replay, method))
        selection = ledger.select_best(method="holm", alpha=.05)
        assert selection.best == ("factor", 1) and selection.trials[0].significant is True

    for bad_sha in ("b" * 64, swapped_sha):
        bad = interval_usability_payload(use)
        bad["calibration_evidence"]["report_sha256"] = bad_sha
        rejected = _read_trial_usability(row, asdict(interval), bad, mode=mode, count=count,
                                         has_bounds=True, point_usable=True)
        assert rejected.calibration_status == "uncalibrated" and not rejected.significance_interpretation_usable
        with pytest.raises(BarEvaluationIntegrityError, match="registered calibration evidence"):
            _usability(bad, field, 1)

    tampered = interval_usability_payload(use)
    tampered["calibration_evidence"]["report_sha256"] = old_sha
    tampered["calibration_evidence"]["observed_coverage"] = 0.5
    assert _read_trial_usability(row, asdict(interval), tampered, mode=mode, count=count,
                                 has_bounds=True, point_usable=True).calibration_status == "uncalibrated"
    with pytest.raises(BarEvaluationIntegrityError, match="registered calibration evidence"):
        _usability(tampered, field, 1)


@pytest.mark.parametrize("mode", ["cross_sectional", "time_series"])
@pytest.mark.parametrize(("field", "value"), [("report_sha256", []), ("domain_id", []), ("report_ref", {})])
def test_historical_calibration_match_invalid_field_types(mode, field, value) -> None:
    from backtest_and_analysis.evaluation.kernels import spearman
    from backtest_and_analysis.evaluation.time_series import _bootstrap_spearman
    from backtest_and_analysis.bar_evaluation.interval_validation import _usability
    from backtest_and_analysis.bar_evaluation.schema import BarEvaluationIntegrityError

    if mode == "cross_sectional":
        x = np.random.default_rng(1931).normal(.2, .1, 4096)
        interval = bartlett_hac(x, lag="auto", min_lag=0, calibration_scenario=None)
        use = evaluate_interval_usability(
            interval, point_estimate=float(x.mean()), horizon=1,
            cross_section_sizes=np.full(x.size, 45), ic_method="spearman",
        )
        row, count, target = {"horizon_bars": 1}, 4096, "metrics.hac"
    else:
        x, noise = np.random.default_rng(1938).normal(size=(2, 512))
        y = .3 * x + noise
        pt = spearman(x[:, None], y[:, None], axis=0, min_samples=4)
        point = float(pt.values[0])
        interval = _bootstrap_spearman(x, y, np.ones(512, dtype=bool), point=pt, min_samples=4)
        use = evaluate_interval_usability(
            interval, point_estimate=point, horizon=1,
            ic_method="spearman", intervals_verified=True,
        )
        row = {"horizon_bars": 1, "intervals_verified": True, "ic": {"spearman_ic": point}}
        count, target = 512, "metrics.bootstrap"

    assert use.calibration_status == "calibrated_pass"
    payload = interval_usability_payload(use)
    payload["calibration_evidence"][field] = value
    replay = _read_trial_usability(row, asdict(interval), payload,
                                 mode=mode, count=count,
                                 has_bounds=True, point_usable=True)
    assert replay.calibration_status == "uncalibrated"
    assert not replay.significance_interpretation_usable
    with pytest.raises(BarEvaluationIntegrityError, match="registered calibration evidence"):
        _usability(payload, target, 1)


@pytest.mark.parametrize("case", [
    "c3_1_boot_399_360",
    "c3_1_boot_399_default_min",
    "c3_2_boot_999_pass",
    "c3_3_hac_h21",
    "c3_3_hac_t200",
    "c3_3_pearson",
    "c3_3_missing_horizon",
    "c3_3_unverified_intervals",
    "c3_3_v3_pvalue_tag",
    "c3_3_unknown_scenario",
    "b3_effective_blocks_ratio",
])
def test_adaptive_calibration_mismatch_reasons(bootstrap, case: str) -> None:
    from backtest_and_analysis.evaluation.kernels import spearman
    from backtest_and_analysis.evaluation.time_series import _bootstrap_spearman
    from backtest_and_analysis.evaluation.types import BOOTSTRAP_V3_P

    if case == "c3_1_boot_399_360":
        iv = replace(
            bootstrap, grid_size=17664, n_valid_pairs=17664, block_length=2, min_block_length=1,
            effective_blocks=8832.0, n_boot=399, valid_replicates=399, min_valid_replicates=360,
            calibration_scenario=None, missing_pattern="none",
        )
        use = evaluate_interval_usability(iv, point_estimate=0.1, horizon=1, ic_method="spearman", intervals_verified=True)
        assert use.calibration_status == "uncalibrated"
        assert use.calibration_mismatch_reasons is not None
        joined = " | ".join(use.calibration_mismatch_reasons)
        assert "n_boot" in joined and "399" in joined and "999" in joined
        assert "min_valid_replicates" in joined and "360" in joined and "900" in joined
        assert interval_usability_payload(use)["calibration_mismatch_reasons"] == list(use.calibration_mismatch_reasons)
    elif case == "c3_1_boot_399_default_min":
        iv = replace(
            bootstrap, grid_size=17664, n_valid_pairs=17664, block_length=2, min_block_length=1,
            effective_blocks=8832.0, n_boot=399, valid_replicates=399, min_valid_replicates=900,
            lower=np.nan, upper=np.nan, reason="insufficient_bootstrap_replicates",
            calibration_scenario=None, missing_pattern="none",
        )
        use = evaluate_interval_usability(iv, point_estimate=0.1, horizon=1, ic_method="spearman", intervals_verified=True)
        assert use.calibration_status == "uncalibrated" and use.adaptive_observation is None
        assert use.calibration_mismatch_reasons is not None
        joined = " | ".join(use.calibration_mismatch_reasons)
        assert "insufficient_bootstrap_replicates" in joined and "n_boot=399" in joined and "min_valid_replicates=900" in joined
    elif case == "c3_2_boot_999_pass":
        x, noise = np.random.default_rng(2058).normal(size=(2, 256))
        y = 0.3 * x + noise
        pt = spearman(x[:, None], y[:, None], axis=0, min_samples=4)
        iv = _bootstrap_spearman(
            x, y, np.ones(256, dtype=bool), point=pt, min_samples=4,
            block_length="auto", min_block_length=1, n_boot=999, min_valid_replicates=900, seed=0,
            intervals_verified=True,
        )
        use = evaluate_interval_usability(
            iv, point_estimate=float(pt.values[0]), horizon=1, ic_method="spearman", intervals_verified=True,
        )
        assert use.calibration_status == "calibrated_pass"
        assert use.calibration_mismatch_reasons is None
        assert interval_usability_payload(use)["calibration_mismatch_reasons"] is None
    elif case == "c3_3_hac_h21":
        ics = np.random.default_rng(2058).normal(0.15, 0.1, 4096)
        hac = bartlett_hac(ics, lag="auto", min_lag=20, calibration_scenario=None)
        use = evaluate_interval_usability(
            hac, point_estimate=float(ics.mean()), horizon=21, cross_section_sizes=[49] * 4096, ic_method="spearman",
        )
        assert use.calibration_status == "uncalibrated" and use.calibration_mismatch_reasons is not None
        assert any("horizon" in msg and "21" in msg for msg in use.calibration_mismatch_reasons)
    elif case == "c3_3_hac_t200":
        ics = np.random.default_rng(2058).normal(0.15, 0.1, 200)
        hac = bartlett_hac(ics, lag="auto", min_lag=0, calibration_scenario=None)
        use = evaluate_interval_usability(
            hac, point_estimate=float(ics.mean()), horizon=1, cross_section_sizes=[49] * 200, ic_method="spearman",
        )
        assert use.calibration_status == "uncalibrated" and use.calibration_mismatch_reasons is not None
        assert any("grid_size" in msg and "200" in msg for msg in use.calibration_mismatch_reasons)
    elif case == "c3_3_pearson":
        ics = np.random.default_rng(2058).normal(0.15, 0.1, 4096)
        hac = bartlett_hac(ics, lag="auto", min_lag=0, calibration_scenario=None)
        use = evaluate_interval_usability(
            hac, point_estimate=float(ics.mean()), horizon=1, cross_section_sizes=[49] * 4096, ic_method="pearson",
        )
        assert use.calibration_status == "uncalibrated" and use.adaptive_observation is None
        assert use.calibration_mismatch_reasons == ("ic_method: 'pearson' != 'spearman'",)
    elif case == "c3_3_missing_horizon":
        use = evaluate_interval_usability(bootstrap, point_estimate=0.1, horizon=None, ic_method="spearman", intervals_verified=True)
        assert use.calibration_status == "uncalibrated" and use.adaptive_observation is None
        assert use.calibration_mismatch_reasons == ("horizon: missing (required for adaptive domain calibration)",)
    elif case == "c3_3_unverified_intervals":
        use = evaluate_interval_usability(bootstrap, point_estimate=0.1, horizon=1, ic_method="spearman", intervals_verified=False)
        assert use.calibration_status == "uncalibrated" and use.adaptive_observation is None
        assert any("intervals_verified" in msg for msg in (use.calibration_mismatch_reasons or ()))
    elif case == "c3_3_v3_pvalue_tag":
        iv = replace(bootstrap, method_version=BOOTSTRAP_V3_P[0])
        use = evaluate_interval_usability(iv, point_estimate=0.1, horizon=1, ic_method="spearman", intervals_verified=True)
        assert use.calibration_status == "uncalibrated" and use.adaptive_observation is None
        assert any("method_version" in msg for msg in (use.calibration_mismatch_reasons or ()))
    elif case == "c3_3_unknown_scenario":
        iv = replace(bootstrap, calibration_scenario="custom_unknown_scenario")
        use = evaluate_interval_usability(iv, point_estimate=0.1, horizon=5, ic_method="spearman", intervals_verified=True)
        assert use.calibration_status == "uncalibrated" and use.adaptive_observation is not None
        assert use.calibration_mismatch_reasons == (
            "scenario: 'custom_unknown_scenario' has no registered domain for ts_boot_adaptive_v2",
        )
    else:
        use = evaluate_interval_usability(
            replace(bootstrap, effective_blocks=103.4), point_estimate=0.1, horizon=5,
            ic_method="spearman", intervals_verified=True,
        )
        assert use.calibration_status == "uncalibrated" and use.calibration_mismatch_reasons is not None
        reasons = " | ".join(use.calibration_mismatch_reasons)
        assert "effective_blocks" in reasons and "103.4" in reasons and "102.4" in reasons
        assert "< min_effective_blocks=4" not in reasons


def test_trial_ledger_significance_explanations_and_floor_attribution() -> None:
    from backtest_and_analysis.evaluation.engine import EvaluationEngine
    from backtest_and_analysis.evaluation.panel import EvaluationPanel
    from backtest_and_analysis.time_series.inference import _cross_section_rows

    # C2-1: T=4096, N=49, horizons=(1, 5, 21) -> h=1,5 certified at (0.01, 0.05), h=21 uncalibrated.
    rng = np.random.default_rng(42)
    T, N = 4096, 49
    dates = pd.date_range("2000-01-03", periods=T, freq="B", tz="UTC")
    assets = pd.Index([f"IND_{i:02d}" for i in range(N)])
    factor = rng.standard_normal((T, N))
    returns = {h: 0.08 * factor + rng.standard_normal((T, N)) for h in (1, 5, 21)}
    valid = {h: np.ones((T, N), dtype=bool) for h in (1, 5, 21)}
    panel = EvaluationPanel(
        dates, assets, factor, returns, valid,
        pd.MultiIndex.from_product([dates, assets]), pd.Index(["factor", 1, 5, 21]),
    )
    cs_stats = EvaluationEngine("cross_sectional", frequency="bar").evaluate(panel, hac_lag="auto").splits["full"].statistics
    cs_rows = _cross_section_rows(cs_stats, "1d")

    keys_3 = [("mom", 1), ("mom", 5), ("mom", 21)]
    fam_3 = BarTrialFamily(keys_3, method="holm", alpha=0.05)
    _record_trials(fam_3, cs_rows, keys=tuple(keys_3), mode="cross_sectional", window=("full", None))
    rep_3 = fam_3.report()
    assert rep_3["best"] == ("mom", 1) and rep_3["selection_complete"] is True
    for cand in rep_3["candidates"][:2]:
        assert cand["p_value"] < 1e-10
        assert cand["p_value_for_adjustment"] == 0.01
        assert cand["p_value_truncated_to_certified_alpha"] is True
        assert cand["certified_p_value_alphas"] == [0.01, 0.05]
        assert cand["inference_adjusted_p_value"] == pytest.approx(0.03)
        assert cand["significant"] is True
        assert cand["significance_reason"] is None and cand["significance_detail"] is None
    c21 = rep_3["candidates"][2]
    assert c21["p_value_for_adjustment"] is None
    assert c21["p_value_truncated_to_certified_alpha"] is False
    assert c21["certified_p_value_alphas"] is None
    assert c21["inference_adjusted_p_value"] is None
    assert c21["significant"] is False
    assert c21["significance_reason"] == "not_inference_eligible"
    assert c21["interval_usability"]["calibration_mismatch_reasons"] is not None

    # I1 prefix invariance: future observations t > T do not alter T-prefix stats or alpha=(0.01, 0.05) Holm result.
    ext_dates = pd.date_range("2000-01-03", periods=T + 64, freq="B", tz="UTC")
    ext_factor = np.vstack([factor, np.full((64, N), 1e4)])
    ext_returns = {h: np.vstack([returns[h], np.full((64, N), -1e4)]) for h in (1, 5, 21)}
    ext_valid = {h: np.ones((T + 64, N), dtype=bool) for h in (1, 5, 21)}
    ext_panel = EvaluationPanel(
        ext_dates, assets, ext_factor, ext_returns, ext_valid,
        pd.MultiIndex.from_product([ext_dates, assets]), pd.Index(["factor", 1, 5, 21]),
    )
    prefix_panel = EvaluationPanel(
        ext_panel.datetimes[:T], assets, ext_panel.factor[:T],
        {h: ext_panel.returns[h][:T] for h in (1, 5, 21)},
        {h: ext_panel.valid[h][:T] for h in (1, 5, 21)},
        pd.MultiIndex.from_product([ext_dates[:T], assets]), pd.Index(["factor", 1, 5, 21]),
    )
    prefix_rows = _cross_section_rows(
        EvaluationEngine("cross_sectional", frequency="bar").evaluate(prefix_panel, hac_lag="auto").splits["full"].statistics,
        "1d",
    )
    fam_prefix = BarTrialFamily(keys_3, method="holm", alpha=0.05)
    _record_trials(fam_prefix, prefix_rows, keys=tuple(keys_3), mode="cross_sectional", window=("full", None))
    assert fam_prefix.report()["candidates"] == rep_3["candidates"]

    # 2-candidate subset (1, 5): inference_adjusted_p_value=0.02, significant=True; BH 3-candidate gets 0.015.
    fam_2 = BarTrialFamily(keys_3[:2], method="holm", alpha=0.05)
    _record_trials(fam_2, cs_rows, keys=tuple(keys_3[:2]), mode="cross_sectional", window=("full", None))
    rep_2 = fam_2.report()
    assert [c["inference_adjusted_p_value"] for c in rep_2["candidates"]] == pytest.approx([0.02, 0.02])
    assert all(c["significant"] is True and c["significance_reason"] is None for c in rep_2["candidates"])
    fam_bh = BarTrialFamily(keys_3, method="bh", alpha=0.05)
    _record_trials(fam_bh, cs_rows, keys=tuple(keys_3), mode="cross_sectional", window=("full", None))
    rep_bh = fam_bh.report()
    assert [c["inference_adjusted_p_value"] for c in rep_bh["candidates"][:2]] == pytest.approx([0.015, 0.015])
    assert [c["significance_reason"] for c in rep_bh["candidates"]] == [None, None, "not_inference_eligible"]

    # C2-2: raw p=0.03 in (0.01, 0.05] in a 2-candidate family -> floored to 0.05 -> Holm 0.10 > 0.05 (not significant);
    # raw p=0.02 (untruncated Holm 0.04 <= 0.05) -> floored to 0.05 -> certified_alpha_floor_exceeds_family_alpha.
    from scipy.stats import t as student_t
    ics_c22 = rng.normal(0.0, 0.1, T)
    fit_c22 = bartlett_hac(ics_c22, lag="auto", min_lag=0, calibration_scenario=None)
    se_c22 = float(np.sqrt(fit_c22.variance))
    for raw_target, exp_reason in ((0.03, "inference_adjusted_p_value_exceeds_alpha"), (0.02, "certified_alpha_floor_exceeds_family_alpha")):
        pt_c22 = float(student_t.isf(raw_target / 2, fit_c22.effective_df)) * se_c22
        hac_c22 = replace(fit_c22, lower=pt_c22 - fit_c22.critical_value * se_c22, upper=pt_c22 + fit_c22.critical_value * se_c22)
        use_c22 = evaluate_interval_usability(hac_c22, point_estimate=pt_c22, horizon=1, cross_section_sizes=[N] * T, ic_method="spearman")
        p_c22, m_c22 = hac_p_value(hac_c22, pt_c22)
        assert p_c22 == pytest.approx(raw_target)
        fam_c22 = BarTrialFamily([("c1", 1), ("c2", 1)], method="holm", alpha=0.05)
        for k in fam_c22.candidates:
            fam_c22.record(k, Trial(pt_c22, p_c22, T, (hac_c22.lower, hac_c22.upper), use_c22, m_c22))
        rep_c22 = fam_c22.report()
        assert rep_c22["best"] is None
        for cand in rep_c22["candidates"]:
            assert cand["p_value_for_adjustment"] == 0.05
            assert cand["p_value_truncated_to_certified_alpha"] is True
            assert cand["certified_p_value_alphas"] == [0.01, 0.05]
            assert cand["inference_adjusted_p_value"] == pytest.approx(0.10)
            assert cand["significant"] is False
            assert cand["significance_reason"] == exp_reason

    # C1-2: cs_hac_adaptive_v1_size.json (levels=(0.01, 0.05)) passes 2-candidate Holm at alpha=0.05.
    ics = rng.normal(0.3, 0.2, 1024)
    point = float(ics.mean())
    hac = bartlett_hac(ics, lag="auto", min_lag=0, calibration_scenario="independent_null")
    use = evaluate_interval_usability(hac, point_estimate=point, horizon=1, cross_section_sizes=[256] * 1024, ic_method="spearman")
    p_raw, p_meth = hac_p_value(hac, point)
    assert p_raw < 1e-5
    fam_c12 = BarTrialFamily([("a", 1), ("b", 1)], method="holm", alpha=0.05)
    fam_c12.record(("a", 1), Trial(point, p_raw, 1024, (hac.lower, hac.upper), use, p_meth))
    fam_c12.record(("b", 1), Trial(point, p_raw, 1024, (hac.lower, hac.upper), use, p_meth))
    rep_c12 = fam_c12.report()
    assert rep_c12["best"] == ("a", 1)
    for cand in rep_c12["candidates"]:
        assert cand["p_value_for_adjustment"] == 0.01
        assert cand["p_value_truncated_to_certified_alpha"] is True
        assert cand["certified_p_value_alphas"] == [0.01, 0.05]
        assert cand["inference_adjusted_p_value"] == pytest.approx(0.02)
        assert cand["significant"] is True
        assert cand["significance_reason"] is None and cand["significance_detail"] is None

    # C1-3: pending & missing p_value preserve legacy reason and selection_complete=False.
    fam_c13 = BarTrialFamily([("a", 1), ("b", 1), ("c", 1)], method="holm", alpha=0.05)
    fam_c13.record(("a", 1), Trial(point, p_raw, 1024, (hac.lower, hac.upper), use, p_meth))
    fam_c13.record(("b", 1), Trial(0.1, None, 1024))
    rep_c13 = fam_c13.report()
    assert rep_c13["selection_complete"] is False
    assert [(c["reason"], c["significance_reason"]) for c in rep_c13["candidates"]] == [
        (None, "pending_candidates"),
        ("raw_p_value_unavailable", "raw_p_value_unavailable"),
        ("not_evaluated", "pending_candidates"),
    ]

    # Untruncated failure (raw p=0.04 in 3-candidate family -> 0.12 > 0.05 even without floor).
    weak_ics = np.random.default_rng(7).normal(0.0, 0.2, 1024)
    fit95 = bartlett_hac(weak_ics, lag="auto", min_lag=0, calibration_scenario="independent_null")
    se_weak = float(np.sqrt(fit95.variance))
    weak_point = float(student_t.isf(0.02, fit95.effective_df)) * se_weak  # two-sided raw p == 0.04
    weak_hac = replace(fit95, lower=weak_point - fit95.critical_value * se_weak, upper=weak_point + fit95.critical_value * se_weak)
    weak_use = evaluate_interval_usability(weak_hac, point_estimate=weak_point, horizon=1, cross_section_sizes=[256] * 1024, ic_method="spearman")
    weak_p, weak_m = hac_p_value(weak_hac, weak_point)
    fam_weak = BarTrialFamily([("w1", 1), ("w2", 1), ("w3", 1)], method="holm", alpha=0.05)
    for k in fam_weak.candidates:
        fam_weak.record(k, Trial(weak_point, weak_p, 1024, (weak_hac.lower, weak_hac.upper), weak_use, weak_m))
    rep_weak = fam_weak.report()
    assert all(c["significance_reason"] == "inference_adjusted_p_value_exceeds_alpha" for c in rep_weak["candidates"])

    # Family alpha=0.005 on large-sample HAC (certified only at [0.01, 0.05]) -> not_inference_eligible.
    fam_alpha005 = BarTrialFamily([("mom", 1)], method="holm", alpha=0.005)
    _record_trials(fam_alpha005, [cs_rows[0]], keys=(("mom", 1),), mode="cross_sectional", window=("full", None))
    c005, = fam_alpha005.report()["candidates"]
    assert c005["significance_reason"] == "not_inference_eligible"
    assert c005["certified_p_value_alphas"] == [0.01, 0.05]

    # C2-3: historical ee6d4bb8... replay works through BarTrialFamily at alpha=0.05 and alpha=0.01.
    r0 = cs_rows[0]
    hist_use = _read_trial_usability(
        r0, r0["hac"],
        {
            **r0["interval_usability"],
            "calibration_evidence": {
                **r0["interval_usability"]["calibration_evidence"],
                "report_sha256": "ee6d4bb87ff1e2b555e1ac5ca27dc09dee884736a15a54c20b1f3e826115db04",
            },
        },
        mode="cross_sectional", count=r0["hac"]["n_valid"], has_bounds=True, point_usable=True,
    )
    assert hist_use.calibration_status == "calibrated_pass"
    fam_hist = BarTrialFamily([("hist1", 1), ("hist2", 1)], method="holm", alpha=0.05)
    for k in fam_hist.candidates:
        fam_hist.record(k, Trial(r0["ic"]["mean"], r0["p_value"], r0["hac"]["n_valid"],
                                 (r0["hac"]["lower"], r0["hac"]["upper"]), hist_use, r0["p_value_method"]))
    rep_hist = fam_hist.report()
    assert rep_hist["best"] == ("hist1", 1)
    assert all(c["significant"] and c["p_value_for_adjustment"] == 0.01 for c in rep_hist["candidates"])


@pytest.mark.parametrize("strict_patch", [
    {"grid_size_min": 8192},
    {"min_effective_df": 5000.0},
    {"max_horizon_fraction": 0.0001},
    {"min_n_valid": 4097},
    {"horizons": (5,)},
    {"cross_section_width_min": 64},
    None,
])
def test_large_sample_alpha001_out_of_bounds_falls_back_to_005(monkeypatch, strict_patch) -> None:
    rng = np.random.default_rng(2061)
    T, N = 4096, 49
    ics = rng.normal(0.25, 0.1, T)
    point = float(ics.mean())
    hac = bartlett_hac(ics, lag="auto", min_lag=0, calibration_scenario=None)
    use = evaluate_interval_usability(hac, point_estimate=point, horizon=1, cross_section_sizes=[N] * T, ic_method="spearman")
    assert use.calibration_status == "calibrated_pass"
    p_raw, p_meth = hac_p_value(hac, point)
    assert p_raw < 1e-5
    if strict_patch is None:
        trial_use = replace(use, adaptive_observation=None)
        trial = Trial(point, p_raw, T, (hac.lower, hac.upper), trial_use, p_meth)
        assert trial._certified_p_value_alphas() == (0.05,)
        return

    monkeypatch.setattr(
        calibration, "_CS_HAC_LARGE_SAMPLE_ALPHA001_DOMAIN",
        replace(calibration._CS_HAC_LARGE_SAMPLE_ALPHA001_DOMAIN, **strict_patch),
    )
    fam = BarTrialFamily([("a", 1), ("b", 1)], method="holm", alpha=0.05)
    for k in fam.candidates:
        fam.record(k, Trial(point, p_raw, T, (hac.lower, hac.upper), use, p_meth))
    rep = fam.report()
    assert rep["best"] is None
    for cand in rep["candidates"]:
        assert cand["p_value_for_adjustment"] == 0.05
        assert cand["certified_p_value_alphas"] == [0.05]
        assert cand["inference_adjusted_p_value"] == pytest.approx(0.10)
        assert cand["significant"] is False
        assert cand["significance_reason"] == "certified_alpha_floor_exceeds_family_alpha"
    fam_01 = BarTrialFamily([("a", 1)], method="holm", alpha=0.01)
    fam_01.record(("a", 1), Trial(point, p_raw, T, (hac.lower, hac.upper), use, p_meth))
    c01, = fam_01.report()["candidates"]
    assert c01["significant"] is False
    assert c01["significance_reason"] == "not_inference_eligible"
    assert c01["certified_p_value_alphas"] == [0.05]


def test_trial_ledger_select_best_default_vs_pre_alpha001_override() -> None:
    from backtest_and_analysis.evaluation.calibration import trial_significance_explanation

    rng = np.random.default_rng(2086)
    T, N = 4096, 49
    keys = [("mom", 1), ("mom", 5), ("mom", 21)]
    ledger = TrialLedger(keys)
    trials = {}
    for _, h in keys:
        ics = rng.normal(0.25, 0.1, T)
        pt = float(ics.mean())
        hac = bartlett_hac(ics, lag="auto", min_lag=h - 1, calibration_scenario=None)
        use = evaluate_interval_usability(hac, point_estimate=pt, horizon=h, cross_section_sizes=[N] * T, ic_method="spearman")
        p_raw, p_meth = hac_p_value(hac, pt)
        tr = Trial(pt, p_raw, T, (hac.lower, hac.upper), use, p_meth)
        trials[("mom", h)] = tr
        ledger.record(("mom", h), tr)

    default_sel = ledger.select_best(method="holm", alpha=0.05)
    assert default_sel.best == ("mom", 1) or default_sel.best == ("mom", 5)
    assert default_sel.inference_adjusted_p_values[("mom", 1)] == pytest.approx(0.03)
    assert default_sel.trials[0].significant is True

    hist_sel = ledger.select_best(method="holm", alpha=0.05, _pre_alpha001_keys=frozenset(keys))
    assert hist_sel.best is None
    assert hist_sel.inference_adjusted_p_values[("mom", 1)] == pytest.approx(0.15)
    assert hist_sel.trials[0].significant is False
    exp_hist = trial_significance_explanation(
        trials[("mom", 1)], key=("mom", 1), selection=hist_sel, method="holm", alpha=0.05,
        _allow_large_sample_alpha001=False,
    )
    assert exp_hist[:4] == (0.05, True, [0.05], "certified_alpha_floor_exceeds_family_alpha")


@pytest.mark.parametrize(
    ("grid_size", "n_valid", "width", "horizon", "eff_df", "alpha", "expected_domain", "reason_sub"),
    [
        (2047, 2047, 32, 1, 100.0, 0.05, None, "grid_size: 2047 < min_grid_size=2048"),
        (2048, 2048, 32, 1, 56.0868, 0.05, "cs_hac_adaptive_v1:generalized_empirical:mid_sample", None),
        (2500, 2500, 32, 5, 60.0, 0.05, "cs_hac_adaptive_v1:generalized_empirical:mid_sample", None),
        (4095, 3700, 32, 1, 100.0, 0.05, "cs_hac_adaptive_v1:generalized_empirical:mid_sample", None),
        (2048, 1824, 32, 5, 60.0, 0.05, None, "missing_fraction"),
        (2048, 1844, 32, 5, 60.0, 0.05, "cs_hac_adaptive_v1:generalized_empirical:mid_sample", None),
        (2048, 1843, 32, 5, 60.0, 0.05, None, "missing_fraction"),
        (2048, 2048, 31, 1, 100.0, 0.05, None, "cross_section_width"),
        (2048, 2048, 32, 2, 100.0, 0.05, None, "horizon"),
        (2048, 2048, 32, 20, 100.0, 0.05, None, "horizon"),
        (2048, 2048, 32, 1, 56.0, 0.05, None, "effective_df"),
        (2048, 2048, 32, 1, 100.0, 0.01, None, "nominal_coverage"),
        (4096, 4096, 32, 5, 100.0, 0.05, "cs_hac_adaptive_v1:generalized_empirical", None),
        (4096, 3600, 32, 1, 100.0, 0.05, None, "n_valid: 3600 (min_n_valid=3648"),
        (4096, 4096, 32, 1, 80.0, 0.05, None, "effective_df: 80"),
    ],
)
def test_mid_sample_hac_domain_boundaries_and_legacy_preservation(
    grid_size: int, n_valid: int, width: int, horizon: int, eff_df: float, alpha: float,
    expected_domain: str | None, reason_sub: str | None,
) -> None:
    point, variance = 0.25, 0.01
    half = float(t.isf(alpha / 2, eff_df)) * sqrt(variance)
    lag = max(1, horizon - 1)
    hac = HACInterval(
        n_valid=n_valid, grid_size=grid_size, lag=lag, alpha=alpha, pair_counts=np.full(lag, n_valid),
        variance=variance, lower=point - half, upper=point + half, reason=None,
        method_version="cs_hac_adaptive_v1",
        missing_pattern="none" if n_valid == grid_size else "other",
        calibration_scenario=None, bandwidth_method="nw94_prewhitened",
        min_lag=horizon - 1, effective_df=eff_df, prewhitening_ar1=0.0, critical_value=float(t.isf(alpha / 2, eff_df)),
    )
    sizes = np.zeros(grid_size, dtype=int)
    sizes[:n_valid] = width
    use = evaluate_interval_usability(
        hac, point_estimate=point, horizon=horizon, cross_section_sizes=sizes, ic_method="spearman",
    )
    if expected_domain is None:
        assert use.calibration_status == "uncalibrated" and not use.significance_interpretation_usable
        assert use.calibration_evidence is None
        assert reason_sub is not None and any(reason_sub in msg for msg in (use.calibration_mismatch_reasons or ()))
    else:
        assert use.calibration_status == "calibrated_pass" and use.significance_interpretation_usable
        assert use.calibration_evidence is not None and use.calibration_evidence.domain_id == expected_domain
        if expected_domain == "cs_hac_adaptive_v1:generalized_empirical":
            assert use.calibration_evidence.report_ref == calibration.CS_HAC_LARGE_SAMPLE_REPORT
            assert use.calibration_evidence.report_sha256 == "2dd909b6b467fb41d66c0389c3df32f3df7ec00a4efaeaa00da239d04e0d7fe7"
        else:
            assert use.calibration_evidence.report_ref == calibration.CS_HAC_MID_SAMPLE_REPORT


def test_mid_sample_hac_trial_ledger_alpha005_only_and_prefix_i1() -> None:
    # CE-4: T=2048 mid_sample certifies (0.05,) only regardless of tiny raw p-values.
    rng = np.random.default_rng(2446)
    T, N = 2048, 32
    ics = rng.normal(0.25, 0.1, T)
    pt = float(ics.mean())
    hac = bartlett_hac(ics, lag="auto", min_lag=0, calibration_scenario=None)
    use = evaluate_interval_usability(hac, point_estimate=pt, horizon=1, cross_section_sizes=[N] * T, ic_method="spearman")
    assert use.calibration_status == "calibrated_pass"
    p_raw, p_meth = hac_p_value(hac, pt)
    assert p_raw is not None and p_raw <= 0.01

    fam2 = BarTrialFamily([("a", 1), ("b", 1)], method="holm", alpha=0.05)
    for k in fam2.candidates:
        fam2.record(k, Trial(pt, p_raw, T, (hac.lower, hac.upper), use, p_meth))
    rep2 = fam2.report()
    assert rep2["best"] is None
    for cand in rep2["candidates"]:
        assert cand["certified_p_value_alphas"] == [0.05]
        assert cand["p_value_for_adjustment"] == 0.05
        assert cand["inference_adjusted_p_value"] == pytest.approx(0.10)
        assert cand["significant"] is False
        assert cand["significance_reason"] == "certified_alpha_floor_exceeds_family_alpha"

    fam01 = BarTrialFamily([("a", 1)], method="holm", alpha=0.01)
    fam01.record(("a", 1), Trial(pt, p_raw, T, (hac.lower, hac.upper), use, p_meth))
    c01, = fam01.report()["candidates"]
    assert c01["certified_p_value_alphas"] == [0.05] and not c01["significant"] and c01["significance_reason"] == "not_inference_eligible"

    # CE-5 (I1 Prefix Invariance): truncation at T1=2048 and extreme future perturbations t > 2048.
    ics_ext = np.concatenate([ics, np.array([1e6, -1e6, np.nan] * 85 + [1e6])])
    sizes_ext = np.concatenate([np.full(T, N), np.full(256, 1024)])
    hac_trunc = bartlett_hac(ics_ext[:T], lag="auto", min_lag=0, calibration_scenario=None)
    pt_trunc = float(np.nanmean(ics_ext[:T]))
    p_trunc, _ = hac_p_value(hac_trunc, pt_trunc)
    use_trunc = evaluate_interval_usability(hac_trunc, point_estimate=pt_trunc, horizon=1, cross_section_sizes=sizes_ext[:T], ic_method="spearman")
    assert (hac_trunc.variance, hac_trunc.effective_df, hac_trunc.lower, hac_trunc.upper) == (hac.variance, hac.effective_df, hac.lower, hac.upper)
    assert p_trunc == p_raw and use_trunc == use


@pytest.mark.parametrize("rawp,adjusted", [(0.005, .05), (.025, .05), (.10, 1.)])
def test_mid_sample_all_certified_p_buckets(rawp: float, adjusted: float) -> None:
    x = np.random.default_rng(2446).normal(0, .1, 2048)
    iv = bartlett_hac(x, lag="auto", min_lag=0)
    se = sqrt(iv.variance)
    pt = float(t.isf(rawp / 2, iv.effective_df)) * se
    half = float(t.isf(.025, iv.effective_df)) * se
    iv = replace(iv, lower=pt - half, upper=pt + half)
    use = evaluate_interval_usability(
        iv, point_estimate=pt, horizon=1, cross_section_sizes=np.full(2048, 32), ic_method="spearman",
    )
    assert use.calibration_evidence.domain_id.endswith(":mid_sample")
    p, method = hac_p_value(iv, pt)
    family = BarTrialFamily([("a", 1)], method="holm", alpha=.05)
    family.record(("a", 1), Trial(pt, p, 2048, (iv.lower, iv.upper), use, method))
    row, = family.report()["candidates"]
    assert row["certified_p_value_alphas"] == [.05]
    assert row["p_value_for_adjustment"] == adjusted
    assert row["significant"] is (adjusted == .05)
