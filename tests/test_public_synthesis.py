"""Public entrypoints use only synthetic inputs and isolated outputs."""
import importlib
import json
import logging
import re
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from examples.synthesis_demo import METHODS, run_demo, synthetic_panel, synthetic_price_panel
from factor_synthesis.qlib_adapter.cv_metrics import CVMetricEvaluator, resolve_label_annualization
from factor_synthesis.qlib_adapter.qlib_lgb_model import QlibLGBWrapper
from tools.demo_cli import main


@pytest.mark.parametrize("method", METHODS)
def test_synthesis_pipeline_produces_predictions(method, tmp_path, monkeypatch):
    fitted = []
    if method in ("lasso", "elasticnet"):
        from factor_synthesis.qlib_adapter import qlib_linear_model as linear
        fit = linear._fit_linear_estimator

        def record(model, *args, **kwargs):
            if isinstance(model, (linear.LassoCV, linear.ElasticNetCV)):
                fitted.append((model.n_jobs, len(model.cv), len(model.alphas)))
            return fit(model, *args, **kwargs)

        monkeypatch.setattr(linear, "_fit_linear_estimator", record)
    output = tmp_path / method
    summary = run_demo(method, output)
    if method in ("lasso", "elasticnet"):
        assert fitted == [(1, 3, 5)]
    scores = pd.read_csv(output / "scores.csv")
    assert summary["rows"] == len(scores) > 0
    assert np.isfinite(scores.score).all()
    expected_codes = set(synthetic_panel()[0].index.get_level_values("stock_code"))
    assert set(scores.stock_code) == expected_codes
    assert not scores.duplicated(["date", "stock_code"]).any()
    if method != "weighted_sum":
        assert summary["label_exit_dates_verified"] is True
        assert pd.to_datetime(scores.date).min() > pd.Timestamp(summary["training_end"])
    else:
        X, _ = synthetic_panel()
        shifted = X.unstack("stock_code").shift().stack("stock_code", future_stack=True).dropna()
        ranked = shifted.groupby(level="date").rank(pct=True)
        expected = ranked.groupby(level="date").transform(lambda s: (s - s.mean()) / s.std()).mean(axis=1)
        actual = scores.assign(date=pd.to_datetime(scores.date)).set_index(["date", "stock_code"]).score
        pd.testing.assert_series_equal(actual, expected, check_names=False)
    before = (output / "scores.csv").read_bytes()
    with pytest.raises(FileExistsError):
        run_demo(method, output)
    assert (output / "scores.csv").read_bytes() == before


@pytest.mark.parametrize("method", METHODS)
def test_public_synthesis_cli(method, tmp_path):
    import subprocess
    import sys
    from pathlib import Path

    target = tmp_path / method
    result = subprocess.run(
        [sys.executable, "-m", "tools.demo_cli", "factor-synthesis-demo",
         "--method", method, "--output-dir", str(target)],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True, text=True, timeout=90,
    )
    assert result.returncode == 0, result.stderr
    assert not re.search(r"[\u4e00-\u9fff]", result.stderr)
    payload = json.loads(result.stdout)
    assert payload["ok"] and payload["exit_code"] == 0
    assert payload["method"] == method and payload["rows"] > 0
    assert np.isfinite(pd.read_csv(target / "scores.csv").score).all()
    assert json.loads((target / "summary.json").read_text())["data"] == "synthetic"


def test_demo_calendar_and_truncated_prefix():
    from utils.trading_calendar import TradingCalendar

    o, c, cal = synthetic_price_panel()
    holiday = pd.Timestamp("2024-01-22")
    days = cal.sessions().difference([holiday])
    cal = TradingCalendar(days, days[0], days[-1], "SYNTHETIC_DEMO")
    x, y = synthetic_panel((o, c, cal))
    ref, _ = synthetic_panel((o.loc[days], c.loc[days], cal))
    assert holiday not in x.index.get_level_values("date")
    pd.testing.assert_frame_equal(x, ref, check_exact=True)
    assert y.attrs["label_exit_dates"]["2024-01-19"] == "2024-01-23"
    assert y.loc[(pd.Timestamp("2024-01-19"), "DEMO000")] == pytest.approx(
        c.loc["2024-01-23", "DEMO000"] / c.loc["2024-01-19", "DEMO000"] - 1
    )
    prefix = days[:60]
    short_cal = TradingCalendar(prefix, prefix[0], prefix[-1], "SYNTHETIC_DEMO")
    short_x, short_y = synthetic_panel((o.loc[prefix], c.loc[prefix], short_cal))
    pd.testing.assert_frame_equal(short_x, x.loc[:prefix[-1]], check_exact=True)
    pd.testing.assert_series_equal(short_y, y.loc[:prefix[-2]], check_exact=True)
    assert short_y.attrs["label_exit_dates"] == {
        k: v for k, v in y.attrs["label_exit_dates"].items()
        if pd.Timestamp(v) <= prefix[-1]
    }


def test_synthetic_panel_preserves_prefix_invariance_and_calendar_exits():
    open_wide, close_wide, calendar = synthetic_price_panel()
    X, y = synthetic_panel((open_wide, close_wide, calendar))
    assert X.attrs["panel_date_alignment"] == "raw_signal"
    exits = y.attrs["label_exit_dates"]
    sessions = calendar.sessions()
    session_pos = {day: idx for idx, day in enumerate(sessions)}
    assert len(exits) == y.index.get_level_values("date").nunique()
    for entry_str, exit_str in exits.items():
        entry_ts = pd.Timestamp(entry_str)
        exit_ts = pd.Timestamp(exit_str)
        assert exit_ts > entry_ts
        assert session_pos[exit_ts] == session_pos[entry_ts] + 1

    # I1 Prefix Invariance: perturbing future prices leaves features up to cutoff unchanged.
    cutoff = X.index.get_level_values("date").unique().sort_values()[50]
    future_mask = open_wide.index > cutoff
    open_mut = open_wide.copy()
    close_mut = close_wide.copy()
    open_mut.loc[future_mask] *= 100.0
    close_mut.loc[future_mask] *= 100.0
    X_mut, _ = synthetic_panel((open_mut, close_mut, calendar))
    pd.testing.assert_frame_equal(X.loc[:cutoff], X_mut.loc[:cutoff], check_exact=True)


def test_unknown_method_does_not_create_output(tmp_path):
    with pytest.raises(ValueError):
        run_demo("unknown", tmp_path / "no-output")
    assert not (tmp_path / "no-output").exists()


def test_public_algorithm_packages_import():
    for module in ("core", "pipeline", "preselection", "qlib_adapter", "diagnostics", "weighting"):
        importlib.import_module("factor_synthesis." + module)


@pytest.mark.parametrize("exit_case", ["missing", "same_day", "incomplete"])
@pytest.mark.parametrize("method", [m for m in METHODS if m != "weighted_sum"])
def test_strict_synthesis_pipeline_rejects_unverified_artificial_label(method, exit_case):
    from factor_synthesis.core.factor_ops import apply_feature_preprocessing
    from factor_synthesis.pipeline import run_lasso_synthesis, run_lightgbm_synthesis, run_pca_synthesis
    from factor_synthesis.qlib_adapter.panel_purged_kfold import LabelIsolationError

    X, _ = synthetic_panel()
    artificial_y = (0.02 * X["signal_0"] - 0.01 * X["signal_1"]).rename("response")
    unique_dates = X.index.get_level_values("date").unique().sort_values()
    train_start = str(unique_dates[0].date())
    train_end = str(unique_dates[-21].date())
    context = SimpleNamespace(
        logger=logging.getLogger(__name__),
        config={"rolling_window": {"predict_window_days": 30, "min_train_samples": 100}},
        _apply_feature_preprocessing=apply_feature_preprocessing,
    )
    cfg = {"preprocess": {name: "rank_zscore" for name in X.columns}, "standardize": True}
    if exit_case == "same_day":
        cfg["_label_exit_dates"] = {str(day.date()): str(day.date()) for day in unique_dates}
    elif exit_case == "incomplete":
        cfg["_label_exit_dates"] = {
            str(unique_dates[idx].date()): str(unique_dates[idx + 1].date())
            for idx in range(len(unique_dates) - 1)
            if idx != 10
        }

    with pytest.raises(LabelIsolationError):
        if method == "pca":
            run_pca_synthesis(context, X, artificial_y, train_start, train_end, {**cfg, "method": "pca"})
        elif method == "lightgbm":
            run_lightgbm_synthesis(context, X, artificial_y, train_start, train_end, cfg)
        else:
            run_lasso_synthesis(context, X, artificial_y, train_start, train_end, {**cfg, "model_type": method})


def test_public_synthesis_cli_defaults_to_runnable_method(tmp_path):
    target = tmp_path / "default"
    assert main(["factor-synthesis-demo", "--output-dir", str(target)]) == 0
    assert json.loads((target / "summary.json").read_text())["method"] == "weighted_sum"


def test_public_synthesis_cli_explains_missing_optional_dependency(tmp_path, monkeypatch, capsys):
    from examples import synthesis_demo

    def missing(*args, **kwargs):
        raise ModuleNotFoundError("scikit-learn is absent", name="sklearn")

    monkeypatch.setattr(synthesis_demo, "run_demo", missing)
    assert main(["factor-synthesis-demo", "--output-dir", str(tmp_path / "out")]) == 1
    captured = capsys.readouterr()
    error = json.loads(captured.out)["error"]
    assert error["code"] == "missing_optional_dependency" and error["retryable"] is False
    assert "python3 -m pip install '.[synthesis]'" in error["fix"]
    assert "alphakiln[synthesis]" in error["fix"] and "alphakiln[synthesis]" in captured.err


def test_lazy_synthesis_import_dependency_hint(monkeypatch):
    import factor_synthesis

    real = importlib.import_module

    def missing(name, package=None):
        if name == ".factor_composer":
            raise ModuleNotFoundError("absent", name="sklearn")
        return real(name, package)

    monkeypatch.setattr(importlib, "import_module", missing)
    with pytest.raises(ImportError) as err:
        factor_synthesis.__getattr__("FactorComposer")
    assert "python3 -m pip install '.[synthesis]'" in str(err.value)
    assert "python3 -m pip install 'alphakiln[synthesis]'" in str(err.value)


def test_synthesis_dry_run_checks_dependencies_and_does_not_write(tmp_path, monkeypatch, capsys):
    from tools import demo_cli

    monkeypatch.chdir(tmp_path)
    args = ["factor-synthesis-demo", "--dry-run", "--compact", "--output-dir", "out"]
    assert main(args) == 0
    output = capsys.readouterr().out
    assert len(output.splitlines()) == 1
    result = json.loads(output)
    assert result["dry_run"] and result["ok"] and result["exit_code"] == 0
    assert result["plan"]["method"] == "weighted_sum"
    assert result["plan"]["output_dir"] == str(tmp_path / "out")
    assert list(tmp_path.iterdir()) == []

    monkeypatch.setattr(demo_cli, "find_spec", lambda name: None if name == "lightgbm" else object())
    assert main(["factor-synthesis-demo", "--method", "lightgbm", "--dry-run", "--output-dir", "out"]) == 1
    assert json.loads(capsys.readouterr().out)["error"]["code"] == "missing_optional_dependency"

    monkeypatch.setattr(demo_cli, "find_spec", lambda name: None)
    assert main(args) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["error"]["code"] == "missing_optional_dependency"
    assert list(tmp_path.iterdir()) == []


def test_barra_grouped_default_config_maps_public_example_factors(monkeypatch):
    from pathlib import Path

    from factor_synthesis.preselection.barra_grouped_strategy import DEFAULT_BARRA_CONFIG_PATH, BarraGroupedPreSelector
    from utils.config.schemas.factors import BarraGroupsConfig

    monkeypatch.chdir(Path(__file__).resolve().parents[1])
    selector = BarraGroupedPreSelector(config_path=DEFAULT_BARRA_CONFIG_PATH)
    BarraGroupsConfig.model_validate(selector.config)
    features, _ = synthetic_panel()
    assert selector.project_groups(["DemoMomentum", *features.columns]) == {
        "momentum": ["DemoMomentum", "signal_0", "signal_1", "signal_2"],
        "intraday": ["signal_3"],
    }


@pytest.mark.parametrize("method", METHODS)
def test_nere3289_synthesis_demo_succeeds_without_dcor_in_dry_run_and_real_run(
    method: str, tmp_path, monkeypatch, capsys,
):
    """NERE-3289 C4 (#14): blocking dcor leaves all 7 methods passing in both --dry-run and real run."""
    import sys

    from tools import demo_cli

    orig_find_spec = demo_cli.find_spec
    monkeypatch.setattr(demo_cli, "find_spec", lambda name: None if name == "dcor" else orig_find_spec(name))
    for mod_name in list(sys.modules):
        if mod_name == "dcor" or mod_name.startswith("dcor.") or mod_name == "factor_synthesis.preselection" or mod_name.startswith("factor_synthesis.preselection."):
            monkeypatch.delitem(sys.modules, mod_name, raising=False)
    monkeypatch.setitem(sys.modules, "dcor", None)
    monkeypatch.setitem(sys.modules, "factor_synthesis.preselection", None)

    dry_target = tmp_path / f"{method}_dry"
    assert main(["factor-synthesis-demo", "--method", method, "--dry-run", "--output-dir", str(dry_target)]) == 0
    dry_payload = json.loads(capsys.readouterr().out)
    assert dry_payload["ok"] is True and dry_payload["dry_run"] is True
    assert not dry_target.exists()

    real_target = tmp_path / f"{method}_real"
    assert main(["factor-synthesis-demo", "--method", method, "--output-dir", str(real_target)]) == 0
    real_payload = json.loads(capsys.readouterr().out)
    assert real_payload["ok"] is True and real_payload["method"] == method and real_payload["rows"] > 0
    assert np.isfinite(pd.read_csv(real_target / "scores.csv").score).all()


@pytest.mark.parametrize("dry_run", [True, False])
@pytest.mark.parametrize("blocked_dep, method, expect_missing", [
    ("lightgbm", "lightgbm", True),
    ("lightgbm", "weighted_sum", False),
    ("lightgbm", "pca", False),
    ("lightgbm", "lasso", False),
    ("sklearn", "weighted_sum", True),
    ("sklearn", "pca", True),
    ("sklearn", "lasso", True),
    ("sklearn", "lightgbm", True),
])
def test_nere3289_synthesis_demo_dependency_table_matches_runtime(
    tmp_path, monkeypatch, capsys, dry_run: bool, blocked_dep: str, method: str, expect_missing: bool,
):
    """NERE-3289 C4 (#14): --dry-run and real run consistently report missing_optional_dependency per method."""
    from tools import demo_cli

    orig_find_spec = demo_cli.find_spec
    monkeypatch.setattr(demo_cli, "find_spec", lambda name: None if name == blocked_dep else orig_find_spec(name))

    target = tmp_path / f"{blocked_dep}_{method}_{int(dry_run)}"
    argv = ["factor-synthesis-demo", "--method", method, "--output-dir", str(target)]
    if dry_run:
        argv.append("--dry-run")

    rc = main(argv)
    payload = json.loads(capsys.readouterr().out)
    if expect_missing:
        assert rc == 1
        assert payload["ok"] is False
        assert payload["error"]["code"] == "missing_optional_dependency"
        assert blocked_dep in payload["error"]["message"]
        assert "[synthesis]" in payload["error"]["fix"]
        assert not target.exists()
    else:
        assert rc == 0
        assert payload["ok"] is True


@pytest.mark.parametrize("method", ["pearson", "spearman"])
@pytest.mark.parametrize("unknown_pair_value", [0.0, 1.0])
def test_nere3614_corr_guard_filter_and_sanitize_contracts(method: str, unknown_pair_value: float):
    """NERE-3614: shared guard drops degenerate columns in order and sanitizes undefined pairs without mutating cache."""
    from factor_synthesis.preselection._corr_guard import (
        filter_informative_columns,
        sanitize_abs_correlation,
    )

    df = pd.DataFrame(
        {
            "good_left": [1.0, 2.0, 3.0, np.nan, np.nan, np.nan],
            "const_col": [5.0, 5.0, 5.0, 5.0, 5.0, 5.0],
            "all_nan": [np.nan] * 6,
            "one_finite": [1.0, np.nan, np.inf, -np.inf, np.nan, np.nan],
            "const_with_inf": [2.0, 2.0, np.inf, 2.0, -np.inf, 2.0],
            "good_right": [np.nan, np.nan, np.nan, 4.0, 5.0, 6.0],
        }
    )
    valid, dropped = filter_informative_columns(
        df,
        ["missing_col", "good_left", "const_col", "all_nan", "one_finite", "const_with_inf", "good_right", "good_left"],
    )
    assert valid == ["good_left", "good_right"]
    assert dropped == ["missing_col", "const_col", "all_nan", "one_finite", "const_with_inf"]

    sanitized = sanitize_abs_correlation(
        df, valid, method=method, unknown_pair_value=unknown_pair_value
    )
    assert sanitized.undefined_pair_count == 1
    assert sanitized.undefined_pairs == (("good_left", "good_right"),)
    assert np.allclose(np.diag(sanitized.matrix), 1.0)
    assert sanitized.matrix[0, 1] == pytest.approx(unknown_pair_value)
    assert sanitized.matrix[1, 0] == pytest.approx(unknown_pair_value)

    raw_cached = np.array([[1.0, np.nan], [np.nan, 1.0]], dtype=float)
    sanitized_from_cache = sanitize_abs_correlation(
        df, valid, method=method, unknown_pair_value=unknown_pair_value, precomputed_abs_corr=raw_cached
    )
    assert sanitized_from_cache.undefined_pair_count == 1
    assert np.isnan(raw_cached[0, 1]) and np.isnan(raw_cached[1, 0])


@pytest.mark.parametrize(
    "perm",
    [
        ("A", "B", "C"),
        ("A", "C", "B"),
        ("B", "A", "C"),
        ("B", "C", "A"),
        ("C", "A", "B"),
        ("C", "B", "A"),
    ],
)
def test_nere3614_c1_barra_cross_group_ordering_and_constant_drop(tmp_path, perm):
    """NERE-3614 C1 (#11): Barra cross-group filter is permutation-invariant, drops constants, and bottoms NaN scores."""
    from factor_synthesis.preselection.barra_grouped_strategy import BarraGroupedPreSelector

    dates = pd.date_range("2024-01-01", periods=6, freq="B")
    idx = pd.MultiIndex.from_product([dates, ["S0", "S1", "S2"]], names=["date", "stock_code"])
    vals = np.arange(len(idx), dtype=float)
    X = pd.DataFrame({"A": vals, "B": vals, "C": np.ones(len(idx), dtype=float)}, index=idx)

    cfg_path = tmp_path / "barra.json"
    cfg_path.write_text(
        json.dumps(
            {
                "groups": {
                    "g1": {"enabled": True, "factors": ["A", "C"]},
                    "g2": {"enabled": True, "factors": ["B"]},
                },
                "cross_group_settings": {
                    "final_correlation_filter": {"enabled": True, "max_correlation": 0.7}
                },
            }
        ),
        encoding="utf-8",
    )
    selector = BarraGroupedPreSelector(config_path=str(cfg_path))
    selector._group_reports = {
        "g1": pd.DataFrame({"factor_name": ["A", "C"], "abs_ic": [np.nan, 0.1]}),
        "g2": pd.DataFrame({"factor_name": ["B"], "selection_probability": [0.9]}),
    }

    cols = list(perm)
    kept = selector._filter_cross_group_correlation(X[cols], cols, threshold=0.7)
    assert kept == ["B"]

    # Supplement path must neither resurrect constant C nor violate correlation cap with A.
    y = pd.Series(vals, index=idx)
    supplemented = selector._supplement_factors(X, y, kept, min_count=3)
    assert supplemented == ["B"]


@pytest.mark.parametrize("scenario", ["dimensionless_rank", "disjoint_pair_conservative"])
def test_nere3614_barra_d1_d2_dimensionless_rank_and_disjoint_pair(tmp_path, scenario: str):
    """NERE-3614 D1/D2 (#11): within-group percentile rank normalizes cross-group metrics and blocks disjoint NaN pairs."""
    from factor_synthesis.preselection.barra_grouped_strategy import BarraGroupedPreSelector

    dates = pd.date_range("2024-01-01", periods=6, freq="B")
    idx = pd.MultiIndex.from_product([dates, ["S0", "S1", "S2"]], names=["date", "stock_code"])
    base = np.arange(len(idx), dtype=float)

    cfg_path = tmp_path / "barra.json"
    cfg_path.write_text(
        json.dumps({"groups": {"g1": {"enabled": True, "factors": []}, "g2": {"enabled": True, "factors": []}}}),
        encoding="utf-8",
    )
    selector = BarraGroupedPreSelector(config_path=str(cfg_path))

    if scenario == "dimensionless_rank":
        # g1_high (abs_ic=0.08, rank=1.0) must beat g2_low (selection_probability=0.60, rank=0.5)
        # even though raw 0.08 < 0.60.
        X = pd.DataFrame(
            {
                "g1_low": np.sin(base),
                "g1_high": base,
                "g2_low": base * 2.0 + 1.0,
                "g2_high": np.cos(base),
            },
            index=idx,
        )
        selector._group_reports = {
            "g1": pd.DataFrame({"factor_name": ["g1_low", "g1_high"], "abs_ic": [0.02, 0.08]}),
            "g2": pd.DataFrame({"factor_name": ["g2_low", "g2_high"], "selection_probability": [0.60, 0.90]}),
        }
        kept = selector._filter_cross_group_correlation(X, ["g2_low", "g1_high"], threshold=0.7)
        assert kept == ["g1_high"]
    else:
        left = np.where(np.arange(len(idx)) < 9, base, np.nan)
        right = np.where(np.arange(len(idx)) >= 9, base, np.nan)
        X = pd.DataFrame({"f_left": left, "f_right": right}, index=idx)
        selector._group_reports = {
            "g1": pd.DataFrame({"factor_name": ["f_left"], "abs_ic": [0.10]}),
            "g2": pd.DataFrame({"factor_name": ["f_right"], "abs_ic": [0.05]}),
        }
        kept = selector._filter_cross_group_correlation(X, ["f_right", "f_left"], threshold=0.7)
        assert kept == ["f_left"]


@pytest.mark.parametrize("strict_no_fallback", [False, True])
@pytest.mark.parametrize("bypass_global_cache", [True, False])
def test_nere3614_c2_hierarchical_clustering_disjoint_support_and_constant_drop(
    caplog, strict_no_fallback: bool, bypass_global_cache: bool
):
    """NERE-3614 C2 (#12): disjoint support clusters without TopN fallback in normal mode and raises in strict mode."""
    from factor_synthesis.preselection._corr_guard import UndefinedCorrelationPairError
    from factor_synthesis.preselection.base import reset_global_cache
    from factor_synthesis.preselection.hierarchical_clustering_strategy import (
        HierarchicalClusteringStrategy,
    )

    reset_global_cache()
    dates = pd.date_range("2024-01-01", periods=2, freq="B")
    stocks = [f"S{i:02d}" for i in range(12)]
    idx = pd.MultiIndex.from_product([dates, stocks], names=["date", "stock_code"])
    rng = np.random.default_rng(7)
    y = pd.Series(np.tile(np.arange(12, dtype=float), 2), index=idx)

    cols = {}
    for i in range(5):
        col = np.full(len(idx), np.nan)
        col[:12] = np.arange(12, dtype=float) + rng.normal(0.0, 0.1, 12)
        cols[f"d1_f{i}"] = col
    for i in range(5):
        col = np.full(len(idx), np.nan)
        col[12:] = np.arange(12, dtype=float) + rng.normal(0.0, 0.1, 12)
        cols[f"d2_f{i}"] = col
    X = pd.DataFrame(cols, index=idx)

    # Pre-warm cache in normal mode when testing cached strict mode to verify cache is never mutated.
    if strict_no_fallback and not bypass_global_cache:
        warmup = HierarchicalClusteringStrategy(
            {
                "enabled": True,
                "n_clusters": 2,
                "linkage_method": "ward",
                "correlation_method": "spearman",
                "selection_metric": "ic",
                "min_metric_threshold": 0.5,
                "fallback_top_n": 10,
                "bypass_global_cache": False,
                "strict_no_fallback": False,
            }
        )
        assert len(warmup.select(X, y)) == 2

    strategy = HierarchicalClusteringStrategy(
        {
            "enabled": True,
            "n_clusters": 2,
            "linkage_method": "ward",
            "correlation_method": "spearman",
            "selection_metric": "ic",
            "min_metric_threshold": 0.5,
            "fallback_top_n": 10,
            "bypass_global_cache": bypass_global_cache,
            "strict_no_fallback": strict_no_fallback,
        }
    )

    if strict_no_fallback:
        with pytest.raises(UndefinedCorrelationPairError, match="undefined_pair_count=25"):
            strategy.select(X, y)
    else:
        with caplog.at_level(logging.WARNING):
            selected = strategy.select(X, y)
        assert len(selected) == 2
        assert any(name.startswith("d1_") for name in selected)
        assert any(name.startswith("d2_") for name in selected)
        assert strategy.get_performance_report().attrs["undefined_pair_count"] == 25
        assert "undefined_pair_count=25" in caplog.text

        # Direct distance matrix check with an injected constant column: constant must be dropped
        # and cross-batch distances must equal 1.0 with zero diagonal.
        X_with_const = X.assign(z_const=7.0)
        dist, factor_names = strategy._compute_correlation_distance(X_with_const)
        assert "z_const" not in factor_names and len(factor_names) == 10
        assert np.isfinite(dist).all()
        assert np.allclose(np.diag(dist), 0.0)
        assert np.allclose(dist, dist.T)
        d1_idx = factor_names.index("d1_f0")
        d2_idx = factor_names.index("d2_f0")
        assert dist[d1_idx, d2_idx] == pytest.approx(1.0)


@pytest.mark.parametrize(
    "case_id, max_corr, expected",
    [
        ("fallback_constant_with_cap", 0.7, ["good"]),
        ("fallback_constant_no_cap", None, ["good"]),
        ("disjoint_pair_conservative", 0.7, ["f_left"]),
    ],
)
def test_nere3614_c3_volatility_regime_constant_and_disjoint_guard(
    caplog, case_id: str, max_corr: float | None, expected: list[str]
):
    """NERE-3614 C3 (#13): volatility preselection drops constants in fallback and blocks disjoint NaN pairs."""
    from factor_synthesis.preselection.volatility_regime_strategy import (
        VolatilityBucketConsensusPreSelectionStrategy,
    )

    if case_id.startswith("fallback_constant"):
        dates = pd.date_range("2024-01-01", periods=3, freq="B")
        idx = pd.MultiIndex.from_product([dates, ["S0", "S1", "S2", "S3"]], names=["date", "stock_code"])
        X = pd.DataFrame(
            {"good": np.arange(len(idx), dtype=float), "constant": np.ones(len(idx), dtype=float)},
            index=idx,
        )
        y = pd.Series(np.tile([1.0, 2.0, 3.0, 4.0], 3), index=idx)
        cfg = {"enabled": True, "metrics": {"max_correlation": max_corr}}
        selected = VolatilityBucketConsensusPreSelectionStrategy(cfg).select(X, y)
        assert selected == expected
    else:
        dates = pd.date_range("2024-01-01", periods=6, freq="B")
        stocks = [f"S{i}" for i in range(6)]
        idx = pd.MultiIndex.from_product([dates, stocks], names=["date", "stock_code"])
        scales = np.repeat([1.0, 1.0, 1.0, 5.0, 5.0, 5.0], 6)
        y = pd.Series(np.tile([1.0, 2.0, 3.0, 1.0, 2.0, 3.0], 6) * scales, index=idx)
        X = pd.DataFrame(
            {
                "f_left": np.tile([1.0, 2.0, 3.0, np.nan, np.nan, np.nan], 6),
                "f_right": np.tile([np.nan, np.nan, np.nan, 1.0, 2.0, 3.0], 6),
            },
            index=idx,
        )
        strategy = VolatilityBucketConsensusPreSelectionStrategy(
            {
                "enabled": True,
                "metrics": {"min_abs_ic": 0.5, "min_regimes": 2, "max_correlation": max_corr},
                "min_bucket_dates": 3,
                "min_bucket_samples": 9,
                "regime_quantiles": [0.5],
            }
        )
        with caplog.at_level(logging.WARNING):
            selected = strategy.select(X, y)
        assert selected == expected
        assert "undefined_pair_count=1" in caplog.text


@pytest.mark.parametrize("strategy_kind", ["barra", "hierarchical", "volatility"])
def test_nere3614_preselection_i1_prefix_and_i4_reentry_invariants(tmp_path, strategy_kind: str):
    """NERE-3614/NERE-3645 I1/I4: real-pipeline prefix invariance under future perturbations and pool exit/re-entry."""
    from factor_synthesis.core.factor_ops import apply_feature_preprocessing
    from factor_synthesis.pipeline import run_pca_synthesis
    from factor_synthesis.preselection.base import reset_global_cache
    from factor_synthesis.preselection.hierarchical_clustering_strategy import (
        HierarchicalClusteringStrategy,
    )

    reset_global_cache()
    dates = pd.date_range("2024-01-01", periods=16, freq="B")
    stocks = [f"S{i:02d}" for i in range(12)]
    idx = pd.MultiIndex.from_product([dates, stocks], names=["date", "stock_code"])
    rng = np.random.default_rng(19)

    date_pos = np.repeat(np.arange(len(dates)), len(stocks))
    scales = np.where((date_pos % 2) == 0, 1.0, 4.0)
    stock_ramp = np.tile(np.linspace(-1.0, 1.0, len(stocks)), len(dates))
    stock_even = np.tile(np.cos(np.linspace(0.0, 2.0 * np.pi, len(stocks))), len(dates))
    y_full = pd.Series(
        (stock_ramp + 0.6 * stock_even) * scales + rng.normal(0.0, 0.05, len(idx)),
        index=idx,
    )

    # I4 lifecycle: f_reentry active in [0..3] & [8..15], NaN in [4..7]; f_mid active only in [4..7] (disjoint).
    reentry_mask = (date_pos < 4) | (date_pos >= 8)
    mid_mask = (date_pos >= 4) & (date_pos < 8)
    X_full = pd.DataFrame(
        {
            "f_reentry": np.where(reentry_mask, stock_ramp + rng.normal(0.0, 0.02, len(idx)), np.nan),
            "f_mid": np.where(mid_mask, stock_ramp + rng.normal(0.0, 0.02, len(idx)), np.nan),
            "f_orth": stock_even + rng.normal(0.0, 0.02, len(idx)),
            "f_const": np.full(len(idx), 3.14),
            "f_alt": rng.normal(0.0, 1.0, len(idx)),
        },
        index=idx,
    )

    cutoff = dates[9]
    predict_start = dates[10]
    future_mask = X_full.index.get_level_values("date") > cutoff
    future_sign = np.where(stock_ramp[future_mask] >= 0.0, 1.0, -1.0)
    X_mut = X_full.copy()
    y_mut = y_full.copy()
    X_mut.loc[future_mask, :] = 1e6
    X_mut.loc[future_mask, "f_const"] = 1e6 * future_sign
    X_mut.loc[future_mask, "f_alt"] = -1e6 * future_sign
    y_mut.loc[future_mask] = -1e6 * future_sign

    X_trunc = X_full.loc[:predict_start].copy()
    y_trunc = y_full.loc[:cutoff].copy()
    assert X_mut.index.get_level_values("date").max() > X_trunc.index.get_level_values("date").max()

    next_after_last = dates[-1] + pd.offsets.BDay(1)
    label_exits_full = {
        str(dates[i].date()): str((dates[i + 1] if i + 1 < len(dates) else next_after_last).date())
        for i in range(len(dates))
    }
    label_exits_trunc = {str(d.date()): label_exits_full[str(d.date())] for d in dates[:10]}
    y_trunc.attrs["label_exit_dates"] = label_exits_trunc
    y_mut.attrs["label_exit_dates"] = label_exits_full

    if strategy_kind in ("barra", "volatility"):
        context = SimpleNamespace(
            logger=logging.getLogger(__name__),
            config={"rolling_window": {"predict_window_days": 10, "min_train_samples": 10}},
            _apply_feature_preprocessing=apply_feature_preprocessing,
        )
        if strategy_kind == "barra":
            cfg_path = tmp_path / "barra_i1.json"
            cfg_path.write_text(
                json.dumps(
                    {
                        "default_strategy": {
                            "method": "ic_ir",
                            "min_abs_ic": 0.4,
                            "min_abs_ir": 0.0,
                            "max_correlation": 0.7,
                            "top_n_per_group": 2,
                        },
                        "groups": {
                            "g1": {"enabled": True, "factors": ["f_reentry", "f_const"]},
                            "g2": {"enabled": True, "factors": ["f_mid", "f_orth", "f_alt"]},
                        },
                        "cross_group_settings": {
                            "final_correlation_filter": {"enabled": True, "max_correlation": 0.7}
                        },
                    }
                ),
                encoding="utf-8",
            )
            pre_sel_cfg = {
                "enabled": True,
                "strategy": "barra_grouped",
                "config_path": str(cfg_path),
                "cross_group_correlation_filter": {"enabled": True, "max_correlation": 0.7},
            }
        else:
            pre_sel_cfg = {
                "enabled": True,
                "strategy": "volatility_bucket_consensus",
                "metrics": {"min_abs_ic": 0.4, "min_regimes": 2, "max_correlation": 0.7},
                "min_bucket_dates": 2,
                "min_bucket_samples": 12,
                "regime_quantiles": [0.5],
            }

        train_start = str(dates[0].date())
        train_end = str(cutoff.date())
        base_cfg = {
            "method": "pca",
            "n_components": 2,
            "standardize": True,
            "pre_selection": pre_sel_cfg,
        }

        from factor_synthesis.preselection import get_preselection_strategy

        reset_global_cache()
        _, cold = run_pca_synthesis(
            context,
            X_trunc,
            y_trunc,
            train_start,
            train_end,
            {**base_cfg, "_label_exit_dates": label_exits_trunc},
        )
        # Prove future perturbations materially alter un-truncated selection and warm global cache.
        full_mut_selected = get_preselection_strategy(
            pre_sel_cfg["strategy"], pre_sel_cfg, context.logger
        ).select(X_mut, y_mut)
        assert full_mut_selected != cold["feature_names"]
        _, warm = run_pca_synthesis(
            context,
            X_mut,
            y_mut,
            train_start,
            train_end,
            {**base_cfg, "_label_exit_dates": label_exits_full},
        )

        assert cold["feature_names"] == warm["feature_names"]
        assert len(cold["feature_names"]) >= 2
        assert "f_const" not in cold["feature_names"]
        assert "f_orth" in cold["feature_names"]
        assert not ({"f_reentry", "f_mid"} <= set(cold["feature_names"]))
        assert cold["n_train_samples"] == warm["n_train_samples"]
        np.testing.assert_allclose(cold["components"], warm["components"], rtol=0.0, atol=1e-12)
    else:
        # Build 10-column panel for hierarchical clustering with reentry/mid disjoint batches + constant.
        hc_cols = {}
        for i in range(5):
            hc_cols[f"r{i}"] = np.where(reentry_mask, stock_ramp + rng.normal(0.0, 0.05, len(idx)), np.nan)
            hc_cols[f"m{i}"] = np.where(mid_mask, stock_ramp + rng.normal(0.0, 0.05, len(idx)), np.nan)
        hc_cols["z_const"] = np.full(len(idx), 1.0)
        X_hc_full = pd.DataFrame(hc_cols, index=idx)
        X_hc_mut = X_hc_full.copy()
        X_hc_mut.loc[future_mask, :] = 1e6

        cfg = {
            "enabled": True,
            "n_clusters": 2,
            "linkage_method": "ward",
            "correlation_method": "spearman",
            "selection_metric": "ic",
            "min_metric_threshold": 0.5,
            "fallback_top_n": 10,
            "bypass_global_cache": False,
        }
        # Record cold-cache prefix baseline first, warm cache on perturbed future window,
        # then verify prefix selection matches cold baseline identically.
        reset_global_cache()
        cold_prefix = HierarchicalClusteringStrategy(cfg).select(X_hc_full.loc[:cutoff], y_trunc)
        reset_global_cache()
        _ = HierarchicalClusteringStrategy(cfg).select(X_hc_mut, y_mut)
        warm_prefix = HierarchicalClusteringStrategy(cfg).select(X_hc_full.loc[:cutoff], y_trunc)
        assert warm_prefix == cold_prefix and len(cold_prefix) == 2 and "z_const" not in cold_prefix


@pytest.mark.parametrize("path", ["cross", "supplement", "volatility"])
def test_nere3614_unknown_pair_is_rejected_at_unit_cap(tmp_path, path: str):
    """NERE-3614 R1 P1-1: undefined correlation pairs are rejected even when max_correlation == 1.0."""
    from factor_synthesis.preselection.barra_grouped_strategy import BarraGroupedPreSelector
    from factor_synthesis.preselection.volatility_regime_strategy import (
        VolatilityBucketConsensusPreSelectionStrategy,
    )

    X = pd.DataFrame(
        {"left": [1.0, 2.0, np.nan, np.nan], "right": [np.nan, np.nan, 1.0, 2.0]}
    )
    cols = list(X)
    if path == "volatility":
        got = VolatilityBucketConsensusPreSelectionStrategy({})._filter_by_correlation(X, cols, 1.0)
    else:
        cfg = tmp_path / "groups.json"
        cfg.write_text('{"groups": {}}', encoding="utf-8")
        sel = BarraGroupedPreSelector(
            str(cfg), cross_group_config={"enabled": True, "max_correlation": 1.0}
        )
        sel._group_reports = {"g": pd.DataFrame({"factor_name": ["right"], "abs_ic": [0.9]})}
        got = (
            sel._filter_cross_group_correlation(X, cols, 1.0)
            if path == "cross"
            else sel._supplement_factors(X, X["left"], ["left"], 2)
        )
    assert len(got) == 1

    # Known finite pair with |corr| == 1.0 still obeys <= 1.0 cap.
    X_known = pd.DataFrame({"left": [1.0, 2.0, 3.0], "right": [2.0, 4.0, 6.0]})
    if path == "volatility":
        assert VolatilityBucketConsensusPreSelectionStrategy({})._filter_by_correlation(X_known, cols, 1.0) == cols
    else:
        got_known = (
            sel._filter_cross_group_correlation(X_known, cols, 1.0)
            if path == "cross"
            else sel._supplement_factors(X_known, X_known["left"], ["left"], 2)
        )
        assert len(got_known) == 2


@pytest.mark.parametrize("order", [("g1", "g2"), ("g2", "g1")])
def test_nere3614_barra_supplement_ranks_across_groups(tmp_path, order):
    """NERE-3614 R1 P1-2: Barra supplement ranks across all groups with D2 percentile rank and NaN bottoming."""
    from factor_synthesis.preselection.barra_grouped_strategy import BarraGroupedPreSelector

    cfg = tmp_path / "groups.json"
    cfg.write_text('{"groups": {}}', encoding="utf-8")
    selector = BarraGroupedPreSelector(str(cfg))
    X = pd.DataFrame({"left": [1.0, 2.0, 3.0], "right": [3.0, 1.0, 2.0]})
    reports = {
        "g1": pd.DataFrame({"factor_name": ["left"], "abs_ic": [np.nan]}),
        "g2": pd.DataFrame({"factor_name": ["right"], "selection_probability": [0.9]}),
    }
    selector._group_reports = {key: reports[key] for key in order}
    assert selector._supplement_factors(X, X["right"], [], 1) == ["right"]


def test_nere3614_barra_disabled_corr_ignores_null_threshold(tmp_path):
    """NERE-3614 R1 P1-3: disabled cross-group correlation filter ignores max_correlation=None."""
    from factor_synthesis.preselection.barra_grouped_strategy import BarraGroupedPreSelector

    cfg = tmp_path / "groups.json"
    cfg.write_text('{"groups": {}}', encoding="utf-8")
    selector = BarraGroupedPreSelector(
        str(cfg), cross_group_config={"enabled": False, "max_correlation": None}
    )
    X = pd.DataFrame({"a": [1.0, 2.0]})
    assert selector.select(X, X["a"]) == []


@pytest.mark.parametrize("future_scale", [1e6, -1e6])
def test_nere3614_i1_hierarchical_prefix_cache_and_nested_cutoff(future_scale: float):
    """NERE-3614 R1 P1-4 (I1): cold vs future-warmed cache prefix invariance and real nested-fold cutoff isolation."""
    from factor_synthesis.preselection.base import reset_global_cache
    from factor_synthesis.preselection.hierarchical_clustering_strategy import (
        HierarchicalClusteringStrategy,
        select_nested_fold_representatives,
    )

    # Part 1: Cache path — cold prefix baseline vs full window changed by future vs warm prefix.
    reset_global_cache()
    prefix = pd.DataFrame({"a": [1.0, 2.0, np.nan, np.nan], "b": [np.nan, np.nan, 3.0, 4.0]})
    future = pd.DataFrame({"a": [future_scale, 2.0 * future_scale], "b": [future_scale, 2.0 * future_scale]})
    cfg = {"correlation_method": "spearman", "bypass_global_cache": False}

    def distance(frame: pd.DataFrame) -> np.ndarray:
        return HierarchicalClusteringStrategy(cfg)._compute_correlation_distance(frame)[0]

    cold = distance(prefix)
    assert cold[0, 1] == pytest.approx(1.0)
    reset_global_cache()
    assert distance(pd.concat([prefix, future], ignore_index=True))[0, 1] == pytest.approx(0.0)
    np.testing.assert_array_equal(distance(prefix), cold)

    # Part 2: Real training-cutoff entrypoint receiving full panels with perturbed future validation rows.
    dates = pd.date_range("2024-01-01", periods=6, freq="B")
    stocks = [f"S{i:02d}" for i in range(12)]
    idx = pd.MultiIndex.from_product([dates, stocks], names=["date", "stock_code"])
    rng = np.random.default_rng(23)
    ramp = np.tile(np.arange(12, dtype=float), 6)
    y_full = pd.Series(ramp + rng.normal(0.0, 0.05, len(idx)), index=idx)
    X_full = pd.DataFrame(
        {
            f"f{i}": (ramp if i < 5 else -ramp) + rng.normal(0.0, 0.1 * (i + 1), len(idx))
            for i in range(10)
        },
        index=idx,
    )
    train_mask = idx.get_level_values("date") <= dates[3]
    train_idx = np.flatnonzero(train_mask)
    valid_idx = np.flatnonzero(~train_mask)

    X_mut = X_full.copy()
    y_mut = y_full.copy()
    # Perturb future rows so full-window correlation flips sharply while training prefix is untouched.
    X_mut.iloc[valid_idx] = future_scale * np.arange(1, len(valid_idx) + 1)[:, None]
    y_mut.iloc[valid_idx] = -future_scale

    nested_cfg = {
        "enabled": True,
        "linkage_method": "ward",
        "correlation_method": "spearman",
        "selection_metric": "ic",
        "min_metric_threshold": 0.3,
        "nested_distance_thresholds": [0.2, 0.5, 0.8],
    }
    full_dist_base = distance(X_full)
    full_dist_mut = distance(X_mut)
    assert not np.allclose(full_dist_base, full_dist_mut)

    res_base = select_nested_fold_representatives(X_full, y_full, [(train_idx, valid_idx)], nested_cfg)
    res_mut = select_nested_fold_representatives(X_mut, y_mut, [(train_idx, valid_idx)], nested_cfg)
    assert res_base == res_mut


@pytest.mark.parametrize("off_pool_value", [-1e6, 1e6])
def test_nere3614_i4_volatility_pool_reentry_does_not_count_off_pool_rows(off_pool_value: float):
    """NERE-3614 R1 P1-5 (I4): single asset exiting and re-entering pool matches physically removed reference."""
    from factor_synthesis.preselection.volatility_regime_strategy import (
        VolatilityBucketConsensusPreSelectionStrategy as Strategy,
    )

    dates = pd.date_range("2024-01-01", periods=6)
    idx = pd.MultiIndex.from_product([dates, list("ABCD")], names=["date", "stock_code"])
    y = pd.Series(np.tile([1.0, 2.0, 3.0, 4.0], 6) * np.repeat([1, 1, 1, 5, 5, 5], 4), index=idx)
    X = y.to_frame("good")
    off = idx.get_level_values("date").isin(dates[1:3]) & (idx.get_level_values(1) == "D")
    X.loc[off, "good"] = off_pool_value

    cfg = {"regime_quantiles": [0.5], "min_bucket_dates": 3, "min_bucket_samples": 9}
    actual, reference = Strategy(cfg), Strategy(cfg)
    assert actual.select(X, y.mask(off)) == reference.select(X.loc[~off], y.loc[~off]) == ["good"]
    counts = ["regime_0_low_n_obs", "regime_1_high_n_obs"]
    assert actual.get_performance_report().loc[0, counts].tolist() == [10, 12]
    pd.testing.assert_frame_equal(actual.get_performance_report(), reference.get_performance_report())


@pytest.mark.parametrize(
    "case_id, strict_no_fallback",
    [
        ("all_degenerate_lt10", False),
        ("all_degenerate_lt10", True),
        ("mixed_lt10_ranked", False),
        ("mixed_lt10_empty_metrics", False),
        ("mixed_lt10_strict", True),
        ("ten_total_lt10_valid", False),
        ("ten_total_lt10_valid", True),
    ],
)
def test_nere3645_cb3_hierarchical_entry_and_fallback_drop_degenerate_columns(
    case_id: str, strict_no_fallback: bool
):
    """NERE-3645 CB-3 (C1/C2): hierarchical entry and fallback paths enforce D1 column filtering and strict mode."""
    from factor_synthesis.preselection.hierarchical_clustering_strategy import (
        HierarchicalClusteringStrategy,
    )

    dates = pd.date_range("2024-01-01", periods=2, freq="B")
    stocks = [f"S{i:02d}" for i in range(12)]
    idx = pd.MultiIndex.from_product([dates, stocks], names=["date", "stock_code"])
    ramp = np.tile(np.arange(12, dtype=float), 2)
    y = pd.Series(ramp, index=idx)

    if case_id == "all_degenerate_lt10":
        X = pd.DataFrame({"constant": 1.0, "empty": np.nan}, index=idx)
    elif case_id == "mixed_lt10_empty_metrics":
        # Fewer than 10 stocks per date forces _calculate_metrics_for_factors to return empty metrics_df.
        small_idx = pd.MultiIndex.from_product([dates, stocks[:4]], names=["date", "stock_code"])
        X = pd.DataFrame(
            {
                "constant": 1.0,
                "empty": np.nan,
                "valid_a": np.arange(len(small_idx), dtype=float),
                "valid_b": np.arange(len(small_idx), dtype=float) * 2.0,
            },
            index=small_idx,
        )
        y = pd.Series(np.arange(len(small_idx), dtype=float), index=small_idx)
    elif case_id == "ten_total_lt10_valid":
        cols = {
            "strong": ramp,
            "weak": np.tile(np.cos(np.linspace(0.0, 2.0 * np.pi, 12)), 2),
        }
        for i in range(4):
            cols[f"const_{i}"] = 1.0
            cols[f"empty_{i}"] = np.nan
        X = pd.DataFrame(cols, index=idx)
    else:
        X = pd.DataFrame(
            {
                "constant": 1.0,
                "empty": np.nan,
                "weak": np.tile(np.cos(np.linspace(0.0, 2.0 * np.pi, 12)), 2),
                "strong": ramp,
            },
            index=idx,
        )

    strategy = HierarchicalClusteringStrategy(
        {
            "enabled": True,
            "n_clusters": 2,
            "selection_metric": "ic",
            "fallback_top_n": 10,
            "strict_no_fallback": strict_no_fallback,
        }
    )

    if strict_no_fallback:
        expected_msg = (
            "no informative non-constant factors remain"
            if case_id == "all_degenerate_lt10"
            else "fewer than 10 factors"
        )
        with pytest.raises(ValueError, match=f"strict nested clustering forbids fallback: {expected_msg}"):
            strategy.select(X, y)
    elif case_id == "all_degenerate_lt10":
        assert strategy.select(X, y) == []
        assert strategy.get_performance_report().attrs["dropped_degenerate_columns"] == ["constant", "empty"]
        assert strategy._fallback_simple_selection(X, y) == []
    elif case_id == "mixed_lt10_empty_metrics":
        assert strategy.select(X, y) == ["valid_a", "valid_b"]
        assert strategy._fallback_simple_selection(X, y) == ["valid_a", "valid_b"]
    else:
        selected = strategy.select(X, y)
        assert selected == ["strong", "weak"]
        assert strategy._fallback_simple_selection(X, y) == ["strong", "weak"]
        assert not any(col.startswith(("const", "empty")) for col in selected)


def _public_training_case(name):
    from pathlib import Path
    from factor_synthesis.core.factor_ops import apply_feature_preprocessing
    from utils.config.schemas.synthesis import SynthesisPresetConfig, load_synthesis_config_dict

    path = Path(__file__).resolve().parents[1] / "config/synthesis/presets" / f"{name}.yaml"
    data = load_synthesis_config_dict(path, schema=SynthesisPresetConfig)
    method = data["synthesis_methods"]["default"]
    columns = data["factor_groups"][method["factor_group"]]["factors"]
    X, y = synthetic_panel()
    X = X.iloc[:, :len(columns)].set_axis(columns, axis=1)
    dates = X.index.get_level_values("date").unique()
    synth = SimpleNamespace(
        frequency="1d", config=dict(data, rolling_window=dict(data["rolling_window"], min_train_samples=10)),
        logger=logging.getLogger(name), _apply_feature_preprocessing=apply_feature_preprocessing,
    )
    return method, (synth, X, y, str(dates[0].date()), str(dates[-21].date()))


@pytest.mark.parametrize("name", ["lasso", "elasticnet"])
def test_public_linear_preset_reaches_ic_fit(name, monkeypatch):
    from factor_synthesis.pipeline import run_lasso_synthesis
    from factor_synthesis.qlib_adapter.qlib_linear_model import QlibLinearWrapper, _resolve_alpha_grid
    from factor_synthesis.orchestration.bundle_emitter import build_lasso_bundle_model
    from utils.strategy_kernel import linear_signal

    cfg, args = _public_training_case(name)
    assert cfg["param_search_metric"] == "ic" and cfg["lasso_n_jobs"] == 1
    assert cfg["method"] == "lasso" and cfg["model_type"] == name
    np.testing.assert_allclose(_resolve_alpha_grid(cfg, args[0].logger), np.geomspace(1e-5, .01, 20))
    # Keep all ratios and all five folds, with a smaller grid for the fast suite.
    cfg = dict(cfg, n_alphas=3)
    ratios = cfg.get("l1_ratio_range", [1.])
    seen = []
    score = QlibLinearWrapper._score_param_grid_cv

    def audit(self, x, y, index, weights, splits, pairs, evaluator, **kwargs):
        assert self.model_type == name and self.n_jobs == 1
        assert evaluator.metric == "ic" and evaluator.target_period == cfg["target_period"]
        assert len(splits) == cfg["lasso_cv_folds"]
        grid = np.geomspace(*cfg["lasso_alpha_range"], cfg["n_alphas"])
        np.testing.assert_allclose(pairs, [(a, r) for a in grid for r in ratios])
        days = index.get_level_values(0)
        raw = args[2].loc[days.unique()]
        ranks = raw.groupby(level=0).rank(pct=True)
        np.testing.assert_allclose(y, ranks - ranks.groupby(level=0).transform("mean"))
        expected = cfg["sample_weight_decay"] ** (days.max() - days).days.to_numpy()
        np.testing.assert_allclose(weights, expected / expected.mean())
        seen.append(len(pairs))
        return score(self, x, y, index, weights, splits, pairs, evaluator, **kwargs)

    fit = QlibLinearWrapper.fit

    def check_estimator(self, *args, **kwargs):
        result = fit(self, *args, **kwargs)
        assert self.model.max_iter == cfg["lasso_max_iter"]
        return result

    monkeypatch.setattr(QlibLinearWrapper, "fit", check_estimator)
    monkeypatch.setattr(QlibLinearWrapper, "_score_param_grid_cv", audit)
    predictions, info = run_lasso_synthesis(*args, cfg)
    assert seen == [info["cv_candidate_count"]] == [3 * len(ratios)]
    assert info["cv_metric"] == "ic" and np.isfinite(info["cv_score"])
    assert info["label_isolation_version"] == "strict_label_exit_v2"
    assert info["preprocess_config"] == cfg["preprocess"]
    assert info["l1_ratio"] in ratios
    assert len(predictions) == 240 and np.isfinite(predictions).all()
    model = build_lasso_bundle_model(
        train_end=args[-1], weights=info["coefficients"], model_info=info,
        synthesis_config=cfg, parent_baseline={},
    )
    for day, scores in predictions.groupby(level=0):
        replay, _ = linear_signal(args[1].loc[day], model)
        pd.testing.assert_series_equal(replay, scores.droplevel(0), check_names=False, atol=1e-9)


@pytest.mark.parametrize("model", ["ridge", "lasso", "elasticnet", "quantile_elasticnet", "lightgbm"])
def test_search_options_reject_wrong_model_and_invalid_values(model, tmp_path):
    from factor_synthesis.qlib_adapter.qlib_linear_model import QlibLinearWrapper
    from utils.config.schemas.synthesis import SynthesisMethodConfig, load_synthesis_config_dict

    cfg = {"factor_group": "f"}
    bad = [("cv_weight_mode", "BAD")]
    keys = ["top_k_size"]
    if model == "lightgbm":
        cfg.update(method=model, lgb_enable_param_search=True)
        wrapper = QlibLGBWrapper
        keys.append("lgb_param_search_top_k")
        bad.append(("param_search_metric", "ic"))
    else:
        cfg.update(method="lasso", model_type=model)
        wrapper = QlibLinearWrapper
        bad.extend([("lgb_param_search_top_k", 2), ("param_search_metric", "rmse"),
                    ("lgb_param_search_metric", "ic")])
    bad.extend((key, k) for key in keys for k in (True, False, 0, -1, 1.5, None))
    path = tmp_path / "method.json"
    for key, value in bad:
        options = {**cfg, key: value}
        path.write_text(json.dumps(options))
        with pytest.raises(ValueError, match=key):
            load_synthesis_config_dict(path, schema=SynthesisMethodConfig)
        with pytest.raises(ValueError, match=key):
            SynthesisMethodConfig.model_validate(options)
        with pytest.raises(ValueError, match=key):
            wrapper(options)


@pytest.mark.parametrize("options", [
    {}, {"lgb_enable_param_search": False}, {"lgb_enable_param_search": True},
], ids=["omitted", "disabled", "enabled"])
def test_search_options_default_linear_model_rejects_lgb_keys(options):
    from factor_synthesis.qlib_adapter.qlib_linear_model import QlibLinearWrapper

    for key, value in [("lgb_param_search_top_k", 2), ("lgb_param_search_metric", "ic")]:
        with pytest.raises(ValueError, match=key):
            QlibLinearWrapper({**options, key: value})


def test_ranker_search_prefix_with_future_perturbation():
    from factor_synthesis.pipeline import run_lightgbm_synthesis

    cfg, (synth, x, y, start, end) = _public_training_case("lightgbm")
    cfg.update(top_k_size=4, lgb_n_jobs=1, lgb_n_estimators=5, lgb_search_cv_folds=2,
               lgb_search_n_candidates=2, lgb_min_child_samples_grid=[5, 20])
    dates = x.index.get_level_values("date")
    cutoff = dates.unique()[-11]
    before, base = run_lightgbm_synthesis(synth, x.loc[:cutoff], y.loc[:cutoff], start, end, cfg)
    x.loc[dates > cutoff] *= -1e6
    y.loc[y.index.get_level_values("date") > cutoff] *= 1e6
    after, changed = run_lightgbm_synthesis(synth, x, y, start, end, cfg)
    assert len(before) == 120 and len(after) == 240
    pd.testing.assert_series_equal(before, after.loc[before.index], check_exact=True)
    assert base["param_search_info"] == changed["param_search_info"]


@pytest.mark.parametrize("k", [1, 8])
def test_search_options_conflicting_k(k):
    from factor_synthesis.qlib_adapter.qlib_lgb_model import validate_search_config
    from utils.config.schemas.synthesis import SynthesisMethodConfig

    cfg = dict(method="lightgbm", factor_group="f", top_k_size=k, lgb_param_search_top_k=4)
    for validate in (SynthesisMethodConfig.model_validate, validate_search_config, QlibLGBWrapper,
                     lambda options: CVMetricEvaluator("top_k", options)):
        with pytest.raises(ValueError, match="top_k_size"):
            validate(cfg)


@pytest.mark.parametrize("options", [
    {"top_k_size": True}, {"lgb_param_search_top_k": -1}, {"cv_weight_mode": "BAD"},
])
def test_search_options_direct_evaluator_rejects_invalid_values(options):
    with pytest.raises(ValueError, match=next(iter(options))):
        CVMetricEvaluator("top_k", options)


def test_search_options_execution_k_independent_and_valid_weight_modes():
    from utils.config.schemas.synthesis import SynthesisMethodConfig

    cfg = dict(method="lasso", factor_group="f", top_k_size=2)
    for mode, expected in [("fixed_k", .15), ("score_weighted", .2)]:
        cfg["cv_weight_mode"] = mode
        SynthesisMethodConfig.model_validate(cfg)
        evaluator = CVMetricEvaluator("top_k", dict(cfg, top_k=1))
        assert evaluator.evaluate([2, 1, 0], [.2, .1, -.3], [0] * 3) == pytest.approx(expected)
    assert CVMetricEvaluator("top_k", {"top_k": 1}).top_k == 10


def test_search_options_top_k_matches_daily_reference():
    rng = np.random.default_rng(3836)
    for k in range(1, 21):
        pred = rng.integers(0, 5, size=(6, 20))
        returns = rng.normal(size=pred.shape)
        returns[1:4, 0] = np.nan
        expected = []
        for scores, values in zip(pred, returns):
            valid = [i for i in range(len(values)) if np.isfinite(values[i])]
            ranked = sorted(valid, key=lambda i: -scores[i])
            expected.append(values[ranked[:k]].mean())
        cfg = dict(lgb_param_search_top_k=k, top_k=99)
        evaluator = CVMetricEvaluator("topk_return", cfg)
        actual = evaluator.evaluate(pred.ravel(), returns.ravel(), np.repeat(np.arange(6), 20))
        assert actual == pytest.approx(np.mean(expected))


@pytest.mark.parametrize("ids", [None, [], ["A", None], ["A", np.nan], ["A", pd.NA],
                                 ["A", ""], ["A", "  "], ["A", "A"]])
def test_net_dsr_validates_identity_before_filtering(ids):
    evaluator = CVMetricEvaluator("net_topk_dsr", {"top_k_size": 1})
    with pytest.raises(ValueError, match="instrument"):
        evaluator.evaluate([1., 0.], [.01, np.nan], [0, 0], ids)


@pytest.mark.parametrize("metric", ["ic", "sharpe"])
def test_no_turnover_metric_accepts_omitted_ids(metric):
    evaluator = CVMetricEvaluator(metric, {"frequency": "1d", "top_k_size": 1})
    score = evaluator.evaluate([3, 2, 1] * 2, [.02, 0, -.01, .01, 0, -.01], [0] * 3 + [1] * 3)
    assert np.isfinite(score)


@pytest.mark.parametrize("ids,fees,golden", [
    ("A" * 20, .001, .661373), ("AB" * 10, .039, .340163),
    ("A" * 5 + "B" * 5 + "A" * 10, .005, .628534),
])
def test_net_dsr_turnover_and_prefix(ids, fees, golden, monkeypatch):
    evaluator = CVMetricEvaluator("net_topk_dsr", {"top_k_size": 1, "cv_cost_rate": .001})
    gross = np.tile([.011, -.009], 10)
    costs = np.array([.001] + [.002 * (a != b) for a, b in zip(ids, ids[1:])])
    assert costs.sum() == pytest.approx(fees)
    observed = []
    score = evaluator._deflated_sharpe_from_returns

    def capture(net):
        observed.append(net.to_numpy())
        return score(net)

    monkeypatch.setattr(evaluator, "_deflated_sharpe_from_returns", capture)
    dates = np.arange(20)
    actual = evaluator.evaluate(np.ones(20), gross, dates, list(ids))
    np.testing.assert_allclose(observed[-1], gross - costs, atol=1e-15)
    assert actual == pytest.approx(golden, abs=1e-6)
    for stop in (5, 10, 13):
        evaluator.evaluate(np.ones(stop), gross[:stop], dates[:stop], list(ids[:stop]))
        changed = gross.copy()
        changed[stop:] *= -1e6
        evaluator.evaluate(np.ones(20), changed, dates, list(ids[:stop] + "Z" * (20 - stop)))
        np.testing.assert_array_equal(observed[-1][:stop], observed[-2])
        np.testing.assert_array_equal(observed[-2], observed[0][:stop])


@pytest.mark.parametrize("runtime,k_keys", [
    pytest.param(False, "lgb", id="yaml"), pytest.param(True, "lgb", id="json"),
    (True, "both"), (True, "generic"),
])
def test_public_ranker_preset_reaches_native_fit(tmp_path, monkeypatch, runtime, k_keys):
    from factor_synthesis.pipeline import run_lightgbm_synthesis
    from utils.config.schemas.synthesis import load_synthesis_config_dict

    cfg, args = _public_training_case("lightgbm")
    if k_keys != "lgb":
        cfg["top_k_size"] = cfg["lgb_param_search_top_k"]
    if k_keys == "generic":
        del cfg["lgb_param_search_top_k"]
    if runtime:
        file = tmp_path / "runtime.json"
        method = dict(cfg, target_winsorize=True, target_winsorize_lower=.2,
                      target_winsorize_upper=.8, sample_weight_ic_based=True,
                      lgb_search_n_candidates=1, lgb_search_cv_folds=2, lgb_validation_fraction=.25)
        file.write_text(json.dumps({"synthesis_methods": {"m": method}}))
        cfg = load_synthesis_config_dict(file)["synthesis_methods"]["m"]
    fits, metrics = [], []
    fit = QlibLGBWrapper._fit_with_native
    evaluate = CVMetricEvaluator.evaluate

    def check_top_k(self, pred, truth, dates, instruments):
        value = evaluate(self, pred, truth, dates, instruments)
        assert self.top_k == 4
        if not metrics:
            assert self.target_period == cfg["target_period"]
            # Independent daily Top-K mean, preserving input order for ties.
            raw = args[2].loc[dates.unique()].to_numpy().reshape(-1, 12)
            order = np.argsort(-pred.reshape(-1, 12), axis=1, kind="stable")
            expected = np.take_along_axis(raw, order[:, :4], axis=1).mean()
            assert value == pytest.approx(expected)
        metrics.append(value)
        return value

    def record(self, x, y, xv, yv, w, **kwargs):
        result = fit(self, x, y, xv, yv, w, **kwargs)
        history = self.model.evals_result_["valid"]
        rounds = len(next(iter(history.values())))
        assert rounds == min(cfg["lgb_n_estimators"],
                             self.model.best_iteration_ + cfg["lgb_early_stopping_rounds"])
        fits.append((x, y, w, self.model.get_params()))
        return result

    monkeypatch.setattr(CVMetricEvaluator, "evaluate", check_top_k)
    monkeypatch.setattr(QlibLGBWrapper, "_fit_with_native", record)
    scores, info = run_lightgbm_synthesis(*args, dict(cfg, lgb_n_jobs=1))
    search = info["param_search_info"]
    assert len(scores) == 240 and np.isfinite(scores).all()
    assert info["label_isolation_version"] == "strict_label_exit_v2"
    assert search["metric"] == cfg["lgb_param_search_metric"] == "topk_return"
    assert search["n_folds"] == cfg["lgb_search_cv_folds"]
    assert search["n_evaluated"] == cfg["lgb_search_n_candidates"]
    assert len(fits) == search["n_folds"] * search["n_evaluated"] + 1
    assert len(metrics) == 2 * (len(fits) - 1)
    assert info["lgb_params"] == search["top3_results"][0]["params"]
    for x, y, w, params in fits:
        for key in ("objective", "metric", "linear_tree"):
            assert params[key] == cfg[key]
        for key in ("n_estimators", "reg_alpha", "reg_lambda", "feature_fraction",
                    "bagging_fraction", "bagging_freq"):
            assert params[key] == cfg["lgb_" + key]
        for key, grid in (("learning_rate", "lr"), ("max_depth", "max_depth"),
                          ("num_leaves", "num_leaves"), ("min_child_samples", "min_child_samples")):
            assert params[key] in cfg[f"lgb_{grid}_grid"]
        assert params["eval_at"] == cfg["ndcg_eval_at"]
        assert params["monotone_constraints"] == [cfg["monotone_constraints"][c] for c in x]
    x, y, w, _ = fits[-1]
    assert len(x) == (708 if runtime else 756)
    assert cfg["lgb_max_overfitting_gap"] == 0.
    days = x.index.get_level_values(0)
    raw = args[2].loc[days.unique()].set_axis(x.index)
    target = raw.clip(*raw.quantile([.2, .8])) if runtime else raw
    labels = (target.groupby(level=0).rank(pct=True) * 4.99).astype(int)
    np.testing.assert_array_equal(y, labels)
    expected = .5 ** ((days.max() - days).days.to_numpy() / cfg["sample_weight_half_life"])
    if runtime:
        ic = x.groupby(level=0).apply(lambda group: group.corrwith(raw.loc[group.index]).mean())
        expected *= 1 + 10 * ic.clip(lower=0).reindex(days).to_numpy()
    np.testing.assert_allclose(w, expected / expected.mean())


@pytest.mark.parametrize("explicit", [True, False], ids=["disabled", "omitted"])
def test_public_ranker_fixed_parameters_when_search_disabled(explicit):
    from factor_synthesis.pipeline import run_lightgbm_synthesis

    cfg, args = _public_training_case("lightgbm")
    cfg.update(lgb_enable_param_search=False, lgb_n_jobs=1)
    if not explicit:
        cfg.pop("method")
        cfg.pop("lgb_enable_param_search")
        cfg.update(lgb_n_estimators=5, lgb_param_search_top_k=4)
    scores, info = run_lightgbm_synthesis(*args, cfg)
    assert len(scores) == 240 and np.isfinite(scores).all()
    assert "param_search_info" not in info
    assert info["standardize"] == cfg["standardize"]
    for key in ("learning_rate", "num_leaves", "max_depth", "min_child_samples", "n_jobs"):
        assert info["lgb_params"][key] == cfg["lgb_" + key]
    assert info["lgb_params"]["objective"] == "lambdarank"


def test_runtime_rebalance_freq_uses_declared_session_opens(tmp_path):
    from factor_synthesis.orchestration.synthesizer import FactorSynthesizer
    from utils.config.schemas.synthesis import load_synthesis_config_dict
    from utils.session_calendar import SessionCalendar

    spec = {"timezone": "UTC", "dates": ["2025-01-06", "2025-01-07", "2025-01-08"],
            "segments": [{"open": "09:00", "close": "11:00"}]}
    calendar = SessionCalendar("example", "2025-01-01", "2025-01-31", custom_sessions=spec)
    bars = pd.DatetimeIndex(calendar.bar_grid("1h").timestamp_utc)
    panel = pd.DataFrame(index=pd.MultiIndex.from_product([bars, ["A"]], names=["date", "stock_code"]))
    file = tmp_path / "runtime.json"
    file.write_text(json.dumps({"performance_evaluation": {"top_k_strategy": {"rebalance_freq": "daily"}}}))
    synth = object.__new__(FactorSynthesizer)
    synth.frequency = "1h"
    synth._get_label_slot = lambda: SimpleNamespace(calendar=calendar)
    synth.config = load_synthesis_config_dict(file)
    assert synth._label_rebalance_dates(panel) == list(bars[::2])
    synth.config["performance_evaluation"]["top_k_strategy"]["rebalance_freq"] = "weekly"
    assert synth._label_rebalance_dates(panel) == [bars[4]]


def test_public_linear_metric_is_honored_or_rejected(tmp_path):
    from factor_synthesis.pipeline import run_lasso_synthesis
    from utils.config.schemas.synthesis import load_synthesis_config_dict

    cfg, args = _public_training_case("lasso")
    cfg.update(param_search_metric="gt_score", n_alphas=3)
    path = tmp_path / "runtime.json"
    path.write_text(json.dumps({"synthesis_methods": {"default": cfg}}))
    try:
        loaded = load_synthesis_config_dict(path)["synthesis_methods"]["default"]
        _, info = run_lasso_synthesis(*args, loaded)
    except ValueError as exc:
        assert "param_search_metric" in str(exc)
    else:
        assert info["cv_metric"] == "gt_score"


@pytest.mark.parametrize("key", ["monotone_constraints_method", "sample_weight_method", "label_type"])
def test_lightgbm_direct_api_rejects_unsupported_options(key):
    with pytest.raises(ValueError, match=key):
        QlibLGBWrapper({"objective": "lambdarank", key: "unsupported_value"})


@pytest.mark.parametrize("key,value", [
    ("sample_weight_method", "return_magnitdue"),
    ("monotone_constraints_method", "bogus"),
    ("label_type", "bogus"),
])
def test_lightgbm_pipeline_rejects_unsupported_options(key, value):
    from factor_synthesis.pipeline import run_lightgbm_synthesis

    cfg, args = _public_training_case("lightgbm")
    cfg.update(lgb_enable_param_search=False, lgb_n_jobs=1, lgb_n_estimators=2)
    cfg[key] = value
    with pytest.raises(ValueError, match=key):
        run_lightgbm_synthesis(*args, cfg)
    # Reject invalid options even before attempting to load a missing panel.
    with pytest.raises(ValueError, match=key):
        run_lightgbm_synthesis(args[0], None, *args[2:], cfg)


def test_public_ranker_rejects_unsupported_python_strategy():
    from factor_synthesis.pipeline import run_lightgbm_synthesis

    cfg, args = _public_training_case("lightgbm")
    cfg.update(lgb_enable_param_search=False, lgb_search_strategy="random",
               lgb_n_jobs=1, lgb_min_child_samples=5, lgb_n_estimators=8)
    with pytest.raises(ValueError, match="lgb_search_strategy"):
        run_lightgbm_synthesis(*args, cfg)


@pytest.mark.parametrize("override", [
    {"eval_truncate_bottom_pct": 0}, {"eval_truncate_bottom_pct": -.1},
    {"eval_truncate_bottom_pct": 1}, {"model_type": "ridge"},
    {"model_type": "quantile_elasticnet"}, {"lasso_use_cv": False},
    {"support_stability": {"enabled": True}}, {"rerank_top_m": 0},
])
def test_linear_gt_score_requires_reranking(tmp_path, override):
    from factor_synthesis.qlib_adapter.qlib_linear_model import QlibLinearWrapper
    from utils.config.schemas.synthesis import SynthesisMethodConfig, load_synthesis_config_dict

    cfg = dict(method="lasso", factor_group="f", param_search_metric="gt_score",
               model_type="elasticnet", eval_truncate_bottom_pct=.2)
    cfg.update(override)
    path = tmp_path / "runtime.json"
    path.write_text(json.dumps({"synthesis_methods": {"m": cfg}}))
    with pytest.raises(ValueError, match="param_search_metric"):
        load_synthesis_config_dict(path)
    with pytest.raises(ValueError, match="param_search_metric"):
        QlibLinearWrapper(cfg)
    with pytest.raises(ValueError, match="param_search_metric"):
        SynthesisMethodConfig.model_validate(cfg, strict=True)


@pytest.mark.parametrize("name", ["lasso", "elasticnet"])
def test_public_linear_gt_score_reranks(name):
    from factor_synthesis.pipeline import run_lasso_synthesis
    from utils.config.schemas.synthesis import SynthesisMethodConfig

    cfg, args = _public_training_case(name)
    cfg.update(param_search_metric="gt_score", eval_truncate_bottom_pct=.2,
               n_alphas=2, rerank_top_m=2, lasso_cv_folds=2)
    SynthesisMethodConfig.model_validate(cfg, strict=True)
    scores, info = run_lasso_synthesis(*args, cfg)
    assert len(scores) == 240 and np.isfinite(scores).all()
    assert info["cv_metric"] == info["rerank_metric"] == "gt_score"
    assert info["cv_score"] == info["rerank_score"] and np.isfinite(info["cv_score"])
    assert info["cv_evaluated_candidate_count"] == 2


def test_ranker_search_options_when_disabled():
    cfg = dict(lgb_enable_param_search=False, lgb_search_cv_folds=1)
    with pytest.raises(ValueError, match="lgb_search_strategy"):
        QlibLGBWrapper(dict(cfg, lgb_search_strategy="random"))
    assert not QlibLGBWrapper(dict(cfg, lgb_search_strategy="adaptive_grid")).enable_param_search


def test_public_ranker_gt_score_without_truncation():
    from factor_synthesis.pipeline import run_lightgbm_synthesis
    from utils.config.schemas.synthesis import SynthesisMethodConfig

    cfg, args = _public_training_case("lightgbm")
    cfg.update(lgb_param_search_metric="gt_score", lgb_search_n_candidates=1,
               lgb_search_cv_folds=2, lgb_n_estimators=8, lgb_min_child_samples_grid=[5])
    SynthesisMethodConfig.model_validate(cfg, strict=True)
    scores, info = run_lightgbm_synthesis(*args, dict(cfg, lgb_n_jobs=1))
    assert len(scores) == 240 and np.isfinite(scores).all()
    assert info["param_search_info"]["metric"] == "gt_score"
    assert np.isfinite(info["param_search_info"]["best_val_score"])


def _hourly_scores():
    returns = np.tile([.011, -.009], 10)
    dates = pd.date_range("2026-01-02 17:00", periods=20, freq="h", tz="UTC")
    return returns, np.tile([3., 2., 1.], 20), np.repeat(returns, 3) * np.tile([1, 0, 0], 20), dates.repeat(3)


@pytest.mark.parametrize("h", [1, 6])
def test_hourly_label_sharpe(h):
    returns, pred, truth, dates = _hourly_scores()
    for metric in ("sharpe", "topk_sharpe"):
        cfg = dict(periods_per_year=8760, target_period=h, top_k_size=1)
        score = CVMetricEvaluator(metric, cfg).evaluate(pred, truth, dates)
        assert score == pytest.approx(returns.mean() / returns.std(ddof=1) * np.sqrt(8760 / h))
    for metric in ("net_topk_dsr", "deflated_sharpe"):
        values = [CVMetricEvaluator(metric, dict(cfg, periods_per_year=p)).evaluate(
            pred, truth, dates, np.tile(list("ABC"), 20)) for p in (252, 8760)]
        assert np.isfinite(values[0]) and values[0] == values[1]


def test_hourly_grouped_sharpe_callbacks_are_independent():
    from factor_synthesis.qlib_adapter.custom_objectives import QlibCustomObjectives

    returns, pred, truth, _ = _hourly_scores()
    data = SimpleNamespace(get_label=lambda: truth, get_group=lambda: np.full(20, 3))
    callbacks = [QlibCustomObjectives.get_lgb_eval_metric(
        "sharpe", periods_per_year=p, target_period=h) for p, h in [(8760, 1), (8760, 6), (252, 1)]]
    for callback, effective in zip(callbacks, [8760, 1460, 252]):
        assert callback(pred, data)[1] == pytest.approx(returns.mean() / (returns.std() + 1e-8) * np.sqrt(effective))


def test_hourly_active_metrics():
    from factor_synthesis.vectorbt_adapter.benchmark_suite import _active_metrics

    series = pd.Series(_hourly_scores()[0])
    for p in (8760, 252):
        active = _active_metrics(series, series * 0, "pool", periods_per_year=p)
        assert active["tracking_error"] == pytest.approx(series.std() * np.sqrt(p))
        assert active["annual_active_return"] == pytest.approx((1 + series).prod() ** (p / len(series)) - 1)


@pytest.mark.parametrize("cfg", [
    {}, {"frequency": "1h"}, *[{"periods_per_year": p} for p in (0, -1, True, np.inf, np.nan)],
    *[{"periods_per_year": 8760, "target_period": h} for h in (False, 0, -1, np.inf, np.nan, 1.2)],
])
def test_hourly_invalid_annualization(cfg):
    with pytest.raises(ValueError):
        CVMetricEvaluator("topk_sharpe", cfg)


def test_hourly_scheduled_labels_use_calendar_not_date_gaps():
    from utils.session_calendar import SessionCalendar

    cal = SessionCalendar("night", "2026-03-06", "2026-03-13", custom_sessions={
        "timezone": "UTC", "weekdays": list(range(5)),
        "segments": [{"open": "21:00", "close": "03:00"}],
        "overrides": {"2026-03-10": None},
    })
    grid = cal.bar_grid("1h")
    assert "2026-03-10" not in set(grid.session_id.astype(str))
    assert grid.timestamp_utc.diff().max() > pd.Timedelta(days=2)
    slot = SimpleNamespace(calendar=cal, market_db_profile=None)
    top = {"holding_period": 2}
    root = dict(label_definition={"mode": "next_rebalance_open"}, performance_evaluation={"top_k_strategy": top})
    for cadence, effective in [("bar", 756), ("daily", 252), ("weekly", 52), ("monthly", 12)]:
        top["rebalance_freq"] = cadence
        spec = resolve_label_annualization(root, {"target_period": 99}, slot, "1h")
        assert spec["effective_periods_per_year"] == effective
    root["stock_pool"] = dict(use_dynamic_pools=True, rebalance_schedule="weekly")
    assert resolve_label_annualization(root, {}, slot, "1h")["effective_periods_per_year"] == 26
    top["rebalance_dates"] = ["2026-03-06", "2026-03-11"]
    with pytest.raises(ValueError, match="irregular"):
        resolve_label_annualization(root, {}, slot, "1h")


@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.parametrize("h", [1, 6])
def test_hourly_benchmark_bridge(tmp_path, monkeypatch, explicit, h):
    from factor_synthesis.orchestration.backtest_bridge import run_p2_benchmark_suite
    from factor_synthesis.vectorbt_adapter import benchmark_suite
    from test_vectorbt_slot_backtest import _make_24x7_hourly_slot

    slot, prices, opens = _make_24x7_hourly_slot(tmp_path)
    returns = pd.Series(_hourly_scores()[0], index=prices.index[:20])
    cfg = dict(analysis_period={"start_date": "2026-01-03", "end_date": "2026-01-09"},
               synthesis_methods={"other": {"target_period": 2}, "chosen": {"method": "lasso", "target_period": h}},
               label_definition={"mode": " CLOSE_TO_CLOSE "},
               performance_evaluation={"top_k_strategy": {"rebalance_freq": "weekly"},
                                       "benchmark_suite": {"cache_fixed_benchmarks": False}})
    synth = SimpleNamespace(config=cfg, frequency="1h", _get_slot=lambda: slot, _use_slot_feeds=lambda: True,
                            _get_price_conn=lambda: None, load_factor_data=lambda *a, **kw: prices)
    dates = list(returns.index[::6]) if explicit else None

    def benchmark(*args, **kwargs):
        assert kwargs["slot"] is slot and kwargs["frequency"] == "1h"
        assert kwargs["rebalance_dates"] == dates
        return {}, 0 * returns

    monkeypatch.setattr(benchmark_suite, "_run_one", benchmark)
    report = run_p2_benchmark_suite(
        synth, base_config={}, price_wide=prices, open_wide=opens, factor_ratio_df=None, dynamic_pools={},
        candidate_result={"portfolio": SimpleNamespace(returns=lambda: returns)}, candidate_gross_result=None,
        factor1_name="parent", factor1_panel_override=prices, rank_average_factors=[], quality_filter_factors=[],
        random_seeds=0, rebalance_dates=dates, synthesis_name="chosen",
    )
    assert report["assumptions"]["effective_periods_per_year"] == 8760
    assert report["assumptions"]["target_period"] == 1
    for key in ("active", "active_vs_parent"):
        assert report["benchmarks"]["candidate"][key]["tracking_error"] == pytest.approx(returns.std() * np.sqrt(8760))


@pytest.mark.parametrize("mode", ["next_rebalance_open", "next_rebalance_close"])
@pytest.mark.parametrize("frequency, config", [("1d", {}), ("1h", {"periods_per_year": 8760})])
def test_scheduled_label_default_matches_explicit_weekly(mode, frequency, config):
    base = {"label_definition": {"mode": mode}}
    weekly = {**base, "performance_evaluation": {
        "top_k_strategy": {"rebalance_freq": "weekly"}}}
    expected = resolve_label_annualization(weekly, config, None, frequency)
    assert expected["effective_periods_per_year"] == 52
    assert resolve_label_annualization(base, config, None, frequency) == expected


@pytest.mark.parametrize("rule", ["02-02:02-05", 2])
def test_annualization_rejects_unresolved_skip_window(rule):
    from factor_synthesis.orchestration.synthesizer import FactorSynthesizer

    dates = pd.to_datetime(["2026-01-28", "2026-02-04", "2026-02-11"])
    prices = pd.bdate_range(dates[0], dates[-1])
    synth = SimpleNamespace(skip_months={rule}, skip_months_backtest=True)
    pairs = FactorSynthesizer._label_entry_exit_dates(synth, dates, prices)
    assert pairs == [(dates[0], pd.Timestamp("2026-02-02"))]
    root = {"label_definition": {"mode": "next_rebalance_open"},
            "calendar_filters": {"skip_months": [rule]},
            "performance_evaluation": {"top_k_strategy": {"rebalance_freq": "weekly"}}}
    with pytest.raises(ValueError, match="skip windows"):
        resolve_label_annualization(root, {}, None, "1d")
    root["calendar_filters"]["apply_to_backtest"] = False
    assert resolve_label_annualization(root, {}, None, "1d")["effective_periods_per_year"] == 52


@pytest.mark.parametrize("source", ["root", "label_definition", "_effective_label_definition"])
def test_active_benchmark_resolves_normalized_fixed_label(source):
    root = {"performance_evaluation": {"top_k_strategy": {"rebalance_freq": "weekly"}}}
    cfg = {"periods_per_year": 8760, "target_period": 6}
    label = {"mode": " CLOSE_TO_CLOSE "}
    if source == "root":
        root["label_definition"] = label
    else:
        root["calendar_filters"] = {"skip_months": [2]}
        cfg[source] = label
        assert CVMetricEvaluator("sharpe", cfg).annualization_factor == pytest.approx(np.sqrt(1460))
    assert resolve_label_annualization(root, cfg, None, "1h")["effective_periods_per_year"] == 1460


@pytest.mark.parametrize("filters", [None, [2], "legacy"])
def test_weekly_label_treats_non_dict_calendar_filters_as_empty(filters):
    root = {"calendar_filters": filters,
            "label_definition": {"mode": "next_rebalance_open"},
            "performance_evaluation": {"top_k_strategy": {"rebalance_freq": "weekly"}}}
    expected = resolve_label_annualization({**root, "calendar_filters": {}}, {}, None, "1d")
    assert expected["effective_periods_per_year"] == 52
    assert resolve_label_annualization(root, {}, None, "1d") == expected


@pytest.mark.parametrize("method", ["lasso", "lightgbm", "size_conditional_elasticnet"])
def test_p2_benchmark_suite_uses_bar_cadence_not_label_horizon(monkeypatch, method):
    from factor_synthesis.orchestration.backtest_bridge import run_p2_benchmark_suite
    from factor_synthesis.vectorbt_adapter import benchmark_suite

    daily = pd.Series(np.tile([.011, -.009], 126), index=pd.bdate_range("2025-01-01", periods=252))
    prices = (1 + daily).cumprod().to_frame("A")
    cfg = dict(analysis_period=dict(start_date="2025-01-01", end_date="2025-12-31"),
               synthesis_methods={"chosen": dict(method=method, target_period=5)},
               label_definition={"mode": "next_rebalance_open"}, calendar_filters={"skip_months": [2]},
               performance_evaluation={"benchmark_suite": {"cache_fixed_benchmarks": False}})
    synth = SimpleNamespace(config=cfg, frequency="1d", _use_slot_feeds=lambda: False,
                            load_factor_data=lambda *a, **kw: prices)
    monkeypatch.setattr(benchmark_suite, "_run_one", lambda *a, **kw: ({}, daily * 0))
    report = run_p2_benchmark_suite(
        synth, base_config={}, price_wide=prices, open_wide=prices, factor_ratio_df=None, dynamic_pools={},
        candidate_result={"portfolio": SimpleNamespace(returns=lambda: daily)}, candidate_gross_result=None,
        factor1_name="parent", factor1_panel_override=prices, rank_average_factors=[], quality_filter_factors=[],
        random_seeds=0, synthesis_name="chosen",
    )
    active = report["benchmarks"]["candidate"]["active"]
    assert active["annual_active_return_vs_pool_ew"] == pytest.approx((1 + daily).prod() - 1)
    assert active["tracking_error"] == pytest.approx(daily.std(ddof=1) * np.sqrt(252))


@pytest.mark.parametrize("old", [b'{"experiment_semantics_version": 2}', b'{}', b'{bad'])
def test_benchmark_report_preserves_v2(tmp_path, old):
    from factor_synthesis.orchestration.backtest_bridge import write_p2_benchmark_report

    synth = SimpleNamespace(config={"output_settings": {"diagnostics_output_dir": tmp_path}})
    path = tmp_path / "benchmark_report.json"
    path.write_bytes(old)
    with pytest.raises(FileExistsError):
        write_p2_benchmark_report(synth, {})
    assert path.read_bytes() == old
    path.unlink()
    write_p2_benchmark_report(synth, {})
    assert json.loads(path.read_bytes())["experiment_semantics_version"] == 3


def test_benchmark_cache_distinguishes_intraday_plans(tmp_path, monkeypatch):
    from factor_synthesis.orchestration.backtest_bridge import run_p2_benchmark_suite
    from factor_synthesis.vectorbt_adapter import benchmark_suite
    from test_vectorbt_slot_backtest import _make_24x7_hourly_slot

    slot, prices, opens = _make_24x7_hourly_slot(tmp_path)
    cfg = dict(analysis_period=dict(start_date="2026-01-03", end_date="2026-01-09"),
               performance_evaluation={"benchmark_suite": {"fixed_cache_dir": tmp_path}})
    synth = SimpleNamespace(config=cfg, frequency="1h", _get_slot=lambda: slot, _use_slot_feeds=lambda: True,
                            _get_price_conn=lambda: None, load_factor_data=lambda *a, **kw: prices)

    def benchmark(*args, **kwargs):
        assert kwargs["rebalance_dates"] == dates
        return {}, prices.iloc[:, 0] * 0

    monkeypatch.setattr(benchmark_suite, "_run_one", benchmark)
    for hour, hit in [(6, False), (12, False), (6, True)]:
        dates = list(prices.index[hour::24])
        timestamps = [d.isoformat() for d in dates]
        candidate = {"selection_diagnostics": {"rows": [{"date": t} for t in timestamps]}}
        report = run_p2_benchmark_suite(
            synth, base_config={"top_k_strategy": {"rebalance_freq": "bar"}},
            price_wide=prices, open_wide=opens, factor_ratio_df=None, dynamic_pools={},
            candidate_result=candidate, candidate_gross_result=None, factor1_name="parent",
            factor1_panel_override=prices, rank_average_factors=[], quality_filter_factors=[], random_seeds=0,
        )
        assert report["fixed_benchmark_cache"]["hit"] is hit
        assert report["assumptions"]["rebalance_dates"] == timestamps
