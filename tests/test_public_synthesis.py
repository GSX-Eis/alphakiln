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
from tools.demo_cli import main


@pytest.mark.parametrize("method", METHODS)
def test_synthesis_pipeline_produces_predictions(method, tmp_path):
    output = tmp_path / method
    summary = run_demo(method, output)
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
