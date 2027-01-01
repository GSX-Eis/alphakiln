"""Factory contracts for optional preselection dependencies."""

from pathlib import Path
import subprocess
import sys
import textwrap

import numpy as np
import pandas as pd
import pytest


def test_mi_factory_selects_signal_in_fresh_process() -> None:
    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent("""
            import sys
            sys.modules["dcor"] = None
            import numpy as np
            import pandas as pd
            from factor_synthesis.preselection import get_preselection_strategy

            strategy = get_preselection_strategy('mi', {})
            assert type(strategy).__name__ == 'MIPreSelectionStrategy'
            rng = np.random.default_rng(42)
            signal = rng.normal(size=300)
            X = pd.DataFrame({'signal': signal, 'noise': rng.normal(size=300)})
            y = pd.Series(signal ** 2)
            strategy = get_preselection_strategy('mi', {
                'metrics': {'min_mi': 0.5}, 'fallback_top_n': 0,
            })
            assert strategy.select(X, y) == ['signal']
            report = strategy.get_performance_report().set_index('factor_name')
            assert report.loc['signal', 'mi_score'] >= 0.5
            assert report.loc['noise', 'mi_score'] < 0.5
        """)],
        cwd=Path(__file__).resolve().parents[3],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("name,metric", [
    ("stability_selection", "ic"), ("stability_selection", "ir"),
    ("hierarchical_clustering", "ic"), ("hierarchical_clustering", "ir"),
    ("hierarchical_clustering", "icir"),
    ("dcor", "dcor"), ("dcor_cv", "dcor"), ("stability_selection", "dcor"),
    ("hierarchical_clustering", "dcor"), ("hierarchical_clustering", "nested_dcor"),
])
def test_optional_dcor(monkeypatch, name, metric):
    monkeypatch.setitem(sys.modules, "dcor", None)
    from factor_synthesis.preselection import get_preselection_strategy

    idx = pd.MultiIndex.from_product([range(6), range(20)], names=["date", "stock_code"])
    rng = np.random.default_rng(42)
    y = pd.Series(rng.normal(size=len(idx)), index=idx)
    X = pd.DataFrame({"noise": rng.normal(size=len(idx)), "signal": y + rng.normal(0, .2, len(idx))})
    nested = metric == "nested_dcor"
    if nested:
        X = X.assign(**{f"extra{i}": rng.normal(size=len(idx)) for i in range(8)})
    options = {
        "parallel": {"enabled": False}, "base_metric": metric,
        "selection_metric": "ic" if nested else metric,
        "pre_filter": {"enabled": nested, "strategy": "dcor"},
        "fallback_top_n": 1, "subsample_ratio": 1., "n_bootstrap": 1,
        "selection_mode": "top_k", "per_sample_top_k": 1,
    }
    if name in ("dcor", "dcor_cv"):
        options = {"parallel": {"enabled": False}, "fallback_top_n": 1}
    strategy = get_preselection_strategy(name, options)
    if metric == "dcor" or nested:
        with pytest.raises(ImportError, match="pip install"):
            strategy.select(X, y)
    else:
        assert strategy.select(X, y) == ["signal"]


@pytest.mark.parametrize("name", ["ic_ir", "dcor", "dcor_cv", "mi", "volatility_bucket_consensus"])
def test_preselection_keys(name):
    from factor_synthesis.preselection import get_preselection_strategy

    with pytest.raises(ValueError, match="Place max_correlation under metrics"):
        get_preselection_strategy(name, {"max_correlation": 0.6})
    for invalid in ({"metrcs": {}}, {"metrics": {"max_correlaton": 0.6}}):
        with pytest.raises(ValueError, match="Unknown"):
            get_preselection_strategy(name, invalid)


def test_preselection_schema_correlation():
    from factor_synthesis.preselection import get_preselection_strategy
    from utils.config.schemas.synthesis import _PreSelectionConfig

    cfg = _PreSelectionConfig(enabled=True, strategy="ic_ir", fallback_top_n=2, metrics={"max_correlation": 0.7})
    index = pd.MultiIndex.from_product([pd.date_range("2026-01-05", periods=5), range(12)],
                                       names=["date", "stock_code"])
    y = pd.Series(np.tile(np.arange(12.), 5), index=index)
    x = pd.DataFrame({"a": y, "b": 2 * y})
    assert len(get_preselection_strategy(cfg.strategy, cfg.model_dump()).select(x, y)) == 1


@pytest.mark.parametrize("name", ["ic_ir", "dcor", "dcor_cv", "mi"])
@pytest.mark.parametrize("source", ["yaml", "runtime"])
def test_null_correlation_threshold(name, source):
    from factor_synthesis.preselection import get_preselection_strategy
    from utils.config.schemas.synthesis import _PreSelectionConfig

    options = {"enabled": True, "strategy": name, "metrics": {"max_correlation": None}}
    with pytest.raises(ValueError, match="max_correlation"):
        if source == "yaml":
            _PreSelectionConfig.model_validate(options)
        else:
            get_preselection_strategy(name, options)


@pytest.mark.parametrize("name,metrics,invalid", [
    ("dcor", {"min_abs_dcor": 0.05}, "min_abs_ic"),
    ("dcor_cv", {}, "min_abs_dcor"),
    ("mi", {"min_mi": 0.02}, "min_abs_ir"),
    ("ic_ir", {"min_abs_t_stat": 0.5}, "min_mi"),
    ("volatility_bucket_consensus", {"min_regimes": 2, "consensus_sign": "same"}, "min_abs_ir"),
])
def test_yaml_and_runtime_strategy_metrics(name, metrics, invalid):
    from factor_synthesis.preselection import get_preselection_strategy
    from utils.config.schemas.synthesis import _PreSelectionConfig

    options = {"enabled": True, "strategy": name}
    cap = None if name == "volatility_bucket_consensus" else 0.7
    cfg = _PreSelectionConfig(**options, metrics={**metrics, "max_correlation": cap})
    assert get_preselection_strategy(name, cfg.model_dump()).name == name
    inherited = {invalid: 0.03, "max_correlation": 0.7}
    with pytest.raises(ValueError, match=invalid):
        _PreSelectionConfig(**options, metrics=inherited)
    with pytest.raises(ValueError, match=invalid):
        get_preselection_strategy(name, {**options, "metrics": inherited})


def test_preselection_yaml_schema_matches_runtime_strategies():
    """NERE-3976 (CB5 / I5): YAML _PreSelectionConfig fails closed on unknown strategy and accepts all strategy-specific keys."""
    from factor_synthesis.preselection import get_preselection_strategy, get_strategy_class
    from utils.config.schemas.synthesis import (
        PRESELECTION_METRICS,
        PRESELECTION_STRATEGY_EXTRA_KEYS,
        _PreSelectionConfig,
        validate_preselection_metrics,
    )

    with pytest.raises(ValueError, match="strategy"):
        _PreSelectionConfig.model_validate(
            {"enabled": True, "strategy": "nonexistent_typo", "metrics": {"min_abs_ic": 0.03}}
        )
    with pytest.raises(ValueError, match="strategy"):
        validate_preselection_metrics("nonexistent_typo", {"min_abs_ic": 0.03})

    cfg = _PreSelectionConfig.model_validate({
        "enabled": True,
        "strategy": "dcor_cv",
        "cv_folds": 3,
        "min_abs_metric": 0.05,
        "metrics": {"max_correlation": 0.5},
        "fallback_top_n": 3,
    })
    assert cfg.strategy == "dcor_cv"
    dcor_cv_dumped = cfg.model_dump()
    assert "volatility_proxy" not in dcor_cv_dumped
    assert "threshold_search_space" not in dcor_cv_dumped
    assert get_preselection_strategy(cfg.strategy, dcor_cv_dumped).name == "dcor_cv"

    dcor_cv_full = _PreSelectionConfig.model_validate({
        "enabled": True,
        "strategy": "dcor_cv",
        "threshold_search_space": [0.02, 0.04, 0.06],
        "cv_folds": 3,
        "cv_metric": "mean_dcor",
        "cv_val_ratio": 0.15,
        "cv_initial_train_ratio": 0.5,
        "cv_holdout_ratio": 0.1,
        "min_abs_metric": 0.05,
        "parallel": {"enabled": False, "n_jobs": 1},
        "metrics": {"max_correlation": 0.5},
        "fallback_top_n": 3,
    })
    assert get_preselection_strategy(dcor_cv_full.strategy, dcor_cv_full.model_dump()).name == "dcor_cv"

    cfg2 = _PreSelectionConfig.model_validate({
        "enabled": True,
        "strategy": "dcor",
        "parallel": True,
        "metrics": {"min_abs_dcor": 0.05},
    })
    assert cfg2.strategy == "dcor"
    dcor_inst = get_preselection_strategy(cfg2.strategy, cfg2.model_dump())
    assert dcor_inst.name == "dcor"

    cfg2_dict = _PreSelectionConfig.model_validate({
        "enabled": True,
        "strategy": "dcor",
        "parallel": {"enabled": False, "n_jobs": 1},
        "metrics": {"min_abs_dcor": 0.05},
    })
    assert get_preselection_strategy(cfg2_dict.strategy, cfg2_dict.model_dump()).name == "dcor"

    vol_cfg = _PreSelectionConfig.model_validate({
        "enabled": True,
        "strategy": "volatility_bucket_consensus",
        "volatility_proxy": "absolute_label",
        "regime_quantiles": [0.33, 0.66],
        "min_bucket_samples": 30,
        "min_bucket_dates": 3,
        "metrics": {
            "min_abs_ic": 0.05,
            "min_regimes": 2,
            "consensus_sign": "same",
            "max_correlation": None,
        },
        "fallback_top_n": 2,
    })
    vol_inst = get_preselection_strategy(vol_cfg.strategy, vol_cfg.model_dump())
    assert vol_inst.name == "volatility_bucket_consensus"
    assert vol_inst.params["volatility_proxy"] == "absolute_label"
    assert vol_inst.params["regime_quantiles"] == [0.33, 0.66]

    assert set(PRESELECTION_STRATEGY_EXTRA_KEYS) == set(PRESELECTION_METRICS)
    for strategy_name in PRESELECTION_METRICS:
        assert get_strategy_class(strategy_name).extra_keys == PRESELECTION_STRATEGY_EXTRA_KEYS[strategy_name]


@pytest.mark.parametrize(
    ("strategy", "extra"),
    [
        ("ic_ir", {"cv_folds": 3}),
        ("ic_ir", {"parallel": True}),
        ("mi", {"volatility_proxy": "label_dispersion"}),
        ("dcor", {"cv_folds": 3}),
        ("dcor_cv", {"volatility_proxy": "label_dispersion"}),
        ("volatility_bucket_consensus", {"parallel": True}),
    ],
)
def test_preselection_schema_rejects_cross_strategy_keys(strategy, extra):
    """NERE-3976 (CB5): cross-strategy extra keys and top-level max_correlation are rejected by both YAML and runtime."""
    from factor_synthesis.preselection import get_preselection_strategy
    from utils.config.schemas.synthesis import _PreSelectionConfig

    payload = {"enabled": True, "strategy": strategy, **extra}
    with pytest.raises(ValueError, match="Unknown"):
        _PreSelectionConfig.model_validate(payload)
    with pytest.raises(ValueError, match="Unknown"):
        get_preselection_strategy(strategy, payload)

    top_level_corr = {"enabled": True, "strategy": strategy, "max_correlation": 0.5}
    with pytest.raises(ValueError, match="max_correlation"):
        _PreSelectionConfig.model_validate(top_level_corr)
    with pytest.raises(ValueError, match="max_correlation"):
        get_preselection_strategy(strategy, top_level_corr)


@pytest.mark.parametrize(
    "payload",
    [
        {"enabled": True, "strategy": "dcor_cv", "cv_folds": None},
        {"enabled": True, "strategy": "dcor", "parallel": {"enabled": True, "n_jobs": 0}},
        {"enabled": True, "strategy": "dcor_cv", "cv_metric": "invalid_metric"},
        {"enabled": True, "strategy": "dcor_cv", "threshold_search_space": []},
        {"enabled": True, "strategy": "volatility_bucket_consensus", "volatility_proxy": "invalid_proxy"},
        {"enabled": True, "strategy": "volatility_bucket_consensus", "regime_quantiles": [0.0, 0.5]},
    ],
    ids=[
        "null_extra_key",
        "zero_n_jobs",
        "bad_cv_metric",
        "empty_threshold_space",
        "bad_volatility_proxy",
        "out_of_range_quantile",
    ],
)
def test_preselection_schema_rejects_invalid_extra_values(payload):
    """NERE-3976 (CB5): invalid values for strategy-specific keys fail closed."""
    from utils.config.schemas.synthesis import _PreSelectionConfig

    with pytest.raises(ValueError):
        _PreSelectionConfig.model_validate(payload)


def test_dcor_boolean_parallel_runtime_contract(monkeypatch):
    """NERE-3976 (CB5 / I5): bool parallel=False validated by YAML executes cleanly in dcor and dcor_cv."""
    from factor_synthesis.preselection import get_preselection_strategy
    from factor_synthesis.preselection import dcor_cv_strategy, dcor_strategy
    from utils.config.schemas.synthesis import _PreSelectionConfig

    class _FakeDCor:
        @staticmethod
        def distance_correlation(a, b, method="AVL"):
            return float(abs(np.corrcoef(a, b)[0, 1]))

    monkeypatch.setattr(dcor_cv_strategy, "_require_dcor", lambda: _FakeDCor)
    monkeypatch.setattr(dcor_strategy, "_require_dcor", lambda: _FakeDCor)

    idx = pd.MultiIndex.from_product(
        [pd.date_range("2024-01-01", periods=20), [f"S{i}" for i in range(6)]],
        names=["date", "stock_code"],
    )
    rng = np.random.default_rng(7)
    y = pd.Series(rng.normal(size=len(idx)), index=idx)
    X = pd.DataFrame({"sig": y + rng.normal(0, 0.1, len(idx)), "noise": rng.normal(size=len(idx))}, index=idx)

    for strategy_name, extra in (
        ("dcor", {"parallel": False, "metrics": {"min_abs_dcor": 0.2}}),
        ("dcor_cv", {"parallel": False, "cv_folds": 2, "min_abs_metric": 0.2, "metrics": {"max_correlation": 0.9}}),
    ):
        cfg = _PreSelectionConfig.model_validate({"enabled": True, "strategy": strategy_name, **extra})
        selected = get_preselection_strategy(cfg.strategy, cfg.model_dump()).select(X, y)
        assert "sig" in selected
