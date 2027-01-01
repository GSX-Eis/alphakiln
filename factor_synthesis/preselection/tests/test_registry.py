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
