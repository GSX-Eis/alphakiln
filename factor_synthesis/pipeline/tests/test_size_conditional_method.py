import inspect
import json
import math

import numpy as np
import pandas as pd
import pytest

import factor_synthesis.pipeline.size_conditional_method as size_conditional_method
from factor_synthesis.orchestration.bundle_emitter import write_size_conditional_model_bundle
from factor_synthesis.pipeline.size_conditional_method import (
    FIXED_BUCKET_EDGES,
    FIXED_GATE_CANDIDATES,
    _fit_elasticnet,
    _atomic_json,
    build_effect_coded_features,
    daily_size_percentile,
    gate_mask,
    load_or_build_size_conditional_snapshot,
    prepare_elasticnet_path,
    prepare_top10_context,
    select_inner_policy,
    size_conditional_snapshot_identity,
    solve_elasticnet_path,
    top10_net_utility,
    validate_size_conditional_config,
)


def _valid_config():
    return {
        "target_period": 5,
        "lasso_alpha_range": [0.001, 0.01],
        "n_alphas": 2,
        "l1_ratio_range": [0.5, 0.9],
        "size_conditioning": {
            "bucket_edges": list(FIXED_BUCKET_EDGES),
            "gate_candidates": [list(gate) for gate in FIXED_GATE_CANDIDATES],
            "interaction_shrinkage_grid": [1, 4],
            "inner_folds": 3,
            "embargo_days": 5,
            "stability_threshold": 0.6,
        },
    }


def _top_k():
    return {
        "enabled": True,
        "top_k": 10,
        "holding_period": 1,
        "cost_rate": 0.001,
        "enable_tday_filter": True,
    }


def test_config_percentiles_boundaries_and_effect_coding():
    normalized = validate_size_conditional_config(_valid_config(), _top_k())
    assert len(normalized["alpha_grid"]) == 2
    bad = _valid_config()
    bad["size_conditioning"]["embargo_days"] = 4
    with pytest.raises(ValueError, match="embargo"):
        validate_size_conditional_config(bad, _top_k())

    index = pd.MultiIndex.from_product(
        [[pd.Timestamp("2025-01-02")], ["c", "a", "b"]],
        names=["date", "stock_code"],
    )
    cap = pd.Series([3.0, 1.0, 2.0], index=index)
    percentile = daily_size_percentile(cap, index)
    assert percentile.tolist() == pytest.approx([100.0, 100 / 3, 200 / 3])

    boundary = pd.Series([0.0, 20.0, 99.9, 100.0])
    assert gate_mask(boundary, (0.0, 20.0)).tolist() == [True, False, False, False]
    assert gate_mask(boundary, (20.0, 100.0)).tolist() == [False, True, True, True]

    five_index = pd.MultiIndex.from_product(
        [pd.date_range("2025-01-01", periods=5), ["A"]],
        names=["date", "stock_code"],
    )
    factors = pd.DataFrame({"factor": np.arange(1, 6, dtype=float)}, index=five_index)
    percentiles = pd.Series([10, 30, 50, 70, 90], index=five_index)
    matrix, names, metadata = build_effect_coded_features(
        factors, percentiles, FIXED_BUCKET_EDGES, 2.0
    )
    assert names == [
        "factor",
        "factor::size_dev_0_20",
        "factor::size_dev_20_40",
        "factor::size_dev_40_60",
        "factor::size_dev_60_80",
    ]
    assert matrix[:, 1:].tolist() == [
        [0.5, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.5, 0.0],
        [0.0, 0.0, 0.0, 2.0],
        [-2.5, -2.5, -2.5, -2.5],
    ]
    assert metadata["coefficient_rescale"] == 0.5


def test_nested_selection_recovers_signal_gate_and_purges_dates(monkeypatch):
    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2024-01-02", periods=64)
    stocks = [f"S{value:02d}" for value in range(25)]
    index = pd.MultiIndex.from_product([dates, stocks], names=["date", "stock_code"])
    percentile_by_stock = np.tile(np.arange(1, 26) * 4.0, len(dates))
    signal = rng.normal(size=len(index))
    noise = rng.normal(scale=0.02, size=len(index))
    low = percentile_by_stock < 40
    returns = np.where(low, 0.04 * signal + noise, noise)
    factors = pd.DataFrame(
        {"signal": signal, "unsupported": rng.normal(size=len(index))}, index=index
    )
    target = pd.Series(returns, index=index)
    percentiles = pd.Series(percentile_by_stock, index=index)
    normalized = {
        "bucket_edges": FIXED_BUCKET_EDGES,
        "gate_candidates": ((0.0, 40.0), (40.0, 100.0)),
        "interaction_shrinkage_grid": (1.0, 20.0),
        "alpha_grid": (0.001, 0.01),
        "l1_ratio_grid": (0.9,),
        "inner_folds": 3,
        "embargo_days": 5,
        "stability_threshold": 0.6,
        "target_period": 5,
        "top_k": 3,
        "cost_rate": 0.001,
        "max_iter": 5000,
        "tol": 1e-5,
    }
    build_calls = 0
    original_build = size_conditional_method.build_effect_coded_features

    def counted_build(*args, **kwargs):
        nonlocal build_calls
        build_calls += 1
        return original_build(*args, **kwargs)

    monkeypatch.setattr(
        size_conditional_method, "build_effect_coded_features", counted_build
    )
    result = select_inner_policy(
        factors, target, target, percentiles, None, normalized,
        # Synthetic fixture declares a five-business-session forward horizon.
        label_context={"_label_exit_dates": {d: d + pd.offsets.BDay(5) for d in dates}},
    )
    assert result["selected_policy"]["gate"] == [0.0, 40.0]
    assert len(result["trials"]) == 8
    # 2 gates * 2 shrinkages * 3 folds * (train + validation), followed by
    # one selected-policy stability refit per fold. Alpha/l1 candidates reuse
    # those matrices instead of rebuilding them.
    assert build_calls == 27
    assert result["performance"]["validation_context_prepare_count"] == 6
    assert result["performance"]["gram_prepare_count"] == 12
    assert result["performance"]["path_solve_count"] == 24
    assert len(result["inner_folds"]) == 3
    assert all(
        pd.Timestamp(fold["train_end"]) < pd.Timestamp(fold["validation_start"])
        for fold in result["inner_folds"]
    )
    assert "outer" not in inspect.signature(select_inner_policy).parameters


def test_inner_selection_rejects_constant_intercept_only_policy():
    rng = np.random.default_rng(29)
    dates = pd.bdate_range("2024-01-02", periods=64)
    stocks = [f"S{value:02d}" for value in range(20)]
    index = pd.MultiIndex.from_product([dates, stocks], names=["date", "stock_code"])
    factors = pd.DataFrame({"signal": rng.normal(size=len(index))}, index=index)
    target = pd.Series(rng.normal(size=len(index)), index=index)
    percentiles = pd.Series(np.tile(np.arange(1, 21) * 5.0, len(dates)), index=index)
    normalized = {
        "bucket_edges": FIXED_BUCKET_EDGES,
        "gate_candidates": ((0.0, 100.0),),
        "interaction_shrinkage_grid": (1.0,),
        "alpha_grid": (100.0,),
        "l1_ratio_grid": (0.9,),
        "inner_folds": 3,
        "embargo_days": 5,
        "stability_threshold": 0.6,
        "target_period": 5,
        "top_k": 3,
        "cost_rate": 0.001,
        "max_iter": 5000,
        "tol": 1e-5,
    }
    with pytest.raises(ValueError, match=r"all_zero_inner_fit=1/1"):
        select_inner_policy(
        factors, target, target, percentiles, None, normalized,
        # Synthetic fixture declares a five-business-session forward horizon.
        label_context={"_label_exit_dates": {d: d + pd.offsets.BDay(5) for d in dates}},
    )


def test_inner_selection_reports_empty_stability_without_invalidating_policy(
    monkeypatch,
):
    rng = np.random.default_rng(29)
    dates = pd.bdate_range("2024-01-02", periods=64)
    stocks = [f"S{value:02d}" for value in range(20)]
    index = pd.MultiIndex.from_product([dates, stocks], names=["date", "stock_code"])
    signal = rng.normal(size=len(index))
    factors = pd.DataFrame({"signal": signal}, index=index)
    target = pd.Series(signal + rng.normal(scale=0.01, size=len(index)), index=index)
    percentiles = pd.Series(np.tile(np.arange(1, 21) * 5.0, len(dates)), index=index)
    normalized = {
        "bucket_edges": FIXED_BUCKET_EDGES,
        "gate_candidates": ((0.0, 100.0),),
        "interaction_shrinkage_grid": (1.0,),
        "alpha_grid": (0.001,),
        "l1_ratio_grid": (0.9,),
        "inner_folds": 3,
        "embargo_days": 5,
        "stability_threshold": 0.6,
        "target_period": 5,
        "top_k": 3,
        "cost_rate": 0.001,
        "max_iter": 5000,
        "tol": 1e-5,
    }
    fit_calls = 0

    class AlternatingSupport:
        def __init__(self, width, position):
            self.coef_ = np.zeros(width)
            self.coef_[position] = 1.0

    def alternating_fit(X, *args, **kwargs):
        nonlocal fit_calls
        model = AlternatingSupport(X.shape[1], fit_calls % X.shape[1])
        fit_calls += 1
        return model

    monkeypatch.setattr(size_conditional_method, "_fit_elasticnet", alternating_fit)
    result = select_inner_policy(
        factors, target, target, percentiles, None, normalized,
        # Synthetic fixture declares a five-business-session forward horizon.
        label_context={"_label_exit_dates": {d: d + pd.offsets.BDay(5) for d in dates}},
    )
    assert result["stable_support"] == []
    assert result["stability_status"] == "no_stable_support"


def test_stronger_shrinkage_suppresses_unsupported_interaction():
    rng = np.random.default_rng(11)
    dates = pd.bdate_range("2024-01-02", periods=40)
    stocks = [f"S{value:02d}" for value in range(20)]
    index = pd.MultiIndex.from_product([dates, stocks], names=["date", "stock_code"])
    factor = rng.normal(size=len(index))
    frame = pd.DataFrame({"factor": factor}, index=index)
    percentiles = pd.Series(np.tile(np.arange(1, 21) * 5.0, len(dates)), index=index)
    bucket = np.tile(np.arange(1, 21) * 5.0, len(dates))
    weak_deviation = np.where(bucket < 20, 0.08 * factor, 0.0)
    weak_deviation += np.where(bucket >= 80, -0.08 * factor, 0.0)
    target = factor + weak_deviation + rng.normal(scale=0.02, size=len(index))

    interaction_norms = []
    recovered_deviations = []
    for shrinkage in (1.0, 50.0):
        matrix, _, _ = build_effect_coded_features(
            frame, percentiles, FIXED_BUCKET_EDGES, shrinkage
        )
        model = _fit_elasticnet(
            matrix,
            target,
            alpha=0.0005,
            l1_ratio=0.9,
            sample_weight=None,
            max_iter=5000,
            tol=1e-6,
        )
        deviations = model.coef_[1:] / shrinkage
        recovered_deviations.append(deviations)
        interaction_norms.append(np.abs(deviations).sum())
    assert recovered_deviations[0][0] > 0
    assert -recovered_deviations[0].sum() < 0
    assert interaction_norms[1] < interaction_norms[0]


def test_prepared_top10_preserves_ties_turnover_and_returns():
    dates = pd.to_datetime(["2025-01-06"] * 4 + ["2025-01-13"] * 4 + ["2025-01-20"] * 4)
    index = pd.MultiIndex.from_arrays(
        [dates, ["A", "B", "C", "D"] * 3], names=["date", "stock_code"]
    )
    prediction = np.array([3, 2, 2, 1, 1, 3, 2, 2, 2, 1, 3, 2], dtype=float)
    raw_returns = np.array(
        [0.01, 0.03, 0.08, 0.09, 0.01, 0.04, 0.02, 0.08, -0.01, 0, 0.01, 0.08]
    )
    context = prepare_top10_context(raw_returns, index, top_k=2)
    sharpe, weekly, turnover = top10_net_utility(
        prediction,
        raw_returns,
        index,
        top_k=2,
        cost_rate=0.001,
        target_period=5,
        prepared_context=context,
    )
    expected = pd.Series(
        [0.0195, 0.0295, -0.0005],
        index=pd.to_datetime(["2025-01-06", "2025-01-13", "2025-01-20"]),
        name="inner_weekly_net_return",
    )
    pd.testing.assert_series_equal(weekly, expected)
    assert turnover == pytest.approx(0.5)
    assert sharpe == pytest.approx(expected.mean() / expected.std(ddof=1) * np.sqrt(52))


@pytest.mark.parametrize("weighted", [False, True])
def test_elasticnet_path_matches_independent_fits(weighted):
    rng = np.random.default_rng(23)
    X = rng.normal(size=(180, 9))
    y = X @ rng.normal(size=9) + rng.normal(scale=0.2, size=180)
    weights = rng.uniform(0.2, 2.0, size=len(y)) if weighted else None
    prepared = prepare_elasticnet_path(X, y, weights)
    for alpha in [0.001, 0.01, 0.1]:
        solved = solve_elasticnet_path(
            prepared,
            alphas=[alpha],
            l1_ratio=0.7,
            max_iter=10000,
            tol=1e-4,
        )
        reference = _fit_elasticnet(
            X,
            y,
            alpha=float(alpha),
            l1_ratio=0.7,
            sample_weight=weights,
            max_iter=10000,
            tol=1e-4,
        )
        np.testing.assert_allclose(
            solved["coefficients"][0], reference.coef_, atol=1e-12, rtol=0
        )
        assert solved["intercepts"][0] == pytest.approx(reference.intercept_, abs=1e-12)
        np.testing.assert_allclose(
            X @ solved["coefficients"][0] + solved["intercepts"][0],
            reference.predict(X),
            atol=1e-12,
            rtol=0,
        )


def test_prepared_snapshot_hits_and_source_change_invalidates(tmp_path):
    source = tmp_path / "source.duckdb"
    import duckdb
    from data_pipeline.loaders._transactions import import_transaction
    with duckdb.connect(str(source)) as conn, import_transaction(conn):
        conn.execute("CREATE TABLE prices (value DOUBLE)")
    index = pd.MultiIndex.from_product(
        [[pd.Timestamp("2025-01-02")], ["A", "B"]],
        names=["date", "stock_code"],
    )
    panel = {
        "train_factors": pd.DataFrame({"factor": [1.0, 2.0]}, index=index),
        "predict_factors": pd.DataFrame({"factor": [1.0, 2.0]}, index=index),
        "raw_returns": pd.Series([0.01, 0.02], index=index),
        "fit_target": pd.Series([-0.5, 0.5], index=index),
        "train_percentiles": pd.Series([50.0, 100.0], index=index),
        "predict_percentiles": pd.Series([50.0, 100.0], index=index),
        "label_context": {"_label_exit_dates": {"2025-01-02": "2025-01-09"}},
    }
    calls = 0

    def builder():
        nonlocal calls
        calls += 1
        return panel

    identity = size_conditional_snapshot_identity(
        {"stock_pool": {"id": "wind"}, "calendar_filters": {"skip": []}},
        {"target_period": 5, "preprocess": {"ALL": "rank_zscore"},
         "_label_exit_dates": {"2025-01-02": "2025-01-09"}},
        ["factor"],
        "2024-01-01",
        "2025-01-01",
        [str(source)],
    )
    first, first_info = load_or_build_size_conditional_snapshot(
        tmp_path, identity, builder, enabled=True
    )
    second, second_info = load_or_build_size_conditional_snapshot(
        tmp_path, identity, builder, enabled=True
    )
    assert first_info["status"] == "miss"
    assert second_info["status"] == "hit"
    assert calls == 1
    pd.testing.assert_frame_equal(first["train_factors"], second["train_factors"])

    with duckdb.connect(str(source)) as conn, import_transaction(conn):
        conn.execute("INSERT INTO prices VALUES (2)")
    changed_identity = size_conditional_snapshot_identity(
        {"stock_pool": {"id": "wind"}, "calendar_filters": {"skip": []}},
        {"target_period": 5, "preprocess": {"ALL": "rank_zscore"},
         "_label_exit_dates": {"2025-01-02": "2025-01-09"}},
        ["factor"],
        "2024-01-01",
        "2025-01-01",
        [str(source)],
    )
    _, changed_info = load_or_build_size_conditional_snapshot(
        tmp_path, changed_identity, builder, enabled=True
    )
    assert changed_info["status"] == "miss"
    assert calls == 2


def test_diagnostic_json_replaces_non_finite_values_with_null(tmp_path):
    path = tmp_path / "diagnostic.json"
    _atomic_json(path, {"rejected": -math.inf, "nested": [math.nan, 1.0]})
    assert json.loads(path.read_text()) == {"rejected": None, "nested": [None, 1.0]}


def test_top10_utility_reexport_identity_and_no_pipeline_preselection_scc():
    import ast
    from pathlib import Path

    from factor_synthesis.core import top10_utility as core_top10
    from factor_synthesis.preselection import portfolio_boundary_strategy as preselection_mod

    assert size_conditional_method.prepare_top10_context is core_top10.prepare_top10_context
    assert size_conditional_method.top10_net_utility is core_top10.top10_net_utility
    assert size_conditional_method.TOP10_UTILITY_VERSION == core_top10.TOP10_UTILITY_VERSION
    assert preselection_mod.prepare_top10_context is core_top10.prepare_top10_context
    assert preselection_mod.top10_net_utility is core_top10.top10_net_utility

    repo_root = Path(__file__).resolve().parents[3]
    pkg_dirs = ("core", "pipeline", "preselection")
    mod_to_rel: dict[str, str] = {}
    trees: dict[str, ast.AST] = {}
    for sub in pkg_dirs:
        for path in sorted((repo_root / "factor_synthesis" / sub).glob("*.py")):
            rel = path.relative_to(repo_root).as_posix()
            mod = rel[:-3].replace("/", ".")
            if mod.endswith(".__init__"):
                mod = mod[:-9]
            mod_to_rel[mod] = rel
            trees[rel] = ast.parse(path.read_text(encoding="utf-8"), filename=rel)

    edges: dict[str, set[str]] = {rel: set() for rel in trees}
    preselection_to_pipeline: list[tuple[str, str]] = []
    core_upward: list[tuple[str, str]] = []
    for rel, tree in trees.items():
        for node in ast.walk(tree):
            targets: list[str] = []
            if isinstance(node, ast.Import):
                targets = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if node.level > 0:
                    parts = Path(rel).parts[: -node.level]
                    mod = ".".join(parts) + (f".{mod}" if mod else "")
                if mod:
                    targets = [mod, *(f"{mod}.{a.name}" for a in node.names)]
            for target in targets:
                if rel.startswith("factor_synthesis/preselection/") and target.startswith("factor_synthesis.pipeline"):
                    preselection_to_pipeline.append((rel, target))
                if rel.startswith("factor_synthesis/core/") and (
                    target.startswith("factor_synthesis.pipeline")
                    or target.startswith("factor_synthesis.preselection")
                ):
                    core_upward.append((rel, target))
                if target in mod_to_rel:
                    edges[rel].add(mod_to_rel[target])

    assert preselection_to_pipeline == []
    assert core_upward == []

    idx = 0
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    cross_pkg_sccs: list[list[str]] = []

    def strongconnect(node: str) -> None:
        nonlocal idx
        indices[node] = lowlink[node] = idx
        idx += 1
        stack.append(node)
        on_stack.add(node)
        for nxt in edges[node]:
            if nxt not in indices:
                strongconnect(nxt)
                lowlink[node] = min(lowlink[node], lowlink[nxt])
            elif nxt in on_stack:
                lowlink[node] = min(lowlink[node], indices[nxt])
        if lowlink[node] == indices[node]:
            comp: list[str] = []
            while True:
                member = stack.pop()
                on_stack.remove(member)
                comp.append(member)
                if member == node:
                    break
            pkgs = {m.split("/")[1] for m in comp}
            if len(comp) > 1 and len(pkgs) > 1:
                cross_pkg_sccs.append(sorted(comp))

    for rel in trees:
        if rel not in indices:
            strongconnect(rel)
    assert cross_pkg_sccs == []


@pytest.mark.parametrize(
    "case_name",
    ["empty", "single_period", "standard_synthetic"],
)
def test_top10_utility_boundary_cases_and_core_pipeline_parity(case_name):
    from factor_synthesis.core.top10_utility import (
        TOP10_UTILITY_VERSION as CORE_VERSION,
        prepare_top10_context as core_prepare,
        top10_net_utility as core_utility,
    )

    if case_name == "empty":
        index = pd.MultiIndex.from_arrays(
            [pd.DatetimeIndex([]), pd.Index([], dtype=str)],
            names=["date", "stock_code"],
        )
        prediction = np.array([], dtype=float)
        raw_returns = np.array([], dtype=float)
        expected_sharpe = -math.inf
        expected_len = 0
        expected_turnover_is_nan = True
    elif case_name == "single_period":
        dates = pd.to_datetime(["2025-01-06"] * 3)
        index = pd.MultiIndex.from_arrays(
            [dates, ["A", "B", "C"]], names=["date", "stock_code"]
        )
        prediction = np.array([2.0, 3.0, 1.0])
        raw_returns = np.array([0.01, 0.04, -0.02])
        expected_sharpe = -math.inf
        expected_len = 1
        expected_turnover_is_nan = False
    else:
        dates = pd.to_datetime(
            ["2025-01-06"] * 4 + ["2025-01-13"] * 4 + ["2025-01-20"] * 4
        )
        index = pd.MultiIndex.from_arrays(
            [dates, ["A", "B", "C", "D"] * 3], names=["date", "stock_code"]
        )
        prediction = np.array([3, 2, 2, 1, 1, 3, 2, np.nan, 2, 1, 3, 2], dtype=float)
        raw_returns = np.array(
            [0.01, 0.03, 0.08, 0.09, 0.01, 0.04, 0.02, 0.08, -0.01, 0, 0.01, 0.08]
        )
        expected_sharpe = None
        expected_len = 3
        expected_turnover_is_nan = False

    ctx_core = core_prepare(raw_returns, index, top_k=2)
    ctx_pipe = prepare_top10_context(raw_returns, index, top_k=2)
    sharpe_core, weekly_core, turn_core = core_utility(
        prediction,
        raw_returns,
        index,
        top_k=2,
        cost_rate=0.001,
        target_period=5,
        prepared_context=ctx_core,
    )
    sharpe_pipe, weekly_pipe, turn_pipe = top10_net_utility(
        prediction,
        raw_returns,
        index,
        top_k=2,
        cost_rate=0.001,
        target_period=5,
        prepared_context=ctx_pipe,
    )
    sharpe_direct, weekly_direct, turn_direct = core_utility(
        prediction,
        raw_returns,
        index,
        top_k=2,
        cost_rate=0.001,
        target_period=5,
    )

    pd.testing.assert_series_equal(weekly_core, weekly_pipe)
    pd.testing.assert_series_equal(weekly_core, weekly_direct)
    assert weekly_core.attrs["top10_utility_version"] == CORE_VERSION
    assert len(weekly_core) == expected_len
    if expected_sharpe is not None:
        assert sharpe_core == expected_sharpe
        assert sharpe_pipe == expected_sharpe
    else:
        assert math.isfinite(sharpe_core)
        assert sharpe_core == pytest.approx(sharpe_pipe)
        assert sharpe_core == pytest.approx(sharpe_direct)
    if expected_turnover_is_nan:
        assert math.isnan(turn_core) and math.isnan(turn_pipe)
    else:
        assert turn_core == pytest.approx(turn_pipe)
        assert turn_core == pytest.approx(turn_direct)


def test_top10_utility_prefix_invariance_i1():
    from factor_synthesis.core.top10_utility import top10_net_utility as core_utility

    dates = pd.to_datetime(
        ["2025-01-06"] * 4
        + ["2025-01-13"] * 4
        + ["2025-01-20"] * 4
        + ["2025-01-27"] * 4
    )
    index = pd.MultiIndex.from_arrays(
        [dates, ["A", "B", "C", "D"] * 4], names=["date", "stock_code"]
    )
    prediction = np.array(
        [3.0, 2.0, 2.0, 1.0, 1.0, 3.0, 2.0, 2.0, 4.0, 1.0, 2.0, 3.0, 1.0, 4.0, 3.0, 2.0]
    )
    raw_returns = np.array(
        [0.01, 0.03, 0.08, 0.09, 0.01, 0.04, 0.02, 0.08, -0.02, 0.05, 0.01, 0.03, 0.02, -0.01, 0.04, 0.00]
    )
    cutoff = pd.Timestamp("2025-01-13")
    prefix_mask = dates <= cutoff

    _, weekly_full, _ = core_utility(
        prediction, raw_returns, index, top_k=2, cost_rate=0.002, target_period=5
    )
    _, weekly_trunc, _ = core_utility(
        prediction[prefix_mask],
        raw_returns[prefix_mask],
        index[prefix_mask],
        top_k=2,
        cost_rate=0.002,
        target_period=5,
    )
    perturbed_pred = prediction.copy()
    perturbed_ret = raw_returns.copy()
    perturbed_pred[~prefix_mask] = np.array([1e6, -1e6, np.nan, 0.0] * 2)
    perturbed_ret[~prefix_mask] = np.array([-0.99, 1e6, np.nan, -1e6] * 2)
    _, weekly_perturbed, _ = core_utility(
        perturbed_pred, perturbed_ret, index, top_k=2, cost_rate=0.002, target_period=5
    )

    pd.testing.assert_series_equal(weekly_full.loc[:cutoff], weekly_trunc)
    pd.testing.assert_series_equal(weekly_full.loc[:cutoff], weekly_perturbed.loc[:cutoff])


def _size_window():
    import logging
    from types import SimpleNamespace
    from factor_synthesis.core.feature_preprocessor import cross_sectional_standardize

    days = pd.bdate_range("2025-01-06", periods=25)
    stocks = [f"S{i:02}" for i in range(11)]
    keys = pd.MultiIndex.from_product([days, stocks], names=["date", "stock_code"])
    rng = np.random.default_rng(3806)
    frame = pd.DataFrame(
        rng.normal(size=(len(keys), 4)), index=keys, columns=["signal", "early", "sparse", "edge"]
    )
    labels = 0.08 * frame.signal + 0.05 * frame.early + 0.02 * frame["sparse"]
    cap = pd.Series(np.tile(np.arange(11), len(days)), index=keys)
    frame.loc[days[0], "sparse"] = np.nan
    frame.loc[days[[2, 5]], "edge"] = np.nan
    # The first inner validation starts on day 6. Both days 2 and 5 exit exactly then.
    exits = dict(zip(days, days + pd.offsets.BDay(1)))
    exits[days[2]] = days[6]
    cfg = _valid_config()
    cfg.update(
        target_period=1, lasso_alpha_range=[0.001], l1_ratio_range=[0.9],
        data_quality={"max_factor_missing_rate": 0.2}, _label_exit_dates=exits,
    )
    cfg["size_conditioning"].update(inner_folds=2, interaction_shrinkage_grid=[1], stability_threshold=0.5)
    synth = SimpleNamespace(
        config={"rolling_window": {"predict_window_days": 20},
                "performance_evaluation": {"top_k_strategy": _top_k()}},
        logger=logging.getLogger(__name__),
        _apply_feature_preprocessing=lambda df, config: cross_sectional_standardize(df),
    )
    return synth, days, frame, labels, cap, cfg


def _size_snapshots(root, synth, frame, labels, cap, cfg):
    identity = size_conditional_snapshot_identity(
        {}, cfg, list(frame), "2025-01-06", "2025-02-07", []
    )
    for status in ("miss", "hit"):
        panel, meta = load_or_build_size_conditional_snapshot(
            root, identity,
            lambda: size_conditional_method.prepare_size_conditional_panel(
                synth, frame, labels, cap, cfg
            ),
            enabled=True,
        )
        assert meta["status"] == status
        yield panel


@pytest.mark.parametrize("prepared", [False, True], ids=["direct", "snapshot"])
def test_size_fold_isolation(tmp_path, monkeypatch, prepared):
    synth, days, frame, labels, cap, cfg = _size_window()
    cfg["random_state"] = 17 if prepared else 31
    # Exercise a transform that replaces missing values with zero before caching.
    cfg["preprocess"] = {"ALL": "raw_zscore"}
    fits, paths = [], []
    fit = size_conditional_method._fit_elasticnet
    prepare = size_conditional_method.prepare_elasticnet_path

    def record_path(X, *args, **kwargs):
        if len(X) == 44:  # Four safe sessions in the full gate.
            paths.append(X.copy())
        return prepare(X, *args, **kwargs)

    def record_fit(X, *args, **kwargs):
        model = fit(X, *args, **kwargs)
        assert model.random_state == cfg["random_state"]
        fits.append((X.copy(), model.predict(X)))
        return model

    monkeypatch.setattr(size_conditional_method, "prepare_elasticnet_path", record_path)
    monkeypatch.setattr(size_conditional_method, "_fit_elasticnet", record_fit)
    reference = None
    for shock in (False, True):
        if shock:
            frame.loc[days[6:12], "early"] = np.nan
            labels.loc[days[6:12]] = 1e4 - labels.loc[days[6:12]]
        panels = _size_snapshots(tmp_path / str(shock), synth, frame, labels, cap, cfg) if prepared else [None]
        for panel in panels:
            fits.clear()
            paths.clear()
            _, info = size_conditional_method.run_size_conditional_synthesis(
                synth, frame, labels, cap, str(days[0].date()), str(days[18].date()), cfg,
                prepared_panel=panel,
            )
            # Only the full gate has ten stocks every week, so the refit is fixed.
            assert info["selected_policy"]["gate"] == [0, 100]
            matrix, predictions = fits[0]
            assert matrix.shape == (44, 15)
            np.testing.assert_array_equal(paths[0], matrix)
            if reference is None:
                reference = matrix, predictions
            np.testing.assert_array_equal(matrix, reference[0])
            np.testing.assert_array_equal(predictions, reference[1])
            first, second = info["inner_folds"]
            assert first["training_window_audit"]["missing_rate_by_factor"] == {
                "signal": 0, "early": 0, "sparse": 0.25, "edge": 0,
            }
            assert first["training_window_audit"]["removed_factors"] == ["sparse"]
            assert second["training_window_audit"]["removed_factors"] == (["early"] if shock else [])
            assert info["training_window_audit"]["removed_factors"] == (["early"] if shock else [])
            assert info["stability"]["early"]["selection_frequency"] == (0.5 if shock else 1)
            if shock:
                assert "early" not in info["stable_support"]
                assert "early" not in info["coefficients"]["global_coefficients"]


def test_size_prefix_reentry_and_bundle_replay(tmp_path):
    synth, days, frame, labels, cap, cfg = _size_window()
    stocks = set(frame.index.get_level_values(1))
    pools = {days[19]: stocks, days[20]: stocks - {"S00"}, days[21]: stocks}
    frame.loc[days[6:12], "early"] = np.nan
    cap.loc[(days[20], "S00")] = np.nan
    labels += 0.15 * frame.signal * (cap < 2)
    frame.loc[(days[21], "S00"), "signal"] = np.nan
    prefix = frame.loc[:days[22]]
    frame.loc[days[23]:, "signal"] = 1e6
    labels.loc[days[23]:] = -1e6
    scores, info = size_conditional_method.run_size_conditional_synthesis(
        synth, frame, labels, cap, "2025-01-06", str(days[18].date()), cfg, daily_pools=pools
    )
    assert (days[20], "S00") not in scores.index
    assert (days[21], "S00") in scores.index
    for panel in _size_snapshots(tmp_path, synth, prefix, labels.loc[:days[22]], cap, cfg):
        before, previous = size_conditional_method.run_size_conditional_synthesis(
            synth, None, labels, cap, "2025-01-06", str(days[18].date()), cfg,
            daily_pools=pools, prepared_panel=panel,
        )
        pd.testing.assert_series_equal(before, scores.loc[:days[22]])
        for key in ("inner_folds", "training_window_audit", "stable_support", "coefficients"):
            assert previous[key] == info[key]

    path = write_size_conditional_model_bundle(
        output_dir=tmp_path, synthesis_name="size", factor_group="synthetic",
        model_infos=[info], synthesis_config=cfg,
    )
    model = json.loads(path.read_text())["index"]["models"][0]
    assert model["feature_names"] == ["signal", "sparse", "edge"]
    coeff = model["coefficients"]["effective_bucket_coefficients"]
    assert len(set(coeff["signal"].values())) > 1
    replay = {}
    for day in days[19:]:
        members = pools.get(day, stocks)
        ranks = cap.loc[[(day, stock) for stock in sorted(members)]].rank(pct=True)
        for key, rank in ranks.items():
            low = min(int(rank * 5), 4) * 20
            bucket = f"{low}_{low + 20}"
            replay[key] = model["intercept"] + sum(
                frame.loc[key, name] * by_bucket[bucket] if pd.notna(frame.loc[key, name]) else 0
                for name, by_bucket in coeff.items()
            )
    pd.testing.assert_index_equal(scores.index, pd.MultiIndex.from_tuples(replay, names=frame.index.names))
    np.testing.assert_allclose(scores, list(replay.values()), rtol=1e-6, atol=1e-7)


def test_size_fold_survival_fails_before_validation_can_rescue_it():
    synth, days, frame, labels, cap, cfg = _size_window()
    cfg["data_quality"]["min_surviving_factor_ratio"] = 1
    with pytest.raises(size_conditional_method.InsufficientSurvivingFactorsError) as exc:
        size_conditional_method.run_size_conditional_synthesis(
            synth, frame, labels, cap, "2025-01-06", str(days[18].date()), cfg
        )
    assert exc.value.audit["missing_rate_by_factor"]["sparse"] == 0.25


@pytest.mark.parametrize("prepared", [False, True], ids=["direct", "snapshot"])
def test_size_validation_ignores_fold_excluded_feature(tmp_path, prepared):
    synth, days, frame, _, cap, cfg = _size_window()
    labels = 0.1 * frame.edge.fillna(0) + 0.01 * frame.signal
    fold_scores = []
    for shock in (False, True):
        if shock:
            # A positional slice of the first three columns would score sparse as edge.
            frame.loc[days[6:12], "sparse"] = -100 * frame.loc[days[6:12], "edge"]
        panels = _size_snapshots(tmp_path / str(shock), synth, frame, labels, cap, cfg) if prepared else [None]
        for panel in panels:
            _, info = size_conditional_method.run_size_conditional_synthesis(
                synth, frame, labels, cap, str(days[0].date()), str(days[18].date()), cfg,
                prepared_panel=panel,
            )
            first = info["inner_folds"][0]
            assert first["validation_start"] == str(days[6].date())
            assert first["training_window_audit"]["removed_factors"] == ["sparse"]
            full_gate = next(t for t in info["inner_trials"] if t["gate"] == [0, 100])
            fold_scores.append(full_gate["fold_scores"][0])
    assert math.isfinite(fold_scores[0])
    np.testing.assert_allclose(fold_scores, fold_scores[0], atol=1e-12, rtol=0)
