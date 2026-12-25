"""Regression and invariant tests (I1, I5, I7) for symbolic operator runtime and synced VWAP factors."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from backtest_and_analysis.factor_loader import FactorLoader
from factor_mining.symbolic.compiler import compile_factor_file
from factor_mining.symbolic.expression import ExpressionNode, evaluate_expression
from factor_mining.symbolic.feature_space import build_feature_space
from factor_mining.symbolic.operator_runtime import (
    aggregate_intraday_feature_series,
    runtime_namespace,
    runtime_source_for_operators,
)
from factor_mining.symbolic.search_base import SearchCandidate
from factors._shared.intraday_ops import _group_vwap


def _op(name: str, *children: ExpressionNode) -> ExpressionNode:
    return ExpressionNode("operator", name, tuple(children))


def _feature(name: str) -> ExpressionNode:
    return ExpressionNode("feature", name)


def _window(value: int) -> ExpressionNode:
    return ExpressionNode("window", int(value))


def _full_dsl_config() -> dict:
    return {
        "search": {"enable_full_dsl": True, "constants": {"enabled": True}},
        "features": {
            "intraday_5m_fields": ["close", "open", "low"],
            "intraday_aggregators": ["vwap", "close_vwap_gap", "mean"],
        },
    }


def _eval_runtime_op(op_name: str, values: pd.Series, window: int, codes: pd.Series) -> pd.Series:
    dates = pd.date_range("2024-01-02", periods=len(values))
    ns = runtime_namespace({"x": values}, dates, codes)
    return ns[op_name](values, window)


def _reference_ts_autocorr(values: np.ndarray, window: int) -> np.ndarray:
    out = np.full(len(values), np.nan, dtype=float)
    if window < 3:
        return out
    pairs = window - 1
    for idx in range(window - 1, len(values)):
        cur = values[idx - pairs + 1 : idx + 1]
        lag = values[idx - pairs : idx]
        if not (np.isfinite(cur).all() and np.isfinite(lag).all()):
            continue
        c = cur - cur.mean()
        l = lag - lag.mean()
        den = float(np.sqrt(np.dot(c, c)) * np.sqrt(np.dot(l, l)))
        if np.isfinite(den) and den > 0.0:
            out[idx] = float(np.clip(np.dot(c, l) / den, -1.0, 1.0))
    return out


# ---------------------------------------------------------------------------
# D1: RSI (#4)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("prices", "expected_tail"),
    [
        ([10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0], [100.0, 100.0]),
        ([16.0, 15.0, 14.0, 13.0, 12.0, 11.0, 10.0], [0.0, 0.0]),
        ([10.0] * 8, [np.nan, np.nan, np.nan]),
    ],
    ids=["monotonic_up", "monotonic_down", "completely_flat"],
)
def test_rsi_boundary_regimes(prices: list[float], expected_tail: list[float]) -> None:
    """D1: monotonic up -> 100, monotonic down -> 0, flat window -> NaN."""
    s = pd.Series(prices, dtype=float)
    codes = pd.Series(["A"] * len(s))
    actual = _eval_runtime_op("rsi", s, 5, codes)
    assert actual.iloc[:5].isna().all()
    np.testing.assert_allclose(actual.iloc[5:].to_numpy(), expected_tail, atol=1e-12, equal_nan=True)


def test_rsi_mixed_window_matches_legacy_and_isolates_codes() -> None:
    """D1: mixed gain/loss matches legacy formula within 1e-12 with zero cross-code bleed."""
    a = np.array([10.0, 12.0, 9.0, 15.0, 11.0, 16.0, 13.0, 14.0])
    b = np.array([20.0, 21.0, 22.0, 23.0, 24.0, 25.0, 26.0, 27.0])
    s = pd.Series(np.concatenate([a, b]))
    codes = pd.Series(["A"] * len(a) + ["B"] * len(b))
    actual = _eval_runtime_op("rsi", s, 5, codes)

    ns = runtime_namespace({}, pd.date_range("2024-01-02", periods=len(a)), pd.Series(["A"] * len(a)))
    chg = ns["delta"](pd.Series(a), 1)
    avg_g = ns["ts_mean"](chg.clip(lower=0.0), 5)
    avg_l = ns["ts_mean"](-chg.clip(upper=0.0), 5)
    legacy = 100.0 - 100.0 / (1.0 + avg_g / avg_l)
    np.testing.assert_allclose(actual.iloc[: len(a)], legacy, atol=1e-12, rtol=0.0, equal_nan=True)
    assert actual.iloc[len(a) : len(a) + 5].isna().all()
    np.testing.assert_allclose(actual.iloc[len(a) + 5 :], 100.0, atol=1e-12)


# ---------------------------------------------------------------------------
# D2 & D3: ts_autocorr (#5, I1, I7)
# ---------------------------------------------------------------------------


def test_ts_autocorr_high_level_low_vol_and_degenerate_windows() -> None:
    """D2: high-level low-volatility alternating series stays accurate at -1.0 without overflow."""
    hv = pd.Series([100000.00, 100000.01, 100000.00, 100000.01, 100000.00])
    actual = _eval_runtime_op("ts_autocorr", hv, 5, pd.Series(["A"] * len(hv)))
    assert actual.iloc[:4].isna().all()
    assert np.isfinite(actual.iloc[4])
    assert abs(float(actual.iloc[4])) <= 1.0
    np.testing.assert_allclose(actual.iloc[4], -1.0, atol=1e-9, rtol=0.0)

    const = pd.Series([100000.0] * 8)
    assert _eval_runtime_op("ts_autocorr", const, 5, pd.Series(["A"] * 8)).isna().all()
    assert _eval_runtime_op("ts_autocorr", hv, 2, pd.Series(["A"] * len(hv))).isna().all()
    assert _eval_runtime_op("ts_autocorr", hv, 1, pd.Series(["A"] * len(hv))).isna().all()


@pytest.mark.parametrize("seed", list(range(20)))
def test_ts_autocorr_random_and_high_base_matches_numpy_oracle(seed: int) -> None:
    """D2: 20 random + high-base series match shifted NumPy oracle within 1e-8."""
    rng = np.random.default_rng(1000 + seed)
    base = 1e5 if seed % 2 == 1 else 0.0
    scale = 1e-2 if seed % 2 == 1 else 1.0
    arr = base + np.cumsum(rng.normal(0.0, scale, size=24))
    if seed % 5 == 0:
        arr[7:12] = arr[6]
    window = 3 + (seed % 5)
    actual = _eval_runtime_op("ts_autocorr", pd.Series(arr), window, pd.Series(["A"] * len(arr)))
    expected = _reference_ts_autocorr(arr, window)
    finite = actual.dropna()
    assert np.isfinite(finite).all()
    assert (finite.abs() <= 1.0).all()
    np.testing.assert_allclose(actual.to_numpy(), expected, atol=1e-8, rtol=0.0, equal_nan=True)


@pytest.mark.parametrize("scale_k", [0.01, 3.7, 100.0])
def test_ts_autocorr_prefix_code_isolation_and_scale_invariance(scale_k: float) -> None:
    """D3 (I1/I7): ts_autocorr is prefix-invariant, code-isolated, and scale/shift invariant."""
    dates = pd.bdate_range("2024-01-02", periods=10)
    vals_a = np.array([10.0, 10.2, 9.9, 10.5, 10.1, 10.7, 10.3, 10.9, 10.4, 11.0])
    vals_b = np.array([200.0, 199.5, 200.5, 199.0, 201.0, 198.5, 201.5, 198.0, 202.0, 197.5])
    panel = pd.DataFrame(
        {
            "date": list(dates) * 2,
            "code": ["A"] * 10 + ["B"] * 10,
            "daily_close": np.concatenate([vals_a, vals_b]),
        }
    )
    expr = _op("ts_autocorr", _feature("daily_close"), _window(5))
    full = evaluate_expression(expr, panel)

    cutoff = dates[6]
    prefix_mask = panel["date"] <= cutoff
    truncated = evaluate_expression(expr, panel.loc[prefix_mask])
    tampered_df = panel.copy()
    tampered_df.loc[~prefix_mask, "daily_close"] = 1e6
    tampered = evaluate_expression(expr, tampered_df).loc[prefix_mask]

    pd.testing.assert_series_equal(full.loc[prefix_mask], truncated, atol=1e-12, rtol=0.0)
    pd.testing.assert_series_equal(full.loc[prefix_mask], tampered, atol=1e-12, rtol=0.0)

    scaled_df = panel.assign(daily_close=panel["daily_close"] * scale_k)
    shifted_df = panel.assign(daily_close=panel["daily_close"] + 1e5)
    np.testing.assert_allclose(evaluate_expression(expr, scaled_df), full, atol=1e-8, rtol=0.0, equal_nan=True)
    np.testing.assert_allclose(evaluate_expression(expr, shifted_df), full, atol=1e-8, rtol=0.0, equal_nan=True)


# ---------------------------------------------------------------------------
# D4 & D5: VWAP / close_vwap_gap (#6, I7)
# ---------------------------------------------------------------------------


def test_vwap_and_close_vwap_gap_counterexample_and_intraday_ops_parity() -> None:
    """D4: NaN price/money/invalid volume use a single valid mask matching intraday_ops._group_vwap."""
    work = pd.DataFrame(
        {
            "date": pd.to_datetime(
                [
                    "2024-01-02 09:35", "2024-01-02 09:40", "2024-01-02 09:45",
                    "2024-01-02 09:35", "2024-01-02 09:40", "2024-01-02 09:45",
                    "2024-01-02 09:35", "2024-01-02 09:40",
                ]
            ),
            "trading_date": pd.to_datetime(["2024-01-02"] * 8),
            "code": ["A"] * 3 + ["B"] * 3 + ["C"] * 2,
            "close": [100.0, np.nan, 110.0, 20.0, 30.0, 40.0, np.nan, np.nan],
            "volume": [1.0, 8.0, 1.0, 2.0, -5.0, np.nan, 3.0, 4.0],
        }
    )
    grouped = work.groupby(["trading_date", "code"], sort=True)
    vwap = aggregate_intraday_feature_series(work, grouped, {"name": "v", "field": "close", "aggregator": "vwap"})
    gap = aggregate_intraday_feature_series(work, grouped, {"name": "g", "field": "close", "aggregator": "close_vwap_gap"})
    oracle = _group_vwap(work, [work["trading_date"], work["code"]], "close", epsilon=0.0)

    pd.testing.assert_series_equal(vwap, oracle.sort_index(), check_names=False, atol=1e-12, rtol=0.0)
    np.testing.assert_allclose(vwap.loc[(pd.Timestamp("2024-01-02"), "A")], 105.0, atol=1e-12)
    np.testing.assert_allclose(gap.loc[(pd.Timestamp("2024-01-02"), "A")], (110.0 - 105.0) / 105.0, atol=1e-12)
    np.testing.assert_allclose(vwap.loc[(pd.Timestamp("2024-01-02"), "B")], 20.0, atol=1e-12)
    assert np.isnan(vwap.loc[(pd.Timestamp("2024-01-02"), "C")])
    assert np.isnan(gap.loc[(pd.Timestamp("2024-01-02"), "C")])

    # money / volume fallback branch when spec field is absent
    money_work = pd.DataFrame(
        {
            "trading_date": pd.to_datetime(["2024-01-02"] * 5),
            "code": ["A"] * 3 + ["C"] * 2,
            "close": [100.0, 105.0, 110.0, 10.0, 12.0],
            "money": [100.0, np.nan, 110.0, np.nan, 50.0],
            "volume": [1.0, 8.0, 1.0, 3.0, -1.0],
        }
    )
    money_grouped = money_work.groupby(["trading_date", "code"], sort=True)
    m_vwap = aggregate_intraday_feature_series(money_work, money_grouped, {"name": "mv", "field": "vwap_px", "aggregator": "vwap"})
    m_gap = aggregate_intraday_feature_series(money_work, money_grouped, {"name": "mg", "field": "vwap_px", "aggregator": "close_vwap_gap"})
    m_oracle = _group_vwap(money_work, [money_work["trading_date"], money_work["code"]], "vwap_px", epsilon=0.0)
    pd.testing.assert_series_equal(m_vwap, m_oracle.sort_index(), check_names=False, atol=1e-12, rtol=0.0)
    np.testing.assert_allclose(m_vwap.loc[(pd.Timestamp("2024-01-02"), "A")], 105.0, atol=1e-12)
    np.testing.assert_allclose(m_gap.loc[(pd.Timestamp("2024-01-02"), "A")], (110.0 - 105.0) / 105.0, atol=1e-12)
    assert np.isnan(m_vwap.loc[(pd.Timestamp("2024-01-02"), "C")])


@pytest.mark.parametrize("scale_k", [0.01, 3.7, 100.0])
def test_vwap_and_close_vwap_gap_adjustment_scale_invariance(scale_k: float) -> None:
    """D5 (I7): scaling price*k and volume/k leaves close_vwap_gap invariant and scales vwap by k."""
    base = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-02 09:35", "2024-01-02 09:40", "2024-01-02 09:45"]),
            "trading_date": pd.to_datetime(["2024-01-02"] * 3),
            "code": ["A"] * 3,
            "close": [100.0, np.nan, 110.0],
            "volume": [1.0, 8.0, 1.0],
            "money": [100.0, np.nan, 110.0],
        }
    )
    scaled = base.assign(close=base["close"] * scale_k, volume=base["volume"] / scale_k)
    g0 = base.groupby(["trading_date", "code"], sort=True)
    g1 = scaled.groupby(["trading_date", "code"], sort=True)

    v0 = aggregate_intraday_feature_series(base, g0, {"name": "v", "field": "close", "aggregator": "vwap"})
    v1 = aggregate_intraday_feature_series(scaled, g1, {"name": "v", "field": "close", "aggregator": "vwap"})
    c0 = aggregate_intraday_feature_series(base, g0, {"name": "g", "field": "close", "aggregator": "close_vwap_gap"})
    c1 = aggregate_intraday_feature_series(scaled, g1, {"name": "g", "field": "close", "aggregator": "close_vwap_gap"})

    pd.testing.assert_series_equal(v1, v0 * scale_k, atol=1e-12, rtol=0.0)
    pd.testing.assert_series_equal(c1, c0, atol=1e-12, rtol=0.0)

    # money/volume branch with close scaled by k, money unchanged, volume/k
    mv0 = aggregate_intraday_feature_series(base, g0, {"name": "v", "field": "vwap_px", "aggregator": "vwap"})
    mv1 = aggregate_intraday_feature_series(scaled, g1, {"name": "v", "field": "vwap_px", "aggregator": "vwap"})
    mc0 = aggregate_intraday_feature_series(base, g0, {"name": "g", "field": "vwap_px", "aggregator": "close_vwap_gap"})
    mc1 = aggregate_intraday_feature_series(scaled, g1, {"name": "g", "field": "vwap_px", "aggregator": "close_vwap_gap"})
    pd.testing.assert_series_equal(mv1, mv0 * scale_k, atol=1e-12, rtol=0.0)
    pd.testing.assert_series_equal(mc1, mc0, atol=1e-12, rtol=0.0)


# ---------------------------------------------------------------------------
# D6: I5 Mining vs Compiled & Promoted Parity
# ---------------------------------------------------------------------------


def test_compiled_factor_and_promoted_factors_match_runtime_i5(tmp_path: Path) -> None:
    """D6 (I5): compiled rsi/ts_autocorr/vwap/close_vwap_gap and synced promoted factors match runtime."""
    assert "_compute_rolling_binary_moments" in runtime_source_for_operators({"ts_autocorr"})

    cfg = _full_dsl_config()
    fs = build_feature_space(cfg)
    expr = _op(
        "add",
        _op("rsi", _feature("intraday_vwap_close"), _window(4)),
        _op("ts_autocorr", _feature("intraday_close_vwap_gap_close"), _window(5)),
    )

    days = pd.bdate_range("2024-01-02", periods=20)
    rng = np.random.default_rng(123)
    rows = []
    for day_idx, day in enumerate(days):
        ts = pd.date_range(day + pd.Timedelta(hours=9, minutes=35), periods=6, freq="5min")
        for code, base in [("000001.SZ", 100000.0), ("000002.SZ", 50.0)]:
            op = base + day_idx * 0.05 + rng.normal(0.0, 0.01, len(ts))
            cl = op + rng.normal(0.0, 0.01, len(ts))
            lo = np.minimum(op, cl) - 0.005
            hi = np.maximum(op, cl) + 0.005
            vol = rng.uniform(100.0, 500.0, len(ts))
            if day_idx == 5:
                cl[1] = np.nan
                lo[2] = np.nan
                op[3] = np.nan
            rows.append(
                pd.DataFrame(
                    {
                        "date": ts, "code": code, "open": op, "high": hi,
                        "low": lo, "close": cl, "volume": vol, "money": cl * vol, "factor": 1.0,
                    }
                )
            )
    intraday = pd.concat(rows, ignore_index=True)

    # 1. Freshly compiled symbolic factor containing rsi, ts_autocorr, vwap, close_vwap_gap
    out_file = compile_factor_file(
        SearchCandidate(expr, {}, {}, 0.1, 5), cfg, fs, tmp_path / "probe_i5_ops.py"
    )
    compiled_cls = FactorLoader.load_factor_class_from_file(str(out_file))[0]
    sys.modules.pop(FactorLoader._module_name_for_path(out_file), None)
    compiled_df = compiled_cls(
        None, "probe_i5", str(days[0].date()), str(days[-1].date()), ["000001.SZ", "000002.SZ"], pit_enabled=False
    ).calculate_factor(intraday)

    work = intraday.copy()
    work["trading_date"] = work["date"].dt.normalize()
    grouped = work.groupby(["trading_date", "code"], sort=True)
    specs_map = {
        "intraday_vwap_close": {"name": "intraday_vwap_close", "field": "close", "aggregator": "vwap"},
        "intraday_close_vwap_gap_close": {"name": "intraday_close_vwap_gap_close", "field": "close", "aggregator": "close_vwap_gap"},
        "intraday_mean_open": {"name": "intraday_mean_open", "field": "open", "aggregator": "mean"},
        "intraday_vwap_open": {"name": "intraday_vwap_open", "field": "open", "aggregator": "vwap"},
        "intraday_mean_close": {"name": "intraday_mean_close", "field": "close", "aggregator": "mean"},
        "intraday_vwap_low": {"name": "intraday_vwap_low", "field": "low", "aggregator": "vwap"},
    }
    feat_df = (
        pd.concat([aggregate_intraday_feature_series(work, grouped, s) for s in specs_map.values()], axis=1)
        .reset_index()
        .rename(columns={"trading_date": "date"})
        .sort_values(["date", "code"], kind="mergesort")
        .reset_index(drop=True)
        .replace([np.inf, -np.inf], np.nan)
    )
    runtime_vals = evaluate_expression(expr, feat_df)
    runtime_df = feat_df[["date", "code"]].assign(factor=runtime_vals).pivot(index="date", columns="code", values="factor").sort_index()
    pd.testing.assert_frame_equal(compiled_df, runtime_df, atol=1e-12, rtol=0.0)


def test_nere3265_runtime_namespace_single_source_93_operators_parity() -> None:
    """NERE-3265 TD-P0-5 (I5): RUNTIME_NAMESPACE_SOURCE is generated from _RUNTIME_OPERATOR_BINDINGS with 93-op parity."""
    import ast
    from factor_mining.symbolic import operator_runtime as ort

    # Verify source file no longer duplicates a raw multi-operator string literal for RUNTIME_NAMESPACE_SOURCE.
    mod_ast = ast.parse(Path(ort.__file__).read_text(encoding="utf-8"))
    ns_assigns = [
        node.value
        for node in mod_ast.body
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "RUNTIME_NAMESPACE_SOURCE" for t in node.targets)
    ]
    assert len(ns_assigns) == 1 and not isinstance(ns_assigns[0], ast.Constant)

    # Verify generated RUNTIME_NAMESPACE_SOURCE matches _RUNTIME_OPERATOR_BINDINGS across all 93 operators.
    ns_tree = ast.parse(ort.RUNTIME_NAMESPACE_SOURCE)
    fn_node = next(n for n in ns_tree.body if isinstance(n, ast.FunctionDef) and n.name == "runtime_namespace")
    dict_arg = next(
        stmt.value.args[0]
        for stmt in fn_node.body
        if isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Call)
        and isinstance(stmt.value.func, ast.Attribute)
        and stmt.value.func.attr == "update"
    )
    reserved = {"features", "dates", "codes", "in_pool", "__builtins__"}
    generated_ops = {
        ast.literal_eval(k): ast.unparse(v)
        for k, v in zip(dict_arg.keys, dict_arg.values)
        if ast.literal_eval(k) not in reserved
    }
    expected_ops = {
        k: ast.unparse(ast.parse(v, mode="eval").body)
        for k, v in ort._RUNTIME_OPERATOR_BINDINGS.items()
    }
    assert len(expected_ops) == 93
    assert generated_ops == expected_ops

    # Behavioral parity between runtime_namespace and freshly compiled full-operator namespace.
    full_globals: dict = {}
    exec(ort.RUNTIME_SOURCE, full_globals)
    exec(ort.runtime_namespace_source_for_operators(set(ort._RUNTIME_OPERATOR_BINDINGS)), full_globals)
    dates = pd.Series(pd.bdate_range("2024-01-02", periods=6).tolist() * 2)
    codes = pd.Series(["A"] * 6 + ["B"] * 6)
    x = pd.Series([10.0, 11.0, 10.5, 12.0, 11.5, 13.0, 20.0, 19.0, 21.0, 20.5, 22.0, 21.5])
    y = pd.Series([1.0, 2.0, 1.5, 2.5, 2.0, 3.0, 4.0, 3.5, 4.5, 4.0, 5.0, 4.5])
    feats = {"x": x, "y": y, "log_market_cap": pd.Series(np.linspace(1.0, 2.0, len(x)))}
    ns_direct = ort.runtime_namespace(feats, dates, codes)
    ns_compiled = full_globals["runtime_namespace"](feats, dates, codes)
    assert set(expected_ops).issubset(ns_direct) and set(expected_ops).issubset(ns_compiled)
    for op_name, args in (
        ("add", (x, y)), ("div", (x, y)), ("log", (x,)), ("cs_rank", (x,)),
        ("ts_mean", (x, 3)), ("ts_corr", (x, y, 4)), ("rsi", (x, 3)), ("where", (x > 15.0, x, y)),
        ("neutralize_size", (x,)),
    ):
        pd.testing.assert_series_equal(ns_direct[op_name](*args), ns_compiled[op_name](*args), atol=1e-12, rtol=0.0)


def test_nere3265_runtime_operator_dependency_closure_parity() -> None:
    """NERE-3265 R1 P1-4 (I5): all 93 operators compiled via minimal dependency closure match runtime_namespace."""
    import inspect
    from factor_mining.symbolic import operator_runtime as rt

    dates = pd.Series(list(pd.bdate_range("2024-01-02", periods=16)) * 3)
    codes = pd.Series(np.repeat(list("ABC"), 16))
    x = pd.Series(4.0 + np.arange(48) % 9 / 5)
    x.iloc[4] = np.nan
    y = pd.Series(1.1 + np.arange(48) % 7 / 7)
    pool = pd.Series(np.arange(48) % 5 != 0)
    features = {"x": x, "y": y, "log_market_cap": y, "log_book_to_market": y}
    values = dict(
        a=x, b=y, c=x > y + 3, w=5, q=0.5, m=2, limit=0.04,
        short=3, long=6, target=1.0,
    )
    local = rt.runtime_namespace(features, dates, codes, pool)
    assert len(rt._RUNTIME_OPERATOR_BINDINGS) == 93
    for name in rt._RUNTIME_OPERATOR_BINDINGS:
        env = {"np": np, "pd": pd}
        exec(rt.runtime_source_for_operators({name}), env)
        exec(rt.runtime_namespace_source_for_operators({name}), env)
        compiled = env["runtime_namespace"](features, dates, codes, pool)
        args = [
            2.0 if name in ("power", "pow") and p == "b" else values[p]
            for p in inspect.signature(local[name]).parameters
        ]
        pd.testing.assert_series_equal(
            local[name](*args), compiled[name](*args), atol=1e-12, rtol=0
        )

