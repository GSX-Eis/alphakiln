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


# ---------------------------------------------------------------------------
# NERE-3269 (T1-D): No exec(), narrow error handling, zero local path leak,
# duplicate key fail-closed, intraday all-NaN + ts_zscore parity, I1/I4/I5/I7
# ---------------------------------------------------------------------------


def test_nere3269_runtime_no_exec_and_narrow_neutralize_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """NERE-3269: operator_runtime/_runtime_ops have zero exec()/eval()/broad except; LinAlgError returns NaN while bugs propagate."""
    import ast
    from factor_mining.symbolic import _runtime_ops, operator_runtime

    for mod in (operator_runtime, _runtime_ops):
        tree = ast.parse(Path(mod.__file__).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id not in {"exec", "eval"}, f"Found {node.func.id}() in {mod.__name__}"
            if isinstance(node, ast.ExceptHandler):
                assert node.type is not None, f"Bare except in {mod.__name__}"
                if isinstance(node.type, ast.Name):
                    assert node.type.id not in {"Exception", "BaseException"}, f"Broad except in {mod.__name__}"

    dates = pd.Series(pd.to_datetime(["2024-01-02"] * 4))
    target = pd.Series([1.0, 2.0, 3.0, 4.0])
    expo = pd.Series([0.5, 1.0, 1.5, 2.0])

    monkeypatch.setattr(np.linalg, "lstsq", lambda *_a, **_kw: (_ for _ in ()).throw(np.linalg.LinAlgError("svd")))
    assert _runtime_ops._neutralize_frame(target, [expo], dates).isna().all()

    monkeypatch.setattr(np.linalg, "lstsq", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("unexpected_bug")))
    with pytest.raises(RuntimeError, match="unexpected_bug"):
        _runtime_ops._neutralize_frame(target, [expo], dates)


def test_nere3269_compiler_zero_local_path_leak_and_relative_cache_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """NERE-3269 Spec-First #1: compiled source passes public_leak_guard with 0 findings and resolves relative cache dir."""
    import importlib.util
    from scripts import public_leak_guard
    from backtest_and_analysis.analysis_runner import cache_and_persistence
    from factor_mining.symbolic.quanta_alpha import _write_factor_value_cache

    cfg = _full_dsl_config()
    fs = build_feature_space(cfg)
    expr = _op("ts_zscore", _feature("intraday_vwap_close"), _window(4))
    cand = SearchCandidate(expr, {}, {}, 0.1, 3)

    inside_cache = tmp_path / "compiled" / "factor_value_cache"
    out_inside = compile_factor_file(
        cand, cfg, fs, tmp_path / "compiled" / "probe_inside.py", factor_value_cache_dir=inside_cache
    )
    outside_abs = Path("/" + "Users" + "/alice/private_cache")
    out_outside = compile_factor_file(
        cand, cfg, fs, tmp_path / "compiled" / "probe_outside.py", factor_value_cache_dir=outside_abs
    )
    out_escape = compile_factor_file(
        cand, cfg, fs, tmp_path / "compiled" / "probe_escape.py", factor_value_cache_dir=Path("../secret_cache")
    )

    for out_file in (out_inside, out_outside, out_escape):
        raw = out_file.read_bytes()
        assert public_leak_guard.scan_bytes(out_file.name, raw) == []

    loaded_modules: list[str] = []

    def _load_cls(path: Path, name: str):
        spec = importlib.util.spec_from_file_location(name, path)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        loaded_modules.append(name)
        spec.loader.exec_module(mod)
        return next(v for v in vars(mod).values() if isinstance(v, type) and v.__module__ == name)

    try:
        cls_in = _load_cls(out_inside, "probe_inside_mod")
        cls_out = _load_cls(out_outside, "probe_outside_mod")
        cls_esc = _load_cls(out_escape, "probe_escape_mod")
        assert cls_in.FACTOR_VALUE_CACHE_DIR == "factor_value_cache"
        assert cls_out.FACTOR_VALUE_CACHE_DIR is None
        assert cls_esc.FACTOR_VALUE_CACHE_DIR is None

        # Verify relative FACTOR_VALUE_CACHE_DIR resolves against source_path.parent regardless of CWD.
        source_hash = cache_and_persistence._sha256_file(str(out_inside))
        panel = pd.DataFrame({"date": pd.to_datetime(["2024-01-02", "2024-01-03"]), "code": ["A", "A"]})
        _write_factor_value_cache(
            inside_cache,
            source_hash=source_hash,
            panel=panel,
            prediction=pd.Series([1.25, 2.5]),
            panel_hash="p",
            start_date="2024-01-02",
            end_date="2024-01-03",
        )
        other_cwd = tmp_path / "other_cwd"
        other_cwd.mkdir()
        monkeypatch.chdir(other_cwd)
        monkeypatch.delenv("QUANT_DATA_BINDINGS", raising=False)
        loaded = cache_and_persistence._load_factor_value_cache(
            cls_in, {"start_date": "2024-01-02", "end_date": "2024-01-03"}
        )
        assert loaded is not None and loaded.iloc[0, 0] == pytest.approx(1.25)
    finally:
        for mod_name in loaded_modules:
            sys.modules.pop(mod_name, None)


def test_nere3269_duplicate_date_code_fail_closed_mining_and_compiler(tmp_path: Path) -> None:
    """NERE-3269 Spec-First #2: duplicate (date, code) fails closed with ValueError in both mining and compiled paths."""
    import duckdb
    import importlib.util
    from calendar_test_support import seed_calendar
    from factor_mining.symbolic import data_loader
    from factor_mining.symbolic.feature_space import FeatureSpec
    from market_db_samples import declare_market_db

    cfg = _full_dsl_config()
    cfg["features"]["daily_price_fields"] = ["close"]
    fs = build_feature_space(cfg)

    # 1. Compiled daily factor rejects duplicate (date, code) in calculate_factor and _align_feature_frame_grid.
    daily_expr = _op("ts_mean", _feature("daily_close"), _window(2))
    daily_file = compile_factor_file(SearchCandidate(daily_expr, {}, {}, 0.0, 2), cfg, fs, tmp_path / "dup_daily.py")
    spec = importlib.util.spec_from_file_location("dup_daily_mod", daily_file)
    assert spec and spec.loader
    daily_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(daily_mod)
    daily_factor = daily_mod.DupDaily(None, "dup_daily", "2024-01-02", "2024-01-05", ["A"], pit_enabled=False)

    dup_daily = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-02", "2024-01-02", "2024-01-03"]),
            "code": ["A", "A", "A"],
            "close": [10.0, 11.0, 12.0],
            "factor": [1.0, 1.0, 1.0],
        }
    )
    with pytest.raises(ValueError, match="duplicate"):
        daily_factor.calculate_factor(dup_daily)
    with pytest.raises(ValueError, match="duplicate"):
        daily_mod._align_feature_frame_grid(dup_daily.rename(columns={"close": "daily_close"}))

    # 2. Compiled intraday factor and mining aggregate_5m_to_daily_features reject duplicate 5m (date, code).
    intra_expr = _feature("intraday_mean_close")
    intra_file = compile_factor_file(SearchCandidate(intra_expr, {}, {}, 0.0, 1), cfg, fs, tmp_path / "dup_intra.py")
    ispec = importlib.util.spec_from_file_location("dup_intra_mod", intra_file)
    assert ispec and ispec.loader
    intra_mod = importlib.util.module_from_spec(ispec)
    ispec.loader.exec_module(intra_mod)
    intra_factor = intra_mod.DupIntra(None, "dup_intra", "2024-01-02", "2024-01-05", ["A"], pit_enabled=False)

    dup_5m = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-02 09:35", "2024-01-02 09:35", "2024-01-02 09:40"]),
            "code": ["A", "A", "A"],
            "close": [10.0, 10.5, 11.0],
            "factor": [1.0, 1.0, 1.0],
        }
    )
    with pytest.raises(ValueError, match="duplicate"):
        intra_factor.calculate_factor(dup_5m)
    with pytest.raises(ValueError, match="duplicate"):
        data_loader.aggregate_5m_to_daily_features(
            dup_5m, {"intraday_mean_close": FeatureSpec("intraday_mean_close", "price_5m", "close", "5m", "mean")}
        )

    # 3. Mining build_symbolic_panel fails closed on duplicate daily (date, code) rows.
    db_path = tmp_path / "dup_mining.duckdb"
    with duckdb.connect(str(db_path)) as conn:
        declare_market_db(conn, "cn_equity")
        seed_calendar(conn, "2024-01-01", "2024-01-31")
        conn.register("_p", dup_daily.rename(columns={"code": "stock_code"}))
        conn.execute(
            "CREATE TABLE price_data_daily AS SELECT CAST(date AS DATE) AS date, stock_code, close, factor FROM _p"
        )
    ctx = data_loader.AnalysisContext(
        config_path=str(tmp_path / "cfg.json"),
        raw_config={"pit_adjustment": {"enabled": False}},
        database_config={},
        analysis_config={},
        pool_configs={},
        runtime_config={
            "duckdb_path": str(db_path),
            "price_table": "price_data_daily",
            "start_date": "2024-01-02",
            "end_date": "2024-01-05",
            "code_list": ["A"],
        },
    )
    mining_cfg = {"features": {"daily_price_fields": ["close"]}, "label": {"target_period": 1}}
    with pytest.raises(ValueError, match="duplicate|重复"):
        data_loader.build_training_panel(mining_cfg, ctx, drop_missing_labels=False)


def test_nere3269_intraday_all_nan_and_small_scale_parity() -> None:
    """NERE-3269: all-NaN intraday groups and small-scale ratios match across intraday_ops, runtime, and data_loader."""
    from factor_mining.symbolic import data_loader
    from factor_mining.symbolic.feature_space import FeatureSpec
    from factors._shared.intraday_ops import aggregate_intraday_feature

    # Unsorted bars within day + all-NaN day + all-NaN morning half + all-NaN tail(6) + small-scale 1e-13.
    rows = []
    d1, d2 = pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-03")
    mins = [pd.Timedelta(hours=9, minutes=35 + 5 * i) for i in range(8)]
    # A/d1: normal (intentionally shuffled)
    for i in [3, 0, 7, 2, 5, 1, 6, 4]:
        p = 10.0 + i * 0.5
        v = 100.0 + i * 20.0
        rows.append((d1 + mins[i], "A", p - 0.1, p + 0.2, p - 0.2, p, v, p * v))
    # A/d2: all-NaN
    for i in range(4):
        rows.append((d2 + mins[i], "A", np.nan, np.nan, np.nan, np.nan, np.nan, np.nan))
    # B/d1: all-NaN morning half, finite afternoon half
    for i in range(4):
        v = np.nan if i < 2 else 50.0 * (i + 1)
        p = np.nan if i < 2 else 20.0 + i
        rows.append((d1 + mins[i], "B", p, p, p, p, v, p * v if np.isfinite(p) else np.nan))
    # B/d2: finite first 2 bars, all-NaN last 6 bars (tail(6) all-NaN)
    for i in range(8):
        v = 30.0 if i < 2 else np.nan
        p = 15.0 + i if i < 2 else np.nan
        rows.append((d2 + mins[i], "B", p, p, p, p, v, p * v if np.isfinite(p) else np.nan))
    # C/d1: tiny 1e-13 scale (verifies no 1e-12 denominator floor in _safe_group_ratio)
    for i in range(4):
        p = (10.0 + i) * 1e-13
        v = (100.0 + i * 10.0) * 1e-15
        rows.append((d1 + mins[i], "C", p * 0.99, p * 1.01, p * 0.98, p, v, p * v))

    raw = pd.DataFrame(rows, columns=["date", "code", "open", "high", "low", "close", "volume", "money"])
    work = raw.sort_values(["code", "date"], kind="mergesort").reset_index(drop=True)
    work["trading_date"] = work["date"].dt.normalize()
    grouped = work.groupby(["trading_date", "code"], sort=True)

    checks = [
        ("volume", "sum"),
        ("close", "mean"),
        ("close", "vwap"),
        ("close", "close_vwap_gap"),
        ("close", "high_low_range"),
        ("close", "close_open_gap"),
        ("close", "morning_mean"),
        ("close", "afternoon_mean"),
        ("close", "last_n_mean"),
        ("volume", "volume_imbalance"),
        ("money", "money_imbalance"),
        ("volume", "volume_concentration"),
        ("money", "money_concentration"),
    ]
    specs = {f"f_{agg}_{fld}": FeatureSpec(f"f_{agg}_{fld}", "price_5m", fld, "5m", agg) for fld, agg in checks}
    loader_df = data_loader.aggregate_5m_to_daily_features(raw, specs).set_index(["date", "code"]).sort_index()

    for fld, agg in checks:
        name = f"f_{agg}_{fld}"
        shared = aggregate_intraday_feature(raw, fld, agg, feature_name=name).sort_index()
        runtime = aggregate_intraday_feature_series(work, grouped, {"name": name, "field": fld, "aggregator": agg}).sort_index()
        pd.testing.assert_series_equal(runtime, shared, check_names=False, atol=1e-12, rtol=0.0)
        pd.testing.assert_series_equal(loader_df[name], shared, check_names=False, atol=1e-12, rtol=0.0)

    # Explicit semantic checks on degenerate windows:
    assert np.isnan(loader_df.loc[(d2, "A"), "f_sum_volume"])
    assert np.isnan(loader_df.loc[(d1, "B"), "f_volume_imbalance_volume"])
    assert np.isnan(loader_df.loc[(d2, "B"), "f_volume_concentration_volume"])
    assert np.isfinite(loader_df.loc[(d1, "C"), "f_volume_imbalance_volume"])


@pytest.mark.parametrize("scale_k", [0.05, 13.7, 1e-200, 1e200])
def test_nere3269_ts_zscore_stability_and_panel_ops_parity(scale_k: float) -> None:
    """NERE-3269 (I7): symbolic ts_zscore matches factors._shared.panel_ops.ts_zscore across extreme scales & post-outlier windows."""
    from factors._shared.panel_ops import ts_zscore as shared_ts_zscore

    assert "_window_zscore" in runtime_source_for_operators({"ts_zscore"})
    dates = pd.bdate_range("2024-01-02", periods=10)
    wide = pd.DataFrame(
        {
            "A": [1e8, 1.0, 2.0, 3.0, 4.0, 5.0, 5.0, 5.0, 5.0, 6.0],
            "B": [100000.00, 100000.01, 100000.00, 100000.02, 100000.01, np.nan, 10.0, 11.0, 12.0, 13.0],
        },
        index=dates,
    )
    scaled = wide * scale_k
    long_df = scaled.stack(future_stack=True).reset_index()
    long_df.columns = ["date", "code", "x"]
    ns = runtime_namespace({"x": long_df["x"]}, long_df["date"], long_df["code"])
    runtime_wide = (
        long_df[["date", "code"]]
        .assign(z=ns["ts_zscore"](long_df["x"], 3))
        .pivot(index="date", columns="code", values="z")
        .sort_index()
    )
    expected_wide = shared_ts_zscore(scaled, window=3)
    pd.testing.assert_frame_equal(runtime_wide, expected_wide, check_names=False, check_freq=False, atol=1e-12, rtol=0.0)
    # Post-outlier window [2, 3, 4] has exact z-score 1.0 and constant [5, 5, 5] is NaN.
    np.testing.assert_allclose(runtime_wide.loc[dates[4], "A"], 1.0, atol=1e-12)
    assert np.isnan(runtime_wide.loc[dates[8], "A"])
    # Scaling by finite non-extreme k preserves invariance vs unscaled baseline.
    if scale_k in (0.05, 13.7):
        base_wide = shared_ts_zscore(wide, window=3)
        pd.testing.assert_frame_equal(runtime_wide, base_wide, check_names=False, check_freq=False, atol=1e-9, rtol=0.0)


def test_nere3269_clean_subprocess_i5_parity_and_i1_i4_i7(tmp_path: Path) -> None:
    """NERE-3269 Spec-First #3/#4 (I1/I4/I5/I7): isolated subprocess compiled factor matches mining engine & passes I1/I4/I7."""
    import json
    import subprocess
    from factor_mining.symbolic import data_loader

    cfg = {
        "search": {"enable_full_dsl": True, "constants": {"enabled": True}},
        "features": {
            "daily_price_fields": ["close", "volume"],
            "intraday_5m_fields": ["close", "volume"],
            "intraday_aggregators": ["vwap", "close_vwap_gap", "sum", "volume_imbalance"],
        },
    }
    fs = build_feature_space(cfg)
    expr = _op(
        "add",
        _op("ts_zscore", _feature("intraday_close_vwap_gap_close"), _window(3)),
        _op("cs_rank", _feature("intraday_volume_imbalance_volume")),
    )
    out_file = compile_factor_file(SearchCandidate(expr, {}, {}, 0.2, 5), cfg, fs, tmp_path / "clean_i5_factor.py")

    days = pd.bdate_range("2024-01-02", periods=15)
    rng = np.random.default_rng(3269)

    def _build_intraday(scale_k: float = 1.0, perturb_b_pre_exit: bool = False) -> pd.DataFrame:
        rows = []
        for day_idx, day in enumerate(days):
            ts = pd.date_range(day + pd.Timedelta(hours=9, minutes=35), periods=6, freq="5min")
            for code, base in [("A", 100000.0), ("B", 50.0), ("C", 25.0)]:
                # I4: Stock B exits pool with missing bars on days 5..8, then re-enters on days 9..14.
                if code == "B" and 5 <= day_idx <= 8:
                    continue
                shift = 500.0 if (perturb_b_pre_exit and code == "B" and day_idx < 5) else 0.0
                if code == "C" and day_idx == 4:
                    # All-NaN intraday window
                    cl = np.full(len(ts), np.nan)
                    vol = np.full(len(ts), np.nan)
                else:
                    noise = rng.normal(0.0, base * 0.002, len(ts))
                    spike = 1e5 if (code == "A" and day_idx == 1) else 0.0
                    cl = (base + shift + spike + day_idx * 0.1 + noise) * scale_k
                    vol = rng.uniform(100.0, 400.0, len(ts)) / scale_k
                rows.append(
                    pd.DataFrame(
                        {
                            "date": ts, "code": code, "open": cl, "high": cl * 1.001,
                            "low": cl * 0.999, "close": cl, "volume": vol, "money": cl * vol, "factor": 1.0,
                        }
                    )
                )
        return pd.concat(rows, ignore_index=True)

    # Fix RNG seed deterministically across builds
    rng = np.random.default_rng(3269)
    intraday = _build_intraday(scale_k=1.0)
    data_parquet = tmp_path / "intraday.parquet"
    intraday.to_parquet(data_parquet, index=False)

    # I5: Execute compiled factor file in a clean isolated subprocess without importing factor_mining.
    repo_root = Path(__file__).resolve().parents[1]
    script = (
        "import importlib.util, json, sys, pandas as pd\n"
        f"sys.path.insert(0, {str(repo_root)!r})\n"
        f"spec = importlib.util.spec_from_file_location('clean_i5', {str(out_file)!r})\n"
        "mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)\n"
        "assert 'factor_mining' not in sys.modules\n"
        f"raw = pd.read_parquet({str(data_parquet)!r})\n"
        f"f = mod.CleanI5Factor(None, 'i5', {str(days[0].date())!r}, {str(days[-1].date())!r}, ['A', 'B', 'C'], pit_enabled=False)\n"
        "res = f.calculate_factor(raw)\n"
        "print(json.dumps({'dates': [str(d.date()) for d in res.index], 'cols': list(res.columns), 'vals': res.where(res.notna(), None).values.tolist()}))\n"
    )
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True)
    payload = json.loads(proc.stdout)
    compiled_df = pd.DataFrame(
        payload["vals"], index=pd.to_datetime(payload["dates"]), columns=payload["cols"], dtype=float
    )

    # Mining engine reference using aligned continuous grid (same contract as data_loader.build_symbolic_panel).
    agg = data_loader.aggregate_5m_to_daily_features(intraday, fs.features)
    full_grid = pd.MultiIndex.from_product([days, ["A", "B", "C"]], names=["date", "code"])
    mining_panel = agg.set_index(["date", "code"]).reindex(full_grid).reset_index().replace([np.inf, -np.inf], np.nan)
    mining_vals = evaluate_expression(expr, mining_panel)
    mining_df = mining_panel[["date", "code"]].assign(factor=mining_vals).pivot(index="date", columns="code", values="factor").sort_index()
    pd.testing.assert_frame_equal(compiled_df, mining_df, check_names=False, atol=1e-9, rtol=0.0)

    # Load locally for fast I1 / I4 / I7 assertions (sub-second).
    compiled_cls = FactorLoader.load_factor_class_from_file(str(out_file))[0]
    sys.modules.pop(FactorLoader._module_name_for_path(out_file), None)
    factor = compiled_cls(None, "i5", str(days[0].date()), str(days[-1].date()), ["A", "B", "C"], pit_enabled=False)

    # I1: truncation + future extreme (+1e6 / NaN) perturbation leaves t <= T1 identical.
    cutoff = days[9]
    prefix_mask = intraday["date"].dt.normalize() <= cutoff
    truncated_df = factor.calculate_factor(intraday.loc[prefix_mask].copy())
    tampered_hi = intraday.copy()
    tampered_hi.loc[~prefix_mask, ["open", "high", "low", "close", "volume"]] = 1e6
    tampered_nan = intraday.copy()
    tampered_nan.loc[~prefix_mask, ["open", "high", "low", "close", "volume"]] = np.nan
    pd.testing.assert_frame_equal(compiled_df.loc[:cutoff], truncated_df, check_names=False, atol=1e-12, rtol=0.0)
    pd.testing.assert_frame_equal(compiled_df.loc[:cutoff], factor.calculate_factor(tampered_hi).loc[:cutoff], check_names=False, atol=1e-12, rtol=0.0)
    pd.testing.assert_frame_equal(compiled_df.loc[:cutoff], factor.calculate_factor(tampered_nan).loc[:cutoff], check_names=False, atol=1e-12, rtol=0.0)

    # I4: Stock B missing days 5..8 -> NaN on days 5..8 and warmup 9..10; changing pre-exit days 0..4 never bleeds into re-entry days 9..14.
    assert compiled_df.loc[days[5:11], "B"].isna().all()
    rng = np.random.default_rng(3269)
    intraday_perturbed_b = _build_intraday(scale_k=1.0, perturb_b_pre_exit=True)
    reentry_df = factor.calculate_factor(intraday_perturbed_b)
    pd.testing.assert_series_equal(compiled_df.loc[days[9:], "B"], reentry_df.loc[days[9:], "B"], check_names=False, atol=1e-12, rtol=0.0)

    # I7: Dimensionless expression invariant under (P * k, V / k) for k in (0.05, 13.7).
    for k in (0.05, 13.7):
        scaled_in = intraday.copy()
        for col in ("open", "high", "low", "close"):
            scaled_in[col] = scaled_in[col] * k
        scaled_in["volume"] = scaled_in["volume"] / k
        scaled_df = factor.calculate_factor(scaled_in)
        pd.testing.assert_frame_equal(scaled_df, compiled_df, check_names=False, atol=1e-9, rtol=0.0)


@pytest.mark.parametrize(("agg", "prices", "volumes"), [
    ("mean", np.array([10.1, 10.3], dtype=np.float32), [1, 1]),
    ("vwap", [4_000_000_000] * 2, [4_000_000_000] * 2),
])
def test_intraday_numeric_dtype_parity(tmp_path, agg, prices, volumes):
    """NERE-3269 R1 P1-2 (I5): float32 mean and large int64 VWAP match across mining, compiled, and shared paths."""
    from factor_mining.symbolic.data_loader import aggregate_5m_to_daily_features
    from factors._shared.intraday_ops import aggregate_intraday_feature

    cfg = {"features": {"intraday_5m_fields": ["close"], "intraday_aggregators": [agg]}}
    fs = build_feature_space(cfg)
    expr = _feature(f"intraday_{agg}_close")
    path = compile_factor_file(SearchCandidate(expr, {}, {}, 0.0, 1), cfg, fs, tmp_path / "probe.py")
    cls = FactorLoader.load_factor_class_from_file(str(path))[0]
    sys.modules.pop(FactorLoader._module_name_for_path(path), None)
    factor = cls(None, "probe", "2024-01-02", "2024-01-02", ["A"], pit_enabled=False)
    raw = pd.DataFrame({
        "date": pd.date_range("2024-01-02 09:35", periods=2, freq="5min"),
        "code": ["A", "A"], "close": prices, "volume": volumes,
    })
    mined = evaluate_expression(expr, aggregate_5m_to_daily_features(raw, fs.features)).iloc[0]
    compiled = factor.calculate_factor(raw).iloc[0, 0]
    shared = aggregate_intraday_feature(raw, "close", agg).iloc[0]
    np.testing.assert_allclose([mined, compiled], [shared, shared], atol=1e-9, rtol=0)


def test_relative_cache_argument_round_trip(tmp_path, monkeypatch):
    """NERE-3269 R1 P1-3: relative output_path & cache_dir resolve via caller CWD and serialize relative to source dir."""
    from backtest_and_analysis.analysis_runner import cache_and_persistence as cache
    from factor_mining.symbolic.quanta_alpha import _write_factor_value_cache
    from utils import data_store

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(data_store, "binding_contract", lambda: {})
    monkeypatch.setattr(data_store, "_is_remote_strict", lambda: False)
    cfg = _full_dsl_config()
    expr = _feature("intraday_mean_close")
    cache_dir = Path("compiled/factor_value_cache")
    path = compile_factor_file(
        SearchCandidate(expr, {}, {}, 0.0, 1),
        cfg,
        build_feature_space(cfg),
        Path("compiled/probe.py"),
        factor_value_cache_dir=cache_dir,
    )
    window = {"start_date": "2024-01-02", "end_date": "2024-01-02"}
    panel = pd.DataFrame({"date": pd.to_datetime(["2024-01-02"]), "code": ["A"]})
    _write_factor_value_cache(
        cache_dir,
        source_hash=cache._sha256_file(str(path)),
        panel=panel,
        prediction=pd.Series([1.25]),
        panel_hash="p",
        **window,
    )
    cls = FactorLoader.load_factor_class_from_file(str(path.resolve()))[0]
    try:
        hit = cache._load_factor_value_cache(cls, window)
        assert hit is not None and hit.iloc[0, 0] == 1.25
    finally:
        sys.modules.pop(FactorLoader._module_name_for_path(path), None)


def test_nere3269_serialize_cache_dir_rejects_windows_root_relative_and_outside_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """NERE-3269 R1 P0: drive-less rooted paths (Windows root-relative) and outside/drive paths serialize to None."""
    from pathlib import PureWindowsPath
    from factor_mining.symbolic.compiler import _serialize_factor_value_cache_dir

    # Simulate Windows Path where a drive-less root-relative path has is_absolute() == False but resolves to drive root.
    class _FakeWinRootPath(PureWindowsPath):
        def resolve(self):
            if self.drive:
                return self
            if self.root:
                return _FakeWinRootPath("C:" + str(self))
            return _FakeWinRootPath("C:\\work\\compiled") / self

    monkeypatch.setattr("factor_mining.symbolic.compiler.Path", _FakeWinRootPath)
    win_out = _FakeWinRootPath("C:\\work\\compiled\\probe.py")
    assert _serialize_factor_value_cache_dir("/" + "Users" + "/alice/private_cache", win_out) is None
    assert _serialize_factor_value_cache_dir("\\" + "Users" + "\\alice\\private_cache", win_out) is None
    assert _serialize_factor_value_cache_dir("C:\\work\\other\\cache", win_out) is None
    assert _serialize_factor_value_cache_dir("C:\\work\\compiled\\factor_value_cache", win_out) == "factor_value_cache"
    assert _serialize_factor_value_cache_dir("factor_value_cache", win_out) == "factor_value_cache"


@pytest.mark.parametrize("field", ["money", "close"])
@pytest.mark.parametrize("aggregator", ["vwap", "close_vwap_gap"])
def test_nere3288_intraday_vwap_money_and_close_i5_three_path_parity(field: str, aggregator: str) -> None:
    """NERE-3288 C3 (I5): intraday_ops, _runtime_ops, and extracted INTRADAY_AGGREGATION_SOURCE agree on field='money' and 'close'."""
    from factor_mining.symbolic.operator_runtime import INTRADAY_AGGREGATION_SOURCE
    from factors._shared.intraday_ops import aggregate_intraday_feature

    # Construct bars where money = true_vwap * volume and true_vwap != close, plus an invalid bar (negative volume).
    d1, d2 = pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-03")
    raw = pd.DataFrame(
        {
            "date": pd.to_datetime(
                [
                    "2024-01-02 09:35", "2024-01-02 09:40", "2024-01-02 09:45",
                    "2024-01-03 09:35", "2024-01-03 09:40",
                ]
            ),
            "code": ["A", "A", "A", "B", "B"],
            "close": [10.0, 12.0, 14.0, 20.0, 25.0],
            "volume": [100.0, 300.0, -50.0, 200.0, 400.0],
            # True bar VWAPs: A -> [10.5, 11.5, (ignored)], B -> [21.0, 24.0]
            "money": [1050.0, 3450.0, 9999.0, 4200.0, 9600.0],
        }
    )
    work = raw.assign(trading_date=raw["date"].dt.normalize())
    grouped = work.groupby(["trading_date", "code"], sort=True)
    spec = {"name": f"f_{aggregator}_{field}", "field": field, "aggregator": aggregator}

    # Path 1: factors._shared.intraday_ops
    shared = aggregate_intraday_feature(raw, field, aggregator, feature_name=spec["name"]).sort_index()
    # Path 2: factor_mining.symbolic._runtime_ops via operator_runtime
    runtime = aggregate_intraday_feature_series(work, grouped, spec).sort_index()
    # Path 3: extracted standalone INTRADAY_AGGREGATION_SOURCE
    extracted_ns: dict = {"np": np, "pd": pd}
    exec(INTRADAY_AGGREGATION_SOURCE, extracted_ns)
    compiled = extracted_ns["_aggregate_intraday_feature_series"](work, grouped, spec).sort_index()

    pd.testing.assert_series_equal(runtime, shared, check_names=False, atol=1e-12, rtol=0.0)
    pd.testing.assert_series_equal(compiled, shared, check_names=False, atol=1e-12, rtol=0.0)

    # Exact hand-calculated truth
    if field == "money":
        vwap_a = (1050.0 + 3450.0) / (100.0 + 300.0)  # 11.25
        vwap_b = (4200.0 + 9600.0) / (200.0 + 400.0)  # 23.0
    else:
        vwap_a = (10.0 * 100.0 + 12.0 * 300.0) / (100.0 + 300.0)  # 11.5
        vwap_b = (20.0 * 200.0 + 25.0 * 400.0) / (200.0 + 400.0)  # 23.3333...

    expected_a = vwap_a if aggregator == "vwap" else (14.0 - vwap_a) / abs(vwap_a)
    expected_b = vwap_b if aggregator == "vwap" else (25.0 - vwap_b) / abs(vwap_b)
    np.testing.assert_allclose(shared.loc[(d1, "A")], expected_a, atol=1e-12, rtol=0.0)
    np.testing.assert_allclose(shared.loc[(d2, "B")], expected_b, atol=1e-12, rtol=0.0)


@pytest.mark.parametrize("search", [{"enable_full_dsl": True}, {"dsl": "full"}])
def test_trend_candidates_use_slope_without_sequence(search):
    from factor_mining.symbolic.dso_tokens import build_dso_vocab
    from factor_mining.symbolic.feature_space import build_operator_registry

    cfg = {"search": search, "features": {"daily_price_fields": ["close"]}}
    space = build_feature_space(cfg)
    vocab = build_dso_vocab(space, search)
    for names in (build_operator_registry(cfg), space.operators, {t.value for t in vocab.tokens}):
        assert "sequence" not in names and "ts_slope" in names


@pytest.mark.parametrize("legacy", [True, False], ids=["sequence", "ts_slope"])
def test_trend_compiled_replay_i5(tmp_path, legacy):
    from factor_mining.symbolic.expression import deserialize_expression

    cfg = {"search": {"enable_full_dsl": True}, "features": {"daily_price_fields": ["close"]}}
    days = pd.bdate_range("2024-01-02", periods=6)
    raw = pd.DataFrame({"date": days, "code": "A", "close": np.arange(6) * 2., "factor": 1.})
    frame = raw.rename(columns={"close": "daily_close"})
    close = _feature("daily_close")
    if legacy:
        seq = deserialize_expression({"kind": "operator", "value": "sequence",
                                      "children": [{"kind": "window", "value": 3}]})
        np.testing.assert_array_equal(evaluate_expression(seq, frame), [1, 2, 3, 3, 3, 3])
        expr, expected = _op("add", close, seq), [1, 4, 7, 9, 11, 13]
    else:
        expr, expected = _op("ts_slope", close, _window(3)), [np.nan, np.nan, 2., 2., 2., 2.]
    np.testing.assert_allclose(evaluate_expression(expr, frame), expected)
    prefix = evaluate_expression(expr, frame.iloc[:4])
    frame.loc[4:, "daily_close"] = [1e6, np.nan]
    np.testing.assert_allclose(evaluate_expression(expr, frame).iloc[:4], prefix)
    path = compile_factor_file(
        SearchCandidate(expr, {}, {}, 0., 1), cfg, build_feature_space(cfg), tmp_path / "trend.py",
    )
    cls = FactorLoader.load_factor_class_from_file(str(path))[0]
    sys.modules.pop(FactorLoader._module_name_for_path(path), None)
    assert cls.REQUIRED_HISTORY_WINDOW == 3
    factor = cls(None, "trend", "2024-01-02", "2024-01-09", ["A"], pit_enabled=False)
    np.testing.assert_allclose(factor.calculate_factor(raw)["A"], expected)


# ---------------------------------------------------------------------------
# NERE-3573 (M1): ts_skew / ts_kurt independent centered per-window moments
# (I1 prefix invariance, I4 NaN gap re-entry & index edge cases, I5 parity)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("op_name", ["ts_skew", "ts_kurt"])
def test_nere3573_rolling_higher_moments_prefix_invariance_and_compiled_parity(op_name: str) -> None:
    """NERE-3573 C1/C2 (I1/I5): future-row perturbations do not leak into history; compiled source matches runtime."""
    from factor_mining.symbolic import _runtime_ops as ops

    original = pd.Series(10.0 + np.random.default_rng(42).normal(0.0, 0.001, 40))
    changed = original.copy()
    changed.iloc[20:] += 990.0
    codes = pd.Series("A", index=original.index)

    source = runtime_source_for_operators({"ts_skew", "ts_kurt"})
    assert "_window_standardized_moments" in source
    assert "_rolling_full_window_transform" in source
    generated: dict = {"np": np, "pd": pd}
    exec(source, generated)

    op = getattr(ops, op_name)
    compiled_op = generated[op_name]
    prefix = op(original.iloc[:20], 7, codes.iloc[:20])
    orig_full = op(original, 7, codes)
    changed_full = op(changed, 7, codes)

    # C1 (I1): truncated prefix, full original prefix, and future-perturbed prefix match strictly.
    np.testing.assert_allclose(prefix, orig_full.iloc[:20], atol=1e-12, rtol=1e-12, equal_nan=True)
    np.testing.assert_allclose(prefix, changed_full.iloc[:20], atol=1e-12, rtol=1e-12, equal_nan=True)
    assert orig_full.iloc[6:20].notna().all()

    # C2 (I5): compiled sandbox runtime matches _runtime_ops across full original & changed series.
    np.testing.assert_allclose(orig_full, compiled_op(original, 7, codes), atol=1e-9, rtol=1e-7, equal_nan=True)
    np.testing.assert_allclose(changed_full, compiled_op(changed, 7, codes), atol=1e-9, rtol=1e-7, equal_nan=True)


@pytest.mark.parametrize("window", [3, 4, 7])
def test_nere3573_rolling_higher_moments_match_scipy_oracle_and_large_offset(window: int) -> None:
    """NERE-3573 C3: ts_skew/ts_kurt match unbiased Fisher definitions across skewed, heavy-tailed & 1e6-offset panels."""
    from scipy import stats
    from factor_mining.symbolic import _runtime_ops as ops

    rng = np.random.default_rng(3573 + window)
    n = 16
    pos_skew = rng.exponential(scale=1.5, size=n)
    neg_skew = -rng.exponential(scale=1.5, size=n)
    heavy_tail = rng.standard_t(df=2.5, size=n)
    large_offset = 1e6 + 0.01 * rng.normal(0.0, 1.0, size=n)

    values = pd.Series(np.concatenate([pos_skew, neg_skew, heavy_tail, large_offset]), dtype=float)
    codes = pd.Series(np.repeat(["POS", "NEG", "HEAVY", "OFFSET"], n))

    actual_skew = ops.ts_skew(values, window, codes)
    actual_kurt = ops.ts_kurt(values, window, codes)

    expected_skew = np.full(len(values), np.nan, dtype=float)
    expected_kurt = np.full(len(values), np.nan, dtype=float)
    for g_idx, arr in enumerate((pos_skew, neg_skew, heavy_tail, large_offset)):
        base = g_idx * n
        for i in range(window - 1, n):
            win = arr[i - window + 1 : i + 1]
            shifted = win - win[0]
            expected_skew[base + i] = float(stats.skew(shifted, bias=False))
            if window >= 4:
                expected_kurt[base + i] = float(stats.kurtosis(shifted, fisher=True, bias=False))

    np.testing.assert_allclose(actual_skew.to_numpy(), expected_skew, atol=1e-10, rtol=1e-10, equal_nan=True)
    np.testing.assert_allclose(actual_kurt.to_numpy(), expected_kurt, atol=1e-10, rtol=1e-10, equal_nan=True)
    if window < 4:
        assert actual_kurt.isna().all()


@pytest.mark.parametrize(
    ("op_name", "series_values", "window"),
    [
        ("ts_skew", [5.0] * 10, 4),
        ("ts_kurt", [5.0] * 10, 4),
        ("ts_skew", [0.0] * 10, 4),
        ("ts_kurt", [0.0] * 10, 4),
        ("ts_skew", [100.0, 100.0 + 1e-13, 100.0, 100.0 - 1e-13, 100.0 + 1e-13, 100.0], 4),
        ("ts_kurt", [100.0, 100.0 + 1e-13, 100.0, 100.0 - 1e-13, 100.0 + 1e-13, 100.0], 4),
        ("ts_skew", [0.1 + 0.2, 0.3, 0.3, 0.3, 0.3, 0.3], 4),
        ("ts_kurt", [0.1 + 0.2, 0.3, 0.3, 0.3, 0.3, 0.3], 4),
        ("ts_skew", [1.0, 2.0, 4.0, 8.0, 16.0], 2),
        ("ts_kurt", [1.0, 2.0, 4.0, 8.0, 16.0], 3),
    ],
    ids=[
        "skew_const", "kurt_const", "skew_zero", "kurt_zero",
        "skew_near_const", "kurt_near_const", "skew_fp_noise", "kurt_fp_noise",
        "skew_w2", "kurt_w3",
    ],
)
def test_nere3573_rolling_higher_moments_degenerate_and_small_windows(
    op_name: str, series_values: list[float], window: int
) -> None:
    """NERE-3573 C4: exact constant, near-constant fp-noise, and sub-minimum windows return all NaN."""
    from factor_mining.symbolic import _runtime_ops as ops

    s = pd.Series(series_values, dtype=float)
    codes = pd.Series("A", index=s.index)
    out = getattr(ops, op_name)(s, window, codes)
    assert out.isna().all()
    assert not np.isinf(out.to_numpy()).any()

    # Scalar input returns all-NaN Series aligned to codes.index; +/-inf windows return NaN and recover.
    scalar_out = getattr(ops, op_name)(7.0, max(window, 4), codes)
    assert scalar_out.index.equals(codes.index) and scalar_out.isna().all()


def test_nere3573_rolling_higher_moments_nan_reentry_and_index_edge_cases() -> None:
    """NERE-3573 C5 (I4): NaN gaps require full mature window on re-entry; interleaved/reordered/non-unique indices stay isolated."""
    from factor_mining.symbolic import _runtime_ops as ops

    # 1. I4 NaN gap re-entry + multi-code isolation + inf window recovery
    rng = np.random.default_rng(77)
    a_vals = rng.exponential(1.0, size=14)
    a_vals[5:7] = np.nan
    b_vals = rng.exponential(1.0, size=14)
    b_vals[3] = np.inf
    s = pd.Series(np.concatenate([a_vals, b_vals]), dtype=float)
    codes = pd.Series(["A"] * 14 + ["B"] * 14)

    for op_name, w in (("ts_skew", 4), ("ts_kurt", 4)):
        op = getattr(ops, op_name)
        res = op(s, w, codes)
        res_a = res.iloc[:14]
        res_b = res.iloc[14:]
        # A: warmup 0..2 NaN; 3..4 valid; gap at 5,6 poisons windows ending at 5,6,7,8,9 -> NaN; resumes at index 10.
        assert res_a.iloc[:3].isna().all()
        assert res_a.iloc[3:5].notna().all()
        assert res_a.iloc[5:10].isna().all()
        assert res_a.iloc[10:].notna().all()
        # Changing pre-gap values in A cannot affect re-entry outputs at 10..13 or group B.
        s_mod = s.copy()
        s_mod.iloc[:5] += 1e5
        res_mod = op(s_mod, w, codes)
        np.testing.assert_allclose(res_mod.iloc[10:14], res_a.iloc[10:], atol=1e-12, rtol=1e-12, equal_nan=True)
        np.testing.assert_allclose(res_mod.iloc[14:], res_b, atol=1e-12, rtol=1e-12, equal_nan=True)
        # B: inf at index 3 poisons windows ending at 3,4,5,6 -> NaN; recovers at index 7.
        assert res_b.iloc[3:7].isna().all()
        assert res_b.iloc[7:].notna().all()

    # 2. Interleaved groups + reordered codes index + non-unique index labels
    a_clean = np.array([1.0, 2.0, 4.0, 9.0, 15.0, 25.0])
    b_clean = np.array([10.0, 9.0, 6.0, 5.0, 1.0, 0.5])
    interleaved = np.empty(12, dtype=float)
    interleaved[0::2] = a_clean
    interleaved[1::2] = b_clean
    base_codes = ["A", "B"] * 6

    ref_skew = ops.ts_skew(pd.Series(interleaved), 4, pd.Series(base_codes))
    ref_kurt = ops.ts_kurt(pd.Series(interleaved), 4, pd.Series(base_codes))

    # Reordered codes Series index (label-aligned to data Series)
    custom_idx = [100 + i * 10 for i in range(12)]
    s_custom = pd.Series(interleaved, index=custom_idx)
    c_reordered = pd.Series(base_codes[::-1], index=custom_idx[::-1])
    np.testing.assert_allclose(ops.ts_skew(s_custom, 4, c_reordered), ref_skew, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(ops.ts_kurt(s_custom, 4, c_reordered), ref_kurt, atol=1e-12, equal_nan=True)

    # Non-unique index labels (previously raised ValueError in _rolling_full_window_transform via out.loc[group.index])
    dup_idx = [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5]
    s_dup = pd.Series(interleaved, index=dup_idx)
    c_dup = pd.Series(base_codes, index=dup_idx)
    dup_skew = ops.ts_skew(s_dup, 4, c_dup)
    dup_kurt = ops.ts_kurt(s_dup, 4, c_dup)
    assert list(dup_skew.index) == dup_idx and list(dup_kurt.index) == dup_idx
    np.testing.assert_allclose(dup_skew.to_numpy(), ref_skew.to_numpy(), atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(dup_kurt.to_numpy(), ref_kurt.to_numpy(), atol=1e-12, equal_nan=True)


# ---------------------------------------------------------------------------
# NERE-3721 (P1-9a): Grouping code index validation, legal reordered alignment,
# sparse where preservation vs disjoint rejection, and ema/sma NaN regression
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("op_name", "call_args"),
    [
        ("ema", (2,)),
        ("sma", (2, 1)),
        ("ts_mean", (2,)),
        ("ts_min", (2,)),
        ("ts_skew", (3,)),
        ("delay", (1,)),
        ("ts_iqr", (2,)),
        ("count", (2,)),
    ],
)
def test_nere3721_grouping_code_index_validation_and_reordered_alignment(
    op_name: str,
    call_args: tuple[int, ...],
) -> None:
    """NERE-3721 P1-9a (I4/I5): misaligned codes raise ValueError; reordered same-label codes align identically."""
    from factor_mining.symbolic import _runtime_ops as ops

    if op_name == "count":
        a = pd.Series([True, False, True, True, False, True], index=[10, 11, 12, 13, 14, 15])
    else:
        a = pd.Series([1.0, 20.0, 2.0, 40.0, 4.0, 80.0], index=[10, 11, 12, 13, 14, 15])
    codes_ordered = pd.Series(["A", "B", "A", "B", "A", "B"], index=[10, 11, 12, 13, 14, 15])
    codes_reordered = codes_ordered.iloc[::-1]
    codes_disjoint = pd.Series(["A", "B", "A", "B", "A", "B"], index=[0, 1, 2, 3, 4, 5])
    codes_partial = pd.Series(["A", "B", "A", "B", "A", "B"], index=[10, 11, 12, 13, 99, 100])

    op = getattr(ops, op_name)
    expected = op(a, *call_args, codes_ordered)
    reordered = op(a, *call_args, codes_reordered)
    pd.testing.assert_series_equal(reordered, expected, atol=1e-12, rtol=0.0)

    for bad_codes in (codes_disjoint, codes_partial):
        with pytest.raises(ValueError, match="Misaligned Series indices between input and grouping codes"):
            op(a, *call_args, bad_codes)

    # Compiled runtime closure (I5) enforces identical behavior.
    compiled_ns: dict = {"np": np, "pd": pd}
    exec(runtime_source_for_operators({op_name}), compiled_ns)
    compiled_op = compiled_ns[op_name]
    pd.testing.assert_series_equal(compiled_op(a, *call_args, codes_reordered), expected, atol=1e-12, rtol=0.0)
    with pytest.raises(ValueError, match="Misaligned Series indices between input and grouping codes"):
        compiled_op(a, *call_args, codes_disjoint)


def test_nere3721_ts_corr_keeps_missing_bar_on_group_axis_and_rejects_misaligned() -> None:
    """NERE-3721 R1 P1-2 (I4): binary rolling stats keep full codes axis placeholder so missing bars are not bridged."""
    from factor_mining.symbolic import _runtime_ops as ops

    codes = pd.Series(["A"] * 3, index=[10, 11, 12])
    a = pd.Series([1.0, 3.0], index=[10, 12])
    b = pd.Series([2.0, 6.0], index=[10, 12])
    result = ops.ts_corr(a, b, 2, codes)
    assert result.index.equals(codes.index)
    assert result.isna().all()

    # Misaligned right or left Series raises ValueError explicitly.
    with pytest.raises(ValueError, match="Misaligned Series indices between input and grouping codes"):
        ops.ts_corr(a, pd.Series([2.0, 6.0], index=[0, 1]), 2, codes)
    with pytest.raises(ValueError, match="Misaligned Series indices between input and grouping codes"):
        ops.ts_corr(pd.Series([1.0, 3.0], index=[0, 1]), b, 2, codes)

    # NERE-3721 R2 P1: ema/sma keep sparse input axis rather than inserting missing group bars.
    pd.testing.assert_series_equal(ops.ema(a, 2, codes), pd.Series([np.nan, 7.0 / 3.0], index=a.index))
    pd.testing.assert_series_equal(ops.sma(a, 2, 1, codes), pd.Series([np.nan, 2.0], index=a.index))

    # NERE-3721 R3 P1: count keeps full group axis placeholder (missing bar treated as False) and rejects duplicate/misaligned condition axes.
    pd.testing.assert_series_equal(
        ops.count(a > 0, 2, codes),
        pd.Series([np.nan, 1.0, 1.0], index=codes.index),
    )
    dup_cond = pd.Series([True, False], index=[10, 10])
    with pytest.raises(ValueError, match="Misaligned Series indices between input and grouping codes"):
        ops.count(dup_cond, 2, codes)


def test_nere3721_where_sparse_overlap_preserved_and_disjoint_rejected() -> None:
    """NERE-3721 P1-9a (I4): where keeps partial-overlap alignment and rejects disjoint non-empty Series axes."""
    from factor_mining.symbolic import _runtime_ops as ops

    cond = pd.Series([True, True], index=[10, 11])
    sparse_true = pd.Series([3.0], index=[10])
    got = ops.where(cond, sparse_true, 0.0)
    expected = pd.Series([3.0, np.nan], index=[10, 11])
    pd.testing.assert_series_equal(got, expected, atol=1e-12, rtol=0.0)

    # Reordered full overlap aligns by label.
    reordered_true = pd.Series([4.0, 3.0], index=[11, 10])
    pd.testing.assert_series_equal(
        ops.where(cond, reordered_true, 0.0),
        pd.Series([3.0, 4.0], index=[10, 11]),
        atol=1e-12,
        rtol=0.0,
    )

    # Completely disjoint non-empty Series branches raise ValueError when condition is a Series.
    disjoint = pd.Series([3.0, 4.0], index=[0, 1])
    with pytest.raises(ValueError, match="Misaligned Series indices in where"):
        ops.where(cond, disjoint, 0.0)
    with pytest.raises(ValueError, match="Misaligned Series indices in where"):
        ops.where(pd.Series([False, False], index=[10, 11]), 0.0, disjoint)

    # NERE-3721 R1 P1-3: scalar condition keeps selected Series without raising on disjoint unselected branch.
    selected = pd.Series([1.0, 3.0], index=[10, 12])
    other = pd.Series([1.0], index=[80])
    pd.testing.assert_series_equal(ops.where(True, selected, other), selected)


@pytest.mark.parametrize("gap_val", [np.nan, np.inf, -np.inf], ids=["nan", "pos_inf", "neg_inf"])
def test_nere3721_ema_sma_existing_nan_semantics_regression(gap_val: float) -> None:
    """NERE-3880 D9=A (I1/I4/I5/I7): ema and sma share nonfinite reset and re-warmup semantics."""
    from factor_mining.symbolic import _runtime_ops as ops
    from factor_mining.symbolic.operator_runtime import runtime_source_for_operators

    a = pd.Series([1.0, 2.0, gap_val, 4.0, 5.0], index=[10, 11, 12, 13, 14])
    codes = pd.Series(["A"] * 5, index=[10, 11, 12, 13, 14])
    codes_reordered = pd.Series(["A"] * 5, index=[14, 13, 12, 11, 10])

    ema_out = ops.ema(a, 2, codes)
    sma_out = ops.sma(a, 2, 1, codes)

    np.testing.assert_allclose(
        ema_out.to_numpy(dtype=float),
        [np.nan, 5.0 / 3.0, np.nan, np.nan, 14.0 / 3.0],
        atol=1e-12,
        rtol=0.0,
        equal_nan=True,
    )
    np.testing.assert_allclose(
        sma_out.to_numpy(dtype=float),
        [np.nan, 1.5, np.nan, np.nan, 4.5],
        atol=1e-12,
        rtol=0.0,
        equal_nan=True,
    )
    pd.testing.assert_series_equal(ops.ema(a, 2, codes_reordered), ema_out, atol=1e-12, rtol=0.0)
    pd.testing.assert_series_equal(ops.sma(a, 2, 1, codes_reordered), sma_out, atol=1e-12, rtol=0.0)

    # I1 prefix invariance: truncation and extreme future perturbation must not alter prefix.
    a_pert = a.copy()
    a_pert.iloc[3:] = [1e6, -1e6]
    pd.testing.assert_series_equal(ops.sma(a.iloc[:3], 2, 1, codes.iloc[:3]), sma_out.iloc[:3], atol=1e-12, rtol=0.0)
    pd.testing.assert_series_equal(ops.sma(a_pert, 2, 1, codes).iloc[:3], sma_out.iloc[:3], atol=1e-12, rtol=0.0)

    # I7 positive scaling linearity.
    pd.testing.assert_series_equal(ops.sma(a * 3.7, 2, 1, codes), sma_out * 3.7, atol=1e-12, rtol=0.0)

    # I5 compiled dependency closure parity.
    compiled_ns: dict = {"np": np, "pd": pd}
    exec(runtime_source_for_operators({"ema", "sma"}), compiled_ns)
    pd.testing.assert_series_equal(compiled_ns["ema"](a, 2, codes), ema_out, atol=1e-12, rtol=0.0)
    pd.testing.assert_series_equal(compiled_ns["sma"](a, 2, 1, codes), sma_out, atol=1e-12, rtol=0.0)


def test_nere3880_index_alignment_neutralize_winsorize_and_logical_ops() -> None:
    """NERE-3880 #25-A (I1/I4/I5): non-RangeIndex ndarray alignment and Series label alignment."""
    from factor_mining.symbolic import _runtime_ops as ops
    from factor_mining.symbolic.operator_runtime import runtime_source_for_operators

    idx = [10, 11, 12, 13]
    dates = pd.Series(pd.to_datetime(["2024-01-02"] * 4), index=idx)
    target = pd.Series([1.0, 2.0, 3.0, 5.0], index=idx)
    expo_arr = np.array([0.5, 1.0, 1.5, 2.0])
    expo_series = pd.Series(expo_arr, index=idx)
    expo_reordered = pd.Series(expo_arr[::-1], index=idx[::-1])

    expected_neut = ops._neutralize_frame(target, [expo_series], dates)
    assert expected_neut.notna().all()
    pd.testing.assert_series_equal(
        ops._neutralize_frame(target, [expo_arr], dates),
        expected_neut,
        atol=1e-12,
        rtol=0.0,
    )
    pd.testing.assert_series_equal(
        ops._neutralize_frame(target, [expo_reordered], dates),
        expected_neut,
        atol=1e-12,
        rtol=0.0,
    )
    with pytest.raises(ValueError, match="Misaligned Series indices"):
        ops._neutralize_frame(target, [pd.Series(expo_arr, index=[0, 1, 2, 3])], dates)
    with pytest.raises(ValueError, match="Exposure length does not match"):
        ops._neutralize_frame(target, [np.array([0.5, 1.0])], dates)

    win_arr = np.array([1.0, 2.0, 3.0, 100.0])
    win_series = pd.Series(win_arr, index=idx)
    expected_win = ops.winsorize(win_series, 0.1, dates)
    pd.testing.assert_series_equal(
        ops.winsorize(win_arr, 0.1, dates),
        expected_win,
        atol=1e-12,
        rtol=0.0,
    )

    a_bool = pd.Series([True, False], index=[11, 10])
    b_bool = pd.Series([False, True], index=[10, 11])
    pd.testing.assert_series_equal(
        ops.logical_and(a_bool, b_bool),
        pd.Series([True, False], index=[11, 10], dtype=bool),
    )
    pd.testing.assert_series_equal(
        ops.logical_or(a_bool, b_bool),
        pd.Series([True, False], index=[11, 10], dtype=bool),
    )
    partial_b = pd.Series([True, False], index=[10, 12])
    pd.testing.assert_series_equal(
        ops.logical_and(pd.Series([True, True], index=[10, 11]), partial_b),
        pd.Series([True, False, False], index=[10, 11, 12], dtype=bool),
    )

    # I5 compiled dependency closure parity.
    compiled_ns: dict = {"np": np, "pd": pd}
    exec(runtime_source_for_operators({"neutralize_size", "winsorize", "logical_and", "logical_or"}), compiled_ns)
    pd.testing.assert_series_equal(
        compiled_ns["neutralize_size"](target, {"fd_natural_log_of_market_cap": expo_arr}, dates),
        expected_neut,
        atol=1e-12,
        rtol=0.0,
    )
    pd.testing.assert_series_equal(
        compiled_ns["winsorize"](win_arr, 0.1, dates),
        expected_win,
        atol=1e-12,
        rtol=0.0,
    )
    pd.testing.assert_series_equal(
        compiled_ns["logical_and"](a_bool, b_bool),
        pd.Series([True, False], index=[11, 10], dtype=bool),
    )


def test_nere3880_power_signed_semantics_ndarray_and_zero_negative_exp() -> None:
    """NERE-3880 #41 D11=A (I5/I7): signed power keeps sign(a)*|a|^b, handles ndarray and 0^neg -> NaN."""
    from factor_mining.symbolic import _runtime_ops as ops
    from factor_mining.symbolic.operator_runtime import runtime_source_for_operators

    assert ops.power.__doc__ and "sign(a)" in ops.power.__doc__
    assert ops.power(-2.0, 2.0) == pytest.approx(-4.0, abs=1e-12)
    assert ops.power(-4.0, 0.5) == pytest.approx(-2.0, abs=1e-12)
    assert np.isnan(ops.power(0.0, -1.0))
    assert np.isnan(ops.power(np.array(0.0), -1.0))

    arr_sq = ops.power(np.array([-2.0, 2.0]), 2.0)
    np.testing.assert_allclose(arr_sq, [-4.0, 4.0], atol=1e-12, rtol=0.0)

    arr_inv = ops.power(np.array([0.0, -2.0, 2.0]), -1.0)
    ser_inv = ops.power(pd.Series([0.0, -2.0, 2.0], index=[10, 11, 12]), -1.0)
    np.testing.assert_allclose(arr_inv, [np.nan, -0.5, 0.5], atol=1e-12, rtol=0.0, equal_nan=True)
    np.testing.assert_allclose(ser_inv.to_numpy(dtype=float), arr_inv, atol=1e-12, rtol=0.0, equal_nan=True)

    # I5 compiled closure parity.
    compiled_ns: dict = {"np": np, "pd": pd}
    exec(runtime_source_for_operators({"power"}), compiled_ns)
    assert np.isnan(compiled_ns["power"](0.0, -1.0))
    np.testing.assert_allclose(compiled_ns["power"](np.array([-2.0, 2.0]), 2.0), arr_sq, atol=1e-12, rtol=0.0)
    for base in (-1.0, 1.0):
        assert ops.power(np.array([base]), np.nan)[0] == base
        assert ops.power(base, np.nan) == base
        assert compiled_ns["power"](base, np.nan) == base
    assert np.isnan(ops.power(2.0, np.nan))
    assert np.isnan(ops.power(np.nan, 0.0))
