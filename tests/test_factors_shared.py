"""Contract tests for factors/_shared covering I1, I4, I7, and Gate 1 counterexamples."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from factors._shared import (
    aggregate_intraday_feature,
    coalesce_numeric,
    cs_rank,
    cs_zscore,
    daily_agg_for_field,
    normalise_daily_panel,
    normalise_intraday_panel,
    pivot_panel_field,
    safe_div,
    ts_zscore,
)

_CE1_OPS = {
    "cs_rank": cs_rank,
    "cs_zscore": cs_zscore,
    "cs_robust_zscore": lambda df: cs_zscore(df, robust=True, winsor_limit=0.1),
    "ts_zscore": lambda df: ts_zscore(df, window=5),
    "safe_div": lambda df: safe_div(df, df.shift(1)),
}
_CE3_INTRA_SPECS = (
    ("close", "high_low_range"),
    ("close", "close_open_gap"),
    ("close", "close_vwap_gap"),
    ("close", "realized_vol"),
    ("volume", "volume_imbalance"),
    ("volume", "volume_concentration"),
    ("money", "money_imbalance"),
)


@pytest.fixture(scope="module")
def wide_panel() -> pd.DataFrame:
    dates = pd.bdate_range("2025-01-02", periods=25)
    codes = [f"00000{i + 1}.SZ" for i in range(4)]
    rng = np.random.default_rng(42)
    base = 10.0 + np.cumsum(rng.normal(0.05, 0.3, size=(25, 4)), axis=0)
    return pd.DataFrame(np.abs(base) + 1.0, index=dates, columns=codes)


@pytest.fixture(scope="module")
def intraday_panel() -> pd.DataFrame:
    n_days, bars_per_day = 4, 8
    dates = pd.bdate_range("2025-02-03", periods=n_days)
    codes = ["000001.SZ", "000002.SZ", "000003.SZ"]
    rng = np.random.default_rng(7)
    ts_grid = [d + pd.Timedelta(hours=9, minutes=30 + b * 15) for d in dates for b in range(bars_per_day)]
    n_rows = len(ts_grid) * len(codes)
    p = np.repeat(10.0 + np.arange(len(codes)) * 3.0, len(ts_grid)).reshape(len(codes), -1).T.ravel()
    p = p + rng.normal(0.0, 0.2, size=n_rows)
    vol = np.tile(np.repeat(1000.0 + np.arange(bars_per_day) * 100.0, n_days), len(codes))
    return pd.DataFrame(
        {"date": np.repeat(ts_grid, len(codes)), "code": np.tile(codes, len(ts_grid)), "open": p * 0.99, "high": p * 1.02, "low": p * 0.98, "close": p, "volume": vol, "money": p * vol}
    )


@pytest.fixture(scope="module")
def norm_intraday(intraday_panel: pd.DataFrame) -> pd.DataFrame:
    return normalise_intraday_panel(intraday_panel)


@pytest.fixture(scope="module")
def ce1_wide_baselines(wide_panel: pd.DataFrame) -> dict[tuple[int, str], pd.DataFrame]:
    return {(c, name): fn(wide_panel.iloc[: c + 1]) for c in (10, 18) for name, fn in _CE1_OPS.items()}


@pytest.fixture(scope="module")
def ce3_baselines(wide_panel: pd.DataFrame, norm_intraday: pd.DataFrame) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray]:
    wide_ops = (cs_rank, cs_zscore, lambda df: cs_zscore(df, robust=True, winsor_limit=0.05), lambda df: ts_zscore(df, window=5), lambda df: safe_div(df, df.shift(1)))
    wide_base = [fn(wide_panel).to_numpy() for fn in wide_ops]
    intra_base = [aggregate_intraday_feature(norm_intraday, field, agg).to_numpy() for field, agg in _CE3_INTRA_SPECS]
    vol_conc = intra_base[5]
    assert ((vol_conc > 0.0) & (vol_conc < 1.0)).all()
    vwap_base = aggregate_intraday_feature(norm_intraday, "close", "vwap").to_numpy()
    return wide_base, intra_base, vwap_base


@pytest.mark.parametrize("cutoff", [10, 18])
@pytest.mark.parametrize("future_fill", [1e6, np.nan])
@pytest.mark.parametrize("op_name", tuple(_CE1_OPS.keys()))
def test_3b5_ce1_prefix_invariance(
    wide_panel: pd.DataFrame, ce1_wide_baselines: dict[tuple[int, str], pd.DataFrame], cutoff: int, future_fill: float, op_name: str
) -> None:
    """I1: future perturbations beyond T1 must never alter outputs for t <= T1."""
    perturbed = wide_panel.copy()
    perturbed.iloc[cutoff + 1 :] = future_fill
    pd.testing.assert_frame_equal(_CE1_OPS[op_name](perturbed).iloc[: cutoff + 1], ce1_wide_baselines[(cutoff, op_name)])


def test_ts_zscore_unordered_dates_prefix() -> None:
    """I1 (B1): unordered index dates sort chronologically before rolling."""
    idx = pd.to_datetime(["2025-01-03", "2025-01-01", "2025-01-02"])
    raw = pd.DataFrame({"A": [100.0, 2.0, 3.0]}, index=idx)
    mask = raw.index <= pd.Timestamp("2025-01-02")
    pd.testing.assert_frame_equal(ts_zscore(raw, 2).loc[mask], ts_zscore(raw.loc[mask], 2))


@pytest.mark.parametrize("cutoff_day", [1, 2])
@pytest.mark.parametrize("aggregator", ["vwap", "realized_vol", "close_vwap_gap", "money_imbalance"])
def test_3b5_ce1_intraday_prefix_invariance(norm_intraday: pd.DataFrame, cutoff_day: int, aggregator: str) -> None:
    """I1: intraday aggregation on days <= T1 is invariant to future-day perturbations."""
    cutoff_date = sorted(norm_intraday["trade_date"].unique())[cutoff_day]
    perturbed = norm_intraday.copy()
    perturbed.loc[perturbed["trade_date"] > cutoff_date, ["open", "high", "low", "close", "volume", "money"]] = 1e6
    col = "money" if "money" in aggregator else "close"
    expected = aggregate_intraday_feature(norm_intraday.loc[norm_intraday["trade_date"] <= cutoff_date], col, aggregator)
    actual = aggregate_intraday_feature(perturbed, col, aggregator)
    pd.testing.assert_series_equal(actual.loc[actual.index.get_level_values(0) <= cutoff_date], expected)


@pytest.mark.parametrize("robust", [False, True])
def test_3b5_ce2_temporal_continuity_and_degenerate_sections(wide_panel: pd.DataFrame, robust: bool) -> None:
    """I4: all-NaN days, suspension gaps + re-entry, and constant sections yield zero inf/fill bleed."""
    panel = wide_panel.copy()
    panel.iloc[[3, 12], :] = np.nan
    panel.iloc[5:10, 1] = np.nan
    panel.iloc[14, :] = 7.5
    panel.iloc[15:23, 2] = 12.0

    cs_out = cs_zscore(panel, robust=robust)
    assert np.all(np.isfinite(cs_out.to_numpy()) | np.isnan(cs_out.to_numpy()))
    assert cs_out.iloc[3].isna().all() and cs_out.iloc[12].isna().all() and cs_out.iloc[5:10, 1].isna().all() and cs_out.iloc[14].isna().all()

    if not robust:
        rk = cs_rank(panel)
        ts_out = ts_zscore(panel, window=5)
        for out in (rk, ts_out):
            assert np.all(np.isfinite(out.to_numpy()) | np.isnan(out.to_numpy()))
            assert out.iloc[3].isna().all() and out.iloc[12].isna().all() and out.iloc[5:10, 1].isna().all()
        assert ts_out.iloc[10:17, 1].isna().all()
        win_full = panel.iloc[13:18, 1]
        np.testing.assert_allclose(ts_out.iloc[17, 1], (panel.iloc[17, 1] - win_full.mean()) / win_full.std(ddof=1), rtol=1e-12, atol=1e-12)
        ts_partial = ts_zscore(panel, window=5, min_periods=3)
        assert ts_partial.iloc[10:12, 1].isna().all()
        win_post = panel.iloc[13:16, 1]
        np.testing.assert_allclose(ts_partial.iloc[15, 1], (panel.iloc[15, 1] - win_post.mean()) / win_post.std(ddof=1), rtol=1e-12, atol=1e-12)
        assert ts_out.iloc[19:23, 2].isna().all()


def test_ts_zscore_short_suspension_no_bridge() -> None:
    """I4 (B2): short NaN gap resets rolling window when min_periods < window."""
    raw = pd.DataFrame({"A": [100.0, np.nan, 3.0, 4.0, 5.0], "B": [1.0, 2.0, 3.0, 4.0, 5.0]})
    out = ts_zscore(raw, 4, min_periods=2)["A"]
    changed = raw.copy()
    changed.loc[0, "A"] = 1000.0
    assert pd.isna(out.iloc[2])
    np.testing.assert_allclose(out.iloc[3], 1.0 / np.sqrt(2.0), atol=1e-12)
    pd.testing.assert_series_equal(out.iloc[2:], ts_zscore(changed, 4, min_periods=2)["A"].iloc[2:])


def test_3b5_ce2_intraday_degenerate_bars(intraday_panel: pd.DataFrame) -> None:
    """I4: zero-volume and all-NaN intraday groups never raise or emit inf."""
    df = intraday_panel.iloc[: 2 * 4 * 3].copy()
    first_day = df["date"].dt.normalize().min()
    df.loc[(df["date"].dt.normalize() == first_day) & (df["code"] == "000001.SZ"), ["volume", "money"]] = 0.0
    df.loc[(df["date"].dt.normalize() == first_day) & (df["code"] == "000002.SZ"), ["open", "high", "low", "close"]] = np.nan
    for agg in ("vwap", "realized_vol", "high_low_range", "close_open_gap", "close_vwap_gap", "volume_imbalance"):
        res = aggregate_intraday_feature(df, "volume" if agg == "volume_imbalance" else "close", agg)
        assert np.all(np.isfinite(res.to_numpy()) | np.isnan(res.to_numpy()))


@pytest.mark.parametrize("field", ["volume", "money"])
def test_intraday_sum_preserves_missing(field: str) -> None:
    """I4 (B3): all-NaN intraday group sum preserves NaN instead of fabricating 0.0."""
    raw = pd.DataFrame(
        {"date": pd.to_datetime(["2025-01-02 09:30", "2025-01-02 09:31", "2025-01-03 09:30"]), "code": ["A"] * 3, field: [np.nan, np.nan, 3.0]}
    )
    out = aggregate_intraday_feature(raw, field, "sum")
    assert pd.isna(out.iloc[0]) and out.iloc[1] == 3.0


@pytest.mark.parametrize("scale_k", [0.01, 3.7, 100.0])
def test_3b5_ce3_adjustment_scale_invariance(
    wide_panel: pd.DataFrame, norm_intraday: pd.DataFrame, ce3_baselines: tuple[list[np.ndarray], list[np.ndarray], np.ndarray], scale_k: float
) -> None:
    """I7: dimensionless ops are strictly invariant under P' = k*P, V' = V/k."""
    wide_base, intra_base, vwap_base = ce3_baselines
    scaled = wide_panel * scale_k
    wide_ops = (cs_rank, cs_zscore, lambda df: cs_zscore(df, robust=True, winsor_limit=0.05), lambda df: ts_zscore(df, window=5), lambda df: safe_div(df, df.shift(1)))
    for fn, base_arr in zip(wide_ops, wide_base):
        np.testing.assert_allclose(fn(scaled).to_numpy(), base_arr, rtol=1e-12, atol=1e-12, equal_nan=True)

    scaled_intra = norm_intraday.copy()
    for col in ("open", "high", "low", "close"):
        scaled_intra[col] = scaled_intra[col] * scale_k
    scaled_intra["volume"] = scaled_intra["volume"] / scale_k
    for (field, agg), base_arr in zip(_CE3_INTRA_SPECS, intra_base):
        np.testing.assert_allclose(aggregate_intraday_feature(scaled_intra, field, agg).to_numpy(), base_arr, rtol=1e-12, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(aggregate_intraday_feature(scaled_intra, "close", "vwap").to_numpy(), vwap_base * scale_k, rtol=1e-12, atol=1e-12, equal_nan=True)


@pytest.mark.parametrize("k", [0.01, 3.7, 100.0])
def test_ts_zscore_constant_window_scale_invariance(k: float) -> None:
    """I7/I4 (B4 cont.): exact constant rolling windows stay NaN without residual std leakage."""
    raw = pd.DataFrame({"A": [1e-7, 1.0009999999999999e-7, 1.002e-7, 1.002e-7, 1.002e-7, 1.002e-7]})
    base = ts_zscore(raw, 3)
    scaled = ts_zscore(raw * k, 3)
    assert base.iloc[2:4].notna().all().all()
    assert base.iloc[4:].isna().all().all()
    assert scaled.iloc[4:].isna().all().all()
    np.testing.assert_allclose(scaled, base, rtol=1e-12, atol=1e-12, equal_nan=True)


@pytest.mark.parametrize(
    ("seq", "tol"),
    [
        pytest.param([1e8, 1.0, 2.0, 3.0, 4.0], 1e-12, id="cb1-ce1-extreme-1e8"),
        pytest.param([1e6, 10.0, 10.001, 10.002, 10.003], 1e-10, id="cb1-ce2-small-spread-1e6"),
    ],
)
@pytest.mark.parametrize("k", [0.01, 1.0, 3.7, 100.0])
def test_ts_zscore_post_outlier_scale_invariance(seq: list[float], tol: float, k: float) -> None:
    """I7 (CB1-CE1/2): exited outliers must not pollute current-window stats or break scale invariance."""
    base = ts_zscore(pd.DataFrame({"A": seq}), 3, min_periods=3)
    scaled = ts_zscore(pd.DataFrame({"A": np.asarray(seq, dtype=np.float64) * k}), 3, min_periods=3)
    assert scaled["A"].iloc[2:].notna().all()
    assert scaled["A"].isna().equals(base["A"].isna())
    np.testing.assert_allclose(scaled["A"].iloc[-1], 1.0, rtol=tol, atol=tol)
    pd.testing.assert_frame_equal(scaled, base, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("gap_val", [np.nan, pd.NA])
@pytest.mark.parametrize("min_periods", [2, 3])
def test_ts_zscore_outlier_gap_reentry_and_prefix(gap_val: object, min_periods: int) -> None:
    """I1/I4 (CB1-CE3): NaN/pd.NA gap resets segment without outlier bleed and keeps prefix invariance."""
    panel = pd.DataFrame({"A": [1e8, gap_val, 2.0, 3.0, 4.0, 1e9, -1e9]})
    truncated = ts_zscore(panel.iloc[:5], 3, min_periods=min_periods)
    full = ts_zscore(panel, 3, min_periods=min_periods)
    pd.testing.assert_frame_equal(full.iloc[:5], truncated)

    assert truncated["A"].iloc[:3].isna().all()
    if min_periods == 2:
        np.testing.assert_allclose(truncated["A"].iloc[3], 1.0 / np.sqrt(2.0), rtol=1e-12, atol=1e-12)
    else:
        assert pd.isna(truncated["A"].iloc[3])
    np.testing.assert_allclose(truncated["A"].iloc[4], 1.0, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("k", [1e-200, 1e200])
def test_ts_zscore_extreme_float_scale_and_short_panel(k: float) -> None:
    """I7: overflow/underflow-safe per-window scaling and n_rows < window partial-window parity."""
    short = pd.DataFrame({"A": np.array([1.0, 2.0, 3.0, 4.0]) * k})
    out = ts_zscore(short, window=6, min_periods=2)
    assert pd.isna(out["A"].iloc[0])
    np.testing.assert_allclose(out["A"].iloc[1:], [1.0 / np.sqrt(2.0), 1.0, 1.5 * np.sqrt(0.6)], rtol=1e-12, atol=1e-12)


def test_ts_zscore_finite_large_window_scale() -> None:
    """I7 (B2): finite pre-sum-overflow inputs keep exact z-scores without false NaN."""
    raw = pd.DataFrame({"A": [1.0, 2.0, 3.0]})
    scaled = raw * np.ldexp(1.0, 1022)
    assert np.isfinite(scaled.to_numpy()).all()
    base, actual = ts_zscore(raw, 3), ts_zscore(scaled, 3)
    assert actual.iloc[:2].isna().all().all()
    np.testing.assert_allclose(actual.iloc[-1, 0], 1.0, rtol=1e-12, atol=1e-12)
    pd.testing.assert_frame_equal(actual, base, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    ("offsets", "step", "exp", "expected"),
    [
        ([0, 1], 2.0**-39, -498, 1.0 / np.sqrt(2.0)),
        ([0, 1, 4, 7], 2.0**-27, 500, 4.0 / np.sqrt(10.0)),
    ],
)
def test_ts_zscore_exact_binary_scale(offsets: list[int], step: float, exp: int, expected: float) -> None:
    """I7 (B3): exact power-of-2 scaling preserves every mantissa bit across extreme exponents."""
    raw = pd.DataFrame({"A": 1.0 + np.asarray(offsets) * step})
    k = np.ldexp(1.0, exp)
    scaled = raw * k
    np.testing.assert_array_equal(scaled.to_numpy() / k, raw.to_numpy())
    base = ts_zscore(raw, len(raw))
    actual = ts_zscore(scaled, len(raw))
    np.testing.assert_allclose(actual.iloc[-1, 0], expected, rtol=1e-12, atol=1e-12)
    pd.testing.assert_frame_equal(actual, base, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("op", [cs_zscore, lambda x: cs_zscore(x, robust=True), lambda x: safe_div(x, x), lambda x: ts_zscore(x, 2)])
def test_dimensionless_small_scale(op) -> None:
    """I7 (B4): scale-free zero/degeneracy checks preserve small-scale signals."""
    raw = pd.DataFrame([[1e-11, 2e-11, 3e-11], [2e-11, 4e-11, 6e-11]])
    base = op(raw)
    assert base.notna().any().any()
    np.testing.assert_allclose(op(raw * 0.01), base, rtol=1e-12, atol=1e-12, equal_nan=True)


def test_intraday_small_scale_invariance() -> None:
    """I7 (B4): intraday relative price/volume aggregations remain invariant at small scales."""
    raw = pd.DataFrame({"date": ["2025-01-02 9:30", "2025-01-02 10:30"], "code": ["A", "A"], "open": [1e-11, 2e-11], "high": [1.5e-11, 2.5e-11], "low": [0.9e-11, 1.8e-11], "close": [1.1e-11, 2.2e-11], "volume": [1e-11, 3e-11]})
    scaled = raw.copy()
    for col in ("open", "high", "low", "close"):
        scaled[col] = scaled[col] * 0.01
    scaled["volume"] = scaled["volume"] / 0.01
    for field, agg in (("close", "close_open_gap"), ("close", "high_low_range"), ("close", "close_vwap_gap"), ("volume", "volume_imbalance")):
        base = aggregate_intraday_feature(raw, field, agg)
        assert base.notna().all()
        np.testing.assert_allclose(aggregate_intraday_feature(scaled, field, agg).to_numpy(), base.to_numpy(), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("agg, expected", [("last", 22.0), ("close_open_gap", 1.2)])
def test_intraday_raw_timestamp_order(agg: str, expected: float) -> None:
    """B5: raw unpadded timestamps sort chronologically and match normalised intraday panel."""
    raw = pd.DataFrame({"date": ["2025-01-02 9:30", "2025-01-02 10:30"], "code": ["A", "A"], "open": [10.0, 20.0], "close": [11.0, 22.0]})
    out = aggregate_intraday_feature(raw, "close", agg)
    np.testing.assert_allclose(out.iloc[0], expected)
    pd.testing.assert_series_equal(out, aggregate_intraday_feature(normalise_intraday_panel(raw), "close", agg))


def test_panel_normalization_and_import_boundaries() -> None:
    """Verify alias coalescing, deterministic deduplication, validation errors, and AST import boundaries."""
    raw = pd.DataFrame({"date": ["2025-01-03 15:00:00", "2025-01-02", "2025-01-02", "bad-date"], "stock_code": [" 000002.SZ ", "000001.SZ", "000001.SZ", "000003.SZ"], "open_price": [10.0, 0.0, 20.0, 5.0], "amt": [100.0, -5.0, 200.0, 50.0]})
    panel = normalise_daily_panel(pd.concat([raw, raw]))
    assert list(panel.columns) == ["date", "code", "open", "money"] and len(panel) == 2 and panel.loc[0, "open"] == 20.0
    wide = pivot_panel_field(panel, "open")
    assert list(wide.columns) == ["000001.SZ", "000002.SZ"] and daily_agg_for_field("open") == "first"
    assert coalesce_numeric(pd.DataFrame({"a": [np.inf, 1.0], "b": [2.0, 3.0]}), ("a", "b")).tolist() == [2.0, 1.0]
    assert cs_zscore(pd.DataFrame([[0.1, 0.1, 0.1]])).isna().all().all()

    forbidden = {"backtest_and_analysis", "factor_synthesis", "targets", "tools", "scripts"}
    for py_file in (Path(__file__).resolve().parents[1] / "factors" / "_shared").glob("*.py"):
        for node in ast.walk(ast.parse(py_file.read_text(encoding="utf-8"))):
            roots = {a.name.split(".")[0] for a in node.names} if isinstance(node, ast.Import) else ({node.module.split(".")[0]} if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module else set())
            assert not (roots & forbidden), f"{py_file.name} imports forbidden module {roots & forbidden}"

    with pytest.raises(ValueError):
        cs_zscore(wide, winsor_limit=0.5)
    with pytest.raises(ValueError):
        ts_zscore(wide, window=0)
    with pytest.raises(ValueError):
        aggregate_intraday_feature(raw.rename(columns={"stock_code": "code"}), "open", "unknown_agg")


@pytest.mark.parametrize("field,expected", [("volume", 0.5), ("money", 5 / 7)])
def test_intraday_imbalance_needs_both_halves_and_is_scale_invariant(field, expected):
    bars = pd.DataFrame({
        "date": pd.to_datetime(["2025-02-03 09:30", "2025-02-04 09:30", "2025-02-04 14:30"]),
        "code": "A", "close": [10., 10., 20.], "volume": [5., 1., 3.],
    })
    for scale in (1., 0.01, 3.7, 100.):
        scaled = bars.assign(close=bars.close * scale, volume=bars.volume / scale)
        scaled["money"] = scaled.close * scaled.volume
        result = aggregate_intraday_feature(scaled, field, f"{field}_imbalance")
        np.testing.assert_allclose(result, [np.nan, expected], atol=1e-12, rtol=0)
