"""Prepared chunk spec, panel lookup, dynamic PIT, leak families, and I7 scale invariance gate tests."""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import pytest

from slots import build_slot_from_config
from slots.cn_futures import build_cn_futures_slot
from slots.global_futures import build_global_futures_slot
from test_slot_futures import _populate
from test_slot_pit_replay_fast_path import _build_minute_declarative_slot
from tools.agent_harness import cli as harness_cli
from backtest_and_analysis.evaluation.causal_gate import (
    CAUSAL_GATE_SCHEMA_VERSION,
    batch_verify_factor_causality,
    validate_causal_gate_evidence,
    verify_factor_causality,
)
from tools.agent_harness.run_result import execution_result, read_execution_result, validate_execution_result_payload
from utils.bars.futures_roll import build_roll_schedule
from utils.factor_base import FactorBase
from utils.factor_core.slot_execution_mode import (
    IncrementalRollingSpec,
    fast_path_request_status,
    resolve_slot_execution_mode,
    slot_has_historical_revision,
)
from utils.slots import ExecutionProfile, ProviderConfig, load_slot_config
from utils.time_axis import BarSchedule
from utils.session_calendar import SessionCalendar

import duckdb


from _causal_fast_path_gate_helpers import (
    EXAMPLE,
    REPO_ROOT,
    _BfillLookaheadFactor,
    _PIV,
    _US_5M_SESS_SPEC,
    _build_dense_declarative_slot,
    _factor_src,
    _gate_call,
    _make_dyn_5m_gate_slot,
    _reload_clean,
    _run_cli_inprocess,
    _setup_managed_gate,
    _track_cold_gates,
    _vc,
    _write_and_load_factor,
    _write_factor_module,
)


@pytest.fixture(scope="module", autouse=True)
def _isolate_pit_chunk_root(tmp_path_factory: pytest.TempPathFactory):
    """Keep PIT chunk temporary staging out of the shared repository root."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("ALPHAKILN_ROOT", str(tmp_path_factory.mktemp("causal_pit_root")))
        yield


@pytest.mark.parametrize("causal_flag", [None, True], ids=["undeclared_none", "declared_true"])
def test_compiled_mined_factor_declarative_chunk_spec_passes_causal_gate_i1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, causal_flag: bool | None,
) -> None:
    """Spec-First M1 (, I1): compiled MinedFactor uses declarative chunk spec and passes causal gate."""
    import importlib.util, run_analysis_main
    from calendar_test_support import seed_calendar
    from factor_mining.symbolic.compiler import compile_factor_file
    from factor_mining.symbolic.expression import ExpressionNode, expression_complexity
    from factor_mining.symbolic.feature_space import build_feature_space
    from factor_mining.symbolic.search_base import SearchCandidate
    from market_db_samples import declare_market_db

    monkeypatch.delenv("QUANT_DATA_BINDINGS", raising=False)
    dates, stocks = pd.bdate_range("2026-01-05", periods=8), ["000001.XSHE", "000002.XSHE", "000003.XSHE"]
    db_path = tmp_path / "mined_gate.duckdb"
    rows = [
        (d.strftime("%Y-%m-%d"), s, 10.0 + i * (1.0 + 0.3 * j), 10.2 + i, 9.8 + i, 10.0 + i * (1.0 + 0.3 * j), 1000.0, 10000.0, 1.0)
        for i, d in enumerate(dates) for j, s in enumerate(stocks)
    ]
    with duckdb.connect(str(db_path)) as conn:
        declare_market_db(conn, "cn_equity")
        seed_calendar(conn, "2026-01-01", "2026-01-31")
        conn.register("_mpx", pd.DataFrame(rows, columns=["date", "stock_code", "open", "high", "low", "close", "volume", "money", "factor"]))
        conn.execute("CREATE TABLE price_data_daily AS SELECT CAST(date AS DATE) AS date, stock_code, open, high, low, close, volume, money, factor FROM _mpx")

    expr = ExpressionNode(kind="operator", value="cs_rank", children=(ExpressionNode(kind="operator", value="delta", children=(ExpressionNode(kind="feature", value="daily_close"), ExpressionNode(kind="window", value=1))),))
    cfg = {"features": {"daily_price_fields": ["close", "factor"]}, "label": {"target_period": 1}}
    fpath = tmp_path / "compiled_m1.py"
    compile_factor_file(SearchCandidate(expr, {}, {}, 0.0, expression_complexity(expr)), cfg, build_feature_space(cfg), fpath)
    mod_name = f"nere1838_m1_{causal_flag}"
    spec = importlib.util.spec_from_file_location(mod_name, fpath)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    try:
        spec.loader.exec_module(mod)
        fcls = type("CompiledM1Declared", (mod.CompiledM1,), {"CAUSAL_VECTORIZED": True}) if causal_flag is True else mod.CompiledM1
        factor = fcls(
            None, "mined_m1", dates[0].strftime("%Y-%m-%d"), dates[-1].strftime("%Y-%m-%d"),
            stock_pool=stocks, duckdb_path=str(db_path), price_table="price_data_daily", pit_enabled=True, use_duckdb_cache=False,
        )
        assert factor._get_prepared_stock_chunk_spec() is not None
        gate = verify_factor_causality(factor, n_truncations=2, seed=42, apply_to_factor=True)
        assert (gate.ok, gate.causal_passed, gate.status, gate.resolved_mode) == (True, True, "passed", "vectorized")
        assert "prepared_chunk_spec" in gate.checks_performed
        validate_causal_gate_evidence(gate.to_dict())
        report = run_analysis_main._run_causal_gate_for_factor(factor, {})
        assert report is not None and report["status"] == "passed"
        vals_full, vals_chunked = factor.get_factor_values(), factor.get_factor_values_unfiltered_chunked(1)
        vals_calc = factor.calculate_factor(factor._apply_pit_adjustment(factor._get_raw_data_for_factor()))
        pd.testing.assert_frame_equal(vals_full, vals_chunked, check_exact=False, rtol=1e-12, atol=1e-12)
        pd.testing.assert_frame_equal(vals_full, vals_calc, check_exact=False, rtol=1e-12, atol=1e-12)
    finally:
        sys.modules.pop(mod_name, None)


@pytest.mark.parametrize(
    ("variant", "expected_reason"),
    [
        ("prepare_shift_neg2", "lookahead_prepared_chunk_spec_mismatch"),
        ("calc_shift_neg2", "lookahead_prepared_chunk_spec_mismatch"),
        ("prepare_bfill", "lookahead_prepared_chunk_spec_mismatch"),
        ("stage_error", "unverifiable_prepared_chunk_spec"),
        ("invalid_tuple_len", "unverifiable_prepared_chunk_spec"),
        ("invalid_non_callable", "unverifiable_prepared_chunk_spec"),
        ("invalid_bool_min_rows", "unverifiable_prepared_chunk_spec"),
        ("invalid_neg_min_rows", "unverifiable_prepared_chunk_spec"),
        ("spec_raises", "unverifiable_prepared_chunk_spec"),
    ],
)
def test_prepared_stock_chunk_spec_adversarial_and_invalid_fail_closed_i1(variant: str, expected_reason: str) -> None:
    """Spec-First M2 (, I1): leaky or malformed _get_prepared_stock_chunk_spec fails closed."""
    import run_analysis_main
    from backtest_and_analysis.evaluation.causal_gate import CausalFastPathGateError

    dates = pd.bdate_range("2026-01-05", periods=10)
    raw = pd.DataFrame({
        "date": list(dates) * 2, "code": ["000001.XSHE"] * 10 + ["000002.XSHE"] * 10,
        "close": [10.0 + i * 1.1 + (0.3 if i % 2 else -0.1) for i in range(10)] + [20.0 + i * 0.8 + (0.2 if i % 3 else -0.1) for i in range(10)],
        "factor": [1.0] * 20,
    })

    class _ChunkSpecAdversary(FactorBase):
        def _get_raw_data_for_factor(self) -> pd.DataFrame: return raw.copy()
        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            return data.pivot(index="date", columns="code", values="close").sort_index().pct_change(2, fill_method=None)
        def _get_prepared_stock_chunk_spec(self):
            if variant == "spec_raises": raise RuntimeError("spec_boom")
            if variant == "invalid_tuple_len": return (lambda d: d, self.calculate_factor)
            if variant == "invalid_non_callable": return ("not_fn", self.calculate_factor, "m", 0)
            if variant == "invalid_bool_min_rows": return (lambda d: d, self.calculate_factor, "m", True)
            if variant == "invalid_neg_min_rows": return (lambda d: d, self.calculate_factor, "m", -1)
            if variant == "stage_error": return (lambda d: d, lambda _df: (_ for _ in ()).throw(ValueError("stage_boom")), "m", 0)
            if variant == "prepare_shift_neg2":
                return (lambda d: d.sort_values("date").assign(close=lambda x: x["close"].shift(-2)), self.calculate_factor, "m", 0)
            if variant == "prepare_bfill": return (lambda d: d.sort_values("date").bfill(), self.calculate_factor, "m", 0)
            return (lambda d: d, lambda d: (p := d.pivot(index="date", columns="code", values="close").sort_index()).shift(-2) / p - 1.0, "m", 0)

    factor = _ChunkSpecAdversary(None, f"adv_{variant}", str(dates[0].date()), str(dates[-1].date()), stock_pool=["000001.XSHE", "000002.XSHE"], data_bindings={}, pit_enabled=False)
    gate = verify_factor_causality(factor, n_truncations=2, seed=42, apply_to_factor=True)
    assert (gate.ok, gate.causal_passed, gate.status, gate.resolved_mode, gate.failure_reason) == (False, False, "failed_rejected", "rejected", expected_reason)
    validate_causal_gate_evidence(gate.to_dict())
    with pytest.raises(CausalFastPathGateError): run_analysis_main._run_causal_gate_for_factor(factor, {})
    with pytest.raises(RuntimeError, match="no pit_replay fallback"): factor.get_factor_values_unfiltered_chunked(1)


def test_prepared_chunk_long_output_and_sector_granularity_contracts() -> None:
    """Gate 1 #1/#2 (, I1/I5): normalize long output; reject chunk-sensitive sector rank; check requested chunk_size."""
    ds, cs = pd.bdate_range("2026-01-05", periods=6), [f"00000{j}.XSHE" for j in range(1, 5)]
    raw = pd.DataFrame([(d, s, 10.0 + i + j, j // 2) for i, d in enumerate(ds) for j, s in enumerate(cs)], columns=["date", "code", "close", "sector"])

    class _LongOutFactor(FactorBase):
        def _get_raw_data_for_factor(self): return raw.loc[raw.code.isin(self.all_stocks), ["date", "code", "close"]].copy()
        def calculate_factor(self, d): return d.pivot(index="date", columns="code", values="close")
        def _get_prepared_stock_chunk_spec(self): return (lambda d: d, lambda d: d.rename(columns={"close": "factor"}), "long", 0)

    f_long = _LongOutFactor(None, "long", str(ds[0].date()), str(ds[-1].date()), stock_pool=cs, data_bindings={}, pit_enabled=False)
    assert verify_factor_causality(f_long, n_truncations=2).ok is True
    chunked = f_long.get_factor_values_unfiltered_chunked(1)
    assert chunked.shape == (6, 4)
    pd.testing.assert_frame_equal(chunked, f_long.get_factor_values_unfiltered())

    class _SectorRankFactor(FactorBase):
        def _get_raw_data_for_factor(self): return raw[raw.code.isin(self.all_stocks)].copy()
        def prepare(self, d): return d.assign(score=d.groupby(["date", "sector"])["close"].rank(pct=True))
        def calculate_factor(self, d): return self.prepare(d).pivot(index="date", columns="code", values="score")
        def _get_prepared_stock_chunk_spec(self): return (self.prepare, lambda d: d.pivot(index="date", columns="code", values="score"), "rank", 0)

    f_bad = _SectorRankFactor(None, "rank", str(ds[0].date()), str(ds[-1].date()), stock_pool=cs, data_bindings={}, pit_enabled=False)
    g_bad = verify_factor_causality(f_bad, n_truncations=2)
    assert not g_bad.ok and g_bad.failure_reason == "lookahead_prepared_chunk_spec_mismatch"

    pools = {str(ds[0].date()): cs[:3], str(ds[3].date()): cs}
    f_dyn = _LongOutFactor(None, "dyn", str(ds[0].date()), str(ds[-1].date()), stock_pool=cs, use_dynamic_pool=True, monthly_stock_pools=pools, data_bindings={}, pit_enabled=False)
    assert verify_factor_causality(f_dyn, n_truncations=2).ok is True and f_dyn.use_dynamic_pool is True
    res_fb = f_dyn.get_factor_values_unfiltered_chunked(3)
    assert f_dyn.last_performance_metrics["stock_chunk_mode"] == "fallback_full"
    pd.testing.assert_frame_equal(res_fb, f_dyn.get_factor_values_unfiltered())
    assert verify_factor_causality(f_dyn, n_truncations=2, chunk_size=3).ok is True
    res_3 = f_dyn.get_factor_values_unfiltered_chunked(3)
    assert f_dyn.last_performance_metrics["stock_chunk_mode"] == "long"
    pd.testing.assert_frame_equal(res_3, f_dyn.get_factor_values_unfiltered())

    # 5-stock pool with 2nd stock completely missing market rows at chunk_size=2.
    cs5 = [f"00000{j}.XSHE" for j in range(1, 6)]
    raw_miss = pd.DataFrame([(d, s, 10.0 + i + j) for i, d in enumerate(ds) for j, s in enumerate(cs5) if s != cs5[1]], columns=["date", "code", "close"])

    class _MissingStockCovFactor(FactorBase):
        def _get_raw_data_for_factor(self): return raw_miss[raw_miss.code.isin(self.all_stocks)].copy()
        def calculate_factor(self, d): return d.pivot(index="date", columns="code", values="close")
        def prepare(self, d): return d.assign(close=d.close * (d.code.nunique() / len(self.all_stocks)))
        def _get_prepared_stock_chunk_spec(self): return (self.prepare, self.calculate_factor, "coverage", 0)

    f_miss = _MissingStockCovFactor(None, "missing", str(ds[0].date()), str(ds[-1].date()), stock_pool=cs5, data_bindings={}, pit_enabled=False)
    g_miss = verify_factor_causality(f_miss, n_truncations=2, chunk_size=2)
    assert not g_miss.ok and g_miss.failure_reason == "lookahead_prepared_chunk_spec_mismatch"


@pytest.mark.parametrize("variant", ["noncallable", "nan_stage_error", "nan_both_raise"])
def test_prepared_chunk_hook_failure_evidence(variant: str) -> None:
    """Gate 1 #3: non-callable hook and NaN stage exceptions fail closed with valid evidence."""
    ds, cs = pd.bdate_range("2026-01-05", periods=6), [f"00000{j}.XSHE" for j in range(1, 5)]
    raw = pd.DataFrame([(d, s, 10.0 + i + j) for i, d in enumerate(ds) for j, s in enumerate(cs)], columns=["date", "code", "close"])

    class _HookFailFactor(FactorBase):
        def _get_raw_data_for_factor(self): return raw[raw.code.isin(self.all_stocks)].copy()
        def calculate_factor(self, d):
            if variant == "nan_both_raise" and d.close.isna().any(): raise ValueError("missing close")
            return d.pivot(index="date", columns="code", values="close")
        def prepare(self, d):
            if d.close.isna().any(): raise ValueError("missing close")
            return d
        def _get_prepared_stock_chunk_spec(self): return (self.prepare, self.calculate_factor, "stage", 0)

    if variant == "noncallable":
        _HookFailFactor._get_prepared_stock_chunk_spec = None
    f = _HookFailFactor(None, "bad", str(ds[0].date()), str(ds[-1].date()), stock_pool=cs, data_bindings={}, pit_enabled=False)
    g = verify_factor_causality(f, n_truncations=2)
    assert (g.ok, g.causal_passed, g.status, g.resolved_mode, g.failure_reason) == (False, False, "failed_rejected", "rejected", "unverifiable_prepared_chunk_spec")
    validate_causal_gate_evidence(g.to_dict())


@pytest.mark.parametrize(("variant", "expected_ok"), [("compiled_5m_daily_causal", True), ("compiled_5m_daily_cross_session_lookahead", False), ("true_5m_intraday_lookahead", False)])
def test_compiled_intraday_daily_signal_causal_gate(variant: str, expected_ok: bool) -> None:
    """Gate 1 #4 (, I1): 5m->daily uses session cutoffs, rejects cross-session leaks & true-5m leaks."""
    from calendar_test_support import synthetic_calendar
    from factor_mining.symbolic.compiler import render_factor_class
    from factor_mining.symbolic.expression import ExpressionNode
    from factor_mining.symbolic.feature_space import build_feature_space
    from factor_mining.symbolic.search_base import SearchCandidate

    ds, cs = pd.bdate_range("2026-01-05", periods=4), ["000001.XSHE", "000002.XSHE"]
    mins = list(range(575, 691, 5)) + list(range(785, 901, 5))
    raw = pd.DataFrame([(d + pd.Timedelta(minutes=m), s, 10.0 + i + j + k, 1.0) for i, d in enumerate(ds) for j, s in enumerate(cs) for k, m in enumerate(mins)], columns=["date", "code", "close", "factor"])
    if variant == "true_5m_intraday_lookahead":
        class _True5mLeakyFactor(FactorBase):
            DATA_FREQUENCY = "5m"
            def _get_raw_data_for_factor(self): return raw[raw.code.isin(self.all_stocks)].copy()
            def calculate_factor(self, d): return (p := d.pivot(index="date", columns="code", values="close").sort_index()).shift(-2) / p - 1.0
        f = _True5mLeakyFactor(None, "true_5m", str(ds[0].date()), str(ds[-1].date()), stock_pool=cs, data_frequency="5m", data_bindings={}, pit_enabled=False)
    else:
        cfg = {"features": {"daily_price_fields": ["close"], "intraday_5m_fields": ["close"], "intraday_aggregators": ["mean"]}, "label": {"target_period": 1}}
        ns = {"__name__": "review_mined_intraday"}
        exec(render_factor_class(SearchCandidate(ExpressionNode(kind="feature", value="intraday_mean_close"), {}, {}, 0.0, 1), cfg, build_feature_space(cfg), Path("review_mined_intraday.py")), ns)
        class _Compiled5mFactor(ns["ReviewMinedIntraday"]):
            def _get_raw_data_for_factor(self): return raw[raw.code.isin(self.all_stocks)].copy()
            def calculate_factor(self, d):
                res = super().calculate_factor(d)
                return res.shift(-1) if variant == "compiled_5m_daily_cross_session_lookahead" else res
        f = _Compiled5mFactor(None, "intraday", str(ds[0].date()), str(ds[-1].date()), stock_pool=cs, data_bindings={}, pit_enabled=False, session_calendar=synthetic_calendar("2026-01-01", "2026-01-31"))

    g = verify_factor_causality(f, n_truncations=2, seed=42)
    assert g.ok is expected_ok
    validate_causal_gate_evidence(g.to_dict())
    if expected_ok:
        pd.testing.assert_frame_equal(f.get_factor_values_unfiltered_chunked(1), f.get_factor_values())
    else:
        assert g.status == "failed_rejected" and g.resolved_mode == "rejected"


@pytest.mark.parametrize("mode", ["require_chunk_match", "require_not_none"])
def test_prepared_chunk_raw_diagnostic_context_parity(mode: str):
    from utils.factor_base import FactorBase

    dates = pd.date_range("2026-01-05", periods=4, freq="B")
    stocks = ["000001.XSHE", "000002.XSHE", "600000.XSHG"]
    raw_df = pd.DataFrame(
        [
            {"date": d, "code": s, "close": float(i + 1) + 0.1 * j}
            for i, d in enumerate(dates)
            for j, s in enumerate(stocks)
        ]
    )

    class _RawCtxPreparedFactor(FactorBase):
        OUTPUT_FREQUENCY = "daily"

        def _get_raw_data_for_factor(self):
            return raw_df[raw_df["code"].isin(self.all_stocks)].copy()

        def _get_prepared_stock_chunk_spec(self):
            def prepare_chunk(df):
                if mode == "require_chunk_match":
                    if self.last_raw_data is not df or len(self.last_raw_data) != len(df):
                        raise AssertionError("last_raw_data does not match chunk")
                elif self.last_raw_data is None:
                    raise RuntimeError("last_raw_data missing in chunk context")
                return pd.DataFrame({"date": df["date"], "code": df["code"], "factor": df["close"] * 2.0})

            def calculate_prepared(prepared_df):
                return prepared_df[["date", "code", "factor"]]

            return (prepare_chunk, calculate_prepared, "auto", 1)

        def calculate_factor(self, raw_data):
            return pd.DataFrame({"date": raw_data["date"], "code": raw_data["code"], "factor": raw_data["close"] * 2.0})

    f = _RawCtxPreparedFactor(None, "custom", str(dates[0].date()), str(dates[-1].date()), stock_pool=stocks, data_bindings={}, pit_enabled=False)
    g = verify_factor_causality(f, n_truncations=2, seed=42)
    assert (g.ok, g.causal_passed, g.status, g.resolved_mode, g.failure_reason) == (
        False, False, "failed_rejected", "rejected", "unverifiable_prepared_chunk_spec",
    )
    validate_causal_gate_evidence(g.to_dict())


@pytest.mark.parametrize("route", ["daily", "5m_bar_grid", "prepared_chunk_spec"])
def test_ashare_global_factor_scale_probe_blocks_pseudo_pit_and_locks_nere1829_i1_i7(
    tmp_path: Path, route: str,
) -> None:
    """Spec-First CE-2 & CE-3: global factor scale probe + blocked execution lock."""
    from backtest_and_analysis.evaluation.causal_gate import _BLOCKED_ASHARE_EXEC_METHODS
    from calendar_test_support import seed_calendar
    from market_db_samples import declare_market_db
    from utils.price_adjustment import adjust_prices_by_factor

    assert {
        "get_factor_values", "get_factor_values_unfiltered", "get_factor_values_unfiltered_chunked",
        "_get_factor_values_from_prepared_stock_chunks", "_get_factor_values_by_rebalance_pool",
        "_get_market_factor_values", "get_bar_factor_frame", "_apply_pit_adjustment",
    } <= set(_BLOCKED_ASHARE_EXEC_METHODS)

    if route == "5m_bar_grid":
        from data_pipeline.loaders.market_bar_importer import import_market_bars
        from market_db_samples import declare_equity_bars

        cal = SessionCalendar("XSHG", "2024-01-02", "2024-01-02")
        bar_times = cal.bar_grid("5min", "2024-01-02", "2024-01-02")["timestamp_utc"].iloc[:3]
        rows = [
            dict(timestamp_utc=ts, instrument_id="000001.XSHE", frequency="5min", open=20.0, high=20.0, low=20.0, close=20.0, volume=100.0, source="SYNTHETIC", data_version="v1", factor=1.0)
            for ts in bar_times
        ]
        meta = pd.DataFrame([dict(instrument_id="000001.XSHE", asset_class="equity", exchange="XSHE", timezone="Asia/Shanghai", contract_expiry=None, price_adjustment="split_dividend_factor", point_value=1.0, calendar_id="XSHG", rth_reference_calendar="XSHG")])
        class _PseudoPitBar(FactorBase):
            def calculate_factor(self, data):
                return data[["timestamp_utc", "instrument_id"]].assign(factor_value=data["close"] * data["factor"])
        with duckdb.connect(":memory:") as conn:
            declare_equity_bars(conn); import_market_bars(conn, pd.DataFrame(rows), meta, legacy_compatibility=False)
            g_bar = verify_factor_causality(
                _PseudoPitBar(conn, "pseudo_bar", "2024-01-02", "2024-01-02", stock_pool=["000001.XSHE"],
                              data_frequency="5m", analysis_mode="time_series", data_version="v1", session_calendar=cal, pit_enabled=True),
                n_truncations=1, seed=42,
            )
        assert (g_bar.ok, g_bar.causal_passed, g_bar.status, g_bar.failure_reason) == (False, False, "failed_rejected", "lookahead_global_factor_scale_mismatch")
        assert "global_factor_scale_probe" in g_bar.checks_performed
        return

    dates, stocks = pd.bdate_range("2024-01-02", periods=6), ["000001.XSHE", "000002.XSHE"]
    raw = pd.DataFrame({
        "date": list(dates) * 2, "code": [stocks[0]] * 6 + [stocks[1]] * 6,
        "close": [10.0 + i for i in range(6)] + [20.0 + i for i in range(6)],
        "factor": ([1.0, 1.0, 2.0, 2.0, 2.0, 2.0] + [1.5] * 6) if route == "daily" else 1.0,
    })
    if route == "daily":
        class _OverriddenForwardPit(FactorBase):
            def _get_raw_data_for_factor(self): return raw.copy()
            def _apply_pit_adjustment(self, df): return adjust_prices_by_factor(df, self.pit_factor_column)
            def calculate_factor(self, data):
                w = data.pivot(index="date", columns="code", values="close").sort_index()
                return w.rolling(2).mean() - w
        g_ov = verify_factor_causality(_OverriddenForwardPit(None, "ov_fwd", "2024-01-02", "2024-01-09", stock_pool=stocks, data_bindings={}, pit_enabled=True), n_truncations=2, seed=42)
        assert (g_ov.ok, g_ov.causal_passed, g_ov.status, g_ov.failure_reason) == (False, False, "failed_rejected", "unverifiable_overridden_execution_path")
        validate_causal_gate_evidence(g_ov.to_dict())
        class _PseudoPitDirect(FactorBase):
            def _get_raw_data_for_factor(self): return raw.copy()
            def calculate_factor(self, data):
                return data.pivot(index="date", columns="code", values="close").sort_index() * data.pivot(index="date", columns="code", values="factor").sort_index()
        f_pseudo = _PseudoPitDirect(None, "pseudo_daily", "2024-01-02", "2024-01-09", stock_pool=stocks, data_bindings={}, pit_enabled=True)
    else:
        class _PseudoPitChunk(FactorBase):
            def _get_raw_data_for_factor(self): return raw.loc[raw["code"].isin(self.all_stocks)].copy()
            def calculate_factor(self, data): return data.pivot(index="date", columns="code", values="close").sort_index()
            def _get_prepared_stock_chunk_spec(self):
                return (lambda d: d.assign(v=d["close"] * d["factor"])[["date", "code", "v"]], lambda p: p.pivot(index="date", columns="code", values="v").sort_index(), "pseudo_chunk", 0)
        f_pseudo = _PseudoPitChunk(None, "pseudo_chunk", "2024-01-02", "2024-01-09", stock_pool=stocks, data_bindings={}, pit_enabled=True)
    g_pseudo = verify_factor_causality(f_pseudo, n_truncations=2, seed=42)
    assert (g_pseudo.ok, g_pseudo.causal_passed, g_pseudo.status, g_pseudo.failure_reason) == (False, False, "failed_rejected", "lookahead_global_factor_scale_mismatch")
    assert "global_factor_scale_probe" in g_pseudo.checks_performed
    validate_causal_gate_evidence(g_pseudo.to_dict())






def test_ashare_probe_prefers_nonempty_warmup_cutoff_and_records_no_active_interior_i1(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Spec-First B2 (, I1): future/bfill probes pick finite active interior cutoffs and never claim false probe passes."""
    from backtest_and_analysis.evaluation import causal_gate as cg

    dates = pd.bdate_range("2024-01-02", periods=8)
    raw = pd.DataFrame({"date": dates, "code": "A", "close": list(range(10, 18)), "factor": 1.0})

    class _WarmupFactor(FactorBase):
        def _get_raw_data_for_factor(self): return raw.copy()
        def calculate_factor(self, d):
            w = d.pivot(index="date", columns="code", values="close").sort_index()
            return w.rolling(7).mean() - w

    seen = []
    orig = cg._run_future_factor_probe

    def _trace(*args, **kwargs):
        seen.append((args[3], int(kwargs["base_slice_fn"]()["factor_value"].notna().sum())))
        return orig(*args, **kwargs)

    monkeypatch.setattr(cg, "_run_future_factor_probe", _trace)
    f_ok = _WarmupFactor(None, "warm_ok", "2024-01-02", "2024-01-11", stock_pool=["A"], data_bindings={}, pit_enabled=True)
    g_ok = cg.verify_factor_causality(f_ok, n_truncations=1, seed=42)
    assert g_ok.ok and seen == [(dates[6], 1)]
    assert any(r["completed"] and r["valid_finite_count"] > 0 for r in g_ok.effective_truncation_comparisons)

    # When valid values only exist on cutoffs[-1] (all interior days are NaN), skip probes truthfully.
    seen.clear()
    f_last_only = _WarmupFactor(None, "warm_last", "2024-01-02", "2024-01-10", stock_pool=["A"], data_bindings={}, pit_enabled=True)
    raw_7 = raw.iloc[:7].copy()
    f_last_only._get_raw_data_for_factor = lambda: raw_7.copy()
    for years in (None, "full"):
        kw = dict(n_truncations=1, n_pit_samples=1, seed=42, causal_gate_window_years=years, use_cache=False)
        g_last = cg.verify_factor_causality(f_last_only, **kw)
        batch = cg.batch_verify_factor_causality([f_last_only], **kw).results[0]
        for result in (g_last, batch):
            assert not any(r["completed"] for r in (
                *result.effective_truncation_comparisons, *result.effective_pit_comparisons,
            ))
            assert result.causal_passed is result.fast_path_allowed is False
            assert result.failure_reason == "insufficient_gate_evidence"
    assert not seen
    assert "future_factor_probe" not in g_last.checks_performed
    assert "bfill_nan_probe" not in g_last.checks_performed
    assert {"future_factor_probe_skipped:no_active_interior", "bfill_nan_probe_skipped:no_active_interior"} <= set(g_last.checks_performed)


@pytest.mark.parametrize("pit_enabled", [False, True])
def test_prepared_chunk_gate_factor_dynamic_pool_mode_i1(pit_enabled: bool) -> None:
    """(I1): factor-mode dynamic pool (need_refetch=False) must still evaluate unfiltered truncation for chunk parity."""
    dates = pd.bdate_range("2024-01-29", periods=6)
    stocks = ["A", "B", "C"]
    rows = [
        {"date": d, "code": c, "close": 10.0 + di + ci * 2.0, "factor": 1.0}
        for di, d in enumerate(dates)
        for ci, c in enumerate(stocks)
    ]
    raw = pd.DataFrame(rows)
    pools = {
        "2024-01": ["A", "B"],
        "2024-02": ["A", "B", "C"],
    }

    class _FactorModeChunk(FactorBase):
        def _get_raw_data_for_factor(self):
            return raw.loc[raw["code"].isin(self.all_stocks)].copy()

        def calculate_factor(self, data):
            wide = self._calc(self._prepare(data))
            return self._apply_dynamic_pool_to_factor_df(wide) if self.use_dynamic_pool else wide

        def _prepare(self, data):
            out = data.sort_values(["code", "date"]).copy()
            out["ret"] = out.groupby("code")["close"].diff()
            return out[["date", "code", "ret"]]

        def _calc(self, prepared):
            wide = prepared.pivot(index="date", columns="code", values="ret").sort_index()
            return wide.sub(wide.mean(axis=1), axis=0)

        def _get_prepared_stock_chunk_spec(self):
            return (self._prepare, self._calc, "prepared_factor_pool", 0)

    fac = _FactorModeChunk(
        None, "dyn_factor_chunk", str(dates[0].date()), str(dates[-1].date()),
        stock_pool=stocks, monthly_stock_pools=pools,
        use_dynamic_pool=True, dynamic_pool_mode="factor",
        data_bindings={}, pit_enabled=pit_enabled,
    )
    gate = verify_factor_causality(fac, n_truncations=2, seed=42, chunk_size=1, apply_to_factor=True)
    assert (gate.ok, gate.causal_passed, gate.status) == (True, True, "passed")
    assert "prepared_chunk_spec" in gate.checks_performed
    assert fac._verified_prepared_chunk_sizes == frozenset({1, 2})
    validate_causal_gate_evidence(gate.to_dict())
    pd.testing.assert_frame_equal(
        fac.get_factor_values_unfiltered_chunked(1),
        fac.get_factor_values_unfiltered(),
        atol=1e-12,
        rtol=0.0,
    )


def test_prepared_chunk_gate_preserves_scale_as_of_and_coverage_cb2() -> None:
    """Spec-First CB-2 (, I1/I5): causal_gate prepared chunk eval keeps BACKWARD_PIT, pit_as_of, and coverage."""
    from backtest_and_analysis.evaluation.causal_gate import _BLOCKED_ASHARE_EXEC_METHODS
    from utils.price_adjustment import PRICE_ADJUSTED_ATTR, PriceScale, resolve_price_scale

    assert len(_BLOCKED_ASHARE_EXEC_METHODS) == 8

    dates = pd.bdate_range("2024-01-02", periods=3)
    stocks = ["A", "B"]
    raw = pd.DataFrame(
        [{"date": dt, "code": code, "close": float(c), "factor": float(f)}
         for code in stocks for dt, c, f in zip(dates, [2.0, 3.0, 4.0], [1.0, 1.0, 2.0])]
    )

    def _stamp(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        by_inst = {k: (g["date"].min(), g["date"].max()) for k, g in out.groupby("code")}
        out.attrs["raw_coverage_by_instrument"] = by_inst
        out.attrs["raw_coverage_by_key"] = {(k, "1d"): v for k, v in by_inst.items()}
        out.attrs["raw_coverage_start_utc"] = out["date"].min()
        out.attrs["raw_coverage_end_utc"] = out["date"].max()
        return out

    class _PreparedGateMetadataFactor(FactorBase):
        def __init__(self, *args, **kwargs):
            self.chunk_pit_as_of_seen: list[tuple[pd.Timestamp, pd.Timestamp]] = []
            super().__init__(*args, **kwargs)

        def _get_raw_data_for_factor(self):
            return _stamp(raw.loc[raw["code"].isin(self.all_stocks)].copy())

        def _prepare(self, df: pd.DataFrame) -> pd.DataFrame:
            return df.copy()

        def _calc_prepared_impl(self, prep: pd.DataFrame, *, require_as_of: bool) -> pd.DataFrame:
            target_day = pd.to_datetime(prep["date"]).max().normalize()
            cov = prep.attrs.get("raw_coverage_by_instrument", {})
            cov_ok = (
                set(cov.keys()) == {"A", "B"}
                and all(pd.Timestamp(hi) <= target_day for _, hi in cov.values())
                and pd.Timestamp(prep.attrs.get("raw_coverage_end_utc")) <= target_day
            )
            as_of_val = prep.attrs.get("pit_as_of")
            if require_as_of:
                self.chunk_pit_as_of_seen.append((target_day, pd.Timestamp(as_of_val) if as_of_val is not None else pd.NaT))
                as_of_ok = as_of_val is not None and pd.Timestamp(as_of_val) == target_day
            else:
                as_of_ok = as_of_val is None or pd.Timestamp(as_of_val) == target_day
            ok = (
                resolve_price_scale(prep) is PriceScale.BACKWARD_PIT
                and bool(prep.attrs.get(PRICE_ADJUSTED_ATTR))
                and as_of_ok
                and cov_ok
            )
            wide = prep.pivot(index="date", columns="code", values="close").sort_index()
            return wide if ok else (wide * 0.0)

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            return self._calc_prepared_impl(self._prepare(data), require_as_of=False)

        def _get_prepared_stock_chunk_spec(self):
            return (self._prepare, lambda prep: self._calc_prepared_impl(prep, require_as_of=True), "prepared_meta_gate", 0)

    fac = _PreparedGateMetadataFactor(
        None, "cb2_gate", "2024-01-02", "2024-01-04", stock_pool=stocks, data_bindings={}, pit_enabled=True,
    )
    gate = verify_factor_causality(fac, n_truncations=2, seed=42, chunk_size=1, apply_to_factor=True)
    assert (gate.ok, gate.causal_passed, gate.status) == (True, True, "passed")
    assert "prepared_chunk_spec" in gate.checks_performed
    assert fac.chunk_pit_as_of_seen and all(seen == expected for expected, seen in fac.chunk_pit_as_of_seen)
    validate_causal_gate_evidence(gate.to_dict())
    pd.testing.assert_frame_equal(
        fac.get_factor_values_unfiltered_chunked(1),
        fac.get_factor_values_unfiltered(),
        check_exact=True,
    )


def test_nonpit_prepared_gate_keeps_execution_parity() -> None:
    """Spec-First B1 (Gate 1): non-PIT prepared gate must match execution concat semantics and reject divergence."""
    d = pd.date_range("2024-01-02", periods=3)
    raw = pd.DataFrame(
        [(t, c, i + 2.0, 1.0) for i, t in enumerate(d) for c in "AB"],
        columns=["date", "code", "close", "factor"],
    )

    class _NonPitPreparedMeta(FactorBase):
        def _get_raw_data_for_factor(self):
            return raw[raw.code.isin(self.all_stocks)].copy()

        def prep(self, x):
            p = x.copy()
            p.attrs["raw_coverage_by_instrument"] = {
                k: (g.date.min(), g.date.max()) for k, g in x.groupby("code")
            }
            return p

        def calc(self, x):
            w = x.pivot(index="date", columns="code", values="close")
            return w if set(x.attrs.get("raw_coverage_by_instrument", {})) == {"A", "B"} else w * 0

        def calculate_factor(self, x):
            return self.calc(self.prep(x))

        def _get_prepared_stock_chunk_spec(self):
            return self.prep, self.calc, "meta", 0

    f = _NonPitPreparedMeta(
        None, "review_nonpit", "2024-01-02", "2024-01-04",
        stock_pool=["A", "B"], data_bindings={}, pit_enabled=False,
    )
    gate = verify_factor_causality(f, n_truncations=2, seed=42, chunk_size=1, apply_to_factor=True)
    assert not gate.ok and not gate.causal_passed
    assert gate.status == "failed_rejected"


@pytest.mark.parametrize("dtype, vals", [
    ("Int64", [2**53 + 1, pd.NA]),
    ("float32", [0.5, 1.25]),
])
def test_panel_lookup_preserves_scalar_dtype_and_value(dtype, vals):
    """Gate 1 regression: preserve exact Int64 big-int/NA and float32 dtypes."""
    from utils.contracts.factor_bridge import _lookup_panel_values

    days = pd.date_range("2026-01-05", periods=2)
    panel = pd.DataFrame({"A": pd.array(vals, dtype=dtype)}, index=days)
    insts = pd.Index(["A", "A"])
    expected = pd.Series([panel.at[d, i] for d, i in zip(days, insts)])
    got = pd.Series(_lookup_panel_values(panel, days, insts))
    pd.testing.assert_series_equal(got, expected, check_exact=True)


@pytest.mark.parametrize("panel_dtype", ["float64", "float32", "int64", "Float64", "Int64", "object"])
def test_vectorized_panel_lookup_parity_and_miss_safety_c4(panel_dtype: str) -> None:
    """(I1, C4): vectorized lookup matches scalar panel.at in value and dtype, never wraps -1."""
    from utils.contracts.factor_bridge import _lookup_panel_values

    dates = pd.to_datetime(["2026-01-05", "2026-01-06", "2026-01-07"])
    if panel_dtype == "float64":
        panel = pd.DataFrame({"A": [1.0, np.nan, 3.0], "B": [4.0, 5.0, 6.0]}, index=dates)
    elif panel_dtype == "float32":
        panel = pd.DataFrame(
            {
                "A": pd.array([0.5, 1.25, 2.5], dtype="float32"),
                "B": pd.array([3.5, 4.25, 5.5], dtype="float32"),
            },
            index=dates,
        )
    elif panel_dtype == "int64":
        panel = pd.DataFrame(
            {
                "A": pd.array([2**53 + 1, 2, 3], dtype="int64"),
                "B": pd.array([4, 5, 6], dtype="int64"),
            },
            index=dates,
        )
    elif panel_dtype == "Float64":
        panel = pd.DataFrame(
            {
                "A": pd.Series([1.0, pd.NA, 3.0], dtype="Float64", index=dates),
                "B": pd.Series([4.0, 5.0, pd.NA], dtype="Float64", index=dates),
            }
        )
    elif panel_dtype == "Int64":
        panel = pd.DataFrame(
            {
                "A": pd.Series([2**53 + 1, pd.NA, 3], dtype="Int64", index=dates),
                "B": pd.Series([4, 5, pd.NA], dtype="Int64", index=dates),
            }
        )
    else:
        panel = pd.DataFrame(
            {
                "A": pd.Series([1.0, pd.NA, 3.0], dtype=object, index=dates),
                "B": pd.Series([4.0, None, 6.0], dtype=object, index=dates),
            }
        )

    # Pure hit parity (checks exact dtype & value preservation, including float32/int64/Int64 <NA> hits)
    hit_dates = pd.Series([dates[0], dates[1], dates[2], dates[0]])
    hit_insts = pd.Series(["A", "A", "B", "A"])
    got_hits = pd.Series(_lookup_panel_values(panel, hit_dates, hit_insts))
    exp_hits = pd.Series([panel.at[d, i] for d, i in zip(hit_dates, hit_insts)])
    pd.testing.assert_series_equal(got_hits, exp_hits, check_exact=True)

    # Misses + hits (missing column, missing date, NA cell, duplicate (day, inst), anti-wrap)
    q_dates = pd.Series([dates[0], dates[1], pd.Timestamp("2026-01-12"), dates[0], dates[2], pd.Timestamp("2026-01-12")])
    q_insts = pd.Series(["A", "MISSING_COL", "A", "A", "B", "MISSING_COL"])
    got = pd.Series(_lookup_panel_values(panel, q_dates, q_insts))
    expected = pd.Series(
        [panel.at[d, i] if (d in panel.index and i in panel.columns) else np.nan for d, i in zip(q_dates, q_insts)]
    )
    pd.testing.assert_series_equal(got, expected, check_exact=True)
    # Specifically verify missing col/date never wrapped to last element
    assert pd.isna(got.iloc[1]) and pd.isna(got.iloc[2]) and pd.isna(got.iloc[5])

    # Empty targets, empty-column panel, and empty-row panel
    assert len(_lookup_panel_values(panel, q_dates.iloc[:0], q_insts.iloc[:0])) == 0
    empty_cols_panel = pd.DataFrame(index=dates)
    assert np.all(np.isnan(_lookup_panel_values(empty_cols_panel, q_dates, q_insts)))
    assert len(_lookup_panel_values(empty_cols_panel, q_dates, q_insts)) == len(q_dates)
    empty_rows_panel = panel.iloc[:0]
    assert np.all(np.isnan(_lookup_panel_values(empty_rows_panel, q_dates, q_insts)))
    assert len(_lookup_panel_values(empty_rows_panel, q_dates, q_insts)) == len(q_dates)


def test_vectorized_panel_slot_and_bar_bridge_prefix_invariance_c4(tmp_path: Path) -> None:
    """(I1, C4): run_vectorized_panel_slot & _calculate_panel_from_raw handle misses/Int64 and keep I1."""
    from utils.factor_core import bar_bridge, slot_fast_path

    slot = _build_minute_declarative_slot(
        tmp_path, days=("2026-01-05", "2026-01-07"), frequency="60min", with_gaps_and_nans=True,
    )
    perturbed = False

    class _NullableSparsePanelFactor(FactorBase):
        CAUSAL_VECTORIZED = True

        def _get_raw_data_for_factor(self):
            raw = self._fetch_raw_data(["close"], table_name="price_data")
            if perturbed:
                cutoff = pd.Timestamp("2026-01-06 00:00:00+00:00")
                raw = raw.copy()
                raw.loc[raw["date"] > cutoff, "close"] = 1e6
            return raw

        def calculate_factor(self, data):
            wide = data.pivot(index="date", columns="code", values="close")
            # Drop ETH-USD column and one fixed timestamp row to force missing col/row (-1) + Int64 nullable dtype
            drop_ts = pd.Timestamp("2026-01-05 03:00:00+00:00")
            kept = wide.loc[wide.index != drop_ts, ["BTC-USD"]].round().astype("Int64")
            return kept

    fac = _NullableSparsePanelFactor(
        None, "c4_panel_sparse", "2026-01-05", "2026-01-07",
        stock_pool=["BTC-USD", "ETH-USD"], slot=slot, data_frequency="60min", analysis_mode=None,
    )
    clock = fac._slot_clock()
    targets = pd.concat([clock, clock.iloc[:2]], ignore_index=True)

    full_fast = slot_fast_path.run_vectorized_panel_slot(
        fac, clock, targets, panel_dates_fn=bar_bridge._panel_dates,
    )
    full_bridge = bar_bridge._calculate_panel_from_raw(
        fac, fac._get_raw_data_for_factor(), targets, force_recalculate=True, input_hash=None,
    )
    pd.testing.assert_frame_equal(
        full_fast[["timestamp_utc", "instrument_id", "factor_value"]],
        full_bridge[["timestamp_utc", "instrument_id", "factor_value"]],
        check_exact=True,
    )
    # Verify both paths against an independent scalar panel.at reference
    raw_full = fac._get_raw_data_for_factor()
    oracle_panel = fac.calculate_factor(raw_full).reindex(index=pd.DatetimeIndex(bar_bridge._panel_dates(fac, targets).unique()))
    oracle_vals = [
        oracle_panel.at[day, inst] if inst in oracle_panel.columns else np.nan
        for day, inst in zip(bar_bridge._panel_dates(fac, targets), targets["instrument_id"])
    ]
    pd.testing.assert_series_equal(
        full_fast["factor_value"].reset_index(drop=True),
        pd.Series(oracle_vals, name="factor_value"),
        check_exact=True,
    )
    eth_vals = full_fast.loc[full_fast["instrument_id"].eq("ETH-USD"), "factor_value"]
    assert eth_vals.isna().all()

    # I1 prefix invariance: truncate targets/clock at T1 and perturb t > T1 in raw data
    t1 = pd.Timestamp("2026-01-05 23:00:00+00:00")
    sub_clock = clock.loc[clock["signal_available_at"].le(t1)].copy()
    sub_targets = targets.loc[targets["signal_available_at"].le(t1)].copy()

    trunc_fast = slot_fast_path.run_vectorized_panel_slot(
        fac, sub_clock, sub_targets, panel_dates_fn=bar_bridge._panel_dates,
    )
    perturbed = True
    pert_fast = slot_fast_path.run_vectorized_panel_slot(
        fac, clock, targets, panel_dates_fn=bar_bridge._panel_dates,
    )
    pert_bridge = bar_bridge._calculate_panel_from_raw(
        fac, fac._get_raw_data_for_factor(), targets, force_recalculate=True, input_hash=None,
    )

    prefix_mask = targets["signal_available_at"].le(t1).to_numpy()
    cols = ["timestamp_utc", "instrument_id", "factor_value"]
    pd.testing.assert_frame_equal(
        full_fast.loc[prefix_mask, cols].reset_index(drop=True),
        trunc_fast[cols].reset_index(drop=True),
        check_exact=True,
    )
    pd.testing.assert_frame_equal(
        full_fast.loc[prefix_mask, cols].reset_index(drop=True),
        pert_fast.loc[prefix_mask, cols].reset_index(drop=True),
        check_exact=True,
    )
    pd.testing.assert_frame_equal(
        full_bridge.loc[prefix_mask, cols].reset_index(drop=True),
        pert_bridge.loc[prefix_mask, cols].reset_index(drop=True),
        check_exact=True,
    )


def test_vectorized_panel_lookup_large_panel_budget_c5() -> None:
    """(C5): 15,665 x 49 (~767k points) vectorized lookup runs far below 0.5s."""
    from utils.contracts.factor_bridge import _lookup_panel_values

    n_days, n_inst = 15665, 49
    dates = pd.bdate_range("1964-01-02", periods=n_days)
    insts = [f"S{i:02d}" for i in range(n_inst)]
    arr = np.arange(n_days * n_inst, dtype=float).reshape(n_days, n_inst)
    panel = pd.DataFrame(arr, index=dates, columns=insts)
    q_dates = pd.Series(np.repeat(dates.to_numpy(), n_inst))
    q_insts = pd.Series(np.tile(insts, n_days))

    t0 = time.perf_counter()
    got = _lookup_panel_values(panel, q_dates, q_insts)
    elapsed = time.perf_counter() - t0
    np.testing.assert_array_equal(got, arr.ravel())
    assert elapsed < 0.5, f"767k vectorized lookup took {elapsed:.4f}s"


@pytest.mark.parametrize(
    "market_case",
    ["ashare_panel", "ashare_bar_grid", "us_equity_dynamic_pit_bar", "us_equity_dynamic_pit_panel", "declarative_immutable_bar"],
)
def test_unified_causal_gate_fail_closed_across_markets_c1(tmp_path: Path, market_case: str) -> None:
    """C1: consistent capability-based Fail-Closed gate & shift(-1)/attrs rejection across all markets."""
    from data_pipeline.loaders.market_bar_importer import import_market_bars
    from slots import build_slot_from_config
    from utils.factor_core.slot_execution_mode import (
        require_ashare_causal_gate,
        require_causal_fast_path_gate,
        resolve_slot_execution_mode,
        supports_pit_replay_fallback,
    )
    from utils.market_db import init_market_db, load_market_db_profile_yaml
    from utils.slots import ExecutionProfile, ProviderConfig, SlotConfig
    from utils.time_axis import BarSchedule, Frequency

    assert require_ashare_causal_gate is require_causal_fast_path_gate
    slot, conn = None, None
    freq, mode, start_d, end_d, pool = "daily", None, "2026-01-05", "2026-01-09", ["000001.XSHE", "000002.XSHE"]
    dates = pd.bdate_range(start_d, end_d)
    raw_panel = pd.DataFrame({
        "date": list(dates) * 2,
        "code": ["000001.XSHE"] * len(dates) + ["000002.XSHE"] * len(dates),
        "close": [10.0 + i for i in range(len(dates))] + [20.0 + 0.5 * i for i in range(len(dates))],
        "factor": [1.0, 1.0, 2.0, 2.0, 2.0] * 2,
    })

    if market_case == "declarative_immutable_bar":
        slot, _ = _build_dense_declarative_slot(tmp_path / "decl")
        freq, mode, start_d, end_d, pool = "60min", "time_series", "2026-01-05", "2026-01-06", ["BTC-USD", "ETH-USD"]
    elif market_case in ("us_equity_dynamic_pit_bar", "us_equity_dynamic_pit_panel"):
        db_path = tmp_path / "us_c1.duckdb"
        init_market_db(db_path, load_market_db_profile_yaml(REPO_ROOT / "config/markets/us_equity/database.yaml"))
        start_d, end_d, pool = "2026-03-02", "2026-03-06", ["AAPL.XNAS", "MSFT.XNAS"]
        cal = SessionCalendar("XNYS", start_d, end_d)
        sched = BarSchedule(cal, Frequency.parse("1d"), bucket_strategy="session")
        rows = [
            {"timestamp_utc": sched.for_session(d.strftime("%Y-%m-%d")).start_utc.item(), "instrument_id": sym, "frequency": "1d",
             "open": (100.0 + idx) / (fv := 2.0 if idx >= 2 else 1.0), "high": 101.0, "low": 99.0,
             "close": (100.0 + idx + j * 10.0) / fv, "volume": 100.0 * fv, "factor": fv, "source": "syn", "data_version": "v1"}
            for j, sym in enumerate(pool) for idx, d in enumerate(cal.sessions())
        ]
        meta = pd.DataFrame([
            {"instrument_id": s, "exchange": "XNAS", "asset_class": "equity", "calendar_id": "XNYS",
             "rth_reference_calendar": "XNYS", "timezone": "America/New_York", "price_adjustment": "split_dividend_factor"}
            for s in pool
        ])
        with duckdb.connect(str(db_path)) as c:
            import_market_bars(c, pd.DataFrame(rows), meta)
            c.execute("CREATE VIEW us_c1_bars AS SELECT instrument_id, timestamp_utc, open, high, low, close, volume, factor FROM market_bars_1d")
        slot = build_slot_from_config(SlotConfig(
            1, "us_c1", ProviderConfig("pmc", {"calendar_id": "XNYS", "start": start_d, "end": end_d}),
            ProviderConfig("duckdb_table", {
                "path": str(db_path), "table": "us_c1_bars", "frequency": "1d", "timestamp_anchor": "bar_start",
                "source_timezone": "America/New_York", "volume_mode": "interval", "data_version": "v1",
                "column_mapping": {"timestamp_utc": "timestamp", **{k: k for k in ("instrument_id", "open", "high", "low", "close", "volume")}},
            }),
            ProviderConfig("static", {"instruments": {s: {"asset_class": "equity", "currency": "USD"} for s in pool}}),
            ProviderConfig("none"), ProviderConfig("open"),
            ExecutionProfile("close", "close", 0, 0, "decimal", "endpoints_only", "cross_session"), market_domain="us_equity",
        ), base_dir=tmp_path)
        freq, mode = "1d", ("cross_sectional" if market_case == "us_equity_dynamic_pit_bar" else None)
    elif market_case == "ashare_bar_grid":
        db_path = tmp_path / "cn_c1.duckdb"
        init_market_db(db_path, load_market_db_profile_yaml(REPO_ROOT / "config/markets/cn_equity/database.yaml"))
        start_d, end_d, pool = "2024-01-02", "2024-01-02", ["000001.XSHE"]
        bgrid = SessionCalendar("XSHG", start_d, end_d).bar_grid(Frequency.parse("5m"), start_d, end_d, view="RTH")
        rows = [
            {"stock_code": "000001.XSHE", "date": ts.tz_convert("Asia/Shanghai").tz_localize(None) + pd.Timedelta(minutes=5),
             "open": 10.0 + i, "high": 10.5 + i, "low": 9.5 + i, "close": (10.0 + i) / (fv := 2.0 if i >= 24 else 1.0),
             "volume": 100.0 * fv, "money": (10.0 + i) * 100.0, "factor": fv, "paused": 0}
            for i, ts in enumerate(bgrid["timestamp_utc"])
        ]
        with duckdb.connect(str(db_path)) as c:
            c.from_df(pd.DataFrame(rows)).create("price_data_5m")
        conn, freq, mode = duckdb.connect(str(db_path), read_only=True), "5m", "time_series"

    is_panel = market_case in ("ashare_panel", "us_equity_dynamic_pit_panel")

    def _make_factor(variant: str, *, causal_flag: bool | None = True, req_mode: str = "auto") -> FactorBase:
        class _Probe(FactorBase):
            CAUSAL_VECTORIZED = causal_flag

            def _get_raw_data_for_factor(self):
                return raw_panel.copy() if market_case == "ashare_panel" else (
                    self._fetch_raw_data(["close", "volume"], table_name="price_data") if is_panel else NotImplementedError()
                )

            def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
                if variant == "attrs_tamper":
                    data.attrs["raw_coverage_end_utc"] = pd.Timestamp("2099-01-01", tz="UTC")
                elif variant == "attrs_replace":
                    data.attrs = {**data.attrs, "raw_coverage_end_utc": pd.Timestamp("2099-01-01", tz="UTC")}
                elif variant == "causal":
                    data.attrs["user_non_contract_note"] = "allowed"
                if is_panel:
                    wide = data.pivot(index="date", columns="code", values="close").sort_index()
                    if variant == "shift_neg1":
                        return wide.shift(-1)
                    return wide * 0.0 + 1.0 if variant.startswith("attrs_") else wide.pct_change(fill_method=None)
                ordered = data.sort_values(["instrument_id", "timestamp_utc"])
                vals = (ordered.groupby("instrument_id", sort=False)["close"].shift(-1) if variant == "shift_neg1" else
                        pd.Series(1.0, index=ordered.index) if variant.startswith("attrs_") else
                        ordered.groupby("instrument_id", sort=False)["close"].pct_change(fill_method=None)).reindex(data.index)
                return data[["timestamp_utc", "instrument_id"]].assign(factor_value=vals)

        return _Probe(conn, f"c1_{market_case}_{variant}", start_d, end_d, stock_pool=pool, slot=slot, data_frequency=freq,
                      analysis_mode=mode, slot_execution_mode=req_mode,
                      data_bindings={} if market_case == "ashare_panel" else None, pit_enabled=(market_case != "declarative_immutable_bar"))

    try:
        f_nc, f_fail, f_unv = _make_factor("causal", causal_flag=False, req_mode="vectorized"), _make_factor("causal", req_mode="vectorized"), _make_factor("causal", req_mode="vectorized")
        f_fail._causal_gate_passed, f_unv._require_causal_verification = False, True
        has_fallback = supports_pit_replay_fallback(f_nc)
        assert has_fallback is (market_case != "ashare_panel")
        if not has_fallback:
            for item in (f_nc, f_fail, f_unv):
                with pytest.raises(RuntimeError, match="no pit_replay fallback"):
                    item.get_factor_values()
        else:
            for item in (f_nc, f_fail, f_unv):
                assert resolve_slot_execution_mode(item, FactorBase)[0] == "pit_replay"
            f_fail._require_causal_verification = True
            with pytest.raises(RuntimeError, match="rejected factor"):
                f_fail.get_factor_values()

        for bad_var in ("shift_neg1", "attrs_tamper", "attrs_replace"):
            g_bad = verify_factor_causality(_make_factor(bad_var), n_truncations=1, n_pit_samples=1, seed=7)
            assert g_bad.ok is False and g_bad.causal_passed is False and g_bad.status == "failed_rejected"
            if bad_var.startswith("attrs_"):
                assert g_bad.failure_reason == "lookahead_input_attrs_tampered"
        f_ok = _make_factor("causal")
        g_ok = verify_factor_causality(f_ok, n_truncations=1, n_pit_samples=1, seed=7)
        assert g_ok.ok is True and g_ok.causal_passed is True and g_ok.status == "passed"
        f_ok.get_factor_values(force_recalculate=True)
        if has_fallback:
            assert g_ok.resolved_mode == f_ok.last_slot_execution_mode
            assert g_ok.fast_path_allowed is (g_ok.resolved_mode in ("vectorized", "incremental"))
        else:
            assert g_ok.resolved_mode == "vectorized" and g_ok.fast_path_allowed is True
    finally:
        if conn is not None:
            conn.close()


def _us_dyn_slot(tmp_path: Path):
    try:
        from tests.test_causal_pit_perf import _build_us_dynamic_pit_slot
    except ImportError:
        from test_causal_pit_perf import _build_us_dynamic_pit_slot
    return _build_us_dynamic_pit_slot(tmp_path)


@pytest.mark.parametrize("tamper", [None, "item", "replace", "remove"])
def test_dynamic_bar_gate_report_and_coverage(tmp_path: Path, tamper: str | None) -> None:
    """Gate 1 regression (Blocker 1 & 2): gate report matches pit_replay scheduling and blocks attrs mutation/replacement."""
    slot, days = _us_dyn_slot(tmp_path)

    class Probe(FactorBase):
        CAUSAL_VECTORIZED = True
        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            if tamper == "item": data.attrs["raw_coverage_end_utc"] = pd.Timestamp("2099-01-01", tz="UTC")
            elif tamper == "replace": data.attrs = {**data.attrs, "raw_coverage_end_utc": pd.Timestamp("2099-01-01", tz="UTC")}
            elif tamper == "remove": data.attrs = {}
            return data[["timestamp_utc", "instrument_id"]].assign(factor_value=1.0)

    f = Probe(None, "review_probe", days[0], days[-1], stock_pool=["AAPL.XNAS", "NVDA.XNAS", "MSFT.XNAS"],
              slot=slot, data_frequency="1d", analysis_mode="cross_sectional", pit_enabled=True, cache_dir=None)
    result = verify_factor_causality(f, n_truncations=1, n_pit_samples=1, seed=7)
    if tamper:
        assert not result.ok and result.causal_passed is False and result.failure_reason == "lookahead_input_attrs_tampered"
    else:
        assert result.ok
        f.get_factor_values(force_recalculate=True)
        assert result.resolved_mode == f.last_slot_execution_mode == "pit_replay" and result.fast_path_allowed is False


def test_dynamic_panel_gate_respects_coverage_fallback(tmp_path: Path) -> None:
    """Gate 1 regression (Blocker 3): dynamic_pit panel gate enforces slot_replay coverage eligibility."""
    from dataclasses import replace
    slot, days = _us_dyn_slot(tmp_path)
    orig, calls = slot.bar_feed, []

    class Feed:
        has_historical_revision = uses_factor_adjusted_pricing = supports_raw_plus_dynamic_pit = True
        def __getattr__(self, name): return getattr(orig, name)
        def read_execution_bars(self, *a, **kw): return orig.read_execution_bars(*a, **kw)
        def read_raw_signal_bars(self, inst, freq, *, start_utc, end_utc, as_of_utc=None):
            df = orig.read_raw_signal_bars(inst, freq, start_utc=start_utc, end_utc=end_utc, as_of_utc=as_of_utc)
            df.attrs["raw_coverage_by_instrument"] = {i: (pd.Timestamp("2020-01-01T00:00Z"), pd.Timestamp(as_of_utc or end_utc)) for i in inst}
            return df
        def read_signal_bars(self, *a, **kw):
            calls.append(kw["as_of_utc"])
            return orig.read_signal_bars(*a, **kw)

    class Probe(FactorBase):
        CAUSAL_VECTORIZED = True
        def _get_raw_data_for_factor(self): return self._fetch_raw_data(["close", "volume"], table_name="price_data")
        def calculate_factor(self, d: pd.DataFrame) -> pd.DataFrame: return d.pivot(index="date", columns="code", values="close") * 0 + 1

    f = Probe(None, "nr", days[0], days[-1], stock_pool=["AAPL.XNAS", "NVDA.XNAS", "MSFT.XNAS"],
              slot=replace(slot, bar_feed=Feed()), data_frequency="1d", analysis_mode=None, cache_dir=None, pit_enabled=True)
    g = verify_factor_causality(f, n_truncations=1, n_pit_samples=1)
    assert (not g.ok or len(set(calls)) >= 2) and not any("KeyError" in c for c in g.checks_performed)


@pytest.fixture(scope="module")
def _us_5m_dyn_slot_mod(tmp_path_factory):
    from data_pipeline.loaders.market_bar_importer import import_market_bars
    from utils.market_db import init_market_db, load_market_db_profile_yaml

    work = tmp_path_factory.mktemp("us_5m_dyn_gate")
    db_path = work / "us_5m.duckdb"
    profile = replace(
        load_market_db_profile_yaml(REPO_ROOT / "config/markets/us_equity/database.yaml"),
        frequencies=("1d", "5min"),
        calendar_source="custom_sessions",
        calendar_id="us_5m_short",
        profile_hash="",
    )
    init_market_db(db_path, profile)
    day = "2026-03-02"
    cal = SessionCalendar("us_5m_short", day, day, custom_sessions=_US_5M_SESS_SPEC)
    sched = BarSchedule(cal, "5m", view="RTH", bucket_strategy="segment_anchored")
    pool = ["AAPL.XNAS", "MSFT.XNAS"]
    ts_list = list(sched.for_session(day).start_utc)
    rows = [
        {
            "timestamp_utc": ts, "instrument_id": sym, "frequency": "5min",
            "open": (100.0 + idx + j * 10.0) / (fv := 2.0 if idx >= 2 else 1.0),
            "high": (101.0 + idx + j * 10.0) / fv, "low": (99.0 + idx + j * 10.0) / fv,
            "close": (100.0 + idx + j * 10.0) / fv, "volume": 100.0 * fv, "factor": fv,
            "source": "syn", "data_version": "v1",
        }
        for j, sym in enumerate(pool) for idx, ts in enumerate(ts_list)
    ]
    meta = pd.DataFrame([
        {
            "instrument_id": s, "exchange": "XNAS", "asset_class": "equity",
            "calendar_id": "us_5m_short", "rth_reference_calendar": "XNYS",
            "custom_sessions": json.dumps(_US_5M_SESS_SPEC),
            "timezone": "America/New_York", "price_adjustment": "split_dividend_factor",
        }
        for s in pool
    ])
    with duckdb.connect(str(db_path)) as conn:
        import_market_bars(conn, pd.DataFrame(rows), meta)
        conn.execute(
            "CREATE VIEW us_5m_bars AS SELECT instrument_id, timestamp_utc, open, high, low, close, volume, factor FROM market_bars_5min"
        )
    slot = build_slot_from_config(
        replace(
            load_slot_config(REPO_ROOT / "examples/declarative_crypto/slot.yaml"),
            schema_version=1, slot_id="us_5m_gate",
            calendar=ProviderConfig("custom_sessions", {
                "calendar_id": "us_5m_short", "start": day, "end": day, "custom_sessions": _US_5M_SESS_SPEC,
            }),
            bar_feed=ProviderConfig("duckdb_table", {
                "path": str(db_path), "table": "us_5m_bars", "frequency": "5m", "timestamp_anchor": "bar_start",
                "source_timezone": "America/New_York", "volume_mode": "interval", "data_version": "v1",
                "column_mapping": {"timestamp_utc": "timestamp", **{k: k for k in ("instrument_id", "open", "high", "low", "close", "volume")}},
            }),
            universe=ProviderConfig("static", {"instruments": {s: {"asset_class": "equity", "currency": "USD"} for s in pool}}),
            aux_features=ProviderConfig("none"), microstructure=ProviderConfig("open"),
            execution_profile=ExecutionProfile("close", "close", 0, 0, "decimal", "endpoints_only", "cross_session"),
            market_domain="us_equity",
        ),
        base_dir=work,
    )
    return slot, day, pool


def test_contract_attrs_guard_accepts_unchanged_numpy_and_blocks_mutation_cb3(_us_5m_dyn_slot_mod) -> None:
    """CB-3 (I1): nested numpy/pandas contract attrs pass unchanged and still fail/restore on mutation."""
    from backtest_and_analysis.evaluation.causal_gate import _snapshot_contract_attrs, _verify_and_restore_attrs

    attrs = {
        "instrument_metadata": [{
            "instrument_id": "A", "custom": np.array([1, 2]),
            "custom_nan": np.array([1.0, np.nan]), "custom_str": np.array(["x", "y"]),
            "custom_struct": np.array([(1, "a")], dtype=[("i", "i4"), ("s", "U1")]),
            "custom_series": pd.Series([1.0, np.nan]),
        }]
    }
    snap = _snapshot_contract_attrs(attrs)
    assert not _verify_and_restore_attrs(snap, attrs)
    attrs["instrument_metadata"][0]["custom"][0] = 99
    assert _verify_and_restore_attrs(snap, attrs) and attrs["instrument_metadata"][0]["custom"].tolist() == [1, 2]

    slot, day, pool = _us_5m_dyn_slot_mod
    orig_u, orig_cal = slot.universe, slot.calendar

    class _NpCal(SessionCalendar):
        def for_instrument(self, rec): return orig_cal

    class _NpUniverse:
        has_historical_revision = supports_historical_revision = False
        def resolve_universe(self, *a, **kw): return orig_u.resolve_universe(*a, **kw)
        def instrument_spec(self, *a, **kw): return orig_u.instrument_spec(*a, **kw)
        def resolve_active_contract(self, *a, **kw): return orig_u.resolve_active_contract(*a, **kw)
        def __getattr__(self, name): return getattr(orig_u, name)
        def instrument_metadata(self, instruments):
            return pd.DataFrame([{
                "instrument_id": inst, "exchange": "XNAS", "asset_class": "equity",
                "calendar_id": "us_5m_short", "rth_reference_calendar": "XNYS",
                "timezone": "America/New_York", "price_adjustment": "split_dividend_factor",
                "contract_multiplier": 1.0, "expiry_date": None, "custom": np.array([1.0, 2.0]),
            } for inst in instruments])

    np_slot = replace(slot, calendar=_NpCal("us_5m_short", day, day, custom_sessions=_US_5M_SESS_SPEC), universe=_NpUniverse())

    class _NpMetaFactor(FactorBase):
        CAUSAL_VECTORIZED = True
        def __init__(self, *a, mutate: bool = False, **kw):
            self._mutate = mutate
            super().__init__(*a, **kw)
        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            if self._mutate: data.attrs["instrument_metadata"][0]["custom"][0] = 99.0
            return data[["timestamp_utc", "instrument_id"]].assign(factor_value=data["close"])

    kw = dict(stock_pool=pool, slot=np_slot, data_frequency="5m", analysis_mode="cross_sectional", session_view="RTH", pit_enabled=True)
    g_ok = verify_factor_causality(_NpMetaFactor(None, "np_ok", day, day, **kw), n_truncations=1, n_pit_samples=1, seed=7)
    assert g_ok.ok and g_ok.causal_passed
    g_bad = verify_factor_causality(_NpMetaFactor(None, "np_bad", day, day, mutate=True, **kw), n_truncations=1, n_pit_samples=1, seed=7)
    assert not g_bad.ok and g_bad.failure_reason == "lookahead_input_attrs_tampered"


@pytest.mark.parametrize("bar_grid", [True, False], ids=["bar_grid", "panel"])
def test_dynamic_pit_gate_blocks_scale_leak_even_when_pit_disabled_cb4(
    _us_5m_dyn_slot_mod, bar_grid: bool,
) -> None:
    """CB-4 (I7): dynamic_pit slot enforces global_factor_scale_probe even when pit_enabled=False."""
    slot, day, pool = _us_5m_dyn_slot_mod

    class _ScaleBadBar(FactorBase):
        CAUSAL_VECTORIZED = True
        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            return data[["timestamp_utc", "instrument_id"]].assign(factor_value=data["close"] * data["factor"])

    class _ScaleBadPanel(FactorBase):
        CAUSAL_VECTORIZED = True
        def _get_raw_data_for_factor(self) -> pd.DataFrame:
            return self._fetch_raw_data(["close", "factor"], table_name="price_data")
        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            return (data["close"] * data["factor"]).rename("v").to_frame().assign(
                date=data["date"], code=data["code"]
            ).pivot(index="date", columns="code", values="v")

    cls = _ScaleBadBar if bar_grid else _ScaleBadPanel
    f = cls(
        None, f"cb4_{bar_grid}", day, day, stock_pool=pool, slot=slot,
        data_frequency="5m", analysis_mode=("cross_sectional" if bar_grid else None),
        session_view="RTH", pit_enabled=False,
    )
    gate = verify_factor_causality(f, n_truncations=1, n_pit_samples=1, seed=7, on_failure="reject")
    assert not gate.ok and gate.failure_reason == "lookahead_global_factor_scale_mismatch"
    assert "global_factor_scale_probe" in gate.checks_performed


def test_dynamic_bar_gate_5m_respects_slot_factor_column_and_pit_as_of_cb5(_us_5m_dyn_slot_mod) -> None:
    """CB-5 (I1/I2/I7): 5m dynamic_pit bar_grid gate matches runtime pit_as_of, market_bars, and factor col."""
    slot, day, pool = _us_5m_dyn_slot_mod

    class _CheckContractBarFactor(FactorBase):
        CAUSAL_VECTORIZED = True
        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            assert data.attrs["pit_as_of"] > data["timestamp_utc"].max()
            assert self.market_bars.attrs.get("price_adjusted") is True
            df = data.sort_values(["instrument_id", "timestamp_utc"])
            return df[["timestamp_utc", "instrument_id"]].assign(
                factor_value=df.groupby("instrument_id")["close"].pct_change(fill_method=None)
            )

    f = _CheckContractBarFactor(
        None, "c_5m_cb5", day, day, stock_pool=pool, slot=slot,
        data_frequency="5m", analysis_mode="cross_sectional", session_view="RTH",
        pit_enabled=True, pit_factor_column="custom_adj",
    )
    assert f.get_factor_values(force_recalculate=True).shape[1] == 2
    gate = verify_factor_causality(f, n_truncations=1, n_pit_samples=1, seed=7, on_failure="reject")
    assert gate.ok and gate.causal_passed


def test_dynamic_panel_gate_5m_opening_bar_and_bar_keys_slice_cb6(_us_5m_dyn_slot_mod) -> None:
    """CB-6 (I1/I2): dynamic PIT panel gate uses signal_available_at and _BAR_KEYS slicing."""
    slot, day, pool = _us_5m_dyn_slot_mod

    class _OpeningBarPanelFactor(FactorBase):
        CAUSAL_VECTORIZED = True
        def _get_raw_data_for_factor(self) -> pd.DataFrame:
            return self._fetch_raw_data(["close", "factor"], table_name="price_data")
        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            df = data.sort_values(["code", "date"]).copy()
            df["val"] = np.where(df["date"] == df["date"].min(), df["close"], np.nan)
            return df.pivot(index="date", columns="code", values="val")

    f = _OpeningBarPanelFactor(
        None, "open_5m_cb6", day, day, stock_pool=pool, slot=slot,
        data_frequency="5m", analysis_mode=None, session_view="RTH", pit_enabled=True,
    )
    gate = verify_factor_causality(f, n_truncations=1, n_pit_samples=1, seed=7, on_failure="reject")
    assert gate.ok and "future_factor_probe" in gate.checks_performed

    orig_cal, orig_u = slot.calendar, slot.universe

    class _StaggeredCal(SessionCalendar):
        def __init__(self, extra: pd.Timedelta):
            super().__init__("us_5m_short", day, day, custom_sessions=_US_5M_SESS_SPEC)
            self._extra = extra
        @property
        def calendar_hash(self) -> str:
            return f"{super().calendar_hash}_{int(self._extra.total_seconds())}"
        def bar_grid(self, frequency, start, end, *, view="ETH", bucket_strategy="segment_anchored"):
            g = orig_cal.bar_grid(frequency, start, end, view=view, bucket_strategy=bucket_strategy)
            return g.assign(signal_available_at=g["timestamp_utc"] + pd.Timedelta(minutes=5) + self._extra)
        def for_instrument(self, rec):
            return _StaggeredCal(pd.Timedelta(minutes=10)) if rec["instrument_id"] == "MSFT.XNAS" else _StaggeredCal(pd.Timedelta(0))

    class _StaggeredUniverse:
        has_historical_revision = supports_historical_revision = False
        def resolve_universe(self, *a, **kw): return orig_u.resolve_universe(*a, **kw)
        def instrument_spec(self, *a, **kw): return orig_u.instrument_spec(*a, **kw)
        def resolve_active_contract(self, *a, **kw): return orig_u.resolve_active_contract(*a, **kw)
        def __getattr__(self, name): return getattr(orig_u, name)
        def instrument_metadata(self, instruments):
            return pd.DataFrame([{
                "instrument_id": inst, "exchange": "XNAS", "asset_class": "equity",
                "calendar_id": "us_5m_short", "rth_reference_calendar": "XNYS",
                "timezone": "America/New_York", "price_adjustment": "split_dividend_factor",
                "contract_multiplier": 1.0, "expiry_date": None,
            } for inst in instruments])

    staggered_slot = replace(slot, calendar=_StaggeredCal(pd.Timedelta(0)), universe=_StaggeredUniverse())

    class _StaggeredCheckPanel(_OpeningBarPanelFactor):
        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            if data.attrs.get("pit_as_of") == pd.Timestamp("2026-03-02 14:35:00+00:00"):
                assert set(data["code"].unique()) == {"AAPL.XNAS"}
            return super().calculate_factor(data)

    f_stag = _StaggeredCheckPanel(
        None, "stag_cb6", day, day, stock_pool=pool, slot=staggered_slot,
        data_frequency="5m", analysis_mode=None, session_view="RTH", pit_enabled=True,
    )
    g_stag = verify_factor_causality(f_stag, n_truncations=2, n_pit_samples=1, seed=7, on_failure="reject")
    assert g_stag.ok and "future_factor_probe" in g_stag.checks_performed


@pytest.mark.parametrize("kind", ["series", "frame"])
def test_contract_attrs_nested_pandas_object_mutation(kind: str) -> None:
    """Gate 1 B1 (I1): snapshot/verify/restore deep-isolates pandas object-dtype cells."""
    from backtest_and_analysis.evaluation.causal_gate import (
        _snapshot_contract_attrs,
        _verify_and_restore_attrs,
    )

    cell = {"nested": np.array([1, 2])}
    obj = pd.Series([cell], dtype=object) if kind == "series" else pd.DataFrame({"x": [cell]})
    attrs = {"instrument_metadata": [{"custom": obj}]}
    snap = _snapshot_contract_attrs(attrs)
    assert not _verify_and_restore_attrs(snap, attrs)
    cell["nested"][0] = 99
    assert _verify_and_restore_attrs(snap, attrs)
    restored = attrs["instrument_metadata"][0]["custom"]
    got = restored.iloc[0] if kind == "series" else restored.iloc[0, 0]
    assert got["nested"].tolist() == [1, 2]


def test_dynamic_gate_bar_and_grid_same_price_scale(_us_5m_dyn_slot_mod) -> None:
    """Gate 1 B2 (I1/I7): fixed-anchor and bfill probes keep data and market_bars on same scale."""
    slot, day, pool = _us_5m_dyn_slot_mod

    class Ratio(FactorBase):
        CAUSAL_VECTORIZED = True

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            keys = ["timestamp_utc", "instrument_id"]
            bars = self.market_bars.set_index(keys)["close"]
            ratio = data.set_index(keys)["close"].div(bars)
            return ratio.rename("factor_value").reset_index()

    f = Ratio(
        None, "ratio", day, day, stock_pool=pool, slot=slot,
        data_frequency="5m", analysis_mode="cross_sectional", session_view="RTH", pit_enabled=True,
    )
    np.testing.assert_allclose(f.get_factor_values(force_recalculate=True).to_numpy(), np.ones((4, 2)), rtol=0, atol=1e-12)
    gate = verify_factor_causality(f, n_truncations=2, n_pit_samples=1, seed=7, on_failure="reject")
    assert gate.ok and gate.causal_passed


@pytest.mark.parametrize("kind", ["nested_array", "structured", "tuple_index"])
def test_contract_snapshot_preserves_object_shape(kind: str) -> None:
    """Gate 1 B3 (I1): snapshot/verify preserves nested object ndarray, structured object dtype, and tuple Index."""
    from backtest_and_analysis.evaluation.causal_gate import (
        _snapshot_contract_attrs,
        _verify_and_restore_attrs,
    )

    if kind == "nested_array":
        obj = np.empty(2, dtype=object)
        obj[0], obj[1] = np.array([1, 2]), np.array([3, 4])
    elif kind == "structured":
        obj = np.empty(1, dtype=[("num", "i4"), ("payload", object)])
        obj["num"] = 1
        obj["payload"][0] = {"x": [1, 2]}
    else:
        obj = pd.Index([("A", 1), ("B", 2)], tupleize_cols=False, name="pair")
    attrs = {"instrument_metadata": [{"custom": obj}]}
    snap = _snapshot_contract_attrs(attrs)
    cloned = snap["instrument_metadata"][0]["custom"]
    assert type(cloned) is type(obj) and cloned.dtype == obj.dtype
    assert not _verify_and_restore_attrs(snap, attrs)
    assert attrs["instrument_metadata"][0]["custom"] is obj


@pytest.mark.parametrize("mutation", ["none", "series_attrs", "frame_attrs", "series_name"])
def test_nested_pandas_attrs_mutation_is_rejected(mutation: str) -> None:
    """R2-B1 (I1): nested Series/DataFrame attrs and Series.name mutations are rejected and restored."""

    class _NestedPandasAttrsFactor(FactorBase):
        CAUSAL_VECTORIZED = True

        def _get_raw_data_for_factor(self) -> pd.DataFrame:
            d = pd.DataFrame(
                dict(date=pd.date_range("2026-01-05", periods=5), code="000001.XSHE", close=[10.0, 11.0, 12.0, 13.0, 14.0])
            )
            s = pd.Series([1.0, 2.0], name="orig_series")
            s.attrs["units"] = "USD"
            meta_df = pd.DataFrame({"val": [1.0, 2.0]})
            meta_df.attrs["units"] = "USD"
            d.attrs["instrument_metadata"] = [{"custom": s, "custom_df": meta_df}]
            return d

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            self.seen_data = data
            meta = data.attrs["instrument_metadata"][0]
            if mutation == "series_attrs":
                meta["custom"].attrs["units"] = "EUR"
            elif mutation == "frame_attrs":
                meta["custom_df"].attrs["units"] = "EUR"
            elif mutation == "series_name":
                meta["custom"].name = "tampered"
            return data.pivot(index="date", columns="code", values="close")

    f = _NestedPandasAttrsFactor(
        None, f"nested_attrs_{mutation}", "2026-01-05", "2026-01-09",
        stock_pool=["000001.XSHE"], data_bindings={}, pit_enabled=False,
    )
    try:
        g = verify_factor_causality(f, n_truncations=2, n_pit_samples=1, apply_to_factor=False, on_failure="reject")
        meta_after = f.seen_data.attrs["instrument_metadata"][0]
        assert meta_after["custom"].attrs == {"units": "USD"}
        assert meta_after["custom"].name == "orig_series"
        assert meta_after["custom_df"].attrs == {"units": "USD"}
    finally:
        f.close()
    if mutation == "none":
        assert g.ok and g.causal_passed
    else:
        assert not g.ok and g.failure_reason == "lookahead_input_attrs_tampered"


@pytest.fixture(scope="module")
def _causal_gate_benchmark_fixtures(tmp_path_factory: pytest.TempPathFactory) -> dict[str, object]:
    """Shared deterministic daily, delayed-slot, and 2-session 5m bar fixtures for the 8-leak benchmark."""
    from data_pipeline.loaders.market_bar_importer import import_market_bars
    from market_db_samples import market_profile
    from utils.market_db.storage import _create_profile_table

    root = tmp_path_factory.mktemp("causal_gate_bench")
    dates = pd.bdate_range("2024-01-02", periods=8)
    stocks = [f"{600000 + i:06d}.XSHG" for i in range(4)]
    split_rows, const_rows = [], []
    for s_idx, code in enumerate(stocks):
        for d_idx, d in enumerate(dates):
            f = 1.0 if d_idx < 4 else (1.5 + 0.25 * (s_idx % 3))
            px = 15.0 + s_idx * 2.5 + 0.3 * d_idx + 0.5 * np.sin(d_idx + s_idx)
            split_rows.append((code, d, px / f, f))
            const_rows.append((code, d, px, 1.0))

    slot_1d = _build_minute_declarative_slot(
        root / "slot_delayed", days=("2026-01-05", "2026-01-09"), frequency="1d", with_gaps_and_nans=False,
    )

    class _SlotCloseVec(FactorBase):
        CAUSAL_VECTORIZED = True

        def calculate_factor(self, d: pd.DataFrame) -> pd.DataFrame:
            return d[["timestamp_utc", "instrument_id"]].assign(factor_value=d["close"])

    clk = _SlotCloseVec(
        None, "dl_ref", "2026-01-05", "2026-01-09",
        stock_pool=["BTC-USD", "ETH-USD"], slot=slot_1d, data_frequency="1d", analysis_mode="time_series",
    )._slot_clock()
    first_ts = clk["timestamp_utc"].iloc[0]
    release_ts = clk["signal_available_at"].loc[clk["signal_available_at"] > first_ts].iloc[1]
    orig_read = slot_1d.bar_feed.read_signal_bars

    class _DelayedBarFeed:
        has_historical_revision = False
        supports_historical_revision = False

        def __getattr__(self, name: str):
            return getattr(slot_1d.bar_feed, name)

        def read_execution_bars(self, *args, **kwargs):
            return slot_1d.bar_feed.read_execution_bars(*args, **kwargs)

        def read_signal_bars(self, *args, **kwargs):
            frame = orig_read(*args, **kwargs)
            if pd.Timestamp(kwargs["as_of_utc"]) < release_ts:
                return frame.loc[frame["timestamp_utc"] != first_ts]
            return frame

    delayed_slot = replace(slot_1d, bar_feed=_DelayedBarFeed())

    custom_5m = {
        "timezone": "Asia/Shanghai",
        "dates": ["2024-01-02", "2024-01-03"],
        "segments": [{"open": "09:30", "close": "09:50"}],
    }
    cal_5m = SessionCalendar(
        "SYNTH_5M_2SESS", "2024-01-02", "2024-01-03",
        custom_sessions=custom_5m,
    )
    grid_5m = cal_5m.bar_grid("5min", "2024-01-02", "2024-01-03")
    bar_stocks = ["000001.XSHE", "000002.XSHE"]
    bar_rows = []
    for s_idx, code in enumerate(bar_stocks):
        for b_idx, row in enumerate(grid_5m.itertuples(index=False)):
            f_val = 1.0 if row.session_id == "2024-01-02" else 2.0
            px = (100.0 + 5.0 * s_idx + b_idx) / f_val
            bar_rows.append(dict(
                timestamp_utc=row.timestamp_utc, instrument_id=code, frequency="5min",
                open=px, high=px, low=px, close=px, volume=100.0 * f_val,
                source="SYNTHETIC", data_version="v1", factor=f_val,
            ))
    meta_5m = pd.DataFrame([
        dict(
            instrument_id=code, asset_class="equity", exchange="XSHE", timezone="Asia/Shanghai",
            contract_expiry=None, price_adjustment="split_dividend_factor", point_value=1.0,
            calendar_id="SYNTH_5M_2SESS", rth_reference_calendar="SYNTH_5M_2SESS",
            custom_sessions=json.dumps(custom_5m),
        )
        for code in bar_stocks
    ])
    profile_5m = market_profile(
        "us_equity",
        market_domain="custom:synth_5m",
        db_id="synth_5m",
        calendar_id="SYNTH_5M_2SESS",
        calendar_source="custom_sessions",
        calendar_coverage="2024-01-01..2024-01-05",
        timezone="Asia/Shanghai",
        exchanges=("XSHE",),
        exchange_aliases={},
        instrument_id_pattern=r"^00000[12]\.XSHE$",
        frequencies=("5min",),
        allowed_slot_providers=("duckdb_table", "jq_ashare_local"),
    )
    db_5m = root / "bench_5m.duckdb"
    with duckdb.connect(str(db_5m)) as conn:
        _create_profile_table(conn, profile_5m)
        import_market_bars(conn, pd.DataFrame(bar_rows), meta_5m, legacy_compatibility=False)

    return {
        "split_raw": pd.DataFrame(split_rows, columns=["code", "date", "close", "factor"]),
        "const_raw": pd.DataFrame(const_rows, columns=["code", "date", "close", "factor"]),
        "stocks": stocks,
        "start_s": dates[0].strftime("%Y-%m-%d"),
        "end_s": dates[-1].strftime("%Y-%m-%d"),
        "delayed_slot": delayed_slot,
        "cal_5m": cal_5m,
        "db_5m": db_5m,
        "bar_stocks": bar_stocks,
    }


@pytest.mark.parametrize(
    ("case_id", "expect_leak"),
    [
        ("leak_1_future_row", True),
        ("leak_2_shift_neg", True),
        ("leak_3_center_rolling", True),
        ("leak_4_full_sample_zscore", True),
        ("leak_5_bfill_dense", True),
        ("leak_6_future_cs_neutralize", True),
        ("leak_7a_const_factor_inline_pit", True),
        ("leak_7b_future_factor_end_leak", True),
        ("leak_7c_pseudo_pit_close_factor", True),
        ("leak_7d_slot_delayed_release", True),
        ("leak_8a_bar_cross_session_shift", True),
        ("leak_8b_bar_raw_coverage_end", True),
        ("leak_8c_bar_market_bars_anchor", True),
        ("ctrl_daily_causal_vec", False),
        ("ctrl_daily_pit_i7", False),
        ("ctrl_daily_pit_non_i7", False),
        ("ctrl_5m_bar_causal", False),
        ("ctrl_prepared_chunk_spec", False),
    ],
)
def test_causal_gate_eight_leak_families_and_controls_i1(
    _causal_gate_benchmark_fixtures: dict[str, object], case_id: str, expect_leak: bool,
) -> None:
    """(I1/I7): 8 leak families are rejected and 5 non-leak controls pass under verify_factor_causality."""
    from utils.pit import apply_pit_adjustment

    fx = _causal_gate_benchmark_fixtures
    split_raw: pd.DataFrame = fx["split_raw"]  # type: ignore[assignment]
    const_raw: pd.DataFrame = fx["const_raw"]  # type: ignore[assignment]
    stocks: list[str] = fx["stocks"]  # type: ignore[assignment]
    start_s: str = fx["start_s"]  # type: ignore[assignment]
    end_s: str = fx["end_s"]  # type: ignore[assignment]

    def _make_daily(raw_df: pd.DataFrame, calc_fn, *, pit_enabled: bool = True, chunk_spec_fn=None) -> FactorBase:
        attrs = {
            "CAUSAL_VECTORIZED": True,
            "_get_raw_data_for_factor": lambda self: raw_df.copy(),
            "calculate_factor": calc_fn,
        }
        if chunk_spec_fn is not None:
            attrs["_get_prepared_stock_chunk_spec"] = chunk_spec_fn
        cls = type(f"_Bench_{case_id}", (FactorBase,), attrs)
        return cls(None, case_id, start_s, end_s, stock_pool=stocks, data_bindings={}, pit_enabled=pit_enabled)

    conn_5m = None
    if case_id == "leak_1_future_row":
        factor = _make_daily(split_raw, lambda s, d: (w := d.pivot(index="date", columns="code", values="close").sort_index()) / w.iloc[-1])
    elif case_id == "leak_2_shift_neg":
        factor = _make_daily(split_raw, lambda s, d: d.pivot(index="date", columns="code", values="close").sort_index().shift(-1))
    elif case_id == "leak_3_center_rolling":
        factor = _make_daily(split_raw, lambda s, d: d.pivot(index="date", columns="code", values="close").sort_index().rolling(3, min_periods=1, center=True).mean())
    elif case_id == "leak_4_full_sample_zscore":
        factor = _make_daily(split_raw, lambda s, d: (w := d.pivot(index="date", columns="code", values="close").sort_index()).sub(w.mean(axis=0)).div(w.std(axis=0)))
    elif case_id == "leak_5_bfill_dense":
        factor = _make_daily(split_raw, lambda s, d: d.pivot(index="date", columns="code", values="close").sort_index().bfill())
    elif case_id == "leak_6_future_cs_neutralize":
        factor = _make_daily(split_raw, lambda s, d: (w := d.pivot(index="date", columns="code", values="close").sort_index()).sub(w.iloc[-1] - w.iloc[-1].mean(), axis=1))
    elif case_id == "leak_7a_const_factor_inline_pit":
        factor = _make_daily(const_raw, lambda s, d: apply_pit_adjustment(d).pivot(index="date", columns="code", values="close").sort_index(), pit_enabled=False)
    elif case_id == "leak_7b_future_factor_end_leak":
        def _calc_7b(s, d: pd.DataFrame) -> pd.DataFrame:
            ordered = d.sort_values(["code", "date"])
            f_end = ordered.groupby("code", sort=False)["factor"].transform("last")
            return ordered.assign(val=ordered["close"] * (ordered["factor"] / f_end)).pivot(
                index="date", columns="code", values="val",
            ).sort_index()
        factor = _make_daily(const_raw, _calc_7b, pit_enabled=False)
    elif case_id == "leak_7c_pseudo_pit_close_factor":
        factor = _make_daily(split_raw, lambda s, d: d.pivot(index="date", columns="code", values="close").sort_index() * d.pivot(index="date", columns="code", values="factor").sort_index(), pit_enabled=True)
    elif case_id == "leak_7d_slot_delayed_release":
        class _DelayedCloseVec(FactorBase):
            CAUSAL_VECTORIZED = True

            def calculate_factor(self, d: pd.DataFrame) -> pd.DataFrame:
                return d[["timestamp_utc", "instrument_id"]].assign(factor_value=d["close"])

        factor = _DelayedCloseVec(
            None, case_id, "2026-01-05", "2026-01-09",
            stock_pool=["BTC-USD", "ETH-USD"], slot=fx["delayed_slot"],
            data_frequency="1d", analysis_mode="time_series",
        )
    elif case_id.startswith(("leak_8", "ctrl_5m")):
        conn_5m = duckdb.connect(str(fx["db_5m"]), read_only=True)
        if case_id == "leak_8a_bar_cross_session_shift":
            def _calc_bar(self, data: pd.DataFrame) -> pd.DataFrame:
                ordered = data.sort_values(["instrument_id", "timestamp_utc"])
                vals = ordered.groupby("instrument_id", sort=False)["close"].shift(-1)
                return ordered[["timestamp_utc", "instrument_id"]].assign(factor_value=vals.reindex(data.index))
        elif case_id == "leak_8b_bar_raw_coverage_end":
            def _calc_bar(self, data: pd.DataFrame) -> pd.DataFrame:
                cov_end = self.market_bars.attrs["raw_coverage_end_utc"]
                return data[["timestamp_utc", "instrument_id"]].assign(factor_value=float(cov_end.value))
        elif case_id == "leak_8c_bar_market_bars_anchor":
            def _calc_bar(self, data: pd.DataFrame) -> pd.DataFrame:
                return data[["timestamp_utc", "instrument_id"]].assign(
                    factor_value=data["close"] / float(self.market_bars["close"].iloc[-1]),
                )
        else:
            def _calc_bar(self, data: pd.DataFrame) -> pd.DataFrame:
                return data[["timestamp_utc", "instrument_id"]].assign(
                    factor_value=self.session_rolling(data, "close", 2, min_periods=1, within_session=False),
                )

        cls_5m = type(f"_Bench_{case_id}", (FactorBase,), {"CAUSAL_VECTORIZED": True, "calculate_factor": _calc_bar})
        factor = cls_5m(
            conn_5m, case_id, "2024-01-02", "2024-01-03",
            stock_pool=fx["bar_stocks"], data_frequency="5m", analysis_mode="time_series",
            data_version="v1", session_calendar=fx["cal_5m"], pit_enabled=True,
        )
    elif case_id == "ctrl_daily_causal_vec":
        factor = _make_daily(split_raw, lambda s, d: d.pivot(index="date", columns="code", values="close").sort_index().rolling(2, min_periods=1).mean(), pit_enabled=False)
    elif case_id == "ctrl_daily_pit_i7":
        factor = _make_daily(split_raw, lambda s, d: d.pivot(index="date", columns="code", values="close").sort_index().pct_change(fill_method=None), pit_enabled=True)
    elif case_id == "ctrl_daily_pit_non_i7":
        factor = _make_daily(split_raw, lambda s, d: d.pivot(index="date", columns="code", values="close").sort_index(), pit_enabled=True)
    else:
        factor = _make_daily(
            split_raw,
            lambda s, d: d.pivot(index="date", columns="code", values="close").sort_index().rolling(2, min_periods=1).mean(),
            pit_enabled=True,
            chunk_spec_fn=lambda s: (
                lambda d: d[["date", "code", "close"]],
                lambda p: p.pivot(index="date", columns="code", values="close").sort_index().rolling(2, min_periods=1).mean(),
                "ctrl_chunk",
                0,
            ),
        )

    try:
        gate = verify_factor_causality(factor, n_truncations=2, n_pit_samples=4, seed=42, on_failure="reject")
        validate_causal_gate_evidence(gate.to_dict())
        if expect_leak:
            assert not gate.ok and gate.causal_passed is False and gate.status == "failed_rejected"
            assert gate.failure_reason is not None and gate.failure_reason.startswith("lookahead_")
        else:
            assert gate.ok and gate.causal_passed is True and gate.status == "passed"
    finally:
        factor.close()
        if conn_5m is not None:
            conn_5m.close()


@pytest.mark.parametrize(("variant", "expect_ok"), [("legit_std_rank", True), ("pseudo_pit_close_factor", False)])
def test_causal_gate_power_of_two_scale_probe_no_ulp_rank_flip_ce8(variant: str, expect_ok: bool) -> None:
    """CE-8 (I7, Step-0 P-02): power-of-2 scale probe avoids 1-ULP rank-tie flips while catching pseudo-PIT."""
    dates, stocks = pd.bdate_range("2024-01-02", periods=10), ["000001.XSHE", "000002.XSHE"]
    raw = pd.DataFrame([
        (s, d, (12.345 + 0.17 * di + 0.03 * np.sin(di)) / (fv := (1.0 if di < 5 else 0.9)), 1000.0 * fv, fv)
        for s in stocks for di, d in enumerate(dates)
    ], columns=["code", "date", "close", "volume", "factor"])

    class _P02Factor(FactorBase):
        CAUSAL_VECTORIZED = True
        def _get_raw_data_for_factor(self): return raw.copy()
        def calculate_factor(self, data):
            c = data.pivot(index="date", columns="code", values="close").sort_index()
            return c * data.pivot(index="date", columns="code", values="factor").sort_index() if variant == "pseudo_pit_close_factor" else c.rolling(3).std(ddof=0).rank(axis=1, method="average", pct=True)

    gate = verify_factor_causality(fac := _P02Factor(None, variant, str(dates[0].date()), str(dates[-1].date()), stock_pool=stocks, data_bindings={}, pit_enabled=True), n_truncations=2, n_pit_samples=4, seed=42)
    validate_causal_gate_evidence(gate.to_dict())
    assert gate.schema_version == "causal_fast_path_gate.v2" and (gate.ok, gate.causal_passed) == (expect_ok, expect_ok)
    assert gate.price_scale_invariant is (False if expect_ok else None)
    assert fac._causal_gate_price_scale_invariant is gate.price_scale_invariant
    if not expect_ok:
        assert gate.failure_reason == "lookahead_global_factor_scale_mismatch"


@pytest.mark.parametrize(("variant", "expect_ok"), [
    ("undeclared_5m_to_daily_causal", True), ("undeclared_5m_to_daily_cross_session_leak", False),
    ("true_5m_intraday_causal", True), ("true_5m_intraday_shift_leak", False),
])
def test_causal_gate_undeclared_5m_to_daily_alignment_ce9(variant: str, expect_ok: bool) -> None:
    """CE-9 (I1/I2, Step-0 P-04): align 5m->daily on session boundaries without exempting leaks or true-5m."""
    from calendar_test_support import synthetic_calendar

    ds, stocks, mins = pd.bdate_range("2026-01-02", periods=4), ["000001.XSHE", "000002.XSHE"], [575, 580, 585, 690]
    raw = pd.DataFrame([(d + pd.Timedelta(minutes=m), s, 10.0 + i + j + 0.1 * k, 1.0)
                        for i, d in enumerate(ds) for j, s in enumerate(stocks) for k, m in enumerate(mins)], columns=["date", "code", "close", "factor"])

    class _P04Factor(FactorBase):
        CAUSAL_VECTORIZED = True
        def _get_raw_data_for_factor(self): return raw.copy()
        def calculate_factor(self, data):
            if variant.startswith("true_5m_"):
                w = data.pivot(index="date", columns="code", values="close").sort_index()
                return w.shift(-1) if variant == "true_5m_intraday_shift_leak" else w.pct_change(fill_method=None)
            daily = data.assign(_day=pd.to_datetime(data["date"]).dt.normalize()).groupby(["_day", "code"], as_index=False)["close"].mean().pivot(index="_day", columns="code", values="close").sort_index()
            daily.index.name = "date"
            return daily.shift(-1) if variant == "undeclared_5m_to_daily_cross_session_leak" else daily

    fac = _P04Factor(None, variant, str(ds[0].date()), str(ds[-1].date()), stock_pool=stocks, data_frequency="5m",
                     data_bindings={}, pit_enabled=True, session_calendar=synthetic_calendar("2026-01-01", "2026-01-31"))
    gate = verify_factor_causality(fac, n_truncations=2, n_pit_samples=4, seed=42)
    validate_causal_gate_evidence(gate.to_dict())
    assert gate.schema_version == "causal_fast_path_gate.v2" and (gate.ok, gate.causal_passed) == (expect_ok, expect_ok)
    assert bool(gate.truncation_cutoffs) and all(pd.Timestamp(ts) == pd.Timestamp(ts).normalize() for ts in gate.truncation_cutoffs) is variant.startswith("undeclared_5m_to_daily_")
    if variant == "undeclared_5m_to_daily_causal":
        assert {"random_time_truncation", "future_factor_probe", "global_factor_scale_probe", "bfill_nan_probe"} <= set(gate.checks_performed)
    if not expect_ok:
        assert gate.failure_reason == "lookahead_truncation_mismatch"


def test_causal_gate_hot_path_comparison_helpers_i1() -> None:
    """wide/long compare parity (NaN/±inf/ndarray attrs/samples), ravel(F), and unified _active_probe_tau."""
    from backtest_and_analysis.evaluation.causal_gate import _active_probe_tau, _compare_long_values, _compare_wide_panels, _wide_panel_to_long

    dates = pd.bdate_range("2026-01-05", periods=3)
    exp_w = pd.DataFrame([[np.nan, np.inf], [1.0, -np.inf], [2.0, 3.0]], index=dates, columns=["A", "B"])
    act_w = pd.DataFrame([[np.nan, np.inf], [1.0, np.inf], [2.5, np.nan]], index=dates, columns=["A", "B"])
    exp_l, act_l = _wide_panel_to_long(exp_w), _wide_panel_to_long(act_w)
    exp_l.attrs["instrument_metadata"], act_l.attrs["instrument_metadata"] = [{"custom": np.array([1, 2])}], [{"custom": np.array([3, 4])}]
    wp = _compare_wide_panels(act_w, exp_w, cutoff_label="c", check_type="t", rtol=1e-10, atol=1e-12)
    lp = _compare_long_values(act_l, exp_l, keys=["date", "instrument_id"], cutoff_label="c", check_type="t", rtol=1e-10, atol=1e-12)
    assert wp == lp and wp[:3] == (False, 0.5, 1)
    assert _active_probe_tau(exp_w, None, list(dates[:2])) == _active_probe_tau(exp_l, "date", list(dates[:2])) == dates[1]


def test_future_probe_keeps_independent_prefix_i1() -> None:
    """B1 (I1): future_factor_probe compares against an independent probe_tau prefix."""
    dates = pd.bdate_range("2024-01-02", periods=7)
    # Match close[-2] == close[-1] so the single tail truncation cutoff passes and future_factor_probe is exercised.
    raw = pd.DataFrame({"date": dates, "code": "000001.XSHE", "close": [10., 11., 12., 13., 14., 15., 15.], "factor": 1.})

    class _Lead(FactorBase):
        CAUSAL_VECTORIZED = True
        def _get_raw_data_for_factor(self): return raw.copy()
        def calculate_factor(self, data):
            c = data.pivot(index="date", columns="code", values="close").sort_index()
            if c.isna().any().any():
                raise ValueError("missing close")
            return c.shift(-1).fillna(c)

    g = verify_factor_causality(_Lead(None, "lead", "2024-01-02", "2024-01-10", stock_pool=["000001.XSHE"], data_bindings={}, pit_enabled=False), n_truncations=1, seed=42)
    assert not g.ok and g.failure_reason == "lookahead_future_factor_probe_mismatch"


@pytest.mark.parametrize("bar_grid", [True, False], ids=["dynamic_bar", "dynamic_slot_panel"])
def test_dynamic_pit_bar_and_slot_panel_o1_call_complexity_ce7b(tmp_path: Path, bar_grid: bool) -> None:
    """CE-7b: Dynamic-PIT Bar & Clock-Driven Slot Panel keep calculate_factor calls O(1) across T."""
    counts: dict[int, int] = {}
    for n_days in (2, 6):
        slot, start, end, pool = _make_dyn_5m_gate_slot(tmp_path / f"d{n_days}", n_days=n_days)
        calls = 0

        class _CountingDynFactor(FactorBase):
            CAUSAL_VECTORIZED = True

            def _get_raw_data_for_factor(self) -> pd.DataFrame:
                return self._fetch_raw_data(["close", "factor"], table_name="price_data")

            def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
                nonlocal calls
                calls += 1
                if bar_grid:
                    df = data.sort_values(["instrument_id", "timestamp_utc"])
                    return df[["timestamp_utc", "instrument_id"]].assign(
                        factor_value=df.groupby("instrument_id", sort=False)["close"].pct_change(fill_method=None)
                    )
                return data.pivot(index="date", columns="code", values="close").sort_index().pct_change(fill_method=None)

        fac = _CountingDynFactor(
            None, f"ce7b_{bar_grid}_{n_days}", start, end, stock_pool=pool, slot=slot,
            data_frequency="5m", analysis_mode=("cross_sectional" if bar_grid else None),
            session_view="RTH", pit_enabled=True,
        )
        gate = verify_factor_causality(fac, n_truncations=3, n_pit_samples=5, seed=42, on_failure="reject")
        assert gate.ok and gate.causal_passed and gate.schema_version == "causal_fast_path_gate.v2"
        assert gate.price_scale_invariant is True and fac._causal_gate_price_scale_invariant is True
        validate_causal_gate_evidence(gate.to_dict())
        counts[n_days] = calls
    assert counts[2] == counts[6] and counts[2] <= 20


@pytest.mark.parametrize("bar_grid", [True, False], ids=["dynamic_bar", "dynamic_slot_panel"])
@pytest.mark.parametrize("case_id", ["ce2_latch", "ce4_cond_pseudo_pit", "legit_causal_i7"])
def test_dynamic_pit_bar_and_slot_panel_adversarial_probes_ce2_ce4(
    tmp_path: Path, bar_grid: bool, case_id: str,
) -> None:
    """CE-2/CE-4 (I1/I7): catch monotonic latch and conditional pit_as_of pseudo-PIT on Bar & Slot Panel."""
    slot, start, end, pool = _make_dyn_5m_gate_slot(tmp_path / case_id, n_days=2, const_factor=(case_id == "ce4_cond_pseudo_pit"))
    t_col, s_col = ("timestamp_utc", "instrument_id") if bar_grid else ("date", "code")

    class _ProbeDynFactor(FactorBase):
        CAUSAL_VECTORIZED = True

        def _get_raw_data_for_factor(self) -> pd.DataFrame:
            return self._fetch_raw_data(["close", "factor"], table_name="price_data")

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            if case_id == "ce2_latch":
                cur = pd.to_datetime(data[t_col]).max()
                self._max_t = max(getattr(self, "_max_t", cur), cur)
                val = pd.Series(float(self._max_t.value), index=data.index)
            elif case_id == "ce4_cond_pseudo_pit":
                as_of = data.attrs.get("pit_as_of")
                is_interior = as_of is not None and pd.Timestamp(as_of) != self._term_cutoff
                val = data["close"] * data["factor"] if is_interior else data["close"]
            else:
                ordered = data.sort_values([s_col, t_col])
                val = ordered.groupby(s_col, sort=False)["close"].pct_change(fill_method=None).reindex(data.index)
            if bar_grid:
                return data[["timestamp_utc", "instrument_id"]].assign(factor_value=val)
            return data.assign(_v=val).pivot(index="date", columns="code", values="_v").sort_index()

    fac = _ProbeDynFactor(
        None, f"probe_{bar_grid}_{case_id}", start, end, stock_pool=pool, slot=slot,
        data_frequency="5m", analysis_mode=("cross_sectional" if bar_grid else None),
        session_view="RTH", pit_enabled=True,
    )
    fac._term_cutoff = pd.Timestamp(fac._slot_clock()["signal_available_at"].max())
    gate = verify_factor_causality(fac, n_truncations=2, n_pit_samples=4, seed=42, on_failure="reject")
    validate_causal_gate_evidence(gate.to_dict())
    expected = {
        "legit_causal_i7": (True, None),
        "ce2_latch": (False, "lookahead_truncation_mismatch"),
        "ce4_cond_pseudo_pit": (False, "lookahead_global_factor_scale_mismatch"),
    }[case_id]
    assert (gate.ok, gate.failure_reason) == expected
    assert gate.price_scale_invariant is (True if case_id == "legit_causal_i7" else None)


def test_dynamic_slot_future_ratio_i1(tmp_path: Path) -> None:
    """Gate 1 B1 (I1): Slot future_factor_probe sees full clock so future factor ratio leaks are caught."""
    slot, start, end, pool = _make_dyn_5m_gate_slot(tmp_path, n_days=6, const_factor=True)

    class _FutureRatioPanel(FactorBase):
        CAUSAL_VECTORIZED = True

        def _get_raw_data_for_factor(self) -> pd.DataFrame:
            return self._fetch_raw_data(["close", "factor"], table_name="price_data")

        def calculate_factor(self, x: pd.DataFrame) -> pd.DataFrame:
            y = x.sort_values(["code", "date"])
            g = y.groupby("code").factor
            return y.assign(v=g.transform("last") / g.transform("first")).pivot(index="date", columns="code", values="v")

    f = _FutureRatioPanel(
        None, "ratio", start, end, stock_pool=pool, slot=slot,
        data_frequency="5m", session_view="RTH", pit_enabled=True,
    )
    r = verify_factor_causality(f, n_truncations=3, n_pit_samples=5, seed=42, on_failure="reject")
    assert not r.ok and r.failure_reason == "lookahead_future_factor_probe_mismatch"


@pytest.mark.parametrize("bar_grid", [True, False], ids=["dynamic_bar", "dynamic_slot_panel"])
def test_dynamic_pit_reports_executed_samples(tmp_path: Path, bar_grid: bool) -> None:
    """Gate 1 B3: pit_sample_cutoffs matches the exact interior anchors executed by scale probe."""
    slot, start, end, pool = _make_dyn_5m_gate_slot(tmp_path, n_days=6)

    class _SampleObserver(FactorBase):
        CAUSAL_VECTORIZED = True

        def _get_raw_data_for_factor(self) -> pd.DataFrame:
            return self._fetch_raw_data(["close", "factor"], table_name="price_data")

        def calculate_factor(self, x: pd.DataFrame) -> pd.DataFrame:
            ts = pd.Timestamp(x.attrs.get("pit_as_of"))
            if ts < self.terminal and ((x.factor < 1) | (x.factor > 2)).any():
                self.sampled.add(ts)
            t, s = ("timestamp_utc", "instrument_id") if bar_grid else ("date", "code")
            y = x.sort_values([s, t])
            y = y[[t, s]].assign(factor_value=y.groupby(s).close.pct_change(fill_method=None))
            return y if bar_grid else y.pivot(index=t, columns=s, values="factor_value")

    f = _SampleObserver(
        None, "samples", start, end, stock_pool=pool, slot=slot,
        data_frequency="5m", analysis_mode="cross_sectional" if bar_grid else None,
        session_view="RTH", pit_enabled=True,
    )
    f.sampled = set()
    f.terminal = pd.Timestamp(f._slot_clock()["signal_available_at"].max())
    r = verify_factor_causality(f, n_truncations=3, n_pit_samples=5, seed=42)
    assert r.ok and f.sampled
    assert set(map(pd.Timestamp, r.pit_sample_cutoffs)) == f.sampled
    assert r.adjustment_policy == "dynamic_pit"
    assert [c["cutoff"] for c in r.effective_pit_comparisons] == list(r.pit_sample_cutoffs)
    assert any(c["completed"] and c["valid_finite_count"] > 0 for c in r.effective_pit_comparisons)


@pytest.mark.parametrize("with_chunk_spec", [False, True], ids=["panel_pit", "prepared_chunk_pit"])
@pytest.mark.parametrize("budget", [3, 5])
def test_panel_pit_and_prepared_chunk_o1_call_complexity_ce7p(with_chunk_spec: bool, budget: int) -> None:
    """CE-7p: Panel PIT and prepared_chunk_spec keep calculate_factor/prepare calls O(1) across T."""
    stocks = ["000001.XSHE", "000002.XSHE", "000003.XSHE", "000004.XSHE"]
    counts: dict[int, tuple[int, int]] = {}
    for n_days in (20, 60):
        dates = pd.bdate_range("2024-01-02", periods=n_days)
        raw = pd.DataFrame([
            (s, d, (10.0 + si + 0.2 * di) / (fv := 1.0 if di < n_days // 2 else 2.0), 100.0 * fv, fv)
            for si, s in enumerate(stocks) for di, d in enumerate(dates)
        ], columns=["code", "date", "close", "volume", "factor"])
        calc_calls = prep_calls = 0

        class _CountingPanelFactor(FactorBase):
            CAUSAL_VECTORIZED = True

            def _get_raw_data_for_factor(self) -> pd.DataFrame:
                return raw.loc[raw["code"].isin(self.all_stocks)].copy()

            def _prepare(self, data: pd.DataFrame) -> pd.DataFrame:
                nonlocal prep_calls
                prep_calls += 1
                ordered = data.sort_values(["code", "date"])
                return ordered[["date", "code"]].assign(ret=ordered.groupby("code", sort=False)["close"].pct_change(fill_method=None))

            def _calc(self, prep: pd.DataFrame) -> pd.DataFrame:
                return prep.pivot(index="date", columns="code", values="ret").sort_index()

            def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
                nonlocal calc_calls
                calc_calls += 1
                return data.pivot(index="date", columns="code", values="close").sort_index().pct_change(fill_method=None)

        if with_chunk_spec:
            _CountingPanelFactor._get_prepared_stock_chunk_spec = lambda self: (self._prepare, self._calc, "ce7p_chunk", 0)
        fac = _CountingPanelFactor(
            None, f"ce7p_{with_chunk_spec}_{n_days}", str(dates[0].date()), str(dates[-1].date()),
            stock_pool=stocks, data_bindings={}, pit_enabled=True,
        )
        gate = verify_factor_causality(fac, n_truncations=3, n_pit_samples=budget, seed=42, on_failure="reject")
        assert gate.ok and gate.causal_passed and gate.schema_version == "causal_fast_path_gate.v2"
        assert gate.price_scale_invariant is True and fac._causal_gate_price_scale_invariant is True
        validate_causal_gate_evidence(gate.to_dict())
        assert len(gate.pit_sample_cutoffs) == budget
        # The longer window also crosses month end. Account for each extra
        # prefix and its full prepared-chunk parity replay before comparing T.
        extra = int(n_days == 60)
        assert len(gate.truncation_cutoffs) == 3 + extra
        counts[n_days] = (calc_calls - extra * (1 + with_chunk_spec),
                          prep_calls - extra * 6 * with_chunk_spec)
    assert counts[20] == counts[60]
    # Each extra anchor evaluates both original and rescaled PIT inputs.
    assert counts[20][0] <= (20 if not with_chunk_spec else 25) + 2 * (budget - 3)


@pytest.mark.parametrize(("case_id", "expect_ok", "expected_reason"), [
    ("ce2_panel_latch", False, "lookahead_truncation_mismatch"),
    ("ce3_const_factor_future_read", False, "lookahead_future_factor_probe_mismatch"),
    ("ce3_legit_non_i7_close", True, None),
    ("ce4_cond_pseudo_pit", False, "lookahead_global_factor_scale_mismatch"),
    ("ce4_chunk_cond_pseudo_pit", False, "lookahead_global_factor_scale_mismatch"),
    ("legit_pit_window_panel", True, None),
])
def test_panel_pit_adversarial_probes_ce2_ce3_ce4(
    case_id: str, expect_ok: bool, expected_reason: str | None,
) -> None:
    """CE-2/CE-3/CE-4 (I1/I7): catch state latch, const-factor future leak, and conditional pseudo-PIT."""
    dates = pd.bdate_range("2024-01-02", periods=10)
    stocks = ["000001.XSHE", "000002.XSHE"]
    const_f = case_id in ("ce3_const_factor_future_read", "ce4_cond_pseudo_pit", "ce4_chunk_cond_pseudo_pit")
    raw = pd.DataFrame([
        (s, d, (10.0 + si + 0.5 * di) / (fv := 1.0 if (const_f or di < 5) else 2.0), 100.0 * fv, fv)
        for si, s in enumerate(stocks) for di, d in enumerate(dates)
    ], columns=["code", "date", "close", "volume", "factor"])
    term = dates[-1]

    class _PanelProbeFactor(FactorBase):
        CAUSAL_VECTORIZED = True

        def _get_raw_data_for_factor(self) -> pd.DataFrame:
            return raw.loc[raw["code"].isin(self.all_stocks)].copy()

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            if case_id == "ce2_panel_latch":
                cur = pd.to_datetime(data["date"]).max()
                self._max_d = max(getattr(self, "_max_d", cur), cur)
                return data.assign(_v=float(self._max_d.value)).pivot(index="date", columns="code", values="_v").sort_index()
            if case_id == "ce3_const_factor_future_read":
                return data.assign(_v=float(data["factor"].iloc[-1])).pivot(index="date", columns="code", values="_v").sort_index()
            if case_id == "ce4_cond_pseudo_pit":
                as_of = data.attrs.get("pit_as_of")
                is_int = as_of is not None and pd.Timestamp(as_of) != term
                val = data["close"] * data["factor"] if is_int else data["close"]
                return data.assign(_v=val).pivot(index="date", columns="code", values="_v").sort_index()
            return data.pivot(index="date", columns="code", values="close").sort_index()

    if case_id == "ce4_chunk_cond_pseudo_pit":
        def _prep_ce4(d: pd.DataFrame) -> pd.DataFrame:
            as_of = d.attrs.get("pit_as_of")
            is_int = as_of is not None and pd.Timestamp(as_of) != term
            return d[["date", "code"]].assign(v=d["close"] * d["factor"] if is_int else d["close"])
        _PanelProbeFactor._get_prepared_stock_chunk_spec = lambda self: (
            _prep_ce4, lambda p: p.pivot(index="date", columns="code", values="v").sort_index(), "ce4_chunk", 0,
        )

    fac = _PanelProbeFactor(
        None, case_id, str(dates[0].date()), str(dates[-1].date()), stock_pool=stocks, data_bindings={},
        pit_enabled=True, pit_window=(4 if case_id == "legit_pit_window_panel" else None),
    )
    gate = verify_factor_causality(fac, n_truncations=2, n_pit_samples=4, seed=42, on_failure="reject")
    validate_causal_gate_evidence(gate.to_dict())
    assert (gate.ok, gate.failure_reason, gate.schema_version) == (expect_ok, expected_reason, "causal_fast_path_gate.v2")
    assert gate.price_scale_invariant is (False if expect_ok else None)
    if case_id == "ce4_cond_pseudo_pit":
        assert len(gate.pit_sample_cutoffs) == 1


@pytest.mark.parametrize(("variant", "expect_ok", "expected_reason"), [
    ("b1_finite_window_bad_prep", False, "lookahead_prepared_chunk_spec_mismatch"),
    ("b1_finite_window_legit", True, None),
    ("b2_p04_daily_anchor_legit", True, None),
    ("b2_p04_daily_latch_leak", False, "lookahead_truncation_mismatch"),
    ("b3_single_session_intraday_latch", False, "lookahead_truncation_mismatch"),
    ("b3_single_session_intraday_legit", True, None),
    ("b3_single_session_p04_daily_legit", False, "insufficient_observed_cutoffs"),
])
def test_panel_pit_gate1_b1_b2_finite_window_and_p04_anchor(
    variant: str, expect_ok: bool, expected_reason: str | None,
) -> None:
    """Gate 1 B1/B2/B3 (I1/I2/I5): finite pit_window parity, P-04 daily anchor, and single-session latch."""
    stocks = ["A", "B"]
    calc_calls = 0
    if variant.startswith("b1_"):
        ds = pd.bdate_range("2024-01-02", periods=20)
        raw = pd.DataFrame([(s, d, 10.0 + i + j, 1.0) for j, s in enumerate(stocks) for i, d in enumerate(ds)], columns=["code", "date", "close", "factor"])

        class _B1Factor(FactorBase):
            CAUSAL_VECTORIZED = True

            def _get_raw_data_for_factor(self) -> pd.DataFrame:
                return raw.loc[raw.code.isin(self.all_stocks)].copy()

            def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
                return data.pivot(index="date", columns="code", values="close")

            def _prepare(self, data: pd.DataFrame) -> pd.DataFrame:
                scale = (1 if data.date.min() == ds[0] else 2) if variant == "b1_finite_window_bad_prep" else 1
                return data.assign(v=data.close * scale)

            def _get_prepared_stock_chunk_spec(self):
                return self._prepare, lambda d: d.pivot(index="date", columns="code", values="v"), "prep", 0

        fac = _B1Factor(None, variant, str(ds[0].date()), str(ds[-1].date()), stock_pool=stocks, data_bindings={}, pit_enabled=True, pit_window=4)
        gate = verify_factor_causality(fac, n_truncations=3, n_pit_samples=5, seed=42, chunk_size=1, on_failure="reject")
    else:
        ds = pd.bdate_range("2026-01-05", periods=(1 if variant.startswith("b3_") else 5))
        raw = pd.DataFrame(
            [(d + pd.Timedelta(minutes=m), s, 10.0 + i + j + k / 10.0, 1.0)
             for i, d in enumerate(ds) for j, s in enumerate(stocks) for k, m in enumerate([575, 580, 585])],
            columns=["date", "code", "close", "factor"],
        )

        class _B2Factor(FactorBase):
            CAUSAL_VECTORIZED = True

            def _get_raw_data_for_factor(self) -> pd.DataFrame:
                return raw.copy()

            def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
                nonlocal calc_calls
                calc_calls += 1
                if variant == "b3_single_session_intraday_latch":
                    cur = data.date.max()
                    self._max_t = max(getattr(self, "_max_t", cur), cur)
                    return data.assign(v=float(self._max_t.value)).pivot(index="date", columns="code", values="v")
                if variant == "b3_single_session_intraday_legit":
                    return data.pivot(index="date", columns="code", values="close").sort_index()
                a = data.attrs.get("pit_as_of")
                assert a is None or a == a.normalize()
                if variant == "b2_p04_daily_latch_leak":
                    cur = pd.to_datetime(data["date"]).dt.normalize().max()
                    self._max_d = max(getattr(self, "_max_d", cur), cur)
                    return data.assign(date=data.date.dt.normalize(), v=float(self._max_d.value)).groupby(["date", "code"]).v.mean().unstack()
                return data.assign(date=data.date.dt.normalize()).groupby(["date", "code"]).close.mean().unstack()

        fac = _B2Factor(None, variant, str(ds[0].date()), str(ds[-1].date()), stock_pool=stocks, data_frequency="5m", data_bindings={}, pit_enabled=True)
        gate = verify_factor_causality(fac, n_truncations=2, n_pit_samples=4, seed=42, on_failure="reject")

    validate_causal_gate_evidence(gate.to_dict())
    assert (gate.ok, gate.failure_reason, gate.schema_version) == (expect_ok, expected_reason, "causal_fast_path_gate.v2")
    if variant == "b3_single_session_p04_daily_legit":
        assert gate.resolved_mode == "rejected" and calc_calls >= 2


@pytest.mark.parametrize("budget", [3, 5])
def test_causal_gate_v2_schema_and_o1_call_complexity_ce7(budget: int) -> None:
    """CE-7: reject v1 evidence/invalid psi, preserve exit_code=4, and keep I7 calls O(1) across T."""
    from backtest_and_analysis.evaluation.causal_gate import CausalFastPathGateError

    assert CAUSAL_GATE_SCHEMA_VERSION == "causal_fast_path_gate.v2" and CausalFastPathGateError.exit_code == 4
    base_v2 = {"schema_version": "causal_fast_path_gate.v2", "ok": True, "causal_passed": True, "status": "passed",
               "fast_path_requested": True, "fast_path_allowed": True, "resolved_mode": "vectorized",
               "truncation_cutoffs": [], "pit_sample_cutoffs": [], "max_abs_diff": 0.0, "nan_mismatch_count": 0, "failure_reason": None}
    with pytest.raises(ValueError, match="schema_version mismatch"):
        validate_causal_gate_evidence({**base_v2, "schema_version": "causal_fast_path_gate.v1"})
    with pytest.raises(ValueError, match="price_scale_invariant"):
        validate_causal_gate_evidence({**base_v2, "price_scale_invariant": "yes"})

    stocks, counts = ["000001.XSHE", "000002.XSHE", "000003.XSHE", "000004.XSHE"], {}
    for n_days in (20, 60):
        dates = pd.bdate_range("2024-01-02", periods=n_days)
        raw = pd.DataFrame([(s, d, 10.0 + si + 0.2 * di + 0.1 * np.sin(di), 1.0 if di < n_days // 2 else 1.5)
                            for si, s in enumerate(stocks) for di, d in enumerate(dates)], columns=["code", "date", "close", "factor"])
        calls = 0

        class _CountingI7(FactorBase):
            CAUSAL_VECTORIZED = True
            def _get_raw_data_for_factor(self): return raw.copy()
            def calculate_factor(self, data):
                nonlocal calls; calls += 1
                return data.pivot(index="date", columns="code", values="close").sort_index().pct_change(fill_method=None)

        fac = _CountingI7(None, f"o1_{n_days}", str(dates[0].date()), str(dates[-1].date()), stock_pool=stocks, data_bindings={}, pit_enabled=True)
        gate = verify_factor_causality(fac, n_truncations=3, n_pit_samples=budget, seed=42)
        assert gate.ok and gate.causal_passed and gate.schema_version == "causal_fast_path_gate.v2"
        assert gate.price_scale_invariant is True and fac._causal_gate_price_scale_invariant is True
        validate_causal_gate_evidence(gate.to_dict())
        assert len(gate.pit_sample_cutoffs) == budget
        # With seed 42 the short-window random draw already hits the shock.
        extra = 2 if n_days == 60 else 0
        assert {dates[1].isoformat(), dates[n_days // 2].isoformat()} <= set(gate.truncation_cutoffs)
        assert len(gate.truncation_cutoffs) == 3 + extra
        counts[n_days] = calls - extra
    assert counts[20] == counts[60] and counts[20] <= 20 + 2 * (budget - 3)


@pytest.mark.parametrize(("variant", "declared_psi", "expect_ok", "expect_psi"), [
    ("nominal_close", None, True, False), ("ratio_close_ma3", None, True, True),
    ("dollar_volume", None, True, True), ("nominal_close_lying_contract", True, False, False),
])
def test_causal_gate_v2_price_scale_invariant_no_split_window_ce5(
    variant: str, declared_psi: bool | None, expect_ok: bool, expect_psi: bool,
) -> None:
    """CE-5 (I7): distinguish nominal vs dimensionless factors in no-split windows and reject lying contracts."""
    dates, stocks = pd.bdate_range("2024-01-02", periods=8), ["000001.XSHE", "000002.XSHE", "000003.XSHE"]
    raw = pd.DataFrame([(s, d, 10.0 + si * 4.0 + 0.3 * di + 0.2 * np.cos(di), 100.0 + di * 5.0 + si * 10.0, 1.0)
                        for si, s in enumerate(stocks) for di, d in enumerate(dates)], columns=["code", "date", "close", "volume", "factor"])

    class _NoSplitI7Factor(FactorBase):
        CAUSAL_VECTORIZED = True
        FACTOR_CONTRACT = {"price_scale_invariant": declared_psi} if declared_psi is not None else None
        def _get_raw_data_for_factor(self): return raw.copy()
        def calculate_factor(self, data):
            c = data.pivot(index="date", columns="code", values="close").sort_index()
            if variant == "ratio_close_ma3": return c / c.rolling(3, min_periods=1).mean()
            if variant == "dollar_volume": return c * data.pivot(index="date", columns="code", values="volume").sort_index()
            return c

    fac = _NoSplitI7Factor(None, variant, str(dates[0].date()), str(dates[-1].date()), stock_pool=stocks, data_bindings={}, pit_enabled=True)
    gate = verify_factor_causality(fac, n_truncations=2, n_pit_samples=4, seed=42)
    validate_causal_gate_evidence(gate.to_dict())
    assert (gate.ok, gate.causal_passed, gate.price_scale_invariant, fac._causal_gate_price_scale_invariant) == (expect_ok, expect_ok, expect_psi, expect_psi)
    if not expect_ok:
        assert gate.failure_reason == "lookahead_price_scale_invariant_contract_mismatch"


@pytest.mark.parametrize("bar_grid", [True, False], ids=["dynamic_bar", "dynamic_slot_panel"])
@pytest.mark.parametrize(("variant", "expect_ok", "expect_reason", "expect_psi"), [
    ("nominal_lying", False, "lookahead_price_scale_invariant_contract_mismatch", False),
    ("all_nan", False, "insufficient_gate_evidence", None),
])
def test_causal_gate_v2_dynamic_bar_and_slot_i7_contract_ce5(
    tmp_path: Path, bar_grid: bool, variant: str, expect_ok: bool, expect_reason: str | None, expect_psi: bool | None,
) -> None:
    """CE-5/B3 (I7): Dynamic-PIT Bar & Slot reject lying contracts and return None on all-NaN output."""
    slot, start, end, pool = _make_dyn_5m_gate_slot(tmp_path, n_days=2, const_factor=True)

    class _NominalSlotFactor(FactorBase):
        CAUSAL_VECTORIZED = True
        FACTOR_CONTRACT = {"price_scale_invariant": True} if variant == "nominal_lying" else None
        def _get_raw_data_for_factor(self): return self._fetch_raw_data(["close", "factor"], table_name="price_data")
        def calculate_factor(self, data):
            s = data["close"] if variant == "nominal_lying" else data["close"].where(data["close"] > 1000.0)
            if bar_grid:
                return data[["timestamp_utc", "instrument_id"]].assign(factor_value=s)
            return data.assign(_v=s).pivot(index="date", columns="code", values="_v").sort_index()

    fac = _NominalSlotFactor(
        None, f"nom_{bar_grid}_{variant}", start, end, stock_pool=pool, slot=slot,
        data_frequency="5m", analysis_mode=("cross_sectional" if bar_grid else None),
        session_view="RTH", pit_enabled=True,
    )
    gate = verify_factor_causality(fac, n_truncations=2, n_pit_samples=4, seed=42, on_failure="reject")
    validate_causal_gate_evidence(gate.to_dict())
    assert (gate.ok, gate.failure_reason, gate.price_scale_invariant, fac._causal_gate_price_scale_invariant) == (
        expect_ok, expect_reason, expect_psi, expect_psi
    )
    if variant == "all_nan":
        assert gate.causal_passed is False and not gate.fast_path_allowed
        assert all(r["valid_finite_count"] == 0 for r in (*gate.effective_truncation_comparisons, *gate.effective_pit_comparisons))


@pytest.mark.parametrize("declared", [None, True])
def test_i7_heterogeneity_outside_sample(declared: bool | None) -> None:
    """B1 (I7): catch scale sensitivity when heterogeneous split sits outside sampled PIT cutoffs."""
    dates, stocks = pd.bdate_range("2024-01-02", periods=20), ["000001.XSHE", "000002.XSHE", "000003.XSHE"]
    raw = pd.DataFrame([
        (s, d, 10.0 + 4 * j + 0.3 * i, (1.0 if i == 0 and j == 0 else 2.0) if i < 15 else 4.0)
        for j, s in enumerate(stocks) for i, d in enumerate(dates)
    ], columns=["code", "date", "close", "factor"])

    class F(FactorBase):
        CAUSAL_VECTORIZED = True
        FACTOR_CONTRACT = {"price_scale_invariant": declared}
        def _get_raw_data_for_factor(self): return raw.copy()
        def calculate_factor(self, data):
            c = data.pivot(index="date", columns="code", values="close").sort_index()
            return c.div(c.iloc[:, 0], axis=0)

    f = F(None, "cross_ratio", str(dates[0].date()), str(dates[-1].date()), stock_pool=stocks, data_bindings={}, pit_enabled=True)
    g = verify_factor_causality(f, seed=42, on_failure="reject")
    validate_causal_gate_evidence(g.to_dict())
    assert g.price_scale_invariant is False and f._causal_gate_price_scale_invariant is False
    assert g.ok is (declared is None)
    if declared:
        assert g.failure_reason == "lookahead_price_scale_invariant_contract_mismatch"


def test_i7_return_rank_exact_ties() -> None:
    """B2 (I7): exact power-of-2 scaling preserves equal-return ties in cross-sectional rank."""
    dates, stocks = pd.bdate_range("2024-01-02", periods=15), ["000001.XSHE", "000002.XSHE", "000003.XSHE"]
    raw = pd.DataFrame([(s, d, 10.0 + i, 1.0) for s in stocks for i, d in enumerate(dates)], columns=["code", "date", "close", "factor"])

    class F(FactorBase):
        CAUSAL_VECTORIZED = True
        FACTOR_CONTRACT = {"price_scale_invariant": True}
        def _get_raw_data_for_factor(self): return raw.copy()
        def calculate_factor(self, data):
            c = data.pivot(index="date", columns="code", values="close").sort_index()
            return c.pct_change(fill_method=None).rank(axis=1, method="average", pct=True)

    f = F(None, "return_rank", str(dates[0].date()), str(dates[-1].date()), stock_pool=stocks, data_bindings={}, pit_enabled=True)
    g = verify_factor_causality(f, seed=42, on_failure="reject")
    validate_causal_gate_evidence(g.to_dict())
    assert (g.ok, g.causal_passed, g.price_scale_invariant, f._causal_gate_price_scale_invariant) == (True, True, True, True)


@pytest.mark.parametrize(("case", "expect_psi"), [
    ("all_nan_nominal", None),
    ("all_nan_no_price_vol", None),
    ("no_price_vol_cols", True),
])
def test_i7_all_nan_is_not_positive_evidence(case: str, expect_psi: bool | None) -> None:
    """B3 / P0-2 (I7): all-NaN outputs stay None; finite non-price/volume inputs promote to True."""
    dates, stocks = pd.bdate_range("2024-01-02", periods=8), ["000001.XSHE", "000002.XSHE"]
    if case == "all_nan_nominal":
        raw = pd.DataFrame([(s, d, 10.0 + i + j, 1.0) for j, s in enumerate(stocks) for i, d in enumerate(dates)], columns=["code", "date", "close", "factor"])
    else:
        raw = pd.DataFrame([(s, d, 0.05 + 0.01 * (i + j), 1.0) for j, s in enumerate(stocks) for i, d in enumerate(dates)], columns=["code", "date", "turnover", "factor"])

    class F(FactorBase):
        CAUSAL_VECTORIZED = True
        def _get_raw_data_for_factor(self): return raw.copy()
        def calculate_factor(self, data):
            if case == "all_nan_nominal":
                c = data.pivot(index="date", columns="code", values="close")
                return c.where(c > 1000.0)
            t = data.pivot(index="date", columns="code", values="turnover")
            return t.where(t > 1000.0) if case == "all_nan_no_price_vol" else t

    f = F(None, case, str(dates[0].date()), str(dates[-1].date()), stock_pool=stocks, data_bindings={}, pit_enabled=True)
    g = verify_factor_causality(f, seed=42, on_failure="reject")
    validate_causal_gate_evidence(g.to_dict())
    assert g.price_scale_invariant is expect_psi and f._causal_gate_price_scale_invariant is expect_psi
    if case.startswith("all_nan"):
        assert not g.ok and g.causal_passed is False and not g.fast_path_allowed
        assert g.failure_reason == "insufficient_gate_evidence"
    else:
        assert g.ok
    assert "price_scale_invariant_probe" in g.checks_performed
    assert g.to_dict()["price_scale_invariant"] is expect_psi
    if expect_psi is None:
        assert g.effective_truncation_comparisons
        for row in (*g.effective_truncation_comparisons, *g.effective_pit_comparisons):
            assert row["completed"] is False and row["skipped_reason"] and row["valid_finite_count"] == 0


@pytest.mark.parametrize("declared", [None, True])
def test_i7_scale_collision_at_25_stocks(declared: bool | None) -> None:
    """B1': base-24 multi-round dyadic scales separate >24 stocks so cross-stock ratio leaks fail."""
    ds = pd.bdate_range("2024-01-02", periods=20)
    stocks = [f"{j:06d}.XSHE" for j in range(1, 26)]
    raw = pd.DataFrame([(s, d, 10.0 + 4 * j + 0.3 * i, 1.0) for j, s in enumerate(stocks) for i, d in enumerate(ds)], columns=["code", "date", "close", "factor"])

    class F(FactorBase):
        CAUSAL_VECTORIZED = True
        FACTOR_CONTRACT = {"price_scale_invariant": declared}
        def _get_raw_data_for_factor(self): return raw.copy()
        def calculate_factor(self, data):
            c = data.pivot(index="date", columns="code", values="close").sort_index()
            return c[[stocks[-1]]].div(c[stocks[0]], axis=0)

    f = F(None, "pair_ratio", str(ds[0].date()), str(ds[-1].date()), stock_pool=stocks, data_bindings={}, pit_enabled=True)
    g = verify_factor_causality(f, seed=42, on_failure="reject")
    validate_causal_gate_evidence(g.to_dict())
    assert g.price_scale_invariant is False and f._causal_gate_price_scale_invariant is False
    assert g.ok is (declared is None)
    if declared:
        assert g.failure_reason == "lookahead_price_scale_invariant_contract_mismatch"


def test_i7_zero_volume_is_not_perturbation_evidence() -> None:
    """B3': all-zero volume leaves values unchanged under 0/k==0 and returns conservative psi=None."""
    ds, stocks = pd.bdate_range("2024-01-02", periods=8), ["000001.XSHE", "000002.XSHE"]
    raw = pd.DataFrame([(s, d, 0.0, 1.0) for s in stocks for d in ds], columns=["code", "date", "volume", "factor"])

    class F(FactorBase):
        CAUSAL_VECTORIZED = True
        def _get_raw_data_for_factor(self): return raw.copy()
        def calculate_factor(self, data): return data.pivot(index="date", columns="code", values="volume")

    f = F(None, "zero_volume", str(ds[0].date()), str(ds[-1].date()), stock_pool=stocks, data_bindings={}, pit_enabled=True)
    g = verify_factor_causality(f, seed=42, on_failure="reject")
    validate_causal_gate_evidence(g.to_dict())
    assert g.ok and g.causal_passed and g.price_scale_invariant is None and f._causal_gate_price_scale_invariant is None


def test_i7_capacity_limit_and_bar_slot_multi_round_scale_rounds() -> None:
    """B1'/B3': >24^3 symbol overflow conservatively yields None; shared multi-round s_map separates Bar/Slot."""
    from backtest_and_analysis.evaluation.causal_gate import _apply_i7_price_volume_scale, _build_i7_scale_rounds, _measure_price_scale_invariant

    over_df = pd.DataFrame({"instrument_id": [f"S{i:05d}" for i in range(24 ** 3 + 1)], "close": 10.0})
    rounds_over, covered = _build_i7_scale_rounds(over_df)
    assert not covered and rounds_over == []
    st, ch = {"diff": None, "nan": 0, "reason": None, "samples": []}, []
    assert _measure_price_scale_invariant(object(), pit_cutoffs=[], scale_frames=(over_df,), eval_pit_pair_fn=lambda _: None, eval_full_scaled_fn=lambda _: over_df, full_out=over_df, state=st, checks=ch, cutoff_label="", rtol=1e-9, atol=1e-12, wide=True) is None

    grid = pd.DataFrame({"instrument_id": [f"B{i:02d}" for i in range(25)], "close": 10.0})
    bars = pd.DataFrame({"instrument_id": [f"B{i:02d}" for i in range(25)], "volume": 100.0})
    rounds, ok = _build_i7_scale_rounds(grid, bars)
    assert ok and len(rounds) == 2
    g_s, g_ok = _apply_i7_price_volume_scale(grid, rounds[1])
    b_s, b_ok = _apply_i7_price_volume_scale(bars, rounds[1])
    assert g_ok and b_ok and (g_s.loc[24, "close"] / g_s.loc[0, "close"]) == 4.0 and (b_s.loc[24, "volume"] / b_s.loc[0, "volume"]) == 0.25


@pytest.mark.parametrize("kind", ["ratio_ma", "return_rank", "non_i7_diff", "tail_only"])
def test_panel_pit_one_pass_and_same_anchor_parity_ce1_ce2_ce4(kind: str) -> None:
    """CE-1/CE-2/CE-4 (I1/I5/I7): one_pass & same_anchor_pit_replay match day-by-day replay with 0 drift."""
    from utils.contracts.factor_contract import FactorContract

    dates = pd.bdate_range("2024-01-02", periods=12)
    stocks = ["000001.XSHE", "000002.XSHE", "000003.XSHE", "000004.XSHE"]
    raw = pd.DataFrame([
        (s, d, (12.0 + si * 3.0 + 0.4 * di + (0.5 if di == 6 and si == 1 else 0.0)) / (fv := 1.0 if di < 4 else (2.0 if (di < 8 or si == 2) else 4.0)), 100.0 * fv, fv)
        for si, s in enumerate(stocks) for di, d in enumerate(dates)
        if not (s == "000004.XSHE" and di < 6) and not (di == 5 and si == 0)
    ], columns=["code", "date", "close", "volume", "factor"])
    calls: list[int] = []

    class _PanelModeFactor(FactorBase):
        FACTOR_CONTRACT = FactorContract(required_fields=("close", "volume"))
        def _get_raw_data_for_factor(self) -> pd.DataFrame: return raw.copy()
        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            calls.append(len(data))
            c = data.pivot(index="date", columns="code", values="close").sort_index()
            if kind == "ratio_ma": return c / c.rolling(3, min_periods=1).mean()
            if kind == "return_rank": return c.pct_change(fill_method=None).rank(axis=1, method="average", pct=True)
            if kind == "tail_only": return (c / c.rolling(3, min_periods=1).mean()).tail(1)
            return c - c.rolling(3, min_periods=1).mean()

    ref = _PanelModeFactor(None, f"ref_{kind}", str(dates[0].date()), str(dates[-1].date()), stock_pool=stocks, data_bindings={}, pit_enabled=True)
    ref_out = ref.get_factor_values(force_recalculate=True)
    assert ref.last_performance_metrics["pit_execution_mode"] == "pit_replay" and len(calls) == len(dates)

    gated = _PanelModeFactor(None, f"gated_{kind}", str(dates[0].date()), str(dates[-1].date()), stock_pool=stocks, data_bindings={}, pit_enabled=True)
    gate = verify_factor_causality(gated, n_truncations=2, n_pit_samples=4, seed=42, on_failure="reject")
    assert gate.ok and gate.causal_passed
    calls.clear()
    fast_out = gated.get_factor_values(force_recalculate=True)
    pd.testing.assert_frame_equal(fast_out.sort_index(axis=1), ref_out.sort_index(axis=1), check_exact=False, rtol=1e-12, atol=1e-12)
    exp_mode = "one_pass" if kind in ("ratio_ma", "return_rank") else ("same_anchor_pit_replay" if kind == "non_i7_diff" else "pit_replay")
    assert gated.last_performance_metrics["pit_execution_mode"] == fast_out.attrs["factor_input_fingerprint"]["pit_execution_mode"] == exp_mode
    assert len(calls) == (1 if exp_mode == "one_pass" else (3 if kind == "non_i7_diff" else len(calls))) and (kind != "tail_only" or len(calls) > 3)

    calls.clear()
    gated._causal_gate_passed, gated._causal_gate_price_scale_invariant = False, True
    with pytest.raises(RuntimeError, match="rejected factor"):
        gated.get_factor_values(force_recalculate=True)
    assert len(calls) == 0


def test_factor_contract_dataclass_lying_psi_rejected_ce3() -> None:
    """CE-3 (I7): FactorContract(price_scale_invariant=True) on nominal factor is rejected by Gate v2."""
    from utils.contracts.factor_contract import FactorContract

    dates, stocks = pd.bdate_range("2024-01-02", periods=8), ["000001.XSHE", "000002.XSHE"]
    raw = pd.DataFrame([(s, d, 10.0 + si + 0.2 * di, 1.0) for si, s in enumerate(stocks) for di, d in enumerate(dates)], columns=["code", "date", "close", "factor"])

    class _LyingContractFactor(FactorBase):
        CAUSAL_VECTORIZED = True
        FACTOR_CONTRACT = FactorContract(price_scale_invariant=True, required_fields=("close",))
        def _get_raw_data_for_factor(self) -> pd.DataFrame: return raw.copy()
        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame: return data.pivot(index="date", columns="code", values="close").sort_index()

    fac = _LyingContractFactor(None, "lying_dc", str(dates[0].date()), str(dates[-1].date()), stock_pool=stocks, data_bindings={}, pit_enabled=True)
    gate = verify_factor_causality(fac, n_truncations=2, n_pit_samples=4, seed=42, on_failure="reject")
    assert not gate.ok and gate.failure_reason == "lookahead_price_scale_invariant_contract_mismatch" and gate.price_scale_invariant is False
    with pytest.raises(RuntimeError, match="rejected factor"):
        fac.get_factor_values()


@pytest.mark.parametrize("case", ["window", "contract_window", "one_pass", "min_rows_nonempty", "min_rows_empty", "tail"])
def test_pit_gate_route_preserves_legacy_values_and_mode(tmp_path: Path, case: str) -> None:
    """Gate 1 B1-B3 (I5/I7): explicit window, MIN_REQUIRED_ROWS, strict 1-call one_pass, and mode/cache honesty."""
    from utils.contracts.factor_contract import FactorContract

    dates, stocks = pd.bdate_range("2024-01-02", periods=8), ["000001.XSHE", "000002.XSHE"]
    raw = pd.DataFrame([(s, d, 2.0 ** i * (j + 1), 1.0) for i, d in enumerate(dates) for j, s in enumerate(stocks)], columns=["code", "date", "close", "factor"])
    calls: list[int] = []

    class F(FactorBase):
        MIN_REQUIRED_ROWS = 5 if case.startswith("min_rows") else 0
        FACTOR_CONTRACT = FactorContract(lookback_sessions=2, price_scale_invariant=False) if case == "contract_window" else None
        def _get_cache_inputs(self): return {"case": case}
        def _get_raw_data_for_factor(self): return raw.copy()
        def calculate_factor(self, data):
            calls.append(len(data))
            if case == "min_rows_empty" and len(data) < self.MIN_REQUIRED_ROWS:
                return pd.DataFrame()
            c = data.pivot(index="date", columns="code", values="close")
            out = c / c.expanding().mean()
            return out.tail(1) if case == "tail" else out

    def make(cdir: str | None = None):
        return F(None, "probe", str(dates[0].date()), str(dates[-1].date()), stock_pool=stocks, data_bindings={}, pit_enabled=True, pit_window=(2 if case == "window" else None), cache_dir=cdir)

    cdir = str(tmp_path / f"cache_{case}")
    ref, gated, cached = make(), make(cdir), make(cdir)
    try:
        expected = ref.get_factor_values(force_recalculate=True)
        g = verify_factor_causality(gated, n_truncations=2, n_pit_samples=4, seed=42)
        assert g.ok and g.price_scale_invariant is True
        cached._causal_gate_passed, cached._causal_gate_price_scale_invariant = g.causal_passed, g.price_scale_invariant
        calls.clear()
        actual = gated.get_factor_values(force_recalculate=False)
        pd.testing.assert_frame_equal(actual, expected, rtol=1e-12, atol=1e-12)
        actual_mode = gated.last_performance_metrics["pit_execution_mode"]
        assert actual.attrs["factor_input_fingerprint"]["pit_execution_mode"] == actual_mode
        expected_mode = {"window": "windowed_pit_replay", "contract_window": "windowed_pit_replay", "one_pass": "one_pass", "min_rows_nonempty": "same_anchor_pit_replay", "min_rows_empty": "same_anchor_pit_replay", "tail": "pit_replay"}[case]
        assert actual_mode == expected_mode
        assert (case != "one_pass" or len(calls) == 1) and (not case.startswith("min_rows") or len(calls) == 3)
        assert len(actual) == (6 if case == "min_rows_empty" else len(dates))
        assert ("effective_pit_window" in actual.attrs["factor_input_fingerprint"]) is (expected_mode == "windowed_pit_replay")
        warm = cached.get_factor_values(force_recalculate=False)
        pd.testing.assert_frame_equal(warm, expected, rtol=1e-12, atol=1e-12)
        assert warm.attrs["factor_input_fingerprint"]["pit_execution_mode"] == cached.last_performance_metrics["pit_execution_mode"] == actual_mode
        assert cached.last_performance_metrics["slot_cache_hit"] is (expected_mode in ("windowed_pit_replay", "one_pass"))
    finally:
        ref.close(); gated.close(); cached.close()


@pytest.mark.parametrize("n", [8, 16])
def test_one_pass_mode_is_actual_one_call(n: int) -> None:
    """Gate 1 R2 (CE-1): pit_execution_mode=='one_pass' iff calculate_factor is called strictly once."""
    dates = pd.bdate_range("2024-01-02", periods=n)
    stocks = ["000001.XSHE", "000002.XSHE"]
    calls: list[int] = []
    raw = pd.DataFrame([(s, d, 2.0 ** i * (j + 1), 1.0) for i, d in enumerate(dates) for j, s in enumerate(stocks)], columns=["code", "date", "close", "factor"])

    class F(FactorBase):
        MIN_REQUIRED_ROWS = 100
        def _get_raw_data_for_factor(self): return raw.copy()
        def calculate_factor(self, data):
            calls.append(len(data))
            c = data.pivot(index="date", columns="code", values="close")
            return c / c.expanding().mean()

    f = F(None, "probe", str(dates[0].date()), str(dates[-1].date()), stock_pool=stocks, data_bindings={}, pit_enabled=True, cache_dir=None)
    try:
        g = verify_factor_causality(f, n_truncations=2, n_pit_samples=4, seed=42)
        assert g.ok and g.price_scale_invariant is True
        calls.clear()
        out = f.get_factor_values(force_recalculate=True)
        mode = f.last_performance_metrics["pit_execution_mode"]
        assert mode == "pit_replay" and out.attrs["factor_input_fingerprint"]["pit_execution_mode"] == mode
        assert mode != "one_pass" or len(calls) == 1
    finally:
        f.close()


@pytest.mark.parametrize("mode", ["warmup", "raw", "future"])
def test_comparison_evidence_i1(mode):
    dates = pd.bdate_range("2024-01-02", periods=6)
    raw = pd.DataFrame(dict(date=dates, code="A", close=[1., 2., 3., 4., 5., 1e9], factor=1.))

    class F(FactorBase):
        CAUSAL_VECTORIZED = True
        MIN_REQUIRED_ROWS = 2

        def _get_raw_data_for_factor(self):
            return raw.copy()

        def calculate_factor(self, data):
            c = data.pivot(index="date", columns="code", values="close")
            if mode == "future":
                return c - c.mean()
            return c.rolling(2).mean().dropna() if mode == "warmup" else c

    f = F(None, mode, "2024-01-02", "2024-01-09", stock_pool=["A"], data_bindings={}, pit_enabled=mode != "raw")
    gate = verify_factor_causality(f, n_truncations=5, use_cache=False)
    report = gate.to_dict()
    rows = report["effective_truncation_comparisons"]
    assert [r["cutoff"] for r in rows] == report["truncation_cutoffs"] == [d.isoformat() for d in dates[:-1]]
    if mode == "future":
        assert not gate.ok and gate.mismatched_samples and all(r["completed"] for r in rows)
        assert gate.failure_reason == "lookahead_truncation_mismatch"
    elif mode == "raw":
        assert gate.ok and gate.adjustment_policy == "none"
        assert report["pit_sample_cutoffs"] == report["effective_pit_comparisons"] == []
    else:
        assert gate.ok and rows[0]["skipped_reason"]
        assert [r["valid_finite_count"] for r in rows] == [0, 1, 2, 3, 4]
        assert [r["completed"] for r in rows] == [False, True, True, True, True]
        assert all(r["skipped_reason"] is None for r in rows[1:])


@pytest.fixture(scope="module")
def native_90_sessions(tmp_path_factory):
    from fixtures.native_cn_equity_mini import build_native_cn_equity_mini_db, make_cn_equity_bars_profile

    root = tmp_path_factory.mktemp("native_warmup")
    profile = make_cn_equity_bars_profile(coverage_end="2026-05-11")
    db = build_native_cn_equity_mini_db(root / "daily.duckdb", include_5m=False, profile=profile)
    # Extend the nine-session fixture, retaining its holiday and early split.
    with duckdb.connect(str(db)) as conn:
        conn.execute("""
            INSERT INTO ref_trading_calendar (calendar_id, trade_date, is_open)
            SELECT 'XSHG', d, isodow(d) <= 5
            FROM generate_series(DATE '2026-01-17', DATE '2026-05-11', INTERVAL 1 DAY) days(d);
            CREATE TEMP TABLE extra AS
            SELECT trade_date AS d, row_number() OVER (ORDER BY trade_date) AS i
            FROM ref_trading_calendar WHERE is_open AND trade_date > DATE '2026-01-16';
            INSERT INTO market_bars_1d
            SELECT b.* REPLACE (timestamp_utc + (d - DATE '2026-01-16') * INTERVAL 1 DAY AS timestamp_utc,
                                close + i * 0.001 AS close, money + volume * i * 0.001 AS money)
            FROM market_bars_1d b CROSS JOIN extra WHERE timestamp_utc::DATE = DATE '2026-01-16';
            INSERT INTO equity_adjustment_factors_1d
            SELECT a.* REPLACE (d AS trade_date, IF(i >= 41, factor * 2, factor) AS factor)
            FROM equity_adjustment_factors_1d a CROSS JOIN extra WHERE trade_date = DATE '2026-01-16';
            INSERT INTO equity_daily_limits_and_halt
            SELECT h.* REPLACE (d AS trade_date)
            FROM equity_daily_limits_and_halt h CROSS JOIN extra WHERE trade_date = DATE '2026-01-16';
        """)
        assert conn.execute("SELECT count(*) FROM ref_trading_calendar WHERE is_open").fetchone() == (90,)
    return db


@pytest.mark.parametrize("policy,narrow,leak", [
    pytest.param("dynamic_pit", False, False, id="dynamic_pit-False"),
    pytest.param("none", False, False, id="none-False"),
    pytest.param("none", True, False, id="none-True"),
    pytest.param("none", False, True, id="none-future-leak"),
])
def test_native_warmup_gate_and_consumed_pool(native_90_sessions, tmp_path, capsys, monkeypatch, policy, narrow, leak):
    import os
    from backtest_and_analysis.evaluation import acceptance_binding as binding

    slot = tmp_path / "slot.yaml"
    config = (REPO_ROOT / "config/markets/cn_equity_bars_v1/slots/01_daily.yaml").read_text()
    slot.write_text(config.replace("adjustment: dynamic_pit", f"adjustment: {policy}"))
    source = _write_factor_module(tmp_path / "rolling.py", f"""
class Rolling(FactorBase):
    DATA_FREQUENCY = OUTPUT_FREQUENCY = "1d"
    CAUSAL_VECTORIZED = True
    WARMUP_SESSIONS = 20

    def __init__(self, *args, **kwargs):
        if {narrow}:
            kwargs["stock_pool"] = kwargs["stock_pool"][:1]
        super().__init__(*args, **kwargs)

    def calculate_factor(self, data):
        assert set(data.instrument_id) == set(self.stock_pool)
        lag = data.groupby("instrument_id").close.shift(20)
        # The original prices never cross this threshold, even in a truncated run.
        if {leak} and data.close.max() > 100:
            lag *= 2
        return data[["timestamp_utc", "instrument_id"]].assign(factor_value=data.close / lag - 1)
""")
    requested = ["000001.XSHE", "600000.XSHG"]
    proc = _run_cli_inprocess(
        capsys, monkeypatch, "verify-factor-causality", "--slot", str(slot), "--slot-db", str(native_90_sessions),
        "--factor", str(source), "--analysis-mode", "cross_sectional", "--instruments", ",".join(requested),
        "--start-date", "2026-01-05", "--end-date", "2026-05-11", "--n-truncations", "5", "--n-pit-samples", "5",
        "--seed", "42", "--on-failure", "reject", "--no-cache", "--output-root", str(tmp_path / "out"),
    )
    assert proc.returncode == (4 if leak else 0), proc.stdout + proc.stderr
    result = json.loads(proc.stdout)
    metrics = result["metrics"]
    report = metrics["causal_gate"]
    if leak:
        assert report["failure_reason"] == "lookahead_future_factor_probe_mismatch"
        assert report["mismatched_samples"][0]["check_type"] == "future_factor_probe"
        return
    expected = requested[:1] if narrow else requested
    assert metrics["instruments"] == expected
    trunc = report["effective_truncation_comparisons"]
    pit = report["effective_pit_comparisons"]
    counts = (sum(row["completed"] for row in trunc), sum(row["completed"] for row in pit))
    assert counts == (5, 5 if policy == "dynamic_pit" else 0)
    assert len(trunc) == 5 and all(row["completed"] and row["skipped_reason"] is None for row in trunc)
    assert all(pd.Timestamp(row["cutoff"]).date().isoformat() >= "2026-02-03" for row in trunc)
    if policy == "dynamic_pit":
        assert any(pd.Timestamp(row["cutoff"]).is_month_end for row in pit)
        assert all(pd.Timestamp(row["cutoff"]).date().isoformat() >= "2026-02-03" for row in pit)
    if policy == "none":
        assert report["pit_sample_cutoffs"] == []
        assert "future_factor_probe" in report["checks_performed"]
    binding._gate(report, policy, None, "SC-RAW-001" if policy == "none" else None,
                  dict(I1=True, I2=True, I4=True) if policy == "none" else None)
    if hasattr(os, "pread") and Path("/dev/fd").is_dir():
        inputs = metrics["effective_inputs"]
        assert inputs["run_id"] == Path(result["summary"]["output_dir"]).parents[1].name
        assert inputs["instruments_sha256"] == binding._sha(binding._json(expected))
        pools = {"2026-01-05..2026-05-11": expected}
        assert inputs["period_pools_sha256"] == binding._sha(binding._json(pools))


def _make_nere3541_bar_db(db_path: Path) -> tuple[Path, list[str], list[str]]:
    """Build a compact synthetic cn_equity_bars 1d DuckDB spanning 2026-01 and 2026-02 with splits."""
    from fixtures.native_cn_equity_mini import (
        INSTRUMENTS,
        build_native_cn_equity_mini_db,
        make_cn_equity_bars_profile,
    )
    from utils.data_revision import advance_revision

    profile = make_cn_equity_bars_profile(coverage_start="2026-01-05", coverage_end="2026-02-05")
    build_native_cn_equity_mini_db(db_path, include_5m=False, profile=profile)
    with duckdb.connect(str(db_path)) as conn:
        conn.execute("""
            INSERT INTO ref_trading_calendar (calendar_id, trade_date, is_open)
            SELECT 'XSHG', d, isodow(d) <= 5
            FROM generate_series(DATE '2026-01-17', DATE '2026-02-05', INTERVAL 1 DAY) days(d);
            CREATE TEMP TABLE extra AS
            SELECT trade_date AS d, row_number() OVER (ORDER BY trade_date) AS i
            FROM ref_trading_calendar WHERE is_open AND trade_date > DATE '2026-01-16';
            INSERT INTO market_bars_1d
            SELECT b.* REPLACE (timestamp_utc + (d - DATE '2026-01-16') * INTERVAL 1 DAY AS timestamp_utc,
                                close * (1.0 + i * 0.005) AS close, money * (1.0 + i * 0.005) AS money)
            FROM market_bars_1d b CROSS JOIN extra
            WHERE CAST(timezone('Asia/Shanghai', timestamp_utc) AS DATE) = DATE '2026-01-16';
            INSERT INTO equity_adjustment_factors_1d
            SELECT a.* REPLACE (d AS trade_date)
            FROM equity_adjustment_factors_1d a CROSS JOIN extra WHERE trade_date = DATE '2026-01-16';
            INSERT INTO equity_daily_limits_and_halt
            SELECT h.* REPLACE (d AS trade_date)
            FROM equity_daily_limits_and_halt h CROSS JOIN extra WHERE trade_date = DATE '2026-01-16';
        """)
        open_rows = conn.execute(
            "SELECT trade_date FROM ref_trading_calendar WHERE is_open ORDER BY trade_date"
        ).fetchall()
        advance_revision(conn)
    days = [r[0].isoformat() for r in open_rows]
    return db_path, days, list(INSTRUMENTS[:3])


@pytest.fixture(scope="module")
def _nere3541_bar_db_mod(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, list[str], list[str]]:
    return _make_nere3541_bar_db(tmp_path_factory.mktemp("nere3541_bar") / "cn_1d.duckdb")


def test_nere3541_g1_post_compare_bar_pit_cache_trim_catches_early_key_tamper_i1(
    _nere3541_bar_db_mod: tuple[Path, list[str], list[str]], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NERE-3541 G1 (I1 / NERE-3529 P1-4): bar_pit_cache trims ONLY after full-prefix comparison."""
    from backtest_and_analysis.evaluation import causal_gate as cg
    from slots.cn_equity_bars import build_cn_equity_bars

    # Part A: direct P1-4 counterexample ([1.0, 2.0] vs [9.0, 2.0] with identical terminal row d).
    t0 = pd.Timestamp("2026-01-26T07:00:00Z")
    t1 = pd.Timestamp("2026-01-27T07:00:00Z")
    raw_df = pd.DataFrame({
        "timestamp_utc": [t0, t1], "instrument_id": ["000001.XSHE", "000001.XSHE"], "factor_value": [1.0, 2.0],
    })
    mut_df = pd.DataFrame({
        "timestamp_utc": [t0, t1], "instrument_id": ["000001.XSHE", "000001.XSHE"], "factor_value": [9.0, 2.0],
    })
    raw_times = raw_df["timestamp_utc"]
    pit_cache: dict[pd.Timestamp, pd.DataFrame] = {}
    state_bad = {"diff": None, "nan": 0, "reason": None, "samples": [], "truncation": {}, "pit": {}}
    cg._run_interior_global_scale_checks(
        [t1], keys=["timestamp_utc", "instrument_id"],
        eval_raw_fn=lambda d: raw_df.copy(),
        eval_mut_fn=lambda d: mut_df.copy(),
        state=state_bad, rtol=1e-10, atol=1e-12,
        on_cutoff_compared=lambda d, out: pit_cache.__setitem__(d, cg._trim_bar_pit_cache_entry(raw_df, raw_times, d, out)),
    )
    assert state_bad["reason"] == "lookahead_global_factor_scale_mismatch"
    assert state_bad["pit"][cg._format_ts(t1)] == 2
    assert len(pit_cache[t1]) == 1 and pit_cache[t1]["timestamp_utc"].iloc[0] == t1

    # Repeated cutoff d in pts must NOT read trimmed cache entry (still catches early tamper on 2nd call).
    call_idx = [0]
    state_rep = {"diff": None, "nan": 0, "reason": None, "samples": [], "truncation": {}, "pit": {}}
    pit_cache_rep: dict[pd.Timestamp, pd.DataFrame] = {}
    cg._run_interior_global_scale_checks(
        [t1, t1], keys=["timestamp_utc", "instrument_id"],
        eval_raw_fn=lambda d: raw_df.copy(),
        eval_mut_fn=lambda d: (call_idx.__setitem__(0, call_idx[0] + 1) or (raw_df.copy() if call_idx[0] == 1 else mut_df.copy())),
        state=state_rep, rtol=1e-10, atol=1e-12,
        on_cutoff_compared=lambda d, out: pit_cache_rep.__setitem__(d, cg._trim_bar_pit_cache_entry(raw_df, raw_times, d, out)),
    )
    assert state_rep["reason"] == "lookahead_global_factor_scale_mismatch"
    assert state_rep["pit"][cg._format_ts(t1)] == 2
    assert len(pit_cache_rep[t1]) == 1

    # Part B: end-to-end real verify_factor_causality on cn_equity_bars (tamper caught + clean trimmed cache).
    db_path, days, insts = _nere3541_bar_db_mod

    class _EarlyKeyFactorTamper(FactorBase):
        CAUSAL_VECTORIZED = True

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            ordered = data.sort_values(["instrument_id", "timestamp_utc"])
            ret = ordered.groupby("instrument_id", sort=False)["close"].pct_change(fill_method=None).fillna(0.0)
            vals = ret.to_numpy(dtype=float).copy()
            # Passes truncation, future_factor_probe, and full-window scale check;
            # on interior PIT cutoffs (max_sess < terminal), keeps terminal row d scale-invariant
            # while leaking mutated factor scale exclusively on the earliest historical row.
            max_sess = ordered["session_id"].astype(str).max()
            if max_sess < days[-1]:
                first_ts = ordered["timestamp_utc"].min()
                f_arr = ordered["factor"].to_numpy(dtype=float)
                early_tamper = ordered["timestamp_utc"].eq(first_ts).to_numpy(dtype=bool) & (f_arr != 1.0)
                vals = np.where(early_tamper, vals + f_arr, vals)
            return ordered[["timestamp_utc", "instrument_id"]].assign(factor_value=vals).reindex(data.index)

    class _CleanRatioFactor(FactorBase):
        CAUSAL_VECTORIZED = True

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            ordered = data.sort_values(["instrument_id", "timestamp_utc"])
            vals = ordered.groupby("instrument_id", sort=False)["close"].pct_change(fill_method=None)
            return ordered[["timestamp_utc", "instrument_id"]].assign(factor_value=vals).reindex(data.index)

    observed_cache_lens: list[tuple[pd.Timestamp, int, set[pd.Timestamp]]] = []
    orig_i7 = cg._run_dynamic_bar_i7_probe

    def _spy_i7(*args, **kwargs):
        cache_arg = kwargs.get("bar_pit_cache", {})
        for k_ts, df_v in cache_arg.items():
            observed_cache_lens.append((k_ts, len(df_v), set(pd.to_datetime(df_v["timestamp_utc"]).tolist())))
        return orig_i7(*args, **kwargs)

    with duckdb.connect(str(db_path), read_only=True) as conn:
        slot = build_cn_equity_bars(conn, frequency="1d")
        bad = _EarlyKeyFactorTamper(
            None, "g1_bad", days[0], days[-1], stock_pool=insts, slot=slot,
            data_frequency="1d", analysis_mode="cross_sectional",
        )
        res_bad = verify_factor_causality(bad, n_truncations=2, n_pit_samples=2, seed=7, use_cache=False)
        assert not res_bad.ok and res_bad.failure_reason == "lookahead_global_factor_scale_mismatch"
        assert res_bad.effective_pit_comparisons
        assert any(row["valid_finite_count"] > len(insts) for row in res_bad.effective_pit_comparisons)

        monkeypatch.setattr(cg, "_run_dynamic_bar_i7_probe", _spy_i7)
        good = _CleanRatioFactor(
            None, "g1_good", days[0], days[-1], stock_pool=insts, slot=slot,
            data_frequency="1d", analysis_mode="cross_sectional",
        )
        res_good = verify_factor_causality(good, n_truncations=2, n_pit_samples=2, seed=7, use_cache=False)
        assert res_good.ok and res_good.price_scale_invariant is True
        assert observed_cache_lens, "expected bar_pit_cache entries passed to I7 probe"
        for k_ts, row_len, ts_set in observed_cache_lens:
            assert row_len == len(insts) and ts_set == {k_ts}
        # Effective PIT comparisons must cover full prefix (> 1 day of instruments), not trimmed 1-day rows.
        assert res_good.effective_pit_comparisons
        assert any(row["valid_finite_count"] > len(insts) for row in res_good.effective_pit_comparisons)


@pytest.mark.parametrize(
    "case",
    ["aligned_inst_order", "aligned_ts_order", "aligned_mismatch_sample_order", "nan_and_inf_edges",
     "shuffled_and_missing_keys", "sampled_targets_aligned", "sampled_targets_unaligned", "duplicate_keys_raises"],
)
def test_nere3541_g2_compare_long_values_fast_vs_outer_merge_parity(
    monkeypatch: pytest.MonkeyPatch, case: str,
) -> None:
    """NERE-3541 G2: zero-merge fast path in _compare_long_values is bit-equivalent to outer merge."""
    from backtest_and_analysis.evaluation import causal_gate as cg

    t0, t1 = pd.Timestamp("2026-01-26T07:00:00Z"), pd.Timestamp("2026-01-27T07:00:00Z")
    keys = ["timestamp_utc", "instrument_id"]
    sampled_targets = None
    if case == "aligned_inst_order":
        exp = pd.DataFrame({"timestamp_utc": [t0, t1, t0, t1], "instrument_id": ["B", "B", "A", "A"], "factor_value": [1.0, 2.0, 3.0, 4.0]})
        act = exp.copy()
    elif case == "aligned_ts_order":
        exp = pd.DataFrame({"timestamp_utc": [t0, t0, t1, t1], "instrument_id": ["A", "B", "A", "B"], "factor_value": [1.0, 2.0, 3.0, 4.0]})
        act = exp.copy()
    elif case == "aligned_mismatch_sample_order":
        exp = pd.DataFrame({"timestamp_utc": [t0, t1, t0, t1], "instrument_id": ["B", "B", "A", "A"], "factor_value": [1.0, 2.0, 3.0, 4.0]})
        act = pd.DataFrame({"timestamp_utc": [t0, t1, t0, t1], "instrument_id": ["B", "B", "A", "A"], "factor_value": [9.0, 2.0, 8.0, 7.0]})
    elif case == "nan_and_inf_edges":
        exp = pd.DataFrame({"timestamp_utc": [t0, t1, t0, t1], "instrument_id": ["A", "A", "B", "B"], "factor_value": [np.nan, np.inf, -np.inf, np.nan]})
        act = pd.DataFrame({"timestamp_utc": [t0, t1, t0, t1], "instrument_id": ["A", "A", "B", "B"], "factor_value": [np.nan, np.inf, np.inf, 1.0]})
    elif case == "shuffled_and_missing_keys":
        exp = pd.DataFrame({"timestamp_utc": [t0, t1, t0], "instrument_id": ["A", "A", "B"], "factor_value": [1.0, 2.0, 3.0]})
        act = pd.DataFrame({"timestamp_utc": [t1, t0], "instrument_id": ["A", "B"], "factor_value": [2.0, 3.5]})
    elif case in ("sampled_targets_aligned", "sampled_targets_unaligned"):
        exp = pd.DataFrame({"timestamp_utc": [t0, t1, t0, t1], "instrument_id": ["A", "A", "B", "B"], "factor_value": [1.0, np.nan, 3.0, 4.0]})
        act = exp.copy()
        sampled_targets = exp[keys].assign(signal_available_at=exp["timestamp_utc"])
        if case == "sampled_targets_unaligned":
            sampled_targets = sampled_targets.iloc[::-1].reset_index(drop=True)
    else:
        exp = pd.DataFrame({"timestamp_utc": [t0, t0], "instrument_id": ["A", "A"], "factor_value": [1.0, 2.0]})
        act = exp.copy()
        with pytest.raises(pd.errors.MergeError):
            cg._compare_long_values(act, exp, keys=keys, cutoff_label="c", check_type="t", rtol=1e-10, atol=1e-12)
        return

    counts_fast: dict[str, int] = {}
    res_fast = cg._compare_long_values(
        act, exp, keys=keys, sampled_targets=sampled_targets, cutoff_label="c", check_type="t",
        rtol=1e-10, atol=1e-12, counts=counts_fast,
    )
    monkeypatch.setattr(cg, "_keys_equal_aligned", lambda a, b, k: (False, None, None))
    counts_ref: dict[str, int] = {}
    res_ref = cg._compare_long_values(
        act, exp, keys=keys, sampled_targets=sampled_targets, cutoff_label="c", check_type="t",
        rtol=1e-10, atol=1e-12, counts=counts_ref,
    )
    assert res_fast == res_ref
    assert counts_fast == counts_ref


@pytest.mark.parametrize(
    "scenario",
    ["normal_causal", "future_leak", "dynamic_pool_leak", "bfill_leak", "non_scale_invariant", "monthly_yyyy_mm_pool"],
)
def test_nere3541_g2_seven_probes_zero_degradation_parity(
    _nere3541_bar_db_mod: tuple[Path, list[str], list[str]], monkeypatch: pytest.MonkeyPatch, scenario: str,
) -> None:
    """NERE-3541 G2 (I1/I7): 7 causal gate sub-probes match outer-merge reference 100% across leak/clean/YYYY-MM cases."""
    from backtest_and_analysis.evaluation import causal_gate as cg
    from slots.cn_equity_bars import build_cn_equity_bars

    db_path, days, insts = _nere3541_bar_db_mod

    def _build_factor(conn):
        slot = build_cn_equity_bars(conn, frequency="1d")
        kw: dict[str, object] = dict(
            stock_pool=insts, slot=slot, data_frequency="1d", analysis_mode="cross_sectional",
        )
        if scenario == "normal_causal":
            def _calc(self, d):
                o = d.sort_values(["instrument_id", "timestamp_utc"])
                return o[["timestamp_utc", "instrument_id"]].assign(
                    factor_value=o.groupby("instrument_id", sort=False)["close"].pct_change(fill_method=None),
                ).reindex(d.index)
        elif scenario == "future_leak":
            def _calc(self, d):
                o = d.sort_values(["instrument_id", "timestamp_utc"])
                return o[["timestamp_utc", "instrument_id"]].assign(
                    factor_value=o.groupby("instrument_id", sort=False)["close"].shift(-1) / o["close"] - 1.0,
                ).reindex(d.index)
        elif scenario == "dynamic_pool_leak":
            kw.update(
                use_dynamic_pool=True, dynamic_pool_mode="factor",
                stock_pools_by_period={days[0]: insts[:2], days[5]: insts},
            )
            def _calc(self, d):
                cs_mean = d.groupby("timestamp_utc")["close"].transform("mean")
                return d[["timestamp_utc", "instrument_id"]].assign(factor_value=d["close"] / cs_mean)
        elif scenario == "bfill_leak":
            def _calc(self, d):
                o = d.sort_values(["instrument_id", "timestamp_utc"])
                filled = o.groupby("instrument_id", sort=False)["close"].bfill()
                return o[["timestamp_utc", "instrument_id"]].assign(
                    factor_value=filled / filled.groupby(o["instrument_id"]).shift(1) - 1.0,
                ).reindex(d.index)
        elif scenario == "non_scale_invariant":
            def _calc(self, d):
                o = d.sort_values(["instrument_id", "timestamp_utc"])
                return o[["timestamp_utc", "instrument_id"]].assign(
                    factor_value=o.groupby("instrument_id", sort=False)["close"].diff(),
                ).reindex(d.index)
        else:
            kw.update(
                use_dynamic_pool=True, dynamic_pool_mode="factor",
                stock_pools_by_period={"2026-01": insts[:2], "2026-02": insts},
            )
            def _calc(self, d):
                o = d.sort_values(["instrument_id", "timestamp_utc"])
                return o[["timestamp_utc", "instrument_id"]].assign(
                    factor_value=o.groupby("instrument_id", sort=False)["close"].pct_change(fill_method=None),
                ).reindex(d.index)

        cls = type(f"_G2_{scenario}", (FactorBase,), {"CAUSAL_VECTORIZED": True, "calculate_factor": _calc})
        return cls(None, f"g2_{scenario}", days[0], days[-1], **kw)

    compared: list[tuple[str, str]] = []
    compare_orig = cg._compare_long_values

    def _trace_compare(*args, **kwargs):
        compared.append((kwargs["check_type"], kwargs["cutoff_label"]))
        return compare_orig(*args, **kwargs)

    monkeypatch.setattr(cg, "_compare_long_values", _trace_compare)
    run_kw = dict(n_truncations=2, n_pit_samples=2, seed=11, use_cache=False)
    with duckdb.connect(str(db_path), read_only=True) as conn:
        fast_res = verify_factor_causality(_build_factor(conn), **run_kw)
        fast_compared = compared.copy()
        compared.clear()
        monkeypatch.setattr(cg, "_keys_equal_aligned", lambda a, b, k: (False, None, None))
        ref_res = verify_factor_causality(_build_factor(conn), **run_kw)

    assert fast_compared == compared
    assert fast_res.semantic_summary() == ref_res.semantic_summary()
    assert fast_res.checks_performed == ref_res.checks_performed
    assert fast_res.max_abs_diff == ref_res.max_abs_diff
    assert fast_res.nan_mismatch_count == ref_res.nan_mismatch_count
    assert fast_res.mismatched_samples == ref_res.mismatched_samples
    assert fast_res.effective_truncation_comparisons == ref_res.effective_truncation_comparisons
    assert fast_res.effective_pit_comparisons == ref_res.effective_pit_comparisons
    if scenario == "normal_causal":
        assert fast_res.ok and fast_res.price_scale_invariant is True
    elif scenario == "non_scale_invariant":
        assert fast_res.ok and fast_res.price_scale_invariant is False
        assert fast_res.resolved_mode == "pit_replay" and not fast_res.fast_path_allowed
        assert sum(r["completed"] and r["valid_finite_count"] > 0
                   for r in fast_res.effective_truncation_comparisons) >= 2
    elif scenario == "monthly_yyyy_mm_pool":
        assert fast_res.ok and fast_res.price_scale_invariant is True
        assert {kind for kind, _ in fast_compared} == {
            "random_time_truncation", "dynamic_pool_union_truncation",
            "dynamic_pool_out_of_pool_isolation", "future_factor_probe",
            "global_factor_scale_probe", "bfill_nan_probe", "price_scale_invariant_probe",
        }
    elif scenario == "bfill_leak":
        assert not fast_res.ok and fast_res.failure_reason == "lookahead_bfill_nan_probe_mismatch"
    else:
        assert not fast_res.ok and fast_res.failure_reason is not None


def _window_panel(kind, warmup=0):
    days = pd.bdate_range("2018-01-02", periods=6 * 252).delete([31, 200, 1234])
    calendar = SessionCalendar.from_verified_sessions(days, days[0], days[-1])
    steps = np.arange(len(days))
    splits = 1.0 if kind == "constant" else 1.0 + (steps // 65) * 0.1
    raw = pd.DataFrame({"date": days, "code": "A", "close": (100 + steps % 39) / splits, "factor": splits})

    class Panel(FactorBase):
        CAUSAL_VECTORIZED = True
        WARMUP_SESSIONS = warmup
        FACTOR_CONTRACT = {"price_scale_invariant": True}

        def _get_raw_data_for_factor(self):
            return raw.loc[raw.date.between(self.start_date, self.end_date)].copy()

        def calculate_factor(self, data):
            prices = data.pivot(index="date", columns="code", values="close")
            if kind == "shift":
                return prices.shift(-1)
            if kind == "zscore":
                return (prices - prices.mean()) / prices.std()
            if kind == "bfill":
                return prices.bfill()
            if kind == "qfq":
                return prices * data.pivot(index="date", columns="code", values="factor")
            if kind == "threshold":
                return (prices > 80).astype(float)
            if kind == "empty":
                return prices * np.nan
            return prices / prices.rolling(250 if kind == "long" else 2).mean()

    return Panel(None, kind, str(days[0].date()), str(days[-1].date()), stock_pool=["A"],
                 pit_enabled=True, data_bindings={}, session_calendar=calendar, source_revision="window-v1"), days


@pytest.mark.parametrize("raw,years", [(None, 2.0), ("3", 3.0), ("full", "full")])
def test_daily_window_matches_python_and_detects_lookahead(raw, years):
    from backtest_and_analysis.analysis_runner.daily_evaluation import _run_causal_gate_for_factor
    from backtest_and_analysis.evaluation.causal_gate import CausalFastPathGateError

    config = {} if raw is None else {"causal_gate_window_years": raw}
    direct = verify_factor_causality(_window_panel("clean")[0], causal_gate_window_years=years, use_cache=False)
    report = _run_causal_gate_for_factor(_window_panel("clean")[0], config)
    assert report["ok"] and direct.ok
    assert report["gate_window_years"] == direct.gate_window_years == years
    assert report["effective_gate_start_date"] == direct.effective_gate_start_date
    assert report["truncation_cutoffs"] == direct.to_dict()["truncation_cutoffs"]
    with pytest.raises(CausalFastPathGateError):
        _run_causal_gate_for_factor(_window_panel("shift")[0], config)
    assert config["_causal_gate_failure"]["gate_window_years"] == years
    assert config["_causal_gate_failure"]["failure_reason"].startswith("lookahead_")


@pytest.mark.parametrize("kind", ["clean", "constant"])
def test_window_panel_pit_budget(kind):
    gate = verify_factor_causality(_window_panel(kind)[0], n_pit_samples=5, use_cache=False)
    assert gate.ok and len(gate.pit_sample_cutoffs) == 5
    assert sum(row["completed"] for row in gate.effective_pit_comparisons) == 5


@pytest.mark.parametrize("years", [None, 3.5, 5, "full"])
def test_window_empty_rejected(years):
    factor, days = _window_panel("empty")
    read = factor._get_raw_data_for_factor
    starts = []

    def record_load():
        starts.append(factor.start_date)
        return read()

    factor._get_raw_data_for_factor = record_load
    solo = verify_factor_causality(factor, use_cache=False, causal_gate_window_years=years)
    steps = {None: [2, 3, 5], 3.5: [3.5, 5], 5: [5], "full": []}
    assert starts == [str(days[-int(y * 252)].date()) for y in steps[years]] + [str(days[0].date())]
    gates = [solo]
    if years is None:
        batched = type(factor)(None, "empty", factor.start_date, factor.end_date, stock_pool=["A"],
                               pit_enabled=True, data_bindings={}, session_calendar=factor.session_calendar,
                               source_revision="window-v1")
        batch = batch_verify_factor_causality([batched], use_cache=False).results[0]
        assert solo.semantic_summary() == batch.semantic_summary()
        gates.append(batch)
    for gate in gates:
        assert gate.gate_window_expanded == (years != "full") and gate.effective_gate_window_years == "full"
        assert not gate.ok and gate.failure_reason == "insufficient_gate_evidence"
        assert gate.causal_passed is gate.fast_path_allowed is False
        rows = (*gate.effective_truncation_comparisons, *gate.effective_pit_comparisons)
        assert not any(row["completed"] and row["valid_finite_count"] > 0 for row in rows)


@pytest.mark.parametrize("kind", ["shift", "zscore", "bfill", "qfq", "threshold"])
def test_window_rejects_lookahead_without_retry(kind):
    factor, days = _window_panel(kind)
    gate = verify_factor_causality(factor, use_cache=False)
    assert not gate.ok and gate.causal_passed is False
    assert not gate.gate_window_expanded and gate.gate_window_years == 2.0
    assert gate.effective_gate_start_date == str(days[-504].date())
    if kind == "threshold":
        assert gate.failure_reason == "lookahead_price_scale_invariant_contract_mismatch"
    elif kind == "qfq":
        assert gate.failure_reason == "lookahead_global_factor_scale_mismatch"
    else:
        assert gate.failure_reason.startswith("lookahead_")


@pytest.mark.parametrize("warmup,years,effective", [(250, None, 2.0), (0, 0.5, 3.0)])
def test_window_warmup_and_restoration(warmup, years, effective):
    factor, days = _window_panel("long", warmup)
    before = (factor.start_date, factor.end_date, factor.stock_pools_by_period)
    gate = verify_factor_causality(factor, causal_gate_window_years=years, use_cache=False)
    assert gate.ok and gate.fast_path_allowed and gate.effective_gate_window_years == effective
    assert gate.gate_window_expanded == bool(gate.gate_window_expansion_reason) == (warmup == 0)
    assert gate.effective_gate_start_date == str(days[-int(effective * 252) - warmup].date())
    assert gate.effective_gate_end_date == before[1]
    assert sum(r["completed"] and r["valid_finite_count"] > 0 for r in gate.effective_truncation_comparisons) >= 3
    assert min(pd.Timestamp(d) for d in gate.truncation_cutoffs + gate.pit_sample_cutoffs) >= days[-int(effective * 252)]
    assert (factor.start_date, factor.end_date, factor.stock_pools_by_period) == before
    assert not hasattr(factor, "_slot_input_window")
    assert factor._causal_gate_scope["start_date"] == before[0]
    assert factor.get_factor_values(force_recalculate=True).index.equals(days)
    assert factor.last_performance_metrics["pit_execution_mode"] == "one_pass"


def test_window_fallback_and_exception_restore(tmp_path):
    factor, days = _window_panel("clean")

    def unknown_warmup():
        factor.start_date = str(days[-10].date())
        factor.last_raw_data = "partial"
        raise RuntimeError("missing history bound")

    factor.last_raw_data = None
    before = factor.start_date, factor.last_raw_data
    factor.get_warmup_sessions = unknown_warmup
    gate = verify_factor_causality(factor, cache_dir=tmp_path)
    assert (factor.start_date, factor.last_raw_data) == before
    assert gate.ok and gate.gate_window_expanded and gate.effective_gate_window_years == "full"
    assert gate.effective_gate_start_date == str(days[0].date())
    assert gate.gate_window_expansion_reason == "unresolved_calendar_or_warmup"

    del factor.get_warmup_sessions
    marker = factor._slot_input_window = object()
    original = factor.stock_pools_by_period = {"2018-01-02": ["A"]}

    def broken_reader():
        assert factor.start_date == str(days[-504].date())
        factor.stock_pools_by_period["2018-01-02"].clear()
        raise RuntimeError("read failed")

    factor._get_raw_data_for_factor = broken_reader
    with pytest.raises(RuntimeError, match="read failed"):
        verify_factor_causality(factor, use_cache=False)
    assert factor.stock_pools_by_period is original and original["2018-01-02"] == ["A"]
    assert factor.start_date == str(days[0].date()) and factor._slot_input_window is marker
    assert not hasattr(factor, "_bypass_warmup_fetch")


@pytest.mark.parametrize("seed", range(20))
def test_window_prefix_and_calendar(seed):
    years = (seed + 1) / 8
    factor, days = _window_panel("clean", warmup=seed)
    gate = verify_factor_causality(factor, causal_gate_window_years=years, seed=seed, use_cache=False)
    assert gate.ok and not gate.gate_window_expanded
    assert gate.effective_gate_start_date == str(days[-max(122, round(years * 252)) - seed].date())
    raw = factor._get_raw_data_for_factor()
    cutoff = pd.Timestamp(gate.truncation_cutoffs[0])
    prefix = factor.calculate_factor(raw.loc[raw.date <= cutoff])
    raw.loc[raw.date > cutoff, "close"] *= 1e6
    pd.testing.assert_frame_equal(factor.calculate_factor(raw).loc[:cutoff], prefix)


@pytest.mark.parametrize("prepared", [False, True], ids=["panel", "prepared_refetch"])
def test_window_clips_by_exchange_session(prepared):
    days = pd.bdate_range("2018-01-02", periods=6 * 252)
    cal = SessionCalendar.from_verified_sessions(days, days[0], days[-1])
    raw = pd.DataFrame({"date": days.tz_localize("Asia/Shanghai").tz_convert("UTC"),
                        "code": "A", "close": np.arange(len(days), dtype=float)})
    bounds, chunk_days = [], []

    class Factor(FactorBase):
        CAUSAL_VECTORIZED = True
        DATA_FREQUENCY = OUTPUT_FREQUENCY = "1d"

        def _get_raw_data_for_factor(self):
            return raw.copy()

        def _get_prepared_stock_chunk_spec(self):
            def prepare(data):
                chunk_days.extend(data.date.dt.tz_convert("Asia/Shanghai").dt.tz_localize(None))
                return data

            return (prepare, self.calculate_factor, "session_clip", 0) if prepared else None

        def calculate_factor(self, data):
            out = data.pivot(index="date", columns="code", values="close")
            out.index = out.index.tz_convert("Asia/Shanghai").tz_localize(None)
            bounds.extend(out.index)
            return out

    pool = (dict(use_dynamic_pool=True, dynamic_pool_mode="raw", stock_pools_by_period={str(days[0].date()): ["A"]})
            if prepared else dict(stock_pool=["A"]))
    factor = Factor(None, "zone", str(days[0].date()), str(days[-2].date()),
                    **pool, data_bindings={}, pit_enabled=False, session_calendar=cal)
    gate = verify_factor_causality(factor, causal_gate_window_years=0.5, use_cache=False)
    assert gate.ok and min(bounds) == pd.Timestamp(gate.effective_gate_start_date)
    assert max(bounds) == pd.Timestamp(factor.end_date)
    assert set(bounds) == set(days[-127:-1])
    if prepared:
        assert "prepared_chunk_spec" in gate.checks_performed
        assert set(chunk_days) == set(bounds)


@pytest.mark.parametrize("missing,expected", [(150, 3.0), (125, 3.0), (756, 5.0), (1512, "full")])
def test_empty_tail_expands_to_observed_history(missing, expected):
    days = pd.bdate_range("2018-01-02", periods=6 * 252)
    cal = SessionCalendar.from_verified_sessions(days, days[0], days[-1])
    raw = pd.DataFrame({"date": days[:-missing], "code": "A",
                        "close": np.arange(len(days) - missing, dtype=float)})

    class Factor(FactorBase):
        CAUSAL_VECTORIZED = True

        def _get_raw_data_for_factor(self):
            return raw.loc[raw.date.between(self.start_date, self.end_date)].copy()

        def calculate_factor(self, data):
            return data.pivot(index="date", columns="code", values="close")

    factor = Factor(None, "sparse", str(days[0].date()), str(days[-1].date()),
                    stock_pool=["A"], data_bindings={}, pit_enabled=False, session_calendar=cal)
    gate = verify_factor_causality(factor, causal_gate_window_years=0.5, use_cache=False)
    assert gate.gate_window_expanded and gate.effective_gate_window_years == expected
    assert gate.gate_window_expansion_reason == "insufficient_observed_cutoffs"
    assert factor.start_date == str(days[0].date())
    if raw.empty:
        assert not gate.ok and gate.failure_reason == "insufficient_observed_cutoffs"
    else:
        assert gate.ok and sum(r["completed"] for r in gate.effective_truncation_comparisons) >= 3


@pytest.mark.parametrize("pit_enabled", [False, True])
def test_warmup_does_not_count(pit_enabled):
    factor, days = _window_panel("clean", 40)
    factor.pit_enabled = pit_enabled
    calc = type(factor).calculate_factor

    def sparse(self, data):
        out = calc(self, data)
        keep = (out.index < days[-504]) | (out.index == days[-2])
        return out.where(keep[:, None])

    type(factor).calculate_factor = sparse
    gate = verify_factor_causality(factor, use_cache=False)
    assert gate.ok and gate.gate_window_expanded
    assert gate.effective_gate_window_years == 3.0
    assert gate.gate_window_expansion_reason == "insufficient_truncation_comparisons"
    active = days[-756:-504].union(days[-2:-1])
    for row in (*gate.effective_truncation_comparisons, *gate.effective_pit_comparisons):
        assert row["valid_finite_count"] == (active <= pd.Timestamp(row["cutoff"])).sum()


def test_warmup_violation_still_rejects():
    factor, _ = _window_panel("clean", 40)
    calc = factor.calculate_factor

    def leak(data):
        out = calc(data)
        out.iloc[0] = data.date.max().dayofyear
        return out

    factor.calculate_factor = leak
    gate = verify_factor_causality(factor, use_cache=False)
    assert not gate.ok and not gate.gate_window_expanded
    assert gate.failure_reason == "lookahead_truncation_mismatch"


def test_warmup_does_not_count_bar(tmp_path, monkeypatch):
    from backtest_and_analysis.evaluation import causal_gate as cg

    monkeypatch.setattr(cg, "MIN_CAUSAL_GATE_TARGET_SESSIONS", 4)
    days = ("2026-01-01", "2026-01-10")
    slot, _ = _build_dense_declarative_slot(tmp_path, days=days, instruments=("BTC-USD",))

    class Bar(FactorBase):
        CAUSAL_VECTORIZED = True
        WARMUP_SESSIONS = 2

        def calculate_factor(self, data):
            ts = data.timestamp_utc
            keep = (ts.dt.day < 7) | ((ts.dt.day == 10) & (ts.dt.hour == 22))
            return data[["timestamp_utc", "instrument_id"]].assign(factor_value=data.close.where(keep))

    factor = Bar(None, "bar", *days, stock_pool=["BTC-USD"], slot=slot,
                 data_frequency="60min", analysis_mode="time_series")
    gate = verify_factor_causality(factor, causal_gate_window_years=0.01, use_cache=False)
    assert gate.ok and gate.gate_window_expanded and gate.effective_gate_window_years == "full"
    assert gate.gate_window_expansion_reason == "insufficient_truncation_comparisons"


def test_rebalance_pool_narrow_window_expands_on_insufficient_cutoffs():
    days = pd.bdate_range("2018-01-02", periods=6 * 252)
    cal = SessionCalendar.from_verified_sessions(days, days[0], days[-1])
    raw = pd.concat([
        pd.DataFrame({"date": days, "code": c, "close": 100.0 + np.arange(len(days)) * (1 + i), "factor": 1.0})
        for i, c in enumerate(("A", "B"))
    ], ignore_index=True)
    pools = {f"{yr}-01-15": (["A", "B"] if yr % 2 == 0 else ["A"]) for yr in range(2018, 2024)}

    class AnnualRebal(FactorBase):
        CAUSAL_VECTORIZED = True
        def _get_rebalance_pool_spec(self):
            return {"window_bars": 5, "warmup_calendar_days": 15, "rebalance_only": True}
        def _get_raw_data_for_factor(self):
            return raw.loc[raw["date"].between(self.start_date, self.end_date)].copy()
        def calculate_factor(self, data):
            return data.pivot(index="date", columns="code", values="close").sort_index().pct_change(fill_method=None)

    fac = AnnualRebal(None, "rebal", str(days[0].date()), str(days[-1].date()),
                      use_dynamic_pool=True, dynamic_pool_mode="factor",
                      stock_pools_by_period=pools, pit_enabled=True, data_bindings={}, session_calendar=cal)
    gate = verify_factor_causality(fac, causal_gate_window_years=0.5, use_cache=False)
    assert gate.ok and gate.gate_window_expanded and gate.effective_gate_window_years == 3.0
    assert gate.gate_window_expansion_reason == "insufficient_observed_cutoffs"


@pytest.mark.parametrize("years", [None, "full"])
def test_window_without_required_bfill_evidence_rejects(years):
    factor, _ = _window_panel("constant")
    factor.pit_enabled = False

    def calc(data):
        if data.close.isna().any():
            raise ValueError("factor kernel requires finite close")
        return data.pivot(index="date", columns="code", values="close").bfill()

    factor.calculate_factor = calc
    report = verify_factor_causality(factor, causal_gate_window_years=years, use_cache=False)
    assert report.effective_gate_window_years == "full"
    assert not report.ok and report.causal_passed is False and not report.fast_path_allowed
    assert report.failure_reason == "bfill_nan_probe_skipped:ValueError"
    assert "bfill_nan_probe_skipped:ValueError" in report.checks_performed


@pytest.mark.parametrize("years", [None, "full"])
def test_short_window_no_finite_output(years):
    factor, days = _window_panel("empty")
    factor.start_date = str(days[-378].date())
    kw = dict(causal_gate_window_years=years, use_cache=False)
    gate = verify_factor_causality(factor, **kw)
    batch = batch_verify_factor_causality([factor], **kw).results[0]
    assert gate.semantic_summary() == batch.semantic_summary()
    assert gate.causal_passed is gate.fast_path_allowed is False
    assert not gate.ok and gate.failure_reason == "insufficient_gate_evidence"


@pytest.mark.parametrize("years", [None, "full"])
def test_sparse_window_exhausted(years):
    factor, days = _window_panel("clean")
    factor.pit_enabled = False
    raw = factor._get_raw_data_for_factor().iloc[:2]
    factor._get_raw_data_for_factor = lambda: raw.loc[raw.date.between(factor.start_date, factor.end_date)].copy()
    factor.calculate_factor = lambda data: data.pivot(index="date", columns="code", values="close")
    gate = verify_factor_causality(factor, causal_gate_window_years=years, use_cache=False)
    assert gate.gate_window_expanded == (years is None) and gate.effective_gate_window_years == "full"
    assert sum(r["completed"] for r in gate.effective_truncation_comparisons) == 1
    assert not gate.ok and not gate.fast_path_allowed and gate.failure_reason == "insufficient_gate_evidence"


@pytest.mark.parametrize("years", [None, "full"])
@pytest.mark.parametrize("sessions", [8, 121, 122, 252])
def test_short_history_uses_declared_sessions(years, sessions):
    factor, days = _window_panel("constant")
    factor.start_date = str(days[-sessions].date())
    raw = factor._get_raw_data_for_factor().iloc[-8:]
    factor._get_raw_data_for_factor = lambda: raw.copy()

    def rolling(data):
        prices = data.pivot(index="date", columns="code", values="close")
        return prices / prices.rolling(7).mean()

    factor.calculate_factor = rolling
    gate = verify_factor_causality(factor, causal_gate_window_years=years, use_cache=False)
    assert sum(r["completed"] for r in gate.effective_truncation_comparisons) == 1
    assert sum(r["completed"] for r in gate.effective_pit_comparisons) == 1
    assert gate.ok is (sessions < 122)
    if not gate.ok:
        assert gate.failure_reason == "insufficient_gate_evidence"


@pytest.mark.parametrize("case", ["plain", "missing_evidence", "target_only", "lookahead"])
def test_custom_panel_without_pit_comparisons(case, monkeypatch):
    factor, days = _window_panel("constant")
    factor.start_date = str(days[-8].date())
    raw = factor._get_raw_data_for_factor().rename(columns={"close": "value"})
    if case == "missing_evidence":
        # A present adjustment column still requires actual PIT comparisons.
        monkeypatch.setattr("backtest_and_analysis.evaluation.causal_gate._mutate_global_factor_scale",
                            lambda *args: (None, False))
    else:
        raw = raw.drop(columns="factor")
    factor._get_raw_data_for_factor = lambda: raw.copy()

    def calculate(data):
        values = data.pivot(index="date", columns="code", values="value")
        if case == "target_only":
            return values.tail(1)
        return values.shift(-1) if case == "lookahead" else values

    factor.calculate_factor = calculate
    gate = verify_factor_causality(factor, use_cache=False)
    assert not gate.effective_pit_comparisons
    assert gate.ok is gate.fast_path_allowed is (case == "plain")
    if case == "plain":
        assert sum(row["completed"] for row in gate.effective_truncation_comparisons) == 3
        assert "bfill_nan_probe" in gate.checks_performed
    elif case == "missing_evidence":
        assert gate.failure_reason == "insufficient_gate_evidence"
    elif case == "lookahead":
        assert gate.failure_reason == "lookahead_truncation_mismatch"


@pytest.mark.parametrize("pit_enabled", [True, False])
def test_target_only_needs_panel_pit_replay(pit_enabled):
    factor, days = _window_panel("constant")
    factor.start_date = str(days[-8].date())
    factor.pit_enabled = pit_enabled

    def tail(data):
        prices = data.pivot(index="date", columns="code", values="close")
        return (prices / prices.expanding().max()).tail(1)

    factor.calculate_factor = tail
    kw = dict(n_truncations=2, use_cache=False)
    gate = verify_factor_causality(factor, **kw)
    batch = batch_verify_factor_causality([factor], **kw).results[0]
    assert gate.semantic_summary() == batch.semantic_summary()
    assert gate.effective_pit_comparisons == batch.effective_pit_comparisons
    assert gate.ok is pit_enabled
    if pit_enabled:
        assert all(row["skipped_reason"] == "missing_target" for row in gate.effective_truncation_comparisons)
        assert any(row["completed"] for row in gate.effective_pit_comparisons)
        assert len(factor.get_factor_values(force_recalculate=True)) == 8
        assert factor.last_performance_metrics["pit_execution_mode"] == "pit_replay"
    else:
        assert not gate.fast_path_allowed


@pytest.mark.parametrize("empty_prefix", [False, True])
def test_late_prefix_cannot_prime_earlier_truncation(empty_prefix):
    days = pd.bdate_range("2024-01-02", periods=30)
    data = pd.DataFrame(dict(date=days, code="A", close=100.0, factor=1.0))
    calendar = SessionCalendar.from_verified_sessions(days, days[0], days[-1])

    class CachedAnchor(FactorBase):
        CAUSAL_VECTORIZED = True

        def _get_raw_data_for_factor(self):
            return data.copy()

        def calculate_factor(self, raw):
            anchor = getattr(self, "_anchor", float(raw.date.iloc[min(14, len(raw) - 1)].dayofyear))
            if len(raw) >= 15:
                self._anchor = anchor
            out = raw.pivot(index="date", columns="code", values="close") * 0 + anchor
            if empty_prefix and len(raw) >= 15:
                # Supplementation must not discard the mismatch on the replaced prefix.
                out.iloc[:10] = np.nan
            return out

    factor = CachedAnchor(None, "anchor", "2024-01-02", "2024-02-12", stock_pool=["A"],
                          pit_enabled=False, data_bindings={}, session_calendar=calendar)
    result = verify_factor_causality(factor, n_truncations=3, use_cache=False)
    assert not result.fast_path_allowed
    assert result.failure_reason == "lookahead_truncation_mismatch"


@pytest.mark.parametrize("dynamic", [False, True])
def test_late_prefix_cannot_prime_bar_truncation(tmp_path, dynamic):
    if dynamic:
        slot, start, end, pool = _make_dyn_5m_gate_slot(tmp_path, n_days=2, const_factor=True)
        kwargs = dict(data_frequency="5m", session_view="RTH", pit_enabled=True)
    else:
        start, end, pool = "2026-01-05", "2026-01-07", ["BTC-USD", "ETH-USD"]
        slot, _ = _build_dense_declarative_slot(tmp_path, days=(start, end), frequency="60min")
        kwargs = dict(data_frequency="60min", pit_enabled=False)

    class CachedBar(FactorBase):
        CAUSAL_VECTORIZED = True

        def calculate_factor(self, data):
            length = data.timestamp_utc.nunique()
            threshold = 4 if dynamic else 36
            anchor = getattr(self, "_anchor", float(min(length, threshold)))
            if length >= threshold:
                self._anchor = anchor
            return data[["timestamp_utc", "instrument_id"]].assign(factor_value=anchor)

    factor = CachedBar(None, "anchor", start, end, stock_pool=pool, slot=slot, analysis_mode="cross_sectional", **kwargs)
    gate = verify_factor_causality(factor, n_truncations=3, use_cache=False)
    assert not gate.fast_path_allowed and gate.failure_reason == "lookahead_truncation_mismatch"


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("target_value,expected", [(np.nan, 0), (2.0, 1)])
def test_bar_window_counts_per_instrument_session(reverse, target_value, expected):
    from backtest_and_analysis.evaluation import causal_gate as cg

    stamp = pd.Timestamp("2026-01-02 20:00", tz="UTC")
    grid = pd.DataFrame({"timestamp_utc": [stamp, stamp], "instrument_id": ["A", "B"],
                         "session_id": ["2026-01-02", "2026-01-05"],
                         "factor_value": [1.0, target_value], cg._AVAILABLE: stamp})
    keys = ["timestamp_utc", "instrument_id"]
    values = grid[[*keys, "factor_value"]]
    comparison = values.iloc[::-1].reset_index(drop=True) if reverse else values
    state = cg._new_gate_state()
    state["window"] = cg._GateWindow(2.0, "2026-01-02", "2026-01-06", target="2026-01-05")
    cg._set_target_times(state, grid)
    cg._record_compare(state, values, comparison, keys=keys, cutoff=stamp,
                       check_type="random_time_truncation", reason="lookahead_truncation_mismatch",
                       rtol=1e-10, atol=1e-12)
    assert state["reason"] is None
    assert list(state["truncation"].values()) == [expected]

    counts = {stamp.isoformat(): 0}
    passed, *_ = cg._compare_long_values(
        values, comparison, keys=keys, sampled_targets=grid, target_keys=state["target_keys"],
        cutoff_label=stamp.isoformat(), check_type="pit_replay_sample_comparison",
        counts=counts, rtol=1e-10, atol=1e-12,
    )
    assert passed and list(counts.values()) == [expected]
    changed = comparison.copy()
    changed.loc[changed.instrument_id == "A", "factor_value"] = 9.0
    cg._record_compare(state, values, changed, keys=keys, cutoff=stamp, interior_pit=True,
                       check_type="global_factor_scale_probe", reason="lookahead_global_factor_scale_mismatch",
                       rtol=1e-10, atol=1e-12)
    assert state["reason"] == "lookahead_global_factor_scale_mismatch"
    assert list(state["pit"].values()) == [expected]


def test_gate_window_order():
    from backtest_and_analysis.evaluation.causal_gate import _gate_windows

    factor, _ = _window_panel("clean")
    factor.start_date, factor.end_date = "2026-01-09", "2026-01-05"
    with pytest.raises(ValueError, match="start_date"):
        _gate_windows(factor, "full")
    factor.start_date = factor.end_date
    assert _gate_windows(factor, "full")[0].short_history


@pytest.mark.parametrize("scale", np.geomspace(0.01, 100, 20))
def test_sparse_event_daily_bar_scale_parity(scale):
    from backtest_and_analysis.evaluation import causal_gate as cg

    days = pd.to_datetime(["2023-09-29", "2023-10-02", "2023-10-31", "2023-12-01",
                           "2023-12-29", "2024-01-02", "2024-01-03", "2024-01-04"])
    panel = pd.DataFrame([(d, s, 100., 1.) for d in days for s in "ABC"],
                         columns=["date", "code", "close", "factor"])
    panel.loc[panel.date >= days[2], "factor"] = 1.01
    panel.loc[panel.date >= days[5], "close"] = 160.
    panel.loc[(panel.date == days[1]) & (panel.code == "A"), "close"] = 900.
    panel.loc[panel.date == days[-1], ["close", "factor"]] = [5000., 4.]
    panel["close"] *= scale
    panel["factor"] /= scale
    bar = panel.rename(columns={"date": "session_id", "code": "instrument_id"})
    bar = pd.concat([bar.assign(hour=12, close=10.), bar.assign(hour=24)]).sample(frac=1, random_state=7)
    times = bar.session_id.dt.tz_localize("UTC") + pd.to_timedelta(bar.hour, unit="h")
    for raw, clock in ((panel, panel.date), (bar, times)):
        cuts = sorted(clock.unique().tolist()) if clock.dt.tz else list(days)
        periods = cg._bar_period_cutoffs(raw, clock, cuts)
        ends = cuts[1::2] if clock.dt.tz else cuts
        assert periods == [ends[4], ends[0], ends[2]]
        events = cg._sparse_events(raw, clock, cuts[:-1], "factor", [ends[3]], periods, cuts[:-1])
        assert events == dict(pool=ends[3], ex=ends[2], period=ends[4], shock=ends[5])


def test_sparse_event_no_price_and_active_budget():
    from backtest_and_analysis.evaluation import causal_gate as cg

    days = list(pd.bdate_range("2024-01-02", periods=12))
    raw = pd.DataFrame(dict(date=days, code="A", factor=[1.] * 11 + [2.]))
    assert cg._sparse_events(raw, raw.date, days[:-1], "factor", [], [], days[:-1]) == {}
    selected = [*days[3:8], days[-2]]
    assert cg._supplement_active_cutoffs(selected, days[2:-1], [], [], 3, np.random.default_rng(0)) == selected


@pytest.mark.parametrize("gap_index", [1, 18, -1])
def test_bar_gap_pin_does_not_displace_default_random_cutoff(gap_index):
    from backtest_and_analysis.evaluation import causal_gate as cg

    active = list(pd.bdate_range("2024-05-01", periods=20))
    gap = active[gap_index]
    events = dict(pool=active[3], ex=active[7], period=active[10], shock=active[14])
    rng = np.random.default_rng(0)
    pool, period = [events["pool"]], [events["period"]]
    priority = cg._build_truncation_priority(active, primary=pool, secondary=[gap], period=period)
    state = {}
    initial = cg._initial_truncations(active, 3, rng, [gap, *priority], state=state)
    anchor = gap if gap != active[-1] else pool[0]
    draw, = set(initial) - {anchor, active[-1]}
    assert state["truncation_draw"] == draw
    first = cg._bar_pre_eval(initial, [gap])
    assert first == (draw if gap != active[-1] else pool[0])
    base = cg._supplement_active_cutoffs(initial, active, [], period, 3, rng,
                                        preserve_priority=[*pool, gap, *period],
                                        pinned_cutoffs=cg._pin_comparable_prefix(first, active))
    final = cg._cover_events({}, base, events, active, pinned=gap, gaps=[gap])
    assert set(final) == {draw, active[-1], *events.values()}
    actual = cg._cover_events(state, base, events, active, pinned=first, gaps=[gap])
    assert cg._including_pre_eval(actual, first, replay=False) == final


@pytest.mark.parametrize("freq, last", [("h", "23:00"), ("30min", "23:30")])
def test_midnight_bar_period_keeps_natural_month_end_pit_anchor(freq, last):
    from backtest_and_analysis.evaluation import causal_gate as cg

    cuts = pd.date_range("2025-12-29 01:00", "2026-01-08", freq=freq, tz="UTC").tolist()
    times = pd.Series(cuts)
    clock = pd.DataFrame({"session_id": (times - pd.Timedelta(seconds=1)).dt.strftime("%Y-%m-%d")})
    periods = cg._bar_period_cutoffs(clock, times, cuts)
    assert periods[0] == pd.Timestamp("2026-01-01 00:00", tz="UTC")
    active = cuts[:-1]
    trunc = [cuts[25], periods[0], cuts[-2]]
    points = cg._build_interior_pit_pts([], periods, active[len(active) // 2],
                                       trunc, n_pit_samples=5, active=active)
    assert len(points) == 5
    assert pd.Timestamp(f"2025-12-31 {last}", tz="UTC") in points


@pytest.mark.parametrize("position", range(5))
def test_panel_batch_each_interior_scale_point(position):
    from backtest_and_analysis.evaluation.causal_gate import batch_verify_factor_causality

    def make():
        factor, days = _window_panel("clean")
        factor.start_date = str(days[-80].date())
        return factor

    reference = verify_factor_causality(make(), use_cache=False)
    assert reference.ok and len(set(reference.pit_sample_cutoffs)) == 5
    anchor = pd.Timestamp(reference.pit_sample_cutoffs[position])
    attack = make()
    raw = attack._get_raw_data_for_factor()
    nominal = raw.loc[raw.date == anchor, "factor"].item()
    calc = attack.calculate_factor

    def conditional(data):
        out = calc(data)
        if data.attrs.get("pit_as_of") == anchor and data.date.max() == anchor:
            out.iloc[-1] += data.factor.iloc[-1] - nominal
        return out

    attack.calculate_factor = conditional
    result = batch_verify_factor_causality([make(), attack], use_cache=False)
    assert result.results[0].ok
    assert result.results[1].failure_reason == "lookahead_global_factor_scale_mismatch"


@pytest.mark.parametrize("warmup_day", [True, False])
def test_panel_batch_bfill_both_windows(warmup_day):
    from backtest_and_analysis.evaluation.causal_gate import batch_verify_factor_causality

    days = pd.bdate_range("2024-01-02", periods=20)
    raw = pd.DataFrame(dict(date=days, code="A", close=np.arange(20.) + 10))
    start = days[12]

    class Daily(FactorBase):
        CAUSAL_VECTORIZED = True
        WARMUP_SESSIONS = 12

        def _get_raw_data_for_factor(self):
            return raw.copy()

        def calculate_factor(self, data):
            x = data.pivot(index="date", columns="code", values="close")
            return x.mask(
                np.broadcast_to(((x.index < start) == warmup_day)[:, None], x.shape), x.bfill(),
            )

    factors = [Daily(None, str(i), str(start.date()), str(days[-1].date()), stock_pool=["A"],
                     data_bindings={}, pit_enabled=False) for i in range(2)]
    batch = batch_verify_factor_causality(factors, use_cache=False)
    assert [r.failure_reason for r in batch.results] == ["lookahead_bfill_nan_probe_mismatch"] * 2


@pytest.mark.parametrize("with_dummy_adj_factor", [False, True])
def test_sparse_ex_uses_configured_pit_column(with_dummy_adj_factor):
    """NERE-3980 CB-5: configured pit_factor_column takes precedence over adj_factor in ex-date scan."""
    days = pd.bdate_range("2024-01-02", periods=22)
    raw = pd.DataFrame(
        [(d, s, float(10 + i + 30 * (s == "B"))) for i, d in enumerate(days) for s in "AB"],
        columns=["date", "code", "close"],
    )
    frame = raw.assign(factor=np.where(raw.date >= days[9], 2.0, 1.0))
    if with_dummy_adj_factor:
        frame = frame.assign(adj_factor=1.0)

    class ExProbe(FactorBase):
        CAUSAL_VECTORIZED = True

        def _get_raw_data_for_factor(self):
            return frame.copy()

        def calculate_factor(self, data):
            x = data.pivot(index="date", columns="code", values="close")
            x = x / x.rolling(2, min_periods=1).mean()
            if days[10] in x.index:
                x.loc[days[9], "A"] += 1.0
            return x

    factor = ExProbe(
        None, "ex_pit_col", "2024-01-02", "2024-01-31",
        stock_pool=["A", "B"], data_bindings={},
        pit_enabled=True, pit_factor_column="factor",
    )
    gate = verify_factor_causality(factor, use_cache=False, causal_gate_window_years="full")
    assert gate.failure_reason == "lookahead_truncation_mismatch", gate
    assert "event_cutoff:ex:2024-01-15T00:00:00:completed" in gate.checks_performed


@pytest.mark.parametrize("rebalance,use_batch,pit_window", [
    (True, False, None),
    (True, True, None),
    (True, False, 15),
    (False, False, None),
])
def test_declarative_rebalance_dynamic_pool_pit_i7_g2_6(rebalance, use_batch, pit_window):
    """NERE-3981 CB-6 (I1/I7): declarative rebalance + dynamic pool + PIT skips direct_pool prefix slicing."""
    from backtest_and_analysis.evaluation.causal_gate import batch_verify_factor_causality

    days = pd.bdate_range("2024-01-02", periods=30)
    stocks = ["a", "b", "c", "d"]
    rows = []
    for i, d in enumerate(days):
        fv = 2.0 if i >= 12 else 1.0
        for j, s in enumerate(stocks):
            # Vary returns across stocks and days so cross-sectional ranks differ across pool sizes.
            adj_close = 10.0 + (i + 1) * (0.4 + 0.25 * j) + ((i * (j + 2)) % 5) * 0.7
            rows.append((d, s, adj_close / fv, 100.0 * fv, fv))
    raw = pd.DataFrame(rows, columns=["date", "code", "close", "volume", "factor"])
    pools = {
        str(days[0].date()): ["a", "b"],
        str(days[10].date()): ["a", "b", "c"],
        str(days[20].date()): ["a", "b", "c", "d"],
    }

    class CrossSectionRank(FactorBase):
        CAUSAL_VECTORIZED = True
        FACTOR_CONTRACT = {"price_scale_invariant": True}
        PIT_WINDOW_SESSIONS = pit_window

        def _get_raw_data_for_factor(self):
            return raw.loc[raw["code"].isin(self.all_stocks)].copy()

        def calculate_factor(self, data):
            p = data.pivot(index="date", columns="code", values="close").sort_index()
            ret = p / p.shift(1)
            if not rebalance:
                in_pool = self._filter_data_by_pools(data).pivot(index="date", columns="code", values="close").reindex_like(p)
                ret = ret.where(in_pool.notna())
            return ret.rank(axis=1, pct=True)

    if rebalance:
        CrossSectionRank._get_rebalance_pool_spec = lambda self: {
            "window_bars": 5, "rebalance_only": True,
        }

    def make(name):
        return CrossSectionRank(
            None, name, str(days[0].date()), str(days[-1].date()),
            use_dynamic_pool=True, stock_pools_by_period=pools,
            dynamic_pool_mode="factor", data_bindings={}, pit_enabled=True,
        )

    if use_batch:
        batch = batch_verify_factor_causality([make("rebal_a"), make("rebal_b")], use_cache=False)
        for res in batch.results:
            assert res.ok is True, res
            assert res.price_scale_invariant is True, res
        return

    gate = verify_factor_causality(make("rebal_single"), use_cache=False, causal_gate_window_years="full")
    assert gate.ok is True, gate
    assert gate.price_scale_invariant is True, gate

    if not rebalance:
        # Guard that direct_pool=True still constrains PIT/truncation prefix universe to prevent future pool peeking.
        class PeekFuturePool(CrossSectionRank):
            def calculate_factor(self, data):
                p = data.pivot(index="date", columns="code", values="close").sort_index()
                out = (p / p.shift(1)).rank(axis=1, pct=True)
                if "d" in p.columns and days[5] in out.index:
                    out.loc[days[5], "a"] += 1.0
                return out

        leaky = PeekFuturePool(
            None, "direct_pool_peek", str(days[0].date()), str(days[-1].date()),
            use_dynamic_pool=True, stock_pools_by_period=pools,
            dynamic_pool_mode="factor", data_bindings={}, pit_enabled=True,
        )
        bad = verify_factor_causality(leaky, use_cache=False, causal_gate_window_years="full")
        assert bad.causal_passed is False, bad

