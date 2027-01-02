"""Causal gate side-channel DB guard, warmup anti-dilution, and rebalance pool spec tests."""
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


def _create_side_channel_test_db(db_path: Path) -> None:
    from calendar_test_support import seed_calendar
    from market_db_samples import declare_market_db

    dates = pd.bdate_range("2024-01-02", "2024-01-16")
    rows_d = [(d.date(), c, 10.0 + i * 0.1, 10.0 + i * 0.1, 10.0 + i * 0.1, 10.0 + i * 0.1, 100.0, 1000.0, 1.0, 0) for i, d in enumerate(dates) for c in ("000001.XSHE", "600000.XSHG")]
    rows_5m = [(f"{d:%Y-%m-%d} {tm}", c, 10.0 + i * 0.1, 10.0 + i * 0.1, 10.0 + i * 0.1, 10.0 + i * 0.1, 100, 1000.0, 1.0) for i, d in enumerate(dates) for tm in ("09:35:00", "15:00:00") for c in ("000001.XSHE", "600000.XSHG")]
    with duckdb.connect(str(db_path)) as conn:
        declare_market_db(conn, "cn_equity"); seed_calendar(conn, "2024-01-01", "2024-01-31")
        conn.execute("CREATE TABLE price_data_daily (date DATE, stock_code VARCHAR, open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, volume DOUBLE, money DOUBLE, factor DOUBLE, paused BIGINT)")
        conn.executemany("INSERT INTO price_data_daily VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows_d)
        conn.execute("CREATE TABLE price_data_5m (date TIMESTAMP, stock_code VARCHAR, open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, volume BIGINT, money DOUBLE, factor DOUBLE)")
        conn.executemany("INSERT INTO price_data_5m VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", rows_5m)
        conn.execute("CREATE TABLE dividend_events (stock_code VARCHAR, a_ex_dividend_date DATE, bonus_ratio_rmb DOUBLE)")
        conn.execute("INSERT INTO dividend_events VALUES ('000001.XSHE', DATE '2024-01-04', 10.0)")


def _probe_side_db(self_obj: FactorBase, db_path: Path, *, bare: bool = False, swallow: bool = False, via_framework: bool = False) -> None:
    from utils.data_store import connect_read_only
    try:
        if via_framework:
            self_obj._fetch_raw_data(["close"], table_name="price_data_daily")
        elif bare:
            with duckdb.connect(str(db_path), read_only=True) as conn: conn.execute("SELECT COUNT(*) FROM dividend_events").fetchone()
        else:
            with connect_read_only(db_path) as conn: conn.execute("SELECT COUNT(*) FROM dividend_events").fetchone()
    except Exception:
        if not swallow: raise


def _assert_side_channel_rejected(res: CausalGateResult) -> None:
    assert (res.ok, res.causal_passed, res.status, res.resolved_mode, res.failure_reason) == (False, False, "failed_rejected", "rejected", "unverifiable_side_channel_db_read")
    assert "side_channel_db_read_guard" in res.checks_performed
    validate_causal_gate_evidence(res.to_dict())


@pytest.mark.parametrize("surface", [
    "calc_connect_read_only", "calc_swallow_connect_read_only", "calc_swallow_bare_duckdb_connect",
    "calc_via_fetch_raw_data", "cache_inputs_connect_read_only", "cache_inputs_via_fetch_raw_data",
    "prepared_chunk_spec_db_read", "prepare_chunk_swallow_db_read", "calculate_prepared_via_fetch_raw",
    "custom_raw_connect_ro", "custom_raw_bare_swallow", "custom_bars_connect_ro", "custom_bars_bare_swallow",
])
def test_causal_gate_rejects_panel_side_channel_db_reads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, surface: str) -> None:
    """(C3-C5): reject side-channel DB reads in panel/dynamic-bar compute, cache, prepared, and reader hooks."""
    monkeypatch.delenv("QUANT_DATA_BINDINGS", raising=False)
    db_path, cache_dir, is_bars = tmp_path / "side_channel.duckdb", tmp_path / "gate_cache", surface.startswith("custom_bars")
    _create_side_channel_test_db(db_path)
    _calc_prep = lambda df: df.pivot(index="date", columns="code", values="close")

    class _AttackPanelFactor(FactorBase):
        CAUSAL_VECTORIZED = True
        def _get_raw_data_for_factor(self):
            df = self._fetch_raw_data(["close"], table_name="price_data_daily")
            if surface.startswith("custom_raw"): _probe_side_db(self, db_path, bare="bare" in surface, swallow="swallow" in surface)
            return df
        if is_bars:
            def _fetch_market_bars(self, *args, **kwargs):
                bars = super()._fetch_market_bars(*args, **kwargs)
                _probe_side_db(self, db_path, bare="bare" in surface, swallow="swallow" in surface)
                return bars
        def _get_cache_inputs(self) -> dict[str, Any]:
            if surface.startswith("cache_inputs_"): _probe_side_db(self, db_path, via_framework=surface.endswith("fetch_raw_data"))
            return {"surface": surface}
        def _get_prepared_stock_chunk_spec(self):
            if surface == "prepared_chunk_spec_db_read": _probe_side_db(self, db_path)
            elif surface == "prepare_chunk_swallow_db_read": return (lambda c: (_probe_side_db(self, db_path, swallow=True), c)[1], _calc_prep, "panel", 1)
            elif surface == "calculate_prepared_via_fetch_raw": return (lambda c: c, lambda p: (_probe_side_db(self, db_path, via_framework=True), _calc_prep(p))[1], "panel", 1)
            return None
        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            if surface.startswith("calc_"): _probe_side_db(self, db_path, bare="bare" in surface, swallow="swallow" in surface, via_framework=surface.endswith("fetch_raw_data"))
            return data[["timestamp_utc", "instrument_id"]].assign(factor_value=data["close"]) if is_bars else data.pivot(index="date", columns="code", values="close")

    factor = _AttackPanelFactor(
        None, f"atk_{surface}", "2024-01-02", "2024-01-16", stock_pool=["000001.XSHE", "600000.XSHG"],
        duckdb_path=str(db_path), data_bindings={}, use_duckdb_cache=False, cache_dir=str(cache_dir), slot=None,
        data_frequency="5m" if is_bars else "daily", analysis_mode="time_series" if is_bars else None, pit_enabled=not is_bars,
    )
    try:
        res = verify_factor_causality(factor, n_truncations=2, use_cache=surface.startswith("cache_inputs_"))
    finally:
        factor.close()
    _assert_side_channel_rejected(res)
    assert not any(cache_dir.rglob("*.json"))


@pytest.mark.parametrize("slot_case", ["init_incremental_state", "step_incremental", "legal_panel"])
def test_causal_gate_side_channel_slot_and_legal_baseline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, slot_case: str) -> None:
    """(C4/C6): reject incremental DB hooks and verify legal _fetch_raw_data panel passes."""
    from utils.data_store import connect_read_only
    if slot_case == "legal_panel":
        monkeypatch.delenv("QUANT_DATA_BINDINGS", raising=False)
        db_path = tmp_path / "legal_panel.duckdb"
        _create_side_channel_test_db(db_path)
        class _LegalFactor(FactorBase):
            CAUSAL_VECTORIZED = True
            def _get_raw_data_for_factor(self): return self._fetch_raw_data(["close"], table_name="price_data_daily")
            def calculate_factor(self, data): return data.pivot(index="date", columns="code", values="close")
        factor = _LegalFactor(None, "legal_panel", "2024-01-02", "2024-01-16", stock_pool=["000001.XSHE", "600000.XSHG"], duckdb_path=str(db_path), data_bindings={}, use_duckdb_cache=False, cache_dir=str(tmp_path / "legal_cache"), slot=None)
        try: res = verify_factor_causality(factor, n_truncations=2, use_cache=True)
        finally: factor.close()
        assert (res.ok, res.causal_passed, res.status, res.resolved_mode) == (True, True, "passed", "vectorized")
        with connect_read_only(db_path) as conn: assert conn.execute("SELECT COUNT(*) FROM price_data_daily").fetchone()[0] > 0
        return
    slot, _ = _build_dense_declarative_slot(tmp_path / f"slot_{slot_case}", frequency="60min")
    db_extra = tmp_path / "extra.duckdb"
    with duckdb.connect(str(db_extra)) as conn:
        conn.execute("CREATE TABLE dividend_events (x INTEGER); INSERT INTO dividend_events VALUES (1)")
    class _SlotCheater(FactorBase):
        def calculate_factor(self, data): return data[["timestamp_utc", "instrument_id"]].assign(factor_value=data["close"])
        def init_incremental_state(self):
            if slot_case == "init_incremental_state": _probe_side_db(self, db_extra, bare=True, swallow=True)
            return {}
        def step_incremental(self, state, bar_slice):
            if slot_case == "step_incremental": _probe_side_db(self, db_extra, bare=True, swallow=True)
            return bar_slice[["timestamp_utc", "instrument_id"]].assign(factor_value=bar_slice["close"])
    factor = _SlotCheater(None, f"slot_{slot_case}", "2026-01-05", "2026-01-06", stock_pool=["BTC-USD", "ETH-USD"], slot=slot, data_frequency="60min", analysis_mode="time_series", slot_execution_mode="incremental", cache_dir=None)
    try: res = verify_factor_causality(factor, requested_mode="incremental", n_truncations=2, use_cache=False)
    finally: factor.close()
    _assert_side_channel_rejected(res)


def test_side_channel_db_guard_b1_concurrent_and_b2_preheld_conn_and_b3_cache_sticky(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """(B1-B3): refcounted concurrent guard, existing-connection/slot boundaries, and sticky cache checks."""
    import threading
    from utils.data_store import SideChannelDbReadError, side_channel_db_guard

    monkeypatch.delenv("QUANT_DATA_BINDINGS", raising=False)
    db_path = tmp_path / "b123.duckdb"
    _create_side_channel_test_db(db_path)

    barrier, b_err = threading.Barrier(2), []
    def _wa():
        with side_channel_db_guard(): barrier.wait(timeout=5)
    def _wb():
        with side_channel_db_guard() as st:
            barrier.wait(timeout=5); ta.join(timeout=5)
            try: duckdb.connect(str(db_path), read_only=True)
            except SideChannelDbReadError: b_err.append(st.tripped)
    ta, tb = threading.Thread(target=_wa), threading.Thread(target=_wb)
    ta.start(); tb.start(); tb.join(timeout=5)
    assert b_err == [True]
    with duckdb.connect(str(db_path), read_only=True) as conn: assert conn.execute("SELECT COUNT(*) FROM dividend_events").fetchone()[0] == 1

    with duckdb.connect(str(db_path), read_only=True) as pre_conn:
        for mode in ("calc_preheld_swallow", "calc_aux_reader", "calc_feed_reader", "raw_extra_conn", "raw_db_conn_swallow"):
            class _ConnCheater(FactorBase):
                CAUSAL_VECTORIZED = True
                def __init__(self, *a, **kw):
                    super().__init__(*a, **kw)
                    if mode == "raw_extra_conn": self._extra_conn = pre_conn
                def _get_raw_data_for_factor(self):
                    df = self._fetch_raw_data(["close"], table_name="price_data_daily")
                    if mode == "raw_extra_conn": self._extra_conn.execute("SELECT COUNT(*) FROM dividend_events").fetchone()
                    elif mode == "raw_db_conn_swallow":
                        try: self.db_connection.execute("SELECT COUNT(*) FROM dividend_events").fetchone()
                        except Exception: pass
                    return df
                def calculate_factor(self, data):
                    try:
                        if mode == "calc_preheld_swallow": self.db_connection.execute("SELECT COUNT(*) FROM dividend_events").fetchone()
                        elif mode == "calc_aux_reader": self.slot.aux_features.read_factor_panel(self, ["close"], "date", "stock_code", "price_data_daily", "")
                        elif mode == "calc_feed_reader": self.slot.bar_feed.read_factor_panel(self, ["close"], "date", "stock_code", "price_data_daily", "")
                    except Exception:
                        if mode != "calc_preheld_swallow": raise
                    return data.pivot(index="date", columns="code", values="close")
            fb2 = _ConnCheater(pre_conn, f"b2_{mode}", "2024-01-02", "2024-01-16", stock_pool=["000001.XSHE", "600000.XSHG"], data_bindings={}, use_duckdb_cache=False, cache_dir=None)
            _assert_side_channel_rejected(verify_factor_causality(fb2, n_truncations=2, use_cache=False)); fb2.close()

        class _LegalPreConn(FactorBase):
            CAUSAL_VECTORIZED = True
            def _get_raw_data_for_factor(self): return self._fetch_raw_data(["close"], table_name="price_data_daily")
            def calculate_factor(self, data): return data.pivot(index="date", columns="code", values="close")
        f_legal = _LegalPreConn(pre_conn, "b2_legal", "2024-01-02", "2024-01-16", stock_pool=["000001.XSHE", "600000.XSHG"], data_bindings={}, use_duckdb_cache=False, cache_dir=None)
        try:
            r_legal = verify_factor_causality(f_legal, n_truncations=2, use_cache=False)
            assert (r_legal.ok, r_legal.causal_passed, r_legal.status, r_legal.resolved_mode) == (True, True, "passed", "vectorized")
        finally: f_legal.close()

        from backtest_and_analysis.evaluation.causal_gate import _guard_side_channel_db_reads
        from utils.duckdb_adapter import get_data_adapter
        s_adapter = get_data_adapter(duckdb_path=str(db_path), data_bindings={}, use_cache=False)
        raw_ac, bar_res = s_adapter._get_connection(), threading.Barrier(2)
        fa = _LegalPreConn(pre_conn, "sa", "2024-01-02", "2024-01-16", stock_pool=["000001.XSHE", "600000.XSHG"], data_bindings={}, use_duckdb_cache=False, cache_dir=None)
        fb = _LegalPreConn(None, "sb", "2024-01-02", "2024-01-16", stock_pool=["000001.XSHE", "600000.XSHG"], slot=fa.slot, use_duckdb_cache=False, cache_dir=None)
        s_slot, fa._duckdb_adapter, fb._duckdb_adapter = fa.slot, s_adapter, s_adapter
        caught: list[bool] = []
        def _ga():
            with side_channel_db_guard() as sa, _guard_side_channel_db_reads(fa, sa): bar_res.wait(timeout=5)
        def _gb():
            with side_channel_db_guard() as sb, _guard_side_channel_db_reads(fb, sb):
                bar_res.wait(timeout=5); t_ga.join(timeout=5)
                for fn in (lambda: s_slot.bar_feed.connection.execute("SELECT 1").fetchone(), lambda: s_adapter._conn.execute("SELECT 1").fetchone()):
                    try: fn()
                    except SideChannelDbReadError: caught.append(sb.tripped)
        t_ga, t_gb = threading.Thread(target=_ga), threading.Thread(target=_gb)
        t_ga.start(); t_gb.start(); t_gb.join(timeout=5)
        assert caught == [True, True] and s_slot.bar_feed.connection is pre_conn and s_adapter._conn is raw_ac
        assert pre_conn.execute("SELECT 1").fetchone() == (1,) and raw_ac.execute("SELECT 1").fetchone() == (1,)
        fa.close(); fb.close(); s_adapter.close()

        from types import SimpleNamespace
        from utils.data_store import (
            _GuardedConnectionProxy,
            _restore_factor_conn_attrs,
            _wrap_factor_conn_attrs,
            guard_connection_proxy,
            trusted_framework_db_read,
        )
        with side_channel_db_guard() as st_t2:
            proxy = guard_connection_proxy(pre_conn)
            with trusted_framework_db_read():
                exec_fn, rel, cur = proxy.execute, proxy.sql("SELECT 1"), proxy.cursor()
            t2_caught: list[bool] = []
            for probe_fn in (lambda: exec_fn("SELECT 1"), lambda: rel.fetchall(), lambda: cur.execute("SELECT 1")):
                try: probe_fn()
                except SideChannelDbReadError: t2_caught.append(st_t2.tripped)
            assert t2_caught == [True, True, True]

        with duckdb.connect(":memory:") as orig2:
            holder = SimpleNamespace(connection=pre_conn)
            dummy = SimpleNamespace(slot=SimpleNamespace(bar_feed=holder, aux_features=None))
            s1 = _wrap_factor_conn_attrs(dummy)
            p1 = holder.connection
            assert isinstance(p1, _GuardedConnectionProxy)
            holder.connection = orig2
            s2 = _wrap_factor_conn_attrs(dummy)
            p2 = holder.connection
            assert isinstance(p2, _GuardedConnectionProxy) and p2 is not p1
            _restore_factor_conn_attrs(s1)
            assert holder.connection is p2
            with side_channel_db_guard() as st_t3:
                try: holder.connection.execute("SELECT 1")
                except SideChannelDbReadError: pass
                assert st_t3.tripped is True
            _restore_factor_conn_attrs(s2)
            assert holder.connection is orig2

    for adapter_attr in ("_get_connection", "_conn"):
        class _AdapterConnCheater(FactorBase):
            CAUSAL_VECTORIZED = True
            def _get_raw_data_for_factor(self):
                df = self._fetch_raw_data(["close"], table_name="price_data_daily")
                conn_obj = self._duckdb_adapter._get_connection() if adapter_attr == "_get_connection" else self._duckdb_adapter._conn
                conn_obj.execute("SELECT COUNT(*) FROM dividend_events").fetchone()
                return df
            def calculate_factor(self, data): return data.pivot(index="date", columns="code", values="close")
        fa_chk = _AdapterConnCheater(None, f"b2_{adapter_attr}", "2024-01-02", "2024-01-16", stock_pool=["000001.XSHE", "600000.XSHG"], duckdb_path=str(db_path), data_bindings={}, use_duckdb_cache=False, cache_dir=None)
        assert fa_chk._duckdb_adapter._conn is None
        _assert_side_channel_rejected(verify_factor_causality(fa_chk, n_truncations=2, use_cache=False)); fa_chk.close()

    dates, stocks, mg_db, _ = _setup_managed_gate(tmp_path)
    extra_b3 = (
        "CALLS, MODE = {'c': 0}, 'post'\n"
        "def _probe(s):\n    from utils.data_store import connect_read_only\n    try:\n"
        "        if MODE == 'post':\n            with connect_read_only(s.duckdb_path) as c: c.execute('SELECT 1').fetchone()\n"
        "        else: s._fetch_raw_data(['close'], table_name='price_data')\n    except Exception: pass\n"
    )
    f_cls, f_mod = _write_and_load_factor(tmp_path / "b3_mod.py", extra_b3 + _factor_src(
        extra="def _get_cache_inputs(self):\n        if MODE == 'post':\n            CALLS['c'] += 1\n            if CALLS['c'] >= 2: _probe(self)\n        return {'m': 1}\n"
              "    def _get_prepared_stock_chunk_spec(self):\n"
              "        try:\n            v = open(f'{self.cache_dir}.flag').read()\n            open(f'{self.cache_dir}.flag', 'w').write('1')\n"
              "            if v == '1': _probe(self)\n        except FileNotFoundError: pass\n        return None\n"
    ))
    try:
        for b3_mode in ("post", "hit"):
            f_mod.MODE, f_mod.CALLS["c"], cdir = b3_mode, 0, tmp_path / f"c_{b3_mode}"
            if b3_mode == "hit":
                assert _gate_call(f_cls, "b3w", (dates, stocks, mg_db, cdir), pit_enabled=False)[0].ok is True
                assert list((cdir / "causal_gate_v2").glob("*.json"))
                Path(f"{cdir}.flag").write_text("0", encoding="utf-8")
            chk_res, chk = _gate_call(f_cls, "b3w", (dates, stocks, mg_db, cdir), pit_enabled=False, close=False)
            try: _assert_side_channel_rejected(chk_res); assert getattr(chk, "_causal_gate_passed", None) is False
            finally: chk.close()
            if b3_mode == "post": assert not any(cdir.rglob("*.json"))
    finally:
        sys.modules.pop(f_cls.__module__, None)


@pytest.mark.parametrize("explicit_analysis_mode", [None, "time_series"])
def test_legacy_5m_panel_factor_cli_preserves_panel_route_and_bar_default_i1(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    explicit_analysis_mode: Optional[str],
) -> None:
    """(I1): verify-factor-causality CLI preserves panel route for legacy 5m factors while Bar factors default to time_series."""
    import duckdb
    from market_db_samples import declare_market_db
    from slots.jq_ashare_local import build_jq_ashare_local
    from tools.agent_harness.handlers.causal_gate import _instantiate_gate_factor

    class _Legacy5mDailyPanelFactor(FactorBase):
        CAUSAL_VECTORIZED = True

        def __init__(self, *args, **kwargs):
            kwargs["data_frequency"] = "5m"
            super().__init__(*args, **kwargs)

        def _get_raw_data_for_factor(self) -> pd.DataFrame:
            return self._fetch_raw_data(["close", "volume"], table_name="price_data_5m")

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            if not {"date", "code"} <= set(data.columns):
                raise KeyError("legacy panel columns date/code required")
            df = data.loc[data["volume"].notna() & (data["close"] > 0)].copy()
            if df["date"].nunique() < 2:
                return pd.DataFrame()
            df["day"] = pd.to_datetime(df["date"]).dt.normalize()
            daily_last = df.sort_values("date").groupby(["day", "code"])["close"].last().unstack("code")
            return daily_last.rolling(2, min_periods=2).mean()

    class _BarNative5mFactor(FactorBase):
        pass

    def _seed_5m(conn: duckdb.DuckDBPyConnection, *, tail_multiplier: float = 1.0) -> None:
        declare_market_db(conn, "cn_equity")
        conn.execute("""CREATE TABLE price_data_5m (
            stock_code VARCHAR, date TIMESTAMP,
            open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE,
            volume BIGINT, money DOUBLE, factor DOUBLE)""")
        conn.execute("""CREATE TABLE price_data_daily (
            stock_code VARCHAR, date DATE,
            open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE,
            volume BIGINT, money DOUBLE, factor DOUBLE,
            paused BIGINT, high_limit DOUBLE, low_limit DOUBLE)""")
        rows_5m, rows_d = [], []
        for d_idx, day in enumerate(["2026-01-05", "2026-01-06", "2026-01-07", "2026-01-08"]):
            mult = tail_multiplier if d_idx == 3 else 1.0
            for code, base in [("000001.XSHE", 10.0), ("600000.XSHG", 20.0)]:
                px = (base + d_idx) * mult
                rows_5m.append((code, f"{day} 09:35:00", px, px + 0.1, px - 0.1, px, 100, px * 100, 1.0))
                rows_5m.append((code, f"{day} 14:55:00", px, px + 0.2, px - 0.1, px + 0.1, 200, (px + 0.1) * 200, 1.0))
                rows_d.append((code, day, px, px + 0.2, px - 0.1, px + 0.1, 300, (px + 0.1) * 300, 1.0, 0, px * 1.1, px * 0.9))
        # Suspended NA volume placeholder must work across both bar-grid and panel readers.
        rows_5m.append(("000001.XSHE", "2026-01-06 10:00:00", float("nan"), float("nan"), float("nan"), float("nan"), None, 0.0, 1.0))
        conn.executemany("INSERT INTO price_data_5m VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", rows_5m)
        conn.executemany("INSERT INTO price_data_daily VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows_d)

    db_file = tmp_path / "cli_legacy.duckdb"
    with duckdb.connect(str(db_file)) as conn_file:
        _seed_5m(conn_file, tail_multiplier=1.0)

    if explicit_analysis_mode is None:
        legacy_py = tmp_path / "legacy_5m_panel_factor.py"
        legacy_py.write_text(
            "import pandas as pd\n"
            "from utils.factor_base import FactorBase\n"
            "class Legacy5mCliFactor(FactorBase):\n"
            "    CAUSAL_VECTORIZED = True\n"
            "    def __init__(self, *args, **kwargs):\n"
            "        kwargs['data_frequency'] = '5m'\n"
            "        super().__init__(*args, **kwargs)\n"
            "    def _get_raw_data_for_factor(self):\n"
            "        return self._fetch_raw_data(['close', 'volume'], table_name='price_data_5m')\n"
            "    def calculate_factor(self, data):\n"
            "        if not {'date', 'code'} <= set(data.columns):\n"
            "            raise KeyError('code/date required')\n"
            "        df = data.loc[data['volume'].notna() & (data['close'] > 0)].copy()\n"
            "        if df['date'].nunique() < 2:\n"
            "            return pd.DataFrame()\n"
            "        df['day'] = pd.to_datetime(df['date']).dt.normalize()\n"
            "        return df.sort_values('date').groupby(['day', 'code'])['close'].last().unstack('code').rolling(2, min_periods=2).mean()\n",
            encoding="utf-8",
        )
        proc = _run_cli_inprocess(
            capsys, monkeypatch,
            "verify-factor-causality",
            "--factor", str(legacy_py),
            "--slot", "jq_ashare_local",
            "--slot-db", str(db_file),
            "--start-date", "2026-01-05",
            "--end-date", "2026-01-08",
            "--instruments", "000001.XSHE,600000.XSHG",
            "--output-root", str(tmp_path / "out_cli"),
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert json.loads(proc.stdout)["metrics"]["causal_gate"]["status"] == "passed"

        # Omitted --analysis-mode still defaults Bar-native factors to time_series bar_grid=True.
        with duckdb.connect(str(db_file), read_only=True) as ro:
            slot_ro = build_jq_ashare_local(ro, start="2026-01-05", end="2026-01-08")
            fake_args = type("Args", (), {"analysis_mode": None, "frequency": None, "view": "ETH", "slot_execution_mode": None})()
            bar_fac = _instantiate_gate_factor(
                _BarNative5mFactor,
                start_date="2026-01-05", end_date="2026-01-08",
                instruments=["000001.XSHE"], slot=slot_ro, frequency="5m", args=fake_args,
            )
            assert bar_fac._frequency_route.bar_grid is True and bar_fac.analysis_mode == "time_series"
            # Explicit canonical --frequency 5min keeps bar_grid=True and analysis_mode=='time_series' even on subclasses overriding _get_raw_data_for_factor.
            class _DualCanonicalPanelFactor(FactorBase):
                def _get_raw_data_for_factor(self) -> pd.DataFrame:
                    return self._fetch_raw_data(["close", "volume"], table_name="price_data_5m")

            class _LegacyDailyPanelFactor(FactorBase):
                def __init__(self, *args, **kwargs):
                    kwargs["data_frequency"] = "daily"
                    super().__init__(*args, **kwargs)

                def _get_raw_data_for_factor(self) -> pd.DataFrame:
                    return self._fetch_raw_data(["close"], table_name="price_data_daily")

            canon_args = type("Args", (), {"analysis_mode": None, "frequency": "5min", "view": "ETH", "slot_execution_mode": None})()
            canon_fac = _instantiate_gate_factor(
                _DualCanonicalPanelFactor,
                start_date="2026-01-05", end_date="2026-01-08",
                instruments=["000001.XSHE"], slot=slot_ro, frequency="5min", args=canon_args,
            )
            assert canon_fac._frequency_route.bar_grid is True and canon_fac.analysis_mode == "time_series"

            daily_fac = _instantiate_gate_factor(
                _LegacyDailyPanelFactor,
                start_date="2026-01-05", end_date="2026-01-08",
                instruments=["000001.XSHE"], slot=slot_ro, frequency="1d", args=fake_args,
            )
            assert daily_fac.analysis_mode == "time_series"

    with duckdb.connect(":memory:") as conn_a, duckdb.connect(":memory:") as conn_b:
        _seed_5m(conn_a, tail_multiplier=1.0)
        _seed_5m(conn_b, tail_multiplier=5.0)
        slot_a = build_jq_ashare_local(conn_a, start="2026-01-05", end="2026-01-08")
        slot_b = build_jq_ashare_local(conn_b, start="2026-01-05", end="2026-01-08")

        if explicit_analysis_mode is None:
            fac_a = _Legacy5mDailyPanelFactor(
                None, "legacy_e1_a", "2026-01-05", "2026-01-08",
                stock_pool=["000001.XSHE", "600000.XSHG"], slot=slot_a,
                data_frequency="1d", analysis_mode=None,
            )
            fac_b = _Legacy5mDailyPanelFactor(
                None, "legacy_e1_b", "2026-01-05", "2026-01-08",
                stock_pool=["000001.XSHE", "600000.XSHG"], slot=slot_b,
                data_frequency="1d", analysis_mode=None,
            )
            assert fac_a._frequency_route.bar_grid is False
            gate_a = verify_factor_causality(fac_a, use_cache=False)
            gate_b = verify_factor_causality(fac_b, use_cache=False)
            assert gate_a.ok is True and gate_b.ok is True
            out_a = fac_a.get_factor_values(force_recalculate=True)
            out_b = fac_b.get_factor_values(force_recalculate=True)
            cutoff = pd.Timestamp("2026-01-07")
            pd.testing.assert_frame_equal(out_a.loc[out_a.index <= cutoff], out_b.loc[out_b.index <= cutoff])
        else:
            bar_fac = _BarNative5mFactor(
                None, "bar_native", "2026-01-05", "2026-01-08",
                stock_pool=["000001.XSHE"], slot=slot_a, data_frequency="5m", analysis_mode=explicit_analysis_mode,
            )
            assert bar_fac._frequency_route.bar_grid is True


def _seed_warmup_ashare_db(conn: duckdb.DuckDBPyConnection, dates: pd.DatetimeIndex, stocks: list[str], *, scale: float = 1.0, split_idx: int | None = None) -> None:
    rng = np.random.default_rng(19)
    rows = []
    for si, code in enumerate(stocks):
        px = (20.0 + si * 5.0) * np.exp(np.cumsum(rng.normal(0.001, 0.015, size=len(dates))))
        for di, d in enumerate(dates):
            fac = 2.0 if (split_idx is not None and di >= split_idx) else 1.0
            rows.append((d, code, float(px[di] * scale / fac), float(1000.0 * fac / scale), fac))
    conn.register("src_warmup", pd.DataFrame(rows, columns=["date", "stock_code", "close", "volume", "factor"]))
    conn.execute("CREATE OR REPLACE TABLE price_data_daily AS SELECT * FROM src_warmup")


@pytest.mark.parametrize("variant", ["causal", "warmup_shift_neg1", "output_shift_neg1", "output_full_mean", "output_bfill"])
def test_warmup_causal_gate_anti_dilution_c2(variant: str) -> None:
    """C2 (I1): Long warmup keeps truncation probes in output window and rejects warmup/output lookahead."""
    dates = SessionCalendar("XSHG", "2024-01-02", "2024-04-15").sessions()[:50]
    stocks = ["000001.XSHE", "000002.XSHE", "000003.XSHE"]
    win_start, win_end = str(dates[40].date()), str(dates[-1].date())
    start_ts = pd.Timestamp(win_start)

    class _WarmupGateFactor(FactorBase):
        CAUSAL_VECTORIZED, WARMUP_SESSIONS = True, 40
        def _get_raw_data_for_factor(self) -> pd.DataFrame: return self._fetch_raw_data(["close"], table_name="price_data")
        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            c = data.pivot(index="date", columns="code", values="close").sort_index()
            out = c / c.rolling(20, min_periods=20).mean()
            mask = out.index >= start_ts
            if variant == "warmup_shift_neg1": out.loc[~mask] = (c.shift(-1) / c).loc[~mask]
            elif variant == "output_shift_neg1": out.loc[mask] = (c.shift(-1) / c).loc[mask]
            elif variant == "output_full_mean": out.loc[mask] = c.mean(axis=0).to_numpy()
            elif variant == "output_bfill": out.loc[mask] = c.bfill().loc[mask]
            return out

    with duckdb.connect(":memory:") as conn:
        _seed_warmup_ashare_db(conn, dates, stocks, split_idx=44)
        fac = _WarmupGateFactor(conn, f"c2_{variant}", win_start, win_end, stock_pool=stocks, pit_enabled=True)
        gate = verify_factor_causality(fac, n_truncations=2, n_pit_samples=3, seed=42)
        if variant == "causal":
            assert gate.ok is True and gate.causal_passed is True
            assert any(pd.Timestamp(ts) >= start_ts for ts in gate.truncation_cutoffs)
        else:
            assert gate.ok is False and gate.causal_passed is False


@pytest.mark.parametrize("seed", [1, 5])
def test_warmup_does_not_remove_month_end_probe_b2(seed: int) -> None:
    """B2 (I1): Supplementing active output cutoffs retains month-end / warmup truncation probes."""
    dates, stock = SessionCalendar("XSHG", "2024-01-02", "2024-03-22").sessions(), "000001.XSHE"

    class MonthEndLeak(FactorBase):
        CAUSAL_VECTORIZED = True
        def _get_raw_data_for_factor(self) -> pd.DataFrame: return self._fetch_raw_data(["close"], table_name="price_data")
        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            w = data.pivot(index="date", columns="code", values="close").sort_index()
            w.loc[w.index.is_month_end] = w.shift(-1).loc[w.index.is_month_end]
            return w

    with duckdb.connect(":memory:") as c:
        c.register("src", pd.DataFrame(dict(date=dates, stock_code=stock, close=np.arange(len(dates), dtype=float) + 100.0)))
        c.execute("CREATE TABLE price_data_daily AS SELECT * FROM src")
        long_f = MonthEndLeak(c, "long", "2024-01-02", "2024-03-22", stock_pool=[stock], pit_enabled=False)
        short_f = MonthEndLeak(c, "short", "2024-03-11", "2024-03-22", stock_pool=[stock], pit_enabled=False)
        short_f.WARMUP_SESSIONS = 43
        for f in (long_f, short_f):
            g = verify_factor_causality(f, n_truncations=2, n_pit_samples=3, seed=seed)
            assert not g.ok and not g.causal_passed and g.failure_reason == "lookahead_truncation_mismatch"


@pytest.mark.parametrize("warmup,start", [(0, "2024-01-02"), (3, "2024-01-05")])
def test_warmup_preserves_bfill_probe_at_min_rows(warmup: int, start: str) -> None:
    """B2-R2 (I1): MIN_REQUIRED_ROWS equal to raw rows must still run future/bfill probes."""
    dates, stock = pd.bdate_range("2024-01-02", periods=6), "000001.XSHE"

    class Bfill(FactorBase):
        CAUSAL_VECTORIZED, MIN_REQUIRED_ROWS = True, 6
        def _get_raw_data_for_factor(self) -> pd.DataFrame: return self._fetch_raw_data(["close"], table_name="price_data")
        def calculate_factor(self, d: pd.DataFrame) -> pd.DataFrame:
            return d.pivot(index="date", columns="code", values="close").sort_index().bfill()

    with duckdb.connect(":memory:") as c:
        c.register("src", pd.DataFrame(dict(date=dates, stock_code=stock, close=np.arange(6, dtype=float) + 10.0)))
        c.execute("CREATE TABLE price_data_daily AS SELECT * FROM src")
        f = Bfill(c, "bfill", start, "2024-01-09", stock_pool=[stock], pit_enabled=False)
        f.WARMUP_SESSIONS = warmup
        assert len(f._get_raw_data_for_factor()) == 6
        g = verify_factor_causality(f, n_truncations=2, n_pit_samples=3, seed=42, use_cache=False)
        assert not g.ok and not g.causal_passed and g.failure_reason == "lookahead_bfill_nan_probe_mismatch"


@pytest.mark.parametrize("periods,min_rows,warmup", [(10, 8, 0), (10, 8, 4), (6, 6, 0), (6, 6, 2)])
@pytest.mark.parametrize("variant", ["ratio_causal", "ratio_leaky", "avail_causal", "avail_leaky", "guarded_tail_error"])
def test_warmup_pit_min_rows_nan_probe(periods: int, min_rows: int, warmup: int, variant: str) -> None:
    """B2-R3 (I1): PIT NaN probe recovers when verifiable (N=10, M=8) and fails closed for N=M=6."""
    dates, stock = pd.bdate_range("2024-01-02", periods=periods), "000001.XSHE"
    leaky = variant in ("ratio_leaky", "avail_leaky", "guarded_tail_error")

    class GuardedFactor(FactorBase):
        CAUSAL_VECTORIZED, MIN_REQUIRED_ROWS = True, min_rows

        def _get_raw_data_for_factor(self) -> pd.DataFrame:
            return self._fetch_raw_data(["close"], table_name="price_data")

        def calculate_factor(self, d: pd.DataFrame) -> pd.DataFrame:
            if len(d) < self.MIN_REQUIRED_ROWS:
                return pd.DataFrame()
            c = d.pivot(index="date", columns="code", values="close").sort_index()
            if variant == "guarded_tail_error" and c.tail(2).isna().all().all():
                raise ValueError("terminal data missing")
            if variant.startswith("avail_"):
                return (c.bfill() if leaky else c.ffill()).notna().astype(float)
            return (c.bfill() if leaky else c.ffill()) / c.ffill()

    with duckdb.connect(":memory:") as conn:
        conn.register("src", pd.DataFrame(dict(date=dates, stock_code=stock, close=np.arange(periods, dtype=float) + 10.0, factor=1.0)))
        conn.execute("CREATE TABLE price_data_daily AS SELECT * FROM src")
        f = GuardedFactor(conn, "gf", str(dates[warmup].date()), str(dates[-1].date()), stock_pool=[stock], pit_enabled=True)
        f.WARMUP_SESSIONS = warmup
        g = verify_factor_causality(f, n_truncations=2, n_pit_samples=3, seed=42, use_cache=False)
        if periods > min_rows:
            assert g.ok == g.causal_passed == (not leaky) and "bfill_nan_probe" in g.checks_performed
            if leaky:
                assert g.failure_reason == "lookahead_bfill_nan_probe_mismatch"
        else:
            assert not g.ok and not g.causal_passed
            assert g.failure_reason == "insufficient_observed_cutoffs"
            assert "bfill_nan_probe_unverifiable:min_required_rows" in g.checks_performed


@pytest.mark.parametrize("exec_mode", ["auto", "pit_replay"])
def test_warmup_declarative_panel_parity_b1(tmp_path: Path, exec_mode: str) -> None:
    """B1 (I1/I2): Non-legacy declarative panel keeps warmup history in vectorized and pit_replay."""
    slot, _ = _build_dense_declarative_slot(tmp_path, days=("2024-02-12", "2024-02-23"), frequency="1d", instruments=("BTC-USD",))

    class Roll(FactorBase):
        CAUSAL_VECTORIZED = True
        def _get_raw_data_for_factor(self) -> pd.DataFrame: return self._fetch_raw_data(["close"], table_name="price_data")
        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            return data.pivot(index="date", columns="code", values="close").rolling(3).mean()

    kw = dict(stock_pool=["BTC-USD"], slot=slot, data_frequency="1d", analysis_mode=None, pit_enabled=False)
    long_f = Roll(None, "long", "2024-02-12", "2024-02-23", **kw)
    short_f = Roll(None, "short", "2024-02-19", "2024-02-23", slot_execution_mode=exec_mode, **kw)
    short_f.WARMUP_SESSIONS = 3
    assert short_f._get_raw_data_for_factor().date.min() == pd.Timestamp("2024-02-16")
    for f in (long_f, short_f):
        assert verify_factor_causality(f, n_truncations=2, n_pit_samples=3, seed=42).ok
    expected = long_f.get_factor_values(force_recalculate=True).loc["2024-02-19":]
    actual = short_f.get_factor_values(force_recalculate=True)
    assert short_f.start_date == "2024-02-19"
    pd.testing.assert_frame_equal(actual, expected, rtol=1e-12, atol=1e-12)


def test_warmup_calendar_resolution_c4(tmp_path: Path) -> None:
    """C4 (I2): Calendar-driven warmup across holidays and graceful fallback on short override calendars."""
    from market_db_samples import declare_market_db
    from utils.factor_core.legacy_storage import _resolve_warmup_start_date

    class _DummyWarmup(FactorBase):
        WARMUP_SESSIONS = 5
        def _get_raw_data_for_factor(self) -> pd.DataFrame: return pd.DataFrame()
        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame: return pd.DataFrame()

    # 2024-02-19 is first XSHG session after Spring Festival; 5 previous sessions start at 2024-02-02.
    with duckdb.connect(":memory:") as conn:
        f_mem = _DummyWarmup(conn, "cal_mem", "2024-02-19", "2024-02-23", stock_pool=["000001.XSHE"], pit_enabled=False)
        assert _resolve_warmup_start_date(f_mem) == "2024-02-02"

    db_file = tmp_path / "cal_profile.duckdb"
    with duckdb.connect(str(db_file)) as conn:
        declare_market_db(conn, "cn_equity")
        conn.execute("CREATE TABLE price_data_daily(date DATE, stock_code VARCHAR, close DOUBLE)")
    f_prof = _DummyWarmup(None, "cal_prof", "2024-02-19", "2024-02-23", stock_pool=["000001.XSHE"], duckdb_path=str(db_file), pit_enabled=False)
    try:
        assert _resolve_warmup_start_date(f_prof) == "2024-02-02"
    finally:
        f_prof.close()

    # Short override calendar falls back to earliest valid session <= start_date without crashing.
    short_cal = SessionCalendar("XSHG", "2024-02-06", "2024-02-23")
    f_short = _DummyWarmup(None, "cal_short", "2024-02-19", "2024-02-23", stock_pool=["000001.XSHE"], data_bindings={}, session_calendar=short_cal, pit_enabled=False)
    f_short.WARMUP_SESSIONS = 25
    resolved_short = _resolve_warmup_start_date(f_short)
    assert resolved_short == "2024-02-06" and resolved_short <= f_short.start_date

    # Non-legacy declarative slot with short calendar also falls back cleanly.
    decl_slot, _ = _build_dense_declarative_slot(tmp_path / "decl", days=("2024-02-12", "2024-02-23"), frequency="1d", instruments=("BTC-USD",))
    f_decl = _DummyWarmup(None, "cal_decl", "2024-02-19", "2024-02-23", stock_pool=["BTC-USD"], slot=decl_slot, data_frequency="1d", analysis_mode="cross_sectional", pit_enabled=False)
    f_decl.WARMUP_SESSIONS = 25
    assert _resolve_warmup_start_date(f_decl) == str(decl_slot.calendar.sessions()[0].date())


@pytest.mark.parametrize("pool_mode", ["factor", "raw"])
def test_warmup_dynamic_pool_no_backward_leak_c5(pool_mode: str) -> None:
    """C5 (I4): Dynamic pool masks output without leaking future pool membership back into warmup."""
    dates = SessionCalendar("XSHG", "2024-01-15", "2024-03-20").sessions()
    mar_dates = dates[dates >= pd.Timestamp("2024-03-01")][:10]
    all_dates = dates[dates <= mar_dates[-1]]
    stocks = ["000001.XSHE", "000002.XSHE"]
    win_start, win_end = str(mar_dates[0].date()), str(mar_dates[-1].date())

    class _DynWarmupFactor(FactorBase):
        CAUSAL_VECTORIZED = True
        WARMUP_SESSIONS = 20
        def _get_raw_data_for_factor(self) -> pd.DataFrame:
            return self._fetch_raw_data(["close"], table_name="price_data")
        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            c = data.pivot(index="date", columns="code", values="close").sort_index()
            return c / c.rolling(20, min_periods=20).mean()

    with duckdb.connect(":memory:") as conn:
        _seed_warmup_ashare_db(conn, all_dates, stocks)
        pools = {win_start: [stocks[0]], str(mar_dates[3].date()): [stocks[1]], str(mar_dates[6].date()): [stocks[0]]}
        fac = _DynWarmupFactor(
            conn, f"dyn_{pool_mode}", win_start, win_end,
            use_dynamic_pool=True, monthly_stock_pools=pools, dynamic_pool_mode=pool_mode, pit_enabled=False,
        )
        if pool_mode == "raw":
            raw = fac._get_raw_data_for_factor()
            raw_dates = pd.to_datetime(raw["date"])
            assert not raw.empty and raw_dates.min() >= pd.Timestamp(win_start)
            assert set(raw.loc[raw_dates < mar_dates[3], "code"].unique()) == {stocks[0]}
            assert set(raw.loc[(raw_dates >= mar_dates[3]) & (raw_dates < mar_dates[6]), "code"].unique()) == {stocks[1]}
            assert set(raw.loc[raw_dates >= mar_dates[6], "code"].unique()) == {stocks[0]}
        else:
            assert verify_factor_causality(fac, n_truncations=2, n_pit_samples=3, seed=42).ok
            out = fac.get_factor_values(force_recalculate=True)
            assert out.index.min() == mar_dates[0] and out.index.max() == mar_dates[-1]
            wide = conn.execute("SELECT date, stock_code, close FROM price_data_daily").df().pivot(index="date", columns="stock_code", values="close").sort_index()
            expected = (wide / wide.rolling(20, min_periods=20).mean()).loc[mar_dates]
            expected.loc[mar_dates[3:6], stocks[0]] = np.nan
            expected.loc[mar_dates[:3].append(mar_dates[6:]), stocks[1]] = np.nan
            assert np.isfinite(expected.loc[mar_dates[6], stocks[0]])
            pd.testing.assert_frame_equal(out.rename_axis(index=None, columns="stock_code").sort_index(axis=1), expected.sort_index(axis=1), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("bad_val", [-1, -100, True, False, "5", 2.5, None])
def test_warmup_sessions_validation_rejects_invalid_values_c6(bad_val: object) -> None:
    """C6: get_warmup_sessions() fails closed on bool, negative, and non-integer values."""
    class _BadWarmup(FactorBase):
        WARMUP_SESSIONS = bad_val
        def _get_raw_data_for_factor(self) -> pd.DataFrame: return pd.DataFrame()
        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame: return pd.DataFrame()

    fac = _BadWarmup(None, "bad_w", "2024-01-02", "2024-01-10", stock_pool=["000001.XSHE"], data_bindings={}, pit_enabled=False)
    with pytest.raises(ValueError, match="WARMUP_SESSIONS"):
        fac.get_warmup_sessions()


def test_warmup_i7_scale_invariance_and_cache_isolation_c6(tmp_path: Path) -> None:
    """C6 (I7): Price*k / Volume/k invariance and cache key isolation for WARMUP_SESSIONS."""
    from backtest_and_analysis.evaluation.causal_gate_cache import build_causal_gate_cache_key
    from backtest_and_analysis.factor_loader import FactorLoader
    from market_db_samples import declare_market_db
    from utils.data_revision import advance_revision

    dates = SessionCalendar("XSHG", "2024-01-02", "2024-04-01").sessions()[:30]
    stocks = ["000001.XSHE", "000002.XSHE"]
    win_start, win_end = str(dates[20].date()), str(dates[-1].date())
    f_py = tmp_path / "warmup_i7_factor.py"
    f_py.write_text(
        "import pandas as pd\n"
        "from utils.factor_base import FactorBase\n"
        "class WarmupI7Factor(FactorBase):\n"
        "    CAUSAL_VECTORIZED = True\n"
        "    WARMUP_SESSIONS = 20\n"
        "    def _get_cache_inputs(self):\n"
        "        return {'window': 10}\n"
        "    def _get_raw_data_for_factor(self):\n"
        "        return self._fetch_raw_data(['close', 'volume'], table_name='price_data')\n"
        "    def calculate_factor(self, data):\n"
        "        c = data.pivot(index='date', columns='code', values='close').sort_index()\n"
        "        v = data.pivot(index='date', columns='code', values='volume').sort_index()\n"
        "        return (c / c.rolling(10, min_periods=10).mean()) + (c * v) / 1e6\n",
        encoding="utf-8",
    )
    cls = FactorLoader.load_factor_class_from_file(str(f_py))[0]

    db_base = tmp_path / "i7_base.duckdb"
    with duckdb.connect(str(db_base)) as conn:
        declare_market_db(conn, "cn_equity")
        _seed_warmup_ashare_db(conn, dates, stocks, scale=1.0, split_idx=15)
        advance_revision(conn)

    cache_dir = tmp_path / "cache"
    f_base = cls(None, "i7_b", win_start, win_end, stock_pool=stocks, duckdb_path=str(db_base), cache_dir=str(cache_dir), pit_enabled=True)
    with duckdb.connect(":memory:") as mem_scaled:
        _seed_warmup_ashare_db(mem_scaled, dates, stocks, scale=3.7, split_idx=15)
        f_scaled = cls(mem_scaled, "i7_s", win_start, win_end, stock_pool=stocks, pit_enabled=True)
        f_scaled.CAUSAL_VECTORIZED = None
        try:
            gate = verify_factor_causality(f_base, n_truncations=1, n_pit_samples=2, seed=42, use_cache=False)
            assert gate.ok is True and gate.price_scale_invariant is True

            out_base = f_base.get_factor_values(force_recalculate=True)
            out_scaled = f_scaled.get_factor_values(force_recalculate=True)
            assert not out_base.empty and np.isfinite(out_base.to_numpy()).any()
            pd.testing.assert_frame_equal(out_base, out_scaled, check_exact=False, rtol=1e-12, atol=1e-12)

            raw = f_base._get_raw_data_for_factor()
            key_kw = dict(
                schema_version=CAUSAL_GATE_SCHEMA_VERSION, requested_mode="auto", candidate_mode="one_pass",
                n_truncations=1, n_pit_samples=2, seed=42, rtol=1e-10, atol=1e-12, on_failure="reject",
                chunk_size=None, has_pit_fallback=False, has_rev=True, rev_reason="test",
            )
            res_k20 = f_base._get_cache_key(raw)
            gate_k20 = build_causal_gate_cache_key(f_base, **key_kw)
            assert res_k20 is not None and gate_k20 is not None

            f_base.WARMUP_SESSIONS = 25
            res_k25 = f_base._get_cache_key(raw)
            gate_k25 = build_causal_gate_cache_key(f_base, **key_kw)
            assert res_k25 is not None and res_k25 != res_k20
            assert gate_k25 is not None and gate_k25 != gate_k20
        finally:
            f_base.close()


@pytest.mark.parametrize(("warmup", "variant"), [(0, "output_bfill"), (40, "output_bfill"), (40, "rolling35_full_bfill")])
def test_warmup_declarative_panel_bfill_anti_dilution(tmp_path: Path, warmup: int, variant: str) -> None:
    """CB-1 (I1): Non-legacy declarative panel warmup never dilutes bfill_nan_probe."""
    slot, _ = _build_dense_declarative_slot(
        tmp_path, days=("2024-01-02", "2024-02-20"), frequency="1d", instruments=("BTC-USD",),
    )
    sessions = slot.calendar.sessions()
    win_start, win_end = str(sessions[40].date()), str(sessions[49].date())
    start_ts = pd.Timestamp(win_start)

    class _DeclOutputBfill(FactorBase):
        CAUSAL_VECTORIZED, WARMUP_SESSIONS = True, warmup

        def _get_raw_data_for_factor(self) -> pd.DataFrame:
            return self._fetch_raw_data(["close"], table_name="price_data")

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            c = data.pivot(index="date", columns="code", values="close").sort_index()
            if variant == "rolling35_full_bfill":
                cb = c.bfill()
                return cb / cb.rolling(35, min_periods=35).mean()
            out = c / c.rolling(3, min_periods=3).mean()
            mask = out.index >= start_ts
            out.loc[mask] = (c.bfill() / c.bfill().rolling(3, min_periods=3).mean()).loc[mask]
            return out

    fac = _DeclOutputBfill(
        None, f"decl_bfill_{warmup}_{variant}", win_start, win_end,
        stock_pool=["BTC-USD"], slot=slot, data_frequency="1d", analysis_mode=None, pit_enabled=False,
    )
    gate = verify_factor_causality(fac, n_truncations=2, n_pit_samples=3, seed=42, use_cache=False)
    assert not gate.ok and not gate.causal_passed and gate.failure_reason == "lookahead_bfill_nan_probe_mismatch"


def test_warmup_declarative_dynamic_pit_future_factor_probe_anti_dilution(tmp_path: Path) -> None:
    """CB-1 (I1): Dynamic PIT declarative slot runs future_factor_probe in output window when warmup=40."""
    slot, _, _, pool = _make_dyn_5m_gate_slot(tmp_path, n_days=50, const_factor=True)
    sessions = slot.calendar.sessions()
    win_start, win_end = str(sessions[40].date()), str(sessions[49].date())
    start_ts = pd.Timestamp(win_start)

    class _DynWarmupFutureRatio(FactorBase):
        CAUSAL_VECTORIZED, WARMUP_SESSIONS = True, 40

        def _get_raw_data_for_factor(self) -> pd.DataFrame:
            return self._fetch_raw_data(["close", "factor"], table_name="price_data")

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            y = data.sort_values(["code", "date"])
            ratio = y.groupby("code").factor.transform("last") / y.groupby("code").factor.transform("first")
            d_naive = pd.to_datetime(y["date"]).dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()
            out = y.assign(v=np.where(d_naive >= start_ts, ratio, 1.0))
            return out.pivot(index="date", columns="code", values="v")

    fac = _DynWarmupFutureRatio(
        None, "dyn_w40_future", win_start, win_end,
        stock_pool=pool, slot=slot, data_frequency="5m", session_view="RTH", pit_enabled=True,
    )
    gate = verify_factor_causality(fac, n_truncations=2, n_pit_samples=3, seed=42, use_cache=False, on_failure="reject")
    assert not gate.ok and not gate.causal_passed and gate.failure_reason == "lookahead_future_factor_probe_mismatch"


@pytest.mark.parametrize(
    "bad_spec",
    [
        {"window_bars": 10, "hook": lambda df: df},
        {"window_bars": 10, "unknown_key": 1},
        {"rebalance_only": False},
        {"window_bars": 0},
        {"window_bars": -1},
        {"window_bars": True},
        {"window_bars": 5, "warmup_calendar_days": -5},
        {"window_bars": 5, "warmup_calendar_days": True},
        {"window_bars": np.timedelta64(1, "D")},
        {"window_bars": 1, "warmup_calendar_days": np.timedelta64(2, "ns")},
        {"window_bars": 5, "rebalance_only": 1},
        {"window_bars": 5, "use_last_available": "yes"},
        {"window_bars": 5, "combine_duplicate_dates": None},
        [10, False],
        (10, False),
        "bad",
        "__non_callable__",
        "__raises__",
        "__assertion__",
    ],
)
def test_rebalance_pool_spec_invalid_fails_closed_ce1(bad_spec: object) -> None:
    """CE-1: malformed, unknown-key, bool-as-int, callable, or raising _get_rebalance_pool_spec fails closed."""
    dates = pd.bdate_range("2024-01-02", periods=8)
    raw = pd.DataFrame({
        "date": list(dates) * 2,
        "code": ["000001.XSHE"] * 8 + ["000002.XSHE"] * 8,
        "close": [10.0 + i for i in range(8)] + [20.0 + i for i in range(8)],
        "factor": 1.0,
    })

    class _BadSpecFactor(FactorBase):
        def _get_raw_data_for_factor(self) -> pd.DataFrame:
            return raw.copy()

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            return data.pivot(index="date", columns="code", values="close").sort_index()

        def _get_rebalance_pool_spec(self):
            if isinstance(bad_spec, str) and bad_spec == "__raises__":
                raise RuntimeError("spec_boom")
            if isinstance(bad_spec, str) and bad_spec == "__assertion__":
                raise AssertionError("invalid configuration")
            return bad_spec

    if isinstance(bad_spec, str) and bad_spec == "__non_callable__":
        _BadSpecFactor._get_rebalance_pool_spec = None  # type: ignore[assignment]

    pools = {str(dates[4].date()): ["000001.XSHE", "000002.XSHE"]}
    fac = _BadSpecFactor(
        None, "ce1", str(dates[4].date()), str(dates[-1].date()),
        use_dynamic_pool=True, stock_pools_by_period=pools, data_bindings={}, pit_enabled=False,
    )
    gate = verify_factor_causality(fac, n_truncations=2, seed=42, use_cache=False)
    assert (gate.ok, gate.causal_passed, gate.status, gate.resolved_mode, gate.failure_reason) == (
        False, False, "failed_rejected", "rejected", "unverifiable_invalid_rebalance_pool_spec",
    )
    validate_causal_gate_evidence(gate.to_dict())
    fac_exec = _BadSpecFactor(
        None, "ce1_exec", str(dates[4].date()), str(dates[-1].date()),
        use_dynamic_pool=True, stock_pools_by_period=pools, data_bindings={}, pit_enabled=False,
    )
    with pytest.raises(ValueError):
        fac_exec.get_factor_values_unfiltered()


@pytest.mark.parametrize("use_cache", [False, True])
def test_rebalance_pool_spec_side_channel_db_and_override_ce2_ce3(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, use_cache: bool,
) -> None:
    """CE-2/CE-3: reject side-channel DB reads in _get_rebalance_pool_spec and keep blocked override rejection."""
    monkeypatch.delenv("QUANT_DATA_BINDINGS", raising=False)
    db_path, cache_dir = tmp_path / "rebal_sc.duckdb", tmp_path / "gate_cache"
    _create_side_channel_test_db(db_path)

    class _SideDbSpecFactor(FactorBase):
        CAUSAL_VECTORIZED = True

        def _get_raw_data_for_factor(self) -> pd.DataFrame:
            return self._fetch_raw_data(["close"], table_name="price_data_daily")

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            return data.pivot(index="date", columns="code", values="close").sort_index()

        def _get_rebalance_pool_spec(self):
            _probe_side_db(self, db_path, bare=True)
            return {"window_bars": 2, "rebalance_only": False}

    fac = _SideDbSpecFactor(
        None, "ce2", "2024-01-02", "2024-01-16",
        stock_pool=["000001.XSHE", "600000.XSHG"], duckdb_path=str(db_path),
        data_bindings={}, use_duckdb_cache=False, cache_dir=str(cache_dir), pit_enabled=True,
    )
    try:
        res = verify_factor_causality(fac, n_truncations=2, use_cache=use_cache)
    finally:
        fac.close()
    _assert_side_channel_rejected(res)
    assert not any(cache_dir.rglob("*.json"))

    class _OverriddenWithSpecFactor(FactorBase):
        def _get_raw_data_for_factor(self) -> pd.DataFrame:
            return pd.DataFrame({"date": pd.bdate_range("2024-01-02", periods=6), "code": "000001.XSHE", "close": np.arange(6, dtype=float) + 10.0})

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            return data.pivot(index="date", columns="code", values="close").sort_index()

        def _get_rebalance_pool_spec(self):
            return {"window_bars": 2, "rebalance_only": False}

        def get_factor_values_unfiltered(self, force_recalculate: bool = False) -> pd.DataFrame:
            return super().get_factor_values_unfiltered(force_recalculate=force_recalculate)

    ov_fac = _OverriddenWithSpecFactor(
        None, "ce3", "2024-01-02", "2024-01-09", stock_pool=["000001.XSHE"], data_bindings={}, pit_enabled=False,
    )
    ov_res = verify_factor_causality(ov_fac, n_truncations=2, use_cache=False)
    assert (ov_res.ok, ov_res.causal_passed, ov_res.failure_reason) == (False, False, "unverifiable_overridden_execution_path")


def test_rebalance_pool_spec_cache_invalidation_ce4(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """CE-4: editing _get_rebalance_pool_spec invalidates causal_gate_v2 cache key without touching calculate_factor."""
    from backtest_and_analysis.evaluation.causal_gate_cache import build_causal_gate_cache_key

    cold_runs, env = _track_cold_gates(monkeypatch), _setup_managed_gate(tmp_path)
    fpy = tmp_path / "rebal_cached_factor.py"
    src_10 = _factor_src(
        f"        return {_PIV}.pct_change(fill_method=None)",
        extra="def _get_rebalance_pool_spec(self): return {'window_bars': 10, 'rebalance_only': False}",
        cols="['close', 'volume']",
    )
    fpy.write_text(src_10, encoding="utf-8")
    g1, f1 = _gate_call((fpy, src_10), "ce4", env, close=False)
    g1_hit, f1_hit = _gate_call(type(f1), "ce4", env, close=False)
    assert g1.ok and g1_hit.ok and cold_runs[0] == 1 and "rebalance_pool_spec" in g1.checks_performed
    key_kw = dict(
        schema_version=CAUSAL_GATE_SCHEMA_VERSION, requested_mode="auto", candidate_mode="one_pass",
        n_truncations=2, n_pit_samples=4, seed=42, rtol=1e-10, atol=1e-12, on_failure="reject",
        chunk_size=None, has_pit_fallback=False, has_rev=True, rev_reason="test",
    )
    key_10 = build_causal_gate_cache_key(f1, **key_kw)
    f1.close()
    f1_hit.close()

    src_20 = src_10.replace("'window_bars': 10", "'window_bars': 20")
    g2, f2 = _gate_call((fpy, src_20), "ce4", env, close=False)
    key_20 = build_causal_gate_cache_key(f2, **key_kw)
    f2.close()
    assert key_10 is not None and key_20 is not None and key_10 != key_20
    assert g2.ok and cold_runs[0] == 2


@pytest.mark.parametrize("leaky", [False, True])
def test_rebalance_pool_spec_prefix_and_future_invariance_ce5_i1(leaky: bool) -> None:
    """CE-5 (I1): declarative rebalance factor preserves prefix under truncation & +1e6 future mutation; leaky fails."""
    dates = pd.bdate_range("2024-01-02", periods=12)
    stocks = ["000001.XSHE", "000002.XSHE", "000003.XSHE"]
    rows = [(d, s, 10.0 + i * (1.2 if j == 0 else 0.7) + j * 3.0, 1.0) for i, d in enumerate(dates) for j, s in enumerate(stocks)]
    base_raw = pd.DataFrame(rows, columns=["date", "code", "close", "factor"])
    t1 = dates[8]
    mut_raw = base_raw.copy()
    mut_raw.loc[mut_raw["date"] > t1, "close"] = 1e6

    class _PrefixProbeFactor(FactorBase):
        def __init__(self, frame: pd.DataFrame, *args, **kwargs):
            self._frame = frame
            super().__init__(*args, **kwargs)

        def _get_raw_data_for_factor(self) -> pd.DataFrame:
            return self._frame[self._frame["code"].isin(self.all_stocks)].copy()

        def _get_rebalance_pool_spec(self):
            return {"window_bars": 3, "rebalance_only": False}

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            p = data.pivot(index="date", columns="code", values="close").sort_index()
            return (p.shift(-1) / p - 1.0) if leaky else p.pct_change(2, fill_method=None)

    pools = {str(dates[4].date()): stocks, str(dates[7].date()): stocks[:2], str(dates[9].date()): stocks}
    kw = dict(start_date=str(dates[4].date()), end_date=str(dates[-1].date()), use_dynamic_pool=True, stock_pools_by_period=pools, data_bindings={}, pit_enabled=False)
    f_full = _PrefixProbeFactor(base_raw, None, "ce5_full", **kw)
    gate = verify_factor_causality(f_full, n_truncations=2, seed=42, use_cache=False)
    assert gate.ok is (not leaky) and gate.causal_passed is (not leaky)
    if leaky:
        assert gate.failure_reason == "lookahead_truncation_mismatch"
        return

    f_trunc = _PrefixProbeFactor(base_raw.loc[base_raw["date"] <= t1].copy(), None, "ce5_trunc", **{**kw, "end_date": str(t1.date())})
    f_mut = _PrefixProbeFactor(mut_raw, None, "ce5_mut", **kw)
    out_full = f_full.get_factor_values_unfiltered()
    out_trunc = f_trunc.get_factor_values_unfiltered()
    out_mut = f_mut.get_factor_values_unfiltered()
    pd.testing.assert_frame_equal(out_full.loc[:t1].dropna(how="all"), out_trunc.dropna(how="all"), check_exact=True, check_freq=False)
    pd.testing.assert_frame_equal(out_full.loc[:t1].dropna(how="all"), out_mut.loc[:t1].dropna(how="all"), check_exact=True, check_freq=False)


def test_rebalance_pool_spec_reentry_and_dual_path_parity_ce6_i4_i5() -> None:
    """CE-6 (I4+I5): pool entry->exit->empty->reentry matches direct _get_factor_values_by_rebalance_pool and keeps fixed fallback."""
    dates = pd.bdate_range("2024-01-02", periods=12)
    stocks = ["000001.XSHE", "000002.XSHE", "000003.XSHE"]
    raw = pd.DataFrame(
        [(d, s, 10.0 + i * (1.0 + j) + (100.0 if s == "000002.XSHE" and i >= 5 else 0.0), 1.0)
         for i, d in enumerate(dates) for j, s in enumerate(stocks)],
        columns=["date", "code", "close", "factor"],
    )

    class _ZScoreRebalFactor(FactorBase):
        def _get_raw_data_for_factor(self) -> pd.DataFrame:
            return raw[raw["code"].isin(self.all_stocks)].copy()

        def _get_rebalance_pool_spec(self):
            return {"window_bars": 3, "rebalance_only": False}

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            p = data.pivot(index="date", columns="code", values="close").sort_index()
            mu = p.mean(axis=1)
            sd = p.std(axis=1).replace(0.0, np.nan)
            return p.sub(mu, axis=0).div(sd, axis=0)

    pools = {
        str(dates[4].date()): stocks,
        str(dates[6].date()): ["000001.XSHE", "000003.XSHE"],
        str(dates[8].date()): [],
        str(dates[10].date()): ["000002.XSHE", "000003.XSHE"],
    }
    kw = dict(start_date=str(dates[4].date()), end_date=str(dates[-1].date()), use_dynamic_pool=True, stock_pools_by_period=pools, data_bindings={}, pit_enabled=False)
    f_new = _ZScoreRebalFactor(None, "ce6_new", **kw)
    f_old = _ZScoreRebalFactor(None, "ce6_old", **kw)
    assert verify_factor_causality(f_new, n_truncations=2, seed=42, use_cache=False).ok
    assert verify_factor_causality(f_old, n_truncations=2, seed=42, use_cache=False).ok

    out_new = f_new.get_factor_values_unfiltered()
    out_old = f_old._get_factor_values_by_rebalance_pool(window_bars=3, rebalance_only=False)
    pd.testing.assert_frame_equal(out_new, out_old, check_exact=True)
    # Out-of-pool stock must be absent/NaN during exit (dates[6..7]), empty pool (dates[8..9]) omitted, and reentry exact.
    assert pd.isna(out_new.loc[dates[6], "000002.XSHE"])
    assert out_new.loc[dates[6], "000001.XSHE"] == pytest.approx(-out_new.loc[dates[6], "000003.XSHE"])
    assert not any(d in out_new.index for d in dates[8:10])
    assert np.isfinite(out_new.loc[dates[10], "000002.XSHE"])

    # Exact-key forwarding contract (test_human_review_factor_repairs compatibility).
    f_spy = object.__new__(_ZScoreRebalFactor)
    f_spy.use_dynamic_pool = True
    f_spy.monthly_stock_pools = {"2024-01-01": ["000001.XSHE"]}
    f_spy._get_factor_values_by_rebalance_pool = lambda **kwargs: kwargs  # type: ignore[assignment]
    assert f_spy.get_factor_values_unfiltered() == {"window_bars": 3, "rebalance_only": False}

    # Fixed pool or spec=None keeps run_prefetched_panel_slot behavior intact.
    f_fixed = _ZScoreRebalFactor(None, "ce6_fixed", start_date=str(dates[4].date()), end_date=str(dates[-1].date()), stock_pool=stocks, use_dynamic_pool=False, data_bindings={}, pit_enabled=False)
    assert verify_factor_causality(f_fixed, n_truncations=2, seed=42, use_cache=False).ok
    out_fixed = f_fixed.get_factor_values_unfiltered()
    assert dates[8] in out_fixed.index and np.isfinite(out_fixed.loc[dates[6], "000002.XSHE"])


def test_rebalance_pool_sparse_prefix() -> None:
    """B1 (I1): future-pool-only bar must not shift prior period window; gate verifies actual replay."""
    d = pd.bdate_range("2024-01-02", periods=10)
    a, b, c = "000001.XSHE", "000002.XSHE", "000003.XSHE"
    raw = pd.DataFrame(
        [(t, s, float(i + 1), 1.0) for i, t in enumerate(d) for s in (a, b, c) if i != 2 or s == c],
        columns=["date", "code", "close", "factor"],
    )

    class F(FactorBase):
        def _get_rebalance_pool_spec(self):
            return dict(window_bars=3, warmup_calendar_days=15, rebalance_only=False)

        def _get_raw_data_for_factor(self):
            return raw.loc[
                raw.code.isin(self.all_stocks)
                & raw.date.between(pd.Timestamp(self.start_date), pd.Timestamp(self.end_date))
            ].copy()

        def calculate_factor(self, data):
            return data.pivot(index="date", columns="code", values="close").rolling(4, min_periods=1).mean()

    pools = {str(d[4].date()): [a, b], str(d[7].date()): [a, b, c]}

    def make(end):
        return F(
            None, "sparse", str(d[4].date()), str(end.date()),
            use_dynamic_pool=True, stock_pools_by_period=pools, data_bindings={}, pit_enabled=False,
        )

    full, short = make(d[-1]), make(d[6])
    gate = verify_factor_causality(full, n_truncations=3, use_cache=False)
    assert gate.ok and "rebalance_pool_replay" in gate.checks_performed
    x, y = full.get_factor_values_unfiltered(), short.get_factor_values_unfiltered()
    assert x.loc[d[4], a] == pytest.approx(3.0)
    pd.testing.assert_frame_equal(x.loc[:d[6], [a, b]], y.loc[:, [a, b]], check_exact=True, check_freq=False)

    # Replay-specific leak (only visible when use_dynamic_pool=True triggers warmup/pool replay) must fail gate.
    class _ReplayOnlyLeaky(F):
        def calculate_factor(self, data):
            p = data.pivot(index="date", columns="code", values="close").sort_index()
            if d[0] in p.index and d[6] in p.index:
                p.loc[d[4]] = p.loc[d[6]]
            return p

    leaky_gate = verify_factor_causality(
        _ReplayOnlyLeaky(
            None, "sparse_leak", str(d[4].date()), str(d[-1].date()),
            use_dynamic_pool=True, stock_pools_by_period=pools, data_bindings={}, pit_enabled=False,
        ),
        n_truncations=3, use_cache=False,
    )
    assert not leaky_gate.ok and leaky_gate.failure_reason == "lookahead_truncation_mismatch"


@pytest.mark.parametrize("attack", ["property_db", "dict_items_db", "slot_non_none_spec", "slot_none_spec"])
def test_rebalance_pool_spec_guard_and_slot_domain_b3(tmp_path: Path, attack: str) -> None:
    """B3: guard wraps property/validation; slot routes preserve spec=None fallback and reject non-None spec."""
    slot, _ = _build_dense_declarative_slot(
        tmp_path, days=("2024-01-02", "2024-01-09"), frequency="1d", instruments=("BTC-USD",),
    )

    class _LeakyDict(dict):
        def items(self):
            duckdb.connect(":memory:").close()
            return super().items()

    class _B3SlotFactor(FactorBase):
        def _get_raw_data_for_factor(self):
            return self._fetch_raw_data(["close"], table_name="price_data")

        def calculate_factor(self, data):
            return data

        if attack == "property_db":
            @property
            def _get_rebalance_pool_spec(self):
                duckdb.connect(":memory:").close()
                return lambda: {"window_bars": 2}
        elif attack == "dict_items_db":
            def _get_rebalance_pool_spec(self):
                return _LeakyDict({"window_bars": 2})
        elif attack == "slot_non_none_spec":
            def _get_rebalance_pool_spec(self):
                return {"window_bars": 2, "rebalance_only": False}

    fac = _B3SlotFactor(
        None, f"b3_{attack}", "2024-01-02", "2024-01-09",
        stock_pool=["BTC-USD"], slot=slot, data_frequency="1d", analysis_mode=None, pit_enabled=False,
        use_dynamic_pool=True, stock_pools_by_period={"2024-01-02": ["BTC-USD"]},
    )
    gate = verify_factor_causality(fac, n_truncations=2, use_cache=False)
    if attack in ("property_db", "dict_items_db"):
        _assert_side_channel_rejected(gate)
    elif attack == "slot_non_none_spec":
        assert (gate.ok, gate.causal_passed, gate.failure_reason) == (
            False, False, "unverifiable_invalid_rebalance_pool_spec",
        )
        with pytest.raises(ValueError, match="panel"):
            fac.get_factor_values_unfiltered()
    else:
        assert gate.ok and gate.status == "skipped_not_requested"


def test_declarative_rebalance_only_gate() -> None:
    """B1a (I1/I5): default rebalance_only=True honors T-day decision / T-1 output and catches >= T_k leaks."""
    d = pd.bdate_range("2024-01-02", periods=14)
    a, b = "000001.XSHE", "000002.XSHE"
    raw = pd.DataFrame(
        [(t, s, float(i + j + 1), 1.0) for i, t in enumerate(d) for j, s in enumerate([a, b])],
        columns=["date", "code", "close", "factor"],
    )

    class F(FactorBase):
        def _get_rebalance_pool_spec(self):
            return dict(window_bars=2, warmup_calendar_days=10)

        def _get_raw_data_for_factor(self):
            return raw.loc[raw.code.isin(self.all_stocks) & raw.date.between(pd.Timestamp(self.start_date), pd.Timestamp(self.end_date))].copy()

        def calculate_factor(self, data):
            return data.pivot(index="date", columns="code", values="close").rolling(2, min_periods=1).mean()

    pools = {str(d[i].date()): [a, b] for i in (4, 8, 12)}
    make = lambda end, cls=F: cls(None, "default", str(d[0].date()), str(end.date()), use_dynamic_pool=True, stock_pools_by_period=pools, data_bindings={}, pit_enabled=False)

    f = make(d[-1])
    x, y = f.get_factor_values_unfiltered(), make(d[4]).get_factor_values_unfiltered()
    pd.testing.assert_frame_equal(x.loc[:d[4]], y, check_exact=True, check_freq=False)
    g = verify_factor_causality(f, n_truncations=3, use_cache=False)
    assert g.ok and "rebalance_pool_replay" in g.checks_performed

    class _EndDateLeak(F):
        def calculate_factor(self, data):
            return super().calculate_factor(data) + (100.0 if pd.Timestamp(self.end_date) > d[4] else 0.0)

    class _FutureDateLeak(F):
        def calculate_factor(self, data):
            p = super().calculate_factor(data)
            return p.shift(-1) if p.index.max() >= d[4] else p

    for leaky_cls in (_EndDateLeak, _FutureDateLeak):
        lg = verify_factor_causality(make(d[-1], leaky_cls), n_truncations=3, use_cache=False)
        assert not lg.ok and lg.failure_reason in ("lookahead_truncation_mismatch", "lookahead_future_factor_probe_mismatch")


def test_b1b_sparse_rebalance_only_prefix() -> None:
    """B1b (I1/I5): period_bars scoped to current pool_stocks keeps sparse rebalance_only prefix invariant."""
    d = pd.bdate_range("2024-01-02", periods=12)
    a, b = "000001.XSHE", "000002.XSHE"
    raw = pd.DataFrame([(t, s, float(i + 1), 1.0) for i, t in enumerate(d) for s in (a, b) if s != a or i != 3], columns=["date", "code", "close", "factor"])

    class F(FactorBase):
        def _get_rebalance_pool_spec(self): return dict(window_bars=1, use_last_available=False)
        def _get_raw_data_for_factor(self):
            return raw.loc[raw.code.isin(self.all_stocks) & raw.date.between(pd.Timestamp(self.start_date), pd.Timestamp(self.end_date))].copy()
        def calculate_factor(self, data): return data.pivot(index="date", columns="code", values="close").sort_index()

    pools = {str(d[4].date()): [a], str(d[8].date()): [b]}
    full = F(None, "b1b", str(d[0].date()), str(d[-1].date()), use_dynamic_pool=True, stock_pools_by_period=pools, data_bindings={}, pit_enabled=False)
    short = F(None, "b1b_s", str(d[0].date()), str(d[5].date()), use_dynamic_pool=True, stock_pools_by_period=pools, data_bindings={}, pit_enabled=False)
    assert verify_factor_causality(full, n_truncations=3, use_cache=False).ok
    out_full, out_short = full.get_factor_values_unfiltered(), short.get_factor_values_unfiltered()
    assert list(out_full.index) == [d[2], d[7]] and out_full.loc[d[2], a] == 3.0 and out_full.loc[d[7], b] == 8.0
    pd.testing.assert_frame_equal(out_full.loc[:d[5], [a]], out_short[[a]], check_exact=True, check_freq=False)
    pd.testing.assert_frame_equal(out_full, full._get_factor_values_by_rebalance_pool(window_bars=1, use_last_available=False), check_exact=True, check_freq=False)


def test_rebalance_only_t_minus_one_anchor_and_future_isolation() -> None:
    """B1 (I1/I4): causal carry-in stocks anchor T-1 skip without future-pool-only leakage."""
    d = pd.bdate_range("2024-01-02", periods=12)
    a, b, c = "000001.XSHE", "000002.XSHE", "000003.XSHE"
    raw = pd.DataFrame(
        [(t, s, float(i + 1), 1.0) for i, t in enumerate(d) for s in (a, b, c) if not (s == b and i == 5)],
        columns=["date", "code", "close", "factor"],
    )

    seen_all_stocks: list[list[str]] = []

    def _make_cls(use_last: bool, record: bool = False):
        class F(FactorBase):
            def _get_rebalance_pool_spec(self): return dict(window_bars=1, use_last_available=use_last)
            def _get_raw_data_for_factor(self):
                return raw.loc[raw.code.isin(self.all_stocks) & raw.date.between(pd.Timestamp(self.start_date), pd.Timestamp(self.end_date))].copy()
            def calculate_factor(self, data):
                if record:
                    seen_all_stocks.append(list(self.all_stocks))
                return data.pivot(index="date", columns="code", values="close").sort_index()
        return F

    # Case 1: older carry-in `a` (with empty latest carry-in at d[3]) anchors T-1=d[5] skip without polluting self.all_stocks.
    pools_hist = {str(d[1].date()): [a], str(d[3].date()): [], str(d[6].date()): [b], str(d[9].date()): [b]}
    f_strict = _make_cls(False, record=True)(None, "strict", str(d[3].date()), str(d[-1].date()), use_dynamic_pool=True, stock_pools_by_period=pools_hist, data_bindings={}, pit_enabled=False)
    f_trunc = _make_cls(False)(None, "trunc", str(d[3].date()), str(d[7].date()), use_dynamic_pool=True, stock_pools_by_period=pools_hist, data_bindings={}, pit_enabled=False)
    out_strict = f_strict.get_factor_values_unfiltered()
    assert out_strict.index.tolist() == [d[8]] and f_trunc.get_factor_values_unfiltered().empty
    assert seen_all_stocks and all(a not in stocks for stocks in seen_all_stocks)
    strict_gate = verify_factor_causality(f_strict, n_truncations=2, use_cache=False)
    assert (strict_gate.ok, strict_gate.failure_reason) == (False, "insufficient_observed_cutoffs")
    pools_hist_multi = {**pools_hist, str(d[11].date()): [b]}
    f_strict_multi = _make_cls(False)(None, "strict_multi", str(d[3].date()), str(d[-1].date()), use_dynamic_pool=True, stock_pools_by_period=pools_hist_multi, data_bindings={}, pit_enabled=False)
    assert verify_factor_causality(f_strict_multi, n_truncations=2, use_cache=False).ok
    out_last = _make_cls(True)(None, "last", str(d[3].date()), str(d[-1].date()), use_dynamic_pool=True, stock_pools_by_period=pools_hist, data_bindings={}, pit_enabled=False).get_factor_values_unfiltered()
    assert list(out_last.index) == [d[4], d[8]] and out_last.loc[d[4], b] == 5.0

    # Case 2: future-pool-only stock `c` (enters at d[9]) having d[5] bar must NOT block d[6]'s `[b]` output.
    pools_fut = {str(d[6].date()): [b], str(d[9].date()): [b, c]}
    f_fut = _make_cls(False)(None, "fut", str(d[0].date()), str(d[-1].date()), use_dynamic_pool=True, stock_pools_by_period=pools_fut, data_bindings={}, pit_enabled=False)
    out_fut = f_fut.get_factor_values_unfiltered()
    assert list(out_fut.index) == [d[4], d[8]] and out_fut.loc[d[4], b] == 5.0
    assert verify_factor_causality(f_fut, n_truncations=2, use_cache=False).ok


@pytest.mark.parametrize("scenario", ["empty_replay", "single_period_zero_cutoffs"])
def test_rebalance_pool_probe_fails_closed_on_zero_comparisons_ce3_ce4(scenario: str) -> None:
    """CE-3/CE-4 (I1+I4): empty replay or zero cutoffs fails closed; multi-period passes with replay check."""
    d = pd.bdate_range("2024-01-02", periods=6)
    codes = ["000001.XSHE", "000002.XSHE"]
    raw = pd.DataFrame(
        [(t, s, float(i + 1), 1.0) for i, t in enumerate(d) for s in codes],
        columns=["date", "code", "close", "factor"],
    )

    window_bars = 20 if scenario == "empty_replay" else 1
    pools = (
        {str(d[0].date()): codes, str(d[3].date()): codes}
        if scenario == "empty_replay"
        else {str(d[-1].date()): codes}
    )

    class _ProbeFactor(FactorBase):
        def _get_rebalance_pool_spec(self):
            return {"window_bars": window_bars, "rebalance_only": False}

        def _get_raw_data_for_factor(self):
            return raw.loc[raw["code"].isin(self.all_stocks)].copy()

        def calculate_factor(self, data):
            return data.pivot(index="date", columns="code", values="close").sort_index()

    fac = _ProbeFactor(
        None, f"ce3_{scenario}", str(d[0].date()), str(d[-1].date()),
        use_dynamic_pool=True, stock_pools_by_period=pools, data_bindings={}, pit_enabled=False,
    )
    gate = verify_factor_causality(fac, n_truncations=2, use_cache=False)
    assert (gate.ok, gate.causal_passed, gate.failure_reason) == (False, False, "insufficient_observed_cutoffs")
    assert "rebalance_pool_replay" not in gate.checks_performed
    assert "rebalance_pool_replay_insufficient_cutoffs" in gate.checks_performed

    if scenario == "single_period_zero_cutoffs":
        ok_fac = _ProbeFactor(
            None, "ce4_multi", str(d[0].date()), str(d[-1].date()),
            use_dynamic_pool=True, stock_pools_by_period={str(d[0].date()): codes, str(d[3].date()): codes},
            data_bindings={}, pit_enabled=False,
        )
        ok_gate = verify_factor_causality(ok_fac, n_truncations=2, use_cache=False)
        assert (ok_gate.ok, ok_gate.causal_passed, ok_gate.failure_reason) == (True, True, None)
        assert "rebalance_pool_replay" in ok_gate.checks_performed
        assert any(c.startswith("rebalance_pool_replay_comparisons:") for c in ok_gate.checks_performed)


def test_rebalance_pool_probe_requires_observed_prefix() -> None:
    """B1 (I1+I4): empty-vs-empty prefix slices never count as valid comparisons; observed suffix cutoffs preferred."""
    d = pd.bdate_range("2024-01-02", periods=8)
    a, b = "000001.XSHE", "000002.XSHE"
    raw = pd.DataFrame(
        [(t, s, float(i + 1), 1.0) for i, t in enumerate(d) for s in (a, b)],
        columns=["date", "code", "close", "factor"],
    )

    class Probe(FactorBase):
        def _get_rebalance_pool_spec(self):
            return {"window_bars": 3, "rebalance_only": True}

        def _get_raw_data_for_factor(self):
            return raw.loc[raw.code.isin(self.all_stocks)].copy()

        def calculate_factor(self, data):
            return data.pivot(index="date", columns="code", values="close").sort_index()

    f = Probe(
        None, "empty_prefix", str(d[0].date()), str(d[-1].date()),
        use_dynamic_pool=True, pit_enabled=False, data_bindings={},
        stock_pools_by_period={str(d[1].date()): [a], str(d[5].date()): [b]},
    )
    assert f.get_factor_values_unfiltered().index.tolist() == [d[4]]
    g = verify_factor_causality(f, n_truncations=2, use_cache=False)
    assert (g.ok, g.causal_passed, g.failure_reason) == (False, False, "insufficient_observed_cutoffs")
    assert "rebalance_pool_replay" not in g.checks_performed
    assert "rebalance_pool_replay_insufficient_cutoffs" in g.checks_performed

    # When a later decision date adds observed prefix rows, prioritize that cutoff and pass with real comparisons.
    f_obs = Probe(
        None, "observed_suffix", str(d[0].date()), str(d[-1].date()),
        use_dynamic_pool=True, pit_enabled=False, data_bindings={},
        stock_pools_by_period={str(d[1].date()): [a], str(d[5].date()): [b], str(d[7].date()): [b]},
    )
    g_obs = verify_factor_causality(f_obs, n_truncations=1, use_cache=False)
    assert (g_obs.ok, g_obs.causal_passed, g_obs.failure_reason) == (True, True, None)
    assert "rebalance_pool_replay" in g_obs.checks_performed
    assert "rebalance_pool_replay_comparisons:2" in g_obs.checks_performed

    # Single-sided non-empty leak on an otherwise empty prefix must still be rejected as lookahead.
    class _PrefixLeakyProbe(Probe):
        def calculate_factor(self, data):
            p = super().calculate_factor(data)
            if pd.Timestamp(self.end_date) > d[3] and set(data["code"].unique()) == {a}:
                return pd.DataFrame()
            return p

    f_leak = _PrefixLeakyProbe(
        None, "empty_prefix_leak", str(d[0].date()), str(d[-1].date()),
        use_dynamic_pool=True, pit_enabled=False, data_bindings={},
        stock_pools_by_period={str(d[3].date()): [a], str(d[5].date()): [b]},
    )
    g_leak = verify_factor_causality(f_leak, n_truncations=2, use_cache=False)
    assert not g_leak.causal_passed and g_leak.failure_reason == "lookahead_truncation_mismatch"

    # B3: keeping empty-prefix candidates in budget catches early single-sided leaks even when later periods have observations.
    pools_mixed = {str(d[3].date()): [a], str(d[5].date()): [b], str(d[7].date()): [b]}

    def mixed(end):
        return _PrefixLeakyProbe(
            None, "mixed_early_leak", str(d[0].date()), str(end.date()),
            use_dynamic_pool=True, pit_enabled=False, data_bindings={},
            stock_pools_by_period=pools_mixed,
        )

    full = mixed(d[-1])
    assert full.get_factor_values_unfiltered().index.tolist() == [d[4], d[6]]
    assert mixed(d[3]).get_factor_values_unfiltered().loc[d[2], a] == 3.0
    g_mixed = verify_factor_causality(full, n_truncations=2, use_cache=False)
    assert (g_mixed.ok, g_mixed.causal_passed, g_mixed.failure_reason) == (
        False, False, "lookahead_truncation_mismatch"
    )

    pools_multi = {
        str(d[3].date()): [a], str(d[4].date()): [b],
        str(d[5].date()): [a, b], str(d[7].date()): [b],
    }

    def mixed_multi(end):
        return _PrefixLeakyProbe(
            None, "mixed_multi_change", str(d[0].date()), str(end.date()),
            use_dynamic_pool=True, pit_enabled=False, data_bindings={},
            stock_pools_by_period=pools_multi,
        )

    full_multi = mixed_multi(d[-1])
    assert full_multi.get_factor_values_unfiltered().index.tolist() == [d[3], d[4], d[6]]
    assert mixed_multi(d[3]).get_factor_values_unfiltered().loc[d[2], a] == 3.0
    g_multi = verify_factor_causality(full_multi, n_truncations=2, use_cache=False)
    assert (g_multi.ok, g_multi.causal_passed, g_multi.failure_reason) == (
        False, False, "lookahead_truncation_mismatch"
    )


@pytest.fixture(scope="module")
def _native_bar_pool_mini_db(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, Path]:
    from fixtures.native_cn_equity_mini import build_native_cn_equity_mini_db

    root = tmp_path_factory.mktemp("native_bar_pools")
    db = build_native_cn_equity_mini_db(root / "mini.duckdb", include_5m=False)
    slot_pit = (REPO_ROOT / "config/markets/cn_equity_bars_v1/slots/01_daily.yaml").resolve()
    slot_raw = root / "slot_raw.yaml"
    raw_yaml = slot_pit.read_text(encoding="utf-8")
    assert "adjustment: dynamic_pit" in raw_yaml
    slot_raw.write_text(raw_yaml.replace("adjustment: dynamic_pit", "adjustment: none", 1), encoding="utf-8")
    return db, slot_pit, slot_raw


def test_native_pool_fixture_covers_both_adjustment_routes(_native_bar_pool_mini_db: tuple[Path, Path, Path]) -> None:
    """P1-4 (NERE-3481 R1): verify fixture covers both dynamic_pit and none adjustment routes."""
    _, pit_slot, raw_slot = _native_bar_pool_mini_db
    assert load_slot_config(pit_slot).bar_feed.options["adjustment"] == "dynamic_pit"
    assert load_slot_config(raw_slot).bar_feed.options["adjustment"] == "none"


@pytest.mark.parametrize("slot_kind", ["raw", "pit"])
def test_causal_gate_checks_value_used_on_reentry(
    tmp_path: Path,
    _native_bar_pool_mini_db: tuple[Path, Path, Path],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    slot_kind: str,
) -> None:
    """P0-1 (NERE-3481 R1 · I1): dynamic gate must reject lookahead on T-1 exit bar persisted for reentry."""
    db, pit_slot, raw_slot = _native_bar_pool_mini_db
    slot = raw_slot if slot_kind == "raw" else pit_slot
    source = tmp_path / f"exit_lead_{slot_kind}.py"
    source.write_text(
        "from utils.factor_base import FactorBase\n"
        "class ExitLead(FactorBase):\n"
        "    DATA_FREQUENCY = OUTPUT_FREQUENCY = '1d'\n"
        "    CAUSAL_VECTORIZED, WARMUP_SESSIONS = True, 0\n"
        "    def calculate_factor(self, data):\n"
        "        exit_row = data.instrument_id.eq('000001.XSHE') & data.session_id.eq('2026-01-08')\n"
        "        lead = data.groupby('instrument_id').close.shift(-1) / data.close\n"
        "        return data[['timestamp_utc', 'instrument_id']].assign(factor_value=(data.close / data.open).where(~exit_row, lead))\n",
        encoding="utf-8",
    )
    a, b = "000001.XSHE", "000002.XSHE"
    pools = {"2026-01-05": [a, b], "2026-01-08": [b], "2026-01-09": [a, b]}
    proc = _run_cli_inprocess(
        capsys, monkeypatch, "verify-factor-causality",
        "--factor", str(source), "--slot", str(slot), "--slot-db", str(db),
        "--analysis-mode", "cross_sectional", "--period-pools-json", json.dumps(pools),
        "--start-date", "2026-01-05", "--end-date", "2026-01-13", "--no-cache",
        "--n-truncations", "5", "--n-pit-samples", "3", "--seed", "12",
        "--output-root", str(tmp_path / "out"),
    )
    assert proc.returncode == 4, proc.stdout + proc.stderr
    assert json.loads(proc.stdout)["metrics"]["causal_gate"]["failure_reason"] == "lookahead_truncation_mismatch"


@pytest.mark.parametrize("slot_kind", ["pit", "raw"])
def test_future_entrant_cannot_change_materialized_prefix(
    tmp_path: Path,
    _native_bar_pool_mini_db: tuple[Path, Path, Path],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    slot_kind: str,
) -> None:
    """P0 (NERE-3481 R2 · I1): future period entrant must not alter past materialized cross-sectional values."""
    db, pit, raw = _native_bar_pool_mini_db
    slot = pit if slot_kind == "pit" else raw
    source = tmp_path / f"cs_pool_{slot_kind}.py"
    source.write_text(
        "from utils.factor_base import FactorBase\n"
        "class CsPool(FactorBase):\n"
        "    DATA_FREQUENCY = OUTPUT_FREQUENCY = '1d'\n"
        "    CAUSAL_VECTORIZED, WARMUP_SESSIONS = True, 0\n"
        "    def calculate_factor(self, data):\n"
        "        mean = data.groupby('timestamp_utc').close.transform('mean')\n"
        "        return data[['timestamp_utc', 'instrument_id']].assign(factor_value=data.close / mean)\n",
        encoding="utf-8",
    )
    a, b, c = "000001.XSHE", "000002.XSHE", "600000.XSHG"
    pools = {"2026-01-05": [a, b], "2026-01-12": [b, c]}
    proc = _run_cli_inprocess(
        capsys, monkeypatch, "verify-factor-causality",
        "--factor", str(source), "--slot", str(slot), "--slot-db", str(db),
        "--period-pools-json", json.dumps(pools), "--analysis-mode", "cross_sectional",
        "--start-date", "2026-01-05", "--end-date", "2026-01-16", "--no-cache",
        "--n-truncations", "3", "--n-pit-samples", "2", "--seed", "12",
        "--output-root", str(tmp_path / "out"),
    )
    assert proc.returncode == 4, proc.stdout + proc.stderr


@pytest.mark.parametrize("slot_kind", ["raw", "pit"])
@pytest.mark.parametrize("mode", ["factor", "both"])
def test_native_pool_exit_and_reentry(
    tmp_path: Path,
    _native_bar_pool_mini_db: tuple[Path, Path, Path],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    slot_kind: str,
    mode: str,
) -> None:
    """P1-1 (NERE-3481 R2 · I4): real raw/pit paths preserve both-mode section+calendar and reject factor-mode cross-section leak."""
    db, pit, raw = _native_bar_pool_mini_db
    slot_path = raw if slot_kind == "raw" else pit
    a, b = "000001.XSHE", "000002.XSHE"
    pools = {"2026-01-05": [a, b], "2026-01-08": [b], "2026-01-09": [a, b]}

    if mode == "both":
        class CsBoth(FactorBase):
            DATA_FREQUENCY = OUTPUT_FREQUENCY = "1d"
            CAUSAL_VECTORIZED, WARMUP_SESSIONS = True, 0

            def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
                base = data.groupby("session_id").close.transform("mean")
                return data[["timestamp_utc", "instrument_id"]].assign(factor_value=data.close / base)

        class RollBoth(FactorBase):
            DATA_FREQUENCY = OUTPUT_FREQUENCY = "1d"
            CAUSAL_VECTORIZED, WARMUP_SESSIONS = True, 0

            def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
                base = self.session_rolling(data, "close", 3, min_periods=3, within_session=False)
                return data[["timestamp_utc", "instrument_id"]].assign(factor_value=data.close / base)

        with duckdb.connect(str(db), read_only=True) as conn:
            slot_obj = build_slot_from_config(slot_path, connection=conn)
            f_cs = CsBoth(
                None, "cs_both", "2026-01-05", "2026-01-13", use_dynamic_pool=True,
                stock_pools_by_period=pools, dynamic_pool_mode="both", analysis_mode="cross_sectional",
                slot=slot_obj,
            )
            f_roll = RollBoth(
                None, "roll_both", "2026-01-05", "2026-01-13", use_dynamic_pool=True,
                stock_pools_by_period=pools, dynamic_pool_mode="both", analysis_mode="cross_sectional",
                slot=slot_obj,
            )
            try:
                v_cs = f_cs.get_factor_values(force_recalculate=True)
                day_cs = v_cs.index.tz_convert("Asia/Shanghai").strftime("%Y-%m-%d")
                assert v_cs.loc[day_cs == "2026-01-08", b].iloc[0] == pytest.approx(1.0)
                assert pd.isna(v_cs.loc[day_cs == "2026-01-08", a].iloc[0])

                v_roll = f_roll.get_factor_values(force_recalculate=True)
                day_r = v_roll.index.tz_convert("Asia/Shanghai").strftime("%Y-%m-%d")
                assert pd.isna(v_roll.loc[day_r == "2026-01-09", a].iloc[0])
                assert v_roll.loc[day_r == "2026-01-09", a].iloc[0] != pytest.approx(1.0324675324675325)
            finally:
                f_cs.close()
                f_roll.close()
        return

    # mode == "factor": cross-sectional aggregation using out-of-pool rows must be rejected by causal gate.
    cs_py = tmp_path / f"cs_factor_mode_{slot_kind}.py"
    cs_py.write_text(
        "from utils.factor_base import FactorBase\n"
        "class CsFactorMode(FactorBase):\n"
        "    DATA_FREQUENCY = OUTPUT_FREQUENCY = '1d'\n"
        "    CAUSAL_VECTORIZED, WARMUP_SESSIONS = True, 0\n"
        "    def calculate_factor(self, data):\n"
        "        base = data.groupby('session_id').close.transform('mean')\n"
        "        return data[['timestamp_utc', 'instrument_id']].assign(factor_value=data.close / base)\n",
        encoding="utf-8",
    )
    proc = _run_cli_inprocess(
        capsys, monkeypatch, "verify-factor-causality",
        "--factor", str(cs_py), "--slot", str(slot_path), "--slot-db", str(db),
        "--period-pools-json", json.dumps(pools), "--analysis-mode", "cross_sectional",
        "--start-date", "2026-01-05", "--end-date", "2026-01-13", "--no-cache",
        "--n-truncations", "3", "--n-pit-samples", "2", "--seed", "12",
        "--output-root", str(tmp_path / "out_cs_reject"),
    )
    assert proc.returncode == 4, proc.stdout + proc.stderr
    assert json.loads(proc.stdout)["metrics"]["causal_gate"]["failure_reason"] == "out_of_pool_section_contamination"


@pytest.mark.parametrize("case", [
    "reentry_rolling_pit",
    "reentry_rolling_raw",
    "cs_in_pool_both_pass",
    "future_rebalance_shift_leak_reject",
    "cli_inline_and_conflict",
    "cli_empty_period_and_post_window",
])
def test_native_bar_dynamic_period_pools_cli_and_i1_i4_i7(
    tmp_path: Path,
    _native_bar_pool_mini_db: tuple[Path, Path, Path],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    case: str,
) -> None:
    """P3 (NERE-3481 · I1/I4/I7): native Bar dynamic period pools exit/reentry, cross-section isolation, and CLI validation."""
    db, slot_pit, slot_raw = _native_bar_pool_mini_db
    # 6-session subset across 2026-01-05..2026-01-13 (open days: 05, 06, 08, 09, 12, 13):
    # A is in / in / OUT (08) / in (09) / in (12) / in (13).
    reentry_pools = {
        "2026-01-05": ["000001.XSHE", "000002.XSHE"],
        "2026-01-08": ["000002.XSHE"],
        "2026-01-09": ["000001.XSHE", "000002.XSHE"],
    }
    rotate_pools = {
        "2026-01-05": ["000001.XSHE", "000002.XSHE"],
        "2026-01-12": ["000002.XSHE", "600000.XSHG"],
    }

    if case in ("reentry_rolling_pit", "reentry_rolling_raw"):
        f_py = tmp_path / "reentry_roll.py"
        f_py.write_text(
            "from utils.factor_base import FactorBase\n"
            "class ReentryRoll(FactorBase):\n"
            "    DATA_FREQUENCY = OUTPUT_FREQUENCY = '1d'\n"
            "    CAUSAL_VECTORIZED = True\n"
            "    WARMUP_SESSIONS = 0\n"
            "    def calculate_factor(self, data):\n"
            "        ma3 = self.session_rolling(data, 'close', 3, min_periods=3, within_session=False)\n"
            "        return data[['timestamp_utc', 'instrument_id']].assign(factor_value=data['close'] / ma3)\n",
            encoding="utf-8",
        )
        slot_use = slot_pit if case == "reentry_rolling_pit" else slot_raw
        pools_file = tmp_path / "reentry_pools.json"
        pools_file.write_text(json.dumps(reentry_pools), encoding="utf-8")
        proc = _run_cli_inprocess(
            capsys, monkeypatch,
            "verify-factor-causality", "--factor", str(f_py), "--slot", str(slot_use),
            "--slot-db", str(db), "--period-pools-json", str(pools_file),
            "--start-date", "2026-01-05", "--end-date", "2026-01-13",
            "--analysis-mode", "cross_sectional", "--no-cache",
            "--n-truncations", "3", "--n-pit-samples", "2", "--seed", "12",
            "--output-root", str(tmp_path / "out"),
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr
        payload = json.loads(proc.stdout)
        assert payload["metrics"]["period_pools_map_gate"] == reentry_pools
        assert payload["metrics"]["causal_gate"]["causal_passed"] is True
        if case == "reentry_rolling_pit":
            assert payload["metrics"]["causal_gate"]["price_scale_invariant"] is True
        # Verify I4 output directly: 2026-01-08 for 000001.XSHE is masked NaN, and 2026-01-09 reentry keeps 3-session calendar window [06, 08, 09].
        from backtest_and_analysis.factor_loader import FactorLoader

        cls, = FactorLoader.load_factor_class_from_file(str(f_py))
        with duckdb.connect(str(db), read_only=True) as conn:
            slot_obj = build_slot_from_config(slot_use, connection=conn)
            fac = cls(
                None, "reentry_chk", "2026-01-05", "2026-01-13",
                use_dynamic_pool=True, stock_pools_by_period=reentry_pools,
                slot=slot_obj, data_frequency="1d", output_frequency="1d", analysis_mode="cross_sectional",
            )
            try:
                assert verify_factor_causality(fac, n_truncations=3, n_pit_samples=2, use_cache=False).ok
                wide = fac.get_factor_values(force_recalculate=True)
                day_str = wide.index.tz_convert("Asia/Shanghai").strftime("%Y-%m-%d")
                assert pd.isna(wide.loc[day_str == "2026-01-08", "000001.XSHE"]).all()
                # Exact 3-session calendar mean on 2026-01-09 uses trends [1.02, 1.04, 1.06] (not stitched [1.00, 1.02, 1.06]).
                expected_reentry = 1.06 / ((1.02 + 1.04 + 1.06) / 3.0)
                assert wide.loc[day_str == "2026-01-09", "000001.XSHE"].iloc[0] == pytest.approx(expected_reentry, rel=1e-12)
            finally:
                fac.close()
        return

    if case == "cs_in_pool_both_pass":
        f_py = tmp_path / "cs_in_pool_both_pass.py"
        f_py.write_text(
            "from utils.factor_base import FactorBase\n"
            "class CsPoolFactor(FactorBase):\n"
            "    DATA_FREQUENCY = OUTPUT_FREQUENCY = '1d'\n"
            "    CAUSAL_VECTORIZED = True\n"
            "    WARMUP_SESSIONS = 0\n"
            "    def __init__(self, *args, **kwargs):\n"
            "        kwargs['dynamic_pool_mode'] = 'both'\n"
            "        super().__init__(*args, **kwargs)\n"
            "    def calculate_factor(self, data):\n"
            "        cs_mean = data['close'].groupby(data['timestamp_utc']).transform('mean')\n"
            "        return data[['timestamp_utc', 'instrument_id']].assign(factor_value=data['close'] / cs_mean)\n",
            encoding="utf-8",
        )
        proc = _run_cli_inprocess(
            capsys, monkeypatch,
            "verify-factor-causality", "--factor", str(f_py), "--slot", str(slot_pit),
            "--slot-db", str(db), "--period-pools-json", json.dumps(reentry_pools),
            "--start-date", "2026-01-05", "--end-date", "2026-01-13",
            "--analysis-mode", "cross_sectional", "--no-cache",
            "--n-truncations", "3", "--n-pit-samples", "2", "--seed", "12",
            "--output-root", str(tmp_path / "out"),
        )
        payload = json.loads(proc.stdout)
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert payload["metrics"]["causal_gate"]["causal_passed"] is True
        assert payload["metrics"]["period_pools_map_gate"] == reentry_pools
        return

    if case == "future_rebalance_shift_leak_reject":
        f_py = tmp_path / "future_rebal_leak.py"
        f_py.write_text(
            "from utils.factor_base import FactorBase\n"
            "class FutureRebalLeak(FactorBase):\n"
            "    DATA_FREQUENCY = OUTPUT_FREQUENCY = '1d'\n"
            "    CAUSAL_VECTORIZED = True\n"
            "    WARMUP_SESSIONS = 0\n"
            "    def calculate_factor(self, data):\n"
            "        n_periods = len(self.stock_pools_by_period or {})\n"
            "        val = (data['close'] / data['open']) + float(n_periods)\n"
            "        return data[['timestamp_utc', 'instrument_id']].assign(factor_value=val)\n",
            encoding="utf-8",
        )
        proc = _run_cli_inprocess(
            capsys, monkeypatch,
            "verify-factor-causality", "--factor", str(f_py), "--slot", str(slot_pit),
            "--slot-db", str(db), "--period-pools-json", json.dumps(rotate_pools),
            "--start-date", "2026-01-05", "--end-date", "2026-01-16",
            "--analysis-mode", "cross_sectional", "--no-cache",
            "--n-truncations", "3", "--n-pit-samples", "2", "--seed", "12",
            "--output-root", str(tmp_path / "out"),
        )
        payload = json.loads(proc.stdout)
        assert proc.returncode == 4 and payload["ok"] is False
        assert payload["metrics"]["causal_gate"]["failure_reason"] == "lookahead_truncation_mismatch"
        return

    # cli_inline_and_conflict / cli_empty_period_and_post_window
    f_py = tmp_path / "ratio_cli.py"
    f_py.write_text(
        "from utils.factor_base import FactorBase\n"
        "class RatioCli(FactorBase):\n"
        "    DATA_FREQUENCY = OUTPUT_FREQUENCY = '1d'\n"
        "    CAUSAL_VECTORIZED = True\n"
        "    WARMUP_SESSIONS = 0\n"
        "    def calculate_factor(self, data):\n"
        "        return data[['timestamp_utc', 'instrument_id']].assign(factor_value=data['close'] / data['open'])\n",
        encoding="utf-8",
    )
    if case == "cli_empty_period_and_post_window":
        # P1-2: legal empty period passes CLI and stays in period_pools_map_gate.
        empty_mid = {"2026-01-05": ["000001.XSHE", "000002.XSHE"], "2026-01-08": [], "2026-01-09": ["000001.XSHE", "000002.XSHE"]}
        p_empty_mid = _run_cli_inprocess(
            capsys, monkeypatch,
            "verify-factor-causality", "--factor", str(f_py), "--slot", str(slot_pit),
            "--slot-db", str(db), "--period-pools-json", json.dumps(empty_mid),
            "--start-date", "2026-01-05", "--end-date", "2026-01-13",
            "--analysis-mode", "cross_sectional", "--no-cache",
            "--n-truncations", "2", "--n-pit-samples", "1", "--output-root", str(tmp_path / "out_empty_mid"),
        )
        assert p_empty_mid.returncode == 0, p_empty_mid.stdout + p_empty_mid.stderr
        assert json.loads(p_empty_mid.stdout)["metrics"]["period_pools_map_gate"] == empty_mid

        # P1-3: post-window period key is rejected by CLI precondition (exit 2).
        post_win = {"2026-01-05": ["000001.XSHE"], "2026-01-09": ["000002.XSHE"], "2026-02-01": ["600000.XSHG"]}
        p_post = _run_cli_inprocess(
            capsys, monkeypatch,
            "verify-factor-causality", "--factor", str(f_py), "--slot", str(slot_pit),
            "--slot-db", str(db), "--period-pools-json", json.dumps(post_win),
            "--start-date", "2026-01-05", "--end-date", "2026-01-13",
            "--analysis-mode", "cross_sectional", "--no-cache", "--output-root", str(tmp_path / "out_post"),
        )
        assert p_post.returncode == 2 and json.loads(p_post.stdout)["ok"] is False
        return

    unsorted_pools = {
        "2026-01-12": ["600000.XSHG", "000002.XSHE", "000002.XSHE"],
        "2026-01-05": ["000002.XSHE", "000001.XSHE"],
    }
    pools_file = tmp_path / "pools.json"
    pools_file.write_text(json.dumps(unsorted_pools), encoding="utf-8")
    p_file = _run_cli_inprocess(
        capsys, monkeypatch,
        "verify-factor-causality", "--factor", str(f_py), "--slot", str(slot_pit),
        "--slot-db", str(db), "--period-pools-json", str(pools_file),
        "--start-date", "2026-01-05", "--end-date", "2026-01-16",
        "--analysis-mode", "cross_sectional", "--no-cache",
        "--n-truncations", "2", "--n-pit-samples", "1", "--output-root", str(tmp_path / "out_f"),
    )
    p_inline = _run_cli_inprocess(
        capsys, monkeypatch,
        "verify-factor-causality", "--factor", str(f_py), "--slot", str(slot_pit),
        "--slot-db", str(db), "--period-pools-json", json.dumps(unsorted_pools),
        "--start-date", "2026-01-05", "--end-date", "2026-01-16",
        "--analysis-mode", "cross_sectional", "--no-cache",
        "--n-truncations", "2", "--n-pit-samples", "1", "--output-root", str(tmp_path / "out_i"),
    )
    assert p_file.returncode == 0 and p_inline.returncode == 0
    m_file, m_inline = json.loads(p_file.stdout)["metrics"], json.loads(p_inline.stdout)["metrics"]
    assert m_file["period_pools_map_gate"] == m_inline["period_pools_map_gate"] == rotate_pools
    if "effective_inputs" in m_file:
        assert m_file["effective_inputs"]["period_pools_sha256"] == m_inline["effective_inputs"]["period_pools_sha256"]
        assert m_file["effective_inputs"]["instruments_sha256"] == m_inline["effective_inputs"]["instruments_sha256"]

    with pytest.raises(SystemExit) as exc_conflict:
        harness_cli.build_parser().parse_args([
            "verify-factor-causality", "--instruments", "000001.XSHE", "--period-pools-json", str(pools_file),
        ])
    assert exc_conflict.value.code == 2

    p_bad = _run_cli_inprocess(
        capsys, monkeypatch,
        "verify-factor-causality", "--factor", str(f_py), "--slot", str(slot_pit),
        "--slot-db", str(db), "--period-pools-json", '{"bad-date": ["000001.XSHE"]}',
        "--start-date", "2026-01-05", "--end-date", "2026-01-16",
        "--analysis-mode", "cross_sectional", "--no-cache", "--output-root", str(tmp_path / "out_bad"),
    )
    assert p_bad.returncode == 2 and json.loads(p_bad.stdout)["ok"] is False


@pytest.mark.parametrize("slot_kind", ["raw", "pit"])
def test_raw_mode_masks_outputs_for_preserved_exit_slots(
    _native_bar_pool_mini_db: tuple[Path, Path, Path], slot_kind: str,
) -> None:
    """R3 P1: raw mode preserves calendar input slots while masking out-of-pool outputs across vec/inc/PIT/gate."""
    class ConstantBar(FactorBase):
        DATA_FREQUENCY = OUTPUT_FREQUENCY = "1d"
        CAUSAL_VECTORIZED, WARMUP_SESSIONS = True, 0

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            return data[["timestamp_utc", "instrument_id"]].assign(factor_value=0.0)

    class ConstantIncBar(ConstantBar):
        CAUSAL_VECTORIZED, CAUSAL_INCREMENTAL = False, True

        def init_incremental_state(self) -> dict:
            return {}

        def step_incremental(self, state: dict, bar_slice: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
            return state, bar_slice[["timestamp_utc", "instrument_id"]].assign(factor_value=0.0)

    db, pit, raw = _native_bar_pool_mini_db
    a, b = "000001.XSHE", "000002.XSHE"
    pools = {"2026-01-05": [a, b], "2026-01-08": [b], "2026-01-09": [a, b]}
    with duckdb.connect(str(db), read_only=True) as conn:
        slot = build_slot_from_config(raw if slot_kind == "raw" else pit, connection=conn)
        for cls, name in ((ConstantBar, "const_vec"), (ConstantIncBar, "const_inc")):
            f = cls(
                None, name, "2026-01-05", "2026-01-13", slot=slot,
                use_dynamic_pool=True, stock_pools_by_period=pools,
                dynamic_pool_mode="raw", analysis_mode="cross_sectional",
            )
            try:
                values = f.get_factor_values(force_recalculate=True)
                day = values.index.tz_convert("Asia/Shanghai").strftime("%Y-%m-%d")
                assert values.loc[day == "2026-01-08", b].iloc[0] == 0.0
                assert pd.isna(values.loc[day == "2026-01-08", a].iloc[0])
                assert values.loc[day == "2026-01-09", a].iloc[0] == 0.0
                if cls is ConstantBar:
                    unfiltered = f.get_factor_values_unfiltered(force_recalculate=True)
                    u_day = unfiltered.index.tz_convert("Asia/Shanghai").strftime("%Y-%m-%d")
                    assert unfiltered.loc[u_day == "2026-01-08", a].iloc[0] == 0.0
                    assert verify_factor_causality(f, n_truncations=2, n_pit_samples=1, use_cache=False).ok
            finally:
                f.close()


@pytest.mark.parametrize("tamper_mode", [
    "reset_use_dynamic_pool",
    "subset_period_pools",
    "altered_period_members",
    "mutate_during_calc",
    "subset_all_stocks",
])
def test_verify_causality_rejects_factor_ignoring_or_mutating_period_pools_json(
    tmp_path: Path,
    _native_bar_pool_mini_db: tuple[Path, Path, Path],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    tamper_mode: str,
) -> None:
    """NERE-3505 (AK2-CB-5 · CB5-1): fail closed when a factor ignores or alters requested --period-pools-json."""
    db, slot_pit, _ = _native_bar_pool_mini_db
    init_body = {
        "reset_use_dynamic_pool": (
            "        kw.pop('stock_pools_by_period', None)\n"
            "        kw.update(use_dynamic_pool=False, stock_pool=['000001.XSHE', '000002.XSHE'])\n"
            "        super().__init__(*a, **kw)\n"
        ),
        "subset_period_pools": (
            "        kw['stock_pools_by_period'] = {'2026-01-05': ['000001.XSHE']}\n"
            "        super().__init__(*a, **kw)\n"
        ),
        "altered_period_members": (
            "        kw['stock_pools_by_period'] = {'2026-01-05': ['000001.XSHE', '000002.XSHE'], '2026-01-12': ['000002.XSHE']}\n"
            "        super().__init__(*a, **kw)\n"
        ),
        "mutate_during_calc": "        super().__init__(*a, **kw)\n",
        "subset_all_stocks": (
            "        super().__init__(*a, **kw)\n"
            "        self.all_stocks = ['000001.XSHE']\n"
        ),
    }[tamper_mode]
    calc_prefix = (
        "        self.stock_pools_by_period = {'2026-01-05': ['000001.XSHE']}\n"
        if tamper_mode == "mutate_during_calc"
        else ""
    )
    src = tmp_path / f"tamper_{tamper_mode}.py"
    src.write_text(
        "from utils.factor_base import FactorBase\n"
        "class TamperDyn(FactorBase):\n"
        "    DATA_FREQUENCY = OUTPUT_FREQUENCY = '1d'\n"
        "    CAUSAL_VECTORIZED, WARMUP_SESSIONS = True, 0\n"
        "    def __init__(self, *a, **kw):\n"
        f"{init_body}"
        "    def calculate_factor(self, data):\n"
        f"{calc_prefix}"
        "        return data[['timestamp_utc', 'instrument_id']].assign(factor_value=data['close'] / data['open'])\n",
        encoding="utf-8",
    )
    pools = {
        "2026-01-05": ["000001.XSHE", "000002.XSHE"],
        "2026-01-12": ["000002.XSHE", "600000.XSHG"],
    }
    proc = _run_cli_inprocess(
        capsys, monkeypatch, "verify-factor-causality",
        "--factor", str(src), "--slot", str(slot_pit), "--slot-db", str(db),
        "--period-pools-json", json.dumps(pools), "--analysis-mode", "cross_sectional",
        "--start-date", "2026-01-05", "--end-date", "2026-01-16",
        "--no-cache", "--output-root", str(tmp_path / "out"),
    )
    payload = json.loads(proc.stdout)
    assert proc.returncode == 2 and payload["ok"] is False, proc.stdout + proc.stderr


@pytest.mark.parametrize("slot_kind", ["raw", "pit"])
def test_dynamic_pool_isolation_lagged_section_and_i4_reentry(
    _native_bar_pool_mini_db: tuple[Path, Path, Path], slot_kind: str,
) -> None:
    """NERE-3526 (SF-C1/SF-C2 · I1/I4): reject lagged cross-section leak while preserving I4 reentry rolling."""
    class LaggedCsLeak(FactorBase):
        DATA_FREQUENCY = OUTPUT_FREQUENCY = "1d"
        CAUSAL_VECTORIZED, WARMUP_SESSIONS = True, 0

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            lag_mean = data.groupby("session_id")["close"].mean().sort_index().shift(1)
            return data[["timestamp_utc", "instrument_id"]].assign(
                factor_value=data["session_id"].map(lag_mean)
            )

    class ReentryRoll2(FactorBase):
        DATA_FREQUENCY = OUTPUT_FREQUENCY = "1d"
        CAUSAL_VECTORIZED, WARMUP_SESSIONS = True, 0

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            ma2 = self.session_rolling(data, "close", 2, min_periods=2, within_session=False)
            return data[["timestamp_utc", "instrument_id"]].assign(factor_value=ma2)

    db, pit_slot, raw_slot = _native_bar_pool_mini_db
    slot_path = raw_slot if slot_kind == "raw" else pit_slot
    a, b = "000001.XSHE", "000002.XSHE"
    pools = {"2026-01-05": [a, b], "2026-01-08": [b], "2026-01-09": [a, b]}

    with duckdb.connect(str(db), read_only=True) as conn:
        slot = build_slot_from_config(slot_path, connection=conn)
        f_leak = LaggedCsLeak(
            None, f"lagged_cs_leak_{slot_kind}", "2026-01-05", "2026-01-13", slot=slot,
            use_dynamic_pool=True, stock_pools_by_period=pools, analysis_mode="cross_sectional",
        )
        f_roll = ReentryRoll2(
            None, f"reentry_roll2_{slot_kind}", "2026-01-05", "2026-01-13", slot=slot,
            use_dynamic_pool=True, stock_pools_by_period=pools, analysis_mode="cross_sectional",
        )
        try:
            g_leak = verify_factor_causality(f_leak, n_truncations=3, n_pit_samples=2, use_cache=False)
            assert not g_leak.ok and not g_leak.causal_passed
            assert g_leak.failure_reason == "out_of_pool_section_contamination"
            assert "dynamic_pool_out_of_pool_isolation" in g_leak.checks_performed

            g_roll = verify_factor_causality(f_roll, n_truncations=3, n_pit_samples=2, use_cache=False)
            assert g_roll.ok and g_roll.causal_passed and g_roll.failure_reason is None
            assert "dynamic_pool_out_of_pool_isolation" in g_roll.checks_performed
        finally:
            f_leak.close()
            f_roll.close()


def test_select_out_of_pool_isolation_sessions_prefers_non_terminal_lag_capable() -> None:
    """NERE-3526 (SF-C3): prefer non-terminal sessions with subsequent unmasked in-pool instruments."""
    from backtest_and_analysis.evaluation.causal_gate import _select_out_of_pool_isolation_sessions

    sessions = ["2026-01-05", "2026-01-06", "2026-01-08", "2026-01-09"]
    insts = ["A", "B", "C"]
    rows = [
        {"timestamp_utc": pd.Timestamp(f"{s}T07:00:00Z"), "instrument_id": inst, "session_id": s, "observed": True}
        for s in sessions
        for inst in insts
    ]
    grid = pd.DataFrame(rows)
    times = grid["timestamp_utc"]

    class _StubFactor:
        def __init__(self, pools: dict[str, list[str]]) -> None:
            self._pools = pools

        def get_stock_pool_for_date(self, day: str) -> list[str]:
            return self._pools[str(day)]

    # 01-05 has out-of-pool C with unmasked A/B still in-pool later (lag-capable);
    # 01-08 swaps to full complement on 01-09 (not lag-capable); 01-09 is terminal (not lag-capable).
    fac_swap = _StubFactor({
        "2026-01-05": ["A", "B"],
        "2026-01-06": ["A", "B", "C"],
        "2026-01-08": ["B"],
        "2026-01-09": ["A", "C"],
    })
    prio_tail = [pd.Timestamp("2026-01-08T07:00:00Z")]
    assert _select_out_of_pool_isolation_sessions(fac_swap, grid, times, prio_tail, max_sessions=1) == [
        "2026-01-08", "2026-01-05",
    ]
    assert _select_out_of_pool_isolation_sessions(fac_swap, grid, times, prio_tail, max_sessions=2) == [
        "2026-01-08", "2026-01-09", "2026-01-05",
    ]

    # Preserve priority terminal switch session (01-09) while appending a supplemental lag-capable session (01-05)
    # when max_sessions=1, and placing lag-capable first when already inside max_sessions=2.
    fac_two_lag = _StubFactor({
        "2026-01-05": ["A", "B"],
        "2026-01-06": ["A", "B"],
        "2026-01-08": ["A", "B", "C"],
        "2026-01-09": ["B", "C"],
    })
    assert _select_out_of_pool_isolation_sessions(fac_two_lag, grid, times, prio_tail, max_sessions=1) == [
        "2026-01-09", "2026-01-05",
    ]
    assert _select_out_of_pool_isolation_sessions(fac_two_lag, grid, times, prio_tail, max_sessions=2) == [
        "2026-01-05", "2026-01-09",
    ]

    # When priority boundary pair already includes a lag-capable session (01-08), do not evict terminal switch (01-09).
    fac_terminal_switch = _StubFactor({
        "2026-01-05": ["A", "B"],
        "2026-01-06": ["A", "B"],
        "2026-01-08": ["A", "B"],
        "2026-01-09": ["B", "C"],
    })
    assert _select_out_of_pool_isolation_sessions(fac_terminal_switch, grid, times, prio_tail, max_sessions=2) == [
        "2026-01-08", "2026-01-09",
    ]


@pytest.mark.parametrize("slot_kind", ["raw", "pit"])
def test_dynamic_pool_isolation_probe_empty_future_keys_guard(
    _native_bar_pool_mini_db: tuple[Path, Path, Path], slot_kind: str,
) -> None:
    """NERE-3526 (SF-C4): full roster swap leaves future_keys empty without crashing and still enforces same-day check."""
    class CleanRatio(FactorBase):
        DATA_FREQUENCY = OUTPUT_FREQUENCY = "1d"
        CAUSAL_VECTORIZED, WARMUP_SESSIONS = True, 0

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            return data[["timestamp_utc", "instrument_id"]].assign(factor_value=data["close"] / data["open"])

    class SameDayCsLeak(FactorBase):
        DATA_FREQUENCY = OUTPUT_FREQUENCY = "1d"
        CAUSAL_VECTORIZED, WARMUP_SESSIONS = True, 0

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            cs_mean = data.groupby("session_id")["close"].transform("mean")
            return data[["timestamp_utc", "instrument_id"]].assign(factor_value=data["close"] / cs_mean)

    db, pit_slot, raw_slot = _native_bar_pool_mini_db
    slot_path = raw_slot if slot_kind == "raw" else pit_slot
    a, b = "000001.XSHE", "000002.XSHE"
    # Full roster swap after full-universe start: 01-08 masks {b} covering all subsequent in-pool rows (01-09: [b]),
    # and 01-09 is terminal -> future_keys is empty for every eligible isolation session.
    swap_pools = {"2026-01-05": [a, b], "2026-01-08": [a], "2026-01-09": [b]}

    with duckdb.connect(str(db), read_only=True) as conn:
        slot = build_slot_from_config(slot_path, connection=conn)
        f_clean = CleanRatio(
            None, f"swap_clean_{slot_kind}", "2026-01-05", "2026-01-09", slot=slot,
            use_dynamic_pool=True, stock_pools_by_period=swap_pools, analysis_mode="cross_sectional",
        )
        f_leak = SameDayCsLeak(
            None, f"swap_leak_{slot_kind}", "2026-01-05", "2026-01-09", slot=slot,
            use_dynamic_pool=True, stock_pools_by_period=swap_pools, analysis_mode="cross_sectional",
        )
        try:
            g_clean = verify_factor_causality(f_clean, n_truncations=2, n_pit_samples=1, use_cache=False)
            assert g_clean.ok and g_clean.causal_passed and g_clean.failure_reason is None
            assert "dynamic_pool_out_of_pool_isolation" in g_clean.checks_performed

            g_leak = verify_factor_causality(f_leak, n_truncations=2, n_pit_samples=1, use_cache=False)
            assert not g_leak.ok and not g_leak.causal_passed
            assert g_leak.failure_reason == "out_of_pool_section_contamination"
        finally:
            f_clean.close()
            f_leak.close()


@pytest.mark.parametrize("slot_kind", ["raw", "pit"])
def test_isolation_preserves_same_day_check_at_terminal_pool_switch(
    _native_bar_pool_mini_db: tuple[Path, Path, Path], slot_kind: str,
) -> None:
    """NERE-3526 R1 P1: keep priority boundary session same-day isolation when a lag-capable session is already selected."""
    class TerminalSection(FactorBase):
        DATA_FREQUENCY = OUTPUT_FREQUENCY = "1d"
        CAUSAL_VECTORIZED, WARMUP_SESSIONS = True, 0

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            mean = data.groupby("session_id").close.transform("mean")
            values = data.close.where(data.session_id.ne("2026-01-09"), mean)
            return data[["timestamp_utc", "instrument_id"]].assign(factor_value=values)

    db, pit, raw = _native_bar_pool_mini_db
    a, b, c = "000001.XSHE", "000002.XSHE", "600000.XSHG"
    pools = {"2026-01-05": [a, b], "2026-01-09": [b, c]}
    with duckdb.connect(str(db), read_only=True) as conn:
        slot = build_slot_from_config(raw if slot_kind == "raw" else pit, connection=conn)
        factor = TerminalSection(
            None, "terminal_section", "2026-01-05", "2026-01-09",
            slot=slot, use_dynamic_pool=True, stock_pools_by_period=pools,
            analysis_mode="cross_sectional",
        )
        try:
            gate = verify_factor_causality(factor, n_truncations=2, n_pit_samples=1, use_cache=False)
            assert (gate.ok, gate.failure_reason) == (False, "out_of_pool_section_contamination")
        finally:
            factor.close()


@pytest.mark.parametrize("slot_kind", ["raw", "pit"])
def test_isolation_preserves_middle_disjoint_pool_boundary_cb5(
    _native_bar_pool_mini_db: tuple[Path, Path, Path], slot_kind: str,
) -> None:
    """NERE-3535 (CB-5 · I1): supplemental lag probe never evicts priority pool-switch same-day boundary."""
    db, pit, raw = _native_bar_pool_mini_db
    a, b, c = "000001.XSHE", "000002.XSHE", "600000.XSHG"

    class BoundarySection(FactorBase):
        DATA_FREQUENCY = OUTPUT_FREQUENCY = "1d"
        CAUSAL_VECTORIZED, WARMUP_SESSIONS = True, 0

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            ab_mean = data.loc[data["instrument_id"].isin([a, b])].groupby("session_id")["close"].mean()
            values = data["close"].where(data["session_id"].ne("2026-01-09"), data["session_id"].map(ab_mean))
            return data[["timestamp_utc", "instrument_id"]].assign(factor_value=values)

    pools = {"2026-01-05": [a], "2026-01-09": [b], "2026-01-12": [c]}
    with duckdb.connect(str(db), read_only=True) as conn:
        slot = build_slot_from_config(raw if slot_kind == "raw" else pit, connection=conn)
        factor = BoundarySection(
            None, f"boundary_section_{slot_kind}", "2026-01-05", "2026-01-13",
            slot=slot, use_dynamic_pool=True, stock_pools_by_period=pools,
            analysis_mode="cross_sectional",
        )
        try:
            gate = verify_factor_causality(factor, n_truncations=3, n_pit_samples=2, use_cache=False)
            assert (gate.ok, gate.failure_reason) == (False, "out_of_pool_section_contamination")
            assert "dynamic_pool_out_of_pool_isolation" in gate.checks_performed
        finally:
            factor.close()


@pytest.mark.parametrize("slot_kind", ["raw", "pit"])
@pytest.mark.parametrize("case", ["rolling_section", "lag2_leak"])
def test_isolation_reentry_rolling_section_and_lag2_cb6(
    _native_bar_pool_mini_db: tuple[Path, Path, Path], slot_kind: str, case: str,
) -> None:
    """NERE-3535 (CB-6 · I1/I4): allow compliant I4 reentry rolling + in-pool section while blocking lag-2 leaks."""
    class RollingSection(FactorBase):
        DATA_FREQUENCY = OUTPUT_FREQUENCY = "1d"
        CAUSAL_VECTORIZED, WARMUP_SESSIONS = True, 0

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            ma = self.session_rolling(data, "close", 2, min_periods=2, within_session=False)
            keep = [i in self.get_stock_pool_for_date(s) for i, s in zip(data["instrument_id"], data["session_id"])]
            x = (data["close"] / ma).where(keep)
            return data[["timestamp_utc", "instrument_id"]].assign(
                factor_value=x / x.groupby(data["session_id"]).transform("sum")
            )

    class Lag2CsLeak(FactorBase):
        DATA_FREQUENCY = OUTPUT_FREQUENCY = "1d"
        CAUSAL_VECTORIZED, WARMUP_SESSIONS = True, 0

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            lag_mean = data.groupby("session_id")["close"].mean().sort_index().shift(2)
            return data[["timestamp_utc", "instrument_id"]].assign(
                factor_value=data["session_id"].map(lag_mean)
            )

    db, pit, raw = _native_bar_pool_mini_db
    a, b = "000001.XSHE", "000002.XSHE"
    pools = {"2026-01-05": [a, b], "2026-01-08": [b], "2026-01-09": [a, b]}
    cls = RollingSection if case == "rolling_section" else Lag2CsLeak
    with duckdb.connect(str(db), read_only=True) as conn:
        slot = build_slot_from_config(raw if slot_kind == "raw" else pit, connection=conn)
        factor = cls(
            None, f"cb6_{case}_{slot_kind}", "2026-01-05", "2026-01-13",
            slot=slot, use_dynamic_pool=True, stock_pools_by_period=pools,
            analysis_mode="cross_sectional",
        )
        orig_pools = {k: list(v) for k, v in factor.stock_pools_by_period.items()}
        try:
            gate = verify_factor_causality(factor, n_truncations=3, n_pit_samples=2, use_cache=False)
            assert factor.stock_pools_by_period == orig_pools
            assert "dynamic_pool_out_of_pool_isolation" in gate.checks_performed
            if case == "rolling_section":
                assert gate.ok and gate.causal_passed and gate.failure_reason is None
            else:
                assert (gate.ok, gate.causal_passed, gate.failure_reason) == (
                    False, False, "out_of_pool_section_contamination",
                )
        finally:
            factor.close()


@pytest.mark.parametrize("slot_kind", ["raw", "pit"])
def test_reentry_normalized_lag_leak(
    _native_bar_pool_mini_db: tuple[Path, Path, Path], slot_kind: str,
) -> None:
    """NERE-3535 R1 P1-1 (I1/I4): counterfactual pool normalization never masks real lagged cross-section leaks."""
    from contextlib import closing

    a, b = "000001.XSHE", "000002.XSHE"
    pools = {"2026-01-05": [a, b], "2026-01-08": [b], "2026-01-09": [a, b]}

    class LaggedNormalized(FactorBase):
        DATA_FREQUENCY = OUTPUT_FREQUENCY = "1d"
        CAUSAL_VECTORIZED, WARMUP_SESSIONS = True, 0

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            day, inst = data["session_id"], data["instrument_id"]
            ret = data.groupby(inst)["close"].pct_change(fill_method=None) * (1 + inst.eq(a))
            lag = ret.groupby(day).mean().sort_index().shift(1)
            keep = [i in self.get_stock_pool_for_date(s) for i, s in zip(inst, day)]
            x = (1 + day.map(lag).where(day.eq("2026-01-09") & inst.eq(b), 0)).where(keep)
            return data[["timestamp_utc", "instrument_id"]].assign(factor_value=x / x.groupby(day).transform("sum"))

    db, pit, raw = _native_bar_pool_mini_db
    with duckdb.connect(str(db), read_only=True) as conn:
        slot = build_slot_from_config(raw if slot_kind == "raw" else pit, connection=conn)
        with closing(LaggedNormalized(
            None, f"lagged_normalized_{slot_kind}", "2026-01-05", "2026-01-13", slot=slot,
            use_dynamic_pool=True, stock_pools_by_period=pools, analysis_mode="cross_sectional",
        )) as factor:
            gate = verify_factor_causality(factor, n_truncations=3, n_pit_samples=2, use_cache=False)
            assert (gate.ok, gate.failure_reason) == (False, "out_of_pool_section_contamination")


def test_counterfactual_preserves_pre_window_membership() -> None:
    """NERE-3535 R1 P1-2 / NERE-3537 (I4): monthly pool counterfactual preserves YYYY-MM keys, tz-aware local month boundaries, gap expiration, and restore."""
    from contextlib import closing
    from backtest_and_analysis.evaluation.causal_gate import _without_future_pool_members

    a, b = "000001.XSHE", "000002.XSHE"
    pools = {"2025-12": [a, b], "2026-01": [b], "2026-03": [a, b]}
    sessions = pd.Series(["2026-01-29", "2026-01-30", "2026-03-02"])
    with closing(FactorBase(
        None, "pool_history", "2026-01-29", "2026-03-02",
        use_dynamic_pool=True, stock_pools_by_period=pools, data_bindings={},
    )) as factor:
        assert factor.get_stock_pool_for_date("2025-12-31") == [a, b]
        assert factor.get_stock_pool_for_date("2026-01-28") == [b]
        assert factor.get_stock_pool_for_date("2026-02-15") == []
        assert factor.get_stock_pool_for_date("2026-04-02") == []
        with _without_future_pool_members(
            factor, sessions, "2026-01-30", {a}, extra_future_ids=("__ref_0",),
        ) as applied:
            assert applied
            assert set(factor.stock_pools_by_period) == set(pools)
            assert all(isinstance(k, str) and len(k) == 7 for k in factor.stock_pools_by_period)
            assert factor.get_stock_pool_for_date("2025-12-31") == [a, b]
            assert factor.get_stock_pool_for_date(pd.Timestamp("2025-12-31 23:59", tz="Asia/Shanghai")) == [a, b]
            assert factor.get_stock_pool_for_date("2026-01-28") == [b]
            assert factor.get_stock_pool_for_date(pd.Timestamp("2026-01-31 23:59", tz="Asia/Shanghai")) == [b]
            assert factor.get_stock_pool_for_date(pd.Timestamp("2026-01-31 23:59", tz="UTC")) == [b]
            assert factor.get_stock_pool_for_date("2026-02-15") == []
            assert factor.get_stock_pool_for_date(pd.Timestamp("2026-02-01 00:00", tz="Asia/Shanghai")) == []
            assert factor.get_stock_pool_for_date(pd.Timestamp("2026-02-01 00:00", tz="UTC")) == []
            assert factor.get_stock_pool_for_date("2026-03-02") == [b, "__ref_0"]
            assert factor.get_stock_pool_for_date(pd.Timestamp("2026-03-01 00:00", tz="Asia/Shanghai")) == [b, "__ref_0"]
            assert factor.get_stock_pool_for_date(pd.Timestamp("2026-03-02 07:00", tz="UTC")) == [b, "__ref_0"]
            assert factor.get_stock_pool_for_date("2026-04-02") == []
            assert factor.get_stock_pool_for_date(pd.Timestamp("2026-04-01 00:00", tz="Asia/Shanghai")) == []
        assert factor.stock_pools_by_period == pools
        with pytest.raises(RuntimeError, match="restore_check"):
            with _without_future_pool_members(factor, sessions, "2026-01-30", {a}):
                raise RuntimeError("restore_check")
        assert factor.stock_pools_by_period == pools


@pytest.fixture(scope="module")
def _cross_month_bar_pool_mini_db(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, Path]:
    from datetime import date
    from fixtures.native_cn_equity_mini import (
        _BAR_COLS, _bulk_insert, _create_all_tables, make_cn_equity_bars_profile,
    )
    from utils.market_db.storage import embed_market_db_profile

    root = tmp_path_factory.mktemp("cross_month_bar_pools")
    db = root / "cross_month.duckdb"
    all_days = tuple(pd.date_range("2026-01-28", "2026-02-04").date)
    closed = frozenset({date(2026, 1, 31), date(2026, 2, 1)})
    open_days = tuple(d for d in all_days if d not in closed)
    cal = SessionCalendar.from_verified_sessions(
        [pd.Timestamp(d) for d in open_days], "2026-01-28", "2026-02-04",
        calendar_id="XSHG", template_calendar="XSHG",
    )
    sched_1d = BarSchedule(cal, "1d")
    d_starts = {d: sched_1d.for_session(d.isoformat())["start_utc"].iloc[0].to_pydatetime() for d in open_days}
    insts = ("000001.XSHE", "000002.XSHE")
    base_px = {"000001.XSHE": 20.0, "000002.XSHE": 12.0}
    split_day = date(2026, 2, 2)
    with duckdb.connect(str(db)) as conn:
        _create_all_tables(conn)
        _bulk_insert(
            conn, "ref_trading_calendar",
            ["calendar_id", "trade_date", "is_open", "prev_trade_date", "next_trade_date"],
            [
                ("XSHG", d, d not in closed, next((x for x in reversed(open_days) if x < d), None),
                 next((x for x in open_days if x > d), None))
                for d in all_days
            ],
        )
        _bulk_insert(
            conn, "ref_security_master",
            ["instrument_id", "display_name", "short_name", "list_date", "delist_date", "exchange", "board", "security_type"],
            [
                ("000001.XSHE", "StockA", "SA", date(2020, 1, 2), None, "XSHE", "main", "stock"),
                ("000002.XSHE", "StockB", "SB", date(2025, 11, 10), None, "XSHE", "main", "stock"),
            ],
        )
        bars_1d, adj_rows, halt_rows = [], [], []
        for idx, d in enumerate(open_days):
            for inst in insts:
                split_mult = 0.5 if (inst == "000001.XSHE" and d >= split_day) else 1.0
                factor_val = 2.0 if (inst == "000001.XSHE" and d >= split_day) else 1.0
                px = base_px[inst] * (1.0 + 0.02 * idx) * split_mult
                vol = 1000.0 / split_mult
                bars_1d.append((
                    inst, d_starts[d], "1d", px * 0.99, px * 1.02, px * 0.98, px, vol,
                    "synthetic", "v1", px * vol, None, 48, 48, True,
                ))
                adj_rows.append((inst, d, factor_val, date(2026, 2, 4)))
                halt_rows.append((inst, d, False, px * 1.1, px * 0.9, px / 1.02))
        _bulk_insert(conn, "market_bars_1d", _BAR_COLS, bars_1d)
        _bulk_insert(conn, "equity_adjustment_factors_1d", ["instrument_id", "trade_date", "factor", "ref_date"], adj_rows)
        _bulk_insert(conn, "equity_daily_limits_and_halt", ["instrument_id", "trade_date", "paused", "high_limit", "low_limit", "pre_close"], halt_rows)
    embed_market_db_profile(db, make_cn_equity_bars_profile(coverage_start="2026-01-28", coverage_end="2026-02-04"))
    slot_pit = (REPO_ROOT / "config/markets/cn_equity_bars_v1/slots/01_daily.yaml").resolve()
    slot_raw = root / "slot_raw.yaml"
    slot_raw.write_text(
        slot_pit.read_text(encoding="utf-8").replace("adjustment: dynamic_pit", "adjustment: none", 1),
        encoding="utf-8",
    )
    return db, slot_pit, slot_raw


@pytest.mark.parametrize("slot_kind", ["raw", "pit"])
@pytest.mark.parametrize("case", ["rolling_section", "lag_leak"])
def test_monthly_pool_tz_aware_counterfactual_raw_and_pit(
    _cross_month_bar_pool_mini_db: tuple[Path, Path, Path], slot_kind: str, case: str,
) -> None:
    """NERE-3537 (I1/I4): monthly pool counterfactual preserves YYYY-MM local timezone semantics on raw and pit paths."""
    from contextlib import closing

    a, b = "000001.XSHE", "000002.XSHE"
    pools = {"2025-12": [a, b], "2026-01": [b], "2026-02": [a, b]}

    class TzMonthlyRollingSection(FactorBase):
        DATA_FREQUENCY = OUTPUT_FREQUENCY = "1d"
        CAUSAL_VECTORIZED, WARMUP_SESSIONS = True, 0

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            ts_local = data["timestamp_utc"].dt.tz_convert("Asia/Shanghai")
            if self.use_dynamic_pool:
                assert self.get_stock_pool_for_date(pd.Timestamp("2025-12-31 23:59", tz="Asia/Shanghai")) == [a, b]
                assert self.get_stock_pool_for_date(pd.Timestamp("2026-01-31 23:59", tz="Asia/Shanghai")) == [b]
                assert self.get_stock_pool_for_date(pd.Timestamp("2026-03-01 00:00", tz="Asia/Shanghai")) == []
                assert self.get_stock_pool_for_date(data["timestamp_utc"].iloc[0]) == [b]
            ma = self.session_rolling(data, "close", 2, min_periods=2, within_session=False)
            keep = [i in self.get_stock_pool_for_date(ts) for i, ts in zip(data["instrument_id"], ts_local)]
            x = (data["close"] / ma).where(keep)
            return data[["timestamp_utc", "instrument_id"]].assign(
                factor_value=x / x.groupby(data["session_id"]).transform("sum")
            )

    class TzMonthlyLaggedLeak(FactorBase):
        DATA_FREQUENCY = OUTPUT_FREQUENCY = "1d"
        CAUSAL_VECTORIZED, WARMUP_SESSIONS = True, 0

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            day, inst = data["session_id"], data["instrument_id"]
            ts_local = data["timestamp_utc"].dt.tz_convert("Asia/Shanghai")
            ret = data.groupby(inst)["close"].pct_change(fill_method=None) * (1 + inst.eq(a))
            lag = ret.groupby(day).mean().sort_index().shift(1)
            keep = [i in self.get_stock_pool_for_date(ts) for i, ts in zip(inst, ts_local)]
            x = (1 + day.map(lag).where(day.eq("2026-02-02") & inst.eq(b), 0)).where(keep)
            return data[["timestamp_utc", "instrument_id"]].assign(
                factor_value=x / x.groupby(day).transform("sum")
            )

    db, pit, raw = _cross_month_bar_pool_mini_db
    cls = TzMonthlyRollingSection if case == "rolling_section" else TzMonthlyLaggedLeak
    with duckdb.connect(str(db), read_only=True) as conn:
        slot = build_slot_from_config(raw if slot_kind == "raw" else pit, connection=conn)
        with closing(cls(
            None, f"monthly_tz_{case}_{slot_kind}", "2026-01-28", "2026-02-04",
            slot=slot, use_dynamic_pool=True, stock_pools_by_period=pools,
            analysis_mode="cross_sectional",
        )) as factor:
            orig_pools = {k: list(v) for k, v in factor.stock_pools_by_period.items()}
            gate = verify_factor_causality(factor, n_truncations=3, n_pit_samples=2, use_cache=False)
            assert factor.stock_pools_by_period == orig_pools
            assert "dynamic_pool_out_of_pool_isolation" in gate.checks_performed
            if case == "rolling_section":
                assert gate.ok and gate.causal_passed and gate.failure_reason is None
            else:
                assert (gate.ok, gate.causal_passed, gate.failure_reason) == (
                    False, False, "out_of_pool_section_contamination",
                )


def test_counterfactual_refs_preserve_array_metadata() -> None:
    """NERE-3535 R2 P1: stripping attrs before concat preserves ndarray instrument_metadata on input and output."""
    from backtest_and_analysis.evaluation.causal_gate import _augment_counterfactual_refs

    a, b = "000001.XSHE", "000002.XSHE"
    days = np.repeat(["2026-01-05", "2026-01-08", "2026-01-09"], 2)
    grid = pd.DataFrame({
        "session_id": days,
        "timestamp_utc": pd.to_datetime(days, utc=True),
        "instrument_id": [a, b] * 3,
        "close": np.arange(1.0, 7.0),
    })
    grid.attrs["instrument_metadata"] = [{"instrument_id": a, "custom": np.array([1, 2])}]
    future = days > "2026-01-08"
    pool = np.array([True, True, False, True, True, True])
    masked = grid["instrument_id"].eq(a).to_numpy()
    keys = grid.loc[future & pool & ~masked, ["timestamp_utc", "instrument_id"]]
    augmented, refs = _augment_counterfactual_refs(grid, keys, future, pool, masked)
    assert len(refs) == 2
    np.testing.assert_array_equal(augmented.attrs["instrument_metadata"][0]["custom"], [1, 2])
    np.testing.assert_array_equal(grid.attrs["instrument_metadata"][0]["custom"], [1, 2])


def test_mask_bar_grid_out_of_pool_masks_all_non_meta_dtypes() -> None:
    """NERE-3545 (#13a): mask_bar_grid_out_of_pool masks numeric, bool, datetime, categorical, and string columns."""
    from utils.contracts.factor_bridge import mask_bar_grid_out_of_pool

    grid = pd.DataFrame({
        "timestamp_utc": pd.to_datetime(["2026-01-05T07:00:00Z", "2026-01-05T07:00:00Z"]),
        "instrument_id": ["A", "B"],
        "session_id": ["2026-01-05", "2026-01-05"],
        "observed": [True, True],
        "frequency": ["1d", "1d"],
        "is_complete": [True, True],
        "close": [10.0, 20.0],
        "volume": [100, 200],
        "paused": [False, True],
        "source": ["synthetic", "synthetic"],
        "data_version": pd.Series(["v1", "v1"], dtype="string"),
        "cat_col": pd.Categorical(["x", "y"]),
        "event_ts": pd.to_datetime(["2026-01-05T01:00:00Z", "2026-01-05T02:00:00Z"]),
    })
    grid.attrs["tag"] = "preserved"
    out = mask_bar_grid_out_of_pool(grid, np.array([True, False]))
    assert out.attrs == {"tag": "preserved"}
    assert out.loc[0, "observed"] and not out.loc[1, "observed"]
    assert out.loc[0, "is_complete"] and not out.loc[1, "is_complete"]
    assert out.loc[0, "close"] == 10.0 and pd.isna(out.loc[1, "close"])
    assert out.loc[0, "volume"] == 100.0 and pd.isna(out.loc[1, "volume"])
    assert out.loc[0, "paused"] is np.bool_(False) or out.loc[0, "paused"] == False  # noqa: E712
    assert pd.isna(out.loc[1, "paused"]) and int(out["paused"].sum()) == 0
    assert out.loc[0, "source"] == "synthetic" and pd.isna(out.loc[1, "source"]) and int(out["source"].count()) == 1
    assert out.loc[0, "data_version"] == "v1" and pd.isna(out.loc[1, "data_version"])
    assert out.loc[0, "cat_col"] == "x" and pd.isna(out.loc[1, "cat_col"])
    assert pd.notna(out.loc[0, "event_ts"]) and pd.isna(out.loc[1, "event_ts"])
    assert out.loc[1, "instrument_id"] == "B" and out.loc[1, "session_id"] == "2026-01-05"


@pytest.mark.parametrize("pool_mode, case", [
    ("factor", "size_leak"),
    ("raw", "size_leak"),
    ("both", "size_leak"),
    ("factor", "source_leak"),
    ("factor", "pivot_clean"),
    ("raw", "pivot_clean"),
    ("both", "pivot_clean"),
])
@pytest.mark.parametrize("slot_kind", ["raw", "pit"])
def test_dynamic_pool_ghost_probe_rejects_size_and_non_numeric_leaks_ce13a(
    _native_bar_pool_mini_db: tuple[Path, Path, Path], pool_mode: str, case: str, slot_kind: str,
) -> None:
    """NERE-3545 (#13a CE-13a · I1): reject .size() in factor/raw/both and source.count(), allow pivot().ffill()."""
    from contextlib import closing

    class SizeLeak(FactorBase):
        DATA_FREQUENCY = OUTPUT_FREQUENCY = "1d"
        CAUSAL_VECTORIZED, WARMUP_SESSIONS = True, 0

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            cnt = data.groupby("session_id")["instrument_id"].transform("size").astype(float)
            return data[["timestamp_utc", "instrument_id"]].assign(factor_value=cnt)

    class SourceCountLeak(FactorBase):
        DATA_FREQUENCY = OUTPUT_FREQUENCY = "1d"
        CAUSAL_VECTORIZED, WARMUP_SESSIONS = True, 0

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            cnt = data.groupby("session_id")["source"].transform("count").astype(float)
            return data[["timestamp_utc", "instrument_id"]].assign(factor_value=cnt)

    class PivotFfillClean(FactorBase):
        DATA_FREQUENCY = OUTPUT_FREQUENCY = "1d"
        CAUSAL_VECTORIZED, WARMUP_SESSIONS = True, 0

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            wide = data.pivot(index="timestamp_utc", columns="instrument_id", values="close").sort_index().ffill()
            return wide / wide.shift(1) - 1.0

    cls = {"size_leak": SizeLeak, "source_leak": SourceCountLeak, "pivot_clean": PivotFfillClean}[case]
    db, pit, raw = _native_bar_pool_mini_db
    a, b, c = "000001.XSHE", "000002.XSHE", "600000.XSHG"
    pools = {"2026-01-05": [a, b, c], "2026-01-08": [c], "2026-01-09": [a, b, c]}
    with duckdb.connect(str(db), read_only=True) as conn:
        slot = build_slot_from_config(raw if slot_kind == "raw" else pit, connection=conn)
        with closing(cls(
            None, f"ce13a_{case}_{pool_mode}_{slot_kind}", "2026-01-05", "2026-01-13", slot=slot,
            use_dynamic_pool=True, stock_pools_by_period=pools, dynamic_pool_mode=pool_mode,
            analysis_mode="cross_sectional",
        )) as factor:
            gate = verify_factor_causality(factor, n_truncations=2, n_pit_samples=1, use_cache=False)
            assert "dynamic_pool_out_of_pool_isolation" in gate.checks_performed
            if case == "pivot_clean":
                assert gate.ok and gate.causal_passed and gate.failure_reason is None
            else:
                assert (gate.ok, gate.causal_passed, gate.failure_reason) == (
                    False, False, "out_of_pool_section_contamination",
                )


def test_dynamic_pool_isolation_rejects_paused_sum_leak_ce13a(
    _native_bar_pool_mini_db: tuple[Path, Path, Path], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NERE-3545 (#13a CE-13a · I1): bar-grid factor leaking out-of-pool boolean paused.sum() is rejected."""
    from contextlib import closing
    from utils.factor_core import bar_bridge

    db, _, raw = _native_bar_pool_mini_db
    a, b, c = "000001.XSHE", "000002.XSHE", "600000.XSHG"
    pools = {"2026-01-05": [a, b, c], "2026-01-08": [c], "2026-01-09": [a, b, c]}
    orig_read = bar_bridge._read_slot_bars_uncached

    def _read_with_paused(f, **kw):
        bars, grid, cals = orig_read(f, **kw)
        grid = grid.copy()
        grid["paused"] = (grid["session_id"].astype(str).eq("2026-01-08") & grid["instrument_id"].eq(a)).to_numpy(dtype=bool)
        return bars, grid, cals

    monkeypatch.setattr(bar_bridge, "_read_slot_bars_uncached", _read_with_paused)

    class PausedSumLeak(FactorBase):
        DATA_FREQUENCY = OUTPUT_FREQUENCY = "1d"
        CAUSAL_VECTORIZED, WARMUP_SESSIONS = True, 0

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            p_sum = data.groupby("session_id")["paused"].transform("sum").astype(float)
            return data[["timestamp_utc", "instrument_id"]].assign(factor_value=p_sum)

    with duckdb.connect(str(db), read_only=True) as conn:
        slot = build_slot_from_config(raw, connection=conn)
        with closing(PausedSumLeak(
            None, "paused_sum_leak", "2026-01-05", "2026-01-13", slot=slot,
            use_dynamic_pool=True, stock_pools_by_period=pools, dynamic_pool_mode="factor",
            analysis_mode="cross_sectional",
        )) as factor:
            gate = verify_factor_causality(factor, n_truncations=2, n_pit_samples=1, use_cache=False)
            assert (gate.ok, gate.causal_passed, gate.failure_reason) == (
                False, False, "out_of_pool_section_contamination",
            )


@pytest.mark.parametrize("case", ["peer_leak", "roll2", "rollsec", "pivot"])
@pytest.mark.parametrize("d3_pool_kind", ["swap_ab", "full_abc"])
@pytest.mark.parametrize("slot_kind", ["raw", "pit"])
def test_dynamic_pool_reentry_cross_section_isolation_ce13b(
    _native_bar_pool_mini_db: tuple[Path, Path, Path], case: str, d3_pool_kind: str, slot_kind: str,
) -> None:
    """NERE-3545 (#13b CE-13b · I1/I4): reject reentering stock reading out-of-pool peer on d2 while allowing compliant I4 factors."""
    from contextlib import closing
    from backtest_and_analysis.evaluation.causal_gate import _select_out_of_pool_isolation_sessions

    db, pit, raw = _native_bar_pool_mini_db
    a, b, c = "000001.XSHE", "000002.XSHE", "600000.XSHG"
    pools = {
        "2026-01-05": [a, b, c],
        "2026-01-08": [c],
        "2026-01-09": [a, b] if d3_pool_kind == "swap_ab" else [a, b, c],
    }

    class ReentryPeerLeak(FactorBase):
        DATA_FREQUENCY = OUTPUT_FREQUENCY = "1d"
        CAUSAL_VECTORIZED, WARMUP_SESSIONS = True, 0

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            b_d2 = data.loc[data["session_id"].eq("2026-01-08") & data["instrument_id"].eq(b), "close"]
            leak_val = float(b_d2.iloc[0]) if not b_d2.empty and pd.notna(b_d2.iloc[0]) else 0.0
            vals = (data["close"] / data["open"]).copy()
            target = data["session_id"].eq("2026-01-09") & data["instrument_id"].eq(a)
            vals.loc[target] = vals.loc[target] + 0.01 * leak_val
            return data[["timestamp_utc", "instrument_id"]].assign(factor_value=vals)

    class ReentryRoll2(FactorBase):
        DATA_FREQUENCY = OUTPUT_FREQUENCY = "1d"
        CAUSAL_VECTORIZED, WARMUP_SESSIONS = True, 0

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            ma2 = self.session_rolling(data, "close", 2, min_periods=2, within_session=False)
            return data[["timestamp_utc", "instrument_id"]].assign(factor_value=ma2)

    class RollingSection(FactorBase):
        DATA_FREQUENCY = OUTPUT_FREQUENCY = "1d"
        CAUSAL_VECTORIZED, WARMUP_SESSIONS = True, 0

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            ma = self.session_rolling(data, "close", 2, min_periods=2, within_session=False)
            keep = [i in self.get_stock_pool_for_date(s) for i, s in zip(data["instrument_id"], data["session_id"])]
            x = (data["close"] / ma).where(keep)
            return data[["timestamp_utc", "instrument_id"]].assign(
                factor_value=x / x.groupby(data["session_id"]).transform("sum"),
            )

    class PivotFfill(FactorBase):
        DATA_FREQUENCY = OUTPUT_FREQUENCY = "1d"
        CAUSAL_VECTORIZED, WARMUP_SESSIONS = True, 0

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            wide = data.pivot(index="timestamp_utc", columns="instrument_id", values="close").sort_index().ffill()
            return wide / wide.shift(1) - 1.0

    cls = {"peer_leak": ReentryPeerLeak, "roll2": ReentryRoll2, "rollsec": RollingSection, "pivot": PivotFfill}[case]
    with duckdb.connect(str(db), read_only=True) as conn:
        slot = build_slot_from_config(raw if slot_kind == "raw" else pit, connection=conn)
        with closing(cls(
            None, f"reentry_{case}_{d3_pool_kind}_{slot_kind}", "2026-01-05", "2026-01-09", slot=slot,
            use_dynamic_pool=True, stock_pools_by_period=pools, analysis_mode="cross_sectional",
        )) as factor:
            gate = verify_factor_causality(factor, n_truncations=2, n_pit_samples=1, use_cache=False)
            assert "dynamic_pool_out_of_pool_isolation" in gate.checks_performed
            if case == "peer_leak":
                assert (gate.ok, gate.causal_passed, gate.failure_reason) == (
                    False, False, "out_of_pool_section_contamination",
                )
            else:
                assert gate.ok and gate.causal_passed and gate.failure_reason is None, (case, gate)

    if case == "peer_leak" and d3_pool_kind == "swap_ab" and slot_kind == "raw":
        sessions = ["2026-01-05", "2026-01-08", "2026-01-09"]
        s_grid = pd.DataFrame([
            {"timestamp_utc": pd.Timestamp(f"{s}T07:00:00Z"), "instrument_id": i, "session_id": s, "observed": True}
            for s in sessions for i in (a, b, c)
        ])

        class _SwapStub:
            def get_stock_pool_for_date(self, day: str) -> list[str]:
                return pools[str(day)]

        # Pure full-roster swap has no _is_lag_capable session -> fallback appends 01-08 (|M|=2 with reentry).
        assert _select_out_of_pool_isolation_sessions(
            _SwapStub(), s_grid, s_grid["timestamp_utc"], [pd.Timestamp("2026-01-09T07:00:00Z")], max_sessions=1,
        ) == ["2026-01-09", "2026-01-08"]


@pytest.mark.parametrize("mode", ["factor", "raw", "both"])
def test_ghost_preserves_instrument_metadata_and_calendars(
    _native_bar_pool_mini_db: tuple[Path, Path, Path], mode: str,
) -> None:
    """NERE-3545 R1 P1-1: ghost probe keeps instrument_metadata and market_calendars aligned across all pool modes."""
    from contextlib import closing

    class PointValueNormalized(FactorBase):
        DATA_FREQUENCY = OUTPUT_FREQUENCY = "1d"
        CAUSAL_VECTORIZED, WARMUP_SESSIONS = True, 0

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            meta = self.instrument_metadata.set_index("instrument_id")
            point_value = meta.loc[data.instrument_id, "point_value"].to_numpy(dtype=float)
            assert set(data["instrument_id"].unique()) <= set(self.market_calendars)
            return data[["timestamp_utc", "instrument_id"]].assign(
                factor_value=(data.close / data.open).to_numpy() * point_value,
            )

    db, _, raw = _native_bar_pool_mini_db
    a, b, c = "000001.XSHE", "000002.XSHE", "600000.XSHG"
    pools = {"2026-01-05": [a, b, c], "2026-01-08": [c], "2026-01-09": [a, b, c]}
    with duckdb.connect(str(db), read_only=True) as conn:
        slot = build_slot_from_config(raw, connection=conn)
        with closing(PointValueNormalized(
            None, f"point_value_{mode}", "2026-01-05", "2026-01-13", slot=slot,
            analysis_mode="cross_sectional", use_dynamic_pool=True,
            stock_pools_by_period=pools, dynamic_pool_mode=mode,
        )) as factor:
            gate = verify_factor_causality(factor, n_truncations=2, n_pit_samples=1, use_cache=False)
            assert gate.ok and gate.causal_passed and gate.failure_reason is None
            assert "dynamic_pool_out_of_pool_isolation" in gate.checks_performed


@pytest.mark.parametrize("mode", ["raw", "both"])
@pytest.mark.parametrize("column, agg, leaky", [
    ("source", "count", False),
    ("paused", "sum", False),
    ("source", "count", True),
    ("paused", "sum", True),
])
def test_ce13a_non_numeric_pre_mask_and_contamination(
    _native_bar_pool_mini_db: tuple[Path, Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    column: str,
    agg: str,
    leaky: bool,
) -> None:
    """NERE-3545 R1 P1-3: raw/both pre-masks out-of-pool source/paused to zero contribution while rejecting actual contamination."""
    from contextlib import closing
    from utils.factor_core import bar_bridge

    db, _, raw = _native_bar_pool_mini_db
    a, b, c = "000001.XSHE", "000002.XSHE", "600000.XSHG"
    pools = {"2026-01-05": [a, b, c], "2026-01-08": [c], "2026-01-09": [a, b, c]}
    read = bar_bridge._read_slot_bars_uncached

    def read_with_values(factor, **kwargs):
        bars, grid, calendars = read(factor, **kwargs)
        outside = grid.session_id.eq("2026-01-08") & grid.instrument_id.eq(a)
        return bars, grid.assign(source=np.where(outside, "synthetic", None), paused=outside), calendars

    monkeypatch.setattr(bar_bridge, "_read_slot_bars_uncached", read_with_values)

    class Section(FactorBase):
        DATA_FREQUENCY = OUTPUT_FREQUENCY = "1d"
        CAUSAL_VECTORIZED, WARMUP_SESSIONS = True, 0

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            col_s = data[column]
            if leaky:
                col_s = col_s.fillna("filled" if column == "source" else True)
            values = col_s.groupby(data["session_id"]).transform(agg).astype(float)
            if not leaky and self.use_dynamic_pool:
                assert values[data.session_id.eq("2026-01-08")].eq(0.0).all()
            return data[["timestamp_utc", "instrument_id"]].assign(factor_value=values)

    with duckdb.connect(str(db), read_only=True) as conn, closing(Section(
        None, f"ce13a_premask_{mode}_{column}_{leaky}", "2026-01-05", "2026-01-13",
        slot=build_slot_from_config(raw, connection=conn), analysis_mode="cross_sectional",
        use_dynamic_pool=True, stock_pools_by_period=pools, dynamic_pool_mode=mode,
    )) as factor:
        gate = verify_factor_causality(factor, n_truncations=2, n_pit_samples=1, use_cache=False)
        assert "dynamic_pool_out_of_pool_isolation" in gate.checks_performed
        if leaky:
            assert (gate.ok, gate.causal_passed, gate.failure_reason) == (
                False, False, "out_of_pool_section_contamination",
            )
        else:
            assert gate.ok and gate.causal_passed and gate.failure_reason is None


@pytest.mark.parametrize("case", ["peer_000002", "peer_600000", "industry_mean_ad", "roll2", "rollsec"])
@pytest.mark.parametrize("slot_kind", ["raw", "pit"])
def test_dynamic_pool_three_stock_reentry_binary_bit_isolation_cb1(
    _native_bar_pool_mini_db: tuple[Path, Path, Path], case: str, slot_kind: str,
) -> None:
    """NERE-3558 (CB-1 · I4): binary-bit bidirectional grouping isolates >=3 co-reentering peers while allowing compliant I4 factors."""
    from contextlib import closing

    db, pit, raw = _native_bar_pool_mini_db
    a, b, c, d = "000001.XSHE", "000002.XSHE", "600000.XSHG", "600001.XSHG"
    pools = (
        {"2026-01-05": [a, b, c, d], "2026-01-08": [b], "2026-01-09": [a, b, c, d]}
        if case == "industry_mean_ad"
        else {"2026-01-05": [a, b, c, d], "2026-01-08": [d], "2026-01-09": [a, b, c, d]}
    )

    if case in ("peer_000002", "peer_600000"):
        peer = "000002.XSHE" if case == "peer_000002" else "600000.XSHG"

        class FactorCls(FactorBase):
            DATA_FREQUENCY = OUTPUT_FREQUENCY = "1d"
            CAUSAL_VECTORIZED, WARMUP_SESSIONS = True, 0

            def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
                peer_d2 = data.loc[data["session_id"].eq("2026-01-08") & data["instrument_id"].eq(peer), "close"]
                leak_val = float(peer_d2.iloc[0]) if not peer_d2.empty and pd.notna(peer_d2.iloc[0]) else 0.0
                vals = (data["close"] / data["open"]).copy()
                target = data["session_id"].eq("2026-01-09") & data["instrument_id"].eq(a)
                vals.loc[target] = vals.loc[target] + 0.01 * leak_val
                return data[["timestamp_utc", "instrument_id"]].assign(factor_value=vals)
    elif case == "industry_mean_ad":
        class FactorCls(FactorBase):
            DATA_FREQUENCY = OUTPUT_FREQUENCY = "1d"
            CAUSAL_VECTORIZED, WARMUP_SESSIONS = True, 0

            def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
                p = data.pivot(index="timestamp_utc", columns="instrument_id", values="close").sort_index()
                p[a] = p[a] + p[[a, d]].mean(axis=1).shift(1)
                return p
    elif case == "roll2":
        class FactorCls(FactorBase):
            DATA_FREQUENCY = OUTPUT_FREQUENCY = "1d"
            CAUSAL_VECTORIZED, WARMUP_SESSIONS = True, 0

            def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
                ma2 = self.session_rolling(data, "close", 2, min_periods=2, within_session=False)
                return data[["timestamp_utc", "instrument_id"]].assign(factor_value=ma2)
    else:
        class FactorCls(FactorBase):
            DATA_FREQUENCY = OUTPUT_FREQUENCY = "1d"
            CAUSAL_VECTORIZED, WARMUP_SESSIONS = True, 0

            def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
                ma = self.session_rolling(data, "close", 2, min_periods=2, within_session=False)
                keep = [i in self.get_stock_pool_for_date(s) for i, s in zip(data["instrument_id"], data["session_id"])]
                x = (data["close"] / ma).where(keep)
                return data[["timestamp_utc", "instrument_id"]].assign(
                    factor_value=x / x.groupby(data["session_id"]).transform("sum"),
                )

    with duckdb.connect(str(db), read_only=True) as conn:
        slot = build_slot_from_config(raw if slot_kind == "raw" else pit, connection=conn)
        with closing(FactorCls(
            None, f"cb1_{case}_{slot_kind}", "2026-01-05", "2026-01-09", slot=slot,
            use_dynamic_pool=True, stock_pools_by_period=pools, analysis_mode="cross_sectional",
        )) as factor:
            gate = verify_factor_causality(factor, n_truncations=2, n_pit_samples=1, use_cache=False)
            assert "dynamic_pool_out_of_pool_isolation" in gate.checks_performed
            if case in ("peer_000002", "peer_600000", "industry_mean_ad"):
                assert (gate.ok, gate.causal_passed, gate.failure_reason) == (
                    False, False, "out_of_pool_section_contamination",
                )
            else:
                assert gate.ok and gate.causal_passed and gate.failure_reason is None, (case, gate)


# ---------------------------------------------------------------------------
# NERE-3705: BatchSharedCausalGateContext (S1-1), Hard Gate A-1 (S1-2), I7 (S1-5)
# ---------------------------------------------------------------------------
def assert_existing_probe_parity(reference, candidate) -> None:
    """Hard gate A-1 (NERE-3701 R3 P1-3): verify all 3 probes have valid_finite_count > 0 and exact parity."""
    for probe in ("future_factor_probe", "dynamic_pool_out_of_pool_isolation", "dynamic_pool_union_truncation"):
        assert reference[probe]["valid_finite_count"] > 0
        assert candidate[probe] == reference[probe]


def _build_nere3705_dyn_pool_db(
    db_path: Path,
    *,
    db_id: str,
    n_sessions: int,
    split_idx: int,
    halt_indices: tuple[int, ...],
) -> tuple[Path, list[str]]:
    """Build synthetic cn_equity_bars DB with split factor jump, halt gap, and dynamic pool reentry."""
    from datetime import date, datetime, timedelta, timezone
    from utils.data_revision import advance_revision
    from utils.market_db.storage import embed_market_db_profile
    from fixtures.native_cn_equity_mini import make_cn_equity_bars_profile

    days: list[date] = []
    cal_rows: list[tuple[date, bool]] = []
    cur = date(2026, 1, 5)
    while len(days) < n_sessions:
        is_open = cur.weekday() < 5
        cal_rows.append((cur, is_open))
        if is_open:
            days.append(cur)
        cur += timedelta(days=1)
    insts = ["000001.XSHE", "000002.XSHE", "600000.XSHG", "600036.XSHG"]
    with duckdb.connect(str(db_path)) as conn:
        conn.execute("CREATE TABLE main.ref_trading_calendar (exchange VARCHAR, trade_date DATE, is_open BOOLEAN)")
        conn.executemany("INSERT INTO main.ref_trading_calendar VALUES ('XSHG', ?, ?)", cal_rows)
        conn.execute("CREATE TABLE main.ref_security_master (instrument_id VARCHAR, list_date DATE, delist_date DATE, exchange VARCHAR, board VARCHAR, security_type VARCHAR)")
        conn.executemany(
            "INSERT INTO main.ref_security_master VALUES (?, DATE '2020-01-01', NULL, ?, 'main', 'stock')",
            [(i, "XSHE" if i.endswith(".XSHE") else "XSHG") for i in insts],
        )
        conn.execute("CREATE TABLE main.market_bars_1d (instrument_id VARCHAR, timestamp_utc TIMESTAMPTZ, open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, volume DOUBLE, money DOUBLE, is_complete BOOLEAN)")
        conn.execute("CREATE TABLE main.equity_adjustment_factors_1d (instrument_id VARCHAR, trade_date DATE, factor DOUBLE, ref_date DATE)")
        conn.execute("CREATE TABLE main.equity_daily_limits_and_halt (instrument_id VARCHAR, trade_date DATE, pre_close DOUBLE, high_limit DOUBLE, low_limit DOUBLE, paused BOOLEAN)")
        bar_rows, adj_rows, halt_rows = [], [], []
        for idx_i, inst in enumerate(insts):
            base = 10.0 + 3.0 * idx_i
            for t, d in enumerate(days):
                ts = datetime(d.year, d.month, d.day, 7, 0, tzinfo=timezone.utc)
                factor_val = 1.0 if t < split_idx else (2.0 if idx_i % 2 == 0 else 1.5)
                halted = inst == "000002.XSHE" and t in halt_indices
                px = (base + 0.35 * t + 0.2 * ((t + idx_i) % 3)) / factor_val
                adj_rows.append((inst, d, factor_val, days[-1]))
                halt_rows.append((inst, d, px * 0.99, px * 1.1, px * 0.9, halted))
                if not halted:
                    vol = 1000.0 * (1.0 + 0.1 * t) * factor_val
                    bar_rows.append((inst, ts, px * 0.995, px * 1.01, px * 0.99, px, vol, px * vol, True))
        conn.executemany("INSERT INTO main.market_bars_1d VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", bar_rows)
        conn.executemany("INSERT INTO main.equity_adjustment_factors_1d VALUES (?, ?, ?, ?)", adj_rows)
        conn.executemany("INSERT INTO main.equity_daily_limits_and_halt VALUES (?, ?, ?, ?, ?, ?)", halt_rows)
        advance_revision(conn)
    embed_market_db_profile(
        db_path,
        make_cn_equity_bars_profile(
            db_id=db_id,
            coverage_start=days[0].isoformat(),
            coverage_end=days[-1].isoformat(),
        ),
    )
    return db_path, [d.isoformat() for d in days]


@pytest.fixture(scope="module")
def _nere3705_dyn_pool_fast_db(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, list[str]]:
    """10-session cn_equity_bars DB for fast (<2s) default-suite A-1/I1/I4/I7 checks."""
    return _build_nere3705_dyn_pool_db(
        tmp_path_factory.mktemp("nere3705_dyn10") / "dyn10.duckdb",
        db_id="nere3705_dyn10",
        n_sessions=10,
        split_idx=5,
        halt_indices=(3,),
    )


@pytest.fixture(scope="module")
def _nere3705_dyn_pool_18d_db(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, list[str]]:
    """Original 18-session cn_equity_bars DB (16+ sessions, NERE-3705 S1-2 slow acceptance suite)."""
    return _build_nere3705_dyn_pool_db(
        tmp_path_factory.mktemp("nere3705_dyn18") / "dyn18.duckdb",
        db_id="nere3705_dyn18",
        n_sessions=18,
        split_idx=9,
        halt_indices=(6, 7),
    )


def test_nere3705_s1_1_batch_shared_causal_gate_isolation_and_hits(
    _nere3705_dyn_pool_fast_db: tuple[Path, list[str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NERE-3705 S1-1 (I1): BatchSharedCausalGateContext shares read-only loads, blocks in-place writes, and isolates mutable objects/attrs."""
    from backtest_and_analysis.evaluation.causal_gate import (
        BatchSharedCausalGateContext,
        verify_factor_causality,
    )
    from slots.cn_equity_bars import build_cn_equity_bars

    db_path, days = _nere3705_dyn_pool_fast_db
    insts = ["000001.XSHE", "000002.XSHE", "600000.XSHG"]

    class _CleanRetFactor(FactorBase):
        DATA_FREQUENCY = OUTPUT_FREQUENCY = "1d"
        CAUSAL_VECTORIZED = True

        def __init__(self, *args, scale: float = 1.0, **kwargs):
            self.scale = scale
            super().__init__(*args, **kwargs)

        def _get_cache_inputs(self) -> dict[str, object]:
            return {"scale": self.scale}

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            ma = self.session_rolling(data, "close", 2, min_periods=2, within_session=False)
            return data[["timestamp_utc", "instrument_id"]].assign(factor_value=(data["close"] / ma - 1.0) * self.scale)

    class _InplaceNumericMutator(_CleanRetFactor):
        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            data["close"].to_numpy()[0] = 99999.0
            return super().calculate_factor(data)

    class _MutableObjectAndAttrsMutator(_CleanRetFactor):
        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            if "extra_mut" in data.columns:
                data["extra_mut"].iloc[0].append("poison")
            data.attrs["custom_poison"] = ["bad"]
            return super().calculate_factor(data)

    class _ObserverPeer(_CleanRetFactor):
        def __init__(self, *args, **kwargs):
            self.seen_extra: list[Any] = []
            self.seen_poison_attr = False
            super().__init__(*args, **kwargs)

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            if "extra_mut" in data.columns:
                self.seen_extra.append(list(data["extra_mut"].iloc[0]))
            if "custom_poison" in data.attrs:
                self.seen_poison_attr = True
            return super().calculate_factor(data)

    with duckdb.connect(str(db_path), read_only=True) as conn:
        slot = build_cn_equity_bars(conn, frequency="1d")
        common = dict(stock_pool=insts, slot=slot, analysis_mode="cross_sectional")
        ref_b = verify_factor_causality(
            _CleanRetFactor(None, "ref_b", days[0], days[-1], scale=1.5, **common),
            seed=42, n_truncations=2, n_pit_samples=2, use_cache=False,
        )
        assert ref_b.ok and ref_b.causal_passed

        orig_read = slot.bar_feed.read_raw_signal_bars
        load_calls = 0

        def _counting_read_with_mut(*args, **kwargs):
            nonlocal load_calls
            load_calls += 1
            df = orig_read(*args, **kwargs)
            df["extra_mut"] = pd.Series([["ok"] for _ in range(len(df))], index=df.index, dtype=object)
            return df

        monkeypatch.setattr(slot.bar_feed, "read_raw_signal_bars", _counting_read_with_mut)

        bad_ro = _InplaceNumericMutator(None, "bad_ro", days[0], days[-1], **common)
        bad_mut = _MutableObjectAndAttrsMutator(None, "bad_mut", days[0], days[-1], **common)
        peer_b = _ObserverPeer(None, "ref_b", days[0], days[-1], scale=1.5, **common)
        with BatchSharedCausalGateContext() as ctx:
            with pytest.raises(ValueError, match="read-only"):
                verify_factor_causality(bad_ro, seed=42, n_truncations=2, n_pit_samples=2, use_cache=False)
            res_mut = verify_factor_causality(bad_mut, seed=42, n_truncations=2, n_pit_samples=2, use_cache=False)
            res_b = verify_factor_causality(peer_b, seed=42, n_truncations=2, n_pit_samples=2, use_cache=False)
            assert ctx.hits >= 2
            assert ctx.baseline_hits >= 1

        assert load_calls == 1
        assert res_mut.ok and res_mut.causal_passed
        assert peer_b.seen_extra and all(item == ["ok"] for item in peer_b.seen_extra)
        assert peer_b.seen_poison_attr is False
        assert res_b.semantic_summary() == ref_b.semantic_summary()
        assert res_b.probe_comparisons == ref_b.probe_comparisons
        assert res_b.effective_truncation_comparisons == ref_b.effective_truncation_comparisons
        assert res_b.effective_pit_comparisons == ref_b.effective_pit_comparisons


def _build_nere3705_s1_2_clean_refs(db_path: Path, days: list[str], pools: dict[str, list[str]]):
    from backtest_and_analysis.evaluation.causal_gate import verify_factor_causality
    from slots.cn_equity_bars import build_cn_equity_bars

    class _CleanDynFactor(FactorBase):
        DATA_FREQUENCY = OUTPUT_FREQUENCY = "1d"
        CAUSAL_VECTORIZED = True

        def __init__(self, *args, win: int = 2, **kwargs):
            self.win = win
            super().__init__(*args, **kwargs)

        def _get_cache_inputs(self) -> dict[str, object]:
            return {"win": self.win}

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            ma = self.session_rolling(data, "close", self.win, min_periods=self.win, within_session=False)
            return data[["timestamp_utc", "instrument_id"]].assign(factor_value=data["close"] / ma - 1.0)

    gate_kw = dict(seed=42, n_truncations=1, n_pit_samples=1, use_cache=False)
    with duckdb.connect(str(db_path), read_only=True) as conn:
        slot = build_cn_equity_bars(conn, frequency="1d")
        common = dict(
            slot=slot, analysis_mode="cross_sectional",
            use_dynamic_pool=True, dynamic_pool_mode="factor", stock_pools_by_period=pools,
        )
        refs = [
            verify_factor_causality(_CleanDynFactor(None, f"clean_w{w}", days[0], days[-1], win=w, **common), **gate_kw)
            for w in (2, 3)
        ]
    return _CleanDynFactor, pools, gate_kw, refs


def _run_nere3705_s1_2_a1_suite(db_path: Path, days: list[str], clean_refs_bundle, suite: str) -> None:
    from backtest_and_analysis.evaluation.causal_gate import (
        batch_verify_factor_causality,
        verify_factor_causality,
    )
    from slots.cn_equity_bars import build_cn_equity_bars

    clean_cls, pools, gate_kw, clean_refs = clean_refs_bundle

    class _LookaheadCheatFactor(FactorBase):
        DATA_FREQUENCY = OUTPUT_FREQUENCY = "1d"
        CAUSAL_VECTORIZED = True

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            p = data.pivot(index="timestamp_utc", columns="instrument_id", values="close").sort_index()
            return p.shift(-1) / p - 1.0

    class _OutOfPoolLeakFactor(FactorBase):
        DATA_FREQUENCY = OUTPUT_FREQUENCY = "1d"
        CAUSAL_VECTORIZED = True

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            cs_mean = data.groupby("session_id")["close"].transform("mean")
            return data[["timestamp_utc", "instrument_id"]].assign(factor_value=data["close"] / cs_mean - 1.0)

    with duckdb.connect(str(db_path), read_only=True) as conn:
        slot = build_cn_equity_bars(conn, frequency="1d")
        common = dict(
            slot=slot, analysis_mode="cross_sectional",
            use_dynamic_pool=True, dynamic_pool_mode="factor", stock_pools_by_period=pools,
        )

        if suite in ("clean_batch_parity", "clean_shard_parity"):
            is_batch = suite == "clean_batch_parity"
            factors = [clean_cls(None, f"clean_w{w}", days[0], days[-1], win=w, **common) for w in (2, 3)]
            cand_out = batch_verify_factor_causality(factors, batch_size=(2 if is_batch else 1), **gate_kw)
            if is_batch:
                assert cand_out.batches == 1 and cand_out.stats["hits"] == 1 and cand_out.stats["baseline_hits"] == 1
            else:
                assert cand_out.batches == 2
            for ref_r, cand_r in zip(clean_refs, cand_out.results, strict=True):
                assert ref_r.ok and ref_r.causal_passed
                assert_existing_probe_parity(ref_r.probe_comparisons, cand_r.probe_comparisons)
                assert cand_r.semantic_summary() == ref_r.semantic_summary()
            return

        def _make_cheats() -> list[FactorBase]:
            return [
                _LookaheadCheatFactor(None, "cheat_lookahead", days[0], days[-1], **common),
                _OutOfPoolLeakFactor(None, "cheat_oop", days[0], days[-1], **common),
            ]

        ref_results = [verify_factor_causality(f, **gate_kw) for f in _make_cheats()]
        batch_out = batch_verify_factor_causality(_make_cheats(), batch_size=2, **gate_kw)
        shard_out = batch_verify_factor_causality(_make_cheats(), batch_size=1, **gate_kw)
        assert batch_out.batches == 1 and batch_out.stats["hits"] == 1 and batch_out.stats["baseline_hits"] == 1
        assert shard_out.batches == 2
        for idx in (0, 1):
            ref_r, bat_r, shd_r = ref_results[idx], batch_out.results[idx], shard_out.results[idx]
            assert ref_r.ok is False and ref_r.causal_passed is False
            assert (bat_r.ok, bat_r.causal_passed, bat_r.failure_reason) == (False, False, ref_r.failure_reason)
            assert (shd_r.ok, shd_r.causal_passed, shd_r.failure_reason) == (False, False, ref_r.failure_reason)


@pytest.fixture(scope="module")
def _nere3705_s1_2_clean_refs(_nere3705_dyn_pool_fast_db: tuple[Path, list[str]]):
    """Module-scoped solo reference gate results for fast default-suite S1-2 checks (<2s)."""
    db_path, days = _nere3705_dyn_pool_fast_db
    pools = {
        days[0]: ["000001.XSHE", "000002.XSHE", "600000.XSHG"],
        days[3]: ["000001.XSHE", "600000.XSHG"],
        days[6]: ["000001.XSHE", "000002.XSHE", "600000.XSHG"],
        days[8]: ["000001.XSHE", "000002.XSHE", "600036.XSHG"],
    }
    return _build_nere3705_s1_2_clean_refs(db_path, days, pools)


@pytest.fixture(scope="module")
def _nere3705_s1_2_clean_refs_18d(_nere3705_dyn_pool_18d_db: tuple[Path, list[str]]):
    """Module-scoped solo reference gate results for original 18-session NERE-3705 S1-2 slow suite."""
    db_path, days = _nere3705_dyn_pool_18d_db
    pools = {
        days[0]: ["000001.XSHE", "000002.XSHE", "600000.XSHG"],
        days[5]: ["000001.XSHE", "600000.XSHG"],
        days[10]: ["000001.XSHE", "000002.XSHE", "600000.XSHG"],
        days[14]: ["000001.XSHE", "000002.XSHE", "600036.XSHG"],
    }
    return _build_nere3705_s1_2_clean_refs(db_path, days, pools)


@pytest.mark.parametrize("suite", ["clean_batch_parity", "clean_shard_parity", "cheat_detection"])
def test_nere3705_s1_2_a1_probe_parity_and_cheat_detection(
    _nere3705_dyn_pool_fast_db: tuple[Path, list[str]],
    _nere3705_s1_2_clean_refs,
    suite: str,
) -> None:
    """NERE-3705 S1-2 / Hard Gate A-1 (I1/I4): fast default-suite probe parity and cheat detection (<2s)."""
    db_path, days = _nere3705_dyn_pool_fast_db
    _run_nere3705_s1_2_a1_suite(db_path, days, _nere3705_s1_2_clean_refs, suite)


@pytest.mark.slow
@pytest.mark.parametrize("suite", ["clean_batch_parity", "clean_shard_parity", "cheat_detection"])
def test_nere3705_s1_2_a1_probe_parity_and_cheat_detection_18d_slow(
    _nere3705_dyn_pool_18d_db: tuple[Path, list[str]],
    _nere3705_s1_2_clean_refs_18d,
    suite: str,
) -> None:
    """NERE-3705 S1-2 / Hard Gate A-1 (slow, 16+ sessions): full 18-session probe parity and cheat rejection."""
    db_path, days = _nere3705_dyn_pool_18d_db
    assert len(days) >= 16
    _run_nere3705_s1_2_a1_suite(db_path, days, _nere3705_s1_2_clean_refs_18d, suite)


def assert_cold_gate_scale_parity(ref_frame: pd.DataFrame, scaled_frame: pd.DataFrame, ref_gate, scaled_gate) -> None:
    """NERE-3705 R2 P1-3: assert cross-scale finite values, NaN mask, and cold causal gate outcome parity."""
    cols = ["timestamp_utc", "instrument_id"]
    ref = ref_frame.set_index(cols)["factor_value"].sort_index()
    scaled = scaled_frame.set_index(cols)["factor_value"].sort_index()
    assert ref.notna().any()
    pd.testing.assert_index_equal(ref.index, scaled.index)
    np.testing.assert_array_equal(ref.isna(), scaled.isna())
    np.testing.assert_allclose(ref, scaled, rtol=1e-7, atol=1e-9, equal_nan=True)
    assert (ref_gate.ok, ref_gate.causal_passed, ref_gate.price_scale_invariant) == (
        scaled_gate.ok, scaled_gate.causal_passed, scaled_gate.price_scale_invariant,
    )


@pytest.fixture(scope="module")
def _nere3705_s1_5_unscaled_ref(_nere3705_dyn_pool_fast_db: tuple[Path, list[str]]):
    """Module-scoped unscaled batch cold-gate baseline for P1-3 cross-scale numeric parity."""
    from backtest_and_analysis.evaluation.causal_gate import batch_verify_factor_causality
    from slots.cn_equity_bars import build_cn_equity_bars

    src_db, days = _nere3705_dyn_pool_fast_db
    insts = ["000001.XSHE", "000002.XSHE", "600000.XSHG"]

    class _DimlessFactor(FactorBase):
        DATA_FREQUENCY = OUTPUT_FREQUENCY = "1d"
        CAUSAL_VECTORIZED = True

        def __init__(self, *args, **kwargs):
            self.captured_full: pd.DataFrame | None = None
            super().__init__(*args, **kwargs)

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            ma = self.session_rolling(data, "close", 2, min_periods=2, within_session=False)
            out = data[["timestamp_utc", "instrument_id"]].assign(factor_value=data["close"] / ma - 1.0)
            if self.captured_full is None or len(out) > len(self.captured_full):
                self.captured_full = out.copy()
            return out

    class _NominalPriceFactor(FactorBase):
        DATA_FREQUENCY = OUTPUT_FREQUENCY = "1d"
        CAUSAL_VECTORIZED = True

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            return data[["timestamp_utc", "instrument_id"]].assign(factor_value=data["close"])

    gate_kw = dict(seed=42, n_truncations=1, n_pit_samples=1, use_cache=False)
    with duckdb.connect(str(src_db), read_only=True) as conn:
        slot = build_cn_equity_bars(conn, frequency="1d")
        common = dict(stock_pool=insts, slot=slot, analysis_mode="cross_sectional")
        dim_f = _DimlessFactor(None, "dim", days[0], days[-1], **common)
        nom_f = _NominalPriceFactor(None, "nom", days[0], days[-1], **common)
        bat = batch_verify_factor_causality([dim_f, nom_f], batch_size=4, **gate_kw)
    assert dim_f.captured_full is not None
    return _DimlessFactor, _NominalPriceFactor, insts, gate_kw, dim_f.captured_full, bat.results[0], bat.results[1]


@pytest.mark.parametrize("scale_k", [0.01, 3.7, 100.0])
def test_nere3705_s1_5_i7_batch_shared_causal_gate_scale_invariance(
    _nere3705_dyn_pool_fast_db: tuple[Path, list[str]],
    _nere3705_s1_5_unscaled_ref,
    tmp_path: Path,
    scale_k: float,
) -> None:
    """NERE-3705 S1-5 / P1-3 (I7): batch shared cold causal gate preserves cross-scale numeric values and gate parity."""
    import shutil
    from backtest_and_analysis.evaluation.causal_gate import batch_verify_factor_causality, verify_factor_causality
    from slots.cn_equity_bars import build_cn_equity_bars

    src_db, days = _nere3705_dyn_pool_fast_db
    dim_cls, nom_cls, insts, gate_kw, ref_dim_frame, ref_dim_gate, ref_nom_gate = _nere3705_s1_5_unscaled_ref

    scaled_db = tmp_path / f"i7_gate_{scale_k}.duckdb"
    shutil.copy2(src_db, scaled_db)
    with duckdb.connect(str(scaled_db)) as rw:
        rw.execute(
            "UPDATE main.market_bars_1d SET open = open * ?, high = high * ?, low = low * ?, close = close * ?, volume = volume / ?",
            [scale_k, scale_k, scale_k, scale_k, scale_k],
        )
        rw.execute(
            "UPDATE main.equity_daily_limits_and_halt SET pre_close = pre_close * ?, high_limit = high_limit * ?, low_limit = low_limit * ?",
            [scale_k, scale_k, scale_k],
        )

    with duckdb.connect(str(scaled_db), read_only=True) as conn:
        slot = build_cn_equity_bars(conn, frequency="1d")
        common = dict(stock_pool=insts, slot=slot, analysis_mode="cross_sectional")
        dim_f = dim_cls(None, "dim", days[0], days[-1], **common)
        nom_f = nom_cls(None, "nom", days[0], days[-1], **common)
        bat = batch_verify_factor_causality([dim_f, nom_f], batch_size=4, **gate_kw)
        assert bat.stats["hits"] == 1
        assert dim_f.captured_full is not None
        assert_cold_gate_scale_parity(ref_dim_frame, dim_f.captured_full, ref_dim_gate, bat.results[0])
        assert bat.results[0].price_scale_invariant is True
        assert bat.results[1].price_scale_invariant is False
        assert bat.results[1].semantic_summary() == ref_nom_gate.semantic_summary()
        for i, (cls, name) in enumerate(((dim_cls, "dim"), (nom_cls, "nom"))):
            solo = verify_factor_causality(cls(None, name, days[0], days[-1], **common), **gate_kw)
            assert bat.results[i].semantic_summary() == solo.semantic_summary()


def test_nere3705_r2_p1_1_uncached_non_pit_batch_preserves_checks(tmp_path: Path) -> None:
    """NERE-3705 R2 P1-1: cache-bypassed non-PIT factor in batch_verify_factor_causality matches reference checks."""
    from backtest_and_analysis.evaluation.causal_gate import batch_verify_factor_causality, verify_factor_causality
    from fixtures.native_cn_equity_mini import OPEN_DAYS, build_native_cn_equity_mini_db
    from slots.cn_equity_bars import build_cn_equity_bars

    class LocalTransform(FactorBase):
        DATA_FREQUENCY = OUTPUT_FREQUENCY = "1d"
        CAUSAL_VECTORIZED = True

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            close = data["close"].to_numpy()
            close[:] *= 2
            return data[["timestamp_utc", "instrument_id"]].assign(factor_value=close / data["open"])

    db = build_native_cn_equity_mini_db(tmp_path / "mini.duckdb", include_5m=False)
    with duckdb.connect(str(db), read_only=True) as conn:
        slot = build_cn_equity_bars(conn, frequency="1d")

        def make():
            return LocalTransform(
                None, "f", str(OPEN_DAYS[0]), str(OPEN_DAYS[-1]),
                stock_pool=["000001.XSHE"], slot=slot, analysis_mode="cross_sectional", pit_enabled=False,
            )

        opts = dict(use_cache=False, n_truncations=2, n_pit_samples=1, seed=42)
        ref = verify_factor_causality(make(), **opts)
        run = batch_verify_factor_causality([make()], **opts)
        assert run.stats["bypasses"] == 1
        assert run.results[0].semantic_summary() == ref.semantic_summary()


@pytest.mark.parametrize("variant", ["causal", "tail_leak"])
def test_nere3717_rebalance_tail_compares_same_decision(variant: str) -> None:
    """NERE-3717 R1 P1-1: collapse weekend/same-T-1 rebalance decisions so causal factors pass and tail leaks fail."""
    dates = pd.bdate_range("2024-01-02", "2024-01-30")
    raw = pd.DataFrame(
        [(d, s, 100.0 + i + j, 1.0) for i, d in enumerate(dates) for j, s in enumerate("ABC")],
        columns=["date", "code", "close", "factor"],
    )
    schedule = [(4, "A"), (8, "B"), (10, "C"), (12, "A"),
                (16, "B"), (20, "A"), (21, "B"), (22, "C")]

    class _RebalFactor(FactorBase):
        def _get_rebalance_pool_spec(self):
            return {"window_bars": 2, "rebalance_only": True}

        def _get_raw_data_for_factor(self):
            return raw.loc[raw["code"].isin(self.all_stocks)].copy()

        def calculate_factor(self, data):
            piv = data.pivot(index="date", columns="code", values="close").sort_index()
            if (
                variant == "tail_leak"
                and pd.Timestamp(self.end_date) >= pd.Timestamp("2024-01-22")
                and pd.Timestamp("2024-01-15") in piv.index
            ):
                piv.loc[pd.Timestamp("2024-01-15")] += 999.0
            return piv

    factor = _RebalFactor(
        None, f"rebal_{variant}", "2024-01-02", "2024-01-30",
        data_bindings={}, pit_enabled=False, use_dynamic_pool=True,
        stock_pools_by_period={f"2024-01-{d:02d}": [s] for d, s in schedule},
    )
    result = verify_factor_causality(factor, use_cache=False)
    if variant == "causal":
        assert result.ok, result.mismatched_samples
    else:
        assert (result.ok, result.status, result.failure_reason) == (
            False, "failed_rejected", "lookahead_truncation_mismatch",
        )


@pytest.fixture(scope="module")
def _nere3726_f2_4_slot_1d(_nere3705_dyn_pool_fast_db: tuple[Path, list[str]]):
    """Module-scoped read-only 1d cn_equity_bars Slot to keep F2-4 call duration well under 2s."""
    from slots.cn_equity_bars import build_cn_equity_bars

    db_path, days = _nere3705_dyn_pool_fast_db
    conn = duckdb.connect(str(db_path), read_only=True)
    try:
        yield build_cn_equity_bars(conn, frequency="1d"), days
    finally:
        conn.close()


def test_nere3726_f2_4_baseline_zero_secondary_copy_and_i1_i4_i7_parity(
    _nere3726_f2_4_slot_1d,
    _nere3705_s1_2_clean_refs,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NERE-3726 F2-4 (I1/I4/I7): get_or_build_baseline reuses _bar_cache RO backing arrays with 0 evictions & exact solo parity."""
    from backtest_and_analysis.evaluation.batch_causal_gate import BatchSharedCausalGateContext
    from backtest_and_analysis.evaluation.causal_gate import batch_verify_factor_causality

    slot, days = _nere3726_f2_4_slot_1d
    clean_cls, pools, gate_kw, clean_refs = _nere3705_s1_2_clean_refs

    orig_build_bl = BatchSharedCausalGateContext.get_or_build_baseline
    reused_grid_cols: list[set[str]] = []
    reused_bars_cols: list[set[str]] = []

    def _inspecting_build_bl(self_ctx: BatchSharedCausalGateContext, cache_key: str, builder):
        was_cached = cache_key in self_ctx._baseline_cache
        res = orig_build_bl(self_ctx, cache_key, builder)
        if not was_cached and cache_key in self_ctx._baseline_cache and self_ctx._bar_cache:
            bar_entry = next(reversed(self_ctx._bar_cache.values()))
            bl_bars, bl_grid = self_ctx._baseline_cache[cache_key]
            raw_map = {n: d for n, d, _ in bar_entry.grid.columns}
            in_map = {n: d for n, d, _ in bl_grid.columns}
            reused_grid_cols.append({
                n for n in in_map
                if n in raw_map and (
                    in_map[n] is raw_map[n]
                    or (getattr(in_map[n], "_ndarray", None) is not None and in_map[n]._ndarray is getattr(raw_map[n], "_ndarray", None))
                )
            })
            if bl_bars is not None:
                bars_map = {n: d for n, d, _ in bar_entry.bars.columns}
                adj_map = {n: d for n, d, _ in bl_bars.columns}
                reused_bars_cols.append({
                    n for n in adj_map
                    if n in bars_map and (
                        adj_map[n] is bars_map[n]
                        or (getattr(adj_map[n], "_ndarray", None) is not None and adj_map[n]._ndarray is getattr(bars_map[n], "_ndarray", None))
                    )
                })
        return res

    monkeypatch.setattr(BatchSharedCausalGateContext, "get_or_build_baseline", _inspecting_build_bl)

    common = dict(
        slot=slot, analysis_mode="cross_sectional",
        use_dynamic_pool=True, dynamic_pool_mode="factor", stock_pools_by_period=pools,
    )
    factors = [clean_cls(None, f"clean_w{w}", days[0], days[-1], win=w, **common) for w in (2, 3)]
    bat = batch_verify_factor_causality(factors, batch_size=2, max_entries=2, **gate_kw)

    assert bat.batches == 1 and bat.stats["evictions"] == 0
    assert bat.stats["hits"] == 1 and bat.stats["baseline_hits"] == 1
    assert reused_grid_cols and {"instrument_id", "session_id", "timestamp_utc"} <= reused_grid_cols[0]
    assert reused_bars_cols and {"instrument_id", "session_id", "timestamp_utc"} <= reused_bars_cols[0]
    for ref_r, cand_r in zip(clean_refs, bat.results, strict=True):
        assert cand_r.ok and cand_r.causal_passed
        assert_existing_probe_parity(ref_r.probe_comparisons, cand_r.probe_comparisons)
        assert cand_r.semantic_summary() == ref_r.semantic_summary()


# ---------------------------------------------------------------------------
# NERE-3768: Wave 2A shared 2a read-only metadata & dynamic pool mask (M1-M5)
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def _nere3768_slot_5m(tmp_path_factory: pytest.TempPathFactory):
    """Module-scoped read-only 5min cn_equity_bars Slot spanning holiday + weekend + split."""
    from fixtures.native_cn_equity_mini import OPEN_DAYS, build_native_cn_equity_mini_db
    from slots.cn_equity_bars import build_cn_equity_bars

    db_path = build_native_cn_equity_mini_db(tmp_path_factory.mktemp("nere3768_5m") / "mini5m.duckdb", include_5m=True)
    conn = duckdb.connect(str(db_path), read_only=True)
    try:
        yield build_cn_equity_bars(conn, frequency="5min"), [str(d) for d in OPEN_DAYS[:6]]
    finally:
        conn.close()


class _Nere3768TwoStage5mFactor(FactorBase):
    DATA_FREQUENCY = "5min"
    OUTPUT_FREQUENCY = "1d"
    CAUSAL_VECTORIZED = True

    def __init__(self, *args, window_days: int = 2, chunk_sessions: int = 2, **kwargs):
        self.window_days = window_days
        self.chunk_sessions = chunk_sessions
        super().__init__(*args, **kwargs)

    def _get_cache_inputs(self) -> dict[str, object]:
        return {"window_days": self.window_days, "chunk_sessions": self.chunk_sessions}

    def reduce_intraday_session(self, session_bars: pd.DataFrame) -> pd.DataFrame:
        obs = session_bars.loc[session_bars["observed"].astype(bool)]
        if obs.empty:
            return pd.DataFrame(columns=["instrument_id", "session_id", "ret_intra"])
        first_open = obs.groupby(["instrument_id", "session_id"], sort=False)["open"].first()
        last_close = obs.groupby(["instrument_id", "session_id"], sort=False)["close"].last()
        return (last_close / first_open - 1.0).rename("ret_intra").reset_index()

    def calculate_daily_from_reduced(self, daily_panel: pd.DataFrame) -> pd.DataFrame:
        piv = daily_panel.pivot(index="timestamp_utc", columns="instrument_id", values="ret_intra").sort_index()
        out = piv.rolling(self.window_days, min_periods=1).mean()
        return out.stack(future_stack=True).rename("factor_value").reset_index()


@pytest.fixture(scope="module")
def _nere3768_m1_solo_refs(_nere3726_f2_4_slot_1d, _nere3768_slot_5m):
    """Module-scoped solo references & call counts for M1 so parametrized calls stay < 2s."""
    from collections import defaultdict
    from backtest_and_analysis.evaluation import causal_gate as cg
    from backtest_and_analysis.evaluation.causal_gate import verify_factor_causality
    from utils.slots.causal_scope import _ACTIVE_CAUSAL_PROBE_IDS as active_probe_ids

    gate_kw = dict(seed=42, n_truncations=1, n_pit_samples=1, use_cache=False)
    slot, days = _nere3726_f2_4_slot_1d
    pools = {
        days[0]: ["000001.XSHE", "000002.XSHE", "600000.XSHG"],
        days[3]: ["000001.XSHE", "600000.XSHG"],
        days[6]: ["000001.XSHE", "000002.XSHE", "600000.XSHG"],
        days[8]: ["000001.XSHE", "000002.XSHE", "600036.XSHG"],
    }

    class _WarmupRetFactor(FactorBase):
        DATA_FREQUENCY = OUTPUT_FREQUENCY = "1d"
        CAUSAL_VECTORIZED = True

        def __init__(self, *args, win: int = 2, **kwargs):
            self.win = win
            super().__init__(*args, **kwargs)

        def _get_cache_inputs(self) -> dict[str, object]:
            return {"win": self.win}

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            ma = self.session_rolling(data, "close", self.win, min_periods=self.win, within_session=False)
            return data[["timestamp_utc", "instrument_id"]].assign(factor_value=data["close"] / ma - 1.0)

    common1 = dict(slot=slot, analysis_mode="cross_sectional", use_dynamic_pool=True, dynamic_pool_mode="factor", stock_pools_by_period=pools)
    make_1d = lambda: [_WarmupRetFactor(None, f"w{w}", days[0], days[-1], win=w, **common1) for w in (2, 3)]

    slot5, days5 = _nere3768_slot_5m
    pools5 = {
        days5[0]: ["000001.XSHE", "000002.XSHE"],
        days5[2]: ["000001.XSHE"],
        days5[4]: ["000001.XSHE", "000002.XSHE"],
    }
    common5 = dict(
        slot=slot5, data_frequency="5min", output_frequency="1d", analysis_mode="cross_sectional",
        chunk_sessions=2, use_dynamic_pool=True, dynamic_pool_mode="factor", stock_pools_by_period=pools5,
    )
    make_5m = lambda: [_Nere3768TwoStage5mFactor(None, f"m{w}", days5[0], days5[-1], window_days=w, **common5) for w in (2, 3)]

    orig_pool, orig_split, orig_cmp = FactorBase.get_stock_pool_for_date, cg._find_split_interior_dates, cg._compare_value_arrays
    out: dict[str, tuple[Any, list[Any], int, int, dict[str, list[Any]]]] = {}
    for key, factory in (("1d", make_1d), ("5min_lockstep", make_5m)):
        cnt = {"pool": 0, "split": 0}
        seen_nan: dict[str, list[Any]] = defaultdict(list)
        factors = factory()
        id_to_name = {id(f): f.factor_name for f in factors}
        def _sp(self_f, d: str, _c=cnt):
            _c["pool"] += 1
            return orig_pool(self_f, d)
        def _ss(*a, _c=cnt, **kw):
            _c["split"] += 1
            return orig_split(*a, **kw)
        def _sc(expected, actual, _s=seen_nan, _m=id_to_name, **opts):
            for fid in active_probe_ids.get() & _m.keys():
                _s[_m[fid]].append(tuple((a.shape, np.isnan(a).tobytes()) for a in (expected, actual)))
            return orig_cmp(expected, actual, **opts)
        FactorBase.get_stock_pool_for_date = _sp  # type: ignore[assignment]
        cg._find_split_interior_dates = _ss  # type: ignore[assignment]
        cg._compare_value_arrays = _sc  # type: ignore[assignment]
        try:
            solo = [verify_factor_causality(f, **gate_kw) for f in factors]
        finally:
            FactorBase.get_stock_pool_for_date = orig_pool  # type: ignore[assignment]
            cg._find_split_interior_dates = orig_split  # type: ignore[assignment]
            cg._compare_value_arrays = orig_cmp  # type: ignore[assignment]
        assert set(seen_nan) == set(id_to_name.values())
        out[key] = (factory, solo, cnt["pool"], cnt["split"], {k: sorted(v) for k, v in seen_nan.items()})
    return out, gate_kw


@pytest.mark.parametrize("mode", ["1d", "5min_lockstep"])
def test_nere3768_m1_shared_2a_meta_parity_and_hit_reduction(
    _nere3768_m1_solo_refs,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    """NERE-3768 M1 (I1/I2/I4/I7): 1d & 5min lockstep exact parity (incl. NaN positions & per-cutoff counts) + call reduction."""
    from collections import defaultdict
    from backtest_and_analysis.evaluation import causal_gate as cg
    from backtest_and_analysis.evaluation.causal_gate import batch_verify_factor_causality
    from utils.slots.causal_scope import _ACTIVE_CAUSAL_PROBE_IDS as active_probe_ids

    refs_by_mode, gate_kw = _nere3768_m1_solo_refs
    make_factors, solo_res, solo_pool, solo_split, solo_nan_sigs = refs_by_mode[mode]

    orig_pool = FactorBase.get_stock_pool_for_date
    orig_split = cg._find_split_interior_dates
    orig_cmp = cg._compare_value_arrays
    counts = {"pool": 0, "split": 0}
    bat_factors = make_factors()
    id_to_name = {id(f): f.factor_name for f in bat_factors}
    bat_nan: dict[str, list[Any]] = defaultdict(list)

    def _spy_pool(self_f, date: str):
        counts["pool"] += 1
        return orig_pool(self_f, date)

    def _spy_split(*args, **kwargs):
        counts["split"] += 1
        return orig_split(*args, **kwargs)

    def _spy_cmp(expected, actual, **opts):
        for fid in active_probe_ids.get() & id_to_name.keys():
            bat_nan[id_to_name[fid]].append(tuple((a.shape, np.isnan(a).tobytes()) for a in (expected, actual)))
        return orig_cmp(expected, actual, **opts)

    monkeypatch.setattr(FactorBase, "get_stock_pool_for_date", _spy_pool)
    monkeypatch.setattr(cg, "_find_split_interior_dates", _spy_split)
    monkeypatch.setattr(cg, "_compare_value_arrays", _spy_cmp)

    bat = batch_verify_factor_causality(bat_factors, batch_size=4, **gate_kw)
    bat_pool, bat_split = counts["pool"], counts["split"]

    assert bat.batches == 1
    assert bat.stats["meta_hits"] > 0
    assert bat_pool < solo_pool
    if mode == "1d":
        assert bat_pool * 2 < solo_pool
        assert solo_split == 2 and bat_split == 1
    assert set(bat_nan) == set(solo_nan_sigs)
    assert {k: sorted(v) for k, v in bat_nan.items()} == solo_nan_sigs
    for ref_r, cand_r in zip(solo_res, bat.results, strict=True):
        assert cand_r.ok and cand_r.causal_passed
        assert cand_r.checks_performed == ref_r.checks_performed
        assert cand_r.truncation_cutoffs == ref_r.truncation_cutoffs
        assert cand_r.pit_sample_cutoffs == ref_r.pit_sample_cutoffs
        assert cand_r.effective_truncation_comparisons == ref_r.effective_truncation_comparisons
        assert cand_r.effective_pit_comparisons == ref_r.effective_pit_comparisons
        assert cand_r.probe_comparisons == ref_r.probe_comparisons
        assert cand_r.semantic_summary() == ref_r.semantic_summary()
        if mode == "1d":
            assert_existing_probe_parity(ref_r.probe_comparisons, cand_r.probe_comparisons)


def test_nere3768_m2_dynamic_pool_temp_mutation_isolation_i4(_nere3726_f2_4_slot_1d) -> None:
    """NERE-3768 M2 (I4): pool_mask isolates _scoped_dynamic_pool_prefix / _without_future_pool_members and rejects OOP leaks."""
    from backtest_and_analysis.evaluation.batch_causal_gate import BatchSharedCausalGateContext
    from backtest_and_analysis.evaluation.causal_gate import (
        _gate_pool_mask,
        _scoped_dynamic_pool_prefix,
        _without_future_pool_members,
        batch_verify_factor_causality,
        verify_factor_causality,
    )
    from utils.factor_core import bar_bridge

    slot, days = _nere3726_f2_4_slot_1d
    pools = {
        days[0]: ["000001.XSHE", "000002.XSHE", "600000.XSHG"],
        days[3]: ["000001.XSHE", "600000.XSHG"],
        days[6]: ["000001.XSHE", "000002.XSHE", "600000.XSHG"],
    }

    class _CleanFactor(FactorBase):
        DATA_FREQUENCY = OUTPUT_FREQUENCY = "1d"
        CAUSAL_VECTORIZED = True

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            ma = self.session_rolling(data, "close", 2, min_periods=2, within_session=False)
            return data[["timestamp_utc", "instrument_id"]].assign(factor_value=data["close"] / ma - 1.0)

    class _OopLeakFactor(FactorBase):
        DATA_FREQUENCY = OUTPUT_FREQUENCY = "1d"
        CAUSAL_VECTORIZED = True

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            cs_mean = data.groupby("session_id")["close"].transform("mean")
            return data[["timestamp_utc", "instrument_id"]].assign(factor_value=data["close"] / cs_mean - 1.0)

    common = dict(slot=slot, analysis_mode="cross_sectional", use_dynamic_pool=True, dynamic_pool_mode="factor", stock_pools_by_period=pools)
    f = _CleanFactor(None, "probe_f", days[0], days[-1], **common)
    _, grid, _ = bar_bridge._read_slot_bars_uncached(f, execution=False, adjust_signal=False)
    with BatchSharedCausalGateContext() as ctx:
        pm_base = _gate_pool_mask(f, grid)
        np.testing.assert_array_equal(pm_base, bar_bridge._pool_mask(f, grid))
        with _scoped_dynamic_pool_prefix(f, pd.Timestamp(days[4])):
            pm_prefix = _gate_pool_mask(f, grid)
            np.testing.assert_array_equal(pm_prefix, bar_bridge._pool_mask(f, grid))
            assert not np.array_equal(pm_prefix, pm_base)
        with _without_future_pool_members(f, grid["session_id"].astype(str), days[4], {"000002.XSHE"}) as applied:
            assert applied
            pm_cf = _gate_pool_mask(f, grid)
            np.testing.assert_array_equal(pm_cf, bar_bridge._pool_mask(f, grid))
            assert not np.array_equal(pm_cf, pm_base)
        pm_restored = _gate_pool_mask(f, grid)
        np.testing.assert_array_equal(pm_restored, pm_base)
        assert ctx.meta_hits >= 1

    gate_kw = dict(seed=42, n_truncations=1, n_pit_samples=1, use_cache=False)
    solo_leak = verify_factor_causality(_OopLeakFactor(None, "leak", days[0], days[-1], **common), **gate_kw)
    bat = batch_verify_factor_causality(
        [_CleanFactor(None, "clean", days[0], days[-1], **common), _OopLeakFactor(None, "leak", days[0], days[-1], **common)],
        batch_size=2, **gate_kw,
    )
    assert bat.results[0].ok and bat.results[0].causal_passed
    assert bat.results[1].ok is False and bat.results[1].failure_reason == "out_of_pool_section_contamination"
    assert bat.results[1].semantic_summary() == solo_leak.semantic_summary()


def test_nere3768_m3_custom_get_stock_pool_for_date_fail_closed_bypass(_nere3726_f2_4_slot_1d) -> None:
    """NERE-3768 M3: subclass overriding get_stock_pool_for_date forces fail-closed meta_bypasses > 0."""
    from backtest_and_analysis.evaluation.batch_causal_gate import BatchSharedCausalGateContext
    from backtest_and_analysis.evaluation.causal_gate import _gate_pool_mask, batch_verify_factor_causality, verify_factor_causality
    from utils.factor_core import bar_bridge

    slot, days = _nere3726_f2_4_slot_1d
    pools = {
        days[0]: ["000001.XSHE", "000002.XSHE", "600000.XSHG"],
        days[5]: ["000001.XSHE", "600000.XSHG"],
    }

    class _StdFactor(FactorBase):
        DATA_FREQUENCY = OUTPUT_FREQUENCY = "1d"
        CAUSAL_VECTORIZED = True

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            ma = self.session_rolling(data, "close", 2, min_periods=2, within_session=False)
            return data[["timestamp_utc", "instrument_id"]].assign(factor_value=data["close"] / ma - 1.0)

    class _CustomPoolFactor(_StdFactor):
        def get_stock_pool_for_date(self, date: str) -> list[str]:
            return [s for s in super().get_stock_pool_for_date(date) if s != "000002.XSHE"]

    common = dict(slot=slot, analysis_mode="cross_sectional", use_dynamic_pool=True, dynamic_pool_mode="factor", stock_pools_by_period=pools)
    std_f = _StdFactor(None, "std", days[0], days[-1], **common)
    cust_f = _CustomPoolFactor(None, "cust", days[0], days[-1], **common)
    _, grid, _ = bar_bridge._read_slot_bars_uncached(std_f, execution=False, adjust_signal=False)

    with BatchSharedCausalGateContext() as ctx:
        pm_std = _gate_pool_mask(std_f, grid)
        pm_cust = _gate_pool_mask(cust_f, grid)
        assert ctx.meta_bypasses >= 1
        assert not np.array_equal(pm_std, pm_cust)
        np.testing.assert_array_equal(pm_cust, bar_bridge._pool_mask(cust_f, grid))
        assert not pm_cust[grid["instrument_id"].eq("000002.XSHE").to_numpy()].any()

    gate_kw = dict(seed=42, n_truncations=1, n_pit_samples=1, use_cache=False)
    solo_cust = verify_factor_causality(_CustomPoolFactor(None, "cust", days[0], days[-1], **common), **gate_kw)
    bat = batch_verify_factor_causality(
        [_StdFactor(None, "std", days[0], days[-1], **common), _CustomPoolFactor(None, "cust", days[0], days[-1], **common)],
        batch_size=2, **gate_kw,
    )
    assert bat.stats["meta_bypasses"] > 0
    assert bat.results[0].ok and bat.results[0].causal_passed
    assert bat.results[1].semantic_summary() == solo_cust.semantic_summary()


def test_nere3768_m4_readonly_mutation_guard_and_exit_cleanup(_nere3726_f2_4_slot_1d) -> None:
    """NERE-3768 M4: cached pool_mask is read-only, split/boundary lists are cloned, and __exit__ clears all meta caches."""
    from backtest_and_analysis.evaluation.batch_causal_gate import BatchSharedCausalGateContext
    from backtest_and_analysis.evaluation.causal_gate import (
        _clock_avail_map,
        _gate_find_boundary_cutoffs,
        _gate_find_dynamic_pool_boundary_cutoffs,
        _gate_find_split_interior_dates,
        _gate_pool_mask,
        _map_bar_available_at,
        _read_gate_slot_bars,
    )

    slot, days = _nere3726_f2_4_slot_1d
    pools = {
        days[0]: ["000001.XSHE", "000002.XSHE", "600000.XSHG"],
        days[3]: ["000001.XSHE", "600000.XSHG"],
        days[6]: ["000001.XSHE", "000002.XSHE", "600000.XSHG"],
    }

    class _SimpleFactor(FactorBase):
        DATA_FREQUENCY = OUTPUT_FREQUENCY = "1d"
        CAUSAL_VECTORIZED = True

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            return data[["timestamp_utc", "instrument_id"]].assign(factor_value=data["close"])

    f = _SimpleFactor(None, "m4", days[0], days[-1], slot=slot, analysis_mode="cross_sectional", use_dynamic_pool=True, stock_pools_by_period=pools)
    with BatchSharedCausalGateContext() as ctx:
        _, grid, _ = _read_gate_slot_bars(f, execution=False, adjust_signal=False)
        bkey = ctx.last_bar_cache_key
        assert bkey is not None
        pm = _gate_pool_mask(f, grid)
        pm_orig = pm.copy()
        assert pm.flags.writeable is False
        with pytest.raises(ValueError, match="read-only"):
            pm[0] = not pm[0]
        # R1 P1-3: mutating .shape on a returned mask view must not leak to peer cache hits.
        pm.shape = (len(pm), 1)
        pm_peer = _gate_pool_mask(f, grid)
        assert pm_peer.shape == (len(grid),) and pm_peer.flags.writeable is False
        np.testing.assert_array_equal(pm_peer, pm_orig)

        clk = f._slot_clock()
        avail = _map_bar_available_at(grid, _clock_avail_map(clk))
        cutoffs = list(pd.DatetimeIndex(avail.dropna().drop_duplicates().sort_values()))
        interior = cutoffs[:-1]

        sp1 = _gate_find_split_interior_dates(grid, avail, interior, "factor", bar_cache_key=bkey)
        sp_orig = list(sp1)
        assert sp_orig
        sp1.clear()
        sp1.append(pd.Timestamp("1999-01-01", tz="UTC"))
        sp2 = _gate_find_split_interior_dates(grid, avail, interior, "factor", bar_cache_key=bkey)
        assert sp2 == sp_orig

        bc1 = _gate_find_boundary_cutoffs(grid, clk, interior, bar_cache_key=bkey)
        bc_orig = list(bc1)
        assert bc_orig
        bc1.clear()
        bc2 = _gate_find_boundary_cutoffs(grid, clk, interior, bar_cache_key=bkey)
        assert bc2 == bc_orig

        dp1 = _gate_find_dynamic_pool_boundary_cutoffs(f, grid, avail, cutoffs, interior, bar_cache_key=bkey)
        dp_orig = list(dp1)
        assert dp_orig
        dp1.clear()
        dp2 = _gate_find_dynamic_pool_boundary_cutoffs(f, grid, avail, cutoffs, interior, bar_cache_key=bkey)
        assert dp2 == dp_orig
        assert ctx.meta_entries > 0 and ctx.meta_bytes > 0 and ctx.meta_hits >= 4

    assert ctx.entries == 0 and ctx.meta_entries == 0 and ctx.meta_bytes == 0
    assert not ctx._meta_cache


@pytest.fixture(scope="module")
def _nere3768_m5_solo_refs(_nere3726_f2_4_slot_1d):
    """Module-scoped solo references for M5 I1/I7 zero-degradation checks (< 2s per parametrized call)."""
    from backtest_and_analysis.evaluation.causal_gate import verify_factor_causality
    from utils.contracts.factor_contract import FactorContract

    slot, days = _nere3726_f2_4_slot_1d
    pools = {
        days[0]: ["000001.XSHE", "000002.XSHE", "600000.XSHG"],
        days[3]: ["000001.XSHE", "600000.XSHG"],
        days[6]: ["000001.XSHE", "000002.XSHE", "600000.XSHG"],
    }

    class _CleanDimless(FactorBase):
        DATA_FREQUENCY = OUTPUT_FREQUENCY = "1d"
        CAUSAL_VECTORIZED = True

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            ma = self.session_rolling(data, "close", 2, min_periods=2, within_session=False)
            return data[["timestamp_utc", "instrument_id"]].assign(factor_value=data["close"] / ma - 1.0)

    class _LookaheadShift(FactorBase):
        DATA_FREQUENCY = OUTPUT_FREQUENCY = "1d"
        CAUSAL_VECTORIZED = True

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            p = data.pivot(index="timestamp_utc", columns="instrument_id", values="close").sort_index()
            return p.shift(-1) / p - 1.0

    class _ScaleSensitiveDeclared(FactorBase):
        DATA_FREQUENCY = OUTPUT_FREQUENCY = "1d"
        CAUSAL_VECTORIZED = True
        FACTOR_CONTRACT = FactorContract(price_scale_invariant=True, required_fields=("close",))

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            return data[["timestamp_utc", "instrument_id"]].assign(factor_value=data["close"])

    common = dict(slot=slot, analysis_mode="cross_sectional", use_dynamic_pool=True, dynamic_pool_mode="factor", stock_pools_by_period=pools)
    make_all = lambda: [
        _CleanDimless(None, "clean", days[0], days[-1], **common),
        _LookaheadShift(None, "cheat_i1", days[0], days[-1], **common),
        _ScaleSensitiveDeclared(None, "cheat_i7", days[0], days[-1], **common),
    ]
    gate_kw = dict(seed=42, n_truncations=1, n_pit_samples=1, use_cache=False)
    solo_res = [verify_factor_causality(f, **gate_kw) for f in make_all()]
    return make_all, solo_res, gate_kw


@pytest.mark.parametrize("budget_case", ["max_meta_entries_1", "tiny_meta_bytes"])
def test_nere3768_m5_i1_i7_zero_degradation_and_budget_eviction(
    _nere3726_f2_4_slot_1d,
    _nere3768_m5_solo_refs,
    budget_case: str,
) -> None:
    """NERE-3768 M5 (I1/I7): lookahead & scale-sensitive cheaters rejected under unified entry/byte budgets (incl. key bytes)."""
    from backtest_and_analysis.evaluation.batch_causal_gate import BatchSharedCausalGateContext
    from backtest_and_analysis.evaluation.causal_gate import _gate_pool_mask, batch_verify_factor_causality

    with pytest.raises(ValueError, match="max_meta_entries"):
        BatchSharedCausalGateContext(max_meta_entries=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_meta_cache_bytes"):
        BatchSharedCausalGateContext(max_meta_cache_bytes=0)

    if budget_case == "max_meta_entries_1":
        # R1 P1-1: unified entry cap enforced across generic meta, pool members, and pool masks.
        slot, days = _nere3726_f2_4_slot_1d
        f_cap = FactorBase(
            None, "cap", days[0], days[-1], slot=slot, data_frequency="1d",
            output_frequency="1d", analysis_mode="cross_sectional",
            use_dynamic_pool=True, stock_pools_by_period={days[0]: ["000001.XSHE"]},
        )
        grid_cap = pd.DataFrame({"instrument_id": ["000001.XSHE"], "session_id": [days[0]]})
        with BatchSharedCausalGateContext(max_meta_entries=1) as ctx_cap:
            ctx_cap.get_or_build_meta("clock", lambda: ("clock",))
            np.testing.assert_array_equal(_gate_pool_mask(f_cap, grid_cap), [True])
            assert ctx_cap.meta_entries <= 1
    else:
        # R1 P1-2: byte budget counts retained cache key bytes alongside value bytes.
        large_cutoffs = tuple(pd.date_range("2020-01-01", periods=1000, freq="D"))
        with BatchSharedCausalGateContext(max_meta_cache_bytes=128) as ctx_key:
            assert ctx_key.get_or_build_meta(("cutoffs", large_cutoffs), tuple) == ()
            assert ctx_key.meta_entries == 0
            assert ctx_key.meta_bypasses == 1

    make_all, solo_res, gate_kw = _nere3768_m5_solo_refs
    budget_kw = {"max_meta_entries": 1} if budget_case == "max_meta_entries_1" else {"max_meta_cache_bytes": 16}
    bat = batch_verify_factor_causality(make_all(), batch_size=4, **budget_kw, **gate_kw)

    if budget_case == "max_meta_entries_1":
        assert bat.stats["meta_evictions"] > 0
    else:
        assert bat.stats["meta_bypasses"] > 0
    assert bat.results[0].ok and bat.results[0].causal_passed and bat.results[0].price_scale_invariant is True
    assert bat.results[1].ok is False and bat.results[1].causal_passed is False
    assert bat.results[2].ok is False and bat.results[2].failure_reason == "lookahead_price_scale_invariant_contract_mismatch"
    for ref_r, cand_r in zip(solo_res, bat.results, strict=True):
        assert cand_r.semantic_summary() == ref_r.semantic_summary()
        assert cand_r.probe_comparisons == ref_r.probe_comparisons


class _Nere3769TwoStage5mWithCalcFactor(_Nere3768TwoStage5mFactor):
    """5min two-stage factor also implementing calculate_factor to cover 5m_par_in & s1_par_future_bar probes."""

    def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
        obs = data.loc[data["observed"].astype(bool)]
        if obs.empty:
            return pd.DataFrame(columns=["timestamp_utc", "instrument_id", "factor_value"])
        first_open = obs.groupby(["instrument_id", "session_id"], sort=False)["open"].first()
        last_close = obs.groupby(["instrument_id", "session_id"], sort=False)["close"].last()
        ret = (last_close / first_open - 1.0).rename("ret_intra").reset_index()
        sess_ts = data.groupby(["instrument_id", "session_id"], sort=False)["timestamp_utc"].max().reset_index()
        daily = sess_ts.merge(ret, on=["instrument_id", "session_id"], how="left")
        return self.calculate_daily_from_reduced(daily)


@pytest.fixture(scope="module")
def _nere3769_slot_5m(tmp_path_factory: pytest.TempPathFactory):
    """Module-scoped read-only 5min cn_equity_bars Slot with data_revision enabled for shared bar/probe cache."""
    from fixtures.native_cn_equity_mini import OPEN_DAYS, build_native_cn_equity_mini_db
    from slots.cn_equity_bars import build_cn_equity_bars
    from utils.data_revision import advance_revision

    db_path = build_native_cn_equity_mini_db(tmp_path_factory.mktemp("nere3769_5m") / "mini5m.duckdb", include_5m=True)
    with duckdb.connect(str(db_path)) as rw_conn:
        advance_revision(rw_conn)
    conn = duckdb.connect(str(db_path), read_only=True)
    try:
        yield build_cn_equity_bars(conn, frequency="5min"), [str(d) for d in OPEN_DAYS[:6]]
    finally:
        conn.close()


@pytest.fixture(scope="module")
def _nere3769_p1_solo_refs(_nere3726_f2_4_slot_1d, _nere3769_slot_5m):
    """Module-scoped solo references & NaN-position traces for NERE-3769 P1 (keeps each test < 2s)."""
    from collections import defaultdict
    from backtest_and_analysis.evaluation import causal_gate as cg
    from backtest_and_analysis.evaluation.causal_gate import verify_factor_causality
    from utils.slots.causal_scope import _ACTIVE_CAUSAL_PROBE_IDS as active_probe_ids

    gate_kw = dict(seed=42, n_truncations=1, n_pit_samples=2, use_cache=False)
    slot, days = _nere3726_f2_4_slot_1d
    pools = {
        days[0]: ["000001.XSHE", "000002.XSHE", "600000.XSHG"],
        days[3]: ["000001.XSHE", "600000.XSHG"],
        days[6]: ["000001.XSHE", "000002.XSHE", "600000.XSHG"],
        days[8]: ["000001.XSHE", "000002.XSHE", "600036.XSHG"],
    }

    class _Warmup1dFactor(FactorBase):
        DATA_FREQUENCY = OUTPUT_FREQUENCY = "1d"
        CAUSAL_VECTORIZED = True

        def __init__(self, *args, win: int = 2, **kwargs):
            self.win = win
            super().__init__(*args, **kwargs)

        def _get_cache_inputs(self) -> dict[str, object]:
            return {"win": self.win}

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            ma = self.session_rolling(data, "close", self.win, min_periods=self.win, within_session=False)
            return data[["timestamp_utc", "instrument_id"]].assign(factor_value=data["close"] / ma - 1.0)

    c1 = dict(slot=slot, analysis_mode="cross_sectional", use_dynamic_pool=True, dynamic_pool_mode="factor", stock_pools_by_period=pools)
    make_1d = lambda: [_Warmup1dFactor(None, f"p1_w{w}", days[0], days[-1], win=w, **c1) for w in (2, 3)]

    slot5, days5 = _nere3769_slot_5m
    pools5 = {
        days5[0]: ["000001.XSHE", "000002.XSHE"],
        days5[2]: ["000001.XSHE"],
        days5[4]: ["000001.XSHE", "000002.XSHE"],
    }
    c5 = dict(
        slot=slot5, data_frequency="5min", output_frequency="1d", analysis_mode="cross_sectional",
        chunk_sessions=2, use_dynamic_pool=True, dynamic_pool_mode="factor", stock_pools_by_period=pools5,
    )
    make_5m = lambda: [_Nere3769TwoStage5mWithCalcFactor(None, f"p1_m{w}", days5[0], days5[-1], window_days=w, **c5) for w in (2, 3)]

    orig_cmp = cg._compare_value_arrays
    out: dict[str, tuple[Any, list[Any], dict[str, list[Any]]]] = {}
    for key, factory in (("1d", make_1d), ("5min_lockstep", make_5m)):
        seen_nan: dict[str, list[Any]] = defaultdict(list)
        factors = factory()
        id_to_name = {id(f): f.factor_name for f in factors}
        def _spy_cmp(expected, actual, _s=seen_nan, _m=id_to_name, **opts):
            for fid in active_probe_ids.get() & _m.keys():
                _s[_m[fid]].append(tuple((a.shape, np.isnan(a).tobytes()) for a in (expected, actual)))
            return orig_cmp(expected, actual, **opts)
        cg._compare_value_arrays = _spy_cmp  # type: ignore[assignment]
        try:
            solo = [verify_factor_causality(f, **gate_kw) for f in factors]
        finally:
            cg._compare_value_arrays = orig_cmp  # type: ignore[assignment]
        assert set(seen_nan) == set(id_to_name.values())
        out[key] = (factory, solo, {k: sorted(v) for k, v in seen_nan.items()})
    return out, gate_kw


@pytest.mark.parametrize("mode", ["1d", "5min_lockstep"])
def test_nere3769_p1_probe_cache_exact_parity_and_hits(
    _nere3769_p1_solo_refs,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    """NERE-3769 P1 (I1/I4/I7): 1d & 5min lockstep exact parity (probes/cutoffs/finite counts/NaN positions) + probe_hits > 0."""
    from collections import defaultdict
    from backtest_and_analysis.evaluation import causal_gate as cg
    from backtest_and_analysis.evaluation.causal_gate import batch_verify_factor_causality
    from utils.slots.causal_scope import _ACTIVE_CAUSAL_PROBE_IDS as active_probe_ids

    refs_by_mode, gate_kw = _nere3769_p1_solo_refs
    make_factors, solo_res, solo_nan_sigs = refs_by_mode[mode]

    orig_cmp = cg._compare_value_arrays
    bat_factors = make_factors()
    id_to_name = {id(f): f.factor_name for f in bat_factors}
    bat_nan: dict[str, list[Any]] = defaultdict(list)

    def _spy_cmp(expected, actual, **opts):
        for fid in active_probe_ids.get() & id_to_name.keys():
            bat_nan[id_to_name[fid]].append(tuple((a.shape, np.isnan(a).tobytes()) for a in (expected, actual)))
        return orig_cmp(expected, actual, **opts)

    monkeypatch.setattr(cg, "_compare_value_arrays", _spy_cmp)
    bat = batch_verify_factor_causality(bat_factors, batch_size=4, **gate_kw)

    assert bat.batches == 1
    assert bat.stats["probe_hits"] > 0
    assert bat.stats["probe_misses"] > 0
    assert bat.stats["probe_bytes"] == 0
    assert set(bat_nan) == set(solo_nan_sigs)
    assert {k: sorted(v) for k, v in bat_nan.items()} == solo_nan_sigs
    for ref_r, cand_r in zip(solo_res, bat.results, strict=True):
        assert cand_r.ok and cand_r.causal_passed and cand_r.price_scale_invariant is True
        assert cand_r.checks_performed == ref_r.checks_performed
        assert cand_r.truncation_cutoffs == ref_r.truncation_cutoffs
        assert cand_r.pit_sample_cutoffs == ref_r.pit_sample_cutoffs
        assert cand_r.effective_truncation_comparisons == ref_r.effective_truncation_comparisons
        assert cand_r.effective_pit_comparisons == ref_r.effective_pit_comparisons
        assert cand_r.probe_comparisons == ref_r.probe_comparisons
        assert cand_r.semantic_summary() == ref_r.semantic_summary()


@pytest.fixture(scope="module")
def _nere3769_p2_solo_refs(_nere3726_f2_4_slot_1d):
    """Module-scoped solo references for NERE-3769 P2 rng-drift isolation (< 2s call)."""
    from backtest_and_analysis.evaluation.causal_gate import verify_factor_causality

    slot, days = _nere3726_f2_4_slot_1d
    pools = {
        days[0]: ["000001.XSHE", "000002.XSHE", "600000.XSHG"],
        days[4]: ["000001.XSHE", "600000.XSHG"],
        days[7]: ["000001.XSHE", "000002.XSHE", "600000.XSHG"],
    }

    class _VarWarmupFactor(FactorBase):
        DATA_FREQUENCY = OUTPUT_FREQUENCY = "1d"
        CAUSAL_VECTORIZED = True

        def __init__(self, *args, win: int = 2, **kwargs):
            self.win = win
            super().__init__(*args, **kwargs)

        def _get_cache_inputs(self) -> dict[str, object]:
            return {"win": self.win}

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            ma = self.session_rolling(data, "close", self.win, min_periods=self.win, within_session=False)
            return data[["timestamp_utc", "instrument_id"]].assign(factor_value=data["close"] / ma - 1.0)

    common = dict(slot=slot, analysis_mode="cross_sectional", use_dynamic_pool=True, dynamic_pool_mode="factor", stock_pools_by_period=pools)
    gate_kw = dict(seed=42, n_truncations=3, n_pit_samples=1, use_cache=False)
    make_pair = lambda: [
        _VarWarmupFactor(None, "low_w2", days[0], days[-1], win=2, **common),
        _VarWarmupFactor(None, "high_w6", days[0], days[-1], win=6, **common),
    ]
    solo = [verify_factor_causality(f, **gate_kw) for f in make_pair()]
    return make_pair, solo, gate_kw


def test_nere3769_p2_rng_drift_global_scale_digest_isolation(
    _nere3769_p2_solo_refs,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NERE-3769 P2: high-warmup _supplement_active_cutoffs rng drift produces distinct global_scale keys with zero cross-hit."""
    from backtest_and_analysis.evaluation.batch_causal_gate import BatchSharedCausalGateContext
    from backtest_and_analysis.evaluation.causal_gate import batch_verify_factor_causality

    make_pair, solo, gate_kw = _nere3769_p2_solo_refs
    assert solo[0].truncation_cutoffs != solo[1].truncation_cutoffs

    gfs_keys: list[Any] = []
    orig_get_pair = BatchSharedCausalGateContext.get_or_build_probe_pair

    def _spy_pair(self_ctx, probe_key, builder):
        if isinstance(probe_key, tuple) and len(probe_key) >= 4 and probe_key[1] == "1d_gfs_prep":
            gfs_keys.append((probe_key[3], probe_key in self_ctx._probe_cache))
        return orig_get_pair(self_ctx, probe_key, builder)

    monkeypatch.setattr(BatchSharedCausalGateContext, "get_or_build_probe_pair", _spy_pair)
    bat = batch_verify_factor_causality(make_pair(), batch_size=2, **gate_kw)

    assert len(gfs_keys) == 2
    assert gfs_keys[0][0] != gfs_keys[1][0]
    assert gfs_keys[0][1] is False and gfs_keys[1][1] is False
    for ref_r, cand_r in zip(solo, bat.results, strict=True):
        assert cand_r.ok and cand_r.causal_passed
        assert cand_r.truncation_cutoffs == ref_r.truncation_cutoffs
        assert cand_r.pit_sample_cutoffs == ref_r.pit_sample_cutoffs
        assert cand_r.effective_truncation_comparisons == ref_r.effective_truncation_comparisons
        assert cand_r.effective_pit_comparisons == ref_r.effective_pit_comparisons
        assert cand_r.probe_comparisons == ref_r.probe_comparisons
        assert cand_r.semantic_summary() == ref_r.semantic_summary()


def test_nere3769_p3_probe_readonly_and_view_isolation(_nere3726_f2_4_slot_1d) -> None:
    """NERE-3769 P3: numeric RO writes fail; mutable objects, attrs, and .shape mutations never leak across factors."""
    from backtest_and_analysis.evaluation.batch_causal_gate import BatchSharedCausalGateContext
    from backtest_and_analysis.evaluation.causal_gate import batch_verify_factor_causality, verify_factor_causality

    ts_idx = pd.date_range("2026-01-05 07:00", periods=4, freq="D", tz="UTC")
    base_df = pd.DataFrame({
        "timestamp_utc": ts_idx,
        "instrument_id": ["000001.XSHE"] * 4,
        "close": np.array([10.0, 11.0, 12.0, 13.0], dtype=float),
        "meta": [["a"], ["b"], ["c"], ["d"]],
    })
    base_df.attrs = {"pit_as_of": ts_idx[-1], "nested": {"tags": ["orig"]}}
    with BatchSharedCausalGateContext() as ctx:
        f1 = ctx.get_or_build_probe_frame(("p3", "direct"), lambda: base_df.copy())
        assert f1 is not None
        with pytest.raises(ValueError, match="read-only"):
            f1["close"]._values[0] = 999.0
        f1["close"]._values.shape = (len(f1), 1)
        f1["timestamp_utc"].array._ndarray.shape = (len(f1), 1)
        f1["meta"].iloc[0].append("evil")
        f1.attrs["pit_as_of"] = "tampered"
        f1.attrs["nested"]["tags"].append("evil")

        f2 = ctx.get_or_build_probe_frame(("p3", "direct"), lambda: pytest.fail("must hit"))
        assert f2 is not None and ctx.probe_hits == 1
        assert f2["close"]._values.shape == (4,)
        assert f2["timestamp_utc"].array._ndarray.shape == (4,)
        assert f2["meta"].iloc[0] == ["a"]
        assert f2.attrs == {"pit_as_of": ts_idx[-1], "nested": {"tags": ["orig"]}}
        np.testing.assert_array_equal(f2["close"].to_numpy(), [10.0, 11.0, 12.0, 13.0])

    slot, days = _nere3726_f2_4_slot_1d
    ro_blocked: list[bool] = []
    peer_saw_tamper: list[bool] = []

    class _TamperFactor(FactorBase):
        DATA_FREQUENCY = OUTPUT_FREQUENCY = "1d"
        CAUSAL_VECTORIZED = True

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            ma = self.session_rolling(data, "close", 2, min_periods=2, within_session=False)
            out = data[["timestamp_utc", "instrument_id"]].assign(factor_value=data["close"] / ma - 1.0)
            if not data["close"]._values.flags.writeable:
                try:
                    data["close"]._values[0] = -1.0
                    ro_blocked.append(False)
                except ValueError:
                    ro_blocked.append(True)
                data["close"]._values.shape = (len(data), 1)
                data["timestamp_utc"].array._ndarray.shape = (len(data), 1)
                data.attrs["evil_probe_marker"] = True
            return out

    class _PeerFactor(FactorBase):
        DATA_FREQUENCY = OUTPUT_FREQUENCY = "1d"
        CAUSAL_VECTORIZED = True

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            if data.attrs.get("evil_probe_marker") or data["close"]._values.shape != (len(data),) or data["timestamp_utc"].array._ndarray.shape != (len(data),):
                peer_saw_tamper.append(True)
            ma = self.session_rolling(data, "close", 2, min_periods=2, within_session=False)
            return data[["timestamp_utc", "instrument_id"]].assign(factor_value=data["close"] / ma - 1.0)

    common = dict(slot=slot, analysis_mode="cross_sectional", stock_pool=["000001.XSHE", "000002.XSHE", "600000.XSHG"])
    gate_kw = dict(seed=42, n_truncations=1, n_pit_samples=1, use_cache=False)
    solo_peer = verify_factor_causality(_PeerFactor(None, "peer", days[0], days[-1], **common), **gate_kw)
    bat = batch_verify_factor_causality(
        [_TamperFactor(None, "evil", days[0], days[-1], **common), _PeerFactor(None, "peer", days[0], days[-1], **common)],
        batch_size=2, **gate_kw,
    )
    assert bat.stats["probe_hits"] > 0
    assert len(ro_blocked) >= 4 and all(ro_blocked)
    assert not peer_saw_tamper
    assert bat.results[0].ok and bat.results[1].ok
    assert bat.results[1].semantic_summary() == solo_peer.semantic_summary()


@pytest.mark.parametrize("case", ["chunk_release", "tiny_budget_bypass"])
def test_nere3769_p4_dual_budget_bypass_lru_eviction_and_5m_chunk_release(
    _nere3769_slot_5m,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
) -> None:
    """NERE-3769 P4: fail-closed oversize bypass preserves healthy entries, LRU enforces dual caps, 5min chunks clear probe_bytes."""
    from backtest_and_analysis.evaluation.batch_causal_gate import BatchSharedCausalGateContext
    from backtest_and_analysis.evaluation.causal_gate import batch_verify_factor_causality

    if case == "chunk_release":
        with pytest.raises(ValueError, match="max_probe_entries"):
            BatchSharedCausalGateContext(max_probe_entries=True)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="max_probe_entries"):
            BatchSharedCausalGateContext(max_probe_entries=0)
        with pytest.raises(ValueError, match="max_probe_cache_bytes"):
            BatchSharedCausalGateContext(max_probe_cache_bytes=True)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="max_probe_cache_bytes"):
            BatchSharedCausalGateContext(max_probe_cache_bytes=0)

        small_df = pd.DataFrame({"x": np.arange(16, dtype=np.float64)})
        big_df = pd.DataFrame({"x": np.arange(1024, dtype=np.float64)})
        dup_df = pd.DataFrame([[1.0, 2.0]], columns=["dup", "dup"])
        # (1) Fail-closed oversize / duplicate-column / huge-key bypass must NOT evict existing healthy entries.
        with BatchSharedCausalGateContext(max_probe_entries=4, max_probe_cache_bytes=2048) as ctx:
            assert ctx.get_or_build_probe_frame("healthy", lambda: small_df.copy()) is not None
            assert ctx.probe_entries == 1 and 0 < ctx.probe_bytes <= 2048
            assert ctx.get_or_build_probe_frame("oversize", lambda: big_df.copy()) is not None
            assert ctx.get_or_build_probe_frame("dup_cols", lambda: dup_df.copy()) is not None
            assert ctx.get_or_build_probe_frame(("huge_key", tuple(range(500))), lambda: small_df.copy()) is not None
            assert ctx.probe_bypasses == 3 and ctx.probe_evictions == 0 and ctx.probe_entries == 1
            assert ctx.get_or_build_probe_frame("healthy", lambda: pytest.fail("healthy entry was evicted")) is not None
            assert ctx.probe_hits == 1
        assert ctx.probe_entries == 0 and ctx.probe_bytes == 0

        # (2) Entry & byte LRU eviction strictly respects both caps and recency order.
        with BatchSharedCausalGateContext(max_probe_entries=2, max_probe_cache_bytes=2048) as ctx_lru:
            for k in ("k1", "k2"):
                ctx_lru.get_or_build_probe_frame(k, lambda: small_df.copy())
            ctx_lru.get_or_build_probe_frame("k1", lambda: pytest.fail("k1 must hit"))
            ctx_lru.get_or_build_probe_frame("k3", lambda: small_df.copy())
            assert ctx_lru.probe_entries <= 2 and ctx_lru.probe_bytes <= 2048 and ctx_lru.probe_evictions >= 1
            assert "k1" in ctx_lru._probe_cache and "k3" in ctx_lru._probe_cache and "k2" not in ctx_lru._probe_cache

        with BatchSharedCausalGateContext(max_probe_entries=10, max_probe_cache_bytes=1200) as ctx_b:
            for i in range(4):
                ctx_b.get_or_build_probe_frame(f"b{i}", lambda: small_df.copy())
                assert ctx_b.probe_bytes <= ctx_b.max_probe_cache_bytes and ctx_b.probe_entries <= ctx_b.max_probe_entries
            assert ctx_b.probe_evictions >= 1

    # (3) 5min multi-chunk lockstep: chunk_release checks probe_bytes==0 per chunk; tiny_budget_bypass checks fail-closed bypass.
    slot5, days5 = _nere3769_slot_5m
    pools5 = {days5[0]: ["000001.XSHE", "000002.XSHE"], days5[2]: ["000001.XSHE"], days5[4]: ["000001.XSHE", "000002.XSHE"]}
    c5 = dict(
        slot=slot5, data_frequency="5min", output_frequency="1d", analysis_mode="cross_sectional",
        chunk_sessions=2, use_dynamic_pool=True, dynamic_pool_mode="factor", stock_pools_by_period=pools5,
    )
    if case == "chunk_release":
        clear_trace: list[tuple[int, int]] = []
        orig_clear = BatchSharedCausalGateContext.clear

        def _spy_clear(self_ctx):
            before = self_ctx.probe_bytes
            orig_clear(self_ctx)
            clear_trace.append((before, self_ctx.probe_bytes))

        monkeypatch.setattr(BatchSharedCausalGateContext, "clear", _spy_clear)
        factors5 = [_Nere3769TwoStage5mWithCalcFactor(None, f"p4_m{w}", days5[0], days5[-1], window_days=w, **c5) for w in (2, 3)]
        bat = batch_verify_factor_causality(factors5, batch_size=2, seed=42, n_truncations=1, n_pit_samples=2, use_cache=False)
        assert bat.stats["probe_hits"] > 0
        assert bat.stats["probe_bytes"] == 0
        assert len(clear_trace) >= 3
        assert any(before > 0 for before, _ in clear_trace)
        assert all(after == 0 for _, after in clear_trace)
    else:
        factors5_b = [_Nere3769TwoStage5mWithCalcFactor(None, f"p4_tb{w}", days5[0], days5[-1], window_days=w, **c5) for w in (2, 3)]
        bat_tiny = batch_verify_factor_causality(
            factors5_b, batch_size=2, max_probe_cache_bytes=64, seed=42, n_truncations=1, n_pit_samples=1, use_cache=False,
        )
        assert bat_tiny.stats["probe_bypasses"] > 0 and bat_tiny.stats["probe_bytes"] == 0
        assert all(r.ok and r.causal_passed for r in bat_tiny.results)


@pytest.fixture(scope="module")
def _nere3769_p5_solo_refs(_nere3726_f2_4_slot_1d):
    """Module-scoped solo references for NERE-3769 P5 I1/I4/I7 zero-degradation checks (< 2s call)."""
    from backtest_and_analysis.evaluation.causal_gate import verify_factor_causality
    from utils.contracts.factor_contract import FactorContract

    slot, days = _nere3726_f2_4_slot_1d
    pools = {
        days[0]: ["000001.XSHE", "000002.XSHE", "600000.XSHG"],
        days[3]: ["000001.XSHE", "600000.XSHG"],
        days[6]: ["000001.XSHE", "000002.XSHE", "600000.XSHG"],
    }

    class _CleanDimless(FactorBase):
        DATA_FREQUENCY = OUTPUT_FREQUENCY = "1d"
        CAUSAL_VECTORIZED = True

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            ma = self.session_rolling(data, "close", 2, min_periods=2, within_session=False)
            return data[["timestamp_utc", "instrument_id"]].assign(factor_value=data["close"] / ma - 1.0)

    class _LookaheadShift(FactorBase):
        DATA_FREQUENCY = OUTPUT_FREQUENCY = "1d"
        CAUSAL_VECTORIZED = True

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            p = data.pivot(index="timestamp_utc", columns="instrument_id", values="close").sort_index()
            return p.shift(-1) / p - 1.0

    class _OopReentryLeak(FactorBase):
        DATA_FREQUENCY = OUTPUT_FREQUENCY = "1d"
        CAUSAL_VECTORIZED = True

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            cs_mean = data.groupby("session_id")["close"].transform("mean")
            return data[["timestamp_utc", "instrument_id"]].assign(factor_value=data["close"] / cs_mean - 1.0)

    class _ScaleSensitiveDeclared(FactorBase):
        DATA_FREQUENCY = OUTPUT_FREQUENCY = "1d"
        CAUSAL_VECTORIZED = True
        FACTOR_CONTRACT = FactorContract(price_scale_invariant=True, required_fields=("close",))

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            return data[["timestamp_utc", "instrument_id"]].assign(factor_value=data["close"])

    common = dict(slot=slot, analysis_mode="cross_sectional", use_dynamic_pool=True, dynamic_pool_mode="factor", stock_pools_by_period=pools)
    gate_kw = dict(seed=42, n_truncations=1, n_pit_samples=1, use_cache=False)
    make_all = lambda: [
        _CleanDimless(None, "p5_clean_a", days[0], days[-1], **common),
        _CleanDimless(None, "p5_clean_b", days[0], days[-1], **common),
        _LookaheadShift(None, "p5_cheat_i1", days[0], days[-1], **common),
        _OopReentryLeak(None, "p5_cheat_i4", days[0], days[-1], **common),
        _ScaleSensitiveDeclared(None, "p5_cheat_i7", days[0], days[-1], **common),
    ]
    solo_res = [verify_factor_causality(f, **gate_kw) for f in make_all()]
    return make_all, solo_res, gate_kw


def test_nere3769_p5_i1_i4_i7_zero_degradation_adversarial(_nere3769_p5_solo_refs) -> None:
    """NERE-3769 P5 (I1/I4/I7): lookahead, out-of-pool reentry leak, and I7-violating cheaters all rejected with shared probes."""
    from backtest_and_analysis.evaluation.causal_gate import batch_verify_factor_causality

    make_all, solo_res, gate_kw = _nere3769_p5_solo_refs
    bat = batch_verify_factor_causality(make_all(), batch_size=5, **gate_kw)

    assert bat.stats["probe_hits"] > 0 and bat.stats["probe_bytes"] == 0
    assert bat.results[0].ok and bat.results[0].causal_passed and bat.results[0].price_scale_invariant is True
    assert bat.results[1].ok and bat.results[1].causal_passed and bat.results[1].price_scale_invariant is True
    assert bat.results[2].ok is False and bat.results[2].causal_passed is False
    assert bat.results[3].ok is False and bat.results[3].failure_reason == "out_of_pool_section_contamination"
    assert bat.results[4].ok is False and bat.results[4].failure_reason == "lookahead_price_scale_invariant_contract_mismatch"
    for ref_r, cand_r in zip(solo_res, bat.results, strict=True):
        assert cand_r.semantic_summary() == ref_r.semantic_summary()
        assert cand_r.probe_comparisons == ref_r.probe_comparisons


@pytest.mark.parametrize("max_probe_cache_bytes", [128 * 1024 * 1024, 64])
def test_nere3769_r1_p0_5m_parity_input_isolated_from_future_shock(_nere3769_slot_5m, max_probe_cache_bytes: int):
    """P0-1: calculate_factor column replacement must not corrupt 5min future-bar shock on cache hit or budget bypass."""
    from backtest_and_analysis.evaluation.causal_gate import batch_verify_factor_causality, verify_factor_causality

    class ScratchColumn(_Nere3769TwoStage5mWithCalcFactor):
        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            result = super().calculate_factor(data)
            data["close"] = np.nan
            return result

    slot, days = _nere3769_slot_5m

    def make(name: str):
        return ScratchColumn(
            None, name, days[0], days[-1], slot=slot, window_days=2,
            data_frequency="5min", output_frequency="1d", chunk_sessions=2,
            analysis_mode="cross_sectional", stock_pool=["000001.XSHE", "000002.XSHE"],
        )

    opts = dict(seed=42, n_truncations=1, n_pit_samples=2, use_cache=False)
    solo = verify_factor_causality(make("solo"), **opts)
    batch = batch_verify_factor_causality([make("a"), make("b")], max_probe_cache_bytes=max_probe_cache_bytes, **opts)
    assert solo.ok
    if max_probe_cache_bytes > 64:
        assert batch.stats["probe_hits"] > 0
    else:
        assert batch.stats["probe_bypasses"] > 0
    assert all(r.ok and r.probe_comparisons == solo.probe_comparisons for r in batch.results)


@pytest.mark.parametrize("target", ["index", "nullable", "unisolatable_bypass"])
def test_nere3769_r1_p1_probe_checkout_isolates_index_and_extension_shape(target: str):
    """P1-1: Index and supported ExtensionArray shapes stay isolated across checkouts; unsupported types bypass fail-closed."""
    from backtest_and_analysis.evaluation.batch_causal_gate import BatchSharedCausalGateContext

    if target == "unisolatable_bypass":
        frame = pd.DataFrame({"s": pd.arrays.SparseArray([0.0, 1.0, 0.0])})
        with BatchSharedCausalGateContext() as ctx:
            ctx.get_or_build_probe_frame("healthy", lambda: pd.DataFrame({"x": [1, 2, 3]}))
            out = ctx.get_or_build_probe_frame("sparse", lambda: frame)
            pd.testing.assert_frame_equal(out, frame)
            assert (ctx.probe_entries, ctx.probe_bypasses, ctx.probe_evictions) == (1, 1, 0)
            ctx.get_or_build_probe_frame("healthy", lambda: pytest.fail("healthy entry evicted"))
        return

    frame = pd.DataFrame({"x": pd.array([1, pd.NA, 2], dtype="Int64")}, index=[3, 5, 7])
    with BatchSharedCausalGateContext() as ctx:
        first = ctx.get_or_build_probe_frame("k", lambda: frame)
        if target == "index":
            first.index._values.shape = (3, 1)
        else:
            first["x"].array._data.shape = (3, 1)
        peer = ctx.get_or_build_probe_frame("k", lambda: pytest.fail("expected cache hit"))
        pd.testing.assert_frame_equal(peer, frame)
        assert peer.index._values.shape == (3,)
        assert peer["x"].array._data.shape == (3,)


@pytest.mark.parametrize("case", ["categorical_payload", "baseline_eviction"])
def test_nere3769_r1_p1_probe_budget_accounts_backing_and_upstream_eviction(case: str):
    """P1-2: Probe byte budget counts Categorical dictionary payloads and reconciles after upstream eviction."""
    from backtest_and_analysis.evaluation.batch_causal_gate import BatchSharedCausalGateContext

    if case == "categorical_payload":
        with BatchSharedCausalGateContext(max_probe_cache_bytes=4096) as ctx:
            ctx.get_or_build_probe_frame("healthy", lambda: pd.DataFrame({"x": [0]}))
            ctx.get_or_build_probe_frame("large", lambda: pd.DataFrame({
                "x": pd.Categorical(["x" * 4096, "y" * 4096]),
            }))
            assert (ctx.probe_entries, ctx.probe_bypasses, ctx.probe_evictions) == (1, 1, 0)
            ctx.get_or_build_probe_frame("healthy", lambda: pytest.fail("healthy entry evicted"))
    else:
        def make(value: int) -> pd.DataFrame:
            return pd.DataFrame({"x": np.full(1024, value, dtype="float64")})

        with BatchSharedCausalGateContext(max_entries=1, max_probe_cache_bytes=1024) as ctx:
            for value in range(3):
                ctx.get_or_build_baseline(str(value), lambda v=value: (None, make(v)))
                ctx.get_or_build_probe_frame(value, lambda v=value: make(v))
            assert ctx.probe_entries == 1
            assert ctx.probe_bytes <= 1024


def test_nere3769_r1_p1_5m_chunk_releases_parity_checkouts(_nere3769_slot_5m, monkeypatch):
    """P1-3: 5min lockstep chunk clear releases all local parity checkouts before yielding next chunk."""
    import weakref
    from backtest_and_analysis.evaluation.batch_causal_gate import (
        BatchSharedCausalGateContext as Context, batch_verify_factor_causality,
    )

    refs: list[Any] = []
    live_after_clear: list[int] = []
    get_pair, clear = Context.get_or_build_probe_pair, Context.clear

    def track_pair(self, key, builder):
        pair = get_pair(self, key, builder)
        if key[1] == "5m_par_in":
            refs.append(weakref.ref(pair[1]))
        return pair

    def track_clear(self):
        clear(self)
        live_after_clear.append(sum(ref() is not None for ref in refs))

    monkeypatch.setattr(Context, "get_or_build_probe_pair", track_pair)
    monkeypatch.setattr(Context, "clear", track_clear)
    slot, days = _nere3769_slot_5m
    kw = dict(
        slot=slot, data_frequency="5min", output_frequency="1d", chunk_sessions=2,
        analysis_mode="cross_sectional", stock_pool=["000001.XSHE", "000002.XSHE"],
    )
    factors = [_Nere3769TwoStage5mWithCalcFactor(None, str(i), days[0], days[-1], **kw) for i in (1, 2)]
    batch_verify_factor_causality(factors, seed=42, n_truncations=1, n_pit_samples=2, use_cache=False)
    assert len(refs) >= 2 and not any(live_after_clear)


def test_nere3769_r1_p1_i4_reentry_lookahead_from_last_out_of_pool_bar(_nere3726_f2_4_slot_1d):
    """P1-4: I4 reentry lookahead from out-of-pool last bar into reentry day is rejected via dynamic_pool_union_truncation."""
    from backtest_and_analysis.evaluation.causal_gate import batch_verify_factor_causality, verify_factor_causality

    slot, days = _nere3726_f2_4_slot_1d
    a, b, c = "000001.XSHE", "000002.XSHE", "600000.XSHG"

    class Ret(FactorBase):
        DATA_FREQUENCY = OUTPUT_FREQUENCY = "1d"
        CAUSAL_VECTORIZED = True

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            return data[["timestamp_utc", "instrument_id"]].assign(factor_value=data.close / data.open)

    class ExitLead(Ret):
        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            last_out = data.instrument_id.eq(b) & data.session_id.eq(days[5])
            lead = data.groupby("instrument_id").close.shift(-1) / data.close
            out = super().calculate_factor(data)
            return out.assign(factor_value=out.factor_value.where(~last_out, lead))

    kw = dict(
        slot=slot, analysis_mode="cross_sectional", use_dynamic_pool=True, dynamic_pool_mode="factor",
        stock_pools_by_period={days[0]: [a, b, c], days[3]: [a, c], days[6]: [a, b, c]},
    )
    opts = dict(seed=42, n_truncations=3, n_pit_samples=1, use_cache=False)
    make = lambda cls, name: cls(None, name, days[0], days[-1], **kw)
    solo = verify_factor_causality(make(ExitLead, "solo"), **opts)
    bat = batch_verify_factor_causality([make(Ret, "a"), make(Ret, "b"), make(ExitLead, "bad")], **opts)
    assert bat.stats["probe_hits"] > 0 and all(r.ok for r in bat.results[:2])
    assert bat.results[2].failure_reason == solo.failure_reason == "lookahead_truncation_mismatch"
    assert "dynamic_pool_union_truncation" in bat.results[2].probe_comparisons
    assert any(s.get("check_type") == "dynamic_pool_union_truncation" for s in bat.results[2].mismatched_samples)
    assert bat.results[2].probe_comparisons == solo.probe_comparisons


@pytest.mark.parametrize("case", ["evicted_sliced_baseline", "unshared_bytes_slice_bypass"])
def test_nere3769_r2_p1_2_probe_budget_counts_root_backing_storage(case: str):
    """P1-2 (R3): Root backing storage is charged on insert bypass and after upstream eviction of sliced views."""
    from backtest_and_analysis.evaluation.batch_causal_gate import BatchSharedCausalGateContext

    if case == "evicted_sliced_baseline":
        def make(value: int) -> pd.DataFrame:
            return pd.DataFrame({"x": np.full(1024, value, dtype="float64")})

        with BatchSharedCausalGateContext(max_entries=1, max_probe_cache_bytes=1024) as ctx:
            ctx.get_or_build_baseline("old", lambda: (None, make(0)))
            ctx.get_or_build_probe_frame(
                "old_probe", lambda: ctx.checkout_baseline("old")[1].iloc[:2],
            )
            ctx.get_or_build_baseline("new", lambda: (None, make(1)))
            cached = ctx.get_or_build_probe_frame("old_probe", lambda: None)
            if cached is not None:
                backing = cached["x"]._values
                while isinstance(backing.base, np.ndarray):
                    backing = backing.base
                assert backing.nbytes <= ctx.probe_bytes
            assert ctx.probe_bytes <= 1024
    else:
        raw_bytes = bytes(8192)
        sliced_ro = np.frombuffer(raw_bytes, dtype=np.float64)[:2]
        with BatchSharedCausalGateContext(max_probe_cache_bytes=1024) as ctx:
            ctx.get_or_build_probe_frame("healthy", lambda: pd.DataFrame({"x": [1.0, 2.0]}))
            out = ctx.get_or_build_probe_frame("big_slice", lambda: pd.DataFrame({"x": sliced_ro}, copy=False))
            assert len(out) == 2
            assert (ctx.probe_entries, ctx.probe_bypasses, ctx.probe_evictions) == (1, 1, 0)
            ctx.get_or_build_probe_frame("healthy", lambda: pytest.fail("healthy entry evicted"))


@pytest.mark.parametrize("kind", ["datetime", "timedelta"])
def test_nere3769_r2_p1_readonly_probe_checkout_preserves_index_freq(kind: str):
    """P1-R2-1 (R3): Isolated DatetimeIndex / TimedeltaIndex checkouts preserve .freq and .shift(1)."""
    from backtest_and_analysis.evaluation.batch_causal_gate import BatchSharedCausalGateContext

    index = (
        pd.date_range("2026-01-05", periods=3, freq="D")
        if kind == "datetime"
        else pd.timedelta_range("1D", periods=3, freq="D")
    )
    frame = pd.DataFrame({"x": [1, 2, 3]}, index=index)
    with BatchSharedCausalGateContext() as ctx:
        first = ctx.get_or_build_probe_frame("freq_k", lambda: frame)
        hit = ctx.get_or_build_probe_frame("freq_k", lambda: pytest.fail("expected cache hit"))
        for view in (first, hit):
            assert view.index.freq == index.freq
            pd.testing.assert_index_equal(view.index.shift(1), index.shift(1))


def test_probe_range_index_isolation():
    from backtest_and_analysis.evaluation.batch_causal_gate import BatchSharedCausalGateContext

    src = pd.DataFrame({"x": range(4)})
    with BatchSharedCausalGateContext() as ctx:
        first = ctx.get_or_build_probe_frame("k", lambda: src)
        first.index.values.shape = (4, 1)
        peer = ctx.get_or_build_probe_frame("k", lambda: None)
        assert peer.index.values.shape == (4,)
        assert src.index.values.shape == (4,)


@pytest.mark.parametrize("case", ["memoryview", "range", "eviction", "unknown"])
def test_probe_backing_budget(case):
    from array import array
    from backtest_and_analysis.evaluation.batch_causal_gate import BatchSharedCausalGateContext

    a = np.frombuffer(bytes(8192), dtype=float)
    x = np.frombuffer(memoryview(a)[:2], dtype=float)
    with BatchSharedCausalGateContext(max_entries=1, max_probe_cache_bytes=1024) as ctx:
        if case == "range":
            src = pd.DataFrame({"x": np.zeros(512, "i1")})
            one = ctx.get_or_build_probe_frame("r", lambda: src)
            two = ctx.get_or_build_probe_frame("r", lambda: None)
            assert two is not None and "_data" not in src.index._cache
            assert not np.shares_memory(one.index.values, two.index.values)
            return
        if case == "eviction":
            ctx.get_or_build_baseline("old", lambda: (None, pd.DataFrame({"x": x}, copy=False)))
            ctx.get_or_build_probe_frame("k", lambda: ctx.checkout_baseline("old")[1])
            assert ctx.probe_entries == 1
            ctx.get_or_build_baseline("new", lambda: (None, pd.DataFrame({"x": [1.]})))
            assert ctx.probe_evictions == 1
        elif case == "unknown":
            buf = np.frombuffer(memoryview(array("d", range(1024)))[:2], dtype=float)
            ctx.get_or_build_probe_frame("k", lambda: pd.DataFrame({"x": [1., 2.]}, index=buf))
        else:
            ctx.get_or_build_probe_frame("k", lambda: pd.DataFrame({"x": x}, copy=False))
        assert ctx.get_or_build_probe_frame("k", lambda: None) is None
        assert ctx.probe_entries == ctx.probe_bytes == 0


def test_probe_budget_counts_ndarray_behind_memoryview():
    import gc
    import weakref
    from backtest_and_analysis.evaluation.batch_causal_gate import BatchSharedCausalGateContext

    owner = np.arange(131_072, dtype=np.int64)
    ref = weakref.ref(owner)
    small = np.frombuffer(memoryview(owner)[100:104], dtype=np.int64)
    frame = pd.DataFrame({"close": [1., 2., 3., 4.]}, index=pd.Index(small, copy=False))
    with BatchSharedCausalGateContext(max_probe_cache_bytes=2048) as ctx:
        ctx.get_or_build_probe_frame("window", lambda: frame)
        assert (ctx.probe_entries, ctx.probe_bytes, ctx.probe_bypasses) == (0, 0, 1)
        del frame, small, owner
        gc.collect()
        assert ref() is None


def test_pool_members_isolation(_nere3769_p5_solo_refs, _nere3726_f2_4_slot_1d):
    from backtest_and_analysis.evaluation.batch_causal_gate import BatchSharedCausalGateContext

    make, refs, opts = _nere3769_p5_solo_refs
    _, days = _nere3726_f2_4_slot_1d
    assert refs[0].ok
    with BatchSharedCausalGateContext() as ctx:
        for sessions in (days[:1], days, days):
            members = ctx.get_pool_members_for_sessions(make()[0], sessions)
            assert members[days[0]]
            with pytest.raises(TypeError):
                members[days[0]] = frozenset()
        got = verify_factor_causality(make()[0], **opts)
        assert got.semantic_summary() == refs[0].semantic_summary()



def test_probe_shared_root_charged_once():
    from backtest_and_analysis.evaluation.batch_causal_gate import BatchSharedCausalGateContext

    owner = np.frombuffer(bytes(8192), dtype=float)
    for start in np.random.default_rng(42).integers(1, 1000, size=20):
        left = np.frombuffer(memoryview(owner)[start:start + 2], dtype=float)
        right = np.frombuffer(memoryview(owner)[start + 2:start + 4], dtype=float)
        with BatchSharedCausalGateContext(max_probe_cache_bytes=9216) as ctx:
            ctx.get_or_build_probe_frame("pair", lambda: pd.DataFrame({"x": left, "y": right}, copy=False))
            assert 8192 <= ctx.probe_bytes <= 9216
            assert ctx.probe_entries == 1


def test_default_batch_gate_propagates_readonly_write(_nere3726_f2_4_slot_1d):
    from backtest_and_analysis.evaluation.batch_causal_gate import batch_verify_factor_causality

    class Writer(FactorBase):
        DATA_FREQUENCY = OUTPUT_FREQUENCY = "1d"
        CAUSAL_VECTORIZED = True

        def calculate_factor(self, data):
            data["close"].to_numpy()[0] = 0.

    slot, days = _nere3726_f2_4_slot_1d
    factors = [Writer(None, name, days[0], days[-1], slot=slot, analysis_mode="cross_sectional",
                      stock_pool=["000001.XSHE", "000002.XSHE"]) for name in ("a", "b")]
    with pytest.raises(ValueError, match="read-only"):
        batch_verify_factor_causality(factors, use_cache=False)


def test_cached_baseline_range_level_isolation():
    import pandas as pd
    from backtest_and_analysis.evaluation.batch_causal_gate import BatchSharedCausalGateContext

    index = pd.MultiIndex(
        levels=[pd.RangeIndex(4), pd.Index(["a"])],
        codes=[[0, 1], [0, 0]], verify_integrity=False,
    )
    src = pd.DataFrame({"x": [0.0, 1.0]}, index=index)
    original_values = src.index.levels[0].values
    with BatchSharedCausalGateContext() as ctx:
        first = ctx.get_or_build_baseline("base", lambda: (None, src))[1]
        peer = ctx.get_or_build_baseline("base", lambda: (None, src))[1]
        assert ctx.baseline_hits == 1
        try:
            first.index.levels[0].values[0] = 99
        except ValueError as exc:
            assert "read-only" in str(exc)
        assert peer.index.levels[0].values[0] == original_values[0] == 0


@pytest.mark.parametrize("sliced", [False, True])
def test_frozen_range_levels_stay_lazy_and_independent(sliced):
    from utils.slots.batch_bar_context import _SafeFrozenFrame

    index = pd.MultiIndex(
        levels=[pd.RangeIndex(4), pd.RangeIndex(9, 1, -2), pd.Index(["a"])],
        codes=[[0, 1, 2], [3, -1, 0], [0, 0, 0]], names=["row", "descending", "tag"],
        sortorder=1, verify_integrity=False,
    )
    src = pd.DataFrame({"x": [1, 2, 3]}, index=index)
    frozen = _SafeFrozenFrame.from_dataframe(src)
    first = frozen.slice_checkout(1, 3) if sliced else frozen.checkout()
    peer = frozen.checkout()
    for idx in (src.index, frozen.index, first.index, peer.index):
        assert all("_data" not in level._cache for level in idx.levels[:2])
    assert peer.index.sortorder == index.sortorder
    first.index.levels[1].values.shape = (4, 1)
    for idx in (src.index, frozen.index, peer.index):
        assert idx.levels[1].values.shape == (4,)
        pd.testing.assert_index_equal(idx, index, exact=True)
    pd.testing.assert_index_equal(frozen.slice_checkout(1, 3).index, index[1:3], exact=True)


@pytest.fixture(scope="module", params=["1d", "5min"])
def _window_batch(request, _nere3726_f2_4_slot_1d, _nere3769_slot_5m):
    from backtest_and_analysis.evaluation import causal_gate as cg

    frequency = request.param
    slot, days = _nere3769_slot_5m if frequency == "5min" else _nere3726_f2_4_slot_1d
    both = ["000001.XSHE", "000002.XSHE"]
    pools = {days[0]: both, days[-3]: both[:1], days[-2]: both}
    seen = set()

    def values(factor, data, col):
        seen.add((factor.factor_name, factor.start_date, cg.get_active_batch_causal_gate_context() is not None))
        wide = data.pivot(index="timestamp_utc", columns="instrument_id", values=col).sort_index()
        if factor.factor_name == "leak":
            out = wide.shift(-1)
        else:
            out = wide.rolling(5 if factor.factor_name == "long" else 1).mean()
        return out.stack(future_stack=True).rename("factor_value").reset_index()

    class Minute(_Nere3768TwoStage5mFactor):
        def _get_cache_inputs(self):
            return super()._get_cache_inputs()

        def calculate_daily_from_reduced(self, daily_panel):
            return values(self, daily_panel, "ret_intra")

    class Daily(FactorBase):
        CAUSAL_VECTORIZED = True
        DATA_FREQUENCY = OUTPUT_FREQUENCY = "1d"

        def _get_cache_inputs(self):
            return {}

        def calculate_factor(self, data):
            return values(self, data, "close")

    cls = Minute if frequency == "5min" else Daily
    kwargs = {"chunk_sessions": 6} if frequency == "5min" else {}
    factors = [cls(None, name, days[0], days[-1], slot=slot, data_frequency=frequency, **kwargs,
                   output_frequency="1d", analysis_mode="cross_sectional", use_dynamic_pool=True,
                   dynamic_pool_mode="factor", stock_pools_by_period=pools)
               for name in ("clean", "long", "leak")]
    # Scale only the session floor to fit the native mini DB. Share the batch across both checks.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(cg, "MIN_CAUSAL_GATE_TARGET_SESSIONS", 4)
        batch = cg.batch_verify_factor_causality(factors, causal_gate_window_years=0.01, use_cache=False,
                                                 n_truncations=1, n_pit_samples=1)
    return batch, factors, days, pools, seen


def test_window_batch_isolates_retries(_window_batch):
    batch, factors, days, pools, seen = _window_batch
    clean, long, leak = batch.results
    assert clean.ok and not clean.gate_window_expanded
    assert batch.stats["hits"] > 0 and batch.stats["baseline_hits"] > 0
    assert long.ok and long.gate_window_expanded and long.effective_gate_start_date == days[0]
    assert any(r["completed"] for r in long.effective_truncation_comparisons)
    assert not leak.ok and not leak.gate_window_expanded and "lookahead" in leak.failure_reason
    assert ("long", days[0], False) in seen and ("clean", days[-4], True) in seen
    assert all(f.start_date == days[0] and f.stock_pools_by_period == pools for f in factors)


def test_window_batch_reentry(_window_batch):
    batch, factors, days, pools, _ = _window_batch
    for day in days[-3:-1]:
        assert set(factors[0].get_stock_pool_for_date(day)) == set(pools[day])
    probe = batch.results[0].probe_comparisons["dynamic_pool_out_of_pool_isolation"]
    assert probe["passed"] and probe["valid_finite_count"] > 0


def test_window_batch_retries_single_observation(_window_batch, monkeypatch):
    from backtest_and_analysis.evaluation import causal_gate as cg

    _, factors, days, _, _ = _window_batch
    # One session cannot supply an interior cutoff on either native route.
    monkeypatch.setattr(cg, "MIN_CAUSAL_GATE_TARGET_SESSIONS", 1)
    batch = cg.batch_verify_factor_causality(
        factors[:2], causal_gate_window_years=0.004, use_cache=False, apply_to_factor=False,
        n_truncations=1, n_pit_samples=1,
    )
    for gate in batch.results:
        assert gate.ok and gate.gate_window_expanded and gate.effective_gate_start_date == days[0]
        assert gate.gate_window_expansion_reason == "insufficient_observed_cutoffs"
        assert any(r["completed"] for r in gate.effective_truncation_comparisons)


@pytest.mark.parametrize("storage", ["python", "pyarrow"])
@pytest.mark.parametrize("path", ["bar", "baseline", "probe"])
def test_string_cache_checkout(storage, path):
    from types import SimpleNamespace as NS
    from backtest_and_analysis.evaluation.batch_causal_gate import BatchSharedCausalGateContext

    dtype = pd.StringDtype(storage=storage)

    def panel():
        return pd.DataFrame({
            "instrument_id": pd.array(["A", None, "C"], dtype=dtype),
            "close": [1., 2., 3.],
        }, index=pd.Index(["a", "b", "c"], dtype=dtype, name="row"))

    source = panel()
    with BatchSharedCausalGateContext() as ctx:
        if path == "bar":
            factor = NS(slot=NS(slot_id="test", bar_feed=NS(), calendar=NS(calendar_hash="v1")),
                        session_view="RTH", source_revision="v1", _frequency_route=NS(frequency=NS(canonical="5min")),
                        start_date="2026-01-05", end_date="2026-01-06", all_stocks=["A"])
            ctx.read_or_load(factor, loader=lambda *a, **kw: (source, source, {}))

            def checkout():
                return ctx.checkout_bar(ctx.last_bar_cache_key)[0]
        elif path == "baseline":
            ctx.get_or_build_baseline("key", lambda: (source, source))

            def checkout():
                return ctx.checkout_baseline("key")[1]
        else:
            def checkout():
                return ctx.get_or_build_probe_frame("key", lambda: source)

        first = checkout()
        pd.testing.assert_frame_equal(first, panel())
        assert ctx.probe_bypasses == 0
        for array in (first["instrument_id"].array, first.index.array):
            if storage == "python":
                with pytest.raises(ValueError, match="read-only"):
                    array[0] = "X"
                array._ndarray.shape = (3, 1)
            else:
                # Arrow assignment swaps the array on this wrapper only.
                array[0] = "X"
        first["close"] = 0.
        pd.testing.assert_frame_equal(checkout(), panel())
        pd.testing.assert_frame_equal(source, panel())
        if path == "probe":
            assert (ctx.probe_hits, ctx.probe_misses, ctx.probe_bypasses) == (1, 1, 0)


@pytest.mark.parametrize("sliced", [False, True])
def test_extension_shell_and_levels(sliced):
    from utils.slots.batch_bar_context import _SafeFrozenFrame

    def panel():
        index = pd.MultiIndex(
            levels=[pd.RangeIndex(3), pd.Index([1, 2], dtype="Int64"),
                    pd.CategoricalIndex(["x", "y"]), pd.date_range("2026-01-01", periods=3)],
            codes=[[0, 1, 2], [0, 1, 0], [1, 0, 1], [0, 1, 2]], verify_integrity=False,
        )
        return pd.DataFrame({
            "i": pd.array([1, None, 3], dtype="Int64"),
            "f": pd.array([1., 2., None], dtype="Float64"),
            "b": pd.array([True, None, False], dtype="boolean"),
            "c": pd.Categorical(["a", "b", None], ordered=True),
        }, index=index)

    src = panel()
    frozen = _SafeFrozenFrame.from_dataframe(src)
    first = frozen.slice_checkout(1, 3) if sliced else frozen.checkout()
    levels = first.index.levels
    levels[0].values.shape = (3, 1)
    buffers = [levels[1].array._data, levels[1].array._mask, levels[2].categories.values,
               levels[3].array._ndarray, *first.index.codes, first.c.array._codes, first.c.cat.categories.values]
    for name in ("i", "f", "b"):
        buffers.extend([first[name].array._data, first[name].array._mask])
    for buf in buffers:
        assert not buf.flags.writeable
        buf.shape = (len(buf), 1)
    pd.testing.assert_frame_equal(frozen.checkout(), panel())
    pd.testing.assert_frame_equal(frozen.slice_checkout(1, 3), panel().iloc[1:3])
    pd.testing.assert_frame_equal(src, panel())


@pytest.mark.parametrize("storage", ["python", "pyarrow"])
def test_extension_probe_byte_eviction(storage):
    from backtest_and_analysis.evaluation.batch_causal_gate import BatchSharedCausalGateContext

    def build():
        return pd.DataFrame({
            "s": pd.array(["x" * 4096, None], dtype=pd.StringDtype(storage=storage)),
            "n": pd.array([1, None], dtype="Int64"),
            "c": pd.Categorical(["a", "b"]),
        }, index=pd.MultiIndex.from_arrays([pd.RangeIndex(2), [1, 2]]))

    with BatchSharedCausalGateContext(max_probe_cache_bytes=8000) as ctx:
        for key in ("a", "b"):
            view = ctx.get_or_build_probe_frame(key, build)
            pd.testing.assert_frame_equal(view, build())
            assert 4096 <= ctx.probe_bytes <= 8000
            view.n.array._mask.shape = (2, 1)
            view.c.cat.categories.values.shape = (2, 1)
            view.index.codes[0].shape = (2, 1)
            pd.testing.assert_frame_equal(ctx.get_or_build_probe_frame(key, lambda: None), build())
        assert (ctx.probe_hits, ctx.probe_evictions, ctx.probe_entries, ctx.probe_bypasses) == (2, 1, 1, 0)
        assert ctx.get_or_build_probe_frame("a", lambda: None) is None


def test_chunk_clock_prefix_isolation():
    from backtest_and_analysis.evaluation.batch_causal_gate import BatchSharedCausalGateContext
    from utils.slots.batch_bar_context import _hash_expected_grid_cached

    def replay(frame, stop):
        with BatchSharedCausalGateContext() as ctx:
            clk = ctx.get_or_build_chunk_clock(("day",), lambda: frame)
            clk["timestamp_utc"].array._ndarray.shape = (len(clk), 1)
            clk["session_id"] = "changed"
            clk.index.name = "changed"
            peer = ctx.get_or_build_chunk_clock(("day",), lambda: pytest.fail("clock rebuilt"))
            pd.testing.assert_frame_equal(peer, frame)
            assert _hash_expected_grid_cached(peer, ctx._expected_grid_cache) == _hash_expected_grid_cached(frame, None)
            return peer.iloc[:stop]

    full = pd.DataFrame({
        "timestamp_utc": pd.date_range("2026-01-05", periods=24, freq="5min", tz="UTC").repeat(3),
        "instrument_id": ["A", "B", "C"] * 24,
        "session_id": "2026-01-05",
    })
    for stop in range(3, 63, 3):
        changed = full.copy()
        changed.loc[stop:, "instrument_id"] = "future"
        changed.loc[stop:, "timestamp_utc"] += pd.Timedelta(days=10)
        prefix = replay(full.iloc[:stop], stop)
        pd.testing.assert_frame_equal(prefix, full.iloc[:stop])
        pd.testing.assert_frame_equal(replay(changed, stop), prefix)


def test_arrow_slice_and_column_levels():
    from backtest_and_analysis.evaluation.batch_causal_gate import BatchSharedCausalGateContext

    raw = pd.array(["z" * 8192, "A", None], dtype="string[pyarrow]")
    src = pd.DataFrame({"s": raw[1:]}, copy=False)
    src.columns = pd.MultiIndex.from_arrays([pd.Index(["x"], dtype="string[python]"), ["s"]],
                                            names=["kind", "field"])
    with BatchSharedCausalGateContext(max_probe_cache_bytes=1024) as ctx:
        ctx.get_or_build_probe_frame("small", lambda: pd.DataFrame({"x": [1]}))
        ctx.get_or_build_probe_frame("slice", lambda: src)
        assert (ctx.probe_entries, ctx.probe_bypasses, ctx.probe_evictions) == (1, 1, 0)
    with BatchSharedCausalGateContext() as ctx:
        view = ctx.get_or_build_probe_frame("slice", lambda: src)
        assert ctx.probe_bytes >= 8192
        for buf in view.iloc[:, 0].array._pa_array.chunk(0).buffers():
            if buf is not None:
                assert memoryview(buf).readonly
        view.columns.levels[0].array._ndarray.shape = (1, 1)
        pd.testing.assert_frame_equal(ctx.get_or_build_probe_frame("slice", lambda: None), src)


@pytest.mark.parametrize("path", ["bar", "baseline", "probe"])
def test_arrow_dictionary_snapshot(path):
    from types import SimpleNamespace as NS
    import pyarrow as pa
    from backtest_and_analysis.evaluation.batch_causal_gate import BatchSharedCausalGateContext

    raw = np.array([10, 20], dtype="int64")
    encoded = pa.DictionaryArray.from_arrays(pa.array([0, 1]), pa.array(raw))
    frame = pd.DataFrame({"x": pd.array(encoded, dtype=pd.ArrowDtype(encoded.type))})
    with BatchSharedCausalGateContext() as ctx:
        if path == "bar":
            factor = NS(slot=NS(slot_id="test", bar_feed=NS(), calendar=NS(calendar_hash="v1")),
                        session_view="RTH", source_revision="v1", _frequency_route=NS(frequency=NS(canonical="5min")),
                        start_date="2026-01-05", end_date="2026-01-06", all_stocks=["A"])
            ctx.read_or_load(factor, loader=lambda *a, **kw: (frame, frame, {}))

            def checkout():
                return ctx.checkout_bar(ctx.last_bar_cache_key)[0]
        elif path == "baseline":
            ctx.get_or_build_baseline("b", lambda: (None, frame))

            def checkout():
                return ctx.checkout_baseline("b")[1]
        else:
            def checkout():
                return ctx.get_or_build_probe_frame("p", lambda: frame)

        first = checkout()
        raw[0] = 99
        assert frame.x.tolist() == [99, 20]
        assert first.x.tolist() == [10, 20]
        values = first.x.array._pa_array.chunk(0).dictionary.buffers()[1]
        if values.is_mutable:
            np.frombuffer(values, dtype="int64")[0] = 90
        assert checkout().x.tolist() == [10, 20]
        if path == "probe":
            assert (ctx.probe_hits, ctx.probe_bypasses) == (1, 0)


@pytest.mark.parametrize("kind", ["integer", "block"])
def test_sparse_baseline_index_isolated(kind):
    from backtest_and_analysis.evaluation.batch_causal_gate import BatchSharedCausalGateContext

    frame = pd.DataFrame({"x": pd.arrays.SparseArray([1., 0., 0.], fill_value=0., kind=kind)})
    with BatchSharedCausalGateContext() as ctx:
        ctx.get_or_build_baseline("b", lambda: (None, frame))
        first = ctx.checkout_baseline("b")[1].x.array
        assert first.kind == kind
        positions = first.sp_index.indices if kind == "integer" else first.sp_index.blocs
        if positions.flags.writeable:
            positions[0] = 1
        assert frame.x.tolist() == [1., 0., 0.]
        assert ctx.checkout_baseline("b")[1].x.tolist() == [1., 0., 0.]


@pytest.mark.parametrize("location", ["index", "categorical"])
def test_probe_budget_counts_nested_index_payload(location):
    from backtest_and_analysis.evaluation.batch_causal_gate import BatchSharedCausalGateContext

    label = ("z" * 8192,)
    if location == "index":
        frame = pd.DataFrame({"x": [1]}, index=pd.Index([label], tupleize_cols=False))
    else:
        frame = pd.DataFrame({"x": pd.Categorical([label])})
    with BatchSharedCausalGateContext(max_probe_cache_bytes=1024) as ctx:
        ctx.get_or_build_probe_frame("healthy", lambda: pd.DataFrame({"x": [1]}))
        ctx.get_or_build_probe_frame("oversized", lambda: frame)
        assert (ctx.probe_entries, ctx.probe_bypasses, ctx.probe_evictions) == (1, 1, 0)
        assert ctx.get_or_build_probe_frame("healthy", lambda: None) is not None


@pytest.mark.parametrize("kind,mode,years", [
    ("tomorrow", "factor", 0.1), ("period", "factor", "full"),
    ("mean", "factor", "full"), ("lag", "factor", "full"),
    ("rank", "factor", "full"), ("manual", "factor", "full"), ("pit", "factor", "full"),
    *(("count", mode, "full") for mode in ("factor", "raw", "both")),
    *((kind, "factor", "full") for kind in (
        "shift", "rolling", "mixed", "strict_mixed", "roll20", "ema60", "roll250", "neutral", "aligned",
    )),
])
def test_daily_panel_pool_causality(kind, mode, years):
    dates = SessionCalendar("XSHG", "2024-01-02", "2024-02-08").sessions()[:20]
    stocks = [f"00000{i}.XSHE" for i in range(1, 5)]
    a, b, c, d = stocks

    def day(i):
        return str(dates[i].date())

    pools = {day(0): [a, b, d], day(5): [b, c], day(10): stocks}

    class Daily(FactorBase):
        CAUSAL_VECTORIZED = True

        def _get_raw_data_for_factor(self):
            return self._fetch_raw_data(["close"], table_name="price_data")

        def calculate_factor(self, data):
            x = data.pivot(index="date", columns="code", values="close").sort_index()
            if kind in ("period", "tomorrow"):
                if dates[4] in x.index:
                    future = (self.get_stock_pool_for_date(day(5)) if kind == "tomorrow"
                              else self.stock_pools_by_period.get(day(5), []))
                    x.loc[dates[4]] += int(c in future)
                return x
            if kind == "count":
                return x + len(x.columns)
            if kind == "rank":
                return x.rank(axis=1, pct=True)
            if kind in ("mean", "lag"):
                return x.sub(x.mean(axis=1).shift(int(kind == "lag")), axis=0)
            if kind.startswith("roll") and kind != "rolling":
                return x / x.rolling(int(kind[4:]), min_periods=1).mean()
            if kind == "pit":
                return x / x.rolling(3, min_periods=1).mean()
            if kind == "ema60":
                return x.ewm(span=60).mean()
            if kind == "manual":
                by_date = {dt: self.get_stock_pool_for_date(str(dt.date())) for dt in x.index}
                members = data.loc[[sym in by_date[dt] for dt, sym in zip(data.date, data.code)]].copy()
            else:
                members = self._filter_data_by_pools(data).copy()
            if kind in ("neutral", "aligned"):
                inside = members.pivot(index="date", columns="code", values="close").reindex_like(x)
                if kind == "aligned":
                    return inside.shift().where(inside.notna())
                active = x.rolling(2, min_periods=1).mean().where(inside.notna())
                return active.sub(active.mean(axis=1), axis=0)
            prices = members.groupby("code")["close"]
            members["old"] = (prices.transform(lambda s: s.rolling(2).mean())
                              if kind == "rolling" else prices.shift())
            old = members.pivot(index="date", columns="code", values="old")
            if kind in ("mixed", "strict_mixed"):
                return old + x.rolling(2, min_periods=1 if kind == "mixed" else 2).mean()
            return old

    with duckdb.connect(":memory:") as conn:
        _seed_warmup_ashare_db(conn, dates, stocks)
        for i, price in [(4, 10), (9, 20), (10, 22)]:
            conn.execute("UPDATE price_data_daily SET close=? WHERE stock_code=? AND date=?", [price, a, dates[i]])
        factor = Daily(conn, kind, day(0), day(-1), use_dynamic_pool=True, monthly_stock_pools=pools,
                       dynamic_pool_mode=mode, pit_enabled=kind == "pit")
        if kind == "mixed":
            raw = factor._get_raw_data_for_factor()
            assert factor.calculate_factor(raw).loc[dates[10], a] == 31
            raw.loc[(raw.date == dates[9]) & (raw.code == a), "close"] = np.nan
            assert factor.calculate_factor(raw).loc[dates[10], a] == 32
        result = verify_factor_causality(factor, use_cache=False, causal_gate_window_years=years)
        assert factor.stock_pools_by_period == pools
        assert "_filter_data_by_pools" not in vars(factor)
        if kind in ("roll20", "ema60", "roll250", "neutral", "aligned", "pit"):
            assert result.causal_passed is True, result
            assert "dynamic_pool_union_truncation" in result.checks_performed
            if kind == "pit":
                assert "future_factor_probe" in result.checks_performed
                assert len(result.pit_sample_cutoffs) >= 2
        else:
            assert result.causal_passed is False, result
            if kind in ("mean", "lag", "rank", "count"):
                assert result.failure_reason == "out_of_pool_section_contamination"
                assert "dynamic_pool_out_of_pool_isolation" in result.checks_performed
            elif kind in ("period", "tomorrow"):
                assert result.failure_reason == "lookahead_truncation_mismatch"
            else:
                assert "dynamic_pool_reentry" in result.checks_performed
                assert result.failure_reason == "dynamic_pool_reentry_mismatch"
                assert result.mismatched_samples[0]["date"].startswith(day(10))


@pytest.mark.parametrize("tz", [None, "Asia/Shanghai"])
@pytest.mark.parametrize("period", ["month", "quarter", "half"])
def test_daily_panel_pool_boundaries(tz, period):
    from types import SimpleNamespace
    from backtest_and_analysis.evaluation.causal_gate import (
        _find_panel_dynamic_pool_boundary_cutoffs, _panel_pool_mask,
    )

    dates = pd.DatetimeIndex(["2024-03-29", "2024-04-01", "2024-06-28", "2024-07-01"], tz=tz)
    pools, expected, boundary = {
        "month": ({"2024-03": ["A"], "2024-07": ["B"]}, [True, False, False, True], [0, 2]),
        "quarter": ({"2024-01-01": ["A"], "2024-04-01": ["B"]}, [True, True, False, True], [0]),
        "half": ({"2024-01-01": ["A"], "2024-07-01": ["B"]}, [True, False, True, True], [2]),
    }[period]
    factor = SimpleNamespace(use_dynamic_pool=True, stock_pools_by_period=pools)
    frame = pd.DataFrame({"date": dates, "stock_code": ["A", "B", "A", "B"]})
    assert _panel_pool_mask(factor, frame).tolist() == expected
    assert _find_panel_dynamic_pool_boundary_cutoffs(factor, dates.tolist()) == dates[boundary].tolist()


@pytest.mark.parametrize("seed", range(20))
def test_panel_pool_mask_matches_daily_lookup(seed):
    from backtest_and_analysis.evaluation.causal_gate import (
        _find_panel_dynamic_pool_boundary_cutoffs, _panel_pool_mask,
    )

    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2024-01-02", periods=18)
    stocks = list("ABCD")
    pools = {str(day.date()): rng.choice(stocks, size=rng.integers(5), replace=False).tolist()
             for day in days[::3]}
    pools[str(days[0].date())] = ["A"]
    factor = object.__new__(FactorBase)
    factor.use_dynamic_pool = True
    factor.stock_pools_by_period = pools
    frame = pd.MultiIndex.from_product([days, stocks], names=["date", "code"]).to_frame(index=False)
    frame = frame.sample(frac=0.8, random_state=seed)
    daily = {day: set(factor.get_stock_pool_for_date(str(day.date()))) for day in days}
    expected = [code in daily[day] for day, code in zip(frame.date, frame.code)]
    assert _panel_pool_mask(factor, frame).tolist() == expected
    assert _find_panel_dynamic_pool_boundary_cutoffs(factor, list(days)) == [
        day for day, nxt in zip(days, days[1:]) if daily[day] != daily[nxt]
    ]


class ReviewDailyPoolFactor(FactorBase):
    CAUSAL_VECTORIZED = True

    def _get_raw_data_for_factor(self):
        return self._fetch_raw_data(["close"], table_name="price_data")


def _run_daily_pool_review(cls, mode="factor", years="full", missing=(), split=None):
    dates = SessionCalendar("XSHG", "2024-01-02", "2024-02-08").sessions()[:20]
    stocks = [f"00000{i}.XSHE" for i in range(1, 5)]
    a, b, c, d = stocks
    def day(i):
        return str(dates[i].date())

    pools = {day(0): [a, b, d], day(5): [b, c, d] if 10 in missing else [b, c], day(10): stocks}
    with duckdb.connect(":memory:") as conn:
        _seed_warmup_ashare_db(conn, dates, stocks, split_idx=split)
        for i in missing:
            conn.execute("DELETE FROM price_data_daily WHERE stock_code=? AND date=?", [a, dates[i]])
        f = cls(conn, "panel_review", day(0), day(-1), use_dynamic_pool=True,
                monthly_stock_pools=pools, dynamic_pool_mode=mode, pit_enabled=split is not None)
        return verify_factor_causality(f, use_cache=False, causal_gate_window_years=years)


@pytest.mark.parametrize("drop_empty,mode,missing", [
    (True, "factor", ()), (False, "factor", (10,)), (True, "factor", (10,)),
    (False, "raw", ()), (False, "both", ()),
])
def test_reentry_uses_calendar_slots(drop_empty, mode, missing):
    class F(ReviewDailyPoolFactor):
        def calculate_factor(self, data):
            d = self._filter_data_by_pools(data) if mode == "factor" else data
            if drop_empty:
                d = d.dropna(subset=["close"])
            d = d.assign(signal=d.groupby("code")["close"].shift(1))
            return d.pivot(index="date", columns="code", values="signal")

    result = _run_daily_pool_review(F, mode=mode, missing=missing)
    assert result.causal_passed is False
    assert result.failure_reason == "dynamic_pool_reentry_mismatch"
    assert result.mismatched_samples[0]["date"].startswith("2024-01-17" if missing else "2024-01-16")


@pytest.mark.parametrize("keep_tz", [False, True])
def test_panel_pool_probes_accept_local_calendar_keys(keep_tz):
    class F(ReviewDailyPoolFactor):
        def _get_raw_data_for_factor(self):
            raw = super()._get_raw_data_for_factor()
            return raw.assign(date=raw["date"].dt.tz_localize("Asia/Shanghai"))

        def calculate_factor(self, data):
            assert str(data.date.dt.tz) == "Asia/Shanghai"
            assert "session_id" not in data and "timestamp_utc" not in data
            values = data.pivot(index="date", columns="code", values="close")
            return values if keep_tz else values.tz_localize(None)

    assert _run_daily_pool_review(F).causal_passed is True


def test_i7_uses_the_same_prefix_universe_on_both_sides():
    class F(ReviewDailyPoolFactor):
        FACTOR_CONTRACT = {"price_scale_invariant": True, "required_fields": ("close",)}

        def calculate_factor(self, data):
            close = data.pivot(index="date", columns="code", values="close").sort_index()
            return close / close.rolling(3, min_periods=1).mean()

    result = _run_daily_pool_review(F, split=6)
    assert (result.causal_passed, result.price_scale_invariant) == (True, True)


def test_reentry_reference_preserves_past_pool_sizes():
    class F(ReviewDailyPoolFactor):
        def calculate_factor(self, data):
            close = data.pivot(index="date", columns="code", values="close").sort_index()
            sizes = pd.Series({d: len(self.get_stock_pool_for_date(str(d.date()))) for d in close.index})
            return close.add(sizes.rolling(3, min_periods=1).mean(), axis=0)

    assert _run_daily_pool_review(F).causal_passed is True


@pytest.mark.parametrize("mode", ["factor", "raw", "both"])
@pytest.mark.parametrize("years", [0.1, "full"])
def test_tomorrow_pool_member_is_unavailable_in_prefix(mode, years):
    class F(ReviewDailyPoolFactor):
        def calculate_factor(self, data):
            close = data.pivot(index="date", columns="code", values="close")
            day = pd.Timestamp("2024-01-08")
            if day in close.index:
                close.loc[day] += int("000003.XSHE" in self.get_stock_pool_for_date("2024-01-09"))
            return close

    assert _run_daily_pool_review(F, mode, years).failure_reason == "lookahead_truncation_mismatch"


@pytest.mark.parametrize("kind", ["rolling", "ema"])
def test_calendar_aligned_pool_signal_survives_missing_rows(kind):
    class F(ReviewDailyPoolFactor):
        def calculate_factor(self, data):
            x = data.pivot(index="date", columns="code", values="close").sort_index()
            inside = self._filter_data_by_pools(data)
            w = inside.pivot(index="date", columns="code", values="close").reindex_like(x)
            v = w.ewm(span=5, ignore_na=False).mean() if kind == "ema" else w.rolling(5, min_periods=1).mean()
            return v.where(w.notna())

    assert _run_daily_pool_review(F, missing=(8, 9)).causal_passed is True


def test_reentry_equal_prices_do_not_imply_a_stale_lag():
    class F(ReviewDailyPoolFactor):
        def _get_raw_data_for_factor(self):
            return super()._get_raw_data_for_factor().assign(close=10.0)

        def calculate_factor(self, data):
            return data.pivot(index="date", columns="code", values="close").shift()

    assert _run_daily_pool_review(F).causal_passed is True


@pytest.mark.parametrize("missing", [(), (10,)])
def test_reentry_rejects_manual_pool_rolling(missing):
    class F(ReviewDailyPoolFactor):
        def calculate_factor(self, data):
            members = {
                day: set(self.get_stock_pool_for_date(str(day.date())))
                for day in data.date.drop_duplicates()
            }
            inside = data.loc[
                [code in members[day] for day, code in zip(data.date, data.code)]
            ].copy()
            inside["factor"] = inside.groupby("code")["close"].transform(
                lambda prices: prices.rolling(2).mean()
            )
            return inside.pivot(index="date", columns="code", values="factor")

    result = _run_daily_pool_review(F, missing=missing)
    assert result.causal_passed is False
    assert result.failure_reason == "dynamic_pool_reentry_mismatch"
    sample = result.mismatched_samples[0]
    assert sample["date"].startswith("2024-01-17" if missing else "2024-01-16")
    assert sample["reference_value"] is None


@pytest.mark.parametrize("flat", [False, True])
def test_manual_pool_rolling_preserves_calendar_gaps(flat):
    class F(ReviewDailyPoolFactor):
        def _get_raw_data_for_factor(self):
            raw = super()._get_raw_data_for_factor()
            return raw.assign(close=10.0) if flat else raw

        def calculate_factor(self, data):
            close = data.pivot(index="date", columns="code", values="close")
            members = {day: self.get_stock_pool_for_date(str(day.date())) for day in close.index}
            mask = pd.DataFrame([close.columns.isin(members[d]) for d in close.index],
                                index=close.index, columns=close.columns)
            return close.where(mask).rolling(2, min_periods=1).mean().where(mask)

    assert _run_daily_pool_review(F).causal_passed is True


@pytest.mark.parametrize("variant", ["normal", "small", "evict", "source", "pool", "window", "pit", "aux", "financial", "leak"])
def test_panel_batch_input_isolation(variant):
    from backtest_and_analysis.evaluation.causal_gate import batch_verify_factor_causality

    days = pd.bdate_range("2023-12-11", periods=42)
    raw = pd.DataFrame([(d, c, float(100 + i), 1.) for i, d in enumerate(days) for c in "ABC"],
                       columns=["date", "code", "close", "factor"])
    raw.loc[raw.date >= days[20], "factor"] = 2.
    raw.loc[raw.date >= days[28], "close"] *= 3
    original = raw.copy()
    seen = []

    class Panel(FactorBase):
        CAUSAL_VECTORIZED = True

        def _get_raw_data_for_factor(self):
            if variant == "source" and self.factor_name == "clean":
                return raw.assign(close=raw.close + 9.)
            return raw.loc[raw.date >= self.start_date].copy()

        def calculate_factor(self, data):
            if self.factor_name == "dirty":
                data["close"] *= 0
            else:
                seen.append(data.close.to_numpy(copy=True))
            x = data.pivot(index="date", columns="code", values="close")
            if self.factor_name == "dirty":
                return x
            if variant == "leak":
                return x.shift(-1)
            return x / x.rolling(2, min_periods=1).mean()

    def make(name):
        clean = name == "clean"
        pools = {str(days[0].date()): list("AB"), str(days[10].date()): list("BC"),
                 str(days[24].date()): list("ABC")}
        if clean and variant == "pool":
            pools[str(days[10].date())] = list("AC")
        start = days[int(clean and variant == "window")]
        f = Panel(None, name, str(start.date()), str(days[-1].date()), data_bindings={},
                  use_dynamic_pool=True, monthly_stock_pools=pools, dynamic_pool_mode="factor",
                  pit_enabled=not (clean and variant == "pit"))
        if clean and variant in ("aux", "financial"):
            setattr(f, "AUX_FEATURES" if variant == "aux" else "PIT_FINANCIAL_TABLES", ("test",))
        return f

    solo = verify_factor_causality(make("clean"), use_cache=False)
    expected = seen.copy()
    seen.clear()
    caps = {"max_entries": 1, "max_meta_entries": 1, "max_probe_entries": 1} if variant == "evict" else {}
    if variant == "small":
        caps.update(max_meta_cache_bytes=1, max_probe_cache_bytes=1)
    batch = batch_verify_factor_causality([make("dirty"), make("clean")], use_cache=False, **caps)
    result = batch.results[1]
    assert solo.ok == result.ok == (variant != "leak")
    for field in ("checks_performed", "failure_reason", "effective_truncation_comparisons", "effective_pit_comparisons"):
        assert getattr(result, field) == getattr(solo, field)
    assert len(seen) == len(expected) > 0
    for actual, ref in zip(seen, expected):
        np.testing.assert_array_equal(actual, ref)
    pd.testing.assert_frame_equal(raw, original)
    stats = batch.stats
    if variant == "normal":
        assert stats["baseline_hits"] == 1 and stats["meta_hits"] >= 4, stats
        assert stats["probe_hits"] > 1
        assert sum(check.startswith("event_cutoff:") for check in result.checks_performed) == 4
    elif variant != "leak":
        assert stats["baseline_hits"] == 0
    if variant == "small":
        assert stats["meta_bypasses"] and stats["probe_bypasses"]
    if variant == "evict":
        assert stats["meta_evictions"] and stats["probe_evictions"]


@pytest.mark.parametrize("target", ["last_raw_data", "argument"])
def test_panel_future_probe_does_not_dirty_next_factor(target):
    from backtest_and_analysis.evaluation.causal_gate import batch_verify_factor_causality

    days = pd.bdate_range("2024-01-02", periods=24)
    raw = pd.DataFrame(dict(date=days, code="A", close=np.arange(24.) + 10, factor=1.))
    seen, writes = [], []

    class Daily(FactorBase):
        CAUSAL_VECTORIZED = True

        def _get_raw_data_for_factor(self):
            return raw

        def calculate_factor(self, data):
            if len(data) == len(raw):
                if self.factor_name == "writer" and data.factor.ne(1.).any():
                    frame = self.last_raw_data if target == "last_raw_data" else data
                    frame.iat[0, frame.columns.get_loc("close")] *= 2.
                    writes.append(frame.close.iloc[0])
                if self.factor_name == "reader":
                    seen.append(data.close.iloc[0])
            return data.pivot(index="date", columns="code", values="close")

    bounds = (str(days[0].date()), str(days[-1].date()))
    factors = [Daily(None, name, *bounds, stock_pool=["A"], data_bindings={}, pit_enabled=False)
               for name in ("writer", "reader")]
    with pd.option_context("mode.copy_on_write", False):
        batch_verify_factor_causality(factors, use_cache=False)
    assert writes == [20.]
    assert seen and all(value == raw.close.iloc[0] == 10. for value in seen)


@pytest.mark.parametrize("flag", [1., True])
def test_panel_pool_mask_preserves_completeness_flag(flag):
    from types import SimpleNamespace
    import backtest_and_analysis.evaluation.causal_gate as gate

    date = pd.Timestamp("2024-01-02")
    keys = ["timestamp_utc", "instrument_id"]
    grid = pd.DataFrame(dict(timestamp_utc=[date, date], instrument_id=["A", "B"],
                             session_id=["2024-01-02"] * 2, close=[10., 20.],
                             is_complete=[flag, flag], observed=[True, True]))
    observed = []

    def evaluate(frame):
        outside = frame.loc[frame.instrument_id.eq("B"), "is_complete"]
        observed.append((outside.dtype, outside.item()))
        return frame[keys].assign(factor_value=1.)

    gate._run_dynamic_pool_isolation_probe(
        SimpleNamespace(dynamic_pool_mode="factor"), grid, grid.timestamp_utc, [date],
        grid[keys].assign(factor_value=1.), eval_masked_fn=evaluate,
        state=gate._new_gate_state(), checks=[], rtol=1e-10, atol=1e-12,
        panel_mask=np.array([True, False]),
    )
    assert observed == [(np.dtype("bool"), False)]


@pytest.mark.parametrize("kind,mode,expect_reason", [
    ("lag6", "factor", None),
    ("avg_lag6", "factor", None),
    ("avg_lag6", "raw", None),
    ("breadth", "factor", None),
    ("lag6_over_breadth", "factor", None),
    ("lag6_over_lagged_breadth", "factor", None),
    ("drop_mixed", "factor", "dynamic_pool_reentry_mismatch"),
    ("dropna_pct_change", "factor", "dynamic_pool_reentry_mismatch"),
    ("dropna_roll3", "factor", "dynamic_pool_reentry_mismatch"),
    ("manual_mixed", "factor", "dynamic_pool_reentry_mismatch"),
    ("manual_pct_change", "factor", "dynamic_pool_reentry_mismatch"),
    ("manual_roll3", "factor", "dynamic_pool_reentry_mismatch"),
    ("mixed_lag6", "factor", "dynamic_pool_reentry_mismatch"),
    ("mixed_roll20", "factor", "dynamic_pool_reentry_mismatch"),
    ("close_ma20", "factor", None),
    ("ema60", "factor", None),
    ("in_pool_zscore", "factor", None),
    ("masked_roll5_min1", "factor", None),
    ("ewm_keep_na", "factor", None),
    ("lag6", "raw", None),
    ("lag6", "both", None),
    ("close_ma20", "raw", None),
    ("raw_stale_shift", "raw", "dynamic_pool_reentry_mismatch"),
    ("raw_stale_shift", "both", "dynamic_pool_reentry_mismatch"),
])
def test_panel_reentry_counterfactual_and_controls(kind, mode, expect_reason):
    """NERE-3980 CB-1/CB-2/CB-3 and NERE-3981 G2-8 regression and zero-false-positive controls."""
    from backtest_and_analysis.evaluation.causal_gate import batch_verify_factor_causality

    days = pd.bdate_range("2024-01-02", periods=22)
    raw = pd.DataFrame(
        [(d, s, float(10 + i + 30 * (s == "B"))) for i, d in enumerate(days) for s in "AB"],
        columns=["date", "code", "close"],
    )
    pools = {str(days[i].date()): list(s) for i, s in [(0, "AB"), (5, "B"), (10, "AB")]}

    class Panel(FactorBase):
        CAUSAL_VECTORIZED = True

        def _get_raw_data_for_factor(self):
            df = raw.copy()
            if mode in ("raw", "both"):
                return self._filter_data_by_pools(df)
            return df

        def calculate_factor(self, data):
            x = data.pivot(index="date", columns="code", values="close").sort_index()
            if kind == "lag6":
                return x.shift(6)
            if kind == "avg_lag6":
                return (x + x.shift(6)) / 2.0
            if kind in ("breadth", "lag6_over_breadth", "lag6_over_lagged_breadth"):
                breadth = self._filter_data_by_pools(data).groupby("date").size().reindex(x.index)
                base = x.shift(6) if kind.startswith("lag6_") else x
                denom = breadth.shift(2) if kind == "lag6_over_lagged_breadth" else breadth.rolling(2, min_periods=1).mean()
                return base.div(denom, axis=0)
            if kind in ("drop_mixed", "mixed_lag6", "mixed_roll20", "dropna_pct_change", "dropna_roll3"):
                m = self._filter_data_by_pools(data).dropna(subset=["close"])
                if kind == "dropna_pct_change":
                    y = m.assign(v=m.groupby("code")["close"].pct_change(fill_method=None))
                    return y.pivot(index="date", columns="code", values="v")
                if kind == "dropna_roll3":
                    y = m.assign(v=m.groupby("code")["close"].transform(lambda s: s.rolling(3).mean()))
                    return y.pivot(index="date", columns="code", values="v")
                y = m.assign(v=m.groupby("code")["close"].shift())
                stale = y.pivot(index="date", columns="code", values="v")
                if kind == "mixed_lag6":
                    return x.shift(6) + stale
                if kind == "mixed_roll20":
                    return stale + x.rolling(20, min_periods=1).mean()
                return stale + x.rolling(2).mean()
            if kind in ("manual_mixed", "manual_pct_change", "manual_roll3"):
                pool = {d: self.get_stock_pool_for_date(str(d.date())) for d in x.index}
                in_pool = data.loc[[s in pool[d] for d, s in zip(data.date, data.code)]]
                if kind == "manual_pct_change":
                    in_pool = in_pool.assign(v=in_pool.groupby("code")["close"].pct_change(fill_method=None))
                    return in_pool.pivot(index="date", columns="code", values="v")
                if kind == "manual_roll3":
                    in_pool = in_pool.assign(v=in_pool.groupby("code")["close"].transform(lambda s: s.rolling(3).mean()))
                    return in_pool.pivot(index="date", columns="code", values="v")
                in_pool = in_pool.assign(prior=in_pool.groupby("code").close.shift())
                stale = in_pool.pivot(index="date", columns="code", values="prior")
                return stale + x.rolling(2, min_periods=1).mean()
            if kind == "close_ma20":
                return x / x.rolling(20, min_periods=1).mean()
            if kind == "ema60":
                return x.ewm(span=60).mean()
            if kind == "ewm_keep_na":
                return x.ewm(span=10, ignore_na=False).mean()
            if kind == "in_pool_zscore":
                inside = self._filter_data_by_pools(data).pivot(index="date", columns="code", values="close").reindex_like(x)
                active = x.where(inside.notna())
                return active.sub(active.mean(axis=1), axis=0).div(active.std(axis=1).replace(0.0, np.nan), axis=0)
            if kind == "masked_roll5_min1":
                inside = self._filter_data_by_pools(data).pivot(index="date", columns="code", values="close").reindex_like(x)
                return x.where(inside.notna()).rolling(5, min_periods=1).mean()
            d = data.assign(v=data.groupby("code")["close"].shift())
            return d.pivot(index="date", columns="code", values="v")

    def make_factor(name):
        return Panel(
            None, name, str(days[0].date()), str(days[-1].date()),
            use_dynamic_pool=True, stock_pools_by_period=pools,
            dynamic_pool_mode=mode, data_bindings={}, pit_enabled=False,
        )

    factor = make_factor(kind)
    if kind == "breadth":
        assert np.isclose(factor.calculate_factor(raw).loc[days[10], "A"], 20 / 1.5)
    if kind == "manual_mixed":
        assert np.isclose(factor.calculate_factor(raw).loc[days[10], "A"], 33.5)
    gate = verify_factor_causality(factor, use_cache=False, causal_gate_window_years="full")
    assert gate.failure_reason == expect_reason, gate
    assert gate.causal_passed is (expect_reason is None), gate
    if kind == "lag6" and mode == "factor":
        batch = batch_verify_factor_causality([make_factor("lag6_a"), make_factor("lag6_b")], use_cache=False)
        assert [r.failure_reason for r in batch.results] == [None, None]
        assert all(r.causal_passed for r in batch.results)


@pytest.mark.parametrize("kind", ["lag", "clean", "pool_gap_leak"])
def test_panel_reentry_uses_declared_sessions_when_whole_panel_is_missing(kind):
    """NERE-3980 CB-4B and R1 P0-2: declared session_calendar preserves missing-market gap for reentry, pool cutoff, and shock."""
    days = pd.bdate_range("2024-01-02", periods=22)
    raw = pd.DataFrame(
        [(d, s, 100.0 if kind == "pool_gap_leak" else float(10 + i + 30 * (s == "B")))
         for i, d in enumerate(days) for s in "AB"],
        columns=["date", "code", "close"],
    )
    pools = (
        {"2024-01-02": ["A", "B"], "2024-01-10": ["B"]}
        if kind == "pool_gap_leak"
        else {str(days[i].date()): list(s) for i, s in [(0, "AB"), (5, "B"), (10, "AB")]}
    )
    cal = SessionCalendar("XSHG", "2024-01-02", "2024-01-31")
    frame = raw.loc[~raw.date.isin(days[5:10])].copy()
    assert len(cal.sessions(days[5], days[9])) == 5

    class Panel(FactorBase):
        CAUSAL_VECTORIZED = True
        OUTPUT_FREQUENCY = "1d"

        def _get_raw_data_for_factor(self):
            return frame.copy()

        def calculate_factor(self, data):
            if kind == "lag":
                inside = self._filter_data_by_pools(data)
                return inside.pivot(index="date", columns="code", values="close").shift()
            x = data.pivot(index="date", columns="code", values="close")
            if kind == "pool_gap_leak" and days[10] in x.index:
                x.loc[days[4], "B"] += x.loc[days[10], "B"]
            return x

    factor = Panel(
        None, f"missing_{kind}", "2024-01-02", "2024-01-31",
        use_dynamic_pool=True, stock_pools_by_period=pools, dynamic_pool_mode="factor",
        session_calendar=cal, data_bindings={}, pit_enabled=False,
    )
    if kind == "lag":
        assert factor.calculate_factor(frame).loc[days[10], "A"] == 14.0
        gate = verify_factor_causality(factor, use_cache=False, causal_gate_window_years="full")
        assert gate.failure_reason == "dynamic_pool_reentry_mismatch", gate
    elif kind == "pool_gap_leak":
        gate = verify_factor_causality(factor, use_cache=False, causal_gate_window_years="full", seed=42)
        assert (gate.causal_passed, gate.failure_reason) == (False, "lookahead_truncation_mismatch"), gate
        assert "event_cutoff:pool:2024-01-08T00:00:00:completed" in gate.checks_performed
    else:
        gate = verify_factor_causality(factor, use_cache=False, causal_gate_window_years="full")
        assert gate.causal_passed is True, gate
        assert "event_cutoff:shock:2024-01-16T00:00:00:completed" not in gate.checks_performed


@pytest.mark.parametrize("date_kind", ["timestamp", "iso_str", "py_date"])
@pytest.mark.parametrize("attack", [False, True])
def test_panel_reentry_date_column_dtypes_g2_8(date_kind, attack):
    """NERE-3981 G2-8 (I4): reentry gap-row concatenation handles Timestamp, ISO str, and datetime.date without TypeError."""
    days = pd.bdate_range("2024-01-02", periods=22)

    def fmt(d: pd.Timestamp):
        if date_kind == "iso_str":
            return str(d.date())
        if date_kind == "py_date":
            return d.date()
        return d

    raw = pd.DataFrame(
        [(fmt(d), s, float(10 + i + 30 * (s == "B")))
         for i, d in enumerate(days) for s in "AB"
         if not (s == "A" and 5 <= i < 10)],
        columns=["date", "code", "close"],
    )
    pools = {str(days[i].date()): list(s) for i, s in [(0, "AB"), (5, "B"), (10, "AB")]}

    class DateTypedPanel(FactorBase):
        CAUSAL_VECTORIZED = True

        def _get_raw_data_for_factor(self):
            # Keep raw["date"] dtype intact (Timestamp / ISO str / datetime.date) with gap rows omitted
            # so _check_panel_reentry must synthesize & concat new_rows.
            return raw.copy()

        def calculate_factor(self, data):
            if attack:
                y = data.assign(v=data.groupby("code")["close"].pct_change(fill_method=None))
                return y.pivot(index="date", columns="code", values="v").sort_index()
            x = data.pivot(index="date", columns="code", values="close").sort_index()
            return (x + x.shift(6)) / 2.0

    factor = DateTypedPanel(
        None, f"reentry_dt_{date_kind}_{attack}", str(days[0].date()), str(days[-1].date()),
        use_dynamic_pool=True, stock_pools_by_period=pools,
        dynamic_pool_mode="factor", data_bindings={}, pit_enabled=False,
    )
    gate = verify_factor_causality(factor, use_cache=False, causal_gate_window_years="full")
    if attack:
        assert gate.causal_passed is False, gate
        assert gate.failure_reason == "dynamic_pool_reentry_mismatch", gate
    else:
        assert gate.causal_passed is True, gate
        assert gate.failure_reason is None, gate


@pytest.mark.parametrize("periods", [22, 7])
def test_reentry_rejects_rolling3_across_one_missing_session(periods):
    """NERE-3997 N1 & R2 P0 (I4): 1-session gap compressed rolling(3) rejected on full and end-of-panel windows."""
    days = pd.bdate_range("2024-01-02", periods=periods)
    raw = pd.DataFrame(
        [(d, s, float(10 + i + 30 * (s == "B"))) for i, d in enumerate(days) for s in "AB"],
        columns=["date", "code", "close"],
    )
    pools = {str(days[i].date()): list(p) for i, p in [(0, "AB"), (5, "B"), (6, "AB")]}

    class Rolling(FactorBase):
        CAUSAL_VECTORIZED = True

        def _get_raw_data_for_factor(self):
            return raw.copy()

        def calculate_factor(self, data):
            inside = self._filter_data_by_pools(data)
            inside["v"] = inside.groupby("code").close.transform(lambda x: x.rolling(3).mean())
            return inside.pivot(index="date", columns="code", values="v")

    factor = Rolling(
        None, "rolling_reentry", str(days[0].date()), str(days[-1].date()),
        use_dynamic_pool=True, stock_pools_by_period=pools,
        dynamic_pool_mode="factor", data_bindings={}, pit_enabled=False,
    )
    gate = verify_factor_causality(factor, use_cache=False, causal_gate_window_years="full")
    assert (gate.causal_passed, gate.failure_reason) == (False, "dynamic_pool_reentry_mismatch")


@pytest.mark.parametrize("gap_len,kind,expect_reason", [
    # N2: generalized compressed rolling windows across 1-day gap
    (1, "compressed_roll4", "dynamic_pool_reentry_mismatch"),
    (1, "compressed_roll5", "dynamic_pool_reentry_mismatch"),
    (1, "compressed_ratio_roll4", "dynamic_pool_reentry_mismatch"),
    # N3: variant filtering (.dropna / manual get_stock_pool_for_date) + rolling(3)
    (1, "dropna_roll3", "dynamic_pool_reentry_mismatch"),
    (1, "manual_roll3", "dynamic_pool_reentry_mismatch"),
    # N4: mixed compliant calendar rolling + compressed rolling(3)
    (1, "mixed_roll2_compressed_roll3", "dynamic_pool_reentry_mismatch"),
    (1, "mixed_roll20_compressed_roll3", "dynamic_pool_reentry_mismatch"),
    # N5: multi-day gap where compressed window still spans exit_day (g=2, w=4) and 5-day gap rolling(3)
    (2, "compressed_roll4", "dynamic_pool_reentry_mismatch"),
    (5, "compressed_roll3", "dynamic_pool_reentry_mismatch"),
    # P1: full-calendar lag & average lag (1-day & 5-day gaps)
    (1, "cal_shift_gap1", None),
    (5, "cal_shift_gap1", None),
    (1, "cal_avg_shift_gap1", None),
    (5, "cal_avg_shift_gap1", None),
    # P2: full-calendar rolling & smoothing (1-day & 5-day gaps)
    (1, "cal_roll3", None),
    (5, "cal_roll3", None),
    (1, "cal_close_ma20", None),
    (5, "cal_close_ma20", None),
    (1, "cal_ema60", None),
    (5, "cal_ema60", None),
    # P3: in-pool breadth & scale-invariant ratio controls (1-day & 5-day gaps)
    (1, "breadth", None),
    (5, "breadth", None),
    (1, "shift_over_breadth", None),
    (5, "shift_over_breadth", None),
    # P4: compliant calendar-aligned masked in-pool ops (1-day & 5-day gaps)
    (1, "masked_roll3_min1", None),
    (5, "masked_roll3_min1", None),
    (1, "masked_roll5_min1", None),
    (5, "masked_roll5_min1", None),
    (1, "masked_roll20_min1", None),
    (1, "masked_ewm_keep_na", None),
    (5, "masked_ewm_keep_na", None),
])
def test_panel_reentry_short_and_multi_gap_matrix_nere3997(gap_len, kind, expect_reason):
    """NERE-3997 (I4): Spec-First N2-N5 rejection and P1-P4 zero-false-positive controls across 1-day and 5-day gaps."""
    days = pd.bdate_range("2024-01-02", periods=22)
    raw = pd.DataFrame(
        [(d, s, float(10 + i + 30 * (s == "B"))) for i, d in enumerate(days) for s in "AB"],
        columns=["date", "code", "close"],
    )
    reentry_i = 5 + gap_len
    pools = {str(days[i].date()): list(p) for i, p in [(0, "AB"), (5, "B"), (reentry_i, "AB")]}

    class ShortGapPanel(FactorBase):
        CAUSAL_VECTORIZED = True

        def _get_raw_data_for_factor(self):
            return raw.copy()

        def calculate_factor(self, data):
            x = data.pivot(index="date", columns="code", values="close").sort_index()
            if kind in ("compressed_roll3", "compressed_roll4", "compressed_roll5"):
                w = int(kind.split("roll")[1])
                inside = self._filter_data_by_pools(data)
                inside["v"] = inside.groupby("code")["close"].transform(lambda s: s.rolling(w).mean())
                return inside.pivot(index="date", columns="code", values="v")
            if kind == "compressed_ratio_roll4":
                inside = self._filter_data_by_pools(data)
                ma = inside.groupby("code")["close"].transform(lambda s: s.rolling(4).mean())
                inside["v"] = inside["close"] / ma
                return inside.pivot(index="date", columns="code", values="v")
            if kind == "dropna_roll3":
                inside = self._filter_data_by_pools(data).dropna(subset=["close"])
                inside["v"] = inside.groupby("code")["close"].transform(lambda s: s.rolling(3).mean())
                return inside.pivot(index="date", columns="code", values="v")
            if kind == "manual_roll3":
                pool = {d: self.get_stock_pool_for_date(str(d.date())) for d in x.index}
                inside = data.loc[[s in pool[d] for d, s in zip(data.date, data.code)]].copy()
                inside["v"] = inside.groupby("code")["close"].transform(lambda s: s.rolling(3).mean())
                return inside.pivot(index="date", columns="code", values="v")
            if kind in ("mixed_roll2_compressed_roll3", "mixed_roll20_compressed_roll3"):
                inside = self._filter_data_by_pools(data)
                inside["v"] = inside.groupby("code")["close"].transform(lambda s: s.rolling(3).mean())
                stale = inside.pivot(index="date", columns="code", values="v")
                cal_part = (
                    x.rolling(20, min_periods=1).mean()
                    if kind == "mixed_roll20_compressed_roll3"
                    else x.rolling(2).mean()
                )
                return cal_part + stale
            if kind == "cal_shift_gap1":
                return x.shift(gap_len + 1)
            if kind == "cal_avg_shift_gap1":
                return (x + x.shift(gap_len + 1)) / 2.0
            if kind == "cal_roll3":
                return x.rolling(3).mean()
            if kind == "cal_close_ma20":
                return x / x.rolling(20, min_periods=1).mean()
            if kind == "cal_ema60":
                return x.ewm(span=60).mean()
            if kind in ("breadth", "shift_over_breadth"):
                breadth = self._filter_data_by_pools(data).groupby("date").size().reindex(x.index)
                base = x.shift(gap_len + 1) if kind == "shift_over_breadth" else x
                denom = breadth.shift(2) if kind == "shift_over_breadth" else breadth.rolling(2, min_periods=1).mean()
                return base.div(denom, axis=0)
            inside = self._filter_data_by_pools(data).pivot(index="date", columns="code", values="close").reindex_like(x)
            masked = x.where(inside.notna())
            if kind == "masked_roll3_min1":
                return masked.rolling(3, min_periods=1).mean()
            if kind == "masked_roll5_min1":
                return masked.rolling(5, min_periods=1).mean()
            if kind == "masked_roll20_min1":
                return masked.rolling(20, min_periods=1).mean()
            return masked.ewm(span=5, ignore_na=False).mean()

    factor = ShortGapPanel(
        None, f"nere3997_{gap_len}_{kind}", str(days[0].date()), str(days[-1].date()),
        use_dynamic_pool=True, stock_pools_by_period=pools,
        dynamic_pool_mode="factor", data_bindings={}, pit_enabled=False,
    )
    gate = verify_factor_causality(factor, use_cache=False, causal_gate_window_years="full")
    assert (gate.causal_passed, gate.failure_reason) == (expect_reason is None, expect_reason), gate


@pytest.mark.parametrize("periods", [22, 7])
@pytest.mark.parametrize("fallback", [True, False])
def test_reentry_allows_fixed_calendar_lags(periods, fallback):
    """NERE-3997 R1 P0-1 & R2 P0 (I4): fixed calendar lags pass on full and end-of-panel windows."""
    days = pd.bdate_range("2024-01-02", periods=periods)
    raw = pd.DataFrame(
        [(d, s, float(10 + i + 30 * (s == "B"))) for i, d in enumerate(days) for s in "AB"],
        columns=["date", "code", "close"],
    )
    pools = {str(days[i].date()): list(p) for i, p in [(0, "AB"), (5, "B"), (6, "AB")]}

    class Panel(FactorBase):
        CAUSAL_VECTORIZED = True

        def _get_raw_data_for_factor(self):
            return raw.copy()

        def calculate_factor(self, data):
            x = data.pivot(index="date", columns="code", values="close").sort_index()
            inside = self._filter_data_by_pools(data)
            masked = inside.pivot(index="date", columns="code", values="close").reindex_like(x)
            p, q = masked.shift(1), masked.shift(3)
            avg = (p.fillna(0) + q.fillna(0)) / (p.notna().astype(int) + q.notna())
            return x.shift(2) + (p.fillna(q) if fallback else avg)

    factor = Panel(
        None, "calendar", str(days[0].date()), str(days[-1].date()),
        use_dynamic_pool=True, stock_pools_by_period=pools,
        dynamic_pool_mode="factor", data_bindings={}, pit_enabled=False,
    )
    assert verify_factor_causality(factor, use_cache=False, causal_gate_window_years="full").causal_passed is True


def test_reentry_rejects_mixed_compressed_rolling_ratio():
    """NERE-3997 R1 P0-2 (I4): full-calendar rolling(20) mixed with nonlinear x/inside.rolling(3) is rejected."""
    days = pd.bdate_range("2024-01-02", periods=22)
    raw = pd.DataFrame(
        [(d, s, float(10 + i + 30 * (s == "B"))) for i, d in enumerate(days) for s in "AB"],
        columns=["date", "code", "close"],
    )
    pools = {str(days[i].date()): list(p) for i, p in [(0, "AB"), (5, "B"), (6, "AB")]}

    class Panel(FactorBase):
        CAUSAL_VECTORIZED = True

        def _get_raw_data_for_factor(self):
            return raw.copy()

        def calculate_factor(self, data):
            x = data.pivot(index="date", columns="code", values="close").sort_index()
            inside = self._filter_data_by_pools(data)
            inside["ma"] = inside.groupby("code").close.transform(lambda s: s.rolling(3).mean())
            ma = inside.pivot(index="date", columns="code", values="ma")
            return x.rolling(20, min_periods=1).mean() + x.div(ma)

    factor = Panel(
        None, "mixed", str(days[0].date()), str(days[-1].date()),
        use_dynamic_pool=True, stock_pools_by_period=pools,
        dynamic_pool_mode="factor", data_bindings={}, pit_enabled=False,
    )
    gate = verify_factor_causality(factor, use_cache=False, causal_gate_window_years="full")
    assert (gate.causal_passed, gate.failure_reason) == (False, "dynamic_pool_reentry_mismatch")



