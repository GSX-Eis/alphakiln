"""Causal gate cache invalidation, Option A deterministic routing, and prefix coverage tests."""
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


def test_causal_gate_cache_hit_and_source_helper_invalidation_ce1_ce2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CE-1/CE-2/B1 (I1): hits on reload, blocks stale helper/FactorLoader edits, invalidates on reload."""
    cold_runs, env = _track_cold_gates(monkeypatch), _setup_managed_gate(tmp_path)
    cdir, hmod = env[3], f"local_helper_ce2_{abs(hash(str(tmp_path)))}"
    hpy, fpy = tmp_path / f"{hmod}.py", tmp_path / "cached_ratio_factor.py"
    ok_h = "WIN_LEN = 2\ndef compute_sig(c): return c / c.rolling(WIN_LEN, min_periods=1).mean()\n"
    hpy.write_text(ok_h, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    ok_line = f"        return compute_sig({_PIV}) + 0.0 * WIN_LEN"
    body = _factor_src(ok_line, imports=f"from {hmod} import WIN_LEN, compute_sig", cols="['close', 'volume']")
    try:
        g1, _ = _gate_call((fpy, body), "ce12", env)
        g2, f2 = _gate_call((fpy, body), "ce12", env)
        assert g1.ok and g1.price_scale_invariant and f2._causal_gate_price_scale_invariant is True
        assert cold_runs[0] == 1 and len(list((cdir / "causal_gate_v2").glob("*.json"))) == 1
        assert g2.semantic_summary() == g1.semantic_summary()
        hpy.write_text("WIN_LEN = 2\ndef compute_sig(c): return c.shift(-1)\n", encoding="utf-8")
        _gate_call((fpy, body), "ce12", env)
        _reload_clean(tmp_path, hmod)
        g3, _ = _gate_call((fpy, body), "ce12", env)
        assert cold_runs[0] == 3 and not g3.ok and g3.failure_reason == "lookahead_truncation_mismatch"
        hpy.write_text(ok_h, encoding="utf-8")
        _reload_clean(tmp_path, hmod)
        stale_cls, _ = _write_and_load_factor(fpy, body)
        fpy.write_text(body.replace(ok_line, f"        return {_PIV}.shift(-1)"), encoding="utf-8")
        assert _gate_call(stale_cls, "ce12", env)[0].ok and cold_runs[0] == 4
        g4, _ = _gate_call((fpy, fpy.read_text(encoding="utf-8")), "ce12", env)
        assert cold_runs[0] == 5 and not g4.ok and g4.failure_reason == "lookahead_truncation_mismatch"
    finally:
        sys.modules.pop(hmod, None)


def test_causal_gate_cache_stale_class_constant_b1(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """B1 (I1): stale loaded class with old class constant LEAD=0 must not pollute LEAD=1 cache key."""
    _track_cold_gates(monkeypatch)
    env = _setup_managed_gate(tmp_path)
    p, body = tmp_path / "cc.py", _factor_src(f"        return {_PIV}.shift(-self.LEAD)", extra="LEAD = 0")
    old, _ = _write_and_load_factor(p, body)
    assert _gate_call(old, "cc", env)[0].ok
    new, _ = _write_and_load_factor(p, body.replace("LEAD = 0", "LEAD = 1"))
    assert _gate_call(old, "cc", env)[0].ok and len(list((env[3] / "causal_gate_v2").glob("*.json"))) == 1
    cold, warm = _gate_call(new, "cc", env, use_cache=False)[0], _gate_call(new, "cc", env)[0]
    assert not cold.ok and not warm.ok and warm.semantic_summary() == cold.semantic_summary()


@pytest.mark.parametrize("variant", ["default_arg", "closure", "dict_cfg", "wrapper_outer", "numba_py_func"])
def test_causal_gate_cache_live_callable_and_helper_variants_b1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, variant: str,
) -> None:
    """B1 (I1): default args, closures, dict globals, @wraps wrappers, and Numba py_func dispatchers."""
    cold_runs, env = _track_cold_gates(monkeypatch), _setup_managed_gate(tmp_path)
    hp, fp, hmod = tmp_path / f"b1_{variant}_{abs(hash(str(tmp_path)))}.py", tmp_path / "hf.py", ""
    hmod = hp.stem
    base_helper = (
        "import functools\nCFG = {'lead': 0}\n_CLOS = (lambda n: lambda c: c.shift(-n) if n else c)(0)\n"
        "class _NB:\n    def __init__(self, f): self.py_func, self.targetoptions = f, {'nopython': True}\n"
        "def _dec(fn):\n    @functools.wraps(fn)\n    def _in(*a, **kw): return fn(*a, **kw)\n    return _in\n"
        "@_dec\ndef sig_def(c, lead=0): return c.shift(-lead) if lead else c\n"
        "def _kern(c): return c\nJIT = _NB(_kern)\n"
        "def sig_all(c): return _CLOS(sig_def(JIT.py_func(c))) if CFG['lead'] == 0 else c.shift(-CFG['lead'])\n")
    hp.write_text(base_helper, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    fbody = _factor_src(f"        return sig_all({_PIV})", imports=f"from {hmod} import sig_all")
    repls = {"default_arg": ("lead=0):", "lead=1):"), "closure": ("(0)", "(1)"),
             "dict_cfg": ("{'lead': 0}", "{'lead': 1}"),
             "wrapper_outer": ("return fn(*a, **kw)", "return fn(*a, **kw).shift(-1)"),
             "numba_py_func": ("def _kern(c): return c", "def _kern(c): return c.shift(-1)")}
    try:
        assert _gate_call((fp, fbody), "hf", env)[0].ok and cold_runs[0] == 1
        hp.write_text(base_helper.replace(*repls[variant]), encoding="utf-8")
        _gate_call((fp, fbody), "hf", env)
        _reload_clean(tmp_path, hmod)
        assert not _gate_call((fp, fbody), "hf", env)[0].ok and cold_runs[0] == 3
    finally:
        sys.modules.pop(hmod, None)


@pytest.mark.parametrize("mutation", [
    "end_date", "stock_pool", "duckdb_row", "seed", "pit_enabled",
    "factor_contract", "instance_attr", "instance_attr_slots", "n_truncations",
])
def test_causal_gate_cache_contract_and_data_invalidation_ce3(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str,
) -> None:
    """CE-3/B2 (I1): contract, pool, date, DB row, seed, PIT, and regular/__slots__ attr mutations miss."""
    from utils.contracts.factor_contract import FactorContract
    from utils.db_transactions import import_transaction
    cold_runs, env = _track_cold_gates(monkeypatch), _setup_managed_gate(tmp_path, n_stocks=3)
    stocks, db_path = env[1], env[2]
    sdecl = "__slots__ = ('win',)\n    " if mutation == "instance_attr_slots" else ""
    extra = (f"{sdecl}FACTOR_CONTRACT = FactorContract(lookback_sessions=3)\n    def __init__(self, *a, win=2, **kw):\n"
             "        super().__init__(*a, **kw)\n        self.win = win")
    cls, _ = _write_and_load_factor(tmp_path / "contract_factor.py", _factor_src(
        f"        c = {_PIV}\n        return c / c.rolling(self.win, min_periods=1).mean()",
        imports="from utils.contracts.factor_contract import FactorContract", extra=extra))
    assert _gate_call(cls, "ce3", env, stock_pool=stocks[:2], end_i=-2)[0].ok and cold_runs[0] == 1
    if mutation == "duckdb_row":
        with duckdb.connect(str(db_path)) as conn, import_transaction(conn):
            conn.execute("UPDATE price_data_daily SET close = close * 1.1 WHERE stock_code = '000001.XSHE'")
    elif mutation == "factor_contract":
        cls.FACTOR_CONTRACT = FactorContract(lookback_sessions=4)
    kw = {"end_i": -1 if mutation == "end_date" else -2, "n_trunc": 3 if mutation == "n_truncations" else 2,
          "seed": 99 if mutation == "seed" else 42, **({"pit_enabled": False} if mutation == "pit_enabled" else {}),
          **({"win": 3} if mutation in ("instance_attr", "instance_attr_slots") else {}),
          "stock_pool": stocks if mutation == "stock_pool" else stocks[:2]}
    assert _gate_call(cls, "ce3", env, **kw)[0].ok and cold_runs[0] == 2


@pytest.mark.parametrize("case", [
    "no_cache_dir", "use_cache_false", "dynamic_exec", "no_db_revision",
    "unserializable_attr", "corrupt_json", "legacy_v1_payload",
])
def test_causal_gate_cache_fail_closed_skip_and_corruption_ce4(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str,
) -> None:
    """CE-4 (I1): missing revision/source, unserializable attrs, or corrupt/v1 cache files fail closed."""
    cold_runs, env = _track_cold_gates(monkeypatch), _setup_managed_gate(tmp_path, n_dates=8)
    dates, stocks, db_path, cache_dir = env
    body = _factor_src()
    cls, _ = _write_and_load_factor(tmp_path / "fc_factor.py", body)
    if case == "dynamic_exec":
        ns: dict[str, object] = {"FactorBase": FactorBase, "pd": pd}
        exec(body.replace("import pandas as pd\nfrom utils.factor_base import FactorBase\n", ""), ns)
        assert _gate_call(ns["F"], "exec", env)[0].ok and not (cache_dir / "causal_gate_v2").exists()
        return
    if case == "no_db_revision":
        cols = ["code", "date", "close", "factor"]
        rows = [(s, d, 10.0 + i + j, 1.0) for j, s in enumerate(stocks) for i, d in enumerate(dates)]
        mem = type("_M", (cls,), {"_get_raw_data_for_factor": lambda s: pd.DataFrame(rows, columns=cols)})
        assert _gate_call(mem, "mem", env, with_db=False, data_bindings={})[0].ok
    elif case in ("corrupt_json", "legacy_v1_payload"):
        assert _gate_call(cls, "fc", env)[0].ok and cold_runs[0] == 1
        target = next((cache_dir / "causal_gate_v2").glob("*.json"))
        old_pl = json.loads(target.read_text(encoding="utf-8"))
        v1 = {**old_pl, "gate_result": {**old_pl["gate_result"], "schema_version": "causal_fast_path_gate.v1"}}
        target.write_text("{bad" if case == "corrupt_json" else json.dumps(v1), encoding="utf-8")
        assert _gate_call(cls, "fc", env)[0].ok and cold_runs[0] == 2
        return
    else:
        fac = cls(None, "fc", str(dates[0].date()), str(dates[-1].date()), stock_pool=stocks, duckdb_path=str(db_path),
                  cache_dir=(None if case == "no_cache_dir" else str(cache_dir)), pit_enabled=True)
        if case == "unserializable_attr":
            fac.custom_closure = lambda x: x
        assert _vc(fac, use_cache=(case != "use_cache_false")).ok
        fac.close()
    assert not (cache_dir / "causal_gate_v2").exists()


def test_causal_gate_cache_unversioned_memory_catalog_b3(tmp_path: Path) -> None:
    """B3 (I1): attached managed aux DB must not mask an unversioned :memory: main catalog."""
    from market_db_samples import declare_market_db
    dates, stocks, aux, _ = _setup_managed_gate(tmp_path)
    src = _factor_src(f"        c = {_PIV}\n        return c.shift(-1) if c.iloc[0, 0] > 20 else c")
    cls, _ = _write_and_load_factor(tmp_path / "mem_f.py", src)
    with duckdb.connect(":memory:") as conn:
        declare_market_db(conn, "cn_equity")
        conn.execute("CREATE TABLE price_data_daily(date DATE, stock_code VARCHAR, close DOUBLE, factor DOUBLE)")
        rows = [(d.date(), s, 10 + i + j, 1.0) for j, s in enumerate(stocks) for i, d in enumerate(dates)]
        conn.executemany("INSERT INTO price_data_daily VALUES (?,?,?,?)", rows)
        conn.execute(f"ATTACH '{aux}' AS auxiliary")
        for bad in (False, True):
            if bad:
                conn.execute("UPDATE price_data_daily SET close = close + 100")
            fac = cls(conn, "b3", str(dates[0].date()), str(dates[-1].date()), stock_pool=stocks,
                      cache_dir=str(tmp_path / "c"), pit_enabled=False)
            assert _vc(fac).ok is (not bad) and not fac.close()
        assert not list((tmp_path / "c" / "causal_gate_v2").glob("*.json"))


@pytest.mark.parametrize("corrupt_field", [None, "price_scale_invariant", "verified_prepared_chunk_sizes"])
def test_causal_gate_cache_hit_preserves_one_pass_chunk_spec_and_fallback_ce5(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, corrupt_field: str | None,
) -> None:
    """CE-5/B4 (I5): hit preserves psi/chunks/fallback; missing any recovery field invalidates fail-closed."""
    cold_runs, env = _track_cold_gates(monkeypatch), _setup_managed_gate(tmp_path, n_stocks=4)
    cache_dir = env[3]
    extra = (
        "def _prep(self, d):\n        o = d.sort_values(['code', 'date'])\n        return o[['date', 'code']].assign("
        "sig=o.groupby('code', sort=False)['close'].pct_change(fill_method=None))\n"
        "    def _calc(self, p): return p.pivot(index='date', columns='code', values='sig').sort_index()\n"
        "    def _get_prepared_stock_chunk_spec(self): return (self._prep, self._calc, 'ce5_chunk', 0)")
    cls, _ = _write_and_load_factor(
        tmp_path / "chunk_one_pass_factor.py",
        _factor_src(f"        return {_PIV}.pct_change(fill_method=None)", extra=extra, cols="['close', 'volume']"))
    g1, f1 = _gate_call(cls, "ce5", env, chunk_size=1, close=False)
    assert g1.ok and g1.price_scale_invariant is True and cold_runs[0] == 1
    assert f1._verified_prepared_chunk_sizes == frozenset({1, 2})
    cold_vals = f1.get_factor_values(force_recalculate=True)
    f1.close()
    if corrupt_field is not None:
        t = next((cache_dir / "causal_gate_v2").glob("*.json"))
        pl = json.loads(t.read_text(encoding="utf-8"))
        del (pl["gate_result"] if corrupt_field == "price_scale_invariant" else pl)[corrupt_field]
        t.write_text(json.dumps(pl), encoding="utf-8")
    g2, f2 = _gate_call(cls, "ce5", env, chunk_size=1, close=False)
    assert cold_runs[0] == (1 if corrupt_field is None else 2) and g2.semantic_summary() == g1.semantic_summary()
    assert f2._causal_gate_passed and f2._causal_gate_price_scale_invariant
    assert f2._verified_prepared_chunk_sizes == frozenset({1, 2})
    calls, orig = [0], f2.calculate_factor
    f2.calculate_factor = lambda d: (calls.__setitem__(0, calls[0] + 1) or orig(d))
    warm_vals = f2.get_factor_values(force_recalculate=True)
    assert calls[0] == 1 and f2.last_performance_metrics["pit_execution_mode"] == "one_pass"
    pd.testing.assert_frame_equal(warm_vals, cold_vals)
    pd.testing.assert_frame_equal(
        f2.get_factor_values_unfiltered_chunked(1).sort_index(axis=1), cold_vals.sort_index(axis=1))
    assert f2.last_performance_metrics["stock_chunk_mode"] == "ce5_chunk"
    f2.get_factor_values_unfiltered_chunked(3)
    assert f2.last_performance_metrics["stock_chunk_mode"] == "fallback_full"
    f2.close()
    if corrupt_field is not None:
        return
    slot, bgs = _build_dense_declarative_slot(tmp_path / "bar_slot")[0], []
    bar_cls, _ = _write_and_load_factor(tmp_path / "bar_bad.py", _factor_src(
        "        o = data.sort_values(['instrument_id', 'timestamp_utc'])\n"
        "        return o[['timestamp_utc', 'instrument_id']].assign("
        "factor_value=o.groupby('instrument_id', sort=False)['close'].shift(-1).reindex(data.index))"))
    bkw = {"stock_pool": ["BTC-USD", "ETH-USD"], "slot": slot, "data_frequency": "60min",
           "analysis_mode": "time_series", "cache_dir": str(cache_dir)}
    for _ in (0, 1):
        bf = bar_cls(None, "bfb", "2026-01-05", "2026-01-06", **bkw)
        bg = _vc(bf, on_failure="fallback")
        assert bg.ok and bg.status == "failed_fallback" and bf.slot_execution_mode == "pit_replay"
        assert not bf._causal_gate_passed and cold_runs[0] == 2
        bgs.append(bg)
        bf.close()
    assert bgs[1].semantic_summary() == bgs[0].semantic_summary()


def test_causal_gate_cache_helper_inherited_behavior_b1(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """B1 (I1): helper class base-list change Pick(Safe) -> Pick(Leak) must miss/reject after reload."""
    env, hmod = _setup_managed_gate(tmp_path), f"b1_base_{abs(hash(str(tmp_path)))}"
    hp, fp = tmp_path / f"{hmod}.py", tmp_path / "inherit_factor.py"
    src = ("class Safe:\n    @staticmethod\n    def f(c): return c\nclass Leak:\n    @staticmethod\n"
           "    def f(c): return c.shift(-1)\nclass Pick(Safe): pass\n")
    hp.write_text(src, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    body = _factor_src(f"        return h.Pick.f({_PIV})", imports=f"import {hmod} as h")
    try:
        assert _gate_call((fp, body), "inherit", env)[0].ok
        hp.write_text(src.replace("Pick(Safe)", "Pick(Leak)"), encoding="utf-8")
        assert _gate_call((fp, body), "inherit", env)[0].ok
        _reload_clean(tmp_path, hmod)
        w, c = _gate_call((fp, body), "inherit", env)[0], _gate_call((fp, body), "inherit", env, use_cache=False)[0]
        assert not c.ok and not w.ok and w.semantic_summary() == c.semantic_summary()
    finally:
        sys.modules.pop(hmod, None)


@pytest.mark.parametrize("case", ["itemgetter", "wrapped_obj", "two_hop_inherit"])
def test_causal_gate_cache_stateful_callable_and_two_hop_helper_b1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str,
) -> None:
    """B1 (I1): stateful callables fail-closed; cross-module two-hop base change invalidates."""
    env, s = _setup_managed_gate(tmp_path), f"{case}_{abs(hash(str(tmp_path)))}"
    monkeypatch.syspath_prepend(str(tmp_path))
    h1n, h2n = f"b1_h1_{s}", f"b1_h2_{s}"
    h1p, h2p, fp = tmp_path / f"{h1n}.py", tmp_path / f"{h2n}.py", tmp_path / "f2hop.py"
    try:
        if case != "two_hop_inherit":
            h1p.write_text(
                "import operator\nPICK = operator.itemgetter(0)\n" if case == "itemgetter"
                else "class _W:\n    __wrapped__ = staticmethod(lambda c: c)\n    def __call__(self, c): return c\n"
                     "PICK = _W()\n",
                encoding="utf-8")
            assert _gate_call((fp, _factor_src(imports=f"import {h1n}")), "fc_call", env)[0].ok
            assert not (env[3] / "causal_gate_v2").exists()
            return
        h2_src = "K = 0\nclass Safe:\n    @classmethod\n    def f(cls, c): return c.shift(-K) if K else c\n"
        h2p.write_text(h2_src, encoding="utf-8")
        h1p.write_text(f"import {h2n} as b\nclass Pick(b.Safe): pass\n", encoding="utf-8")
        body = _factor_src(f"        return h.Pick.f({_PIV})", imports=f"import {h1n} as h")
        assert _gate_call((fp, body), "hop2", env)[0].ok
        h2p.write_text(h2_src.replace("K = 0", "K = 1"), encoding="utf-8")
        assert _gate_call((fp, body), "hop2", env)[0].ok
        _reload_clean(tmp_path, h2n, h1n)
        w, c = _gate_call((fp, body), "hop2", env)[0], _gate_call((fp, body), "hop2", env, use_cache=False)[0]
        assert not c.ok and not w.ok and w.semantic_summary() == c.semantic_summary()
    finally:
        for n in (h1n, h2n):
            sys.modules.pop(n, None)


@pytest.mark.parametrize("case", ["one_pass_rolling", "windowed_expanding", "override_contract", "opt_out_false"])
def test_factor_contract_window_one_pass_priority_and_opt_out_r1_ce1_ce2_ce5(case: str) -> None:
    """(Option A): FactorContract.lookback_sessions vs explicit pit_window & price_scale_invariant=False opt-out."""
    from utils.contracts.factor_contract import FactorContract

    dates, stocks = pd.bdate_range("2024-01-02", periods=25), ["000001.XSHE", "000002.XSHE"]
    raw = pd.DataFrame([
        (s, d, (20.0 + si + 0.3 * di) / (2.0 if di >= 12 else 1.0), 100.0 * (2.0 if di >= 12 else 1.0), 2.0 if di >= 12 else 1.0)
        for si, s in enumerate(stocks) for di, d in enumerate(dates)
    ], columns=["code", "date", "close", "volume", "factor"])
    calls: list[int] = []

    class _ContractRouteFactor(FactorBase):
        FACTOR_CONTRACT = (
            FactorContract(lookback_sessions=5, price_scale_invariant=True)
            if case in ("one_pass_rolling", "windowed_expanding")
            else (FactorContract(price_scale_invariant=False) if case == "opt_out_false" else None)
        )
        pit_window = 5 if case == "windowed_expanding" else None
        if case == "override_contract":
            def get_factor_contract(self): return FactorContract(lookback_sessions=5, price_scale_invariant=True)
        def _get_raw_data_for_factor(self): return raw.loc[raw["code"].isin(self.all_stocks)].copy()
        def _prep(self, d): return d.copy()
        def _calc(self, d):
            calls.append(len(d))
            c = d.pivot(index="date", columns="code", values="close").sort_index()
            return (c / c.expanding().mean()) if case == "windowed_expanding" else (c / c.rolling(5, min_periods=1).mean())
        if case == "windowed_expanding":
            def _get_prepared_stock_chunk_spec(self): return (self._prep, self._calc, "r1_ce2", 0)
        def calculate_factor(self, data): return self._calc(data)

    fac = _ContractRouteFactor(None, f"r1_{case}", str(dates[0].date()), str(dates[-1].date()), stock_pool=stocks, data_bindings={}, pit_enabled=True, pit_window=(5 if case == "windowed_expanding" else None))
    ref = _ContractRouteFactor(None, f"ref_{case}", str(dates[0].date()), str(dates[-1].date()), stock_pool=stocks, data_bindings={}, pit_enabled=True, pit_window=(5 if case == "windowed_expanding" else None))
    g = verify_factor_causality(fac, n_truncations=2, n_pit_samples=5, seed=42)
    validate_causal_gate_evidence(g.to_dict())
    assert g.ok and g.price_scale_invariant is True
    ref_out = ref.get_factor_values_unfiltered(force_recalculate=True)
    calls.clear()
    out = fac.get_factor_values_unfiltered(force_recalculate=True)
    pd.testing.assert_frame_equal(out, ref_out, rtol=1e-12, atol=1e-12)
    mode = fac.last_performance_metrics["pit_execution_mode"]
    if case in ("one_pass_rolling", "override_contract"):
        assert mode == "one_pass" and len(calls) == 1
    elif case == "windowed_expanding":
        assert mode == "windowed_pit_replay" and fac.last_performance_metrics["effective_pit_window"] == 5
        pd.testing.assert_frame_equal(fac.get_factor_values_unfiltered_chunked(1).sort_index(axis=1), out.sort_index(axis=1), rtol=1e-12, atol=1e-12)
    else:
        assert mode == "same_anchor_pit_replay"


@pytest.mark.parametrize("declared_psi", [None, True])
def test_i7_multi_split_and_bidirectional_scale_catches_threshold_r1_ce6(declared_psi: bool | None) -> None:
    """R1-CE6 (CB-4): catch single-stock 3-segment nominal threshold under default and lying psi=True."""
    from utils.contracts.factor_contract import FactorContract

    dates = pd.bdate_range("2024-01-02", periods=60)
    raw = pd.DataFrame([
        ("000001.XSHE", d, 100.0 / (fv := 10.0 if di < 20 else (2.0 if di < 40 else 1.0)), 100.0 * fv, fv)
        for di, d in enumerate(dates)
    ], columns=["code", "date", "close", "volume", "factor"])

    class _Thresh(FactorBase):
        FACTOR_CONTRACT = FactorContract(price_scale_invariant=declared_psi) if declared_psi is not None else None
        def _get_raw_data_for_factor(self): return raw.copy()
        def calculate_factor(self, data):
            c = data.pivot(index="date", columns="code", values="close").sort_index()
            return (c >= 20.0).astype(float)

    f = _Thresh(None, "ce6", str(dates[0].date()), str(dates[-1].date()), stock_pool=["000001.XSHE"], data_bindings={}, pit_enabled=True)
    g = verify_factor_causality(f, n_truncations=2, n_pit_samples=5, seed=42)
    validate_causal_gate_evidence(g.to_dict())
    assert g.price_scale_invariant is False
    if declared_psi is None:
        assert g.ok and f.get_factor_values_unfiltered(force_recalculate=True).equals(
            _Thresh(None, "ce6_r", str(dates[0].date()), str(dates[-1].date()), stock_pool=["000001.XSHE"], data_bindings={}, pit_enabled=True).get_factor_values_unfiltered(force_recalculate=True)
        )
        assert f.last_performance_metrics["pit_execution_mode"] == "same_anchor_pit_replay"
    else:
        assert not g.ok and g.failure_reason == "lookahead_price_scale_invariant_contract_mismatch"


@pytest.mark.parametrize("factor_val", [2.0, 1.0])
def test_month_end_boundary_priority_catches_periodic_cheat_r1_ce7_and_n2(factor_val: float) -> None:
    """R1-CE7 (CB-5) & N2 (R1-CE8): O(1) month-end priority catches pit_as_of.is_month_end; _finish clears stale attrs."""
    from types import SimpleNamespace
    from utils.contracts.factor_contract import FactorContract

    dates, stocks = pd.bdate_range("2024-01-02", periods=90), ["000001.XSHE", "000002.XSHE"]
    raw = pd.DataFrame([(s, d, 10.0 + si + 0.1 * di, 100.0, factor_val) for si, s in enumerate(stocks) for di, d in enumerate(dates)],
                       columns=["code", "date", "close", "volume", "factor"])
    calls = [0]

    class _MonthEndCheat(FactorBase):
        def _get_raw_data_for_factor(self): return raw.copy()
        def calculate_factor(self, data):
            calls[0] += 1
            c = data.pivot(index="date", columns="code", values="close").sort_index()
            as_of = data.attrs.get("pit_as_of")
            if as_of is not None and pd.Timestamp(as_of).is_month_end:
                return c * data.pivot(index="date", columns="code", values="factor").sort_index()
            return c

    cheat = _MonthEndCheat(None, f"me_{factor_val}", str(dates[0].date()), str(dates[-1].date()), stock_pool=stocks, data_bindings={}, pit_enabled=True)
    g = verify_factor_causality(cheat, n_truncations=2, n_pit_samples=4, seed=42)
    validate_causal_gate_evidence(g.to_dict())
    assert not g.ok and calls[0] <= 20

    class _CleanRolling(FactorBase):
        FACTOR_CONTRACT = FactorContract(lookback_sessions=5, price_scale_invariant=True)
        def _get_raw_data_for_factor(self): return raw.iloc[:50].copy()
        def calculate_factor(self, data):
            c = data.pivot(index="date", columns="code", values="close").sort_index()
            return c / c.rolling(5, min_periods=1).mean()

    inst = _CleanRolling(None, "n2", str(dates[0].date()), str(dates[24].date()), stock_pool=stocks, data_bindings={}, pit_enabled=True)
    assert verify_factor_causality(inst, n_truncations=2, n_pit_samples=4, seed=42).ok
    assert inst._causal_gate_passed is True and inst._causal_gate_price_scale_invariant is True
    assert not hasattr(inst, "_causal_gate_one_pass_window_equivalent")
    inst.slot = SimpleNamespace(bar_feed=SimpleNamespace(has_historical_revision=False), universe=SimpleNamespace(has_historical_revision=False), adjustment_policy=None)
    g_skip = verify_factor_causality(inst, requested_mode="pit_replay")
    assert g_skip.status == "skipped_pit_replay"
    for attr in ("_causal_gate_passed", "_causal_gate_price_scale_invariant"):
        assert getattr(inst, attr, None) is None


@pytest.mark.parametrize("gap_mode", ["drop_rows", "nan_close"])
def test_window_one_pass_preserves_suspension_reentry(gap_mode: str) -> None:
    """(I4): explicit pit_window=5 enforces windowed_pit_replay on suspension re-entry."""
    from utils.contracts.factor_contract import FactorContract
    ds, ss = pd.bdate_range("2024-01-02", periods=60), ["000001.XSHE", "000002.XSHE"]
    raw = pd.DataFrame(
        [(s, d, 10 + i + 0.3 * j, 100.0, 1.0) for i, s in enumerate(ss) for j, d in enumerate(ds) if gap_mode == "nan_close" or not (i == 1 and 5 <= j <= 9)],
        columns=["code", "date", "close", "volume", "factor"],
    )
    if gap_mode == "nan_close":
        raw.loc[(raw.code == ss[1]) & raw.date.isin(ds[5:10]), "close"] = float("nan")
    class _F(FactorBase):
        FACTOR_CONTRACT = FactorContract(lookback_sessions=5, price_scale_invariant=True)
        def _get_raw_data_for_factor(self): return raw.copy()
        def calculate_factor(self, d):
            d = (d.dropna(subset=["close"]) if gap_mode == "nan_close" else d).sort_values(["code", "date"]).copy()
            d["v"] = d.close / d.groupby("code").close.transform(lambda x: x.rolling(5, min_periods=1).mean())
            return d.pivot(index="date", columns="code", values="v")
    make = lambda n: _F(None, n, str(ds[0].date()), str(ds[-1].date()), stock_pool=ss, data_bindings={}, pit_enabled=True, pit_window=5)
    ref = make("ref").get_factor_values_unfiltered(force_recalculate=True)
    f = make("gate")
    g = verify_factor_causality(f, n_truncations=2, n_pit_samples=5, seed=42)
    validate_causal_gate_evidence(g.to_dict())
    assert g.ok and g.price_scale_invariant is True
    pd.testing.assert_frame_equal(f.get_factor_values_unfiltered(force_recalculate=True), ref, rtol=1e-12, atol=1e-12)
    assert f.last_performance_metrics["pit_execution_mode"] == "windowed_pit_replay"


def test_split_signatures_preserve_duplicate_row_labels() -> None:
    """R2-B2: unique business keys with duplicate RangeIndex labels do not crash signature checks."""
    from utils.contracts.factor_contract import FactorContract
    ds, ss = pd.bdate_range("2024-01-02", periods=25), ["000001.XSHE", "000002.XSHE"]
    raw = pd.concat([
        pd.DataFrame([(s, d, (20 + i + 0.3 * j) / (2 if j >= 12 else 1), 100.0, 2.0 if j >= 12 else 1.0) for j, d in enumerate(ds)], columns=["code", "date", "close", "volume", "factor"])
        for i, s in enumerate(ss)
    ])
    assert not raw.index.is_unique and not raw.duplicated(["code", "date"]).any()
    class _F(FactorBase):
        FACTOR_CONTRACT = FactorContract(lookback_sessions=5, price_scale_invariant=True)
        def _get_raw_data_for_factor(self): return raw.copy()
        def calculate_factor(self, d):
            c = d.pivot(index="date", columns="code", values="close")
            return c / c.rolling(5, min_periods=1).mean()
    g = verify_factor_causality(_F(None, "dup", str(ds[0].date()), str(ds[-1].date()), stock_pool=ss, data_bindings={}, pit_enabled=True), n_truncations=2, n_pit_samples=5, seed=42)
    validate_causal_gate_evidence(g.to_dict())
    assert g.ok and g.price_scale_invariant is True


@pytest.mark.parametrize("n", [24, 25, 289, 5000, 24 ** 3])
def test_i7_bounded_bidirectional_codes(n: int) -> None:
    """R2-B3: <=13,824 symbols get unique bidirectional I7 scale codes within 2-3 rounds."""
    from backtest_and_analysis.evaluation.causal_gate import _build_i7_scale_rounds
    ss = [f"S{i:05d}" for i in range(n)]
    rounds, ok = _build_i7_scale_rounds(pd.DataFrame({"code": ss, "close": 10.0}))
    assert ok and 2 <= len(rounds) <= 3
    codes = [tuple(r[s] for r in rounds) for s in ss]
    assert len(set(codes)) == n and all(min(c) < 1 < max(c) for c in codes)


def test_gate_cache_invalidates_on_transitive_infra_helper_edit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R1-CE9/CE10 (CB-2): transitive infra AST closure catches indirect edits and BarSchedule deps."""
    from backtest_and_analysis.evaluation import causal_gate_cache as cgc

    cold, env = _track_cold_gates(monkeypatch), _setup_managed_gate(tmp_path)
    infra = tmp_path / "rvinfra"
    infra.mkdir()
    (infra / "__init__.py").write_text("", encoding="utf-8")
    real = cgc._is_repo_infra_file
    monkeypatch.setattr(cgc, "_is_repo_infra_file", lambda p: real(p) or p.is_relative_to(infra.resolve()))
    (infra / "b.py").write_text("def core(c): return c / c.rolling(3, min_periods=1).mean()\n", encoding="utf-8")
    (infra / "a.py").write_text(
        "import threading\nfrom rvinfra.b import core\n_LOCK = threading.RLock()\ndef feat(c): return core(c)\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    body = _factor_src(
        f"        _ = BarSchedule\n        return feat({_PIV})",
        imports="from rvinfra.a import feat\nfrom utils.time_axis.schedule import BarSchedule",
        cols="['close', 'volume']",
    )
    fpy = tmp_path / "rv_factor.py"
    try:
        g1, f1 = _gate_call((fpy, body), "rv", env, close=False)
        try:
            assert g1.ok and cold[0] == 1
            sources, _ = cgc._collect_factor_sources(f1)
            assert "utils/time_axis/frequency.py" in sources["helpers"]
            assert "utils/session_calendar.py" in sources["helpers"]
            assert "utils/data_revision.py" in sources["core"]["repo_infra_closure"]
        finally:
            f1.close()
        g_warm, _ = _gate_call((fpy, body), "rv", env)
        assert g_warm.ok and cold[0] == 1
        (infra / "b.py").write_text("def core(c): return c.shift(-1)\n", encoding="utf-8")
        _reload_clean(infra, "rvinfra.b", "rvinfra.a")
        g2, _ = _gate_call((fpy, body), "rv", env)
        assert cold[0] == 2 and not g2.ok and g2.failure_reason == "lookahead_truncation_mismatch"
    finally:
        for m in ("rvinfra", "rvinfra.a", "rvinfra.b"):
            sys.modules.pop(m, None)


@pytest.mark.parametrize("mode", ["db_and_unmanaged_parquet", "pure_parquet_with_source_revision"])
def test_causal_gate_cache_rejects_unmanaged_parquet_even_with_db_conn(tmp_path: Path, mode: str) -> None:
    """R1-CE11 (CB-3): unmanaged parquet never reuses gate cache via conn/source_revision fallback."""
    from backtest_and_analysis.evaluation.causal_gate_cache import build_causal_gate_cache_key
    from backtest_and_analysis.factor_loader import FactorLoader
    from utils.data_revision import advance_revision

    dates, stocks = pd.bdate_range("2024-01-02", periods=8), ["000001.XSHE", "000002.XSHE"]
    raw = pd.DataFrame(
        [(s, d, 20.0 + si + 0.3 * di, 100.0, 1.0) for si, s in enumerate(stocks) for di, d in enumerate(dates)],
        columns=["code", "date", "close", "volume", "factor"],
    )
    db_path, pq_dir, cdir = tmp_path / "m.duckdb", tmp_path / "unmanaged_pq", tmp_path / "cache"
    pq_dir.mkdir()
    raw.to_parquet(pq_dir / "prices.parquet")
    fpy = tmp_path / "pq_f.py"
    fpy.write_text(
        "import pandas as pd\nfrom utils.factor_base import FactorBase\nclass PqF(FactorBase):\n"
        "    CAUSAL_VECTORIZED = True\n"
        "    def _get_raw_data_for_factor(self): return pd.read_parquet(self.parquet_dir + '/prices.parquet')\n"
        "    def calculate_factor(self, d):\n        c = d.pivot(index='date', columns='code', values='close').sort_index()\n"
        "        return c / c.rolling(3, min_periods=1).mean()\n",
        encoding="utf-8",
    )
    cls = FactorLoader.load_factor_class_from_file(str(fpy))[0]
    key_kw = dict(
        schema_version="causal_fast_path_gate.v2", requested_mode="auto", candidate_mode="vectorized",
        n_truncations=2, n_pit_samples=4, seed=42, rtol=1e-10, atol=1e-12, on_failure="reject",
        chunk_size=None, has_pit_fallback=False, has_rev=True, rev_reason="test",
    )
    if mode == "db_and_unmanaged_parquet":
        with duckdb.connect(str(db_path)) as c:
            c.execute("CREATE TABLE price_data AS SELECT * FROM raw")
            advance_revision(c)
        with duckdb.connect(str(db_path), read_only=True) as ro:
            fac = cls(
                ro, "pq", str(dates[0].date()), str(dates[-1].date()), stock_pool=stocks, cache_dir=str(cdir),
                duckdb_path=str(db_path), parquet_dir=str(pq_dir), source_policy="duckdb_then_parquet_on_empty",
                data_bindings={}, pit_enabled=True,
            )
            try:
                assert fac._duckdb_adapter.cache_revision() is None
                assert build_causal_gate_cache_key(fac, **key_kw) is None
                assert _vc(fac).ok and not (cdir / "causal_gate_v2").exists()
            finally:
                fac.close()
    else:
        fac = cls(
            None, "pq_rev", str(dates[0].date()), str(dates[-1].date()), stock_pool=stocks, cache_dir=str(cdir),
            parquet_dir=str(pq_dir), source_revision="v1", data_bindings={}, pit_enabled=True,
        )
        try:
            assert fac._duckdb_adapter.cache_revision() is None
            assert build_causal_gate_cache_key(fac, **key_kw) is None
            assert _vc(fac).ok and not (cdir / "causal_gate_v2").exists()
        finally:
            fac.close()


@pytest.mark.parametrize("kind", ["rolling", "rolling_override", "expanding_one_pass", "expanding_pit_window"])
def test_causal_gate_cache_preserves_deterministic_routing_r1_ce12(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str,
) -> None:
    """(Option A / I5): cold/warm gate cache hit preserves deterministic one_pass vs pit_window routing."""
    cold, env = _track_cold_gates(monkeypatch), _setup_managed_gate(tmp_path, n_dates=25)
    cdir = env[3]
    is_exp = kind.startswith("expanding")
    is_win = kind == "expanding_pit_window"
    extra = (
        "def get_factor_contract(self): return FactorContract(lookback_sessions=5, price_scale_invariant=True)"
        if kind == "rolling_override"
        else "FACTOR_CONTRACT = FactorContract(lookback_sessions=5, price_scale_invariant=True)"
    )
    expr = f"c / c.{'expanding()' if is_exp else 'rolling(5, min_periods=1)'}.mean()"
    body = _factor_src(
        f"        c = {_PIV}\n        return {expr}",
        imports="from utils.contracts.factor_contract import FactorContract",
        extra=extra, cols="['close', 'volume']",
    )
    fpy = tmp_path / f"win_{kind}.py"
    kw = {"pit_window": 5} if is_win else {}
    g1, f1 = _gate_call((fpy, body), f"ce12_{kind}", env, close=False, **kw)
    f1.close()
    g2, f2 = _gate_call((fpy, body), f"ce12_{kind}", env, close=False, **kw)
    try:
        assert cold[0] == 1 and g1.semantic_summary() == g2.semantic_summary()
        assert not hasattr(f2, "_causal_gate_one_pass_window_equivalent")
        calls, orig = [0], f2.calculate_factor
        f2.calculate_factor = lambda d: (calls.__setitem__(0, calls[0] + 1) or orig(d))
        f2.get_factor_values_unfiltered(force_recalculate=True)
        mode = f2.last_performance_metrics["pit_execution_mode"]
        if is_win:
            assert mode == "windowed_pit_replay"
        else:
            assert mode == "one_pass" and calls[0] == 1
    finally:
        f2.close()
    target = next((cdir / "causal_gate_v2").glob("*.json"))
    pl = json.loads(target.read_text(encoding="utf-8"))
    pl["gate_result"]["one_pass_window_equivalent"] = True
    target.write_text(json.dumps(pl), encoding="utf-8")
    g3, _ = _gate_call((fpy, body), f"ce12_{kind}", env, **kw)
    assert cold[0] == 2 and g3.price_scale_invariant is True


@pytest.mark.parametrize("case", ["cross_repo_dir", "single_read_bytes_ast"])
def test_infra_closure_crosses_repo_and_parses_hashed_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str,
) -> None:
    """R2-B1/B2 (CB-2): follow all in-repo successors and parse exact hashed bytes."""
    from backtest_and_analysis.evaluation import causal_gate_cache as cgc

    monkeypatch.setattr(cgc, "_REPO_ROOT", tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    if case == "cross_repo_dir":
        a, b = tmp_path / "utils/a.py", tmp_path / "factors/b.py"
        a.parent.mkdir()
        b.parent.mkdir()
        a.write_text("from factors.b import feature\n", encoding="utf-8")
        b.write_text("def feature(c): return c\n", encoding="utf-8")
        before = cgc._collect_repo_infra_closure([a])
        b.write_text("def feature(c): return c + 1\n", encoding="utf-8")
        after = cgc._collect_repo_infra_closure([a])
        assert "factors/b.py" in before and before["factors/b.py"] != after["factors/b.py"]
    else:
        a, b = tmp_path / "utils/a.py", tmp_path / "utils/b.py"
        a.parent.mkdir()
        a.write_text("from .b import x\n", encoding="utf-8")
        b.write_text("x=1\n", encoding="utf-8")
        read_text = Path.read_text
        with monkeypatch.context() as m:
            m.setattr(Path, "read_text", lambda self, *args, **kw: "x=0\n" if self == a else read_text(self, *args, **kw))
            cgc._collect_repo_infra_closure([a])
        before = cgc._collect_repo_infra_closure([a])
        b.write_text("x=2\n", encoding="utf-8")
        after = cgc._collect_repo_infra_closure([a])
        assert "utils/b.py" in before and before["utils/b.py"] != after["utils/b.py"]


def _setup_r2_25d_db(
    tmp_path: Path, *, mutate_future: bool = False, name: str = "r2_25d.duckdb",
) -> tuple[pd.DatetimeIndex, list[str], Path, Path]:
    from market_db_samples import declare_market_db
    from utils.db_transactions import import_transaction

    dates = pd.bdate_range("2024-01-02", periods=25)
    stocks = ["000001.XSHE", "000002.XSHE"]
    closes = [20.0] + [10.0] * 10 + [21.0] * 5 + [10.0] * 5 + [22.0] * 4
    db_path, cdir = tmp_path / name, tmp_path / "cache"
    rows = [
        (
            d.date(),
            s,
            (closes[di] * (si + 1)) * (3.7 if (mutate_future and di >= 11) else 1.0),
            100.0 * (1.0 / 3.7 if (mutate_future and di >= 11) else 1.0),
            3.0 if (mutate_future and di >= 11) else 1.0,
        )
        for si, s in enumerate(stocks)
        for di, d in enumerate(dates)
    ]
    with duckdb.connect(str(db_path)) as conn, import_transaction(conn):
        declare_market_db(conn, "cn_equity")
        conn.execute("CREATE TABLE price_data_daily (date DATE, stock_code VARCHAR, close DOUBLE, volume DOUBLE, factor DOUBLE)")
        conn.executemany("INSERT INTO price_data_daily VALUES (?, ?, ?, ?, ?)", rows)
    return dates, stocks, db_path, cdir


@pytest.mark.parametrize("route_case", ["contract_one_pass", "pit_window_only", "pit_window_with_contract"])
def test_option_a_expanding_deterministic_routing_and_three_way_parity_ce1_ce2(
    tmp_path: Path, route_case: str,
) -> None:
    """A-CE1/A-CE2 (I1/I7): deterministic one_pass vs pit_window(5) across 11d/25d, future perturbation, and 3-way parity."""
    dates, stocks, db_path, cdir = _setup_r2_25d_db(tmp_path)
    _, _, db_mut, _ = _setup_r2_25d_db(tmp_path, mutate_future=True, name="r2_25d_mut.duckdb")

    contract_line = (
        ""
        if route_case == "pit_window_only"
        else "FACTOR_CONTRACT = FactorContract(lookback_sessions=5, price_scale_invariant=True)"
    )
    exp_cls, _ = _write_and_load_factor(
        tmp_path / f"exp_max_{route_case}.py",
        _factor_src(
            f"        c = {_PIV}\n        return c / c.expanding().max()",
            imports="from utils.contracts.factor_contract import FactorContract",
            extra=f"{contract_line}\n    def _get_cache_inputs(self): return {{'route': {route_case!r}}}",
            cols="['close', 'volume']",
        ),
    )

    class _RefOracle(FactorBase):
        def _get_raw_data_for_factor(self):
            return self._fetch_raw_data(["close", "volume"], table_name="price_data")
        def calculate_factor(self, data):
            c = data.pivot(index="date", columns="code", values="close").sort_index()
            return c / c.expanding().max()

    pw = None if route_case == "contract_one_pass" else 5
    exp_mode = "one_pass" if pw is None else "windowed_pit_replay"
    exp_day6 = 0.5 if pw is None else 1.0

    def _run(cls, end_idx: int, dbp: Path, *, gate: bool, pit_win: int | None, cache: Path | None = None):
        fac = cls(
            None, f"r2_{route_case}", str(dates[0].date()), str(dates[end_idx].date()),
            stock_pool=stocks, duckdb_path=str(dbp), cache_dir=(str(cache) if cache else None),
            pit_enabled=True, pit_window=pit_win,
        )
        try:
            if gate:
                g = verify_factor_causality(fac, n_truncations=2, n_pit_samples=4, seed=42, use_cache=bool(cache))
                assert g.ok and g.price_scale_invariant is True
            out = (
                fac.get_factor_values(force_recalculate=False)
                if cache is not None
                else fac.get_factor_values_unfiltered(force_recalculate=True)
            )
            return out, dict(fac.last_performance_metrics)
        finally:
            fac.close()

    short_out, short_m = _run(exp_cls, 10, db_path, gate=True, pit_win=pw)
    full_cold, cold_m = _run(exp_cls, 24, db_path, gate=True, pit_win=pw, cache=cdir)
    assert len(list((cdir / "causal_gate_v2").glob("*.json"))) == 1
    full_warm, warm_m = _run(exp_cls, 24, db_path, gate=True, pit_win=pw, cache=cdir)
    mut_full, mut_m = _run(exp_cls, 24, db_mut, gate=True, pit_win=pw)
    ref_out, ref_m = _run(_RefOracle, 24, db_path, gate=False, pit_win=pw)

    assert short_m["pit_execution_mode"] == cold_m["pit_execution_mode"] == warm_m["pit_execution_mode"] == mut_m["pit_execution_mode"] == exp_mode
    assert cold_m["slot_cache_hit"] is False and warm_m["slot_cache_hit"] is True
    assert ref_m["pit_execution_mode"] == ("pit_replay" if pw is None else "windowed_pit_replay")
    assert (short_out.loc[dates[5]] == exp_day6).all() and (full_cold.loc[dates[5]] == exp_day6).all()
    pd.testing.assert_frame_equal(short_out, full_cold.loc[short_out.index], rtol=1e-12, atol=1e-12)
    pd.testing.assert_frame_equal(mut_full.loc[short_out.index], short_out, rtol=1e-12, atol=1e-12)
    pd.testing.assert_frame_equal(full_cold, full_warm, rtol=1e-12, atol=1e-12)
    pd.testing.assert_frame_equal(full_cold, ref_out, rtol=1e-12, atol=1e-12)


def test_option_a_rolling_i7_four_way_parity_and_opt_out_ce3_ce5(tmp_path: Path) -> None:
    """A-CE3 & A-CE5: rolling(5) I7 4-way parity (1 call) and price_scale_invariant=False opt-out."""
    from utils.contracts.factor_contract import FactorContract

    dates, stocks, db_path, cdir = _setup_r2_25d_db(tmp_path)
    calls = [0]

    class _Roll5(FactorBase):
        FACTOR_CONTRACT = FactorContract(lookback_sessions=5, price_scale_invariant=True)
        def _get_cache_inputs(self):
            return {"case": "ce3_roll5"}
        def _get_raw_data_for_factor(self):
            return self._fetch_raw_data(["close", "volume"], table_name="price_data")
        def calculate_factor(self, data):
            calls[0] += 1
            c = data.pivot(index="date", columns="code", values="close").sort_index()
            return c / c.rolling(5, min_periods=1).mean()

    class _Roll5Ref(_Roll5):
        FACTOR_CONTRACT = None

    class _Roll5OptOut(_Roll5):
        FACTOR_CONTRACT = FactorContract(lookback_sessions=5, price_scale_invariant=False)

    f_op = _Roll5(None, "ce3_op", str(dates[0].date()), str(dates[-1].date()), stock_pool=stocks, duckdb_path=str(db_path), cache_dir=str(cdir), pit_enabled=True)
    f_w = _Roll5(None, "ce3_op", str(dates[0].date()), str(dates[-1].date()), stock_pool=stocks, duckdb_path=str(db_path), cache_dir=str(cdir), pit_enabled=True)
    f_pit = _Roll5Ref(None, "ce3_pit", str(dates[0].date()), str(dates[-1].date()), stock_pool=stocks, duckdb_path=str(db_path), pit_enabled=True)
    f_win = _Roll5Ref(None, "ce3_win", str(dates[0].date()), str(dates[-1].date()), stock_pool=stocks, duckdb_path=str(db_path), pit_enabled=True, pit_window=5)
    f_opt = _Roll5OptOut(None, "ce5_opt", str(dates[0].date()), str(dates[-1].date()), stock_pool=stocks, duckdb_path=str(db_path), pit_enabled=True)
    try:
        assert verify_factor_causality(f_op, n_truncations=2, n_pit_samples=4, seed=42).ok
        calls[0] = 0
        out_cold = f_op.get_factor_values(force_recalculate=False)
        assert f_op.last_performance_metrics["pit_execution_mode"] == "one_pass" and f_op.last_performance_metrics["slot_cache_hit"] is False and calls[0] == 1
        assert verify_factor_causality(f_w, n_truncations=2, n_pit_samples=4, seed=42).ok
        calls[0] = 0
        out_warm = f_w.get_factor_values(force_recalculate=False)
        assert f_w.last_performance_metrics["pit_execution_mode"] == "one_pass" and f_w.last_performance_metrics["slot_cache_hit"] is True and calls[0] == 0
        out_pit = f_pit.get_factor_values_unfiltered(force_recalculate=True)
        out_win = f_win.get_factor_values_unfiltered(force_recalculate=True)
        assert f_pit.last_performance_metrics["pit_execution_mode"] == "pit_replay"
        assert f_win.last_performance_metrics["pit_execution_mode"] == "windowed_pit_replay"
        for ref_df in (out_warm, out_pit, out_win):
            pd.testing.assert_frame_equal(out_cold, ref_df, rtol=1e-12, atol=1e-12)

        g_opt = verify_factor_causality(f_opt, n_truncations=2, n_pit_samples=4, seed=42)
        assert g_opt.ok and g_opt.price_scale_invariant is True
        out_opt = f_opt.get_factor_values_unfiltered(force_recalculate=True)
        assert f_opt.last_performance_metrics["pit_execution_mode"] == "windowed_pit_replay"
        assert f_opt.last_performance_metrics["effective_pit_window"] == 5
        pd.testing.assert_frame_equal(out_opt, out_cold, rtol=1e-12, atol=1e-12)
    finally:
        for obj in (f_op, f_w, f_pit, f_win, f_opt):
            obj.close()


@pytest.mark.parametrize("case", ["one_pass_contract", "explicit_pit_window"])
def test_option_a_prepared_chunk_spec_dual_entry_parity_ce4(case: str) -> None:
    """A-CE4 (I5): get_factor_values_unfiltered vs chunked(1) have 0 drift in both one_pass & pit_window=2."""
    from utils.contracts.factor_contract import FactorContract

    dates, stocks = pd.bdate_range("2024-01-02", periods=10), ["000001.XSHE", "000002.XSHE"]
    closes = [20.0] + [10.0] * 6 + [21.0] * 3
    raw = pd.DataFrame([
        (s, d, (closes[di] * (si + 1)) / (2.0 if di >= 5 else 1.0), 100.0 * (2.0 if di >= 5 else 1.0), 2.0 if di >= 5 else 1.0)
        for si, s in enumerate(stocks) for di, d in enumerate(dates)
    ], columns=["code", "date", "close", "volume", "factor"])

    class _PreparedExpMax(FactorBase):
        FACTOR_CONTRACT = (
            FactorContract(lookback_sessions=2, price_scale_invariant=True)
            if case == "one_pass_contract"
            else None
        )
        def _get_raw_data_for_factor(self):
            return raw.loc[raw["code"].isin(self.all_stocks)].copy()
        def _prep(self, d):
            return d.copy()
        def _calc(self, d):
            c = d.pivot(index="date", columns="code", values="close").sort_index()
            return c / c.expanding().max()
        def _get_prepared_stock_chunk_spec(self):
            return (self._prep, self._calc, f"ce4_{case}", 0)
        def calculate_factor(self, data):
            return self._calc(data)

    fac = _PreparedExpMax(
        None, f"ce4_{case}", str(dates[0].date()), str(dates[-1].date()),
        stock_pool=stocks, data_bindings={}, pit_enabled=True,
        pit_window=(2 if case == "explicit_pit_window" else None),
    )
    assert verify_factor_causality(fac, n_truncations=2, n_pit_samples=4, seed=42).ok
    direct = fac.get_factor_values_unfiltered(force_recalculate=True).sort_index(axis=1)
    chunked = fac.get_factor_values_unfiltered_chunked(1).sort_index(axis=1)
    pd.testing.assert_frame_equal(direct, chunked, rtol=1e-12, atol=1e-12)
    exp_mode = "one_pass" if case == "one_pass_contract" else "windowed_pit_replay"
    assert fac.last_performance_metrics["stock_chunk_mode"] == f"ce4_{case}"
    assert (direct.loc[dates[3]] == (0.5 if exp_mode == "one_pass" else 1.0)).all()


@pytest.mark.parametrize("case", ["minimum_rows", "target_only", "minimum_rows_pit_window", "target_only_pit_window"])
def test_option_a_fallback_dual_entry_parity(case: str) -> None:
    """Gate 1 R1 (I5): one_pass MIN_REQUIRED_ROWS/target-only fallbacks keep full prefix and match chunked(1)."""
    from utils.contracts.factor_contract import FactorContract

    ds, ss = pd.bdate_range("2024-01-02", periods=11), ["000001.XSHE", "000002.XSHE"]
    raw = pd.DataFrame(
        [(s, d, float(([20] + [10] * 10)[i]) * (j + 1), 100.0, 1.0) for i, d in enumerate(ds) for j, s in enumerate(ss)],
        columns=["code", "date", "close", "volume", "factor"],
    )
    is_pw, base_case = case.endswith("_pit_window"), case.removesuffix("_pit_window")

    class _FallbackParityFactor(FactorBase):
        FACTOR_CONTRACT = FactorContract(lookback_sessions=5, price_scale_invariant=True)
        MIN_REQUIRED_ROWS = 3 if base_case == "minimum_rows" else 0
        def _get_raw_data_for_factor(self): return raw.loc[raw.code.isin(self.all_stocks)].copy()
        def calculate_factor(self, d):
            if len(d) < self.MIN_REQUIRED_ROWS: return pd.DataFrame()
            c = d.pivot(index="date", columns="code", values="close").sort_index()
            out = c / c.expanding().max()
            return out.tail(1) if base_case == "target_only" else out
        def _get_prepared_stock_chunk_spec(self):
            return (lambda d: d.copy(), self.calculate_factor, "probe", self.MIN_REQUIRED_ROWS)

    f = _FallbackParityFactor(
        None, "probe", str(ds[0].date()), str(ds[-1].date()),
        stock_pool=ss, data_bindings={}, pit_enabled=True, pit_window=(5 if is_pw else None),
    )
    try:
        g = verify_factor_causality(f, n_truncations=2, n_pit_samples=4, seed=42, use_cache=False)
        assert g.ok and g.price_scale_invariant is True
        a = f.get_factor_values_unfiltered(force_recalculate=True)
        direct_m = dict(f.last_performance_metrics)
        b = f.get_factor_values_unfiltered_chunked(1)
        exp_mode = "windowed_pit_replay" if is_pw else ("same_anchor_pit_replay" if base_case == "minimum_rows" else "pit_replay")
        assert direct_m["pit_execution_mode"] == exp_mode
        assert ("effective_pit_window" in direct_m) is is_pw
        assert f.last_performance_metrics["stock_chunk_mode"] == "probe"
        assert (a.loc[ds[5]] == (1.0 if is_pw else 0.5)).all()
        pd.testing.assert_frame_equal(a, b)
    finally:
        f.close()


@pytest.fixture(scope="module")
def _managed_gate_env_mod(tmp_path_factory: pytest.TempPathFactory):
    return _setup_managed_gate(tmp_path_factory.mktemp("managed_gate_mod"))


def test_causal_gate_cache_batch_shared_context_hit_ce1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, _managed_gate_env_mod: Any,
) -> None:
    """CE-1 (fast, I1): factor._batch_shared_data does not break causal_gate_v2 cache hit."""
    from utils.batch_shared_data import BatchSharedDataContext

    dates, stocks, db_path, _ = _managed_gate_env_mod
    cdir = tmp_path / "cache"
    cls, _ = _write_and_load_factor(
        tmp_path / "bsd_ce1_factor.py",
        _factor_src(
            f"        return {_PIV}",
            imports="import datetime as dt\nfrom datetime import datetime, timedelta\nimport pandas as pd",
            extra=(
                "REPR_FN = dt.date.__repr__\n"
                "    def __init__(self, *a, **kw):\n"
                "        super().__init__(*a, **kw)\n"
                "        self.cutoff_ts = pd.Timestamp('2024-01-04', tz='UTC')\n"
                "        self._anchor_dt = datetime(2024, 1, 5) + timedelta(days=1)"
            ),
        ),
    )
    cold_runs = _track_cold_gates(monkeypatch)
    shared = BatchSharedDataContext()
    kw = dict(stock_pool=stocks, duckdb_path=str(db_path), cache_dir=str(cdir), pit_enabled=True)
    f1 = cls(None, "ce1_fast", str(dates[0].date()), str(dates[-1].date()), **kw)
    f2 = cls(None, "ce1_fast", str(dates[0].date()), str(dates[-1].date()), **kw)
    try:
        f1._batch_shared_data, f2._batch_shared_data = shared, shared
        g1 = verify_factor_causality(f1, n_truncations=2, n_pit_samples=4, seed=42)
        g2 = verify_factor_causality(f2, n_truncations=2, n_pit_samples=4, seed=42)
        assert g1.ok and g2.ok and cold_runs[0] == 1
        assert len(list((cdir / "causal_gate_v2").glob("*.json"))) == 1
        pd.testing.assert_frame_equal(f1.get_factor_values_unfiltered(), f2.get_factor_values_unfiltered())
    finally:
        f1.close()
        f2.close()


@pytest.mark.slow
@pytest.mark.parametrize("max_workers", [1, 2])
def test_causal_gate_cache_e2e_run_analysis_main_batch_shared_ce1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, max_workers: int,
) -> None:
    """CE-1 (I1, slow E2E): full run_analysis_main._main_impl with batch_shared_data=True hits causal_gate_v2 cache."""
    import numpy as np
    import run_analysis_main as runner
    from calendar_test_support import seed_calendar
    from market_db_samples import declare_market_db
    from utils.db_transactions import import_transaction
    from utils.market_factor import MarketFactorValueStore

    dates, stocks = pd.bdate_range("2024-01-02", periods=16), [f"00000{i}.XSHE" for i in range(1, 7)]
    db_path, cdir, fdir = tmp_path / "ce1.duckdb", tmp_path / "cache", tmp_path / "factors"
    fdir.mkdir()
    rows = [
        (d.date(), s, c * 0.99, c * 1.01, c * 0.98, c, 1000.0 + si * 50.0, c * 1000.0, 0, fv)
        for di, d in enumerate(dates) for si, s in enumerate(stocks)
        for fv in (2.0 if di >= 7 else 1.0,) for c in ((10.0 + si * 1.3 + 0.25 * di + 0.15 * np.sin((di + 1) * (si + 1))) / fv,)
    ]
    px_df = pd.DataFrame(rows, columns=["date", "stock_code", "open", "high", "low", "close", "volume", "money", "paused", "factor"])
    with duckdb.connect(str(db_path)) as conn, import_transaction(conn):
        declare_market_db(conn, "cn_equity")
        seed_calendar(conn, "2024-01-01", "2024-01-31")
        conn.register("_px", px_df)
        conn.execute("CREATE TABLE price_data_daily AS SELECT CAST(date AS DATE) AS date, stock_code, open, high, low, close, volume, money, paused, factor FROM _px")
        conn.execute("CREATE VIEW price_data AS SELECT * FROM price_data_daily")

    log_path = tmp_path / f"calc_calls_{max_workers}.log"
    if max_workers == 1:
        # 1 factor in serial mode exercises the full _main_impl + batch_shared_data path in < 2s.
        factor_src = (
            "import datetime as dt, os\nfrom datetime import datetime, timedelta\n"
            "import pandas as pd\nfrom utils.factor_base import FactorBase\n"
            "def _log_call(name):\n"
            "    if (lp := os.environ.get('CE1_CALC_LOG')):\n"
            "        with open(lp, 'a', encoding='utf-8') as h: h.write(f'{name}\\n')\n"
            "class Ce1TsReprFactor(FactorBase):\n"
            "    CAUSAL_VECTORIZED = True\n    REPR_FN = dt.date.__repr__\n    STR_FN = dt.date.__str__\n"
            "    def __init__(self, *a, **kw):\n"
            "        super().__init__(*a, **kw)\n"
            "        self.cutoff_ts = pd.Timestamp('2024-01-04', tz='UTC')\n"
            "        self._anchor_dt = datetime(2024, 1, 5) + timedelta(days=1)\n"
            "    def _get_raw_data_for_factor(self): return self._fetch_raw_data(['close', 'volume'], table_name='price_data')\n"
            "    def calculate_factor(self, data):\n"
            "        _log_call('F1')\n"
            "        c = data.pivot(index='date', columns='code', values='close').sort_index()\n"
            "        return c / c.rolling(2, min_periods=1).mean()\n"
        )
        expected_fids = ("Ce1TsReprFactor",)
    else:
        factor_src = (
            "import datetime as dt, os\nfrom datetime import datetime, timedelta\n"
            "import pandas as pd\nfrom utils.factor_base import FactorBase\n"
            "def _log_call(name):\n"
            "    if (lp := os.environ.get('CE1_CALC_LOG')):\n"
            "        with open(lp, 'a', encoding='utf-8') as h: h.write(f'{name}\\n')\n"
            "class Ce1TsReprFactor(FactorBase):\n"
            "    CAUSAL_VECTORIZED = True\n    REPR_FN = dt.date.__repr__\n"
            "    def __init__(self, *a, **kw):\n"
            "        super().__init__(*a, **kw)\n        self.cutoff_ts = pd.Timestamp('2024-01-04')\n"
            "    def _get_raw_data_for_factor(self): return self._fetch_raw_data(['close', 'volume'], table_name='price_data')\n"
            "    def calculate_factor(self, data):\n"
            "        _log_call('F1')\n"
            "        c = data.pivot(index='date', columns='code', values='close').sort_index()\n"
            "        return c / c.rolling(2, min_periods=1).mean()\n"
            "class Ce1DatetimeFactor(FactorBase):\n"
            "    CAUSAL_VECTORIZED = True\n    STR_FN = dt.date.__str__\n"
            "    def __init__(self, *a, **kw):\n"
            "        super().__init__(*a, **kw)\n        self.cutoff_ts = pd.Timestamp('2024-01-05', tz='UTC')\n        self._anchor_dt = datetime(2024, 1, 5) + timedelta(days=1)\n"
            "    def _get_raw_data_for_factor(self): return self._fetch_raw_data(['close', 'volume'], table_name='price_data')\n"
            "    def calculate_factor(self, data):\n"
            "        _log_call('F2')\n"
            "        c = data.pivot(index='date', columns='code', values='close').sort_index()\n"
            "        return c.pct_change(fill_method=None)\n"
        )
        expected_fids = ("Ce1TsReprFactor", "Ce1DatetimeFactor")
    (fdir / "ce1_pair.py").write_text(factor_src, encoding="utf-8")
    monkeypatch.setenv("CE1_CALC_LOG", str(log_path))
    monkeypatch.delenv("QUANT_DATA_BINDINGS", raising=False)
    cold_runs = _track_cold_gates(monkeypatch) if max_workers == 1 else None
    base_cfg = {
        "start_date": "2024-01-02", "end_date": str(dates[11].date()), "data_frequency": "daily",
        "duckdb_path": str(db_path), "results_export_parquet": False, "price_table": "price_data",
        "n_quantiles": 2, "ic_periods": [1], "factor_dir": str(fdir), "cache_dir": str(cdir),
        "use_dynamic_pools": False, "code_list": stocks, "use_precomputed_returns": False,
        "max_workers": max_workers, "batch_shared_data": True,
    }
    ex1, ex2 = {}, {}
    out1, out2 = tmp_path / f"res1_{max_workers}.duckdb", tmp_path / f"res2_{max_workers}.duckdb"
    runner._main_impl({**base_cfg, "results_duckdb_path": str(out1)}, execution=ex1)
    assert ex1["completed"] == len(expected_fids) and ex1["failed"] == 0
    cache_files = sorted((cdir / "causal_gate_v2").glob("*.json"))
    assert len(cache_files) == len(expected_fids)
    mtimes1 = {p.name: p.stat().st_mtime_ns for p in cache_files}
    calls_round1 = log_path.read_text(encoding="utf-8").splitlines()
    assert calls_round1.count("F1") >= 4 and (len(expected_fids) == 1 or calls_round1.count("F2") >= 4)

    log_path.write_text("", encoding="utf-8")
    runner._main_impl({**base_cfg, "results_duckdb_path": str(out2)}, execution=ex2)
    assert ex2["completed"] == len(expected_fids) and ex2["failed"] == 0
    assert {p.name: p.stat().st_mtime_ns for p in sorted((cdir / "causal_gate_v2").glob("*.json"))} == mtimes1
    if cold_runs is not None:
        assert cold_runs[0] == len(expected_fids)
    calls_round2 = [ln for ln in log_path.read_text(encoding="utf-8").splitlines() if ln]
    assert calls_round2.count("F1") == 1 and (len(expected_fids) == 1 or calls_round2.count("F2") == 1)
    s1, s2 = MarketFactorValueStore.beside_results_database(out1), MarketFactorValueStore.beside_results_database(out2)
    for fid in expected_fids:
        v1 = s1.read_factor_values(factor_id=fid).sort_values(["instrument_id", "timestamp_utc"]).reset_index(drop=True)
        v2 = s2.read_factor_values(factor_id=fid).sort_values(["instrument_id", "timestamp_utc"]).reset_index(drop=True)
        pd.testing.assert_frame_equal(v1[["instrument_id", "timestamp_utc", "factor_value"]], v2[["instrument_id", "timestamp_utc", "factor_value"]], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("pair_case", ["unit_s_vs_ns", "tz_utc_impl", "nat_and_subclass"])
def test_causal_gate_cache_timestamp_and_datetime_variants_ce2(
    tmp_path: Path, _managed_gate_env_mod: Any, pair_case: str,
) -> None:
    """CE-2 / B1: Timestamp unit/tz/NaT keys differ; datetime subclasses & custom tzinfo fail closed."""
    import datetime as dt
    import zoneinfo
    from backtest_and_analysis.evaluation.causal_gate_cache import (
        _LiveFingerprinter, _canonical_json_value, _json_dumps, build_causal_gate_cache_key,
    )

    ts = pd.Timestamp("2024-01-04")
    ts_s, ts_ns, ts_2500_s = ts.as_unit("s"), ts.as_unit("ns"), pd.Timestamp("2500-01-01").as_unit("s")
    fp = _LiveFingerprinter(object(), {})
    class _TradeDate(dt.date):
        pass
    td = _TradeDate(2024, 1, 4)
    td.session = "RTH"

    if pair_case == "unit_s_vs_ns":
        assert ts_s.unit != ts_ns.unit
        assert _canonical_json_value(ts_s) != _canonical_json_value(ts_ns)
        assert fp.fingerprint(ts_s) != fp.fingerprint(ts_ns)
        variants = [
            ts_s, ts_ns, ts_2500_s,
            pd.Timestamp("2024-01-04 00:00:00", tz=dt.timezone.utc),
            pd.Timestamp("2024-01-04 00:00:00", tz=zoneinfo.ZoneInfo("UTC")),
            pd.Timestamp("2024-01-04 00:00:00", tz=zoneinfo.ZoneInfo("Asia/Shanghai")),
            pd.Timestamp("2024-01-04 08:00:00", tz=zoneinfo.ZoneInfo("Asia/Shanghai")),
            pd.NaT, None, "NaT",
        ]
        assert len({_json_dumps(_canonical_json_value(v)) for v in variants}) == len(variants)
        assert len({_json_dumps(fp.fingerprint(v)) for v in variants}) == len(variants)
    elif pair_case == "nat_and_subclass":
        from dateutil.tz import tzrange
        class _CustomTz(dt.tzinfo):
            def utcoffset(self, _dt): return dt.timedelta(hours=8)
            def dst(self, _dt): return dt.timedelta(0)
            def tzname(self, _dt): return "CUST"
        bads: list[Any] = [td, pd.Timestamp("2024-01-04", tz=_CustomTz())]
        for tz_bad in (_CustomTz(), tzrange("STD", 0, "DST", 3600), tzrange("STD", 0, "DST", 7200)):
            bads.append(dt.datetime(2024, 1, 1, tzinfo=tz_bad))
        for bad in bads:
            with pytest.raises(TypeError):
                _canonical_json_value(bad)
            with pytest.raises(TypeError):
                fp.fingerprint(bad)

    dates, stocks, db_path, _ = _managed_gate_env_mod
    cls, _ = _write_and_load_factor(
        tmp_path / "ts_ce2_factor.py",
        _factor_src(
            f"        return {_PIV}",
            extra="def __init__(self, *a, custom_ts=None, **kw):\n        super().__init__(*a, **kw)\n        self.custom_ts = custom_ts",
        ),
    )
    fac = cls(None, "ce2_ts", str(dates[0].date()), str(dates[-1].date()), stock_pool=stocks, duckdb_path=str(db_path))
    try:
        def _k(val: Any) -> str | None:
            fac.custom_ts = val
            return build_causal_gate_cache_key(
                fac, schema_version=CAUSAL_GATE_SCHEMA_VERSION, requested_mode="auto", candidate_mode="vectorized",
                n_truncations=2, n_pit_samples=4, seed=42, rtol=1e-10, atol=1e-12, on_failure="reject",
                chunk_size=None, has_pit_fallback=False, has_rev=False, rev_reason="not_applicable",
            )
        if pair_case == "unit_s_vs_ns":
            k1, k2, k_2500 = _k(ts_s), _k(ts_ns), _k(ts_2500_s)
            assert k1 is not None and k2 is not None and isinstance(k_2500, str)
            assert len({k1, k2, k_2500}) == 3
            fac.custom_ts = ts_2500_s
            assert verify_factor_causality(fac, n_truncations=2, n_pit_samples=4, seed=42).ok
        elif pair_case == "tz_utc_impl":
            k1 = _k(pd.Timestamp("2024-01-04", tz=dt.timezone.utc))
            k2 = _k(pd.Timestamp("2024-01-04", tz=zoneinfo.ZoneInfo("UTC")))
            assert k1 is not None and k2 is not None and k1 != k2
        else:
            from dateutil.tz import tzrange
            assert _k(pd.NaT) is not None and _k(td) is None
            assert _k(dt.datetime(2024, 1, 1, tzinfo=tzrange("STD", 0, "DST", 3600))) is None
    finally:
        fac.close()


def test_causal_gate_cache_wrapper_descriptor_ce3(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, _managed_gate_env_mod: Any,
) -> None:
    """CE-3: WrapperDescriptorType generates deterministic distinct keys; untrackable fails closed."""
    import datetime as dt
    from backtest_and_analysis.evaluation.causal_gate_cache import _LiveFingerprinter, build_causal_gate_cache_key

    fp = _LiveFingerprinter(object(), {})
    assert fp.fingerprint(dt.date.__repr__) != fp.fingerprint(dt.date.__str__)

    dates, stocks, db_path, _ = _managed_gate_env_mod
    cdir = tmp_path / "cache"
    cold_runs = _track_cold_gates(monkeypatch)
    src_repr = _factor_src(
        f"        return {_PIV}",
        imports="import datetime as dt",
        extra="REPR_FN = dt.date.__repr__",
    )
    cls_repr, _ = _write_and_load_factor(tmp_path / "wd_repr.py", src_repr)
    cls_str, _ = _write_and_load_factor(tmp_path / "wd_str.py", src_repr.replace("dt.date.__repr__", "dt.date.__str__"))
    kw = dict(stock_pool=stocks, duckdb_path=str(db_path), cache_dir=str(cdir))
    f_repr = cls_repr(None, "wd_ce3", str(dates[0].date()), str(dates[-1].date()), **kw)
    f_repr_2 = cls_repr(None, "wd_ce3", str(dates[0].date()), str(dates[-1].date()), **kw)
    f_str = cls_str(None, "wd_ce3", str(dates[0].date()), str(dates[-1].date()), **kw)
    try:
        g1 = verify_factor_causality(f_repr, n_truncations=2, n_pit_samples=4, seed=42)
        g2 = verify_factor_causality(f_repr_2, n_truncations=2, n_pit_samples=4, seed=42)
        assert g1.ok and g2.ok and cold_runs[0] == 1
        k_repr = next((cdir / "causal_gate_v2").glob("*.json")).stem
        k_str = build_causal_gate_cache_key(
            f_str, schema_version=CAUSAL_GATE_SCHEMA_VERSION, requested_mode="auto", candidate_mode="vectorized",
            n_truncations=2, n_pit_samples=4, seed=42, rtol=1e-10, atol=1e-12, on_failure="reject",
            chunk_size=None, has_pit_fallback=False, has_rev=False, rev_reason="not_applicable",
        )
        assert k_str is not None and k_repr != k_str

        class _UnpinnedObj: pass
        f_repr.extra_fn = _UnpinnedObj()
        assert build_causal_gate_cache_key(
            f_repr, schema_version=CAUSAL_GATE_SCHEMA_VERSION, requested_mode="auto", candidate_mode="vectorized",
            n_truncations=2, n_pit_samples=4, seed=42, rtol=1e-10, atol=1e-12, on_failure="reject",
            chunk_size=None, has_pit_fallback=False, has_rev=False, rev_reason="not_applicable",
        ) is None
    finally:
        for f in (f_repr, f_repr_2, f_str):
            f.close()


def test_causal_gate_cache_keeps_live_python_class_fingerprint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, _managed_gate_env_mod: Any,
) -> None:
    """Gate 1 B2: stdlib Python classes keep live class fingerprints so runtime mutations invalidate keys."""
    from csv import Dialect
    from logging import Filter
    from backtest_and_analysis.evaluation.causal_gate_cache import _LiveFingerprinter, build_causal_gate_cache_key

    before_fp = _LiveFingerprinter(object(), {}).fingerprint(Filter)
    monkeypatch.setattr(Filter, "review_marker", 1, raising=False)
    after_fp = _LiveFingerprinter(object(), {}).fingerprint(Filter)
    assert before_fp != after_fp

    dates, stocks, db_path, _ = _managed_gate_env_mod
    cls, _ = _write_and_load_factor(
        tmp_path / "dialect_ref.py",
        _factor_src(f"        return {_PIV}", imports="from csv import Dialect", extra="REF_CLS = Dialect"),
    )
    fac = cls(None, "b2_dialect", str(dates[0].date()), str(dates[-1].date()), stock_pool=stocks, duckdb_path=str(db_path))
    try:
        key_before = build_causal_gate_cache_key(
            fac, schema_version=CAUSAL_GATE_SCHEMA_VERSION, requested_mode="auto", candidate_mode="vectorized",
            n_truncations=2, n_pit_samples=4, seed=42, rtol=1e-10, atol=1e-12, on_failure="reject",
            chunk_size=None, has_pit_fallback=False, has_rev=False, rev_reason="not_applicable",
        )
        monkeypatch.setattr(Dialect, "review_marker", 1, raising=False)
        key_after = build_causal_gate_cache_key(
            fac, schema_version=CAUSAL_GATE_SCHEMA_VERSION, requested_mode="auto", candidate_mode="vectorized",
            n_truncations=2, n_pit_samples=4, seed=42, rtol=1e-10, atol=1e-12, on_failure="reject",
            chunk_size=None, has_pit_fallback=False, has_rev=False, rev_reason="not_applicable",
        )
        assert key_before is not None and key_after is not None and key_before != key_after
    finally:
        fac.close()


def test_causal_gate_cache_missing_revision_warns_once_readonly_ce4(
    tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    """CE-4: DuckDB missing meta.cache_revision stays fail-closed, never writes DB, and deduplicates WARNING."""
    import logging
    from backtest_and_analysis.evaluation import causal_gate_cache as cgc

    dates, stocks = pd.bdate_range("2024-01-02", periods=8), ["000001.XSHE", "000002.XSHE"]
    db_path = tmp_path / "unversioned.duckdb"
    rows = [(d.date(), s, 10.0 + si + 0.1 * di, 1.0) for si, s in enumerate(stocks) for di, d in enumerate(dates)]
    with duckdb.connect(str(db_path)) as conn:
        conn.execute("CREATE TABLE price_data_daily (date DATE, stock_code VARCHAR, close DOUBLE, factor DOUBLE)")
        conn.executemany("INSERT INTO price_data_daily VALUES (?, ?, ?, ?)", rows)
    cls, _ = _write_and_load_factor(tmp_path / "ce4_factor.py", _factor_src())
    cgc._WARNED_MISSING_CACHE_REVISION.discard(f"path:{db_path.resolve()}")
    fac = cls(None, "ce4", str(dates[0].date()), str(dates[-1].date()), stock_pool=stocks, duckdb_path=str(db_path), cache_dir=str(tmp_path / "c"))
    try:
        with caplog.at_level(logging.WARNING, logger=cgc.__name__):
            k1 = cgc.build_causal_gate_cache_key(
                fac, schema_version=CAUSAL_GATE_SCHEMA_VERSION, requested_mode="auto", candidate_mode="vectorized",
                n_truncations=2, n_pit_samples=4, seed=42, rtol=1e-10, atol=1e-12, on_failure="reject",
                chunk_size=None, has_pit_fallback=False, has_rev=False, rev_reason="not_applicable",
            )
            k2 = cgc.build_causal_gate_cache_key(
                fac, schema_version=CAUSAL_GATE_SCHEMA_VERSION, requested_mode="auto", candidate_mode="vectorized",
                n_truncations=2, n_pit_samples=4, seed=42, rtol=1e-10, atol=1e-12, on_failure="reject",
                chunk_size=None, has_pit_fallback=False, has_rev=False, rev_reason="not_applicable",
            )
        assert k1 is None and k2 is None
        warns = [r.getMessage() for r in caplog.records if "python -m utils.data_revision --database" in r.getMessage()]
        assert len(warns) == 1
    finally:
        fac.close()
    with duckdb.connect(str(db_path), read_only=True) as conn:
        cnt = conn.execute("SELECT COUNT(*) FROM duckdb_tables() WHERE schema_name='meta' AND table_name='cache_revision'").fetchone()[0]
        assert cnt == 0


def test_p02_money_only_promotes_one_pass_and_preserves_fail_closed_ce5(monkeypatch: pytest.MonkeyPatch) -> None:
    """CE-5a/5b/5c (I1/I7): non-price/volume factors promote to psi=True & one_pass; empty/unperturbed/nominal fail closed."""
    from backtest_and_analysis.evaluation import causal_gate as cg
    from utils.contracts.factor_contract import FactorContract

    dates, stocks = pd.bdate_range("2024-01-02", periods=10), ["000001.XSHE", "000002.XSHE"]
    money_raw = pd.DataFrame([
        (s, d, 1000.0 + i * 50.0 + j * 120.0, 1.0 if i < 5 else 2.0)
        for j, s in enumerate(stocks) for i, d in enumerate(dates)
    ], columns=["code", "date", "money", "factor"])

    class _MoneyRatio(FactorBase):
        CAUSAL_VECTORIZED = True
        def _get_raw_data_for_factor(self): return money_raw.copy()
        def calculate_factor(self, data):
            m = data.pivot(index="date", columns="code", values="money").sort_index()
            return m / m.rolling(3, min_periods=1).mean()

    class _MoneyOracle(FactorBase):
        def _get_raw_data_for_factor(self): return money_raw.copy()
        def calculate_factor(self, data):
            m = data.pivot(index="date", columns="code", values="money").sort_index()
            return m / m.rolling(3, min_periods=1).mean()

    class _MoneyOptOut(_MoneyRatio):
        FACTOR_CONTRACT = FactorContract(price_scale_invariant=False)

    f_op = _MoneyRatio(None, "ce5a_op", str(dates[0].date()), str(dates[-1].date()), stock_pool=stocks, data_bindings={}, pit_enabled=True)
    f_ref = _MoneyOracle(None, "ce5a_ref", str(dates[0].date()), str(dates[-1].date()), stock_pool=stocks, data_bindings={}, pit_enabled=True)
    f_opt = _MoneyOptOut(None, "ce5a_opt", str(dates[0].date()), str(dates[-1].date()), stock_pool=stocks, data_bindings={}, pit_enabled=True)
    g_op = verify_factor_causality(f_op, n_truncations=2, n_pit_samples=4, seed=42)
    g_opt = verify_factor_causality(f_opt, n_truncations=2, n_pit_samples=4, seed=42)
    assert g_op.ok and g_op.price_scale_invariant is True
    assert g_opt.ok and g_opt.price_scale_invariant is True
    out_op = f_op.get_factor_values_unfiltered(force_recalculate=True)
    out_ref = f_ref.get_factor_values_unfiltered(force_recalculate=True)
    out_opt = f_opt.get_factor_values_unfiltered(force_recalculate=True)
    assert f_op.last_performance_metrics["pit_execution_mode"] == "one_pass"
    assert f_ref.last_performance_metrics["pit_execution_mode"] == "pit_replay"
    assert f_opt.last_performance_metrics["pit_execution_mode"] != "one_pass"
    pd.testing.assert_frame_equal(out_op, out_ref, rtol=1e-8, atol=1e-8)
    pd.testing.assert_frame_equal(out_op, out_opt, rtol=1e-8, atol=1e-8)

    # CE-5b: (1) all-NaN money output, (2) all-NaN close/all-0 volume (not perturbed), (3) covered=False -> psi=None
    class _EmptyMoney(_MoneyRatio):
        def calculate_factor(self, data):
            m = data.pivot(index="date", columns="code", values="money").sort_index()
            return m.where(m < 0.0)

    class _UnperturbedPrice(FactorBase):
        CAUSAL_VECTORIZED = True
        def _get_raw_data_for_factor(self):
            return money_raw.assign(close=np.nan, volume=0.0)
        def calculate_factor(self, data):
            return data.pivot(index="date", columns="code", values="money").sort_index()

    for cls_b in (_EmptyMoney, _UnperturbedPrice):
        fb = cls_b(None, "ce5b", str(dates[0].date()), str(dates[-1].date()), stock_pool=stocks, data_bindings={}, pit_enabled=True)
        gb = verify_factor_causality(fb, n_truncations=2, n_pit_samples=4, seed=42)
        validate_causal_gate_evidence(gb.to_dict())
        assert gb.price_scale_invariant is None and fb._causal_gate_price_scale_invariant is None
        if cls_b is _EmptyMoney:
            assert not gb.ok and gb.causal_passed is False and not gb.fast_path_allowed
            assert gb.failure_reason == "insufficient_gate_evidence"
            assert all(r["valid_finite_count"] == 0 for r in (*gb.effective_truncation_comparisons, *gb.effective_pit_comparisons))
        else:
            assert gb.ok

    with monkeypatch.context() as mp:
        mp.setattr(cg, "_build_i7_scale_rounds", lambda *dfs: ([], False))
        f_cov = _MoneyRatio(None, "ce5b_cov", str(dates[0].date()), str(dates[-1].date()), stock_pool=stocks, data_bindings={}, pit_enabled=True)
        g_cov = verify_factor_causality(f_cov, n_truncations=2, n_pit_samples=4, seed=42)
        assert g_cov.ok and g_cov.price_scale_invariant is None

    # CE-5c: nominal price threshold / lying contract / nominal factor dependency
    price_raw = money_raw.assign(close=lambda df: [10.0 + 0.5 * i for i in range(len(df))])

    class _NominalClose(FactorBase):
        CAUSAL_VECTORIZED = True
        def _get_raw_data_for_factor(self): return price_raw.copy()
        def calculate_factor(self, data):
            c = data.pivot(index="date", columns="code", values="close").sort_index()
            return (c > 10.0).astype(float)

    class _NominalLying(_NominalClose):
        FACTOR_CONTRACT = FactorContract(price_scale_invariant=True)

    class _NominalFactorCol(_MoneyRatio):
        def calculate_factor(self, data):
            return data.pivot(index="date", columns="code", values="money").sort_index() * data.pivot(index="date", columns="code", values="factor").sort_index()

    g_nom = verify_factor_causality(_NominalClose(None, "ce5c_nom", str(dates[0].date()), str(dates[-1].date()), stock_pool=stocks, data_bindings={}, pit_enabled=True), n_truncations=2, n_pit_samples=4, seed=42)
    assert g_nom.ok and g_nom.price_scale_invariant is False
    g_lie = verify_factor_causality(_NominalLying(None, "ce5c_lie", str(dates[0].date()), str(dates[-1].date()), stock_pool=stocks, data_bindings={}, pit_enabled=True), n_truncations=2, n_pit_samples=4, seed=42)
    assert not g_lie.ok and g_lie.failure_reason == "lookahead_price_scale_invariant_contract_mismatch" and g_lie.price_scale_invariant is False
    g_fac = verify_factor_causality(_NominalFactorCol(None, "ce5c_fac", str(dates[0].date()), str(dates[-1].date()), stock_pool=stocks, data_bindings={}, pit_enabled=True), n_truncations=2, n_pit_samples=4, seed=42)
    assert not g_fac.ok and g_fac.failure_reason == "lookahead_global_factor_scale_mismatch"


@pytest.mark.parametrize("override_kind", ["class_override", "instance_override"])
def test_d1_blocked_exec_precheck_skips_cache_and_closure_ce6(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, override_kind: str,
) -> None:
    """CE-6: overridden D1 paths reject before build_causal_gate_cache_key and _collect_repo_infra_closure."""
    from backtest_and_analysis.evaluation import causal_gate as cg, causal_gate_cache as cgc

    dates, stocks = pd.bdate_range("2024-01-02", periods=6), ["000001.XSHE", "000002.XSHE"]
    raw = pd.DataFrame([(s, d, 10.0 + i, 1.0) for s in stocks for i, d in enumerate(dates)], columns=["code", "date", "close", "factor"])
    calls = {"key": 0, "closure": 0}
    orig_key, orig_closure = cg.build_causal_gate_cache_key, cgc._collect_repo_infra_closure
    monkeypatch.setattr(cg, "build_causal_gate_cache_key", lambda *a, **kw: (calls.__setitem__("key", calls["key"] + 1), orig_key(*a, **kw))[1])
    monkeypatch.setattr(cgc, "_collect_repo_infra_closure", lambda *a, **kw: (calls.__setitem__("closure", calls["closure"] + 1), orig_closure(*a, **kw))[1])

    class _BasePanel(FactorBase):
        def _get_raw_data_for_factor(self): return raw.copy()
        def calculate_factor(self, data): return data.pivot(index="date", columns="code", values="close").sort_index()

    if override_kind == "class_override":
        class _D1(_BasePanel):
            def get_factor_values(self, *a, **kw): return super().get_factor_values(*a, **kw)
        fac = _D1(None, "d1_cls", str(dates[0].date()), str(dates[-1].date()), stock_pool=stocks, data_bindings={}, cache_dir=str(tmp_path), pit_enabled=True)
    else:
        fac = _BasePanel(None, "d1_inst", str(dates[0].date()), str(dates[-1].date()), stock_pool=stocks, data_bindings={}, cache_dir=str(tmp_path), pit_enabled=True)
        fac._apply_pit_adjustment = lambda df, *a, **kw: df

    gate = verify_factor_causality(fac, use_cache=True, cache_dir=tmp_path, on_failure="reject")
    validate_causal_gate_evidence(gate.to_dict())
    assert not gate.ok and gate.causal_passed is False and gate.status == "failed_rejected"
    assert gate.failure_reason == "unverifiable_overridden_execution_path"
    assert gate.resolved_reason == "rejected_no_pit_replay:unverifiable_overridden_execution_path"
    assert fac._causal_gate_passed is False and calls == {"key": 0, "closure": 0}
    assert not (tmp_path / "causal_gate_v2").exists()


@pytest.mark.parametrize("route_mode", ["bar_grid", "panel"])
def test_bar_gate_preserves_initial_pit_window(route_mode: str) -> None:
    """dynamic bar and panel routes capture initial pit_window before factor probes mutate state."""
    if route_mode == "bar_grid":
        raw = pd.DataFrame({
            "timestamp_utc": pd.date_range("2024-01-02 01:00", periods=8, freq="5min", tz="UTC"),
            "instrument_id": "000001.XSHE",
            "close": np.arange(8.) + 10,
            "factor": 1.0,
        })

        class _BarMutatingFactor(FactorBase):
            CAUSAL_VECTORIZED = True

            def _fetch_market_bars(self):
                return raw.copy()

            def calculate_factor(self, data):
                self.pit_window = 0
                return data[["timestamp_utc", "instrument_id"]].assign(factor_value=data.close)

        fac = _BarMutatingFactor(
            None, "bar", "2024-01-02", "2024-01-03",
            stock_pool=["000001.XSHE", "000002.XSHE", "000003.XSHE"],
            data_bindings={}, data_frequency="5m",
            analysis_mode="time_series", pit_enabled=False,
        )
    else:
        dates, stocks = pd.bdate_range("2024-01-02", periods=6), ["000001.XSHE", "000002.XSHE"]
        raw = pd.DataFrame(
            [(s, d, 10.0 + i, 1.0 if i < 3 else 1.5) for s in stocks for i, d in enumerate(dates)],
            columns=["code", "date", "close", "factor"],
        )

        class _PanelMutatingFactor(FactorBase):
            CAUSAL_VECTORIZED = True

            def _get_raw_data_for_factor(self):
                return raw.copy()

            def calculate_factor(self, data):
                self.pit_window = 0
                return data.pivot(index="date", columns="code", values="close").sort_index()

        fac = _PanelMutatingFactor(
            None, "panel_pit", str(dates[0].date()), str(dates[-1].date()),
            stock_pool=stocks, data_bindings={}, pit_enabled=True, pit_window=3,
        )
    assert verify_factor_causality(fac, use_cache=False).status == "passed"


def _build_1m_prefix_crypto_slot(
    tmp_path: Path,
    n_bars: int,
    *,
    instruments: tuple[str, ...] = ("BTC-USD",),
    drop_indices: set[int] | None = None,
    nan_indices: set[int] | None = None,
    tag: str = "",
):
    config = load_slot_config(EXAMPLE / "slot.yaml")
    day = "2026-01-05"
    cal = SessionCalendar("crypto_utc", day, day, custom_sessions=config.calendar.options["custom_sessions"])
    slots = BarSchedule(cal, "1min", view="ETH", bucket_strategy="segment_anchored").for_session(day)
    rows = []
    for inst_idx, inst in enumerate(instruments):
        for idx, ts in enumerate(slots["start_utc"].iloc[:n_bars]):
            if drop_indices and idx in drop_indices:
                continue
            base = 100.0 + 10.0 * inst_idx + 0.1 * idx + np.sin(idx * 0.2)
            rows.append({
                "time": ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "instrument_id": inst,
                "open": base,
                "high": base + 0.5,
                "low": base - 0.5,
                "close": np.nan if (nan_indices and idx in nan_indices) else (base + 0.1),
                "volume": 10.0 + idx,
            })
    data_dir = tmp_path / f"prefix_{n_bars}_{tag}"
    data_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(data_dir / "bars.csv", index=False)
    universe_opts = dict(config.universe.options)
    universe_opts["instruments"] = {
        inst: {"asset_class": "crypto", "currency": "USD", "lot_size": 1, "contract_multiplier": 1.0}
        for inst in instruments
    }
    universe_opts["universes"] = {"spot": list(instruments)}
    bar_opts = {
        **config.bar_feed.options,
        "frequency": "1min",
        "timestamp_anchor": "bar_start",
        "column_mapping": {
            "time": "timestamp", "instrument_id": "instrument_id",
            "open": "open", "high": "high", "low": "low", "close": "close", "volume": "volume",
        },
        "paths": ["bars.csv"],
    }
    bar_opts.pop("instrument_id", None)
    cfg = replace(
        config,
        calendar=replace(config.calendar, options={**config.calendar.options, "start": day, "end": day}),
        bar_feed=ProviderConfig("csv_files", bar_opts),
        universe=ProviderConfig("static", universe_opts),
        aux_features=ProviderConfig("none", {}),
        execution_profile=ExecutionProfile("open", "close", 1, -1, "decimal", "endpoints_only", "cross_session"),
    )
    return build_slot_from_config(cfg, base_dir=data_dir)


class _PrefixLookaheadReturnFactor(FactorBase):
    CAUSAL_VECTORIZED = True

    def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
        ordered = data.sort_values(["instrument_id", "timestamp_utc"])
        vals = ordered.groupby("instrument_id", sort=False)["close"].shift(-1) / ordered["close"] - 1.0
        return ordered[["timestamp_utc", "instrument_id"]].assign(factor_value=vals.reindex(data.index))


class _PrefixCausalReturnFactor(FactorBase):
    CAUSAL_VECTORIZED = True

    def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
        ordered = data.sort_values(["instrument_id", "timestamp_utc"])
        vals = ordered.groupby("instrument_id", sort=False)["close"].shift(1) / ordered["close"] - 1.0
        return ordered[["timestamp_utc", "instrument_id"]].assign(factor_value=vals.reindex(data.index))


def test_prefix_coverage_causal_gate_e1_e2_e3_i1_i2(tmp_path: Path, monkeypatch) -> None:
    """E1/E2/E3 (I1/I2): restrict gate cutoffs to observed bars across 20 seeds without false rejections."""
    day = "2026-01-05"
    slot_90 = _build_1m_prefix_crypto_slot(tmp_path, 90, tag="e1_90")
    obs_start = pd.Timestamp("2026-01-05T00:00:00+00:00")
    obs_avail_end = pd.Timestamp("2026-01-05T01:30:00+00:00")

    # E1: 90 observed bars on 1440-slot calendar must reject close.shift(-1) for all seeds 0..19.
    for seed in range(20):
        fac = _PrefixLookaheadReturnFactor(
            None, "e1_la", day, day, stock_pool=["BTC-USD"], slot=slot_90,
            data_frequency="1min", analysis_mode="time_series", pit_enabled=False,
        )
        gate = verify_factor_causality(fac, seed=seed, use_cache=False)
        assert gate.causal_passed is False
        assert gate.fast_path_allowed is False
        assert gate.resolved_mode == "pit_replay"
        assert gate.failure_reason == "lookahead_truncation_mismatch"
        assert gate.truncation_cutoffs
        assert all(obs_start <= pd.Timestamp(ts) < obs_avail_end for ts in gate.truncation_cutoffs)

    # E3: legitimate causal return factor passes on the same 90-bar prefix with observed cutoffs only.
    fac_ok = _PrefixCausalReturnFactor(
        None, "e3_ok", day, day, stock_pool=["BTC-USD"], slot=slot_90,
        data_frequency="1min", analysis_mode="time_series", pit_enabled=False,
    )
    # Observe actual replay targets even though raw reports omit adjustment samples.
    from utils.factor_core import bar_bridge

    replay = bar_bridge._pit_replay_slot_values
    observed = set()

    def record_targets(factor, clock, targets, **kwargs):
        observed.update(targets["signal_available_at"])
        return replay(factor, clock, targets, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(bar_bridge, "_pit_replay_slot_values", record_targets)
        gate_ok = verify_factor_causality(fac_ok, seed=42, use_cache=False)
    assert gate_ok.ok is True and gate_ok.causal_passed is True
    assert gate_ok.resolved_mode == "vectorized" and gate_ok.fast_path_allowed is True
    assert gate_ok.truncation_cutoffs and len(observed) == 5
    assert gate_ok.pit_sample_cutoffs == gate_ok.effective_pit_comparisons == ()
    assert all(obs_start <= pd.Timestamp(ts) < obs_avail_end for ts in gate_ok.truncation_cutoffs)
    assert all(obs_start <= pd.Timestamp(ts) <= obs_avail_end for ts in observed)

    # E2: full 1440-bar slot continues to reject lookahead with lookahead_truncation_mismatch.
    slot_full = _build_1m_prefix_crypto_slot(tmp_path, 1440, tag="e2_full")
    fac_full = _PrefixLookaheadReturnFactor(
        None, "e2_la", day, day, stock_pool=["BTC-USD"], slot=slot_full,
        data_frequency="1min", analysis_mode="time_series", pit_enabled=False,
    )
    gate_full = verify_factor_causality(fac_full, seed=42, use_cache=False)
    assert gate_full.causal_passed is False and gate_full.failure_reason == "lookahead_truncation_mismatch"


def test_sparse_and_boundary_bfill_and_insufficient_cutoffs_e4_i1_i2(tmp_path: Path) -> None:
    """E4 (I1/I2): catch mid-gap/tail bfill and fail closed on 1-2 bar sparse observations."""
    from backtest_and_analysis.evaluation.causal_gate import _find_boundary_cutoffs

    day = "2026-01-05"
    # Direct unit check of _find_boundary_cutoffs for both missing->observed and observed->missing transitions.
    ts_grid = pd.date_range("2026-01-05 00:00", periods=6, freq="1min", tz="UTC")
    clock = pd.DataFrame({
        "timestamp_utc": ts_grid, "instrument_id": "BTC-USD", "signal_available_at": ts_grid,
    })
    grid = pd.DataFrame({
        "timestamp_utc": ts_grid, "instrument_id": "BTC-USD",
        "observed": [True, False, True, True, False, False],
        "close": [10.0, np.nan, 12.0, 13.0, np.nan, np.nan],
    })
    boundaries = _find_boundary_cutoffs(grid, clock, list(ts_grid[:-1]))
    assert boundaries == [ts_grid[0], ts_grid[1], ts_grid[3]]

    # E4 ① middle gap & ② tail NaN catch bfill().
    for tag, kw in (
        ("mid_gap", {"drop_indices": {30, 31, 32}}),
        ("tail_nan", {"nan_indices": {89}}),
    ):
        slot_gap = _build_1m_prefix_crypto_slot(tmp_path, 90, tag=tag, **kw)
        fac_bf = _BfillLookaheadFactor(
            None, f"bf_{tag}", day, day, stock_pool=["BTC-USD"], slot=slot_gap,
            data_frequency="1min", analysis_mode="time_series", pit_enabled=False,
        )
        gate_bf = verify_factor_causality(fac_bf, seed=42, use_cache=False)
        assert gate_bf.causal_passed is False
        assert gate_bf.failure_reason == "lookahead_bfill_nan_probe_mismatch"

    # E4 ③: 1-bar and 2-bar sparse inputs that cannot form two-sided interior cutoffs are rejected directly
    # without pit_replay fallback (even under on_failure="fallback"); 2 distinct timestamps still catch shift(-1).
    for sparse_tag, slot_sparse, pool_sp, panel_dates, panel_closes in (
        ("1_bar", _build_1m_prefix_crypto_slot(tmp_path, 1, tag="sparse_1"), ["BTC-USD"], pd.bdate_range("2026-01-05", periods=1), [10.0]),
        ("2_bar_same_ts", _build_1m_prefix_crypto_slot(tmp_path, 1, instruments=("BTC-USD", "ETH-USD"), tag="sparse_2ts"), ["BTC-USD", "ETH-USD"], pd.bdate_range("2026-01-05", periods=2), [10.0, np.nan]),
    ):
        for on_fail in ("reject", "fallback"):
            fac_sp = _PrefixCausalReturnFactor(
                None, f"sp_{sparse_tag}_{on_fail}", day, day, stock_pool=pool_sp, slot=slot_sparse,
                data_frequency="1min", analysis_mode="time_series", pit_enabled=False,
            )
            gate_sp = verify_factor_causality(fac_sp, seed=42, on_failure=on_fail, use_cache=False)
            validate_causal_gate_evidence(gate_sp.to_dict())
            assert gate_sp.ok is False and gate_sp.causal_passed is False
            assert gate_sp.status == "failed_rejected" and gate_sp.fast_path_allowed is False
            assert gate_sp.resolved_mode == "rejected"
            assert gate_sp.failure_reason == "insufficient_observed_cutoffs"
            assert gate_sp.resolved_reason == "rejected:insufficient_observed_cutoffs"
            assert fac_sp.slot_execution_mode == "auto"

        raw_nb = pd.DataFrame({"date": panel_dates, "code": "000001.XSHE", "close": panel_closes})

        class _SparsePanel(FactorBase):
            CAUSAL_VECTORIZED = True
            def _get_raw_data_for_factor(self): return raw_nb.copy()
            def calculate_factor(self, d): return d.pivot(index="date", columns="code", values="close").sort_index()

        fac_p = _SparsePanel(
            None, f"panel_sp_{sparse_tag}", str(panel_dates[0].date()), str(panel_dates[-1].date()),
            stock_pool=["000001.XSHE"], data_bindings={}, pit_enabled=False,
        )
        gate_p = verify_factor_causality(fac_p, seed=42, on_failure="fallback", use_cache=False)
        assert gate_p.ok is False and gate_p.causal_passed is False
        assert gate_p.resolved_mode == "rejected" and gate_p.fast_path_allowed is False
        assert gate_p.failure_reason == "insufficient_observed_cutoffs"
        assert gate_p.resolved_reason == "rejected_no_pit_replay:insufficient_observed_cutoffs"

    # 2 distinct valid bars still verify interior cutoff t0 and catch shift(-1) lookahead.
    slot_2_valid = _build_1m_prefix_crypto_slot(tmp_path, 2, tag="sparse_2valid")
    fac_2_la = _PrefixLookaheadReturnFactor(
        None, "sp_2_la", day, day, stock_pool=["BTC-USD"], slot=slot_2_valid,
        data_frequency="1min", analysis_mode="time_series", pit_enabled=False,
    )
    gate_2_la = verify_factor_causality(fac_2_la, seed=42, use_cache=False)
    assert gate_2_la.causal_passed is False and gate_2_la.failure_reason == "lookahead_truncation_mismatch"


def _build_us_1m_dyn_slot(tmp_path: Path, n_bars: int, *, tag: str, bar_day: str = "2026-03-02"):
    from data_pipeline.loaders.market_bar_importer import import_market_bars
    from utils.market_db import init_market_db, load_market_db_profile_yaml

    crypto_cfg = load_slot_config(EXAMPLE / "slot.yaml")
    full_spec = {
        "timezone": "America/New_York",
        "weekdays": [0, 1, 2, 3, 4],
        "segments": [{"open": "00:00", "close": "00:00", "open_day_offset": 0, "close_day_offset": 1}],
    }
    day = "2026-03-02"
    cal = SessionCalendar("us_1m_full", bar_day, bar_day, custom_sessions=full_spec)
    ts_list = list(BarSchedule(cal, "1min", view="ETH", bucket_strategy="segment_anchored").for_session(bar_day)["start_utc"])
    work = tmp_path / tag
    work.mkdir(parents=True, exist_ok=True)
    db_path = work / "us_1m.duckdb"
    profile = replace(
        load_market_db_profile_yaml(REPO_ROOT / "config/markets/us_equity/database.yaml"),
        frequencies=("1d", "1min"), calendar_source="custom_sessions", calendar_id="us_1m_full", profile_hash="",
    )
    init_market_db(db_path, profile)
    rows = [
        {
            "timestamp_utc": ts, "instrument_id": "AAPL.XNAS", "frequency": "1min",
            "open": 100.0 + i, "high": 101.0 + i, "low": 99.0 + i,
            "close": 100.0 + i + np.sin(i * 0.2), "volume": 100.0 + i, "factor": 1.0,
            "source": "syn", "data_version": "v1",
        }
        for i, ts in enumerate(ts_list[:n_bars])
    ]
    meta = pd.DataFrame([{
        "instrument_id": "AAPL.XNAS", "exchange": "XNAS", "asset_class": "equity",
        "calendar_id": "us_1m_full", "rth_reference_calendar": "XNYS",
        "custom_sessions": json.dumps(full_spec), "timezone": "America/New_York",
        "price_adjustment": "split_dividend_factor",
    }])
    with duckdb.connect(str(db_path)) as conn:
        import_market_bars(conn, pd.DataFrame(rows), meta)
        conn.execute(
            "CREATE VIEW us_1m_bars AS SELECT instrument_id, timestamp_utc, open, high, low, close, volume, factor FROM market_bars_1min"
        )
    slot = build_slot_from_config(
        replace(
            crypto_cfg,
            schema_version=1, slot_id=f"us_1m_{tag}",
            calendar=ProviderConfig("custom_sessions", {
                "calendar_id": "us_1m_full", "start": day, "end": day, "custom_sessions": full_spec,
            }),
            bar_feed=ProviderConfig("duckdb_table", {
                "path": str(db_path), "table": "us_1m_bars", "frequency": "1min",
                "timestamp_anchor": "bar_start", "source_timezone": "America/New_York",
                "volume_mode": "interval", "data_version": "v1",
                "column_mapping": {
                    "timestamp_utc": "timestamp",
                    **{k: k for k in ("instrument_id", "open", "high", "low", "close", "volume")},
                },
            }),
            universe=ProviderConfig("static", {"instruments": {"AAPL.XNAS": {"asset_class": "equity", "currency": "USD"}}}),
            aux_features=ProviderConfig("none"), microstructure=ProviderConfig("open"),
            execution_profile=ExecutionProfile("close", "close", 0, 0, "decimal", "endpoints_only", "cross_session"),
            market_domain="us_equity",
        ),
        base_dir=work,
    )
    return slot, ts_list


def test_dynamic_bar_use_slot_clock_prefix_coverage_e5_i1_i2(tmp_path: Path) -> None:
    """E5 (I1/I2): dynamic bar path (use_slot_clock=True) restricts cutoffs to observed prefix."""
    day = "2026-03-02"
    slot_90, ts_list = _build_us_1m_dyn_slot(tmp_path, 90, tag="dyn_90")
    obs_start = pd.Timestamp(ts_list[0])
    obs_avail_end = pd.Timestamp(ts_list[89]) + pd.Timedelta(minutes=1)

    fac_la = _PrefixLookaheadReturnFactor(
        None, "e5_la", day, day, stock_pool=["AAPL.XNAS"], slot=slot_90,
        data_frequency="1min", analysis_mode="time_series", session_view="ETH", pit_enabled=True,
    )
    gate_la = verify_factor_causality(fac_la, seed=42, use_cache=False)
    assert gate_la.causal_passed is False and gate_la.failure_reason == "lookahead_truncation_mismatch"
    assert gate_la.truncation_cutoffs
    assert all(obs_start <= pd.Timestamp(ts) < obs_avail_end for ts in gate_la.truncation_cutoffs)

    fac_ok = _PrefixCausalReturnFactor(
        None, "e5_ok", day, day, stock_pool=["AAPL.XNAS"], slot=slot_90,
        data_frequency="1min", analysis_mode="time_series", session_view="ETH", pit_enabled=True,
    )
    gate_ok = verify_factor_causality(fac_ok, seed=42, use_cache=False)
    assert gate_ok.ok is True and gate_ok.causal_passed is True
    assert gate_ok.truncation_cutoffs
    assert all(obs_start <= pd.Timestamp(ts) < obs_avail_end for ts in gate_ok.truncation_cutoffs)

    slot_1, _ = _build_us_1m_dyn_slot(tmp_path, 1, tag="dyn_1")
    fac_1 = _PrefixCausalReturnFactor(
        None, "e5_1", day, day, stock_pool=["AAPL.XNAS"], slot=slot_1,
        data_frequency="1min", analysis_mode="time_series", session_view="ETH", pit_enabled=True,
    )
    gate_1 = verify_factor_causality(fac_1, seed=42, on_failure="fallback", use_cache=False)
    assert gate_1.ok is False and gate_1.causal_passed is False
    assert gate_1.resolved_mode == "rejected" and gate_1.failure_reason == "insufficient_observed_cutoffs"
    assert fac_1.slot_execution_mode == "auto"


def test_causal_gate_cache_invalidates_across_gate_code_edits_e6(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """E6: causal_gate_v2 cache key hashes causal_gate.py bytes so stale pre-fix passes cannot be reused."""
    from backtest_and_analysis.evaluation import causal_gate_cache as cgc

    assert any(p.name == "causal_gate.py" for p in cgc._CORE_FILES)
    slot_90 = replace(_build_1m_prefix_crypto_slot(tmp_path, 90, tag="e6_cache"), slot_data_fingerprint="prefix-e6-fp-v1")
    cache_dir = tmp_path / "gate_cache"
    day = "2026-01-05"
    fpy = tmp_path / "e6_prefix_factor.py"
    fac_cls, _ = _write_and_load_factor(
        fpy,
        "import pandas as pd\n"
        "from utils.factor_base import FactorBase\n"
        "class E6PrefixLookaheadFactor(FactorBase):\n"
        "    CAUSAL_VECTORIZED = True\n"
        "    def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:\n"
        "        ordered = data.sort_values(['instrument_id', 'timestamp_utc'])\n"
        "        vals = ordered.groupby('instrument_id', sort=False)['close'].shift(-1) / ordered['close'] - 1.0\n"
        "        return ordered[['timestamp_utc', 'instrument_id']].assign(factor_value=vals.reindex(data.index))\n",
    )
    fac = fac_cls(
        None, "e6_la", day, day, stock_pool=["BTC-USD"], slot=slot_90,
        data_frequency="1min", analysis_mode="time_series", pit_enabled=False, cache_dir=str(cache_dir),
    )
    key_kwargs = dict(
        schema_version=CAUSAL_GATE_SCHEMA_VERSION, requested_mode="auto", candidate_mode="vectorized",
        n_truncations=3, n_pit_samples=5, seed=42, rtol=1e-10, atol=1e-12, on_failure="reject",
        chunk_size=None, has_pit_fallback=True, has_rev=False, rev_reason="immutable_no_revision",
    )
    cur_key = cgc.build_causal_gate_cache_key(fac, **key_kwargs)
    assert cur_key is not None

    orig_sha = cgc._sha256
    cg_path = cgc._CORE_FILES[0].resolve()
    with monkeypatch.context() as mp:
        mp.setattr(
            cgc,
            "_sha256",
            lambda val: "0" * 64 if isinstance(val, Path) and val.resolve() == cg_path else orig_sha(val),
        )
        stale_key = cgc.build_causal_gate_cache_key(fac, **key_kwargs)
    assert stale_key is not None and stale_key != cur_key

    stale_dir = cache_dir / cgc._CACHE_SUBDIR
    stale_dir.mkdir(parents=True, exist_ok=True)
    fake_pass_payload = {
        "cache_schema": cgc._CACHE_SCHEMA,
        "cache_key": stale_key,
        "verified_prepared_chunk_sizes": None,
        "gate_result": {
            "schema_version": CAUSAL_GATE_SCHEMA_VERSION, "ok": True, "causal_passed": True, "status": "passed",
            "factor_name": "e6_la", "factor_class": f"{fac_cls.__module__}.{fac_cls.__qualname__}",
            "fast_path_requested": True, "fast_path_allowed": True, "requested_mode": "auto",
            "candidate_mode": "vectorized", "resolved_mode": "vectorized", "resolved_reason": "auto_causal_vectorized",
            "historical_revision": False, "historical_revision_reason": "immutable_no_revision",
            "checks_performed": ["random_time_truncation"], "seed": 42,
            "truncation_cutoffs": [], "pit_sample_cutoffs": [], "max_abs_diff": 0.0, "nan_mismatch_count": 0,
            "failure_reason": None, "mismatched_samples": [], "elapsed_sec": 0.01, "price_scale_invariant": None,
        },
    }
    (stale_dir / f"{stale_key}.json").write_text(json.dumps(fake_pass_payload), encoding="utf-8")

    gate = verify_factor_causality(fac, cache_dir=cache_dir, use_cache=True)
    assert gate.causal_passed is False and gate.resolved_mode == "pit_replay"
    assert gate.failure_reason == "lookahead_truncation_mismatch"


def test_panel_observed_cutoffs_stay_on_calendar() -> None:
    """B2 (I1/I2): panel observed cutoffs stay intersected with the declared trading calendar."""
    from calendar_test_support import synthetic_calendar

    class Daily(FactorBase):
        CAUSAL_VECTORIZED = True
        OUTPUT_FREQUENCY = "daily"
        def _get_raw_data_for_factor(self):
            return pd.DataFrame({"date": pd.date_range("2026-01-09", periods=4), "code": "000001.XSHE", "close": [10.0, 11.0, 12.0, 13.0]})
        def calculate_factor(self, d): return d.pivot(index="date", columns="code", values="close")

    f = Daily(None, "cal", "2026-01-09", "2026-01-12", stock_pool=["000001.XSHE"], data_bindings={}, pit_enabled=False, session_calendar=synthetic_calendar("2026-01-05", "2026-01-12"))
    g = verify_factor_causality(f, use_cache=False)
    assert g.ok is True and g.causal_passed is True and g.truncation_cutoffs == ("2026-01-09T00:00:00",)


def test_inferred_daily_rejects_one_observed_session() -> None:
    """B2 (I1/I2): inferred daily realignment re-checks observed sessions and ignores empty tails."""
    from calendar_test_support import synthetic_calendar

    dates = pd.to_datetime(["2026-01-05 09:30", "2026-01-05 09:35", "2026-01-06 09:30", "2026-01-07 09:30", "2026-01-08 09:30", "2026-01-09 09:30"])
    cal = synthetic_calendar("2026-01-05", "2026-01-12")

    class Daily(FactorBase):
        CAUSAL_VECTORIZED = True
        DATA_FREQUENCY = "5m"
        def __init__(self, *args, closes: list[float], **kwargs):
            self._closes = closes
            super().__init__(*args, **kwargs)
        def _get_raw_data_for_factor(self): return pd.DataFrame({"date": dates[:len(self._closes)], "code": "000001.XSHE", "close": self._closes})
        def calculate_factor(self, d): return d.assign(date=d.date.dt.normalize()).pivot_table(index="date", columns="code", values="close", aggfunc="last", dropna=False)

    f_one = Daily(None, "infer_1", "2026-01-05", "2026-01-09", stock_pool=["000001.XSHE"], data_frequency="5m", data_bindings={}, pit_enabled=False, session_calendar=cal, closes=[10.0, 11.0, np.nan, np.nan, np.nan, np.nan])
    g_one = verify_factor_causality(f_one, on_failure="fallback", use_cache=False)
    assert (g_one.ok, g_one.causal_passed, g_one.resolved_mode, g_one.failure_reason) == (False, False, "rejected", "insufficient_observed_cutoffs")

    f_single = Daily(None, "infer_single", "2026-01-05", "2026-01-05", stock_pool=["000001.XSHE"], data_frequency="5m", data_bindings={}, pit_enabled=False, session_calendar=cal, closes=[10.0, 11.0])
    g_single = verify_factor_causality(f_single, on_failure="fallback", use_cache=False)
    assert (g_single.ok, g_single.causal_passed, g_single.resolved_mode, g_single.failure_reason) == (False, False, "rejected", "insufficient_observed_cutoffs")

    f_two = Daily(None, "infer_2", "2026-01-05", "2026-01-09", stock_pool=["000001.XSHE"], data_frequency="5m", data_bindings={}, pit_enabled=False, session_calendar=cal, closes=[10.0, 11.0, 12.0, np.nan, np.nan, np.nan])
    g_two = verify_factor_causality(f_two, use_cache=False)
    assert g_two.ok is True and g_two.causal_passed is True and g_two.truncation_cutoffs == ("2026-01-05T00:00:00",)


@pytest.mark.parametrize("route", ["empty_panel", "empty_slot_clock", "empty_dynamic_raw"])
def test_zero_observation_inputs_reject_without_fallback(tmp_path: Path, route: str) -> None:
    """B3 (I1): empty panel, empty slot clock, and empty dynamic raw fail closed without pit_replay."""
    if route == "empty_panel":
        class Empty(FactorBase):
            CAUSAL_VECTORIZED = True
            def _get_raw_data_for_factor(self):
                return pd.DataFrame({"date": pd.Series(dtype="datetime64[ns]"), "code": pd.Series(dtype=str), "close": pd.Series(dtype=float)})
            def calculate_factor(self, d): return d.pivot(index="date", columns="code", values="close")
        fac = Empty(None, "empty", "2026-01-05", "2026-01-09", stock_pool=["000001.XSHE"], data_bindings={}, pit_enabled=False)
    elif route == "empty_slot_clock":
        class EmptyClockFactor(_PrefixCausalReturnFactor):
            def _slot_clock(self) -> pd.DataFrame: return pd.DataFrame(columns=["instrument_id", "timestamp_utc", "signal_available_at"])
        fac = EmptyClockFactor(None, "empty_clk", "2026-01-05", "2026-01-05", stock_pool=["BTC-USD"], slot=_build_1m_prefix_crypto_slot(tmp_path, 2, tag="e_clk"), data_frequency="1min", analysis_mode="time_series", pit_enabled=False)
    else:
        slot_0, _ = _build_us_1m_dyn_slot(tmp_path, 1, tag="dyn_0", bar_day="2026-03-03")
        fac = _PrefixCausalReturnFactor(None, "empty_dyn", "2026-03-02", "2026-03-02", stock_pool=["AAPL.XNAS"], slot=slot_0, data_frequency="1min", analysis_mode="time_series", session_view="ETH", pit_enabled=True)

    gate = verify_factor_causality(fac, on_failure="fallback", use_cache=False)
    validate_causal_gate_evidence(gate.to_dict())
    assert (gate.ok, gate.causal_passed, gate.resolved_mode, gate.failure_reason) == (False, False, "rejected", "insufficient_observed_cutoffs")
    assert fac.slot_execution_mode == "auto"




def test_resolve_factor_db_context_forwards_matching_data_bindings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """forward data_bindings only when the resolved DB matches QUANT_DATA_BINDINGS.input_db."""
    from tools.agent_harness.handlers.causal_gate import _resolve_factor_db_context

    bound_db = tmp_path / "bound.duckdb"
    other_db = tmp_path / "other.duckdb"
    contract = {
        "input_db": str(bound_db),
        "inputs": {"price_data_daily": {"role": "input", "table": "price_data_daily", "version": "v1"}},
    }
    monkeypatch.setenv("QUANT_DATA_BINDINGS", json.dumps({**contract, "market_dbs": {"cn_equity_jq_v1": str(bound_db)}}))

    assert _resolve_factor_db_context(slot_db=None, market_db=None) == (None, None)
    assert _resolve_factor_db_context(slot_db=str(bound_db), market_db=None) == (str(bound_db.resolve()), contract)
    assert _resolve_factor_db_context(slot_db=None, market_db="cn_equity_jq_v1") == (str(bound_db.resolve()), contract)
    assert _resolve_factor_db_context(slot_db=str(other_db), market_db=None) == (str(other_db.resolve()), None)






@pytest.mark.parametrize("oob_side", ["right", "left"])
def test_observed_panel_outside_calendar_fails_closed(oob_side: str) -> None:
    """(B3/I2): observed bars outside declared calendar fail closed while observed=False aux dates pass."""
    from types import SimpleNamespace
    from backtest_and_analysis.evaluation.causal_gate import _prepare_panel_verification_context
    from utils.session_calendar import CalendarCoverageError, SessionCalendar

    cal = SessionCalendar("XSHG", "2024-01-02", "2024-01-04")
    f = SimpleNamespace(session_calendar=cal, OUTPUT_FREQUENCY="daily")
    oob_date = "2024-01-05" if oob_side == "right" else "2023-12-29"
    dates = ["2024-01-02", "2024-01-03", "2024-01-04", oob_date] if oob_side == "right" else [oob_date, "2024-01-02", "2024-01-03", "2024-01-04"]
    raw_oob = pd.DataFrame(
        {
            "date": pd.to_datetime(dates),
            "code": ["A"] * 4,
            "close": [10.0, 11.0, 12.0, 13.0],
            "observed": [True] * 4,
        }
    )
    with pytest.raises(CalendarCoverageError):
        _prepare_panel_verification_context(
            f, raw_oob, n_truncations=2, rng=np.random.default_rng(1), pit_enabled=False, pit_factor_col="factor"
        )

    raw_aux = pd.DataFrame(
        {
            "date": pd.to_datetime(["2023-12-29", "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-06", "2024-01-05"]),
            "code": ["A"] * 6,
            "close": [np.nan, 10.0, 11.0, 12.0, np.nan, np.nan],
            "observed": [False, True, True, True, False, False],
        }
    )
    ctx = _prepare_panel_verification_context(
        f, raw_aux, n_truncations=2, rng=np.random.default_rng(1), pit_enabled=False, pit_factor_col="factor"
    )
    assert ctx["cutoffs"] == list(pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"]))


def test_cli_no_cache_evidence(tmp_path, monkeypatch, capsys):
    from backtest_and_analysis.evaluation import causal_gate_cache

    # Hash the real source seeds only. Transitive imports have their own
    # integration test in test_gate_cache_invalidates_on_transitive_infra_helper_edit.
    monkeypatch.setattr(causal_gate_cache, "_parse_repo_infra_imports", lambda *_: ())
    day = "2026-01-05"
    _, slot = _build_dense_declarative_slot(tmp_path / "slot_env", days=(day, day), instruments=("BTC-USD",))
    cache = tmp_path / "gate_cache"
    factor = _write_factor_module(tmp_path / "rolling.py", f"""
class Rolling(FactorBase):
    CAUSAL_VECTORIZED = True
    def __init__(self, *args, **kwargs):
        super().__init__(*args, cache_dir={str(cache)!r}, source_revision="synthetic-v1", **kwargs)
    def calculate_factor(self, data):
        vals = self.session_rolling(data, "close", 3, min_periods=1, within_session=False)
        return data[["timestamp_utc", "instrument_id"]].assign(factor_value=vals)
""")
    args = ("verify-factor-causality", "--factor", str(factor), "--slot", str(slot),
            "--frequency", "60min", "--start-date", day, "--end-date", day,
            "--n-truncations", "1", "--n-pit-samples", "1")

    def run(label, *flags):
        proc = _run_cli_inprocess(capsys, monkeypatch, *args, "--output-root", str(tmp_path / label), *flags)
        assert proc.returncode == 0, proc.stdout + proc.stderr
        return json.loads(proc.stdout)["metrics"]["causal_gate"]

    cold, hot = run("cold"), run("hot")
    assert cold["cache_hit"] is False and hot["cache_hit"] is True
    assert hot["resolved_cache_dir"] == str(cache.resolve()) and any(p["cache_hit"] for p in hot["effective_cache_paths"])

    def snapshot():
        return {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in cache.rglob("*") if p.is_file()}

    before = snapshot()
    assert any(p.parent == cache / "causal_gate_v2" for p in before)
    bypass = run("bypass", "--no-cache")
    assert bypass["use_cache"] is bypass["cache_hit"] is False and snapshot() == before
    assert bypass["resolved_cache_dir"] == hot["resolved_cache_dir"]
    assert bypass["effective_cache_paths"]
    assert all(p["cache_enabled"] is p["cache_hit"] is False for p in bypass["effective_cache_paths"])
    for report in (cold, hot, bypass):
        assert report["adjustment_policy"] == "none"
        assert "pit_replay_sample_comparison" in report["checks_performed"]
        assert report["pit_sample_cutoffs"] == report["effective_pit_comparisons"] == []


@pytest.fixture(scope="module")
def _cold_gate_evidence(tmp_path_factory, _managed_gate_env_mod):
    root = tmp_path_factory.mktemp("evidence")
    env = (*_managed_gate_env_mod[:3], root / "cache")
    cls, _ = _write_and_load_factor(root / "cached.py", _factor_src())
    cold, _ = _gate_call(cls, "cache", env)
    assert cold.ok and cold.cache_hit is False
    entry, = (env[3] / "causal_gate_v2").glob("*.json")
    return cls, env, cold, entry


def test_cache_evidence_replay_and_bypass(_cold_gate_evidence, monkeypatch):
    src, env, cold, entry = _cold_gate_evidence
    runs = _track_cold_gates(monkeypatch)
    hot, factor = _gate_call(src, "cache", env)
    assert hot.cache_hit is True and runs == [0]
    assert hot.resolved_cache_dir == str(env[3])
    assert factor._causal_gate_report == hot.to_dict()
    assert any(p["cache_hit"] and p["cache_enabled"] for p in hot.effective_cache_paths)
    assert hot.effective_truncation_comparisons == cold.effective_truncation_comparisons
    assert hot.effective_pit_comparisons == cold.effective_pit_comparisons
    assert hot.probe_comparisons == cold.probe_comparisons
    assert hot.adjustment_policy == cold.adjustment_policy == "dynamic_pit"
    assert hot.price_scale_invariant is cold.price_scale_invariant
    before = entry.stat().st_mtime_ns
    bypass, fac = _gate_call(src, "cache", env, use_cache=False)
    assert runs == [1] and fac.cache_dir == str(env[3])
    assert bypass.cache_hit is bypass.use_cache is False
    assert entry.stat().st_mtime_ns == before
    assert cold.semantic_summary() == hot.semantic_summary() == bypass.semantic_summary()
    assert not {"use_cache", "cache_hit", "resolved_cache_dir", "effective_cache_paths"} & hot.semantic_summary().keys()


@pytest.mark.parametrize("case", ["legacy", "invalid_count", "not_compared"])
def test_cache_evidence_compatibility(_cold_gate_evidence, tmp_path, case):
    src, env, _, entry = _cold_gate_evidence
    payload = json.loads(entry.read_text())
    if case == "legacy":
        for key in ("use_cache", "cache_hit", "resolved_cache_dir", "effective_cache_paths",
                    "effective_truncation_comparisons", "effective_pit_comparisons", "adjustment_policy"):
            del payload["gate_result"][key]
    elif case == "not_compared":
        for kind in ("truncation", "pit"):
            for row in payload["gate_result"][f"effective_{kind}_comparisons"]:
                row.update(completed=False, valid_finite_count=0, skipped_reason="not_compared")
    else:
        payload["gate_result"]["effective_truncation_comparisons"][0]["valid_finite_count"] = -1
    target = tmp_path / "causal_gate_v2" / entry.name
    target.parent.mkdir()
    target.write_text(json.dumps(payload))
    gate, _ = _gate_call(src, "cache", (*env[:3], tmp_path))
    assert gate.resolved_cache_dir == str(tmp_path) and not gate.cache_hit
    assert gate.causal_passed and gate.effective_truncation_comparisons[0]["valid_finite_count"] > 0


def test_no_cache_isolates_factor_and_restores_settings(tmp_path, _managed_gate_env_mod):
    from utils.batch_shared_data import BatchSharedDataContext

    dates, stocks, db_path, _ = _managed_gate_env_mod
    shared = BatchSharedDataContext()

    class F(FactorBase):
        CAUSAL_VECTORIZED = True

        def _get_raw_data_for_factor(self):
            assert self.cache_dir is None and self._batch_shared_data is None
            assert self._duckdb_adapter.use_cache is self.use_duckdb_cache is False
            return self._fetch_raw_data(["close"], table_name="price_data")

        def calculate_factor(self, data):
            return data.pivot(index="date", columns="code", values="close")

    factor_dir = tmp_path / "factor"
    gate_dir = tmp_path / "gate"
    f = F(None, "bypass", str(dates[0].date()), str(dates[-1].date()), stock_pool=stocks,
          duckdb_path=str(db_path), cache_dir=str(factor_dir))
    f._batch_shared_data = shared
    try:
        result = _vc(f, cache_dir=gate_dir, use_cache=False)
        assert result.ok and result.resolved_cache_dir == str(gate_dir)
        assert {p["path"] for p in result.effective_cache_paths} == {str(gate_dir), str(factor_dir)}
        assert not gate_dir.exists() and not list(factor_dir.iterdir())
        assert f.cache_dir == str(factor_dir) and f._batch_shared_data is shared
        assert f._duckdb_adapter.use_cache is f.use_duckdb_cache is True
    finally:
        f.close()


def _build_nere3541_g3_bar_db(db_path: Path) -> tuple[Path, list[str], list[str]]:
    """Build a synthetic cn_equity_bars 1d DuckDB with cache_revision for G3 scope cache tests."""
    from fixtures.native_cn_equity_mini import INSTRUMENTS, OPEN_DAYS, build_native_cn_equity_mini_db
    from utils.data_revision import advance_revision

    build_native_cn_equity_mini_db(db_path, include_5m=False)
    with duckdb.connect(str(db_path)) as conn:
        advance_revision(conn)
    return db_path, [d.isoformat() for d in OPEN_DAYS], list(INSTRUMENTS[:3])


def _load_nere3541_g3_factor_cls(factor_path: Path):
    src = (
        "import pandas as pd\n"
        "from utils.factor_base import FactorBase\n"
        "class NativeBarRatioG3(FactorBase):\n"
        "    CAUSAL_VECTORIZED = True\n"
        "    def _get_cache_inputs(self):\n"
        "        return {'kind': 'nere3541_g3'}\n"
        "    def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:\n"
        "        ordered = data.sort_values(['instrument_id', 'timestamp_utc'])\n"
        "        vals = ordered.groupby('instrument_id', sort=False)['close'].pct_change(fill_method=None)\n"
        "        return ordered[['timestamp_utc', 'instrument_id']].assign(factor_value=vals).reindex(data.index)\n"
    )
    cls, _ = _write_and_load_factor(factor_path, src)
    return cls


@pytest.fixture(scope="module")
def _nere3541_g3_env_mod(tmp_path_factory: pytest.TempPathFactory):
    """Build synthetic cn_equity_bars DB + factor module + cold cache once per module (<2s/test)."""
    from slots.cn_equity_bars import build_cn_equity_bars
    from utils.factor_core.slot_execution_mode import CAUSAL_GATE_SCOPE_KEYS, build_causal_gate_scope

    root = tmp_path_factory.mktemp("nere3541_g3")
    db_path, days, insts = _build_nere3541_g3_bar_db(root / "g3.duckdb")
    cls = _load_nere3541_g3_factor_cls(root / "g3_factor.py")
    base_pools = {days[0]: insts[:2], days[5]: insts}
    cdir_full = root / "cache_full"
    cdir_trim = root / "cache_trim"
    with duckdb.connect(str(db_path), read_only=True) as conn:
        slot = build_cn_equity_bars(conn, frequency="1d")
        f_full = cls(
            None, "g3_scope", days[0], days[-1], stock_pool=insts, slot=slot,
            data_frequency="1d", analysis_mode="cross_sectional",
            use_dynamic_pool=True, stock_pools_by_period=base_pools, dynamic_pool_mode="factor",
        )
        g_full = verify_factor_causality(f_full, n_truncations=2, n_pit_samples=2, seed=7, cache_dir=cdir_full, use_cache=True)
        assert g_full.ok and g_full.cache_hit is False and g_full.resolved_reason == "dynamic_pit_one_pass"
        cf_full, = (cdir_full / "causal_gate_v2").glob("*.json")
        pl_full = json.loads(cf_full.read_text(encoding="utf-8"))
        assert set(pl_full["causal_gate_scope"].keys()) == set(CAUSAL_GATE_SCOPE_KEYS)
        assert pl_full["causal_gate_scope"] == build_causal_gate_scope(f_full)

        f_trim = cls(
            None, "g3_base", days[0], days[-2], stock_pool=insts, slot=slot,
            data_frequency="1d", analysis_mode="cross_sectional",
            use_dynamic_pool=True, stock_pools_by_period=base_pools, dynamic_pool_mode="factor",
        )
        g_trim = verify_factor_causality(f_trim, n_truncations=1, n_pit_samples=1, seed=7, cache_dir=cdir_trim, use_cache=True)
        assert g_trim.ok and g_trim.cache_hit is False
        cf_trim, = (cdir_trim / "causal_gate_v2").glob("*.json")

    import shutil
    rev_db = root / "g3_revision.duckdb"
    cdir_rev = root / "cache_rev"
    shutil.copy2(db_path, rev_db)
    with duckdb.connect(str(rev_db), read_only=True) as conn_rev:
        f_rev = cls(
            None, "g3_base", days[0], days[-2], stock_pool=insts,
            slot=build_cn_equity_bars(conn_rev, frequency="1d"), data_frequency="1d",
            analysis_mode="cross_sectional", use_dynamic_pool=True,
            stock_pools_by_period=base_pools, dynamic_pool_mode="factor",
        )
        g_rev = verify_factor_causality(f_rev, n_truncations=1, n_pit_samples=1, seed=7, cache_dir=cdir_rev, use_cache=True)
        assert g_rev.ok and g_rev.cache_hit is False
    return db_path, days, insts, cls, base_pools, cf_full, cf_trim, rev_db, cdir_rev


def test_nere3541_g3_scope_cache_hit_restores_scope_and_unlocks_one_pass(
    _nere3541_g3_env_mod, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NERE-3541 G3 (I1/I7): warm causal_gate_v2 cache hit restores 6-key scope and unlocks one_pass directly."""
    import shutil
    from slots.cn_equity_bars import build_cn_equity_bars
    from utils.factor_core.slot_execution_mode import build_causal_gate_scope

    db_path, days, insts, cls, pools, cf_full, _, _, _ = _nere3541_g3_env_mod
    cdir = tmp_path / "gate_cache"
    (cdir / "causal_gate_v2").mkdir(parents=True)
    shutil.copy2(cf_full, cdir / "causal_gate_v2" / cf_full.name)
    cold_runs = _track_cold_gates(monkeypatch)

    with duckdb.connect(str(db_path), read_only=True) as conn:
        slot = build_cn_equity_bars(conn, frequency="1d")
        kw = dict(
            stock_pool=insts, slot=slot, data_frequency="1d", analysis_mode="cross_sectional",
            use_dynamic_pool=True, stock_pools_by_period=pools, dynamic_pool_mode="factor",
        )
        # Warm hit on fresh instance restores _causal_gate_scope and directly unlocks one_pass.
        f2 = cls(None, "g3_scope", days[0], days[-1], **kw)
        g2 = verify_factor_causality(f2, n_truncations=2, n_pit_samples=2, seed=7, cache_dir=cdir, use_cache=True)
        assert g2.ok and g2.cache_hit is True and cold_runs[0] == 0
        assert f2._causal_gate_passed is True and f2._causal_gate_price_scale_invariant is True
        assert f2._causal_gate_scope == build_causal_gate_scope(f2)

        calc_calls = [0]
        orig_calc = f2.calculate_factor
        f2.calculate_factor = lambda d: (calc_calls.__setitem__(0, calc_calls[0] + 1) or orig_calc(d))
        vals_fast = f2.get_factor_values(force_recalculate=True)
        assert calc_calls[0] == 1
        assert f2.last_slot_execution_mode == "vectorized"
        assert f2.last_performance_metrics["pit_execution_mode"] == "one_pass"

        # Repeat verify after get_factor_values populated f2.calendar_hash/rth_reference_calendar still hits cache.
        del f2.calculate_factor
        g3 = verify_factor_causality(f2, n_truncations=2, n_pit_samples=2, seed=7, cache_dir=cdir, use_cache=True)
        assert g3.ok and g3.cache_hit is True and cold_runs[0] == 0

        ref = cls(None, "g3_ref", days[0], days[-1], **kw, slot_execution_mode="pit_replay")
        vals_ref = ref.get_factor_values(force_recalculate=True)
        pd.testing.assert_frame_equal(vals_fast, vals_ref, check_exact=False, atol=1e-9, rtol=1e-7)


@pytest.mark.parametrize(
    "perturbation",
    [
        "start_date", "end_date", "calendar_hash", "data_revision", "dynamic_pool_mode", "stock_pools_hash",
        "tamper_missing_scope_field", "tamper_null_scope", "tamper_missing_one_scope_key",
        "tamper_extra_scope_key", "tamper_mutated_scope_value", "tamper_duplicate_scope_key",
    ],
)
def test_nere3541_g3_scope_key_drift_and_payload_tamper_fail_closed(
    _nere3541_g3_env_mod, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, perturbation: str,
) -> None:
    """NERE-3541 G3 (I1): perturbing any of the 6 scope keys or tampering persisted scope yields 0 false cache hits."""
    import shutil
    from slots.cn_equity_bars import build_cn_equity_bars
    from utils.data_revision import advance_revision
    from utils.factor_core.slot_execution_mode import build_causal_gate_scope

    base_db, days, insts, cls, base_pools, _, cf_trim, rev_db, cdir_rev = _nere3541_g3_env_mod
    cold_runs = _track_cold_gates(monkeypatch)

    if perturbation == "data_revision":
        # Same DB path: verify warm hit first, then bump generation only and confirm only data_revision drifts.
        def _verify_same_db():
            with duckdb.connect(str(rev_db), read_only=True) as conn_r:
                fac = cls(
                    None, "g3_base", days[0], days[-2], stock_pool=insts,
                    slot=build_cn_equity_bars(conn_r, frequency="1d"), data_frequency="1d",
                    analysis_mode="cross_sectional", use_dynamic_pool=True,
                    stock_pools_by_period=base_pools, dynamic_pool_mode="factor",
                )
                res = verify_factor_causality(fac, n_truncations=1, n_pit_samples=1, seed=7, cache_dir=cdir_rev, use_cache=True)
                return res, dict(fac._causal_gate_scope), build_causal_gate_scope(fac)

        warm, before_scope, _ = _verify_same_db()
        assert warm.ok and warm.cache_hit is True and cold_runs[0] == 0
        with duckdb.connect(str(rev_db)) as rw_conn:
            advance_revision(rw_conn)
        cold, after_scope, expected_after = _verify_same_db()
        assert cold.ok and cold.cache_hit is False and cold_runs[0] == 1
        assert after_scope == expected_after
        assert {k for k in before_scope if before_scope[k] != after_scope[k]} == {"data_revision"}
        return

    cdir = tmp_path / "gate_cache"
    (cdir / "causal_gate_v2").mkdir(parents=True)
    cache_file = cdir / "causal_gate_v2" / cf_trim.name
    shutil.copy2(cf_trim, cache_file)

    if perturbation.startswith("tamper_"):
        pl = json.loads(cache_file.read_text(encoding="utf-8"))
        if perturbation == "tamper_duplicate_scope_key":
            raw = json.dumps(pl)
            duplicate = raw.replace('"causal_gate_scope": {', '"causal_gate_scope": {"data_revision": "stale", ', 1)
            assert duplicate != raw and json.loads(duplicate) == pl
            cache_file.write_text(duplicate, encoding="utf-8")
        else:
            if perturbation == "tamper_missing_scope_field":
                del pl["causal_gate_scope"]
            elif perturbation == "tamper_null_scope":
                pl["causal_gate_scope"] = None
            elif perturbation == "tamper_missing_one_scope_key":
                del pl["causal_gate_scope"]["data_revision"]
            elif perturbation == "tamper_extra_scope_key":
                pl["causal_gate_scope"]["rogue"] = "1"
            elif perturbation == "tamper_mutated_scope_value":
                pl["causal_gate_scope"]["end_date"] = days[-1]
            cache_file.write_text(json.dumps(pl), encoding="utf-8")

    with duckdb.connect(str(base_db), read_only=True) as conn:
        slot2 = build_cn_equity_bars(conn, frequency="1d")
        start_s = days[1] if perturbation == "start_date" else days[0]
        end_s = days[-1] if perturbation == "end_date" else days[-2]
        dyn_mode = "raw" if perturbation == "dynamic_pool_mode" else "factor"
        pools2 = {days[0]: insts, days[5]: insts} if perturbation == "stock_pools_hash" else base_pools
        f2 = cls(
            None, "g3_base", start_s, end_s, stock_pool=insts, slot=slot2,
            data_frequency="1d", analysis_mode="cross_sectional",
            use_dynamic_pool=True, stock_pools_by_period=pools2, dynamic_pool_mode=dyn_mode,
        )
        if perturbation == "calendar_hash":
            f2.calendar_hash = "mutated_calendar_hash_g3"
        g2 = verify_factor_causality(f2, n_truncations=1, n_pit_samples=1, seed=7, cache_dir=cdir, use_cache=True)
        assert g2.ok and g2.cache_hit is False and cold_runs[0] == 1
        assert f2._causal_gate_scope == build_causal_gate_scope(f2)


# ---------------------------------------------------------------------------
# NERE-3551 (F1): read-only native market_db_profile reliable data revision
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def _nere3551_f1_ro_env_mod(tmp_path_factory: pytest.TempPathFactory):
    """Build synthetic cn_equity_bars DB with embedded market_db_profile and NO meta.cache_revision."""
    from backtest_and_analysis.evaluation import causal_gate_cache as cgc
    from fixtures.native_cn_equity_mini import INSTRUMENTS, OPEN_DAYS, build_native_cn_equity_mini_db
    from slots.cn_equity_bars import build_cn_equity_bars

    root = tmp_path_factory.mktemp("nere3551_f1")
    db_path = root / "ro_native_no_rev.duckdb"
    build_native_cn_equity_mini_db(db_path, include_5m=False)
    with duckdb.connect(str(db_path)) as conn:
        conn.execute("DROP TABLE IF EXISTS meta.cache_revision")
    cls = _load_nere3541_g3_factor_cls(root / "f1_factor.py")
    days = [d.isoformat() for d in OPEN_DAYS]
    insts = list(INSTRUMENTS[:3])
    pools = {days[0]: insts[:2], days[5]: insts}
    # Pre-warm AST closure lru_cache and reference pit_replay output once per module to keep each test <2s.
    with duckdb.connect(str(db_path), read_only=True) as conn:
        slot = build_cn_equity_bars(conn, frequency="1d")
        ref = cls(
            None, "f1a_ref", days[0], days[-1], stock_pool=insts, slot=slot,
            data_frequency="1d", analysis_mode="cross_sectional",
            use_dynamic_pool=True, stock_pools_by_period=pools, dynamic_pool_mode="factor",
            slot_execution_mode="pit_replay",
        )
        cgc._collect_factor_sources(ref)
        ref_vals = ref.get_factor_values(force_recalculate=True)
    return db_path, days, insts, cls, pools, ref_vals


def test_nere3551_f1a_readonly_profile_unlocks_one_pass_and_gate_cache(
    _nere3551_f1_ro_env_mod, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NERE-3551 F1-a (I1/I7): controlled RO native DB without meta.cache_revision unlocks one_pass and causal_gate_v2 cache."""
    from backtest_and_analysis.evaluation import causal_gate_cache as cgc
    from slots.cn_equity_bars import build_cn_equity_bars
    from utils.factor_core.slot_execution_mode import (
        CAUSAL_GATE_SCOPE_KEYS, build_causal_gate_scope, resolve_reliable_data_revision,
    )
    from utils.market_db.bindings import open_market_db

    db_path, days, insts, cls, pools, vals_ref = _nere3551_f1_ro_env_mod
    monkeypatch.setattr(cgc, "_parse_repo_infra_imports", lambda *_: ())
    cdir = tmp_path / "gate_cache"
    cold_runs = _track_cold_gates(monkeypatch)
    with open_market_db(db_path) as (conn, _, _):
        slot = build_cn_equity_bars(conn, frequency="1d")
        kw = dict(
            stock_pool=insts, slot=slot, data_frequency="1d", analysis_mode="cross_sectional",
            use_dynamic_pool=True, stock_pools_by_period=pools, dynamic_pool_mode="factor",
        )
        f1 = cls(None, "f1a", days[0], days[-1], **kw)
        rev = resolve_reliable_data_revision(f1, slot)
        assert rev is not None and rev[0][0][2].startswith("readonly_profile_v1:")

        g1 = verify_factor_causality(f1, n_truncations=1, n_pit_samples=1, seed=7, cache_dir=cdir, use_cache=True)
        assert g1.ok and g1.cache_hit is False and cold_runs[0] == 1
        assert g1.resolved_mode == "vectorized" and g1.resolved_reason == "dynamic_pit_one_pass"
        assert isinstance(f1._causal_gate_scope, dict) and set(f1._causal_gate_scope) == set(CAUSAL_GATE_SCOPE_KEYS)
        assert len(list((cdir / "causal_gate_v2").glob("*.json"))) == 1

        c1 = [0]
        orig1 = f1.calculate_factor
        f1.calculate_factor = lambda d: (c1.__setitem__(0, c1[0] + 1) or orig1(d))
        vals_cold = f1.get_factor_values(force_recalculate=True)
        assert c1[0] == 1 and f1.last_slot_execution_mode == "vectorized"
        assert f1.last_performance_metrics["pit_execution_mode"] == "one_pass"
        pd.testing.assert_frame_equal(vals_cold, vals_ref, check_exact=False, atol=1e-9, rtol=1e-7)

        f2 = cls(None, "f1a", days[0], days[-1], **kw)
        g2 = verify_factor_causality(f2, n_truncations=1, n_pit_samples=1, seed=7, cache_dir=cdir, use_cache=True)
        assert g2.ok and g2.cache_hit is True and cold_runs[0] == 1
        assert f2._causal_gate_scope == build_causal_gate_scope(f2)
        assert f2._causal_gate_unfiltered_union_verified is True
        c2 = [0]
        orig2 = f2.calculate_factor
        f2.calculate_factor = lambda d: (c2.__setitem__(0, c2[0] + 1) or orig2(d))
        vals_warm = f2.get_factor_values(force_recalculate=True)
        assert c2[0] == 1 and f2.last_slot_execution_mode == "vectorized"
        assert f2.last_performance_metrics["pit_execution_mode"] == "one_pass"
        pd.testing.assert_frame_equal(vals_warm, vals_ref, check_exact=False, atol=1e-9, rtol=1e-7)
        c2[0] = 0
        f2.get_factor_values_unfiltered(force_recalculate=True)
        assert c2[0] == 1 and f2.last_slot_execution_mode == "vectorized"
        assert f2.last_performance_metrics["pit_execution_mode"] == "one_pass"


def test_nere3551_f1b_readonly_profile_invalidates_on_data_mutation(
    _nere3551_f1_ro_env_mod, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NERE-3551 F1-b (I1): mutating market_bars_1d invalidates readonly_profile_v1 token, gate cache, and stale scope."""
    import shutil
    from backtest_and_analysis.evaluation import causal_gate_cache as cgc
    from slots.cn_equity_bars import build_cn_equity_bars
    from utils.factor_core.slot_execution_mode import resolve_reliable_data_revision, resolve_slot_execution_mode
    from utils.market_db.bindings import open_market_db

    src_db, days, insts, cls, pools, _ = _nere3551_f1_ro_env_mod
    # Skip transitive AST walking here (covered separately in test_gate_cache_invalidates_on_transitive_infra_helper_edit)
    # so running 2 cold verify_factor_causality calls stays well under the 2s unit test budget.
    monkeypatch.setattr(cgc, "_parse_repo_infra_imports", lambda *_: ())
    db_path = tmp_path / "f1b_mut.duckdb"
    shutil.copy2(src_db, db_path)
    cdir = tmp_path / "gate_cache"
    cold_runs = _track_cold_gates(monkeypatch)

    with open_market_db(db_path) as (conn_ro, _, _):
        slot1 = build_cn_equity_bars(conn_ro, frequency="1d")
        f1 = cls(
            None, "f1b", days[0], days[-1], stock_pool=insts, slot=slot1, data_frequency="1d",
            analysis_mode="cross_sectional", use_dynamic_pool=True,
            stock_pools_by_period=pools, dynamic_pool_mode="factor",
        )
        rev_before = resolve_reliable_data_revision(f1, slot1)
        g1 = verify_factor_causality(f1, n_truncations=1, n_pit_samples=1, seed=7, cache_dir=cdir, use_cache=True)
        assert g1.ok and g1.cache_hit is False and cold_runs[0] == 1
        old_scope = dict(f1._causal_gate_scope)

    # Mutate market_bars_1d in RW mode while keeping main.market_db_profile completely unchanged.
    with duckdb.connect(str(db_path)) as conn_rw:
        conn_rw.execute("UPDATE main.market_bars_1d SET close = close * 1.05, high = high * 1.05")

    with open_market_db(db_path) as (conn_ro2, _, _):
        slot2 = build_cn_equity_bars(conn_ro2, frequency="1d")
        f2 = cls(
            None, "f1b", days[0], days[-1], stock_pool=insts, slot=slot2, data_frequency="1d",
            analysis_mode="cross_sectional", use_dynamic_pool=True,
            stock_pools_by_period=pools, dynamic_pool_mode="factor",
        )
        rev_after = resolve_reliable_data_revision(f2, slot2)
        assert rev_before is not None and rev_after is not None and rev_after != rev_before

        # Stale _causal_gate_scope from before mutation must be rejected with data_revision mismatch.
        f2._causal_gate_passed = True
        f2._causal_gate_price_scale_invariant = True
        f2._causal_gate_scope = old_scope
        mode, reason = resolve_slot_execution_mode(f2, FactorBase, bar_grid=True)
        assert mode == "pit_replay" and "causal_gate_scope_mismatch:data_revision" in reason

        g2 = verify_factor_causality(f2, n_truncations=1, n_pit_samples=1, seed=7, cache_dir=cdir, use_cache=True)
        assert g2.ok and g2.cache_hit is False and cold_runs[0] == 2


@pytest.mark.parametrize(
    "neg_case",
    [
        "writable_ro_false", "wal_present", "symlink_wal_present", "legacy_no_profile",
        "manual_source_revision_writable", "concurrent_stat_change", "untracked_raw_connect",
    ],
)
def test_nere3551_f1c_readonly_profile_negative_matrix_fail_closed(
    _nere3551_f1_ro_env_mod, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture, neg_case: str,
) -> None:
    """NERE-3551 F1-c (I1): writable, WAL, missing profile, manual source_revision, race, or raw connect fail closed."""
    import logging
    import os
    import shutil
    from backtest_and_analysis.evaluation import causal_gate_cache as cgc
    from slots.cn_equity_bars import build_cn_equity_bars
    from utils.data_store import open_readonly_duckdb
    from utils.factor_core.slot_execution_mode import resolve_reliable_data_revision

    src_db, days, insts, cls, pools, _ = _nere3551_f1_ro_env_mod
    monkeypatch.setattr(cgc, "_parse_repo_infra_imports", lambda *_: ())
    cdir = tmp_path / "gate_cache"
    db_path = tmp_path / f"f1c_{neg_case}.duckdb"
    shutil.copy2(src_db, db_path)

    if neg_case == "legacy_no_profile":
        with duckdb.connect(str(db_path)) as conn_rw:
            conn_rw.execute("DROP TABLE main.market_db_profile")
        cgc._WARNED_MISSING_CACHE_REVISION.discard(f"path:{db_path.resolve()}")
        with open_readonly_duckdb(db_path) as conn_ro:
            # Build a legacy-style factor directly bound to conn_ro (no embedded market_db_profile).
            fac = cls(
                conn_ro, "f1c_legacy", days[0], days[-1], stock_pool=insts,
                cache_dir=str(cdir), data_bindings={},
            )
            assert resolve_reliable_data_revision(fac, None) is None
            key_kw = dict(
                schema_version=CAUSAL_GATE_SCHEMA_VERSION, requested_mode="auto", candidate_mode="vectorized",
                n_truncations=1, n_pit_samples=1, seed=7, rtol=1e-10, atol=1e-12, on_failure="reject",
                chunk_size=None, has_pit_fallback=False, has_rev=False, rev_reason="test",
            )
            with caplog.at_level(logging.WARNING, logger=cgc.__name__):
                assert cgc.build_causal_gate_cache_key(fac, **key_kw) is None
                assert cgc.build_causal_gate_cache_key(fac, **key_kw) is None
            warns = [r.getMessage() for r in caplog.records if "python -m utils.data_revision --database" in r.getMessage()]
            assert len(warns) == 1
        assert not (cdir / "causal_gate_v2").exists()
        return

    open_path = db_path
    if neg_case == "symlink_wal_present":
        link_path = tmp_path / "link_f1c.duckdb"
        link_path.symlink_to(db_path)
        open_path = link_path

    read_only = neg_case not in ("writable_ro_false", "manual_source_revision_writable")
    if neg_case == "concurrent_stat_change":
        orig_fstat = os.fstat
        target_ino = db_path.stat().st_ino
        fstat_calls = [0]

        def _mutating_fstat(fd: int):
            st = orig_fstat(fd)
            if st.st_ino == target_ino:
                fstat_calls[0] += 1
                if fstat_calls[0] % 2 == 0:
                    vals = list(st)
                    vals[6] = int(st.st_size) + 1
                    return os.stat_result(vals)
            return st

        monkeypatch.setattr(os, "fstat", _mutating_fstat)

    conn_ctx = (
        open_readonly_duckdb(open_path)
        if (read_only and neg_case != "untracked_raw_connect")
        else duckdb.connect(str(open_path), read_only=read_only)
    )
    if neg_case == "untracked_raw_connect":
        cgc._WARNED_MISSING_CACHE_REVISION.discard(f"path:{db_path.resolve()}")
    with conn_ctx as conn:
        if neg_case in ("wal_present", "symlink_wal_present"):
            Path(f"{open_path}.wal").write_bytes(b"pending-wal")
        slot = build_cn_equity_bars(conn, frequency="1d")
        kw = dict(
            stock_pool=insts, slot=slot, data_frequency="1d", analysis_mode="cross_sectional",
            use_dynamic_pool=True, stock_pools_by_period=pools, dynamic_pool_mode="factor",
        )
        if neg_case == "manual_source_revision_writable":
            kw["source_revision"] = "manual_override"
        fac = cls(None, f"f1c_{neg_case}", days[0], days[-1], **kw)
        try:
            assert resolve_reliable_data_revision(fac, slot) is None
            with caplog.at_level(logging.WARNING, logger=cgc.__name__):
                gate = verify_factor_causality(fac, n_truncations=1, n_pit_samples=1, seed=7, cache_dir=cdir, use_cache=True)
            if neg_case == "untracked_raw_connect":
                warns = [r.getMessage() for r in caplog.records if "python -m utils.data_revision --database" in r.getMessage()]
                assert len(warns) == 1
            assert gate.ok and gate.cache_hit is False and gate.resolved_mode == "pit_replay"
            assert getattr(fac, "_causal_gate_scope", None) is None
            assert not (cdir / "causal_gate_v2").exists()
            fac.get_factor_values(force_recalculate=True)
            assert fac.last_slot_execution_mode == "pit_replay"
            assert fac.last_performance_metrics["pit_execution_mode"] == "pit_replay"
        finally:
            fac.close()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX open-file replacement")
@pytest.mark.parametrize("check_before_replace", [True, False])
def test_nere3551_revision_tracks_open_snapshot(_nere3551_f1_ro_env_mod, tmp_path, check_before_replace: bool):
    """NERE-3551 Gate 1 R3 P0-1 (I1): controlled RO pin rejects replaced open snapshot on both branches; raw connect always returns None."""
    import shutil
    from types import SimpleNamespace
    from utils.data_store import open_readonly_duckdb
    from utils.factor_core.slot_execution_mode import resolve_reliable_data_revision

    src, *_ = _nere3551_f1_ro_env_mod
    live, staged = tmp_path / "live.duckdb", tmp_path / "staged.duckdb"
    shutil.copyfile(src, live)
    shutil.copyfile(src, staged)
    with duckdb.connect(str(staged)) as conn:
        conn.execute("UPDATE main.market_bars_1d SET close = close * 2")
    sql = "SELECT sum(close) FROM main.market_bars_1d"
    with open_readonly_duckdb(live) as old:
        factor = SimpleNamespace(db_connection=old)
        if check_before_replace:
            assert resolve_reliable_data_revision(factor, None) is not None
        staged.replace(live)
        old_value = old.execute(sql).fetchone()[0]
        old_rev = resolve_reliable_data_revision(factor, None)
    with open_readonly_duckdb(live) as new:
        assert new.execute(sql).fetchone()[0] != old_value
        new_rev = resolve_reliable_data_revision(SimpleNamespace(db_connection=new), None)
    assert new_rev is not None
    assert old_rev is None

    # Untracked raw duckdb.connect() must always fail closed for both old and new connections.
    live2, staged2 = tmp_path / "live_raw.duckdb", tmp_path / "staged_raw.duckdb"
    shutil.copyfile(src, live2)
    shutil.copyfile(src, staged2)
    with duckdb.connect(str(live2), read_only=True) as raw_old:
        staged2.replace(live2)
        assert resolve_reliable_data_revision(SimpleNamespace(db_connection=raw_old), None) is None
    with duckdb.connect(str(live2), read_only=True) as raw_new:
        assert resolve_reliable_data_revision(SimpleNamespace(db_connection=raw_new), None) is None


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX symlink fixture")
@pytest.mark.parametrize("mode", ["same_dir_external", "cross_dir_controlled"])
def test_nere3551_external_connection_alias_wal(_nere3551_f1_ro_env_mod, tmp_path, mode: str):
    """NERE-3551 Gate 1 R3 P1-1 (I1): external raw connect and controlled symlink WAL both fail closed."""
    import shutil
    from types import SimpleNamespace
    from slots.cn_equity_bars import build_cn_equity_bars
    from utils.data_store import open_readonly_duckdb
    from utils.factor_core.slot_execution_mode import resolve_reliable_data_revision

    src, *_ = _nere3551_f1_ro_env_mod
    live = tmp_path / "live.duckdb"
    shutil.copyfile(src, live)
    if mode == "same_dir_external":
        alias = tmp_path / "alias.duckdb"
        alias.symlink_to(live)
        ctx = duckdb.connect(str(alias), read_only=True)
    else:
        alias_dir = tmp_path / "aliases"
        alias_dir.mkdir()
        alias = alias_dir / "alias.duckdb"
        alias.symlink_to(live)
        ctx = open_readonly_duckdb(alias)
    with ctx as conn:
        slot = build_cn_equity_bars(conn, frequency="1d")
        Path(f"{alias}.wal").touch()
        missing = []
        rev = resolve_reliable_data_revision(
            SimpleNamespace(), slot, on_missing_revision=lambda *_a, **_kw: missing.append(True),
        )
    assert rev is None
    assert missing


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX symlink fixture")
def test_nere3551_market_db_alias_wal(_nere3551_f1_ro_env_mod, tmp_path):
    """NERE-3551 Gate 1 R3 P1-1 (I1): open_market_db preserves cross-dir symlink alias for WAL rejection."""
    import shutil
    from types import SimpleNamespace
    from slots.cn_equity_bars import build_cn_equity_bars
    from utils.factor_core.slot_execution_mode import resolve_reliable_data_revision
    from utils.market_db.bindings import open_market_db

    src, *_ = _nere3551_f1_ro_env_mod
    live = tmp_path / "live.duckdb"
    shutil.copyfile(src, live)
    aliases = tmp_path / "aliases"
    aliases.mkdir()
    alias = aliases / "alias.duckdb"
    alias.symlink_to(live)
    with open_market_db(alias) as (conn, _, _):
        slot = build_cn_equity_bars(conn, frequency="1d")
        Path(f"{alias}.wal").touch()
        missing = []
        rev = resolve_reliable_data_revision(
            SimpleNamespace(), slot, on_missing_revision=lambda *_a, **_kw: missing.append(True),
        )
    assert rev is None
    assert missing


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX open-file replacement")
@pytest.mark.parametrize("opener", ["open_readonly_duckdb", "open_market_db"])
def test_nere3551_reopen_during_replace(_nere3551_f1_ro_env_mod, tmp_path, opener: str):
    """NERE-3551 Gate 1 R4 P0-1 (I1): overlapping controlled reopen after atomic replace must fail closed."""
    import shutil
    from contextlib import contextmanager
    from types import SimpleNamespace
    from utils.data_store import open_readonly_duckdb
    from utils.factor_core.slot_execution_mode import resolve_reliable_data_revision
    from utils.market_db.bindings import open_market_db

    @contextmanager
    def _open_conn(path: Path):
        if opener == "open_readonly_duckdb":
            with open_readonly_duckdb(path) as conn:
                yield conn
        else:
            with open_market_db(path) as (conn, _, _):
                yield conn

    def observe(conn):
        total = conn.execute("SELECT sum(close) FROM main.market_bars_1d").fetchone()[0]
        return total, resolve_reliable_data_revision(SimpleNamespace(db_connection=conn), None)

    src, *_ = _nere3551_f1_ro_env_mod
    live, staged = tmp_path / "live.duckdb", tmp_path / "staged.duckdb"
    shutil.copyfile(src, live)
    shutil.copyfile(src, staged)
    with duckdb.connect(str(staged)) as writer:
        writer.execute("UPDATE main.market_bars_1d SET close = close * 2")
    with _open_conn(live):
        staged.replace(live)
        with _open_conn(live) as overlap:
            overlap_sum, overlap_rev = observe(overlap)
    with _open_conn(live) as fresh:
        fresh_sum, fresh_rev = observe(fresh)
    assert fresh_rev is not None
    assert overlap_sum != fresh_sum
    assert overlap_rev is None


def test_nere3551_concurrent_readonly_shares_valid_token(_nere3551_f1_ro_env_mod, tmp_path):
    """NERE-3551 Gate 1 R4 P0-1 (I1): concurrent controlled RO opens on unchanged DB share one valid token."""
    import shutil
    from types import SimpleNamespace
    from utils.data_store import open_readonly_duckdb
    from utils.factor_core.slot_execution_mode import resolve_reliable_data_revision
    from utils.market_db.bindings import open_market_db

    src, *_ = _nere3551_f1_ro_env_mod
    live = tmp_path / "live.duckdb"
    shutil.copyfile(src, live)
    with open_readonly_duckdb(live) as conn_a, open_readonly_duckdb(live) as conn_b:
        rev_a = resolve_reliable_data_revision(SimpleNamespace(db_connection=conn_a), None)
        rev_b = resolve_reliable_data_revision(SimpleNamespace(db_connection=conn_b), None)
        with open_market_db(live) as (conn_c, _, _):
            rev_c = resolve_reliable_data_revision(SimpleNamespace(db_connection=conn_c), None)
    assert rev_a is not None
    assert rev_a == rev_b == rev_c
    assert str(rev_a[0][0][2]).startswith("readonly_profile_v1:")


# ---------------------------------------------------------------------------
# NERE-3560: built-in slice & stdlib collections.abc causal gate cache keys
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def _nere3560_warm_shared_mods():
    """Pre-import shared helper modules once per module to keep per-test runtime <2s."""
    import factors._shared.fundamental_ttm  # noqa: F401
    import factors._shared.panel_ops  # noqa: F401


def _nere3560_cache_key(fac: FactorBase) -> str | None:
    from backtest_and_analysis.evaluation.causal_gate_cache import build_causal_gate_cache_key

    return build_causal_gate_cache_key(
        fac,
        schema_version=CAUSAL_GATE_SCHEMA_VERSION,
        requested_mode="auto",
        candidate_mode="vectorized",
        n_truncations=1,
        n_pit_samples=1,
        seed=7,
        rtol=1e-10,
        atol=1e-12,
        on_failure="reject",
        chunk_size=None,
        has_pit_fallback=False,
        has_rev=True,
        rev_reason="dynamic_pit",
    )


@pytest.mark.parametrize("variant", ["panel_ops", "slice_default_invalidation"])
def test_nere3560_c_slice_1_panel_ops_and_slice_default_cache_hit_and_invalidation(
    _nere3551_f1_ro_env_mod, _nere3560_warm_shared_mods, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, variant: str,
) -> None:
    """NERE-3560 C-slice-1 (I1): panel_ops slice(None) & slice(0,10,2) default hit cache, unlock one_pass, and invalidate on edit."""
    from backtest_and_analysis.evaluation import causal_gate_cache as cgc
    from backtest_and_analysis.factor_loader import FactorLoader
    from slots.cn_equity_bars import build_cn_equity_bars
    from utils.factor_core.slot_execution_mode import build_causal_gate_scope
    from utils.market_db.bindings import open_market_db

    db_path, days, insts, _, pools, _ = _nere3551_f1_ro_env_mod
    monkeypatch.setattr(cgc, "_parse_repo_infra_imports", lambda *_: ())
    cdir = tmp_path / "gate_cache"
    cold_runs = _track_cold_gates(monkeypatch)
    fpy = tmp_path / f"nere3560_slice_{variant}.py"
    if variant == "panel_ops":
        src_v1 = (
            "from factors._shared.panel_ops import calculate_observed_panel\n"
            "from utils.factor_base import FactorBase\n"
            "class SlicePanelOpsFactor(FactorBase):\n"
            "    CAUSAL_VECTORIZED = True\n"
            "    def calculate_factor(self, data):\n"
            "        _ = calculate_observed_panel\n"
            "        ordered = data.sort_values(['instrument_id', 'timestamp_utc'])\n"
            "        vals = ordered.groupby('instrument_id', sort=False)['close'].pct_change(fill_method=None)\n"
            "        return ordered[['timestamp_utc', 'instrument_id']].assign(factor_value=vals).reindex(data.index)\n"
        )
    else:
        src_v1 = (
            "from utils.factor_base import FactorBase\n"
            "def _slice_helper(win=slice(0, 10, 2)):\n"
            "    return win\n"
            "class SliceDefaultFactor(FactorBase):\n"
            "    CAUSAL_VECTORIZED = True\n"
            "    def calculate_factor(self, data):\n"
            "        _ = _slice_helper()\n"
            "        ordered = data.sort_values(['instrument_id', 'timestamp_utc'])\n"
            "        vals = ordered.groupby('instrument_id', sort=False)['close'].pct_change(fill_method=None)\n"
            "        return ordered[['timestamp_utc', 'instrument_id']].assign(factor_value=vals).reindex(data.index)\n"
        )
    fpy.write_text(src_v1, encoding="utf-8")
    cls1 = FactorLoader.load_factor_class_from_file(str(fpy))[0]

    with open_market_db(db_path) as (conn, _, _):
        slot = build_cn_equity_bars(conn, frequency="1d")
        kw = dict(
            stock_pool=insts, slot=slot, data_frequency="1d", analysis_mode="cross_sectional",
            use_dynamic_pool=True, stock_pools_by_period=pools, dynamic_pool_mode="factor",
        )
        f1 = cls1(None, "s1", days[0], days[-1], **kw)
        g1 = verify_factor_causality(f1, n_truncations=1, n_pit_samples=1, seed=7, cache_dir=cdir, use_cache=True)
        assert g1.ok and g1.cache_hit is False and cold_runs[0] == 1
        assert g1.resolved_reason == "dynamic_pit_one_pass"
        cache_files_1 = list((cdir / "causal_gate_v2").glob("*.json"))
        assert len(cache_files_1) == 1
        key1 = cache_files_1[0].stem
        assert len(key1) == 64

        f2 = cls1(None, "s1", days[0], days[-1], **kw)
        g2 = verify_factor_causality(f2, n_truncations=1, n_pit_samples=1, seed=7, cache_dir=cdir, use_cache=True)
        assert g2.ok and g2.cache_hit is True and cold_runs[0] == 1
        assert f2._causal_gate_scope == build_causal_gate_scope(f2)
        calls = [0]
        orig = f2.calculate_factor
        f2.calculate_factor = lambda d: (calls.__setitem__(0, calls[0] + 1) or orig(d))
        f2.get_factor_values(force_recalculate=True)
        assert calls[0] == 1 and f2.last_slot_execution_mode == "vectorized"
        assert f2.last_performance_metrics["pit_execution_mode"] == "one_pass"

        if variant == "slice_default_invalidation":
            # Mutate live helper __defaults__ in-place (unchanged file/class/params) to isolate slice fingerprinting.
            helper = sys.modules[cls1.__module__]._slice_helper
            monkeypatch.setattr(helper, "__defaults__", (slice(0, 20, 2),))
            f3 = cls1(None, "s1", days[0], days[-1], **kw)
            g3 = verify_factor_causality(f3, n_truncations=1, n_pit_samples=1, seed=7, cache_dir=cdir, use_cache=True)
            assert g3.ok and g3.cache_hit is False and cold_runs[0] == 2
            keys_after = {p.stem for p in (cdir / "causal_gate_v2").glob("*.json")}
            assert len(keys_after) == 2 and key1 in keys_after
            assert all(len(k) == 64 for k in keys_after)


@pytest.mark.parametrize("pos", ["start", "stop", "step"])
def test_nere3560_c_slice_2_unsupported_slice_operand_fail_closed(
    _nere3551_f1_ro_env_mod, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pos: str,
) -> None:
    """NERE-3560 C-slice-2 (I1): slice containing unsupported custom object raises TypeError and fails closed to None."""
    from backtest_and_analysis.evaluation import causal_gate_cache as cgc
    from backtest_and_analysis.factor_loader import FactorLoader
    from slots.cn_equity_bars import build_cn_equity_bars
    from utils.market_db.bindings import open_market_db

    class _CustomUnsupportedObj:
        pass

    bad = (
        slice(_CustomUnsupportedObj(), None, None)
        if pos == "start"
        else (slice(None, _CustomUnsupportedObj(), None) if pos == "stop" else slice(None, None, _CustomUnsupportedObj()))
    )
    with pytest.raises(TypeError, match=r"Unsupported live object.*_CustomUnsupportedObj"):
        cgc._LiveFingerprinter(None, {}).fingerprint(bad)

    db_path, days, insts, _, pools, _ = _nere3551_f1_ro_env_mod
    monkeypatch.setattr(cgc, "_parse_repo_infra_imports", lambda *_: ())
    cdir = tmp_path / "gate_cache"
    fpy = tmp_path / f"nere3560_bad_slice_{pos}.py"
    slice_expr = (
        "slice(_BadObj(), None, None)"
        if pos == "start"
        else ("slice(None, _BadObj(), None)" if pos == "stop" else "slice(None, None, _BadObj())")
    )
    fpy.write_text(
        "from utils.factor_base import FactorBase\n"
        "class _BadObj: pass\n"
        f"def _bad_default(win={slice_expr}): return win\n"
        "class BadSliceFactor(FactorBase):\n"
        "    CAUSAL_VECTORIZED = True\n"
        "    def calculate_factor(self, data):\n"
        "        _ = _bad_default()\n"
        "        ordered = data.sort_values(['instrument_id', 'timestamp_utc'])\n"
        "        vals = ordered.groupby('instrument_id', sort=False)['close'].pct_change(fill_method=None)\n"
        "        return ordered[['timestamp_utc', 'instrument_id']].assign(factor_value=vals).reindex(data.index)\n",
        encoding="utf-8",
    )
    cls = FactorLoader.load_factor_class_from_file(str(fpy))[0]
    with open_market_db(db_path) as (conn, _, _):
        slot = build_cn_equity_bars(conn, frequency="1d")
        fac = cls(
            None, "s2", days[0], days[-1], stock_pool=insts, slot=slot, data_frequency="1d",
            analysis_mode="cross_sectional", use_dynamic_pool=True,
            stock_pools_by_period=pools, dynamic_pool_mode="factor",
        )
        assert _nere3560_cache_key(fac) is None
        g = verify_factor_causality(fac, n_truncations=1, n_pit_samples=1, seed=7, cache_dir=cdir, use_cache=True)
        assert g.ok and g.cache_hit is False
        assert not (cdir / "causal_gate_v2").exists()


@pytest.mark.parametrize("variant", ["fundamental_ttm_abc", "local_subclass_invalidation"])
def test_nere3560_c_abc_1_collections_abc_and_local_subclass_fingerprinting(
    _nere3551_f1_ro_env_mod, _nere3560_warm_shared_mods, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, variant: str,
) -> None:
    """NERE-3560 C-abc-1 (I1): stdlib collections.abc Sequence/Mapping cache cleanly; local subclasses & spoofs stay fail-closed."""
    import collections.abc
    from backtest_and_analysis.evaluation import causal_gate_cache as cgc
    from backtest_and_analysis.factor_loader import FactorLoader
    from slots.cn_equity_bars import build_cn_equity_bars
    from utils.factor_core.slot_execution_mode import build_causal_gate_scope
    from utils.market_db.bindings import open_market_db

    if variant == "fundamental_ttm_abc":
        fp = cgc._LiveFingerprinter(None, {})
        seq_fp = fp.fingerprint(collections.abc.Sequence)
        map_fp = fp.fingerprint(collections.abc.Mapping)
        assert seq_fp[:2] == ["stdlib_abc", ["ext_type", "collections.abc.Sequence"]]
        assert map_fp[:2] == ["stdlib_abc", ["ext_type", "collections.abc.Mapping"]]
        spoof = type("Sequence", (), {"__module__": "collections.abc"})
        assert fp.fingerprint(spoof)[0] == "local_type"
        with monkeypatch.context() as m:
            m.setattr(cgc, "_classify_py_path", lambda p: (True, p))
            with pytest.raises(TypeError, match="Dynamic non-disk code object"):
                cgc._LiveFingerprinter(None, {}).fingerprint(collections.abc.Sequence)

    db_path, days, insts, _, pools, _ = _nere3551_f1_ro_env_mod
    monkeypatch.setattr(cgc, "_parse_repo_infra_imports", lambda *_: ())
    cdir = tmp_path / "gate_cache"
    cold_runs = _track_cold_gates(monkeypatch)
    fpy = tmp_path / f"nere3560_abc_{variant}.py"
    if variant == "fundamental_ttm_abc":
        src_v1 = (
            "from collections.abc import Mapping, Sequence\n"
            "from factors._shared.fundamental_ttm import compute_pit_ttm_panel\n"
            "from utils.factor_base import FactorBase\n"
            "class AbcFactor(FactorBase):\n"
            "    CAUSAL_VECTORIZED = True\n"
            "    def calculate_factor(self, data):\n"
            "        _ = (Mapping, Sequence, compute_pit_ttm_panel)\n"
            "        ordered = data.sort_values(['instrument_id', 'timestamp_utc'])\n"
            "        vals = ordered.groupby('instrument_id', sort=False)['close'].pct_change(fill_method=None)\n"
            "        return ordered[['timestamp_utc', 'instrument_id']].assign(factor_value=vals).reindex(data.index)\n"
        )
    else:
        src_v1 = (
            "from collections.abc import Mapping, Sequence\n"
            "from utils.factor_base import FactorBase\n"
            "class LocalSeq(Sequence):\n"
            "    def __init__(self, items): self._items = items\n"
            "    def __getitem__(self, i): return self._items[i] + 1\n"
            "    def __len__(self): return len(self._items)\n"
            "class AbcLocalSubFactor(FactorBase):\n"
            "    CAUSAL_VECTORIZED = True\n"
            "    def calculate_factor(self, data):\n"
            "        _ = (Mapping, Sequence, LocalSeq)\n"
            "        ordered = data.sort_values(['instrument_id', 'timestamp_utc'])\n"
            "        vals = ordered.groupby('instrument_id', sort=False)['close'].pct_change(fill_method=None)\n"
            "        return ordered[['timestamp_utc', 'instrument_id']].assign(factor_value=vals).reindex(data.index)\n"
        )
    fpy.write_text(src_v1, encoding="utf-8")
    cls1 = FactorLoader.load_factor_class_from_file(str(fpy))[0]
    mod1 = sys.modules[cls1.__module__]
    if variant == "local_subclass_invalidation":
        assert cgc._LiveFingerprinter(None, {}).fingerprint(mod1.LocalSeq)[0] == "local_type"

    with open_market_db(db_path) as (conn, _, _):
        slot = build_cn_equity_bars(conn, frequency="1d")
        kw = dict(
            stock_pool=insts, slot=slot, data_frequency="1d", analysis_mode="cross_sectional",
            use_dynamic_pool=True, stock_pools_by_period=pools, dynamic_pool_mode="factor",
        )
        f1 = cls1(None, "abc1", days[0], days[-1], **kw)
        g1 = verify_factor_causality(f1, n_truncations=1, n_pit_samples=1, seed=7, cache_dir=cdir, use_cache=True)
        assert g1.ok and g1.cache_hit is False and cold_runs[0] == 1
        assert g1.resolved_reason == "dynamic_pit_one_pass"
        cache_files = list((cdir / "causal_gate_v2").glob("*.json"))
        assert len(cache_files) == 1
        key1 = cache_files[0].stem
        assert len(key1) == 64

        f2 = cls1(None, "abc1", days[0], days[-1], **kw)
        g2 = verify_factor_causality(f2, n_truncations=1, n_pit_samples=1, seed=7, cache_dir=cdir, use_cache=True)
        assert g2.ok and g2.cache_hit is True and cold_runs[0] == 1
        assert f2._causal_gate_scope == build_causal_gate_scope(f2)

        if variant == "local_subclass_invalidation":
            # Mutate live LocalSeq.__getitem__.__code__ in-place (unchanged file/class/params) to isolate local_type fingerprinting.
            method = mod1.LocalSeq.__getitem__
            monkeypatch.setattr(method, "__code__", method.__code__.replace(co_consts=(None, 2)))
            f3 = cls1(None, "abc1", days[0], days[-1], **kw)
            g3 = verify_factor_causality(f3, n_truncations=1, n_pit_samples=1, seed=7, cache_dir=cdir, use_cache=True)
            assert g3.ok and g3.cache_hit is False and cold_runs[0] == 2
            keys_after = {p.stem for p in (cdir / "causal_gate_v2").glob("*.json")}
            assert len(keys_after) == 2 and key1 in keys_after
            assert all(len(k) == 64 for k in keys_after)


@pytest.mark.parametrize("reg_case", ["direct_register", "subclass_register", "mutated_subclasshook", "dynamic_spoof_register"])
def test_nere3560_stdlib_abc_registration_invalidates_fingerprint_and_cache(
    _nere3551_f1_ro_env_mod, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reg_case: str,
) -> None:
    """NERE-3560 Gate 1 R1 P1-1 (I1): runtime ABC.register() and __subclasshook__ mutation invalidate fingerprint and gate cache."""
    import gc
    from collections.abc import MutableSequence, Sequence
    from backtest_and_analysis.evaluation import causal_gate_cache as cgc
    from backtest_and_analysis.factor_loader import FactorLoader
    from slots.cn_equity_bars import build_cn_equity_bars
    from utils.market_db.bindings import open_market_db

    if reg_case == "mutated_subclasshook":
        monkeypatch.setattr(Sequence, "__subclasshook__", classmethod(lambda cls, C: NotImplemented))
        with pytest.raises(TypeError, match="Mutated stdlib ABC __subclasshook__"):
            cgc._LiveFingerprinter(None, {}).fingerprint(Sequence)
        return

    if reg_case == "dynamic_spoof_register":
        fake_str = type("str", (), {"__module__": "builtins"})
        try:
            Sequence.register(fake_str)
            with pytest.raises(TypeError, match="Dynamic ABC virtual subclass"):
                cgc._LiveFingerprinter(None, {}).fingerprint(Sequence)
        finally:
            del fake_str
            gc.collect()
        return

    if reg_case == "subclass_register":
        class SubSampleData:
            pass

        try:
            before = cgc._LiveFingerprinter(None, {}).fingerprint(Sequence)
            assert not issubclass(SubSampleData, Sequence)
            MutableSequence.register(SubSampleData)
            assert issubclass(SubSampleData, Sequence)
            after = cgc._LiveFingerprinter(None, {}).fingerprint(Sequence)
            assert before != after
        finally:
            del SubSampleData
            gc.collect()
        return

    # direct_register: Reviewer P1-1 minimal unit check + end-to-end verify_factor_causality(use_cache=True) invalidation.
    class SampleData:
        pass

    db_path, days, insts, _, pools, _ = _nere3551_f1_ro_env_mod
    monkeypatch.setattr(cgc, "_parse_repo_infra_imports", lambda *_: ())
    cdir = tmp_path / "gate_cache"
    cold_runs = _track_cold_gates(monkeypatch)
    fpy = tmp_path / "nere3560_abc_reg_factor.py"
    fpy.write_text(
        "from collections.abc import Sequence\n"
        "from utils.factor_base import FactorBase\n"
        "class RegProbe:\n"
        "    pass\n"
        "class AbcRegFactor(FactorBase):\n"
        "    CAUSAL_VECTORIZED = True\n"
        "    def calculate_factor(self, data):\n"
        "        lb = 2 if issubclass(RegProbe, Sequence) else 1\n"
        "        ordered = data.sort_values(['instrument_id', 'timestamp_utc'])\n"
        "        vals = ordered.groupby('instrument_id', sort=False)['close'].pct_change(periods=lb, fill_method=None)\n"
        "        return ordered[['timestamp_utc', 'instrument_id']].assign(factor_value=vals).reindex(data.index)\n",
        encoding="utf-8",
    )
    cls = FactorLoader.load_factor_class_from_file(str(fpy))[0]
    mod_name = cls.__module__
    reg_probe = sys.modules[mod_name].RegProbe
    f1 = f2 = f3 = None
    try:
        before = cgc._LiveFingerprinter(None, {}).fingerprint(Sequence)
        assert not issubclass(SampleData, Sequence)
        Sequence.register(SampleData)
        assert issubclass(SampleData, Sequence)
        try:
            after = cgc._LiveFingerprinter(None, {}).fingerprint(Sequence)
        except TypeError:
            pass
        else:
            assert before != after
        del SampleData
        gc.collect()

        with open_market_db(db_path) as (conn, _, _):
            slot = build_cn_equity_bars(conn, frequency="1d")
            kw = dict(
                stock_pool=insts, slot=slot, data_frequency="1d", analysis_mode="cross_sectional",
                use_dynamic_pool=True, stock_pools_by_period=pools, dynamic_pool_mode="factor",
            )
            f1 = cls(None, "abcreg", days[0], days[-1], **kw)
            g1 = verify_factor_causality(f1, n_truncations=1, n_pit_samples=1, seed=7, cache_dir=cdir, use_cache=True)
            assert g1.ok and g1.cache_hit is False and cold_runs[0] == 1
            f2 = cls(None, "abcreg", days[0], days[-1], **kw)
            g2 = verify_factor_causality(f2, n_truncations=1, n_pit_samples=1, seed=7, cache_dir=cdir, use_cache=True)
            assert g2.ok and g2.cache_hit is True and cold_runs[0] == 1

            Sequence.register(reg_probe)
            assert issubclass(reg_probe, Sequence)
            f3 = cls(None, "abcreg", days[0], days[-1], **kw)
            g3 = verify_factor_causality(f3, n_truncations=1, n_pit_samples=1, seed=7, cache_dir=cdir, use_cache=True)
            assert g3.ok and g3.cache_hit is False and cold_runs[0] == 2
            assert len(list((cdir / "causal_gate_v2").glob("*.json"))) == 2
    finally:
        sys.modules.pop(mod_name, None)
        f1 = f2 = f3 = cls = reg_probe = None
        gc.collect()


@pytest.mark.parametrize("case", [
    "bound_external_c_abc_cache",
    "unbound_external_spoof_rejected",
    "dynamic_non_disk_external_rejected",
    "registered_external_python_class_live_fingerprint",
])
def test_nere3565_external_abc_registered_c_type_and_spoof_guard(
    _nere3551_f1_ro_env_mod, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str,
) -> None:
    """NERE-3565 C-CI-1/C-CI-2 & R1 P0-1/P1-1 (I1): bound native C/PyO3 ABC targets cache cleanly without site-packages hashes; dynamic non-disk code fails closed; mutable external Python classes retain live fingerprints."""
    from abc import ABC
    import collections.abc
    import gc
    from logging import Filter
    from backtest_and_analysis.evaluation import causal_gate_cache as cgc
    from backtest_and_analysis.factor_loader import FactorLoader
    from slots.cn_equity_bars import build_cn_equity_bars
    from utils.market_db.bindings import open_market_db

    try:
        import referencing  # noqa: F401 - triggers rpds.HashTrieMap registration on Mapping when installed
        import rpds
        ext_mod = rpds
        real_ext_c = rpds.HashTrieMap
    except ImportError:
        import collections as ext_mod  # type: ignore[no-redef]
        real_ext_c = None

    if case == "registered_external_python_class_live_fingerprint":
        class Registry(ABC):
            pass

        Registry.register(Filter)
        helpers_py: dict[str, str] = {}
        before = cgc._LiveFingerprinter(None, helpers_py)._abc_registration_state(Registry)
        assert not any("site-packages" in p or "dist-packages" in p for p in helpers_py)
        monkeypatch.setattr(Filter.__init__, "__defaults__", ("review.namespace",))
        assert Filter().name == "review.namespace"
        assert cgc._LiveFingerprinter(None, {})._abc_registration_state(Registry) != before
        return

    if case == "dynamic_non_disk_external_rejected":
        ns: dict[str, object] = {}
        exec("def dyn_fn(self): return 42", ns)
        dyn_ext = type("_Nere3565DynExt", (), {"__module__": ext_mod.__name__, "dyn_fn": ns["dyn_fn"]})
        monkeypatch.setattr(ext_mod, "_Nere3565DynExt", dyn_ext, raising=False)
        with pytest.raises(TypeError, match="Dynamic non-disk code object cannot be cached"):
            cgc._LiveFingerprinter(None, {}).fingerprint(dyn_ext)
        try:
            collections.abc.Mapping.register(dyn_ext)
            with pytest.raises(TypeError, match="Dynamic non-disk code object cannot be cached"):
                cgc._LiveFingerprinter(None, {}).fingerprint(collections.abc.Mapping)
        finally:
            del dyn_ext
            gc.collect()
        return

    if case == "unbound_external_spoof_rejected":
        spoof_ext = type("UnboundExtC", (), {"__module__": ext_mod.__name__, "get": dict.get})
        helpers: dict[str, str] = {}
        with pytest.raises(TypeError, match="Unsupported live object.*method_descriptor"):
            cgc._LiveFingerprinter(None, helpers).fingerprint(spoof_ext)
        assert not any("site-packages" in p or "dist-packages" in p for p in helpers)
        try:
            collections.abc.Mapping.register(spoof_ext)
            with pytest.raises(TypeError, match="Unsupported live object.*method_descriptor"):
                cgc._LiveFingerprinter(None, {}).fingerprint(collections.abc.Mapping)
        finally:
            del spoof_ext
            gc.collect()

        def _local_method(self):
            return 1

        grafted = type("GraftedLocal", (), {"__module__": ext_mod.__name__, "fn": _local_method})
        monkeypatch.setattr(ext_mod, "GraftedLocal", grafted, raising=False)
        try:
            collections.abc.Mapping.register(grafted)
            fp_before = cgc._LiveFingerprinter(None, {}).fingerprint(collections.abc.Mapping)
            monkeypatch.setattr(_local_method, "__code__", _local_method.__code__.replace(co_consts=(None, 2)))
            fp_after = cgc._LiveFingerprinter(None, {}).fingerprint(collections.abc.Mapping)
            assert fp_before != fp_after
        finally:
            del grafted
            gc.collect()
        return

    sim_ext_c = type("_Nere3565SimExtC", (), {"__module__": ext_mod.__name__, "get": dict.get})
    monkeypatch.setattr(ext_mod, "_Nere3565SimExtC", sim_ext_c, raising=False)
    db_path, days, insts, _, pools, _ = _nere3551_f1_ro_env_mod
    monkeypatch.setattr(cgc, "_parse_repo_infra_imports", lambda *_: ())
    cdir = tmp_path / "gate_cache"
    cold_runs = _track_cold_gates(monkeypatch)
    fpy = tmp_path / "nere3565_ext_abc_factor.py"
    fpy.write_text(
        "from collections.abc import Mapping\n"
        "from utils.factor_base import FactorBase\n"
        "class ExtAbcFactor(FactorBase):\n"
        "    CAUSAL_VECTORIZED = True\n"
        "    def calculate_factor(self, data):\n"
        "        _ = Mapping\n"
        "        ordered = data.sort_values(['instrument_id', 'timestamp_utc'])\n"
        "        vals = ordered.groupby('instrument_id', sort=False)['close'].pct_change(fill_method=None)\n"
        "        return ordered[['timestamp_utc', 'instrument_id']].assign(factor_value=vals).reindex(data.index)\n",
        encoding="utf-8",
    )
    cls = FactorLoader.load_factor_class_from_file(str(fpy))[0]
    mod_name = cls.__module__
    try:
        collections.abc.Mapping.register(sim_ext_c)
        helpers = {}
        fp = cgc._LiveFingerprinter(None, helpers)
        map_fp = fp.fingerprint(collections.abc.Mapping)
        assert map_fp[:2] == ["stdlib_abc", ["ext_type", "collections.abc.Mapping"]]
        assert fp.fingerprint(sim_ext_c) == ["ext_type", f"{ext_mod.__name__}._Nere3565SimExtC"]
        if real_ext_c is not None:
            assert fp.fingerprint(real_ext_c) == ["ext_type", "rpds.HashTrieMap"]
        assert not any("site-packages" in p or "dist-packages" in p for p in helpers)

        with open_market_db(db_path) as (conn, _, _):
            slot = build_cn_equity_bars(conn, frequency="1d")
            kw = dict(
                stock_pool=insts, slot=slot, data_frequency="1d", analysis_mode="cross_sectional",
                use_dynamic_pool=True, stock_pools_by_period=pools, dynamic_pool_mode="factor",
            )
            f1 = cls(None, "extabc", days[0], days[-1], **kw)
            sources, _ = cgc._collect_factor_sources(f1)
            assert not any("site-packages" in p or "dist-packages" in p for p in sources["helpers"])
            g1 = verify_factor_causality(f1, n_truncations=1, n_pit_samples=1, seed=7, cache_dir=cdir, use_cache=True)
            assert g1.ok and g1.cache_hit is False and cold_runs[0] == 1
            cache_files = list((cdir / "causal_gate_v2").glob("*.json"))
            assert len(cache_files) == 1

            f2 = cls(None, "extabc", days[0], days[-1], **kw)
            g2 = verify_factor_causality(f2, n_truncations=1, n_pit_samples=1, seed=7, cache_dir=cdir, use_cache=True)
            assert g2.ok and g2.cache_hit is True and cold_runs[0] == 1
    finally:
        sys.modules.pop(mod_name, None)
        del sim_ext_c
        gc.collect()


@pytest.fixture(scope="module")
def _nere3562_5min_cache_db(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, list[str]]:
    from test_cn_equity_bars_slot import _build_5min_16d_native_db
    return _build_5min_16d_native_db(tmp_path_factory.mktemp("nere3562_cache") / "two_stage_cache.duckdb")


def _write_nere3562_two_stage_file(fpy: Path, s1_expr: str, s2_expr: str, chunk_sessions: int = 3) -> None:
    fpy.write_text(
        "import numpy as np\nimport pandas as pd\nfrom utils.factor_base import FactorBase\n"
        "class CachedTwoStage5Min(FactorBase):\n"
        "    CAUSAL_VECTORIZED = True\n"
        f"    CHUNK_SESSIONS = {chunk_sessions}\n"
        "    def reduce_intraday_session(self, bar_chunk):\n"
        "        obs = bar_chunk.sort_values(['instrument_id', 'timestamp_utc']).loc[lambda d: d['observed']]\n"
        "        grp = obs.groupby(['session_id', 'instrument_id'], sort=False)\n"
        f"        return ({s1_expr}).rename('f').reset_index()\n"
        "    def calculate_daily_from_reduced(self, daily_panel):\n"
        "        ordered = daily_panel.sort_values(['instrument_id', 'timestamp_utc'])\n"
        f"        out = ordered.groupby('instrument_id', sort=False)['f'].transform(lambda s: {s2_expr})\n"
        "        return ordered[['timestamp_utc', 'instrument_id']].assign(factor_value=out.to_numpy())\n",
        encoding="utf-8",
    )


def test_nere3562_two_stage_causal_gate_cache_scope_and_param_restore(
    _nere3562_5min_cache_db: tuple[Path, list[str]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NERE-3562: two-stage gate cache restores scope & structured proof; scope/chunk edits miss cache & expire live proof."""
    import gc
    from backtest_and_analysis.evaluation import causal_gate_cache as cgc
    from backtest_and_analysis.factor_loader import FactorLoader
    from slots.cn_equity_bars import build_cn_equity_bars
    from utils.factor_base import FactorBase
    from utils.factor_core.slot_execution_mode import build_causal_gate_scope, resolve_slot_execution_mode
    from utils.market_db.bindings import open_market_db

    monkeypatch.setattr(cgc, "_parse_repo_infra_imports", lambda *_: ())
    db_path, days = _nere3562_5min_cache_db
    insts = ["000001.XSHE", "600000.XSHG"]
    cdir = tmp_path / "gate_cache"
    cold_runs = _track_cold_gates(monkeypatch)
    fpy = tmp_path / "nere3562_two_stage_cached.py"
    loaded_mods: list[str] = []
    try:
        _write_nere3562_two_stage_file(fpy, "(grp['close'].last() / grp['open'].first()) - 1.0", "s.rolling(3, min_periods=2).mean()", chunk_sessions=3)
        cls1 = FactorLoader.load_factor_class_from_file(str(fpy))[0]
        loaded_mods.append(cls1.__module__)
        with open_market_db(db_path) as (conn, _, _):
            slot = build_cn_equity_bars(conn, frequency="5min")
            kw = dict(stock_pool=insts, slot=slot, data_frequency="5min", output_frequency="1d", analysis_mode="cross_sectional")
            f1 = cls1(None, "ts_c", days[0], days[4], **kw)
            g1 = verify_factor_causality(f1, n_truncations=1, n_pit_samples=1, seed=7, cache_dir=cdir, use_cache=True)
            assert g1.ok and g1.cache_hit is False and g1.resolved_reason == "dynamic_pit_intraday_two_stage"
            assert cold_runs[0] == 1

            # Warm hit restores _causal_gate_scope and structured _causal_gate_intraday_streaming proof.
            f2 = cls1(None, "ts_c", days[0], days[4], **kw)
            g2 = verify_factor_causality(f2, n_truncations=1, n_pit_samples=1, seed=7, cache_dir=cdir, use_cache=True)
            assert g2.ok and g2.cache_hit is True and g2.resolved_reason == "dynamic_pit_intraday_two_stage"
            assert f2._causal_gate_scope == build_causal_gate_scope(f2)
            assert f2._causal_gate_intraday_streaming == {"mode": "two_stage", "chunk_sessions": 3, "overlap_sessions": None}
            assert cold_runs[0] == 1
            # In-place chunk_sessions mutation expires restored proof immediately.
            f2.chunk_sessions = 4
            assert resolve_slot_execution_mode(f2, FactorBase, bar_grid=True) == ("pit_replay", "fallback_pit_replay:two_stage_streaming_proof_required")

            # Expanding end_date misses cache (Scope-Bound).
            f_exp = cls1(None, "ts_c", days[0], days[5], **kw)
            g_exp = verify_factor_causality(f_exp, n_truncations=1, n_pit_samples=1, seed=7, cache_dir=cdir, use_cache=True)
            assert g_exp.ok and g_exp.cache_hit is False and cold_runs[0] == 2
    finally:
        for m in loaded_mods:
            sys.modules.pop(m, None)
        gc.collect()


def test_nere3562_two_stage_chunk_and_stage1_cache_invalidation(
    _nere3562_5min_cache_db: tuple[Path, list[str]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NERE-3562: chunk_sessions change & Stage-1 source edit invalidate two-stage causal gate cache."""
    import gc
    from backtest_and_analysis.evaluation import causal_gate_cache as cgc
    from backtest_and_analysis.factor_loader import FactorLoader
    from slots.cn_equity_bars import build_cn_equity_bars
    from utils.market_db.bindings import open_market_db

    monkeypatch.setattr(cgc, "_parse_repo_infra_imports", lambda *_: ())
    db_path, days = _nere3562_5min_cache_db
    insts = ["000001.XSHE", "600000.XSHG"]
    cdir = tmp_path / "gate_cache_s1"
    cold_runs = _track_cold_gates(monkeypatch)
    fpy = tmp_path / "nere3562_s1_cached.py"
    loaded_mods: list[str] = []
    try:
        _write_nere3562_two_stage_file(fpy, "(grp['close'].last() / grp['open'].first()) - 1.0", "s.rolling(3, min_periods=2).mean()", chunk_sessions=3)
        cls1 = FactorLoader.load_factor_class_from_file(str(fpy))[0]
        loaded_mods.append(cls1.__module__)
        with open_market_db(db_path) as (conn, _, _):
            slot = build_cn_equity_bars(conn, frequency="5min")
            kw = dict(stock_pool=insts, slot=slot, data_frequency="5min", output_frequency="1d", analysis_mode="cross_sectional")
            f_cs = cls1(None, "ts_s1", days[0], days[5], **kw)
            g1 = verify_factor_causality(f_cs, n_truncations=1, n_pit_samples=1, seed=7, cache_dir=cdir, use_cache=True)
            assert g1.ok and g1.cache_hit is False and cold_runs[0] == 1

            f_cs2 = cls1(None, "ts_s1", days[0], days[5], **kw)
            f_cs2.chunk_sessions = 4
            g_cs = verify_factor_causality(f_cs2, n_truncations=1, n_pit_samples=1, seed=7, cache_dir=cdir, use_cache=True)
            assert g_cs.ok and g_cs.cache_hit is False and cold_runs[0] == 2
    finally:
        for m in loaded_mods:
            sys.modules.pop(m, None)
        gc.collect()


def test_nere3562_two_stage_source_cache_invalidation(
    _nere3562_5min_cache_db: tuple[Path, list[str]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NERE-3562: Stage-1 & Stage-2 source edits invalidate two-stage causal gate cache."""
    import gc
    from backtest_and_analysis.evaluation import causal_gate_cache as cgc
    from backtest_and_analysis.factor_loader import FactorLoader
    from slots.cn_equity_bars import build_cn_equity_bars
    from utils.market_db.bindings import open_market_db

    monkeypatch.setattr(cgc, "_parse_repo_infra_imports", lambda *_: ())
    db_path, days = _nere3562_5min_cache_db
    insts = ["000001.XSHE", "600000.XSHG"]
    cdir = tmp_path / "gate_cache_src"
    cold_runs = _track_cold_gates(monkeypatch)
    fpy = tmp_path / "nere3562_src_cached.py"
    loaded_mods: list[str] = []
    try:
        _write_nere3562_two_stage_file(fpy, "(grp['close'].last() / grp['open'].first()) - 1.0", "s.rolling(3, min_periods=2).mean()", chunk_sessions=3)
        cls1 = FactorLoader.load_factor_class_from_file(str(fpy))[0]
        loaded_mods.append(cls1.__module__)
        with open_market_db(db_path) as (conn, _, _):
            slot = build_cn_equity_bars(conn, frequency="5min")
            kw = dict(stock_pool=insts, slot=slot, data_frequency="5min", output_frequency="1d", analysis_mode="cross_sectional")
            g1 = verify_factor_causality(cls1(None, "ts_s", days[0], days[4], **kw), n_truncations=1, n_pit_samples=1, seed=7, cache_dir=cdir, use_cache=True)
            assert g1.ok and g1.cache_hit is False and cold_runs[0] == 1

            _write_nere3562_two_stage_file(fpy, "(grp['high'].max() / grp['low'].min()) - 1.0", "s.rolling(3, min_periods=2).mean()", chunk_sessions=3)
            cls_s1 = FactorLoader.load_factor_class_from_file(str(fpy))[0]
            loaded_mods.append(cls_s1.__module__)
            g2 = verify_factor_causality(cls_s1(None, "ts_s", days[0], days[4], **kw), n_truncations=1, n_pit_samples=1, seed=7, cache_dir=cdir, use_cache=True)
            assert g2.ok and g2.cache_hit is False and cold_runs[0] == 2

            _write_nere3562_two_stage_file(fpy, "(grp['high'].max() / grp['low'].min()) - 1.0", "s.rolling(4, min_periods=2).mean()", chunk_sessions=3)
            cls_s2 = FactorLoader.load_factor_class_from_file(str(fpy))[0]
            loaded_mods.append(cls_s2.__module__)
            key_kw = dict(schema_version="causal_fast_path_gate.v2", requested_mode="auto", candidate_mode="vectorized", n_truncations=1, n_pit_samples=1, seed=7, rtol=1e-10, atol=1e-12, on_failure="reject", chunk_size=None, has_pit_fallback=True, has_rev=True, rev_reason="adjustment_policy=dynamic_pit")
            assert cgc.build_causal_gate_cache_key(cls_s1(None, "ts_s", days[0], days[4], **kw), **key_kw) != cgc.build_causal_gate_cache_key(cls_s2(None, "ts_s", days[0], days[4], **kw), **key_kw)
    finally:
        for m in loaded_mods:
            sys.modules.pop(m, None)
        gc.collect()


def test_nere3562_overlap_causal_gate_cache_restore_and_param_expiry(
    _nere3562_5min_cache_db: tuple[Path, list[str]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NERE-3562 R1 P0-3: overlap-window cache restores bound proof dict and expires immediately on in-place WARMUP_SESSIONS edit."""
    import gc
    from backtest_and_analysis.evaluation import causal_gate_cache as cgc
    from backtest_and_analysis.factor_loader import FactorLoader
    from slots.cn_equity_bars import build_cn_equity_bars
    from utils.factor_base import FactorBase
    from utils.factor_core.slot_execution_mode import resolve_slot_execution_mode
    from utils.market_db.bindings import open_market_db

    monkeypatch.setattr(cgc, "_parse_repo_infra_imports", lambda *_: ())
    db_path, days = _nere3562_5min_cache_db
    insts = ["000001.XSHE", "600000.XSHG"]
    cdir = tmp_path / "gate_cache_ov"
    cold_runs = _track_cold_gates(monkeypatch)
    opy = tmp_path / "nere3562_ov_cached.py"
    opy.write_text(
        "import numpy as np\nimport pandas as pd\nfrom utils.factor_base import FactorBase\n"
        "class CachedOverlap5Min(FactorBase):\n"
        "    CAUSAL_VECTORIZED = True\n"
        "    CHUNK_SESSIONS = 3\n"
        "    WARMUP_SESSIONS = 3\n"
        "    def calculate_factor(self, data):\n"
        "        ordered = data.sort_values(['instrument_id', 'timestamp_utc'], kind='mergesort')\n"
        "        cb = (ordered['timestamp_utc'].dt.hour == 6) & (ordered['timestamp_utc'].dt.minute == 55)\n"
        "        ck = ordered.loc[cb, ['instrument_id', 'session_id', 'timestamp_utc']].drop_duplicates(['instrument_id', 'session_id'], keep='last')\n"
        "        obs = ordered.loc[ordered['observed'] & ordered['session_id'].astype(str).isin(set(ck['session_id'].astype(str)))]\n"
        "        grp = obs.groupby(['instrument_id', 'session_id'], sort=False)\n"
        "        dr = ((grp['close'].last() / grp['open'].first()) - 1.0).rename('r').reset_index()\n"
        "        daily = ck.merge(dr, on=['instrument_id', 'session_id'], how='left').sort_values(['instrument_id', 'timestamp_utc'])\n"
        "        daily['factor_value'] = daily.groupby('instrument_id', sort=False)['r'].transform(lambda s: s.rolling(3, min_periods=2).mean())\n"
        "        return ordered[['timestamp_utc', 'instrument_id']].merge(daily[['timestamp_utc', 'instrument_id', 'factor_value']], on=['timestamp_utc', 'instrument_id'], how='left')\n",
        encoding="utf-8",
    )
    loaded_mods: list[str] = []
    try:
        ov_cls = FactorLoader.load_factor_class_from_file(str(opy))[0]
        loaded_mods.append(ov_cls.__module__)
        with open_market_db(db_path) as (conn, _, _):
            slot = build_cn_equity_bars(conn, frequency="5min")
            kw = dict(stock_pool=insts, slot=slot, data_frequency="5min", output_frequency="1d", analysis_mode="cross_sectional")
            o1 = ov_cls(None, "ov_c", days[0], days[7], **kw)
            go1 = verify_factor_causality(o1, n_truncations=1, n_pit_samples=1, seed=7, cache_dir=cdir, use_cache=True)
            assert go1.ok and go1.cache_hit is False and go1.resolved_reason == "dynamic_pit_intraday_overlap" and cold_runs[0] == 1
            o2 = ov_cls(None, "ov_c", days[0], days[7], **kw)
            go2 = verify_factor_causality(o2, n_truncations=1, n_pit_samples=1, seed=7, cache_dir=cdir, use_cache=True)
            assert go2.ok and go2.cache_hit is True and go2.resolved_reason == "dynamic_pit_intraday_overlap" and cold_runs[0] == 1
            assert o2._causal_gate_intraday_streaming == {"mode": "overlap_window", "chunk_sessions": 3, "overlap_sessions": 3}
            o2.WARMUP_SESSIONS = 1
            assert resolve_slot_execution_mode(o2, FactorBase, bar_grid=True)[1] != "dynamic_pit_intraday_overlap"
    finally:
        for m in loaded_mods:
            sys.modules.pop(m, None)
        gc.collect()


def test_nere3717_cache_key_includes_cutoff_sampling_strategy_and_invalidates_legacy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NERE-3717/NERE-3730: gate_params encodes cutoff_sampling_strategy='tail_boundary_v3' so legacy, v1 and v2 caches invalidate."""
    from backtest_and_analysis.evaluation import causal_gate_cache as cgc

    monkeypatch.setattr(cgc, "_parse_repo_infra_imports", lambda *_: ())
    slot, _ = _build_dense_declarative_slot(tmp_path, days=("2026-01-05", "2026-01-07"), frequency="60min")
    cache_dir = tmp_path / "gate_cache"
    fpy = tmp_path / "nere3717_tail_leak_factor.py"
    fac_cls, _ = _write_and_load_factor(
        fpy,
        "import numpy as np\n"
        "import pandas as pd\n"
        "from utils.factor_base import FactorBase\n"
        "class Nere3717TailLeakFactor(FactorBase):\n"
        "    CAUSAL_VECTORIZED = True\n"
        "    WARMUP_SESSIONS = 0\n"
        "    def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:\n"
        "        ordered = data.sort_values(['instrument_id', 'timestamp_utc']).copy()\n"
        "        vals = ordered['close'].astype(float).copy()\n"
        "        all_ts = sorted(ordered['timestamp_utc'].unique())\n"
        "        for _, grp in ordered.groupby('instrument_id', sort=False):\n"
        "            if len(grp) >= 71:\n"
        "                vals.loc[grp.index[69]] = float(grp['close'].iloc[70])\n"
        "        if len(all_ts) >= 70:\n"
        "            vals.loc[ordered['timestamp_utc'] > all_ts[69]] = np.nan\n"
        "        return ordered[['timestamp_utc', 'instrument_id']].assign(factor_value=vals)\n",
    )
    fac = fac_cls(
        None, "nere3717_tail_leak", "2026-01-05", "2026-01-07",
        stock_pool=["BTC-USD", "ETH-USD"], slot=slot,
        data_frequency="60min", analysis_mode="time_series",
        pit_enabled=False, cache_dir=str(cache_dir),
    )
    key_kwargs = dict(
        schema_version=CAUSAL_GATE_SCHEMA_VERSION, requested_mode="auto", candidate_mode="vectorized",
        n_truncations=3, n_pit_samples=5, seed=42, rtol=1e-10, atol=1e-12, on_failure="reject",
        chunk_size=None, has_pit_fallback=True, has_rev=False, rev_reason="immutable_no_revision",
    )
    captured_payloads: list[dict[str, object]] = []
    orig_sha = cgc._sha256

    def _spy_sha(val: object) -> str:
        if isinstance(val, dict) and "gate_params" in val:
            captured_payloads.append(val)
        return orig_sha(val)

    with monkeypatch.context() as mp:
        mp.setattr(cgc, "_sha256", _spy_sha)
        cur_key = cgc.build_causal_gate_cache_key(fac, **key_kwargs)
    assert cur_key is not None and len(captured_payloads) == 1
    gate_params = captured_payloads[0]["gate_params"]
    assert isinstance(gate_params, dict)
    assert gate_params["cutoff_sampling_strategy"] == "tail_boundary_v3"

    legacy_payload = {
        **captured_payloads[0],
        "gate_params": {k: v for k, v in gate_params.items() if k != "cutoff_sampling_strategy"},
    }
    legacy_key = orig_sha(legacy_payload)
    assert legacy_key != cur_key

    with monkeypatch.context() as mp:
        mp.setattr(cgc, "CUTOFF_SAMPLING_STRATEGY", "tail_boundary_v1")
        v1_key = cgc.build_causal_gate_cache_key(fac, **key_kwargs)
    with monkeypatch.context() as mp:
        mp.setattr(cgc, "CUTOFF_SAMPLING_STRATEGY", "tail_boundary_v2")
        v2_key = cgc.build_causal_gate_cache_key(fac, **key_kwargs)
    assert v1_key and v2_key and len({legacy_key, v1_key, v2_key, cur_key}) == 4

    from backtest_and_analysis.evaluation import causal_gate as cg

    expected_scope = cg.slot_execution_mode.build_causal_gate_scope(fac)
    cutoffs = ("2026-01-05", "2026-01-06", "2026-01-07")
    stale_pass_result = cg.CausalGateResult(
        gate_window_years=2.0, effective_gate_window_years=2.0,
        effective_gate_start_date="2026-01-05", effective_gate_end_date="2026-01-07",
        schema_version=CAUSAL_GATE_SCHEMA_VERSION, ok=True, causal_passed=True, status="passed",
        factor_name="nere3717_tail_leak", factor_class=f"{fac_cls.__module__}.{fac_cls.__qualname__}",
        fast_path_requested=True, fast_path_allowed=True, requested_mode="auto",
        candidate_mode="vectorized", resolved_mode="vectorized", resolved_reason="auto_causal_vectorized",
        historical_revision=False, historical_revision_reason="immutable_no_revision",
        checks_performed=("random_time_truncation",), seed=42,
        truncation_cutoffs=cutoffs, pit_sample_cutoffs=(), max_abs_diff=0.0, nan_mismatch_count=0,
        failure_reason=None, mismatched_samples=(), elapsed_sec=0.01, price_scale_invariant=None,
        effective_truncation_comparisons=tuple(
            dict(cutoff=c, completed=True, valid_finite_count=1, skipped_reason=None) for c in cutoffs
        ), effective_pit_comparisons=(), adjustment_policy="none",
    )
    for stale_key in (legacy_key, v1_key, v2_key):
        cgc.save_causal_gate_cache(
            cache_dir, stale_key, stale_pass_result,
            causal_gate_scope=expected_scope,
        )

    # Positive control: legacy, v1 and v2 green caches hit under their own strategy versions.
    for stale_key in (legacy_key, v1_key, v2_key):
        hit = cgc.load_causal_gate_cache(
            cache_dir, stale_key, result_cls=cg.CausalGateResult, started=0.0,
            validate_evidence_fn=cg.validate_causal_gate_evidence,
            expected_scope=expected_scope,
        )
        assert hit is not None and hit[0].causal_passed is True

    with monkeypatch.context() as mp:
        mp.setattr(cgc, "CUTOFF_SAMPLING_STRATEGY", "tail_boundary_v1")
        v1_gate = verify_factor_causality(fac, cache_dir=cache_dir, use_cache=True)
    assert v1_gate.cache_hit is True and v1_gate.ok is True and v1_gate.causal_passed is True

    # Under cutoff_sampling_strategy='tail_boundary_v3', stale legacy, v1 and v2 green caches miss and sparse tail leak is rejected.
    fac_new = fac_cls(
        None, "nere3717_tail_leak", "2026-01-05", "2026-01-07",
        stock_pool=["BTC-USD", "ETH-USD"], slot=slot,
        data_frequency="60min", analysis_mode="time_series",
        pit_enabled=False, cache_dir=str(cache_dir),
    )
    gate = verify_factor_causality(fac_new, cache_dir=cache_dir, use_cache=True)
    assert gate.cache_hit is False
    assert (gate.ok, gate.causal_passed, gate.status, gate.failure_reason) == (
        False, False, "failed_rejected", "lookahead_truncation_mismatch",
    )


def test_window_cache_isolation_and_evidence(tmp_path, monkeypatch):
    from backtest_and_analysis.evaluation import causal_gate_cache

    # Keep real key construction and disk reads, avoiding unrelated transitive source walks.
    monkeypatch.setattr(causal_gate_cache, "_parse_repo_infra_imports", lambda *_: ())
    days = pd.bdate_range("2018-01-02", periods=6 * 252)
    calendar = SessionCalendar.from_verified_sessions(days, days[0], days[-1])
    cls, _ = _write_and_load_factor(tmp_path / "window_factor.py", """
import pandas as pd
from utils.factor_base import FactorBase

class WindowFactor(FactorBase):
    CAUSAL_VECTORIZED = True
    def _get_cache_inputs(self):
        return {}

    def _get_raw_data_for_factor(self):
        dates = self.slot.calendar.sessions(self.start_date, self.end_date)
        return pd.DataFrame({"date": dates, "code": "A", "close": dates.dayofyear.astype(float)})

    def calculate_factor(self, data):
        return data.pivot(index="date", columns="code", values="close").rolling(250).mean()
""")
    def run(years):
        factor = cls(None, "window", str(days[0].date()), str(days[-1].date()), stock_pool=["A"],
                     data_bindings={}, session_calendar=calendar, pit_enabled=False, source_revision="v1")
        return verify_factor_causality(factor, cache_dir=tmp_path, causal_gate_window_years=years)

    first = run(None)
    assert first.ok and first.gate_window_years == 2.0 and not first.cache_hit
    path, = (tmp_path / "causal_gate_v2").glob("*.json")
    for years in (3.0, 5.0, "full"):
        gate = run(years)
        assert gate.ok and not gate.cache_hit and gate.effective_gate_window_years == years
        assert gate.effective_gate_start_date == str(days[0 if years == "full" else -int(years * 252)].date())
    assert run(2).cache_hit
    expanded = run(0.5)
    assert expanded.ok and not expanded.cache_hit and expanded.gate_window_expanded
    assert expanded.effective_gate_window_years == 3.0 and run(0.5).cache_hit
    payload = json.loads(path.read_text())
    payload["gate_result"]["gate_window_years"] = 3.0
    path.write_text(json.dumps(payload))
    assert not run(2).cache_hit
    for key in ("gate_window_years", "effective_gate_window_years", "effective_gate_start_date",
                "effective_gate_end_date", "gate_window_expanded", "gate_window_expansion_reason"):
        evidence = first.to_dict()
        del evidence[key]
        with pytest.raises(ValueError):
            validate_causal_gate_evidence(evidence)
    for key, invalid in (("gate_window_years", True), ("effective_gate_window_years", "full"),
                         ("effective_gate_start_date", "2024-02-31"), ("effective_gate_end_date", "2001-01-01"),
                         ("gate_window_expanded", 0), ("gate_window_expansion_reason", "unexpected")):
        with pytest.raises(ValueError):
            validate_causal_gate_evidence({**first.to_dict(), key: invalid})


@pytest.mark.parametrize("years", [0, -1, True, float("nan"), float("inf"), "2y", "2", "FULL", [], {}])
def test_window_invalid_years(years):
    from backtest_and_analysis.evaluation.causal_gate import batch_verify_factor_causality

    with pytest.raises(ValueError, match="causal_gate_window_years"):
        verify_factor_causality(object(), causal_gate_window_years=years)
    with pytest.raises(ValueError, match="causal_gate_window_years"):
        batch_verify_factor_causality([], causal_gate_window_years=years)


def test_daily_panel_snapshot_budget_and_private_checkout():
    from backtest_and_analysis.evaluation.batch_causal_gate import BatchSharedCausalGateContext

    raw = pd.DataFrame({"close": np.arange(500.), "factor": 1.})
    with BatchSharedCausalGateContext(max_entries=1, max_probe_cache_bytes=20000) as ctx:
        def checkout(key, frame):
            return ctx.panel_adjustment(key, frame.copy, baseline=True, input_bytes=frame.size * 8)

        first = checkout("a", raw)
        assert 0 < ctx.probe_bytes <= ctx.max_probe_cache_bytes
        first["close"] *= 0
        pd.testing.assert_frame_equal(checkout("a", raw), raw)
        assert ctx.baseline_hits == 1
        changed = raw + 3
        pd.testing.assert_frame_equal(checkout("b", changed), changed)
        assert ctx.probe_entries == 1 and ctx.probe_evictions == 1
        pd.testing.assert_frame_equal(checkout("a", raw), raw)
        assert ctx.baseline_hits == 1 and ctx.probe_bytes <= ctx.max_probe_cache_bytes
    assert ctx.probe_bytes == 0
