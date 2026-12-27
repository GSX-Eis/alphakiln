"""Spec-First tests for native Nautilus strategies (--strategy-ref) and factor-synthesis --confirm-backend."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from typing import Any

import duckdb
import pandas as pd
import pytest

from slots.cn_futures import build_cn_futures_slot
from targets.signal_export import SignalExportTarget
from tests import test_backtest_backend_nautilus_adapter as s9a
from tests import test_backtest_backend_nautilus_runner as s9b
from tools.agent_harness import parser as harness_parser
from tools.agent_harness.handlers import backtest as bt_handler
from tools.backtest_backends.importer import ImportVerificationOptions, import_execution_record, load_contract_specs
from tools.backtest_backends.launcher import EXIT_RUNTIME_ERROR, FailureReason, compute_run_key, launch_backend
from tools.backtest_backends.nautilus import adapter as na
from utils.bars.catalog import CatalogEntry, register_entry
from utils.contracts.execution_record import read_execution_record
from utils.market_db import init_market_db

_base = s9b._base


def _prep(
    tmp: Path, base: tuple[Any, Any, Path], bars: list[tuple[Any, ...]], sigs: list[dict[str, Any]], start: str = "2026-01-05", end: str = "2026-01-05"
) -> dict[str, Any]:
    prof, stub, b1h = base
    tmp.mkdir(parents=True, exist_ok=True)
    db = tmp / "market.duckdb"
    init_market_db(db, prof)
    cids = sorted({str(r[0]) for r in bars} | {str(r["instrument_id"]) for r in sigs})
    with duckdb.connect(str(db)) as c:
        c.execute("CREATE TABLE market_bars (instrument_id VARCHAR, timestamp_utc TIMESTAMPTZ, frequency VARCHAR, open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, volume DOUBLE)")
        c.executemany("INSERT INTO market_bars VALUES (?, ?, ?, ?, ?, ?, ?, ?)", bars)
        c.execute("CREATE TABLE instrument_metadata AS SELECT DISTINCT instrument_id, 'SHFE' AS exchange, 'futures' AS asset_class, 'Asia/Shanghai' AS timezone, 'SHFE_RB' AS calendar_id, 'SHFE_Day' AS rth_reference_calendar, 'RB' AS product_root, 10.0 AS point_value, CASE WHEN instrument_id = 'RB2605.SHFE' THEN '2026-05' ELSE '2026-10' END AS contract_expiry, contract_expiry AS contract_month, 'none' AS price_adjustment, NULL::VARCHAR AS custom_sessions FROM market_bars")
        slot = build_cn_futures_slot(c, product_root="RB", start=start, end=end, slot_id=stub.slot_id, currency="CNY", view="ETH")
        register_entry(c, CatalogEntry("1h", "market_bars", calendar_hash=slot.calendar.calendar_hash))
        specs = load_contract_specs(cids, conn=c, slot=slot)
    bundle_dir, pack = tmp / "bundle", tmp / "signal_pack"
    s9b._write_bundle_variant(b1h, bundle_dir, calendar_hash=slot.calendar.calendar_hash)
    SignalExportTarget().export(bundle_dir, pack, target_positions=pd.DataFrame(sigs), market_db=db, slot=slot)
    snap = s9a._export_snap(pack, tmp / "snapshot", slot, db, prof, start_date=start, end_date=end)
    rp = tmp / "rb_rules.json"
    return dict(prof=prof, db=db, slot=slot, specs=specs, pack=pack, snap=snap, rp=rp, rsha=s9a._write_rules(rp, fee_open=3.0), cids=cids, b1h=b1h)


def _run(env: dict[str, Any], exec_dir: Path, ref: str | None = None, params: Path | None = None) -> Any:
    spec: dict[str, Any] = {"initial_capital": 100_000.0, "rules_sha256": env["rsha"], "initial_prev_close": {c: 100.0 for c in env["cids"]}}
    inp: dict[str, Any] = {"signal_pack": env["pack"], "snapshot_dir": env["snap"].snapshot_dir, "slot": env["slot"], "contract_specs": env["specs"], "rules_file": env["rp"]}
    if ref is not None:
        r = na.resolve_nautilus_strategy(ref, params)
        spec.update(strategy_ref=r.strategy_ref, strategy_source_sha256=r.source_sha256)
        inp["strategy_ref"] = r.strategy_ref
        if r.params_path is not None and r.params_sha256 is not None:
            spec["strategy_params_sha256"], inp["strategy_params"] = r.params_sha256, r.params_path
    res = launch_backend(na.NautilusBackendAdapter(), execution_dir=exec_dir, bundle_hash=env["snap"].manifest.pit_metadata["signal_bundle_hash"], snapshot_manifest_sha256=env["snap"].manifest_sha256, run_spec=spec, inputs=inp, timeout_sec=60.0)
    if res.failure_reason in (FailureReason.BACKEND_ENV_MISSING, FailureReason.BACKEND_ENV_MISMATCH):
        pytest.skip(f"Nautilus env unavailable ({res.failure_reason.value}): {res.error}; repair: {res.repair_command}")
    return res


@pytest.mark.parametrize(
    ("case", "ref", "extra", "err_sub"),
    [
        ("traversal", "../../evil:Cls", (), "escapes strategies directory"),
        ("outside_stdlib", "os:system", (), "not found inside strategies directory"),
        ("outside_runner", "tools.backtest_backends.nautilus.runner:main", (), "not found inside strategies directory"),
        ("symlink_file", "evil_link:Cls", (), "symlink not allowed"),
        ("symlink_dir", "evil_dir.mod:Cls", (), "symlink not allowed"),
        ("non_nautilus", "active_passive_chase:ActivePassiveChaseStrategy", ("--backend", "vectorbt_native"), "only supported for --backend nautilus"),
        ("params_without_ref", None, (), "requires --strategy-ref"),
    ],
)
def test_ce1_strategy_ref_boundary_rejects_without_subprocess(
    tmp_path: Path, _base: tuple[Any, Any, Path], monkeypatch: pytest.MonkeyPatch, case: str, ref: str | None, extra: tuple[str, ...], err_sub: str
) -> None:
    """CE #1: Traversal, out-of-dir, symlinked modules, and invalid backend combos are rejected with exact reason before Popen."""
    sroot, out = tmp_path / "strategies", tmp_path / "outside"
    sroot.mkdir(); out.mkdir()
    evil = out / "evil.py"
    evil.write_text("class Cls: pass\n", encoding="utf-8")
    (sroot / "evil_link.py").symlink_to(evil)
    (sroot / "evil_dir").symlink_to(out)
    pp = tmp_path / "p.json"
    pp.write_text("{}", encoding="utf-8")
    if case != "non_nautilus":
        monkeypatch.setattr(na, "STRATEGIES_DIR", sroot)
    spawned: list[Any] = []
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: spawned.append(a))
    argv = ["backtest", "--bundle", str(_base[2]), "--output-root", str(tmp_path / "out"), "--run-id", case, *(extra or ("--backend", "nautilus")), "--json-out", str(tmp_path / f"{case}.json")]
    if ref is not None:
        argv.extend(["--strategy-ref", ref])
    if case == "params_without_ref":
        argv.extend(["--strategy-params", str(pp)])
    res = bt_handler._handle_backtest(harness_parser.build_parser().parse_args(argv))
    assert not res.ok and spawned == [] and err_sub in (res.error or {}).get("message", "")


@pytest.mark.slow
def test_ce2_strategy_source_change_invalidates_run_key(
    tmp_path: Path, _base: tuple[Any, Any, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """CE #2: Changing 1 byte in strategy source changes run_key, avoids reuse, and updates record sha256."""
    sroot = tmp_path / "strategies"; sroot.mkdir()
    dst = sroot / "chase_copy.py"
    shutil.copy2(na.STRATEGIES_DIR / "active_passive_chase.py", dst)
    monkeypatch.setattr(na, "STRATEGIES_DIR", sroot)
    pp = tmp_path / "params.json"
    pp.write_text(json.dumps({"active_contract": "RB2605.SHFE", "passive_contract": "RB2610.SHFE", "qty": 1}), encoding="utf-8")
    ts = s9b._seg_start(_base, "2026-01-05", 0)
    env = _prep(tmp_path / "d", _base, [s9b._bar(ts, "RB2605.SHFE", 100.0, 101.0), s9b._bar(ts, "RB2610.SHFE", 102.0, 103.0)], [s9b._sig(ts, 0.0, "RB2605.SHFE"), s9b._sig(ts, 0.0, "RB2610.SHFE")])
    ed, ref = tmp_path / "exec", "chase_copy:ActivePassiveChaseStrategy"

    r1 = _run(env, ed, ref, pp)
    assert r1.ok and not r1.reused and r1.metadata.strategy_source_sha256 == hashlib.sha256(dst.read_bytes()).hexdigest(), r1.stderr
    assert r1.metadata.strategy_params_sha256 == hashlib.sha256(pp.read_bytes()).hexdigest()
    assert len(read_execution_record(r1.record_dir).fills) == 2
    rc = _run(env, ed, ref, pp)
    assert rc.ok and rc.reused and rc.run_key == r1.run_key

    dst.write_bytes(dst.read_bytes() + b"\n")
    r2 = _run(env, ed, ref, pp)
    assert r2.ok and not r2.reused and r2.run_key != r1.run_key, r2.stderr
    assert r2.metadata.strategy_source_sha256 == hashlib.sha256(dst.read_bytes()).hexdigest()


def test_ce2_params_change_and_default_run_key_fast(tmp_path: Path, _base: tuple[Any, Any, Path]) -> None:
    """CE #2 (fast): 1-byte param change alters run_key & staged sha256; default omits strategy fields."""
    pp = tmp_path / "params.json"
    pp.write_text('{"active_contract":"RB2605.SHFE","passive_contract":"RB2610.SHFE"}', encoding="utf-8")
    ref = "active_passive_chase:ActivePassiveChaseStrategy"
    r1 = na.resolve_nautilus_strategy(ref, pp)
    k1 = compute_run_key(bundle_hash="b"*64, snapshot_manifest_sha256="s"*64, run_spec={"strategy_source_sha256": r1.source_sha256, "strategy_params_sha256": r1.params_sha256}, lockfile_sha256="l"*64, runner_source_sha256="r"*64)
    pp.write_bytes(pp.read_bytes() + b" ")
    r2 = na.resolve_nautilus_strategy(ref, pp)
    k2 = compute_run_key(bundle_hash="b"*64, snapshot_manifest_sha256="s"*64, run_spec={"strategy_source_sha256": r2.source_sha256, "strategy_params_sha256": r2.params_sha256}, lockfile_sha256="l"*64, runner_source_sha256="r"*64)
    assert k1 != k2 and r1.params_sha256 != r2.params_sha256 and r1.source_sha256 == r2.source_sha256
    ts = s9b._seg_start(_base, "2026-01-05", 0)
    env = _prep(tmp_path / "d", _base, [s9b._bar(ts, "RB2605.SHFE", 100.0, 101.0)], [s9b._sig(ts, 0.0, "RB2605.SHFE")])
    jdir = tmp_path / "job"
    na.NautilusBackendAdapter().prepare_job(jdir, {"bundle_hash": env["snap"].manifest.pit_metadata["signal_bundle_hash"], "snapshot_manifest_sha256": env["snap"].manifest_sha256, "run_spec": {"rules_sha256": env["rsha"]}}, {"signal_pack": env["pack"], "snapshot_dir": env["snap"].snapshot_dir, "slot": env["slot"], "contract_specs": env["specs"], "rules_file": env["rp"]})
    spec_out = json.loads((jdir / "run_spec.json").read_text(encoding="utf-8"))
    assert "strategy_file" not in spec_out and "strategy_source_sha256" not in spec_out


def test_ce3_active_fill_passive_limit_up_rejected_i6(tmp_path: Path, _base: tuple[Any, Any, Path]) -> None:
    """CE #3 (I6): Active SELL fills, passive BUY hits limit-up (105.0) and is rejected; record passes S7 import."""
    pp = tmp_path / "chase.json"
    pp.write_text(json.dumps({"active_contract": "RB2605.SHFE", "passive_contract": "RB2610.SHFE", "active_side": "SELL", "passive_side": "BUY", "qty": 1}), encoding="utf-8")
    ts = s9b._seg_start(_base, "2026-01-05", 0)
    env = _prep(tmp_path / "d", _base, [s9b._bar(ts, "RB2605.SHFE", 100.0, 101.0), s9b._bar(ts, "RB2610.SHFE", 105.0, 105.0)], [s9b._sig(ts, 0.0, "RB2605.SHFE"), s9b._sig(ts, 0.0, "RB2610.SHFE")])
    ed = tmp_path / "exec"
    res = _run(env, ed, "active_passive_chase:ActivePassiveChaseStrategy", pp)
    assert res.ok, res.stderr
    rec = read_execution_record(res.record_dir)
    fills, pos = rec.fills.to_pandas(), rec.daily_positions.to_pandas()
    assert list(fills["instrument_id"]) == ["RB2605.SHFE"] and list(fills["side"]) == ["SELL"]
    assert len(pos) == 1 and pos.iloc[0]["instrument_id"] == "RB2605.SHFE" and pos.iloc[0]["qty"] == pytest.approx(-1.0)
    log = json.loads((ed / "job" / "runner.log").read_text(encoding="utf-8"))
    assert any(r["contract_id"] == "RB2610.SHFE" and r["side"] == "BUY" and r["reason"] == "price_limit" for r in log["rejected_orders"])
    imp = import_execution_record(res.record_dir, signal_pack=env["pack"], snapshot_manifest=env["snap"], market_db=env["prof"].db_id, data_bindings={"market_dbs": {env["prof"].db_id: str(env["db"])}}, slot=env["slot"], execution_dir=tmp_path / "imp", options=ImportVerificationOptions(initial_capital=100_000.0))
    assert imp.ok and any(c.check_id == "position_continuity" and c.passed for c in imp.checks), imp.error


@pytest.mark.slow
def test_c3_limit_order_cross_day_and_silent_strategy(
    tmp_path: Path, _base: tuple[Any, Any, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """C3 (I2/I6): Cross-day GTC limit fill uses actual fill ts_event/session; silent strategy fills still recorded."""
    sroot = tmp_path / "strategies"; sroot.mkdir()
    (sroot / "cross.py").write_text(
        "from nautilus_trader.model import enums as ne\n"
        "from nautilus_trader.model.objects import Price, Quantity\n"
        "from nautilus_trader.trading.strategy import Strategy, StrategyConfig\n"
        "class S(Strategy):\n"
        "    def __init__(self, ctx, params):\n"
        "        super().__init__(StrategyConfig()); self._c, self._p, self._sent = ctx, params, False\n"
        "    def on_start(self):\n"
        "        for i in self._c['id2c']: self.subscribe_trade_ticks(i)\n"
        "    def on_trade_tick(self, tick):\n"
        "        if self._sent: return\n"
        "        self._sent = True\n"
        "        if self._p.get('bad_attr'): self._c['register_attribution']('NO-SUCH', 'l', 'g')\n"
        "        iid = self._c['c2id']['RB2605.SHFE']\n"
        "        if self._p.get('mode') == 'limit':\n"
        "            self.submit_order(self.order_factory.limit(iid, ne.OrderSide.BUY, Quantity.from_int(1), Price(100.0, 0), ne.TimeInForce.GTC))\n"
        "        else:\n"
        "            self.submit_order(self.order_factory.market(iid, ne.OrderSide.BUY, Quantity.from_int(1), ne.TimeInForce.IOC))\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(na, "STRATEGIES_DIR", sroot)
    t1, t2 = s9b._seg_start(_base, "2026-01-05", 0), s9b._seg_start(_base, "2026-01-06", 1)
    env = _prep(tmp_path / "d", _base, [s9b._bar(t1, "RB2605.SHFE", 102.0, 102.0), s9b._bar(t2, "RB2605.SHFE", 100.0, 100.0)], [s9b._sig(t1, 0.0, "RB2605.SHFE", "2026-01-05"), s9b._sig(t2, 0.0, "RB2605.SHFE", "2026-01-06")], start="2026-01-05", end="2026-01-06")
    pl = tmp_path / "pl.json"; pl.write_text('{"mode":"limit"}', encoding="utf-8")
    rl = _run(env, tmp_path / "el", "cross:S", pl)
    assert rl.ok, rl.stderr
    rec = read_execution_record(rl.record_dir)
    fills, pos = rec.fills.to_pandas(), rec.daily_positions.to_pandas()
    assert fills["instrument_id"].tolist() == ["RB2605.SHFE"] and fills["qty"].tolist() == [1.0]
    assert fills["timestamp_utc"].tolist() == [pd.Timestamp("2026-01-06T01:00:00Z")]
    assert pos["session_date"].astype(str).tolist() == ["2026-01-06"] and pos["qty"].tolist() == [1.0]
    assert fills["leg_id"].isna().all() and fills["spread_group_id"].isna().all()

    pb = tmp_path / "pb.json"; pb.write_text('{"mode":"mkt","bad_attr":true}', encoding="utf-8")
    rb = _run(env, tmp_path / "eb", "cross:S", pb)
    assert not rb.ok and rb.exit_code == EXIT_RUNTIME_ERROR and "unmatched_fill_attribution" in rb.stderr


@pytest.mark.slow
def test_c4_native_ctx_causal_i1_truncation_and_perturbation(
    tmp_path: Path, _base: tuple[Any, Any, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """C4 (I1): Native ctx hides future tables; truncation at T1 and future close perturbation preserve t<=T1 outputs."""
    sroot = tmp_path / "strategies"; sroot.mkdir()
    (sroot / "causal.py").write_text(
        "from nautilus_trader.model import enums as ne\n"
        "from nautilus_trader.model.objects import Quantity\n"
        "from nautilus_trader.trading.strategy import Strategy, StrategyConfig\n"
        "class S(Strategy):\n"
        "    def __init__(self, ctx, params):\n"
        "        super().__init__(StrategyConfig())\n"
        "        for k in ('raw_close', 'signals', 'price_limits', 'bar_sess'): assert k not in ctx\n"
        "        self._c, self._fut, self._n = ctx, int(params['future_ns']), 0\n"
        "    def on_start(self):\n"
        "        for i in self._c['id2c']: self.subscribe_trade_ticks(i)\n"
        "    def on_trade_tick(self, tick):\n"
        "        if self._n == 0:\n"
        "            assert self._c['get_close']('RB2605.SHFE') is None\n"
        "            assert self._c['get_signal']('RB2605.SHFE', self._fut) is None\n"
        "            assert self._c['get_signal']('RB2605.SHFE') is not None\n"
        "            self.submit_order(self.order_factory.market(self._c['c2id']['RB2605.SHFE'], ne.OrderSide.BUY, Quantity.from_int(1), ne.TimeInForce.IOC))\n"
        "        self._n += 1\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(na, "STRATEGIES_DIR", sroot)
    t1, t2 = s9b._seg_start(_base, "2026-01-05", 0), s9b._seg_start(_base, "2026-01-06", 1)
    pp = tmp_path / "p.json"; pp.write_text(json.dumps({"future_ns": int(t2.value)}), encoding="utf-8")
    b1, s1 = [s9b._bar(t1, "RB2605.SHFE", 100.0, 101.0)], [s9b._sig(t1, 0.1, "RB2605.SHFE", "2026-01-05")]
    e_full = _prep(tmp_path / "f", _base, [*b1, s9b._bar(t2, "RB2605.SHFE", 101.0, 102.0)], [*s1, s9b._sig(t2, 0.5, "RB2605.SHFE", "2026-01-06")], start="2026-01-05", end="2026-01-06")
    e_trunc = _prep(tmp_path / "t", _base, b1, s1, start="2026-01-05", end="2026-01-05")
    e_pert = _prep(tmp_path / "p", _base, [*b1, s9b._bar(t2, "RB2605.SHFE", 101.0, 104.0)], [*s1, s9b._sig(t2, -0.5, "RB2605.SHFE", "2026-01-06")], start="2026-01-05", end="2026-01-06")
    recs = []
    for name, env in (("full", e_full), ("trunc", e_trunc), ("pert", e_pert)):
        r = _run(env, tmp_path / f"e_{name}", "causal:S", pp)
        assert r.ok, f"{name}: {r.stderr}"
        rec = read_execution_record(r.record_dir)
        f = rec.fills.to_pandas(); f = f[pd.to_datetime(f["timestamp_utc"], utc=True) <= t1][["instrument_id", "side", "qty", "price", "fee"]].reset_index(drop=True)
        p = rec.daily_positions.to_pandas(); p = p[p["session_date"].astype(str) <= "2026-01-05"].reset_index(drop=True)
        q = rec.equity.to_pandas(); q = q[q["session_date"].astype(str) <= "2026-01-05"][["session_date", "equity", "pnl"]].reset_index(drop=True)
        recs.append((f, p, q))
    for other in recs[1:]:
        for a, b in zip(recs[0], other):
            pd.testing.assert_frame_equal(a, b)


@pytest.mark.slow
def test_native_missing_bar_has_no_limits(tmp_path: Path, _base: tuple[Any, Any, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    """R2 #1 (I2): Missing bar at engine clock returns (None, None) limits and rejects order."""
    a, b, d1, d2 = "RB2605.SHFE", "RB2610.SHFE", "2026-01-05", "2026-01-06"
    t1, t2 = s9b._seg_start(_base, d1, 0), s9b._seg_start(_base, d2, 1)
    (tmp_path / "probe.py").write_text(
        f"from nautilus_trader.trading.strategy import Strategy, StrategyConfig\n"
        f"class Probe(Strategy):\n"
        f"    def __init__(self, ctx, params): super().__init__(StrategyConfig()); self.ctx, self.checked = ctx, False\n"
        f"    def on_start(self): self.subscribe_trade_ticks(self.ctx['c2id'][{b!r}])\n"
        f"    def on_trade_tick(self, tick):\n"
        f"        assert tick.ts_event == {int(t2.value)}\n"
        f"        assert self.ctx['get_price_limit']({a!r}) == (None, None)\n"
        f"        assert self.ctx['check_price_limit']({a!r}, True, 100.0) is False\n"
        f"        self.checked = True\n"
        f"    def on_stop(self): assert self.checked\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(na, "STRATEGIES_DIR", tmp_path)
    res = _run(_prep(tmp_path / "d", _base, [s9b._bar(t1, a), s9b._bar(t2, b)], [s9b._sig(t1, 0, a, d1), s9b._sig(t2, 0, b, d2)], d1, d2), tmp_path / "exec", "probe:Probe")
    assert res.ok, res.stderr


@pytest.mark.slow
def test_native_loader_preserves_annotation_semantics(tmp_path: Path, _base: tuple[Any, Any, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    """R2 #2: Loader compile(dont_inherit=True) preserves runtime annotation types when future annotations are absent."""
    (tmp_path / "probe.py").write_text(
        "from dataclasses import dataclass, fields\n"
        "from nautilus_trader.trading.strategy import Strategy, StrategyConfig\n"
        "@dataclass\nclass Params:\n    qty: int = 1\n"
        "assert fields(Params)[0].type is int\n"
        "class Probe(Strategy):\n"
        "    def __init__(self, ctx, params): super().__init__(StrategyConfig())\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(na, "STRATEGIES_DIR", tmp_path)
    ts = s9b._seg_start(_base, "2026-01-05", 0)
    res = _run(_prep(tmp_path / "d", _base, [s9b._bar(ts)], [s9b._sig(ts, 0)]), tmp_path / "exec", "probe:Probe")
    assert res.ok, res.stderr


@pytest.mark.parametrize("minimum", [{"min_qty": 2}, {"min_notional": 190}])
def test_nere3424_perp_group_close_exempts_last_lot(tmp_path, minimum):
    from tests import test_backtest_backend_crypto_perp_native as cp

    cid, day = cp._C, cp._S0
    ts = cp._ts(f"{day}T00:00:00Z")
    book = pd.DataFrame([dict(instrument_id=cid, timestamp_utc=ts, sequence=1,
                              bid_prices=[99], ask_prices=[100], bid_sizes=[10], ask_sizes=[10])])
    env = cp._build_crypto_env(
        tmp_path, bars_rows=cp._bars_4h(cid, [day], 100), signal_rows=[cp._signal(day, 0, 0)],
        specs={cid: {"qty_step": 1, **minimum}}, l2_df=book, end=day,
        mark_df=pd.DataFrame(cp._mark_4h(cid, [day], lambda *_: (100,) * 3)),
    )

    class CloseGroup(cp.CryptoPerpStrategy):
        def on_step(self, ctx):
            if ctx.ts_ns == ts.value:
                for group in ("a", "b"):
                    ctx.submit_order(cid, "BUY", 3, spread_group_id=group)
                for qty in (2, 1):
                    ctx.submit_order(cid, "SELL", qty, spread_group_id="a", reduce_only=True)

    run = cp.run_crypto_perp_backtest(
        record_dir=tmp_path / "rec", snapshot_dir=env["snap"], signal_pack=env["signal_dir"],
        slot=env["slot"], contract_specs=env["specs"], rules=cp._perp_rules(fill_kind="l2_orderbook", fee_rate=0),
        config=cp.CryptoPerpConfig(), strategy=CloseGroup(), bundle_hash=env["bundle"].bundle_hash,
        signal_file_sha256=env["signal_sha"], snapshot_manifest_sha256=env["snap"].manifest_sha256,
        backend_config_sha256=cp._CFG_SHA,
    )
    rec = read_execution_record(run.record_dir)
    assert [(f["spread_group_id"], f["side"], f["qty"]) for f in rec.fills.to_pylist()] == [
        ("a", "BUY", 3), ("b", "BUY", 3), ("a", "SELL", 2), ("a", "SELL", 1),
    ]
    assert rec.daily_positions["qty"].to_pylist() == [3]
