"""Spec-First and invariant tests for execution_record.v2 importer + I5 reconciliation."""
from __future__ import annotations

from dataclasses import asdict, replace
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import duckdb, pandas as pd, pyarrow as pa, pyarrow.parquet as pq, pytest

from backtest_and_analysis.execution_record.metrics import compute_record_metrics
from factor_synthesis.strategy_bundle import (
    BundleArtifactRef, StrategyBundle, StrategyFactorSpec, sha256_file, write_strategy_bundle,
)
from targets.signal_export import SignalExportTarget
from tools.backtest_backends import importer as importer_mod
from tools.backtest_backends.importer import (
    ImportCheckId, ImportVerificationOptions, LOSS_DEVIATIONS_FILENAME, LOSS_REPORT_FILENAME,
    LOSS_REPORT_SCHEMA_VERSION, _BarRow, _reconcile_i5, import_execution_record,
)
from tools.backtest_backends.launcher import FailureReason
from tools.backtest_backends.snapshot import export_backtest_snapshot
from utils.bars.catalog import CatalogEntry, register_entry
from utils.contracts.execution_record import BackendId, TABLE_SCHEMAS, read_execution_record, write_execution_record
from utils.market_db import MarketDbProfile, init_market_db
from utils.session_calendar import SessionCalendar
from utils.slots import ExecutionProfile
from utils.time_axis import BarSchedule

_START, _END, _S0, _S1, _S2, _CFG_SHA, _CAP = "2025-12-29", "2026-01-08", "2025-12-30", "2025-12-31", "2026-01-05", "b" * 64, 1_000_000.0


def _profile(db_id: str = "cn_fut_imp", currency: str = "CNY", freqs: tuple[str, ...] = ("1d",)) -> MarketDbProfile:
    return MarketDbProfile(
        schema_version=1, db_id=db_id, market_domain="cn_futures", allowed_slot_providers=("duckdb_table",),
        asset_classes=("futures",), exchanges=("SHFE",), exchange_aliases={}, timezone="Asia/Shanghai",
        calendar_id="SHFE_RB", calendar_source="exchange_schedule", calendar_coverage=f"{_START}..{_END}",
        instrument_id_pattern=r"^[A-Za-z]+\d{4}\.SHFE$", currency=currency, frequencies=freqs, session_views=("ETH",),
        default_execution_profile="cn_futures_sim", market_rules={"st_filter": False, "price_limit": False, "t_plus": 0},
        created_at_utc="2025-12-29T00:00:00Z",
    )


def _slot(prof: MarketDbProfile) -> SimpleNamespace:
    cal = SessionCalendar("SHFE_RB", _START, _END, rth_reference_calendar="SHFE_Day")
    return SimpleNamespace(slot_id="cn_futures_rb", slot_config_hash="a" * 64, adjustment_policy="none", calendar=cal, bar_feed=SimpleNamespace(view="ETH", frequency=None), market_db_profile=prof)


def _write_bundle(tmp_path: Path, slot: Any, frequency: str = "1d") -> tuple[Path, StrategyBundle]:
    bdir, src = tmp_path / "bundle", tmp_path / "src"
    src.mkdir(parents=True, exist_ok=True)
    mf, rf, nf, ef = src / "w.json", src / "r.csv", src / "n.csv", src / "e.json"
    mf.write_text('{"index":{"models":[{"train_end":"2025-12-29","weights":{"f1":1.0},"feature_names":["f1"]}]},"metadata":{"method":"weighted_sum"}}\n', encoding="utf-8")
    rf.write_text("date,net_return\n2025-12-30,0.0\n", encoding="utf-8")
    nf.write_text("date,nav\n2025-12-30,1.0\n", encoding="utf-8")
    ef.write_text(json.dumps({"schema_version": "execution_result.v1", "command": "factor-synthesis", "run_id": "r1", "execution_id": "e1", "config_sha256": _CFG_SHA, "execution": {"expected": 1, "completed": 1, "failed": 0, "errors": [], "status": "succeeded"}, "metrics": {}, "artifacts": []}), encoding="utf-8")
    ep = ExecutionProfile("close", "close", 0, 0, "decimal", "endpoints_only", "cross_session", True, 1.0, 0.0, 0.5, None)
    bundle = StrategyBundle(
        strategy_id="rb_roll_s7", slot_id=slot.slot_id, slot_config_hash="1" * 64, calendar_hash=slot.calendar.calendar_hash,
        slot_data_fingerprint={"snapshot": slot.slot_id}, frequency=frequency,
        factors=(StrategyFactorSpec("f1", "3" * 64, frequency, "zscore", (), "factors.f1"),), synthesis_method="weighted_sum",
        model_artifacts=(BundleArtifactRef("models/w.json", sha256_file(mf), "model_bundle", mf.stat().st_size),),
        preprocessing_params={"preprocess": {"f1": "zscore"}}, random_seed=42, rebalance_config={"rebalance_freq": "daily", "selection_mode": "top_k", "top_k": 1},
        execution_profile=asdict(ep), universe_filter={"use_dynamic_pools": False}, allow_short=True, benchmark_instrument=None,
        performance_summary={"annual_return": 0.1, "sharpe_ratio": 1.0, "max_drawdown": -0.05, "annual_turnover": 1.0},
        backtest_returns=BundleArtifactRef("backtest/r.csv", sha256_file(rf), "backtest_returns", rf.stat().st_size),
        backtest_nav=BundleArtifactRef("backtest/n.csv", sha256_file(nf), "backtest_nav", nf.stat().st_size),
        execution_result_ref="provenance/e.json", execution_result_sha256=sha256_file(ef),
    )
    write_strategy_bundle(bundle, bdir, source_files={"models/w.json": mf, "backtest/r.csv": rf, "backtest/n.csv": nf, "provenance/e.json": ef})
    return bdir, bundle


def _build_env(tmp_path: Path, *, roll_gap: float = 200.0, target_w: float = 0.3) -> dict[str, Any]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    prof = _profile()
    slot = _slot(prof)
    cal = slot.calendar
    opens = {s: cal.session_on(s, "ETH").segments[0][0] for s in (_S0, _S1, _S2)}
    closes = {s: cal.session_on(s, "ETH").segments[-1][1] for s in (_S0, _S1, _S2)}
    bars = [
        ("RB2505.SHFE", _S0, 2990.0, 3020.0, 2980.0, 3000.0), ("RB2505.SHFE", _S1, 3005.0, 3035.0, 2995.0, 3020.0), ("RB2505.SHFE", _S2, 3020.0, 3045.0, 3010.0, 3030.0),
        ("RB2510.SHFE", _S0, 2990.0 + roll_gap, 3020.0 + roll_gap, 2980.0 + roll_gap, 3000.0 + roll_gap),
        ("RB2510.SHFE", _S1, 3005.0 + roll_gap, 3035.0 + roll_gap, 2995.0 + roll_gap, 3020.0 + roll_gap),
        ("RB2510.SHFE", _S2, 3020.0 + roll_gap, 3055.0 + roll_gap, 3010.0 + roll_gap, 3040.0 + roll_gap),
    ]
    db_path = tmp_path / "market.duckdb"
    init_market_db(db_path, prof)
    with duckdb.connect(str(db_path)) as conn:
        conn.register("bars_src", pd.DataFrame([{"instrument_id": c, "timestamp_utc": opens[s], "frequency": "1d", "open": o, "high": h, "low": l, "close": cl, "volume": 1000} for c, s, o, h, l, cl in bars]))
        conn.execute("CREATE TABLE market_bars AS SELECT * FROM bars_src")
        register_entry(conn, CatalogEntry("1d", "market_bars", calendar_hash=cal.calendar_hash))
    bdir, bundle = _write_bundle(tmp_path, slot)
    sdir = tmp_path / "signal_pack"
    sig_rows = [
        {
            "timestamp_utc": opens[s].strftime("%Y-%m-%dT%H:%M:%SZ"),
            "session_id": s,
            "instrument_id": cid,
            "target_weight": target_w,
        }
        for s, cid in ((_S0, "RB2505.SHFE"), (_S1, "RB2510.SHFE"), (_S2, "RB2510.SHFE"))
    ]
    SignalExportTarget().export(bdir, sdir, target_positions=sig_rows, market_db=db_path, slot=slot)
    bindings = {"market_dbs": {prof.db_id: str(db_path)}}
    snap = export_backtest_snapshot(sdir, tmp_path / "exec_snap", slot=slot, data_bindings=bindings)
    return {"db_path": db_path, "signal_dir": sdir, "slot": slot, "profile": prof, "bindings": bindings, "snap": snap, "bundle_hash": bundle.bundle_hash, "signal_sha": sha256_file(sdir / "target_positions.parquet"), "opens": opens, "closes": closes, "roll_gap": roll_gap}


def _write_record(
    rec_dir: Path, env: dict[str, Any], *, qty: float = 2.0, mult: float = 10.0, init_eq: float = _CAP,
    price_ov: tuple[int, float] | None = None, ts_ov: tuple[int, pd.Timestamp] | None = None,
    drop_fill: int | None = None, roll_eq_bump: float = 0.0,
    bundle_hash: str | None = None, signal_sha: str | None = None, snap_sha: str | None = None,
) -> Path:
    opens, closes, gap = env["opens"], env["closes"], env["roll_gap"]
    fills = [
        {"fill_id": "f1", "timestamp_utc": opens[_S0], "instrument_id": "RB2505.SHFE", "side": "BUY", "qty": qty, "price": 3000.0, "multiplier": mult, "fee": 0.0, "leg_id": None, "spread_group_id": None},
        {"fill_id": "f2", "timestamp_utc": opens[_S1], "instrument_id": "RB2505.SHFE", "side": "SELL", "qty": qty, "price": 3020.0, "multiplier": mult, "fee": 0.0, "leg_id": None, "spread_group_id": None},
        {"fill_id": "f3", "timestamp_utc": opens[_S1], "instrument_id": "RB2510.SHFE", "side": "BUY", "qty": qty, "price": 3020.0 + gap, "multiplier": mult, "fee": 0.0, "leg_id": None, "spread_group_id": None},
    ]
    if price_ov is not None:
        fills[price_ov[0]]["price"] = price_ov[1]
    if ts_ov is not None:
        fills[ts_ov[0]]["timestamp_utc"] = ts_ov[1]
    if drop_fill is not None:
        fills.pop(drop_fill)
    pos = [{"session_date": _S0, "instrument_id": "RB2505.SHFE", "qty": qty}, {"session_date": _S1, "instrument_id": "RB2505.SHFE", "qty": 0.0}, {"session_date": _S1, "instrument_id": "RB2510.SHFE", "qty": qty}, {"session_date": _S2, "instrument_id": "RB2510.SHFE", "qty": qty}]
    pnl0, pnl1, pnl2 = 0.0, 20.0 * qty * mult + roll_eq_bump, 20.0 * qty * mult
    eq_tbl = pa.table({"timestamp_utc": [closes[_S0], closes[_S1], closes[_S2]], "session_date": [_S0, _S1, _S2], "equity": [init_eq + pnl0, init_eq + pnl0 + pnl1, init_eq + pnl0 + pnl1 + pnl2], "pnl": [pnl0, pnl1, pnl2]}, schema=TABLE_SCHEMAS["equity"])
    costs_tbl = pa.table({"session_date": [_S0, _S1, _S2], "commission": [0.0, 0.0, 0.0], "slippage": [0.0, 0.0, 0.0], "other": [0.0, 0.0, 0.0]}, schema=TABLE_SCHEMAS["costs"])
    fills_tbl = pa.Table.from_pylist(fills, schema=TABLE_SCHEMAS["fills"]) if fills else pa.table({f.name: pa.array([], type=f.type) for f in TABLE_SCHEMAS["fills"]}, schema=TABLE_SCHEMAS["fills"])
    return write_execution_record(
        rec_dir, fills=fills_tbl, daily_positions=pa.Table.from_pylist(pos, schema=TABLE_SCHEMAS["daily_positions"]), equity=eq_tbl, costs=costs_tbl,
        bundle_hash=bundle_hash or env["bundle_hash"], signal_file_sha256=signal_sha or env["signal_sha"],
        snapshot_manifest_sha256=snap_sha or env["snap"].manifest_sha256, backend_id=BackendId.NAUTILUS, backend_version="1.231.0", backend_config_sha256=_CFG_SHA,
    )


_IMP_TOP_KEYS = frozenset({
    "signal_pack", "snapshot_manifest", "market_db", "data_bindings", "slot", "execution_dir", "protected",
})


def _imp(rec: Path, env: dict[str, Any], **kw: Any) -> Any:
    kw.setdefault("signal_pack", env["signal_dir"])
    kw.setdefault("snapshot_manifest", env["snap"])
    kw.setdefault("data_bindings", env["bindings"])
    kw.setdefault("slot", env["slot"])
    if "options" in kw:
        return import_execution_record(rec, **kw)
    kw.setdefault("initial_capital", _CAP)
    top_kw = {k: v for k, v in kw.items() if k in _IMP_TOP_KEYS}
    opt_kw = {k: v for k, v in kw.items() if k not in _IMP_TOP_KEYS}
    return import_execution_record(rec, **top_kw, options=ImportVerificationOptions(**opt_kw))


@pytest.mark.parametrize(("case", "price_ov", "ts_ov"), [
    ("above_high_by_1_tick", (0, 3021.0), None), ("below_low_by_1_tick", (0, 2979.0), None),
    ("no_bar_on_holiday", None, (2, pd.Timestamp("2026-01-01T02:00:00Z"))), ("night_to_day_break", None, (0, pd.Timestamp("2025-12-29T15:30:00Z"))),
])
def test_ce1_fill_outside_bar_range_rejected(tmp_path: Path, case: str, price_ov: tuple[int, float] | None, ts_ov: tuple[int, pd.Timestamp] | None) -> None:
    """CE1 + R1 Blocker 1: Fill outside [low, high], missing bar, or in non-trading break is rejected."""
    env = _build_env(tmp_path)
    if case == "night_to_day_break":
        assert env["slot"].calendar.session_at(ts_ov[1]) is None
    rec = _write_record(tmp_path / f"rec_{case}", env, price_ov=price_ov, ts_ov=ts_ov)
    res = _imp(rec, env)
    assert not res.ok and res.failure_reason is FailureReason.RECORD_REJECTED and res.failed_check_id == ImportCheckId.FILL_OUTSIDE_BAR_RANGE.value and not (rec.parent / LOSS_REPORT_FILENAME).exists()


def test_ce2_position_continuity_missing_fill_and_post_expiry(tmp_path: Path) -> None:
    """CE2 (I6): Dropping one fill or holding after expiry is rejected with position_continuity."""
    env = _build_env(tmp_path)
    assert _imp(_write_record(tmp_path / "rec_drop", env, drop_fill=1), env).failed_check_id == ImportCheckId.POSITION_CONTINUITY.value
    assert _imp(_write_record(tmp_path / "rec_exp", env), env, contract_expiries={"RB2510.SHFE": _S1}).failed_check_id == ImportCheckId.POSITION_CONTINUITY.value


@pytest.mark.parametrize("tamper", ["manifest_1_byte", "bundle_hash", "signal_sha", "snap_sha", "market_db_identity"])
def test_ce3_provenance_mismatch_rejected(tmp_path: Path, tamper: str) -> None:
    """CE3: Tampering snapshot manifest by 1 byte or any provenance binding is rejected."""
    env = _build_env(tmp_path)
    rec = _write_record(tmp_path / f"rec_{tamper}", env, **({tamper: "0" * 64} if tamper in ("bundle_hash", "signal_sha", "snap_sha") else {}))
    bindings = env["bindings"]
    if tamper == "manifest_1_byte":
        raw = bytearray(env["snap"].manifest_path.read_bytes()); raw[-2] ^= 0x01; env["snap"].manifest_path.write_bytes(bytes(raw))
    elif tamper == "market_db_identity":
        alt_db = tmp_path / "alt.duckdb"; init_market_db(alt_db, _profile(currency="USD"))
        bindings = {"market_dbs": {env["profile"].db_id: str(alt_db)}}
    res = _imp(rec, env, snapshot_manifest=env["snap"].manifest_path, data_bindings=bindings)
    assert not res.ok and res.failure_reason is FailureReason.RECORD_REJECTED and res.failed_check_id == ImportCheckId.PROVENANCE_MISMATCH.value


@pytest.mark.parametrize(
    ("case", "reason"),
    [
        ("clean", None),
        ("roll_gap", "I3 MTM mismatch"),
        ("phantom_pnl", "equity delta"),
        ("daily_pnl_mismatch", "I3 MTM mismatch"),
        ("pnl_roundoff", None),
        ("commission", "costs.commission"),
    ],
)
def test_ce4_i3_roll_gap_clean_vs_polluted_equity(tmp_path: Path, case: str, reason: str | None) -> None:
    """CE4 (I3): Roll with gap Δ=200 passes when MTM equity is clean (A) and rejects when inflated by Δ*qty*mult (B)."""
    env, qty, mult = _build_env(tmp_path, roll_gap=200.0), 2.0, 10.0
    rec = _write_record(
        tmp_path / "base", env, qty=qty, mult=mult,
        roll_eq_bump=200.0 * qty * mult if case == "roll_gap" else 0.0,
    )
    if case in {"phantom_pnl", "daily_pnl_mismatch", "pnl_roundoff", "commission"}:
        base = read_execution_record(rec)
        fills, positions, equity, costs = base.fills, base.daily_positions, base.equity, base.costs
        if case == "commission":
            costs = costs.set_column(1, "commission", pa.array([9999.0, 0.0, 0.0]))
        else:
            fills, positions = fills.slice(0, 0), positions.slice(0, 0)
            eq_values, pnl_values = {
                "phantom_pnl": ([_CAP] * 3, [0.9, 0.8, 0.9]),
                "daily_pnl_mismatch": ([_CAP + 0.9, _CAP + 0.8, _CAP + 0.9], [0.9, -0.1, 0.1]),
                "pnl_roundoff": ([_CAP] * 3, [9e-10, 8e-10, 9e-10]),
            }[case]
            equity = equity.set_column(2, "equity", pa.array(eq_values))
            equity = equity.set_column(3, "pnl", pa.array(pnl_values))
        rec = write_execution_record(
            tmp_path / case, fills=fills, daily_positions=positions, equity=equity, costs=costs,
            bundle_hash=env["bundle_hash"], signal_file_sha256=env["signal_sha"],
            snapshot_manifest_sha256=env["snap"].manifest_sha256, backend_id=BackendId.NAUTILUS,
            backend_version="1.231.0", backend_config_sha256=_CFG_SHA,
        )
    result = _imp(rec, env)
    if reason is None:
        assert result.ok and all(check.passed for check in result.checks)
        if case == "pnl_roundoff":
            assert result.daily_net_pnl == dict.fromkeys((_S0, _S1, _S2), 0.0)
            raw = compute_record_metrics(result.record, book=_CAP, capital_base=_CAP)
            assert raw.sharpe is None and raw.returns is not None and raw.returns > 0.0
            verified = compute_record_metrics(
                result.record, book=_CAP, capital_base=_CAP, verified_daily_pnl=result.daily_net_pnl,
            )
            assert verified.sharpe is None and verified.returns == 0.0 and verified.n_days == 3
    else:
        assert not result.ok and result.failure_reason is FailureReason.RECORD_REJECTED
        assert result.failed_check_id == ImportCheckId.EQUITY_MISMATCH.value and reason in result.error
        assert not (rec.parent / LOSS_REPORT_FILENAME).exists()


@pytest.mark.parametrize("fee_offset", [0.0, 0.0001], ids=["balance_roundoff", "beyond_roundoff"])
def test_mtm_small_fee_at_large_capital(tmp_path: Path, fee_offset: float) -> None:
    env = _build_env(tmp_path)
    cap, fee = 2e10, 0.1
    r = read_execution_record(_write_record(tmp_path / "src_rec", env, init_eq=cap))
    e = cap - (fee + fee_offset)
    eq = r.equity.set_column(2, "equity", pa.array([e, e + 400., e + 800.]))
    eq = eq.set_column(3, "pnl", pa.array([e - cap, 400., 400.]))
    fees = pa.array([fee, 0., 0.])
    path = write_execution_record(
        tmp_path / "fee_rec", fills=r.fills.set_column(7, "fee", fees),
        daily_positions=r.daily_positions, equity=eq,
        costs=r.costs.set_column(1, "commission", fees),
        bundle_hash=env["bundle_hash"], signal_file_sha256=env["signal_sha"],
        snapshot_manifest_sha256=env["snap"].manifest_sha256,
        backend_id=r.metadata.backend_id, backend_version=r.metadata.backend_version,
        backend_config_sha256=_CFG_SHA,
    )
    result = _imp(path, env, initial_capital=cap)
    if fee_offset:
        assert result.failed_check_id == ImportCheckId.EQUITY_MISMATCH.value
        assert "I3 MTM mismatch" in result.error
        return
    assert result.ok, result.error
    assert result.daily_net_pnl == {_S0: -fee, _S1: 400., _S2: 400.}
    assert result.fill_session_dates == {"f1": _S0, "f2": _S1, "f3": _S1}


def test_ce5_i5_reconciliation_reports_lot_rounding_without_rejecting(tmp_path: Path) -> None:
    """CE5 (I5): Target weight 0.30 vs lot-rounded actual 0.27 reports -0.03 deviation and accepts the record."""
    env, exec_dir = _build_env(tmp_path, roll_gap=0.0, target_w=0.30), tmp_path / "exec_i5"
    rec = _write_record(exec_dir / "execution_record", env, qty=9.0, mult=10.0, init_eq=_CAP)
    res = _imp(rec, env, snapshot_manifest=env["snap"].manifest_path, slot=None, execution_dir=exec_dir, weight_tolerance=0.01)
    assert res.ok and res.reconciliation_summary is not None and res.reconciliation_table is not None
    s0 = res.reconciliation_table.loc[res.reconciliation_table["session_date"] == _S0].iloc[0]
    exp_aw = (9.0 * 10.0 * 2990.0) / (_CAP + 9.0 * (2990.0 - 3000.0) * 10.0)
    assert s0["actual_weight"] == pytest.approx(exp_aw, abs=1e-12)
    assert s0["weight_deviation"] == pytest.approx(exp_aw - 0.30, abs=1e-12)
    report = json.loads(res.report_path.read_text(encoding="utf-8"))
    assert res.reconciliation_summary.exceeding_tolerance_bars >= 1 and report["schema_version"] == LOSS_REPORT_SCHEMA_VERSION and report["deviations_sha256"] == sha256_file(res.deviations_path) and len(pq.read_table(res.deviations_path)) == len(res.reconciliation_table)


def test_record_schema_failure_rejected(tmp_path: Path) -> None:
    """Invalid execution_record.v2 directory is rejected with record_schema."""
    env, bad = _build_env(tmp_path), tmp_path / "bad_record"
    bad.mkdir(); (bad / "record.json").write_text('{"schema_version": "bad"}\n', encoding="utf-8")
    assert _imp(bad, env).failed_check_id == ImportCheckId.RECORD_SCHEMA.value


@pytest.mark.parametrize("extra_contract", [False, True], ids=["one_contract", "shared_bar"])
def test_reconciliation_keeps_both_bars_in_one_session(extra_contract: bool) -> None:
    """R1 Blocker 2 (I5): Two signal timestamps in one session are both preserved and scored."""
    ts = pd.to_datetime(["2025-12-30T01:00Z", "2025-12-30T02:00Z"])
    signals = pd.DataFrame(
        {"timestamp_utc": ts, "session_id": [_S0, _S0], "instrument_id": ["X", "X"], "target_weight": [0.1, 0.2]}
    )
    bars = [_BarRow("X", int(t.value), int(t.value), _S0, 100.0, 100.0, 100.0, 100.0) for t in ts]
    exact = {("X", b.start_ns): b for b in bars}
    if extra_contract:
        signals.loc[len(signals)] = [ts[0], _S0, "Y", 0.0]
        exact[("Y", bars[0].start_ns)] = replace(bars[0], instrument_id="Y")
    fill = {
        "fill_id": "f1", "instrument_id": "X", "session_date": _S0, "ts_ns": int(ts[0].value),
        "qty": 2.0, "signed_qty": 2.0, "price": 100.0, "multiplier": 1.0, "fee": 0.0,
    }
    table, summary = _reconcile_i5(
        signals, {_S0: {"X": 2.0}}, {_S0: 1000.0}, {("X", _S0): bars[-1]},
        exact_bars=exact, bars_by_inst={"X": bars},
        matched_fills=[fill], sess_segs={}, costs_other={}, expected_sessions=[_S0],
        initial_capital=1000.0, multipliers={"X": 1.0}, weight_tolerance=0.01, qty_eps=1e-9,
    )
    assert (
        table["timestamp_utc"].tolist() == ([ts[0], *ts] if extra_contract else ts.tolist())
        and table["weight_deviation"].tolist() == pytest.approx([0.1, 0.0, 0.0] if extra_contract else [0.1, 0.0])
        and (summary.bar_count, summary.exceeding_tolerance_bars) == (2, 1)
    )
    assert (summary.compared_count, summary.coverage) == (2, 1.0)


def test_snapshot_is_bound_to_exact_signal_pack(tmp_path: Path) -> None:
    """R1 Blocker 3: Snapshot bound to signal pack A rejects signal pack B from same bundle."""
    env, pack = _build_env(tmp_path), tmp_path / "other_signal_pack"
    SignalExportTarget().export(tmp_path / "bundle", pack, target_positions=pd.read_parquet(env["signal_dir"] / "target_positions.parquet").assign(target_weight=0.4), market_db=env["db_path"], slot=env["slot"])
    rec = _write_record(tmp_path / "rec_other", env, signal_sha=sha256_file(pack / "target_positions.parquet"))
    assert _imp(rec, env, signal_pack=pack).failed_check_id == ImportCheckId.PROVENANCE_MISMATCH.value


@pytest.mark.parametrize(("expiry", "mult", "check"), [(_S1, 10.0, ImportCheckId.POSITION_CONTINUITY), ("2026-10-15", 20.0, ImportCheckId.EQUITY_MISMATCH)])
def test_uses_canonical_contract_specs(tmp_path: Path, expiry: str, mult: float, check: ImportCheckId) -> None:
    """R1 Blocker 4 (I6/I3): Canonical instrument_metadata contract_expiry and point_value are enforced."""
    env = _build_env(tmp_path)
    with duckdb.connect(str(env["db_path"])) as conn:
        conn.execute("CREATE TABLE instrument_metadata(instrument_id VARCHAR, contract_expiry VARCHAR, point_value DOUBLE)")
        conn.execute("INSERT INTO instrument_metadata VALUES ('RB2505.SHFE', '2026-05-15', 10), ('RB2510.SHFE', ?, 10)", [expiry])
    assert _imp(_write_record(tmp_path / "rec_specs", env, mult=mult), env).failed_check_id == check.value


def test_rejects_record_with_missing_final_session(tmp_path: Path) -> None:
    """R1 Blocker 5 (I6/I3): Removing final session equity/positions/costs is rejected."""
    env = _build_env(tmp_path)
    valid = read_execution_record(_write_record(tmp_path / "valid", env)); m = valid.metadata
    rec = write_execution_record(
        tmp_path / "truncated", fills=valid.fills, daily_positions=valid.daily_positions.slice(0, 3), equity=valid.equity.slice(0, 2), costs=valid.costs.slice(0, 2),
        bundle_hash=m.bundle_hash, signal_file_sha256=m.signal_file_sha256, snapshot_manifest_sha256=m.snapshot_manifest_sha256,
        backend_id=m.backend_id, backend_version=m.backend_version, backend_config_sha256=m.backend_config_sha256,
    )
    res = _imp(rec, env)
    assert res.failure_reason is FailureReason.RECORD_REJECTED and res.failed_check_id in {ImportCheckId.POSITION_CONTINUITY.value, ImportCheckId.EQUITY_MISMATCH.value}


def test_requires_trusted_starting_capital_for_external_equity(tmp_path: Path) -> None:
    """R1 Blocker 6 (I3): Missing or mismatched initial_capital is rejected with equity_mismatch."""
    env = _build_env(tmp_path)
    rec = _write_record(tmp_path / "shifted", env, init_eq=1_004_000.0)
    for cap in (None, _CAP):
        assert _imp(rec, env, initial_capital=cap).failed_check_id == ImportCheckId.EQUITY_MISMATCH.value


def test_dual_grid_1h_fill_within_session_clock_bar_passes(tmp_path: Path) -> None:
    """Legacy mixed-grid snapshots still match an intra-bar fill during import."""
    from tools.backtest_backends.snapshot import compute_stable_snapshot_sha256
    from tools.remote.snapshot_export import export_snapshot

    prof = replace(_profile(freqs=("1h",)), profile_hash=""); slot = _slot(prof); cal, day = slot.calendar, "2026-01-05"
    strats = {"RB2505.SHFE": "segment_anchored", "RB2510.SHFE": "session_clock"}
    rows = [{"instrument_id": cid, "timestamp_utc": ts, "frequency": "1h", "open": 3500.0, "high": 3520.0, "low": 3480.0, "close": 3500.0, "volume": 100} for cid, st in strats.items() for ts in BarSchedule(cal, "1h", view="ETH", bucket_strategy=st).for_session(day)["start_utc"]]
    db = tmp_path / "dual.duckdb"; init_market_db(db, prof)
    with duckdb.connect(str(db)) as conn:
        conn.register("src_bars", pd.DataFrame(rows)); conn.execute("CREATE TABLE market_bars_1h AS SELECT * FROM src_bars")
        for cid, st in strats.items():
            register_entry(conn, CatalogEntry("1h", "market_bars_1h", instrument_id=cid, bucket_strategy=st, calendar_hash=cal.calendar_hash))
    bdir, bundle = _write_bundle(tmp_path, slot, frequency="1h"); sdir = tmp_path / "sig_1h"; close_ts = cal.session_on(day, "ETH").segments[-1][1]
    signal_manifest = SignalExportTarget().export(bdir, sdir, target_positions=[{"timestamp_utc": close_ts.strftime("%Y-%m-%dT%H:%M:%SZ"), "session_id": day, "instrument_id": cid, "target_weight": 0.035} for cid in strats], market_db=db, slot=slot)
    bindings = {"market_dbs": {prof.db_id: str(db)}}
    snap_dir = tmp_path / "legacy_snapshot"
    snap = export_snapshot(
        snap_dir, date_window=dict(start=day, feature_end=day, label_end=day),
        market_db=db, market_slot=slot, instruments=list(strats), frequency="1h",
        tables=["market_bars_1h"], require_remote_enabled=False,
        extra_pit_metadata={
            **signal_manifest.metadata["market_identity"], "view": "ETH",
            "signal_bundle_hash": signal_manifest.bundle_hash, "signal_manifest_hash": signal_manifest.manifest_hash,
        },
    )
    rec = write_execution_record(
        tmp_path / "rec_1h_ok",
        fills=pa.Table.from_pylist([{"fill_id": "f1", "timestamp_utc": pd.Timestamp("2026-01-05T03:20:00Z"), "instrument_id": "RB2510.SHFE", "side": "BUY", "qty": 1.0, "price": 3500.0, "multiplier": 10.0, "fee": 0.0, "leg_id": None, "spread_group_id": None}], schema=TABLE_SCHEMAS["fills"]),
        daily_positions=pa.Table.from_pylist([{"session_date": day, "instrument_id": "RB2510.SHFE", "qty": 1.0}], schema=TABLE_SCHEMAS["daily_positions"]),
        equity=pa.table({"timestamp_utc": [close_ts], "session_date": [day], "equity": [_CAP], "pnl": [0.0]}, schema=TABLE_SCHEMAS["equity"]),
        costs=pa.table({"session_date": [day], "commission": [0.0], "slippage": [0.0], "other": [0.0]}, schema=TABLE_SCHEMAS["costs"]),
        bundle_hash=bundle.bundle_hash, signal_file_sha256=sha256_file(sdir / "target_positions.parquet"),
        snapshot_manifest_sha256=compute_stable_snapshot_sha256(snap), backend_id=BackendId.NAUTILUS, backend_version="1.231.0", backend_config_sha256=_CFG_SHA,
    )
    assert import_execution_record(
        rec, signal_pack=sdir, snapshot_manifest=snap_dir, data_bindings=bindings, slot=slot,
        options=ImportVerificationOptions(initial_capital=_CAP, require_exact_open=False),
    ).ok


def test_import_uses_rth_snapshot_override(tmp_path: Path) -> None:
    """S7b CE1/CE2 (I2): RTH snapshot pins pit_metadata['view'], changes manifest_sha256, and imports under ETH slot."""
    env = _build_env(tmp_path)
    cal = env["slot"].calendar
    with duckdb.connect(str(env["db_path"])) as conn:
        for s in (_S0, _S1, _S2):
            segments = cal.session_on(s, "RTH").segments
            conn.execute(
                "INSERT INTO market_bars SELECT * REPLACE (? AS timestamp_utc) "
                "FROM market_bars WHERE timestamp_utc = ?",
                [segments[0][0], env["opens"][s]],
            )
            env["opens"][s], env["closes"][s] = segments[0][0], segments[-1][1]
    eth_snap = export_backtest_snapshot(
        env["signal_dir"], tmp_path / "eth", slot=env["slot"], data_bindings=env["bindings"]
    )
    rth_snap = export_backtest_snapshot(
        env["signal_dir"], tmp_path / "rth", slot=env["slot"], data_bindings=env["bindings"], view="RTH"
    )
    assert eth_snap.manifest.pit_metadata["view"] == "ETH"
    assert rth_snap.manifest.pit_metadata["view"] == "RTH"
    assert rth_snap.manifest_sha256 != eth_snap.manifest_sha256
    env["snap"] = rth_snap
    ts = pd.Timestamp("2025-12-30T01:01Z")
    rec = _write_record(tmp_path / "rec_rth", env, ts_ov=(0, ts))
    result = _imp(rec, env, require_exact_open=False)
    assert result.ok, result.error


@pytest.mark.parametrize(
    ("drop_sess", "end_date", "dates", "equities", "pnls", "cost_idx"),
    [
        (_S1, None, [_S0, _S2], [_CAP, _CAP + 600.0], [0.0, 600.0], [0, 2]),
        (_S2, _S2, [_S0, _S1], [_CAP, _CAP + 400.0], [0.0, 400.0], [0, 1]),
    ],
)
def test_rejects_missing_session_between_signals(
    tmp_path: Path,
    drop_sess: str,
    end_date: str | None,
    dates: list[str],
    equities: list[float],
    pnls: list[float],
    cost_idx: list[int],
) -> None:
    """S7b CE3 & CE4 (I6/I3): Omitting an uncovered middle or trailing snapshot session is rejected."""
    env, pack = _build_env(tmp_path), tmp_path / "sparse_signals"
    signals = pd.read_parquet(env["signal_dir"] / "target_positions.parquet")
    sparse = signals.loc[signals.session_id != drop_sess].assign(instrument_id="RB2505.SHFE")
    SignalExportTarget().export(
        tmp_path / "bundle", pack, target_positions=sparse, market_db=env["db_path"], slot=env["slot"]
    )
    snap = export_backtest_snapshot(
        pack, tmp_path / "sparse_exec", slot=env["slot"], data_bindings=env["bindings"], end_date=end_date
    )
    base = read_execution_record(_write_record(tmp_path / "base", env))
    pos = pa.Table.from_pylist(
        [{"session_date": s, "instrument_id": "RB2505.SHFE", "qty": 2.0} for s in dates],
        schema=TABLE_SCHEMAS["daily_positions"],
    )
    equity = pa.table(
        {"timestamp_utc": [env["closes"][s] for s in dates], "session_date": dates, "equity": equities, "pnl": pnls},
        schema=TABLE_SCHEMAS["equity"],
    )
    rec = write_execution_record(
        tmp_path / "partial",
        fills=base.fills.slice(0, 1),
        daily_positions=pos,
        equity=equity,
        costs=base.costs.take(cost_idx),
        bundle_hash=base.metadata.bundle_hash,
        signal_file_sha256=sha256_file(pack / "target_positions.parquet"),
        snapshot_manifest_sha256=snap.manifest_sha256,
        backend_id=base.metadata.backend_id,
        backend_version=base.metadata.backend_version,
        backend_config_sha256=_CFG_SHA,
    )
    res = _imp(rec, env, signal_pack=pack, snapshot_manifest=snap)
    assert res.failed_check_id in {ImportCheckId.POSITION_CONTINUITY.value, ImportCheckId.EQUITY_MISMATCH.value}


def test_rejects_signal_session_outside_snapshot_window(tmp_path: Path) -> None:
    """S7b CE5 (I2/I6): Signal pack session_id outside snapshot date_window is rejected with provenance_mismatch."""
    env = _build_env(tmp_path)
    short_snap = export_backtest_snapshot(
        env["signal_dir"], tmp_path / "short_snap", slot=env["slot"], data_bindings=env["bindings"], end_date=_S1
    )
    rec = _write_record(tmp_path / "rec_short", env, snap_sha=short_snap.manifest_sha256)
    res = _imp(rec, env, snapshot_manifest=short_snap)
    assert res.failed_check_id == ImportCheckId.PROVENANCE_MISMATCH.value


def test_rejects_omitted_session_when_fallback_calendar_differs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """S7b R1 Blocker 1 (I2/I6): Omitting slot verifies fallback calendar_hash instead of skipping overrides."""
    overrides = tmp_path / "overrides.json"
    add_sess = {
        "session_date": "2026-01-01",
        "source": "synthetic",
        "segments": [["2026-01-01T01:00:00Z", "2026-01-01T07:00:00Z"]],
    }
    overrides.write_text(
        json.dumps({"schema_version": 1, "calendars": {"SHFE_RB": {"add_sessions": [add_sess]}}}),
        encoding="utf-8",
    )
    original_slot = _slot

    def with_extra_session(profile: MarketDbProfile) -> SimpleNamespace:
        slot = original_slot(profile)
        slot.calendar = SessionCalendar("SHFE_RB", _START, _END, overrides_path=overrides)
        return slot

    monkeypatch.setitem(_build_env.__globals__, "_slot", with_extra_session)
    env = _build_env(tmp_path)
    rec = _write_record(tmp_path / "record", env)
    assert _imp(rec, env).failed_check_id == ImportCheckId.POSITION_CONTINUITY.value
    result = _imp(rec, env, slot=None)
    assert not result.ok
    assert result.failed_check_id in {ImportCheckId.PROVENANCE_MISMATCH.value, ImportCheckId.POSITION_CONTINUITY.value}


@pytest.mark.parametrize("consistent", [True, False], ids=["consistent", "intraday_equity_mismatch"])
def test_reconciliation_uses_verified_equity(tmp_path: Path, consistent: bool) -> None:
    """S7c CE1 (I5): Bar-start signal rebuilds equity from snapshot instead of trusting record intraday equity."""
    env = _build_env(tmp_path)
    intraday_ts = env["opens"][_S0]
    sig_df = pd.read_parquet(env["signal_dir"] / "target_positions.parquet")
    pack = tmp_path / "sig_intraday"
    SignalExportTarget().export(
        tmp_path / "bundle", pack, target_positions=sig_df, market_db=env["db_path"], slot=env["slot"]
    )
    snap = export_backtest_snapshot(pack, tmp_path / "snap_intraday", slot=env["slot"], data_bindings=env["bindings"])
    base = read_execution_record(_write_record(tmp_path / "base", env))
    eq_tbl = pa.table(
        {
            "timestamp_utc": [intraday_ts, env["closes"][_S0], env["closes"][_S1], env["closes"][_S2]],
            "session_date": [_S0, _S0, _S1, _S2],
            "equity": [_CAP - 200.0 if consistent else 2.0 * _CAP, _CAP, _CAP + 400.0, _CAP + 800.0],
            "pnl": [-200.0, 200.0, 400.0, 400.0] if consistent else [0.0, 0.0, 400.0, 400.0],
        },
        schema=TABLE_SCHEMAS["equity"],
    )
    rec = write_execution_record(
        tmp_path / "rec_intraday", fills=base.fills, daily_positions=base.daily_positions, equity=eq_tbl,
        costs=base.costs, bundle_hash=base.metadata.bundle_hash,
        signal_file_sha256=sha256_file(pack / "target_positions.parquet"),
        snapshot_manifest_sha256=snap.manifest_sha256, backend_id=base.metadata.backend_id,
        backend_version=base.metadata.backend_version, backend_config_sha256=_CFG_SHA,
    )
    res = _imp(rec, env, signal_pack=pack, snapshot_manifest=snap)
    if not consistent:
        assert res.failed_check_id == ImportCheckId.EQUITY_MISMATCH.value and "equity delta" in res.error
        return
    assert res.ok, res.error
    row = res.reconciliation_table.loc[res.reconciliation_table["timestamp_utc"] == intraday_ts].iloc[0]
    exp_eq = _CAP + 2.0 * (2990.0 - 3000.0) * 10.0
    assert row["equity"] == pytest.approx(exp_eq, abs=1e-9)
    assert row["actual_weight"] == pytest.approx((2.0 * 10.0 * 2990.0) / exp_eq, abs=1e-12)


def test_reconciliation_marks_missing_bar_unvaluable(tmp_path: Path) -> None:
    """S7c CE4 (I5): Missing bar for unheld signal writes NaN and reduces compared_count without rejecting."""
    env = _build_env(tmp_path)
    with duckdb.connect(str(env["db_path"])) as conn:
        conn.execute(
            "DELETE FROM market_bars WHERE instrument_id = 'RB2510.SHFE' AND timestamp_utc = ?",
            [env["opens"][_S0]],
        )
    sig_df = pd.read_parquet(env["signal_dir"] / "target_positions.parquet")
    extra = pd.DataFrame([{
        "timestamp_utc": env["opens"][_S0].strftime("%Y-%m-%dT%H:%M:%SZ"),
        "session_id": _S0, "instrument_id": "RB2510.SHFE", "target_weight": 0.05,
    }])
    pack = tmp_path / "sig_missing_bar"
    SignalExportTarget().export(
        tmp_path / "bundle", pack, target_positions=pd.concat([sig_df, extra], ignore_index=True),
        market_db=env["db_path"], slot=env["slot"],
    )
    snap = export_backtest_snapshot(pack, tmp_path / "snap_miss", slot=env["slot"], data_bindings=env["bindings"])
    rec = _write_record(
        tmp_path / "rec_miss", env,
        signal_sha=sha256_file(pack / "target_positions.parquet"), snap_sha=snap.manifest_sha256,
    )
    res = _imp(rec, env, signal_pack=pack, snapshot_manifest=snap)
    assert res.ok, res.error
    tbl = res.reconciliation_table
    miss = tbl.loc[(tbl["session_date"] == _S0) & (tbl["instrument_id"] == "RB2510.SHFE")].iloc[0]
    assert pd.isna(miss["price"]) and pd.isna(miss["equity"]) and pd.isna(miss["actual_weight"])
    assert pd.isna(miss["weight_deviation"]) and not bool(miss["exceeds_tolerance"])
    assert (res.reconciliation_summary.bar_count, res.reconciliation_summary.compared_count) == (3, 3)


def test_reconciliation_eod_equity_matches_mtm_recomputation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """S7c CE5 (I5): Signal at session close without costs.other matches _check_equity_mtm recomputed EOD equity."""
    env, atol, rtol = _build_env(tmp_path, roll_gap=200.0), 1e-6, 1e-6
    captured: dict[str, float] = {}
    orig_check = importer_mod._check_equity_mtm

    def _spy(*args: Any, **kwargs: Any) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
        verified = orig_check(*args, **kwargs)
        captured.update(verified[0])
        return verified

    monkeypatch.setattr(importer_mod, "_check_equity_mtm", _spy)
    res = _imp(_write_record(tmp_path / "rec_eod", env), env, equity_atol=atol, equity_rtol=rtol)
    assert res.ok, res.error
    assert res.daily_net_pnl == {_S0: 0.0, _S1: 400.0, _S2: 400.0}
    exp_eod = {_S0: _CAP, _S1: _CAP + 400.0, _S2: _CAP + 800.0}
    exp_open = {_S0: _CAP - 200.0, _S1: _CAP + 100.0, _S2: _CAP + 400.0}
    for sess in (_S0, _S1, _S2):
        row_eq = float(res.reconciliation_table.loc[res.reconciliation_table["session_date"] == sess, "equity"].iloc[0])
        assert captured[sess] == pytest.approx(exp_eod[sess], abs=atol, rel=rtol)
        assert row_eq == pytest.approx(exp_open[sess], abs=atol, rel=rtol)


@pytest.mark.parametrize("cross_session", [True, False], ids=["wrong-session", "later-bar"])
def test_i5_requires_a_bar_at_the_signal_time_in_its_session(cross_session: bool) -> None:
    """S7c R1 Blocker 1 & 2 (I5): Reject cross-session bar mixing and lock out later-bar/EOD fallback."""
    s, next_s = "2025-12-30", "2025-12-31"
    t = pd.Timestamp(f"{next_s if cross_session else s}T01:00Z")
    bar_session = next_s if cross_session else s
    start = t.value if cross_session else (t + pd.Timedelta(hours=1)).value
    bar = _BarRow("X", start, start, bar_session, 110.0, 110.0, 110.0, 110.0)
    signals = pd.DataFrame({"timestamp_utc": [t], "session_id": [s], "instrument_id": ["X"], "target_weight": [0.30]})
    fills = []
    if cross_session:
        fills.append({
            "instrument_id": "X", "session_date": s, "ts_ns": (t - pd.Timedelta(days=1)).value,
            "signed_qty": 2.0, "price": 100.0, "multiplier": 1.0, "fee": 0.0,
        })
    table, summary = _reconcile_i5(
        signals, {}, {}, {("X", bar_session): bar},
        exact_bars={("X", start): bar}, bars_by_inst={"X": [bar]}, matched_fills=fills,
        sess_segs={}, costs_other={}, expected_sessions=[s, next_s], initial_capital=1000.0,
        multipliers={"X": 1.0}, weight_tolerance=0.01, qty_eps=1e-9,
    )
    assert table[["price", "equity", "actual_weight", "weight_deviation"]].iloc[0].isna().all()
    assert not bool(table.iloc[0]["exceeds_tolerance"])
    assert (summary.bar_count, summary.compared_count, summary.exceeding_tolerance_bars) == (1, 0, 0)


@pytest.mark.parametrize(
    ("open_px", "expect_compared"),
    [(3000.0, 1), (float("nan"), 0)],
    ids=["uses_open", "nan_open"],
)
def test_i5_reconciliation_uses_bar_open_without_close_fallback(open_px: float, expect_compared: int) -> None:
    """#3 (I1/I5): Bar-start reconciliation values at bar open and writes NaN when open is missing."""
    t0 = pd.Timestamp("2025-12-29T13:00Z")
    bar = _BarRow("RB", int(t0.value), int(t0.value), _S0, 2980.0, 3700.0, 3600.0, open_px)
    signals = pd.DataFrame(
        {"timestamp_utc": [t0], "session_id": [_S0], "instrument_id": ["RB"], "target_weight": [0.31]}
    )
    fill = {
        "instrument_id": "RB", "session_date": _S0, "ts_ns": int(t0.value),
        "signed_qty": 10.0, "price": 3000.0, "multiplier": 10.0, "fee": 0.0,
    }
    table, summary = _reconcile_i5(
        signals, {_S0: {"RB": 10.0}}, {_S0: 1_060_000.0}, {("RB", _S0): bar},
        exact_bars={("RB", int(t0.value)): bar}, bars_by_inst={"RB": [bar]}, matched_fills=[fill],
        sess_segs={}, costs_other={}, expected_sessions=[_S0], initial_capital=_CAP,
        multipliers={"RB": 10.0}, weight_tolerance=0.01, qty_eps=1e-9,
    )
    assert summary.compared_count == expect_compared
    assert summary.status == ("ok" if expect_compared else "incomplete")
    if expect_compared:
        assert table.iloc[0]["price"] == pytest.approx(3000.0) and summary.max_abs_deviation == pytest.approx(0.01)
    else:
        assert table[["price", "equity", "actual_weight", "weight_deviation"]].iloc[0].isna().all()


def test_i5_does_not_reuse_adjacent_bar_open_for_held_contract() -> None:
    """R1 Blocker 2 (I5): Missing current bar for held contract must not reuse prior bar open."""
    s = "2026-01-05"
    t0, t1, t2 = pd.date_range(f"{s} 01:00", periods=3, freq="h", tz="UTC")
    a, b = "RB2605.SHFE", "RB2610.SHFE"
    a1 = _BarRow(a, t1.value, t2.value, s, 190.0, 210.0, 205.0, 200.0)
    b0 = _BarRow(b, t0.value, t1.value, s, 95.0, 130.0, 120.0, 100.0)
    sig = pd.DataFrame([dict(timestamp_utc=t1, session_id=s, instrument_id=a, target_weight=0.0)])
    fill = dict(
        session_date=s,
        ts_ns=t0.value,
        instrument_id=b,
        signed_qty=1,
        price=100.0,
        multiplier=1.0,
        fee=0.0,
    )
    rows, summary = _reconcile_i5(
        sig,
        {},
        {},
        {},
        exact_bars={(a, t1.value): a1, (b, t0.value): b0},
        bars_by_inst={a: [a1], b: [b0]},
        matched_fills=[fill],
        sess_segs={},
        costs_other={},
        expected_sessions=[s],
        initial_capital=1000.0,
        multipliers={a: 1.0, b: 1.0},
        weight_tolerance=0.01,
        qty_eps=1e-9,
    )
    assert rows.loc[rows["instrument_id"] == b, "price"].isna().all()
    assert rows["equity"].isna().all() and rows["weight_deviation"].isna().all()
    assert summary.compared_count == 0


def _load_runner_build_record_tables() -> Any:
    import ast, math

    src = Path(__file__).resolve().parents[1] / "tools/backtest_backends/nautilus/runner.py"
    tree = ast.parse(src.read_text(encoding="utf-8"), filename=str(src))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_build_record_tables")
    ns: dict[str, Any] = {"Any": Any, "math": math, "pa": pa, "_QTY_EPS": 1e-9}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(src), "exec"), ns)
    return ns["_build_record_tables"]


def _build_roll_fallback_env(
    tmp_path: Path,
    *,
    frequency: str = "1d",
    d0_old_close: float = 4040.0,
    include_d1_old: bool = False,
) -> dict[str, Any]:
    d0, d1, a, b = "2026-01-05", "2026-01-06", "RB2605.SHFE", "RB2610.SHFE"
    prof = _profile(db_id=f"cn_fut_fb_{frequency}", freqs=(frequency,))
    slot = _slot(prof)
    cal = slot.calendar
    s0_segs, s1_segs = cal.session_on(d0, "ETH").segments, cal.session_on(d1, "ETH").segments
    o0, c0, o1, c1 = s0_segs[0][0], s0_segs[-1][1], s1_segs[0][0], s1_segs[-1][1]
    if frequency == "1h":
        bar_rows = [
            (a, pd.Timestamp("2026-01-05T01:00:00Z"), frequency, 4000.0, 4060.0, 3990.0, 4040.0, 1000.0),
            (a, pd.Timestamp("2026-01-05T06:30:00Z"), frequency, 4040.0, 4050.0, 4030.0, d0_old_close, 1000.0),
            (b, pd.Timestamp("2026-01-05T13:00:00Z"), frequency, 4050.0, 4120.0, 4040.0, 4100.0, 1000.0),
            (b, pd.Timestamp("2026-01-06T06:30:00Z"), frequency, 4100.0, 4110.0, 4090.0, 4100.0, 1000.0),
        ]
        sig_t0, sig_t1 = pd.Timestamp("2026-01-05T01:00:00Z"), pd.Timestamp("2026-01-05T13:00:00Z")
    else:
        bar_rows = [
            (a, o0, frequency, 4000.0, 4060.0, 3990.0, d0_old_close, 1000.0),
            (b, o1, frequency, 4050.0, 4120.0, 4040.0, 4100.0, 1000.0),
        ]
        sig_t0, sig_t1 = o0, o1
    if include_d1_old:
        bar_rows.append((a, sig_t1, frequency, 4040.0, 4050.0, 4030.0, 4045.0, 1000.0))
    db_path = tmp_path / "market.duckdb"
    init_market_db(db_path, prof)
    with duckdb.connect(str(db_path)) as conn:
        conn.register(
            "bars_src",
            pd.DataFrame(
                bar_rows,
                columns=["instrument_id", "timestamp_utc", "frequency", "open", "high", "low", "close", "volume"],
            ),
        )
        conn.execute("CREATE TABLE market_bars AS SELECT * FROM bars_src")
        register_entry(
            conn,
            CatalogEntry(
                frequency,
                "market_bars",
                calendar_hash=cal.calendar_hash,
                bucket_strategy="segment_anchored" if frequency == "1h" else None,
            ),
        )
    bdir, bundle = _write_bundle(tmp_path / "bundle", slot, frequency=frequency)
    sdir = tmp_path / "signal_pack"
    sig_rows = [
        {"timestamp_utc": sig_t0.strftime("%Y-%m-%dT%H:%M:%SZ"), "session_id": d0, "instrument_id": a, "target_weight": 0.40},
        {"timestamp_utc": sig_t1.strftime("%Y-%m-%dT%H:%M:%SZ"), "session_id": d1, "instrument_id": b, "target_weight": 0.40},
    ]
    SignalExportTarget().export(bdir, sdir, target_positions=sig_rows, market_db=db_path, slot=slot)
    bindings = {"market_dbs": {prof.db_id: str(db_path)}}
    snap = export_backtest_snapshot(sdir, tmp_path / "exec_snap", slot=slot, data_bindings=bindings)
    return {
        "slot": slot, "bindings": bindings, "snap": snap, "signal_dir": sdir,
        "bundle_hash": bundle.bundle_hash, "signal_sha": sha256_file(sdir / "target_positions.parquet"),
        "d0": d0, "d1": d1, "o0": o0, "c0": c0, "o1": o1, "c1": c1, "sig_t0": sig_t0, "sig_t1": sig_t1,
    }


def _write_tables_record(rec_dir: Path, env: dict[str, Any], tables: dict[str, pa.Table]) -> Path:
    return write_execution_record(
        rec_dir,
        fills=tables["fills"],
        daily_positions=tables["daily_positions"],
        equity=tables["equity"],
        costs=tables["costs"],
        bundle_hash=env["bundle_hash"],
        signal_file_sha256=env["signal_sha"],
        snapshot_manifest_sha256=env["snap"].manifest_sha256,
        backend_id=BackendId.NAUTILUS,
        backend_version="1.231.0",
        backend_config_sha256=_CFG_SHA,
    )


@pytest.mark.parametrize("case", ["f1_1d", "f2_1h_fees"])
def test_roll_close_fallback_flat_missing_eod_close_passes(tmp_path: Path, case: str) -> None:
    """F1/F2 (I3/I6): Flat last_close roll exit without EOD close reconciles exactly with and without fees."""
    build_tables = _load_runner_build_record_tables()
    is_1h = case == "f2_1h_fees"
    env = _build_roll_fallback_env(tmp_path, frequency="1h" if is_1h else "1d")
    d0, d1, a, b = env["d0"], env["d1"], "RB2605.SHFE", "RB2610.SHFE"
    t0, t1, c0, c1 = int(env["sig_t0"].value), int(env["sig_t1"].value), int(env["c0"].value), int(env["c1"].value)
    slip_rate = 0.0005 if is_1h else 0.0
    p0_rec = 4000.0 * (1.0 + slip_rate)
    p2_rec = 4050.0 * (1.0 + slip_rate)
    fee_fb_a = 30.0 if is_1h else 0.0
    fills = [
        {"fill_id": "f0", "timestamp_utc": t0, "instrument_id": a, "side": "BUY", "qty": 10.0, "price": p0_rec, "multiplier": 10.0, "fee": 0.0, "leg_id": None, "spread_group_id": None},
        {"fill_id": "f1_fb", "timestamp_utc": t1, "instrument_id": a, "side": "SELL", "qty": 10.0, "price": 4040.0, "multiplier": 10.0, "fee": fee_fb_a, "leg_id": None, "spread_group_id": None},
        {"fill_id": "f2", "timestamp_utc": t1, "instrument_id": b, "side": "BUY", "qty": 9.0, "price": p2_rec, "multiplier": 10.0, "fee": 0.0, "leg_id": None, "spread_group_id": None},
    ]
    tables = build_tables(
        fills, [(d0, c0), (d1, c1)], _CAP, {a: 10.0, b: 10.0},
        {(a, d0): 4040.0, (b, d1): 4100.0}, {(a, t0): d0, (b, t1): d1},
        TABLE_SCHEMAS, slippage_rate=slip_rate, fill_sessions={"f0": d0, "f1_fb": d1, "f2": d1},
        fallback_fill_ids={"f1_fb"},
    )
    exp_pnl0 = 10.0 * (4040.0 - p0_rec) * 10.0
    exp_pnl1 = 9.0 * (4100.0 - p2_rec) * 10.0 - fee_fb_a
    assert [(r["session_date"], r["instrument_id"], r["qty"]) for r in tables["daily_positions"].to_pylist()] == [
        (d0, a, 10.0), (d1, b, 9.0),
    ]
    assert tables["equity"]["equity"].to_pylist() == pytest.approx([_CAP + exp_pnl0, _CAP + exp_pnl0 + exp_pnl1])
    assert tables["equity"]["pnl"].to_pylist() == pytest.approx([exp_pnl0, exp_pnl1])
    if is_1h:
        c_d1 = [r for r in tables["costs"].to_pylist() if r["session_date"] == d1][0]
        assert c_d1["commission"] == pytest.approx(fee_fb_a)
        # Roll close fallback f1_fb carries explicit zero-slippage policy; only regular fill f2 accrues slippage memo.
        assert c_d1["slippage"] == pytest.approx(9 * 4050.0 * 10.0 * slip_rate)
    rec = _write_tables_record(tmp_path / f"rec_{case}", env, tables)
    res = _imp(rec, env, allow_roll_close_fallback=True, slippage_rate=slip_rate, weight_tolerance=1.0)
    assert res.ok, res.error
    assert res.daily_net_pnl == pytest.approx({d0: exp_pnl0, d1: exp_pnl1})


def test_roll_close_fallback_pivot_handles_distinct_prev_close() -> None:
    """(I3): Fallback pivot cancels MTM identically even when fill_price != prev_close."""
    build_tables = _load_runner_build_record_tables()
    d0, d1, a = "2026-01-05", "2026-01-06", "RB2605.SHFE"
    fills = [
        {"fill_id": "f0", "timestamp_utc": 1, "instrument_id": a, "side": "BUY", "qty": 10.0, "price": 4000.0, "multiplier": 10.0, "fee": 0.0, "leg_id": None, "spread_group_id": None},
        {"fill_id": "f1", "timestamp_utc": 2, "instrument_id": a, "side": "SELL", "qty": 10.0, "price": 4030.0, "multiplier": 10.0, "fee": 0.0, "leg_id": None, "spread_group_id": None},
    ]
    tables = build_tables(
        fills, [(d0, 10), (d1, 20)], _CAP, {a: 10.0}, {(a, d0): 4040.0}, {(a, 1): d0},
        TABLE_SCHEMAS, fill_sessions={"f0": d0, "f1": d1}, fallback_fill_ids={"f1"},
    )
    assert tables["equity"]["pnl"].to_pylist() == pytest.approx([4_000.0, -1_000.0])
    assert tables["daily_positions"].num_rows == 1


@pytest.mark.parametrize("case", ["f3_unclosed", "f3_partial_fallback", "f4_non_fallback_nan_close"])
def test_missing_mark_negative_cases_still_rejected(tmp_path: Path, case: str) -> None:
    """F3/F4 (I6): Non-flat EOD position or non-fallback NaN close must still fail both runner and importer."""
    build_tables = _load_runner_build_record_tables()
    env = _build_roll_fallback_env(tmp_path, d0_old_close=float("nan") if case == "f4_non_fallback_nan_close" else 4040.0)
    d0, d1, a = env["d0"], env["d1"], "RB2605.SHFE"
    t0, t1, c0, c1 = int(env["sig_t0"].value), int(env["sig_t1"].value), int(env["c0"].value), int(env["c1"].value)
    if case == "f4_non_fallback_nan_close":
        fills = [
            {"fill_id": "f0", "timestamp_utc": t0, "instrument_id": a, "side": "BUY", "qty": 10.0, "price": 4000.0, "multiplier": 10.0, "fee": 0.0, "leg_id": None, "spread_group_id": None},
            {"fill_id": "f1", "timestamp_utc": t0, "instrument_id": a, "side": "SELL", "qty": 10.0, "price": 4000.0, "multiplier": 10.0, "fee": 0.0, "leg_id": None, "spread_group_id": None},
        ]
        fb_ids, eod_map, fsess = set(), {(a, d0): float("nan")}, {"f0": d0, "f1": d0}
        pos_rows = []
        eq_vals, pnl_vals = [_CAP, _CAP], [0.0, 0.0]
    else:
        sell_qty = 5.0 if case == "f3_partial_fallback" else 0.0
        fills = [{"fill_id": "f0", "timestamp_utc": t0, "instrument_id": a, "side": "BUY", "qty": 10.0, "price": 4000.0, "multiplier": 10.0, "fee": 0.0, "leg_id": None, "spread_group_id": None}]
        fsess, fb_ids = {"f0": d0}, set()
        if sell_qty:
            fills.append({"fill_id": "f1_fb", "timestamp_utc": t1, "instrument_id": a, "side": "SELL", "qty": sell_qty, "price": 4040.0, "multiplier": 10.0, "fee": 0.0, "leg_id": None, "spread_group_id": None})
            fsess["f1_fb"] = d1
            fb_ids.add("f1_fb")
        eod_map = {(a, d0): 4040.0}
        pos_rows = [
            {"session_date": d0, "instrument_id": a, "qty": 10.0},
            {"session_date": d1, "instrument_id": a, "qty": 10.0 - sell_qty},
        ]
        eq_vals, pnl_vals = [_CAP + 4_000.0, _CAP + 4_000.0], [4_000.0, 0.0]
    with pytest.raises(RuntimeError, match="missing_mark"):
        build_tables(
            fills, [(d0, c0), (d1, c1)], _CAP, {a: 10.0}, eod_map, {(a, t0): d0},
            TABLE_SCHEMAS, fill_sessions=fsess, fallback_fill_ids=fb_ids,
        )
    fs = TABLE_SCHEMAS["fills"]
    rec_tables = {
        "fills": pa.Table.from_pylist(fills, schema=fs),
        "daily_positions": pa.Table.from_pylist(pos_rows, schema=TABLE_SCHEMAS["daily_positions"]) if pos_rows else pa.table({f.name: pa.array([], type=f.type) for f in TABLE_SCHEMAS["daily_positions"]}, schema=TABLE_SCHEMAS["daily_positions"]),
        "equity": pa.table({"timestamp_utc": [c0, c1], "session_date": [d0, d1], "equity": eq_vals, "pnl": pnl_vals}, schema=TABLE_SCHEMAS["equity"]),
        "costs": pa.table({"session_date": [d0, d1], "commission": [0.0, 0.0], "slippage": [0.0, 0.0], "other": [0.0, 0.0]}, schema=TABLE_SCHEMAS["costs"]),
    }
    rec = _write_tables_record(tmp_path / f"rec_{case}", env, rec_tables)
    res = _imp(rec, env, allow_roll_close_fallback=True, weight_tolerance=1.0)
    expected_check = (
        ImportCheckId.FILL_OUTSIDE_BAR_RANGE.value
        if case == "f3_partial_fallback"
        else ImportCheckId.EQUITY_MISMATCH.value
    )
    assert not res.ok and res.failed_check_id == expected_check


@pytest.mark.parametrize(("case", "allow_fb", "expected_check"), [
    ("f5_tamper_equity_plus_100", True, ImportCheckId.EQUITY_MISMATCH),
    ("f6_fallback_disabled", False, ImportCheckId.FILL_OUTSIDE_BAR_RANGE),
])
def test_roll_close_fallback_tamper_and_flag_off_rejected(
    tmp_path: Path, case: str, allow_fb: bool, expected_check: ImportCheckId
) -> None:
    """F5/F6 (I1/I3/I6): Tampered equity or disabled fallback flag rejects F1 record."""
    build_tables = _load_runner_build_record_tables()
    env = _build_roll_fallback_env(tmp_path, frequency="1d")
    d0, d1, a, b = env["d0"], env["d1"], "RB2605.SHFE", "RB2610.SHFE"
    t0, t1, c0, c1 = int(env["sig_t0"].value), int(env["sig_t1"].value), int(env["c0"].value), int(env["c1"].value)
    fills = [
        {"fill_id": "f0", "timestamp_utc": t0, "instrument_id": a, "side": "BUY", "qty": 10.0, "price": 4000.0, "multiplier": 10.0, "fee": 0.0, "leg_id": None, "spread_group_id": None},
        {"fill_id": "f1_fb", "timestamp_utc": t1, "instrument_id": a, "side": "SELL", "qty": 10.0, "price": 4040.0, "multiplier": 10.0, "fee": 0.0, "leg_id": None, "spread_group_id": None},
        {"fill_id": "f2", "timestamp_utc": t1, "instrument_id": b, "side": "BUY", "qty": 9.0, "price": 4050.0, "multiplier": 10.0, "fee": 0.0, "leg_id": None, "spread_group_id": None},
    ]
    tables = build_tables(
        fills, [(d0, c0), (d1, c1)], _CAP, {a: 10.0, b: 10.0},
        {(a, d0): 4040.0, (b, d1): 4100.0}, {(a, t0): d0, (b, t1): d1},
        TABLE_SCHEMAS, fill_sessions={"f0": d0, "f1_fb": d1, "f2": d1}, fallback_fill_ids={"f1_fb"},
    )
    if case == "f5_tamper_equity_plus_100":
        eq_rows = tables["equity"].to_pylist()
        eq_rows[1]["equity"] += 100.0
        eq_rows[1]["pnl"] += 100.0
        tables["equity"] = pa.Table.from_pylist(eq_rows, schema=TABLE_SCHEMAS["equity"])
    rec = _write_tables_record(tmp_path / f"rec_{case}", env, tables)
    res = _imp(rec, env, allow_roll_close_fallback=allow_fb, weight_tolerance=1.0)
    assert not res.ok and res.failed_check_id == expected_check.value


@pytest.mark.parametrize(
    "later_close",
    [None, 410.0, 1_000_240.0],
    ids=["truncated", "appended", "future_shock"],
)
def test_flat_roll_fallback_preserves_equity_prefix(later_close: float | None) -> None:
    """R1 (I1/I3/I6): Truncating, appending, or shocking future bars preserves roll fallback prefix."""
    d0, d1, d2 = "2026-01-05", "2026-01-06", "2026-01-07"
    a = "RB2605.SHFE"
    shared = dict(instrument_id=a, qty=4.0, multiplier=10.0, leg_id=None, spread_group_id=None)
    fills = [
        dict(shared, fill_id="open", timestamp_utc=1, side="SELL", price=120.0, fee=0.0),
        dict(shared, fill_id="close", timestamp_utc=11, side="BUY", price=118.0, fee=3.0),
    ]
    prior = _BarRow(a, 1, 10, d0, 117.0, 123.0, 118.0, 120.0)
    segs = {d0: [(1, 10)], d1: [(11, 20)], d2: [(21, 30)]}
    sessions, bars = [(d0, 10), (d1, 20)], [prior]
    if later_close is not None:
        sessions.append((d2, 30))
        bars.append(_BarRow(a, 21, 30, d2, later_close, later_close, later_close, later_close))
    marks = {(a, b.session_date): b for b in bars}
    build = _load_runner_build_record_tables()
    tables = build(
        fills, sessions, _CAP, {a: 10.0}, {k: b.close for k, b in marks.items()},
        {(a, 1): d0}, TABLE_SCHEMAS, fill_sessions={"close": d1}, fallback_fill_ids={"close"},
    )
    rec = SimpleNamespace(**tables)
    matched, _ = importer_mod._check_fills_in_bars(
        rec, {(a, b.start_ns): b for b in bars}, {a: bars}, segs, price_eps=1e-9, allow_roll_close_fallback=True,
        signal_targets_by_ts={11: {"RB2610.SHFE": 0.4}},
    )
    kw = dict(expected_sessions=[s for s, _ in sessions], qty_eps=1e-9)
    pos = importer_mod._check_position_continuity(rec, matched, expiries={}, **kw)
    eq, _, pnl = importer_mod._check_equity_mtm(
        rec, matched, pos, marks, segs, multipliers={a: 10.0}, initial_capital=_CAP,
        equity_atol=1e-6, equity_rtol=1e-6, **kw,
    )
    assert matched[1]["roll_close_fallback"] and pos == {d0: {a: -4.0}}
    assert (pnl[d0], pnl[d1], eq[d1]) == (80.0, -3.0, _CAP + 77.0)


@pytest.mark.parametrize(
    ("case_id", "basis", "leverage", "margin_rates", "cap", "px", "tw", "qty", "tol", "exp_nw", "exp_aw", "exp_exc"),
    [
        ("f1_margin_29", "margin", 1.0, {"RB2605.SHFE": 0.1}, 1_000_000.0, 3400.0, 0.10, 29.0, 0.01, 0.986, 0.0986, False),
        ("f1_margin_900_exact", "margin", 1.0, {"RB2605.SHFE": 0.1}, 100_000.0, 100.0, 0.90, 900.0, 0.01, 9.0, 0.90, False),
        ("f2_notional_lev2", "notional", 2.0, None, 1_000_000.0, 3400.0, 0.10, 5.0, 0.02, 0.17, 0.085, False),
        ("f2_margin_clip_exceeds", "margin", 1.0, {"RB2605.SHFE": 0.1}, 1_000_000.0, 3400.0, 0.10, 20.0, 0.01, 0.68, 0.068, True),
    ],
)
def test_reconcile_i5_weight_basis_and_leverage(
    case_id: str, basis: str, leverage: float, margin_rates: dict[str, float] | None,
    cap: float, px: float, tw: float, qty: float, tol: float,
    exp_nw: float, exp_aw: float, exp_exc: bool,
) -> None:
    """F1/F2 (I5): reconcile notional_weight and basis/leverage-adjusted actual_weight."""
    inst, ts = "RB2605.SHFE", pd.Timestamp("2026-01-05T01:00:00Z")
    bar = _BarRow(inst, int(ts.value), int(ts.value) + 10, _S0, px, px, px, px)
    sigs = pd.DataFrame({"timestamp_utc": [ts], "session_id": [_S0], "instrument_id": [inst], "target_weight": [tw]})
    fill = {"fill_id": "f0", "instrument_id": inst, "session_date": _S0, "ts_ns": int(ts.value),
            "qty": abs(qty), "signed_qty": qty, "price": px, "multiplier": 10.0, "fee": 0.0}
    df, summary = _reconcile_i5(
        sigs, {_S0: {inst: qty}}, {_S0: cap}, {(inst, _S0): bar},
        exact_bars={(inst, bar.start_ns): bar}, bars_by_inst={inst: [bar]},
        matched_fills=[fill], sess_segs={}, costs_other={}, expected_sessions=[_S0],
        initial_capital=cap, multipliers={inst: 10.0}, weight_tolerance=tol, qty_eps=1e-9,
        target_weight_basis=basis, leverage=leverage, margin_rates=margin_rates,
    )
    row = df.iloc[0]
    assert row["notional_weight"] == pytest.approx(exp_nw, abs=1e-12), case_id
    assert row["actual_weight"] == pytest.approx(exp_aw, abs=1e-12), case_id
    assert row["weight_deviation"] == pytest.approx(exp_aw - tw, abs=1e-12), case_id
    assert bool(row["exceeds_tolerance"]) is exp_exc and summary.exceeding_tolerance_bars == int(exp_exc)


def test_reconcile_i5_margin_basis_missing_rate_fails_closed() -> None:
    """CB-1 (I5): margin basis refuses held contract without explicit margin_rate."""
    inst, ts = "RB2605.SHFE", pd.Timestamp("2026-01-05T01:00:00Z")
    bar = _BarRow(inst, int(ts.value), int(ts.value) + 10, _S0, 100.0, 100.0, 100.0, 100.0)
    sigs = pd.DataFrame({"timestamp_utc": [ts], "session_id": [_S0], "instrument_id": [inst], "target_weight": [0.1]})
    fill = {"fill_id": "f0", "instrument_id": inst, "session_date": _S0, "ts_ns": int(ts.value),
            "qty": 10.0, "signed_qty": 10.0, "price": 100.0, "multiplier": 10.0, "fee": 0.0}
    with pytest.raises(ValueError, match="margin_rate"):
        _reconcile_i5(
            sigs, {_S0: {inst: 10.0}}, {_S0: 100_000.0}, {(inst, _S0): bar},
            exact_bars={(inst, bar.start_ns): bar}, bars_by_inst={inst: [bar]},
            matched_fills=[fill], sess_segs={}, costs_other={}, expected_sessions=[_S0],
            initial_capital=100_000.0, multipliers={inst: 10.0}, weight_tolerance=0.01, qty_eps=1e-9,
            target_weight_basis="margin", leverage=1.0, margin_rates=None,
        )


@pytest.mark.parametrize(
    ("case_id", "allow_close_liq", "fill_id", "liq_qty", "liq_px", "extra_open_fill", "expect_ok"),
    [
        ("f3_jump_gap_ok", True, "liq-close-1", 900.0, 96.0, False, True),
        ("f3_plain_fill_rejected", True, "open-1", 900.0, 96.0, False, False),
        ("f3_flag_off_rejected", False, "liq-close-1", 900.0, 96.0, False, False),
        ("f3_partial_rejected", True, "liq-close-1", 400.0, 96.0, False, False),
        ("f3_wrong_price_rejected", True, "liq-close-1", 900.0, 95.0, False, False),
        ("f3_same_ts_sort_order", True, "liq-close-1", 900.0, 96.0, True, True),
    ],
)
def test_check_fills_close_liquidation_jump_gap_and_sort_order(
    case_id: str, allow_close_liq: bool, fill_id: str, liq_qty: float, liq_px: float,
    extra_open_fill: bool, expect_ok: bool,
) -> None:
    """F3 (I6): liq-close- matches prev bar close across jump gap and sorts ahead of same-ts opens."""
    a, d0 = "RB2605.SHFE", "2026-01-05"
    b0 = _BarRow(a, 100, 200, d0, 96.0, 100.0, 96.0, 100.0)
    b1 = _BarRow(a, 200, 300, d0, 97.0, 97.0, 97.0, 97.0)
    bars = [b0, b1]
    fills = [
        {"fill_id": "open-0", "timestamp_utc": 100, "instrument_id": a, "side": "BUY", "qty": 900.0, "price": 100.0, "multiplier": 10.0, "fee": 0.0, "leg_id": None, "spread_group_id": None, "fill_kind": "regular"},
        {"fill_id": fill_id, "timestamp_utc": 200, "instrument_id": a, "side": "SELL", "qty": liq_qty, "price": liq_px, "multiplier": 10.0, "fee": 0.0, "leg_id": None, "spread_group_id": None, "fill_kind": "liquidation_close" if fill_id.startswith("liq-close-") else "regular"},
    ]
    if extra_open_fill:
        # Lexicographically earlier than "liq-close-1" to verify close-liq runs first.
        fills.append({"fill_id": "a-open", "timestamp_utc": 200, "instrument_id": a, "side": "BUY", "qty": 100.0, "price": 97.0, "multiplier": 10.0, "fee": 0.0, "leg_id": None, "spread_group_id": None})
    rec = SimpleNamespace(fills=pa.Table.from_pylist(fills, schema=TABLE_SCHEMAS["fills"]))
    segs = {d0: [(100, 300)]}
    if expect_ok:
        matched, _ = importer_mod._check_fills_in_bars(
            rec, {(a, b.start_ns): b for b in bars}, {a: bars}, segs,
            price_eps=1e-9, allow_close_liquidation=allow_close_liq,
        )
        assert matched[1]["fill_id"] == fill_id and matched[1]["session_date"] == d0, case_id
        if extra_open_fill:
            assert [m["fill_id"] for m in matched] == ["open-0", "liq-close-1", "a-open"]
            assert sum(m["signed_qty"] for m in matched) == 100.0
    else:
        with pytest.raises(importer_mod._CheckFailed) as exc_info:
            importer_mod._check_fills_in_bars(
                rec, {(a, b.start_ns): b for b in bars}, {a: bars}, segs,
                price_eps=1e-9, allow_close_liquidation=allow_close_liq,
            )
        assert exc_info.value.check_id == ImportCheckId.FILL_OUTSIDE_BAR_RANGE, case_id


@pytest.mark.parametrize(
    ("case_id", "allow_fb", "fb_ts", "fb_qtys", "sig_targets", "product_roots", "expect_ok"),
    [
        ("f4a_implicit_omit", True, 200, [10.0], {200: {"RB2610.SHFE": 0.4}}, None, True),
        ("f4a_explicit_dual_leg", True, 200, [10.0], {200: {"RB2605.SHFE": 0.0, "RB2610.SHFE": 0.4}}, {"RB2605.SHFE": "RB", "RB2610.SHFE": "RB"}, True),
        ("f4a_split_batch_flat", True, 200, [4.0, 6.0], {200: {"RB2610.SHFE": 0.4}}, None, True),
        ("f4b_flag_off", False, 200, [10.0], {200: {"RB2610.SHFE": 0.4}}, None, False),
        ("f4c_wrong_ts_1317", True, 250, [10.0], {200: {"RB2610.SHFE": 0.4}}, None, False),
        ("f4d_single_leg_zero", True, 200, [10.0], {200: {"RB2605.SHFE": 0.0}}, {"RB2605.SHFE": "RB"}, False),
        ("f4e_partial_batch", True, 200, [5.0], {200: {"RB2610.SHFE": 0.4}}, None, False),
        ("f4f_explicit_dual_leg_no_roots", True, 200, [10.0], {200: {"RB2605.SHFE": 0.0, "RB2610.SHFE": 0.4}}, None, False),
    ],
)
def test_check_fills_last_close_fallback_signal_binding(
    case_id: str, allow_fb: bool, fb_ts: int, fb_qtys: list[float],
    sig_targets: dict[int, dict[str, float]], product_roots: dict[str, str] | None, expect_ok: bool,
) -> None:
    """F4 (I3/I6): last_close fallback must bind to signal ts, roll eligibility, and full flat batch."""
    a, d0, d1 = "RB2605.SHFE", "2026-01-05", "2026-01-06"
    b0 = _BarRow(a, 100, 199, d0, 3990.0, 4050.0, 4040.0, 4000.0)
    fills = [{"fill_id": "open-a", "timestamp_utc": 100, "instrument_id": a, "side": "BUY", "qty": 10.0, "price": 4000.0, "multiplier": 10.0, "fee": 0.0, "leg_id": None, "spread_group_id": None}]
    for i, q in enumerate(fb_qtys):
        fills.append({"fill_id": f"fb-{i}", "timestamp_utc": fb_ts, "instrument_id": a, "side": "SELL", "qty": q, "price": 4040.0, "multiplier": 10.0, "fee": 0.0, "leg_id": None, "spread_group_id": None})
    rec = SimpleNamespace(fills=pa.Table.from_pylist(fills, schema=TABLE_SCHEMAS["fills"]))
    segs = {d0: [(100, 199)], d1: [(200, 300)]}
    if expect_ok:
        matched, _ = importer_mod._check_fills_in_bars(
            rec, {(a, b0.start_ns): b0}, {a: [b0]}, segs,
            price_eps=1e-9, allow_roll_close_fallback=allow_fb, signal_targets_by_ts=sig_targets,
            product_roots=product_roots,
        )
        assert all(m["roll_close_fallback"] for m in matched[1:]), case_id
    else:
        with pytest.raises(importer_mod._CheckFailed) as exc_info:
            importer_mod._check_fills_in_bars(
                rec, {(a, b0.start_ns): b0}, {a: [b0]}, segs,
                price_eps=1e-9, allow_roll_close_fallback=allow_fb, signal_targets_by_ts=sig_targets,
                product_roots=product_roots,
            )
        assert exc_info.value.check_id == ImportCheckId.FILL_OUTSIDE_BAR_RANGE, case_id


def test_margin_rate_required_when_held_bar_has_no_open() -> None:
    """Gate1-R1 B2 (CB-1/I5): missing margin_rate fails even when held bar lacks open price."""
    a, b, s = "RB2605.SHFE", "RB2610.SHFE", _S0
    ts = [pd.Timestamp(n, tz="UTC") for n in (100, 200, 300)]
    sig = pd.DataFrame(dict(timestamp_utc=[ts[0], ts[2]], session_id=[s, s],
                            instrument_id=[a, a], target_weight=[0.1, 0.1]))
    bars = [_BarRow(c, n, n + 100, s, 100., 100., 100., 100.)
            for c, n in [(a, 100), (b, 200), (a, 300)]]
    fills = [dict(instrument_id=c, ts_ns=n, session_date=s, signed_qty=q,
                  price=100., multiplier=10., fee=0.)
             for c, n, q in [(a, 100, 10.), (b, 200, 1.)]]
    with pytest.raises(ValueError, match="RB2610.SHFE"):
        _reconcile_i5(sig, {}, {}, {}, exact_bars={(x.instrument_id, x.start_ns): x for x in bars},
                      bars_by_inst={a: [bars[0], bars[2]], b: [bars[1]]}, matched_fills=fills,
                      sess_segs={}, costs_other={}, expected_sessions=[s], initial_capital=100_000.,
                      multipliers={a: 10., b: 10.}, weight_tolerance=0.01, qty_eps=1e-9,
                      target_weight_basis="margin", margin_rates={a: 1.})


@pytest.mark.parametrize("fid,qty,px,next_low", [
    ("liq-close-1", 10., 97., 97.),
    ("liq-close-1", 4., 96., 96.),
    ("normal", 10., 96., None),
])
def test_close_rules_do_not_use_another_bar(fid: str, qty: float, px: float, next_low: float | None) -> None:
    """Gate1-R1 B3 (CB-3/I6): close-liq failure rejects instead of falling back to another bar."""
    a, s = "RB2605.SHFE", _S0
    bars = [_BarRow(a, 100, 200, s, 96., 100., 96., 100.)]
    if next_low is not None:
        bars.append(_BarRow(a, 200, 300, s, next_low, 97., 97., 97.))
    fills = [dict(fill_id=i, timestamp_utc=t, instrument_id=a, side=side, qty=q,
                  price=p, multiplier=10., fee=0., leg_id=None, spread_group_id=None,
                  fill_kind="liquidation_close" if i.startswith("liq-close-") else "regular")
             for i, t, side, q, p in [("open", 100, "BUY", 10., 100.), (fid, 200, "SELL", qty, px)]]
    rec = SimpleNamespace(fills=pa.Table.from_pylist(fills, schema=TABLE_SCHEMAS["fills"]))
    with pytest.raises(importer_mod._CheckFailed) as err:
        importer_mod._check_fills_in_bars(rec, {(a, x.start_ns): x for x in bars}, {a: bars},
                                          {s: [(100, 300)]}, price_eps=1e-9, allow_close_liquidation=True)
    assert err.value.check_id == ImportCheckId.FILL_OUTSIDE_BAR_RANGE


@pytest.mark.parametrize("prior_end,qty,targets,ok", [
    (200, 4., {"RB2610.SHFE": 0.4}, False),
    (199, 10., {"RB2605.SHFE": 0.0, "CU2605.SHFE": 0.4}, False),
    (200, 10., {"RB2610.SHFE": 0.4}, True),
])
def test_fallback_uses_exact_open_and_roll_eligibility(
    prior_end: int, qty: float, targets: dict[str, float], ok: bool
) -> None:
    """Gate1-R1 B4 (CB-4/I3/I6): fallback checks exact open and same-product-root roll leg."""
    a, s = "RB2605.SHFE", _S0
    prior = _BarRow(a, 100, prior_end, s, 96., 100., 96., 100.)
    rows = [dict(fill_id=fid, timestamp_utc=t, instrument_id=a, side=side, qty=q,
                 price=px, multiplier=10., fee=0., leg_id=None, spread_group_id=None)
            for fid, t, side, q, px in [("open", 100, "BUY", 10., 100.), ("roll", 200, "SELL", qty, 96.)]]
    rec = SimpleNamespace(fills=pa.Table.from_pylist(rows, schema=TABLE_SCHEMAS["fills"]))

    def match():
        return importer_mod._check_fills_in_bars(
            rec, {(a, 100): prior}, {a: [prior]}, {s: [(100, 300)]},
            price_eps=1e-9, allow_roll_close_fallback=True, signal_targets_by_ts={200: targets},
        )

    if ok:
        assert match()[0][1]["roll_close_fallback"]
    else:
        with pytest.raises(importer_mod._CheckFailed) as err:
            match()
        assert err.value.check_id == ImportCheckId.FILL_OUTSIDE_BAR_RANGE


@pytest.mark.parametrize("sell_qty", [2.0, 4.0])
def test_close_marker_requires_an_ending_bar(tmp_path: Path, sell_qty: float) -> None:
    """Gate1-R2 B1 (CB-3/I6): liq-close- without an ending bar rejects full and partial sells."""
    env = _build_env(tmp_path)
    ordinary = read_execution_record(_write_record(tmp_path / "ordinary", env))
    rows = ordinary.fills.to_pylist()
    rows[1]["fill_id"], rows[1]["qty"], rows[1]["fill_kind"] = "liq-close-1", sell_qty, "liquidation_close"
    record = _write_tables_record(tmp_path / "tagged", env, dict(
        fills=pa.Table.from_pylist(rows, schema=TABLE_SCHEMAS["fills"]),
        equity=ordinary.equity, daily_positions=ordinary.daily_positions, costs=ordinary.costs,
    ))
    assert _imp(record, env, allow_close_liquidation=True).failed_check_id == ImportCheckId.FILL_OUTSIDE_BAR_RANGE.value


@pytest.mark.parametrize("allow_fb,qty", [(True, 4.0), (False, 10.0)])
def test_partial_roll_rejected_when_bar_row_has_no_open(allow_fb: bool, qty: float) -> None:
    """Gate1-R2 B2 (CB-4/I3/I6): NaN-open bar rejects partial or flag-off fallback."""
    old, new, s = "RB2605.SHFE", "RB2610.SHFE", _S0
    bars = [_BarRow(old, 100, 200, s, 96., 100., 96., 100.), _BarRow(old, 200, 300, s, 96., 97., 97., float("nan"))]
    rows = [dict(fill_id=fid, timestamp_utc=ts, instrument_id=old, side=side, qty=q, price=px, multiplier=10., fee=0., leg_id=None, spread_group_id=None)
            for fid, ts, side, q, px in [("open", 100, "BUY", 10., 100.), ("roll", 200, "SELL", qty, 96.)]]
    rec = SimpleNamespace(fills=pa.Table.from_pylist(rows, schema=TABLE_SCHEMAS["fills"]))
    with pytest.raises(importer_mod._CheckFailed) as err:
        importer_mod._check_fills_in_bars(rec, {(old, b.start_ns): b for b in bars}, {old: bars},
                                          {s: [(100, 300)]}, price_eps=1e-9, allow_roll_close_fallback=allow_fb,
                                          signal_targets_by_ts={200: {new: .4}})
    assert err.value.check_id == ImportCheckId.FILL_OUTSIDE_BAR_RANGE


@pytest.mark.parametrize("new_cid,roots,expect_ok", [
    ("RB2610.SHFE", {"RB2605.SHFE": "RB", "RB2610.SHFE": "CU"}, False),
    ("AL2610.SHFE", {"RB2605.SHFE": "RB", "AL2610.SHFE": "RB"}, True),
])
def test_fallback_uses_product_roots_override(new_cid: str, roots: dict[str, str], expect_ok: bool) -> None:
    """Gate1-R2 B3 (CB-4/I3/I6): explicit roll exit checks rules-resolved product_roots."""
    old, s = "RB2605.SHFE", _S0
    prior = _BarRow(old, 100, 199, s, 96., 100., 96., 100.)
    rows = [dict(fill_id=fid, timestamp_utc=ts, instrument_id=old, side=side, qty=10., price=px, multiplier=10., fee=0., leg_id=None, spread_group_id=None)
            for fid, ts, side, px in [("open", 100, "BUY", 100.), ("roll", 200, "SELL", 96.)]]
    rec = SimpleNamespace(fills=pa.Table.from_pylist(rows, schema=TABLE_SCHEMAS["fills"]))
    run = lambda: importer_mod._check_fills_in_bars(
        rec, {(old, 100): prior}, {old: [prior]}, {s: [(100, 300)]}, price_eps=1e-9,
        allow_roll_close_fallback=True, signal_targets_by_ts={200: {old: 0.0, new_cid: 0.4}}, product_roots=roots,
    )
    if expect_ok:
        assert run()[0][1]["roll_close_fallback"]
    else:
        with pytest.raises(importer_mod._CheckFailed) as err:
            run()
        assert err.value.check_id == ImportCheckId.FILL_OUTSIDE_BAR_RANGE


def test_close_liquidation_marker_requires_enabled_policy(tmp_path):
    env = _build_env(tmp_path)
    original = read_execution_record(_write_record(tmp_path / "original", env))
    rows = original.fills.to_pylist()
    rows[1]["fill_id"], rows[1]["fill_kind"] = "liq-close-f2", "liquidation_close"
    meta = original.metadata
    marked = write_execution_record(
        tmp_path / "marked", fills=pa.Table.from_pylist(rows, schema=TABLE_SCHEMAS["fills"]),
        daily_positions=original.daily_positions, equity=original.equity, costs=original.costs,
        bundle_hash=meta.bundle_hash, signal_file_sha256=meta.signal_file_sha256,
        snapshot_manifest_sha256=meta.snapshot_manifest_sha256, backend_id=meta.backend_id,
        backend_version=meta.backend_version, backend_config_sha256=meta.backend_config_sha256)
    result = _imp(marked, env, allow_close_liquidation=False)
    assert not result.ok
    assert result.failed_check_id == ImportCheckId.FILL_OUTSIDE_BAR_RANGE.value


def test_plain_fill_after_open_rejected_when_policies_disabled(tmp_path):
    """A4 (I6): ordinary open-mode fill shifted +1 min after open is rejected even with both policies off."""
    env = _build_env(tmp_path)
    original = read_execution_record(_write_record(tmp_path / "original", env))
    rows = original.fills.to_pylist()
    rows[2]["timestamp_utc"] = pd.Timestamp(rows[2]["timestamp_utc"]).tz_convert("UTC") + pd.Timedelta(minutes=1)
    meta = original.metadata
    shifted = write_execution_record(
        tmp_path / "shifted", fills=pa.Table.from_pylist(rows, schema=TABLE_SCHEMAS["fills"]),
        daily_positions=original.daily_positions, equity=original.equity, costs=original.costs,
        bundle_hash=meta.bundle_hash, signal_file_sha256=meta.signal_file_sha256,
        snapshot_manifest_sha256=meta.snapshot_manifest_sha256, backend_id=meta.backend_id,
        backend_version=meta.backend_version, backend_config_sha256=meta.backend_config_sha256)
    result = _imp(shifted, env, allow_close_liquidation=False, allow_roll_close_fallback=False)
    assert not result.ok
    assert result.failed_check_id == ImportCheckId.FILL_OUTSIDE_BAR_RANGE.value


def test_load_contract_specs_extended_fractional_fields_and_conflicts():
    """NERE-3169: ContractSpecRecord & load_contract_specs propagate qty_step/min_qty/min_notional/kind/venue/pnl_model."""
    from tools.backtest_backends.importer import ContractSpecConflictError, ContractSpecRecord, load_contract_specs
    from utils.slots.contracts import InstrumentSpec

    rec_frac = ContractSpecRecord(
        "BTCUSDT.BINANCE", 1.0, None, qty_step=0.001, min_notional=10.0,
        instrument_kind="linear_perp", venue="BINANCE", settlement_currency="USDT", pnl_model="linear",
    )
    assert (rec_frac.qty_step, rec_frac.min_qty, rec_frac.min_notional, rec_frac.lot_size) == (0.001, 0.001, 10.0, None)
    assert ContractSpecRecord("RB2605.SHFE", 10.0, "2026-05-31", 5).qty_step == 5.0

    with duckdb.connect(":memory:") as conn:
        conn.execute(
            "CREATE TABLE instrument_metadata (instrument_id VARCHAR, point_value DOUBLE, qty_step DOUBLE, "
            "min_qty DOUBLE, min_notional DOUBLE, instrument_kind VARCHAR, venue VARCHAR, settlement_currency VARCHAR, pnl_model VARCHAR)"
        )
        conn.execute(
            "INSERT INTO instrument_metadata VALUES ('BTCUSDT.BINANCE', 1.0, 0.001, 0.002, 10.0, 'linear_perp', 'BINANCE', 'USDT', 'linear')"
        )
        spec_ok = InstrumentSpec(
            "BTCUSDT.BINANCE", "crypto", "USDT", qty_step=0.001, min_qty=0.002, min_notional=10.0,
            instrument_kind="linear_perp", venue="BINANCE", settlement_currency="USDT", pnl_model="linear",
        )
        slot_ok = SimpleNamespace(universe=SimpleNamespace(instrument_spec=lambda _: spec_ok))
        loaded = load_contract_specs(["BTCUSDT.BINANCE"], conn=conn, slot=slot_ok)["BTCUSDT.BINANCE"]
        assert (loaded.qty_step, loaded.min_qty, loaded.min_notional, loaded.lot_size, loaded.instrument_kind, loaded.venue, loaded.settlement_currency, loaded.pnl_model) == (
            0.001, 0.002, 10.0, None, "linear_perp", "BINANCE", "USDT", "linear"
        )
        spec_bad = replace(spec_ok, qty_step=0.01)
        slot_bad = SimpleNamespace(universe=SimpleNamespace(instrument_spec=lambda _: spec_bad))
        with pytest.raises(ContractSpecConflictError, match="qty_step"):
            load_contract_specs(["BTCUSDT.BINANCE"], conn=conn, slot=slot_bad)


def test_importer_keeps_thresholds_and_rejects_conflicting_steps():
    """NERE-3169 Gate1-R1 B3: keep threshold-only DB rows, exact Decimal step conflict, explicit lot_size=1 conflict."""
    from tools.backtest_backends.importer import ContractSpecConflictError, ContractSpecRecord, load_contract_specs
    from tools.backtest_backends.nautilus.adapter import BacktestBackendError, _validate_contract_specs

    with duckdb.connect(":memory:") as conn:
        conn.execute(
            "CREATE TABLE instrument_metadata (instrument_id VARCHAR, "
            "lot_size INTEGER, qty_step DOUBLE, min_qty DOUBLE, min_notional DOUBLE)"
        )
        conn.execute(
            "INSERT INTO instrument_metadata VALUES "
            "('MIN', NULL, NULL, 2, 10), ('BOTH', 1, 1.0000000000005, NULL, NULL)"
        )
        spec = load_contract_specs(["MIN"], conn=conn)["MIN"]
        assert (spec.qty_step, spec.min_qty, spec.min_notional) == (1.0, 2.0, 10.0)
        with pytest.raises(ContractSpecConflictError, match="qty_step"):
            load_contract_specs(["BOTH"], conn=conn)
    with pytest.raises((ValueError, BacktestBackendError), match="[Cc]onflict"):
        spec = ContractSpecRecord("SYN", 1.0, lot_size=1, qty_step=0.001)
        _validate_contract_specs(["SYN"], {"SYN": spec})


@pytest.mark.parametrize("bad_qs", [0.0, -1.0, float("nan"), float("inf"), False])
def test_nere3549_contract_spec_invalid_qty_step_clears_lot_size_sentinel(bad_qs):
    """NERE-3549 (#9): invalid qty_step leaves lot_size as None instead of leaking _SPEC_UNSET."""
    from tools.backtest_backends._contract_specs import _SPEC_UNSET, ContractSpecRecord

    rec = ContractSpecRecord("BTCUSDT.BINANCE", multiplier=1.0, qty_step=bad_qs)
    assert rec.lot_size is None and rec.lot_size is not _SPEC_UNSET


@pytest.mark.parametrize("bad_mult", [0.0, -5.0, float("inf"), float("-inf"), float("nan")])
def test_nere3549_load_contract_specs_rejects_invalid_db_point_value(bad_mult):
    """NERE-3549 (#9): load_contract_specs fails closed on non-positive or non-finite DB point_value."""
    from tools.backtest_backends.importer import ContractSpecConflictError, load_contract_specs

    with duckdb.connect(":memory:") as conn:
        conn.execute("CREATE TABLE instrument_metadata (instrument_id VARCHAR, point_value DOUBLE)")
        conn.execute("INSERT INTO instrument_metadata VALUES ('BTCUSDT.BINANCE', ?)", [bad_mult])
        with pytest.raises(ContractSpecConflictError) as exc_info:
            load_contract_specs(["BTCUSDT.BINANCE"], conn=conn)
        assert exc_info.value.kind == "multiplier"


@pytest.mark.parametrize("bad_mult", [0.0, -5.0, False, True, float("inf"), float("nan")])
def test_nere3549_load_contract_specs_rejects_invalid_slot_multiplier(bad_mult):
    """NERE-3549 (#9): load_contract_specs fails closed on non-positive/non-finite/bool slot contract_multiplier."""
    from tools.backtest_backends.importer import ContractSpecConflictError, load_contract_specs

    slot = SimpleNamespace(
        universe=SimpleNamespace(instrument_spec=lambda _cid: SimpleNamespace(contract_multiplier=bad_mult))
    )
    with pytest.raises(ContractSpecConflictError) as exc_info:
        load_contract_specs(["BTCUSDT.BINANCE"], slot=slot)
    assert exc_info.value.kind == "multiplier"


@pytest.mark.parametrize(
    ("col_name", "rows", "query_cids"),
    [
        pytest.param(
            "expiry_date",
            [("IF2603.CFFEX", "2026-03-31"), ("IF2603.CFFEX", "2026-04-30")],
            ["IF2603.CFFEX"],
            id="c1_legacy_conflict_expiry_date",
        ),
        pytest.param(
            "contract_expiry",
            [("IF2603.CFFEX", "2026-03-31"), ("IF2603.CFFEX", None), ("IF2603.CFFEX", "2026-04-30")],
            ["IF2603.CFFEX"],
            id="c1_legacy_conflict_with_null_between",
        ),
        pytest.param(
            "last_trading_date",
            [("IF2603.CFFEX", "2026-03"), ("IF2603.CFFEX", "2026-04-30")],
            ["IF2603.CFFEX"],
            id="c1_legacy_conflict_month_vs_date",
        ),
        pytest.param(
            "expiry_date",
            [("IF2603.CFFEX", "2026-03-31"), ("IF2603.CFFEX", "2026-04-30")],
            [],
            id="c1_legacy_conflict_unfiltered_scan",
        ),
    ],
)
def test_nere3615_load_contract_specs_rejects_conflicting_db_expiry(col_name, rows, query_cids):
    """NERE-3615 (C1 · I3/I6): duplicate legacy instrument_metadata rows with conflicting expiry raise ContractSpecConflictError."""
    from tools.backtest_backends.importer import ContractSpecConflictError, load_contract_specs

    with duckdb.connect(":memory:") as conn:
        conn.execute(f"CREATE TABLE instrument_metadata (instrument_id VARCHAR, {col_name} VARCHAR)")
        conn.executemany("INSERT INTO instrument_metadata VALUES (?, ?)", rows)
        with pytest.raises(ContractSpecConflictError, match="Conflicting expiry for IF2603.CFFEX") as exc_info:
            load_contract_specs(query_cids, conn=conn)
        assert exc_info.value.kind == "expiry"


@pytest.mark.parametrize(
    ("rows", "expected_expiry"),
    [
        pytest.param([("IF2603.CFFEX", "2026-03-31"), ("IF2603.CFFEX", None)], "2026-03-31", id="c2_value_then_null"),
        pytest.param([("IF2603.CFFEX", None), ("IF2603.CFFEX", "2026-03-31")], "2026-03-31", id="c2_null_then_value"),
        pytest.param([("IF2603.CFFEX", "2026-03-31"), ("IF2603.CFFEX", "   ")], "2026-03-31", id="c2_value_then_blank"),
        pytest.param(
            [("IF2603.CFFEX", "2026-03-31"), ("IF2603.CFFEX", "2026-03-31T00:00:00Z")],
            "2026-03-31",
            id="c2_iso_date_and_utc_timestamp",
        ),
        pytest.param(
            [("IF2603.CFFEX", "2026-03"), ("IF2603.CFFEX", "2026-03-31T15:00:00Z")],
            "2026-03-31",
            id="c2_month_end_and_timestamp",
        ),
        pytest.param([("IF2603.CFFEX", "2026-03-31"), ("IF2603.CFFEX", "2026-03-31")], "2026-03-31", id="c2_exact_duplicate"),
    ],
)
def test_nere3615_load_contract_specs_merges_compatible_db_expiry(rows, expected_expiry):
    """NERE-3615 (C2 · I3/I6): identical normalized expiry aliases and NULL rows merge without false conflict."""
    from tools.backtest_backends.importer import load_contract_specs

    with duckdb.connect(":memory:") as conn:
        conn.execute("CREATE TABLE instrument_metadata (instrument_id VARCHAR, expiry_date VARCHAR)")
        conn.executemany("INSERT INTO instrument_metadata VALUES (?, ?)", rows)
        specs = load_contract_specs(["IF2603.CFFEX"], conn=conn)
        assert specs["IF2603.CFFEX"].expiry_date == expected_expiry


@pytest.mark.parametrize(
    ("db_expiry", "slot_expiry", "expect_conflict"),
    [
        pytest.param("2026-03-31", "2026-04-30", True, id="c3_db_slot_conflict"),
        pytest.param("2026-03-31", "2026-03-31T00:00:00Z", False, id="c3_db_slot_alias_match"),
        pytest.param("2026-03-31", None, False, id="c3_db_only"),
        pytest.param(None, "2026-03-31", False, id="c3_slot_only"),
    ],
)
def test_nere3615_load_contract_specs_cross_source_expiry(db_expiry, slot_expiry, expect_conflict):
    """NERE-3615 (C3 · I3/I6): DB vs slot.universe expiry uses shared _merge_expiry conflict semantics."""
    from tools.backtest_backends.importer import ContractSpecConflictError, load_contract_specs

    slot = SimpleNamespace(
        universe=SimpleNamespace(instrument_spec=lambda _cid: SimpleNamespace(expiry_date=slot_expiry))
    )
    with duckdb.connect(":memory:") as conn:
        conn.execute("CREATE TABLE instrument_metadata (instrument_id VARCHAR, expiry_date VARCHAR)")
        conn.execute("INSERT INTO instrument_metadata VALUES ('IF2603.CFFEX', ?)", [db_expiry])
        if expect_conflict:
            with pytest.raises(ContractSpecConflictError, match="Conflicting expiry for IF2603.CFFEX") as exc_info:
                load_contract_specs(["IF2603.CFFEX"], conn=conn, slot=slot)
            assert exc_info.value.kind == "expiry"
        else:
            specs = load_contract_specs(["IF2603.CFFEX"], conn=conn, slot=slot)
            assert specs["IF2603.CFFEX"].expiry_date == "2026-03-31"


def test_nere3615_importer_fails_closed_on_legacy_conflicting_expiry(tmp_path: Path) -> None:
    """NERE-3615 (I3/I6): importer rejects record with POSITION_CONTINUITY when legacy DB has conflicting expiry rows."""
    env = _build_env(tmp_path)
    with duckdb.connect(str(env["db_path"])) as conn:
        conn.execute("CREATE TABLE instrument_metadata(instrument_id VARCHAR, expiry_date VARCHAR, point_value DOUBLE)")
        conn.execute(
            "INSERT INTO instrument_metadata VALUES "
            "('RB2505.SHFE', '2026-05-15', 10), "
            "('RB2510.SHFE', ?, 10), "
            "('RB2510.SHFE', '2026-10-15', 10)",
            [_S1],
        )
    res = _imp(_write_record(tmp_path / "rec_conflict_expiry", env), env)
    assert not res.ok
    assert res.failure_reason is FailureReason.RECORD_REJECTED
    assert res.failed_check_id == ImportCheckId.POSITION_CONTINUITY.value
    assert "Conflicting expiry for RB2510.SHFE" in (res.error or "")


@pytest.mark.parametrize(
    ("gap", "case"),
    [
        pytest.param(0, "clean", id="zero_gap_clean"),
        pytest.param(200, "clean", id="nonzero_gap_clean"),
        pytest.param(200, "gap_in_pnl", id="nonzero_gap_pnl_leak_rejected"),
        pytest.param(200, "missing_fill", id="nonzero_gap_missing_fill_rejected"),
    ],
)
def test_nere3615_legacy_expiry_preserves_roll_invariants(tmp_path: Path, gap: int, case: str) -> None:
    """NERE-3615 Gate1-R1 P1-1 (I3/I6): compatible legacy expiry rows enter full roll-gap and position-continuity checks."""
    env = _build_env(tmp_path, roll_gap=gap)
    with duckdb.connect(str(env["db_path"])) as conn:
        conn.execute("CREATE TABLE instrument_metadata(instrument_id VARCHAR, expiry_date VARCHAR, point_value DOUBLE)")
        conn.executemany(
            "INSERT INTO instrument_metadata VALUES (?, ?, 10)",
            [
                ("RB2505.SHFE", _S1),
                ("RB2510.SHFE", "2026-10-15"),
                ("RB2510.SHFE", None),
                ("RB2510.SHFE", "2026-10-15T00:00:00Z"),
            ],
        )
    rec = _write_record(
        tmp_path / "rec",
        env,
        roll_eq_bump=gap * 20 if case == "gap_in_pnl" else 0,
        drop_fill=1 if case == "missing_fill" else None,
    )
    result = _imp(rec, env)
    if case == "clean":
        assert result.ok, result.error
        assert result.daily_net_pnl == {_S0: 0, _S1: 400, _S2: 400}
        assert result.record is not None
        assert result.record.daily_positions["qty"].to_pylist() == [2, 0, 2, 2]
    elif case == "gap_in_pnl":
        assert not result.ok
        assert result.failed_check_id == ImportCheckId.EQUITY_MISMATCH.value
        assert "I3 MTM mismatch" in (result.error or "")
    else:
        assert not result.ok
        assert result.failed_check_id == ImportCheckId.POSITION_CONTINUITY.value
        assert "I6 mismatch" in (result.error or "")


def _build_utc247_env(tmp_path: Path, *, init_cap: float = 1_000.0) -> dict[str, Any]:
    """Synthetic 24/7 UTC_24X7 1h environment across 2026-01-01 and 2026-01-02."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    cal = SessionCalendar("UTC_24X7", "2026-01-01", "2026-01-03")
    prof = MarketDbProfile(
        schema_version=1, db_id="crypto_247_imp", market_domain="custom:crypto_perp",
        allowed_slot_providers=("duckdb_table",), asset_classes=("crypto",), exchanges=("BINANCE",),
        exchange_aliases={}, timezone="UTC", calendar_id="UTC_24X7", calendar_source="custom_schedule",
        calendar_coverage="2026-01-01..2026-01-03", instrument_id_pattern=r"^[A-Z0-9]+\.BINANCE$",
        currency="USDT", frequencies=("1h",), session_views=("ETH",),
        default_execution_profile="crypto_perp_sim",
        market_rules={"st_filter": False, "price_limit": False, "t_plus": 0},
        created_at_utc="2026-01-01T00:00:00Z",
    )
    slot = SimpleNamespace(
        slot_id="crypto_perp_247", slot_config_hash="a" * 64, adjustment_policy="none",
        calendar=cal, bar_feed=SimpleNamespace(view="ETH", frequency=None), market_db_profile=prof,
    )
    d1, d2 = "2026-01-01", "2026-01-02"
    bar_rows = []
    for d in (d1, d2):
        for h in range(24):
            bar_rows.append({
                "instrument_id": "BTCUSDT.BINANCE",
                "timestamp_utc": pd.Timestamp(f"{d}T{h:02d}:00:00Z"),
                "frequency": "1h", "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 100.0,
            })
    db_path = tmp_path / "market.duckdb"
    init_market_db(db_path, prof)
    with duckdb.connect(str(db_path)) as conn:
        conn.register("bars_src", pd.DataFrame(bar_rows))
        conn.execute("CREATE TABLE market_bars AS SELECT * FROM bars_src")
        register_entry(conn, CatalogEntry("1h", "market_bars", calendar_hash=cal.calendar_hash))
    bdir, bundle = _write_bundle(tmp_path, slot, frequency="1h")
    sdir = tmp_path / "signal_pack"
    sig_rows = [
        {"timestamp_utc": "2026-01-01T00:00:00Z", "session_id": d1, "instrument_id": "BTCUSDT.BINANCE", "target_weight": 0.1},
        {"timestamp_utc": "2026-01-01T08:00:00Z", "session_id": d1, "instrument_id": "BTCUSDT.BINANCE", "target_weight": 0.1},
        {"timestamp_utc": "2026-01-02T00:00:00Z", "session_id": d2, "instrument_id": "BTCUSDT.BINANCE", "target_weight": 0.1},
    ]
    SignalExportTarget().export(bdir, sdir, target_positions=sig_rows, market_db=db_path, slot=slot)
    bindings = {"market_dbs": {prof.db_id: str(db_path)}}
    snap = export_backtest_snapshot(sdir, tmp_path / "exec_snap", slot=slot, data_bindings=bindings)
    return {
        "db_path": db_path, "signal_dir": sdir, "slot": slot, "profile": prof, "bindings": bindings,
        "snap": snap, "bundle_hash": bundle.bundle_hash,
        "signal_sha": sha256_file(sdir / "target_positions.parquet"), "init_cap": init_cap,
    }


def test_nere3171_c1_importer_rejects_retired_v1_record(tmp_path: Path) -> None:
    """NERE-3171 C1 (Gate 1 R1 #3): importer raises ExecutionRecordError with upgrade hint on retired v1 records."""
    from utils.contracts.execution_record import ExecutionRecordError

    env = _build_env(tmp_path)
    rec = _write_record(tmp_path / "v2_rec", env)
    (rec / "cashflows.parquet").unlink()
    meta_p = rec / "record.json"
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    meta["schema_version"] = "execution_record.v1"
    meta["tables"].pop("cashflows", None)
    meta_p.write_text(json.dumps(meta), encoding="utf-8")

    with pytest.raises(ExecutionRecordError, match=r"retired.*execution_record\.v2"):
        _imp(rec, env)


@pytest.mark.parametrize("across_sessions", [False, True], ids=["same_session", "across_sessions"])
def test_nere3171_many_fills_reconcile_at_10m(across_sessions: bool) -> None:
    """NERE-3171 Gate 1 R1 #1 + R2: 64 fills on $10M FuturesAccountLedger reconcile within 4 ULP (same-day and cross-session)."""
    import math
    from factor_synthesis.vectorbt_adapter.futures.ledger import FuturesAccountLedger
    from tools.backtest_backends.importer import _check_equity_mtm

    cap = 10_000_000.0
    ledger = FuturesAccountLedger(init_cash=cap, buy_cost_rate=0.0001)
    if not across_sessions:
        s = "2026-01-02"
        fees = [
            ledger.open_or_increase(
                dt=i, instrument="SYN", contract="SYN",
                target_lots=i + 1, price=100.0, multiplier=1.0, margin_rate=0.1,
            )
            for i in range(64)
        ]
        record = SimpleNamespace(
            equity=pa.table({
                "session_date": [s],
                "timestamp_utc": pa.array([2], type=pa.timestamp("ns", "UTC")),
                "equity": [ledger.equity],
                "pnl": [ledger.equity - cap],
            }),
            costs=pa.table({"session_date": [s], "commission": [math.fsum(fees)], "other": [0.0]}),
        )
        fills = [
            dict(instrument_id="SYN", session_date=s, signed_qty=1.0, price=100.0, multiplier=1.0, fee=f)
            for f in fees
        ]
        _, _, pnl = _check_equity_mtm(
            record, fills, {s: {"SYN": 64.0}}, {("SYN", s): _BarRow("SYN", 1, 2, s, 100, 100, 100, 100)},
            {s: [(1, 2)]}, expected_sessions=[s], multipliers={"SYN": 1.0},
            initial_capital=cap, equity_atol=1e-9, equity_rtol=1e-9, qty_eps=1e-9,
        )
        assert math.isclose(pnl[s], -0.64, rel_tol=0.0, abs_tol=1e-12)
        return

    days = pd.bdate_range("2026-01-02", periods=64).strftime("%Y-%m-%d").tolist()
    fees, balances = [], []
    for i, day in enumerate(days):
        fees.append(ledger.open_or_increase(
            dt=day, instrument="SYN", contract="SYN",
            target_lots=i + 1, price=100.0, multiplier=1.0, margin_rate=0.1,
        ))
        balances.append(ledger.equity)
    record = SimpleNamespace(
        equity=pa.table({
            "session_date": days,
            "timestamp_utc": pa.array(range(1, 65), type=pa.timestamp("ns", "UTC")),
            "equity": balances,
            "pnl": [-fee for fee in fees],
        }),
        costs=pa.table({"session_date": days, "commission": fees, "other": [0.0] * 64}),
    )
    fills = [
        dict(instrument_id="SYN", session_date=s, signed_qty=1.0, price=100.0, multiplier=1.0, fee=fee)
        for s, fee in zip(days, fees)
    ]
    marks = {("SYN", s): _BarRow("SYN", i, i + 1, s, 100, 100, 100, 100) for i, s in enumerate(days)}
    _, _, pnl = _check_equity_mtm(
        record, fills, {s: {"SYN": i + 1.0} for i, s in enumerate(days)}, marks, {},
        expected_sessions=days, multipliers={"SYN": 1.0}, initial_capital=cap,
        equity_atol=1e-9, equity_rtol=1e-9, qty_eps=1e-9,
    )
    assert math.isclose(math.fsum(pnl.values()), -0.64, rel_tol=0.0, abs_tol=1e-12)


def test_nere3171_c2_i1_intraday_i5_future_funding_prefix_invariance(tmp_path: Path) -> None:
    """NERE-3171 C2 (I1/I5): Intraday _reconcile_i5 includes ts_ns <= bar_ts_ns cashflows only (no look-ahead)."""
    s = "2026-01-01"
    t1 = pd.Timestamp("2026-01-01T04:00:00Z")
    t2 = pd.Timestamp("2026-01-01T08:00:00Z")
    t3 = pd.Timestamp("2026-01-01T16:00:00Z")
    bars = [_BarRow("BTC", int(t.value), int(t.value) + 3600 * 10**9, s, 99.0, 101.0, 100.0, 100.0) for t in (t1, t2, t3)]
    exact = {("BTC", b.start_ns): b for b in bars}
    signals = pd.DataFrame({
        "timestamp_utc": [t1, t2], "session_id": [s, s],
        "instrument_id": ["BTC", "BTC"], "target_weight": [0.1, 0.1],
    })
    entry_fill = {
        "fill_id": "f0", "instrument_id": "BTC", "session_date": s, "ts_ns": int(t1.value),
        "qty": 1.0, "signed_qty": 1.0, "price": 100.0, "multiplier": 1.0, "fee": 0.0,
    }

    def _run_case(future_funding: float) -> tuple[float, float]:
        # Include same-nanosecond cashflows at t2 (-6 and -4 = -10) to lock deterministic same-ns ordering.
        cfs = {
            s: [
                {"cashflow_id": "cf_b", "ts_ns": int(t2.value), "session_date": s, "amount": -4.0, "fx_rate_to_base": 1.0, "base_amount": -4.0},
                {"cashflow_id": "cf_a", "ts_ns": int(t2.value), "session_date": s, "amount": -6.0, "fx_rate_to_base": 1.0, "base_amount": -6.0},
                {"cashflow_id": "cf_future", "ts_ns": int(t3.value), "session_date": s, "amount": future_funding, "fx_rate_to_base": 1.0, "base_amount": future_funding},
            ]
        }
        tbl, _ = _reconcile_i5(
            signals, {s: {"BTC": 1.0}}, {s: 1000.0 - 10.0 + future_funding}, {("BTC", s): bars[-1]},
            exact_bars=exact, bars_by_inst={"BTC": bars}, matched_fills=[entry_fill],
            sess_segs={}, costs_other={}, expected_sessions=[s], initial_capital=1000.0,
            multipliers={"BTC": 1.0}, weight_tolerance=0.01, qty_eps=1e-9,
            cashflows_by_sess=cfs,
        )
        return float(tbl.iloc[0]["actual_weight"]), float(tbl.iloc[1]["actual_weight"])

    w_t1_base, w_t2_base = _run_case(0.0)
    w_t1_pert, w_t2_pert = _run_case(-500.0)
    assert w_t1_base == pytest.approx(0.1, rel=0.0, abs=1e-12)
    assert w_t2_base == pytest.approx(100.0 / 990.0, rel=0.0, abs=1e-12)
    # Prefix invariance under future funding perturbation (-500 at t3 > t2).
    assert w_t1_pert == pytest.approx(w_t1_base, rel=0.0, abs=0.0)
    assert w_t2_pert == pytest.approx(w_t2_base, rel=0.0, abs=0.0)


@pytest.mark.parametrize("declared_session", ["2026-01-02", "2026-01-01"])
def test_nere3171_c3_i2_midnight_utc_unique_session_ownership(tmp_path: Path, declared_session: str) -> None:
    """NERE-3171 C3 (I2): 2026-01-02T00:00:00Z funding belongs uniquely to 2026-01-02 under half-open UTC_24X7."""
    env = _build_utc247_env(tmp_path, init_cap=1_000.0)
    d1, d2 = "2026-01-01", "2026-01-02"
    fills = pa.Table.from_pylist([
        {"fill_id": "f1", "timestamp_utc": pd.Timestamp("2026-01-01T00:00:00Z"), "instrument_id": "BTCUSDT.BINANCE",
         "side": "BUY", "qty": 1.0, "price": 100.0, "multiplier": 1.0, "fee": 0.0, "leg_id": None, "spread_group_id": None},
    ], schema=TABLE_SCHEMAS["fills"])
    pos = pa.Table.from_pylist([
        {"session_date": d1, "instrument_id": "BTCUSDT.BINANCE", "qty": 1.0},
        {"session_date": d2, "instrument_id": "BTCUSDT.BINANCE", "qty": 1.0},
    ], schema=TABLE_SCHEMAS["daily_positions"])
    cfs = pa.Table.from_pylist([
        {"cashflow_id": "cf_midnight", "timestamp_utc": pd.Timestamp("2026-01-02T00:00:00Z"),
         "session_date": declared_session, "instrument_id": "BTCUSDT.BINANCE", "venue": "BINANCE",
         "kind": "funding", "amount": -10.0, "currency": "USDT", "fx_rate_to_base": 1.0},
    ], schema=TABLE_SCHEMAS["cashflows"])
    eq_vals = [1000.0, 990.0] if declared_session == d2 else [990.0, 990.0]
    pnl_vals = [0.0, -10.0] if declared_session == d2 else [-10.0, 0.0]
    eq = pa.Table.from_pylist([
        {"timestamp_utc": pd.Timestamp("2026-01-02T00:00:00Z"), "session_date": d1, "equity": eq_vals[0], "pnl": pnl_vals[0]},
        {"timestamp_utc": pd.Timestamp("2026-01-03T00:00:00Z"), "session_date": d2, "equity": eq_vals[1], "pnl": pnl_vals[1]},
    ], schema=TABLE_SCHEMAS["equity"])
    costs = pa.Table.from_pylist([
        {"session_date": d1, "commission": 0.0, "slippage": 0.0, "other": 0.0},
        {"session_date": d2, "commission": 0.0, "slippage": 0.0, "other": 0.0},
    ], schema=TABLE_SCHEMAS["costs"])
    rec = write_execution_record(
        tmp_path / f"rec_{declared_session}", fills=fills, daily_positions=pos, equity=eq, costs=costs, cashflows=cfs,
        bundle_hash=env["bundle_hash"], signal_file_sha256=env["signal_sha"],
        snapshot_manifest_sha256=env["snap"].manifest_sha256, backend_id=BackendId.NAUTILUS,
        backend_version="1.231.0", backend_config_sha256=_CFG_SHA,
    )
    res = _imp(rec, env, initial_capital=1_000.0)
    if declared_session == d2:
        assert res.ok, res.error
        assert res.daily_net_pnl == {d1: 0.0, d2: -10.0}
        tbl = res.reconciliation_table
        assert tbl is not None
        # Before midnight (2026-01-01T08:00Z): equity=1000 -> weight=0.1; at midnight (2026-01-02T00:00Z): equity=990 -> 100/990.
        w_d1 = float(tbl.loc[tbl["timestamp_utc"] == pd.Timestamp("2026-01-01T08:00:00Z"), "actual_weight"].iloc[0])
        w_d2 = float(tbl.loc[tbl["timestamp_utc"] == pd.Timestamp("2026-01-02T00:00:00Z"), "actual_weight"].iloc[0])
        assert w_d1 == pytest.approx(0.1, rel=0.0, abs=1e-12)
        assert w_d2 == pytest.approx(100.0 / 990.0, rel=0.0, abs=1e-12)
    else:
        assert not res.ok and res.failed_check_id == ImportCheckId.EQUITY_MISMATCH.value
        assert "belongs to session '2026-01-02', not '2026-01-01'" in (res.error or "")


@pytest.mark.parametrize("case", [
    "clean_roll_slippage_and_cashflows",
    "costs_other_mutex_unchanged_eq",
    "costs_other_mutex_double_deducted_eq",
    "tamper_amount_1e7_on_20k",
    "tamper_amount_2e8_on_20k",
    "large_10m_ulp_roundoff_ok",
])
def test_nere3171_c4_i3_i6_roll_slippage_cashflows_and_split_tolerances(tmp_path: Path, case: str) -> None:
    """NERE-3171 C4 (I3/I6): Roll gap Δ=+50 + memo slippage + cashflows; costs.other mutex; $20k vs $10M ULP scaling."""
    import math

    env = _build_env(tmp_path, roll_gap=50.0)
    opens, closes = env["opens"], env["closes"]
    init_cap = 10_000_000.0 if case == "large_10m_ulp_roundoff_ok" else 20_000.0
    qty, mult = 1.0, 1.0
    fills = pa.Table.from_pylist([
        {"fill_id": "f1", "timestamp_utc": opens[_S0], "instrument_id": "RB2505.SHFE", "side": "BUY",
         "qty": qty, "price": 3000.0, "multiplier": mult, "fee": 1.5, "leg_id": None, "spread_group_id": None},
        {"fill_id": "f2", "timestamp_utc": opens[_S1], "instrument_id": "RB2505.SHFE", "side": "SELL",
         "qty": qty, "price": 3020.0, "multiplier": mult, "fee": 1.5, "leg_id": None, "spread_group_id": None},
        {"fill_id": "f3", "timestamp_utc": opens[_S1], "instrument_id": "RB2510.SHFE", "side": "BUY",
         "qty": qty, "price": 3070.0, "multiplier": mult, "fee": 1.5, "leg_id": None, "spread_group_id": None},
    ], schema=TABLE_SCHEMAS["fills"])
    pos = pa.Table.from_pylist([
        {"session_date": _S0, "instrument_id": "RB2505.SHFE", "qty": qty},
        {"session_date": _S1, "instrument_id": "RB2505.SHFE", "qty": 0.0},
        {"session_date": _S1, "instrument_id": "RB2510.SHFE", "qty": qty},
        {"session_date": _S2, "instrument_id": "RB2510.SHFE", "qty": qty},
    ], schema=TABLE_SCHEMAS["daily_positions"])
    cf_rows = [
        {"cashflow_id": "cf_fund", "timestamp_utc": opens[_S0], "session_date": _S0,
         "instrument_id": "RB2505.SHFE", "venue": "SHFE", "kind": "funding", "amount": -5.0, "currency": "CNY", "fx_rate_to_base": 1.0},
        {"cashflow_id": "cf_div", "timestamp_utc": opens[_S1], "session_date": _S1,
         "instrument_id": "RB2510.SHFE", "venue": "SHFE", "kind": "dividend", "amount": 12.0, "currency": "CNY", "fx_rate_to_base": 1.0},
        {"cashflow_id": "cf_liq", "timestamp_utc": closes[_S2], "session_date": _S2,
         "instrument_id": "RB2510.SHFE", "venue": "SHFE", "kind": "liquidation", "amount": -3.0, "currency": "CNY", "fx_rate_to_base": 1.0},
    ]
    # True net_pnl per session:
    # _S0: gross=0 - fee=1.5 + cf=-5.0 = -6.5
    # _S1: RB2505 held(3000->3020=+20) + RB2510 fill(3070->3070=0) - fee=3.0 + cf=+12.0 = +29.0
    # _S2: RB2510 held(3070->3090=+20) - fee=0.0 + cf=-3.0 = +17.0
    pnl0, pnl1, pnl2 = -6.5, 29.0, 17.0
    other0 = 0.0
    if case == "costs_other_mutex_unchanged_eq":
        other0 = 5.0
    elif case == "costs_other_mutex_double_deducted_eq":
        other0 = 5.0
        pnl0 -= 5.0
    elif case == "tamper_amount_1e7_on_20k":
        cf_rows[0]["amount"] = -5.0 - 1e-7
    elif case == "tamper_amount_2e8_on_20k":
        cf_rows[0]["amount"] = -5.0 - 2e-8

    eq0 = init_cap + pnl0
    if case == "large_10m_ulp_roundoff_ok":
        ulp_nudge = 2.0 * math.ulp(init_cap)
        eq0 += ulp_nudge
        pnl0 += ulp_nudge
    eq1 = eq0 + pnl1
    eq2 = eq1 + pnl2
    eq = pa.Table.from_pylist([
        {"timestamp_utc": closes[_S0], "session_date": _S0, "equity": eq0, "pnl": pnl0},
        {"timestamp_utc": closes[_S1], "session_date": _S1, "equity": eq1, "pnl": pnl1},
        {"timestamp_utc": closes[_S2], "session_date": _S2, "equity": eq2, "pnl": pnl2},
    ], schema=TABLE_SCHEMAS["equity"])
    # Non-zero slippage memo column must NOT be double-deducted.
    costs = pa.Table.from_pylist([
        {"session_date": _S0, "commission": 1.5, "slippage": 4.25, "other": other0},
        {"session_date": _S1, "commission": 3.0, "slippage": 8.50, "other": 0.0},
        {"session_date": _S2, "commission": 0.0, "slippage": 0.0, "other": 0.0},
    ], schema=TABLE_SCHEMAS["costs"])
    cfs = pa.Table.from_pylist(cf_rows, schema=TABLE_SCHEMAS["cashflows"])
    rec = write_execution_record(
        tmp_path / f"rec_{case}", fills=fills, daily_positions=pos, equity=eq, costs=costs, cashflows=cfs,
        bundle_hash=env["bundle_hash"], signal_file_sha256=env["signal_sha"],
        snapshot_manifest_sha256=env["snap"].manifest_sha256, backend_id=BackendId.NAUTILUS,
        backend_version="1.231.0", backend_config_sha256=_CFG_SHA,
    )
    res = _imp(rec, env, initial_capital=init_cap)
    if case in ("clean_roll_slippage_and_cashflows", "large_10m_ulp_roundoff_ok"):
        assert res.ok, res.error
        assert res.daily_net_pnl == pytest.approx({_S0: -6.5, _S1: 29.0, _S2: 17.0}, abs=1e-12)
    else:
        assert not res.ok and res.failed_check_id == ImportCheckId.EQUITY_MISMATCH.value
        if "mutex" in case:
            assert "mutually exclusive" in (res.error or "")


@pytest.mark.parametrize("bad_case", ["fx_not_one", "cross_currency", "dup_cashflow_id", "outside_break"])
def test_nere3171_c5_cashflow_fx_currency_dup_id_and_break_fail_closed(tmp_path: Path, bad_case: str) -> None:
    """NERE-3171 C5: fx_rate_to_base != 1.0, cross-currency, duplicate cashflow_id, and break timestamps fail closed."""
    import hashlib

    env = _build_env(tmp_path)
    opens, closes = env["opens"], env["closes"]
    base_rec = read_execution_record(_write_record(tmp_path / "base_rec", env))
    cf_rows = [
        {"cashflow_id": "cf1", "timestamp_utc": opens[_S0], "session_date": _S0,
         "instrument_id": "RB2505.SHFE", "venue": "SHFE", "kind": "funding", "amount": 0.0, "currency": "CNY", "fx_rate_to_base": 1.0},
    ]
    if bad_case == "fx_not_one":
        cf_rows[0]["fx_rate_to_base"] = 0.95
    elif bad_case == "cross_currency":
        cf_rows[0]["currency"] = "USD"
    elif bad_case == "outside_break":
        cf_rows[0]["timestamp_utc"] = pd.Timestamp("2025-12-29T15:30:00Z")

    rec_dir = write_execution_record(
        tmp_path / f"rec_{bad_case}",
        fills=base_rec.fills, daily_positions=base_rec.daily_positions,
        equity=base_rec.equity, costs=base_rec.costs,
        cashflows=pa.Table.from_pylist(cf_rows, schema=TABLE_SCHEMAS["cashflows"]),
        bundle_hash=env["bundle_hash"], signal_file_sha256=env["signal_sha"],
        snapshot_manifest_sha256=env["snap"].manifest_sha256, backend_id=BackendId.NAUTILUS,
        backend_version="1.231.0", backend_config_sha256=_CFG_SHA,
    )
    if bad_case == "dup_cashflow_id":
        dup_tbl = pa.Table.from_pylist([cf_rows[0], dict(cf_rows[0])], schema=TABLE_SCHEMAS["cashflows"])
        cf_p = rec_dir / "cashflows.parquet"
        pq.write_table(dup_tbl, cf_p)
        meta_p = rec_dir / "record.json"
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        meta["tables"]["cashflows"]["sha256"] = hashlib.sha256(cf_p.read_bytes()).hexdigest()
        meta_p.write_text(json.dumps(meta), encoding="utf-8")

    res = _imp(rec_dir, env)
    assert not res.ok and res.failure_reason is FailureReason.RECORD_REJECTED
    expected_cid = ImportCheckId.RECORD_SCHEMA.value if bad_case == "dup_cashflow_id" else ImportCheckId.EQUITY_MISMATCH.value
    assert res.failed_check_id == expected_cid


def _rewrite_snapshot_manifest(snap_dir: Path, mutator: Any) -> str:
    """Helper to mutate a snapshot manifest/table and re-seal content_sha256 for importer forensic tests."""
    from tools.remote.contracts import SnapshotFileEntry, SnapshotManifest
    from tools.remote.manifest import compute_manifest_content_sha256, read_snapshot_manifest, sha256_file, write_snapshot_manifest
    from tools.backtest_backends.snapshot import compute_stable_snapshot_sha256

    m_path = snap_dir / "manifest.json"
    m = read_snapshot_manifest(m_path, verify_hash=False)
    tables = {k: dict(v) for k, v in m.tables.items()}
    mutator(snap_dir, tables)
    new_files = []
    for f in m.files:
        p = snap_dir / f.relpath
        sha = sha256_file(p)
        if f.table in tables:
            tables[f.table]["sha256"] = sha
            tables[f.table]["row_count"] = pq.read_table(p).num_rows
        new_files.append(SnapshotFileEntry(relpath=f.relpath, sha256=sha, size_bytes=p.stat().st_size, role=f.role, table=f.table))
    draft = replace(m, files=tuple(new_files), tables=tables, content_sha256="0" * 64)
    sealed = replace(draft, content_sha256=compute_manifest_content_sha256(draft))
    write_snapshot_manifest(m_path, sealed)
    return compute_stable_snapshot_sha256(sealed)


def test_nere3173_c2_importer_isolates_mark_bars_and_rejects_missing_role(tmp_path: Path) -> None:
    """NERE-3173 C2: importer reads only role=='bars' when mark_and_index_bars also has OHLC columns; role-less fails closed."""
    env = _build_env(tmp_path)
    opens = env["opens"]
    mark_df = pd.DataFrame([
        {"instrument_id": cid, "timestamp_utc": opens[s], "open": 9000.0, "high": 9100.0, "low": 8900.0, "close": 9050.0}
        for s in (_S0, _S1, _S2) for cid in ("RB2505.SHFE", "RB2510.SHFE")
    ])
    snap_c2 = export_backtest_snapshot(
        env["signal_dir"], tmp_path / "snap_c2", slot=env["slot"], data_bindings=env["bindings"],
        aux_tables={"mark_and_index_bars": mark_df},
    )
    rec = _write_record(tmp_path / "rec_c2", env, snap_sha=snap_c2.manifest_sha256)
    res = _imp(rec, env, snapshot_manifest=snap_c2, execution_dir=tmp_path / "imp_c2")
    assert res.ok, res.error

    # Tamper manifest to drop role -> importer rejects fail-closed with PROVENANCE_MISMATCH
    bad_snap_dir = tmp_path / "snap_no_role"
    import shutil
    shutil.copytree(snap_c2.snapshot_dir, bad_snap_dir)
    new_sha = _rewrite_snapshot_manifest(bad_snap_dir, lambda _d, tbls: tbls["market_bars"].pop("role", None))
    rec_bad = _write_record(tmp_path / "rec_no_role", env, snap_sha=new_sha)
    res_bad = _imp(rec_bad, env, snapshot_manifest=bad_snap_dir, execution_dir=tmp_path / "imp_no_role")
    assert not res_bad.ok and res_bad.failed_check_id == ImportCheckId.PROVENANCE_MISMATCH.value


def test_nere3173_c3_mark_price_mtm_liquidation_and_missing_mark_fail_closed(tmp_path: Path) -> None:
    """NERE-3173 C3 (mark): mark_price MTM reconciles against mark_and_index_bars; missing mark or spurious liq fails closed."""
    env = _build_env(tmp_path, roll_gap=0.0)
    opens, closes = env["opens"], env["closes"]
    # Mark close intentionally diverges from trade close (3000/3020/3040) -> mark is (3010/3050/3070)
    mark_full = pd.DataFrame([
        {"instrument_id": "RB2505.SHFE", "timestamp_utc": opens[_S0], "end_utc": closes[_S0], "open": 3000.0, "high": 3020.0, "low": 2990.0, "close": 3010.0},
        {"instrument_id": "RB2505.SHFE", "timestamp_utc": opens[_S1], "end_utc": closes[_S1], "open": 3015.0, "high": 3060.0, "low": 3010.0, "close": 3050.0},
        {"instrument_id": "RB2510.SHFE", "timestamp_utc": opens[_S1], "end_utc": closes[_S1], "open": 3015.0, "high": 3060.0, "low": 3010.0, "close": 3050.0},
        {"instrument_id": "RB2510.SHFE", "timestamp_utc": opens[_S2], "end_utc": closes[_S2], "open": 3050.0, "high": 3080.0, "low": 3040.0, "close": 3070.0},
    ])
    snap_mark = export_backtest_snapshot(
        env["signal_dir"], tmp_path / "snap_mark", slot=env["slot"], data_bindings=env["bindings"],
        aux_tables={"mark_and_index_bars": mark_full},
    )
    qty, mult = 2.0, 10.0
    fills = pa.Table.from_pylist([
        {"fill_id": "f1", "timestamp_utc": opens[_S0], "instrument_id": "RB2505.SHFE", "side": "BUY", "qty": qty, "price": 3000.0, "multiplier": mult, "fee": 0.0, "leg_id": None, "spread_group_id": None},
        {"fill_id": "f2", "timestamp_utc": opens[_S1], "instrument_id": "RB2505.SHFE", "side": "SELL", "qty": qty, "price": 3020.0, "multiplier": mult, "fee": 0.0, "leg_id": None, "spread_group_id": None},
        {"fill_id": "f3", "timestamp_utc": opens[_S1], "instrument_id": "RB2510.SHFE", "side": "BUY", "qty": qty, "price": 3020.0, "multiplier": mult, "fee": 0.0, "leg_id": None, "spread_group_id": None},
    ], schema=TABLE_SCHEMAS["fills"])
    pos = pa.Table.from_pylist([
        {"session_date": _S0, "instrument_id": "RB2505.SHFE", "qty": qty},
        {"session_date": _S1, "instrument_id": "RB2505.SHFE", "qty": 0.0},
        {"session_date": _S1, "instrument_id": "RB2510.SHFE", "qty": qty},
        {"session_date": _S2, "instrument_id": "RB2510.SHFE", "qty": qty},
    ], schema=TABLE_SCHEMAS["daily_positions"])
    # Mark PnL: S0: +2*(3010-3000)*10=+200; S1: held +2*(3050-3010)*10 -2*(3050-3020)*10 +2*(3050-3020)*10 = +800; S2: +2*(3070-3050)*10 = +400
    p0, p1, p2 = 200.0, 800.0, 400.0
    eq = pa.table({"timestamp_utc": [closes[_S0], closes[_S1], closes[_S2]], "session_date": [_S0, _S1, _S2], "equity": [_CAP + p0, _CAP + p0 + p1, _CAP + p0 + p1 + p2], "pnl": [p0, p1, p2]}, schema=TABLE_SCHEMAS["equity"])
    costs = pa.table({"session_date": [_S0, _S1, _S2], "commission": [0.0, 0.0, 0.0], "slippage": [0.0, 0.0, 0.0], "other": [0.0, 0.0, 0.0]}, schema=TABLE_SCHEMAS["costs"])
    rec_mark = write_execution_record(
        tmp_path / "rec_mark", fills=fills, daily_positions=pos, equity=eq, costs=costs,
        bundle_hash=env["bundle_hash"], signal_file_sha256=env["signal_sha"],
        snapshot_manifest_sha256=snap_mark.manifest_sha256, backend_id=BackendId.NAUTILUS, backend_version="1.231.0", backend_config_sha256=_CFG_SHA,
    )
    res_ok = _imp(rec_mark, env, snapshot_manifest=snap_mark, valuation_price_source="mark_price", execution_dir=tmp_path / "imp_mark_ok")
    assert res_ok.ok, res_ok.error

    # C3 ①a: Missing mark_and_index_bars on held session S2 (even though trade close exists) -> fail-closed!
    mark_missing_s2 = mark_full.loc[mark_full["timestamp_utc"] != opens[_S2]].copy()
    snap_miss = export_backtest_snapshot(
        env["signal_dir"], tmp_path / "snap_mark_miss", slot=env["slot"], data_bindings=env["bindings"],
        aux_tables={"mark_and_index_bars": mark_missing_s2},
    )
    rec_miss = write_execution_record(
        tmp_path / "rec_mark_miss", fills=fills, daily_positions=pos, equity=eq, costs=costs,
        bundle_hash=env["bundle_hash"], signal_file_sha256=env["signal_sha"],
        snapshot_manifest_sha256=snap_miss.manifest_sha256, backend_id=BackendId.NAUTILUS, backend_version="1.231.0", backend_config_sha256=_CFG_SHA,
    )
    res_miss = _imp(rec_miss, env, snapshot_manifest=snap_miss, valuation_price_source="mark_price", execution_dir=tmp_path / "imp_mark_miss")
    assert not res_miss.ok and res_miss.failed_check_id == ImportCheckId.EQUITY_MISMATCH.value

    # C3 ①b: Snapshot without mark_and_index_bars table at all -> fail-closed!
    rec_no_tbl = _write_record(tmp_path / "rec_no_mark_tbl", env)
    res_no_tbl = _imp(rec_no_tbl, env, valuation_price_source="mark_price", execution_dir=tmp_path / "imp_no_mark_tbl")
    assert not res_no_tbl.ok and res_no_tbl.failed_check_id == ImportCheckId.EQUITY_MISMATCH.value

    # C3 ①c: Liquidation unsupported by mark_and_index_bars MMR breach -> fail-closed!
    liq_fills = pa.Table.from_pylist([
        {"fill_id": "f1", "timestamp_utc": opens[_S0], "instrument_id": "RB2505.SHFE", "side": "BUY", "qty": qty, "price": 3000.0, "multiplier": mult, "fee": 0.0, "leg_id": None, "spread_group_id": None},
        {"fill_id": "liq-close-1", "timestamp_utc": closes[_S0], "instrument_id": "RB2505.SHFE", "side": "SELL", "qty": qty, "price": 3000.0, "multiplier": mult, "fee": 0.0, "leg_id": None, "spread_group_id": None, "fill_kind": "liquidation_close"},
    ], schema=TABLE_SCHEMAS["fills"])
    liq_pos = pa.Table.from_pylist([{"session_date": _S0, "instrument_id": "RB2505.SHFE", "qty": 0.0}], schema=TABLE_SCHEMAS["daily_positions"])
    liq_eq = pa.table({"timestamp_utc": [closes[_S0], closes[_S1], closes[_S2]], "session_date": [_S0, _S1, _S2], "equity": [_CAP, _CAP, _CAP], "pnl": [0.0, 0.0, 0.0]}, schema=TABLE_SCHEMAS["equity"])
    rec_bogus_liq = write_execution_record(
        tmp_path / "rec_bogus_liq", fills=liq_fills, daily_positions=liq_pos, equity=liq_eq, costs=costs,
        bundle_hash=env["bundle_hash"], signal_file_sha256=env["signal_sha"],
        snapshot_manifest_sha256=snap_mark.manifest_sha256, backend_id=BackendId.NAUTILUS, backend_version="1.231.0", backend_config_sha256=_CFG_SHA,
    )
    res_bogus = _imp(
        rec_bogus_liq, env, snapshot_manifest=snap_mark, valuation_price_source="mark_price",
        allow_close_liquidation=True, maintenance_margin_rates={"RB2505.SHFE": 0.05}, execution_dir=tmp_path / "imp_bogus_liq",
    )
    assert not res_bogus.ok and res_bogus.failed_check_id == ImportCheckId.EQUITY_MISMATCH.value


@pytest.mark.parametrize("case", [
    "valid_long_sweep", "valid_wide_sweep",
    "above_swept_ask", "below_best_ask", "qty_exceeds_depth",
    "out_of_order_ts", "missing_sequence_gap", "missing_l2_table",
])
def test_nere3173_c3_l2_orderbook_sweep_and_ordering_fail_closed(tmp_path: Path, case: str) -> None:
    """NERE-3173 C3 (L2): valid multi-level L2 sweeps pass; out-of-envelope prices, insufficient depth, reversed ts, or seq gap fail closed."""
    env = _build_env(tmp_path, roll_gap=0.0)
    opens, closes = env["opens"], env["closes"]
    t0_ms = opens[_S0] + pd.Timedelta(milliseconds=125)
    t1_ms = opens[_S0] + pd.Timedelta(milliseconds=375)
    l2_long = pd.DataFrame([
        {"instrument_id": "RB2505.SHFE", "timestamp_utc": t0_ms, "sequence": 1, "side": "bid", "level": 0, "price": 2999.0, "size": 2.0},
        {"instrument_id": "RB2505.SHFE", "timestamp_utc": t0_ms, "sequence": 1, "side": "ask", "level": 0, "price": 3000.0, "size": 1.0},
        {"instrument_id": "RB2505.SHFE", "timestamp_utc": t0_ms, "sequence": 1, "side": "ask", "level": 1, "price": 3002.0, "size": 2.0},
        {"instrument_id": "RB2505.SHFE", "timestamp_utc": t0_ms, "sequence": 1, "side": "ask", "level": 2, "price": 3050.0, "size": 5.0},
        {"instrument_id": "RB2505.SHFE", "timestamp_utc": t1_ms, "sequence": 2, "side": "bid", "level": 0, "price": 3001.0, "size": 3.0},
        {"instrument_id": "RB2505.SHFE", "timestamp_utc": t1_ms, "sequence": 2, "side": "ask", "level": 0, "price": 3003.0, "size": 3.0},
    ])
    l2_wide = pd.DataFrame([
        {"instrument_id": "RB2505.SHFE", "timestamp_utc": t0_ms, "sequence": 1, "bid_prices": [2999.0], "bid_sizes": [2.0], "ask_prices": [3000.0, 3002.0, 3050.0], "ask_sizes": [1.0, 2.0, 5.0]},
        {"instrument_id": "RB2505.SHFE", "timestamp_utc": t1_ms, "sequence": 2, "bid_prices": [3001.0], "bid_sizes": [3.0], "ask_prices": [3003.0], "ask_sizes": [3.0]},
    ])
    if case == "missing_l2_table":
        snap_dir, snap_sha = env["snap"].snapshot_dir, env["snap"].manifest_sha256
    else:
        src_l2 = l2_wide if case == "valid_wide_sweep" else l2_long.copy()
        snap_l2 = export_backtest_snapshot(
            env["signal_dir"], tmp_path / f"snap_{case}", slot=env["slot"], data_bindings=env["bindings"],
            aux_tables={"orderbook_l2": src_l2},
        )
        snap_dir, snap_sha = snap_l2.snapshot_dir, snap_l2.manifest_sha256
        if case == "missing_sequence_gap":
            def _gap_seq(sdir: Path, tbls: dict[str, Any]) -> None:
                p = sdir / tbls["orderbook_l2"]["relpath"]
                df_gap = pq.read_table(p).to_pandas()
                df_gap.loc[df_gap["sequence"] == 2, "sequence"] = 3
                pq.write_table(pa.Table.from_pandas(df_gap, preserve_index=False), p)
            snap_sha = _rewrite_snapshot_manifest(snap_dir, _gap_seq)
        elif case == "out_of_order_ts":
            def _reverse_l2(sdir: Path, tbls: dict[str, Any]) -> None:
                p = sdir / tbls["orderbook_l2"]["relpath"]
                df_rev = pq.read_table(p).to_pandas().iloc[::-1].reset_index(drop=True)
                pq.write_table(pa.Table.from_pandas(df_rev, preserve_index=False), p)
            snap_sha = _rewrite_snapshot_manifest(snap_dir, _reverse_l2)

    fill_px = 3001.0  # BUY qty=2.0 sweeps 1.0@3000 + 1.0@3002 -> envelope [3000, 3002], vwap=3001
    fill_qty = 2.0
    if case == "above_swept_ask":
        fill_px = 3005.0  # exceeds level-1 ask 3002 (even though level-2 3050 exists!)
    elif case == "below_best_ask":
        fill_px = 2999.5
    elif case == "qty_exceeds_depth":
        fill_qty = 10.0  # total ask depth is 8.0

    mult = 10.0
    fills = pa.Table.from_pylist([
        {"fill_id": "f_l2", "timestamp_utc": t0_ms, "instrument_id": "RB2505.SHFE", "side": "BUY", "qty": fill_qty, "price": fill_px, "multiplier": mult, "fee": 0.0, "leg_id": None, "spread_group_id": None},
    ], schema=TABLE_SCHEMAS["fills"])
    pos = pa.Table.from_pylist([{"session_date": s, "instrument_id": "RB2505.SHFE", "qty": fill_qty} for s in (_S0, _S1, _S2)], schema=TABLE_SCHEMAS["daily_positions"])
    p0 = fill_qty * (3000.0 - fill_px) * mult
    p1 = fill_qty * (3020.0 - 3000.0) * mult
    p2 = fill_qty * (3030.0 - 3020.0) * mult
    eq = pa.table({"timestamp_utc": [closes[_S0], closes[_S1], closes[_S2]], "session_date": [_S0, _S1, _S2], "equity": [_CAP + p0, _CAP + p0 + p1, _CAP + p0 + p1 + p2], "pnl": [p0, p1, p2]}, schema=TABLE_SCHEMAS["equity"])
    costs = pa.table({"session_date": [_S0, _S1, _S2], "commission": [0.0, 0.0, 0.0], "slippage": [0.0, 0.0, 0.0], "other": [0.0, 0.0, 0.0]}, schema=TABLE_SCHEMAS["costs"])
    rec = write_execution_record(
        tmp_path / f"rec_{case}", fills=fills, daily_positions=pos, equity=eq, costs=costs,
        bundle_hash=env["bundle_hash"], signal_file_sha256=env["signal_sha"],
        snapshot_manifest_sha256=snap_sha, backend_id=BackendId.NAUTILUS, backend_version="1.231.0", backend_config_sha256=_CFG_SHA,
    )
    res = _imp(rec, env, snapshot_manifest=snap_dir, fill_model="l2_orderbook", execution_dir=tmp_path / f"imp_{case}")
    if case in ("valid_long_sweep", "valid_wide_sweep"):
        assert res.ok, res.error
    else:
        assert not res.ok and res.failed_check_id == ImportCheckId.FILL_OUTSIDE_BAR_RANGE.value


def test_nere3173_r1_p0_1_mark_liquidation_rejects_unfinished_bar_and_accepts_breached_bar() -> None:
    """NERE-3173 R1 P0-1 & P0-2 positive: unfinished mark bar [2, 20] fails closed; completed breached bar [2, 3] passes."""
    from tools.backtest_backends.importer import _CheckFailed, _check_mark_liquidations

    s, cid = "2026-03-10", "SYN"
    opening = dict(instrument_id=cid, ts_ns=1, session_date=s, fill_id="open", fill_kind="regular", signed_qty=10.0, price=100.0, multiplier=1.0, fee=0.0)
    closing = dict(opening, ts_ns=10, fill_id="liq-1", fill_kind="liquidation_open", signed_qty=-10.0)
    unfinished = _BarRow(cid, 2, 20, s, 1.0, 100.0, 100.0)
    with pytest.raises(_CheckFailed) as exc_info:
        _check_mark_liquidations(
            [opening, closing], {}, {}, {}, {}, {cid: [unfinished]},
            expected_sessions=[s], initial_capital=500.0, multipliers={cid: 1.0},
            maintenance_margin_rates={cid: 0.05}, equity_atol=1e-8, qty_eps=1e-9,
        )
    assert exc_info.value.check_id is ImportCheckId.EQUITY_MISMATCH

    # Completed mark bar [2, 3] with low=52.0 -> adverse_eq = 500 + 10*(52-100) = 20 < maint_req = 10*52*0.05 = 26 -> PASS
    breached = _BarRow(cid, 2, 3, s, 52.0, 100.0, 55.0)
    _check_mark_liquidations(
        [opening, closing], {}, {}, {}, {}, {cid: [breached]},
        expected_sessions=[s], initial_capital=500.0, multipliers={cid: 1.0},
        maintenance_margin_rates={cid: 0.05}, equity_atol=1e-8, qty_eps=1e-9,
    )


@pytest.mark.parametrize("rates", [None, {"OTHER": 0.05}, {"SYN": float("inf")}, {"SYN": 0.0}, {"SYN": 1.5}])
def test_nere3173_r1_p0_2_liquidation_requires_valid_mmr_and_position(rates: dict[str, float] | None) -> None:
    """NERE-3173 R1 P0-2: liquidation verification fails closed on missing/incomplete/non-finite MMR, empty pos, or missing inst_id."""
    from tools.backtest_backends.importer import _CheckFailed, _check_mark_liquidations

    s, cid = "2026-03-10", "SYN"
    opening = dict(instrument_id=cid, ts_ns=1, session_date=s, fill_id="open", fill_kind="regular", signed_qty=10.0, price=100.0, multiplier=1.0, fee=0.0)
    closing = dict(opening, ts_ns=10, fill_id="liq-1", fill_kind="liquidation_open", signed_qty=-10.0)
    mark = _BarRow(cid, 2, 3, s, 100.0, 100.0, 100.0)
    with pytest.raises(_CheckFailed):
        _check_mark_liquidations(
            [opening, closing], {}, {}, {}, {}, {cid: [mark]},
            expected_sessions=[s], initial_capital=500.0, multipliers={cid: 1.0},
            maintenance_margin_rates=rates, equity_atol=1e-8, qty_eps=1e-9,
        )
    # Liquidation cashflow missing instrument_id also fails closed
    with pytest.raises(_CheckFailed):
        _check_mark_liquidations(
            [], {s: [{"cashflow_id": "cf1", "ts_ns": 10, "session_date": s, "instrument_id": None, "kind": "liquidation", "base_amount": -10.0}]},
            {}, {}, {}, {cid: [mark]}, expected_sessions=[s], initial_capital=500.0, multipliers={cid: 1.0},
            maintenance_margin_rates={cid: 0.05}, equity_atol=1e-8, qty_eps=1e-9,
        )


@pytest.mark.parametrize("fill_id", ["regular", "liq-close-1"])
def test_nere3173_r1_p1_2_l2_midnight_and_close_liquidation_policy(fill_id: str) -> None:
    """NERE-3173 R1 P1-2: L2 regular fill at 00:00Z belongs to half-open new day; liq-close enforces policy and open position."""
    from tools.backtest_backends.importer import _CheckFailed, _L2BookSnapshot, _check_fills_in_bars

    ts = pd.Timestamp("2026-03-11T00:00:00Z")
    t, day = ts.value, pd.Timedelta(days=1).value
    record = SimpleNamespace(fills=pa.Table.from_pylist([dict(
        fill_id=fill_id, timestamp_utc=ts, instrument_id="SYN", side="BUY",
        qty=1.0, price=100.0, multiplier=1.0, fee=0.0,
        fill_kind="liquidation_close" if fill_id.startswith("liq-") else "regular",
    )], schema=TABLE_SCHEMAS["fills"]))
    sessions = {"2026-03-10": [(t - day, t)], "2026-03-11": [(t, t + day)]}
    opts = dict(fill_model="l2_orderbook", price_eps=1e-8, l2_books={"SYN": [_L2BookSnapshot(t, 1, (), ((100.0, 1.0),))]})
    if fill_id.startswith("liq-"):
        with pytest.raises(_CheckFailed):
            _check_fills_in_bars(record, {}, {}, sessions, **opts)
    else:
        fills, _ = _check_fills_in_bars(record, {}, {}, sessions, **opts)
        assert fills[0]["session_date"] == "2026-03-11"


def test_nere3173_r1_p1_3_mark_mtm_rejects_roll_fallback_and_mismatched_session_label(tmp_path: Path) -> None:
    """NERE-3173 R1 P1-3: mark MTM refuses roll_close_fallback on missing mark day and rejects spoofed mark session_date."""
    from tools.backtest_backends.importer import _CheckFailed, _build_mark_bar_index, _check_equity_mtm

    s0, s1, cid = "2026-03-10", "2026-03-11", "SYN"
    equity = pa.Table.from_pylist(
        [dict(session_date=s, timestamp_utc=pd.Timestamp(s, tz="UTC"), equity=500.0, pnl=0.0) for s in (s0, s1)],
        schema=TABLE_SCHEMAS["equity"],
    )
    record = SimpleNamespace(equity=equity, costs=TABLE_SCHEMAS["costs"].empty_table())
    fill = dict(instrument_id=cid, price=100.0, multiplier=1.0, fee=0.0)
    fills = [dict(fill, session_date=s0, signed_qty=1.0), dict(fill, session_date=s1, signed_qty=-1.0, roll_close_fallback=True)]
    with pytest.raises(_CheckFailed):
        _check_equity_mtm(
            record, fills, {s0: {cid: 1.0}}, {(cid, s0): _BarRow(cid, 0, 1, s0, 100.0, 100.0, 100.0)}, {},
            expected_sessions=[s0, s1], multipliers={cid: 1.0}, initial_capital=500.0,
            equity_atol=1e-8, equity_rtol=1e-8, qty_eps=1e-9, price_source_label="mark price",
        )

    # Spoofed mark session_date ('2026-03-10' for 2026-03-11T00:00:00Z under UTC_24X7) fails closed
    cal = SessionCalendar("UTC_24X7", "2026-03-09", "2026-03-12")
    pq.write_table(
        pa.Table.from_pylist([dict(instrument_id=cid, timestamp_utc=pd.Timestamp("2026-03-11T00:00:00Z"), session_date="2026-03-10", mark_close=100.0)]),
        tmp_path / "mark.parquet",
    )
    with pytest.raises(_CheckFailed) as exc_info:
        _build_mark_bar_index({"mark_and_index_bars": [("mark", {"relpath": "mark.parquet"})]}, tmp_path, cal=cal, view="ETH")
    assert exc_info.value.check_id is ImportCheckId.EQUITY_MISMATCH


def test_nere3173_r1_p1_6_l2_scalar_depth_is_rejected_as_domain_error(tmp_path: Path) -> None:
    """NERE-3173 R1 P1-6: malformed scalar ask_sizes raises _CheckFailed(FILL_OUTSIDE_BAR_RANGE), never bare TypeError."""
    from tools.backtest_backends.importer import _CheckFailed, _load_orderbook_l2

    pq.write_table(
        pa.Table.from_pylist([dict(
            instrument_id="SYN", timestamp_utc=pd.Timestamp("2026-03-10T00:00:00Z"), sequence=1,
            bid_prices=[99.0], bid_sizes=[1.0], ask_prices=[100.0], ask_sizes=1.0,
        )]),
        tmp_path / "book.parquet",
    )
    with pytest.raises(_CheckFailed) as rejected:
        _load_orderbook_l2({"orderbook_l2": [("book", {"relpath": "book.parquet"})]}, tmp_path)
    assert rejected.value.check_id is ImportCheckId.FILL_OUTSIDE_BAR_RANGE


def test_nere3173_r2_p0_1_mark_ohlc_without_completion_cannot_attest_liquidation(tmp_path: Path) -> None:
    """NERE-3173 R2 P0-1A: OHLC mark_and_index_bars without end_utc fail closed; point-only mark_close remains allowed."""
    from tools.backtest_backends.importer import _CheckFailed, _build_mark_bar_index, _check_mark_liquidations

    day, cid = "2026-03-10", "SYN"
    t = pd.Timestamp(day, tz="UTC").value
    cal = SessionCalendar("UTC_24X7", day, "2026-03-12")
    pq.write_table(pa.Table.from_pylist([dict(
        instrument_id=cid, timestamp_utc=pd.Timestamp(t + 2, tz="UTC"),
        open=100.0, low=1.0, high=100.0, close=100.0,
    )]), tmp_path / "mark_ohlc.parquet")
    opening = dict(instrument_id=cid, ts_ns=t + 1, session_date=day, fill_id="open", fill_kind="regular",
                   signed_qty=10.0, price=100.0, multiplier=1.0, fee=0.0)
    closing = dict(opening, ts_ns=t + 10, fill_id="liq-1", fill_kind="liquidation_open", signed_qty=-10.0)
    with pytest.raises(_CheckFailed) as err:
        _, marks = _build_mark_bar_index({"mark_and_index_bars": [("mark", {"relpath": "mark_ohlc.parquet"})]}, tmp_path, cal=cal, view="ETH")
        _check_mark_liquidations(
            [opening, closing], {}, {}, {}, {}, marks,
            expected_sessions=[day], initial_capital=500.0, multipliers={cid: 1.0},
            maintenance_margin_rates={cid: 0.05}, equity_atol=1e-8, qty_eps=1e-9,
        )
    assert err.value.check_id is ImportCheckId.EQUITY_MISMATCH

    # Pure instantaneous point mark (no OHLC range cols) without end_utc is still accepted
    pq.write_table(pa.Table.from_pandas(pd.DataFrame([dict(
        instrument_id=cid, timestamp_utc=pd.Timestamp(t + 2, tz="UTC"), mark_close=52.0,
    )]), preserve_index=False), tmp_path / "mark_pt.parquet")
    _, pt_marks = _build_mark_bar_index({"mark_and_index_bars": [("mark", {"relpath": "mark_pt.parquet"})]}, tmp_path, cal=cal, view="ETH")
    assert pt_marks[cid][0].end_ns == t + 2


def test_nere3173_r2_p0_1_mtm_liquidation_and_i5_share_causal_prior_mark() -> None:
    """NERE-3173 R2 P0-1B: _check_equity_mtm records causal EOD mark (52 vs late 100); liquidation and I5 reuse it; missing fails closed."""
    from tools.backtest_backends.importer import _CheckFailed, _check_equity_mtm, _check_mark_liquidations

    s0, s1, cid = "2026-03-10", "2026-03-11", "SYN"
    t0 = pd.Timestamp("2026-03-10T00:00:00Z").value
    t1 = pd.Timestamp("2026-03-11T00:00:00Z").value
    used = _BarRow(cid, t0 + 2, t0 + 3, s0, 52.0, 52.0, 52.0)
    late = _BarRow(cid, t0 + 5, t0 + 6, s0, 100.0, 100.0, 100.0)
    current = _BarRow(cid, t1 + 8, t1 + 9, s1, 100.0, 100.0, 100.0)
    opening = dict(instrument_id=cid, ts_ns=t0 + 1, session_date=s0, fill_id="open", fill_kind="regular",
                   signed_qty=10.0, price=100.0, multiplier=1.0, fee=0.0)
    closing = dict(instrument_id=cid, ts_ns=t1 + 10, session_date=s1, fill_id="liq-1", fill_kind="liquidation_open",
                   signed_qty=-10.0, price=100.0, multiplier=1.0, fee=0.0)
    eq_tbl = pa.Table.from_pylist([
        dict(session_date=s0, timestamp_utc=pd.Timestamp(t0 + 4, tz="UTC"), equity=20.0, pnl=-480.0),
        dict(session_date=s1, timestamp_utc=pd.Timestamp(t1 + 12, tz="UTC"), equity=500.0, pnl=480.0),
    ], schema=TABLE_SCHEMAS["equity"])
    rec = SimpleNamespace(equity=eq_tbl, costs=TABLE_SCHEMAS["costs"].empty_table())
    used_mtm: dict[tuple[str, str], _BarRow] = {}
    eod_eq, costs_other, _ = _check_equity_mtm(
        rec, [opening, closing], {s0: {cid: 10.0}, s1: {cid: 0.0}},
        {(cid, s0): late, (cid, s1): current}, {},
        expected_sessions=[s0, s1], multipliers={cid: 1.0}, initial_capital=500.0,
        equity_atol=1e-8, equity_rtol=1e-8, qty_eps=1e-9,
        price_source_label="mark price", mark_by_inst={cid: [used, late, current]},
        used_bars_out=used_mtm,
    )
    assert used_mtm[(cid, s0)] == used
    # Using the causal MTM bar (52.0), s1 adverse equity is 20 + 10*(100-52) = 500 >= maint_req(50) -> reject spurious liq!
    with pytest.raises(_CheckFailed) as err_liq:
        _check_mark_liquidations(
            [opening, closing], {}, {s0: {cid: 10.0}, s1: {cid: 0.0}}, eod_eq, used_mtm,
            {cid: [used, late, current]}, expected_sessions=[s0, s1], initial_capital=500.0,
            multipliers={cid: 1.0}, maintenance_margin_rates={cid: 0.05}, equity_atol=1e-8, qty_eps=1e-9,
        )
    assert err_liq.value.check_id is ImportCheckId.EQUITY_MISMATCH
    # Missing prior mark bar in map fails closed with EQUITY_MISMATCH (never KeyError or silent 0.0)
    with pytest.raises(_CheckFailed) as err_miss:
        _check_mark_liquidations(
            [closing], {}, {s0: {cid: 10.0}}, eod_eq, {},
            {cid: [used, late, current]}, expected_sessions=[s0, s1], initial_capital=500.0,
            multipliers={cid: 1.0}, maintenance_margin_rates={cid: 0.05}, equity_atol=1e-8, qty_eps=1e-9,
        )
    assert err_miss.value.check_id is ImportCheckId.EQUITY_MISMATCH
    # I5 also reuses used_mtm (52.0): at t1+8 with open=100, eq = 20 + 10*(100-52) = 500 -> actual_weight = 10*100/500 = 2.0
    sig = pd.DataFrame([dict(timestamp_utc=pd.Timestamp(t1 + 8, tz="UTC"), session_id=s1, instrument_id=cid, target_weight=2.0)])
    bar_s1 = _BarRow(cid, t1 + 8, t1 + 9, s1, 100.0, 100.0, 100.0, 100.0)
    dev_df, _ = _reconcile_i5(
        sig, {s0: {cid: 10.0}, s1: {cid: 10.0}}, eod_eq, used_mtm,
        exact_bars={(cid, t1 + 8): bar_s1}, bars_by_inst={cid: [bar_s1]}, matched_fills=[],
        sess_segs={}, costs_other=costs_other, expected_sessions=[s0, s1], initial_capital=500.0,
        multipliers={cid: 1.0}, weight_tolerance=1e-6, qty_eps=1e-9,
    )
    assert float(dev_df["equity"].iloc[0]) == pytest.approx(500.0)
    assert float(dev_df["actual_weight"].iloc[0]) == pytest.approx(2.0)


def test_nere3173_r2_p1_2_l2_midnight_outside_window_is_rejected() -> None:
    """NERE-3173 R2 P1-2: regular L2 fill at 00:00Z is rejected when the next session is outside the window."""
    from tools.backtest_backends.importer import _CheckFailed, _L2BookSnapshot, _check_fills_in_bars

    ts = pd.Timestamp("2026-03-11T00:00:00Z")
    t, day = ts.value, pd.Timedelta(days=1).value
    rec = SimpleNamespace(fills=pa.Table.from_pylist([dict(
        fill_id="regular", timestamp_utc=ts, instrument_id="SYN", side="BUY",
        qty=1.0, price=100.0, multiplier=1.0, fee=0.0,
    )], schema=TABLE_SCHEMAS["fills"]))
    with pytest.raises(_CheckFailed) as err:
        _check_fills_in_bars(
            rec, {}, {}, {"2026-03-10": [(t - day, t)]},
            fill_model="l2_orderbook", price_eps=1e-8,
            l2_books={"SYN": [_L2BookSnapshot(t - 1, 1, (), ((100.0, 1.0),))]},
        )
    assert err.value.check_id is ImportCheckId.FILL_OUTSIDE_BAR_RANGE


def _build_crypto_4h_env(
    tmp_path: Path,
    *,
    days: tuple[str, ...] = ("2026-03-10",),
    instruments: tuple[str, ...] = ("BTCUSDT.BINANCE",),
    bar_overrides: dict[tuple[str, str], dict[str, float]] | None = None,
    mark_overrides: dict[tuple[str, str], dict[str, float]] | None = None,
    signal_rows: list[dict[str, Any]] | None = None,
    funding_df: pd.DataFrame | None = None,
    l2_df: pd.DataFrame | None = None,
    l2_in_db: bool = False,
) -> dict[str, Any]:
    """Minimal UTC_24X7 4h synthetic environment for NERE-3180 C2-C5 importer tests."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    prof = MarketDbProfile(
        schema_version=1, db_id="crypto_p3c0", market_domain="custom:crypto_perp",
        allowed_slot_providers=("duckdb_table",), asset_classes=("crypto",), exchanges=("BINANCE", "OKX"),
        exchange_aliases={}, timezone="UTC", calendar_id="UTC_24X7", calendar_source="exchange_schedule",
        calendar_coverage="2026-03-08..2026-03-14", instrument_id_pattern=r"^[A-Z0-9]+\.(BINANCE|OKX)$",
        currency="USDT", frequencies=("4h",), session_views=("ETH",), default_execution_profile="crypto_perp",
        market_rules={"st_filter": False, "price_limit": False, "t_plus": 0}, created_at_utc="2026-03-08T00:00:00Z",
    )
    cal = SessionCalendar("UTC_24X7", "2026-03-08", "2026-03-14")
    slot = SimpleNamespace(
        slot_id="crypto_perp_4h", slot_config_hash="a" * 64, adjustment_policy="none",
        calendar=cal, bar_feed=SimpleNamespace(view="ETH", frequency=None), market_db_profile=prof,
    )
    bar_rows, mark_rows = [], []
    for d in days:
        for hr in (0, 4, 8, 12, 16, 20):
            ts_str = f"{d}T{hr:02d}:00:00Z"
            ts = pd.Timestamp(ts_str)
            end_ts = ts + pd.Timedelta(hours=4)
            for cid in instruments:
                b = {"instrument_id": cid, "timestamp_utc": ts, "frequency": "4h", "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 1000.0}
                if bar_overrides and (cid, ts_str) in bar_overrides:
                    b.update(bar_overrides[(cid, ts_str)])
                bar_rows.append(b)
                m = {"instrument_id": cid, "timestamp_utc": ts, "end_utc": end_ts, "mark_open": 100.0, "mark_high": 100.0, "mark_low": 100.0, "mark_close": 100.0}
                if mark_overrides and (cid, ts_str) in mark_overrides:
                    m.update(mark_overrides[(cid, ts_str)])
                mark_rows.append(m)
    db_path = tmp_path / "crypto.duckdb"
    init_market_db(db_path, prof)
    with duckdb.connect(str(db_path)) as conn:
        conn.register("b_src", pd.DataFrame(bar_rows))
        conn.execute("CREATE TABLE market_bars AS SELECT * FROM b_src")
        register_entry(conn, CatalogEntry("4h", "market_bars", calendar_hash=cal.calendar_hash))
        if l2_in_db and l2_df is not None:
            conn.register("l2_src", l2_df)
            conn.execute("CREATE TABLE orderbook_l2 AS SELECT * FROM l2_src")
    bdir, bundle = _write_bundle(tmp_path, slot, frequency="4h")
    sdir = tmp_path / "signal_pack"
    sigs = signal_rows or [{"timestamp_utc": f"{days[0]}T00:00:00Z", "session_id": days[0], "instrument_id": instruments[0], "target_weight": 0.1}]
    SignalExportTarget().export(bdir, sdir, target_positions=sigs, market_db=db_path, slot=slot)
    sig_sha = sha256_file(sdir / "target_positions.parquet")
    aux: dict[str, Any] = {"mark_and_index_bars": pd.DataFrame(mark_rows)}
    if funding_df is not None:
        aux["funding_rates"] = funding_df
    if l2_df is not None:
        aux["orderbook_l2"] = "orderbook_l2" if l2_in_db else l2_df
    bindings = {"market_dbs": {prof.db_id: str(db_path)}}
    snap = export_backtest_snapshot(
        sdir, tmp_path / "snap_exec", slot=slot, data_bindings=bindings,
        start_date=days[0], end_date=days[-1], aux_tables=aux,
    )
    return {
        "prof": prof, "slot": slot, "cal": cal, "db_path": db_path, "bindings": bindings,
        "bundle": bundle, "signal_dir": sdir, "signal_sha": sig_sha, "snap": snap,
    }


@pytest.mark.parametrize("via_db", [True, False])
def test_nere3180_c2_bounded_l2_stream_avail_clock_and_depth(tmp_path: Path, via_db: bool) -> None:
    """NERE-3180 C2 (I1 · R2 P1-2): O(#instruments) L2OrderbookStream enforces avail_ns visibility, single-consume depth, and fail-closed unsorted input."""
    from tools.backtest_backends.importer import L2OrderbookStream, _CheckFailed

    day = "2026-03-10"
    t0 = pd.Timestamp(f"{day}T00:00:00Z")
    insts = ("BTCUSDT.BINANCE", "ETHUSDT.BINANCE")
    rows = []
    for k in range(1, 111):  # 220 delayed frames across 2 instruments
        ts_a = t0 + pd.Timedelta(seconds=k)
        rows.append({"instrument_id": insts[0], "timestamp_utc": ts_a, "available_at_utc": ts_a + pd.Timedelta(hours=1), "sequence": k, "bid_prices": [99.0, 98.0], "bid_sizes": [2.0, 5.0], "ask_prices": [100.0, 102.0], "ask_sizes": [1.0, 3.0]})
        rows.append({"instrument_id": insts[1], "timestamp_utc": ts_a, "available_at_utc": ts_a + pd.Timedelta(minutes=30), "sequence": k, "bid_prices": [199.0], "bid_sizes": [2.0], "ask_prices": [200.0], "ask_sizes": [2.0]})
    env = _build_crypto_4h_env(
        tmp_path, days=(day,), instruments=insts,
        signal_rows=[{"timestamp_utc": f"{day}T00:00:00Z", "session_id": day, "instrument_id": c, "target_weight": 0.1} for c in insts],
        l2_df=pd.DataFrame(rows), l2_in_db=via_db,
    )
    l2_pq = env["snap"].snapshot_dir / env["snap"].manifest.tables["orderbook_l2"]["relpath"]
    stream = L2OrderbookStream(l2_pq, err_cls=importer_mod._l2_err)
    assert not hasattr(stream, "_deferred")
    # Before first available_at_utc (+30m for ETH, +60m for BTC): invisible!
    stream.advance_to(int((t0 + pd.Timedelta(minutes=10)).value))
    assert len(stream._latest) == 0 and len(stream._seen) == 0
    with pytest.raises(_CheckFailed):
        stream.sweep(insts[0], "BUY", 1.0)
    # At +30m+1s: ETH visible, BTC still invisible
    stream.advance_to(int((t0 + pd.Timedelta(minutes=30, seconds=1)).value))
    assert set(stream._latest) == {insts[1]}
    with pytest.raises(_CheckFailed):
        stream.sweep(insts[0], "BUY", 1.0)
    # At +60m+1s: BTC seq=1 visible; commit=False previews exact VWAP without consuming; commit=True consumes once
    stream.advance_to(int((t0 + pd.Timedelta(hours=1, seconds=1)).value))
    assert len(stream._latest) <= 2 and len(stream._seen) <= 2
    fq0, vwap0, _ = stream.sweep(insts[0], "BUY", 2.0, commit=False)
    assert fq0 == pytest.approx(2.0) and vwap0 == pytest.approx(101.0)
    fq1, vwap1, _ = stream.sweep(insts[0], "BUY", 2.0, commit=True)
    assert fq1 == pytest.approx(2.0) and vwap1 == pytest.approx(101.0)
    # Same sequence remaining ask depth is only 2.0 @ 102.0 (not 4.0)
    fq2, vwap2, _ = stream.sweep(insts[0], "BUY", 3.0, commit=True, allow_partial=False)
    assert fq2 == 0.0
    fq3, vwap3, _ = stream.sweep(insts[0], "BUY", 2.0, commit=True)
    assert fq3 == pytest.approx(2.0) and vwap3 == pytest.approx(102.0)
    # Advance through all remaining frames: memory remains O(#instruments)
    stream.advance_to(int((t0 + pd.Timedelta(hours=2)).value))
    stream.validate_remaining()
    assert len(stream._latest) == 2 and len(stream._seen) == 2

    # Unsorted external L2 Parquet (decreasing available_at_utc) fails closed without buffering
    bad_pq = tmp_path / "unsorted_avail.parquet"
    pq.write_table(pa.Table.from_pandas(pd.DataFrame([
        {"instrument_id": insts[0], "timestamp_utc": t0 + pd.Timedelta(seconds=1), "available_at_utc": t0 + pd.Timedelta(hours=2), "sequence": 1, "bid_prices": [99.0], "bid_sizes": [1.0], "ask_prices": [101.0], "ask_sizes": [1.0]},
        {"instrument_id": insts[1], "timestamp_utc": t0 + pd.Timedelta(seconds=2), "available_at_utc": t0 + pd.Timedelta(hours=1), "sequence": 1, "bid_prices": [99.0], "bid_sizes": [1.0], "ask_prices": [101.0], "ask_sizes": [1.0]},
    ]), preserve_index=False), bad_pq)
    bad_stream = L2OrderbookStream(bad_pq, err_cls=importer_mod._l2_err)
    with pytest.raises(_CheckFailed) as exc_info:
        bad_stream.validate_remaining()
    assert exc_info.value.check_id is ImportCheckId.FILL_OUTSIDE_BAR_RANGE


@pytest.mark.parametrize("case", ["bar_open_ok", "bar_open_tampered", "bar_close_ok", "bar_close_wrong_ts", "bar_close_tampered_px"])
def test_nere3180_c3_causal_bar_open_and_bar_close_clock(tmp_path: Path, case: str) -> None:
    """NERE-3180 C3 (I1/I5 · R2 P0-1): bar_open causal slippage outside [low, high] passes; bar_close validates end_utc and I5 post-fill qty."""
    day, cid = "2026-03-10", "BTCUSDT.BINANCE"
    is_open = case.startswith("bar_open")
    b_ovr = {(cid, f"{day}T00:00:00Z"): ({"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0} if is_open else {"open": 100.0, "high": 110.0, "low": 99.0, "close": 108.0})}
    env = _build_crypto_4h_env(
        tmp_path, days=(day,), instruments=(cid,), bar_overrides=b_ovr,
        signal_rows=[{"timestamp_utc": f"{day}T00:00:00Z", "session_id": day, "instrument_id": cid, "target_weight": 0.01 if is_open else 0.05}],
    )
    cap = 10_000.0
    if is_open:
        fill_ts = pd.Timestamp(f"{day}T00:00:00Z")
        fill_px = 105.0 if case == "bar_open_ok" else 106.0
        fill_qty = 1.0
    else:
        fill_ts = pd.Timestamp(f"{day}T00:00:00Z") if case == "bar_close_wrong_ts" else pd.Timestamp(f"{day}T04:00:00Z")
        fill_px = 107.0 if case == "bar_close_tampered_px" else 108.0
        fill_qty = 4.0
    pnl = fill_qty * (100.0 - fill_px)
    rec = write_execution_record(
        tmp_path / f"rec_{case}",
        fills=pa.Table.from_pylist([{"fill_id": "f-1", "timestamp_utc": fill_ts, "instrument_id": cid, "side": "BUY", "qty": fill_qty, "price": fill_px, "multiplier": 1.0, "fee": 0.0, "leg_id": None, "spread_group_id": None}], schema=TABLE_SCHEMAS["fills"]),
        daily_positions=pa.Table.from_pylist([{"session_date": day, "instrument_id": cid, "qty": fill_qty}], schema=TABLE_SCHEMAS["daily_positions"]),
        equity=pa.Table.from_pylist([{"timestamp_utc": pd.Timestamp("2026-03-11T00:00:00Z"), "session_date": day, "equity": cap + pnl, "pnl": pnl}], schema=TABLE_SCHEMAS["equity"]),
        costs=pa.Table.from_pylist([{"session_date": day, "commission": 0.0, "slippage": 0.0, "other": 0.0}], schema=TABLE_SCHEMAS["costs"]),
        bundle_hash=env["bundle"].bundle_hash, signal_file_sha256=env["signal_sha"],
        snapshot_manifest_sha256=env["snap"].manifest_sha256, backend_id=BackendId.NAUTILUS,
        backend_version="0.1.0", backend_config_sha256=_CFG_SHA,
    )
    imp = import_execution_record(
        rec, signal_pack=env["signal_dir"], snapshot_manifest=env["snap"], market_db=env["db_path"],
        data_bindings=env["bindings"], slot=env["slot"],
        options=ImportVerificationOptions(
            initial_capital=cap, valuation_price_source="mark_price",
            fill_model=("bar_open" if is_open else "bar_close"), slippage_rate=(0.05 if is_open else 0.0),
            allow_close_liquidation=True, require_exact_open=False,
        ),
    )
    if case in ("bar_open_ok", "bar_close_ok"):
        assert imp.ok, imp.error
        if case == "bar_close_ok":
            dev = pd.read_parquet(imp.deviations_path)
            assert float(dev["actual_qty"].iloc[0]) == pytest.approx(fill_qty)
            assert float(dev["abs_deviation"].iloc[0]) < 0.01
    else:
        assert not imp.ok and imp.failed_check_id == ImportCheckId.FILL_OUTSIDE_BAR_RANGE.value


@pytest.mark.parametrize("trade_matches_mark", [True, False])
def test_nere3180_c4_midnight_liquidation_unified_session_clock(tmp_path: Path, trade_matches_mark: bool) -> None:
    """NERE-3180 C4 + NERE-3185 CB-1 (I2/I6): funding-triggered 00:00Z liquidation maps to S1; S0 mark crash must liquidate on S0, never backdated."""
    s0, s1, cid = "2026-03-10", "2026-03-11", "BTCUSDT.BINANCE"
    t_mid = pd.Timestamp(f"{s1}T00:00:00Z")
    # S0 final mark=104.0 (healthy at S0 close: iso_eq = 1000 - 400 = 600 >= maint_req = 520).
    # S1 00:00Z funding=-0.01 (short pays -104) -> iso_eq = 496 < 520 -> liquidates on S1 at 104.0 (fee=-52).
    b_ovr = {(cid, f"{s0}T20:00:00Z"): {"high": 104.0, "close": 104.0}} if trade_matches_mark else None
    m_ovr = {(cid, f"{s0}T20:00:00Z"): {"mark_open": 104.0, "mark_high": 104.0, "mark_low": 104.0, "mark_close": 104.0}}
    funding = pd.DataFrame([{"instrument_id": cid, "timestamp_utc": t_mid, "funding_rate": -0.01}])
    env = _build_crypto_4h_env(
        tmp_path, days=(s0, s1), instruments=(cid,), bar_overrides=b_ovr, mark_overrides=m_ovr,
        signal_rows=[{"timestamp_utc": f"{s0}T00:00:00Z", "session_id": s0, "instrument_id": cid, "target_weight": -1.0}],
        funding_df=funding,
    )
    fills = pa.Table.from_pylist([
        {"fill_id": "f-1", "timestamp_utc": pd.Timestamp(f"{s0}T00:00:00Z"), "instrument_id": cid, "side": "SELL", "qty": 100.0, "price": 100.0, "multiplier": 1.0, "fee": 0.0, "leg_id": None, "spread_group_id": None},
        {"fill_id": "liq-close-2", "timestamp_utc": t_mid, "instrument_id": cid, "side": "BUY", "qty": 100.0, "price": 104.0, "multiplier": 1.0, "fee": 0.0, "leg_id": None, "spread_group_id": None, "fill_kind": "liquidation_close"},
    ], schema=TABLE_SCHEMAS["fills"])
    pos = pa.Table.from_pylist([
        {"session_date": s0, "instrument_id": cid, "qty": -100.0},
        {"session_date": s1, "instrument_id": cid, "qty": 0.0},
    ], schema=TABLE_SCHEMAS["daily_positions"])
    eq = pa.Table.from_pylist([
        {"timestamp_utc": t_mid, "session_date": s0, "equity": 9600.0, "pnl": -400.0},
        {"timestamp_utc": pd.Timestamp("2026-03-12T00:00:00Z"), "session_date": s1, "equity": 9444.0, "pnl": -156.0},
    ], schema=TABLE_SCHEMAS["equity"])
    costs = pa.Table.from_pylist([
        {"session_date": s0, "commission": 0.0, "slippage": 0.0, "other": 0.0},
        {"session_date": s1, "commission": 0.0, "slippage": 0.0, "other": 0.0},
    ], schema=TABLE_SCHEMAS["costs"])
    cfs = pa.Table.from_pylist([
        {"cashflow_id": "cf-fund-1", "timestamp_utc": t_mid, "session_date": s1, "instrument_id": cid, "venue": "BINANCE", "kind": "funding", "amount": -104.0, "currency": "USDT", "fx_rate_to_base": 1.0},
        {"cashflow_id": "cf-liq-2", "timestamp_utc": t_mid, "session_date": s1, "instrument_id": cid, "venue": "BINANCE", "kind": "liquidation", "amount": -52.0, "currency": "USDT", "fx_rate_to_base": 1.0},
    ], schema=TABLE_SCHEMAS["cashflows"])
    rec = write_execution_record(
        tmp_path / "rec", fills=fills, daily_positions=pos, equity=eq, costs=costs, cashflows=cfs,
        bundle_hash=env["bundle"].bundle_hash, signal_file_sha256=env["signal_sha"],
        snapshot_manifest_sha256=env["snap"].manifest_sha256, backend_id=BackendId.NAUTILUS,
        backend_version="0.1.0", backend_config_sha256=_CFG_SHA,
    )
    imp = import_execution_record(
        rec, signal_pack=env["signal_dir"], snapshot_manifest=env["snap"], market_db=env["db_path"],
        data_bindings=env["bindings"], slot=env["slot"],
        options=ImportVerificationOptions(
            initial_capital=10_000.0, valuation_price_source="mark_price", allow_close_liquidation=True,
            require_exact_open=False, margin_mode="isolated", margin_rates={cid: 0.1},
            maintenance_margin_rates={cid: 0.05}, liquidation_fee_rate=0.005,
        ),
    )
    assert imp.ok, imp.error
    assert imp.fill_session_dates is not None and imp.fill_session_dates["liq-close-2"] == s1

    # Right-edge backdating forgery on truncated [s0] (no S1 funding, S0 mark=104 healthy): backdating liq to s0 MUST fail!
    env_s0 = _build_crypto_4h_env(
        tmp_path / "s0_only", days=(s0,), instruments=(cid,), bar_overrides=b_ovr, mark_overrides=m_ovr,
        signal_rows=[{"timestamp_utc": f"{s0}T00:00:00Z", "session_id": s0, "instrument_id": cid, "target_weight": -1.0}],
    )
    rec_backdate = write_execution_record(
        tmp_path / "rec_backdate", fills=fills,
        daily_positions=pa.Table.from_pylist([{"session_date": s0, "instrument_id": cid, "qty": 0.0}], schema=TABLE_SCHEMAS["daily_positions"]),
        equity=pa.Table.from_pylist([{"timestamp_utc": t_mid, "session_date": s0, "equity": 9548.0, "pnl": -452.0}], schema=TABLE_SCHEMAS["equity"]),
        costs=pa.Table.from_pylist([{"session_date": s0, "commission": 0.0, "slippage": 0.0, "other": 0.0}], schema=TABLE_SCHEMAS["costs"]),
        cashflows=pa.Table.from_pylist([{"cashflow_id": "cf-liq-2", "timestamp_utc": t_mid, "session_date": s0, "instrument_id": cid, "venue": "BINANCE", "kind": "liquidation", "amount": -52.0, "currency": "USDT", "fx_rate_to_base": 1.0}], schema=TABLE_SCHEMAS["cashflows"]),
        bundle_hash=env_s0["bundle"].bundle_hash, signal_file_sha256=env_s0["signal_sha"],
        snapshot_manifest_sha256=env_s0["snap"].manifest_sha256, backend_id=BackendId.CRYPTO_PERP_NATIVE,
        backend_version="0.1.0", backend_config_sha256=_CFG_SHA,
    )
    imp_bd = import_execution_record(
        rec_backdate, signal_pack=env_s0["signal_dir"], snapshot_manifest=env_s0["snap"],
        market_db=env_s0["db_path"], data_bindings=env_s0["bindings"], slot=env_s0["slot"],
        options=ImportVerificationOptions(
            initial_capital=10_000.0, valuation_price_source="mark_price", allow_close_liquidation=True,
            require_exact_open=False, margin_mode="isolated", margin_rates={cid: 0.1},
            maintenance_margin_rates={cid: 0.05}, liquidation_fee_rate=0.005,
        ),
    )
    assert not imp_bd.ok and imp_bd.failed_check_id == ImportCheckId.EQUITY_MISMATCH.value


@pytest.mark.parametrize("case", [
    "valid_funding", "missing_required_funding", "extra_forged_funding", "late_funding_avail",
    "carry_none_with_funding", "carry_none_clean", "dup_liq_fee", "missing_liq_fee",
])
def test_nere3180_c5_bidirectional_funding_and_liquidation_completeness(tmp_path: Path, case: str) -> None:
    """NERE-3180 C5 (I5/I6 · R2 P1-1): bidirectional 1-to-1 funding and liquidation fee verification rejects omissions, duplicates, and forged entries."""
    day, cid = "2026-03-10", "BTCUSDT.BINANCE"
    t_fund = pd.Timestamp(f"{day}T08:00:00Z")
    t_liq = pd.Timestamp(f"{day}T12:00:00Z")
    is_liq = case in ("dup_liq_fee", "missing_liq_fee")
    f_row: dict[str, Any] = {"instrument_id": cid, "timestamp_utc": t_fund, "funding_rate": 0.01}
    if case == "late_funding_avail":
        f_row["available_at_utc"] = pd.Timestamp(f"{day}T12:00:00Z")
    m_ovr = {(cid, f"{day}T08:00:00Z"): {"mark_open": 90.0, "mark_high": 90.0, "mark_low": 90.0, "mark_close": 90.0}} if is_liq else None
    env = _build_crypto_4h_env(
        tmp_path, days=(day,), instruments=(cid,), mark_overrides=m_ovr,
        signal_rows=[{"timestamp_utc": f"{day}T00:00:00Z", "session_id": day, "instrument_id": cid, "target_weight": 0.1}],
        funding_df=None if is_liq else pd.DataFrame([f_row]),
    )
    cap = 10_000.0
    if is_liq:
        # Long 100 @ 100 (imr=0.1 -> iso_m=1000). At 12:00Z mark bar [08:00,12:00] close=90 -> iso_eq=0 < maint_req=450 -> liq @ 90, fee=-45.
        fills = pa.Table.from_pylist([
            {"fill_id": "f-1", "timestamp_utc": pd.Timestamp(f"{day}T00:00:00Z"), "instrument_id": cid, "side": "BUY", "qty": 100.0, "price": 100.0, "multiplier": 1.0, "fee": 0.0, "leg_id": None, "spread_group_id": None},
            {"fill_id": "liq-close-2", "timestamp_utc": t_liq, "instrument_id": cid, "side": "SELL", "qty": 100.0, "price": 90.0, "multiplier": 1.0, "fee": 0.0, "leg_id": None, "spread_group_id": None, "fill_kind": "liquidation_close"},
        ], schema=TABLE_SCHEMAS["fills"])
        pos = pa.Table.from_pylist([{"session_date": day, "instrument_id": cid, "qty": 0.0}], schema=TABLE_SCHEMAS["daily_positions"])
        if case == "dup_liq_fee":
            cf_list = [
                {"cashflow_id": "cf-liq-1", "timestamp_utc": t_liq, "session_date": day, "instrument_id": cid, "venue": "BINANCE", "kind": "liquidation", "amount": -45.0, "currency": "USDT", "fx_rate_to_base": 1.0},
                {"cashflow_id": "cf-liq-2", "timestamp_utc": t_liq, "session_date": day, "instrument_id": cid, "venue": "BINANCE", "kind": "liquidation", "amount": -45.0, "currency": "USDT", "fx_rate_to_base": 1.0},
            ]
            pnl = -1000.0 - 90.0
        else:  # missing_liq_fee
            cf_list = []
            pnl = -1000.0
        cfs = pa.Table.from_pylist(cf_list, schema=TABLE_SCHEMAS["cashflows"]) if cf_list else TABLE_SCHEMAS["cashflows"].empty_table()
    else:
        fills = pa.Table.from_pylist([
            {"fill_id": "f-1", "timestamp_utc": pd.Timestamp(f"{day}T00:00:00Z"), "instrument_id": cid, "side": "BUY", "qty": 10.0, "price": 100.0, "multiplier": 1.0, "fee": 0.0, "leg_id": None, "spread_group_id": None},
        ], schema=TABLE_SCHEMAS["fills"])
        pos = pa.Table.from_pylist([{"session_date": day, "instrument_id": cid, "qty": 10.0}], schema=TABLE_SCHEMAS["daily_positions"])
        base_cf = {"cashflow_id": "cf-fund-1", "timestamp_utc": t_fund, "session_date": day, "instrument_id": cid, "venue": "BINANCE", "kind": "funding", "amount": -10.0, "currency": "USDT", "fx_rate_to_base": 1.0}
        if case in ("missing_required_funding", "carry_none_clean"):
            cf_list, pnl = [], 0.0
        elif case == "extra_forged_funding":
            cf_list = [base_cf, {**base_cf, "cashflow_id": "cf-fund-2", "timestamp_utc": pd.Timestamp(f"{day}T16:00:00Z")}]
            pnl = -20.0
        else:
            cf_list, pnl = [base_cf], -10.0
        cfs = pa.Table.from_pylist(cf_list, schema=TABLE_SCHEMAS["cashflows"]) if cf_list else TABLE_SCHEMAS["cashflows"].empty_table()
    eq = pa.Table.from_pylist([{"timestamp_utc": pd.Timestamp("2026-03-11T00:00:00Z"), "session_date": day, "equity": cap + pnl, "pnl": pnl}], schema=TABLE_SCHEMAS["equity"])
    costs = pa.Table.from_pylist([{"session_date": day, "commission": 0.0, "slippage": 0.0, "other": 0.0}], schema=TABLE_SCHEMAS["costs"])
    rec = write_execution_record(
        tmp_path / f"rec_{case}", fills=fills, daily_positions=pos, equity=eq, costs=costs, cashflows=cfs,
        bundle_hash=env["bundle"].bundle_hash, signal_file_sha256=env["signal_sha"],
        snapshot_manifest_sha256=env["snap"].manifest_sha256, backend_id=BackendId.NAUTILUS,
        backend_version="0.1.0", backend_config_sha256=_CFG_SHA,
    )
    carry = "none" if case.startswith("carry_none") else None
    imp = import_execution_record(
        rec, signal_pack=env["signal_dir"], snapshot_manifest=env["snap"], market_db=env["db_path"],
        data_bindings=env["bindings"], slot=env["slot"],
        options=ImportVerificationOptions(
            initial_capital=cap, valuation_price_source="mark_price", allow_close_liquidation=True,
            require_exact_open=False, margin_mode="isolated", margin_rates={cid: 0.1},
            maintenance_margin_rates={cid: 0.05}, liquidation_fee_rate=0.005, carry_model_kind=carry,
        ),
    )
    if case in ("valid_funding", "carry_none_clean"):
        assert imp.ok, imp.error
    else:
        assert not imp.ok and imp.failed_check_id == ImportCheckId.EQUITY_MISMATCH.value


def test_nere3180_cross_venue_i5_scoped_equity(tmp_path: Path) -> None:
    """NERE-3180 venue-scoped I5: venue_capitals evaluates each venue's target weight against its own wallet equity."""
    day, a, b = "2026-03-10", "BTCUSDT.BINANCE", "ETHUSDT.OKX"
    env = _build_crypto_4h_env(
        tmp_path, days=(day,), instruments=(a, b),
        signal_rows=[
            {"timestamp_utc": f"{day}T00:00:00Z", "session_id": day, "instrument_id": a, "target_weight": 0.5},
            {"timestamp_utc": f"{day}T00:00:00Z", "session_id": day, "instrument_id": b, "target_weight": 0.5},
        ],
    )
    # BINANCE wallet=2000 (0.5 -> qty=10 @ 100), OKX wallet=8000 (0.5 -> qty=40 @ 100), total=10000
    fills = pa.Table.from_pylist([
        {"fill_id": "f-1", "timestamp_utc": pd.Timestamp(f"{day}T00:00:00Z"), "instrument_id": a, "side": "BUY", "qty": 10.0, "price": 100.0, "multiplier": 1.0, "fee": 0.0, "leg_id": None, "spread_group_id": None},
        {"fill_id": "f-2", "timestamp_utc": pd.Timestamp(f"{day}T00:00:00Z"), "instrument_id": b, "side": "BUY", "qty": 40.0, "price": 100.0, "multiplier": 1.0, "fee": 0.0, "leg_id": None, "spread_group_id": None},
    ], schema=TABLE_SCHEMAS["fills"])
    pos = pa.Table.from_pylist([
        {"session_date": day, "instrument_id": a, "qty": 10.0},
        {"session_date": day, "instrument_id": b, "qty": 40.0},
    ], schema=TABLE_SCHEMAS["daily_positions"])
    eq = pa.Table.from_pylist([{"timestamp_utc": pd.Timestamp("2026-03-11T00:00:00Z"), "session_date": day, "equity": 10_000.0, "pnl": 0.0}], schema=TABLE_SCHEMAS["equity"])
    costs = pa.Table.from_pylist([{"session_date": day, "commission": 0.0, "slippage": 0.0, "other": 0.0}], schema=TABLE_SCHEMAS["costs"])
    rec = write_execution_record(
        tmp_path / "rec_mv", fills=fills, daily_positions=pos, equity=eq, costs=costs,
        bundle_hash=env["bundle"].bundle_hash, signal_file_sha256=env["signal_sha"],
        snapshot_manifest_sha256=env["snap"].manifest_sha256, backend_id=BackendId.NAUTILUS,
        backend_version="0.1.0", backend_config_sha256=_CFG_SHA,
    )
    imp = import_execution_record(
        rec, signal_pack=env["signal_dir"], snapshot_manifest=env["snap"], market_db=env["db_path"],
        data_bindings=env["bindings"], slot=env["slot"],
        options=ImportVerificationOptions(
            initial_capital=10_000.0, valuation_price_source="mark_price",
            venue_by_instrument={a: "BINANCE", b: "OKX"}, venue_capitals={"BINANCE": 2_000.0, "OKX": 8_000.0},
        ),
    )
    assert imp.ok, imp.error
    assert imp.reconciliation_summary is not None and imp.reconciliation_summary.max_abs_deviation == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize(("rate", "amount", "should_pass"), [
    (5e-13, None, False),
    (5e-10, 0.0, False),
    (5e-13, -5e-10, True),
    (0.0, None, True),
    (0.0, 0.0, True),
])
def test_nere3180_r1_p1_1_nonzero_funding_requires_correct_cashflow(tmp_path: Path, rate: float, amount: float | None, should_pass: bool) -> None:
    """NERE-3180 R1 P1-1 (I5/I6/C5): small non-zero funding cannot be omitted or zeroed; true-zero rate remains valid."""
    from tools.backtest_backends.importer import _CheckFailed, _check_funding_cashflows
    from tools.backtest_backends.snapshot import SNAPSHOT_ROLE_FUNDING_RATES

    t0 = pd.Timestamp("2026-03-10T00:00:00Z")
    tf = pd.Timestamp("2026-03-10T08:00:00Z")
    day = str(t0.date())
    path = tmp_path / "funding.parquet"
    pd.DataFrame([dict(instrument_id="A", timestamp_utc=tf, funding_rate=rate)]).to_parquet(path)
    rows = {} if amount is None else {day: [dict(instrument_id="A", ts_ns=tf.value, kind="funding", cashflow_id="f", base_amount=amount)]}
    kw = dict(
        multipliers={"A": 1.0}, equity_atol=1e-9, equity_rtol=1e-9, qty_eps=1e-9, valuation_price_source="mark_price",
    )
    args = (
        {SNAPSHOT_ROLE_FUNDING_RATES: [("funding", {"relpath": path.name})]}, tmp_path,
        [dict(instrument_id="A", ts_ns=t0.value, signed_qty=10.0)], rows,
        {"A": [_BarRow("A", t0.value, tf.value, day, 100.0, 100.0, 100.0, 100.0)]},
        {day: [(t0.value, (t0 + pd.Timedelta(days=1)).value)]},
    )
    if should_pass:
        _check_funding_cashflows(*args, **kw)
    else:
        with pytest.raises(_CheckFailed):
            _check_funding_cashflows(*args, **kw)


def test_l2_visible_newer_book_survives_late_older_frame(tmp_path: Path) -> None:
    """NERE-3179 Gate1-R1 P0-2 (C3/I1): out-of-order late seq=2 closes sequence continuity without overwriting newer visible seq=3."""
    from tools.backtest_backends.importer import L2OrderbookStream, _CheckFailed

    cid = "SYNUSDT.VENUE_A"
    t0 = pd.Timestamp("2026-01-05T00:00:00Z")
    mid, target = t0 + pd.Timedelta(minutes=30), t0 + pd.Timedelta(hours=1)
    late = target + pd.Timedelta(hours=1, nanoseconds=1)
    p = tmp_path / "orderbook_l2.parquet"
    pd.DataFrame([
        dict(instrument_id=cid, timestamp_utc=ts, available_at_utc=av,
             sequence=seq, bid_prices=[ask - 1], bid_sizes=[5.0],
             ask_prices=[ask], ask_sizes=[5.0])
        for ts, av, seq, ask in [
            (t0, t0, 1, 95.0), (target, target, 3, 101.0), (mid, late, 2, 100.0)
        ]
    ]).to_parquet(p)
    book = L2OrderbookStream(p)
    for when in (target, late):
        book.advance_to(when.value)
        assert book.sweep(cid, "BUY", 1.0, commit=False)[1] == 101.0
    book.validate_remaining()

    # Negative: true missing seq=2 gap fails closed at validate_remaining; inverted event ts fails immediately.
    p_gap = tmp_path / "orderbook_l2_gap.parquet"
    pd.DataFrame([
        dict(instrument_id=cid, timestamp_utc=ts, available_at_utc=av,
             sequence=seq, bid_prices=[ask - 1], bid_sizes=[5.0],
             ask_prices=[ask], ask_sizes=[5.0])
        for ts, av, seq, ask in [(t0, t0, 1, 95.0), (target, target, 3, 101.0)]
    ]).to_parquet(p_gap)
    gap_book = L2OrderbookStream(p_gap, err_cls=importer_mod._l2_err)
    with pytest.raises(_CheckFailed, match="sequence gap"):
        gap_book.validate_remaining()

    p_inv = tmp_path / "orderbook_l2_inv.parquet"
    pd.DataFrame([
        dict(instrument_id=cid, timestamp_utc=ts, available_at_utc=av,
             sequence=seq, bid_prices=[ask - 1], bid_sizes=[5.0],
             ask_prices=[ask], ask_sizes=[5.0])
        for ts, av, seq, ask in [
            (t0, t0, 1, 95.0), (target, target, 3, 101.0), (late, late, 2, 100.0)
        ]
    ]).to_parquet(p_inv)
    inv_book = L2OrderbookStream(p_inv, err_cls=importer_mod._l2_err)
    with pytest.raises(_CheckFailed, match="out-of-order ts"):
        inv_book.validate_remaining()


@pytest.mark.parametrize("margin_mode", ["isolated", "cross", "cross_multi_venue"])
def test_nere3185_cb5_omitted_liquidation_fails_closed(tmp_path: Path, margin_mode: str) -> None:
    """NERE-3185 CB-5 (I6): deleting a mandatory MMR liquidation fill & cashflow and reconciling MTM to close MUST fail closed."""
    day, cid, cid_b = "2026-03-10", "BTCUSDT.BINANCE", "ETHUSDT.OKX"
    is_mv = margin_mode == "cross_multi_venue"
    insts = (cid, cid_b) if is_mv else (cid,)
    # Long 100 @ 100 on 1000 cap (10x lev, imr=0.1, mmr=0.05). Bar 08-12 crashes to low=85, recovers close=100.
    m_ovr = {(cid, f"{day}T08:00:00Z"): {"mark_open": 100.0, "mark_high": 100.0, "mark_low": 85.0, "mark_close": 100.0}}
    sigs = [{"timestamp_utc": f"{day}T00:00:00Z", "session_id": day, "instrument_id": cid, "target_weight": 1.0}]
    if is_mv:
        sigs.append({"timestamp_utc": f"{day}T00:00:00Z", "session_id": day, "instrument_id": cid_b, "target_weight": 0.1})
    env = _build_crypto_4h_env(tmp_path, days=(day,), instruments=insts, mark_overrides=m_ovr, signal_rows=sigs)
    init_cap = 6_000.0 if is_mv else 1_000.0
    fill_rows = [{"fill_id": "f-1", "timestamp_utc": pd.Timestamp(f"{day}T00:00:00Z"), "instrument_id": cid, "side": "BUY", "qty": 100.0, "price": 100.0, "multiplier": 1.0, "fee": 0.0, "leg_id": None, "spread_group_id": None}]
    pos_rows = [{"session_date": day, "instrument_id": cid, "qty": 100.0}]
    if is_mv:
        fill_rows.append({"fill_id": "f-2", "timestamp_utc": pd.Timestamp(f"{day}T00:00:00Z"), "instrument_id": cid_b, "side": "BUY", "qty": 5.0, "price": 100.0, "multiplier": 1.0, "fee": 0.0, "leg_id": None, "spread_group_id": None})
        pos_rows.append({"session_date": day, "instrument_id": cid_b, "qty": 5.0})
    rec = write_execution_record(
        tmp_path / f"rec_omit_{margin_mode}",
        fills=pa.Table.from_pylist(fill_rows, schema=TABLE_SCHEMAS["fills"]),
        daily_positions=pa.Table.from_pylist(pos_rows, schema=TABLE_SCHEMAS["daily_positions"]),
        equity=pa.Table.from_pylist([{"timestamp_utc": pd.Timestamp("2026-03-11T00:00:00Z"), "session_date": day, "equity": init_cap, "pnl": 0.0}], schema=TABLE_SCHEMAS["equity"]),
        costs=pa.Table.from_pylist([{"session_date": day, "commission": 0.0, "slippage": 0.0, "other": 0.0}], schema=TABLE_SCHEMAS["costs"]),
        cashflows=TABLE_SCHEMAS["cashflows"].empty_table(),
        bundle_hash=env["bundle"].bundle_hash, signal_file_sha256=env["signal_sha"],
        snapshot_manifest_sha256=env["snap"].manifest_sha256, backend_id=BackendId.CRYPTO_PERP_NATIVE,
        backend_version="0.1.0", backend_config_sha256=_CFG_SHA,
    )
    imp = import_execution_record(
        rec, signal_pack=env["signal_dir"], snapshot_manifest=env["snap"], market_db=env["db_path"],
        data_bindings=env["bindings"], slot=env["slot"],
        options=ImportVerificationOptions(
            initial_capital=init_cap, leverage=10.0, valuation_price_source="mark_price",
            allow_close_liquidation=True, require_exact_open=False,
            margin_mode="cross" if is_mv else margin_mode, margin_rates={c: 0.1 for c in insts},
            maintenance_margin_rates={c: 0.05 for c in insts},
            venue_by_instrument={cid: "BINANCE", cid_b: "OKX"} if is_mv else None,
            venue_capitals={"BINANCE": 1_000.0, "OKX": 5_000.0} if is_mv else None,
            liquidation_fee_rate=0.005, carry_model_kind="none",
        ),
    )
    assert not imp.ok and imp.failed_check_id == ImportCheckId.EQUITY_MISMATCH.value
    assert "liquidation" in (imp.error or "").lower()


@pytest.mark.parametrize("case", [
    "exact_open_ok", "l2_ok", "wrong_day_reject", "early_same_day_reject",
    "no_expiry_reject", "partial_close_reject", "bad_price_reject",
])
def test_nere3185_cb7_crypto_future_expiry_fill_validation(tmp_path: Path, case: str) -> None:
    """NERE-3185 CB-7 (I6): exp- expiry settlement fills pass under require_exact_open=True and l2_orderbook; forged exp- fails closed."""
    from tools.backtest_backends.importer import _CheckFailed, _L2BookSnapshot, _check_fills_in_bars

    s0, s1 = "2026-01-05", "2026-01-06"
    t0 = pd.Timestamp(f"{s0}T00:00:00Z")
    t_bar_end = pd.Timestamp(f"{s0}T01:00:00Z")
    t_exp = pd.Timestamp(f"{s0}T23:59:59Z") if case != "wrong_day_reject" else pd.Timestamp(f"{s1}T23:59:59Z")
    if case == "early_same_day_reject":
        t_exp = pd.Timestamp(f"{s0}T01:30:00Z")
    t_s1 = pd.Timestamp(f"{s1}T00:00:00Z")
    t_s2 = pd.Timestamp("2026-01-07T00:00:00Z")
    cid = "SYN-20260105.BINANCE"
    bar0 = _BarRow(cid, t0.value, t_bar_end.value, s0, 99.0, 102.0, 101.0, 100.0)
    exact = {(cid, t0.value): bar0}
    by_inst = {cid: [bar0]}
    sess_segs = {s0: [(t0.value, t_s1.value)], s1: [(t_s1.value, t_s2.value)]}
    close_qty = 1.5 if case == "partial_close_reject" else 3.0
    close_px = 150.0 if case == "bad_price_reject" else 101.0
    record = SimpleNamespace(fills=pa.Table.from_pylist([
        {"fill_id": "O-1", "timestamp_utc": t0, "instrument_id": cid, "side": "BUY", "qty": 3.0, "price": 100.0, "multiplier": 1.0, "fee": 0.0, "leg_id": None, "spread_group_id": None},
        {"fill_id": "exp-T-1", "timestamp_utc": t_exp, "instrument_id": cid, "side": "SELL", "qty": close_qty, "price": close_px, "multiplier": 1.0, "fee": 0.0, "leg_id": None, "spread_group_id": None, "fill_kind": "expiry_settlement"},
    ], schema=TABLE_SCHEMAS["fills"]))
    expiries = {} if case == "no_expiry_reject" else {cid: s0}
    kw: dict[str, Any] = dict(
        price_eps=1e-8, require_exact_open=True, expiries=expiries,
        fill_model="l2_orderbook" if case == "l2_ok" else "bar",
        l2_books={cid: [_L2BookSnapshot(t0.value, 1, ((101.0, 5.0),), ((100.0, 5.0),))]} if case == "l2_ok" else None,
    )
    if case in ("exact_open_ok", "l2_ok"):
        matched, _ = _check_fills_in_bars(record, exact, by_inst, sess_segs, **kw)
        assert len(matched) == 2 and matched[1]["session_date"] == s0 and matched[1]["signed_qty"] == -3.0
    else:
        with pytest.raises(_CheckFailed) as exc_info:
            _check_fills_in_bars(record, exact, by_inst, sess_segs, **kw)
        assert exc_info.value.check_id is ImportCheckId.FILL_OUTSIDE_BAR_RANGE


def test_cross_mmr_accepts_venue_level_interest() -> None:
    """NERE-3185 Gate1-R1 P1-3: multi-venue account-level cashflow (instrument_id=None) uses venue wallet without KeyError; unknown venue fails closed."""
    from tools.backtest_backends import importer as importer_mod

    day = "2026-03-10"
    t = pd.Timestamp(f"{day}T12:00:00Z").value
    cid = "BTCUSDT.BINANCE"
    cashflow = {
        "cashflow_id": "interest-1", "ts_ns": t, "kind": "interest",
        "instrument_id": None, "venue": "BINANCE", "base_amount": -1.0,
    }
    importer_mod._check_mark_liquidations(
        [], {day: [cashflow]}, {}, {}, {}, {},
        expected_sessions=[day], initial_capital=2_000, multipliers={cid: 1.0},
        maintenance_margin_rates={cid: 0.05}, equity_atol=1e-9, qty_eps=1e-9,
        margin_mode="cross", venue_by_instrument={cid: "BINANCE"},
        venue_capitals={"BINANCE": 1_000, "OKX": 1_000},
        sess_segs={day: [(t - 1, t + 1)]},
    )
    # Unknown venue on account-level cashflow returns controlled _CheckFailed (EQUITY_MISMATCH), never bare KeyError.
    bad_cf = {**cashflow, "cashflow_id": "interest-bad", "venue": "UNKNOWN"}
    with pytest.raises(importer_mod._CheckFailed) as exc_info:
        importer_mod._check_mark_liquidations(
            [], {day: [bad_cf]}, {}, {}, {}, {},
            expected_sessions=[day], initial_capital=2_000, multipliers={cid: 1.0},
            maintenance_margin_rates={cid: 0.05}, equity_atol=1e-9, qty_eps=1e-9,
            margin_mode="cross", venue_by_instrument={cid: "BINANCE"},
            venue_capitals={"BINANCE": 1_000, "OKX": 1_000},
            sess_segs={day: [(t - 1, t + 1)]},
        )
    assert exc_info.value.check_id is ImportCheckId.EQUITY_MISMATCH


@pytest.mark.parametrize(
    ("exclusive_cutoff", "claimed_backend", "close_px", "exp_bid_after"),
    [
        (False, BackendId.CRYPTO_PERP_NATIVE, 95.0, 94.0),
        (True, BackendId.NAUTILUS, 90.0, 95.0),
    ],
    ids=["policy_false_ignores_claimed_cp_native", "policy_true_ignores_claimed_nautilus"],
)
def test_nere3239_r2_p1_1_close_liquidation_l2_cutoff_by_backend(
    exclusive_cutoff: bool, claimed_backend: BackendId, close_px: float, exp_bid_after: float,
) -> None:
    """NERE-3239/3272: close-liq L2 cutoff follows verifier-selected VerificationPolicy, never unverified record metadata."""
    from types import SimpleNamespace
    from tools.backtest_backends.importer import (
        L2OrderbookStream, VerificationPolicy, _L2BookSnapshot, _check_fills_in_bars, _reconcile_i5,
    )

    t, day = pd.Timestamp("2026-03-11T00:00:00Z").value, pd.Timedelta(days=1).value
    s0, s1 = "2026-03-10", "2026-03-11"
    fills = pa.Table.from_pylist([
        dict(fill_id=f, timestamp_utc=pd.Timestamp(ns, tz="UTC"), instrument_id="SYN",
             side=side, qty=2.0, price=px, multiplier=1.0, fee=0.0, fill_kind=fk)
        for f, ns, side, px, fk in [
            ("trade-open-0", t - day, "BUY", 100.0, "regular"),
            ("liq-close-trade-1", t, "SELL", close_px, "liquidation_close"),
        ]
    ], schema=TABLE_SCHEMAS["fills"])
    rec = SimpleNamespace(metadata=SimpleNamespace(backend_id=claimed_backend), fills=fills)
    books = {"SYN": [
        _L2BookSnapshot(t - day, 1, ((90.0, 10.0),), ((100.0, 10.0),)),
        _L2BookSnapshot(t, 2, ((95.0, 2.0), (94.0, 10.0)), ((96.0, 10.0),)),
    ]}
    sess_segs = {s0: [(t - day, t)], s1: [(t, t + day)]}
    policy = VerificationPolicy(close_liq_l2_cutoff_before_session_end=exclusive_cutoff)
    matched, _ = _check_fills_in_bars(
        rec, {}, {}, sess_segs, price_eps=1e-8,
        fill_model="l2_orderbook", allow_close_liquidation=True, l2_books=books,
        daily_pos_by_sess={s0: {"SYN": 0.0}}, verification_policy=policy,
    )
    assert (matched[-1]["session_date"], matched[-1]["price"]) == (s0, close_px)

    sig_df = pd.DataFrame([
        {"timestamp_utc": pd.Timestamp(t, tz="UTC"), "session_id": s1, "instrument_id": "SYN", "target_weight": -0.1},
    ])
    dev_df, _ = _reconcile_i5(
        sig_df, {s0: {"SYN": 0.0}, s1: {"SYN": 0.0}}, {s0: 1_000.0, s1: 1_000.0}, {},
        exact_bars={}, bars_by_inst={}, matched_fills=matched, sess_segs=sess_segs,
        costs_other={}, expected_sessions=[s0, s1], initial_capital=1_000.0,
        multipliers={"SYN": 1.0}, weight_tolerance=0.01, qty_eps=1e-9,
        fill_model="l2_orderbook", l2_stream=L2OrderbookStream(books), l2_reference_price="bbo_directional",
        verification_policy=policy,
    )
    assert float(dev_df["price"].iloc[0]) == pytest.approx(exp_bid_after)


@pytest.mark.parametrize(
    ("case_id", "fill_model", "slip_rate", "side", "recorded_px", "expect_ok"),
    [
        ("bar_open_buy_10bp_ok", "bar_open", 0.001, "BUY", 100.1, True),
        ("bar_open_sell_10bp_ok", "bar_open", 0.001, "SELL", 99.9, True),
        ("bar_buy_10bp_flat_ok", "bar", 0.001, "BUY", 100.1, True),
        ("bar_sell_10bp_flat_ok", "bar", 0.001, "SELL", 99.9, True),
        ("bar_open_subcent_ok", "bar_open", 0.000004, "BUY", 100.0004, True),
        ("bar_open_zero_slip_tamper_rej", "bar_open", 0.001, "BUY", 100.0, False),
        ("bar_zero_slip_tamper_rej", "bar", 0.001, "BUY", 100.0, False),
        ("bar_open_subcent_tamper_rej", "bar_open", 0.000004, "BUY", 100.0003, False),
        ("bar_open_1bp_tamper_rej", "bar_open", 0.001, "BUY", 100.11, False),
        ("bar_1bp_tamper_flat_rej", "bar", 0.001, "BUY", 100.11, False),
    ],
)
def test_nere3270_importer_three_step_flat_bar_and_tamper_matrix(
    tmp_path: Path, case_id: str, fill_model: str, slip_rate: float, side: str, recorded_px: float, expect_ok: bool
) -> None:
    """NERE-3270 CE#2: flat bar O=H=L=C=100 passes 3-step unslip check; zero-slip, sub-cent, and 1bp tampers fail closed."""
    day, cid = "2026-03-10", "BTCUSDT.BINANCE"
    b_ovr = {(cid, f"{day}T00:00:00Z"): {"open": 100.0, "high": 100.0, "low": 100.0, "close": 100.0}}
    env = _build_crypto_4h_env(
        tmp_path, days=(day,), instruments=(cid,), bar_overrides=b_ovr,
        signal_rows=[{"timestamp_utc": f"{day}T00:00:00Z", "session_id": day, "instrument_id": cid, "target_weight": 0.02 if side == "BUY" else -0.02}],
    )
    cap, qty = 10_000.0, 2.0
    signed = qty if side == "BUY" else -qty
    pnl = signed * (100.0 - recorded_px)
    rec = write_execution_record(
        tmp_path / f"rec_{case_id}",
        fills=pa.Table.from_pylist([{
            "fill_id": "f-1", "timestamp_utc": pd.Timestamp(f"{day}T00:00:00Z"),
            "instrument_id": cid, "side": side, "qty": qty, "price": recorded_px, "multiplier": 1.0,
            "fee": 0.0, "leg_id": None, "spread_group_id": None,
        }], schema=TABLE_SCHEMAS["fills"]),
        daily_positions=pa.Table.from_pylist([{"session_date": day, "instrument_id": cid, "qty": signed}], schema=TABLE_SCHEMAS["daily_positions"]),
        equity=pa.Table.from_pylist([{"timestamp_utc": pd.Timestamp("2026-03-11T00:00:00Z"), "session_date": day, "equity": cap + pnl, "pnl": pnl}], schema=TABLE_SCHEMAS["equity"]),
        costs=pa.Table.from_pylist([{"session_date": day, "commission": 0.0, "slippage": abs(recorded_px - 100.0) * qty, "other": 0.0}], schema=TABLE_SCHEMAS["costs"]),
        bundle_hash=env["bundle"].bundle_hash, signal_file_sha256=env["signal_sha"],
        snapshot_manifest_sha256=env["snap"].manifest_sha256, backend_id=BackendId.NAUTILUS,
        backend_version="1.231.0", backend_config_sha256=_CFG_SHA,
    )
    imp = import_execution_record(
        rec, signal_pack=env["signal_dir"], snapshot_manifest=env["snap"], market_db=env["db_path"],
        data_bindings=env["bindings"], slot=env["slot"],
        options=ImportVerificationOptions(
            initial_capital=cap, fill_model=fill_model, slippage_rate=slip_rate, weight_tolerance=0.05,
        ),
    )
    if expect_ok:
        assert imp.ok, imp.error
    else:
        assert not imp.ok and imp.failed_check_id == ImportCheckId.FILL_OUTSIDE_BAR_RANGE.value


@pytest.mark.parametrize(
    ("category", "apply_slip", "expect_ok"),
    [
        ("roll_fallback", False, True),
        ("roll_fallback", True, False),
        ("expiry", False, True),
        ("expiry", True, False),
        ("close_liq", False, True),
        ("close_liq", True, False),
        ("open_liq", False, True),
        ("open_liq", True, False),
    ],
)
def test_nere3270_zero_slippage_policy_for_special_categories(
    tmp_path: Path, category: str, apply_slip: bool, expect_ok: bool
) -> None:
    """NERE-3270 CE#2/P1-3: roll fallback, expiry settlement, close/deferred liquidation enforce explicit zero-slippage."""
    from types import SimpleNamespace
    from tools.backtest_backends.importer import VerificationPolicy, _BarRow, _check_fills_in_bars

    slip = 0.001
    t0 = int(pd.Timestamp("2026-03-10T00:00:00Z").value)
    t1 = int(pd.Timestamp("2026-03-10T04:00:00Z").value)
    t2 = int(pd.Timestamp("2026-03-10T08:00:00Z").value)
    t_exp = int(pd.Timestamp("2026-03-10T23:59:59Z").value)
    t_end = int(pd.Timestamp("2026-03-11T00:00:00Z").value)
    day, cid = "2026-03-10", "SYN.BINANCE"
    b0 = _BarRow(cid, t0, t1, day, 100.0, 100.0, 100.0, 100.0)
    b1 = _BarRow(cid, t1, t2, day, 90.0, 90.0, 90.0, 90.0)
    sess_segs = {day: [(t0, t_end)]}
    exact_bars = {(cid, t0): b0}
    inst_bars = [b0]

    if category == "roll_fallback":
        close_px = 100.0 * (1.0 - slip) if apply_slip else 100.0
        rows = [
            dict(fill_id="f-0", timestamp_utc=pd.Timestamp(t0, tz="UTC"), instrument_id=cid, side="BUY", qty=2.0, price=100.1, multiplier=1.0, fee=0.0),
            dict(fill_id="f-1", timestamp_utc=pd.Timestamp(t1, tz="UTC"), instrument_id=cid, side="SELL", qty=2.0, price=close_px, multiplier=1.0, fee=0.0),
        ]
        rec = SimpleNamespace(metadata=SimpleNamespace(backend_id=BackendId.NAUTILUS), fills=pa.Table.from_pylist(rows, schema=TABLE_SCHEMAS["fills"]))
        kw = dict(allow_roll_close_fallback=True, signal_targets_by_ts={t1: {"SYN2.BINANCE": 0.5}}, product_roots={cid: "SYN", "SYN2.BINANCE": "SYN"})
        exp_close_px = 100.0
    elif category == "expiry":
        close_px = 100.0 * (1.0 - slip) if apply_slip else 100.0
        rows = [
            dict(fill_id="f-0", timestamp_utc=pd.Timestamp(t0, tz="UTC"), instrument_id=cid, side="BUY", qty=2.0, price=100.1, multiplier=1.0, fee=0.0, fill_kind="regular"),
            dict(fill_id="exp-1", timestamp_utc=pd.Timestamp(t_exp, tz="UTC"), instrument_id=cid, side="SELL", qty=2.0, price=close_px, multiplier=1.0, fee=0.0, fill_kind="expiry_settlement"),
        ]
        rec = SimpleNamespace(metadata=SimpleNamespace(backend_id=BackendId.NAUTILUS), fills=pa.Table.from_pylist(rows, schema=TABLE_SCHEMAS["fills"]))
        kw = dict(expiries={cid: day})
        exp_close_px = 100.0
    elif category == "open_liq":
        exact_bars = {(cid, t0): b0, (cid, t1): b1}
        inst_bars = [b0, b1]
        close_px = 90.0 * (1.0 - slip) if apply_slip else 90.0
        rows = [
            dict(fill_id="f-0", timestamp_utc=pd.Timestamp(t0, tz="UTC"), instrument_id=cid, side="BUY", qty=2.0, price=100.1, multiplier=1.0, fee=0.0, fill_kind="regular"),
            dict(fill_id="liq-open-1", timestamp_utc=pd.Timestamp(t1, tz="UTC"), instrument_id=cid, side="SELL", qty=2.0, price=close_px, multiplier=1.0, fee=0.0, fill_kind="liquidation_open"),
        ]
        rec = SimpleNamespace(metadata=SimpleNamespace(backend_id=BackendId.NAUTILUS), fills=pa.Table.from_pylist(rows, schema=TABLE_SCHEMAS["fills"]))
        kw = dict(allow_close_liquidation=True, verification_policy=VerificationPolicy(allow_liquidation_open=True))
        exp_close_px = 90.0
    else:
        close_px = 100.0 * (1.0 - slip) if apply_slip else 100.0
        rows = [
            dict(fill_id="f-0", timestamp_utc=pd.Timestamp(t0, tz="UTC"), instrument_id=cid, side="BUY", qty=2.0, price=100.1, multiplier=1.0, fee=0.0, fill_kind="regular"),
            dict(fill_id="liq-close-1", timestamp_utc=pd.Timestamp(t1, tz="UTC"), instrument_id=cid, side="SELL", qty=2.0, price=close_px, multiplier=1.0, fee=0.0, fill_kind="liquidation_close"),
        ]
        rec = SimpleNamespace(metadata=SimpleNamespace(backend_id=BackendId.NAUTILUS), fills=pa.Table.from_pylist(rows, schema=TABLE_SCHEMAS["fills"]))
        kw = dict(allow_close_liquidation=True)
        exp_close_px = 100.0

    if expect_ok:
        matched, _ = _check_fills_in_bars(
            rec, exact_bars, {cid: inst_bars}, sess_segs, price_eps=1e-9,
            fill_model="bar_open", slippage_rate=slip, **kw,
        )
        assert len(matched) == 2 and matched[1]["price"] == pytest.approx(exp_close_px)
    else:
        with pytest.raises(importer_mod._CheckFailed) as exc_info:
            _check_fills_in_bars(
                rec, exact_bars, {cid: inst_bars}, sess_segs, price_eps=1e-9,
                fill_model="bar_open", slippage_rate=slip, **kw,
            )
        assert exc_info.value.check_id is ImportCheckId.FILL_OUTSIDE_BAR_RANGE


@pytest.mark.parametrize(
    ("case_id", "exp_px", "book_bids", "expect_ok", "expect_l2_consumed"),
    [
        ("slipped_price_rejected_even_in_wide_bar", 99.9, ((100.0, 2.0),), False, False),
        ("exact_zero_slip_l2_accepted", 100.0, ((100.0, 2.0),), True, True),
        ("no_executable_l2_depth_falls_back_to_bar", 100.0, ((100.0, 1.0),), True, False),
    ],
)
def test_nere3270_expiry_rejects_slipped_l2_price(
    case_id: str, exp_px: float, book_bids: tuple[tuple[float, float], ...], expect_ok: bool, expect_l2_consumed: bool
) -> None:
    """NERE-3270 R1 P1-5: L2 expiry with sufficient depth enforces exact zero-slippage VWAP (no wide-bar bypass)."""
    from types import SimpleNamespace as NS
    from tools.backtest_backends.importer import VerificationPolicy, _BarRow, _CheckFailed, _L2BookSnapshot, _check_fills_in_bars

    cid, day = "SYN-20260105.BINANCE", "2026-01-05"
    t0 = pd.Timestamp(day, tz="UTC").value
    expiry = pd.Timestamp(f"{day}T23:59:59Z").value
    end = expiry + 1_000_000_000
    bar = _BarRow(cid, t0, end, day, low=95.0, high=105.0, close=100.0, open=100.0)
    book = _L2BookSnapshot(t0, 1, bids=book_bids, asks=((100.0, 2.0),))
    fills = [
        dict(fill_id=fid, timestamp_utc=pd.Timestamp(ts, tz="UTC"), instrument_id=cid,
             side=side, qty=2.0, price=px, multiplier=1.0, fee=0.0, fill_kind=fk)
        for fid, ts, side, px, fk in [("f-0", t0, "BUY", 100.1, "regular"), ("exp-1", expiry, "SELL", exp_px, "expiry_settlement")]
    ]
    rec = NS(metadata=NS(backend_id=BackendId.NAUTILUS), fills=pa.Table.from_pylist(fills, schema=TABLE_SCHEMAS["fills"]))
    if expect_ok:
        matched, _ = _check_fills_in_bars(
            rec, {(cid, t0): bar}, {cid: [bar]}, {day: [(t0, end)]}, price_eps=1e-9,
            fill_model="l2_orderbook", slippage_rate=0.001, expiries={cid: day}, l2_books={cid: [book]},
        )
        assert matched[1]["l2_consumed"] is expect_l2_consumed, case_id
    else:
        with pytest.raises(_CheckFailed) as exc_info:
            _check_fills_in_bars(
                rec, {(cid, t0): bar}, {cid: [bar]}, {day: [(t0, end)]}, price_eps=1e-9,
                fill_model="l2_orderbook", slippage_rate=0.001, expiries={cid: day}, l2_books={cid: [book]},
            )
        assert exc_info.value.check_id is ImportCheckId.FILL_OUTSIDE_BAR_RANGE, case_id


@pytest.mark.parametrize(
    ("allow_stepping", "claimed_backend", "claimed_sha", "recorded_px", "expect_ok"),
    [
        # Verifier policy False: rejects early book even if unverified record claims Nautilus + strategy_source_sha256
        (False, BackendId.NAUTILUS, "a" * 64, 101.0 * 1.001, False),
        (False, BackendId.NAUTILUS, None, 101.0 * 1.001, False),
        (False, BackendId.NAUTILUS, None, 100.0 * 1.001, True),
        # Verifier policy True: allows causal same-avail stepping
        (True, BackendId.NAUTILUS, "a" * 64, 101.0 * 1.001, True),
        (True, BackendId.NAUTILUS, "a" * 64, 100.0 * 1.001, True),
        (True, BackendId.NAUTILUS, "a" * 64, 102.0 * 1.001, False),
        # Crypto perp records with policy False still reject early book
        (False, BackendId.CRYPTO_PERP_NATIVE, None, 101.0 * 1.001, False),
        (False, BackendId.CRYPTO_PERP_NATIVE, "a" * 64, 101.0 * 1.001, False),
        (False, BackendId.CRYPTO_PERP_NATIVE, "a" * 64, 100.0 * 1.001, True),
    ],
    ids=[
        "policy_off_blocks_forged_nautilus_sha",
        "policy_off_nautilus_default_rejects_early_book",
        "policy_off_nautilus_default_accepts_latest_book",
        "policy_on_accepts_first_same_avail_book",
        "policy_on_accepts_second_same_avail_book",
        "policy_on_rejects_tampered_price",
        "policy_off_crypto_perp_none_sha_rejects_early_book",
        "policy_off_crypto_perp_nonempty_sha_rejects_early_book",
        "policy_off_crypto_perp_nonempty_sha_accepts_latest_book",
    ],
)
def test_nere3270_same_availability_l2_sequence_check(
    allow_stepping: bool, claimed_backend: BackendId, claimed_sha: str | None, recorded_px: float, expect_ok: bool,
) -> None:
    """NERE-3270/3272: same-avail_ns L2 stepping is controlled solely by verifier-selected VerificationPolicy."""
    from tools.backtest_backends.importer import VerificationPolicy, _CheckFailed, _L2BookSnapshot, _check_fills_in_bars

    cid, day = "SYN.BINANCE", "2026-01-05"
    t0 = pd.Timestamp(day, tz="UTC").value
    t1 = t0 + 10_000_000_000
    t2 = t0 + 20_000_000_000
    end = t0 + 86_400_000_000_000
    books = [
        _L2BookSnapshot(t0, 1, bids=((99.0, 5.0),), asks=((100.0, 5.0),), avail_ns=t0),
        _L2BookSnapshot(t1, 2, bids=((99.0, 5.0),), asks=((101.0, 5.0),), avail_ns=t2),
        _L2BookSnapshot(t2, 3, bids=((99.0, 5.0),), asks=((100.0, 5.0),), avail_ns=t2),
    ]
    fills = [dict(
        fill_id="f-0", timestamp_utc=pd.Timestamp(t2, tz="UTC"), instrument_id=cid,
        side="BUY", qty=2.0, price=recorded_px, multiplier=1.0, fee=0.0, fill_kind="regular",
    )]
    rec = SimpleNamespace(
        metadata=SimpleNamespace(backend_id=claimed_backend, strategy_source_sha256=claimed_sha),
        fills=pa.Table.from_pylist(fills, schema=TABLE_SCHEMAS["fills"]),
    )
    policy = VerificationPolicy(allow_l2_same_ts_stepping=allow_stepping)
    if expect_ok:
        matched, _ = _check_fills_in_bars(
            rec, {}, {}, {day: [(t0, end)]}, price_eps=1e-9,
            fill_model="l2_orderbook", slippage_rate=0.001, l2_books={cid: books},
            verification_policy=policy,
        )
        assert len(matched) == 1 and matched[0]["price"] == pytest.approx(recorded_px)
    else:
        with pytest.raises(_CheckFailed) as exc_info:
            _check_fills_in_bars(
                rec, {}, {}, {day: [(t0, end)]}, price_eps=1e-9,
                fill_model="l2_orderbook", slippage_rate=0.001, l2_books={cid: books},
                verification_policy=policy,
            )
        assert exc_info.value.check_id is ImportCheckId.FILL_OUTSIDE_BAR_RANGE


@pytest.mark.parametrize(
    ("case_id", "fill_model", "liq_qty", "liq_px", "expect_rem"),
    [
        ("partial_l2_ok", "l2_orderbook", 400.0, 90.0, 500.0),
        ("partial_bar_open_ok", "bar_open", 400.0, 90.0, 500.0),
        ("partial_l2_slipped_rejected", "l2_orderbook", 400.0, 89.91, None),
        ("partial_l2_exceeds_depth_rejected", "l2_orderbook", 450.0, 90.0, None),
        ("partial_bar_open_overshoot_rejected", "bar_open", 950.0, 90.0, None),
    ],
)
def test_nere3270_deferred_liquidation_accepts_partial_l2_fill(
    case_id: str, fill_model: str, liq_qty: float, liq_px: float, expect_rem: float | None
) -> None:
    """NERE-3270 R2 P1-2 (I6): liq-open- accepts valid partial reducing IOC fills while enforcing zero-slippage & bounds."""
    from tools.backtest_backends.importer import VerificationPolicy, _BarRow, _CheckFailed, _L2BookSnapshot, _check_fills_in_bars

    cid, day = "SYN.BINANCE", "2026-01-05"
    t0 = pd.Timestamp(day, tz="UTC").value
    t1 = t0 + 60_000_000_000
    t2 = t1 + 60_000_000_000
    books = [
        _L2BookSnapshot(t0, 1, bids=((99.0, 900.0),), asks=((100.0, 900.0),)),
        _L2BookSnapshot(t1, 2, bids=((90.0, 400.0),), asks=((91.0, 400.0),)),
    ]
    b0 = _BarRow(cid, t0, t1, day, 100.0, 100.0, 100.0, 100.0)
    b1 = _BarRow(cid, t1, t2, day, 90.0, 90.0, 90.0, 90.0)
    rows = [
        dict(fill_id=fid, timestamp_utc=pd.Timestamp(ts, tz="UTC"), instrument_id=cid,
             side=side, qty=qty, price=px, multiplier=10.0, fee=0.0, fill_kind=fk)
        for fid, ts, side, qty, px, fk in [
            ("f-0", t0, "BUY", 900.0, 100.1, "regular"), ("liq-open-1", t1, "SELL", liq_qty, liq_px, "liquidation_open"),
        ]
    ]
    rec = SimpleNamespace(
        metadata=SimpleNamespace(backend_id=BackendId.NAUTILUS),
        fills=pa.Table.from_pylist(rows, schema=TABLE_SCHEMAS["fills"]),
    )
    kw = dict(
        price_eps=1e-9, fill_model=fill_model, slippage_rate=0.001, allow_close_liquidation=True,
        l2_books={cid: books} if fill_model == "l2_orderbook" else None,
        verification_policy=VerificationPolicy(allow_liquidation_open=True),
    )
    if expect_rem is not None:
        matched, _ = _check_fills_in_bars(rec, {(cid, t0): b0, (cid, t1): b1}, {cid: [b0, b1]}, {day: [(t0, t2)]}, **kw)
        assert sum(fill["signed_qty"] for fill in matched) == pytest.approx(expect_rem), case_id
    else:
        with pytest.raises(_CheckFailed) as exc_info:
            _check_fills_in_bars(rec, {(cid, t0): b0, (cid, t1): b1}, {cid: [b0, b1]}, {day: [(t0, t2)]}, **kw)
        assert exc_info.value.check_id is ImportCheckId.FILL_OUTSIDE_BAR_RANGE, case_id


def test_nere3272_l2_i5_single_pass_read_count_and_reference_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NERE-3272 Spec-First #1 (I1/I5/I6): single-pass L2+I5 reads orderbook_l2.parquet once and matches 2-pass reference."""
    from tools.backtest_backends._l2_stream import L2OrderbookStream
    from tools.backtest_backends.importer import VerificationPolicy, _reconcile_i5

    day, cid = "2026-03-10", "BTCUSDT.BINANCE"
    t0 = pd.Timestamp(f"{day}T00:00:00Z")
    t1 = pd.Timestamp(f"{day}T04:00:00Z")
    t2 = pd.Timestamp(f"{day}T08:00:00Z")
    t_end = pd.Timestamp("2026-03-11T00:00:00Z")
    slip = 0.001

    def _build_l2(future_ask: float) -> pd.DataFrame:
        return pd.DataFrame([
            # t0 visible at t0: ask 100(x1) + 102(x2); two same-ts fills consume sequentially (1@100, then 1@102).
            dict(instrument_id=cid, timestamp_utc=t0, available_at_utc=t0, sequence=1,
                 bid_prices=[99.0], bid_sizes=[5.0], ask_prices=[100.0, 102.0], ask_sizes=[1.0, 2.0]),
            # Late book: event ts=03:00 but available_at_utc=05:00 -> invisible at t1 (04:00), visible at t2 (08:00).
            dict(instrument_id=cid, timestamp_utc=t0 + pd.Timedelta(hours=3),
                 available_at_utc=t1 + pd.Timedelta(hours=1), sequence=2,
                 bid_prices=[103.0], bid_sizes=[5.0], ask_prices=[104.0], ask_sizes=[5.0]),
            # Future book at t2 (08:00): mutating this must NOT alter historical t0 or t1 I5 reference prices (I1).
            dict(instrument_id=cid, timestamp_utc=t2, available_at_utc=t2, sequence=3,
                 bid_prices=[future_ask - 1.0], bid_sizes=[5.0], ask_prices=[future_ask], ask_sizes=[5.0]),
        ])

    sigs = [
        {"timestamp_utc": f"{day}T00:00:00Z", "session_id": day, "instrument_id": cid, "target_weight": 0.02},
        {"timestamp_utc": f"{day}T04:00:00Z", "session_id": day, "instrument_id": cid, "target_weight": 0.02},
        {"timestamp_utc": f"{day}T08:00:00Z", "session_id": day, "instrument_id": cid, "target_weight": 0.02},
    ]
    env_a = _build_crypto_4h_env(tmp_path / "base", days=(day,), instruments=(cid,), signal_rows=sigs, l2_df=_build_l2(110.0))
    env_b = _build_crypto_4h_env(tmp_path / "fut", days=(day,), instruments=(cid,), signal_rows=sigs, l2_df=_build_l2(500.0))

    def _write_rec(out_dir: Path, env: dict[str, Any], *, tamper_bp: float = 0.0) -> Path:
        p1 = 100.0 * (1.0 + slip) * (1.0 + tamper_bp)
        p2 = 102.0 * (1.0 + slip)
        pnl = (100.0 - p1) + (100.0 - p2)
        return write_execution_record(
            out_dir,
            fills=pa.Table.from_pylist([
                dict(fill_id="f-000001", timestamp_utc=t0, instrument_id=cid, side="BUY", qty=1.0, price=p1, multiplier=1.0, fee=0.0, leg_id=None, spread_group_id=None, fill_kind="regular"),
                dict(fill_id="f-000002", timestamp_utc=t0, instrument_id=cid, side="BUY", qty=1.0, price=p2, multiplier=1.0, fee=0.0, leg_id=None, spread_group_id=None, fill_kind="regular"),
            ], schema=TABLE_SCHEMAS["fills"]),
            daily_positions=pa.Table.from_pylist([dict(session_date=day, instrument_id=cid, qty=2.0)], schema=TABLE_SCHEMAS["daily_positions"]),
            equity=pa.Table.from_pylist([dict(timestamp_utc=t_end, session_date=day, equity=10_000.0 + pnl, pnl=pnl)], schema=TABLE_SCHEMAS["equity"]),
            costs=pa.Table.from_pylist([dict(session_date=day, commission=0.0, slippage=0.1 + 0.102, other=0.0)], schema=TABLE_SCHEMAS["costs"]),
            bundle_hash=env["bundle"].bundle_hash, signal_file_sha256=env["signal_sha"],
            snapshot_manifest_sha256=env["snap"].manifest_sha256, backend_id=BackendId.CRYPTO_PERP_NATIVE,
            backend_version="0.1.0", backend_config_sha256=_CFG_SHA,
        )

    rec_a = _write_rec(tmp_path / "rec_a", env_a)
    rec_b = _write_rec(tmp_path / "rec_b", env_b)
    rec_tamper = _write_rec(tmp_path / "rec_tamper", env_a, tamper_bp=1e-4)  # +1 bp price tamper

    l2_path_a = (env_a["snap"].snapshot_dir / env_a["snap"].manifest.tables["orderbook_l2"]["relpath"]).resolve()
    real_pq_file = pq.ParquetFile
    l2_opens = 0

    def _counting_pq_file(source: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal l2_opens
        if isinstance(source, (str, Path)) and Path(source).resolve() == l2_path_a:
            l2_opens += 1
        return real_pq_file(source, *args, **kwargs)

    monkeypatch.setattr(pq, "ParquetFile", _counting_pq_file)
    imp_a = import_execution_record(
        rec_a, signal_pack=env_a["signal_dir"], snapshot_manifest=env_a["snap"], market_db=env_a["db_path"],
        data_bindings=env_a["bindings"], slot=env_a["slot"], execution_dir=tmp_path / "imp_a",
        options=ImportVerificationOptions(
            initial_capital=10_000.0, fill_model="l2_orderbook", valuation_price_source="mark_price",
            slippage_rate=slip, l2_reference_price="bbo_directional",
        ),
    )
    assert imp_a.ok, imp_a.error
    assert l2_opens == 1, f"Expected single pass over orderbook_l2.parquet, got {l2_opens} opens"

    # Differential parity against explicit 2-pass reference _reconcile_i5(..., l2_stream=L2OrderbookStream(l2_path_a)).
    monkeypatch.undo()
    matched_ref = [
        dict(fill_id="f-000001", fill_kind="regular", instrument_id=cid, session_date=day, ts_ns=t0.value, qty=1.0, signed_qty=1.0, price=100.0 * (1.0 + slip), multiplier=1.0, fee=0.0, l2_consumed=True),
        dict(fill_id="f-000002", fill_kind="regular", instrument_id=cid, session_date=day, ts_ns=t0.value, qty=1.0, signed_qty=1.0, price=102.0 * (1.0 + slip), multiplier=1.0, fee=0.0, l2_consumed=True),
    ]
    _, mark_by_inst = importer_mod._build_mark_bar_index(
        {"mark_and_index_bars": [("mark_and_index_bars", env_a["snap"].manifest.tables["mark_and_index_bars"])]},
        env_a["snap"].snapshot_dir, cal=env_a["slot"].calendar, view="ETH",
    )
    ref_df, ref_sum = _reconcile_i5(
        pd.DataFrame(sigs), {day: {cid: 2.0}}, {day: 10_000.0 - 2.202}, {},
        exact_bars={}, bars_by_inst={}, matched_fills=matched_ref,
        sess_segs={day: [(t0.value, t_end.value)]}, costs_other={}, expected_sessions=[day],
        initial_capital=10_000.0, multipliers={cid: 1.0}, weight_tolerance=0.01, qty_eps=1e-9,
        fill_model="l2_orderbook", l2_stream=L2OrderbookStream(l2_path_a),
        l2_reference_price="bbo_directional", mark_by_inst=mark_by_inst,
        verification_policy=VerificationPolicy(close_liq_l2_cutoff_before_session_end=True, require_full_liquidation=True),
    )
    assert imp_a.reconciliation_table is not None and imp_a.reconciliation_summary == ref_sum
    pd.testing.assert_frame_equal(imp_a.reconciliation_table, ref_df)

    # I1 prefix invariance: future L2 perturbation at t2 does NOT change historical t0/t1 I5 reference prices or deviations.
    imp_b = import_execution_record(
        rec_b, signal_pack=env_b["signal_dir"], snapshot_manifest=env_b["snap"], market_db=env_b["db_path"],
        data_bindings=env_b["bindings"], slot=env_b["slot"], execution_dir=tmp_path / "imp_b",
        options=ImportVerificationOptions(
            initial_capital=10_000.0, fill_model="l2_orderbook", valuation_price_source="mark_price",
            slippage_rate=slip, l2_reference_price="bbo_directional",
        ),
    )
    assert imp_b.ok and imp_b.reconciliation_table is not None
    pd.testing.assert_frame_equal(imp_a.reconciliation_table.iloc[:2], imp_b.reconciliation_table.iloc[:2])

    # 1 bp price tamper MUST be rejected fail-closed.
    imp_tamper = import_execution_record(
        rec_tamper, signal_pack=env_a["signal_dir"], snapshot_manifest=env_a["snap"],
        market_db=env_a["db_path"], data_bindings=env_a["bindings"], slot=env_a["slot"],
        execution_dir=tmp_path / "imp_tamper",
        options=ImportVerificationOptions(
            initial_capital=10_000.0, fill_model="l2_orderbook", valuation_price_source="mark_price",
            slippage_rate=slip, l2_reference_price="bbo_directional",
        ),
    )
    assert not imp_tamper.ok and imp_tamper.failed_check_id == ImportCheckId.FILL_OUTSIDE_BAR_RANGE.value


@pytest.mark.parametrize("forged_id", ["liq-close-999", "liq-open-999", "exp-999"])
@pytest.mark.parametrize("fill_model", ["bar_open", "l2_orderbook"])
def test_nere3272_zero_trust_magic_fill_id_prefix_cannot_bypass_slippage(
    tmp_path: Path, forged_id: str, fill_model: str,
) -> None:
    """NERE-3272 Spec-First #2: forged magic fill_id prefixes cannot bypass regular slippage/price verification."""
    from tools.backtest_backends.importer import VerificationPolicy, _CheckFailed, _L2BookSnapshot, _check_fills_in_bars

    cid, day = "SYN.BINANCE", "2026-01-05"
    t0 = pd.Timestamp(f"{day}T00:00:00Z").value
    t1 = pd.Timestamp(f"{day}T04:00:00Z").value
    t_end = pd.Timestamp("2026-01-06T00:00:00Z").value
    b0 = _BarRow(cid, t0, t1, day, 100.0, 100.0, 100.0, 100.0)
    b1 = _BarRow(cid, t1, t_end, day, 100.0, 100.0, 100.0, 100.0)
    books = {cid: [_L2BookSnapshot(t0, 1, ((100.0, 10.0),), ((100.0, 10.0),))]}
    # Forged zero-slippage SELL at 100.0 (instead of 99.9 under 10bp slippage) using magic prefix with regular/None fill_kind.
    rows = [
        dict(fill_id="f-0", timestamp_utc=pd.Timestamp(t0, tz="UTC"), instrument_id=cid, side="BUY", qty=2.0, price=100.1, multiplier=1.0, fee=0.0, fill_kind="regular"),
        dict(fill_id=forged_id, timestamp_utc=pd.Timestamp(t1, tz="UTC"), instrument_id=cid, side="SELL", qty=2.0, price=100.0, multiplier=1.0, fee=0.0, fill_kind=None),
    ]
    rec = SimpleNamespace(fills=pa.Table.from_pylist(rows, schema=TABLE_SCHEMAS["fills"]))
    with pytest.raises(_CheckFailed) as exc_info:
        _check_fills_in_bars(
            rec, {(cid, t0): b0, (cid, t1): b1}, {cid: [b0, b1]}, {day: [(t0, t_end)]},
            price_eps=1e-9, fill_model=fill_model, slippage_rate=0.001,
            allow_close_liquidation=True, expiries={cid: day},
            l2_books=books if fill_model == "l2_orderbook" else None,
        )
    assert exc_info.value.check_id is ImportCheckId.FILL_OUTSIDE_BAR_RANGE

    # Explicit expiry_settlement fill_kind is also blocked when verifier policy disables allow_expiry_settlement.
    if forged_id == "exp-999" and fill_model == "bar_open":
        exp_rows = [
            dict(fill_id="f-0", timestamp_utc=pd.Timestamp(t0, tz="UTC"), instrument_id=cid, side="BUY", qty=2.0, price=100.1, multiplier=1.0, fee=0.0, fill_kind="regular"),
            dict(fill_id="e-1", timestamp_utc=pd.Timestamp(f"{day}T23:59:59Z"), instrument_id=cid, side="SELL", qty=2.0, price=100.0, multiplier=1.0, fee=0.0, fill_kind="expiry_settlement"),
        ]
        exp_rec = SimpleNamespace(fills=pa.Table.from_pylist(exp_rows, schema=TABLE_SCHEMAS["fills"]))
        with pytest.raises(_CheckFailed) as exp_exc:
            _check_fills_in_bars(
                exp_rec, {(cid, t0): b0}, {cid: [b0]}, {day: [(t0, t_end)]},
                price_eps=1e-9, fill_model="bar_open", slippage_rate=0.001, expiries={cid: day},
                verification_policy=VerificationPolicy(allow_expiry_settlement=False),
            )
        assert exp_exc.value.check_id is ImportCheckId.FILL_OUTSIDE_BAR_RANGE

    # Anchored loss report write rejects protected paths without pre-creating directories.
    if forged_id == "liq-close-999" and fill_model == "bar_open":
        out_dir = tmp_path / "loss_out"
        out_dir.mkdir()
        prot_rep = out_dir / importer_mod.LOSS_REPORT_FILENAME
        prot_rep.write_text("protected", encoding="utf-8")
        dummy_rec = SimpleNamespace(metadata=SimpleNamespace(
            bundle_hash="a" * 64, signal_file_sha256="b" * 64, snapshot_manifest_sha256="c" * 64,
            backend_id=BackendId.CRYPTO_PERP_NATIVE, backend_version="0.1.0",
        ))
        with pytest.raises(ValueError):
            importer_mod._write_loss_report(
                out_dir, dummy_rec, pd.DataFrame({"x": [1.0]}),
                importer_mod.ExecutionLossSummary(0, 0, None, None, 0, 0.01, 0.0),
                protected=(prot_rep,),
            )


@pytest.mark.parametrize("use_dir_fd", [True, False])
def test_nere3272_r1_p0_1_loss_report_anchored_dir_no_pre_mkdir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, use_dir_fd: bool,
) -> None:
    """NERE-3272 R1 P0-1: _write_loss_report validates raw path & protected boundary before anchored dir creation."""
    from tools.backtest_backends import _reconcile_i5 as reconcile_i5_mod

    monkeypatch.setattr(reconcile_i5_mod, "supports_anchored_dir_fd", lambda: use_dir_fd)
    dummy_rec = SimpleNamespace(metadata=SimpleNamespace(
        bundle_hash="a" * 64, signal_file_sha256="b" * 64, snapshot_manifest_sha256="c" * 64,
        backend_id=BackendId.CRYPTO_PERP_NATIVE, backend_version="0.1.0",
    ))
    summary = importer_mod.ExecutionLossSummary(0, 0, None, None, 0, 0.01, 0.0)
    dev_df = pd.DataFrame({"x": [1.0]})

    # 1) Non-existent child under a protected directory must be rejected WITHOUT creating it.
    prot_dir = tmp_path / f"protected_{use_dir_fd}"
    prot_dir.mkdir()
    nested = prot_dir / "nested"
    with pytest.raises(ValueError):
        importer_mod._write_loss_report(nested, dummy_rec, dev_df, summary, protected=(prot_dir,))
    assert not nested.exists()

    # 2) Raw symlink parent must be rejected BEFORE resolve/mkdir.
    real_parent = tmp_path / f"real_parent_{use_dir_fd}"
    real_parent.mkdir()
    link_parent = tmp_path / f"link_parent_{use_dir_fd}"
    link_parent.symlink_to(real_parent)
    with pytest.raises(ValueError, match="symlink"):
        importer_mod._write_loss_report(link_parent / "child", dummy_rec, dev_df, summary, protected=())
    assert not (real_parent / "child").exists()

    # 3) Valid non-existent directory is created through anchored primitives and both files bind to its verified identity.
    seen_under_ids: list[tuple[int, int] | None] = []
    real_write = reconcile_i5_mod.write_bytes_anchored

    def _spy_write(*args: Any, **kwargs: Any) -> Path:
        seen_under_ids.append(kwargs.get("expected_under_id"))
        return real_write(*args, **kwargs)

    monkeypatch.setattr(reconcile_i5_mod, "write_bytes_anchored", _spy_write)
    ok_dir = tmp_path / f"ok_{use_dir_fd}" / "sub"
    rep_path, dev_path = importer_mod._write_loss_report(ok_dir, dummy_rec, dev_df, summary, protected=(prot_dir,))
    assert rep_path.is_file() and dev_path.is_file()
    assert len(seen_under_ids) == 2 and seen_under_ids[0] is not None and seen_under_ids[0] == seen_under_ids[1]


def test_nere3272_r1_p1_1_same_time_numeric_fill_sequence() -> None:
    """NERE-3272 R1 P1-1: preserve numeric fill_id ordering for same-timestamp L2 fills without magic prefix checks."""
    from tools.backtest_backends.importer import _L2BookSnapshot, _check_fills_in_bars, _fill_id_sort_key

    inst, day = "SYN.EXAMPLE", "2026-03-10"
    ts = pd.Timestamp(day, tz="UTC")
    fills = pa.Table.from_pylist([
        dict(fill_id=fid, timestamp_utc=ts, instrument_id=inst, side="BUY",
             qty=1.0, price=px, multiplier=1.0, fee=0.0, fill_kind="regular")
        for fid, px in [("f-2", 100.0), ("f-10", 102.0)]
    ], schema=TABLE_SCHEMAS["fills"])
    books = {inst: [_L2BookSnapshot(ts.value, 1, ((99.0, 3.0),), ((100.0, 1.0), (102.0, 1.0)))]}
    matched, _ = _check_fills_in_bars(
        SimpleNamespace(fills=fills), {}, {}, {day: [(ts.value, ts.value + 100)]},
        price_eps=1e-9, fill_model="l2_orderbook", l2_books=books,
    )
    assert [row["fill_id"] for row in matched] == ["f-2", "f-10"]
    assert _fill_id_sort_key("liq-close-2", "liquidation_close") < _fill_id_sort_key("liq-close-10", "liquidation_close")


def test_nere3272_r1_p1_3_i5_l2_parity_across_closed_gap() -> None:
    """NERE-3272 R1 P1-3: single-pass L2BookMirror matches 2-pass L2OrderbookStream across a closed-market gap."""
    from tools.backtest_backends.importer import (
        L2BookMirror, L2OrderbookStream, VerificationPolicy, _L2BookSnapshot, _check_fills_in_bars,
    )

    t = pd.Timestamp("2026-03-10", tz="UTC").value
    inst, d0, d1 = "SYN", "2026-03-10", "2026-03-11"
    segs = {d0: [(t, t + 10)], d1: [(t + 20, t + 30)]}
    books = {inst: [
        _L2BookSnapshot(t + dt, i, ((bid, 2.0),), ((ask, 2.0),), t + av)
        for i, dt, av, bid, ask in [(1, 0, 0, 90.0, 100.0), (2, 5, 15, 95.0, 96.0), (3, 18, 21, 999.0, 1000.0)]
    ]}
    fills = pa.Table.from_pylist([
        dict(fill_id=side, timestamp_utc=pd.Timestamp(t + dt, tz="UTC"),
             instrument_id=inst, side=side, qty=1.0, price=px, multiplier=1.0, fee=0.0, fill_kind=kind)
        for dt, side, px, kind in [(0, "BUY", 100.0, "regular"), (10, "SELL", 90.0, "liquidation_close")]
    ], schema=TABLE_SCHEMAS["fills"])
    policy, mirror, tops = VerificationPolicy(close_liq_l2_cutoff_before_session_end=True), L2BookMirror(), {}
    matched, _ = _check_fills_in_bars(
        SimpleNamespace(fills=fills), {}, {}, segs, price_eps=1e-9,
        fill_model="l2_orderbook", allow_close_liquidation=True,
        l2_stream=L2OrderbookStream(books, mirror=mirror),
        verification_policy=policy, i5_capture_ts=[t + 20], i5_mirror=mirror, i5_snapshots_out=tops,
    )
    inputs = (
        pd.DataFrame([dict(timestamp_utc=pd.Timestamp(t + 20, tz="UTC"), session_id=d1, instrument_id=inst, target_weight=-0.1)]),
        {d0: {}, d1: {}}, {d0: 990.0}, {},
    )
    opts = dict(
        exact_bars={}, bars_by_inst={}, matched_fills=matched, sess_segs=segs, costs_other={},
        expected_sessions=[d0, d1], initial_capital=1000.0, multipliers={inst: 1.0}, weight_tolerance=0.01,
        qty_eps=1e-9, fill_model="l2_orderbook", verification_policy=policy,
    )
    single, ssum = _reconcile_i5(*inputs, **opts, l2_i5_snapshots=tops)
    double, dsum = _reconcile_i5(*inputs, **opts, l2_stream=L2OrderbookStream(books))
    pd.testing.assert_frame_equal(single, double)
    assert ssum == dsum and (single.iloc[0]["price"], single.iloc[0]["actual_qty"]) == (95.0, 0.0)


def test_nere3276_import_verification_options_frozen_and_fail_closed(tmp_path: Path) -> None:
    """NERE-3276: ImportVerificationOptions is deeply frozen, rejects legacy flat kwargs & mutable spoofing."""
    from dataclasses import FrozenInstanceError

    src_mr = {"RB2505.SHFE": 0.1}
    src_slip = {"RB2505.SHFE": {"BUY": 0.001, "SELL": 0.002}}
    src_hours = [0, 8, 16]
    opts = ImportVerificationOptions(
        initial_capital=_CAP, margin_rates=src_mr, slippage_overrides=src_slip, funding_settlement_hours=src_hours,
    )
    # 1) Frozen dataclass forbids attribute mutation.
    with pytest.raises(FrozenInstanceError):
        opts.initial_capital = 1.0  # type: ignore[misc]
    # 2) Nested mappings and sequences are isolated & read-only.
    src_mr["RB2505.SHFE"] = 0.99
    src_slip["RB2505.SHFE"]["BUY"] = 0.99
    src_hours.append(20)
    assert opts.margin_rates is not None and opts.margin_rates["RB2505.SHFE"] == 0.1
    assert opts.slippage_overrides is not None and opts.slippage_overrides["RB2505.SHFE"]["BUY"] == 0.001
    assert opts.funding_settlement_hours == (0, 8, 16)
    with pytest.raises(TypeError):
        opts.margin_rates["RB2505.SHFE"] = 0.5  # type: ignore[index]
    with pytest.raises(TypeError):
        opts.slippage_overrides["RB2505.SHFE"]["BUY"] = 0.5  # type: ignore[index]
    # 3) dataclasses.replace preserves deep immutability; mutable VerificationPolicy spoof rejected.
    opts2 = replace(opts, leverage=2.0)
    assert opts2.leverage == 2.0 and opts2.funding_settlement_hours == (0, 8, 16)
    with pytest.raises(TypeError):
        ImportVerificationOptions(verification_policy=SimpleNamespace(allow_expiry_settlement=True))  # type: ignore[arg-type]
    # 4) No legacy 36-param shim and no mutable options spoofing; tampered record still fails closed.
    env = _build_env(tmp_path)
    rec_bad = _write_record(tmp_path / "rec_bad", env, price_ov=(0, 3021.0))
    with pytest.raises(TypeError):
        import_execution_record(
            rec_bad, signal_pack=env["signal_dir"], snapshot_manifest=env["snap"],
            data_bindings=env["bindings"], slot=env["slot"], initial_capital=_CAP,  # type: ignore[call-arg]
        )
    with pytest.raises(TypeError):
        import_execution_record(
            rec_bad, signal_pack=env["signal_dir"], snapshot_manifest=env["snap"],
            data_bindings=env["bindings"], slot=env["slot"], options=SimpleNamespace(initial_capital=_CAP),  # type: ignore[arg-type]
        )
    res = import_execution_record(
        rec_bad, signal_pack=env["signal_dir"], snapshot_manifest=env["snap"],
        data_bindings=env["bindings"], slot=env["slot"], options=ImportVerificationOptions(initial_capital=_CAP),
    )
    assert not res.ok and res.failed_check_id == ImportCheckId.FILL_OUTSIDE_BAR_RANGE.value


def test_nere3276_external_import_guide_example_matches_public_signature() -> None:
    """NERE-3276 R1 P1: CUSTOM_MARKET_AND_DEPLOY_GUIDE external import snippet binds cleanly to public signatures."""
    import ast
    from inspect import signature

    guide = (Path(__file__).resolve().parents[1] / "docs/CUSTOM_MARKET_AND_DEPLOY_GUIDE.md").read_text(encoding="utf-8")
    assert "options=ImportVerificationOptions(initial_capital=...)" in guide
    example = next(block for block in guide.split("~~~python\n") if "result = import_execution_record(" in block)
    tree = ast.parse(example.split("~~~", 1)[0])
    calls = {
        node.func.id: node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        and node.func.id in ("import_execution_record", "ImportVerificationOptions")
    }
    assert set(calls) == {"import_execution_record", "ImportVerificationOptions"}
    for name, fn in (("import_execution_record", import_execution_record), ("ImportVerificationOptions", ImportVerificationOptions)):
        call = calls[name]
        signature(fn).bind(*([None] * len(call.args)), **{kw.arg: None for kw in call.keywords})


def test_liquidation_open_label_cannot_bypass_slippage() -> None:
    """NERE-3286 CB-G2-5 (Opus B1): untrusted fill_kind='liquidation_open' cannot bypass bar_open slippage under default VerificationPolicy."""
    from tools.backtest_backends import _checks_fills as cf

    def _f(fid: str, ts: int, side: str, q: float, px: float, k: str) -> dict[str, Any]:
        return dict(
            fill_id=fid, timestamp_utc=ts, instrument_id="RB2605.SHFE", side=side, qty=q, price=px,
            multiplier=10.0, fee=0.0, leg_id=None, spread_group_id=None, fill_kind=k,
        )

    a, s = "RB2605.SHFE", "2026-01-05"
    b0 = cf._BarRow(a, 100, 200, s, 99.0, 101.0, 100.0, 100.0)
    b1 = cf._BarRow(a, 200, 300, s, 99.0, 101.0, 100.0, 100.0)
    rows = [_f("f-000001", 100, "BUY", 10.0, 100.1, "regular"), _f("f-000002", 200, "SELL", 4.0, 100.0, "liquidation_open")]
    rec = SimpleNamespace(fills=pa.Table.from_pylist(rows, schema=TABLE_SCHEMAS["fills"]))
    with pytest.raises(importer_mod._CheckFailed) as exc_info:
        cf._check_fills_in_bars(
            rec, {(a, 100): b0, (a, 200): b1}, {a: [b0, b1]}, {s: [(100, 300)]},
            price_eps=1e-9, allow_close_liquidation=True, fill_model="bar_open", slippage_rate=0.001,
        )
    assert exc_info.value.check_id is ImportCheckId.FILL_OUTSIDE_BAR_RANGE


@pytest.mark.parametrize(
    ("case_id", "liq_kind", "mmr_map", "explicit_open_policy", "expected_check"),
    [
        ("open_no_mmr_blocked_at_fill", "liquidation_open", None, False, ImportCheckId.FILL_OUTSIDE_BAR_RANGE.value),
        ("open_with_mmr_no_breach_blocked", "liquidation_open", {"RB2505.SHFE": 0.08, "RB2510.SHFE": 0.08}, True, ImportCheckId.EQUITY_MISMATCH.value),
        ("close_no_mmr_blocked", "liquidation_close", None, False, ImportCheckId.EQUITY_MISMATCH.value),
        ("close_with_mmr_no_breach_blocked", "liquidation_close", {"RB2505.SHFE": 0.08, "RB2510.SHFE": 0.08}, False, ImportCheckId.EQUITY_MISMATCH.value),
    ],
)
def test_nere3286_bar_close_liquidation_labels_require_independent_mmr_breach(
    tmp_path: Path,
    case_id: str,
    liq_kind: str,
    mmr_map: dict[str, float] | None,
    explicit_open_policy: bool,
    expected_check: str,
) -> None:
    """NERE-3286 CB-G2-5 (Opus B1 + PE1): forged liquidation_open and liquidation_close fills fail closed under bar_close valuation."""
    from tools.backtest_backends.importer import VerificationPolicy

    env = _build_env(tmp_path)
    opens, closes = env["opens"], env["closes"]
    slip = 0.001
    # S0 open=2990, close=3000 -> BUY 2 @ 2990*1.001 (eq ~1,000,140 >> maint ~4,800, zero MMR breach).
    # S1 open=3005, close=3020 -> forge SELL as liquidation_open @ 3005 (0 slip) or liquidation_close @ 3000 (S0 close).
    buy_px = 2990.0 * (1.0 + slip)
    if liq_kind == "liquidation_open":
        liq_ts, liq_qty, liq_px = opens[_S1], 1.0, 3005.0
        dp_rows = [
            {"session_date": _S0, "instrument_id": "RB2505.SHFE", "qty": 2.0},
            {"session_date": _S1, "instrument_id": "RB2505.SHFE", "qty": 1.0},
            {"session_date": _S2, "instrument_id": "RB2505.SHFE", "qty": 1.0},
        ]
        pnl0 = 2.0 * (3000.0 - buy_px) * 10.0
        pnl1 = 2.0 * (3020.0 - 3000.0) * 10.0 - 1.0 * (3020.0 - liq_px) * 10.0
        pnl2 = 1.0 * (3030.0 - 3020.0) * 10.0
    else:
        liq_ts, liq_qty, liq_px = closes[_S0], 2.0, 3000.0
        dp_rows = [{"session_date": _S0, "instrument_id": "RB2505.SHFE", "qty": 0.0}]
        pnl0 = 2.0 * (3000.0 - buy_px) * 10.0
        pnl1, pnl2 = 0.0, 0.0
    fills = pa.Table.from_pylist([
        {"fill_id": "f-000001", "timestamp_utc": opens[_S0], "instrument_id": "RB2505.SHFE", "side": "BUY", "qty": 2.0, "price": buy_px, "multiplier": 10.0, "fee": 0.0, "leg_id": None, "spread_group_id": None, "fill_kind": "regular"},
        {"fill_id": "liq-000002", "timestamp_utc": liq_ts, "instrument_id": "RB2505.SHFE", "side": "SELL", "qty": liq_qty, "price": liq_px, "multiplier": 10.0, "fee": 0.0, "leg_id": None, "spread_group_id": None, "fill_kind": liq_kind},
    ], schema=TABLE_SCHEMAS["fills"])
    eq_vals = [_CAP + pnl0, _CAP + pnl0 + pnl1, _CAP + pnl0 + pnl1 + pnl2]
    eq_tbl = pa.table({"timestamp_utc": [closes[_S0], closes[_S1], closes[_S2]], "session_date": [_S0, _S1, _S2], "equity": eq_vals, "pnl": [pnl0, pnl1, pnl2]}, schema=TABLE_SCHEMAS["equity"])
    costs = pa.table({"session_date": [_S0, _S1, _S2], "commission": [0.0, 0.0, 0.0], "slippage": [abs(buy_px - 2990.0) * 20.0, 0.0, 0.0], "other": [0.0, 0.0, 0.0]}, schema=TABLE_SCHEMAS["costs"])
    rec_dir = write_execution_record(
        tmp_path / f"rec_{case_id}", fills=fills,
        daily_positions=pa.Table.from_pylist(dp_rows, schema=TABLE_SCHEMAS["daily_positions"]),
        equity=eq_tbl, costs=costs, bundle_hash=env["bundle_hash"], signal_file_sha256=env["signal_sha"],
        snapshot_manifest_sha256=env["snap"].manifest_sha256, backend_id=BackendId.NAUTILUS,
        backend_version="1.231.0", backend_config_sha256=_CFG_SHA,
    )
    res = import_execution_record(
        rec_dir, signal_pack=env["signal_dir"], snapshot_manifest=env["snap"],
        data_bindings=env["bindings"], slot=env["slot"], execution_dir=tmp_path / f"imp_{case_id}",
        options=ImportVerificationOptions(
            initial_capital=_CAP, fill_model="bar_open", slippage_rate=slip,
            allow_close_liquidation=True, maintenance_margin_rates=mmr_map,
            verification_policy=VerificationPolicy(allow_liquidation_open=True) if explicit_open_policy else None,
        ),
    )
    assert not res.ok and res.failed_check_id == expected_check, f"{case_id}: got ok={res.ok}, check={res.failed_check_id}, err={res.error}"


@pytest.mark.parametrize(
    ("case_id", "initial_capital", "liquidation_kind", "expect_ok"),
    [
        ("unheld_contract_close_triggers_deferred_open", 52.0, "liquidation_open", True),
        ("exact_mmr_equality_rejected_for_close_liq", 55.0, "liquidation_close", False),
    ],
)
def test_nere3286_bar_close_liquidation_trigger_boundaries(
    case_id: str, initial_capital: float, liquidation_kind: str, expect_ok: bool,
) -> None:
    """NERE-3286 R1 P1-1 & P1-2 (CB-G2-5 / I6): unheld contract close triggers venue MMR check; equality eq==mmr is not a breach."""
    from tools.backtest_backends._checks_ledger import _check_bar_close_liquidations
    from tools.backtest_backends._contract_specs import _CheckFailed

    day = "2026-01-05"
    common = dict(session_date=day, instrument_id="A", multiplier=1.0, fee=0.0)
    if liquidation_kind == "liquidation_open":
        fills = [
            dict(common, fill_id="f-20", ts_ns=20, fill_kind="regular", signed_qty=1.0, price=100.0),
            dict(common, fill_id="f-40", ts_ns=40, fill_kind="liquidation_open", signed_qty=-1.0, price=100.0),
        ]
        bars = {
            "A": [
                _BarRow("A", 0, 10, day, 50.0, 50.0, 50.0, 50.0),
                _BarRow("A", 20, 30, day, 100.0, 100.0, float("nan"), 100.0),
                _BarRow("A", 40, 50, day, 100.0, 100.0, 100.0, 100.0),
            ],
            "B": [_BarRow("B", 20, 30, day, 100.0, 100.0, 100.0, 100.0)],
        }
    else:
        fills = [
            dict(common, fill_id="buy", ts_ns=20, fill_kind="regular", signed_qty=1.0, price=100.0),
            dict(common, fill_id="sell", ts_ns=30, fill_kind="liquidation_close", signed_qty=-1.0, price=50.0),
        ]
        bars = {"A": [_BarRow("A", 20, 30, day, 50.0, 100.0, 50.0, 100.0)]}

    if expect_ok:
        _check_bar_close_liquidations(
            fills, {}, bars, expected_sessions=[day], initial_capital=initial_capital,
            multipliers={"A": 1.0}, maintenance_margin_rates={"A": 0.1}, equity_atol=1e-9, qty_eps=1e-9,
        )
    else:
        with pytest.raises(_CheckFailed) as exc_info:
            _check_bar_close_liquidations(
                fills, {}, bars, expected_sessions=[day], initial_capital=initial_capital,
                multipliers={"A": 1.0}, maintenance_margin_rates={"A": 0.1}, equity_atol=1e-9, qty_eps=1e-9,
            )
        assert exc_info.value.check_id is ImportCheckId.EQUITY_MISMATCH, case_id


@pytest.fixture(scope="module")
def _nere3318_env(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    return _build_env(tmp_path_factory.mktemp("nere3318_env"))


@pytest.mark.parametrize(
    ("case_id", "deduction_kind", "liq_kind"),
    [
        ("costs_other_liq_close", "costs_other", "liquidation_close"),
        ("costs_other_liq_open", "costs_other", "liquidation_open"),
        ("non_funding_cf_other_liq_close", "cf_other", "liquidation_close"),
        ("non_funding_cf_interest_liq_open", "cf_interest", "liquidation_open"),
        ("unverified_funding_cf_liq_close", "cf_funding", "liquidation_close"),
        ("unverified_liq_cf_liq_close", "cf_liquidation", "liquidation_close"),
    ],
)
def test_nere3318_bar_close_liquidation_rejects_unverified_deductions(
    tmp_path: Path, _nere3318_env: dict[str, Any], case_id: str, deduction_kind: str, liq_kind: str,
) -> None:
    """NERE-3318 CB-G2-5 (I6): internally balanced forged costs.other or unverified cashflows cannot fabricate bar_close MMR breaches."""
    env = _nere3318_env
    opens, closes = env["opens"], env["closes"]
    slip, forge_ded = 0.001, 996_000.0
    buy_px = 2990.0 * (1.0 + slip)
    # Without forge_ded, equity ~1,000,140 >> maint ~4,800 (zero market breach).
    # forge_ded balances equity & pnl so _check_equity_mtm passes, leaving _check_bar_close_liquidations as the zero-trust guard.
    cf_rows: list[dict[str, Any]] = []
    other_s0 = forge_ded if deduction_kind == "costs_other" else 0.0
    if deduction_kind.startswith("cf_"):
        cf_rows.append({
            "cashflow_id": f"forge-{deduction_kind}", "timestamp_utc": opens[_S0], "session_date": _S0,
            "instrument_id": "RB2505.SHFE", "venue": "SHFE", "kind": deduction_kind.removeprefix("cf_"),
            "amount": -forge_ded, "currency": "CNY", "fx_rate_to_base": 1.0,
        })
    if deduction_kind == "costs_other":
        # costs.other on _S0 hits wallet at end of _S0 -> would fabricate breach at closes[_S1] (close liq on _S1 or deferred open on _S2).
        if liq_kind == "liquidation_close":
            liq_ts, liq_qty, liq_px = closes[_S1], 2.0, 3020.0
            dp_rows = [
                {"session_date": _S0, "instrument_id": "RB2505.SHFE", "qty": 2.0},
                {"session_date": _S1, "instrument_id": "RB2505.SHFE", "qty": 0.0},
            ]
            pnl0 = 2.0 * (3000.0 - buy_px) * 10.0 - forge_ded
            pnl1 = 2.0 * (3020.0 - 3000.0) * 10.0
            pnl2 = 0.0
        else:
            liq_ts, liq_qty, liq_px = opens[_S2], 1.0, 3020.0
            dp_rows = [
                {"session_date": _S0, "instrument_id": "RB2505.SHFE", "qty": 2.0},
                {"session_date": _S1, "instrument_id": "RB2505.SHFE", "qty": 2.0},
                {"session_date": _S2, "instrument_id": "RB2505.SHFE", "qty": 1.0},
            ]
            pnl0 = 2.0 * (3000.0 - buy_px) * 10.0 - forge_ded
            pnl1 = 2.0 * (3020.0 - 3000.0) * 10.0
            pnl2 = 2.0 * (3030.0 - 3020.0) * 10.0 - 1.0 * (3030.0 - liq_px) * 10.0
    elif liq_kind == "liquidation_close":
        liq_ts, liq_qty, liq_px = closes[_S0], 2.0, 3000.0
        dp_rows = [{"session_date": _S0, "instrument_id": "RB2505.SHFE", "qty": 0.0}]
        pnl0 = 2.0 * (3000.0 - buy_px) * 10.0 - forge_ded
        pnl1, pnl2 = 0.0, 0.0
    else:
        liq_ts, liq_qty, liq_px = opens[_S1], 1.0, 3005.0
        dp_rows = [
            {"session_date": _S0, "instrument_id": "RB2505.SHFE", "qty": 2.0},
            {"session_date": _S1, "instrument_id": "RB2505.SHFE", "qty": 1.0},
            {"session_date": _S2, "instrument_id": "RB2505.SHFE", "qty": 1.0},
        ]
        pnl0 = 2.0 * (3000.0 - buy_px) * 10.0 - forge_ded
        pnl1 = 2.0 * (3020.0 - 3000.0) * 10.0 - 1.0 * (3020.0 - liq_px) * 10.0
        pnl2 = 1.0 * (3030.0 - 3020.0) * 10.0

    fills = pa.Table.from_pylist([
        {"fill_id": "f-000001", "timestamp_utc": opens[_S0], "instrument_id": "RB2505.SHFE", "side": "BUY", "qty": 2.0, "price": buy_px, "multiplier": 10.0, "fee": 0.0, "leg_id": None, "spread_group_id": None, "fill_kind": "regular"},
        {"fill_id": "liq-000002", "timestamp_utc": liq_ts, "instrument_id": "RB2505.SHFE", "side": "SELL", "qty": liq_qty, "price": liq_px, "multiplier": 10.0, "fee": 0.0, "leg_id": None, "spread_group_id": None, "fill_kind": liq_kind},
    ], schema=TABLE_SCHEMAS["fills"])
    eq_vals = [_CAP + pnl0, _CAP + pnl0 + pnl1, _CAP + pnl0 + pnl1 + pnl2]
    eq_tbl = pa.table({"timestamp_utc": [closes[_S0], closes[_S1], closes[_S2]], "session_date": [_S0, _S1, _S2], "equity": eq_vals, "pnl": [pnl0, pnl1, pnl2]}, schema=TABLE_SCHEMAS["equity"])
    costs = pa.table({"session_date": [_S0, _S1, _S2], "commission": [0.0, 0.0, 0.0], "slippage": [abs(buy_px - 2990.0) * 20.0, 0.0, 0.0], "other": [other_s0, 0.0, 0.0]}, schema=TABLE_SCHEMAS["costs"])
    cfs_tbl = pa.Table.from_pylist(cf_rows, schema=TABLE_SCHEMAS["cashflows"]) if cf_rows else TABLE_SCHEMAS["cashflows"].empty_table()
    rec_dir = write_execution_record(
        tmp_path / f"rec_{case_id}", fills=fills,
        daily_positions=pa.Table.from_pylist(dp_rows, schema=TABLE_SCHEMAS["daily_positions"]),
        equity=eq_tbl, costs=costs, cashflows=cfs_tbl,
        bundle_hash=env["bundle_hash"], signal_file_sha256=env["signal_sha"],
        snapshot_manifest_sha256=env["snap"].manifest_sha256, backend_id=BackendId.NAUTILUS,
        backend_version="1.231.0", backend_config_sha256=_CFG_SHA,
    )
    res = import_execution_record(
        rec_dir, signal_pack=env["signal_dir"], snapshot_manifest=env["snap"],
        data_bindings=env["bindings"], slot=env["slot"], execution_dir=tmp_path / f"imp_{case_id}",
        options=ImportVerificationOptions(
            initial_capital=_CAP, fill_model="bar_open", slippage_rate=slip,
            allow_close_liquidation=True,
            maintenance_margin_rates={"RB2505.SHFE": 0.08, "RB2510.SHFE": 0.08},
        ),
    )
    assert not res.ok and res.failed_check_id == ImportCheckId.EQUITY_MISMATCH.value, (
        f"{case_id}: expected fail-closed EQUITY_MISMATCH, got ok={res.ok}, check={res.failed_check_id}, err={res.error}"
    )


def test_nere3318_bar_close_liquidation_accepts_verified_funding_and_liq_fee() -> None:
    """NERE-3318 CB-G2-5 (I6): verified funding (funding_verified=True) and verified liquidation fee (liquidation_fee_rate) remain accepted."""
    from tools.backtest_backends._checks_ledger import _check_bar_close_liquidations
    from tools.backtest_backends._contract_specs import _CheckFailed

    day = "2026-01-05"
    fills = [
        dict(session_date=day, instrument_id="A", multiplier=1.0, fee=0.0, fill_id="buy", ts_ns=10, fill_kind="regular", qty=1.0, signed_qty=1.0, price=100.0),
        dict(session_date=day, instrument_id="A", multiplier=1.0, fee=0.0, fill_id="liq", ts_ns=30, fill_kind="liquidation_close", qty=1.0, signed_qty=-1.0, price=50.0),
    ]
    bars = {"A": [_BarRow("A", 10, 30, day, 50.0, 100.0, 50.0, 100.0)]}
    # Verified funding (-6.0 at ts=20) pushes equity from 60 -> 54 - 50 = 4 < maint 5.0; verified liquidation fee (-0.25 at ts=30) matches 50*0.005.
    cfs = {day: [
        dict(cashflow_id="cf-fund", ts_ns=20, session_date=day, instrument_id="A", venue=None, kind="funding", base_amount=-6.0),
        dict(cashflow_id="cf-liq", ts_ns=30, session_date=day, instrument_id="A", venue=None, kind="liquidation", base_amount=-0.25),
    ]}
    _check_bar_close_liquidations(
        fills, cfs, bars, expected_sessions=[day], initial_capital=60.0,
        multipliers={"A": 1.0}, maintenance_margin_rates={"A": 0.1}, equity_atol=1e-9, qty_eps=1e-9,
        liquidation_fee_rate=0.005, funding_verified=True,
    )
    # Without funding_verified=True or without liquidation_fee_rate, the same cashflows fail closed.
    for kw in (dict(liquidation_fee_rate=0.005, funding_verified=False), dict(liquidation_fee_rate=None, funding_verified=True)):
        with pytest.raises(_CheckFailed) as exc_info:
            _check_bar_close_liquidations(
                fills, cfs, bars, expected_sessions=[day], initial_capital=60.0,
                multipliers={"A": 1.0}, maintenance_margin_rates={"A": 0.1}, equity_atol=1e-9, qty_eps=1e-9, **kw,
            )
        assert exc_info.value.check_id is ImportCheckId.EQUITY_MISMATCH


@pytest.mark.parametrize("artifact_fmt", ["json", "csv_string", "parquet_string", "parquet_tz_dtype"])
@pytest.mark.parametrize(
    ("ts_value", "tz_col", "expect_ok"),
    [
        ("2026-01-10T23:00:00-05:00", "America/New_York", False),
        ("2026-01-11T01:00:00+08:00", "Asia/Shanghai", True),
        ("2026-01-10T23:59:59Z", "UTC", True),
        ("2026-01-11T00:00:00Z", "UTC", False),
    ],
    ids=["c1_minus05_utc11_reject", "c2_plus08_utc10_accept", "c3_z_utc10_accept", "c3_z_utc11_reject"],
)
def test_nere3290_c1_c2_c3_remote_bundle_tz_offset_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    artifact_fmt: str, ts_value: str, tz_col: str, expect_ok: bool,
) -> None:
    """NERE-3290 C1/C2/C3 (I1): remote-bundle verify/import normalize tz-aware dates to UTC across JSON/CSV/Parquet."""
    from tools.remote.bundle_import import import_bundle, verify_bundle
    from tools.remote.contracts import BundleVerificationError, ResultBundle, SnapshotFileEntry
    from tools.remote.manifest import compute_bundle_sha256, sha256_file as remote_sha256, write_result_bundle

    monkeypatch.delenv("ALPHAKILN_DISABLE_REMOTE", raising=False)
    bdir = tmp_path / f"bnd_{artifact_fmt}"
    bdir.mkdir(parents=True)
    if artifact_fmt == "json":
        rel = "metrics.json"
        (bdir / rel).write_text(json.dumps({"timestamp_utc": ts_value, "score": 1.0}), encoding="utf-8")
    elif artifact_fmt == "csv_string":
        rel = "signals.csv"
        (bdir / rel).write_text(f"timestamp_utc,val\n{ts_value},1.0\n", encoding="utf-8")
    elif artifact_fmt == "parquet_string":
        rel = "signals_str.parquet"
        pq.write_table(pa.Table.from_pandas(pd.DataFrame({"timestamp_utc": [ts_value], "val": [1.0]}), preserve_index=False), bdir / rel)
    else:
        rel = "signals_tz.parquet"
        ts_idx = pd.DatetimeIndex([ts_value]).tz_convert(tz_col)
        pq.write_table(pa.Table.from_pandas(pd.DataFrame({"timestamp_utc": ts_idx, "val": [1.0]}), preserve_index=False), bdir / rel)

    entry = SnapshotFileEntry(
        relpath=rel, sha256=remote_sha256(bdir / rel), size_bytes=(bdir / rel).stat().st_size, role="artifact",
    )
    ctx = {"command": "remote-test"}
    draft = ResultBundle(
        bundle_id=f"bnd-{artifact_fmt}", job_id="job-tz", bundle_sha256="0" * 64,
        source_hash="a" * 64, binding_hash=None, profile_hash=None, output_context=ctx,
        date_window={"start": "2026-01-01", "feature_end": "2026-01-10", "label_end": "2026-01-10"},
        staging_db_relpath=None, artifacts=(entry,), runtime_metadata={},
    )
    bundle = replace(draft, bundle_sha256=compute_bundle_sha256(draft))
    write_result_bundle(bdir / "bundle.json", bundle)
    (bdir / "COMPLETE").write_text("ok\n", encoding="utf-8")

    kw = dict(
        expected_source_hash="a" * 64, expected_binding_hash=None, expected_profile_hash=None,
        expected_output_context=ctx, max_feature_end="2026-01-10",
    )
    res = verify_bundle(bdir, **kw)
    if expect_ok:
        assert res.ok, res.errors
        imp = import_bundle(bdir, tmp_path / "dest", **kw)
        assert imp["ok"] is True
    else:
        assert not res.ok
        assert any("artifact_date_exceeds_feature_end" in err and "2026-01-11>2026-01-10" in err for err in res.errors)
        with pytest.raises(BundleVerificationError, match="artifact_date_exceeds_feature_end"):
            import_bundle(bdir, tmp_path / "dest", **kw)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("2026-01-10", "2026-01-10"),
        ("2026-01-10T23:00:00", "2026-01-10"),
        ("2026-01-10T23:00:00-05:00", "2026-01-11"),
        ("2026-01-11T01:00:00+08:00", "2026-01-10"),
        ("2026-01-10T23:59:59Z", "2026-01-10"),
    ],
)
def test_nere3290_c4_c5_bundle_parse_iso_date_and_bound_contract(raw: str, expected: str) -> None:
    """NERE-3290 C4/C5: _parse_iso_date & _check_date_bound preserve pure/naive dates, convert tz to UTC, and fail closed."""
    from datetime import date, datetime
    from tools.remote.bundle_import import _check_date_bound, _parse_iso_date
    from tools.remote.contracts import BundleVerificationError

    assert _parse_iso_date(raw, "field") == date.fromisoformat(expected)
    assert _parse_iso_date(date(2026, 1, 10), "field") == date(2026, 1, 10)
    assert _parse_iso_date(datetime(2026, 1, 10, 23, 0), "field") == date(2026, 1, 10)

    for bad in ("", "   ", "not-a-date", "2026-02-30", None, float("nan"), True, 12345, 1768046400000000000):
        with pytest.raises(BundleVerificationError):
            _parse_iso_date(bad, "bad_field")
        errs: list[str] = []
        assert _check_date_bound(bad, date(2026, 1, 10), "tag", "bad_field", errs) is False
        assert errs and errs[0].startswith("invalid_date:")


def test_causal_index_matches_visible_prefix_and_ignores_future_prices() -> None:
    import math
    from random import Random
    from tools.backtest_backends._contract_specs import _CausalBarIndex, _latest_causal_bar

    rng = Random(3398)
    for _ in range(20):
        bars = [
            _BarRow("A", start, end, day, 1., 2., close, avail_ns=av)
            for start, end, day, close, av in [
                (1, 4, _S0, 1., 12), (3, 6, _S0, 2., 6), (4, 6, _S0, 3., 6),
                (4, 6, _S0, 4., 8), (4, 6, _S0, 5., 8), (7, 9, _S0, math.nan, 10),
                (10, 11, _S1, 6., 15), (12, 13, _S1, 7., None),
            ]
        ]
        rng.shuffle(bars)
        index = _CausalBarIndex(bars)
        for t in range(-1, 21):
            visible = [b for b in bars if (b.avail_ns if b.avail_ns is not None else b.end_ns) <= t]
            changed = _CausalBarIndex([b if b in visible else replace(b, close=1e12) for b in bars])
            for day in (None, _S0, _S1, _S2):
                for finite in (False, True):
                    kw = dict(session_date=day, require_finite_close=finite)
                    expected = _latest_causal_bar(visible, t, **kw)
                    assert _latest_causal_bar(index, t, **kw) is expected
                    assert _latest_causal_bar(changed, t, **kw) is expected


def test_funding_prefix_midnight_close_and_same_ns_entry(tmp_path: Path) -> None:
    import math

    midnight = pd.Timestamp("2026-01-02T00:00:00Z")
    t, d0, d1 = midnight.value, "2026-01-01", "2026-01-02"
    times = [t - 1, t, t + 1, t + 1_000_000_001]
    fills = [
        dict(instrument_id="A", session_date=s, ts_ns=ts, signed_qty=q, fill_kind=kind)
        for s, ts, q, kind in [
            (d0, t - 4, 1e16, "regular"), (d0, t - 3, 3., "regular"),
            (d0, t - 2, -1e16, "regular"), (d0, t, -2., "liquidation_close"),
            (d1, t, 5., "regular"), (d1, t + 1_000_000_000, 7., "regular"),
        ]
    ]
    segments = {d0: [(t - 10, t)], d1: [(t, t + 2_000_000_000)]}
    path = tmp_path / "funding.parquet"
    pd.DataFrame(dict(instrument_id="A", timestamp_utc=pd.to_datetime(times, utc=True), funding_rate=.01)).to_parquet(path)
    rows = {d0: [], d1: []}
    for ts in times:
        day = d0 if ts < t else d1
        q = math.fsum(f["signed_qty"] for f in fills if f["session_date"] < day or f["ts_ns"] < ts)
        rows[day].append(dict(instrument_id="A", ts_ns=ts, kind="funding", cashflow_id=str(ts), base_amount=-q))
    assert [c["base_amount"] for cs in rows.values() for c in cs] == [-3., -1., -6., -13.]

    def check():
        return importer_mod._check_funding_cashflows(
            {"funding_rates": [("rates", {"relpath": path.name})]}, tmp_path, fills[::-1], rows,
            {"A": [_BarRow("A", t - 6, t - 5, d0, 100., 100., 100.)]}, segments,
            multipliers={"A": 1.}, equity_atol=1e-9, equity_rtol=1e-9, qty_eps=1e-9, valuation_price_source="mark_price",
        )

    assert check() == [("A", ts, d0 if ts < t else d1) for ts in times]
    rows[d1][0]["base_amount"] = -6.
    with pytest.raises(importer_mod._CheckFailed, match="expected=-1"):
        check()
    rows[d1].pop(0)
    with pytest.raises(importer_mod._CheckFailed, match="Missing required funding"):
        check()


@pytest.mark.parametrize(("start", "av", "owner"), [(5, 10, _S0), (5, 11, _S1), (5, 21, None), (10, 10, _S1)])
def test_mark_liquidation_delivery_clock(start: int, av: int, owner: str | None) -> None:
    fill = dict(instrument_id="A", session_date=_S0, ts_ns=1, signed_qty=1., price=100., multiplier=1., fee=0.)
    bar = _BarRow("A", start, 10, _S0, 1., 1., 1., avail_ns=av)

    def check():
        importer_mod._check_mark_liquidations(
            [fill], {}, {}, {}, {}, {"A": [bar]}, expected_sessions=[_S0, _S1],
            initial_capital=10., multipliers={"A": 1.}, maintenance_margin_rates={"A": .05},
            equity_atol=1e-9, qty_eps=1e-9, sess_segs={_S0: [(0, 10)], _S1: [(10, 20)]},
        )

    if owner is None:
        check()
    else:
        with pytest.raises(importer_mod._CheckFailed, match=f"Missing required cross liquidation .* on {owner} at {av}:"):
            check()


def test_ledger_index_throughput(tmp_path: Path) -> None:
    """Exercise the real mark, funding and liquidation loops on one continuously held instrument."""
    from time import perf_counter

    times = pd.date_range("2025-01-01", periods=20_000, freq="864s", tz="UTC")
    days = times[::100].strftime("%Y-%m-%d").tolist()
    cal = SessionCalendar("UTC_24X7", days[0], days[-1])
    edges = times.as_unit("ns").asi8.tolist()
    segments = {s: [(edges[i * 100], edges[i * 100] + pd.Timedelta(days=1).value)] for i, s in enumerate(days)}
    pd.DataFrame(dict(instrument_id="A", timestamp_utc=times, mark_close=100.)).to_parquet(tmp_path / "marks.parquet")
    pd.DataFrame(dict(instrument_id="A", timestamp_utc=times[1::2], funding_rate=.01)).to_parquet(tmp_path / "rates.parquet")
    roles = {"mark_and_index_bars": [("marks", {"relpath": "marks.parquet"})], "funding_rates": [("rates", {"relpath": "rates.parquet"})]}
    fills = [
        dict(instrument_id="A", session_date=days[i // 100], ts_ns=edges[i], signed_qty=1., price=100., multiplier=1., fee=0.)
        for i in range(0, len(times), 40)
    ]
    flows = {
        s: [dict(instrument_id="A", ts_ns=edges[i], kind="funding", cashflow_id=str(i), base_amount=-(1 + i // 40))
            for i in range(j * 100 + 1, (j + 1) * 100, 2)]
        for j, s in enumerate(days)
    }
    kw = dict(multipliers={"A": 1.}, equity_atol=1e-9, qty_eps=1e-9)
    start = perf_counter()
    by_day, bars = importer_mod._build_mark_bar_index(roles, tmp_path, cal=cal, view="ETH")
    schedule = importer_mod._check_funding_cashflows(
        roles, tmp_path, fills, flows, bars, segments, equity_rtol=1e-9, valuation_price_source="mark_price", **kw,
    )
    importer_mod._check_mark_liquidations(
        fills, flows, {}, {}, by_day, bars, expected_sessions=days, initial_capital=1e7,
        maintenance_margin_rates={"A": .05}, sess_segs=segments, funding_schedule=schedule, **kw,
    )
    elapsed = perf_counter() - start
    assert len(by_day) == 200 and len(bars["A"]) == 20_000
    assert schedule == [("A", edges[i], days[i // 100]) for i in range(1, len(times), 2)]
    assert elapsed < 1.5, f"Ledger verification took {elapsed:.6f}s"


@pytest.mark.parametrize("case", ["us", "text", "null", "nat", "duplicate", "nonfinite", "bool_seq"])
def test_l2_column_clocks_and_level_validation(tmp_path: Path, case: str) -> None:
    t = pd.Timestamp("2026-01-02T00:00:00.123456Z")
    av = t + pd.Timedelta(1, "ns")
    ts = pa.array([t, t], type=pa.timestamp("us", tz="UTC"))
    data = dict(
        instrument_id=["A", "A"], timestamp_utc=ts, available_at_utc=pa.array([av, av], type=pa.timestamp("ns", tz="UTC")),
        side=["bid", "ask"], price=[99., 101.], size=[1., 1.], sequence=[1, 1], level=[0, 0],
    )
    if case == "text":
        data["timestamp_utc"] = [t.isoformat()] * 2
    elif case == "null":
        data["available_at_utc"] = pa.array([av, None], type=pa.timestamp("ns", tz="UTC"))
    elif case == "nat":
        data["timestamp_utc"] = pa.array([pd.NaT.value, t.value], type=pa.timestamp("ns"))
    elif case == "duplicate":
        data["side"] = ["bid", "bid"]
    elif case == "nonfinite":
        data["price"][0] = float("inf")
    elif case == "bool_seq":
        data["sequence"] = [True, True]
    path = tmp_path / "book.parquet"
    pq.write_table(pa.table(data), path)
    if case not in ("us", "text"):
        with pytest.raises(importer_mod._CheckFailed, match="orderbook_l2"):
            importer_mod.L2OrderbookStream(path, err_cls=importer_mod._l2_err).advance_to(av.value)
        return
    book = importer_mod.L2OrderbookStream(path)
    book.advance_to(av.value - 1)
    assert book.top_of_book_with_ts("A") == (None, None, None)
    book.advance_to(av.value)
    assert book.top_of_book_with_ts("A") == (99., 101., t.value)


@pytest.mark.parametrize("clock", ["timestamp_utc", "available_at_utc"])
@pytest.mark.parametrize("case", ["nat", "out_of_bounds"])
def test_l2_microsecond_clock_fallback(tmp_path: Path, clock: str, case: str) -> None:
    dtype = pa.timestamp("us", tz="UTC")
    valid = pa.array([0], type=dtype)
    data = dict(
        instrument_id=["A"], timestamp_utc=valid, available_at_utc=valid,
        sequence=[1], side=["bid"], price=[99.], size=[1.],
    )
    # The raw sentinel is physically non-null in Arrow but decodes to NaT in pandas.
    value = pd.NaT.value if case == "nat" else pd.Timestamp("2500-01-01T00:00:00Z").to_pydatetime()
    data[clock] = pa.array([value], type=dtype)
    path = tmp_path / "book.parquet"
    pq.write_table(pa.table(data), path)
    if case == "nat":
        with pytest.raises(ValueError, match=f"^orderbook_l2 invalid {clock}$"):
            importer_mod.L2OrderbookStream(path)
    else:
        with pytest.raises(pd.errors.OutOfBoundsDatetime):
            importer_mod.L2OrderbookStream(path)


@pytest.mark.parametrize("field", ["mark_close", "funding_rate"])
def test_ledger_rejects_duration_as_numeric_value(tmp_path: Path, field: str) -> None:
    ts = pd.Timestamp("2026-01-02T00:00:00Z")
    path = tmp_path / "duration.parquet"
    pd.DataFrame({"instrument_id": ["A"], "timestamp_utc": [ts], field: [pd.Timedelta(1, "ns")]}).to_parquet(path)
    entries = [("aux", {"relpath": path.name})]
    with pytest.raises(importer_mod._CheckFailed, match=f"{field}: expected numeric"):
        if field == "mark_close":
            cal = SessionCalendar("UTC_24X7", "2026-01-01", "2026-01-03")
            importer_mod._build_mark_bar_index({"mark_and_index_bars": entries}, tmp_path, cal=cal, view="ETH")
        else:
            importer_mod._check_funding_cashflows(
                {"funding_rates": entries}, tmp_path, [], {}, {}, {}, multipliers={},
                equity_atol=1e-9, equity_rtol=1e-9, qty_eps=1e-9, valuation_price_source="mark_price",
            )


@pytest.mark.parametrize("interleaved_fills", [False, True])
def test_funding_excludes_future_fill_in_resumed_session(tmp_path: Path, interleaved_fills: bool) -> None:
    d0, d1 = "2026-01-01", "2026-01-02"
    segments = {d0: [(0, 5), (20, 30)], d1: [(10, 15)]}
    fills = [dict(instrument_id="A", session_date=d0, ts_ns=22, signed_qty=1.)]
    times, flows = [21], {}
    if interleaved_fills:
        fills.extend([
            dict(instrument_id="A", session_date=d0, ts_ns=1, signed_qty=4.),
            dict(instrument_id="A", session_date=d1, ts_ns=11, signed_qty=2.),
        ])
        # During D1 both D0 fills count by date. In the resumed D0 segment
        # only the time predicate applies, including the earlier D1 trade.
        times = [10, 11, 12, 21, 22, 23]
        flows = {d0: [], d1: []}
        for t, q in zip(times, [5., 5., 7., 6., 6., 7.], strict=True):
            flows[d1 if t < 15 else d0].append(
                dict(instrument_id="A", ts_ns=t, kind="funding", cashflow_id=str(t), base_amount=-q)
            )
    pd.DataFrame(dict(instrument_id="A", timestamp_utc=pd.to_datetime(times, utc=True),
                      funding_rate=.01)).to_parquet(tmp_path / "rates.parquet")
    schedule = importer_mod._check_funding_cashflows(
        {"funding_rates": [("rates", {"relpath": "rates.parquet"})]}, tmp_path, fills, flows,
        {"A": [_BarRow("A", t, t, d0, 100., 100., 100.) for t in (1, 20)]}, segments,
        multipliers={"A": 1.}, equity_atol=1e-9, equity_rtol=1e-9, qty_eps=1e-9,
        valuation_price_source="mark_price",
    )
    assert schedule == [("A", t, d1 if t < 15 else d0) for t in times]


@pytest.mark.parametrize("av", [21, 30])
def test_mark_liquidation_uses_first_eligible_session_end(av: int) -> None:
    d0, d1, d2 = "2026-01-01", "2026-01-02", "2026-01-03"
    segments = {d0: [(0, 5), (20, 30)], d1: [(10, 15)], d2: [(40, 50)]}
    fill = dict(instrument_id="A", session_date=d0, multiplier=1., fee=0.)
    fills = [dict(fill, ts_ns=1, signed_qty=1., price=100.),
             dict(fill, ts_ns=min(av + 1, 30), signed_qty=-1., price=1.)]
    marks = {"A": [_BarRow("A", 20, 21, d0, 1., 1., 1., avail_ns=av)]}
    with pytest.raises(importer_mod._CheckFailed, match=f"Missing required cross liquidation .* on {d0} at {av}:"):
        importer_mod._check_mark_liquidations(
            fills, {}, {}, {}, {}, marks, expected_sessions=list(segments), initial_capital=10.,
            multipliers={"A": 1.}, maintenance_margin_rates={"A": .05},
            equity_atol=1e-9, qty_eps=1e-9, sess_segs=segments,
        )


@pytest.mark.parametrize("clock", ["timestamp_utc", "available_at_utc"])
def test_l2_later_invalid_clock_does_not_mask_valid_prefix(tmp_path: Path, clock: str) -> None:
    n, path = 1025, tmp_path / "books.parquet"
    dtype = pa.timestamp("ns", tz="UTC")
    data = dict(
        instrument_id=["A"] * n, sequence=list(range(n)),
        timestamp_utc=pa.array(range(n), type=dtype),
        bid_prices=[[99.]] * n, bid_sizes=[[1.]] * n,
        ask_prices=[[101.]] * n, ask_sizes=[[1.]] * n,
    )
    data[clock] = pa.array(list(range(n - 1)) + [None], type=dtype)
    pq.write_table(pa.table(data), path)
    stream = importer_mod.L2OrderbookStream(path)
    stream.advance_to(0)
    assert stream.top_of_book_with_ts("A") == (99., 101., 0)
    stream.advance_to(1022)
    assert stream.top_of_book_with_ts("A") == (99., 101., 1022)
    with pytest.raises(ValueError, match=f"invalid {clock}"):
        stream.validate_remaining()


@pytest.mark.parametrize("model", ["bar_open", "bar_close"])
@pytest.mark.parametrize("count", [1, 2])
def test_nere3413_i5_incomplete_reference_gate(model: str, count: int) -> None:
    from tools.agent_harness.handlers._backtest_diagnostics import _evaluate_backtest_gate

    times = pd.date_range(f"{_S0} 01:00", periods=count, freq="h", tz="UTC")
    signals = pd.DataFrame(dict(timestamp_utc=times, session_id=_S0, instrument_id="X", target_weight=0.5))
    bars = [_BarRow("X", t.value, t.value + 3600_000_000_000, _S0, 99, 101, 100, 100) for t in times[:-1]]
    rows, summary = _reconcile_i5(
        signals, {}, {}, {}, exact_bars={("X", b.start_ns): b for b in bars}, bars_by_inst={"X": bars},
        matched_fills=[], sess_segs={}, costs_other={}, expected_sessions=[_S0], initial_capital=1000,
        multipliers={"X": 1}, weight_tolerance=0.01, qty_eps=1e-9, fill_model=model,
    )
    assert rows.price.isna().tolist() == [False] * (count - 1) + [True]
    assert (summary.missing_reference_rows, summary.compared_count, summary.coverage) == (1, count - 1, (count - 1) / count)
    assert summary.status == "incomplete"
    passed, checks = _evaluate_backtest_gate(
        SimpleNamespace(sharpe=None, drawdown=None), summary, {"max_abs_weight_deviation": 1.0},
    )
    assert not passed and not checks[0]["passed"]
    assert checks[0]["reason"] == (
        "no valid reconciliation samples" if count == 1
        else "incomplete reconciliation evidence (1 row(s) missing reference price)"
    )


@pytest.mark.parametrize("backend,quantities,error", [
    (BackendId.NAUTILUS, (2., 2.), None),
    (BackendId.CRYPTO_PERP_NATIVE, (2., 2.), "no unique signal batch"),
    (BackendId.CRYPTO_PERP_NATIVE, (4.,), None),
    (BackendId.CRYPTO_PERP_NATIVE, (5.,), "inconsistent with signal batch"),
    (BackendId.CRYPTO_PERP_NATIVE, (3.5,), "inconsistent with signal batch"),
])
def test_split_bar_close_import_by_backend(tmp_path: Path, backend: BackendId, quantities, error) -> None:
    day, cid = "2026-03-10", "BTCUSDT.BINANCE"
    env = _build_crypto_4h_env(tmp_path, days=(day,), instruments=(cid,), signal_rows=[
        dict(timestamp_utc=f"{day}T00:00:00Z", session_id=day, instrument_id=cid, target_weight=.049),
    ])
    fills = [dict(fill_id=f"f-{i}", timestamp_utc=pd.Timestamp(f"{day}T04:00:00Z"),
                  instrument_id=cid, side="BUY", qty=q, price=100., multiplier=1., fee=0., leg_id=None, spread_group_id=None)
             for i, q in enumerate(quantities, 1)]
    rec = write_execution_record(
        tmp_path / "record", fills=pd.DataFrame(fills),
        daily_positions=pd.DataFrame([dict(session_date=day, instrument_id=cid, qty=sum(quantities))]),
        equity=pd.DataFrame([dict(timestamp_utc=pd.Timestamp("2026-03-11T00:00:00Z"),
                                  session_date=day, equity=10000., pnl=0.)]),
        costs=pd.DataFrame([dict(session_date=day, commission=0., slippage=0., other=0.)]),
        bundle_hash=env["bundle"].bundle_hash, signal_file_sha256=env["signal_sha"],
        snapshot_manifest_sha256=env["snap"].manifest_sha256, backend_id=backend,
        backend_version="0.1.0", backend_config_sha256=_CFG_SHA,
    )
    res = import_execution_record(
        rec, signal_pack=env["signal_dir"], snapshot_manifest=env["snap"], market_db=env["db_path"],
        data_bindings=env["bindings"], slot=env["slot"],
        options=ImportVerificationOptions(initial_capital=10000., fill_model="bar_close"),
    )
    if error is None:
        assert res.ok, res.error
        assert res.reconciliation_table.actual_qty.tolist() == [4.]
    else:
        assert not res.ok and res.failed_check_id == ImportCheckId.FILL_OUTSIDE_BAR_RANGE.value
        assert error in res.error


@pytest.mark.parametrize("side", [1, -1])
@pytest.mark.parametrize("mode", ["cross", "isolated"])
@pytest.mark.parametrize("change", ["open", "add", "flip", "reopen", "reduce"])
def test_delayed_mark_ledger_window(change, mode, side):
    """Only a reduction preserves exposure to the full delayed range."""
    def fill(t, q):
        return dict(instrument_id="A", session_date=_S0, ts_ns=t, signed_qty=q * side,
                    price=100., multiplier=1., fee=0., fill_id=f"f-{t}", fill_kind="regular")

    fills = {
        "open": [fill(8, 10)],
        "add": [fill(0, 1), fill(8, 9)],
        "flip": [fill(0, -1), fill(8, 11)],
        "reopen": [fill(0, 1), fill(2, -1), fill(8, 10)],
        "reduce": [fill(0, 11), fill(8, -1)],
    }[change]
    bar = _BarRow("A", 4, 8, _S0, 70., 130., 100. if change in ("add", "reduce") else 100. - side * 20., avail_ns=9)
    liquidation = dict(fill(9, -10), fill_id="liq-close-1", fill_kind="liquidation_close", price=bar.close)

    def check(rows):
        importer_mod._check_mark_liquidations(
            rows, {}, {}, {}, {}, {"A": [bar]}, expected_sessions=[_S0], initial_capital=120.,
            multipliers={"A": 1.}, margin_mode=mode, margin_rates={"A": .1}, maintenance_margin_rates={"A": .05},
            equity_atol=1e-9, qty_eps=1e-9, sess_segs={_S0: [(0, 24)]},
        )

    with pytest.raises(importer_mod._CheckFailed, match="(?i)liquidation"):
        check(fills if change == "reduce" else fills + [liquidation])
    check(fills + [liquidation] if change == "reduce" else fills)


@pytest.mark.parametrize("at,price", [(9, 100.), (10, 80.)])
def test_delayed_mark_cannot_supply_trigger_or_fill(at, price):
    # A loss after the latest mark creates a deficit. Only the funding clock can act on it.
    opened = dict(instrument_id="A", session_date=_S0, ts_ns=0, signed_qty=10., price=100.,
                  multiplier=1., fee=0., fill_id="open", fill_kind="regular")
    sale = dict(opened, ts_ns=8, signed_qty=-5., price=80., fill_id="reduce")
    close = dict(opened, ts_ns=at, signed_qty=-5., price=price, fill_id="liq-close-1", fill_kind="liquidation_close")
    marks = [_BarRow("A", 4, 8, _S0, 100., 100., 100.), _BarRow("A", 0, 4, _S0, 80., 80., 80., avail_ns=9)]

    def check(liq):
        importer_mod._check_mark_liquidations(
            [opened, sale, liq], {}, {}, {}, {}, {"A": marks}, expected_sessions=[_S0], initial_capital=110.,
            multipliers={"A": 1.}, maintenance_margin_rates={"A": .05}, equity_atol=1e-9, qty_eps=1e-9,
            sess_segs={_S0: [(0, 24)]}, funding_schedule=[("A", 10, _S0)],
        )

    with pytest.raises(importer_mod._CheckFailed, match="(?i)liquidation"):
        check(close)
    check(dict(close, ts_ns=10, price=100.))


def test_nere3597_c7_legacy_archived_record_backward_compat(tmp_path: Path) -> None:
    """NERE-3597 C7 (I6): legacy execution_record.v2 without liquidation_accounting or insurance_fund still passes import."""
    from test_backtest_backend_crypto_perp_native import _C, _S0, _S1, _mark_4h, _perp_rules, _replay, _signal, _ts
    from tools.backtest_backends.crypto_perp_native.engine import CryptoPerpConfig

    t = _ts(f"{_S1}T00:00:00Z")
    marks = pd.DataFrame(_mark_4h(_C, [_S0, _S1], lambda *_: (100.0,) * 3))
    marks.loc[marks["timestamp_utc"] == t, "mark_close"] = 90.0
    marks = marks[["instrument_id", "timestamp_utc", "mark_close"]]
    env, _, rec = _replay(
        tmp_path / "src", [_signal(_S0, 20, 0.1)], marks=marks,
        rules=_perp_rules(fill_kind="bar_close", fee_rate=0.0, settlement_hours=[8]),
        cfg=CryptoPerpConfig(initial_capital=10_000.0, margin_mode="isolated", liquidation_fee_rate=0.005),
    )
    legacy_cfs = [r for r in rec.cashflows.to_pylist() if r["kind"] != "insurance_fund"]
    legacy_eq = rec.equity.to_pylist()
    legacy_eq[-1] = {**legacy_eq[-1], "equity": 9895.50, "pnl": -104.50}
    legacy_dir = write_execution_record(
        tmp_path / "legacy", fills=rec.fills, daily_positions=rec.daily_positions,
        equity=pa.Table.from_pylist(legacy_eq, schema=TABLE_SCHEMAS["equity"]),
        costs=rec.costs, cashflows=pa.Table.from_pylist(legacy_cfs, schema=TABLE_SCHEMAS["cashflows"]),
        bundle_hash=env["bundle"].bundle_hash, signal_file_sha256=env["signal_sha"],
        snapshot_manifest_sha256=env["snap"].manifest_sha256, backend_id=BackendId.CRYPTO_PERP_NATIVE,
        backend_version="0.1.0", backend_config_sha256=_CFG_SHA, liquidation_accounting=None,
    )
    loaded = read_execution_record(legacy_dir)
    assert loaded.metadata.liquidation_accounting is None
    res = import_execution_record(
        legacy_dir, signal_pack=env["signal_dir"], snapshot_manifest=env["snap"],
        market_db=env["db_path"], data_bindings=env["bindings"], slot=env["slot"],
        options=ImportVerificationOptions(
            initial_capital=10_000.0, fill_model="bar_close", valuation_price_source="mark_price",
            allow_close_liquidation=True, margin_mode="isolated", margin_rates={_C: 0.1},
            maintenance_margin_rates={_C: 0.05}, liquidation_fee_rate=0.005, carry_model_kind="none",
        ),
    )
    assert res.ok, res.error


@pytest.mark.parametrize(
    "tamper",
    [
        "missing_required",
        "tampered_amount",
        "forged_non_bankrupt",
        "forged_cross",
        "orphan_no_liq_fill",
        "legacy_unbacked_ins",
        "bar_close_non_isolated",
    ],
)
def test_nere3597_c8_zero_trust_insurance_fund_tamper_rejection(tmp_path: Path, tamper: str) -> None:
    """NERE-3597 C8 (I6): importer rejects missing, altered, unbacked, cross-mode, orphan, and bar_close insurance_fund."""
    from test_backtest_backend_crypto_perp_native import _C, _S0, _S1, _bars_4h, _mark_4h, _perp_rules, _replay, _signal, _ts
    from tools.backtest_backends.crypto_perp_native.engine import CryptoPerpConfig

    if tamper == "bar_close_non_isolated":
        from tools.backtest_backends._checks_ledger import _check_bar_close_liquidations
        day = "2026-01-05"
        ins_cf = {day: [dict(cashflow_id="cf-ins-1", ts_ns=30, session_date=day, instrument_id="A", venue=None, kind="insurance_fund", base_amount=10.0)]}
        with pytest.raises(importer_mod._CheckFailed) as exc_info:
            _check_bar_close_liquidations(
                [], ins_cf, {}, expected_sessions=[day], initial_capital=100.0,
                multipliers={"A": 1.0}, maintenance_margin_rates=None, equity_atol=1e-9, qty_eps=1e-9,
            )
        assert exc_info.value.check_id is ImportCheckId.EQUITY_MISMATCH
        return

    is_non_bankrupt = tamper in ("forged_non_bankrupt", "legacy_unbacked_ins")
    is_cross = tamper == "forged_cross"
    is_orphan = tamper == "orphan_no_liq_fill"
    crash_px = 100.0 if is_orphan else (93.0 if is_non_bankrupt else 50.0)
    init_cap = 100.0 if is_cross else 1000.0
    tw = 10.0 if is_cross else 1.0
    marks = pd.DataFrame(_mark_4h(_C, [_S0], lambda _, h: (crash_px,) * 3 if h >= 4 else (100.0,) * 3))
    env, _, rec = _replay(
        tmp_path / f"src_{tamper}", [_signal(_S0, 0, tw)], days=(_S0,), bars=_bars_4h(_C, [_S0], 100.0), marks=marks,
        rules=_perp_rules(fill_kind="bar_open", fee_rate=0.0),
        cfg=CryptoPerpConfig(initial_capital=init_cap, margin_mode="cross" if is_cross else "isolated", liquidation_fee_rate=0.005),
    )
    cfs = rec.cashflows.to_pylist()
    eq = rec.equity.to_pylist()
    liq_acct = None if tamper in ("forged_cross", "legacy_unbacked_ins") else "isolated_insurance_cap_v1"
    if tamper == "missing_required":
        ins_amt = next(r["amount"] for r in cfs if r["kind"] == "insurance_fund")
        cfs = [r for r in cfs if r["kind"] != "insurance_fund"]
        eq[-1] = {**eq[-1], "equity": eq[-1]["equity"] - ins_amt, "pnl": eq[-1]["pnl"] - ins_amt}
    elif tamper == "tampered_amount":
        for r in cfs:
            if r["kind"] == "insurance_fund":
                r["amount"] += 1.0
        eq[-1] = {**eq[-1], "equity": eq[-1]["equity"] + 1.0, "pnl": eq[-1]["pnl"] + 1.0}
    else:
        ins_ts = rec.fills.to_pylist()[-1]["timestamp_utc"] if not is_orphan else _ts(f"{_S0}T08:00:00Z")
        cfs.append({
            "cashflow_id": "cf-ins-forged", "timestamp_utc": ins_ts, "session_date": _S0,
            "instrument_id": _C, "venue": "BINANCE", "kind": "insurance_fund",
            "amount": 5.0, "currency": "USDT", "fx_rate_to_base": 1.0,
        })
        eq[-1] = {**eq[-1], "equity": eq[-1]["equity"] + 5.0, "pnl": eq[-1]["pnl"] + 5.0}
    tampered_dir = write_execution_record(
        tmp_path / f"bad_{tamper}", fills=rec.fills, daily_positions=rec.daily_positions,
        equity=pa.Table.from_pylist(eq, schema=TABLE_SCHEMAS["equity"]),
        costs=rec.costs, cashflows=pa.Table.from_pylist(cfs, schema=TABLE_SCHEMAS["cashflows"]),
        bundle_hash=env["bundle"].bundle_hash, signal_file_sha256=env["signal_sha"],
        snapshot_manifest_sha256=env["snap"].manifest_sha256, backend_id=BackendId.CRYPTO_PERP_NATIVE,
        backend_version="0.1.0", backend_config_sha256=_CFG_SHA, liquidation_accounting=liq_acct,
    )
    res = import_execution_record(
        tampered_dir, signal_pack=env["signal_dir"], snapshot_manifest=env["snap"],
        market_db=env["db_path"], data_bindings=env["bindings"], slot=env["slot"],
        options=ImportVerificationOptions(
            initial_capital=init_cap, valuation_price_source="mark_price", allow_close_liquidation=True,
            require_exact_open=False, margin_mode="cross" if is_cross else "isolated",
            margin_rates=None if is_cross else {_C: 0.1},
            maintenance_margin_rates=None if is_orphan else {_C: 0.05},
            liquidation_fee_rate=0.005,
        ),
    )
    assert not res.ok and res.failed_check_id == ImportCheckId.EQUITY_MISMATCH.value, (tamper, res.ok, res.failed_check_id, res.error)
