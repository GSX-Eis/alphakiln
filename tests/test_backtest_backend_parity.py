"""Permanent dual-backend parity gate, I3 roll-gap, RB spread E2E, and dashboard tests (S10)."""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import shutil
import stat
from typing import Any

import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from slots.cn_futures import build_cn_futures_slot
from targets.signal_export import SignalExportTarget
from tests import test_backtest_backend_harness_cli as s8
from tests import test_backtest_backend_snapshot as s6
from tools.backtest_backends.env import ENV_META_FILENAME, check_env, env_dir_for, sha256_file
from tools.backtest_backends.importer import ImportVerificationOptions, import_execution_record
from tools.backtest_backends.nautilus.adapter import NautilusBackendAdapter
from tools.dashboard import portfolio_adapter as dash_pa
from utils.bars.catalog import CatalogEntry, register_entry
from utils.contracts.bar_contracts import sha256_file as tree_sha256
from utils.contracts.execution_record import TABLE_SCHEMAS, read_execution_record, write_execution_record
from utils.market_db import init_market_db, load_market_db_profile_yaml
from utils.time_axis import BarSchedule, Frequency

PARITY_EXECUTION_PRICE_FIELD = "open"
PARITY_EQUITY_REL_TOL = 1e-6
PARITY_FEE_RATE = 0.0001
PARITY_INITIAL_CAPITAL = 1_000_000.0
RB_MULTIPLIER = 10.0


def _session_open_and_terminal_utc(session_id: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    cal = s6._make_slot(load_market_db_profile_yaml("config/markets/cn_futures/database.yaml")).calendar
    grid = cal.bar_grid("1h", session_id, session_id, view="ETH", bucket_strategy="segment_anchored")
    return (
        pd.Timestamp(grid["timestamp_utc"].iloc[0]).tz_convert("UTC"),
        pd.Timestamp(grid["timestamp_utc"].iloc[-1]).tz_convert("UTC"),
    )


def _session_bars(cid: str, session_id: str, o: float, c: float) -> list[tuple[Any, ...]]:
    t_open, t_term = _session_open_and_terminal_utc(session_id)
    out = [_bar(cid, t_open, o, c)]
    if t_term != t_open:
        out.append(_bar(cid, t_term, c, c))
    return out


def _write_shared_rules(path: Path, *, fee_rate: float = PARITY_FEE_RATE, limit_pct: float = 0.10) -> Path:
    payload = {
        "schema_version": "execution_rules.v1",
        "product_root_inference": "prefix_alpha",
        "fee_model": {"kind": "offset_schedule", "supports_close_today": True, "stamp_duty_sell_rate": 0.0},
        "price_limit_model": {"enabled": True, "limit_reference": "prev_close"},
        "contracts": {},
        "products": {
            "RB": {
                "fee_mode": "notional_rate",
                "fee_open": fee_rate,
                "fee_close": fee_rate,
                "fee_close_today": fee_rate,
                "margin_rate": 0.1,
                "limit_pct": limit_pct,
                "tick_size": 1.0,
            }
        },
    }
    path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
    return path


def _bar(cid: str, ts: pd.Timestamp, o: float, c: float, h: float | None = None, l: float | None = None) -> tuple[Any, ...]:
    hi = max(o, c) if h is None else h
    lo = min(o, c) if l is None else l
    return (cid, ts, "1h", o, hi, lo, c, 500.0)


def _run_both_backends(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    bars: list[tuple[Any, ...]],
    sigs: list[dict[str, Any]],
    *,
    fee_rate: float = PARITY_FEE_RATE,
    initial_capital: float = PARITY_INITIAL_CAPITAL,
    initial_prev_close: dict[str, float] | None = None,
    weight_tolerance: float = 1.0,
) -> tuple[dict[str, dict[str, Any]], Path, Any, Path, Path]:
    pack, _, out_root, _, slot = s8._build_nautilus_1h_cli_case(
        tmp_path, monkeypatch, bars, sigs, initial_capital=initial_capital, initial_prev_close=initial_prev_close
    )
    rules_path = _write_shared_rules(tmp_path / "shared_rb_rules.json", fee_rate=fee_rate)
    shared_fee = json.loads(rules_path.read_text(encoding="utf-8"))["products"]["RB"]["fee_open"]
    cids = sorted({str(r[0]) for r in bars})
    prev_close = initial_prev_close or {c: 3400.0 for c in cids}
    results: dict[str, dict[str, Any]] = {}
    for backend in ("vectorbt_native", "nautilus"):
        bt_cfg: dict[str, Any] = {
            "initial_capital": initial_capital,
            "execution_price_field": PARITY_EXECUTION_PRICE_FIELD,
            "weight_tolerance": weight_tolerance,
            "slippage_rate": 0.0,
            "fee_rate": shared_fee if backend == "vectorbt_native" else 0.0,
            "futures_execution": {"lot_rounding": "floor", "target_weight_basis": "notional", "margin_rate": 0.1},
        }
        if backend == "nautilus":
            bt_cfg["rules_path"] = str(rules_path)
            bt_cfg["initial_prev_close"] = prev_close
        cfg = tmp_path / f"{backend}_cfg.json"
        cfg.write_text(json.dumps({"backtest": bt_cfg}), encoding="utf-8")
        argv = [
            "backtest", "--backend", backend, "--bundle", str(pack),
            "--config", str(cfg), "--output-root", str(out_root), "--run-id", f"run_{backend}",
        ]
        rc, res = s8._run_cli(argv, capsys)
        reason = (res.get("summary") or {}).get("reason")
        if backend == "nautilus" and reason in ("backend_env_missing", "backend_env_mismatch"):
            pytest.skip(f"Nautilus env unavailable ({reason}): {res.get('error')}; repair: {res['metrics']['repair_command']}")
        assert rc == 0 and res["ok"], f"{backend} failed: {res.get('summary')} {res.get('error')} {res.get('stderr_tail')}"
        assert all(c["passed"] for c in res["metrics"]["import_checks"])
        results[backend] = res
    return results, pack, slot, out_root, rules_path


def _artifact_path(res: dict[str, Any], artifact_type: str) -> Path:
    return Path(next(a["path"] for a in res["artifacts"] if a["artifact_type"] == artifact_type))


def _tree_hashes(root: Path) -> dict[str, str]:
    return {str(p.relative_to(root)): tree_sha256(p) for p in sorted(root.rglob("*")) if p.is_file() and not p.is_symlink()}


def _daily_equity(rec: Any) -> pd.DataFrame:
    df = rec.equity.to_pandas().sort_values("timestamp_utc", kind="mergesort")
    return df.groupby("session_date", sort=True, as_index=False).agg(equity=("equity", "last"), pnl=("pnl", "sum"))


def _runner_log(res: dict[str, Any]) -> dict[str, Any]:
    return json.loads((_artifact_path(res, "execution_record").parent / "job" / "runner.log").read_text(encoding="utf-8"))


@pytest.mark.slow
def test_ce1_dual_backend_equity_parity_and_ce4_dashboard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """CE #1 + CE #4: dual-backend parity within declared tolerance, and dashboard reads both records read-only."""
    days = ["2026-01-05", "2026-01-06", "2026-01-07"]
    t0, t1, t2 = (_session_open_and_terminal_utc(d)[0] for d in days)
    bars = [
        *_session_bars("RB2605.SHFE", days[0], 3400.0, 3420.0), *_session_bars("RB2610.SHFE", days[0], 3500.0, 3490.0),
        *_session_bars("RB2605.SHFE", days[1], 3420.0, 3410.0), *_session_bars("RB2610.SHFE", days[1], 3500.0, 3520.0),
        *_session_bars("RB2605.SHFE", days[2], 3410.0, 3440.0), *_session_bars("RB2610.SHFE", days[2], 3520.0, 3510.0),
    ]
    sigs = [
        {"timestamp_utc": t0, "session_id": days[0], "instrument_id": "RB2605.SHFE", "target_weight": 0.35},
        {"timestamp_utc": t0, "session_id": days[0], "instrument_id": "RB2610.SHFE", "target_weight": -0.35},
        {"timestamp_utc": t1, "session_id": days[1], "instrument_id": "RB2605.SHFE", "target_weight": 0.20},
        {"timestamp_utc": t1, "session_id": days[1], "instrument_id": "RB2610.SHFE", "target_weight": -0.20},
        {"timestamp_utc": t2, "session_id": days[2], "instrument_id": "RB2605.SHFE", "target_weight": 0.0},
        {"timestamp_utc": t2, "session_id": days[2], "instrument_id": "RB2610.SHFE", "target_weight": 0.0},
    ]
    results, _, _, out_root, _ = _run_both_backends(
        tmp_path, monkeypatch, capsys, bars, sigs,
        initial_prev_close={"RB2605.SHFE": 3400.0, "RB2610.SHFE": 3500.0},
    )
    assert _runner_log(results["nautilus"])["rejected_orders"] == []
    recs = {b: read_execution_record(_artifact_path(results[b], "execution_record")) for b in results}
    eq_vbt = _daily_equity(recs["vectorbt_native"])
    eq_nau = _daily_equity(recs["nautilus"])
    assert eq_vbt["session_date"].tolist() == eq_nau["session_date"].tolist() == days
    for a, b in zip(eq_vbt["equity"].tolist(), eq_nau["equity"].tolist()):
        rel_err = abs(a - b) / max(abs(a), abs(b), 1.0)
        assert rel_err <= PARITY_EQUITY_REL_TOL, f"equity rel_err={rel_err} exceeds {PARITY_EQUITY_REL_TOL} ({a} vs {b})"
    assert eq_vbt["pnl"].tolist() == pytest.approx(eq_nau["pnl"].tolist(), rel=0.0, abs=1e-6)

    # CE #4: Dashboard reads both records from cache root (strictly read-only, rejects escaping symlink).
    cache_root = out_root / "backtest" / "cache"
    outside = tmp_path / "outside_record.json"
    outside.write_text('{"schema_version":"execution_record.v2"}', encoding="utf-8")
    escaped_dir = cache_root / "escaped_run"
    escaped_dir.mkdir()
    (escaped_dir / "record.json").symlink_to(outside)

    before = _tree_hashes(cache_root)
    listing = dash_pa.build_backtest_runs_payload(cache_root)
    assert listing["mounted"] is True and listing["total_count"] == 2
    by_backend = {r["backend"]: r for r in listing["runs"]}
    assert set(by_backend) == {"vectorbt_native", "nautilus"}
    for backend, summary in by_backend.items():
        detail = dash_pa.build_backtest_detail_payload(cache_root, summary["run_id"])
        rec_eq = recs[backend].equity.to_pandas().sort_values("timestamp_utc", kind="mergesort")
        assert detail["backend"] == backend
        assert detail["series"]["equity"] == pytest.approx(rec_eq["equity"].tolist(), rel=0.0, abs=1e-12)
        assert len(detail["series"]["drawdown"]) == len(rec_eq)
        assert len(detail["monthly_returns"]) == 1 and detail["monthly_returns"][0]["year"] == 2026
        assert detail["positions_series"]["available"] is True
        assert detail["positions_series"]["holding_count"] == [2, 2, 0]
    with pytest.raises(PermissionError):
        dash_pa.build_backtest_detail_payload(cache_root, "escaped_run")
    assert _tree_hashes(cache_root) == before


@pytest.mark.slow
def test_ce2_i3_roll_gap_invariance_and_injection_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """CE #2 (I3): roll gap delta=200 causes zero PnL jump on both backends; injecting delta is rejected by S7."""
    days = ["2026-01-05", "2026-01-06"]
    t0, t1 = (_session_open_and_terminal_utc(d)[0] for d in days)
    delta = 200.0
    p_old, p_new = 3400.0, 3400.0 + delta
    bars = [
        *_session_bars("RB2605.SHFE", days[0], p_old, p_old), *_session_bars("RB2610.SHFE", days[0], p_new, p_new),
        *_session_bars("RB2605.SHFE", days[1], p_old, p_old), *_session_bars("RB2610.SHFE", days[1], p_new, p_new),
    ]
    sigs = [
        {"timestamp_utc": t0, "session_id": days[0], "instrument_id": "RB2605.SHFE", "target_weight": 0.34},
        {"timestamp_utc": t0, "session_id": days[0], "instrument_id": "RB2610.SHFE", "target_weight": 0.0},
        {"timestamp_utc": t1, "session_id": days[1], "instrument_id": "RB2605.SHFE", "target_weight": 0.0},
        {"timestamp_utc": t1, "session_id": days[1], "instrument_id": "RB2610.SHFE", "target_weight": 0.36},
    ]
    results, pack, slot, _, _ = _run_both_backends(
        tmp_path, monkeypatch, capsys, bars, sigs, fee_rate=0.0,
        initial_prev_close={"RB2605.SHFE": p_old, "RB2610.SHFE": p_new},
    )
    assert _runner_log(results["nautilus"])["rejected_orders"] == []
    for backend in ("vectorbt_native", "nautilus"):
        rec = read_execution_record(_artifact_path(results[backend], "execution_record"))
        daily = _daily_equity(rec)
        pnls = daily["pnl"].tolist()
        assert pnls == pytest.approx([0.0, 0.0], abs=1e-9), f"{backend} leaked roll gap: {pnls}"
        assert daily["equity"].tolist() == pytest.approx([PARITY_INITIAL_CAPITAL] * 2, abs=1e-9)
        pos = rec.daily_positions.to_pandas().set_index(["session_date", "instrument_id"])["qty"].to_dict()
        assert pos == {(days[0], "RB2605.SHFE"): 10.0, (days[1], "RB2610.SHFE"): 10.0}, f"{backend} roll pos={pos}"

    # Inject delta into a copy of nautilus record equity/pnl and re-hash -> S7 must reject with equity_mismatch.
    src_rec = _artifact_path(results["nautilus"], "execution_record")
    tampered = tmp_path / "tampered_record"
    shutil.copytree(src_rec, tampered)
    eq_path = tampered / "equity.parquet"
    eq_tbl = pq.read_table(eq_path)
    eq_df = eq_tbl.to_pandas()
    eq_df.loc[1, "pnl"] += delta
    eq_df.loc[1, "equity"] += delta
    pq.write_table(pa.Table.from_pandas(eq_df, schema=eq_tbl.schema, preserve_index=False), eq_path)
    meta_path = tampered / "record.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["tables"]["equity"]["sha256"] = hashlib.sha256(eq_path.read_bytes()).hexdigest()
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    snap_manifest = _artifact_path(results["nautilus"], "snapshot_manifest")
    imp = import_execution_record(
        tampered, signal_pack=pack, snapshot_manifest=snap_manifest, slot=slot,
        execution_dir=tmp_path / "imp_out",
        options=ImportVerificationOptions(initial_capital=PARITY_INITIAL_CAPITAL),
    )
    assert not imp.ok and imp.failed_check_id == "equity_mismatch"


@pytest.mark.slow
def test_ce3_i5_rb_calendar_spread_e2e(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """CE #3 (I5): synthetic RB calendar spread E2E passes gate and matches hand-calculated rounding deviations."""
    days = ["2026-01-05", "2026-01-06"]
    t0, t1 = (_session_open_and_terminal_utc(d)[0] for d in days)
    bars = [
        *_session_bars("RB2605.SHFE", days[0], 3400.0, 3430.0), *_session_bars("RB2610.SHFE", days[0], 3450.0, 3440.0),
        *_session_bars("RB2605.SHFE", days[1], 3430.0, 3460.0), *_session_bars("RB2610.SHFE", days[1], 3440.0, 3420.0),
    ]
    sigs = [
        {"timestamp_utc": t0, "session_id": days[0], "instrument_id": "RB2605.SHFE", "target_weight": 0.35, "leg_id": "near", "spread_group_id": "rb_cal"},
        {"timestamp_utc": t0, "session_id": days[0], "instrument_id": "RB2610.SHFE", "target_weight": -0.35, "leg_id": "far", "spread_group_id": "rb_cal"},
        {"timestamp_utc": t1, "session_id": days[1], "instrument_id": "RB2605.SHFE", "target_weight": 0.35, "leg_id": "near", "spread_group_id": "rb_cal"},
        {"timestamp_utc": t1, "session_id": days[1], "instrument_id": "RB2610.SHFE", "target_weight": -0.35, "leg_id": "far", "spread_group_id": "rb_cal"},
    ]
    pack, _, out_root, _, _ = s8._build_nautilus_1h_cli_case(
        tmp_path, monkeypatch, bars, sigs, initial_capital=PARITY_INITIAL_CAPITAL,
        initial_prev_close={"RB2605.SHFE": 3400.0, "RB2610.SHFE": 3450.0},
    )
    rules = _write_shared_rules(tmp_path / "rb_rules.json", fee_rate=0.0)
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({"backtest": {
        "initial_capital": PARITY_INITIAL_CAPITAL,
        "rules_path": str(rules),
        "weight_tolerance": 0.05,
        "initial_prev_close": {"RB2605.SHFE": 3400.0, "RB2610.SHFE": 3450.0},
        "gate": {"max_drawdown": 0.05, "max_abs_weight_deviation": 0.05},
    }}), encoding="utf-8")
    rc, res = s8._run_real_nautilus_cli(pack, cfg, out_root, capsys, run_id="rb_spread_e2e")
    assert rc == 0 and res["ok"], (res.get("summary"), res.get("error"), res.get("stderr_tail"))
    assert res["metrics"]["gate"]["passed"] is True
    assert res["metrics"]["record_metrics"]["n_days"] == 2

    rec_dir = _artifact_path(res, "execution_record")
    log = json.loads((rec_dir.parent / "job" / "runner.log").read_text(encoding="utf-8"))
    assert "rb_cal" in log["spreads"]

    dev_df = pd.read_parquet(_artifact_path(res, "execution_loss_deviations"))
    actual = dev_df.set_index(["timestamp_utc", "instrument_id"])
    expected = {
        (t0, "RB2605.SHFE"): (1_000_000.0, 3400.0, 10, 0.35),
        (t0, "RB2610.SHFE"): (1_000_000.0, 3450.0, -10, -0.35),
        (t1, "RB2605.SHFE"): (1_004_000.0, 3430.0, 10, 0.35),
        (t1, "RB2610.SHFE"): (1_004_000.0, 3440.0, -10, -0.35),
    }
    assert actual.index.is_unique and set(actual.index) == set(expected)
    for key, (equity, price, lots, target) in expected.items():
        assert actual.at[key, "actual_qty"] == lots
        one_lot = price * RB_MULTIPLIER / equity
        assert actual.at[key, "weight_deviation"] == pytest.approx(lots * one_lot - target)
        assert actual.at[key, "abs_deviation"] < one_lot
    checks = res["metrics"]["gate"]["checks"]
    assert {c["id"] for c in checks if c["passed"]} == {"max_drawdown", "max_abs_weight_deviation"}


@pytest.mark.slow
def test_ce5_lockfile_1byte_change_invalidates_run_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """CE #5: changing uv.lock by 1 byte invalidates env + S5 run_key and forces re-execution without reuse."""
    adapter = NautilusBackendAdapter()
    real_lock = adapter.lockfile_path()
    real_env = check_env(adapter)
    if real_env.status != "ok":
        pytest.skip(f"Nautilus env unavailable ({real_env.status}): {real_env.detail}; repair: {real_env.repair_command}")
    real_py = real_env.env_dir / "bin" / "python"

    lock_copy = tmp_path / "uv.lock"
    lock_copy.write_bytes(real_lock.read_bytes())
    monkeypatch.setattr(NautilusBackendAdapter, "lockfile_path", lambda self: lock_copy)

    day = "2026-01-05"
    t0 = _session_open_and_terminal_utc(day)[0]
    bars = _session_bars("RB2605.SHFE", day, 3400.0, 3410.0)
    sigs = [{"timestamp_utc": t0, "session_id": day, "instrument_id": "RB2605.SHFE", "target_weight": 0.10}]
    pack, _, out_root, _, _ = s8._build_nautilus_1h_cli_case(
        tmp_path, monkeypatch, bars, sigs, initial_prev_close={"RB2605.SHFE": 3400.0}
    )
    rules = _write_shared_rules(tmp_path / "rb_rules.json", fee_rate=0.0)
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({"backtest": {
        "initial_capital": PARITY_INITIAL_CAPITAL, "rules_path": str(rules),
        "weight_tolerance": 1.0, "initial_prev_close": {"RB2605.SHFE": 3400.0},
    }}), encoding="utf-8")

    rc1, r1 = s8._run_real_nautilus_cli(pack, cfg, out_root, capsys, run_id="lock_v1")
    assert rc1 == 0 and r1["ok"] and r1["metrics"]["reused"] is False
    rc2, r2 = s8._run_real_nautilus_cli(pack, cfg, out_root, capsys, run_id="lock_v1_cached")
    assert rc2 == 0 and r2["ok"] and r2["metrics"]["reused"] is True
    assert r2["metrics"]["run_key"] == r1["metrics"]["run_key"]

    # Mutate lockfile by 1 byte -> un-synced env fails closed (no reuse).
    lock_copy.write_bytes(lock_copy.read_bytes() + b"\n")
    new_sha = sha256_file(lock_copy)
    rc_bad, r_bad = s8._run_cli(
        ["backtest", "--backend", "nautilus", "--bundle", str(pack), "--config", str(cfg), "--output-root", str(out_root), "--run-id", "lock_v2_unsynced"],
        capsys,
    )
    assert rc_bad != 0 and r_bad["summary"]["reason"] in ("backend_env_missing", "backend_env_mismatch")

    # Register a synced temp env for new_sha delegating to real_py -> must re-execute with new run_key.
    tmp_env_root = tmp_path / "envs"
    new_env = env_dir_for(adapter.backend_id, new_sha, env_root=tmp_env_root)
    (new_env / "bin").mkdir(parents=True)
    py_wrap = new_env / "bin" / "python"
    py_wrap.write_text(f"#!/bin/sh\nexec \"{real_py}\" \"$@\"\n", encoding="utf-8")
    py_wrap.chmod(py_wrap.stat().st_mode | stat.S_IXUSR)
    (new_env / ENV_META_FILENAME).write_text(json.dumps({"lockfile_sha256": new_sha}), encoding="utf-8")

    rc3, r3 = s8._run_cli(
        ["backtest", "--backend", "nautilus", "--bundle", str(pack), "--config", str(cfg),
         "--output-root", str(out_root), "--env-root", str(tmp_env_root), "--run-id", "lock_v2_synced"],
        capsys,
    )
    assert rc3 == 0 and r3["ok"], (r3.get("summary"), r3.get("error"), r3.get("stderr_tail"))
    assert r3["metrics"]["reused"] is False
    assert r3["metrics"]["run_key"] != r1["metrics"]["run_key"]


def _write_dash_record(tmp_path: Path, equity: list[float], pnl: list[float]) -> Path:
    tables = {k: pa.Table.from_pylist([], schema=TABLE_SCHEMAS[k]) for k in ("fills", "daily_positions", "costs")}
    ts = pd.to_datetime(["2026-01-30T13:00:00Z", "2026-02-02T06:30:00Z"])
    return write_execution_record(
        tmp_path / "rb", **tables, backend_id="vectorbt_native", backend_version="1",
        bundle_hash="a" * 64, signal_file_sha256="b" * 64,
        snapshot_manifest_sha256="c" * 64, backend_config_sha256="d" * 64,
        equity={"timestamp_utc": ts, "session_date": ["2026-02-02"] * 2, "equity": equity, "pnl": pnl},
    )


def test_dashboard_month_uses_trading_session(tmp_path: Path) -> None:
    """Gate 1 B1 (I2): cross-month night session bars aggregate under trading session_date, not UTC date."""
    _write_dash_record(tmp_path, [110.0, 121.0], [10.0, 11.0])
    detail = dash_pa.build_backtest_detail_payload(tmp_path, "rb")
    january, february = detail["monthly_returns"][0]["months"][:2]
    assert january is None
    assert february == pytest.approx(0.21)


def test_dashboard_keeps_first_loss_before_zero_equity(tmp_path: Path) -> None:
    """Gate 1 B2: positive initial_capital anchor is preserved when a later bar reaches zero equity."""
    _write_dash_record(tmp_path, [90.0, 0.0], [-10.0, -90.0])
    series = dash_pa.build_backtest_detail_payload(tmp_path, "rb")["series"]
    assert series["returns"] == pytest.approx([-0.10, -1.0])
    assert series["drawdown"] == pytest.approx([-0.10, -1.0])


# ---------------------------------------------------------------------------
# (3.2d0): per-bar rebuild helper & I3/I6 dual-backend parity suite
# ---------------------------------------------------------------------------

_PARITY_QTY_EPS = 1e-12


def _bucket_strategy_for_freq(frequency: str) -> str:
    return "session" if frequency == "1d" else "segment_anchored"


def _session_bar_starts(session_id: str, frequency: str) -> list[pd.Timestamp]:
    cal = s6._make_slot(load_market_db_profile_yaml("config/markets/cn_futures/database.yaml")).calendar
    sched = BarSchedule(
        cal, Frequency.parse(frequency), view="ETH", bucket_strategy=_bucket_strategy_for_freq(frequency)
    )
    return [pd.Timestamp(s).tz_convert("UTC") for s in sched.for_session(session_id)["start_utc"]]


def _freq_session_bars(
    cid: str, session_id: str, frequency: str, o: float, c: float
) -> list[tuple[Any, ...]]:
    starts = _session_bar_starts(session_id, frequency)
    t_open, t_term = starts[0], starts[-1]
    hi, lo = max(o, c), min(o, c)
    out: list[tuple[Any, ...]] = [(cid, t_open, frequency, o, hi, lo, c, 500.0)]
    if frequency != "1d" and t_term != t_open:
        out.append((cid, t_term, frequency, c, c, c, c, 500.0))
    return out


def _rb_contract_month(instrument_id: str) -> str:
    code = instrument_id.split(".", 1)[0]
    digits = "".join(ch for ch in code if ch.isdigit())
    return f"20{digits[:2]}-{digits[2:4]}"


def _write_custom_rb_rules(
    path: Path,
    *,
    fee_open: float = 0.0,
    fee_close: float = 0.0,
    fee_close_today: float = 0.0,
    fee_mode: str = "notional_rate",
    limit_pct: float = 0.10,
    margin_rate: float = 0.1,
    maintenance_margin_rate: float | None = None,
) -> Path:
    product: dict[str, Any] = {
        "fee_mode": fee_mode,
        "fee_open": fee_open,
        "fee_close": fee_close,
        "fee_close_today": fee_close_today,
        "margin_rate": margin_rate,
        "limit_pct": limit_pct,
        "tick_size": 1.0,
    }
    if maintenance_margin_rate is not None:
        product["maintenance_margin_rate"] = maintenance_margin_rate
    payload = {
        "schema_version": "execution_rules.v1",
        "product_root_inference": "prefix_alpha",
        "fee_model": {"kind": "offset_schedule", "supports_close_today": True, "stamp_duty_sell_rate": 0.0},
        "price_limit_model": {"enabled": True, "limit_reference": "prev_close"},
        "contracts": {},
        "products": {"RB": product},
    }
    path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
    return path


def _load_snapshot_bars(snapshot: Path | str | Any) -> pd.DataFrame:
    if hasattr(snapshot, "snapshot_dir") and hasattr(snapshot, "manifest"):
        snap_dir = Path(snapshot.snapshot_dir)
        manifest = snapshot.manifest.to_dict() if hasattr(snapshot.manifest, "to_dict") else dict(snapshot.manifest)
    else:
        snap_path = Path(snapshot)
        manifest_path = snap_path if snap_path.is_file() else snap_path / "manifest.json"
        snap_dir = manifest_path.parent
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    frames: list[pd.DataFrame] = []
    for info in (manifest.get("tables") or {}).values():
        if not isinstance(info, dict) or not info.get("relpath"):
            continue
        tbl_path = snap_dir / str(info["relpath"])
        df = pd.read_parquet(tbl_path)
        if {"instrument_id", "timestamp_utc", "close"}.issubset(df.columns):
            frames.append(df)
    if not frames:
        raise ValueError(f"Snapshot {snap_dir} contains no OHLC bar tables")
    bars = pd.concat(frames, ignore_index=True)
    bars["instrument_id"] = bars["instrument_id"].astype(str).str.strip()
    bars["timestamp_utc"] = pd.to_datetime(bars["timestamp_utc"], utc=True)
    return bars.sort_values(["timestamp_utc", "instrument_id"], kind="mergesort").reset_index(drop=True)


def _rebuild_nautilus_bars(
    record_dir: Path | str,
    snapshot: Path | str | Any,
    *,
    initial_capital: float | None = None,
    session_by_ts: dict[pd.Timestamp, str] | None = None,
    fill_bar_map: dict[pd.Timestamp, pd.Timestamp] | None = None,
) -> pd.DataFrame:
    """Rebuild per-bar positions and mark-to-market equity from execution_record.v2 + snapshot bars."""
    rec = read_execution_record(record_dir)
    fills, costs = rec.fills.to_pandas(), rec.costs.to_pandas()
    eq_rec = rec.equity.to_pandas().sort_values("timestamp_utc", kind="mergesort").reset_index(drop=True)
    if eq_rec.empty:
        raise ValueError("execution_record equity table is empty")

    bars = _load_snapshot_bars(snapshot)
    init_cap = (
        float(initial_capital)
        if initial_capital is not None
        else float(eq_rec.iloc[0]["equity"] - eq_rec.iloc[0]["pnl"])
    )
    eq_eod = eq_rec.groupby("session_date", sort=True, as_index=False).agg(
        timestamp_utc=("timestamp_utc", "max"), equity=("equity", "last"), pnl=("pnl", "sum")
    ).sort_values("timestamp_utc", kind="mergesort").reset_index(drop=True)
    sess_dates = eq_eod["session_date"].astype(str).tolist()
    sess_ends = [pd.Timestamp(t).tz_convert("UTC") for t in eq_eod["timestamp_utc"]]
    sess_col = "session_id" if "session_id" in bars.columns else ("session_date" if "session_date" in bars.columns else None)

    bar_ts_list = sorted({pd.Timestamp(t).tz_convert("UTC") for t in bars["timestamp_utc"]})
    ts_session: dict[pd.Timestamp, str] = {}
    close_by_ts: dict[pd.Timestamp, dict[str, float]] = {}
    for row in bars.to_dict(orient="records"):
        ts = pd.Timestamp(row["timestamp_utc"]).tz_convert("UTC")
        if session_by_ts is not None and ts in session_by_ts:
            ts_session[ts] = session_by_ts[ts]
        elif sess_col is not None and pd.notna(row.get(sess_col)):
            ts_session[ts] = str(row[sess_col])
        elif ts not in ts_session:
            idx = bisect_left(sess_ends, ts)
            if idx >= len(sess_dates):
                raise ValueError(f"Snapshot bar {ts} is after final equity session end {sess_ends[-1]}")
            ts_session[ts] = sess_dates[idx]
        c_val = row.get("close")
        if c_val is not None and pd.notna(c_val) and math.isfinite(float(c_val)):
            close_by_ts.setdefault(ts, {})[str(row["instrument_id"])] = float(c_val)

    last_ts_of_session = {ts_session[ts]: ts for ts in bar_ts_list}
    fills_by_ts: dict[pd.Timestamp, list[dict[str, Any]]] = {}
    fills_by_sess: dict[str, list[dict[str, Any]]] = {}
    if not fills.empty:
        fills = fills.copy()
        fills["timestamp_utc"] = pd.to_datetime(fills["timestamp_utc"], utc=True)
        for row in fills.sort_values(["timestamp_utc", "fill_id"], kind="mergesort").to_dict(orient="records"):
            raw_ts = pd.Timestamp(row["timestamp_utc"]).tz_convert("UTC")
            ts = fill_bar_map.get(raw_ts, raw_ts) if fill_bar_map is not None else raw_ts
            if ts not in ts_session:
                raise ValueError(f"Fill timestamp {raw_ts} ({row['instrument_id']}) not found in snapshot bars")
            fills_by_ts.setdefault(ts, []).append(row)
            fills_by_sess.setdefault(ts_session[ts], []).append(row)

    cost_by_sess = {str(r["session_date"]): r for r in costs.to_dict(orient="records")}
    slip_by_fill_id: dict[str, float] = {}
    other_by_ts: dict[pd.Timestamp, float] = {}
    for sess in sess_dates:
        if (crow := cost_by_sess.get(sess)) is None:
            continue
        comm_t, slip_t, other_t = float(crow["commission"]), float(crow["slippage"]), float(crow["other"])
        s_fills = fills_by_sess.get(sess, [])
        comm_fills = sum(float(f["fee"]) for f in s_fills)
        if not math.isclose(comm_fills, comm_t, rel_tol=1e-9, abs_tol=1e-6):
            raise ValueError(f"Session {sess} fill fee sum {comm_fills} != costs.commission {comm_t}")
        total_notional = sum(abs(float(f["qty"]) * float(f["price"]) * float(f["multiplier"])) for f in s_fills)
        if slip_t != 0.0:
            if total_notional > 0.0:
                for f in s_fills:
                    notional = abs(float(f["qty"]) * float(f["price"]) * float(f["multiplier"]))
                    slip_by_fill_id[str(f["fill_id"])] = slip_t * (notional / total_notional)
            elif sess not in last_ts_of_session:
                raise ValueError(f"Empty session {sess} has non-zero slippage {slip_t}")
            else:
                raise ValueError(f"Session {sess} has non-zero slippage {slip_t} without fills")
        if other_t != 0.0:
            if sess in last_ts_of_session:
                other_by_ts[last_ts_of_session[sess]] = other_t
            else:
                raise ValueError(f"Empty session {sess} has non-zero other cost {other_t}")

    mults: dict[str, float] = {}
    prev_pos: dict[str, float] = {}
    prev_close: dict[str, float] = {}
    running_eq = init_cap
    rows_out: list[dict[str, Any]] = []
    for ts in bar_ts_list:
        bar_closes = close_by_ts.get(ts, {})
        gross_pnl = sum(q * (bar_closes.get(c, prev_close[c]) - prev_close[c]) * mults[c] for c, q in prev_pos.items())
        cur_pos = dict(prev_pos)
        fee_sum, slip_sum = 0.0, 0.0
        for fill in fills_by_ts.get(ts, ()):
            cid, qty, mult = str(fill["instrument_id"]), float(fill["qty"]), float(fill["multiplier"])
            signed = qty if str(fill["side"]).strip().lower() == "buy" else -qty
            mults[cid] = mult
            mark = bar_closes.get(cid, prev_close.get(cid, float(fill["price"])))
            cur_pos[cid] = cur_pos.get(cid, 0.0) + signed
            gross_pnl += signed * (mark - float(fill["price"])) * mult
            fee_sum += float(fill["fee"])
            slip_sum += slip_by_fill_id.get(str(fill["fill_id"]), 0.0)
        # Both vectorbt_native and nautilus fold slippage into fills.fee (importer.py:531-537).
        net_pnl = gross_pnl - fee_sum - other_by_ts.get(ts, 0.0)
        running_eq += net_pnl
        prev_pos = {cid: q for cid, q in sorted(cur_pos.items()) if abs(q) > _PARITY_QTY_EPS}
        prev_close.update(bar_closes)
        rows_out.append({
            "timestamp_utc": ts, "session_date": ts_session[ts], "equity": running_eq,
            "pnl": net_pnl, "commission": fee_sum, "slippage": slip_sum, "positions": dict(prev_pos),
        })

    rebuilt = pd.DataFrame(rows_out)
    rebuilt_by_sess = {
        str(r["session_date"]): (float(r["equity"]), dict(r["positions"]))
        for r in rebuilt.groupby("session_date", sort=True, as_index=False).last().to_dict(orient="records")
    } if not rebuilt.empty else {}
    unexpected_sess = sorted(set(rebuilt_by_sess) - set(sess_dates))
    assert not unexpected_sess, f"Rebuilt sessions not in execution_record: {unexpected_sess}"

    # Verify every session in equity.parquet: bar-bearing sessions match rebuilt EOD equity;
    # empty sessions are allowed only while flat with zero fills/costs and unchanged equity.
    carried_pos: dict[str, float] = {}
    prev_rec_eq = init_cap
    for row in eq_eod.to_dict(orient="records"):
        sess = str(row["session_date"])
        rec_eq, rec_pnl = float(row["equity"]), float(row["pnl"])
        if sess in rebuilt_by_sess:
            carried_eq, carried_pos = rebuilt_by_sess[sess]
            rel = abs(rec_eq - carried_eq) / max(abs(rec_eq), abs(carried_eq), 1.0)
            assert rel <= PARITY_EQUITY_REL_TOL, f"Rebuilt EOD equity mismatch on {sess}: rec={rec_eq} vs rebuilt={carried_eq} (rel={rel})"
        else:
            assert not carried_pos, f"Empty session {sess} while holding positions: {carried_pos}"
            assert not fills_by_sess.get(sess), f"Empty session {sess} has fills: {fills_by_sess[sess]}"
            assert abs(rec_eq - prev_rec_eq) <= 1e-6 and abs(rec_pnl) <= 1e-6, (
                f"Empty session {sess} equity/pnl drift: rec_eq={rec_eq} prev_rec_eq={prev_rec_eq} rec_pnl={rec_pnl}"
            )
        prev_rec_eq = rec_eq
    return rebuilt


def _assert_position_identity(
    bars_df: pd.DataFrame,
    fills_df: pd.DataFrame,
    *,
    daily_positions_df: pd.DataFrame | None = None,
    fill_bar_map: dict[pd.Timestamp, pd.Timestamp] | None = None,
    tol: float = 1e-9,
) -> None:
    """Assert pos_t = pos_{t-1} + sum(fills_t) at every bar, and optionally verify EOD daily_positions."""
    fills_by_ts: dict[pd.Timestamp, list[tuple[str, float]]] = {}
    if not fills_df.empty:
        for row in fills_df.to_dict(orient="records"):
            raw_ts = pd.Timestamp(row["timestamp_utc"]).tz_convert("UTC")
            ts = fill_bar_map.get(raw_ts, raw_ts) if fill_bar_map is not None else raw_ts
            qty = float(row["qty"])
            signed = qty if str(row["side"]).strip().lower() == "buy" else -qty
            fills_by_ts.setdefault(ts, []).append((str(row["instrument_id"]), signed))

    expected: dict[str, float] = {}
    for row in bars_df.sort_values("timestamp_utc", kind="mergesort").to_dict(orient="records"):
        ts = pd.Timestamp(row["timestamp_utc"]).tz_convert("UTC")
        for cid, signed in fills_by_ts.get(ts, ()):
            new_q = expected.get(cid, 0.0) + signed
            if abs(new_q) <= _PARITY_QTY_EPS:
                expected.pop(cid, None)
            else:
                expected[cid] = new_q
        actual = {str(c): float(q) for c, q in row["positions"].items() if abs(float(q)) > _PARITY_QTY_EPS}
        assert set(actual) == set(expected), f"Position keys mismatch at {ts}: actual={actual} vs expected={expected}"
        for cid, exp_q in expected.items():
            assert abs(actual[cid] - exp_q) <= tol, f"Position qty mismatch at {ts} {cid}: {actual[cid]} vs {exp_q}"

    if daily_positions_df is not None:
        eod_actual: dict[tuple[str, str], float] = {}
        eod_rows = bars_df.sort_values("timestamp_utc", kind="mergesort").groupby("session_date", sort=True).last()
        for sess_date, row in eod_rows.iterrows():
            for cid, q in row["positions"].items():
                if abs(float(q)) > _PARITY_QTY_EPS:
                    eod_actual[(str(sess_date), str(cid))] = float(q)
        eod_rec = {
            (str(r["session_date"]), str(r["instrument_id"])): float(r["qty"])
            for r in daily_positions_df.to_dict(orient="records")
            if abs(float(r["qty"])) > _PARITY_QTY_EPS
        }
        assert set(eod_actual) == set(eod_rec), f"EOD position keys mismatch: {eod_actual} vs {eod_rec}"
        for key, exp_q in eod_rec.items():
            assert abs(eod_actual[key] - exp_q) <= tol, f"EOD qty mismatch at {key}: {eod_actual[key]} vs {exp_q}"


def _run_dual_backend_case(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    frequency: str,
    bars: list[tuple[Any, ...]],
    sigs: list[dict[str, Any]],
    *,
    initial_capital: float = PARITY_INITIAL_CAPITAL,
    initial_prev_close: dict[str, float],
    fee_open: float = 0.0,
    fee_close: float = 0.0,
    fee_close_today: float = 0.0,
    limit_pct: float = 0.10,
    weight_tolerance: float = 1.0,
    leverage: float = 1.0,
    target_weight_basis: str = "notional",
    slippage_rate: float = 0.0,
    lot_size: int = 1,
    lot_rounding: str = "floor",
    margin_rate: float = 0.1,
    maintenance_margin_rate: float | None = None,
    insufficient_margin_policy: str = "clip",
    liquidation_policy: str = "liquidate",
    missing_execution_bar_policy: str = "raise",
    roll_close_fallback_policy: str = "raise",
    backends: tuple[str, ...] = ("vectorbt_native", "nautilus"),
    backend_overrides: dict[str, dict[str, Any]] | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    gate: dict[str, float] | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any], Path]:
    profile = replace(
        load_market_db_profile_yaml("config/markets/cn_futures/database.yaml"),
        calendar_coverage="2025-12-01..2026-02-01",
        profile_hash="",
    )
    db = tmp_path / "market.duckdb"
    init_market_db(db, profile)
    cids = sorted({str(r[0]) for r in bars})
    bucket_strategy = _bucket_strategy_for_freq(frequency)
    with duckdb.connect(str(db)) as c:
        c.execute(
            "CREATE TABLE market_bars (instrument_id VARCHAR, timestamp_utc TIMESTAMPTZ, frequency VARCHAR, "
            "open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, volume DOUBLE)"
        )
        c.executemany("INSERT INTO market_bars VALUES (?, ?, ?, ?, ?, ?, ?, ?)", bars)
        meta_rows = [
            (cid, "SHFE", "futures", "Asia/Shanghai", "SHFE_RB", "SHFE_Day", "RB", RB_MULTIPLIER,
             _rb_contract_month(cid), _rb_contract_month(cid), "none", None)
            for cid in cids
        ]
        c.execute(
            "CREATE TABLE instrument_metadata (instrument_id VARCHAR, exchange VARCHAR, asset_class VARCHAR, "
            "timezone VARCHAR, calendar_id VARCHAR, rth_reference_calendar VARCHAR, product_root VARCHAR, "
            "point_value DOUBLE, contract_expiry VARCHAR, contract_month VARCHAR, price_adjustment VARCHAR, "
            "custom_sessions VARCHAR)"
        )
        c.executemany("INSERT INTO instrument_metadata VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", meta_rows)
        slot = build_cn_futures_slot(c, product_root="RB", slot_id="cn_futures_rb", currency="CNY", view="ETH")
        register_entry(c, CatalogEntry(
            frequency, "market_bars", calendar_hash=slot.calendar.calendar_hash, bucket_strategy=bucket_strategy,
        ))
    bundle, _ = s8._write_bundle(tmp_path / f"bundle_{frequency}", slot, frequency=frequency)
    pack = tmp_path / "pack"
    SignalExportTarget().export(bundle, pack, target_positions=pd.DataFrame(sigs), market_db=db, slot=slot)
    rules_path = _write_custom_rb_rules(
        tmp_path / "shared_rb_rules.json",
        fee_open=fee_open, fee_close=fee_close, fee_close_today=fee_close_today,
        limit_pct=limit_pct, margin_rate=margin_rate,
        maintenance_margin_rate=maintenance_margin_rate,
    )
    out_root = tmp_path / "out"
    monkeypatch.setenv("QUANT_DATA_BINDINGS", json.dumps({"market_dbs": {profile.db_id: str(db)}}))

    results: dict[str, dict[str, Any]] = {}
    with monkeypatch.context() as mp_slot:
        if lot_size != 1:
            import slots.cn_futures as cn_futures_mod

            orig_build_slot = cn_futures_mod.build_cn_futures_slot

            def _build_with_lot_size(*args: Any, **kwargs: Any) -> Any:
                built = orig_build_slot(*args, **kwargs)
                built.universe.specs = {
                    cid: replace(spec, qty_step=float(lot_size), min_qty=float(lot_size)) for cid, spec in built.universe.specs.items()
                }
                return built

            mp_slot.setattr(cn_futures_mod, "build_cn_futures_slot", _build_with_lot_size)
        for backend in backends:
            fe_cfg: dict[str, Any] = {
                "lot_rounding": lot_rounding,
                "target_weight_basis": target_weight_basis,
                "leverage": leverage,
                "margin_rate": margin_rate,
            }
            if maintenance_margin_rate is not None:
                fe_cfg["maintenance_margin_rate"] = maintenance_margin_rate
            if insufficient_margin_policy != "clip":
                fe_cfg["insufficient_margin_policy"] = insufficient_margin_policy
            if liquidation_policy != "liquidate":
                fe_cfg["liquidation_policy"] = liquidation_policy
            if missing_execution_bar_policy != "raise":
                fe_cfg["missing_execution_bar_policy"] = missing_execution_bar_policy
            if roll_close_fallback_policy != "raise":
                fe_cfg["roll_close_fallback_policy"] = roll_close_fallback_policy
            if backend_overrides and backend in backend_overrides:
                fe_cfg.update(backend_overrides[backend])
            bt_cfg: dict[str, Any] = {
                "initial_capital": initial_capital,
                "execution_price_field": PARITY_EXECUTION_PRICE_FIELD,
                "weight_tolerance": weight_tolerance,
                "slippage_rate": slippage_rate,
                "futures_execution": fe_cfg,
                **({"gate": gate} if gate is not None else {}),
            }
            if backend == "nautilus":
                bt_cfg["rules_path"] = str(rules_path)
                bt_cfg["initial_prev_close"] = initial_prev_close
            cfg = tmp_path / f"{backend}_cfg.json"
            cfg.write_text(json.dumps({"backtest": bt_cfg}), encoding="utf-8")
            argv = [
                "backtest", "--backend", backend, "--bundle", str(pack),
                "--config", str(cfg), "--output-root", str(out_root), "--run-id", f"run_{backend}",
                *(["--start-date", start_date] if start_date else []),
                *(["--end-date", end_date] if end_date else []),
            ]
            captured_lots: dict[str, pd.DataFrame] = {}
            if backend == "vectorbt_native":
                from tools.agent_harness.handlers import _backtest_executors as bt_exec

                orig_sim = bt_exec.execute_portfolio_simulation

                def _capture_lots(*args: Any, **kwargs: Any) -> Any:
                    pf, diag = orig_sim(*args, **kwargs)
                    if hasattr(pf, "lots_history"):
                        captured_lots["frame"] = pf.lots_history.copy()
                    return pf, diag

                with monkeypatch.context() as mp:
                    mp.setattr(bt_exec, "execute_portfolio_simulation", _capture_lots)
                    rc, res = s8._run_cli(argv, capsys)
            else:
                rc, res = s8._run_cli(argv, capsys)
            reason = (res.get("summary") or {}).get("reason")
            if backend == "nautilus" and reason in ("backend_env_missing", "backend_env_mismatch"):
                pytest.skip(f"Nautilus env unavailable ({reason}): {res.get('error')}; repair: {res['metrics']['repair_command']}")
            assert rc == 0 and res["ok"], f"{backend} failed: {res.get('summary')} {res.get('error')} {res.get('stderr_tail')}"
            if "frame" in captured_lots:
                res["_lots_history"] = captured_lots["frame"]
            results[backend] = res

    recs = {b: read_execution_record(_artifact_path(results[b], "execution_record")) for b in results}
    snap_manifest = _artifact_path(results["nautilus"], "snapshot_manifest")
    return results, recs, snap_manifest


def _lots_history_positions(lots: pd.DataFrame, frequency: str) -> dict[Any, dict[str, float]]:
    out: dict[Any, dict[str, float]] = {}
    for raw_idx, row in lots.iterrows():
        ts = pd.Timestamp(raw_idx)
        key: Any = ts.strftime("%Y-%m-%d") if frequency == "1d" else ts.tz_convert("UTC")
        out[key] = {
            str(col): float(val)
            for col, val in sorted(row.items())
            if pd.notna(val) and abs(float(val)) > _PARITY_QTY_EPS
        }
    return out


def _assert_dual_backend_parity_with_paths(
    results: dict[str, dict[str, Any]],
    recs: dict[str, Any],
    snap_manifest: Path,
    frequency: str,
    *,
    initial_capital: float = PARITY_INITIAL_CAPITAL,
    check_commission: bool = False,
    slippage_rate: float = 0.0,
) -> pd.DataFrame:
    nau_rec, vbt_rec = recs["nautilus"], recs["vectorbt_native"]
    nau_fills = (
        nau_rec.fills.to_pandas()
        .sort_values(["timestamp_utc", "instrument_id", "side"], kind="mergesort")
        .reset_index(drop=True)
    )
    vbt_fills = (
        vbt_rec.fills.to_pandas()
        .sort_values(["timestamp_utc", "instrument_id", "side"], kind="mergesort")
        .reset_index(drop=True)
    )
    assert len(nau_fills) == len(vbt_fills), f"Fill count mismatch: nautilus={len(nau_fills)} vs vbt={len(vbt_fills)}"
    nc_df = nau_rec.costs.to_pandas().sort_values("session_date").reset_index(drop=True)
    vc_df = vbt_rec.costs.to_pandas().sort_values("session_date").reset_index(drop=True)
    assert nc_df["session_date"].tolist() == vc_df["session_date"].tolist()
    assert nc_df["slippage"].tolist() == pytest.approx(vc_df["slippage"].tolist(), rel=PARITY_EQUITY_REL_TOL, abs=1e-12)
    for i in range(len(nau_fills)):
        nf, vf = nau_fills.iloc[i], vbt_fills.iloc[i]
        assert pd.Timestamp(nf["timestamp_utc"]).tz_convert("UTC") == pd.Timestamp(vf["timestamp_utc"]).tz_convert("UTC")
        assert str(nf["instrument_id"]) == str(vf["instrument_id"])
        assert str(nf["side"]).lower() == str(vf["side"]).lower()
        assert float(nf["qty"]) == pytest.approx(float(vf["qty"]), rel=PARITY_EQUITY_REL_TOL, abs=1e-9)
        assert float(nf["multiplier"]) == pytest.approx(float(vf["multiplier"]), rel=PARITY_EQUITY_REL_TOL, abs=1e-9)
        if slippage_rate > 0.0:
            # Nautilus applies unified 3-step slippage (price = raw * (1 +/- s), pure commission in fills.fee);
            # vectorbt_native futures ledger keeps raw price and folds slippage into fills.fee.
            exp_nau_px = float(vf["price"]) * (1.0 + slippage_rate if str(nf["side"]).lower() == "buy" else 1.0 - slippage_rate)
            assert float(nf["price"]) == pytest.approx(exp_nau_px, rel=PARITY_EQUITY_REL_TOL, abs=1e-9)
            exp_slip = abs(exp_nau_px - float(vf["price"])) * float(vf["qty"]) * float(vf["multiplier"])
            assert float(nf["fee"]) + exp_slip == pytest.approx(float(vf["fee"]), rel=PARITY_EQUITY_REL_TOL, abs=1e-9)
        else:
            assert float(nf["price"]) == pytest.approx(float(vf["price"]), rel=PARITY_EQUITY_REL_TOL, abs=1e-9)
            assert float(nf["fee"]) == pytest.approx(float(vf["fee"]), rel=PARITY_EQUITY_REL_TOL, abs=1e-9)

    nau_bars = _rebuild_nautilus_bars(
        _artifact_path(results["nautilus"], "execution_record"),
        snap_manifest,
        initial_capital=initial_capital,
    )
    _assert_position_identity(nau_bars, nau_fills, daily_positions_df=nau_rec.daily_positions.to_pandas())

    # Compare Nautilus rebuilt positions against independent VectorBT simulator pf.lots_history.
    assert "_lots_history" in results["vectorbt_native"], "Missing captured vectorbt_native pf.lots_history"
    vbt_pos_by_key = _lots_history_positions(results["vectorbt_native"]["_lots_history"], frequency)
    join_col = "session_date" if frequency == "1d" else "timestamp_utc"
    nau_keys = [
        str(r[join_col]) if frequency == "1d" else pd.Timestamp(r[join_col]).tz_convert("UTC")
        for r in nau_bars.to_dict(orient="records")
    ]
    assert set(nau_keys) == set(vbt_pos_by_key), (
        f"Bar keys mismatch between Nautilus rebuild and VectorBT lots_history: {nau_keys} vs {sorted(vbt_pos_by_key)}"
    )
    for key, nb_pos in zip(nau_keys, nau_bars["positions"].tolist()):
        assert nb_pos == vbt_pos_by_key[key], (
            f"Position mismatch at {key}: nautilus={nb_pos} vs vbt_lots_history={vbt_pos_by_key[key]}"
        )

    vbt_eq = vbt_rec.equity.to_pandas().sort_values("timestamp_utc", kind="mergesort").reset_index(drop=True)
    if join_col == "timestamp_utc":
        vbt_eq["timestamp_utc"] = pd.to_datetime(vbt_eq["timestamp_utc"], utc=True)
    merged = vbt_eq[[join_col, "equity", "pnl"]].merge(
        nau_bars[[join_col, "equity", "pnl"]], on=join_col, how="outer", suffixes=("_vbt", "_nau")
    )
    assert not merged.isna().any().any(), f"Per-bar equity alignment mismatch:\n{merged}"
    for _, row in merged.iterrows():
        a, b = float(row["equity_vbt"]), float(row["equity_nau"])
        rel = abs(a - b) / max(abs(a), abs(b), 1.0)
        assert rel <= PARITY_EQUITY_REL_TOL, f"Equity mismatch at {row[join_col]}: vbt={a} vs nau={b} (rel={rel})"
        pa_v, pb_v = float(row["pnl_vbt"]), float(row["pnl_nau"])
        assert abs(pa_v - pb_v) <= max(1e-6, PARITY_EQUITY_REL_TOL * max(abs(a), abs(b), 1.0)), (
            f"PnL mismatch at {row[join_col]}: vbt={pa_v} vs nau={pb_v}"
        )

    if check_commission:
        if slippage_rate > 0.0:
            assert (nc_df["commission"] + nc_df["slippage"]).tolist() == pytest.approx(
                vc_df["commission"].tolist(), rel=PARITY_EQUITY_REL_TOL, abs=1e-9
            )
        else:
            assert nc_df["commission"].tolist() == pytest.approx(vc_df["commission"].tolist(), rel=PARITY_EQUITY_REL_TOL, abs=1e-9)
    return nau_bars


@pytest.mark.slow
@pytest.mark.parametrize("frequency", ["1h", "1d"])
def test_d1_three_contract_two_rolls_bar_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], frequency: str
) -> None:
    """D1 (I3): 3 RB contracts and 2 consecutive rolls match bar-by-bar across both backends."""
    days = ["2026-01-05", "2026-01-06", "2026-01-07"]
    ts = [_session_bar_starts(d, frequency)[0] for d in days]
    bars = [
        *_freq_session_bars("RB2605.SHFE", days[0], frequency, 2500.0, 2600.0),
        *_freq_session_bars("RB2610.SHFE", days[0], frequency, 5050.0, 5050.0),
        *_freq_session_bars("RB2701.SHFE", days[0], frequency, 5100.0, 5100.0),
        *_freq_session_bars("RB2605.SHFE", days[1], frequency, 2600.0, 2600.0),
        *_freq_session_bars("RB2610.SHFE", days[1], frequency, 5050.0, 5150.0),
        *_freq_session_bars("RB2701.SHFE", days[1], frequency, 5100.0, 5100.0),
        *_freq_session_bars("RB2605.SHFE", days[2], frequency, 2600.0, 2600.0),
        *_freq_session_bars("RB2610.SHFE", days[2], frequency, 5150.0, 5150.0),
        *_freq_session_bars("RB2701.SHFE", days[2], frequency, 5100.0, 5200.0),
    ]
    sigs = [
        {"timestamp_utc": ts[0], "session_id": days[0], "instrument_id": "RB2605.SHFE", "target_weight": 0.25},
        {"timestamp_utc": ts[0], "session_id": days[0], "instrument_id": "RB2610.SHFE", "target_weight": 0.0},
        {"timestamp_utc": ts[0], "session_id": days[0], "instrument_id": "RB2701.SHFE", "target_weight": 0.0},
        {"timestamp_utc": ts[1], "session_id": days[1], "instrument_id": "RB2605.SHFE", "target_weight": 0.0},
        {"timestamp_utc": ts[1], "session_id": days[1], "instrument_id": "RB2610.SHFE", "target_weight": 0.50},
        {"timestamp_utc": ts[1], "session_id": days[1], "instrument_id": "RB2701.SHFE", "target_weight": 0.0},
        {"timestamp_utc": ts[2], "session_id": days[2], "instrument_id": "RB2605.SHFE", "target_weight": 0.0},
        {"timestamp_utc": ts[2], "session_id": days[2], "instrument_id": "RB2610.SHFE", "target_weight": 0.0},
        {"timestamp_utc": ts[2], "session_id": days[2], "instrument_id": "RB2701.SHFE", "target_weight": 0.50},
    ]
    results, recs, snap_manifest = _run_dual_backend_case(
        tmp_path, monkeypatch, capsys, frequency, bars, sigs,
        initial_prev_close={"RB2605.SHFE": 2500.0, "RB2610.SHFE": 5050.0, "RB2701.SHFE": 5100.0},
    )
    assert _runner_log(results["nautilus"])["rejected_orders"] == []
    nau_bars = _assert_dual_backend_parity_with_paths(results, recs, snap_manifest, frequency)
    eod_pos = recs["nautilus"].daily_positions.to_pandas().set_index(["session_date", "instrument_id"])["qty"].to_dict()
    assert eod_pos == {
        (days[0], "RB2605.SHFE"): 10.0,
        (days[1], "RB2610.SHFE"): 10.0,
        (days[2], "RB2701.SHFE"): 10.0,
    }
    assert nau_bars["equity"].iloc[-1] == pytest.approx(1_030_000.0, rel=PARITY_EQUITY_REL_TOL)


@pytest.mark.slow
@pytest.mark.parametrize("frequency", ["1h", "1d"])
def test_d2_multiplicative_roll_gap_bar_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], frequency: str
) -> None:
    """D2 (I3): multiplicative x1.5 roll gap produces zero equity pulse and matches bar-by-bar."""
    days = ["2026-01-05", "2026-01-06"]
    ts = [_session_bar_starts(d, frequency)[0] for d in days]
    p_old, p_new = 4000.0, 4000.0 * 1.5
    bars = [
        *_freq_session_bars("RB2605.SHFE", days[0], frequency, p_old, p_old),
        *_freq_session_bars("RB2610.SHFE", days[0], frequency, p_new, p_new),
        *_freq_session_bars("RB2605.SHFE", days[1], frequency, p_old, p_old),
        *_freq_session_bars("RB2610.SHFE", days[1], frequency, p_new, p_new),
    ]
    sigs = [
        {"timestamp_utc": ts[0], "session_id": days[0], "instrument_id": "RB2605.SHFE", "target_weight": 0.40},
        {"timestamp_utc": ts[0], "session_id": days[0], "instrument_id": "RB2610.SHFE", "target_weight": 0.0},
        {"timestamp_utc": ts[1], "session_id": days[1], "instrument_id": "RB2605.SHFE", "target_weight": 0.0},
        {"timestamp_utc": ts[1], "session_id": days[1], "instrument_id": "RB2610.SHFE", "target_weight": 0.60},
    ]
    results, recs, snap_manifest = _run_dual_backend_case(
        tmp_path, monkeypatch, capsys, frequency, bars, sigs,
        initial_prev_close={"RB2605.SHFE": p_old, "RB2610.SHFE": p_new},
    )
    assert _runner_log(results["nautilus"])["rejected_orders"] == []
    expected_fills = [
        (ts[0], "RB2605.SHFE", "buy", 10.0, p_old),
        (ts[1], "RB2605.SHFE", "sell", 10.0, p_old),
        (ts[1], "RB2610.SHFE", "buy", 10.0, p_new),
    ]
    for backend in ("vectorbt_native", "nautilus"):
        fdf = (
            recs[backend].fills.to_pandas()
            .sort_values(["timestamp_utc", "instrument_id", "side"], kind="mergesort")
            .reset_index(drop=True)
        )
        got = [
            (pd.Timestamp(r["timestamp_utc"]).tz_convert("UTC"), str(r["instrument_id"]),
             str(r["side"]).lower(), float(r["qty"]), float(r["price"]))
            for r in fdf.to_dict(orient="records")
        ]
        assert got == expected_fills, f"{backend} D2 fills mismatch: {got} vs {expected_fills}"
    nau_bars = _assert_dual_backend_parity_with_paths(results, recs, snap_manifest, frequency)
    assert nau_bars["pnl"].tolist() == pytest.approx([0.0] * len(nau_bars), abs=1e-9)
    assert nau_bars["equity"].tolist() == pytest.approx([PARITY_INITIAL_CAPITAL] * len(nau_bars), abs=1e-9)
    for backend in ("vectorbt_native", "nautilus"):
        raw_eq = recs[backend].equity.to_pandas().sort_values("timestamp_utc", kind="mergesort")
        assert raw_eq["pnl"].tolist() == pytest.approx([0.0] * len(raw_eq), abs=1e-9), (
            f"{backend} raw PnL pulse: {raw_eq['pnl'].tolist()}"
        )
        assert raw_eq["equity"].tolist() == pytest.approx([PARITY_INITIAL_CAPITAL] * len(raw_eq), abs=1e-9), (
            f"{backend} raw equity pulse: {raw_eq['equity'].tolist()}"
        )


@pytest.mark.slow
@pytest.mark.parametrize("mutation", ["no_fills", "intraday_pulse"])
def test_d2_rejects_missing_roll_or_pulse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], mutation: str
) -> None:
    """Gate 1 B1: D2 must fail if roll fills disappear or raw VectorBT PnL pulses by 0.25."""
    import sys

    original = _run_dual_backend_case

    def altered(tmp, mp, capture, frequency, bars, sigs, **kwargs):
        if mutation == "no_fills":
            sigs = [dict(sig, target_weight=0.0) for sig in sigs]
        results, records, snapshot = original(tmp, mp, capture, frequency, bars, sigs, **kwargs)
        if mutation == "intraday_pulse":
            rec = records["vectorbt_native"]
            eq = rec.equity.to_pandas()
            i, j = eq.index[eq["session_date"].eq("2026-01-06")]
            eq.loc[i, "equity"] += 0.25
            eq.loc[i, "pnl"] += 0.25
            eq.loc[j, "pnl"] -= 0.25
            records["vectorbt_native"] = replace(rec, equity=pa.Table.from_pandas(eq))
        return results, records, snapshot

    monkeypatch.setattr(sys.modules[__name__], "_run_dual_backend_case", altered)
    with pytest.raises(AssertionError):
        test_d2_multiplicative_roll_gap_bar_parity(tmp_path, monkeypatch, capsys, "1h")


@pytest.mark.slow
def test_d1_rejects_vectorbt_lot_history_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Gate 1 B2: D1 must fail when VectorBT native pf.lots_history drifts from Nautilus positions."""
    from tools.agent_harness.handlers import _backtest_executors as bt_exec

    simulate = bt_exec.execute_portfolio_simulation

    def altered(*args, **kwargs):
        portfolio, diagnostics = simulate(*args, **kwargs)
        lots = portfolio.lots_history
        assert lots.iloc[0]["RB2605.SHFE"] == 10
        lots.loc[lots.index[0], "RB2605.SHFE"] = 11
        return portfolio, diagnostics

    monkeypatch.setattr(bt_exec, "execute_portfolio_simulation", altered)
    with pytest.raises(AssertionError):
        test_d1_three_contract_two_rolls_bar_parity(tmp_path, monkeypatch, capsys, "1h")


@pytest.mark.parametrize("case", ["vectorbt_slip", "flat_empty_session"])
def test_rebuild_cost_and_empty_session_edges(monkeypatch: pytest.MonkeyPatch, case: str) -> None:
    """Gate 1 B3/B4: no double-charged VectorBT slippage, and valid flat empty sessions carry forward."""
    import sys
    from types import SimpleNamespace

    first, second = "2026-01-05", "2026-01-06"
    ts = pd.to_datetime([first + "T01:00Z", second + "T01:00Z"])
    contract = "RB2605.SHFE"
    slip = case == "vectorbt_slip"
    backend = "vectorbt_native" if slip else "nautilus"
    balances, pnl = ([960.0], [-40.0]) if slip else ([100_000.0] * 2, [0.0] * 2)
    eq = pa.table(dict(
        timestamp_utc=ts[:len(balances)],
        session_date=[first, second][:len(balances)],
        equity=balances,
        pnl=pnl,
    ))
    fill = dict(
        fill_id="f", timestamp_utc=ts[0], instrument_id=contract, side="buy",
        qty=1.0, price=4000.0, multiplier=10.0, fee=40.0,
    )
    fills = pa.Table.from_pylist([fill] if slip else [], schema=TABLE_SCHEMAS["fills"])
    costs = pa.table(dict(
        session_date=[first], commission=[40.0 if slip else 0.0],
        slippage=[40.0 if slip else 0.0], other=[0.0],
    ))
    record = SimpleNamespace(equity=eq, fills=fills, costs=costs, metadata=SimpleNamespace(backend_id=backend))
    bars = pd.DataFrame(dict(timestamp_utc=ts[:1], session_id=[first], instrument_id=[contract], close=[4000.0]))
    module = sys.modules[__name__]
    monkeypatch.setattr(module, "read_execution_record", lambda _: record)
    monkeypatch.setattr(module, "_load_snapshot_bars", lambda _: bars)
    out = _rebuild_nautilus_bars(Path("record"), Path("snapshot"))
    assert out["timestamp_utc"].tolist() == [ts[0]] and out["equity"].tolist() == balances[:1]


@pytest.mark.parametrize("backend, drift, slippage", [
    ("nautilus", 0.25, 0.0), ("vectorbt_native", 0.0, 40.0),
])
def test_rebuild_rejects_empty_session_accounting(monkeypatch, backend, drift, slippage):
    import sys
    from types import SimpleNamespace

    days = ["2026-01-05", "2026-01-06"]
    ts = pd.to_datetime([f"{day}T01:00Z" for day in days])
    equity = pa.table(dict(timestamp_utc=ts, session_date=days,
                           equity=[1_000_000.0, 1_000_000.0 + drift], pnl=[0.0, 0.0]))
    costs = pa.table(dict(session_date=days, commission=[0.0, 0.0],
                          slippage=[0.0, slippage], other=[0.0, 0.0]))
    fills = pa.Table.from_pylist([], schema=TABLE_SCHEMAS["fills"])
    record = SimpleNamespace(equity=equity, costs=costs, fills=fills,
                             metadata=SimpleNamespace(backend_id=backend))
    bars = pd.DataFrame(dict(timestamp_utc=ts[:1], session_id=days[:1],
                             instrument_id=["RB2605.SHFE"], close=[4000.0]))
    module = sys.modules[__name__]
    monkeypatch.setattr(module, "read_execution_record", lambda _: record)
    monkeypatch.setattr(module, "_load_snapshot_bars", lambda _: bars)
    with pytest.raises((AssertionError, ValueError), match="Empty session"):
        _rebuild_nautilus_bars(Path("record"), Path("snapshot"), initial_capital=1_000_000.0)


# ---------------------------------------------------------------------------
# (3.2d1): D5-D8 (leverage / margin basis / lot_size / slippage)
# ---------------------------------------------------------------------------


def _d5_to_d8_bars_and_sigs(
    frequency: str,
    *,
    day_ocs: list[tuple[float, float]],
    weights: list[float],
) -> tuple[list[str], list[pd.Timestamp], list[tuple[Any, ...]], list[dict[str, Any]]]:
    days = ["2026-01-05", "2026-01-06", "2026-01-07"][: len(day_ocs)]
    ts = [_session_bar_starts(d, frequency)[0] for d in days]
    bars = [
        bar
        for d, (o, c) in zip(days, day_ocs)
        for bar in _freq_session_bars("RB2605.SHFE", d, frequency, o, c)
    ]
    sigs = [
        {"timestamp_utc": t, "session_id": d, "instrument_id": "RB2605.SHFE", "target_weight": w}
        for t, d, w in zip(ts, days, weights)
    ]
    return days, ts, bars, sigs


@pytest.mark.slow
@pytest.mark.parametrize(
    "case_id,kwargs,day_ocs,weights,expected_fills,expected_eod_eq",
    [
        (
            "d5_leverage_2",
            {"leverage": 2.0},
            [(3400.0, 3420.0), (3420.0, 3420.0), (3420.0, 3400.0)],
            [0.1, 0.0, -0.1],
            [("buy", 5.0, 3400.0), ("sell", 5.0, 3420.0), ("sell", 5.0, 3420.0)],
            [1_001_000.0, 1_001_000.0, 1_002_000.0],
        ),
        (
            "d6_margin_basis",
            {"target_weight_basis": "margin"},
            [(3400.0, 3420.0), (3420.0, 3420.0)],
            [0.1, 0.0],
            [("buy", 29.0, 3400.0), ("sell", 29.0, 3420.0)],
            [1_005_800.0, 1_005_800.0],
        ),
        (
            "d7_lot_size_5_floor",
            {"lot_size": 5, "lot_rounding": "floor"},
            [(3400.0, 3420.0), (3420.0, 3420.0), (3420.0, 3420.0)],
            [0.45, 0.0, -0.45],
            [("buy", 10.0, 3400.0), ("sell", 10.0, 3420.0), ("sell", 10.0, 3420.0)],
            [1_002_000.0, 1_002_000.0, 1_002_000.0],
        ),
    ],
)
@pytest.mark.parametrize("frequency", ["1h", "1d"])
def test_d5_d6_d7_sizing_bar_parity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    frequency: str,
    case_id: str,
    kwargs: dict[str, Any],
    day_ocs: list[tuple[float, float]],
    weights: list[float],
    expected_fills: list[tuple[str, float, float]],
    expected_eod_eq: list[float],
) -> None:
    """D5-D7 (I5): leverage=2, margin basis, and lot_size=5 floor match bar-by-bar on both backends."""
    days, ts, bars, sigs = _d5_to_d8_bars_and_sigs(frequency, day_ocs=day_ocs, weights=weights)
    max_dev = {"d5_leverage_2": 0.02, "d6_margin_basis": 0.01, "d7_lot_size_5_floor": 0.15}[case_id]
    results, recs, snap_manifest = _run_dual_backend_case(
        tmp_path, monkeypatch, capsys, frequency, bars, sigs,
        initial_prev_close={"RB2605.SHFE": day_ocs[0][0]},
        weight_tolerance=max_dev,
        gate={"max_abs_weight_deviation": max_dev},
        **kwargs,
    )
    assert all(r["metrics"]["gate"]["passed"] is True for r in results.values())
    assert _runner_log(results["nautilus"])["rejected_orders"] == []
    nau_bars = _assert_dual_backend_parity_with_paths(
        results, recs, snap_manifest, frequency, check_commission=True
    )
    want = [(ts[i], "RB2605.SHFE", side, qty, px) for i, (side, qty, px) in enumerate(expected_fills)]
    for backend in ("vectorbt_native", "nautilus"):
        fdf = (
            recs[backend].fills.to_pandas()
            .sort_values(["timestamp_utc", "instrument_id", "side"], kind="mergesort")
            .reset_index(drop=True)
        )
        got = [
            (pd.Timestamp(r["timestamp_utc"]).tz_convert("UTC"), str(r["instrument_id"]),
             str(r["side"]).lower(), float(r["qty"]), float(r["price"]))
            for r in fdf.to_dict(orient="records")
        ]
        assert got == want, f"{case_id} ({frequency}) {backend} fills: {got} vs {want}"
    if case_id == "d7_lot_size_5_floor":
        raw_d0 = weights[0] * PARITY_INITIAL_CAPITAL / (day_ocs[0][0] * RB_MULTIPLIER)
        assert abs(raw_d0 - round(raw_d0)) > 0.1
        run_spec = json.loads(
            (_artifact_path(results["nautilus"], "execution_record").parent / "job" / "run_spec.json")
            .read_text(encoding="utf-8")
        )
        assert run_spec["contracts"][0]["lot_size"] == 5
        assert all(qty % 5.0 == 0.0 for _, qty, _ in expected_fills)
    eod_eq = nau_bars.groupby("session_date", sort=True)["equity"].last()
    assert eod_eq.index.tolist() == days
    assert eod_eq.tolist() == pytest.approx(expected_eod_eq, rel=PARITY_EQUITY_REL_TOL)


@pytest.mark.slow
@pytest.mark.parametrize("case_id,slippage_rate,w0,expected_qty", [
    ("d8_slip_0001", 0.001, 0.35, 10.0),
    ("d8_slip_subcent", 1e-7, 0.10, 2.0),
])
@pytest.mark.parametrize("frequency", ["1h", "1d"])
def test_d8_slippage_bar_parity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    frequency: str,
    case_id: str,
    slippage_rate: float,
    w0: float,
    expected_qty: float,
) -> None:
    """D8 (I5): slippage_rate=0.001 and a sub-cent (<0.01 CNY) fill match bar-by-bar including costs.slippage."""
    days, ts, bars, sigs = _d5_to_d8_bars_and_sigs(
        frequency, day_ocs=[(3400.0, 3420.0), (3420.0, 3420.0)], weights=[w0, 0.0]
    )
    results, recs, snap_manifest = _run_dual_backend_case(
        tmp_path, monkeypatch, capsys, frequency, bars, sigs,
        initial_prev_close={"RB2605.SHFE": 3400.0},
        weight_tolerance=50.0,
        slippage_rate=slippage_rate,
    )
    assert _runner_log(results["nautilus"])["rejected_orders"] == []
    nau_bars = _assert_dual_backend_parity_with_paths(
        results, recs, snap_manifest, frequency, check_commission=True, slippage_rate=slippage_rate
    )
    expected_slip = [
        slippage_rate * expected_qty * 3400.0 * RB_MULTIPLIER,
        slippage_rate * expected_qty * 3420.0 * RB_MULTIPLIER,
    ]
    if case_id == "d8_slip_subcent":
        assert all(0.0 < s < 0.01 for s in expected_slip)
    for backend in ("vectorbt_native", "nautilus"):
        cdf = recs[backend].costs.to_pandas().sort_values("session_date").reset_index(drop=True)
        assert cdf["session_date"].tolist() == days
        assert cdf["slippage"].tolist() == pytest.approx(expected_slip, rel=PARITY_EQUITY_REL_TOL, abs=1e-12)
        fdf = recs[backend].fills.to_pandas().sort_values("timestamp_utc").reset_index(drop=True)
        assert fdf["qty"].tolist() == [expected_qty, expected_qty]
        if backend == "nautilus":
            assert cdf["commission"].tolist() == pytest.approx([0.0, 0.0], abs=1e-12)
            assert fdf["price"].tolist() == pytest.approx(
                [3400.0 * (1.0 + slippage_rate), 3420.0 * (1.0 - slippage_rate)], abs=1e-12
            )
            assert fdf["fee"].tolist() == pytest.approx([0.0, 0.0], abs=1e-12)
        else:
            assert cdf["commission"].tolist() == pytest.approx(expected_slip, rel=PARITY_EQUITY_REL_TOL, abs=1e-12)
            assert fdf["price"].tolist() == [3400.0, 3420.0]
            assert fdf["fee"].tolist() == pytest.approx(expected_slip, rel=PARITY_EQUITY_REL_TOL, abs=1e-12)
    expected_eod = [
        PARITY_INITIAL_CAPITAL + expected_qty * 20.0 * RB_MULTIPLIER - expected_slip[0],
        PARITY_INITIAL_CAPITAL + expected_qty * 20.0 * RB_MULTIPLIER - expected_slip[0] - expected_slip[1],
    ]
    for backend in ("vectorbt_native", "nautilus"):
        raw_eod = recs[backend].equity.to_pandas().sort_values("timestamp_utc").groupby("session_date", sort=True)["equity"].last()
        assert raw_eod.tolist() == pytest.approx(expected_eod, rel=0.0, abs=1e-6)
    assert nau_bars.groupby("session_date", sort=True)["equity"].last().tolist() == pytest.approx(
        expected_eod, rel=0.0, abs=1e-6
    )


# ---------------------------------------------------------------------------
# (3.2d2): D3 / D4 / D11 / D12
# ---------------------------------------------------------------------------


def _session_bar_bounds(session_id: str, frequency: str) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    cal = s6._make_slot(load_market_db_profile_yaml("config/markets/cn_futures/database.yaml")).calendar
    sched = BarSchedule(
        cal, Frequency.parse(frequency), view="ETH", bucket_strategy=_bucket_strategy_for_freq(frequency)
    )
    frame = sched.for_session(session_id)
    return [
        (pd.Timestamp(s).tz_convert("UTC"), pd.Timestamp(e).tz_convert("UTC"))
        for s, e in zip(frame["start_utc"], frame["end_utc"])
    ]


def _extract_fills(rec: Any) -> list[tuple[pd.Timestamp, str, str, float, float]]:
    fdf = (
        rec.fills.to_pandas()
        .sort_values(["timestamp_utc", "instrument_id", "side"], kind="mergesort")
        .reset_index(drop=True)
    )
    return [
        (
            pd.Timestamp(r["timestamp_utc"]).tz_convert("UTC"),
            str(r["instrument_id"]),
            str(r["side"]).lower(),
            float(r["qty"]),
            float(r["price"]),
        )
        for r in fdf.to_dict(orient="records")
    ]


def _assert_nautilus_hand_ref(
    result: dict[str, Any],
    rec: Any,
    snap_manifest: Path,
    *,
    days: list[str],
    expected_fills: list[tuple[pd.Timestamp, str, str, float, float]],
    expected_eod_pos: dict[str, dict[str, float]],
    expected_eod_eq: list[float],
    expected_bar_eq: dict[pd.Timestamp, float],
    expected_rejected: list[tuple[int, str, str, float, float, str]] | None = None,
    initial_capital: float = PARITY_INITIAL_CAPITAL,
    fill_bar_map: dict[pd.Timestamp, pd.Timestamp] | None = None,
) -> pd.DataFrame:
    """Validate Nautilus fills, full rejected_orders, I6 conservation, EOD equity, and per-bar rebuilt equity."""
    got_fills = _extract_fills(rec)
    assert got_fills == expected_fills, f"D-ref fills mismatch: {got_fills} vs {expected_fills}"

    log_rej = _runner_log(result)["rejected_orders"]
    if expected_rejected is not None:
        assert len(log_rej) == len(expected_rejected), f"rejected_orders count mismatch: {log_rej} vs {expected_rejected}"
        for got, (exp_ts, exp_cid, exp_side, exp_open, exp_limit, exp_reason) in zip(log_rej, expected_rejected):
            assert int(got["timestamp_ns"]) == exp_ts, f"rejected_orders timestamp_ns mismatch: {got}"
            assert str(got["contract_id"]) == exp_cid, f"rejected_orders contract_id mismatch: {got}"
            assert str(got["side"]).upper() == exp_side, f"rejected_orders side mismatch: {got}"
            assert str(got["reason"]) == exp_reason, f"rejected_orders reason mismatch: {got}"
            got_open, got_limit = got.get("open_price"), got.get("limit_price")
            assert got_open is not None and math.isclose(float(got_open), exp_open, rel_tol=0.0, abs_tol=1e-9), (
                f"rejected_orders open_price mismatch: {got} vs {exp_open}"
            )
            assert got_limit is not None and math.isclose(float(got_limit), exp_limit, rel_tol=0.0, abs_tol=1e-9), (
                f"rejected_orders limit_price mismatch: {got} vs {exp_limit}"
            )
    else:
        assert log_rej == [], f"Unexpected rejected_orders: {log_rej}"

    eod_eq = (
        rec.equity.to_pandas()
        .sort_values("timestamp_utc", kind="mergesort")
        .groupby("session_date", sort=True)["equity"]
        .last()
    )
    assert eod_eq.index.tolist() == days
    assert eod_eq.tolist() == pytest.approx(expected_eod_eq, rel=PARITY_EQUITY_REL_TOL, abs=1e-6)

    # Check I6 session conservation directly from fills -> daily_positions.
    fills_by_sess: dict[str, dict[str, float]] = {}
    bar_ts_to_sess: dict[pd.Timestamp, str] = {}
    snap_bars = _load_snapshot_bars(snap_manifest)
    if "session_id" in snap_bars.columns:
        for row in snap_bars.to_dict(orient="records"):
            bar_ts_to_sess[pd.Timestamp(row["timestamp_utc"]).tz_convert("UTC")] = str(row["session_id"])
    eq_df = rec.equity.to_pandas().sort_values("timestamp_utc", kind="mergesort")
    sess_ends = [
        (pd.Timestamp(r["timestamp_utc"]).tz_convert("UTC"), str(r["session_date"]))
        for r in eq_df.groupby("session_date", sort=True, as_index=False)["timestamp_utc"].max().to_dict(orient="records")
    ]
    for ts_f, cid, side, qty, _ in got_fills:
        sess = bar_ts_to_sess.get(ts_f)
        if sess is None:
            sess = next(s for end_t, s in sess_ends if ts_f <= end_t)
        signed = qty if side == "buy" else -qty
        fills_by_sess.setdefault(sess, {})[cid] = fills_by_sess.get(sess, {}).get(cid, 0.0) + signed

    pos_by_sess: dict[str, dict[str, float]] = {}
    for r in rec.daily_positions.to_pandas().to_dict(orient="records"):
        if abs(float(r["qty"])) > _PARITY_QTY_EPS:
            pos_by_sess.setdefault(str(r["session_date"]), {})[str(r["instrument_id"])] = float(r["qty"])
    running: dict[str, float] = {}
    for d in days:
        for cid, delta in fills_by_sess.get(d, {}).items():
            new_q = running.get(cid, 0.0) + delta
            if abs(new_q) <= _PARITY_QTY_EPS:
                running.pop(cid, None)
            else:
                running[cid] = new_q
        assert running == expected_eod_pos[d], f"I6 fills conservation on {d}: {running} vs {expected_eod_pos[d]}"
        assert pos_by_sess.get(d, {}) == expected_eod_pos[d], (
            f"I6 daily_positions on {d}: {pos_by_sess.get(d, {})} vs {expected_eod_pos[d]}"
        )

    nau_bars = _rebuild_nautilus_bars(
        _artifact_path(result, "execution_record"),
        snap_manifest,
        initial_capital=initial_capital,
        fill_bar_map=fill_bar_map,
    )
    _assert_position_identity(
        nau_bars,
        rec.fills.to_pandas(),
        daily_positions_df=rec.daily_positions.to_pandas(),
        fill_bar_map=fill_bar_map,
    )
    got_bar_eq = {
        pd.Timestamp(r["timestamp_utc"]).tz_convert("UTC"): float(r["equity"])
        for r in nau_bars.to_dict(orient="records")
    }
    assert set(got_bar_eq) == set(expected_bar_eq), (
        f"per-bar equity keys mismatch: {sorted(got_bar_eq)} vs {sorted(expected_bar_eq)}"
    )
    for bar_ts, exp_val in expected_bar_eq.items():
        got_val = got_bar_eq[bar_ts]
        rel = abs(got_val - exp_val) / max(abs(got_val), abs(exp_val), 1.0)
        assert rel <= PARITY_EQUITY_REL_TOL or abs(got_val - exp_val) <= 1e-6, (
            f"per-bar equity mismatch at {bar_ts}: got={got_val} vs expected={exp_val} (rel={rel})"
        )
    return nau_bars


def _freq_bar_eq(days: list[str], frequency: str, day_eqs: list[float]) -> dict[pd.Timestamp, float]:
    out: dict[pd.Timestamp, float] = {}
    for d, eq in zip(days, day_eqs):
        starts = _session_bar_starts(d, frequency)
        out[starts[0]] = eq
        if frequency != "1d" and starts[-1] != starts[0]:
            out[starts[-1]] = eq
    return out


@pytest.mark.slow
@pytest.mark.parametrize("frequency", ["1h", "1d"])
def test_d3_roll_missing_old_open_last_close_ref(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], frequency: str
) -> None:
    """D3 (I3): omitted old leg missing day-2 open bar closes at prior close under Nautilus.

    Harness vectorbt_native rejects/holds concrete-contract missing bars instead of entering
    simulator.py's continuous roll_close_fallback_policy path (backtest.py:456-585), so D3
    asserts Nautilus via Harness against hand-computed reference values (same pattern as D9/D10).
    """
    days = ["2026-01-05", "2026-01-06"]
    b0 = _session_bar_bounds(days[0], frequency)
    b1 = _session_bar_bounds(days[1], frequency)
    t0, t1 = b0[0][0], b1[0][0]
    bars = [
        *_freq_session_bars("RB2605.SHFE", days[0], frequency, 4000.0, 4040.0),
        *_freq_session_bars("RB2610.SHFE", days[0], frequency, 4050.0, 4050.0),
        *_freq_session_bars("RB2610.SHFE", days[1], frequency, 4050.0, 4100.0),
    ]
    if frequency != "1d":
        # Day 2 keeps only a later close bar for RB2605.SHFE (missing open bar at t1).
        bars.append(_bar("RB2605.SHFE", b1[-1][0], 4080.0, 4080.0))
    sigs = [
        {"timestamp_utc": t0, "session_id": days[0], "instrument_id": "RB2605.SHFE", "target_weight": 0.40},
        {"timestamp_utc": t1, "session_id": days[1], "instrument_id": "RB2610.SHFE", "target_weight": 0.40},
    ]
    results, recs, snap_manifest = _run_dual_backend_case(
        tmp_path, monkeypatch, capsys, frequency, bars, sigs,
        initial_prev_close={"RB2605.SHFE": 4000.0, "RB2610.SHFE": 4050.0},
        roll_close_fallback_policy="last_close",
        backends=("nautilus",),
    )
    # Day 0: buy floor(400_000 / 40_000) = 10 @ 4000; close 4040 -> eq 1_004_000.
    # Day 1: close 10 RB2605 @ last_close 4040 (not 4000 or 4080); buy floor(0.4*1_004_000 / 40_500) = 9 @ 4050;
    #        close 4100 -> unrealized +4_500 -> eq 1_008_500.
    _assert_nautilus_hand_ref(
        results["nautilus"], recs["nautilus"], snap_manifest,
        days=days,
        expected_fills=[
            (t0, "RB2605.SHFE", "buy", 10.0, 4000.0),
            (t1, "RB2605.SHFE", "sell", 10.0, 4040.0),
            (t1, "RB2610.SHFE", "buy", 9.0, 4050.0),
        ],
        expected_eod_pos={days[0]: {"RB2605.SHFE": 10.0}, days[1]: {"RB2610.SHFE": 9.0}},
        expected_eod_eq=[1_004_000.0, 1_008_500.0],
        expected_bar_eq=_freq_bar_eq(days, frequency, [1_004_000.0, 1_008_500.0]),
    )


@pytest.mark.slow
@pytest.mark.parametrize("subcase", ["new_limit_up", "old_limit_down"])
@pytest.mark.parametrize("frequency", ["1h", "1d"])
def test_d4_roll_limit_deferred_ref(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], frequency: str, subcase: str
) -> None:
    """D4 (I3/I6): roll-day price limit defers new leg (new_limit_up) or holds old leg (old_limit_down).

    vectorbt_native has no price-limit rejection (slots/futures/slot.py:659, row 13), so D4
    validates Nautilus via Harness against hand-computed reference values.
    """
    days = ["2026-01-05", "2026-01-06", "2026-01-07"]
    ts = [_session_bar_starts(d, frequency)[0] for d in days]
    if subcase == "new_limit_up":
        # Day 1: RB2605 tradable (4000), RB2610 locked limit-up at 4200 (4000 * 1.05).
        # Both Nautilus runner.py and simulator.py close RB2605 (flat on Day 1) and buy RB2610 on Day 2.
        d1_old, d1_new, d2_old, d2_new = (4000.0, 4000.0), (4200.0, 4200.0), (4000.0, 4000.0), (4200.0, 4250.0)
        expected_fills = [
            (ts[0], "RB2605.SHFE", "buy", 10.0, 4000.0),
            (ts[1], "RB2605.SHFE", "sell", 10.0, 4000.0),
            (ts[2], "RB2610.SHFE", "buy", 9.0, 4200.0),
        ]
        expected_pos = {days[0]: {"RB2605.SHFE": 10.0}, days[1]: {}, days[2]: {"RB2610.SHFE": 9.0}}
        expected_eq = [1_000_000.0, 1_000_000.0, 1_004_500.0]
        expected_rej = [(int(ts[1].value), "RB2610.SHFE", "BUY", 4200.0, 4200.0, "price_limit")]
    else:
        # Day 1: RB2605 locked limit-down at 3800 (4000 * 0.95), RB2610 tradable (4000).
        # Blocked old leg blocks same-root replacement so position stays {RB2605: 10} unchanged until Day 2.
        d1_old, d1_new, d2_old, d2_new = (3800.0, 3800.0), (4000.0, 4000.0), (3850.0, 3850.0), (4000.0, 4050.0)
        expected_fills = [
            (ts[0], "RB2605.SHFE", "buy", 10.0, 4000.0),
            (ts[2], "RB2605.SHFE", "sell", 10.0, 3850.0),
            (ts[2], "RB2610.SHFE", "buy", 9.0, 4000.0),
        ]
        expected_pos = {days[0]: {"RB2605.SHFE": 10.0}, days[1]: {"RB2605.SHFE": 10.0}, days[2]: {"RB2610.SHFE": 9.0}}
        expected_eq = [1_000_000.0, 980_000.0, 989_500.0]
        expected_rej = [(int(ts[1].value), "RB2605.SHFE", "SELL", 3800.0, 3800.0, "price_limit")]

    bars = [
        *_freq_session_bars("RB2605.SHFE", days[0], frequency, 4000.0, 4000.0),
        *_freq_session_bars("RB2610.SHFE", days[0], frequency, 4000.0, 4000.0),
        *_freq_session_bars("RB2605.SHFE", days[1], frequency, *d1_old),
        *_freq_session_bars("RB2610.SHFE", days[1], frequency, *d1_new),
        *_freq_session_bars("RB2605.SHFE", days[2], frequency, *d2_old),
        *_freq_session_bars("RB2610.SHFE", days[2], frequency, *d2_new),
    ]
    sigs = [
        {"timestamp_utc": ts[0], "session_id": days[0], "instrument_id": "RB2605.SHFE", "target_weight": 0.40},
        {"timestamp_utc": ts[0], "session_id": days[0], "instrument_id": "RB2610.SHFE", "target_weight": 0.0},
        {"timestamp_utc": ts[1], "session_id": days[1], "instrument_id": "RB2605.SHFE", "target_weight": 0.0},
        {"timestamp_utc": ts[1], "session_id": days[1], "instrument_id": "RB2610.SHFE", "target_weight": 0.40},
        {"timestamp_utc": ts[2], "session_id": days[2], "instrument_id": "RB2605.SHFE", "target_weight": 0.0},
        {"timestamp_utc": ts[2], "session_id": days[2], "instrument_id": "RB2610.SHFE", "target_weight": 0.40},
    ]
    results, recs, snap_manifest = _run_dual_backend_case(
        tmp_path, monkeypatch, capsys, frequency, bars, sigs,
        initial_prev_close={"RB2605.SHFE": 4000.0, "RB2610.SHFE": 4000.0},
        limit_pct=0.05,
        backends=("nautilus",),
    )
    _assert_nautilus_hand_ref(
        results["nautilus"], recs["nautilus"], snap_manifest,
        days=days, expected_fills=expected_fills, expected_eod_pos=expected_pos,
        expected_eod_eq=expected_eq, expected_bar_eq=_freq_bar_eq(days, frequency, expected_eq),
        expected_rejected=expected_rej,
    )


@pytest.mark.slow
@pytest.mark.parametrize("frequency", ["1h", "1d"])
def test_d11_insufficient_margin_clip_bar_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], frequency: str
) -> None:
    """D11 (I6): insufficient_margin_policy='clip' with slippage and lot_size=3 matches bar-by-bar."""
    days, ts, bars, sigs = _d5_to_d8_bars_and_sigs(
        frequency, day_ocs=[(3400.0, 3420.0), (3420.0, 3420.0)], weights=[1.5, 0.0]
    )
    results, recs, snap_manifest = _run_dual_backend_case(
        tmp_path, monkeypatch, capsys, frequency, bars, sigs,
        initial_prev_close={"RB2605.SHFE": 3400.0},
        target_weight_basis="margin",
        margin_rate=0.1,
        insufficient_margin_policy="clip",
        slippage_rate=0.001,
        lot_size=3,
        weight_tolerance=100.0,
    )
    assert _runner_log(results["nautilus"])["rejected_orders"] == []
    nau_bars = _assert_dual_backend_parity_with_paths(
        results, recs, snap_manifest, frequency, check_commission=True, slippage_rate=0.001
    )
    # Requested floor(1.5*1_000_000/0.1/34_000 / 3)*3 = 441 lots -> req margin 1_499_400 + slip 14_994.
    # scale = 1_000_000 / 1_514_394 -> floor(441 * scale / 3) * 3 = 291 lots (margin 989_400, slip 9_894).
    want_vbt = [(ts[0], "RB2605.SHFE", "buy", 291.0, 3400.0), (ts[1], "RB2605.SHFE", "sell", 291.0, 3420.0)]
    want_nau = [
        (ts[0], "RB2605.SHFE", "buy", 291.0, 3400.0 * 1.001),
        (ts[1], "RB2605.SHFE", "sell", 291.0, 3420.0 * 0.999),
    ]
    assert _extract_fills(recs["vectorbt_native"]) == want_vbt
    assert _extract_fills(recs["nautilus"]) == want_nau
    expected_eod = [
        1_000_000.0 + 291.0 * 20.0 * RB_MULTIPLIER - 291.0 * 3400.0 * RB_MULTIPLIER * 0.001,
        1_000_000.0 + 291.0 * 20.0 * RB_MULTIPLIER - 291.0 * (3400.0 + 3420.0) * RB_MULTIPLIER * 0.001,
    ]
    assert nau_bars.groupby("session_date", sort=True)["equity"].last().tolist() == pytest.approx(
        expected_eod, rel=0.0, abs=1e-6
    )
    # Gate1-R1 B6 (F2/I5): real margin clip triggers quality gate failure.
    cfg = tmp_path / "nautilus_cfg.json"
    payload = json.loads(cfg.read_text(encoding="utf-8"))
    payload["backtest"]["gate"] = {"max_abs_weight_deviation": 0.01}
    cfg.write_text(json.dumps(payload), encoding="utf-8")
    rc, res = s8._run_cli(["backtest", "--backend", "nautilus", "--bundle", str(tmp_path / "pack"),
                           "--config", str(cfg), "--output-root", str(tmp_path / "out"),
                           "--run-id", "d11_clip_gate"], capsys)
    expected_dev = 1.5 - 989_400.0 / (1_000_000.0 - 9_894.0)
    assert rc == 4 and res["metrics"]["gate"]["passed"] is False
    assert res["metrics"]["gate"]["checks"][0]["actual"] == pytest.approx(expected_dev)


@pytest.mark.slow
@pytest.mark.parametrize("subcase", ["immediate_liquidate", "deferred_limit_down"])
@pytest.mark.parametrize("frequency", ["1h", "1d"])
def test_d12_liquidation_and_deferred_limit_down_ref(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], frequency: str, subcase: str
) -> None:
    """D12 (I6): maintenance margin liquidation and limit-down deferral match hand-computed references.

    vectorbt_native rejects maintenance_margin_rate with liquidation_policy='liquidate' (backtest.py:869-875),
    so D12 validates Nautilus via Harness against hand-computed values.
    """
    if subcase == "immediate_liquidate":
        days = ["2026-01-05"]
        b0 = _session_bar_bounds(days[0], frequency)
        t0, t0_end = b0[0][0], b0[0][1]
        bars = [("RB2605.SHFE", t0, frequency, 100.0, 100.0, 96.0, 96.0, 500.0)]
        if frequency != "1d":
            bars.append(("RB2605.SHFE", b0[1][0], frequency, 97.0, 97.0, 97.0, 97.0, 500.0))
        sigs = [{"timestamp_utc": t0, "session_id": days[0], "instrument_id": "RB2605.SHFE", "target_weight": 0.9}]
        # 100k cap, 900 lots @ 100 -> close 96 -> eq 64_000 < maint_req (900*96*10*0.08 = 69_120) -> liquidate @ 96.
        results, recs, snap_manifest = _run_dual_backend_case(
            tmp_path, monkeypatch, capsys, frequency, bars, sigs,
            initial_capital=100_000.0,
            initial_prev_close={"RB2605.SHFE": 100.0},
            target_weight_basis="margin",
            margin_rate=0.1,
            maintenance_margin_rate=0.08,
            liquidation_policy="liquidate",
            limit_pct=0.10,
            weight_tolerance=0.01,
            gate={"max_abs_weight_deviation": 0.01},
            backends=("nautilus",),
        )
        assert results["nautilus"]["metrics"]["gate"]["passed"] is True
        expected_bar_eq = {t0: 64_000.0}
        if frequency != "1d":
            expected_bar_eq[b0[1][0]] = 64_000.0
        _assert_nautilus_hand_ref(
            results["nautilus"], recs["nautilus"], snap_manifest,
            days=days,
            expected_fills=[(t0, "RB2605.SHFE", "buy", 900.0, 100.0), (t0_end, "RB2605.SHFE", "sell", 900.0, 96.0)],
            expected_eod_pos={days[0]: {}},
            expected_eod_eq=[64_000.0],
            expected_bar_eq=expected_bar_eq,
            initial_capital=100_000.0,
            fill_bar_map={t0_end: t0},
        )
        return

    days = ["2026-01-05", "2026-01-06", "2026-01-07"]
    b0 = _session_bar_bounds(days[0], frequency)
    b1 = _session_bar_bounds(days[1], frequency)
    ts = [b0[0][0], b1[0][0], _session_bar_starts(days[2], frequency)[0]]
    # 100k cap, Day 0: prev_close=100, lower=95 -> open 100 (900 lots), close 95 limit-down (eq 55k < 68.4k, deferred).
    # Day 1: prev_close=95, lower=91 -> open/close 91 limit-down (stays 900, retry rejected).
    # Day 2: prev_close=91, lower=87 -> open 90 tradable -> deferred liquidation executes @ 90 (eq 10k).
    bars = [
        *_freq_session_bars("RB2605.SHFE", days[0], frequency, 100.0, 95.0),
        *_freq_session_bars("RB2605.SHFE", days[1], frequency, 91.0, 91.0),
        *_freq_session_bars("RB2605.SHFE", days[2], frequency, 90.0, 92.0),
    ]
    sigs = [{"timestamp_utc": ts[0], "session_id": days[0], "instrument_id": "RB2605.SHFE", "target_weight": 0.9}]
    results, recs, snap_manifest = _run_dual_backend_case(
        tmp_path, monkeypatch, capsys, frequency, bars, sigs,
        initial_capital=100_000.0,
        initial_prev_close={"RB2605.SHFE": 100.0},
        target_weight_basis="margin",
        margin_rate=0.1,
        maintenance_margin_rate=0.08,
        liquidation_policy="liquidate",
        limit_pct=0.05,
        weight_tolerance=100.0,
        backends=("nautilus",),
        start_date=days[0],
        end_date=days[-1],
    )
    if frequency == "1d":
        expected_rej = [
            (int(b0[0][1].value), "RB2605.SHFE", "SELL", 95.0, 95.0, "price_limit"),
            (int(b1[0][0].value), "RB2605.SHFE", "SELL", 91.0, 91.0, "price_limit"),
        ]
    else:
        expected_rej = [
            (int(b0[0][1].value), "RB2605.SHFE", "SELL", 95.0, 95.0, "price_limit"),
            (int(b0[-1][0].value), "RB2605.SHFE", "SELL", 95.0, 95.0, "price_limit"),
            (int(b1[0][0].value), "RB2605.SHFE", "SELL", 91.0, 91.0, "price_limit"),
            (int(b1[-1][0].value), "RB2605.SHFE", "SELL", 91.0, 91.0, "price_limit"),
        ]
    _assert_nautilus_hand_ref(
        results["nautilus"], recs["nautilus"], snap_manifest,
        days=days,
        expected_fills=[(ts[0], "RB2605.SHFE", "buy", 900.0, 100.0), (ts[2], "RB2605.SHFE", "sell", 900.0, 90.0)],
        expected_eod_pos={days[0]: {"RB2605.SHFE": 900.0}, days[1]: {"RB2605.SHFE": 900.0}, days[2]: {}},
        expected_eod_eq=[55_000.0, 19_000.0, 10_000.0],
        expected_bar_eq=_freq_bar_eq(days, frequency, [55_000.0, 19_000.0, 10_000.0]),
        expected_rejected=expected_rej,
        initial_capital=100_000.0,
    )


@pytest.mark.slow
def test_d3_rejects_intraday_equity_drift(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    rebuild = _rebuild_nautilus_bars

    def drift(*args: Any, **kwargs: Any) -> pd.DataFrame:
        bars = rebuild(*args, **kwargs).copy()
        first, second = bars.index[:2]
        bars.loc[first, "equity"] += 500.0
        bars.loc[first, "pnl"] += 500.0
        bars.loc[second, "pnl"] -= 500.0
        return bars

    monkeypatch.setitem(globals(), "_rebuild_nautilus_bars", drift)
    with pytest.raises(AssertionError, match="per-bar equity"):
        test_d3_roll_missing_old_open_last_close_ref(tmp_path, monkeypatch, capsys, "1h")


@pytest.mark.slow
@pytest.mark.parametrize("frequency, expected", [("1d", [{}]), ("1h", [{}, {}])])
def test_d12_rebuilds_fill_on_closing_bar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
    frequency: str, expected: list[dict[str, float]],
) -> None:
    rebuild = _rebuild_nautilus_bars
    observed: list[list[dict[str, float]]] = []

    def capture(*args: Any, **kwargs: Any) -> pd.DataFrame:
        bars = rebuild(*args, **kwargs)
        observed.append(bars["positions"].tolist())
        return bars

    monkeypatch.setitem(globals(), "_rebuild_nautilus_bars", capture)
    test_d12_liquidation_and_deferred_limit_down_ref(
        tmp_path, monkeypatch, capsys, frequency, "immediate_liquidate"
    )
    assert observed == [expected]


@pytest.mark.slow
def test_d4_rejects_missing_limit_price(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    runner_log = _runner_log

    def missing_limit(result: dict[str, Any]) -> dict[str, Any]:
        log = runner_log(result)
        order, = log["rejected_orders"]
        assert order["open_price"] == order["limit_price"] == 4200.0
        return {**log, "rejected_orders": [{**order, "limit_price": None}]}

    monkeypatch.setitem(globals(), "_runner_log", missing_limit)
    with pytest.raises(AssertionError, match="limit_price"):
        test_d4_roll_limit_deferred_ref(tmp_path, monkeypatch, capsys, "1h", "new_limit_up")


@pytest.mark.slow
def test_explicit_roll_uses_rules_product_root(tmp_path, monkeypatch, capsys):
    """Gate1-R2 B3 (CB-4/I3/I6): explicit two-leg roll uses rules product_root."""
    old, new, d0, d1 = "RB2605.SHFE", "AL2610.SHFE", "2026-01-05", "2026-01-06"
    t0, t1 = (_session_bar_starts(d, "1d")[0] for d in (d0, d1))
    write_rules = _write_custom_rb_rules

    def with_override(path, **kwargs):
        path = write_rules(path, **kwargs)
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["contracts"][new] = {"product_root": "RB"}
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path

    monkeypatch.setitem(globals(), "_write_custom_rb_rules", with_override)
    bars = [*_freq_session_bars(old, d0, "1d", 4000., 4040.), *_freq_session_bars(new, d1, "1d", 4050., 4100.)]
    sigs = [dict(timestamp_utc=t, session_id=d, instrument_id=c, target_weight=w)
            for t, d, c, w in [(t0, d0, old, .4), (t1, d1, old, 0.), (t1, d1, new, .4)]]
    _, records, _ = _run_dual_backend_case(
        tmp_path, monkeypatch, capsys, "1d", bars, sigs, backends=("nautilus",),
        initial_prev_close={old: 4000., new: 4050.}, roll_close_fallback_policy="last_close")
    old_sells = [r for r in records["nautilus"].fills.to_pylist() if r["instrument_id"] == old and r["side"] == "SELL"]
    assert [(r["qty"], r["price"]) for r in old_sells] == [(10., 4040.)]


@pytest.mark.slow
def test_i5_uses_staged_rules(tmp_path, monkeypatch, capsys):
    from tools.agent_harness.handlers import _backtest_executors as bt_exec
    cid, day = "RB2605.SHFE", "2026-01-05"
    start = _session_bar_starts(day, "1d")[0]
    pack, cfg, out, rules, _ = s8._build_nautilus_1h_cli_case(
        tmp_path, monkeypatch, [(cid, start, "1d", 3400., 3400., 3400., 3400., 500.)],
        [dict(timestamp_utc=start, session_id=day, instrument_id=cid, target_weight=.10)],
        frequency="1d", initial_prev_close={cid: 3400.}, initial_capital=1e6, fee_open=0.)
    payload = json.loads(cfg.read_text())
    payload["backtest"].update(futures_execution={"target_weight_basis": "margin"},
                               gate={"max_abs_weight_deviation": .01})
    cfg.write_text(json.dumps(payload))
    launch = bt_exec.launch_backend
    def update_source_after_launch(*args, **kwargs):
        result = launch(*args, **kwargs)
        source = json.loads(rules.read_text())
        source["products"]["RB"]["margin_rate"] = .2
        rules.write_text(json.dumps(source))
        return result

    monkeypatch.setattr(bt_exec, "launch_backend", update_source_after_launch)
    rc, res = s8._run_real_nautilus_cli(pack, cfg, out, capsys)
    assert (rc, res["metrics"]["gate"]["passed"]) == (0, True)
    assert res["metrics"]["reconciliation"]["max_abs_deviation"] == pytest.approx(.0014)


def test_i5_tampered_staged_rules_fails_closed(tmp_path, monkeypatch, capsys):
    """A2 (I5): tampered staged source_rules.json fails closed instead of falling back."""
    from tools.agent_harness.handlers import _backtest_executors as bt_exec, backtest as bt
    from tools.backtest_backends.env import EnvCheckResult
    from tools.backtest_backends.launcher import LaunchResult
    from utils.contracts.execution_record import BackendId

    cid, day = "RB2605.SHFE", "2026-01-05"
    start = _session_bar_starts(day, "1d")[0]
    pack, cfg, out, rules, _ = s8._build_nautilus_1h_cli_case(
        tmp_path, monkeypatch, [(cid, start, "1d", 3400., 3400., 3400., 3400., 500.)],
        [dict(timestamp_utc=start, session_id=day, instrument_id=cid, target_weight=.10)],
        frequency="1d", initial_prev_close={cid: 3400.}, initial_capital=1e6, fee_open=0.)
    payload = json.loads(cfg.read_text())
    payload["backtest"].update(futures_execution={"target_weight_basis": "margin"},
                               gate={"max_abs_weight_deviation": .01})
    cfg.write_text(json.dumps(payload))

    def fake_check_env(_adapter, *, env_root=None):
        return EnvCheckResult(
            status="ok", backend_id=BackendId.NAUTILUS, env_dir=tmp_path / "env",
            lockfile_sha256="a" * 64, recorded_sha256="a" * 64,
        )

    def fake_launch(_adapter, *, execution_dir, bundle_hash, snapshot_manifest_sha256, run_spec, inputs, **_kw):
        rec_dir = execution_dir / "execution_record"
        write_execution_record(
            rec_dir,
            fills=pa.Table.from_pylist([], schema=TABLE_SCHEMAS["fills"]),
            daily_positions=pa.Table.from_pylist([], schema=TABLE_SCHEMAS["daily_positions"]),
            equity=pa.Table.from_pylist([{"timestamp_utc": start, "session_date": day, "equity": 1e6, "pnl": 0.0}], schema=TABLE_SCHEMAS["equity"]),
            costs=pa.Table.from_pylist([{"session_date": day, "commission": 0.0, "slippage": 0.0, "other": 0.0}], schema=TABLE_SCHEMAS["costs"]),
            bundle_hash=bundle_hash, signal_file_sha256="0" * 64,
            snapshot_manifest_sha256=snapshot_manifest_sha256,
            backend_id=BackendId.NAUTILUS, backend_version="1.0", backend_config_sha256="0" * 64,
        )
        rules_dir = execution_dir / "job" / "rules"
        rules_dir.mkdir(parents=True, exist_ok=True)
        tampered = json.loads(rules.read_text())
        tampered["products"]["RB"]["margin_rate"] = 0.2
        (rules_dir / "source_rules.json").write_text(json.dumps(tampered), encoding="utf-8")
        return LaunchResult(
            ok=True, backend_id=BackendId.NAUTILUS, exit_code=0, run_key="k" * 64, reused=False,
            record_dir=rec_dir,
        )

    monkeypatch.setattr(bt, "check_env", fake_check_env)
    monkeypatch.setattr(bt_exec, "launch_backend", fake_launch)
    rc, res = s8._run_real_nautilus_cli(pack, cfg, out, capsys)
    assert rc != 0
    assert res["ok"] is False
    assert res["summary"]["reason"] == "backend_failed"
    assert "sha256 mismatch" in res["error"]["message"]
