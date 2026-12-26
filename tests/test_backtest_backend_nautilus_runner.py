"""Spec-First tests for isolated Nautilus Trader subprocess runner (S9b)."""

from __future__ import annotations

import ast
import dataclasses
import json
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

import duckdb
import pandas as pd
import pytest

from factor_synthesis.strategy_bundle import load_strategy_bundle, write_strategy_bundle
from slots.cn_futures import build_cn_futures_slot
from targets.signal_export import SignalExportTarget
from tests import test_backtest_backend_nautilus_adapter as s9a
from tests import test_backtest_backend_snapshot as s6
from tools.backtest_backends.env import check_env
from tools.backtest_backends.importer import ImportVerificationOptions, load_contract_specs
from tools.backtest_backends.launcher import (
    EXIT_CONFIG_ERROR,
    EXIT_RUNTIME_ERROR,
    FailureReason,
    LaunchResult,
    launch_backend,
)
from tools.backtest_backends.nautilus.adapter import NautilusBackendAdapter
from tools.backtest_backends.snapshot import export_backtest_snapshot
from utils.bars.catalog import CatalogEntry, register_entry
from utils.contracts.execution_record import read_execution_record
from utils.market_db import init_market_db, load_market_db_profile_yaml

_RUNNER_PATH = Path(__file__).resolve().parents[1] / "tools" / "backtest_backends" / "nautilus" / "runner.py"
_FORBIDDEN_TOKENS = ("ParquetDataCatalog", "duckdb", "requests", "urllib", "httpx", "aiohttp", "socket", "ftplib")
_ALLOWED_ROOTS = set(sys.stdlib_module_names) | {"nautilus_trader", "pyarrow"}


def _bar(ts: pd.Timestamp, cid: str = "RB2605.SHFE", o: float = 100.0, c: float = 100.0) -> tuple[Any, ...]:
    return (cid, ts, "1h", o, max(o, c), min(o, c), c, 200.0)


def _sig(
    ts: pd.Timestamp, tw: float, cid: str = "RB2605.SHFE", sess: str = "2026-01-05", **extra: Any
) -> dict[str, Any]:
    return {"timestamp_utc": ts, "session_id": sess, "instrument_id": cid, "target_weight": tw, **extra}


def _write_bundle_variant(src_dir: Path, dst_dir: Path, **changes: Any) -> Any:
    original = load_strategy_bundle(src_dir)
    model_files = {a.path: src_dir / a.path for a in original.model_artifacts}
    for ref in (original.backtest_returns.path, original.backtest_nav.path, original.execution_result_ref):
        if ref:
            model_files[ref] = src_dir / ref
    bundle = dataclasses.replace(original, bundle_hash="", **changes)
    write_strategy_bundle(bundle, dst_dir, source_files=model_files)
    return bundle


@pytest.fixture(scope="module")
def _base(tmp_path_factory: pytest.TempPathFactory) -> tuple[Any, Any, Path]:
    root = tmp_path_factory.mktemp("nautilus_s9b")
    cn_prof = load_market_db_profile_yaml("config/markets/cn_futures/database.yaml")
    mp = pytest.MonkeyPatch()
    try:
        mp.setattr(s6, "_make_profile", lambda: cn_prof)
        _, _, stub_slot, profile, _, _ = s6._build_synthetic_fixture(root)
    finally:
        mp.undo()
    bundle_1h = root / "bundle_1h"
    _write_bundle_variant(root / "bundle", bundle_1h, frequency="1h")
    return profile, stub_slot, bundle_1h


def _seg_start(base: tuple[Any, Any, Path], session_id: str, seg_idx: int = 0) -> pd.Timestamp:
    return pd.Timestamp(base[1].calendar.session_on(session_id, "ETH").segments[seg_idx][0]).tz_convert("UTC")


def _run_case(
    tmp_path: Path,
    base: tuple[Any, Any, Path],
    bar_rows: list[tuple[Any, ...]],
    signal_rows: list[dict[str, Any]],
    *,
    start_date: str = "2026-01-05",
    end_date: str = "2026-01-05",
    fee_open: float = 3.0,
    missing_execution_bar_policy: str | None = None,
    roll_close_fallback_policy: str | None = None,
) -> tuple[LaunchResult, Path]:
    profile, stub_slot, bundle_1h = base
    tmp_path.mkdir(parents=True, exist_ok=True)
    db_path = tmp_path / "market.duckdb"
    init_market_db(db_path, profile)
    cids = sorted({str(r[0]) for r in bar_rows} | {str(r["instrument_id"]) for r in signal_rows})
    with duckdb.connect(str(db_path)) as conn:
        conn.execute(
            "CREATE TABLE market_bars (instrument_id VARCHAR, timestamp_utc TIMESTAMPTZ, frequency VARCHAR, "
            "open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, volume DOUBLE)"
        )
        conn.executemany("INSERT INTO market_bars VALUES (?, ?, ?, ?, ?, ?, ?, ?)", bar_rows)
        conn.execute(
            "CREATE TABLE instrument_metadata AS SELECT DISTINCT instrument_id, 'SHFE' AS exchange, "
            "'futures' AS asset_class, 'Asia/Shanghai' AS timezone, 'SHFE_RB' AS calendar_id, "
            "'SHFE_Day' AS rth_reference_calendar, 'RB' AS product_root, 10.0 AS point_value, "
            "CASE WHEN instrument_id = 'RB2605.SHFE' THEN '2026-05' ELSE '2026-10' END AS contract_expiry, "
            "contract_expiry AS contract_month, 'none' AS price_adjustment, NULL::VARCHAR AS custom_sessions "
            "FROM market_bars"
        )
        slot = build_cn_futures_slot(
            conn,
            product_root="RB",
            start=start_date,
            end=end_date,
            slot_id=stub_slot.slot_id,
            currency="CNY",
            view="ETH",
        )
        register_entry(conn, CatalogEntry("1h", "market_bars", calendar_hash=slot.calendar.calendar_hash))
        specs = load_contract_specs(cids, conn=conn, slot=slot)

    bundle_dir, pack_dir = tmp_path / "bundle", tmp_path / "signal_pack"
    _write_bundle_variant(bundle_1h, bundle_dir, calendar_hash=slot.calendar.calendar_hash)
    SignalExportTarget().export(
        bundle_dir, pack_dir, target_positions=pd.DataFrame(signal_rows), market_db=db_path, slot=slot
    )
    bindings = {"market_dbs": {profile.db_id: str(db_path)}}
    snap = export_backtest_snapshot(
        pack_dir,
        tmp_path / "snapshot",
        slot=slot,
        market_db=profile.db_id,
        data_bindings=bindings,
        start_date=start_date,
        end_date=end_date,
    )
    rules_path = tmp_path / "rb_rules.json"
    rules_sha = s9a._write_rules(rules_path, fee_open=fee_open)
    exec_dir = tmp_path / "exec"
    run_spec = {"initial_capital": 100_000.0, "rules_sha256": rules_sha, "initial_prev_close": {c: 100.0 for c in cids}}
    if missing_execution_bar_policy is not None:
        run_spec["missing_execution_bar_policy"] = missing_execution_bar_policy
    if roll_close_fallback_policy is not None:
        run_spec["roll_close_fallback_policy"] = roll_close_fallback_policy
    inputs = dict(
        signal_pack=pack_dir, snapshot_dir=snap.snapshot_dir, slot=slot, contract_specs=specs, rules_file=rules_path
    )
    kw = dict(
        execution_dir=exec_dir,
        bundle_hash=snap.manifest.pit_metadata["signal_bundle_hash"],
        snapshot_manifest_sha256=snap.manifest_sha256,
        run_spec=run_spec,
        inputs=inputs,
        timeout_sec=60.0,
    )
    res = launch_backend(NautilusBackendAdapter(), **kw)
    if res.failure_reason in (FailureReason.BACKEND_ENV_MISSING, FailureReason.BACKEND_ENV_MISMATCH):
        pytest.skip(f"Nautilus env unavailable ({res.failure_reason.value}): {res.error}; repair: {res.repair_command}")
    return res, exec_dir


def test_ce1_runner_import_isolation() -> None:
    """CE #1: runner.py imports only stdlib + nautilus_trader + pyarrow and forbids catalog/db/network tokens."""
    src = _RUNNER_PATH.read_text(encoding="utf-8")
    roots: set[str] = set()
    for node in ast.walk(ast.parse(src, filename=str(_RUNNER_PATH))):
        if isinstance(node, ast.Import):
            roots.update(a.name.split(".", 1)[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module.split(".", 1)[0])
    assert roots <= _ALLOWED_ROOTS, f"Disallowed imports: {sorted(roots - _ALLOWED_ROOTS)}"
    for token in _FORBIDDEN_TOKENS:
        assert token not in src, f"Forbidden token {token!r} found in runner.py"


def test_ce3_night_session_bar_alignment_i2(tmp_path: Path, _base: tuple[Any, Any, Path]) -> None:
    """CE #3 (I2): 1h ETH night+day bars on 2026-01-06 produce fills strictly on snapshot bar starts."""
    t_n, t_d = _seg_start(_base, "2026-01-06", 0), _seg_start(_base, "2026-01-06", 1)
    assert t_n.hour == 13  # 21:00 Asia/Shanghai night open
    bars = [_bar(t_n, o=100.0, c=101.0), _bar(t_d, o=101.0, c=102.0)]
    sigs = [_sig(t_n, 0.2, sess="2026-01-06"), _sig(t_d, 0.0, sess="2026-01-06")]
    res, _ = _run_case(tmp_path, _base, bars, sigs, start_date="2026-01-06", end_date="2026-01-06")
    assert res.ok, res.stderr
    fills = read_execution_record(res.record_dir).fills.to_pandas()
    assert len(fills) == 2 and set(pd.to_datetime(fills["timestamp_utc"], utc=True)) == {t_n, t_d}


def test_ce4_per_lot_fee_rule_translation(tmp_path: Path, _base: tuple[Any, Any, Path]) -> None:
    """CE #4: per_lot 3 CNY/lot opening 4 lots yields exact fee == 12.0."""
    t0 = _seg_start(_base, "2026-01-05", 0)
    res, _ = _run_case(tmp_path, _base, [_bar(t0)], [_sig(t0, 0.04)], fee_open=3.0)
    assert res.ok, res.stderr
    fills = read_execution_record(res.record_dir).fills.to_pandas()
    assert len(fills) == 1 and float(fills.loc[0, "qty"]) == 4.0 and float(fills.loc[0, "fee"]) == pytest.approx(12.0)


@pytest.mark.parametrize("close_px,vol", [(100.0, 200.0), (104.0, 200.0), (100.0, 1.0)])
def test_r3_open_price_causal_invariance_i1(
    tmp_path: Path, _base: tuple[Any, Any, Path], close_px: float, vol: float
) -> None:
    """R3 + #1 (I1/I2): 1 subprocess per case; close/volume perturbations keep prefix == [(t, 100.0, 40.0)]."""
    t0 = _seg_start(_base, "2026-01-05", 0)
    bar = (*_bar(t0, o=100.0, c=close_px)[:-1], vol)
    res, _ = _run_case(tmp_path, _base, [bar], [_sig(t0, 0.4)])
    assert res.ok, res.stderr
    fills = read_execution_record(res.record_dir).fills.to_pylist()
    prefix = [(f["timestamp_utc"], float(f["price"]), float(f["qty"])) for f in fills if f["timestamp_utc"] <= t0]
    assert prefix == [(t0, 100.0, 40.0)]


def test_r3b_misaligned_signal_timestamp_config_error(tmp_path: Path, _base: tuple[Any, Any, Path]) -> None:
    """R3b: signal at t + 30min exits with EXIT_CONFIG_ERROR and writes no execution_record."""
    t0 = _seg_start(_base, "2026-01-05", 0)
    res, exec_dir = _run_case(tmp_path, _base, [_bar(t0)], [_sig(t0 + pd.Timedelta(minutes=30), 0.4)])
    assert not res.ok and res.exit_code == EXIT_CONFIG_ERROR and res.record_dir is None
    assert not (exec_dir / "execution_record").exists()


def test_r5_empty_second_session_flat_equity_i6(tmp_path: Path, _base: tuple[Any, Any, Path]) -> None:
    """R5 (I2/I6): 2026-01-05..01-06 with bars only on S0 and flat position writes both sessions at 100000."""
    t0 = _seg_start(_base, "2026-01-05", 0)
    res, _ = _run_case(tmp_path, _base, [_bar(t0)], [_sig(t0, 0.0)], end_date="2026-01-06")
    assert res.ok, res.stderr
    rec = read_execution_record(res.record_dir)
    eq = rec.equity.to_pandas()
    assert len(rec.fills) == 0 and eq["session_date"].tolist() == ["2026-01-05", "2026-01-06"]
    assert eq["equity"].tolist() == [100_000.0, 100_000.0]


def test_r5b_missing_mark_on_held_position_runtime_error(tmp_path: Path, _base: tuple[Any, Any, Path]) -> None:
    """R5b (I6): opening 1 lot on S0 with no bars on S1 fails with EXIT_RUNTIME_ERROR and missing_mark."""
    t0 = _seg_start(_base, "2026-01-05", 0)
    res, _ = _run_case(tmp_path, _base, [_bar(t0)], [_sig(t0, 0.01)], end_date="2026-01-06")
    assert not res.ok and res.exit_code == EXIT_RUNTIME_ERROR and "missing_mark" in res.stderr


def test_ce5_prime_spread_two_legs_same_bar_start(tmp_path: Path, _base: tuple[Any, Any, Path]) -> None:
    """CE #5': spread group legs (+0.2 / -0.2) fill at the same bar start with exact side/leg_id/spread_group_id."""
    t0 = _seg_start(_base, "2026-01-05", 0)
    bars = [_bar(t0, "RB2605.SHFE"), _bar(t0, "RB2610.SHFE")]
    sigs = [
        _sig(t0, 0.2, "RB2605.SHFE", leg_id="near", spread_group_id="G1"),
        _sig(t0, -0.2, "RB2610.SHFE", leg_id="far", spread_group_id="G1"),
    ]
    res, exec_dir = _run_case(tmp_path, _base, bars, sigs)
    assert res.ok, res.stderr
    fills = read_execution_record(res.record_dir).fills.to_pandas()
    by_cid = {
        r["instrument_id"]: (
            r["side"],
            r["leg_id"],
            r["spread_group_id"],
            pd.Timestamp(r["timestamp_utc"]).tz_convert("UTC"),
        )
        for r in fills.to_dict("records")
    }
    assert by_cid == {"RB2605.SHFE": ("BUY", "near", "G1", t0), "RB2610.SHFE": ("SELL", "far", "G1", t0)}
    log = json.loads((exec_dir / "job" / "runner.log").read_text(encoding="utf-8"))
    assert log["spreads"]["G1"]["legs"] == [["RB2605.SHFE", 1], ["RB2610.SHFE", -1]]


@pytest.mark.parametrize("w_far", [0.2, 0.0], ids=["same_sign", "single_nonzero"])
def test_spread_invalid_leg_weights_config_error(tmp_path: Path, _base: tuple[Any, Any, Path], w_far: float) -> None:
    """spread group with same-sign or single non-zero leg exits with config error."""
    t0 = _seg_start(_base, "2026-01-05", 0)
    bars = [_bar(t0, "RB2605.SHFE"), _bar(t0, "RB2610.SHFE")]
    sigs = [
        _sig(t0, 0.2, "RB2605.SHFE", leg_id="near", spread_group_id="G1"),
        _sig(t0, w_far, "RB2610.SHFE", leg_id="far", spread_group_id="G1"),
    ]
    res, _ = _run_case(tmp_path, _base, bars, sigs)
    assert not res.ok and res.exit_code == EXIT_CONFIG_ERROR


@pytest.mark.parametrize("weights,ok", [((1e-12, -0.2), True), ((0.2, -0.2, 0.2), False)])
def test_nautilus_exact_spread_legs(tmp_path: Path, _base: tuple[Any, Any, Path], weights: tuple[float, ...], ok: bool) -> None:
    """require exact 2 legs and treat any non-zero weight (e.g. 1e-12) as signed leg."""
    t0 = _seg_start(_base, "2026-01-05")
    cids = ("RB2605.SHFE", "RB2610.SHFE", "RB2612.SHFE")[: len(weights)]
    sigs = [
        _sig(t0, w, cid, leg_id=f"leg{i}", spread_group_id="G1")
        for i, (cid, w) in enumerate(zip(cids, weights))
    ]
    res, exec_dir = _run_case(tmp_path, _base, [_bar(t0, cid) for cid in cids], sigs)
    assert res.ok is ok, res.stderr
    if not ok:
        assert res.exit_code == EXIT_CONFIG_ERROR and "G1" in res.stderr
    else:
        log = json.loads((exec_dir / "job" / "runner.log").read_text(encoding="utf-8"))
        assert dict(log["spreads"]["G1"]["legs"]) == {cids[0]: 1, cids[1]: -1}


def test_other_contract_open_uses_already_closed_bar(tmp_path: Path, _base: tuple[Any, Any, Path]) -> None:
    """Blocker #3 (I1/I2): sparse bars use segment-anchored bar end, so B at t1 sees A's closed bar at t0."""
    day, a, b = "2026-01-05", "RB2605.SHFE", "RB2610.SHFE"
    t0, t1, t2 = (_seg_start(_base, day, i) for i in range(3))
    res, _ = _run_case(
        tmp_path, _base, [_bar(t0, a, c=104.0), _bar(t1, b), _bar(t2, a)], [_sig(t0, 0.4, a), _sig(t1, 1.0, b)],
        roll_close_fallback_policy="last_close",
    )
    assert res.ok, res.stderr
    (fill,) = [f for f in read_execution_record(res.record_dir).fills.to_pylist() if f["instrument_id"] == b]
    assert (fill["timestamp_utc"], fill["price"], fill["qty"]) == (t1, 100.0, 101.0)


def test_submicrosecond_signal_does_not_round_to_bar_start(tmp_path: Path, _base: tuple[Any, Any, Path]) -> None:
    """Blocker #4 (I2): +1ns signal offset is preserved and rejected as config error."""
    t = _seg_start(_base, "2026-01-05")
    res, out = _run_case(tmp_path, _base, [_bar(t)], [_sig(t + pd.Timedelta(1, "ns"), 0.04)])
    assert not res.ok and res.exit_code == EXIT_CONFIG_ERROR
    assert "RB2605.SHFE" in res.stderr and "not a bar start" in res.stderr
    assert res.record_dir is None and not (out / "execution_record").exists()


@pytest.mark.parametrize(
    "lot_size,raw_lots,expected",
    [
        (1, -2.7, -2),
        (1, 2.9999999999995, 3),
        (1, -2.9999999999995, -3),
        (5, 12.3, 10),
        (5, -12.3, -10),
        (5, 4.9, 0),
    ],
)
def test_floor_lot_rounding_matches_roll_engine(lot_size: int, raw_lots: float, expected: int) -> None:
    """A1/A2: Nautilus _round_lots matches VectorBT roll_engine floor semantics with 1e-12 tolerance."""
    from factor_synthesis.vectorbt_adapter.futures.roll_engine import round_contract_lots

    assert round_contract_lots(raw_lots, 1.0, 1.0, lot_size=lot_size, lot_rounding="floor") == expected
    script = (
        "import runpy, sys\n"
        "fn = runpy.run_path(sys.argv[1])['_round_lots']\n"
        "got = fn(float(sys.argv[2]), 'floor', int(sys.argv[3]))\n"
        "assert got == int(sys.argv[4]), f'{got} != {sys.argv[4]}'\n"
    )
    proc = subprocess.run(
        [_nautilus_python(), "-c", script, str(_RUNNER_PATH), repr(raw_lots), str(lot_size), str(expected)],
        capture_output=True, text=True, timeout=10,
    )
    assert proc.returncode == 0, proc.stderr


@pytest.mark.parametrize("tw,side", [(0.009999999999995, "BUY"), (-0.009999999999995, "SELL")])
def test_floor_rounds_within_eps_to_one_lot(
    tmp_path: Path, _base: tuple[Any, Any, Path], tw: float, side: str
) -> None:
    """A1: floor mode applies +1e-12 tolerance on both long and short sides."""
    t = _seg_start(_base, "2026-01-05")
    res, _ = _run_case(tmp_path, _base, [_bar(t)], [_sig(t, tw)])
    assert res.ok, res.stderr
    (fill,) = read_execution_record(res.record_dir).fills.to_pylist()
    assert (fill["side"], float(fill["qty"])) == (side, 1.0)


def test_lot_size_from_slot_universe_aligns_order_qty(
    tmp_path: Path, _base: tuple[Any, Any, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A2: lot_size=5 from slot.universe.instrument_spec flows into fees.parquet and runner sizing."""
    orig_load = load_contract_specs
    monkeypatch.setattr(
        sys.modules[__name__],
        "load_contract_specs",
        lambda *a, **k: {c: dataclasses.replace(s, lot_size=5, qty_step=5.0, min_qty=5.0) for c, s in orig_load(*a, **k).items()},
    )
    orig_build = build_cn_futures_slot

    def _build_with_lot5(*a: Any, **k: Any) -> Any:
        slot = orig_build(*a, **k)
        slot.universe.specs = {
            cid: dataclasses.replace(spec, qty_step=5.0, min_qty=5.0) for cid, spec in slot.universe.specs.items()
        }
        return slot

    monkeypatch.setattr(sys.modules[__name__], "build_cn_futures_slot", _build_with_lot5)
    t0 = _seg_start(_base, "2026-01-05")
    res, exec_dir = _run_case(tmp_path, _base, [_bar(t0)], [_sig(t0, 0.123)])
    assert res.ok, res.stderr
    (fill,) = read_execution_record(res.record_dir).fills.to_pylist()
    assert float(fill["qty"]) == 10.0
    spec_out = json.loads((exec_dir / "job" / "run_spec.json").read_text(encoding="utf-8"))
    assert spec_out["contracts"][0]["lot_size"] == 5


def test_unrepresentable_open_is_rejected(tmp_path: Path, _base: tuple[Any, Any, Path]) -> None:
    """Blocker #7 (I2): open price not losslessly representable at tick precision is rejected."""
    t = _seg_start(_base, "2026-01-05")
    res, out = _run_case(tmp_path, _base, [_bar(t, o=100.25, c=100.25)], [_sig(t, 0.4)])
    assert not res.ok and res.exit_code == EXIT_CONFIG_ERROR
    assert "100.25" in res.stderr and "RB2605.SHFE" in res.stderr
    assert not (out / "execution_record").exists()


@pytest.mark.parametrize(
    "expiry_override,end_day,expect_err", [(None, "2026-01-05", None), ("2026-01-05", "2026-01-06", "unexpected_fill")]
)
def test_expiry_settlement_isolation(
    tmp_path: Path,
    _base: tuple[Any, Any, Path],
    monkeypatch: pytest.MonkeyPatch,
    expiry_override: str | None,
    end_day: str,
    expect_err: str | None,
) -> None:
    """Blocker #2 (I6): fallback expiry ignores window-end auto-flatten; real expiry mid-window fails unexpected_fill."""
    original = load_contract_specs
    monkeypatch.setattr(
        sys.modules[__name__],
        "load_contract_specs",
        lambda *a, **k: {c: dataclasses.replace(s, expiry_date=expiry_override) for c, s in original(*a, **k).items()},
    )
    t0 = _seg_start(_base, "2026-01-05")
    bars = [_bar(t0)] + ([_bar(_seg_start(_base, "2026-01-06", 1))] if end_day == "2026-01-06" else [])
    res, _ = _run_case(tmp_path, _base, bars, [_sig(t0, 0.04)], end_date=end_day)
    if expect_err:
        assert not res.ok and res.exit_code == EXIT_RUNTIME_ERROR and expect_err in res.stderr
        return
    assert res.ok, res.stderr
    rec = read_execution_record(res.record_dir)
    (fill,) = rec.fills.to_pylist()
    assert (fill["timestamp_utc"], fill["side"], fill["qty"]) == (t0, "BUY", 4.0)
    assert rec.daily_positions.to_pylist() == [
        {"session_date": "2026-01-05", "instrument_id": "RB2605.SHFE", "qty": 4.0}
    ]


def test_held_invalid_terminal_close_reports_missing_mark(tmp_path: Path, _base: tuple[Any, Any, Path]) -> None:
    """Blocker #6 (I6): terminal bar with NaN close clears eod_close and reports missing_mark."""
    day = "2026-01-05"
    t0, t1 = (_seg_start(_base, day, i) for i in (0, 1))
    res, out = _run_case(tmp_path, _base, [_bar(t0), _bar(t1, c=float("nan"))], [_sig(t0, 0.04)])
    assert not res.ok and res.exit_code == EXIT_RUNTIME_ERROR
    for text in (res.stderr, (out / "job" / "runner.log").read_text()):
        assert all(x in text for x in ("missing_mark", "RB2605.SHFE", day))


def _nautilus_python() -> str:
    env = check_env(NautilusBackendAdapter())
    if env.status != "ok":
        pytest.skip(f"Nautilus env unavailable: {env.detail}; repair: {env.repair_command}")
    return str(env.env_dir / "bin" / "python")


@pytest.mark.parametrize("error_name", ["OSError", "KeyboardInterrupt"])
def test_record_publish_cleans_staging_and_preserves_error(tmp_path: Path, error_name: str) -> None:
    script = """
import builtins
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

ns = runpy.run_path(sys.argv[1])
out = Path(sys.argv[2]) / "record"
error = getattr(builtins, sys.argv[3])("injected before publish")
tables = {"equity": ns["pa"].table({"equity": [100.0]})}
spec = dict.fromkeys(("bundle_hash", "signal_file_sha256", "snapshot_manifest_sha256", "backend_config_sha256"), "0" * 64)

def fail_rename(staging, destination):
    assert destination == out
    assert (staging / "record.json").is_file()
    assert (staging / "equity.parquet").is_file()
    raise error

with patch.object(ns["os"], "rename", fail_rename):
    try:
        ns["_write_record_atomic"](out, tables, spec)
    except type(error) as exc:
        assert exc is error
    else:
        raise AssertionError("publish error was swallowed")
assert not list(out.parent.iterdir())
"""
    proc = subprocess.run(
        [_nautilus_python(), "-c", script, str(_RUNNER_PATH), str(tmp_path), error_name],
        capture_output=True, text=True, timeout=10,
    )
    assert proc.returncode == 0, proc.stderr


@pytest.fixture(scope="module")
def _staged_job(_base: tuple[Any, Any, Path], tmp_path_factory: pytest.TempPathFactory) -> Path:
    t0 = _seg_start(_base, "2026-01-05")
    res, exec_dir = _run_case(tmp_path_factory.mktemp("staged_job"), _base, [_bar(t0)], [_sig(t0, 0.04)])
    assert res.ok, res.stderr
    (exec_dir / "job" / "runner.log").unlink(missing_ok=True)
    return exec_dir / "job"


def _clone_job(staged_job: Path, tmp_path: Path) -> tuple[Path, Path, Path, dict[str, Any]]:
    exec_dir = tmp_path.resolve() / "exec"
    job_dir = exec_dir / "job"
    shutil.copytree(staged_job, job_dir)
    spec_path = job_dir / "run_spec.json"
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    spec["output_record_dir"] = str(exec_dir / "execution_record")
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    return exec_dir, job_dir, spec_path, spec


def test_jsonl_submicrosecond_signal_is_rejected(tmp_path: Path) -> None:
    """J1: Reviewer sample rejecting comma-decimal sub-microsecond JSONL signal."""
    src = tmp_path / "signals.jsonl"
    src.write_text(
        json.dumps(
            {
                "timestamp_utc": "2026-01-05T01:00:00,000000001Z",
                "session_id": "2026-01-05",
                "instrument_id": "RB2605.SHFE",
                "target_weight": 0.04,
            }
        ),
        encoding="utf-8",
    )
    script = (
        "from pathlib import Path; import runpy, sys\n"
        "ns = runpy.run_path(sys.argv[1])\n"
        "try:\n"
        "    ns['_load_signals'](Path(sys.argv[2]), {('RB2605.SHFE', '2026-01-05'): {1767574800000000000}})\n"
        "except ns['_ConfigError']:\n"
        "    sys.exit(0)\n"
        "sys.exit('an off-grid JSONL signal was accepted')\n"
    )
    subprocess.run([_nautilus_python(), "-c", script, str(_RUNNER_PATH), str(src)], check=True)


@pytest.mark.parametrize(
    "raw_ts,expect_err",
    [
        ("2026-01-05T01:00:00,000000001Z", "Invalid UTC timestamp"),
        ("2026-01-05T01:00:00.000000001Z", "not a bar start"),
        ("2026-01-05T01:00:00+08:00", "Invalid UTC timestamp"),
        ("2026-01-05T01:00:00", "Invalid UTC timestamp"),
        ("2026-01-05T01:00:00.0000000001Z", "Invalid UTC timestamp"),
        (" 2026-01-05T01:00:00Z ", "Invalid UTC timestamp"),
        ("2026-01-05T01:00:00.\u0660Z", "Invalid UTC timestamp"),
        ("2026-01-05T01:00:00Z", None),
        ("2026-01-05T01:00:00.000000000Z", None),
        ("2026-01-05T01:00:00+00:00", None),
    ],
)
def test_jsonl_signal_timestamp_cases(tmp_path: Path, _staged_job: Path, raw_ts: str, expect_err: str | None) -> None:
    """J2/J3 (, I2): strict ASCII UTC ISO-8601 fullmatch and exact integer-ns parsing for JSONL signals."""
    exec_dir, job_dir, spec_path, spec = _clone_job(_staged_job, tmp_path)
    (job_dir / "signals.jsonl").write_text(
        json.dumps(
            {
                "timestamp_utc": raw_ts,
                "session_id": "2026-01-05",
                "instrument_id": "RB2605.SHFE",
                "target_weight": 0.04,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    spec["signal_file"] = "signals.jsonl"
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    proc = subprocess.run(
        [_nautilus_python(), str(_RUNNER_PATH), "--job", str(job_dir)], capture_output=True, text=True
    )
    if expect_err is not None:
        assert proc.returncode == EXIT_CONFIG_ERROR, proc.stderr
        assert expect_err in proc.stderr and "RB2605.SHFE" in proc.stderr and repr(raw_ts) in proc.stderr
        assert not (exec_dir / "execution_record").exists()
        return
    assert proc.returncode == 0, proc.stderr
    (fill,) = read_execution_record(exec_dir / "execution_record").fills.to_pylist()
    assert fill["timestamp_utc"] == pd.Timestamp(1767574800000000000, unit="ns", tz="UTC") and float(fill["qty"]) == 4.0


def test_jsonl_nonzero_ns_matches_exact_bar_start(tmp_path: Path) -> None:
    """(I2): Reviewer sample ensuring valid non-zero ns parses to exact integer key."""
    path = tmp_path / "signals.jsonl"
    row = dict(
        timestamp_utc="2026-01-05T01:00:00.000000123Z",
        session_id="2026-01-05",
        instrument_id="RB2605.SHFE",
        target_weight=0.04,
    )
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    script = (
        "import runpy, sys; from pathlib import Path\n"
        "load = runpy.run_path(sys.argv[1])['_load_signals']\n"
        "key = ('RB2605.SHFE', '2026-01-05')\n"
        "start = 1767574800000000123\n"
        "assert load(Path(sys.argv[2]), {key: {start}}) == {start: {key[0]: (0.04, None, None)}}\n"
    )
    subprocess.run([_nautilus_python(), "-c", script, str(_RUNNER_PATH), str(path)], check=True)


@pytest.mark.parametrize("weight", [0.0, 0.04])
def test_only_open_ticks_when_close_missing(tmp_path: Path, _base: tuple[Any, Any, Path], weight: float) -> None:
    """M1/M2 (, I6): Reviewer sample when all bars have NaN close."""
    day = "2026-01-05"
    t = _seg_start(_base, day)
    res, out = _run_case(tmp_path, _base, [_bar(t, c=float("nan"))], [_sig(t, weight)])
    if weight:
        assert not res.ok and res.exit_code == EXIT_RUNTIME_ERROR
        log = (out / "job" / "runner.log").read_text(encoding="utf-8")
        for msg in (res.stderr, log):
            assert all(s in msg for s in ("missing_mark", "RB2605.SHFE", day))
    else:
        assert res.ok, res.stderr
        rec = read_execution_record(res.record_dir)
        assert rec.fills.num_rows == 0
        assert rec.equity["equity"].to_pylist() == [100_000.0]
        assert rec.equity["pnl"].to_pylist() == [0.0]


@pytest.mark.parametrize(
    "mode", ["outside_missing", "outside_exists", "out_symlink", "parent_symlink", "job_symlink", "log_symlink"]
)
def test_output_and_log_path_boundaries(tmp_path: Path, _staged_job: Path, mode: str) -> None:
    """P1/P2/P3: complete synthetic job validates output_record_dir and runner.log before writes."""
    exec_dir, job_dir, spec_path, spec = _clone_job(_staged_job, tmp_path)
    target = tmp_path.resolve() / "outside"
    if mode == "outside_missing":
        spec["output_record_dir"] = str(target)
        spec_path.write_text(json.dumps(spec), encoding="utf-8")
    elif mode == "outside_exists":
        target.mkdir()
        (target / "keep.txt").write_text("ok", encoding="utf-8")
        spec["output_record_dir"] = str(target)
        spec_path.write_text(json.dumps(spec), encoding="utf-8")
    elif mode == "out_symlink":
        target.mkdir()
        (target / "keep.txt").write_text("ok", encoding="utf-8")
        (exec_dir / "execution_record").symlink_to(target)
    elif mode == "parent_symlink":
        link_exec = tmp_path.resolve() / "exec_link"
        link_exec.symlink_to(exec_dir)
        job_dir = link_exec / "job"
    elif mode == "job_symlink":
        alt_exec = tmp_path.resolve() / "alt_exec"
        alt_exec.mkdir()
        alt_job = alt_exec / "job"
        alt_job.symlink_to(job_dir)
        spec["output_record_dir"] = str(alt_exec / "execution_record")
        spec_path.write_text(json.dumps(spec), encoding="utf-8")
        job_dir = alt_job
    else:
        target.write_text("keep", encoding="utf-8")
        (job_dir / "runner.log").symlink_to(target)
    proc = subprocess.run(
        [_nautilus_python(), str(_RUNNER_PATH), "--job", str(job_dir)], capture_output=True, text=True
    )
    assert proc.returncode == EXIT_CONFIG_ERROR, proc.stderr
    if mode == "outside_missing":
        assert "output_record_dir" in proc.stderr and not target.exists()
    elif mode == "outside_exists":
        assert "output_record_dir" in proc.stderr and (target / "keep.txt").read_text(encoding="utf-8") == "ok"
    elif mode == "out_symlink":
        assert "output_record_dir" in proc.stderr and "symlink" in proc.stderr
        assert [p.name for p in target.iterdir()] == ["keep.txt"] and (target / "keep.txt").read_text() == "ok"
    elif mode == "parent_symlink":
        assert "output_record_dir parent" in proc.stderr and "symlink" in proc.stderr
        assert not (exec_dir / "execution_record").exists()
    elif mode == "job_symlink":
        assert "job directory" in proc.stderr and "symlink" in proc.stderr
        assert not (job_dir.parent / "execution_record").exists() and not (exec_dir / "execution_record").exists()
        assert not (exec_dir / "job" / "runner.log").exists()
    else:
        assert "runner.log" in proc.stderr and "symlink" in proc.stderr
        assert target.read_text(encoding="utf-8") == "keep" and not (exec_dir / "execution_record").exists()


def _run_subcent_case(
    tmp_path: Path,
    base: tuple[Any, Any, Path],
    *,
    fee_open: float,
    slippage_rate: float = 0.0,
) -> Any:
    t = _seg_start(base, "2026-01-05")
    launch = launch_backend
    mp = pytest.MonkeyPatch()
    try:
        if slippage_rate != 0.0:

            def with_slippage(adapter: Any, **kw: Any) -> LaunchResult:
                kw["run_spec"] = {**kw["run_spec"], "slippage_rate": slippage_rate}
                return launch(adapter, **kw)

            mp.setattr(sys.modules[__name__], "launch_backend", with_slippage)
        res, _ = _run_case(tmp_path, base, [_bar(t)], [_sig(t, 0.01)], fee_open=fee_open)
    finally:
        mp.undo()
    assert res.ok, res.stderr
    return read_execution_record(res.record_dir)


@pytest.fixture(scope="module")
def _subcent_fee_job(_base: tuple[Any, Any, Path], tmp_path_factory: pytest.TempPathFactory) -> Path:
    t = _seg_start(_base, "2026-01-05")
    captured: list[Path] = []
    mp = pytest.MonkeyPatch()

    def stage_only(adapter: Any, **kw: Any) -> LaunchResult:
        job_dir = Path(kw["execution_dir"]) / "job"
        job_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "backend_id": adapter.backend_id.value,
            "run_key": "subcent-stage",
            "bundle_hash": kw["bundle_hash"],
            "snapshot_manifest_sha256": kw["snapshot_manifest_sha256"],
            "output_record_dir": str(Path(kw["execution_dir"]) / "execution_record"),
            "run_spec": dict(kw["run_spec"]),
        }
        adapter.prepare_job(job_dir, payload, dict(kw.get("inputs") or {}))
        captured.append(job_dir)
        return LaunchResult(True, adapter.backend_id, 0, "subcent-stage", False)

    try:
        mp.setattr(sys.modules[__name__], "launch_backend", stage_only)
        _run_case(tmp_path_factory.mktemp("subcent_fee_job"), _base, [_bar(t)], [_sig(t, 0.01)], fee_open=0.004)
    finally:
        mp.undo()
    return captured[0]


def _run_cloned_subcent_job(staged_job: Path, tmp_path: Path, *, slippage_rate: float = 0.0) -> Any:
    exec_dir, job_dir, spec_path, spec = _clone_job(staged_job, tmp_path)
    if slippage_rate != 0.0:
        spec["slippage_rate"] = slippage_rate
        spec_path.write_text(json.dumps(spec), encoding="utf-8")
    proc = subprocess.run(
        [_nautilus_python(), str(_RUNNER_PATH), "--job", str(job_dir)], capture_output=True, text=True
    )
    assert proc.returncode == 0, proc.stderr
    return read_execution_record(exec_dir / "execution_record")


@pytest.mark.slow
def test_subcent_slippage_reduces_equity(tmp_path: Path, _base: tuple[Any, Any, Path]) -> None:
    """A6/I5: sub-cent slippage adjusts fill price via 3-step contract and deducts exact amount from equity."""
    a = _run_subcent_case(tmp_path / "base", _base, fee_open=0.0)
    b = _run_subcent_case(tmp_path / "slip", _base, fee_open=0.0, slippage_rate=0.000004)
    assert a.fills["price"].to_pylist() == pytest.approx([100.0])
    assert b.fills["price"].to_pylist() == pytest.approx([100.0 * (1.0 + 0.000004)], abs=1e-12)
    assert b.fills["fee"].to_pylist() == pytest.approx([0.0], abs=1e-12)
    assert b.costs["commission"].to_pylist() == pytest.approx([0.0], abs=1e-12)
    assert b.costs["slippage"].to_pylist() == pytest.approx([0.004], abs=1e-9)
    assert a.equity["equity"][0].as_py() - b.equity["equity"][0].as_py() == pytest.approx(0.004, abs=1e-9)


@pytest.mark.slow
def test_subcent_slippage_with_subcent_commission(tmp_path: Path, _base: tuple[Any, Any, Path]) -> None:
    a = _run_subcent_case(tmp_path / "base", _base, fee_open=0.004)
    b = _run_subcent_case(tmp_path / "slip", _base, fee_open=0.004, slippage_rate=0.000004)
    assert a.fills["price"].to_pylist() == pytest.approx([100.0])
    assert b.fills["price"].to_pylist() == pytest.approx([100.0 * (1.0 + 0.000004)], abs=1e-12)
    assert b.fills["fee"].to_pylist() == pytest.approx([0.004], abs=1e-12)
    assert b.costs["commission"].to_pylist() == pytest.approx([0.004], abs=1e-12)
    assert b.costs["slippage"].to_pylist() == pytest.approx([0.004], abs=1e-9)
    drop = a.equity["equity"][0].as_py() - b.equity["equity"][0].as_py()
    assert drop == pytest.approx(0.004, abs=1e-9)


def test_subcent_slippage_and_commission_single_run(tmp_path: Path, _subcent_fee_job: Path) -> None:
    rec = _run_cloned_subcent_job(_subcent_fee_job, tmp_path, slippage_rate=0.000004)
    assert rec.fills["price"].to_pylist() == pytest.approx([100.0 * (1.0 + 0.000004)], abs=1e-12)
    assert rec.costs["slippage"].to_pylist() == pytest.approx([0.004], abs=1e-9)
    assert rec.fills["fee"].to_pylist() == pytest.approx([0.004], abs=1e-9)
    assert rec.costs["commission"].to_pylist() == pytest.approx([0.004], abs=1e-9)
    # _run_case uses initial_capital=100_000.0 -> 100_000.0 - 0.004 (slip via price) - 0.004 (pure comm) = 99999.992
    assert rec.equity["equity"][0].as_py() == pytest.approx(99999.992, abs=1e-9)


def test_zero_slippage_subcent_commission_full_precision(tmp_path: Path, _subcent_fee_job: Path) -> None:
    rec = _run_cloned_subcent_job(_subcent_fee_job, tmp_path)
    assert rec.fills["fee"].to_pylist() == pytest.approx([0.004], abs=1e-9)
    # _run_case uses initial_capital=100_000.0 -> 100_000.0 - 0.004 = 99999.996
    assert rec.equity["equity"][0].as_py() == pytest.approx(99999.996, abs=1e-9)


def _assert_i6_conservation(rec: Any, *, qty_eps: float = 1e-9) -> dict[str, dict[str, float]]:
    """B10 (I6): pos_t = pos_{t-1} + sum(fills_t), daily_positions matches cumulative fills."""
    fills = rec.fills.to_pandas().sort_values(["timestamp_utc", "fill_id"])
    eq_df = rec.equity.to_pandas().sort_values("timestamp_utc")
    pos_df = rec.daily_positions.to_pandas()
    cum: dict[str, float] = {}
    out: dict[str, dict[str, float]] = {}
    for row in eq_df.itertuples(index=False):
        sess = str(row.session_date)
        end_ns = pd.Timestamp(row.timestamp_utc).tz_convert("UTC")
        # For single-session-per-day fixtures, sum fills with timestamp <= end_ns not yet applied
        if not fills.empty:
            ts_col = pd.to_datetime(fills["timestamp_utc"], utc=True)
            sess_fills = fills.loc[ts_col <= end_ns]
            cum = {}
            for f in sess_fills.itertuples(index=False):
                cid = str(f.instrument_id)
                cum[cid] = cum.get(cid, 0.0) + (float(f.qty) if f.side == "BUY" else -float(f.qty))
        expected = {c: q for c, q in cum.items() if abs(q) > qty_eps}
        actual = {
            str(p.instrument_id): float(p.qty)
            for p in pos_df.loc[pos_df["session_date"] == sess].itertuples(index=False)
            if abs(float(p.qty)) > qty_eps
        }
        assert set(actual) == set(expected), f"session {sess}: actual={actual} vs expected={expected}"
        for c, q in expected.items():
            assert actual[c] == pytest.approx(q, abs=qty_eps)
        out[sess] = dict(actual)
    return out


def _stage_custom_job(
    tmp_path: Path, base: tuple[Any, Any, Path], bar_rows: list[tuple[Any, ...]], signal_rows: list[dict[str, Any]],
    *, start_date: str, end_date: str, margin_rate: float = 0.1, maintenance_margin_rate: float | None = 0.08,
    limit_pct: float = 0.05, lot_size: int = 1,
) -> Path:
    import hashlib
    profile, stub_slot, bundle_1h = base
    tmp_path.mkdir(parents=True, exist_ok=True)
    db_path = tmp_path / "market.duckdb"
    init_market_db(db_path, profile)
    cids = sorted({str(r[0]) for r in bar_rows} | {str(r["instrument_id"]) for r in signal_rows})
    with duckdb.connect(str(db_path)) as conn:
        conn.execute("CREATE TABLE market_bars (instrument_id VARCHAR, timestamp_utc TIMESTAMPTZ, frequency VARCHAR, open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, volume DOUBLE)")
        conn.executemany("INSERT INTO market_bars VALUES (?, ?, ?, ?, ?, ?, ?, ?)", bar_rows)
        conn.execute(
            "CREATE TABLE instrument_metadata AS SELECT DISTINCT instrument_id, 'SHFE' AS exchange, 'futures' AS asset_class, "
            "'Asia/Shanghai' AS timezone, 'SHFE_RB' AS calendar_id, 'SHFE_Day' AS rth_reference_calendar, 'RB' AS product_root, "
            "10.0 AS point_value, CASE WHEN instrument_id = 'RB2605.SHFE' THEN '2026-05' ELSE '2026-10' END AS contract_expiry, "
            "contract_expiry AS contract_month, 'none' AS price_adjustment, NULL::VARCHAR AS custom_sessions FROM market_bars"
        )
        slot = build_cn_futures_slot(conn, product_root="RB", start=start_date, end=end_date, slot_id=stub_slot.slot_id, currency="CNY", view="ETH")
        register_entry(conn, CatalogEntry("1h", "market_bars", calendar_hash=slot.calendar.calendar_hash))
        specs = load_contract_specs(cids, conn=conn, slot=slot)
    if lot_size != 1:
        specs = {c: dataclasses.replace(s, lot_size=lot_size, qty_step=float(lot_size), min_qty=float(lot_size)) for c, s in specs.items()}
        slot.universe.specs = {c: dataclasses.replace(s, qty_step=float(lot_size), min_qty=float(lot_size)) for c, s in slot.universe.specs.items()}
    bundle_dir, pack_dir = tmp_path / "bundle", tmp_path / "signal_pack"
    _write_bundle_variant(bundle_1h, bundle_dir, calendar_hash=slot.calendar.calendar_hash)
    SignalExportTarget().export(bundle_dir, pack_dir, target_positions=pd.DataFrame(signal_rows), market_db=db_path, slot=slot)
    snap = export_backtest_snapshot(pack_dir, tmp_path / "snapshot", slot=slot, market_db=profile.db_id, data_bindings={"market_dbs": {profile.db_id: str(db_path)}}, start_date=start_date, end_date=end_date)
    prod = dict(fee_mode="per_lot", fee_open=0.0, fee_close=0.0, fee_close_today=0.0, margin_rate=margin_rate, limit_pct=limit_pct, tick_size=1.0)
    if maintenance_margin_rate is not None:
        prod["maintenance_margin_rate"] = maintenance_margin_rate
    rules_raw = json.dumps({
        "schema_version": "execution_rules.v1",
        "product_root_inference": "prefix_alpha",
        "fee_model": {"kind": "offset_schedule", "supports_close_today": True, "stamp_duty_sell_rate": 0.0},
        "price_limit_model": {"enabled": True, "limit_reference": "prev_close"},
        "products": {"RB": prod},
        "contracts": {},
    })
    rules_path = tmp_path / "rb_rules.json"
    rules_path.write_text(rules_raw, encoding="utf-8")
    exec_dir, job_dir = tmp_path / "exec", tmp_path / "exec" / "job"
    job_dir.mkdir(parents=True, exist_ok=True)
    run_spec = dict(initial_capital=100_000.0, rules_sha256=hashlib.sha256(rules_raw.encode("utf-8")).hexdigest(), target_weight_basis="margin", initial_prev_close={c: 100.0 for c in cids})
    NautilusBackendAdapter().prepare_job(
        job_dir,
        dict(backend_id="nautilus", run_key="m32b", bundle_hash=snap.manifest.pit_metadata["signal_bundle_hash"], snapshot_manifest_sha256=snap.manifest_sha256, output_record_dir=str(exec_dir / "execution_record"), run_spec=run_spec),
        dict(signal_pack=pack_dir, snapshot_dir=snap.snapshot_dir, slot=slot, contract_specs=specs, rules_file=rules_path),
    )
    return job_dir


@pytest.fixture(scope="module")
def _b2_b3_job(_base: tuple[Any, Any, Path], tmp_path_factory: pytest.TempPathFactory) -> Path:
    t0 = _seg_start(_base, "2026-01-05")
    return _stage_custom_job(tmp_path_factory.mktemp("b2_b3"), _base, [_bar(t0)], [_sig(t0, 1.5, "RB2605.SHFE")], start_date="2026-01-05", end_date="2026-01-05", lot_size=3)


def test_b2_insufficient_margin_clip_matches_simulator(tmp_path: Path, _b2_b3_job: Path, _base: tuple[Any, Any, Path]) -> None:
    """B2/B10: equity 100k, req 150k, clip scales added lots to lot_size multiple matching simulator.py."""
    from factor_synthesis.vectorbt_adapter.futures.simulator import simulate_futures_contract_portfolio
    from factor_synthesis.vectorbt_adapter.futures.types import FuturesExecutionConfig
    from utils.slots.contracts import InstrumentSpec

    exec_dir, job_dir, _, _ = _clone_job(_b2_b3_job, tmp_path)
    proc = subprocess.run([_nautilus_python(), str(_RUNNER_PATH), "--job", str(job_dir)], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    rec = read_execution_record(exec_dir / "execution_record")
    _assert_i6_conservation(rec)
    t0 = _seg_start(_base, "2026-01-05")
    cid = "RB2605.SHFE"
    px = pd.DataFrame({cid: [100.0]}, index=pd.DatetimeIndex([t0]))
    pf, _ = simulate_futures_contract_portfolio(
        target_weights=pd.DataFrame({cid: [1.5]}, index=px.index), price_aligned=px, open_aligned=px, use_open=True,
        slot=None, frequency="1h", init_cash=100_000.0, buy_cost_rate=0.0, sell_cost_rate=0.0, slippage=0.0,
        config=FuturesExecutionConfig(execution_mode="futures_contract", margin_rate=0.1, target_weight_basis="margin",
                                      insufficient_margin_policy="clip"),
        instrument_specs={cid: InstrumentSpec(cid, "futures", "CNY", lot_size=3, contract_multiplier=10.0)},
    )
    sim_lots = int(pf.lots_history[cid].iloc[0])
    assert rec.fills["qty"].to_pylist() == [float(sim_lots)] and sim_lots == 999
    assert _assert_i6_conservation(rec)["2026-01-05"] == {cid: 999.0}
    # C1/C2/C3: diagnostics sidecar sits beside execution_record/, never inside it.
    rec_dir = exec_dir / "execution_record"
    assert not (rec_dir / "diagnostics.json").exists()
    diag = json.loads((exec_dir / "diagnostics.json").read_text(encoding="utf-8"))
    run_log = json.loads((job_dir / "runner.log").read_text(encoding="utf-8"))
    assert set(diag) == {
        "initial_cash", "bar_frequency", "rejected_orders",
        "margin_clipped_events", "liquidation_count",
        "open_deferred_rolls_at_end", "lot_floored_to_zero_events",
    }
    run_spec_data = json.loads((job_dir / "run_spec.json").read_text(encoding="utf-8"))
    assert diag["initial_cash"] == 100_000.0 and diag["bar_frequency"] == run_spec_data["frequency"] == "60min"
    assert diag["rejected_orders"] == run_log["rejected_orders"]
    assert diag["margin_clipped_events"] == 1 and diag["liquidation_count"] == 0
    assert diag["open_deferred_rolls_at_end"] == 0 and diag["lot_floored_to_zero_events"] == 0


def test_b3_insufficient_margin_raise_fails_without_record(tmp_path: Path, _b2_b3_job: Path) -> None:
    """B3: insufficient_margin_policy='raise' exits non-zero, no record dir, stderr has contract & margin."""
    exec_dir, job_dir, spec_p, spec = _clone_job(_b2_b3_job, tmp_path)
    spec["insufficient_margin_policy"] = "raise"
    spec_p.write_text(json.dumps(spec), encoding="utf-8")
    proc = subprocess.run([_nautilus_python(), str(_RUNNER_PATH), "--job", str(job_dir)], capture_output=True, text=True)
    assert proc.returncode == EXIT_RUNTIME_ERROR and not (exec_dir / "execution_record").exists()
    assert "RB2605.SHFE" in proc.stderr and "150000.00" in proc.stderr


@pytest.fixture(scope="module")
def _b4_b6_job(_base: tuple[Any, Any, Path], tmp_path_factory: pytest.TempPathFactory) -> Path:
    t0, t1 = _seg_start(_base, "2026-01-05", 0), _seg_start(_base, "2026-01-05", 1)
    # 90 lots @ 100 -> init_margin 90k <= 100k; close drops to 96 -> equity 64k < maint_req (90*10*96*0.08 = 69.12k)
    return _stage_custom_job(
        tmp_path_factory.mktemp("b4_b6"), _base,
        [_bar(t0, o=100.0, c=96.0), _bar(t1, o=96.0, c=96.0)],
        [_sig(t0, 0.9, "RB2605.SHFE")], start_date="2026-01-05", end_date="2026-01-05",
    )


def test_b4_close_liquidation_matches_simulator(tmp_path: Path, _b4_b6_job: Path, _base: tuple[Any, Any, Path]) -> None:
    """B4/B10 (I6): close drop breaches maintenance margin -> liquidated to 0 matching simulator.py."""
    from factor_synthesis.vectorbt_adapter.futures.simulator import simulate_futures_contract_portfolio
    from factor_synthesis.vectorbt_adapter.futures.types import FuturesExecutionConfig
    from utils.slots.contracts import InstrumentSpec

    exec_dir, job_dir, _, _ = _clone_job(_b4_b6_job, tmp_path)
    proc = subprocess.run([_nautilus_python(), str(_RUNNER_PATH), "--job", str(job_dir)], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    rec = read_execution_record(exec_dir / "execution_record")
    assert _assert_i6_conservation(rec)["2026-01-05"] == {}
    fills = rec.fills.to_pylist()
    assert len(fills) == 2 and fills[0]["side"] == "BUY" and fills[0]["qty"] == 900.0
    assert fills[1]["side"] == "SELL" and fills[1]["qty"] == 900.0 and fills[1]["price"] == 96.0
    assert not fills[0]["fill_id"].startswith("liq-close-") and fills[1]["fill_id"].startswith("liq-close-")
    t0, t1 = _seg_start(_base, "2026-01-05", 0), _seg_start(_base, "2026-01-05", 1)
    cid = "RB2605.SHFE"
    idx = pd.DatetimeIndex([t0, t1])
    pf, _ = simulate_futures_contract_portfolio(
        target_weights=pd.DataFrame({cid: [0.9, float("nan")]}, index=idx),
        price_aligned=pd.DataFrame({cid: [96.0, 96.0]}, index=idx),
        open_aligned=pd.DataFrame({cid: [100.0, 96.0]}, index=idx),
        use_open=True, slot=None, frequency="1h", init_cash=100_000.0, buy_cost_rate=0.0, sell_cost_rate=0.0, slippage=0.0,
        config=FuturesExecutionConfig(execution_mode="futures_contract", margin_rate=0.1, maintenance_margin_rate=0.08,
                                      target_weight_basis="margin", liquidation_policy="liquidate"),
        instrument_specs={cid: InstrumentSpec(cid, "futures", "CNY", lot_size=1, contract_multiplier=10.0)},
    )
    assert int(pf.lots_history[cid].iloc[-1]) == 0 and len(pf.liquidation_events) == 1
    assert rec.equity["equity"][-1].as_py() == pytest.approx(float(pf.value().iloc[-1]), abs=1e-6)
    rec_dir = exec_dir / "execution_record"
    assert not (rec_dir / "diagnostics.json").exists()
    diag = json.loads((exec_dir / "diagnostics.json").read_text(encoding="utf-8"))
    run_log = json.loads((job_dir / "runner.log").read_text(encoding="utf-8"))
    assert diag["liquidation_count"] == 1 and diag["margin_clipped_events"] == 0
    assert diag["open_deferred_rolls_at_end"] == 0 and diag["lot_floored_to_zero_events"] == 0
    assert diag["rejected_orders"] == run_log["rejected_orders"]


@pytest.mark.parametrize("slippage_rate", [0.0, 0.001])
def test_b5_liquidation_deferred_across_limit_down(
    tmp_path: Path, _base: tuple[Any, Any, Path], slippage_rate: float
) -> None:
    """B5/B10 (I6): limit-down breach defers liquidation across locked bar to first tradable open with zero slippage."""
    from tools.backtest_backends.importer import import_execution_record

    cal = _base[1].calendar
    term = lambda d: pd.Timestamp(cal.bar_grid("1h", d, d, view="ETH", bucket_strategy="segment_anchored")["timestamp_utc"].iloc[-1]).tz_convert("UTC")
    t0, t0_end = _seg_start(_base, "2026-01-05", 0), term("2026-01-05")
    t1, t1_end = _seg_start(_base, "2026-01-06", 0), term("2026-01-06")
    t2 = _seg_start(_base, "2026-01-07", 0)
    # Day 1: prev_close=100, lower=95 -> open 100 (900 lots), close 95 limit-down (equity 55k < 68.4k, deferred).
    # Day 2: prev_close=95, lower=91 -> open/close 91 limit-down (stays 900).
    # Day 3: prev_close=91, lower=87 -> open 90 tradable -> deferred liquidation executes at 90 (zero slippage).
    job_dir = _stage_custom_job(
        tmp_path / "stage", _base,
        [_bar(t0, o=100.0, c=95.0), _bar(t0_end, o=95.0, c=95.0),
         _bar(t1, o=91.0, c=91.0), _bar(t1_end, o=91.0, c=91.0),
         _bar(t2, o=90.0, c=92.0)],
        [_sig(t0, 0.9, "RB2605.SHFE", sess="2026-01-05")],
        start_date="2026-01-05", end_date="2026-01-07",
    )
    spec_path = job_dir / "run_spec.json"
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    spec_path.write_text(json.dumps({**spec, "slippage_rate": slippage_rate}), encoding="utf-8")
    proc = subprocess.run([_nautilus_python(), str(_RUNNER_PATH), "--job", str(job_dir)], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    rec_dir = tmp_path / "stage" / "exec" / "execution_record"
    rec = read_execution_record(rec_dir)
    pos_by_sess = _assert_i6_conservation(rec)
    assert pos_by_sess["2026-01-05"] == {"RB2605.SHFE": 900.0}
    assert pos_by_sess["2026-01-06"] == {"RB2605.SHFE": 900.0}
    assert pos_by_sess["2026-01-07"] == {}
    fills = rec.fills.to_pylist()
    assert len(fills) == 2 and fills[1]["side"] == "SELL" and fills[1]["price"] == 90.0 and fills[1]["timestamp_utc"] == t2
    assert fills[1]["fill_id"].startswith("liq-open-")
    assert not fills[0]["fill_id"].startswith("liq-close-") and not fills[1]["fill_id"].startswith("liq-close-")
    assert rec.fills["price"].to_pylist() == pytest.approx([100.0 * (1.0 + slippage_rate), 90.0])
    assert rec.costs["slippage"].to_pylist() == pytest.approx([900 * 100 * 10 * slippage_rate, 0.0, 0.0])
    with duckdb.connect(str(tmp_path / "stage" / "market.duckdb"), read_only=True) as conn:
        slot = build_cn_futures_slot(
            conn, product_root="RB", start="2026-01-05", end="2026-01-07",
            slot_id=_base[1].slot_id, currency="CNY", view="ETH",
        )
    imp = import_execution_record(
        rec_dir, signal_pack=tmp_path / "stage" / "signal_pack", snapshot_manifest=job_dir / "snapshot",
        market_db=_base[0].db_id,
        data_bindings={"market_dbs": {_base[0].db_id: str(tmp_path / "stage" / "market.duckdb")}}, slot=slot,
        execution_dir=tmp_path / "imp",
        options=ImportVerificationOptions(
            initial_capital=100_000.0, fill_model="bar_open", slippage_rate=slippage_rate,
            allow_close_liquidation=True, target_weight_basis="margin", margin_rates={"RB2605.SHFE": 0.1},
            maintenance_margin_rates={"RB2605.SHFE": 0.08}, weight_tolerance=0.05,
        ),
    )
    assert imp.ok, imp.error


@pytest.mark.parametrize("policy", ["record", "raise"])
def test_b6_liquidation_record_and_raise(tmp_path: Path, _b4_b6_job: Path, policy: str) -> None:
    """B6: 'record' keeps position & appends liquidation_events in memory; 'raise' fails explicitly."""
    exec_dir, job_dir, spec_p, spec = _clone_job(_b4_b6_job, tmp_path)
    spec["liquidation_policy"] = policy
    spec_p.write_text(json.dumps(spec), encoding="utf-8")
    if policy == "raise":
        proc = subprocess.run([_nautilus_python(), str(_RUNNER_PATH), "--job", str(job_dir)], capture_output=True, text=True)
        assert proc.returncode == EXIT_RUNTIME_ERROR and not (exec_dir / "execution_record").exists()
        assert "Maintenance margin breached" in proc.stderr and "RB2605.SHFE" in proc.stderr
    else:
        probe = (
            "import importlib.util, json, pathlib, sys\n"
            "spec = importlib.util.spec_from_file_location('r', sys.argv[1])\n"
            "mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)\n"
            "captured = []\n"
            "orig = mod._SignalTargetStrategy\n"
            "def wrap(*a, **kw):\n"
            "    s = orig(*a, **kw); captured.append(s); return s\n"
            "mod._SignalTargetStrategy = wrap\n"
            "mod._run_job(pathlib.Path(sys.argv[2]))\n"
            "print(json.dumps({'events': len(captured[0].liquidation_events), 'status': captured[0].liquidation_events[0]['status']}))\n"
        )
        proc = subprocess.run([_nautilus_python(), "-c", probe, str(_RUNNER_PATH), str(job_dir)], capture_output=True, text=True)
        assert proc.returncode == 0, proc.stderr
        rec = read_execution_record(exec_dir / "execution_record")
        assert _assert_i6_conservation(rec)["2026-01-05"] == {"RB2605.SHFE": 900.0}
        assert len(rec.fills.to_pylist()) == 1
        # _b4_b6_job has 2 bars both breaching maintenance margin -> 2 'record' events
        assert json.loads(proc.stdout.strip().splitlines()[-1]) == {"events": 2, "status": "record"}


def test_clip_after_close_today_fee(tmp_path: Path, _base: tuple[Any, Any, Path]) -> None:
    import pyarrow as pa, pyarrow.parquet as pq
    day, a, b = "2026-01-05", "RB2605.SHFE", "RB2610.SHFE"
    t0, t1 = _seg_start(_base, day, 0), _seg_start(_base, day, 1)
    job = _stage_custom_job(tmp_path, _base, [_bar(t, c) for t in (t0, t1) for c in (a, b)],
                            [_sig(t0, .5, a), _sig(t0, 0., b), _sig(t1, 0., a), _sig(t1, 1., b)], start_date=day, end_date=day)
    fp = job / "rules" / "fees.parquet"
    tbl = pq.read_table(fp)
    pq.write_table(pa.Table.from_pylist([{**r, "fee_close_today": 10.0} if r["contract_id"] == a else r for r in tbl.to_pylist()], schema=tbl.schema), fp)
    assert subprocess.run([_nautilus_python(), str(_RUNNER_PATH), "--job", str(job)], capture_output=True, text=True).returncode == 0
    rec = read_execution_record(job.parent / "execution_record")
    assert _assert_i6_conservation(rec)[day] == {b: 950.0} and sum(rec.fills["fee"].to_pylist()) == 5000.0


def test_reverse_releases_margin_before_other_entry(tmp_path: Path, _base: tuple[Any, Any, Path]) -> None:
    day, a, b = "2026-01-05", "RB2605.SHFE", "RB2610.SHFE"
    t0, t1 = _seg_start(_base, day, 0), _seg_start(_base, day, 1)
    job = _stage_custom_job(tmp_path, _base, [_bar(t, c) for t in (t0, t1) for c in (a, b)],
                            [_sig(t0, 0., a), _sig(t0, .995, b), _sig(t1, .5, a), _sig(t1, -.5, b)], start_date=day, end_date=day)
    probe = "import json,pathlib,runpy,sys;m=runpy.run_path(sys.argv[1]);o=[];\nclass P(m['_SignalTargetStrategy']):\n def _submit_market(s,c,d,t,*a):o.append([c,d,t]);return super()._submit_market(c,d,t,*a)\nm['_run_job'].__globals__['_SignalTargetStrategy']=P;m['_run_job'](pathlib.Path(sys.argv[2]));print(json.dumps(o))"
    p = subprocess.run([_nautilus_python(), "-c", probe, str(_RUNNER_PATH), str(job)], capture_output=True, text=True, check=True)
    orders = [(c, q) for c, q, ts in json.loads(p.stdout.splitlines()[-1]) if ts == t1.value]
    assert orders[0] == (b, -995) and {c: sum(q for cid, q in orders if c == cid) for c in (a, b)} == {a: 500, b: -1495}


def test_deferred_ioc_without_fill_keeps_pending() -> None:
    probe = "import runpy,sys;from types import SimpleNamespace as NS;m=runpy.run_path(sys.argv[1]);o=[];s=NS(_pending_liquidations={'A'},_pos={'A':500},_liq_attempted_bars=set(),_ctx={'bar_end_by_start':{('A',1):2},'bar_sess':{('A',1):'2026-01-05'}},_check_limit=lambda *a:True,_mtm_equity=lambda *a:100000.,_submit_market=lambda c,q,*a:o.append((c,q)),liquidation_events=[]);m['_SignalTargetStrategy']._retry_deferred_liquidations(s,1,{'A':100.});assert o==[('A',-500)] and s._pos=={'A':500} and s._pending_liquidations=={'A'} and not any(e['status']=='deferred_executed' for e in s.liquidation_events)"
    assert subprocess.run([_nautilus_python(), "-c", probe, str(_RUNNER_PATH)], capture_output=True, text=True).returncode == 0


def test_unfilled_reverse_close_keeps_margin(tmp_path: Path, _base: tuple[Any, Any, Path]) -> None:
    day, a, b = "2026-01-05", "RB2605.SHFE", "RB2610.SHFE"
    t0, t1 = (_seg_start(_base, day, i) for i in (0, 1))
    job = _stage_custom_job(tmp_path, _base, [_bar(t, c) for t in (t0, t1) for c in (a, b)],
                            [_sig(t0, 0., a), _sig(t0, .995, b), _sig(t1, .5, a), _sig(t1, -.5, b)], start_date=day, end_date=day)
    probe = "import json,pathlib,runpy,sys;m=runpy.run_path(sys.argv[1]);o=[]\nclass P(m['_SignalTargetStrategy']):\n def _submit_market(s,c,d,t,*a,**k):\n  o.append((c,d,t))\n  if d==-995 and c=='RB2610.SHFE':return 'unfilled-ioc'\n  return super()._submit_market(c,d,t,*a,**k)\nm['_run_job'].__globals__['_SignalTargetStrategy']=P;m['_run_job'](pathlib.Path(sys.argv[2]));print(json.dumps(o))"
    p = subprocess.run([_nautilus_python(), "-c", probe, str(_RUNNER_PATH), str(job)], capture_output=True, text=True, check=True)
    orders = [(c, q) for c, q, ts in json.loads(p.stdout.splitlines()[-1]) if ts == t1.value]
    assert orders[0] == (b, -995) and sum(q for c, q in orders if c == a) <= 5


def test_close_liquidation_records_unfilled_ioc(tmp_path: Path, _b4_b6_job: Path) -> None:
    out, job, _, _ = _clone_job(_b4_b6_job, tmp_path)
    probe = "import json,pathlib,runpy,sys;m=runpy.run_path(sys.argv[1]);ss=[]\nclass P(m['_SignalTargetStrategy']):\n def __init__(s,*a):super().__init__(*a);ss.append(s)\n def _submit_market(s,c,d,t,se,l=None,g=None,q=None):\n  if q is not None:return 'unfilled-ioc'\n  return super()._submit_market(c,d,t,se,l,g)\nm['_run_job'].__globals__['_SignalTargetStrategy']=P;m['_run_job'](pathlib.Path(sys.argv[2]));print(json.dumps(ss[0].liquidation_events))"
    p = subprocess.run([_nautilus_python(), "-c", probe, str(_RUNNER_PATH), str(job)], capture_output=True, text=True, check=True)
    assert _assert_i6_conservation(read_execution_record(out / "execution_record"))["2026-01-05"] == {"RB2605.SHFE": 900.0}
    events = json.loads(p.stdout.splitlines()[-1])
    assert any(e["maintenance_margin_required"] == 69120 for e in events)
    assert all(e["status"] not in {"liquidated", "deferred_executed"} for e in events)


def test_ioc_cancel_and_partial_liquidation_callbacks() -> None:
    probe = (
        "import runpy,sys;from types import SimpleNamespace as NS;m=runpy.run_path(sys.argv[1]);S=m['_SignalTargetStrategy'];o=[]\n"
        "s=NS(_pos={'RB2610.SHFE':995.},_last_close={},_avg_cost={},_cash_pnl=0.,_total_fees=0.,_pending_meta={'o1':()},_order_remaining={'o1':995.},_pending_liq_info={},_settled_oids=set(),_ctx={'multipliers':{'RB2605.SHFE':10.,'RB2610.SHFE':10.},'margin_rates':{'RB2605.SHFE':.1,'RB2610.SHFE':.1}},config=NS(initial_capital=100000.,insufficient_margin_policy='clip'),margin_clipped_events=[],_mtm_equity=lambda *a:100000.,_submit_market=lambda c,d,*a:o.append((c,d)),_apply_margin_precheck=lambda *a:S._apply_margin_precheck(s,*a),_flush_pending_increases=lambda:S._flush_pending_increases(s),_settle_oid=lambda oid:S._settle_oid(s,oid))\n"
        "s._pending_wave=(1,{'RB2605.SHFE':100.,'RB2610.SHFE':100.},[dict(cid='RB2605.SHFE',cur_lots=0,tgt_lots=500,orig_cur=0,px=100.,mult=10.,lot_size=1,mr=.1,fee_rate=0.,leg_id=None,sg_id=None,sess='d'),dict(cid='RB2610.SHFE',cur_lots=0,tgt_lots=-500,orig_cur=0,px=100.,mult=10.,lot_size=1,mr=.1,fee_rate=0.,leg_id=None,sg_id=None,sess='d',is_reverse=True)],{'o1'})\n"
        "S._on_order_terminal(s,NS(client_order_id='o1'));assert sum(q for c,q in o if c=='RB2605.SHFE')<=5 and not any(c=='RB2610.SHFE' for c,_ in o)"
    )
    assert subprocess.run([_nautilus_python(), "-c", probe, str(_RUNNER_PATH)], capture_output=True, text=True).returncode == 0


def _bar_missing_open(ts: pd.Timestamp, cid: str, close_px: float) -> tuple[Any, ...]:
    return (cid, ts, "1h", float("nan"), close_px, close_px, close_px, 200.0)


def _run_job_capture_strategy(job_dir: Path) -> tuple[subprocess.CompletedProcess[str], dict[str, Any] | None]:
    probe = (
        "import importlib.util, json, pathlib, sys\n"
        "spec = importlib.util.spec_from_file_location('r', sys.argv[1])\n"
        "mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)\n"
        "captured = []\n"
        "orig = mod._SignalTargetStrategy\n"
        "def wrap(*a, **kw):\n"
        "    s = orig(*a, **kw); captured.append(s); return s\n"
        "mod._SignalTargetStrategy = wrap\n"
        "mod._run_job(pathlib.Path(sys.argv[2]))\n"
        "st = captured[0]\n"
        "print(json.dumps({\n"
        "    'missing_count': st.missing_execution_bar_count,\n"
        "    'missing_events': st.missing_execution_bar_events,\n"
        "    'fallback_count': st.roll_close_fallback_count,\n"
        "    'pending_rolls': st.pending_rolls,\n"
        "}))\n"
    )
    proc = subprocess.run([_nautilus_python(), "-c", probe, str(_RUNNER_PATH), str(job_dir)], capture_output=True, text=True)
    if proc.returncode != 0:
        return proc, None
    return proc, json.loads(proc.stdout.strip().splitlines()[-1])


def test_b7_roll_closes_omitted_old_leg_with_open_bar(tmp_path: Path, _base: tuple[Any, Any, Path]) -> None:
    """B7/B10 (I6): old leg held 5 lots is closed to 0 when day-2 signal contains only new leg."""
    d1, d2, a, b = "2026-01-05", "2026-01-06", "RB2605.SHFE", "RB2610.SHFE"
    t0, t1 = _seg_start(_base, d1, 0), _seg_start(_base, d2, 0)
    t0_end = pd.Timestamp(_base[1].calendar.bar_grid("1h", d1, d1, view="ETH", bucket_strategy="segment_anchored")["timestamp_utc"].iloc[-1]).tz_convert("UTC")
    job_dir = _stage_custom_job(
        tmp_path, _base,
        [_bar(t0, a, 100.0, 100.0), _bar(t0_end, a, 100.0, 100.0), _bar(t1, a, 100.0, 100.0), _bar(t1, b, 100.0, 100.0)],
        [_sig(t0, 0.005, a, sess=d1), _sig(t1, 0.005, b, sess=d2)],
        start_date=d1, end_date=d2,
    )
    proc = subprocess.run([_nautilus_python(), str(_RUNNER_PATH), "--job", str(job_dir)], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    rec = read_execution_record(job_dir.parent / "execution_record")
    log = json.loads((job_dir / "runner.log").read_text(encoding="utf-8"))
    pos = _assert_i6_conservation(rec)
    assert pos[d1] == {a: 5.0} and pos[d2] == {b: 5.0}, (
        f"pos={pos}, fills={rec.fills.to_pylist()}, rejected={log['rejected_orders']}"
    )
    fills = [(f["instrument_id"], f["side"], float(f["qty"]), float(f["price"])) for f in rec.fills.to_pylist()]
    assert fills == [(a, "BUY", 5.0, 100.0), (a, "SELL", 5.0, 100.0), (b, "BUY", 5.0, 100.0)]


@pytest.mark.parametrize("policy", ["raise", "last_close"])
def test_b8_roll_missing_open_bar_raise_and_last_close(
    tmp_path: Path, _base: tuple[Any, Any, Path], policy: str
) -> None:
    """B8/B10 (I6): omitted old leg missing day-2 open bar raises or closes at prior valid close."""
    d1, d2, a, b = "2026-01-05", "2026-01-06", "RB2605.SHFE", "RB2610.SHFE"
    t0, t1 = _seg_start(_base, d1, 0), _seg_start(_base, d2, 0)
    t0_end = pd.Timestamp(_base[1].calendar.bar_grid("1h", d1, d1, view="ETH", bucket_strategy="segment_anchored")["timestamp_utc"].iloc[-1]).tz_convert("UTC")
    job_dir = _stage_custom_job(
        tmp_path, _base,
        [_bar(t0, a, 100.0, 101.0), _bar(t0_end, a, 101.0, 101.0), _bar_missing_open(t1, a, 102.0), _bar(t1, b, 100.0, 100.0)],
        [_sig(t0, 0.005, a, sess=d1), _sig(t1, 0.005, b, sess=d2)],
        start_date=d1, end_date=d2,
    )
    spec_p = job_dir / "run_spec.json"
    spec = json.loads(spec_p.read_text(encoding="utf-8"))
    spec["roll_close_fallback_policy"] = policy
    spec_p.write_text(json.dumps(spec), encoding="utf-8")
    out_dir = job_dir.parent / "execution_record"
    if policy == "raise":
        proc = subprocess.run([_nautilus_python(), str(_RUNNER_PATH), "--job", str(job_dir)], capture_output=True, text=True)
        assert proc.returncode == EXIT_RUNTIME_ERROR and not out_dir.exists()
        assert a in proc.stderr and "roll exit" in proc.stderr
        return
    proc, info = _run_job_capture_strategy(job_dir)
    assert proc.returncode == 0 and info is not None, proc.stderr
    rec = read_execution_record(out_dir)
    log = json.loads((job_dir / "runner.log").read_text(encoding="utf-8"))
    pos = _assert_i6_conservation(rec)
    assert pos[d1] == {a: 5.0} and pos[d2] == {b: 5.0}, (
        f"pos={pos}, fills={rec.fills.to_pylist()}, rejected={log['rejected_orders']}, info={info}"
    )
    fills = [(f["instrument_id"], f["side"], float(f["qty"]), float(f["price"])) for f in rec.fills.to_pylist()]
    assert fills == [(a, "BUY", 5.0, 100.0), (a, "SELL", 5.0, 101.0), (b, "BUY", 5.0, 100.0)]
    assert info["fallback_count"] == 1 and len(info["pending_rolls"]) == 1
    ev = info["pending_rolls"][0]
    assert ev["from_contract"] == a and ev["close_price_fallback"] is True
    assert ev["close_price"] == 101.0 and ev["status"] == "closed"


@pytest.mark.parametrize("policy", ["raise", "hold"])
def test_b9_missing_open_bar_on_target_change(
    tmp_path: Path, _base: tuple[Any, Any, Path], policy: str
) -> None:
    """B9/B10 (I6): target-changing contract missing open bar raises or holds with recorded event."""
    d1, d2, a = "2026-01-05", "2026-01-06", "RB2605.SHFE"
    t0, t1 = _seg_start(_base, d1, 0), _seg_start(_base, d2, 0)
    job_dir = _stage_custom_job(
        tmp_path, _base,
        [_bar(t0, a, 100.0, 100.0), _bar_missing_open(t1, a, 102.0)],
        [_sig(t0, 0.005, a, sess=d1), _sig(t1, 0.010, a, sess=d2)],
        start_date=d1, end_date=d2,
    )
    spec_p = job_dir / "run_spec.json"
    spec = json.loads(spec_p.read_text(encoding="utf-8"))
    spec["missing_execution_bar_policy"] = policy
    spec_p.write_text(json.dumps(spec), encoding="utf-8")
    out_dir = job_dir.parent / "execution_record"
    if policy == "raise":
        proc = subprocess.run([_nautilus_python(), str(_RUNNER_PATH), "--job", str(job_dir)], capture_output=True, text=True)
        assert proc.returncode == EXIT_RUNTIME_ERROR and not out_dir.exists()
        assert a in proc.stderr and str(t1.value) in proc.stderr
        return
    proc, info = _run_job_capture_strategy(job_dir)
    assert proc.returncode == 0 and info is not None, proc.stderr
    rec = read_execution_record(out_dir)
    pos = _assert_i6_conservation(rec)
    assert pos[d1] == {a: 5.0} and pos[d2] == {a: 5.0}
    assert len(rec.fills.to_pylist()) == 1
    assert info["missing_count"] == 1 and info["missing_events"][0]["contract_id"] == a
    assert info["missing_events"][0]["timestamp_ns"] == t1.value


@pytest.mark.parametrize("gap_px,expected_b_lots", [(100.0, 5.0), (150.0, 3.0)])
def test_b11_roll_gap_invariance_i3(
    tmp_path: Path, _base: tuple[Any, Any, Path], gap_px: float, expected_b_lots: float
) -> None:
    """B11/B10 (I3): roll-gap +50% yields exact PnL [0, 50] and equity [100000, 100050] without pulse."""
    d1, d2, a, b = "2026-01-05", "2026-01-06", "RB2605.SHFE", "RB2610.SHFE"
    t0, t1 = _seg_start(_base, d1, 0), _seg_start(_base, d2, 0)
    t0_end = pd.Timestamp(_base[1].calendar.bar_grid("1h", d1, d1, view="ETH", bucket_strategy="segment_anchored")["timestamp_utc"].iloc[-1]).tz_convert("UTC")
    job_dir = _stage_custom_job(
        tmp_path, _base,
        [_bar(t0, a, 100.0, 100.0), _bar(t0_end, a, 100.0, 100.0), _bar(t1, a, 101.0, 101.0), _bar(t1, b, gap_px, gap_px)],
        [_sig(t0, 0.005, a, sess=d1), _sig(t1, 0.005, b, sess=d2)],
        start_date=d1, end_date=d2, limit_pct=0.6,
    )
    proc = subprocess.run([_nautilus_python(), str(_RUNNER_PATH), "--job", str(job_dir)], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    rec = read_execution_record(job_dir.parent / "execution_record")
    assert _assert_i6_conservation(rec)[d2] == {b: expected_b_lots}
    eq = rec.equity.to_pylist()
    assert [r["pnl"] for r in eq] == pytest.approx([0.0, 50.0], abs=1e-9)
    assert [r["equity"] for r in eq] == pytest.approx([100_000.0, 100_050.0], abs=1e-9)


@pytest.mark.parametrize("case", ["last_trade", "locked_without_row"])
def test_fallback_uses_valid_close_and_session_limit(tmp_path: Path, _base: tuple[Any, Any, Path], case: str) -> None:
    """B8 (I6): fallback uses last valid close (ignoring NaN-close open) and respects session limits."""
    d1, d2, a, b = "2026-01-05", "2026-01-06", "RB2605.SHFE", "RB2610.SHFE"
    t0, end1, t1, t2, end2 = map(pd.Timestamp, [
        "2026-01-05 01:00Z", "2026-01-05 06:30Z", "2026-01-05 13:00Z", "2026-01-06 01:00Z", "2026-01-06 06:30Z",
    ])
    bars = [_bar(t0, a), _bar(end1, a), _bar(t2, b), _bar(end2, b)]
    if case == "last_trade":
        bars += [(a, t1, "1h", 104., 104., 104., float("nan"), 200.),
                 (a, t2, "1h", float("nan"), 104., 100., 104., 200.), _bar(end2, a, 104, 104)]
    else:
        bars += [_bar(t1, a, 95, 95), _bar(end2, a, 95, 95)]
    job = _stage_custom_job(tmp_path, _base, bars, [_sig(t0, .005, a, d1), _sig(t2, .005, b, d2)],
                            start_date=d1, end_date=d2)
    spec = job / "run_spec.json"
    spec.write_text(json.dumps({**json.loads(spec.read_text()), "roll_close_fallback_policy": "last_close"}))
    proc, info = _run_job_capture_strategy(job)
    assert proc.returncode == 0 and info is not None, proc.stderr
    rec = read_execution_record(job.parent / "execution_record")
    exits = [f["price"] for f in rec.fills.to_pylist() if f["instrument_id"] == a and f["side"] == "SELL"]
    assert exits == ([100.] if case == "last_trade" else [])
    assert _assert_i6_conservation(rec)[d2] == ({b: 5.} if case == "last_trade" else {a: 5.})
    assert info["pending_rolls"][0]["status"] == ("closed" if case == "last_trade" else "deferred")


@pytest.mark.parametrize(
    "old_tw,mode",
    [(None, "partial"), (0.0, "partial"), (0.001, "partial"), (None, "limit"), (0.0, "limit"), (0.001, "limit")],
)
def test_partial_ioc_roll_blocks_replacement(old_tw: float | None, mode: str) -> None:
    """(I6): partial IOC or limit reject on omitted/0/rounded-0 old leg blocks same-root only."""
    probe = """
import runpy, sys
from types import SimpleNamespace as N
m = runpy.run_path(sys.argv[1]); a, b, c = "RB2605.SHFE", "RB2610.SHFE", "CU2605.SHFE"; submitted = []
tw, mode = (None if sys.argv[2] == "None" else float(sys.argv[2])), sys.argv[3]
num = lambda x: N(as_double=lambda: x)
class Probe(m["_SignalTargetStrategy"]):
    @property
    def order_factory(self): return N(market=lambda iid, *args: N(client_order_id=f"o-{iid}"))
    def submit_order(self, order):
        submitted.append(order.client_order_id)
        if order.client_order_id == f"o-{a}":
            self.on_order_filled(N(client_order_id=order.client_order_id, instrument_id=a, last_qty=num(2.), last_px=num(100.), commission=None, order_side=m["ne"].OrderSide.SELL, trade_id="t1"))
            self.on_order_canceled(N(client_order_id=order.client_order_id))
px_a, lim_a = (95., (105., 95.)) if mode == "limit" else (100., (110., 90.))
sigs = {b:(0.05,None,None), c:(0.05,None,None), **({a:(tw,None,None)} if tw is not None else {})}
ctx = dict(c2id={a:a,b:b,c:c}, id2c={a:a,b:b,c:c}, multipliers={a:10.,b:10.,c:10.}, margin_rates={a:.1,b:.1,c:.1}, maintenance_margin_rates={a:.08,b:.08,c:.08}, lot_sizes={a:1,b:1,c:1}, fee_rules={a:{"fee_mode":"per_lot","fee_open":0.,"product_root":"RB"},b:{"fee_mode":"per_lot","fee_open":0.,"product_root":"RB"},c:{"fee_mode":"per_lot","fee_open":0.,"product_root":"CU"}}, offset_state={}, bar_sess={(a,1):"d",(b,1):"d",(c,1):"d"}, price_limits={(a,1):lim_a,(b,1):(110.,90.),(c,1):(110.,90.)}, signals={1:sigs})
s = Probe(m["_SignalTargetConfig"](initial_capital=100000.), ctx)
s._pos[a], s._avg_cost[a], s._last_close[a] = 5., 100., 100.
s._rebalance(1, {a:px_a, b:100., c:100.}, set())
assert f"o-{b}" not in submitted and f"o-{c}" in submitted and s.pending_rolls[0]["status"] == "deferred"
assert [(f["qty"], f["price"]) for f in s.fills] == ([] if mode == "limit" else [(2.0, 100.0)])
assert s._pos[a] == (5.0 if mode == "limit" else 3.0)
"""
    subprocess.run([_nautilus_python(), "-c", probe, str(_RUNNER_PATH), str(old_tw), mode], check=True)


@pytest.fixture(scope="module")
def _close_batch_import_env(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[dict[str, Any], Path, Path, str, str]:
    """Minimal synthetic snapshot + ExecutionRecord fixture (XSHG calendar avoids ~265ms SHFE_RB build) for I1/I6 checks."""
    import pyarrow as pa
    from types import SimpleNamespace
    from factor_synthesis.strategy_bundle import BundleArtifactRef, StrategyBundle, StrategyFactorSpec, sha256_file, write_strategy_bundle
    from utils.contracts.execution_record import BackendId, TABLE_SCHEMAS, write_execution_record
    from utils.market_db import MarketDbProfile
    from utils.session_calendar import SessionCalendar
    from utils.slots import ExecutionProfile
    from utils.time_axis import BarSchedule, Frequency

    root = tmp_path_factory.mktemp("close_batch_imp")
    d1, d2, a, b = "2026-01-05", "2026-01-06", "RB2605.SHFE", "RB2610.SHFE"
    prof = MarketDbProfile(
        schema_version=1, db_id="cn_fut_cb", market_domain="cn_futures", allowed_slot_providers=("duckdb_table",),
        asset_classes=("futures",), exchanges=("SHFE",), exchange_aliases={}, timezone="Asia/Shanghai",
        calendar_id="XSHG", calendar_source="exchange_schedule", calendar_coverage=f"{d1}..{d2}",
        instrument_id_pattern=r"^[A-Za-z]+\d{4}\.SHFE$", currency="CNY", frequencies=("1h",), session_views=("ETH",),
        default_execution_profile="cn_futures_sim", market_rules={"st_filter": False, "price_limit": False, "t_plus": 0},
        created_at_utc="2026-01-05T00:00:00Z",
    )
    cal = SessionCalendar("XSHG", d1, d2)
    slot = SimpleNamespace(slot_id="cn_futures_rb", slot_config_hash="a" * 64, adjustment_policy="none", calendar=cal, bar_feed=SimpleNamespace(view="ETH", frequency=None), market_db_profile=prof)
    sched = BarSchedule(cal, Frequency.parse("1h"), view="ETH", bucket_strategy="segment_anchored")
    g1, g2 = sched.for_session(d1), sched.for_session(d2)
    t0, t1, t2, t3 = (pd.Timestamp(x).tz_convert("UTC") for x in (g1["start_utc"].iloc[0], g2["start_utc"].iloc[0], g2["start_utc"].iloc[2], g2["start_utc"].iloc[3]))
    eq_t1, eq_t2 = pd.Timestamp(g1["end_utc"].iloc[-1]).tz_convert("UTC"), pd.Timestamp(g2["end_utc"].iloc[-1]).tz_convert("UTC")
    db_path = root / "market.duckdb"
    init_market_db(db_path, prof)
    # Post-exit future close (999.0 at t3 > t2) enforces I1 causal cutoff (b.end_ns <= ts_ns).
    bars = [_bar(t0, a, 100.0, 100.0), _bar(t1, a, 101.0, 101.0), _bar(t1, b, 80.0, 80.0), _bar(t3, a, 999.0, 999.0)]
    with duckdb.connect(str(db_path)) as conn:
        conn.execute("CREATE TABLE market_bars (instrument_id VARCHAR, timestamp_utc TIMESTAMPTZ, frequency VARCHAR, open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, volume DOUBLE)")
        conn.executemany("INSERT INTO market_bars VALUES (?, ?, ?, ?, ?, ?, ?, ?)", bars)
        conn.execute("CREATE TABLE instrument_metadata AS SELECT DISTINCT instrument_id, 'SHFE' AS exchange, 'futures' AS asset_class, 'Asia/Shanghai' AS timezone, 'XSHG' AS calendar_id, NULL::VARCHAR AS rth_reference_calendar, 'RB' AS product_root, 10.0 AS point_value, CASE WHEN instrument_id = 'RB2605.SHFE' THEN '2026-05' ELSE '2026-10' END AS contract_expiry, contract_expiry AS contract_month, 'none' AS price_adjustment, NULL::VARCHAR AS custom_sessions FROM market_bars")
        register_entry(conn, CatalogEntry("1h", "market_bars", calendar_hash=cal.calendar_hash))
    bdir, src, pack_dir = root / "bundle", root / "src", root / "signal_pack"
    src.mkdir()
    mf, rf, nf, ef = src / "w.json", src / "r.csv", src / "n.csv", src / "e.json"
    mf.write_text('{"index":{"models":[{"train_end":"2026-01-05","weights":{"f1":1.0},"feature_names":["f1"]}]},"metadata":{"method":"weighted_sum"}}\n', encoding="utf-8")
    rf.write_text("date,net_return\n2026-01-05,0.0\n", encoding="utf-8")
    nf.write_text("date,nav\n2026-01-05,1.0\n", encoding="utf-8")
    ef.write_text(json.dumps({"schema_version": "execution_result.v1", "command": "factor-synthesis", "run_id": "r1", "execution_id": "e1", "config_sha256": "b" * 64, "execution": {"expected": 1, "completed": 1, "failed": 0, "errors": [], "status": "succeeded"}, "metrics": {}, "artifacts": []}), encoding="utf-8")
    ep = ExecutionProfile("close", "close", 0, 0, "decimal", "endpoints_only", "cross_session", True, 1.0, 0.0, 0.5, None)
    bundle = StrategyBundle(
        strategy_id="rb_cb", slot_id=slot.slot_id, slot_config_hash="1" * 64, calendar_hash=cal.calendar_hash, slot_data_fingerprint={"snapshot": slot.slot_id}, frequency="1h",
        factors=(StrategyFactorSpec("f1", "3" * 64, "1h", "zscore", (), "factors.f1"),), synthesis_method="weighted_sum",
        model_artifacts=(BundleArtifactRef("models/w.json", sha256_file(mf), "model_bundle", mf.stat().st_size),), preprocessing_params={"preprocess": {"f1": "zscore"}},
        random_seed=42, rebalance_config={"rebalance_freq": "daily", "selection_mode": "top_k", "top_k": 1}, execution_profile=dataclasses.asdict(ep), universe_filter={"use_dynamic_pools": False},
        allow_short=True, benchmark_instrument=None, performance_summary={"annual_return": 0.1, "sharpe_ratio": 1.0, "max_drawdown": -0.05, "annual_turnover": 1.0},
        backtest_returns=BundleArtifactRef("backtest/r.csv", sha256_file(rf), "backtest_returns", rf.stat().st_size), backtest_nav=BundleArtifactRef("backtest/n.csv", sha256_file(nf), "backtest_nav", nf.stat().st_size),
        execution_result_ref="provenance/e.json", execution_result_sha256=sha256_file(ef),
    )
    write_strategy_bundle(bundle, bdir, source_files={"models/w.json": mf, "backtest/r.csv": rf, "backtest/n.csv": nf, "provenance/e.json": ef})
    SignalExportTarget().export(bdir, pack_dir, target_positions=pd.DataFrame([_sig(t0, 0.05, a, d1), _sig(t2, 0.0, b, d2)]), market_db=db_path, slot=slot)
    bindings = {"market_dbs": {prof.db_id: str(db_path)}}
    snap = export_backtest_snapshot(pack_dir, root / "snapshot", slot=slot, market_db=prof.db_id, data_bindings=bindings, start_date=d1, end_date=d2)
    bundle_hash, sig_sha = snap.manifest.pit_metadata["signal_bundle_hash"], sha256_file(pack_dir / "target_positions.parquet")

    def _stage_rec(name: str, exit_px: float) -> Path:
        pnl_d2 = 5.0 * (101.0 - 100.0) * 10.0 - 5.0 * (101.0 - exit_px) * 10.0
        fills = pa.Table.from_pylist([{"fill_id": "f1", "timestamp_utc": t0, "instrument_id": a, "side": "BUY", "qty": 5.0, "price": 100.0, "multiplier": 10.0, "fee": 0.0, "leg_id": None, "spread_group_id": None}, {"fill_id": "f2", "timestamp_utc": t2, "instrument_id": a, "side": "SELL", "qty": 5.0, "price": exit_px, "multiplier": 10.0, "fee": 0.0, "leg_id": None, "spread_group_id": None}], schema=TABLE_SCHEMAS["fills"])
        pos = pa.Table.from_pylist([{"session_date": d1, "instrument_id": a, "qty": 5.0}, {"session_date": d2, "instrument_id": a, "qty": 0.0}], schema=TABLE_SCHEMAS["daily_positions"])
        eq = pa.table({"timestamp_utc": [eq_t1, eq_t2], "session_date": [d1, d2], "equity": [100_000.0, 100_000.0 + pnl_d2], "pnl": [0.0, pnl_d2]}, schema=TABLE_SCHEMAS["equity"])
        costs = pa.table({"session_date": [d1, d2], "commission": [0.0, 0.0], "slippage": [0.0, 0.0], "other": [0.0, 0.0]}, schema=TABLE_SCHEMAS["costs"])
        return write_execution_record(root / name, fills=fills, daily_positions=pos, equity=eq, costs=costs, bundle_hash=bundle_hash, signal_file_sha256=sig_sha, snapshot_manifest_sha256=snap.manifest_sha256, backend_id=BackendId.NAUTILUS, backend_version="1.231.0", backend_config_sha256="b" * 64)

    imp_kw = dict(signal_pack=pack_dir, snapshot_manifest=snap, data_bindings=bindings, slot=slot)
    return imp_kw, _stage_rec("rec_ok", 101.0), _stage_rec("rec_bad", 100.0), a, d2


def test_close_batch_updates_last_close_before_openless_signal_fast(
    tmp_path: Path, _close_batch_import_env: tuple[dict[str, Any], Path, Path, str, str]
) -> None:
    """(I1/I6): multi-tick close batch gates openless drain and validates via public importer."""
    from tools.backtest_backends.importer import ImportCheckId, import_execution_record

    probe = """
import json, runpy, sys
from types import SimpleNamespace as N
m = runpy.run_path(sys.argv[1]); a = "RB2605.SHFE"; b = "RB2610.SHFE"; num = lambda x: N(as_double=lambda: x)
class Probe(m["_SignalTargetStrategy"]):
    @property
    def order_factory(self): return N(market=lambda iid, *args: N(client_order_id="o1"))
    def submit_order(self, order):
        self.on_order_filled(N(client_order_id="o1", instrument_id=a, last_qty=num(5.), last_px=num(100.), commission=None, order_side=m["ne"].OrderSide.SELL, trade_id="t1"))
ctx = dict(c2id={a:a}, id2c={a:a}, multipliers={a:10.}, margin_rates={a:.1}, maintenance_margin_rates={a:.08}, lot_sizes={a:1}, fee_rules={a:{"fee_mode":"per_lot","fee_open":0.,"product_root":"RB"}}, offset_state={}, close_counts={2:1}, open_counts={}, bar_sess={(a,1):"d1",(a,2):"d2"}, close_sess={(a,2):"d2"}, ts_sess={2:"d2"}, price_limits={}, signals={2:{b:(0.,None,None)}})
s = Probe(m["_SignalTargetConfig"](initial_capital=100000., roll_close_fallback_policy="last_close"), ctx)
s._pos[a], s._avg_cost[a], s._last_close[a] = 5., 100., 100.
s._ctx["id2c"][b] = b
s._ctx["close_counts"][2] = 2
s._handle_close_tick(N(instrument_id=b, ts_event=2, price=num(80.)))
assert s.fills == [] and s._pos == {a: 5.}
s._handle_close_tick(N(instrument_id=a, ts_event=2, price=num(101.)))
assert [(f["qty"], f["price"]) for f in s.fills] == [(5., 101.)]
assert s._pos == {} and s.pending_rolls[0]["status"] == "closed"
print(json.dumps([(f["qty"], f["price"]) for f in s.fills] + [s.pending_rolls[0]["status"], s._pos]))
"""
    out = subprocess.run([_nautilus_python(), "-c", probe, str(_RUNNER_PATH)], capture_output=True, text=True, check=True)
    assert json.loads(out.stdout.strip()) == [[5.0, 101.0], "closed", {}]

    imp_kw, rec_ok, rec_bad, a, d2 = _close_batch_import_env
    res_no_fb = import_execution_record(
        rec_ok, **imp_kw, execution_dir=tmp_path / "imp_no_fb",
        options=ImportVerificationOptions(initial_capital=100_000.0, allow_roll_close_fallback=False),
    )
    assert not res_no_fb.ok and res_no_fb.failed_check_id == ImportCheckId.FILL_OUTSIDE_BAR_RANGE.value
    res_ok = import_execution_record(
        rec_ok, **imp_kw, execution_dir=tmp_path / "imp_ok",
        options=ImportVerificationOptions(initial_capital=100_000.0, allow_roll_close_fallback=True),
    )
    assert res_ok.ok and res_ok.record is not None, res_ok.error
    exit_fills = [f for f in res_ok.record.fills.to_pylist() if f["instrument_id"] == a and f["side"] == "SELL"]
    assert [(f["price"], f["qty"]) for f in exit_fills] == [(101.0, 5.0)]
    assert [r["qty"] for r in res_ok.record.daily_positions.to_pylist() if r["session_date"] == d2] == [0.0]

    res_bad = import_execution_record(
        rec_bad, **imp_kw, execution_dir=tmp_path / "imp_bad",
        options=ImportVerificationOptions(initial_capital=100_000.0, allow_roll_close_fallback=True),
    )
    assert not res_bad.ok and res_bad.failed_check_id == ImportCheckId.FILL_OUTSIDE_BAR_RANGE.value


@pytest.mark.parametrize("qty", [0, 400])
def test_liquidation_ioc_callbacks(qty: int) -> None:
    probe = """
import runpy, sys
from types import SimpleNamespace as N
m = runpy.run_path(sys.argv[1]); qty = int(sys.argv[2]); c = "RB2605.SHFE"
def number(x): return N(as_double=lambda: x)
class Probe(m["_SignalTargetStrategy"]):
    @property
    def order_factory(self): return N(market=lambda *args: N(client_order_id="ioc"))
    def submit_order(self, order):
        if qty == 0: self.on_order_denied(N(client_order_id=order.client_order_id))
ctx = dict(c2id={c:c}, id2c={c:c}, multipliers={c:10.}, maintenance_margin_rates={c:.08}, offset_state={}, close_counts={2:1}, close_sess={(c,2):"d"}, bar_start_by_end={(c,2):1}, price_limits={(c,1):(110.,90.)})
s = Probe(m["_SignalTargetConfig"](initial_capital=100000.), ctx)
s._pos[c], s._avg_cost[c] = 900., 100.
s._handle_close_tick(N(instrument_id=c, ts_event=2, price=number(96.)))
if qty:
    s.on_order_filled(N(client_order_id="ioc", instrument_id=c, last_qty=number(qty), last_px=number(96.), commission=None, order_side=m["ne"].OrderSide.SELL, trade_id="fill"))
    s.on_order_canceled(N(client_order_id="ioc"))
e, = s.liquidation_events
assert e["status"] == ("partial" if qty else "deferred") and e["filled_lots"] == ({c:qty} if qty else {})
assert e["remaining_lots"] == {c:900-qty} and s._pos[c] == 900-sum(f["qty"] for f in s.fills)
assert c in s._pending_liquidations and not s._pending_liq_info
"""
    subprocess.run([_nautilus_python(), "-c", probe, str(_RUNNER_PATH), str(qty)], check=True)


def test_diagnostics_lot_floored_to_zero_and_symlink_guard(tmp_path: Path) -> None:
    """count non-zero targets floored to 0 lots (not hold checks/zeros) and reject symlink sidecar."""
    probe = """
import pathlib, runpy, sys
from types import SimpleNamespace as N
m = runpy.run_path(sys.argv[1]); c = "RB2605.SHFE"
ctx = dict(c2id={c:c}, id2c={c:c}, multipliers={c:10.}, margin_rates={c:.1}, lot_sizes={c:3},
           fee_rules={c:{"fee_open":0.,"fee_mode":"notional_rate","product_root":"RB"}},
           bar_sess={(c,1):"d"}, price_limits={(c,1):(200.,50.)}, signals={1:{c:(0.001,None,None)}})
s = m["_SignalTargetStrategy"](m["_SignalTargetConfig"](initial_capital=100000., target_weight_basis="notional"), ctx)
assert s._target_lots_for(c, 0.001, 100., 100000., count_floored=False) == 0 and s.lot_floored_to_zero_events == 0
assert s._target_lots_for(c, 0.0, 100., 100000., count_floored=True) == 0 and s.lot_floored_to_zero_events == 0
s._rebalance(1, {c: 100.}, set())
assert s.lot_floored_to_zero_events == 1
tmp = pathlib.Path(sys.argv[2])
out_dir = tmp / "execution_record"; out_dir.mkdir()
(tmp / "diagnostics.json").symlink_to(tmp / "target.json")
try:
    m["_validate_diagnostics_path"](out_dir)
except m["_ConfigError"]:
    pass
else:
    raise AssertionError("expected symlinked diagnostics.json to raise _ConfigError")
"""
    subprocess.run([_nautilus_python(), "-c", probe, str(_RUNNER_PATH), str(tmp_path)], check=True)


def _stage_light_roll_job(
    root: Path,
    days: tuple[str, ...],
    rows_fn: Any,
    *,
    limit_pct: float = 0.05,
    initial_capital: float = 100_000.0,
    margin_rate: float = 0.1,
    maintenance_margin_rate: float | None = None,
    leverage: float = 1.0,
    initial_prev_close: dict[str, float] | None = None,
) -> Path:
    """Lightweight Nautilus job staging using XSHG calendar (no _base or SHFE_RB build)."""
    import hashlib
    from types import SimpleNamespace
    from factor_synthesis.strategy_bundle import BundleArtifactRef, StrategyBundle, StrategyFactorSpec, sha256_file, write_strategy_bundle
    from utils.market_db import MarketDbProfile
    from utils.session_calendar import SessionCalendar
    from utils.slots import ExecutionProfile
    from utils.slots.contracts import InstrumentSpec
    from utils.time_axis import BarSchedule, Frequency

    start_date, end_date = days[0], days[-1]
    cal = SessionCalendar("XSHG", start_date, end_date)
    bar_rows, signal_rows = rows_fn(BarSchedule(cal, Frequency.parse("1h"), view="ETH", bucket_strategy="segment_anchored"))
    prof = MarketDbProfile(
        schema_version=1, db_id="cn_fut_light", market_domain="cn_futures", allowed_slot_providers=("duckdb_table",),
        asset_classes=("futures",), exchanges=("SHFE",), exchange_aliases={}, timezone="Asia/Shanghai",
        calendar_id="XSHG", calendar_source="exchange_schedule", calendar_coverage=f"{start_date}..{end_date}",
        instrument_id_pattern=r"^[A-Za-z]+\d{4}\.SHFE$", currency="CNY", frequencies=("1h",), session_views=("ETH",),
        default_execution_profile="cn_futures_sim", market_rules={"st_filter": False, "price_limit": False, "t_plus": 0},
        created_at_utc="2026-01-05T00:00:00Z",
    )
    universe = SimpleNamespace(instrument_spec=lambda cid: InstrumentSpec(cid, "futures", "CNY", lot_size=1, contract_multiplier=10.0))
    slot = SimpleNamespace(slot_id="cn_futures_rb", slot_config_hash="a" * 64, adjustment_policy="none", calendar=cal, universe=universe, bar_feed=SimpleNamespace(view="ETH", frequency=None), market_db_profile=prof)
    cids = sorted({str(r[0]) for r in bar_rows} | {str(r["instrument_id"]) for r in signal_rows})
    db_path = root / "market.duckdb"
    init_market_db(db_path, prof)
    with duckdb.connect(str(db_path)) as conn:
        conn.execute("CREATE TABLE market_bars (instrument_id VARCHAR, timestamp_utc TIMESTAMPTZ, frequency VARCHAR, open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, volume DOUBLE)")
        conn.executemany("INSERT INTO market_bars VALUES (?, ?, ?, ?, ?, ?, ?, ?)", bar_rows)
        conn.execute("CREATE TABLE instrument_metadata AS SELECT DISTINCT instrument_id, 'SHFE' AS exchange, 'futures' AS asset_class, 'Asia/Shanghai' AS timezone, 'XSHG' AS calendar_id, NULL::VARCHAR AS rth_reference_calendar, regexp_extract(instrument_id, '^([A-Za-z]+)', 1) AS product_root, 10.0 AS point_value, '20' || regexp_extract(instrument_id, '([0-9]{2})([0-9]{2})', 1) || '-' || regexp_extract(instrument_id, '([0-9]{2})([0-9]{2})', 2) AS contract_expiry, contract_expiry AS contract_month, 'none' AS price_adjustment, NULL::VARCHAR AS custom_sessions FROM market_bars")
        register_entry(conn, CatalogEntry("1h", "market_bars", calendar_hash=cal.calendar_hash))
        specs = load_contract_specs(cids, conn=conn, slot=slot)
    bdir, src, pack_dir = root / "bundle", root / "src", root / "signal_pack"
    src.mkdir()
    mf, rf, nf, ef = src / "w.json", src / "r.csv", src / "n.csv", src / "e.json"
    mf.write_text('{"index":{"models":[{"train_end":"2026-01-05","weights":{"f1":1.0},"feature_names":["f1"]}]},"metadata":{"method":"weighted_sum"}}\n', encoding="utf-8")
    rf.write_text("date,net_return\n2026-01-05,0.0\n", encoding="utf-8")
    nf.write_text("date,nav\n2026-01-05,1.0\n", encoding="utf-8")
    ef.write_text(json.dumps({"schema_version": "execution_result.v1", "command": "factor-synthesis", "run_id": "r1", "execution_id": "e1", "config_sha256": "b" * 64, "execution": {"expected": 1, "completed": 1, "failed": 0, "errors": [], "status": "succeeded"}, "metrics": {}, "artifacts": []}), encoding="utf-8")
    ep = ExecutionProfile("close", "close", 0, 0, "decimal", "endpoints_only", "cross_session", True, 1.0, 0.0, 0.5, None)
    bundle = StrategyBundle(
        strategy_id="rb_light", slot_id=slot.slot_id, slot_config_hash="1" * 64, calendar_hash=cal.calendar_hash, slot_data_fingerprint={"snapshot": slot.slot_id}, frequency="1h",
        factors=(StrategyFactorSpec("f1", "3" * 64, "1h", "zscore", (), "factors.f1"),), synthesis_method="weighted_sum",
        model_artifacts=(BundleArtifactRef("models/w.json", sha256_file(mf), "model_bundle", mf.stat().st_size),), preprocessing_params={"preprocess": {"f1": "zscore"}},
        random_seed=42, rebalance_config={"rebalance_freq": "daily", "selection_mode": "top_k", "top_k": 1}, execution_profile=dataclasses.asdict(ep), universe_filter={"use_dynamic_pools": False},
        allow_short=True, benchmark_instrument=None, performance_summary={"annual_return": 0.1, "sharpe_ratio": 1.0, "max_drawdown": -0.05, "annual_turnover": 1.0},
        backtest_returns=BundleArtifactRef("backtest/r.csv", sha256_file(rf), "backtest_returns", rf.stat().st_size), backtest_nav=BundleArtifactRef("backtest/n.csv", sha256_file(nf), "backtest_nav", nf.stat().st_size),
        execution_result_ref="provenance/e.json", execution_result_sha256=sha256_file(ef),
    )
    write_strategy_bundle(bundle, bdir, source_files={"models/w.json": mf, "backtest/r.csv": rf, "backtest/n.csv": nf, "provenance/e.json": ef})
    SignalExportTarget().export(bdir, pack_dir, target_positions=pd.DataFrame(signal_rows), market_db=db_path, slot=slot)
    snap = export_backtest_snapshot(pack_dir, root / "snapshot", slot=slot, market_db=prof.db_id, data_bindings={"market_dbs": {prof.db_id: str(db_path)}}, start_date=start_date, end_date=end_date)
    prod = {"fee_mode": "per_lot", "fee_open": 0.0, "fee_close": 0.0, "fee_close_today": 0.0, "margin_rate": margin_rate, "limit_pct": limit_pct, "tick_size": 1.0}
    if maintenance_margin_rate is not None:
        prod["maintenance_margin_rate"] = maintenance_margin_rate
    roots = sorted({c.split(".")[0].rstrip("0123456789") for c in cids})
    rules_raw = json.dumps({
        "schema_version": "execution_rules.v1",
        "product_root_inference": "prefix_alpha",
        "fee_model": {"kind": "offset_schedule", "supports_close_today": True, "stamp_duty_sell_rate": 0.0},
        "price_limit_model": {"enabled": True, "limit_reference": "prev_close"},
        "products": {r: prod for r in roots},
        "contracts": {},
    })
    rules_path = root / "rb_rules.json"
    rules_path.write_text(rules_raw, encoding="utf-8")
    exec_dir, job_dir = root / "exec", root / "exec" / "job"
    job_dir.mkdir(parents=True, exist_ok=True)
    prev_close = initial_prev_close if initial_prev_close is not None else {c: 100.0 for c in cids}
    run_spec = dict(initial_capital=initial_capital, rules_sha256=hashlib.sha256(rules_raw.encode("utf-8")).hexdigest(), target_weight_basis="margin", leverage=leverage, initial_prev_close=prev_close)
    NautilusBackendAdapter().prepare_job(
        job_dir,
        dict(backend_id="nautilus", run_key="m32c_light", bundle_hash=snap.manifest.pit_metadata["signal_bundle_hash"], snapshot_manifest_sha256=snap.manifest_sha256, output_record_dir=str(exec_dir / "execution_record"), run_spec=run_spec),
        dict(signal_pack=pack_dir, snapshot_dir=snap.snapshot_dir, slot=slot, contract_specs=specs, rules_file=rules_path),
    )
    return job_dir


def _daily_pair_rows(sched: Any, days: tuple[str, ...], old_px: tuple[float, ...], wa: tuple[float, ...], wb: tuple[float, ...]) -> tuple[list[tuple[Any, ...]], list[dict[str, Any]]]:
    a, b, bars, sigs = "RB2605.SHFE", "RB2610.SHFE", [], []
    for d, px, a_w, b_w in zip(days, old_px, wa, wb):
        g = sched.for_session(d)
        t, last = pd.Timestamp(g["start_utc"].iloc[0]).tz_convert("UTC"), pd.Timestamp(g["start_utc"].iloc[-1]).tz_convert("UTC")
        bars += [_bar(ts, cid, p, p) for ts in (t, last) for cid, p in ((a, px), (b, 100.0))]
        sigs += [_sig(t, a_w, a, d), _sig(t, b_w, b, d)]
    return bars, sigs


@pytest.fixture(scope="module", params=[((100.0, 95.0), 1), ((100.0, 95.0, 96.0), 0), ((100.0, 95.0, 89.0), 1)], ids=["deferred_2d", "resolved_3d", "double_rejected_3d"])
def _open_deferred_roll_job(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, tuple[str, ...], int]:
    old_prices, expected = request.param
    days = ("2026-01-05", "2026-01-06", "2026-01-07")[: len(old_prices)]
    wa, wb = (0.005, 0.0, 0.0)[: len(old_prices)], (0.0, 0.005, 0.005)[: len(old_prices)]
    return _stage_light_roll_job(tmp_path_factory.mktemp("deferred_roll"), days, lambda s: _daily_pair_rows(s, days, old_prices, wa, wb)), days, expected


def test_open_deferred_rolls_at_end(tmp_path: Path, _open_deferred_roll_job: tuple[Path, tuple[str, ...], int]) -> None:
    """R1/R4: resolved roll clears count; repeated rejections of one open roll count once."""
    a, b = "RB2605.SHFE", "RB2610.SHFE"
    src_job, days, expected = _open_deferred_roll_job
    exec_dir, job, _, _ = _clone_job(src_job, tmp_path)
    proc = subprocess.run([_nautilus_python(), str(_RUNNER_PATH), "--job", str(job)], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    pos = _assert_i6_conservation(read_execution_record(exec_dir / "execution_record"))
    assert pos[days[1]] == {a: 5.0} and pos[days[-1]] == ({a: 5.0} if expected == 1 else {b: 4.0})
    assert json.loads((exec_dir / "diagnostics.json").read_text(encoding="utf-8"))["open_deferred_rolls_at_end"] == expected


@pytest.fixture(scope="module")
def _reopen_roll_job(tmp_path_factory: pytest.TempPathFactory) -> Path:
    days = ("2026-01-05", "2026-01-06", "2026-01-07", "2026-01-08")
    return _stage_light_roll_job(tmp_path_factory.mktemp("reopen_roll"), days, lambda s: _daily_pair_rows(s, days, (100.0, 95.0, 96.0, 97.0), (0.005, 0.0, 0.0, 0.005), (0.0, 0.005, 0.0, 0.0)))


def test_old_deferred_roll_stays_resolved_after_reopen(tmp_path: Path, _reopen_roll_job: Path) -> None:
    """R2: explicit flat close clears open_deferred_rolls; later reopen of same contract stays 0."""
    exec_dir, job, _, _ = _clone_job(_reopen_roll_job, tmp_path)
    proc = subprocess.run([_nautilus_python(), str(_RUNNER_PATH), "--job", str(job)], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    pos = _assert_i6_conservation(read_execution_record(exec_dir / "execution_record"))
    assert [pos[d] for d in ("2026-01-05", "2026-01-06", "2026-01-07", "2026-01-08")] == [{"RB2605.SHFE": 5.0}, {"RB2605.SHFE": 5.0}, {}, {"RB2605.SHFE": 5.0}]
    assert json.loads((exec_dir / "diagnostics.json").read_text(encoding="utf-8"))["open_deferred_rolls_at_end"] == 0


@pytest.fixture(scope="module")
def _sidecar_io_job(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _stage_light_roll_job(tmp_path_factory.mktemp("sidecar_io"), ("2026-01-05",), lambda s: ([_bar(t0)], [_sig(t0, 0.04)]) if (t0 := pd.Timestamp(s.for_session("2026-01-05")["start_utc"].iloc[0]).tz_convert("UTC")) else ([], []))


@pytest.mark.parametrize("case", ["enospc_empty", "enospc_stale", "unlink", "lstat"])
def test_sidecar_io_failure_keeps_record_and_hides_stale_counts(
    tmp_path: Path, _sidecar_io_job: Path, case: str
) -> None:
    """R1-R4: sidecar ENOSPC/EPERM/EIO preserve v1 record/exit 0 and hide stale diagnostics."""
    from tools.agent_harness.handlers._backtest_diagnostics import _read_nautilus_diagnostics

    exec_dir, job, _, _ = _clone_job(_sidecar_io_job, tmp_path)
    rec = exec_dir / "execution_record"
    sidecar = exec_dir / "diagnostics.json"
    if case != "enospc_empty":
        sidecar.write_text('{"initial_cash": 200000, "rejected_orders": [{"reason": "price_limit"}]}', encoding="utf-8")
    probe = """
import errno, pathlib, runpy, sys
from unittest.mock import patch
case = sys.argv[3]
runner = runpy.run_path(sys.argv[1])
if case.startswith("enospc_"):
    orig = runner["os"].replace
    def fail(src, dst):
        if pathlib.Path(dst).name == "diagnostics.json":
            raise OSError(errno.ENOSPC, "synthetic sidecar write failure")
        return orig(src, dst)
    with patch.object(runner["os"], "replace", fail):
        raise SystemExit(runner["main"](["--job", sys.argv[2]]))
orig = getattr(pathlib.Path, case)
def fail(path, *args, **kwargs):
    if path.name == "diagnostics.json" and (case == "unlink" or (path.parent / "execution_record" / "record.json").is_file()):
        raise OSError(errno.EPERM if case == "unlink" else errno.EIO, "sidecar I/O failure")
    return orig(path, *args, **kwargs)
with patch.object(pathlib.Path, case, fail):
    raise SystemExit(runner["main"](["--job", sys.argv[2]]))
"""
    proc = subprocess.run([_nautilus_python(), "-c", probe, str(_RUNNER_PATH), str(job), case],
                          capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    assert read_execution_record(rec).fills.num_rows == 1
    run_log = json.loads((job / "runner.log").read_text(encoding="utf-8"))
    assert run_log["fills"] == 1 and run_log["rejected_orders"] == [] and "diagnostics_write_error" in run_log
    if case.startswith("enospc_"):
        assert not sidecar.exists() and "synthetic sidecar write failure" in run_log["diagnostics_write_error"]
    path, counts = _read_nautilus_diagnostics(rec)
    assert path is None and all(value is None for value in counts.values())


def test_diagnostics_and_submit_finally_cleanup_and_reraise(tmp_path: Path) -> None:
    """try/finally guards clean temp/override on BaseException and preserve on success."""
    probe = """
import json, pathlib, runpy, sys
from types import SimpleNamespace as NS
from unittest.mock import patch

m = runpy.run_path(sys.argv[1])
root = pathlib.Path(sys.argv[2])

# G2: _write_diagnostics_atomic normal path and BaseException cleanup/reraise
ok_dir = root / "ok" / "execution_record"; ok_dir.mkdir(parents=True)
m["_write_diagnostics_atomic"](ok_dir, {"fills": 1})
assert json.loads((ok_dir.parent / "diagnostics.json").read_text(encoding="utf-8")) == {"fills": 1}
assert list(ok_dir.parent.glob(".nautilus_diag_*")) == []

nan_dir = root / "nan" / "execution_record"; nan_dir.mkdir(parents=True)
try:
    m["_write_diagnostics_atomic"](nan_dir, {"bad": float("nan")})
except ValueError:
    pass
else:
    raise AssertionError("expected ValueError for NaN diagnostics payload")
assert not (nan_dir.parent / "diagnostics.json").exists()
assert list(nan_dir.parent.glob(".nautilus_diag_*")) == []

for name, exc in (("oserr", OSError("replace boom")), ("kbint", KeyboardInterrupt("stop"))):
    fail_dir = root / name / "execution_record"; fail_dir.mkdir(parents=True)
    with patch.object(m["os"], "replace", side_effect=exc):
        try:
            m["_write_diagnostics_atomic"](fail_dir, {"fills": 1})
        except BaseException as caught:
            assert caught is exc
        else:
            raise AssertionError(f"expected {type(exc).__name__} to propagate")
    assert not (fail_dir.parent / "diagnostics.json").exists()
    assert list(fail_dir.parent.glob(".nautilus_diag_*")) == []

# G3: _submit_market normal path keeps override_price; BaseException clears and reraises
class _FM:
    def __init__(self):
        self.overrides = {}
        self.cleared = []
    def set_override_price(self, oid, px):
        self.overrides[oid] = float(px)
    def clear_override_price(self, oid):
        self.cleared.append(oid)
        self.overrides.pop(oid, None)

for name, exc in (("ok", None), ("rterr", RuntimeError("submit boom")), ("kbint", KeyboardInterrupt("abort"))):
    fm = _FM()
    fake_order = NS(client_order_id=f"oid-{name}")
    def _submit(order, _exc=exc):
        if _exc is not None:
            raise _exc
    s = NS(
        runtime_error=None,
        order_factory=NS(market=lambda *a: fake_order),
        _ctx={"c2id": {"RB2605.SHFE": "RB2605"}, "fee_model": fm},
        _pending_meta={},
        _order_remaining={},
        _staged_liq_info=None,
        _staged_roll_info={"fallback_px": 123.5},
        _pending_roll_info={},
        submit_order=_submit,
    )
    if exc is None:
        oid = m["_SignalTargetStrategy"]._submit_market(s, "RB2605.SHFE", 1, 10, "s1")
        assert oid == f"oid-{name}"
        assert fm.overrides == {oid: 123.5} and fm.cleared == []
    else:
        try:
            m["_SignalTargetStrategy"]._submit_market(s, "RB2605.SHFE", 1, 10, "s1")
        except BaseException as caught:
            assert caught is exc
        else:
            raise AssertionError(f"expected {type(exc).__name__} to propagate")
        assert fm.overrides == {} and fm.cleared == [f"oid-{name}"]
"""
    subprocess.run([_nautilus_python(), "-c", probe, str(_RUNNER_PATH), str(tmp_path)], check=True)


@pytest.mark.parametrize("explicit_old_zero", [False, True])
@pytest.mark.parametrize("missing_bar_policy", ["raise", "hold"])
def test_explicit_roll_missing_old_open_uses_last_close_fallback(
    tmp_path: Path, _base: tuple[Any, Any, Path], explicit_old_zero: bool, missing_bar_policy: str
) -> None:
    """(CB-5/R1, I3/I6): explicit dual-leg roll missing old open uses last_close regardless of missing_bar_policy."""
    d1, d2, a, b = "2026-01-05", "2026-01-06", "RB2605.SHFE", "RB2610.SHFE"
    t0, t1 = _seg_start(_base, d1, 0), _seg_start(_base, d2, 0)
    t0_end = pd.Timestamp(_base[1].calendar.bar_grid("1h", d1, d1, view="ETH", bucket_strategy="segment_anchored")["timestamp_utc"].iloc[-1]).tz_convert("UTC")
    sigs = [_sig(t0, 0.005, a, sess=d1), _sig(t1, 0.005, b, sess=d2)]
    if explicit_old_zero:
        sigs.append(_sig(t1, 0.0, a, sess=d2))
    job_dir = _stage_custom_job(
        tmp_path, _base,
        [_bar(t0, a, 100.0, 101.0), _bar(t0_end, a, 101.0, 101.0), _bar_missing_open(t1, a, 102.0), _bar(t1, b, 100.0, 100.0)],
        sigs, start_date=d1, end_date=d2,
    )
    spec_p = job_dir / "run_spec.json"
    spec = {**json.loads(spec_p.read_text(encoding="utf-8")), "roll_close_fallback_policy": "last_close", "missing_execution_bar_policy": missing_bar_policy}
    spec_p.write_text(json.dumps(spec), encoding="utf-8")
    proc, info = _run_job_capture_strategy(job_dir)
    assert proc.returncode == 0 and info is not None, proc.stderr
    rec = read_execution_record(job_dir.parent / "execution_record")
    assert _assert_i6_conservation(rec)[d2] == {b: 5.0}
    assert [(f["instrument_id"], f["side"], float(f["qty"]), float(f["price"])) for f in rec.fills.to_pylist()] == [(a, "BUY", 5.0, 100.0), (a, "SELL", 5.0, 101.0), (b, "BUY", 5.0, 100.0)]
    assert info["fallback_count"] == 1 and info["pending_rolls"][0]["to_contracts"] == [b]


@pytest.mark.parametrize("explicit_old_zero", [False, True])
def test_explicit_roll_missing_old_open_raise_overrides_hold(
    tmp_path: Path, _base: tuple[Any, Any, Path], explicit_old_zero: bool
) -> None:
    """(CB-5/R2, I6): roll_close_fallback_policy='raise' fails even when missing_execution_bar_policy='hold'."""
    d1, d2, a, b = "2026-01-05", "2026-01-06", "RB2605.SHFE", "RB2610.SHFE"
    t0, t1 = _seg_start(_base, d1, 0), _seg_start(_base, d2, 0)
    t0_end = pd.Timestamp(_base[1].calendar.bar_grid("1h", d1, d1, view="ETH", bucket_strategy="segment_anchored")["timestamp_utc"].iloc[-1]).tz_convert("UTC")
    sigs = [_sig(t0, 0.005, a, sess=d1), _sig(t1, 0.005, b, sess=d2)]
    if explicit_old_zero:
        sigs.append(_sig(t1, 0.0, a, sess=d2))
    job_dir = _stage_custom_job(
        tmp_path, _base,
        [_bar(t0, a, 100.0, 101.0), _bar(t0_end, a, 101.0, 101.0), _bar_missing_open(t1, a, 102.0), _bar(t1, b, 100.0, 100.0)],
        sigs, start_date=d1, end_date=d2,
    )
    spec_p = job_dir / "run_spec.json"
    spec = {**json.loads(spec_p.read_text(encoding="utf-8")), "roll_close_fallback_policy": "raise", "missing_execution_bar_policy": "hold"}
    spec_p.write_text(json.dumps(spec), encoding="utf-8")
    proc = subprocess.run([_nautilus_python(), str(_RUNNER_PATH), "--job", str(job_dir)], capture_output=True, text=True)
    assert proc.returncode == EXIT_RUNTIME_ERROR and not (job_dir.parent / "execution_record").exists()
    assert "Missing physical roll exit open bar" in proc.stderr


def test_pending_liquidation_blocks_same_root_roll_real_nautilus(tmp_path: Path) -> None:
    """(CB-2/R3, I6): real Nautilus 1h scenario (Opus B4) blocks RB2610 while RB2605 awaits liquidation."""
    a, b, c = "RB2605.SHFE", "RB2612.SHFE", "RB2610.SHFE"
    d1, d2 = "2026-01-05", "2026-01-06"

    def _rows(sched: Any) -> tuple[list[tuple[Any, ...]], list[dict[str, Any]]]:
        g1, g2 = sched.for_session(d1), sched.for_session(d2)
        t0, end1 = (pd.Timestamp(x).tz_convert("UTC") for x in (g1["start_utc"].iloc[0], g1["start_utc"].iloc[-1]))
        t1, end2 = (pd.Timestamp(x).tz_convert("UTC") for x in (g2["start_utc"].iloc[0], g2["start_utc"].iloc[-1]))
        bars = [
            _bar(t0, a, 100.0, 60.0), _bar(end1, a, 60.0, 60.0),
            _bar(t0, b, 100.0, 100.0), _bar(end1, b, 100.0, 100.0),
            _bar_missing_open(t1, a, 36.0), _bar(end2, a, 36.0, 36.0),
            _bar(t1, b, 140.0, 140.0), _bar(end2, b, 140.0, 140.0),
            _bar(t1, c, 100.0, 100.0), _bar(end2, c, 100.0, 100.0),
        ]
        sigs = [_sig(t0, 0.08, a, d1), _sig(t0, 0.08, b, d1), _sig(t1, 0.10, c, d2)]
        return bars, sigs

    job_dir = _stage_light_roll_job(
        tmp_path, (d1, d2), _rows, limit_pct=0.4, initial_capital=10_000.0,
        margin_rate=0.2, maintenance_margin_rate=0.2, leverage=5.0,
        initial_prev_close={a: 100.0, b: 166.0, c: 100.0},
    )
    proc = subprocess.run([_nautilus_python(), str(_RUNNER_PATH), "--job", str(job_dir)], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    exec_dir = job_dir.parent
    pos = _assert_i6_conservation(read_execution_record(exec_dir / "execution_record"))
    assert pos[d2].get(a, 0.0) == 20.0 and pos[d2].get(c, 0.0) == 0.0
    assert json.loads((exec_dir / "diagnostics.json").read_text(encoding="utf-8"))["open_deferred_rolls_at_end"] == 1


@pytest.mark.parametrize("mode", ["missing_open", "limit_down", "inflight_partial", "inflight_full", "no_same_root", "same_root_reduction"])
def test_pending_liquidation_same_root_gating_modes(mode: str) -> None:
    """(CB-2/R3, I6): pending/inflight liquidation gates same-root only and updates open_deferred_rolls."""
    probe = """
import runpy, sys
from types import SimpleNamespace as N
m = runpy.run_path(sys.argv[1]); mode = sys.argv[2]
a, b, c = "RB2605.SHFE", "RB2610.SHFE", "CU2605.SHFE"; submitted = []; num = lambda x: N(as_double=lambda: x)
class Probe(m["_SignalTargetStrategy"]):
    @property
    def order_factory(self): return N(market=lambda iid, side, qty, *args: N(client_order_id=f"o-{iid}", side=side, qty=int(qty.as_double())))
    def submit_order(self, order):
        oid = order.client_order_id; submitted.append((oid, order.qty, order.side))
        if mode == "same_root_reduction":
            self._settled_oids.add(oid)
lim_a = (110., 90.) if mode != "limit_down" else (105., 95.)
px_a = 95. if mode == "limit_down" else 100.
sigs = {c: (0.05, None, None)} if mode == "no_same_root" else {b: (0.05, None, None), c: (0.05, None, None)}
ctx = dict(c2id={a:a,b:b,c:c}, id2c={a:a,b:b,c:c}, multipliers={a:10.,b:10.,c:10.}, margin_rates={a:.1,b:.1,c:.1}, maintenance_margin_rates={a:.08,b:.08,c:.08}, lot_sizes={a:1,b:1,c:1}, fee_rules={a:{"fee_mode":"per_lot","fee_open":0.,"product_root":"RB"},b:{"fee_mode":"per_lot","fee_open":0.,"product_root":"RB"},c:{"fee_mode":"per_lot","fee_open":0.,"product_root":"CU"}}, offset_state={}, bar_sess={(a,1):"d",(b,1):"d",(c,1):"d"}, bar_end_by_start={(a,1):2}, price_limits={(a,1):lim_a,(b,1):(110.,90.),(c,1):(110.,90.)}, signals={1:sigs})
s = Probe(m["_SignalTargetConfig"](initial_capital=100000.), ctx)
s._pos[a], s._avg_cost[a], s._last_close[a] = 20., 100., 100.
if mode == "same_root_reduction":
    s._pos[b], s._avg_cost[b] = 10., 100.
s._pending_liquidations.add(a)
opens = {b: 100., c: 100.} if mode in ("missing_open", "no_same_root", "same_root_reduction") else {a: px_a, b: 100., c: 100.}
liq_attempted = s._retry_deferred_liquidations(1, opens)
s._rebalance(1, opens, liq_attempted)
oids = [x[0] for x in submitted]
if mode in ("missing_open", "limit_down"):
    assert f"o-{b}" not in oids and f"o-{c}" in oids and s.open_deferred_rolls == {a}
elif mode == "no_same_root":
    assert f"o-{c}" in oids and s.open_deferred_rolls == set()
elif mode == "same_root_reduction":
    assert [(o, q, sd) for o, q, sd in submitted] == [(f"o-{b}", 5, m["ne"].OrderSide.SELL), (f"o-{c}", 5, m["ne"].OrderSide.BUY)]
    assert s.open_deferred_rolls == set()
elif mode == "inflight_partial":
    assert f"o-{b}" not in oids and f"o-{c}" not in oids
    s.on_order_filled(N(client_order_id=f"o-{a}", instrument_id=a, last_qty=num(5.), last_px=num(100.), commission=None, order_side=m["ne"].OrderSide.SELL, trade_id="t1"))
    s.on_order_canceled(N(client_order_id=f"o-{a}"))
    oids = [x[0] for x in submitted]
    assert f"o-{b}" not in oids and f"o-{c}" in oids and s.open_deferred_rolls == {a}
elif mode == "inflight_full":
    assert f"o-{b}" not in oids and f"o-{c}" not in oids
    s.on_order_filled(N(client_order_id=f"o-{a}", instrument_id=a, last_qty=num(20.), last_px=num(100.), commission=None, order_side=m["ne"].OrderSide.SELL, trade_id="t1"))
    oids = [x[0] for x in submitted]
    assert f"o-{b}" in oids and f"o-{c}" in oids and s.open_deferred_rolls == set()
"""
    subprocess.run([_nautilus_python(), "-c", probe, str(_RUNNER_PATH), mode], check=True)


def test_close_liquidation_precedes_same_timestamp_open(_b4_b6_job: Path) -> None:
    """(CB-3/I6): 'liq-close-' fill sorts before same-timestamp open fill in _build_record_tables."""
    probe = """
import runpy, sys
from pathlib import Path
import pyarrow.parquet as pq
m = runpy.run_path(sys.argv[1])
schemas = {p.stem: pq.read_schema(p) for p in Path(sys.argv[2]).glob("*.parquet")}
a, d = "RB2605.SHFE", "2026-01-05"
fills = [dict(zip(m["_FILL_KEYS"], (fid, ts, a, side, qty, px, 10., 0., None, None, fkind)))
         for fid, ts, side, qty, px, fkind in [("N-01-0", 1, "BUY", 900., 100., "regular"),
                                               ("liq-close-N-02-1", 2, "SELL", 900., 96., "liquidation_close"),
                                               ("N-03-2", 2, "BUY", 6., 97., "regular")]]
record = m["_build_record_tables"](fills, [(d, 3)], 100000., {a: 10.},
                                   {(a, d): 97.}, {(a, 1): d, (a, 2): d}, schemas)
assert record["fills"]["side"].to_pylist() == ["BUY", "SELL", "BUY"]
assert record["fills"]["fill_id"].to_pylist() == ["N-01-0", "liq-close-N-02-1", "N-03-2"]
"""
    subprocess.run([_nautilus_python(), "-c", probe, str(_RUNNER_PATH), str(_b4_b6_job / "record_schema")], check=True)


@pytest.mark.parametrize("gap_px,new_lots", [(100., 5.), (150., 3.)])
def test_explicit_missing_open_roll_gap_pnl(tmp_path: Path, _base: tuple[Any, Any, Path], gap_px: float, new_lots: float) -> None:
    """(CB-5/R1, I3): explicit dual-leg missing-open fallback roll preserves PnL and equity across gap."""
    d1, d2, a, b = "2026-01-05", "2026-01-06", "RB2605.SHFE", "RB2610.SHFE"
    t0, t1 = _seg_start(_base, d1), _seg_start(_base, d2)
    grid = _base[1].calendar.bar_grid("1h", d1, d1, view="ETH", bucket_strategy="segment_anchored")
    end1 = pd.Timestamp(grid["timestamp_utc"].iloc[-1]).tz_convert("UTC")
    bars = [_bar(t0, a, 100., 101.), _bar(end1, a, 101., 101.), _bar_missing_open(t1, a, 102.), _bar(t1, b, gap_px, gap_px)]
    sigs = [_sig(t0, .005, a, d1), _sig(t1, 0., a, d2), _sig(t1, .005, b, d2)]
    job = _stage_custom_job(tmp_path, _base, bars, sigs, start_date=d1, end_date=d2, limit_pct=.6)
    spec = job / "run_spec.json"
    spec.write_text(json.dumps({**json.loads(spec.read_text(encoding="utf-8")), "roll_close_fallback_policy": "last_close"}), encoding="utf-8")
    proc, info = _run_job_capture_strategy(job)
    assert proc.returncode == 0 and info is not None and info["fallback_count"] == 1, proc.stderr
    rec = read_execution_record(job.parent / "execution_record")
    assert _assert_i6_conservation(rec)[d2] == {b: new_lots}
    assert rec.equity["pnl"].to_pylist() == pytest.approx([50., 0.])
    assert rec.equity["equity"].to_pylist() == pytest.approx([100050., 100050.])


def _build_utc_nautilus_case(
    tmp_path: Path,
    base_bundle: Path,
    *,
    bar_rows: list[tuple[Any, ...]],
    signal_rows: list[dict[str, Any]],
    specs: dict[str, Any],
    rules_payload: dict[str, Any],
    currency: str = "USDT",
    market_domain: str = "crypto_spot",
    asset_classes: tuple[str, ...] = ("crypto",),
    exchanges: tuple[str, ...] = ("BINANCE",),
    start_date: str = "2026-01-05",
    end_date: str = "2026-01-06",
    initial_capital: float = 10_000.0,
    run_spec_extra: dict[str, Any] | None = None,
    aux_tables: dict[str, pd.DataFrame] | None = None,
    strategy_ref: str | None = None,
    strategy_params: dict[str, Any] | None = None,
) -> tuple[LaunchResult, Path, dict[str, Any]]:
    """Build and run a self-contained UTC_24X7 Nautilus 1.231.0 case with importer context."""
    from types import SimpleNamespace as NS
    from tools.backtest_backends.nautilus import adapter as na
    from utils.market_db import MarketDbProfile
    from utils.session_calendar import SessionCalendar

    tmp_path.mkdir(parents=True, exist_ok=True)
    cal = SessionCalendar("UTC_24X7", "2025-12-20", "2026-01-20")
    prof = MarketDbProfile(
        schema_version=1, db_id=f"syn_{market_domain}_{currency.lower()}", market_domain=f"custom:{market_domain}",
        allowed_slot_providers=("duckdb_table",), asset_classes=asset_classes, exchanges=exchanges,
        exchange_aliases={}, timezone="UTC", calendar_id="UTC_24X7", calendar_source="builtin",
        calendar_coverage="2025-12-20..2026-01-20", instrument_id_pattern=r"^[A-Za-z0-9_-]+\.[A-Za-z0-9_]+$",
        currency=currency, frequencies=("1h",), session_views=("ETH",), default_execution_profile="sim",
        market_rules={"st_filter": False, "price_limit": False, "t_plus": 0}, created_at_utc="2026-01-01T00:00:00Z",
    )
    db = tmp_path / "market.duckdb"
    init_market_db(db, prof)
    with duckdb.connect(str(db)) as c:
        c.execute("CREATE TABLE market_bars (instrument_id VARCHAR, timestamp_utc TIMESTAMPTZ, frequency VARCHAR, open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, volume DOUBLE)")
        c.executemany("INSERT INTO market_bars VALUES (?, ?, ?, ?, ?, ?, ?, ?)", bar_rows)
        register_entry(c, CatalogEntry("1h", "market_bars", calendar_hash=cal.calendar_hash, bucket_strategy="segment_anchored"))
        prof = init_market_db(db, prof) if False else prof
    from utils.market_db.bindings import open_market_db
    with open_market_db(db, read_only=True) as (_, loaded_prof, _):
        prof = loaded_prof
    slot = NS(
        slot_id=f"syn_{market_domain}", slot_config_hash="a" * 64, adjustment_policy="none",
        calendar=cal, bar_feed=NS(view="ETH", frequency=None),
        universe=NS(instrument_spec=lambda cid: specs[cid]), market_db_profile=prof,
    )
    bundle_dir, pack_dir = tmp_path / "bundle", tmp_path / "pack"
    _write_bundle_variant(base_bundle, bundle_dir, slot_id=slot.slot_id, calendar_hash=cal.calendar_hash)
    SignalExportTarget().export(bundle_dir, pack_dir, target_positions=pd.DataFrame(signal_rows), market_db=db, slot=slot)
    bindings = {"market_dbs": {prof.db_id: str(db)}}
    snap = export_backtest_snapshot(
        pack_dir, tmp_path / "snap", slot=slot, market_db=prof.db_id, data_bindings=bindings,
        start_date=start_date, end_date=end_date, aux_tables=aux_tables,
    )
    rules_path = tmp_path / "rules.json"
    rules_bytes = json.dumps(rules_payload).encode("utf-8")
    rules_path.write_bytes(rules_bytes)
    import hashlib as _hl
    run_spec: dict[str, Any] = {"initial_capital": initial_capital, "rules_sha256": _hl.sha256(rules_bytes).hexdigest(), **(run_spec_extra or {})}
    inputs: dict[str, Any] = {
        "signal_pack": pack_dir, "snapshot_dir": snap.snapshot_dir, "slot": slot,
        "contract_specs": {
            cid: {
                "multiplier": sp.contract_multiplier, "expiry_date": sp.expiry_date.isoformat() if sp.expiry_date else None,
                "delisting_date": sp.delisting_date.isoformat() if sp.delisting_date else None,
                "qty_step": sp.qty_step, "min_qty": sp.min_qty, "min_notional": sp.min_notional,
                "instrument_kind": sp.instrument_kind, "asset_class": sp.asset_class, "pnl_model": sp.pnl_model,
                "venue": sp.venue, "settlement_currency": sp.settlement_currency, "product_root": sp.product_root,
            }
            for cid, sp in specs.items()
        },
        "rules_file": rules_path,
    }
    if strategy_ref is not None:
        pp = None
        if strategy_params is not None:
            pp = tmp_path / "params.json"
            pp.write_text(json.dumps(strategy_params), encoding="utf-8")
        r = na.resolve_nautilus_strategy(strategy_ref, pp)
        run_spec.update(strategy_ref=r.strategy_ref, strategy_source_sha256=r.source_sha256)
        inputs["strategy_ref"] = r.strategy_ref
        if r.params_path is not None and r.params_sha256 is not None:
            run_spec["strategy_params_sha256"], inputs["strategy_params"] = r.params_sha256, r.params_path
    exec_dir = tmp_path / "exec"
    res = launch_backend(
        NautilusBackendAdapter(), execution_dir=exec_dir,
        bundle_hash=snap.manifest.pit_metadata["signal_bundle_hash"],
        snapshot_manifest_sha256=snap.manifest_sha256, run_spec=run_spec, inputs=inputs, timeout_sec=60.0,
    )
    if res.failure_reason in (FailureReason.BACKEND_ENV_MISSING, FailureReason.BACKEND_ENV_MISMATCH):
        pytest.skip(f"Nautilus env unavailable: {res.error}")
    return res, exec_dir, {"pack": pack_dir, "snap": snap, "prof": prof, "db": db, "slot": slot, "bindings": bindings}


def test_c1_cme_usd_futures_and_cn_roll_gap_zero_regression(tmp_path: Path, _base: tuple[Any, Any, Path]) -> None:
    """NERE-3174 C1 (I3): non-zero roll gap Delta=+50 on CN/CME FuturesContract passes importer with zero regression."""
    from datetime import date as _date
    from tools.backtest_backends.importer import import_execution_record
    from utils.slots.contracts import InstrumentSpec

    t0, t1 = pd.Timestamp("2026-01-05T00:00:00Z"), pd.Timestamp("2026-01-06T00:00:00Z")
    c_near, c_far = "ES2603.CME", "ES2606.CME"
    specs = {
        c: InstrumentSpec(c, "futures", "USD", qty_step=1.0, contract_multiplier=50.0, expiry_date=_date(2026, m, 20), instrument_kind="dated_futures", venue="CME", settlement_currency="USD", product_root="ES")
        for c, m in ((c_near, 3), (c_far, 6))
    }
    bars = [
        _bar(t0, c_near, 5000.0, 5010.0), _bar(t1, c_near, 5010.0, 5010.0),
        _bar(t0, c_far, 5060.0, 5060.0), _bar(t1, c_far, 5060.0, 5070.0),  # Delta = +50 roll gap
    ]
    sigs = [_sig(t0, 0.6, c_near, "2026-01-05"), _sig(t1, 0.0, c_near, "2026-01-06"), _sig(t1, 0.6, c_far, "2026-01-06")]
    rules = {
        "schema_version": "execution_rules.v1", "price_limit_model": {"enabled": False},
        "products": {"ES": {"fee_mode": "per_lot", "fee_open": 2.0, "fee_close": 2.0, "fee_close_today": 2.0, "margin_rate": 0.1, "tick_size": 0.25}},
        "contracts": {},
    }
    res, exec_dir, ctx = _build_utc_nautilus_case(
        tmp_path / "cme", _base[2], bar_rows=bars, signal_rows=sigs, specs=specs, rules_payload=rules,
        currency="USD", market_domain="cme_futures", asset_classes=("futures",), exchanges=("CME",), initial_capital=500_000.0,
    )
    assert res.ok, res.stderr
    log = json.loads((exec_dir / "job" / "runner.log").read_text(encoding="utf-8"))
    assert log["settlement_currency"] == "USD" and log["venues"] == ["CME"]
    assert log["instrument_types"] == {c_near: "FuturesContract", c_far: "FuturesContract"}
    rec = read_execution_record(res.record_dir)
    # 1 lot ES2603 @ 5000 -> close @ 5010 (+500 - 4 fees); 1 lot ES2606 @ 5060 -> EOD @ 5070 (+500 - 2 fee); zero roll-gap jump!
    assert rec.equity["pnl"].to_pylist() == pytest.approx([498.0, 496.0])
    imp = import_execution_record(
        res.record_dir, signal_pack=ctx["pack"], snapshot_manifest=ctx["snap"], market_db=ctx["prof"].db_id,
        data_bindings=ctx["bindings"], slot=ctx["slot"], execution_dir=tmp_path / "imp_cme",
        options=ImportVerificationOptions(initial_capital=500_000.0),
    )
    assert imp.ok, imp.error


def test_c2_crypto_future_currency_pair_equity_and_perp_fractional_no_dust(tmp_path: Path, _base: tuple[Any, Any, Path]) -> None:
    """NERE-3174 C2: CryptoFuture (0.001), CurrencyPair (0.0001), Equity (1), and CryptoPerpetual execute with zero dust."""
    from datetime import date as _date
    from tools.backtest_backends.importer import import_execution_record
    from utils.slots.contracts import InstrumentSpec

    t0, t1, t2 = pd.Timestamp("2026-01-05T00:00:00Z"), pd.Timestamp("2026-01-05T01:00:00Z"), pd.Timestamp("2026-01-06T00:00:00Z")
    cf_id, sp_id, perp_id = "BTC-20260626.BINANCE", "ETHUSDT.BINANCE", "SOLUSDT-PERP.BINANCE"
    specs = {
        cf_id: InstrumentSpec(cf_id, "crypto", "USDT", qty_step=0.001, min_qty=0.001, min_notional=10.0, contract_multiplier=1.0, expiry_date=_date(2026, 6, 26), instrument_kind="dated_futures", venue="BINANCE", settlement_currency="USDT"),
        sp_id: InstrumentSpec(sp_id, "crypto", "USDT", qty_step=0.0001, min_qty=0.0001, min_notional=5.0, contract_multiplier=1.0, instrument_kind="spot", venue="BINANCE", settlement_currency="USDT"),
        perp_id: InstrumentSpec(perp_id, "crypto", "USDT", qty_step=0.01, min_qty=0.01, min_notional=5.0, contract_multiplier=1.0, instrument_kind="linear_perp", venue="BINANCE", settlement_currency="USDT"),
    }
    bars = [
        _bar(t0, cf_id, 50_000.0, 50_000.0), _bar(t1, cf_id, 50_000.0, 50_500.0), _bar(t2, cf_id, 51_000.0, 51_000.0),
        _bar(t0, sp_id, 3_000.0, 3_000.0), _bar(t1, sp_id, 3_000.0, 3_050.0), _bar(t2, sp_id, 3_100.0, 3_100.0),
        _bar(t0, perp_id, 100.0, 100.0), _bar(t1, perp_id, 100.0, 102.0), _bar(t2, perp_id, 105.0, 105.0),
    ]
    # Buy fractional -> partial reduce below min_notional snaps to 0 / full close to 0 with zero stranded dust
    sigs = [
        _sig(t0, 0.25, cf_id, "2026-01-05"), _sig(t1, 0.0001, cf_id, "2026-01-05"), _sig(t2, 0.0, cf_id, "2026-01-06"),
        _sig(t0, 0.20, sp_id, "2026-01-05"), _sig(t1, 0.10, sp_id, "2026-01-05"), _sig(t2, 0.0, sp_id, "2026-01-06"),
        _sig(t0, 0.10, perp_id, "2026-01-05"), _sig(t1, 0.0, perp_id, "2026-01-05"), _sig(t2, 0.0, perp_id, "2026-01-06"),
    ]
    rules = {
        "schema_version": "execution_rules.v1", "price_limit_model": {"enabled": False},
        "defaults": {
            k: {"fee_mode": "notional_rate", "fee_open": 0.0005, "fee_close": 0.0005, "fee_close_today": 0.0005, "margin_rate": 0.2, "tick_size": 0.01}
            for k in ("dated_futures", "spot", "linear_perp")
        },
        "products": {}, "contracts": {},
    }
    res, exec_dir, ctx = _build_utc_nautilus_case(
        tmp_path / "crypto", _base[2], bar_rows=bars, signal_rows=sigs, specs=specs, rules_payload=rules, initial_capital=10_000.0,
    )
    assert res.ok, res.stderr
    log = json.loads((exec_dir / "job" / "runner.log").read_text(encoding="utf-8"))
    assert log["instrument_types"] == {cf_id: "CryptoFuture", sp_id: "CurrencyPair", perp_id: "CryptoPerpetual"}
    rec = read_execution_record(res.record_dir)
    fills = rec.fills.to_pandas()
    cf_buys = fills[(fills["instrument_id"] == cf_id) & (fills["side"] == "BUY")]["qty"].tolist()
    sp_buys = fills[(fills["instrument_id"] == sp_id) & (fills["side"] == "BUY")]["qty"].tolist()
    assert cf_buys == pytest.approx([0.05]) and sp_buys == pytest.approx([0.6666])
    # All positions flat by end of 2026-01-06 (zero fractional dust)
    pos = rec.daily_positions.to_pandas()
    assert pos[pos["session_date"].astype(str) == "2026-01-06"].empty
    imp = import_execution_record(
        res.record_dir, signal_pack=ctx["pack"], snapshot_manifest=ctx["snap"], market_db=ctx["prof"].db_id,
        data_bindings=ctx["bindings"], slot=ctx["slot"], execution_dir=tmp_path / "imp_crypto",
        options=ImportVerificationOptions(initial_capital=10_000.0),
    )
    assert imp.ok, imp.error


def test_c2b_equity_and_fractional_native_chase_strategy(tmp_path: Path, _base: tuple[Any, Any, Path]) -> None:
    """NERE-3174 C2b: stock/ETF maps to Nautilus Equity and ActivePassiveChaseStrategy supports fractional qty."""
    from datetime import date as _date
    from utils.slots.contracts import InstrumentSpec

    t0 = pd.Timestamp("2026-01-05T00:00:00Z")
    eq_id = "SPY.NASDAQ"
    eq_specs = {eq_id: InstrumentSpec(eq_id, "etf", "USD", qty_step=1.0, contract_multiplier=1.0, instrument_kind="spot", venue="NASDAQ", settlement_currency="USD")}
    eq_rules = {
        "schema_version": "execution_rules.v1", "price_limit_model": {"enabled": False},
        "defaults": {"spot": {"fee_mode": "notional_rate", "fee_open": 0.0001, "fee_close": 0.0001, "fee_close_today": 0.0001, "margin_rate": 1.0, "tick_size": 0.01}},
        "products": {}, "contracts": {},
    }
    res_eq, exec_eq, _ = _build_utc_nautilus_case(
        tmp_path / "equity", _base[2], bar_rows=[_bar(t0, eq_id, 500.0, 505.0)], signal_rows=[_sig(t0, 0.5, eq_id, "2026-01-05")],
        specs=eq_specs, rules_payload=eq_rules, currency="USD", market_domain="us_equity", asset_classes=("etf",), exchanges=("NASDAQ",),
        start_date="2026-01-05", end_date="2026-01-05", initial_capital=10_000.0,
    )
    assert res_eq.ok, res_eq.stderr
    assert json.loads((exec_eq / "job" / "runner.log").read_text(encoding="utf-8"))["instrument_types"] == {eq_id: "Equity"}

    cf_id, sp_id = "BTC-20260626.BINANCE", "ETHUSDT.BINANCE"
    specs = {
        cf_id: InstrumentSpec(cf_id, "crypto", "USDT", qty_step=0.001, min_qty=0.001, contract_multiplier=1.0, expiry_date=_date(2026, 6, 26), instrument_kind="dated_futures", venue="BINANCE", settlement_currency="USDT"),
        sp_id: InstrumentSpec(sp_id, "crypto", "USDT", qty_step=0.0001, min_qty=0.0001, contract_multiplier=1.0, instrument_kind="spot", venue="BINANCE", settlement_currency="USDT"),
    }
    rules = {
        "schema_version": "execution_rules.v1", "price_limit_model": {"enabled": False},
        "defaults": {k: {"fee_mode": "notional_rate", "fee_open": 0.0, "fee_close": 0.0, "fee_close_today": 0.0, "margin_rate": 0.2, "tick_size": 0.01} for k in ("dated_futures", "spot")},
        "products": {}, "contracts": {},
    }
    res_ch, _, _ = _build_utc_nautilus_case(
        tmp_path / "chase_frac", _base[2],
        bar_rows=[_bar(t0, cf_id, 50_000.0, 50_000.0), _bar(t0, sp_id, 3_000.0, 3_000.0)],
        signal_rows=[_sig(t0, 0.0, cf_id, "2026-01-05"), _sig(t0, 0.0, sp_id, "2026-01-05")],
        specs=specs, rules_payload=rules, start_date="2026-01-05", end_date="2026-01-05",
        strategy_ref="active_passive_chase:ActivePassiveChaseStrategy",
        strategy_params={"active_contract": cf_id, "passive_contract": sp_id, "qty": 0.025},
    )
    assert res_ch.ok, res_ch.stderr
    assert sorted(read_execution_record(res_ch.record_dir).fills["qty"].to_pylist()) == pytest.approx([0.025, 0.025])


def test_c3_multi_venue_account_isolation_and_delisting_i4_i6(tmp_path: Path, _base: tuple[Any, Any, Path]) -> None:
    """NERE-3174 C3 (I4/I6): VENUE_A crash/liquidation and delisting never contaminate VENUE_B margin or equity."""
    from datetime import date as _date
    from tools.backtest_backends.importer import import_execution_record
    from utils.slots.contracts import InstrumentSpec

    t0, t1 = pd.Timestamp("2026-01-05T00:00:00Z"), pd.Timestamp("2026-01-06T00:00:00Z")
    a_id, b_id = "BTCUSDT.VENUE_A", "ETHUSDT.VENUE_B"
    rules = {
        "schema_version": "execution_rules.v1", "price_limit_model": {"enabled": False},
        "defaults": {"spot": {"fee_mode": "notional_rate", "fee_open": 0.0, "fee_close": 0.0, "fee_close_today": 0.0, "margin_rate": 0.1, "maintenance_margin_rate": 0.08, "tick_size": 0.01}},
        "products": {}, "contracts": {},
    }

    def _run_two_venues(name: str, a_close_d0: float, *, delist_a: bool) -> tuple[dict[str, Any], Any, dict[str, Any]]:
        specs = {
            a_id: InstrumentSpec(a_id, "crypto", "USDT", qty_step=0.01, contract_multiplier=1.0, delisting_date=_date(2026, 1, 5) if delist_a else None, instrument_kind="spot", venue="VENUE_A", settlement_currency="USDT"),
            b_id: InstrumentSpec(b_id, "crypto", "USDT", qty_step=0.01, contract_multiplier=1.0, instrument_kind="spot", venue="VENUE_B", settlement_currency="USDT"),
        }
        bars = [_bar(t0, a_id, 100.0, a_close_d0), _bar(t0, b_id, 100.0, 105.0), _bar(t1, b_id, 105.0, 110.0)]
        if not delist_a:
            bars.append(_bar(t1, a_id, 100.0, 100.0))
        # t0: per-venue equity sizing (10k each, leverage=5x) -> A tw=0.8 opens 400 units (40k notional on 10k VENUE_A equity);
        # B tw=0.5 opens 250 units (25k notional on 10k VENUE_B equity). t1: A post-delist signal rejected, B rebalances to nonzero tw=0.6!
        sigs = [_sig(t0, 0.8, a_id, "2026-01-05"), _sig(t0, 0.5, b_id, "2026-01-05"), _sig(t1, 0.5, a_id, "2026-01-06"), _sig(t1, 0.6, b_id, "2026-01-06")]
        res, exec_dir, ctx = _build_utc_nautilus_case(
            tmp_path / name, _base[2], bar_rows=bars, signal_rows=sigs, specs=specs, rules_payload=rules,
            exchanges=("VENUE_A", "VENUE_B"), initial_capital=20_000.0,
            run_spec_extra={"leverage": 5.0, "venue_capitals": {"VENUE_A": 10_000.0, "VENUE_B": 10_000.0}, "missing_execution_bar_policy": "hold"},
        )
        assert res.ok, res.stderr
        return json.loads((exec_dir / "job" / "runner.log").read_text(encoding="utf-8")), read_execution_record(res.record_dir), ctx

    # Crash run: VENUE_A opens 400 units @ 100 (notional 40k on 10k equity), crashes to 80 (-8k -> eq 2k < maint 2.56k -> liquidated & delisted!)
    log_crash, rec_crash, ctx_crash = _run_two_venues("crash", a_close_d0=80.0, delist_a=True)
    # Control run: VENUE_A stays flat at 100.0 (no liquidation) -> VENUE_B must be bit-for-bit identical even on nonzero t1 rebalance!
    log_ctrl, rec_ctrl, _ = _run_two_venues("ctrl", a_close_d0=100.0, delist_a=False)

    diag_crash = json.loads((tmp_path / "crash" / "exec" / "diagnostics.json").read_text(encoding="utf-8"))
    assert log_crash["venues"] == ["VENUE_A", "VENUE_B"]
    assert log_crash["venue_final_equities"]["VENUE_B"] == pytest.approx(log_ctrl["venue_final_equities"]["VENUE_B"])
    assert log_crash["venue_final_equities"]["VENUE_A"] < 3_000.0
    assert diag_crash["liquidation_count"] == 1
    liq_fills = rec_crash.fills.to_pandas()
    liq_fills = liq_fills[liq_fills["fill_id"].astype(str).str.startswith("liq-close-")]
    assert set(liq_fills["instrument_id"]) == {a_id}
    b_fills_crash = rec_crash.fills.to_pandas().query("instrument_id == @b_id")[["side", "qty", "price"]].reset_index(drop=True)
    b_fills_ctrl = rec_ctrl.fills.to_pandas().query("instrument_id == @b_id")[["side", "qty", "price"]].reset_index(drop=True)
    assert len(b_fills_crash) == 2
    pd.testing.assert_frame_equal(b_fills_crash, b_fills_ctrl)
    # Per-venue equity basis weight check: t0 (A=0.8 on 10k*5, B=0.5 on 10k*5) == 0.0 deviation; t1 (B=0.6 on 11250*5) exact to 0.01 step
    a_t0_qty = float(rec_crash.fills.to_pandas().query("instrument_id == @a_id and timestamp_utc == @t0")["qty"].sum())
    assert abs(a_t0_qty * 100.0 / (10_000.0 * 5.0) - 0.8) == pytest.approx(0.0)
    assert abs(float(b_fills_crash.loc[0, "qty"]) * 100.0 / (10_000.0 * 5.0) - 0.5) == pytest.approx(0.0)
    b_t1_pos = float(b_fills_crash["qty"].sum())
    assert abs(b_t1_pos * 105.0 / (11_250.0 * 5.0) - 0.6) < 2e-5
    # Post-delisting signal on VENUE_A produced rejection, zero ghost fills on 2026-01-06
    a_fills_d1 = rec_crash.fills.to_pandas().query("instrument_id == @a_id and timestamp_utc >= @t1")
    assert a_fills_d1.empty and any(r.get("contract_id") == a_id and r.get("reason") == "delisted" for r in log_crash["rejected_orders"])
    imp = import_execution_record(
        tmp_path / "crash" / "exec" / "execution_record", signal_pack=ctx_crash["pack"],
        snapshot_manifest=ctx_crash["snap"], market_db=ctx_crash["prof"].db_id,
        data_bindings=ctx_crash["bindings"], slot=ctx_crash["slot"], execution_dir=tmp_path / "imp_c3",
        options=ImportVerificationOptions(
            initial_capital=20_000.0, leverage=5.0, allow_close_liquidation=True,
            maintenance_margin_rates={a_id: 0.08, b_id: 0.08},
            venue_by_instrument={a_id: "VENUE_A", b_id: "VENUE_B"},
            venue_capitals={"VENUE_A": 10_000.0, "VENUE_B": 10_000.0},
        ),
    )
    assert imp.ok, imp.error


@pytest.mark.parametrize("l2_format", ["wide", "long"])
def test_c4_l2_orderbook_sweep_depth_shortage_and_i1_future_invariance(
    tmp_path: Path, _base: tuple[Any, Any, Path], l2_format: str
) -> None:
    """NERE-3174 C4 (I1): streaming/window L2 sweeps multiple levels, clips depth shortage, passes importer, and ignores future L2."""
    from tools.backtest_backends.importer import import_execution_record
    from utils.slots.contracts import InstrumentSpec

    t0, t_mid, t1 = pd.Timestamp("2026-01-05T00:00:00Z"), pd.Timestamp("2026-01-05T00:30:00Z"), pd.Timestamp("2026-01-05T01:00:00Z")
    cid = "BTCUSDT.BINANCE"
    specs = {cid: InstrumentSpec(cid, "crypto", "USDT", qty_step=0.1, min_qty=0.1, contract_multiplier=1.0, instrument_kind="spot", venue="BINANCE", settlement_currency="USDT")}
    rules = {
        "schema_version": "execution_rules.v1", "price_limit_model": {"enabled": False},
        "fill_model": {"kind": "l2_orderbook"},
        "defaults": {"spot": {"fee_mode": "notional_rate", "fee_open": 0.0, "fee_close": 0.0, "fee_close_today": 0.0, "margin_rate": 0.5, "tick_size": 0.01}},
        "products": {}, "contracts": {},
    }
    bars = [_bar(t0, cid, 99.0, 102.0), _bar(t1, cid, 102.0, 103.0)]
    # Order at t0 requests 1.2 (120 / 100? target=0.012 * 10000 = 120 / 99 = 1.2) -> sweeps 0.4@100 + 0.4@102 = 0.8 (depth shortage!)
    sigs = [_sig(t0, 0.012, cid, "2026-01-05"), _sig(t1, 0.0, cid, "2026-01-05")]

    def _l2_df(future_bid: float) -> pd.DataFrame:
        if l2_format == "wide":
            return pd.DataFrame([
                {"instrument_id": cid, "timestamp_utc": t0, "sequence": 1, "bid_prices": [99.0], "bid_sizes": [2.0], "ask_prices": [100.0, 102.0], "ask_sizes": [0.4, 0.4]},
                {"instrument_id": cid, "timestamp_utc": t_mid, "sequence": 2, "bid_prices": [98.0], "bid_sizes": [2.0], "ask_prices": [150.0], "ask_sizes": [5.0]},  # noise between events, pruned!
                {"instrument_id": cid, "timestamp_utc": t1, "sequence": 3, "bid_prices": [future_bid, future_bid - 1.0], "bid_sizes": [0.5, 0.5], "ask_prices": [105.0], "ask_sizes": [2.0]},
            ])
        rows = [
            (cid, t0, 1, "bid", 0, 99.0, 2.0), (cid, t0, 1, "ask", 0, 100.0, 0.4), (cid, t0, 1, "ask", 1, 102.0, 0.4),
            (cid, t_mid, 2, "bid", 0, 98.0, 2.0), (cid, t_mid, 2, "ask", 0, 150.0, 5.0),
            (cid, t1, 3, "bid", 0, future_bid, 0.5), (cid, t1, 3, "bid", 1, future_bid - 1.0, 0.5), (cid, t1, 3, "ask", 0, 105.0, 2.0),
        ]
        return pd.DataFrame(rows, columns=["instrument_id", "timestamp_utc", "sequence", "side", "level", "price", "size"])

    res_a, exec_a, ctx_a = _build_utc_nautilus_case(
        tmp_path / f"l2_{l2_format}_a", _base[2], bar_rows=bars, signal_rows=sigs, specs=specs, rules_payload=rules,
        start_date="2026-01-05", end_date="2026-01-05", initial_capital=10_000.0, aux_tables={"orderbook_l2": _l2_df(102.0)},
    )
    res_b, _, _ = _build_utc_nautilus_case(
        tmp_path / f"l2_{l2_format}_b", _base[2], bar_rows=bars, signal_rows=sigs, specs=specs, rules_payload=rules,
        start_date="2026-01-05", end_date="2026-01-05", initial_capital=10_000.0, aux_tables={"orderbook_l2": _l2_df(500.0)},
    )
    assert res_a.ok and res_b.ok, (res_a.stderr, res_b.stderr)
    log_a = json.loads((exec_a / "job" / "runner.log").read_text(encoding="utf-8"))
    assert log_a["l2_enabled"] is True and log_a["l2_snapshots_loaded"] == 2  # t_mid pruned!
    fills_a = read_execution_record(res_a.record_dir).fills.to_pandas()
    fills_b = read_execution_record(res_b.record_dir).fills.to_pandas()
    # t0 BUY: swept 0.4@100 + 0.4@102 = 0.8 @ VWAP 101.0 (depth shortage clipped 1.2 -> 0.8), invariant to future t1 mutation!
    assert float(fills_a.loc[0, "qty"]) == pytest.approx(0.8) and float(fills_a.loc[0, "price"]) == pytest.approx(101.0)
    assert float(fills_b.loc[0, "qty"]) == pytest.approx(0.8) and float(fills_b.loc[0, "price"]) == pytest.approx(101.0)
    # t1 SELL of 0.8 sweeps 0.5@102 + 0.3@101 = VWAP (51 + 30.3)/0.8 = 101.625
    assert float(fills_a.loc[1, "qty"]) == pytest.approx(0.8) and float(fills_a.loc[1, "price"]) == pytest.approx(101.625)
    imp = import_execution_record(
        res_a.record_dir, signal_pack=ctx_a["pack"], snapshot_manifest=ctx_a["snap"],
        market_db=ctx_a["prof"].db_id, data_bindings=ctx_a["bindings"], slot=ctx_a["slot"],
        execution_dir=tmp_path / f"imp_c4_{l2_format}",
        options=ImportVerificationOptions(initial_capital=10_000.0, fill_model="l2_orderbook"),
    )
    assert imp.ok, imp.error


@pytest.mark.parametrize(
    ("mut", "err_sub"),
    [
        ({"carry_model_kind": "funding_rate"}, "crypto_perp_native"),
        ({"margin_model_kind": "isolated_cross_mmr"}, "crypto_perp_native"),
        ({"liquidation_price_source": "mark_price"}, "crypto_perp_native"),
        ({"contract_override": {"instrument_kind": "inverse_perp"}}, "inverse_perp"),
        ({"contract_override": {"instrument_kind": "option"}}, "option"),
        ({"contract_override": {"pnl_model": "inverse"}}, "inverse"),
        ({"fill_model_kind": "bar_close"}, "fill_model_kind"),
    ],
)
def test_c5_runner_direct_fail_closed_native_boundaries(
    tmp_path: Path, _b2_b3_job: Path, mut: dict[str, Any], err_sub: str
) -> None:
    """NERE-3174 C5: runner itself fails closed on funding_rate, mark-price/isolated MMR, inverse_perp, option, pnl_model='inverse'."""
    exec_dir, job_dir, _, _ = _clone_job(_b2_b3_job, tmp_path)
    sp = job_dir / "run_spec.json"
    spec = json.loads(sp.read_text(encoding="utf-8"))
    if "contract_override" in mut:
        spec["contracts"][0].update(mut["contract_override"])
    else:
        spec.update(mut)
    sp.write_text(json.dumps(spec), encoding="utf-8")
    proc = subprocess.run([_nautilus_python(), str(_RUNNER_PATH), "--job", str(job_dir)], capture_output=True, text=True)
    assert proc.returncode == EXIT_CONFIG_ERROR and err_sub in proc.stderr and not (exec_dir / "execution_record").exists()


_R1_T0 = pd.Timestamp("2026-01-05T00:00:00Z")
_R1_T1 = _R1_T0 + pd.Timedelta(hours=1)
_R1_T2 = _R1_T0 + pd.Timedelta(days=1)
_R1_SYN, _R1_SYN2 = "SYNUSDT.BINANCE", "SYN2USDT.BINANCE"


def _review_spot(cid: str, venue: str = "BINANCE", **kwargs: Any) -> Any:
    from utils.slots.contracts import InstrumentSpec
    return InstrumentSpec(
        cid, "crypto", "USDT", qty_step=0.1, venue=venue,
        instrument_kind="spot", settlement_currency="USDT", **kwargs,
    )


def _review_book(cid: str, ts: pd.Timestamp, seq: int, bid_size: float = 5.0, ask_price: float = 100.0) -> dict[str, Any]:
    return dict(
        instrument_id=cid, timestamp_utc=ts, sequence=seq,
        bid_prices=[99.0], bid_sizes=[bid_size], ask_prices=[ask_price], ask_sizes=[5.0],
    )


def _review_run(
    path: Path, base: tuple[Any, Any, Path], specs: dict[str, Any], bars: list[tuple[pd.Timestamp, str]],
    sigs: list[dict[str, Any]], books: list[dict[str, Any]] | None = None, mode: str = "bar_open", **kw: Any,
) -> tuple[LaunchResult, Path, dict[str, Any]]:
    rule = dict(fee_mode="notional_rate", fee_open=0.0, fee_close=0.0, fee_close_today=0.0, margin_rate=0.2, tick_size=0.01)
    rules = dict(
        schema_version="execution_rules.v1", price_limit_model={"enabled": False},
        defaults=dict.fromkeys(("spot", "dated_futures"), rule), products={}, contracts={}, fill_model={"kind": mode},
    )
    kw.setdefault("end_date", "2026-01-05")
    return _build_utc_nautilus_case(
        path, base[2], specs=specs, bar_rows=[_bar(t, c) for t, c in bars], signal_rows=sigs,
        rules_payload=rules, aux_tables=None if books is None else {"orderbook_l2": pd.DataFrame(books)}, **kw,
    )


def _review_fills(res: LaunchResult) -> list[dict[str, Any]]:
    assert res.ok, res.stderr
    return read_execution_record(res.record_dir).fills.to_pylist()


def _review_chase(a: str, b: str) -> dict[str, Any]:
    return dict(
        strategy_ref="active_passive_chase:ActivePassiveChaseStrategy",
        strategy_params={"active_contract": a, "passive_contract": b, "qty": 0.8},
    )


@pytest.mark.parametrize("l2_format", ["wide", "long"])
def test_r1_p0_1_l2_late_book_cannot_fill_earlier_signal(
    tmp_path: Path, _base: tuple[Any, Any, Path], l2_format: str
) -> None:
    """NERE-3174 Gate1-R1 P0-1 (C4/I1): L2 book with available_at_utc > T0 cannot fill an order at T0."""
    def _to_books(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if l2_format == "wide":
            return rows
        out: list[dict[str, Any]] = []
        for r in rows:
            for side, p_k, s_k in (("bid", "bid_prices", "bid_sizes"), ("ask", "ask_prices", "ask_sizes")):
                for lvl, (px, sz) in enumerate(zip(r[p_k], r[s_k])):
                    out.append(dict(
                        instrument_id=r["instrument_id"], timestamp_utc=r["timestamp_utc"],
                        available_at_utc=r["available_at_utc"], sequence=r["sequence"],
                        side=side, level=lvl, price=px, size=sz,
                    ))
        return out

    # Case A: only late book at T0+1ns -> no fill at T0
    b0 = dict(_review_book(_R1_SYN, _R1_T0, 1), available_at_utc=_R1_T0 + pd.Timedelta(1, "ns"))
    b1 = dict(_review_book(_R1_SYN, _R1_T1, 2), available_at_utc=_R1_T1)
    res, _, _ = _review_run(
        tmp_path / "no_prev", _base, {_R1_SYN: _review_spot(_R1_SYN)}, [(_R1_T0, _R1_SYN), (_R1_T1, _R1_SYN)],
        [_sig(_R1_T0, 0.02, _R1_SYN)], books=_to_books([b0, b1]), mode="l2_orderbook",
    )
    assert all(f["timestamp_utc"] > _R1_T0 for f in _review_fills(res))
    # Case B: causally visible prior book @ 95.0 (T0) + late book @ 100.0 (T1+1ns) -> T1 fills strictly at 95.0, T1+1h at 100.0
    t_next = _R1_T1 + pd.Timedelta(hours=1)
    b_prev = dict(_review_book(_R1_SYN, _R1_T0, 1, ask_price=95.0), available_at_utc=_R1_T0)
    b_late = dict(_review_book(_R1_SYN, _R1_T1, 2, ask_price=100.0), available_at_utc=_R1_T1 + pd.Timedelta(1, "ns"))
    res_b, _, _ = _review_run(
        tmp_path / "with_prev", _base, {_R1_SYN: _review_spot(_R1_SYN)},
        [(_R1_T0, _R1_SYN), (_R1_T1, _R1_SYN), (t_next, _R1_SYN)],
        [_sig(_R1_T1, 0.02, _R1_SYN), _sig(t_next, 0.04, _R1_SYN)],
        books=_to_books([b_prev, b_late]), mode="l2_orderbook",
    )
    fills_b = _review_fills(res_b)
    assert [f["price"] for f in fills_b] == pytest.approx([95.0, 100.0])


def test_r1_p0_2_fractional_crypto_future_settles_at_real_expiry(tmp_path: Path, _base: tuple[Any, Any, Path]) -> None:
    """NERE-3174 Gate1-R1/R2 P0-2 (C2/I6): CryptoFuture settles at contract UTC expiry clock and passes importer."""
    from datetime import date as _date
    from tools.backtest_backends.importer import import_execution_record
    from utils.slots.contracts import InstrumentSpec

    cid = "SYN-20260105.BINANCE"
    spec = InstrumentSpec(
        cid, "crypto", "USDT", qty_step=0.001, venue="BINANCE",
        instrument_kind="dated_futures", settlement_currency="USDT", expiry_date=_date(2026, 1, 5),
    )
    exp_bar_ts = _R1_T2 - pd.Timedelta(hours=1)
    res, _, ctx = _review_run(
        tmp_path, _base, {cid: spec}, [(_R1_T0, cid), (exp_bar_ts, cid), (_R1_T2, cid)], [_sig(_R1_T0, 0.03, cid)],
        end_date="2026-01-06",
    )
    fills = _review_fills(res)
    assert [f["side"] for f in fills] == ["BUY", "SELL"]
    assert [f["qty"] for f in fills] == pytest.approx([3.0, 3.0])
    assert fills[-1]["timestamp_utc"] == _R1_T2 - pd.Timedelta(seconds=1)
    for req_open in (False, True):
        imp = import_execution_record(
            res.record_dir, signal_pack=ctx["pack"], snapshot_manifest=ctx["snap"],
            market_db=ctx["prof"].db_id, data_bindings=ctx["bindings"], slot=ctx["slot"],
            execution_dir=tmp_path / f"imp_exp_{req_open}",
            options=ImportVerificationOptions(initial_capital=10_000.0, require_exact_open=req_open),
        )
        assert imp.ok, f"require_exact_open={req_open}: {imp.error}"


@pytest.mark.parametrize("bid_size_a", [5.0, 0.0])
def test_r1_p0_3_l2_deferred_exit_does_not_block_other_venue(
    tmp_path: Path, _base: tuple[Any, Any, Path], bid_size_a: float
) -> None:
    """NERE-3174 Gate1-R1 P0-3 (C3/I6): deferred/unfilled exit on VENUE_A never blocks same-root entry on VENUE_B."""
    a, b = "SYNUSDT.VENUE_A", "SYNUSDT.VENUE_B"
    specs = {a: _review_spot(a, "VENUE_A", product_root="SYN"), b: _review_spot(b, "VENUE_B", product_root="SYN")}
    books = [_review_book(a, _R1_T0, 1), _review_book(b, _R1_T0, 1), _review_book(a, _R1_T1, 2, bid_size_a), _review_book(b, _R1_T1, 2)]
    res, _, _ = _review_run(
        tmp_path, _base, specs, [(t, c) for t in (_R1_T0, _R1_T1) for c in (a, b)],
        [_sig(_R1_T0, 0.04, a), _sig(_R1_T1, 0.0, a), _sig(_R1_T1, 0.04, b)],
        books=books, mode="l2_orderbook", exchanges=("VENUE_A", "VENUE_B"),
    )
    assert any(f["instrument_id"] == b and f["side"] == "BUY" for f in _review_fills(res))


def test_r1_p0_4_multi_venue_weights_reconcile(tmp_path: Path, _base: tuple[Any, Any, Path]) -> None:
    """NERE-3174 Gate1-R1/R2 P0-4 (C3/I5): multi-venue target_weight uses per-venue equity (v_eq) basis with 0.0 deviation."""
    from tools.backtest_backends.importer import import_execution_record

    a, b = "SYNUSDT.VENUE_A", "SYN2USDT.VENUE_B"
    specs = {a: _review_spot(a, "VENUE_A"), b: _review_spot(b, "VENUE_B")}
    res, _, ctx = _review_run(
        tmp_path / "exec", _base, specs, [(_R1_T0, a), (_R1_T0, b)],
        [_sig(_R1_T0, 0.1, a), _sig(_R1_T0, 0.1, b)], exchanges=("VENUE_A", "VENUE_B"),
    )
    assert res.ok, res.stderr
    fills = _review_fills(res)
    assert len(fills) == 2
    for f in fills:
        assert abs(f["qty"] * f["price"] / 5_000.0 - 0.1) == pytest.approx(0.0)
    imp = import_execution_record(
        res.record_dir, signal_pack=ctx["pack"], snapshot_manifest=ctx["snap"], market_db=ctx["prof"].db_id,
        data_bindings=ctx["bindings"], slot=ctx["slot"], execution_dir=tmp_path / "import",
        options=ImportVerificationOptions(initial_capital=10_000.0),
    )
    assert imp.ok, imp.error


def test_r1_p0_5_native_chase_hedges_every_l2_partial_fill(tmp_path: Path, _base: tuple[Any, Any, Path]) -> None:
    """NERE-3174 Gate1-R1 P0-5 (C4/I6): ActivePassiveChaseStrategy handles multi-level L2 partial fills without unexpected_fill."""
    book = dict(_review_book(_R1_SYN, _R1_T0, 1), ask_prices=[100.0, 102.0], ask_sizes=[0.4, 0.4])
    res, _, _ = _review_run(
        tmp_path, _base, {c: _review_spot(c) for c in (_R1_SYN, _R1_SYN2)},
        [(_R1_T0, c) for c in (_R1_SYN, _R1_SYN2)], [_sig(_R1_T0, 0.0, c) for c in (_R1_SYN, _R1_SYN2)],
        books=[book, _review_book(_R1_SYN2, _R1_T0, 1)], mode="l2_orderbook", **_review_chase(_R1_SYN, _R1_SYN2),
    )
    fills = _review_fills(res)
    for cid, side in ((_R1_SYN, "BUY"), (_R1_SYN2, "SELL")):
        assert sum(f["qty"] for f in fills if f["instrument_id"] == cid and f["side"] == side) == pytest.approx(0.8)


def test_r1_p0_6_native_chase_cannot_trade_delisted_leg(tmp_path: Path, _base: tuple[Any, Any, Path]) -> None:
    """NERE-3174 Gate1-R1 P0-6 (C3/I4): native strategy enforces delisting lifecycle even when price_limits_enabled=False."""
    from datetime import date as _date

    specs = {_R1_SYN: _review_spot(_R1_SYN, delisting_date=_date(2026, 1, 5)), _R1_SYN2: _review_spot(_R1_SYN2)}
    res, _, _ = _review_run(
        tmp_path, _base, specs, [(_R1_T2, c) for c in specs],
        [_sig(_R1_T2, 0.0, c, "2026-01-06") for c in specs],
        start_date="2026-01-06", end_date="2026-01-06", **_review_chase(_R1_SYN, _R1_SYN2),
    )
    assert not _review_fills(res)


def test_r1_p1_1_native_l2_emits_full_verified_window(tmp_path: Path, _base: tuple[Any, Any, Path]) -> None:
    """NERE-3270 (C4/I1): native strategy streams all L2 snapshots inside verified window and drops out-of-window rows."""
    books = [_review_book(_R1_SYN, _R1_T0 + pd.Timedelta(seconds=i), i + 1) for i in range(1000)]
    books.append(_review_book(_R1_SYN2, _R1_T0, 1))
    res, exec_dir, _ = _review_run(
        tmp_path, _base, {c: _review_spot(c) for c in (_R1_SYN, _R1_SYN2)},
        [(_R1_T0, c) for c in (_R1_SYN, _R1_SYN2)], [_sig(_R1_T0, 0.0, c) for c in (_R1_SYN, _R1_SYN2)],
        books=books, mode="l2_orderbook", **_review_chase(_R1_SYN, _R1_SYN2),
    )
    assert res.ok, res.stderr
    log = json.loads((exec_dir / "job" / "runner.log").read_text(encoding="utf-8"))
    assert log["l2_enabled"] is True and log["l2_snapshots_loaded"] == 1001
    assert log["runner_contract_version"] == 2


def test_r1_p1_2_bar_open_does_not_consume_aux_book_and_bar_close_fails_closed(
    tmp_path: Path, _base: tuple[Any, Any, Path]
) -> None:
    """NERE-3174 Gate1-R1 P1-2: bar_open ignores aux orderbook_l2; unsupported bar_close fails closed."""
    res, exec_dir, _ = _review_run(
        tmp_path / "bar_open", _base, {_R1_SYN: _review_spot(_R1_SYN)}, [(_R1_T0, _R1_SYN)],
        [_sig(_R1_T0, 0.01, _R1_SYN)], books=[_review_book(_R1_SYN, _R1_T0, 1, ask_price=102.0)],
    )
    assert [f["price"] for f in _review_fills(res)] == pytest.approx([100.0])
    assert json.loads((exec_dir / "job" / "runner.log").read_text(encoding="utf-8"))["l2_enabled"] is False
    from tools.backtest_backends.registry import BacktestBackendError

    with pytest.raises(BacktestBackendError, match="fill_model"):
        _review_run(
            tmp_path / "bar_close", _base, {_R1_SYN: _review_spot(_R1_SYN)}, [(_R1_T0, _R1_SYN)],
            [_sig(_R1_T0, 0.01, _R1_SYN)], mode="bar_close",
        )


def test_expiry_uses_contract_clock(tmp_path: Path, _base: tuple[Any, Any, Path]) -> None:
    """NERE-3174 Gate1-R2 P0-1 (C2/I6): CryptoFuture settles at UTC contract expiry clock, not last available bar end."""
    from datetime import date as _date
    from utils.slots.contracts import InstrumentSpec

    cid = "SYN-20260105.BINANCE"
    spec = InstrumentSpec(
        cid, "crypto", "USDT", qty_step=0.001, venue="BINANCE",
        instrument_kind="dated_futures", settlement_currency="USDT",
        expiry_date=_date(2026, 1, 5),
    )
    res, _, _ = _review_run(
        tmp_path, _base, {cid: spec}, [(_R1_T0, cid), (_R1_T2, cid)],
        [_sig(_R1_T0, 0.03, cid)], end_date="2026-01-06",
    )
    fills = _review_fills(res)
    assert [(f["side"], f["qty"]) for f in fills] == [("BUY", 3.0), ("SELL", 3.0)]
    assert fills[-1]["timestamp_utc"] == _R1_T2 - pd.Timedelta(seconds=1)


def test_l2_late_sequence_cannot_skip_visible_book(tmp_path: Path, _base: tuple[Any, Any, Path]) -> None:
    """NERE-3174 Gate1-R2 P0-2 (C4/I1): out-of-order late available_at_utc on seq 2 cannot hide visible seq 3."""
    cid, t0, t1 = _R1_SYN, _R1_T0, _R1_T1
    mid = t0 + pd.Timedelta(minutes=30)
    late = t1 + pd.Timedelta(hours=1, nanoseconds=1)
    books = [
        dict(_review_book(cid, t0, 1, ask_price=95.0), available_at_utc=t0),
        dict(_review_book(cid, mid, 2, ask_price=100.0), available_at_utc=late),
        dict(_review_book(cid, t1, 3, ask_price=101.0), available_at_utc=t1),
    ]
    res, _, _ = _review_run(
        tmp_path, _base, {cid: _review_spot(cid)}, [(t0, cid), (t1, cid)],
        [_sig(t1, 0.02, cid)], books=books, mode="l2_orderbook",
    )
    assert [f["price"] for f in _review_fills(res)] == pytest.approx([101.0])


def test_c3_healthy_venue_nonzero_rebalance(
    tmp_path: Path, _base: tuple[Any, Any, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """NERE-3174 Gate1-R2 P0-3 (C3/I5/I6): healthy VENUE_B nonzero rebalance stays isolated from VENUE_A crash."""
    original = _sig

    def signal(ts: Any, tw: float, cid: str = "RB2605.SHFE", sess: str = "2026-01-05", **kwargs: Any) -> dict[str, Any]:
        if cid == "ETHUSDT.VENUE_B" and sess == "2026-01-06":
            tw = 0.6
        return original(ts, tw, cid, sess, **kwargs)

    c3 = test_c3_multi_venue_account_isolation_and_delisting_i4_i6
    monkeypatch.setitem(c3.__globals__, "_sig", signal)
    c3(tmp_path, _base)


def test_native_chase_finalizes_quantized_order(tmp_path: Path, _base: tuple[Any, Any, Path]) -> None:
    """NERE-3174 Gate1-R2 P0-4 (I6): ActivePassiveChaseStrategy tracks quantized order quantity to finalize hedge."""
    a, b, ts = _R1_SYN, _R1_SYN2, _R1_T0
    chase = _review_chase(a, b)
    chase["strategy_params"]["qty"] = 0.84
    res, _, _ = _review_run(
        tmp_path, _base, {c: _review_spot(c) for c in (a, b)},
        [(ts, c) for c in (a, b)], [_sig(ts, 0.0, c) for c in (a, b)], **chase,
    )
    fills = {f["side"]: f["qty"] for f in _review_fills(res)}
    assert fills == {"BUY": 0.8, "SELL": 0.8}


@pytest.mark.parametrize("append_future", [False, True])
def test_expiry_l2_fill_ignores_post_expiry_book(
    tmp_path: Path, _base: tuple[Any, Any, Path], append_future: bool
) -> None:
    """NERE-3174 Gate1-R3 P0 (C2/C4, I1/I6): post-expiry L2 book cannot evict pre-expiry bid or alter expiry fill."""
    from datetime import date as _date
    from utils.slots.contracts import InstrumentSpec

    cid, t0, t2 = "SYN-20260105.BINANCE", _R1_T0, _R1_T2
    spec = InstrumentSpec(
        cid, "crypto", "USDT", qty_step=0.001, venue="BINANCE",
        instrument_kind="dated_futures", settlement_currency="USDT",
        expiry_date=_date(2026, 1, 5),
    )
    books = [
        _review_book(cid, t0, 1),
        dict(_review_book(cid, t2 - pd.Timedelta(seconds=2), 2), bid_prices=[97.0]),
    ]
    if append_future:
        books.append(dict(_review_book(cid, t2, 3), bid_prices=[98.0]))
    res, _, _ = _review_run(
        tmp_path, _base, {cid: spec}, [(t0, cid), (t2, cid)],
        [_sig(t0, 0.03, cid)], books=books, mode="l2_orderbook", end_date="2026-01-06",
    )
    expiry = _review_fills(res)[-1]
    assert (expiry["side"], expiry["qty"], expiry["price"]) == ("SELL", 3.0, 97.0)
    assert expiry["timestamp_utc"] == t2 - pd.Timedelta(seconds=1)


def test_nere3270_three_step_slippage_exact_arithmetic_and_flat_bar_importer(
    tmp_path: Path, _base: tuple[Any, Any, Path]
) -> None:
    """NERE-3270 CE#1+#2: BUY/SELL 10bp on flat bar O=H=L=C=100 yields 100.1/99.9, slip=2.0 (not 2.002), passes importer."""
    from tools.backtest_backends.importer import ImportCheckId, import_execution_record
    from utils.slots.contracts import InstrumentSpec

    cid = "SYN-202605.BINANCE"
    spec = InstrumentSpec(
        cid, "futures", "USDT", contract_multiplier=10.0, qty_step=1.0, venue="BINANCE",
        instrument_kind="dated_futures", settlement_currency="USDT", product_root="SYN",
    )
    t0, t1 = _R1_T0, _R1_T1
    rule = dict(fee_mode="notional_rate", fee_open=0.0005, fee_close=0.0005, fee_close_today=0.001, margin_rate=0.2, tick_size=0.01)
    rules = dict(
        schema_version="execution_rules.v1", price_limit_model={"enabled": False},
        defaults={"dated_futures": rule}, products={}, contracts={}, fill_model={"kind": "bar_open"},
    )
    # initial_capital=10_000, mult=10, px=100 -> tw=0.20 => qty=2 lots BUY at t0, then tw=0.0 => qty=2 lots SELL at t1 (same session -> close_today!).
    res, exec_dir, ctx = _build_utc_nautilus_case(
        tmp_path / "run", _base[2], specs={cid: spec},
        bar_rows=[_bar(t0, cid, o=100.0, c=100.0), _bar(t1, cid, o=100.0, c=100.0)],
        signal_rows=[_sig(t0, 0.2, cid), _sig(t1, 0.0, cid)],
        rules_payload=rules, end_date="2026-01-05", run_spec_extra={"slippage_rate": 0.001},
    )
    assert res.ok, res.stderr
    rec = read_execution_record(res.record_dir)
    fills = rec.fills.to_pylist()
    assert [(f["side"], f["qty"]) for f in fills] == [("BUY", 2.0), ("SELL", 2.0)]
    assert [f["price"] for f in fills] == pytest.approx([100.1, 99.9], abs=1e-12)
    # Pure commission on settled price with CN close_today split preserved (open 5bp on 100.1, close_today 10bp on 99.9).
    exp_fee_buy = 2.0 * 100.1 * 10.0 * 0.0005
    exp_fee_sell = 2.0 * 99.9 * 10.0 * 0.001
    assert [f["fee"] for f in fills] == pytest.approx([exp_fee_buy, exp_fee_sell], abs=1e-12)
    costs = rec.costs.to_pylist()
    assert costs[0]["commission"] == pytest.approx(exp_fee_buy + exp_fee_sell, abs=1e-12)
    # Exact 2.0 + 2.0 = 4.0 (never 2.002 + 1.998 distortion, never double-deducted).
    assert costs[0]["slippage"] == pytest.approx(4.0, abs=1e-12)
    assert rec.equity["equity"][0].as_py() == pytest.approx(10_000.0 - 4.0 - exp_fee_buy - exp_fee_sell, abs=1e-9)

    imp_ok = import_execution_record(
        res.record_dir, signal_pack=ctx["pack"], snapshot_manifest=ctx["snap"], market_db=ctx["prof"].db_id,
        data_bindings=ctx["bindings"], slot=ctx["slot"], execution_dir=tmp_path / "imp_ok",
        options=ImportVerificationOptions(
            initial_capital=10_000.0, fill_model="bar_open", slippage_rate=0.001, weight_tolerance=0.05,
        ),
    )
    assert imp_ok.ok, imp_ok.error
    # Zero slippage on importer fails closed when record has 10bp slippage on flat bar.
    imp_no_slip = import_execution_record(
        res.record_dir, signal_pack=ctx["pack"], snapshot_manifest=ctx["snap"], market_db=ctx["prof"].db_id,
        data_bindings=ctx["bindings"], slot=ctx["slot"], execution_dir=tmp_path / "imp_no_slip",
        options=ImportVerificationOptions(
            initial_capital=10_000.0, fill_model="bar_open", slippage_rate=0.0, weight_tolerance=0.05,
        ),
    )
    assert not imp_no_slip.ok and imp_no_slip.failed_check_id == ImportCheckId.FILL_OUTSIDE_BAR_RANGE.value


@pytest.mark.parametrize("delta", [0.0, 50.0], ids=["zero_gap", "gap_plus_50"])
def test_nere3270_futures_roll_gap_invariance_with_slippage_i3(
    tmp_path: Path, _base: tuple[Any, Any, Path], delta: float
) -> None:
    """NERE-3270 CE#3 (I3): non-zero futures roll gap delta=+50 causes zero spurious PnL jump under 3-step slippage."""
    from tools.backtest_backends.importer import import_execution_record
    from utils.slots.contracts import InstrumentSpec

    a, b = "SYN2605.BINANCE", "SYN2610.BINANCE"
    specs = {
        c: InstrumentSpec(
            c, "futures", "USDT", contract_multiplier=10.0, qty_step=1.0, venue="BINANCE",
            instrument_kind="dated_futures", settlement_currency="USDT", product_root="SYN",
        )
        for c in (a, b)
    }
    t0, t1 = _R1_T0, _R1_T2
    slip = 0.001
    p_a, p_b = 100.0, 100.0 + delta
    rule = dict(fee_mode="per_lot", fee_open=0.0, fee_close=0.0, fee_close_today=0.0, margin_rate=0.2, tick_size=0.01)
    rules = dict(
        schema_version="execution_rules.v1", price_limit_model={"enabled": False},
        defaults={"dated_futures": rule}, products={}, contracts={}, fill_model={"kind": "bar_open"},
    )
    # initial_capital=10_000, mult=10: tw_a=0.20 -> 2 lots A on day 0; roll to 2 lots B on day 1.
    tw_b = (2.0 * p_b * 10.0) / 10_000.0 + 0.01
    res, _, ctx = _build_utc_nautilus_case(
        tmp_path, _base[2], specs=specs,
        bar_rows=[
            _bar(t0, a, o=p_a, c=p_a), _bar(t0, b, o=p_b, c=p_b),
            _bar(t1, a, o=p_a, c=p_a), _bar(t1, b, o=p_b, c=p_b),
        ],
        signal_rows=[
            _sig(t0, 0.2, a, "2026-01-05"), _sig(t0, 0.0, b, "2026-01-05"),
            _sig(t1, 0.0, a, "2026-01-06"), _sig(t1, tw_b, b, "2026-01-06"),
        ],
        rules_payload=rules, end_date="2026-01-06", run_spec_extra={"slippage_rate": slip},
    )
    assert res.ok, res.stderr
    rec = read_execution_record(res.record_dir)
    imp = import_execution_record(
        res.record_dir, signal_pack=ctx["pack"], snapshot_manifest=ctx["snap"], market_db=ctx["prof"].db_id,
        data_bindings=ctx["bindings"], slot=ctx["slot"], execution_dir=tmp_path / "imp",
        options=ImportVerificationOptions(
            initial_capital=10_000.0, fill_model="bar_open", slippage_rate=slip, weight_tolerance=0.05,
        ),
    )
    assert imp.ok, imp.error

    fills = rec.fills.to_pylist()
    assert [(f["instrument_id"], f["side"], f["qty"]) for f in fills] == [(a, "BUY", 2.0), (a, "SELL", 2.0), (b, "BUY", 2.0)]
    assert [f["price"] for f in fills] == pytest.approx([p_a * (1.0 + slip), p_a * (1.0 - slip), p_b * (1.0 + slip)], abs=1e-12)
    slip_a = 2.0 * p_a * 10.0 * slip
    slip_b = 2.0 * p_b * 10.0 * slip
    assert rec.costs["slippage"].to_pylist() == pytest.approx([slip_a, slip_a + slip_b], abs=1e-12)
    assert rec.costs["commission"].to_pylist() == pytest.approx([0.0, 0.0], abs=1e-12)
    # Day 1 PnL equals strictly -(slip_a + slip_b) with ZERO spurious roll-gap jump regardless of delta.
    assert rec.equity["pnl"].to_pylist() == pytest.approx([-slip_a, -(slip_a + slip_b)], abs=1e-9)
    assert rec.equity["pnl"][1].as_py() + (slip_a + slip_b) == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize(
    ("inject_oob_and_perturb", "shared_availability"),
    [(False, False), (True, False), (False, True)],
    ids=["clean_window", "perturbed_future_and_oob", "shared_availability"],
)
def test_nere3270_native_l2_intraday_window_and_prefix_invariance_i1(
    tmp_path: Path, _base: tuple[Any, Any, Path], monkeypatch: pytest.MonkeyPatch,
    inject_oob_and_perturb: bool, shared_availability: bool,
) -> None:
    """NERE-3270 CE#4 (I1): native strategy gets full intraday L2 in window, zero out-of-window leaks, prefix-invariant fills."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from tools.backtest_backends.importer import import_execution_record
    from tools.backtest_backends.nautilus import adapter as na

    sroot = tmp_path / "strategies"
    sroot.mkdir()
    (sroot / "intraday_l2.py").write_text(
        "from nautilus_trader.model import enums as ne\n"
        "from nautilus_trader.trading.strategy import Strategy, StrategyConfig\n"
        "class IntradayL2Strategy(Strategy):\n"
        "    def __init__(self, ctx, params):\n"
        "        super().__init__(StrategyConfig())\n"
        "        self._c, self._p = ctx, params\n"
        "        self._cid = params['contract']\n"
        "        self._trigger_ns = int(params['trigger_ns'])\n"
        "        self._win_lo, self._win_hi = int(params['win_lo']), int(params['win_hi'])\n"
        "        self._sent = False\n"
        "        self.runtime_error = None\n"
        "    def on_start(self):\n"
        "        self.subscribe_order_book_deltas(self._c['c2id'][self._cid], ne.BookType.L2_MBP)\n"
        "    def on_order_book_deltas(self, deltas):\n"
        "        ts = int(deltas.ts_init)\n"
        "        if not (self._win_lo <= ts < self._win_hi):\n"
        "            self.runtime_error = f'out_of_window_l2:{ts}'\n"
        "            raise RuntimeError(self.runtime_error)\n"
        "        if not self._sent and ts == self._trigger_ns:\n"
        "            self._sent = True\n"
        "            o = self.order_factory.market(self._c['c2id'][self._cid], ne.OrderSide.BUY, self._c['make_qty'](self._cid, 2.0), ne.TimeInForce.IOC)\n"
        "            self._c['register_attribution'](o.client_order_id, 'l2_leg', None)\n"
        "            self.submit_order(o)\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(na, "STRATEGIES_DIR", sroot)

    cid = _R1_SYN
    t0 = _R1_T0
    win_lo, win_hi = int(t0.value), int((t0 + pd.Timedelta(days=1)).value)
    t_mid1 = t0 + pd.Timedelta(seconds=10)
    t_trig = t0 + pd.Timedelta(seconds=20)
    t_fut = t0 + pd.Timedelta(seconds=30)

    base_books = [
        _review_book(cid, t0, 1, ask_price=100.0),
        _review_book(cid, t_mid1, 2, ask_price=101.0),
        _review_book(cid, t_trig, 3, ask_price=100.0),
        _review_book(cid, t_fut, 4, ask_price=9999.0 if inject_oob_and_perturb else 102.0),
    ]
    if shared_availability and not inject_oob_and_perturb:
        base_books = [
            dict(book, available_at_utc=t_trig if book["sequence"] == 2 else book["timestamp_utc"])
            for book in base_books
        ]
    if inject_oob_and_perturb:
        # Stage job without launching first so we run Nautilus only once after injecting pre/post-window OOB rows.
        captured: list[tuple[Path, Path]] = []

        def _stage_and_inject(ad: Any, **kw: Any) -> LaunchResult:
            exec_d = Path(kw["execution_dir"])
            job_d = exec_d / "job"
            job_d.mkdir(parents=True, exist_ok=True)
            payload = {
                "backend_id": ad.backend_id.value, "run_key": "oob-stage",
                "bundle_hash": kw["bundle_hash"], "snapshot_manifest_sha256": kw["snapshot_manifest_sha256"],
                "output_record_dir": str(exec_d / "execution_record"), "run_spec": dict(kw["run_spec"]),
            }
            ad.prepare_job(job_d, payload, dict(kw.get("inputs") or {}))
            spec_p = json.loads((job_d / "run_spec.json").read_text(encoding="utf-8"))
            l2_p = job_d / spec_p["aux_tables"]["orderbook_l2"]["path"]
            orig_tbl = pq.read_table(l2_p)
            oob_books = [
                _review_book(cid, t0 - pd.Timedelta(seconds=5), 0, ask_price=88.0),
                *base_books,
                _review_book(cid, pd.Timestamp(win_hi, tz="UTC"), 5, ask_price=999.0),
            ]
            pq.write_table(pa.Table.from_pandas(pd.DataFrame(oob_books), schema=orig_tbl.schema, preserve_index=False), l2_p)
            proc = subprocess.run([_nautilus_python(), str(_RUNNER_PATH), "--job", str(job_d)], capture_output=True, text=True)
            assert proc.returncode == 0, proc.stderr
            captured.append((exec_d, job_d))
            return LaunchResult(True, ad.backend_id, 0, "oob-stage", False, exec_d / "execution_record")

        monkeypatch.setattr(sys.modules[__name__], "launch_backend", _stage_and_inject)
    res, exec_dir, ctx = _review_run(
        tmp_path / "run", _base, {cid: _review_spot(cid)}, [(t0, cid)], [_sig(t0, 0.0, cid)],
        books=base_books, mode="l2_orderbook",
        strategy_ref="intraday_l2:IntradayL2Strategy",
        strategy_params={"contract": cid, "trigger_ns": int(t_trig.value), "win_lo": win_lo, "win_hi": win_hi},
        run_spec_extra={"slippage_rate": 0.001},
    )
    assert res.ok, res.stderr
    rec = read_execution_record(exec_dir / "execution_record")
    log = json.loads((exec_dir / "job" / "runner.log").read_text(encoding="utf-8"))
    if not inject_oob_and_perturb:
        from tools.backtest_backends.importer import VerificationPolicy

        imp = import_execution_record(
            exec_dir / "execution_record", signal_pack=ctx["pack"], snapshot_manifest=ctx["snap"],
            market_db=ctx["prof"].db_id, data_bindings=ctx["bindings"], slot=ctx["slot"],
            execution_dir=tmp_path / "imp",
            options=ImportVerificationOptions(
                initial_capital=10_000.0, fill_model="l2_orderbook", slippage_rate=0.001,
                reconcile_target_weights=False,
                verification_policy=VerificationPolicy(allow_l2_same_ts_stepping=True),
            ),
        )
        assert imp.ok, imp.error

    # Loaded count strictly bounded by the 4 in-window snapshots even with pre/post-window OOB rows injected.
    assert log["l2_snapshots_loaded"] == 4
    # Intraday trigger fill at t_trig matches the first delivered book at t_trig and is prefix-invariant (I1).
    fills = rec.fills.to_pylist()
    assert len(fills) == 1 and fills[0]["timestamp_utc"] == t_trig
    first_book_px = 101.0 if shared_availability and not inject_oob_and_perturb else 100.0
    assert fills[0]["price"] == pytest.approx(first_book_px * 1.001, abs=1e-12)
    assert fills[0]["fee"] == pytest.approx(0.0, abs=1e-12)
    assert rec.costs["slippage"].to_pylist() == pytest.approx([first_book_px * 0.002], abs=1e-12)


def test_nere3270_l2_keeps_verified_session_close(tmp_path: Path, _base: tuple[Any, Any, Path]) -> None:
    """NERE-3270 R1 P1-2 (I1): native L2 retains verified session-close snapshot at cutoff and excludes post-cutoff OOB."""
    from datetime import date
    import pyarrow as pa
    import pyarrow.parquet as pq
    from tools.backtest_backends.snapshot import _prepare_aux_frame
    from tools.remote.snapshot_export import _default_cutoff_utc

    day, cid, cal = date(2026, 1, 5), "RB2605.SHFE", _base[1].calendar
    lo = pd.Timestamp(cal.session_on(day.isoformat(), "ETH").segments[0][0]).tz_convert("UTC")
    hi = _default_cutoff_utc(day, start=day, calendar=cal)
    dt = pd.Timedelta(seconds=1)
    books = pd.DataFrame([_review_book(cid, hi + offset * dt, i) for i, offset in enumerate((-1, 0, 1), 1)])
    frame = _prepare_aux_frame(
        "orderbook_l2", books, instruments=[cid], start=day, end=day, start_utc=lo, cutoff_utc=hi,
    )
    assert frame["sequence"].tolist() == [1, 2]
    path = tmp_path / "l2.parquet"
    oob_path = tmp_path / "l2_oob.parquet"
    pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), path)
    pq.write_table(pa.Table.from_pandas(books, preserve_index=False), oob_path)
    probe = (
        "from pathlib import Path; from types import SimpleNamespace; import runpy, sys\n"
        "from nautilus_trader.model.identifiers import InstrumentId\n"
        "ns = runpy.run_path(sys.argv[1])\n"
        "cid, lo_ns, hi_ns = sys.argv[4], int(sys.argv[5]), int(sys.argv[6])\n"
        "for p in (Path(sys.argv[2]), Path(sys.argv[3])):\n"
        "    n = ns['_stream_l2_to_engine'](\n"
        "        SimpleNamespace(add_data=lambda _: None), p, c2id={cid: InstrumentId.from_str(cid)},\n"
        "        prec_by_c={cid: 0}, size_prec_by_c={cid: 0}, target_ts_by_c=None, window_bounds=(lo_ns, hi_ns),\n"
        "    )\n"
        "    assert n == 2, f'expected 2 for {p.name}, got {n}'\n"
    )
    proc = subprocess.run(
        [_nautilus_python(), "-c", probe, str(_RUNNER_PATH), str(path), str(oob_path), cid, str(lo.value), str(hi.value)],
        capture_output=True, text=True, timeout=15,
    )
    assert proc.returncode == 0, proc.stderr


def test_nere3270_margin_preview_uses_settlement_fee(tmp_path: Path, _base: tuple[Any, Any, Path]) -> None:
    """NERE-3270 R1 P1-4: shadow-ledger margin precheck prices notional_rate commission on direction-aware settled price."""
    cid, ts = _R1_SYN, _R1_T0
    rule = dict(
        fee_mode="notional_rate", fee_open=0.01, fee_close=0.01, fee_close_today=0.01,
        margin_rate=0.2, maintenance_margin_rate=0.2, tick_size=0.01,
    )
    rules = dict(
        schema_version="execution_rules.v1", price_limit_model={"enabled": False},
        defaults={"spot": rule}, products={}, contracts={}, fill_model={"kind": "bar_open"},
    )
    res, out, _ = _build_utc_nautilus_case(
        tmp_path, _base[2], bar_rows=[_bar(ts, cid)], signal_rows=[_sig(ts, 0.95, cid)],
        specs={cid: _review_spot(cid)}, rules_payload=rules, end_date="2026-01-05",
        initial_capital=21.1005, run_spec_extra={
            "slippage_rate": 0.001, "target_weight_basis": "margin", "liquidation_policy": "record",
        },
    )
    assert res.ok, res.stderr
    assert [f["qty"] for f in _review_fills(res)] == pytest.approx([0.9])
    diag = json.loads((out / "diagnostics.json").read_text(encoding="utf-8"))
    assert (diag["margin_clipped_events"], diag["liquidation_count"]) == (1, 0)


@pytest.mark.parametrize("mode", ["bar_open", "l2_orderbook", "l2_orderbook_multilevel"])
def test_nere3270_cross_backend_parity_nautilus_vs_crypto_perp_i5_i6(
    tmp_path: Path, _base: tuple[Any, Any, Path], mode: str
) -> None:
    """NERE-3270 CE#5 / NERE-3286 CB-G2-2 (I5/I6): Nautilus and crypto_perp_native match identically on 3-step slippage ledger (including multi-level L2) and positions."""
    from tools.backtest_backends.crypto_perp_native import CryptoPerpConfig, run_crypto_perp_backtest
    from tools.backtest_backends.importer import import_execution_record
    from utils.contracts.execution_rules import load_execution_rules_from_bytes
    from utils.slots.contracts import InstrumentSpec

    cid = "BTCUSDT.BINANCE"
    spec = InstrumentSpec(
        cid, "crypto", "USDT", contract_multiplier=1.0, qty_step=0.1, venue="BINANCE",
        instrument_kind="linear_perp", settlement_currency="USDT",
    )
    t0, t1 = _R1_T0, _R1_T1
    slip = 0.001
    fee_r = 0.0005
    is_l2 = mode.startswith("l2_orderbook")
    is_multilevel = mode == "l2_orderbook_multilevel"
    fill_kind = "l2_orderbook" if is_l2 else "bar_open"
    rule = dict(
        fee_mode="notional_rate", fee_open=fee_r, fee_close=fee_r, fee_close_today=fee_r,
        margin_rate=0.2, maintenance_margin_rate=0.1, tick_size=0.01,
    )
    rules_nau = dict(
        schema_version="execution_rules.v1", price_limit_model={"enabled": False},
        defaults={"linear_perp": rule}, products={}, contracts={}, fill_model={"kind": fill_kind},
    )
    rules_cp = {**rules_nau, "margin_model": {"kind": "isolated_cross_mmr", "liquidation_price_source": "mark_price"}}
    mark_df = pd.DataFrame([
        dict(instrument_id=cid, timestamp_utc=t0, end_utc=t1, mark_open=100.0, mark_high=100.0, mark_low=100.0, mark_close=100.0),
        dict(instrument_id=cid, timestamp_utc=t1, end_utc=t1 + pd.Timedelta(hours=1), mark_open=100.0, mark_high=100.0, mark_low=100.0, mark_close=100.0),
    ])
    aux: dict[str, pd.DataFrame] = {"mark_and_index_bars": mark_df}
    if is_l2:
        t0_asks = ([100.0, 102.0], [10.0, 90.0]) if is_multilevel else ([100.0], [100.0])
        aux["orderbook_l2"] = pd.DataFrame([
            dict(instrument_id=cid, timestamp_utc=t0, sequence=1, bid_prices=[100.0], bid_sizes=[100.0], ask_prices=t0_asks[0], ask_sizes=t0_asks[1]),
            dict(instrument_id=cid, timestamp_utc=t1, sequence=2, bid_prices=[100.0], bid_sizes=[100.0], ask_prices=[100.0], ask_sizes=[100.0]),
        ])
    res_nau, _, ctx = _build_utc_nautilus_case(
        tmp_path / "nau", _base[2], specs={cid: spec},
        bar_rows=[_bar(t0, cid, o=100.0, c=100.0), _bar(t1, cid, o=100.0, c=100.0)],
        signal_rows=[_sig(t0, 0.2, cid), _sig(t1, 0.0, cid)],
        rules_payload=rules_nau, aux_tables=aux, end_date="2026-01-05",
        run_spec_extra={"slippage_rate": slip},
    )
    assert res_nau.ok, res_nau.stderr
    cp_ruleset = load_execution_rules_from_bytes(json.dumps(rules_cp).encode("utf-8"), suffix=".json", label="cp.json")
    cp_res = run_crypto_perp_backtest(
        record_dir=tmp_path / "cp_rec", snapshot_dir=ctx["snap"], signal_pack=ctx["pack"],
        slot=ctx["slot"], contract_specs={cid: spec}, rules=cp_ruleset,
        config=CryptoPerpConfig(initial_capital=10_000.0, slippage_rate=slip, margin_mode="cross"),
        bundle_hash=ctx["snap"].manifest.pit_metadata["signal_bundle_hash"],
        signal_file_sha256=read_execution_record(res_nau.record_dir).metadata.signal_file_sha256,
        snapshot_manifest_sha256=ctx["snap"].manifest_sha256,
        backend_config_sha256="b" * 64,
    )
    rec_nau, rec_cp = read_execution_record(res_nau.record_dir), read_execution_record(cp_res.record_dir)
    for label, rdir, vsrc in (("nautilus", res_nau.record_dir, "bar_close"), ("crypto_perp", cp_res.record_dir, "mark_price")):
        imp = import_execution_record(
            rdir, signal_pack=ctx["pack"], snapshot_manifest=ctx["snap"], market_db=ctx["prof"].db_id,
            data_bindings=ctx["bindings"], slot=ctx["slot"], execution_dir=tmp_path / f"imp_{label}",
            options=ImportVerificationOptions(
                initial_capital=10_000.0, fill_model=fill_kind, valuation_price_source=vsrc, slippage_rate=slip,
                weight_tolerance=0.05, maintenance_margin_rates={cid: 0.1} if vsrc == "mark_price" else None,
            ),
        )
        assert imp.ok, f"{label}: {imp.error}"
    nf, cf = rec_nau.fills.to_pylist(), rec_cp.fills.to_pylist()
    assert [(f["side"], f["qty"]) for f in nf] == [(f["side"], f["qty"]) for f in cf] == [("BUY", 20.0), ("SELL", 20.0)]
    assert [f["price"] for f in nf] == pytest.approx([f["price"] for f in cf], abs=1e-12)
    assert [f["price"] for f in nf] == pytest.approx([101.101, 99.9] if is_multilevel else [100.1, 99.9], abs=1e-12)
    assert [f["fee"] for f in nf] == pytest.approx([f["fee"] for f in cf], abs=1e-12)
    assert rec_nau.costs["commission"].to_pylist() == pytest.approx(rec_cp.costs["commission"].to_pylist(), abs=1e-12)
    assert rec_nau.costs["slippage"].to_pylist() == pytest.approx(rec_cp.costs["slippage"].to_pylist(), abs=1e-12)
    assert rec_nau.costs["slippage"].to_pylist() == pytest.approx([4.02 if is_multilevel else 4.0], abs=1e-12)
    assert rec_nau.equity["equity"].to_pylist() == pytest.approx(rec_cp.equity["equity"].to_pylist(), abs=1e-9)
    _assert_i6_conservation(rec_nau)
    _assert_i6_conservation(rec_cp)

