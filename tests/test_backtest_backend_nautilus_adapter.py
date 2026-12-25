"""Spec-First tests for NautilusBackendAdapter parent-side job protocol v1 (S9a)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
import pyarrow.parquet as pq
import pytest

from slots.cn_futures import build_cn_futures_slot
from targets.signal_export import SignalExportTarget
from tests import test_backtest_backend_snapshot as s6
from tools.backtest_backends.importer import ContractSpecRecord, load_contract_specs
from tools.backtest_backends.nautilus.adapter import NautilusBackendAdapter
from tools.backtest_backends.registry import BACKEND_REGISTRY, BacktestBackendError
from tools.backtest_backends.snapshot import export_backtest_snapshot, read_backtest_snapshot_manifest
from utils.contracts.execution_record import TABLE_SCHEMAS, BackendId
from utils.market_db import load_market_db_profile_yaml
from utils.session_calendar import SessionCalendar

_EXPECTED_LOCK_SHA256 = "ae1bfbdb58193bde81aec1be07d3ec7d5c3f548921fbe47a8a7a87a8b5e42c23"
_ROOT = Path(__file__).resolve().parents[1]
_Case = tuple[dict[str, Any], dict[str, Any], Any]


def _write_rules(path: Path, *, fee_open: float = 3.0) -> str:
    raw = (
        '{"schema_version":"execution_rules.v1","product_root_inference":"prefix_alpha",'
        '"fee_model":{"kind":"offset_schedule","supports_close_today":true,"stamp_duty_sell_rate":0.0},'
        '"price_limit_model":{"enabled":true,"limit_reference":"prev_close"},"contracts":{},'
        f'"products":{{"RB":{{"fee_mode":"per_lot","fee_open":{fee_open},"fee_close":3.0,'
        '"fee_close_today":6.0,"margin_rate":0.1,"limit_pct":0.05,"tick_size":1.0}}}'
    ).encode("utf-8")
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def _export_snap(pack: Path, dst: Path, slot: Any, db: Path, profile: Any, **kw: Any) -> Any:
    return export_backtest_snapshot(
        pack, dst, slot=slot, market_db=profile.db_id, data_bindings={"market_dbs": {profile.db_id: str(db)}}, **kw
    )


def _bind_snap(spec: dict[str, Any], snap: Any) -> dict[str, Any]:
    return {
        **spec,
        "snapshot_manifest_sha256": snap.manifest_sha256,
        "bundle_hash": snap.manifest.pit_metadata["signal_bundle_hash"],
    }


def _build_case(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, only_first: bool = False, end_date: str | None = None
) -> _Case:
    cn_prof = load_market_db_profile_yaml("config/markets/cn_futures/database.yaml")
    monkeypatch.setattr(s6, "_make_profile", lambda: cn_prof)
    db, old_pack, stub_slot, profile, _, _ = s6._build_synthetic_fixture(tmp_path)
    rows = pd.read_parquet(old_pack / "target_positions.parquet")
    rows["instrument_id"] = rows["instrument_id"].str.replace("RB25", "RB26", regex=False)
    rows["timestamp_utc"] = [stub_slot.calendar.session_on(d, "ETH").segments[0][0] for d in rows["session_id"]]
    if only_first:
        rows = rows.loc[rows["session_id"] == "2026-01-05"].copy().reset_index(drop=True)
    with duckdb.connect(str(db)) as conn:
        conn.execute("UPDATE market_bars SET instrument_id = replace(instrument_id, 'RB25', 'RB26')")
        if only_first:
            ts_keep = stub_slot.calendar.session_on("2026-01-05", "ETH").segments[0][0]
            conn.execute("DELETE FROM market_bars WHERE timestamp_utc != ?", [ts_keep])
        conn.execute(
            "CREATE TABLE instrument_metadata AS SELECT DISTINCT instrument_id, 'SHFE' AS exchange, "
            "'futures' AS asset_class, 'Asia/Shanghai' AS timezone, 'SHFE_RB' AS calendar_id, "
            "'SHFE_Day' AS rth_reference_calendar, 'RB' AS product_root, 10.0 AS point_value, "
            "CASE WHEN instrument_id = 'RB2605.SHFE' THEN '2026-05' ELSE '2026-10' END AS contract_expiry, "
            "contract_expiry AS contract_month, 'none' AS price_adjustment, NULL::VARCHAR AS custom_sessions "
            "FROM market_bars WHERE instrument_id IN ('RB2605.SHFE', 'RB2610.SHFE')"
        )
        slot = build_cn_futures_slot(
            conn, product_root="RB", start=s6._START, end=s6._END, slot_id=stub_slot.slot_id, currency="CNY", view="ETH"
        )
        specs = load_contract_specs(["RB2605.SHFE", "RB2610.SHFE"], conn=conn, slot=slot)

    pack = tmp_path / "signal_pack_v2"
    SignalExportTarget().export(tmp_path / "bundle", pack, target_positions=rows, market_db=db, slot=stub_slot)
    snap = _export_snap(
        pack,
        tmp_path / "snap_stage",
        slot,
        db,
        profile,
        start_date="2026-01-05" if only_first else None,
        end_date=end_date,
    )
    rules_path = tmp_path / "rb_rules.json"
    rules_sha = _write_rules(rules_path, fee_open=3.0)
    run_spec = _bind_snap(
        dict(
            backend_id=BackendId.NAUTILUS.value,
            run_key="0" * 64,
            output_record_dir=str(tmp_path / "out_record"),
            run_spec={"rules_sha256": rules_sha, "initial_prev_close": {"RB2605.SHFE": 3400.0, "RB2610.SHFE": 3450.0}},
        ),
        snap,
    )
    inputs = dict(
        signal_pack=pack, snapshot_dir=snap.snapshot_dir, slot=slot, contract_specs=specs, rules_file=rules_path
    )
    return run_spec, inputs, profile


@pytest.fixture(scope="module")
def _shared_case(tmp_path_factory: pytest.TempPathFactory) -> _Case:
    mp = pytest.MonkeyPatch()
    try:
        return _build_case(tmp_path_factory.mktemp("nautilus_s9a"), mp)
    finally:
        mp.undo()


def test_a1_a7_real_profile_calendar_and_job_protocol_v1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, _shared_case: _Case
) -> None:
    """A1 + A7: formal CN futures profile uses slot calendar, never CN_FUTURES, and writes exact schemas."""
    run_spec, inputs, _ = _shared_case
    seen_cals: list[str] = []
    orig_init = SessionCalendar.__init__
    monkeypatch.setattr(
        SessionCalendar,
        "__init__",
        lambda self, cal_id, *a, **kw: (seen_cals.append(cal_id), orig_init(self, cal_id, *a, **kw))[1],
    )
    adapter = NautilusBackendAdapter()
    assert isinstance(BACKEND_REGISTRY[BackendId.NAUTILUS], NautilusBackendAdapter)
    assert hashlib.sha256(adapter.lockfile_path().read_bytes()).hexdigest() == _EXPECTED_LOCK_SHA256
    pyproject_text = (adapter.lockfile_path().parent / "pyproject.toml").read_text(encoding="utf-8")
    lock_text = adapter.lockfile_path().read_text(encoding="utf-8")
    assert 'name = "alphakiln-nautilus-backend"' in pyproject_text and 'name = "alphakiln-nautilus-backend"' in lock_text
    assert "quantation-nautilus-backend" not in pyproject_text and "quantation-nautilus-backend" not in lock_text

    job_dir = tmp_path / "job_a1"
    adapter.prepare_job(job_dir, run_spec, inputs)

    assert "CN_FUTURES" not in seen_cals
    spec_out = json.loads((job_dir / "run_spec.json").read_text(encoding="utf-8"))
    snap_manifest = read_backtest_snapshot_manifest(job_dir / "snapshot")
    assert spec_out["job_protocol_version"] == 2
    assert snap_manifest.pit_metadata["bucket_strategy"] == "session"
    assert spec_out["calendar_hash"] == inputs["slot"].calendar.calendar_hash
    assert spec_out["calendar_hash"] == snap_manifest.pit_metadata["calendar_hash"]
    assert spec_out["view"] == "ETH" and spec_out["lot_rounding"] == "floor"
    assert (spec_out["leverage"], spec_out["target_weight_basis"], spec_out["slippage_rate"]) == (1.0, "notional", 0.0)
    assert (spec_out["missing_execution_bar_policy"], spec_out["roll_close_fallback_policy"]) == ("raise", "raise")
    assert spec_out["rules_sha256"] == run_spec["run_spec"]["rules_sha256"] and "expected_sessions" not in spec_out
    assert [c["contract_id"] for c in spec_out["contracts"]] == ["RB2605.SHFE", "RB2610.SHFE"]
    assert all(c["multiplier"] == 10.0 and c["tick_size"] == 1.0 and c["lot_size"] == 1 for c in spec_out["contracts"])
    assert spec_out["spread_groups"] == {
        "G1": [{"leg_id": "far", "contract_id": "RB2610.SHFE"}, {"leg_id": "near", "contract_id": "RB2605.SHFE"}]
    }
    for table_name, expected_schema in TABLE_SCHEMAS.items():
        schema_path = job_dir / "record_schema" / f"{table_name}.parquet"
        assert schema_path.is_file() and pq.read_schema(schema_path).equals(expected_schema, check_metadata=False)


def test_a2_calendar_hash_mismatch_rejected(tmp_path: Path, _shared_case: _Case) -> None:
    """A2: mismatched calendar_hash raises BacktestBackendError."""
    run_spec, inputs, profile = _shared_case
    other_slot = s6._make_slot(profile, cal_id="SHFE_CU")
    with pytest.raises(BacktestBackendError, match="calendar_hash"):
        NautilusBackendAdapter().prepare_job(tmp_path / "job_a2", run_spec, {**inputs, "slot": other_slot})


@pytest.mark.parametrize("bad_mult", [None, 0.0, -5.0])
def test_a3_invalid_contract_multiplier_rejected(tmp_path: Path, _shared_case: _Case, bad_mult: float | None) -> None:
    """A3: missing or non-positive contract multiplier raises BacktestBackendError without 1.0 fallback."""
    run_spec, inputs, _ = _shared_case
    bad_specs = {**inputs["contract_specs"], "RB2605.SHFE": ContractSpecRecord("RB2605.SHFE", bad_mult, "2026-05-31")}
    with pytest.raises(BacktestBackendError, match="multiplier"):
        NautilusBackendAdapter().prepare_job(tmp_path / "job_a3", run_spec, {**inputs, "contract_specs": bad_specs})


def test_a4_rules_sha256_verified_and_staged_bytes_used(tmp_path: Path, _shared_case: _Case) -> None:
    """A4: stale rules_sha256 raises BacktestBackendError; updated hash propagates fee_open=4 into fees.parquet."""
    run_spec, inputs, _ = _shared_case
    local_rules = tmp_path / "rb_rules_mut.json"
    new_sha = _write_rules(local_rules, fee_open=4.0)
    mut_inputs = {**inputs, "rules_file": local_rules}
    adapter = NautilusBackendAdapter()
    with pytest.raises(BacktestBackendError, match="rules_sha256"):
        adapter.prepare_job(tmp_path / "job_a4_stale", run_spec, mut_inputs)
    updated_spec = {**run_spec, "run_spec": {**run_spec["run_spec"], "rules_sha256": new_sha}}
    job_dir = tmp_path / "job_a4_ok"
    adapter.prepare_job(job_dir, updated_spec, mut_inputs)
    assert pq.read_table(job_dir / "rules" / "fees.parquet").to_pandas()["fee_open"].tolist() == [4.0, 4.0]


def test_a5_manifest_only_staging_and_symlink_rejection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A5 + Blocker #3: unmanifested files/symlinks stay out; symlinked manifest entries & in-place junk are handled."""
    run_spec, inputs, _ = _build_case(tmp_path, monkeypatch)
    pack = inputs["signal_pack"]
    outside = tmp_path / "outside_secret.txt"
    outside.write_text("secret", encoding="utf-8")
    (pack / "extra_unlisted.txt").write_text("unlisted", encoding="utf-8")
    (pack / "escape_link.txt").symlink_to(outside)

    adapter = NautilusBackendAdapter()
    job_clean = tmp_path / "job_a5_clean"
    adapter.prepare_job(job_clean, run_spec, inputs)
    staged_names = {p.name for p in (job_clean / "signal_pack").iterdir()}
    assert "extra_unlisted.txt" not in staged_names and "escape_link.txt" not in staged_names
    assert "deploy_manifest.json" in staged_names

    target_pq = pack / "target_positions.parquet"
    raw_bytes = target_pq.read_bytes()
    for dest, pat in (
        (pack / "_real_positions.parquet", "symlink"),
        (tmp_path / "moved.parquet", "symlink|escapes|verification"),
    ):
        dest.write_bytes(raw_bytes)
        target_pq.unlink()
        target_pq.symlink_to(dest)
        with pytest.raises(BacktestBackendError, match=pat):
            adapter.prepare_job(tmp_path / f"job_{dest.stem}", run_spec, inputs)


def test_a6_declared_window_sessions_include_barless_terminal_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A6: 2026-01-05..2026-01-06 window with bars only on 01-05 still emits both sessions with calendar end_utc."""
    run_spec, inputs, _ = _build_case(tmp_path, monkeypatch, only_first=True, end_date="2026-01-06")
    job_dir = tmp_path / "job_a6"
    NautilusBackendAdapter().prepare_job(job_dir, run_spec, inputs)
    sessions = json.loads((job_dir / "run_spec.json").read_text(encoding="utf-8"))["sessions"]
    assert [s["session_id"] for s in sessions] == ["2026-01-05", "2026-01-06"]
    cal = inputs["slot"].calendar
    for item in sessions:
        expected_end = pd.Timestamp(cal.session_on(item["session_id"], "ETH").segments[-1][1]).tz_convert("UTC")
        assert pd.Timestamp(item["end_utc"]) == expected_end




@pytest.mark.parametrize("sql_type, with_id", [("TIMESTAMPTZ", False), ("DATE", True)])
def test_rule_limits_accept_s6_session_labels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sql_type: str, with_id: bool
) -> None:
    """Blocker #1 (I2): S6 snapshots with TIMESTAMPTZ session_date or dual session columns succeed."""
    spec, inputs, profile = _build_case(tmp_path, monkeypatch)
    db, cal = tmp_path / "market.duckdb", inputs["slot"].calendar
    with duckdb.connect(str(db)) as conn:
        conn.execute(f"ALTER TABLE market_bars ADD COLUMN session_date {sql_type}")
        dates = [
            (pd.Timestamp(d.date(), tz="UTC") if not with_id else d.date(), cal.session_on(d, "ETH").segments[0][0])
            for d in cal.sessions()
        ]
        conn.executemany("UPDATE market_bars SET session_date=? WHERE timestamp_utc=?", dates)
        if with_id:
            conn.execute("ALTER TABLE market_bars ADD COLUMN session_id VARCHAR")
            conn.execute("UPDATE market_bars SET session_id=CAST(session_date AS VARCHAR)")
    snap = _export_snap(inputs["signal_pack"], tmp_path / "typed", inputs["slot"], db, profile)
    work = tmp_path / "job"
    NautilusBackendAdapter().prepare_job(work, _bind_snap(spec, snap), {**inputs, "snapshot_dir": snap.snapshot_dir})
    bars = pd.read_parquet(snap.snapshot_dir / snap.manifest.tables["market_bars"]["relpath"])
    limits = pd.read_parquet(work / "rules" / "price_limits.parquet")
    assert set(zip(limits.contract_id, limits.timestamp_utc)) == set(zip(bars.instrument_id, bars.timestamp_utc))


def test_prepare_job_rejects_mismatched_snapshot_hash(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Blocker #2: staged snapshot hash must match run_spec.snapshot_manifest_sha256."""
    spec, inputs, profile = _build_case(tmp_path, monkeypatch)
    cut = _export_snap(
        inputs["signal_pack"],
        tmp_path / "short",
        inputs["slot"],
        tmp_path / "market.duckdb",
        profile,
        end_date="2026-01-05",
    )
    assert cut.manifest_sha256 != spec["snapshot_manifest_sha256"]
    with pytest.raises(BacktestBackendError, match="snapshot_manifest_sha256"):
        NautilusBackendAdapter().prepare_job(tmp_path / "job", spec, {**inputs, "snapshot_dir": cut.snapshot_dir})


@pytest.mark.parametrize(
    "case, val, field",
    [
        ("rounding", 0, "lot_rounding"),
        ("rounding", "round", "lot_rounding"),
        ("rounding", "trunc", "lot_rounding"),
        ("rounding", "nearest", "lot_rounding"),
        ("leverage", 0.0, "leverage"),
        ("leverage", True, "leverage"),
        ("basis", "risk", "target_weight_basis"),
        ("slippage", -0.001, "slippage_rate"),
        ("slippage", 1.0, "slippage_rate"),
        ("slippage", True, "slippage_rate"),
        ("missing_bar", "ignore", "missing_execution_bar_policy"),
        ("missing_bar", 123, "missing_execution_bar_policy"),
        ("roll_fallback", "ignore", "roll_close_fallback_policy"),
        ("roll_fallback", True, "roll_close_fallback_policy"),
        ("multiplier", 10.000000005, "point_value"),
        ("lot_size", 0, "lot_size"),
        ("lot_size", True, "lot_size"),
    ],
)
def test_protocol_requires_exact_values(tmp_path: Path, _shared_case: _Case, case: str, val: Any, field: str) -> None:
    """Blocker #4 + invalid lot_rounding, leverage, basis, slippage, multiplier, and lot_size are rejected."""
    spec, inputs, _ = _shared_case
    spec, inputs = dict(spec), dict(inputs)
    if case == "rounding":
        spec["run_spec"] = {**spec["run_spec"], "lot_rounding": val}
    elif case == "leverage":
        spec["run_spec"] = {**spec["run_spec"], "leverage": val}
    elif case == "basis":
        spec["run_spec"] = {**spec["run_spec"], "target_weight_basis": val}
    elif case == "slippage":
        spec["run_spec"] = {**spec["run_spec"], "slippage_rate": val}
    elif case == "missing_bar":
        spec["run_spec"] = {**spec["run_spec"], "missing_execution_bar_policy": val}
    elif case == "roll_fallback":
        spec["run_spec"] = {**spec["run_spec"], "roll_close_fallback_policy": val}
    elif case == "lot_size":
        cid = "RB2605.SHFE"
        inputs["contract_specs"] = {**inputs["contract_specs"], cid: ContractSpecRecord(cid, 10.0, "2026-05-31", val)}
    else:
        cid = "RB2605.SHFE"
        inputs["contract_specs"] = {**inputs["contract_specs"], cid: ContractSpecRecord(cid, val, "2026-05-31")}
    with pytest.raises(BacktestBackendError, match=field):
        NautilusBackendAdapter().prepare_job(tmp_path / "job", spec, inputs)


def test_job_price_limit_prefix(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Blocker #5 (I1): parent price_limits.parquet prefix is invariant to truncation and future bar mutations."""
    spec, inputs, profile = _build_case(tmp_path, monkeypatch)
    db, cutoff = tmp_path / "market.duckdb", "2026-01-05"

    def limits(name: str, end: str | None = None) -> pd.DataFrame:
        snap = _export_snap(
            inputs["signal_pack"], tmp_path / f"export_{name}", inputs["slot"], db, profile, end_date=end
        )
        job = tmp_path / f"job_{name}"
        NautilusBackendAdapter().prepare_job(job, _bind_snap(spec, snap), {**inputs, "snapshot_dir": snap.snapshot_dir})
        df = pd.read_parquet(job / "rules" / "price_limits.parquet")
        return df.loc[df.session_id <= cutoff].reset_index(drop=True)

    full, prefix = limits("full"), limits("prefix", cutoff)
    assert len(prefix) == 6
    pd.testing.assert_frame_equal(full, prefix, check_exact=True)
    ts = inputs["slot"].calendar.session_on("2026-01-06", "ETH").segments[0][0]
    with duckdb.connect(str(db)) as conn:
        conn.execute("UPDATE market_bars SET close=close+777, high=high+777 WHERE timestamp_utc>=?", [ts])
    pd.testing.assert_frame_equal(limits("mutated"), prefix, check_exact=True)


def test_in_place_snapshot_survives_publish_error(
    tmp_path: Path, _shared_case: _Case, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os
    import shutil

    spec, inputs, _ = _shared_case
    job = tmp_path / "job"
    dest = job / "snapshot"
    shutil.copytree(inputs["snapshot_dir"], dest)
    original = read_backtest_snapshot_manifest(dest)
    failed = False

    def fail_once(operation: Any) -> Any:
        def guarded(src: Any, dst: Any, *args: Any, **kwargs: Any) -> Any:
            nonlocal failed
            dst_fd = kwargs.get("dst_dir_fd")
            anchored = False
            if dst_fd is not None and Path(dst) == Path(dest.name):
                parent, pinned = dest.parent.stat(), os.fstat(dst_fd)
                anchored = (parent.st_dev, parent.st_ino) == (pinned.st_dev, pinned.st_ino)
            if (Path(dst) == dest or anchored) and not failed:
                failed = True
                raise OSError("publish failed")
            return operation(src, dst, *args, **kwargs)

        return guarded

    for name in ("rename", "replace"):
        monkeypatch.setattr(os, name, fail_once(getattr(os, name)))
    with pytest.raises((OSError, BacktestBackendError), match="publish failed"):
        NautilusBackendAdapter().prepare_job(job, spec, {**inputs, "snapshot_dir": dest})
    assert failed and read_backtest_snapshot_manifest(dest) == original


def test_prepare_job_supports_disabled_price_limit_model(_shared_case, tmp_path: Path) -> None:
    """NERE-3174: Nautilus adapter supports price_limit_model.enabled=False and emits explicit flags/tz/currency/venues."""
    spec, inputs, _ = _shared_case
    no_limit_rules = tmp_path / "no_limit_rules.json"
    no_limit_payload = {
        "schema_version": "execution_rules.v1",
        "product_root_inference": "prefix_alpha",
        "price_limit_model": {"enabled": False},
        "products": {
            "RB": {
                "fee_mode": "per_lot", "fee_open": 1.0, "fee_close": 1.0, "fee_close_today": 2.0,
                "margin_rate": 0.1, "tick_size": 1.0,
            },
        },
        "contracts": {},
    }
    no_limit_bytes = json.dumps(no_limit_payload).encode("utf-8")
    no_limit_rules.write_bytes(no_limit_bytes)
    upd_spec = {**spec, "run_spec": {**spec["run_spec"], "rules_sha256": hashlib.sha256(no_limit_bytes).hexdigest()}}
    job_dir = tmp_path / "job_no_limit"
    NautilusBackendAdapter().prepare_job(job_dir, upd_spec, {**inputs, "rules_file": no_limit_rules})
    spec_out = json.loads((job_dir / "run_spec.json").read_text(encoding="utf-8"))
    assert spec_out["price_limits_enabled"] is False
    assert spec_out["calendar_timezone"] == "Asia/Shanghai"
    assert spec_out["settlement_currency"] == "CNY"
    assert spec_out["venues"] == ["SHFE"]


@pytest.mark.parametrize(
    ("extra_rules", "match"),
    [
        ({"carry_model": {"kind": "funding_rate", "settlement_hours": [8]}}, "crypto_perp_native"),
        ({"margin_model": {"kind": "isolated_cross_mmr", "liquidation_price_source": "bar_close"}}, "crypto_perp_native"),
        ({"margin_model": {"kind": "futures_margin", "liquidation_price_source": "mark_price"}}, "crypto_perp_native"),
        ({"fill_model": {"kind": "l2_orderbook"}}, "orderbook_l2"),
    ],
)
def test_c5_adapter_fails_closed_on_native_semantic_boundaries(
    _shared_case: _Case, tmp_path: Path, extra_rules: dict[str, Any], match: str
) -> None:
    """NERE-3174 C5: Nautilus adapter fails closed on funding_rate, mark-price/isolated MMR, and missing L2."""
    spec, inputs, _ = _shared_case
    payload = {
        "schema_version": "execution_rules.v1",
        "product_root_inference": "prefix_alpha",
        "price_limit_model": {"enabled": False},
        **extra_rules,
        "products": {
            "RB": {
                "fee_mode": "per_lot", "fee_open": 1.0, "fee_close": 1.0, "fee_close_today": 2.0,
                "margin_rate": 0.1, "tick_size": 1.0,
            },
        },
        "contracts": {},
    }
    raw = json.dumps(payload).encode("utf-8")
    rp = tmp_path / f"rules_{match}.json"
    rp.write_bytes(raw)
    bad_spec = {**spec, "run_spec": {**spec["run_spec"], "rules_sha256": hashlib.sha256(raw).hexdigest()}}
    with pytest.raises(BacktestBackendError, match=match):
        NautilusBackendAdapter().prepare_job(tmp_path / f"job_{match}", bad_spec, {**inputs, "rules_file": rp})


def test_adapter_multi_venue_and_currency_guards(_shared_case: _Case, tmp_path: Path) -> None:
    """NERE-3174: adapter rejects mixed settlement currencies, non-UTC multi-venue, and mismatched venue_capitals."""
    from dataclasses import replace as dc_replace

    spec, inputs, _ = _shared_case
    mixed_ccy = {**inputs["contract_specs"], "RB2610.SHFE": dc_replace(inputs["contract_specs"]["RB2610.SHFE"], settlement_currency="USD")}
    with pytest.raises(BacktestBackendError, match="settlement_currency"):
        NautilusBackendAdapter().prepare_job(tmp_path / "job_ccy", spec, {**inputs, "contract_specs": mixed_ccy})
    multi_v_non_utc = {**inputs["contract_specs"], "RB2610.SHFE": dc_replace(inputs["contract_specs"]["RB2610.SHFE"], venue="DCE")}
    with pytest.raises(BacktestBackendError, match="UTC"):
        NautilusBackendAdapter().prepare_job(tmp_path / "job_utc", spec, {**inputs, "contract_specs": multi_v_non_utc})
    bad_vc = {**spec, "run_spec": {**spec["run_spec"], "initial_capital": 100_000.0, "venue_capitals": {"SHFE": 50_000.0}}}
    with pytest.raises(BacktestBackendError, match="venue_capitals"):
        NautilusBackendAdapter().prepare_job(tmp_path / "job_vc", bad_vc, inputs)


@pytest.mark.parametrize(
    ("override", "match"),
    [
        ({"pnl_model": "inverse"}, "pnl_model"),
        ({"instrument_kind": "inverse_perp"}, "instrument_kind"),
        ({"instrument_kind": "option"}, "instrument_kind"),
    ],
)
def test_c5_adapter_fails_closed_on_inverse_and_option(
    tmp_path: Path, _shared_case: _Case, override: dict[str, str], match: str
) -> None:
    """NERE-3169 C5: adapter immediately fails closed on pnl_model='inverse' or instrument_kind in ('inverse_perp', 'option')."""
    from dataclasses import replace as dc_replace

    spec, inputs, _ = _shared_case
    cid = "RB2605.SHFE"
    bad_specs = {**inputs["contract_specs"], cid: dc_replace(inputs["contract_specs"][cid], **override)}
    with pytest.raises(BacktestBackendError, match=match):
        NautilusBackendAdapter().prepare_job(tmp_path / f"job_c5_{match}", spec, {**inputs, "contract_specs": bad_specs})


def test_adapter_emits_fractional_fields_and_rejects_qty_step_lot_size_conflict(
    tmp_path: Path, _shared_case: _Case
) -> None:
    """NERE-3169: adapter writes qty_step/min_qty/min_notional/size_precision and rejects conflicting step/lot_size."""
    spec, inputs, _ = _shared_case
    job_dir = tmp_path / "job_fields"
    NautilusBackendAdapter().prepare_job(job_dir, spec, inputs)
    fees_tbl = pq.read_table(job_dir / "rules" / "fees.parquet")
    for col in ("qty_step", "min_qty", "min_notional", "size_precision"):
        assert col in fees_tbl.column_names
    run_spec_out = json.loads((job_dir / "run_spec.json").read_text(encoding="utf-8"))
    assert all(c["qty_step"] == 1.0 and c["min_qty"] == 1.0 and c["min_notional"] == 0.0 and c["size_precision"] == 0 for c in run_spec_out["contracts"])

    cid = "RB2605.SHFE"
    conflict_specs = {**inputs["contract_specs"], cid: {"multiplier": 10.0, "lot_size": 2, "qty_step": 0.5}}
    with pytest.raises(BacktestBackendError, match="Conflicting"):
        NautilusBackendAdapter().prepare_job(tmp_path / "job_conflict", spec, {**inputs, "contract_specs": conflict_specs})


def test_nere3173_c2_adapter_and_runner_isolate_mark_bars_by_role(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """NERE-3173 C2: adapter and runner read only role=='bars' (no OHLC blind concat) and pass aux_tables in run_spec."""
    import ast

    spec, inputs, profile = _build_case(tmp_path, monkeypatch)
    cal = inputs["slot"].calendar
    mark_rows = [
        {"instrument_id": cid, "timestamp_utc": cal.session_on(d.strftime("%Y-%m-%d"), "ETH").segments[0][0],
         "open": 9100.0, "high": 9200.0, "low": 9000.0, "close": 9150.0}
        for d in cal.sessions("2025-12-30", "2026-01-06") for cid in ("RB2605.SHFE", "RB2610.SHFE")
    ]
    snap = _export_snap(
        inputs["signal_pack"], tmp_path / "snap_c2", inputs["slot"], tmp_path / "market.duckdb", profile,
        aux_tables={"mark_and_index_bars": pd.DataFrame(mark_rows)},
    )
    job_dir = tmp_path / "job_c2"
    NautilusBackendAdapter().prepare_job(job_dir, _bind_snap(spec, snap), {**inputs, "snapshot_dir": snap.snapshot_dir})

    spec_out = json.loads((job_dir / "run_spec.json").read_text(encoding="utf-8"))
    assert "mark_and_index_bars" in spec_out["aux_tables"]
    aux_meta = spec_out["aux_tables"]["mark_and_index_bars"]
    assert aux_meta["role"] == "mark_and_index_bars" and (job_dir / aux_meta["path"]).is_file()
    limits = pq.read_table(job_dir / "rules" / "price_limits.parquet").to_pandas()
    # Price limits must reflect real RB bars (~3400), never polluted by mark_and_index_bars (9150)
    assert limits["upper_limit"].max() < 5000.0

    # Verify runner.py's standalone _select_snapshot_bar_tables selects strictly role=='bars' and rejects bad roles
    runner_src = (_ROOT / "tools" / "backtest_backends" / "nautilus" / "runner.py").read_text(encoding="utf-8")
    tree = ast.parse(runner_src)
    ns: dict[str, Any] = {"Any": Any, "_ConfigError": ValueError, "_SNAPSHOT_AUX_ROLES": frozenset({"funding_rates", "mark_and_index_bars", "orderbook_l2", "pit_events"})}
    ns["_SNAPSHOT_ALL_ROLES"] = frozenset({"bars", *ns["_SNAPSHOT_AUX_ROLES"]})
    fn_node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_select_snapshot_bar_tables")
    exec(compile(ast.Module(body=[fn_node], type_ignores=[]), "runner.py", "exec"), ns)
    select_fn = ns["_select_snapshot_bar_tables"]
    staged_manifest = json.loads((job_dir / "snapshot" / "manifest.json").read_text(encoding="utf-8"))
    selected = select_fn(staged_manifest)
    assert [name for name, _ in selected] == ["market_bars"]
    with pytest.raises(ValueError, match="missing or unsupported role"):
        select_fn({"tables": {"a": {"relpath": "p/a.parquet"}, "b": {"relpath": "p/b.parquet"}}})
