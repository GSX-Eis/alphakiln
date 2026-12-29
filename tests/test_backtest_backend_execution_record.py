"""Contract tests for execution_record.v2 (NERE-3171)."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from utils.contracts.execution_record import (
    SCHEMA_VERSION,
    TABLE_SCHEMAS,
    BackendId,
    ExecutionRecordError,
    read_execution_record,
    validate_execution_record,
    write_execution_record,
)

_SHA_A, _SHA_B, _SHA_C, _SHA_D = "a" * 64, "b" * 64, "c" * 64, "d" * 64
_DATES = ["2023-12-28", "2023-12-29", "2024-01-02", "2024-01-03", "2024-01-04"]


def _utc(ymd: str, hour: int = 15) -> datetime:
    y, m, d = (int(x) for x in ymd.split("-"))
    return datetime(y, m, d, hour, 0, tzinfo=timezone.utc)


def _sample_tables() -> dict[str, pa.Table]:
    pnls = [100.0, -50.0, 200.0, -80.0, 150.0]
    return {
        "fills": pa.table({
            "fill_id": ["f1", "f2"],
            "timestamp_utc": [_utc("2023-12-28", 10), _utc("2024-01-02", 10)],
            "instrument_id": ["rb2505", "rb2505"],
            "side": ["BUY", "SELL"],
            "qty": [2.0, 1.0],
            "price": [3500.0, 3550.0],
            "multiplier": [10.0, 10.0],
            "fee": [3.5, 1.8],
            "leg_id": ["near", None],
            "spread_group_id": ["rb_cal_1", None],
            "fill_kind": ["regular", "regular"],
        }, schema=TABLE_SCHEMAS["fills"]),
        "daily_positions": pa.table({
            "session_date": ["2023-12-28", "2023-12-29", "2024-01-02"],
            "instrument_id": ["rb2505"] * 3,
            "qty": [2.0, 2.0, 1.0],
        }, schema=TABLE_SCHEMAS["daily_positions"]),
        "equity": pa.table({
            "timestamp_utc": [_utc(d) for d in _DATES],
            "session_date": _DATES,
            "equity": [100_000.0 + s for s in np.cumsum(pnls)],
            "pnl": pnls,
        }, schema=TABLE_SCHEMAS["equity"]),
        "costs": pa.table({
            "session_date": ["2023-12-28", "2024-01-02"],
            "commission": [3.5, 1.8],
            "slippage": [0.5, 0.2],
            "other": [0.0, 0.0],
        }, schema=TABLE_SCHEMAS["costs"]),
    }


@pytest.mark.parametrize("backend_id", [BackendId.VECTORBT_NATIVE, BackendId.NAUTILUS, BackendId.VNPY])
def test_roundtrip_write_validate_read(tmp_path: Path, backend_id: BackendId) -> None:
    tables = _sample_tables()
    rec_dir = write_execution_record(
        tmp_path / backend_id.value,
        **tables,
        bundle_hash=_SHA_A,
        signal_file_sha256=_SHA_B,
        snapshot_manifest_sha256=_SHA_C,
        backend_id=backend_id,
        backend_version="1.0.0",
        backend_config_sha256=_SHA_D,
        strategy_source_sha256=_SHA_A,
    )
    meta = validate_execution_record(rec_dir)
    assert meta.schema_version == SCHEMA_VERSION and meta.backend_id is backend_id
    loaded = read_execution_record(rec_dir)
    assert loaded.fills.equals(tables["fills"])
    assert loaded.daily_positions.equals(tables["daily_positions"])
    assert loaded.equity.equals(tables["equity"])
    assert loaded.costs.equals(tables["costs"])


@pytest.mark.parametrize(("mutation", "expected_field"), [
    ("missing_bundle_hash", "bundle_hash"),
    ("tamper_table_byte", "tables.equity.sha256"),
    ("dup_fill_id", "fills.fill_id"),
    ("dup_daily_pos_pk", "daily_positions.(session_date, instrument_id)"),
    ("nonfinite_pnl", "equity.pnl"),
    ("non_monotonic_ts", "fills.timestamp_utc"),
    ("missing_cost_col", "costs.other"),
    ("invalid_backend_id", "backend_id"),
    ("missing_multiplier_col", "fills.multiplier"),
    ("nonfinite_multiplier_nan", "fills.multiplier"),
    ("nonfinite_multiplier_inf", "fills.multiplier"),
    ("nonpositive_multiplier_zero", "fills.multiplier"),
    ("nonpositive_multiplier_neg", "fills.multiplier"),
])
def test_spec5_validate_execution_record_fail_closed(tmp_path: Path, mutation: str, expected_field: str) -> None:
    """Spec-First #5 + fills.multiplier: Fail-closed validation names offending field on every violation."""
    tables = _sample_tables()
    rec_dir = write_execution_record(
        tmp_path / mutation,
        **tables,
        bundle_hash=_SHA_A,
        signal_file_sha256=_SHA_B,
        snapshot_manifest_sha256=_SHA_C,
        backend_id=BackendId.NAUTILUS,
        backend_version="2.0.0rc1",
        backend_config_sha256=_SHA_D,
    )
    meta_path = rec_dir / "record.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    def _rewrite(name: str, tbl: pa.Table) -> None:
        p = rec_dir / f"{name}.parquet"
        pq.write_table(tbl, p)
        meta["tables"][name]["sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()
        meta_path.write_text(json.dumps(meta), encoding="utf-8")

    if mutation == "missing_bundle_hash":
        del meta["bundle_hash"]
        meta_path.write_text(json.dumps(meta), encoding="utf-8")
    elif mutation == "tamper_table_byte":
        p = rec_dir / "equity.parquet"
        raw = bytearray(p.read_bytes())
        raw[-1] ^= 0xFF
        p.write_bytes(bytes(raw))
    elif mutation == "dup_fill_id":
        _rewrite("fills", pa.table({**tables["fills"].to_pydict(), "fill_id": ["f1", "f1"]}, schema=TABLE_SCHEMAS["fills"]))
    elif mutation == "dup_daily_pos_pk":
        _rewrite("daily_positions", pa.table({"session_date": ["2023-12-28"] * 2, "instrument_id": ["rb2505"] * 2, "qty": [1.0, 2.0]}, schema=TABLE_SCHEMAS["daily_positions"]))
    elif mutation == "nonfinite_pnl":
        d = tables["equity"].to_pydict()
        d["pnl"][0] = float("nan")
        _rewrite("equity", pa.table(d, schema=TABLE_SCHEMAS["equity"]))
    elif mutation == "non_monotonic_ts":
        d = tables["fills"].to_pydict()
        d["timestamp_utc"] = [d["timestamp_utc"][1], d["timestamp_utc"][0]]
        _rewrite("fills", pa.table(d, schema=TABLE_SCHEMAS["fills"]))
    elif mutation == "missing_cost_col":
        _rewrite("costs", tables["costs"].drop(["other"]))
    elif mutation == "invalid_backend_id":
        meta["backend_id"] = "unknown_engine"
        meta_path.write_text(json.dumps(meta), encoding="utf-8")
    elif mutation == "missing_multiplier_col":
        _rewrite("fills", tables["fills"].drop(["multiplier"]))
    elif mutation == "nonfinite_multiplier_nan":
        _rewrite("fills", pa.table({**tables["fills"].to_pydict(), "multiplier": [float("nan"), 10.0]}, schema=TABLE_SCHEMAS["fills"]))
    elif mutation == "nonfinite_multiplier_inf":
        _rewrite("fills", pa.table({**tables["fills"].to_pydict(), "multiplier": [float("inf"), 10.0]}, schema=TABLE_SCHEMAS["fills"]))
    elif mutation == "nonpositive_multiplier_zero":
        _rewrite("fills", pa.table({**tables["fills"].to_pydict(), "multiplier": [0.0, 10.0]}, schema=TABLE_SCHEMAS["fills"]))
    elif mutation == "nonpositive_multiplier_neg":
        _rewrite("fills", pa.table({**tables["fills"].to_pydict(), "multiplier": [-5.0, 10.0]}, schema=TABLE_SCHEMAS["fills"]))

    with pytest.raises(ExecutionRecordError) as exc_info:
        validate_execution_record(rec_dir)
    assert expected_field in str(exc_info.value)


@pytest.mark.parametrize("duplicate", [False, True])
def test_write_rejects_invalid_multiplier_schema(tmp_path: Path, duplicate: bool) -> None:
    """Gate 1 Blocker 1: write path enforces same raw Arrow schema & duplicate-column checks as read."""
    tables = _sample_tables()
    fills = tables["fills"]
    if duplicate:
        fills = fills.append_column("multiplier", pa.array([10.0, 10.0]))
    else:
        idx = fills.schema.get_field_index("multiplier")
        fills = fills.set_column(idx, "multiplier", pa.array(["10", "10"]))
    tables["fills"] = fills
    with pytest.raises(ExecutionRecordError, match=r"fills\.multiplier"):
        write_execution_record(
            tmp_path / "record",
            **tables,
            bundle_hash=_SHA_A,
            signal_file_sha256=_SHA_B,
            snapshot_manifest_sha256=_SHA_C,
            backend_id=BackendId.NAUTILUS,
            backend_version="1.0",
            backend_config_sha256=_SHA_D,
        )


def test_failed_rewrite_preserves_record(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Gate 1 Blocker 2: failed rewrite never corrupts an existing valid record."""
    path = tmp_path / "record"
    tables = _sample_tables()
    source = dict(
        bundle_hash=_SHA_A, signal_file_sha256=_SHA_B,
        snapshot_manifest_sha256=_SHA_C, backend_config_sha256=_SHA_D,
        backend_id=BackendId.NAUTILUS, backend_version="1.0",
    )
    write_execution_record(path, **tables, **source)
    fills = tables["fills"].to_pydict()
    fills["price"][0] = 3501.0
    tables["fills"] = pa.table(fills, schema=TABLE_SCHEMAS["fills"])
    real_write = pq.write_table

    def write(table, *args, **kwargs):
        if table.schema.names == TABLE_SCHEMAS["daily_positions"].names:
            raise OSError("daily_positions write failed")
        return real_write(table, *args, **kwargs)

    monkeypatch.setattr(pq, "write_table", write)
    with pytest.raises((OSError, ExecutionRecordError)):
        write_execution_record(path, **tables, **source)
    assert read_execution_record(path).fills["price"].to_pylist() == [3500.0, 3550.0]


@pytest.mark.parametrize("target_kind", ["record_dir", "table_file", "record_json"])
def test_write_rejects_symlink_output_boundary(tmp_path: Path, target_kind: str) -> None:
    """Gate 1 Blocker 3: write path rejects symlink record dir and output files."""
    outside = tmp_path / "outside"
    outside.mkdir()
    outside_file = outside / "sentinel.txt"
    outside_file.write_text("do-not-overwrite", encoding="utf-8")
    rec_dir = tmp_path / "record"
    if target_kind == "record_dir":
        rec_dir.symlink_to(outside)
    else:
        rec_dir.mkdir()
        link_name = "fills.parquet" if target_kind == "table_file" else "record.json"
        (rec_dir / link_name).symlink_to(outside_file)
    with pytest.raises(ExecutionRecordError):
        write_execution_record(
            rec_dir,
            **_sample_tables(),
            bundle_hash=_SHA_A,
            signal_file_sha256=_SHA_B,
            snapshot_manifest_sha256=_SHA_C,
            backend_id=BackendId.NAUTILUS,
            backend_version="1.0",
            backend_config_sha256=_SHA_D,
        )
    assert outside_file.read_text(encoding="utf-8") == "do-not-overwrite"


@pytest.mark.parametrize("case", ["duplicate", "mapping_nulls", "frame_nulls", "external_parquet_nulls"])
def test_write_handles_dataframe_schema_and_nullable_fills(tmp_path: Path, case: str) -> None:
    """Leader ruling: DataFrame duplicate cols rejected; all-None nullable string cols normalized."""
    import pandas as pd

    tables = _sample_tables()
    fills = tables["fills"].to_pydict()
    fills["leg_id"] = fills["spread_group_id"] = [None, None]
    frame = pd.DataFrame(fills)
    source = dict(
        bundle_hash=_SHA_A, signal_file_sha256=_SHA_B,
        snapshot_manifest_sha256=_SHA_C, backend_config_sha256=_SHA_D,
        backend_id=BackendId.NAUTILUS, backend_version="1.0",
    )
    path = tmp_path / "record"
    if case == "duplicate":
        tables["fills"] = frame[[*frame.columns, "multiplier"]]
        with pytest.raises(ExecutionRecordError, match=r"fills\.multiplier"):
            write_execution_record(path, **tables, **source)
    elif case == "external_parquet_nulls":
        write_execution_record(path, **tables, **source)
        ext_fills = pa.table(fills)  # no explicit schema -> leg_id/spread_group_id inferred as pa.null()
        assert pa.types.is_null(ext_fills.schema.field("leg_id").type)
        p = path / "fills.parquet"
        pq.write_table(ext_fills, p)
        meta_path = path / "record.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["tables"]["fills"]["sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()
        meta_path.write_text(json.dumps(meta), encoding="utf-8")
        assert validate_execution_record(path).bundle_hash == _SHA_A
        loaded = read_execution_record(path)
        assert pa.types.is_string(loaded.fills.schema.field("leg_id").type)
        assert loaded.fills["leg_id"].to_pylist() == [None, None]
        assert loaded.fills["spread_group_id"].to_pylist() == [None, None]
    else:
        tables["fills"] = fills if case == "mapping_nulls" else frame
        write_execution_record(path, **tables, **source)
        loaded = read_execution_record(path)
        assert pa.types.is_string(loaded.fills.schema.field("leg_id").type)
        assert loaded.fills["leg_id"].to_pylist() == [None, None]
        assert loaded.fills["spread_group_id"].to_pylist() == [None, None]


def test_write_rejects_existing_empty_dir(tmp_path: Path) -> None:
    """Leader ruling: pre-existing empty record_dir is rejected without creating files."""
    path = tmp_path / "record"
    path.mkdir()
    with pytest.raises(ExecutionRecordError, match="record_dir"):
        write_execution_record(
            path, **_sample_tables(), bundle_hash=_SHA_A, signal_file_sha256=_SHA_B,
            snapshot_manifest_sha256=_SHA_C, backend_id=BackendId.NAUTILUS,
            backend_version="1.0", backend_config_sha256=_SHA_D,
        )
    assert list(path.iterdir()) == []


def test_atomic_rename_publish_is_immediately_valid(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Leader ruling: record_dir does not exist before os.rename and is immediately valid after."""
    import os

    path = tmp_path / "record"
    real_rename = os.rename
    observed: list[bool] = []

    def observe(src, dst, *args, **kwargs):
        assert not path.exists()
        real_rename(src, dst, *args, **kwargs)
        assert validate_execution_record(path).bundle_hash == _SHA_A
        observed.append(True)

    monkeypatch.setattr(os, "rename", observe)
    write_execution_record(
        path, **_sample_tables(), bundle_hash=_SHA_A, signal_file_sha256=_SHA_B,
        snapshot_manifest_sha256=_SHA_C, backend_id=BackendId.NAUTILUS,
        backend_version="1.0", backend_config_sha256=_SHA_D,
    )
    assert observed == [True]


def _write_legacy_v1_record(rec_dir: Path) -> Path:
    """Write a legacy 4-table execution_record.v1 directory on disk."""
    rec_dir.mkdir(parents=True, exist_ok=True)
    tables = _sample_tables()
    tmeta: dict[str, dict[str, str]] = {}
    for name, tbl in tables.items():
        p = rec_dir / f"{name}.parquet"
        pq.write_table(tbl, p)
        tmeta[name] = {"file": p.name, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
    (rec_dir / "record.json").write_text(json.dumps({
        "schema_version": "execution_record.v1",
        "bundle_hash": _SHA_A,
        "signal_file_sha256": _SHA_B,
        "snapshot_manifest_sha256": _SHA_C,
        "backend_id": BackendId.NAUTILUS.value,
        "backend_version": "1.231.0",
        "backend_config_sha256": _SHA_D,
        "tables": tmeta,
    }), encoding="utf-8")
    return rec_dir


@pytest.mark.parametrize("reader_name", ["validate_execution_record", "read_execution_record", "load_execution_record"])
def test_nere3171_c1_v1_retired_fail_closed_and_missing_cashflows(tmp_path: Path, reader_name: str) -> None:
    """NERE-3171 C1: Retired v1 4-table records and v2 records missing cashflows fail closed."""
    from utils.contracts import execution_record as er_mod

    reader = getattr(er_mod, reader_name)
    v1_dir = _write_legacy_v1_record(tmp_path / "legacy_v1")
    with pytest.raises(ExecutionRecordError, match=r"execution_record\.v1 is retired.*execution_record\.v2"):
        reader(v1_dir)

    v2_missing_cf = _write_legacy_v1_record(tmp_path / "v2_no_cf")
    meta = json.loads((v2_missing_cf / "record.json").read_text(encoding="utf-8"))
    meta["schema_version"] = SCHEMA_VERSION
    (v2_missing_cf / "record.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ExecutionRecordError, match=r"tables\.cashflows.*regenerate/upgrade.*execution_record\.v2"):
        reader(v2_missing_cf)


@pytest.mark.parametrize("drop_descriptor", [False, True])
def test_nere3171_incomplete_record_provides_upgrade_hint(tmp_path: Path, drop_descriptor: bool) -> None:
    """NERE-3171 Gate 1 R1 #3: v2 missing cashflows descriptor or file raises upgrade hint."""
    rec = _write_legacy_v1_record(tmp_path / f"incomplete_{drop_descriptor}")
    manifest = rec / "record.json"
    meta = json.loads(manifest.read_text(encoding="utf-8"))
    meta["schema_version"] = SCHEMA_VERSION
    if not drop_descriptor:
        meta["tables"]["cashflows"] = {"file": "cashflows.parquet", "sha256": "0" * 64}
    manifest.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ExecutionRecordError, match=r"regenerate/upgrade.*execution_record\.v2"):
        read_execution_record(rec)


def test_nere3171_v2_five_tables_cashflows_and_optional_metadata(tmp_path: Path) -> None:
    """NERE-3171: v2 writes mandatory 5 tables (0-row or populated cashflows) + optional metadata."""
    from utils.contracts.execution_record import (
        CASHFLOW_KINDS, ISOLATED_LIQUIDATION_ACCOUNTING_V1, LIQUIDATION_ACCOUNTING_MODES, TABLE_NAMES,
    )

    assert TABLE_NAMES == ("fills", "daily_positions", "equity", "costs", "cashflows")
    assert CASHFLOW_KINDS == frozenset({
        "funding", "dividend", "borrow_fee", "gas", "liquidation", "insurance_fund", "interest", "other",
    })
    assert LIQUIDATION_ACCOUNTING_MODES == frozenset({ISOLATED_LIQUIDATION_ACCOUNTING_V1})

    # 1. Default 0-row cashflows is still written on disk and registered with SHA-256.
    zero_dir = write_execution_record(
        tmp_path / "zero_cf", **_sample_tables(),
        bundle_hash=_SHA_A, signal_file_sha256=_SHA_B, snapshot_manifest_sha256=_SHA_C,
        backend_id=BackendId.VECTORBT_NATIVE, backend_version="1.0", backend_config_sha256=_SHA_D,
        periods_per_year=365.0, calendar_id="UTC_24X7",
    )
    assert (zero_dir / "cashflows.parquet").is_file()
    raw_meta = json.loads((zero_dir / "record.json").read_text(encoding="utf-8"))
    assert raw_meta["schema_version"] == "execution_record.v2"
    assert "cashflows" in raw_meta["tables"]
    assert raw_meta["periods_per_year"] == 365.0 and raw_meta["calendar_id"] == "UTC_24X7"
    loaded_zero = read_execution_record(zero_dir)
    assert loaded_zero.cashflows.num_rows == 0
    assert loaded_zero.metadata.periods_per_year == 365.0 and loaded_zero.metadata.calendar_id == "UTC_24X7"
    assert loaded_zero.metadata.liquidation_accounting is None
    assert "liquidation_accounting" not in raw_meta

    cap_dir = write_execution_record(
        tmp_path / "cap_meta", **_sample_tables(),
        bundle_hash=_SHA_A, signal_file_sha256=_SHA_B, snapshot_manifest_sha256=_SHA_C,
        backend_id=BackendId.CRYPTO_PERP_NATIVE, backend_version="0.1.0", backend_config_sha256=_SHA_D,
        liquidation_accounting=ISOLATED_LIQUIDATION_ACCOUNTING_V1,
    )
    assert json.loads((cap_dir / "record.json").read_text(encoding="utf-8"))["liquidation_accounting"] == ISOLATED_LIQUIDATION_ACCOUNTING_V1
    assert read_execution_record(cap_dir).metadata.liquidation_accounting == ISOLATED_LIQUIDATION_ACCOUNTING_V1
    for bad_mode in ("", "   ", "unknown_v99", 123):
        with pytest.raises(ExecutionRecordError, match="liquidation_accounting"):
            write_execution_record(
                tmp_path / f"bad_mode_{bad_mode!r}", **_sample_tables(),
                bundle_hash=_SHA_A, signal_file_sha256=_SHA_B, snapshot_manifest_sha256=_SHA_C,
                backend_id=BackendId.CRYPTO_PERP_NATIVE, backend_version="0.1.0", backend_config_sha256=_SHA_D,
                liquidation_accounting=bad_mode,  # type: ignore[arg-type]
            )

    # 2. Populated cashflows covering all kinds and nullable instrument_id/venue round-trips cleanly.
    cf_rows = [
        {"cashflow_id": f"cf_{i}", "timestamp_utc": _utc("2023-12-28", 10 + i), "session_date": "2023-12-28",
         "instrument_id": None if k in ("interest", "gas") else "rb2505", "venue": None if k == "other" else "SHFE",
         "kind": k, "amount": -1.5 if i % 2 == 0 else 2.25, "currency": "CNY", "fx_rate_to_base": 1.0}
        for i, k in enumerate(sorted(CASHFLOW_KINDS))
    ]
    cf_tbl = pa.Table.from_pylist(cf_rows, schema=TABLE_SCHEMAS["cashflows"])
    pop_dir = write_execution_record(
        tmp_path / "pop_cf", **_sample_tables(), cashflows=cf_tbl,
        bundle_hash=_SHA_A, signal_file_sha256=_SHA_B, snapshot_manifest_sha256=_SHA_C,
        backend_id=BackendId.NAUTILUS, backend_version="1.231.0", backend_config_sha256=_SHA_D,
    )
    assert read_execution_record(pop_dir).cashflows.equals(cf_tbl)


@pytest.mark.parametrize(("mutation", "expected_field"), [
    ("dup_cashflow_id", "cashflows.cashflow_id"),
    ("invalid_kind", "cashflows.kind"),
    ("zero_fx", "cashflows.fx_rate_to_base"),
    ("neg_fx", "cashflows.fx_rate_to_base"),
    ("nan_amount", "cashflows.amount"),
    ("empty_currency", "cashflows.currency"),
    ("empty_instrument", "cashflows.instrument_id"),
    ("non_monotonic_ts", "cashflows.timestamp_utc"),
    ("bad_ppy", "periods_per_year"),
])
def test_nere3171_cashflows_and_metadata_validation_fail_closed(
    tmp_path: Path, mutation: str, expected_field: str,
) -> None:
    """NERE-3171: cashflows schema/PK/bounds and optional metadata reject malformed values fail-closed."""
    rows = [
        {"cashflow_id": "cf1", "timestamp_utc": _utc("2023-12-28", 10), "session_date": "2023-12-28",
         "instrument_id": "rb2505", "venue": "SHFE", "kind": "funding", "amount": -5.0, "currency": "CNY", "fx_rate_to_base": 1.0},
        {"cashflow_id": "cf2", "timestamp_utc": _utc("2023-12-28", 11), "session_date": "2023-12-28",
         "instrument_id": "rb2505", "venue": "SHFE", "kind": "dividend", "amount": 3.0, "currency": "CNY", "fx_rate_to_base": 1.0},
    ]
    kw: dict[str, object] = {}
    if mutation == "dup_cashflow_id":
        rows[1]["cashflow_id"] = "cf1"
    elif mutation == "invalid_kind":
        rows[0]["kind"] = "rebate"
    elif mutation == "zero_fx":
        rows[0]["fx_rate_to_base"] = 0.0
    elif mutation == "neg_fx":
        rows[0]["fx_rate_to_base"] = -1.0
    elif mutation == "nan_amount":
        rows[0]["amount"] = float("nan")
    elif mutation == "empty_currency":
        rows[0]["currency"] = "   "
    elif mutation == "empty_instrument":
        rows[0]["instrument_id"] = " "
    elif mutation == "non_monotonic_ts":
        rows[0]["timestamp_utc"], rows[1]["timestamp_utc"] = rows[1]["timestamp_utc"], rows[0]["timestamp_utc"]
    elif mutation == "bad_ppy":
        kw["periods_per_year"] = -10.0

    with pytest.raises(ExecutionRecordError, match=expected_field):
        write_execution_record(
            tmp_path / mutation, **_sample_tables(),
            cashflows=pa.Table.from_pylist(rows, schema=TABLE_SCHEMAS["cashflows"]),
            bundle_hash=_SHA_A, signal_file_sha256=_SHA_B, snapshot_manifest_sha256=_SHA_C,
            backend_id=BackendId.NAUTILUS, backend_version="1.231.0", backend_config_sha256=_SHA_D,
            **kw,  # type: ignore[arg-type]
        )


def test_nere3171_c1_bundle_import_rejects_v1_and_accepts_v2(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """NERE-3171 C1: remote bundle_import rejects v1 execution records and accepts 5-table v2 records."""
    from dataclasses import replace
    from tools.remote import bundle_import as bi
    from tools.remote.contracts import ResultBundle, SnapshotFileEntry
    from tools.remote.manifest import compute_bundle_sha256, write_result_bundle

    monkeypatch.setenv("QUANTATION_ENABLE_REMOTE", "1")
    ctx = {"market": "synth"}

    def _make_bundle(name: str, *, legacy_v1: bool) -> Path:
        bdir = tmp_path / name
        rec_rel = Path("execution_records") / "t1" / "k1"
        rec_dir = bdir / rec_rel
        if legacy_v1:
            _write_legacy_v1_record(rec_dir)
        else:
            write_execution_record(
                rec_dir, **_sample_tables(),
                bundle_hash=_SHA_A, signal_file_sha256=_SHA_B, snapshot_manifest_sha256=_SHA_C,
                backend_id=BackendId.VECTORBT_NATIVE, backend_version="1.0", backend_config_sha256=_SHA_D,
            )
        entries = []
        for f in sorted(rec_dir.iterdir()):
            rel = (rec_rel / f.name).as_posix()
            entries.append(SnapshotFileEntry(relpath=rel, sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
                                             size_bytes=f.stat().st_size, role="artifact"))
        draft = ResultBundle(
            bundle_id=f"bnd_{name}", job_id=f"job_{name}", bundle_sha256="0" * 64,
            source_hash=_SHA_A, binding_hash=_SHA_B, profile_hash=_SHA_C,
            output_context=ctx, date_window={"start": "2023-12-28", "feature_end": "2024-01-05", "label_end": "2024-01-05"},
            staging_db_relpath=None, artifacts=tuple(entries), runtime_metadata={},
        )
        bundle = replace(draft, bundle_sha256=compute_bundle_sha256(draft))
        write_result_bundle(bdir / "bundle.json", bundle)
        (bdir / "COMPLETE").write_text("ok\n", encoding="utf-8")
        return bdir

    v1_bdir = _make_bundle("v1_bundle", legacy_v1=True)
    with pytest.raises(ExecutionRecordError, match=r"execution_record\.v1 is retired.*execution_record\.v2"):
        bi.verify_bundle(
            v1_bdir, expected_source_hash=_SHA_A, expected_binding_hash=_SHA_B,
            expected_profile_hash=_SHA_C, expected_output_context=ctx, max_feature_end="2024-01-05",
        )
    with pytest.raises(ExecutionRecordError, match=r"execution_record\.v1 is retired.*execution_record\.v2"):
        bi.import_bundle(
            v1_bdir, tmp_path / "dest_v1", expected_source_hash=_SHA_A, expected_binding_hash=_SHA_B,
            expected_profile_hash=_SHA_C, expected_output_context=ctx, max_feature_end="2024-01-05",
        )

    v2_bdir = _make_bundle("v2_bundle", legacy_v1=False)
    res_v2 = bi.verify_bundle(
        v2_bdir, expected_source_hash=_SHA_A, expected_binding_hash=_SHA_B,
        expected_profile_hash=_SHA_C, expected_output_context=ctx, max_feature_end="2024-01-05",
    )
    assert res_v2.ok, res_v2.errors
