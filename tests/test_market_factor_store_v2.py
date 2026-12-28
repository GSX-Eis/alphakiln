"""Full-cycle Scheme B identities, calendar anchors and Harness storage."""
from __future__ import annotations

import json
from base64 import b64decode
from concurrent.futures import ThreadPoolExecutor, wait
from hashlib import sha256
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from tools.agent_harness.cli import main as harness_main
from utils.market_factor import (
    MARKET_FACTOR_IDENTITY_SCHEMA_VERSION,
    PUBLISH_MANIFEST_SCHEMA_VERSION,
    FactorValueConflictError,
    MarketFactorValueStore,
    PublishedFactorEntry,
    PublishManifest,
    apply_approved_publish,
    approved_view_sql,
    build_identity_record,
    compute_factor_identity_hash,
    create_approved_view,
    load_publish_manifest,
    read_approved_values,
    reader as market_factor_reader,
    remove_published_factor,
    rollback_to_last_known_good,
    writer as market_factor_writer,
)
from utils.session_calendar import CalendarCoverageError, Session, SessionCalendar
from utils.slots import CalendarSlot, ExecutionProfile, MarketSlot, load_slot_config
from utils.time_axis import Frequency


def _identity_options(calendar: SessionCalendar, frequency: str) -> dict:
    return dict(
        factor_id="alpha",
        factor_class="tests.Alpha",
        source_sha256="a" * 64,
        params={},
        frequency=frequency,
        session_view="ETH",
        analysis_mode="cross_sectional",
        bucket_strategy="session" if frequency == "1d" else "segment_anchored",
        calendar_hash=calendar.calendar_hash,
        slot_id="test_market",
        slot_config_hash="b" * 64,
        adjustment_policy="none",
        slot_data_fingerprint={"duckdb_version": "v1", "roll": {"version": 1}},
        code_version="test-code",
    )


def _batch(calendar: SessionCalendar, frequency: str, **identity_overrides: object) -> tuple[pd.DataFrame, dict]:
    options = _identity_options(calendar, frequency) | identity_overrides
    digest, payload = compute_factor_identity_hash(**options)
    record = build_identity_record(factor_identity_hash=digest, payload=payload, code_version_source="test")
    keys = calendar.bar_grid(frequency).iloc[:4]
    frame = keys.assign(
        factor_id=options["factor_id"],
        factor_identity_hash=digest,
        frequency=frequency,
        session_view="ETH",
        instrument_id="X",
        factor_value=np.arange(len(keys), dtype=float),
        source_build_id="test-build",
        calendar_hash=calendar.calendar_hash,
        code_version="test-code",
        created_at=pd.Timestamp("2026-02-01", tz="UTC"),
        batch_id="test-batch",
    )
    return frame, record


@pytest.fixture
def calendar() -> SessionCalendar:
    return SessionCalendar("XSHG", "2026-01-05", "2026-01-16", rth_reference_calendar="XSHG")


@pytest.mark.parametrize("frequency", ["1m", "5m", "15m", "1h", "2h", "4h", "1d", "1w"])
def test_full_cycle_roundtrip(
    tmp_path: Path, calendar: SessionCalendar, frequency: str,
) -> None:
    store = MarketFactorValueStore(tmp_path)
    frame, record = _batch(calendar, frequency)
    receipt = store.append_factor_values(frame, identity_record=record, calendar=calendar)
    canonical = Frequency.parse(frequency).canonical
    assert receipt.inserted == len(frame) > 0
    assert f"factor_id=alpha/frequency={canonical}/year_month=2026-01/" in receipt.shards_written[0]

    filters = dict(slot_id="test_market", factor_id="alpha", frequency=frequency,
                   factor_identity_hash=record["factor_identity_hash"])
    assert store.list_identities(**filters)["slot_id"].tolist() == ["test_market"]
    pd.testing.assert_series_equal(store.read_factor_values(**filters).timestamp_utc, frame.timestamp_utc)
    assert store.read_factor_wide(**filters).iloc[:, 0].tolist() == frame.factor_value.tolist()
    assert store.read_factor_values(slot_id="other_market").empty
    assert store.verify_store(**filters)["total_committed_rows"] == len(frame)
    assert store.verify_store(slot_id="other_market")["batch_count"] == 0
    with duckdb.connect() as conn:
        store.create_view(conn)
        assert conn.execute("SELECT DISTINCT frequency FROM market_factor_values").fetchall() == [(canonical,)]


@pytest.mark.parametrize("frequency", ["1d", "1w"])
def test_daily_and_weekly_require_scheduled_anchor_and_session(
    tmp_path: Path, calendar: SessionCalendar, frequency: str,
) -> None:
    store = MarketFactorValueStore(tmp_path)
    frame, record = _batch(calendar, frequency)
    off_anchor = frame.assign(timestamp_utc=frame.timestamp_utc - pd.Timedelta(minutes=1))
    wrong_session = frame.assign(session_id="2026-01-06")
    for bad in (off_anchor, wrong_session):
        with pytest.raises(ValueError, match="session_id mismatch"):
            store.append_factor_values(bad, identity_record=record, calendar=calendar)
    if frequency == "1w":
        monday = calendar.bar_grid("1d").iloc[0]
        with pytest.raises(ValueError, match="session_id mismatch"):
            store.append_factor_values(
                frame.head(1).assign(timestamp_utc=monday.timestamp_utc, session_id=monday.session_id),
                identity_record=record, calendar=calendar,
            )


def test_v2_identity_hash_binds_slot_and_normalizes_metadata(calendar: SessionCalendar) -> None:
    options = _identity_options(calendar, "5m")
    options["calendar_hash"] = {"X": calendar.calendar_hash, "Y": "d" * 64}
    digest, payload = compute_factor_identity_hash(**options)
    assert payload["schema_version"] == MARKET_FACTOR_IDENTITY_SCHEMA_VERSION == "market_factor_identity.v2"
    reordered = options | {
        "frequency": "5min",
        "calendar_hash": {"Y": "d" * 64, "X": calendar.calendar_hash},
        "slot_data_fingerprint": {"roll": {"version": 1}, "duckdb_version": "v1"},
    }
    assert compute_factor_identity_hash(**reordered)[0] == digest
    for change in (
        {"slot_id": "other_market"},
        {"slot_config_hash": "e" * 64},
        {"calendar_hash": {"X": calendar.calendar_hash, "Y": "f" * 64}},
        {"adjustment_policy": "dynamic_pit"},
        {"slot_data_fingerprint": {"duckdb_version": "v2"}},
    ):
        assert compute_factor_identity_hash(**(options | change))[0] != digest
    for alias, canonical in (("ratio_back", "ratio_back_adjust"), ("panama_canal", "diff_back_adjust")):
        assert compute_factor_identity_hash(**(options | {"adjustment_policy": alias}))[0] == (
            compute_factor_identity_hash(**(options | {"adjustment_policy": canonical}))[0]
        )


def test_weekly_bitwise_idempotency_and_conflicts(tmp_path: Path, calendar: SessionCalendar) -> None:
    store = MarketFactorValueStore(tmp_path)
    frame, record = _batch(calendar, "1w")
    frame["factor_value"] = [np.nan, 1.25]
    assert store.append_factor_values(frame, identity_record=record, calendar=calendar).inserted == 2
    alternate_nan = np.array([0x7FF8000000000042], dtype=np.uint64).view(np.float64)[0]
    repeated = frame.assign(factor_value=[alternate_nan, 1.25])
    assert store.append_factor_values(repeated, calendar=calendar).skipped == 2
    for change in ([1, 1.25], [np.nan, np.nextafter(1.25, np.inf)]):
        with pytest.raises(FactorValueConflictError):
            store.append_factor_values(frame.assign(factor_value=change), calendar=calendar)
    assert store.verify_store()["committed_shard_count"] == 1


def test_uncommitted_weekly_shards_are_invisible_to_slot_reads(
    tmp_path: Path, calendar: SessionCalendar, monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = MarketFactorValueStore(tmp_path)
    frame, record = _batch(calendar, "1w")
    store.append_factor_values(frame.head(1), identity_record=record, calendar=calendar)
    original_append = market_factor_writer._append_jsonl_line
    before_commit, release = Event(), Event()

    def pause_before_commit(path: Path, row: dict) -> None:
        if path == store.batches_path:
            before_commit.set()
            assert release.wait(15), "Writer was not released"
        original_append(path, row)

    monkeypatch.setattr(market_factor_writer, "_append_jsonl_line", pause_before_commit)
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(store.append_factor_values, frame.tail(1), calendar=calendar)
        try:
            assert before_commit.wait(15), "Writer did not reach the batch commit"
            assert len(list(store.parquet_root.rglob("*.parquet"))) == 2
            assert len(store.read_factor_values(slot_id="test_market", frequency="1w")) == 1
        finally:
            release.set()
        assert pending.result(timeout=15).inserted == 1
    assert len(store.read_factor_values(slot_id="test_market", frequency="1w")) == 2


def test_historical_v1_is_readable_and_read_only(tmp_path: Path, calendar: SessionCalendar) -> None:
    store = MarketFactorValueStore(tmp_path)
    frame, record = _batch(calendar, "5m")
    receipt = store.append_factor_values(frame, identity_record=record, calendar=calendar)

    # Construct the historical identity and ledger fields independently of the v2 writer.
    payload = json.loads(record["identity_payload_json"])
    slot_fields = ("slot_id", "slot_config_hash", "adjustment_policy", "slot_data_fingerprint")
    for field in slot_fields:
        del payload[field]
        del record[field]
    payload["schema_version"] = "market_factor_identity.v1"
    payload["source_identity"] = {"source_build_id": "test-build"}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    digest = sha256(encoded.encode()).hexdigest()
    old_options = {field: value for field, value in _identity_options(calendar, "5m").items() if field not in slot_fields}
    assert compute_factor_identity_hash(
        **old_options, source_build_id="test-build", schema_version="market_factor_identity.v1",
    )[0] == digest
    record.update(factor_identity_hash=digest, identity_payload_json=encoded,
                  source_schema_version=payload["schema_version"])
    batch = json.loads(store.batches_path.read_bytes())
    batch.pop("slot_id")
    batch["factor_identity_hash"] = digest
    old_path = store.parquet_root / receipt.shards_written[0]
    legacy_path = old_path.with_name(f"part-{digest[:12]}-historical.parquet")
    shard = pq.ParquetFile(old_path).read()
    shard = shard.set_column(
        shard.schema.get_field_index("factor_identity_hash"), "factor_identity_hash",
        pa.array([digest] * len(frame)),
    )
    pq.write_table(shard, legacy_path)
    old_path.unlink()
    batch["shards"][0]["part_path"] = str(legacy_path.relative_to(store.parquet_root))
    store.identities_path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    store.batches_path.write_text(json.dumps(batch) + "\n", encoding="utf-8")
    paths = (store.identities_path, store.batches_path, legacy_path)
    historical_bytes = [path.read_bytes() for path in paths]

    assert store.list_identities(factor_identity_hash=digest)["slot_id"].isna().all()
    assert store.read_factor_values(factor_identity_hash=digest).factor_value.tolist() == frame.factor_value.tolist()
    assert store.verify_store(factor_identity_hash=digest)["ok"]
    assert store.read_factor_values(slot_id="test_market").empty
    replay = frame.assign(factor_identity_hash=digest)
    with pytest.raises(ValueError, match="read-only"):
        store.append_factor_values(replay, calendar=calendar)
    with pytest.raises(ValueError, match="read-only"):
        store.append_factor_values(replay, identity_record=record, calendar=calendar)
    assert [path.read_bytes() for path in paths] == historical_bytes

    store.append_factor_values(frame, identity_record=_batch(calendar, "5m")[1], calendar=calendar)
    assert store.verify_store()["identity_count"] == 2
    assert store.verify_store()["ok"]
    assert len(store.read_factor_values()) == 2 * len(frame)
    assert all(path.read_bytes().startswith(previous) for path, previous in zip(paths, historical_bytes))


def test_filtered_audit_validates_identity_and_only_checks_matching_shards(
    tmp_path: Path, calendar: SessionCalendar,
) -> None:
    store = MarketFactorValueStore(tmp_path)
    frame, record = _batch(calendar, "1d")
    store.append_factor_values(frame, identity_record=record, calendar=calendar)
    other, other_record = _batch(calendar, "1d", slot_id="other_market")
    other_receipt = store.append_factor_values(other, identity_record=other_record, calendar=calendar)
    assert store.read_factor_wide().shape == (len(frame), 2)

    (store.parquet_root / other_receipt.shards_written[0]).unlink()
    assert store.verify_store(slot_id="test_market")["ok"]
    assert store.verify_store(slot_id="other_market")["missing_shards"] == list(other_receipt.shards_written)

    records = [json.loads(line) for line in store.identities_path.read_text().splitlines()]
    records[0]["slot_config_hash"] = "c" * 64
    store.identities_path.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
    report = store.verify_store(factor_identity_hash=record["factor_identity_hash"])
    assert not report["ok"]
    assert report["invalid_identities"][0]["factor_identity_hash"] == record["factor_identity_hash"]
    assert "slot_config_hash" in report["invalid_identities"][0]["error"]


@pytest.mark.parametrize("mode, frequency", [("explicit", "2h"), ("json", "4h"), ("yaml", "1w")])
def test_harness_v2_slot_roundtrip(
    tmp_path: Path, calendar: SessionCalendar, capsys: pytest.CaptureFixture[str], mode: str, frequency: str,
) -> None:
    root = tmp_path / "store"
    input_path = tmp_path / "factor.csv"
    if mode == "explicit":
        calendar_flags = ["--calendar", "XSHG", "--calendar-start", "2026-01-05", "--calendar-end", "2026-01-16"]
        metadata_flags = ["--slot-id", "test_market", "--slot-config-hash", "b" * 64, "--adjustment-policy", "none"]
        slot_config_hash = "b" * 64
    else:
        example = Path(__file__).resolve().parents[1] / "examples/declarative_crypto/slot.yaml"
        document = yaml.safe_load(example.read_text(encoding="utf-8"))
        document["slot_id"] = "test_market"
        document["calendar"] = {
            "provider": "pmc",
            "options": {"start": "2026-01-05", "end": "2026-01-16", "calendar_id": "XSHG"},
        }
        path = tmp_path / f"slot.{mode}"
        path.write_text(json.dumps(document) if mode == "json" else yaml.safe_dump(document), encoding="utf-8")
        calendar_flags = ["--slot-config", str(path)]
        metadata_flags = []
        slot_config_hash = load_slot_config(path).slot_config_hash

    keys = calendar.bar_grid(frequency).head(2).assign(instrument_id="X", factor_value=[1.25, np.nan])
    keys.to_csv(input_path, index=False)

    def cli(command: str, *flags: str, expected: int = 0) -> dict:
        rc = harness_main([
            command, "--factor-values-store", str(root), "--json", "--output-root", str(tmp_path / "out"), *flags,
        ])
        payload = json.loads(capsys.readouterr().out)
        assert rc == payload["exit_code"] == expected, payload
        return payload["metrics"]

    receipt = cli(
        "write-factor-values", "--input", str(input_path), "--factor-id", "alpha", "--frequency", frequency,
        "--analysis-mode", "time_series", "--slot-data-fingerprint", '{"duckdb":"v1"}',
        "--factor-source-sha256", "a" * 64,
        *calendar_flags, *metadata_flags,
    )
    assert receipt["inserted"] == 2
    identity = receipt["identity_record"]
    assert identity["source_schema_version"] == "market_factor_identity.v2"
    assert identity["slot_config_hash"] == slot_config_hash
    assert identity["slot_data_fingerprint"] == {"duckdb": "v1"}
    assert identity["slot_id"] == "test_market"
    filters = ["--slot-id", "test_market", "--factor-id", "alpha", "--frequency", frequency,
               "--factor-identity-hash", receipt["factor_identity_hash"]]
    output_csv = tmp_path / "export.csv"
    read = cli("read-factor-values", *filters, "--list-identities", "--limit", "2", "--out", str(output_csv))
    assert read["row_count"] == 2
    assert read["identity_count"] == 1
    assert [row["session_id"] for row in read["preview"]] == keys.session_id.tolist()
    assert read["preview"][1]["factor_value"] is None
    assert cli("verify-factor-values", *filters)["total_committed_rows"] == 2
    assert cli("verify-factor-values", "--slot-id", "unknown")["batch_count"] == 0

    modified = pd.read_csv(output_csv)
    modified.loc[0, "factor_value"] = 58.0
    modified.to_csv(output_csv, index=False)
    cli("write-factor-values", "--input", str(output_csv), "--slot-id", "other_market", *calendar_flags, expected=2)
    assert cli("write-factor-values", "--input", str(output_csv), *calendar_flags, expected=4)["conflict_count"] == 1


def _reject_nonstandard_json_constant(token: str) -> object:
    raise AssertionError(f"Non-RFC-8259 JSON constant emitted: {token!r}")


def _run_storage_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], command: str, *flags: str,
) -> dict:
    rc = harness_main([
        command, "--factor-values-store", str(tmp_path / "store"),
        "--output-root", str(tmp_path / "out"), *flags,
    ])
    raw_stdout = capsys.readouterr().out
    result = json.loads(raw_stdout, parse_constant=_reject_nonstandard_json_constant)
    assert rc == result["exit_code"]
    return result


@pytest.fixture
def weekly_csv_flags() -> tuple[str, ...]:
    return (
        "--factor-id", "alpha", "--frequency", "1w", "--analysis-mode", "time_series",
        "--calendar", "XSHG", "--calendar-start", "2026-01-05", "--calendar-end", "2026-01-16",
        "--slot-id", "test_market", "--slot-config-hash", "b" * 64,
        "--adjustment-policy", "none", "--slot-data-fingerprint", "bars-v1",
    )


def test_harness_slot_csv_reuses_definition_across_files(
    tmp_path: Path, calendar: SessionCalendar, capsys: pytest.CaptureFixture[str],
    weekly_csv_flags: tuple[str, ...],
) -> None:
    keys = calendar.bar_grid("1w").assign(instrument_id="X")
    for row, value, filename in (
        (0, 1.25, "first.csv"),
        (1, 9.0, "next.csv"),
        (0, np.nextafter(1.25, np.inf), "conflict.csv"),
    ):
        keys.iloc[[row]].assign(factor_value=value).to_csv(tmp_path / filename, index=False)

    def write(filename: str) -> dict:
        return _run_storage_cli(
            tmp_path, capsys, "write-factor-values", "--input", str(tmp_path / filename), *weekly_csv_flags,
            "--factor-source-sha256", "a" * 64,
        )

    missing_digest = _run_storage_cli(
        tmp_path, capsys, "write-factor-values", "--input", str(tmp_path / "first.csv"), *weekly_csv_flags,
    )
    assert missing_digest["exit_code"] == 2
    assert "--factor-source-sha256" in missing_digest["metrics"]["message"]
    first, appended, conflict = (write(filename) for filename in ("first.csv", "next.csv", "conflict.csv"))
    identity_hash = first["metrics"]["factor_identity_hash"]
    assert first["exit_code"] == appended["exit_code"] == 0
    assert conflict["exit_code"] == 4, conflict
    assert appended["metrics"]["factor_identity_hash"] == conflict["metrics"]["factor_identity_hash"] == identity_hash
    stored = MarketFactorValueStore(tmp_path / "store").read_factor_values(slot_id="test_market")
    assert stored["factor_value"].tolist() == [1.25, 9.0]


def test_harness_full_csv_preserves_float64_on_replay(
    tmp_path: Path, calendar: SessionCalendar, capsys: pytest.CaptureFixture[str],
    weekly_csv_flags: tuple[str, ...],
) -> None:
    input_path, output = tmp_path / "input.csv", tmp_path / "export.csv"
    calendar.bar_grid("1w").head(1).assign(instrument_id="X", factor_value=0.1).to_csv(input_path, index=False)
    write = _run_storage_cli(
        tmp_path, capsys, "write-factor-values", "--input", str(input_path), *weekly_csv_flags,
        "--factor-source-sha256", "a" * 64,
    )
    assert write["exit_code"] == 0, write
    read = _run_storage_cli(tmp_path, capsys, "read-factor-values", "--slot-id", "test_market", "--out", str(output))
    assert read["exit_code"] == 0, read

    def replay() -> dict:
        return _run_storage_cli(
            tmp_path, capsys, "write-factor-values", "--input", str(output),
            "--calendar", "XSHG", "--calendar-start", "2026-01-05", "--calendar-end", "2026-01-16",
        )

    original = replay()
    assert original["exit_code"] == 0 and original["metrics"]["skipped"] == 1
    replayed_identity = original["metrics"]["identity_record"]
    for nullable_col in ("db_id", "profile_hash", "market_domain"):
        assert replayed_identity[nullable_col] is None
    assert "NaN" not in json.dumps(original, allow_nan=False)
    exported = output.read_text(encoding="utf-8")
    assert ",0.1," in exported
    output.write_text(exported.replace(",0.1,", ",0.10000000000000002,"), encoding="utf-8")
    conflict = replay()
    assert conflict["exit_code"] == 4, conflict
    assert conflict["metrics"]["examples"][0]["incoming"] == np.nextafter(0.1, np.inf)


@pytest.mark.parametrize("corruption", ["swapped_slots", "wrong_batch"])
def test_shard_content_must_match_its_identity_and_batch(
    tmp_path: Path, calendar: SessionCalendar, corruption: str,
) -> None:
    store = MarketFactorValueStore(tmp_path)
    a, a_record = _batch(calendar, "1w", slot_id="slot_a")
    b, b_record = _batch(calendar, "1w", slot_id="slot_b")
    a = a.head(1).assign(factor_value=1.25, batch_id="a")
    b = b.head(1).assign(factor_value=9.0, batch_id="b")
    a_receipt = store.append_factor_values(a, identity_record=a_record, calendar=calendar)
    b_receipt = store.append_factor_values(b, identity_record=b_record, calendar=calendar)
    a_path = store.parquet_root / a_receipt.shards_written[0]
    b_path = store.parquet_root / b_receipt.shards_written[0]
    if corruption == "swapped_slots":
        a_shard, b_shard = a_path.read_bytes(), b_path.read_bytes()
        a_path.write_bytes(b_shard)
        b_path.write_bytes(a_shard)
    else:
        shard = pq.ParquetFile(b_path).read()
        shard = shard.set_column(shard.schema.get_field_index("batch_id"), "batch_id", pa.array(["wrong"]))
        pq.write_table(shard, b_path)

    full_audit = store.verify_store()
    slot_audit = store.verify_store(slot_id="slot_b")
    scoped_read = store.read_factor_values(slot_id="slot_b")
    assert not full_audit["ok"] and not slot_audit["ok"], (full_audit, slot_audit, scoped_read)
    expected_fields = ["batch_id", "factor_identity_hash"] if corruption == "swapped_slots" else ["batch_id"]
    assert slot_audit["shard_metadata_mismatches"] == [
        {"part_path": b_receipt.shards_written[0], "fields": expected_fields},
    ]
    assert scoped_read.empty
    expected_values = [] if corruption == "swapped_slots" else [1.25]
    assert store.read_factor_values()["factor_value"].tolist() == expected_values
    with duckdb.connect() as conn:
        store.create_view(conn)
        assert conn.execute("SELECT factor_value FROM market_factor_values").fetchnumpy()["factor_value"].tolist() == (
            expected_values
        )


def test_shard_rows_record_the_committed_batch_id(tmp_path: Path, calendar: SessionCalendar) -> None:
    store = MarketFactorValueStore(tmp_path)
    frame, record = _batch(calendar, "1w")
    frame["batch_id"] = ["original_a", "original_b"]
    receipt = store.append_factor_values(frame, identity_record=record, calendar=calendar)
    assert store.read_factor_values()["batch_id"].tolist() == [receipt.batch_id] * 2
    assert store.verify_store()["ok"]


def test_stage2_v1_mixed_batch_shard_survives_upgrade(tmp_path: Path) -> None:
    fixture_path = Path(__file__).parent / "fixtures" / "market_factor_v1_mixed_batch.json"
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
    store = MarketFactorValueStore(tmp_path)
    original_files = {tmp_path / path: b64decode(contents) for path, contents in fixture["files_base64"].items()}
    for path, contents in original_files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(contents)

    rows = store.read_factor_values()
    assert list(zip(rows["batch_id"], rows["factor_value"])) == [("a", 1.25), ("b", 9.0)]
    with duckdb.connect() as conn:
        store.create_view(conn)
        assert conn.execute(
            "SELECT batch_id, factor_value FROM market_factor_values ORDER BY timestamp_utc"
        ).fetchall() == [("a", 1.25), ("b", 9.0)]
    assert store.verify_store()["ok"]
    assert store.verify_store(factor_id="legacy_mixed")["ok"]
    assert all(path.read_bytes() == contents for path, contents in original_files.items())

    shard_path = next(path for path in original_files if path.suffix == ".parquet")
    table = pq.ParquetFile(shard_path).read()
    identity_col = table.schema.get_field_index("factor_identity_hash")
    table = table.set_column(
        identity_col, "factor_identity_hash", pa.array([rows["factor_identity_hash"].iloc[0], "f" * 64]),
    )
    pq.write_table(table, shard_path)
    assert store.read_factor_values()["batch_id"].tolist() == ["a"]
    assert store.verify_store(factor_id="legacy_mixed")["shard_metadata_mismatches"] == [
        {"part_path": str(shard_path.relative_to(store.parquet_root)), "fields": ["factor_identity_hash"]},
    ]


@pytest.mark.parametrize("field, wrong_value", [("batch_id", "z"), ("factor_identity_hash", "f" * 64)])
def test_v2_replay_rejects_candidate_with_wrong_shard_ownership(
    tmp_path: Path, calendar: SessionCalendar, field: str, wrong_value: str,
) -> None:
    store = MarketFactorValueStore(tmp_path)
    frame, record = _batch(calendar, "1w")
    receipt = store.append_factor_values(frame, identity_record=record, calendar=calendar)
    shard_path = store.parquet_root / receipt.shards_written[0]
    table = pq.ParquetFile(shard_path).read()
    table = table.set_column(table.schema.get_field_index(field), field, pa.array([wrong_value] * len(frame)))
    pq.write_table(table, shard_path)
    ledger_before = store.batches_path.read_bytes()
    shard_before = shard_path.read_bytes()
    assert store.read_factor_values().empty
    assert not store.verify_store()["ok"]

    with pytest.raises(ValueError, match=field) as error:
        store.append_factor_values(frame, identity_record=record, calendar=calendar)
    assert str(shard_path.relative_to(store.parquet_root)) in str(error.value)
    assert store.batches_path.read_bytes() == ledger_before
    assert shard_path.read_bytes() == shard_before
    assert list(store.parquet_root.rglob("*.parquet")) == [shard_path]


@pytest.fixture(scope="module")
def _c3_cross_market_fixture(tmp_path_factory):
    import shutil
    from data_pipeline.loaders.market_bar_importer import import_market_bars
    from slots import build_slot_from_config
    from utils.market_db import init_market_db, load_market_db_profile_yaml
    from utils.slots import ExecutionProfile, ProviderConfig, SlotConfig
    from utils.time_axis import BarSchedule

    root = Path(__file__).resolve().parents[1]
    base_dir = tmp_path_factory.mktemp("c3_cross_market")
    start_d, end_d = "2026-03-02", "2026-03-10"
    cal_us = SessionCalendar("XNYS", start_d, end_d)
    cal_cn = SessionCalendar("XSHG", start_d, end_d)
    us_sessions = [s.strftime("%Y-%m-%d") for s in cal_us.sessions()]
    cn_sessions = [s.strftime("%Y-%m-%d") for s in cal_cn.sessions()]
    syms_us = ["AAPL.XNAS", "MSFT.XNAS", "NVDA.XNAS", "AMZN.XNAS"]
    syms_cn = ["000001.XSHE", "000002.XSHE", "000003.XSHE", "000004.XSHE"]

    us_template = base_dir / "us_template.duckdb"
    init_market_db(us_template, load_market_db_profile_yaml(root / "config/markets/us_equity/database.yaml"))
    sched = BarSchedule(cal_us, Frequency.parse("1d"), bucket_strategy="session")

    def _build_us_slot(tag: str, adj_policy: str):
        db_path = base_dir / f"{tag}.duckdb"
        shutil.copy2(us_template, db_path)
        rows = []
        for idx, session_day in enumerate(us_sessions):
            ts_utc = sched.for_session(session_day).start_utc.item()
            for sym_idx, sym in enumerate(syms_us):
                # AAPL.XNAS is suspended (no bar) on idx=2 and present-but-out-of-pool on idx=3, then re-enters at idx=4.
                if sym_idx == 0 and idx == 2:
                    continue
                factor_val = (2.0 if idx >= 4 else 1.0) if adj_policy == "dynamic_pit" else 1.0
                adj_px = 100.0 + idx * 2.0 + sym_idx * 10.0
                raw_px = adj_px / factor_val
                rows.append({
                    "timestamp_utc": ts_utc,
                    "instrument_id": sym,
                    "frequency": "1d",
                    "open": raw_px,
                    "high": raw_px + 1.0,
                    "low": raw_px - 1.0,
                    "close": raw_px,
                    "volume": 100.0 * factor_val,
                    "factor": factor_val,
                    "source": "syn",
                    "data_version": "c3",
                })
        meta = pd.DataFrame([
            {
                "instrument_id": sym,
                "exchange": "XNAS",
                "asset_class": "equity",
                "calendar_id": "XNYS",
                "rth_reference_calendar": "XNYS",
                "timezone": "America/New_York",
                "price_adjustment": "split_dividend_factor" if adj_policy == "dynamic_pit" else "none",
            }
            for sym in syms_us
        ])
        with duckdb.connect(str(db_path)) as conn:
            import_market_bars(conn, pd.DataFrame(rows), meta)
            conn.execute(
                "CREATE VIEW c3_bars AS "
                "SELECT instrument_id, timestamp_utc, open, high, low, close, volume, factor FROM market_bars_1d"
            )
        return build_slot_from_config(
            SlotConfig(
                1,
                f"c3_{tag}",
                ProviderConfig("pmc", {"calendar_id": "XNYS", "start": us_sessions[0], "end": us_sessions[-1]}),
                ProviderConfig(
                    "duckdb_table",
                    {
                        "path": str(db_path),
                        "table": "c3_bars",
                        "frequency": "1d",
                        "timestamp_anchor": "bar_start",
                        "source_timezone": "America/New_York",
                        "volume_mode": "interval",
                        "data_version": "c3",
                        "column_mapping": {
                            "timestamp_utc": "timestamp",
                            **{col: col for col in ("instrument_id", "open", "high", "low", "close", "volume")},
                        },
                    },
                ),
                ProviderConfig("static", {"instruments": {s: {"asset_class": "equity", "currency": "USD"} for s in syms_us}}),
                ProviderConfig("none"),
                ProviderConfig("open"),
                ExecutionProfile("close", "close", 0, 0, "decimal", "endpoints_only", "cross_session"),
                market_domain="us_equity",
            ),
            base_dir=base_dir,
        )

    cn_db = base_dir / "cn_dyn.duckdb"
    init_market_db(cn_db, load_market_db_profile_yaml(root / "config/markets/cn_equity/database.yaml"))
    cn_rows = []
    for idx, session_day in enumerate(cn_sessions):
        for sym_idx, sym in enumerate(syms_cn):
            if sym_idx == 0 and idx == 2:
                continue
            factor_val = 2.0 if idx >= 4 else 1.0
            adj_px = 100.0 + idx * 2.0 + sym_idx * 10.0
            raw_px = adj_px / factor_val
            cn_rows.append({
                "stock_code": sym,
                "date": pd.Timestamp(session_day),
                "open": raw_px,
                "high": raw_px + 1.0,
                "low": raw_px - 1.0,
                "close": raw_px,
                "volume": 100.0 * factor_val,
                "money": adj_px * 100.0,
                "factor": factor_val,
            })
    with duckdb.connect(str(cn_db)) as conn:
        conn.from_df(pd.DataFrame(cn_rows)).create("price_data_daily")

    return {
        "us_sessions": us_sessions,
        "cn_sessions": cn_sessions,
        "syms_us": syms_us,
        "syms_cn": syms_cn,
        "us_dyn_slot": _build_us_slot("us_dyn", "dynamic_pit"),
        "us_none_slot": _build_us_slot("us_none", "none"),
        "cn_db": cn_db,
    }


def _make_c3_reentry_factor_cls():
    from utils.factor_base import FactorBase

    class _ReentryRatioFactor(FactorBase):
        STOCK_CHUNK_INDEPENDENT = True

        def _get_cache_inputs(self):
            return {"pool_mode": self.dynamic_pool_mode}

        def _get_raw_data_for_factor(self) -> pd.DataFrame:
            return self._fetch_raw_data(["close", "volume"], table_name="price_data")

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            if "date" in data.columns and "code" in data.columns:
                wide = data.pivot(index="date", columns="code", values="close").sort_index()
                return wide / wide.rolling(2, min_periods=1).mean() - 1.0
            grid = self.slot.calendar.bar_grid(
                self._frequency_route.frequency, self.start_date, self.end_date, view=self.session_view,
            )
            max_ts = data["timestamp_utc"].max()
            legal_ts = pd.DatetimeIndex(sorted(grid.loc[grid["timestamp_utc"] <= max_ts, "timestamp_utc"].unique()))
            wide = data.pivot(index="timestamp_utc", columns="instrument_id", values="close").reindex(legal_ts)
            ratio_wide = wide / wide.rolling(2, min_periods=1).mean() - 1.0
            key_index = pd.MultiIndex.from_frame(data[["timestamp_utc", "instrument_id"]])
            ratio = ratio_wide.stack(future_stack=True).reindex(key_index).to_numpy()
            return data[["timestamp_utc", "instrument_id"]].assign(factor_value=ratio)

    return _ReentryRatioFactor


@pytest.mark.parametrize("market", ["us_equity", "ashare"])
@pytest.mark.parametrize("dynamic_pool_mode,expected_reentry", [
    ("raw", 0.0), ("both", 0.0), ("factor", 108 / 107 - 1),
])
def test_cross_market_reentry_and_chunk_parity_c3(
    _c3_cross_market_fixture, tmp_path: Path, market: str, dynamic_pool_mode: str, expected_reentry: float,
) -> None:
    """C3 (I4): pool re-entry window semantics, dynamic chunk parity & unfiltered chunk parity."""
    us_sessions = _c3_cross_market_fixture["us_sessions"]
    cn_sessions = _c3_cross_market_fixture["cn_sessions"]
    syms_us = _c3_cross_market_fixture["syms_us"]
    syms_cn = _c3_cross_market_fixture["syms_cn"]
    us_dyn_slot = _c3_cross_market_fixture["us_dyn_slot"]
    cn_db = _c3_cross_market_fixture["cn_db"]

    reentry_cls = _make_c3_reentry_factor_cls()
    cache_dir = tmp_path / "fcache"

    if market == "us_equity":
        sessions, syms = us_sessions, syms_us
        base_kwargs = dict(
            slot=us_dyn_slot, data_frequency="1d", analysis_mode="cross_sectional",
            use_dynamic_pool=True, dynamic_pool_mode=dynamic_pool_mode, cache_dir=str(cache_dir),
        )
    else:
        sessions, syms = cn_sessions, syms_cn
        base_kwargs = dict(
            duckdb_path=str(cn_db), data_frequency="daily", pit_enabled=True,
            use_dynamic_pool=True, dynamic_pool_mode=dynamic_pool_mode, cache_dir=str(cache_dir),
        )

    pools = {sessions[0]: syms, sessions[2]: syms[1:], sessions[4]: syms}
    factor = reentry_cls(
        None, "reentry_c3", sessions[0], sessions[-1],
        stock_pool=syms, stock_pools_by_period=pools, **base_kwargs,
    )
    chunk_factors = [
        reentry_cls(
            None, "reentry_c3", sessions[0], sessions[-1],
            stock_pool=syms[offset:offset + 2],
            stock_pools_by_period={
                day: [s for s in members if s in syms[offset:offset + 2]]
                for day, members in pools.items()
            },
            **base_kwargs,
        )
        for offset in range(0, len(syms), 2)
    ]

    try:
        filtered = factor.get_factor_values(force_recalculate=True)
        day_labels = (
            filtered.index.tz_convert("America/New_York").strftime("%Y-%m-%d")
            if market == "us_equity" else filtered.index.strftime("%Y-%m-%d")
        )
        out_of_pool = filtered.loc[day_labels.isin(sessions[2:4]), syms[0]]
        assert len(out_of_pool) == 2 and out_of_pool.isna().all()
        reentry_val = filtered.loc[day_labels == sessions[4], syms[0]]
        assert len(reentry_val) == 1
        assert reentry_val.iloc[0] == pytest.approx(expected_reentry, abs=1e-12, rel=0)

        # Verify dynamic-pool semantics match across stock chunks (not via unfiltered fallback).
        dyn_chunks = [cf.get_factor_values(force_recalculate=True) for cf in chunk_factors]
        dyn_chunked = pd.concat(dyn_chunks, axis=1).sort_index()[syms]
        pd.testing.assert_frame_equal(dyn_chunked, filtered[syms], check_exact=False, rtol=0.0, atol=1e-12)
    finally:
        for item in (factor, *chunk_factors):
            item.close()


@pytest.mark.parametrize("market", ["us_equity", "ashare"])
def test_cross_market_unfiltered_chunk_parity_c3(
    _c3_cross_market_fixture, tmp_path: Path, market: str,
) -> None:
    """C3: engine-level STOCK_CHUNK_INDEPENDENT unfiltered chunk parity across markets."""
    us_sessions = _c3_cross_market_fixture["us_sessions"]
    cn_sessions = _c3_cross_market_fixture["cn_sessions"]
    syms_us = _c3_cross_market_fixture["syms_us"]
    syms_cn = _c3_cross_market_fixture["syms_cn"]
    reentry_cls = _make_c3_reentry_factor_cls()
    cache_dir = tmp_path / "fcache_chunk"

    if market == "us_equity":
        sessions, syms = us_sessions, syms_us
        factor = reentry_cls(
            None, "reentry_c3", sessions[0], sessions[-1],
            stock_pool=syms, slot=_c3_cross_market_fixture["us_dyn_slot"],
            data_frequency="1d", analysis_mode="cross_sectional", cache_dir=str(cache_dir),
        )
    else:
        sessions, syms = cn_sessions, syms_cn
        factor = reentry_cls(
            None, "reentry_c3", sessions[0], sessions[-1],
            stock_pool=syms, duckdb_path=str(_c3_cross_market_fixture["cn_db"]),
            data_frequency="daily", pit_enabled=True, cache_dir=str(cache_dir),
        )

    try:
        chunked_unfiltered = factor.get_factor_values_unfiltered_chunked(2)
        assert factor.last_performance_metrics.get("stock_chunk_mode") == "verified"
        unfiltered_ref = factor.get_factor_values_unfiltered()
        pd.testing.assert_frame_equal(
            chunked_unfiltered, unfiltered_ref, check_exact=False, rtol=0.0, atol=1e-12,
        )
    finally:
        factor.close()


def test_cross_market_v4_cache_and_scheme_b_v2_isolation_c3(
    _c3_cross_market_fixture, tmp_path: Path,
) -> None:
    """C3: factor-v5 cache key & Scheme B v2 factor_identity_hash determinism and isolation."""
    us_sessions = _c3_cross_market_fixture["us_sessions"]
    cn_sessions = _c3_cross_market_fixture["cn_sessions"]
    syms_us = _c3_cross_market_fixture["syms_us"]
    syms_cn = _c3_cross_market_fixture["syms_cn"]
    us_dyn_slot = _c3_cross_market_fixture["us_dyn_slot"]
    us_none_slot = _c3_cross_market_fixture["us_none_slot"]
    cn_db = _c3_cross_market_fixture["cn_db"]

    reentry_cls = _make_c3_reentry_factor_cls()
    pools_us = {us_sessions[0]: syms_us, us_sessions[2]: syms_us[1:], us_sessions[4]: syms_us}
    pools_cn = {cn_sessions[0]: syms_cn, cn_sessions[2]: syms_cn[1:], cn_sessions[4]: syms_cn}
    cache_dir = tmp_path / "fcache"

    kw_us = dict(
        stock_pool=syms_us, data_frequency="1d", analysis_mode="cross_sectional",
        use_dynamic_pool=True, dynamic_pool_mode="factor", stock_pools_by_period=pools_us,
        cache_dir=str(cache_dir),
    )
    kw_cn = dict(
        stock_pool=syms_cn, duckdb_path=str(cn_db), data_frequency="daily",
        use_dynamic_pool=True, dynamic_pool_mode="factor", stock_pools_by_period=pools_cn,
        cache_dir=str(cache_dir),
    )
    f_us_dyn = reentry_cls(None, "reentry_c3", us_sessions[0], us_sessions[-1], slot=us_dyn_slot, **kw_us)
    f_us_dyn_repeat = reentry_cls(None, "reentry_c3", us_sessions[0], us_sessions[-1], slot=us_dyn_slot, **kw_us)
    f_us_none = reentry_cls(None, "reentry_c3", us_sessions[0], us_sessions[-1], slot=us_none_slot, **kw_us)
    f_us_pit_off = reentry_cls(
        None, "reentry_c3", us_sessions[0], us_sessions[-1], slot=us_dyn_slot, pit_enabled=False, **kw_us,
    )
    f_cn_dyn = reentry_cls(None, "reentry_c3", cn_sessions[0], cn_sessions[-1], pit_enabled=True, **kw_cn)
    f_cn_pit_off = reentry_cls(None, "reentry_c3", cn_sessions[0], cn_sessions[-1], pit_enabled=False, **kw_cn)

    try:
        probe_raw = pd.DataFrame({"date": pd.to_datetime([us_sessions[0]]), "code": [syms_us[0]], "close": [100.0]})
        k_us_dyn = f_us_dyn._get_cache_key(probe_raw)
        k_us_dyn_repeat = f_us_dyn_repeat._get_cache_key(probe_raw)
        k_us_none = f_us_none._get_cache_key(probe_raw)
        k_us_pit_off = f_us_pit_off._get_cache_key(probe_raw)
        k_cn_dyn = f_cn_dyn._get_cache_key(probe_raw)
        k_cn_pit_off = f_cn_pit_off._get_cache_key(probe_raw)

        assert k_us_dyn == k_us_dyn_repeat
        all_cache_keys = [k_us_dyn, k_us_none, k_us_pit_off, k_cn_dyn, k_cn_pit_off]
        assert all(isinstance(key, str) and key.startswith("factor-v5-") for key in all_cache_keys)
        assert len(set(all_cache_keys)) == 5

        store = MarketFactorValueStore(tmp_path / "store_c3")
        repeat_store = MarketFactorValueStore(tmp_path / "store_c3_repeat")
        r_us_dyn = f_us_dyn.save_factor_values(store)
        r_us_dyn_repeat = f_us_dyn_repeat.save_factor_values(repeat_store)
        r_us_none = f_us_none.save_factor_values(store)
        r_us_pit_off = f_us_pit_off.save_factor_values(store)
        r_cn_dyn = f_cn_dyn.save_factor_values(store)
        r_cn_pit_off = f_cn_pit_off.save_factor_values(store)

        assert r_us_dyn.factor_identity_hash == r_us_dyn_repeat.factor_identity_hash
        identity_hashes = [
            r_us_dyn.factor_identity_hash,
            r_us_none.factor_identity_hash,
            r_us_pit_off.factor_identity_hash,
            r_cn_dyn.factor_identity_hash,
            r_cn_pit_off.factor_identity_hash,
        ]
        assert len(set(identity_hashes)) == 5

        id_df = store.list_identities().set_index("factor_identity_hash")
        assert id_df.loc[r_us_dyn.factor_identity_hash, "adjustment_policy"] == "dynamic_pit"
        assert id_df.loc[r_us_none.factor_identity_hash, "adjustment_policy"] == "none"
        assert id_df.loc[r_us_pit_off.factor_identity_hash, "adjustment_policy"] == "dynamic_pit"
        assert id_df.loc[r_cn_dyn.factor_identity_hash, "adjustment_policy"] == "dynamic_pit"
        assert id_df.loc[r_cn_pit_off.factor_identity_hash, "adjustment_policy"] == "none"

        from utils.market_db import load_market_db_profile_yaml

        us_profile = load_market_db_profile_yaml(Path(__file__).resolve().parents[1] / "config/markets/us_equity/database.yaml")
        us_payload = json.loads(id_df.loc[r_us_dyn.factor_identity_hash, "identity_payload_json"])
        cn_payload = json.loads(id_df.loc[r_cn_dyn.factor_identity_hash, "identity_payload_json"])
        assert us_payload["market_domain"] == "us_equity"
        assert us_payload["db_id"] == us_profile.db_id
        assert cn_payload.get("market_domain") != "us_equity"
        assert cn_payload["slot_id"] != us_payload["slot_id"]

        cal_us = SessionCalendar("XNYS", us_sessions[0], us_sessions[-1])
        h_dyn, _ = compute_factor_identity_hash(**(_identity_options(cal_us, "1d") | {"adjustment_policy": "dynamic_pit"}))
        h_none, _ = compute_factor_identity_hash(**(_identity_options(cal_us, "1d") | {"adjustment_policy": "none"}))
        assert h_dyn != h_none

        assert store.verify_store()["ok"] is True
        assert repeat_store.verify_store()["ok"] is True
    finally:
        f_cn_dyn.close()
        f_cn_pit_off.close()


class _ProtocolOnlyCalendar:
    """Minimal custom CalendarSlot (non-SessionCalendar) to verify protocol fallback."""

    def __init__(self, base: SessionCalendar) -> None:
        self._base = base
    @property
    def calendar_hash(self) -> str: return self._base.calendar_hash
    def sessions(self, start=None, end=None) -> pd.DatetimeIndex: return self._base.sessions(start, end)
    def session_at(self, ts_utc, view="ETH", *, frequency=None) -> Session | None: return self._base.session_at(ts_utc, view, frequency=frequency)
    def bar_grid(self, frequency, start=None, end=None, *, view="ETH", bucket_strategy=None) -> pd.DataFrame: return self._base.bar_grid(frequency, start, end, view=view, bucket_strategy=bucket_strategy)


@pytest.mark.parametrize("case_name, expected_exc, match_pattern", [
    ("weekend_ts", ValueError, "session_id mismatch"),
    ("wrong_session_id", ValueError, "session_id mismatch"),
    ("out_of_coverage", CalendarCoverageError, "Calendar covers"),
    ("wrong_calendar_hash", ValueError, "calendar_hash does not match"),
    ("missing_slot_mapping", ValueError, "Missing CalendarSlot for instrument_id='Y'"),
])
def test_vectorized_calendar_validation_rejects_ce1(
    tmp_path: Path, calendar: SessionCalendar, case_name: str, expected_exc: type[Exception], match_pattern: str,
) -> None:
    """CE-1 (I2): vectorized calendar validation preserves exact rejection semantics."""
    store = MarketFactorValueStore(tmp_path / f"ce1_{case_name}")
    frame, record = _batch(calendar, "1d")
    batch = pd.concat([frame, frame.assign(instrument_id="Y")], ignore_index=True)
    cal_map: dict[str, CalendarSlot] = {"X": calendar, "Y": calendar}
    if case_name == "weekend_ts": batch.loc[batch.index[-1], "timestamp_utc"] = pd.Timestamp("2026-01-10 07:00:00+00:00")
    elif case_name == "wrong_session_id": batch.loc[batch.index[-1], "session_id"] = "2026-01-09"
    elif case_name == "out_of_coverage": batch.loc[batch.index[-1], "timestamp_utc"] = pd.Timestamp("2026-02-02 07:00:00+00:00")
    elif case_name == "wrong_calendar_hash": batch.loc[batch.index[-1], "calendar_hash"] = "f" * 64
    elif case_name == "missing_slot_mapping": cal_map.pop("Y")
    with pytest.raises(expected_exc, match=match_pattern):
        store.append_factor_values(batch, identity_record=record, calendar=cal_map)
    if case_name != "missing_slot_mapping":
        proto_map = {"X": _ProtocolOnlyCalendar(calendar), "Y": _ProtocolOnlyCalendar(calendar)}
        with pytest.raises(expected_exc, match=match_pattern):
            store.append_factor_values(batch, identity_record=record, calendar=proto_map)


def test_vectorized_heterogeneous_calendars_and_custom_protocol_ce2(tmp_path: Path) -> None:
    """CE-2 (I2): heterogeneous multi-instrument calendars group and reject accurately."""
    cal_cn = SessionCalendar("XSHG", "2026-01-05", "2026-01-09", rth_reference_calendar="XSHG")
    cal_us = SessionCalendar("XNYS", "2026-01-05", "2026-01-09", rth_reference_calendar="XNYS")
    grid_cn_day2 = cal_cn.bar_grid("5m", view="ETH").loc[lambda d: d["session_id"] == "2026-01-06"].tail(2)
    grid_us = cal_us.bar_grid("5m", view="ETH").iloc[:2]
    opts = _identity_options(cal_cn, "5m") | {"calendar_hash": {"CN_A": cal_cn.calendar_hash, "US_B": cal_us.calendar_hash}}
    digest, payload = compute_factor_identity_hash(**opts)
    rec = build_identity_record(factor_identity_hash=digest, payload=payload, code_version_source="test")
    common = dict(
        factor_id=opts["factor_id"], factor_identity_hash=digest, frequency="5min", session_view="ETH",
        source_build_id="test-build", code_version="test-code", created_at=pd.Timestamp("2026-02-01", tz="UTC"), batch_id="hetero",
    )
    df_cn = grid_cn_day2.assign(instrument_id="CN_A", factor_value=[1.0, 2.0], calendar_hash=cal_cn.calendar_hash, **common)
    df_us = grid_us.assign(instrument_id="US_B", factor_value=[3.0, 4.0], calendar_hash=cal_us.calendar_hash, **common)
    valid_batch = pd.concat([df_cn, df_us], ignore_index=True)
    store = MarketFactorValueStore(tmp_path / "ce2")
    assert store.append_factor_values(valid_batch, identity_record=rec, calendar={"CN_A": cal_cn, "US_B": cal_us}).inserted == 4
    bad_batch = pd.concat([valid_batch.iloc[[0]], df_cn.assign(instrument_id="US_B", calendar_hash=cal_us.calendar_hash).iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="session_id mismatch for 'US_B'"):
        store.append_factor_values(bad_batch, identity_record=rec, calendar={"CN_A": cal_cn, "US_B": cal_us})


class _CE3BridgeFactor:
    start_date, end_date = "2026-01-05", "2026-01-16"
    analysis_mode, slot_config_hash, source_revision, data_version = "cross_sectional", "b" * 64, "rev1", "v1"
    dynamic_pool_mode, use_dynamic_pool, universe_id = None, False, None
    pit_factor_column, pit_window, pit_enabled = None, None, False
    _frequency_route = SimpleNamespace(bar_grid=False)

    def __init__(self, slot_obj, freq: str, view_name: str) -> None:
        self.slot, self.session_view, self.factor_name = slot_obj, view_name, f"ce3_{freq}_{view_name}"
        self.data_frequency = self.output_frequency = freq


@pytest.mark.parametrize("frequency, session_view", [("1d", "ETH"), ("1w", "ETH"), ("5m", "ETH"), ("5m", "RTH")])
def test_vectorized_calendar_parity_and_offgrid_nan_handling_ce3(
    tmp_path: Path, calendar: SessionCalendar, frequency: str, session_view: str,
) -> None:
    """CE-3 (I2): 1d/1w/5m ETH/RTH vectorized check matches scalar session_at and filters off-grid NaN."""
    from utils.market_factor.bridge import save_factor_values

    grid = calendar.bar_grid(frequency, view=session_view)
    probe_ts = list(grid["timestamp_utc"].iloc[:3]) + [
        pd.Timestamp("2026-01-05 03:45:00+00:00"), pd.Timestamp("2026-01-05 00:30:00+00:00"), pd.Timestamp("2026-01-06 07:00:00+00:00"),
    ]
    probe_pairs = pd.DataFrame({
        "timestamp_utc": pd.to_datetime(probe_ts, utc=True),
        "session_id": list(grid["session_id"].iloc[:3]) + ["2026-01-05", "2026-01-05", "2026-01-06"],
    })
    freq_obj = Frequency.parse(frequency)
    bad_vec = market_factor_writer._validate_session_calendar_pairs(calendar, probe_pairs, session_view, freq_obj)
    assert bad_vec is not None
    expected_bad = [
        (ts_val, sid_val) for ts_val, sid_val in zip(probe_pairs["timestamp_utc"], probe_pairs["session_id"])
        if (owner := calendar.session_at(ts_val, session_view, frequency=freq_obj)) is None or owner.session_date != sid_val
    ]
    assert list(zip(bad_vec["timestamp_utc"], bad_vec["session_id"])) == expected_bad

    slot = SimpleNamespace(
        slot_id="ce3_slot", calendar=calendar, bar_feed=SimpleNamespace(provider_kind="synthetic", uses_factor_adjusted_pricing=False),
        universe=None, aux_features=None,
        microstructure=SimpleNamespace(execution_profile=ExecutionProfile("close", "close", 0, 0, "decimal", "endpoints_only", "cross_session")),
        slot_config_hash="b" * 64, adjustment_policy="none", slot_data_fingerprint={"rev": "v1"},
    )
    factor_obj = _CE3BridgeFactor(slot, frequency, session_view)
    valid_idx = pd.DatetimeIndex(grid["timestamp_utc"].iloc[:2]) if frequency == "5m" else pd.DatetimeIndex(grid["session_id"].iloc[:2])
    off_ts = pd.Timestamp("2026-01-05 03:45:00+00:00") if frequency == "5m" else (pd.Timestamp("2026-01-10") if frequency == "1d" else pd.Timestamp("2026-01-07"))
    panel_nan = pd.DataFrame({"A": [1.0, 2.0, np.nan], "B": [3.0, 4.0, np.nan]}, index=valid_idx.append(pd.DatetimeIndex([off_ts])))
    store = MarketFactorValueStore(tmp_path / f"ce3_{frequency}_{session_view}")
    assert save_factor_values(factor_obj, store, factor_values=panel_nan, factor_params={}).inserted == 4
    panel_bad = panel_nan.copy()
    panel_bad.iloc[-1, 0] = 99.0
    with pytest.raises(ValueError, match="outside the Slot output grid"):
        save_factor_values(factor_obj, store, factor_values=panel_bad, factor_params={})


def test_custom_session_calendar_subclass_and_first_error_preserved(calendar: SessionCalendar) -> None:
    """R1-B1: SessionCalendar subclasses keep protocol dispatch and multi-error batches keep first error."""
    class _RestrictedCalendar(SessionCalendar):
        def session_at(self, ts_utc, view="ETH", *, frequency=None):
            owner = super().session_at(ts_utc, view, frequency=frequency)
            return None if owner and owner.session_date == "2026-01-06" else owner

    rcal = _RestrictedCalendar("XSHG", "2026-01-05", "2026-01-09", rth_reference_calendar="XSHG")
    df_sub = rcal.bar_grid("1d").iloc[:2].assign(instrument_id="X", calendar_hash=rcal.calendar_hash)
    with pytest.raises(ValueError, match="session_id mismatch"):
        market_factor_writer._validate_calendars_for_batch(df_sub, "ETH", rcal, Frequency.parse("1d"))

    df_err = calendar.bar_grid("1d").iloc[:2].assign(instrument_id="X", calendar_hash=calendar.calendar_hash)
    df_err.loc[df_err.index[0], "calendar_hash"] = "f" * 64
    df_err.loc[df_err.index[1], "timestamp_utc"] = pd.Timestamp("2026-02-02 07:00", tz="UTC")
    with pytest.raises(ValueError, match="calendar_hash does not match"):
        market_factor_writer._validate_calendars_for_batch(df_err, "ETH", calendar, Frequency.parse("1d"))


@pytest.mark.parametrize("missing", [pd.NA, None, np.nan])
def test_text_validation_nullable_b4(missing: object) -> None:
    """R1-B4: object series with pd.NA/None/NaN raises ValueError, never TypeError."""
    with pytest.raises(ValueError, match="must not contain null/NA"):
        market_factor_writer._validate_text_series(pd.Series(["ok", missing], dtype=object), "source_build_id")


def test_crash_after_publish_preserves_store(tmp_path: Path) -> None:
    """R2-B2: normal append never sweeps uncommitted files; owned recovery removes only write_owner leftovers."""
    import shutil, subprocess, sys
    code = (
        "import os, sys, runpy; from pathlib import Path; "
        "from utils.market_factor import MarketFactorValueStore; from utils.session_calendar import SessionCalendar; "
        "batch = runpy.run_path('tests/test_market_factor_store_v2.py')['_batch']; "
        "cal = SessionCalendar('XSHG', '2026-01-05', '2026-01-16', rth_reference_calendar='XSHG'); "
        "f, r = batch(cal, '1d', factor_id='crashed'); rep = os.replace; "
        "os.replace = lambda s, d: (rep(s, d), os._exit(9) if Path(d).suffix == '.parquet' else None)[0]; "
        "MarketFactorValueStore(sys.argv[1], write_owner='owner-a').append_factor_values(f, identity_record=r, calendar=cal)"
    )
    assert subprocess.run([sys.executable, "-c", code, str(tmp_path)], check=False).returncode == 9
    store = MarketFactorValueStore(tmp_path)
    foreign_dir = store.parquet_root / "factor_id=foreign" / "frequency=1d" / "year_month=2026-01"
    foreign_dir.mkdir(parents=True, exist_ok=True)
    foreign_shard = foreign_dir / "part-foreign-deadbeef.parquet"
    foreign_shard.write_bytes(b"foreign")
    foreign_staging = store.root / ".staging-foreign-deadbeef"
    foreign_staging.mkdir(parents=True, exist_ok=True)
    cal = SessionCalendar("XSHG", "2026-01-05", "2026-01-16", rth_reference_calendar="XSHG")
    f, r = _batch(cal, "1d", factor_id="normal")
    assert store.append_factor_values(f, identity_record=r, calendar=cal).inserted == 4
    assert store.append_factor_values(f, identity_record=r, calendar=cal).skipped == 4
    assert store.verify_store()["ok"] is False  # normal append must not sweep uncommitted leftovers
    with pytest.raises(ValueError, match="write_owner"):
        store.recover_uncommitted()
    assert store.recover_uncommitted(write_owner="owner-a") >= 2
    rep = store.verify_store()
    assert rep["ok"] is False and any("part-foreign-deadbeef.parquet" in p for p in rep["uncommitted_shards"])
    assert not any("factor_id=crashed" in p for p in rep["uncommitted_shards"])
    assert ".staging-foreign-deadbeef" in rep["staging_leftovers"] and len(rep["staging_leftovers"]) == 1
    foreign_shard.unlink(); shutil.rmtree(foreign_staging)
    assert store.verify_store()["ok"] and store.read_factor_values(factor_id="crashed").empty


@pytest.mark.parametrize(
    ("dir_name", "meta"),
    [
        (".staging-incomplete-abcdef", {"write_owner": "owner-a"}),
        (".staging-realbid-abcdef", {"write_owner": "owner-a", "batch_id": "otherbid", "factor_id": "f1", "pid": 1234}),
        (".staging-badpid-abcdef", {"write_owner": "owner-a", "batch_id": "badpid", "factor_id": "f1", "pid": True}),
        (".staging-badfid-abcdef", {"write_owner": "owner-a", "batch_id": "badfid", "factor_id": "../escape", "pid": 1234}),
        (".staging-b*1-abcdef", {"write_owner": "owner-a", "batch_id": "b*1", "factor_id": "f1", "pid": 1234}),
    ],
)
def test_recovery_preserves_incomplete_owner_marker(tmp_path: Path, dir_name: str, meta: dict[str, object]) -> None:
    """R3-B2: fail-closed recovery keeps incomplete, invalid, or mismatched staging markers intact."""
    import json
    store = MarketFactorValueStore(tmp_path)
    staging = store.root / dir_name
    staging.mkdir()
    marker = staging / ".writer_meta.json"
    marker.write_text(json.dumps(meta), encoding="utf-8")
    assert store.recover_uncommitted(write_owner="owner-a") == 0
    assert marker.is_file()
    assert staging.name in store.verify_store()["staging_leftovers"]


def _commit_month_batch(
    store: MarketFactorValueStore,
    calendar: SessionCalendar,
    *,
    factor_id: str,
    batch_id: str,
    start_session: str,
    end_session: str,
    value_offset: float = 0.0,
    revision_id: str | None = None,
) -> tuple[pd.DataFrame, dict, object]:
    opts = _identity_options(calendar, "1d") | {"factor_id": factor_id}
    digest, payload = compute_factor_identity_hash(**opts)
    record = build_identity_record(factor_identity_hash=digest, payload=payload, code_version_source="test")
    grid = calendar.bar_grid("1d")
    keys = grid.loc[(grid["session_id"] >= start_session) & (grid["session_id"] <= end_session)].iloc[:3]
    frame = keys.assign(
        factor_id=factor_id,
        factor_identity_hash=digest,
        frequency="1d",
        session_view="ETH",
        instrument_id="X",
        factor_value=np.arange(len(keys), dtype=float) + value_offset,
        source_build_id="test-build",
        calendar_hash=calendar.calendar_hash,
        code_version="test-code",
        created_at=pd.Timestamp("2026-03-01", tz="UTC"),
        batch_id=batch_id,
    )
    receipt = store.append_factor_values(frame, identity_record=record, calendar=calendar, revision_id=revision_id)
    return frame, record, receipt


def _manifest_entry(
    store: MarketFactorValueStore,
    factor_id: str,
    batch_ids: tuple[str, ...],
    fhash: str,
    revision_id: str,
    receipt_char: str = "1",
) -> dict[str, object]:
    return {
        "factor_id": factor_id,
        "store_root": str(store.root),
        "approved_batch_ids": list(batch_ids),
        "revision_id": revision_id,
        "factor_identity_hash": fhash,
        "receipt_sha256": receipt_char * 64,
    }


def _write_manifest_json(path: Path, approved_by_id: dict[str, dict[str, object]]) -> Path:
    payload = {
        "schema_version": market_factor_reader.PUBLISH_MANIFEST_SCHEMA_VERSION,
        "approved_batches_by_id": approved_by_id,
        "last_known_good_approved_set": None,
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def test_whitelist_filters_same_root_same_identity_batches_w1(tmp_path: Path) -> None:
    """W1 (G1-14): same root & same factor_identity_hash isolates approved batch A from deprecated batch B."""
    cal = SessionCalendar("XSHG", "2026-01-05", "2026-02-27", rth_reference_calendar="XSHG")
    store = MarketFactorValueStore(tmp_path / "shared_store")
    df_jan, rec_a, _ = _commit_month_batch(
        store, cal, factor_id="alpha", batch_id="batch_jan", start_session="2026-01-05", end_session="2026-01-30",
        value_offset=1.0, revision_id="rev-1",
    )
    df_feb, _, _ = _commit_month_batch(
        store, cal, factor_id="alpha", batch_id="batch_feb", start_session="2026-02-02", end_session="2026-02-27",
        value_offset=100.0, revision_id="rev-2",
    )
    df_beta, _, _ = _commit_month_batch(
        store, cal, factor_id="beta", batch_id="batch_beta", start_session="2026-01-05", end_session="2026-01-30",
        value_offset=50.0, revision_id="rev-b1",
    )

    # Backward compatibility: unfiltered read/view returns all committed batches.
    assert len(store.read_factor_values()) == len(df_jan) + len(df_feb) + len(df_beta)

    fhash = rec_a["factor_identity_hash"]
    approved_map = {"alpha": {"approved_batch_ids": ["batch_jan"], "revision_id": "rev-1", "factor_identity_hash": fhash}}
    manifest_path = _write_manifest_json(
        tmp_path / "publish_manifest.json",
        {"alpha": _manifest_entry(store, "alpha", ("batch_jan",), fhash, "rev-1")},
    )

    for wl_kwargs in ({"approved_batches_by_id": approved_map}, {"approved_manifest": manifest_path}):
        plan = store.plan_read(**wl_kwargs)
        assert len(plan.shard_paths) == 1
        assert plan.resolved_year_months == ("2026-01",)
        assert "EMPTY_PLAN" not in store.explain_read(**wl_kwargs)

        vals = store.read_factor_values(**wl_kwargs)
        assert vals["factor_id"].tolist() == ["alpha"] * len(df_jan)
        assert vals["batch_id"].tolist() == ["batch_jan"] * len(df_jan)
        assert vals["factor_value"].tolist() == df_jan["factor_value"].tolist()
        assert (vals["batch_id"] == "batch_feb").sum() == 0
        assert store.read_factor_values(factor_id="beta", **wl_kwargs).empty

        wide = store.read_factor_wide(**wl_kwargs)
        assert list(wide.columns.get_level_values("factor_id")) == ["alpha"]
        assert wide.iloc[:, 0].tolist() == df_jan["factor_value"].tolist()

        with duckdb.connect() as conn:
            store.create_view(conn, view_name="wl_view", **wl_kwargs)
            view_rows = conn.execute("SELECT factor_id, batch_id, factor_value FROM wl_view ORDER BY timestamp_utc").fetchall()
            assert view_rows == [("alpha", "batch_jan", v) for v in df_jan["factor_value"].tolist()]
            assert conn.execute("SELECT COUNT(*) FROM wl_view WHERE batch_id = 'batch_feb' OR factor_id = 'beta'").fetchone() == (0,)

    # Empty whitelist must yield strictly 0 rows (never fall back to full root).
    assert store.plan_read(approved_batches_by_id={}).shard_paths == ()
    assert store.read_factor_values(approved_batches_by_id={}).empty
    assert store.read_factor_wide(approved_batches_by_id={}).empty
    with duckdb.connect() as conn:
        store.create_view(conn, view_name="empty_wl", approved_batches_by_id={})
        assert conn.execute("SELECT COUNT(*) FROM empty_wl").fetchone() == (0,)


@pytest.mark.parametrize("bad_case", [
    "missing_batch_id",
    "uncommitted_batch_id",
    "mismatched_identity_hash",
    "mismatched_factor_id_for_hash",
    "mismatched_store_root",
    "missing_shard_file",
    "both_whitelist_args",
    "empty_batch_ids",
    "raw_str_batch_ids",
    "corrupt_manifest_file",
])
def test_whitelist_fail_closed_invalid_references_w2(tmp_path: Path, calendar: SessionCalendar, bad_case: str) -> None:
    """W2 (G1-14): invalid, uncommitted, or mismatched whitelist entries fail closed across all read/view paths."""
    store = MarketFactorValueStore(tmp_path / "store")
    _, rec_a, receipt_a = _commit_month_batch(
        store, calendar, factor_id="alpha", batch_id="batch_ok", start_session="2026-01-05", end_session="2026-01-16",
        revision_id="r1",
    )
    _, rec_b, _ = _commit_month_batch(
        store, calendar, factor_id="beta", batch_id="batch_beta", start_session="2026-01-05", end_session="2026-01-16",
        revision_id="rb1",
    )
    fhash_a, fhash_b = rec_a["factor_identity_hash"], rec_b["factor_identity_hash"]
    kwargs: dict[str, object]

    if bad_case == "missing_batch_id":
        kwargs = {"approved_batches_by_id": {"alpha": {"approved_batch_ids": ["nonexistent"], "revision_id": "r1", "factor_identity_hash": fhash_a}}}
    elif bad_case == "uncommitted_batch_id":
        with store.batches_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"record_type": "batch", "status": "staging", "batch_id": "staged_only", "factor_id": "alpha", "factor_identity_hash": fhash_a, "shards": []}) + "\n")
        kwargs = {"approved_batches_by_id": {"alpha": {"approved_batch_ids": ["staged_only"], "revision_id": "r1", "factor_identity_hash": fhash_a}}}
    elif bad_case == "mismatched_identity_hash":
        kwargs = {"approved_batches_by_id": {"alpha": {"approved_batch_ids": ["batch_ok"], "revision_id": "r1", "factor_identity_hash": "f" * 64}}}
    elif bad_case == "mismatched_factor_id_for_hash":
        kwargs = {"approved_batches_by_id": {"alpha": {"approved_batch_ids": ["batch_ok"], "revision_id": "r1", "factor_identity_hash": fhash_b}}}
    elif bad_case == "mismatched_store_root":
        other = tmp_path / "other_root"
        other.mkdir()
        kwargs = {"approved_batches_by_id": {"alpha": {"approved_batch_ids": ["batch_ok"], "revision_id": "r1", "factor_identity_hash": fhash_a, "store_root": str(other)}}}
    elif bad_case == "missing_shard_file":
        (store.parquet_root / receipt_a.shards_written[0]).unlink()
        kwargs = {"approved_batches_by_id": {"alpha": {"approved_batch_ids": ["batch_ok"], "revision_id": "r1", "factor_identity_hash": fhash_a}}}
    elif bad_case == "both_whitelist_args":
        manifest_path = _write_manifest_json(
            tmp_path / "both_manifest.json",
            {"alpha": _manifest_entry(store, "alpha", ("batch_ok",), fhash_a, "r1")},
        )
        kwargs = {"approved_manifest": manifest_path, "approved_batches_by_id": {"alpha": {"approved_batch_ids": ["batch_ok"], "revision_id": "r1", "factor_identity_hash": fhash_a}}}
    elif bad_case == "empty_batch_ids":
        kwargs = {"approved_batches_by_id": {"alpha": {"approved_batch_ids": [], "revision_id": "r1", "factor_identity_hash": fhash_a}}}
    elif bad_case == "raw_str_batch_ids":
        kwargs = {"approved_batches_by_id": {"alpha": {"approved_batch_ids": "batch_ok", "revision_id": "r1", "factor_identity_hash": fhash_a}}}
    else:
        bad_manifest = tmp_path / "bad_manifest.json"
        bad_manifest.write_text('{"schema_version": "wrong.v0", "approved_batches_by_id": {}}', encoding="utf-8")
        kwargs = {"approved_manifest": bad_manifest}

    for call in (
        lambda: store.plan_read(**kwargs),
        lambda: store.read_factor_values(**kwargs),
        lambda: store.read_factor_wide(**kwargs),
        lambda: store.view_sql("v_bad", **kwargs),
    ):
        with pytest.raises(ValueError):
            call()


def test_whitelist_requires_verified_revision_binding(tmp_path: Path, calendar: SessionCalendar) -> None:
    """W2/P0-2 (G1-14): unbound or mismatched revision_id fails closed; G6 bind_batch_revision unlocks exact rev."""
    store = MarketFactorValueStore(tmp_path / "store")
    _, rec, _ = _commit_month_batch(
        store, calendar, factor_id="alpha", batch_id="b1", start_session="2026-01-05", end_session="2026-01-16",
    )
    fhash = rec["factor_identity_hash"]
    wrong = {"alpha": _manifest_entry(store, "alpha", ("b1",), fhash, "wrong-rev")}
    with pytest.raises(ValueError):
        store.read_factor_values(approved_batches_by_id=wrong)
    with pytest.raises(ValueError):
        store.view_sql("published", approved_batches_by_id=wrong)

    # Bind b1 to rev-1 via zero-recompute G6 binding; wrong-rev still rejected, conflicting rebind rejected, rev-1 passes.
    b_rec = store.bind_batch_revision(factor_id="alpha", batch_id="b1", factor_identity_hash=fhash, revision_id="rev-1")
    assert store.bind_batch_revision(factor_id="alpha", batch_id="b1", factor_identity_hash=fhash, revision_id="rev-1") == b_rec
    with pytest.raises(ValueError, match="Conflicting revision binding"):
        store.bind_batch_revision(factor_id="alpha", batch_id="b1", factor_identity_hash=fhash, revision_id="rev-2")
    with pytest.raises(ValueError, match="revision_id mismatch"):
        store.read_factor_values(approved_batches_by_id=wrong)
    good = {"alpha": _manifest_entry(store, "alpha", ("b1",), fhash, "rev-1")}
    assert len(store.read_factor_values(approved_batches_by_id=good)) == 3
    with duckdb.connect() as con:
        store.create_view(con, "published", approved_batches_by_id=good)
        assert con.execute("SELECT COUNT(*) FROM published").fetchone() == (3,)
    assert store.verify_store()["ok"] is True


def test_approved_batch_membership_does_not_expand(tmp_path: Path) -> None:
    """W2b/P1-1 (G1-14): reusing an approved batch_id fails closed rather than silently expanding reads or views."""
    cal = SessionCalendar("XSHG", "2026-01-05", "2026-02-27", rth_reference_calendar="XSHG")
    store = MarketFactorValueStore(tmp_path / "store")
    jan, rec, _ = _commit_month_batch(
        store, cal, factor_id="alpha", batch_id="same", start_session="2026-01-05", end_session="2026-01-27", revision_id="r1",
    )
    approval = {"alpha": _manifest_entry(store, "alpha", ("same",), rec["factor_identity_hash"], "r1")}
    manifest_path = _write_manifest_json(tmp_path / "publish.json", approval)
    assert len(store.read_factor_values(approved_manifest=manifest_path)) == len(jan)
    _commit_month_batch(
        store, cal, factor_id="alpha", batch_id="same", start_session="2026-02-05", end_session="2026-02-27", revision_id="r1",
    )
    with pytest.raises(ValueError, match="ambiguous"):
        store.read_factor_values(approved_manifest=manifest_path)
    with pytest.raises(ValueError, match="ambiguous"):
        store.view_sql("published", approved_batches_by_id=approval)


def _published_entry(
    store: MarketFactorValueStore,
    factor_id: str,
    batch_ids: tuple[str, ...],
    fhash: str,
    revision_id: str,
    receipt_char: str = "1",
) -> PublishedFactorEntry:
    return PublishedFactorEntry(
        factor_id=factor_id,
        store_root=str(store.root),
        approved_batch_ids=batch_ids,
        revision_id=revision_id,
        factor_identity_hash=fhash,
        receipt_sha256=receipt_char * 64,
    )


def test_multi_root_approved_aggregation_excludes_unapproved_w3(tmp_path: Path, calendar: SessionCalendar) -> None:
    """W3 (G1-15 / NERE-3489): multi-root aggregation exposes approved A/C and keeps unapproved B at 0 rows."""
    store_a = MarketFactorValueStore(tmp_path / "staging_stores" / "b1" / "factor_a")
    store_b = MarketFactorValueStore(tmp_path / "staging_stores" / "b2" / "factor_b")
    store_c = MarketFactorValueStore(tmp_path / "staging_stores" / "b3" / "factor_c")
    df_a, rec_a, _ = _commit_month_batch(
        store_a, calendar, factor_id="factor_a", batch_id="b1_a",
        start_session="2026-01-05", end_session="2026-01-16", value_offset=10.0,
    )
    store_a.bind_batch_revision(
        factor_id="factor_a", batch_id="b1_a", factor_identity_hash=rec_a["factor_identity_hash"], revision_id="rev-a1",
    )
    _commit_month_batch(
        store_b, calendar, factor_id="factor_b", batch_id="b2_b",
        start_session="2026-01-05", end_session="2026-01-16", value_offset=20.0, revision_id="rev-b1",
    )
    df_c, rec_c, _ = _commit_month_batch(
        store_c, calendar, factor_id="factor_c", batch_id="b3_c",
        start_session="2026-01-05", end_session="2026-01-16", value_offset=30.0, revision_id="rev-c1",
    )

    manifest_path = tmp_path / "publish" / "manifest.json"
    with duckdb.connect() as conn:
        pub = apply_approved_publish(
            manifest_path,
            [
                _published_entry(store_a, "factor_a", ("b1_a",), rec_a["factor_identity_hash"], "rev-a1", "a"),
                _published_entry(store_c, "factor_c", ("b3_c",), rec_c["factor_identity_hash"], "rev-c1", "c"),
            ],
            duckdb_conn=conn,
            view_name="prod_factors",
        )
        assert pub["verification"]["ok"] is True
        assert pub["verification"]["view_row_count"] == pub["verification"]["read_row_count"] == len(df_a) + len(df_c)
        manifest = load_publish_manifest(manifest_path)
        assert manifest.schema_version == PUBLISH_MANIFEST_SCHEMA_VERSION
        assert set(manifest.approved_batches_by_id) == {"factor_a", "factor_c"}
        assert "factor_b" not in manifest.approved_batches_by_id

        view_df = conn.execute(
            "SELECT factor_id, batch_id, factor_value FROM prod_factors ORDER BY factor_id, timestamp_utc"
        ).fetchdf()
        read_df = read_approved_values(manifest_path, connection=conn)
        assert set(view_df["factor_id"]) == {"factor_a", "factor_c"}
        assert (view_df["factor_id"] == "factor_b").sum() == 0
        assert set(read_df["factor_id"]) == {"factor_a", "factor_c"}
        assert read_approved_values(manifest_path, factor_id="factor_b", connection=conn).empty
        assert read_approved_values(manifest_path, factor_id="factor_a", connection=conn)["factor_value"].tolist() == (
            df_a["factor_value"].tolist()
        )
        assert "UNION ALL" in approved_view_sql(manifest_path, view_name="prod_factors")


def test_publish_rollback_and_idempotent_reapply_w4(tmp_path: Path) -> None:
    """W4 (G1-15 / NERE-3489): v1 -> v2 -> idempotent re-apply -> rollback restores v1 with 0 rows for v2 on both paths."""
    cal = SessionCalendar("XSHG", "2026-01-05", "2026-02-27", rth_reference_calendar="XSHG")
    store = MarketFactorValueStore(tmp_path / "staging_stores" / "factor_a")
    df_v1, rec_a, _ = _commit_month_batch(
        store, cal, factor_id="factor_a", batch_id="batch_v1",
        start_session="2026-01-05", end_session="2026-01-30", value_offset=1.0, revision_id="rev-1",
    )
    df_v2, _, _ = _commit_month_batch(
        store, cal, factor_id="factor_a", batch_id="batch_v2",
        start_session="2026-02-02", end_session="2026-02-27", value_offset=200.0, revision_id="rev-2",
    )
    fhash = rec_a["factor_identity_hash"]
    entry_v1 = _published_entry(store, "factor_a", ("batch_v1",), fhash, "rev-1", "1")
    entry_v2 = _published_entry(store, "factor_a", ("batch_v2",), fhash, "rev-2", "2")
    manifest_path = tmp_path / "manifest.json"

    with duckdb.connect() as conn:
        pub1 = apply_approved_publish(manifest_path, [entry_v1], duckdb_conn=conn, view_name="v_roll")
        assert pub1["last_known_good_approved_set"] is None
        with pytest.raises(ValueError, match="remove_published_factor"):
            rollback_to_last_known_good(manifest_path, duckdb_conn=conn, view_name="v_roll")

        pub2 = apply_approved_publish(manifest_path, [entry_v2], duckdb_conn=conn, view_name="v_roll")
        assert pub2["changed"] is True
        assert pub2["last_known_good_approved_set"]["factor_a"]["approved_batch_ids"] == ["batch_v1"]
        assert conn.execute("SELECT DISTINCT batch_id FROM v_roll").fetchall() == [("batch_v2",)]

        # Idempotent re-apply of v2 must NOT overwrite last_known_good_approved_set (v1 stays recoverable).
        pub2_again = apply_approved_publish(manifest_path, [entry_v2], duckdb_conn=conn, view_name="v_roll")
        assert pub2_again["changed"] is False
        assert pub2_again["last_known_good_approved_set"]["factor_a"]["approved_batch_ids"] == ["batch_v1"]

        rb = rollback_to_last_known_good(manifest_path, duckdb_conn=conn, view_name="v_roll")
        assert rb["verification"]["ok"] is True
        assert rb["verification"]["view_deprecated_rows"] == 0
        assert rb["verification"]["read_deprecated_rows"] == 0
        assert rb["restored_factor_ids"] == ["factor_a"]
        assert conn.execute("SELECT batch_id, factor_value FROM v_roll ORDER BY timestamp_utc").fetchall() == [
            ("batch_v1", v) for v in df_v1["factor_value"].tolist()
        ]
        assert conn.execute("SELECT COUNT(*) FROM v_roll WHERE batch_id = 'batch_v2'").fetchone() == (0,)
        read_after = read_approved_values(manifest_path, connection=conn)
        assert read_after["batch_id"].tolist() == ["batch_v1"] * len(df_v1)
        assert (read_after["batch_id"] == "batch_v2").sum() == 0
        assert len(df_v2) > 0


def test_remove_published_factor_w5_and_tamper_fail_closed(tmp_path: Path, calendar: SessionCalendar) -> None:
    """W5 (G1-15 / NERE-3489): first-publish removal leaves 0 rows for B while keeping A intact; tampered shard fails closed."""
    store_a = MarketFactorValueStore(tmp_path / "staging_stores" / "b1" / "factor_a")
    store_b = MarketFactorValueStore(tmp_path / "staging_stores" / "b2" / "factor_b")
    df_a, rec_a, _ = _commit_month_batch(
        store_a, calendar, factor_id="factor_a", batch_id="b1_a",
        start_session="2026-01-05", end_session="2026-01-16", value_offset=5.0, revision_id="rev-a1",
    )
    _, rec_b, receipt_b = _commit_month_batch(
        store_b, calendar, factor_id="factor_b", batch_id="b2_b",
        start_session="2026-01-05", end_session="2026-01-16", value_offset=9.0, revision_id="rev-b1",
    )
    entry_a = _published_entry(store_a, "factor_a", ("b1_a",), rec_a["factor_identity_hash"], "rev-a1", "a")
    entry_b = _published_entry(store_b, "factor_b", ("b2_b",), rec_b["factor_identity_hash"], "rev-b1", "b")
    manifest_path = tmp_path / "manifest.json"

    with duckdb.connect() as conn:
        apply_approved_publish(manifest_path, [entry_a], duckdb_conn=conn, view_name="v_rem")
        apply_approved_publish(manifest_path, [entry_b], duckdb_conn=conn, view_name="v_rem")
        assert set(read_approved_values(manifest_path, connection=conn)["factor_id"]) == {"factor_a", "factor_b"}

        rem = remove_published_factor(manifest_path, "factor_b", duckdb_conn=conn, view_name="v_rem")
        assert rem["removed_factor_id"] == "factor_b"
        assert rem["verification"]["ok"] is True
        assert rem["verification"]["view_deprecated_rows"] == 0
        assert rem["verification"]["read_deprecated_rows"] == 0
        assert conn.execute("SELECT COUNT(*) FROM v_rem WHERE factor_id = 'factor_b'").fetchone() == (0,)
        assert conn.execute("SELECT factor_id, factor_value FROM v_rem ORDER BY timestamp_utc").fetchall() == [
            ("factor_a", v) for v in df_a["factor_value"].tolist()
        ]
        read_after = read_approved_values(manifest_path, connection=conn)
        assert read_after["factor_id"].tolist() == ["factor_a"] * len(df_a)
        assert read_approved_values(manifest_path, factor_id="factor_b", connection=conn).empty

        with pytest.raises(ValueError, match="not present"):
            remove_published_factor(manifest_path, "factor_b", duckdb_conn=conn, view_name="v_rem")

        # Tampering with Parquet shard batch_id must fail closed before mutating manifest or view.
        before_bytes = manifest_path.read_bytes()
        shard_path = store_b.parquet_root / receipt_b.shards_written[0]
        tbl = pq.ParquetFile(shard_path).read()
        tbl = tbl.set_column(tbl.schema.get_field_index("batch_id"), "batch_id", pa.array(["tampered"] * len(tbl)))
        pq.write_table(tbl, shard_path)
        with pytest.raises(ValueError, match="Dual-path publish verification mismatch"):
            apply_approved_publish(manifest_path, [entry_b], duckdb_conn=conn, view_name="v_rem")
        assert manifest_path.read_bytes() == before_bytes
        assert conn.execute("SELECT DISTINCT factor_id FROM v_rem").fetchall() == [("factor_a",)]

        # Removing the last remaining factor yields a valid empty approved set (strictly 0 rows on both paths).
        rem_last = remove_published_factor(manifest_path, "factor_a", duckdb_conn=conn, view_name="v_rem")
        assert rem_last["verification"]["view_row_count"] == 0
        assert rem_last["verification"]["read_row_count"] == 0
        create_approved_view(conn, manifest_path, view_name="v_rem_empty")
        assert conn.execute("SELECT COUNT(*) FROM v_rem_empty").fetchone() == (0,)
        assert read_approved_values(manifest_path, connection=conn).empty
        with pytest.raises(ValueError, match="session_start"):
            read_approved_values(manifest_path, session_start="not-a-date")
        with pytest.raises(ValueError, match="Unsupported filter arguments"):
            read_approved_values(manifest_path, approved_batches_by_id={})


@pytest.mark.parametrize("use_dict", [True, False], ids=["dict_entry", "dataclass_entry"])
def test_publish_rejects_mismatched_entry_key_w5(tmp_path: Path, calendar: SessionCalendar, use_dict: bool) -> None:
    """W5 (NERE-3489): mapping key mismatch rejects both dict and PublishedFactorEntry without mutating manifest."""
    store = MarketFactorValueStore(tmp_path / "store")
    _, rec, _ = _commit_month_batch(
        store, calendar, factor_id="alpha", batch_id="b1",
        start_session="2026-01-05", end_session="2026-01-16", revision_id="r1",
    )
    entry = _published_entry(store, "alpha", ("b1",), rec["factor_identity_hash"], "r1")
    path = tmp_path / "publish.json"
    value = entry.to_dict() if use_dict else entry
    with pytest.raises(ValueError, match="factor_id"):
        apply_approved_publish(path, {"beta": value})
    assert not path.exists()
    with pytest.raises(ValueError, match="factor_id"):
        PublishManifest({"beta": value})


def test_rollback_view_failure_preserves_published_state_f1(tmp_path: Path) -> None:
    """F1 (NERE-3489): read-only DuckDB rollback failure preserves manifest, LKG, direct read, and view; writable retry succeeds."""
    cal = SessionCalendar("XSHG", "2026-01-05", "2026-02-27", rth_reference_calendar="XSHG")
    store = MarketFactorValueStore(tmp_path / "store")
    _, rec, _ = _commit_month_batch(
        store, cal, factor_id="alpha", batch_id="v1", start_session="2026-01-05", end_session="2026-01-27", revision_id="v1",
    )
    _commit_month_batch(
        store, cal, factor_id="alpha", batch_id="v2", start_session="2026-02-05", end_session="2026-02-27", revision_id="v2",
    )
    fhash = rec["factor_identity_hash"]
    path, db = tmp_path / "publish.json", tmp_path / "view.duckdb"
    with duckdb.connect(str(db)) as con:
        for batch in ("v1", "v2"):
            apply_approved_publish(
                path, [_published_entry(store, "alpha", (batch,), fhash, batch)],
                duckdb_conn=con, view_name="published",
            )
    before = path.read_bytes()
    with duckdb.connect(str(db), read_only=True) as con:
        with pytest.raises((duckdb.Error, ValueError)):
            rollback_to_last_known_good(path, duckdb_conn=con, view_name="published")
        assert path.read_bytes() == before
        assert load_publish_manifest(path).last_known_good_approved_set["alpha"].approved_batch_ids == ("v1",)
        assert set(read_approved_values(path, connection=con).batch_id) == {"v2"}
        assert con.execute("SELECT DISTINCT batch_id FROM published").fetchall() == [("v2",)]
    with duckdb.connect(str(db)) as con:
        rb = rollback_to_last_known_good(path, duckdb_conn=con, view_name="published")
        assert rb["verification"]["ok"] is True
        assert set(read_approved_values(path, connection=con).batch_id) == {"v1"}
        assert con.execute("SELECT DISTINCT batch_id FROM published").fetchall() == [("v1",)]


def test_rollback_temp_table_shadowing_f2(tmp_path: Path) -> None:
    """F2 (NERE-3489): same-name TEMP TABLE does not shadow or split official view, manifest, and direct read on rollback."""
    cal = SessionCalendar("XSHG", "2026-01-05", "2026-02-27", rth_reference_calendar="XSHG")
    store = MarketFactorValueStore(tmp_path / "store")
    path = tmp_path / "publish.json"
    with duckdb.connect() as con:
        for rev, month in (("v1", "01"), ("v2", "02")):
            _, rec, _ = _commit_month_batch(
                store, cal, factor_id="alpha", batch_id=rev, revision_id=rev,
                start_session=f"2026-{month}-05", end_session=f"2026-{month}-27",
            )
            entry = _published_entry(store, "alpha", (rev,), rec["factor_identity_hash"], rev)
            apply_approved_publish(path, [entry], duckdb_conn=con, view_name="published")
        con.execute("CREATE TEMP TABLE published AS SELECT * FROM memory.main.published LIMIT 0")
        report = rollback_to_last_known_good(path, duckdb_conn=con, view_name="published")
        assert report["verification"]["ok"] is True
        assert set(read_approved_values(path, connection=con).batch_id) == {"v1"}
        assert con.execute("SELECT DISTINCT batch_id FROM memory.main.published").fetchall() == [("v1",)]
        assert con.execute("SELECT COUNT(*) FROM temp.main.published").fetchone() == (0,)


@pytest.mark.parametrize("case", ["apply_initial_verify_fail", "rollback_verify_fail", "remove_disk_fail"])
def test_post_ddl_failure_restores_or_cleans_view_f3(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str,
) -> None:
    """F3 (NERE-3489): post-DDL verify or disk failure atomically cleans or restores official view and manifest."""
    from utils.market_factor import publish_manifest as pm

    cal = SessionCalendar("XSHG", "2026-01-05", "2026-02-27", rth_reference_calendar="XSHG")
    store = MarketFactorValueStore(tmp_path / "store")
    _, rec_a, _ = _commit_month_batch(
        store, cal, factor_id="alpha", batch_id="v1", revision_id="v1",
        start_session="2026-01-05", end_session="2026-01-27",
    )
    _commit_month_batch(
        store, cal, factor_id="alpha", batch_id="v2", revision_id="v2",
        start_session="2026-02-05", end_session="2026-02-27",
    )
    _, rec_b, _ = _commit_month_batch(
        store, cal, factor_id="beta", batch_id="b1", revision_id="rb1",
        start_session="2026-01-05", end_session="2026-01-27",
    )
    e_v1 = _published_entry(store, "alpha", ("v1",), rec_a["factor_identity_hash"], "v1", "1")
    e_v2 = _published_entry(store, "alpha", ("v2",), rec_a["factor_identity_hash"], "v2", "2")
    e_b = _published_entry(store, "beta", ("b1",), rec_b["factor_identity_hash"], "rb1", "3")
    path = tmp_path / "publish.json"
    orig_read = pm.read_approved_values

    with duckdb.connect() as con:
        if case == "apply_initial_verify_fail":
            monkeypatch.setattr(
                pm, "read_approved_values",
                lambda m, connection=None, **kw: (_ for _ in ()).throw(ValueError("injected verify failure"))
                if connection is con else orig_read(m, connection=connection, **kw),
            )
            with pytest.raises(ValueError, match="injected verify failure"):
                apply_approved_publish(path, [e_v1], duckdb_conn=con, view_name="published")
            assert not path.exists()
            views = con.execute(
                "SELECT view_name FROM duckdb_views() WHERE database_name = 'memory' AND schema_name = 'main' AND view_name = 'published'"
            ).fetchall()
            assert views == []
        elif case == "rollback_verify_fail":
            apply_approved_publish(path, [e_v1], duckdb_conn=con, view_name="published")
            apply_approved_publish(path, [e_v2], duckdb_conn=con, view_name="published")
            before = path.read_bytes()
            monkeypatch.setattr(
                pm, "read_approved_values",
                lambda m, connection=None, **kw: (_ for _ in ()).throw(ValueError("injected post-ddl verify failure"))
                if connection is con else orig_read(m, connection=connection, **kw),
            )
            with pytest.raises(ValueError, match="injected post-ddl verify failure"):
                rollback_to_last_known_good(path, duckdb_conn=con, view_name="published")
            assert path.read_bytes() == before
            assert load_publish_manifest(path).last_known_good_approved_set["alpha"].approved_batch_ids == ("v1",)
            assert orig_read(path, connection=con)["batch_id"].unique().tolist() == ["v2"]
            assert con.execute("SELECT DISTINCT batch_id FROM memory.main.published").fetchall() == [("v2",)]
        else:
            apply_approved_publish(path, [e_v1], duckdb_conn=con, view_name="published")
            apply_approved_publish(path, [e_b], duckdb_conn=con, view_name="published")
            before = path.read_bytes()
            monkeypatch.setattr(pm, "_atomic_write_manifest", lambda p, m: (_ for _ in ()).throw(OSError("injected disk failure")))
            with pytest.raises(OSError, match="injected disk failure"):
                remove_published_factor(path, "beta", duckdb_conn=con, view_name="published")
            assert path.read_bytes() == before
            assert set(load_publish_manifest(path).last_known_good_approved_set) == {"alpha"}
            assert set(orig_read(path, connection=con)["factor_id"]) == {"alpha", "beta"}
            assert {r[0] for r in con.execute("SELECT DISTINCT factor_id FROM memory.main.published").fetchall()} == {"alpha", "beta"}


def test_rollback_write_failure_preserves_case_variant_view_f4(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """F4a (NERE-3489): native transaction rollback preserves case-variant official view on write error."""
    from utils.market_factor import publish_manifest as pm

    cal = SessionCalendar("XSHG", "2026-01-05", "2026-02-27", rth_reference_calendar="XSHG")
    store = MarketFactorValueStore(tmp_path / "store")
    path = tmp_path / "publish.json"
    with duckdb.connect() as con:
        for rev, month in (("v1", "01"), ("v2", "02")):
            _, rec, _ = _commit_month_batch(
                store, cal, factor_id="alpha", batch_id=rev, revision_id=rev,
                start_session=f"2026-{month}-05", end_session=f"2026-{month}-27",
            )
            entry = _published_entry(store, "alpha", (rev,), rec["factor_identity_hash"], rev)
            apply_approved_publish(path, [entry], duckdb_conn=con, view_name="Published")
        before = path.read_bytes()

        def fail_write(*args: object) -> str:
            raise OSError("write failed")

        monkeypatch.setattr(pm, "_atomic_write_manifest", fail_write)
        with pytest.raises(OSError, match="write failed"):
            rollback_to_last_known_good(path, duckdb_conn=con, view_name="published")
        assert path.read_bytes() == before
        assert set(read_approved_values(path, connection=con).batch_id) == {"v2"}
        assert con.execute('SELECT DISTINCT batch_id FROM memory.main."published"').fetchall() == [("v2",)]


def test_rollback_to_good_batch_when_current_shard_is_missing_f4(tmp_path: Path) -> None:
    """F4b (NERE-3489): S4 rollback succeeds to healthy v1 even when current v2 shard is missing on disk."""
    cal = SessionCalendar("XSHG", "2026-01-05", "2026-02-27", rth_reference_calendar="XSHG")
    store = MarketFactorValueStore(tmp_path / "store")
    path = tmp_path / "publish.json"
    with duckdb.connect() as con:
        for rev, month in (("v1", "01"), ("v2", "02")):
            _, rec, receipt = _commit_month_batch(
                store, cal, factor_id="alpha", batch_id=rev, revision_id=rev,
                start_session=f"2026-{month}-05", end_session=f"2026-{month}-27",
            )
            entry = _published_entry(store, "alpha", (rev,), rec["factor_identity_hash"], rev)
            apply_approved_publish(path, [entry], duckdb_conn=con, view_name="published")
        (store.parquet_root / receipt.shards_written[0]).unlink()
        report = rollback_to_last_known_good(path, duckdb_conn=con, view_name="published")
        assert report["verification"]["ok"] is True
        assert set(read_approved_values(path, connection=con).batch_id) == {"v1"}
        assert con.execute("SELECT DISTINCT batch_id FROM memory.main.published").fetchall() == [("v1",)]


@pytest.mark.parametrize("scenario", ["initial_apply", "existing_rollback", "existing_rollback_auto_aborted"])
def test_commit_failure_restores_manifest_and_view_f5(tmp_path: Path, scenario: str) -> None:
    """F5 (NERE-3489): DuckDB commit IOException rolls back view and restores/removes manifest under lock, keeping retryable state."""
    cal = SessionCalendar("XSHG", "2026-01-05", "2026-02-27", rth_reference_calendar="XSHG")
    store = MarketFactorValueStore(tmp_path / "store")
    path = tmp_path / "publish.json"
    with duckdb.connect() as con:
        entries: dict[str, PublishedFactorEntry] = {}
        for rev, month in (("v1", "01"), ("v2", "02")):
            _, rec, _ = _commit_month_batch(
                store, cal, factor_id="alpha", batch_id=rev, revision_id=rev,
                start_session=f"2026-{month}-05", end_session=f"2026-{month}-27",
            )
            entries[rev] = _published_entry(store, "alpha", (rev,), rec["factor_identity_hash"], rev)

        class CommitFailure:
            def __getattr__(self, name: str) -> object:
                return getattr(con, name)

            def commit(self) -> None:
                if scenario == "existing_rollback_auto_aborted":
                    con.rollback()
                raise duckdb.IOException("injected commit failure")

        if scenario == "initial_apply":
            with pytest.raises(duckdb.IOException, match="injected commit failure"):
                apply_approved_publish(path, [entries["v1"]], duckdb_conn=CommitFailure(), view_name="published")
            assert not path.exists()
            views = con.execute(
                "SELECT view_name FROM duckdb_views() WHERE database_name = 'memory' AND schema_name = 'main' AND view_name = 'published'"
            ).fetchall()
            assert views == []
            retry = apply_approved_publish(path, [entries["v1"]], duckdb_conn=con, view_name="published")
            assert retry["verification"]["ok"] is True
            assert set(read_approved_values(path, connection=con).batch_id) == {"v1"}
            assert con.execute("SELECT DISTINCT batch_id FROM memory.main.published").fetchall() == [("v1",)]
        else:
            apply_approved_publish(path, [entries["v1"]], duckdb_conn=con, view_name="published")
            apply_approved_publish(path, [entries["v2"]], duckdb_conn=con, view_name="published")
            before = path.read_bytes()
            with pytest.raises(duckdb.IOException, match="injected commit failure"):
                rollback_to_last_known_good(path, duckdb_conn=CommitFailure(), view_name="published")
            assert path.read_bytes() == before
            assert load_publish_manifest(path).last_known_good_approved_set["alpha"].approved_batch_ids == ("v1",)
            assert set(read_approved_values(path, connection=con).batch_id) == {"v2"}
            assert con.execute("SELECT DISTINCT batch_id FROM memory.main.published").fetchall() == [("v2",)]
            retry = rollback_to_last_known_good(path, duckdb_conn=con, view_name="published")
            assert retry["verification"]["ok"] is True
            assert set(read_approved_values(path, connection=con).batch_id) == {"v1"}
            assert con.execute("SELECT DISTINCT batch_id FROM memory.main.published").fetchall() == [("v1",)]


def test_publish_temp_cleanup_failure_f3(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calendar: SessionCalendar,
) -> None:
    """Gate 1 R1 P0-1 (NERE-3489): successful os.replace skips temp unlink so cleanup errors cannot split manifest/view."""
    store = MarketFactorValueStore(tmp_path / "store")
    _, rec, _ = _commit_month_batch(
        store, calendar, factor_id="alpha", batch_id="v1",
        revision_id="v1", start_session="2026-01-05", end_session="2026-01-16",
    )
    entry = _published_entry(store, "alpha", ("v1",), rec["factor_identity_hash"], "v1")
    path = tmp_path / "publish.json"
    unlink = Path.unlink

    def cleanup(candidate: Path, *args: object, **kwargs: object) -> None:
        if candidate.name.startswith(".publish.json.") and candidate.suffix == ".tmp" and path.is_file():
            raise OSError("injected temporary-file cleanup failure")
        return unlink(candidate, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", cleanup)
    with duckdb.connect() as con:
        try:
            apply_approved_publish(path, [entry], duckdb_conn=con, view_name="published")
        except OSError:
            views = con.execute("SELECT view_name FROM duckdb_views() WHERE view_name = 'published'").fetchall()
            assert views == [] and not path.exists(), (views, path.exists())
        else:
            assert set(read_approved_values(path, connection=con).batch_id) == {"v1"}
            assert con.execute("SELECT DISTINCT batch_id FROM published").fetchall() == [("v1",)]


def test_refresh_uses_current_manifest_across_rollback(tmp_path: Path, calendar: SessionCalendar) -> None:
    """Gate 1 R1 P1-1 (NERE-3489): create_approved_view locks manifest path across load+DDL so rollback is never overwritten."""
    path = tmp_path / "publish.json"
    ready, resume = Event(), Event()
    with duckdb.connect() as con, con.cursor() as refresh_con, ThreadPoolExecutor(2) as pool:
        for rev in ("v1", "v2"):
            store = MarketFactorValueStore(tmp_path / rev)
            _, rec, _ = _commit_month_batch(
                store, calendar, factor_id="alpha", batch_id=rev,
                revision_id=rev, start_session="2026-01-05", end_session="2026-01-16",
            )
            entry = _published_entry(store, "alpha", (rev,), rec["factor_identity_hash"], rev)
            apply_approved_publish(path, [entry], duckdb_conn=con, view_name="published")

        class PausedRefresh:
            def execute(self, sql: str) -> object:
                if sql.startswith("CREATE OR REPLACE VIEW"):
                    ready.set()
                    assert resume.wait(5)
                return refresh_con.execute(sql)

        refresh = pool.submit(create_approved_view, PausedRefresh(), path, "published")
        assert ready.wait(5)
        rollback = pool.submit(rollback_to_last_known_good, path, duckdb_conn=con, view_name="published")
        wait([rollback], timeout=1)
        resume.set()
        refresh.result()
        rollback.result()
        assert set(read_approved_values(path, connection=con).batch_id) == {"v1"}
        assert con.execute("SELECT DISTINCT batch_id FROM published").fetchall() == [("v1",)]


@pytest.mark.parametrize("case", ["order", "legacy_unsorted_disk", "commit"])
def test_publish_reorder_and_commit_visibility_cb2_cb3(tmp_path: Path, case: str) -> None:
    """Gate 2 AK2-CB-2/3 (NERE-3504): reordered replay keeps LKG/bytes; commit failure hides candidate from concurrent path reads."""
    store, path = MarketFactorValueStore(tmp_path / "store"), tmp_path / "publish.json"
    cal = SessionCalendar("XSHG", "2026-01-05", "2026-03-26", rth_reference_calendar="XSHG")
    for bid, month, rev in (("a", "01", "v1"), ("b", "02", "v2"), ("c", "03", "v2")):
        _, rec, _ = _commit_month_batch(
            store, cal, factor_id="alpha", batch_id=bid,
            start_session=f"2026-{month}-05", end_session=f"2026-{month}-26", revision_id=rev,
        )
    fhash = rec["factor_identity_hash"]
    entry_a = _published_entry(store, "alpha", ("a",), fhash, "v1", "1")
    entry_bc = _published_entry(store, "alpha", ("b", "c"), fhash, "v2", "2")
    entry_cb = _published_entry(store, "alpha", ("c", "b"), fhash, "v2", "2")

    with duckdb.connect(str(tmp_path / "view.duckdb")) as db, db.cursor() as observer, ThreadPoolExecutor(2) as pool:
        apply_approved_publish(path, [entry_a], duckdb_conn=db, view_name="published")
        if case in ("order", "legacy_unsorted_disk"):
            if case == "order":
                apply_approved_publish(path, [entry_bc], duckdb_conn=db, view_name="published")
            else:
                # Simulate a pre-existing unsorted manifest on disk with LKG pointing to batch "a".
                raw_payload = {
                    "schema_version": PUBLISH_MANIFEST_SCHEMA_VERSION,
                    "approved_batches_by_id": {"alpha": _manifest_entry(store, "alpha", ("c", "b"), fhash, "v2", "2")},
                    "last_known_good_approved_set": {"alpha": entry_a.to_dict()},
                }
                path.write_text(json.dumps(raw_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            before_bytes = path.read_bytes()
            replay = apply_approved_publish(path, [entry_cb if case == "order" else entry_bc], duckdb_conn=db, view_name="published")
            assert replay["changed"] is False
            assert path.read_bytes() == before_bytes
            assert replay["last_known_good_approved_set"]["alpha"]["approved_batch_ids"] == ["a"]
            with pytest.raises(ValueError, match="Duplicate batch_id"):
                _published_entry(store, "alpha", ("b", "b"), fhash, "v2", "2")
            rollback_to_last_known_good(path, duckdb_conn=db, view_name="published")
            assert set(read_approved_values(path).batch_id) == {"a"}
            assert db.execute("SELECT DISTINCT batch_id FROM published").fetchall() == [("a",)]
        else:
            def read_all_paths() -> tuple[set[str], set[str], tuple[str, ...], list[tuple[str]]]:
                multi = set(read_approved_values(path).batch_id)
                single = set(store.read_factor_values(approved_manifest=path).batch_id)
                loaded = load_publish_manifest(path).approved_batches_by_id["alpha"].approved_batch_ids
                view = observer.execute("SELECT DISTINCT batch_id FROM published").fetchall()
                return multi, single, loaded, view

            class CommitFail:
                def __getattr__(self, name: str) -> object:
                    return getattr(db, name)

                def commit(self) -> None:
                    self.fut = pool.submit(read_all_paths)
                    wait([self.fut], timeout=0.2)
                    raise duckdb.IOException("F5")

            with pytest.raises(duckdb.IOException, match="F5"):
                apply_approved_publish(path, [entry_bc], duckdb_conn=(fault := CommitFail()), view_name="published")
            assert fault.fut.result(timeout=5) == ({"a"}, {"a"}, ("a",), [("a",)])
            assert set(read_approved_values(path).batch_id) == {"a"}
            assert set(store.read_factor_values(approved_manifest=path).batch_id) == {"a"}
            assert db.execute("SELECT DISTINCT batch_id FROM published").fetchall() == [("a",)]


@pytest.mark.parametrize("reader_kind", ["read_approved_values", "load_publish_manifest", "single_root", "create_approved_view"])
def test_first_failed_publish_is_invisible(
    tmp_path: Path, calendar: SessionCalendar, monkeypatch: pytest.MonkeyPatch, reader_kind: str,
) -> None:
    """Gate 1 R1 P1-1 (NERE-3504): reader observing missing lock before initial failed commit never reads uncommitted manifest."""
    store, path = MarketFactorValueStore(tmp_path / "store"), tmp_path / "publish.json"
    _, rec, _ = _commit_month_batch(
        store, calendar, factor_id="alpha", batch_id="a", revision_id="v1",
        start_session="2026-01-05", end_session="2026-01-16",
    )
    entry = _published_entry(store, "alpha", ("a",), rec["factor_identity_hash"], "v1")
    checked, written, exists = Event(), Event(), Path.exists

    def pause_after_missing_lock(target: Path) -> bool:
        found = exists(target)
        if target == path.with_name(".publish.json.lock") and not found:
            checked.set()
            written.wait(timeout=2)
        return found

    monkeypatch.setattr(Path, "exists", pause_after_missing_lock)

    def invoke_reader() -> object:
        if reader_kind == "read_approved_values":
            return read_approved_values(path)
        if reader_kind == "load_publish_manifest":
            return load_publish_manifest(path)
        if reader_kind == "single_root":
            return store.read_factor_values(approved_manifest=path)
        with duckdb.connect() as view_db:
            return create_approved_view(view_db, path, "v_first")

    with duckdb.connect() as db, ThreadPoolExecutor(1) as pool:
        future = pool.submit(invoke_reader)
        assert checked.wait(timeout=0.5)

        def fail_commit() -> None:
            written.set()
            wait([future], timeout=0.5)
            raise duckdb.IOException("F5")

        conn = SimpleNamespace(execute=db.execute, begin=db.begin, rollback=db.rollback, commit=fail_commit)
        with pytest.raises(duckdb.IOException, match="F5"):
            apply_approved_publish(path, [entry], duckdb_conn=conn)
        with pytest.raises(ValueError, match="Failed to load publish manifest"):
            future.result(timeout=3)


@pytest.mark.parametrize(
    "case",
    ["strip_and_rollback", "clears_identical_lkg", "clears_emptied_lkg", "preserves_prior_revision_lkg"],
)
def test_remove_published_factor_strips_last_known_good_tm2_cb5(tmp_path: Path, case: str) -> None:
    """Gate 2 TM2-CB-5 (NERE-3510): remove_published_factor strips removed factor from LKG so rollback never resurrects it."""
    cal = SessionCalendar("XSHG", "2026-01-05", "2026-02-27", rth_reference_calendar="XSHG")
    store_a = MarketFactorValueStore(tmp_path / "staging" / "factor_a")
    store_b = MarketFactorValueStore(tmp_path / "staging" / "factor_b")
    store_c = MarketFactorValueStore(tmp_path / "staging" / "factor_c")
    df_a1, rec_a, _ = _commit_month_batch(
        store_a, cal, factor_id="factor_a", batch_id="a_v1",
        start_session="2026-01-05", end_session="2026-01-27", value_offset=10.0, revision_id="rev-a1",
    )
    _commit_month_batch(
        store_a, cal, factor_id="factor_a", batch_id="a_v2",
        start_session="2026-02-05", end_session="2026-02-27", value_offset=110.0, revision_id="rev-a2",
    )
    df_b, rec_b, _ = _commit_month_batch(
        store_b, cal, factor_id="factor_b", batch_id="b_v1",
        start_session="2026-01-05", end_session="2026-01-27", value_offset=20.0, revision_id="rev-b1",
    )
    _, rec_c, _ = _commit_month_batch(
        store_c, cal, factor_id="factor_c", batch_id="c_v1",
        start_session="2026-01-05", end_session="2026-01-27", value_offset=30.0, revision_id="rev-c1",
    )
    e_a1 = _published_entry(store_a, "factor_a", ("a_v1",), rec_a["factor_identity_hash"], "rev-a1", "a")
    e_a2 = _published_entry(store_a, "factor_a", ("a_v2",), rec_a["factor_identity_hash"], "rev-a2", "d")
    e_b = _published_entry(store_b, "factor_b", ("b_v1",), rec_b["factor_identity_hash"], "rev-b1", "b")
    e_c = _published_entry(store_c, "factor_c", ("c_v1",), rec_c["factor_identity_hash"], "rev-c1", "c")
    path = tmp_path / "publish.json"

    with duckdb.connect() as conn:
        apply_approved_publish(path, [e_a1], duckdb_conn=conn, view_name="v_cb5")
        apply_approved_publish(path, [e_b], duckdb_conn=conn, view_name="v_cb5")

        if case == "strip_and_rollback":
            apply_approved_publish(path, [e_c], duckdb_conn=conn, view_name="v_cb5")
            rem = remove_published_factor(path, "factor_b", duckdb_conn=conn, view_name="v_cb5")
            assert set(rem["approved_batches_by_id"]) == {"factor_a", "factor_c"}
            assert set(rem["last_known_good_approved_set"]) == {"factor_a"}
            rb = rollback_to_last_known_good(path, duckdb_conn=conn, view_name="v_cb5")
            assert rb["verification"]["ok"] is True
            assert rb["restored_factor_ids"] == ["factor_a"]
            assert rb["removed_factor_ids"] == ["factor_c"]
            assert rb["last_known_good_approved_set"] is None
            assert conn.execute("SELECT COUNT(*) FROM v_cb5 WHERE factor_id IN ('factor_b', 'factor_c')").fetchone() == (0,)
            assert conn.execute("SELECT factor_id, factor_value FROM v_cb5 ORDER BY timestamp_utc").fetchall() == [
                ("factor_a", v) for v in df_a1["factor_value"].tolist()
            ]
            read_after = read_approved_values(path, connection=conn)
            assert read_after["factor_id"].tolist() == ["factor_a"] * len(df_a1)
            assert read_approved_values(path, factor_id="factor_b", connection=conn).empty
            assert read_approved_values(path, factor_id="factor_c", connection=conn).empty
        elif case == "clears_identical_lkg":
            rem = remove_published_factor(path, "factor_b", duckdb_conn=conn, view_name="v_cb5")
            assert rem["last_known_good_approved_set"] is None
            assert load_publish_manifest(path).last_known_good_approved_set is None
            with pytest.raises(ValueError, match="No last_known_good_approved_set"):
                rollback_to_last_known_good(path, duckdb_conn=conn, view_name="v_cb5")
            assert conn.execute("SELECT DISTINCT factor_id FROM v_cb5").fetchall() == [("factor_a",)]
            assert read_approved_values(path, factor_id="factor_b", connection=conn).empty
        elif case == "clears_emptied_lkg":
            rem = remove_published_factor(path, "factor_a", duckdb_conn=conn, view_name="v_cb5")
            assert rem["last_known_good_approved_set"] is None
            assert load_publish_manifest(path).last_known_good_approved_set is None
            with pytest.raises(ValueError, match="No last_known_good_approved_set"):
                rollback_to_last_known_good(path, duckdb_conn=conn, view_name="v_cb5")
            assert conn.execute("SELECT factor_id, factor_value FROM v_cb5 ORDER BY timestamp_utc").fetchall() == [
                ("factor_b", v) for v in df_b["factor_value"].tolist()
            ]
            assert read_approved_values(path, factor_id="factor_a", connection=conn).empty
        else:
            apply_approved_publish(path, [e_a2], duckdb_conn=conn, view_name="v_cb5")
            rem = remove_published_factor(path, "factor_b", duckdb_conn=conn, view_name="v_cb5")
            assert set(rem["approved_batches_by_id"]) == {"factor_a"}
            assert rem["last_known_good_approved_set"]["factor_a"]["approved_batch_ids"] == ["a_v1"]
            rb = rollback_to_last_known_good(path, duckdb_conn=conn, view_name="v_cb5")
            assert rb["verification"]["ok"] is True
            assert conn.execute("SELECT DISTINCT factor_id, batch_id FROM v_cb5").fetchall() == [("factor_a", "a_v1")]
            assert conn.execute("SELECT COUNT(*) FROM v_cb5 WHERE factor_id = 'factor_b'").fetchone() == (0,)
            read_after = read_approved_values(path, connection=conn)
            assert read_after["batch_id"].tolist() == ["a_v1"] * len(df_a1)
            assert read_approved_values(path, factor_id="factor_b", connection=conn).empty


@pytest.mark.parametrize(
    "case",
    [
        "idempotent_repeat",
        "value_conflict",
        "strict_build_id_change",
        "offgrid_non_nan",
        "bar_grid_dup_in_panel",
        "bar_grid_dup_out_panel",
        "invalid_inf",
        "invalid_bool",
        "invalid_session_id",
        "out_of_coverage_calendar",
        "no_caller_mutation",
    ],
)
def test_compact_and_public_write_conflicts_idempotency_and_immutability_w_par_2(
    tmp_path: Path, calendar: SessionCalendar, case: str,
) -> None:
    """W-par-2 (NERE-3559): compact & public paths preserve conflict, idempotency, exceptions, and caller immutability."""
    from utils.market_factor import save_factor_values

    grid = calendar.bar_grid("1d", view="ETH").iloc[:3]
    bar_grid = pd.concat(
        [grid.assign(instrument_id="A", is_complete=True), grid.assign(instrument_id="B", is_complete=True)],
        ignore_index=True,
    )
    panel = pd.DataFrame(
        {"A": [1.0, -0.0, 3.0], "B": [4.0, np.nan, 6.0]},
        index=pd.DatetimeIndex(grid["timestamp_utc"], tz="UTC").as_unit("ns"),
    )
    slot = SimpleNamespace(
        slot_id="wpar2_slot", calendar=calendar,
        bar_feed=SimpleNamespace(provider_kind="synthetic", uses_factor_adjusted_pricing=False),
        universe=None, aux_features=None,
        microstructure=SimpleNamespace(execution_profile=ExecutionProfile("close", "close", 0, 0, "decimal", "endpoints_only", "cross_session")),
        slot_config_hash="b" * 64, adjustment_policy="none", slot_data_fingerprint={"rev": "v1"},
    )
    factor = _CE3BridgeFactor(slot, "1d", "ETH")
    factor._frequency_route = SimpleNamespace(bar_grid=True)
    store = MarketFactorValueStore(tmp_path / f"wpar2_{case}")

    if case == "idempotent_repeat":
        r1 = save_factor_values(factor, store, factor_values=panel, bar_grid=bar_grid, factor_params={"k": 1}, source_build_ids="b1")
        r2 = save_factor_values(factor, store, factor_values=panel, bar_grid=bar_grid, factor_params={"k": 1}, source_build_ids="b1")
        assert r1.inserted == 6 and r2.inserted == 0 and r2.skipped == 6
        assert store.verify_store()["ok"] is True
        return

    if case == "value_conflict":
        save_factor_values(factor, store, factor_values=panel, bar_grid=bar_grid, factor_params={"k": 1}, source_build_ids="b1", identity_scope="incremental")
        mut = panel.copy()
        mut.iloc[0, 0] = 99.0
        with pytest.raises(FactorValueConflictError):
            save_factor_values(factor, store, factor_values=mut, bar_grid=bar_grid, factor_params={"k": 1}, source_build_ids="b1", identity_scope="incremental")
        assert store.verify_store()["ok"] is True
        assert store.verify_store()["committed_shard_count"] == 1
        return

    if case == "strict_build_id_change":
        save_factor_values(factor, store, factor_values=panel, bar_grid=bar_grid, factor_params={"k": 1}, source_build_ids="b1", identity_scope="incremental")
        with pytest.raises(ValueError, match="Upstream source_build_id changed"):
            save_factor_values(factor, store, factor_values=panel, bar_grid=bar_grid, factor_params={"k": 1}, source_build_ids="b2", identity_scope="incremental")
        assert store.verify_store()["ok"] is True
        return

    if case == "offgrid_non_nan":
        extra_ts = pd.Timestamp("2026-01-10T07:00:00Z")
        bad_panel = pd.concat([panel, pd.DataFrame({"A": [1.0], "B": [np.nan]}, index=pd.DatetimeIndex([extra_ts]))])
        with pytest.raises(ValueError, match="outside the Slot output grid"):
            save_factor_values(factor, store, factor_values=bad_panel, bar_grid=bar_grid, factor_params={"k": 1})
        assert not (store.parquet_root.exists() and list(store.parquet_root.rglob("*.parquet")))
        return

    if case in ("bar_grid_dup_in_panel", "bar_grid_dup_out_panel"):
        dup_row = bar_grid.iloc[[0]] if case == "bar_grid_dup_in_panel" else bar_grid.iloc[[0]].assign(instrument_id="Z_OUT")
        dup_grid = pd.concat([bar_grid, dup_row, dup_row], ignore_index=True) if case == "bar_grid_dup_out_panel" else pd.concat([bar_grid, dup_row], ignore_index=True)
        with pytest.raises(ValueError, match="duplicate"):
            save_factor_values(factor, store, factor_values=panel, bar_grid=dup_grid, factor_params={"k": 1})
        return

    if case == "invalid_inf":
        bad_panel = panel.copy()
        bad_panel.iloc[0, 0] = np.inf
        with pytest.raises(ValueError, match="inf"):
            save_factor_values(factor, store, factor_values=bad_panel, bar_grid=bar_grid, factor_params={"k": 1})
        return

    if case == "invalid_bool":
        bad_panel = pd.DataFrame({"A": [True, False, True], "B": [False, True, False]}, index=panel.index)
        with pytest.raises(ValueError, match="bool"):
            save_factor_values(factor, store, factor_values=bad_panel, bar_grid=bar_grid, factor_params={"k": 1})
        return

    if case == "invalid_session_id":
        bad_grid = bar_grid.copy()
        bad_grid.loc[0, "session_id"] = "2026-99-99"
        with pytest.raises(ValueError, match="session_id"):
            save_factor_values(factor, store, factor_values=panel, bar_grid=bad_grid, factor_params={"k": 1})
        return

    if case == "out_of_coverage_calendar":
        frame, rec = _batch(calendar, "1d")
        oob_ts = pd.Timestamp("2026-02-02T07:00:00Z")
        oob_vals = frame[["instrument_id", "timestamp_utc", "session_id", "factor_value"]].copy()
        oob_vals.loc[oob_vals.index[-1], "timestamp_utc"] = oob_ts
        with pytest.raises(CalendarCoverageError, match="Calendar covers"):
            store._append_compact_factor_values(
                oob_vals,
                meta={
                    "factor_id": rec["factor_id"], "factor_identity_hash": rec["factor_identity_hash"],
                    "frequency": "1d", "session_view": "ETH", "source_build_id": "test-build",
                    "calendar_hash": calendar.calendar_hash, "code_version": "test-code",
                    "created_at": pd.Timestamp("2026-02-01", tz="UTC"), "batch_id": "oob",
                },
                identity_record=rec, calendar=calendar,
            )
        return

    # no_caller_mutation: verify neither compact save_factor_values nor public append_factor_values mutates caller inputs.
    panel_before = panel.copy(deep=True)
    grid_before = bar_grid.copy(deep=True)
    neg_zero_bit_before = int(np.asarray([panel.iloc[1, 0]], dtype=np.float64).view(np.uint64)[0])
    save_factor_values(factor, store, factor_values=panel, bar_grid=bar_grid, factor_params={"k": 1})
    pd.testing.assert_frame_equal(panel, panel_before, check_exact=True)
    pd.testing.assert_frame_equal(bar_grid, grid_before, check_exact=True)
    assert int(np.asarray([panel.iloc[1, 0]], dtype=np.float64).view(np.uint64)[0]) == neg_zero_bit_before

    frame, rec = _batch(calendar, "1d")
    frame.loc[0, "factor_value"] = -0.0
    frame_cols_before = list(frame.columns)
    frame_bit_before = int(np.asarray([frame.loc[0, "factor_value"]], dtype=np.float64).view(np.uint64)[0])
    store_pub = MarketFactorValueStore(tmp_path / "wpar2_pub_immut")
    store_pub.append_factor_values(frame, identity_record=rec, calendar=calendar)
    assert list(frame.columns) == frame_cols_before
    assert int(np.asarray([frame.loc[0, "factor_value"]], dtype=np.float64).view(np.uint64)[0]) == frame_bit_before


@pytest.mark.parametrize("case", ["tz_alias", "string_dtype", "distinct_objects"])
def test_w_par_1_preserves_legacy_realized_digest(calendar: SessionCalendar, case: str) -> None:
    """Gate 1 R1 P0-1 (NERE-3559): preserve legacy _frame_digest key representation for realized_panel_sha256."""
    import hashlib
    from utils.market_factor.bridge import _realized_panel_digest, _wide_values
    from utils.market_factor.schema import _frame_digest, canonical_float_bits

    keys = ["instrument_id", "timestamp_utc", "session_id"]
    grid = calendar.bar_grid("1d", view="ETH").iloc[:2].assign(instrument_id="asset-a")[keys]
    grid["timestamp_utc"] = grid["timestamp_utc"].dt.as_unit("ns")
    panel = pd.DataFrame({"asset-a": [np.nan, 2.5]}, index=pd.DatetimeIndex(grid.timestamp_utc))
    if case == "tz_alias":
        grid["timestamp_utc"] = grid.timestamp_utc.dt.tz_convert("Etc/UTC")
    elif case == "string_dtype":
        grid["session_id"] = grid.session_id.astype("string")
    else:
        grid["instrument_id"] = [i.encode().decode() for i in grid.instrument_id]
    left = panel.rename_axis("date").reset_index().melt("date", var_name="instrument_id", value_name="factor_value")
    reference = left.merge(grid.assign(date=grid.timestamp_utc), on=["date", "instrument_id"], validate="one_to_one")
    reference = reference.sort_values(keys[:2], ignore_index=True)
    bits = canonical_float_bits(reference.factor_value).astype("<u8").tobytes()
    expected = hashlib.sha256(_frame_digest(reference[keys]).encode() + bits).hexdigest()
    factor = _CE3BridgeFactor(SimpleNamespace(calendar=calendar), "1d", "ETH")
    actual, _ = _wide_values(factor, panel, Frequency.parse("1d"), "session", grid)
    assert _realized_panel_digest(actual) == expected


def test_compact_nan_remains_sql_null(tmp_path: Path, calendar: SessionCalendar) -> None:
    """Gate 1 R1 P1-1 (NERE-3559): compact path preserves Arrow NULL validity mask for IEEE NaN in DuckDB."""
    frame, record = _batch(calendar, "1d")
    frame.loc[frame.index[0], "factor_value"] = np.nan
    cols = ["instrument_id", "timestamp_utc", "session_id", "factor_value"]
    meta = frame.drop(columns=cols).iloc[0].to_dict()
    store = MarketFactorValueStore(tmp_path / "compact")
    store._append_compact_factor_values(frame[cols], meta=meta, identity_record=record, calendar=calendar)
    with duckdb.connect(config={"threads": "1"}) as conn:
        store.create_view(conn)
        counts = conn.execute("SELECT count(*), count(factor_value) FROM market_factor_values").fetchone()
    assert counts == (len(frame), len(frame) - 1)


@pytest.mark.parametrize("bool_dtype", ["boolean", "bool"])
def test_calendar_path_rejects_nullable_bool_mixed_with_float(
    tmp_path: Path, calendar: SessionCalendar, bool_dtype: str,
) -> None:
    """Gate 1 R1 P1-2 (NERE-3559): calendar branch rejects bool/nullable boolean mixed with float."""
    from utils.market_factor import save_factor_values

    dates = pd.DatetimeIndex(calendar.bar_grid("1d", view="ETH").session_id.iloc[:2])
    panel = pd.DataFrame({"A": [True, False], "B": [2.5, 3.5]}, index=dates).astype({"A": bool_dtype})
    slot = SimpleNamespace(
        slot_id="review_slot", calendar=calendar, slot_config_hash="b" * 64,
        adjustment_policy="none", slot_data_fingerprint={"rev": "v1"},
        bar_feed=SimpleNamespace(provider_kind="synthetic", uses_factor_adjusted_pricing=False),
        universe=None, aux_features=None,
    )
    store = MarketFactorValueStore(tmp_path / f"store_{bool_dtype}")
    with pytest.raises(TypeError, match="real numbers"):
        save_factor_values(_CE3BridgeFactor(slot, "1d", "ETH"), store, factor_values=panel, factor_params={"k": 1})
    assert not list(store.parquet_root.rglob("*.parquet"))


@pytest.mark.parametrize(("unit", "same_identity"), [("ns", False), ("us", True)])
def test_explicit_grid_timezone_normalization_preserves_identity(
    tmp_path: Path, calendar: SessionCalendar, unit: str, same_identity: bool,
) -> None:
    """Gate 1 R2 P0-1 (NERE-3559): non-ns explicit bar_grid normalizes Etc/UTC to UTC while ns preserves Etc/UTC."""
    from utils.market_factor import save_factor_values

    grid = calendar.bar_grid("1d", view="ETH").iloc[:2].assign(instrument_id="asset-a")
    grid["timestamp_utc"] = grid.timestamp_utc.dt.as_unit("ns")
    panel = pd.DataFrame({"asset-a": [np.nan, 2.5]}, index=pd.DatetimeIndex(grid.timestamp_utc))
    slot = SimpleNamespace(
        slot_id="review_slot", calendar=calendar, slot_config_hash="b" * 64,
        adjustment_policy="none", slot_data_fingerprint={"rev": "v1"},
        bar_feed=SimpleNamespace(provider_kind="synthetic", uses_factor_adjusted_pricing=False),
        universe=None, aux_features=None,
    )
    factor = _CE3BridgeFactor(slot, "1d", "ETH")
    factor._frequency_route = SimpleNamespace(bar_grid=True)
    alias_grid = grid.assign(timestamp_utc=grid.timestamp_utc.dt.tz_convert("Etc/UTC").dt.as_unit(unit))
    utc = save_factor_values(factor, MarketFactorValueStore(tmp_path / "utc"), factor_values=panel, bar_grid=grid)
    alias = save_factor_values(factor, MarketFactorValueStore(tmp_path / "alias"), factor_values=panel, bar_grid=alias_grid)
    assert (utc.factor_identity_hash == alias.factor_identity_hash) is same_identity


