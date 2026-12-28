"""Read-only acceptance checks for isolated native bar materializations."""
from __future__ import annotations

import hashlib
import inspect
import json
import os
import re
import struct
import sys
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from utils.market_factor.schema import TABLE_COLUMNS, canonical_float_bits
from utils.time_axis.frequency import Frequency


def _require(condition, field):
    if not condition:
        raise ValueError(f"Invalid acceptance evidence: {field}")


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _string(value):
    if pd.isna(value):
        return struct.pack("<i", -1)
    data = value.encode("utf-8")
    return struct.pack("<I", len(data)) + data


def compute_canonical_data_sha256(store, *, factor_id, factor_identity_hash, expected_grid, batch_ids=None):
    """Hash a frozen two-column UTC grid and verified store, independent of physical layout."""
    _require(store.verify_store()["ok"] is True, "verify_store")
    query = dict(factor_id=factor_id, factor_identity_hash=factor_identity_hash)
    identities = store.list_identities(**query)
    _require(len(identities) == 1, "identity")
    identity = identities.drop(columns=["created_at", "batch_id", "shard_name"], errors="ignore")
    stable = identity.astype(object).where(identity.notna(), None).iloc[0].to_dict()
    stable["identity_payload_json"] = json.loads(stable["identity_payload_json"])
    metadata_bytes = _json(stable)
    digest = hashlib.sha256(struct.pack("<I", len(metadata_bytes)) + metadata_bytes)
    frame = store.read_factor_values(**query).loc[:, list(TABLE_COLUMNS)]
    if batch_ids is not None:
        batches = set(batch_ids)
        _require(batches and batches <= set(frame.batch_id), "batch_ids")
        frame = frame[frame.batch_id.isin(batches)]
    keys = ["instrument_id", "timestamp_utc"]
    grid = expected_grid[keys].copy()
    _require(len(grid) and not grid.isna().any().any() and not grid.duplicated().any(), "expected_grid")
    _require(isinstance(grid.timestamp_utc.dtype, pd.DatetimeTZDtype), "UTC grid")
    grid["timestamp_utc"] = grid.timestamp_utc.dt.tz_convert("UTC").dt.as_unit("ns")
    rows = grid.merge(frame, how="left", on=keys, validate="1:1", indicator=True).sort_values(keys)
    present = rows["_merge"].eq("both").to_numpy()
    _require(present.sum() == len(frame), "unexpected store keys")
    values = rows.factor_value.to_numpy(dtype=float, na_value=np.nan)
    _require(not np.isinf(values).any(), "infinite factor value")
    bits = canonical_float_bits(values)
    fields = [c for c in TABLE_COLUMNS if c not in (*keys, "factor_value", "created_at", "batch_id")]
    for i, row in enumerate(rows[keys + fields].itertuples(index=False, name=None)):
        instrument, timestamp, *metadata = row
        state = 0 if not present[i] else (1 if np.isnan(values[i]) else 2)
        digest.update(_string(instrument))
        digest.update(struct.pack("<qB", timestamp.value, state))
        if state:
            digest.update(b"".join(map(_string, metadata)))
            digest.update(struct.pack("<Q", bits[i]))
    return digest.hexdigest()


def raw_hashes(store, receipt):
    """Capture write-time byte digests separately from logical equivalence."""
    files = [store.identities_path, store.batches_path]
    for part in receipt["shards_written"]:
        path = (store.parquet_root / part).resolve()
        _require(path.is_relative_to(store.parquet_root), "shard path")
        files.append(path)
    return {str(p.relative_to(store.root)): _file(p) for p in files} | {"receipt": _sha(_json(receipt))}


def _cache(paths):
    _require(isinstance(paths, list) and paths, "effective_cache_paths")
    for item in paths:
        _require(isinstance(item, dict) and set(item) == {"name", "path", "cache_enabled", "cache_hit"}
                 and _text(item["name"]) and type(item["cache_enabled"]) is bool
                 and (item["path"] is None and not item["cache_enabled"] or _text(item["path"]))
                 and item["cache_hit"] is False, "cache miss")


def _materialization_paths(evidence):
    paths = evidence.get("effective_cache_paths")
    _cache(paths)
    directories = {item["name"]: item["path"] for item in paths}
    expected = {"factor_value", "panel", "shared", "causal_gate", "quant_cache", "forward_returns"}
    _require(directories.keys() == expected and len(paths) == len(expected), "incomplete cache paths")
    _require(_text(directories["quant_cache"]), "quant cache")
    root = Path(directories["quant_cache"])
    _require(root.is_absolute() and directories["forward_returns"] == str((root / "forward_returns").resolve())
             and directories["panel"] == directories["causal_gate"] == str((root / "factor_values").resolve()),
             "configured cache directories")
    return paths


def _materialized(*, store, evidence, expected_grid):
    _materialization_paths(evidence)
    r = evidence["receipt"]
    _require(evidence["factor_identity_hash"] == r["factor_identity_hash"], "factor_identity_hash")
    _require(type(r["inserted"]) is int and r["inserted"] > 0 and type(r["skipped"]) is int
             and r["skipped"] == 0 and r["shards_written"], "write receipt")
    _require(evidence["store_was_empty"] is True and
             Path(evidence["factor_values_store"]).resolve() == store.root, "store root")
    _require(raw_hashes(store, r) == evidence["raw_sha256"], "raw_sha256")
    batch = json.loads(store.batches_path.read_bytes())
    for field in ("batch_id", "factor_id", "factor_identity_hash", "frequency", "session_view", "created_at"):
        _require(batch[field] == r[field], field)
    _require(batch["row_count"] == r["inserted"] and
             [s["part_path"] for s in batch["shards"]] == r["shards_written"], "shards")
    _require(len(store.list_identities()) == 1, "isolated identity")
    return compute_canonical_data_sha256(
        store, factor_id=r["factor_id"], factor_identity_hash=r["factor_identity_hash"],
        expected_grid=expected_grid, batch_ids=[r["batch_id"]],
    )


def _members(ids):
    _require(isinstance(ids, list) and ids and all(map(_text, ids)), "period pools")
    return sorted(set(ids))


def _pool_map(pools):
    _require(isinstance(pools, dict) and pools and all(map(_text, pools)), "period pools")
    normalized = {}
    for key, ids in pools.items():
        _require(isinstance(ids, list) and all(map(_text, ids)), "period pools")
        normalized[key] = sorted(set(ids))
    _require(any(normalized.values()), "period pools")
    return normalized


def _launch_paths(run):
    evidence = run["evidence"]
    paths = _materialization_paths(evidence)
    roots = {run["store"].root.resolve()}
    for path in [item["path"] for item in paths] + [evidence.get("output_root")]:
        if path is not None:
            _require(_text(path) and Path(path).is_absolute(), "launch path")
            roots.add(Path(path).resolve())
    return roots


def _cold_config(run):
    config_bytes, raw = run.get("config_bytes"), run.get("execution_result_bytes")
    _require(isinstance(config_bytes, bytes) and isinstance(raw, bytes), "cold launch artifacts")
    evidence = run["evidence"]
    # The orchestrator adds launch metadata after the worker emits its analysis item.
    item = evidence.copy()
    for key in ("execution_id", "config_sha256", "output_root", "execution", "dependency_closure_sha256",
                "closure_hashes", "commit_sha", "analysis_mode"):
        item.pop(key, None)
    result = _execution_artifact(raw, config_bytes, item)
    _require(result.get("execution_id") == evidence["execution_id"], "execution_id")
    _require(result["config_sha256"] == evidence["config_sha256"], "config_sha256")
    config = json.loads(config_bytes)
    _require(isinstance(config, dict), "config")
    period, outputs = config.get("analysis_period"), config.get("results_database")
    _require(isinstance(period, dict) and all(period.get(k) == evidence[k] for k in ("start_date", "end_date")),
             "config window")
    _require(isinstance(outputs, dict) and _text(outputs.get("factor_values_store"))
             and Path(outputs["factor_values_store"]).resolve() == run["store"].root, "config store")
    # Only per-launch write locations may differ. Keep all input paths and settings.
    for key in ("factor_values_store", "duckdb_path", "parquet_dir"):
        outputs.pop(key, None)
    return _sha(_json(config))


def verify_dual_cold_start(cold_run_1, cold_run_2):
    """Compare independently sampled launches before re-reading the stores.

    Supply config_bytes and execution_result_bytes alongside each store.
    Enrich evidence with its raw config digest, dependency closure digest,
    execution settings, launch ID and output_root when supplied.
    """
    a, b = cold_run_1["evidence"], cold_run_2["evidence"]
    for evidence in (a, b):
        _check_snapshot_digest(evidence)
        for field in ("factor_source_sha256", "dependency_closure_sha256", "config_sha256"):
            digest = evidence.get(field)
            _require(_text(digest) and re.fullmatch("[0-9a-f]{64}", digest), field)
        _require(isinstance(evidence.get("execution"), dict) and evidence["execution"], "execution")
        _require(_text(evidence.get("execution_id")), "execution_id")
    _require(a["execution_id"] != b["execution_id"], "independent execution_id")
    _require((a.get("output_root") is None) == (b.get("output_root") is None), "output_root")
    first, second = _launch_paths(cold_run_1), _launch_paths(cold_run_2)
    _require(all(not x.is_relative_to(y) and not y.is_relative_to(x)
                 for x in first for y in second), "independent roots and cache paths")
    _require(a["receipt"] != b["receipt"] and
             a["raw_sha256"].get("batches.jsonl") != b["raw_sha256"].get("batches.jsonl"),
             "independent write receipts")
    for field in ("factor_source_sha256", "dependency_closure_sha256", "db_snapshot_sha256",
                  "provider", "slot_id", "slot_config_hash", "calendar_id", "calendar_hash", "profile_hash",
                  "adjustment_policy", "frequency", "output_frequency", "start_date", "end_date", "execution"):
        _require(a.get(field) is not None and _json(a[field]) == _json(b.get(field)), field)
    for field in ("commit_sha", "closure_hashes", "db_size", "db_mtime_ns", "db_device", "db_inode", "analysis_mode"):
        _require(_json(a.get(field)) == _json(b.get(field)), field)
    _require(_pool_map(a.get("period_pools_map_mat")) == _pool_map(b.get("period_pools_map_mat")), "period pools")
    _require(_cold_config(cold_run_1) == _cold_config(cold_run_2), "frozen config")

    def read(run):
        return _materialized(store=run["store"], evidence=run["evidence"], expected_grid=run["expected_grid"])

    left = read(cold_run_1)
    _require(left == read(cold_run_2), "canonical_data_sha256")
    return left


def factor_source_sha256(factor_cls) -> str | None:
    """Check the source on disk against the bytes compiled by FactorLoader."""
    module = sys.modules.get(factor_cls.__module__)
    path = getattr(module, "__file__", None)
    if not path:
        try:
            path = inspect.getsourcefile(factor_cls)
        except (TypeError, OSError):
            return None
    if not path or not Path(path).is_file():
        return None
    digest = _file(Path(path))
    if hasattr(module, "__factor_source_sha256__"):
        _require(module.__factor_source_sha256__ == digest and
                 any(obj is factor_cls for obj in vars(module).values()), "factor source changed after load")
    return digest


def capture_inputs(connection, *, commit_sha, closure, execution):
    """Sample the active DuckDB file and the independently resolved dependency closure.

    Call in each stage with the opened connection, observed revision, a mapping
    of stable dependency names to files and resolved common execution settings.
    """
    _require(closure and execution, "closure and execution")
    _require(re.fullmatch("[0-9a-f]{40}", commit_sha), "commit_sha")
    hashes = {name: _file(Path(file)) for name, file in closure.items()}
    return dict(commit_sha=commit_sha, closure_hashes=hashes, dependency_closure_sha256=_sha(_json(hashes)),
                execution=json.loads(_json(execution))) | database_snapshot(connection)


def _current_database(connection):
    return connection.execute(
        "SELECT path, readonly FROM duckdb_databases() WHERE database_name=current_database()"
    ).fetchone()


def try_database_snapshot(connection) -> dict[str, Any] | None:
    """Ordinary execution may proceed without a verifiable physical snapshot."""
    if connection is None or not hasattr(os, "pread") or not Path("/dev/fd").is_dir():
        return None
    path, readonly = _current_database(connection)
    return database_snapshot(connection) if path and readonly else None


_FULL_HASH_MAX_BYTES = 64 * 1024 * 1024
_SAMPLED_SNAPSHOT_PREFIX = b"alphakiln.db_snapshot.sampled.v1\0"
_SAMPLE_EDGE_BYTES = 1024 * 1024
_SAMPLE_MID_BYTES = 256 * 1024
_SAMPLE_MID_COUNT = 14


def _pread_exact(fd: int, length: int, offset: int) -> bytes:
    chunks: list[bytes] = []
    remaining = length
    pos = offset
    while remaining > 0:
        block = os.pread(fd, remaining, pos)
        if not block:
            raise ValueError("Invalid acceptance evidence: snapshot changed")
        chunks.append(block)
        n = len(block)
        pos += n
        remaining -= n
    return b"".join(chunks)


def _sampled_regions(size: int) -> list[tuple[int, int]]:
    if size <= 2 * _SAMPLE_EDGE_BYTES:
        edge = size // 3
        if edge == 0:
            return [(0, size)]
        return [(0, edge), (edge, size - 2 * edge), (size - edge, edge)]
    head_end = _SAMPLE_EDGE_BYTES
    tail_start = size - _SAMPLE_EDGE_BYTES
    interior = tail_start - head_end
    regions: list[tuple[int, int]] = [(0, _SAMPLE_EDGE_BYTES)]
    if interior >= _SAMPLE_MID_BYTES:
        span = interior - _SAMPLE_MID_BYTES
        for i in range(_SAMPLE_MID_COUNT):
            off = head_end + (span * i) // (_SAMPLE_MID_COUNT - 1)
            regions.append((off, _SAMPLE_MID_BYTES))
    elif interior > 0:
        regions.append((head_end, interior))
    regions.append((tail_start, _SAMPLE_EDGE_BYTES))
    return regions


def database_snapshot(connection):
    """Hash the open read-only DuckDB descriptor without reopening or moving its offset."""
    path, readonly = _current_database(connection)
    _require(path and readonly, "opened read-only database")
    database = Path(path).resolve(strict=True)
    before = database.stat()
    directory = Path("/dev/fd")
    _require(directory.is_dir() and hasattr(os, "pread"), "open database descriptor unavailable")
    matches = []
    for entry in directory.iterdir():
        if not entry.name.isdecimal():
            continue
        fd = int(entry.name)
        try:
            info = os.fstat(fd)
        except OSError:
            continue  # The descriptor used to enumerate the directory may already be closed.
        if os.path.samestat(info, before):
            matches.append(fd)
        elif not info.st_nlink and Path("/proc/self/fd").is_dir():
            _require(os.readlink(entry) != f"{database} (deleted)", "replaced database")
    _require(len(matches) == 1, "ambiguous or replaced database descriptor")
    fd, = matches
    digest = hashlib.sha256()
    if before.st_size <= max(0, _FULL_HASH_MAX_BYTES):
        offset = 0
        while block := os.pread(fd, 1024 * 1024, offset):
            digest.update(block)
            offset += len(block)
        expected_size = offset
    else:
        digest.update(_SAMPLED_SNAPSHOT_PREFIX)
        digest.update(struct.pack("<QQQ", before.st_size, before.st_mtime_ns, before.st_ctime_ns))
        for off, length in _sampled_regions(before.st_size):
            block = _pread_exact(fd, length, off)
            digest.update(struct.pack("<QQ", off, len(block)))
            digest.update(block)
        expected_size = before.st_size
    for after in (os.fstat(fd), database.stat()):
        _require(os.path.samestat(before, after) and expected_size == before.st_size == after.st_size
                 and before.st_mtime_ns == after.st_mtime_ns and before.st_ctime_ns == after.st_ctime_ns,
                 "snapshot changed")
    return dict(db_snapshot_sha256=digest.hexdigest(), db_size=before.st_size, db_mtime_ns=before.st_mtime_ns,
                db_device=before.st_dev, db_inode=before.st_ino)


def effective_input_metrics(run_id, snapshot, pools, start_date, end_date) -> dict[str, Any]:
    """Bind wrapper metrics to observed inputs without changing the dated acceptance evidence."""
    digest = (snapshot or {}).get("db_snapshot_sha256")
    if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
        return {}
    if not isinstance(pools, dict) or not pools or not all(map(_text, pools)):
        return {}
    if not all(isinstance(ids, list) and all(map(_text, ids)) for ids in pools.values()):
        return {}
    normalized = {period: sorted(set(ids)) for period, ids in pools.items()}
    instruments = sorted({code for ids in normalized.values() for code in ids})
    if not instruments:
        return {}
    if not _text(start_date) or not _text(end_date):
        return {}
    normalized = _pool_coverage(normalized, start_date, end_date)
    return {"effective_inputs": dict(
        run_id=run_id, snapshot_sha256=digest,
        period_pools_sha256=_sha(_json(normalized)), instruments_sha256=_sha(_json(instruments)),
    )}


def _check_snapshot_digest(evidence):
    digest = evidence.get("db_snapshot_sha256")
    _require(isinstance(digest, str) and re.fullmatch("[0-9a-f]{64}", digest), "db_snapshot_sha256")


def _check_gate_provenance(metrics, expected, mat, mat_inputs):
    params = metrics.get("gate_parameters")
    report = metrics["causal_gate"]
    fields = {"seed", "n_truncations", "n_pit_samples", "analysis_mode", "on_failure", "use_cache"}
    _require(isinstance(params, dict) and params.keys() == fields and _json(params) == _json(expected)
             and params["analysis_mode"] == "cross_sectional" and params["on_failure"] == "reject"
             and params["use_cache"] is False and report.get("use_cache") is False
             and type(params["seed"]) is int and type(report.get("seed")) is int and params["seed"] == report["seed"]
             and type(params["n_truncations"]) is int and params["n_truncations"] >= 5
             and type(params["n_pit_samples"]) is int and params["n_pit_samples"] >= 3, "gate parameters")
    snapshot = metrics.get("db_snapshot")
    _require(isinstance(snapshot, dict), "gate snapshot")
    _check_snapshot_digest(snapshot)
    for field in ("db_size", "db_mtime_ns", "db_device", "db_inode"):
        _require(type(snapshot.get(field)) is int and snapshot[field] >= 0, field)
    _require(snapshot["db_size"] > 0 and snapshot["db_mtime_ns"] > 0, "snapshot")
    for source in (mat, mat_inputs):
        _check_snapshot_digest(source)
        for key in ("db_snapshot_sha256", "db_size", "db_mtime_ns", "db_device", "db_inode"):
            _require(type(source.get(key)) is type(snapshot[key]) and source[key] == snapshot[key], "stage inputs " + key)


def _execution_artifact(raw, config_bytes, evidence):
    result = json.loads(raw)
    _require(isinstance(result, dict) and result.get("schema_version") == "execution_result.v1"
             and result.get("command") == "single-factor-analysis"
             and isinstance(result.get("execution"), dict) and result["execution"].get("status") == "succeeded",
             "materialization execution")
    _require(result.get("config_sha256") == _sha(config_bytes), "config_sha256")
    _require(isinstance(result.get("metrics"), dict) and _json(result["metrics"].get("analysis_items")) == _json([evidence])
             and evidence["mode"] == "materialize_only" and evidence["status"] == "succeeded",
             "materialization evidence")
    return result


def _comparisons(report, kind, minimum):
    candidates = report["truncation_cutoffs" if kind == "truncation" else "pit_sample_cutoffs"]
    _require(isinstance(candidates, list), "cutoffs")
    entries = report[f"effective_{kind}_comparisons"]
    completed = set()
    for item in entries:
        cutoff = item["cutoff"]
        _require(_text(cutoff) and cutoff in candidates, "cutoff")
        if item["completed"] is True:
            count = item["valid_finite_count"]
            _require(type(count) is int and count > 0 and item["skipped_reason"] is None, "finite count")
            completed.add(cutoff)
        else:
            _require(item["completed"] is False and _text(item["skipped_reason"]), "skipped comparison")
    _require(len(completed) >= minimum, kind)


def _gate(report, policy, scale_exception, raw_approval, raw_invariants):
    _require(report["status"] == "passed" and report["causal_passed"] is True and report["ok"] is True
             and report["resolved_mode"] in {"vectorized", "incremental", "pit_replay"}, "causal gate")
    _require(report["cache_hit"] is False and report["adjustment_policy"] == policy, "gate policy/cache")
    paths = report.get("effective_cache_paths")
    _cache(paths)
    directories = {item["name"]: item["path"] for item in paths}
    _require(len(paths) == 2 and directories.keys() == {"causal_gate", "factor"}, "gate cache paths")
    _require(report["use_cache"] is False and not any(item["cache_enabled"] for item in paths), "gate cache state")
    # The Harness invokes the gate without a directory override.
    directory = report.get("resolved_cache_dir")
    _require("resolved_cache_dir" in report and directories["causal_gate"] == directories["factor"] == directory
             and (directory is None or Path(directory).is_absolute()), "resolved cache")
    checks = set(report["checks_performed"])
    _require("random_time_truncation" in checks and not any(
        "skipped" in c or "unverifiable_" in c or "side_channel_db_read_guard" in c for c in checks
    ), "checks_performed")
    _comparisons(report, "truncation", 5)
    if policy == "none":
        _require(_text(raw_approval) and report["pit_sample_cutoffs"] == []
                 and report["effective_pit_comparisons"] == [] and "future_factor_probe" in checks, "P-RAW")
        _require(isinstance(raw_invariants, dict) and all(
            raw_invariants.get(key) is True for key in ("I1", "I2", "I4")
        ), "P-RAW invariants")
        return
    _require(policy == "dynamic_pit", "P-PIT")
    _comparisons(report, "pit", 3)
    # Native dynamic anchors use interior global-scale comparisons instead of slot replay.
    _require({"future_factor_probe", "bfill_nan_probe"} <= checks
             and checks & {"global_factor_scale_probe", "pit_replay_sample_comparison"}
             and checks & {"price_scale_invariant_probe", "global_factor_scale_probe"}, "PIT checks")
    scale = report["price_scale_invariant"]
    _require(scale is True or (scale is False and _text(scale_exception)), "price_scale_invariant")


def _day(value):
    _require(_text(value) and re.fullmatch(r"[0-9]{4}-[0-9]{1,2}-[0-9]{1,2}", value), "date")
    return date(*map(int, value.split("-"))).isoformat()


def _pool_coverage(pools, start_date, end_date):
    """Collapse a dated schedule only when the same members cover the entire window."""
    start, end = _day(start_date), _day(end_date)
    _require(start <= end, "period pools")
    window = f"{start}..{end}"
    if pools.keys() == {f"{start_date}..{end_date}"}:
        return {window: next(iter(pools.values()))}
    if min(pools) == start and all(
        start <= key <= end and key == _day(key) and ids == pools[start] for key, ids in pools.items()
    ):
        return {window: pools[start]}
    return pools


def _gate_pools(metrics, materialized, resolved):
    """Verify period pools against gate evidence (per-period exact for dynamic, full-window for static)."""
    start, end = metrics["start_date"], metrics["end_date"]
    pools = _pool_map(materialized)
    _require(pools == _pool_map(resolved), "period pools")
    if "period_pools_map_gate" in metrics:
        from utils.factor_core.legacy_storage import _parse_stock_pool_intervals

        gate = _pool_map(metrics["period_pools_map_gate"])
        intervals = _parse_stock_pool_intervals(gate)
        end_ts = pd.Timestamp(_day(end))
        _require(all(start_ts <= end_ts for start_ts, _, _ in intervals), "period pools")
        gate_union = sorted({code for ids in gate.values() for code in ids})
        _require(_members(metrics.get("instruments")) == gate_union, "period pools")
        _require(gate == pools, "period pools")
        return gate, _pool_coverage(gate, start, end)
    gate = _pool_coverage({f"{start}..{end}": _members(metrics["instruments"])}, start, end)
    _require(_pool_coverage(pools, start, end) == gate, "period pools")
    return gate, gate


def _checked_inputs(inputs, observed):
    execution = inputs.get("execution")
    _require(isinstance(execution, dict) and "analysis_mode" in execution, "analysis_mode")
    checked = execution.copy()
    for field in execution.keys() & observed.keys():
        value, actual = execution[field], observed[field]
        if field in ("frequency", "output_frequency"):
            value = Frequency.parse(value).canonical
        elif field in ("start_date", "end_date"):
            value, actual = _day(value), _day(actual)
        _require(_json(value) == _json(actual), field)
        checked[field] = observed[field]
    return inputs | {"execution": checked}


def build_acceptance_binding_record(*, materialization, mat_inputs, gate_inputs, resolved_pools,
                                    config_bytes, execution_result_bytes, step1_report_bytes, causal_report_bytes, gate_parameters,
                                    semantic_card_scale_exception_id=None, semantic_card_raw_approval_id=None,
                                    raw_invariants=None):
    """Bind observed stage inputs to a single-factor Harness JSON and verified store."""
    mat = materialization["evidence"]
    _check_snapshot_digest(mat)
    payload = json.loads(causal_report_bytes)
    _require(payload["ok"] is True and payload["exit_code"] == 0
             and payload["command"]["name"] == "verify-factor-causality"
             and payload["command"]["mode"] == "local", "causal execution")
    metrics = payload["metrics"]
    report = metrics["causal_gate"]
    _require(metrics["causal_gates"] == [report], "single gate")
    _check_gate_provenance(metrics, gate_parameters, mat, mat_inputs)
    canonical = _materialized(**materialization)
    identity = materialization["store"].list_identities().iloc[0]
    _require(metrics.get("code_version") == identity.code_version == mat_inputs.get("commit_sha")
             and re.fullmatch("[0-9a-f]{40}", identity.code_version), "stage inputs code version")
    hashes = mat_inputs.get("closure_hashes")
    _require(isinstance(hashes, dict) and hashes and all(
        _text(name) and isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value)
        for name, value in hashes.items()
    ) and mat_inputs.get("dependency_closure_sha256") == _sha(_json(hashes)), "dependency closure")
    _require(mat.get("factor_source_sha256") == metrics.get("factor_source_sha256")
             and mat.get("factor_source_sha256") in hashes.values(), "factor source")
    fields = ("provider", "slot_id", "slot_config_hash", "calendar_id", "calendar_hash", "profile_hash",
              "frequency", "output_frequency", "start_date", "end_date")
    for field in fields:
        _require(_text(mat[field]) and mat[field] == metrics[field], field)
    for field in ("slot_id", "slot_config_hash", "profile_hash", "frequency", "output_frequency", "adjustment_policy"):
        _require(mat[field] == identity[field], field)
    calendar = json.loads(identity.identity_payload_json)["calendar_hash"]
    hashes = set(calendar.values()) if isinstance(calendar, dict) else {calendar}
    _require(hashes == {mat["calendar_hash"]}, "calendar_hash")
    _require(mat["provider"] == "cn_equity_bars" and identity.analysis_mode == "cross_sectional"
             and identity.factor_class == report["factor_class"], "factor")
    gate_pools, coverage_pools = _gate_pools(metrics, mat["period_pools_map_mat"], resolved_pools)
    period_pools_digest = _sha(_json(coverage_pools))
    effective_inputs = metrics.get("effective_inputs")
    if effective_inputs is not None:
        _require(
            isinstance(effective_inputs, dict)
            and effective_inputs.get("snapshot_sha256") == metrics["db_snapshot"]["db_snapshot_sha256"]
            and effective_inputs.get("period_pools_sha256") == period_pools_digest
            and effective_inputs.get("instruments_sha256") == _sha(_json(_members(metrics["instruments"]))),
            "period pools",
        )
    if raw_invariants is None:
        raw_invariants = report.get("invariants")
    elif "invariants" in report:
        _require(_json(raw_invariants) == _json(report["invariants"]), "P-RAW invariants")
    _gate(report, identity.adjustment_policy, semantic_card_scale_exception_id, semantic_card_raw_approval_id,
          raw_invariants)
    config = json.loads(config_bytes)
    _require(all(config["analysis_period"][k] == mat[k] for k in ("start_date", "end_date")), "config window")
    _require(step1_report_bytes and Path(config["results_database"]["factor_values_store"]).resolve()
             == materialization["store"].root, "config store")
    _execution_artifact(execution_result_bytes, config_bytes, mat)
    observed = {field: mat[field] for field in fields} | dict(
        factor_id=identity.factor_id, factor_class=identity.factor_class, adjustment_policy=identity.adjustment_policy,
        period_pools_sha256=period_pools_digest,
    )
    resolved = observed | gate_parameters
    common = _checked_inputs(mat_inputs, resolved)
    _require(_json(common) == _json(_checked_inputs(gate_inputs, resolved)), "stage inputs")
    common.update(observed)
    return json.loads(_json(dict(
        common=common, materialization=mat, execution_result_sha256=_sha(execution_result_bytes),
        config_sha256=_sha(config_bytes),
        step1_report_sha256=_sha(step1_report_bytes), gate=report, gate_parameters=gate_parameters,
        period_pools_map_gate=gate_pools, causal_report_sha256=_sha(causal_report_bytes),
        semantic_card_scale_exception_id=semantic_card_scale_exception_id,
        semantic_card_raw_approval_id=semantic_card_raw_approval_id, raw_invariants=raw_invariants,
        canonical_data_sha256=canonical,
    )))


def verify_acceptance_binding_record(record, **observations):
    """Rebuild from independently re-sampled artifacts and reject any substitution."""
    _require(_json(record) == _json(build_acceptance_binding_record(**observations)), "binding record")
    return True
