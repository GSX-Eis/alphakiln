"""Pure in-memory adversarial tests for the JoinQuant single-kernel windowed batch orchestrator (NERE-3650)."""
from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
import hashlib
from http.server import BaseHTTPRequestHandler
import json
import os
from pathlib import Path
import socket
import socketserver
import subprocess
import tempfile
import threading
import time
from typing import Any, Iterator

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from data_pipeline.extractors.jq_transport import (
    EgressCheckResult,
    RemoteRunResult,
    RemoteTransport,
    SubprocessJqTransport,
    TransportError,
    make_clash_direct_egress_check,
)
from data_pipeline.extractors.jq_window_orchestrator import (
    ChunkSpec,
    WindowConfig,
    is_rate_limited,
    main,
    run_window,
)


def _parquet_bytes(rows: list[dict[str, Any]]) -> bytes:
    table = pa.Table.from_pylist(rows) if rows else pa.table({"instrument_id": pa.array([], type=pa.string()), "trade_date": pa.array([], type=pa.string())})
    sink = pa.BufferOutputStream()
    pq.write_table(table, sink)
    return sink.getvalue().to_pybytes()


def _valid_chunk_artifacts(
    chunk: ChunkSpec,
    *,
    rows: list[dict[str, Any]] | None = None,
    api_calls: int = 3,
    api_raw_rows: int = 120,
    sidecar_overrides: dict[str, Any] | None = None,
    raw_parquet: bytes | None = None,
) -> tuple[bytes, bytes]:
    data_rows = [{"instrument_id": "000001.XSHE", "trade_date": "2024-01-02", "val": 1.5}] if rows is None else rows
    pq_bytes = raw_parquet if raw_parquet is not None else _parquet_bytes(data_rows)
    sidecar: dict[str, Any] = {
        "chunk_id": chunk.chunk_id,
        "config_sha256": chunk.config_sha256(),
        "sha256": hashlib.sha256(pq_bytes).hexdigest(),
        "rows": len(data_rows),
        "api_calls": api_calls,
        "api_raw_rows": api_raw_rows,
    }
    if sidecar_overrides:
        sidecar.update(sidecar_overrides)
    return pq_bytes, json.dumps(sidecar, sort_keys=True).encode("utf-8")


class FakeRemoteTransport:
    """In-memory fake JoinQuant Research workspace with deterministic call recording and fault injection."""

    def __init__(
        self,
        *,
        task_prefix: str = "ak_st_",
        initial_files: dict[str, bytes] | None = None,
        run_hook: Callable[[FakeRemoteTransport, str, str, int], RemoteRunResult] | None = None,
        list_hook: Callable[[FakeRemoteTransport, int], list[str]] | None = None,
        download_hook: Callable[[FakeRemoteTransport, str, Path, int], None] | None = None,
        delete_hook: Callable[[FakeRemoteTransport, str, int], None] | None = None,
    ) -> None:
        self.task_prefix = task_prefix
        self.files: dict[str, bytes] = dict(initial_files or {})
        self.run_hook = run_hook
        self.list_hook = list_hook
        self.download_hook = download_hook
        self.delete_hook = delete_hook
        self.calls: list[tuple[str, Any]] = []
        self.list_calls = 0
        self.run_calls = 0
        self.download_calls = 0
        self.delete_calls = 0

    def list_remote(self) -> list[str]:
        self.list_calls += 1
        self.calls.append(("list", None))
        if self.list_hook is not None:
            return self.list_hook(self, self.list_calls)
        return sorted(self.files)

    def upload_bytes(self, remote_name: str, data: bytes) -> None:
        self.calls.append(("upload", remote_name))
        self.files[remote_name] = bytes(data)

    def run_extractor(self, remote_extractor: str, remote_config: str, *, notebook_name: str | None = None) -> RemoteRunResult:
        self.run_calls += 1
        self.calls.append(("run", remote_config))
        if self.run_hook is not None:
            return self.run_hook(self, remote_extractor, remote_config, self.run_calls)
        chunk_id = remote_config.removeprefix(self.task_prefix).removesuffix(".config.json")
        cfg = json.loads(self.files[remote_config].decode("utf-8"))
        chunk = ChunkSpec(chunk_id=chunk_id, config=cfg)
        pq_bytes, res_bytes = _valid_chunk_artifacts(chunk)
        self.files[f"{self.task_prefix}{chunk_id}.parquet"] = pq_bytes
        self.files[f"{self.task_prefix}{chunk_id}.result.json"] = res_bytes
        return RemoteRunResult(ok=True, http_status=200, output=f"OK {chunk_id}")

    def download_file(self, remote_name: str, dest: Path) -> None:
        self.download_calls += 1
        self.calls.append(("download", remote_name))
        if self.download_hook is not None:
            self.download_hook(self, remote_name, dest, self.download_calls)
            return
        if remote_name not in self.files:
            raise TransportError(f"missing remote file: {remote_name}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(self.files[remote_name])

    def delete_remote(self, remote_name: str) -> None:
        self.delete_calls += 1
        self.calls.append(("delete", remote_name))
        if self.delete_hook is not None:
            self.delete_hook(self, remote_name, self.delete_calls)
        if remote_name not in self.files:
            raise TransportError(f"delete target not found: {remote_name}")
        del self.files[remote_name]

    def ops_for_chunk(self, chunk_id: str) -> list[tuple[str, Any]]:
        return [
            (op, target)
            for op, target in self.calls
            if isinstance(target, str) and f"{self.task_prefix}{chunk_id}." in target
        ]


def _make_config(
    tmp_path: Path,
    chunk_ids: tuple[str, ...] = ("c1", "c2"),
    **overrides: Any,
) -> WindowConfig:
    chunks = tuple(ChunkSpec(chunk_id=cid, config={"window": cid, "start": "2024-01-01"}) for cid in chunk_ids)
    params: dict[str, Any] = {
        "dataset": "equity_st_status_1d",
        "task_prefix": "ak_st_",
        "remote_extractor": "extract_st.py",
        "work_dir": tmp_path,
        "chunks": chunks,
        "expected_columns": ("instrument_id", "trade_date"),
    }
    params.update(overrides)
    return WindowConfig(**params)


def _read_audit(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_ce1_ce2_and_validation_failures_never_delete_remote_or_commit_local(tmp_path: Path) -> None:
    """Spec-First #1 & #2 plus schema/row/empty/corrupt validation failures: 0 deletes, remote kept, no local formal file."""
    cases = [
        ("ce1_sha256_mismatch", {"sha256": "0" * 64}, None, "parquet_sha256_mismatch"),
        ("ce2_config_sha256_mismatch", {"config_sha256": "f" * 64}, None, "config_sha256_mismatch"),
        ("chunk_id_mismatch", {"chunk_id": "wrong_chunk"}, None, "chunk_id_mismatch"),
        ("row_count_mismatch", {"rows": 99}, None, "row_count_mismatch"),
        ("empty_parquet", {}, [], "empty_parquet"),
        ("missing_expected_column", {}, [{"instrument_id": "000001.XSHE"}], "missing_columns:trade_date"),
    ]
    for case_id, overrides, rows, expected_reason in cases:
        case_dir = tmp_path / case_id
        cfg = _make_config(case_dir, ("c1", "c2"))

        def _bad_run(tr: FakeRemoteTransport, _ext: str, remote_cfg: str, _n: int) -> RemoteRunResult:
            cid = remote_cfg.removeprefix(cfg.task_prefix).removesuffix(".config.json")
            chunk = next(c for c in cfg.chunks if c.chunk_id == cid)
            pq_b, res_b = _valid_chunk_artifacts(chunk, rows=rows, sidecar_overrides=overrides)
            tr.files[f"{cfg.task_prefix}{cid}.parquet"] = pq_b
            tr.files[f"{cfg.task_prefix}{cid}.result.json"] = res_b
            return RemoteRunResult(ok=True, http_status=200)

        transport = FakeRemoteTransport(run_hook=_bad_run)
        res = run_window(cfg, transport)

        assert res.ok is False, case_id
        assert res.stop_reason == f"validation_failed:{expected_reason}", case_id
        assert transport.delete_calls == 0, f"{case_id}: must issue 0 deletes on validation failure"
        assert f"{cfg.task_prefix}c1.parquet" in transport.files
        assert f"{cfg.task_prefix}c1.result.json" in transport.files
        assert f"{cfg.task_prefix}c1.config.json" in transport.files
        assert not cfg.dataset_dir.exists() or list(cfg.dataset_dir.iterdir()) == []
        assert transport.ops_for_chunk("c2") == []
        events = _read_audit(cfg.resolved_audit_log)
        assert events[-1]["event"] == "window_aborted"
        assert events[-1]["stop_reason"] == f"validation_failed:{expected_reason}"


def test_ce3_delete_exception_on_second_file_stops_immediately_and_logs_residuals(tmp_path: Path) -> None:
    """Spec-First #3: exception on deleting 2nd remote file halts window, skips later chunks, logs failure & residuals."""
    cfg = _make_config(tmp_path, ("c1", "c2"))

    def _fail_second_delete(_tr: FakeRemoteTransport, remote_name: str, count: int) -> None:
        if count == 2:
            raise RuntimeError(f"simulated delete failure on {remote_name}")

    transport = FakeRemoteTransport(delete_hook=_fail_second_delete)
    res = run_window(cfg, transport)

    assert res.ok is False
    assert res.stop_reason == "remote_delete_failed:ak_st_c1.result.json"
    assert transport.delete_calls == 2
    assert transport.ops_for_chunk("c2") == []
    assert sorted(res.remote_residuals) == ["ak_st_c1.config.json", "ak_st_c1.result.json"]
    events = _read_audit(cfg.resolved_audit_log)
    del_ev = next(e for e in events if e["event"] == "chunk_delete_failed")
    assert del_ev["remaining_remote_files"] == ["ak_st_c1.result.json", "ak_st_c1.config.json"]
    assert "simulated delete failure" in del_ev["error"]
    assert events[-1]["event"] == "window_aborted"
    assert events[-1]["stop_reason"] == "remote_delete_failed:ak_st_c1.result.json"


def test_ce4_five_remote_task_files_abort_with_zero_upload_and_zero_run(tmp_path: Path) -> None:
    """Spec-First #4: 5 existing task-owned remote files at window start -> 0 uploads, 0 runs, immediate abort."""
    cfg = _make_config(tmp_path, ("c1",))
    initial = {f"ak_st_existing_{i}.tmp": b"x" for i in range(5)}
    transport = FakeRemoteTransport(initial_files=initial)

    res = run_window(cfg, transport)

    assert res.ok is False
    assert res.stop_reason == "remote_file_limit_exceeded"
    assert not any(op in ("upload", "run", "delete") for op, _ in transport.calls)
    assert len(res.remote_residuals) == 5
    events = _read_audit(cfg.resolved_audit_log)
    assert events[-1]["event"] == "window_aborted"
    assert events[-1]["stop_reason"] == "remote_file_limit_exceeded"


@pytest.mark.parametrize(
    ("trigger_id", "http_status", "output"),
    [
        ("http_429", 429, "Too Many Requests"),
        ("kw_rate_limit", 200, "API Error: rate limit exceeded"),
        ("kw_quota", 200, "daily quota exhausted"),
        ("kw_cn_frequent", 200, "请求过于频繁，请稍后重试"),
        ("kw_cn_cap", 200, "已达到每日调用上限"),
    ],
)
def test_ce5_rate_limit_stops_without_retry_and_rerun_skips_completed_with_zero_remote_calls(
    tmp_path: Path, trigger_id: str, http_status: int, output: str
) -> None:
    """Spec-First #5: chunk k rate-limit stops immediately (0 retries, k+1 skipped); rerun has 0 remote calls for 1..k-1."""
    case_dir = tmp_path / trigger_id
    cfg = _make_config(case_dir, ("c1", "c2", "c3"))
    c2_attempts = 0

    def _rate_limit_on_c2(tr: FakeRemoteTransport, _ext: str, remote_cfg: str, _n: int) -> RemoteRunResult:
        nonlocal c2_attempts
        cid = remote_cfg.removeprefix(cfg.task_prefix).removesuffix(".config.json")
        if cid == "c2":
            c2_attempts += 1
            return RemoteRunResult(ok=False, http_status=http_status, output=output, error=output)
        chunk = next(c for c in cfg.chunks if c.chunk_id == cid)
        pq_b, res_b = _valid_chunk_artifacts(chunk)
        tr.files[f"{cfg.task_prefix}{cid}.parquet"] = pq_b
        tr.files[f"{cfg.task_prefix}{cid}.result.json"] = res_b
        return RemoteRunResult(ok=True, http_status=200)

    tr1 = FakeRemoteTransport(run_hook=_rate_limit_on_c2)
    res1 = run_window(cfg, tr1)

    assert res1.ok is False
    assert res1.stop_reason == "rate_limited"
    assert res1.completed_chunks == ["c1"]
    assert res1.failed_chunks == ["c2"]
    assert c2_attempts == 1
    assert tr1.ops_for_chunk("c3") == []
    assert _read_audit(cfg.resolved_audit_log)[-1]["event"] == "window_aborted"

    # Rerun exact same command on the surviving remote state from Run 1.
    tr2 = FakeRemoteTransport(initial_files=dict(tr1.files))
    res2 = run_window(cfg, tr2)

    assert res2.ok is True
    assert res2.skipped_chunks == ["c1"]
    assert res2.completed_chunks == ["c2", "c3"]
    assert tr2.ops_for_chunk("c1") == []
    assert tr2.files == {}
    assert _read_audit(cfg.resolved_audit_log)[-1]["event"] == "window_complete"


def test_ce6_consecutive_failures_recheck_gate_and_record_unknown_cost(tmp_path: Path) -> None:
    """Spec-First #6: consecutive execution failures re-inventory gate before retry, stop at limit, and log unknown cost."""
    cfg = _make_config(tmp_path, ("c1", "c2"), max_consecutive_failures=2)

    def _always_fail(_tr: FakeRemoteTransport, _ext: str, _cfg: str, _n: int) -> RemoteRunResult:
        return RemoteRunResult(ok=False, http_status=500, output="kernel crashed", error="kernel crashed")

    transport = FakeRemoteTransport(run_hook=_always_fail)
    res = run_window(cfg, transport)

    assert res.ok is False
    assert res.stop_reason == "max_consecutive_failures_reached"
    assert transport.run_calls == 2
    # 1 initial gate + 2 pre-attempt gates (attempt 1 & retry attempt 2) + 1 finalize audit = 4 list calls.
    assert transport.list_calls == 4
    assert transport.ops_for_chunk("c2") == []
    events = _read_audit(cfg.resolved_audit_log)
    failed_events = [e for e in events if e["event"] == "chunk_failed"]
    assert len(failed_events) == 2
    for ev in failed_events:
        assert ev["api_calls"] == "unknown"
        assert ev["api_raw_rows"] == "unknown"
        assert ev["started_at_utc"] and ev["finished_at_utc"]
    assert events[-1]["event"] == "window_aborted"
    assert events[-1]["stop_reason"] == "max_consecutive_failures_reached"


def test_ce7_resume_after_local_commit_before_remote_delete_cleans_without_rerunning(tmp_path: Path) -> None:
    """Spec-First #7: chunk k committed locally before remote delete -> rerun deletes leftovers without running extractor, then runs k+1."""
    cfg = _make_config(tmp_path, ("c1", "c2", "c3"))
    # c1: fully done (local verified, no remote files).
    pq1, res1 = _valid_chunk_artifacts(cfg.chunks[0])
    p1_pq, p1_res = cfg.local_paths_for("c1")
    p1_pq.parent.mkdir(parents=True, exist_ok=True)
    p1_pq.write_bytes(pq1)
    p1_res.write_bytes(res1)
    # c2: locally verified, but remote files remain (interrupted before delete).
    pq2, res2 = _valid_chunk_artifacts(cfg.chunks[1])
    p2_pq, p2_res = cfg.local_paths_for("c2")
    p2_pq.parent.mkdir(parents=True, exist_ok=True)
    p2_pq.write_bytes(pq2)
    p2_res.write_bytes(res2)
    initial_remote = {
        "ak_st_c2.parquet": pq2,
        "ak_st_c2.result.json": res2,
        "ak_st_c2.config.json": cfg.chunks[1].canonical_config_bytes(),
    }
    transport = FakeRemoteTransport(initial_files=initial_remote)
    res = run_window(cfg, transport)

    assert res.ok is True
    assert res.skipped_chunks == ["c1"]
    assert res.resume_cleaned_chunks == ["c2"]
    assert res.completed_chunks == ["c3"]
    assert transport.ops_for_chunk("c1") == []
    c2_ops = [op for op, _ in transport.ops_for_chunk("c2")]
    assert "upload" not in c2_ops and "run" not in c2_ops
    assert c2_ops.count("delete") == 3
    assert max(i for i, op in enumerate(c2_ops) if op == "download") < min(i for i, op in enumerate(c2_ops) if op == "delete")
    assert [op for op, _ in transport.ops_for_chunk("c3")].count("run") == 1
    assert transport.files == {}
    assert _read_audit(cfg.resolved_audit_log)[-1]["event"] == "window_complete"


def test_ce8_protected_open_notebook_never_deleted_and_not_flagged_as_residual(tmp_path: Path) -> None:
    """Spec-First #8: protected open notebook is never deleted and never triggers residual failure."""
    open_nb = "ak_st_open_in_browser.ipynb"
    cfg = _make_config(tmp_path, ("c1",), protected_remote_names=frozenset({open_nb}))
    transport = FakeRemoteTransport(initial_files={open_nb: b"{}"})

    res = run_window(cfg, transport)

    assert res.ok is True
    assert res.remote_residuals == []
    assert open_nb in transport.files
    assert ("delete", open_nb) not in transport.calls
    assert _read_audit(cfg.resolved_audit_log)[-1]["event"] == "window_complete"


def test_ce9_residual_task_file_at_window_end_fails_even_when_all_chunks_succeed(tmp_path: Path) -> None:
    """Spec-First #9: leftover unprotected task-owned remote file at finalize forces ok=False and lists residuals."""
    cfg = _make_config(tmp_path, ("c1",))

    def _run_and_drop_stray(tr: FakeRemoteTransport, _ext: str, remote_cfg: str, _n: int) -> RemoteRunResult:
        pq_b, res_b = _valid_chunk_artifacts(cfg.chunks[0])
        tr.files["ak_st_c1.parquet"] = pq_b
        tr.files["ak_st_c1.result.json"] = res_b
        tr.files["ak_st_stray_temp.csv"] = b"leak"
        return RemoteRunResult(ok=True, http_status=200)

    transport = FakeRemoteTransport(run_hook=_run_and_drop_stray)
    res = run_window(cfg, transport)

    assert res.completed_chunks == ["c1"]
    assert res.ok is False
    assert res.stop_reason == "remote_residuals_remaining"
    assert res.remote_residuals == ["ak_st_stray_temp.csv"]
    events = _read_audit(cfg.resolved_audit_log)
    assert events[-1]["event"] == "window_aborted"
    assert events[-1]["remote_residuals"] == ["ak_st_stray_temp.csv"]


def test_gate_errors_unexpected_residuals_and_retry_recovery(tmp_path: Path) -> None:
    """Pre-chunk gate fails closed on list_remote errors & unexpected prefixes; single transient failure recovers on retry."""
    cfg = _make_config(tmp_path / "list_err", ("c1",))
    tr_err = FakeRemoteTransport(list_hook=lambda _tr, _n: (_ for _ in ()).throw(RuntimeError("network down")))
    res_err = run_window(cfg, tr_err)
    assert res_err.ok is False
    assert res_err.stop_reason == "remote_list_failed"
    assert not any(op in ("upload", "run") for op, _ in tr_err.calls)

    cfg_unexp = _make_config(tmp_path / "unexp", ("c1",), unexpected_prefixes=("legacy_jq_",))
    tr_unexp = FakeRemoteTransport(initial_files={"legacy_jq_old.parquet": b"1"})
    res_unexp = run_window(cfg_unexp, tr_unexp)
    assert res_unexp.ok is False
    assert res_unexp.stop_reason == "unexpected_remote_residuals"
    assert not any(op in ("upload", "run") for op, _ in tr_unexp.calls)

    # Single transient failure on c1 attempt 1 recovers on attempt 2 and resets consecutive_failures to 0.
    cfg_retry = _make_config(tmp_path / "retry", ("c1", "c2"), max_consecutive_failures=2)
    seen: dict[str, int] = {}

    def _flaky_once(tr: FakeRemoteTransport, _ext: str, remote_cfg: str, _n: int) -> RemoteRunResult:
        cid = remote_cfg.removeprefix(cfg_retry.task_prefix).removesuffix(".config.json")
        seen[cid] = seen.get(cid, 0) + 1
        if seen[cid] == 1:
            return RemoteRunResult(ok=False, http_status=503, error="transient")
        chunk = next(c for c in cfg_retry.chunks if c.chunk_id == cid)
        pq_b, res_b = _valid_chunk_artifacts(chunk)
        tr.files[f"{cfg_retry.task_prefix}{cid}.parquet"] = pq_b
        tr.files[f"{cfg_retry.task_prefix}{cid}.result.json"] = res_b
        return RemoteRunResult(ok=True, http_status=200)

    tr_retry = FakeRemoteTransport(run_hook=_flaky_once)
    res_retry = run_window(cfg_retry, tr_retry)
    assert res_retry.ok is True
    assert res_retry.completed_chunks == ["c1", "c2"]


def test_dry_run_egress_hook_and_cli_run_window(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """--dry-run makes 0 remote calls; failing egress_check aborts pre-window; CLI run-window returns exact exit codes."""
    cfg = _make_config(tmp_path, ("c1", "c2"))
    pq1, res1 = _valid_chunk_artifacts(cfg.chunks[0])
    p1_pq, p1_res = cfg.local_paths_for("c1")
    p1_pq.parent.mkdir(parents=True, exist_ok=True)
    p1_pq.write_bytes(pq1)
    p1_res.write_bytes(res1)

    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "dataset": cfg.dataset,
                "task_prefix": cfg.task_prefix,
                "remote_extractor": cfg.remote_extractor,
                "expected_columns": list(cfg.expected_columns),
                "chunks": [{"chunk_id": c.chunk_id, "config": c.config} for c in cfg.chunks],
            }
        ),
        encoding="utf-8",
    )

    tr_dry = FakeRemoteTransport()
    rc_dry = main(["run-window", "--manifest", str(manifest), "--work-dir", str(tmp_path), "--dry-run"], transport=tr_dry)
    out_dry = json.loads(capsys.readouterr().out)
    assert rc_dry == 0
    assert tr_dry.calls == []
    assert out_dry["dry_run"] is True
    assert out_dry["skipped_chunks"] == ["c1"]
    assert out_dry["planned_chunks"] == ["c2"]

    tr_egress = FakeRemoteTransport()
    rc_egress = main(
        ["run-window", "--manifest", str(manifest), "--work-dir", str(tmp_path)],
        transport=tr_egress,
        egress_check=lambda: EgressCheckResult(ok=False, rule="PROXY", detail="not DIRECT"),
    )
    out_egress = json.loads(capsys.readouterr().out)
    assert rc_egress == 1
    assert out_egress["stop_reason"] == "egress_check_failed"
    assert tr_egress.calls == []

    tr_ok = FakeRemoteTransport()
    rc_ok = main(
        ["run-window", "--manifest", str(manifest), "--work-dir", str(tmp_path)],
        transport=tr_ok,
        egress_check=lambda: EgressCheckResult(ok=True, rule="DIRECT"),
    )
    out_ok = json.loads(capsys.readouterr().out)
    assert rc_ok == 0
    assert out_ok["ok"] is True
    assert out_ok["skipped_chunks"] == ["c1"]
    assert out_ok["completed_chunks"] == ["c2"]


def test_clash_direct_egress_check_and_subprocess_transport_offline(tmp_path: Path) -> None:
    """Clash DIRECT check (mode + active chain + rule priority) and SubprocessJqTransport work offline."""
    def _mock_fetch(mode: str, connections: list[dict[str, Any]], rules: list[dict[str, Any]] | None = None, global_now: str = "Proxy") -> Callable[[str, dict[str, str], float], Any]:
        def _fetch(url: str, _h: dict[str, str], _t: float) -> Any:
            if url.endswith("/configs"):
                return {"mode": mode}
            if url.endswith("/connections"):
                return {"connections": connections}
            if url.endswith("/proxies/GLOBAL"):
                return {"now": global_now}
            return {"rules": rules or []}
        return _fetch

    assert make_clash_direct_egress_check(
        "http://127.0.0.1:9090",
        fetch_json=_mock_fetch("rule", [{"metadata": {"host": "www.joinquant.com"}, "chains": ["DIRECT"]}]),
    )().ok is True

    res_proxy = make_clash_direct_egress_check(
        "http://127.0.0.1:9090",
        fetch_json=_mock_fetch("rule", [{"metadata": {"host": "data.joinquant.com"}, "chains": ["HK-Node", "Proxy"]}]),
    )()
    assert res_proxy.ok is False and "Non-DIRECT" in res_proxy.detail

    # Rule mode with clean DIRECT rule passes; global mode with Proxy fails closed even if /rules has DIRECT.
    direct_rules = [{"type": "DOMAIN-SUFFIX", "payload": "joinquant.com", "proxy": "DIRECT"}]
    assert make_clash_direct_egress_check("http://127.0.0.1:9090", fetch_json=_mock_fetch("rule", [], direct_rules))().ok is True
    assert make_clash_direct_egress_check("http://127.0.0.1:9090", fetch_json=_mock_fetch("global", [], direct_rules, global_now="Proxy"))().ok is False
    assert make_clash_direct_egress_check("http://127.0.0.1:9090", fetch_json=_mock_fetch("global", [], direct_rules, global_now="DIRECT"))().ok is True
    assert make_clash_direct_egress_check("http://127.0.0.1:9090", fetch_json=_mock_fetch("direct", []))().ok is True

    # Earlier unevaluable non-DIRECT rule (e.g. RULE-SET / GEOSITE) must fail closed rather than skipping to DIRECT.
    ambiguous_rules = [
        {"type": "RULE-SET", "payload": "proxy_set", "proxy": "HK-Proxy"},
        {"type": "DOMAIN-SUFFIX", "payload": "joinquant.com", "proxy": "DIRECT"},
    ]
    res_amb = make_clash_direct_egress_check("http://127.0.0.1:9090", fetch_json=_mock_fetch("rule", [], ambiguous_rules))()
    assert res_amb.ok is False and "unevaluable" in res_amb.detail

    # Fail-closed when runner_script does not exist.
    missing_tr = SubprocessJqTransport(tmp_path / "missing_runner.py")
    assert isinstance(missing_tr, RemoteTransport)
    with pytest.raises(TransportError, match="not configured or does not exist"):
        missing_tr.list_remote()

    # SubprocessJqTransport dispatches expected ops via injected command_runner.
    runner_file = tmp_path / "fake_runner.py"
    runner_file.write_text("# stub\n", encoding="utf-8")
    seen_cmds: list[list[str]] = []

    def _fake_cmd(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        seen_cmds.append(cmd)
        op = cmd[cmd.index("--op") + 1]
        if op == "list":
            return subprocess.CompletedProcess(cmd, 0, json.dumps({"files": ["a.py"]}), "")
        if op == "run":
            return subprocess.CompletedProcess(cmd, 1, json.dumps({"ok": False, "http_status": 429, "output": "rate limit"}), "")
        if op == "download":
            dest = Path(cmd[cmd.index("--dest") + 1])
            dest.write_bytes(b"payload")
            return subprocess.CompletedProcess(cmd, 0, json.dumps({"ok": True}), "")
        return subprocess.CompletedProcess(cmd, 0, json.dumps({"ok": True}), "")

    sub_tr = SubprocessJqTransport(runner_file, session="tmpalign", cdp_port="9222", command_runner=_fake_cmd)
    assert sub_tr.list_remote() == ["a.py"]
    sub_tr.upload_bytes("ak_st_c1.config.json", b"{}")
    run_res = sub_tr.run_extractor("extract.py", "ak_st_c1.config.json", notebook_name="roll.ipynb")
    assert run_res.ok is False and run_res.http_status == 429
    dl_dest = tmp_path / "dl.bin"
    sub_tr.download_file("ak_st_c1.parquet", dl_dest)
    assert dl_dest.read_bytes() == b"payload"
    sub_tr.delete_remote("ak_st_c1.config.json")
    assert all("--cdp" in c and "9222" in c for c in seen_cmds)


def test_r1_p0_1_resume_preserves_different_remote_result(tmp_path: Path) -> None:
    """NERE-3650 Gate 1 R1 P0-1: resume cleanup verifies remote identity and preserves mismatched remote artifacts."""
    cfg = _make_config(tmp_path, ("c1",))
    chunk = cfg.chunks[0]
    local = _valid_chunk_artifacts(chunk)
    for path, data in zip(cfg.local_paths_for("c1"), local):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    other = _valid_chunk_artifacts(chunk, rows=[{"instrument_id": "X", "trade_date": "2024-01-02"}])
    files = dict(zip(cfg.remote_names_for("c1"), (*other, chunk.canonical_config_bytes())))
    transport = FakeRemoteTransport(initial_files=files)
    assert not run_window(cfg, transport).ok
    assert transport.delete_calls == 0
    assert transport.files == files


def test_r1_p0_2_gate_checks_peak_before_upload_and_caps_max_remote_files(tmp_path: Path) -> None:
    """NERE-3650 Gate 1 R1 P0-2: pre-chunk gate counts peak files incl. protected task notebook & rejects max_remote_files > 4."""
    with pytest.raises(ValueError, match="bounds"):
        _make_config(tmp_path, ("c1",), max_remote_files=5)
    extractor, notebook = "ak_st_extract.py", "ak_st_roll.ipynb"
    cfg = _make_config(
        tmp_path, ("c1",), remote_extractor=extractor, rolling_notebook=notebook,
        protected_remote_names=frozenset({notebook}),
    )
    transport = FakeRemoteTransport(initial_files={extractor: b"py", notebook: b"nb"})
    result = run_window(cfg, transport)
    assert result.stop_reason == "remote_file_limit_exceeded"
    assert not any(op in ("upload", "run") for op, _ in transport.calls)


def test_r1_p0_3_chunk_publication_never_exposes_half_a_pair_and_recovers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """NERE-3650 Gate 1 R1/R2/R3 P0-3: single-hop staging->local atomic commit preserves staging on error and recovers with 0 re-runs."""
    import os

    cfg = _make_config(tmp_path, ("c1",))  # default max_consecutive_failures=2
    chunk_dir = cfg.local_chunk_dir("c1")
    staging_dir = cfg.staging_chunk_dir("c1")
    parquet, sidecar = cfg.local_paths_for("c1")
    replace = os.replace
    visible: list[tuple[bool, bool]] = []
    destinations: list[Path] = []

    def fail_chunk_dir(source: Path, destination: Path) -> None:
        destinations.append(Path(destination))
        visible.append((parquet.is_file(), sidecar.is_file()))
        if Path(destination) == chunk_dir:
            raise OSError("synthetic publish failure")
        replace(source, destination)

    monkeypatch.setattr(os, "replace", fail_chunk_dir)
    transport = FakeRemoteTransport()
    result = run_window(cfg, transport)
    assert all(p == s for p, s in visible), visible
    assert destinations == [chunk_dir]
    assert parquet not in destinations and sidecar not in destinations
    assert not (tmp_path / "_verified").exists()
    assert parquet.is_file() is False and sidecar.is_file() is False
    assert staging_dir.is_dir()
    assert result.ok is False
    assert (result.stop_reason or "").startswith("local_publish_failed:")
    assert transport.delete_calls == 0
    assert sum(1 for op, _ in transport.calls if op == "upload") == 1
    assert transport.run_calls == 1

    # Recovery run publishes directly from staging_dir with 0 new upload/run and cleans remote.
    monkeypatch.setattr(os, "replace", replace)
    res2 = run_window(cfg, transport)
    assert res2.ok is True
    assert parquet.is_file() and sidecar.is_file()
    assert not staging_dir.exists()
    assert not (tmp_path / "_verified").exists()
    assert sum(1 for op, _ in transport.calls if op == "upload") == 1
    assert transport.run_calls == 1
    assert res2.resume_cleaned_chunks == ["c1"]
    assert transport.files == {}


def test_r1_p0_4_quota_in_runner_stderr_stops_on_first_attempt(tmp_path: Path) -> None:
    """NERE-3650 Gate 1 R1 P0-4: stderr rate-limit signal is not masked by JSON output/error fields."""
    cfg = _make_config(tmp_path, ("c1", "c2"))
    script = tmp_path / "runner.py"
    script.touch()

    def command(cmd: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        output = json.dumps({"output": "kernel output", "error": "kernel failed"})
        return subprocess.CompletedProcess(cmd, 1, output, "rate limit")

    adapter = SubprocessJqTransport(script, command_runner=command)
    transport = FakeRemoteTransport(run_hook=lambda _, extractor, config, n: adapter.run_extractor(extractor, config))
    assert run_window(cfg, transport).stop_reason == "rate_limited"
    assert transport.run_calls == 1
    assert transport.ops_for_chunk("c2") == []


def test_r1_p1_1_window_finishes_with_own_extractor(tmp_path: Path) -> None:
    """NERE-3650 Gate 1 R1 P1-1: task-prefixed own extractor is cleaned on successful completion."""
    extractor = "ak_st_extract.py"
    cfg = _make_config(tmp_path, ("c1",), remote_extractor=extractor)
    transport = FakeRemoteTransport(initial_files={extractor: b"py"})
    assert run_window(cfg, transport).ok
    assert transport.files == {}


def test_r1_p1_2_invalid_utf8_sidecar_aborts_with_validation_reason(tmp_path: Path) -> None:
    """NERE-3650 Gate 1 R1 P1-2: non-UTF-8 remote and local sidecars enter standard validation failure path."""
    cfg = _make_config(tmp_path / "remote_bad", ("c1",))

    def bad_result(transport: FakeRemoteTransport, *_: Any) -> RemoteRunResult:
        parquet, _ = _valid_chunk_artifacts(cfg.chunks[0])
        names = cfg.remote_names_for("c1")
        transport.files.update({names[0]: parquet, names[1]: bytes([255])})
        return RemoteRunResult(ok=True)

    transport = FakeRemoteTransport(run_hook=bad_result)
    result = run_window(cfg, transport)
    assert not result.ok and (result.stop_reason or "").startswith("validation_failed:")
    assert transport.delete_calls == 0
    assert _read_audit(cfg.resolved_audit_log)[-1]["stop_reason"] == result.stop_reason

    # Local pre-check also tolerates a corrupted non-UTF-8 local sidecar without crashing.
    cfg_local = _make_config(tmp_path / "local_bad", ("c1",))
    lpq, lres = cfg_local.local_paths_for("c1")
    lpq.parent.mkdir(parents=True, exist_ok=True)
    lpq.write_bytes(b"corrupt")
    lres.write_bytes(bytes([255]))
    assert run_window(cfg_local, FakeRemoteTransport()).ok is True


def test_r1_p1_3_staging_setup_failure_is_audited_as_abort(tmp_path: Path) -> None:
    """NERE-3650 Gate 1 R1 P1-3: local staging setup failure is audited as window_aborted, never window_complete."""
    cfg = _make_config(tmp_path, ("c1",))
    (tmp_path / "_staging").write_text("not a directory", encoding="utf-8")
    try:
        run_window(cfg, FakeRemoteTransport())
    except OSError:
        pass
    record = _read_audit(cfg.resolved_audit_log)[-1]
    assert record["event"] == "window_aborted"
    assert record["ok"] is False and record["stop_reason"]


def test_r1_p1_4_manifest_cannot_publish_empty_chunk(tmp_path: Path) -> None:
    """NERE-3650 Gate 1 R1 P1-4: manifest allow_empty=True cannot bypass mandatory non-empty validation."""
    manifest = tmp_path / "window.json"
    manifest.write_text(json.dumps({
        "dataset": "demo", "task_prefix": "ak_st_", "remote_extractor": "x.py",
        "chunks": [{"chunk_id": "c1", "config": {}, "allow_empty": True}],
    }), encoding="utf-8")

    def empty_result(transport: FakeRemoteTransport, *_: Any) -> RemoteRunResult:
        parquet, sidecar = _valid_chunk_artifacts(ChunkSpec("c1", {}), rows=[])
        transport.files.update({"ak_st_c1.parquet": parquet, "ak_st_c1.result.json": sidecar})
        return RemoteRunResult(ok=True)

    transport = FakeRemoteTransport(run_hook=empty_result)
    rc = main(["run-window", "--manifest", str(manifest), "--work-dir", str(tmp_path)], transport=transport)
    assert rc != 0 and transport.delete_calls == 0


@pytest.mark.parametrize("with_config", [False, True], ids=["without_config", "with_config"])
def test_nere3667_ce1_existing_valid_remote_pair_recovers_without_upload_or_run(
    tmp_path: Path, with_config: bool
) -> None:
    """NERE-3667 #1: valid paired remote artifacts recover via download+verify+publish before deleting exact existing subset."""
    extractor = "ak_st_extract.py"
    cfg = _make_config(tmp_path, ("c1", "c2"), remote_extractor=extractor)
    pq1, res1 = _valid_chunk_artifacts(cfg.chunks[0], api_calls=5, api_raw_rows=250)
    initial: dict[str, bytes] = {
        extractor: b"# extractor",
        "ak_st_c1.parquet": pq1,
        "ak_st_c1.result.json": res1,
    }
    expected_cleaned = ["ak_st_c1.parquet", "ak_st_c1.result.json"]
    if with_config:
        initial["ak_st_c1.config.json"] = cfg.chunks[0].canonical_config_bytes()
        expected_cleaned.append("ak_st_c1.config.json")

    checked_before_delete: list[str] = []

    def _assert_published_before_delete(_tr: FakeRemoteTransport, remote_name: str, _count: int) -> None:
        if remote_name in expected_cleaned:
            pq_path, res_path = cfg.local_paths_for("c1")
            assert pq_path.read_bytes() == pq1
            assert res_path.read_bytes() == res1
            checked_before_delete.append(remote_name)

    transport = FakeRemoteTransport(initial_files=initial, delete_hook=_assert_published_before_delete)
    res = run_window(cfg, transport)

    assert res.ok is True
    assert checked_before_delete == expected_cleaned
    assert res.completed_chunks == ["c1", "c2"]
    assert res.remote_residuals == []
    assert transport.files == {}
    c1_ops = transport.ops_for_chunk("c1")
    assert not any(op in ("upload", "run") for op, _ in c1_ops)
    dl_idx = [i for i, (op, _) in enumerate(c1_ops) if op == "download"]
    del_idx = [i for i, (op, _) in enumerate(c1_ops) if op == "delete"]
    assert len(dl_idx) == 2 and len(del_idx) == len(expected_cleaned)
    assert max(dl_idx) < min(del_idx)
    assert [target for op, target in c1_ops if op == "delete"] == expected_cleaned
    assert [op for op, _ in transport.ops_for_chunk("c2")].count("run") == 1
    p1_pq, p1_res = cfg.local_paths_for("c1")
    assert p1_pq.read_bytes() == pq1 and p1_res.read_bytes() == res1
    events = _read_audit(cfg.resolved_audit_log)
    rec_ev = next(e for e in events if e["event"] == "chunk_resume_recovered" and e["chunk_id"] == "c1")
    assert rec_ev["rows"] == 1
    assert rec_ev["api_calls"] == 5
    assert rec_ev["api_raw_rows"] == 250
    assert rec_ev["cleaned_remote_files"] == expected_cleaned
    assert events[-1]["event"] == "window_complete"


@pytest.mark.parametrize(
    ("case_id", "overrides", "expected_reason"),
    [
        ("sha256_mismatch", {"sha256": "0" * 64}, "parquet_sha256_mismatch"),
        ("config_sha256_mismatch", {"config_sha256": "f" * 64}, "config_sha256_mismatch"),
    ],
)
def test_nere3667_ce2_corrupt_or_mismatched_remote_pair_fails_closed_with_zero_deletes(
    tmp_path: Path, case_id: str, overrides: dict[str, Any], expected_reason: str
) -> None:
    """NERE-3667 #2: corrupt/mismatched paired remote artifacts -> 0 upload, 0 run, 0 delete, remote preserved."""
    cfg = _make_config(tmp_path / case_id, ("c1", "c2"))
    pq1, res1 = _valid_chunk_artifacts(cfg.chunks[0], sidecar_overrides=overrides)
    initial = {
        "ak_st_c1.parquet": pq1,
        "ak_st_c1.result.json": res1,
    }
    transport = FakeRemoteTransport(initial_files=initial)
    res = run_window(cfg, transport)

    assert res.ok is False
    assert res.stop_reason == f"resume_validation_failed:{expected_reason}"
    assert not any(op in ("upload", "run", "delete") for op, _ in transport.calls)
    assert transport.files == initial
    assert not cfg.dataset_dir.exists() or list(cfg.dataset_dir.iterdir()) == []
    assert not cfg.staging_chunk_dir("c1").exists()
    assert transport.ops_for_chunk("c2") == []
    events = _read_audit(cfg.resolved_audit_log)
    fail_ev = next(e for e in events if e["event"] == "chunk_failed" and e["chunk_id"] == "c1")
    assert fail_ev["status"] == "resume_validation_failed"
    assert fail_ev["remaining_remote_files"] == ["ak_st_c1.parquet", "ak_st_c1.result.json"]
    assert events[-1]["event"] == "window_aborted"
    assert events[-1]["stop_reason"] == f"resume_validation_failed:{expected_reason}"


@pytest.mark.parametrize(
    ("case_id", "present_name"),
    [
        ("parquet_only", "ak_st_c1.parquet"),
        ("result_only", "ak_st_c1.result.json"),
    ],
)
def test_nere3667_ce3_partial_remote_artifact_fails_closed_with_zero_ops(
    tmp_path: Path, case_id: str, present_name: str
) -> None:
    """NERE-3667 #3: half-pair remote artifact -> 0 upload, 0 run, 0 download, 0 delete, immediate fail-closed."""
    cfg = _make_config(tmp_path / case_id, ("c1", "c2"))
    pq1, res1 = _valid_chunk_artifacts(cfg.chunks[0])
    payload = pq1 if present_name.endswith(".parquet") else res1
    initial = {present_name: payload}
    transport = FakeRemoteTransport(initial_files=initial)
    res = run_window(cfg, transport)

    assert res.ok is False
    assert res.stop_reason == "resume_partial_remote_artifacts"
    assert not any(op in ("upload", "run", "download", "delete") for op, _ in transport.calls)
    assert transport.files == initial
    assert not cfg.dataset_dir.exists() or list(cfg.dataset_dir.iterdir()) == []
    events = _read_audit(cfg.resolved_audit_log)
    fail_ev = next(e for e in events if e["event"] == "chunk_failed" and e["chunk_id"] == "c1")
    assert fail_ev["status"] == "resume_partial_remote_artifacts"
    assert fail_ev["remaining_remote_files"] == [present_name]
    assert events[-1]["event"] == "window_aborted"
    assert events[-1]["stop_reason"] == "resume_partial_remote_artifacts"


def test_nere3667_ce4_retry_self_heals_when_first_attempt_wrote_valid_pair_before_timeout(
    tmp_path: Path,
) -> None:
    """NERE-3667 #4: attempt 1 writes valid pair then returns HTTP 503 -> attempt 2 recovers with 0 repeat run."""
    cfg = _make_config(tmp_path, ("c1", "c2"), max_consecutive_failures=2)

    def _write_then_503(tr: FakeRemoteTransport, _ext: str, remote_cfg: str, _n: int) -> RemoteRunResult:
        cid = remote_cfg.removeprefix(cfg.task_prefix).removesuffix(".config.json")
        chunk = next(c for c in cfg.chunks if c.chunk_id == cid)
        pq_b, res_b = _valid_chunk_artifacts(chunk)
        tr.files[f"{cfg.task_prefix}{cid}.parquet"] = pq_b
        tr.files[f"{cfg.task_prefix}{cid}.result.json"] = res_b
        if cid == "c1":
            return RemoteRunResult(ok=False, http_status=503, error="gateway timeout after write")
        return RemoteRunResult(ok=True, http_status=200)

    transport = FakeRemoteTransport(run_hook=_write_then_503)
    res = run_window(cfg, transport)

    assert res.ok is True
    assert res.completed_chunks == ["c1", "c2"]
    assert transport.files == {}
    c1_ops = transport.ops_for_chunk("c1")
    assert [op for op, _ in c1_ops].count("upload") == 1
    assert [op for op, _ in c1_ops].count("run") == 1
    assert [op for op, _ in c1_ops].count("delete") == 3
    events = _read_audit(cfg.resolved_audit_log)
    assert any(e["event"] == "chunk_resume_recovered" and e["chunk_id"] == "c1" and e["attempt"] == 2 for e in events)
    assert events[-1]["event"] == "window_complete"


def test_nere3667_ce5_config_only_remote_leftover_runs_normal_extraction(tmp_path: Path) -> None:
    """NERE-3667 #5: remote config-only leftover (no parquet/result) executes normal upload + run + cleanup."""
    cfg = _make_config(tmp_path, ("c1", "c2"))
    transport = FakeRemoteTransport(initial_files={"ak_st_c1.config.json": b'{"stale":true}'})
    res = run_window(cfg, transport)

    assert res.ok is True
    assert res.completed_chunks == ["c1", "c2"]
    assert transport.files == {}
    c1_ops = transport.ops_for_chunk("c1")
    assert [op for op, _ in c1_ops].count("upload") == 1
    assert [op for op, _ in c1_ops].count("run") == 1
    assert [op for op, _ in c1_ops].count("delete") == 3
    events = _read_audit(cfg.resolved_audit_log)
    assert any(e["event"] == "chunk_complete" and e["chunk_id"] == "c1" for e in events)
    assert events[-1]["event"] == "window_complete"


@pytest.mark.parametrize(
    ("mode", "expected_ok", "expected_stop", "expected_downloads"),
    [
        ("rate_limit_429", False, "rate_limited", 1),
        ("transient_then_ok", True, None, 3),
        ("exhaust_retries", False, "max_consecutive_failures_reached", 2),
    ],
)
def test_nere3667_resume_download_errors_never_delete_or_fallback_to_run(
    tmp_path: Path, mode: str, expected_ok: bool, expected_stop: str | None, expected_downloads: int
) -> None:
    """Case A download transport/rate-limit errors never delete remote files and never bypass validation to run_extractor."""
    cfg = _make_config(tmp_path / mode, ("c1",), max_consecutive_failures=2)
    pq1, res1 = _valid_chunk_artifacts(cfg.chunks[0])
    initial = {"ak_st_c1.parquet": pq1, "ak_st_c1.result.json": res1}

    def _dl_hook(tr: FakeRemoteTransport, remote_name: str, dest: Path, count: int) -> None:
        if mode == "rate_limit_429":
            raise TransportError("HTTP 429 Too Many Requests", http_status=429)
        if mode == "transient_then_ok" and count == 1:
            raise TransportError("connection reset", http_status=503)
        if mode == "exhaust_retries":
            raise TransportError("socket timeout", http_status=503)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(tr.files[remote_name])

    transport = FakeRemoteTransport(initial_files=initial, download_hook=_dl_hook)
    res = run_window(cfg, transport)

    assert res.ok is expected_ok
    assert res.stop_reason == expected_stop
    assert transport.download_calls == expected_downloads
    assert not any(op in ("upload", "run") for op, _ in transport.calls)
    if expected_ok:
        assert transport.files == {}
        assert res.completed_chunks == ["c1"]
    else:
        assert transport.delete_calls == 0
        assert transport.files == initial
        assert not cfg.staging_chunk_dir("c1").exists()


def test_nere3667_resume_pair_at_4_file_cap_without_config_does_not_false_reject(tmp_path: Path) -> None:
    """Case A with 4 existing task files (extractor + protected notebook + pq + res, no config) recovers cleanly."""
    extractor, notebook = "ak_st_extract.py", "ak_st_roll.ipynb"
    cfg = _make_config(
        tmp_path,
        ("c1",),
        remote_extractor=extractor,
        rolling_notebook=notebook,
        protected_remote_names=frozenset({notebook}),
    )
    pq1, res1 = _valid_chunk_artifacts(cfg.chunks[0])
    transport = FakeRemoteTransport(
        initial_files={
            extractor: b"py",
            notebook: b"nb",
            "ak_st_c1.parquet": pq1,
            "ak_st_c1.result.json": res1,
        }
    )
    res = run_window(cfg, transport)
    assert res.ok is True
    assert res.completed_chunks == ["c1"]
    assert not any(op in ("upload", "run") for op, _ in transport.calls)
    assert sorted(transport.files) == [notebook]


# ---- NERE-3676 C4/C5: Real AF_UNIX Clash controller support & missing AF_UNIX fail-closed ----


@contextmanager
def _unix_clash_stub(
    routes: dict[str, tuple[int, Any] | str],
    *,
    delay_s: float = 0.0,
) -> Iterator[tuple[Path, list[tuple[str, str | None]]]]:
    """Run a temporary AF_UNIX HTTP stub mimicking Clash external-controller endpoints."""
    recorded: list[tuple[str, str | None]] = []

    class _Handler(BaseHTTPRequestHandler):
        def address_string(self) -> str:
            return "unix"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:  # noqa: N802
            recorded.append((self.path, self.headers.get("Authorization")))
            if delay_s > 0:
                time.sleep(delay_s)
            action = routes.get(self.path)
            if action == "disconnect":
                self.close_connection = True
                return
            if action == "malformed_http":
                self.wfile.write(b"NOT_HTTP_GARBAGE\r\n")
                self.wfile.flush()
                self.close_connection = True
                return
            if action == "bad_json":
                body = b"{not-valid-json"
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            status, payload = action if isinstance(action, tuple) else (404, {"error": "not_found"})
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    base_dir = next(
        (d for d in (tempfile.gettempdir(), "/tmp", "/var/tmp") if d and len(os.fsencode(d)) <= 72 and os.path.isdir(d) and os.access(d, os.W_OK)),
        None,
    )
    with tempfile.TemporaryDirectory(prefix="ak_", dir=base_dir) as td:
        sock_path = Path(td) / "s"
        server = socketserver.UnixStreamServer(str(sock_path), _Handler)
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        try:
            yield sock_path, recorded
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)


@pytest.mark.skipif(not hasattr(socket, "AF_UNIX"), reason="AF_UNIX not supported on this platform")
def test_nere3676_c4_unix_clash_controller_direct_global_env_and_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """NERE-3676 C4: unix:// controller hits /configs,/connections,/rules with Bearer auth, env var, and CLI."""
    direct_routes: dict[str, tuple[int, Any] | str] = {
        "/configs": (200, {"mode": "rule"}),
        "/connections": (200, {"connections": []}),
        "/rules": (200, {"rules": [{"type": "DOMAIN-SUFFIX", "payload": "joinquant.com", "proxy": "DIRECT"}]}),
    }
    with _unix_clash_stub(direct_routes) as (sock_path, recorded):
        res = make_clash_direct_egress_check(f"unix://{sock_path}", secret="tok")()
        assert res.ok is True and res.rule == "DIRECT"
        assert [p for p, _ in recorded] == ["/configs", "/connections", "/rules"]
        assert all(auth == "Bearer tok" for _, auth in recorded)

        # Environment variable fallback works without explicit controller_url/secret arguments.
        recorded.clear()
        monkeypatch.setenv("ALPHAKILN_CLASH_CONTROLLER_URL", f"unix://{sock_path}")
        monkeypatch.setenv("ALPHAKILN_CLASH_SECRET", "envtok")
        res_env = make_clash_direct_egress_check()()
        assert res_env.ok is True
        assert all(auth == "Bearer envtok" for _, auth in recorded)

        # CLI --check-clash-direct --clash-controller-url unix://... works end-to-end.
        cfg = _make_config(tmp_path, ("c1",))
        manifest = tmp_path / "manifest.json"
        manifest.write_text(
            json.dumps({
                "dataset": cfg.dataset, "task_prefix": cfg.task_prefix, "remote_extractor": cfg.remote_extractor,
                "expected_columns": list(cfg.expected_columns),
                "chunks": [{"chunk_id": "c1", "config": cfg.chunks[0].config}],
            }),
            encoding="utf-8",
        )
        rc = main(
            ["run-window", "--manifest", str(manifest), "--work-dir", str(tmp_path), "--check-clash-direct", "--clash-controller-url", f"unix://{sock_path}", "--clash-secret", "tok"],
            transport=FakeRemoteTransport(),
        )
        assert rc == 0 and json.loads(capsys.readouterr().out)["ok"] is True

    # Global mode exercises multi-segment /proxies/GLOBAL endpoint over unix://.
    global_routes: dict[str, tuple[int, Any] | str] = {
        "/configs": (200, {"mode": "global"}),
        "/connections": (200, {"connections": []}),
        "/proxies/GLOBAL": (200, {"now": "DIRECT"}),
    }
    with _unix_clash_stub(global_routes) as (sock_path, recorded):
        res_g = make_clash_direct_egress_check(f"unix://{sock_path}/", secret="gtok")()
        assert res_g.ok is True and [p for p, _ in recorded] == ["/configs", "/connections", "/proxies/GLOBAL"]

    # External fetch_json injection stays fully compatible even with unix:// URL.
    seen_urls: list[str] = []
    def _custom_fetch(url: str, _h: dict[str, str], _t: float) -> Any:
        seen_urls.append(url)
        return {"mode": "direct"} if url.endswith("/configs") else {"connections": []}

    assert make_clash_direct_egress_check("unix:///ignored.sock", fetch_json=_custom_fetch)().ok is True
    assert seen_urls == ["unix:///ignored.sock/configs", "unix:///ignored.sock/connections"]

    # Invalid/missing/empty unix socket URLs fail closed.
    for bad_url in ("unix://", "unix:///", f"unix://{tmp_path / 'missing.sock'}"):
        bad_res = make_clash_direct_egress_check(bad_url, secret="tok", timeout_s=0.5)()
        assert bad_res.ok is False, bad_url


@pytest.mark.skipif(not hasattr(socket, "AF_UNIX"), reason="AF_UNIX not supported on this platform")
@pytest.mark.parametrize(
    ("case_id", "routes", "delay_s", "timeout_s"),
    [
        ("proxy_rule", {"/configs": (200, {"mode": "rule"}), "/connections": (200, {"connections": []}), "/rules": (200, {"rules": [{"type": "DOMAIN-SUFFIX", "payload": "joinquant.com", "proxy": "Proxy"}]})}, 0.0, 2.0),
        ("http_401", {"/configs": (401, {"message": "Unauthorized"})}, 0.0, 2.0),
        ("http_503", {"/configs": (200, {"mode": "rule"}), "/connections": (200, {"connections": []}), "/rules": (503, {"error": "down"})}, 0.0, 2.0),
        ("invalid_json", {"/configs": "bad_json"}, 0.0, 2.0),
        ("disconnect", {"/configs": "disconnect"}, 0.0, 2.0),
        ("malformed_http", {"/configs": "malformed_http"}, 0.0, 2.0),
        ("timeout", {"/configs": (200, {"mode": "direct"})}, 0.25, 0.05),
    ],
)
def test_nere3676_c4_unix_clash_controller_fail_closed_cases(
    case_id: str, routes: dict[str, tuple[int, Any] | str], delay_s: float, timeout_s: float
) -> None:
    """NERE-3676 C4: Proxy rule, non-200, invalid JSON, disconnect, and timeout all fail closed."""
    with _unix_clash_stub(routes, delay_s=delay_s) as (sock_path, _recorded):
        res = make_clash_direct_egress_check(f"unix://{sock_path}", secret="tok", timeout_s=timeout_s)()
        assert res.ok is False, f"{case_id}: expected ok=False, got {res}"


def test_nere3676_c5_missing_af_unix_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    """NERE-3676 C5: missing socket.AF_UNIX returns EgressCheckResult(ok=False) instead of AttributeError."""
    monkeypatch.delattr(socket, "AF_UNIX", raising=False)
    res = make_clash_direct_egress_check("unix:///nonexistent/clash.sock", secret="tok")()
    assert isinstance(res, EgressCheckResult)
    assert res.ok is False
    assert "AF_UNIX" in res.detail


@pytest.mark.skipif(not hasattr(socket, "AF_UNIX"), reason="AF_UNIX not supported on this platform")
@pytest.mark.parametrize("bad_const", [float("nan"), float("inf"), float("-inf")], ids=["nan", "inf", "neg_inf"])
def test_nere3676_r1_p1_1_unix_clash_rejects_nonstandard_json_constant(bad_const: float) -> None:
    """NERE-3676 Gate 1 R1 P1-1: Unix controller rejects non-standard JSON constants (NaN/Infinity/-Infinity) fail-closed."""
    routes: dict[str, tuple[int, Any] | str] = {
        "/configs": (200, {"mode": "rule"}),
        "/connections": (200, {"connections": [], "downloadTotal": bad_const}),
        "/rules": (200, {"rules": [{"type": "DOMAIN-SUFFIX", "payload": "joinquant.com", "proxy": "DIRECT"}]}),
    }
    with _unix_clash_stub(routes) as (sock_path, recorded):
        result = make_clash_direct_egress_check(f"unix://{sock_path}")()
    assert result.ok is False
    assert [path for path, _ in recorded] == ["/configs", "/connections"]


@pytest.mark.skipif(not hasattr(socket, "AF_UNIX"), reason="AF_UNIX not supported on this platform")
def test_nere3676_r1_p1_2_unix_clash_stub_with_long_temp_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """NERE-3676 Gate 1 R1 P1-2: AF_UNIX stub succeeds and cleans up even under a >104-byte tempfile.tempdir."""
    long_root = tmp_path / ("x" * 110)
    long_root.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(long_root))
    routes: dict[str, tuple[int, Any] | str] = {
        "/configs": (200, {"mode": "direct"}),
        "/connections": (200, {"connections": []}),
    }
    with _unix_clash_stub(routes) as (sock_path, _):
        assert make_clash_direct_egress_check(f"unix://{sock_path}")().ok is True
        created_dir = sock_path.parent
    assert not created_dir.exists()


# ---- NERE-3680 C4/C5: Avoid false-positive "429" substring rate-limit triggers ----


@pytest.mark.parametrize(
    "output_text",
    [
        '{"sha256":"a429b"}',
        '{"sha256":"0123456789abcdef0123456789abcdef0123456789abcdef01234567e42945f0","rows":42912}',
        '{"rows":429,"status":"ok"}',
        "http_status=4290",
    ],
)
def test_nere3680_c4_is_rate_limited_ignores_benign_429_substrings(output_text: str) -> None:
    """NERE-3680 C4: hex SHA-256 or ordinary counts containing '429' never trigger is_rate_limited."""
    assert is_rate_limited(200, output_text, None) is False


@pytest.mark.parametrize(
    "ok_output",
    [
        '{"sha256":"0123456789abcdef0123456789abcdef0123456789abcdef01234567e42945f0","rows":42912}',
        '{"note":"quota_summary_ok","rows":429}',
    ],
)
def test_nere3680_c4_run_window_ok_200_output_never_misclassified_as_rate_limited(
    tmp_path: Path, ok_output: str
) -> None:
    """NERE-3680 C4: run_res.ok=True and http_status=200 completes chunk without false rate_limited stop."""
    cfg = _make_config(tmp_path, ("c1",))

    def _ok_run(tr: FakeRemoteTransport, _ext: str, remote_cfg: str, _n: int) -> RemoteRunResult:
        cid = remote_cfg.removeprefix(cfg.task_prefix).removesuffix(".config.json")
        pq_b, res_b = _valid_chunk_artifacts(cfg.chunks[0])
        tr.files[f"{cfg.task_prefix}{cid}.parquet"] = pq_b
        tr.files[f"{cfg.task_prefix}{cid}.result.json"] = res_b
        return RemoteRunResult(ok=True, http_status=200, output=ok_output)

    transport = FakeRemoteTransport(run_hook=_ok_run)
    res = run_window(cfg, transport)
    assert res.ok is True
    assert res.stop_reason is None
    assert res.completed_chunks == ["c1"]
    assert transport.files == {}


@pytest.mark.parametrize(
    ("case_id", "ok_flag", "http_status", "output", "error"),
    [
        ("http_status_429", False, 429, "Too Many Requests", None),
        ("ok_true_http_429", True, 429, "OK", None),
        ("http_429_too_many", False, 500, "HTTP 429 Too Many Requests", None),
        ("http_status_eq_429", False, 500, None, "http_status=429"),
        ("status_colon_429", False, 500, "status: 429", None),
        ("client_error_429", False, 500, "429 Client Error: throttled", None),
        ("http200_rate_limit", False, 200, "API Error: rate limit exceeded", None),
        ("daily_quota", False, 200, "daily quota exhausted", None),
        ("cn_xianliu", False, 200, "触发限流保护", None),
        ("cn_chaoxian", False, 200, "请求超限", None),
    ],
)
def test_nere3680_c5_true_rate_limit_signals_still_stop_with_zero_retries(
    tmp_path: Path,
    case_id: str,
    ok_flag: bool,
    http_status: int | None,
    output: str | None,
    error: str | None,
) -> None:
    """NERE-3680 C5: genuine HTTP 429 and rate-limit keyword failures still abort with 0 retries."""
    assert is_rate_limited(http_status, output, error) is True
    cfg = _make_config(tmp_path / case_id, ("c1", "c2"))

    def _rl_run(_tr: FakeRemoteTransport, _ext: str, _cfg: str, _n: int) -> RemoteRunResult:
        return RemoteRunResult(ok=ok_flag, http_status=http_status, output=output or "", error=error)

    transport = FakeRemoteTransport(run_hook=_rl_run)
    res = run_window(cfg, transport)
    assert res.ok is False
    assert res.stop_reason == "rate_limited"
    assert transport.run_calls == 1
    assert transport.ops_for_chunk("c2") == []


# ---- NERE-3756 CB4: Kernel cleanup failure fail-closed (never masked by resume recovery) ----


@pytest.mark.parametrize(
    ("case_id", "run_result_kwargs", "expected_stop"),
    [
        (
            "cleanup_ok_false_kernel_still_alive",
            {"ok": False, "http_status": 200, "output": "done", "error": "kernel_still_alive", "cleanup_ok": False, "cleanup_error": "kernel_still_alive"},
            "kernel_still_alive",
        ),
        (
            "legacy_error_kernel_still_alive",
            {"ok": False, "http_status": 200, "output": "done", "error": "kernel_still_alive"},
            "kernel_still_alive",
        ),
        (
            "ok_true_with_cleanup_ok_false",
            {"ok": True, "http_status": 200, "output": "done", "error": None, "cleanup_ok": False, "cleanup_error": "kernel_delete_failed:503"},
            "kernel_cleanup_failed",
        ),
    ],
)
def test_nere3756_cb4_cleanup_failure_is_terminal_and_never_masked_by_resume(
    tmp_path: Path, case_id: str, run_result_kwargs: dict[str, Any], expected_stop: str
) -> None:
    """NERE-3756 CB4: valid remote artifacts plus cleanup failure must abort immediately without resume recovery."""
    cfg = _make_config(tmp_path / case_id, ("c1", "c2"), max_consecutive_failures=3)
    run_result = RemoteRunResult(**run_result_kwargs)

    def _write_then_cleanup_fail(tr: FakeRemoteTransport, _ext: str, remote_cfg: str, count: int) -> RemoteRunResult:
        cid = remote_cfg.removeprefix(cfg.task_prefix).removesuffix(".config.json")
        chunk = next(c for c in cfg.chunks if c.chunk_id == cid)
        pq_b, res_b = _valid_chunk_artifacts(chunk)
        tr.files[f"{cfg.task_prefix}{cid}.parquet"] = pq_b
        tr.files[f"{cfg.task_prefix}{cid}.result.json"] = res_b
        if count == 1:
            return run_result
        return RemoteRunResult(ok=True, http_status=200)

    tr = FakeRemoteTransport(run_hook=_write_then_cleanup_fail)
    res = run_window(cfg, tr)

    assert res.ok is False
    assert res.stop_reason == expected_stop
    assert tr.run_calls == 1
    assert res.completed_chunks == []
    assert res.failed_chunks == ["c1"]
    assert tr.ops_for_chunk("c2") == []
    assert tr.delete_calls == 0
    events = _read_audit(cfg.resolved_audit_log)
    assert not any(e["event"] == "chunk_resume_recovered" for e in events)
    fail_ev = next(e for e in events if e["event"] == "chunk_failed" and e["chunk_id"] == "c1")
    assert fail_ev["status"] == expected_stop
    assert fail_ev["cleanup_ok"] is False
    assert events[-1]["event"] == "window_aborted"
    assert events[-1]["stop_reason"] == expected_stop
