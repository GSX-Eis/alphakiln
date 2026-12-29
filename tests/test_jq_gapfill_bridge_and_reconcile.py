"""Offline unit & boundary tests for JoinQuant Research bridge and 26-table DuckDB reconciler (NERE-3666)."""
from __future__ import annotations

import base64
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import subprocess
from typing import Any

import duckdb
import pytest

from data_pipeline.extractors import jq_research_bridge as bridge
from data_pipeline.extractors.jq_transport import SubprocessJqTransport
from data_pipeline.extractors.jq_window_orchestrator import ChunkSpec, WindowConfig, run_window
from data_pipeline.loaders import cn_equity_gapfill_reconcile as rec


class FakeAgentBrowser:
    """Deterministic in-memory mock for ``agent-browser`` subprocess invocations."""

    def __init__(
        self,
        *,
        current_url: str = "https://www.joinquant.com/user/demo/tree",
        iframe_url: str = "",
        base_url: str = "/user/demo/",
        remote_files: dict[str, bytes] | None = None,
        upload_status: int = 201,
        session_status: int = 201,
        run_reply: dict[str, Any] | None = None,
        poll_exception: Exception | None = None,
        kernel_refuses_shutdown: bool = False,
    ) -> None:
        self.current_url = current_url
        self.iframe_url = iframe_url
        self.base_url = base_url
        self.remote_files: dict[str, bytes] = dict(remote_files or {})
        self.upload_status = upload_status
        self.session_status = session_status
        self.run_reply = run_reply or {"done": True, "ok": True, "http_status": 200, "output": "OK", "error": None}
        self.poll_exception = poll_exception
        self.kernel_refuses_shutdown = kernel_refuses_shutdown
        self.commands: list[list[str]] = []
        self.delete_http_calls: list[str] = []
        self.shutdown_calls: int = 0
        self.active_kernels: set[str] = set()
        self._upload_parts: list[str] = []
        self._download_buf: tuple[str, str] | None = None

    def __call__(self, cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        self.commands.append(list(cmd))
        # Parse subcommand after optional --session/--cdp flags.
        idx = 1
        while idx < len(cmd) and cmd[idx] in ("--session", "--cdp"):
            idx += 2
        sub = cmd[idx:]
        if sub[:2] == ["get", "url"]:
            return subprocess.CompletedProcess(cmd, 0, f"result: {json.dumps(self.current_url)}\n", "")
        if sub[:1] != ["eval"] or len(sub) < 2:
            return subprocess.CompletedProcess(cmd, 1, "", f"unexpected_cmd:{sub}")
        js = sub[1]
        if "data-base-url" in js:
            payload = {"ok": True, "base_url": self.base_url, "page_url": self.current_url, "iframe_url": self.iframe_url, "http_status": 200, "error": None}
            return subprocess.CompletedProcess(cmd, 0, json.dumps(json.dumps(payload)), "")
        if "win.__akBridgeParts=[]" in js:
            self._upload_parts = []
            return subprocess.CompletedProcess(cmd, 0, json.dumps({"ok": True}), "")
        if "win.__akBridgeParts.push(" in js:
            part = json.loads(js.split("win.__akBridgeParts.push(", 1)[1].split(");return", 1)[0])
            self._upload_parts.append(part)
            return subprocess.CompletedProcess(cmd, 0, json.dumps({"ok": True}), "")
        if "delete win.__akBridgeParts" in js:
            self._upload_parts = []
            return subprocess.CompletedProcess(cmd, 0, json.dumps({"ok": True}), "")
        if "req('PUT'," in js:
            url_arg = json.loads(js.split("req('PUT',", 1)[1].split(",JSON.stringify", 1)[0])
            name = url_arg.split("api/contents/", 1)[1]
            if self.upload_status not in (200, 201):
                return subprocess.CompletedProcess(cmd, 0, json.dumps({"ok": False, "http_status": self.upload_status, "error": f"HTTP {self.upload_status}"}), "")
            joined = "".join(self._upload_parts)
            if 'format:"json"' in js or '"json"' in js:
                self.remote_files[name] = joined.encode("utf-8")
            else:
                self.remote_files[name] = base64.b64decode(joined)
            return subprocess.CompletedProcess(cmd, 0, json.dumps({"ok": True, "http_status": self.upload_status, "error": None}), "")
        if "api/contents?content=1" in js:
            return subprocess.CompletedProcess(cmd, 0, json.dumps({"ok": True, "http_status": 200, "files": sorted(self.remote_files)}), "")
        if "win.__akBridgeDownload={" in js:
            url_arg = json.loads(js.split("req('GET',", 1)[1].split(");", 1)[0])
            name = url_arg.split("api/contents/", 1)[1].split("?", 1)[0]
            if name not in self.remote_files:
                return subprocess.CompletedProcess(cmd, 0, json.dumps({"ok": False, "http_status": 404, "error": "not_found"}), "")
            b64 = base64.b64encode(self.remote_files[name]).decode("ascii")
            self._download_buf = (b64, "base64")
            return subprocess.CompletedProcess(cmd, 0, json.dumps({"ok": True, "http_status": 200, "size": len(b64), "format": "base64"}), "")
        if "d.content.slice(" in js:
            bounds = js.split("d.content.slice(", 1)[1].split(")", 1)[0]
            start, end = (int(x) for x in bounds.split(","))
            assert self._download_buf is not None
            return subprocess.CompletedProcess(cmd, 0, json.dumps({"ok": True, "content": self._download_buf[0][start:end]}), "")
        if "delete win.__akBridgeDownload" in js:
            self._download_buf = None
            return subprocess.CompletedProcess(cmd, 0, json.dumps({"ok": True}), "")
        if "req('DELETE'," in js and "api/contents/" in js:
            url_arg = json.loads(js.split("req('DELETE',", 1)[1].split(");", 1)[0])
            name = url_arg.split("api/contents/", 1)[1]
            self.delete_http_calls.append(name)
            self.remote_files.pop(name, None)
            return subprocess.CompletedProcess(cmd, 0, json.dumps({"ok": True, "http_status": 204, "error": None}), "")
        if "api/sessions" in js and "req('POST'" in js:
            if self.session_status not in (200, 201):
                return subprocess.CompletedProcess(cmd, 0, json.dumps({"ok": False, "http_status": self.session_status, "session_id": None, "kernel_id": None, "error": f"HTTP {self.session_status}"}), "")
            self.active_kernels.add("kern-1")
            return subprocess.CompletedProcess(cmd, 0, json.dumps({"ok": True, "http_status": self.session_status, "session_id": "sess-1", "kernel_id": "kern-1", "error": None}), "")
        if "new win.WebSocket(" in js:
            return subprocess.CompletedProcess(cmd, 0, json.dumps({"ok": True, "http_status": 200, "run_id": "run-1"}), "")
        if "win.__akBridgeRuns&&win.__akBridgeRuns[" in js:
            if self.poll_exception is not None:
                raise self.poll_exception
            return subprocess.CompletedProcess(cmd, 0, json.dumps(self.run_reply), "")
        if "api/kernels/" in js and "DELETE" in js:
            self.shutdown_calls += 1
            if not self.kernel_refuses_shutdown:
                self.active_kernels.clear()
            alive = bool(self.active_kernels)
            return subprocess.CompletedProcess(cmd, 0, json.dumps({"ok": not alive, "http_status": 204, "remaining_kernels": len(self.active_kernels), "error": "kernel_still_alive" if alive else None}), "")
        return subprocess.CompletedProcess(cmd, 1, "", f"unmatched_js:{js[:120]}")


def _run_bridge_cli(argv: list[str], fake: FakeAgentBrowser) -> tuple[int, dict[str, Any]]:
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = bridge.main(argv, command_runner=fake, sleep_fn=lambda _: None)
    lines = [ln for ln in buf.getvalue().splitlines() if ln.strip()]
    assert len(lines) == 1, f"Bridge CLI must emit single-line JSON, got: {buf.getvalue()!r}"
    return rc, json.loads(lines[0])


# ---- CE-1: HTTP 429 propagation & SubprocessJqTransport / orchestrator stop-on-first-round ----


@pytest.mark.parametrize(
    "case,fake_kwargs",
    [
        ("upload_429", {"upload_status": 429}),
        ("run_notebook_upload_429", {"upload_status": 429}),
        ("run_session_429", {"session_status": 429}),
        ("run_exec_429_text", {"run_reply": {"done": True, "ok": False, "http_status": None, "output": "HTTPError: 429 Too Many Requests", "error": "HTTPError: 429"}}),
        ("run_exec_429_status", {"run_reply": {"done": True, "ok": False, "http_status": 429, "output": "rate limited", "error": "429"}}),
    ],
)
def test_ce1_bridge_propagates_http_429(tmp_path: Path, case: str, fake_kwargs: dict[str, Any]) -> None:
    fake = FakeAgentBrowser(**fake_kwargs)
    if case == "upload_429":
        src = tmp_path / "cfg.json"
        src.write_text('{"k":1}', encoding="utf-8")
        rc, payload = _run_bridge_cli(["--op", "upload", "--session", "tmpalign", "--local-file", str(src), "--remote-name", "cfg.json"], fake)
    else:
        rc, payload = _run_bridge_cli(["--op", "run", "--session", "tmpalign", "--remote-extractor", "ext.py", "--remote-config", "cfg.json"], fake)
    assert rc == 1
    assert payload["ok"] is False
    assert payload["http_status"] == 429


def test_ce1_orchestrator_stops_first_round_via_subprocess_transport_on_429(tmp_path: Path) -> None:
    fake = FakeAgentBrowser(
        remote_files={"t_ext.py": b"print('hi')"},
        session_status=429,
    )
    run_invocations = 0

    def _inprocess_runner(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        nonlocal run_invocations
        argv = cmd[2:]
        if "--op" in argv and argv[argv.index("--op") + 1] == "run":
            run_invocations += 1
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = bridge.main(argv, command_runner=fake, sleep_fn=lambda _: None)
        return subprocess.CompletedProcess(cmd, rc, buf.getvalue(), "")

    transport = SubprocessJqTransport(
        runner_script=Path(bridge.__file__),
        session="tmpalign",
        cdp_port="9222",
        command_runner=_inprocess_runner,
    )
    cfg = WindowConfig(
        dataset="demo_ds",
        task_prefix="t_",
        remote_extractor="t_ext.py",
        rolling_notebook="t_nb.ipynb",
        work_dir=tmp_path,
        chunks=(ChunkSpec("c1", {"start": "2025-01-01"}), ChunkSpec("c2", {"start": "2025-02-01"})),
        max_consecutive_failures=3,
    )
    res = run_window(cfg, transport)
    assert res.ok is False
    assert res.stop_reason == "rate_limited"
    assert run_invocations == 1
    assert any("--cdp" in c and "9222" in c for c in fake.commands)


# ---- CE-2: Refuse deleting currently open browser notebook ----


@pytest.mark.parametrize(
    "current_url,iframe_url,target_name",
    [
        ("https://www.joinquant.com/user/demo/notebooks/open_nb.ipynb", "", "open_nb.ipynb"),
        ("https://www.joinquant.com/research?target=research&url=%2Fuser%2Fdemo%2Fnotebooks%2Fopen_nb.ipynb", "", "open_nb.ipynb"),
        ("https://www.joinquant.com/user/demo/notebooks/open_nb.ipynb", "", "nested/open_nb.ipynb"),
        ("https://www.joinquant.com/research", "https://www.joinquant.com/user/demo/notebooks/open_nb.ipynb", "open_nb.ipynb"),
    ],
)
def test_ce2_delete_refuses_currently_open_notebook(current_url: str, iframe_url: str, target_name: str) -> None:
    fake = FakeAgentBrowser(current_url=current_url, iframe_url=iframe_url, remote_files={"open_nb.ipynb": b"{}"})
    rc, payload = _run_bridge_cli(["--op", "delete", "--session", "tmpalign", "--remote-name", target_name], fake)
    assert rc == 1
    assert payload["ok"] is False
    assert payload["error"] == "refuse_delete_open_notebook"
    assert fake.delete_http_calls == []
    assert "open_nb.ipynb" in fake.remote_files


def test_bridge_delete_allows_non_open_file_and_forbids_navigation() -> None:
    fake = FakeAgentBrowser(current_url="https://www.joinquant.com/user/demo/notebooks/open_nb.ipynb", remote_files={"chunk.parquet": b"data", "open_nb.ipynb": b"{}"})
    rc, payload = _run_bridge_cli(["--op", "delete", "--session", "tmpalign", "--remote-name", "chunk.parquet"], fake)
    assert rc == 0 and payload["ok"] is True
    assert fake.delete_http_calls == ["chunk.parquet"]
    client = bridge.BrowserClient(session="tmpalign", command_runner=fake)
    for bad in (("open", "https://example.com"), ("session", "list"), ("goto", "https://example.com"), ("close",)):
        with pytest.raises(ValueError, match="Forbidden"):
            client.run(*bad)


# ---- CE-3: Zero residual kernel on both success and failure paths ----


@pytest.mark.parametrize(
    "case,fake_kwargs,expect_ok,expect_cleaned",
    [
        ("success", {"run_reply": {"done": True, "ok": True, "http_status": 200, "output": "DONE", "error": None}}, True, True),
        ("exec_error", {"run_reply": {"done": True, "ok": False, "http_status": None, "output": "Traceback", "error": "RuntimeError: boom"}}, False, True),
        ("poll_timeout_exc", {"poll_exception": subprocess.TimeoutExpired(cmd="agent-browser", timeout=10)}, False, True),
        ("kernel_stuck", {"run_reply": {"done": True, "ok": True, "http_status": 200, "output": "DONE", "error": None}, "kernel_refuses_shutdown": True}, False, False),
    ],
)
def test_ce3_run_always_shuts_down_kernel_in_finally(case: str, fake_kwargs: dict[str, Any], expect_ok: bool, expect_cleaned: bool) -> None:
    fake = FakeAgentBrowser(**fake_kwargs)
    rc, payload = _run_bridge_cli(
        ["--op", "run", "--session", "tmpalign", "--remote-extractor", "ext.py", "--remote-config", "cfg.json", "--notebook-name", "rolling.ipynb"],
        fake,
    )
    assert fake.shutdown_calls == 1
    assert (rc == 0) is expect_ok
    assert payload["ok"] is expect_ok
    if case != "poll_timeout_exc":
        assert payload["kernel_cleaned"] is expect_cleaned
    if expect_cleaned:
        assert fake.active_kernels == set()


def test_bridge_list_chunked_upload_and_non_empty_download(tmp_path: Path) -> None:
    fake = FakeAgentBrowser(remote_files={"empty.bin": b""})
    raw_bytes = bytes(range(256)) * 16  # 4096 bytes -> > UPLOAD_CHUNK_CHARS in base64
    src = tmp_path / "chunk.bin"
    src.write_bytes(raw_bytes)
    rc_u, up = _run_bridge_cli(["--op", "upload", "--session", "tmpalign", "--browser-bin", "custom-browser", "--local-file", str(src), "--remote-name", "chunk.bin"], fake)
    assert rc_u == 0 and up["ok"] is True and up["http_status"] == 201
    assert all(c[0] == "custom-browser" for c in fake.commands)

    rc_l, lst = _run_bridge_cli(["--op", "list", "--session", "tmpalign"], fake)
    assert rc_l == 0 and lst["ok"] is True and "chunk.bin" in lst["files"]

    dest = tmp_path / "out" / "chunk.bin"
    rc_d, dl = _run_bridge_cli(["--op", "download", "--session", "tmpalign", "--remote-name", "chunk.bin", "--dest", str(dest)], fake)
    assert rc_d == 0 and dl["ok"] is True and dl["bytes"] == len(raw_bytes)
    assert dest.read_bytes() == raw_bytes

    empty_dest = tmp_path / "empty.bin"
    rc_e, err = _run_bridge_cli(["--op", "download", "--session", "tmpalign", "--remote-name", "empty.bin", "--dest", str(empty_dest)], fake)
    assert rc_e == 1 and err["ok"] is False and not empty_dest.exists()
    assert not any(c[-2:] == ["session", "list"] or "open" in c for c in fake.commands)


# ---- CE-4: Reconcile duplicate join keys fail-closed (macro 1-to-1 uniqueness) ----


@pytest.mark.parametrize("dup_side", ["legacy", "target", "both"])
def test_ce4_reconcile_duplicate_join_keys_fail_closed(dup_side: str) -> None:
    t_conn, l_conn = duckdb.connect(":memory:"), duckdb.connect(":memory:")
    t_conn.execute("CREATE SCHEMA alt; CREATE TABLE alt.macro_indicator_events (source_table VARCHAR, source_record_id BIGINT, indicator_id VARCHAR, pub_date DATE, event_date DATE, value DOUBLE, yoy DOUBLE, mom DOUBLE)")
    l_conn.execute("CREATE TABLE main.regime_factor1_macro_events (source_table VARCHAR, source_record_id BIGINT, indicator_id VARCHAR, availability_date DATE, event_date DATE, value DOUBLE, yoy DOUBLE, mom DOUBLE)")
    t_rows = [("MAC_CPI", 1, "cpi", "2024-02-09", "2024-01-31", 101.2, 0.8, 0.3)]
    l_rows = [("MAC_CPI", 1, "cpi", "2024-02-09", "2024-01-31", 101.2, 0.8, 0.3)]
    if dup_side in ("target", "both"):
        t_rows.append(("MAC_CPI", 1, "cpi", "2024-02-09", "2024-01-31", 101.2, 0.8, 0.3))
    if dup_side in ("legacy", "both"):
        l_rows.append(("MAC_CPI", 1, "cpi", "2024-02-09", "2024-01-31", 101.2, 0.8, 0.3))
    t_conn.executemany("INSERT INTO alt.macro_indicator_events VALUES (?,?,?,?,?,?,?,?)", t_rows)
    l_conn.executemany("INSERT INTO main.regime_factor1_macro_events VALUES (?,?,?,?,?,?,?,?)", l_rows)

    spec = rec.select_specs(["alt.macro_indicator_events"])[0]
    report = rec.reconcile_table(t_conn, l_conn, spec)
    assert report.passed is False
    assert "duplicate_join_keys" in report.reasons
    assert (report.special_metrics["target_duplicate_rows"] > 0) == (dup_side in ("target", "both"))
    assert (report.special_metrics["legacy_duplicate_rows"] > 0) == (dup_side in ("legacy", "both"))


# ---- CE-5: Reconcile tolerance, recall, and empty overlap gates ----


@pytest.mark.parametrize(
    "scenario,expect_pass,expect_reason",
    [
        ("full_match", True, None),
        ("missing_5pct", False, "recall_below_threshold"),
        ("empty_target", False, "recall_below_threshold"),
        ("value_drift", False, "value_drift:val"),
        ("empty_overlap", False, "empty_overlap"),
    ],
)
def test_ce5_reconcile_tolerance_recall_and_empty_overlap(scenario: str, expect_pass: bool, expect_reason: str | None) -> None:
    t_conn, l_conn = duckdb.connect(":memory:"), duckdb.connect(":memory:")
    t_conn.execute("CREATE TABLE main.t_tbl (instrument_id VARCHAR, trade_date DATE, val DOUBLE, flag BOOLEAN)")
    l_conn.execute("CREATE TABLE main.l_tbl (stock_code VARCHAR, date DATE, val DOUBLE, flag VARCHAR)")
    n_rows = 20
    if scenario != "empty_overlap":
        for i in range(n_rows):
            code = f"{i:06d}.XSHE"
            l_val = 100.0 + i
            l_conn.execute("INSERT INTO main.l_tbl VALUES (?,?,?,?)", [code, "2025-01-02", l_val, "true" if i % 2 == 0 else "false"])
            if scenario == "empty_target" or (scenario == "missing_5pct" and i == 0):
                continue  # empty target or 1/20 = 5% missing -> recall < 0.99
            t_val = l_val + 5.0 if (scenario == "value_drift" and i == 0) else l_val + 1e-6
            t_conn.execute("INSERT INTO main.t_tbl VALUES (?,?,?,?)", [code, "2025-01-02", t_val, i % 2 == 0])

    spec = rec.ReconcileSpec(
        target_table="main.t_tbl",
        legacy_table="main.l_tbl",
        overlap_start="2025-01-01",
        overlap_end="2025-01-31",
        join_keys=(("instrument_id", "stock_code"), ("trade_date", "date")),
        value_columns=("val",),
        bool_columns=("flag",),
        min_recall=0.99,
        rtol=1e-4,
        atol=1e-5,
        min_within_tol_ratio=0.99,
        require_unique_keys=True,
    )
    report = rec.reconcile_table(t_conn, l_conn, spec)
    assert report.passed is expect_pass
    if expect_reason is not None:
        assert expect_reason in report.reasons
    else:
        assert report.key_recall == pytest.approx(1.0)
        assert report.value_metrics["val"]["within_tol_ratio"] == pytest.approx(1.0)
        assert report.bool_metrics["flag"]["match_ratio"] == pytest.approx(1.0)


# ---- CE-6: Northbound quarterly special assertions ----


@pytest.mark.parametrize(
    "extra_row,expect_pass,expect_reason",
    [
        (None, True, None),
        (("000001.XSHE", "2024-09-15", "2024-10-14", 1000.0, 0.01, "quarterly"), False, "northbound_non_quarter_end_after_20240817"),
        (("000001.XSHE", "2024-09-30", "2024-09-30", 1000.0, 0.01, "quarterly"), False, "northbound_quarterly_pub_date_not_after_trade_date"),
        (("000001.XSHE", "2024-09-30", "2024-09-29", 1000.0, 0.01, "quarterly"), False, "northbound_quarterly_pub_date_not_after_trade_date"),
    ],
)
def test_ce6_northbound_quarterly_invariants(extra_row: tuple[Any, ...] | None, expect_pass: bool, expect_reason: str | None) -> None:
    t_conn, l_conn = duckdb.connect(":memory:"), duckdb.connect(":memory:")
    t_conn.execute("CREATE SCHEMA flow; CREATE TABLE flow.equity_northbound_holding_1d (instrument_id VARCHAR, trade_date DATE, pub_date DATE, share_number DOUBLE, share_ratio DOUBLE, disclosure_freq VARCHAR)")
    l_conn.execute("CREATE TABLE main.northbound_holding_daily (stock_code VARCHAR, date DATE, share_number DOUBLE, share_ratio DOUBLE)")
    t_conn.execute("INSERT INTO flow.equity_northbound_holding_1d VALUES ('000001.XSHE','2024-08-16','2024-08-16',1000.0,0.01,'daily')")
    l_conn.execute("INSERT INTO main.northbound_holding_daily VALUES ('000001.XSHE','2024-08-16',1000.0,0.01)")
    if extra_row is None:
        t_conn.execute("INSERT INTO flow.equity_northbound_holding_1d VALUES ('000001.XSHE','2024-09-30','2024-10-14',1200.0,0.012,'quarterly')")
        l_conn.execute("INSERT INTO main.northbound_holding_daily VALUES ('000001.XSHE','2024-09-30',1200.0,0.012)")
    else:
        t_conn.execute("INSERT INTO flow.equity_northbound_holding_1d VALUES (?,?,?,?,?,?)", list(extra_row))
        l_conn.execute("INSERT INTO main.northbound_holding_daily VALUES (?,?,?,?)", [extra_row[0], extra_row[1], extra_row[3], extra_row[4]])

    spec = rec.select_specs(["flow.equity_northbound_holding_1d"])[0]
    report = rec.reconcile_table(t_conn, l_conn, spec)
    assert report.passed is expect_pass
    if expect_reason is not None:
        assert expect_reason in report.reasons


# ---- Section 7 presets: calendar, industry 2021-12-13 split, 56-factor sampling, read-only CLI ----


def test_presets_calendar_industry_split_and_56_factor_sampling(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert len(rec.JQ_FACTOR_56_COLUMNS) == 56 and len(set(rec.JQ_FACTOR_56_COLUMNS)) == 56
    assert len({s.target_table for s in rec.DEFAULT_RECONCILE_SPECS}) == 26

    # Industry 2021-12-13 split: post-cutoff ignores SW 2014->2021 switch while enforcing zjw_code.
    t_conn, l_conn = duckdb.connect(":memory:"), duckdb.connect(":memory:")
    t_conn.execute("CREATE TABLE main.equity_industry_membership_1d (instrument_id VARCHAR, trade_date DATE, sw_l1_code VARCHAR, sw_l2_code VARCHAR, zjw_code VARCHAR)")
    l_conn.execute("CREATE TABLE main.industry_membership (stock_code VARCHAR, date DATE, sw_l1_code VARCHAR, sw_l2_code VARCHAR, zjw_code VARCHAR)")
    t_conn.execute("INSERT INTO main.equity_industry_membership_1d VALUES ('601088.XSHG','2021-12-10','801020','801021','B06'),('601088.XSHG','2021-12-13','801950','801951','B06')")
    l_conn.execute("INSERT INTO main.industry_membership VALUES ('601088.XSHG','2021-12-10','801020','801021','B06'),('601088.XSHG','2021-12-13','801020','801021','B06')")
    pre_spec, post_spec = rec.select_specs(["main.equity_industry_membership_1d"])
    assert rec.reconcile_table(t_conn, l_conn, pre_spec).passed is True
    assert rec.reconcile_table(t_conn, l_conn, post_spec).passed is True

    # 56-factor sampling with differing key names (instrument_id/stock_code, trade_date/date as VARCHAR).
    cols_t = ", ".join(f'"{c}" DOUBLE' for c in rec.JQ_FACTOR_56_COLUMNS)
    t_conn.execute(f"CREATE SCHEMA alt; CREATE TABLE alt.equity_jq_factor_data_1d (instrument_id VARCHAR, trade_date DATE, {cols_t})")
    l_conn.execute(f"CREATE TABLE main.factor_data (stock_code VARCHAR, date VARCHAR, {cols_t})")
    vals = [float(i + 1) for i in range(56)]
    ph = ", ".join(["?"] * 58)
    for d in ("2024-01-02", "2024-01-03", "2024-01-04"):
        t_conn.execute(f"INSERT INTO alt.equity_jq_factor_data_1d VALUES ({ph})", ["000001.XSHE", d, *vals])
        l_conn.execute(f"INSERT INTO main.factor_data VALUES ({ph})", ["000001.XSHE", d, *vals])
    f_spec = rec.select_specs(["alt.equity_jq_factor_data_1d"])[0]
    f_rep = rec.reconcile_table(t_conn, l_conn, f_spec)
    assert f_rep.passed is True and len(f_rep.value_metrics) == 56

    # CLI read-only DuckDB files via connect_read_only + non-zero exit on mismatch.
    t_db, l_db = tmp_path / "target.duckdb", tmp_path / "legacy.duckdb"
    with duckdb.connect(str(t_db)) as c:
        c.execute("CREATE TABLE main.ref_trading_calendar (calendar_id VARCHAR, trade_date DATE, is_open BOOLEAN)")
        c.execute("INSERT INTO main.ref_trading_calendar VALUES ('XSHG','2024-01-02',true),('XSHG','2024-01-03',false)")
    with duckdb.connect(str(l_db)) as c:
        c.execute("CREATE TABLE main.trading_calendar (calendar_id VARCHAR, date DATE, is_open BOOLEAN)")
        c.execute("INSERT INTO main.trading_calendar VALUES ('XSHG','2024-01-02',true),('XSHG','2024-01-03',false)")

    seen_paths: list[Path] = []
    real_ro = rec.connect_read_only

    def _spy_ro(path: str | Path, **kw: Any):
        seen_paths.append(Path(path))
        return real_ro(path, **kw)

    monkeypatch.setattr(rec, "connect_read_only", _spy_ro)
    out_json = tmp_path / "report.json"
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc_ok = rec.main(["--target-db", str(t_db), "--legacy-db", str(l_db), "--table", "main.ref_trading_calendar", "--output-json", str(out_json)])
    assert rc_ok == 0 and seen_paths == [t_db, l_db]
    assert json.loads(out_json.read_text(encoding="utf-8"))["passed"] is True

    # Flip one calendar open flag -> strict 0-error calendar preset returns exit 1.
    with duckdb.connect(str(t_db)) as c:
        c.execute("UPDATE main.ref_trading_calendar SET is_open = true WHERE trade_date = DATE '2024-01-03'")
    buf2 = io.StringIO()
    with redirect_stdout(buf2):
        rc_fail = rec.main(["--target-db", str(t_db), "--legacy-db", str(l_db), "--table", "main.ref_trading_calendar"])
    assert rc_fail == 1
    assert json.loads(buf2.getvalue())["passed"] is False
