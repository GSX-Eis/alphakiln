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
        existing_kernels: set[str] | None = None,
        existing_sessions: dict[str, tuple[str, str]] | None = None,
        reuse_existing_id: tuple[str | None, str] | None = None,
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
        self.active_kernels: set[str] = set(existing_kernels or ())
        self.active_sessions: dict[str, tuple[str, str]] = dict(existing_sessions or {})
        self.reuse_existing_id = reuse_existing_id
        self.peak_remote_files: int = len(self.remote_files)
        self._upload_parts: list[str] = []
        self._download_buf: tuple[str, str] | None = None
        self._seq: int = 0

    def __call__(self, cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        self.commands.append(list(cmd))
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
        if "kernel_snapshot_failed" in js:
            return subprocess.CompletedProcess(cmd, 0, json.dumps({
                "ok": True, "http_status": 200,
                "kernels": sorted(self.active_kernels),
                "sessions": sorted(self.active_sessions),
                "session_paths": [p for p, _ in self.active_sessions.values()],
            }), "")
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
            self.remote_files[name] = joined.encode("utf-8") if ('format:"json"' in js or '"json"' in js) else base64.b64decode(joined)
            self.peak_remote_files = max(self.peak_remote_files, len(self.remote_files))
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
        if "req('POST'," in js and ("api/sessions" in js or "api/kernels" in js):
            if self.session_status not in (200, 201):
                return subprocess.CompletedProcess(cmd, 0, json.dumps({"ok": False, "http_status": self.session_status, "session_id": None, "kernel_id": None, "error": f"HTTP {self.session_status}"}), "")
            if self.reuse_existing_id is not None:
                sid, kid = self.reuse_existing_id
                return subprocess.CompletedProcess(cmd, 0, json.dumps({"ok": True, "http_status": 200, "session_id": sid, "kernel_id": kid, "error": None}), "")
            self._seq += 1
            kid = f"kern-{self._seq}"
            self.active_kernels.add(kid)
            sid = None
            if "api/sessions" in js:
                sid = f"sess-{self._seq}"
                self.active_sessions[sid] = ("rolling.ipynb", kid)
            return subprocess.CompletedProcess(cmd, 0, json.dumps({"ok": True, "http_status": self.session_status, "session_id": sid, "kernel_id": kid, "error": None}), "")
        if "new win.WebSocket(" in js:
            return subprocess.CompletedProcess(cmd, 0, json.dumps({"ok": True, "http_status": 200, "run_id": "run-1"}), "")
        if "win.__akBridgeRuns&&win.__akBridgeRuns[" in js:
            if self.poll_exception is not None:
                raise self.poll_exception
            return subprocess.CompletedProcess(cmd, 0, json.dumps(self.run_reply), "")
        if "kernel_inventory_failed" in js:
            self.shutdown_calls += 1
            sid = json.loads(js.split("const sid=", 1)[1].split(",kid=", 1)[0])
            kid = json.loads(js.split(",kid=", 1)[1].split(",base=", 1)[0])
            if not self.kernel_refuses_shutdown:
                if sid:
                    self.active_sessions.pop(sid, None)
                if kid:
                    self.active_kernels.discard(kid)
            alive = bool(kid and kid in self.active_kernels) or bool(sid and sid in self.active_sessions)
            return subprocess.CompletedProcess(cmd, 0, json.dumps({"ok": not alive, "http_status": 204, "remaining_kernels": len(self.active_kernels), "error": "kernel_still_alive" if alive else None}), "")
        return subprocess.CompletedProcess(cmd, 1, "", f"unmatched_js:{js[:120]}")


def _run_bridge_cli(argv: list[str], fake: FakeAgentBrowser) -> tuple[int, dict[str, Any]]:
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = bridge.main(argv, command_runner=fake, sleep_fn=lambda _: None)
    lines = [ln for ln in buf.getvalue().splitlines() if ln.strip()]
    assert len(lines) == 1, f"Bridge CLI must emit single-line JSON, got: {buf.getvalue()!r}"
    return rc, json.loads(lines[0])


# ---- CE-1 & R1 P0-1..P0-4, P0-7, P0-9: Bridge protocol, 429, kernel ownership, zero residuals ----


@pytest.mark.parametrize(
    "case,fake_kwargs,extra_args",
    [
        ("upload_429", {"upload_status": 429}, []),
        ("run_notebook_upload_429", {"upload_status": 429}, ["--notebook-name", "rolling.ipynb"]),
        ("run_session_429", {"session_status": 429}, ["--notebook-name", "rolling.ipynb"]),
        ("run_kernel_429", {"session_status": 429}, []),
        ("run_exec_429_text", {"run_reply": {"done": True, "ok": False, "http_status": None, "output": "HTTPError: 429 Too Many Requests", "error": "HTTPError: 429"}}, []),
        ("run_exec_429_status", {"run_reply": {"done": True, "ok": False, "http_status": 429, "output": "rate limited", "error": "429"}}, []),
        ("run_exec_429_on_ok_exit", {"run_reply": {"done": True, "ok": True, "http_status": 200, "output": "HTTPError: 429 Too Many Requests", "error": None}}, []),
    ],
)
def test_ce1_bridge_propagates_http_429(tmp_path: Path, case: str, fake_kwargs: dict[str, Any], extra_args: list[str]) -> None:
    fake = FakeAgentBrowser(**fake_kwargs)
    if case == "upload_429":
        src = tmp_path / "cfg.json"
        src.write_text('{"k":1}', encoding="utf-8")
        rc, payload = _run_bridge_cli(["--op", "upload", "--session", "tmpalign", "--local-file", str(src), "--remote-name", "cfg.json"], fake)
    else:
        rc, payload = _run_bridge_cli(["--op", "run", "--session", "tmpalign", "--remote-extractor", "ext.py", "--remote-config", "cfg.json", *extra_args], fake)
    assert rc == 1
    assert payload["ok"] is False
    assert payload["http_status"] == 429
    if case == "run_exec_429_on_ok_exit":
        assert payload["kernel_cleaned"] is True


def test_ce1_orchestrator_stops_first_round_via_subprocess_transport_on_429(tmp_path: Path) -> None:
    fake = FakeAgentBrowser(
        remote_files={"t_ext.py": b"print('hi')"},
        run_reply={"done": True, "ok": True, "http_status": 200, "output": "HTTPError: 429 Too Many Requests", "error": None},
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
    assert fake.peak_remote_files <= 4
    assert "t_nb.ipynb" not in fake.remote_files
    assert any("--cdp" in c and "9222" in c for c in fake.commands)


# R1 P0-1: Runner cell accepts SystemExit(0) and SystemExit(None), preserves non-zero exits.
def test_runner_cell_accepts_successful_cli_exit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    import sys

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", [])
    monkeypatch.setenv("JQ_EXTRACTOR_CONFIG", "original.json")
    (tmp_path / "extract.py").write_text(
        "import sys\n"
        "assert sys.argv[1:] == ['--config', 'chunk.config.json']\n"
        "print('completed')\n"
        "raise SystemExit(0)\n",
        encoding="utf-8",
    )
    notebook = bridge.build_runner_notebook("extract.py", "chunk.config.json")
    exec(notebook["cells"][0]["source"], {})
    assert capsys.readouterr().out == "completed\n"

    (tmp_path / "fail_extract.py").write_text("raise SystemExit(2)\n", encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        exec(bridge.build_runner_notebook("fail_extract.py", "chunk.config.json")["cells"][0]["source"], {})
    assert exc.value.code == 2


# R1 P0-2: Download accepts wrapped Base64 produced by Jupyter encodebytes across chunk boundaries.
def test_download_accepts_jupyter_base64_wrapping(tmp_path: Path) -> None:
    raw = bytes(range(256)) * 256
    encoded = base64.encodebytes(raw).decode("ascii")

    class WrappedContents(FakeAgentBrowser):
        def __call__(self, cmd: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
            response = super().__call__(cmd, **kw)
            if "win.__akBridgeDownload={" in cmd[-1]:
                self._download_buf = (encoded, "base64")
                response.stdout = json.dumps({"ok": True, "http_status": 200, "size": len(encoded), "format": "base64"})
            return response

    dest = tmp_path / "chunk.parquet"
    fake = WrappedContents(remote_files={"chunk.parquet": raw})
    rc, reply = _run_bridge_cli(["--op", "download", "--remote-name", "chunk.parquet", "--dest", str(dest)], fake)
    assert rc == 0 and reply["ok"] and dest.read_bytes() == raw


# R1 P0-3: _shutdown_kernel fails closed on 503 empty inventory; run timeout stays inside transport budget.
def test_shutdown_requires_a_successful_kernel_inventory() -> None:
    class OfflineBrowser:
        def eval_json(self, source: str) -> dict[str, Any]:
            harness = (
                "class XHR { open() {} setRequestHeader() {} send() { this.status = 503; this.responseText = ''; } }\n"
                "const document = {querySelector: () => null, cookie: ''};\n"
                "const window = {XMLHttpRequest: XHR};\n"
                "const code = require('fs').readFileSync(0, 'utf8');\n"
                "console.log(eval(code));\n"
            )
            return json.loads(subprocess.check_output(["node", "-e", harness], input=source, text=True))

    reply = bridge._shutdown_kernel(OfflineBrowser(), "/demo/", session_id="session", kernel_id="kernel")  # type: ignore[arg-type]
    assert reply["ok"] is False
    assert bridge.DEFAULT_RUN_TIMEOUT_S < 600.0


# R1 P0-7 & P0-9: No untracked default notebook residual; ownership protects open notebook & user sessions.
def test_untracked_default_notebook_and_session_ownership() -> None:
    fake = FakeAgentBrowser(existing_kernels={"user-k"}, existing_sessions={"user-s": ("user_nb.ipynb", "user-k")})
    rc, reply = _run_bridge_cli(["--op", "run", "--remote-extractor", "t_ext.py", "--remote-config", "t_chunk.config.json"], fake)
    assert rc == 0 and reply["ok"]
    assert bridge.DEFAULT_ROLLING_NOTEBOOK not in fake.remote_files
    assert "user-k" in fake.active_kernels and "user-s" in fake.active_sessions

    # Refuse overwriting currently open notebook.
    fake_open = FakeAgentBrowser(current_url="https://www.joinquant.com/user/demo/notebooks/open_nb.ipynb", existing_kernels={"user-k"})
    rc_o, rep_o = _run_bridge_cli(["--op", "run", "--remote-extractor", "t_ext.py", "--remote-config", "c.json", "--notebook-name", "open_nb.ipynb"], fake_open)
    assert rc_o == 1 and rep_o["error"] == "refuse_overwrite_open_notebook" and fake_open.shutdown_calls == 0

    # Refuse hijacking/deleting a pre-existing session or reused kernel.
    fake_reuse = FakeAgentBrowser(existing_kernels={"user-k"}, existing_sessions={"user-s": ("other.ipynb", "user-k")}, reuse_existing_id=("user-s", "user-k"))
    rc_r, rep_r = _run_bridge_cli(["--op", "run", "--remote-extractor", "t_ext.py", "--remote-config", "c.json", "--notebook-name", "task.ipynb"], fake_reuse)
    assert rc_r == 1 and rep_r["error"] == "reused_existing_session"
    assert fake_reuse.shutdown_calls == 0 and "user-k" in fake_reuse.active_kernels and "task.ipynb" not in fake_reuse.remote_files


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
    assert rc == 1 and payload["ok"] is False and payload["error"] == "refuse_delete_open_notebook"
    assert fake.delete_http_calls == [] and "open_nb.ipynb" in fake.remote_files


def test_bridge_delete_allows_non_open_file_and_forbids_navigation() -> None:
    fake = FakeAgentBrowser(current_url="https://www.joinquant.com/user/demo/notebooks/open_nb.ipynb", remote_files={"chunk.parquet": b"data", "open_nb.ipynb": b"{}"})
    rc, payload = _run_bridge_cli(["--op", "delete", "--session", "tmpalign", "--remote-name", "chunk.parquet"], fake)
    assert rc == 0 and payload["ok"] is True and fake.delete_http_calls == ["chunk.parquet"]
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
    assert fake.shutdown_calls == 1 and (rc == 0) is expect_ok and payload["ok"] is expect_ok
    if case != "poll_timeout_exc":
        assert payload["kernel_cleaned"] is expect_cleaned
    if expect_cleaned:
        assert fake.active_kernels == set()


def test_bridge_list_chunked_upload_and_non_empty_download(tmp_path: Path) -> None:
    fake = FakeAgentBrowser(remote_files={"empty.bin": b""})
    raw_bytes = bytes(range(256)) * 16
    src = tmp_path / "chunk.bin"
    src.write_bytes(raw_bytes)
    rc_u, up = _run_bridge_cli(["--op", "upload", "--session", "tmpalign", "--browser-bin", "custom-browser", "--local-file", str(src), "--remote-name", "chunk.bin"], fake)
    assert rc_u == 0 and up["ok"] is True and up["http_status"] == 201 and all(c[0] == "custom-browser" for c in fake.commands)
    rc_l, lst = _run_bridge_cli(["--op", "list", "--session", "tmpalign"], fake)
    assert rc_l == 0 and lst["ok"] is True and "chunk.bin" in lst["files"]
    dest = tmp_path / "out" / "chunk.bin"
    rc_d, dl = _run_bridge_cli(["--op", "download", "--session", "tmpalign", "--remote-name", "chunk.bin", "--dest", str(dest)], fake)
    assert rc_d == 0 and dl["ok"] is True and dl["bytes"] == len(raw_bytes) and dest.read_bytes() == raw_bytes
    empty_dest = tmp_path / "empty.bin"
    rc_e, err = _run_bridge_cli(["--op", "download", "--session", "tmpalign", "--remote-name", "empty.bin", "--dest", str(empty_dest)], fake)
    assert rc_e == 1 and err["ok"] is False and not empty_dest.exists()
    assert not any(c[-2:] == ["session", "list"] or "open" in c for c in fake.commands)


# ---- CE-4 & R1 P0-5: Macro legacy normalization & duplicate join keys fail-closed ----


@pytest.mark.parametrize("dup_side", ["legacy", "target", "both"])
def test_ce4_reconcile_duplicate_join_keys_fail_closed(dup_side: str) -> None:
    t_conn, l_conn = duckdb.connect(":memory:"), duckdb.connect(":memory:")
    t_conn.execute("CREATE SCHEMA alt; CREATE TABLE alt.macro_indicator_events (source_table VARCHAR, source_record_id BIGINT, indicator_id VARCHAR, pub_date DATE, event_date DATE, value DOUBLE, yoy DOUBLE, mom DOUBLE)")
    l_conn.execute("CREATE TABLE main.regime_factor1_macro_events (source_table VARCHAR, source_record_id BIGINT, indicator_id VARCHAR, availability_date DATE, event_date DATE, value DOUBLE, yoy DOUBLE, mom DOUBLE)")
    t_rows = [("MAC_CPI", 1, "cpi", "2024-02-09", "2024-01-31", 101.2, 0.8, 0.3)]
    l_rows = [("MAC_CPI", 1, "cpi", "2024-02-09", "2024-01-31", 101.2, 0.8, 0.3)]
    if dup_side in ("target", "both"): t_rows.append(("MAC_CPI", 1, "cpi", "2024-02-09", "2024-01-31", 101.2, 0.8, 0.3))
    if dup_side in ("legacy", "both"): l_rows.append(("MAC_CPI", 1, "cpi", "2024-02-09", "2024-01-31", 101.2, 0.8, 0.3))
    t_conn.executemany("INSERT INTO alt.macro_indicator_events VALUES (?,?,?,?,?,?,?,?)", t_rows)
    l_conn.executemany("INSERT INTO main.regime_factor1_macro_events VALUES (?,?,?,?,?,?,?,?)", l_rows)
    report = rec.reconcile_table(t_conn, l_conn, rec.select_specs(["alt.macro_indicator_events"])[0])
    assert report.passed is False and "duplicate_join_keys" in report.reasons
    assert (report.special_metrics["target_duplicate_rows"] > 0) == (dup_side in ("target", "both"))
    assert (report.special_metrics["legacy_duplicate_rows"] > 0) == (dup_side in ("legacy", "both"))


def test_macro_preset_normalizes_legacy_runs_before_key_check() -> None:
    with duckdb.connect(":memory:") as target, duckdb.connect(":memory:") as legacy:
        target.execute("CREATE SCHEMA alt; CREATE TABLE alt.macro_indicator_events(source_table VARCHAR, source_record_id BIGINT, indicator_id VARCHAR, pub_date DATE, event_date DATE, value DOUBLE, yoy DOUBLE, mom DOUBLE)")
        target.execute("INSERT INTO alt.macro_indicator_events VALUES ('MAC_LEND_RATE', 1, 'interest_rate', '2024-02-09','2024-02-09',3,NULL,NULL)")
        legacy.execute("CREATE TABLE regime_factor1_macro_events(source_table VARCHAR, run_id INTEGER, availability_date DATE, event_date DATE, details_json JSON)")
        legacy.executemany("INSERT INTO regime_factor1_macro_events VALUES ('MAC_LEND_RATE', ?, '2024-02-09', '2024-02-09', ?)", [(1, '{"id":1,"interest_rate":2}'), (2, '{"id":1,"interest_rate":3}')])
        spec = rec.select_specs(["alt.macro_indicator_events"])[0]
        report = rec.reconcile_table(target, legacy, spec)
        assert report.passed and report.legacy_distinct_keys == report.matched_keys == 1
        # True duplicate inside latest run_id still fails closed.
        legacy.execute("INSERT INTO regime_factor1_macro_events VALUES ('MAC_LEND_RATE', 2, '2024-02-09', '2024-02-09', '{\"id\":1,\"interest_rate\":3}')")
        dup_rep = rec.reconcile_table(target, legacy, spec)
        assert dup_rep.passed is False and "duplicate_join_keys" in dup_rep.reasons


# ---- R1 P0-6: Dividend I1 future-field leakage check ----


def test_dividend_preset_rejects_future_board_plan_fields() -> None:
    with duckdb.connect(":memory:") as t, duckdb.connect(":memory:") as l:
        t.execute(
            "CREATE SCHEMA corp; CREATE TABLE corp.corporate_dividend_events("
            "instrument_id VARCHAR, report_date DATE, lifecycle_stage VARCHAR, pub_date DATE, "
            "cash_dividend_per_10 DOUBLE, bonus_share_per_10 DOUBLE, transfer_share_per_10 DOUBLE, ex_dividend_date DATE, "
            "shareholders_plan_pub_date DATE, implementation_pub_date DATE, bonus_cancel_pub_date DATE, "
            "registration_date DATE, bonus_date DATE, bonus_amount_rmb DOUBLE)"
        )
        t.execute(
            "INSERT INTO corp.corporate_dividend_events(instrument_id,report_date,lifecycle_stage,pub_date,cash_dividend_per_10,bonus_share_per_10,transfer_share_per_10,ex_dividend_date) VALUES "
            "('A','2024-12-31','implementation','2025-06-01',1,0,0,'2025-06-10'),"
            "('A','2024-12-31','board_plan','2025-03-01',1,0,0,'2025-06-10')"
        )
        l.execute("CREATE TABLE dividend_events(stock_code VARCHAR, report_date DATE, lifecycle_stage VARCHAR, pub_date DATE, bonus_ratio_rmb DOUBLE, dividend_ratio DOUBLE, transfer_ratio DOUBLE, a_ex_dividend_date DATE)")
        l.execute("INSERT INTO dividend_events VALUES ('A','2024-12-31','implementation','2025-06-01',1,0,0,'2025-06-10')")
        l.execute("CREATE TABLE dividend_plan_lifecycle_events AS SELECT * FROM dividend_events")
        report = rec.reconcile_table(t, l, rec.select_specs(["corp.corporate_dividend_events"])[0])
    assert report.passed is False and "dividend_board_plan_future_field_leak" in report.reasons


# ---- CE-5 & R1 P1-2: Tolerance, recall, empty overlap, normalized-key uniqueness ----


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
    if scenario != "empty_overlap":
        for i in range(20):
            code, l_val = f"{i:06d}.XSHE", 100.0 + i
            l_conn.execute("INSERT INTO main.l_tbl VALUES (?,?,?,?)", [code, "2025-01-02", l_val, "true" if i % 2 == 0 else "false"])
            if scenario == "empty_target" or (scenario == "missing_5pct" and i == 0):
                continue
            t_val = l_val + 5.0 if (scenario == "value_drift" and i == 0) else l_val + 1e-6
            t_conn.execute("INSERT INTO main.t_tbl VALUES (?,?,?,?)", [code, "2025-01-02", t_val, i % 2 == 0])
    spec = rec.ReconcileSpec("main.t_tbl", "main.l_tbl", "2025-01-01", "2025-01-31", (("instrument_id", "stock_code"), ("trade_date", "date")), value_columns=("val",), bool_columns=("flag",), min_recall=0.99, rtol=1e-4, atol=1e-5, min_within_tol_ratio=0.99, require_unique_keys=True)
    report = rec.reconcile_table(t_conn, l_conn, spec)
    assert report.passed is expect_pass
    if expect_reason is not None:
        assert expect_reason in report.reasons
    else:
        assert report.key_recall == pytest.approx(1.0) and report.value_metrics["val"]["within_tol_ratio"] == pytest.approx(1.0) and report.bool_metrics["flag"]["match_ratio"] == pytest.approx(1.0)


def test_uniqueness_checks_same_normalized_keys_as_the_join() -> None:
    with duckdb.connect(":memory:") as t, duckdb.connect(":memory:") as l:
        t.execute("CREATE TABLE t(k VARCHAR); INSERT INTO t VALUES ('A'), ('A ')")
        l.execute("CREATE TABLE l(k VARCHAR); INSERT INTO l VALUES ('A')")
        report = rec.reconcile_table(t, l, rec.ReconcileSpec("main.t", "main.l", None, None, ("k",)))
    assert report.passed is False and "duplicate_join_keys" in report.reasons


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
    report = rec.reconcile_table(t_conn, l_conn, rec.select_specs(["flow.equity_northbound_holding_1d"])[0])
    assert report.passed is expect_pass and (expect_reason is None or expect_reason in report.reasons)


# ---- R1 P0-8, P1-1, P1-3, P1-4, P1-5 & Section 7 presets + read-only CLI ----


def test_fund_holding_recall_uses_only_legacy_a_shares() -> None:
    with duckdb.connect(":memory:") as t, duckdb.connect(":memory:") as l:
        t.execute("CREATE SCHEMA corp; CREATE TABLE corp.fund_holding_events AS SELECT 'F' fund_code, 'A' instrument_id, DATE '2024-03-31' report_end_date, DATE '2024-04-20' pub_date, 1 report_type_id, 1 rank, 1 shares, 1 market_cap, 1 proportion, true is_a_share")
        l.execute("CREATE TABLE fund_portfolio_stock_events AS SELECT 'F' fund_code, unnest(['A','NON_A']) stock_code, DATE '2024-03-31' report_end_date, DATE '2024-04-20' pub_date, 1 report_type_id, 1 rank, 1 shares, 1 market_cap, 1 proportion, unnest([true,false]) is_a_share")
        report = rec.reconcile_table(t, l, rec.select_specs(["corp.fund_holding_events"])[0])
    assert report.passed and report.legacy_distinct_keys == 1 and report.key_recall == 1


@pytest.mark.parametrize("extra", [False, True], ids=["missing_flag", "extra_date"])
def test_calendar_zero_difference_rejects_unpaired_values_and_dates(extra: bool) -> None:
    with duckdb.connect(":memory:") as t, duckdb.connect(":memory:") as l:
        t.execute("CREATE TABLE ref_trading_calendar(calendar_id VARCHAR, trade_date DATE, is_open BOOLEAN); INSERT INTO ref_trading_calendar VALUES ('XSHG','2024-01-02',true),('XSHG','2024-01-03',true)")
        l.execute("CREATE TABLE trading_calendar(calendar_id VARCHAR, date DATE, is_open BOOLEAN); INSERT INTO trading_calendar VALUES ('XSHG','2024-01-02',true)")
        if not extra:
            l.execute("INSERT INTO trading_calendar VALUES ('XSHG','2024-01-03',NULL)")
        report = rec.reconcile_table(t, l, rec.select_specs(["main.ref_trading_calendar"])[0])
    assert report.passed is False


def test_factor_value_sampling_does_not_reduce_recall_denominator() -> None:
    cols = ", ".join(f'"{c}"' for c in rec.JQ_FACTOR_56_COLUMNS)
    values = ", ".join(f"1.0::DOUBLE {col}" for col in cols.split(", "))
    with duckdb.connect(":memory:") as t, duckdb.connect(":memory:") as l:
        l.execute(f"CREATE TABLE factor_data AS SELECT 'A'|| i AS stock_code, DATE '2024-01-01' + j::INTEGER AS date, {values} FROM range(100) a(i), range(11) b(j)")
        t.execute(f"CREATE SCHEMA alt; CREATE TABLE alt.equity_jq_factor_data_1d AS SELECT 'A'|| i AS instrument_id, DATE '2024-01-01' + j::INTEGER AS trade_date, {values} FROM range(100) a(i), range(11) b(j) WHERE i <> 99 OR j <> 9")
        report = rec.reconcile_table(t, l, rec.select_specs(["alt.equity_jq_factor_data_1d"])[0])
    assert report.legacy_distinct_keys == 1100 and report.key_recall == pytest.approx(1099 / 1100)


def test_presets_security_master_futures_rtol_typo_and_readonly_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert len(rec.JQ_FACTOR_56_COLUMNS) == 56 and len(set(rec.JQ_FACTOR_56_COLUMNS)) == 56
    assert len({s.target_table for s in rec.DEFAULT_RECONCILE_SPECS}) == 26
    # R1 P1-5: typo alongside valid preset raises.
    with pytest.raises((KeyError, ValueError)):
        rec.select_specs(["main.ref_trading_calendar", "main.ref_trading_calender"])

    # R1 P1-1: security_master sentinel 2200-01-01 <-> NULL + IPO cutoff <= 2026-09-30; index_futures OHLC 1e-4 vs volume 1e-3.
    with duckdb.connect(":memory:") as t, duckdb.connect(":memory:") as l:
        t.execute("CREATE TABLE main.ref_security_master (instrument_id VARCHAR, list_date DATE, delist_date DATE, display_name VARCHAR)")
        l.execute("CREATE TABLE main.security_master (stock_code VARCHAR, start_date DATE, end_date DATE, display_name VARCHAR)")
        t.execute("INSERT INTO main.ref_security_master VALUES ('000001.XSHE','1991-04-03',NULL,'PingAn'),('609999.XSHG','2026-10-15',NULL,'PostCutoff')")
        l.execute("INSERT INTO main.security_master VALUES ('000001.XSHE','1991-04-03','2200-01-01','PingAnOld')")
        assert rec.reconcile_table(t, l, rec.select_specs(["main.ref_security_master"])[0]).passed is True

        t.execute("CREATE SCHEMA alt; CREATE TABLE alt.derivatives_index_futures_1d (contract_id VARCHAR, trade_date DATE, open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, volume DOUBLE, money DOUBLE, open_interest DOUBLE)")
        l.execute("CREATE TABLE main.regime_factor1_index_futures_daily (contract_id VARCHAR, event_date DATE, open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, volume DOUBLE, money DOUBLE, open_interest DOUBLE)")
        t.execute("INSERT INTO alt.derivatives_index_futures_1d VALUES ('IF2406','2024-01-02',3500.0,3510.0,3490.0,3502.0,1000.5,1e8,5000.0)")
        l.execute("INSERT INTO main.regime_factor1_index_futures_daily VALUES ('IF2406','2024-01-02',3500.0,3510.0,3490.0,3500.0,1000.0,1e8,5000.0)")
        fut_rep = rec.reconcile_table(t, l, rec.select_specs(["alt.derivatives_index_futures_1d"])[0])
        assert fut_rep.passed is False and "value_drift:close" in fut_rep.reasons  # 2/3500 > 1e-4 fails OHLC, while 0.5/1000 <= 1e-3 passes volume!
        assert fut_rep.value_metrics["volume"]["within_tol_ratio"] == pytest.approx(1.0)

        # Industry 2021-12-13 split.
        t.execute("CREATE TABLE main.equity_industry_membership_1d (instrument_id VARCHAR, trade_date DATE, sw_l1_code VARCHAR, sw_l2_code VARCHAR, zjw_code VARCHAR)")
        l.execute("CREATE TABLE main.industry_membership (stock_code VARCHAR, date DATE, sw_l1_code VARCHAR, sw_l2_code VARCHAR, zjw_code VARCHAR)")
        t.execute("INSERT INTO main.equity_industry_membership_1d VALUES ('601088.XSHG','2021-12-10','801020','801021','B06'),('601088.XSHG','2021-12-13','801950','801951','B06')")
        l.execute("INSERT INTO main.industry_membership VALUES ('601088.XSHG','2021-12-10','801020','801021','B06'),('601088.XSHG','2021-12-13','801020','801021','B06')")
        pre_spec, post_spec = rec.select_specs(["main.equity_industry_membership_1d"])
        assert rec.reconcile_table(t, l, pre_spec).passed is True and rec.reconcile_table(t, l, post_spec).passed is True

    # CLI read-only + R1 P0-8: refuses overwriting input DB via --output-json.
    t_db, l_db = tmp_path / "target.duckdb", tmp_path / "legacy.duckdb"
    with duckdb.connect(str(t_db)) as c:
        c.execute("CREATE TABLE main.ref_trading_calendar (calendar_id VARCHAR, trade_date DATE, is_open BOOLEAN); INSERT INTO main.ref_trading_calendar VALUES ('XSHG','2024-01-02',true),('XSHG','2024-01-03',false)")
    with duckdb.connect(str(l_db)) as c:
        c.execute("CREATE TABLE main.trading_calendar (calendar_id VARCHAR, date DATE, is_open BOOLEAN); INSERT INTO main.trading_calendar VALUES ('XSHG','2024-01-02',true),('XSHG','2024-01-03',false)")
    orig_bytes = t_db.read_bytes()
    buf_bad = io.StringIO()
    with redirect_stdout(buf_bad):
        rc_bad = rec.main(["--target-db", str(t_db), "--legacy-db", str(l_db), "--table", "main.ref_trading_calendar", "--output-json", str(t_db)])
    assert rc_bad == 2 and t_db.read_bytes() == orig_bytes

    seen_paths: list[Path] = []
    real_ro = rec.connect_read_only
    monkeypatch.setattr(rec, "connect_read_only", lambda p, **kw: (seen_paths.append(Path(p)) or real_ro(p, **kw)))
    out_json = tmp_path / "report.json"
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc_ok = rec.main(["--target-db", str(t_db), "--legacy-db", str(l_db), "--table", "main.ref_trading_calendar", "--output-json", str(out_json)])
    assert rc_ok == 0 and seen_paths == [t_db, l_db] and json.loads(out_json.read_text(encoding="utf-8"))["passed"] is True
