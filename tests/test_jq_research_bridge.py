"""Offline unit & boundary tests for JoinQuant Research browser bridge CLI (NERE-3666)."""
from __future__ import annotations

import base64
from collections.abc import Callable
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import subprocess
from typing import Any

import pytest

from data_pipeline.extractors import jq_research_bridge as bridge
from data_pipeline.extractors.jq_transport import SubprocessJqTransport
from data_pipeline.extractors.jq_window_orchestrator import ChunkSpec, WindowConfig, run_window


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
        poll_replies: list[dict[str, Any]] | None = None,
        poll_exception: Exception | None = None,
        kernel_refuses_shutdown: bool = False,
        existing_kernels: set[str] | None = None,
        existing_sessions: dict[str, tuple[str, str]] | None = None,
        reuse_existing_id: tuple[str | None, str] | None = None,
        exists_check_status: int | None = None,
    ) -> None:
        self.current_url = current_url
        self.iframe_url = iframe_url
        self.base_url = base_url
        self.remote_files: dict[str, bytes] = dict(remote_files or {})
        self.upload_status = upload_status
        self.session_status = session_status
        self.run_reply = run_reply or {"done": True, "ok": True, "http_status": 200, "output": "OK", "error": None}
        self.poll_replies = list(poll_replies) if poll_replies is not None else None
        self.poll_exception = poll_exception
        self.kernel_refuses_shutdown = kernel_refuses_shutdown
        self.commands: list[list[str]] = []
        self.timeouts: list[float | None] = []
        self.delete_http_calls: list[str] = []
        self.put_http_calls: list[str] = []
        self.shutdown_calls: int = 0
        self.active_kernels: set[str] = set(existing_kernels or ())
        self.active_sessions: dict[str, tuple[str, str]] = dict(existing_sessions or {})
        self.reuse_existing_id = reuse_existing_id
        self.exists_check_status = exists_check_status
        self.peak_remote_files: int = len(self.remote_files)
        self._upload_parts: list[str] = []
        self._download_buf: tuple[str, str] | None = None
        self._seq: int = 0

    def __call__(self, cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        self.commands.append(list(cmd))
        self.timeouts.append(kwargs.get("timeout"))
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
        if "notebook_already_exists" in js and "?content=0" in js:
            url_arg = json.loads(js.split("req('GET',", 1)[1].split(");", 1)[0])
            name = url_arg.split("api/contents/", 1)[1].split("?", 1)[0]
            if self.exists_check_status is not None:
                st = self.exists_check_status
                return subprocess.CompletedProcess(cmd, 0, json.dumps({"ok": st == 404, "http_status": st, "exists": True if st == 200 else (False if st == 404 else None), "error": None if st == 404 else f"HTTP {st}"}), "")
            if name in self.remote_files:
                return subprocess.CompletedProcess(cmd, 0, json.dumps({"ok": False, "http_status": 200, "exists": True, "error": "notebook_already_exists"}), "")
            return subprocess.CompletedProcess(cmd, 0, json.dumps({"ok": True, "http_status": 404, "exists": False, "error": None}), "")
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
            self.put_http_calls.append(name)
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
            reply = self.poll_replies.pop(0) if self.poll_replies else self.run_reply
            return subprocess.CompletedProcess(cmd, 0, json.dumps(reply), "")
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


# ---- CE-1 & R1/R2 P0-4: HTTP 429 propagation, IOPub drain, and orchestrator first-round stop ----


@pytest.mark.parametrize(
    "case,fake_kwargs,extra_args",
    [
        ("upload_429", {"upload_status": 429}, []),
        ("run_exists_check_429", {"exists_check_status": 429}, ["--notebook-name", "rolling.ipynb"]),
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
    assert res.ok is False and res.stop_reason == "rate_limited" and run_invocations == 1
    assert fake.peak_remote_files <= 4 and "t_nb.ipynb" not in fake.remote_files
    assert any("--cdp" in c and "9222" in c for c in fake.commands)


def test_run_preserves_http_429_during_failed_cleanup() -> None:
    class CleanupTimeout(FakeAgentBrowser):
        def __call__(self, cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            js = cmd[-1]
            if "req('DELETE'" in js and "api/contents/" in js:
                raise subprocess.TimeoutExpired(cmd, 60)
            return super().__call__(cmd, **kwargs)

    rc, reply = _run_bridge_cli(
        ["--op", "run", "--remote-extractor", "ext.py", "--remote-config", "cfg.json", "--notebook-name", "rolling.ipynb"],
        CleanupTimeout(session_status=429),
    )
    assert rc == 1 and reply["ok"] is False and reply["http_status"] == 429
    assert reply["notebook_cleaned"] is False and "notebook_cleanup_exc" in reply["cleanup_error"]


def test_run_drains_iopub_until_done_even_after_early_error() -> None:
    fake = FakeAgentBrowser(
        poll_replies=[
            {"done": False, "ok": False, "http_status": None, "output": "partial\n", "error": "RuntimeError: boom"},
            {"done": True, "ok": False, "http_status": None, "output": "partial\nHTTPError: 429 Too Many Requests\n", "error": "RuntimeError: boom"},
        ]
    )
    rc, reply = _run_bridge_cli(["--op", "run", "--remote-extractor", "ext.py", "--remote-config", "cfg.json"], fake)
    assert rc == 1 and reply["ok"] is False and reply["http_status"] == 429
    assert fake.poll_replies == [] and reply["kernel_cleaned"] is True


def test_run_preserves_observed_429_at_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = [0.0]
    monkeypatch.setattr(bridge.time, "monotonic", lambda: clock[0])
    fake = FakeAgentBrowser(run_reply={
        "done": False, "ok": False, "http_status": None,
        "output": "HTTPError: 429 Too Many Requests\n",
        "error": "RuntimeError: boom",
    })
    reply = bridge.op_run(
        bridge.BrowserClient(command_runner=fake), "ext.py", "cfg.json",
        run_timeout_s=10.0, poll_interval_s=8.0,
        sleep_fn=lambda seconds: clock.__setitem__(0, clock[0] + seconds),
    )
    assert reply["ok"] is False and reply["http_status"] == 429
    assert "429 Too Many Requests" in reply["output"]
    assert reply["kernel_cleaned"] is True


def test_run_preserves_observed_429_on_subsequent_poll_timeout_and_error_only(monkeypatch: pytest.MonkeyPatch) -> None:
    class TimeoutAfter429(FakeAgentBrowser):
        def __init__(self) -> None:
            super().__init__()
            self._polls = 0

        def __call__(self, cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            if "win.__akBridgeRuns&&win.__akBridgeRuns[" in cmd[-1]:
                self._polls += 1
                if self._polls == 1:
                    return subprocess.CompletedProcess(
                        cmd, 0,
                        json.dumps({"done": False, "ok": False, "http_status": None, "output": "HTTPError: 429 Too Many Requests\n", "error": None}),
                        "",
                    )
                raise subprocess.TimeoutExpired(cmd, 10)
            return super().__call__(cmd, **kwargs)

    rc, reply = _run_bridge_cli(["--op", "run", "--remote-extractor", "ext.py", "--remote-config", "cfg.json"], TimeoutAfter429())
    assert rc == 1 and reply["ok"] is False and reply["http_status"] == 429
    assert "429 Too Many Requests" in reply["output"] and reply["kernel_cleaned"] is True

    clock = [0.0]
    monkeypatch.setattr(bridge.time, "monotonic", lambda: clock[0])
    fake_err_only = FakeAgentBrowser(run_reply={"done": False, "ok": False, "http_status": None, "output": "", "error": "HTTPError: 429 Too Many Requests"})
    reply_err = bridge.op_run(
        bridge.BrowserClient(command_runner=fake_err_only), "ext.py", "cfg.json",
        run_timeout_s=10.0, poll_interval_s=8.0,
        sleep_fn=lambda seconds: clock.__setitem__(0, clock[0] + seconds),
    )
    assert reply_err["ok"] is False and reply_err["http_status"] == 429 and reply_err["kernel_cleaned"] is True


# ---- R1 P0-1, P0-2, P0-3 & R2 P0-3: SystemExit(0), Base64 wrapping, unified timeout + cleanup reserve ----


def test_runner_cell_accepts_successful_cli_exit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    import sys

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", [])
    monkeypatch.setenv("JQ_EXTRACTOR_CONFIG", "original.json")
    (tmp_path / "extract.py").write_text(
        "import sys\nassert sys.argv[1:] == ['--config', 'chunk.config.json']\nprint('completed')\nraise SystemExit(0)\n",
        encoding="utf-8",
    )
    notebook = bridge.build_runner_notebook("extract.py", "chunk.config.json")
    exec(notebook["cells"][0]["source"], {})
    assert capsys.readouterr().out == "completed\n"

    (tmp_path / "fail_extract.py").write_text("raise SystemExit(2)\n", encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        exec(bridge.build_runner_notebook("fail_extract.py", "chunk.config.json")["cells"][0]["source"], {})
    assert exc.value.code == 2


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


def test_shutdown_requires_a_successful_kernel_inventory() -> None:
    class OfflineBrowser:
        def eval_json(self, source: str, *, timeout_s: float | None = None) -> dict[str, Any]:
            harness = (
                "class XHR { open() {} setRequestHeader() {} send() { this.status = 503; this.responseText = ''; } }\n"
                "const document = {querySelector: () => null, cookie: ''};\n"
                "const window = {XMLHttpRequest: XHR};\n"
                "const code = require('fs').readFileSync(0, 'utf8');\n"
                "console.log(eval(code));\n"
            )
            return json.loads(subprocess.check_output(["node", "-e", harness], input=source, text=True))

    reply = bridge._shutdown_kernel(OfflineBrowser(), "/demo/", session_id="session", kernel_id="kernel")  # type: ignore[arg-type]
    assert reply["ok"] is False and bridge.DEFAULT_RUN_TIMEOUT_S < 600.0


def test_run_timeout_includes_setup_and_reserves_cleanup(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = [0.0]
    monkeypatch.setattr(bridge.time, "monotonic", lambda: clock[0])

    class SlowSetup(FakeAgentBrowser):
        def __call__(self, cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            if "invalid_runtime_snapshot" in cmd[-1]:
                clock[0] += 90
            return super().__call__(cmd, **kwargs)

    fake = SlowSetup(run_reply={"done": False, "ok": False, "error": None})
    result = bridge.op_run(
        bridge.BrowserClient(command_runner=fake),
        "ext.py",
        "cfg.json",
        sleep_fn=lambda seconds: clock.__setitem__(0, clock[0] + seconds),
    )
    assert result["ok"] is False and result["kernel_cleaned"] is True
    assert clock[0] < 600 and fake.shutdown_calls == 1
    assert fake.timeouts[-1] is not None and fake.timeouts[-1] <= 30.0


# ---- R1/R2 P0-7 & P0-9: Ephemeral notebook deletion failure, pre-PUT existence check, ownership ----


def test_run_stops_when_ephemeral_notebook_removal_fails() -> None:
    class NotebookDeleteFailed(FakeAgentBrowser):
        def __call__(self, cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            js = cmd[-1]
            if "req('DELETE'" in js and "api/contents/" in js:
                return subprocess.CompletedProcess(cmd, 0, json.dumps({"ok": False, "http_status": 503}), "")
            return super().__call__(cmd, **kwargs)

    fake = NotebookDeleteFailed()
    rc, reply = _run_bridge_cli(
        ["--op", "run", "--remote-extractor", "ext.py", "--remote-config", "cfg.json", "--notebook-name", "rolling.ipynb"],
        fake,
    )
    assert rc == 1 and reply["ok"] is False and reply["http_status"] == 503
    assert reply["kernel_cleaned"] is True and reply["notebook_cleaned"] is False
    assert not any("new win.WebSocket(" in cmd[-1] for cmd in fake.commands)


def test_untracked_default_notebook_and_file_session_ownership() -> None:
    fake = FakeAgentBrowser(existing_kernels={"user-k"}, existing_sessions={"user-s": ("user_nb.ipynb", "user-k")})
    rc, reply = _run_bridge_cli(["--op", "run", "--remote-extractor", "t_ext.py", "--remote-config", "t_chunk.config.json"], fake)
    assert rc == 0 and reply["ok"] and bridge.DEFAULT_ROLLING_NOTEBOOK not in fake.remote_files
    assert "user-k" in fake.active_kernels and "user-s" in fake.active_sessions

    # R2 P0-9: Closed existing notebook with no active session MUST NOT be overwritten or deleted.
    fake_existing = FakeAgentBrowser(remote_files={"closed_user.ipynb": b'{"cells":[]}'})
    rc_e, rep_e = _run_bridge_cli(["--op", "run", "--remote-extractor", "t_ext.py", "--remote-config", "c.json", "--notebook-name", "closed_user.ipynb"], fake_existing)
    assert rc_e == 1 and rep_e["ok"] is False and rep_e["http_status"] == 200 and rep_e["error"] == "notebook_already_exists"
    assert fake_existing.put_http_calls == [] and fake_existing.delete_http_calls == [] and fake_existing.remote_files["closed_user.ipynb"] == b'{"cells":[]}'

    # Refuse overwriting currently open notebook.
    fake_open = FakeAgentBrowser(current_url="https://www.joinquant.com/user/demo/notebooks/open_nb.ipynb", existing_kernels={"user-k"})
    rc_o, rep_o = _run_bridge_cli(["--op", "run", "--remote-extractor", "t_ext.py", "--remote-config", "c.json", "--notebook-name", "open_nb.ipynb"], fake_open)
    assert rc_o == 1 and rep_o["error"] == "refuse_overwrite_open_notebook" and fake_open.shutdown_calls == 0

    # Refuse hijacking/deleting a pre-existing session or reused kernel.
    fake_reuse = FakeAgentBrowser(existing_kernels={"user-k"}, existing_sessions={"user-s": ("other.ipynb", "user-k")}, reuse_existing_id=("user-s", "user-k"))
    rc_r, rep_r = _run_bridge_cli(["--op", "run", "--remote-extractor", "t_ext.py", "--remote-config", "c.json", "--notebook-name", "task.ipynb"], fake_reuse)
    assert rc_r == 1 and rep_r["error"] == "reused_existing_session"
    assert fake_reuse.shutdown_calls == 0 and "user-k" in fake_reuse.active_kernels and "task.ipynb" not in fake_reuse.remote_files


# ---- CE-2 & CE-3: Delete open notebook guard, forbidden commands, kernel cleanup in finally ----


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


# ---- NERE-3676 C1/C2/C3: Real JS execution of _JS_PRE GET cache-busting and non-GET preservation ----


def _exec_js_snippets_in_node(
    snippets: list[str],
    *,
    cookie: str = "_xsrf=xsrf_tok_123",
    fixed_now: int | None = None,
    fixed_random: float | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Execute generated bridge JS snippets in one Node VM sharing ``window`` and record all XHR calls."""
    harness = r"""
const fs = require('fs');
const payload = JSON.parse(fs.readFileSync(0, 'utf8'));
if (payload.fixed_now !== null) Date.now = () => payload.fixed_now;
if (payload.fixed_random !== null) Math.random = () => payload.fixed_random;
const calls = [];
class XHR {
  constructor() { this.headers = {}; this.status = 200; this.responseText = '{}'; }
  open(method, url, asyncFlag) { this.method = method; this.url = url; this.asyncFlag = asyncFlag; }
  setRequestHeader(k, v) { this.headers[k] = v; }
  send(body) {
    calls.push({ method: this.method, url: this.url, headers: { ...this.headers }, has_body: body !== undefined });
    const path = String(this.url || '').split('?')[0];
    if (this.method === 'GET' && path.endsWith('/api/contents')) {
      this.status = 200; this.responseText = JSON.stringify({ content: [{ name: 'a.parquet' }] });
    } else if (this.method === 'GET' && path.includes('/api/contents/') && String(this.url).includes('content=0')) {
      this.status = 404; this.responseText = '';
    } else if (this.method === 'GET' && path.includes('/api/contents/')) {
      this.status = 200; this.responseText = JSON.stringify({ content: 'ZGF0YQ==', format: 'base64' });
    } else if (this.method === 'GET' && (path.endsWith('/api/kernels') || path.endsWith('/api/sessions'))) {
      this.status = 200; this.responseText = '[]';
    } else if (this.method === 'PUT' || this.method === 'POST') {
      this.status = 201; this.responseText = JSON.stringify({ id: 'k1', kernel: { id: 'k1' } });
    } else if (this.method === 'DELETE') {
      this.status = 204; this.responseText = '';
    }
  }
}
const document = { querySelector: () => null, cookie: payload.cookie, body: { getAttribute: () => '/demo/' } };
const window = { XMLHttpRequest: XHR, location: { href: 'https://www.joinquant.com/user/demo/tree', protocol: 'https:', host: 'www.joinquant.com' } };
const results = payload.snippets.map((src) => JSON.parse(eval(src)));
console.log(JSON.stringify({ calls, results }));
"""
    raw = subprocess.check_output(
        ["node", "-e", harness],
        input=json.dumps({"snippets": snippets, "cookie": cookie, "fixed_now": fixed_now, "fixed_random": fixed_random}),
        text=True,
    )
    parsed = json.loads(raw)
    return parsed["calls"], parsed["results"]


def _capture_bridge_js(action: Callable[[bridge.BrowserClient], Any], *, current_url: str = "https://www.joinquant.com/user/demo/tree") -> list[str]:
    """Capture generated JS snippets emitted by a bridge operation while driving it via FakeAgentBrowser."""
    captured: list[str] = []
    fake = FakeAgentBrowser(current_url=current_url, remote_files={"chunk.bin": b"data"})

    def _recording_runner(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if "eval" in cmd:
            captured.append(cmd[cmd.index("eval") + 1])
        return fake(cmd, **kwargs)

    action(bridge.BrowserClient(session="tmpalign", command_runner=_recording_runner))
    return captured


@pytest.mark.parametrize(
    ("op_name", "expected_prefix", "expected_sep"),
    [
        ("op_list", "/user/demo/api/contents?content=1", "&"),
        ("op_download", "/user/demo/api/contents/chunk.bin?content=1&type=file", "&"),
        ("_check_content_absent", "/user/demo/api/contents/nb.ipynb?content=0", "&"),
        ("_snapshot_runtime", "/user/demo/api/kernels", "?"),
        ("_shutdown_kernel", "/user/demo/api/kernels", "?"),
    ],
)
def test_nere3676_c1_all_get_paths_append_cache_buster_and_headers(
    tmp_path: Path, op_name: str, expected_prefix: str, expected_sep: str
) -> None:
    """NERE-3676 C1: every GET path appends ?_= or &_= cache buster and sets Cache-Control/Pragma: no-cache."""
    if op_name == "op_list":
        snippets = _capture_bridge_js(bridge.op_list)
        target_js = [s for s in snippets if "api/contents?content=1" in s]
    elif op_name == "op_download":
        snippets = _capture_bridge_js(lambda c: bridge.op_download(c, "chunk.bin", tmp_path / "dl.bin"))
        target_js = [s for s in snippets if "win.__akBridgeDownload={" in s]
    elif op_name == "_check_content_absent":
        snippets = _capture_bridge_js(lambda c: bridge._check_content_absent(c, "/user/demo/", "nb.ipynb"))
        target_js = snippets
    elif op_name == "_snapshot_runtime":
        snippets = _capture_bridge_js(lambda c: bridge._snapshot_runtime(c, "/user/demo/"))
        target_js = snippets
    else:
        snippets = _capture_bridge_js(lambda c: bridge._shutdown_kernel(c, "/user/demo/", session_id="s1", kernel_id="k1"))
        target_js = snippets

    assert len(target_js) == 1
    calls, _ = _exec_js_snippets_in_node(target_js)
    get_calls = [c for c in calls if c["method"] == "GET"]
    assert get_calls, f"expected GET call for {op_name}"
    assert any(c["url"].startswith(f"{expected_prefix}{expected_sep}_=") for c in get_calls), get_calls
    for call in get_calls:
        assert call["url"].count("?") == 1, call["url"]
        assert "_=" in call["url"] and len(call["url"].split("_=", 1)[1]) >= 10
        assert call["headers"].get("Cache-Control") == "no-cache"
        assert call["headers"].get("Pragma") == "no-cache"
        assert "X-XSRFToken" not in call["headers"]


def test_nere3676_c2_non_get_paths_omit_cache_buster_and_keep_xsrf(tmp_path: Path) -> None:
    """NERE-3676 C2: PUT/DELETE/POST requests never append _= and preserve X-XSRFToken & Content-Type."""
    src = tmp_path / "payload.bin"
    src.write_bytes(b"hello")
    put_snippets = [s for s in _capture_bridge_js(lambda c: bridge.op_upload(c, src, "payload.bin")) if "req('PUT'," in s]
    del_snippets = [s for s in _capture_bridge_js(lambda c: bridge.op_delete(c, "chunk.bin")) if "req('DELETE'," in s]
    run_snippets = [s for s in _capture_bridge_js(lambda c: bridge.op_run(c, "ext.py", "cfg.json")) if "req('POST'," in s]
    assert len(put_snippets) == 1 and len(del_snippets) == 1 and len(run_snippets) == 1

    calls, _ = _exec_js_snippets_in_node(put_snippets + del_snippets + run_snippets, cookie="_xsrf=tok_abc")
    assert [c["method"] for c in calls] == ["PUT", "DELETE", "POST"]
    for call in calls:
        assert "_=" not in call["url"] and "?" not in call["url"], call
        assert call["headers"].get("X-XSRFToken") == "tok_abc"
        assert "Cache-Control" not in call["headers"]
        assert "Pragma" not in call["headers"]
    assert calls[0]["headers"].get("Content-Type") == "application/json"
    assert calls[2]["headers"].get("Content-Type") == "application/json"


def test_nere3676_c3_same_millisecond_consecutive_gets_produce_distinct_urls() -> None:
    """NERE-3676 C3: two GETs in the same millisecond (even with fixed Math.random) get strictly different URLs."""
    list_js = [s for s in _capture_bridge_js(bridge.op_list) if "api/contents?content=1" in s][0]
    calls_same_win, _ = _exec_js_snippets_in_node([list_js, list_js], fixed_now=1700000000000, fixed_random=0.5)
    assert len(calls_same_win) == 2
    assert calls_same_win[0]["url"] != calls_same_win[1]["url"]

    # Two independent window instances in the same millisecond still diverge via random suffix.
    c1, _ = _exec_js_snippets_in_node([list_js], fixed_now=1700000000000)
    c2, _ = _exec_js_snippets_in_node([list_js], fixed_now=1700000000000)
    assert c1[0]["url"] != c2[0]["url"]


# ---- NERE-3756 CB4: End-to-end bridge -> SubprocessJqTransport -> orchestrator kernel_still_alive ----


def test_nere3756_cb4_kernel_still_alive_propagates_to_orchestrator_without_resume_mask(tmp_path: Path) -> None:
    """NERE-3756 CB4: bridge kernel_still_alive sets cleanup_ok=False and halts run_window even with valid remote pair."""
    import hashlib
    import pyarrow as pa
    import pyarrow.parquet as pq

    c1, c2 = ChunkSpec("c1", {"window": "c1"}), ChunkSpec("c2", {"window": "c2"})
    table = pa.table({"instrument_id": ["000001.XSHE"], "trade_date": ["2024-01-02"]})
    sink = pa.BufferOutputStream()
    pq.write_table(table, sink)
    pq_bytes = sink.getvalue().to_pybytes()
    res_bytes = json.dumps({
        "chunk_id": "c1",
        "config_sha256": c1.config_sha256(),
        "sha256": hashlib.sha256(pq_bytes).hexdigest(),
        "rows": 1,
        "api_calls": 1,
        "api_raw_rows": 1,
    }).encode("utf-8")

    class _WriteThenRefuseShutdownBrowser(FakeAgentBrowser):
        def __call__(self, cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            if len(cmd) >= 2 and "new win.WebSocket(" in cmd[-1]:
                self.remote_files["t_c1.parquet"] = pq_bytes
                self.remote_files["t_c1.result.json"] = res_bytes
            return super().__call__(cmd, **kwargs)

    fake = _WriteThenRefuseShutdownBrowser(
        remote_files={"t_ext.py": b"print('ok')"},
        kernel_refuses_shutdown=True,
    )
    run_payloads: list[dict[str, Any]] = []

    def _inprocess_runner(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        argv = cmd[2:]
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = bridge.main(argv, command_runner=fake, sleep_fn=lambda _: None)
        out = buf.getvalue()
        if "--op" in argv and argv[argv.index("--op") + 1] == "run":
            run_payloads.append(json.loads(out.strip()))
        return subprocess.CompletedProcess(cmd, rc, out, "")

    transport = SubprocessJqTransport(
        runner_script=Path(bridge.__file__),
        session="tmpalign",
        command_runner=_inprocess_runner,
    )
    cfg = WindowConfig(
        dataset="demo_ds",
        task_prefix="t_",
        remote_extractor="t_ext.py",
        work_dir=tmp_path,
        chunks=(c1, c2),
        max_consecutive_failures=3,
    )
    res = run_window(cfg, transport)

    assert len(run_payloads) == 1
    assert run_payloads[0]["ok"] is False
    assert run_payloads[0]["cleanup_ok"] is False
    assert run_payloads[0]["kernel_cleaned"] is False
    assert run_payloads[0]["cleanup_error"] == "kernel_still_alive"
    assert res.ok is False
    assert res.stop_reason == "kernel_still_alive"
    assert res.completed_chunks == []
    assert res.failed_chunks == ["c1"]
    assert "t_c2.config.json" not in fake.remote_files
    audit_lines = [json.loads(ln) for ln in cfg.resolved_audit_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert any(ev["event"] == "chunk_failed" and ev["status"] == "kernel_still_alive" for ev in audit_lines)
    assert audit_lines[-1]["event"] == "window_aborted" and audit_lines[-1]["stop_reason"] == "kernel_still_alive"
