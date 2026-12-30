"""Transport protocol, subprocess runner adapter, and Clash DIRECT egress hook for JoinQuant Research."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import http.client
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
from typing import Any, Protocol, runtime_checkable
import urllib.error
import urllib.request

_EGRESS_ERRORS = (http.client.HTTPException, urllib.error.URLError, OSError, ValueError, TypeError, KeyError, json.JSONDecodeError)
_EVALUABLE_RULE_TYPES = frozenset({"DOMAIN", "DOMAIN-SUFFIX", "DOMAIN-KEYWORD", "MATCH"})


class TransportError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        http_status: int | None = None,
        output: str = "",
        cleanup_ok: bool = True,
        cleanup_error: str | None = None,
    ) -> None:
        super().__init__(message)
        self.http_status, self.output = http_status, output
        self.cleanup_ok, self.cleanup_error = cleanup_ok, cleanup_error

@dataclass(frozen=True)
class RemoteRunResult:
    ok: bool
    http_status: int | None = None
    output: str = ""
    error: str | None = None
    cleanup_ok: bool = True
    cleanup_error: str | None = None

@dataclass(frozen=True)
class EgressCheckResult:
    ok: bool
    detail: str = ""
    rule: str | None = None

EgressCheckFn = Callable[[], EgressCheckResult | bool]

@runtime_checkable
class RemoteTransport(Protocol):
    def list_remote(self) -> list[str]: ...
    def upload_bytes(self, remote_name: str, data: bytes) -> None: ...
    def run_extractor(self, remote_extractor: str, remote_config: str, *, notebook_name: str | None = None) -> RemoteRunResult: ...
    def download_file(self, remote_name: str, dest: Path) -> None: ...
    def delete_remote(self, remote_name: str) -> None: ...


class _UnixHTTPConnection(http.client.HTTPConnection):
    """HTTP/1.1 connection over a local AF_UNIX stream socket."""

    def __init__(self, socket_path: str, timeout: float) -> None:
        super().__init__("localhost", timeout=timeout)
        self._socket_path = socket_path

    def connect(self) -> None:
        af_unix = getattr(socket, "AF_UNIX", None)
        if af_unix is None:
            raise OSError("Unix domain sockets (socket.AF_UNIX) are not supported on this platform")
        sock = socket.socket(af_unix, socket.SOCK_STREAM)
        connected = False
        try:
            sock.settimeout(self.timeout)
            sock.connect(self._socket_path)
            connected = True
        finally:
            if not connected:
                sock.close()
        self.sock = sock


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant: {token}")


def _loads_strict_json(raw: bytes) -> Any:
    return json.loads(raw.decode("utf-8"), parse_constant=_reject_json_constant)


def _fetch_json(url: str, headers: dict[str, str], timeout_s: float) -> Any:
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers, method="GET"), timeout=timeout_s) as resp:
        return _loads_strict_json(resp.read())


def _fetch_json_unix(socket_path: str, path: str, headers: dict[str, str], timeout_s: float) -> Any:
    if not socket_path:
        raise ValueError("Empty unix socket path")
    conn = _UnixHTTPConnection(socket_path, timeout=timeout_s)
    try:
        conn.request("GET", path, headers={"Connection": "close", **headers})
        resp = conn.getresponse()
        body = resp.read()
        if resp.status != 200:
            raise OSError(f"HTTP {resp.status} from Clash unix controller for {path}")
        return _loads_strict_json(body)
    finally:
        conn.close()


def make_clash_direct_egress_check(
    controller_url: str | None = None, *, target_host: str = "www.joinquant.com", secret: str | None = None,
    timeout_s: float = 5.0, fetch_json: Callable[[str, dict[str, str], float], Any] | None = None,
) -> Callable[[], EgressCheckResult]:
    """Build a fail-closed preflight hook confirming JoinQuant routes via Clash DIRECT."""
    raw_url = (controller_url or os.environ.get("ALPHAKILN_CLASH_CONTROLLER_URL") or "http://127.0.0.1:9090").strip()
    is_unix = raw_url.lower().startswith("unix://")
    base_url = raw_url.rstrip("/")
    token = secret if secret is not None else os.environ.get("ALPHAKILN_CLASH_SECRET")
    target = target_host.strip().lower().rstrip(".")
    base_domain = ".".join(target.split(".")[-2:])
    if fetch_json is not None:
        fetcher = fetch_json
    elif is_unix:
        sock_path = os.path.expanduser(raw_url[7:].rstrip("/"))

        def _unix_fetcher(url: str, hdrs: dict[str, str], t: float) -> Any:
            return _fetch_json_unix(sock_path, url[len(base_url) :] or "/", hdrs, t)

        fetcher = _unix_fetcher
    else:
        fetcher = _fetch_json

    def _check() -> EgressCheckResult:
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        try:
            cfg_doc = fetcher(f"{base_url}/configs", headers, timeout_s)
            mode = str(cfg_doc.get("mode") or "").strip().lower() if isinstance(cfg_doc, dict) else ""
            if mode not in {"rule", "direct", "global"}:
                return EgressCheckResult(ok=False, detail=f"Unsupported or unknown Clash mode: {mode!r}")
            conns = fetcher(f"{base_url}/connections", headers, timeout_s)
            if not isinstance(conns, dict):
                return EgressCheckResult(ok=False, detail="Invalid Clash /connections response")
            matched = [
                [str(c) for c in (conn.get("chains") or ())]
                for conn in (conns.get("connections") or ())
                if isinstance(conn, dict) and isinstance(conn.get("metadata"), dict)
                and ((h := str(conn["metadata"].get("host") or "").strip().lower().rstrip(".")) in (target, base_domain) or h.endswith(f".{base_domain}"))
            ]
            if matched:
                bad = next((ch for ch in matched if not ch or any(c.upper() != "DIRECT" for c in ch)), None)
                if bad is not None:
                    return EgressCheckResult(ok=False, rule=",".join(bad) or "UNKNOWN", detail=f"Non-DIRECT chain for {target}: {bad}")
                if mode != "global":
                    return EgressCheckResult(ok=True, rule="DIRECT", detail=f"Active Clash connection for {target} is DIRECT (mode={mode})")
            if mode == "direct":
                return EgressCheckResult(ok=True, rule="DIRECT", detail="Clash operation mode is direct")
            if mode == "global":
                gdoc = fetcher(f"{base_url}/proxies/GLOBAL", headers, timeout_s)
                now = str(gdoc.get("now") or "").strip() if isinstance(gdoc, dict) else ""
                return EgressCheckResult(ok=now.upper() == "DIRECT", rule=now or "GLOBAL", detail=f"Clash mode=global now={now!r}")
            rules = fetcher(f"{base_url}/rules", headers, timeout_s)
            if not isinstance(rules, dict):
                return EgressCheckResult(ok=False, detail="Invalid Clash /rules response")
            for item in rules.get("rules") or ():
                if not isinstance(item, dict):
                    continue
                kind, val, proxy = str(item.get("type") or "").strip().upper(), str(item.get("payload") or "").strip().lower().rstrip("."), str(item.get("proxy") or "").strip()
                if kind not in _EVALUABLE_RULE_TYPES:
                    if proxy.upper() != "DIRECT":
                        return EgressCheckResult(ok=False, rule=proxy or "UNKNOWN", detail=f"Earlier unevaluable non-DIRECT rule ({kind},{val}->{proxy}) blocks proof")
                    continue
                if kind == "MATCH" or (val and ((kind == "DOMAIN" and target == val) or (kind == "DOMAIN-SUFFIX" and (target == val or target.endswith(f".{val}"))) or (kind == "DOMAIN-KEYWORD" and val in target))):
                    return EgressCheckResult(ok=proxy.upper() == "DIRECT", rule=proxy or "UNKNOWN", detail=f"Clash rule -> {proxy} for {target}")
            return EgressCheckResult(ok=False, detail=f"No matching Clash DIRECT rule found for {target}")
        except _EGRESS_ERRORS as exc:
            return EgressCheckResult(ok=False, detail=f"Clash egress preflight failed: {exc}")

    return _check


class SubprocessJqTransport:
    """Thin adapter delegating JoinQuant Research operations to an externally configured runner script."""

    def __init__(
        self, runner_script: Path | str | None = None, *, session: str | None = None, cdp_port: str | None = None,
        python_executable: str = sys.executable, timeout_s: float = 600.0,
        command_runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
    ) -> None:
        raw = runner_script or os.environ.get("ALPHAKILN_JQ_RUNNER_SCRIPT")
        self.runner_script = Path(raw).expanduser() if raw else None
        self.session = session or os.environ.get("AGENT_BROWSER_SESSION_OVERRIDE") or "tmpalign"
        self.cdp_port = cdp_port or os.environ.get("AGENT_BROWSER_CDP_PORT")
        self.python_executable, self.timeout_s, self._run = python_executable, float(timeout_s), (command_runner or subprocess.run)

    def _call(self, op: str, *extra: str, check: bool = True) -> tuple[subprocess.CompletedProcess[str], dict[str, Any]]:
        if self.runner_script is None or not self.runner_script.is_file():
            raise TransportError("JoinQuant runner script is not configured or does not exist")
        cmd = [self.python_executable, str(self.runner_script), "--op", op, "--session", self.session] + (["--cdp", str(self.cdp_port)] if self.cdp_port else [])
        try:
            proc = self._run([*cmd, *extra], capture_output=True, text=True, timeout=self.timeout_s, check=False)
        except (OSError, subprocess.SubprocessError) as exc:
            raise TransportError(f"Runner subprocess failed during {op}: {exc}") from exc
        raw = (proc.stdout or "").strip()
        try:
            parsed = json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            parsed = {}
        payload = parsed if isinstance(parsed, dict) else {}
        if check and (proc.returncode != 0 or payload.get("ok") is False):
            raise TransportError(f"{op} failed (rc={proc.returncode}): {(proc.stderr or proc.stdout).strip()}", http_status=payload.get("http_status"), output=(proc.stdout or "") + "\n" + (proc.stderr or ""))
        return proc, payload

    def list_remote(self) -> list[str]:
        _, payload = self._call("list")
        if not isinstance(payload.get("files"), list):
            raise TransportError("list_remote returned invalid files payload")
        return [str(name) for name in payload["files"]]

    def upload_bytes(self, remote_name: str, data: bytes) -> None:
        with tempfile.TemporaryDirectory(prefix="jq_upload_") as tmp_dir:
            local_tmp = Path(tmp_dir) / Path(remote_name).name
            local_tmp.write_bytes(data)
            self._call("upload", "--local-file", str(local_tmp), "--remote-name", remote_name)

    def run_extractor(self, remote_extractor: str, remote_config: str, *, notebook_name: str | None = None) -> RemoteRunResult:
        extra = ("--remote-extractor", remote_extractor, "--remote-config", remote_config) + (("--notebook-name", notebook_name) if notebook_name else ())
        proc, payload = self._call("run", *extra, check=False)
        stderr_txt = (proc.stderr or "").strip()
        output = "\n".join(p for p in (str(payload.get("output") or proc.stdout or "").strip(), stderr_txt) if p)
        cleanup_error = str(payload.get("cleanup_error") or "").strip() or None
        cleanup_ok = (
            payload.get("cleanup_ok") is not False
            and payload.get("kernel_cleaned") is not False
            and payload.get("notebook_cleaned") is not False
            and cleanup_error is None
        )
        ok = proc.returncode == 0 and payload.get("ok", True) is not False and cleanup_ok
        return RemoteRunResult(
            ok=ok,
            http_status=payload.get("http_status"),
            output=output,
            error=None if ok else str(payload.get("error") or cleanup_error or stderr_txt or f"rc={proc.returncode}").strip(),
            cleanup_ok=cleanup_ok,
            cleanup_error=cleanup_error,
        )

    def download_file(self, remote_name: str, dest: Path) -> None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        self._call("download", "--remote-name", remote_name, "--dest", str(dest))
        if not dest.is_file():
            raise TransportError(f"download_file({remote_name}) did not produce {dest}")

    def delete_remote(self, remote_name: str) -> None:
        self._call("delete", "--remote-name", remote_name)
