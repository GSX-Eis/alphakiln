"""Transport protocol, subprocess runner adapter, and Clash DIRECT egress hook for JoinQuant Research."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any, Protocol, runtime_checkable
import urllib.error
import urllib.request

_EGRESS_ERRORS = (urllib.error.URLError, OSError, ValueError, TypeError, KeyError, json.JSONDecodeError)


class TransportError(RuntimeError):
    def __init__(self, message: str, *, http_status: int | None = None, output: str = "") -> None:
        super().__init__(message)
        self.http_status, self.output = http_status, output


@dataclass(frozen=True)
class RemoteRunResult:
    ok: bool
    http_status: int | None = None
    output: str = ""
    error: str | None = None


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


def _fetch_json(url: str, headers: dict[str, str], timeout_s: float) -> Any:
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers, method="GET"), timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def make_clash_direct_egress_check(
    controller_url: str | None = None,
    *,
    target_host: str = "www.joinquant.com",
    secret: str | None = None,
    timeout_s: float = 5.0,
    fetch_json: Callable[[str, dict[str, str], float], Any] | None = None,
) -> Callable[[], EgressCheckResult]:
    """Build a fail-closed preflight hook confirming JoinQuant routes via Clash DIRECT."""
    base_url = (controller_url or os.environ.get("ALPHAKILN_CLASH_CONTROLLER_URL") or "http://127.0.0.1:9090").rstrip("/")
    token = secret if secret is not None else os.environ.get("ALPHAKILN_CLASH_SECRET")
    target = target_host.strip().lower().rstrip(".")
    base_domain = ".".join(target.split(".")[-2:])
    fetcher = fetch_json or _fetch_json

    def _check() -> EgressCheckResult:
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        try:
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
                return EgressCheckResult(ok=True, rule="DIRECT", detail=f"Active Clash connection for {target} is DIRECT")
            rules = fetcher(f"{base_url}/rules", headers, timeout_s)
            if not isinstance(rules, dict):
                return EgressCheckResult(ok=False, detail="Invalid Clash /rules response")
            for item in rules.get("rules") or ():
                if not isinstance(item, dict):
                    continue
                kind, val = str(item.get("type") or "").strip().upper(), str(item.get("payload") or "").strip().lower().rstrip(".")
                if kind == "MATCH" or (val and ((kind == "DOMAIN" and target == val) or (kind == "DOMAIN-SUFFIX" and (target == val or target.endswith(f".{val}"))) or (kind == "DOMAIN-KEYWORD" and val in target))):
                    proxy = str(item.get("proxy") or "").strip()
                    return EgressCheckResult(ok=proxy.upper() == "DIRECT", rule=proxy or "UNKNOWN", detail=f"Clash rule -> {proxy} for {target}")
            return EgressCheckResult(ok=False, detail=f"No matching Clash DIRECT rule found for {target}")
        except _EGRESS_ERRORS as exc:
            return EgressCheckResult(ok=False, detail=f"Clash egress preflight failed: {exc}")

    return _check


class SubprocessJqTransport:
    """Thin adapter delegating JoinQuant Research operations to an externally configured runner script."""

    def __init__(
        self,
        runner_script: Path | str | None = None,
        *,
        session: str | None = None,
        cdp_port: str | None = None,
        python_executable: str = sys.executable,
        timeout_s: float = 600.0,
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
        cmd = [self.python_executable, str(self.runner_script), "--op", op, "--session", self.session]
        if self.cdp_port:
            cmd.extend(["--cdp", str(self.cdp_port)])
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
            raise TransportError(f"{op} failed (rc={proc.returncode}): {(proc.stderr or proc.stdout).strip()}", http_status=payload.get("http_status"), output=(proc.stdout or "") + (proc.stderr or ""))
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
        output = str(payload.get("output") or (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")).strip()
        ok = proc.returncode == 0 and payload.get("ok", True) is not False
        return RemoteRunResult(ok=ok, http_status=payload.get("http_status"), output=output, error=None if ok else str(payload.get("error") or proc.stderr or f"rc={proc.returncode}").strip())

    def download_file(self, remote_name: str, dest: Path) -> None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        self._call("download", "--remote-name", remote_name, "--dest", str(dest))
        if not dest.is_file():
            raise TransportError(f"download_file({remote_name}) did not produce {dest}")

    def delete_remote(self, remote_name: str) -> None:
        self._call("delete", "--remote-name", remote_name)
