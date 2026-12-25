"""Persistent JSON-lines worker for the local stdio MCP server."""
from __future__ import annotations

from collections import OrderedDict
from contextlib import redirect_stdout
import copy
import hashlib
import importlib
import importlib.machinery
import io
import json
import linecache
import os
from pathlib import Path
import stat
import sys
from typing import Any, Callable

from tools.backtest_backends.strategy_loader import (
    OPERATOR_STRATEGY_ROOTS_ENV,
    disable_external_strategy_loading,
    lock_external_strategies_disabled,
)

_MAX_CACHE_ENTRIES, _MAX_CACHE_BYTES = 32, 256 * 1024 * 1024
_PACKAGE_ROOT = Path(__file__).resolve().parents[1].resolve()
_PREFIX_ROOTS = tuple({Path(sys.prefix).resolve(), Path(sys.base_prefix).resolve()})
_CORE_PACKAGES = frozenset({"backtest_and_analysis", "data_pipeline", "examples", "factor_mining", "factor_synthesis", "scripts", "slots", "targets", "tools", "utils", "tests"})
_CORE_ROOT_FILES = frozenset({"run_analysis_main.py", "run_factor_synthesis.py", "run_symbolic_factor_mining.py"})


def _file_fingerprint(path: Path) -> tuple[str, int, int, str] | None:
    resolved = path.expanduser().resolve()
    with resolved.open("rb") as fh:
        st = os.fstat(fh.fileno())
        if not stat.S_ISREG(st.st_mode) or st.st_size > _MAX_CACHE_BYTES:
            return None
        digest = hashlib.file_digest(fh, "sha256").hexdigest()
    return (str(resolved), st.st_mtime_ns, st.st_size, digest)


def _db_fingerprint(path: Path) -> tuple[Any, ...] | None:
    resolved = path.expanduser().resolve()
    main_fp = _file_fingerprint(resolved)
    if main_fp is None or len(main_fp) < 4 or main_fp[3] is None:
        return None
    sidecars: list[tuple[str, int, int, str] | None] = []
    for ext in (".wal", ".shm"):
        sidecar = Path(f"{resolved}{ext}")
        try:
            sidecar.lstat()
        except FileNotFoundError:
            sidecars.append(None)
            continue
        sc_fp = _file_fingerprint(sidecar)
        if sc_fp is None or len(sc_fp) < 4 or sc_fp[3] is None:
            return None
        sidecars.append(sc_fp)
    return (main_fp, *sidecars)


class _ReadOnlyWorkerCache:
    """Bounded LRU cache keyed by canonical path and file/sidecar fingerprints."""

    def __init__(self, max_entries: int = _MAX_CACHE_ENTRIES, max_bytes: int = _MAX_CACHE_BYTES) -> None:
        self.max_entries, self.max_bytes, self._entries, self._total_bytes = max_entries, max_bytes, OrderedDict(), 0

    def get(self, key: tuple[Any, ...]) -> tuple[bool, Any]:
        if (entry := self._entries.get(key)) is None:
            return False, None
        self._entries.move_to_end(key)
        return True, entry[1]

    def put(self, key: tuple[Any, ...], value: Any, nbytes: int) -> None:
        if (size := max(0, int(nbytes))) > self.max_bytes:
            return
        if (old := self._entries.pop(key, None)) is not None:
            self._total_bytes -= old[0]
        self._entries[key] = (size, value)
        self._total_bytes += size
        while len(self._entries) > self.max_entries or self._total_bytes > self.max_bytes:
            self._total_bytes -= self._entries.popitem(last=False)[1][0]


class _StderrTee:
    def __init__(self, primary: Any, capture: io.StringIO) -> None:
        self._primary, self._capture = primary, capture

    encoding = property(lambda self: getattr(self._primary, "encoding", "utf-8"))
    isatty = lambda self: bool(getattr(self._primary, "isatty", lambda: False)())  # noqa: E731
    flush = lambda self: self._primary.flush()  # noqa: E731
    write = lambda self, s: (self._capture.write(s), self._primary.write(s))[1]  # noqa: E731


def _install_read_only_caches(cache: _ReadOnlyWorkerCache) -> None:
    import backtest_and_analysis.time_series as ts_pkg, backtest_and_analysis.time_series.csv_reader as ts_csv_reader
    import pandas as pd, tools.demo_cli as demo_cli, backtest_and_analysis.bar_evaluation as bar_eval_pkg, backtest_and_analysis.bar_evaluation.query as bar_query, utils.contracts.csv_reader as csv_reader
    from utils.batch_shared_data import _frame_nbytes, freeze_pandas_buffers

    def _wrap_df(kind: str, orig: Callable[..., pd.DataFrame]) -> Callable[..., pd.DataFrame]:
        def _cached(path: str | Path) -> pd.DataFrame:
            try:
                fp = _file_fingerprint(Path(path))
                key: tuple[Any, ...] | None = (
                    ("df", kind, fp) if fp is not None and len(fp) >= 4 and fp[3] is not None else None
                )
            except OSError:
                key = None
            if key is None:
                return orig(path)
            hit, cached = cache.get(key)
            if hit:
                out = cached[0].copy(deep=True); out.attrs = copy.deepcopy(cached[1])
                return out
            frame = orig(path)
            stored = frame.copy(deep=True); freeze_pandas_buffers(stored)
            cache.put(key, (stored, copy.deepcopy(frame.attrs)), _frame_nbytes(stored))
            return frame
        return _cached

    cached_bar, cached_factor = _wrap_df("bar_csv", csv_reader.read_bar_csv), _wrap_df("factor_csv", csv_reader.read_factor_csv)
    csv_reader.read_bar_csv = ts_csv_reader.read_bar_csv = ts_pkg.read_bar_csv = cached_bar
    csv_reader.read_factor_csv = ts_csv_reader.read_factor_csv = ts_pkg.read_factor_csv = cached_factor
    demo_cli.read_prices = _wrap_df("prices_csv", demo_cli.read_prices)
    orig_query = bar_query.query_bar_evaluations

    def _cached_query(db_path: str | Path, **kwargs: Any) -> dict[str, Any]:
        try:
            fp = _db_fingerprint(Path(db_path))
            key: tuple[Any, ...] | None = (
                ("bar_eval", fp, json.dumps(kwargs, sort_keys=True, default=str)) if fp is not None else None
            )
        except OSError:
            key = None
        if key is None:
            return orig_query(db_path, **kwargs)
        hit, cached = cache.get(key)
        if hit:
            return copy.deepcopy(cached)
        payload = orig_query(db_path, **kwargs)
        cache.put(key, copy.deepcopy(payload), len(json.dumps(payload, default=str).encode("utf-8")))
        return payload

    bar_query.query_bar_evaluations = bar_eval_pkg.query_bar_evaluations = _cached_query


def _is_static_module_path(path: Path) -> bool:
    if any(p in path.parts for p in ("site-packages", "dist-packages")) or any(path.is_relative_to(r) for r in _PREFIX_ROOTS) or (path.parent == _PACKAGE_ROOT and path.name in _CORE_ROOT_FILES):
        return True
    return any(path.is_relative_to(_PACKAGE_ROOT / pkg) for pkg in _CORE_PACKAGES)


def _install_dynamic_source_loader() -> None:
    loader_cls = importlib.machinery.SourceFileLoader
    if getattr(loader_cls.get_code, "_mcp_worker_wrapped", False):
        return
    orig_get_code = loader_cls.get_code

    def _get_code(self: importlib.machinery.SourceFileLoader, fullname: str) -> Any:
        try:
            source_path = self.get_filename(fullname)
            is_static = _is_static_module_path(Path(source_path).resolve())
        except OSError:
            source_path, is_static = self.path, False
        if is_static:
            return orig_get_code(self, fullname)
        return self.source_to_code(self.get_data(source_path), source_path)

    _get_code._mcp_worker_wrapped = True  # type: ignore[attr-defined]
    loader_cls.get_code = _get_code  # type: ignore[method-assign]


def _evict_dynamic_user_modules() -> None:
    sys.dont_write_bytecode = True
    _install_dynamic_source_loader()
    linecache.clearcache(); importlib.invalidate_caches()
    for name in list(sys.modules):
        mod = sys.modules.get(name)
        if name.startswith("_factor_loader_") or mod is None: sys.modules.pop(name, None); continue
        paths = [getattr(mod, "__file__", None)] if getattr(mod, "__file__", None) else list(getattr(mod, "__path__", None) or ())
        if paths:
            try:
                if not all(_is_static_module_path(Path(p).resolve()) for p in paths): sys.modules.pop(name, None)
            except (OSError, RuntimeError, TypeError): sys.modules.pop(name, None)


_error_response = lambda exit_code, code, message, fix: {"ok": False, "exit_code": exit_code, "error": {"code": code, "message": message, "fix": fix, "retryable": False}}  # noqa: E731


def _run_demo_cli(argv: list[str]) -> dict[str, Any]:
    import tools.demo_cli as demo_cli
    from utils.local_outputs import json_compatible
    captured: list[dict[str, Any]] = []
    orig_emit = demo_cli._emit_json
    demo_cli._emit_json = lambda payload, *, compact: captured.append(json_compatible(payload))
    try: rc = demo_cli.main(argv)
    finally: demo_cli._emit_json = orig_emit
    return captured[-1] if captured else {"ok": rc == 0, "exit_code": int(rc)}


def _normalize_harness_payload(payload: Any, exit_code: int, command: str) -> dict[str, Any]:
    fix = f"Check arguments and inputs for {command}, then re-run."
    if not isinstance(payload, dict):
        return _error_response(exit_code or 1, "cli_execution_failed", f"{command} returned invalid payload.", fix)
    out = dict(payload)
    if "ok" not in out:
        exec_b = out.get("execution") if isinstance(out.get("execution"), dict) else {}
        ok = (exit_code == 0) and (exec_b.get("status") in (None, "succeeded"))
        out["ok"], out["exit_code"] = ok, int(exit_code)
        if not ok:
            metrics = out.get("metrics") if isinstance(out.get("metrics"), dict) else {}
            errors = exec_b.get("errors") if isinstance(exec_b.get("errors"), list) else []
            first = errors[0].get("error") if errors and isinstance(errors[0], dict) else None
            out["error"] = {"code": str(metrics.get("error_code") or "cli_execution_failed"), "message": str(first or f"{command} failed with exit code {exit_code}."), "fix": fix, "retryable": False}
    elif out.get("ok") is False:
        err = dict(out.get("error")) if isinstance(out.get("error"), dict) else {}
        for k, v in (("code", "cli_execution_failed"), ("message", f"{command} failed."), ("fix", fix), ("retryable", False)):
            err.setdefault(k, v)
        out["error"], out["exit_code"] = err, int(out.get("exit_code", exit_code) or 1)
    return out


def _run_agent_harness(argv: list[str]) -> dict[str, Any]:
    import tools.agent_harness.cli as harness_cli, tools.demo_cli as demo_cli
    command = argv[0] if argv else "agent_harness"
    captured, orig_emit, orig_stderr, err_buf = [], harness_cli._emit_json, sys.stderr, io.StringIO()
    harness_cli._emit_json = lambda payload, *, exit_code, allow_nan=True: (captured.append((payload, int(exit_code))), int(exit_code))[1]
    sys.stderr, rc = _StderrTee(orig_stderr, err_buf), 0
    try:
        with redirect_stdout(sys.stderr):
            try: rc = int(harness_cli.main(argv))
            except SystemExit as exc: rc = int(exc.code) if isinstance(exc.code, int) else 2
    finally: demo_cli._flush_c_stdio(); sys.stderr, harness_cli._emit_json = orig_stderr, orig_emit
    if captured: return _normalize_harness_payload(*captured[-1], command)
    err_lines = [line.strip() for line in err_buf.getvalue().splitlines() if line.strip()]
    return _error_response(rc or 2, "invalid_arguments" if rc == 2 else "cli_execution_failed", err_lines[-1] if err_lines else f"{command} exited with status {rc}.", f"Check arguments for {command}.")


def _resolve_user_path(raw: str | Path) -> Path:
    try:
        return Path(raw).expanduser().resolve()
    except RuntimeError as exc:
        raise ValueError(str(exc)) from exc


def _run_export_strategy_dry_run(spec: dict[str, Any]) -> dict[str, Any]:
    from factor_synthesis.strategy_bundle import verify_strategy_bundle
    from targets import DeployTargetError, build_default_target_registry
    from tools.agent_harness.handlers.deploy import validate_export_output_dir

    bdir, target_name, out_dir = (str(spec.get(k) or "") for k in ("bundle_dir", "target", "output_dir"))
    fix = "Pass a valid StrategyBundle directory, target ('jq_cloud' or 'signal_export'), and non-protected output_dir."
    if target_name not in ("jq_cloud", "signal_export") or not bdir.strip() or not out_dir.strip():
        return _error_response(2, "invalid_arguments", "Valid bundle_dir, target, and output_dir are required.", fix)
    try:
        bdir_path = _resolve_user_path(bdir)
        bundle, target = verify_strategy_bundle(bdir_path), build_default_target_registry().get(target_name)
        if target_name == "jq_cloud" and (spec.get("target_positions") or spec.get("current_positions")):
            raise ValueError("target_positions and current_positions require target='signal_export'")
        if target_name != "jq_cloud" and (spec.get("factor_files") or spec.get("requirements")):
            raise ValueError("factor_files and requirements require target='jq_cloud'")
        opts = {"factor_files": spec.get("factor_files"), "requirements_path": spec.get("requirements")} if target_name == "jq_cloud" else {}
        compat = target.check_compatibility(bundle, bundle_dir=bdir_path, **opts)
        if not compat.compatible:
            raise DeployTargetError(compat.issues[0].message, code=compat.issues[0].code)
        root = validate_export_output_dir(
            out_dir,
            target_name=target_name,
            bundle_dir=bdir_path,
            factor_files=spec.get("factor_files"),
            requirements=spec.get("requirements"),
            target_positions=spec.get("target_positions"),
            current_positions=spec.get("current_positions"),
        )
        return {"ok": True, "exit_code": 0, "command": "export-strategy", "dry_run": True,
                "plan": {"bundle_dir": str(bdir_path), "target": target_name, "output_dir": str(root), "bundle_hash": bundle.bundle_hash, "compatible": True},
                "metrics": {"bundle_hash": bundle.bundle_hash, "compatibility": compat.to_dict()},
                "next_actions": ["Run again with dry_run=False to export deployment artifacts."]}
    except (DeployTargetError, ValueError, TypeError, KeyError, OSError) as exc:
        return _error_response(2, str(getattr(exc, "code", None) or "invalid_input"), str(exc) or type(exc).__name__, fix)


def _handle_request(req: dict[str, Any]) -> dict[str, Any]:
    prev_env, prev_sys_path = os.environ.copy(), list(sys.path)
    try:
        prev_cwd: str | None = os.getcwd()
    except OSError:
        prev_cwd = None
    entrypoint: Any = None
    argv: list[str] = []
    try:
        try:
            entrypoint = req.get("entrypoint")
            raw_argv = req.get("argv")
            if raw_argv is not None and not isinstance(raw_argv, (list, tuple)):
                return _error_response(2, "invalid_arguments", "Worker argv must be a list of strings.", "Pass argv as a JSON array.")
            argv = [str(a) for a in (raw_argv or ())]
            req_cwd, req_env = str(req.get("cwd") or ""), req.get("env") if isinstance(req.get("env"), dict) else {}
            if not req_cwd or "\x00" in req_cwd or not os.path.isdir(req_cwd):
                return _error_response(2, "invalid_input", f"Working directory does not exist: {req_cwd!r}", "Pass an existing cwd.")
            _evict_dynamic_user_modules()
            os.environ.clear(); os.environ.update({str(k): str(v) for k, v in req_env.items()})
            os.environ.pop(OPERATOR_STRATEGY_ROOTS_ENV, None)
            for part in reversed([p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]):
                if part not in sys.path:
                    sys.path.insert(0, part)
            os.chdir(req_cwd)
            with disable_external_strategy_loading():
                if entrypoint == "demo_cli":
                    return _run_demo_cli(argv)
                if entrypoint == "agent_harness":
                    return _run_agent_harness(argv)
                if entrypoint == "export_strategy_dry_run":
                    spec = req.get("spec")
                    if spec is not None and not isinstance(spec, dict):
                        return _error_response(2, "invalid_arguments", "Worker spec must be a JSON object.", "Pass spec as a JSON object.")
                    return _run_export_strategy_dry_run(spec or {})
                return _error_response(2, "invalid_arguments", f"Unsupported worker entrypoint: {entrypoint!r}", "Use demo_cli or agent_harness.")
        finally:
            sys.path[:] = prev_sys_path
            if prev_cwd is not None:
                try: os.chdir(prev_cwd)
                except OSError: pass
            os.environ.clear(); os.environ.update(prev_env); _evict_dynamic_user_modules()
    except Exception as exc:
        fix = f"Check {argv[0] if argv else 'agent_harness'} inputs and stderr." if entrypoint == "agent_harness" else "Inspect MCP worker stderr."
        return _error_response(1, "cli_execution_failed", str(exc) or type(exc).__name__, fix)


def main() -> int:
    lock_external_strategies_disabled()
    sys.stdout.flush()
    proto_fd, proto_in_fd = os.dup(1), os.dup(0)
    devnull_fd = os.open(os.devnull, os.O_RDONLY)
    try:
        os.dup2(devnull_fd, 0)
    finally:
        os.close(devnull_fd)
    os.dup2(2, 1)
    sys.stdin, sys.stdout = open(os.devnull, "r", encoding="utf-8"), sys.stderr
    proto_in, proto_out = os.fdopen(proto_in_fd, "r", encoding="utf-8"), os.fdopen(proto_fd, "w", encoding="utf-8", buffering=1)
    with redirect_stdout(sys.stderr):
        import duckdb, numpy, pandas  # noqa: F401
        _install_read_only_caches(_ReadOnlyWorkerCache())
    try:
        for raw_line in proto_in:
            if not (line := raw_line.strip()):
                continue
            try:
                req = json.loads(line)
                req_id = req.get("id") if isinstance(req, dict) else None
                result = _handle_request(req) if isinstance(req, dict) else _error_response(2, "invalid_arguments", "Worker request must be a JSON object.", "Send a valid JSON-lines request.")
            except (json.JSONDecodeError, ValueError, TypeError, RecursionError) as exc:
                req_id, result = None, _error_response(1, "worker_protocol_error", str(exc), "Restart the MCP worker.")
            proto_out.write(json.dumps({"id": req_id, "result": result}, ensure_ascii=True, default=str) + "\n")
            proto_out.flush()
    finally:
        for h in (proto_out, proto_in, sys.stdin):
            try: h.close()
            except OSError: pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
