"""Harness CLI handler for supplementary evaluation gates."""
from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import errno
import hashlib
import json
import os
from pathlib import Path
import secrets
import stat
from typing import Any

from backtest_and_analysis.evaluation.gates import (
    CHECK_REGISTRY, DailyICRef, GateValidationError, evaluate_gate, validate_gate_request,
)
from tools.agent_harness import runner
from tools.agent_harness.run_result import (
    SCHEMA_VERSION, config_sha256, execution_result, validate_execution_result_payload, validate_gate_verdict,
)
from utils.data_store import validate_binding_contract

_QUALITY_GATE_STATUSES = frozenset({"rejected", "redundant", "watch", "uncalibrated"})
_PROTECTED_FILE_SUFFIXES = frozenset({".duckdb", ".db", ".sqlite", ".sqlite3", ".wal", ".shm", ".journal"})
_DB_SIDECAR_SUFFIXES = (".wal", ".shm", ".journal")


@dataclass(frozen=True)
class _AuthorizedTarget:
    raw_path: Path
    resolved_path: Path
    ancestor_path: Path
    ancestor_id: tuple[int, int]
    file_id: tuple[int, int] | None


class _GateHandlerError(RuntimeError):
    """Structured handler failure carrying an explicit Harness exit code."""

    def __init__(self, message: str, *, exit_code: int, error_code: str) -> None:
        super().__init__(message)
        self.exit_code, self.error_code = exit_code, error_code


def _append_binding_path(raw_path: str, out: list[Path], *, include_sidecars: bool = True) -> None:
    stripped = raw_path.strip()
    if not stripped or "\x00" in stripped:
        return
    cand = Path(stripped).expanduser()
    for base in ([cand] if cand.is_absolute() else [cand, runner.REPO_ROOT / cand]):
        resolved = base.resolve()
        out.append(resolved)
        if not include_sidecars:
            continue
        for ext in _DB_SIDECAR_SUFFIXES:
            out.append(Path(f"{resolved}{ext}"))
            if base.name not in ("", ".", ".."):
                out.append((base.parent / f"{base.name}{ext}").resolve())


def _req_binding_path(val: Any, label: str) -> str:
    if not isinstance(val, str) or not val.strip() or "\x00" in val:
        raise _precond(f"QUANT_DATA_BINDINGS.{label} must be a non-empty path string", "GATE_BINDINGS_INVALID")
    return val


def _extract_contract_paths(contract: Any) -> tuple[Path, ...]:
    if not isinstance(contract, Mapping):
        raise _precond("QUANT_DATA_BINDINGS must be a JSON object", "GATE_BINDINGS_INVALID")
    try:
        validated = validate_binding_contract(dict(contract))
    except Exception as exc:
        raise _precond(f"Invalid QUANT_DATA_BINDINGS contract: {exc}", "GATE_BINDINGS_INVALID") from exc
    paths: list[Path] = []
    for key, sidecars in (("input_db", True), ("output_db", True), ("snapshot_root", False)):
        if (val := validated.get(key)) is not None:
            _append_binding_path(_req_binding_path(val, key), paths, include_sidecars=sidecars)
    for db_path in (validated.get("market_dbs") or {}).values():
        _append_binding_path(db_path, paths)
    for sec_key in ("inputs", "outputs", "evaluations", "label_inputs"):
        if (section := validated.get(sec_key)) is None:
            continue
        if not isinstance(section, Mapping):
            raise _precond(f"QUANT_DATA_BINDINGS.{sec_key} must be a mapping", "GATE_BINDINGS_INVALID")
        for entry in section.values():
            if isinstance(entry, str) and entry.strip():
                if any(s.lower() in _PROTECTED_FILE_SUFFIXES for s in Path(_req_binding_path(entry, sec_key).strip()).suffixes):
                    _append_binding_path(entry, paths)
            elif isinstance(entry, Mapping):
                for sub_key in ("source", "path", "db", "db_path", "database", "duckdb_path", "input_db", "output_db"):
                    if (sub_val := entry.get(sub_key)) is not None:
                        _append_binding_path(_req_binding_path(sub_val, f"{sec_key}.{sub_key}"), paths)
    return tuple(dict.fromkeys(paths))


def _quant_data_bindings_paths() -> tuple[Path, ...]:
    raw = os.environ.get("QUANT_DATA_BINDINGS", "").strip()
    if not raw:
        return ()
    extra_files: list[Path] = []
    try:
        if raw.startswith("@sha256:"):
            _, expected, raw_file = raw.split(":", 2)
            file_path = Path(raw_file).expanduser()
            if "\x00" in raw_file or not file_path.is_file():
                raise ValueError("binding transport file is missing")
            content = file_path.read_bytes()
            if hashlib.sha256(content).hexdigest() != expected:
                raise ValueError("binding transport sha256 mismatch")
            extra_files.append(file_path.resolve())
            parsed = json.loads(content.decode("utf-8"))
        else:
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError:
                file_path = Path(raw).expanduser()
                if "\x00" in raw or not file_path.is_file():
                    raise ValueError("QUANT_DATA_BINDINGS must be a JSON object or existing JSON file")
                extra_files.append(file_path.resolve())
                parsed = json.loads(file_path.read_text(encoding="utf-8"))
    except (OSError, RuntimeError, ValueError, TypeError) as exc:
        raise _precond(f"Unconfirmed non-empty QUANT_DATA_BINDINGS: {exc}", "GATE_BINDINGS_INVALID") from exc
    return (*extra_files, *_extract_contract_paths(parsed))


def _static_protected_directories() -> tuple[Path, ...]:
    return (
        runner.REPO_ROOT / "state", runner.REPO_ROOT / "data",
        runner.REPO_ROOT / "targets/jq_cloud/_runtime",
        runner.REPO_ROOT / "factors", runner.REPO_ROOT / "backtest_and_analysis/evaluation/calibration_data",
        Path("/Volumes"),
    )


def _protected_directories() -> tuple[Path, ...]:
    return (*_static_protected_directories(), *_quant_data_bindings_paths())


def _paths_overlap(target: Path, protected: Path) -> bool:
    t_res, p_res = target.resolve(), protected.resolve()
    if t_res == p_res or p_res in t_res.parents or t_res in p_res.parents:
        return True
    try:
        return t_res.exists() and p_res.exists() and t_res.samefile(p_res)
    except OSError:
        return False


def _is_writable_output_dir(output: Path) -> bool:
    try:
        if output.is_symlink():
            return False
        if any(_paths_overlap(output, p) for p in _protected_directories()):
            return False
        if output.exists() and not output.is_dir():
            return False
        parent = next((p for p in (output, *output.parents) if p.exists()), None)
        return parent is not None and parent.is_dir() and os.access(parent, os.W_OK | os.X_OK)
    except _GateHandlerError:
        raise
    except (OSError, RuntimeError, ValueError):
        return False


def _reject_nonfinite_json(token: str) -> Any:
    raise ValueError(f"Gate request JSON must not contain {token}")


def _serialize_input_ref(ref: DailyICRef) -> dict[str, Any]:
    data: dict[str, Any] = {"kind": ref.kind, "path": ref.path}
    if ref.sha256 is not None:
        data["sha256"] = ref.sha256
    if ref.kind == "duckdb_factor_analysis":
        data.update(factor_name=ref.factor_name, period=ref.period, table=ref.table)
    elif ref.kind == "bar_evaluation_summary":
        data["horizon_bars"] = ref.horizon_bars
        if ref.frequency is not None:
            data["frequency"] = ref.frequency
    return data


def _extract_protected_inputs(raw_payload: Any, request_path: Path) -> list[Path]:
    protected = [request_path]
    raw_inputs = raw_payload.get("inputs") if isinstance(raw_payload, Mapping) else None
    raw_ref = raw_inputs.get("daily_ic_ref") if isinstance(raw_inputs, Mapping) else None
    if not isinstance(raw_ref, Mapping):
        return protected
    raw_kind, raw_path = raw_ref.get("kind"), raw_ref.get("path")
    if isinstance(raw_kind, str) and "\x00" in raw_kind:
        raise ValueError("inputs.daily_ic_ref.kind must not contain NUL bytes")
    if isinstance(raw_path, str):
        if "\x00" in raw_path:
            raise ValueError("inputs.daily_ic_ref.path must not contain NUL bytes")
        stripped = raw_path.strip()
        if stripped:
            cand = Path(stripped).expanduser()
            joined = (request_path.parent / cand) if not cand.is_absolute() else cand
            resolved = joined.resolve()
            protected.append(resolved)
            norm_kind = raw_kind.strip() if isinstance(raw_kind, str) else ""
            if norm_kind == "duckdb_factor_analysis" or resolved.suffix.lower() == ".duckdb":
                wal_resolved = Path(f"{resolved}.wal")
                protected.append(wal_resolved)
                if joined.name not in ("", ".", ".."):
                    wal_joined = (joined.parent / f"{joined.name}.wal").resolve()
                    if wal_joined != wal_resolved:
                        protected.append(wal_joined)
    return protected


def _precond(message: str, error_code: str) -> _GateHandlerError:
    return _GateHandlerError(message, exit_code=runner.EXIT_PRECONDITION, error_code=error_code)


def _assert_authorized_write_target(
    target: Path, *, protected_inputs: Sequence[Path], forbidden_targets: Sequence[Path] = (), expected_target: _AuthorizedTarget | None = None,
) -> _AuthorizedTarget:
    if "\x00" in str(target):
        raise _precond("Output path must not contain NUL bytes", "GATE_OUTPUT_PATH_INVALID")
    raw_target = target.expanduser()
    try:
        if raw_target.is_symlink():
            raise _precond(f"Output path must not be a symlink: {raw_target}", "GATE_PROTECTED_PATH_CONFLICT")
        resolved = raw_target.resolve()
        if resolved.exists() and not resolved.is_file():
            raise _precond(f"Output path must be a regular file path: {resolved}", "GATE_OUTPUT_PATH_INVALID")
        if any(s.lower() in _PROTECTED_FILE_SUFFIXES for s in (*raw_target.suffixes, *resolved.suffixes)):
            raise _precond(f"Output path targets protected database/state suffix: {raw_target}", "GATE_PROTECTED_PATH_CONFLICT")
        if any(_paths_overlap(resolved, item) for item in (*_protected_directories(), *protected_inputs, *forbidden_targets)):
            raise _precond(f"Output path overlaps protected path: {resolved}", "GATE_PROTECTED_PATH_CONFLICT")
        ancestor = next((p for p in resolved.parents if p.exists()), None)
        if ancestor is None or not ancestor.is_dir() or not os.access(ancestor, os.W_OK | os.X_OK):
            raise _precond(f"Output directory is unavailable: {resolved.parent}", "GATE_OUTPUT_PATH_INVALID")
        anc_stat = ancestor.stat()
        ancestor_id = (anc_stat.st_dev, anc_stat.st_ino)
        file_stat = resolved.lstat() if resolved.exists() else None
        file_id = (file_stat.st_dev, file_stat.st_ino) if file_stat is not None else None
        if expected_target is not None:
            exp_anc = expected_target.ancestor_path.stat()
            if resolved != expected_target.resolved_path or (exp_anc.st_dev, exp_anc.st_ino) != expected_target.ancestor_id or file_id != expected_target.file_id:
                raise _precond(f"Output target identity drifted: {resolved}", "GATE_PROTECTED_PATH_CONFLICT")
    except _GateHandlerError:
        raise
    except (OSError, RuntimeError, ValueError) as exc:
        raise _precond(str(exc), "GATE_OUTPUT_PATH_INVALID") from exc
    return _AuthorizedTarget(raw_target, resolved, ancestor, ancestor_id, file_id)


def _pinned_leaf_id(cur_fd: int, name: str, path_label: Path) -> tuple[int, int] | None:
    try:
        st = os.stat(name, dir_fd=cur_fd, follow_symlinks=False)
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(st.st_mode):
        raise _precond(f"Output target is not a regular file: {path_label}", "GATE_PROTECTED_PATH_CONFLICT")
    return (st.st_dev, st.st_ino)


def _write_authorized_json(
    target: Path, payload: Mapping[str, Any], *, protected_inputs: Sequence[Path],
    forbidden_targets: Sequence[Path] = (), expected_target: _AuthorizedTarget | None = None,
) -> tuple[_AuthorizedTarget, str]:
    verified = _assert_authorized_write_target(target, protected_inputs=protected_inputs, forbidden_targets=forbidden_targets, expected_target=expected_target)
    encoded = (json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
    start_dir = expected_target.ancestor_path if expected_target is not None else verified.ancestor_path
    start_id = expected_target.ancestor_id if expected_target is not None else verified.ancestor_id
    dir_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    cur_fd, tmp_fd, tmp_created, renamed = None, None, False, False
    tmp_name = f".{verified.resolved_path.stem}-{os.getpid()}-{secrets.token_hex(6)}.tmp"
    try:
        try:
            cur_fd = os.open(start_dir, dir_flags)
            if (os.fstat(cur_fd).st_dev, os.fstat(cur_fd).st_ino) != start_id:
                raise _precond(f"Output ancestor directory drifted: {start_dir}", "GATE_PROTECTED_PATH_CONFLICT")
            for part in verified.resolved_path.parent.relative_to(start_dir).parts:
                try:
                    os.mkdir(part, 0o755, dir_fd=cur_fd)
                except FileExistsError:
                    pass
                next_fd = os.open(part, dir_flags, dir_fd=cur_fd); os.close(cur_fd); cur_fd = next_fd
        except _GateHandlerError:
            raise
        except OSError as exc:
            if exc.errno in (errno.ELOOP, errno.ENOTDIR, errno.EEXIST):
                raise _precond(f"Output directory component rejected: {verified.resolved_path.parent} ({exc})", "GATE_PROTECTED_PATH_CONFLICT") from exc
            raise
        p_st = os.fstat(cur_fd); parent_id = (p_st.st_dev, p_st.st_ino); name = verified.resolved_path.name
        if _pinned_leaf_id(cur_fd, name, verified.resolved_path) != verified.file_id:
            raise _precond(f"Output target identity drifted at write boundary: {verified.resolved_path}", "GATE_PROTECTED_PATH_CONFLICT")
        tmp_fd = os.open(tmp_name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=cur_fd); tmp_created = True
        view, written = memoryview(encoded), 0
        while written < len(encoded):
            written += os.write(tmp_fd, view[written:])
        t_st = os.fstat(tmp_fd); new_file_id = (t_st.st_dev, t_st.st_ino); os.close(tmp_fd); tmp_fd = None
        if _pinned_leaf_id(cur_fd, name, verified.resolved_path) != verified.file_id:
            raise _precond(f"Output target identity drifted before rename: {verified.resolved_path}", "GATE_PROTECTED_PATH_CONFLICT")
        os.rename(tmp_name, name, src_dir_fd=cur_fd, dst_dir_fd=cur_fd); renamed = True
    finally:
        if tmp_fd is not None:
            os.close(tmp_fd)
        if tmp_created and not renamed and cur_fd is not None:
            try:
                os.unlink(tmp_name, dir_fd=cur_fd)
            except OSError:
                pass
        if cur_fd is not None:
            os.close(cur_fd)
    return _AuthorizedTarget(verified.raw_path, verified.resolved_path, verified.resolved_path.parent, parent_id, new_file_id), hashlib.sha256(encoded).hexdigest()


def _validate_json_out_target(json_out: str, protected: list[Path], evidence_path: Path) -> _AuthorizedTarget | None:
    if not json_out:
        return None
    if "\x00" in json_out:
        raise _precond("--json-out path must not contain NUL bytes", "GATE_OUTPUT_PATH_INVALID")
    return _assert_authorized_write_target(Path(json_out), protected_inputs=protected, forbidden_targets=(evidence_path,))


def _write_result_or_failure(
    authorized_result: _AuthorizedTarget, payload_ref: dict[str, Any], *, protected_inputs: Sequence[Path],
    evidence_path: Path, run_id: str, execution_id: str, req_sha: str | None, dry_run: bool,
) -> tuple[dict[str, Any], int | None, _AuthorizedTarget | None]:
    try:
        committed, _ = _write_authorized_json(
            authorized_result.raw_path, payload_ref,
            protected_inputs=protected_inputs, forbidden_targets=(evidence_path,), expected_target=authorized_result,
        )
        return json.loads(json.dumps(payload_ref, ensure_ascii=False, allow_nan=False)), None, committed
    except (OSError, _GateHandlerError) as exc:
        code = exc.exit_code if isinstance(exc, _GateHandlerError) else runner.EXIT_EXECUTION
        err_code = exc.error_code if isinstance(exc, _GateHandlerError) else "GATE_EXECUTION_FAILED"
        return _failure_payload(
            run_id=run_id, execution_id=execution_id, request_sha256=req_sha,
            dry_run=dry_run, error_code=err_code, message=str(exc),
        ), code, None


def _failure_payload(
    *, run_id: str, execution_id: str, request_sha256: str | None, dry_run: bool, error_code: str, message: str,
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION, "command": "gate-evaluate", "run_id": run_id,
        "execution_id": execution_id, "config_sha256": request_sha256,
        "execution": {"expected": 1, "completed": 0, "failed": 1,
                      "errors": [{"item": "gate-evaluate", "error": message}], "status": "failed"},
        "metrics": {"dry_run": dry_run, "error_code": error_code}, "artifacts": [],
    }


def handle_gate_evaluate(args: argparse.Namespace) -> tuple[dict[str, Any], int]:
    """Execute or dry-run `gate-evaluate` and return an execution_result.v1 payload and exit code."""
    action = "gate-evaluate"
    raw_run_id = str(getattr(args, "run_id", "") or "")
    invalid_run_id = bool(
        raw_run_id
        and ("\x00" in raw_run_id or raw_run_id.strip() != raw_run_id or "/" in raw_run_id or "\\" in raw_run_id or raw_run_id in (".", ".."))
    )
    raw_output_root = str(getattr(args, "output_root", "") or "")
    output_root_err: _GateHandlerError | None = None
    try:
        if "\x00" in raw_output_root:
            raise ValueError("--output-root path must not contain NUL bytes")
        output = runner._output_dir(
            action, runner._resolve_args_output_root(raw_output_root), "" if invalid_run_id else raw_run_id,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        output = runner._output_dir(action, runner._default_output_root(), "")
        output_root_err = _precond(str(exc), "GATE_OUTPUT_DIR_INVALID")
    run_id, execution_id = output.parent.parent.name, output.name
    result_path, evidence_path = output / "execution_result.json", output / "gate" / "evidence.json"
    request_arg = str(getattr(args, "request", "") or "").strip()
    nul_in_request = "\x00" in request_arg
    raw_request = Path(request_arg).expanduser() if (request_arg and not nul_in_request) else None
    request_path: Path | None = None
    config_for_result: Path | None = None
    req_sha: str | None = None
    protected_inputs: list[Path] = []
    protected_inputs_confirmed = False
    authorized_result: _AuthorizedTarget | None = None
    authorized_evidence: _AuthorizedTarget | None = None
    authorized_json_out: _AuthorizedTarget | None = None
    committed_result: _AuthorizedTarget | None = None
    final_payload: dict[str, Any] | None = None
    exit_code = runner.EXIT_SUCCESS

    # Phase 1 (read-only): retain raw_request for symlink inspection and resolve inside fail-closed guard.
    request_bytes: bytes | None = None
    raw_payload: Any = None
    request_err: _GateHandlerError | None = None
    if nul_in_request:
        request_err = _precond("Gate request path must not contain NUL bytes", "GATE_REQUEST_INVALID")
    elif raw_request is None:
        protected_inputs_confirmed = True
    else:
        try:
            if raw_request.is_symlink() and not raw_request.exists():
                request_err = _precond(f"Gate request path is a broken symlink: {raw_request}", "GATE_REQUEST_INVALID")
            elif not raw_request.exists():
                request_path = raw_request.resolve()
                protected_inputs, protected_inputs_confirmed = [request_path], True
            elif raw_request.is_file():
                request_path = raw_request.resolve()
                protected_inputs = [request_path]
                # Single-read binding: hash and parse from the exact same bytes.
                request_bytes = request_path.read_bytes()
                req_sha = hashlib.sha256(request_bytes).hexdigest()
                config_for_result = request_path
                raw_payload = json.loads(request_bytes.decode("utf-8"), parse_constant=_reject_nonfinite_json)
                protected_inputs = _extract_protected_inputs(raw_payload, request_path)
                protected_inputs_confirmed = True
            else:
                request_err = _precond(f"Gate request path is not a regular file: {raw_request}", "GATE_REQUEST_INVALID")
        except (OSError, RuntimeError, ValueError) as exc:
            request_err = _precond(str(exc), "GATE_REQUEST_INVALID")

    # Phase 2: single fail-closed authorization gate; never authorize disk writes when inputs are unconfirmed.
    output_err: _GateHandlerError | None = output_root_err
    if protected_inputs_confirmed:
        if output_root_err is None:
            try:
                if _is_writable_output_dir(output) and not any(_paths_overlap(output, p) for p in protected_inputs):
                    authorized_result = _assert_authorized_write_target(
                        result_path, protected_inputs=protected_inputs, forbidden_targets=(evidence_path,),
                    )
                    authorized_evidence = _assert_authorized_write_target(
                        evidence_path, protected_inputs=protected_inputs, forbidden_targets=(result_path,),
                    )
            except _GateHandlerError as exc:
                authorized_result, authorized_evidence = None, None
                output_err = exc
            except (OSError, RuntimeError, ValueError) as exc:
                authorized_result, authorized_evidence = None, None
                output_err = _precond(str(exc), "GATE_OUTPUT_DIR_INVALID")
        try:
            authorized_json_out = _validate_json_out_target(args.json_out, protected_inputs, evidence_path)
        except _GateHandlerError as exc:
            authorized_json_out = None
            output_err = output_err or exc

    req, err = None, None
    if output_err is not None:
        err = output_err
    elif invalid_run_id:
        err = _precond(f"Invalid --run-id: {raw_run_id!r}", "GATE_INVALID_RUN_ID")
    elif request_err is not None:
        err = request_err
    elif authorized_result is None or authorized_evidence is None:
        err = _precond(f"Output directory is unavailable or overlaps a protected path: {output}", "GATE_OUTPUT_DIR_INVALID")
    elif request_bytes is None or request_path is None:
        err = _precond(f"Gate request file not found: {request_path or args.request!r}", "GATE_REQUEST_NOT_FOUND")
    else:
        try:
            req = validate_gate_request(raw_payload, known_checks=CHECK_REGISTRY.keys(), request_sha256=req_sha)
        except (ValueError, GateValidationError) as exc:
            err = _GateHandlerError(str(exc), exit_code=runner.EXIT_PRECONDITION, error_code="GATE_REQUEST_INVALID")
        except Exception as exc:
            err = _GateHandlerError(str(exc), exit_code=runner.EXIT_EXECUTION, error_code="GATE_EXECUTION_FAILED")

    if err is not None:
        exit_code = err.exit_code
        if authorized_result is not None:
            payload_ref: dict[str, Any] | None = None
            try:
                with execution_result(
                    None, command=action, run_id=run_id, execution_id=execution_id, config_path=config_for_result,
                ) as payload:
                    payload_ref = payload
                    payload["execution"].update(expected=1, failed=1)
                    payload["metrics"].update(dry_run=bool(args.dry_run), error_code=err.error_code)
                    raise err
            except _GateHandlerError:
                assert payload_ref is not None
                final_payload, write_rc, committed_result = _write_result_or_failure(
                    authorized_result, payload_ref, protected_inputs=protected_inputs, evidence_path=evidence_path,
                    run_id=run_id, execution_id=execution_id, req_sha=req_sha, dry_run=bool(args.dry_run),
                )
                if write_rc is not None:
                    exit_code = write_rc
            except OSError as exc:
                exit_code = runner.EXIT_EXECUTION
                final_payload = _failure_payload(
                    run_id=run_id, execution_id=execution_id, request_sha256=req_sha,
                    dry_run=bool(args.dry_run), error_code="GATE_EXECUTION_FAILED", message=str(exc),
                )
        else:
            final_payload = _failure_payload(
                run_id=run_id, execution_id=execution_id, request_sha256=req_sha,
                dry_run=bool(args.dry_run), error_code=err.error_code, message=str(err),
            )
    else:
        assert req is not None and request_path is not None and req_sha is not None and authorized_result is not None and authorized_evidence is not None
        payload_ref = None
        try:
            with execution_result(
                None, command=action, run_id=run_id, execution_id=execution_id, config_path=request_path,
            ) as payload:
                payload_ref = payload
                if payload.get("config_sha256") != req_sha:
                    payload["execution"].update(expected=1, completed=0, failed=1)
                    payload["metrics"].update(dry_run=bool(args.dry_run), error_code="GATE_REQUEST_CHANGED")
                    raise _GateHandlerError(
                        "Gate request file changed before execution started",
                        exit_code=runner.EXIT_EXECUTION, error_code="GATE_REQUEST_CHANGED",
                    )
                payload["execution"]["expected"] = 1
                if args.dry_run:
                    payload["metrics"].update(
                        dry_run=True, gate=req.gate, protocol_version=req.protocol_version,
                        checks=list(req.checks), direction=req.direction,
                        window={"start": req.window.start, "end": req.window.end, "period": req.window.period},
                        thresholds=dict(req.thresholds), input_ref=_serialize_input_ref(req.daily_ic_ref),
                        request_sha256=req_sha,
                    )
                    payload["execution"].update(expected=1, completed=1)
                else:
                    verdict = evaluate_gate(req, request_sha256=req_sha, base_dir=request_path.parent)
                    verdict_dict = verdict.to_dict()
                    evidence_payload = {
                        **verdict_dict,
                        "window": {"start": req.window.start, "end": req.window.end, "period": req.window.period},
                        "input_ref": _serialize_input_ref(req.daily_ic_ref),
                    }
                    try:
                        verified_evidence, evidence_sha = _write_authorized_json(
                            authorized_evidence.raw_path, evidence_payload, protected_inputs=protected_inputs, forbidden_targets=(result_path,), expected_target=authorized_evidence,
                        )
                    except _GateHandlerError as exc:
                        payload["execution"]["failed"] = 1
                        payload["metrics"]["error_code"] = exc.error_code
                        raise
                    verdict_dict["evidence"] = {"path": str(verified_evidence.resolved_path), "sha256": evidence_sha}
                    validate_gate_verdict(verdict_dict)
                    payload["gate_verdict"] = verdict_dict
                    payload["artifacts"].append(
                        {"artifact_type": "gate_evidence", "path": str(verified_evidence.resolved_path), "sha256": evidence_sha}
                    )
                    payload["metrics"].update(
                        dry_run=False, gate=verdict.gate, protocol_version=verdict.protocol_version,
                        status=verdict.status, reason=verdict.reason,
                        calibration_status=verdict.calibration_status,
                        is_significance_test=verdict.is_significance_test,
                        request_sha256=req_sha,
                    )
                    if verdict.status == "passed":
                        payload["execution"].update(expected=1, completed=1)
                    else:
                        payload["execution"]["failed"] = 1
                        if verdict.status in _QUALITY_GATE_STATUSES:
                            err_code, code = verdict.reason, runner.EXIT_QUALITY_GATE
                        elif verdict.status == "evidence_blocked":
                            err_code, code = verdict.reason, runner.EXIT_PRECONDITION
                        else:
                            err_code, code = "UNSUPPORTED_GATE_STATUS", runner.EXIT_EXECUTION
                        payload["metrics"]["error_code"] = err_code
                        raise _GateHandlerError(verdict.reason, exit_code=code, error_code=err_code)
        except _GateHandlerError as exc:
            exit_code = exc.exit_code
        except Exception as exc:
            exit_code = runner.EXIT_EXECUTION
            if payload_ref is None:
                final_payload = _failure_payload(
                    run_id=run_id, execution_id=execution_id, request_sha256=req_sha,
                    dry_run=bool(args.dry_run), error_code="GATE_EXECUTION_FAILED", message=str(exc),
                )
        if final_payload is None:
            assert payload_ref is not None
            final_payload, write_rc, committed_result = _write_result_or_failure(
                authorized_result, payload_ref, protected_inputs=protected_inputs, evidence_path=evidence_path,
                run_id=run_id, execution_id=execution_id, req_sha=req_sha, dry_run=bool(args.dry_run),
            )
            if write_rc is not None:
                exit_code = write_rc

    validate_execution_result_payload(
        final_payload,
        require_succeeded=(exit_code == runner.EXIT_SUCCESS),
        require_identity=(final_payload.get("config_sha256") is not None),
    )
    if authorized_json_out is not None and (authorized_result is None or authorized_json_out.resolved_path != authorized_result.resolved_path):
        try:
            _write_authorized_json(authorized_json_out.raw_path, final_payload, protected_inputs=protected_inputs, forbidden_targets=(evidence_path,), expected_target=authorized_json_out)
        except (OSError, _GateHandlerError) as exc:
            exit_code = exc.exit_code if isinstance(exc, _GateHandlerError) else runner.EXIT_EXECUTION
            final_payload["execution"].update(status="failed", completed=0, failed=1)
            final_payload["execution"]["errors"].append({"item": action, "error": str(exc)})
            final_payload["metrics"]["error_code"] = exc.error_code if isinstance(exc, _GateHandlerError) else "GATE_OUTPUT_WRITE_FAILED"
            if committed_result is not None:
                try:
                    _write_authorized_json(committed_result.raw_path, final_payload, protected_inputs=protected_inputs, forbidden_targets=(evidence_path,), expected_target=committed_result)
                except (OSError, _GateHandlerError):
                    pass

    return final_payload, exit_code
