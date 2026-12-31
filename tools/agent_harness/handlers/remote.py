"""Unified remote Colab/local dispatch and lifecycle CLI handlers."""
from __future__ import annotations

import argparse, json, os, shutil, stat, sys, tempfile, uuid
from contextlib import nullcontext
from datetime import date as _date
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Collection, Mapping, Sequence

from tools.agent_harness import _json_io, runner
from tools.agent_harness.runner import HarnessResult
from tools.remote import (
    BundleVerificationError, ColabDriveBackend, JobSpec, RemoteDisabledError, RemoteExecutionError, SCHEMA_VERSION,
    ensure_remote_enabled, export_snapshot, import_bundle, pack_job, resolve_remote_dir,
    resolve_runtime_include_paths, run_remote_job, verify_bundle,
)
from tools.remote.backend import stage_verified_snapshot_dir
from tools.remote.contracts import SecurityAuditError
from tools.remote.manifest import (
    DEFAULT_AUTHORIZED_EXTENSIONS, DEFAULT_MAX_SOURCE_FILE_BYTES, FORBIDDEN_FILENAME_MARKERS,
    FORBIDDEN_SECURITY_DIRS, FORBIDDEN_SENSITIVE_EXTENSIONS, classify_source_path,
)
from tools.remote.pack import _audit_scoped_include_paths

if TYPE_CHECKING:
    from utils.config.schemas.runtime import HarnessRuntimeConfig

_HARNESS_CONFIG_PATH = Path(__file__).resolve().parents[3] / "config" / "runtime" / "harness.yaml"


def _load_harness_cfg() -> HarnessRuntimeConfig:
    from utils.config import load_config
    from utils.config.schemas.runtime import HarnessRuntimeConfig

    return load_config(_HARNESS_CONFIG_PATH, HarnessRuntimeConfig).data


def _remote_cfg_list() -> list[str]:
    override = globals().get("_REMOTE_CFG")
    return list(override or _load_harness_cfg().remote_config_files)


def _read_parser_defaults(*, load_defaults: bool = True) -> tuple[str, bool]:
    """Resolve CLI defaults from validated runtime config; skip during cold-start --help."""
    cfg = globals().get("_HARNESS_CFG")
    if cfg is not None:
        return cfg.default_executor, cfg.default_wait
    if not load_defaults or not _HARNESS_CONFIG_PATH.is_file():
        return "local", False
    cfg = _load_harness_cfg()
    return cfg.default_executor, cfg.default_wait


# Remote sandboxes omit config/ by manifest security policy; resolve lazily so cli --help avoids pydantic.
def __getattr__(name: str) -> Any:
    if name == "_HARNESS_CFG":
        return _load_harness_cfg() if _HARNESS_CONFIG_PATH.is_file() else None
    if name == "_REMOTE_CFG":
        cfg = _load_harness_cfg() if _HARNESS_CONFIG_PATH.is_file() else None
        return cfg.remote_config_files if cfg is not None else ()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
_HARNESS_CTX_IGNORE = frozenset({"data_bindings", "quant_output_context", "quantation_code_version", "explicit_outputs"})
_DATE_COLS = frozenset({"date", "timestamp_utc", "trade_date", "session_date"})
_STATIC_NON_TEMPORAL = ("output_bindings.json", "source.json", "logs/stdout.log", "logs/stderr.log", "evaluation/ic_by_horizon.csv", "evaluation/quantile_stats.csv", "evaluation/diagnostics_report.csv", "evaluation/diagnostics_report.md")
_STATIC_SCHEMAS = {"evaluation/per_bar_labels.csv": {"date_columns": ["signal_timestamp"]}, "evaluation/summary.json": {"date_columns": ["end_date"]}, "parent_factor_screen.json": {"date_columns": ["end_date"]}}
_IN = "tools/_remote_inputs"
_WS = f"@workspace/{_IN}"


def _res_path(val: str | Path | None) -> Path | None:
    return Path(val).expanduser().resolve() if val else None
def _jbytes(obj: Any) -> bytes:
    return json.dumps(obj, indent=2, sort_keys=True).encode("utf-8")


def _dump_yaml_bytes(data: Mapping[str, Any]) -> bytes:
    """Serialize a mapping as strict YAML bytes with quoted strings so dates/numeric codes stay strings."""
    import yaml

    class _QuotedStrSafeDumper(yaml.SafeDumper):
        pass

    _QuotedStrSafeDumper.add_representer(str, lambda d, v: d.represent_scalar("tag:yaml.org,2002:str", v, style='"'))
    return yaml.dump(dict(data), Dumper=_QuotedStrSafeDumper, sort_keys=False, allow_unicode=True).encode("utf-8")


def _audit_yaml_path(raw_path: Path, cur_label: str) -> Path:
    """Reject symlinks along every path segment before delegating to _audit_explicit_input_file."""
    if raw_path.is_symlink():
        raise SecurityAuditError(f"Symlink rejected for {cur_label}: {raw_path}")
    cur = Path(raw_path.anchor) if raw_path.is_absolute() else Path()
    for part in raw_path.parts:
        if part == raw_path.anchor:
            continue
        cur = cur / part
        if part != ".." and str(cur) not in _OS_SYMLINK_PARENTS and cur.is_symlink():
            raise SecurityAuditError(f"Symlink rejected for {cur_label}: {cur}")
    return _audit_explicit_input_file(Path(os.path.normpath(str(raw_path))), allowed_exts={".yaml", ".yml"}, label=cur_label)


def _load_audited_yaml_mapping(path: Path, *, config_root: Path | None = None, label: str = "config") -> dict[str, Any]:
    """Load and resolve a YAML config while auditing the leaf and every extends parent."""
    from utils.config.loader import resolve_yaml_dict

    leaf = _audit_yaml_path(path, label)
    repo_cfg = (runner.REPO_ROOT / "config").resolve()
    cfg_root = config_root if config_root is not None else (repo_cfg if leaf.is_relative_to(repo_cfg) else leaf.parent)
    return resolve_yaml_dict(leaf, config_root=cfg_root, path_auditor=lambda p, lbl: _audit_yaml_path(p, f"{label}:{lbl}"))


def _load_structured_mapping(path: Path, *, label: str = "config") -> dict[str, Any]:
    """Read a JSON or audited YAML config mapping; lazily imports utils.config only for YAML files."""
    if path.suffix.lower() in {".yaml", ".yml"}:
        data = _load_audited_yaml_mapping(path, label=label)
        return dict(data) if isinstance(data, Mapping) else {}
    return _json_io._safe_read_json(path)


_DEFAULT_CAL_OVERRIDES_REL = "config/markets/_shared/calendar_overrides.yaml"


def _flatten_staged_config_yaml(repo_root: Path, rel: str, raw_bytes: bytes) -> bytes:
    """Expand inherited config/*.yaml into schema-validated flat YAML bytes for remote staging."""
    if not (rel.startswith("config/") and rel.endswith(".yaml")):
        return raw_bytes
    from pydantic import ValidationError
    from utils.config import ConfigError, SchemaRegistry
    from utils.config.lint import _format_validation_errors
    from utils.config.loader import load_yaml_text
    from utils.config.schemas import ALL_SCHEMA_RULES

    config_rel = rel.removeprefix("config/")
    try:
        parsed = load_yaml_text(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, ConfigError):
        return raw_bytes
    if "extends" not in parsed:
        return raw_bytes
    cfg_root = (repo_root / "config").resolve()
    resolved = _load_audited_yaml_mapping(repo_root / rel, config_root=cfg_root, label=f"config:{rel}")
    matches = SchemaRegistry(ALL_SCHEMA_RULES).match_all(config_rel)
    if len(matches) == 1:
        try:
            matches[0].schema.model_validate(resolved)
        except ValidationError as exc:
            raise SecurityAuditError(f"Approved config asset failed validation: {config_rel} (SCHEMA_VALIDATION_ERROR: {_format_validation_errors(exc)})") from None
    return _dump_yaml_bytes(resolved)


def _pin_default_calendar_overrides(repo_root: Path, tmp_dir: Path) -> tuple[dict[str, bytes], Path | None]:
    """Audit, flatten, validate, and pin default calendar_overrides.yaml bytes for one dispatch."""
    repo_cal = repo_root / _DEFAULT_CAL_OVERRIDES_REL
    if not (repo_cal.exists() or repo_cal.is_symlink()):
        return {}, None
    from tools.remote.pack import _validate_approved_config_bytes

    audited_cal = _audit_explicit_input_file(
        repo_cal, allowed_exts={".yaml"}, label=f"config:{_DEFAULT_CAL_OVERRIDES_REL}",
    )
    flat_bytes = _flatten_staged_config_yaml(repo_root, _DEFAULT_CAL_OVERRIDES_REL, audited_cal.read_bytes())
    _validate_approved_config_bytes(_DEFAULT_CAL_OVERRIDES_REL, flat_bytes)
    pinned_path = tmp_dir / "_pinned_calendar_overrides.yaml"
    pinned_path.write_bytes(flat_bytes)
    return {_DEFAULT_CAL_OVERRIDES_REL: flat_bytes}, pinned_path
def _clean_ctx(ctx: Mapping[str, Any] | None) -> dict[str, Any]:
    if not ctx:
        return {}
    q = ctx.get("quant_output_context")
    return {**{k: v for k, v in ctx.items() if k not in _HARNESS_CTX_IGNORE}, **(dict(q) if isinstance(q, Mapping) else {})}
def _inspect_captured_staging_db(staging_db: Path, *, max_feature_end: str, expected_context: Mapping[str, Any] | None = None) -> dict[str, Any]:
    from utils.data_store import _exists, _open_duckdb, table_name
    max_d, errors, tables_info, max_obs, clean = _date.fromisoformat(str(max_feature_end)[:10]), [], {}, None, _clean_ctx(expected_context)
    with _open_duckdb(str(staging_db), read_only=True) as conn:
        if clean:
            if _exists(conn, "meta.capture_context"):
                row = conn.execute("SELECT context_json FROM meta.capture_context").fetchone()
                if any((json.loads(row[0]) if row else {}).get(k) != v for k, v in clean.items()):
                    errors.append("capture_context_mismatch")
            elif _exists(conn, "meta.artifacts") and any(any(json.loads(m).get(k) != v for k, v in clean.items()) for (m,) in conn.execute("SELECT metadata_json FROM meta.artifacts").fetchall()):
                errors.append("artifact_context_mismatch")
        for sch, tbl in conn.execute("SELECT table_schema, table_name FROM information_schema.tables WHERE table_catalog=current_database() AND table_type='BASE TABLE' AND table_schema <> 'meta'").fetchall():
            fq = f"{sch}.{tbl}"
            for dcol in (r[0] for r in conn.execute(f"DESCRIBE SELECT * FROM {table_name(fq)}").fetchall() if r[0].lower() in _DATE_COLS):
                if (val := conn.execute(f'SELECT MAX("{dcol}") FROM {table_name(fq)}').fetchone()[0]) is not None:
                    d_str = str(val)[:10]
                    tables_info.setdefault(fq, {})["max_date"], max_obs = d_str, (d_str if max_obs is None or d_str > max_obs else max_obs)
                    if _date.fromisoformat(d_str) > max_d:
                        errors.append(f"staging_date_exceeds_feature_end:{fq}.{dcol}:{d_str}")
    return {"ok": not errors, "errors": errors, "tables": tables_info, "max_observed_date": max_obs}


class _HarnessBundleImporter:
    """Stateless adapter injecting static harness temporal schemas and staging DB inspection."""

    @staticmethod
    def _inject(kwargs: dict[str, Any]) -> dict[str, Any]:
        return {"artifact_schemas": _STATIC_SCHEMAS, "staging_inspector": _inspect_captured_staging_db, "non_temporal_artifacts": _STATIC_NON_TEMPORAL, **kwargs}
    def verify_bundle(self, bundle_dir: Path, **kwargs: Any) -> Any:
        return verify_bundle(bundle_dir, **self._inject(kwargs))
    def import_bundle(self, bundle_dir: Path, target_dir: Path, **kwargs: Any) -> dict[str, Any]:
        from utils.data_store import replay_captured_outputs
        kw = self._inject(dict(kwargs))
        kw.setdefault("replay_fn", lambda sdb, tdb, *, expected_context=None: replay_captured_outputs(sdb, tdb, expected_context=_clean_ctx(expected_context) or None))
        return import_bundle(bundle_dir, target_dir, **kw)


def add_remote_executor_arguments(
    subparser: argparse.ArgumentParser,
    *,
    load_defaults: bool = True,
) -> None:
    """Register shared --executor / --remote-dir / --wait / --no-wait flags."""
    default_executor, default_wait = _read_parser_defaults(load_defaults=load_defaults)
    subparser.add_argument("--executor", choices=("local", "colab"), default=default_executor, help="Execution backend ('local' default; 'colab' remote async)")
    subparser.add_argument("--remote-dir", default=None, help="Google Drive sync dir (fallback: ALPHAKILN_REMOTE_DIR / QUANT_REMOTE_DIR)")
    wg = subparser.add_mutually_exclusive_group()
    wg.add_argument("--wait", dest="wait", action="store_true", help="Wait for remote completion and collect")
    wg.add_argument("--no-wait", dest="wait", action="store_false", help="Submit and return job_id immediately")
    subparser.set_defaults(wait=default_wait)
def _emit(ok: bool, action: str, mode: str, out_dir: Path, run_id: str, cmd: Sequence[str], started_at: str, metrics: dict[str, Any], *, reason: str = "ok", message: str = "", exit_code: int = runner.EXIT_EXECUTION, artifacts: list[dict[str, Any]] | None = None, json_out: str = "") -> HarnessResult:
    arts = artifacts if artifacts is not None else runner._common_artifacts(out_dir)
    if ok:
        return runner._complete_result(runner._success_result(action=action, mode=mode, output_dir=out_dir, run_id=run_id, command=cmd, started_at=started_at, metrics=metrics, artifacts=arts, reason=reason), json_out=json_out)
    res = runner._failure_result(action=action, mode=mode, output_dir=out_dir, run_id=run_id, command=cmd, started_at=started_at, reason=reason, exit_code=exit_code, metrics={"error": message, **metrics}, artifacts=arts)
    if res.error is not None:
        res.error["message"] = message
    return runner._complete_result(res, json_out=json_out)
def _extract_duckdb_frames(duckdb_path: str | Path, tables: Sequence[str]) -> dict[str, Any]:
    from utils.data_store import connect_read_only, table_name
    with connect_read_only(duckdb_path) as conn:
        avail = {r[0] for r in conn.execute("SELECT table_name FROM information_schema.tables WHERE table_schema='main'").fetchall()}
        return {t: conn.execute(f"SELECT * FROM {table_name(t)}").df() for t in tables if t in avail}
_OS_SYMLINK_PARENTS = frozenset({"/var", "/tmp", "/etc"})
_AUDIT_FORBIDDEN_DIRS = FORBIDDEN_SECURITY_DIRS | frozenset({".git", ".venv", "venv", "__pycache__", ".pytest_cache"})


def _audit_explicit_input_file(
    raw_val: str | Path, *, allowed_exts: Collection[str], label: str = "input",
    max_bytes: int = DEFAULT_MAX_SOURCE_FILE_BYTES, base_dirs: Sequence[Path] = (),
) -> Path:
    """Validate an explicit user input path fail-closed before reading, resolving, or staging its bytes."""
    text = str(raw_val)
    if not text.strip() or "\x00" in text:
        raise SecurityAuditError(f"Invalid empty or NUL path for {label}: {raw_val!r}")
    p, bases = Path(text).expanduser(), tuple(base_dirs) or (Path.cwd(),)
    raw = p if p.is_absolute() else next((cand for base in bases if (cand := base / p).exists() or cand.is_symlink()), bases[0] / p)
    for anc in (raw, *raw.parents):
        if str(anc) not in _OS_SYMLINK_PARENTS and anc.is_symlink():
            raise SecurityAuditError(f"Symlink rejected for {label}: {anc}")
    try:
        st = raw.lstat()
    except OSError as exc:
        raise SecurityAuditError(f"Missing or unreadable {label}: {raw}") from exc
    if not stat.S_ISREG(st.st_mode):
        raise SecurityAuditError(f"{label} must be a regular file: {raw}")
    if st.st_size > max_bytes:
        raise SecurityAuditError(f"{label} exceeds size limit ({st.st_size} > {max_bytes}): {raw}")
    resolved = raw.resolve()
    allowed_set = {e.lower() for e in allowed_exts}
    for cand in (raw, resolved):
        lower_name, lower_parts = cand.name.lower(), {part.lower() for part in cand.parts[:-1]}
        if lower_parts & _AUDIT_FORBIDDEN_DIRS:
            raise SecurityAuditError(f"{label} resides inside forbidden directory: {cand}")
        if lower_name.startswith(".env") or any(lower_name.endswith(ext) for ext in FORBIDDEN_SENSITIVE_EXTENSIONS):
            raise SecurityAuditError(f"Sensitive file type rejected for {label}: {cand.name}")
        if any(marker in lower_name for marker in FORBIDDEN_FILENAME_MARKERS):
            raise SecurityAuditError(f"Sensitive filename marker rejected for {label}: {cand.name}")
        if cand.suffix.lower() not in allowed_set:
            raise SecurityAuditError(f"Disallowed file extension {cand.suffix!r} for {label}; expected {sorted(allowed_exts)}")
    return resolved


def _format_dispatch_error(exc: BaseException) -> str:
    """Sanitize Pydantic ValidationError without importing pydantic on cold paths."""
    pydantic_mod = sys.modules.get("pydantic")
    if pydantic_mod is not None and isinstance(exc, pydantic_mod.ValidationError):
        from utils.config.lint import _format_validation_errors

        return f"SCHEMA_VALIDATION_ERROR: {_format_validation_errors(exc)}"
    return str(exc)


def _preflight_audit_and_load_config(args: argparse.Namespace, *, preloaded_cfg: Mapping[str, Any] | None = None, preloaded_cfg_path: Path | None = None) -> tuple[dict[str, Path], dict[str, Any] | None, bool]:
    """Audit raw CLI/config paths and return (audited_paths, parsed_config, is_routed_ts) from one read."""
    audited, raw_cfg_map, parsed_cfg = {}, {}, None
    ws_root, pkg_root, cwd = runner._workspace_root(), Path(runner.PACKAGE_ROOT).resolve(), Path.cwd()
    explicit_ts = _has_explicit_ts_cli_flags(args)
    from tools.agent_harness.handlers import time_series as ts_handler
    is_ts = args.command == "time-series-analysis" or (args.command == "single-factor-analysis" and explicit_ts)
    cfg_p: Path | None = None
    if raw_cfg_arg := str(getattr(args, "config", "") or "").strip():
        if preloaded_cfg_path is not None:
            cfg_p = preloaded_cfg_path
            loaded: Any = preloaded_cfg
        else:
            cfg_p = _audit_explicit_input_file(raw_cfg_arg, allowed_exts={".json", ".yaml", ".yml"}, label="config", base_dirs=(ts_handler._resolve_ts_cli_base(),) if is_ts else (ws_root,))
            try:
                loaded = _load_structured_mapping(cfg_p) if cfg_p.suffix.lower() in {".yaml", ".yml"} else json.loads(cfg_p.read_text(encoding="utf-8"))
            except SecurityAuditError:
                raise
            except (OSError, UnicodeDecodeError, ValueError):
                loaded = None
        audited["cli:config"] = audited["config"] = cfg_p
        if isinstance(loaded, Mapping):
            parsed_cfg = dict(loaded)
            ts_blk = loaded.get("time_series_analysis")
            raw_cfg_map = {**loaded, **(ts_blk if isinstance(ts_blk, Mapping) else {})}
        if args.command == "single-factor-analysis" and not is_ts:
            is_ts = ts_handler._is_ts_config_payload(parsed_cfg)
    ts_cli_base = ts_handler._resolve_ts_cli_base() if is_ts else ws_root
    if is_ts:
        ts_cfg_bases = (*((cfg_p.parent,) if cfg_p is not None else ()), cwd)
        slot_cfg_bases = ts_cfg_bases
        cfg_data_bases = ts_cfg_bases
        cli_bases = {
            "factor": (ts_cli_base,), "slot_config": (ts_cli_base,), "job": (ws_root,),
            "slot": (cwd,), "bars_csv": (cwd,), "factors_csv": (cwd,),
        }
    else:
        slot_cfg_bases = (ws_root, *((cfg_p.parent,) if cfg_p is not None else ()), *((pkg_root,) if ws_root != pkg_root else ()))
        cfg_data_bases = (cwd,)
        cli_bases = {"factor": (ws_root,), "slot_config": (ws_root,), "job": (ws_root,), "slot": (cwd,), "bars_csv": (cwd,), "factors_csv": (cwd,)}
    cfg_bases = {"slot": slot_cfg_bases, "slot_config": slot_cfg_bases, "bars_csv": cfg_data_bases, "factors_csv": cfg_data_bases, "factor_file": cfg_data_bases, "calendar_overrides_path": cfg_data_bases}
    rules = (
        ("factor", {".py"}, DEFAULT_MAX_SOURCE_FILE_BYTES, False),
        ("factor_file", {".py"}, DEFAULT_MAX_SOURCE_FILE_BYTES, False),
        ("bars_csv", {".csv", ".parquet"}, 256 * 1024 * 1024, False),
        ("factors_csv", {".csv", ".parquet"}, 256 * 1024 * 1024, False),
        ("calendar_overrides_path", {".json", ".yaml", ".yml"}, DEFAULT_MAX_SOURCE_FILE_BYTES, False),
        ("slot", {".json", ".yaml", ".yml"}, DEFAULT_MAX_SOURCE_FILE_BYTES, True),
        ("slot_config", {".json", ".yaml", ".yml"}, DEFAULT_MAX_SOURCE_FILE_BYTES, True),
        ("job", {".json"}, DEFAULT_MAX_SOURCE_FILE_BYTES, False),
    )
    cli_map = vars(args)
    for key, exts, limit, allow_jq in rules:
        for src_name, src_map, base_map in (("cli", cli_map, cli_bases), ("cfg", raw_cfg_map, cfg_bases)):
            val = src_map.get(key) if key in base_map else None
            if isinstance(val, str) and val.strip() and not (allow_jq and val.strip() == "jq_ashare_local"):
                raw_target = val
                if is_ts and src_name == "cfg":
                    ws_cand = ts_handler._resolve_workspace_prefix(val.strip(), workspace_root=runner.REPO_ROOT)
                    if ws_cand is not None:
                        raw_target = str(ws_cand)
                audited[f"{src_name}:{key}"] = _audit_explicit_input_file(
                    raw_target, allowed_exts=exts, label=key, max_bytes=limit, base_dirs=base_map[key],
                )
    return audited, parsed_cfg, is_ts


def _preflight_audit_raw_inputs(args: argparse.Namespace) -> dict[str, Path]:
    """Audit all raw CLI and config file paths before any normalization, declaration load, or staging."""
    return _preflight_audit_and_load_config(args)[0]


def _assert_audited(actual: Path, expected: Path | None, label: str) -> Path:
    if expected is None or actual.resolve() != expected:
        raise SecurityAuditError(f"{label} path diverged from preflight audit: {actual}")
    return expected


def _stage_workspace(repo_root: Path, stage_ws: Path, *, mode: str, extra: Mapping[str, bytes], auth: Sequence[str], pinned_configs: Mapping[str, bytes] | None = None) -> tuple[list[str], list[str]]:
    base, auth_set, pinned = list(resolve_runtime_include_paths(repo_root)), set(auth), (pinned_configs or {})
    for rel in _audit_scoped_include_paths(repo_root, base, mode=mode, authorized_files=auth).allowed_files:
        src, dst = repo_root / rel, stage_ws / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if rel not in auth_set and rel in pinned:
            dst.write_bytes(pinned[rel]); continue
        if rel not in auth_set and rel.startswith("config/") and rel.endswith(".yaml"):
            raw = src.read_bytes()
            flat = _flatten_staged_config_yaml(repo_root, rel, raw)
            if flat is not raw:
                dst.write_bytes(flat); continue
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)
    present = []
    auth_items: list[tuple[str, bytes]] = []
    for r in auth:
        cand = repo_root / r
        if cand.exists() or cand.is_symlink():
            ok, reason, _ = classify_source_path(
                r, root_dir=repo_root, mode=mode, authorized_files=auth, allowed_extensions=DEFAULT_AUTHORIZED_EXTENSIONS,
            )
            if not ok:
                raise SecurityAuditError(f"Authorized workspace input rejected ({reason}): {r}")
            auth_items.append((r, pinned[r] if r in pinned else _flatten_staged_config_yaml(repo_root, r, cand.read_bytes())))
    for rel, raw in [*auth_items, *extra.items()]:
        dst = stage_ws / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        # Unlink any hardlinked base file first so authorized/extra writes never mutate repo_root.
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        dst.write_bytes(raw); present.append(rel)
    return [*base, *present], present
def _has_explicit_ts_cli_flags(args: argparse.Namespace) -> bool:
    if args.command == "time-series-analysis":
        return True
    if args.command != "single-factor-analysis":
        return False
    return (
        any(getattr(args, k, None) is not None for k in ("market_db", "bars_csv", "slot", "slot_id"))
        or getattr(args, "analysis_mode", None) == "time_series"
    )


def _is_routed_ts(args: argparse.Namespace, *, preloaded_cfg: Mapping[str, Any] | None = None) -> bool:
    if args.command != "single-factor-analysis":
        return args.command == "time-series-analysis"
    if _has_explicit_ts_cli_flags(args):
        return True
    if not getattr(args, "config", ""):
        return False
    from tools.agent_harness.handlers import time_series as ts_handler
    if preloaded_cfg is not None:
        return ts_handler._is_ts_config_payload(dict(preloaded_cfg))
    cfg_path = _audit_explicit_input_file(
        args.config, allowed_exts={".json", ".yaml", ".yml"}, label="config",
        base_dirs=(runner._workspace_root(),),
    )
    try:
        raw = _load_structured_mapping(cfg_path)
    except SecurityAuditError:
        raise
    except (OSError, UnicodeDecodeError, ValueError):
        raw = {}
    return ts_handler._is_ts_config_payload(raw)
def _atomic_copy_regular(src: Path, dst: Path) -> None:
    if dst.is_symlink() or src.is_symlink() or (dst.exists() and dst.is_dir()):
        raise ValueError(f"Invalid output restoration target: {dst}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    shutil.copy2(src, tmp); os.replace(tmp, dst)
def _copy_tree_regular(src_dir: Path, dst_dir: Path, *, summary_last: bool = False) -> None:
    if dst_dir.is_symlink():
        raise ValueError(f"Explicit output directory cannot be a symlink: {dst_dir}")
    children = sorted(src_dir.rglob("*"))
    if any(c.is_symlink() for c in children):
        raise ValueError(f"Refusing symlink artifact in {src_dir}")
    dst_dir.mkdir(parents=True, exist_ok=True)
    for child in children:
        if child.is_file() and not (summary_last and child.name == "summary.json" and child.parent == src_dir):
            _atomic_copy_regular(child, dst_dir / child.relative_to(src_dir))
    if summary_last and (src_dir / "summary.json").is_file():
        _atomic_copy_regular(src_dir / "summary.json", dst_dir / "summary.json")
def _resolved_import_dir(be: ColabDriveBackend, job_id: str, fallback: Path, res: Any) -> Path:
    if isinstance(payload := getattr(res, "payload", None), Mapping) and (ptd := payload.get("target_dir")):
        return Path(str(ptd)).expanduser()
    if getattr(res, "already_imported", False) and (ent := be.ledger.get(job_id)) is not None:
        if isinstance(ent.metadata, Mapping) and (td := ent.metadata.get("target_dir")):
            return Path(str(td)).expanduser()
    return fallback
def _verify_recovery_entries(imported_dir: Path, bundle: Any, prefixes: tuple[str, ...]) -> None:
    arts = getattr(bundle, "artifacts", None) if bundle is not None else None
    if not arts or not prefixes:
        return
    import stat
    from tools.remote.manifest import sha256_file
    for entry in arts:
        rel = getattr(entry, "relpath", "")
        if not any(rel == p or rel.startswith(p) for p in prefixes):
            continue
        fp = imported_dir / rel
        if fp.is_symlink() or any((imported_dir / prt).is_symlink() for prt in Path(rel).parents if prt != Path(".")) or not fp.exists() or not stat.S_ISREG(fp.lstat().st_mode):
            raise ValueError(f"Missing or invalid recovery artifact: {rel}")
        if fp.lstat().st_size != entry.size_bytes or sha256_file(fp) != entry.sha256:
            raise ValueError(f"Corrupted recovery artifact: {rel}")
def _restore_explicit_outputs(imported_dir: Path, expected_job: JobSpec | None, bundle: Any, *, cli_results_db: str | None = None, cli_run_id: str = "") -> dict[str, Any]:
    raw_ctx = getattr(bundle, "output_context", None) if bundle is not None else None
    ctx = raw_ctx if isinstance(raw_ctx, Mapping) else (expected_job.output_context if expected_job and isinstance(expected_job.output_context, Mapping) else {})
    exp = ctx.get("explicit_outputs") if isinstance(ctx, Mapping) else None
    raw_ev = exp.get("evaluation_dir") if isinstance(exp, Mapping) else None
    raw_ps = exp.get("parent_factor_screen") if isinstance(exp, Mapping) else None
    raw_ret = exp.get("return_series_dir") if isinstance(exp, Mapping) else None
    eval_src, screen_src, ret_src = imported_dir / "evaluation", imported_dir / "parent_factor_screen.json", imported_dir / "returns"
    prefixes = (*(("evaluation/",) if raw_ev or eval_src.is_dir() else ()), *(("parent_factor_screen.json",) if raw_ps or screen_src.is_file() else ()), *(("returns/",) if raw_ret else ()))
    _verify_recovery_entries(imported_dir, bundle, prefixes)
    restored = {}
    if raw_ev:
        from backtest_and_analysis.time_series.artifacts import validate_evaluation_output_dir
        ev_dest = Path(str(raw_ev)).expanduser()
        if not ev_dest.is_symlink():
            validate_evaluation_output_dir(ev_dest)
        if not eval_src.is_dir() or not (eval_src / "summary.json").is_file():
            raise ValueError(f"Missing verified evaluation recovery source: {eval_src}")
        _copy_tree_regular(eval_src, ev_dest, summary_last=True); eval_src = ev_dest
        restored["evaluation_dir"] = str(ev_dest)
    if (eval_src / "summary.json").is_file():
        restored["evaluation"] = json.loads((eval_src / "summary.json").read_text(encoding="utf-8"))
        if db_raw := cli_results_db or (exp.get("results_db") if isinstance(exp, Mapping) else None):
            from backtest_and_analysis.time_series import sha256_file
            from backtest_and_analysis.bar_evaluation import ingest_evaluation
            arts = [{"artifact_type": k, "path": str(eval_src / n), "sha256": sha256_file(eval_src / n)} for k, n in (("evaluation_summary", "summary.json"), ("per_bar_labels", "per_bar_labels.csv"), ("ic_by_horizon", "ic_by_horizon.csv"), ("quantile_stats", "quantile_stats.csv")) if (eval_src / n).is_file()]
            rc = ingest_evaluation(_res_path(str(db_raw)), evaluation_dir=eval_src, artifacts=arts, run_id=cli_run_id or (str(exp.get("run_id") or "") if isinstance(exp, Mapping) else ""))
            restored["results_db"] = {"path": str(rc.db_path), "identity_hash": rc.identity_hash, "status": rc.status}
    elif cli_results_db or (isinstance(exp, Mapping) and exp.get("results_db") and not (exp.get("target_output_db") or raw_ps or raw_ret)):
        raise ValueError(f"Missing evaluation summary for results_db ingestion: {eval_src}")
    if raw_ps:
        if not screen_src.is_file():
            raise ValueError(f"Missing verified parent_factor_screen recovery source: {screen_src}")
        restored["parent_factor_screen"] = json.loads(screen_src.read_text(encoding="utf-8"))
        _atomic_copy_regular(screen_src, ps_dest := Path(str(raw_ps)).expanduser()); restored["parent_factor_screen_path"] = str(ps_dest)
    elif screen_src.is_file():
        restored["parent_factor_screen"] = json.loads(screen_src.read_text(encoding="utf-8"))
    if raw_ret:
        if not ret_src.is_dir():
            raise ValueError(f"Missing verified return_series recovery source: {ret_src}")
        _copy_tree_regular(ret_src, ret_dest := Path(str(raw_ret)).expanduser()); restored["return_series_dir"] = str(ret_dest)
    return restored
def _read_identities_jsonl(store_root: str | Path | None) -> list[dict[str, Any]]:
    if not store_root or not (p := _res_path(store_root) / "identities.jsonl").is_file():
        return []
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
def _derive_future_label_end(
    end_str: str, future_sessions: int, calendar_obj: Any = None, *, duckdb_path: str | Path | None = None,
) -> str:
    """Advance up to future_sessions trading days past end_str; clamp gracefully if calendar ends early."""
    if future_sessions <= 0:
        return end_str
    import pandas as pd
    from utils.session_calendar import CalendarCoverageError, load_trading_calendar

    cal = calendar_obj
    if cal is None and duckdb_path:
        from utils.data_store import connect_read_only
        with connect_read_only(duckdb_path) as conn:
            cal = load_trading_calendar(conn)
    if cal is None:
        return end_str
    try:
        nxt = cal.next_sessions(end_str, int(future_sessions), include_anchor=False)
        return pd.Timestamp(nxt[-1]).date().isoformat() if len(nxt) else end_str
    except CalendarCoverageError:
        cal_end = getattr(cal, "end", None)
        return max(end_str, pd.Timestamp(cal_end).date().isoformat()) if cal_end is not None else end_str


def _export_slot_snapshot(snap_dir: Path, window: dict[str, str], frozen: Any, base_dir: Path, *, market_db: str | None = None, db_decl: str | None = None, store_root: str | Path | None = None, instruments: Any = None, frequency: str | None = None, extra_check: Callable[[Any, Path], None] | None = None, factor_id: str | None = None, factor_id_hash: str | None = None, is_synthesis: bool = False, label_horizons: tuple[int, ...] = (), label_execution_lag: int | None = None) -> tuple[Any, dict[str, Any], dict[str, Any] | None]:
    from contextlib import ExitStack
    from backtest_and_analysis.time_series.factor_bridge import read_slot_factor_values
    from slots import build_slot_from_config, is_native_slot_provider
    from utils.data_store import binding_contract
    from utils.duckdb_results_writer import connect_read_only_with_retry
    from utils.market_db import open_market_db
    from utils.market_db.identity import slot_market_db_identity
    from slots.research import open_research_slot
    _remote_non_native = ("none", "open", "static", "pmc", "custom_sessions", "duckdb_table")
    if any(
        (p := getattr(frozen, c).provider) not in _remote_non_native and not is_native_slot_provider(p)
        for c in ("bar_feed", "calendar", "universe", "aux_features", "microstructure")
    ):
        raise ValueError("Remote Slot execution only supports DuckDB/MarketDB and built-in calendar/universe providers")
    profile_dict, mdb_identity = None, None
    with ExitStack() as stack:
        if market_db is not None:
            slot, source_db = stack.enter_context(open_research_slot(market_db, frozen, base_dir, declared_db=db_decl))
            if extra_check is not None:
                extra_check(slot, source_db)
            with open_market_db(market_db) as (_, prof_obj, _):
                profile_dict = prof_obj.as_dict()
            mdb_identity = slot_market_db_identity(slot)
        elif is_native_slot_provider(frozen.bar_feed.provider):
            if not isinstance(db_decl, str) or not db_decl.strip():
                raise ValueError("Native Slot analysis requires a read-only slot_db path")
            conn = connect_read_only_with_retry(_res_path(db_decl)); stack.callback(conn.close)
            slot = build_slot_from_config(frozen, connection=conn, base_dir=base_dir)
        else:
            slot = build_slot_from_config(frozen, base_dir=base_dir)
        if label_horizons:
            lag = int(label_execution_lag) if label_execution_lag is not None else int(getattr(getattr(getattr(slot, "microstructure", None), "execution_profile", None), "min_entry_offset_bars", 0) or 0)
            window["label_end"] = _derive_future_label_end(window["feature_end"], max(int(h) for h in label_horizons) + lag, calendar_obj=getattr(slot, "calendar", None))
        bar_opts = getattr(getattr(frozen, "bar_feed", None), "options", None)
        bar_tbl = str(bar_opts.get("table") or "").strip() if isinstance(bar_opts, Mapping) else ""
        bar_tbl_bare = bar_tbl.split(".", 1)[-1] if bar_tbl else ""
        lbl_tbls = tuple(dict.fromkeys(t for t in ("bars", bar_tbl, bar_tbl_bare) if t)) if window["label_end"] > window["feature_end"] else ()
        id_recs, fv_rec = _read_identities_jsonl(store_root), None
        if store_root and factor_id:
            _, fv_row = read_slot_factor_values(store_root, slot, factor_id=factor_id, frequency=frequency or "1d", start_date=window["start"], end_date=window["feature_end"], factor_identity_hash=factor_id_hash, instruments=instruments)
            fv_rec = next((r for r in id_recs if r.get("factor_identity_hash") == fv_row["factor_identity_hash"]), None)
            id_recs = [fv_rec] if fv_rec else id_recs
        snap_m = export_snapshot(snap_dir, date_window=window, mode="general", market_db=market_db, market_slot=slot, market_factor_store=store_root, label_tables=lbl_tbls, bindings=binding_contract(include_market_dbs=True) if market_db is not None else None, instruments=instruments, frequency=frequency)
        slot_meta = {"market_db": market_db, "profile": profile_dict, "is_synthesis": is_synthesis, **({"factor_identity": fv_rec} if fv_rec else {}), **({"factor_identities": id_recs} if id_recs else {}), "calendar_id": getattr(slot.calendar, "calendar_id", None), "calendar_start": slot.calendar.start.date().isoformat() if hasattr(slot.calendar, "start") else window["start"], "calendar_end": slot.calendar.end.date().isoformat() if hasattr(slot.calendar, "end") else window["label_end"]}
        return snap_m, slot_meta, mdb_identity
def _build_remote_plan(args: argparse.Namespace, snap_dir: Path, *, out_dir: Path | None = None, _pinned_configs: Mapping[str, bytes] | None = None, _preloaded_cfg: Mapping[str, Any] | None = None, _preloaded_cfg_path: Path | None = None) -> tuple[str, str, list[str], dict[str, str], dict[str, Any], list[str], dict[str, bytes], Path | None, dict[str, Any], str | None, str | None]:
    from backtest_and_analysis.time_series import sha256_file
    from utils.data_store import binding_contract

    extra, explicit_outputs = {}, {}
    audited, preloaded_cfg, is_ts = _preflight_audit_and_load_config(args, preloaded_cfg=_preloaded_cfg, preloaded_cfg_path=_preloaded_cfg_path)
    args = argparse.Namespace(**{**vars(args), **{a: str(audited[f"cli:{a}"]) for a in ("config", "factor", "slot", "slot_config", "bars_csv", "factors_csv", "job") if f"cli:{a}" in audited}})
    if is_ts:
        from tools.agent_harness.handlers import time_series as ts_handler
        from tools.agent_harness.time_series_analysis import resolve_slot_request
        ts_cfg_path, cfg, cfg_err, guard_cfg = ts_handler._build_ts_effective_config(args, preloaded_config=preloaded_cfg)
        if ts_cfg_path is not None and "cli:config" in audited:
            _assert_audited(ts_cfg_path, audited["cli:config"], "config")
        if cfg_err is not None:
            raise cfg_err
        ts_handler._resolve_public_config_paths(
            cfg,
            config_dir=ts_cfg_path.parent if ts_cfg_path is not None else None,
        )
        harness_dirs = ({out_dir.resolve()} if out_dir is not None else set()) | ({out_dir.parent.parent.resolve()} if (out_dir is not None and out_dir.parent.name == "attempts") else set())
        req_dest, guarded_dest = ts_handler._resolve_ts_explicit_destination(args, guard_cfg, (out_dir / "evaluation") if out_dir is not None else Path("."), harness_dirs, enforce_overwrite=(getattr(args, "overwrite", None) is False))
        diag_req = bool(getattr(args, "diagnostics_report", False) or guard_cfg.get("diagnostics_report") is True)
        if getattr(args, "json_out", "") and any(p.resolve() == (jpath := _res_path(args.json_out)) or p.resolve() in jpath.parents for p in ts_handler._bar_artifact_paths(guarded_dest, diagnostics_report=True)):
            raise ValueError("--json-out must differ from evaluation artifact paths")
        raw_db, cli_db, guarded_db = ts_handler._resolve_ts_results_db(args, guard_cfg, out_dir or Path("."), guarded_dest, diagnostics_requested=diag_req)
        results_db_path = ts_handler._finalize_ts_config_and_results_db(args, cfg, raw_db, cli_db, guarded_db)
        if req_dest is not None and req_dest not in harness_dirs:
            explicit_outputs["evaluation_dir"] = str(req_dest)
        if results_db_path is not None:
            explicit_outputs.update({"results_db": str(results_db_path), **({"run_id": args.run_id} if getattr(args, "run_id", "") else {})})
        logical_cfg, logical_hashes = json.loads(json.dumps(cfg)), {}
        bars_val, factors_val, factor_val = cfg.pop("bars_csv", None), cfg.pop("factors_csv", None), cfg.pop("factor_file", None)
        argv, id_override = ["--config", f"{_WS}/config.json", "--output-dir", "@output/evaluation", "--output-root", "@workspace/.harness_out"], {"remove_keys": ["_remote_slot_meta"]}
        if bars_val:
            bars_path = _assert_audited(Path(bars_val).expanduser(), audited.get("cli:bars_csv") or audited.get("cfg:bars_csv"), "bars_csv")
            logical_hashes[str(bars_path)], csv_sources = sha256_file(bars_path), {"bars": bars_path}
            if factors_val:
                fp = _assert_audited(Path(factors_val).expanduser(), audited.get("cli:factors_csv") or audited.get("cfg:factors_csv"), "factors_csv")
                logical_hashes[str(fp)], csv_sources["factors"] = sha256_file(fp), fp
            cal_name, cbi = cfg.get("calendar"), cfg.get("calendar_by_instrument")
            ov_path = audited.get("cfg:calendar_overrides_path")
            if ov_path is None:
                repo_ov = runner.REPO_ROOT / "config" / "markets" / "_shared" / "calendar_overrides.yaml"
                ov_path = repo_ov if repo_ov.is_file() else None
            s, e = cfg.get("start_date"), cfg.get("end_date")
            cal_obj: Any = None
            cal_kw = {k: str(v).strip()[:10] for k, v in (("start_date", s), ("end_date", e)) if isinstance(v, str) and v.strip()}
            ov_rel: str | None = None
            ov_bytes: bytes | None = None
            with (tempfile.TemporaryDirectory() if ov_path is not None else nullcontext()) as _ov_td:
                if ov_path is not None:
                    # Resolve and serialize once so client snapshot and worker stage use identical bytes.
                    if ov_path.suffix.lower() in (".yaml", ".yml"):
                        pinned_ov = (_pinned_configs or {}).get(_DEFAULT_CAL_OVERRIDES_REL)
                        ov_rel = f"{_IN}/calendar_overrides.yaml"
                        if pinned_ov is not None and ov_path == runner.REPO_ROOT / _DEFAULT_CAL_OVERRIDES_REL:
                            ov_bytes = pinned_ov
                        else:
                            from pydantic import ValidationError
                            from utils.config.lint import _format_validation_errors
                            from utils.config.schemas.markets import CalendarOverridesConfig
                            ov_data = _load_structured_mapping(ov_path, label="calendar_overrides_path")
                            try:
                                CalendarOverridesConfig.model_validate(ov_data)
                            except ValidationError as exc:
                                raise SecurityAuditError(f"calendar_overrides_path failed validation (SCHEMA_VALIDATION_ERROR: {_format_validation_errors(exc)})") from None
                            ov_bytes = _dump_yaml_bytes(ov_data)
                    else:
                        ov_rel = f"{_IN}/calendar_overrides.json"
                        ov_bytes = ov_path.read_bytes()
                    staged_ov = Path(_ov_td) / Path(ov_rel).name
                    staged_ov.write_bytes(ov_bytes)
                    cal_kw["overrides_path"] = staged_ov
                if "calendar_by_instrument" in cfg:
                    if not isinstance(cbi, Mapping) or not cbi or any(not isinstance(v, str) or not v.strip() for v in cbi.values()):
                        raise ValueError("calendar_by_instrument must be a nonempty mapping of nonempty calendar names")
                    from utils.session_calendar import SessionCalendar
                    cal_obj = {str(inst): SessionCalendar(cname.strip(), **cal_kw) for inst, cname in cbi.items()}
                elif isinstance(cal_name, str) and cal_name.strip():
                    from utils.session_calendar import SessionCalendar
                    cal_obj = SessionCalendar(cal_name.strip(), **cal_kw)
            if not (isinstance(s, str) and s.strip() and isinstance(e, str) and e.strip()):
                from backtest_and_analysis.time_series import read_bar_csv
                bars = read_bar_csv(bars_path)
                if isinstance(cal_obj, Mapping):
                    sess_vals = [cal_obj[str(inst).strip()].session_at(ts, "ETH").session_date for inst, ts in zip(bars["instrument_id"], bars["timestamp_utc"])]
                    s = s if (isinstance(s, str) and s.strip()) else min(sess_vals)
                    e = e if (isinstance(e, str) and e.strip()) else max(sess_vals)
                else:
                    ts_min, ts_max = bars["timestamp_utc"].min(), bars["timestamp_utc"].max()
                    s = s if (isinstance(s, str) and s.strip()) else (cal_obj.session_at(ts_min, "ETH").session_date if (cal_obj is not None and hasattr(cal_obj, "session_at")) else ts_min.strftime("%Y-%m-%d"))
                    e = e if (isinstance(e, str) and e.strip()) else (cal_obj.session_at(ts_max, "ETH").session_date if (cal_obj is not None and hasattr(cal_obj, "session_at")) else ts_max.strftime("%Y-%m-%d"))
            window = {"start": s.strip()[:10], "feature_end": e.strip()[:10], "label_end": e.strip()[:10]}
            cal_tz = getattr(cal_obj, "timezone", None) if (cal_obj is not None and not isinstance(cal_obj, Mapping)) else None
            snap_m = export_snapshot(snap_dir, date_window=window, mode="general", csv_sources=csv_sources, calendar=cal_obj, timezone_name=cal_tz, view="ETH")
            argv.extend(["--bars-csv", "@snapshot/" + snap_m.tables["bars"]["relpath"], *(["--factors-csv", "@snapshot/" + snap_m.tables["factors"]["relpath"]] if "factors" in snap_m.tables else [])])
            if ov_rel is not None and ov_bytes is not None:
                extra[ov_rel], cfg["calendar_overrides_path"] = ov_bytes, ov_rel
            id_override.update({"logical_config": logical_cfg, "input_file_hashes": logical_hashes})
        else:
            from utils.market_db import market_db_sidecar_path
            from utils.market_db.research import same_database
            s, e = str(cfg.get("start_date") or ""), str(cfg.get("end_date") or "")
            if not s or not e:
                raise ValueError("Remote time-series slot execution requires start_date and end_date")
            slot_cfg_in = cfg
            if isinstance(raw_sdecl := cfg.get("slot_config", cfg.get("slot")), str) and raw_sdecl != "jq_ashare_local":
                sk = "slot_config" if "slot_config" in cfg else "slot"
                exp_s = audited.get("cli:slot") if (sk == "slot" and "cli:slot" in audited) else audited.get(f"cfg:{sk}")
                slot_path = _assert_audited(runner._resolve_slot_declaration_path(raw_sdecl, config_path=ts_cfg_path, repo_root=runner.REPO_ROOT, package_root=runner.PACKAGE_ROOT), exp_s, sk)
                if slot_path.suffix.lower() in {".yaml", ".yml"}:
                    slot_cfg_in = {**cfg, sk: _load_audited_yaml_mapping(slot_path, label="slot_config"), "slot_base_dir": str(slot_path.resolve().parent)}
                else:
                    slot_cfg_in = {**cfg, sk: str(slot_path)}
            window, (frozen, base_dir) = {"start": s[:10], "feature_end": e[:10], "label_end": e[:10]}, resolve_slot_request(slot_cfg_in)
            def _check_ts(_: Any, source_db: Path) -> None:
                if factor_val or any(getattr(args, n, None) for n in ("materialize_only", "mining_only", "use_dynamic", "pool")):
                    raise ValueError("--market-db selects a Slot evaluation over committed market factors")
                for prot in (source_db, market_db_sidecar_path(source_db)):
                    ts_handler._validate_bar_output_paths(prot, out_dir or Path("."), getattr(args, "json_out", ""), guarded_dest, diagnostics_report=diag_req, database_label="market_db")
                    if guarded_db is not None and same_database(prot, guarded_db):
                        raise ValueError("results_db must differ from the market database and its profile")
            snap_m, slot_meta, mdb_id = _export_slot_snapshot(snap_dir, window, frozen, base_dir, market_db=cfg.get("market_db"), db_decl=cfg.get("slot_db", cfg.get("duckdb_path")), store_root=cfg.get("factor_store_root"), instruments=cfg.get("instruments"), frequency=cfg.get("frequency"), extra_check=_check_ts, factor_id=(None if factor_val else cfg.get("factor_id")), factor_id_hash=cfg.get("factor_identity_hash"))
            if mdb_id is not None:
                cfg["market_db_identity"] = mdb_id
            id_override["slot_overrides"] = {"slot_base_dir": str(base_dir), **{k: logical_cfg[k] for k in ("slot_base_dir", "slot_db", "duckdb_path", "factor_store_root", "factor_file") if k in logical_cfg}}
            cfg.pop("slot", None)
            cfg["slot_config"], cfg["_remote_slot_meta"], extra[f"{_IN}/slot_meta.json"] = frozen.as_dict(), f"{_IN}/slot_meta.json", _jbytes(slot_meta)
        if factor_val:
            fpath = _assert_audited(Path(factor_val).expanduser(), audited.get("cli:factor") or audited.get("cfg:factor_file"), "factor_file")
            extra[f"{_IN}/factor_impl.py"] = fpath.read_bytes(); argv.extend(["--factor", f"{_WS}/factor_impl.py"])
        if getattr(args, "diagnostics_report", False):
            argv.append("--diagnostics-report")
        cfg["_remote_identity_override"] = f"{_IN}/identity_override.json"
        extra[f"{_IN}/identity_override.json"], extra[f"{_IN}/config.json"] = _jbytes(id_override), _jbytes(cfg)
        return "time-series-analysis", ("general" if bars_val else "private_bindings"), argv, window, {}, ([] if bars_val else _remote_cfg_list()), extra, None, explicit_outputs, snap_m.binding_hash, snap_m.market_db_profile_hash
    if args.command == "parent-factor-screen":
        import pandas as pd
        if (ev_out := Path(args.output).expanduser()).is_symlink() or (ev_out.exists() and ev_out.is_dir()):
            raise ValueError(f"Invalid --output path for parent-factor-screen: {ev_out}")
        explicit_outputs["parent_factor_screen"] = str(ev_out.resolve())
        job_path = _audit_explicit_input_file(args.job, allowed_exts={".json"}, label="job")
        job_obj = json.loads(job_path.read_text(encoding="utf-8"))
        dev, db_cfg, parent_cfg = job_obj["development"], job_obj["database"], job_obj.get("parent", {})
        parent_raw = parent_cfg.get("path", "")
        parent_path = _audit_explicit_input_file(parent_raw, allowed_exts={".parquet"}, label="parent_parquet", max_bytes=256 * 1024 * 1024) if parent_raw else None
        if not parent_path or not parent_cfg.get("sha256") or sha256_file(parent_path) != str(parent_cfg["sha256"]):
            raise ValueError("parent score hash mismatch before remote snapshot export")
        window = {"start": str(dev["start_date"]), "feature_end": str(dev["end_date"]), "label_end": str(dev["end_date"])}
        frames = {**_extract_duckdb_frames(db_cfg["price_db_path"], (str(db_cfg.get("price_table", "price_data_daily")), "trading_calendar")), **_extract_duckdb_frames(db_cfg["factor_db_path"], (str(db_cfg.get("factor_table", "factor_values")),))}
        pdf = pd.read_parquet(parent_path)
        frames["parent_score"] = pdf.reset_index() if (isinstance(pdf.index, pd.MultiIndex) or pdf.index.name is not None) else pdf
        m = export_snapshot(snap_dir, date_window=window, mode="general", frames=frames, static_tables=tuple(t for t in ("trading_calendar",) if t in frames))
        rjob = json.loads(json.dumps(job_obj))
        rjob["database"]["price_db_path"] = rjob["database"]["factor_db_path"] = "@snapshot"
        rjob["parent"]["path"], rjob["parent"]["sha256"] = "@snapshot/" + m.tables["parent_score"]["relpath"], m.tables["parent_score"]["sha256"]
        extra[f"{_IN}/parent_job.json"] = _jbytes(rjob)
        return "parent-factor-screen", "private_bindings", ["--job", f"{_WS}/parent_job.json", "--output", "@output/parent_factor_screen.json", "--output-root", "@workspace/.harness_out"], window, {"inputs": {t: {"role": "input", "table": f"main.{t}", "version": m.snapshot_id} for t in frames if t != "parent_score"}}, _remote_cfg_list(), extra, None, explicit_outputs, m.binding_hash, m.market_db_profile_hash
    contract, cfg_path = binding_contract(), (runner._resolve_repo_relative_path(args.config) if getattr(args, "config", "") else None)
    raw_cfg = preloaded_cfg if preloaded_cfg is not None else (_load_structured_mapping(cfg_path) if (cfg_path and cfg_path.is_file()) else {})
    def _bind(win: dict[str, str], in_db: str | None, out_db: str | None, specs: list[tuple[str | None, Sequence[str]]], *, label_shadow_tables: Sequence[str] = ()) -> tuple[dict[str, Any], str | None, str | None]:
        shadows = tuple(dict.fromkeys(str(t) for t in label_shadow_tables)) if win["label_end"] > win["feature_end"] else ()
        if contract.get("input_db") and contract.get("inputs"):
            eff_shadows = tuple(t for t in shadows if t in contract["inputs"])
            sm = export_snapshot(snap_dir, date_window=win, mode="private_bindings", bindings=contract, label_shadow_tables=eff_shadows)
            out_c = dict(contract)
            if eff_shadows:
                out_c["label_inputs"] = {t: {"role": "input", "table": f"main.{t}__label", "version": sm.snapshot_id, "partition_role": "label"} for t in eff_shadows}
            return out_c, sm.binding_hash, sm.market_db_profile_hash
        frames = {k: v for p, tbls in specs if p for k, v in _extract_duckdb_frames(p, tbls).items()}
        eff_shadows = tuple(t for t in shadows if t in frames)
        sm = export_snapshot(snap_dir, date_window=win, mode="general", frames=frames, label_shadow_tables=eff_shadows, static_tables=tuple(t for t in ("trading_calendar", "market_db_profile") if t in frames))
        b_out: dict[str, Any] = {**({"input_db": str(_res_path(in_db))} if in_db else {}), "inputs": {t: {"role": "input", "table": f"main.{t}", "version": sm.snapshot_id} for t in frames}, **({"output_db": str(_res_path(out_db))} if out_db else {})}
        if eff_shadows:
            b_out["label_inputs"] = {t: {"role": "input", "table": f"main.{t}__label", "version": sm.snapshot_id, "partition_role": "label"} for t in eff_shadows}
        return b_out, sm.binding_hash, sm.market_db_profile_hash
    if args.command == "single-factor-analysis":
        from tools.agent_harness.handlers.analysis import _validate_daily_single_factor_args

        if (daily_err := _validate_daily_single_factor_args(args)) is not None:
            raise ValueError(daily_err[0])
        if cfg_path is not None and cfg_path.suffix.lower() in {".yaml", ".yml"}:
            from utils.config.schemas.synthesis import SynthesisPipelineConfig

            SynthesisPipelineConfig.model_validate(raw_cfg, strict=True)
        from backtest_and_analysis.factor_loader import FactorLoader
        import run_analysis_main as ram
        from tools.agent_harness.result_content import resolve_effective_analysis_config
        eff = resolve_effective_analysis_config(raw_cfg or None, config_path=cfg_path, factor=args.factor, pools=args.pool or (), use_dynamic=args.use_dynamic, materialize_only=args.materialize_only, mining_only=args.mining_only, causal_gate_policy=getattr(args, "causal_gate_policy", None),
                                                causal_gate_window_years=getattr(args, "causal_gate_window_years", None), filter_pools=True)
        factor_src = _audit_explicit_input_file(args.factor, allowed_exts={".py"}, label="factor") if args.factor else None
        duckdb_path, results_db = eff.get("duckdb_path") or contract.get("input_db"), eff.get("results_duckdb_path") or contract.get("output_db")
        start_str, end_str = str(eff["start_date"]), str(eff["end_date"])
        if eff.get("factor_history_start_date") is not None:
            eff_start = {**eff, **({"duckdb_path": str(_res_path(duckdb_path))} if duckdb_path else {})}
            classes = FactorLoader.load_factor_class_from_file(str(factor_src)) if factor_src is not None else FactorLoader.load_factor_classes(eff.get("factors") or eff.get("factor_names") or ([eff["factor"]] if eff.get("factor") else []))
            if classes:
                start_str = min(ram._factor_data_start_date(cls, eff_start) for cls in classes)
        periods, _, execution_lag = ram._resolve_eval_params(eff)
        future_sess = ram._required_future_sessions(periods, execution_lag, mining_only=bool(getattr(args, "mining_only", False) or getattr(args, "materialize_only", False) or eff.get("mining_only") or eff.get("materialize_only")))
        win = {"start": start_str, "feature_end": end_str, "label_end": _derive_future_label_end(end_str, future_sess, duckdb_path=duckdb_path)}
        price_tbl = eff.get("price_table", "price_data_daily")
        bindings, b_hash, p_hash = _bind(win, duckdb_path, results_db, [(duckdb_path, [price_tbl, eff.get("fundamental_table", "factor_data"), "trading_calendar", "market_db_profile"])], label_shadow_tables=(price_tbl,))
        extra[f"{_IN}/config.json"] = _jbytes({**(raw_cfg or eff), **({"duckdb_path": str(_res_path(duckdb_path))} if duckdb_path else {}), **({"results_duckdb_path": str(_res_path(results_db))} if results_db else {})})
        argv = ["--config", f"{_WS}/config.json", "--output-root", "@workspace/.harness_out", *( ["--factor", f"{_WS}/factor_impl.py"] if factor_src is not None else []), *(f for f, a in (("--use-dynamic", "use_dynamic"), ("--materialize-only", "materialize_only"), ("--mining-only", "mining_only")) if getattr(args, a, False)), *(x for p in (getattr(args, "pool", ()) or ()) for x in ("--pool", p)), *(["--causal-gate-policy", args.causal_gate_policy] if getattr(args, "causal_gate_policy", None) is not None else [])]
        if getattr(args, "causal_gate_window_years", None) is not None:
            argv.extend(["--causal-gate-window-years", str(eff["causal_gate_window_years"])])
        if factor_src is not None:
            extra[f"{_IN}/factor_impl.py"] = factor_src.read_bytes()
        if (tdb := _res_path(results_db)) is not None:
            explicit_outputs["target_output_db"] = str(tdb)
        return "single-factor-analysis", "private_bindings", argv, win, bindings, _remote_cfg_list(), extra, tdb, explicit_outputs, b_hash, p_hash
    from tools.agent_harness.handlers import synthesis as synth_handler
    def _audit_slot_loader(p: Path) -> Mapping[str, Any]:
        exp_slot = audited.get("cli:slot_config") or audited.get("cfg:slot_config") or audited.get("cfg:slot")
        return _load_audited_yaml_mapping(_assert_audited(p, exp_slot, "slot_config"), label="slot_config")
    syn = synth_handler._resolve_synthesis_inputs(args, preloaded_config=preloaded_cfg, slot_loader=_audit_slot_loader)
    if "cli:config" in audited:
        _assert_audited(syn["resolved_config_path"], audited["cli:config"], "synthesis config")
    raw_cfg = syn["raw_config"]
    period, db_cfg = raw_cfg.get("analysis_period") or raw_cfg, raw_cfg.get("database", {})
    win = {"start": str(period["start_date"]), "feature_end": str(period["end_date"]), "label_end": str(period["end_date"])}
    pe_cfg = raw_cfg.get("performance_evaluation") if isinstance(raw_cfg.get("performance_evaluation"), Mapping) else {}
    ic_periods = tuple(int(p) for p in (pe_cfg.get("ic_periods") or (1, 5, 10))) if (not pe_cfg.get("skip_alphalens_analysis", False)) else ()
    raw_lag = int(pe_cfg["execution_lag"]) if pe_cfg.get("execution_lag") is not None else None
    results_db, factor_db, price_db = (db_cfg.get("local_db", {}).get("duckdb_path") or contract.get("output_db")), db_cfg.get("factor_db", {}).get("duckdb_path"), (db_cfg.get("price_db", {}).get("duckdb_path") or raw_cfg.get("slot_db"))
    store_raw, slot_decl, rcfg, tdb = (syn["resolved_factor_store"] or raw_cfg.get("factor_values_store")), (syn["resolved_slot_cfg"] or raw_cfg.get("slot_config") or raw_cfg.get("slot")), json.loads(json.dumps(raw_cfg)), _res_path(results_db)
    argv = ["--config", f"{_WS}/config.json", "--return-series-output-dir", "@output/returns", "--output-root", "@workspace/.harness_out", *(["--market-db", str(syn["market_db"])] if syn["market_db"] is not None else []), *(x for f, a in (("--slot-id", "slot_id"), ("--frequency", "frequency")) if (v := str(getattr(args, a, "") or "").strip()) for x in (f, v))]
    from utils.time_axis.frequency import Frequency
    syn_freq = str(syn["frequency_arg"] or raw_cfg.get("frequency") or "1d").strip().lower()
    if (syn["slot"] is not None or slot_decl or store_raw) and not (factor_db and price_db):
        from slots.research import resolve_research_slot
        from utils.market_db.research import synthesis_market_db_paths
        if syn.get("resolved_slot_pair") is not None:
            frz, bdir = syn["resolved_slot_pair"]
        else:
            sdecl: Any = slot_decl
            bdir_in = _res_path(rcfg.get("slot_base_dir") or syn["resolved_config_path"].parent)
            if isinstance(slot_decl, str) and slot_decl != "jq_ashare_local":
                sdecl_p = _assert_audited(runner._resolve_slot_declaration_path(slot_decl, config_path=syn["resolved_config_path"], repo_root=runner.REPO_ROOT, package_root=runner.PACKAGE_ROOT), audited.get("cli:slot_config") or audited.get("cfg:slot_config") or audited.get("cfg:slot"), "slot_config")
                if sdecl_p.suffix.lower() in {".yaml", ".yml"}:
                    sdecl, bdir_in = _load_audited_yaml_mapping(sdecl_p, label="slot_config"), sdecl_p.resolve().parent
                else:
                    sdecl = str(sdecl_p)
            frz, bdir = resolve_research_slot(sdecl, syn["slot_id_arg"] or rcfg.get("slot_id"), bdir_in)
        eff_freq = str(syn["frequency_arg"] or rcfg.get("frequency") or frz.bar_feed.options.get("frequency") or "1d").strip().lower()
        snap_m, slot_meta, _ = _export_slot_snapshot(snap_dir, win, frz, bdir, market_db=syn["market_db"], db_decl=synthesis_market_db_paths(raw_cfg)[0] or price_db, store_root=store_raw, frequency=syn["frequency_arg"] or rcfg.get("frequency") or None, is_synthesis=True, label_horizons=(ic_periods if Frequency.parse(eff_freq).canonical == "1d" else ()), label_execution_lag=raw_lag)
        bindings, b_hash, p_hash = ({"output_db": str(tdb)} if tdb is not None else {}), snap_m.binding_hash, snap_m.market_db_profile_hash
        rcfg.pop("slot", None)
        rcfg["slot_config"], rcfg["_remote_slot_meta"], extra[f"{_IN}/slot_meta.json"] = frz.as_dict(), f"{_IN}/slot_meta.json", _jbytes(slot_meta)
    else:
        syn_future = (max(ic_periods) + (raw_lag if raw_lag is not None else 0)) if (ic_periods and Frequency.parse(syn_freq).canonical == "1d") else 0
        win["label_end"] = _derive_future_label_end(win["feature_end"], syn_future, duckdb_path=price_db or factor_db)
        price_tbl = str(db_cfg.get("price_table", "price_data_daily"))
        bindings, b_hash, p_hash = _bind(win, price_db or factor_db, results_db, [(factor_db, (db_cfg.get("factor_table", "factor_values"),)), (price_db, (price_tbl, "trading_calendar", "market_db_profile"))], label_shadow_tables=(price_tbl,))
        if not (contract.get("input_db") and contract.get("inputs")) and bindings.get("input_db") and isinstance(rcfg.get("database"), dict):
            for db_key in ("price_db", "factor_db"):
                if isinstance(rcfg["database"].get(db_key), dict) and rcfg["database"][db_key].get("duckdb_path"):
                    rcfg["database"][db_key]["duckdb_path"] = bindings["input_db"]
        if syn["resolved_slot_cfg"] == "jq_ashare_local":
            argv.extend(["--slot-config", "jq_ashare_local"])
        elif syn["resolved_slot_cfg"]:
            if syn.get("resolved_slot_pair") is not None:
                extra[f"{_IN}/slot_config.json"] = _jbytes(syn["resolved_slot_pair"][0].as_dict())
            else:
                sc_path = _audit_explicit_input_file(syn["resolved_slot_cfg"], allowed_exts={".json", ".yaml", ".yml"}, label="slot_config")
                extra[f"{_IN}/slot_config.json"] = _jbytes(_load_audited_yaml_mapping(sc_path, label="slot_config")) if sc_path.suffix.lower() in {".yaml", ".yml"} else sc_path.read_bytes()
            argv.extend(["--slot-config", f"{_WS}/slot_config.json"])
    extra[f"{_IN}/config.json"] = _jbytes(rcfg)
    if raw_ret := str(getattr(args, "return_series_output_dir", "") or "").strip():
        if (ret_p := Path(raw_ret).expanduser()).is_symlink():
            raise ValueError(f"return_series_output_dir cannot be a symlink: {ret_p}")
        explicit_outputs["return_series_dir"] = str(ret_p.resolve())
    if tdb is not None:
        explicit_outputs["target_output_db"] = str(tdb)
    return "factor-synthesis", "private_bindings", argv, win, bindings, _remote_cfg_list(), extra, tdb, explicit_outputs, b_hash, p_hash


def _emit_guard_failure(
    action: str, mode: str, run_id: str, cmd: Sequence[str], started_at: str, *, reason: str, message: str,
) -> HarnessResult:
    """Return a structured precondition failure without touching caller or remote filesystems."""
    res = runner._failure_result(
        action=action, mode=mode, output_dir=Path("outputs") / "agent_harness" / action.replace(" ", "_"),
        run_id=run_id, command=cmd, started_at=started_at, reason=reason, exit_code=runner.EXIT_PRECONDITION,
        metrics={"error": message}, artifacts=[],
    )
    if res.error is not None:
        res.error["message"] = message
    return res


def maybe_dispatch_remote(args: argparse.Namespace) -> HarnessResult | None:
    """Intercept --executor colab for supported commands; return None for --executor local."""
    if getattr(args, "executor", "local") != "colab":
        return None
    action, run_id, started_at = args.command, getattr(args, "run_id", ""), runner._utc_now()
    preloaded_cfg: dict[str, Any] | None = None
    preloaded_cfg_path: Path | None = None
    try:
        ensure_remote_enabled()
        raw_cfg = getattr(args, "config", None)
        if raw_cfg is not None:
            if not isinstance(raw_cfg, (str, Path)):
                raise RemoteExecutionError(f"config path must be str or Path, got {type(raw_cfg).__name__}")
            from tools.agent_harness.handlers import time_series as ts_handler
            cfg_base = ts_handler._resolve_ts_cli_base() if _has_explicit_ts_cli_flags(args) else runner._workspace_root()
            preloaded_cfg_path = _audit_explicit_input_file(raw_cfg, allowed_exts={".json", ".yaml", ".yml"}, label="config", base_dirs=(cfg_base,))
            if preloaded_cfg_path.suffix.lower() in {".yaml", ".yml"}:
                preloaded_cfg = _load_audited_yaml_mapping(preloaded_cfg_path, label="config")
            else:
                try:
                    loaded_json = json.loads(preloaded_cfg_path.read_text(encoding="utf-8"))
                    preloaded_cfg = dict(loaded_json) if isinstance(loaded_json, Mapping) else None
                except (OSError, UnicodeDecodeError, ValueError):
                    preloaded_cfg = None
            ensure_remote_enabled(config=preloaded_cfg if preloaded_cfg is not None else preloaded_cfg_path)
    except RemoteDisabledError as exc:
        return _emit_guard_failure(action, "colab", run_id, [action, "--executor", "colab"], started_at, reason=exc.code, message=str(exc))
    except (ValueError, RemoteExecutionError, OSError) as exc:
        return _emit_guard_failure(action, "colab", run_id, [action, "--executor", "colab"], started_at, reason="remote_config_invalid", message=_format_dispatch_error(exc))
    from tools.agent_harness.handlers import time_series as ts_handler
    from utils.code_version import resolve_code_version
    json_out = getattr(args, "json_out", "")
    is_ts = _is_routed_ts(args, preloaded_cfg=preloaded_cfg)
    out_dir = runner._output_dir(action, ts_handler._resolve_ts_output_root(args)[0] if is_ts else runner._resolve_args_output_root(getattr(args, "output_root", "")), run_id)
    if action == "single-factor-analysis" and not is_ts:
        from tools.agent_harness.handlers.analysis import _validate_daily_single_factor_args

        if (daily_err := _validate_daily_single_factor_args(args)) is not None:
            msg, unsupported_flags, analysis_mode = daily_err
            return _emit(
                False, action, "colab", out_dir, run_id, [action, "--executor", "colab"],
                started_at,
                {"failure_reason": "unsupported_daily_arguments", "unsupported_flags": unsupported_flags, "analysis_mode": analysis_mode},
                reason="unsupported_daily_arguments", message=msg, exit_code=runner.EXIT_PRECONDITION,
                json_out=json_out,
            )
    try:
        remote_dir = resolve_remote_dir(getattr(args, "remote_dir", None))
    except RemoteDisabledError as exc:
        return _emit_guard_failure(action, "colab", run_id, [action, "--executor", "colab"], started_at, reason=exc.code, message=str(exc))
    except ValueError as exc:
        return _emit(False, action, "colab", out_dir, run_id, [action], started_at, {}, reason="remote_dir_not_configured", message=str(exc), exit_code=runner.EXIT_PRECONDITION, json_out=json_out)
    job_id, code_version, spec = (f"{action}-{run_id}" if run_id else f"{action}-{uuid.uuid4().hex[:12]}").replace("/", "_"), resolve_code_version(runner.REPO_ROOT)[0], None
    try:
        with tempfile.TemporaryDirectory(prefix="remote-stage-") as tmp_str:
            tmp_root = Path(tmp_str)
            stage_ws, snap_dir = tmp_root / "workspace", tmp_root / "snapshot"
            stage_ws.mkdir(parents=True, exist_ok=True)
            pinned_configs, pinned_cal_path = _pin_default_calendar_overrides(runner.REPO_ROOT, tmp_root)
            from utils.session_calendar import pin_default_overrides
            with (pin_default_overrides(pinned_cal_path) if pinned_cal_path is not None else nullcontext()):
                eff_cmd, mode, remote_argv, window, bindings, auth_files, extra_files, target_db, explicit_outputs, b_hash, p_hash = _build_remote_plan(args, snap_dir, out_dir=out_dir, _pinned_configs=pinned_configs, _preloaded_cfg=preloaded_cfg, _preloaded_cfg_path=preloaded_cfg_path)
            include_paths, eff_auth = _stage_workspace(runner.REPO_ROOT, stage_ws, mode=mode, extra=extra_files, auth=auth_files, pinned_configs=pinned_configs)
            raw_q = os.environ.get("QUANT_OUTPUT_CONTEXT", "").strip()
            out_ctx = {"quantation_code_version": code_version, "data_bindings": (dict(bindings) if raw_q else {"publish_outputs": False, **bindings}), **({"explicit_outputs": explicit_outputs} if explicit_outputs else {}), **({"quant_output_context": json.loads(raw_q)} if raw_q else {})}
            spec = JobSpec(job_id=job_id, command=eff_cmd, argv=tuple(remote_argv), executor="colab", source_hash="pending", binding_hash=b_hash, profile_hash=p_hash, output_context=out_ctx, date_window=window, created_at=started_at, schema_version=SCHEMA_VERSION)
            be = ColabDriveBackend(remote_dir=remote_dir, workspace_root=stage_ws, importer=_HarnessBundleImporter())
            exec_res = be.run(spec, target_dir=out_dir, wait_sec=(float(getattr(args, "timeout_sec", 1800) or 1800) if getattr(args, "wait", False) else 0.0), dry_run=bool(args.dry_run), snapshot_dir=snap_dir, pack_kwargs={"mode": mode, "include_paths": include_paths, "authorized_files": eff_auth}, import_kwargs={"target_output_db": target_db} if target_db is not None else {})
            restored_wait = _restore_explicit_outputs(_resolved_import_dir(be, exec_res.job_id, out_dir, exec_res), spec, exec_res.bundle, cli_results_db=getattr(args, "results_db", None), cli_run_id=run_id) if (not args.dry_run and exec_res.ok and exec_res.state == "imported") else {}
    except (OSError, ValueError, RuntimeError, RemoteExecutionError, BundleVerificationError) as exc:
        return _emit(False, action, "colab", out_dir, run_id, [action, "--executor", "colab"], started_at, {}, reason="remote_dispatch_failed", message=_format_dispatch_error(exc), exit_code=runner.EXIT_PRECONDITION, json_out=json_out)
    cmd_argv = [action, "--executor", "colab", "--remote-dir", str(remote_dir)]
    if args.dry_run:
        return _emit(True, action, "dry_run", out_dir, run_id, cmd_argv, started_at, {"executor": "colab", "job_id": job_id, "remote_command": eff_cmd, **exec_res.payload}, reason="dry_run", json_out=json_out)
    if not exec_res.ok:
        return _emit(False, action, "colab", out_dir, run_id, cmd_argv, started_at, {"job_id": job_id, "status": exec_res.state}, reason="remote_execution_failed", message=exec_res.error or f"Remote job {job_id!r} failed ({exec_res.state})", json_out=json_out)
    metrics: dict[str, Any] = {"executor": "colab", "job_id": exec_res.job_id, "status": exec_res.state, "remote_dir": str(remote_dir), "already_imported": exec_res.already_imported, **exec_res.payload, **restored_wait}
    extra_arts = [{"artifact_type": "algorithm_parent_factor_screen", "path": pfs}] if (pfs := metrics.get("parent_factor_screen_path")) else []
    return _emit(True, action, "colab", out_dir, run_id, cmd_argv, started_at, metrics, artifacts=runner._common_artifacts(out_dir) + extra_arts + [{"artifact_type": "remote_artifact", "path": str(out_dir / a)} for a in exec_res.artifacts], reason=("ok" if exec_res.state == "imported" else f"remote_{exec_res.state}"), json_out=json_out)
def _run_remote_cmd(dir_key: str, action: str, mode: str, cmd: Sequence[str], args: argparse.Namespace, fn: Callable[[Path], tuple[dict[str, Any], tuple[str, str] | None]], reason: str, err_cls: tuple[type[BaseException], ...]) -> HarnessResult:
    started_at = runner._utc_now()
    try:
        ensure_remote_enabled()
    except RemoteDisabledError as exc:
        return _emit_guard_failure(action, mode, args.run_id, cmd, started_at, reason=exc.code, message=str(exc))
    except (ValueError, RemoteExecutionError, OSError) as exc:
        return _emit_guard_failure(action, mode, args.run_id, cmd, started_at, reason="remote_config_invalid", message=str(exc))
    out_dir = runner._output_dir(dir_key, runner._resolve_args_output_root(args.output_root), args.run_id)
    try:
        metrics, fail = fn(out_dir)
        return _emit(False, action, mode, out_dir, args.run_id, cmd, started_at, metrics, reason=fail[0], message=fail[1], exit_code=runner.EXIT_PRECONDITION, json_out=args.json_out) if fail else _emit(True, action, mode, out_dir, args.run_id, cmd, started_at, metrics, json_out=args.json_out)
    except RemoteDisabledError as exc:
        return _emit_guard_failure(action, mode, args.run_id, cmd, started_at, reason=exc.code, message=str(exc))
    except err_cls as exc:
        return _emit(False, action, mode, out_dir, args.run_id, cmd, started_at, {}, reason=reason, message=str(exc), exit_code=(runner.EXIT_PRECONDITION if isinstance(exc, (ValueError, BundleVerificationError)) else runner.EXIT_EXECUTION), json_out=args.json_out)
def _vkw(args: argparse.Namespace) -> dict[str, Any]:
    return {k: v for k in ("expected_source_hash", "expected_binding_hash", "expected_profile_hash", "max_feature_end") if (v := getattr(args, k, None)) is not None}
def _handle_remote_lifecycle(args: argparse.Namespace) -> HarnessResult:
    act = f"remote {args.remote_action}"
    def _do(out_dir: Path) -> tuple[dict[str, Any], tuple[str, str] | None]:
        ensure_remote_enabled()
        be = ColabDriveBackend(remote_dir=resolve_remote_dir(args.remote_dir), importer=_HarnessBundleImporter())
        if args.remote_action in {"status", "cancel"}:
            return (be.status(args.job_id) if args.remote_action == "status" else be.cancel(args.job_id)).to_dict(), None
        exp_job, cli_db = be._load_job_spec(args.job_id), _res_path(args.target_output_db)
        if not (dest_dir := _res_path(args.target_dir)):
            ent = be.ledger.get(args.job_id)
            rec_td = ent.metadata.get("target_dir") if (ent is not None and ent.state.value == "imported" and isinstance(ent.metadata, Mapping)) else None
            dest_dir = _res_path(rec_td) or out_dir
        exp_out = exp_job.output_context.get("explicit_outputs") if (exp_job and isinstance(exp_job.output_context, Mapping)) else None
        eff_db = cli_db or (_res_path(exp_out.get("target_output_db")) if isinstance(exp_out, Mapping) else None)
        res = be.collect(args.job_id, dest_dir, expected_job=exp_job, **_vkw(args), import_kwargs={"target_output_db": eff_db} if eff_db else {})
        payload = res.to_dict()
        if res.ok and res.state == "imported" and (restored := _restore_explicit_outputs(_resolved_import_dir(be, args.job_id, dest_dir, res), exp_job, res.bundle)):
            payload["restored_outputs"] = restored
            if "results_db" in restored:
                payload["results_db"] = restored["results_db"]
        return payload, (None if res.ok else ("remote_collect_failed", res.error or f"Job {args.job_id!r} not complete ({res.state})"))
    return _run_remote_cmd("remote", act, "colab", [act, args.job_id], args, _do, "remote_lifecycle_failed", (ValueError, RemoteExecutionError, BundleVerificationError, OSError))
def _handle_remote_snapshot(args: argparse.Namespace) -> HarnessResult:
    def _do(_: Path) -> tuple[dict[str, Any], None]:
        ensure_remote_enabled()
        csv_src = _res_path(args.csv_dir) or ({k: _res_path(v) for k, v in (("bars", args.bars_csv), ("factors", args.factors_csv)) if v} or None)
        m = export_snapshot(_res_path(args.output_dir), date_window={"start": args.start, "feature_end": args.feature_end, "label_end": args.label_end or args.feature_end}, mode=args.mode, csv_sources=csv_src, market_db=args.market_db, market_slot=args.slot_config, tables=args.table or None, label_tables=tuple(args.label_table or ()), static_tables=tuple(args.static_table or ()))
        return {"snapshot_id": m.snapshot_id, "manifest": m.to_dict()}, None
    return _run_remote_cmd("remote-snapshot", "remote-snapshot export", "local", ["remote-snapshot", "export"], args, _do, "remote_snapshot_failed", (ValueError, RemoteExecutionError, OSError))
def _handle_remote_job(args: argparse.Namespace) -> HarnessResult:
    act = f"remote-job {args.remote_job_action}"
    def _do(_: Path) -> tuple[dict[str, Any], None]:
        ensure_remote_enabled()
        if args.remote_job_action == "pack":
            sr, od, sid, bh, ph = _res_path(args.source_root), _res_path(args.output_dir), getattr(args, "snapshot_id", None), getattr(args, "binding_hash", None), getattr(args, "profile_hash", None)
            if raw_sd := getattr(args, "snapshot_dir", None):
                sm = stage_verified_snapshot_dir(Path(raw_sd).expanduser(), od / "snapshot", dry_run=bool(args.dry_run))
                sid, bh, ph = sid or sm.snapshot_id, bh or sm.binding_hash, ph or sm.market_db_profile_hash
            spec = JobSpec(job_id=args.job_id, command=args.job_command, argv=tuple(json.loads(raw_aj) if (raw_aj := getattr(args, "argv_json", None)) else (getattr(args, "job_argv", ()) or ())), executor="colab", source_hash="pending", binding_hash=bh, profile_hash=ph, output_context=(json.loads(raw_oc) if (raw_oc := getattr(args, "output_context", None)) else {}), snapshot_id=sid, date_window={"start": args.start, "feature_end": args.feature_end, "label_end": args.label_end or args.feature_end}, created_at=runner._utc_now())
            return pack_job(spec, sr, od, dry_run=bool(args.dry_run), mode=args.mode, authorized_files=args.authorized_file, include_paths=(args.include_paths if args.include_paths is not None else (resolve_runtime_include_paths(sr) if args.runtime_scope else None))), None
        if tgt := _res_path(args.claim_remote_dir):
            from tools.remote import claim_pending_job_with_handle, run_claimed_job
            claimed = claim_pending_job_with_handle(tgt, args.worker_id, lease_ttl_sec=args.lease_ttl_sec)
            return ({"ok": True, "claimed": None} if claimed is None else run_claimed_job(claimed, remote_dir=tgt, local_mode=bool(args.local), local_work_root=(_res_path(args.work_root) or Path(tempfile.gettempdir()) / "remote_work"))), None
        if not args.job_dir:
            raise ValueError("--job-dir or --claim-remote-dir is required")
        return run_remote_job(_res_path(args.job_dir), local_mode=bool(args.local), work_root=_res_path(args.work_root), result_dir=_res_path(args.result_dir)), None
    return _run_remote_cmd("remote-job", act, "local", [act], args, _do, "remote_job_failed", (ValueError, RemoteExecutionError, OSError))
def _handle_remote_bundle(args: argparse.Namespace) -> HarnessResult:
    act = f"remote-bundle {args.remote_bundle_action}"
    def _do(_: Path) -> tuple[dict[str, Any], tuple[str, str] | None]:
        ensure_remote_enabled()
        bdir, kw, imp = _res_path(args.bundle_dir), _vkw(args), _HarnessBundleImporter()
        return ((vres.to_dict(), (None if vres.ok else ("bundle_verification_failed", "; ".join(vres.errors)))) if (args.remote_bundle_action == "verify" and (vres := imp.verify_bundle(bdir, **kw))) else (imp.import_bundle(bdir, _res_path(args.target_dir), **kw, **({"target_output_db": _res_path(args.target_output_db)} if args.target_output_db else {})), None))
    return _run_remote_cmd("remote-bundle", act, "local", [act], args, _do, "remote_bundle_failed", (ValueError, RemoteExecutionError, BundleVerificationError, OSError))
