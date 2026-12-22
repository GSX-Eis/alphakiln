"""Allowlist-audited deterministic source packer and remote job bundler."""
from __future__ import annotations

import argparse
from dataclasses import replace
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import tarfile
from typing import Any, Collection, Literal, Mapping, Sequence

from tools.remote.backend import ensure_remote_enabled
from tools.remote.contracts import JobSpec, RemoteDisabledError, SecurityAuditError, VALID_SNAPSHOT_MODES, validate_relative_path
from tools.remote.manifest import (
    FORBIDDEN_RUNTIME_DIRS, FORBIDDEN_SECURITY_DIRS, SourceAuditReport, SourceRejection,
    _PRUNE_WALK_DIRS, _check_symlink_chain, atomic_write_bytes, atomic_write_json,
    audit_source_tree, classify_source_path,
)

DEFAULT_ARCHIVE_NAME, DEFAULT_JOB_FILE, _FIXED_MTIME = "source.tar.gz", "job.json", 0
DEFAULT_RUNTIME_INCLUDE_PATHS: tuple[str, ...] = (
    "backtest_and_analysis", "config/evaluation/defaults.yaml", "config/markets/_shared/calendar_overrides.yaml",
    "data_pipeline", "factor_synthesis", "slots", "targets", "tools", "utils",
    "pyproject.toml", "requirements.txt", "run_analysis_main.py", "run_factor_synthesis.py",
)


def resolve_runtime_include_paths(source_root: Path) -> tuple[str, ...]:
    """Return existing first-phase runtime allowlist paths under source_root."""
    root = Path(source_root)
    if not root.is_dir():
        raise SecurityAuditError(f"Source root is not a directory: {root}")
    return tuple(rel for rel in DEFAULT_RUNTIME_INCLUDE_PATHS if (root / rel).exists())


def _audit_scoped_include_paths(
    root: Path, include_paths: Sequence[str], *, mode: Literal["general", "private_bindings"], authorized_files: Collection[str],
) -> SourceAuditReport:
    if mode not in VALID_SNAPSHOT_MODES:
        raise SecurityAuditError(f"Invalid source audit mode: {mode!r}")
    if not root.is_dir():
        raise SecurityAuditError(f"Source root is not a directory: {root}")

    root_resolved = root.resolve()
    allowed_set: set[str] = set()
    rejected_map: dict[str, SourceRejection] = {}
    total_bytes = 0

    def _reject(rel: str, reason: str, is_sec: bool) -> None:
        prev = rejected_map.get(rel)
        if prev is None or (is_sec and not prev.is_security_violation):
            rejected_map[rel] = SourceRejection(relpath=rel, reason=reason, is_security_violation=is_sec)

    def _classify(rel: str) -> None:
        nonlocal total_bytes
        if rel in allowed_set:
            return
        ok, reason, is_sec = classify_source_path(rel, root_dir=root, mode=mode, authorized_files=authorized_files)
        if ok:
            allowed_set.add(rel)
            total_bytes += (root / rel).stat().st_size
        else:
            _reject(rel, reason or "rejected", is_sec)

    if not include_paths:
        _reject("", "empty_include_paths", True)

    for raw_entry in include_paths:
        try:
            norm = validate_relative_path(raw_entry, error_cls=SecurityAuditError)
        except SecurityAuditError as exc:
            _reject(str(raw_entry), f"unsafe_path:{exc}", True); continue
        lower_parts = [p.lower() for p in norm.split("/")]
        if any(p in FORBIDDEN_SECURITY_DIRS for p in lower_parts):
            _reject(norm, f"forbidden_directory:{norm}", True); continue
        if any(p in FORBIDDEN_RUNTIME_DIRS for p in lower_parts):
            _reject(norm, f"forbidden_runtime_directory:{norm}", False); continue
        if (sym_reason := _check_symlink_chain(root, norm)) is not None:
            _reject(norm, sym_reason, True); continue
        target = root / norm
        if not target.exists():
            _reject(norm, f"missing_include_path:{norm}", True); continue
        if target.is_file():
            _classify(norm); continue
        if not target.is_dir():
            _reject(norm, "non_regular_file", True); continue
        for dirpath, dirnames, filenames in os.walk(target, topdown=True, followlinks=False):
            rel_dir = Path(dirpath).relative_to(root).as_posix()
            prefix = "" if rel_dir == "." else f"{rel_dir}/"
            kept_dirs: list[str] = []
            for dname in sorted(dirnames):
                rel, dpath = f"{prefix}{dname}", Path(dirpath) / dname
                if dpath.is_symlink():
                    _reject(rel, "symlink_escapes_root" if not dpath.resolve(strict=False).is_relative_to(root_resolved) else "forbidden_symlink", True)
                elif dname.lower() in _PRUNE_WALK_DIRS:
                    _reject(rel, f"forbidden_runtime_directory:{dname.lower()}", False)
                else:
                    kept_dirs.append(dname)
            dirnames[:] = kept_dirs
            for fname in sorted(filenames):
                _classify(f"{prefix}{fname}")

    allowed = tuple(sorted(allowed_set))
    rejected = tuple(rejected_map[k] for k in sorted(rejected_map))
    sec_violations = tuple(r for r in rejected if r.is_security_violation)
    return SourceAuditReport(
        mode=mode, root_dir=str(root), allowed_files=allowed, rejected_files=rejected,
        security_violations=sec_violations, total_allowed_bytes=total_bytes,
    )


def _build_deterministic_tar_gz(
    root_dir: Path, relpaths: Sequence[str], *, preloaded: Mapping[str, bytes] | None = None,
) -> bytes:
    """Create a reproducible gzipped tarball with fixed metadata and sorted members."""
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", mtime=_FIXED_MTIME, compresslevel=6) as gz_fh:
        with tarfile.open(fileobj=gz_fh, mode="w", format=tarfile.PAX_FORMAT) as tar:
            for rel in sorted(relpaths):
                norm = validate_relative_path(rel, error_cls=SecurityAuditError)
                if preloaded is not None and norm in preloaded:
                    data = preloaded[norm]
                    mode = 0o644
                else:
                    src = root_dir / norm
                    data = src.read_bytes()
                    mode = 0o755 if (src.stat().st_mode & 0o111) else 0o644
                info = tarfile.TarInfo(name=norm)
                info.size, info.mtime, info.uid, info.gid = len(data), _FIXED_MTIME, 0, 0
                info.uname = info.gname = "root"
                info.type = tarfile.REGTYPE
                info.mode = mode
                tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def _validate_approved_config_bytes(rel: str, raw_bytes: bytes) -> None:
    """Validate an approved config YAML snapshot strictly from its in-memory bytes."""
    from pydantic import ValidationError
    from utils.config import ConfigError, SchemaRegistry, canonical_hash
    from utils.config.lint import _format_validation_errors, _scan_string_values
    from utils.config.loader import load_yaml_text
    from utils.config.schemas import ALL_SCHEMA_RULES

    config_rel = rel.removeprefix("config/")
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        raise SecurityAuditError(f"Approved config asset failed validation: {config_rel} (INVALID_UTF8)") from None
    try:
        parsed = load_yaml_text(text)
    except ConfigError as exc:
        raise SecurityAuditError(f"Approved config asset failed validation: {config_rel} (YAML_LOAD_ERROR: {exc})") from None
    if "extends" in parsed:
        raise SecurityAuditError(f"Approved config asset failed validation: {config_rel} (EXTENDS_FORBIDDEN)")
    matches = SchemaRegistry(ALL_SCHEMA_RULES).match_all(config_rel)
    if not matches:
        raise SecurityAuditError(f"Approved config asset failed validation: {config_rel} (UNMATCHED_SCHEMA)")
    if len(matches) > 1:
        raise SecurityAuditError(f"Approved config asset failed validation: {config_rel} (AMBIGUOUS_SCHEMA)")
    try:
        canonical_hash(parsed)
    except ConfigError as exc:
        raise SecurityAuditError(f"Approved config asset failed validation: {config_rel} (CANONICALIZATION_ERROR: {exc})") from None
    issues = [*_scan_string_values(config_rel, text), *_scan_string_values(config_rel, parsed)]
    if issues:
        details = "; ".join(f"{i.path} ({i.code})" for i in issues)
        raise SecurityAuditError(f"Approved config asset failed validation: {details}")
    try:
        matches[0].schema.model_validate(parsed)
    except ValidationError as exc:
        raise SecurityAuditError(
            f"Approved config asset failed validation: {config_rel} (SCHEMA_VALIDATION_ERROR: {_format_validation_errors(exc)})"
        ) from None


def _load_and_validate_approved_config_assets(root: Path, allowed_files: Sequence[str]) -> dict[str, bytes]:
    """Read each approved exact YAML config asset once, validate it in memory, and return its bytes."""
    from tools.remote.manifest import DEFAULT_APPROVED_EXACT_PATHS

    preloaded: dict[str, bytes] = {}
    for rel in sorted(allowed_files):
        if not (rel in DEFAULT_APPROVED_EXACT_PATHS and rel.startswith("config/") and rel.endswith(".yaml")):
            continue
        try:
            raw_bytes = (root / rel).read_bytes()
        except OSError as exc:
            raise SecurityAuditError(f"Approved config asset unreadable: {rel} ({type(exc).__name__})") from None
        _validate_approved_config_bytes(rel, raw_bytes)
        preloaded[rel] = raw_bytes
    return preloaded


def pack_source_archive(
    source_root: Path, archive_path: Path | None = None, *, mode: Literal["general", "private_bindings"] = "general",
    authorized_files: Collection[str] = (), include_paths: Sequence[str] | None = None, dry_run: bool = False,
) -> tuple[str | None, SourceAuditReport, bytes]:
    """Audit source_root (or include_paths) and build deterministic source.tar.gz bytes."""
    ensure_remote_enabled()
    root = Path(source_root)
    report = (
        audit_source_tree(root, mode=mode, strict=False, authorized_files=authorized_files)
        if include_paths is None
        else _audit_scoped_include_paths(root, include_paths, mode=mode, authorized_files=authorized_files)
    )
    if report.security_violations or not report.allowed_files:
        if dry_run:
            return None, report, b""
        if report.security_violations:
            details = "; ".join(f"{i.relpath} ({i.reason})" for i in report.security_violations)
            raise SecurityAuditError(f"Source security audit rejected {len(report.security_violations)} path(s): {details}")
        raise SecurityAuditError("Source security audit failed closed: no allowed source files found")
    preloaded = _load_and_validate_approved_config_assets(root, report.allowed_files)
    archive_bytes = _build_deterministic_tar_gz(root, report.allowed_files, preloaded=preloaded)
    source_hash = hashlib.sha256(archive_bytes).hexdigest()
    if not dry_run and archive_path is not None:
        atomic_write_bytes(Path(archive_path), archive_bytes)
    return source_hash, report, archive_bytes


def pack_job(
    spec: JobSpec, source_root: Path, output_dir: Path, *, dry_run: bool = False,
    mode: Literal["general", "private_bindings"] = "general", authorized_files: Collection[str] = (),
    include_paths: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Audit source_root, produce deterministic source.tar.gz, and write job.json (unless dry_run)."""
    ensure_remote_enabled()
    out_dir = Path(output_dir)
    archive_path, job_json_path = out_dir / DEFAULT_ARCHIVE_NAME, out_dir / DEFAULT_JOB_FILE
    source_hash, report, archive_bytes = pack_source_archive(
        Path(source_root), archive_path=archive_path, mode=mode,
        authorized_files=authorized_files, include_paths=include_paths, dry_run=dry_run,
    )
    ok = source_hash is not None
    effective_spec = replace(spec, source_hash=source_hash) if ok else None
    if not dry_run and effective_spec is not None:
        atomic_write_json(job_json_path, effective_spec.to_dict())
    return {
        "ok": ok, "dry_run": dry_run, "mode": report.mode, "file_count": len(report.allowed_files),
        "total_bytes": report.total_allowed_bytes, "archive_bytes": len(archive_bytes), "source_hash": source_hash,
        "allowed_files": list(report.allowed_files),
        "rejected_files": [{"relpath": r.relpath, "reason": r.reason, "is_security_violation": r.is_security_violation} for r in report.rejected_files],
        "security_violations": [{"relpath": r.relpath, "reason": r.reason} for r in report.security_violations],
        "job_id": spec.job_id,
        "archive_path": None if dry_run else str(archive_path),
        "job_json_path": None if dry_run else str(job_json_path),
        "job_spec": effective_spec.to_dict() if effective_spec is not None else None,
    }


class AllowlistJobPacker:
    """JobPacker protocol implementation delegating to allowlist-audited pack_job."""

    def __init__(
        self, *, mode: Literal["general", "private_bindings"] = "general",
        authorized_files: Collection[str] = (), include_paths: Sequence[str] | None = None,
    ) -> None:
        self.mode, self.authorized_files = mode, tuple(authorized_files)
        self.include_paths = tuple(include_paths) if include_paths is not None else None

    def pack_job(self, spec: JobSpec, source_root: Path, output_dir: Path, *, dry_run: bool = False, **kwargs: Any) -> dict[str, Any]:
        return pack_job(
            spec, source_root, output_dir, dry_run=dry_run,
            mode=kwargs.pop("mode", self.mode),
            authorized_files=kwargs.pop("authorized_files", self.authorized_files),
            include_paths=kwargs.pop("include_paths", self.include_paths), **kwargs,
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Allowlist-audited remote source packer.")
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--job-id", default="dry-run-job")
    parser.add_argument("--command", default="single-factor-analysis")
    parser.add_argument("--mode", choices=("general", "private_bindings"), default="general")
    parser.add_argument("--authorized-file", action="append", default=[])
    parser.add_argument("--include", dest="include_paths", action="append", default=None)
    parser.add_argument("--runtime-scope", action="store_true")
    parser.add_argument("--start", default="2024-01-01")
    parser.add_argument("--feature-end", default="2024-06-30")
    parser.add_argument("--label-end", default="2024-07-15")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        ensure_remote_enabled()
    except RemoteDisabledError as exc:
        print(json.dumps({"ok": False, "code": exc.code, "error": str(exc)}, sort_keys=True, ensure_ascii=False))
        return 2
    include_paths = args.include_paths if args.include_paths is not None else (resolve_runtime_include_paths(args.source_root) if args.runtime_scope else None)
    spec = JobSpec(
        job_id=args.job_id, command=args.command, argv=(), executor="colab", source_hash="pending",
        binding_hash=None, profile_hash=None, output_context={},
        date_window={"start": args.start, "feature_end": args.feature_end, "label_end": args.label_end},
        created_at="1970-01-01T00:00:00+00:00",
    )
    try:
        summary = pack_job(
            spec, args.source_root, args.output_dir, dry_run=args.dry_run, mode=args.mode,
            authorized_files=args.authorized_file, include_paths=include_paths,
        )
    except SecurityAuditError as exc:
        print(json.dumps({"ok": False, "code": "security_audit_failed", "error": str(exc)}, sort_keys=True, ensure_ascii=False))
        return 2
    print(json.dumps(summary, sort_keys=True, ensure_ascii=False, indent=2))
    return 0 if summary["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
