"""Content-addressed hashing, atomic IO, manifest verification, and source allowlist audit."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import hmac
import json
import os
from pathlib import Path
import stat
import tempfile
from typing import Any, Callable, Collection, Literal, TypeVar

from tools.remote.contracts import (
    ContractValidationError,
    ResultBundle,
    SecurityAuditError,
    SnapshotManifest,
    VALID_SNAPSHOT_MODES,
    validate_relative_path,
)

DEFAULT_ALLOWED_SOURCE_PREFIXES: tuple[str, ...] = (
    "backtest_and_analysis", "data_pipeline", "factor_mining", "factor_synthesis",
    "slots", "targets", "tools", "utils",
)
DEFAULT_ALLOWED_ROOT_FILES: frozenset[str] = frozenset({
    "pyproject.toml", "requirements.txt", "run_analysis_main.py", "run_factor_synthesis.py",
})
DEFAULT_ALLOWED_SOURCE_EXTENSIONS: frozenset[str] = frozenset({".py"})
DEFAULT_APPROVED_EXACT_PATHS: frozenset[str] = frozenset({
    "config/evaluation/defaults.yaml", "config/markets/_shared/calendar_overrides.yaml",
    "tools/remote/requirements-remote.lock", "tools/remote/colab_worker.ipynb", "tools/test_shards.json",
})
DEFAULT_APPROVED_JSON_PREFIXES: tuple[str, ...] = ("backtest_and_analysis/evaluation/calibration_data/",)
PRIVATE_ISOLATED_PREFIXES: frozenset[str] = frozenset({"config", "examples", "factors", "scripts"})
FORBIDDEN_SECURITY_DIRS: frozenset[str] = frozenset({".claude", ".codex", "state", "logs"})
FORBIDDEN_RUNTIME_DIRS: frozenset[str] = frozenset({
    ".agents", ".cursor", ".git", ".kiro", ".mypy_cache", ".planning", ".pytest_cache",
    ".ruff_cache", ".venv", "__pycache__", "node_modules", "reports", "results", "venv", "work",
})
_PRUNE_WALK_DIRS: frozenset[str] = frozenset({
    ".git", ".mypy_cache", ".pytest_cache", ".ruff_cache", ".venv", "__pycache__", "node_modules", "venv",
})
FORBIDDEN_SENSITIVE_EXTENSIONS: tuple[str, ...] = (
    ".duckdb.wal", ".duckdb", ".sqlite3", ".sqlite", ".wal", ".db",
    ".key", ".pem", ".p12", ".pfx", ".crt", ".cer", ".der", ".jks", ".keystore", ".kdbx",
)
FORBIDDEN_FILENAME_MARKERS: tuple[str, ...] = ("secret", "token", "credential", "password", "apikey", "api_key", "id_rsa")
DEFAULT_AUTHORIZED_EXTENSIONS: frozenset[str] = frozenset({".py", ".json", ".yaml", ".yml"})
DEFAULT_MAX_SOURCE_FILE_BYTES = 25 * 1024 * 1024
_ModelT = TypeVar("_ModelT", SnapshotManifest, ResultBundle)


def sha256_file(path: Path, *, chunk_size: int = 1024 * 1024) -> str:
    """Compute streaming SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json_bytes(obj: Any) -> bytes:
    """Serialize object to deterministic canonical UTF-8 JSON bytes."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def canonical_json_sha256(obj: Any) -> str:
    """Compute deterministic SHA-256 hex digest over canonical JSON serialization."""
    return hashlib.sha256(canonical_json_bytes(obj)).hexdigest()


def atomic_write_bytes(path: Path, data: bytes) -> Path:
    """Atomically write bytes via temp file + fsync + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return path


def atomic_write_text(path: Path, text: str, encoding: str = "utf-8") -> Path:
    """Atomically write UTF-8 text to disk."""
    return atomic_write_bytes(path, text.encode(encoding))


def atomic_write_json(path: Path, payload: Any, *, indent: int | None = 2) -> Path:
    """Atomically write JSON payload to disk."""
    text = json.dumps(payload, sort_keys=True, indent=indent, ensure_ascii=False, allow_nan=False) + "\n"
    return atomic_write_text(path, text)


def _hash_without_field(payload: dict[str, Any], field_name: str) -> str:
    copy = dict(payload)
    copy.pop(field_name, None)
    return canonical_json_sha256(copy)


def compute_manifest_content_sha256(manifest: SnapshotManifest) -> str:
    """Compute canonical content_sha256 over SnapshotManifest excluding content_sha256."""
    return _hash_without_field(manifest.to_dict(), "content_sha256")


def compute_bundle_sha256(bundle: ResultBundle) -> str:
    """Compute canonical bundle_sha256 over ResultBundle excluding bundle_sha256."""
    return _hash_without_field(bundle.to_dict(), "bundle_sha256")


def _verify_entries_on_disk(entries: tuple[Any, ...], root_dir: Path) -> None:
    root_resolved = root_dir.resolve()
    for entry in entries:
        rel = validate_relative_path(entry.relpath, error_cls=ContractValidationError)
        if (sym_reason := _check_symlink_chain(root_dir, rel)) is not None:
            raise ContractValidationError(f"Manifest entry symlink rejected ({sym_reason}): {rel}")
        candidate = root_dir / rel
        try:
            st = candidate.lstat()
        except OSError as exc:
            raise ContractValidationError(f"Manifest entry missing on disk: {rel}") from exc
        if not stat.S_ISREG(st.st_mode):
            raise ContractValidationError(f"Manifest entry must be a regular file: {rel}")
        resolved = candidate.resolve(strict=False)
        if not resolved.is_relative_to(root_resolved):
            raise ContractValidationError(f"Manifest entry escapes root: {rel}")
        if st.st_size != entry.size_bytes:
            raise ContractValidationError(f"Size mismatch for {rel}: expected {entry.size_bytes}, got {st.st_size}")
        actual_sha = sha256_file(resolved)
        if not hmac.compare_digest(actual_sha, entry.sha256):
            raise ContractValidationError(f"SHA-256 mismatch for {rel}: expected {entry.sha256}, got {actual_sha}")


def _read_verified_model(
    path: Path, cls: type[_ModelT], hash_attr: str, hash_fn: Callable[[_ModelT], str], entries_attr: str,
    *, verify_hash: bool, root_dir: Path | None,
) -> _ModelT:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ContractValidationError(f"Failed to read {cls.__name__} {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ContractValidationError(f"{cls.__name__} payload must be a JSON object")
    model = cls.from_dict(data)
    if verify_hash:
        actual = getattr(model, hash_attr)
        expected_model = hash_fn(model)
        if not hmac.compare_digest(actual, expected_model):
            raise ContractValidationError(f"{cls.__name__} {hash_attr} mismatch: expected {expected_model}, got {actual}")
        expected_raw = _hash_without_field(data, hash_attr)
        if not hmac.compare_digest(actual, expected_raw):
            raise ContractValidationError(f"{cls.__name__} raw input {hash_attr} mismatch")
    if root_dir is not None:
        _verify_entries_on_disk(getattr(model, entries_attr), root_dir)
    return model


def write_snapshot_manifest(path: Path, manifest: SnapshotManifest) -> Path:
    """Atomically persist a SnapshotManifest to JSON."""
    return atomic_write_json(path, manifest.to_dict())


def read_snapshot_manifest(path: Path, *, verify_hash: bool = True, root_dir: Path | None = None) -> SnapshotManifest:
    """Read and validate a SnapshotManifest, optionally verifying content_sha256 and file digests."""
    return _read_verified_model(
        path, SnapshotManifest, "content_sha256", compute_manifest_content_sha256, "files",
        verify_hash=verify_hash, root_dir=root_dir,
    )


def write_result_bundle(path: Path, bundle: ResultBundle) -> Path:
    """Atomically persist a ResultBundle to JSON."""
    return atomic_write_json(path, bundle.to_dict())


def read_result_bundle(path: Path, *, verify_hash: bool = True, root_dir: Path | None = None) -> ResultBundle:
    """Read and validate a ResultBundle, optionally verifying bundle_sha256, staging DB, and artifacts."""
    bundle = _read_verified_model(
        path, ResultBundle, "bundle_sha256", compute_bundle_sha256, "artifacts",
        verify_hash=verify_hash, root_dir=root_dir,
    )
    if root_dir is not None and bundle.staging_db_relpath is not None:
        _verify_entries_on_disk((next(a for a in bundle.artifacts if a.relpath == bundle.staging_db_relpath),), root_dir)
    return bundle


@dataclass(frozen=True)
class SourceRejection:
    """Rejected path entry recorded by source tree security audit."""

    relpath: str
    reason: str
    is_security_violation: bool


@dataclass(frozen=True)
class SourceAuditReport:
    """Result of auditing a source tree against remote allowlist and security rules."""

    mode: str
    root_dir: str
    allowed_files: tuple[str, ...]
    rejected_files: tuple[SourceRejection, ...]
    security_violations: tuple[SourceRejection, ...]
    total_allowed_bytes: int

    @property
    def ok(self) -> bool:
        return not self.security_violations and bool(self.allowed_files)


def _check_symlink_chain(root_dir: Path, relpath: str) -> str | None:
    root_resolved = root_dir.resolve()
    cur = root_dir
    for part in relpath.split("/"):
        cur = cur / part
        if cur.is_symlink():
            target = cur.resolve(strict=False)
            return "symlink_escapes_root" if not target.is_relative_to(root_resolved) else "forbidden_symlink"
    return None


def classify_source_path(
    relpath: str,
    *,
    root_dir: Path | None = None,
    mode: Literal["general", "private_bindings"] = "general",
    authorized_files: Collection[str] = (),
    allowed_prefixes: tuple[str, ...] = DEFAULT_ALLOWED_SOURCE_PREFIXES,
    allowed_root_files: frozenset[str] = DEFAULT_ALLOWED_ROOT_FILES,
    allowed_extensions: frozenset[str] = DEFAULT_ALLOWED_SOURCE_EXTENSIONS,
    max_file_bytes: int | None = DEFAULT_MAX_SOURCE_FILE_BYTES,
) -> tuple[bool, str | None, bool]:
    """Return (allowed, rejection_reason, is_security_violation) under fail-closed mode rules."""
    if mode not in VALID_SNAPSHOT_MODES:
        raise SecurityAuditError(f"Invalid source audit mode: {mode!r}")
    try:
        norm = validate_relative_path(relpath, error_cls=SecurityAuditError)
    except SecurityAuditError as exc:
        return False, f"unsafe_path:{exc}", True

    if root_dir is not None:
        if (sym_reason := _check_symlink_chain(root_dir, norm)) is not None:
            return False, sym_reason, True
        candidate = root_dir / norm
        try:
            st = candidate.lstat()
        except OSError:
            return False, "missing_source_file", True
        if not stat.S_ISREG(st.st_mode):
            return False, "non_regular_file", True
        if max_file_bytes is not None and st.st_size > max_file_bytes:
            return False, "file_too_large", True

    parts = norm.split("/")
    lower_parts = [p.lower() for p in parts]
    fname = lower_parts[-1]

    for part in lower_parts[:-1]:
        if part in FORBIDDEN_SECURITY_DIRS:
            return False, f"forbidden_directory:{part}", True
        if part in FORBIDDEN_RUNTIME_DIRS:
            return False, f"forbidden_runtime_directory:{part}", False
    if fname in FORBIDDEN_SECURITY_DIRS:
        return False, f"forbidden_directory:{fname}", True
    if fname == ".env" or fname.startswith(".env."):
        return False, "forbidden_env_file", True
    if any(fname.endswith(ext) for ext in FORBIDDEN_SENSITIVE_EXTENSIONS):
        return False, "forbidden_sensitive_or_db_extension", True
    if any(marker in fname for marker in FORBIDDEN_FILENAME_MARKERS):
        return False, "forbidden_sensitive_filename", True

    ext = Path(fname).suffix.lower()
    if norm in DEFAULT_APPROVED_EXACT_PATHS:
        return True, None, False
    auth_set = frozenset(authorized_files)
    if norm in auth_set:
        if mode == "general" and parts[0] in PRIVATE_ISOLATED_PREFIXES:
            return False, f"private_path_forbidden_in_general_mode:{parts[0]}", True
        if ext not in DEFAULT_AUTHORIZED_EXTENSIONS:
            return False, f"disallowed_authorized_extension:{ext or '<none>'}", True
        return True, None, False

    if len(parts) == 1:
        return (True, None, False) if norm in allowed_root_files else (False, "outside_source_allowlist", False)
    if parts[0] in PRIVATE_ISOLATED_PREFIXES:
        return False, f"private_path_requires_authorization:{parts[0]}", False
    if ext == ".json" and norm.startswith(DEFAULT_APPROVED_JSON_PREFIXES):
        return True, None, False
    if parts[0] not in allowed_prefixes:
        return False, "outside_source_allowlist", False
    if ext not in allowed_extensions:
        return False, f"disallowed_extension:{ext or '<none>'}", False
    return True, None, False


def is_allowed_source_path(relpath: str, *, root_dir: Path | None = None, **kwargs: Any) -> bool:
    """Return True only if relpath passes security checks and mode-scoped allowlist."""
    return classify_source_path(relpath, root_dir=root_dir, **kwargs)[0]


def audit_source_tree(
    root_dir: Path,
    *,
    mode: Literal["general", "private_bindings"] = "general",
    strict: bool = True,
    authorized_files: Collection[str] = (),
    **kwargs: Any,
) -> SourceAuditReport:
    """Fail-closed source tree walk rejecting symlinks, non-regular files, secrets, and private leaks."""
    if mode not in VALID_SNAPSHOT_MODES:
        raise SecurityAuditError(f"Invalid source audit mode: {mode!r}")
    root = Path(root_dir)
    if not root.is_dir():
        raise SecurityAuditError(f"Source root is not a directory: {root}")
    allowed: list[str] = []
    rejected: list[SourceRejection] = []
    total_bytes = 0
    root_resolved = root.resolve()

    for dirpath, dirnames, filenames in os.walk(root, topdown=True, followlinks=False):
        rel_dir = Path(dirpath).relative_to(root).as_posix()
        prefix = "" if rel_dir == "." else f"{rel_dir}/"
        kept_dirs: list[str] = []
        for dname in sorted(dirnames):
            rel = f"{prefix}{dname}"
            dpath = Path(dirpath) / dname
            if dpath.is_symlink():
                reason = "symlink_escapes_root" if not dpath.resolve(strict=False).is_relative_to(root_resolved) else "forbidden_symlink"
                rejected.append(SourceRejection(relpath=rel, reason=reason, is_security_violation=True))
                continue
            if dname.lower() in _PRUNE_WALK_DIRS:
                rejected.append(SourceRejection(relpath=rel, reason=f"forbidden_runtime_directory:{dname.lower()}", is_security_violation=False))
                continue
            kept_dirs.append(dname)
        dirnames[:] = kept_dirs

        for fname in sorted(filenames):
            rel = f"{prefix}{fname}"
            ok, reason, is_sec = classify_source_path(
                rel, root_dir=root, mode=mode, authorized_files=authorized_files, **kwargs
            )
            if ok:
                allowed.append(rel)
                total_bytes += (root / rel).stat().st_size
            else:
                rejected.append(SourceRejection(relpath=rel, reason=reason or "rejected", is_security_violation=is_sec))

    sec_violations = tuple(r for r in rejected if r.is_security_violation)
    report = SourceAuditReport(
        mode=mode, root_dir=str(root), allowed_files=tuple(allowed), rejected_files=tuple(rejected),
        security_violations=sec_violations, total_allowed_bytes=total_bytes,
    )
    if strict and sec_violations:
        details = "; ".join(f"{item.relpath} ({item.reason})" for item in sec_violations)
        raise SecurityAuditError(f"Source security audit rejected {len(sec_violations)} path(s): {details}")
    if strict and not allowed:
        raise SecurityAuditError("Source security audit failed closed: no allowed source files found")
    return report
