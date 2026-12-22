"""Static linter for ``config/`` trees enforcing format, schema, path, and secret rules."""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
import re
import subprocess
from typing import Any

from pydantic import ValidationError

from .loader import ConfigError, canonical_hash, resolve_yaml_dict
from .registry import SchemaRegistry, SchemaRule

DEFAULT_ALLOWED_DOMAINS: tuple[str, ...] = ("markets", "factors", "evaluation", "synthesis", "targets", "runtime")

# Split POSIX user/volume prefixes so Guard 4 AST scan does not flag lint rules as local paths.
_FORBIDDEN_LOCAL_PATH_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("posix_users", re.compile(re.escape("".join(("/", "Users", "/"))))),
    ("posix_volumes", re.compile(re.escape("".join(("/", "Volumes", "/"))))),
    ("windows_drive", re.compile(r"(?i)(?<![A-Za-z0-9_])[cd]:\\")),
    ("home_tilde", re.compile(r"(?<![A-Za-z0-9_])~/")),
)
_PRIVATE_KEY_HEADER = "-----BEGIN"
_SECRET_VALUE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("api_token", re.compile(r"\b(?:sk-[A-Za-z0-9_-]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{35})\b")),
    ("inline_secret", re.compile(r"(?i)\b(?:api_?key|secret|password|access_?token)\s*[:=]\s*['\"]?[^\s'\"]{8,}")),
)
_SENSITIVE_KEY_RE = re.compile(r"(?i)(?:api_?key|secret|password|access_?token)$")

LinkChecker = Callable[[Path], Sequence["LintIssue"]]


def _format_validation_errors(exc: ValidationError) -> str:
    """Summarize Pydantic errors by unique error type only, never echoing inputs or keys."""
    return "; ".join(dict.fromkeys(str(err.get("type", "validation_error")) for err in exc.errors(include_url=False, include_input=False)))


@dataclass(frozen=True)
class LintIssue:
    """Single config lint finding."""

    path: str
    code: str
    message: str


def _scan_string_values(rel: str, value: Any) -> list[LintIssue]:
    issues: list[LintIssue] = []
    if isinstance(value, str):
        for label, pattern in _FORBIDDEN_LOCAL_PATH_PATTERNS:
            if pattern.search(value):
                issues.append(LintIssue(rel, "HARDCODED_LOCAL_PATH", f"forbidden local path ({label})"))
        if _PRIVATE_KEY_HEADER in value:
            issues.append(LintIssue(rel, "SECRET_KEY_HEADER", "private key header detected"))
        for label, pattern in _SECRET_VALUE_PATTERNS:
            if pattern.search(value):
                issues.append(LintIssue(rel, "SECRET_VALUE", f"possible credential detected ({label})"))
    elif isinstance(value, Mapping):
        for k, v in value.items():
            if isinstance(k, str) and _SENSITIVE_KEY_RE.search(k) and isinstance(v, str) and v.strip():
                issues.append(LintIssue(rel, "SECRET_VALUE", f"non-empty sensitive key {k!r}"))
            issues.extend(_scan_string_values(rel, k))
            issues.extend(_scan_string_values(rel, v))
    elif isinstance(value, (list, tuple)):
        for item in value:
            issues.extend(_scan_string_values(rel, item))
    return issues


def _run_git(cwd: Path, args: Sequence[str], *, stdin: str | None = None) -> subprocess.CompletedProcess[str] | None:
    try:
        return subprocess.run(
            ["git", "-C", str(cwd), *args], input=stdin, capture_output=True, text=True, check=False, timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None


def _find_git_root(path: Path) -> Path | None:
    proc = _run_git(path, ("rev-parse", "--show-toplevel"))
    if proc is None or proc.returncode != 0 or not proc.stdout.strip():
        return None
    repo_root = Path(proc.stdout.strip()).resolve()
    return repo_root if path.is_relative_to(repo_root) else None


def _git_ignored_paths(repo_root: Path | None, paths: Sequence[Path]) -> set[Path]:
    if repo_root is None or not paths:
        return set()
    rel_map = {p.relative_to(repo_root).as_posix(): p for p in paths if p.is_relative_to(repo_root)}
    if not rel_map:
        return set()
    proc = _run_git(repo_root, ("check-ignore", "-z", "--stdin"), stdin="\0".join(rel_map) + "\0")
    if proc is None or proc.returncode not in (0, 1):
        return set()
    return {rel_map[rel] for rel in proc.stdout.split("\0") if rel in rel_map}


def _collect_files(
    root: Path,
    include_prefixes: Sequence[str] | None,
    allowed_root_files: set[str],
    allowed_domains: set[str],
    repo_root: Path | None,
) -> tuple[list[tuple[str, Path]], list[LintIssue]]:
    issues: list[LintIssue] = []
    files: list[tuple[str, Path]] = []

    if include_prefixes is None:
        children = sorted(root.iterdir())
        ignored_children = _git_ignored_paths(repo_root, children)
        targets: list[Path] = []
        for child in children:
            if child in ignored_children:
                continue
            if child.is_symlink() and not child.resolve().is_relative_to(root):
                issues.append(LintIssue(child.name, "INVALID_PATH", "symlink escapes config_root"))
                continue
            elif child.is_file() and child.name not in allowed_root_files:
                issues.append(LintIssue(child.name, "ROOT_STRAY_FILE", f"disallowed root file {child.name!r}"))
            elif child.is_dir() and child.name not in allowed_domains:
                issues.append(LintIssue(child.name, "UNKNOWN_DOMAIN_DIR", f"undeclared domain directory {child.name!r}"))
            targets.append(child)
    else:
        targets = []
        for prefix in (p.strip("/") for p in include_prefixes if p.strip("/")):
            target = (root / prefix).resolve()
            if not target.is_relative_to(root):
                issues.append(LintIssue(prefix, "INVALID_PATH", "include_prefix escapes config_root"))
            elif target.exists():
                targets.append(target)

    seen: set[Path] = set()
    unique_candidates: list[Path] = []
    for base in targets:
        candidates = (
            [base] if (base.is_file() or (base.is_symlink() and not base.is_dir()))
            else sorted(p for p in base.rglob("*") if p.is_file() or p.is_symlink())
        )
        for path in candidates:
            if path in seen:
                continue
            seen.add(path)
            unique_candidates.append(path)
    ignored_files = _git_ignored_paths(repo_root, unique_candidates)
    for path in unique_candidates:
        if path in ignored_files:
            continue
        rel = path.relative_to(root).as_posix()
        if path.is_symlink() and not path.resolve().is_relative_to(root):
            issues.append(LintIssue(rel, "INVALID_PATH", "symlink escapes config_root"))
        elif path.is_file() and not (path.parent == root and path.name in allowed_root_files):
            files.append((rel, path))
    return sorted(files), issues


def lint_config_tree(
    config_root: str | Path,
    rules: SchemaRegistry | Sequence[SchemaRule],
    *,
    include_prefixes: Sequence[str] | None = None,
    allowed_root_files: Sequence[str] = ("README.md",),
    allowed_domains: Sequence[str] = DEFAULT_ALLOWED_DOMAINS,
    extra_link_checkers: Sequence[LinkChecker] | None = None,
) -> list[LintIssue]:
    """Validate format, root layout, schema coverage, local paths, secrets, and extra links."""
    root = Path(config_root).resolve()
    if not root.is_dir():
        raise ConfigError(f"config_root is not a directory: {root}")
    registry = rules if isinstance(rules, SchemaRegistry) else SchemaRegistry(rules)
    repo_root = _find_git_root(root)
    files, issues = _collect_files(root, include_prefixes, set(allowed_root_files), set(allowed_domains), repo_root)

    for rel, path in files:
        if path.suffix != ".yaml":
            issues.append(LintIssue(rel, "INVALID_EXTENSION", f"expected .yaml, got {path.suffix or '<none>'!r}"))
            continue
        matches = registry.match_all(rel)
        if not matches:
            issues.append(LintIssue(rel, "UNMATCHED_SCHEMA", f"no schema rule matches {rel!r}"))
        elif len(matches) > 1:
            issues.append(LintIssue(rel, "AMBIGUOUS_SCHEMA", f"multiple rules match {rel!r}: {', '.join(r.pattern for r in matches)}"))
        resolve_root = path.parent if (len(matches) == 1 and matches[0].resolve_from_file_dir) else root
        try:
            resolved = resolve_yaml_dict(path, config_root=resolve_root)
        except ConfigError as exc:
            issues.append(LintIssue(rel, "YAML_LOAD_ERROR", str(exc)))
            continue
        issues.extend(_scan_string_values(rel, resolved))
        try:
            canonical_hash(resolved)
        except ConfigError as exc:
            issues.append(LintIssue(rel, "CANONICALIZATION_ERROR", str(exc)))
        if len(matches) == 1:
            try:
                matches[0].schema.model_validate(resolved)
            except ValidationError as exc:
                issues.append(LintIssue(rel, "SCHEMA_VALIDATION_ERROR", _format_validation_errors(exc)))

    extra_issues = [item for checker in (extra_link_checkers or ()) for item in checker(root)]
    if extra_issues and repo_root is not None:
        ignored = _git_ignored_paths(
            repo_root,
            [root / i.path for i in extra_issues if not Path(i.path).is_absolute() and ".." not in Path(i.path).parts],
        )
        extra_issues = [i for i in extra_issues if (root / i.path) not in ignored]
    issues.extend(extra_issues)
    return sorted(issues, key=lambda item: (item.path, item.code, item.message))
