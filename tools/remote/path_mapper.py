"""Reversible local <-> remote placeholder path mapping with traversal and symlink guards."""
from __future__ import annotations

from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Sequence

from tools.remote.contracts import PathMappingError, validate_relative_path

PLACEHOLDER_SNAPSHOT = "@snapshot"
PLACEHOLDER_WORKSPACE = "@workspace"
PLACEHOLDER_OUTPUT = "@output"
_PLACEHOLDERS: tuple[str, ...] = (PLACEHOLDER_SNAPSHOT, PLACEHOLDER_WORKSPACE, PLACEHOLDER_OUTPUT)

DEFAULT_PATH_FLAGS: frozenset[str] = frozenset({
    "--artifact-dir", "--bars", "--bars-csv", "--bundle-dir", "--config",
    "--database-path", "--db", "--diagnostics-report", "--factor-file", "--factor-path",
    "--factor-values-store", "--factors-csv", "--input", "--json-out", "--manifest",
    "--out", "--output", "--output-dir", "--output-root", "--profile",
    "--result-file", "--results-db", "--return-series-output-dir", "--slot-config",
    "--slot-db", "--strategy-config", "--target-config", "--task-root",
})


def _has_traversal_segments(raw: str) -> bool:
    return "\x00" in raw or "\\" in raw or ".." in raw.split("/")


def _has_placeholder_prefix(value: str) -> bool:
    return any(value == p or value.startswith(f"{p}/") for p in _PLACEHOLDERS)


def _assert_no_symlink_escape(root_resolved: Path, candidate_rel: Path) -> None:
    """Reject symlinks along candidate_rel under root_resolved that escape root_resolved."""
    cur = root_resolved
    for part in candidate_rel.parts:
        cur = cur / part
        if cur.is_symlink():
            target = cur.resolve(strict=False)
            if not target.is_relative_to(root_resolved):
                raise PathMappingError(f"Symlink escapes mapped root {root_resolved}: {cur} -> {target}")


@dataclass(frozen=True)
class RemotePathMapper:
    """Bidirectional mapper between local filesystem paths and @snapshot/@workspace/@output placeholders."""

    workspace_root: Path
    snapshot_root: Path | None = None
    output_root: Path | None = None
    _raw_roots: tuple[tuple[str, Path, Path], ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        raw_ws = Path(self.workspace_root)
        raw_snap = Path(self.snapshot_root) if self.snapshot_root is not None else None
        raw_out = Path(self.output_root) if self.output_root is not None else None
        res_ws = raw_ws.resolve()
        res_snap = raw_snap.resolve() if raw_snap is not None else None
        res_out = raw_out.resolve() if raw_out is not None else None

        object.__setattr__(self, "workspace_root", res_ws)
        object.__setattr__(self, "snapshot_root", res_snap)
        object.__setattr__(self, "output_root", res_out)

        entries: list[tuple[str, Path, Path]] = []
        if raw_snap is not None and res_snap is not None:
            entries.append((PLACEHOLDER_SNAPSHOT, raw_snap, res_snap))
        if raw_out is not None and res_out is not None:
            entries.append((PLACEHOLDER_OUTPUT, raw_out, res_out))
        entries.append((PLACEHOLDER_WORKSPACE, raw_ws, res_ws))
        # Longest root first so nested output/snapshot roots win deterministically over workspace_root.
        entries.sort(key=lambda item: len(item[2].parts), reverse=True)
        object.__setattr__(self, "_raw_roots", tuple(entries))

    def _root_for_placeholder(self, prefix: str) -> Path:
        mapping = {
            PLACEHOLDER_SNAPSHOT: self.snapshot_root,
            PLACEHOLDER_WORKSPACE: self.workspace_root,
            PLACEHOLDER_OUTPUT: self.output_root,
        }
        if prefix not in mapping:
            raise PathMappingError(f"Unknown remote placeholder prefix: {prefix!r}")
        root = mapping[prefix]
        if root is None:
            raise PathMappingError(f"Remote placeholder {prefix} has no configured local root")
        return root

    def to_remote(self, local_path: str | Path) -> str:
        """Map a local path inside a configured root to @placeholder[/relpath]."""
        raw = str(local_path)
        if not raw or not raw.strip():
            raise PathMappingError("Local path must be non-empty")
        if _has_traversal_segments(raw):
            raise PathMappingError(f"Invalid or traversal local path: {raw!r}")

        p = Path(raw)
        if p.is_absolute():
            origin: tuple[Path, Path] | None = None
            for _, raw_root, res_root in self._raw_roots:
                for candidate_root in (res_root, raw_root):
                    if p.is_relative_to(candidate_root):
                        origin = (res_root, p.relative_to(candidate_root))
                        break
                if origin is not None:
                    break
            if origin is None:
                raise PathMappingError(f"Path escapes all configured mapping roots: {raw!r}")
            _assert_no_symlink_escape(origin[0], origin[1])
            resolved = (origin[0] / origin[1]).resolve(strict=False)
        else:
            _assert_no_symlink_escape(self.workspace_root, p)
            resolved = (self.workspace_root / p).resolve(strict=False)

        for prefix, _, res_root in self._raw_roots:
            if resolved.is_relative_to(res_root):
                rel = resolved.relative_to(res_root)
                return prefix if rel == Path(".") else f"{prefix}/{rel.as_posix()}"
        raise PathMappingError(f"Path escapes all configured mapping roots: {raw!r}")

    def to_local(self, remote_path: str) -> Path:
        """Map a @placeholder[/relpath] token back to a verified local Path."""
        if not isinstance(remote_path, str) or not remote_path.strip():
            raise PathMappingError("Remote path must be a non-empty string")
        if "\x00" in remote_path or "\\" in remote_path:
            raise PathMappingError(f"Invalid characters in remote path: {remote_path!r}")
        if "/" in remote_path:
            prefix, raw_rel = remote_path.split("/", 1)
            rel = validate_relative_path(raw_rel, error_cls=PathMappingError)
        else:
            prefix, rel = remote_path, ""

        root = self._root_for_placeholder(prefix)
        candidate = root / rel if rel else root
        if rel:
            _assert_no_symlink_escape(root, Path(rel))
        resolved = candidate.resolve(strict=False)
        if not resolved.is_relative_to(root):
            raise PathMappingError(f"Resolved path escapes root {root}: {remote_path!r}")
        return candidate

    def _to_remote_path_value(self, value: str) -> str:
        if _has_placeholder_prefix(value):
            self.to_local(value)
            return value
        return self.to_remote(value)

    def _to_local_value(self, value: str, *, is_path_flag: bool = False) -> str:
        if _has_placeholder_prefix(value):
            return str(self.to_local(value))
        if is_path_flag and value and _has_traversal_segments(value):
            raise PathMappingError(f"Traversal segments rejected in path argument: {value!r}")
        return value

    def rewrite_argv(
        self,
        argv: Sequence[str],
        *,
        direction: Literal["to_remote", "to_local"] = "to_remote",
        path_flags: AbstractSet[str] | Sequence[str] = DEFAULT_PATH_FLAGS,
    ) -> list[str]:
        """Deterministically rewrite declared path_flags and placeholders without filesystem guessing."""
        flag_set = frozenset(path_flags)
        out: list[str] = []
        after_double_dash = False
        i = 0
        while i < len(argv):
            token = argv[i]
            if "\x00" in token:
                raise PathMappingError("CLI argument contains NUL byte")
            if not after_double_dash and token == "--":
                out.append(token)
                after_double_dash = True
                i += 1
                continue
            if not after_double_dash and token.startswith("--") and "=" in token:
                flag, val = token.split("=", 1)
                if direction == "to_remote":
                    if flag in flag_set and val:
                        out.append(f"{flag}={self._to_remote_path_value(val)}")
                    else:
                        if _has_placeholder_prefix(val):
                            self.to_local(val)
                        out.append(token)
                else:
                    out.append(f"{flag}={self._to_local_value(val, is_path_flag=flag in flag_set)}")
                i += 1
                continue
            if not after_double_dash and token in flag_set:
                out.append(token)
                if i + 1 < len(argv):
                    next_tok = argv[i + 1]
                    if "\x00" in next_tok:
                        raise PathMappingError("CLI argument contains NUL byte")
                    if not next_tok.startswith("-"):
                        if direction == "to_remote":
                            out.append(self._to_remote_path_value(next_tok) if next_tok else next_tok)
                        else:
                            out.append(self._to_local_value(next_tok, is_path_flag=True))
                        i += 2
                        continue
                i += 1
                continue

            if direction == "to_remote":
                if _has_placeholder_prefix(token):
                    self.to_local(token)
                out.append(token)
            else:
                out.append(self._to_local_value(token))
            i += 1
        return out
