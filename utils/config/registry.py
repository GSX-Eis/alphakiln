"""Pydantic v2 base model and POSIX-glob schema registry for ``config/``."""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import PurePosixPath
import re

from pydantic import BaseModel, ConfigDict

from .loader import ConfigError


class ConfigBaseModel(BaseModel):
    """Strict, immutable base schema for all YAML configs under ``config/``."""

    model_config = ConfigDict(extra="forbid", frozen=True)


def _compile_posix_glob(pattern: str) -> re.Pattern[str]:
    """Compile a POSIX glob where ``*`` stays in one segment and ``**`` crosses ``/``."""
    parts, i, n = ["^"], 0, len(pattern)
    while i < n:
        if pattern.startswith("**/", i):
            parts.append("(?:.*/)?")
            i += 3
        elif pattern.startswith("**", i):
            parts.append(".*")
            i += 2
        elif pattern[i] == "*":
            parts.append("[^/]*")
            i += 1
        elif pattern[i] == "?":
            parts.append("[^/]")
            i += 1
        elif pattern[i] == "[":
            j = i + 1
            if j < n and pattern[j] in ("!", "^"):
                j += 1
            if j < n and pattern[j] == "]":
                j += 1
            while j < n and pattern[j] != "]":
                j += 1
            if j >= n:
                parts.append(r"\[")
                i += 1
            else:
                chars = pattern[i + 1 : j].replace("\\", "\\\\")
                if chars.startswith(("!", "^")):
                    body = chars[1:]
                    parts.append(f"(?!/)[^{body}]" if body else "[^/]")
                else:
                    parts.append(f"(?!/)[{chars}]")
                i = j + 1
        else:
            parts.append(re.escape(pattern[i]))
            i += 1
    parts.append("$")
    try:
        return re.compile("".join(parts))
    except re.error as exc:
        raise ConfigError(f"invalid glob pattern {pattern!r}: {exc}") from exc


@dataclass(frozen=True)
class SchemaRule:
    """Binds a POSIX glob relative to ``config/`` to a Pydantic v2 schema class."""

    pattern: str
    schema: type[BaseModel]
    domain: str
    description: str = ""
    resolve_from_file_dir: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.pattern, str) or not self.pattern.strip():
            raise ConfigError(f"SchemaRule.pattern must be non-empty, got {self.pattern!r}")
        if self.pattern.startswith("/") or "\\" in self.pattern or ".." in PurePosixPath(self.pattern).parts:
            raise ConfigError(f"SchemaRule.pattern must be safe relative POSIX path: {self.pattern!r}")
        if not isinstance(self.domain, str) or not self.domain.strip():
            raise ConfigError(f"SchemaRule.domain must be non-empty, got {self.domain!r}")
        if not (isinstance(self.schema, type) and issubclass(self.schema, BaseModel)):
            raise ConfigError(f"SchemaRule.schema must be a BaseModel subclass, got {self.schema!r}")


class SchemaRegistry:
    """Registry mapping relative POSIX config paths to exactly one ``SchemaRule``."""

    def __init__(self, rules: Iterable[SchemaRule] = ()) -> None:
        self._rules: list[tuple[SchemaRule, re.Pattern[str]]] = []
        self._patterns: set[str] = set()
        for rule in rules:
            self.register(rule)

    def register(self, rule: SchemaRule) -> None:
        if rule.pattern in self._patterns:
            raise ConfigError(f"duplicate schema rule pattern: {rule.pattern!r}")
        compiled = _compile_posix_glob(rule.pattern)
        self._patterns.add(rule.pattern)
        self._rules.append((rule, compiled))

    @property
    def rules(self) -> tuple[SchemaRule, ...]:
        return tuple(rule for rule, _ in self._rules)

    def match_all(self, rel_posix_path: str) -> list[SchemaRule]:
        return [rule for rule, regex in self._rules if regex.match(rel_posix_path)]

    def match(self, rel_posix_path: str) -> SchemaRule:
        matches = self.match_all(rel_posix_path)
        if not matches:
            raise ConfigError(f"no schema rule matches config path {rel_posix_path!r}")
        if len(matches) > 1:
            raise ConfigError(f"ambiguous schema rules for {rel_posix_path!r}: {', '.join(r.pattern for r in matches)}")
        return matches[0]
