"""Declarative upstream pool discovery and longest-suffix resolution for AlphaKiln."""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from functools import lru_cache
import json
from pathlib import Path
from typing import Any

from utils.config import ConfigError, resolve_yaml_dict

SYNTHESIS_BENCHMARK_POOL_ID = "__synthesis_benchmark__"
SYNTHESIS_BENCHMARK_LABEL = "Synthesis & Benchmark"
BAR_EVALUATION_POOL_ID = "bar_evaluation"
BAR_EVALUATION_LABEL = "Bar Evaluation"
RESERVED_POOL_TAGS: frozenset[str] = frozenset({"synthesis", "unknown", "static"})
_DEFAULT_CONFIG_DIR = Path(__file__).resolve().parents[2] / "config"


def _collect_config_pools(obj: Any, out: set[str]) -> None:
    if isinstance(obj, Mapping):
        if isinstance((dp := obj.get("dynamic_pools")), Mapping):
            out.update(c for k in dp if isinstance(k, str) and (c := k.strip()))
        for holder in (obj, obj.get("stock_pool")):
            if isinstance(holder, Mapping) and isinstance((pn := holder.get("pool_name")), str) and (c := pn.strip()):
                out.add(c)
        for val in obj.values():
            if isinstance(val, (Mapping, list)):
                _collect_config_pools(val, out)
    elif isinstance(obj, list):
        for item in obj:
            if isinstance(item, (Mapping, list)):
                _collect_config_pools(item, out)


@lru_cache(maxsize=8)
def _load_config_pool_names_cached(resolved_dir: Path) -> frozenset[str]:
    if not resolved_dir.is_dir():
        return frozenset()
    pools: set[str] = set()
    for path in sorted(resolved_dir.rglob("*")):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        if suffix in {".yaml", ".yml"}:
            try:
                _collect_config_pools(resolve_yaml_dict(path, config_root=resolved_dir), pools)
            except ConfigError:
                continue
        elif suffix in {".json", ".template"} or path.name.endswith(".template"):
            try:
                _collect_config_pools(json.loads(path.read_text(encoding="utf-8")), pools)
            except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                continue
    return frozenset(pools)


def load_config_pool_names(config_dir: Path | str | None = None) -> frozenset[str]:
    """Read-only scan of upstream config YAML/JSON/.template files for declared pool names."""
    return _load_config_pool_names_cached((Path(config_dir) if config_dir is not None else _DEFAULT_CONFIG_DIR).expanduser().resolve())


def load_db_pool_names(conn: Any, tables: set[str] | None = None) -> frozenset[str]:
    """Read declared pool names from `monthly_pool_results.pool_type` when available."""
    existing = tables if tables is not None else {row[0] for row in conn.execute("SHOW TABLES").fetchall()}
    if "monthly_pool_results" not in existing or "pool_type" not in {r[1] for r in conn.execute("PRAGMA table_info('monthly_pool_results')").fetchall()}:
        return frozenset()
    rows = conn.execute("SELECT DISTINCT pool_type FROM monthly_pool_results WHERE pool_type IS NOT NULL").fetchall()
    return frozenset(c for (raw,) in rows if isinstance(raw, str) and (c := raw.strip()) and c not in RESERVED_POOL_TAGS)


def discover_known_pools(
    conn: Any | None = None, *, tables: set[str] | None = None, known_pools: Iterable[str] | None = None, config_dir: Path | str | None = None,
) -> tuple[str, ...]:
    """Return known pool names sorted by longest-suffix precedence `(-len(pool), pool)`."""
    raw = ({p.strip() for p in known_pools if isinstance(p, str) and p.strip()} if known_pools is not None
           else set(load_config_pool_names(config_dir)) | (load_db_pool_names(conn, tables) if conn is not None else set()))
    return tuple(sorted(raw, key=lambda p: (-len(p), p)))


def pool_label(pool_id: str) -> str:
    """Return human-facing pool label for a pool identifier."""
    return {SYNTHESIS_BENCHMARK_POOL_ID: SYNTHESIS_BENCHMARK_LABEL, BAR_EVALUATION_POOL_ID: BAR_EVALUATION_LABEL}.get(pool_id, pool_id)


def resolve_factor_pool(factor_name: str, known_pools: Iterable[str]) -> tuple[str, str]:
    """Resolve `(pool_id, display_name)` using longest declared `_{pool}` suffix matching."""
    for pool in sorted({p.strip() for p in known_pools if isinstance(p, str) and p.strip()}, key=lambda p: (-len(p), p)):
        if len(factor_name) > len(pool) + 1 and factor_name.endswith(f"_{pool}"):
            return pool, factor_name[: -(len(pool) + 1)]
    return SYNTHESIS_BENCHMARK_POOL_ID, factor_name


def resolve_bar_evaluation_pool(run: Mapping[str, Any], factor_id: str | None, default_display: str) -> tuple[str, str, str]:
    """Resolve `(pool_id, pool_label, display_name)` for a `bar_evaluation_*` run."""
    data_id = run.get("data_identity") if isinstance(run.get("data_identity"), Mapping) else {}
    raw_pool = data_id.get("pool_name")
    if isinstance(raw_pool, str) and (pool_id := raw_pool.strip()):
        strip_suffix = isinstance(factor_id, str) and len(factor_id) > len(pool_id) + 1 and factor_id.endswith(f"_{pool_id}") and not run.get("display_name")
        return pool_id, pool_label(pool_id), factor_id[: -(len(pool_id) + 1)] if strip_suffix else default_display
    return BAR_EVALUATION_POOL_ID, BAR_EVALUATION_LABEL, default_display
