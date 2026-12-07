"""Strictly isolated read-only cross-repo plugin for task_manager state (--harness-root)."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import contextlib
from dataclasses import dataclass
import json
import math
from pathlib import Path, PurePosixPath
import re
import sqlite3
from typing import Any
from urllib.parse import quote

from . import analytics as da

CONTRACT_MIN_VERSION = 1
CONTRACT_MAX_VERSION = 1
SCORE_TIERS: tuple[tuple[str, float, float], ...] = (
    ("elite", 60.0, float("inf")), ("strong", 45.0, 60.0), ("moderate", 30.0, 45.0),
    ("weak", 15.0, 30.0), ("marginal", 0.0, 15.0),
)
SCORE_TIER_NAMES: tuple[str, ...] = tuple(n for n, _, _ in SCORE_TIERS) + ("unscored",)
_LIFECYCLE_STAGES = ("implemented", "aligned", "evaluated", "promoted", "archived")
_QUAL_STATUSES = ("synthesis_eligible", "watch", "pending", "redundant", "rejected", "evidence_blocked")
_QUAL_HEATMAP_STATUSES: tuple[str, ...] = (*_QUAL_STATUSES, "unqualified")
_QUAL_PRIORITY: dict[str, int] = {s: i for i, s in enumerate(("synthesis_eligible", "watch", "evidence_blocked", "pending", "redundant", "rejected"))}
_FAMILY_UNAVAILABLE_REASON = "Factor families require the Harness dashboard_v1_factor_lineage view contract."
_LINEAGE_COLS = (
    "factor_id", "factor_module", "pool_id", "taxonomy_l1", "taxonomy_l2", "factor_family",
    "duplicate_of", "status", "updated_at", "source_document", "parent_factor_id", "replaced_by", "failure_reasons",
)
_QUAL_COLS = (
    "factor_id", "pool_id", "status", "score", "latest_decision", "duplicate_cluster_id",
    "representative_factor_id", "max_abs_rank_corr", "review_run_id", "protocol_version",
    "latest_validation_run_id", "validated_source_hash", "updated_at",
)
_EVIDENCE_STR_KEYS = ("status", "reason", "frozen_direction")
_EVIDENCE_NUM_KEYS = (
    "is_mean", "oos_mean", "is_nw_se", "oos_nw_se", "is_lcb80", "is_ucb80", "oos_lcb80", "oos_ucb80",
    "is_coverage", "oos_coverage", "is_observation_count", "oos_observation_count", "oos_retention_ratio",
)
_EVIDENCE_STRUCT_KEYS = ("is_temporal_stability", "oos_temporal_stability")
_EVIDENCE_COUNT_KEYS = frozenset({"is_observation_count", "oos_observation_count"})
_MAX_TREE_DEPTH = 32
_LINEAGE_SORT_FIELDS = frozenset({"factor_id", "updated_at", "status", "taxonomy_l1", "source_document"})
_NON_POOL_SUBDIRS = frozenset({"lanes", "runs", "reports", "archive", "tmp"})
_ALG_LEGACY_FILES = frozenset({
    "run_facts.jsonl", "recent_runs.jsonl", "mainline_anchors.json",
    "exploration_coverage.json", "coverage.json", "recent_runs.json", "runs.json",
})
_ALG_CONTRACT_FILES = frozenset({"factor_exploration_coverage.json", "factor_semantics.json"})
_ALG_KNOWN_FILES = _ALG_LEGACY_FILES | _ALG_CONTRACT_FILES
_STRICT_VIEW_REQUIRED_COLS = {"dashboard_v1_factor_lineage": frozenset({"factor_id", "status"}), "dashboard_v1_pool_qualifications": frozenset({"factor_id", "pool_id", "status"}), "dashboard_v1_evaluation_history": frozenset({"factor_id", "pool_id", "run_id", "timestamp"})}
_SCHEMA_VER_SUFFIX_RE = re.compile(r"\.v(\d+)$")
_RECOGNIZED_MANIFEST_IDS = frozenset({"factor_exploration_coverage", "factor_cov", "factor_semantics", "status", "status_summary"})
_SUPPORTED_FILE_SCHEMAS = {"factor_exploration_coverage": frozenset({2}), "factor_cov": frozenset({2}), "factor_semantics": frozenset({2}), "status": frozenset({1}), "status_summary": frozenset({1})}
_QFE_META_KEYS = ("version", "status", "updated_at", "eligible_factor_count", "stock_pool_suffix", "factor_evidence_protocol")
_QFE_SEM_KEYS = ("theme", "semantic_status", "mechanism_summary", "economic_role")
_STATUS_SUMMARY_ALLOWLIST: tuple[str, ...] = (
    "ts", "round", "paper_source", "total", "implemented", "unimplemented", "eligible", "selected",
    "planned", "executed", "recorded", "failed", "insufficient", "duplicates", "db_backend",
    "metrics_refresh_session_id", "metrics_refresh_session_pool_id", "metrics_refresh_session_status", "metrics_refresh_session_progress",
)
_META_VIEW_RE = re.compile(r"^dashboard_v(\d+)_meta$")
_ABS_PATH_RE = re.compile(r"^(?:[~/\\]|[A-Za-z]:[\\/])")
_EMBEDDED_ABS_PATH_RE = re.compile(r"(?:^|[\s'\"(,])(?:/(?:Users|home|var|tmp|private|etc|Volumes)/|[A-Za-z]:\\)")
_STATUS_INT_KEYS = frozenset({"round", "total", "implemented", "unimplemented", "eligible", "selected", "planned", "executed", "recorded", "failed", "insufficient", "duplicates"})
_STATUS_STR_KEYS = frozenset({"ts", "db_backend", "metrics_refresh_session_id", "metrics_refresh_session_pool_id", "metrics_refresh_session_status"})
_PROGRESS_INT_KEYS = frozenset({"total", "completed", "done", "succeeded", "failed", "pending", "remaining", "current"})
_PROGRESS_FLOAT_KEYS = frozenset({"percent", "pct"})
_PROGRESS_STR_KEYS = frozenset({"stage", "status"})


@dataclass(frozen=True)
class _DbState:
    db_found: bool
    db_kind: str | None
    degraded: bool
    contract_mode: str
    contract_version: int | None
    schema_version: int | None
    meta_default_pool_id: str | None
    family_available: bool
    lineage_available: bool
    qualifications_available: bool
    evaluations_available: bool
    lineage_rows: list[dict[str, Any]]
    quals_by_factor: dict[str, list[dict[str, Any]]]
    eval_scores: dict[tuple[str, str], float]
    recent_evaluations: list[dict[str, Any]]


@dataclass(frozen=True)
class _ManifestRule:
    pattern: re.Pattern[str]
    version_key: str | None = None
    expected_version: int | None = None
    unsupported: bool = False


@dataclass(frozen=True)
class _DashboardManifest:
    rules: list[_ManifestRule]
    default_pool_id: str | None = None
    contract_version: int | None = None
    blocked: bool = False

    @property
    def patterns(self) -> list[re.Pattern[str]]:
        return [r.pattern for r in self.rules]


@dataclass(frozen=True)
class _SemanticsIndex:
    by_raw_key: dict[str, dict[str, Any]]
    by_fid: dict[str, dict[str, Any]]
    by_class: dict[str, dict[str, Any]]
    ambiguous_raw_keys: frozenset[str]
    ambiguous_fids: frozenset[str]
    ambiguous_classes: frozenset[str]


def classify_score_tier(score: Any) -> str:
    """Bucket a numeric factor score into SCORE_TIERS or 'unscored'."""
    if score is None or isinstance(score, bool):
        return "unscored"
    try:
        val = float(score)
    except (TypeError, ValueError):
        return "unscored"
    if not math.isfinite(val):
        return "unscored"
    return next((n for n, lo, hi in SCORE_TIERS if lo <= val < hi), "marginal")


def _norm_filter(val: str | None, *, lower: bool = False, skip_all: bool = True) -> str | None:
    if not isinstance(val, str) or not (s := val.strip()) or (skip_all and s.lower() == "all"):
        return None
    return s.lower() if lower else s


def _safe_kind(path: Path | None, kind: str, warnings: list[str], *, label: str = "") -> tuple[bool, bool]:
    if path is None:
        return False, False
    try:
        return (path.is_dir() if kind == "dir" else path.is_file()), False
    except (OSError, RuntimeError) as exc:
        warnings.append(f"Inaccessible {'directory' if kind == 'dir' else 'file'} {label or path.name}: {type(exc).__name__}")
        return False, True


def _resolve_root(harness_root: Path | str | None, warnings: list[str]) -> tuple[Path | None, bool]:
    if harness_root is None or not str(harness_root).strip():
        warnings.append("harness_root directory does not exist")
        return None, True
    try:
        root = Path(harness_root).expanduser().resolve()
        if not root.is_dir():
            warnings.append("harness_root directory does not exist")
            return None, True
        return root, False
    except (OSError, RuntimeError) as exc:
        warnings.append(f"Inaccessible harness_root: {type(exc).__name__}")
        return None, True


def _resolve_contained(root: Path, candidate: Path, warnings: list[str], *, label: str | None = None, within: Sequence[tuple[str, Path]] = ()) -> tuple[Path | None, bool]:
    tag = label or candidate.name
    try:
        if not (candidate.exists() or candidate.is_symlink()):
            return None, False
        resolved = candidate.resolve()
    except (OSError, RuntimeError) as exc:
        warnings.append(f"Inaccessible path inside harness_root: {tag} ({type(exc).__name__})")
        return None, True
    if not resolved.is_relative_to(root):
        warnings.append(f"Blocked path escaping harness_root: {tag}")
        return None, True
    for scope_name, container in within:
        if not resolved.is_relative_to(container):
            warnings.append(f"Blocked path escaping {scope_name}: {tag}")
            return None, True
    return resolved, False


def _read_contained_data(root: Path, candidate: Path, warnings: list[str], *, label: str | None = None, jsonl: bool = False, limit: int = 50, within: Sequence[tuple[str, Path]] = ()) -> tuple[Any, bool]:
    resolved, bad = _resolve_contained(root, candidate, warnings, label=label, within=within)
    if bad:
        return ([] if jsonl else None), True
    is_f, f_bad = _safe_kind(resolved, "file", warnings, label=label or candidate.name)
    if f_bad or not is_f or resolved is None:
        return ([] if jsonl else None), f_bad
    try:
        text = resolved.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        warnings.append(f"Unreadable file {label or candidate.name}: {type(exc).__name__}")
        return ([] if jsonl else None), True
    if not jsonl:
        try:
            return json.loads(text, parse_constant=lambda _: math.nan), False
        except json.JSONDecodeError as exc:
            warnings.append(f"Invalid JSON in {label or candidate.name}: {type(exc).__name__}")
            return None, True
    rows, bad_line = [], False
    for line in text.splitlines():
        if not (s := line.strip()):
            continue
        try:
            if isinstance(obj := json.loads(s, parse_constant=lambda _: math.nan), Mapping):
                rows.append(dict(obj))
            else:
                bad_line = True
        except json.JSONDecodeError:
            bad_line = True
    if bad_line:
        warnings.append(f"Malformed line(s) skipped in {label or candidate.name}")
    return rows[-limit:], bad_line


def _coerce_int(val: Any) -> int | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, int):
        return val
    if isinstance(val, float) and math.isfinite(val) and val.is_integer():
        return int(val)
    if isinstance(val, str) and (s := val.strip()):
        try:
            return int(s)
        except ValueError:
            return None
    return None


def _locate_db(root: Path, state_dir: Path, warnings: list[str]) -> tuple[Path | None, str | None, bool]:
    tm_resolved, tm_bad = _resolve_contained(root, state_dir / "task_manager.db", warnings, label="state/task_manager.db", within=(("state/", state_dir),))
    if tm_bad:
        return None, None, True
    if tm_resolved is not None:
        tm_ok, tm_f_bad = _safe_kind(tm_resolved, "file", warnings, label="state/task_manager.db")
        if tm_f_bad:
            return None, None, True
        if tm_ok:
            return tm_resolved, "task_manager.db", False
        warnings.append("Invalid primary database state/task_manager.db: expected regular file")
        return None, None, True

    reg_resolved, reg_bad = _resolve_contained(root, state_dir / "registries.db", warnings, label="state/registries.db", within=(("state/", state_dir),))
    if reg_bad:
        return None, None, True
    if reg_resolved is not None:
        reg_ok, reg_f_bad = _safe_kind(reg_resolved, "file", warnings, label="state/registries.db")
        if reg_f_bad:
            return None, None, True
        if not reg_ok:
            warnings.append("Invalid fallback database state/registries.db: expected regular file")
            return None, None, True
        try:
            if reg_resolved.stat().st_size > 0:
                return reg_resolved, "registries.db", False
        except OSError as exc:
            warnings.append(f"Inaccessible file state/registries.db: {type(exc).__name__}")
            return None, None, True
        warnings.append("Ignored empty 0-byte state/registries.db; no valid task_manager.db found")
        return None, None, True
    return None, None, False


def _relation_columns(conn: sqlite3.Connection, name: str, *, types: tuple[str, ...] = ("view",)) -> set[str] | None:
    placeholders = ", ".join("?" for _ in types)
    if conn.execute(f"SELECT 1 FROM sqlite_master WHERE type IN ({placeholders}) AND name=?", (*types, name)).fetchone() is None:
        return None
    return {str(r[1]) for r in conn.execute(f'PRAGMA table_info("{name}")').fetchall()}


def _open_ro_sqlite(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{quote(str(db_path))}?mode=ro&immutable=1", uri=True, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def _probe_contract_meta(conn: sqlite3.Connection, warnings: list[str]) -> tuple[str, int | None, int | None, str | None, bool]:
    rows = conn.execute("SELECT name FROM sqlite_master WHERE type = 'view' AND name LIKE 'dashboard_v%_meta'").fetchall()
    candidates = sorted(((int(m.group(1)), str(r[0])) for r in rows if (m := _META_VIEW_RE.match(str(r[0])))), key=lambda x: (0 if x[0] == 1 else 1, -x[0]))
    if not candidates:
        warnings.append("No dashboard_v* read contract declared; running in compatibility mode against base tables")
        return "compat", None, None, None, True
    _, meta_name = candidates[0]
    try:
        meta_cols = {str(r[1]) for r in conn.execute(f'PRAGMA table_info("{meta_name}")').fetchall()}
        meta_row = conn.execute(f'SELECT * FROM "{meta_name}" LIMIT 1').fetchone()
    except sqlite3.Error as exc:
        warnings.append(f"Unreadable contract metadata view {meta_name}: {type(exc).__name__}")
        return "unavailable", None, None, None, True
    if meta_row is None:
        warnings.append(f"Empty {meta_name} contract metadata; contract unavailable")
        return "unavailable", None, None, None, True
    ver_col = "contract_version" if "contract_version" in meta_cols else ("view_contract_version" if "view_contract_version" in meta_cols else None)
    if ver_col is None or (version := _coerce_int(meta_row[ver_col])) is None:
        warnings.append(f"Unrecognized version metadata in {meta_name}; contract unavailable")
        return "unavailable", None, None, None, True
    schema_ver = _coerce_int(meta_row["schema_version"]) if "schema_version" in meta_cols else None
    if ("schema_version" in meta_cols and schema_ver is None) or (CONTRACT_MIN_VERSION <= version <= CONTRACT_MAX_VERSION and schema_ver is None):
        warnings.append(f"Missing or invalid schema_version in {meta_name}; contract unavailable")
        return "unavailable", None, None, None, True
    meta_pool = _sanitize_pool_label(meta_row["default_pool_id"]) if "default_pool_id" in meta_cols and isinstance(meta_row["default_pool_id"], str) else None
    if version < CONTRACT_MIN_VERSION:
        warnings.append(f"Unsupported harness contract version {version}; requires contract version >= {CONTRACT_MIN_VERSION}")
        return "unsupported_old", version, schema_ver, meta_pool, True
    if version > CONTRACT_MAX_VERSION:
        warnings.append(f"Harness contract version {version} exceeds supported max v{CONTRACT_MAX_VERSION}; reading known dashboard_v1_* views only")
        return "partial_future", version, schema_ver, meta_pool, True
    return "view_v1", version, schema_ver, meta_pool, False


def _is_path_key(key: Any) -> bool:
    kl = str(key).lower()
    return "path" in kl or kl.endswith(("_dir", "_root"))


def _sanitize_text_or_basename(val: Any, *, allow_basename: bool = True) -> str | None:
    if not isinstance(val, str) or not (s := val.strip()):
        return None
    if _ABS_PATH_RE.match(s):
        if not allow_basename:
            return None
        name = PurePosixPath(s.replace("\\", "/")).name
        return name if name and name not in (".", "..") else None
    if ".." in s.replace("\\", "/").split("/") or _EMBEDDED_ABS_PATH_RE.search(s):
        return None
    return s


def _coerce_count_or_float(val: Any) -> int | float | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val
    if (fv := da._finite_float(val)) is not None:
        return int(fv) if fv.is_integer() else fv
    return None


def _coerce_nonneg_int(val: Any) -> int | None:
    return val if isinstance(val, int) and not isinstance(val, bool) and val >= 0 else None


def _safe_dict_key(k: Any) -> str | None:
    if not isinstance(k, str):
        return None
    sk = _sanitize_text_or_basename(k, allow_basename=False)
    return None if sk is None or _is_path_key(sk) or ".." in sk else sk


def _safe_identifier(val: Any) -> str | None:
    if not isinstance(val, str):
        return None
    s = val.strip()
    if not s or "/" in s or "\\" in s or ":" in s or ".." in s or s.startswith("~"):
        return None
    return _sanitize_text_or_basename(s, allow_basename=False)


def _sanitize_pool_label(val: Any, *, strip_leading_underscore: bool = False) -> str | None:
    if not isinstance(val, str):
        return None
    s = val.strip().lstrip("_").strip() if strip_leading_underscore else val.strip()
    return None if not s or s.lower() == "all" else _safe_identifier(s)


def _project_scalars(src: Mapping[str, Any], *, str_keys: tuple[str, ...] = (), int_keys: tuple[str, ...] = (), float_keys: tuple[str, ...] = (), count_fn: Any = _coerce_count_or_float) -> dict[str, Any]:
    out = {k: _sanitize_text_or_basename(src[k], allow_basename=False) for k in str_keys if k in src}
    out.update({k: count_fn(src[k]) for k in int_keys if k in src})
    out.update({k: da._finite_float(src[k]) for k in float_keys if k in src})
    return out


def _project_temporal_stability(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, Mapping):
        return None
    out = _project_scalars(raw, str_keys=("status", "reason", "period_unit", "worst_period", "worst_quarter"), int_keys=("period_count", "positive_period_count", "quarter_count", "positive_quarter_count"), float_keys=("first_half_mean", "second_half_mean", "positive_period_fraction", "positive_quarter_fraction", "required_positive_period_fraction", "worst_period_mean", "worst_quarter_mean"))
    for mk in ("period_means", "quarter_means"):
        if mk in raw and isinstance(raw[mk], Mapping):
            out[mk] = {sk: da._finite_float(v) for k, v in raw[mk].items() if (sk := _safe_dict_key(k))}
    return out


def _project_folds(raw: Any) -> dict[str, dict[str, Any]] | None:
    if not isinstance(raw, Mapping):
        return None
    return {sfk: _project_scalars(fv, str_keys=("train_start", "train_end", "test_start", "test_end"), int_keys=("direction", "month_count"), float_keys=("ic_mean", "ic_lcb90", "gross_long_short_ir")) for fk, fv in raw.items() if (sfk := _safe_dict_key(fk)) and isinstance(fv, Mapping)}


def _project_dv_node(v: Any, depth: int) -> Any:
    if isinstance(v, str):
        return _sanitize_text_or_basename(v, allow_basename=False)
    if not isinstance(v, Mapping):
        return None
    if depth == 2 or (depth == 1 and any(lk in v and not isinstance(v[lk], Mapping) for lk in ("role", "table", "version"))):
        return _project_scalars(v, str_keys=("role", "table", "version"))
    key_fn = _safe_identifier if depth == 1 else _safe_dict_key
    return {sk: _project_dv_node(sv, depth + 1) for k, sv in v.items() if (sk := key_fn(k)) and (isinstance(sv, str) or (depth < 2 and isinstance(sv, Mapping)))}


def _project_evidence_protocol(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, Mapping):
        return None
    out = _project_scalars(raw, str_keys=("campaign_id", "method", "development_start", "development_end"), int_keys=("eval_period", "first_fold_year"))
    if "data_versions" in raw and isinstance(raw["data_versions"], Mapping):
        out["data_versions"] = _project_dv_node(raw["data_versions"], 0)
    return out


def _project_exploration_coverage(payload: Mapping[str, Any], rel: str, warnings: list[str]) -> tuple[dict[str, Any], bool]:
    bad = False
    out = _project_scalars(payload, str_keys=("status", "updated_at", "correlation_status"), int_keys=("eligible_factor_count", "total_factors", "explored_lanes", "lanes"), count_fn=_coerce_nonneg_int)
    if "stock_pool_suffix" in payload:
        sfx = payload["stock_pool_suffix"]
        out["stock_pool_suffix"] = _sanitize_text_or_basename(sfx, allow_basename=False) if _sanitize_pool_label(sfx, strip_leading_underscore=True) else None
    if "seen_combo_count" in payload:
        if (cnt := _coerce_nonneg_int(payload["seen_combo_count"])) is None:
            bad = True; warnings.append(f"Invalid seen_combo_count in {rel}")
        else:
            out["seen_combo_count"] = cnt
    if "version" in payload:
        rv = payload["version"]
        out["version"] = _coerce_count_or_float(rv) if isinstance(rv, (int, float)) else _sanitize_text_or_basename(rv, allow_basename=False)
    for lk in ("core_factor_ids", "excluded_weak_or_marginal_factor_ids", "replacement_candidate_factor_ids"):
        if lk in payload:
            seq = payload[lk]
            out[lk] = [sv for x in seq if (sv := _sanitize_text_or_basename(x, allow_basename=False))] if isinstance(seq, Sequence) and not isinstance(seq, (str, bytes, bytearray)) else []
    if "eligible_factors" in payload and isinstance(ef := payload["eligible_factors"], Mapping):
        out["eligible_factors"] = {sfid: {**_project_scalars(item, str_keys=("class_name", "factor_module", "quality_tier", "evidence_status"), float_keys=("evidence_score",)), **({"quality_unknown": item["quality_unknown"] if isinstance(item["quality_unknown"], bool) else None} if "quality_unknown" in item else {})} for fid, item in ef.items() if (sfid := _safe_identifier(fid)) and isinstance(item, Mapping)}
    return out, bad


def _parse_failure_reasons(raw: Any, factor_id: str, warnings: list[str]) -> tuple[list[str], bool]:
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return [], False
    if isinstance(raw, str):
        try:
            seq = json.loads(raw)
        except json.JSONDecodeError:
            warnings.append(f"Invalid failure_reasons JSON for factor {factor_id}"); return [], True
        if not isinstance(seq, list):
            warnings.append(f"Invalid failure_reasons JSON for factor {factor_id}: expected list"); return [], True
    elif isinstance(raw, Sequence) and not isinstance(raw, (bytes, bytearray)):
        seq = raw
    else:
        warnings.append(f"Invalid failure_reasons value for factor {factor_id}"); return [], True
    return [v for x in seq if (v := (_sanitize_text_or_basename(x, allow_basename=False) if isinstance(x, str) else (str(fv) if (fv := _coerce_count_or_float(x)) is not None else None)))], False


def _parse_json_mapping(raw: Any, label: str, warnings: list[str]) -> tuple[Mapping[str, Any], bool]:
    if isinstance(raw, Mapping):
        return raw, False
    if not isinstance(raw, str) or not raw.strip():
        return {}, False
    try:
        obj = json.loads(raw, parse_constant=lambda _: math.nan)
    except json.JSONDecodeError:
        warnings.append(f"Invalid {label}")
        return {}, True
    if not isinstance(obj, Mapping):
        warnings.append(f"Invalid {label}: expected object")
        return {}, True
    return obj, False


def _extract_admission_evidence(row: Mapping[str, Any], cols: set[str], factor_id: str, pool_id: str, warnings: list[str]) -> tuple[dict[str, Any], bool]:
    parsed, ev_bad = _parse_json_mapping(row["evidence_json"] if "evidence_json" in cols else None, f"evidence_json for {factor_id} ({pool_id})", warnings)

    def _pick(key: str, *, allow_unprefixed: bool = True) -> Any:
        pref = f"evidence_{key}"
        return row[pref] if pref in cols and row[pref] is not None else (row[key] if allow_unprefixed and key in cols and row[key] is not None else parsed.get(key))

    ev: dict[str, Any] = {}
    for k in _EVIDENCE_STR_KEYS:
        raw_v, out_k = _pick(k, allow_unprefixed=(k != "status")), ("evidence_status" if k == "status" else k)
        ev[out_k] = _coerce_count_or_float(raw_v) if (k == "frozen_direction" and isinstance(raw_v, (int, float)) and not isinstance(raw_v, bool)) else _sanitize_text_or_basename(raw_v, allow_basename=False)
    for k in _EVIDENCE_NUM_KEYS:
        raw_v = _pick(k)
        ev[k] = _coerce_count_or_float(raw_v) if k in _EVIDENCE_COUNT_KEYS else da._finite_float(raw_v)
    for k in _EVIDENCE_STRUCT_KEYS:
        raw_v = _pick(k)
        if raw_v is None or (isinstance(raw_v, str) and not raw_v.strip()):
            ev[k] = None
        elif isinstance(raw_v, Mapping):
            ev[k] = _project_temporal_stability(raw_v)
        elif isinstance(raw_v, str):
            obj, st_bad = _parse_json_mapping(raw_v, f"{k} for {factor_id} ({pool_id})", warnings)
            ev_bad = ev_bad or st_bad; ev[k] = None if st_bad else _project_temporal_stability(obj)
        else:
            warnings.append(f"Invalid {k} for {factor_id} ({pool_id}): expected object"); ev_bad = True; ev[k] = None
    return ev, ev_bad


def _read_single_relation(
    conn: sqlite3.Connection, db_kind: str, rel_name: str, rel_types: tuple[str, ...],
    *, strict_views: bool, warnings: list[str], fn: Any, default: Any,
    required_cols: frozenset[str] = frozenset({"factor_id"}),
) -> tuple[Any, bool, bool]:
    try:
        cols = _relation_columns(conn, rel_name, types=rel_types)
        if cols is None or not required_cols.issubset(cols):
            if strict_views or rel_name == "factor_lineage" or cols is not None:
                missing = sorted(required_cols - cols) if cols is not None else []
                suffix = f" (missing required columns: {', '.join(missing)})" if missing else ("" if strict_views else " table or factor_id column")
                warnings.append(f"{'Unavailable view' if strict_views else 'Missing'} {rel_name} in {db_kind}{suffix}")
                return default, True, False
            return default, False, False
        res, bad = fn(cols)
        return res, bad, True
    except sqlite3.Error as exc:
        warnings.append(f"{'Unavailable view' if strict_views else 'Unreadable table'} {rel_name} in {db_kind}: {type(exc).__name__}")
        return default, True, False


def _read_db_relations(
    conn: sqlite3.Connection, db_kind: str, rel_names: tuple[str, str, str], rel_types: tuple[str, ...],
    *, strict_views: bool, warnings: list[str], eval_limit: int = 0, pool_filter: str | None = None,
) -> tuple[bool, bool, bool, bool, bool, list[dict[str, Any]], dict[str, list[dict[str, Any]]], dict[tuple[str, str], float], list[dict[str, Any]]]:
    lin_name, qual_name, eval_name = rel_names

    def _lin(cols: set[str]) -> tuple[tuple[list[dict[str, Any]], bool], bool]:
        sel = [c for c in _LINEAGE_COLS if c in cols]
        out: list[dict[str, Any]] = []
        bad_fr = False
        for r in conn.execute(f'SELECT {", ".join(sel)} FROM "{lin_name}" ORDER BY factor_id').fetchall():
            item = {c: (r[c] if c in sel else None) for c in _LINEAGE_COLS}
            for k in ("factor_id", "factor_module", "pool_id", "taxonomy_l1", "taxonomy_l2", "factor_family"):
                item[k] = str(item[k] or "").strip()
            for k in ("duplicate_of", "parent_factor_id", "replaced_by", "updated_at"):
                item[k] = str(item[k] or "").strip() or None
            item["status"], item["source_document"] = str(item["status"] or "").strip() or "implemented", _sanitize_text_or_basename(item["source_document"])
            item["failure_reasons"], r_bad = _parse_failure_reasons(item["failure_reasons"], item["factor_id"], warnings)
            bad_fr = bad_fr or r_bad; out.append(item)
        return (out, strict_views and "factor_family" in cols), bad_fr

    def _qual(cols: set[str]) -> tuple[dict[str, list[dict[str, Any]]], bool]:
        all_ev_keys = (*_EVIDENCE_STR_KEYS, *_EVIDENCE_NUM_KEYS, *_EVIDENCE_STRUCT_KEYS)
        sel_q = list(dict.fromkeys([c for c in _QUAL_COLS if c in cols] + [f"evidence_{k}" for k in all_ev_keys if f"evidence_{k}" in cols] + [k for k in (*_EVIDENCE_STR_KEYS[1:], *_EVIDENCE_NUM_KEYS, *_EVIDENCE_STRUCT_KEYS) if k in cols] + (["evidence_json"] if "evidence_json" in cols else [])))
        out, bad_ev = {}, False
        for r in conn.execute(f'SELECT {", ".join(sel_q)} FROM "{qual_name}"').fetchall():
            if not (fid := str(r["factor_id"] or "").strip()):
                continue
            q = {c: (r[c] if c in cols else None) for c in _QUAL_COLS}
            q["factor_id"], q["pool_id"], q["status"] = fid, str(q["pool_id"] or "").strip(), str(q["status"] or "").strip() or "pending"
            for k in ("latest_decision", "duplicate_cluster_id", "representative_factor_id", "review_run_id", "protocol_version", "latest_validation_run_id", "validated_source_hash", "updated_at"):
                q[k] = str(q[k] or "").strip() or (None if k in ("review_run_id", "protocol_version", "latest_validation_run_id", "validated_source_hash", "updated_at") else "")
            q["score"], q["max_abs_rank_corr"] = da._finite_float(q["score"]), da._finite_float(q["max_abs_rank_corr"])
            q["admission_evidence"], ev_b = _extract_admission_evidence(r, cols, fid, q["pool_id"], warnings)
            bad_ev = bad_ev or ev_b; out.setdefault(fid, []).append(q)
        return out, bad_ev

    def _eval(cols: set[str]) -> tuple[tuple[dict[tuple[str, str], float], list[dict[str, Any]]], bool]:
        scores, recent, bad_metrics = {}, [], False
        order_cols = [c for c in ("timestamp", "id") if c in cols]
        order_sql = " ORDER BY " + (", ".join(f"{c} DESC" for c in order_cols) if order_cols else ("factor_id ASC" if strict_views else "rowid DESC"))
        if "score" in cols:
            sel_e = ["factor_id", "score"] + (["pool_id"] if "pool_id" in cols else [])
            for r in conn.execute(f'SELECT {", ".join(sel_e)} FROM "{eval_name}"{order_sql}').fetchall():
                if (fid := str(r["factor_id"] or "").strip()) and (sc := da._finite_float(r["score"])) is not None:
                    scores.setdefault((fid, str(r["pool_id"] or "").strip() if "pool_id" in cols else ""), sc)
        if eval_limit > 0 and not (pool_filter and "pool_id" not in cols):
            sel_r = [c for c in ("run_id", "factor_id", "pool_id", "timestamp", "score", "decision", "task_type", "metrics") if c in cols]
            where_sql, params = (" WHERE pool_id = ?", (pool_filter,)) if (pool_filter and "pool_id" in cols) else ("", ())
            for r in conn.execute(f'SELECT {", ".join(sel_r)} FROM "{eval_name}"{where_sql}{order_sql} LIMIT ?', (*params, eval_limit)).fetchall():
                dec = _sanitize_text_or_basename(r["decision"], allow_basename=False) if "decision" in cols else None
                ttype = _sanitize_text_or_basename(r["task_type"], allow_basename=False) if "task_type" in cols else None
                if (dec is None or ttype is None) and "metrics" in cols:
                    m_obj, m_bad = _parse_json_mapping(r["metrics"], f"evaluation metrics JSON for run {r['run_id'] if 'run_id' in cols else '?'}", warnings)
                    bad_metrics = bad_metrics or m_bad
                    dec = dec if dec is not None else _sanitize_text_or_basename(m_obj.get("decision"), allow_basename=False)
                    ttype = ttype if ttype is not None else _sanitize_text_or_basename(m_obj.get("task_type"), allow_basename=False)
                recent.append({"run_id": (str(r["run_id"] or "").strip() or None) if "run_id" in cols else None, "factor_id": str(r["factor_id"] or "").strip(), "pool_id": (str(r["pool_id"] or "").strip() or None) if "pool_id" in cols else None, "timestamp": (str(r["timestamp"] or "").strip() or None) if "timestamp" in cols else None, "decision": dec, "task_type": ttype, "score": da._finite_float(r["score"]) if "score" in cols else None})
        return (scores, recent), bad_metrics

    req = lambda name: _STRICT_VIEW_REQUIRED_COLS[name] if strict_views else (frozenset({"factor_id", "pool_id"}) if name == eval_name and pool_filter else frozenset({"factor_id"}))
    (lineage_rows, fam_avail), d1, lin_avail = _read_single_relation(conn, db_kind, lin_name, rel_types, strict_views=strict_views, warnings=warnings, fn=_lin, default=([], False), required_cols=req(lin_name))
    quals_by_factor, d2, qual_avail = _read_single_relation(conn, db_kind, qual_name, rel_types, strict_views=strict_views, warnings=warnings, fn=_qual, default={}, required_cols=req(qual_name))
    (eval_scores, recent_evals), d3, eval_avail = _read_single_relation(conn, db_kind, eval_name, rel_types, strict_views=strict_views, warnings=warnings, fn=_eval, default=({}, []), required_cols=req(eval_name))
    return d1 or d2 or d3, fam_avail, lin_avail, qual_avail, eval_avail, lineage_rows, quals_by_factor, eval_scores, recent_evals


def _load_db_state(root: Path, warnings: list[str], *, warn_missing_db: bool = True, eval_limit: int = 0, pool_filter: str | None = None) -> _DbState:
    state_dir, s_bad = _resolve_contained(root, root / "state", warnings, label="state")
    s_ok, sd_bad = _safe_kind(state_dir, "dir", warnings, label="state")
    if s_bad or sd_bad or not s_ok or state_dir is None:
        if warn_missing_db and not s_bad and not sd_bad:
            warnings.append("Missing state/ directory under harness_root")
        return _DbState(False, None, bool(warn_missing_db or s_bad or sd_bad), "unavailable", None, None, None, False, False, False, False, [], {}, {}, [])
    db_path, db_kind, db_bad = _locate_db(root, state_dir, warnings)
    if db_bad or db_path is None:
        if not db_bad and warn_missing_db:
            warnings.append("No task_manager.db or non-empty registries.db found under state/")
        return _DbState(False, None, bool(db_bad or warn_missing_db), "unavailable", None, None, None, False, False, False, False, [], {}, {}, [])

    wal, wal_bad = _resolve_contained(root, db_path.with_name(db_path.name + "-wal"), warnings)
    try:
        if wal is not None and wal.is_file() and wal.stat().st_size > 0:
            warnings.append("Detected non-empty SQLite WAL sidecar; immutable snapshot may lag uncheckpointed writes")
            wal_bad = True
    except OSError as exc:
        warnings.append(f"Could not inspect SQLite WAL sidecar: {type(exc).__name__}")
        wal_bad = True

    try:
        with contextlib.closing(_open_ro_sqlite(db_path)) as conn:
            contract_mode, contract_ver, schema_ver, meta_pool, c_deg = _probe_contract_meta(conn, warnings)
            if contract_mode in ("unsupported_old", "unavailable"):
                return _DbState(True, db_kind, True, contract_mode, contract_ver, schema_ver, meta_pool, False, False, False, False, [], {}, {}, [])
            if contract_mode in ("view_v1", "partial_future"):
                rel_names = ("dashboard_v1_factor_lineage", "dashboard_v1_pool_qualifications", "dashboard_v1_evaluation_history")
                rel_deg, fam_avail, lin_avail, qual_avail, eval_avail, lineage_rows, quals_by_factor, eval_scores, recent_evals = _read_db_relations(
                    conn, db_kind or "", rel_names, ("view",), strict_views=True, warnings=warnings, eval_limit=eval_limit, pool_filter=pool_filter,
                )
            else:
                rel_names = ("factor_lineage", "factor_pool_qualifications", "evaluation_history")
                rel_deg, fam_avail, lin_avail, qual_avail, eval_avail, lineage_rows, quals_by_factor, eval_scores, recent_evals = _read_db_relations(
                    conn, db_kind or "", rel_names, ("table",), strict_views=False, warnings=warnings, eval_limit=eval_limit, pool_filter=pool_filter,
                )
    except (sqlite3.Error, OSError) as exc:
        warnings.append(f"SQLite read error in {db_kind}: {type(exc).__name__}")
        return _DbState(True, db_kind, True, "unavailable", None, None, None, False, False, False, False, [], {}, {}, [])
    return _DbState(True, db_kind, wal_bad or c_deg or rel_deg, contract_mode, contract_ver, schema_ver, meta_pool, fam_avail, lin_avail, qual_avail, eval_avail, lineage_rows, quals_by_factor, eval_scores, recent_evals)


def _resolve_factor_score(
    row: Mapping[str, Any], quals: Sequence[Mapping[str, Any]],
    eval_scores: Mapping[tuple[str, str], float], *, pool_filter: str | None = None,
) -> float | None:
    fid, target_pool = str(row["factor_id"]), pool_filter or str(row.get("pool_id") or "")
    if target_pool:
        for q in quals:
            if q.get("pool_id") == target_pool and q.get("score") is not None:
                return da._finite_float(q["score"])
        if (fid, target_pool) in eval_scores:
            return eval_scores[(fid, target_pool)]
        return None if pool_filter else eval_scores.get((fid, ""))
    for q in quals:
        if q.get("score") is not None:
            return da._finite_float(q["score"])
    return eval_scores.get((fid, ""))


def _enrich_lineage(
    lineage_rows: Sequence[Mapping[str, Any]], quals_by_factor: Mapping[str, Sequence[Mapping[str, Any]]],
    eval_scores: Mapping[tuple[str, str], float], *, pool_filter: str | None = None,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in lineage_rows:
        quals = list(quals_by_factor.get(str(row["factor_id"]), ()))
        if pool_filter and str(row.get("pool_id") or "") != pool_filter and not any(q.get("pool_id") == pool_filter for q in quals):
            continue
        score = _resolve_factor_score(row, quals, eval_scores, pool_filter=pool_filter)
        out.append({**row, "pool_qualifications": quals, "latest_score": score, "score_tier": classify_score_tier(score)})
    return out


def _collect_pools(lineage_rows: Sequence[Mapping[str, Any]], quals_by_factor: Mapping[str, Sequence[Mapping[str, Any]]]) -> list[str]:
    pools = {str(r["pool_id"]) for r in lineage_rows if r.get("pool_id")}
    pools.update(str(q["pool_id"]) for qs in quals_by_factor.values() for q in qs if q.get("pool_id"))
    return sorted(pools)


def _safe_nonpath_str(val: Any) -> str | None:
    return val if isinstance(val, str) and "/" not in val and "\\" not in val and ".." not in val else None


def _sanitize_status_summary(payload: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k in _STATUS_SUMMARY_ALLOWLIST:
        if k not in payload:
            continue
        v = payload[k]
        if k in _STATUS_INT_KEYS and isinstance(v, int) and not isinstance(v, bool):
            out[k] = v
        elif k in _STATUS_STR_KEYS and (v is None or (v := _safe_nonpath_str(v)) is not None):
            out[k] = v
        elif k == "paper_source":
            if v is None:
                out[k] = None
            elif isinstance(v, str) and (s := v.strip()):
                cand = PurePosixPath(s.replace("\\", "/")).name if ("/" in s or "\\" in s or _ABS_PATH_RE.match(s)) else s
                if safe := _safe_nonpath_str(cand):
                    out[k] = safe
        elif k == "metrics_refresh_session_progress":
            if v is None:
                out[k] = None
            elif isinstance(v, Mapping):
                prog: dict[str, Any] = {}
                for pk, pv in v.items():
                    if pk in _PROGRESS_INT_KEYS and isinstance(pv, int) and not isinstance(pv, bool):
                        prog[pk] = pv
                    elif pk in _PROGRESS_FLOAT_KEYS and (fv := da._finite_float(pv)) is not None:
                        prog[pk] = fv
                    elif pk in _PROGRESS_STR_KEYS and (sv := _safe_nonpath_str(pv)) is not None:
                        prog[pk] = sv
                out[k] = prog
    return out


def _read_status_summary(root: Path, warnings: list[str], *, manifest: _DashboardManifest | None = None) -> tuple[dict[str, Any] | None, bool]:
    state_dir, s_bad = _resolve_contained(root, root / "state", warnings, label="state")
    s_ok, sd_bad = _safe_kind(state_dir, "dir", warnings, label="state")
    if s_bad or sd_bad or not s_ok or state_dir is None:
        return None, bool(s_bad or sd_bad)
    manifest, manifest_bad = _load_dashboard_manifest(root, state_dir, warnings) if manifest is None else (manifest, manifest.blocked)
    if manifest is not None and manifest.blocked:
        return None, True
    payload, degraded = _read_contained_data(root, state_dir / "status.json", warnings, label="state/status.json", within=(("state/", state_dir),))
    degraded = degraded or manifest_bad
    if payload is None:
        return None, degraded
    if not isinstance(payload, Mapping):
        warnings.append("Invalid JSON in state/status.json: expected object")
        return None, True
    if manifest is not None:
        for rule in manifest.rules:
            if rule.pattern.match("status.json") and (rule.unsupported or _validate_manifest_file_version(payload, "state/status.json", rule, warnings)):
                if rule.unsupported:
                    warnings.append("Blocked unsupported file schema for state/status.json")
                return None, True
    return _sanitize_status_summary(payload), degraded


def inspect_harness_root(harness_root: Path | str | None) -> dict[str, Any]:
    """Lightweight read-only preflight inspection of --harness-root."""
    warnings: list[str] = []
    root, root_bad = _resolve_root(harness_root, warnings)
    db_found, db_kind, degraded, contract_mode, contract_version = False, None, root_bad, "unavailable", None
    if root is not None:
        db = _load_db_state(root, warnings)
        db_found, db_kind, contract_mode, contract_version = db.db_found, db.db_kind, db.contract_mode, db.contract_version
        _st, st_bad = _read_status_summary(root, warnings)
        degraded = degraded or db.degraded or st_bad
    attached = harness_root is not None and bool(str(harness_root).strip())
    return {
        "harness_attached": attached, "harness_root": str(root) if root is not None else (str(harness_root) if attached else None),
        "harness_db_found": db_found, "harness_db_kind": db_kind, "harness_degraded": degraded,
        "harness_contract_mode": contract_mode, "harness_contract_version": contract_version, "harness_warnings": warnings,
    }


def _load_or_empty(
    harness_root: Path | str | None, empty: dict[str, Any], *, eval_limit: int = 0, pool_filter: str | None = None,
) -> tuple[Path | None, _DbState | None, list[str], dict[str, Any] | None]:
    warnings: list[str] = []
    root, root_bad = _resolve_root(harness_root, warnings)
    attached = harness_root is not None and bool(str(harness_root).strip())
    if root_bad or root is None:
        return None, None, warnings, da.json_safe({**empty, "harness_attached": attached, "degraded": True, "warnings": warnings, "contract_mode": "unavailable", "contract_version": None})
    db = _load_db_state(root, warnings, eval_limit=eval_limit, pool_filter=pool_filter)
    if db.contract_mode in ("unsupported_old", "unavailable"):
        return root, db, warnings, da.json_safe({**empty, "harness_attached": True, "degraded": True, "warnings": warnings, "contract_mode": db.contract_mode, "contract_version": db.contract_version, **({"db_found": db.db_found, "db_kind": db.db_kind} if "db_found" in empty else {})})
    return root, db, warnings, None


def _build_review_queue_and_evidence(
    lineage_rows: Sequence[Mapping[str, Any]], quals_by_factor: Mapping[str, Sequence[Mapping[str, Any]]], *, pool_filter: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    lifecycle_by_id = {str(r["factor_id"]): str(r.get("status") or "implemented") for r in lineage_rows if r.get("factor_id")}
    review_queue, admission_rows = [], []
    for fid, qs in quals_by_factor.items():
        for q in qs:
            qpid = str(q.get("pool_id") or "")
            if pool_filter and qpid != pool_filter:
                continue
            ev, q_status = dict(q.get("admission_evidence") or {}), str(q.get("status") or "pending")
            shared = {k: q.get(k) for k in ("review_run_id", "protocol_version", "latest_validation_run_id", "updated_at")}
            admission_rows.append({"factor_id": fid, "pool_id": qpid, "qualification_status": q_status, "validated_source_hash": q.get("validated_source_hash"), **shared, **ev})
            if q_status == "evidence_blocked":
                review_queue.append({"factor_id": fid, "pool_id": qpid, "lifecycle_status": lifecycle_by_id.get(fid), "latest_decision": q.get("latest_decision"), **shared, "admission_evidence": ev})
    for lst in (review_queue, admission_rows):
        lst.sort(key=lambda r: (str(r.get("factor_id") or ""), str(r.get("pool_id") or "")))
        lst.sort(key=lambda r: str(r.get("updated_at") or ""), reverse=True)
    return review_queue, admission_rows


def build_harness_overview_payload(harness_root: Path | str | None, *, pool_id: str | None = None, eval_limit: int = 100) -> dict[str, Any]:
    """Build GET /api/harness/overview payload."""
    try:
        lim = max(1, min(int(eval_limit), 500))
    except (TypeError, ValueError):
        lim = 100
    pf = _norm_filter(pool_id)
    empty_funnel, empty_quals = {s: 0 for s in _LIFECYCLE_STAGES}, {s: 0 for s in _QUAL_STATUSES}
    empty = {"db_found": False, "db_kind": None, "total_factors": 0, "lifecycle_funnel": empty_funnel, "pools": [], "pool_qualifications": empty_quals, "pool_qualifications_by_pool": {}, "status_summary": None, "review_queue": [], "admission_evidence": [], "rejected_factors": [], "recent_evaluations": [], "availability": {"lineage": False, "pool_qualifications": False, "evaluation_history": False}}
    root, db, warnings, early = _load_or_empty(harness_root, empty, eval_limit=lim, pool_filter=pf)
    if early is not None or root is None or db is None:
        if root is not None and db is not None and not db.db_found and early is not None:
            st, st_bad = _read_status_summary(root, warnings)
            early = da.json_safe({**early, "status_summary": st, "warnings": warnings, "degraded": bool(early["degraded"] or st_bad)})
        return early or {}
    status_summary, status_bad = _read_status_summary(root, warnings)
    enriched = _enrich_lineage(db.lineage_rows, db.quals_by_factor, db.eval_scores, pool_filter=pf)
    funnel, rejected_factors = dict(empty_funnel), []
    for row in enriched:
        st = str(row.get("status") or "implemented")
        funnel[st] = funnel.get(st, 0) + 1
        if st == "implemented" and (reasons := row.get("failure_reasons")):
            rejected_factors.append({"factor_id": row["factor_id"], "pool_id": row.get("pool_id") or "", "taxonomy_l1": row.get("taxonomy_l1") or "", "taxonomy_l2": row.get("taxonomy_l2") or "", "failure_reasons": list(reasons), "updated_at": row.get("updated_at")})
    rejected_factors.sort(key=lambda r: str(r.get("factor_id") or ""))
    rejected_factors.sort(key=lambda r: str(r.get("updated_at") or ""), reverse=True)
    qual_dist, by_pool = dict(empty_quals), {}
    for q in (q for qs in db.quals_by_factor.values() for q in qs):
        qpid, qst = str(q.get("pool_id") or ""), str(q.get("status") or "pending")
        if pf and qpid != pf:
            continue
        qual_dist[qst] = qual_dist.get(qst, 0) + 1
        if qpid:
            b = by_pool.setdefault(qpid, dict(empty_quals))
            b[qst] = b.get(qst, 0) + 1
    review_queue, admission_evidence = _build_review_queue_and_evidence(db.lineage_rows, db.quals_by_factor, pool_filter=pf)
    return da.json_safe({"harness_attached": True, "degraded": db.degraded or status_bad, "warnings": warnings, "contract_mode": db.contract_mode, "contract_version": db.contract_version, "db_found": db.db_found, "db_kind": db.db_kind, "total_factors": len(enriched), "lifecycle_funnel": funnel, "pools": _collect_pools(db.lineage_rows, db.quals_by_factor), "pool_qualifications": qual_dist, "pool_qualifications_by_pool": by_pool, "status_summary": status_summary, "review_queue": review_queue, "admission_evidence": admission_evidence, "rejected_factors": rejected_factors, "recent_evaluations": db.recent_evaluations, "availability": {"lineage": db.lineage_available, "pool_qualifications": db.qualifications_available, "evaluation_history": db.evaluations_available}})


def _build_lineage_tree(rows: Sequence[Mapping[str, Any]], warnings: list[str]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], bool]:
    """Iteratively build depth-bounded lineage trees plus flat lineage_edges with cycle breaking and orphan retention."""
    nodes = {str(r["factor_id"]): r for r in rows if r.get("factor_id")}
    raw_parent = {fid: (str(r.get("parent_factor_id") or "").strip() or None) for fid, r in nodes.items()}
    effective_parent, broken_nodes, visited, tree_degraded = dict(raw_parent), set(), set(), False
    for start in sorted(nodes):
        if start in visited:
            continue
        path, on_path, curr = [], set(), start
        while curr is not None and curr in nodes and curr not in visited:
            if curr in on_path:
                prev = path[-1]
                effective_parent[prev] = None; broken_nodes.add(prev); tree_degraded = True
                warnings.append(f"Broken cycle in factor_lineage: {prev} -> {curr}")
                break
            on_path.add(curr); path.append(curr)
            if (nxt := effective_parent.get(curr)) == curr:
                effective_parent[curr] = None; broken_nodes.add(curr); tree_degraded = True
                warnings.append(f"Broken self-loop in factor_lineage: {curr} -> {curr}")
                break
            curr = nxt
        visited.update(path)
    children_map, orphan_roots, edges = {}, {}, []
    for fid in sorted(nodes):
        if (p := effective_parent[fid]) is not None:
            is_orp = p not in nodes
            (orphan_roots if is_orp else children_map).setdefault(p, []).append(fid)
            edges.append({"parent_factor_id": p, "child_factor_id": fid, "replaced_by": nodes[fid].get("replaced_by"), "is_orphan_parent": is_orp, "cycle_broken": fid in broken_nodes})
        elif raw_parent[fid] is not None:
            edges.append({"parent_factor_id": raw_parent[fid], "child_factor_id": fid, "replaced_by": nodes[fid].get("replaced_by"), "is_orphan_parent": False, "cycle_broken": fid in broken_nodes})
    real_roots = sorted(fid for fid in nodes if effective_parent[fid] is None and (fid in children_map or fid in broken_nodes or raw_parent[fid] is not None))
    mk = lambda fid, is_orphan=False, cont=None: {"factor_id": fid, "pool_id": (r := nodes.get(fid)) and r.get("pool_id"), "status": r and r.get("status"), "taxonomy_l1": r and r.get("taxonomy_l1"), "taxonomy_l2": r and r.get("taxonomy_l2"), "parent_factor_id": r and r.get("parent_factor_id"), "replaced_by": r and r.get("replaced_by"), "is_orphan_parent": is_orphan, "cycle_broken": fid in broken_nodes, **({"continued_from_parent": cont} if cont else {}), "children": []}
    forest: list[dict[str, Any]] = []
    pending_roots: list[tuple[str, bool, str | None]] = [*((rid, False, None) for rid in real_roots), *((oid, True, None) for oid in sorted(orphan_roots))]
    depth_bounded = False
    while pending_roots:
        root_id, is_orphan, cont_from = pending_roots.pop(0)
        forest.append(root_node := mk(root_id, is_orphan, cont_from))
        stack: list[tuple[str, dict[str, Any], bool, int]] = [(root_id, root_node, is_orphan, 0)]
        while stack:
            cid, cnode, c_orphan, depth = stack.pop()
            child_ids = (orphan_roots if c_orphan else children_map).get(cid, ())
            if depth >= _MAX_TREE_DEPTH and child_ids:
                cnode["children_truncated"] = True
                depth_bounded = True
                for ch_id in child_ids:
                    pending_roots.append((ch_id, False, cid))
                continue
            for ch_id in child_ids:
                cnode["children"].append(ch_node := mk(ch_id, False))
                stack.append((ch_id, ch_node, False, depth + 1))
    if depth_bounded:
        tree_degraded = True
        warnings.append(f"Lineage tree depth exceeded max depth {_MAX_TREE_DEPTH}; split continuation subtrees")
    return forest, edges, tree_degraded


def build_harness_lineage_payload(
    harness_root: Path | str | None, *, pool_id: str | None = None, taxonomy_l1: str | None = None,
    status: str | None = None, search: str | None = None, qualification_status: str | None = None,
    sort_by: str | None = None, sort_dir: str | None = None,
) -> dict[str, Any]:
    """Build GET /api/harness/lineage payload with intersection filtering, sorting, review queue, and lineage tree."""
    empty = {"factors": [], "total_count": 0, "pools": [], "taxonomy_l1_values": [], "statuses": [], "review_queue": [], "lineage_tree": [], "lineage_edges": [], "family_available": False, "family_unavailable_reason": _FAMILY_UNAVAILABLE_REASON, "availability": {"lineage": False, "pool_qualifications": False}}
    _root, db, warnings, early = _load_or_empty(harness_root, empty)
    if early is not None or db is None:
        return early or {}
    pf, tf, sf, qsf, qf = _norm_filter(pool_id), _norm_filter(taxonomy_l1, lower=True), _norm_filter(status, lower=True), _norm_filter(qualification_status, lower=True), _norm_filter(search, lower=True, skip_all=False)
    def _matches_qual(row: Mapping[str, Any]) -> bool:
        if qsf is None:
            return True
        qs = [q for q in row.get("pool_qualifications", ()) if pf is None or q.get("pool_id") == pf]
        return len(qs) == 0 if qsf == "unqualified" else any(str(q.get("status") or "").strip().lower() == qsf for q in qs)

    filtered = [
        row for row in _enrich_lineage(db.lineage_rows, db.quals_by_factor, db.eval_scores, pool_filter=pf)
        if (tf is None or str(row.get("taxonomy_l1") or "").strip().lower() == tf)
        and (sf is None or str(row.get("status") or "").strip().lower() == sf)
        and _matches_qual(row)
        and (qf is None or qf in " ".join(str(row.get(k) or "") for k in ("factor_id", "factor_module", "factor_family", "taxonomy_l1", "taxonomy_l2", "duplicate_of", "source_document")).lower())
    ]
    sort_col = raw_sort if (raw_sort := _norm_filter(sort_by, lower=True, skip_all=False)) in _LINEAGE_SORT_FIELDS else "factor_id"
    desc = raw_sort in _LINEAGE_SORT_FIELDS and _norm_filter(sort_dir, lower=True, skip_all=False) == "desc"
    filtered.sort(key=lambda r: str(r.get("factor_id") or "").lower())
    if desc:
        filtered.sort(key=lambda r: (bool(r.get(sort_col) is not None and str(r.get(sort_col) or "") != ""), str(r.get(sort_col) or "").lower()), reverse=True)
    elif sort_col != "factor_id":
        filtered.sort(key=lambda r: (r.get(sort_col) is None or str(r.get(sort_col) or "") == "", str(r.get(sort_col) or "").lower()))
    review_queue, _ = _build_review_queue_and_evidence(db.lineage_rows, db.quals_by_factor, pool_filter=pf)
    lineage_tree, lineage_edges, tree_deg = _build_lineage_tree(filtered, warnings)
    return da.json_safe({"harness_attached": True, "degraded": db.degraded or tree_deg, "warnings": warnings, "contract_mode": db.contract_mode, "contract_version": db.contract_version, "factors": filtered, "total_count": len(filtered), "pools": _collect_pools(db.lineage_rows, db.quals_by_factor), "taxonomy_l1_values": sorted({str(r["taxonomy_l1"]) for r in db.lineage_rows if r.get("taxonomy_l1")}), "statuses": sorted({str(r["status"]) for r in db.lineage_rows if r.get("status")}), "review_queue": review_queue, "lineage_tree": lineage_tree, "lineage_edges": lineage_edges, "family_available": db.family_available, "family_unavailable_reason": None if db.family_available else _FAMILY_UNAVAILABLE_REASON, "availability": {"lineage": db.lineage_available, "pool_qualifications": db.qualifications_available}})


def _resolve_factor_qualification_status(row: Mapping[str, Any], *, pool_filter: str | None) -> str:
    """Resolve one deterministic pool qualification status per factor (single-pool or all-pools priority order)."""
    quals = list(row.get("pool_qualifications") or ())
    if pool_filter:
        for q in quals:
            if q.get("pool_id") == pool_filter:
                return st if (st := str(q.get("status") or "").strip()) in _QUAL_PRIORITY else "unqualified"
        return "unqualified"
    valid = [st for q in quals if (st := str(q.get("status") or "").strip()) in _QUAL_PRIORITY]
    return min(valid, key=lambda s: _QUAL_PRIORITY[s]) if valid else "unqualified"


def build_harness_coverage_payload(harness_root: Path | str | None, *, pool_id: str | None = None) -> dict[str, Any]:
    """Build GET /api/harness/coverage payload (Taxonomy x Pool Qualification + gated family summary; sum(count) == total_factors)."""
    empty = {"score_tiers": list(SCORE_TIER_NAMES), "qualification_statuses": list(_QUAL_HEATMAP_STATUSES), "taxonomy_l1_values": [], "matrix": [], "cells": [], "qualification_cells": [], "family_available": False, "family_unavailable_reason": _FAMILY_UNAVAILABLE_REASON, "family_summary": [], "availability": {"lineage": False, "pool_qualifications": False}}
    _root, db, warnings, early = _load_or_empty(harness_root, empty)
    if early is not None or db is None:
        return early or {}
    pf = _norm_filter(pool_id)
    buckets, l1_tier, l1_qual, families = {}, {}, {}, {}
    for row in _enrich_lineage(db.lineage_rows, db.quals_by_factor, db.eval_scores, pool_filter=pf):
        l1, l2 = str(row.get("taxonomy_l1") or "") or "(unclassified)", str(row.get("taxonomy_l2") or "")
        tier, is_dup, is_prom, qst = str(row.get("score_tier") or "unscored"), bool(row.get("duplicate_of")), str(row.get("status") or "") == "promoted", _resolve_factor_qualification_status(row, pool_filter=pf)
        cell = buckets.setdefault((l1, l2), {"taxonomy_l1": l1, "taxonomy_l2": l2, "total": 0, "counts": {t: 0 for t in SCORE_TIER_NAMES}, "qualification_counts": {s: 0 for s in _QUAL_HEATMAP_STATUSES}, "promoted_count": 0, "duplicate_count": 0})
        cell["total"], cell["counts"][tier], cell["qualification_counts"][qst], cell["promoted_count"], cell["duplicate_count"] = cell["total"] + 1, cell["counts"].get(tier, 0) + 1, cell["qualification_counts"].get(qst, 0) + 1, cell["promoted_count"] + int(is_prom), cell["duplicate_count"] + int(is_dup)
        l1_tier[(l1, tier)], l1_qual[(l1, qst)] = l1_tier.get((l1, tier), 0) + 1, l1_qual.get((l1, qst), 0) + 1
        if db.family_available:
            fam_name = str(row.get("factor_family") or "") or "(unassigned)"
            fam = families.setdefault((fam_name, l1, l2), {"factor_family": fam_name, "taxonomy_l1": l1, "taxonomy_l2": l2, "total": 0, "unique_count": 0, "duplicate_count": 0, "promoted_count": 0, "representative_factors": [], "tier_counts": {t: 0 for t in SCORE_TIER_NAMES}})
            fam["total"], fam["unique_count"], fam["duplicate_count"], fam["promoted_count"], fam["tier_counts"][tier] = fam["total"] + 1, fam["unique_count"] + int(not is_dup), fam["duplicate_count"] + int(is_dup), fam["promoted_count"] + int(is_prom), fam["tier_counts"].get(tier, 0) + 1
            if not is_dup and row.get("factor_id"):
                fam["representative_factors"].append(str(row["factor_id"]))
    l1_values = sorted({k[0] for k in buckets})
    fam_summary = sorted(families.values(), key=lambda f: (-f["total"], f["factor_family"])) if db.family_available else []
    return da.json_safe({"harness_attached": True, "degraded": db.degraded, "warnings": warnings, "contract_mode": db.contract_mode, "contract_version": db.contract_version, "score_tiers": list(SCORE_TIER_NAMES), "qualification_statuses": list(_QUAL_HEATMAP_STATUSES), "taxonomy_l1_values": l1_values, "matrix": [buckets[k] for k in sorted(buckets)], "cells": [{"taxonomy_l1": l1, "score_tier": t, "count": l1_tier.get((l1, t), 0)} for l1 in l1_values for t in SCORE_TIER_NAMES], "qualification_cells": [{"taxonomy_l1": l1, "qualification_status": q, "count": l1_qual.get((l1, q), 0)} for l1 in l1_values for q in _QUAL_HEATMAP_STATUSES], "family_available": db.family_available, "family_unavailable_reason": None if db.family_available else _FAMILY_UNAVAILABLE_REASON, "family_summary": fam_summary, "availability": {"lineage": db.lineage_available, "pool_qualifications": db.qualifications_available}})


def _compile_glob(pattern: str) -> re.Pattern[str]:
    parts, i, n = ["^"], 0, len(pattern)
    while i < n:
        if pattern[i:i + 3] == "**/":
            parts.append("(?:.*/)?"); i += 3
        elif pattern[i:i + 2] == "**":
            parts.append(".*"); i += 2
        elif pattern[i] == "*":
            parts.append("[^/]*"); i += 1
        elif pattern[i] == "?":
            parts.append("[^/]"); i += 1
        else:
            parts.append(re.escape(pattern[i])); i += 1
    return re.compile("".join(parts) + "$")


def _coerce_file_version(val: Any) -> int | None:
    if isinstance(val, str) and (s := val.strip()) and s[0] in ("v", "V"):
        return _coerce_int(s[1:].strip())
    return _coerce_int(val)


def _validate_manifest_file_version(payload: Any, rel: str, rule: _ManifestRule, warnings: list[str]) -> bool:
    if not rule.version_key:
        return False
    if not isinstance(payload, Mapping) or (actual_ver := _coerce_file_version(payload.get(rule.version_key))) is None:
        warnings.append(f"Missing or invalid manifest version_key {rule.version_key!r} in {rel}")
        return True
    if rule.expected_version is not None and actual_ver != rule.expected_version:
        warnings.append(f"Version mismatch in {rel}: expected v{rule.expected_version}, got v{actual_ver}")
        return True
    return False


def _load_dashboard_manifest(root: Path, state_dir: Path, warnings: list[str]) -> tuple[_DashboardManifest | None, bool]:
    candidate = state_dir / "dashboard_manifest.json"
    try:
        if not (candidate.exists() or candidate.is_symlink()):
            return None, False
    except (OSError, RuntimeError) as exc:
        warnings.append(f"Inaccessible state/dashboard_manifest.json: {type(exc).__name__}")
        return _DashboardManifest([], blocked=True), True
    resolved, bad = _resolve_contained(root, candidate, warnings, label="state/dashboard_manifest.json", within=(("state/", state_dir),))
    is_f, f_bad = _safe_kind(resolved, "file", warnings, label="state/dashboard_manifest.json")
    if bad or f_bad or not is_f or resolved is None:
        if not bad and not f_bad:
            warnings.append("Invalid state/dashboard_manifest.json: expected regular file")
        return _DashboardManifest([], blocked=True), True
    payload, bad_js = _read_contained_data(root, resolved, warnings, label="state/dashboard_manifest.json", within=(("state/", state_dir),))
    if not isinstance(payload, Mapping):
        if payload is not None:
            warnings.append("Invalid JSON in state/dashboard_manifest.json: expected object")
        return _DashboardManifest([], blocked=True), True
    if "schema" in payload and (not isinstance(sc_top := payload["schema"], str) or not sc_top.strip().startswith("dashboard_manifest.v")):
        warnings.append("Invalid schema in state/dashboard_manifest.json"); bad_js = True
    manifest_default_pool = _sanitize_pool_label(payload.get("default_pool_id"))
    if "default_pool_id" in payload and payload["default_pool_id"] is not None and manifest_default_pool is None:
        warnings.append("Invalid default_pool_id in state/dashboard_manifest.json"); bad_js = True
    manifest_cv = _coerce_int(payload["contract_version"]) if "contract_version" in payload else None
    if "contract_version" in payload and (manifest_cv is None or manifest_cv < CONTRACT_MIN_VERSION):
        msg = "Invalid contract_version in state/dashboard_manifest.json" if manifest_cv is None else f"Unsupported manifest contract_version {manifest_cv}; requires >= {CONTRACT_MIN_VERSION}"
        warnings.append(msg)
        return _DashboardManifest([], default_pool_id=manifest_default_pool, contract_version=manifest_cv, blocked=True), True
    if manifest_cv is not None and manifest_cv > CONTRACT_MAX_VERSION:
        warnings.append(f"Manifest contract_version {manifest_cv} exceeds supported max v{CONTRACT_MAX_VERSION}; reading known entries only"); bad_js = True
    raw_items = next((payload[k] for k in ("allowed_paths", "paths", "patterns", "files", "entries") if k in payload), None)
    raw_entries: list[tuple[str, str | None, int | None, bool]] = []
    if isinstance(raw_items, Mapping):
        raw_entries = [(str(k), None, None, False) for k in raw_items]
    elif isinstance(raw_items, Sequence) and not isinstance(raw_items, (str, bytes, bytearray)):
        for e in raw_items:
            if isinstance(e, str):
                raw_entries.append((e, None, None, False))
            elif isinstance(e, Mapping):
                vk, es = e.get("version_key"), e.get("schema")
                if ("schema" in e and (not isinstance(es, str) or not _sanitize_text_or_basename(es, allow_basename=False))) or ("version_key" in e and (not isinstance(vk, str) or not _sanitize_text_or_basename(vk, allow_basename=False))):
                    warnings.append("Invalid metadata in state/dashboard_manifest.json"); bad_js = True; continue
                if manifest_cv is not None and manifest_cv > CONTRACT_MAX_VERSION and isinstance(eid := e.get("id"), str) and eid.strip() not in _RECOGNIZED_MANIFEST_IDS:
                    continue
                vk_s, exp_v, entry_unsupported = vk.strip() if isinstance(vk, str) else None, None, False
                if isinstance(es, str):
                    es_s = es.strip()
                    if exp_m := _SCHEMA_VER_SUFFIX_RE.search(es_s):
                        exp_v = int(exp_m.group(1))
                        entry_unsupported = exp_v not in _SUPPORTED_FILE_SCHEMAS.get(es_s[:exp_m.start()].lower(), frozenset())
                    else:
                        entry_unsupported = True
                    if entry_unsupported:
                        warnings.append(f"Unsupported file schema {es_s} in state/dashboard_manifest.json"); bad_js = True
                if "paths" in e:
                    ps = e["paths"]
                    if not isinstance(ps, Sequence) or isinstance(ps, (str, bytes, bytearray)) or not ps or not all(isinstance(p, str) for p in ps):
                        warnings.append("Invalid paths list in state/dashboard_manifest.json"); bad_js = True; continue
                    raw_entries.extend((p, vk_s, exp_v, entry_unsupported) for p in ps)
                elif isinstance(single := e.get("path") or e.get("pattern"), str):
                    raw_entries.append((single, vk_s, exp_v, entry_unsupported))
                else:
                    bad_js = True
            else:
                bad_js = True
    else:
        warnings.append("Missing or invalid allowlist in state/dashboard_manifest.json")
        return _DashboardManifest([], default_pool_id=manifest_default_pool, contract_version=manifest_cv, blocked=True), True
    rules: list[_ManifestRule] = []
    for raw, vk, exp_v, entry_unsupported in raw_entries:
        norm = raw.strip().replace("\\", "/").removeprefix("./").removeprefix("state/")
        if not norm or norm.startswith("/") or ".." in norm.split("/") or ":" in norm:
            warnings.append("Rejected unsafe pattern in state/dashboard_manifest.json"); bad_js = True
        else:
            rules.append(_ManifestRule(_compile_glob(norm), vk, exp_v, unsupported=entry_unsupported))
    return _DashboardManifest(rules, default_pool_id=manifest_default_pool, contract_version=manifest_cv), bad_js


def _index_sem_entry(bucket: dict[str, dict[str, Any]], ambiguous: set[str], key: str, entry: dict[str, Any]) -> None:
    if not key or key in ambiguous:
        return
    if key in bucket:
        if bucket[key] != entry:
            del bucket[key]
            ambiguous.add(key)
    else:
        bucket[key] = entry


def _extract_semantics_map(payload: Any, rel: str, warnings: list[str]) -> tuple[_SemanticsIndex, bool]:
    empty = _SemanticsIndex({}, {}, {}, frozenset(), frozenset(), frozenset())
    if not isinstance(payload, Mapping):
        warnings.append(f"Invalid semantics object in {rel}")
        return empty, True
    raw_factors = payload.get("factors")
    if raw_factors is None:
        return empty, False
    is_map = isinstance(raw_factors, Mapping)
    pairs = raw_factors.items() if is_map else (enumerate(raw_factors) if isinstance(raw_factors, list) else None)
    if pairs is None:
        warnings.append(f"Invalid factors map in {rel}")
        return empty, True
    by_raw_key: dict[str, dict[str, Any]] = {}
    by_fid: dict[str, dict[str, Any]] = {}
    by_class: dict[str, dict[str, Any]] = {}
    amb_raw: set[str] = set()
    amb_fid: set[str] = set()
    amb_cls: set[str] = set()
    for key, val in pairs:
        if not isinstance(val, Mapping):
            continue
        raw_key = str(key).strip() if is_map else ""
        fid = str(val.get("factor_id") or raw_key or "").strip()
        cls = _sanitize_text_or_basename(val.get("class_name"), allow_basename=False)
        if not raw_key and not fid and not cls:
            continue
        entry = {
            "class_name": cls,
            "factor_module": _sanitize_text_or_basename(val.get("factor_module"), allow_basename=False),
            **{k: _sanitize_text_or_basename(val.get(k), allow_basename=False) for k in _QFE_SEM_KEYS},
        }
        _index_sem_entry(by_raw_key, amb_raw, raw_key, entry)
        _index_sem_entry(by_fid, amb_fid, fid, entry)
        _index_sem_entry(by_class, amb_cls, cls or "", entry)
    return _SemanticsIndex(by_raw_key, by_fid, by_class, frozenset(amb_raw), frozenset(amb_fid), frozenset(amb_cls)), False


def _scan_algorithm_dir(
    root: Path, state_dir: Path, alg_root: Path, alg_dir: Path, *,
    pool_label: str | None, subdir_name: str | None, warnings: list[str],
    manifest: _DashboardManifest | None = None,
    collect_subdirs: bool = False,
) -> dict[str, Any]:
    anchors, coverage, recent_runs, degraded, subdirs = [], {}, [], False, []
    semantics: _SemanticsIndex | None = None
    factor_cov_raw: dict[str, Any] | None = None
    cov_rejected = False
    anchor_seen_count: int | None = None
    cov_pool_hint, entry_pool_hint = None, None
    try:
        entries = sorted(alg_dir.iterdir(), key=lambda p: p.name)
    except OSError as exc:
        warnings.append(f"Unreadable algorithm_memory directory: {type(exc).__name__}")
        return {"anchors": anchors, "coverage": coverage, "recent_runs": recent_runs, "degraded": True, "subdirs": subdirs, "cov_hint": cov_pool_hint, "entry_hint": entry_pool_hint, "semantics": semantics, "factor_cov": factor_cov_raw, "cov_rejected": False, "scan_failed": True, "subdir_failed": False}
    subdir_failed = False
    for entry in entries:
        if entry.name.startswith("."):
            continue
        logical_rel = f"algorithm_memory/{subdir_name}/{entry.name}" if subdir_name else f"algorithm_memory/{entry.name}"
        resolved, bad = _resolve_contained(root, entry, warnings, label=logical_rel, within=(("state/", state_dir), ("algorithm_memory/", alg_root)))
        if bad or resolved is None:
            degraded = degraded or bad
            if entry.name == "factor_exploration_coverage.json":
                cov_rejected = True
            elif bad:
                subdir_failed = True
            continue
        is_d, d_bad = _safe_kind(resolved, "dir", warnings, label=logical_rel)
        if d_bad or is_d:
            degraded = degraded or d_bad
            if d_bad:
                subdir_failed = True
            if is_d and collect_subdirs and entry.name not in _NON_POOL_SUBDIRS:
                if (safe_sub := _sanitize_pool_label(entry.name)) is not None:
                    subdirs.append((safe_sub, resolved))
            continue
        is_f, f_bad = _safe_kind(resolved, "file", warnings, label=logical_rel)
        if f_bad or not is_f:
            degraded = degraded or f_bad
            if f_bad and entry.name == "factor_exploration_coverage.json":
                cov_rejected = True
            continue
        if entry.name not in _ALG_KNOWN_FILES:
            continue
        if not (resolved.is_relative_to(alg_root) and resolved.is_relative_to(state_dir)):
            warnings.append(f"Blocked file escaping algorithm_memory/: {logical_rel}")
            degraded = True
            if entry.name == "factor_exploration_coverage.json":
                cov_rejected = True
            continue
        matched_rules: list[_ManifestRule] = []
        if manifest is not None:
            resolved_rel = resolved.relative_to(state_dir).as_posix()
            matched_rules = [rule for rule in manifest.rules if rule.pattern.match(logical_rel) and rule.pattern.match(resolved_rel)]
            if not matched_rules:
                if logical_rel != resolved_rel or entry.name in _ALG_CONTRACT_FILES:
                    warnings.append(f"Blocked file outside dashboard_manifest.json: {logical_rel}")
                    degraded = True
                    if entry.name == "factor_exploration_coverage.json":
                        cov_rejected = True
                continue
            if any(rule.unsupported for rule in matched_rules):
                warnings.append(f"Blocked unsupported file schema in {logical_rel}")
                degraded = True
                if entry.name == "factor_exploration_coverage.json":
                    cov_rejected = True
                continue
        rel = logical_rel
        if entry.suffix.lower() == ".jsonl":
            rows, bad_jl = _read_contained_data(root, resolved, warnings, label=rel, jsonl=True, within=(("state/", state_dir), ("algorithm_memory/", alg_root)))
            degraded = degraded or bad_jl
            if entry.name in ("run_facts.jsonl", "recent_runs.jsonl"):
                for r in rows:
                    rp = _sanitize_pool_label(r.get("pool_id"))
                    entry_pool_hint = entry_pool_hint or rp
                    recent_runs.append({**r, "pool_id": rp or pool_label})
        elif entry.suffix.lower() == ".json":
            payload, bad_js = _read_contained_data(root, resolved, warnings, label=rel, within=(("state/", state_dir), ("algorithm_memory/", alg_root)))
            degraded = degraded or bad_js
            if payload is None:
                if entry.name == "factor_exploration_coverage.json":
                    cov_rejected = True
                continue
            if any(_validate_manifest_file_version(payload, rel, rule, warnings) for rule in matched_rules):
                degraded = True
                if entry.name == "factor_exploration_coverage.json":
                    cov_rejected = True
                continue
            if entry.name == "mainline_anchors.json":
                raw = payload.get("anchors") if isinstance(payload, Mapping) else payload
                if not isinstance(raw, list):
                    degraded = True; warnings.append(f"Invalid anchors structure in {rel}")
                else:
                    for a in raw:
                        if isinstance(a, Mapping):
                            ap = _sanitize_pool_label(a.get("pool_id"))
                            entry_pool_hint = entry_pool_hint or ap
                            anchors.append({**dict(a), "pool_id": ap or pool_label})
                if isinstance(payload, Mapping):
                    for key, expected in (("seen_combo_ids", dict), ("seen_combos", list)):
                        if key not in payload:
                            continue
                        if isinstance(payload[key], expected):
                            anchor_seen_count = len(payload[key])
                            break
                        degraded = True; warnings.append(f"Invalid {key} in {rel}")
            elif entry.name in ("factor_exploration_coverage.json", "exploration_coverage.json", "coverage.json"):
                if not isinstance(payload, Mapping):
                    degraded = True; warnings.append(f"Invalid coverage object in {rel}")
                    if entry.name == "factor_exploration_coverage.json":
                        cov_rejected = True
                elif entry.name == "factor_exploration_coverage.json" and (bad_keys := [k for k in ("eligible_factors", "factor_evidence") if k in payload and not isinstance(payload[k], Mapping)]):
                    degraded = True; cov_rejected = True; warnings.append(f"Invalid {', '.join(bad_keys)} mapping in {rel}")
                else:
                    proj_cov, cov_bad = _project_exploration_coverage(payload, rel, warnings)
                    coverage.update(proj_cov); degraded = degraded or cov_bad
                    if entry.name == "factor_exploration_coverage.json":
                        factor_cov_raw = dict(payload)
                        cov_pool_hint = cov_pool_hint or _sanitize_pool_label(payload.get("stock_pool_suffix"), strip_leading_underscore=True)
            elif entry.name == "factor_semantics.json":
                sem_idx, sem_bad = _extract_semantics_map(payload, rel, warnings)
                degraded = degraded or sem_bad
                semantics = sem_idx
            elif entry.name in ("recent_runs.json", "runs.json"):
                raw = payload.get("runs") if isinstance(payload, Mapping) else payload
                if not isinstance(raw, list):
                    degraded = True; warnings.append(f"Invalid runs list in {rel}")
                else:
                    for r in raw:
                        if isinstance(r, Mapping):
                            rp = _sanitize_pool_label(r.get("pool_id"))
                            entry_pool_hint = entry_pool_hint or rp
                            recent_runs.append({**dict(r), "pool_id": rp or pool_label})
    if anchor_seen_count is not None:
        coverage["seen_combo_count"] = anchor_seen_count
    return {"anchors": anchors, "coverage": coverage, "recent_runs": recent_runs, "degraded": degraded, "subdirs": subdirs, "cov_hint": cov_pool_hint, "entry_hint": entry_pool_hint, "semantics": semantics, "factor_cov": factor_cov_raw, "cov_rejected": cov_rejected, "scan_failed": False, "subdir_failed": subdir_failed}


def _strip_pool_suffix(fid: str, raw_suffix: Any) -> str | None:
    if not isinstance(raw_suffix, str) or not (sfx := raw_suffix.strip()):
        return None
    if not sfx.startswith("_") and fid.endswith(f"_{sfx}") and len(fid) > len(sfx) + 1:
        return fid[:-(len(sfx) + 1)]
    if fid.endswith(sfx) and len(fid) > len(sfx):
        return fid[:-len(sfx)]
    return None


def _lookup_semantics(
    sem_src: _SemanticsIndex | Mapping[str, Any] | None, fid: str, cls_name: str | None, bare_name: str | None,
) -> tuple[Mapping[str, Any] | None, bool]:
    if not sem_src:
        return None, False
    if isinstance(sem_src, Mapping):
        return sem_src.get(fid) or (sem_src.get(cls_name) if cls_name else None) or (sem_src.get(bare_name) if bare_name else None), False
    if fid in sem_src.ambiguous_raw_keys:
        return None, True
    if (hit := sem_src.by_raw_key.get(fid)) is not None:
        return hit, False
    if fid in sem_src.ambiguous_fids:
        return None, True
    if (hit := sem_src.by_fid.get(fid)) is not None:
        return hit, False
    for key in dict.fromkeys(k for k in (cls_name, bare_name) if k):
        if key in sem_src.ambiguous_classes or key in sem_src.ambiguous_raw_keys:
            return None, True
        if (hit := sem_src.by_raw_key.get(key) or sem_src.by_class.get(key)) is not None:
            return hit, False
        if key in sem_src.ambiguous_fids:
            return None, True
        if (hit := sem_src.by_fid.get(key)) is not None:
            return hit, False
    return None, False


def _build_qualified_factor_evidence(
    factor_cov_by_pool: Mapping[str, Mapping[str, Any]],
    root_semantics: _SemanticsIndex | Mapping[str, Mapping[str, Any]] | None,
    pool_semantics: Mapping[str, _SemanticsIndex | Mapping[str, Mapping[str, Any]]],
    *, pool_filter: str | None,
) -> dict[str, Any]:
    target_pools = [pool_filter] if (pool_filter and pool_filter in factor_cov_by_pool) else ([] if pool_filter else sorted(factor_cov_by_pool))
    empty_qfe = {**{k: None for k in _QFE_META_KEYS}, "eligible_factor_count": 0, "factors": []}
    if not target_pools:
        return empty_qfe
    items: list[dict[str, Any]] = []
    meta_src = factor_cov_by_pool[target_pools[0]]
    total_eligible = 0
    for pid in target_pools:
        if not (safe_pid := _sanitize_pool_label(pid)):
            continue
        cov = factor_cov_by_pool[pid]
        if (cnt := _coerce_nonneg_int(cov.get("eligible_factor_count"))) is not None:
            total_eligible += cnt
        ef_map = cov.get("eligible_factors") if isinstance(cov.get("eligible_factors"), Mapping) else {}
        fe_map = cov.get("factor_evidence") if isinstance(cov.get("factor_evidence"), Mapping) else {}
        p_sem = pool_semantics.get(pid)
        raw_sfx = cov.get("stock_pool_suffix")
        for fid in sorted(set(ef_map) | set(fe_map)):
            if not (safe_fid := _safe_identifier(fid)):
                continue
            ef = ef_map.get(fid) if isinstance(ef_map.get(fid), Mapping) else {}
            fe = fe_map.get(fid) if isinstance(fe_map.get(fid), Mapping) else {}
            cls_name = _sanitize_text_or_basename(ef.get("class_name"), allow_basename=False)
            bare_name = _strip_pool_suffix(safe_fid, raw_sfx)
            sem, is_ambig = _lookup_semantics(p_sem, safe_fid, cls_name, bare_name)
            if sem is None and not is_ambig:
                sem, _ = _lookup_semantics(root_semantics, safe_fid, cls_name, bare_name)
            sem = sem or {}
            items.append({"factor_id": safe_fid, "pool_id": safe_pid, "class_name": _sanitize_text_or_basename(ef.get("class_name") or sem.get("class_name"), allow_basename=False), "factor_module": _sanitize_text_or_basename(ef.get("factor_module") or sem.get("factor_module"), allow_basename=False), "quality_tier": _sanitize_text_or_basename(ef.get("quality_tier"), allow_basename=False), "evidence_status": _sanitize_text_or_basename(ef.get("evidence_status") or fe.get("status"), allow_basename=False), **{k: da._finite_float(fe.get(k)) for k in ("ic_lcb90", "annual_sign_consistency", "gross_long_short_ir", "coverage")}, "folds": _project_folds(fe.get("folds")), **{k: _sanitize_text_or_basename(sem.get(k), allow_basename=False) for k in _QFE_SEM_KEYS}})
    raw_ver = meta_src.get("version")
    safe_ver = _coerce_count_or_float(raw_ver) if isinstance(raw_ver, (int, float)) else _sanitize_text_or_basename(raw_ver, allow_basename=False)
    sfx_raw = meta_src.get("stock_pool_suffix")
    safe_sfx = (_sanitize_text_or_basename(sfx_raw, allow_basename=False) if _sanitize_pool_label(sfx_raw, strip_leading_underscore=True) else None) if len(target_pools) == 1 else None
    return {"version": safe_ver, "status": _sanitize_text_or_basename(meta_src.get("status"), allow_basename=False), "updated_at": _sanitize_text_or_basename(meta_src.get("updated_at"), allow_basename=False), "eligible_factor_count": total_eligible or len(items), "stock_pool_suffix": safe_sfx, "factor_evidence_protocol": _project_evidence_protocol(meta_src.get("factor_evidence_protocol")), "factors": items}


def build_harness_algorithms_payload(harness_root: Path | str | None, *, pool_id: str | None = None, default_pool_id: str | None = None) -> dict[str, Any]:
    """Build GET /api/harness/algorithms payload from state/algorithm_memory/."""
    empty_qfe = {**{k: None for k in _QFE_META_KEYS}, "eligible_factor_count": 0, "factors": []}
    unavail = {"qualified_factor_evidence": False, "algorithm_memory": False}
    warnings: list[str] = []
    root, root_bad = _resolve_root(harness_root, warnings)
    if root_bad or root is None:
        return da.json_safe({"harness_attached": harness_root is not None and bool(str(harness_root).strip()), "degraded": True, "warnings": warnings, "contract_mode": "unavailable", "contract_version": None, "pools": [], "mainline_anchors": [], "exploration_coverage": {}, "recent_runs": [], "qualified_factor_evidence": empty_qfe, "availability": unavail})
    db = _load_db_state(root, warnings, warn_missing_db=False)
    if db.contract_mode == "unsupported_old":
        return da.json_safe({"harness_attached": True, "degraded": True, "warnings": warnings, "contract_mode": db.contract_mode, "contract_version": db.contract_version, "pools": [], "mainline_anchors": [], "exploration_coverage": {}, "recent_runs": [], "qualified_factor_evidence": empty_qfe, "availability": unavail})

    state_dir, s_bad = _resolve_contained(root, root / "state", warnings, label="state")
    s_ok, sd_bad = _safe_kind(state_dir, "dir", warnings, label="state")
    degraded, manifest, manifest_bad, alg_root, a_ok, a_bad, ad_bad = s_bad or sd_bad or db.degraded, None, False, None, False, False, False
    if s_ok and state_dir is not None:
        manifest, manifest_bad = _load_dashboard_manifest(root, state_dir, warnings)
        degraded = degraded or manifest_bad
        if db.contract_mode == "view_v1" and manifest is None and not manifest_bad:
            warnings.append("No dashboard_manifest.json declared; reading algorithm_memory files in compatibility mode")
            degraded = True
        alg_root, a_bad = _resolve_contained(root, state_dir / "algorithm_memory", warnings, label="state/algorithm_memory", within=(("state/", state_dir),))
        a_ok, ad_bad = _safe_kind(alg_root, "dir", warnings, label="state/algorithm_memory")
        degraded = degraded or a_bad or ad_bad

    anchors, coverage_by_pool, recent_runs, alg_pools, factor_cov_by_pool, pool_semantics = [], {}, [], set(), {}, {}
    root_semantics: _SemanticsIndex | None = None
    rejected_cov_pools: set[str] = set()
    root_scan_failed, subdir_scan_failed = False, False
    root_pool_label = _sanitize_pool_label(default_pool_id) or (manifest.default_pool_id if manifest else None) or "default"
    manifest_blocked = manifest is not None and manifest.blocked
    if a_ok and alg_root is not None and state_dir is not None and not manifest_blocked:
        s0 = _scan_algorithm_dir(root, state_dir, alg_root, alg_root, pool_label=None, subdir_name=None, warnings=warnings, manifest=manifest, collect_subdirs=True)
        root_scan_failed = s0["scan_failed"]
        subdir_scan_failed = s0["subdir_failed"]
        sub_names = {logical_name for logical_name, _ in s0["subdirs"]}
        db_unique = [sp for p in _collect_pools(db.lineage_rows, db.quals_by_factor) if (sp := _sanitize_pool_label(p)) and sp not in sub_names] if db.db_found else []
        root_pool_label = next((c for c in (_sanitize_pool_label(default_pool_id), manifest.default_pool_id if manifest else None, _sanitize_pool_label(db.meta_default_pool_id), s0["cov_hint"], s0["entry_hint"], db_unique[0] if len(db_unique) == 1 else None) if c), "default")
        for item in (*s0["anchors"], *s0["recent_runs"]):
            item["pool_id"] = root_pool_label
        root_semantics = s0["semantics"]
        scan_entries = [
            (root_pool_label, True, s0),
            *((ln, False, _scan_algorithm_dir(root, state_dir, alg_root, rs, pool_label=ln, subdir_name=ln, warnings=warnings, manifest=manifest)) for ln, rs in s0["subdirs"]),
        ]
        for label, is_root, sx in scan_entries:
            if sx["anchors"] or sx["coverage"] or sx["recent_runs"] or sx["factor_cov"] is not None:
                alg_pools.add(label)
            anchors.extend(sx["anchors"]); recent_runs.extend(sx["recent_runs"]); degraded = degraded or sx["degraded"]
            if sx["coverage"]:
                coverage_by_pool[label] = sx["coverage"]
            if sx["factor_cov"] is not None:
                factor_cov_by_pool[label] = sx["factor_cov"]
            if sx["cov_rejected"] or (not is_root and sx["scan_failed"]):
                rejected_cov_pools.add(label)
            if not is_root and (sx["scan_failed"] or sx["subdir_failed"]):
                subdir_scan_failed = True
            if sx["semantics"] and not is_root:
                pool_semantics[label] = sx["semantics"]
    elif not a_ok and not degraded:
        degraded = True; warnings.append("Missing state/algorithm_memory/ directory")

    pf = _norm_filter(pool_id)
    if pf:
        anchors, recent_runs, cov_out = [a for a in anchors if a.get("pool_id") == pf], [r for r in recent_runs if r.get("pool_id") == pf], coverage_by_pool.get(pf, {})
    else:
        cov_out = next(iter(coverage_by_pool.values())) if len(coverage_by_pool) == 1 else ({"by_pool": coverage_by_pool, **coverage_by_pool.get(root_pool_label, {})} if coverage_by_pool else {})
    qfe = _build_qualified_factor_evidence(factor_cov_by_pool, root_semantics, pool_semantics, pool_filter=pf)
    base_alg_ok = s_ok and not (s_bad or sd_bad or a_bad or ad_bad or manifest_blocked or root_scan_failed) and a_ok
    qfe_available = base_alg_ok and ((pf in factor_cov_by_pool and pf not in rejected_cov_pools) if pf else (bool(factor_cov_by_pool) and not rejected_cov_pools and not subdir_scan_failed))
    return da.json_safe({"harness_attached": True, "degraded": degraded, "warnings": warnings, "contract_mode": db.contract_mode, "contract_version": db.contract_version, "pools": sorted(alg_pools), "mainline_anchors": anchors, "exploration_coverage": cov_out, "recent_runs": recent_runs, "qualified_factor_evidence": qfe, "availability": {"qualified_factor_evidence": qfe_available, "algorithm_memory": base_alg_ok}})
