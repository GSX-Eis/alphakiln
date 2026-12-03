"""Strictly isolated read-only cross-repo plugin for task_manager state (--harness-root)."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import contextlib
import json
import math
from pathlib import Path
import sqlite3
from typing import Any
from urllib.parse import quote

from . import analytics as da

DEFAULT_POOL_ID = "small_cap_9_rules"
SCORE_TIERS: tuple[tuple[str, float, float], ...] = (
    ("elite", 60.0, float("inf")), ("strong", 45.0, 60.0), ("moderate", 30.0, 45.0),
    ("weak", 15.0, 30.0), ("marginal", 0.0, 15.0),
)
SCORE_TIER_NAMES: tuple[str, ...] = tuple(n for n, _, _ in SCORE_TIERS) + ("unscored",)
_LIFECYCLE_STAGES = ("implemented", "aligned", "evaluated", "promoted", "archived")
_QUAL_STATUSES = ("synthesis_eligible", "watch", "pending", "redundant", "rejected", "evidence_blocked")
_LINEAGE_COLS = ("factor_id", "factor_module", "pool_id", "taxonomy_l1", "taxonomy_l2", "factor_family", "duplicate_of", "status", "updated_at")
_QUAL_COLS = ("factor_id", "pool_id", "status", "score", "latest_decision", "duplicate_cluster_id", "representative_factor_id", "max_abs_rank_corr")
_NON_POOL_SUBDIRS = frozenset({"lanes", "runs", "reports", "archive", "tmp"})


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


def _resolve_contained(root: Path, candidate: Path, warnings: list[str], *, label: str | None = None) -> tuple[Path | None, bool]:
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
    return resolved, False


def _read_contained_data(root: Path, candidate: Path, warnings: list[str], *, label: str | None = None, jsonl: bool = False, limit: int = 50) -> tuple[Any, bool]:
    resolved, bad = _resolve_contained(root, candidate, warnings, label=label)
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


def _locate_db(root: Path, state_dir: Path, warnings: list[str]) -> tuple[Path | None, str | None, bool]:
    for fname in ("registries.db", "task_manager.db"):
        resolved, bad = _resolve_contained(root, state_dir / fname, warnings, label=f"state/{fname}")
        if bad:
            return None, None, True
        is_f, f_bad = _safe_kind(resolved, "file", warnings, label=f"state/{fname}")
        if f_bad:
            return None, None, True
        if is_f and resolved is not None:
            return resolved, fname, False
    return None, None, False


def _table_columns(conn: sqlite3.Connection, table: str) -> set[str] | None:
    if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone() is None:
        return None
    return {str(r[1]) for r in conn.execute(f"PRAGMA table_info({table})").fetchall()}


def _open_ro_sqlite(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{quote(str(db_path))}?mode=ro&immutable=1", uri=True, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def _load_db_state(root: Path, warnings: list[str]) -> tuple[bool, str | None, bool, list[dict[str, Any]], dict[str, list[dict[str, Any]]], dict[tuple[str, str], float]]:
    state_dir, s_bad = _resolve_contained(root, root / "state", warnings, label="state")
    s_ok, sd_bad = _safe_kind(state_dir, "dir", warnings, label="state")
    if s_bad or sd_bad or not s_ok or state_dir is None:
        if not s_bad and not sd_bad:
            warnings.append("Missing state/ directory under harness_root")
        return False, None, True, [], {}, {}
    db_path, db_kind, db_bad = _locate_db(root, state_dir, warnings)
    if db_bad or db_path is None:
        if not db_bad:
            warnings.append("No registries.db or task_manager.db found under state/")
        return False, None, True, [], {}, {}

    wal, wal_bad = _resolve_contained(root, db_path.with_name(db_path.name + "-wal"), warnings)
    try:
        if wal is not None and wal.is_file() and wal.stat().st_size > 0:
            warnings.append("Detected non-empty SQLite WAL sidecar; immutable snapshot may lag uncheckpointed writes")
    except OSError as exc:
        warnings.append(f"Could not inspect SQLite WAL sidecar: {type(exc).__name__}")
        wal_bad = True

    degraded, lineage_rows, quals_by_factor, eval_scores = wal_bad, [], {}, {}
    try:
        with contextlib.closing(_open_ro_sqlite(db_path)) as conn:
            lin_cols = _table_columns(conn, "factor_lineage")
            if lin_cols is None or "factor_id" not in lin_cols:
                warnings.append(f"Missing factor_lineage table or factor_id column in {db_kind}")
                degraded = True
            else:
                sel = [c for c in _LINEAGE_COLS if c in lin_cols]
                for r in conn.execute(f"SELECT {', '.join(sel)} FROM factor_lineage ORDER BY factor_id").fetchall():
                    item = {c: (r[c] if c in sel else None) for c in _LINEAGE_COLS}
                    for k in ("factor_id", "factor_module", "pool_id", "taxonomy_l1", "taxonomy_l2", "factor_family"):
                        item[k] = str(item[k] or "").strip()
                    item["duplicate_of"] = str(item["duplicate_of"]).strip() if item["duplicate_of"] else None
                    item["status"] = str(item["status"] or "").strip() or "implemented"
                    item["updated_at"] = str(item["updated_at"] or "").strip() or None
                    lineage_rows.append(item)

            if (q_cols := _table_columns(conn, "factor_pool_qualifications")) and "factor_id" in q_cols:
                sel_q = [c for c in _QUAL_COLS if c in q_cols]
                for r in conn.execute(f"SELECT {', '.join(sel_q)} FROM factor_pool_qualifications").fetchall():
                    if not (fid := str(r["factor_id"] or "").strip()):
                        continue
                    q = {c: (r[c] if c in sel_q else None) for c in _QUAL_COLS}
                    q["factor_id"], q["pool_id"] = fid, str(q["pool_id"] or "").strip()
                    q["status"] = str(q["status"] or "").strip() or "pending"
                    q["score"], q["max_abs_rank_corr"] = da._finite_float(q["score"]), da._finite_float(q["max_abs_rank_corr"])
                    quals_by_factor.setdefault(fid, []).append(q)

            if (e_cols := _table_columns(conn, "evaluation_history")) and {"factor_id", "score"} <= e_cols:
                sel_e = ["factor_id", "score"] + (["pool_id"] if "pool_id" in e_cols else [])
                order = "id DESC" if "id" in e_cols else ("timestamp DESC" if "timestamp" in e_cols else "rowid DESC")
                for r in conn.execute(f"SELECT {', '.join(sel_e)} FROM evaluation_history ORDER BY {order}").fetchall():
                    fid, sc = str(r["factor_id"] or "").strip(), da._finite_float(r["score"])
                    if fid and sc is not None:
                        eval_scores.setdefault((fid, str(r["pool_id"] or "").strip() if "pool_id" in e_cols else ""), sc)
    except (sqlite3.Error, OSError) as exc:
        warnings.append(f"SQLite read error in {db_kind}: {type(exc).__name__}")
        return True, db_kind, True, [], {}, {}
    return True, db_kind, degraded, lineage_rows, quals_by_factor, eval_scores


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


def _read_status_summary(root: Path, warnings: list[str]) -> tuple[dict[str, Any] | None, bool]:
    state_dir, s_bad = _resolve_contained(root, root / "state", warnings, label="state")
    s_ok, sd_bad = _safe_kind(state_dir, "dir", warnings, label="state")
    if s_bad or sd_bad or not s_ok or state_dir is None:
        return None, bool(s_bad or sd_bad)
    payload, degraded = _read_contained_data(root, state_dir / "status.json", warnings, label="state/status.json")
    if payload is None:
        return None, degraded
    if not isinstance(payload, Mapping):
        warnings.append("Invalid JSON in state/status.json: expected object")
        return None, True
    return dict(payload), degraded


def inspect_harness_root(harness_root: Path | str | None) -> dict[str, Any]:
    """Lightweight read-only preflight inspection of --harness-root."""
    warnings: list[str] = []
    root, root_bad = _resolve_root(harness_root, warnings)
    db_found, degraded = False, root_bad
    if root is not None:
        db_found, _dk, db_deg, *_ = _load_db_state(root, warnings)
        _st, st_bad = _read_status_summary(root, warnings)
        degraded = degraded or db_deg or st_bad
    attached = harness_root is not None and bool(str(harness_root).strip())
    return {"harness_attached": attached, "harness_root": str(root) if root is not None else (str(harness_root) if attached else None), "harness_db_found": db_found, "harness_degraded": degraded}


def build_harness_overview_payload(harness_root: Path | str | None, *, pool_id: str | None = None) -> dict[str, Any]:
    """Build GET /api/harness/overview payload."""
    warnings: list[str] = []
    root, root_bad = _resolve_root(harness_root, warnings)
    if root_bad or root is None:
        return da.json_safe({"harness_attached": harness_root is not None and bool(str(harness_root).strip()), "degraded": True, "warnings": warnings, "db_found": False, "db_kind": None, "total_factors": 0, "lifecycle_funnel": {s: 0 for s in _LIFECYCLE_STAGES}, "pools": [], "pool_qualifications": {s: 0 for s in _QUAL_STATUSES}, "pool_qualifications_by_pool": {}, "status_summary": None})
    db_found, db_kind, degraded, lineage_rows, quals_by_factor, eval_scores = _load_db_state(root, warnings)
    status_summary, status_bad = _read_status_summary(root, warnings)
    pf = _norm_filter(pool_id)
    enriched = _enrich_lineage(lineage_rows, quals_by_factor, eval_scores, pool_filter=pf)
    funnel = {stage: 0 for stage in _LIFECYCLE_STAGES}
    for row in enriched:
        st = str(row.get("status") or "implemented")
        funnel[st] = funnel.get(st, 0) + 1
    qual_dist, by_pool = {st: 0 for st in _QUAL_STATUSES}, {}
    for q in (q for qs in quals_by_factor.values() for q in qs):
        qpid, qst = str(q.get("pool_id") or ""), str(q.get("status") or "pending")
        if pf and qpid != pf:
            continue
        qual_dist[qst] = qual_dist.get(qst, 0) + 1
        if qpid:
            b = by_pool.setdefault(qpid, {st: 0 for st in _QUAL_STATUSES})
            b[qst] = b.get(qst, 0) + 1
    return da.json_safe({"harness_attached": True, "degraded": degraded or status_bad, "warnings": warnings, "db_found": db_found, "db_kind": db_kind, "total_factors": len(enriched), "lifecycle_funnel": funnel, "pools": _collect_pools(lineage_rows, quals_by_factor), "pool_qualifications": qual_dist, "pool_qualifications_by_pool": by_pool, "status_summary": status_summary})


def build_harness_lineage_payload(harness_root: Path | str | None, *, pool_id: str | None = None, taxonomy_l1: str | None = None, status: str | None = None, search: str | None = None) -> dict[str, Any]:
    """Build GET /api/harness/lineage payload with exact intersection filtering."""
    warnings: list[str] = []
    root, root_bad = _resolve_root(harness_root, warnings)
    if root_bad or root is None:
        return da.json_safe({"harness_attached": harness_root is not None and bool(str(harness_root).strip()), "degraded": True, "warnings": warnings, "factors": [], "total_count": 0, "pools": [], "taxonomy_l1_values": [], "statuses": []})
    _df, _dk, degraded, lineage_rows, quals_by_factor, eval_scores = _load_db_state(root, warnings)
    pf, tf, sf, qf = _norm_filter(pool_id), _norm_filter(taxonomy_l1, lower=True), _norm_filter(status, lower=True), _norm_filter(search, lower=True, skip_all=False)
    filtered = [
        row for row in _enrich_lineage(lineage_rows, quals_by_factor, eval_scores, pool_filter=pf)
        if (tf is None or str(row.get("taxonomy_l1") or "").strip().lower() == tf)
        and (sf is None or str(row.get("status") or "").strip().lower() == sf)
        and (qf is None or qf in " ".join(str(row.get(k) or "") for k in ("factor_id", "factor_module", "factor_family", "taxonomy_l1", "taxonomy_l2", "duplicate_of")).lower())
    ]
    return da.json_safe({"harness_attached": True, "degraded": degraded, "warnings": warnings, "factors": filtered, "total_count": len(filtered), "pools": _collect_pools(lineage_rows, quals_by_factor), "taxonomy_l1_values": sorted({str(r["taxonomy_l1"]) for r in lineage_rows if r.get("taxonomy_l1")}), "statuses": sorted({str(r["status"]) for r in lineage_rows if r.get("status")})})


def build_harness_coverage_payload(harness_root: Path | str | None, *, pool_id: str | None = None) -> dict[str, Any]:
    """Build GET /api/harness/coverage payload (Taxonomy L1/L2 x Score Tier + family summary)."""
    warnings: list[str] = []
    root, root_bad = _resolve_root(harness_root, warnings)
    if root_bad or root is None:
        return da.json_safe({"harness_attached": harness_root is not None and bool(str(harness_root).strip()), "degraded": True, "warnings": warnings, "score_tiers": list(SCORE_TIER_NAMES), "taxonomy_l1_values": [], "matrix": [], "cells": [], "family_summary": []})
    _df, _dk, degraded, lineage_rows, quals_by_factor, eval_scores = _load_db_state(root, warnings)
    buckets, l1_tier, families = {}, {}, {}
    for row in _enrich_lineage(lineage_rows, quals_by_factor, eval_scores, pool_filter=_norm_filter(pool_id)):
        l1, l2 = str(row.get("taxonomy_l1") or "") or "(unclassified)", str(row.get("taxonomy_l2") or "")
        tier, is_dup, is_prom = str(row.get("score_tier") or "unscored"), bool(row.get("duplicate_of")), str(row.get("status") or "") == "promoted"
        cell = buckets.setdefault((l1, l2), {"taxonomy_l1": l1, "taxonomy_l2": l2, "total": 0, "counts": {t: 0 for t in SCORE_TIER_NAMES}, "promoted_count": 0, "duplicate_count": 0})
        cell["total"], cell["counts"][tier], cell["promoted_count"], cell["duplicate_count"] = cell["total"] + 1, cell["counts"].get(tier, 0) + 1, cell["promoted_count"] + int(is_prom), cell["duplicate_count"] + int(is_dup)
        l1_tier[(l1, tier)] = l1_tier.get((l1, tier), 0) + 1
        fam_name = str(row.get("factor_family") or "") or str(row.get("factor_id") or "(unassigned)")
        fam = families.setdefault((fam_name, l1, l2), {"factor_family": fam_name, "taxonomy_l1": l1, "taxonomy_l2": l2, "total": 0, "unique_count": 0, "duplicate_count": 0, "promoted_count": 0, "representative_factors": [], "tier_counts": {t: 0 for t in SCORE_TIER_NAMES}})
        fam["total"], fam["unique_count"], fam["duplicate_count"], fam["promoted_count"], fam["tier_counts"][tier] = fam["total"] + 1, fam["unique_count"] + int(not is_dup), fam["duplicate_count"] + int(is_dup), fam["promoted_count"] + int(is_prom), fam["tier_counts"].get(tier, 0) + 1
        if not is_dup and row.get("factor_id"):
            fam["representative_factors"].append(str(row["factor_id"]))
    l1_values = sorted({k[0] for k in buckets})
    return da.json_safe({"harness_attached": True, "degraded": degraded, "warnings": warnings, "score_tiers": list(SCORE_TIER_NAMES), "taxonomy_l1_values": l1_values, "matrix": [buckets[k] for k in sorted(buckets)], "cells": [{"taxonomy_l1": l1, "score_tier": t, "count": l1_tier.get((l1, t), 0)} for l1 in l1_values for t in SCORE_TIER_NAMES], "family_summary": sorted(families.values(), key=lambda f: (-f["total"], f["factor_family"]))})


def _coerce_nonneg_int(val: Any) -> int | None:
    return val if isinstance(val, int) and not isinstance(val, bool) and val >= 0 else None


def _scan_algorithm_dir(root: Path, alg_dir: Path, *, pool_label: str, warnings: list[str], collect_subdirs: bool = False) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]], bool, list[Path]]:
    anchors, coverage, recent_runs, degraded, subdirs = [], {}, [], False, []
    anchor_seen_count: int | None = None
    try:
        entries = sorted(alg_dir.iterdir(), key=lambda p: p.name)
    except OSError as exc:
        warnings.append(f"Unreadable algorithm_memory directory: {type(exc).__name__}")
        return anchors, coverage, recent_runs, True, subdirs
    for entry in entries:
        if entry.name.startswith("."):
            continue
        rel = f"algorithm_memory/{pool_label}/{entry.name}" if pool_label != DEFAULT_POOL_ID else f"algorithm_memory/{entry.name}"
        resolved, bad = _resolve_contained(root, entry, warnings, label=rel)
        if bad or resolved is None:
            degraded = degraded or bad
            continue
        is_d, d_bad = _safe_kind(resolved, "dir", warnings, label=rel)
        if d_bad or is_d:
            degraded = degraded or d_bad
            if is_d and collect_subdirs and entry.name not in _NON_POOL_SUBDIRS:
                subdirs.append(resolved)
            continue
        is_f, f_bad = _safe_kind(resolved, "file", warnings, label=rel)
        if f_bad or not is_f:
            degraded = degraded or f_bad
            continue
        if entry.suffix.lower() == ".jsonl":
            rows, bad_jl = _read_contained_data(root, entry, warnings, label=rel, jsonl=True)
            degraded = degraded or bad_jl
            if entry.name in ("run_facts.jsonl", "recent_runs.jsonl"):
                recent_runs.extend({"pool_id": str(r.get("pool_id") or pool_label), **r} for r in rows)
        elif entry.suffix.lower() == ".json":
            payload, bad_js = _read_contained_data(root, entry, warnings, label=rel)
            degraded = degraded or bad_js
            if payload is None:
                continue
            if entry.name == "mainline_anchors.json":
                raw = payload.get("anchors") if isinstance(payload, Mapping) else payload
                if not isinstance(raw, list):
                    degraded = True; warnings.append(f"Invalid anchors structure in {rel}")
                else:
                    anchors.extend({"pool_id": str(a.get("pool_id") or pool_label), **dict(a)} for a in raw if isinstance(a, Mapping))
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
                else:
                    for k, v in payload.items():
                        if k == "seen_combo_count" and _coerce_nonneg_int(v) is None:
                            degraded = True; warnings.append(f"Invalid seen_combo_count in {rel}")
                        else:
                            coverage[k] = v
            elif entry.name in ("recent_runs.json", "runs.json"):
                raw = payload.get("runs") if isinstance(payload, Mapping) else payload
                if not isinstance(raw, list):
                    degraded = True; warnings.append(f"Invalid runs list in {rel}")
                else:
                    recent_runs.extend({"pool_id": str(r.get("pool_id") or pool_label), **dict(r)} for r in raw if isinstance(r, Mapping))
    if anchor_seen_count is not None:
        coverage["seen_combo_count"] = anchor_seen_count
    return anchors, coverage, recent_runs, degraded, subdirs


def build_harness_algorithms_payload(harness_root: Path | str | None, *, pool_id: str | None = None) -> dict[str, Any]:
    """Build GET /api/harness/algorithms payload from state/algorithm_memory/."""
    warnings: list[str] = []
    root, root_bad = _resolve_root(harness_root, warnings)
    if root_bad or root is None:
        return da.json_safe({"harness_attached": harness_root is not None and bool(str(harness_root).strip()), "degraded": True, "warnings": warnings, "pools": [], "mainline_anchors": [], "exploration_coverage": {}, "recent_runs": []})
    state_dir, s_bad = _resolve_contained(root, root / "state", warnings, label="state")
    s_ok, sd_bad = _safe_kind(state_dir, "dir", warnings, label="state")
    degraded, alg_root, a_ok = s_bad or sd_bad, None, False
    if s_ok and state_dir is not None:
        alg_root, a_bad = _resolve_contained(root, state_dir / "algorithm_memory", warnings, label="state/algorithm_memory")
        a_ok, ad_bad = _safe_kind(alg_root, "dir", warnings, label="state/algorithm_memory")
        degraded = degraded or a_bad or ad_bad

    anchors, coverage_by_pool, recent_runs, alg_pools = [], {}, [], set()
    if a_ok and alg_root is not None:
        a0, c0, r0, d0, subdirs = _scan_algorithm_dir(root, alg_root, pool_label=DEFAULT_POOL_ID, warnings=warnings, collect_subdirs=True)
        anchors.extend(a0); recent_runs.extend(r0); degraded = degraded or d0
        if c0:
            coverage_by_pool[DEFAULT_POOL_ID] = c0
        if a0 or c0 or r0:
            alg_pools.add(DEFAULT_POOL_ID)
        for res_sub in subdirs:
            alg_pools.add(res_sub.name)
            ax, cx, rx, dx, _ = _scan_algorithm_dir(root, res_sub, pool_label=res_sub.name, warnings=warnings)
            anchors.extend(ax); recent_runs.extend(rx); degraded = degraded or dx
            if cx:
                coverage_by_pool[res_sub.name] = cx
    elif not degraded:
        degraded = True
        warnings.append("Missing state/algorithm_memory/ directory")

    pf = _norm_filter(pool_id)
    if pf:
        anchors, recent_runs = [a for a in anchors if a.get("pool_id") == pf], [r for r in recent_runs if r.get("pool_id") == pf]
        cov_out = coverage_by_pool.get(pf, {})
    else:
        cov_out = next(iter(coverage_by_pool.values())) if len(coverage_by_pool) == 1 else ({"by_pool": coverage_by_pool, **coverage_by_pool.get(DEFAULT_POOL_ID, {})} if coverage_by_pool else {})
    return da.json_safe({"harness_attached": True, "degraded": degraded, "warnings": warnings, "pools": sorted(alg_pools), "mainline_anchors": anchors, "exploration_coverage": cov_out, "recent_runs": recent_runs})
