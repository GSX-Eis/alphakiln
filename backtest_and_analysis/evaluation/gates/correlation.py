"""Read-only pool factor correlation check (max_pool_correlation) reusing daily Spearman."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import csv
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import re
from types import MappingProxyType
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from backtest_and_analysis.evaluation.daily_spearman import (
    DEFAULT_MIN_COMMON_ENTITIES, DEFAULT_MIN_VALID_PERIODS, DailyCrossSectionalSpearmanAccumulator,
)
from utils.duckdb_results_writer import connect_read_only_with_retry

from .schema import (
    GateValidationError, GateWindow, _ISO_DATE_RE, _SHA256_RE, _SQL_IDENT_RE, _file_sha256,
    _find_nonempty_wal, _opt_sha256, _parse_ic, _req_int, _req_mapping, _req_str,
)

SUPPORTED_CORR_KINDS = frozenset({
    "duckdb_factor_values", "duckdb_market_factor_values", "factor_panel_json", "factor_panel_csv",
})
CORRELATION_MODE = "daily_cross_sectional_spearman"
_CORR_ERRORS = (
    OSError, UnicodeDecodeError, csv.Error, json.JSONDecodeError,
    ValueError, TypeError, OverflowError, LookupError, duckdb.Error,
)
_DATE_COLS = ("date", "timestamp_utc", "signal_timestamp", "trade_date")
_ENTITY_COLS = ("stock_code", "instrument_id", "entity", "code", "asset", "symbol")
_FACTOR_COLS = ("factor_name", "factor_id", "factor_identity_hash", "factor")
_VALUE_COLS = ("factor_value", "value")
_ALLOWED_CORR_KEYS = frozenset({
    "kind", "path", "candidate_factor", "reference_factors", "pool_id", "sha256",
    "table", "frequency", "session_view", "slot_id", "min_common_entities",
    "min_valid_periods", "factor_identity_hashes",
})
_ISO_TS_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d{1,9})?)?(?:Z|[+-]\d{2}:?\d{2})?$",
    re.IGNORECASE,
)


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise GateValidationError(msg)


@dataclass(frozen=True)
class CorrelationRefV2:
    kind: str
    path: str
    candidate_factor: str
    reference_factors: tuple[str, ...] = ()
    pool_id: str = "default"
    sha256: str | None = None
    table: str | None = None
    frequency: str | None = None
    session_view: str | None = None
    slot_id: str | None = None
    min_common_entities: int = DEFAULT_MIN_COMMON_ENTITIES
    min_valid_periods: int = DEFAULT_MIN_VALID_PERIODS
    factor_identity_hashes: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        kind = _req_str(self.kind, "inputs.correlation_ref.kind")
        _check(kind in SUPPORTED_CORR_KINDS, f"unsupported correlation_ref.kind: {kind!r}")
        cand = _req_str(self.candidate_factor, "inputs.correlation_ref.candidate_factor")
        _check(
            isinstance(self.reference_factors, (list, tuple)) and not isinstance(self.reference_factors, (str, bytes)),
            "inputs.correlation_ref.reference_factors must be a list of strings",
        )
        refs = tuple(sorted({_req_str(x, "reference_factors[]") for x in self.reference_factors} - {cand}))
        def_tbl = "market_factor_values" if kind == "duckdb_market_factor_values" else "factor_values"
        tbl = def_tbl if self.table is None else _req_str(self.table, "inputs.correlation_ref.table")
        _check(bool(_SQL_IDENT_RE.fullmatch(tbl)), f"unsafe DuckDB table identifier: {tbl!r}")
        _check(isinstance(self.factor_identity_hashes, Mapping), "factor_identity_hashes must be a mapping")
        valid_t, norm_h = {cand, *refs}, {}
        for fk, fv in self.factor_identity_hashes.items():
            fk_s = _req_str(fk, "factor_identity_hashes key")
            _check(fk_s in valid_t, f"factor_identity_hashes key {fk_s!r} not in targets")
            fv_s = _opt_sha256(fv, f"inputs.correlation_ref.factor_identity_hashes[{fk_s}]")
            _check(fv_s is not None, f"factor_identity_hashes[{fk_s}] must be a non-null sha256")
            norm_h[fk_s] = fv_s  # type: ignore[assignment]
        for attr, val in (
            ("kind", kind), ("path", _req_str(self.path, "inputs.correlation_ref.path")), ("candidate_factor", cand),
            ("reference_factors", refs), ("pool_id", _req_str(self.pool_id, "inputs.correlation_ref.pool_id")),
            ("sha256", _opt_sha256(self.sha256, "inputs.correlation_ref.sha256")), ("table", tbl),
            ("min_common_entities", _req_int(self.min_common_entities, "min_common_entities", minimum=2)),
            ("min_valid_periods", _req_int(self.min_valid_periods, "min_valid_periods", minimum=1)),
            ("factor_identity_hashes", MappingProxyType(norm_h)),
        ):
            object.__setattr__(self, attr, val)
        for attr in ("frequency", "session_view", "slot_id"):
            if (val := getattr(self, attr)) is not None:
                object.__setattr__(self, attr, _req_str(val, f"inputs.correlation_ref.{attr}"))


@dataclass(frozen=True)
class PoolCorrelationResult:
    max_abs_corr: float | None
    most_correlated_factor: str | None
    reference_pool_identity: dict[str, Any]
    per_factor_summary: dict[str, dict[str, Any]] = field(default_factory=dict)
    blocked_reason: str | None = None
    blocked_detail: str | None = None
    indeterminate_reason: str | None = None
    unestimable_factors: tuple[str, ...] = ()
    observed_max_abs_corr: float | None = None

    def to_details(self) -> dict[str, Any]:
        d = {
            "reference_pool_identity": self.reference_pool_identity,
            "most_correlated_factor": self.most_correlated_factor,
            "observed_max_abs_corr": self.observed_max_abs_corr,
            "unestimable_factors": list(self.unestimable_factors),
            "per_factor_summary": self.per_factor_summary,
        }
        return {**d, "detail": self.blocked_detail} if self.blocked_detail is not None else d


def parse_correlation_ref_v2(raw: Any) -> CorrelationRefV2:
    m = _req_mapping(raw, "inputs.correlation_ref")
    _check(not (extra := sorted(set(m) - _ALLOWED_CORR_KEYS)), f"unknown correlation_ref fields: {extra}")
    kind = _req_str(m.get("kind"), "inputs.correlation_ref.kind")
    path = _req_str(m.get("path"), "inputs.correlation_ref.path")
    cand = _req_str(m.get("candidate_factor"), "inputs.correlation_ref.candidate_factor")
    raw_refs = m["reference_factors"] if "reference_factors" in m else ()
    _check(
        isinstance(raw_refs, (list, tuple)) and not isinstance(raw_refs, (str, bytes)),
        "inputs.correlation_ref.reference_factors must be a list of strings",
    )
    kw: dict[str, Any] = {
        **{k: m[k] for k in ("sha256", "table", "frequency", "session_view", "slot_id") if k in m},
        **{k: m[k] for k in ("pool_id", "min_common_entities", "min_valid_periods") if m.get(k) is not None},
    }
    if "factor_identity_hashes" in m:
        kw["factor_identity_hashes"] = _req_mapping(
            m["factor_identity_hashes"], "inputs.correlation_ref.factor_identity_hashes",
        )
    return CorrelationRefV2(kind=kind, path=path, candidate_factor=cand, reference_factors=tuple(raw_refs), **kw)


def build_reference_pool_identity(
    ref: CorrelationRefV2 | None, window: GateWindow | None, *, source_sha256: str | None = None,
    resolved_identities: Mapping[str, str | None] | None = None,
) -> dict[str, Any]:
    """Build deterministic audit identity metadata for the reference factor pool."""
    win_d = {"start": window.start, "end": window.end, "period": window.period} if window else {
        "start": None, "end": None, "period": None,
    }
    refs = list(ref.reference_factors) if ref else []
    set_sha = hashlib.sha256(json.dumps(
        {"pool_id": ref.pool_id, "reference_factors": refs}, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")).hexdigest() if ref else None
    res_ids = None if (ref is None or resolved_identities is None) else dict(resolved_identities)
    return {
        "pool_id": ref.pool_id if ref else None, "candidate_factor": ref.candidate_factor if ref else None,
        "reference_factors": refs, "reference_set_sha256": set_sha, "source_kind": ref.kind if ref else None,
        "source_sha256": source_sha256, "window": win_d, "correlation_mode": CORRELATION_MODE,
        "min_common_entities": ref.min_common_entities if ref else DEFAULT_MIN_COMMON_ENTITIES,
        "min_valid_periods": ref.min_valid_periods if ref else DEFAULT_MIN_VALID_PERIODS,
        "resolved_factor_identities": res_ids,
    }


def _pick_col(cols: set[str] | Sequence[str], candidates: tuple[str, ...]) -> str | None:
    col_set = set(cols)
    return next((c for c in candidates if c in col_set), None)


def _parse_panel_ts(raw_ts: Any) -> tuple[int, str, bool, int | None] | None:
    if isinstance(raw_ts, date) and not isinstance(raw_ts, datetime):
        day = raw_ts.isoformat()
        return int(pd.Timestamp(day, tz="UTC").as_unit("ns").value), day, True, None
    if isinstance(raw_ts, datetime):
        ts = pd.Timestamp(raw_ts)
    elif isinstance(raw_ts, str) and (s := raw_ts.strip()):
        if _ISO_DATE_RE.fullmatch(s):
            try:
                day = date.fromisoformat(s).isoformat()
                return int(pd.Timestamp(day, tz="UTC").as_unit("ns").value), day, True, None
            except ValueError:
                return None
        if not _ISO_TS_RE.fullmatch(s):
            return None
        try:
            ts = pd.Timestamp(s)
        except (ValueError, OverflowError):
            return None
    else:
        return None
    if ts.tzinfo is not None:
        ts_u = ts.tz_convert("UTC")
        ns = int(ts_u.as_unit("ns").value)
        return ns, ts_u.strftime("%Y-%m-%d"), False, ns
    return int(ts.as_unit("ns").value), ts.strftime("%Y-%m-%d"), False, None


def _split_decision(
    day: str, ts_utc_ns: int | None, is_date_only: bool, te_bound: Any, os_bound: Any, seg: str,
) -> str:
    if seg not in ("is", "train", "oos") or (te_bound is None and os_bound is None):
        return "keep"
    is_tr = seg in ("is", "train")
    for bound, is_te in ((te_bound, True), (os_bound, False)):
        if bound is None:
            continue
        if bound.kind == "utc":
            if not is_date_only and ts_utc_ns is not None:
                b_ns = (
                    bound.ns_val if getattr(bound, "ns_val", None) is not None
                    else int(pd.Timestamp(bound.dt_val).tz_convert("UTC").as_unit("ns").value)
                )
                ok = (ts_utc_ns <= b_ns if is_te else ts_utc_ns < b_ns) if is_tr else (
                    ts_utc_ns > b_ns if is_te else ts_utc_ns >= b_ns
                )
                if not ok:
                    return "drop"
            elif (is_tr and day > bound.date_val) or (not is_tr and day < bound.date_val):
                return "drop"
            elif day == bound.date_val or (not is_date_only and ts_utc_ns is None):
                return "indeterminate"
        else:
            ok = (day <= bound.date_val if is_te else day < bound.date_val) if is_tr else (
                day > bound.date_val if is_te else day >= bound.date_val)
            if not ok:
                return "drop"
    return "keep"


def _blk(ident: dict[str, Any], reason: str, detail: str | None = None) -> PoolCorrelationResult:
    return PoolCorrelationResult(None, None, ident, blocked_reason=reason, blocked_detail=detail)


def _tabular_match(
    fid: str, hash_val: str | None, fc: str, has_hash_col: bool,
    targets: Sequence[str], exp_hashes: Mapping[str, str],
) -> int | None:
    for idx, t in enumerate(targets):
        if t in exp_hashes:
            if hash_val == exp_hashes[t] and (fid == t or hash_val == t):
                return idx
        elif has_hash_col and _SHA256_RE.fullmatch(t) and fc != "factor_identity_hash":
            if hash_val == t or fid == t:
                return idx
        elif fid == t:
            return idx
    return None


def _read_tabular(
    raw_bytes: bytes, ref: CorrelationRefV2, window: GateWindow, targets: Sequence[str],
    te_bound: Any, os_bound: Any, seg: str,
) -> tuple[list[tuple[int, str, int, float]], str | None, str | None, dict[str, str | None] | None]:
    text = raw_bytes.decode("utf-8")
    if ref.kind == "factor_panel_csv":
        reader = csv.DictReader(io.StringIO(text, newline=""))
        cols, records = list(reader.fieldnames or ()), reader
    else:
        payload = json.loads(text)
        records = payload.get("rows") if isinstance(payload, Mapping) else payload
        if not isinstance(records, list):
            return [], "invalid_factor_panel_json", None, None
        if not records:
            if ref.factor_identity_hashes:
                return [], "missing_required_columns", None, None
            return [], None, None, None
        cols = list(records[0].keys()) if isinstance(records[0], Mapping) else []
    col_set = set(cols)
    dc, ec, fc, vc = (_pick_col(cols, c) for c in (_DATE_COLS, _ENTITY_COLS, _FACTOR_COLS, _VALUE_COLS))
    filters = [(k, v) for k, v in (
        ("frequency", ref.frequency), ("session_view", ref.session_view), ("slot_id", ref.slot_id),
    ) if v is not None]
    has_hash_col = "factor_identity_hash" in col_set
    if not all((dc, ec, fc, vc)) or any(cname not in col_set for cname, _ in filters) or (
        ref.factor_identity_hashes and not has_hash_col
    ):
        return [], "missing_required_columns", None, None
    assert dc and ec and fc and vc
    rows: list[tuple[int, str, int, float]] = []
    seen: set[tuple[int, str, int]] = set()
    seen_hashes: dict[str, set[str]] = {t: set() for t in targets}
    for rec in records:
        if not isinstance(rec, Mapping):
            return [], "invalid_factor_panel_row", None, None
        if (parsed := _parse_panel_ts(rec.get(dc))) is None:
            return [], "invalid_date_value", None, None
        ts_ns, day, is_date_only, ts_utc_ns = parsed
        if not (window.start <= day <= window.end):
            continue
        dec = _split_decision(day, ts_utc_ns, is_date_only, te_bound, os_bound, seg)
        if dec == "indeterminate":
            return [], None, "split_coverage_unverified", None
        if dec == "drop" or any(str(rec.get(c) or "").strip() != rv for c, rv in filters):
            continue
        fid, ent = str(rec.get(fc) or "").strip(), str(rec.get(ec) or "").strip()
        hval = str(rec.get("factor_identity_hash") or "").strip() if has_hash_col else None
        if not ent:
            continue
        fidx = _tabular_match(fid, hval, fc, has_hash_col, targets, ref.factor_identity_hashes)
        if fidx is None:
            continue
        ok_v, val = _parse_ic(rec.get(vc))
        if not ok_v:
            return [], "invalid_factor_value", None, None
        if math.isfinite(val):
            if has_hash_col:
                if not hval:
                    return [], "ambiguous_factor_identity", None, None
                t_key = targets[fidx]
                seen_hashes[t_key].add(hval)
                if len(seen_hashes[t_key]) > 1:
                    return [], "ambiguous_factor_identity", None, None
            obs_key = (ts_ns, ent, fidx)
            if obs_key in seen:
                return [], "duplicate_factor_observation", None, None
            seen.add(obs_key)
            rows.append((*obs_key, val))
    res_ids = {t: (next(iter(seen_hashes[t])) if seen_hashes[t] else None) for t in targets} if has_hash_col else None
    return rows, None, None, res_ids


def _duckdb_target_pred(
    t: str, fc: str, has_hash_col: bool, exp_hashes: Mapping[str, str],
) -> tuple[str, list[Any]]:
    if t in exp_hashes:
        return (
            f'(fv."factor_identity_hash" = ? AND (fv."{fc}" = ? OR fv."factor_identity_hash" = ?))',
            [exp_hashes[t], t, t],
        )
    if has_hash_col and _SHA256_RE.fullmatch(t) and fc != "factor_identity_hash":
        return f'(fv."factor_identity_hash" = ? OR fv."{fc}" = ?)', [t, t]
    return f'fv."{fc}" = ?', [t]


def _duckdb_time_bounds_sql(
    dc: str, dc_type: str, window: GateWindow, te_bound: Any, os_bound: Any, seg: str,
) -> tuple[str, list[str], list[Any], list[str]]:
    is_ts = "TIMESTAMP" in dc_type.upper()
    wheres, params, cutoff_dates = [], [], []
    is_tr = seg in ("is", "train")
    if is_ts:
        t_ns_expr = f'epoch_ns(fv."{dc}")'
        start_ns = int(pd.Timestamp(f"{window.start}T00:00:00Z").as_unit("ns").value)
        end_next = (date.fromisoformat(window.end) + timedelta(days=1)).isoformat()
        end_ns = int(pd.Timestamp(f"{end_next}T00:00:00Z").as_unit("ns").value)
        wheres.append(f"{t_ns_expr} >= ? AND {t_ns_expr} < ?")
        params.extend([start_ns, end_ns])
    else:
        t_ns_expr = f'epoch_ns(CAST(fv."{dc}" AS TIMESTAMP))'
        wheres.append(f'fv."{dc}" BETWEEN CAST(? AS DATE) AND CAST(? AS DATE)')
        params.extend([window.start, window.end])
    for b, is_te in ((te_bound, True), (os_bound, False)) if seg in ("is", "train", "oos") else ():
        if b is None:
            continue
        if is_ts and b.kind == "utc":
            b_ns = (
                b.ns_val if getattr(b, "ns_val", None) is not None
                else int(pd.Timestamp(b.dt_val).tz_convert("UTC").as_unit("ns").value)
            )
            op = ("<=" if is_te else "<") if is_tr else (">" if is_te else ">=")
            wheres.append(f"{t_ns_expr} {op} ?")
            params.append(b_ns)
        elif is_ts:
            b_cut = (date.fromisoformat(b.date_val) + timedelta(days=1)).isoformat() if is_te else b.date_val
            b_ns = int(pd.Timestamp(f"{b_cut}T00:00:00Z").as_unit("ns").value)
            wheres.append(f'{t_ns_expr} {"<" if is_tr else ">="} ?')
            params.append(b_ns)
        elif b.kind == "utc":
            wheres.append(f'fv."{dc}" {"<" if is_tr else ">"} CAST(? AS DATE)')
            params.append(b.date_val)
            if window.start <= b.date_val <= window.end:
                cutoff_dates.append(b.date_val)
        else:
            op = ("<=" if is_te else "<") if is_tr else (">" if is_te else ">=")
            wheres.append(f'fv."{dc}" {op} CAST(? AS DATE)')
            params.append(b.date_val)
    return t_ns_expr, wheres, params, cutoff_dates


def _read_duckdb_panel(
    ref: CorrelationRefV2, resolved: Path, joined: Path, window: GateWindow,
    targets: Sequence[str], sha: str, te_bound: Any, os_bound: Any, seg: str,
) -> tuple[list[tuple[int, str, int, float]], str | None, str | None, str | None, dict[str, str | None]]:
    conn = None
    try:
        conn = connect_read_only_with_retry(resolved, allow_labels=True)
        conn.execute("SET TimeZone = 'UTC'")
        tbl_types = [
            r[0] for r in conn.execute(
                "SELECT table_type FROM information_schema.tables "
                "WHERE table_name = ? AND table_schema NOT IN ('information_schema', 'pg_catalog')",
                [ref.table],
            ).fetchall()
        ]
        if any(t != "BASE TABLE" for t in tbl_types):
            return [], "evidence_unfrozen_view", f"table {ref.table!r} is not a materialized BASE TABLE", None, {}
        info = conn.execute(f'PRAGMA table_info("{ref.table}")').fetchall()
        if not info:
            return [], "evidence_table_not_found", f"table {ref.table!r} not found", None, {}
        col_types = {str(r[1]): str(r[2]) for r in info}
        cols = set(col_types)
        if ref.kind == "duckdb_market_factor_values":
            dc, ec, vc = "timestamp_utc", "instrument_id", "factor_value"
            fc = "factor_id" if "factor_id" in cols else (
                "factor_identity_hash" if "factor_identity_hash" in cols else "factor_id"
            )
        else:
            dc = _pick_col(cols, ("date", "timestamp_utc")) or "date"
            ec = _pick_col(cols, ("stock_code", "instrument_id")) or "stock_code"
            fc = _pick_col(cols, ("factor_name", "factor_id")) or "factor_name"
            vc = "factor_value"
        req_cols = {dc, ec, fc, vc}
        if not req_cols.issubset(cols):
            return [], "missing_required_columns", f"missing {sorted(req_cols - cols)}", None, {}
        has_hash_col = "factor_identity_hash" in cols
        if ref.factor_identity_hashes and not has_hash_col:
            return [], "missing_required_columns", "factor_identity_hash missing", None, {}
        flt_wheres, flt_params = [], []
        for cname, attr_val in (
            ("frequency", ref.frequency), ("session_view", ref.session_view), ("slot_id", ref.slot_id),
        ):
            if attr_val is not None:
                if cname not in cols:
                    return [], "missing_required_columns", f"filter column {cname!r} missing", None, {}
                flt_wheres.append(f'fv."{cname}" = ?')
                flt_params.append(attr_val)

        t_ns_expr, time_wheres, time_params, cutoff_dates = _duckdb_time_bounds_sql(
            dc, col_types[dc], window, te_bound, os_bound, seg,
        )
        base_wheres = [
            *time_wheres, f'fv."{vc}" IS NOT NULL', f'isfinite(fv."{vc}")', f'fv."{ec}" IS NOT NULL', *flt_wheres,
        ]
        base_params = [*time_params, *flt_params]
        preds = [(t, *_duckdb_target_pred(t, fc, has_hash_col, ref.factor_identity_hashes)) for t in targets]
        pred_params = [a for _, _, args in preds for a in args]
        match_any = f"({' OR '.join(p for _, p, _ in preds)})"
        case_branches = " ".join(f"WHEN {p} THEN {i}" for i, (_, p, _) in enumerate(preds))

        for cd in cutoff_dates:
            chk_sql = (
                f'SELECT 1 FROM "{ref.table}" AS fv WHERE fv."{dc}" = CAST(? AS DATE) '
                f'AND {match_any}{(" AND " + " AND ".join(flt_wheres)) if flt_wheres else ""} LIMIT 1'
            )
            if conn.execute(chk_sql, [cd, *pred_params, *flt_params]).fetchone() is not None:
                return [], None, None, "split_coverage_unverified", {}

        resolved_ids = {t: None for t in targets}
        if has_hash_col:
            where_all = " AND ".join(base_wheres)
            for t, p_sql, p_args in preds:
                id_sql = (
                    f'SELECT DISTINCT COALESCE(CAST(fv."factor_identity_hash" AS VARCHAR), \'\') '
                    f'FROM "{ref.table}" AS fv WHERE {where_all} AND {p_sql}'
                )
                h_vals = [str(r[0]) for r in conn.execute(id_sql, [*base_params, *p_args]).fetchall()]
                if "" in h_vals or len(h_vals) > 1:
                    return [], "ambiguous_factor_identity", f"target {t!r} hashes: {sorted(h_vals)}", None, {}
                resolved_ids[t] = h_vals[0] if h_vals else None

        where_scoped = " AND ".join([*base_wheres, match_any])
        if "created_at" in cols:
            sql = (
                f'WITH scoped AS (SELECT {t_ns_expr} AS t_ns, CAST(fv."{ec}" AS VARCHAR) AS e, '
                f'CAST(CASE {case_branches} END AS SMALLINT) AS f, fv.created_at AS c, '
                f'CAST(fv."{vc}" AS DOUBLE) AS v FROM "{ref.table}" AS fv WHERE {where_scoped}), '
                f"by_c AS (SELECT t_ns, e, f, c, MIN(v) AS min_v, MAX(v) AS max_v FROM scoped GROUP BY 1,2,3,4), "
                f"top_c AS (SELECT *, MAX(c) OVER (PARTITION BY t_ns, e, f) AS mc, "
                f"BOOL_OR(min_v <> max_v) OVER (PARTITION BY t_ns, e, f) AS any_conflict FROM by_c) "
                f"SELECT t_ns, e, f, min_v, any_conflict FROM top_c WHERE c IS NOT DISTINCT FROM mc "
                f"ORDER BY 1, 3, 2"
            )
        else:
            sql = (
                f'SELECT {t_ns_expr} AS t_ns, CAST(fv."{ec}" AS VARCHAR) AS e, '
                f'CAST(CASE {case_branches} END AS SMALLINT) AS f, MIN(CAST(fv."{vc}" AS DOUBLE)), '
                f'(COUNT(*) > 1) FROM "{ref.table}" AS fv WHERE {where_scoped} GROUP BY 1, 2, 3 ORDER BY 1, 3, 2'
            )
        raw_rows = conn.execute(sql, [*pred_params, *base_params, *pred_params]).fetchall()
    except _CORR_ERRORS as exc:
        return [], "evidence_read_error", f"{type(exc).__name__}: {exc}", None, {}
    finally:
        if conn is not None:
            conn.close()
    if _file_sha256(resolved) != sha or _find_nonempty_wal(joined, resolved) is not None:
        return [], "evidence_modified_during_read", "DuckDB evidence changed or WAL appeared during read", None, {}
    for _, _, _, _, conflict in raw_rows:
        if conflict:
            return [], "duplicate_factor_observation", "conflicting duplicate factor observation in DuckDB", None, {}
    return [(int(t), str(e), int(f), float(v)) for t, e, f, v, _ in raw_rows], None, None, None, resolved_ids


def evaluate_pool_correlation(
    ref: CorrelationRefV2 | None, window: GateWindow, *, base_dir: str | Path | None = None,
    te_bound: Any = None, os_bound: Any = None, segment: str = "is",
) -> PoolCorrelationResult:
    """Evaluate max |daily cross-sectional Spearman correlation| against a reference factor pool."""
    if ref is None:
        return PoolCorrelationResult(
            None, None, build_reference_pool_identity(None, window), indeterminate_reason="correlation_ref_missing",
        )
    base_ident = build_reference_pool_identity(ref, window)
    targets = [ref.candidate_factor, *ref.reference_factors]
    resolved_ids, i_rsn = None, None
    try:
        p = Path(ref.path).expanduser()
        joined = (Path(base_dir) / p) if (not p.is_absolute() and base_dir is not None) else p
        resolved = joined.resolve(strict=True)
        if not resolved.is_file():
            return _blk(base_ident, "evidence_file_not_found", str(resolved))
        is_db = ref.kind in ("duckdb_factor_values", "duckdb_market_factor_values")
        if is_db and (wal := _find_nonempty_wal(joined, resolved)) is not None:
            return _blk(base_ident, "evidence_wal_present", f"non-empty DuckDB WAL: {wal}")
        raw_bytes = b"" if is_db else resolved.read_bytes()
        sha = _file_sha256(resolved) if is_db else hashlib.sha256(raw_bytes).hexdigest()
        b_rsn = "evidence_sha256_mismatch" if (ref.sha256 is not None and sha != ref.sha256) else None
        b_det: str | None = f"expected {ref.sha256}, got {sha}" if b_rsn is not None else ("" if is_db else ref.path)
        rows: list[tuple[int, str, int, float]] = []
        if b_rsn is None and is_db and ref.reference_factors:
            rows, b_rsn, b_det, i_rsn, resolved_ids = _read_duckdb_panel(
                ref, resolved, joined, window, targets, sha, te_bound, os_bound, segment,
            )
        elif b_rsn is None and not is_db:
            rows, b_rsn, i_rsn, resolved_ids = _read_tabular(
                raw_bytes, ref, window, targets, te_bound, os_bound, segment,
            )
        ident = build_reference_pool_identity(ref, window, source_sha256=sha, resolved_identities=resolved_ids)
        if b_rsn is not None:
            return _blk(ident, b_rsn, b_det)
        if i_rsn is not None:
            return PoolCorrelationResult(None, None, ident, indeterminate_reason=i_rsn)
        if not ref.reference_factors:
            return PoolCorrelationResult(None, None, ident, indeterminate_reason="empty_reference_pool")
    except FileNotFoundError:
        return _blk(base_ident, "evidence_file_not_found", ref.path)
    except _CORR_ERRORS as exc:
        return _blk(base_ident, "evidence_read_error", f"{type(exc).__name__}: {exc}")
    if not any(r[2] == 0 for r in rows):
        return PoolCorrelationResult(None, None, ident, indeterminate_reason="candidate_factor_missing")
    by_ts: dict[int, list[tuple[str, int, float]]] = {}
    for ts_ns, ent, fidx, val in rows:
        by_ts.setdefault(ts_ns, []).append((ent, fidx, val))
    acc = DailyCrossSectionalSpearmanAccumulator(
        len(targets), min_common_entities=ref.min_common_entities, min_valid_periods=ref.min_valid_periods,
    )
    for ts_ns in sorted(by_ts):
        ts_rows = by_ts[ts_ns]
        acc.add_indexed_cross_section(
            np.array([r[0] for r in ts_rows], dtype=object), np.array([r[1] for r in ts_rows], dtype=np.int64),
            np.array([r[2] for r in ts_rows], dtype=np.float64),
        )
    corr_mat, overlaps = acc.finalize()
    summary = {}
    for j, rname in enumerate(ref.reference_factors, start=1):
        c_val, n_per = float(corr_mat[0, j]), int(overlaps[0, j])
        fin = c_val if math.isfinite(c_val) else None
        summary[rname] = {"corr": fin, "abs_corr": abs(fin) if fin is not None else None, "valid_periods": n_per}
    unestimable = tuple(rname for rname, s in summary.items() if s["abs_corr"] is None)
    best = min(((-s["abs_corr"], r) for r, s in summary.items() if s["abs_corr"] is not None), default=None)
    observed_max = None if best is None else -best[0]
    indet = (
        "insufficient_common_periods" if best is None
        else ("reference_factor_unestimable" if unestimable else None)
    )
    return PoolCorrelationResult(
        observed_max if not unestimable else None,
        None if best is None else best[1],
        ident,
        per_factor_summary=summary,
        indeterminate_reason=indet,
        unestimable_factors=unestimable,
        observed_max_abs_corr=observed_max,
    )
