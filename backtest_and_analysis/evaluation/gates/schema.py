"""Schema definitions, fail-closed validation, and read-only daily IC loaders."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
import csv
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import re
from types import MappingProxyType
from typing import Any

import numpy as np

from utils.duckdb_results_writer import connect_read_only_with_retry

GATE_REQUEST_SCHEMA_VERSION = "gate_request.v1"
GATE_VERDICT_SCHEMA_VERSION = "gate_verdict.v1"
KNOWN_GATE_CHECKS: frozenset[str] = frozenset({"is_mean_ic"})
SUPPORTED_PROTOCOLS: Mapping[tuple[str, str], frozenset[str]] = MappingProxyType(
    {("supplementary_magnitude", "supplementary_magnitude.v1"): frozenset({"is_mean_ic"})}
)
SUPPORTED_INPUT_KINDS: frozenset[str] = frozenset(
    {"duckdb_factor_analysis", "bar_evaluation_summary", "daily_ic_csv", "daily_ic_json"}
)
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_SQL_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,127}$")
_MISSING_TEXT = frozenset({"", "nan", "na", "n/a", "null", "none"})
_MISSING_FIELD = object()


class GateValidationError(ValueError):
    """Raised when a gate request fails fail-closed schema validation."""


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise GateValidationError(msg)


def _req_str(value: Any, name: str) -> str:
    _check(isinstance(value, str) and bool(value.strip()) and "\x00" not in value, f"{name} must be a non-empty string")
    return value.strip()


def _req_int(value: Any, name: str, *, minimum: int | None = None) -> int:
    _check(not isinstance(value, (bool, np.bool_)) and isinstance(value, (int, np.integer)), f"{name} must be an integer")
    parsed = int(value)
    _check(minimum is None or parsed >= minimum, f"{name} must be >= {minimum}")
    return parsed


def _req_date(value: Any, name: str) -> str:
    text = _req_str(value, name)
    _check(bool(_ISO_DATE_RE.fullmatch(text)), f"{name} must be YYYY-MM-DD, got {value!r}")
    try:
        return date.fromisoformat(text).isoformat()
    except ValueError as exc:
        raise GateValidationError(f"{name} is not a valid calendar date: {value!r}") from exc


def _opt_sha256(value: Any, name: str) -> str | None:
    if value is None:
        return None
    _check(isinstance(value, str) and bool(_SHA256_RE.fullmatch(value)), f"{name} must be a 64-char lowercase hex sha256")
    return value


def _req_mapping(value: Any, name: str) -> Mapping[str, Any]:
    _check(isinstance(value, Mapping), f"{name} must be a mapping")
    return value


def _validate_min_is_mean_ic(thresholds: Mapping[str, Any]) -> float:
    raw = thresholds.get("min_is_mean_ic", _MISSING_FIELD)
    _check(raw is not _MISSING_FIELD and raw is not None and not isinstance(raw, (bool, np.bool_)) and isinstance(raw, (int, float, np.integer, np.floating)), "thresholds.min_is_mean_ic is required and must be a finite number in [0.0, 1.0)")
    try:
        val = float(raw)
    except (OverflowError, ValueError) as exc:
        raise GateValidationError("thresholds.min_is_mean_ic must be finite and in [0.0, 1.0)") from exc
    _check(math.isfinite(val) and 0.0 <= val < 1.0, "thresholds.min_is_mean_ic must be finite and in [0.0, 1.0)")
    return val


@dataclass(frozen=True)
class GateWindow:
    start: str
    end: str
    period: int | None = None

    def __post_init__(self) -> None:
        start, end = _req_date(self.start, "window.start"), _req_date(self.end, "window.end")
        _check(start <= end, "window.start must be <= window.end")
        for attr, val in (("start", start), ("end", end), ("period", _req_int(self.period, "window.period", minimum=1) if self.period is not None else None)):
            object.__setattr__(self, attr, val)


@dataclass(frozen=True)
class DailyICRef:
    kind: str
    path: str
    sha256: str | None = None
    factor_name: str | None = None
    period: int | None = None
    table: str = "factor_analysis_results"
    horizon_bars: int | None = None
    frequency: str | None = None

    def __post_init__(self) -> None:
        kind = _req_str(self.kind, "inputs.daily_ic_ref.kind")
        _check(kind in SUPPORTED_INPUT_KINDS, f"unsupported daily_ic_ref.kind: {kind!r}")
        for attr, val in (("kind", kind), ("path", _req_str(self.path, "inputs.daily_ic_ref.path")), ("sha256", _opt_sha256(self.sha256, "inputs.daily_ic_ref.sha256"))):
            object.__setattr__(self, attr, val)
        if kind == "duckdb_factor_analysis":
            table = _req_str(self.table, "inputs.daily_ic_ref.table")
            _check(bool(_SQL_IDENT_RE.fullmatch(table)), f"unsafe DuckDB table identifier: {table!r}")
            for attr, val in (("factor_name", _req_str(self.factor_name, "inputs.daily_ic_ref.factor_name")), ("period", _req_int(self.period, "inputs.daily_ic_ref.period", minimum=1)), ("table", table)):
                object.__setattr__(self, attr, val)
        elif kind == "bar_evaluation_summary":
            object.__setattr__(self, "horizon_bars", _req_int(self.horizon_bars, "inputs.daily_ic_ref.horizon_bars", minimum=1))
            if self.frequency is not None:
                object.__setattr__(self, "frequency", _req_str(self.frequency, "inputs.daily_ic_ref.frequency"))


@dataclass(frozen=True)
class GateRequest:
    schema_version: str
    gate: str
    protocol_version: str
    checks: tuple[str, ...]
    direction: int
    thresholds: Mapping[str, float]
    window: GateWindow
    daily_ic_ref: DailyICRef
    request_sha256: str | None = None

    def __post_init__(self) -> None:
        _check(self.schema_version == GATE_REQUEST_SCHEMA_VERSION, f"schema_version must be {GATE_REQUEST_SCHEMA_VERSION!r}")
        _check(isinstance(self.checks, (list, tuple)) and bool(self.checks), "checks must be a non-empty list of check names")
        seen = [_req_str(item, "checks[]") for item in self.checks]
        _check(len(set(seen)) == len(seen), f"duplicate check names in {seen!r}")
        direction = _req_int(self.direction, "direction")
        _check(direction in (-1, 1), "direction must be 1 or -1")
        _check(isinstance(self.window, GateWindow) and isinstance(self.daily_ic_ref, DailyICRef), "window must be GateWindow and daily_ic_ref must be DailyICRef")
        if self.window.period is not None:
            _check(self.daily_ic_ref.kind != "duckdb_factor_analysis" or self.daily_ic_ref.period == self.window.period, "inputs.daily_ic_ref.period disagrees with window.period")
            _check(self.daily_ic_ref.kind != "bar_evaluation_summary" or self.daily_ic_ref.horizon_bars == self.window.period, "inputs.daily_ic_ref.horizon_bars disagrees with window.period")
        gate = _req_str(self.gate, "gate")
        protocol_version = _req_str(self.protocol_version, "protocol_version")
        _check((gate, protocol_version) in SUPPORTED_PROTOCOLS, f"unsupported (gate, protocol_version): {(gate, protocol_version)!r}")
        allowed_checks = SUPPORTED_PROTOCOLS[(gate, protocol_version)]
        _check(all(name in allowed_checks for name in seen), f"unsupported check in {seen!r} for {(gate, protocol_version)!r}")
        for attr, val in (
            ("gate", gate), ("protocol_version", protocol_version),
            ("checks", tuple(seen)), ("direction", direction),
            ("thresholds", MappingProxyType({"min_is_mean_ic": _validate_min_is_mean_ic(_req_mapping(self.thresholds, "thresholds"))})),
            ("request_sha256", _opt_sha256(self.request_sha256, "request_sha256")),
        ):
            object.__setattr__(self, attr, val)


@dataclass(frozen=True)
class GateCheckResult:
    passed: bool
    status: str
    statistic: float | None
    threshold: float
    operator: str
    reason: str
    conventions: dict[str, Any] = field(default_factory=dict)
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class GateVerdict:
    gate: str
    protocol_version: str
    status: str
    reason: str
    checks: dict[str, GateCheckResult]
    statistics: dict[str, Any]
    thresholds_applied: dict[str, float]
    schema_version: str = GATE_VERDICT_SCHEMA_VERSION
    calibration_status: str = "not_applicable"
    is_significance_test: bool = False
    request_sha256: str | None = None
    evidence: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        if payload["evidence"] is None:
            payload.pop("evidence")
        return payload


@dataclass(frozen=True)
class DailyICEvidence:
    dates: tuple[str, ...]
    values: np.ndarray
    n_total: int
    n_valid: int
    n_missing: int
    source_sha256: str | None = None
    blocked_reason: str | None = None
    blocked_detail: str | None = None


def validate_gate_request(
    payload: Mapping[str, Any], *, known_checks: Iterable[str] = KNOWN_GATE_CHECKS, request_sha256: str | None = None,
) -> GateRequest:
    """Validate a gate_request.v1 mapping with fail-closed rules."""
    _req_mapping(payload, "gate request")
    _check(payload.get("schema_version") == GATE_REQUEST_SCHEMA_VERSION, f"schema_version must be {GATE_REQUEST_SCHEMA_VERSION!r}")
    known, raw_checks = frozenset(known_checks), payload.get("checks")
    _check(isinstance(raw_checks, (list, tuple)) and bool(raw_checks), "checks must be a non-empty list of check names")
    checks = tuple(_req_str(item, "checks[]") for item in raw_checks)
    _check(all(name in known for name in checks), f"unknown check name in {checks!r}")

    raw_win = _req_mapping(payload.get("window"), "window")
    window = GateWindow(start=raw_win.get("start"), end=raw_win.get("end"), period=raw_win.get("period"))
    raw_ref = _req_mapping(_req_mapping(payload.get("inputs"), "inputs").get("daily_ic_ref"), "inputs.daily_ic_ref")
    kind = _req_str(raw_ref.get("kind"), "inputs.daily_ic_ref.kind")
    ref_kw: dict[str, Any] = {"kind": kind, "path": raw_ref.get("path"), "sha256": raw_ref.get("sha256")}
    if kind == "duckdb_factor_analysis":
        ref_kw.update(factor_name=raw_ref.get("factor_name"), period=raw_ref.get("period") if raw_ref.get("period") is not None else window.period)
        if raw_ref.get("table") is not None:
            ref_kw["table"] = raw_ref["table"]
    elif kind == "bar_evaluation_summary":
        ref_kw.update(horizon_bars=raw_ref.get("horizon_bars") if raw_ref.get("horizon_bars") is not None else window.period, frequency=raw_ref.get("frequency"))

    return GateRequest(
        GATE_REQUEST_SCHEMA_VERSION,
        payload["gate"] if "gate" in payload else "supplementary_magnitude",
        payload["protocol_version"] if "protocol_version" in payload else "supplementary_magnitude.v1",
        checks, payload["direction"] if "direction" in payload else 1,
        _req_mapping(payload.get("thresholds"), "thresholds"), window, DailyICRef(**ref_kw),
        request_sha256 if request_sha256 is not None else payload.get("request_sha256"),
    )


def _blocked(reason: str, detail: str | None = None, *, source_sha256: str | None = None) -> DailyICEvidence:
    return DailyICEvidence((), np.empty(0, dtype=np.float64), 0, 0, 0, source_sha256, reason, detail)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _parse_row_date(raw: Any) -> str | None:
    if isinstance(raw, datetime):
        return raw.date().isoformat()
    if isinstance(raw, date):
        return raw.isoformat()
    if not isinstance(raw, str) or not raw.strip():
        return None
    text = raw.strip()
    try:
        return (date.fromisoformat(text) if _ISO_DATE_RE.fullmatch(text) else datetime.fromisoformat(text.replace("Z", "+00:00")).date()).isoformat()
    except (ValueError, OverflowError):
        return None


def _normalize_utc_timestamp(raw: Any) -> str | None:
    try:
        if isinstance(raw, datetime):
            dt = raw
        elif isinstance(raw, date):
            return datetime(raw.year, raw.month, raw.day, tzinfo=timezone.utc).isoformat()
        elif isinstance(raw, str) and raw.strip():
            text = raw.strip()
            if _ISO_DATE_RE.fullmatch(text):
                d = date.fromisoformat(text)
                return datetime(d.year, d.month, d.day, tzinfo=timezone.utc).isoformat()
            dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        else:
            return None
        return (dt.astimezone(timezone.utc) if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)).isoformat()
    except (ValueError, OverflowError):
        return None


def _parse_ic(raw: Any) -> tuple[bool, float]:
    if raw is None:
        return True, math.nan
    if isinstance(raw, (bool, np.bool_)):
        return False, math.nan
    if isinstance(raw, (int, float, np.integer, np.floating)):
        try:
            val = float(raw)
        except OverflowError:
            return False, math.nan
        return True, val if math.isfinite(val) else math.nan
    if isinstance(raw, str):
        s = raw.strip()
        if s.lower() in _MISSING_TEXT:
            return True, math.nan
        try:
            val = float(s)
            return True, val if math.isfinite(val) else math.nan
        except ValueError:
            return False, math.nan
    return False, math.nan


def _load_tabular_rows(
    records: Iterable[Mapping[str, Any]],
    *,
    date_key: str,
    ic_key: str,
    window: GateWindow,
    source_sha256: str,
    unique_by: str = "date",
) -> DailyICEvidence:
    rows: list[tuple[str, str, float]] = []
    seen_keys: set[Any] = set()
    for rec in records:
        if not isinstance(rec, Mapping) or date_key not in rec or rec[date_key] is _MISSING_FIELD:
            return _blocked("missing_required_columns", f"expected {date_key!r} and {ic_key!r}", source_sha256=source_sha256)
        day = _parse_row_date(rec[date_key])
        if day is None:
            return _blocked("invalid_date_value", f"unparseable {date_key}: {rec[date_key]!r}", source_sha256=source_sha256)
        if not (window.start <= day <= window.end):
            continue
        if ic_key not in rec or rec[ic_key] is _MISSING_FIELD:
            return _blocked("missing_required_columns", f"expected {date_key!r} and {ic_key!r}", source_sha256=source_sha256)
        ok, val = _parse_ic(rec[ic_key])
        if not ok:
            return _blocked("invalid_ic_value", f"unparseable {ic_key}: {rec[ic_key]!r}", source_sha256=source_sha256)
        if math.isfinite(val) and abs(val) > 1.0 + 1e-9:
            return _blocked("ic_out_of_range", f"IC value out of [-1, 1]: {val!r}", source_sha256=source_sha256)
        if unique_by == "bar_timestamp":
            utc_ts = _normalize_utc_timestamp(rec[date_key])
            if utc_ts is None:
                return _blocked("invalid_date_value", f"unparseable {date_key}: {rec[date_key]!r}", source_sha256=source_sha256)
            freq_raw = rec.get("frequency")
            freq = freq_raw.strip() if isinstance(freq_raw, str) else freq_raw
            dedup_key: Any = (utc_ts, freq, rec.get("horizon_bars"))
            if dedup_key in seen_keys:
                return _blocked("duplicate_bar_timestamps", f"duplicate bar timestamp in window: {utc_ts}", source_sha256=source_sha256)
            sort_key = utc_ts
        else:
            dedup_key = day
            if dedup_key in seen_keys:
                return _blocked("duplicate_dates", f"duplicate date in window: {day}", source_sha256=source_sha256)
            sort_key = day
        seen_keys.add(dedup_key)
        rows.append((day, sort_key, val))
    rows.sort(key=lambda item: (item[0], item[1]))
    arr = np.asarray([item[2] for item in rows], dtype=np.float64) if rows else np.empty(0, dtype=np.float64)
    n_valid = int(np.count_nonzero(np.isfinite(arr))) if arr.size else 0
    return DailyICEvidence(tuple(item[0] for item in rows), arr, int(arr.size), n_valid, int(arr.size) - n_valid, source_sha256)


def _find_nonempty_wal(joined: Path, resolved: Path) -> Path | None:
    candidates = [Path(f"{resolved}.wal")]
    if joined.name not in ("", ".", ".."):
        joined_wal = (joined.parent / f"{joined.name}.wal").resolve()
        if joined_wal not in candidates:
            candidates.append(joined_wal)
    for wal in candidates:
        if wal.is_file() and wal.stat().st_size > 0:
            return wal
    return None


def _load_duckdb_evidence(
    path: Path, joined: Path, ref: DailyICRef, window: GateWindow, source_sha256: str,
) -> DailyICEvidence:
    _check(bool(_SQL_IDENT_RE.fullmatch(ref.table)), f"unsafe DuckDB table identifier: {ref.table!r}")
    conn = None
    try:
        wal = _find_nonempty_wal(joined, path)
        if wal is not None:
            return _blocked("evidence_wal_present", f"non-empty DuckDB WAL file present: {wal}", source_sha256=source_sha256)
        conn = connect_read_only_with_retry(path, allow_labels=True)
        cols = {row[1] for row in conn.execute(f'PRAGMA table_info("{ref.table}")').fetchall()}
        if not cols:
            return _blocked("evidence_table_not_found", f"table {ref.table!r} not found", source_sha256=source_sha256)
        required = {"factor_name", "date", "period", "quantile", "ic"}
        if not required.issubset(cols):
            return _blocked("missing_required_columns", f"missing {sorted(required - cols)}", source_sha256=source_sha256)
        raw_rows = conn.execute(
            f'SELECT CAST(date AS VARCHAR) AS date, ic FROM "{ref.table}" WHERE factor_name = ? AND period = ? '
            "AND quantile IS NULL AND CAST(date AS DATE) BETWEEN CAST(? AS DATE) AND CAST(? AS DATE) ORDER BY CAST(date AS DATE) ASC",
            [ref.factor_name, ref.period, window.start, window.end],
        ).fetchall()
    except Exception as exc:
        return _blocked("evidence_read_error", f"{type(exc).__name__}: {exc}", source_sha256=source_sha256)
    finally:
        if conn is not None:
            conn.close()
    try:
        if _file_sha256(path) != source_sha256 or _find_nonempty_wal(joined, path) is not None:
            return _blocked("evidence_modified_during_read", "DuckDB evidence changed or WAL appeared during read", source_sha256=source_sha256)
    except (OSError, RuntimeError, ValueError) as exc:
        return _blocked("evidence_read_error", f"{type(exc).__name__}: {exc}", source_sha256=source_sha256)
    return _load_tabular_rows(({"date": d, "ic": ic} for d, ic in raw_rows), date_key="date", ic_key="ic", window=window, source_sha256=source_sha256)


def _load_bar_evidence(payload: Any, ref: DailyICRef, window: GateWindow, source_sha256: str) -> DailyICEvidence:
    if not isinstance(payload, Mapping) or payload.get("result_schema_version") != "bar_evaluation.v2" or not isinstance(payload.get("cross_sections"), list):
        return _blocked("invalid_bar_evaluation_summary", "expected bar_evaluation.v2 summary.json with cross_sections list", source_sha256=source_sha256)
    matched: list[Mapping[str, Any]] = []
    for row in payload["cross_sections"]:
        if not isinstance(row, Mapping) or not {"horizon_bars", "signal_timestamp"}.issubset(row):
            return _blocked("missing_required_columns", "cross_sections row missing required columns", source_sha256=source_sha256)
        hb = row.get("horizon_bars")
        if isinstance(hb, (bool, np.bool_)) or hb != ref.horizon_bars:
            continue
        day = _parse_row_date(row["signal_timestamp"])
        if day is None:
            return _blocked("invalid_date_value", f"unparseable signal_timestamp: {row['signal_timestamp']!r}", source_sha256=source_sha256)
        if window.start <= day <= window.end:
            if "frequency" not in row:
                return _blocked("missing_required_columns", "cross_sections row missing 'frequency'", source_sha256=source_sha256)
            freq = row["frequency"]
            if not isinstance(freq, str) or not freq.strip():
                return _blocked("invalid_bar_frequency", f"invalid frequency value: {freq!r}", source_sha256=source_sha256)
            matched.append(row)
    if ref.frequency is None:
        freqs = {row["frequency"].strip() for row in matched}
        if len(freqs) > 1:
            return _blocked("ambiguous_bar_frequency", f"multiple frequencies {sorted(freqs)} require explicit frequency", source_sha256=source_sha256)
    else:
        matched = [row for row in matched if row["frequency"].strip() == ref.frequency]
    return _load_tabular_rows(
        matched, date_key="signal_timestamp", ic_key="spearman_ic", window=window, source_sha256=source_sha256, unique_by="bar_timestamp",
    )


def load_daily_ic_evidence(ref: DailyICRef, window: GateWindow, *, base_dir: str | Path | None = None) -> DailyICEvidence:
    """Read daily IC evidence read-only with single-read SHA-256 verification."""
    try:
        raw_path = Path(ref.path).expanduser()
        joined = (Path(base_dir) / raw_path) if (not raw_path.is_absolute() and base_dir is not None) else raw_path
        resolved = joined.resolve()
        if not resolved.is_file():
            return _blocked("evidence_file_not_found", str(resolved))
        if ref.kind == "duckdb_factor_analysis":
            source_sha256 = _file_sha256(resolved)
            if ref.sha256 is not None and source_sha256 != ref.sha256:
                return _blocked("evidence_sha256_mismatch", f"expected {ref.sha256}, got {source_sha256}", source_sha256=source_sha256)
            return _load_duckdb_evidence(resolved, joined, ref, window, source_sha256)
        # Single-read binding: hash and parse from the exact same bytes.
        raw_bytes = resolved.read_bytes()
        source_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    except (OSError, RuntimeError, ValueError) as exc:
        return _blocked("evidence_read_error", f"{type(exc).__name__}: {exc}")
    if ref.sha256 is not None and source_sha256 != ref.sha256:
        return _blocked("evidence_sha256_mismatch", f"expected {ref.sha256}, got {source_sha256}", source_sha256=source_sha256)
    try:
        text = raw_bytes.decode("utf-8")
        if ref.kind == "daily_ic_csv":
            reader = csv.DictReader(io.StringIO(text, newline=""), restval=_MISSING_FIELD)
            if not reader.fieldnames or not {"date", "ic"}.issubset(reader.fieldnames):
                return _blocked("missing_required_columns", "CSV requires 'date' and 'ic' columns", source_sha256=source_sha256)
            return _load_tabular_rows(reader, date_key="date", ic_key="ic", window=window, source_sha256=source_sha256)
        payload = json.loads(text)
        if ref.kind == "daily_ic_json":
            records = payload.get("rows", payload.get("daily_ic")) if isinstance(payload, Mapping) else payload
            if not isinstance(records, list):
                return _blocked("invalid_daily_ic_json", "expected a list of {date, ic} records", source_sha256=source_sha256)
            return _load_tabular_rows(records, date_key="date", ic_key="ic", window=window, source_sha256=source_sha256)
        return _load_bar_evidence(payload, ref, window, source_sha256)
    except (UnicodeDecodeError, csv.Error, json.JSONDecodeError, ValueError, OverflowError, TypeError) as exc:
        return _blocked("evidence_read_error", f"{type(exc).__name__}: {exc}", source_sha256=source_sha256)
