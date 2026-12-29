"""Verification contracts, frozen options, policy, and canonical contract specs."""
from __future__ import annotations

from bisect import bisect_right
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from enum import Enum
import math
from numbers import Integral, Real
from pathlib import Path
from types import MappingProxyType
from typing import Any

import pandas as pd

from tools.backtest_backends.launcher import FailureReason
from utils.contracts.execution_record import ExecutionRecord
from utils.market_db.bindings import open_market_db
from utils.slots.contracts import InstrumentSpec, to_decimal

LOSS_REPORT_SCHEMA_VERSION, LOSS_REPORT_FILENAME, LOSS_DEVIATIONS_FILENAME = "execution_loss_report.v1", "execution_loss_report.json", "execution_loss_deviations.parquet"
_EXPIRY_COLS, _MULT_COLS = ("contract_expiry", "expiry_date", "last_trading_date", "expiration_date"), ("point_value", "contract_multiplier")
_VALID_FILL_MODELS = frozenset({"bar", "bar_open", "bar_close", "l2_orderbook"})
_VALID_L2_REF_PRICES = frozenset({"bbo_directional", "mid"})
_VALID_VALUATION_SOURCES = frozenset({"bar_close", "mark_price"})
_VALID_CARRY_MODELS = frozenset({"none", "funding_rate", "borrow_dividend"})
_MARK_OHLC_RANGE_COLS = frozenset({"open", "high", "low", "mark_open", "mark_high", "mark_low"})


@dataclass(frozen=True)
class VerificationPolicy:
    """Verifier-selected policy governing backend-independent execution validation."""
    close_liq_l2_cutoff_before_session_end: bool = False
    require_full_liquidation: bool = False
    allow_l2_same_ts_stepping: bool = False
    allow_expiry_settlement: bool = True
    allow_liquidation_open: bool = False


_FROZEN_OPTION_MAPPING_FIELDS = (
    "contract_expiries", "multipliers", "margin_rates", "product_roots",
    "maintenance_margin_rates", "venue_by_instrument", "venue_capitals", "slippage_overrides",
)


def _freeze_mapping(raw: Any) -> Any:
    if isinstance(raw, Mapping):
        return MappingProxyType({k: _freeze_mapping(v) for k, v in raw.items()})
    return raw


@dataclass(frozen=True)
class ImportVerificationOptions:
    """Frozen verification options governing execution_record.v2 validation and I5 reconciliation."""

    initial_capital: float | None = None
    contract_expiries: Mapping[str, str | date] | None = None
    multipliers: Mapping[str, float] | None = None
    equity_atol: float = 1e-9
    equity_rtol: float = 1e-9
    weight_tolerance: float = 0.01
    price_eps: float = 1e-9
    qty_eps: float = 1e-9
    allow_roll_close_fallback: bool = False
    allow_close_liquidation: bool = False
    require_exact_open: bool = True
    target_weight_basis: str = "notional"
    leverage: float = 1.0
    margin_rates: Mapping[str, float] | None = None
    product_roots: Mapping[str, str] | None = None
    fill_model: str = "bar"
    valuation_price_source: str = "bar_close"
    maintenance_margin_rates: Mapping[str, float] | None = None
    margin_mode: str = "cross"
    venue_by_instrument: Mapping[str, str] | None = None
    venue_capitals: Mapping[str, float] | None = None
    liquidation_fee_rate: float | None = None
    slippage_rate: float | None = None
    slippage_overrides: Mapping[Any, Any] | None = None
    l2_reference_price: str = "bbo_directional"
    carry_model_kind: str | None = None
    funding_settlement_hours: Sequence[int] | None = None
    reconcile_target_weights: bool = True
    verification_policy: VerificationPolicy | None = None

    def __post_init__(self) -> None:
        if self.verification_policy is not None and not isinstance(self.verification_policy, VerificationPolicy):
            raise TypeError(
                f"verification_policy must be a VerificationPolicy instance or None, got {type(self.verification_policy).__name__}"
            )
        for field_name in _FROZEN_OPTION_MAPPING_FIELDS:
            val = getattr(self, field_name)
            if isinstance(val, Mapping):
                object.__setattr__(self, field_name, _freeze_mapping(val))
        if isinstance(self.funding_settlement_hours, Sequence) and not isinstance(self.funding_settlement_hours, (str, bytes)):
            object.__setattr__(self, "funding_settlement_hours", tuple(self.funding_settlement_hours))


class ImportCheckId(str, Enum):
    RECORD_SCHEMA = "record_schema"; PROVENANCE_MISMATCH = "provenance_mismatch"
    FILL_OUTSIDE_BAR_RANGE = "fill_outside_bar_range"; POSITION_CONTINUITY = "position_continuity"
    EQUITY_MISMATCH = "equity_mismatch"


@dataclass(frozen=True)
class ImportCheckItem:
    check_id: str; passed: bool; reason: str


@dataclass(frozen=True)
class ExecutionLossSummary:
    bar_count: int
    compared_count: int
    mean_abs_deviation: float | None
    max_abs_deviation: float | None
    exceeding_tolerance_bars: int
    weight_tolerance: float
    coverage: float
    missing_reference_rows: int = 0
    status: str = "ok"


@dataclass(frozen=True)
class ExecutionRecordImportResult:
    ok: bool; failure_reason: FailureReason | None; failed_check_id: str | None
    error: str | None; checks: tuple[ImportCheckItem, ...]
    record: ExecutionRecord | None = None; reconciliation_summary: ExecutionLossSummary | None = None
    reconciliation_table: pd.DataFrame | None = None; report_path: Path | None = None; deviations_path: Path | None = None
    daily_net_pnl: Mapping[str, float] | None = None
    fill_session_dates: Mapping[str, str] | None = None


@dataclass(frozen=True)
class _BarRow:
    instrument_id: str
    start_ns: int
    end_ns: int
    session_date: str
    low: float
    high: float
    close: float
    open: float = float("nan")
    avail_ns: int | None = None


def _bar_avail_ns(bar: _BarRow) -> int:
    return bar.end_ns if bar.avail_ns is None else bar.avail_ns


class _CausalBarIndex(tuple[_BarRow, ...]):
    """Immutable bar sequence with lazy prefix maxima for each requested view."""

    def __init__(self, bars: Sequence[_BarRow]) -> None:
        self._views: dict[tuple[bool, bool], dict[str | None, list[_BarRow]]] = {}

    def latest(self, as_of_ns: int, session_date: str | None, finite: bool) -> _BarRow | None:
        grouped = session_date is not None
        mode = (grouped, finite)
        if mode not in self._views:
            buckets: dict[str | None, list[_BarRow]] = {}
            for b in sorted(self, key=_bar_avail_ns):
                if finite and not math.isfinite(b.close):
                    continue
                prefix = buckets.setdefault(b.session_date if grouped else None, [])
                # Stable availability order breaks event-time ties, including exact duplicates.
                if not prefix or (b.end_ns, b.start_ns) >= (prefix[-1].end_ns, prefix[-1].start_ns):
                    prefix.append(b)
            self._views[mode] = buckets
        rows = self._views[mode].get(session_date, ())
        i = bisect_right(rows, as_of_ns, key=_bar_avail_ns)
        return rows[i - 1] if i else None


def _latest_causal_bar(
    bars: Sequence[_BarRow], as_of_ns: int, *, session_date: str | None = None, require_finite_close: bool = True,
) -> _BarRow | None:
    """Filter bars by visible clock ``avail_ns <= as_of_ns`` first, then pick newest by event time ``(end_ns, start_ns)``."""
    if isinstance(bars, _CausalBarIndex):
        return bars.latest(as_of_ns, session_date, require_finite_close)
    best: _BarRow | None = None
    best_key: tuple[int, int, int] | None = None
    for b in bars:
        av = _bar_avail_ns(b)
        if av > as_of_ns:
            continue
        if session_date is not None and b.session_date != session_date:
            continue
        if require_finite_close and not math.isfinite(b.close):
            continue
        k = (b.end_ns, b.start_ns, av)
        if best_key is None or k >= best_key:
            best, best_key = b, k
    return best


class _CheckFailed(Exception):
    def __init__(self, check_id: ImportCheckId, reason: str) -> None:
        super().__init__(reason)
        self.check_id, self.reason = check_id, reason


def _req(cond: bool, check_id: ImportCheckId, msg: str) -> None:
    if not cond:
        raise _CheckFailed(check_id, msg)


def _safe_path(raw: str | Path, label: str, check_id: ImportCheckId) -> Path:
    text = str(raw)
    _req(bool(text.strip()) and "\x00" not in text and ".." not in Path(text).parts, check_id, f"Unsafe {label} path: {raw!r}")
    return Path(text)


def _req_finite_float(raw: Any, check_id: ImportCheckId, label: str, *, positive: bool = False, non_negative: bool = False) -> float:
    _req(raw is not None and not isinstance(raw, bool) and isinstance(raw, (Real, Decimal)), check_id, f"{label}: expected numeric value, got {raw!r}")
    fv = float(raw)
    _req(math.isfinite(fv) and (fv > 0.0 if positive else (fv >= 0.0 if non_negative else True)), check_id, f"{label}: invalid numeric value {fv!r}")
    return fv


def _l2_err(msg: str) -> _CheckFailed:
    return _CheckFailed(ImportCheckId.FILL_OUTSIDE_BAR_RANGE, msg)


class ContractSpecConflictError(ValueError):
    """Raised when contract metadata from market_db and slot.universe conflict."""

    def __init__(self, kind: str, message: str) -> None:
        super().__init__(message)
        self.kind = kind


_SPEC_UNSET: Any = object()


@dataclass(frozen=True)
class ContractSpecRecord:
    instrument_id: str; multiplier: float | None = None; expiry_date: str | None = None
    lot_size: int | None = _SPEC_UNSET; product_root: str | None = None; qty_step: float | None = None
    min_qty: float | None = None; min_notional: float = 0.0; instrument_kind: str | None = None
    venue: str | None = None; settlement_currency: str | None = None; pnl_model: str | None = None

    def __post_init__(self) -> None:
        valid_qs = self.qty_step is not None and not isinstance(self.qty_step, bool) and isinstance(self.qty_step, Real) and math.isfinite(float(self.qty_step)) and float(self.qty_step) > 0.0
        if self.lot_size is _SPEC_UNSET:
            if valid_qs:
                qs = float(self.qty_step)
                object.__setattr__(self, "lot_size", int(qs) if (qs >= 1.0 and qs.is_integer()) else None)
            elif self.qty_step is None:
                object.__setattr__(self, "lot_size", 1)
                object.__setattr__(self, "qty_step", 1.0)
                valid_qs = True
            else:
                object.__setattr__(self, "lot_size", None)
        else:
            valid_ls = isinstance(self.lot_size, Integral) and not isinstance(self.lot_size, bool) and int(self.lot_size) >= 1
            if self.qty_step is None and valid_ls:
                object.__setattr__(self, "qty_step", float(int(self.lot_size)))
                valid_qs = True
            elif valid_ls and valid_qs and to_decimal(float(self.qty_step)) != Decimal(int(self.lot_size)):
                raise ValueError(f"Conflicting qty_step ({self.qty_step}) and lot_size ({int(self.lot_size)})")
        if self.min_qty is None and valid_qs:
            object.__setattr__(self, "min_qty", float(self.qty_step))


def _norm_date_value(raw: Any, label: str) -> str | None:
    if raw is None or (isinstance(raw, float) and math.isnan(raw)) or pd.isna(raw):
        return None
    if isinstance(raw, date) and not hasattr(raw, "hour"):
        return raw.isoformat()
    if not (text := str(raw).strip()):
        return None
    try:
        if len(text) >= 10:
            return date.fromisoformat(text[:10]).isoformat()
        ts = pd.Timestamp(text)
        return (ts + pd.offsets.MonthEnd(0) if len(text) == 7 else ts).date().isoformat()
    except (TypeError, ValueError) as exc:
        raise ContractSpecConflictError("expiry", f"Invalid date for {label}: {raw!r}") from exc


def load_contract_specs(
    instruments: Sequence[str], *, conn: Any | None = None, market_db: str | Path | None = None,
    data_bindings: dict[str, Any] | None = None, slot: Any = None,
) -> dict[str, ContractSpecRecord]:
    """Load canonical contract multiplier and expiry from read-only market_db and slot."""
    cids = sorted({str(v).strip() for v in instruments if isinstance(v, str) and str(v).strip()})
    db_expiries: dict[str, str] = {}
    db_mults: dict[str, float] = {}
    fmaps: dict[str, dict[str, float]] = {k: {} for k in ("qty_step", "min_qty", "min_notional")}
    smaps: dict[str, dict[str, str]] = {k: {} for k in ("product_root", "instrument_kind", "venue", "settlement_currency", "pnl_model")}
    _STR_COLS = tuple(smaps)

    def _merge_mult(cid: str, val: Any) -> None:
        if val is None or val is pd.NA:
            return
        if isinstance(val, bool) or not isinstance(val, (Real, Decimal)) or not math.isfinite(float(val)) or float(val) <= 0.0:
            raise ContractSpecConflictError("multiplier", f"Invalid multiplier for {cid}: {val!r}")
        fv = float(val)
        if cid in db_mults and abs(db_mults[cid] - fv) > 1e-9:
            raise ContractSpecConflictError("multiplier", f"Conflicting multiplier for {cid}")
        db_mults[cid] = fv

    def _merge_float(kind: str, cid: str, val: Any, *, allow_zero: bool = False) -> None:
        if val is None or (isinstance(val, float) and math.isnan(val)) or pd.isna(val):
            return
        if isinstance(val, bool) or not isinstance(val, Real) or not math.isfinite(float(val)) or (float(val) < 0.0 if allow_zero else float(val) <= 0.0):
            raise ContractSpecConflictError(kind, f"Invalid {kind} for {cid}: {val!r}")
        fv, target = float(val), fmaps[kind]
        if cid in target and to_decimal(target[cid]) != to_decimal(fv):
            raise ContractSpecConflictError(kind, f"Conflicting {kind} for {cid}")
        target[cid] = fv

    def _merge_str(kind: str, cid: str, val: Any) -> None:
        if isinstance(val, str) and val.strip():
            sv, target = val.strip(), smaps[kind]
            if cid in target and target[cid] != sv:
                raise ContractSpecConflictError(kind, f"Conflicting {kind} for {cid}")
            target[cid] = sv

    def _merge_expiry(cid: str, norm_exp: str | None) -> None:
        if norm_exp is None:
            return
        if cid in db_expiries and db_expiries[cid] != norm_exp:
            raise ContractSpecConflictError("expiry", f"Conflicting expiry for {cid}")
        db_expiries[cid] = norm_exp

    def _read_db(db_conn: Any) -> None:
        q_tbls = "SELECT table_name FROM information_schema.tables WHERE table_schema='main'"
        if "instrument_metadata" not in {r[0] for r in db_conn.execute(q_tbls).fetchall()}:
            return
        cols = {r[0] for r in db_conn.execute("DESCRIBE main.instrument_metadata").fetchall()}
        exp_col, mult_col = next((c for c in _EXPIRY_COLS if c in cols), None), next((c for c in _MULT_COLS if c in cols), None)
        opt_cols = ("qty_step", "lot_size", "min_qty", "min_notional", *_STR_COLS)
        if "instrument_id" not in cols or not (exp_col or mult_col or any(c in cols for c in opt_cols)):
            return
        sel = ['"instrument_id"', f'"{exp_col}"' if exp_col else "NULL", f'"{mult_col}"' if mult_col else "NULL",
               *(f'"{c}"' if c in cols else "NULL" for c in opt_cols)]
        where = f" WHERE instrument_id IN ({', '.join(['?'] * len(cids))})" if cids else ""
        for row in db_conn.execute(f"SELECT {', '.join(sel)} FROM main.instrument_metadata{where}", cids).fetchall():
            inst_id, raw_exp, raw_m, raw_qs, raw_ls, raw_mq, raw_mn, *raw_strs = row
            if not (isinstance(inst_id, str) and inst_id.strip()):
                continue
            cid = inst_id.strip()
            _merge_expiry(cid, _norm_date_value(raw_exp, f"instrument_metadata.{cid}"))
            _merge_mult(cid, raw_m)
            _merge_float("qty_step", cid, raw_qs)
            _merge_float("qty_step", cid, raw_ls)
            _merge_float("min_qty", cid, raw_mq)
            _merge_float("min_notional", cid, raw_mn, allow_zero=True)
            for k, v in zip(_STR_COLS, raw_strs):
                _merge_str(k, cid, v)

    if conn is not None:
        _read_db(conn)
    elif market_db is not None:
        with open_market_db(market_db, read_only=True, data_bindings=data_bindings) as (db_conn, _, _):
            _read_db(db_conn)

    universe = getattr(slot, "universe", None) if slot is not None else None
    if universe is not None and hasattr(universe, "instrument_spec"):
        for cid in cids:
            try:
                spec = universe.instrument_spec(cid)
            except (KeyError, LookupError, ValueError):
                continue
            _merge_mult(cid, getattr(spec, "contract_multiplier", None))
            for attr in _EXPIRY_COLS:
                if (se := _norm_date_value(getattr(spec, attr, None), f"slot.universe.{cid}")) is not None:
                    _merge_expiry(cid, se)
                    break
            if isinstance(spec, InstrumentSpec) or hasattr(spec, "qty_step"):
                _merge_float("qty_step", cid, spec.qty_step)
            elif hasattr(spec, "lot_size"):
                raw_ls = spec.lot_size
                if isinstance(raw_ls, bool) or not isinstance(raw_ls, Integral) or int(raw_ls) < 1:
                    raise ContractSpecConflictError("lot_size", f"Invalid lot_size for {cid}: {raw_ls!r}")
                _merge_float("qty_step", cid, float(int(raw_ls)))
            _merge_float("min_qty", cid, getattr(spec, "min_qty", None))
            _merge_float("min_notional", cid, getattr(spec, "min_notional", None), allow_zero=True)
            for k in _STR_COLS:
                _merge_str(k, cid, getattr(spec, k, None))

    all_cids = sorted(set(db_mults) | set(db_expiries) | set().union(*fmaps.values()) | set().union(*smaps.values()))
    return {
        cid: ContractSpecRecord(
            cid, db_mults.get(cid), db_expiries.get(cid),
            int(qs) if (qs >= 1.0 and float(qs).is_integer()) else None, smaps["product_root"].get(cid),
            qty_step=qs, min_qty=fmaps["min_qty"].get(cid, qs), min_notional=fmaps["min_notional"].get(cid, 0.0),
            instrument_kind=smaps["instrument_kind"].get(cid), venue=smaps["venue"].get(cid),
            settlement_currency=smaps["settlement_currency"].get(cid), pnl_model=smaps["pnl_model"].get(cid),
        )
        for cid in all_cids for qs in (fmaps["qty_step"].get(cid, 1.0),)
    }


def _norm_date(raw: Any, label: str) -> str | None:
    try:
        return _norm_date_value(raw, label)
    except ContractSpecConflictError as exc:
        raise _CheckFailed(ImportCheckId.POSITION_CONTINUITY, str(exc)) from exc
