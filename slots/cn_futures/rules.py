"""Shared domestic (CN) futures execution rules and Arrow rule-table exporter."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from functools import lru_cache
import hashlib, json, math, re
from numbers import Integral, Real
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

import numpy as np
import pandas as pd
import pyarrow as pa

from utils.config import ConfigError
from utils.slots.contracts import CalendarSlot, MarketSlot

SCHEMA_VERSION = "cn_futures_rules.v1"
LIMIT_REFERENCE_PREV_CLOSE = "prev_close"
DEFAULT_RULES_PATH = Path(__file__).resolve().parents[2] / "config" / "markets" / "cn_futures" / "rules.yaml"

FeeMode = Literal["per_lot", "notional_rate"]
OffsetKind = Literal["open", "close", "close_today"]

_ALLOWED_FEE_MODES = frozenset({"per_lot", "notional_rate"})
_ALLOWED_OFFSETS = frozenset({"open", "close", "close_today"})
_FEE_KEYS = ("fee_open", "fee_close", "fee_close_today")
_ALLOWED_LIMIT_REFS = frozenset({LIMIT_REFERENCE_PREV_CLOSE})
_ALLOWED_TOP_KEYS = frozenset({"schema_version", "limit_reference", "products", "contracts"})
_REQUIRED_PRODUCT_KEYS = frozenset({"fee_mode", *_FEE_KEYS, "margin_rate", "limit_pct", "tick_size"})
_ALLOWED_PRODUCT_KEYS = _REQUIRED_PRODUCT_KEYS | {"point_value", "maintenance_margin_rate"}
_ALLOWED_CONTRACT_KEYS = _ALLOWED_PRODUCT_KEYS | {"product_root"}
_PRODUCT_ROOT_RE = re.compile(r"^([A-Za-z]+(?:_[A-Za-z]+)?)")
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_TICK_EPS = 1e-9
_TS_UTC, _F64, _STR = pa.timestamp("ns", tz="UTC"), pa.float64(), pa.string()
_FIELD_BOUNDS = {
    "fee_open": (0.0, True, None, True), "fee_close": (0.0, True, None, True),
    "fee_close_today": (0.0, True, None, True), "margin_rate": (0.0, False, 1.0, True),
    "maintenance_margin_rate": (0.0, False, 1.0, True),
    "limit_pct": (0.0, False, 1.0, False), "tick_size": (0.0, False, None, True),
    "point_value": (0.0, False, None, True),
}
_FEES_SCHEMA = pa.schema([("contract_id", _STR), ("product_root", _STR), ("fee_mode", _STR),
                          ("fee_open", _F64), ("fee_close", _F64), ("fee_close_today", _F64),
                          ("tick_size", _F64), ("point_value", _F64), ("lot_size", pa.int64())])
_MARGIN_SCHEMA = pa.schema([("contract_id", _STR), ("product_root", _STR),
                            ("margin_rate", _F64), ("maintenance_margin_rate", _F64),
                            ("limit_pct", _F64), ("point_value", _F64)])
_LIMITS_SCHEMA = pa.schema([("contract_id", _STR), ("timestamp_utc", _TS_UTC), ("session_id", _STR),
                            ("prev_close", _F64), ("upper_limit", _F64), ("lower_limit", _F64)])
_SESSIONS_SCHEMA = pa.schema([("session_id", _STR), ("segment_index", pa.int32()),
                              ("start_utc", _TS_UTC), ("end_utc", _TS_UTC), ("view", _STR), ("calendar_hash", _STR)])


class CnFuturesRulesError(ValueError):
    """Domain error raised on invalid CN futures rule configs or execution inputs."""


@dataclass(frozen=True)
class ContractRule:
    contract_id: str; product_root: str; fee_mode: FeeMode
    fee_open: float; fee_close: float; fee_close_today: float
    margin_rate: float; limit_pct: float; tick_size: float; point_value: float | None = None
    lot_size: int = 1; maintenance_margin_rate: float | None = None


def _req_lot_size(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or int(value) < 1:
        raise CnFuturesRulesError(f"{field} must be a positive integer, got {value!r}")
    return int(value)


@dataclass(frozen=True)
class CnFuturesRuleSet:
    schema_version: str; limit_reference: str
    products: Mapping[str, Mapping[str, Any]]; contracts: Mapping[str, Mapping[str, Any]]
    rules_sha256: str

    def resolve(self, contract: str, *, slot: MarketSlot | None = None) -> ContractRule:
        cid = _req_str(contract, "contract")
        ov = self.contracts.get(cid, {})
        root = ov.get("product_root") or _infer_root(cid, self.products, slot=slot)
        base = self.products.get(root)
        if base is None:
            raise CnFuturesRulesError(f"Unknown CN futures product_root {root!r} for contract {cid!r}")
        m = {**base, **{k: v for k, v in ov.items() if k != "product_root"}}
        universe = getattr(slot, "universe", None) if slot is not None else None
        spec = universe.instrument_spec(cid) if universe is not None else None
        pv = (
            _req_float(spec.contract_multiplier,
                       f"slot.instrument_spec({cid!r}).contract_multiplier", lo=0.0, lo_inc=False)
            if spec is not None else m.get("point_value")
        )
        ls = (
            _req_lot_size(spec.lot_size, f"slot.instrument_spec({cid!r}).lot_size")
            if (spec is not None and hasattr(spec, "lot_size")) else 1
        )
        mm = m.get("maintenance_margin_rate", m["margin_rate"])
        if mm > m["margin_rate"]:
            raise CnFuturesRulesError(
                f"maintenance_margin_rate ({mm}) must be <= margin_rate ({m['margin_rate']}) for {cid!r}"
            )
        return ContractRule(cid, root, m["fee_mode"], m["fee_open"], m["fee_close"],
                            m["fee_close_today"], m["margin_rate"], m["limit_pct"], m["tick_size"], pv, ls, mm)


@dataclass(frozen=True)
class RuleTables:
    rules_sha256: str; limit_reference: str; calendar_hash: str
    fees: pa.Table; margin_rates: pa.Table; price_limits: pa.Table; trading_sessions: pa.Table


def _req_str(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise CnFuturesRulesError(f"{field} must be a non-empty trimmed string, got {value!r}")
    return value


def _req_float(value: Any, field: str, *, lo: float | None = None, lo_inc: bool = True,
               hi: float | None = None, hi_inc: bool = True) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(float(value)):
        raise CnFuturesRulesError(f"{field} must be a finite real number, got {value!r}")
    out = float(value)
    if lo is not None and (out < lo if lo_inc else out <= lo):
        raise CnFuturesRulesError(f"{field} must be {'>=' if lo_inc else '>'} {lo}, got {out!r}")
    if hi is not None and (out > hi if hi_inc else out >= hi):
        raise CnFuturesRulesError(f"{field} must be {'<=' if hi_inc else '<'} {hi}, got {out!r}")
    return out


def _norm_session_label(value: Any) -> str:
    if value is None or value is pd.NaT or value is pd.NA:
        raise CnFuturesRulesError(f"Invalid session label {value!r}: null values are not allowed")
    if isinstance(value, str):
        if _ISO_DATE_RE.fullmatch(value):
            try:
                return date.fromisoformat(value).isoformat()
            except ValueError:
                pass
        raise CnFuturesRulesError(f"Invalid session label {value!r}: expected YYYY-MM-DD date string")
    if isinstance(value, np.datetime64):
        try:
            ts = pd.Timestamp(value)
        except (ValueError, OverflowError, TypeError) as exc:
            raise CnFuturesRulesError(f"Invalid session label {value!r}: {exc}") from exc
        if pd.isna(ts):
            raise CnFuturesRulesError(f"Invalid session label {value!r}: null values are not allowed")
        value = ts
    if isinstance(value, (pd.Timestamp, datetime)):
        if pd.isna(value):
            raise CnFuturesRulesError(f"Invalid session label {value!r}: null values are not allowed")
        ns = value.nanosecond if isinstance(value, pd.Timestamp) else 0
        if value.hour or value.minute or value.second or value.microsecond or ns:
            raise CnFuturesRulesError(f"Invalid session label {value!r}: non-zero time-of-day is not allowed")
        try:
            return date(value.year, value.month, value.day).isoformat()
        except ValueError as exc:
            raise CnFuturesRulesError(f"Invalid session label {value!r}: {exc}") from exc
    if isinstance(value, date):
        return value.isoformat()
    raise CnFuturesRulesError(
        f"Invalid session label {value!r}: expected YYYY-MM-DD str, date, or midnight timestamp"
    )


def _norm_sessions(series: pd.Series) -> pd.Series:
    return pd.Series([_norm_session_label(v) for v in series], index=series.index, dtype="object")


def _resolve_session_col(frame: pd.DataFrame, *, required: bool = True) -> str | None:
    has_id, has_date = "session_id" in frame.columns, "session_date" in frame.columns
    if has_id and has_date:
        raise CnFuturesRulesError("bars must provide only one of 'session_id' or 'session_date', not both")
    if has_id:
        return "session_id"
    if has_date:
        return "session_date"
    if required:
        raise CnFuturesRulesError("bars must include 'session_id' or 'session_date'")
    return None


def _validate_fields(raw: Mapping[str, Any], *, prefix: str, require_all: bool) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise CnFuturesRulesError(f"{prefix} must be a mapping")
    unknown = sorted(set(raw) - (_ALLOWED_PRODUCT_KEYS if require_all else _ALLOWED_CONTRACT_KEYS))
    if unknown:
        raise CnFuturesRulesError(f"{prefix} contains unknown fields: {unknown}")
    if require_all:
        missing = sorted(_REQUIRED_PRODUCT_KEYS - set(raw))
        if missing:
            raise CnFuturesRulesError(f"{prefix} is missing required fields: {missing}")
    clean: dict[str, Any] = {}
    if "product_root" in raw:
        clean["product_root"] = _req_str(raw["product_root"], f"{prefix}.product_root")
    if "fee_mode" in raw:
        mode = _req_str(raw["fee_mode"], f"{prefix}.fee_mode")
        if mode not in _ALLOWED_FEE_MODES:
            raise CnFuturesRulesError(f"{prefix}.fee_mode must be in {sorted(_ALLOWED_FEE_MODES)}, got {mode!r}")
        clean["fee_mode"] = mode
    for key, (lo, lo_inc, hi, hi_inc) in _FIELD_BOUNDS.items():
        if key in raw:
            clean[key] = _req_float(raw[key], f"{prefix}.{key}", lo=lo, lo_inc=lo_inc, hi=hi, hi_inc=hi_inc)
    return clean


def _infer_root(contract: str, products: Mapping[str, Any], *, slot: MarketSlot | None = None) -> str:
    if slot is not None:
        slot_root = getattr(slot.bar_feed, "root", None)
        if isinstance(slot_root, str) and slot_root in products:
            return slot_root
    match = _PRODUCT_ROOT_RE.match(contract.split(".", 1)[0])
    if match:
        for cand in (match.group(1), match.group(1).upper()):
            if cand in products:
                return cand
    raise CnFuturesRulesError(f"Cannot infer product_root for contract {contract!r}")


def parse_cn_futures_rules(payload: Mapping[str, Any]) -> CnFuturesRuleSet:
    """Validate rules payload and return a deeply immutable ruleset with SHA-256."""
    if not isinstance(payload, Mapping):
        raise CnFuturesRulesError("CN futures rules payload must be a JSON object")
    unknown_top = sorted(set(payload) - _ALLOWED_TOP_KEYS)
    if unknown_top:
        raise CnFuturesRulesError(f"Unknown top-level fields in CN futures rules: {unknown_top}")
    schema_version = _req_str(payload.get("schema_version"), "schema_version")
    if schema_version != SCHEMA_VERSION:
        raise CnFuturesRulesError(f"Unsupported schema_version {schema_version!r}; expected {SCHEMA_VERSION!r}")
    limit_ref = _req_str(payload.get("limit_reference"), "limit_reference")
    if limit_ref not in _ALLOWED_LIMIT_REFS:
        raise CnFuturesRulesError(f"Unsupported limit_reference {limit_ref!r}; expected {sorted(_ALLOWED_LIMIT_REFS)}")

    raw_products = payload.get("products")
    if not isinstance(raw_products, Mapping) or not raw_products:
        raise CnFuturesRulesError("products must be a non-empty mapping")
    products = {
        _req_str(r, "products key"): _validate_fields(e, prefix=f"products.{r}", require_all=True)
        for r, e in raw_products.items()
    }
    for root, prod in products.items():
        if "maintenance_margin_rate" in prod and prod["maintenance_margin_rate"] > prod["margin_rate"]:
            raise CnFuturesRulesError(
                f"products.{root}.maintenance_margin_rate ({prod['maintenance_margin_rate']}) "
                f"must be <= margin_rate ({prod['margin_rate']})"
            )
    raw_contracts = payload.get("contracts", {})
    if not isinstance(raw_contracts, Mapping):
        raise CnFuturesRulesError("contracts must be a mapping")
    contracts: dict[str, dict[str, Any]] = {}
    for cid, entry in raw_contracts.items():
        clean_cid = _req_str(cid, "contracts key")
        ov = _validate_fields(entry, prefix=f"contracts.{clean_cid}", require_all=False)
        root = ov.get("product_root")
        if root is not None and root not in products:
            raise CnFuturesRulesError(f"contracts.{clean_cid}.product_root {root!r} not in products")
        resolved_root = root if root is not None else _infer_root(clean_cid, products)
        if "fee_mode" in ov and ov["fee_mode"] != products[resolved_root]["fee_mode"]:
            missing_fees = [k for k in _FEE_KEYS if k not in ov]
            if missing_fees:
                raise CnFuturesRulesError(
                    f"contracts.{clean_cid} switches fee_mode to {ov['fee_mode']!r} and must declare {missing_fees}"
                )
        merged = {**products[resolved_root], **{k: v for k, v in ov.items() if k != "product_root"}}
        if "maintenance_margin_rate" in merged and merged["maintenance_margin_rate"] > merged["margin_rate"]:
            raise CnFuturesRulesError(
                f"contracts.{clean_cid}.maintenance_margin_rate ({merged['maintenance_margin_rate']}) "
                f"must be <= margin_rate ({merged['margin_rate']})"
            )
        contracts[clean_cid] = ov

    canonical = {"schema_version": schema_version, "limit_reference": limit_ref, "products": products, "contracts": contracts}
    digest = hashlib.sha256(
        json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()
    return CnFuturesRuleSet(
        schema_version, limit_ref,
        MappingProxyType({k: MappingProxyType(v) for k, v in products.items()}),
        MappingProxyType({k: MappingProxyType(v) for k, v in contracts.items()}),
        digest,
    )


def load_cn_futures_rules_from_bytes(
    raw_bytes: bytes, *, suffix: str, label: str = "<memory>"
) -> CnFuturesRuleSet:
    """Parse a standalone CN futures rules snapshot strictly from verified bytes."""
    if suffix.lower() in (".yaml", ".yml"):
        from pydantic import ValidationError
        from utils.config.loader import load_yaml_text
        from utils.config.schemas.markets import CnFuturesRulesConfig

        try:
            raw = load_yaml_text(raw_bytes.decode("utf-8"))
            if "extends" in raw:
                raw_extends = raw.pop("extends")
                if isinstance(raw_extends, list) and len(raw_extends) == 0:
                    pass
                elif isinstance(raw_extends, (str, list)):
                    raise ConfigError("standalone CN futures rules snapshot does not support non-empty extends")
                else:
                    raise ConfigError(f"extends must be str or list[str], got {type(raw_extends).__name__}")
            CnFuturesRulesConfig.model_validate(raw)
        except (UnicodeDecodeError, ConfigError, ValidationError) as exc:
            raise CnFuturesRulesError(f"Invalid YAML in CN futures rules {label}: {exc}") from exc
    else:
        try:
            raw = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise CnFuturesRulesError(f"Invalid JSON in CN futures rules {label}: {exc}") from exc
    return parse_cn_futures_rules(raw)


def load_cn_futures_rules(path: str | Path | None = None) -> CnFuturesRuleSet:
    target = DEFAULT_RULES_PATH if path is None else Path(path)
    if not target.is_file():
        raise CnFuturesRulesError(f"CN futures rules file not found: {target}")
    if target.suffix.lower() in (".yaml", ".yml"):
        from pydantic import ValidationError
        from utils.config.schemas.markets import CnFuturesRulesConfig, load_market_yaml
        try:
            CnFuturesRulesConfig.model_validate(raw := load_market_yaml(target))
        except (ConfigError, ValidationError) as exc:
            raise CnFuturesRulesError(f"Invalid YAML in CN futures rules file {target}: {exc}") from exc
    else:
        try:
            raw = json.loads(target.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise CnFuturesRulesError(f"Invalid JSON in CN futures rules file {target}: {exc}") from exc
    return parse_cn_futures_rules(raw)


@lru_cache(maxsize=1)
def _default_rules() -> CnFuturesRuleSet:
    return load_cn_futures_rules()


def _is_scalar(value: Any) -> bool:
    return np.ndim(value) == 0 and not isinstance(value, (pd.Series, pd.Index, pd.DataFrame))


def fee(
    contract: str, offset: OffsetKind | Sequence[str] | np.ndarray | pd.Series,
    lots: float | Sequence[float] | np.ndarray | pd.Series,
    price: float | Sequence[float] | np.ndarray | pd.Series, *,
    rules: CnFuturesRuleSet | None = None, multiplier: float | None = None, slot: MarketSlot | None = None,
) -> float | np.ndarray:
    """Compute CN futures transaction fee(s) for open, close, or close_today."""
    rule = (_default_rules() if rules is None else rules).resolve(contract, slot=slot)
    scalar = _is_scalar(offset) and _is_scalar(lots) and _is_scalar(price)
    if isinstance(lots, bool) or isinstance(price, bool) or np.asarray(lots).dtype == bool or np.asarray(price).dtype == bool:
        raise CnFuturesRulesError("lots and price must be numeric, not boolean")
    offset_b, lots_b, price_b = np.broadcast_arrays(
        np.asarray(offset, dtype=object), np.asarray(lots, dtype=np.float64), np.asarray(price, dtype=np.float64)
    )
    if not np.all(np.isfinite(lots_b)) or np.any(lots_b < 0.0):
        raise CnFuturesRulesError("lots must be finite and non-negative")
    if not np.all(np.isfinite(price_b)) or np.any(price_b < 0.0) or np.any((lots_b > 0.0) & (price_b <= 0.0)):
        raise CnFuturesRulesError("price must be finite and positive for non-zero lots")

    rate_map = {"open": rule.fee_open, "close": rule.fee_close, "close_today": rule.fee_close_today}
    rates = np.empty(offset_b.shape, dtype=np.float64)
    for idx, off in enumerate(offset_b.ravel()):
        if not isinstance(off, str) or off not in _ALLOWED_OFFSETS:
            raise CnFuturesRulesError(f"offset must be one of {sorted(_ALLOWED_OFFSETS)}, got {off!r}")
        rates.ravel()[idx] = rate_map[off]
    if rule.fee_mode == "per_lot":
        out = lots_b * rates
    else:
        mult = _req_float(multiplier, "multiplier", lo=0.0, lo_inc=False) if multiplier is not None else rule.point_value
        if mult is None:
            raise CnFuturesRulesError(f"notional_rate fee for {contract!r} requires multiplier or slot point_value")
        out = lots_b * price_b * mult * rates
    return float(out.item()) if scalar else out


def margin_rate(contract: str, *, rules: CnFuturesRuleSet | None = None) -> float:
    return (_default_rules() if rules is None else rules).resolve(contract).margin_rate


def limit_prices(
    bars: pd.DataFrame, contract: str, *, rules: CnFuturesRuleSet | None = None,
    prev_close: float | Sequence[float] | np.ndarray | pd.Series | None = None,
    calendar: CalendarSlot | None = None, initial_prev_close: float | None = None,
) -> pd.DataFrame:
    """Compute per-bar upper/lower price limits rounded to tick size (strictly causal)."""
    if not isinstance(bars, pd.DataFrame):
        raise CnFuturesRulesError("bars must be a pandas DataFrame")
    rule = (_default_rules() if rules is None else rules).resolve(contract)
    frame = bars.loc[bars["instrument_id"] == contract] if "instrument_id" in bars.columns else bars
    sess_col = _resolve_session_col(frame, required=False)
    if frame.empty:
        return pd.DataFrame(columns=["prev_close", "upper_limit", "lower_limit"], index=frame.index, dtype="float64")
    sess = _norm_sessions(frame[sess_col]) if sess_col is not None else None

    if prev_close is not None:
        if _is_scalar(prev_close):
            prev_arr = np.full(len(frame), _req_float(prev_close, "prev_close", lo=0.0, lo_inc=False), dtype=np.float64)
        else:
            prev_arr = np.asarray(prev_close, dtype=np.float64)
            if prev_arr.shape != (len(frame),):
                raise CnFuturesRulesError(f"prev_close shape {prev_arr.shape} != ({len(frame)},)")
    elif "prev_close" in frame.columns:
        prev_arr = frame["prev_close"].to_numpy(dtype=np.float64, copy=False)
    else:
        if "close" not in frame.columns:
            raise CnFuturesRulesError("bars must include a 'close' column to compute prev_close")
        if sess is None:
            raise CnFuturesRulesError("bars must include 'session_id' or 'session_date'")
        if sess.duplicated().any():
            raise CnFuturesRulesError(
                "limit_prices requires at most one row per session when deriving prev_close from close; "
                "pass explicit prev_close or use build_rule_tables for intraday bars"
            )
        session_closes = pd.Series(frame["close"].to_numpy(dtype=np.float64), index=sess).sort_index()
        if calendar is not None:
            cal_days = [d.strftime("%Y-%m-%d") for d in calendar.sessions(session_closes.index.min(), session_closes.index.max())]
            session_closes = session_closes.reindex(cal_days)
        prev_by_session = session_closes.shift(1)
        if initial_prev_close is not None and not prev_by_session.empty:
            prev_by_session.iloc[0] = _req_float(initial_prev_close, "initial_prev_close", lo=0.0, lo_inc=False)
        prev_arr = sess.map(prev_by_session).to_numpy(dtype=np.float64)

    valid = ~np.isnan(prev_arr)
    if np.any(~np.isfinite(prev_arr[valid])) or np.any(prev_arr[valid] <= 0.0):
        raise CnFuturesRulesError("prev_close values must be finite and positive")
    tick = rule.tick_size
    upper, lower = np.full(len(frame), np.nan, dtype=np.float64), np.full(len(frame), np.nan, dtype=np.float64)
    if np.any(valid):
        upper[valid] = np.round(np.floor(prev_arr[valid] * (1.0 + rule.limit_pct) / tick + _TICK_EPS) * tick, 10)
        lower[valid] = np.round(np.ceil(prev_arr[valid] * (1.0 - rule.limit_pct) / tick - _TICK_EPS) * tick, 10)
    return pd.DataFrame({"prev_close": prev_arr, "upper_limit": upper, "lower_limit": lower}, index=frame.index)


def order_rejected(
    side: str | Sequence[str] | np.ndarray | pd.Series, price_or_bar: Any,
    limits: pd.DataFrame | Mapping[str, Any], *, eps: float = 1e-9,
) -> bool | np.ndarray:
    """Reject buy at/above upper limit, sell at/below lower limit, or when limits are missing."""
    eps_val = _req_float(eps, "eps", lo=0.0)
    if isinstance(price_or_bar, (pd.DataFrame, Mapping)):
        key = next((k for k in ("price", "close") if k in price_or_bar), None)
        if key is None:
            raise CnFuturesRulesError("price_or_bar must contain 'price' or 'close'")
        val = price_or_bar[key]
        price_arr, price_scalar = np.asarray(val, dtype=np.float64), (not isinstance(price_or_bar, pd.DataFrame) and _is_scalar(val))
    else:
        price_arr, price_scalar = np.asarray(price_or_bar, dtype=np.float64), _is_scalar(price_or_bar)

    if isinstance(limits, (pd.DataFrame, Mapping)) and "upper_limit" in limits and "lower_limit" in limits:
        up, lo = limits["upper_limit"], limits["lower_limit"]
        upper_arr, lower_arr = np.asarray(up, dtype=np.float64), np.asarray(lo, dtype=np.float64)
        limits_scalar = not isinstance(limits, pd.DataFrame) and _is_scalar(up) and _is_scalar(lo)
    else:
        raise CnFuturesRulesError("limits must be a DataFrame or Mapping with 'upper_limit' and 'lower_limit'")

    side_scalar = _is_scalar(side)
    side_b, price_b, upper_b, lower_b = np.broadcast_arrays(np.asarray(side, dtype=object), price_arr, upper_arr, lower_arr)
    if not np.all(np.isfinite(price_b)):
        raise CnFuturesRulesError("order price must be finite")
    is_buy, is_sell = np.zeros(side_b.shape, dtype=bool), np.zeros(side_b.shape, dtype=bool)
    for idx, raw_side in enumerate(side_b.ravel()):
        if not isinstance(raw_side, str) or raw_side.strip().lower() not in ("buy", "sell"):
            raise CnFuturesRulesError(f"side must be 'buy' or 'sell', got {raw_side!r}")
        (is_buy if raw_side.strip().lower() == "buy" else is_sell).ravel()[idx] = True
    rejected = (
        (is_buy & (~np.isfinite(upper_b) | (price_b >= upper_b - eps_val)))
        | (is_sell & (~np.isfinite(lower_b) | (price_b <= lower_b + eps_val)))
    )
    return bool(rejected.item()) if (side_scalar and price_scalar and limits_scalar) else rejected


def _rules_table(resolved: Sequence[ContractRule], schema: pa.Schema) -> pa.Table:
    def _val(r: ContractRule, c: str) -> Any:
        if c == "point_value":
            return float(r.point_value) if r.point_value is not None else None
        if c == "maintenance_margin_rate":
            return r.margin_rate if r.maintenance_margin_rate is None else r.maintenance_margin_rate
        return getattr(r, c)

    return pa.Table.from_pydict({c: [_val(r, c) for r in resolved] for c in schema.names}, schema=schema)


def build_rule_tables(
    contracts: Sequence[str], bars: pd.DataFrame, slot: MarketSlot, *,
    rules: CnFuturesRuleSet | None = None, initial_prev_close: Mapping[str, float] | None = None,
    bucket_strategy: str | None = "segment_anchored",
) -> RuleTables:
    """Build pyarrow-writable rule tables (fees, margins, limits, sessions) for subprocesses."""
    if not isinstance(contracts, Sequence) or isinstance(contracts, str) or not contracts:
        raise CnFuturesRulesError("contracts must be a non-empty sequence of contract IDs")
    if not isinstance(bars, pd.DataFrame):
        raise CnFuturesRulesError("bars must be a pandas DataFrame")
    ruleset = _default_rules() if rules is None else rules
    contract_ids = [_req_str(c, "contract") for c in contracts]
    if len(set(contract_ids)) != len(contract_ids):
        raise CnFuturesRulesError("contracts must not contain duplicates")
    resolved = [ruleset.resolve(cid, slot=slot) for cid in contract_ids]
    fees_table, margin_table = _rules_table(resolved, _FEES_SCHEMA), _rules_table(resolved, _MARGIN_SCHEMA)

    view, cal_hash, init_map, limit_parts = getattr(slot.bar_feed, "view", "ETH"), slot.calendar.calendar_hash, initial_prev_close or {}, []
    _resolve_session_col(bars, required=False)
    if not bars.empty:
        missing = sorted({"instrument_id", "timestamp_utc", "close", "frequency"} - set(bars.columns))
        if missing:
            raise CnFuturesRulesError(f"bars is missing required columns: {missing}")
        sess_col = _resolve_session_col(bars)
        freqs = bars["frequency"].dropna().unique()
        if len(freqs) != 1 or bars["frequency"].isna().any():
            raise CnFuturesRulesError(f"bars['frequency'] must have exactly one non-null value, got {list(freqs)!r}")
        freq = _req_str(freqs[0], "frequency")
        norm_sess = _norm_sessions(bars[sess_col])
        bar_ts = pd.DatetimeIndex(bars["timestamp_utc"]).tz_convert("UTC").as_unit("ns")
        start_day, end_day = norm_sess.min(), norm_sess.max()
        cal_sessions = slot.calendar.sessions(start_day, end_day)
        grid = slot.calendar.bar_grid(freq, start_day, end_day, view=view, bucket_strategy=bucket_strategy)
        grid_sess = _norm_sessions(grid["session_id"])
        grid_ts = pd.DatetimeIndex(grid["timestamp_utc"]).tz_convert("UTC").as_unit("ns")
        expected_keys = set(zip(grid_sess, grid_ts))
        for day_str, ts_ns in zip(norm_sess, bar_ts):
            if (day_str, ts_ns) not in expected_keys:
                raise CnFuturesRulesError(
                    f"bar (session_id={day_str!r}, timestamp_utc={ts_ns.isoformat()}) is outside {view} {freq} bar_grid"
                )

        grid_terminal = pd.Series(grid_ts, index=grid_sess).groupby(level=0, sort=True).last()
        cal_days = [d.strftime("%Y-%m-%d") for d in cal_sessions]
        for cid in contract_ids:
            mask = bars["instrument_id"] == cid
            if not mask.any():
                continue
            sub, sub_sess, sub_ts = bars.loc[mask], norm_sess.loc[mask], bar_ts[mask.to_numpy()]
            obs_close: dict[tuple[str, pd.Timestamp], float] = {}
            for d_str, t_ns, px in zip(sub_sess, sub_ts, sub["close"].to_numpy(dtype=np.float64)):
                if (d_str, t_ns) in obs_close:
                    raise CnFuturesRulesError(f"Duplicate bar key for {cid}: session_id={d_str!r}, timestamp_utc={t_ns.isoformat()}")
                obs_close[(d_str, t_ns)] = px
            term_series = pd.Series(
                [obs_close.get((d, grid_terminal[d]), np.nan) if d in grid_terminal.index else np.nan for d in cal_days],
                index=cal_days, dtype="float64",
            )
            prev_by_sess = term_series.shift(1)
            if cid in init_map:
                prev_by_sess.loc[sub_sess.min()] = _req_float(init_map[cid], "initial_prev_close", lo=0.0, lo_inc=False)
            lim = limit_prices(sub, cid, rules=ruleset, prev_close=sub_sess.map(prev_by_sess).to_numpy(dtype=np.float64))
            limit_parts.append(pd.DataFrame({
                "contract_id": cid, "session_id": sub_sess.to_numpy(), "timestamp_utc": sub_ts,
                "prev_close": lim["prev_close"].to_numpy(dtype=np.float64),
                "upper_limit": lim["upper_limit"].to_numpy(dtype=np.float64),
                "lower_limit": lim["lower_limit"].to_numpy(dtype=np.float64),
            }))
    else:
        cal_sessions = slot.calendar.sessions()

    limits_table = (
        pa.Table.from_pandas(pd.concat(limit_parts, ignore_index=True), schema=_LIMITS_SCHEMA, preserve_index=False)
        if limit_parts else pa.Table.from_pydict({f.name: [] for f in _LIMITS_SCHEMA}, schema=_LIMITS_SCHEMA)
    )
    sess_rows = [
        (day_str, i, pd.Timestamp(s).tz_convert("UTC").as_unit("ns"), pd.Timestamp(e).tz_convert("UTC").as_unit("ns"))
        for day_ts in cal_sessions
        for day_str in (day_ts.strftime("%Y-%m-%d"),)
        for sess_obj in (slot.calendar.session_on(day_str, view),) if sess_obj is not None and sess_obj.segments
        for i, (s, e) in enumerate(sess_obj.segments)
    ]
    empty_ts = pd.Series([], dtype="datetime64[ns, UTC]")
    sessions_df = pd.DataFrame({
        "session_id": pd.Series([r[0] for r in sess_rows], dtype="object"),
        "segment_index": pd.Series([r[1] for r in sess_rows], dtype="int32"),
        "start_utc": pd.DatetimeIndex([r[2] for r in sess_rows], tz="UTC").as_unit("ns") if sess_rows else empty_ts,
        "end_utc": pd.DatetimeIndex([r[3] for r in sess_rows], tz="UTC").as_unit("ns") if sess_rows else empty_ts,
        "view": pd.Series([view] * len(sess_rows), dtype="object"),
        "calendar_hash": pd.Series([cal_hash] * len(sess_rows), dtype="object"),
    })
    return RuleTables(
        ruleset.rules_sha256, ruleset.limit_reference, cal_hash, fees_table, margin_table,
        limits_table, pa.Table.from_pandas(sessions_df, schema=_SESSIONS_SCHEMA, preserve_index=False),
    )
