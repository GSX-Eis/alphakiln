"""Generic multi-market execution rules (execution_rules.v1) and Arrow rule-table exporter."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from functools import lru_cache
import hashlib, json, math, re, warnings
from numbers import Integral, Real
from pathlib import Path
from types import MappingProxyType
from typing import Annotated, Any, Literal

import numpy as np
import pandas as pd
import pyarrow as pa
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictFloat, StrictInt, ValidationError, field_validator, model_validator

from utils.config.loader import ConfigError, load_yaml_text, resolve_yaml_dict
from utils.slots.contracts import CalendarSlot, InstrumentSpec, MarketSlot, qty_step_precision

SCHEMA_VERSION = "execution_rules.v1"
LEGACY_SCHEMA_VERSION = "cn_futures_rules.v1"
LIMIT_REFERENCE_PREV_CLOSE = "prev_close"
DEFAULT_RULES_PATH = Path(__file__).resolve().parents[2] / "config" / "markets" / "cn_futures" / "rules.yaml"

FeeMode = Literal["per_lot", "notional_rate"]
OffsetKind = Literal["open", "close", "close_today"]
ProductRootInference = Literal["none", "prefix_alpha"]
InstrumentKind = Literal["spot", "dated_futures", "linear_perp", "inverse_perp", "option", "equity", "futures"]

_ALLOWED_OFFSETS = frozenset({"open", "close", "close_today"})
_FEE_KEYS = ("fee_open", "fee_close", "fee_close_today")
_LEGACY_TOP_KEYS = frozenset({"schema_version", "limit_reference", "products", "contracts"})
_REQUIRED_RULE_KEYS = frozenset({"fee_mode", *_FEE_KEYS, "margin_rate", "tick_size"})
_FLOAT_RULE_KEYS = frozenset({*_FEE_KEYS, "margin_rate", "limit_pct", "tick_size", "point_value", "maintenance_margin_rate"})
_PREFIX_ALPHA_RE = re.compile(r"^([A-Za-z]+(?:_[A-Za-z]+)?)")
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_TICK_EPS = 1e-9
_NS_PER_HOUR = 3_600_000_000_000
_TS_UTC, _F64, _STR = pa.timestamp("ns", tz="UTC"), pa.float64(), pa.string()
_FEES_SCHEMA = pa.schema([("contract_id", _STR), ("product_root", _STR), ("fee_mode", _STR),
                          ("fee_open", _F64), ("fee_close", _F64), ("fee_close_today", _F64),
                          ("tick_size", _F64), ("point_value", _F64), ("lot_size", pa.int64()),
                          ("qty_step", _F64), ("min_qty", _F64), ("min_notional", _F64),
                          ("size_precision", pa.int32())])
_MARGIN_SCHEMA = pa.schema([("contract_id", _STR), ("product_root", _STR),
                            ("margin_rate", _F64), ("maintenance_margin_rate", _F64),
                            ("limit_pct", _F64), ("point_value", _F64)])
_LIMITS_SCHEMA = pa.schema([("contract_id", _STR), ("timestamp_utc", _TS_UTC), ("session_id", _STR),
                            ("prev_close", _F64), ("upper_limit", _F64), ("lower_limit", _F64)])
_SESSIONS_SCHEMA = pa.schema([("session_id", _STR), ("segment_index", pa.int32()),
                              ("start_utc", _TS_UTC), ("end_utc", _TS_UTC), ("view", _STR), ("calendar_hash", _STR)])

_StrictNum = StrictFloat | StrictInt
_NonNegNum = Annotated[_StrictNum, Field(ge=0, allow_inf_nan=False)]
_PosNum = Annotated[_StrictNum, Field(gt=0, allow_inf_nan=False)]
_Rate01 = Annotated[_StrictNum, Field(gt=0, le=1, allow_inf_nan=False)]
_LimitPct = Annotated[_StrictNum, Field(gt=0, lt=1, allow_inf_nan=False)]


class ExecutionRulesError(ValueError):
    """Domain error raised on invalid execution rule configs or execution inputs."""


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class FeeModelSpec(_StrictModel):
    kind: Literal["offset_schedule", "maker_taker", "flat_bps"] = "offset_schedule"
    supports_close_today: StrictBool = False
    stamp_duty_sell_rate: _NonNegNum = 0.0


class MarginModelSpec(_StrictModel):
    kind: Literal["none", "portfolio_margin", "futures_margin", "isolated_cross_mmr"] = "futures_margin"
    liquidation_price_source: Literal["bar_close", "mark_price"] = "bar_close"


class CarryModelSpec(_StrictModel):
    kind: Literal["none", "funding_rate", "borrow_dividend"] = "none"
    settlement_hours: tuple[StrictInt, ...] | None = None

    @field_validator("settlement_hours")
    @classmethod
    def _valid_hours(cls, v: tuple[int, ...] | None) -> tuple[int, ...] | None:
        if v is not None and (not v or any(h < 1 or h > 24 for h in v) or len(set(v)) != len(v)):
            raise ValueError("carry_model.settlement_hours entries must be unique integers in [1, 24]")
        return v


def funding_settlement_hour_matches(ts_ns: int, settlement_hours: Sequence[int] | None) -> bool:
    """Check whether UTC nanosecond ``ts_ns`` lands on an exact whole-hour funding schedule.

    Single-entry ``(h,)`` with ``24 % h == 0`` denotes a repeating UTC cadence (e.g. ``[8] -> {0,8,16}``,
    ``[4] -> every 4h``, ``[1] -> every 1h``, ``[24] -> {0}``); multi-entry or non-divisor values denote
    explicit UTC settlement hours (``24`` maps to ``0``).
    """
    if settlement_hours is None:
        return True
    if not settlement_hours or ts_ns % _NS_PER_HOUR != 0:
        return False
    vals = [int(h) for h in settlement_hours]
    if any(h < 1 or h > 24 for h in vals):
        return False
    hour = (ts_ns // _NS_PER_HOUR) % 24
    if len(vals) == 1:
        h = vals[0]
        return (hour % h == 0) if (24 % h == 0) else (hour == h)
    return hour in {h % 24 for h in vals}


class PriceLimitModelSpec(_StrictModel):
    enabled: StrictBool = True
    limit_reference: Literal["prev_close", "none"] = LIMIT_REFERENCE_PREV_CLOSE

    @model_validator(mode="before")
    @classmethod
    def _default_ref(cls, data: Any) -> Any:
        return {**data, "limit_reference": "none"} if (isinstance(data, Mapping) and data.get("enabled") is False and "limit_reference" not in data) else data

    @model_validator(mode="after")
    def _check_ref(self) -> PriceLimitModelSpec:
        if self.enabled and self.limit_reference == "none":
            raise ValueError("price_limit_model.limit_reference cannot be 'none' when enabled=True")
        if not self.enabled and self.limit_reference != "none":
            raise ValueError("price_limit_model.limit_reference must be 'none' when enabled=False")
        return self


class FillModelSpec(_StrictModel):
    kind: Literal["bar_open", "bar_close", "l2_orderbook"] = "bar_open"
    t_plus: StrictInt = Field(default=0, ge=0)


class _RuleFieldsMixin(_StrictModel):
    @model_validator(mode="after")
    def _check_mmr(self) -> Any:
        mmr, mr = getattr(self, "maintenance_margin_rate", None), getattr(self, "margin_rate", None)
        if mmr is not None and mr is not None and mmr > mr:
            raise ValueError(f"maintenance_margin_rate ({mmr}) must be <= margin_rate ({mr})")
        return self


class RuleEntrySpec(_RuleFieldsMixin):
    fee_mode: FeeMode; fee_open: _NonNegNum; fee_close: _NonNegNum; fee_close_today: _NonNegNum
    margin_rate: _Rate01; limit_pct: _LimitPct | None = None; tick_size: _PosNum
    point_value: _PosNum | None = None; maintenance_margin_rate: _Rate01 | None = None


class ContractOverrideSpec(_RuleFieldsMixin):
    product_root: str | None = None; instrument_kind: InstrumentKind | None = None
    fee_mode: FeeMode | None = None; fee_open: _NonNegNum | None = None
    fee_close: _NonNegNum | None = None; fee_close_today: _NonNegNum | None = None
    margin_rate: _Rate01 | None = None; limit_pct: _LimitPct | None = None
    tick_size: _PosNum | None = None; point_value: _PosNum | None = None
    maintenance_margin_rate: _Rate01 | None = None

    @field_validator("product_root")
    @classmethod
    def _valid_root(cls, v: str | None) -> str | None:
        return None if v is None else _req_str(v, "product_root")


def _canonical_entry(entry: RuleEntrySpec | ContractOverrideSpec) -> dict[str, Any]:
    return {k: (float(v) if k in _FLOAT_RULE_KEYS else v) for k, v in entry.model_dump(mode="json", exclude_none=True).items()}


def _is_complete(ov: Mapping[str, Any], *, require_limit: bool) -> bool:
    return (_REQUIRED_RULE_KEYS | ({"limit_pct"} if require_limit else set())).issubset(ov)


def _merge_override(cid: str, base: Mapping[str, Any], ov: Mapping[str, Any]) -> dict[str, Any]:
    if "fee_mode" in ov and ov["fee_mode"] != base["fee_mode"]:
        if missing := [k for k in _FEE_KEYS if k not in ov]:
            raise ValueError(f"contracts.{cid} switches fee_mode to {ov['fee_mode']!r} and must declare {missing}")
    merged = {**base, **{k: v for k, v in ov.items() if k not in ("product_root", "instrument_kind")}}
    if "maintenance_margin_rate" in merged and merged["maintenance_margin_rate"] > merged["margin_rate"]:
        raise ValueError(f"contracts.{cid}.maintenance_margin_rate ({merged['maintenance_margin_rate']}) must be <= margin_rate ({merged['margin_rate']})")
    return merged


class ExecutionRulesConfig(_StrictModel):
    schema_version: Literal["execution_rules.v1"]
    limit_reference: Literal["prev_close", "none"] | None = None
    product_root_inference: ProductRootInference = "none"
    fee_model: FeeModelSpec = Field(default_factory=FeeModelSpec)
    margin_model: MarginModelSpec = Field(default_factory=MarginModelSpec)
    carry_model: CarryModelSpec = Field(default_factory=CarryModelSpec)
    price_limit_model: PriceLimitModelSpec = Field(default_factory=PriceLimitModelSpec)
    fill_model: FillModelSpec = Field(default_factory=FillModelSpec)
    defaults: dict[InstrumentKind, RuleEntrySpec] = Field(default_factory=dict)
    products: dict[str, RuleEntrySpec] = Field(default_factory=dict)
    contracts: dict[str, ContractOverrideSpec] = Field(default_factory=dict)

    @field_validator("products", "contracts")
    @classmethod
    def _valid_keys(cls, value: dict[str, Any]) -> dict[str, Any]:
        for k in value:
            _req_str(k, "mapping key")
        return value

    @model_validator(mode="after")
    def _validate_cross_fields(self) -> ExecutionRulesConfig:
        if self.limit_reference is not None and self.limit_reference != self.price_limit_model.limit_reference:
            raise ValueError(f"limit_reference ({self.limit_reference!r}) conflicts with price_limit_model.limit_reference")
        if not (self.products or self.defaults or self.contracts):
            raise ValueError("execution rules must declare at least one entry in products, defaults, or contracts")
        req_limit = self.price_limit_model.enabled
        if req_limit:
            for sec, mp in (("products", self.products), ("defaults", self.defaults)):
                for k, e in mp.items():
                    if e.limit_pct is None:
                        raise ValueError(f"{sec}.{k}.limit_pct is required when price_limit_model.enabled=True")
        else:
            for sec, mp in (("products", self.products), ("defaults", self.defaults), ("contracts", self.contracts)):
                for k, e in mp.items():
                    if e.limit_pct is not None:
                        raise ValueError(f"{sec}.{k}.limit_pct is not allowed when price_limit_model.enabled=False")
        for cid, ov in self.contracts.items():
            ov_d, base = _canonical_entry(ov), None
            if ov.product_root is not None:
                if ov.product_root not in self.products:
                    raise ValueError(f"contracts.{cid}.product_root {ov.product_root!r} not in products")
                base = self.products[ov.product_root]
            elif ov.instrument_kind is not None:
                if ov.instrument_kind not in self.defaults:
                    raise ValueError(f"contracts.{cid}.instrument_kind {ov.instrument_kind!r} not in defaults")
                base = self.defaults[ov.instrument_kind]
            elif not _is_complete(ov_d, require_limit=req_limit) and not (self.products or self.defaults):
                missing = sorted((_REQUIRED_RULE_KEYS | ({"limit_pct"} if req_limit else set())) - set(ov_d))
                raise ValueError(f"contracts.{cid} is missing required fields: {missing}")
            if base is not None:
                _merge_override(cid, _canonical_entry(base), ov_d)
        return self


@dataclass(frozen=True)
class ContractRule:
    contract_id: str; product_root: str; fee_mode: FeeMode
    fee_open: float; fee_close: float; fee_close_today: float
    margin_rate: float; limit_pct: float | None; tick_size: float; point_value: float | None = None
    lot_size: int | None = 1; maintenance_margin_rate: float | None = None
    qty_step: float = 1.0; min_qty: float = 1.0; min_notional: float = 0.0; size_precision: int = 0


def _req_lot_size(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or int(value) < 1:
        raise ExecutionRulesError(f"{field} must be a positive integer, got {value!r}")
    return int(value)


def _first_str(*cands: Any) -> str | None:
    return next((c for c in cands if isinstance(c, str) and c.strip() and c == c.strip() and "\x00" not in c), None)


def _infer_prefix_alpha_root(contract: str, products: Mapping[str, Any]) -> str | None:
    if m := _PREFIX_ALPHA_RE.match(contract.split(".", 1)[0]):
        return next((c for c in (m.group(1), m.group(1).upper()) if c in products), None)
    return None


@dataclass(frozen=True)
class ExecutionRuleSet:
    schema_version: str; product_root_inference: ProductRootInference
    fee_model: FeeModelSpec; margin_model: MarginModelSpec; carry_model: CarryModelSpec
    price_limit_model: PriceLimitModelSpec; fill_model: FillModelSpec
    defaults: Mapping[str, Mapping[str, Any]]; products: Mapping[str, Mapping[str, Any]]
    contracts: Mapping[str, Mapping[str, Any]]; rules_hash: str

    @property
    def rules_sha256(self) -> str:
        return self.rules_hash

    @property
    def limit_reference(self) -> str:
        return self.price_limit_model.limit_reference

    def resolve(
        self, contract: str, *, slot: MarketSlot | None = None, product_root: str | None = None,
        instrument_kind: str | None = None, instrument_spec: Any | None = None,
        instrument_metadata: Mapping[str, Any] | None = None,
    ) -> ContractRule:
        cid = _req_str(contract, "contract")
        ov = self.contracts.get(cid)
        universe = getattr(slot, "universe", None) if slot is not None else None
        spec = instrument_spec if instrument_spec is not None else (universe.instrument_spec(cid) if universe is not None else None)
        meta = (instrument_metadata[cid] if isinstance(instrument_metadata.get(cid), Mapping) else instrument_metadata) if isinstance(instrument_metadata, Mapping) else None
        explicit_root = (
            str(ov["product_root"]) if (ov is not None and "product_root" in ov)
            else _req_str(product_root, "product_root") if product_root is not None
            else _first_str(getattr(spec, "product_root", None), meta.get("product_root") if meta else None, getattr(getattr(slot, "bar_feed", None), "root", None) if slot is not None else None)
        )
        resolved_kind = (
            str(ov["instrument_kind"]) if (ov is not None and "instrument_kind" in ov)
            else _req_str(instrument_kind, "instrument_kind") if instrument_kind is not None
            else _first_str(getattr(spec, "instrument_kind", None), meta.get("instrument_kind") if meta else None, getattr(spec, "asset_class", None))
        )
        # 4-level deterministic resolution: 1) contracts[cid], 2) explicit product_root,
        # 3) defaults[instrument_kind], 4) prefix_alpha regex only when explicitly enabled.
        base, resolved_root = None, explicit_root
        if ov is not None and "product_root" in ov:
            base = self.products.get(ov["product_root"])
        elif ov is not None and "instrument_kind" in ov:
            base, resolved_root = self.defaults.get(ov["instrument_kind"]), explicit_root or cid
        elif ov is not None and _is_complete(ov, require_limit=self.price_limit_model.enabled):
            base, resolved_root = ov, explicit_root or cid
        elif explicit_root is not None and explicit_root in self.products:
            base, resolved_root = self.products[explicit_root], explicit_root
        elif resolved_kind is not None and resolved_kind in self.defaults:
            base, resolved_root = self.defaults[resolved_kind], explicit_root or cid
        elif self.product_root_inference == "prefix_alpha" and (inf := _infer_prefix_alpha_root(cid, self.products)) is not None:
            base, resolved_root = self.products[inf], inf
        if base is None:
            msg = f"Cannot infer product_root for contract {cid!r}" if self.product_root_inference == "prefix_alpha" else f"Cannot resolve execution rules for contract {cid!r} (product_root={explicit_root!r}, instrument_kind={resolved_kind!r})"
            raise ExecutionRulesError(msg)
        try:
            m = _merge_override(cid, base, ov) if (ov is not None and base is not ov) else dict(base)
        except ValueError as exc:
            raise ExecutionRulesError(str(exc)) from exc
        pv = _req_float(spec.contract_multiplier, f"slot.instrument_spec({cid!r}).contract_multiplier", lo=0.0, lo_inc=False) if spec is not None else m.get("point_value")
        if spec is None:
            qs, mq, mn, ls = 1.0, 1.0, 0.0, 1
        else:
            if isinstance(spec, InstrumentSpec) or hasattr(spec, "qty_step"):
                qs = _req_float(spec.qty_step, f"slot.instrument_spec({cid!r}).qty_step", lo=0.0, lo_inc=False)
                if not isinstance(spec, InstrumentSpec) and hasattr(spec, "lot_size") and spec.lot_size is not None:
                    ls_chk = _req_lot_size(spec.lot_size, f"slot.instrument_spec({cid!r}).lot_size")
                    if abs(qs - float(ls_chk)) > 1e-12:
                        raise ExecutionRulesError(f"slot.instrument_spec({cid!r}) qty_step ({qs}) conflicts with lot_size ({ls_chk})")
                ls = int(qs) if (qs >= 1.0 and float(qs).is_integer()) else None
            elif hasattr(spec, "lot_size"):
                ls = _req_lot_size(spec.lot_size, f"slot.instrument_spec({cid!r}).lot_size")
                qs = float(ls)
            else:
                qs, ls = 1.0, 1
            raw_mq, raw_mn = getattr(spec, "min_qty", None), getattr(spec, "min_notional", None)
            mq = qs if raw_mq is None else _req_float(raw_mq, f"slot.instrument_spec({cid!r}).min_qty", lo=0.0, lo_inc=False)
            mn = 0.0 if raw_mn is None else _req_float(raw_mn, f"slot.instrument_spec({cid!r}).min_notional", lo=0.0)
        mm = m.get("maintenance_margin_rate", m["margin_rate"])
        if mm > m["margin_rate"]:
            raise ExecutionRulesError(f"maintenance_margin_rate ({mm}) must be <= margin_rate ({m['margin_rate']}) for {cid!r}")
        return ContractRule(cid, resolved_root or cid, m["fee_mode"], m["fee_open"], m["fee_close"],
                            m["fee_close_today"], m["margin_rate"], m.get("limit_pct"), m["tick_size"], pv, ls, mm,
                            qs, mq, mn, qty_step_precision(qs))


@dataclass(frozen=True)
class RuleTables:
    rules_sha256: str; limit_reference: str; calendar_hash: str
    fees: pa.Table; margin_rates: pa.Table; price_limits: pa.Table; trading_sessions: pa.Table

    @property
    def rules_hash(self) -> str:
        return self.rules_sha256


def _req_str(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip() or "\x00" in value:
        raise ExecutionRulesError(f"{field} must be a non-empty trimmed string, got {value!r}")
    return value


def _req_float(value: Any, field: str, *, lo: float | None = None, lo_inc: bool = True,
               hi: float | None = None, hi_inc: bool = True) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(float(value)):
        raise ExecutionRulesError(f"{field} must be a finite real number, got {value!r}")
    out = float(value)
    if lo is not None and (out < lo if lo_inc else out <= lo):
        raise ExecutionRulesError(f"{field} must be {'>=' if lo_inc else '>'} {lo}, got {out!r}")
    if hi is not None and (out > hi if hi_inc else out >= hi):
        raise ExecutionRulesError(f"{field} must be {'<=' if hi_inc else '<'} {hi}, got {out!r}")
    return out


def _norm_session_label(value: Any) -> str:
    if value is None or value is pd.NaT or value is pd.NA:
        raise ExecutionRulesError(f"Invalid session label {value!r}: null values are not allowed")
    if isinstance(value, str):
        if _ISO_DATE_RE.fullmatch(value):
            try:
                return date.fromisoformat(value).isoformat()
            except ValueError:
                pass
        raise ExecutionRulesError(f"Invalid session label {value!r}: expected YYYY-MM-DD date string")
    if isinstance(value, np.datetime64):
        try:
            value = pd.Timestamp(value)
        except (ValueError, OverflowError, TypeError) as exc:
            raise ExecutionRulesError(f"Invalid session label {value!r}: {exc}") from exc
    if isinstance(value, (pd.Timestamp, datetime)):
        if pd.isna(value):
            raise ExecutionRulesError(f"Invalid session label {value!r}: null values are not allowed")
        ns = value.nanosecond if isinstance(value, pd.Timestamp) else 0
        if value.hour or value.minute or value.second or value.microsecond or ns:
            raise ExecutionRulesError(f"Invalid session label {value!r}: non-zero time-of-day is not allowed")
        try:
            return date(value.year, value.month, value.day).isoformat()
        except ValueError as exc:
            raise ExecutionRulesError(f"Invalid session label {value!r}: {exc}") from exc
    if isinstance(value, date):
        return value.isoformat()
    raise ExecutionRulesError(f"Invalid session label {value!r}: expected YYYY-MM-DD str, date, or midnight timestamp")


def _norm_sessions(series: pd.Series) -> pd.Series:
    return pd.Series([_norm_session_label(v) for v in series], index=series.index, dtype="object")


def _resolve_session_col(frame: pd.DataFrame, *, required: bool = True) -> str | None:
    has_id, has_date = "session_id" in frame.columns, "session_date" in frame.columns
    if has_id and has_date:
        raise ExecutionRulesError("bars must provide only one of 'session_id' or 'session_date', not both")
    if has_id:
        return "session_id"
    if has_date:
        return "session_date"
    if required:
        raise ExecutionRulesError("bars must include 'session_id' or 'session_date'")
    return None


def _upgrade_legacy_cn_futures_v1(payload: Mapping[str, Any]) -> dict[str, Any]:
    if unknown := sorted(set(payload) - _LEGACY_TOP_KEYS):
        raise ExecutionRulesError(f"Unknown top-level fields in legacy {LEGACY_SCHEMA_VERSION}: {unknown}")
    limit_ref = _req_str(payload.get("limit_reference"), "limit_reference")
    if limit_ref != LIMIT_REFERENCE_PREV_CLOSE:
        raise ExecutionRulesError(f"Unsupported limit_reference {limit_ref!r}; expected {LIMIT_REFERENCE_PREV_CLOSE!r}")
    products = payload.get("products")
    if not isinstance(products, Mapping) or not products:
        raise ExecutionRulesError("products must be a non-empty mapping")
    raw_contracts = payload.get("contracts", {})
    if not isinstance(raw_contracts, Mapping):
        raise ExecutionRulesError("contracts must be a mapping")
    upgraded_contracts: dict[str, dict[str, Any]] = {}
    for cid, ov in raw_contracts.items():
        clean_cid = _req_str(cid, "contracts key")
        if not isinstance(ov, Mapping):
            raise ExecutionRulesError(f"contracts.{clean_cid} must be a mapping")
        if "instrument_kind" in ov:
            raise ExecutionRulesError(f"contracts.{clean_cid} contains unsupported legacy field: 'instrument_kind'")
        if "product_root" in ov:
            _req_str(ov["product_root"], f"contracts.{clean_cid}.product_root")
            upgraded_contracts[clean_cid] = dict(ov)
        else:
            if (inf := _infer_prefix_alpha_root(clean_cid, products)) is None:
                raise ExecutionRulesError(f"Cannot infer product_root for contract {clean_cid!r}")
            upgraded_contracts[clean_cid] = {**ov, "product_root": inf}
    warnings.warn(f"schema_version {LEGACY_SCHEMA_VERSION!r} is deprecated; migrate to {SCHEMA_VERSION!r}", DeprecationWarning, stacklevel=3)
    return {
        "schema_version": SCHEMA_VERSION, "product_root_inference": "prefix_alpha",
        "fee_model": {"kind": "offset_schedule", "supports_close_today": True, "stamp_duty_sell_rate": 0.0},
        "margin_model": {"kind": "futures_margin", "liquidation_price_source": "bar_close"},
        "carry_model": {"kind": "none"}, "price_limit_model": {"enabled": True, "limit_reference": limit_ref},
        "fill_model": {"kind": "bar_open", "t_plus": 0}, "defaults": {},
        "products": products, "contracts": upgraded_contracts,
    }


def parse_execution_rules(payload: Mapping[str, Any]) -> ExecutionRuleSet:
    """Validate execution_rules.v1 (or thin legacy cn_futures_rules.v1) and return immutable ruleset."""
    if not isinstance(payload, Mapping):
        raise ExecutionRulesError("Execution rules payload must be a mapping")
    data = _upgrade_legacy_cn_futures_v1(payload) if payload.get("schema_version") == LEGACY_SCHEMA_VERSION else payload
    try:
        cfg = ExecutionRulesConfig.model_validate(data)
    except ValidationError as exc:
        raise ExecutionRulesError(f"Invalid execution rules: {exc}") from exc
    defaults, products, contracts = ({k: _canonical_entry(v) for k, v in mp.items()} for mp in (cfg.defaults, cfg.products, cfg.contracts))
    canonical = cfg.model_dump(mode="json", exclude_none=True, exclude={"limit_reference"})
    canonical["fee_model"]["stamp_duty_sell_rate"] = float(canonical["fee_model"]["stamp_duty_sell_rate"])
    canonical.update(defaults=defaults, products=products, contracts=contracts)
    digest = hashlib.sha256(json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")).hexdigest()
    return ExecutionRuleSet(
        cfg.schema_version, cfg.product_root_inference, cfg.fee_model, cfg.margin_model,
        cfg.carry_model, cfg.price_limit_model, cfg.fill_model,
        MappingProxyType({k: MappingProxyType(v) for k, v in defaults.items()}),
        MappingProxyType({k: MappingProxyType(v) for k, v in products.items()}),
        MappingProxyType({k: MappingProxyType(v) for k, v in contracts.items()}), digest,
    )


def _load_market_yaml_resolved(path: Path) -> dict[str, Any]:
    resolved = path.resolve()
    parents = resolved.parents
    root = parents[2] if (len(parents) >= 3 and parents[1].name == "markets") else (parents[3] if (len(parents) >= 4 and parents[0].name == "slots" and parents[2].name == "markets") else resolved.parent)
    return resolve_yaml_dict(resolved, config_root=root)


def load_execution_rules_from_bytes(raw_bytes: bytes, *, suffix: str, label: str = "<memory>") -> ExecutionRuleSet:
    """Parse a standalone execution rules snapshot strictly from verified bytes."""
    if suffix.lower() in (".yaml", ".yml"):
        try:
            raw = load_yaml_text(raw_bytes.decode("utf-8"))
            if "extends" in raw:
                ext = raw.pop("extends")
                if not (isinstance(ext, list) and len(ext) == 0):
                    raise ConfigError("standalone execution rules snapshot does not support non-empty extends" if isinstance(ext, (str, list)) else f"extends must be str or list[str], got {type(ext).__name__}")
        except (UnicodeDecodeError, ConfigError) as exc:
            raise ExecutionRulesError(f"Invalid YAML in execution rules {label}: {exc}") from exc
    else:
        try:
            raw = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ExecutionRulesError(f"Invalid JSON in execution rules {label}: {exc}") from exc
    return parse_execution_rules(raw)


def load_execution_rules(path: str | Path | None = None) -> ExecutionRuleSet:
    target = DEFAULT_RULES_PATH if path is None else Path(path)
    if not target.is_file():
        raise ExecutionRulesError(f"Execution rules file not found: {target}")
    is_yaml = target.suffix.lower() in (".yaml", ".yml")
    try:
        raw = _load_market_yaml_resolved(target) if is_yaml else json.loads(target.read_text(encoding="utf-8"))
    except (ConfigError, json.JSONDecodeError) as exc:
        raise ExecutionRulesError(f"Invalid {'YAML' if is_yaml else 'JSON'} in execution rules file {target}: {exc}") from exc
    return parse_execution_rules(raw)


@lru_cache(maxsize=1)
def _default_rules() -> ExecutionRuleSet:
    return load_execution_rules()


def _is_scalar(value: Any) -> bool:
    return np.ndim(value) == 0 and not isinstance(value, (pd.Series, pd.Index, pd.DataFrame))


def fee(
    contract: str, offset: OffsetKind | Sequence[str] | np.ndarray | pd.Series,
    lots: float | Sequence[float] | np.ndarray | pd.Series,
    price: float | Sequence[float] | np.ndarray | pd.Series, *,
    rules: ExecutionRuleSet | None = None, multiplier: float | None = None, **resolve_kw: Any,
) -> float | np.ndarray:
    """Compute transaction fee(s) for open, close, or close_today."""
    rule = (_default_rules() if rules is None else rules).resolve(contract, **resolve_kw)
    scalar = _is_scalar(offset) and _is_scalar(lots) and _is_scalar(price)
    if isinstance(lots, bool) or isinstance(price, bool) or np.asarray(lots).dtype == bool or np.asarray(price).dtype == bool:
        raise ExecutionRulesError("lots and price must be numeric, not boolean")
    offset_b, lots_b, price_b = np.broadcast_arrays(
        np.asarray(offset, dtype=object), np.asarray(lots, dtype=np.float64), np.asarray(price, dtype=np.float64)
    )
    if not np.all(np.isfinite(lots_b)) or np.any(lots_b < 0.0):
        raise ExecutionRulesError("lots must be finite and non-negative")
    if not np.all(np.isfinite(price_b)) or np.any(price_b < 0.0) or np.any((lots_b > 0.0) & (price_b <= 0.0)):
        raise ExecutionRulesError("price must be finite and positive for non-zero lots")

    rate_map = {"open": rule.fee_open, "close": rule.fee_close, "close_today": rule.fee_close_today}
    rates = np.empty(offset_b.shape, dtype=np.float64)
    for idx, off in enumerate(offset_b.ravel()):
        if not isinstance(off, str) or off not in _ALLOWED_OFFSETS:
            raise ExecutionRulesError(f"offset must be one of {sorted(_ALLOWED_OFFSETS)}, got {off!r}")
        rates.ravel()[idx] = rate_map[off]
    if rule.fee_mode == "per_lot":
        out = lots_b * rates
    else:
        mult = _req_float(multiplier, "multiplier", lo=0.0, lo_inc=False) if multiplier is not None else rule.point_value
        if mult is None:
            raise ExecutionRulesError(f"notional_rate fee for {contract!r} requires multiplier or slot point_value")
        out = lots_b * price_b * mult * rates
    return float(out.item()) if scalar else out


def margin_rate(contract: str, *, rules: ExecutionRuleSet | None = None, **resolve_kw: Any) -> float:
    return (_default_rules() if rules is None else rules).resolve(contract, **resolve_kw).margin_rate


def limit_prices(
    bars: pd.DataFrame, contract: str, *, rules: ExecutionRuleSet | None = None,
    prev_close: float | Sequence[float] | np.ndarray | pd.Series | None = None,
    calendar: CalendarSlot | None = None, initial_prev_close: float | None = None, **resolve_kw: Any,
) -> pd.DataFrame:
    """Compute per-bar upper/lower price limits rounded to tick size (strictly causal)."""
    if not isinstance(bars, pd.DataFrame):
        raise ExecutionRulesError("bars must be a pandas DataFrame")
    ruleset = _default_rules() if rules is None else rules
    rule = ruleset.resolve(contract, **resolve_kw)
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
                raise ExecutionRulesError(f"prev_close shape {prev_arr.shape} != ({len(frame)},)")
    elif "prev_close" in frame.columns:
        prev_arr = frame["prev_close"].to_numpy(dtype=np.float64, copy=False)
    else:
        if "close" not in frame.columns:
            raise ExecutionRulesError("bars must include a 'close' column to compute prev_close")
        if sess is None:
            raise ExecutionRulesError("bars must include 'session_id' or 'session_date'")
        if sess.duplicated().any():
            raise ExecutionRulesError(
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
        raise ExecutionRulesError("prev_close values must be finite and positive")
    upper, lower = np.full(len(frame), np.nan, dtype=np.float64), np.full(len(frame), np.nan, dtype=np.float64)
    if ruleset.price_limit_model.enabled and rule.limit_pct is not None and np.any(valid):
        tick = rule.tick_size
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
            raise ExecutionRulesError("price_or_bar must contain 'price' or 'close'")
        val = price_or_bar[key]
        price_arr, price_scalar = np.asarray(val, dtype=np.float64), (not isinstance(price_or_bar, pd.DataFrame) and _is_scalar(val))
    else:
        price_arr, price_scalar = np.asarray(price_or_bar, dtype=np.float64), _is_scalar(price_or_bar)

    if isinstance(limits, (pd.DataFrame, Mapping)) and "upper_limit" in limits and "lower_limit" in limits:
        up, lo = limits["upper_limit"], limits["lower_limit"]
        upper_arr, lower_arr = np.asarray(up, dtype=np.float64), np.asarray(lo, dtype=np.float64)
        limits_scalar = not isinstance(limits, pd.DataFrame) and _is_scalar(up) and _is_scalar(lo)
    else:
        raise ExecutionRulesError("limits must be a DataFrame or Mapping with 'upper_limit' and 'lower_limit'")

    side_scalar = _is_scalar(side)
    side_b, price_b, upper_b, lower_b = np.broadcast_arrays(np.asarray(side, dtype=object), price_arr, upper_arr, lower_arr)
    if not np.all(np.isfinite(price_b)):
        raise ExecutionRulesError("order price must be finite")
    is_buy, is_sell = np.zeros(side_b.shape, dtype=bool), np.zeros(side_b.shape, dtype=bool)
    for idx, raw_side in enumerate(side_b.ravel()):
        if not isinstance(raw_side, str) or raw_side.strip().lower() not in ("buy", "sell"):
            raise ExecutionRulesError(f"side must be 'buy' or 'sell', got {raw_side!r}")
        (is_buy if raw_side.strip().lower() == "buy" else is_sell).ravel()[idx] = True
    rejected = (
        (is_buy & (~np.isfinite(upper_b) | (price_b >= upper_b - eps_val)))
        | (is_sell & (~np.isfinite(lower_b) | (price_b <= lower_b + eps_val)))
    )
    return bool(rejected.item()) if (side_scalar and price_scalar and limits_scalar) else rejected


def _rules_table(resolved: Sequence[ContractRule], schema: pa.Schema) -> pa.Table:
    def _val(r: ContractRule, c: str) -> Any:
        if c in ("point_value", "limit_pct"):
            v = getattr(r, c)
            return float(v) if v is not None else None
        if c == "maintenance_margin_rate":
            return r.margin_rate if r.maintenance_margin_rate is None else r.maintenance_margin_rate
        return getattr(r, c)

    return pa.Table.from_pydict({c: [_val(r, c) for r in resolved] for c in schema.names}, schema=schema)


def build_rule_tables(
    contracts: Sequence[str], bars: pd.DataFrame, slot: MarketSlot, *,
    rules: ExecutionRuleSet | None = None, initial_prev_close: Mapping[str, float] | None = None,
    bucket_strategy: str | None = "segment_anchored", instrument_metadata: Mapping[str, Any] | None = None,
) -> RuleTables:
    """Build pyarrow-writable rule tables (fees, margins, limits, sessions) for subprocesses."""
    if not isinstance(contracts, Sequence) or isinstance(contracts, str) or not contracts:
        raise ExecutionRulesError("contracts must be a non-empty sequence of contract IDs")
    if not isinstance(bars, pd.DataFrame):
        raise ExecutionRulesError("bars must be a pandas DataFrame")
    ruleset = _default_rules() if rules is None else rules
    contract_ids = [_req_str(c, "contract") for c in contracts]
    if len(set(contract_ids)) != len(contract_ids):
        raise ExecutionRulesError("contracts must not contain duplicates")
    resolved = [ruleset.resolve(cid, slot=slot, instrument_metadata=instrument_metadata) for cid in contract_ids]
    fees_table, margin_table = _rules_table(resolved, _FEES_SCHEMA), _rules_table(resolved, _MARGIN_SCHEMA)

    view, cal_hash, init_map, limit_parts = getattr(slot.bar_feed, "view", "ETH"), slot.calendar.calendar_hash, initial_prev_close or {}, []
    _resolve_session_col(bars, required=False)
    if not bars.empty:
        missing = sorted({"instrument_id", "timestamp_utc", "close", "frequency"} - set(bars.columns))
        if missing:
            raise ExecutionRulesError(f"bars is missing required columns: {missing}")
        sess_col = _resolve_session_col(bars)
        freqs = bars["frequency"].dropna().unique()
        if len(freqs) != 1 or bars["frequency"].isna().any():
            raise ExecutionRulesError(f"bars['frequency'] must have exactly one non-null value, got {list(freqs)!r}")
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
                raise ExecutionRulesError(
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
                    raise ExecutionRulesError(f"Duplicate bar key for {cid}: session_id={d_str!r}, timestamp_utc={t_ns.isoformat()}")
                obs_close[(d_str, t_ns)] = px
            term_series = pd.Series(
                [obs_close.get((d, grid_terminal[d]), np.nan) if d in grid_terminal.index else np.nan for d in cal_days],
                index=cal_days, dtype="float64",
            )
            prev_by_sess = term_series.shift(1)
            if cid in init_map:
                prev_by_sess.loc[sub_sess.min()] = _req_float(init_map[cid], "initial_prev_close", lo=0.0, lo_inc=False)
            lim = limit_prices(sub, cid, rules=ruleset, prev_close=sub_sess.map(prev_by_sess).to_numpy(dtype=np.float64), slot=slot, instrument_metadata=instrument_metadata)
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
        ruleset.rules_hash, ruleset.limit_reference, cal_hash, fees_table, margin_table,
        limits_table, pa.Table.from_pandas(sessions_df, schema=_SESSIONS_SCHEMA, preserve_index=False),
    )


__all__ = [
    "CarryModelSpec", "ContractOverrideSpec", "ContractRule", "DEFAULT_RULES_PATH",
    "ExecutionRuleSet", "ExecutionRulesConfig", "ExecutionRulesError", "FeeMode", "FeeModelSpec",
    "FillModelSpec", "InstrumentKind", "LEGACY_SCHEMA_VERSION", "LIMIT_REFERENCE_PREV_CLOSE",
    "MarginModelSpec", "OffsetKind", "PriceLimitModelSpec", "ProductRootInference", "RuleEntrySpec",
    "RuleTables", "SCHEMA_VERSION", "build_rule_tables", "fee", "funding_settlement_hour_matches", "limit_prices",
    "load_execution_rules", "load_execution_rules_from_bytes", "margin_rate", "order_rejected",
    "parse_execution_rules",
]
