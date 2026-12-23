"""Pydantic v2 schemas and cross-file link checks for ``config/markets/``."""
from __future__ import annotations

from datetime import date
from pathlib import Path
import re
from typing import Annotated, Any, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import Field, RootModel, StrictBool, StrictFloat, StrictInt, field_validator, model_validator

from utils.config.lint import LintIssue
import pandas_market_calendars as pmc
from utils.config.loader import ConfigError, resolve_yaml_dict
from utils.config.registry import ConfigBaseModel, SchemaRule

_CURRENCY_RE = re.compile(r"^[A-Z]{3,8}$")
_DATE_RANGE_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})\.\.(\d{4}-\d{2}-\d{2})$")
_DB_ID_RE = re.compile(r"^[a-z][a-z0-9_-]*$")
_MARKET_DOMAINS = frozenset({"cn_equity", "cn_futures", "global_futures", "us_equity"})

_StrictNum = StrictFloat | StrictInt
_NonNegNum = Annotated[_StrictNum, Field(ge=0, allow_inf_nan=False)]
_PosNum = Annotated[_StrictNum, Field(gt=0, allow_inf_nan=False)]
_Rate01 = Annotated[_StrictNum, Field(gt=0, le=1, allow_inf_nan=False)]
_LimitPct = Annotated[_StrictNum, Field(gt=0, lt=1, allow_inf_nan=False)]


def _check_nonempty(value: str) -> str:
    if not value or value != value.strip() or "\x00" in value:
        raise ValueError("value must be a non-empty trimmed string")
    return value


class _CalendarVerification(ConfigBaseModel):
    start_date: str
    end_date: str
    trading_days: StrictInt = Field(ge=1)
    source: str
    result: str


class _CalendarCorrection(ConfigBaseModel):
    session_date: str
    source: str
    segments: list[list[str]] | None = None


class _CalendarOverrideSpec(ConfigBaseModel):
    verification: _CalendarVerification | None = None
    add_sessions: list[_CalendarCorrection] = Field(default_factory=list)
    remove_sessions: list[_CalendarCorrection] = Field(default_factory=list)
    special_sessions: list[_CalendarCorrection] = Field(default_factory=list)


class CalendarOverridesConfig(ConfigBaseModel):
    """Schema for ``config/markets/_shared/calendar_overrides.yaml``."""

    schema_version: Literal[1]
    calendars: dict[str, _CalendarOverrideSpec]


class _MarketRules(ConfigBaseModel):
    st_filter: StrictBool
    price_limit: StrictBool
    t_plus: StrictInt = Field(ge=0)
    night_session: StrictBool | None = None
    bars_per_session: dict[str, StrictInt] | None = None


class MarketDbDatabaseConfig(ConfigBaseModel):
    """Schema for ``config/markets/<market_id>/database.yaml``."""

    schema_version: Literal[1]
    db_id: str
    market_domain: str
    allowed_slot_providers: list[str] = Field(min_length=1)
    asset_classes: list[str] = Field(min_length=1)
    timezone: str
    calendar_id: str
    calendar_source: str
    calendar_coverage: str
    exchanges: list[str] = Field(min_length=1)
    exchange_aliases: dict[str, str]
    instrument_id_pattern: str
    currency: str
    frequencies: list[str] = Field(min_length=1)
    session_views: list[Literal["ETH", "RTH"]] = Field(min_length=1)
    market_rules: _MarketRules
    default_execution_profile: str
    created_at_utc: str

    @field_validator("db_id")
    @classmethod
    def _valid_db_id(cls, value: str) -> str:
        if not _DB_ID_RE.fullmatch(value):
            raise ValueError(f"invalid db_id: {value!r}")
        return value

    @field_validator("market_domain")
    @classmethod
    def _valid_domain(cls, value: str) -> str:
        if value not in _MARKET_DOMAINS and not (value.startswith("custom:") and _DB_ID_RE.fullmatch(value[7:])):
            raise ValueError(f"unsupported market_domain: {value!r}")
        return value

    @field_validator("timezone")
    @classmethod
    def _valid_tz(cls, value: str) -> str:
        try:
            ZoneInfo(value)
        except (ValueError, ZoneInfoNotFoundError) as exc:
            raise ValueError(f"invalid IANA timezone: {value!r}") from exc
        return value

    @field_validator("calendar_coverage")
    @classmethod
    def _valid_coverage(cls, value: str) -> str:
        match = _DATE_RANGE_RE.fullmatch(value)
        if not match or date.fromisoformat(match[1]) > date.fromisoformat(match[2]):
            raise ValueError(f"invalid calendar_coverage: {value!r}")
        return value

    @field_validator("currency")
    @classmethod
    def _valid_currency(cls, value: str) -> str:
        if not _CURRENCY_RE.fullmatch(value):
            raise ValueError(f"currency must be 3-8 uppercase letters, got {value!r}")
        return value

    @field_validator("instrument_id_pattern")
    @classmethod
    def _valid_regex(cls, value: str) -> str:
        re.compile(value)
        return value

    @model_validator(mode="after")
    def _check_aliases(self) -> MarketDbDatabaseConfig:
        exchange_set = set(self.exchanges)
        for alias, target in self.exchange_aliases.items():
            if target not in exchange_set or (alias in exchange_set and alias != target):
                raise ValueError(f"exchange alias {alias!r} must map to a declared exchange")
        return self


class TradingCalendarConfig(ConfigBaseModel):
    """Schema for ``config/markets/cn_equity/calendar.yaml``."""

    table: str
    calendar_id: str

    @field_validator("table", "calendar_id")
    @classmethod
    def _nonempty(cls, value: str) -> str:
        return _check_nonempty(value)


class FuturesCalendarEntry(ConfigBaseModel):
    """Single CN futures product calendar mapping."""

    calendar_id: str
    rth_reference_calendar: str

    @field_validator("calendar_id", "rth_reference_calendar")
    @classmethod
    def _nonempty(cls, value: str) -> str:
        return _check_nonempty(value)


class FuturesCalendarMapConfig(RootModel[dict[str, FuturesCalendarEntry]]):
    """Schema for product calendar maps in ``config/markets/<market_id>/calendar.yaml``."""

    @model_validator(mode="after")
    def _nonempty_map(self) -> FuturesCalendarMapConfig:
        if not self.root:
            raise ValueError("futures calendar map must be non-empty")
        return self


class MarketCalendarConfig(RootModel[TradingCalendarConfig | FuturesCalendarMapConfig]):
    """Schema for ``config/markets/<market_id>/calendar.yaml``."""


class _ScheduleSpec(ConfigBaseModel):
    unit: Literal["week", "month"]
    interval: StrictInt = Field(ge=1)
    session: StrictInt
    short_period: Literal["last_session", "skip", "raise"]
    boundary: Literal["query_window", "complete_period"]
    include_previous: StrictBool
    months: list[StrictInt] | None = None
    anchor: str | None = None


class _SelectionPriority(ConfigBaseModel):
    state: list[Literal["fundamental", "price"]] = Field(min_length=1)
    percentile: list[Literal["fundamental", "price"]] = Field(min_length=1)
    sort: list[Literal["fundamental", "price"]] = Field(min_length=1)


class _SelectionPolicy(ConfigBaseModel):
    fundamental_prefixes: list[str]
    fundamental_fields: list[str]
    state_field_aliases: dict[str, str]
    missing_previous: Literal["same_day", "raise"]
    source_priority: _SelectionPriority


class MarketUniversesConfig(ConfigBaseModel):
    """Schema for ``config/markets/<market_id>/universes.yaml``."""

    schedules: dict[str, _ScheduleSpec] = Field(min_length=1)
    selection: _SelectionPolicy


class _DatasetTableSpec(ConfigBaseModel):
    date_column: str
    stock_column: str
    parquet_subdir: str
    default_fields: list[str] | None


class _IndexConstituentsSpec(ConfigBaseModel):
    table: str
    index_column: str


class MarketDataAccessConfig(ConfigBaseModel):
    """Schema for ``config/markets/<market_id>/data_access.yaml``."""

    schema_version: Literal[1]
    price_aliases: dict[str, str]
    price_tables: dict[str, str] = Field(min_length=1)
    factor_table: str
    tables: dict[str, _DatasetTableSpec] = Field(min_length=1)
    index_constituents: _IndexConstituentsSpec | None = None


class _FuturesProductRule(ConfigBaseModel):
    fee_mode: Literal["per_lot", "notional_rate"]
    fee_open: _NonNegNum
    fee_close: _NonNegNum
    fee_close_today: _NonNegNum
    margin_rate: _Rate01
    limit_pct: _LimitPct
    tick_size: _PosNum
    point_value: _PosNum | None = None
    maintenance_margin_rate: _Rate01 | None = None

    @model_validator(mode="after")
    def _check_maintenance(self) -> _FuturesProductRule:
        if self.maintenance_margin_rate is not None and self.maintenance_margin_rate > self.margin_rate:
            raise ValueError("maintenance_margin_rate must be <= margin_rate")
        return self


class _FuturesContractOverride(ConfigBaseModel):
    product_root: str | None = None
    fee_mode: Literal["per_lot", "notional_rate"] | None = None
    fee_open: _NonNegNum | None = None
    fee_close: _NonNegNum | None = None
    fee_close_today: _NonNegNum | None = None
    margin_rate: _Rate01 | None = None
    limit_pct: _LimitPct | None = None
    tick_size: _PosNum | None = None
    point_value: _PosNum | None = None
    maintenance_margin_rate: _Rate01 | None = None


class CnFuturesRulesConfig(ConfigBaseModel):
    """Schema for ``config/markets/<market_id>/rules.yaml``."""

    schema_version: Literal["cn_futures_rules.v1"]
    limit_reference: Literal["prev_close"]
    products: dict[str, _FuturesProductRule] = Field(min_length=1)
    contracts: dict[str, _FuturesContractOverride] = Field(default_factory=dict)


class _ProviderBlock(ConfigBaseModel):
    provider: str
    options: dict[str, Any] = Field(default_factory=dict)


class _ExecutionProfile(ConfigBaseModel):
    entry_price_field: Literal["open", "close"]
    exit_price_field: Literal["open", "close"]
    min_entry_offset_bars: StrictInt = Field(ge=0)
    exit_adjustment: StrictInt = Field(ge=-1)
    return_unit: Literal["decimal", "percent"]
    gap_rule: Literal["endpoints_only", "require_complete_bars"]
    boundary_policy: Literal["same_session", "cross_session"]
    allow_short: StrictBool = False
    commission_bps: _NonNegNum = 0.0
    sell_tax_bps: _NonNegNum = 0.0
    slippage_bps: _NonNegNum = 0.0
    benchmark_instrument: str | None = None

    @field_validator("benchmark_instrument")
    @classmethod
    def _valid_benchmark(cls, value: str | None) -> str | None:
        if value is not None and (not value.strip() or value != value.strip()):
            raise ValueError("benchmark_instrument must be a nonempty string without surrounding whitespace")
        return value


class MarketSlotConfig(ConfigBaseModel):
    """Schema for ``config/markets/<market_id>/slots/<freq>.yaml``."""

    schema_version: Literal[1]
    slot_id: str
    market_domain: str
    calendar: _ProviderBlock
    bar_feed: _ProviderBlock
    universe: _ProviderBlock
    aux_features: _ProviderBlock
    microstructure: _ProviderBlock
    execution_profile: _ExecutionProfile

    @field_validator("slot_id", "market_domain")
    @classmethod
    def _nonempty(cls, value: str) -> str:
        return _check_nonempty(value)


class _DatasetClockSpec(ConfigBaseModel):
    kind: str
    columns: list[str]
    instrument: list[str] = Field(default_factory=list)
    field_clocks: dict[str, Any] | None = None


class _DatasetScriptStep(ConfigBaseModel):
    script: str
    args: list[str] = Field(default_factory=list)
    timeout_sec: StrictInt | None = None
    append_only: StrictBool | None = None
    import_mode: str | None = None


class _DatasetEntrySpec(ConfigBaseModel):
    table: str | None = None
    tables: list[str] | None = None
    role: str
    clock: _DatasetClockSpec | None = None
    natural_key: list[str] | None = None
    source: str
    source_path: str | None = None
    access_class: str | None = None
    status: str | None = None
    aux_read: StrictBool | None = None
    notes: str | None = None
    acquire: _DatasetScriptStep | None = None
    load: _DatasetScriptStep | None = None
    build: _DatasetScriptStep | None = None


class DatasetManifestConfig(ConfigBaseModel):
    """Schema for ``config/markets/<market_id>/slots/datasets.yaml``."""

    schema_version: Literal[1]
    slot_id: str
    prefix_rules: dict[str, _DatasetClockSpec] = Field(default_factory=dict)
    datasets: dict[str, _DatasetEntrySpec] = Field(min_length=1)


MARKET_SCHEMA_RULES: tuple[SchemaRule, ...] = (
    SchemaRule("markets/_shared/calendar_overrides.yaml", CalendarOverridesConfig, "markets", "Shared PMC calendar overrides"),
    SchemaRule("markets/*/database.yaml", MarketDbDatabaseConfig, "markets", "Market database profile declaration"),
    SchemaRule("markets/*/calendar.yaml", MarketCalendarConfig, "markets", "Market trading calendar binding or product calendar map"),
    SchemaRule("markets/*/universes.yaml", MarketUniversesConfig, "markets", "Market universe schedule and selection policy"),
    SchemaRule("markets/*/data_access.yaml", MarketDataAccessConfig, "markets", "Market local table access declaration"),
    SchemaRule("markets/*/rules.yaml", CnFuturesRulesConfig, "markets", "Market execution rules declaration"),
    SchemaRule("markets/*/slots/datasets.yaml", DatasetManifestConfig, "markets", "Market dataset manifest"),
    SchemaRule("markets/*/slots/[0-9]*.yaml", MarketSlotConfig, "markets", "Declarative market slot configuration"),
)


_PMC_ALIASES = {"NQ": "CME Globex Equity", "ES": "CME Globex Equity", "CMEGlobex_Equity": "CME Globex Equity"}


def _builtin_calendar_ids() -> frozenset[str]:
    from utils.session_calendar import BUILTIN_CALENDAR_IDS
    return BUILTIN_CALENDAR_IDS


def _valid_pmc_cal(cal_id: Any, *, allow_alias: bool = True) -> bool:
    if not isinstance(cal_id, str) or not cal_id:
        return False
    if cal_id in _builtin_calendar_ids():
        return True
    try:
        pmc.get_calendar(_PMC_ALIASES.get(cal_id, cal_id) if allow_alias else cal_id)
        return True
    except (KeyError, ValueError, RuntimeError):
        return False


def load_market_yaml(path: str | Path) -> dict[str, Any]:
    """Resolve a market YAML file (expanding ``extends``) within its inferred config_root."""
    resolved = Path(path).resolve()
    parents = resolved.parents
    if len(parents) >= 3 and parents[1].name == "markets":
        config_root = parents[2]
    elif len(parents) >= 4 and parents[0].name == "slots" and parents[2].name == "markets":
        config_root = parents[3]
    else:
        config_root = resolved.parent
    return resolve_yaml_dict(resolved, config_root=config_root)


def _safe_load(path: Path, config_root: Path) -> dict[str, Any] | None:
    try:
        return resolve_yaml_dict(path, config_root=config_root)
    except ConfigError:
        return None


def check_market_links(config_root: Path) -> list[LintIssue]:
    """Validate cross-file references inside ``config_root/markets/``."""
    markets_dir = config_root / "markets"
    if not markets_dir.is_dir():
        return []
    issues: list[LintIssue] = []
    ov_data = _safe_load(markets_dir / "_shared" / "calendar_overrides.yaml", config_root)
    ov_cals = set(ov_data["calendars"]) if isinstance(ov_data, dict) and isinstance(ov_data.get("calendars"), dict) else set()

    for entry in sorted(markets_dir.iterdir()):
        if not entry.is_dir() or entry.name == "_shared":
            continue
        db_path = entry / "database.yaml"
        db_data = _safe_load(db_path, config_root) if db_path.is_file() else None
        rel_db = db_path.relative_to(config_root).as_posix()
        if db_data is not None:
            cal_src, cal_id = db_data.get("calendar_source"), db_data.get("calendar_id")
            if isinstance(cal_id, str):
                if cal_src == "local_crosschecked" and cal_id not in ov_cals:
                    issues.append(LintIssue(rel_db, "BROKEN_CALENDAR_REF", f"calendar_id {cal_id!r} missing from _shared/calendar_overrides.yaml"))
                elif cal_src == "pmc" and not _valid_pmc_cal(cal_id):
                    issues.append(LintIssue(rel_db, "BROKEN_CALENDAR_REF", f"unknown PMC calendar_id {cal_id!r}"))
                elif cal_src == "builtin" and cal_id not in _builtin_calendar_ids():
                    issues.append(LintIssue(rel_db, "BROKEN_CALENDAR_REF", f"unknown builtin calendar_id {cal_id!r}"))

        if (cal_path := entry / "calendar.yaml").is_file() and (cal_data := _safe_load(cal_path, config_root)) is not None:
            rel_cal = cal_path.relative_to(config_root).as_posix()
            for root_id, item in cal_data.items():
                if not isinstance(item, dict):
                    continue
                for fld in ("calendar_id", "rth_reference_calendar"):
                    if not _valid_pmc_cal(item.get(fld), allow_alias=(fld == "calendar_id")):
                        issues.append(LintIssue(rel_cal, "BROKEN_CALENDAR_REF", f"{root_id}.{fld} {item.get(fld)!r} unknown PMC calendar"))

        if (rules_path := entry / "rules.yaml").is_file() and (rules_data := _safe_load(rules_path, config_root)) is not None:
            products = rules_data.get("products") if isinstance(rules_data.get("products"), dict) else {}
            contracts = rules_data.get("contracts") if isinstance(rules_data.get("contracts"), dict) else {}
            rel_rules = rules_path.relative_to(config_root).as_posix()
            for cid, ov in contracts.items():
                if isinstance(ov, dict) and isinstance(root := ov.get("product_root"), str) and root not in products:
                    issues.append(LintIssue(rel_rules, "BROKEN_PRODUCT_REF", f"contracts.{cid}.product_root {root!r} not declared in products"))

        if (da_path := entry / "data_access.yaml").is_file() and (da_data := _safe_load(da_path, config_root)) is not None:
            tables = set(da_data["tables"]) if isinstance(da_data.get("tables"), dict) else set()
            prices = da_data.get("price_tables") if isinstance(da_data.get("price_tables"), dict) else {}
            aliases = da_data.get("price_aliases") if isinstance(da_data.get("price_aliases"), dict) else {}
            rel_da = da_path.relative_to(config_root).as_posix()
            if isinstance(ft := da_data.get("factor_table"), str) and ft not in tables:
                issues.append(LintIssue(rel_da, "BROKEN_TABLE_REF", f"factor_table {ft!r} missing from tables"))
            issues.extend(LintIssue(rel_da, "BROKEN_TABLE_REF", f"price_tables.{f} {t!r} missing from tables") for f, t in prices.items() if isinstance(t, str) and t not in tables)
            issues.extend(LintIssue(rel_da, "BROKEN_FREQ_REF", f"price_aliases.{a} {f!r} missing from price_tables") for a, f in aliases.items() if isinstance(f, str) and f not in prices)
            if isinstance(idx := da_data.get("index_constituents"), dict) and isinstance(idx_tbl := idx.get("table"), str) and idx_tbl not in tables:
                issues.append(LintIssue(rel_da, "BROKEN_TABLE_REF", f"index_constituents.table {idx_tbl!r} missing from tables"))

        if not (slots_dir := entry / "slots").is_dir():
            continue
        if not db_path.is_file():
            issues.append(LintIssue(f"markets/{entry.name}/slots", "MISSING_MARKET_DATABASE", f"slots directory has no owning {rel_db}"))
            continue
        if db_data is None:
            continue
        raw_allowed = db_data.get("allowed_slot_providers")
        allowed_providers = {p for p in raw_allowed if isinstance(p, str)} if isinstance(raw_allowed, list) else set()
        for slot_file in sorted(slots_dir.glob("[0-9]*.yaml")):
            if (slot_data := _safe_load(slot_file, config_root)) is None:
                continue
            rel_slot = slot_file.relative_to(config_root).as_posix()
            cal_obj = slot_data.get("calendar")
            cal_opts = cal_obj.get("options") if isinstance(cal_obj, dict) and isinstance(cal_obj.get("options"), dict) else None
            if cal_opts is not None and cal_opts.get("calendar_id") != db_data.get("calendar_id"):
                issues.append(LintIssue(rel_slot, "CALENDAR_ID_MISMATCH", f"slot calendar_id {cal_opts.get('calendar_id')!r} != database calendar_id {db_data.get('calendar_id')!r}"))
            if slot_data.get("market_domain") != db_data.get("market_domain"):
                issues.append(LintIssue(rel_slot, "MARKET_DOMAIN_MISMATCH", f"slot market_domain {slot_data.get('market_domain')!r} != database market_domain {db_data.get('market_domain')!r}"))
            bar_feed = slot_data.get("bar_feed")
            provider = bar_feed.get("provider") if isinstance(bar_feed, dict) else None
            if isinstance(provider, str) and provider not in allowed_providers:
                issues.append(LintIssue(rel_slot, "SLOT_PROVIDER_MISMATCH", f"bar_feed.provider {provider!r} not in allowed_slot_providers"))
    return issues


__all__ = [
    "CalendarOverridesConfig", "CnFuturesRulesConfig", "DatasetManifestConfig",
    "FuturesCalendarEntry", "FuturesCalendarMapConfig", "MARKET_SCHEMA_RULES",
    "MarketCalendarConfig", "MarketDataAccessConfig", "MarketDbDatabaseConfig", "MarketSlotConfig",
    "MarketUniversesConfig", "TradingCalendarConfig", "check_market_links", "load_market_yaml",
]
