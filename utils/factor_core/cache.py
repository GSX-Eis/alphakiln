"""Input and source identities and atomic disk caching for FactorBase."""
from collections.abc import Mapping
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd

from utils import pit_replay
from utils.contracts.factor_contract import effective_factor_contract
from utils.data_revision import capture_factor_inputs, frame_digest
from utils.market_db.identity import slot_market_db_identity
from utils.parquet_cache import read_json_encoded, read_parquet_frame, write_json_atomic, write_parquet_frame


READER_SOURCE_DEPENDENCIES: tuple[str, ...] = (
    "../data_pipeline/loaders/market_bar_importer.py",
    "../factors/_shared/fundamental_ttm.py",
    "../slots/cn_equity_bars/__init__.py",
    "../slots/cn_equity_bars/aux_features.py",
    "../slots/cn_equity_bars/calendar.py",
    "../slots/cn_equity_bars/feed.py",
    "../slots/cn_equity_bars/microstructure.py",
    "../slots/cn_equity_bars/native_schema.py",
    "../slots/cn_equity_bars/panel.py",
    "../slots/cn_equity_bars/universe.py",
    "bars/catalog.py",
    "bars/external_adapter.py",
    "bars/metadata.py",
    "bars/quality.py",
    "bars/source.py",
    "contracts/factor_contract.py",
    "jq_ashare_local/panel.py",
    "pit_replay.py",
    "slots/datasets.py",
    "slots/intraday_clock.py",
    "slots/pit_manifest.py",
    "time_axis/frequency.py",
    "time_axis/schedule.py",
    "time_axis/stock_requirements.py",
)


def factor_core_source_hashes(facade: Path) -> list[str]:
    """Hash extracted FactorBase sources in deterministic filename order."""
    return [
        hashlib.sha256(dependency.read_bytes()).hexdigest()
        for dependency in sorted(facade.with_name("factor_core").glob("*.py"))
    ]


def reader_source_hashes(facade: Path) -> list[str]:
    """Hash explicit Bar/Slot reader source dependencies in deterministic order."""
    return [
        hashlib.sha256((facade.parent / rel_path).read_bytes()).hexdigest()
        for rel_path in READER_SOURCE_DEPENDENCIES
    ]


def _get_cache_inputs(self) -> Optional[dict]:
    """Declare every factor-specific parameter and additional data input.

    Implement on the concrete factor class to enable calculation caching.
    Values must be JSON parameters or top-level DataFrames. Read additional
    data before returning and calculate from that same snapshot. None means
    the dependencies cannot be identified completely, so caching is disabled.
    """
    return None


def build_cache_identity_parts(
    self,
    factor_base_cls: type,
    stock_filter_cls: type,
    apply_pit_adjustment: Callable,
    *,
    declared: dict,
    context_attrs: dict | None = None,
    include_runtime_context: bool = True,
) -> tuple[list[str], dict, object]:
    """Collect deterministic source hashes, parameter dictionary, and source revision."""
    import inspect

    slot = getattr(self, 'slot', None)
    adapter = self._duckdb_adapter or getattr(getattr(slot, 'bar_feed', None), 'adapter', None)
    source_revision = None
    if adapter is not None:
        source_revision = adapter.cache_revision()
        if source_revision is None:
            raise ValueError("Unmanaged Parquet must not reuse derived disk caches")
    elif self.db_connection is not None:
        from utils.data_revision import connection_revision
        from utils.data_store import trusted_framework_db_read
        with trusted_framework_db_read():
            source_revision = connection_revision(self.db_connection)

    fields = (
        "factor_name", "start_date", "end_date", "stock_pool", "all_stocks",
        "use_dynamic_pool", "stock_pools_by_period", "dynamic_pool_mode",
        "max_stocks_per_month", "sort_by", "ascending",
        "rebalance_period_months", "rebalance_schedule", "data_frequency",
        "fundamental_table", "price_table", "db_backend", "data_bindings",
        "pit_enabled", "pit_factor_column", "pit_window",
    )
    parameters = {name: getattr(self, name) for name in fields}
    parameters["pit_adjustment_semantics"] = (
        "backward_pit_as_of_t" if getattr(self, "pit_enabled", False) else "unadjusted"
    )
    contract = effective_factor_contract(self)
    pit_mode, effective_pit_window, _ = pit_replay.resolve_panel_pit_execution_plan(self, factor_base_cls)
    parameters["factor_contract"] = contract.as_cache_dict()
    parameters["warmup_sessions"] = pit_replay.resolve_warmup_sessions(self)
    parameters["pit_execution_mode"] = pit_mode if getattr(self, "pit_enabled", False) else "unadjusted"
    parameters["effective_pit_window"] = effective_pit_window if pit_mode == "windowed_pit_replay" else None
    parameters["pool_schedule"] = getattr(self, "pool_schedule", None)
    if slot is not None:
        if self.slot_config_hash is None:
            raise ValueError("A custom slot needs a stable declaration to share a disk cache")
        from utils.market_db.identity import slot_market_db_identity

        parameters.update(slot_market_db_identity(slot))
        parameters.update(slot_id=self.slot_id, slot_config_hash=self.slot_config_hash,
                          universe_id=self.universe_id, slot_calendar_hash=slot.calendar.calendar_hash)
        aux_manifest_hash = getattr(getattr(slot, 'aux_features', None), 'manifest_hash', None)
        if aux_manifest_hash is not None:
            parameters['aux_manifest_hash'] = aux_manifest_hash
    for name in ('analysis_mode', 'output_frequency', 'session_view', 'label_config',
                 'data_version', 'source_revision'):
        parameters[name] = getattr(self, name, None)
    if include_runtime_context:
        context = context_attrs if context_attrs is not None else vars(self)
        for name in ('calendar_hash', 'rth_reference_calendar'):
            parameters[name] = context.get(name)
        metadata = context.get('instrument_metadata')
        parameters['instrument_metadata'] = frame_digest(metadata) if isinstance(metadata, pd.DataFrame) else metadata
    pit_events = getattr(self, "_slot_pit_financial_events", None)
    if pit_events is not None:
        if not isinstance(pit_events, Mapping):
            raise TypeError("_slot_pit_financial_events must be a mapping of table -> DataFrame")
        parameters["pit_financial_events"] = {
            str(tbl): frame_digest(ev) if isinstance(ev, pd.DataFrame) else ev
            for tbl, ev in sorted(pit_events.items(), key=lambda kv: str(kv[0]))
        }
    calendars = getattr(self, 'session_calendar', None)
    if calendars is not None:
        parameters['session_calendar'] = (calendars.calendar_hash if hasattr(calendars, 'calendar_hash')
            else {instrument: calendar.calendar_hash for instrument, calendar in calendars.items()})
    if adapter is not None or self.db_connection is not None:
        config = adapter.data_config if adapter is not None else self._get_local_data_config()
        parameters["data_access"] = config.as_dict()
        parameters["source_policy"] = self.source_policy
    for name in ("duckdb_path", "parquet_dir"):
        value = getattr(self, name)
        parameters[name] = str(Path(value).resolve()) if value is not None else None
    filters = []
    for condition in self.stock_filters or []:
        if type(condition) is not stock_filter_cls:
            raise TypeError("stock_filters must contain StockFilter instances")
        value = condition.value
        if condition.operator in {"in", "not_in"} and isinstance(value, (set, frozenset)):
            value = sorted(value, key=lambda member: json.dumps(member, sort_keys=True, allow_nan=False))
        filters.append({"field": condition.field, "operator": condition.operator,
                        "value": value})
    parameters["stock_filters"] = filters
    from utils.price_adjustment import adjust_prices_by_factor

    sources = []
    implementations = [cls for cls in type(self).__mro__ if cls is not object]
    implementations.extend([apply_pit_adjustment, adjust_prices_by_factor])
    bar_grid = getattr(getattr(self, '_frequency_route', None), 'bar_grid', False)
    if bar_grid:
        from utils.contracts.factor_bridge import session_grid
        implementations.append(session_grid)
    for implementation in implementations:
        source_file = inspect.getsourcefile(implementation)
        if not source_file:
            raise ValueError("Cannot identify source for " + implementation.__qualname__)
        path = Path(source_file)
        sources.append(hashlib.sha256(path.read_bytes()).hexdigest())
        if implementation is factor_base_cls:
            sources.extend(factor_core_source_hashes(path))
            sources.extend(reader_source_hashes(path))
    return sources, parameters, source_revision


def _get_cache_key(
    self,
    factor_base_cls: type,
    stock_filter_cls: type,
    apply_pit_adjustment: Callable,
    raw_data: Optional[pd.DataFrame] = None,
    *,
    captured_inputs: dict | None = None,
) -> Optional[str]:
    """Hash declared inputs; never infer configuration from runtime state."""
    if raw_data is None:
        return None
    # A child can add parameters/dependencies absent from its parent's hook.
    if "_get_cache_inputs" not in vars(type(self)):
        self.logger.warning("Cache disabled: %s must declare _get_cache_inputs", type(self).__name__)
        return None
    # Dependency read failures must propagate, even if an old cache exists.
    declared = capture_factor_inputs(self) if captured_inputs is None else captured_inputs["declared_params"]
    if declared is None:
        self.logger.warning("Cache disabled: _get_cache_inputs did not identify all inputs")
        return None

    try:
        # A retained diagnostic grid can come from a previous run. A causal cache
        # key binds the clocks and metadata of the current window.
        context = raw_data.attrs if getattr(self, '_slot_input_window', None) is not None else vars(self)
        sources, parameters, source_revision = build_cache_identity_parts(
            self,
            factor_base_cls,
            stock_filter_cls,
            apply_pit_adjustment,
            declared=declared,
            context_attrs=context,
            include_runtime_context=True,
        )
        identity = json.dumps({"schema": 5, "class": type(self).__qualname__,
                               "source": sources, "parameters": parameters,
                               "runtime": [pd.__version__, np.__version__],
                               "inputs": declared, "source_revision": source_revision,
                               "raw_data": frame_digest(raw_data)},
                              sort_keys=True, allow_nan=False)
        return "factor-v5-" + hashlib.sha256(identity.encode()).hexdigest()
    except (TypeError, ValueError, OSError) as exc:
        self.logger.warning("Cache disabled: %s", exc)
        return None


def _save_to_cache(self, data: pd.DataFrame, cache_key: str) -> None:
    """Atomically write normalized factor values to Parquet with embedded JSON metadata."""
    if not self.cache_dir or not cache_key:
        return

    try:
        cache_path = os.path.join(self.cache_dir, f"{cache_key}.parquet")
        write_parquet_frame(data, cache_path)
        self.logger.debug(f"数据已缓存到: {cache_path}")
    except Exception as e:
        self.logger.warning(f"缓存数据失败: {e}")


def _load_from_cache(self, cache_key: str) -> Optional[pd.DataFrame]:
    """Load cached factor wide-table from Parquet; reject invalid structure."""
    if not self.cache_dir or not cache_key:
        return None

    cache_path = os.path.join(self.cache_dir, f"{cache_key}.parquet")

    if not os.path.exists(cache_path):
        return None

    try:
        data, _ = read_parquet_frame(cache_path)
        if not isinstance(data, pd.DataFrame) or data.empty:
            raise ValueError("缓存结果必须是非空因子 DataFrame")
        if (not isinstance(data.index, pd.DatetimeIndex) or data.index.name != 'date'
                or data.index.hasnans or not data.index.is_unique):
            raise ValueError("缓存结果必须使用名为 date 的非空且唯一的日期索引")
        if (not data.columns.is_unique
                or not all(isinstance(code, str) and code for code in data.columns)):
            raise ValueError("缓存结果股票列必须是唯一的非空字符串")
        self.logger.debug(f"从缓存加载数据: {cache_path}")
        return data
    except Exception as e:
        self.logger.warning(f"加载缓存失败: {e}")
        return None


_PRE_CACHE_BAR_KEYS = ["timestamp_utc", "instrument_id"]
_PRE_CACHE_AVAILABLE = "signal_available_at"


def _normalize_fingerprint(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, Mapping):
        return json.loads(json.dumps(dict(value), sort_keys=True, allow_nan=False))
    return value


def _slot_meta_path(cache_dir: str, cache_key: str) -> str:
    return os.path.join(cache_dir, f"{cache_key}.slotmeta.json")


def build_slot_pre_read_cache_key(
    self,
    factor_base_cls: type,
    stock_filter_cls: type,
    apply_pit_adjustment: Callable,
    clock: Any,
    targets: pd.DataFrame,
    execution_mode: str,
    *,
    remember: bool,
    incremental_spec: Any = None,
    pit_execution_mode: str | None = None,
    clock_signature: str | None = None,
    intraday_streaming_config: Mapping[str, Any] | None = None,
) -> str | None:
    """Build deterministic cache key before any _read_slot_bars() IO occurs."""
    if not self.cache_dir:
        return None
    if "_get_cache_inputs" not in vars(type(self)):
        return None
    declared = capture_factor_inputs(self)
    if declared is None:
        return None

    slot = getattr(self, "slot", None)
    if slot is not None and self.slot_config_hash is None:
        return None
    if getattr(self, "PIT_FINANCIAL_TABLES", None):
        return None

    try:
        slot_fp = _normalize_fingerprint(getattr(slot, "slot_data_fingerprint", None)) if slot is not None else None
        # Pre-read caching requires a content-level slot_data_fingerprint; bare None
        # or market DB identity alone does not reflect row mutations in mutable tables.
        if slot is not None and (
            not slot_fp
            or (isinstance(slot_fp, str) and not slot_fp.strip())
            or slot_fp == slot_market_db_identity(slot)
        ):
            return None
        sources, parameters, source_revision = build_cache_identity_parts(
            self,
            factor_base_cls,
            stock_filter_cls,
            apply_pit_adjustment,
            declared=declared,
            include_runtime_context=False,
        )
        if source_revision is None and slot is not None:
            slot_conn = getattr(getattr(slot, "bar_feed", None), "connection", None)
            if slot_conn is not None:
                from utils.data_revision import connection_revision

                source_revision = connection_revision(slot_conn)
        from utils.slots.intraday_clock import IntradaySessionSchedule

        key_cols = ["timestamp_utc", _PRE_CACHE_AVAILABLE, "session_id", "instrument_id"]
        is_lazy_clock = isinstance(clock, IntradaySessionSchedule)
        if is_lazy_clock:
            clock_sig = f"lazy_intraday_v1:{clock.signature}"
            targets_sig = (
                "daily_targets_of_schedule"
                if targets is clock.daily_targets
                else frame_digest(targets[key_cols].reset_index(drop=True))
            )
        elif clock is None and isinstance(clock_signature, str) and clock_signature.strip():
            clock_sig = f"lazy_intraday_v1:{clock_signature.strip()}"
            targets_sig = frame_digest(targets[key_cols].reset_index(drop=True))
        elif clock is None:
            return None
        else:
            clock_sig = frame_digest(clock[key_cols].reset_index(drop=True))
            targets_sig = "same_as_clock" if targets is clock else frame_digest(targets[key_cols].reset_index(drop=True))
        streaming_params: dict[str, Any] = {}
        if intraday_streaming_config is not None:
            streaming_params["intraday_streaming"] = dict(intraday_streaming_config)
        elif is_lazy_clock or (clock is None and isinstance(clock_signature, str) and clock_signature.strip()):
            from utils.factor_core.intraday_streaming import resolve_intraday_chunk_sessions

            streaming_params["intraday_chunk_sessions"] = resolve_intraday_chunk_sessions(self)
        if incremental_spec is not None and hasattr(incremental_spec, "__dataclass_fields__"):
            inc_identity: Any = {"type": type(incremental_spec).__qualname__, **asdict(incremental_spec)}
        elif incremental_spec is not None:
            inc_identity = type(incremental_spec).__qualname__
        else:
            inc_identity = None
        parameters.update(
            {
                "slot_adjustment_policy": getattr(slot, "adjustment_policy", None) if slot is not None else None,
                "slot_data_fingerprint": slot_fp,
                "slot_execution_mode": execution_mode,
                **({"bar_pit_execution_mode": pit_execution_mode} if pit_execution_mode is not None else {}),
                **streaming_params,
                "incremental_spec": inc_identity,
                "remember": bool(remember),
                "bar_grid": bool(getattr(getattr(self, "_frequency_route", None), "bar_grid", False)),
                "clock_signature": clock_sig,
                "targets_signature": targets_sig,
            }
        )
        identity = json.dumps(
            {
                "schema": "slot-pre-v2",
                "class": type(self).__qualname__,
                "source": sources,
                "parameters": parameters,
                "runtime": [pd.__version__, np.__version__],
                "inputs": declared,
                "source_revision": source_revision,
            },
            sort_keys=True,
            allow_nan=False,
        )
        return "slot-pre-v2-" + hashlib.sha256(identity.encode()).hexdigest()
    except (TypeError, ValueError, OSError) as exc:
        self.logger.warning("Pre-read cache disabled: %s", exc)
        return None


def load_slot_pre_read_cache(
    self,
    cache_key: str | None,
    targets: pd.DataFrame,
    *,
    remember: bool,
) -> pd.DataFrame | None:
    """Restore cached factor values (and remembered slot metadata) without reading bars."""
    if not self.cache_dir or not cache_key:
        return None
    wide = self._load_from_cache(cache_key)
    if wide is None:
        return None
    meta_file = _slot_meta_path(self.cache_dir, cache_key)
    if not os.path.exists(meta_file):
        return None
    try:
        meta = read_json_encoded(meta_file)
        if not isinstance(meta, dict):
            return None
        from utils.contracts.factor_bridge import bar_factor_frame

        values = bar_factor_frame(wide)
        values = targets[_PRE_CACHE_BAR_KEYS].merge(values, on=_PRE_CACHE_BAR_KEYS, how="left", validate="one_to_one")
        if remember:
            required = {
                "market_bars",
                "market_bar_grid",
                "instrument_metadata",
                "calendar_hash",
                "rth_reference_calendar",
                "instruments",
            }
            if not required.issubset(meta):
                return None
            metadata = meta["instrument_metadata"]
            meta_records = (
                metadata.set_index("instrument_id", drop=False).to_dict("index")
                if isinstance(metadata, pd.DataFrame) and not metadata.empty and "instrument_id" in metadata
                else {}
            )
            has_for_instrument = hasattr(self.slot.calendar, "for_instrument")
            provider_metadata = getattr(self.slot.universe, "instrument_metadata", None)
            calendars = {
                inst: (
                    self.slot.calendar.for_instrument(meta_records[inst])
                    if has_for_instrument and provider_metadata is not None and inst in meta_records
                    else self.slot.calendar
                )
                for inst in meta["instruments"]
            }
            self.instrument_metadata = metadata
            self.market_calendars = calendars
            self.calendar_hash = meta["calendar_hash"]
            self.rth_reference_calendar = meta["rth_reference_calendar"]
            self.market_bars = meta["market_bars"]
            self.market_bar_grid = meta["market_bar_grid"]
        values.attrs["factor_input_fingerprint"] = dict(meta.get("factor_input_fingerprint") or {})
        return values
    except Exception as exc:
        self.logger.warning("Failed to load pre-read slot metadata cache: %s", exc)
        return None


def save_slot_pre_read_cache(
    self,
    cache_key: str | None,
    values: pd.DataFrame,
    *,
    remember: bool,
) -> None:
    """Persist batch factor values and optional remembered bar metadata atomically."""
    if not self.cache_dir or not cache_key or values.empty:
        return
    wide = values.pivot(index="timestamp_utc", columns="instrument_id", values="factor_value").rename_axis(index="date")
    if wide.empty:
        return
    meta: dict[str, Any] = {
        "format": "slot-meta-v2",
        "factor_input_fingerprint": dict(values.attrs.get("factor_input_fingerprint") or {}),
    }
    if remember:
        meta.update(
            {
                "market_bars": self.market_bars,
                "market_bar_grid": self.market_bar_grid,
                "instrument_metadata": self.instrument_metadata,
                "calendar_hash": self.calendar_hash,
                "rth_reference_calendar": self.rth_reference_calendar,
                "instruments": list(self.market_calendars.keys()),
            }
        )
    try:
        write_json_atomic(_slot_meta_path(self.cache_dir, cache_key), meta)
        self._save_to_cache(wide, cache_key)
    except Exception as exc:
        self.logger.warning("Failed to save pre-read slot cache: %s", exc)

