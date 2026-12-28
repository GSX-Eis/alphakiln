"""Cache binding verification, pool snapshots, DuckDB locks, and result persistence."""
from __future__ import annotations

import hashlib
import inspect
import json
import os
import re
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from backtest_and_analysis.result_writer import ResultWriter
from utils.data_store import connect_read_only

from . import active_logger, facade_attr

try:
    import duckdb  # noqa: F401

    DUCKDB_AVAILABLE = True
except ImportError:
    DUCKDB_AVAILABLE = False

FACTOR_VALUES_BINDING_SCHEMA_VERSION = "factor_values_binding.v1"
_ISO_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
POOL_SNAPSHOT_CONTRACT = "literal-filters-v3"


def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _normalize_iso_date(value: Any) -> Optional[str]:
    if value is None or isinstance(value, bool) or not str(value).strip():
        return None
    try:
        return pd.Timestamp(str(value).strip()).date().isoformat()
    except Exception:
        return None


def _resolve_factor_source_sha256(factor: Any, config: Optional[Mapping[str, Any]]) -> tuple[Path, str]:
    from utils.contracts.execution_result import _is_sha256_hex

    cfg = config if isinstance(config, Mapping) else {}
    mod = sys.modules.get(type(factor).__module__)
    if mod is None:
        raise ValueError(f"Cannot resolve loaded module for {type(factor).__qualname__}")
    inspect_mod = facade_attr("inspect", inspect)
    loaded_raw = getattr(mod, "__file__", None) or inspect_mod.getsourcefile(type(factor))
    if not loaded_raw or str(loaded_raw).startswith("<"):
        raise ValueError(f"Cannot resolve factor source file for {type(factor).__qualname__}")
    loaded_path = Path(loaded_raw).expanduser().resolve()
    if not loaded_path.is_file():
        raise FileNotFoundError(f"Loaded factor source file not found: {loaded_path}")

    if "factor_file" in cfg and cfg.get("factor_file") is not None:
        raw_file = cfg.get("factor_file")
        if not isinstance(raw_file, str) or not raw_file.strip():
            raise ValueError("Invalid factor_file path for factor_values_binding")
        cfg_path = Path(raw_file).expanduser().resolve()
        if not cfg_path.is_file():
            raise FileNotFoundError(f"Factor source file not found: {cfg_path}")
        if loaded_path != cfg_path:
            raise ValueError(f"Factor source path mismatch: loaded {loaded_path} != configured {cfg_path}")
        source_path = cfg_path
    else:
        source_path = loaded_path

    load_sha = getattr(mod, "__factor_source_sha256__", None)
    if not _is_sha256_hex(load_sha):
        raise ValueError(f"Loaded factor module missing __factor_source_sha256__ for {source_path}")
    sha256_fn = facade_attr("_sha256_file", _sha256_file)
    disk_sha = sha256_fn(source_path)
    if disk_sha != load_sha:
        raise ValueError(
            f"Factor source file modified on disk after load: {source_path} (loaded={load_sha}, disk={disk_sha})"
        )
    return source_path, load_sha


def _extract_factor_values_binding_record(
    *, factor: Any, factor_name: str, receipt: Any, writer: Any, config: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    raw_factor_id = getattr(receipt, "factor_id", None)
    factor_id = str(raw_factor_id if raw_factor_id is not None else factor_name or "").strip()
    store_root = getattr(getattr(writer, "factor_values_store", None), "root", None)
    raw_freq = getattr(receipt, "frequency", None)
    frequency = "1d" if raw_freq is None else str(raw_freq).strip()
    raw_view = getattr(receipt, "session_view", None) or getattr(factor, "session_view", None)
    cfg = config if isinstance(config, Mapping) else {}
    period_cfg = cfg.get("analysis_period") if isinstance(cfg.get("analysis_period"), Mapping) else {}
    schema_ver = facade_attr("FACTOR_VALUES_BINDING_SCHEMA_VERSION", FACTOR_VALUES_BINDING_SCHEMA_VERSION)
    source_path, source_sha256 = facade_attr("_resolve_factor_source_sha256", _resolve_factor_source_sha256)(factor, config)
    norm_date_fn = facade_attr("_normalize_iso_date", _normalize_iso_date)
    record = {
        "schema_version": schema_ver,
        "factor_id": factor_id,
        "source_sha256": source_sha256,
        "frequency": frequency,
        "factor_identity_hash": getattr(receipt, "factor_identity_hash", None),
        "factor_values_store": "" if store_root is None else str(store_root),
        "session_view": str(raw_view).strip() if isinstance(raw_view, str) and raw_view.strip() else None,
        "window_start": norm_date_fn(cfg.get("start_date") if cfg.get("start_date") is not None else period_cfg.get("start_date")),
        "window_end": norm_date_fn(cfg.get("end_date") if cfg.get("end_date") is not None else period_cfg.get("end_date")),
    }
    validated = facade_attr("_validate_factor_values_bindings", _validate_factor_values_bindings)([record])[0]
    if isinstance(config, dict):
        config.setdefault("_factor_binding_sources", {})[validated["factor_id"]] = str(source_path)
    return validated


def _validate_factor_values_bindings(bindings: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    from utils.contracts.execution_result import _is_sha256_hex

    validated: List[Dict[str, Any]] = []
    seen_ids: set[str] = set()
    seen_stems: set[str] = set()
    schema_ver = facade_attr("FACTOR_VALUES_BINDING_SCHEMA_VERSION", FACTOR_VALUES_BINDING_SCHEMA_VERSION)
    for raw in bindings:
        if not isinstance(raw, Mapping) or raw.get("schema_version") != schema_ver:
            raise ValueError("Invalid factor_values_binding payload or schema_version")
        factor_id = raw.get("factor_id")
        if not isinstance(factor_id, str) or not factor_id.strip() or factor_id != factor_id.strip():
            raise ValueError(f"factor_values_binding invalid factor_id: {factor_id!r}")
        safe_stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", factor_id).strip("._") or "factor"
        stem_key = safe_stem.casefold()
        if factor_id in seen_ids or stem_key in seen_stems:
            raise ValueError(f"Duplicate factor_values_binding for factor_id {factor_id!r}")
        seen_ids.add(factor_id)
        seen_stems.add(stem_key)
        if not _is_sha256_hex(raw.get("source_sha256")):
            raise ValueError(f"factor_values_binding invalid source_sha256 for {factor_id!r}")
        if raw.get("frequency") != "1d":
            raise ValueError(f"factor_values_binding requires frequency '1d' for {factor_id!r}")
        if not _is_sha256_hex(raw.get("factor_identity_hash")):
            raise ValueError(f"factor_values_binding invalid factor_identity_hash for {factor_id!r}")
        store_dir = raw.get("factor_values_store")
        if not isinstance(store_dir, str) or not store_dir.strip():
            raise ValueError(f"factor_values_binding missing factor_values_store for {factor_id!r}")
        session_view = raw.get("session_view")
        if session_view is not None and (not isinstance(session_view, str) or not session_view.strip()):
            raise ValueError(f"factor_values_binding invalid session_view for {factor_id!r}")
        for key in ("window_start", "window_end"):
            val = raw.get(key)
            if val is not None and (not isinstance(val, str) or not _ISO_DATE_RE.fullmatch(val)):
                raise ValueError(f"factor_values_binding invalid {key} for {factor_id!r}: {val!r}")
        payload = {
            "schema_version": schema_ver,
            "factor_id": factor_id,
            "source_sha256": raw["source_sha256"],
            "frequency": "1d",
            "factor_identity_hash": raw["factor_identity_hash"],
            "factor_values_store": str(Path(store_dir).expanduser().resolve()),
            "session_view": session_view.strip() if isinstance(session_view, str) else None,
            "window_start": raw.get("window_start"),
            "window_end": raw.get("window_end"),
        }
        json.dumps(payload, ensure_ascii=False, allow_nan=False)
        validated.append(payload)
    return validated


def _write_factor_values_bindings(directory: Path, validated_bindings: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    from utils.contracts.execution_result import config_sha256

    if not validated_bindings:
        return []
    single = len(validated_bindings) == 1
    artifacts: List[Dict[str, Any]] = []
    for payload in validated_bindings:
        safe_stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(payload["factor_id"])).strip("._") or "factor"
        dest = (directory / ("factor_values_binding.json" if single else Path("factor_values_bindings") / f"{safe_stem}.json")).resolve()
        dest.parent.mkdir(parents=True, exist_ok=True)
        encoded = json.dumps(dict(payload), ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        staged = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=dest.parent, prefix=".fvb-", suffix=".tmp", delete=False)
        tmp_path = Path(staged.name)
        try:
            with staged:
                staged.write(encoded)
            tmp_path.replace(dest)
        finally:
            tmp_path.unlink(missing_ok=True)
        entry: Dict[str, Any] = {"artifact_type": "factor_values_binding", "path": str(dest), "sha256": config_sha256(dest)}
        if not single:
            entry["factor_id"] = str(payload["factor_id"])
        artifacts.append(entry)
    return artifacts


def _realization_directory(factor_class, config):
    """Load a realization cache only when source and research window match."""
    # Old realization receipts do not identify custom datasets or fallback sources.
    if config.get('data_config_path') or config.get('source_policy'):
        return None
    from utils.data_store import _is_remote_strict, binding_contract
    # Legacy realization receipts bind code/window, not the input generation.
    # Keep the evidence, but calculate against the requested database instead.
    if _is_remote_strict() or config.get('duckdb_path') or binding_contract().get('input_db'):
        return None
    cache_dir = getattr(factor_class, "FACTOR_VALUE_CACHE_DIR", None)
    source_path = facade_attr("inspect", inspect).getsourcefile(factor_class)
    if getattr(factor_class, "DATA_FREQUENCY", None) != "5m" or not cache_dir:
        return None
    if not source_path:
        raise RuntimeError("source-bound factor cache has no source path")
    if not os.path.isabs(cache_dir):
        cache_dir = os.path.join(os.path.dirname(os.path.abspath(source_path)), cache_dir)
    return Path(cache_dir).resolve()


def materialization_cache_paths(factor_class, config, hit):
    """Native materialization bypasses shared, panel and automatic gate caches."""
    directory = _realization_directory(factor_class, config)
    paths = [dict(name="factor_value", path=str(directory) if directory else None,
                  cache_enabled=directory is not None, cache_hit=hit)]
    for name, path in (
        ("panel", config.get("cache_dir")), ("causal_gate", config.get("cache_dir")),
        ("shared", config.get("shared_cache_dir")), ("forward_returns", config.get("forward_returns_cache_dir")),
        ("quant_cache", os.environ.get("QUANT_CACHE_DIR")),
    ):
        paths.append(dict(name=name, path=str(Path(path).resolve()) if path else None,
                          cache_enabled=False, cache_hit=False))
    return paths


def _load_factor_value_cache(factor_class, config):
    cache_dir = _realization_directory(factor_class, config)
    if not cache_dir:
        return None
    source_path = facade_attr("inspect", inspect).getsourcefile(factor_class)
    sha256_fn = facade_attr("_sha256_file", _sha256_file)
    source_hash = sha256_fn(source_path)
    metadata_path = os.path.join(cache_dir, f"{source_hash}.json")
    if not os.path.isfile(metadata_path):
        return None
    try:
        with open(metadata_path, "r", encoding="utf-8") as handle:
            metadata = json.load(handle)
        expected_window = (
            str(pd.Timestamp(config["start_date"]).date()),
            str(pd.Timestamp(config["end_date"]).date()),
        )
        if metadata.get("schema_version") != "quanta_alpha.factor_value_cache.v1":
            raise RuntimeError("source-bound factor cache schema mismatch")
        if metadata.get("source_sha256") != source_hash:
            raise RuntimeError("source-bound factor cache source mismatch")
        if (metadata.get("start_date"), metadata.get("end_date")) != expected_window:
            raise RuntimeError("source-bound factor cache window mismatch")
        from utils.data_access_config import load_data_access_config
        if metadata.get("data_access") != load_data_access_config().as_dict():
            return None
        if metadata.get("data_file") != f"{source_hash}.parquet":
            raise RuntimeError("source-bound factor cache data path mismatch")
        data_path = os.path.join(cache_dir, metadata["data_file"])
        if not os.path.isfile(data_path) or sha256_fn(data_path) != metadata.get(
            "data_sha256"
        ):
            raise RuntimeError("source-bound factor cache data hash mismatch")
        cached = pd.read_parquet(data_path)
        cached.index = pd.to_datetime(cached.index, errors="coerce")
        verified = cached.loc[cached.index.notna()].sort_index()
        verified.attrs.setdefault("factor_input_fingerprint", {"verified_cache_data_sha256": metadata["data_sha256"]})
        return verified
    except (KeyError, OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise RuntimeError("source-bound factor cache is invalid") from exc


def _jsonable(value: Any) -> Any:
    jsonable_fn = facade_attr("_jsonable", _jsonable)
    if isinstance(value, dict):
        return {str(key): jsonable_fn(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable_fn(item) for item in value]
    if hasattr(value, '__dict__'):
        return jsonable_fn(vars(value))
    return value


def _pool_snapshot_fingerprint(config: Dict[str, Any], pool_configs: List[Dict]) -> str:
    from utils.data_access_config import load_data_access_config
    from utils.data_store import binding_contract, resolve_connection_binding
    # Analysis readers inherit the environment binding, including exact versions.
    bindings = binding_contract()
    db_path = config.get('duckdb_path') or bindings.get('input_db')
    if db_path and bindings:
        db_path, bindings = resolve_connection_binding(db_path, bindings)
    stat = os.stat(db_path) if db_path and os.path.exists(db_path) else None
    from utils.data_revision import database_revision
    revision = database_revision(db_path) if stat else None
    from utils.stock_pool_schedule import load_pool_policy
    payload = {
        'pool_contract': facade_attr('POOL_SNAPSHOT_CONTRACT', POOL_SNAPSHOT_CONTRACT),
        'pool_policy': load_pool_policy(),
        'start_date': config.get('start_date'),
        'end_date': config.get('end_date'),
        'fundamental_table': config.get('fundamental_table'),
        'price_table': config.get('price_table'),
        'pool_configs': facade_attr('_jsonable', _jsonable)(pool_configs),
        'data_access': load_data_access_config(config.get('data_config_path')).as_dict(),
        'input_bindings': {'input_db': bindings.get('input_db'), 'inputs': bindings.get('inputs', {})},
        'source_db': {
            'revision': revision,
            'path': db_path,
            'size': stat.st_size if stat else None,
            'mtime_ns': stat.st_mtime_ns if stat else None,
        },
    }
    if config.get('source_policy'):
        payload['source_policy'] = config['source_policy']
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode('utf-8')
    return hashlib.sha256(encoded).hexdigest()


def _load_pool_snapshot(config: Dict[str, Any], pool_configs: List[Dict]) -> Optional[Dict]:
    snapshot_path = config.get('pool_snapshot_path')
    if not snapshot_path:
        return None
    from utils.data_store import authorize_remote_input_file

    snapshot_path = str(authorize_remote_input_file(snapshot_path, label="pool_snapshot"))
    if config.get('pool_snapshot_read_only'):
        if not os.path.exists(snapshot_path):
            raise RuntimeError(f"read-only pool snapshot is missing: {snapshot_path}")
        expected_hash = str(config.get('pool_snapshot_sha256') or '')
        if not expected_hash or facade_attr("_sha256_file", _sha256_file)(snapshot_path) != expected_hash:
            raise RuntimeError(f"read-only pool snapshot hash mismatch: {snapshot_path}")
        try:
            with open(snapshot_path, 'r', encoding='utf-8') as handle:
                payload = json.load(handle)
            pools = payload.get('pools') if isinstance(payload, dict) else None
            if not isinstance(pools, dict) or not all(isinstance(pool, dict) for pool in pools.values()):
                raise RuntimeError(f"read-only pool snapshot is invalid: {snapshot_path}")
            active_logger().info("复用只读股票池快照: %s", snapshot_path)
            return pools
        except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"read-only pool snapshot is invalid: {snapshot_path}") from exc
    if config.get('source_policy'):
        # Mutable Parquet sources have no version in the old pool receipt.
        return None
    if not os.path.exists(snapshot_path):
        return None
    try:
        with open(snapshot_path, 'r', encoding='utf-8') as handle:
            payload = json.load(handle)
        fp_fn = facade_attr("_pool_snapshot_fingerprint", _pool_snapshot_fingerprint)
        if payload.get('fingerprint') != fp_fn(config, pool_configs):
            active_logger().info("股票池快照已失效，将重新计算: %s", snapshot_path)
            return None
        pools = payload.get('pools')
        if not isinstance(pools, dict) or not all(isinstance(pool, dict) for pool in pools.values()):
            return None
        active_logger().info("复用已验证股票池快照: %s", snapshot_path)
        return pools
    except (OSError, ValueError, TypeError) as exc:
        active_logger().warning("读取股票池快照失败，将重新计算: %s", exc)
        return None


def _save_pool_snapshot(
    config: Dict[str, Any], pool_configs: List[Dict], pools: Dict[str, Dict]
) -> None:
    if config.get('pool_snapshot_read_only') or config.get('source_policy'):
        return
    snapshot_path = config.get('pool_snapshot_path')
    if not snapshot_path or not pools or any(pool is None for pool in pools.values()):
        return
    snapshot_dir = os.path.dirname(snapshot_path)
    if snapshot_dir:
        os.makedirs(snapshot_dir, exist_ok=True)
    temporary_path = f"{snapshot_path}.tmp.{os.getpid()}"
    fp_fn = facade_attr("_pool_snapshot_fingerprint", _pool_snapshot_fingerprint)
    payload = {
        'schema_version': 1,
        'fingerprint': fp_fn(config, pool_configs),
        'pools': pools,
    }
    with open(temporary_path, 'w', encoding='utf-8') as handle:
        json.dump(payload, handle, ensure_ascii=False, sort_keys=True)
    os.replace(temporary_path, snapshot_path)
    active_logger().info("股票池快照已原子写入: %s", snapshot_path)


_LEGACY_FALLBACK_SESSION_MINUTES = 240
_LEGACY_FALLBACK_INTRADAY_MINUTES = frozenset({1, 5, 15, 30, 60})


def _extract_config_calendar(config: Dict[str, Any]) -> Any | None:
    return config.get("session_calendar") or config.get("calendar") or getattr(config.get("slot"), "calendar", None)


def _warmup_sessions_for_intraday_window(
    req_window: int, freq_obj: Any, calendar: Any | None, config: Dict[str, Any], factor_name: str,
) -> int:
    """Walk backwards over actual calendar sessions until accumulated bars >= req_window."""
    from utils.session_calendar import CalendarCoverageError
    from utils.time_axis import BarSchedule

    if calendar is not None and hasattr(calendar, "_intervals") and hasattr(calendar, "_sessions"):
        view = config.get("view", "ETH")
        bucket = config.get("bucket_strategy") or ("segment_anchored" if getattr(calendar, "is_domestic_futures", False) else None)
        schedule = BarSchedule(calendar, freq_obj, view=view, bucket_strategy=bucket)
        if config.get("start_date"):
            start_day = pd.Timestamp(config["start_date"]).normalize()
            calendar.validate_coverage(start_day, start_day)
            prior = [d.strftime("%Y-%m-%d") for d in calendar.sessions(calendar.start, start_day) if d < start_day]
            accumulated, needed = 0, 0
            for day in reversed(prior):
                needed += 1
                accumulated += len(schedule.for_session(day))
                if accumulated >= req_window:
                    return needed
            raise CalendarCoverageError(
                f"Calendar {getattr(calendar, 'calendar_id', '<unknown>')} has fewer than {req_window} "
                f"{freq_obj.raw} warmup bars before {start_day.date()}"
            )
        nonempty = [day for day, sess in calendar._sessions.get(view, {}).items() if getattr(sess, "segments", ())]
        if not nonempty:
            raise ValueError(f"Calendar {getattr(calendar, 'calendar_id', '<unknown>')!r} has no {view} sessions for {factor_name}")
        accumulated, needed, positive = 0, 0, []
        for day in reversed(nonempty):
            n = len(schedule.for_session(day))
            if n > 0:
                positive.append(n)
            needed += 1
            accumulated += n
            if accumulated >= req_window:
                return needed
        if not positive:
            raise ValueError(f"Calendar produced 0 bars/session for frequency {freq_obj.raw!r} on {factor_name}")
        min_bars = min(positive)
        return max(1, (req_window + min_bars - 1) // min_bars)
    if freq_obj.minutes in _LEGACY_FALLBACK_INTRADAY_MINUTES:
        bars_per_day = _LEGACY_FALLBACK_SESSION_MINUTES // int(freq_obj.minutes)
        return max(1, (req_window + bars_per_day - 1) // bars_per_day)
    raise ValueError(f"Unsupported data frequency {freq_obj.raw!r} for REQUIRED_HISTORY_WINDOW on {factor_name} without a clock-bearing SessionCalendar")


def _resolve_declared_warmup_sessions(factor_class: type, config: Dict[str, Any], *, calendar: Any | None = None) -> int:
    """Resolve trading-session warmup solely from factor_class declarations (fail-closed)."""
    from utils.contracts.factor_contract import effective_factor_contract
    from utils.factor_base import FactorBase
    from utils.session_calendar import calendar_annual_sessions
    from utils.time_axis import Frequency

    effective_cal = calendar if calendar is not None else _extract_config_calendar(config)
    candidates: List[int] = []
    if (lookback := effective_factor_contract(factor_class).lookback_sessions) is not None:
        candidates.append(lookback)
    for cls in getattr(factor_class, "__mro__", (factor_class,)):
        if cls is FactorBase or cls is object or "WARMUP_SESSIONS" not in getattr(cls, "__dict__", ()):
            continue
        raw_warmup = cls.__dict__["WARMUP_SESSIONS"]
        if isinstance(raw_warmup, (bool, np.bool_)) or not isinstance(raw_warmup, (int, np.integer)) or int(raw_warmup) < 0:
            raise ValueError(f"WARMUP_SESSIONS on {factor_class.__name__} must be a non-negative integer, got {raw_warmup!r}")
        candidates.append(int(raw_warmup))
        break
    raw_req_window = getattr(factor_class, "REQUIRED_HISTORY_WINDOW", None)
    if raw_req_window is not None:
        if isinstance(raw_req_window, (bool, np.bool_)) or not isinstance(raw_req_window, (int, np.integer)) or int(raw_req_window) <= 0:
            raise ValueError(f"REQUIRED_HISTORY_WINDOW on {factor_class.__name__} must be a positive integer, got {raw_req_window!r}")
        raw_freq = getattr(factor_class, "DATA_FREQUENCY", None) or config.get("data_frequency", "daily")
        freq_obj = Frequency.parse(raw_freq.strip().lower() if isinstance(raw_freq, str) else "")
        if not freq_obj.is_valid:
            raise ValueError(f"Unsupported data frequency {raw_freq!r} for REQUIRED_HISTORY_WINDOW on {factor_class.__name__}")
        if freq_obj.kind == "session":
            candidates.append(int(raw_req_window))
        elif freq_obj.kind == "week":
            candidates.append(int(raw_req_window) * (7 if calendar_annual_sessions(effective_cal) >= 365.0 else 5))
        else:
            candidates.append(_warmup_sessions_for_intraday_window(int(raw_req_window), freq_obj, effective_cal, config, factor_class.__name__))
    if not candidates:
        raise ValueError(
            f"Factor {factor_class.__name__} must declare FACTOR_CONTRACT.lookback_sessions, WARMUP_SESSIONS, "
            "or REQUIRED_HISTORY_WINDOW when factor_history_start_date is set (config/factors/requirements.yaml is for export bundles only)"
        )
    return max(candidates)


def _factor_data_start_date(factor_class: type, config: Dict[str, Any]) -> str:
    """Resolve declared trading-session warmup without silently truncating it."""
    from utils.time_axis import Frequency
    from utils.trading_calendar import CalendarCoverageError, load_trading_calendar

    analysis_start = pd.Timestamp(config['start_date']).normalize()
    history_floor_value = config.get('factor_history_start_date')
    if not history_floor_value:
        return analysis_start.strftime('%Y-%m-%d')
    calendar = _extract_config_calendar(config)
    raw_req = getattr(factor_class, "REQUIRED_HISTORY_WINDOW", None)
    if calendar is None and not isinstance(raw_req, (bool, np.bool_)) and isinstance(raw_req, (int, np.integer)) and int(raw_req) > 0:
        raw_freq = getattr(factor_class, "DATA_FREQUENCY", None) or config.get("data_frequency", "daily")
        freq_obj = Frequency.parse(raw_freq.strip().lower() if isinstance(raw_freq, str) else "")
        if freq_obj.is_valid and freq_obj.kind != "session":
            try:
                calendar = load_trading_calendar(duckdb_path=config.get('duckdb_path'), bindings=config.get('data_bindings'))
            except ValueError:
                calendar = None
    trading_days = _resolve_declared_warmup_sessions(factor_class, config, calendar=calendar)
    if trading_days == 0:
        required_start = analysis_start
    else:
        calendar = calendar or load_trading_calendar(duckdb_path=config.get('duckdb_path'), bindings=config.get('data_bindings'))
        required_start = calendar.previous_sessions(analysis_start, trading_days)[0]
    if pd.Timestamp(history_floor_value).normalize() > required_start:
        raise CalendarCoverageError('factor_history_start_date truncates declared warmup sessions')
    return required_start.strftime('%Y-%m-%d')


def wait_for_db_connection(
    duckdb_path: Optional[str],
    retry_interval: int = 30,
) -> None:
    """Block until the configured DuckDB database is connectable."""
    if not facade_attr("DUCKDB_AVAILABLE", DUCKDB_AVAILABLE):
        raise RuntimeError("DuckDB is required for factor analysis")
    if not duckdb_path:
        raise ValueError("duckdb_path is required; SQLite is no longer supported")
    from utils.data_store import database_exists
    if not database_exists(duckdb_path):
        raise FileNotFoundError(f"DuckDB database not found: {duckdb_path}")
    attempt = 0
    while True:
        try:
            conn = facade_attr("connect_read_only", connect_read_only)(duckdb_path)
            conn.close()
            active_logger().info("Database connection verified.")
            return
        except Exception as e:
            if "lock" not in str(e).lower():
                raise
            attempt += 1
            active_logger().warning(
                f"Database unavailable (attempt {attempt}): {e}  "
                f"-- retrying in {retry_interval}s ..."
            )
            facade_attr("time", time).sleep(retry_interval)


def wait_for_result_db_write_slot(
    duckdb_path: Optional[str],
    retry_interval: float = 1,
) -> None:
    """Block until the result DuckDB can be opened for exclusive writes."""
    if not facade_attr("DUCKDB_AVAILABLE", DUCKDB_AVAILABLE) or not duckdb_path:
        return

    from utils.duckdb_lock import acquire_exclusive_write_conn

    active_logger().info("Waiting for result database write slot: %s", duckdb_path)
    with acquire_exclusive_write_conn(duckdb_path, retry_interval_sec=retry_interval) as session:
        active_logger().info(
            "Result database write slot verified: db_path=%s wait_seconds=%.3f lock_retries=%d",
            duckdb_path,
            session.wait_seconds,
            session.retry_count,
        )


def log_pool_statistics(factor, pool_name: str, description: str):
    """记录股票池统计信息"""
    try:
        # 检测调仓频率（默认为非周频）
        rebalance_schedule = getattr(factor, 'rebalance_schedule', None)

        if hasattr(factor, 'monthly_stock_pools') and factor.monthly_stock_pools:
            total_periods = len(factor.monthly_stock_pools)
            stock_counts = [len(stocks) for stocks in factor.monthly_stock_pools.values()]
            avg_stocks = sum(stock_counts) / len(stock_counts) if stock_counts else 0

            active_logger().info(f"=== 股票池统计 - {pool_name} ===")
            active_logger().info(f"描述: {description}")
            active_logger().info(f"覆盖期间数: {total_periods}")
            active_logger().info(f"平均股票数: {avg_stocks:.1f}")
            active_logger().info(f"股票数范围: {min(stock_counts) if stock_counts else 0} - {max(stock_counts) if stock_counts else 0}")

            # 如果是周频动态股票池，额外打印“当前”股票池的股票数（取最近一个调仓周期）
            if rebalance_schedule == 'weekly':
                try:
                    # key 可能是 'YYYY-MM-DD'，按时间排序后取最后一个作为当前周期
                    sorted_periods = sorted(factor.monthly_stock_pools.keys())
                    current_period = sorted_periods[-1]
                    current_pool = factor.monthly_stock_pools[current_period]
                    active_logger().info(f"当前周度股票池({current_period})股票数量: {len(current_pool)}")
                except Exception as e:
                    active_logger().warning("记录当前周度股票池股票数失败: {e}")

            # 如果期间数过多（例如周频），只记录概要或部分
            if total_periods > 24:
                active_logger().debug(f"详细期间股票数已省略（共 {total_periods} 个期间）")
            else:
                # 记录每期股票数
                for period, stocks in factor.monthly_stock_pools.items():
                    active_logger().debug(f"{period}: {len(stocks)} 只股票")
        else:
            active_logger().info(f"=== 固定股票池统计 - {pool_name} ===")
            active_logger().info(f"描述: {description}")
            if hasattr(factor, 'stock_pool') and factor.stock_pool:
                active_logger().info(f"股票数量: {len(factor.stock_pool)}")
    except Exception as e:
        active_logger().warning(f"记录股票池统计失败: {e}")


def _close_factor_duckdb_handles(factor: Any, factor_name: str) -> None:
    """Close long-lived DuckDB readers before acquiring the shared write session."""
    try:
        if hasattr(factor, '_duckdb_adapter') and factor._duckdb_adapter is not None:
            factor._duckdb_adapter.close()
            factor._duckdb_adapter = None
            active_logger().debug("Closed factor DuckDB adapter for %s", factor_name)
    except Exception as exc:
        active_logger().debug("Failed to close factor DuckDB adapter for %s: %s", factor_name, exc)

    try:
        if hasattr(factor, 'dynamic_pool_manager') and factor.dynamic_pool_manager is not None:
            if hasattr(factor.dynamic_pool_manager, '_duckdb_conn') and factor.dynamic_pool_manager._duckdb_conn is not None:
                factor.dynamic_pool_manager._duckdb_conn.close()
                factor.dynamic_pool_manager._duckdb_conn = None
                active_logger().debug("Closed dynamic pool DuckDB connection for %s", factor_name)
    except Exception as exc:
        active_logger().debug("Failed to close dynamic pool DuckDB connection for %s: %s", factor_name, exc)


def _compact_combined_results(combined_results: Dict[str, Any]) -> Dict[str, Any]:
    """Strip large legacy frames not consumed by DuckDB result writers before IPC return."""
    return {k: v for k, v in combined_results.items() if k != "alphalens_data"}


def _persist_duckdb_metrics(
    *,
    factor_name: str,
    combined_results: Dict[str, Any],
    writer: ResultWriter,
    monthly_writer: Optional[Any],
    retry_interval_sec: float = 1,
) -> tuple[int, int]:
    """Persist analysis and monthly metrics in one DuckDB transaction."""
    with writer.duckdb_write_session(retry_interval_sec=retry_interval_sec) as session:
        conn = session.conn
        analysis_rows = 0
        monthly_rows = 0
        stage = "begin"
        active_logger().info(
            "DuckDB write session acquired: factor=%s wait_seconds=%.3f lock_retries=%d",
            factor_name,
            session.wait_seconds,
            session.retry_count,
        )
        conn.execute("BEGIN TRANSACTION")
        try:
            stage = "factor_analysis_results"
            analysis_rows = writer.write(
                factor_name,
                combined_results,
                duckdb_conn=conn,
                allow_fallback=False,
            )
            if monthly_writer is not None:
                stage = "monthly_pool_results"
                monthly_rows = monthly_writer.write(
                    factor_name,
                    combined_results,
                    duckdb_conn=conn,
                    allow_fallback=False,
                )
            stage = "commit"
            conn.execute("COMMIT")
        except Exception as exc:
            with suppress(Exception):
                conn.execute("ROLLBACK")
            active_logger().error(
                "Result persistence failed: factor=%s stage=%s wait_seconds=%.3f lock_retries=%d error=%s",
                factor_name,
                stage,
                session.wait_seconds,
                session.retry_count,
                exc,
            )
            raise
    return analysis_rows, monthly_rows


def _persist_analysis_outputs(
    *,
    factor: Any,
    factor_name: str,
    factor_df_unfiltered: pd.DataFrame,
    combined_results: Dict[str, Any],
    writer: ResultWriter,
    monthly_writer: Optional[Any],
    retry_interval_sec: float = 1,
    persist_duckdb: bool = True,
    result_out: Optional[Dict[str, Any]] = None,
    config: Optional[Dict[str, Any]] = None,
) -> bool:
    """Append factor values, then commit analysis and monthly metrics together."""

    monthly_using_duckdb = (
        monthly_writer is not None
        and getattr(monthly_writer, "using_duckdb", False)
    )
    if monthly_writer is not None and writer.using_duckdb != monthly_using_duckdb:
        raise RuntimeError(
            "Result writer and monthly writer backend mismatch; both writers must use the same backend."
        )

    if not writer.using_duckdb:
        raise RuntimeError("analysis result persistence requires a DuckDB writer")
    try:
        receipt = writer.write_market_factor_values(factor, factor_df_unfiltered, factor_name)
    finally:
        facade_attr("_close_factor_duckdb_handles", _close_factor_duckdb_handles)(factor, factor_name)
    collect_binding = bool(isinstance(config, Mapping) and config.get("_collect_factor_values_binding"))
    if collect_binding:
        binding_record = facade_attr("_extract_factor_values_binding_record", _extract_factor_values_binding_record)(
            factor=factor,
            factor_name=factor_name,
            receipt=receipt,
            writer=writer,
            config=config,
        )
        if result_out is not None:
            result_out["factor_values_binding"] = binding_record
            if isinstance(config, dict) and binding_record["factor_id"] in (config.get("_factor_binding_sources") or {}):
                result_out["factor_binding_source"] = config["_factor_binding_sources"][binding_record["factor_id"]]
        if persist_duckdb or result_out is None:
            config.setdefault("_factor_values_bindings", []).append(binding_record)
    if not persist_duckdb:
        if result_out is not None:
            result_out["combined_results"] = facade_attr("_compact_combined_results", _compact_combined_results)(combined_results)
        active_logger().info(
            "Persisted Scheme B factor values in worker: factor=%s identity=%s inserted=%d skipped=%d",
            factor_name, receipt.factor_identity_hash, receipt.inserted, receipt.skipped,
        )
        return True
    analysis_rows, monthly_rows = facade_attr("_persist_duckdb_metrics", _persist_duckdb_metrics)(
        factor_name=factor_name,
        combined_results=combined_results,
        writer=writer,
        monthly_writer=monthly_writer,
        retry_interval_sec=retry_interval_sec,
    )

    active_logger().info(
        "Persisted analysis outputs: factor=%s identity=%s inserted=%d skipped=%d analysis_rows=%d monthly_rows=%d",
        factor_name, receipt.factor_identity_hash, receipt.inserted, receipt.skipped, analysis_rows, monthly_rows,
    )
    return True


def _persist_materialized_factor_values(
    *,
    factor: Any,
    factor_name: str,
    factor_df: pd.DataFrame,
    writer: ResultWriter,
    start_date: str,
    end_date: str,
    factor_id: Optional[str] = None,
    evidence: dict | None = None,
) -> bool:
    """Append the requested factor snapshot without running analysis."""
    if factor_id is not None:
        from utils.market_factor.schema import validate_factor_id

        persisted_factor_id = validate_factor_id(factor_id)
    else:
        persisted_factor_id = factor_name
    store = getattr(writer, "factor_values_store", None)
    if evidence is not None and store is not None:
        evidence["store_was_empty"] = not store.root.exists() or not any(store.root.iterdir())
        evidence["factor_values_store"] = str(store.root)
    try:
        if evidence is not None:
            from backtest_and_analysis.evaluation.acceptance_binding import factor_source_sha256

            if source_digest := factor_source_sha256(type(factor)):
                evidence["factor_source_sha256"] = source_digest
        receipt = writer.write_market_factor_values(factor, factor_df, persisted_factor_id)
    finally:
        facade_attr("_close_factor_duckdb_handles", _close_factor_duckdb_handles)(factor, factor_name)
    active_logger().info(
        "Materialized factor values: factor=%s factor_id=%s start_date=%s end_date=%s identity=%s inserted=%d skipped=%d",
        factor_name, persisted_factor_id, start_date, end_date, receipt.factor_identity_hash, receipt.inserted, receipt.skipped,
    )
    if evidence is not None:
        if store is not None:
            from backtest_and_analysis.evaluation.acceptance_binding import raw_hashes

            evidence["receipt"] = receipt.to_dict()
            evidence["raw_sha256"] = raw_hashes(store, evidence["receipt"])
        evidence["materialized_rows"] = receipt.inserted + receipt.skipped
        evidence["factor_identity_hash"] = receipt.factor_identity_hash
        slot = getattr(factor, "slot", None)
        if slot is not None:
            profile = getattr(slot, "market_db_profile", None)
            evidence.update({
                "start_date": start_date, "end_date": end_date,
                "frequency": getattr(factor, "data_frequency", None),
                "output_frequency": getattr(factor, "output_frequency", None),
                "adjustment_policy": getattr(slot, "adjustment_policy", None),
                "provider": getattr(slot, "provider_kind", None),
                "slot_id": getattr(slot, "slot_id", None),
                "profile_hash": getattr(profile, "profile_hash", None) if profile is not None else None,
                "slot_config_hash": getattr(slot, "slot_config_hash", None) or getattr(factor, "slot_config_hash", None),
                "calendar_id": getattr(slot.calendar, "calendar_id", None),
                "calendar_hash": getattr(slot.calendar, "calendar_hash", None),
            })
        if evidence["materialized_rows"] < 1:
            raise RuntimeError(f"No materialized rows for {factor_name}")
    return True
