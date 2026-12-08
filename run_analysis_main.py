import argparse
import atexit
import concurrent.futures
import concurrent.futures.process
import hashlib
import inspect
import json
import logging
import multiprocessing as mp
import os
import re
import sys
import tempfile
from pathlib import Path
from collections.abc import Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import asdict
from numbers import Real
from typing import Any, Dict, List, Optional, Tuple
import pandas as pd
import time
from uuid import uuid4
from backtest_and_analysis.config import CONFIG
from backtest_and_analysis.factor_loader import FactorLoader
from backtest_and_analysis.price_fetcher import PriceFetcher
from backtest_and_analysis.alphalens_runner import AlphalensRunner, InsufficientCrossSectionAssets, MaxLossExceededError, _demean_float32_by_date
from backtest_and_analysis.evaluation import EvaluationEngine, evaluate_interval_usability
from backtest_and_analysis.evaluation.cross_section import (
    _adaptive_usability_inputs,
    _resolved_usability_horizon,
)
from backtest_and_analysis.evaluation.labels import (
    ExecutionConvention,
    UnifiedReturnLabeler,
    resolve_daily_calendar,
    validate_daily_horizons,
)
from backtest_and_analysis.evaluation.panel import EvaluationPanel
from backtest_and_analysis.result_writer import ResultWriter
from backtest_and_analysis.forward_returns_calculator import ForwardReturnsCalculator
from utils.batch_shared_data import BatchSharedDataContext, fetcher_lock
from utils.config_loader import load_and_parse_config, load_pit_config
from utils.contracts.factor_contract import resolve_factor_contract
from utils.data_store import connect_read_only
from utils.market_db.guards import require_single_market_db
from utils.slots.contracts import ExecutionProfile
from datetime import datetime, timedelta
from dateutil.relativedelta import relativedelta
import numpy as np

try:
    import duckdb
    DUCKDB_AVAILABLE = True
except ImportError:
    DUCKDB_AVAILABLE = False

# Import monthly pool result writer

try:
    from backtest_and_analysis.monthly_pool_result_writer import MonthlyPoolResultWriter
    MONTHLY_WRITER_AVAILABLE = True
except ImportError:
    MONTHLY_WRITER_AVAILABLE = False
    print("Warning: Monthly pool result writer not available")


def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


FACTOR_VALUES_BINDING_SCHEMA_VERSION = "factor_values_binding.v1"
_ISO_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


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
    loaded_raw = getattr(mod, "__file__", None) or inspect.getsourcefile(type(factor))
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
    disk_sha = _sha256_file(source_path)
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
    source_path, source_sha256 = _resolve_factor_source_sha256(factor, config)
    record = {
        "schema_version": FACTOR_VALUES_BINDING_SCHEMA_VERSION,
        "factor_id": factor_id,
        "source_sha256": source_sha256,
        "frequency": frequency,
        "factor_identity_hash": getattr(receipt, "factor_identity_hash", None),
        "factor_values_store": "" if store_root is None else str(store_root),
        "session_view": str(raw_view).strip() if isinstance(raw_view, str) and raw_view.strip() else None,
        "window_start": _normalize_iso_date(cfg.get("start_date") if cfg.get("start_date") is not None else period_cfg.get("start_date")),
        "window_end": _normalize_iso_date(cfg.get("end_date") if cfg.get("end_date") is not None else period_cfg.get("end_date")),
    }
    validated = _validate_factor_values_bindings([record])[0]
    if isinstance(config, dict):
        config.setdefault("_factor_binding_sources", {})[validated["factor_id"]] = str(source_path)
    return validated


def _validate_factor_values_bindings(bindings: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    from utils.contracts.execution_result import _is_sha256_hex

    validated: List[Dict[str, Any]] = []
    seen_ids: set[str] = set()
    seen_stems: set[str] = set()
    for raw in bindings:
        if not isinstance(raw, Mapping) or raw.get("schema_version") != FACTOR_VALUES_BINDING_SCHEMA_VERSION:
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
            "schema_version": FACTOR_VALUES_BINDING_SCHEMA_VERSION,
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


def _load_factor_value_cache(factor_class, config):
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
    source_path = inspect.getsourcefile(factor_class)
    if getattr(factor_class, "DATA_FREQUENCY", None) != "5m" or not cache_dir:
        return None
    if not source_path:
        raise RuntimeError("source-bound factor cache has no source path")
    source_hash = _sha256_file(source_path)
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
        if not os.path.isfile(data_path) or _sha256_file(data_path) != metadata.get(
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

# Import dynamic stock pool utilities
try:
    from utils.dynamic_stock_pool import DynamicStockPoolManager, StockFilter
    DYNAMIC_POOL_AVAILABLE = True
except ImportError:
    DYNAMIC_POOL_AVAILABLE = False
    print("Warning: Dynamic stock pool utilities not available. Only static pool analysis will work.")

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if hasattr(value, '__dict__'):
        return _jsonable(vars(value))
    return value


POOL_SNAPSHOT_CONTRACT = 'literal-filters-v3'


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
        'pool_contract': POOL_SNAPSHOT_CONTRACT,
        'pool_policy': load_pool_policy(),
        'start_date': config.get('start_date'),
        'end_date': config.get('end_date'),
        'fundamental_table': config.get('fundamental_table'),
        'price_table': config.get('price_table'),
        'pool_configs': _jsonable(pool_configs),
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
        if not expected_hash or _sha256_file(snapshot_path) != expected_hash:
            raise RuntimeError(f"read-only pool snapshot hash mismatch: {snapshot_path}")
        try:
            with open(snapshot_path, 'r', encoding='utf-8') as handle:
                payload = json.load(handle)
            pools = payload.get('pools') if isinstance(payload, dict) else None
            if not isinstance(pools, dict) or not all(isinstance(pool, dict) for pool in pools.values()):
                raise RuntimeError(f"read-only pool snapshot is invalid: {snapshot_path}")
            logger.info("复用只读股票池快照: %s", snapshot_path)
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
        if payload.get('fingerprint') != _pool_snapshot_fingerprint(config, pool_configs):
            logger.info("股票池快照已失效，将重新计算: %s", snapshot_path)
            return None
        pools = payload.get('pools')
        if not isinstance(pools, dict) or not all(isinstance(pool, dict) for pool in pools.values()):
            return None
        logger.info("复用已验证股票池快照: %s", snapshot_path)
        return pools
    except (OSError, ValueError, TypeError) as exc:
        logger.warning("读取股票池快照失败，将重新计算: %s", exc)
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
    payload = {
        'schema_version': 1,
        'fingerprint': _pool_snapshot_fingerprint(config, pool_configs),
        'pools': pools,
    }
    with open(temporary_path, 'w', encoding='utf-8') as handle:
        json.dump(payload, handle, ensure_ascii=False, sort_keys=True)
    os.replace(temporary_path, snapshot_path)
    logger.info("股票池快照已原子写入: %s", snapshot_path)


def _factor_data_start_date(factor_class: type, config: Dict[str, Any]) -> str:
    """Resolve declared trading-session warmup without silently truncating it."""
    from utils.factor_base import _get_pit_window_from_config
    from utils.trading_calendar import load_trading_calendar, CalendarCoverageError
    analysis_start = pd.Timestamp(config['start_date']).normalize()
    history_floor_value = config.get('factor_history_start_date')
    if not history_floor_value:
        return analysis_start.strftime('%Y-%m-%d')
    calendar = load_trading_calendar(duckdb_path=config.get('duckdb_path'), bindings=config.get('data_bindings'))
    trading_days = _get_pit_window_from_config(factor_class.__name__, config.get('data_frequency', '5m'))
    required_start = calendar.previous_sessions(analysis_start, trading_days)[0]
    if pd.Timestamp(history_floor_value).normalize() > required_start:
        raise CalendarCoverageError('factor_history_start_date truncates declared warmup sessions')
    return required_start.strftime('%Y-%m-%d')


def wait_for_db_connection(
    duckdb_path: Optional[str],
    retry_interval: int = 30,
) -> None:
    """Block until the configured DuckDB database is connectable."""
    if not DUCKDB_AVAILABLE:
        raise RuntimeError("DuckDB is required for factor analysis")
    if not duckdb_path:
        raise ValueError("duckdb_path is required; SQLite is no longer supported")
    from utils.data_store import database_exists
    if not database_exists(duckdb_path):
        raise FileNotFoundError(f"DuckDB database not found: {duckdb_path}")
    attempt = 0
    while True:
        try:
            conn = connect_read_only(duckdb_path)
            conn.close()
            logger.info("Database connection verified.")
            return
        except Exception as e:
            if "lock" not in str(e).lower():
                raise
            attempt += 1
            logger.warning(
                f"Database unavailable (attempt {attempt}): {e}  "
                f"-- retrying in {retry_interval}s ..."
            )
            time.sleep(retry_interval)


def wait_for_result_db_write_slot(
    duckdb_path: Optional[str],
    retry_interval: float = 1,
) -> None:
    """Block until the result DuckDB can be opened for exclusive writes."""
    if not DUCKDB_AVAILABLE or not duckdb_path:
        return

    from utils.duckdb_results_writer import acquire_exclusive_write_conn

    logger.info("Waiting for result database write slot: %s", duckdb_path)
    with acquire_exclusive_write_conn(duckdb_path, retry_interval_sec=retry_interval) as session:
        logger.info(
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
            
            logger.info(f"=== 股票池统计 - {pool_name} ===")
            logger.info(f"描述: {description}")
            logger.info(f"覆盖期间数: {total_periods}")
            logger.info(f"平均股票数: {avg_stocks:.1f}")
            logger.info(f"股票数范围: {min(stock_counts) if stock_counts else 0} - {max(stock_counts) if stock_counts else 0}")
            
            # 如果是周频动态股票池，额外打印“当前”股票池的股票数（取最近一个调仓周期）
            if rebalance_schedule == 'weekly':
                try:
                    # key 可能是 'YYYY-MM-DD'，按时间排序后取最后一个作为当前周期
                    sorted_periods = sorted(factor.monthly_stock_pools.keys())
                    current_period = sorted_periods[-1]
                    current_pool = factor.monthly_stock_pools[current_period]
                    logger.info(f"当前周度股票池({current_period})股票数量: {len(current_pool)}")
                except Exception as e:
                    logger.warning("记录当前周度股票池股票数失败: {e}")
            
            # 如果期间数过多（例如周频），只记录概要或部分
            if total_periods > 24:
                logger.debug(f"详细期间股票数已省略（共 {total_periods} 个期间）")
            else:
                # 记录每期股票数
                for period, stocks in factor.monthly_stock_pools.items():
                    logger.debug(f"{period}: {len(stocks)} 只股票")
        else:
            logger.info(f"=== 固定股票池统计 - {pool_name} ===")
            logger.info(f"描述: {description}")
            if hasattr(factor, 'stock_pool') and factor.stock_pool:
                logger.info(f"股票数量: {len(factor.stock_pool)}")
    except Exception as e:
        logger.warning(f"记录股票池统计失败: {e}")


def _close_factor_duckdb_handles(factor: Any, factor_name: str) -> None:
    """Close long-lived DuckDB readers before acquiring the shared write session."""
    try:
        if hasattr(factor, '_duckdb_adapter') and factor._duckdb_adapter is not None:
            factor._duckdb_adapter.close()
            factor._duckdb_adapter = None
            logger.debug("Closed factor DuckDB adapter for %s", factor_name)
    except Exception as exc:
        logger.debug("Failed to close factor DuckDB adapter for %s: %s", factor_name, exc)

    try:
        if hasattr(factor, 'dynamic_pool_manager') and factor.dynamic_pool_manager is not None:
            if hasattr(factor.dynamic_pool_manager, '_duckdb_conn') and factor.dynamic_pool_manager._duckdb_conn is not None:
                factor.dynamic_pool_manager._duckdb_conn.close()
                factor.dynamic_pool_manager._duckdb_conn = None
                logger.debug("Closed dynamic pool DuckDB connection for %s", factor_name)
    except Exception as exc:
        logger.debug("Failed to close dynamic pool DuckDB connection for %s: %s", factor_name, exc)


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
        logger.info(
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
            logger.error(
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
        _close_factor_duckdb_handles(factor, factor_name)
    collect_binding = bool(isinstance(config, Mapping) and config.get("_collect_factor_values_binding"))
    if collect_binding:
        binding_record = _extract_factor_values_binding_record(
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
            result_out["combined_results"] = _compact_combined_results(combined_results)
        logger.info(
            "Persisted Scheme B factor values in worker: factor=%s identity=%s inserted=%d skipped=%d",
            factor_name, receipt.factor_identity_hash, receipt.inserted, receipt.skipped,
        )
        return True
    analysis_rows, monthly_rows = _persist_duckdb_metrics(
        factor_name=factor_name,
        combined_results=combined_results,
        writer=writer,
        monthly_writer=monthly_writer,
        retry_interval_sec=retry_interval_sec,
    )

    logger.info(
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
    evidence: dict | None = None,
) -> bool:
    """Append the requested factor snapshot without running analysis."""
    try:
        receipt = writer.write_market_factor_values(factor, factor_df, factor_name)
    finally:
        _close_factor_duckdb_handles(factor, factor_name)
    logger.info(
        "Materialized factor values: factor=%s start_date=%s end_date=%s identity=%s inserted=%d skipped=%d",
        factor_name, start_date, end_date, receipt.factor_identity_hash, receipt.inserted, receipt.skipped,
    )
    if evidence is not None:
        evidence["materialized_rows"] = receipt.inserted + receipt.skipped
        if evidence["materialized_rows"] < 1:
            raise RuntimeError(f"No materialized rows for {factor_name}")
    return True


_DEFAULT_ALPHALENS_RUNNER = AlphalensRunner


def _use_legacy_alphalens_adapter(
    config: Optional[Dict[str, Any]],
    runner: Any = None,
) -> bool:
    """Use AlphalensRunner only when explicitly requested or monkeypatched by legacy callers."""
    if runner is not None:
        return True
    if config and bool(config.get("use_legacy_alphalens")):
        return True
    # Preserve compatibility with legacy tests that monkeypatch run_analysis_main.AlphalensRunner.
    return AlphalensRunner is not _DEFAULT_ALPHALENS_RUNNER


def _pricing_series_to_wide(pricing: pd.Series) -> pd.DataFrame:
    """Convert a two-level (asset, date) or (date, asset) pricing Series to a wide DataFrame."""
    if not isinstance(pricing, pd.Series):
        raise TypeError("pricing must be a Series")
    if pricing.empty:
        return pd.DataFrame()
    if not isinstance(pricing.index, pd.MultiIndex) or pricing.index.nlevels != 2:
        raise ValueError("pricing must have a two-level asset/date index")
    names = list(pricing.index.names)
    if "date" in names:
        date_level = names.index("date")
    elif "asset" in names:
        date_level = 1 - names.index("asset")
    else:
        try:
            pd.to_datetime(pricing.index.get_level_values(0)[:1], errors="raise")
            date_level = 0
        except Exception:
            date_level = 1
    asset_level = 1 - date_level
    dates = pd.to_datetime(pricing.index.get_level_values(date_level), errors="raise")
    if getattr(dates, "tz", None) is not None:
        dates = dates.tz_localize(None)
    canonical = pd.Series(
        pricing.to_numpy(),
        index=pd.MultiIndex.from_arrays([dates, pricing.index.get_level_values(asset_level)], names=["date", "asset"]),
        name=pricing.name,
    )
    if canonical.index.has_duplicates:
        dup = canonical.index[canonical.index.duplicated()].unique()[:3].tolist()
        raise ValueError(f"Duplicate daily close keys in pricing: {dup}")
    return canonical.unstack(level="asset").sort_index()


def _normalize_dt_frame(frame: pd.DataFrame) -> pd.DataFrame:
    idx = pd.to_datetime(frame.index, errors="raise")
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    out = frame.copy()
    out.index = idx
    return out[~out.index.duplicated(keep="last")].sort_index()


def _align_daily_factor_and_pricing(factor_df: pd.DataFrame, prices_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Align wide factor and price frames to overlapping timezone-naive session dates."""
    if isinstance(factor_df.index, pd.MultiIndex):
        raise ValueError("factor_df must have a one-dimensional date index")
    factor_aligned, prices_aligned = _normalize_dt_frame(factor_df), _normalize_dt_frame(prices_df)
    common_dates = factor_aligned.index.intersection(prices_aligned.index)
    if len(common_dates) == 0:
        raise ValueError("No overlapping dates after business day alignment")
    return factor_aligned.loc[common_dates].dropna(how="all"), prices_aligned.loc[prices_aligned.index >= common_dates.min()]


def _normalize_forward_returns_df(forward_returns: pd.DataFrame, pricing: pd.Series) -> pd.DataFrame:
    """Normalize forward returns to decimal, tz-naive (date, asset) MultiIndex format."""
    if not isinstance(forward_returns, pd.DataFrame):
        raise TypeError("forward_returns must be a DataFrame")
    if not forward_returns.empty and (not isinstance(forward_returns.index, pd.MultiIndex) or forward_returns.index.nlevels != 2):
        raise ValueError("forward_returns must have a two-level date/asset index")
    normalized = forward_returns.copy()
    if not normalized.empty:
        dates = pd.to_datetime(normalized.index.get_level_values(0), errors="raise")
        if getattr(dates, "tz", None) is not None:
            dates = dates.tz_localize(None)
        normalized.index = pd.MultiIndex.from_arrays([dates, normalized.index.get_level_values(1)], names=["date", "asset"])
        if normalized.index.has_duplicates:
            dup = normalized.index[normalized.index.duplicated()].unique()[:3].tolist()
            raise ValueError(f"Duplicate daily return keys in forward_returns: {dup}")
    rename_cols = {
        col: f"{int(col)}D" for col in normalized.columns
        if isinstance(col, (int, np.integer)) and not isinstance(col, (bool, np.bool_)) and f"{int(col)}D" not in normalized.columns
    }
    if rename_cols:
        normalized = normalized.rename(columns=rename_cols)
    unit = normalized.attrs.get("return_unit")
    if unit is None and isinstance(pricing, (pd.Series, pd.DataFrame)):
        profile = pricing.attrs.get("execution_profile")
        unit = getattr(profile, "return_unit", None) or getattr(profile, "unit", None)
    if unit == "percent":
        num_cols = [c for c in normalized.columns if pd.api.types.is_numeric_dtype(normalized[c])]
        if num_cols:
            normalized[num_cols] = normalized[num_cols] / 100.0
        normalized.attrs = {**normalized.attrs, "return_unit": "decimal"}
    return normalized


def _default_daily_execution_profile() -> ExecutionProfile:
    rules = ExecutionConvention.CLOSE_TO_CLOSE.value
    return ExecutionProfile(
        rules.entry_price_field, rules.exit_price_field, rules.min_entry_offset,
        rules.exit_adjustment, rules.unit, rules.gap_rule, "cross_session",
    )


def _label_daily_returns_with_labeler(
    pricing: pd.Series, prices_fixed: pd.DataFrame, calendar: Any, *, periods: tuple[int, ...], execution_lag: int,
) -> pd.DataFrame:
    """Compute daily forward-return labels directly via UnifiedReturnLabeler."""
    pricing_series = prices_fixed.stack().dropna()
    pricing_series.index.names = ["date", "asset"]
    pricing_series.attrs = pricing.attrs.copy()
    profile = pricing.attrs.get("execution_profile") if isinstance(pricing, pd.Series) else None
    if profile is None:
        profile = _default_daily_execution_profile()
    return UnifiedReturnLabeler(profile)._label_daily(pricing_series, calendar, execution_lag, periods).returns


def _build_daily_evaluation_panel(
    factor_df: pd.DataFrame, forward_returns: pd.DataFrame, *, periods: tuple[int, ...],
) -> Optional[tuple[EvaluationPanel, list[str]]]:
    """Build an EvaluationPanel preserving full signal-time cross-sections for quantile bins."""
    requested_cols = [col for col in dict.fromkeys(f"{int(p)}D" for p in periods) if col in forward_returns.columns]
    if not requested_cols or factor_df.empty:
        return None
    factor_stack = factor_df.stack()
    factor_valid = factor_stack.loc[np.isfinite(factor_stack.to_numpy(dtype=float, na_value=np.nan))].astype(float)
    factor_valid.index.names = ["date", "asset"]
    if factor_valid.empty:
        return None
    aligned_returns = forward_returns[requested_cols].reindex(factor_valid.index)
    has_valid_return = np.isfinite(aligned_returns.to_numpy(dtype=float, na_value=np.nan)).any(axis=1)
    if not has_valid_return.any():
        return None
    # Keep only dates with non-constant factor cross-sections and >= 1 valid return so trailing NaNs do not extend monthly HAC grids.
    nonconstant_dates = factor_valid.groupby(level=0).nunique()
    evaluable_dates = nonconstant_dates[nonconstant_dates > 1].index.intersection(
        factor_valid.index[has_valid_return].get_level_values(0).unique()
    )
    if evaluable_dates.empty:
        return None
    eval_factor = factor_valid.loc[factor_valid.index.get_level_values(0).isin(evaluable_dates)]
    eval_returns = aligned_returns.loc[eval_factor.index]
    long_df = pd.DataFrame({"factor": eval_factor, **{col: eval_returns[col].to_numpy(dtype=float, na_value=np.nan) for col in requested_cols}})
    return EvaluationPanel.from_long(long_df.astype(float)), requested_cols


def _attach_trading_calendar_attr(ic_df: pd.DataFrame, trading_calendar: Any) -> None:
    if trading_calendar is None:
        return
    from utils.session_calendar import SessionCalendar, TradingCalendar

    if not isinstance(trading_calendar, TradingCalendar) and isinstance(trading_calendar, SessionCalendar):
        trading_calendar = TradingCalendar(
            trading_calendar.sessions(), trading_calendar.start, trading_calendar.end, calendar_id=trading_calendar.calendar_id,
        )
    ic_df.attrs["trading_calendar"] = trading_calendar


def _minimal_evaluation_results(periods: tuple[int, ...], *, trading_calendar: Any = None) -> Dict[str, pd.DataFrame]:
    period_labels = [f"{int(p)}D" for p in dict.fromkeys(periods)]
    ic_df = pd.DataFrame({period: [np.nan] for period in period_labels})
    _attach_trading_calendar_attr(ic_df, trading_calendar)
    ir_df = pd.DataFrame({"ir": [np.nan] * len(period_labels)}, index=period_labels)
    ir_df.index.name = "period"
    return {"ic": ic_df, "ir": ir_df, "quantile_returns": pd.DataFrame(), "std_err": pd.DataFrame()}


def _resolve_eval_params(config: Dict, runner: Optional[AlphalensRunner] = None) -> tuple[tuple[int, ...], int, int]:
    """Resolve (periods, n_quantiles, execution_lag) before fetching prices."""
    periods = tuple(getattr(runner, "periods", None) or config.get("ic_periods") or (1, 5, 10))
    n_quantiles = int(getattr(runner, "n_quantiles", None) or config.get("n_quantiles", 5))
    execution_lag = int(getattr(runner, "execution_lag", config.get("execution_lag", 1)))
    return periods, n_quantiles, execution_lag


def _required_future_sessions(periods: tuple[int, ...], execution_lag: int, *, mining_only: bool = False) -> int:
    """Return post-end_date sessions required by UnifiedReturnLabeler for close-to-close horizons."""
    if mining_only or not periods:
        return 0
    sched = UnifiedReturnLabeler(_default_daily_execution_profile()).scheduler(int(execution_lag))
    return max(sched.trade_bar_indices(0, int(p))[1] for p in periods)


def _prepare_daily_clean_factor(
    factor_series: pd.Series, forward_returns: pd.DataFrame, columns: list[str], n_quantiles: int,
) -> Optional[pd.DataFrame]:
    """Bin signal-time finite factor values before aligning with precomputed or labeled returns."""
    valid_factor = factor_series.loc[np.isfinite(factor_series.to_numpy(dtype=float, na_value=np.nan))]
    common_index = valid_factor.index.intersection(forward_returns.index)
    if len(common_index) == 0:
        return None
    signal_quantiles = valid_factor.groupby(level=0).transform(
        lambda values: pd.qcut(values, q=n_quantiles, labels=False, duplicates="drop") + 1 if values.nunique() > 1 else np.nan
    )
    result_data = {"factor": valid_factor.loc[common_index], **{col: forward_returns.loc[common_index, col] for col in columns}}
    result_data["factor_quantile"] = signal_quantiles.loc[common_index]
    clean = pd.DataFrame(result_data).dropna(subset=["factor", "factor_quantile"])
    if clean.empty:
        return None
    clean["factor_quantile"] = clean["factor_quantile"].astype(int)
    return clean.dropna(subset=columns, how="all")


def _format_cross_section_results(
    statistics: Any, panel: EvaluationPanel, clean_factor: pd.DataFrame, buckets: np.ndarray,
    columns: list[str], *, raw_quantiles: bool, trading_calendar: Any = None,
) -> Dict[str, pd.DataFrame]:
    ic_data = pd.DataFrame({col: statistics.horizons[col].ic.values for col in columns}, index=panel.datetimes)
    hac_inference = {}
    for col in columns:
        result = statistics.horizons[col]
        hac, sizes = _adaptive_usability_inputs(
            result, col, "daily", datetimes=panel.datetimes, trading_calendar=trading_calendar,
        )
        hac_inference[col] = asdict(evaluate_interval_usability(
            hac,
            point_estimate=result.ic_summary.mean,
            point_reason=None if np.isfinite(result.ic_summary.mean) else result.ic_summary.reason,
            horizon=_resolved_usability_horizon(col, "daily"),
            cross_section_sizes=sizes,
            ic_method="spearman",
        ))
    ic_data.attrs["hac_inference"] = hac_inference
    _attach_trading_calendar_attr(ic_data, trading_calendar)
    ir_by_period = {}
    for col, values in ic_data.items():
        observed = values.dropna()
        deviation = observed.std()
        ir_by_period[col] = observed.mean() if len(observed) == 1 else observed.mean() / deviation if deviation > 0 else np.nan
    ir_df = pd.Series(ir_by_period, name="ir").rename_axis("period").to_frame()
    if raw_quantiles:
        occupied = sorted(clean_factor["factor_quantile"].unique())
        q_df = pd.concat({col: pd.DataFrame(statistics.horizons[col].bucket_returns[:, np.asarray(occupied) - 1], index=panel.datetimes, columns=occupied) for col in columns}, axis=1)
        q_df.columns.names = ["period", "quantile"]
        return {"ic": ic_data, "ir": ir_df, "quantile_returns": q_df, "std_err": pd.DataFrame()}
    present = np.zeros((len(panel.datetimes), statistics.turnover.shape[1] + 1), dtype=bool)
    rows, cols = np.nonzero(buckets)
    present[rows, buckets[rows, cols]] = True
    bucket, date_idx = np.nonzero(present.T)
    q_index = pd.MultiIndex.from_arrays([bucket, panel.datetimes.take(date_idx)], names=["factor_quantile", "date"])
    q_df = pd.DataFrame({col: statistics.horizons[col].bucket_returns[date_idx, bucket - 1] for col in columns}, index=q_index)
    std_df = pd.DataFrame({col: statistics.horizons[col].bucket_standard_errors[date_idx, bucket - 1] for col in columns}, index=q_index)
    for col in columns:
        if clean_factor[col].dtype == np.dtype("float32"):
            excess = _demean_float32_by_date(clean_factor[col])
            moments = excess.groupby([clean_factor["factor_quantile"], excess.index.get_level_values(0)]).agg(["mean", "std", "count"])
            q_df[col] = moments["mean"].astype(float)
            std_df[col] = moments["std"].astype(float) / np.sqrt(moments["count"])
    return {"ic": ic_data, "ir": ir_df, "quantile_returns": q_df, "std_err": std_df}


def _evaluate_daily_with_engine(
    factor_df: pd.DataFrame, pricing: pd.Series, forward_returns: Optional[pd.DataFrame] = None,
    *, periods: tuple[int, ...] = (1, 5, 10), n_quantiles: int = 5, execution_lag: int = 1, max_loss: float = 0.35,
) -> Dict[str, pd.DataFrame]:
    """Evaluate daily factor cross-sections directly with UnifiedReturnLabeler + EvaluationEngine."""
    unique_periods = tuple(dict.fromkeys(validate_daily_horizons(periods, execution_lag)))
    if isinstance(max_loss, (bool, np.bool_)) or not isinstance(max_loss, Real) or not np.isfinite(max_loss) or not 0 <= max_loss <= 1:
        raise ValueError("max_loss must be a finite number in [0, 1]")
    if isinstance(n_quantiles, (bool, np.bool_)) or not isinstance(n_quantiles, (int, np.integer)) or n_quantiles <= 0:
        raise ValueError("n_quantiles must be a positive integer")
    if not isinstance(factor_df, pd.DataFrame):
        raise TypeError("factor_df must be a DataFrame")
    if not isinstance(pricing, pd.Series):
        raise TypeError("pricing must be a Series")
    if forward_returns is not None and not isinstance(forward_returns, pd.DataFrame):
        raise TypeError("forward_returns must be a DataFrame")
    require_single_market_db(factor_df, pricing, forward_returns)
    if not factor_df.empty:
        if isinstance(factor_df.index, pd.MultiIndex):
            raise ValueError("factor_df must have a one-dimensional date index")
        pd.to_datetime(factor_df.index, errors="raise")
        factor_df.to_numpy(dtype=float, na_value=np.nan)
    if not pricing.empty and (not isinstance(pricing.index, pd.MultiIndex) or pricing.index.nlevels != 2):
        raise ValueError("pricing must have a two-level asset/date index")
    if forward_returns is not None and not forward_returns.empty:
        if not isinstance(forward_returns.index, pd.MultiIndex) or forward_returns.index.nlevels != 2:
            raise ValueError("forward_returns must have a two-level date/asset index")
        forward_returns.to_numpy(dtype=float, na_value=np.nan)
    resolved_calendar = pricing.attrs.get("trading_calendar")
    if forward_returns is None and not pricing.empty:
        resolved_calendar = resolve_daily_calendar(pricing, None)
        date_level = "date" if "date" in pricing.index.names else -1
        dates = pd.to_datetime(pricing.index.get_level_values(date_level))
        resolved_calendar.validate_coverage(dates.min(), dates.max())
    if not factor_df.empty and len(factor_df.columns.unique()) < 2:
        raise InsufficientCrossSectionAssets()
    input_count = int(np.isfinite(factor_df.to_numpy(dtype=float, na_value=np.nan)).sum()) if not factor_df.empty else 0
    retained_count = 0

    def minimal() -> Dict[str, pd.DataFrame]:
        loss = (input_count - retained_count) / input_count if input_count else 0.0
        if loss > max_loss:
            raise MaxLossExceededError(f"max_loss exceeded: loss={loss:.6g}, max_loss={max_loss:.6g}, retained={retained_count}/{input_count}")
        return _minimal_evaluation_results(unique_periods, trading_calendar=resolved_calendar)

    data_coverage = (factor_df.count().sum() / factor_df.size) if factor_df.size > 0 else 0.0
    if factor_df.empty or data_coverage < 0.05 or (prices_df := _pricing_series_to_wide(pricing)).empty:
        return minimal()
    factor_fixed, prices_fixed = _align_daily_factor_and_pricing(factor_df, prices_df)
    factor_series = factor_fixed.stack().dropna()
    factor_series.index.names = ["date", "asset"]
    if len(factor_series) < 50:
        return minimal()
    if forward_returns is None:
        forward_returns = _label_daily_returns_with_labeler(pricing, prices_fixed, resolved_calendar, periods=unique_periods, execution_lag=int(execution_lag))
    normalized_returns = _normalize_forward_returns_df(forward_returns, pricing)
    columns = [f"{int(p)}D" for p in unique_periods if f"{int(p)}D" in normalized_returns.columns]
    clean_factor = _prepare_daily_clean_factor(factor_series, normalized_returns, columns, int(n_quantiles)) if columns else None
    if clean_factor is None or clean_factor.empty:
        return minimal()
    retained_count = int((
        np.isfinite(clean_factor["factor"].to_numpy(dtype=float, na_value=np.nan))
        & np.isfinite(clean_factor["factor_quantile"].to_numpy(dtype=float, na_value=np.nan))
        & np.isfinite(clean_factor[columns].to_numpy(dtype=float, na_value=np.nan)).any(axis=1)
    ).sum())
    if ((input_count - retained_count) / input_count if input_count else 0.0) > max_loss:
        return minimal()
    values = clean_factor[["factor", *columns]]
    panel = EvaluationPanel.from_long(pd.DataFrame(values.to_numpy(dtype=float, na_value=np.nan), index=values.index, columns=values.columns))
    buckets = clean_factor["factor_quantile"].unstack().reindex(index=panel.datetimes, columns=panel.assets).fillna(0).to_numpy(dtype=np.intp)
    raw_quantiles = any(isinstance(clean_factor[col].dtype, pd.Float32Dtype) for col in columns)
    statistics = EvaluationEngine("cross_sectional").evaluate(
        panel, n_quantiles=max(2, int(n_quantiles), int(buckets.max(initial=0))), bucket_labels=buckets,
        _legacy_ic_rounding=True, return_mode="raw" if raw_quantiles else "cross_section_excess", bucket_standard_errors=not raw_quantiles,
    ).splits["full"].statistics
    return _format_cross_section_results(statistics, panel, clean_factor, buckets, columns, raw_quantiles=raw_quantiles, trading_calendar=resolved_calendar)


def _compute_mining_only_ic(
    factor_df: pd.DataFrame,
    pricing: pd.Series,
    periods: tuple[int, ...],
) -> pd.DataFrame:
    """Compute only the daily RankIC required by the mining admission gate."""
    if not isinstance(pricing.index, pd.MultiIndex) or pricing.index.names[0] != "asset":
        raise ValueError("mining-only pricing must use an (asset, date) MultiIndex")
    unique_periods = tuple(dict.fromkeys(validate_daily_horizons(periods, 1)))
    prices_df = _pricing_series_to_wide(pricing)
    factor_fixed, prices_fixed = _align_daily_factor_and_pricing(factor_df, prices_df)
    calendar = resolve_daily_calendar(pricing, None)
    forward_returns = _label_daily_returns_with_labeler(
        pricing, prices_fixed, calendar, periods=unique_periods, execution_lag=1,
    )
    built = _build_daily_evaluation_panel(factor_fixed, forward_returns, periods=unique_periods)
    if built is None:
        return pd.DataFrame(columns=[f"{p}D" for p in unique_periods])
    panel, columns = built
    statistics = EvaluationEngine("cross_sectional").evaluate(
        panel,
        n_quantiles=5,
        _legacy_ic_rounding=True,
        signal_diagnostics=False,
        return_diagnostics=False,
    ).splits["full"].statistics
    return pd.DataFrame(
        {column: statistics.horizons[column].ic.values for column in columns},
        index=panel.datetimes,
    )


def _resolve_daily_min_cross_section_size(config: Mapping[str, Any]) -> int:
    from backtest_and_analysis.time_series.evaluator import _integer

    resolved = [
        _integer(config[key], key)
        for key in ('min_cross_section_size', 'min_stocks')
        if key in config
    ]
    return max(resolved) if resolved else 3


def _publish_daily_bar_evaluation(
    config: Dict,
    *,
    factor_name: str,
    pool_name: str,
    factors: pd.DataFrame,
    pricing: pd.Series,
    price_fetcher: PriceFetcher,
    runner: Optional[AlphalensRunner] = None,
    periods: Optional[tuple[int, ...]] = None,
    n_quantiles: Optional[int] = None,
    execution_lag: Optional[int] = None,
) -> None:
    directory = config.get('_bar_evaluation_directory')
    if directory is None:
        return
    from tools.agent_harness.time_series_analysis import publish_legacy_daily_evaluation

    min_cross_section_size = _resolve_daily_min_cross_section_size(config)
    resolved_periods = tuple(periods if periods is not None else runner.periods)
    resolved_lag = int(execution_lag if execution_lag is not None else runner.execution_lag)
    resolved_quantiles = int(n_quantiles if n_quantiles is not None else runner.n_quantiles)
    with fetcher_lock(price_fetcher):
        publish_legacy_daily_evaluation(
            directory / uuid4().hex, pricing=pricing, factors=factors, price_fetcher=price_fetcher,
            factor_id=factor_name, pool_name=pool_name, horizons=resolved_periods,
            entry_offset_bars=resolved_lag, n_quantiles=resolved_quantiles,
            min_cross_section_size=min_cross_section_size,
        )

def _run_causal_gate_for_factor(factor: Any, config: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Run the automatic causal verification gate when required or fast-path execution is requested."""
    from utils.factor_base import FactorBase
    from utils.factor_core.slot_execution_mode import fast_path_request_status, supports_pit_replay_fallback

    if not isinstance(factor, FactorBase):
        return None
    if not supports_pit_replay_fallback(factor):
        factor._require_causal_verification = True
    else:
        bar_grid = bool(getattr(getattr(factor, "_frequency_route", None), "bar_grid", False))
        requested, _, _ = fast_path_request_status(factor, FactorBase, bar_grid=bar_grid)
        if not requested:
            return None

    from backtest_and_analysis.evaluation.causal_gate import CausalFastPathGateError, verify_factor_causality

    policy = config.get("causal_gate_policy") or "reject"
    raw_chunk = int(config.get("five_minute_stock_chunk_size", 0) or 0)
    gate = verify_factor_causality(
        factor, on_failure=policy, apply_to_factor=True, chunk_size=raw_chunk if raw_chunk > 0 else None,
    )
    report = gate.to_dict()
    config.setdefault("_causal_gate_reports", []).append(report)
    if not gate.ok:
        config["_causal_gate_failure"] = report
        raise CausalFastPathGateError(
            f"Causal fast-path gate rejected {gate.factor_name}: {gate.failure_reason}",
            gate_result=report,
        )
    if gate.status == "failed_fallback":
        logger.warning(
            "Causal fast-path gate fell back to pit_replay for %s: %s",
            gate.factor_name,
            gate.failure_reason,
        )
    return report


def _summarize_numeric_frame(table: pd.DataFrame) -> Dict[str, Dict[str, Any]]:
    summary: Dict[str, Dict[str, Any]] = {}
    numeric = table.select_dtypes(include="number")
    for col in numeric.columns:
        arr = numeric[col].to_numpy(dtype=float, na_value=np.nan)
        finite = arr[np.isfinite(arr)]
        if finite.size:
            summary[str(col)] = {
                "sample_count": int(finite.size),
                "mean": float(finite.mean()),
            }
    return summary


def _record_analysis_statistics(evidence: dict | None, results: Dict[str, Any]) -> None:
    if evidence is None:
        return
    stat_summary: Dict[str, Dict[str, Dict[str, Any]]] = {}
    count = 0
    for key in ("ic", "ir", "quantile_returns", "alphalens_data"):
        table = results.get(key)
        if isinstance(table, pd.DataFrame) and not table.empty:
            table_summary = _summarize_numeric_frame(table)
            if table_summary:
                stat_summary[key] = table_summary
                count += sum(entry["sample_count"] for entry in table_summary.values())
    if not stat_summary or not count:
        raise RuntimeError(f"No finite analysis statistics for {results['factor_name']}")
    evidence["stat_summary"] = stat_summary
    evidence["finite_stat_count"] = count


def _merge_evaluation_results(
    combined_results: Dict[str, Any],
    eval_results: Any,
    factor_name: str,
) -> None:
    if eval_results is None:
        return
    if isinstance(eval_results, dict):
        if eval_results:
            combined_results.update(eval_results)
    elif isinstance(eval_results, pd.DataFrame):
        if not eval_results.empty:
            combined_results['alphalens_data'] = eval_results
            logger.warning(f"alphalens_results is DataFrame instead of dict for factor {factor_name}")
    else:
        logger.warning(f"Unexpected alphalens_results type: {type(eval_results)} for factor {factor_name}")


def _fetcher_kwargs(config: Dict[str, Any]) -> Dict[str, Any]:
    return {k: config.get(k) for k in ("duckdb_path", "price_table", "parquet_dir", "data_config_path")}

def _init_batch_context(config: Dict[str, Any], items: List[Any], price_fetcher: Any, resources: Optional[Dict[str, Any]]) -> Optional[BatchSharedDataContext]:
    kw = _fetcher_kwargs(config)
    ctx = BatchSharedDataContext.from_config(config, factors_or_classes=items, price_fetcher=price_fetcher, price_fetcher_factory=lambda: PriceFetcher(**kw))
    if resources is not None and ctx is not None: resources['shared_context'] = ctx
    return ctx

def _fetch_batch_pricing(config: Dict[str, Any], code_list: List[str], start_date: str, end_date: str, future_periods: int, *, price_fetcher: Any = None, shared_context: Optional[BatchSharedDataContext] = None) -> tuple[Any, pd.Series]:
    kw = _fetcher_kwargs(config)
    if shared_context is not None:
        if price_fetcher is None and shared_context._price_fetcher is None and shared_context._price_fetcher_factory is None:
            shared_context._price_fetcher_factory = lambda: PriceFetcher(**kw)
        fetcher = shared_context.get_price_fetcher(price_fetcher=price_fetcher, **kw)
        return fetcher, shared_context.get_or_fetch_pricing(code_list, start_date, end_date, future_periods=future_periods, price_fetcher=fetcher, **kw)
    fetcher = price_fetcher if price_fetcher is not None else PriceFetcher(**kw)
    with fetcher_lock(fetcher):
        return fetcher, fetcher.fetch(code_list, start_date, end_date, future_periods=future_periods)

def _resolve_batch_forward_returns(config: Dict[str, Any], pricing: pd.Series, code_list: List[str], start_date: str, end_date: str, periods: tuple[int, ...], execution_lag: int, *, pool_name: str = "static", source_signature: str = "", default_cache_dir: Optional[str] = None, shared_context: Optional[BatchSharedDataContext] = None) -> Optional[pd.DataFrame]:
    use_disk = config.get('use_precomputed_returns', True)
    disk_dir = (config.get('forward_returns_cache_dir') or default_cache_dir or config.get('cache_dir')) if use_disk else None
    if shared_context is not None and shared_context.use_batch_shared_returns:
        return shared_context.get_or_compute_forward_returns(pricing, code_list, start_date, end_date, periods, execution_lag=execution_lag, pool_name=pool_name, source_signature=source_signature, cache_dir=disk_dir, calculator_factory=ForwardReturnsCalculator)
    if not use_disk: return None
    return ForwardReturnsCalculator(cache_dir=disk_dir).calculate_or_load_forward_returns(pricing, code_list, start_date, end_date, periods, execution_lag=execution_lag, source_signature=source_signature)


def analyze_factor_static(
    factor, price_fetcher, runner, writer, monthly_writer, config, forward_returns=None, *,
    evidence: dict | None = None,
    shared_context: Optional[BatchSharedDataContext] = None,
    persist_duckdb: bool = True,
    result_out: Optional[Dict[str, Any]] = None,
):
    """
    对单个因子进行静态股票池分析（主路径直接调用 EvaluationEngine + UnifiedReturnLabeler）
    
    Args:
        factor: 因子实例
        price_fetcher: 价格数据获取器实例
        runner: 可选旧格式 AlphalensRunner 适配器实例（仅显式请求旧格式兼容时传入）
        writer: 结果写入器实例
        config: 配置字典
        forward_returns: 预计算的前瞻收益率DataFrame，可选
    """
    factor_name = factor.__class__.__name__
    logger.info(f"Analyzing factor: {factor_name}")
    
    try:
        if shared_context is not None:
            factor._batch_shared_data = shared_context
        causal_gate_report = _run_causal_gate_for_factor(factor, config)
        # 获取因子值
        factor_df = factor.get_factor_values()
        logger.info(f"Factor values shape: {factor_df.shape}")
        
        if factor_df.empty:
            logger.warning(f"Factor {factor_name} has no data, skipping")
            return False
        
        factor_df_unfiltered = factor_df
        
        # 获取因子覆盖的股票代码
        code_list = factor_df.columns.tolist()
        
        # 获取价格数据
        start_date = factor_df.index.min().strftime('%Y-%m-%d')
        end_date = factor_df.index.max().strftime('%Y-%m-%d')
        periods, n_quantiles, execution_lag = _resolve_eval_params(config, runner)

        # 获取价格数据
        price_fetcher, pricing = _fetch_batch_pricing(
            config, code_list, start_date, end_date, _required_future_sessions(periods, execution_lag),
            price_fetcher=price_fetcher, shared_context=shared_context,
        )
        if forward_returns is None and shared_context is not None and shared_context.use_batch_shared_returns:
            forward_returns = _resolve_batch_forward_returns(
                config, pricing, code_list, start_date, end_date, periods, execution_lag,
                shared_context=shared_context,
            )
        logger.info(f"Price data fetched for {len(code_list)} stocks from {start_date} to {end_date}")
        
        # 打印详细信息进行比对
        logger.debug(f"Factor stock codes: {code_list}")
        
        # 检查哪些股票成功获取了价格
        if isinstance(pricing.index, pd.MultiIndex):
            price_stocks = pricing.index.get_level_values(0).unique()
        else:
            price_stocks = pricing.columns
        logger.debug(f"Price data available for: {list(price_stocks)}")
        
        # 找出缺失的股票
        missing_stocks = set(code_list) - set(price_stocks)
        if missing_stocks:
            logger.warning(f"Missing price data for: {missing_stocks}")

        if _use_legacy_alphalens_adapter(config, runner):
            active_runner = runner if runner is not None else AlphalensRunner(
                n_quantiles=n_quantiles, periods=periods, execution_lag=execution_lag,
            )
            eval_results = active_runner.run(factor_df, pricing, forward_returns)
        else:
            eval_results = _evaluate_daily_with_engine(
                factor_df, pricing, forward_returns, periods=periods, n_quantiles=n_quantiles, execution_lag=execution_lag,
            )
        if forward_returns is not None:
            logger.info(f"Evaluation complete for {factor_name} using pre-calculated forward returns")
        else:
            logger.info(f"Evaluation complete for {factor_name} (includes IC/IR analysis)")
        
        # 组合结果 - Fix the data structure to prevent KeyError 'ic'
        combined_results = {
            'factor_name': factor_name,
            'pool_type': 'static',
            'factor_statistics': {
                'factor_shape': factor_df.shape,
                'start_date': start_date,
                'end_date': end_date,
                'stock_count': len(code_list)
            }
        }
        if causal_gate_report is not None:
            combined_results['causal_gate'] = causal_gate_report
        
        _merge_evaluation_results(combined_results, eval_results, factor_name)
        
        _record_analysis_statistics(evidence, combined_results)
        _publish_daily_bar_evaluation(
            config, factor_name=factor_name, pool_name='static', factors=factor_df,
            pricing=pricing, price_fetcher=price_fetcher, runner=runner,
            periods=periods, n_quantiles=n_quantiles, execution_lag=execution_lag,
        )
        is_mining = bool(config.get("mining_only"))
        if result_out is not None:
            result_out["persist_monthly"] = not is_mining
        _persist_analysis_outputs(
            factor=factor,
            factor_name=factor_name,
            factor_df_unfiltered=factor_df_unfiltered,
            combined_results=combined_results,
            writer=writer,
            monthly_writer=(None if is_mining else monthly_writer),
            persist_duckdb=persist_duckdb,
            result_out=result_out,
            config=config,
        )
        return True
    except Exception as e:
        logger.error(f"Error analyzing factor {factor_name}: {e}", exc_info=True)
        if result_out is not None:
            result_out["error"] = str(e)
        return False

def _extract_pool_stock_filters(pool_config: Dict[str, Any]) -> List[Any]:
    filters = []
    if 'filters' in pool_config:
        for filter_config in pool_config['filters']:
            # Check if filter_config is already a StockFilter object
            if isinstance(filter_config, StockFilter):
                filters.append(filter_config)
            else:
                # If it's still a dictionary, convert it to StockFilter
                filters.append(StockFilter(
                    field=filter_config['field'],
                    operator=filter_config['operator'],
                    value=filter_config['value'],
                    description=filter_config.get('description', '')
                ))
    return filters


def _parse_dynamic_factor_setup(
    factor_class: type,
    pool_config: Dict[str, Any],
    config: Dict[str, Any],
) -> Dict[str, Any]:
    pool_name = pool_config.get('name', 'dynamic_pool')
    pool_description = pool_config.get('description', 'Dynamic stock pool')
    filters = _extract_pool_stock_filters(pool_config)
    max_stocks = pool_config.get('max_stocks', None)
    sort_by = pool_config.get('sort_by', None)
    ascending = pool_config.get('ascending', False)
    factor_name = f"{factor_class.__name__}_{pool_name}"
    analysis_started = time.perf_counter()
    logger.info(f"开始分析因子: {factor_name}")
    # PIT 动态复权配置：因子计算时启用动态复权，IC/IR 分析时由 PriceFetcher 应用 factor 复权价格
    pit_config = load_pit_config(config)
    return {
        'pool_name': pool_name,
        'pool_description': pool_description,
        'filters': filters,
        'max_stocks': max_stocks,
        'sort_by': sort_by,
        'ascending': ascending,
        'factor_name': factor_name,
        'analysis_started': analysis_started,
        'pit_enabled': pit_config.get('enabled', True),
        'pit_factor_column': pit_config.get('factor_column', 'factor'),
    }


def _instantiate_dynamic_factor(
    factor_class: type,
    pool_config: Dict[str, Any],
    config: Dict[str, Any],
    engine: Any,
    monthly_stock_pools: Any,
    shared_context: Optional[BatchSharedDataContext],
    setup: Dict[str, Any],
) -> tuple[Any, Optional[Dict[str, Any]]]:
    factor = factor_class(
        db_connection=engine,
        factor_name=setup['factor_name'],
        start_date=(config.get("_resolved_factor_start_dates") or {}).get(factor_class.__name__) or _factor_data_start_date(factor_class, config),
        end_date=config['end_date'],
        use_dynamic_pool=True,
        stock_filters=setup['filters'],
        max_stocks_per_month=setup['max_stocks'],
        sort_by=setup['sort_by'],
        ascending=setup['ascending'],
        cache_dir=config.get('cache_dir'),
        rebalance_period_months=pool_config.get('rebalance_period_months', 1),
        rebalance_schedule=pool_config.get('rebalance_schedule', 'quarterly'),
        monthly_stock_pools=monthly_stock_pools,  # 传递预计算的股票池
        fundamental_table=config.get('fundamental_table', 'factor_data'),
        price_table=config.get('price_table', 'price_data'),
        # DuckDB 高性能后端配置
        db_backend=config.get('db_backend', 'auto'),
        duckdb_path=config.get('duckdb_path'),
        parquet_dir=config.get('parquet_dir'),
        data_config_path=config.get('data_config_path'),
        source_policy=config.get('source_policy'),
        use_duckdb_cache=config.get('use_duckdb_cache', True),
        duckdb_cache_size_mb=config.get('duckdb_cache_size_mb', 2000),
        # PIT 动态复权配置 - 因子计算时启用
        pit_enabled=setup['pit_enabled'],
        pit_factor_column=setup['pit_factor_column'],
    )
    if shared_context is not None:
        factor._batch_shared_data = shared_context
    causal_gate_report = _run_causal_gate_for_factor(factor, config)
    return factor, causal_gate_report


def _compute_and_filter_dynamic_factor(
    factor_class: type,
    factor: Any,
    factor_name: str,
    config: Dict[str, Any],
    performance: Dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, Optional[tuple[str, str]]]:
    # 先获取未过滤的因子值（包含所有股票），然后在内存中过滤，避免重复查询 23M+ 行
    try:
        factor_started = time.perf_counter()
        chunk_size = int(config.get('five_minute_stock_chunk_size', 0) or 0)
        factor_df_unfiltered = _load_factor_value_cache(factor_class, config)
        cache_hit = factor_df_unfiltered is not None
        if not cache_hit:
            factor_df_unfiltered = factor.get_factor_values_unfiltered_chunked(chunk_size)
        analysis_start = pd.Timestamp(config['start_date'])
        factor_df_unfiltered = factor_df_unfiltered.loc[
            pd.to_datetime(factor_df_unfiltered.index) >= analysis_start
        ]
        performance['factor_seconds'] = time.perf_counter() - factor_started
        performance.update(getattr(factor, 'last_performance_metrics', {}))
        performance['factor_value_cache_hit'] = cache_hit
        logger.info(f"因子 {factor_name} 值形状 (未过滤): {factor_df_unfiltered.shape}")

        # 在内存中应用动态股票池过滤 - 避免第二次数据库查询
        if hasattr(factor, 'monthly_stock_pools') and factor.monthly_stock_pools:
            from utils.dynamic_stock_pool import apply_date_level_pool_filter_to_wide_df
            factor_df = apply_date_level_pool_filter_to_wide_df(
                factor_df_unfiltered,
                factor.monthly_stock_pools
            )
            logger.info(f"因子 {factor_name} 值形状 (已过滤): {factor_df.shape} (日期级别动态股票池过滤)")
        else:
            factor_df = factor_df_unfiltered.copy()
            logger.info(f"因子 {factor_name} 值形状 (已过滤): {factor_df.shape}")

    except Exception as e:
        if config.get('materialize_only') or (
            getattr(factor, 'use_dynamic_pool', False)
            and (
                getattr(factor, 'monthly_stock_pools', None)
                or getattr(factor, 'stock_pools_by_period', None)
            )
        ):
            raise  # Never publish a silently pool-masked fallback panel.
        logger.warning(f"获取未过滤因子值失败，回退到传统方式: {e}")
        performance['factor_value_cache_hit'] = False
        factor_df = factor.get_factor_values()
        logger.info(f"因子 {factor_name} 值形状 (已过滤): {factor_df.shape}")
        factor_df_unfiltered = factor_df

    materialize_range = None
    if config.get('materialize_only'):
        # Store the computed pool-union panel, not the analysis membership
        # mask. A T-day entrant needs its already-known T-1 value. Training
        # and evaluation apply their own dated pool filters downstream.
        factor_df = factor_df_unfiltered
        start_date = pd.Timestamp(config['start_date']).normalize()
        end_date = pd.Timestamp(config['end_date']).normalize()
        factor_dates = pd.to_datetime(factor_df.index).normalize()
        factor_df = factor_df.loc[
            (factor_dates >= start_date) & (factor_dates <= end_date)
        ]
        materialize_range = (
            start_date.strftime('%Y-%m-%d'),
            end_date.strftime('%Y-%m-%d'),
        )
    return factor_df, factor_df_unfiltered, materialize_range


def _validate_dynamic_factor_coverage(
    factor_df: pd.DataFrame,
    factor_name: str,
) -> Optional[tuple[float, List[Any]]]:
    if factor_df.empty:
        logger.warning(f"因子 {factor_name} 没有数据，跳过分析")
        return None
    non_null_count = factor_df.count().sum()
    total_count = factor_df.size
    data_coverage = non_null_count / total_count if total_count > 0 else 0
    logger.info(f"因子 {factor_name} 数据覆盖率: {data_coverage:.2%} ({non_null_count}/{total_count})")
    if data_coverage < 0.01:
        logger.warning(f"因子 {factor_name} 数据覆盖率过低 ({data_coverage:.2%})，跳过分析")
        return None
    valid_stocks = factor_df.columns[factor_df.count() > 0].tolist()
    if len(valid_stocks) < 5:
        logger.warning(f"因子 {factor_name} 有效股票数量过少 ({len(valid_stocks)})，跳过分析")
        return None
    return data_coverage, valid_stocks


def _fetch_and_validate_dynamic_pricing(
    config: Dict[str, Any],
    factor_df: pd.DataFrame,
    factor_name: str,
    performance: Dict[str, Any],
    shared_context: Optional[BatchSharedDataContext],
    runner: Any,
) -> Optional[Dict[str, Any]]:
    all_stocks = list(set(factor_df.columns))
    start_date = factor_df.index.min().strftime('%Y-%m-%d')
    end_date = factor_df.index.max().strftime('%Y-%m-%d')
    periods, n_quantiles, execution_lag = _resolve_eval_params(config, runner)
    future_periods = _required_future_sessions(
        periods, execution_lag, mining_only=bool(config.get('mining_only')),
    )
    try:
        price_started = time.perf_counter()
        price_fetcher, pricing = _fetch_batch_pricing(
            config, all_stocks, start_date, end_date, future_periods, shared_context=shared_context,
        )
        logger.info(f"获取了 {len(all_stocks)} 只股票从 {start_date} 到 {end_date} 的价格数据")
        performance['price_fetch_seconds'] = time.perf_counter() - price_started
    except Exception as e:
        logger.error(f"获取价格数据失败: {e}")
        return None

    if isinstance(pricing.index, pd.MultiIndex):
        price_stocks = pricing.index.get_level_values(0).unique()
    else:
        price_stocks = pricing.columns if hasattr(pricing, 'columns') else []
    common_stocks = set(all_stocks) & set(price_stocks)
    if len(common_stocks) < 3:
        logger.warning(f"因子 {factor_name} 与价格数据的股票交集过少 ({len(common_stocks)})，跳过分析")
        return None
    return {
        'all_stocks': all_stocks,
        'start_date': start_date,
        'end_date': end_date,
        'periods': periods,
        'n_quantiles': n_quantiles,
        'execution_lag': execution_lag,
        'price_fetcher': price_fetcher,
        'pricing': pricing,
        'common_stocks': common_stocks,
    }


def _run_dynamic_mining_only_branch(
    *,
    factor: Any,
    factor_name: str,
    pool_name: str,
    factor_df: pd.DataFrame,
    factor_df_unfiltered: pd.DataFrame,
    data_coverage: float,
    price_bundle: Dict[str, Any],
    performance: Dict[str, Any],
    writer: Any,
    persist_duckdb: bool,
    evidence: dict | None,
    result_out: Optional[Dict[str, Any]],
    config: Optional[Dict[str, Any]] = None,
) -> bool:
    ic = _compute_mining_only_ic(factor_df, price_bundle['pricing'], price_bundle['periods'])
    combined_results = {
        'factor_name': factor_name,
        'pool_type': pool_name,
        'factor_statistics': {
            'factor_shape': factor_df.shape,
            'start_date': price_bundle['start_date'],
            'end_date': price_bundle['end_date'],
            'stock_count': len(price_bundle['all_stocks']),
            'data_coverage': data_coverage,
        },
        'ic': ic,
        'quantile_returns': pd.DataFrame(),
        'performance_metrics': {**performance, 'mining_only': True},
    }
    _record_analysis_statistics(evidence, combined_results)
    if result_out is not None:
        result_out["persist_monthly"] = False
    persisted = _persist_analysis_outputs(
        factor=factor,
        factor_name=factor_name,
        factor_df_unfiltered=factor_df_unfiltered,
        combined_results=combined_results,
        writer=writer,
        monthly_writer=None,
        persist_duckdb=persist_duckdb,
        result_out=result_out,
        config=config,
    )
    if persisted:
        logger.info("PERF_METRICS %s", json.dumps(combined_results['performance_metrics'], ensure_ascii=False, sort_keys=True))
    return persisted


def _evaluate_and_persist_dynamic_factor(
    *,
    factor: Any,
    factor_name: str,
    pool_config: Dict[str, Any],
    pool_name: str,
    pool_description: str,
    config: Dict[str, Any],
    factor_df: pd.DataFrame,
    factor_df_unfiltered: pd.DataFrame,
    data_coverage: float,
    valid_stocks: List[Any],
    price_bundle: Dict[str, Any],
    performance: Dict[str, Any],
    analysis_started: float,
    causal_gate_report: Optional[Dict[str, Any]],
    writer: Any,
    monthly_writer: Any,
    runner: Any,
    shared_context: Optional[BatchSharedDataContext],
    persist_duckdb: bool,
    evidence: dict | None,
    result_out: Optional[Dict[str, Any]],
) -> bool:
    periods = price_bundle['periods']
    n_quantiles = price_bundle['n_quantiles']
    execution_lag = price_bundle['execution_lag']
    pricing = price_bundle['pricing']
    price_fetcher = price_bundle['price_fetcher']
    all_stocks = price_bundle['all_stocks']
    start_date = price_bundle['start_date']
    end_date = price_bundle['end_date']
    common_stocks = price_bundle['common_stocks']

    use_legacy_adapter = _use_legacy_alphalens_adapter(config, runner)
    active_runner = (
        runner if runner is not None
        else AlphalensRunner(n_quantiles=n_quantiles, periods=periods, execution_lag=execution_lag)
        if use_legacy_adapter else None
    )

    try:
        eval_started = time.perf_counter()
        forward_returns = _resolve_batch_forward_returns(
            config, pricing, all_stocks, start_date, end_date, periods, execution_lag,
            pool_name=pool_name, source_signature=_pool_snapshot_fingerprint(config, [pool_config]),
            shared_context=shared_context,
        )
        if active_runner is not None:
            eval_results = active_runner.run(factor_df, pricing, forward_returns)
        else:
            eval_results = _evaluate_daily_with_engine(
                factor_df, pricing, forward_returns, periods=periods, n_quantiles=n_quantiles, execution_lag=execution_lag,
            )
        elapsed = time.perf_counter() - eval_started
        performance['evaluation_seconds'] = elapsed
        performance['alphalens_seconds'] = elapsed
        logger.info(f"完成 {factor_name} 的因子评测分析（包含IC/IR分析）")
    except Exception as e:
        logger.error(f"因子评测分析失败: {e}", exc_info=True)
        return False

    # 组合结果 - Fix the data structure to prevent KeyError 'ic'
    combined_results = {
        'factor_name': factor_name,
        'pool_type': pool_name,
        'pool_description': pool_description,
        'factor_statistics': {
            'factor_shape': factor_df.shape,
            'start_date': start_date,
            'end_date': end_date,
            'stock_count': len(all_stocks),
            'data_coverage': data_coverage,
            'valid_stocks': len(valid_stocks),
            'common_stocks': len(common_stocks),
        },
    }
    _merge_evaluation_results(combined_results, eval_results, factor_name)
    performance['analysis_before_persist_seconds'] = time.perf_counter() - analysis_started
    combined_results['performance_metrics'] = performance.copy()
    if causal_gate_report is not None:
        combined_results['causal_gate'] = causal_gate_report
    persist_started = time.perf_counter()
    _record_analysis_statistics(evidence, combined_results)
    _publish_daily_bar_evaluation(
        config, factor_name=factor_name, pool_name=pool_name, factors=factor_df,
        pricing=pricing, price_fetcher=price_fetcher, runner=active_runner,
        periods=periods, n_quantiles=n_quantiles, execution_lag=execution_lag,
    )
    if result_out is not None:
        result_out["persist_monthly"] = True
    _persist_analysis_outputs(
        factor=factor,
        factor_name=factor_name,
        factor_df_unfiltered=factor_df_unfiltered,
        combined_results=combined_results,
        writer=writer,
        monthly_writer=monthly_writer,
        persist_duckdb=persist_duckdb,
        result_out=result_out,
        config=config,
    )
    performance['persist_seconds'] = time.perf_counter() - persist_started
    performance['total_seconds'] = time.perf_counter() - analysis_started
    logger.info("PERF_METRICS %s", json.dumps(performance, ensure_ascii=False, sort_keys=True))
    log_pool_statistics(factor, pool_name, pool_description)
    return True


def analyze_factor_dynamic(
    factor_class,
    pool_config,
    config,
    engine,
    writer,
    monthly_writer,
    monthly_stock_pools=None,
    *,
    evidence: dict | None = None,
    runner: Any = None,
    shared_context: Optional[BatchSharedDataContext] = None,
    persist_duckdb: bool = True,
    result_out: Optional[Dict[str, Any]] = None,
):
    """
    使用动态股票池分析单个因子
    
    Args:
        factor_class: 因子类
        pool_config: 股票池配置字典，包含name, description, filters等
        config: 全局配置
        engine: 数据库引擎
        monthly_stock_pools: 预计算的动态股票池（可选）
    """
    setup = _parse_dynamic_factor_setup(factor_class, pool_config, config)
    factor_name = setup['factor_name']
    performance = {'factor_name': factor_name}
    analysis_started = setup['analysis_started']

    try:
        factor, causal_gate_report = _instantiate_dynamic_factor(
            factor_class, pool_config, config, engine, monthly_stock_pools, shared_context, setup,
        )
        factor_df, factor_df_unfiltered, materialize_range = _compute_and_filter_dynamic_factor(
            factor_class, factor, factor_name, config, performance,
        )
        coverage_info = _validate_dynamic_factor_coverage(factor_df, factor_name)
        if coverage_info is None:
            return False
        data_coverage, valid_stocks = coverage_info

        if materialize_range is not None:
            return _persist_materialized_factor_values(
                factor=factor,
                factor_name=factor_name,
                factor_df=factor_df,
                writer=writer,
                start_date=materialize_range[0],
                end_date=materialize_range[1],
                **({"evidence": evidence} if evidence is not None else {}),
            )

        price_bundle = _fetch_and_validate_dynamic_pricing(
            config, factor_df, factor_name, performance, shared_context, runner,
        )
        if price_bundle is None:
            return False

        if config.get('mining_only'):
            return _run_dynamic_mining_only_branch(
                factor=factor,
                factor_name=factor_name,
                pool_name=setup['pool_name'],
                factor_df=factor_df,
                factor_df_unfiltered=factor_df_unfiltered,
                data_coverage=data_coverage,
                price_bundle=price_bundle,
                performance=performance,
                writer=writer,
                persist_duckdb=persist_duckdb,
                evidence=evidence,
                result_out=result_out,
                config=config,
            )

        return _evaluate_and_persist_dynamic_factor(
            factor=factor,
            factor_name=factor_name,
            pool_config=pool_config,
            pool_name=setup['pool_name'],
            pool_description=setup['pool_description'],
            config=config,
            factor_df=factor_df,
            factor_df_unfiltered=factor_df_unfiltered,
            data_coverage=data_coverage,
            valid_stocks=valid_stocks,
            price_bundle=price_bundle,
            performance=performance,
            analysis_started=analysis_started,
            causal_gate_report=causal_gate_report,
            writer=writer,
            monthly_writer=monthly_writer,
            runner=runner,
            shared_context=shared_context,
            persist_duckdb=persist_duckdb,
            evidence=evidence,
            result_out=result_out,
        )
    except Exception as e:
        logger.error(f"分析因子 {factor_name} 时出错: {e}", exc_info=True)
        if result_out is not None:
            result_out["error"] = str(e)
        return False

def parse_dynamic_pool_config(config: Dict) -> List[Dict]:
    """解析动态股票池配置"""
    pool_configs = []
    
    dynamic_pools = config.get('dynamic_pools', {})
    for pool_name, pool_settings in dynamic_pools.items():
        if pool_settings.get('enabled', True):
            pool_config = {
                'name': pool_name,
                'description': pool_settings.get('description', pool_name),
                'filters': pool_settings.get('filters', []),
                'max_stocks': pool_settings.get('max_stocks'),
                'sort_by': pool_settings.get('sort_by'),
                'ascending': pool_settings.get('ascending', False),
                'rebalance_period_months': pool_settings.get('rebalance_period_months', 1),
                'rebalance_schedule': pool_settings.get('rebalance_schedule', 'quarterly')
            }
            pool_configs.append(pool_config)
    
    return pool_configs


def _validate_materialize_pool_contract(
    raw_config: Dict[str, Any],
    parsed_pools: Optional[Dict[str, Dict[str, Any]]] = None,
) -> None:
    dynamic_pools = raw_config.get('dynamic_pools') if isinstance(raw_config, dict) else None
    if not isinstance(dynamic_pools, dict) or any(
        not isinstance(settings, dict) for settings in dynamic_pools.values()
    ):
        raise RuntimeError("--materialize-only requires exactly one enabled dynamic pool")

    enabled = [
        (name, settings)
        for name, settings in dynamic_pools.items()
        if isinstance(settings, dict) and settings.get('enabled', True)
    ]
    if len(enabled) != 1:
        raise RuntimeError("--materialize-only requires exactly one enabled dynamic pool")

    pool_name, settings = enabled[0]
    filters = settings.get('filters', [])
    if not isinstance(filters, list) or any(
        not isinstance(filter_config, dict)
        or not {'field', 'operator', 'value'}.issubset(filter_config)
        for filter_config in filters
    ):
        raise RuntimeError(
            "materialize-only pool filters must each define field/operator/value"
        )

    if parsed_pools is not None:
        parsed_filters = parsed_pools.get(pool_name, {}).get('filters', [])
        if set(parsed_pools) != {pool_name} or len(parsed_filters) != len(filters):
            raise RuntimeError("--materialize-only requires exactly one enabled dynamic pool: parsed filter count mismatch")


def _memory_info_mb() -> tuple[float, float]:
    """Return (total_ram_mb, available_ram_mb) without assuming psutil is installed."""
    try:
        import psutil
        vm = psutil.virtual_memory()
        return vm.total / (1024.0 * 1024.0), vm.available / (1024.0 * 1024.0)
    except Exception:
        pass
    try:
        page_sz = os.sysconf("SC_PAGE_SIZE")
        total, avail = os.sysconf("SC_PHYS_PAGES") * page_sz / 1048576.0, os.sysconf("SC_AVPHYS_PAGES") * page_sz / 1048576.0
        if total > 0 and avail > 0: return float(total), float(avail)
    except Exception:
        pass
    return 16384.0, 8192.0


def resolve_max_workers(config: Mapping[str, Any], *, default: Any = "auto") -> int:
    """Resolve process worker count from explicit int override or CPU/RAM adaptive budget."""
    raw = config.get("max_workers", default)
    if raw is None or (isinstance(raw, str) and raw.strip().lower() == "auto"):
        logical = max(1, int(os.cpu_count() or 1))
        try:
            import psutil
            physical = int(psutil.cpu_count(logical=False) or logical)
        except Exception:
            physical = logical
        total_mb, avail_mb = _memory_info_mb()
        cpu_cap = min(max(1, min(physical, max(1, logical - 1))), 4 if total_mb <= 16.5 * 1024.0 else 8)
        freq_5m = str(config.get("data_frequency", "daily")).strip().lower() in ("5m", "5min")
        per_worker_mb = float(config.get("worker_memory_budget_mb") or (2048.0 if freq_5m else 1536.0))
        headroom_mb = float(config.get("worker_ram_headroom_mb") or min(2048.0, total_mb * 0.25))
        ram_cap = max(1, int(max(0.0, avail_mb - headroom_mb) // max(256.0, per_worker_mb)))
        return max(1, min(cpu_cap, ram_cap))
    if isinstance(raw, (bool, np.bool_)) or not isinstance(raw, (int, np.integer)) or int(raw) <= 0:
        raise ValueError("max_workers must be a positive integer or 'auto'")
    return int(raw)


_WORKER_THREAD_VARS = (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS", "QUANT_DATA_STORE_THREADS",
    "NUMBA_NUM_THREADS",
)
_MAX_PRELOAD_WARMUP_DAYS = 1095


@contextmanager
def _worker_thread_env():
    """Temporarily set single-thread BLAS/OMP/DuckDB limits so spawned workers inherit them."""
    prev = {k: os.environ.get(k) for k in _WORKER_THREAD_VARS}
    for k in _WORKER_THREAD_VARS: os.environ[k] = "1"
    try: yield
    finally:
        for k, old in prev.items():
            if old is None: os.environ.pop(k, None)
            else: os.environ[k] = old


class _SchemeBOnlyWriter:
    """Lightweight worker-side writer for Scheme B only (never opens results DuckDB)."""
    using_duckdb = True

    def __init__(self, store_root: str | Path, *, write_owner: str | None = None) -> None:
        from utils.market_factor import MarketFactorValueStore
        self.factor_values_store = MarketFactorValueStore(store_root, write_owner=write_owner)

    def write_market_factor_values(self, factor: Any, factor_df: pd.DataFrame, factor_name: str):
        from utils.market_factor import save_factor_values
        return save_factor_values(factor, self.factor_values_store, factor_values=factor_df, factor_id=factor_name)


_WORKER_STATE: Dict[str, Any] = {}


def _cleanup_worker() -> None:
    for key in ("shared_context", "price_fetcher", "engine"):
        if (obj := _WORKER_STATE.pop(key, None)) is not None:
            with suppress(Exception): obj.close()
    _WORKER_STATE.clear()


def _init_worker(payload: Dict[str, Any]) -> None:
    for k in _WORKER_THREAD_VARS: os.environ[k] = "1"
    _cleanup_worker()
    cfg = dict(payload["config"])
    engine = connect_read_only(str(cfg["duckdb_path"]))
    with suppress(Exception): engine.execute("SET threads=1")
    kw = _fetcher_kwargs(cfg)
    shared_ctx = (
        BatchSharedDataContext.from_ipc(payload["ipc_manifest"], price_fetcher_factory=lambda: PriceFetcher(**kw))
        if payload.get("ipc_manifest") is not None
        else (BatchSharedDataContext.from_config(cfg, price_fetcher_factory=lambda: PriceFetcher(**kw)) if payload.get("batch_shared_data", True) is not False else None)
    )
    fwd = None
    if (fwd_ipc := payload.get("forward_returns_ipc")) is not None:
        from utils.batch_shared_data import _arrow_ipc_read, _clone_attr
        fwd = _arrow_ipc_read(Path(fwd_ipc[0]))
        fwd.attrs = _clone_attr(fwd_ipc[1])
    elif payload.get("forward_returns") is not None:
        fwd = payload["forward_returns"]
    _WORKER_STATE.update(
        mode=payload["mode"], config=cfg, pools=payload.get("pools") or {}, pool_configs=payload.get("pool_configs") or {},
        forward_returns=fwd, engine=engine, shared_context=shared_ctx,
        writer=_SchemeBOnlyWriter(payload["store_root"], write_owner=payload.get("write_owner")),
    )
    atexit.register(_cleanup_worker)


def _run_worker_task(task: Tuple[int, str, str, Optional[str]]) -> Dict[str, Any]:
    task_idx, factor_file, class_name, pool_name = task
    task_cfg = {k: v for k, v in _WORKER_STATE["config"].items() if k not in ("_causal_gate_reports", "_causal_gate_failure")}
    worker_evidence, result_out, shared_ctx, engine, writer = {}, {}, _WORKER_STATE.get("shared_context"), _WORKER_STATE["engine"], _WORKER_STATE["writer"]
    try:
        if _WORKER_STATE["mode"] == "dynamic":
            factor_cls = FactorLoader.load_factor_class_from_file(factor_file, class_name)[0]
            ok = analyze_factor_dynamic(
                factor_cls, _WORKER_STATE["pool_configs"][pool_name], task_cfg, engine, writer, None, _WORKER_STATE["pools"].get(pool_name),
                evidence=worker_evidence, shared_context=shared_ctx, persist_duckdb=False, result_out=result_out,
            )
            factor_name = f"{factor_cls.__name__}_{pool_name}"
        else:
            data_opts = {k: task_cfg[k] for k in ("duckdb_path", "parquet_dir", "data_config_path", "source_policy", "use_duckdb_cache", "duckdb_cache_size_mb") if task_cfg.get(k) is not None}
            factor = FactorLoader.load_factor_from_file(factor_file, engine, task_cfg["start_date"], task_cfg["end_date"], task_cfg["code_list"], task_cfg.get("cache_dir"), class_name=class_name, **data_opts)[0]
            ok = analyze_factor_static(
                factor, None, None, writer, None, task_cfg, _WORKER_STATE.get("forward_returns"),
                evidence=worker_evidence, shared_context=shared_ctx, persist_duckdb=False, result_out=result_out,
            )
            factor_name = class_name
    except Exception as exc:
        logger.error("Worker task %s (%s) failed: %s", task_idx, class_name, exc, exc_info=True)
        return {"task_idx": task_idx, "ok": False, "factor_name": class_name, "evidence": worker_evidence, "error": str(exc),
                "causal_gate_reports": task_cfg.get("_causal_gate_reports"), "causal_gate_failure": task_cfg.get("_causal_gate_failure")}
    return {"task_idx": task_idx, "ok": bool(ok), "factor_name": factor_name, "evidence": worker_evidence, "error": result_out.get("error"),
            **({"combined_results": result_out["combined_results"]} if "combined_results" in result_out else {}),
            **({"factor_values_binding": result_out["factor_values_binding"]} if "factor_values_binding" in result_out else {}),
            **({"factor_binding_source": result_out["factor_binding_source"]} if "factor_binding_source" in result_out else {}),
            "persist_monthly": bool(result_out.get("persist_monthly", not bool(task_cfg.get("mining_only")))),
            "causal_gate_reports": task_cfg.get("_causal_gate_reports"), "causal_gate_failure": task_cfg.get("_causal_gate_failure")}


def _safe_preload_start_dates(
    candidate_starts: List[Any],
    *,
    anchor_start: Any,
    end_date: Any,
    n_stocks: int,
    shared_context: BatchSharedDataContext,
    table_name: str,
    is_bar_feed: bool,
    planned_cols_override: Optional[List[str]] = None,
) -> List[str]:
    """Return sorted preload start dates bounded by max warmup span and shared memory budget."""
    budget_bytes = shared_context._panel_budget_bytes()
    if budget_bytes <= 0 or not end_date:
        return []
    try:
        end_ts = pd.Timestamp(end_date).normalize()
    except Exception:
        return []
    valid_ts: List[pd.Timestamp] = []
    for raw_start in candidate_starts:
        if not raw_start:
            continue
        try:
            ts = pd.Timestamp(raw_start).normalize()
        except Exception:
            continue
        if ts <= end_ts:
            valid_ts.append(ts)
    if not valid_ts:
        return []
    valid_ts = sorted(set(valid_ts))
    try:
        anchor_ts = pd.Timestamp(anchor_start).normalize() if anchor_start else valid_ts[-1]
    except Exception:
        anchor_ts = valid_ts[-1]
    if anchor_ts > end_ts:
        anchor_ts = valid_ts[-1]
    span_floor = anchor_ts - pd.Timedelta(days=_MAX_PRELOAD_WARMUP_DAYS)
    in_span = [ts for ts in valid_ts if ts >= span_floor]
    if not in_span:
        return []
    from utils.batch_shared_data import COMMON_DAILY_PRICE_FIELDS, _estimate_panel_bytes
    planned = planned_cols_override if planned_cols_override is not None else shared_context._planned_fields_for(table_name, is_bar_feed=is_bar_feed)
    if is_bar_feed:
        use_common = shared_context.preload_common_daily and shared_context.planned_factor_count > 1 and shared_context.max_panel_memory_mb >= 64.0
        est_cols = len(set(planned) | (set(COMMON_DAILY_PRICE_FIELDS) if use_common else {"close", "factor"}))
    else:
        est_cols = max(1, len(planned))
    return [ts.strftime("%Y-%m-%d") for ts in in_span if _estimate_panel_bytes(ts, end_ts, n_stocks, est_cols) <= budget_bytes]


def _resolve_dynamic_factor_start(
    cls: type,
    config: Dict[str, Any],
    engine: Any,
    sample_stocks: List[str],
    pit_cfg: Dict[str, Any],
    table: str,
) -> tuple[str, str]:
    """Instantiate a dynamic factor class lightly to observe post-__init__ start_date and frequency."""
    try:
        base_start = _factor_data_start_date(cls, config)
    except Exception:
        base_start = str(config.get("start_date", ""))
    default_freq = str(config.get("data_frequency", "daily")).lower()
    inst = None
    try:
        inst = cls(
            db_connection=engine,
            factor_name=f"_preload_probe_{cls.__name__}",
            start_date=base_start,
            end_date=config["end_date"],
            stock_pool=sample_stocks,
            use_dynamic_pool=False,
            fundamental_table=config.get("fundamental_table", "factor_data"),
            price_table=table,
            duckdb_path=(None if engine is not None else config.get("duckdb_path")),
            parquet_dir=(None if engine is not None else config.get("parquet_dir")),
            data_config_path=config.get("data_config_path"),
            source_policy=config.get("source_policy"),
            use_duckdb_cache=config.get("use_duckdb_cache", True),
            duckdb_cache_size_mb=config.get("duckdb_cache_size_mb", 2000),
            pit_enabled=pit_cfg.get("enabled", True),
            pit_factor_column=pit_cfg.get("factor_column", "factor"),
        )
        resolved_start = str(getattr(inst, "start_date", base_start) or base_start)
        resolved_freq = str(getattr(inst, "data_frequency", default_freq) or default_freq).lower()
        return resolved_start, resolved_freq
    except Exception:
        return base_start, default_freq
    finally:
        if inst is not None:
            _close_factor_duckdb_handles(inst, cls.__name__)


def _preload_probe_panels(
    probe: Any,
    shared_context: BatchSharedDataContext,
    *,
    price_table: str,
    mode: str,
    preload_price: bool = True,
    price_start_candidates: Optional[List[str]] = None,
    aux_candidate_starts: Optional[List[Any]] = None,
    anchor_start: Any = None,
    end_date: Any = None,
    n_stocks: Optional[int] = None,
) -> None:
    orig_start = getattr(probe, "start_date", None)
    eff_end = end_date or getattr(probe, "end_date", None)
    eff_stocks = n_stocks if n_stocks is not None else len(getattr(probe, "all_stocks", None) or ())
    eff_aux_starts = aux_candidate_starts if aux_candidate_starts is not None else ([orig_start] if orig_start else [])
    try:
        if preload_price:
            candidates = price_start_candidates or ([str(orig_start)] if orig_start else [])
            if len(candidates) > 3:
                candidates = [candidates[0], candidates[len(candidates) // 2], candidates[-1]]
            for idx, cand_start in enumerate(candidates):
                if not shared_context.preflight_preload_budget(
                    probe, price_table, start_date=cand_start, end_date=eff_end, cols=("close",), is_bar_feed=True,
                ):
                    continue
                probe.start_date = cand_start
                skips_before = shared_context.stats().get("panel_oversized_skips", 0)
                try:
                    probe._fetch_raw_data(["close"], table_name=price_table)
                except Exception as exc:
                    logger.warning("Preload %s daily panel skipped: %s", mode, exc)
                    break
                if shared_context.stats().get("panel_oversized_skips", 0) <= skips_before or idx == len(candidates) - 1:
                    break
        for aux_table in shared_context.planned_aux_tables(price_table=price_table):
            aux_cols = shared_context.available_aux_fields(probe, aux_table)
            if not aux_cols:
                continue
            safe_tbl = _safe_preload_start_dates(
                eff_aux_starts, anchor_start=anchor_start, end_date=eff_end, n_stocks=eff_stocks,
                shared_context=shared_context, table_name=aux_table, is_bar_feed=False, planned_cols_override=aux_cols,
            )
            if not safe_tbl:
                shared_context.mark_aux_oversized(probe, aux_table)
                continue
            aux_candidates = [safe_tbl[0], safe_tbl[len(safe_tbl) // 2], safe_tbl[-1]] if len(safe_tbl) > 3 else safe_tbl
            chosen_start = None
            for cand_start in dict.fromkeys(aux_candidates):
                if shared_context.preflight_preload_budget(
                    probe, aux_table, start_date=cand_start, end_date=eff_end, cols=aux_cols, is_bar_feed=False,
                ):
                    chosen_start = cand_start
                    break
            if chosen_start is None:
                shared_context.mark_aux_oversized(probe, aux_table)
                continue
            probe.start_date = chosen_start
            try:
                probe._fetch_raw_data(aux_cols, table_name=aux_table)
            except Exception as exc:
                logger.warning("Preload %s aux panel (%s) skipped: %s", mode, aux_table, exc)
    finally:
        if orig_start is not None:
            probe.start_date = orig_start


def _preload_shared_context_for_batch(
    mode: str, config: Dict[str, Any], engine: Any, price_fetcher: Any, shared_context: Optional[BatchSharedDataContext], *,
    factors: Optional[List[Any]] = None, factor_classes: Optional[List[type]] = None,
    pool_configs: Optional[List[Dict[str, Any]]] = None, precalculated_pools: Optional[Dict[str, Dict[str, List[str]]]] = None, runner: Any = None,
) -> None:
    """Populate shared panels (and dynamic pricing/returns) once in parent before spawning workers."""
    if shared_context is None: return
    table = config.get("price_table", "price_data")
    if mode == "static" and factors:
        daily_factors = [f for f in factors if str(getattr(f, "data_frequency", "daily")).lower() in ("daily", "1d")]
        aux_tables = shared_context.planned_aux_tables(price_table=table)
        if daily_factors or aux_tables:
            ref = daily_factors[0] if daily_factors else factors[0]
            n_stocks = len(getattr(ref, "all_stocks", None) or config.get("code_list") or ())
            end_d = config.get("end_date") or getattr(ref, "end_date", None)
            safe_daily = _safe_preload_start_dates(
                [getattr(f, "start_date", None) for f in daily_factors],
                anchor_start=config.get("start_date"), end_date=end_d, n_stocks=n_stocks,
                shared_context=shared_context, table_name=table, is_bar_feed=True,
            ) if daily_factors else []
            if safe_daily or aux_tables:
                target_start = safe_daily[0] if safe_daily else str(getattr(ref, "start_date", config.get("start_date", "")))
                matching = [f for f in (daily_factors or factors) if str(getattr(f, "start_date", "")) == target_start]
                probe = max(matching, key=lambda f: bool(getattr(f, "pit_enabled", False))) if matching else ref
                probe._batch_shared_data = shared_context
                _preload_probe_panels(
                    probe, shared_context, price_table=table, mode="static",
                    preload_price=bool(safe_daily), price_start_candidates=safe_daily,
                    aux_candidate_starts=[getattr(f, "start_date", None) for f in factors],
                    anchor_start=config.get("start_date"), end_date=end_d, n_stocks=n_stocks,
                )
        for f in factors: _close_factor_duckdb_handles(f, type(f).__name__)
    elif mode == "dynamic" and factor_classes and precalculated_pools:
        all_pool_stocks = sorted({c for pool in precalculated_pools.values() if pool for codes in pool.values() for c in codes})
        if not all_pool_stocks: return
        is_daily = str(config.get("data_frequency", "daily")).lower() in ("daily", "1d")
        aux_tables = shared_context.planned_aux_tables(price_table=table)
        if is_daily or aux_tables:
            from utils.factor_base import FactorBase
            pit_cfg = load_pit_config(config)
            resolved_info = [_resolve_dynamic_factor_start(cls, config, engine, all_pool_stocks[:1], pit_cfg, table) for cls in factor_classes]
            daily_starts = [s for s, freq in resolved_info if freq in ("daily", "1d")]
            all_starts = [s for s, _ in resolved_info]
            safe_daily = _safe_preload_start_dates(
                daily_starts, anchor_start=config.get("start_date"), end_date=config.get("end_date"),
                n_stocks=len(all_pool_stocks), shared_context=shared_context, table_name=table, is_bar_feed=True,
            ) if (is_daily and daily_starts) else []
            if safe_daily or aux_tables:
                try:
                    probe = FactorBase(
                        db_connection=engine, factor_name="_batch_preload",
                        start_date=(safe_daily[0] if safe_daily else str(config["start_date"])),
                        end_date=config["end_date"], stock_pool=all_pool_stocks, use_dynamic_pool=False,
                        fundamental_table=config.get("fundamental_table", "factor_data"), price_table=table,
                        duckdb_path=config.get("duckdb_path"), parquet_dir=config.get("parquet_dir"),
                        data_config_path=config.get("data_config_path"), source_policy=config.get("source_policy"),
                        use_duckdb_cache=config.get("use_duckdb_cache", True), duckdb_cache_size_mb=config.get("duckdb_cache_size_mb", 2000),
                        pit_enabled=pit_cfg.get("enabled", True), pit_factor_column=pit_cfg.get("factor_column", "factor"),
                    )
                    probe._batch_shared_data = shared_context
                    try:
                        _preload_probe_panels(
                            probe, shared_context, price_table=table, mode="dynamic",
                            preload_price=bool(safe_daily), price_start_candidates=safe_daily,
                            aux_candidate_starts=all_starts, anchor_start=config.get("start_date"),
                            end_date=config.get("end_date"), n_stocks=len(all_pool_stocks),
                        )
                    finally:
                        _close_factor_duckdb_handles(probe, "_batch_preload")
                except Exception as exc:
                    logger.warning("Preload dynamic panel setup skipped: %s", exc)
        if not config.get("materialize_only") and not config.get("mining_only"):
            try:
                eval_periods, _, eval_lag = _resolve_eval_params(config, runner)
                _, pricing = _fetch_batch_pricing(config, all_pool_stocks, config["start_date"], config["end_date"], _required_future_sessions(eval_periods, eval_lag), price_fetcher=price_fetcher, shared_context=shared_context)
                if shared_context.use_batch_shared_returns and pool_configs:
                    active_pools = [p_cfg for p_cfg in pool_configs if precalculated_pools.get(p_cfg["name"]) is not None]
                    if active_pools:
                        _resolve_batch_forward_returns(
                            config, pricing, all_pool_stocks, config["start_date"], config["end_date"],
                            eval_periods, eval_lag, pool_name="__batch_union__",
                            source_signature=_pool_snapshot_fingerprint(config, active_pools),
                            shared_context=shared_context,
                        )
            except Exception as exc:
                logger.warning("Preload dynamic pricing/returns skipped: %s", exc)


def _execute_batch_tasks(
    *, mode: str, tasks: List[Dict[str, Any]], config: Dict[str, Any], resolved_workers: int,
    shared_context: Optional[BatchSharedDataContext], engine: Any, price_fetcher: Any, writer: ResultWriter,
    monthly_writer: Optional[Any], execution: Dict[str, Any], factor_classes: Optional[List[type]] = None,
    factors: Optional[List[Any]] = None, pool_configs: Optional[List[Dict[str, Any]]] = None,
    precalculated_pools: Optional[Dict[str, Any]] = None, forward_returns: Optional[pd.DataFrame] = None, runner: Any = None,
) -> int:
    """Execute batch tasks in-process (workers=1) or via spawn ProcessPoolExecutor with single-writer DuckDB."""
    success_count = 0
    if resolved_workers <= 1 or len(tasks) <= 1:
        for task in tasks:
            try:
                if task["in_process"](): task["succeeded"](); success_count += 1
                else: execution["errors"].append({"item": task["label"], "error": "analysis returned False; see worker log"})
            except Exception as exc:
                logger.error("组合/因子 %s 分析失败: %s", task["label"], exc, exc_info=True)
                execution["errors"].append({"item": task["label"], "error": str(exc)})
        return success_count

    _preload_shared_context_for_batch(mode, config, engine, price_fetcher, shared_context, factors=factors, factor_classes=factor_classes, pool_configs=pool_configs, precalculated_pools=precalculated_pools, runner=runner)
    worker_cfg = {k: v for k, v in config.items() if k not in ("_causal_gate_reports", "_causal_gate_failure", "_factor_values_bindings", "_factor_binding_sources")}
    if mode == "dynamic" and factor_classes and config.get("factor_history_start_date"):
        resolved_starts = {}
        for cls in factor_classes:
            try: resolved_starts[cls.__name__] = _factor_data_start_date(cls, config)
            except Exception: pass
        if resolved_starts: worker_cfg["_resolved_factor_start_dates"] = resolved_starts
    if runner is not None:
        worker_cfg.update(use_legacy_alphalens=True, ic_periods=list(runner.periods), n_quantiles=int(runner.n_quantiles), execution_lag=int(runner.execution_lag))
    task_by_idx = {t["idx"]: t for t in tasks}

    def _consume(task: Dict[str, Any], res: Dict[str, Any]) -> None:
        nonlocal success_count
        if res.get("causal_gate_reports"): config.setdefault("_causal_gate_reports", []).extend(res["causal_gate_reports"])
        if res.get("causal_gate_failure") is not None: config.setdefault("_causal_gate_failure", res["causal_gate_failure"])
        if res.get("evidence") and task["item"]: task["item"]["evidence"].update(res["evidence"])
        if not res.get("ok"):
            execution["errors"].append({"item": task["label"], "error": res.get("error") or "analysis returned False; see worker log"}); return
        if "combined_results" in res:
            persist_monthly = bool(res.get("persist_monthly", True)) and not bool(config.get("mining_only"))
            try: _persist_duckdb_metrics(factor_name=res["factor_name"], combined_results=res["combined_results"], writer=writer, monthly_writer=(monthly_writer if persist_monthly else None))
            except Exception as exc:
                logger.error("DuckDB write failed for %s: %s", task["label"], exc, exc_info=True)
                execution["errors"].append({"item": task["label"], "error": str(exc)}); return
        if res.get("factor_values_binding") is not None:
            fb = res["factor_values_binding"]
            config.setdefault("_factor_values_bindings", []).append(fb)
            if res.get("factor_binding_source"):
                config.setdefault("_factor_binding_sources", {})[fb["factor_id"]] = res["factor_binding_source"]
        task["succeeded"](); success_count += 1

    mp_ctx = mp.get_context("spawn")
    with tempfile.TemporaryDirectory(prefix="nere_batch_ipc_") as ipc_dir, _worker_thread_env():
        from utils.batch_shared_data import _arrow_ipc_write, _clone_attr
        need_fwd_ipc = forward_returns is not None and not (shared_context is not None and shared_context.use_batch_shared_returns and shared_context._forward_returns_cache)
        fwd_ipc_meta = None
        if need_fwd_ipc:
            fwd_ipc_path = Path(ipc_dir) / "precomputed_fwd.arrow"
            _arrow_ipc_write(forward_returns, fwd_ipc_path, preserve_index=True)
            fwd_ipc_meta = (str(fwd_ipc_path), _clone_attr(dict(getattr(forward_returns, "attrs", {}) or {})))
        batch_write_owner = f"batch-{uuid4().hex}"
        init_payload = {
            "mode": mode, "config": worker_cfg, "pools": precalculated_pools,
            "pool_configs": {pc["name"]: pc for pc in (pool_configs or ())},
            "ipc_manifest": (shared_context.export_to_ipc(ipc_dir) if shared_context is not None else None),
            "store_root": str(writer.factor_values_store.root),
            "write_owner": batch_write_owner,
            "forward_returns": None,
            "forward_returns_ipc": fwd_ipc_meta,
            "batch_shared_data": config.get("batch_shared_data", True),
        }
        broken_tasks: List[Dict[str, Any]] = []
        pending_tasks: List[Dict[str, Any]] = []
        futures: Dict[Any, Dict[str, Any]] = {}
        with concurrent.futures.ProcessPoolExecutor(max_workers=min(resolved_workers, len(tasks)), mp_context=mp_ctx, initializer=_init_worker, initargs=(init_payload,)) as executor:
            for pos, t in enumerate(tasks):
                try:
                    fut = executor.submit(_run_worker_task, (t["idx"], t["factor_file"], t["class_name"], t["pool_name"]))
                    futures[fut] = t
                except (concurrent.futures.process.BrokenProcessPool, EOFError, OSError) as exc:
                    logger.error("Worker pool interrupted during dispatch on %s: %s", t["label"], exc)
                    pending_tasks.extend(tasks[pos:])
                    break
            for future in concurrent.futures.as_completed(futures):
                task = futures[future]
                try:
                    res = future.result(); _consume(task_by_idx[res["task_idx"]], res)
                except (concurrent.futures.process.BrokenProcessPool, EOFError, OSError) as exc:
                    logger.error("Worker pool interrupted on %s: %s", task["label"], exc); broken_tasks.append(task)
                except Exception as exc:
                    logger.error("Task %s failed: %s", task["label"], exc, exc_info=True); execution["errors"].append({"item": task["label"], "error": str(exc)})
        retry_tasks = list({t["idx"]: t for t in (*broken_tasks, *pending_tasks)}.values())
        recover_store = getattr(getattr(writer, "factor_values_store", None), "recover_uncommitted", None)
        if retry_tasks and callable(recover_store):
            recover_store(write_owner=batch_write_owner)
        if retry_tasks:
            for t in retry_tasks:
                try:
                    with concurrent.futures.ProcessPoolExecutor(max_workers=1, mp_context=mp_ctx, initializer=_init_worker, initargs=(init_payload,)) as iso_exec:
                        _consume(t, iso_exec.submit(_run_worker_task, (t["idx"], t["factor_file"], t["class_name"], t["pool_name"])).result())
                except Exception as exc:
                    logger.error("Isolated retry failed for %s: %s", t["label"], exc)
                    execution["errors"].append({"item": t["label"], "error": f"worker process terminated unexpectedly: {exc}"})
            if callable(recover_store):
                recover_store(write_owner=batch_write_owner)
    return success_count


def _make_analysis_reporters(metrics: Optional[Dict[str, Any]], mode: str):
    if metrics is not None:
        metrics["analysis_items"] = []

    def report_item(cls: type, pool: str | None) -> dict:
        if metrics is None:
            return {}
        item = {
            "factor_name": cls.__name__,
            "factor_source": str(Path(inspect.getfile(cls)).resolve()),
            "pool": pool,
            "mode": mode,
            "status": "failed",
        }
        metrics["analysis_items"].append(item)
        return {"evidence": item}

    def succeeded(item: dict) -> None:
        if item:
            item["evidence"]["status"] = "succeeded"

    return report_item, succeeded


def _validate_main_run_config(
    config: Dict[str, Any],
    *,
    materialize_only: bool,
    mining_only: bool,
) -> None:
    if mining_only:
        if str(pd.Timestamp(config['end_date']).date()) > '2023-12-31':
            raise RuntimeError("mining-only cannot access post-2023 data")
        config['results_export_parquet'] = False
        if not config.get('factor_file'):
            raise RuntimeError("mining-only requires an existing factor_file")
        enabled_pools = [
            settings
            for settings in (config.get('dynamic_pools') or {}).values()
            if isinstance(settings, dict) and settings.get('enabled', True)
        ]
        if len(enabled_pools) != 1:
            raise RuntimeError("mining-only requires exactly one enabled dynamic pool")
    if materialize_only:
        factor_file = config.get('factor_file')
        if not factor_file or not os.path.isfile(factor_file):
            raise RuntimeError("materialize-only requires an existing factor_file")
        dynamic_pools = config.get('dynamic_pools')
        if not isinstance(dynamic_pools, dict) or any(
            not isinstance(settings, dict) for settings in dynamic_pools.values()
        ):
            raise RuntimeError("materialize-only requires exactly one enabled dynamic pool")
        enabled_pools = [
            settings
            for settings in dynamic_pools.values()
            if settings.get('enabled', True)
        ]
        if len(enabled_pools) != 1:
            raise RuntimeError("materialize-only requires exactly one enabled dynamic pool")

    backend = str(config.get('db_backend', 'auto') or 'auto').lower()
    if backend == 'sqlite':
        raise ValueError("SQLite backend is no longer supported; configure duckdb_path")
    if backend not in {'auto', 'duckdb'}:
        raise ValueError("db_backend must be 'duckdb' or 'auto'")
    if not config.get('duckdb_path'):
        raise ValueError("duckdb_path is required for factor analysis")
    config['db_backend'] = 'duckdb'
    results_backend = str(config.get('results_db_backend', 'auto') or 'auto').lower()
    if results_backend == 'sqlite':
        raise ValueError("SQLite results backend is no longer supported; configure results_duckdb_path")
    if results_backend not in {'auto', 'duckdb'}:
        raise ValueError("results_db_backend must be 'duckdb' or 'auto'")
    if not config.get('results_duckdb_path'):
        raise ValueError("results_duckdb_path is required for analysis results")
    config['results_db_backend'] = 'duckdb'


def _initialize_main_resources(
    config: Dict[str, Any],
    *,
    materialize_only: bool,
    mining_only: bool,
    _resources: Optional[Dict[str, Any]],
) -> tuple[Any, Any, Any, ResultWriter, Optional[Any]]:
    # 等待数据库可用（其他进程占用时自动重试）
    wait_for_db_connection(
        duckdb_path=config.get('duckdb_path'),
    )
    from utils.data_store import _authorize_store_access, _capture_staging_path, _is_remote_strict, binding_contract, output_context

    results_lock_path = (
        binding_contract().get('output_db', config.get('results_duckdb_path'))
        if output_context()
        else config.get('results_duckdb_path')
    )
    if (staging := _capture_staging_path()) is not None:
        if _is_remote_strict() and results_lock_path:
            _authorize_store_access(results_lock_path, allow_staging=True, role_hint="output")
        results_lock_path = str(staging)
    if results_lock_path:
        wait_for_result_db_write_slot(results_lock_path)

    engine = connect_read_only(str(config['duckdb_path']))
    if _resources is not None:
        _resources['engine'] = engine

    # PIT 动态复权已移至 FactorBase 中统一处理，PriceFetcher 读取并应用 factor 复权价格 (close * factor)
    price_fetcher = None
    runner = None
    periods, _, execution_lag = _resolve_eval_params(config)
    if not materialize_only:
        price_fetcher = PriceFetcher(
            duckdb_path=config['duckdb_path'],
            price_table=config['price_table'],
            parquet_dir=config.get('parquet_dir'),
            data_config_path=config.get('data_config_path'),
        )
        if _resources is not None:
            _resources['price_fetcher'] = price_fetcher
        if _use_legacy_alphalens_adapter(config):
            runner = AlphalensRunner(
                n_quantiles=config['n_quantiles'],
                periods=periods,
                execution_lag=execution_lag,
            )
    writer = ResultWriter(
        str(config['results_duckdb_path']),
        config.get('results_output_table', config.get('output_table', 'factor_analysis_results')),
        db_backend='duckdb',
        duckdb_path=config.get('results_duckdb_path'),
        parquet_dir=config.get('results_parquet_dir'),
        export_parquet=config.get('results_export_parquet', True),
        factor_values_store=config.get('factor_values_store'),
    )
    monthly_writer = None
    if materialize_only and not writer.using_duckdb:
        raise RuntimeError("materialize-only requires an active DuckDB results backend")
    if MONTHLY_WRITER_AVAILABLE and not materialize_only and not mining_only:
        monthly_writer = MonthlyPoolResultWriter(
            str(config['results_duckdb_path']),
            config.get('results_monthly_output_table', config.get('monthly_output_table', 'monthly_pool_results')),
            db_backend='duckdb',
            duckdb_path=config.get('results_duckdb_path'),
            parquet_dir=config.get('results_parquet_dir'),
        )
        if writer.using_duckdb != monthly_writer.using_duckdb:
            raise RuntimeError(
                "Result writer and monthly writer initialized with different backends; "
                "shared result persistence requires a single backend."
            )
    return engine, price_fetcher, runner, writer, monthly_writer


def _precalculate_dynamic_pools(
    config: Dict[str, Any],
    pool_configs: List[Dict[str, Any]],
) -> Dict[str, Any]:
    logger.info("开始预计算动态股票池...")
    precalculated_pools = _load_pool_snapshot(config, pool_configs) or {}

    dsp_manager = None
    if any(pool['name'] not in precalculated_pools for pool in pool_configs):
        dsp_manager = DynamicStockPoolManager(
            None,
            fundamental_table=config.get('fundamental_table', 'factor_data'),
            price_table=config.get('price_table', 'price_data'),
            db_backend=config.get('db_backend', 'auto'),
            duckdb_path=config.get('duckdb_path'),
            parquet_dir=config.get('parquet_dir'),
            data_config_path=config.get('data_config_path'),
            source_policy=config.get('source_policy'),
            use_duckdb_cache=config.get('use_duckdb_cache', True),
            duckdb_cache_size_mb=config.get('duckdb_cache_size_mb', 2000),
        )

    for pool_config in pool_configs:
        pool_name = pool_config['name']
        logger.info(f"正在计算股票池: {pool_name}")
        if pool_name in precalculated_pools:
            logger.info("股票池 %s 已从快照加载", pool_name)
            continue

        try:
            filters = _extract_pool_stock_filters(pool_config)
            monthly_stock_pools = dsp_manager.get_stock_pools_for_period(
                config['start_date'],
                config['end_date'],
                filters,
                pool_config.get('max_stocks'),
                pool_config.get('sort_by'),
                pool_config.get('ascending', False),
                rebalance_period_months=pool_config.get('rebalance_period_months', 1),
                rebalance_schedule=pool_config.get('rebalance_schedule', 'quarterly'),
            )
            precalculated_pools[pool_name] = monthly_stock_pools

            total_periods = len(monthly_stock_pools)
            stock_counts = [len(stocks) for stocks in monthly_stock_pools.values()]
            avg_stocks = sum(stock_counts) / len(stock_counts) if stock_counts else 0
            logger.info(f"股票池 {pool_name} 计算完成: {total_periods} 个期间, 平均 {avg_stocks:.1f} 只股票")

            sorted_dates = sorted(monthly_stock_pools.keys())
            logger.info("详细选中日期及股票数量:")
            for date_str in sorted_dates:
                count = len(monthly_stock_pools[date_str])
                logger.info(f"  日期: {date_str}, 股票数: {count}")

        except Exception as e:
            logger.error(f"计算股票池 {pool_name} 失败: {e}", exc_info=True)
            precalculated_pools[pool_name] = None

    _close_factor_duckdb_handles(dsp_manager, "precomputed pools")
    _save_pool_snapshot(config, pool_configs, precalculated_pools)
    return precalculated_pools


def _build_dynamic_batch_tasks(
    factor_classes: List[type],
    pool_configs: List[Dict[str, Any]],
    precalculated_pools: Dict[str, Any],
    config: Dict[str, Any],
    engine: Any,
    writer: ResultWriter,
    monthly_writer: Optional[Any],
    shared_context: Optional[BatchSharedDataContext],
    execution: Dict[str, Any],
    report_item: Any,
    succeeded: Any,
) -> tuple[List[type], int, List[Dict[str, Any]]]:
    def _factor_sort_key(f_cls: type) -> tuple[str, int]:
        try: start_s = _factor_data_start_date(f_cls, config)
        except Exception: start_s = str(config.get('start_date', ''))
        try: field_count = len(resolve_factor_contract(f_cls).required_fields or ())
        except Exception: field_count = 0
        return (start_s, -field_count)

    ordered_factor_classes = sorted(factor_classes, key=_factor_sort_key)
    resolved_workers = resolve_max_workers(config)
    dyn_tasks: List[Dict[str, Any]] = []
    for factor_class in ordered_factor_classes:
        f_file = str(Path(inspect.getfile(factor_class)).resolve())
        for pool_config in pool_configs:
            pool_name = pool_config['name']
            monthly_stock_pools = precalculated_pools.get(pool_name)
            item = report_item(factor_class, pool_name)
            if monthly_stock_pools is None:
                logger.warning(f"跳过组合 {factor_class.__name__}_{pool_name} 因为股票池计算失败")
                execution['errors'].append({'item': f'{factor_class.__name__}_{pool_name}', 'error': 'stock pool calculation failed'})
                continue
            dyn_tasks.append({
                "idx": len(dyn_tasks),
                "label": f"{factor_class.__name__}_{pool_name}",
                "item": item,
                "succeeded": (lambda it=item: succeeded(it)),
                "factor_file": f_file,
                "class_name": factor_class.__name__,
                "pool_name": pool_name,
                "in_process": (
                    lambda fc=factor_class, pc=pool_config, msp=monthly_stock_pools, it=item: analyze_factor_dynamic(
                        fc, pc, config, engine, writer, monthly_writer, msp, shared_context=shared_context, **it,
                    )
                ),
            })
    return ordered_factor_classes, resolved_workers, dyn_tasks


def _run_dynamic_pool_mode(
    config: Dict[str, Any],
    engine: Any,
    price_fetcher: Any,
    runner: Any,
    writer: ResultWriter,
    monthly_writer: Optional[Any],
    materialize_only: bool,
    execution: Dict[str, Any],
    report_item: Any,
    succeeded: Any,
    _resources: Optional[Dict[str, Any]],
) -> None:
    logger.info("使用动态股票池模式")
    pool_configs = parse_dynamic_pool_config(config)
    if not pool_configs:
        if materialize_only:
            raise RuntimeError("materialize-only requires at least one enabled dynamic pool")
        raise RuntimeError("no enabled dynamic pools")
    logger.info(f"找到 {len(pool_configs)} 个动态股票池配置")

    if config.get('factor_file'):
        factor_classes = FactorLoader.load_factor_class_from_file(config['factor_file'], config.get('factor_class'))
    else:
        factor_classes = FactorLoader.load_factor_classes(config['factor_dir'])
    if materialize_only and len(factor_classes) != 1:
        raise RuntimeError("materialize-only requires exactly one factor class")
    logger.info(f"加载了 {len(factor_classes)} 个因子类")
    if not factor_classes:
        raise RuntimeError("no factor classes loaded")

    shared_context = _init_batch_context(config, factor_classes, price_fetcher, _resources)
    total_combinations = len(factor_classes) * len(pool_configs)
    execution['expected'] = total_combinations

    precalculated_pools = _precalculate_dynamic_pools(config, pool_configs)
    ordered_factor_classes, resolved_workers, dyn_tasks = _build_dynamic_batch_tasks(
        factor_classes, pool_configs, precalculated_pools, config, engine,
        writer, monthly_writer, shared_context, execution, report_item, succeeded,
    )
    success_count = _execute_batch_tasks(
        mode="dynamic", tasks=dyn_tasks, config=config, resolved_workers=resolved_workers,
        shared_context=shared_context, engine=engine, price_fetcher=price_fetcher,
        writer=writer, monthly_writer=monthly_writer, execution=execution,
        factor_classes=ordered_factor_classes, pool_configs=pool_configs,
        precalculated_pools=precalculated_pools, runner=runner,
    )

    logger.info(f"动态股票池分析完成。{success_count} / {total_combinations} 个组合成功分析")
    execution.update(completed=success_count, failed=total_combinations - success_count)
    if success_count != total_combinations:
        raise RuntimeError(
            f"analysis failed for {total_combinations - success_count} combination(s)"
        )


def _load_static_factors(
    config: Dict[str, Any],
    engine: Any,
    execution: Dict[str, Any],
    report_item: Any,
) -> tuple[List[type], List[Any], Dict[int, dict]]:
    data_options = {key: config[key] for key in (
        'duckdb_path', 'parquet_dir', 'data_config_path', 'source_policy',
        'use_duckdb_cache', 'duckdb_cache_size_mb',
    ) if config.get(key) is not None}
    if config.get('factor_file'):
        static_classes = FactorLoader.load_factor_class_from_file(config['factor_file'], config.get('factor_class'))
        batch_load = lambda: FactorLoader.load_factor_from_file(
            config['factor_file'], engine, config['start_date'], config['end_date'], config['code_list'],
            config.get('cache_dir'), config.get('factor_class'), **data_options,
        )
    else:
        static_classes = FactorLoader.load_factor_classes(config['factor_dir'])
        batch_load = lambda: FactorLoader.load_all_factors(
            config['factor_dir'], engine, config['start_date'], config['end_date'], config['code_list'],
            config.get('cache_dir'), **data_options,
        )
    if not static_classes:
        raise RuntimeError("no factors loaded")
    execution['expected'] = len(static_classes)
    factors, factor_items = [], {}
    try:
        factors = batch_load()
        for factor_obj in factors:
            factor_items[id(factor_obj)] = report_item(type(factor_obj), None)
    except RuntimeError:
        for cls in static_classes:
            item = report_item(cls, None)
            try:
                factor_obj = FactorLoader.load_factor_from_file(
                    inspect.getfile(cls), engine, config['start_date'], config['end_date'], config['code_list'],
                    config.get('cache_dir'), class_name=cls.__name__, **data_options,
                )[0]
                factors.append(factor_obj); factor_items[id(factor_obj)] = item
            except Exception as exc:
                logger.error("Failed to instantiate factor %s: %s", cls.__name__, exc, exc_info=True)
                execution['errors'].append({'item': cls.__name__, 'error': str(exc)})
    logger.info(f"Loaded {len(factors)} / {len(static_classes)} factors")
    return static_classes, factors, factor_items


def _precompute_static_forward_returns(
    config: Dict[str, Any],
    factors: List[Any],
    price_fetcher: Any,
    runner: Any,
    shared_context: Optional[BatchSharedDataContext],
) -> Optional[pd.DataFrame]:
    # use_precomputed_returns 仅控制磁盘缓存，批内内存共享默认启用
    forward_returns = None
    if factors and (config.get('use_precomputed_returns', True) or (shared_context is not None and shared_context.use_batch_shared_returns)):
        logger.info("🚀 性能优化：开始预计算前瞻收益率...")
        try:
            start_date, end_date, code_list = config['start_date'], config['end_date'], config['code_list']
            eval_periods, _, eval_lag = _resolve_eval_params(config, runner)
            _, pricing = _fetch_batch_pricing(
                config, code_list, start_date, end_date, _required_future_sessions(eval_periods, eval_lag),
                price_fetcher=price_fetcher, shared_context=shared_context,
            )
            logger.info("Price data fetched for forward returns calculation")
            forward_returns = _resolve_batch_forward_returns(
                config, pricing, code_list, start_date, end_date, eval_periods, eval_lag,
                default_cache_dir='./cache', shared_context=shared_context,
            )
            logger.info(f"✅ 前瞻收益率预计算完成！形状: {forward_returns.shape}")
            logger.info(f"包含期间: {list(forward_returns.columns)}")
        except Exception as e:
            logger.warning(f"前瞻收益率预计算失败，将使用传统方式: {e}")
            forward_returns = None
    return forward_returns


def _run_static_pool_mode(
    config: Dict[str, Any],
    engine: Any,
    price_fetcher: Any,
    runner: Any,
    writer: ResultWriter,
    monthly_writer: Optional[Any],
    execution: Dict[str, Any],
    report_item: Any,
    succeeded: Any,
    _resources: Optional[Dict[str, Any]],
) -> None:
    logger.info("使用静态股票池模式")
    static_classes, factors, factor_items = _load_static_factors(config, engine, execution, report_item)

    shared_context = _init_batch_context(config, factors, price_fetcher, _resources)
    if shared_context is not None:
        for factor in factors:
            factor._batch_shared_data = shared_context

    forward_returns = _precompute_static_forward_returns(config, factors, price_fetcher, runner, shared_context)

    resolved_workers = resolve_max_workers(config)
    static_tasks: List[Dict[str, Any]] = []
    for idx, factor in enumerate(factors):
        cls = type(factor)
        item = factor_items[id(factor)]
        static_tasks.append({
            "idx": idx,
            "label": cls.__name__,
            "item": item,
            "succeeded": (lambda it=item: succeeded(it)),
            "factor_file": str(Path(inspect.getfile(cls)).resolve()),
            "class_name": cls.__name__,
            "pool_name": None,
            "in_process": (
                lambda f=factor, it=item: analyze_factor_static(
                    f, price_fetcher, runner, writer, monthly_writer,
                    config, forward_returns, shared_context=shared_context, **it,
                )
            ),
        })
    success_count = _execute_batch_tasks(
        mode="static", tasks=static_tasks, config=config, resolved_workers=resolved_workers,
        shared_context=shared_context, engine=engine, price_fetcher=price_fetcher,
        writer=writer, monthly_writer=monthly_writer, execution=execution,
        factors=factors, forward_returns=forward_returns, runner=runner,
    ) if static_tasks else 0

    logger.info(f"静态股票池分析完成。{success_count} / {len(static_classes)} 个因子成功分析")
    execution.update(completed=success_count, failed=len(static_classes) - success_count)
    if success_count != len(static_classes):
        raise RuntimeError(f"analysis failed for {len(static_classes) - success_count} factor(s)")
    if forward_returns is not None:
        logger.info("🎯 性能优化生效：使用了预计算的前瞻收益率")


def _main_impl(config: Dict, *, execution=None, metrics=None, _resources: Optional[Dict[str, Any]] = None):
    """
    主程序入口，支持静态和动态股票池分析

    Args:
        config: 配置字典
    """
    logger.info("Starting factor analysis program...")
    if execution is None:
        execution = {}
    execution.update(expected=0, completed=0, failed=0, errors=[])
    if config.get('factor_class') is not None and not config.get('factor_file'):
        raise ValueError("factor_class requires an explicit factor_file")
    materialize_only = bool(config.get('materialize_only'))
    mining_only = bool(config.get('mining_only'))
    mode = "materialize_only" if materialize_only else "mining_only" if mining_only else "evaluation"
    report_item, succeeded = _make_analysis_reporters(metrics, mode)

    _validate_main_run_config(config, materialize_only=materialize_only, mining_only=mining_only)
    engine, price_fetcher, runner, writer, monthly_writer = _initialize_main_resources(
        config, materialize_only=materialize_only, mining_only=mining_only, _resources=_resources,
    )

    use_dynamic_pools = config.get('use_dynamic_pools', False) and DYNAMIC_POOL_AVAILABLE
    if config.get('use_dynamic_pools') and not DYNAMIC_POOL_AVAILABLE:
        raise RuntimeError("dynamic stock pool support is unavailable")
    if materialize_only and not use_dynamic_pools:
        raise RuntimeError("materialize-only requires dynamic stock pools")

    if use_dynamic_pools:
        _run_dynamic_pool_mode(
            config, engine, price_fetcher, runner, writer, monthly_writer,
            materialize_only, execution, report_item, succeeded, _resources,
        )
    else:
        _run_static_pool_mode(
            config, engine, price_fetcher, runner, writer, monthly_writer,
            execution, report_item, succeeded, _resources,
        )

def main(config: Dict, *, execution=None, metrics=None):
    """主程序入口，支持静态和动态股票池分析，并在结束时释放批内共享上下文。"""
    resources: Dict[str, Any] = {}
    try:
        return _main_impl(config, execution=execution, metrics=metrics, _resources=resources)
    finally:
        if (shared_ctx := resources.get("shared_context")) is not None:
            logger.info("Batch shared data stats: %s", shared_ctx.stats())
            shared_ctx.close()
        for key in ("price_fetcher", "engine"):
            if (handle := resources.get(key)) is not None and hasattr(handle, "close"):
                with suppress(Exception): handle.close()

def cli_main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description='Enhanced Factor Analysis Program with Dynamic Stock Pool Support')
    parser.add_argument('--config', type=str, help='Path to config file (JSON format for dynamic pools)')
    parser.add_argument('--factor', type=str, default=None,
                        help='Path to a specific factor .py file to analyze (skips full directory scan)')
    parser.add_argument('--use-dynamic', action='store_true', help='Force use dynamic stock pools')
    parser.add_argument(
        '--materialize-only',
        action='store_true',
        help='Append dynamic-pool factor values to Scheme B for the configured date range only',
    )
    parser.add_argument(
        '--mining-only',
        action='store_true',
        help='Persist factor values and daily IC required by the IS mining gate only',
    )
    parser.add_argument(
        '--use-legacy-alphalens',
        action='store_true',
        help='Opt into the legacy AlphalensRunner compatibility adapter instead of direct EvaluationEngine',
    )
    parser.add_argument('--pools', type=str, nargs='+', help='Specific pool names to analyze (for dynamic mode)')

    parser.add_argument("--market-db", help="Database ID in QUANT_DATA_BINDINGS.market_dbs")
    parser.add_argument("--slot-config", help="SlotConfig YAML/JSON path or jq_ashare_local")
    parser.add_argument("--dry-run", action="store_true", help="Plan a --market-db Slot evaluation")
    parser.add_argument("--bar-results-db", type=Path)
    parser.add_argument(
        "--causal-gate-policy",
        choices=("reject", "fallback"),
        default="reject",
        help="Policy when CAUSAL_VECTORIZED fast-path verification fails",
    )
    parser.add_argument("--result-out", default="")
    parser.add_argument("--run-id", default="")
    parser.add_argument("--execution-id", default="")
    args = parser.parse_args(argv)
    if args.market_db is not None:
        from tools.agent_harness.cli import main as harness_main

        if not args.config:
            parser.error("--market-db requires a Slot evaluation --config")
        if args.materialize_only or args.mining_only or args.use_dynamic or args.pools or args.factor or args.use_legacy_alphalens:
            parser.error("--market-db evaluates committed factors from the Slot evaluation config")
        command = ["single-factor-analysis", "--config", args.config, "--market-db", args.market_db]
        if args.slot_config is not None:
            command.extend(["--slot-config", args.slot_config])
        if args.bar_results_db is not None:
            command.extend(["--results-db", str(args.bar_results_db)])
        if args.run_id:
            command.extend(["--run-id", args.run_id])
        if args.result_out:
            command.extend(["--json-out", args.result_out])
        if args.dry_run:
            command.append("--dry-run")
        raise SystemExit(harness_main(command))
    if args.slot_config is not None or args.dry_run:
        parser.error("--slot-config and --dry-run require --market-db")
    from utils.output_paths import execution_directory, process_output_environment
    directory = Path(args.result_out).resolve().parent if args.result_out else execution_directory()
    if not args.result_out:
        args.result_out = str(directory / "result.json")
    if not args.execution_id:
        args.execution_id = directory.name
    if not args.run_id:
        args.run_id = args.execution_id
    with process_output_environment(directory):
        if args.materialize_only and not args.factor:
            parser.error('--materialize-only requires --factor')
        if args.mining_only and not args.factor:
            parser.error('--mining-only requires --factor')
        config_error: Optional[str] = None
        config = CONFIG.copy()
        from utils.output_paths import execution_directory
        attempt = execution_directory()
        cache = Path(os.environ.get("QUANT_CACHE_DIR", Path(__file__).resolve().parent / "cache"))

        from tools.agent_harness.result_content import resolve_effective_analysis_config

        try:
            raw_file_config = None
            if args.config:
                with open(args.config, 'r', encoding='utf-8') as f:
                    raw_file_config = json.load(f)
                if args.materialize_only:
                    _validate_materialize_pool_contract(raw_file_config)
            elif args.materialize_only:
                raise RuntimeError("--materialize-only requires exactly one enabled dynamic pool")
            config = resolve_effective_analysis_config(
                raw_file_config,
                config_path=args.config or None,
                factor=args.factor,
                pools=args.pools or (),
                use_dynamic=args.use_dynamic,
                materialize_only=args.materialize_only,
                mining_only=args.mining_only,
                causal_gate_policy=getattr(args, 'causal_gate_policy', None),
                filter_pools=True,
                dynamic_pool_available=DYNAMIC_POOL_AVAILABLE,
                parse_pool_filters=True,
            )
            if args.materialize_only or config.get('materialize_only'):
                if not config.get('use_dynamic_pools') or len(config.get('dynamic_pools') or {}) != 1:
                    raise RuntimeError("--materialize-only requires exactly one enabled dynamic pool")
                if raw_file_config is not None:
                    _validate_materialize_pool_contract(raw_file_config, config.get('dynamic_pools'))
        except (OSError, json.JSONDecodeError, ValueError, TypeError, RuntimeError) as e:
            config_error = str(e)

        if config_error is None:
            config.update(
                cache_dir=str(cache / "factor_values"),
                forward_returns_cache_dir=str(cache / "forward_returns"),
                results_parquet_dir=str(attempt / "analysis_results_parquet"),
            )
            if args.use_legacy_alphalens:
                config['use_legacy_alphalens'] = True
            if args.factor:
                logger.info(f"指定分析单个因子文件: {args.factor}")
            if args.pools and config.get('dynamic_pools'):
                logger.info(f"仅分析指定的股票池: {args.pools}")

            evaluation_db = args.bar_results_db
            config['_bar_evaluation_directory'] = directory / "bar-evaluations" if evaluation_db is not None else None
            config['_collect_factor_values_binding'] = True
            if evaluation_db is not None:
                source = Path(config['duckdb_path']).expanduser().resolve()
                if source == evaluation_db or (source.is_file() and evaluation_db.is_file()
                                               and source.samefile(evaluation_db)):
                    parser.error('--bar-results-db must differ from the input database')

            # 确保必要的目录存在
            if config.get('cache_dir'):
                os.makedirs(config['cache_dir'], exist_ok=True)
        else:
            evaluation_db = None

        from utils.contracts.execution_result import execution_result

        class _ConfigValidationError(ValueError):
            pass

        result_config_path = (
            args.config
            if (args.config and os.path.isfile(args.config))
            else (None if args.config else os.path.join(os.path.dirname(__file__), "backtest_and_analysis", "config.py"))
        )
        causal_gate_rejected = False
        try:
            with execution_result(args.result_out, command="single-factor-analysis",
                                  run_id=args.run_id, execution_id=args.execution_id,
                                  config_path=result_config_path) as result:
                if config_error is not None:
                    result["metrics"]["failure_reason"] = "invalid_config"
                    result["metrics"]["error"] = config_error
                    raise _ConfigValidationError(config_error)
                try:
                    main(config, execution=result["execution"], metrics=result["metrics"])
                finally:
                    gate_reports = config.get("_causal_gate_reports") or []
                    if gate_reports:
                        result["metrics"]["causal_gates"] = gate_reports
                        failed_gate = config.get("_causal_gate_failure")
                        result["metrics"]["causal_gate"] = failed_gate or gate_reports[0]
                    if config.get("_causal_gate_failure") is not None:
                        result["metrics"]["failure_reason"] = "causal_fast_path_gate_failed"
                        causal_gate_rejected = True
                raw_bindings = config.get("_factor_values_bindings") or []
                if evaluation_db is not None and not raw_bindings:
                    raise RuntimeError("single-factor-analysis with --bar-results-db produced no factor_values_binding")
                validated_bindings = _validate_factor_values_bindings(raw_bindings) if raw_bindings else []
                source_map = config.get("_factor_binding_sources") or {}
                for item in validated_bindings:
                    src = source_map.get(item["factor_id"])
                    if src is not None and _sha256_file(Path(src)) != item["source_sha256"]:
                        raise ValueError(f"Factor source file modified before binding publication: {src}")
                manifest = None
                manifest_path = None
                if evaluation_db is not None:
                    from tools.agent_harness.time_series_analysis import (
                        BarEvaluationStoreFailure, ingest_legacy_daily_evaluations,
                    )
                    from utils.contracts.execution_result import config_sha256

                    try:
                        manifest = ingest_legacy_daily_evaluations(
                            config['_bar_evaluation_directory'], evaluation_db,
                            expected_count=result["execution"]["completed"], run_id=args.run_id,
                        )
                    except BarEvaluationStoreFailure as exc:
                        result["metrics"]["_bar_store_failure"] = dict(
                            code=exc.code, exit_code=exc.exit_code, details=exc.details, cleanup=exc.cleanup,
                        )
                        raise
                    manifest_path = directory / "bar_evaluations.json"
                binding_artifacts = _write_factor_values_bindings(directory, validated_bindings)
                if binding_artifacts:
                    result["artifacts"].extend(binding_artifacts)
                if manifest is not None and manifest_path is not None:
                    if binding_artifacts:
                        manifest["artifacts"].extend(binding_artifacts)
                    manifest_path.write_text(json.dumps(manifest, allow_nan=False), encoding="utf-8")
                    result["artifacts"].append(dict(
                        artifact_type="bar_evaluation_manifest", path=str(manifest_path),
                        sha256=config_sha256(manifest_path),
                    ))
        except _ConfigValidationError:
            logger.error(f"加载配置文件失败: {config_error}")
            raise SystemExit(2)
        except Exception:
            if causal_gate_rejected:
                raise SystemExit(4)
            raise


if __name__ == "__main__":
    cli_main()
