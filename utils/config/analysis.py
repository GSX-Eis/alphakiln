"""Analysis, PIT, and dynamic stock pool configuration helpers."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import logging
from pathlib import Path
from typing import Any

from utils.causal_gate_window import resolve_gate_window
from utils.dynamic_stock_pool import StockFilter

from .loader import ConfigError, resolve_yaml_dict

logger = logging.getLogger(__name__)


def _require_optional_mapping(payload: Mapping[str, Any], key: str) -> dict[str, Any]:
    if key not in payload:
        return {}
    raw = payload[key]
    if not isinstance(raw, Mapping):
        raise ConfigError(f"{key} must be a mapping, got {type(raw).__name__}")
    return dict(raw)


def load_pit_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Extract and validate PIT adjustment configuration from a config mapping."""
    if not isinstance(config, Mapping):
        raise ConfigError(f"config must be a mapping, got {type(config).__name__}")
    pit_section = _require_optional_mapping(config, "pit_adjustment")
    enabled = pit_section.get("enabled", True)
    if not isinstance(enabled, bool):
        raise ConfigError(
            f"pit_adjustment.enabled must be a boolean, got {type(enabled).__name__}"
        )
    if enabled:
        logger.info("PIT adjustment enabled (factor_end method)")
    else:
        logger.debug("PIT adjustment disabled")
    return {"enabled": enabled}


def json_to_stock_filters(
    filter_configs: Sequence[Mapping[str, Any]],
    *,
    field_label: str = "filters",
) -> list[StockFilter]:
    """Convert filter config mappings into StockFilter objects with strict validation."""
    if isinstance(filter_configs, (str, bytes, Mapping)) or not isinstance(
        filter_configs, Sequence
    ):
        raise ConfigError(
            f"{field_label} must be a sequence of mappings, got {type(filter_configs).__name__}"
        )
    filters: list[StockFilter] = []
    for idx, filter_config in enumerate(filter_configs):
        if not isinstance(filter_config, Mapping):
            raise ConfigError(
                f"{field_label}[{idx}] must be a mapping, got {type(filter_config).__name__}"
            )
        missing = [k for k in ("field", "operator", "value") if k not in filter_config]
        if missing:
            raise ConfigError(
                f"{field_label}[{idx}] missing required keys: {', '.join(missing)}"
            )
        field = filter_config["field"]
        operator = filter_config["operator"]
        value = filter_config["value"]
        description = filter_config.get("description", "")
        if not isinstance(field, str) or not field.strip():
            raise ConfigError(f"{field_label}[{idx}].field must be a non-empty string")
        if not isinstance(operator, str) or not operator.strip():
            raise ConfigError(f"{field_label}[{idx}].operator must be a non-empty string")
        if operator in ("between", "percentile_between") and isinstance(value, list):
            value = tuple(value)
        filters.append(StockFilter(field, operator, value, description))
        if operator.startswith("percentile_"):
            logger.debug("Loaded percentile filter: %s %s %s", field, operator, value)
    return filters


def _normalize_universe_id(raw_universe_id: Any, *, field_label: str) -> str | None:
    if raw_universe_id is None:
        return None
    if isinstance(raw_universe_id, str) and raw_universe_id.strip():
        return raw_universe_id.strip()
    raise ConfigError(f"{field_label} must be a non-empty string")


_VALID_DB_SNAPSHOT_MODES: tuple[str, str] = ("full_sha256", "frozen_readonly_profile")


def resolve_optional_db_snapshot_mode(config: Mapping[str, Any]) -> str:
    """Resolve and validate an optional top-level or analysis_settings.db_snapshot_mode."""
    def _validate(raw: Any, label: str) -> str:
        if isinstance(raw, str) and raw in _VALID_DB_SNAPSHOT_MODES:
            return raw
        raise ValueError(f"Invalid {label}: {raw!r}; expected one of {', '.join(_VALID_DB_SNAPSHOT_MODES)}")

    top_has = "db_snapshot_mode" in config
    settings = config.get("analysis_settings")
    settings_has = isinstance(settings, Mapping) and "db_snapshot_mode" in settings
    top_val = _validate(config["db_snapshot_mode"], "db_snapshot_mode") if top_has else None
    settings_val = _validate(settings["db_snapshot_mode"], "analysis_settings.db_snapshot_mode") if settings_has else None
    if top_has and settings_has and top_val != settings_val:
        raise ValueError(f"Conflicting db_snapshot_mode between top-level ({top_val!r}) and analysis_settings ({settings_val!r})")
    return settings_val if settings_val is not None else (top_val if top_val is not None else "full_sha256")


def resolve_optional_factor_id(config: Mapping[str, Any]) -> str | None:
    """Resolve and validate an optional top-level or analysis_settings.factor_id."""
    from utils.market_factor.schema import validate_factor_id

    top_has = "factor_id" in config
    settings = config.get("analysis_settings")
    settings_has = isinstance(settings, Mapping) and "factor_id" in settings
    top_val = validate_factor_id(config["factor_id"]) if top_has else None
    settings_val = validate_factor_id(settings["factor_id"]) if settings_has else None
    if top_has and settings_has and top_val != settings_val:
        raise ValueError(
            f"Conflicting factor_id between top-level ({top_val!r}) and analysis_settings ({settings_val!r})"
        )
    return settings_val if settings_has else top_val


def create_pool_configs_from_json(json_config: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Build enabled dynamic pool configurations with StockFilter objects."""
    if not isinstance(json_config, Mapping):
        raise ConfigError(f"config root must be a mapping, got {type(json_config).__name__}")
    dynamic_pools = _require_optional_mapping(json_config, "dynamic_pools")
    pool_configs: dict[str, dict[str, Any]] = {}
    for pool_name, pool_config in dynamic_pools.items():
        if not isinstance(pool_config, Mapping):
            raise ConfigError(
                f"dynamic_pools.{pool_name} must be a mapping, got {type(pool_config).__name__}"
            )
        enabled = pool_config.get("enabled", True)
        if not isinstance(enabled, bool):
            raise ConfigError(
                f"dynamic_pools.{pool_name}.enabled must be a boolean, got {type(enabled).__name__}"
            )
        if not enabled:
            continue
        universe_id = _normalize_universe_id(
            pool_config.get("universe_id"),
            field_label=f"dynamic_pools.{pool_name}.universe_id",
        )
        raw_filters = pool_config["filters"] if "filters" in pool_config else []
        stock_filters = json_to_stock_filters(
            raw_filters, field_label=f"dynamic_pools.{pool_name}.filters"
        )
        pool_configs[str(pool_name)] = {
            "description": pool_config.get("description", ""),
            "universe_id": universe_id,
            "filters": stock_filters,
            "max_stocks": pool_config.get("max_stocks"),
            "sort_by": pool_config.get("sort_by"),
            "ascending": pool_config.get("ascending", False),
            "rebalance_period_months": pool_config.get("rebalance_period_months", 1),
            "rebalance_schedule": pool_config.get("rebalance_schedule", "quarterly"),
        }
        logger.info("Loaded pool config '%s' with %d filters", pool_name, len(stock_filters))
    return pool_configs


def parse_analysis_config_dict(
    raw_config: Mapping[str, Any],
    *,
    base_dir: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, dict[str, Any]]]:
    """Validate and unpack an already-loaded analysis configuration mapping."""
    if not isinstance(raw_config, Mapping):
        raise ConfigError(f"Config root must be a mapping, got {type(raw_config).__name__}")

    from utils.data_store import resolve_database_config

    resolved_config = resolve_database_config(dict(raw_config))
    database_config = _require_optional_mapping(resolved_config, "database")
    analysis_config = _require_optional_mapping(resolved_config, "analysis_settings")
    if database_config.get("data_config_path"):
        raw_data_cfg = database_config["data_config_path"]
        if not isinstance(raw_data_cfg, str) or not raw_data_cfg.strip():
            raise ConfigError("database.data_config_path must be a non-empty string")
        cfg_path = Path(raw_data_cfg).expanduser()
        database_config["data_config_path"] = str(
            (base_dir / cfg_path).resolve() if base_dir is not None else cfg_path.resolve()
        )
    for key in ("data_config_path", "source_policy"):
        analysis_config[key] = database_config.get(key)

    pool_configs = create_pool_configs_from_json(resolved_config)
    analysis_config.update(_require_optional_mapping(resolved_config, "analysis_period"))

    results_database = _require_optional_mapping(resolved_config, "results_database")
    if results_database:
        analysis_config["results_output_table"] = results_database.get(
            "output_table", "factor_analysis_results"
        )
        analysis_config["results_monthly_output_table"] = results_database.get(
            "monthly_output_table", "monthly_pool_results"
        )
        raw_backend = results_database.get("db_backend", "auto")
        if raw_backend is not None and not isinstance(raw_backend, str):
            raise ConfigError("results_database.db_backend must be 'duckdb' or 'auto'")
        backend = (raw_backend or "auto").strip().lower()
        if backend == "sqlite":
            raise ValueError(
                "results_database SQLite backend is no longer supported; configure DuckDB"
            )
        if backend not in {"auto", "duckdb"}:
            raise ValueError("results_database.db_backend must be 'duckdb' or 'auto'")
        duckdb_path = results_database.get("duckdb_path")
        if not isinstance(duckdb_path, str) or not duckdb_path.strip():
            raise ValueError("results_database.duckdb_path is required for DuckDB results")
        analysis_config["results_db_backend"] = "duckdb"
        analysis_config["results_duckdb_path"] = duckdb_path
        analysis_config["results_parquet_dir"] = results_database.get("parquet_dir")
        analysis_config["results_export_parquet"] = results_database.get("export_parquet", True)
        if "factor_values_store" in results_database:
            analysis_config["factor_values_store"] = results_database["factor_values_store"]

    analysis_config.update(_require_optional_mapping(resolved_config, "database_safety"))
    if (years := resolve_gate_window(resolved_config)) is not None:
        analysis_config["causal_gate_window_years"] = years
    return database_config, analysis_config, pool_configs


def load_and_parse_config(
    config_path: str | Path,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, dict[str, Any]]]:
    """Load and parse an analysis configuration file (JSON or YAML)."""
    target = Path(config_path).expanduser()
    if not target.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    resolved_target = target.resolve()
    if resolved_target.suffix.lower() in (".yaml", ".yml"):
        raw_config = resolve_yaml_dict(resolved_target)
    else:
        raw_config = json.loads(resolved_target.read_text(encoding="utf-8"))
        if not isinstance(raw_config, dict):
            raise ConfigError(
                f"Config root must be a JSON object, got {type(raw_config).__name__}",
                path=resolved_target,
            )
    return parse_analysis_config_dict(raw_config, base_dir=resolved_target.parent)
