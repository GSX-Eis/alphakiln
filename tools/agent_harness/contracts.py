"""Pydantic v2 input contracts and JSON Schema exports for MCP-exposed Harness commands."""
from __future__ import annotations

from collections.abc import Mapping
import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from pydantic_core import PydanticCustomError

from tools.agent_harness import runner

FakeResult = Literal["", "success", "failure", "degraded", "alignment_failed"]
MarketDbAction = Literal["init", "adopt", "show", "migrate-profile"]
EXPORT_STRATEGY_FIX = (
    "Pass a valid StrategyBundle directory, target ('jq_cloud' or 'signal_export'), "
    "non-protected output_dir, and target-matching options."
)


class _HarnessContract(BaseModel):
    """Base model ignoring argparse dispatcher metadata such as ``command``."""

    model_config = ConfigDict(extra="ignore")


_FACTOR_SYNTHESIS_SCHEMA_EXTRA: dict[str, Any] = {
    "allOf": [
        {
            "if": {"properties": {"confirm_trial": {"type": "string"}}, "required": ["confirm_trial"]},
            "then": {
                "required": ["confirm_backend"],
                "properties": {
                    "confirm_backend": {"const": "nautilus"},
                    "confirm_trial": {
                        "type": "string",
                        "pattern": r"[^\u0009-\u000d\u001c-\u0020\u0085\u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000]",
                    },
                },
            },
        },
        {
            "if": {"properties": {"confirm_backend": {"const": "nautilus"}}, "required": ["confirm_backend"]},
            "then": {"properties": {"executor": {"not": {"const": "colab"}}}},
        },
    ]
}


class FactorSynthesisInput(_HarnessContract):
    """Input contract matching the ``factor-synthesis`` argparse definition."""

    model_config = ConfigDict(extra="ignore", json_schema_extra=_FACTOR_SYNTHESIS_SCHEMA_EXTRA)

    run_id: str = ""
    output_root: str = ""
    json_out: str = ""
    dry_run: bool = False
    fake_result: FakeResult = ""
    timeout_sec: int = 1800
    executor: Literal["local", "colab"] = "local"
    remote_dir: str | None = None
    wait: bool = False
    market_db: str | None = None
    config: str = Field(default_factory=lambda: str(runner.REPO_ROOT / "config" / "synthesis" / "presets" / "lasso.yaml"))
    return_series_output_dir: str = ""
    slot_config: str = ""
    slot_id: str = ""
    factor_values_store: str = ""
    frequency: str = ""
    confirm_backend: Literal["nautilus"] | None = None
    confirm_trial: str | None = None

    @model_validator(mode="after")
    def _validate_confirm_options(self) -> FactorSynthesisInput:
        if self.confirm_trial is not None and not self.confirm_backend:
            raise PydanticCustomError("invalid_arguments", "--confirm-trial requires --confirm-backend")
        if self.confirm_trial is not None and not self.confirm_trial.strip():
            raise PydanticCustomError("invalid_arguments", "--confirm-trial must be a non-empty trial_id")
        if self.confirm_backend and self.executor == "colab":
            raise PydanticCustomError(
                "confirm_backend_unsupported_executor",
                "--confirm-backend 暂不支持 --executor colab，请用 --executor local",
            )
        return self


_NULL_OR_EMPTY_STR: dict[str, Any] = {"anyOf": [{"type": "null"}, {"const": ""}]}

_EXPORT_STRATEGY_SCHEMA_EXTRA: dict[str, Any] = {
    "allOf": [
        {
            "if": {"properties": {"target": {"const": "jq_cloud"}}, "required": ["target"]},
            "then": {
                "properties": {
                    "target_positions": _NULL_OR_EMPTY_STR,
                    "current_positions": _NULL_OR_EMPTY_STR,
                    "market_db": {"type": "null"},
                    "slot": {"type": "null"},
                }
            },
        },
        {
            "if": {"properties": {"target": {"const": "signal_export"}}, "required": ["target"]},
            "then": {
                "properties": {
                    "factor_file": {"anyOf": [{"type": "null"}, {"type": "array", "maxItems": 0}]},
                    "requirements": _NULL_OR_EMPTY_STR,
                }
            },
        },
    ]
}


class ExportStrategyInput(_HarnessContract):
    """Input contract matching the ``export-strategy`` argparse definition."""

    model_config = ConfigDict(extra="ignore", json_schema_extra=_EXPORT_STRATEGY_SCHEMA_EXTRA)

    bundle_dir: str
    target: Literal["jq_cloud", "signal_export"]
    market_db: str | None = None
    slot: str | None = None
    output_dir: str
    factor_file: list[str] | None = None
    requirements: str | None = None
    target_positions: str | None = None
    current_positions: str | None = None
    dry_run: bool = False

    @model_validator(mode="after")
    def _validate_target_options(self) -> ExportStrategyInput:
        if self.target == "jq_cloud":
            if self.target_positions or self.current_positions:
                raise ValueError("--target-positions and --current-positions require signal_export")
            if self.market_db is not None or self.slot is not None:
                raise ValueError("--market-db and --slot require signal_export")
        elif self.factor_file or self.requirements:
            raise ValueError("--factor-file and --requirements require jq_cloud")
        return self


_MARKET_DB_SCHEMA_EXTRA: dict[str, Any] = {
    "allOf": [
        {
            "if": {"properties": {"market_db_action": {"const": "show"}}, "required": ["market_db_action"]},
            "then": {"properties": {"profile": {"type": "null"}, "sidecar": {"const": False}, "embed": {"const": False}}, "oneOf": [
                {"required": ["db"], "properties": {"db": {"type": "string"}, "market_db": {"type": "null"}}},
                {"required": ["market_db"], "properties": {"market_db": {"type": "string"}, "db": {"type": "null"}}},
            ]},
        },
        {
            "if": {"properties": {"market_db_action": {"enum": ["init", "migrate-profile"]}}, "required": ["market_db_action"]},
            "then": {"required": ["db", "profile"], "properties": {"db": {"type": "string"}, "profile": {"type": "string"}, "market_db": {"type": "null"}, "sidecar": {"const": False}, "embed": {"const": False}}},
        },
        {
            "if": {"properties": {"market_db_action": {"const": "adopt"}}, "required": ["market_db_action"]},
            "then": {
                "required": ["db", "profile"],
                "properties": {"db": {"type": "string"}, "profile": {"type": "string"}, "market_db": {"type": "null"}},
                "oneOf": [
                    {"required": ["sidecar"], "properties": {"sidecar": {"const": True}, "embed": {"const": False}}},
                    {"required": ["embed"], "properties": {"embed": {"const": True}, "sidecar": {"const": False}}},
                ],
            },
        },
    ]
}


class MarketDbInput(_HarnessContract):
    """Input contract matching the ``market-db`` argparse subcommand union."""

    model_config = ConfigDict(extra="ignore", json_schema_extra=_MARKET_DB_SCHEMA_EXTRA)

    market_db_action: MarketDbAction
    run_id: str = ""
    output_root: str = ""
    json_out: str = ""
    dry_run: bool = False
    db: str | None = None
    profile: str | None = None
    market_db: str | None = None
    sidecar: bool = False
    embed: bool = False

    @model_validator(mode="after")
    def _validate_action_options(self) -> MarketDbInput:
        if self.market_db_action == "show":
            if self.profile is not None:
                raise ValueError("market-db show does not accept --profile")
            if (self.db is None) == (self.market_db is None):
                raise ValueError("market-db show requires exactly one of --db or --market-db")
        else:
            if self.market_db is not None:
                raise ValueError(f"market-db {self.market_db_action} does not accept --market-db")
            if self.db is None or self.profile is None:
                raise ValueError(f"market-db {self.market_db_action} requires --db and --profile")
            if self.market_db_action == "adopt" and self.sidecar == self.embed:
                raise ValueError("market-db adopt requires exactly one of --sidecar or --embed")
        if self.market_db_action != "adopt":
            if self.sidecar:
                raise ValueError(f"market-db {self.market_db_action} does not accept --sidecar")
            if self.embed:
                raise ValueError(f"market-db {self.market_db_action} does not accept --embed")
        return self


class VerifyFactorCausalityInput(_HarnessContract):
    """Input contract matching the ``verify-factor-causality`` argparse definition."""

    run_id: str = ""
    output_root: str = ""
    json_out: str = ""
    dry_run: bool = False
    fake_result: FakeResult = ""
    timeout_sec: int = 1800
    factor: str = ""
    factor_class: str | None = None
    slot: str | None = None
    slot_id: str | None = None
    slot_db: str | None = None
    market_db: str | None = None
    start_date: str | None = None
    end_date: str | None = None
    frequency: str | None = None
    analysis_mode: Literal["time_series", "cross_sectional"] | None = None
    view: Literal["ETH", "RTH"] = "ETH"
    instruments: str | None = None
    period_pools_json: str | None = None
    slot_execution_mode: Literal["auto", "vectorized", "incremental", "pit_replay"] | None = None
    n_truncations: int = 3
    n_pit_samples: int = 5
    no_cache: bool = False
    seed: int = 42
    on_failure: Literal["reject", "fallback"] = "reject"

    @model_validator(mode="after")
    def _validate_pool_selection(self) -> VerifyFactorCausalityInput:
        if self.instruments is not None and self.period_pools_json is not None:
            raise ValueError("Pass either --instruments or --period-pools-json, not both")
        if self.period_pools_json is not None and not self.period_pools_json.strip():
            raise ValueError("--period-pools-json must not be empty")
        return self


class GateEvaluateInput(_HarnessContract):
    """Input contract matching the ``gate-evaluate`` argparse definition."""

    run_id: str = ""
    output_root: str = ""
    json_out: str = ""
    dry_run: bool = False
    request: str


COMMAND_MODELS: dict[str, type[BaseModel]] = {
    "factor-synthesis": FactorSynthesisInput,
    "export-strategy": ExportStrategyInput,
    "market-db": MarketDbInput,
    "verify-factor-causality": VerifyFactorCausalityInput,
    "gate-evaluate": GateEvaluateInput,
}


def validation_error_detail(exc: ValidationError) -> tuple[str, str]:
    """Return ``(error_type, message)`` for the first validation issue."""
    first = exc.errors()[0]
    code = str(first.get("type") or "invalid_arguments")
    message = str(first.get("msg") or str(exc))
    return code, message.removeprefix("Value error, ")


def validation_error_message(exc: ValidationError) -> str:
    """Return a concise message for the first validation issue."""
    return validation_error_detail(exc)[1]


_CAUSALITY_CONFIG_MAP = (
    ("factor", ("factor_file",), True),
    ("factor_class", ("factor_class",), False),
    ("slot", ("slot_config", "slot"), True),
    ("slot_id", ("slot_id",), False),
    ("slot_db", ("slot_db", "duckdb_path"), True),
    ("market_db", ("market_db",), False),
    ("start_date", ("start_date",), False),
    ("end_date", ("end_date",), False),
    ("frequency", ("frequency",), False),
    ("analysis_mode", ("analysis_mode",), False),
    ("view", ("view",), False),
)


def merge_causality_config(
    config_path: str, opts: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Merge a causality JSON config with explicit options, resolving relative paths."""
    from tools.agent_harness.handlers.time_series import _resolve_config_path_value

    if not str(config_path).strip():
        raise ValueError("config_path must not be empty.")
    cfg_path = Path(config_path).expanduser().resolve()
    raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(raw_cfg, dict):
        raise ValueError("Config payload must be a JSON object.")
    nested = raw_cfg.get("time_series_analysis")
    cfg = {**raw_cfg, **(nested if isinstance(nested, dict) else {})}
    merged, cfg_dir = dict(opts or {}), cfg_path.parent
    for dst, keys, is_path in _CAUSALITY_CONFIG_MAP:
        if merged.get(dst) is None:
            raw = next((cfg.get(k) for k in keys if isinstance(cfg.get(k), str) and cfg.get(k).strip()), None)
            if raw is not None:
                merged[dst] = (
                    "jq_ashare_local" if dst == "slot" and raw.strip() == "jq_ashare_local"
                    else _resolve_config_path_value(raw, config_dir=cfg_dir, field_name=dst) if is_path
                    else raw
                )
    if merged.get("instruments") is None and merged.get("period_pools_json") is None:
        raw_pools = cfg.get("period_pools_json")
        if isinstance(raw_pools, str) and raw_pools.strip():
            stripped = raw_pools.strip()
            merged["period_pools_json"] = (
                stripped
                if stripped.startswith("{")
                else _resolve_config_path_value(stripped, config_dir=cfg_dir, field_name="period_pools_json")
            )
        elif isinstance(raw_pools, dict) and raw_pools:
            merged["period_pools_json"] = json.dumps(raw_pools, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        elif isinstance(cfg.get("instruments"), list) and cfg["instruments"]:
            merged["instruments"] = ",".join(str(x) for x in cfg["instruments"])
    return merged


def json_schemas() -> dict[str, dict[str, Any]]:
    """Export JSON Schemas for all MCP-exposed Harness command input models."""
    return {name: model.model_json_schema() for name, model in COMMAND_MODELS.items()}
