"""Validate optional gate windows before CLI or config values reach the engine."""
from __future__ import annotations

from collections.abc import Mapping
import math
from typing import Annotated, Any, Literal

from pydantic import BeforeValidator


class GateWindowError(ValueError):
    """Invalid explicit windows must fail even during a config dry run."""


def parse_gate_window(value: Any) -> float | Literal["full"] | None:
    if value is None:
        return None
    if isinstance(value, str) and value == "full":
        return "full"
    if type(value) in (int, float, str):
        try:
            years = float(value)
        except (OverflowError, ValueError):
            pass
        else:
            if math.isfinite(years) and years > 0:
                return years
    raise GateWindowError("causal_gate_window_years must be a finite positive number or 'full'")


GateWindowYears = Annotated[float | Literal["full"] | None, BeforeValidator(parse_gate_window)]


def validate_window_before_override(config: Mapping[str, Any]) -> None:
    """Validate individual sources before merging, leaving conflict checks to the effective config."""
    for source in (config, config.get("analysis_settings")):
        if isinstance(source, Mapping) and "causal_gate_window_years" in source:
            parse_gate_window(source["causal_gate_window_years"])


def resolve_gate_window(config: Mapping[str, Any], override: Any = None) -> float | Literal["full"] | None:
    key = "causal_gate_window_years"
    years = parse_gate_window(config.get(key))
    settings = config.get("analysis_settings")
    if isinstance(settings, Mapping) and key in settings:
        nested = parse_gate_window(settings[key])
        if nested is not None:
            if years is not None and years != nested:
                raise GateWindowError("Conflicting causal_gate_window_years in analysis_settings")
            years = nested
    return years if override is None else parse_gate_window(override)
