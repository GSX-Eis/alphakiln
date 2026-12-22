"""Named gate profile validation and single-read SHA-256 bound loading."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
from pathlib import Path
import re
from types import MappingProxyType
from typing import Any

import numpy as np

from utils.config import ConfigError, canonical_hash, resolve_yaml_with_sources

from .schema import GateValidationError, _opt_sha256, _req_int, _req_mapping, _req_str

GATE_PROFILE_SCHEMA_VERSION = "gate_profile.v1"
DEFAULT_PROFILES_DIR = Path(__file__).resolve().parents[3] / "config" / "evaluation" / "gates"
_ALLOWED_PROFILE_KEYS = frozenset({"schema_version", "profile_name", "description", "checks"})
_ALLOWED_CHECK_KEYS = frozenset({
    "id", "metric", "operator", "threshold", "provenance", "mode", "segment", "horizon", "description",
})
_ALLOWED_PROVENANCE_KEYS = frozenset({"source_type", "ref", "sha256"})
ALLOWED_V2_OPERATORS = frozenset({">", ">=", "<", "<=", "between", "alpha"})
ALLOWED_V2_MODES = frozenset({"block", "advisory"})
ALLOWED_V2_SEGMENTS = frozenset({"is", "train", "full", "window", "oos"})
PORTFOLIO_V2_METRICS = frozenset({
    "sharpe",
    "drawdown",
    "turnover",
    "margin_bps",
    "worst_year_sharpe",
    "positive_year_ratio",
    "long_count_median",
    "long_count_min",
    "short_count_median",
    "short_count_min",
})
ALLOWED_V2_METRICS = frozenset({
    "mean_ic",
    "is_mean_ic",
    "window_mean_ic",
    "ic_significance",
    "valid_cross_sections",
    "icir",
    "positive_ic_ratio",
    "long_short_spread",
    "quantile_monotonicity",
    "coverage",
    "oos_retention",
    "quantile_turnover",
    "rank_autocorrelation",
    "max_pool_correlation",
}) | PORTFOLIO_V2_METRICS
NERE_2436_CONVENTIONS: Mapping[str, Any] = MappingProxyType({
    "horizon_1_only": True,
    "gross_return": True,
    "assumes_shorting": True,
    "note": "仅持有期 1、毛值、假设可做空",
})
_PROFILE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise GateValidationError(msg)


def _req_finite(value: Any, name: str) -> float:
    _check(
        not isinstance(value, (bool, np.bool_))
        and isinstance(value, (int, float, np.integer, np.floating)),
        f"{name} must be a finite number",
    )
    try:
        parsed = float(value)
    except (OverflowError, ValueError) as exc:
        raise GateValidationError(f"{name} must be a finite number") from exc
    _check(math.isfinite(parsed), f"{name} must be finite")
    return parsed


@dataclass(frozen=True)
class GateProfileCheck:
    id: str
    metric: str
    operator: str
    threshold: float | tuple[float, float] | None
    provenance: Mapping[str, Any] | None
    mode: str
    segment: str
    horizon: int
    description: str


@dataclass(frozen=True)
class GateProfile:
    schema_version: str
    profile_name: str
    description: str
    checks: tuple[GateProfileCheck, ...]
    profile_sha256: str


def validate_profile_name(profile_name: Any) -> str:
    """Validate a safe named profile identifier without traversal or path separators."""
    name = _req_str(profile_name, "profile")
    _check(bool(_PROFILE_NAME_RE.fullmatch(name)), f"invalid gate profile name: {profile_name!r}")
    return name


def load_gate_profile(
    profile_name: str,
    *,
    profiles_dir: Path | None = None,
    allow_unconfigured: bool = False,
) -> GateProfile:
    """Load, single-read hash-bind, and fail-closed validate a named gate_profile.v1 YAML file."""
    name = validate_profile_name(profile_name)
    base = (DEFAULT_PROFILES_DIR if profiles_dir is None else Path(profiles_dir)).resolve()
    path = (base / f"{name}.yaml").resolve()
    _check(path.is_relative_to(base) and path.is_file(), f"unknown or unsafe gate profile: {name!r}")
    try:
        parsed_doc, source_hashes = resolve_yaml_with_sources(path, config_root=base)
        doc = _req_mapping(parsed_doc, "gate profile")
    except GateValidationError:
        raise
    except ConfigError as exc:
        raise GateValidationError(f"failed to load gate profile {name!r}: {exc}") from exc

    extra_top = sorted(str(k) for k in doc if k not in _ALLOWED_PROFILE_KEYS)
    _check(not extra_top, f"unknown gate profile keys: {extra_top!r}")
    _check(
        doc.get("schema_version") == GATE_PROFILE_SCHEMA_VERSION,
        f"profile.schema_version must be {GATE_PROFILE_SCHEMA_VERSION!r}",
    )
    declared = _req_str(doc.get("profile_name"), "profile.profile_name")
    _check(declared == name, f"profile_name mismatch: expected {name!r}, got {declared!r}")
    description = _req_str(doc.get("description"), "profile.description")
    raw_checks = doc.get("checks")
    _check(isinstance(raw_checks, list) and bool(raw_checks), "profile.checks must be a non-empty list")

    checks: list[GateProfileCheck] = []
    seen_ids: set[str] = set()
    for idx, raw in enumerate(raw_checks):
        p = f"profile.checks[{idx}]"
        item = _req_mapping(raw, p)
        extra_chk = sorted(str(k) for k in item if k not in _ALLOWED_CHECK_KEYS)
        _check(not extra_chk, f"{p}: unknown check keys: {extra_chk!r}")
        cid = _req_str(item.get("id"), f"{p}.id")
        _check(cid not in seen_ids, f"duplicate check id {cid!r}")
        seen_ids.add(cid)

        metric = _req_str(item.get("metric"), f"{p}.metric")
        op = _req_str(item.get("operator"), f"{p}.operator")
        _check(metric in ALLOWED_V2_METRICS and op in ALLOWED_V2_OPERATORS, f"{p}: unsupported metric/operator")
        _check((metric == "ic_significance") == (op == "alpha"), f"{p}: 'ic_significance' and 'alpha' must be paired")
        _check(
            metric != "max_pool_correlation" or op in ("<", "<="),
            f"{p}: 'max_pool_correlation' requires operator '<' or '<='",
        )

        mode = _req_str(item.get("mode"), f"{p}.mode")
        seg = _req_str(item.get("segment"), f"{p}.segment")
        _check(mode in ALLOWED_V2_MODES and seg in ALLOWED_V2_SEGMENTS, f"{p}: invalid mode/segment")

        horizon = _req_int(item.get("horizon"), f"{p}.horizon", minimum=1)
        _check(metric not in PORTFOLIO_V2_METRICS or horizon == 1, f"{p}: {metric!r} requires horizon == 1")
        desc = _req_str(item.get("description"), f"{p}.description")

        raw_thr = item.get("threshold")
        if raw_thr is None:
            _check(allow_unconfigured, f"{p}.threshold is null; unconfigured gate profiles cannot run gates")
            thr: float | tuple[float, float] | None = None
        elif op == "between":
            _check(isinstance(raw_thr, list) and len(raw_thr) == 2, f"{p}.threshold for 'between' must be [low, high]")
            lo = _req_finite(raw_thr[0], f"{p}.threshold[0]")
            hi = _req_finite(raw_thr[1], f"{p}.threshold[1]")
            _check(lo <= hi, f"{p}.threshold requires low <= high")
            thr = (lo, hi)
        else:
            thr = _req_finite(raw_thr, f"{p}.threshold")
            _check(op != "alpha" or 0.0 < thr < 1.0, f"{p}.threshold for 'alpha' must be in (0.0, 1.0)")
            if metric == "max_pool_correlation":
                _check(
                    0.0 <= thr <= 1.0 and (op != "<" or thr > 0.0),
                    f"{p}.threshold for 'max_pool_correlation' must be in [0.0, 1.0]",
                )

        raw_prov = item.get("provenance")
        _check(thr is None or raw_prov is not None, f"{p}.provenance is required whenever threshold is configured")
        prov = None
        if raw_prov is not None:
            pm = _req_mapping(raw_prov, f"{p}.provenance")
            extra_prov = sorted(str(k) for k in pm if k not in _ALLOWED_PROVENANCE_KEYS)
            _check(not extra_prov, f"{p}.provenance: unknown provenance keys: {extra_prov!r}")
            pout: dict[str, Any] = {str(k): v for k, v in pm.items()}
            pout["source_type"] = _req_str(pm.get("source_type"), f"{p}.provenance.source_type")
            pout["ref"] = _req_str(pm.get("ref"), f"{p}.provenance.ref")
            if pm.get("sha256") is not None:
                pout["sha256"] = _opt_sha256(pm["sha256"], f"{p}.provenance.sha256")
            prov = MappingProxyType(pout)

        checks.append(GateProfileCheck(cid, metric, op, thr, prov, mode, seg, horizon, desc))

    if len(source_hashes) == 1:
        profile_sha256 = next(iter(source_hashes.values()))
    else:
        try:
            profile_sha256 = canonical_hash({
                "resolved": doc,
                "sources": [
                    {"path": src.relative_to(base).as_posix(), "sha256": digest}
                    for src, digest in sorted(source_hashes.items())
                ],
            })
        except ConfigError as exc:
            raise GateValidationError(f"failed to hash gate profile {name!r}: {exc}") from exc
    return GateProfile(GATE_PROFILE_SCHEMA_VERSION, declared, description, tuple(checks), profile_sha256)
