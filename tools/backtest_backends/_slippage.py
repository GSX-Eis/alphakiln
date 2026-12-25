"""Neutral slippage-override normalization and resolution shared by engines and verifier."""
from __future__ import annotations

from collections.abc import Mapping
import math
from numbers import Real
from typing import Any


def _parse_slip_rate(raw: Any, label: str, *, require_lt_one: bool, err_cls: Any = ValueError) -> float:
    if isinstance(raw, bool) or not isinstance(raw, Real):
        raise err_cls(f"{label}: expected finite non-negative number, got {raw!r}")
    try:
        val = float(raw)
    except OverflowError as exc:
        raise err_cls(f"{label}: expected finite non-negative number, got {raw!r}") from exc
    if not math.isfinite(val) or val < 0.0 or (require_lt_one and val >= 1.0):
        bound = "in [0, 1)" if require_lt_one else ">= 0"
        raise err_cls(f"{label}: slippage rate must be finite and {bound}, got {val!r}")
    return val


def normalize_slippage_overrides(
    raw: Mapping[Any, Any] | None, *, err_cls: Any = ValueError,
) -> tuple[dict[str, float], dict[tuple[str, str], float]]:
    """Validate and split slippage overrides into contract-level and (contract_id, side) maps."""
    contract_rates: dict[str, float] = {}
    side_rates: dict[tuple[str, str], float] = {}
    if raw is None:
        return contract_rates, side_rates
    if not isinstance(raw, Mapping):
        raise err_cls(f"slippage_overrides must be a mapping, got {type(raw).__name__}")
    for key, val in raw.items():
        if isinstance(key, tuple):
            if len(key) != 2 or not isinstance(key[0], str) or not isinstance(key[1], str):
                raise err_cls(f"slippage_overrides tuple key must be (contract_id, side), got {key!r}")
            cid, side = key[0].strip(), key[1].strip().upper()
            if not cid or side not in ("BUY", "SELL"):
                raise err_cls(f"slippage_overrides invalid (contract_id, side) key: {key!r}")
            if (cid, side) in side_rates:
                raise err_cls(f"Duplicate slippage_overrides entry for ({cid!r}, {side!r})")
            side_rates[(cid, side)] = _parse_slip_rate(
                val, f"slippage_overrides[{cid!r}, {side!r}]", require_lt_one=(side == "SELL"), err_cls=err_cls,
            )
            continue
        if not isinstance(key, str) or not key.strip():
            raise err_cls(f"slippage_overrides key must be a non-empty contract_id or (contract_id, side), got {key!r}")
        cid = key.strip()
        if isinstance(val, Mapping):
            if not val:
                raise err_cls(f"slippage_overrides[{cid!r}] mapping must be non-empty")
            for sk, sv in val.items():
                if not isinstance(sk, str) or not sk.strip():
                    raise err_cls(f"slippage_overrides[{cid!r}] side key must be 'BUY', 'SELL', or 'DEFAULT', got {sk!r}")
                su = sk.strip().upper()
                if su == "DEFAULT":
                    if cid in contract_rates:
                        raise err_cls(f"Duplicate slippage_overrides contract entry for {cid!r}")
                    contract_rates[cid] = _parse_slip_rate(sv, f"slippage_overrides[{cid!r}]", require_lt_one=True, err_cls=err_cls)
                elif su in ("BUY", "SELL"):
                    if (cid, su) in side_rates:
                        raise err_cls(f"Duplicate slippage_overrides entry for ({cid!r}, {su!r})")
                    side_rates[(cid, su)] = _parse_slip_rate(
                        sv, f"slippage_overrides[{cid!r}][{su!r}]", require_lt_one=(su == "SELL"), err_cls=err_cls,
                    )
                else:
                    raise err_cls(f"slippage_overrides[{cid!r}] unsupported side key {sk!r}; expected 'BUY', 'SELL', or 'DEFAULT'")
        else:
            if cid in contract_rates:
                raise err_cls(f"Duplicate slippage_overrides contract entry for {cid!r}")
            contract_rates[cid] = _parse_slip_rate(val, f"slippage_overrides[{cid!r}]", require_lt_one=True, err_cls=err_cls)
    return contract_rates, side_rates


def canonical_slippage_overrides(
    raw: Mapping[Any, Any] | None, *, err_cls: Any = ValueError,
) -> dict[str, dict[str, float]] | None:
    """Return a JSON-serializable canonical representation of slippage_overrides (or None if empty)."""
    contract_rates, side_rates = normalize_slippage_overrides(raw, err_cls=err_cls)
    if not contract_rates and not side_rates:
        return None
    out: dict[str, dict[str, float]] = {}
    for cid, rate in sorted(contract_rates.items()):
        out.setdefault(cid, {})["DEFAULT"] = rate
    for (cid, side), rate in sorted(side_rates.items()):
        out.setdefault(cid, {})[side] = rate
    return {cid: dict(sorted(sides.items())) for cid, sides in sorted(out.items())}


def resolve_effective_slippage(
    inst: str,
    side: str,
    base_rate: float,
    contract_rates: Mapping[str, float],
    side_rates: Mapping[tuple[str, str], float],
) -> float:
    """Resolve effective slippage with precedence: (contract_id, side) > contract_id > global slippage_rate."""
    side_u = side.upper()
    if (inst, side_u) in side_rates:
        return side_rates[(inst, side_u)]
    if inst in contract_rates:
        return contract_rates[inst]
    return base_rate


def unslip_price(
    recorded_px: float, side: str, eff_slip: float, *, fill_id: str, inst: str, err_cls: Any = ValueError,
) -> float:
    """Invert Step 2 (``recorded_px = raw_px * (1 +/- s)``) to recover Step 1 ``raw_px``."""
    if eff_slip == 0.0:
        return recorded_px
    if side == "SELL" and eff_slip >= 1.0:
        raise err_cls(f"fill {fill_id!r} ({inst}): SELL slippage_rate must be < 1.0, got {eff_slip!r}")
    return recorded_px / ((1.0 + eff_slip) if side == "BUY" else (1.0 - eff_slip))


__all__ = [
    "canonical_slippage_overrides",
    "normalize_slippage_overrides",
    "resolve_effective_slippage",
    "unslip_price",
]
