"""Single-source-of-truth roll sizing and target lot conversion for futures execution."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from decimal import Decimal
import math
from typing import Any, Dict, Literal, Optional, Tuple

from utils.slots.contracts import (
    DecimalLike, InstrumentSpec, REJECT_STEP_ROUNDED_TO_ZERO, quantize_order_qty, quantize_qty_to_step, to_decimal,
)

from .ledger import OpenPosition, QtyNum


def _to_qty_num(q: Decimal, step: Decimal) -> QtyNum:
    return int(q) if (step >= 1 and step == int(step)) else float(q)


def round_contract_lots(
    target_notional: DecimalLike, exec_price: DecimalLike, contract_multiplier: DecimalLike,
    lot_size: DecimalLike | None = None, lot_rounding: Literal["floor", "nearest"] = "floor", *,
    qty_step: DecimalLike | None = None,
) -> QtyNum:
    """Convert signed ``target_notional`` into step-aligned quantity via exact ``Decimal`` math."""
    if lot_rounding not in ("floor", "nearest"):
        raise ValueError(f"Unsupported lot_rounding: {lot_rounding!r}")
    if qty_step is not None and lot_size is not None and to_decimal(qty_step, field="qty_step") != to_decimal(lot_size, field="lot_size"):
        raise ValueError(f"qty_step ({qty_step!r}) conflicts with lot_size ({lot_size!r})")
    step_raw: DecimalLike = qty_step if qty_step is not None else (lot_size if lot_size is not None else 1)
    try:
        notional_d, px_d, mult_d, step_d = (to_decimal(v) for v in (target_notional, exec_price, contract_multiplier, step_raw))
    except ValueError:
        return 0
    if px_d <= 0 or mult_d <= 0 or step_d <= 0 or abs(notional_d) <= Decimal("1e-12"):
        return 0
    raw_units = notional_d / (px_d * mult_d)
    # Legacy float+lot_size floor path retains 1e-12 step eps for callers passing float notional without qty_step.
    if qty_step is None and lot_rounding == "floor" and not isinstance(target_notional, Decimal):
        raw_units = (Decimal(1) if raw_units >= 0 else Decimal(-1)) * (abs(raw_units) + Decimal("1e-12") * step_d)
    return _to_qty_num(quantize_qty_to_step(raw_units, step_d, rounding=lot_rounding), step_d)


def compute_roll_carry_lots(
    *, roll_rec: Mapping[str, Any], from_spec: InstrumentSpec, to_spec: InstrumentSpec,
    exec_price_new: Optional[float], roll_sizing: str, lot_rounding: str,
) -> QtyNum:
    """Compute target carry quantity on ``C_new`` from a closed ``C_old`` roll record."""
    old_qty, to_step = to_decimal(roll_rec["closed_lots"]), to_decimal(to_spec.qty_step)
    if roll_sizing == "same_lots":
        return _to_qty_num(quantize_qty_to_step(old_qty, to_step, rounding="floor"), to_step)
    # Keep nonzero intended qty via close_price when C_new lacks a bar so validation records open_blocked.
    ref_px = exec_price_new if exec_price_new is not None else float(roll_rec["close_price"])
    old_notional = old_qty * to_decimal(roll_rec["close_price"]) * to_decimal(from_spec.contract_multiplier)
    return round_contract_lots(old_notional, ref_px, to_spec.contract_multiplier, qty_step=to_spec.qty_step, lot_rounding=lot_rounding)  # type: ignore[arg-type]


class RollSizer:
    """Unified roll carry sizing, margin-basis budget conversion, and lot rounding."""

    def __init__(
        self,
        *,
        roll_sizing: Literal["same_lots", "match_notional"],
        lot_rounding: Literal["floor", "nearest"],
        target_weight_basis: Literal["notional", "margin"],
        leverage: float,
        margin_rate_for: Callable[[str, Optional[str]], float],
        get_spec: Callable[[str], InstrumentSpec],
    ) -> None:
        self.roll_sizing = roll_sizing
        self.lot_rounding = lot_rounding
        self.target_weight_basis = target_weight_basis
        self.leverage = float(leverage)
        self._margin_rate_for = margin_rate_for
        self._get_spec = get_spec

    def carry_lots(
        self,
        roll_rec: Mapping[str, Any],
        *,
        to_contract: str,
        exec_price_new: Optional[float],
        explicit_side: Optional[str] = None,
    ) -> QtyNum:
        """Compute signed carry lots for a rolled instrument on ``to_contract``."""
        lots = compute_roll_carry_lots(
            roll_rec=roll_rec,
            from_spec=self._get_spec(str(roll_rec["from_contract"])),
            to_spec=self._get_spec(to_contract),
            exec_price_new=exec_price_new,
            roll_sizing=self.roll_sizing,
            lot_rounding=self.lot_rounding,
        )
        if explicit_side is None or lots == 0:
            return lots
        return abs(lots) if explicit_side == "buy" else -abs(lots)

    def carry_budget(
        self,
        instrument: str,
        roll_rec: Mapping[str, Any],
        *,
        to_contract: str,
        exec_price_new: Optional[float],
    ) -> float:
        """Reserve post-roll ``C_new`` budget (notional or margin) for a kept rolled instrument."""
        if exec_price_new is None:
            return 0.0
        to_spec = self._get_spec(to_contract)
        lots = self.carry_lots(
            roll_rec,
            to_contract=to_contract,
            exec_price_new=exec_price_new,
        )
        new_notional = abs(float(lots) * float(exec_price_new) * float(to_spec.contract_multiplier))
        if self.target_weight_basis == "margin":
            return new_notional * self._margin_rate_for(instrument, to_contract)
        return new_notional

    def budget_to_notional(self, instrument: str, contract: str, budget_value: float) -> float:
        """Convert a margin-basis budget value into notional via ``margin_rate_for``."""
        val = float(budget_value)
        if self.target_weight_basis == "margin":
            return val / self._margin_rate_for(instrument, contract)
        return val

    def weight_to_notional_decimal(
        self, instrument: str, contract: str, weight: DecimalLike, equity: DecimalLike,
    ) -> Decimal:
        """Convert signed target weight into exact ``Decimal`` target notional."""
        base_eq = max(to_decimal(equity, field="equity"), Decimal("0"))
        w_d, lev_d = to_decimal(weight, field="weight"), to_decimal(self.leverage, field="leverage")
        if self.target_weight_basis == "margin":
            mr_d = to_decimal(self._margin_rate_for(instrument, contract), field="margin_rate")
            return (w_d * base_eq / mr_d) * lev_d
        return w_d * base_eq * lev_d

    def weight_to_notional(
        self,
        instrument: str,
        contract: str,
        weight: float,
        equity: float,
    ) -> float:
        """Convert signed target weight into target notional under current weight basis."""
        base_equity = max(float(equity), 0.0)
        if self.target_weight_basis == "margin":
            mr = self._margin_rate_for(instrument, contract)
            return (float(weight) * base_equity / mr) * self.leverage
        return float(weight) * base_equity * self.leverage

    def resolve_bar_carry_or_held(
        self,
        *,
        instrument: str,
        active_contract_id: str,
        exec_price_new: Optional[float],
        rolled_from: Mapping[str, Mapping[str, Any]],
        positions: Mapping[str, OpenPosition],
        roll_carry_sides: Dict[str, str],
        explicit_side: Optional[str] = None,
    ) -> QtyNum:
        """Resolve desired lots for a carried roll or held position, recording roll side."""
        if instrument in rolled_from:
            roll_rec = rolled_from[instrument]
            roll_carry_sides[instrument] = explicit_side or (
                "buy" if float(roll_rec["closed_lots"]) > 0.0 else "sell"
            )
            return self.carry_lots(
                roll_rec,
                to_contract=active_contract_id,
                exec_price_new=exec_price_new,
                explicit_side=explicit_side,
            )
        if instrument in positions:
            return positions[instrument].lots
        return 0

    def size_target_order(
        self, *, instrument: str, contract: str, target_notional: DecimalLike, exec_price: DecimalLike,
        rolled_from: Mapping[str, Mapping[str, Any]], roll_carry_sides: Dict[str, str],
        notional_cap: Optional[float] = None, current_lots: QtyNum = 0,
    ) -> Tuple[QtyNum, bool, Optional[str]]:
        """Quantize ``target_notional`` via exact ``Decimal`` step/min_qty/min_notional checks."""
        spec = self._get_spec(contract)
        step_d, px_d, mult_d = to_decimal(spec.qty_step), to_decimal(exec_price), to_decimal(spec.contract_multiplier)
        notional_d = to_decimal(target_notional)
        if px_d <= 0 or mult_d <= 0 or abs(notional_d) <= Decimal("1e-12"):
            return 0, False, None
        cap_d = to_decimal(notional_cap) if (notional_cap is not None and math.isfinite(float(notional_cap))) else None
        if self.lot_rounding == "nearest" and not isinstance(target_notional, Decimal):
            raw_units = to_decimal(float(target_notional) / (float(exec_price) * float(spec.contract_multiplier)))
        else:
            raw_units = notional_d / (px_d * mult_d)
        if cap_d is not None and abs(notional_d) > cap_d:
            raw_units = (Decimal(1) if notional_d > 0 else Decimal(-1)) * (cap_d / (px_d * mult_d))
        q_kw: Dict[str, Any] = dict(current_qty=current_lots, qty_step=step_d, min_qty=spec.min_qty,
                                    min_notional=spec.min_notional, exec_price=px_d, contract_multiplier=mult_d)
        res = quantize_order_qty(raw_units, rounding=self.lot_rounding, **q_kw)
        if cap_d is not None and not res.rejected and res.qty != 0 and abs(res.qty) * px_d * mult_d > cap_d:
            capped = quantize_qty_to_step((Decimal(1) if res.qty > 0 else Decimal(-1)) * (cap_d / (px_d * mult_d)), step_d, rounding="floor")
            res = quantize_order_qty(capped, rounding="floor", **q_kw)
        qty_out = _to_qty_num(res.qty, step_d)
        if res.rejected and res.reject_reason == REJECT_STEP_ROUNDED_TO_ZERO:
            if instrument in rolled_from:
                roll_carry_sides[instrument] = "buy" if notional_d > 0 else "sell"
                return 0, False, None
            return 0, True, REJECT_STEP_ROUNDED_TO_ZERO
        if res.rejected:
            return qty_out, False, res.reject_reason
        if qty_out == 0 and abs(notional_d) > Decimal("1e-12") and instrument in rolled_from:
            roll_carry_sides[instrument] = "buy" if notional_d > 0 else "sell"
        return qty_out, False, None

    def size_target_lots(self, **kwargs: Any) -> Tuple[QtyNum, bool]:
        """Backward-compatible wrapper returning ``(lots, floored_to_zero_nonroll)``."""
        qty, floored, _ = self.size_target_order(**kwargs)
        return qty, floored
