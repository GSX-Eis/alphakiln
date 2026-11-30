"""Single-source-of-truth roll sizing and target lot conversion for futures execution."""

from __future__ import annotations

from collections.abc import Callable, Mapping
import math
from typing import Any, Dict, Literal, Optional, Tuple

from utils.slots.contracts import InstrumentSpec

from .ledger import OpenPosition


def round_contract_lots(
    target_notional: float,
    exec_price: float,
    contract_multiplier: float,
    lot_size: int = 1,
    lot_rounding: Literal["floor", "nearest"] = "floor",
) -> int:
    """Convert signed ``target_notional`` into integer lots aligned to ``lot_size``."""
    if (
        not math.isfinite(target_notional)
        or not math.isfinite(exec_price)
        or exec_price <= 0.0
        or not math.isfinite(contract_multiplier)
        or contract_multiplier <= 0.0
        or lot_size < 1
    ):
        return 0
    if abs(target_notional) <= 1e-12:
        return 0
    raw_units = target_notional / (exec_price * contract_multiplier)
    sign = 1 if raw_units >= 0.0 else -1
    abs_lot_units = abs(raw_units) / float(lot_size)
    if lot_rounding == "floor":
        n_lots = math.floor(abs_lot_units + 1e-12)
    elif lot_rounding == "nearest":
        n_lots = int(round(abs_lot_units))
    else:
        raise ValueError(f"Unsupported lot_rounding: {lot_rounding!r}")
    return int(sign * n_lots * lot_size)


def compute_roll_carry_lots(
    *,
    roll_rec: Mapping[str, Any],
    from_spec: InstrumentSpec,
    to_spec: InstrumentSpec,
    exec_price_new: Optional[float],
    roll_sizing: str,
    lot_rounding: str,
) -> int:
    """Compute target carry lots on ``C_new`` from a closed ``C_old`` roll record."""
    old_lots = int(roll_rec["closed_lots"])
    if roll_sizing == "same_lots":
        sign = 1 if old_lots >= 0 else -1
        aligned_lots = (abs(old_lots) // to_spec.lot_size) * to_spec.lot_size
        return sign * aligned_lots
    # Keep nonzero intended lots via close_price when C_new lacks a bar so validation records open_blocked.
    ref_px = exec_price_new if exec_price_new is not None else float(roll_rec["close_price"])
    old_notional = (
        float(old_lots)
        * float(roll_rec["close_price"])
        * float(from_spec.contract_multiplier)
    )
    return round_contract_lots(
        old_notional,
        ref_px,
        to_spec.contract_multiplier,
        to_spec.lot_size,
        lot_rounding,  # type: ignore[arg-type]
    )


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
    ) -> int:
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
    ) -> int:
        """Resolve desired lots for a carried roll or held position, recording roll side."""
        if instrument in rolled_from:
            roll_rec = rolled_from[instrument]
            roll_carry_sides[instrument] = explicit_side or (
                "buy" if int(roll_rec["closed_lots"]) > 0 else "sell"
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

    def size_target_lots(
        self,
        *,
        instrument: str,
        contract: str,
        target_notional: float,
        exec_price: float,
        rolled_from: Mapping[str, Mapping[str, Any]],
        roll_carry_sides: Dict[str, str],
        notional_cap: Optional[float] = None,
    ) -> Tuple[int, bool]:
        """Round ``target_notional`` to contract lots and track zero-carry roll intent.

        Returns ``(lots, floored_to_zero_nonroll)`` where ``floored_to_zero_nonroll``
        signals a non-roll instrument whose non-zero target rounded to 0 lots.
        """
        spec = self._get_spec(contract)
        lots = round_contract_lots(
            target_notional,
            exec_price,
            spec.contract_multiplier,
            spec.lot_size,
            self.lot_rounding,
        )
        if (
            notional_cap is not None
            and abs(lots) * exec_price * spec.contract_multiplier > notional_cap
        ):
            lots = round_contract_lots(
                math.copysign(notional_cap, lots),
                exec_price,
                spec.contract_multiplier,
                spec.lot_size,
            )
            if abs(lots) * exec_price * spec.contract_multiplier > notional_cap:
                lots -= spec.lot_size if lots > 0 else -spec.lot_size
        if lots == 0 and abs(target_notional) > 1e-12:
            if instrument in rolled_from:
                roll_carry_sides[instrument] = "buy" if target_notional > 0.0 else "sell"
                return 0, False
            return 0, True
        return lots, False
