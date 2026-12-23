"""Pure in-memory futures account ledger and position state machine."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
import math
from numbers import Integral
from typing import Any, Dict, List, Optional

from utils.slots.contracts import to_decimal

QtyNum = int | float


def _as_qty(val: Decimal, *, prefer_int: bool) -> QtyNum:
    return int(val) if (prefer_int and val == int(val)) else float(val)


def _neumaier_add(total: float, comp: float, val: float) -> tuple[float, float]:
    """Compensated floating-point addition preventing drift across many small terms."""
    t = total + val
    comp += (total - t) + val if abs(total) >= abs(val) else (val - t) + total
    return t, comp


def scale_maintenance_margin_rate(
    *,
    initial_margin_rate: float,
    base_margin_rate: float,
    maintenance_margin_rate: Optional[float],
) -> Optional[float]:
    """Scale global maintenance margin rate proportionally to a contract's initial rate."""
    if maintenance_margin_rate is None:
        return None
    maint = float(maintenance_margin_rate)
    init_mr = float(initial_margin_rate)
    base_mr = float(base_margin_rate)
    if init_mr == base_mr:
        return maint
    return min(init_mr, maint * (init_mr / base_mr))


@dataclass
class OpenPosition:
    """Open concrete-contract futures position tracked by ``FuturesAccountLedger``."""

    instrument_id: str
    concrete_instrument_id: str
    lots: QtyNum
    multiplier: float
    margin_rate: float
    avg_entry_price: float
    last_mark_price: float
    entry_cost: float = 0.0
    entry_timestamp: Any = None
    signed_cost_basis: float | None = None

    def __post_init__(self) -> None:
        if self.signed_cost_basis is None:
            self.signed_cost_basis = float(self.lots) * float(self.avg_entry_price) * float(self.multiplier)


class FuturesAccountLedger:
    """Pure in-memory state machine for contract-level futures account accounting."""

    def __init__(
        self,
        *,
        init_cash: float,
        buy_cost_rate: float = 0.0,
        sell_cost_rate: float = 0.0,
        slippage: float = 0.0,
        base_margin_rate: float = 1.0,
        maintenance_margin_rate: Optional[float] = None,
    ) -> None:
        init_val = float(init_cash)
        if not math.isfinite(init_val):
            raise ValueError(f"init_cash must be finite, got {init_cash!r}")
        base_mr = float(base_margin_rate)
        if not math.isfinite(base_mr) or base_mr <= 0.0:
            raise ValueError(f"base_margin_rate must be positive finite, got {base_margin_rate!r}")
        if maintenance_margin_rate is not None:
            maint_val = float(maintenance_margin_rate)
            if not math.isfinite(maint_val) or maint_val <= 0.0:
                raise ValueError(
                    f"maintenance_margin_rate must be positive finite, got {maintenance_margin_rate!r}"
                )
            self.maintenance_margin_rate: Optional[float] = maint_val
        else:
            self.maintenance_margin_rate = None

        self.init_cash = init_val
        self.equity = init_val
        self._cash = init_val
        self._realized_sum: float = 0.0
        self._realized_comp: float = 0.0
        self._fee_sum: float = 0.0
        self._fee_comp: float = 0.0
        self.buy_cost_rate = max(float(buy_cost_rate), 0.0)
        self.sell_cost_rate = max(float(sell_cost_rate), 0.0)
        self.slippage = max(float(slippage), 0.0)
        self.base_margin_rate = base_mr

        self.positions: Dict[str, OpenPosition] = {}
        self.order_rows: List[Dict[str, Any]] = []
        self.trade_rows: List[Dict[str, Any]] = []
        self.log_rows: List[Dict[str, Any]] = []
        self.blocked_order_events: List[Dict[str, Any]] = []
        self.order_counter: int = 0
        self.total_transaction_cost: float = 0.0

    @property
    def cash(self) -> float:
        """Realized cash balance (``equity == cash + unrealized_pnl``)."""
        return self._cash

    @property
    def unrealized_pnl(self) -> float:
        """Gross mark-to-market unrealized PnL across open positions."""
        return math.fsum(
            float(pos.lots) * pos.last_mark_price * pos.multiplier
            - (
                pos.signed_cost_basis
                if pos.signed_cost_basis is not None
                else float(pos.lots) * pos.avg_entry_price * pos.multiplier
            )
            for pos in self.positions.values()
        )

    def _sync_balances(self) -> None:
        """Recompute cash and equity from compensated components to avoid balance-scale drift."""
        self.total_transaction_cost = self._fee_sum + self._fee_comp
        self._cash = self.init_cash + math.fsum(
            (self._realized_sum, self._realized_comp, -self._fee_sum, -self._fee_comp)
        )
        self.equity = self.init_cash + math.fsum(
            (self._realized_sum, self._realized_comp, -self._fee_sum, -self._fee_comp, self.unrealized_pnl)
        )

    def fee_rate_for(self, delta_lots: QtyNum) -> float:
        """Return total transaction cost rate (commission + slippage) for signed ``delta_lots``."""
        return (self.buy_cost_rate if delta_lots > 0 else self.sell_cost_rate) + self.slippage

    def record_blocked_order(
        self,
        *,
        dt: Any,
        inst: str,
        contract: str,
        order_type: str,
        side: str,
        requested_delta_lots: QtyNum,
        multiplier: float,
        price: Optional[float],
        reason: str,
        status: str,
        current_lots: QtyNum,
    ) -> None:
        """Record a rejected or deferred order attempt without mutating positions."""
        req_q = int(requested_delta_lots) if isinstance(requested_delta_lots, Integral) else float(requested_delta_lots)
        self.blocked_order_events.append(
            {
                "timestamp": dt,
                "instrument_id": inst,
                "contract": contract,
                "order_type": order_type,
                "side": side,
                "requested_delta_lots": req_q,
                "reason": reason,
                "status": status,
            }
        )
        self.log_rows.append(
            {
                "Timestamp": dt,
                "Column": inst,
                "Result Status": "Rejected",
                "Request Size": float(requested_delta_lots) * float(multiplier),
                "Position": float(current_lots) * float(multiplier),
                "Val Price": float(price) if price is not None else 0.0,
                "Reason": f"{order_type}:{reason}",
            }
        )

    def record_order(
        self,
        *,
        dt: Any,
        inst: str,
        contract: str,
        delta_lots: QtyNum,
        multiplier: float,
        price: float,
        fee_cost: float,
        order_type: str,
        resulting_lots: QtyNum,
    ) -> None:
        """Append a filled order and log row and accumulate transaction fees."""
        side = "Buy" if delta_lots > 0 else "Sell"
        signed_q = int(delta_lots) if isinstance(delta_lots, Integral) else float(delta_lots)
        abs_lots = abs(signed_q)
        units = float(abs_lots) * float(multiplier)
        self.total_transaction_cost += float(fee_cost)
        self.order_rows.append(
            {
                "Order Id": self.order_counter,
                "Column": inst,
                "Timestamp": dt,
                "Side": side,
                "Size": units,
                "Price": float(price),
                "Fees": float(fee_cost),
                "Lots": abs_lots,
                "Signed Lots": signed_q,
                "Contract Multiplier": float(multiplier),
                "Concrete Instrument": contract,
                "Order Type": order_type,
            }
        )
        self.log_rows.append(
            {
                "Timestamp": dt,
                "Column": inst,
                "Result Status": "Filled",
                "Request Size": float(delta_lots) * float(multiplier),
                "Position": float(resulting_lots) * float(multiplier),
                "Val Price": float(price),
                "Reason": order_type,
            }
        )
        self.order_counter += 1

    def mark_position(self, instrument: str, mark_price: float) -> None:
        """Mark an existing open position to ``mark_price`` and update ``equity``."""
        pos_obj = self.positions.get(instrument)
        if pos_obj is None:
            return
        px = float(mark_price)
        if px != pos_obj.last_mark_price:
            pos_obj.last_mark_price = px
            self._sync_balances()

    def open_or_increase(
        self,
        *,
        dt: Any,
        instrument: str,
        contract: str,
        target_lots: QtyNum,
        price: float,
        multiplier: float,
        margin_rate: float,
        order_type: str = "REBALANCE",
    ) -> float:
        """Open a new position or increase an existing same-direction position."""
        px, mult, mr = float(price), float(multiplier), float(margin_rate)
        pos_existing = self.positions.get(instrument)
        cur_lots: QtyNum = pos_existing.lots if pos_existing is not None else 0
        prefer_int = isinstance(target_lots, Integral) and isinstance(cur_lots, Integral)
        cur_dec, tgt_dec = to_decimal(cur_lots), to_decimal(target_lots)
        delta_dec = tgt_dec - cur_dec
        if delta_dec == 0:
            return 0.0
        tgt_lots = _as_qty(tgt_dec, prefer_int=prefer_int)
        delta_lots = _as_qty(delta_dec, prefer_int=prefer_int)
        if pos_existing is not None:
            if pos_existing.concrete_instrument_id != contract:
                raise ValueError(
                    f"Cannot increase open position {instrument!r} across contracts "
                    f"({pos_existing.concrete_instrument_id!r} -> {contract!r}); close old contract first"
                )
            if not math.isclose(pos_existing.multiplier, mult, rel_tol=0.0, abs_tol=1e-12):
                raise ValueError(
                    f"Cannot change contract multiplier on open position {instrument!r}: "
                    f"{pos_existing.multiplier} -> {mult}"
                )
            if cur_dec * tgt_dec <= 0 or abs(tgt_dec) <= abs(cur_dec):
                raise ValueError(
                    f"open_or_increase requires same-side strictly larger lots for {instrument!r}: "
                    f"current={cur_lots}, target={target_lots}"
                )

        cost = float(abs(delta_dec)) * px * mult * self.fee_rate_for(delta_lots)
        self._fee_sum, self._fee_comp = _neumaier_add(self._fee_sum, self._fee_comp, cost)

        self.record_order(
            dt=dt,
            inst=instrument,
            contract=contract,
            delta_lots=delta_lots,
            multiplier=mult,
            price=px,
            fee_cost=cost,
            order_type=order_type,
            resulting_lots=tgt_lots,
        )
        add_basis = float(delta_dec) * px * mult
        if instrument in self.positions:
            pos_obj = self.positions[instrument]
            old_abs, new_abs = float(abs(cur_dec)), float(abs(tgt_dec))
            pos_obj.avg_entry_price = (
                pos_obj.avg_entry_price * old_abs + px * float(abs(delta_dec))
            ) / new_abs
            pos_obj.lots = tgt_lots
            pos_obj.concrete_instrument_id = contract
            pos_obj.multiplier = mult
            pos_obj.margin_rate = mr
            pos_obj.entry_cost += cost
            pos_obj.last_mark_price = px
            prev_basis = (
                pos_obj.signed_cost_basis
                if pos_obj.signed_cost_basis is not None
                else float(cur_dec) * pos_obj.avg_entry_price * mult
            )
            pos_obj.signed_cost_basis = prev_basis + add_basis
        else:
            self.positions[instrument] = OpenPosition(
                instrument_id=instrument,
                concrete_instrument_id=contract,
                lots=tgt_lots,
                multiplier=mult,
                margin_rate=mr,
                avg_entry_price=px,
                last_mark_price=px,
                entry_cost=cost,
                entry_timestamp=dt,
                signed_cost_basis=add_basis,
            )
        self._sync_balances()
        return cost

    def close_position(
        self,
        *,
        dt: Any,
        instrument: str,
        close_lots: QtyNum,
        exit_price: float,
        order_type: str,
    ) -> float:
        """Close ``close_lots`` (partial or full) of ``instrument`` and settle realized PnL."""
        pos_obj = self.positions[instrument]
        prefer_int = isinstance(pos_obj.lots, Integral) and isinstance(close_lots, Integral)
        held_dec = to_decimal(pos_obj.lots)
        abs_close_dec, abs_held_dec = abs(to_decimal(close_lots)), abs(held_dec)
        if not (0 < abs_close_dec <= abs_held_dec):
            raise ValueError(
                f"close_lots magnitude must be in (0, {abs_held_dec}] for {instrument!r}, got {close_lots}"
            )
        px = float(exit_price)
        sign_held = Decimal(1) if held_dec > 0 else Decimal(-1)
        signed_close_f = float(sign_held * abs_close_dec)

        notional = float(abs_close_dec) * px * pos_obj.multiplier
        fee_rate = (self.sell_cost_rate if held_dec > 0 else self.buy_cost_rate) + self.slippage
        close_cost = notional * fee_rate

        frac = float(abs_close_dec / abs_held_dec)
        alloc_entry_cost = pos_obj.entry_cost * frac
        full_basis = (
            pos_obj.signed_cost_basis
            if pos_obj.signed_cost_basis is not None
            else float(held_dec) * pos_obj.avg_entry_price * pos_obj.multiplier
        )
        closed_basis = full_basis if abs_close_dec == abs_held_dec else full_basis * frac
        gross_pnl = signed_close_f * px * pos_obj.multiplier - closed_basis
        self._realized_sum, self._realized_comp = _neumaier_add(self._realized_sum, self._realized_comp, gross_pnl)
        self._fee_sum, self._fee_comp = _neumaier_add(self._fee_sum, self._fee_comp, close_cost)
        net_pnl = gross_pnl - alloc_entry_cost - close_cost

        delta_dec = -sign_held * abs_close_dec
        remaining_dec = held_dec + delta_dec
        delta_lots, remaining_lots = _as_qty(delta_dec, prefer_int=prefer_int), _as_qty(remaining_dec, prefer_int=prefer_int)
        self.record_order(
            dt=dt,
            inst=pos_obj.instrument_id,
            contract=pos_obj.concrete_instrument_id,
            delta_lots=delta_lots,
            multiplier=pos_obj.multiplier,
            price=px,
            fee_cost=close_cost,
            order_type=order_type,
            resulting_lots=remaining_lots,
        )
        self.trade_rows.append(
            {
                "Column": pos_obj.instrument_id,
                "Concrete Instrument": pos_obj.concrete_instrument_id,
                "Entry Timestamp": pos_obj.entry_timestamp,
                "Exit Timestamp": dt,
                "Direction": "Long" if held_dec > 0 else "Short",
                "Lots": _as_qty(abs_close_dec, prefer_int=prefer_int),
                "Contract Multiplier": pos_obj.multiplier,
                "Entry Price": pos_obj.avg_entry_price,
                "Exit Price": px,
                "PnL": net_pnl,
                "Fees": alloc_entry_cost + close_cost,
                "Status": "Closed",
                "Reason": order_type,
            }
        )
        pos_obj.lots = remaining_lots
        pos_obj.entry_cost -= alloc_entry_cost
        pos_obj.signed_cost_basis = full_basis - closed_basis
        if remaining_dec == 0:
            del self.positions[instrument]
        self._sync_balances()
        return close_cost

    def margin_used(self) -> float:
        """Total initial margin occupied by all currently open positions."""
        return sum(
            abs(float(p.lots) * p.last_mark_price * p.multiplier) * p.margin_rate
            for p in self.positions.values()
        )

    def maintenance_margin_rate_for(self, pos: OpenPosition) -> Optional[float]:
        """Effective maintenance margin rate for ``pos``, scaled by its initial margin rate."""
        return scale_maintenance_margin_rate(
            initial_margin_rate=pos.margin_rate,
            base_margin_rate=self.base_margin_rate,
            maintenance_margin_rate=self.maintenance_margin_rate,
        )

    def maintenance_margin_required(self) -> Optional[float]:
        """Total maintenance margin required across open positions, or ``None`` if disabled."""
        if self.maintenance_margin_rate is None:
            return None
        if not self.positions:
            return 0.0
        total = 0.0
        for pos in self.positions.values():
            maint_rate = self.maintenance_margin_rate_for(pos)
            assert maint_rate is not None
            total += abs(pos.lots) * pos.last_mark_price * pos.multiplier * maint_rate
        return total

    def append_open_trade_marks(self, exit_timestamp: Any) -> None:
        """Append ``Status='Open'`` mark-to-market records at simulation end."""
        for inst in sorted(self.positions):
            pos_obj = self.positions[inst]
            unrealized = (
                float(pos_obj.lots)
                * (pos_obj.last_mark_price - pos_obj.avg_entry_price)
                * pos_obj.multiplier
                - pos_obj.entry_cost
            )
            self.trade_rows.append(
                {
                    "Column": pos_obj.instrument_id,
                    "Concrete Instrument": pos_obj.concrete_instrument_id,
                    "Entry Timestamp": pos_obj.entry_timestamp,
                    "Exit Timestamp": exit_timestamp,
                    "Direction": "Long" if pos_obj.lots > 0 else "Short",
                    "Lots": abs(int(pos_obj.lots)) if isinstance(pos_obj.lots, Integral) else abs(float(pos_obj.lots)),
                    "Contract Multiplier": pos_obj.multiplier,
                    "Entry Price": pos_obj.avg_entry_price,
                    "Exit Price": pos_obj.last_mark_price,
                    "PnL": unrealized,
                    "Fees": pos_obj.entry_cost,
                    "Status": "Open",
                    "Reason": "MARK_TO_MARKET",
                }
            )
