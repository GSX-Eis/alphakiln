"""Pure in-memory futures account ledger and position state machine."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional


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
    lots: int
    multiplier: float
    margin_rate: float
    avg_entry_price: float
    last_mark_price: float
    entry_cost: float = 0.0
    entry_timestamp: Any = None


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
        return sum(
            float(pos.lots) * (pos.last_mark_price - pos.avg_entry_price) * pos.multiplier
            for pos in self.positions.values()
        )

    def fee_rate_for(self, delta_lots: int) -> float:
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
        requested_delta_lots: int,
        multiplier: float,
        price: Optional[float],
        reason: str,
        status: str,
        current_lots: int,
    ) -> None:
        """Record a rejected or deferred order attempt without mutating positions."""
        self.blocked_order_events.append(
            {
                "timestamp": dt,
                "instrument_id": inst,
                "contract": contract,
                "order_type": order_type,
                "side": side,
                "requested_delta_lots": int(requested_delta_lots),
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
        delta_lots: int,
        multiplier: float,
        price: float,
        fee_cost: float,
        order_type: str,
        resulting_lots: int,
    ) -> None:
        """Append a filled order and log row and accumulate transaction fees."""
        side = "Buy" if delta_lots > 0 else "Sell"
        abs_lots = abs(int(delta_lots))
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
                "Signed Lots": int(delta_lots),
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
            self.equity += float(pos_obj.lots) * (px - pos_obj.last_mark_price) * pos_obj.multiplier
            pos_obj.last_mark_price = px

    def open_or_increase(
        self,
        *,
        dt: Any,
        instrument: str,
        contract: str,
        target_lots: int,
        price: float,
        multiplier: float,
        margin_rate: float,
        order_type: str = "REBALANCE",
    ) -> float:
        """Open a new position or increase an existing same-direction position."""
        px = float(price)
        mult = float(multiplier)
        mr = float(margin_rate)
        tgt_lots = int(target_lots)
        pos_existing = self.positions.get(instrument)
        cur_lots = pos_existing.lots if pos_existing is not None else 0
        delta_lots = tgt_lots - cur_lots
        if delta_lots == 0:
            return 0.0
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
            if cur_lots * tgt_lots <= 0 or abs(tgt_lots) <= abs(cur_lots):
                raise ValueError(
                    f"open_or_increase requires same-side strictly larger lots for {instrument!r}: "
                    f"current={cur_lots}, target={tgt_lots}"
                )

        cost = float(abs(delta_lots)) * px * mult * self.fee_rate_for(delta_lots)
        if pos_existing is not None:
            self.mark_position(instrument, px)
        self.equity -= cost
        self._cash -= cost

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
        if instrument in self.positions:
            pos_obj = self.positions[instrument]
            old_abs = abs(pos_obj.lots)
            new_abs = abs(tgt_lots)
            pos_obj.avg_entry_price = (
                pos_obj.avg_entry_price * old_abs + px * abs(delta_lots)
            ) / float(new_abs)
            pos_obj.lots = tgt_lots
            pos_obj.concrete_instrument_id = contract
            pos_obj.multiplier = mult
            pos_obj.margin_rate = mr
            pos_obj.entry_cost += cost
            pos_obj.last_mark_price = px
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
            )
        return cost

    def close_position(
        self,
        *,
        dt: Any,
        instrument: str,
        close_lots: int,
        exit_price: float,
        order_type: str,
    ) -> float:
        """Close ``close_lots`` (partial or full) of ``instrument`` and settle realized PnL."""
        pos_obj = self.positions[instrument]
        abs_close = abs(int(close_lots))
        abs_held = abs(int(pos_obj.lots))
        if not (0 < abs_close <= abs_held):
            raise ValueError(
                f"close_lots magnitude must be in (0, {abs_held}] for {instrument!r}, got {close_lots}"
            )
        px = float(exit_price)
        sign_held = 1 if pos_obj.lots > 0 else -1
        if px != pos_obj.last_mark_price:
            self.equity += float(sign_held * abs_close) * (px - pos_obj.last_mark_price) * pos_obj.multiplier

        notional = float(abs_close) * px * pos_obj.multiplier
        fee_rate = (self.sell_cost_rate if pos_obj.lots > 0 else self.buy_cost_rate) + self.slippage
        close_cost = notional * fee_rate
        self.equity -= close_cost

        frac = float(abs_close) / float(abs_held)
        alloc_entry_cost = pos_obj.entry_cost * frac
        gross_pnl = float(sign_held * abs_close) * (px - pos_obj.avg_entry_price) * pos_obj.multiplier
        self._cash += gross_pnl - close_cost
        net_pnl = gross_pnl - alloc_entry_cost - close_cost

        delta_lots = -sign_held * abs_close
        remaining_lots = pos_obj.lots + delta_lots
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
                "Direction": "Long" if pos_obj.lots > 0 else "Short",
                "Lots": abs_close,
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
        if remaining_lots == 0:
            del self.positions[instrument]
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
                    "Lots": abs(int(pos_obj.lots)),
                    "Contract Multiplier": pos_obj.multiplier,
                    "Entry Price": pos_obj.avg_entry_price,
                    "Exit Price": pos_obj.last_mark_price,
                    "PnL": unrealized,
                    "Fees": pos_obj.entry_cost,
                    "Status": "Open",
                    "Reason": "MARK_TO_MARKET",
                }
            )
