"""Minimal example native Nautilus strategy: chase passive leg after active fill."""

from __future__ import annotations

import math
from typing import Any

from nautilus_trader.model import enums as ne
from nautilus_trader.model.data import TradeTick
from nautilus_trader.model.events import OrderFilled
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy, StrategyConfig

_SIDE_MAP = {"BUY": ne.OrderSide.BUY, "SELL": ne.OrderSide.SELL}
_QTY_EPS = 1e-12


def _side(raw: Any, label: str) -> ne.OrderSide:
    if (key := str(raw).strip().upper()) not in _SIDE_MAP:
        raise ValueError(f"{label} must be 'BUY' or 'SELL', got {raw!r}")
    return _SIDE_MAP[key]


class ActivePassiveChaseStrategy(Strategy):
    """Submits an active leg order on first joint open; chases passive leg on active fill."""

    def __init__(self, ctx: dict[str, Any], params: dict[str, Any]) -> None:
        super().__init__(StrategyConfig())
        self._ctx = ctx
        self._active = str(params.get("active_contract") or "").strip()
        self._passive = str(params.get("passive_contract") or "").strip()
        if not self._active or not self._passive or self._active == self._passive:
            raise ValueError("params must specify distinct non-empty 'active_contract' and 'passive_contract'")
        if self._active not in ctx["c2id"] or self._passive not in ctx["c2id"]:
            raise ValueError(f"Unknown contract in params: active={self._active!r}, passive={self._passive!r}")
        raw_qty = params.get("qty", 1)
        if isinstance(raw_qty, bool) or not isinstance(raw_qty, (int, float)) or not math.isfinite(float(raw_qty)) or float(raw_qty) <= 0.0:
            raise ValueError(f"qty must be a positive finite number, got {raw_qty!r}")
        self._qty, self._active_side = float(raw_qty), _side(params.get("active_side", "BUY"), "active_side")
        default_passive = "SELL" if self._active_side == ne.OrderSide.BUY else "BUY"
        self._passive_side = _side(params.get("passive_side", default_passive), "passive_side")
        sg = params.get("spread_group_id")
        self._sg_id = str(sg).strip() if sg not in (None, "") else None
        self._active_leg = str(params.get("active_leg_id") or "active").strip() or "active"
        self._passive_leg = str(params.get("passive_leg_id") or "passive").strip() or "passive"
        self._batch_ts: int | None = None
        self._batch_opens: dict[str, float] = {}
        self._opens_by_ts: dict[int, dict[str, float]] = {}
        self._pending: dict[str, tuple[str | None, str | None, int, bool]] = {}
        self._remaining: dict[str, float] = {}
        self._active_filled: dict[str, float] = {}
        self._submitted = False
        self.rejected_orders = ctx["rejected_orders"]
        self.runtime_error: str | None = None

    def on_start(self) -> None:
        for iid in self._ctx["id2c"]:
            self.subscribe_trade_ticks(iid)
            if self._ctx.get("l2_enabled"):
                self.subscribe_order_book_deltas(iid, ne.BookType.L2_MBP)

    def _make_qty(self, cid: str, qty: float) -> Quantity:
        if (fn := self._ctx.get("make_qty")) is not None:
            return fn(cid, qty)
        prec = int(self._ctx.get("size_precisions", {}).get(cid, 0))
        return Quantity.from_str(f"{abs(float(qty)):.{prec}f}")

    def _submit(self, cid: str, side: ne.OrderSide, qty: float, ts_ns: int, px: float, leg: str, active: bool) -> None:
        if not self._ctx["check_price_limit"](cid, side == ne.OrderSide.BUY, px):
            return
        order_qty = self._make_qty(cid, qty)
        eff_qty = float(order_qty.as_double())
        if eff_qty <= _QTY_EPS:
            return
        order = self.order_factory.market(self._ctx["c2id"][cid], side, order_qty, ne.TimeInForce.IOC)
        oid = str(order.client_order_id)
        self._pending[oid] = (leg, self._sg_id, ts_ns, active)
        self._remaining[oid] = eff_qty
        if active:
            self._active_filled[oid] = 0.0
        self.submit_order(order)

    def _finalize_order(self, oid: str) -> None:
        meta = self._pending.pop(oid, None)
        self._remaining.pop(oid, None)
        cum = self._active_filled.pop(oid, 0.0)
        if meta is not None and meta[3] and cum > _QTY_EPS:
            if (p_px := self._opens_by_ts.get(meta[2], {}).get(self._passive)) is not None:
                self._submit(self._passive, self._passive_side, cum, meta[2], p_px, self._passive_leg, False)

    def on_trade_tick(self, tick: TradeTick) -> None:
        cid, ts_ns, px = self._ctx["id2c"][tick.instrument_id], int(tick.ts_event), float(tick.price.as_double())
        if ts_ns != self._batch_ts:
            self._batch_ts, self._batch_opens = ts_ns, {}
        self._batch_opens[cid] = px
        if len(self._batch_opens) < self._ctx["open_count"]():
            return
        opens = self._opens_by_ts[ts_ns] = dict(self._batch_opens)
        if not self._submitted and self._active in opens and self._passive in opens:
            self._submitted = True
            self._submit(self._active, self._active_side, self._qty, ts_ns, opens[self._active], self._active_leg, True)

    def on_order_filled(self, event: OrderFilled) -> None:
        oid = str(event.client_order_id)
        if (meta := self._pending.get(oid)) is None:
            if self._ctx["is_fallback_settlement"](event):
                return
            cid = self._ctx["id2c"][event.instrument_id]
            self.runtime_error = f"unexpected_fill: contract={cid!r} ts_ns={int(event.ts_event)} order={oid}"
            raise RuntimeError(self.runtime_error)
        leg, sg, _, is_active = meta
        self._ctx["register_attribution"](event.client_order_id, leg, sg)
        filled = float(event.last_qty.as_double())
        if is_active:
            self._active_filled[oid] = self._active_filled.get(oid, 0.0) + filled
        rem = self._remaining.get(oid, filled) - filled
        if rem <= _QTY_EPS:
            self._finalize_order(oid)
        else:
            self._remaining[oid] = rem

    def on_order_canceled(self, event: Any) -> None: self._finalize_order(str(event.client_order_id))
    def on_order_rejected(self, event: Any) -> None: self._finalize_order(str(event.client_order_id))
    def on_order_denied(self, event: Any) -> None: self._finalize_order(str(event.client_order_id))
    def on_order_expired(self, event: Any) -> None: self._finalize_order(str(event.client_order_id))
