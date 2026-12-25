"""Synthetic multi-event perpetual hedge reference strategy for crypto_perp_native.

Execution contracts:
- Intentional single-leg vs committed hedge (``hedge_intended``): a group is hedged iff a distinct
  ``hedge_instrument`` is resolved and ``hedge_ratio > 0``. When ``hedge_intended`` is True, hedge
  entry failures (unknown instrument, missing quote, zero fill, or partial fill below the
  step-quantized target) abort before entry or immediately unwind primary + any partial hedge via
  ``reduce_only=True``, retrying once per subsequent ``on_step`` against live ``group_qtys`` if a
  close order is rejected or partially filled.
- 24/7 midnight liquidation boundary (``00:00:00Z``): on continuous 24/7 calendars (``UTC_24X7`` /
  ``BINANCE_UTC``), session ``D`` close-out liquidations invoke ``on_liquidation`` at ``D+1 00:00Z``
  with ``allow_orders=True`` (except on the final session or non-continuous session breaks where
  ``allow_orders=False`` returns ``reject_reason="session_closed"``). Setting ``closing=True`` and
  retaining any surviving counter-leg ensures automatic unwind on the next active step.
- IOC ``limit_price`` contract: ``PerpContext.submit_order(..., limit_price=...)`` enforces
  Immediate-Or-Cancel price caps (sweeping only qualifying L2 levels with partial fills allowed, or
  returning ``"limit_price_no_fill"``). This strategy intentionally passes ``limit_price=None``
  (market/aggressive sweep) so risk-reducing exits are never blocked by a price cap.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
from numbers import Real
from typing import Any

from tools.backtest_backends.crypto_perp_native.strategy import (
    CryptoPerpStrategy, LiquidationEvent, PerpContext, PitEvent,
)
from utils.slots.contracts import quantize_qty_to_step

_QTY_EPS, _NS_PER_HOUR = 1e-12, 3_600_000_000_000


def _opposite(side: str) -> str:
    return "SELL" if side == "BUY" else "BUY"


def _parse_side(raw: Any, label: str) -> str:
    val = str(raw).strip().upper()
    if val not in ("BUY", "SELL"):
        raise ValueError(f"{label} must be 'BUY' or 'SELL', got {raw!r}")
    return val


def _parse_num(
    raw: Any, label: str, *, pos: bool = False, nonneg: bool = False, max_val: float | None = None, strict_max: bool = False,
) -> float:
    if isinstance(raw, bool) or not isinstance(raw, Real) or not math.isfinite(float(raw)):
        raise ValueError(f"{label} must be a finite number, got {raw!r}")
    v = float(raw)
    if (pos and v <= 0.0) or (nonneg and v < 0.0):
        raise ValueError(f"{label} out of range: {v!r}")
    if max_val is not None and (v >= max_val if strict_max else v > max_val):
        raise ValueError(f"{label} exceeds bound ({max_val!r}): {v!r}")
    return v


def _causal_px(ctx: PerpContext, cid: str, side: str) -> float | None:
    bid, ask = ctx.top_of_book(cid)
    px = ask if side == "BUY" else bid
    if px is None or px <= 0.0:
        px = ctx.mark_price(cid)
    return float(px) if (px is not None and px > 0.0) else None


@dataclass
class _GroupPos:
    primary_cid: str; primary_side: str; primary_qty: float; primary_entry: float; primary_mult: float
    hedge_cid: str | None; hedge_side: str | None; hedge_qty: float; hedge_entry: float; hedge_mult: float
    expiry_ns: int | None; hedge_intended: bool = False; closing: bool = False


class MultiEventHedgeStrategy(CryptoPerpStrategy):
    """Consume PIT events, size legs from fixed initial capital, hedge on a shared perp, and enforce online L2 stop-loss + expiry timers."""

    def __init__(self, params: Mapping[str, Any] | None = None) -> None:
        super().__init__(params)
        raw_h = self.params.get("hedge_instrument")
        self._hedge_cid = str(raw_h).strip() if raw_h is not None and str(raw_h).strip() else None
        self._alloc_frac = _parse_num(self.params.get("allocation_fraction", 1.0 / 6.0), "allocation_fraction", pos=True, max_val=1.0)
        self._hedge_ratio = _parse_num(self.params.get("hedge_ratio", 1.0), "hedge_ratio", nonneg=True)
        self._primary_side = _parse_side(self.params.get("primary_side", "SELL"), "primary_side")
        raw_sl = self.params.get("stop_loss_pct", 0.35)
        self._stop_loss_pct = None if raw_sl is None else _parse_num(raw_sl, "stop_loss_pct", pos=True, max_val=1.0, strict_max=True)
        self._hold_hours = _parse_num(self.params.get("hold_hours", 168.0), "hold_hours", nonneg=True)
        self._active: dict[str, _GroupPos] = {}

    def _stop_triggered(self, ctx: PerpContext, gp: _GroupPos) -> bool:
        if self._stop_loss_pct is None or gp.primary_qty <= _QTY_EPS:
            return False
        p_exit = _causal_px(ctx, gp.primary_cid, _opposite(gp.primary_side))
        entry_notional = gp.primary_qty * gp.primary_entry * gp.primary_mult
        if p_exit is None or entry_notional <= 0.0:
            return False
        p_sign = 1.0 if gp.primary_side == "BUY" else -1.0
        pnl = p_sign * gp.primary_qty * (p_exit - gp.primary_entry) * gp.primary_mult
        if gp.hedge_cid is not None and gp.hedge_side is not None and gp.hedge_qty > _QTY_EPS:
            h_exit = _causal_px(ctx, gp.hedge_cid, _opposite(gp.hedge_side))
            if h_exit is None:
                return False
            h_sign = 1.0 if gp.hedge_side == "BUY" else -1.0
            pnl += h_sign * gp.hedge_qty * (h_exit - gp.hedge_entry) * gp.hedge_mult
        return (pnl / entry_notional) <= -self._stop_loss_pct + 1e-12

    def _close_leg(self, ctx: PerpContext, cid: str, entry_side: str, leg_id: str, gid: str) -> float:
        live_q = abs(ctx.position(cid).group_qtys.get(gid, 0.0))
        if live_q <= _QTY_EPS:
            return 0.0
        ctx.submit_order(cid, _opposite(entry_side), live_q, leg_id=leg_id, spread_group_id=gid, reduce_only=True)
        return abs(ctx.position(cid).group_qtys.get(gid, 0.0))

    def _close_group(self, ctx: PerpContext, gid: str) -> None:
        if (gp := self._active.get(gid)) is None:
            return
        gp.closing = True
        if gp.primary_qty > _QTY_EPS:
            gp.primary_qty = self._close_leg(ctx, gp.primary_cid, gp.primary_side, "primary", gid)
        if gp.hedge_cid is not None and gp.hedge_side is not None and gp.hedge_qty > _QTY_EPS:
            gp.hedge_qty = self._close_leg(ctx, gp.hedge_cid, gp.hedge_side, "hedge", gid)
        if gp.primary_qty <= _QTY_EPS and gp.hedge_qty <= _QTY_EPS:
            self._active.pop(gid, None)

    def _open_event(self, ctx: PerpContext, ev: PitEvent, idx: int) -> None:
        primary_cid = ev.instrument_id
        if not primary_cid:
            return
        gid = ev.event_id or f"evt_{ctx.ts_ns}_{idx}"
        if gid in self._active:
            return
        try:
            p_spec = ctx.instrument_spec(primary_cid)
        except KeyError:
            return
        raw_side = ev.payload.get("side")
        p_side = self._primary_side if (raw_side is None or not str(raw_side).strip()) else _parse_side(raw_side, "side")
        raw_alloc = ev.payload.get("allocation_fraction")
        alloc = self._alloc_frac if raw_alloc is None else _parse_num(raw_alloc, "allocation_fraction", pos=True, max_val=1.0)
        raw_hold = ev.payload.get("hold_hours")
        hold_h = self._hold_hours if raw_hold is None else _parse_num(raw_hold, "hold_hours", nonneg=True)
        hold_ns = int(round(hold_h * _NS_PER_HOUR))
        p_px = _causal_px(ctx, primary_cid, p_side)
        if p_px is None:
            return
        p_qty = (ctx.initial_capital * alloc) / (p_px * p_spec.multiplier)
        if p_qty <= _QTY_EPS:
            return
        raw_h = ev.payload.get("hedge_instrument")
        hedge_cid = (str(raw_h).strip() if raw_h is not None and str(raw_h).strip() else self._hedge_cid)
        hedge_intended = hedge_cid is not None and hedge_cid != primary_cid and self._hedge_ratio > 0.0
        h_spec = None
        h_side: str | None = None
        if hedge_intended:
            assert hedge_cid is not None
            try:
                h_spec = ctx.instrument_spec(hedge_cid)
            except KeyError:
                return
            h_side = _opposite(p_side)
            if _causal_px(ctx, hedge_cid, h_side) is None:
                return
        res_p = ctx.submit_order(primary_cid, p_side, p_qty, leg_id="primary", spread_group_id=gid)
        if res_p.filled_qty <= _QTY_EPS or res_p.avg_price <= 0.0:
            return
        live_p = abs(ctx.position(primary_cid).group_qtys.get(gid, 0.0))
        if live_p <= _QTY_EPS:
            return
        h_qty, h_entry, h_mult = 0.0, 0.0, 1.0
        if hedge_intended:
            assert hedge_cid is not None and h_spec is not None and h_side is not None
            h_mult = h_spec.multiplier
            h_px = _causal_px(ctx, hedge_cid, h_side)
            h_req, h_target = 0.0, 0.0
            if h_px is not None:
                h_req = (res_p.filled_qty * res_p.avg_price * p_spec.multiplier * self._hedge_ratio) / (h_px * h_mult)
                h_target = (
                    float(quantize_qty_to_step(h_req, h_spec.qty_step, rounding="floor"))
                    if h_spec.qty_step > 0.0 else h_req
                )
            res_h = (
                ctx.submit_order(hedge_cid, h_side, h_req, leg_id="hedge", spread_group_id=gid)
                if (h_px is not None and h_target > _QTY_EPS) else None
            )
            live_h = abs(ctx.position(hedge_cid).group_qtys.get(gid, 0.0))
            hedge_ok = (
                res_h is not None and res_h.filled_qty > _QTY_EPS and res_h.avg_price > 0.0
                and res_h.filled_qty + _QTY_EPS >= h_target and live_h + _QTY_EPS >= h_target
            )
            if not hedge_ok:
                self._active[gid] = _GroupPos(
                    primary_cid, p_side, live_p, res_p.avg_price, p_spec.multiplier,
                    hedge_cid, h_side, live_h, (res_h.avg_price if (res_h is not None and live_h > _QTY_EPS) else 0.0),
                    h_mult, None, hedge_intended=True, closing=True,
                )
                self._close_group(ctx, gid)
                return
            assert res_h is not None
            h_qty, h_entry = live_h, res_h.avg_price
        expiry_ns = (ctx.ts_ns + hold_ns) if hold_ns > 0 else None
        if expiry_ns is not None:
            ctx.schedule_timer(expiry_ns)
        self._active[gid] = _GroupPos(
            primary_cid, p_side, live_p, res_p.avg_price, p_spec.multiplier,
            hedge_cid if hedge_intended else None, h_side if hedge_intended else None,
            h_qty, h_entry, h_mult, expiry_ns, hedge_intended=hedge_intended,
        )

    def on_liquidation(self, ctx: PerpContext, event: LiquidationEvent) -> None:
        for gid in sorted(list(self._active)):
            gp = self._active[gid]
            hit = False
            if gp.primary_cid == event.instrument_id:
                gp.primary_qty, hit = 0.0, True
            if gp.hedge_cid == event.instrument_id:
                gp.hedge_qty, hit = 0.0, True
            if not hit:
                continue
            gp.closing = True
            if gp.primary_qty > _QTY_EPS:
                gp.primary_qty = self._close_leg(ctx, gp.primary_cid, gp.primary_side, "primary", gid)
            if gp.hedge_cid is not None and gp.hedge_side is not None and gp.hedge_qty > _QTY_EPS:
                gp.hedge_qty = self._close_leg(ctx, gp.hedge_cid, gp.hedge_side, "hedge", gid)
            if gp.primary_qty <= _QTY_EPS and gp.hedge_qty <= _QTY_EPS:
                self._active.pop(gid, None)

    def on_step(self, ctx: PerpContext) -> None:
        for gid in sorted(list(self._active)):
            gp = self._active[gid]
            gp.primary_qty = abs(ctx.position(gp.primary_cid).group_qtys.get(gid, 0.0))
            if gp.hedge_cid is not None:
                gp.hedge_qty = abs(ctx.position(gp.hedge_cid).group_qtys.get(gid, 0.0))
            if gp.primary_qty <= _QTY_EPS and gp.hedge_qty <= _QTY_EPS:
                self._active.pop(gid, None)
                continue
            orphan = (gp.primary_qty <= _QTY_EPS and gp.hedge_qty > _QTY_EPS) or (
                gp.hedge_intended and gp.hedge_qty <= _QTY_EPS and gp.primary_qty > _QTY_EPS
            )
            expired = gp.expiry_ns is not None and ctx.ts_ns >= gp.expiry_ns
            if gp.closing or orphan or expired or self._stop_triggered(ctx, gp):
                self._close_group(ctx, gid)
        opens: list[tuple[int, PitEvent]] = []
        for idx, ev in enumerate(ctx.events):
            act = str(ev.payload.get("action") or "OPEN").strip().upper()
            if act == "CLOSE":
                if ev.event_id:
                    self._close_group(ctx, ev.event_id)
            elif act == "OPEN":
                opens.append((idx, ev))
        for idx, ev in opens:
            self._open_event(ctx, ev, idx)


__all__ = ["MultiEventHedgeStrategy"]
