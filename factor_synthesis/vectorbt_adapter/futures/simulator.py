"""Contract-level futures portfolio simulation loop and step orchestrators."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
import logging
import math
from numbers import Integral
from typing import Any, Dict, List, Literal, Mapping, Optional, Set, Tuple, Union

import numpy as np
import pandas as pd

from utils.slots.contracts import (
    InstrumentSpec, MarketSlot, REJECT_BELOW_MIN_NOTIONAL, REJECT_BELOW_MIN_QTY,
    UNSUPPORTED_INSTRUMENT_KINDS, UNSUPPORTED_PNL_MODELS, quantize_qty_to_step, to_decimal,
)
from utils.time_axis import Frequency

from .bar_prefetch import FuturesBarPrefetcher, PrefetchedFuturesBars, valid_positive
from .ledger import FuturesAccountLedger, OpenPosition, QtyNum, _as_qty
from .roll_engine import RollSizer, _to_qty_num
from .types import (
    FuturesExecutionConfig,
    FuturesExecutionError,
    FuturesMarginError,
    FuturesPortfolio,
    _FuturesAccountView,
    _FuturesOrderValidator,
)


@dataclass
class _SimContext:
    """Mutable per-run simulation state shared across step orchestrators."""

    all_dates: pd.DatetimeIndex
    instruments: List[str]
    slot: Optional[MarketSlot]
    use_open: bool
    allow_short: bool
    target_value_mode: str
    config: "FuturesExecutionConfig"
    policy: Optional[Any]
    policy_ctx: Optional[Any]
    exposure_by_date: Optional[Dict[Any, float]]
    prefetched: PrefetchedFuturesBars
    validator: Any
    ledger: FuturesAccountLedger
    roll_sizer: RollSizer
    get_spec: Any
    spec_cache: Dict[str, InstrumentSpec]
    init_cash: float
    buy_cost_rate: float
    sell_cost_rate: float
    slippage: float
    vbt_freq: str
    year_freq: Union[str, pd.Timedelta]
    default_field: Literal["open", "close"]

    last_contract_close: Dict[str, float] = field(default_factory=dict)
    pending_sells: Set[str] = field(default_factory=set)
    pending_sell_since: Dict[str, pd.Timestamp] = field(default_factory=dict)
    pending_rolls: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    pending_liquidations: Set[str] = field(default_factory=set)
    decision_portfolio_values: Dict[pd.Timestamp, float] = field(default_factory=dict)
    roll_events: List[Dict[str, Any]] = field(default_factory=list)
    liquidation_events: List[Dict[str, Any]] = field(default_factory=list)
    completed_exit_delays: List[int] = field(default_factory=list)

    margin_clipped_events: int = 0
    lot_floored_to_zero_events: int = 0
    min_notional_rejected_events: int = 0
    missing_execution_bar_count: int = 0
    roll_close_fallback_count: int = 0
    roll_close_blocked_count: int = 0
    roll_open_blocked_count: int = 0
    roll_deferred_count: int = 0
    liquidation_blocked_count: int = 0
    liquidation_deferred_executed_count: int = 0
    blocked_exit_events: int = 0
    blocked_exit_notional: float = 0.0
    strict_position_buys_skipped: int = 0
    total_roll_cost: float = 0.0

    equity_vals: np.ndarray = field(init=False)
    returns_vals: np.ndarray = field(init=False)
    margin_used_vals: np.ndarray = field(init=False)
    margin_util_vals: np.ndarray = field(init=False)
    inst_to_col: Dict[str, int] = field(init=False)
    asset_val_arr: np.ndarray = field(init=False)
    lots_arr: np.ndarray = field(init=False)
    target_weights_arr: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        n_bars = len(self.all_dates)
        n_insts = len(self.instruments)
        self.inst_to_col = {inst: idx for idx, inst in enumerate(self.instruments)}
        self.equity_vals = np.zeros(n_bars, dtype=float)
        self.returns_vals = np.zeros(n_bars, dtype=float)
        self.margin_used_vals = np.zeros(n_bars, dtype=float)
        self.margin_util_vals = np.zeros(n_bars, dtype=float)
        self.asset_val_arr = np.zeros((n_bars, n_insts), dtype=float)
        self.lots_arr = np.zeros((n_bars, n_insts), dtype=float)
        self.target_weights_arr = np.full((n_bars, n_insts), np.nan, dtype=float)

    @property
    def policy_driven(self) -> bool:
        return self.policy is not None

    def exec_price(self, pos: int, inst: str) -> Optional[float]:
        return self.prefetched.exec_price(pos, inst, use_open=self.use_open)

    def block_exit(self, dt_val: Any, inst: str, mark_px: Optional[float]) -> None:
        if inst not in self.pending_sells:
            self.blocked_exit_events += 1
            self.pending_sell_since[inst] = pd.Timestamp(dt_val).normalize()
            pos_obj = self.ledger.positions.get(inst)
            if pos_obj is not None:
                px_val = mark_px if mark_px is not None else pos_obj.last_mark_price
                self.blocked_exit_notional += (
                    abs(pos_obj.lots) * float(px_val) * float(pos_obj.multiplier)
                )
        self.pending_sells.add(inst)

    def finish_exit(self, dt_val: Any, inst: str) -> None:
        started = self.pending_sell_since.pop(inst, None)
        if started is not None:
            self.completed_exit_delays.append(
                max(0, int((pd.Timestamp(dt_val).normalize() - started).days))
            )
        self.pending_sells.discard(inst)

    def cancel_exit(self, inst: str) -> None:
        self.pending_sells.discard(inst)
        self.pending_sell_since.pop(inst, None)

    def is_expired_on_bar(self, bar_idx: int, inst: str, contract: str, dt_val: Any) -> bool:
        spec_held = self.get_spec(contract)
        if spec_held.expiry_date is None:
            return False
        raw_sid = self.prefetched.session_ids.get((bar_idx, inst))
        sess_date: date = (
            pd.Timestamp(str(raw_sid)).date()
            if (raw_sid is not None and str(raw_sid).strip())
            else pd.Timestamp(dt_val).date()
        )
        return sess_date >= spec_held.expiry_date

    def raise_if_expired_close_blocked(
        self,
        *,
        bar_idx: int,
        inst: str,
        held_contract: str,
        target_contract: str,
        dt_val: Any,
        action_label: str,
        reason: str,
    ) -> None:
        if self.is_expired_on_bar(bar_idx, inst, held_contract, dt_val):
            spec_held = self.get_spec(held_contract)
            raw_sid = self.prefetched.session_ids.get((bar_idx, inst))
            sess_date = (
                pd.Timestamp(str(raw_sid)).date()
                if (raw_sid is not None and str(raw_sid).strip())
                else pd.Timestamp(dt_val).date()
            )
            raise FuturesExecutionError(
                f"Cannot {action_label} expired contract (unrecoverable): "
                f"instrument={inst!r}, from_contract={held_contract!r}, "
                f"expiry_date={spec_held.expiry_date.isoformat()}, "
                f"to_contract={target_contract!r}, session_date={sess_date.isoformat()}, "
                f"reason={reason!r}. Close or roll before expiry_date "
                "(e.g., use DaysBeforeExpiry(days>=1))."
            )


def _collect_missing_bars(
    ctx: _SimContext,
    bar_idx: int,
    dt: Any,
    w_row_arr: Optional[np.ndarray],
    price_arr: np.ndarray,
) -> Set[str]:
    missing: Set[str] = set()
    if ctx.slot is None:
        return missing
    for col_idx, inst in enumerate(ctx.instruments):
        exec_px = ctx.exec_price(bar_idx, inst)
        if exec_px is not None:
            continue
        has_pos = inst in ctx.ledger.positions
        if w_row_arr is not None:
            raw_w = float(w_row_arr[col_idx])
            has_target = not math.isnan(raw_w) and (abs(raw_w) > 1e-12 or has_pos)
        else:
            dt_norm = ctx.policy_ctx.norm_bar_fn(dt)  # type: ignore[union-attr]
            has_target = (
                dt_norm in ctx.policy_ctx.rebalance_set  # type: ignore[union-attr]
                or dt_norm in ctx.policy_ctx.skip_liquidation_bars  # type: ignore[union-attr]
                or inst in ctx.pending_sells
            )
        has_signal = valid_positive(price_arr[bar_idx, col_idx]) is not None
        if not (has_pos or has_target or has_signal):
            continue
        c_id = ctx.prefetched.active_contract[(bar_idx, inst)]
        if not ctx.validator.is_mask_tradable(
            bar_idx=bar_idx,
            inst=inst,
            contract=c_id,
            side="hold",
            price=exec_px,
            execution_price_field=ctx.default_field,
        ):
            missing.add(inst)
            continue
        ctx.missing_execution_bar_count += 1
        if ctx.config.missing_execution_bar_policy == "raise":
            raise FuturesExecutionError(
                f"Missing physical execution bar for instrument={inst!r}, "
                f"contract={c_id!r}, bar={dt} (use_open={ctx.use_open})"
            )
        missing.add(inst)
    return missing


def _mark_and_resolve_roll_exits(
    ctx: _SimContext,
    bar_idx: int,
    dt: Any,
    missing_bar_insts: Set[str],
) -> Dict[str, Tuple[Optional[float], bool]]:
    roll_exit_prices: Dict[str, Tuple[Optional[float], bool]] = {}
    for inst in sorted(ctx.ledger.positions):
        pos_obj = ctx.ledger.positions[inst]
        c_cur = ctx.prefetched.active_contract[(bar_idx, inst)]
        if pos_obj.concrete_instrument_id == c_cur:
            if inst not in missing_bar_insts:
                px = ctx.exec_price(bar_idx, inst)
                if px is not None:
                    ctx.ledger.mark_position(inst, px)
            continue

        c_old = pos_obj.concrete_instrument_id
        close_side = "sell" if pos_obj.lots > 0 else "buy"
        roll_px = ctx.prefetched.resolve_roll_close_price(bar_idx, c_old, use_open=ctx.use_open)
        old_mask_ok = ctx.validator.is_mask_tradable(
            bar_idx=bar_idx,
            inst=inst,
            contract=c_old,
            side=close_side,
            price=roll_px,
            execution_price_field=ctx.default_field,
            reduce_only=True,
        )
        used_fallback = False
        if roll_px is None:
            if old_mask_ok and ctx.config.roll_close_fallback_policy == "raise":
                err = ctx.prefetched.roll_close_errors.get((bar_idx, c_old, ctx.default_field))
                msg = (
                    f"Missing physical roll exit bar for instrument={inst!r}, "
                    f"from_contract={c_old!r}, to_contract={c_cur!r}, bar={dt}"
                )
                if err is not None:
                    raise FuturesExecutionError(msg) from err
                raise FuturesExecutionError(msg)
            if not ctx.is_expired_on_bar(bar_idx, inst, c_old, dt):
                if old_mask_ok or ctx.config.roll_close_fallback_policy == "last_close":
                    roll_px = ctx.last_contract_close.get(c_old, pos_obj.last_mark_price)
                    used_fallback = True
                    ctx.roll_close_fallback_count += 1
                else:
                    roll_px = ctx.last_contract_close.get(c_old, pos_obj.last_mark_price)
                    used_fallback = True
        roll_exit_prices[inst] = (roll_px, used_fallback)
        if roll_px is not None:
            ctx.ledger.mark_position(inst, roll_px)
    return roll_exit_prices


def _retry_deferred_liquidations(
    ctx: _SimContext,
    bar_idx: int,
    dt: Any,
    missing_bar_insts: Set[str],
    roll_exit_prices: Mapping[str, Tuple[Optional[float], bool]],
) -> Set[str]:
    attempted: Set[str] = set()
    for inst in sorted(list(ctx.pending_liquidations)):
        if inst not in ctx.ledger.positions:
            ctx.pending_liquidations.discard(inst)
            continue
        attempted.add(inst)
        pos_obj = ctx.ledger.positions[inst]
        c_cur = ctx.prefetched.active_contract[(bar_idx, inst)]
        liq_side = "sell" if pos_obj.lots > 0 else "buy"
        liq_px = (
            roll_exit_prices.get(inst, (None, False))[0]
            if pos_obj.concrete_instrument_id != c_cur
            else (None if inst in missing_bar_insts else ctx.exec_price(bar_idx, inst))
        )
        liq_ok, liq_reason = ctx.validator.validate_order(
            bar_idx=bar_idx,
            inst=inst,
            contract=pos_obj.concrete_instrument_id,
            side=liq_side,
            price=liq_px,
            execution_price_field=ctx.default_field,
            reduce_only=True,
        )
        if liq_ok and liq_px is not None:
            eq_before = float(ctx.ledger.equity)
            closed_lots = pos_obj.lots
            c_closed = pos_obj.concrete_instrument_id
            ctx.ledger.close_position(
                dt=dt,
                instrument=inst,
                close_lots=closed_lots,
                exit_price=liq_px,
                order_type="LIQUIDATION",
            )
            ctx.pending_liquidations.discard(inst)
            ctx.pending_rolls.pop(inst, None)
            ctx.finish_exit(dt, inst)
            ctx.liquidation_deferred_executed_count += 1
            ctx.liquidation_events.append(
                {
                    "timestamp": dt,
                    "equity_before_action": eq_before,
                    "maintenance_margin_required": None,
                    "action": "liquidate",
                    "status": "deferred_executed",
                    "positions": {
                        inst: {
                            "contract": c_closed,
                            "lots": int(closed_lots) if isinstance(closed_lots, Integral) else float(closed_lots),
                            "mark_price": float(liq_px),
                        }
                    },
                    "equity_after_action": float(ctx.ledger.equity),
                }
            )
        else:
            ctx.raise_if_expired_close_blocked(
                bar_idx=bar_idx,
                inst=inst,
                held_contract=pos_obj.concrete_instrument_id,
                target_contract=c_cur,
                dt_val=dt,
                action_label="liquidate",
                reason=liq_reason,
            )
            ctx.liquidation_blocked_count += 1
            ctx.ledger.record_blocked_order(
                dt=dt,
                inst=inst,
                contract=pos_obj.concrete_instrument_id,
                order_type="LIQUIDATION",
                side=liq_side,
                requested_delta_lots=-pos_obj.lots,
                multiplier=pos_obj.multiplier,
                price=liq_px,
                reason=liq_reason,
                status="deferred",
                current_lots=pos_obj.lots,
            )
    return attempted


def _execute_eligible_rolls(
    ctx: _SimContext,
    bar_idx: int,
    dt: Any,
    roll_exit_prices: Mapping[str, Tuple[Optional[float], bool]],
) -> Tuple[Dict[str, Dict[str, Any]], Set[str]]:
    rolled_from: Dict[str, Dict[str, Any]] = {}
    roll_completed_exits: Set[str] = set()
    for inst in sorted(list(ctx.ledger.positions.keys())):
        pos_obj = ctx.ledger.positions[inst]
        c_new = ctx.prefetched.active_contract[(bar_idx, inst)]
        if pos_obj.concrete_instrument_id == c_new or inst in ctx.pending_liquidations:
            continue
        c_old = pos_obj.concrete_instrument_id
        old_lots = pos_obj.lots
        p_old_exec, used_fallback = roll_exit_prices[inst]
        close_side = "sell" if old_lots > 0 else "buy"
        roll_close_ok, roll_close_reason = ctx.validator.validate_order(
            bar_idx=bar_idx,
            inst=inst,
            contract=c_old,
            side=close_side,
            price=p_old_exec,
            execution_price_field=ctx.default_field,
            reduce_only=True,
        )
        if not roll_close_ok or p_old_exec is None:
            ctx.raise_if_expired_close_blocked(
                bar_idx=bar_idx,
                inst=inst,
                held_contract=c_old,
                target_contract=c_new,
                dt_val=dt,
                action_label="roll-close",
                reason=roll_close_reason,
            )
            ctx.roll_close_blocked_count += 1
            if inst not in ctx.pending_rolls:
                ctx.roll_deferred_count += 1
                ctx.pending_rolls[inst] = {
                    "from_contract": c_old,
                    "to_contract": c_new,
                    "since": dt,
                    "deferred_bars": 1,
                }
            else:
                ctx.pending_rolls[inst]["to_contract"] = c_new
                ctx.pending_rolls[inst]["deferred_bars"] = int(
                    ctx.pending_rolls[inst].get("deferred_bars", 0)
                ) + 1
            ctx.ledger.record_blocked_order(
                dt=dt,
                inst=inst,
                contract=c_old,
                order_type="ROLL_CLOSE",
                side=close_side,
                requested_delta_lots=-old_lots,
                multiplier=pos_obj.multiplier,
                price=p_old_exec,
                reason=roll_close_reason,
                status="deferred",
                current_lots=old_lots,
            )
            continue

        was_pending_sell = inst in ctx.pending_sells
        deferred_info = ctx.pending_rolls.pop(inst, None)
        close_cost = ctx.ledger.close_position(
            dt=dt,
            instrument=inst,
            close_lots=old_lots,
            exit_price=p_old_exec,
            order_type="ROLL_CLOSE",
        )
        ctx.total_roll_cost += close_cost
        ctx.finish_exit(dt, inst)
        roll_rec: Dict[str, Any] = {
            "timestamp": dt,
            "instrument_id": inst,
            "from_contract": c_old,
            "to_contract": c_new,
            "closed_lots": int(old_lots) if isinstance(old_lots, Integral) else float(old_lots),
            "close_price": float(p_old_exec),
            "close_cost": float(close_cost),
            "close_price_fallback": bool(used_fallback),
            "opened_lots": 0,
            "open_price": None,
            "open_cost": 0.0,
            "price_gap": None,
            "open_blocked": False,
            "open_block_reason": None,
            "deferred_from": deferred_info["since"] if deferred_info else None,
            "deferred_bars": int(deferred_info["deferred_bars"]) if deferred_info else 0,
        }
        if was_pending_sell:
            roll_rec["pending_exit_completed"] = True
            roll_completed_exits.add(inst)
        else:
            rolled_from[inst] = roll_rec
        ctx.roll_events.append(roll_rec)
    return rolled_from, roll_completed_exits


def _resolve_desired_lots(
    ctx: _SimContext,
    bar_idx: int,
    dt: Any,
    w_row_arr: Optional[np.ndarray],
    missing_bar_insts: Set[str],
    roll_exit_prices: Mapping[str, Tuple[Optional[float], bool]],
    rolled_from: Mapping[str, Dict[str, Any]],
    roll_completed_exits: Set[str],
) -> Tuple[Dict[str, QtyNum], Dict[str, str], Any]:
    roll_carry_sides: Dict[str, str] = {}

    def _carry_or_held(inst_id: str, explicit_side: Optional[str] = None) -> QtyNum:
        px_new = None if inst_id in missing_bar_insts else ctx.exec_price(bar_idx, inst_id)
        return ctx.roll_sizer.resolve_bar_carry_or_held(
            instrument=inst_id,
            active_contract_id=ctx.prefetched.active_contract[(bar_idx, inst_id)],
            exec_price_new=px_new,
            rolled_from=rolled_from,
            positions=ctx.ledger.positions,
            roll_carry_sides=roll_carry_sides,
            explicit_side=explicit_side,
        )

    def _size_with_reject_accounting(
        inst_id: str, contract: str, target_notional: Decimal | float, px: float, *, notional_cap: Optional[float] = None
    ) -> QtyNum:
        cur_lots: QtyNum = ctx.ledger.positions[inst_id].lots if inst_id in ctx.ledger.positions else 0
        lots, floored_zero, rej = ctx.roll_sizer.size_target_order(
            instrument=inst_id, contract=contract, target_notional=target_notional, exec_price=px,
            rolled_from=rolled_from, roll_carry_sides=roll_carry_sides, notional_cap=notional_cap, current_lots=cur_lots,
        )
        if floored_zero:
            ctx.lot_floored_to_zero_events += 1
        elif rej in (REJECT_BELOW_MIN_NOTIONAL, REJECT_BELOW_MIN_QTY):
            if rej == REJECT_BELOW_MIN_NOTIONAL:
                ctx.min_notional_rejected_events += 1
            spec = ctx.get_spec(contract)
            step_d, cur_d = to_decimal(spec.qty_step), to_decimal(cur_lots)
            req_q = quantize_qty_to_step(to_decimal(target_notional) / (to_decimal(px) * to_decimal(spec.contract_multiplier)), step_d, rounding=ctx.roll_sizer.lot_rounding)
            order_delta_d = req_q if (cur_d != 0 and req_q * cur_d < 0) else (req_q - cur_d)
            rej_side = "buy" if (order_delta_d > 0 if order_delta_d != 0 else to_decimal(target_notional) > 0) else "sell"
            if inst_id in rolled_from:
                ctx.roll_open_blocked_count += 1
                rolled_from[inst_id]["open_blocked"] = True
                rolled_from[inst_id]["open_block_reason"] = rej
                roll_carry_sides.pop(inst_id, None)
            ctx.ledger.record_blocked_order(
                dt=dt, inst=inst_id, contract=contract, order_type="ROLL_OPEN" if inst_id in rolled_from else "REBALANCE",
                side=rej_side, requested_delta_lots=_to_qty_num(order_delta_d, step_d),
                multiplier=float(spec.contract_multiplier), price=px, reason=rej, status="rejected", current_lots=cur_lots,
            )
        return lots

    desired_lots: Dict[str, QtyNum] = {}
    if not ctx.policy_driven:
        assert w_row_arr is not None
        for col_idx, inst in enumerate(ctx.instruments):
            raw_w = float(w_row_arr[col_idx])
            is_unavailable = (
                inst in missing_bar_insts
                or inst in ctx.pending_rolls
                or inst in ctx.pending_liquidations
            )
            if not math.isfinite(raw_w):
                if not is_unavailable and inst in ctx.pending_sells and inst in ctx.ledger.positions:
                    desired_lots[inst] = 0
                else:
                    desired_lots[inst] = _carry_or_held(inst)
                continue
            w = raw_w
            if not ctx.allow_short and w < 0.0:
                w = 0.0
            if abs(w) <= 1e-12:
                desired_lots[inst] = 0
                continue
            if is_unavailable:
                desired_lots[inst] = _carry_or_held(inst, explicit_side="buy" if w > 0.0 else "sell")
                continue
            ctx.cancel_exit(inst)
            c_cur = ctx.prefetched.active_contract[(bar_idx, inst)]
            px = ctx.exec_price(bar_idx, inst)
            if px is None:
                desired_lots[inst] = _carry_or_held(inst, explicit_side="buy" if w > 0.0 else "sell")
                continue
            if ctx.target_value_mode == "target_notional":
                target_notional: Decimal | float = w * ctx.config.leverage if ctx.roll_sizer.lot_rounding == "nearest" else to_decimal(w) * to_decimal(ctx.config.leverage)
            elif ctx.roll_sizer.lot_rounding == "nearest":
                target_notional = ctx.roll_sizer.weight_to_notional(inst, c_cur, w, ctx.ledger.equity)
            else:
                target_notional = ctx.roll_sizer.weight_to_notional_decimal(inst, c_cur, w, ctx.ledger.equity)
            desired_lots[inst] = _size_with_reject_accounting(inst, c_cur, target_notional, px)
        return desired_lots, roll_carry_sides, None

    pctx = ctx.policy_ctx
    dt_norm = pctx.norm_bar_fn(dt)  # type: ignore[union-attr]
    if pctx.capture_decisions and (  # type: ignore[union-attr]
        dt_norm in pctx.rebalance_set  # type: ignore[union-attr]
        or dt_norm in pctx.skip_liquidation_bars  # type: ignore[union-attr]
        or ctx.pending_sells
        or (not ctx.ledger.positions and not rolled_from)
    ):
        ctx.decision_portfolio_values[dt] = float(ctx.ledger.equity)

    account_view = _FuturesAccountView(
        bar_idx=bar_idx,
        equity=ctx.ledger.equity,
        positions=ctx.ledger.positions,
        pending_rolls=ctx.pending_rolls,
        pending_liquidations=ctx.pending_liquidations,
        active_contract=ctx.prefetched.active_contract,
        missing_bar_insts=missing_bar_insts,
        exec_price_fn=ctx.exec_price,
        last_contract_close=ctx.last_contract_close,
        validator=ctx.validator,
        config=ctx.config,
        get_spec_fn=ctx.get_spec,
        buy_cost_rate=ctx.buy_cost_rate,
        sell_cost_rate=ctx.sell_cost_rate,
        slippage=ctx.slippage,
        roll_exit_prices=roll_exit_prices,
        rolled_from=rolled_from,
        roll_sizer=ctx.roll_sizer,
    )
    decision = ctx.policy.evaluate_bar(  # type: ignore[union-attr]
        ctx=pctx,
        date=dt,
        account=account_view,
        exposure_by_date=ctx.exposure_by_date,
    )
    ctx.strict_position_buys_skipped += int(decision.strict_buys_skipped)
    for s in decision.cancelled_exits:
        ctx.cancel_exit(s)
    for s in sorted(decision.blocked_exits):
        if s in rolled_from:
            continue
        pos_blk = ctx.ledger.positions.get(s)
        blk_px: Optional[float] = None
        if pos_blk is not None:
            blk_px = (
                account_view.mark_price(s)
                if pos_blk.concrete_instrument_id != ctx.prefetched.active_contract[(bar_idx, s)]
                else account_view.execution_price(s)
            )
            ctx.raise_if_expired_close_blocked(
                bar_idx=bar_idx,
                inst=s,
                held_contract=pos_blk.concrete_instrument_id,
                target_contract=ctx.prefetched.active_contract[(bar_idx, s)],
                dt_val=dt,
                action_label="close",
                reason="missing_execution_price" if blk_px is None else "tradability_mask_blocked",
            )
        ctx.block_exit(dt, s, account_view.mark_price(s))
        if pos_blk is not None:
            ctx.ledger.record_blocked_order(
                dt=dt,
                inst=s,
                contract=pos_blk.concrete_instrument_id,
                order_type="REBALANCE",
                side="sell" if pos_blk.lots > 0 else "buy",
                requested_delta_lots=-pos_blk.lots,
                multiplier=pos_blk.multiplier,
                price=blk_px,
                reason="tradability_mask_blocked",
                status="deferred",
                current_lots=pos_blk.lots,
            )

    if decision.kind == "noop":
        for inst in ctx.instruments:
            if (
                inst in ctx.pending_sells
                and inst in ctx.ledger.positions
                and inst not in missing_bar_insts
                and inst not in ctx.pending_rolls
                and inst not in ctx.pending_liquidations
            ):
                desired_lots[inst] = 0
            else:
                desired_lots[inst] = _carry_or_held(inst)
        for inst in roll_completed_exits:
            ctx.target_weights_arr[bar_idx, ctx.inst_to_col[inst]] = 0.0
    elif decision.kind in ("skip_liquidate", "liquidate_targetless"):
        for inst in ctx.instruments:
            if (
                inst in ctx.ledger.positions
                and inst not in missing_bar_insts
                and inst not in ctx.pending_rolls
                and inst not in ctx.pending_liquidations
            ):
                desired_lots[inst] = 0
            elif inst in ctx.ledger.positions:
                desired_lots[inst] = ctx.ledger.positions[inst].lots
                if inst not in ctx.pending_liquidations and (
                    inst in ctx.pending_rolls or inst in missing_bar_insts
                ):
                    if inst in missing_bar_insts:
                        ctx.raise_if_expired_close_blocked(
                            bar_idx=bar_idx,
                            inst=inst,
                            held_contract=ctx.ledger.positions[inst].concrete_instrument_id,
                            target_contract=ctx.prefetched.active_contract[(bar_idx, inst)],
                            dt_val=dt,
                            action_label="close",
                            reason="missing_execution_price",
                        )
                    ctx.block_exit(dt, inst, account_view.mark_price(inst))
            else:
                desired_lots[inst] = 0
        for inst in roll_completed_exits | set(rolled_from):
            ctx.target_weights_arr[bar_idx, ctx.inst_to_col[inst]] = 0.0
    elif decision.kind == "no_signal":
        ctx.target_weights_arr[bar_idx, :] = 0.0
        for inst in ctx.instruments:
            desired_lots[inst] = _carry_or_held(inst)
    else:
        blocked_target_sides = getattr(decision, "blocked_target_sides", None) or {}
        for col_idx, inst in enumerate(ctx.instruments):
            raw_target_val = decision.target_values.get(inst)
            if inst in decision.hold_instruments or inst in decision.forced_instruments:
                ctx.target_weights_arr[bar_idx, col_idx] = np.nan
            elif inst in decision.target_values:
                if raw_target_val is not None:
                    tval = float(raw_target_val)
                    if decision.kind == "branch_topk" and inst not in decision.sell_instruments:
                        c_cur_out = ctx.prefetched.active_contract[(bar_idx, inst)]
                        tval = ctx.roll_sizer.budget_to_notional(inst, c_cur_out, tval)
                    ctx.target_weights_arr[bar_idx, col_idx] = tval
            elif inst in roll_completed_exits:
                ctx.target_weights_arr[bar_idx, col_idx] = 0.0

            is_explicit_exit = inst in decision.sell_instruments or (
                raw_target_val is not None
                and math.isfinite(float(raw_target_val))
                and abs(float(raw_target_val)) <= 1e-12
            )
            if is_explicit_exit:
                desired_lots[inst] = 0
                continue
            if inst in decision.hold_instruments or inst in decision.forced_instruments:
                blocked_side = blocked_target_sides.get(inst)
                if inst in rolled_from and blocked_side in ("buy", "sell"):
                    if not ctx.allow_short and blocked_side == "sell":
                        desired_lots[inst] = 0
                        continue
                    px = (
                        None
                        if (
                            inst in missing_bar_insts
                            or inst in ctx.pending_rolls
                            or inst in ctx.pending_liquidations
                        )
                        else ctx.exec_price(bar_idx, inst)
                    )
                    if px is None:
                        desired_lots[inst] = _carry_or_held(inst, explicit_side=blocked_side)
                    else:
                        roll_carry_sides[inst] = blocked_side
                        desired_lots[inst] = 0
                elif inst in rolled_from and inst in decision.blocked_exits:
                    desired_lots[inst] = 0
                else:
                    desired_lots[inst] = _carry_or_held(inst)
                continue

            c_cur = ctx.prefetched.active_contract[(bar_idx, inst)]
            target_notional: Optional[float] = None
            if decision.use_direct_notional_targets and inst in decision.target_values:
                raw_val = decision.target_values[inst]
                if raw_val is not None and math.isfinite(float(raw_val)):
                    target_notional = float(raw_val)
                    if decision.kind == "branch_topk":
                        target_notional = ctx.roll_sizer.budget_to_notional(inst, c_cur, target_notional)
                    elif decision.kind == "branch_overlay" and not ctx.allow_short:
                        target_notional = max(0.0, target_notional)
            elif inst in decision.target_weights:
                raw_weight = decision.target_weights[inst]
                if raw_weight is not None and math.isfinite(float(raw_weight)):
                    w = float(raw_weight)
                    if not ctx.allow_short and w < 0.0:
                        w = 0.0
                    target_notional = (
                        ctx.roll_sizer.weight_to_notional(inst, c_cur, w, ctx.ledger.equity)
                        if ctx.roll_sizer.lot_rounding == "nearest"
                        else ctx.roll_sizer.weight_to_notional_decimal(inst, c_cur, w, ctx.ledger.equity)
                    )

            if target_notional is None or not math.isfinite(float(target_notional)):
                desired_lots[inst] = _carry_or_held(inst)
                continue
            if abs(float(target_notional)) <= 1e-12:
                desired_lots[inst] = 0
                continue

            px = (
                None
                if (
                    inst in missing_bar_insts
                    or inst in ctx.pending_rolls
                    or inst in ctx.pending_liquidations
                )
                else ctx.exec_price(bar_idx, inst)
            )
            if px is None:
                desired_lots[inst] = _carry_or_held(
                    inst, explicit_side="buy" if target_notional > 0.0 else "sell"
                )
                continue
            desired_lots[inst] = _size_with_reject_accounting(
                inst, c_cur, target_notional, px, notional_cap=decision.notional_caps.get(inst)
            )
    return desired_lots, roll_carry_sides, decision


def _execute_reductions_and_closes(
    ctx: _SimContext,
    bar_idx: int,
    dt: Any,
    missing_bar_insts: Set[str],
    desired_lots: Dict[str, QtyNum],
    decision: Any,
) -> None:
    for inst in ctx.instruments:
        if (
            inst not in ctx.ledger.positions
            or inst in ctx.pending_rolls
            or inst in ctx.pending_liquidations
        ):
            continue
        pos_obj = ctx.ledger.positions[inst]
        tgt = desired_lots[inst]
        cur = pos_obj.lots
        if tgt == cur:
            continue
        px = None if inst in missing_bar_insts else ctx.exec_price(bar_idx, inst)
        close_side = "sell" if cur > 0 else "buy"
        if tgt == 0 or (tgt * cur < 0):
            ok, reason = ctx.validator.validate_order(
                bar_idx=bar_idx,
                inst=inst,
                contract=pos_obj.concrete_instrument_id,
                side=close_side,
                price=px,
                execution_price_field=ctx.default_field,
                reduce_only=True,
            )
            if not ok or px is None:
                ctx.raise_if_expired_close_blocked(
                    bar_idx=bar_idx,
                    inst=inst,
                    held_contract=pos_obj.concrete_instrument_id,
                    target_contract=ctx.prefetched.active_contract[(bar_idx, inst)],
                    dt_val=dt,
                    action_label="close",
                    reason=reason,
                )
                ctx.block_exit(dt, inst, px)
                if tgt * cur < 0:
                    desired_lots[inst] = cur
                if ctx.policy_driven:
                    ctx.target_weights_arr[bar_idx, ctx.inst_to_col[inst]] = np.nan
                ctx.ledger.record_blocked_order(
                    dt=dt,
                    inst=inst,
                    contract=pos_obj.concrete_instrument_id,
                    order_type="REBALANCE",
                    side=close_side,
                    requested_delta_lots=-cur,
                    multiplier=pos_obj.multiplier,
                    price=px,
                    reason=reason,
                    status="deferred",
                    current_lots=cur,
                )
                continue
            ctx.ledger.close_position(
                dt=dt,
                instrument=inst,
                close_lots=cur,
                exit_price=px,
                order_type="REBALANCE",
            )
            ctx.finish_exit(dt, inst)
            if ctx.policy_driven and decision.kind in (
                "noop",
                "skip_liquidate",
                "liquidate_targetless",
            ):
                ctx.target_weights_arr[bar_idx, ctx.inst_to_col[inst]] = 0.0
        elif abs(tgt) < abs(cur):
            prefer_int = isinstance(cur, Integral) and isinstance(tgt, Integral)
            reduce_abs = _as_qty(abs(to_decimal(cur)) - abs(to_decimal(tgt)), prefer_int=prefer_int)
            ok, reason = ctx.validator.validate_order(
                bar_idx=bar_idx,
                inst=inst,
                contract=pos_obj.concrete_instrument_id,
                side=close_side,
                price=px,
                execution_price_field=ctx.default_field,
                reduce_only=True,
            )
            if not ok or px is None:
                ctx.raise_if_expired_close_blocked(
                    bar_idx=bar_idx,
                    inst=inst,
                    held_contract=pos_obj.concrete_instrument_id,
                    target_contract=ctx.prefetched.active_contract[(bar_idx, inst)],
                    dt_val=dt,
                    action_label="reduce",
                    reason=reason,
                )
                if ctx.policy_driven:
                    ctx.target_weights_arr[bar_idx, ctx.inst_to_col[inst]] = np.nan
                ctx.ledger.record_blocked_order(
                    dt=dt,
                    inst=inst,
                    contract=pos_obj.concrete_instrument_id,
                    order_type="REBALANCE",
                    side=close_side,
                    requested_delta_lots=(-reduce_abs if cur > 0 else reduce_abs),
                    multiplier=pos_obj.multiplier,
                    price=px,
                    reason=reason,
                    status="blocked",
                    current_lots=cur,
                )
                continue
            ctx.ledger.close_position(
                dt=dt,
                instrument=inst,
                close_lots=reduce_abs,
                exit_price=px,
                order_type="REBALANCE",
            )


def _execute_openings_and_increases(
    ctx: _SimContext,
    bar_idx: int,
    dt: Any,
    missing_bar_insts: Set[str],
    desired_lots: Mapping[str, QtyNum],
    rolled_from: Mapping[str, Dict[str, Any]],
    roll_carry_sides: Mapping[str, str],
) -> None:
    used_margin = ctx.ledger.margin_used()
    increases: List[Dict[str, Any]] = []
    for inst in ctx.instruments:
        if inst in ctx.pending_rolls or inst in ctx.pending_liquidations:
            continue
        cur_lots = ctx.ledger.positions[inst].lots if inst in ctx.ledger.positions else 0
        tgt_lots = desired_lots[inst]
        is_zero_carry = (
            inst in roll_carry_sides and inst in rolled_from and cur_lots == 0 and tgt_lots == 0
        )
        if abs(tgt_lots) <= abs(cur_lots) and not is_zero_carry:
            continue
        c_cur = ctx.prefetched.active_contract[(bar_idx, inst)]
        px = None if inst in missing_bar_insts else ctx.exec_price(bar_idx, inst)
        spec = ctx.get_spec(c_cur)
        delta_lots = tgt_lots - cur_lots
        open_side = (
            roll_carry_sides[inst]
            if is_zero_carry
            else ("buy" if delta_lots > 0 else "sell")
        )
        order_type = "ROLL_OPEN" if inst in rolled_from else "REBALANCE"
        ok, reason = ctx.validator.validate_order(
            bar_idx=bar_idx,
            inst=inst,
            contract=c_cur,
            side=open_side,
            price=px,
            execution_price_field=ctx.default_field,
        )
        if not ok or px is None:
            if order_type == "ROLL_OPEN":
                ctx.roll_open_blocked_count += 1
                rolled_from[inst]["open_blocked"] = True
                rolled_from[inst]["open_block_reason"] = reason
            elif ctx.policy_driven:
                ctx.target_weights_arr[bar_idx, ctx.inst_to_col[inst]] = np.nan
            ctx.ledger.record_blocked_order(
                dt=dt,
                inst=inst,
                contract=c_cur,
                order_type=order_type,
                side=open_side,
                requested_delta_lots=delta_lots,
                multiplier=float(spec.contract_multiplier),
                price=px,
                reason=reason,
                status="rejected",
                current_lots=cur_lots,
            )
            continue
        if is_zero_carry:
            ctx.lot_floored_to_zero_events += 1
            continue

        mr = ctx.config.margin_rate_for(inst, c_cur)
        cur_mr = ctx.ledger.positions[inst].margin_rate if inst in ctx.ledger.positions else mr
        increases.append(
            {
                "inst": inst,
                "contract": c_cur,
                "cur_lots": cur_lots,
                "tgt_lots": tgt_lots,
                "requested_tgt_lots": tgt_lots,
                "px": px,
                "mult": float(spec.contract_multiplier),
                "qty_step": to_decimal(spec.qty_step),
                "min_qty": to_decimal(spec.min_qty),
                "min_notional": to_decimal(spec.min_notional),
                "mr": mr,
                "cur_mr": cur_mr,
                "fee_rate": ctx.ledger.fee_rate_for(delta_lots),
            }
        )

    if not increases:
        return

    def _totals(items: List[Dict[str, Any]]) -> Tuple[float, float]:
        add_margin = 0.0
        add_cost = 0.0
        for item in items:
            added_abs = abs(float(item["tgt_lots"])) - abs(float(item["cur_lots"]))
            if added_abs <= 0:
                continue
            unit_notional = item["px"] * item["mult"]
            add_margin += added_abs * unit_notional * item["mr"]
            add_margin += abs(float(item["cur_lots"])) * unit_notional * (item["mr"] - item["cur_mr"])
            add_cost += added_abs * unit_notional * item["fee_rate"]
        return add_margin, add_cost

    add_margin, add_cost = _totals(increases)
    total_req_margin = used_margin + add_margin
    avail_equity = ctx.ledger.equity - add_cost
    if total_req_margin > avail_equity + 1e-9:
        if ctx.config.insufficient_margin_policy == "raise":
            raise FuturesMarginError(
                f"Insufficient margin at {dt}: required={total_req_margin:.2f}, "
                f"available_after_costs={avail_equity:.2f}"
            )
        ctx.margin_clipped_events += 1
        free_budget_d = max(Decimal("0"), to_decimal(ctx.ledger.equity) - to_decimal(used_margin))
        req_total_d = Decimal("0")
        for it in increases:
            add_d = abs(to_decimal(it["tgt_lots"])) - abs(to_decimal(it["cur_lots"]))
            if add_d > 0:
                unit_d = to_decimal(it["px"]) * to_decimal(it["mult"])
                req_total_d += add_d * unit_d * (to_decimal(it["mr"]) + to_decimal(it["fee_rate"]))
                req_total_d += abs(to_decimal(it["cur_lots"])) * unit_d * (to_decimal(it["mr"]) - to_decimal(it["cur_mr"]))
        denom_d = max(req_total_d, Decimal("1e-12"))
        for item in increases:
            step_d: Decimal = item["qty_step"]
            sign = Decimal(1) if to_decimal(item["tgt_lots"]) >= 0 else Decimal(-1)
            cur_abs = abs(to_decimal(item["cur_lots"]))
            scaled_added = quantize_qty_to_step(((abs(to_decimal(item["tgt_lots"])) - cur_abs) * free_budget_d) / denom_d, step_d, rounding="floor")
            item["tgt_lots"] = _to_qty_num(sign * (cur_abs + max(Decimal("0"), scaled_added)), step_d)

        while True:
            add_margin, add_cost = _totals(increases)
            if used_margin + add_margin <= (ctx.ledger.equity - add_cost) + 1e-9:
                break
            reducible = [it for it in increases if abs(to_decimal(it["tgt_lots"])) - abs(to_decimal(it["cur_lots"])) >= it["qty_step"]]
            if not reducible:
                for item in increases:
                    item["tgt_lots"] = item["cur_lots"]
                break
            victim = max(reducible, key=lambda it: it["px"] * it["mult"] * it["mr"] * float(it["qty_step"]))
            step_d = victim["qty_step"]
            sign = Decimal(1) if to_decimal(victim["tgt_lots"]) >= 0 else Decimal(-1)
            victim["tgt_lots"] = _to_qty_num(sign * max(abs(to_decimal(victim["cur_lots"])), abs(to_decimal(victim["tgt_lots"])) - step_d), step_d)

    for item in increases:
        inst, step_d, tgt_lots, cur_lots = item["inst"], item["qty_step"], item["tgt_lots"], item["cur_lots"]
        delta_d = to_decimal(tgt_lots) - to_decimal(cur_lots)
        if delta_d != 0:
            ord_notional = abs(delta_d) * to_decimal(item["px"]) * to_decimal(item["mult"])
            clip_rej = REJECT_BELOW_MIN_QTY if abs(delta_d) < item["min_qty"] else (
                REJECT_BELOW_MIN_NOTIONAL if item["min_notional"] > 0 and ord_notional < item["min_notional"] else None
            )
            if clip_rej is not None:
                if clip_rej == REJECT_BELOW_MIN_NOTIONAL:
                    ctx.min_notional_rejected_events += 1
                if inst in rolled_from:
                    ctx.roll_open_blocked_count += 1
                    rolled_from[inst]["open_blocked"] = True
                    rolled_from[inst]["open_block_reason"] = clip_rej
                ctx.ledger.record_blocked_order(
                    dt=dt, inst=inst, contract=item["contract"], order_type="ROLL_OPEN" if inst in rolled_from else "REBALANCE",
                    side="buy" if delta_d > 0 else "sell", requested_delta_lots=_to_qty_num(delta_d, step_d),
                    multiplier=float(item["mult"]), price=float(item["px"]), reason=clip_rej, status="rejected", current_lots=cur_lots,
                )
                continue
        if delta_d == 0:
            if inst in rolled_from:
                req_delta = _to_qty_num(to_decimal(item["requested_tgt_lots"]) - to_decimal(cur_lots), step_d)
                ctx.roll_open_blocked_count += 1
                rolled_from[inst]["open_blocked"] = True
                rolled_from[inst]["open_block_reason"] = "insufficient_margin"
                ctx.ledger.record_blocked_order(
                    dt=dt,
                    inst=inst,
                    contract=item["contract"],
                    order_type="ROLL_OPEN",
                    side="buy" if req_delta > 0 else "sell",
                    requested_delta_lots=req_delta,
                    multiplier=float(item["mult"]),
                    price=float(item["px"]),
                    reason="insufficient_margin",
                    status="rejected",
                    current_lots=cur_lots,
                )
            continue
        px = float(item["px"])
        order_type = "ROLL_OPEN" if inst in rolled_from else "REBALANCE"
        cost = ctx.ledger.open_or_increase(
            dt=dt,
            instrument=inst,
            contract=item["contract"],
            target_lots=tgt_lots,
            price=px,
            multiplier=float(item["mult"]),
            margin_rate=float(item["mr"]),
            order_type=order_type,
        )
        if inst in rolled_from:
            ctx.total_roll_cost += cost
            roll_rec = rolled_from[inst]
            roll_rec["opened_lots"] = tgt_lots
            roll_rec["open_price"] = px
            roll_rec["open_cost"] = float(cost)
            roll_rec["price_gap"] = float(px - float(roll_rec["close_price"]))


def _record_alignment_snapshot(ctx: _SimContext, decision: Any) -> None:
    if (
        not ctx.policy_driven
        or decision is None
        or decision.snapshot_payload is None
        or ctx.policy.runner._alignment_writer is None  # type: ignore[union-attr]
    ):
        return
    snap = decision.snapshot_payload
    writer = ctx.policy.runner._alignment_writer  # type: ignore[union-attr]
    nav = ctx.ledger.equity / float(ctx.init_cash)
    if snap.get("is_topk_branch"):
        snap_targets: Dict[str, float] = {}
        for s in snap["target_holdings"]:
            if s in ctx.ledger.positions:
                p = ctx.ledger.positions[s]
                snap_targets[s] = abs(p.lots) * p.last_mark_price * p.multiplier
        writer.add_rebalance_snapshot(
            rebalance_date=snap["rebalance_date"],
            factor_date=snap["factor_date"],
            stock_pool=snap["stock_pool"],
            raw_factors=snap["raw_factors"],
            processed_factors=snap["processed_factors"],
            composite_scores=snap["composite_scores"],
            target_holdings=snap["target_holdings"],
            target_values=snap_targets,
            actions=snap["actions"],
            pool_size=snap["pool_size"],
            nav=nav,
        )
    else:
        writer.add_rebalance_snapshot(
            rebalance_date=snap["rebalance_date"],
            factor_date=snap["factor_date"],
            stock_pool=snap["stock_pool"],
            raw_factors=snap["raw_factors"],
            processed_factors=snap["processed_factors"],
            composite_scores=snap["composite_scores"],
            target_holdings=snap["target_holdings"],
            target_values=snap["target_values"],
            pool_size=snap["pool_size"],
            nav=nav,
        )


def _mark_close_and_check_liquidation(
    ctx: _SimContext,
    bar_idx: int,
    dt: Any,
    missing_bar_insts: Set[str],
    liq_attempted_this_bar: Set[str],
) -> float:
    for inst in sorted(ctx.ledger.positions):
        pos_obj = ctx.ledger.positions[inst]
        c_cur = ctx.prefetched.active_contract[(bar_idx, inst)]
        if pos_obj.concrete_instrument_id != c_cur:
            close_px = ctx.prefetched.resolve_roll_close_price(
                bar_idx, pos_obj.concrete_instrument_id, use_open=ctx.use_open, field_override="close"
            )
        else:
            close_px = (
                None
                if (inst in missing_bar_insts and not ctx.use_open)
                else ctx.prefetched.concrete_close[(bar_idx, inst)]
            )
            if (
                close_px is None
                and ctx.slot is not None
                and inst not in missing_bar_insts
                and ctx.use_open
                and ctx.validator.is_mask_tradable(
                    bar_idx=bar_idx,
                    inst=inst,
                    contract=pos_obj.concrete_instrument_id,
                    side="hold",
                    price=None,
                    execution_price_field="close",
                )
            ):
                ctx.missing_execution_bar_count += 1
                if ctx.config.missing_execution_bar_policy == "raise":
                    raise FuturesExecutionError(
                        f"Missing physical close mark bar for instrument={inst!r}, "
                        f"contract={pos_obj.concrete_instrument_id!r}, bar={dt} (use_open={ctx.use_open})"
                    )
        if close_px is not None:
            ctx.ledger.mark_position(inst, close_px)
            ctx.last_contract_close[pos_obj.concrete_instrument_id] = close_px
        col_idx = ctx.inst_to_col[inst]
        ctx.asset_val_arr[bar_idx, col_idx] = (
            float(pos_obj.lots) * pos_obj.last_mark_price * pos_obj.multiplier
        )
        ctx.lots_arr[bar_idx, col_idx] = float(pos_obj.lots)

    bar_margin_used = ctx.ledger.margin_used()
    for inst in ctx.instruments:
        c_cur = ctx.prefetched.active_contract[(bar_idx, inst)]
        c_px = ctx.prefetched.concrete_close[(bar_idx, inst)]
        if c_px is not None:
            ctx.last_contract_close[c_cur] = c_px

    maint_req = ctx.ledger.maintenance_margin_required()
    if maint_req is not None and ctx.ledger.positions and ctx.ledger.equity < maint_req:
        event: Optional[Dict[str, Any]] = {
            "timestamp": dt,
            "equity_before_action": float(ctx.ledger.equity),
            "maintenance_margin_required": float(maint_req),
            "action": ctx.config.liquidation_policy,
            "status": ctx.config.liquidation_policy,
            "blocked_instruments": [],
            "positions": {
                inst: {
                    "contract": p.concrete_instrument_id,
                    "lots": int(p.lots) if isinstance(p.lots, Integral) else float(p.lots),
                    "mark_price": float(p.last_mark_price),
                }
                for inst, p in sorted(ctx.ledger.positions.items())
            },
        }
        if ctx.config.liquidation_policy == "raise":
            raise FuturesMarginError(
                f"Maintenance margin breached at {dt}: equity={ctx.ledger.equity:.2f} < "
                f"maintenance_required={maint_req:.2f}"
            )
        if ctx.config.liquidation_policy == "liquidate":
            blocked_insts: List[str] = []
            liquidated_insts: List[str] = []
            attempted_new = False
            for inst in sorted(list(ctx.ledger.positions.keys())):
                if inst in liq_attempted_this_bar:
                    continue
                attempted_new = True
                pos_obj = ctx.ledger.positions[inst]
                liq_side = "sell" if pos_obj.lots > 0 else "buy"
                c_cur = ctx.prefetched.active_contract[(bar_idx, inst)]
                if pos_obj.concrete_instrument_id != c_cur:
                    liq_close_px = ctx.prefetched.resolve_roll_close_price(
                        bar_idx,
                        pos_obj.concrete_instrument_id,
                        use_open=ctx.use_open,
                        field_override="close",
                    )
                    if liq_close_px is None and not ctx.is_expired_on_bar(
                        bar_idx, inst, pos_obj.concrete_instrument_id, dt
                    ):
                        liq_close_px = pos_obj.last_mark_price
                else:
                    liq_close_px = (
                        None
                        if inst in missing_bar_insts
                        else ctx.prefetched.concrete_close[(bar_idx, inst)]
                    )
                liq_ok, liq_reason = ctx.validator.validate_order(
                    bar_idx=bar_idx,
                    inst=inst,
                    contract=pos_obj.concrete_instrument_id,
                    side=liq_side,
                    price=liq_close_px,
                    execution_price_field="close",
                    reduce_only=True,
                )
                if not liq_ok or liq_close_px is None:
                    ctx.raise_if_expired_close_blocked(
                        bar_idx=bar_idx,
                        inst=inst,
                        held_contract=pos_obj.concrete_instrument_id,
                        target_contract=c_cur,
                        dt_val=dt,
                        action_label="liquidate",
                        reason=liq_reason,
                    )
                    ctx.liquidation_blocked_count += 1
                    ctx.pending_liquidations.add(inst)
                    blocked_insts.append(inst)
                    ctx.ledger.record_blocked_order(
                        dt=dt,
                        inst=inst,
                        contract=pos_obj.concrete_instrument_id,
                        order_type="LIQUIDATION",
                        side=liq_side,
                        requested_delta_lots=-pos_obj.lots,
                        multiplier=pos_obj.multiplier,
                        price=liq_close_px,
                        reason=liq_reason,
                        status="deferred",
                        current_lots=pos_obj.lots,
                    )
                    continue
                ctx.ledger.close_position(
                    dt=dt,
                    instrument=inst,
                    close_lots=pos_obj.lots,
                    exit_price=liq_close_px,
                    order_type="LIQUIDATION",
                )
                ctx.pending_liquidations.discard(inst)
                ctx.pending_rolls.pop(inst, None)
                ctx.finish_exit(dt, inst)
                col_idx = ctx.inst_to_col[inst]
                ctx.asset_val_arr[bar_idx, col_idx] = 0.0
                ctx.lots_arr[bar_idx, col_idx] = 0
                liquidated_insts.append(inst)
            bar_margin_used = ctx.ledger.margin_used()
            if not attempted_new:
                event = None
            else:
                if blocked_insts and liquidated_insts:
                    event["status"] = "partial_deferred"
                elif blocked_insts:
                    event["status"] = "deferred"
                else:
                    event["status"] = "liquidated"
                event["blocked_instruments"] = blocked_insts
        if event is not None:
            event["equity_after_action"] = float(ctx.ledger.equity)
            ctx.liquidation_events.append(event)
    return bar_margin_used


def _build_portfolio_result(ctx: _SimContext) -> Tuple["FuturesPortfolio", Dict[str, Any]]:
    ctx.ledger.append_open_trade_marks(ctx.all_dates[-1])

    if ctx.policy_driven:
        has_values = ~np.isnan(ctx.target_weights_arr).all(axis=1)
        if has_values.any():
            first_valid_pos = int(np.argmax(has_values))
            ctx.target_weights_arr[:first_valid_pos, :] = 0.0

    asset_val_df = pd.DataFrame(
        ctx.asset_val_arr, index=ctx.all_dates, columns=ctx.instruments, copy=False
    )
    all_integral = all(s.qty_step >= 1.0 and float(s.qty_step).is_integer() for s in ctx.spec_cache.values())
    lots_out = ctx.lots_arr.astype(int) if all_integral else ctx.lots_arr
    lots_df = pd.DataFrame(lots_out, index=ctx.all_dates, columns=ctx.instruments, copy=False)
    target_weights_out = pd.DataFrame(
        ctx.target_weights_arr, index=ctx.all_dates, columns=ctx.instruments, copy=False
    )
    if ctx.policy_driven and ctx.policy_ctx.capture_decisions:  # type: ignore[union-attr]
        target_weights_out.attrs["decision_portfolio_values"] = ctx.decision_portfolio_values

    equity_series = pd.Series(ctx.equity_vals, index=ctx.all_dates, name="equity", dtype=float)
    returns_series = pd.Series(ctx.returns_vals, index=ctx.all_dates, name="returns", dtype=float)
    margin_used_series = pd.Series(
        ctx.margin_used_vals, index=ctx.all_dates, name="margin_used", dtype=float
    )
    margin_util_series = pd.Series(
        ctx.margin_util_vals, index=ctx.all_dates, name="margin_utilization", dtype=float
    )

    orders_df = pd.DataFrame(
        ctx.ledger.order_rows,
        columns=[
            "Order Id",
            "Column",
            "Timestamp",
            "Side",
            "Size",
            "Price",
            "Fees",
            "Lots",
            "Signed Lots",
            "Contract Multiplier",
            "Concrete Instrument",
            "Order Type",
        ],
    )
    trades_df = pd.DataFrame(
        ctx.ledger.trade_rows,
        columns=[
            "Column",
            "Concrete Instrument",
            "Entry Timestamp",
            "Exit Timestamp",
            "Direction",
            "Lots",
            "Contract Multiplier",
            "Entry Price",
            "Exit Price",
            "PnL",
            "Fees",
            "Status",
            "Reason",
        ],
    )
    logs_df = pd.DataFrame(
        ctx.ledger.log_rows,
        columns=[
            "Timestamp",
            "Column",
            "Result Status",
            "Request Size",
            "Position",
            "Val Price",
            "Reason",
        ],
    )

    closed_df = trades_df.loc[trades_df["Status"] == "Closed"] if not trades_df.empty else trades_df
    win_rate = float((closed_df["PnL"] > 0.0).mean()) if not closed_df.empty else 0.0
    trade_count = int(len(trades_df))
    finite_util = ctx.margin_util_vals[np.isfinite(ctx.margin_util_vals)]

    diagnostics: Dict[str, Any] = {
        "execution_mode": "futures_contract",
        "single_account_closed_loop": bool(ctx.policy_driven),
        "tradability_checks_enabled": bool(ctx.slot is not None),
        "margin_rate": float(ctx.config.margin_rate),
        "margin_rates": dict(ctx.config.margin_rates),
        "maintenance_margin_rate": ctx.config.maintenance_margin_rate,
        "lot_rounding": ctx.config.lot_rounding,
        "leverage": float(ctx.config.leverage),
        "target_weight_basis": ctx.config.target_weight_basis,
        "insufficient_margin_policy": ctx.config.insufficient_margin_policy,
        "liquidation_policy": ctx.config.liquidation_policy,
        "roll_sizing": ctx.config.roll_sizing,
        "missing_execution_bar_policy": ctx.config.missing_execution_bar_policy,
        "roll_close_fallback_policy": ctx.config.roll_close_fallback_policy,
        "contract_multipliers": {
            c: float(s.contract_multiplier) for c, s in sorted(ctx.spec_cache.items())
        },
        "lot_sizes": {c: (s.lot_size if s.qty_step >= 1.0 and float(s.qty_step).is_integer() else None) for c, s in sorted(ctx.spec_cache.items())},
        "qty_steps": {c: float(s.qty_step) for c, s in sorted(ctx.spec_cache.items())},
        "roll_count": len(ctx.roll_events),
        "roll_cost_total": float(ctx.total_roll_cost),
        "missing_execution_bar_count": int(ctx.missing_execution_bar_count),
        "roll_close_fallback_count": int(ctx.roll_close_fallback_count),
        "roll_close_blocked_count": int(ctx.roll_close_blocked_count),
        "roll_open_blocked_count": int(ctx.roll_open_blocked_count),
        "roll_blocked_count": int(ctx.roll_close_blocked_count + ctx.roll_open_blocked_count),
        "roll_deferred_count": int(ctx.roll_deferred_count),
        "open_deferred_rolls_at_end": len(ctx.pending_rolls),
        "roll_events": ctx.roll_events,
        "total_transaction_cost": float(ctx.ledger.total_transaction_cost),
        "max_margin_used": float(np.max(ctx.margin_used_vals)) if len(ctx.margin_used_vals) else 0.0,
        "avg_margin_used": float(np.mean(ctx.margin_used_vals)) if len(ctx.margin_used_vals) else 0.0,
        "max_margin_utilization": float(np.max(finite_util)) if len(finite_util) else 0.0,
        "avg_margin_utilization": float(np.mean(finite_util)) if len(finite_util) else 0.0,
        "min_equity": float(np.min(ctx.equity_vals)) if len(ctx.equity_vals) else float(ctx.init_cash),
        "margin_clipped_events": int(ctx.margin_clipped_events),
        "lot_floored_to_zero_events": int(ctx.lot_floored_to_zero_events),
        "min_notional_rejected_events": int(ctx.min_notional_rejected_events),
        "liquidation_count": sum(
            1 for evt in ctx.liquidation_events if evt.get("status") != "deferred"
        ),
        "liquidation_blocked_count": int(ctx.liquidation_blocked_count),
        "liquidation_deferred_executed_count": int(ctx.liquidation_deferred_executed_count),
        "open_pending_liquidations_at_end": len(ctx.pending_liquidations),
        "liquidation_events": ctx.liquidation_events,
        "blocked_order_count": len(ctx.ledger.blocked_order_events),
        "blocked_order_events": ctx.ledger.blocked_order_events,
        "max_abs_lots": (int(np.abs(lots_out).max()) if all_integral else float(np.abs(lots_out).max())) if lots_out.size else 0,
    }
    if ctx.policy_driven:
        diagnostics["policy_execution_diagnostics"] = {
            "strict_max_actual_holdings": bool(ctx.policy.runner.strict_max_actual_holdings),  # type: ignore[union-attr]
            "strict_position_buys_skipped": int(ctx.strict_position_buys_skipped),
            "blocked_exit_events": int(ctx.blocked_exit_events),
            "blocked_exit_notional": float(ctx.blocked_exit_notional),
            "completed_blocked_exits": len(ctx.completed_exit_delays),
            "open_blocked_exits_at_end": len(ctx.pending_sells),
            "average_calendar_days_to_exit": (
                float(np.mean(ctx.completed_exit_delays)) if ctx.completed_exit_delays else None
            ),
            "max_calendar_days_to_exit": (
                int(max(ctx.completed_exit_delays)) if ctx.completed_exit_delays else None
            ),
        }
        diagnostics["target_weights"] = target_weights_out
        if getattr(ctx.policy.runner, "emit_target_positions", False):  # type: ignore[union-attr]
            diagnostics["active_contract"] = dict(ctx.prefetched.active_contract)

    # An account return has one owner year, independent of instrument ordering.
    first, *others = ctx.instruments
    session_ids = []
    for pos, ts in enumerate(ctx.all_dates):
        sid = ctx.prefetched.session_ids[pos, first]
        for inst in others:
            other = ctx.prefetched.session_ids[pos, inst]
            if other != sid and pd.Timestamp(other).year != pd.Timestamp(sid).year:
                raise FuturesExecutionError(f"Conflicting session years at {ts}: {sid}, {other}")
        session_ids.append(sid)

    portfolio = FuturesPortfolio(
        session_dates=pd.DatetimeIndex(session_ids),
        equity=equity_series,
        returns=returns_series,
        asset_values=asset_val_df,
        orders=orders_df,
        trades=trades_df,
        trade_count=trade_count,
        win_rate=win_rate,
        logs=logs_df,
        init_cash=ctx.init_cash,
        vbt_freq=ctx.vbt_freq,
        year_freq=ctx.year_freq,
        lots_history=lots_df,
        margin_used=margin_used_series,
        margin_utilization=margin_util_series,
        roll_events=ctx.roll_events,
        liquidation_events=ctx.liquidation_events,
        diagnostics=diagnostics,
    )
    portfolio._consumed_bars_sha256 = ctx.prefetched.consumed_bars_sha256()
    return portfolio, diagnostics


def simulate_futures_contract_portfolio(
    *,
    target_weights: Optional[pd.DataFrame] = None,
    price_aligned: pd.DataFrame,
    open_aligned: Optional[pd.DataFrame],
    use_open: bool,
    slot: Optional[MarketSlot],
    frequency: str,
    init_cash: float,
    buy_cost_rate: float,
    sell_cost_rate: float,
    slippage: float,
    config: "FuturesExecutionConfig",
    allow_short: bool = True,
    target_value_mode: Literal["target_weight", "target_notional"] = "target_weight",
    instrument_specs: Optional[Mapping[str, InstrumentSpec]] = None,
    vbt_freq: str = "1D",
    year_freq: Union[str, pd.Timedelta] = "252D",
    logger: Optional[logging.Logger] = None,
    policy: Optional[Any] = None,
    policy_ctx: Optional[Any] = None,
    exposure_by_date: Optional[Dict[Any, float]] = None,
) -> Tuple["FuturesPortfolio", Dict[str, Any]]:
    """Run contract-level futures portfolio simulation in a single closed-loop account."""
    log = logger or logging.getLogger(__name__)
    all_dates = pd.DatetimeIndex(price_aligned.index)
    instruments = [str(c) for c in price_aligned.columns]
    freq_obj = Frequency.parse(frequency)
    if not freq_obj.is_valid or freq_obj.canonical is None:
        raise ValueError(f"Invalid frequency: {frequency!r}")
    if all_dates.empty or not instruments:
        raise ValueError("Futures contract simulation requires non-empty prices and instruments")

    if policy is not None:
        if policy_ctx is None:
            raise ValueError("policy_ctx is required when policy is provided")
        signed_weights = None
    else:
        if target_weights is None:
            raise ValueError("target_weights is required when policy is None")
        if target_value_mode not in ("target_weight", "target_notional"):
            raise ValueError(f"Unsupported target_value_mode: {target_value_mode!r}")
        signed_weights = target_weights.reindex(index=all_dates, columns=instruments).astype(float)

    prefetched, validator = FuturesBarPrefetcher(
        slot=slot,
        all_dates=all_dates,
        instruments=instruments,
        frequency=freq_obj,
        use_open=use_open,
        validator_cls=_FuturesOrderValidator,
        logger=log,
    ).prefetch(price_aligned=price_aligned, open_aligned=open_aligned)

    spec_cache: Dict[str, InstrumentSpec] = {}

    def _get_spec(contract_id: str) -> InstrumentSpec:
        if contract_id in spec_cache:
            return spec_cache[contract_id]
        if instrument_specs and contract_id in instrument_specs:
            spec = instrument_specs[contract_id]
        elif slot is not None:
            spec = slot.universe.instrument_spec(contract_id)
        else:
            spec = InstrumentSpec(contract_id, "futures", "CNY")
        if spec.pnl_model in UNSUPPORTED_PNL_MODELS:
            raise FuturesExecutionError(f"Unsupported pnl_model {spec.pnl_model!r} for {contract_id!r}: fail-closed")
        if spec.instrument_kind in UNSUPPORTED_INSTRUMENT_KINDS:
            raise FuturesExecutionError(f"Unsupported instrument_kind {spec.instrument_kind!r} for {contract_id!r}: fail-closed")
        spec_cache[contract_id] = spec
        return spec

    preflight_cids = set(instrument_specs or ()) | {
        cid
        for (pos, inst), cid in prefetched.active_contract.items()
        if cid != inst
        or prefetched.concrete_open.get((pos, inst)) is not None
        or prefetched.concrete_close.get((pos, inst)) is not None
    }
    for _cid in preflight_cids:
        _get_spec(_cid)

    ledger = FuturesAccountLedger(
        init_cash=init_cash,
        buy_cost_rate=buy_cost_rate,
        sell_cost_rate=sell_cost_rate,
        slippage=slippage,
        base_margin_rate=config.margin_rate,
        maintenance_margin_rate=config.maintenance_margin_rate,
    )
    roll_sizer = RollSizer(
        roll_sizing=config.roll_sizing,
        lot_rounding=config.lot_rounding,
        target_weight_basis=config.target_weight_basis,
        leverage=config.leverage,
        margin_rate_for=config.margin_rate_for,
        get_spec=_get_spec,
    )
    ctx = _SimContext(
        all_dates=all_dates,
        instruments=instruments,
        slot=slot,
        use_open=use_open,
        allow_short=allow_short,
        target_value_mode=target_value_mode,
        config=config,
        policy=policy,
        policy_ctx=policy_ctx,
        exposure_by_date=exposure_by_date,
        prefetched=prefetched,
        validator=validator,
        ledger=ledger,
        roll_sizer=roll_sizer,
        get_spec=_get_spec,
        spec_cache=spec_cache,
        init_cash=float(init_cash),
        buy_cost_rate=float(buy_cost_rate),
        sell_cost_rate=float(sell_cost_rate),
        slippage=float(slippage),
        vbt_freq=vbt_freq,
        year_freq=year_freq,
        default_field="open" if use_open else "close",
    )

    signed_weights_arr = (
        signed_weights.to_numpy(dtype=float, na_value=np.nan, copy=False)
        if signed_weights is not None
        else None
    )
    price_arr = price_aligned.to_numpy(dtype=float, na_value=np.nan, copy=False)

    prev_equity = float(init_cash)
    for bar_idx, dt in enumerate(all_dates):
        w_row_arr = signed_weights_arr[bar_idx] if signed_weights_arr is not None else None
        missing_bar_insts = _collect_missing_bars(ctx, bar_idx, dt, w_row_arr, price_arr)
        roll_exit_prices = _mark_and_resolve_roll_exits(ctx, bar_idx, dt, missing_bar_insts)
        liq_attempted = _retry_deferred_liquidations(
            ctx, bar_idx, dt, missing_bar_insts, roll_exit_prices
        )
        rolled_from, roll_completed_exits = _execute_eligible_rolls(
            ctx, bar_idx, dt, roll_exit_prices
        )
        desired_lots, roll_carry_sides, decision = _resolve_desired_lots(
            ctx,
            bar_idx,
            dt,
            w_row_arr,
            missing_bar_insts,
            roll_exit_prices,
            rolled_from,
            roll_completed_exits,
        )
        _execute_reductions_and_closes(
            ctx, bar_idx, dt, missing_bar_insts, desired_lots, decision
        )
        _execute_openings_and_increases(
            ctx, bar_idx, dt, missing_bar_insts, desired_lots, rolled_from, roll_carry_sides
        )
        if (
            ctx.ledger.positions
            and hasattr(ctx.policy_ctx, "has_prior_positions")
            and not ctx.policy_ctx.has_prior_positions
        ):
            ctx.policy_ctx.has_prior_positions = True
        _record_alignment_snapshot(ctx, decision)
        bar_margin_used = _mark_close_and_check_liquidation(
            ctx, bar_idx, dt, missing_bar_insts, liq_attempted
        )

        ctx.equity_vals[bar_idx] = ctx.ledger.equity
        ctx.returns_vals[bar_idx] = (
            ctx.ledger.equity / prev_equity - 1.0 if prev_equity > 0.0 else 0.0
        )
        prev_equity = ctx.ledger.equity
        ctx.margin_used_vals[bar_idx] = bar_margin_used
        ctx.margin_util_vals[bar_idx] = (
            bar_margin_used / ctx.ledger.equity if ctx.ledger.equity > 0.0 else float("nan")
        )

    return _build_portfolio_result(ctx)
