"""Regression and Release Gate contract tests for Stage 3 Line B.

Covers:
1. P1-05: Unified execution timestamp & authoritative trading ``session_id`` resolution
   across ``1d``, ``1w``, intraday, and overnight China futures calendars.
2. P1-06: Held-contract valuation during multi-bar deferred rolls (numerical counterexample
   and boundary checks across ``1d`` and ``1w``).
3. P1-07: Per-instrument/contract ``margin_rates`` sizing across ``branch_topk``,
   ``branch_overlay``, and direct simulation paths (``1d`` and ``1w``).
4. Release Gate Execution Causality: perturbing post-execution prices, microstructure,
   signals, or active-contract schedules never changes earlier orders, fills, or positions.
5. Release Gate Position Accounting: bar-by-bar conservation of equity, realized/unrealized
   PnL, fees, margin_used, margin_utilization, ``asset_values``, and ``prev_weight_map``.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import shutil
from typing import Any, Callable, Dict, List, Optional, Tuple

import duckdb
import numpy as np
import pandas as pd
import pytest

from data_pipeline.loaders.market_bar_importer import import_market_bars
from factor_synthesis.vectorbt_adapter import (
    FuturesExecutionConfig,
    FuturesExecutionError,
    VectorBTBacktestRunner,
    futures_execution as fut_exec_mod,
)
from factor_synthesis.vectorbt_adapter.futures import FuturesAccountLedger
from factor_synthesis.vectorbt_adapter.futures_execution import (
    simulate_futures_contract_portfolio,
)
from factor_synthesis.vectorbt_adapter.portfolio_policy import SharedPortfolioPolicy
from futures_roll_samples import futures_sample, warm_market_calendars  # noqa: F401
from market_db_samples import declare_futures_bars
from slots.cn_futures import build_cn_futures_slot
from slots.declarative.slot import DeclarativeMicrostructure
from slots.declarative.source import FrameSource, ProviderConfig
from utils.bars.futures_roll import build_roll_schedule
from utils.session_calendar import SessionCalendar
from utils.slots.contracts import ExecutionProfile, InstrumentSpec, MarketSlot
from utils.time_axis import BarSchedule, Frequency

from test_futures_single_account_and_tradability import (
    _make_contract_priced_mock_slot,
)


def _build_weekly_calendar_slot(
    tmp_path: Path,
    *,
    cal: SessionCalendar,
    instruments: List[str],
    open_panel: Dict[str, List[float]],
    close_panel: Dict[str, List[float]],
    use_open: bool,
    halt_rows: Optional[List[Tuple[str, str, str]]] = None,
    session_at_strict: bool = False,
    recorded_queries: Optional[List[Dict[str, Any]]] = None,
    contract_map: Optional[Dict[Tuple[int, str], str]] = None,
    contract_open_panel: Optional[Dict[str, List[float]]] = None,
    contract_close_panel: Optional[Dict[str, List[float]]] = None,
    specs: Optional[Dict[str, InstrumentSpec]] = None,
    commission_bps: float = 0.0,
    slippage_bps: float = 0.0,
    allow_short: bool = False,
) -> Tuple[MarketSlot, pd.DataFrame]:
    """Build a ``1w`` MarketSlot backed by a real ``SessionCalendar``."""
    grid = cal.bar_grid("1w")
    utc_dates = pd.DatetimeIndex(grid["timestamp_utc"]).tz_convert("UTC").as_unit("ns")
    sids = grid["session_id"].astype(str).tolist()

    spec_map = dict(specs or {})
    for inst in instruments:
        spec_map.setdefault(
            inst, InstrumentSpec(inst, "futures", "CNY", lot_size=1, contract_multiplier=10.0)
        )
    if contract_map:
        for cid in set(contract_map.values()):
            spec_map.setdefault(
                cid, InstrumentSpec(cid, "futures", "CNY", lot_size=1, contract_multiplier=10.0)
            )

    class _WeeklyUniverse:
        def resolve_universe(self, universe_id: str, *, as_of_utc: Any) -> Tuple[str, ...]:
            del universe_id, as_of_utc
            return tuple(instruments)

        def resolve_active_contract(self, instrument_id: str, *, as_of_utc: Any) -> str:
            if contract_map:
                ts = pd.Timestamp(as_of_utc)
                ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
                for pos, bar_ts in enumerate(utc_dates):
                    if bar_ts == ts and (pos, instrument_id) in contract_map:
                        return contract_map[(pos, instrument_id)]
            return instrument_id

        def instrument_spec(self, contract_id: str) -> InstrumentSpec:
            return spec_map[contract_id]

    class _WeeklyBarFeed:
        def read_signal_bars(self, req_insts, frequency, *, start_utc, end_utc, as_of_utc):
            return pd.DataFrame()

        def read_execution_bars(self, req_insts, frequency, *, start_utc, end_utc):
            start_ts = pd.Timestamp(start_utc)
            end_ts = pd.Timestamp(end_utc)
            start_ts = start_ts.tz_localize("UTC") if start_ts.tzinfo is None else start_ts.tz_convert("UTC")
            end_ts = end_ts.tz_localize("UTC") if end_ts.tzinfo is None else end_ts.tz_convert("UTC")
            rows: List[Dict[str, Any]] = []
            for pos, (utc_ts, sid) in enumerate(zip(utc_dates, sids)):
                if utc_ts < start_ts or utc_ts > end_ts:
                    continue
                for inst in req_insts:
                    if inst in open_panel:
                        o_px = open_panel[inst][pos]
                        c_px = close_panel[inst][pos]
                        cid = contract_map.get((pos, inst), inst) if contract_map else inst
                    elif contract_open_panel and inst in contract_open_panel:
                        o_px = contract_open_panel[inst][pos]
                        c_px = contract_close_panel[inst][pos]  # type: ignore[index]
                        cid = inst
                    else:
                        continue
                    rows.append(
                        {
                            "timestamp_utc": utc_ts,
                            "session_id": sid,
                            "instrument_id": inst,
                            "concrete_instrument_id": cid,
                            "open": o_px,
                            "close": c_px,
                            "volume": 1_000_000.0,
                            "money": 1_000_000.0 * c_px,
                        }
                    )
            return pd.DataFrame(rows)

    class _EmptyAux:
        def read_aux_features(self, req_grid, *, features):
            return pd.DataFrame()

    source = None
    if halt_rows:
        csv_name = f"weekly_halts_{len(halt_rows)}_{abs(hash(tuple(halt_rows)))}.csv"
        lines = ["instrument_id,available_at_utc,tradable"]
        for inst_id, ts_str, tradable_str in halt_rows:
            lines.append(f"{inst_id},{ts_str},{tradable_str}")
        (tmp_path / csv_name).write_text("\n".join(lines) + "\n", encoding="utf-8")
        source = FrameSource(
            ProviderConfig("csv_files", {"paths": [csv_name]}),
            tmp_path,
            ("instrument_id", "available_at_utc"),
        )

    profile = ExecutionProfile(
        entry_price_field="open" if use_open else "close",
        exit_price_field="open" if use_open else "close",
        min_entry_offset_bars=1,
        exit_adjustment=0,
        return_unit="decimal",
        gap_rule="endpoints_only",
        boundary_policy="cross_session",
        allow_short=allow_short,
        commission_bps=commission_bps,
        slippage_bps=slippage_bps,
    )
    decl_micro = DeclarativeMicrostructure(cal, profile, source)

    class _WeeklyMicro:
        execution_profile = profile

        def tradability_mask(self, query_grid: pd.DataFrame, *, instrument_id: str) -> pd.Series:
            mask = decl_micro.tradability_mask(query_grid, instrument_id=instrument_id)
            if session_at_strict:
                # Mirror slots/futures/slot.py:338-341 contract:
                # cal.session_at(ts, view) or cal.session_at(ts, view, frequency='1d')
                # must match row.session_id.
                strict_vals = []
                for ts, sid in zip(query_grid["timestamp_utc"], query_grid["session_id"]):
                    sess = cal.session_at(ts, "ETH") or cal.session_at(ts, "ETH", frequency="1d")
                    strict_vals.append(sess is not None and sess.session_date == str(sid))
                mask = mask & pd.Series(strict_vals, index=query_grid.index, dtype=bool)
            if recorded_queries is not None:
                for row_idx, row in query_grid.iterrows():
                    recorded_queries.append(
                        {
                            "instrument_id": instrument_id,
                            "timestamp_utc": pd.Timestamp(row["timestamp_utc"]),
                            "session_id": str(row["session_id"]),
                            "execution_price_field": row.get("execution_price_field"),
                            "side": row.get("side"),
                            "allowed": bool(mask.loc[row_idx]),
                        }
                    )
            return mask

    slot = MarketSlot(
        slot_id="cn_futures",
        calendar=cal,
        universe=_WeeklyUniverse(),
        bar_feed=_WeeklyBarFeed(),
        aux_features=_EmptyAux(),
        microstructure=_WeeklyMicro(),
    )
    return slot, grid


@pytest.mark.parametrize("session_at_strict", [False, True], ids=["DeclarativeMicro", "FuturesSessionAtMicro"])
@pytest.mark.parametrize("use_open", [True, False], ids=["open", "close"])
def test_p1_05_weekly_xshg_execution_matches_authoritative_session_id(
    tmp_path: Path,
    session_at_strict: bool,
    use_open: bool,
) -> None:
    """P1-05 counterexample: XSHG 2024-01-08..19 1w buys 100 lots instead of [0, 0] blocked orders."""
    cal = SessionCalendar("XSHG", "2024-01-08", "2024-01-19")
    open_p = {"FUT": [100.0, 100.0]}
    close_p = {"FUT": [102.0, 104.0]} if use_open else {"FUT": [100.0, 100.0]}
    queries: List[Dict[str, Any]] = []
    slot, grid = _build_weekly_calendar_slot(
        tmp_path,
        cal=cal,
        instruments=["FUT"],
        open_panel=open_p,
        close_panel=close_p,
        use_open=use_open,
        session_at_strict=session_at_strict,
        recorded_queries=queries,
    )
    idx = pd.DatetimeIndex(grid["timestamp_utc"]).tz_convert("UTC").as_unit("ns")
    assert list(grid["session_id"].astype(str)) == ["2024-01-12", "2024-01-19"]

    target_weights = pd.DataFrame({"FUT": [1.0, 1.0]}, index=idx)
    cfg = FuturesExecutionConfig(
        execution_mode="futures_contract",
        margin_rate=1.0,
        leverage=1.0,
    )
    pf, diag = simulate_futures_contract_portfolio(
        target_weights=target_weights,
        price_aligned=pd.DataFrame(close_p, index=idx),
        open_aligned=pd.DataFrame(open_p, index=idx),
        use_open=use_open,
        slot=slot,
        frequency="1w",
        init_cash=100_000.0,
        buy_cost_rate=0.0,
        sell_cost_rate=0.0,
        slippage=0.0,
        config=cfg,
        target_value_mode="target_weight",
    )

    assert diag["blocked_order_count"] == 0
    assert list(pf.lots_history["FUT"]) == [100, 100]

    buy_queries = [q for q in queries if q["side"] == "buy"]
    assert len(buy_queries) >= 1
    if use_open:
        assert buy_queries[0]["timestamp_utc"] == pd.Timestamp("2024-01-08 01:30:00+00:00")
        assert buy_queries[0]["session_id"] == "2024-01-08"
        assert buy_queries[0]["allowed"] is True
        if len(buy_queries) > 1:
            assert buy_queries[1]["timestamp_utc"] == pd.Timestamp("2024-01-15 01:30:00+00:00")
            assert buy_queries[1]["session_id"] == "2024-01-15"
    else:
        assert buy_queries[0]["timestamp_utc"] == pd.Timestamp("2024-01-12 07:00:00+00:00")
        assert buy_queries[0]["session_id"] == "2024-01-12"
        assert buy_queries[0]["allowed"] is True


@pytest.mark.parametrize("use_public_protocol", [False, True], ids=["SessionCalendar", "CalendarProtocol"])
@pytest.mark.parametrize("frequency", ["1d", "1w", "1h"])
def test_p1_05_validator_resolves_overnight_futures_session_id_without_utc_date_bug(
    use_public_protocol: bool,
    frequency: str,
) -> None:
    """Overnight futures sessions (21:00 CST = 13:00 UTC) must map to trading session_date, not UTC date."""
    # Night segment opens at 13:00 UTC (21:00 CST) on prior calendar day (open_day_offset=-1),
    # and day segment closes at 07:00 UTC (15:00 CST) on session_date.
    cal = SessionCalendar(
        "SYNTH_NIGHT_FUT",
        "2026-01-05",
        "2026-01-16",
        custom_sessions={
            "timezone": "Asia/Shanghai",
            "weekdays": [0, 1, 2, 3, 4],
            "segments": [
                {"open": "21:00", "close": "23:00", "open_day_offset": -1, "close_day_offset": -1},
                {"open": "09:00", "close": "15:00", "open_day_offset": 0, "close_day_offset": 0},
            ],
        },
    )
    if use_public_protocol:
        class _PublicCalendar:
            calendar_hash = cal.calendar_hash
            sessions = staticmethod(cal.sessions)
            session_at = staticmethod(cal.session_at)
            bar_grid = staticmethod(cal.bar_grid)

        active_cal: Any = _PublicCalendar()
    else:
        active_cal = cal

    freq_obj = Frequency.parse(frequency)
    grid = active_cal.bar_grid(
        freq_obj,
        "2026-01-05",
        "2026-01-16" if frequency != "1h" else "2026-01-06",
        view="ETH",
    )
    bar_utc_index = pd.DatetimeIndex(grid["timestamp_utc"]).tz_convert("UTC").as_unit("ns")
    session_ids = {(idx, "CU"): str(sid) for idx, sid in enumerate(grid["session_id"].tolist())}

    seen: List[Tuple[pd.Timestamp, str, str]] = []

    class _NightMicro:
        execution_profile = ExecutionProfile(
            entry_price_field="open",
            exit_price_field="close",
            min_entry_offset_bars=1,
            exit_adjustment=0,
            return_unit="decimal",
            gap_rule="endpoints_only",
            boundary_policy="cross_session",
            allow_short=True,
        )

        def tradability_mask(self, query_grid: pd.DataFrame, *, instrument_id: str) -> pd.Series:
            del instrument_id
            ts = pd.Timestamp(query_grid["timestamp_utc"].iloc[0])
            sid = str(query_grid["session_id"].iloc[0])
            field = str(query_grid["execution_price_field"].iloc[0])
            seen.append((ts, sid, field))
            return pd.Series(True, index=query_grid.index, dtype=bool)

    class _NoopFeed:
        def read_signal_bars(self, *a, **kw):
            return pd.DataFrame()

        def read_execution_bars(self, *a, **kw):
            return pd.DataFrame()

    class _NoopUniverse:
        def instrument_spec(self, instrument_id: str) -> InstrumentSpec:
            return InstrumentSpec(instrument_id, "futures", "CNY")

        def resolve_universe(self, universe_id: str, *, as_of_utc: Any):
            return ("CU",)

        def resolve_active_contract(self, instrument_id: str, *, as_of_utc: Any) -> str:
            return instrument_id

    class _NoopAux:
        def read_aux_features(self, g, *, features):
            return pd.DataFrame()

    slot = MarketSlot(
        slot_id="cn_futures",
        calendar=active_cal,
        bar_feed=_NoopFeed(),
        universe=_NoopUniverse(),
        aux_features=_NoopAux(),
        microstructure=_NightMicro(),
    )
    validator = fut_exec_mod._FuturesOrderValidator(
        slot=slot,
        bar_utc_index=bar_utc_index,
        session_ids=session_ids,
        frequency=freq_obj,
        default_execution_price_field="open",
    )

    for field in ("open", "close"):
        seen.clear()
        for bar_idx in range(len(bar_utc_index)):
            assert validator.is_mask_tradable(
                bar_idx=bar_idx,
                inst="CU",
                contract="CU",
                side="buy",
                price=100.0,
                execution_price_field=field,
            )
        assert len(seen) == len(bar_utc_index)
        if frequency == "1w" and field == "open":
            # Week 1: Mon 2026-01-05 opens on 2026-01-04 13:00Z, session_id MUST be 2026-01-05 (not 2026-01-04 or 2026-01-09).
            # Week 2: Mon 2026-01-12 opens on 2026-01-11 13:00Z, session_id MUST be 2026-01-12.
            assert seen[0] == (pd.Timestamp("2026-01-04 13:00:00+00:00"), "2026-01-05", "open")
            assert seen[1] == (pd.Timestamp("2026-01-11 13:00:00+00:00"), "2026-01-12", "open")
        elif frequency == "1w" and field == "close":
            assert seen[0] == (pd.Timestamp("2026-01-09 07:00:00+00:00"), "2026-01-09", "close")
            assert seen[1] == (pd.Timestamp("2026-01-16 07:00:00+00:00"), "2026-01-16", "close")
        elif frequency == "1d" and field == "open":
            # First session 2026-01-05 opens on 2026-01-04 13:00Z -> session_id MUST be 2026-01-05!
            assert seen[0] == (pd.Timestamp("2026-01-04 13:00:00+00:00"), "2026-01-05", "open")
        elif frequency == "1h":
            # Night bar at 2026-01-04 13:00Z belongs to session 2026-01-05!
            expected_close = (
                pd.Timestamp("2026-01-04 14:00:00+00:00")
                if field == "close"
                else pd.Timestamp("2026-01-04 13:00:00+00:00")
            )
            assert seen[0] == (expected_close, "2026-01-05", field)


def test_p1_05_native_futures_slot_night_segment_end_and_first_day_coverage() -> None:
    """Native futures slot tradability_mask must accept night segment-end close on coverage start & interior."""
    from utils.time_axis.futures import futures_calendar

    # DCE (M) night segment runs 21:00..23:00 CST (13:00Z..15:00Z on the prior calendar day).
    # Slot covers 2026-01-06..2026-01-07 so 2026-01-06 is coverage first day and its 2nd 1h night bar
    # closes at 2026-01-05 15:00Z (23:00 CST on 2026-01-05, prior to coverage start!).
    fcal = futures_calendar("M")
    cal_import = SessionCalendar(
        fcal["calendar_id"],
        "2026-01-05",
        "2026-01-07",
        rth_reference_calendar=fcal["rth_reference_calendar"],
    )
    sched_import = BarSchedule(cal_import, "1h", bucket_strategy="segment_anchored")
    import_sessions = cal_import.sessions()
    slot_rows = pd.concat([sched_import.for_session(day) for day in import_sessions], ignore_index=True)

    cal = SessionCalendar(
        fcal["calendar_id"],
        "2026-01-06",
        "2026-01-07",
        rth_reference_calendar=fcal["rth_reference_calendar"],
    )
    sched_1h = BarSchedule(cal, "1h", bucket_strategy="segment_anchored")
    sessions = cal.sessions()
    assert list(sessions.strftime("%Y-%m-%d")) == ["2026-01-06", "2026-01-07"]
    c_alive = "M2603.DCE"
    c_expiring_0106 = "M2601.DCE"
    meta = pd.DataFrame(
        [
            dict(
                instrument_id=c_alive,
                product_root="M",
                asset_class="futures",
                exchange="DCE",
                timezone=cal.timezone,
                contract_expiry="2026-03-16",
                contract_month="2026-03",
                price_adjustment="none",
                point_value=10.0,
                rth_reference_calendar=fcal["rth_reference_calendar"],
            ),
            dict(
                instrument_id=c_expiring_0106,
                product_root="M",
                asset_class="futures",
                exchange="DCE",
                timezone=cal.timezone,
                contract_expiry="2026-01-06",
                contract_month="2026-01",
                price_adjustment="none",
                point_value=10.0,
                rth_reference_calendar=fcal["rth_reference_calendar"],
            ),
        ]
    )
    bars_list = []
    for cid, oi_val in [(c_alive, 500.0), (c_expiring_0106, 100.0)]:
        bars_list.append(
            pd.DataFrame(
                {
                    "timestamp_utc": slot_rows["start_utc"],
                    "instrument_id": cid,
                    "frequency": "1h",
                    "open": 100.0,
                    "high": 102.0,
                    "low": 99.0,
                    "close": 101.0,
                    "open_interest": oi_val,
                    "volume": 500.0,
                    "source": "SYNTH",
                    "data_version": "v1",
                }
            )
        )

    with duckdb.connect(config={"threads": 1}) as conn:
        declare_futures_bars(conn, "DCE")
        import_market_bars(
            conn,
            pd.concat(bars_list, ignore_index=True),
            meta,
            bucket_strategy="segment_anchored",
            legacy_compatibility=False,
        )
        build_roll_schedule(conn, product_roots=["M"], start="2026-01-06", end="2026-01-07")
        slot = build_cn_futures_slot(conn, product_root="M", start="2026-01-06", end="2026-01-07")

        grid_1h = cal.bar_grid("1h", "2026-01-06", "2026-01-07", view="ETH", bucket_strategy="segment_anchored")
        bar_utc_index = pd.DatetimeIndex(grid_1h["timestamp_utc"]).tz_convert("UTC").as_unit("ns")
        session_ids = {(idx, "M"): str(sid) for idx, sid in enumerate(grid_1h["session_id"].tolist())}
        validator = fut_exec_mod._FuturesOrderValidator(
            slot=slot,
            bar_utc_index=bar_utc_index,
            session_ids=session_ids,
            frequency=Frequency.parse("1h"),
            default_execution_price_field="close",
        )

        # 2nd 60-minute night bar on coverage first day (2026-01-06) closes at 2026-01-05 15:00Z (23:00 CST).
        s0_slots = sched_1h.for_session("2026-01-06")
        night_seg_end_0 = pd.Timestamp(s0_slots.iloc[1]["end_utc"])
        assert night_seg_end_0 == pd.Timestamp("2026-01-05 15:00:00+00:00")
        assert night_seg_end_0.tz_convert(cal.timezone).strftime("%Y-%m-%d") == "2026-01-05"
        assert validator.is_mask_tradable(
            bar_idx=1,
            inst="M",
            contract=c_alive,
            side="buy",
            price=101.0,
            execution_price_field="close",
        ) is True

        # Interior session (2026-01-07) night segment end: 2026-01-06 15:00Z.
        s1_start_idx = len(s0_slots)
        s1_slots = sched_1h.for_session("2026-01-07")
        night_seg_end_1 = pd.Timestamp(s1_slots.iloc[1]["end_utc"])
        assert night_seg_end_1 == pd.Timestamp("2026-01-06 15:00:00+00:00")
        assert validator.is_mask_tradable(
            bar_idx=s1_start_idx + 1,
            inst="M",
            contract=c_alive,
            side="buy",
            price=101.0,
            execution_price_field="close",
        ) is True

        # Direct native microstructure checks at night segment end:
        # - close on authoritative trading day 2026-01-06 -> True (coverage first day!)
        # - open at segment end -> False
        # - wrong session_id '2026-01-06' for 2026-01-07's night segment end -> False
        # - contract expiring ON 2026-01-06 checked at 2026-01-05 15:00Z -> False (expiry uses 2026-01-06, not 2026-01-05!)
        probe_grid = pd.DataFrame(
            {
                "instrument_id": [c_alive, c_alive, c_alive, c_expiring_0106],
                "timestamp_utc": pd.DatetimeIndex(
                    [night_seg_end_0, night_seg_end_0, night_seg_end_1, night_seg_end_0],
                    tz="UTC",
                ),
                "session_id": ["2026-01-06", "2026-01-06", "2026-01-06", "2026-01-06"],
                "execution_price_field": ["close", "open", "close", "close"],
            }
        )
        alive_mask = slot.microstructure.tradability_mask(probe_grid.iloc[:3], instrument_id=c_alive)
        assert alive_mask.tolist() == [True, False, False]
        expiring_mask = slot.microstructure.tradability_mask(probe_grid.iloc[3:4], instrument_id=c_expiring_0106)
        assert expiring_mask.tolist() == [False]

        # Full execution engine regression: 2nd 60-minute night bar on coverage first day (bar key 14:00Z,
        # execution endpoint 2026-01-05 15:00Z, session_id 2026-01-06) must bind M2603.DCE and execute
        # 100 lots @ 101.0 under both hold & raise.
        night_bar_ts = bar_utc_index[1]
        assert validator._resolve_execution_context(
            bar_idx=1, inst="M", execution_price_field="close"
        ) == (night_seg_end_0, "2026-01-06")
        target_weights = pd.DataFrame({"M": 1.0}, index=bar_utc_index)
        target_weights.iloc[0, 0] = 0.0
        price_aligned = pd.DataFrame({"M": 101.0}, index=bar_utc_index)
        open_aligned = pd.DataFrame({"M": 100.0}, index=bar_utc_index)
        for policy in ("hold", "raise"):
            cfg = FuturesExecutionConfig(
                execution_mode="futures_contract",
                margin_rate=1.0,
                leverage=1.0,
                missing_execution_bar_policy=policy,
            )
            pf, diag = simulate_futures_contract_portfolio(
                target_weights=target_weights,
                price_aligned=price_aligned,
                open_aligned=open_aligned,
                use_open=False,
                slot=slot,
                frequency="1h",
                init_cash=101_000.0,
                buy_cost_rate=0.0,
                sell_cost_rate=0.0,
                slippage=0.0,
                config=cfg,
                target_value_mode="target_weight",
            )
            assert diag["missing_execution_bar_count"] == 0
            orders = pf.orders.records_readable
            night_orders = orders.loc[
                pd.to_datetime(orders["Timestamp"]) == night_bar_ts
            ].reset_index(drop=True)
            assert list(night_orders["Concrete Instrument"]) == [c_alive]
            assert list(night_orders["Lots"]) == [100]
            assert float(night_orders["Price"].iloc[0]) == pytest.approx(101.0)
            assert pf.lots_history.loc[night_bar_ts, "M"] == 100


def test_p1_05_weekly_missing_friday_close_does_not_block_monday_open(tmp_path: Path) -> None:
    """Missing Friday close on 1w must never block Monday open execution (use_open=True)."""
    cal = SessionCalendar("XSHG", "2024-01-08", "2024-01-12")
    open_p = {"FUT": [100.0]}
    close_p = {"FUT": [float("nan")]}
    queries: List[Dict[str, Any]] = []
    slot, grid = _build_weekly_calendar_slot(
        tmp_path,
        cal=cal,
        instruments=["FUT"],
        open_panel=open_p,
        close_panel=close_p,
        use_open=True,
        session_at_strict=True,
        recorded_queries=queries,
    )
    idx = pd.DatetimeIndex(grid["timestamp_utc"]).tz_convert("UTC").as_unit("ns")
    w_df = pd.DataFrame({"FUT": [1.0]}, index=idx)

    # 1. Policy='hold': Monday open buys 100 lots @ 100.0; close missing only increments diagnostic counter.
    cfg_hold = FuturesExecutionConfig(
        execution_mode="futures_contract",
        margin_rate=1.0,
        leverage=1.0,
        missing_execution_bar_policy="hold",
    )
    pf_hold, diag_hold = simulate_futures_contract_portfolio(
        target_weights=w_df,
        price_aligned=pd.DataFrame({"FUT": [100.0]}, index=idx),
        open_aligned=pd.DataFrame(open_p, index=idx),
        use_open=True,
        slot=slot,
        frequency="1w",
        init_cash=100_000.0,
        buy_cost_rate=0.0,
        sell_cost_rate=0.0,
        slippage=0.0,
        config=cfg_hold,
        target_value_mode="target_weight",
    )
    assert list(pf_hold.lots_history["FUT"]) == [100]
    assert pf_hold.value().iloc[0] == pytest.approx(100_000.0)
    assert diag_hold["blocked_order_count"] == 0
    assert diag_hold["missing_execution_bar_count"] == 1

    # 2. Policy='raise': flat/zero target never touches missing close and succeeds.
    cfg_raise = FuturesExecutionConfig(
        execution_mode="futures_contract",
        margin_rate=1.0,
        leverage=1.0,
        missing_execution_bar_policy="raise",
    )
    pf_flat, diag_flat = simulate_futures_contract_portfolio(
        target_weights=pd.DataFrame({"FUT": [0.0]}, index=idx),
        price_aligned=pd.DataFrame({"FUT": [100.0]}, index=idx),
        open_aligned=pd.DataFrame(open_p, index=idx),
        use_open=True,
        slot=slot,
        frequency="1w",
        init_cash=100_000.0,
        buy_cost_rate=0.0,
        sell_cost_rate=0.0,
        slippage=0.0,
        config=cfg_raise,
        target_value_mode="target_weight",
    )
    assert list(pf_flat.lots_history["FUT"]) == [0]
    assert diag_flat["missing_execution_bar_count"] == 0

    # 3. Policy='raise' when held through Friday close: Monday open is validated & executed first,
    #    and missing close only raises at end-of-bar close valuation.
    queries.clear()
    with pytest.raises(FuturesExecutionError, match="Missing physical close mark bar"):
        simulate_futures_contract_portfolio(
            target_weights=w_df,
            price_aligned=pd.DataFrame({"FUT": [100.0]}, index=idx),
            open_aligned=pd.DataFrame(open_p, index=idx),
            use_open=True,
            slot=slot,
            frequency="1w",
            init_cash=100_000.0,
            buy_cost_rate=0.0,
            sell_cost_rate=0.0,
            slippage=0.0,
            config=cfg_raise,
            target_value_mode="target_weight",
        )
    assert [(q["execution_price_field"], q["session_id"]) for q in queries] == [
        ("open", "2024-01-08"),
        ("close", "2024-01-12"),
    ]


@pytest.mark.parametrize("frequency", ["1d", "1w"])
def test_p1_06_deferred_roll_held_contract_valuation_numerical_counterexample(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    frequency: str,
) -> None:
    """P1-06 counterexample (1d & 1w): equity 100k, A holds 500@100 (A_NEW=200), B holds 500@100 -> 50%/50%."""
    if frequency == "1d":
        dates = pd.bdate_range("2024-01-08", periods=6)
        slot_builder_cal = None
    else:
        slot_builder_cal = SessionCalendar("XSHG", "2024-01-08", "2024-02-23")
        grid = slot_builder_cal.bar_grid("1w")
        dates = pd.DatetimeIndex(grid["timestamp_utc"]).tz_convert("UTC").as_unit("ns")
        assert len(dates) == 6

    # Bar 1 enters A_OLD (500 lots @ 100, mult=1) and B_C1 (500 lots @ 100, mult=1).
    # Bars 2 & 3: A rolls to A_NEW (200) while A_OLD (100) is blocked for 2 consecutive bars!
    open_p = {"A": [100.0, 100.0, 200.0, 200.0, 200.0, 200.0], "B": [100.0] * 6}
    close_p = {"A": [100.0, 100.0, 200.0, 200.0, 200.0, 200.0], "B": [100.0] * 6}
    c_open = {"A_OLD": [100.0] * 6, "A_NEW": [200.0] * 6, "B_C1": [100.0] * 6}
    c_close = {"A_OLD": [100.0] * 6, "A_NEW": [200.0] * 6, "B_C1": [100.0] * 6}
    contract_map = {
        (0, "A"): "A_OLD",
        (1, "A"): "A_OLD",
        (2, "A"): "A_NEW",
        (3, "A"): "A_NEW",
        (4, "A"): "A_NEW",
        (5, "A"): "A_NEW",
        **{(i, "B"): "B_C1" for i in range(6)},
    }
    specs = {
        k: InstrumentSpec(k, "futures", "CNY", lot_size=1, contract_multiplier=1.0)
        for k in ("A", "B", "A_OLD", "A_NEW", "B_C1")
    }

    if frequency == "1d":
        blocked_sids = {dates[2].strftime("%Y-%m-%d"), dates[3].strftime("%Y-%m-%d")}

        def _mask_fn(qgrid: pd.DataFrame, instrument_id: str) -> pd.Series:
            if instrument_id == "A_OLD":
                return ~qgrid["session_id"].astype(str).isin(blocked_sids)
            return pd.Series(True, index=qgrid.index, dtype=bool)

        slot = _make_contract_priced_mock_slot(
            dates=dates,
            instruments=["A", "B"],
            open_panel=open_p,
            close_panel=close_p,
            contract_open_panel=c_open,
            contract_close_panel=c_close,
            contract_map=contract_map,
            tradability_fn=_mask_fn,
            specs=specs,
            allow_short=False,
        )
    else:
        assert slot_builder_cal is not None
        # For 1w use_open=True, bar 2 & bar 3 open on Mondays 2024-01-22 and 2024-01-29!
        halt_rows = [
            ("A_OLD", "2024-01-22T01:30:00Z", "false"),
            ("A_OLD", "2024-02-05T01:30:00Z", "true"),
        ]
        slot, _ = _build_weekly_calendar_slot(
            tmp_path,
            cal=slot_builder_cal,
            instruments=["A", "B"],
            open_panel=open_p,
            close_panel=close_p,
            use_open=True,
            halt_rows=halt_rows,
            session_at_strict=True,
            contract_map=contract_map,
            contract_open_panel=c_open,
            contract_close_panel=c_close,
            specs=specs,
            allow_short=False,
        )

    observed_prev_weights: List[Dict[str, float]] = []
    orig_blend = VectorBTBacktestRunner._blend_partial_rebalance

    def _spy_blend(self, target_map: Dict[str, float], prev_weight_map: Dict[str, float]) -> Dict[str, float]:
        observed_prev_weights.append(dict(prev_weight_map))
        return orig_blend(self, target_map, prev_weight_map)

    monkeypatch.setattr(VectorBTBacktestRunner, "_blend_partial_rebalance", _spy_blend)

    runner = VectorBTBacktestRunner(
        {
            "top_k_strategy": {
                "top_k": 2,
                "score_source": "input_factor",
                "holding_period": 1,
                "init_cash": 100_000.0,
                "execution_mode": "futures_contract",
                "margin_rate": 1.0,
                "allow_short": False,
                "partial_rebalance": {"enabled": True, "trade_rate": 0.5, "min_weight": 0.01},
            }
        },
        slot=slot,
        frequency=frequency,
    )
    scores = pd.DataFrame({"A": [2.0] * 6, "B": [1.0] * 6}, index=dates)
    rebal_dates = [dates[1].to_pydatetime(), dates[2].to_pydatetime(), dates[3].to_pydatetime()]
    res = runner.run_backtest(
        scores,
        pd.DataFrame(close_p, index=dates),
        open_df=pd.DataFrame(open_p, index=dates),
        rebalance_dates=rebal_dates,
    )
    runner.close()
    assert "error" not in res, res

    pf = res["portfolio"]
    diag = res["futures_execution"]
    # Bar 1 enters 500 lots A_OLD @ 100, 500 lots B_C1 @ 100.
    assert pf.lots_history.loc[dates[1], "A"] == 500
    assert pf.lots_history.loc[dates[1], "B"] == 500
    # Bars 2 & 3 (multi-bar deferred roll): A_OLD valued at 100 (NOT A_NEW=200),
    # so prev_weight_map == {'A': 0.5, 'B': 0.5} on BOTH deferred bars!
    assert len(observed_prev_weights) == 3
    assert observed_prev_weights[1] == pytest.approx({"A": 0.5, "B": 0.5})
    assert observed_prev_weights[2] == pytest.approx({"A": 0.5, "B": 0.5})
    assert list(pf.lots_history["B"]) == [0, 500, 500, 500, 500, 500]
    assert pf.lots_history.loc[dates[2], "A"] == 500
    assert pf.lots_history.loc[dates[3], "A"] == 500
    assert diag["roll_count"] == 1
    assert diag["roll_events"][0]["deferred_bars"] == 2
    assert pd.Timestamp(diag["roll_events"][0]["timestamp"]) == dates[4]


@pytest.mark.parametrize("frequency", ["1d", "1w"])
@pytest.mark.parametrize("branch_mode", ["branch_topk", "branch_overlay", "direct"])
def test_p1_07_per_instrument_margin_rates_across_branches_and_frequencies(
    tmp_path: Path,
    frequency: str,
    branch_mode: str,
) -> None:
    """P1-07 counterexample (1d & 1w): 100k, margin_rates={'A':0.1,'B':0.2} -> A 500 lots, B 250 lots."""
    if frequency == "1d":
        dates = pd.bdate_range("2024-01-08", periods=4)
    else:
        cal = SessionCalendar("XSHG", "2024-01-08", "2024-02-02")
        grid = cal.bar_grid("1w")
        dates = pd.DatetimeIndex(grid["timestamp_utc"]).tz_convert("UTC").as_unit("ns")
        assert len(dates) == 4

    open_p = {"A": [100.0] * 4, "B": [100.0] * 4}
    close_p = {"A": [100.0] * 4, "B": [100.0] * 4}
    specs = {
        "A": InstrumentSpec("A", "futures", "CNY", lot_size=1, contract_multiplier=10.0),
        "B": InstrumentSpec("B", "futures", "CNY", lot_size=1, contract_multiplier=10.0),
    }

    if frequency == "1d":
        slot = _make_contract_priced_mock_slot(
            dates=dates,
            instruments=["A", "B"],
            open_panel=open_p,
            close_panel=close_p,
            contract_open_panel={},
            contract_close_panel={},
            contract_map={},
            specs=specs,
            allow_short=False,
        )
    else:
        slot, _ = _build_weekly_calendar_slot(
            tmp_path,
            cal=cal,
            instruments=["A", "B"],
            open_panel=open_p,
            close_panel=close_p,
            use_open=True,
            session_at_strict=True,
            specs=specs,
            allow_short=False,
        )

    if branch_mode == "direct":
        w_df = pd.DataFrame(
            {"A": [np.nan, 0.5, np.nan, np.nan], "B": [np.nan, 0.5, np.nan, np.nan]},
            index=dates,
        )
        cfg = FuturesExecutionConfig(
            execution_mode="futures_contract",
            target_weight_basis="margin",
            margin_rate=0.2,
            margin_rates={"A": 0.1, "B": 0.2},
            leverage=1.0,
        )
        pf, _ = simulate_futures_contract_portfolio(
            target_weights=w_df,
            price_aligned=pd.DataFrame(close_p, index=dates),
            open_aligned=pd.DataFrame(open_p, index=dates),
            use_open=True,
            slot=slot,
            frequency=frequency,
            init_cash=100_000.0,
            buy_cost_rate=0.0,
            sell_cost_rate=0.0,
            slippage=0.0,
            config=cfg,
            allow_short=False,
            target_value_mode="target_weight",
            instrument_specs=specs,
        )
    else:
        top_k_cfg: Dict[str, Any] = {
            "top_k": 2,
            "score_source": "input_factor",
            "holding_period": 1,
            "init_cash": 100_000.0,
            "execution_mode": "futures_contract",
            "target_weight_basis": "margin",
            "margin_rate": 0.2,
            "margin_rates": {"A": 0.1, "B": 0.2},
            "allow_short": False,
            "cost_rate": 0.0,
            "buy_cost_rate": 0.0,
            "sell_cost_rate": 0.0,
            "slippage": 0.0,
        }
        if branch_mode == "branch_overlay":
            top_k_cfg["partial_rebalance"] = {"enabled": True, "trade_rate": 1.0, "min_weight": 0.01}
        runner = VectorBTBacktestRunner({"top_k_strategy": top_k_cfg}, slot=slot, frequency=frequency)
        scores = pd.DataFrame({"A": [2.0] * 4, "B": [1.0] * 4}, index=dates)
        res = runner.run_backtest(
            scores,
            pd.DataFrame(close_p, index=dates),
            open_df=pd.DataFrame(open_p, index=dates),
            rebalance_dates=[dates[1].to_pydatetime()],
        )
        runner.close()
        assert "error" not in res, res
        pf = res["portfolio"]
        if branch_mode == "branch_overlay":
            assert runner._last_target_weights.loc[dates[1], "A"] == pytest.approx(500_000.0)
            assert runner._last_target_weights.loc[dates[1], "B"] == pytest.approx(250_000.0)

    assert pf.lots_history.loc[dates[1], "A"] == 500
    assert pf.lots_history.loc[dates[1], "B"] == 250
    assert pf.margin_used.loc[dates[1]] == pytest.approx(100_000.0)
    assert pf.margin_utilization.loc[dates[1]] == pytest.approx(1.0)


@pytest.mark.parametrize("frequency", ["1d", "1w"])
@pytest.mark.parametrize("use_open", [True, False], ids=["open", "close"])
def test_release_gate_execution_causality(
    tmp_path: Path,
    frequency: str,
    use_open: bool,
) -> None:
    """Release Gate: post-execution prices, microstructure, signals & rolls never alter earlier orders/fills."""
    if frequency == "1d":
        cal = SessionCalendar("XSHG", "2024-01-08", "2024-01-12")
        grid = cal.bar_grid("1d")
        dates = pd.DatetimeIndex(grid["timestamp_utc"]).tz_convert("UTC").as_unit("ns")
        # 5 daily bars
        base_open = {"A": [100.0, 101.0, 102.0, 103.0, 104.0], "B": [100.0, 102.0, 104.0, 106.0, 108.0]}
        base_close = {"A": [100.5, 101.5, 102.5, 103.5, 104.5], "B": [101.0, 103.0, 105.0, 107.0, 109.0]}
        base_scores = pd.DataFrame(
            {"A": [2.0, 2.0, 1.0, 1.0, 1.0], "B": [1.0, 1.0, 2.0, 2.0, 2.0]},
            index=dates,
        )
        # Future perturbations strictly after bar 1 execution:
        # - For use_open=True: bar 1 close changes, plus bars 2..4 prices, signals, and mid-day halt at bar 1 12:00 CST (04:00Z)
        # - For use_open=False: bars 2..4 prices, signals, and halt at bar 2 open
        fut_open = {
            "A": [100.0, 101.0, 888.0, 777.0, 666.0],
            "B": [100.0, 102.0, 999.0, 888.0, 777.0],
        }
        fut_close = {
            "A": [100.5, 250.0 if use_open else 101.5, 889.0, 778.0, 667.0],
            "B": [101.0, 260.0 if use_open else 103.0, 998.0, 887.0, 776.0],
        }
        fut_scores = pd.DataFrame(
            {"A": [2.0, 2.0, 99.0, 99.0, 99.0], "B": [1.0, 1.0, -99.0, -99.0, -99.0]},
            index=dates,
        )
        halt_ts = "2024-01-09T04:00:00Z" if use_open else "2024-01-10T01:30:00Z"
        restore_ts = "2024-01-11T01:30:00Z"
        rebal_bars = [dates[1].to_pydatetime(), dates[3].to_pydatetime()]
        cutoff_pos = 1
    else:
        cal = SessionCalendar("XSHG", "2024-01-08", "2024-01-26")
        grid = cal.bar_grid("1w")
        dates = pd.DatetimeIndex(grid["timestamp_utc"]).tz_convert("UTC").as_unit("ns")
        assert len(dates) == 3
        # 3 weekly bars: W1 (Jan 08..12), W2 (Jan 15..19), W3 (Jan 22..26)
        base_open = {"A": [100.0, 104.0, 108.0], "B": [100.0, 102.0, 104.0]}
        base_close = {"A": [102.0, 106.0, 110.0], "B": [101.0, 103.0, 105.0]}
        base_scores = pd.DataFrame({"A": [2.0, 2.0, 1.0], "B": [1.0, 1.0, 2.0]}, index=dates)
        # Future perturbations strictly after W2 (bar 1) execution:
        # For use_open=True, W2 executes Mon 2024-01-15 01:30Z:
        # mutate Tue..Fri microstructure halt (2024-01-16T01:30:00Z), W2 close, and all of W3!
        # For use_open=False, W2 executes Fri 2024-01-19 07:00Z:
        # mutate W3 microstructure halt (2024-01-22T01:30:00Z) and all of W3!
        fut_open = {"A": [100.0, 104.0, 777.0], "B": [100.0, 102.0, 888.0]}
        fut_close = {
            "A": [102.0, 250.0 if use_open else 106.0, 779.0],
            "B": [101.0, 260.0 if use_open else 103.0, 889.0],
        }
        fut_scores = pd.DataFrame({"A": [2.0, 2.0, -50.0], "B": [1.0, 1.0, 50.0]}, index=dates)
        halt_ts = "2024-01-16T01:30:00Z" if use_open else "2024-01-22T01:30:00Z"
        restore_ts = "2024-01-24T01:30:00Z"
        rebal_bars = [dates[1].to_pydatetime(), dates[2].to_pydatetime()]
        cutoff_pos = 1

    def _run_case(
        open_p: Dict[str, List[float]],
        close_p: Dict[str, List[float]],
        scores_df: pd.DataFrame,
        halts: Optional[List[Tuple[str, str, str]]],
        extra_contract_future: Optional[Dict[Tuple[int, str], str]] = None,
    ):
        specs = {
            k: InstrumentSpec(k, "futures", "CNY", lot_size=1, contract_multiplier=10.0)
            for k in ("A", "B", "A_FUT")
        }
        if frequency == "1d":
            # Build daily slot backed by SessionCalendar + DeclarativeMicrostructure
            slot, _ = _build_weekly_calendar_slot(
                tmp_path,
                cal=cal,
                instruments=["A", "B"],
                open_panel=open_p,
                close_panel=close_p,
                use_open=use_open,
                halt_rows=halts,
                session_at_strict=True,
                contract_map=extra_contract_future,
                specs=specs,
            )
            # Replace BarFeed with 1d session_ids
            sids_1d = grid["session_id"].astype(str).tolist()

            class _DailyFeed:
                def read_signal_bars(self, *a, **kw):
                    return pd.DataFrame()

                def read_execution_bars(self, req_insts, freq, *, start_utc, end_utc):
                    rows = []
                    for pos, (utc_ts, sid) in enumerate(zip(dates, sids_1d)):
                        for inst in req_insts:
                            if inst not in open_p:
                                continue
                            cid = (extra_contract_future or {}).get((pos, inst), inst)
                            rows.append(
                                {
                                    "timestamp_utc": utc_ts,
                                    "session_id": sid,
                                    "instrument_id": inst,
                                    "concrete_instrument_id": cid,
                                    "open": open_p[inst][pos],
                                    "close": close_p[inst][pos],
                                    "volume": 1_000_000.0,
                                    "money": 1_000_000.0 * close_p[inst][pos],
                                }
                            )
                    return pd.DataFrame(rows)

            slot = replace(slot, bar_feed=_DailyFeed())
        else:
            slot, _ = _build_weekly_calendar_slot(
                tmp_path,
                cal=cal,
                instruments=["A", "B"],
                open_panel=open_p,
                close_panel=close_p,
                use_open=use_open,
                halt_rows=halts,
                session_at_strict=True,
                contract_map=extra_contract_future,
                specs=specs,
            )

        runner = VectorBTBacktestRunner(
            {
                "top_k_strategy": {
                    "top_k": 1,
                    "score_source": "input_factor",
                    "holding_period": 1,
                    "init_cash": 100_000.0,
                    "execution_mode": "futures_contract",
                    "margin_rate": 0.5,
                    "allow_short": False,
                }
            },
            slot=slot,
            frequency=frequency,
        )
        res = runner.run_backtest(
            scores_df,
            pd.DataFrame(close_p, index=dates),
            open_df=pd.DataFrame(open_p, index=dates) if use_open else None,
            rebalance_dates=rebal_bars,
        )
        runner.close()
        assert "error" not in res, res
        return res["portfolio"]

    pf_base = _run_case(base_open, base_close, base_scores, None, None)
    pf_mutated = _run_case(
        fut_open,
        fut_close,
        fut_scores,
        [("A", halt_ts, "false"), ("A", restore_ts, "true")],
        {(len(dates) - 1, "A"): "A_FUT"},
    )

    cutoff_ts = dates[cutoff_pos]
    orders_base = pf_base.orders.records_readable
    orders_mut = pf_mutated.orders.records_readable
    ord_base_prefix = orders_base.loc[pd.to_datetime(orders_base["Timestamp"]) <= cutoff_ts].reset_index(drop=True)
    ord_mut_prefix = orders_mut.loc[pd.to_datetime(orders_mut["Timestamp"]) <= cutoff_ts].reset_index(drop=True)
    assert not ord_base_prefix.empty
    pd.testing.assert_frame_equal(ord_base_prefix, ord_mut_prefix)

    # Lots through cutoff bar must be identical.
    pd.testing.assert_frame_equal(
        pf_base.lots_history.iloc[: cutoff_pos + 1],
        pf_mutated.lots_history.iloc[: cutoff_pos + 1],
    )
    if not use_open:
        # Under close execution, even end-of-bar equity & margin at cutoff are identical.
        pd.testing.assert_series_equal(
            pf_base.value().iloc[: cutoff_pos + 1],
            pf_mutated.value().iloc[: cutoff_pos + 1],
        )
    else:
        # Under open execution, all bars strictly before cutoff_pos have identical equity & margin.
        pd.testing.assert_series_equal(
            pf_base.value().iloc[:cutoff_pos],
            pf_mutated.value().iloc[:cutoff_pos],
        )


@pytest.mark.parametrize("omit_concrete_col", [True, False], ids=["fallback_resolve", "override_bar_end_col"])
def test_release_gate_weekly_open_midweek_roll_prefix_causality(
    tmp_path: Path,
    omit_concrete_col: bool,
) -> None:
    """Mid-week roll (2024-01-10 A_OLD -> A_NEW) must never alter Monday 2024-01-08 open contract or price."""
    cal = SessionCalendar("XSHG", "2024-01-08", "2024-01-19")
    grid = cal.bar_grid("1w")
    dates = pd.DatetimeIndex(grid["timestamp_utc"]).tz_convert("UTC").as_unit("ns")
    assert len(dates) == 2

    specs = {
        k: InstrumentSpec(k, "futures", "CNY", lot_size=1, contract_multiplier=10.0)
        for k in ("A", "A_OLD", "A_NEW")
    }
    c_open = {"A_OLD": [100.0, 102.0], "A_NEW": [200.0, 204.0]}
    c_close = {"A_OLD": [101.0, 103.0], "A_NEW": [202.0, 206.0]}

    def _run_weekly_open(roll_at_utc: Optional[pd.Timestamp]):
        class _MidweekRollUniverse:
            def resolve_universe(self, universe_id: str, *, as_of_utc: Any) -> Tuple[str, ...]:
                del universe_id, as_of_utc
                return ("A",)

            def resolve_active_contract(self, instrument_id: str, *, as_of_utc: Any) -> str:
                if instrument_id != "A":
                    return instrument_id
                ts = pd.Timestamp(as_of_utc)
                ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
                if roll_at_utc is not None and ts >= roll_at_utc:
                    return "A_NEW"
                return "A_OLD"

            def instrument_spec(self, contract_id: str) -> InstrumentSpec:
                return specs[contract_id]

        class _MidweekRollFeed:
            def read_signal_bars(self, *a, **kw):
                return pd.DataFrame()

            def read_execution_bars(self, req_insts, freq, *, start_utc, end_utc):
                del freq
                start_ts = pd.Timestamp(start_utc)
                end_ts = pd.Timestamp(end_utc)
                start_ts = start_ts.tz_localize("UTC") if start_ts.tzinfo is None else start_ts.tz_convert("UTC")
                end_ts = end_ts.tz_localize("UTC") if end_ts.tzinfo is None else end_ts.tz_convert("UTC")
                rows: List[Dict[str, Any]] = []
                for pos, (utc_ts, sid) in enumerate(zip(dates, grid["session_id"].astype(str))):
                    if utc_ts < start_ts or utc_ts > end_ts:
                        continue
                    for inst in req_insts:
                        if inst == "A":
                            # Continuous bar keyed at Friday close utc_ts: reflects A_NEW if rolled by Friday!
                            end_cid = "A_NEW" if (roll_at_utc is not None and utc_ts >= roll_at_utc) else "A_OLD"
                            row: Dict[str, Any] = {
                                "timestamp_utc": utc_ts,
                                "session_id": sid,
                                "instrument_id": "A",
                                "open": c_open[end_cid][pos],
                                "close": c_close[end_cid][pos],
                                "volume": 1_000_000.0,
                            }
                            if not omit_concrete_col:
                                row["concrete_instrument_id"] = end_cid
                            rows.append(row)
                        elif inst in c_open:
                            rows.append(
                                {
                                    "timestamp_utc": utc_ts,
                                    "session_id": sid,
                                    "instrument_id": inst,
                                    "concrete_instrument_id": inst,
                                    "open": c_open[inst][pos],
                                    "close": c_close[inst][pos],
                                    "volume": 1_000_000.0,
                                }
                            )
                return pd.DataFrame(rows)

        base_slot, _ = _build_weekly_calendar_slot(
            tmp_path,
            cal=cal,
            instruments=["A"],
            open_panel={"A": [100.0, 102.0]},
            close_panel={"A": [101.0, 103.0]},
            use_open=True,
            session_at_strict=True,
            specs=specs,
        )
        slot = replace(base_slot, universe=_MidweekRollUniverse(), bar_feed=_MidweekRollFeed())
        cfg = FuturesExecutionConfig(
            execution_mode="futures_contract",
            margin_rate=1.0,
            leverage=1.0,
        )
        return simulate_futures_contract_portfolio(
            target_weights=pd.DataFrame({"A": [1.0, 1.0]}, index=dates),
            price_aligned=pd.DataFrame({"A": [101.0, 103.0]}, index=dates),
            open_aligned=pd.DataFrame({"A": [100.0, 102.0]}, index=dates),
            use_open=True,
            slot=slot,
            frequency="1w",
            init_cash=100_000.0,
            buy_cost_rate=0.0,
            sell_cost_rate=0.0,
            slippage=0.0,
            config=cfg,
            target_value_mode="target_weight",
            instrument_specs=specs,
        )

    pf_no_roll, diag_no_roll = _run_weekly_open(None)
    pf_midweek_roll, diag_midweek_roll = _run_weekly_open(pd.Timestamp("2024-01-10 01:30:00+00:00"))

    w1_ts = dates[0]
    orders_base_w1 = pf_no_roll.orders.records_readable.loc[
        pd.to_datetime(pf_no_roll.orders.records_readable["Timestamp"]) == w1_ts
    ].reset_index(drop=True)
    orders_roll_w1 = pf_midweek_roll.orders.records_readable.loc[
        pd.to_datetime(pf_midweek_roll.orders.records_readable["Timestamp"]) == w1_ts
    ].reset_index(drop=True)

    # Week 1 Monday open MUST buy 100 lots of A_OLD @ 100.0 in BOTH runs!
    pd.testing.assert_frame_equal(orders_base_w1, orders_roll_w1)
    assert list(orders_roll_w1["Concrete Instrument"]) == ["A_OLD"]
    assert list(orders_roll_w1["Lots"]) == [100]
    assert float(orders_roll_w1["Price"].iloc[0]) == pytest.approx(100.0)
    assert pf_midweek_roll.lots_history.loc[w1_ts, "A"] == 100
    assert pf_midweek_roll.value().loc[w1_ts] == pytest.approx(pf_no_roll.value().loc[w1_ts])
    assert diag_no_roll["roll_count"] == 0
    # Week 2 Monday open sees A_NEW and executes ROLL_CLOSE(A_OLD) -> ROLL_OPEN(A_NEW).
    assert diag_midweek_roll["roll_count"] == 1
    assert diag_midweek_roll["roll_events"][0]["from_contract"] == "A_OLD"
    assert diag_midweek_roll["roll_events"][0]["to_contract"] == "A_NEW"


@pytest.mark.parametrize("include_logical_spec", [True, False])
@pytest.mark.parametrize(
    "scenario",
    [
        "missing_physical_bar",
        "missing_endpoint_binding_raise",
        "missing_endpoint_binding_none",
    ],
)
def test_release_gate_weekly_open_midweek_roll_missing_endpoint_data(
    tmp_path: Path,
    scenario: str,
    include_logical_spec: bool,
) -> None:
    """Missing endpoint physical bar or contract binding must trigger missing-data policy, not Friday roll price/contract."""
    cal = SessionCalendar("XSHG", "2024-01-08", "2024-01-19")
    grid = cal.bar_grid("1w")
    dates = pd.DatetimeIndex(grid["timestamp_utc"]).tz_convert("UTC").as_unit("ns")
    assert len(dates) == 2

    spec_ids = ("A", "A_OLD", "A_NEW") if include_logical_spec else ("A_OLD", "A_NEW")
    specs = {
        k: InstrumentSpec(k, "futures", "CNY", lot_size=1, contract_multiplier=10.0)
        for k in spec_ids
    }
    roll_at_utc = pd.Timestamp("2024-01-10 01:30:00+00:00")
    c_open = {"A_OLD": [100.0, 102.0], "A_NEW": [200.0, 204.0]}
    c_close = {"A_OLD": [101.0, 103.0], "A_NEW": [202.0, 206.0]}

    class _MissingEndpointUniverse:
        def resolve_universe(self, universe_id: str, *, as_of_utc: Any) -> Tuple[str, ...]:
            del universe_id, as_of_utc
            return ("A",)

        def resolve_active_contract(self, instrument_id: str, *, as_of_utc: Any) -> Optional[str]:
            if instrument_id != "A":
                return instrument_id
            ts = pd.Timestamp(as_of_utc)
            ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
            if ts >= roll_at_utc:
                return "A_NEW"
            if scenario == "missing_endpoint_binding_raise":
                raise LookupError("missing active contract binding at Monday open")
            if scenario == "missing_endpoint_binding_none":
                return None
            return "A_OLD"

        def instrument_spec(self, contract_id: str) -> InstrumentSpec:
            return specs[contract_id]

    class _MissingEndpointFeed:
        def read_signal_bars(self, *a, **kw):
            return pd.DataFrame()

        def read_execution_bars(self, req_insts, freq, *, start_utc, end_utc):
            del freq
            start_ts = pd.Timestamp(start_utc)
            end_ts = pd.Timestamp(end_utc)
            start_ts = start_ts.tz_localize("UTC") if start_ts.tzinfo is None else start_ts.tz_convert("UTC")
            end_ts = end_ts.tz_localize("UTC") if end_ts.tzinfo is None else end_ts.tz_convert("UTC")
            rows: List[Dict[str, Any]] = []
            for pos, (utc_ts, sid) in enumerate(zip(dates, grid["session_id"].astype(str))):
                if utc_ts < start_ts or utc_ts > end_ts:
                    continue
                for inst in req_insts:
                    if inst == "A":
                        # Friday-keyed continuous bar sees A_NEW (200.0) because roll happened on 2024-01-10.
                        row: Dict[str, Any] = {
                            "timestamp_utc": utc_ts,
                            "session_id": sid,
                            "instrument_id": "A",
                            "open": c_open["A_NEW"][pos],
                            "close": c_close["A_NEW"][pos],
                            "volume": 1_000_000.0,
                        }
                        if scenario != "missing_physical_bar":
                            row["concrete_instrument_id"] = "A_NEW"
                        rows.append(row)
                    elif inst == "A_NEW":
                        rows.append(
                            {
                                "timestamp_utc": utc_ts,
                                "session_id": sid,
                                "instrument_id": inst,
                                "concrete_instrument_id": inst,
                                "open": c_open[inst][pos],
                                "close": c_close[inst][pos],
                                "volume": 1_000_000.0,
                            }
                        )
                    elif inst == "A_OLD" and scenario != "missing_physical_bar":
                        rows.append(
                            {
                                "timestamp_utc": utc_ts,
                                "session_id": sid,
                                "instrument_id": inst,
                                "concrete_instrument_id": inst,
                                "open": c_open[inst][pos],
                                "close": c_close[inst][pos],
                                "volume": 1_000_000.0,
                            }
                        )
            return pd.DataFrame(rows)

    base_slot, _ = _build_weekly_calendar_slot(
        tmp_path,
        cal=cal,
        instruments=["A"],
        open_panel={"A": [100.0, 102.0]},
        close_panel={"A": [101.0, 103.0]},
        use_open=True,
        session_at_strict=True,
        specs=specs,
    )
    slot = replace(base_slot, universe=_MissingEndpointUniverse(), bar_feed=_MissingEndpointFeed())

    def _run_with_policy(policy: str):
        cfg = FuturesExecutionConfig(
            execution_mode="futures_contract",
            margin_rate=1.0,
            leverage=1.0,
            missing_execution_bar_policy=policy,
        )
        return simulate_futures_contract_portfolio(
            target_weights=pd.DataFrame({"A": [1.0, 1.0]}, index=dates),
            price_aligned=pd.DataFrame({"A": [202.0, 206.0]}, index=dates),
            open_aligned=pd.DataFrame({"A": [200.0, 204.0]}, index=dates),
            use_open=True,
            slot=slot,
            frequency="1w",
            init_cash=100_000.0,
            buy_cost_rate=0.0,
            sell_cost_rate=0.0,
            slippage=0.0,
            config=cfg,
            target_value_mode="target_weight",
            instrument_specs=specs,
        )

    pf_hold, diag_hold = _run_with_policy("hold")
    w1_ts = dates[0]
    orders_w1 = pf_hold.orders.records_readable.loc[
        pd.to_datetime(pf_hold.orders.records_readable["Timestamp"]) == w1_ts
    ]
    assert orders_w1.empty
    assert pf_hold.lots_history.loc[w1_ts, "A"] == 0
    assert diag_hold["missing_execution_bar_count"] == 1

    with pytest.raises(FuturesExecutionError):
        _run_with_policy("raise")


@pytest.mark.parametrize("frequency", ["1d", "1w"])
@pytest.mark.parametrize("use_open", [True, False], ids=["open", "close"])
def test_release_gate_position_accounting_invariants(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    frequency: str,
    use_open: bool,
) -> None:
    """Release Gate: bar-by-bar equity, PnL/fees conservation, margin_used, asset_values & prev_weight_map."""
    if frequency == "1d":
        cal = SessionCalendar("XSHG", "2024-01-08", "2024-01-16")
        grid = cal.bar_grid("1d")
        dates = pd.DatetimeIndex(grid["timestamp_utc"]).tz_convert("UTC").as_unit("ns")
        # 7 bars:
        # Bar 0: flat (no T-1 signal)
        # Bar 1: enter A_C1 (mr=0.1) & B_C1 (mr=0.2)
        # Bar 2: A rolls to A_C2, A_C1 deferred (blocked on bar 2) -> A_C1 valued at A_C1 price!
        # Bar 3: A_C1 unblocks -> rolls into A_C2
        # Bar 4: rebalance replaces B with C (mr=0.25)
        # Bar 5..6: hold A_C2 & C_C1 with price moves
        assert len(dates) == 7
        open_p = {
            "A": [100.0, 100.0, 200.0, 204.0, 206.0, 208.0, 210.0],
            "B": [100.0, 100.0, 102.0, 104.0, 106.0, 108.0, 110.0],
            "C": [50.0, 50.0, 51.0, 52.0, 54.0, 55.0, 56.0],
        }
        close_p = {
            "A": [100.0, 102.0, 202.0, 205.0, 207.0, 209.0, 212.0],
            "B": [100.0, 101.0, 103.0, 105.0, 107.0, 109.0, 111.0],
            "C": [50.0, 50.0, 51.5, 53.0, 54.5, 55.5, 57.0],
        }
        c_open = {
            "A_C1": [100.0, 100.0, 103.0, 104.0, 105.0, 106.0, 107.0],
            "A_C2": [198.0, 199.0, 200.0, 204.0, 206.0, 208.0, 210.0],
            "B_C1": open_p["B"],
            "C_C1": open_p["C"],
        }
        c_close = {
            "A_C1": [100.0, 102.0, 103.5, 104.5, 105.5, 106.5, 107.5],
            "A_C2": [199.0, 201.0, 202.0, 205.0, 207.0, 209.0, 212.0],
            "B_C1": close_p["B"],
            "C_C1": close_p["C"],
        }
        halt_ts = "2024-01-10T01:30:00Z" if use_open else "2024-01-10T07:00:00Z"
        restore_ts = "2024-01-11T01:30:00Z"
        n = 7
    else:
        cal = SessionCalendar("XSHG", "2024-01-08", "2024-03-01")
        grid = cal.bar_grid("1w")
        dates = pd.DatetimeIndex(grid["timestamp_utc"]).tz_convert("UTC").as_unit("ns")
        assert len(dates) == 7
        open_p = {
            "A": [100.0, 100.0, 200.0, 204.0, 206.0, 208.0, 210.0],
            "B": [100.0, 100.0, 102.0, 104.0, 106.0, 108.0, 110.0],
            "C": [50.0, 50.0, 51.0, 52.0, 54.0, 55.0, 56.0],
        }
        close_p = {
            "A": [100.0, 102.0, 202.0, 205.0, 207.0, 209.0, 212.0],
            "B": [100.0, 101.0, 103.0, 105.0, 107.0, 109.0, 111.0],
            "C": [50.0, 50.0, 51.5, 53.0, 54.5, 55.5, 57.0],
        }
        c_open = {
            "A_C1": [100.0, 100.0, 103.0, 104.0, 105.0, 106.0, 107.0],
            "A_C2": [198.0, 199.0, 200.0, 204.0, 206.0, 208.0, 210.0],
            "B_C1": open_p["B"],
            "C_C1": open_p["C"],
        }
        c_close = {
            "A_C1": [100.0, 102.0, 103.5, 104.5, 105.5, 106.5, 107.5],
            "A_C2": [199.0, 201.0, 202.0, 205.0, 207.0, 209.0, 212.0],
            "B_C1": close_p["B"],
            "C_C1": close_p["C"],
        }
        # Bar 2 is week 2024-01-22..26
        halt_ts = "2024-01-22T01:30:00Z" if use_open else "2024-01-26T07:00:00Z"
        restore_ts = "2024-01-29T01:30:00Z"
        n = 7

    contract_map = {
        **{(i, "A"): ("A_C1" if i < 2 else "A_C2") for i in range(n)},
        **{(i, "B"): "B_C1" for i in range(n)},
        **{(i, "C"): "C_C1" for i in range(n)},
    }
    specs = {
        "A": InstrumentSpec("A", "futures", "CNY", lot_size=1, contract_multiplier=10.0),
        "B": InstrumentSpec("B", "futures", "CNY", lot_size=1, contract_multiplier=10.0),
        "C": InstrumentSpec("C", "futures", "CNY", lot_size=1, contract_multiplier=10.0),
        "A_C1": InstrumentSpec("A_C1", "futures", "CNY", lot_size=1, contract_multiplier=10.0),
        "A_C2": InstrumentSpec("A_C2", "futures", "CNY", lot_size=1, contract_multiplier=10.0),
        "B_C1": InstrumentSpec("B_C1", "futures", "CNY", lot_size=1, contract_multiplier=10.0),
        "C_C1": InstrumentSpec("C_C1", "futures", "CNY", lot_size=1, contract_multiplier=10.0),
    }
    halt_rows = [("A_C1", halt_ts, "false"), ("A_C1", restore_ts, "true")]

    slot, _ = _build_weekly_calendar_slot(
        tmp_path,
        cal=cal,
        instruments=["A", "B", "C"],
        open_panel=open_p,
        close_panel=close_p,
        use_open=use_open,
        halt_rows=halt_rows,
        session_at_strict=True,
        contract_map=contract_map,
        contract_open_panel=c_open,
        contract_close_panel=c_close,
        specs=specs,
        commission_bps=10.0,
        slippage_bps=2.0,
        allow_short=False,
    )
    if frequency == "1d":
        sids = grid["session_id"].astype(str).tolist()

        class _DailyContractFeed:
            def read_signal_bars(self, *a, **kw):
                return pd.DataFrame()

            def read_execution_bars(self, req_insts, freq, *, start_utc, end_utc):
                rows = []
                for pos, (utc_ts, sid) in enumerate(zip(dates, sids)):
                    for inst in req_insts:
                        if inst in open_p:
                            o_px, c_px = open_p[inst][pos], close_p[inst][pos]
                            cid = contract_map[(pos, inst)]
                        elif inst in c_open:
                            o_px, c_px = c_open[inst][pos], c_close[inst][pos]
                            cid = inst
                        else:
                            continue
                        rows.append(
                            {
                                "timestamp_utc": utc_ts,
                                "session_id": sid,
                                "instrument_id": inst,
                                "concrete_instrument_id": cid,
                                "open": o_px,
                                "close": c_px,
                                "volume": 1_000_000.0,
                                "money": 1_000_000.0 * c_px,
                            }
                        )
                return pd.DataFrame(rows)

        class _DailyContractUniverse:
            def resolve_universe(self, universe_id: str, *, as_of_utc: Any) -> Tuple[str, ...]:
                del universe_id, as_of_utc
                return ("A", "B", "C")

            def resolve_active_contract(self, instrument_id: str, *, as_of_utc: Any) -> str:
                ts = pd.Timestamp(as_of_utc)
                ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
                if instrument_id == "A":
                    return "A_C2" if ts >= dates[2].normalize() else "A_C1"
                if instrument_id in ("B", "C"):
                    return f"{instrument_id}_C1"
                return instrument_id

            def instrument_spec(self, contract_id: str) -> InstrumentSpec:
                return specs[contract_id]

        slot = replace(slot, universe=_DailyContractUniverse(), bar_feed=_DailyContractFeed())

    margin_rates = {"A": 0.10, "B": 0.20, "C": 0.25}
    scores = pd.DataFrame(
        {
            "A": [3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0],
            "B": [2.0, 2.0, 2.0, 1.0, 1.0, 1.0, 1.0],
            "C": [1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0],
        },
        index=dates,
    )
    init_cash = 100_000.0
    rebalance_bars = [
        dates[1].to_pydatetime(),
        dates[2].to_pydatetime(),
        dates[4].to_pydatetime(),
        dates[5].to_pydatetime(),
    ]
    observed_decisions: Dict[pd.Timestamp, Tuple[Dict[str, float], float]] = {}
    orig_eval = SharedPortfolioPolicy.evaluate_bar

    def _spy_eval(self, *, ctx, date, account, exposure_by_date=None):
        ts_key = pd.Timestamp(date)
        if ctx.norm_bar_fn(date) in ctx.rebalance_set:
            observed_decisions[ts_key] = (dict(account.prev_weight_map()), float(account.nav()))
        return orig_eval(self, ctx=ctx, date=date, account=account, exposure_by_date=exposure_by_date)

    monkeypatch.setattr(SharedPortfolioPolicy, "evaluate_bar", _spy_eval)

    runner = VectorBTBacktestRunner(
        {
            "top_k_strategy": {
                "top_k": 2,
                "score_source": "input_factor",
                "holding_period": 1,
                "init_cash": init_cash,
                "execution_mode": "futures_contract",
                "target_weight_basis": "margin",
                "margin_rate": 0.20,
                "margin_rates": margin_rates,
                "leverage": 1.0,
                "roll_sizing": "match_notional",
                "allow_short": False,
                "cost_rate": 0.001,
                "buy_cost_rate": 0.001,
                "sell_cost_rate": 0.001,
                "slippage": 0.0002,
            }
        },
        slot=slot,
        frequency=frequency,
    )
    res = runner.run_backtest(
        scores,
        pd.DataFrame(close_p, index=dates),
        open_df=pd.DataFrame(open_p, index=dates) if use_open else None,
        rebalance_dates=rebalance_bars,
    )
    runner.close()
    assert "error" not in res, res

    pf = res["portfolio"]
    diag = res["futures_execution"]
    orders = pf.orders.records_readable
    trades = pf.trades.records_readable
    equity = pf.value()
    asset_vals = pf.asset_value()
    lots_hist = pf.lots_history
    margin_used = pf.margin_used
    margin_util = pf.margin_utilization

    # 1. Deferred roll occurred on bar 2 and completed on bar 3.
    assert diag["roll_deferred_count"] == 1
    assert diag["roll_count"] == 1
    assert diag["roll_events"][0]["from_contract"] == "A_C1"
    assert diag["roll_events"][0]["to_contract"] == "A_C2"

    # 2. Exact total PnL + fee conservation across all closed and open trades.
    assert equity.iloc[-1] - init_cash == pytest.approx(float(trades["PnL"].sum()), abs=1e-6)
    assert float(orders["Fees"].sum()) == pytest.approx(diag["total_transaction_cost"], abs=1e-8)
    assert float(trades["Fees"].sum()) == pytest.approx(diag["total_transaction_cost"], abs=1e-8)

    # 3. Independent shadow ledger: reconstruct bar-by-bar equity, cash/margin solvency,
    #    margin_used, margin_utilization (with independent equity denominator), and decision prev_weight_map.
    fee_rate = 0.001 + 0.0002
    mult = 10.0
    shadow_positions: Dict[str, Tuple[str, int, float]] = {}  # inst -> (cid, signed_lots, avg_entry_price)
    shadow_realized_pnl = 0.0
    shadow_fees_paid = 0.0
    exec_price_table = c_open if use_open else c_close
    rebal_ts_set = {pd.Timestamp(d) for d in rebalance_bars}

    def _shadow_equity_at(pos_idx: int, px_table: Dict[str, List[float]]) -> float:
        unrealized = sum(
            float(lots) * (px_table[cid][pos_idx] - avg_px) * mult
            for cid, lots, avg_px in shadow_positions.values()
        )
        return init_cash + shadow_realized_pnl + unrealized - shadow_fees_paid

    for pos, dt in enumerate(dates):
        bar_orders = orders.loc[pd.to_datetime(orders["Timestamp"]) == dt]
        # Verify decision-point prev_weight_map & nav BEFORE rebalance orders execute (after roll_close).
        pre_rebal_orders = bar_orders.loc[bar_orders["Order Type"] == "ROLL_CLOSE"]
        for _, row in pre_rebal_orders.iterrows():
            inst = str(row["Column"])
            fill_px = float(row["Price"])
            fill_lots = int(row["Lots"])
            expected_fee = float(fill_lots) * fill_px * mult * fee_rate
            assert float(row["Fees"]) == pytest.approx(expected_fee, abs=1e-8)
            shadow_fees_paid += expected_fee
            cid, cur_lots, avg_px = shadow_positions.pop(inst)
            assert cid == str(row["Concrete Instrument"])
            assert abs(cur_lots) == fill_lots
            shadow_realized_pnl += float(cur_lots) * (fill_px - avg_px) * mult

        if dt in rebal_ts_set:
            assert dt in observed_decisions
            obs_weights, obs_nav = observed_decisions[dt]
            decision_equity = _shadow_equity_at(pos, exec_price_table)
            assert obs_nav == pytest.approx(decision_equity, abs=1e-6)
            expected_weights: Dict[str, float] = {}
            for inst, (cid, lots, _avg_px) in sorted(shadow_positions.items()):
                notional = float(lots) * exec_price_table[cid][pos] * mult
                expected_weights[inst] = (notional * margin_rates[inst]) / decision_equity
            assert obs_weights == pytest.approx(expected_weights, abs=1e-9)
            if pos == 2:
                # Bar 2 deferred roll: A must still be valued at A_C1, NOT A_C2!
                assert "A" in shadow_positions and shadow_positions["A"][0] == "A_C1"

        non_roll_close_orders = bar_orders.loc[bar_orders["Order Type"] != "ROLL_CLOSE"]
        for _, row in non_roll_close_orders.iterrows():
            inst = str(row["Column"])
            cid = str(row["Concrete Instrument"])
            signed_delta = int(row["Signed Lots"])
            fill_px = float(row["Price"])
            expected_fee = float(abs(signed_delta)) * fill_px * mult * fee_rate
            assert float(row["Fees"]) == pytest.approx(expected_fee, abs=1e-8)
            shadow_fees_paid += expected_fee
            if inst not in shadow_positions:
                shadow_positions[inst] = (cid, signed_delta, fill_px)
            else:
                prev_cid, prev_lots, prev_avg = shadow_positions[inst]
                assert prev_cid == cid
                if prev_lots * signed_delta > 0:
                    new_lots = prev_lots + signed_delta
                    new_avg = (prev_avg * abs(prev_lots) + fill_px * abs(signed_delta)) / float(abs(new_lots))
                    shadow_positions[inst] = (cid, new_lots, new_avg)
                else:
                    close_abs = min(abs(prev_lots), abs(signed_delta))
                    sign_held = 1 if prev_lots > 0 else -1
                    shadow_realized_pnl += float(sign_held * close_abs) * (fill_px - prev_avg) * mult
                    rem_lots = prev_lots + signed_delta
                    if rem_lots == 0:
                        shadow_positions.pop(inst)
                    else:
                        shadow_positions[inst] = (cid, rem_lots, prev_avg)

        shadow_equity = _shadow_equity_at(pos, c_close)
        expected_margin = 0.0
        for inst in ("A", "B", "C"):
            lots = int(lots_hist.loc[dt, inst])
            if inst not in shadow_positions:
                assert lots == 0
                assert asset_vals.loc[dt, inst] == pytest.approx(0.0)
                continue
            cid, s_lots, _avg_px = shadow_positions[inst]
            assert lots == s_lots
            if pos == 2 and inst == "A":
                assert cid == "A_C1"  # Must still hold A_C1 during deferred roll!
            close_px = c_close[cid][pos]
            expected_notional = float(s_lots) * close_px * mult
            assert asset_vals.loc[dt, inst] == pytest.approx(expected_notional, abs=1e-8)
            expected_margin += abs(expected_notional) * margin_rates[inst]

        shadow_free_cash = shadow_equity - expected_margin
        assert shadow_free_cash >= -1e-8
        assert equity.loc[dt] == pytest.approx(shadow_equity, abs=1e-6)
        assert margin_used.loc[dt] == pytest.approx(expected_margin, abs=1e-8)
        assert margin_util.loc[dt] == pytest.approx(expected_margin / shadow_equity, abs=1e-10)
        assert margin_util.loc[dt] <= 1.0 + 1e-9


@pytest.mark.parametrize(
    "case_mode",
    ["same_price_full_roll", "same_lots_price_jump_notional", "match_notional_diff_margin_rate"],
)
def test_p1_06_roll_topk_budget_no_double_fee_and_full_portfolio_roll(
    monkeypatch: pytest.MonkeyPatch,
    case_mode: str,
) -> None:
    """C3: Top-K roll reserves post-roll C_new carry budget (price/margin jumps) and avoids double close fees."""
    dates = pd.bdate_range("2026-01-05", periods=4)
    a_new_px = 150.0 if case_mode == "same_lots_price_jump_notional" else 100.0
    open_p = {"A": [100.0, 100.0, a_new_px, a_new_px], "B": [100.0] * 4, "C": [100.0] * 4}
    close_p = dict(open_p)
    b_rolls = case_mode == "same_price_full_roll"
    contract_map = (
        {(i, "A"): ("A_C2" if i >= 2 else "A_C1") for i in range(4)}
        | {(i, "B"): ("B_C2" if (b_rolls and i >= 2) else "B_C1") for i in range(4)}
        | {(i, "C"): "C_C1" for i in range(4)}
    )
    specs = {
        k: InstrumentSpec(k, "futures", "CNY", lot_size=1, contract_multiplier=1.0)
        for k in ("A", "B", "C", "A_C1", "A_C2", "B_C1", "B_C2", "C_C1")
    }
    c_open = {"A_C1": [100.0] * 4, "A_C2": [a_new_px] * 4, "B_C1": [100.0] * 4, "B_C2": [100.0] * 4, "C_C1": [100.0] * 4}
    fee_bps = 10.0 if case_mode == "same_price_full_roll" else 0.0
    slot = _make_contract_priced_mock_slot(
        dates=dates, instruments=["A", "B", "C"], open_panel=open_p, close_panel=close_p,
        contract_open_panel=c_open, contract_close_panel=c_open, contract_map=contract_map,
        specs=specs, allow_short=False, commission_bps=fee_bps,
    )
    observed_branch3_budget: List[float] = []
    orig_b3 = fut_exec_mod._FuturesAccountView.branch3_buy_target_value
    monkeypatch.setattr(
        fut_exec_mod._FuturesAccountView, "branch3_buy_target_value",
        lambda self, **kw: (observed_branch3_budget.append(float(orig_b3(self, **kw))), observed_branch3_budget[-1])[1],
    )
    scores = pd.DataFrame({"A": [3.0, 3.0, 3.0, 3.0], "B": [2.0, 1.0, 1.0, 1.0], "C": [1.0, 2.0, 2.0, 2.0]}, index=dates)
    strat: Dict[str, Any] = {
        "top_k": 2, "score_source": "input_factor", "holding_period": 1, "init_cash": 100_000.0,
        "execution_mode": "futures_contract", "margin_rate": 1.0 if case_mode == "same_price_full_roll" else 0.5,
        "allow_short": False, "cost_rate": fee_bps / 1e4, "buy_cost_rate": fee_bps / 1e4, "sell_cost_rate": fee_bps / 1e4, "slippage": 0.0,
    }
    if case_mode == "match_notional_diff_margin_rate":
        strat |= {"target_weight_basis": "margin", "roll_sizing": "match_notional", "margin_rate": 0.25, "margin_rates": {"A_C1": 0.25, "A_C2": 0.35, "B_C1": 0.25, "C_C1": 0.25}}
    runner = VectorBTBacktestRunner({"top_k_strategy": strat}, slot=slot, frequency="1d")
    res = runner.run_backtest(scores, pd.DataFrame(close_p, index=dates), open_df=pd.DataFrame(open_p, index=dates), rebalance_dates=[dates[1].to_pydatetime(), dates[2].to_pydatetime()])
    runner.close()
    assert "error" not in res, res
    pf = res["portfolio"]
    if case_mode == "same_price_full_roll":
        assert observed_branch3_budget[1] == pytest.approx(49_900.4, abs=1e-6)
        assert pf.lots_history.loc[dates[2]].to_dict() == {"A": 498, "B": 0, "C": 498}
    elif case_mode == "same_lots_price_jump_notional":
        assert observed_branch3_budget[1] == pytest.approx(25_000.0, abs=1e-6)
        assert pf.lots_history.loc[dates[2]].to_dict() == {"A": 500, "B": 0, "C": 250}
    else:
        assert observed_branch3_budget[1] == pytest.approx(30_000.0, abs=1e-6)
        assert pf.lots_history.loc[dates[2]].to_dict() == {"A": 2000, "B": 0, "C": 1200}
    assert pf.margin_utilization.loc[dates[2]] <= 1.0 + 1e-9


@pytest.mark.parametrize("scheme_mode", ["partial_rebalance", "mvo_turnover"])
def test_p1_06_roll_overlay_partial_rebalance_and_mvo_turnover_preserve_prev_weights(
    monkeypatch: pytest.MonkeyPatch,
    scheme_mode: str,
) -> None:
    """C4/C5: Overlay partial_rebalance and MVO turnover penalty see rolled_from in prev_weight_map."""
    dates = pd.bdate_range("2026-01-05", periods=15)
    rng = np.random.default_rng(42)
    a_px = np.cumprod(np.r_[100.0, 1.0 + rng.normal(0.001, 0.015, len(dates) - 1)]).tolist()
    b_px = np.cumprod(np.r_[100.0, 1.0 + rng.normal(0.001, 0.015, len(dates) - 1)]).tolist()
    open_p, close_p = {"A": a_px, "B": b_px}, {"A": a_px, "B": b_px}
    roll_idx = 13
    rebal = [dates[11].to_pydatetime(), dates[roll_idx].to_pydatetime()]
    specs = {k: InstrumentSpec(k, "futures", "CNY", lot_size=1, contract_multiplier=1.0) for k in ("A", "B", "A_C1", "A_C2", "B_C1")}
    scores = pd.DataFrame({"A": [1.0] * len(dates), "B": [2.0] * len(dates)}, index=dates)

    def _run_case(with_roll: bool) -> Tuple[Dict[str, Any], List[Dict[str, float]]]:
        cmap = {(i, "A"): ("A_C2" if (with_roll and i >= roll_idx) else "A_C1") for i in range(len(dates))} | {(i, "B"): "B_C1" for i in range(len(dates))}
        slot = _make_contract_priced_mock_slot(
            dates=dates, instruments=["A", "B"], open_panel=open_p, close_panel=close_p,
            contract_open_panel={"A_C1": a_px, "A_C2": a_px, "B_C1": b_px},
            contract_close_panel={"A_C1": a_px, "A_C2": a_px, "B_C1": b_px},
            contract_map=cmap, specs=specs, allow_short=False,
        )
        seen_prev: List[Dict[str, float]] = []
        orig_pwm = fut_exec_mod._FuturesAccountView.prev_weight_map
        monkeypatch.setattr(fut_exec_mod._FuturesAccountView, "prev_weight_map", lambda self: (seen_prev.append(dict(orig_pwm(self))), seen_prev[-1])[1])
        strat: Dict[str, Any] = {"top_k": 2, "score_source": "input_factor", "holding_period": 1, "init_cash": 100_000.0, "execution_mode": "futures_contract", "margin_rate": 1.0, "allow_short": False}
        if scheme_mode == "partial_rebalance":
            strat["partial_rebalance"] = {"enabled": True, "trade_rate": 0.5, "min_weight": 0.01}
        else:
            strat["weighting"] = {"scheme": "mvo", "max_weight": 0.6, "mvo": {"risk_aversion": 4.0, "turnover_penalty": 5.0, "cov_lookback_days": 20, "cov_min_obs": 10, "style_dev_limit": None, "industry_dev_limit": None}}
        runner = VectorBTBacktestRunner({"top_k_strategy": strat}, slot=slot, frequency="1d")
        res = runner.run_backtest(scores, pd.DataFrame(close_p, index=dates), open_df=pd.DataFrame(open_p, index=dates), rebalance_dates=rebal)
        runner.close()
        assert "error" not in res, res
        return res, seen_prev

    res_roll, prev_roll = _run_case(with_roll=True)
    res_ctrl, prev_ctrl = _run_case(with_roll=False)
    assert "A" in prev_roll[-1] and prev_roll[-1]["A"] == pytest.approx(prev_ctrl[-1]["A"], abs=1e-9)
    assert res_roll["portfolio"].lots_history.loc[dates[roll_idx], "A"] == res_ctrl["portfolio"].lots_history.loc[dates[roll_idx], "A"]
    if scheme_mode == "mvo_turnover":
        assert res_roll["mvo_diagnostics"][-1]["state"] == "optimized"


@pytest.mark.parametrize("branch_mode", ["branch_topk", "branch_overlay", "branch_long_short", "skip_liquidate"])
def test_p1_06_roll_explicit_exit_ignores_untradable_or_missing_c_new(branch_mode: str) -> None:
    """C6: Explicit strategy exit on roll day succeeds without blocked_exits even if C_new has no bar/is untradable."""
    dates = pd.DatetimeIndex(["2026-01-29", "2026-01-30", "2026-02-02", "2026-02-03"]) if branch_mode == "skip_liquidate" else pd.bdate_range("2026-01-05", periods=4)
    open_p = {"A": [100.0, 100.0, float("nan"), 100.0], "B": [100.0] * 4, "C": [100.0] * 4}
    c_open = {"A_C1": [100.0] * 4, "A_C2": [100.0, 100.0, float("nan"), 100.0], "B_C1": [100.0] * 4, "C_C1": [100.0] * 4}
    cmap = {(i, "A"): ("A_C2" if i >= 2 else "A_C1") for i in range(4)} | {(i, "B"): "B_C1" for i in range(4)} | {(i, "C"): "C_C1" for i in range(4)}
    specs = {k: InstrumentSpec(k, "futures", "CNY", lot_size=1, contract_multiplier=1.0) for k in ("A", "B", "C", "A_C1", "A_C2", "B_C1", "C_C1")}
    roll_day = dates[2].strftime("%Y-%m-%d")
    slot = _make_contract_priced_mock_slot(
        dates=dates, instruments=["A", "B", "C"], open_panel=open_p, close_panel=dict(open_p),
        contract_open_panel=c_open, contract_close_panel=dict(c_open), contract_map=cmap,
        tradability_fn=lambda g, iid: (g["session_id"].astype(str) != roll_day) if iid == "A_C2" else pd.Series(True, index=g.index, dtype=bool),
        specs=specs, allow_short=(branch_mode == "branch_long_short"),
    )
    strat: Dict[str, Any] = {"top_k": 1, "score_source": "input_factor", "holding_period": 1, "init_cash": 100_000.0, "execution_mode": "futures_contract", "margin_rate": 0.5, "missing_execution_bar_policy": "hold", "allow_short": (branch_mode == "branch_long_short")}
    if branch_mode == "branch_overlay":
        strat["partial_rebalance"] = {"enabled": True, "trade_rate": 1.0, "min_weight": 0.01}
    elif branch_mode == "skip_liquidate":
        strat["skip_months"] = [2]
    scores = pd.DataFrame({"A": [3.0, 2.0, 2.0, 2.0], "B": [2.0, 3.0, 3.0, 3.0], "C": [1.0, 1.0, 1.0, 1.0]}, index=dates)
    runner = VectorBTBacktestRunner({"top_k_strategy": strat}, slot=slot, frequency="1d")
    res = runner.run_backtest(scores, pd.DataFrame(open_p, index=dates), open_df=pd.DataFrame(open_p, index=dates), rebalance_dates=[dates[1].to_pydatetime(), dates[2].to_pydatetime()])
    runner.close()
    assert "error" not in res, res
    pf, diag = res["portfolio"], res["futures_execution"]
    assert pf.lots_history.loc[dates[1], "A"] > 0 and pf.lots_history.loc[dates[2], "A"] == 0
    assert diag["roll_open_blocked_count"] == 0 and diag["roll_events"][0]["open_blocked"] is False
    assert diag["roll_events"][0]["opened_lots"] == 0 and res["execution_diagnostics"]["blocked_exit_events"] == 0


def test_p1_06_roll_day_risk_overlay_derisk_reduces_c_new_exposure() -> None:
    """C9: Simultaneous roll day and risk-overlay derisking opens C_new at the reduced exposure limit."""
    dates = pd.bdate_range("2026-01-05", periods=5)
    open_p, close_p = {"A": [100.0, 100.0, 95.0, 95.0, 95.0]}, {"A": [100.0, 95.0, 95.0, 95.0, 95.0]}
    cmap = {(0, "A"): "A_C1", (1, "A"): "A_C1", (2, "A"): "A_C2", (3, "A"): "A_C2", (4, "A"): "A_C2"}
    specs = {k: InstrumentSpec(k, "futures", "CNY", lot_size=1, contract_multiplier=10.0) for k in ("A", "A_C1", "A_C2")}
    slot = _make_contract_priced_mock_slot(
        dates=dates, instruments=["A"], open_panel=open_p, close_panel=close_p,
        contract_open_panel={"A_C1": [100.0, 100.0, 95.0, 95.0, 95.0], "A_C2": [95.0] * 5},
        contract_close_panel={"A_C1": [100.0, 95.0, 95.0, 95.0, 95.0], "A_C2": [95.0] * 5},
        contract_map=cmap, specs=specs, allow_short=False,
    )
    runner = VectorBTBacktestRunner(
        {"top_k_strategy": {
            "top_k": 1, "score_source": "input_factor", "holding_period": 1, "init_cash": 100_000.0,
            "execution_mode": "futures_contract", "margin_rate": 0.20, "leverage": 4.0, "allow_short": False,
            "risk_overlay": {"drawdown_control": {"enabled": True, "derisk_dd": -0.10, "derisk_exposure": 0.5, "exit_dd": -0.50, "reentry_dd": -0.02}},
        }},
        slot=slot, frequency="1d",
    )
    res = runner.run_backtest(pd.DataFrame({"A": [1.0] * 5}, index=dates), pd.DataFrame(close_p, index=dates), open_df=pd.DataFrame(open_p, index=dates), rebalance_dates=[dates[1].to_pydatetime(), dates[2].to_pydatetime()])
    runner.close()
    assert "error" not in res, res
    pf, diag = res["portfolio"], res["futures_execution"]
    assert runner._last_exposure_by_date[pd.Timestamp(dates[2])] == pytest.approx(0.5)
    assert diag["roll_count"] == 1 and diag["roll_events"][0]["closed_lots"] == 400 and diag["roll_events"][0]["opened_lots"] == 168
    assert pf.lots_history.loc[dates[2], "A"] == 168
    assert pf.margin_used.loc[dates[2]] == pytest.approx(168 * 95.0 * 10.0 * 0.20)


@pytest.fixture(scope="module")
def _cb3_expiry_db_template(tmp_path_factory: pytest.TempPathFactory) -> Path:
    db_path = tmp_path_factory.mktemp("cb3-expiry") / "cb3.duckdb"
    with duckdb.connect(str(db_path), config={"threads": 1}) as conn:
        futures_sample(conn, start="2026-01-05", end="2026-01-16", oi=[(900, 500, 100)] * 10)
        conn.execute("UPDATE instrument_metadata SET contract_expiry='2026-01-08' WHERE instrument_id='CU2602.SHFE'")
    return db_path


@pytest.mark.parametrize(
    ("rule_mode", "keep_expiry_quotes", "fallback_policy", "allow_short"),
    [
        ("max_oi", True, "raise", False),
        ("max_oi", False, "raise", False),
        ("days_before_expiry_0", True, "raise", False),
        ("days_before_expiry_0", False, "raise", False),
        ("days_before_expiry_0", False, "last_close", False),
        ("days_before_expiry_0", False, "last_close", True),
        ("days_before_expiry_1", True, "raise", False),
    ],
)
def test_cb3_real_futures_slot_expired_contract_fails_closed_vs_early_roll(
    tmp_path: Path,
    _cb3_expiry_db_template: Path,
    warm_market_calendars: Any,
    rule_mode: str,
    keep_expiry_quotes: bool,
    fallback_policy: str,
    allow_short: bool,
) -> None:
    """R5 (CB-3 / ): max_oi & DaysBeforeExpiry(1) roll on T_exp-1; DaysBeforeExpiry(0) uses reduce_only on T_exp and fails closed under raise/last_close if quotes missing."""
    from slots.futures.policy import DaysBeforeExpiry

    del warm_market_calendars
    if rule_mode == "max_oi":
        rule_obj: Any = "max_oi"
    elif rule_mode == "days_before_expiry_0":
        rule_obj = DaysBeforeExpiry(0)
    else:
        rule_obj = DaysBeforeExpiry(1)
    db_path = tmp_path / f"cb3_{rule_mode}_{keep_expiry_quotes}_{fallback_policy}_{allow_short}.duckdb"
    shutil.copy2(_cb3_expiry_db_template, db_path)
    with duckdb.connect(str(db_path), config={"threads": 1}) as conn:
        build_roll_schedule(conn, product_roots=["CU"], start="2026-01-06", end="2026-01-12", rule=rule_obj)
        if not keep_expiry_quotes:
            conn.execute(
                "DELETE FROM market_bars_1d WHERE instrument_id='CU2602.SHFE' "
                "AND timestamp_utc >= TIMESTAMPTZ '2026-01-07 13:00:00+00'"
            )
        slot = build_cn_futures_slot(
            conn,
            product_root="CU",
            start="2026-01-06",
            end="2026-01-12",
            adjustment="none",
            roll_policy=rule_obj,
        )
        bars = slot.bar_feed.read_execution_bars(
            ["CU"],
            "1d",
            start_utc=slot.calendar.session_on("2026-01-06").segments[0][0],
            end_utc=slot.calendar.session_on("2026-01-12").segments[-1][1],
        )
        b_dates = pd.to_datetime(bars["session_id"])
        close_df = pd.DataFrame({"CU": bars["close"].to_numpy(dtype=float)}, index=b_dates)
        open_df = pd.DataFrame({"CU": bars["open"].to_numpy(dtype=float)}, index=b_dates)
        init_w = -0.5 if allow_short else 0.5
        w_df = pd.DataFrame({"CU": [init_w, float("nan"), float("nan"), float("nan"), float("nan")]}, index=b_dates)
        cfg = FuturesExecutionConfig(
            execution_mode="futures_contract",
            margin_rate=0.2,
            roll_sizing="same_lots",
            missing_execution_bar_policy="hold",
            roll_close_fallback_policy=fallback_policy,
        )
        if rule_mode == "days_before_expiry_0" and not keep_expiry_quotes:
            err_pat = (
                r"Cannot roll-close expired contract.*CU.*CU2602\.SHFE.*missing_execution_price"
                if fallback_policy == "last_close"
                else r"Missing physical roll exit bar.*CU.*CU2602\.SHFE"
            )
            with pytest.raises(FuturesExecutionError, match=err_pat):
                simulate_futures_contract_portfolio(
                    target_weights=w_df,
                    price_aligned=close_df,
                    open_aligned=open_df,
                    use_open=True,
                    slot=slot,
                    frequency="1d",
                    init_cash=100_000.0,
                    buy_cost_rate=0.0,
                    sell_cost_rate=0.0,
                    slippage=0.0,
                    config=cfg,
                    allow_short=allow_short,
                )
        else:
            pf, diag = simulate_futures_contract_portfolio(
                target_weights=w_df,
                price_aligned=close_df,
                open_aligned=open_df,
                use_open=True,
                slot=slot,
                frequency="1d",
                init_cash=100_000.0,
                buy_cost_rate=0.0,
                sell_cost_rate=0.0,
                slippage=0.0,
                config=cfg,
                allow_short=allow_short,
            )
            expected_roll_day = "2026-01-08" if rule_mode == "days_before_expiry_0" else "2026-01-07"
            assert diag["roll_count"] == 1
            assert diag["roll_close_blocked_count"] == 0
            assert diag["open_deferred_rolls_at_end"] == 0
            assert pd.Timestamp(diag["roll_events"][0]["timestamp"]).strftime("%Y-%m-%d") == expected_roll_day
            assert diag["roll_events"][0]["from_contract"] == "CU2602.SHFE"
            assert diag["roll_events"][0]["to_contract"] == "CU2603.SHFE"
            assert pf.lots_history["CU"].tolist() == [98, 98, 98, 98, 98]
            expected_equity = 104_410.0
            if rule_mode != "days_before_expiry_0":
                assert pf.value().iloc[-1] == pytest.approx(expected_equity)
            else:
                assert np.isfinite(pf.value().iloc[-1]) and pf.value().iloc[-1] > 100_000.0


@pytest.mark.parametrize(
    "case_mode",
    [
        "step44_expired_close",
        "step41b_expired_pending_liq",
        "unexpired_deferred_recovers",
        "policy_blocked_exit_expired",
        "policy_blocked_exit_unexpired_defers",
    ],
)
def test_cb3_expired_held_contract_close_and_liquidation_fail_closed(case_mode: str) -> None:
    """CB-3: Step 4.1b/4.3(blocked_exits)/4.4 fail closed on expired contracts while unexpired deferrals hold."""
    from datetime import date

    if case_mode in ("policy_blocked_exit_expired", "policy_blocked_exit_unexpired_defers"):
        dates = pd.bdate_range("2026-01-05", periods=3)
        exp_date = date(2026, 1, 7) if case_mode == "policy_blocked_exit_expired" else date(2026, 1, 15)
        p = {k: [100.0] * 3 for k in ("A", "B")}
        specs = {
            k: InstrumentSpec(
                k, "futures", "CNY", lot_size=1, contract_multiplier=1.0,
                expiry_date=exp_date if k == "A_C1" else None,
            )
            for k in ("A", "B", "A_C1", "B_C1")
        }
        slot = _make_contract_priced_mock_slot(
            dates=dates,
            instruments=["A", "B"],
            open_panel=p,
            close_panel=p,
            contract_open_panel={"A_C1": [100.0] * 3, "B_C1": [100.0] * 3},
            contract_close_panel={"A_C1": [100.0] * 3, "B_C1": [100.0] * 3},
            contract_map={(i, k): f"{k}_C1" for i in range(3) for k in ("A", "B")},
            specs=specs,
            allow_short=False,
            tradability_fn=lambda g, iid: (g["session_id"].astype(str) < "2026-01-07") if iid == "A_C1" else pd.Series(True, index=g.index, dtype=bool),
        )
        runner = VectorBTBacktestRunner(
            {"top_k_strategy": {"top_k": 1, "score_source": "input_factor", "holding_period": 1, "init_cash": 100_000.0, "execution_mode": "futures_contract", "margin_rate": 0.5, "allow_short": False}},
            slot=slot,
            frequency="1d",
        )
        scores = pd.DataFrame({"A": [10.0, 1.0, 1.0], "B": [1.0, 10.0, 10.0]}, index=dates)
        rebal = [dates[1].to_pydatetime(), dates[2].to_pydatetime()]
        try:
            if case_mode == "policy_blocked_exit_expired":
                with pytest.raises(FuturesExecutionError, match=r"A.*A_C1.*2026-01-07"):
                    runner.run_backtest(scores, pd.DataFrame(p, index=dates), open_df=pd.DataFrame(p, index=dates), rebalance_dates=rebal)
            else:
                res = runner.run_backtest(scores, pd.DataFrame(p, index=dates), open_df=pd.DataFrame(p, index=dates), rebalance_dates=rebal)
                assert "error" not in res, res
                assert res["portfolio"].lots_history.loc[dates[2]].to_dict() == {"A": 1000, "B": 0}
                assert any(
                    e["order_type"] == "REBALANCE" and e["side"] == "sell" and e["status"] == "deferred"
                    for e in res["futures_execution"]["blocked_order_events"]
                )
        finally:
            runner.close()
        return

    dates = pd.bdate_range("2026-01-05", periods=4)
    exp_date = date(2026, 1, 7) if case_mode != "unexpired_deferred_recovers" else date(2026, 1, 15)
    roll_day = dates[2].strftime("%Y-%m-%d")
    bar1_day = dates[1].strftime("%Y-%m-%d")
    leverage = 1.0
    if case_mode == "step44_expired_close":
        cmap = {(i, "A"): "A_C1" for i in range(4)}
        close_p = {"A": [100.0] * 4}
        w_vals = [0.5, float("nan"), 0.0, 0.0]
        maint = None
        mask_fn = lambda g, iid: (g["session_id"].astype(str) != roll_day) if iid == "A_C1" else pd.Series(True, index=g.index, dtype=bool)
    elif case_mode == "step41b_expired_pending_liq":
        cmap = {(i, "A"): "A_C1" for i in range(4)}
        close_p = {"A": [100.0, 65.0, 65.0, 65.0]}
        w_vals = [0.5, float("nan"), float("nan"), float("nan")]
        leverage = 5.0
        maint = 0.1
        # Bar 1 triggers liquidation and is temporarily blocked; Bar 2 reaches expiry -> must fail closed in Step 4.1b.
        mask_fn = lambda g, iid: (~g["session_id"].astype(str).isin([bar1_day, roll_day])) if iid == "A_C1" else pd.Series(True, index=g.index, dtype=bool)
    else:
        cmap = {(0, "A"): "A_C1", (1, "A"): "A_C1", (2, "A"): "A_C2", (3, "A"): "A_C2"}
        close_p = {"A": [100.0] * 4}
        w_vals = [0.5, float("nan"), float("nan"), float("nan")]
        maint = None
        mask_fn = lambda g, iid: (g["session_id"].astype(str) != roll_day) if iid == "A_C1" else pd.Series(True, index=g.index, dtype=bool)

    specs = {
        "A": InstrumentSpec("A", "futures", "CNY", lot_size=1, contract_multiplier=1.0),
        "A_C1": InstrumentSpec("A_C1", "futures", "CNY", lot_size=1, contract_multiplier=1.0, expiry_date=exp_date),
        "A_C2": InstrumentSpec("A_C2", "futures", "CNY", lot_size=1, contract_multiplier=1.0, expiry_date=date(2026, 2, 15)),
    }
    slot = _make_contract_priced_mock_slot(
        dates=dates,
        instruments=["A"],
        open_panel=close_p,
        close_panel=close_p,
        contract_open_panel={"A_C1": close_p["A"], "A_C2": close_p["A"]},
        contract_close_panel={"A_C1": close_p["A"], "A_C2": close_p["A"]},
        contract_map=cmap,
        specs=specs,
        allow_short=False,
        tradability_fn=mask_fn,
    )
    cfg = FuturesExecutionConfig(
        execution_mode="futures_contract",
        margin_rate=0.2,
        leverage=leverage,
        maintenance_margin_rate=maint,
        liquidation_policy="liquidate",
        roll_sizing="same_lots",
    )
    w_df = pd.DataFrame({"A": w_vals}, index=dates)
    p_df = pd.DataFrame(close_p, index=dates)
    if case_mode == "unexpired_deferred_recovers":
        pf, diag = simulate_futures_contract_portfolio(
            target_weights=w_df,
            price_aligned=p_df,
            open_aligned=p_df,
            use_open=False,
            slot=slot,
            frequency="1d",
            init_cash=100_000.0,
            buy_cost_rate=0.0,
            sell_cost_rate=0.0,
            slippage=0.0,
            config=cfg,
            allow_short=False,
        )
        assert diag["roll_deferred_count"] == 1 and diag["roll_count"] == 1
        assert diag["open_deferred_rolls_at_end"] == 0
        assert pf.lots_history.loc[dates[3], "A"] == 500
    else:
        with pytest.raises(FuturesExecutionError, match=r"A.*A_C1.*2026-01-07"):
            simulate_futures_contract_portfolio(
                target_weights=w_df,
                price_aligned=p_df,
                open_aligned=p_df,
                use_open=False,
                slot=slot,
                frequency="1d",
                init_cash=100_000.0,
                buy_cost_rate=0.0,
                sell_cost_rate=0.0,
                slippage=0.0,
                config=cfg,
                allow_short=False,
            )


@pytest.mark.parametrize("target_lots_seq", [(10, 20), (-10, -20)])
def test_nere1745_2a3_ce1_add_position_updates_margin_rate_and_accounting(
    target_lots_seq: Tuple[int, int],
) -> None:
    """2A3-CE1 (I6): adding to an existing position syncs margin_rate and equity=cash+unrealized."""
    l1, l2 = target_lots_seq
    ledger = FuturesAccountLedger(
        init_cash=100_000.0,
        buy_cost_rate=0.001,
        sell_cost_rate=0.001,
        slippage=0.0,
        base_margin_rate=0.10,
        maintenance_margin_rate=0.08,
    )
    ledger.open_or_increase(
        dt="2026-01-05",
        instrument="A",
        contract="A_C1",
        target_lots=l1,
        price=100.0,
        multiplier=10.0,
        margin_rate=0.10,
    )
    assert ledger.positions["A"].margin_rate == pytest.approx(0.10)
    assert ledger.margin_used() == pytest.approx(abs(l1) * 100.0 * 10.0 * 0.10)
    assert ledger.equity == pytest.approx(ledger.cash + ledger.unrealized_pnl)

    ledger.mark_position("A", 105.0)
    assert ledger.equity == pytest.approx(ledger.cash + ledger.unrealized_pnl)

    # Same-instrument increase (with updated margin_rate=0.15) must update pos.margin_rate.
    ledger.open_or_increase(
        dt="2026-01-06",
        instrument="A",
        contract="A_C1",
        target_lots=l2,
        price=105.0,
        multiplier=10.0,
        margin_rate=0.15,
    )
    pos = ledger.positions["A"]
    assert pos.margin_rate == pytest.approx(0.15)
    expected_margin = abs(l2) * 105.0 * 10.0 * 0.15
    assert ledger.margin_used() == pytest.approx(expected_margin)
    # Scaled maintenance rate: 0.08 * (0.15 / 0.10) = 0.12 (not old 0.08).
    assert ledger.maintenance_margin_rate_for(pos) == pytest.approx(0.12)
    assert ledger.maintenance_margin_required() == pytest.approx(abs(l2) * 105.0 * 10.0 * 0.12)
    assert ledger.equity == pytest.approx(ledger.cash + ledger.unrealized_pnl)


@pytest.mark.parametrize(
    "new_mult,new_contract",
    [(10.0, "A_C2"), (20.0, "A_C2"), (20.0, "A_C1")],
)
def test_nere1745_b1_ledger_rejects_implicit_cross_contract_or_multiplier_increase(
    new_mult: float,
    new_contract: str,
) -> None:
    """B1 (I3/I6): ledger rejects increasing open positions across contracts or multipliers."""
    ledger = FuturesAccountLedger(init_cash=10_000.0)
    ledger.open_or_increase(
        dt=0,
        instrument="A",
        contract="A_C1",
        target_lots=2,
        price=100.0,
        multiplier=10.0,
        margin_rate=0.10,
    )
    ledger.mark_position("A", 104.0)
    with pytest.raises(ValueError):
        ledger.open_or_increase(
            dt=1,
            instrument="A",
            contract=new_contract,
            target_lots=3,
            price=154.0,
            multiplier=new_mult,
            margin_rate=0.15,
        )
    assert ledger.equity == pytest.approx(10_080.0)
    assert ledger.equity == pytest.approx(ledger.cash + ledger.unrealized_pnl)
    assert ledger.positions["A"].concrete_instrument_id == "A_C1"
    assert ledger.positions["A"].lots == 2
    assert len(ledger.order_rows) == 1


@pytest.mark.parametrize("initial", [0.05, 0.20])
def test_nere1745_b2_concrete_maintenance_scaling_both_directions(initial: float) -> None:
    """B2 (2A3-CE2): per-contract maintenance scaling supports both downward and upward overrides."""
    cfg = FuturesExecutionConfig(
        execution_mode="futures_contract",
        margin_rate=0.10,
        margin_rates={"A_C2": initial},
        maintenance_margin_rate=0.08,
    )
    expected = initial * 0.8
    assert cfg.maintenance_margin_rate_for("A", "A_C2") == pytest.approx(expected)
    ledger = FuturesAccountLedger(
        init_cash=10_000.0,
        base_margin_rate=cfg.margin_rate,
        maintenance_margin_rate=cfg.maintenance_margin_rate,
    )
    ledger.open_or_increase(
        dt=0,
        instrument="A",
        contract="A_C2",
        target_lots=2,
        price=100.0,
        multiplier=10.0,
        margin_rate=cfg.margin_rate_for("A", "A_C2"),
    )
    assert ledger.maintenance_margin_required() == pytest.approx(2_000.0 * expected)
    assert ledger.maintenance_margin_required() <= ledger.margin_used()


@pytest.mark.parametrize(
    "margin_rates,expected_maint_b,expect_liquidation,expected_maint_req",
    [
        ({"A": 0.10, "B": 0.20}, 0.16, True, 100_000.0 * 0.08 + 92_000.0 * 0.16),
        ({}, 0.08, False, None),
    ],
)
def test_nere1745_2a3_ce2_per_contract_maintenance_margin_scaling(
    margin_rates: Dict[str, float],
    expected_maint_b: float,
    expect_liquidation: bool,
    expected_maint_req: Optional[float],
) -> None:
    """2A3-CE2 (I6): maintenance margin scales proportionally with per-contract margin_rates."""
    cfg = FuturesExecutionConfig(
        execution_mode="futures_contract",
        margin_rate=0.10,
        margin_rates=margin_rates,
        maintenance_margin_rate=0.08,
        leverage=1.0,
        liquidation_policy="liquidate",
    )
    assert cfg.maintenance_margin_rate_for("A") == pytest.approx(0.08)
    assert cfg.maintenance_margin_rate_for("B") == pytest.approx(expected_maint_b)

    # Bar 0: A=100k notional (margin 10k @0.10), B=100k notional (margin 20k @0.20), init_cash=30k.
    # Bar 1: B drops to 92 -> equity=22_000. Scaled maint=100k*0.08 + 92k*0.16 = 22_720 (>22k -> liquidate),
    # whereas unscaled global 0.08 would only require 15_360 (<22k -> no liquidation).
    dates = pd.date_range("2026-01-05", periods=3, freq="D")
    specs = {
        "A": InstrumentSpec("A", "futures", "CNY", lot_size=1, contract_multiplier=10.0),
        "B": InstrumentSpec("B", "futures", "CNY", lot_size=1, contract_multiplier=10.0),
    }
    close_df = pd.DataFrame({"A": [100.0, 100.0, 100.0], "B": [100.0, 92.0, 92.0]}, index=dates)
    w_df = pd.DataFrame(
        {"A": [100_000.0, float("nan"), float("nan")], "B": [100_000.0, float("nan"), float("nan")]},
        index=dates,
    )
    pf, diag = simulate_futures_contract_portfolio(
        target_weights=w_df,
        price_aligned=close_df,
        open_aligned=close_df,
        use_open=False,
        slot=None,
        frequency="1d",
        init_cash=30_000.0,
        buy_cost_rate=0.0,
        sell_cost_rate=0.0,
        slippage=0.0,
        config=cfg,
        allow_short=False,
        target_value_mode="target_notional",
        instrument_specs=specs,
    )
    if expect_liquidation:
        assert diag["liquidation_count"] == 1
        assert diag["liquidation_events"][0]["maintenance_margin_required"] == pytest.approx(
            expected_maint_req
        )
        assert pf.lots_history.loc[dates[1], "B"] == 0
    else:
        assert diag["liquidation_count"] == 0
        assert pf.lots_history.loc[dates[1], "B"] == 100


@pytest.mark.parametrize("roll_gap", [50.0, -30.0])
@pytest.mark.parametrize("roll_sizing", ["same_lots", "match_notional"])
def test_nere1745_2a3_ce3_roll_gap_invariance_and_position_conservation(
    roll_gap: float,
    roll_sizing: str,
) -> None:
    """2A3-CE3 (I3 + I6): 6-step replay with roll gap Δ and limit/halt blocks preserves equity & pos."""
    dates = pd.date_range("2026-01-05", periods=6, freq="D")
    specs = {
        "A": InstrumentSpec("A", "futures", "CNY", lot_size=1, contract_multiplier=10.0),
        "A_C1": InstrumentSpec("A_C1", "futures", "CNY", lot_size=1, contract_multiplier=10.0),
        "A_C2": InstrumentSpec("A_C2", "futures", "CNY", lot_size=1, contract_multiplier=10.0),
        "B": InstrumentSpec("B", "futures", "CNY", lot_size=1, contract_multiplier=10.0),
        "B_C1": InstrumentSpec("B_C1", "futures", "CNY", lot_size=1, contract_multiplier=10.0),
    }

    def _run_with_gap(delta: float):
        c1_prices = [100.0, 102.0, 104.0, 104.0, 104.0, 104.0]
        c2_prices = [100.0 + delta, 102.0 + delta, 104.0 + delta, 104.0 + delta, 106.0 + delta, 108.0 + delta]
        b_prices = [50.0, 50.0, 50.0, 50.0, 50.0, 50.0]
        cmap = {(i, "A"): ("A_C1" if i < 2 else "A_C2") for i in range(6)} | {
            (i, "B"): "B_C1" for i in range(6)
        }
        # Bar 2: B is limit-up / halted (blocked order), then tradable on Bar 3+.
        bar2_day = dates[2].strftime("%Y-%m-%d")

        def _mask_fn(g: pd.DataFrame, iid: str) -> pd.Series:
            if iid == "B_C1":
                return g["session_id"].astype(str) != bar2_day
            return pd.Series(True, index=g.index, dtype=bool)

        slot = _make_contract_priced_mock_slot(
            dates=dates,
            instruments=["A", "B"],
            open_panel={"A": c1_prices[:2] + c2_prices[2:], "B": b_prices},
            close_panel={"A": c1_prices[:2] + c2_prices[2:], "B": b_prices},
            contract_open_panel={"A_C1": c1_prices, "A_C2": c2_prices, "B_C1": b_prices},
            contract_close_panel={"A_C1": c1_prices, "A_C2": c2_prices, "B_C1": b_prices},
            contract_map=cmap,
            specs=specs,
            allow_short=False,
            tradability_fn=_mask_fn,
        )
        cfg = FuturesExecutionConfig(
            execution_mode="futures_contract",
            margin_rate=0.20,
            leverage=1.0,
            roll_sizing=roll_sizing,  # type: ignore[arg-type]
        )
        w_df = pd.DataFrame(
            {
                "A": [0.4, 0.6, float("nan"), 0.3, 0.3, 0.3],
                "B": [0.0, 0.0, 0.3, 0.3, 0.3, 0.3],
            },
            index=dates,
        )
        p_df = pd.DataFrame({"A": c1_prices[:2] + c2_prices[2:], "B": b_prices}, index=dates)
        return simulate_futures_contract_portfolio(
            target_weights=w_df,
            price_aligned=p_df,
            open_aligned=p_df,
            use_open=False,
            slot=slot,
            frequency="1d",
            init_cash=100_000.0,
            buy_cost_rate=0.0,
            sell_cost_rate=0.0,
            slippage=0.0,
            config=cfg,
            allow_short=False,
            instrument_specs=specs,
        )

    pf_gap, diag_gap = _run_with_gap(roll_gap)
    pf_zero, _ = _run_with_gap(0.0)

    # I3: Roll-day (Bar 2) return and equity must have zero spurious jump pulse from roll_gap.
    assert pf_gap.returns().iloc[2] == pytest.approx(pf_zero.returns().iloc[2], abs=1e-12)
    assert pf_gap.value().iloc[2] == pytest.approx(pf_zero.value().iloc[2], abs=1e-9)
    assert diag_gap["roll_events"][0]["price_gap"] == pytest.approx(roll_gap)
    assert diag_gap["blocked_order_count"] >= 1

    # I6: Bar-by-bar position conservation pos_t = pos_{t-1} + fills_t and independent equity oracle.
    orders_df = pf_gap.orders.records_readable
    marks = {
        "A_C1": [100.0, 102.0, 104.0, 104.0, 104.0, 104.0],
        "A_C2": [p + roll_gap for p in [100.0, 102.0, 104.0, 104.0, 106.0, 108.0]],
        "B_C1": [50.0] * 6,
    }
    for i, dt in enumerate(dates):
        fills = orders_df.loc[orders_df["Timestamp"] <= dt]
        expected_eq = 100_000.0 + sum(
            float(r["Signed Lots"])
            * float(r["Contract Multiplier"])
            * (marks[str(r["Concrete Instrument"])][i] - float(r["Price"]))
            - float(r["Fees"])
            for _, r in fills.iterrows()
        )
        assert pf_gap.value().loc[dt] == pytest.approx(expected_eq, abs=1e-8)
    assert pf_gap.lots_history.loc[dates[2], "B"] == 0
    assert pf_gap.lots_history.loc[dates[3], "B"] > 0

    for inst in ("A", "B"):
        prev_lots = 0
        for dt in dates:
            fills_t = int(
                orders_df.loc[
                    (orders_df["Column"] == inst) & (orders_df["Timestamp"] == dt),
                    "Signed Lots",
                ].sum()
            )
            cur_lots = int(pf_gap.lots_history.loc[dt, inst])
            assert cur_lots == prev_lots + fills_t
            prev_lots = cur_lots


def test_nere1756_future_session_cannot_fill_earlier_bar() -> None:
    """B1 (I1): Authoritative session_to_utc bars must never fill an earlier missing bar via raw UTC hint."""
    dates = pd.bdate_range("2026-01-05", periods=3)
    physical = {"A1": [100.0, 999.0, 100.0]}
    panel = {"A": physical["A1"]}
    cmap = {(i, "A"): "A1" for i in range(3)}
    specs = {s: InstrumentSpec(s, "futures", "CNY", contract_multiplier=10.0) for s in ("A", "A1")}
    slot = _make_contract_priced_mock_slot(
        dates=dates,
        instruments=["A"],
        open_panel=panel,
        close_panel=panel,
        contract_open_panel=physical,
        contract_close_panel=physical,
        contract_map=cmap,
        specs=specs,
    )
    orig = slot.bar_feed

    class _Feed:
        def read_signal_bars(self, *a, **kw):
            return orig.read_signal_bars(*a, **kw)

        def read_execution_bars(self, req, freq, *, start_utc, end_utc):
            df = orig.read_execution_bars(req, freq, start_utc=start_utc, end_utc=end_utc)
            if not df.empty and req == ["A1"]:
                df = df.loc[df.session_id != "2026-01-05"].copy()
                df.loc[df.session_id == "2026-01-06", "timestamp_utc"] = dates[0].tz_localize("UTC")
            return df.drop(columns=["concrete_instrument_id"], errors="ignore")

    p = pd.DataFrame(panel, index=dates)
    w = pd.DataFrame({"A": [0.5, np.nan, np.nan]}, index=dates)
    pf, d = simulate_futures_contract_portfolio(
        target_weights=w,
        price_aligned=p,
        open_aligned=p,
        use_open=False,
        slot=replace(slot, bar_feed=_Feed()),
        frequency="1d",
        init_cash=100_000.0,
        buy_cost_rate=0.0,
        sell_cost_rate=0.0,
        slippage=0.0,
        instrument_specs=specs,
        config=FuturesExecutionConfig(
            execution_mode="futures_contract", margin_rate=0.2, missing_execution_bar_policy="hold"
        ),
    )
    assert pf.orders.records_readable.empty and d["missing_execution_bar_count"] == 1
    assert pf.lots_history.A.tolist() == [0, 0, 0]
    assert pf.value().tolist() == [100_000.0, 100_000.0, 100_000.0]


@pytest.mark.parametrize("err_kind", ["session_hint", "blackbox"], ids=["SessionHint_O1", "Blackbox_OlogN"])
def test_nere1756_strict_missing_bar_dual_tier_read_counts(err_kind: str) -> None:
    """B2 (2A4-CE2): Strict missing bar isolates gap in O(1) via Session= hint and O(log N) via bisection."""
    from factor_synthesis.vectorbt_adapter.futures.bar_prefetch import FuturesBarPrefetcher

    counts: Dict[int, int] = {}
    lengths = (10, 20) if err_kind == "session_hint" else (10, 20, 40)
    for n in lengths:
        dates = pd.bdate_range("2026-01-05", periods=n)
        names = ["A", "B"]
        cmap = {(i, s): ("A2" if s == "A" and i >= n // 2 else f"{s}1") for i in range(n) for s in names}
        physical = {"A1": [100.0] * n, "A2": [150.0] * n, "B1": [100.0] * n}
        panel = {s: [physical[cmap[(i, s)]][i] for i in range(n)] for s in names}
        slot = _make_contract_priced_mock_slot(
            dates=dates,
            instruments=names,
            open_panel=panel,
            close_panel=panel,
            contract_open_panel=physical,
            contract_close_panel=physical,
            contract_map=cmap,
        )
        orig = slot.bar_feed
        miss_sid = str(dates[n // 2].date())

        class _StrictFeed:
            def read_signal_bars(self, *a, **kw):
                return orig.read_signal_bars(*a, **kw)

            def read_execution_bars(self, req, freq, *, start_utc, end_utc):
                df = orig.read_execution_bars(req, freq, start_utc=start_utc, end_utc=end_utc)
                if not df.empty and ((df.instrument_id == "B1") & (df.session_id == miss_sid)).any():
                    msg = f"Missing Bars for B1 Session={miss_sid}" if err_kind == "session_hint" else "physical bar absent"
                    raise RuntimeError(msg)
                return df.drop(columns=["concrete_instrument_id"], errors="ignore")

        p = pd.DataFrame(panel, index=dates)
        pref, _ = FuturesBarPrefetcher(
            slot=replace(slot, bar_feed=_StrictFeed()),
            all_dates=dates,
            instruments=names,
            frequency=Frequency.parse("1d"),
            use_open=False,
            validator_cls=fut_exec_mod._FuturesOrderValidator,
        ).prefetch(price_aligned=p, open_aligned=p)
        assert pref.exec_price(n // 2, "B", use_open=False) is None
        for i in range(n):
            if i != n // 2:
                assert pref.exec_price(i, "B", use_open=False) == 100.0
            assert pref.exec_price(i, "A", use_open=False) == (150.0 if i >= n // 2 else 100.0)
        counts[n] = pref.query_count

    if err_kind == "session_hint":
        assert counts[10] == counts[20]
    else:
        assert counts[20] < 20
        assert counts[40] - counts[20] <= 4


_BASELINE_1A34CA46_20BAR: Dict[bool, Dict[str, Any]] = {
    True: {
        "equity": [200557.37959501747, 201536.86190372214, 203164.43672104485, 203216.56757377952, 203419.86642719732, 204223.11510253412, 202681.551357268, 203894.51967521265, 203675.56176981417, 205243.64698818623, 206138.1390623574, 205975.2185866293, 205806.96364050268, 207489.39283943016, 207573.11351445637, 208229.2457076213, 208229.02520428738, 207884.7402540123, 207114.28447587977, 208073.74436910218],
        "lots_A": [59, 59, 59, 59, 58, 58, 58, 58, 39, 39, 39, 39, 38, 38, 38, 38, 38, 38, 38, 38],
        "lots_B": [49, 49, 49, 49, 49, 49, 48, 48, 48, 48, 48, 48, -67, -67, -67, -68, -68, -68, -66, -66],
        "lots_C": [39, 39, 39, 39, 39, 40, 40, 40, 40, 40, 41, 41, 41, 41, 41, 33, 33, 33, 33, 33],
        "order_count": 19, "tx_cost": 713.948144792928, "rolls": 3,
    },
    False: {
        "equity": [199821.49759501748, 200800.97990372215, 202428.55472104487, 202479.44188680008, 202676.98211278868, 203464.057864827, 201944.1949961973, 203157.16331414194, 203033.09140874346, 204601.17662711552, 205490.0867012867, 205327.16622555858, 205739.14144618865, 207407.60347882617, 207498.31248650426, 208200.557796382, 208203.21191999724, 207866.45264051674, 207095.92129148493, 208052.6326632517],
        "lots_A": [59, 59, 59, 59, 58, 58, 58, 58, 39, 39, 39, 39, 38, 38, 38, 38, 38, 38, 38, 38],
        "lots_B": [49, 49, 49, 48, 48, 48, 48, 48, 48, 48, 48, 48, -66, -66, -66, -67, -67, -67, -65, -65],
        "lots_C": [39, 39, 39, 39, 39, 40, 40, 40, 40, 40, 41, 41, 41, 41, 41, 33, 33, 33, 33, 33],
        "order_count": 19, "tx_cost": 716.4650572980709, "rolls": 3,
    },
}


@pytest.mark.parametrize("use_open", [True, False], ids=["open", "close"])
def test_nere1756_2a4_ce1_ce2_simulator_differential_parity_and_o1_queries(use_open: bool) -> None:
    """(B3/2A4-CE1/2A4-CE2/I1+I3+I6): parity vs 1a34ca46 baseline, independent oracle, and CE1."""
    from factor_synthesis.vectorbt_adapter.futures.bar_prefetch import FuturesBarPrefetcher

    dates, rng = pd.bdate_range("2026-01-05", periods=20), np.random.default_rng(1756)
    roll_bars, gaps = {"A": 5, "B": 10, "C": 15}, {"A": 50.0, "B": -30.0, "C": 20.0}
    specs = {k: InstrumentSpec(k, "futures", "CNY", lot_size=1, contract_multiplier=10.0) for k in ("A", "B", "C", "A_C1", "A_C2", "B_C1", "B_C2", "C_C1", "C_C2")}
    cmap = {(i, inst): (f"{inst}_C2" if i >= rb else f"{inst}_C1") for inst, rb in roll_bars.items() for i in range(20)}
    base_open = {inst: (100.0 + np.cumsum(rng.normal(0.2, 1.0, size=20))).tolist() for inst in ("A", "B", "C")}
    base_close = {inst: [v + 0.5 for v in base_open[inst]] for inst in ("A", "B", "C")}

    mem_df = pd.DataFrame({inst: base_close[inst][:5] for inst in ("A", "B", "C")}, index=dates[:5])
    mem_pref, _ = FuturesBarPrefetcher(
        slot=None, all_dates=dates[:5], instruments=["A", "B", "C"], frequency=Frequency.parse("1d"),
        use_open=use_open, validator_cls=fut_exec_mod._FuturesOrderValidator,
    ).prefetch(price_aligned=mem_df, open_aligned=None)
    assert mem_pref.query_count == 0 and mem_pref.exec_price(0, "A", use_open=use_open) == base_close["A"][0]

    def _run_sim(*, mode: str, n_bars: int = 20, tamper_after: Optional[int] = None) -> Tuple[Any, Dict[str, Any], int, Dict[str, List[float]]]:
        c_open, c_close = {}, {}
        for inst in ("A", "B", "C"):
            mult = [100.0 if (tamper_after is not None and i > tamper_after) else 1.0 for i in range(n_bars)]
            c_open[f"{inst}_C1"] = [float("nan") if (inst == "B" and i == 7) else base_open[inst][i] * mult[i] for i in range(n_bars)]
            c_close[f"{inst}_C1"] = [float("nan") if (inst == "B" and i == 7) else base_close[inst][i] * mult[i] for i in range(n_bars)]
            c_open[f"{inst}_C2"] = [float("nan") if (inst == "B" and i == 7) else (base_open[inst][i] + gaps[inst]) * mult[i] for i in range(n_bars)]
            c_close[f"{inst}_C2"] = [float("nan") if (inst == "B" and i == 7) else (base_close[inst][i] + gaps[inst]) * mult[i] for i in range(n_bars)]
        sub_dates, halt_day = dates[:n_bars], dates[11].strftime("%Y-%m-%d")
        p_open = {inst: [c_open[cmap[(i, inst)]][i] for i in range(n_bars)] for inst in ("A", "B", "C")}
        p_close = {inst: [c_close[cmap[(i, inst)]][i] for i in range(n_bars)] for inst in ("A", "B", "C")}
        base_slot = _make_contract_priced_mock_slot(
            dates=sub_dates, instruments=["A", "B", "C"], open_panel=p_open, close_panel=p_close,
            contract_open_panel=c_open, contract_close_panel=c_close,
            contract_map={k: v for k, v in cmap.items() if k[0] < n_bars}, specs=specs, allow_short=True,
            tradability_fn=lambda g, iid: (g["session_id"].astype(str) != halt_day if iid == "C_C1" else pd.Series(True, index=g.index, dtype=bool)),
        )
        q_calls = 0

        class _ModeFeed:
            def read_signal_bars(self, *a, **kw): return base_slot.bar_feed.read_signal_bars(*a, **kw)
            def read_execution_bars(self, req_insts, freq, *, start_utc, end_utc):
                nonlocal q_calls; q_calls += 1
                if mode == "bisect" and list(req_insts) != ["A", "B", "C"] and (pd.Timestamp(end_utc) - pd.Timestamp(start_utc)) >= pd.Timedelta(days=1):
                    raise RuntimeError("force bisection")
                df = base_slot.bar_feed.read_execution_bars(req_insts, freq, start_utc=start_utc, end_utc=end_utc)
                return df.drop(columns=["concrete_instrument_id"], errors="ignore") if mode in ("batch_no_cid", "bisect") else df

        w_df = pd.DataFrame({
            "A": [0.30 if i % 4 == 0 else float("nan") for i in range(n_bars)],
            "B": [(-0.25 if i >= 10 else 0.25) if i % 3 == 0 else float("nan") for i in range(n_bars)],
            "C": [0.20 if i % 5 == 0 else float("nan") for i in range(n_bars)],
        }, index=sub_dates)
        cfg = FuturesExecutionConfig(
            execution_mode="futures_contract", margin_rate=0.10, margin_rates={"A": 0.10, "B": 0.20, "C": 0.15},
            maintenance_margin_rate=0.08, leverage=1.0, roll_sizing="same_lots", missing_execution_bar_policy="hold",
        )
        pf, diag = simulate_futures_contract_portfolio(
            target_weights=w_df, price_aligned=pd.DataFrame(p_close, index=sub_dates), open_aligned=pd.DataFrame(p_open, index=sub_dates),
            use_open=use_open, slot=replace(base_slot, bar_feed=_ModeFeed()), frequency="1d", init_cash=200_000.0,
            buy_cost_rate=0.001, sell_cost_rate=0.001, slippage=0.0002, config=cfg, allow_short=True, instrument_specs=specs,
        )
        return pf, diag, q_calls, c_close

    pf_batch, diag_batch, calls_batch, c_close_full = _run_sim(mode="batch_no_cid")
    pf_inline, diag_inline, _, _ = _run_sim(mode="inline_cid")
    pf_bisect, diag_bisect, calls_bisect, _ = _run_sim(mode="bisect")

    assert calls_batch == 2 and calls_bisect > calls_batch
    for pf_ref, diag_ref in ((pf_inline, diag_inline), (pf_bisect, diag_bisect)):
        pd.testing.assert_series_equal(pf_batch.value(), pf_ref.value(), check_exact=True)
        pd.testing.assert_frame_equal(pf_batch.lots_history, pf_ref.lots_history, check_exact=True)
        pd.testing.assert_frame_equal(pf_batch.orders.records_readable, pf_ref.orders.records_readable, check_exact=True)
        pd.testing.assert_frame_equal(pf_batch.trades.records_readable, pf_ref.trades.records_readable, check_exact=True)
        assert diag_batch["roll_events"] == diag_ref["roll_events"] and diag_batch["missing_execution_bar_count"] == diag_ref["missing_execution_bar_count"] == 1

    base_ref = _BASELINE_1A34CA46_20BAR[use_open]
    pd.testing.assert_series_equal(pf_batch.value(), pd.Series(base_ref["equity"], index=dates, name="equity", dtype=float), rtol=0.0, atol=1e-10)
    for inst in ("A", "B", "C"):
        assert pf_batch.lots_history[inst].tolist() == base_ref[f"lots_{inst}"]
    assert len(pf_batch.orders.records_readable) == base_ref["order_count"] and len(diag_batch["roll_events"]) == base_ref["rolls"]
    assert diag_batch["total_transaction_cost"] == pytest.approx(base_ref["tx_cost"], rel=0.0, abs=1e-10)

    t1, cutoff_ts = 8, dates[8]
    pf_trunc, _, _, _ = _run_sim(mode="batch_no_cid", n_bars=t1 + 1)
    pf_tamper, _, _, _ = _run_sim(mode="batch_no_cid", n_bars=20, tamper_after=t1)
    ord_batch, trd_batch = pf_batch.orders.records_readable, pf_batch.trades.records_readable
    closed_batch = trd_batch.loc[(trd_batch["Status"] == "Closed") & (pd.to_datetime(trd_batch["Exit Timestamp"]) <= cutoff_ts)].reset_index(drop=True)
    for pf_cmp in (pf_trunc, pf_tamper):
        pd.testing.assert_series_equal(pf_batch.value().iloc[: t1 + 1], pf_cmp.value().iloc[: t1 + 1], rtol=0.0, atol=0.0)
        pd.testing.assert_frame_equal(pf_batch.lots_history.iloc[: t1 + 1], pf_cmp.lots_history.iloc[: t1 + 1], check_exact=True)
        ord_cmp, trd_cmp = pf_cmp.orders.records_readable, pf_cmp.trades.records_readable
        pd.testing.assert_frame_equal(
            ord_batch.loc[pd.to_datetime(ord_batch["Timestamp"]) <= cutoff_ts].reset_index(drop=True),
            ord_cmp.loc[pd.to_datetime(ord_cmp["Timestamp"]) <= cutoff_ts].reset_index(drop=True), check_exact=True,
        )
        pd.testing.assert_frame_equal(
            closed_batch, trd_cmp.loc[(trd_cmp["Status"] == "Closed") & (pd.to_datetime(trd_cmp["Exit Timestamp"]) <= cutoff_ts)].reset_index(drop=True), check_exact=True
        )

    for i, dt in enumerate(dates):
        fills = ord_batch.loc[ord_batch["Timestamp"] <= dt]
        exp_eq = 200_000.0 + sum(
            float(r["Signed Lots"]) * float(r["Contract Multiplier"]) * (
                (c_close_full[str(r["Concrete Instrument"])][i] if pd.notna(c_close_full[str(r["Concrete Instrument"])][i]) else c_close_full[str(r["Concrete Instrument"])][i - 1])
                - float(r["Price"])
            ) - float(r["Fees"]) for _, r in fills.iterrows()
        )
        assert pf_batch.value().iloc[i] == pytest.approx(exp_eq, rel=0.0, abs=1e-9)
    for inst in ("A", "B", "C"):
        prev = 0
        for dt in dates:
            prev += int(ord_batch.loc[(ord_batch["Column"] == inst) & (ord_batch["Timestamp"] == dt), "Signed Lots"].sum())
            assert int(pf_batch.lots_history.loc[dt, inst]) == prev


def test_nere1756_intraday_session_hint_preserves_prefix():
    dates = pd.date_range("2026-01-05 01:30", periods=3, freq="h", tz="UTC")
    physical = {"A1": [100.0, 110.0, 120.0]}
    panel = {"A": physical["A1"]}
    slot = _make_contract_priced_mock_slot(
        dates=dates, instruments=["A"], open_panel=panel, close_panel=panel,
        contract_open_panel=physical, contract_close_panel=physical, contract_map={(i, "A"): "A1" for i in range(3)},
    )
    orig = slot.bar_feed

    class Feed:
        def read_signal_bars(self, *a, **kw):
            return orig.read_signal_bars(*a, **kw)

        def read_execution_bars(self, req, freq, *, start_utc, end_utc):
            df = orig.read_execution_bars(req, freq, start_utc=start_utc, end_utc=end_utc)
            if not df.empty and req == ["A1"] and (df.timestamp_utc == dates[1]).any():
                raise RuntimeError("Missing Bars for A1 Session=2026-01-05")
            return df.drop(columns=["concrete_instrument_id"], errors="ignore")

    p = pd.DataFrame(panel, index=dates)
    w = pd.DataFrame({"A": [0.5, np.nan, np.nan]}, index=dates)
    cfg = FuturesExecutionConfig(execution_mode="futures_contract", margin_rate=0.2, missing_execution_bar_policy="hold")
    for n in (1, 3):
        pf, d = simulate_futures_contract_portfolio(
            target_weights=w.iloc[:n], price_aligned=p.iloc[:n], open_aligned=p.iloc[:n], use_open=True,
            slot=replace(slot, bar_feed=Feed()), frequency="1h", init_cash=100000.0,
            buy_cost_rate=0.0, sell_cost_rate=0.0, slippage=0.0, config=cfg,
        )
        assert pf.lots_history.A.tolist() == [50] * n
        assert len(pf.orders.records_readable) == 1
        assert pf.value().tolist() == [100000.0, 100000.0, 110000.0][:n]
        assert d["missing_execution_bar_count"] == int(n == 3)




