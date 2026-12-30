"""Tests for non-A-share Slot PIT Replay fast paths, pre-read caching, and causal safety."""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import time

import duckdb
import numpy as np
import pandas as pd
import pytest

from futures_roll_samples import warm_market_calendars  # noqa: F401
from market_db_samples import crypto_profile
from slots import build_slot_from_config
from slots.cn_futures import build_cn_futures_slot
from test_slot_futures import _populate
from utils.bars.futures_roll import build_roll_schedule
from utils.factor_base import FactorBase
from utils.factor_core.slot_execution_mode import IncrementalEMASpec, IncrementalRollingSpec
from utils.market_db.identity import bind_market_db_fingerprint, slot_market_db_identity
from utils.market_db.storage import _create_profile_table
from utils.session_calendar import SessionCalendar
from utils.slots import MarketSlot, ProviderConfig, load_slot_config
from utils.time_axis import BarSchedule


EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "declarative_crypto"


def _build_minute_declarative_slot(
    tmp_path: Path,
    *,
    days: tuple[str, str] = ("2026-01-05", "2026-01-06"),
    frequency: str = "5min",
    instruments: tuple[str, ...] = ("BTC-USD", "ETH-USD"),
    mutate_future_after: pd.Timestamp | None = None,
    with_gaps_and_nans: bool = True,
    slot_config_hash: str | None = "decl-fast-v1",
    slot_data_fingerprint: str | dict | None = "fp-v1",
) -> MarketSlot:
    config = load_slot_config(EXAMPLE / "slot.yaml")
    cal = SessionCalendar(
        "crypto_utc",
        days[0],
        days[1],
        custom_sessions=config.calendar.options["custom_sessions"],
    )
    sched = BarSchedule(cal, frequency, view="ETH", bucket_strategy="segment_anchored")
    rows = []
    for inst_idx, inst in enumerate(instruments):
        step = 0
        for day in cal.sessions():
            slots = sched.for_session(day.strftime("%Y-%m-%d"))
            for ts in slots["start_utc"]:
                step += 1
                # Inject deterministic gap on instrument 0 at step 7 and NaN at step 11.
                if with_gaps_and_nans and inst_idx == 0 and step == 7:
                    continue
                base = 100.0 + 10.0 * inst_idx + 0.5 * step + np.sin(step * 0.3)
                vol = 50.0 + (step % 13) * 3.0
                if mutate_future_after is not None and ts > mutate_future_after:
                    base += 5000.0
                    vol += 9000.0
                close_val = np.nan if (with_gaps_and_nans and inst_idx == 0 and step == 11) else base + 0.2
                rows.append(
                    {
                        "time": ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "instrument_id": inst,
                        "open": base,
                        "high": base + 1.0,
                        "low": base - 1.0,
                        "close": close_val,
                        "volume": vol,
                    }
                )
    bars_df = pd.DataFrame(rows)
    data_dir = tmp_path / ("mutated" if mutate_future_after is not None else "base")
    data_dir.mkdir(parents=True, exist_ok=True)
    bars_df.to_csv(data_dir / "bars.csv", index=False)
    pd.read_csv(EXAMPLE / "funding.csv").to_csv(data_dir / "funding.csv", index=False)

    universe_opts = dict(config.universe.options)
    universe_opts["instruments"] = {
        inst: {
            "asset_class": "crypto",
            "currency": "USD",
            "lot_size": 1,
            "contract_multiplier": 1.0,
        }
        for inst in instruments
    }
    universe_opts["universes"] = {"spot": list(instruments)}
    bar_opts = {
        **config.bar_feed.options,
        "frequency": frequency,
        "timestamp_anchor": "bar_start",
        "column_mapping": {
            "time": "timestamp",
            "instrument_id": "instrument_id",
            "open": "open",
            "high": "high",
            "low": "low",
            "close": "close",
            "volume": "volume",
        },
        "paths": ["bars.csv"],
    }
    bar_opts.pop("instrument_id", None)
    new_cfg = replace(
        config,
        calendar=replace(
            config.calendar,
            options={**config.calendar.options, "start": days[0], "end": days[1]},
        ),
        bar_feed=ProviderConfig("csv_files", bar_opts),
        universe=ProviderConfig("static", universe_opts),
    )
    slot = build_slot_from_config(new_cfg, base_dir=data_dir)
    if slot_config_hash is not None or slot_data_fingerprint is not None:
        slot = replace(
            slot,
            **({"slot_config_hash": slot_config_hash} if slot_config_hash is not None else {}),
            **({"slot_data_fingerprint": slot_data_fingerprint} if slot_data_fingerprint is not None else {}),
        )
    return slot


class _RollingMeanVecFactor(FactorBase):
    CAUSAL_VECTORIZED = True

    def __init__(self, *args, window: int = 4, min_periods: int | None = 2,
                 within_session: bool = True, warmup_sessions: int = 0,
                 warmup_bars: int = 0, aggregation: str = "mean", **kwargs):
        self.window = window
        self.min_periods = min_periods
        self.within_session = within_session
        self.warmup_sessions = warmup_sessions
        self.warmup_bars = warmup_bars
        self.aggregation = aggregation
        super().__init__(*args, **kwargs)

    def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
        vals = self.session_rolling(
            data,
            "close",
            self.window,
            min_periods=self.min_periods,
            within_session=self.within_session,
            warmup_sessions=self.warmup_sessions,
            warmup_bars=self.warmup_bars,
            aggregation=self.aggregation,
        )
        return data[["timestamp_utc", "instrument_id"]].assign(factor_value=vals)

    def _get_cache_inputs(self) -> dict:
        return {
            "window": self.window,
            "min_periods": self.min_periods,
            "within_session": self.within_session,
            "warmup_sessions": self.warmup_sessions,
            "warmup_bars": self.warmup_bars,
            "aggregation": self.aggregation,
        }


class _RollingMeanBuiltinIncFactor(_RollingMeanVecFactor):
    CAUSAL_VECTORIZED = False

    def get_incremental_engine(self) -> IncrementalRollingSpec:
        return IncrementalRollingSpec(
            column="close",
            window=self.window,
            min_periods=self.min_periods,
            within_session=self.within_session,
            warmup_sessions=self.warmup_sessions,
            warmup_bars=self.warmup_bars,
            aggregation=self.aggregation,
        )

    def _get_cache_inputs(self) -> dict:
        return super()._get_cache_inputs()


class _EMAReferenceFactor(FactorBase):
    CAUSAL_VECTORIZED = True

    def __init__(self, *args, span: float = 5.0, min_periods: int = 2,
                 adjust: bool = True, within_session: bool = False,
                 warmup_bars: int = 1, **kwargs):
        self.span = span
        self.min_periods = min_periods
        self.adjust = adjust
        self.within_session = within_session
        self.warmup_bars = warmup_bars
        super().__init__(*args, **kwargs)

    def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
        ordered = data.sort_values(["instrument_id", "timestamp_utc"])
        groups = ["instrument_id", "session_id"] if self.within_session else ["instrument_id"]
        ema = ordered.groupby(groups, sort=False)["close"].transform(
            lambda s: s.ewm(span=self.span, adjust=self.adjust, min_periods=self.min_periods, ignore_na=False).mean()
        )
        slots = ordered.groupby("instrument_id").cumcount()
        ema.loc[(slots < self.warmup_bars) | ~ordered.observed] = np.nan
        return ordered[["timestamp_utc", "instrument_id"]].assign(factor_value=ema.reindex(data.index))

    def _get_cache_inputs(self) -> dict:
        return {
            "span": self.span,
            "min_periods": self.min_periods,
            "adjust": self.adjust,
            "within_session": self.within_session,
            "warmup_bars": self.warmup_bars,
        }


class _EMABuiltinIncFactor(_EMAReferenceFactor):
    CAUSAL_VECTORIZED = False

    def get_incremental_engine(self) -> IncrementalEMASpec:
        return IncrementalEMASpec(
            column="close",
            span=self.span,
            min_periods=self.min_periods,
            adjust=self.adjust,
            within_session=self.within_session,
            warmup_bars=self.warmup_bars,
        )

    def _get_cache_inputs(self) -> dict:
        return super()._get_cache_inputs()


class _CustomIncrementalCumSumFactor(FactorBase):
    """Custom incremental protocol factor matching expanding close sum."""

    CAUSAL_VECTORIZED = False

    def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
        ordered = data.sort_values(["instrument_id", "timestamp_utc"])
        vals = ordered.groupby("instrument_id", sort=False)["close"].transform(
            lambda s: s.expanding(min_periods=1).sum()
        )
        vals.loc[~ordered.observed] = np.nan
        return ordered[["timestamp_utc", "instrument_id"]].assign(factor_value=vals.reindex(data.index))

    def init_incremental_state(self) -> dict[str, float]:
        return {}

    def step_incremental(self, state: dict[str, float], bar_slice: pd.DataFrame):
        new_state = dict(state)
        out = []
        for row in bar_slice.sort_values(["instrument_id", "timestamp_utc"]).itertuples(index=False):
            if row.observed and not np.isnan(row.close):
                new_state[row.instrument_id] = new_state.get(row.instrument_id, 0.0) + float(row.close)
            val = new_state.get(row.instrument_id, np.nan) if row.observed else np.nan
            out.append((row.timestamp_utc, row.instrument_id, val))
        return new_state, pd.DataFrame(out, columns=["timestamp_utc", "instrument_id", "factor_value"])

    def _get_cache_inputs(self) -> dict:
        return {"kind": "cumsum"}


class _LookaheadCrossSectionFactor(FactorBase):
    """Non-causal factor using full-sample mean; must NOT enter single-pass vectorized."""

    def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
        wide = data.pivot(index="timestamp_utc", columns="instrument_id", values="close")
        return wide - wide.mean(axis=0)

    def _get_cache_inputs(self) -> dict:
        return {"kind": "lookahead_mean"}


class _FuturesVecFactor(FactorBase):
    CAUSAL_VECTORIZED = True

    def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
        vals = self.session_rolling(data, "close", 2, min_periods=1, within_session=False)
        return data[["timestamp_utc", "instrument_id"]].assign(factor_value=vals)

    def _get_cache_inputs(self) -> dict:
        return {"window": 2}


def _assert_panels_equal(actual: pd.DataFrame, expected: pd.DataFrame) -> None:
    pd.testing.assert_frame_equal(actual, expected, check_exact=False, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(actual.isna(), expected.isna())


@pytest.mark.parametrize("aggregation", ["mean", "sum", "std", "min", "max", "median"])
@pytest.mark.parametrize("within_session", [True, False])
def test_vectorized_and_incremental_rolling_match_pit_replay_with_nans_and_gaps(
    tmp_path: Path, aggregation: str, within_session: bool
) -> None:
    slot = _build_minute_declarative_slot(
        tmp_path, days=("2026-01-05", "2026-01-06"), frequency="60min", with_gaps_and_nans=True
    )
    common = dict(
        start_date="2026-01-05",
        end_date="2026-01-06",
        stock_pool=["BTC-USD", "ETH-USD"],
        slot=slot,
        data_frequency="60min",
        analysis_mode="time_series",
        window=4,
        min_periods=2,
        within_session=within_session,
        warmup_sessions=1 if not within_session else 0,
        warmup_bars=2,
        aggregation=aggregation,
    )
    pit_factor = _RollingMeanVecFactor(None, "pit", **common, slot_execution_mode="pit_replay")
    vec_factor = _RollingMeanVecFactor(None, "vec", **common, slot_execution_mode="auto")
    inc_factor = _RollingMeanBuiltinIncFactor(None, "inc", **common, slot_execution_mode="auto")

    pit_panel = pit_factor.get_factor_values()
    vec_panel = vec_factor.get_factor_values()
    inc_panel = inc_factor.get_factor_values()

    assert pit_factor.last_slot_execution_mode == "pit_replay"
    assert vec_factor.last_slot_execution_mode == "vectorized"
    assert inc_factor.last_slot_execution_mode == "incremental"

    _assert_panels_equal(vec_panel, pit_panel)
    _assert_panels_equal(inc_panel, pit_panel)
    _assert_panels_equal(vec_factor.get_bar_factor_frame(), pit_factor.get_bar_factor_frame())
    _assert_panels_equal(inc_factor.get_bar_factor_frame(), pit_factor.get_bar_factor_frame())
    assert vec_panel.attrs["incomplete_bar_keys"] == pit_panel.attrs["incomplete_bar_keys"]
    assert inc_panel.attrs["incomplete_bar_keys"] == pit_panel.attrs["incomplete_bar_keys"]


@pytest.mark.parametrize("adjust", [True, False])
def test_incremental_ema_and_custom_protocol_match_pit_replay(tmp_path: Path, adjust: bool) -> None:
    slot = _build_minute_declarative_slot(
        tmp_path, days=("2026-01-05", "2026-01-06"), frequency="60min", with_gaps_and_nans=True
    )
    common = dict(
        start_date="2026-01-05",
        end_date="2026-01-06",
        stock_pool=["BTC-USD", "ETH-USD"],
        slot=slot,
        data_frequency="60min",
        analysis_mode="time_series",
        span=4.0,
        min_periods=2,
        adjust=adjust,
        warmup_bars=1,
    )
    pit_ema = _EMAReferenceFactor(None, "pit_ema", **common, slot_execution_mode="pit_replay")
    vec_ema = _EMAReferenceFactor(None, "vec_ema", **common, slot_execution_mode="auto")
    inc_ema = _EMABuiltinIncFactor(None, "inc_ema", **common, slot_execution_mode="auto")

    pit_panel = pit_ema.get_factor_values()
    vec_panel = vec_ema.get_factor_values()
    inc_panel = inc_ema.get_factor_values()
    assert vec_ema.last_slot_execution_mode == "vectorized"
    assert inc_ema.last_slot_execution_mode == "incremental"
    _assert_panels_equal(vec_panel, pit_panel)
    _assert_panels_equal(inc_panel, pit_panel)

    pit_cus = _CustomIncrementalCumSumFactor(
        None, "pit_cus", "2026-01-05", "2026-01-06", stock_pool=["BTC-USD", "ETH-USD"],
        slot=slot, data_frequency="60min", analysis_mode="time_series", slot_execution_mode="pit_replay",
    )
    inc_cus = _CustomIncrementalCumSumFactor(
        None, "inc_cus", "2026-01-05", "2026-01-06", stock_pool=["BTC-USD", "ETH-USD"],
        slot=slot, data_frequency="60min", analysis_mode="time_series", slot_execution_mode="auto",
    )
    assert inc_cus.get_factor_values() is not None
    assert inc_cus.last_slot_execution_mode == "incremental"
    _assert_panels_equal(inc_cus.get_factor_values(), pit_cus.get_factor_values())


@pytest.mark.parametrize("pool_mode", ["raw", "factor", "both"])
def test_dynamic_pool_modes_match_pit_replay_on_vectorized_and_incremental(
    tmp_path: Path, pool_mode: str
) -> None:
    slot = _build_minute_declarative_slot(
        tmp_path, days=("2026-01-05", "2026-01-06"), frequency="60min", with_gaps_and_nans=True
    )
    pools = {
        "2026-01-05": ["BTC-USD", "ETH-USD"],
        "2026-01-06": ["BTC-USD"],
    }
    common = dict(
        start_date="2026-01-05",
        end_date="2026-01-06",
        use_dynamic_pool=True,
        stock_pools_by_period=pools,
        dynamic_pool_mode=pool_mode,
        slot=slot,
        data_frequency="60min",
        analysis_mode="time_series",
        window=3,
        min_periods=1,
        within_session=False,
    )
    pit_f = _RollingMeanVecFactor(None, "pit_pool", **common, slot_execution_mode="pit_replay")
    vec_f = _RollingMeanVecFactor(None, "vec_pool", **common, slot_execution_mode="auto")
    inc_f = _RollingMeanBuiltinIncFactor(None, "inc_pool", **common, slot_execution_mode="auto")

    pit_df = pit_f.get_factor_values()
    vec_df = vec_f.get_factor_values()
    inc_df = inc_f.get_factor_values()
    assert vec_f.last_slot_execution_mode == "vectorized"
    assert inc_f.last_slot_execution_mode == "incremental"
    _assert_panels_equal(vec_df, pit_df)
    _assert_panels_equal(inc_df, pit_df)

    # Verify rebalance pool replay works identically under fast paths too.
    pit_rep = pit_f._get_factor_values_by_rebalance_pool(2, rebalance_only=False)
    vec_rep = vec_f._get_factor_values_by_rebalance_pool(2, rebalance_only=False)
    inc_rep = inc_f._get_factor_values_by_rebalance_pool(2, rebalance_only=False)
    _assert_panels_equal(vec_rep, pit_rep)
    _assert_panels_equal(inc_rep, pit_rep)


def test_zero_lookahead_future_bar_mutation_and_unsafe_route_fallback(tmp_path: Path, caplog) -> None:
    cutoff = pd.Timestamp("2026-01-05T12:00:00Z")
    base_slot = _build_minute_declarative_slot(
        tmp_path / "base", days=("2026-01-05", "2026-01-06"), frequency="60min"
    )
    mutated_slot = _build_minute_declarative_slot(
        tmp_path / "mut", days=("2026-01-05", "2026-01-06"), frequency="60min",
        mutate_future_after=cutoff,
    )

    for cls, expected_mode in [
        (_RollingMeanVecFactor, "vectorized"),
        (_RollingMeanBuiltinIncFactor, "incremental"),
        (_EMABuiltinIncFactor, "incremental"),
        (_CustomIncrementalCumSumFactor, "incremental"),
    ]:
        kwargs = dict(
            start_date="2026-01-05",
            end_date="2026-01-06",
            stock_pool=["BTC-USD", "ETH-USD"],
            data_frequency="60min",
            analysis_mode="time_series",
        )
        f_base = cls(None, "base", slot=base_slot, **kwargs)
        f_mut = cls(None, "mut", slot=mutated_slot, **kwargs)
        p_base = f_base.get_factor_values()
        p_mut = f_mut.get_factor_values()
        assert f_base.last_slot_execution_mode == expected_mode
        assert f_mut.last_slot_execution_mode == expected_mode
        # Historical prefix up to and including cutoff must be untouched by future price/volume changes.
        hist_idx = p_base.index <= cutoff
        _assert_panels_equal(p_mut.loc[hist_idx], p_base.loc[hist_idx])
        assert not np.allclose(
            p_mut.loc[~hist_idx].fillna(0.0).to_numpy(),
            p_base.loc[~hist_idx].fillna(0.0).to_numpy(),
        )

    # Non-causal un-annotated factor MUST fall back to pit_replay and remain causal.
    lk_base = _LookaheadCrossSectionFactor(
        None, "lk_base", "2026-01-05", "2026-01-06",
        stock_pool=["BTC-USD", "ETH-USD"], slot=base_slot,
        data_frequency="60min", analysis_mode="time_series",
    )
    lk_mut = _LookaheadCrossSectionFactor(
        None, "lk_mut", "2026-01-05", "2026-01-06",
        stock_pool=["BTC-USD", "ETH-USD"], slot=mutated_slot,
        data_frequency="60min", analysis_mode="time_series",
    )
    lk_p_base = lk_base.get_factor_values()
    lk_p_mut = lk_mut.get_factor_values()
    assert lk_base.last_slot_execution_mode == "pit_replay"
    assert lk_mut.last_slot_execution_mode == "pit_replay"
    hist_idx = lk_p_base.index <= cutoff
    _assert_panels_equal(lk_p_mut.loc[hist_idx], lk_p_base.loc[hist_idx])

    # Explicit CAUSAL_VECTORIZED = False or unverified None MUST block forced slot_execution_mode='vectorized'.
    class _ExplicitUnsafe(_LookaheadCrossSectionFactor):
        CAUSAL_VECTORIZED = False

    for cls, expected_reason in [
        (_LookaheadCrossSectionFactor, "fallback_pit_replay:unverified_factor_causality"),
        (_ExplicitUnsafe, "fallback_pit_replay:non_causal_factor"),
    ]:
        with caplog.at_level("WARNING"):
            forced = cls(
                None, "unsafe", "2026-01-05", "2026-01-06",
                stock_pool=["BTC-USD", "ETH-USD"], slot=base_slot,
                data_frequency="60min", analysis_mode="time_series",
                slot_execution_mode="vectorized",
            )
            _assert_panels_equal(forced.get_factor_values(), lk_p_base)
        assert forced.last_slot_execution_mode == "pit_replay"
        assert forced.last_performance_metrics["slot_execution_reason"] == expected_reason
        assert "Slot execution mode vectorized blocked" in caplog.text
        caplog.clear()

        forced_mut = cls(
            None, "unsafe_mut", "2026-01-05", "2026-01-06",
            stock_pool=["BTC-USD", "ETH-USD"], slot=mutated_slot,
            data_frequency="60min", analysis_mode="time_series",
            slot_execution_mode="vectorized",
        )
        _assert_panels_equal(forced_mut.get_factor_values().loc[hist_idx], lk_p_base.loc[hist_idx])
        assert forced_mut.last_slot_execution_mode == "pit_replay"


@pytest.mark.usefixtures("warm_market_calendars")
def test_futures_dynamic_adjustment_falls_back_to_pit_replay_while_none_uses_fast_path() -> None:
    start, end = "2026-01-05", "2026-01-09"
    with duckdb.connect(config={"threads": 1}) as conn:
        _populate(conn, root="CU", exchange="SHFE", start=start, end=end, expiries=["2026-02", "2026-03"])
        build_roll_schedule(conn, product_roots=["CU"], start="2026-01-06", end=end)

        # Dynamic roll adjustment -> MUST fall back to pit_replay even when factor declares vectorized/forced.
        for adj in ("ratio_back", "panama_canal"):
            slot_adj = build_cn_futures_slot(conn, product_root="CU", start=start, end=end, adjustment=adj)
            f_auto = _FuturesVecFactor(
                None, f"fut_{adj}", "2026-01-06", end, stock_pool=["CU"],
                slot=slot_adj, data_frequency="1d", analysis_mode="time_series",
                slot_execution_mode="vectorized",
            )
            f_pit = _FuturesVecFactor(
                None, f"fut_{adj}_pit", "2026-01-06", end, stock_pool=["CU"],
                slot=slot_adj, data_frequency="1d", analysis_mode="time_series",
                slot_execution_mode="pit_replay",
            )
            _assert_panels_equal(f_auto.get_factor_values(), f_pit.get_factor_values())
            assert f_auto.last_slot_execution_mode == "pit_replay"

        # Unadjusted futures slot -> safe for vectorized/incremental fast path & matches pit_replay.
        slot_none = build_cn_futures_slot(conn, product_root="CU", start=start, end=end, adjustment="none")
        f_none_vec = _FuturesVecFactor(
            None, "fut_none_vec", "2026-01-06", end, stock_pool=["CU"],
            slot=slot_none, data_frequency="1d", analysis_mode="time_series",
        )
        f_none_pit = _FuturesVecFactor(
            None, "fut_none_pit", "2026-01-06", end, stock_pool=["CU"],
            slot=slot_none, data_frequency="1d", analysis_mode="time_series",
            slot_execution_mode="pit_replay",
        )
        _assert_panels_equal(f_none_vec.get_factor_values(), f_none_pit.get_factor_values())
        assert f_none_vec.last_slot_execution_mode == "vectorized"


def test_pre_read_cache_and_io_counts_eliminate_redundant_reads(tmp_path: Path, monkeypatch) -> None:
    slot = _build_minute_declarative_slot(
        tmp_path, days=("2026-01-05", "2026-01-05"), frequency="30min",
        instruments=("BTC-USD",), with_gaps_and_nans=False,
    )
    read_calls = 0
    orig_read = slot.bar_feed.read_signal_bars

    def counted_read(*args, **kwargs):
        nonlocal read_calls
        read_calls += 1
        return orig_read(*args, **kwargs)

    monkeypatch.setattr(slot.bar_feed, "read_signal_bars", counted_read)
    cache_dir = str(tmp_path / "cache")

    # 1. Immutable-slot PIT Replay reads once and slices in memory (O(1) IO).
    pit_f = _RollingMeanVecFactor(
        None, "io_probe", "2026-01-05", "2026-01-05", stock_pool=["BTC-USD"],
        slot=slot, data_frequency="30min", analysis_mode="time_series",
        window=4, slot_execution_mode="pit_replay",
    )
    pit_panel = pit_f.get_factor_values()
    assert read_calls == 1

    # 2. Vectorized fast path drops IO from O(T) to O(1), and 2nd run hits pre-read cache with 0 IO.
    read_calls = 0
    vec_f = _RollingMeanVecFactor(
        None, "io_probe", "2026-01-05", "2026-01-05", stock_pool=["BTC-USD"],
        slot=slot, data_frequency="30min", analysis_mode="time_series",
        window=4, cache_dir=cache_dir, slot_execution_mode="auto",
    )
    vec_panel = vec_f.get_factor_values()
    assert read_calls == 1
    assert vec_f.last_slot_execution_mode == "vectorized"
    assert vec_f.last_performance_metrics["slot_cache_hit"] is False
    _assert_panels_equal(vec_panel, pit_panel)

    # Fresh instance hitting pre-read cache: 0 bar reads and 0 calculate_factor calls!
    read_calls = 0
    vec_cached = _RollingMeanVecFactor(
        None, "io_probe", "2026-01-05", "2026-01-05", stock_pool=["BTC-USD"],
        slot=slot, data_frequency="30min", analysis_mode="time_series",
        window=4, cache_dir=cache_dir, slot_execution_mode="auto",
    )
    monkeypatch.setattr(vec_cached, "calculate_factor", lambda _: pytest.fail("cache should skip compute"))
    cached_bar_frame = vec_cached.get_bar_factor_frame()
    assert read_calls == 0
    assert vec_cached.last_performance_metrics["slot_cache_hit"] is True
    _assert_panels_equal(cached_bar_frame, vec_f.get_bar_factor_frame())

    # 3. Incremental fast path also does O(1) read on miss and 0 reads on cache hit.
    read_calls = 0
    inc_f = _RollingMeanBuiltinIncFactor(
        None, "io_probe_inc", "2026-01-05", "2026-01-05", stock_pool=["BTC-USD"],
        slot=slot, data_frequency="30min", analysis_mode="time_series",
        window=4, cache_dir=cache_dir, slot_execution_mode="auto",
    )
    inc_panel = inc_f.get_factor_values()
    assert read_calls == 1
    assert inc_f.last_slot_execution_mode == "incremental"
    _assert_panels_equal(inc_panel, pit_panel)

    read_calls = 0
    inc_cached = _RollingMeanBuiltinIncFactor(
        None, "io_probe_inc", "2026-01-05", "2026-01-05", stock_pool=["BTC-USD"],
        slot=slot, data_frequency="30min", analysis_mode="time_series",
        window=4, cache_dir=cache_dir, slot_execution_mode="auto",
    )
    _assert_panels_equal(inc_cached.get_factor_values(), pit_panel)
    assert read_calls == 0
    assert inc_cached.last_performance_metrics["slot_cache_hit"] is True

    # 4. Invalidation on fingerprint change & force_recalculate=True.
    read_calls = 0
    _assert_panels_equal(inc_cached.get_factor_values(force_recalculate=True), pit_panel)
    assert read_calls == 1
    assert inc_cached.last_performance_metrics["slot_cache_hit"] is False

    read_calls = 0
    slot_v2 = replace(slot, slot_data_fingerprint="fp-v2")
    inc_v2 = _RollingMeanBuiltinIncFactor(
        None, "io_probe_inc", "2026-01-05", "2026-01-05", stock_pool=["BTC-USD"],
        slot=slot_v2, data_frequency="30min", analysis_mode="time_series",
        window=4, cache_dir=cache_dir, slot_execution_mode="auto",
    )
    _assert_panels_equal(inc_v2.get_factor_values(), pit_panel)
    assert read_calls == 1
    assert inc_v2.last_performance_metrics["slot_cache_hit"] is False

    # 5. Unfingerprinted mutable slot must never serve stale pre-read cache across disk edits.
    unfp_slot = _build_minute_declarative_slot(
        tmp_path / "unfp", days=("2026-01-05", "2026-01-05"), frequency="60min",
        instruments=("BTC-USD",), with_gaps_and_nans=False, slot_data_fingerprint=None,
    )
    unfp_cache = str(tmp_path / "unfp_cache")
    f_unfp1 = _RollingMeanVecFactor(
        None, "unfp", "2026-01-05", "2026-01-05", stock_pool=["BTC-USD"],
        slot=unfp_slot, data_frequency="60min", analysis_mode="time_series",
        window=4, cache_dir=unfp_cache, slot_execution_mode="auto",
    )
    p_unfp1 = f_unfp1.get_factor_values()
    csv_path = tmp_path / "unfp" / "base" / "bars.csv"
    edited = pd.read_csv(csv_path)
    edited["close"] = edited["close"] + 100.0
    edited.to_csv(csv_path, index=False)
    f_unfp2 = _RollingMeanVecFactor(
        None, "unfp", "2026-01-05", "2026-01-05", stock_pool=["BTC-USD"],
        slot=unfp_slot, data_frequency="60min", analysis_mode="time_series",
        window=4, cache_dir=unfp_cache, slot_execution_mode="auto",
    )
    p_unfp2 = f_unfp2.get_factor_values()
    assert f_unfp2.last_performance_metrics["slot_cache_hit"] is False
    assert np.allclose((p_unfp2 - p_unfp1).dropna().to_numpy(), 100.0)

    with pytest.raises(ValueError, match="slot_execution_mode"):
        _RollingMeanVecFactor(
            None, "bad_mode", "2026-01-05", "2026-01-05", stock_pool=["BTC-USD"],
            slot=slot, data_frequency="60min", analysis_mode="time_series",
            slot_execution_mode="unsafe",
        )


def test_duckdb_table_market_db_slot_invalidates_after_bar_update_for_all_modes(tmp_path: Path, monkeypatch) -> None:
    """Market DB identity alone is not a content fingerprint; SQL bar edits must never return stale caches."""
    config = load_slot_config(EXAMPLE / "slot.yaml")
    db_path = tmp_path / "market.duckdb"
    raw = pd.DataFrame(
        [
            {"symbol": "BTC-USD", "time": "2026-01-03T01:00:00Z", "open": 100.0, "high": 104.0, "low": 99.0, "close": 100.0, "volume": 12.0},
            {"symbol": "BTC-USD", "time": "2026-01-03T02:00:00Z", "open": 101.0, "high": 105.0, "low": 100.0, "close": 101.0, "volume": 13.0},
            {"symbol": "BTC-USD", "time": "2026-01-03T03:00:00Z", "open": 102.0, "high": 106.0, "low": 101.0, "close": 102.0, "volume": 14.0},
        ]
    )
    with duckdb.connect(str(db_path)) as conn:
        _create_profile_table(conn, crypto_profile())
        conn.from_df(raw.assign(time=pd.to_datetime(raw["time"], utc=True))).create("bars")

    bar_opts = {k: v for k, v in config.bar_feed.options.items() if k != "paths"}
    bar_opts.update(path=db_path.name, table="main.bars")
    decl_cfg = replace(
        config,
        bar_feed=ProviderConfig("duckdb_table", bar_opts),
        aux_features=ProviderConfig("none", {}),
    )
    slot = build_slot_from_config(decl_cfg, base_dir=tmp_path)
    assert slot.slot_config_hash is not None
    assert slot.slot_data_fingerprint == slot_market_db_identity(slot)

    cache_dir = str(tmp_path / "cache")
    common = dict(
        start_date="2026-01-03",
        end_date="2026-01-03",
        stock_pool=["BTC-USD"],
        slot=slot,
        data_frequency="1h",
        analysis_mode="time_series",
        window=2,
        min_periods=1,
        within_session=True,
    )

    pit_before = _RollingMeanVecFactor(None, "db_pit", **common, cache_dir=cache_dir, slot_execution_mode="pit_replay").get_factor_values()
    vec_before = _RollingMeanVecFactor(None, "db_vec", **common, cache_dir=cache_dir, slot_execution_mode="vectorized").get_factor_values()
    _assert_panels_equal(vec_before, pit_before)

    # Historical bar revision directly in DuckDB.
    with duckdb.connect(str(db_path)) as conn:
        conn.execute("UPDATE main.bars SET close = close + 1000.0")

    pit_uncached = _RollingMeanVecFactor(None, "db_pit", **common, cache_dir=None, slot_execution_mode="pit_replay").get_factor_values()
    pit_after = _RollingMeanVecFactor(None, "db_pit", **common, cache_dir=cache_dir, slot_execution_mode="pit_replay")
    vec_after = _RollingMeanVecFactor(None, "db_vec", **common, cache_dir=cache_dir, slot_execution_mode="vectorized")
    auto_after = _RollingMeanVecFactor(None, "db_vec", **common, cache_dir=cache_dir, slot_execution_mode="auto")

    pit_after_df = pit_after.get_factor_values()
    vec_after_df = vec_after.get_factor_values()
    auto_after_df = auto_after.get_factor_values()

    assert pit_after.last_performance_metrics["slot_cache_hit"] is False
    assert vec_after.last_performance_metrics["slot_cache_hit"] is False
    assert auto_after.last_performance_metrics["slot_cache_hit"] is False
    _assert_panels_equal(pit_after_df, pit_uncached)
    _assert_panels_equal(vec_after_df, pit_uncached)
    _assert_panels_equal(auto_after_df, pit_uncached)
    assert np.allclose((pit_after_df - pit_before).dropna().to_numpy(), 1000.0)

    # Explicit content-level fingerprint alongside market_db_identity enables pre-read cache with 0 IO.
    pinned_slot = replace(
        slot,
        slot_data_fingerprint=bind_market_db_fingerprint({"snapshot": "s1"}, slot_market_db_identity(slot)),
    )
    pinned_cold = _RollingMeanVecFactor(
        None, "db_pinned", **{**common, "slot": pinned_slot}, cache_dir=cache_dir, slot_execution_mode="vectorized"
    )
    pinned_df = pinned_cold.get_factor_values()
    assert pinned_cold.last_performance_metrics["slot_cache_hit"] is False

    read_calls = 0
    orig_read = pinned_slot.bar_feed.read_signal_bars

    def counted(*args, **kwargs):
        nonlocal read_calls
        read_calls += 1
        return orig_read(*args, **kwargs)

    monkeypatch.setattr(pinned_slot.bar_feed, "read_signal_bars", counted)
    pinned_warm = _RollingMeanVecFactor(
        None, "db_pinned", **{**common, "slot": pinned_slot}, cache_dir=cache_dir, slot_execution_mode="vectorized"
    )
    _assert_panels_equal(pinned_warm.get_factor_values(), pinned_df)
    assert read_calls == 0
    assert pinned_warm.last_performance_metrics["slot_cache_hit"] is True


def test_non_bar_grid_panel_vectorized_fast_path(tmp_path: Path, monkeypatch) -> None:
    slot = _build_minute_declarative_slot(
        tmp_path, days=("2026-01-05", "2026-01-06"), frequency="60min",
        instruments=("BTC-USD",), with_gaps_and_nans=False,
    )

    class _PanelTurnover(FactorBase):
        CAUSAL_VECTORIZED = True

        def _get_raw_data_for_factor(self):
            return self._fetch_raw_data(["close", "volume"], table_name="price_data")

        def calculate_factor(self, data):
            return data.assign(val=data.close * data.volume).pivot(
                index="date", columns="code", values="val"
            )

        def _get_cache_inputs(self):
            return {"kind": "panel_turnover"}

    reads = 0
    orig_read = slot.bar_feed.read_signal_bars

    def counted(*args, **kwargs):
        nonlocal reads
        reads += 1
        return orig_read(*args, **kwargs)

    monkeypatch.setattr(slot.bar_feed, "read_signal_bars", counted)
    pit_f = _PanelTurnover(
        None, "pt", "2026-01-05", "2026-01-06", stock_pool=["BTC-USD"],
        slot=slot, data_frequency="60min", analysis_mode=None, slot_execution_mode="pit_replay",
    )
    pit_df = pit_f.get_factor_values()
    assert reads == 1

    reads = 0
    vec_f = _PanelTurnover(
        None, "pt", "2026-01-05", "2026-01-06", stock_pool=["BTC-USD"],
        slot=slot, data_frequency="60min", analysis_mode=None,
        cache_dir=str(tmp_path / "cache"), slot_execution_mode="auto",
    )
    vec_df = vec_f.get_factor_values()
    assert reads == 1
    assert vec_f.last_slot_execution_mode == "vectorized"
    _assert_panels_equal(vec_df, pit_df)

    reads = 0
    _assert_panels_equal(vec_f.get_factor_values(), pit_df)
    assert reads == 0


@pytest.mark.slow
def test_minute_bar_performance_and_io_benchmark(tmp_path: Path, monkeypatch) -> None:
    # 15min bars over 3 full 24x7 days x 2 instruments = 288 cutoffs, 576 bar-rows.
    slot = _build_minute_declarative_slot(
        tmp_path, days=("2026-01-05", "2026-01-07"), frequency="15min",
        instruments=("BTC-USD", "ETH-USD"), with_gaps_and_nans=False,
    )
    io_count = 0
    orig_read = slot.bar_feed.read_signal_bars

    def counted_read(*args, **kwargs):
        nonlocal io_count
        io_count += 1
        return orig_read(*args, **kwargs)

    monkeypatch.setattr(slot.bar_feed, "read_signal_bars", counted_read)
    cache_dir = str(tmp_path / "bench_cache")
    common = dict(
        start_date="2026-01-05",
        end_date="2026-01-07",
        stock_pool=["BTC-USD", "ETH-USD"],
        slot=slot,
        data_frequency="15min",
        analysis_mode="time_series",
        window=8,
        min_periods=2,
        within_session=False,
    )

    # Benchmark pit_replay
    io_count = 0
    t0 = time.perf_counter()
    pit_panel = _RollingMeanVecFactor(
        None, "bench", **common, slot_execution_mode="pit_replay"
    ).get_factor_values()
    pit_sec = time.perf_counter() - t0
    pit_io = io_count

    # Benchmark vectorized
    io_count = 0
    t0 = time.perf_counter()
    vec_panel = _RollingMeanVecFactor(
        None, "bench", **common, cache_dir=cache_dir, slot_execution_mode="auto"
    ).get_factor_values()
    vec_sec = time.perf_counter() - t0
    vec_io = io_count

    # Benchmark incremental
    io_count = 0
    t0 = time.perf_counter()
    inc_panel = _RollingMeanBuiltinIncFactor(
        None, "bench_inc", **common, cache_dir=cache_dir, slot_execution_mode="auto"
    ).get_factor_values()
    inc_sec = time.perf_counter() - t0
    inc_io = io_count

    # Benchmark pre-read cache hit
    io_count = 0
    t0 = time.perf_counter()
    cached_panel = _RollingMeanBuiltinIncFactor(
        None, "bench_inc", **common, cache_dir=cache_dir, slot_execution_mode="auto"
    ).get_factor_values()
    cache_sec = time.perf_counter() - t0
    cache_io = io_count

    _assert_panels_equal(vec_panel, pit_panel)
    _assert_panels_equal(inc_panel, pit_panel)
    _assert_panels_equal(cached_panel, pit_panel)

    assert pit_io == 1
    assert vec_io == 1
    assert inc_io == 1
    assert cache_io == 0
    assert vec_sec < pit_sec
    assert inc_sec < pit_sec

    summary = {
        "cutoffs": 288,
        "instruments": 2,
        "pit_replay": {"seconds": round(pit_sec, 4), "io_calls": pit_io},
        "vectorized": {"seconds": round(vec_sec, 4), "io_calls": vec_io, "speedup": round(pit_sec / max(vec_sec, 1e-6), 2)},
        "incremental": {"seconds": round(inc_sec, 4), "io_calls": inc_io, "speedup": round(pit_sec / max(inc_sec, 1e-6), 2)},
        "cache_hit": {"seconds": round(cache_sec, 4), "io_calls": cache_io},
    }
    print("SLOT_FAST_PATH_BENCHMARK=" + json.dumps(summary, sort_keys=True))


def test_ashare_scale_invariant_vectorized_fast_path_matches_day_by_day_pit_replay() -> None:
    """Spec-First I1 + Differential Oracle: vectorized fast path matches per-day PIT replay."""
    from backtest_and_analysis.evaluation.causal_gate import verify_factor_causality
    from utils.pit import apply_pit_adjustment

    dates = pd.bdate_range("2024-01-02", periods=8)
    rows = []
    for idx, day in enumerate(dates):
        f_a = 2.0 if idx >= 4 else 1.0
        rows.append((day, "000001.XSHE", 100.0 * (1.02 ** idx) / f_a, f_a))
        rows.append((day, "000002.XSHE", np.nan if idx == 2 else 50.0 * (1.01 ** idx), 1.0))
    raw_panel = pd.DataFrame(rows, columns=["date", "code", "close", "factor"])

    class _ScaleInvariantRatioFactor(FactorBase):
        CAUSAL_VECTORIZED = True

        def _get_raw_data_for_factor(self):
            return raw_panel.copy()

        def calculate_factor(self, data):
            wide = data.pivot(index="date", columns="code", values="close").sort_index()
            return wide / wide.rolling(3, min_periods=2).mean()

    vec_factor = _ScaleInvariantRatioFactor(
        None, "ma_ratio_vec", "2024-01-02", dates[-1].strftime("%Y-%m-%d"),
        stock_pool=["000001.XSHE", "000002.XSHE"], data_bindings={}, pit_enabled=True,
    )
    assert verify_factor_causality(vec_factor, n_truncations=3, seed=7).causal_passed is True
    vec_out = vec_factor.get_factor_values()

    replay_rows = []
    for cutoff in dates:
        sub = raw_panel.loc[raw_panel["date"] <= cutoff].copy()
        pit_sub = apply_pit_adjustment(sub)
        wide = pit_sub.pivot(index="date", columns="code", values="close").sort_index()
        replay_panel = wide / wide.rolling(3, min_periods=2).mean()
        replay_rows.append(replay_panel.loc[[cutoff]])
    replay_out = pd.concat(replay_rows, axis=0)

    _assert_panels_equal(vec_out, replay_out)


# ---------------------------------------------------------------------------
# NERE-3561: BatchSharedBarContext & batch_materialize_bar_factors (C5-a..d)
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def _cn_eq_batch_shared_db(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, list[str]]:
    """Module-scoped native cn_equity_bars DB (1d + 5min) with cache_revision."""
    from fixtures.native_cn_equity_mini import OPEN_DAYS, build_native_cn_equity_mini_db
    from utils.data_revision import advance_revision

    db_path = build_native_cn_equity_mini_db(
        tmp_path_factory.mktemp("cn_eq_batch_shared") / "mini.duckdb",
        include_5m=True,
    )
    with duckdb.connect(str(db_path)) as conn:
        advance_revision(conn)
    return db_path, [d.isoformat() for d in OPEN_DAYS]


def _unlock_one_pass_for_test(factor: FactorBase) -> FactorBase:
    """Attach a verified Scope-Bound one_pass credential matching build_causal_gate_scope."""
    from utils.factor_core.slot_execution_mode import build_causal_gate_scope

    scope = build_causal_gate_scope(factor)
    assert scope is not None
    factor._causal_gate_passed = True
    factor._causal_gate_price_scale_invariant = True
    factor._causal_gate_scope = scope
    factor._causal_gate_unfiltered_union_verified = True
    return factor


class _SharedBarRatioFactor(FactorBase):
    """Pure Bar scale-invariant factor parameterized by window & weight for batch parity tests."""

    CAUSAL_VECTORIZED = True

    def __init__(self, *args, window: int = 3, weight: float = 1.0, **kwargs):
        self.window = window
        self.weight = weight
        super().__init__(*args, **kwargs)

    def _get_cache_inputs(self) -> dict[str, object]:
        return {"window": self.window, "weight": self.weight}

    def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
        wide = data.pivot(index="timestamp_utc", columns="instrument_id", values="close").sort_index()
        ma = wide.rolling(self.window, min_periods=1).mean()
        return (wide / ma - 1.0) * self.weight


class _SharedBarMutatingFactor(FactorBase):
    """Adversarial factor attempting column replacement, insertion, drop, and attrs poisoning."""

    CAUSAL_VECTORIZED = True

    def __init__(self, *args, probe_inplace_write: bool = False, **kwargs):
        self.probe_inplace_write = probe_inplace_write
        self.inplace_errors: list[str] = []
        super().__init__(*args, **kwargs)

    def _get_cache_inputs(self) -> dict[str, object]:
        return {"probe_inplace_write": self.probe_inplace_write}

    def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
        if self.probe_inplace_write:
            for op in (
                lambda: data["close"].to_numpy(copy=False).__setitem__(0, 999.0),
                lambda: data["observed"].to_numpy(copy=False).__setitem__(0, False),
                lambda: data["timestamp_utc"].array._ndarray.__setitem__(0, 0),
            ):
                try:
                    op()
                except ValueError as exc:
                    self.inplace_errors.append(str(exc))
        # Mutate the shallow shell and attrs aggressively (NERE-3529 P1-3 C5 counterexample).
        orig_close = data["close"].copy()
        data["close"] = 99.0
        data["injected"] = 1.0
        if "open" in data.columns:
            data.drop(columns=["open"], inplace=True)
        data.attrs["poison"] = "bad"
        if isinstance(data.attrs.get("calendar_hash"), dict) and data.attrs["calendar_hash"]:
            first_key = next(iter(data.attrs["calendar_hash"]))
            data.attrs["calendar_hash"][first_key] = "CORRUPTED_HASH"
        if isinstance(data.attrs.get("instrument_metadata"), list) and data.attrs["instrument_metadata"]:
            data.attrs["instrument_metadata"][0]["currency"] = "POISON_CCY"
        if isinstance(data.attrs.get("raw_coverage_by_instrument"), dict):
            data.attrs["raw_coverage_by_instrument"].clear()
        wide = pd.DataFrame(
            {"timestamp_utc": data["timestamp_utc"], "instrument_id": data["instrument_id"], "v": orig_close}
        ).pivot(index="timestamp_utc", columns="instrument_id", values="v").sort_index()
        return wide / wide.rolling(2, min_periods=1).mean()


class _SharedBarInspectingFactor(FactorBase):
    """Records exact columns, close values, and attrs seen during calculate_factor."""

    CAUSAL_VECTORIZED = True

    def __init__(self, *args, **kwargs):
        self.observed_columns: list[str] = []
        self.observed_attrs: dict[str, object] = {}
        self.observed_close: np.ndarray | None = None
        super().__init__(*args, **kwargs)

    def _get_cache_inputs(self) -> dict[str, object]:
        return {}

    def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
        self.observed_columns = list(data.columns)
        self.observed_attrs = {
            "has_poison": "poison" in data.attrs,
            "calendar_hash": dict(data.attrs.get("calendar_hash", {})),
            "currencies": [m.get("currency") for m in data.attrs.get("instrument_metadata", [])],
            "coverage_keys": sorted(data.attrs.get("raw_coverage_by_instrument", {}).keys()),
        }
        self.observed_close = data["close"].to_numpy(copy=True)
        wide = data.pivot(index="timestamp_utc", columns="instrument_id", values="close").sort_index()
        return wide / wide.rolling(2, min_periods=1).mean()


def test_nere3561_c5a_readonly_arrays_block_inplace_write(_cn_eq_batch_shared_db: tuple[Path, list[str]]) -> None:
    """C5-a: Shared backing arrays are read-only on both miss and hit; in-place writes raise ValueError."""
    from slots.cn_equity_bars import build_cn_equity_bars
    from utils.factor_core import bar_bridge
    from utils.factor_core.batch_shared_bar_context import BatchSharedBarContext

    db_path, days = _cn_eq_batch_shared_db
    insts = ["000001.XSHE", "000002.XSHE"]
    with duckdb.connect(str(db_path), read_only=True) as conn:
        slot = build_cn_equity_bars(conn)
        f1 = _SharedBarRatioFactor(
            None, "ro_1", days[0], days[-1], stock_pool=insts,
            slot=slot, data_frequency="1d", analysis_mode="cross_sectional",
        )
        f2 = _SharedBarRatioFactor(
            None, "ro_2", days[0], days[-1], stock_pool=insts,
            slot=slot, data_frequency="1d", analysis_mode="cross_sectional",
        )
        clock = f1._slot_clock()
        max_cutoff = clock["signal_available_at"].max()

        with BatchSharedBarContext(batch_size=4) as ctx:
            bars1, grid1, cals1 = bar_bridge._read_slot_bars(f1, expected=clock, as_of=max_cutoff)
            orig_close = grid1["close"].to_numpy(copy=True)
            assert ctx.misses == 1 and ctx.hits == 0
            assert not grid1["close"].to_numpy(copy=False).flags.writeable
            assert not bars1["close"].to_numpy(copy=False).flags.writeable
            assert not grid1["observed"].to_numpy(copy=False).flags.writeable
            assert not grid1["timestamp_utc"].array._ndarray.flags.writeable

            with pytest.raises(ValueError, match="read-only"):
                grid1["close"].to_numpy(copy=False)[0] = 999.0
            with pytest.raises(ValueError, match="read-only"):
                grid1.loc[0, "close"] = 999.0
            with pytest.raises(ValueError, match="read-only"):
                bars1["close"].to_numpy(copy=False)[0] = 888.0
            with pytest.raises(ValueError, match="read-only"):
                grid1["timestamp_utc"].array._ndarray[0] = 0

            # Mutate returned calendars dict; next checkout must still see pristine calendars.
            cals1.clear()
            bars2, grid2, cals2 = bar_bridge._read_slot_bars(f2, expected=clock, as_of=max_cutoff)
            assert ctx.hits == 1 and ctx.misses == 1
            assert np.shares_memory(grid1["close"].to_numpy(copy=False), grid2["close"].to_numpy(copy=False))
            assert not grid2["close"].to_numpy(copy=False).flags.writeable
            with pytest.raises(ValueError, match="read-only"):
                grid2["close"].to_numpy(copy=False)[0] = 777.0
            np.testing.assert_array_equal(grid2["close"].to_numpy(copy=True), orig_close)
            assert set(cals2.keys()) == set(insts)
        assert ctx.entries == 0


def test_nere3561_c5b_shallow_shell_blocks_column_and_attrs_pollution(
    _cn_eq_batch_shared_db: tuple[Path, list[str]],
) -> None:
    """C5-b (NERE-3529 P1-3): Column replacement, drop, and attrs poisoning never leak across factors."""
    from slots.cn_equity_bars import build_cn_equity_bars
    from utils.factor_core.batch_shared_bar_context import batch_materialize_bar_factors

    db_path, days = _cn_eq_batch_shared_db
    insts = ["000001.XSHE", "000002.XSHE", "600000.XSHG"]
    with duckdb.connect(str(db_path), read_only=True) as conn:
        slot = build_cn_equity_bars(conn, frequency="1d")
        # Baseline isolated run for reference inspection.
        ref_inspector = _unlock_one_pass_for_test(_SharedBarInspectingFactor(
            None, "ref_insp", days[0], days[-1], stock_pool=insts,
            slot=slot, data_frequency="1d", analysis_mode="cross_sectional",
        ))
        ref_out = ref_inspector.get_factor_values()
        assert ref_inspector.last_slot_execution_mode == "vectorized"

        attacker = _unlock_one_pass_for_test(_SharedBarMutatingFactor(
            None, "attacker", days[0], days[-1], stock_pool=insts,
            slot=slot, data_frequency="1d", analysis_mode="cross_sectional",
            probe_inplace_write=True,
        ))
        victim = _unlock_one_pass_for_test(_SharedBarInspectingFactor(
            None, "victim", days[0], days[-1], stock_pool=insts,
            slot=slot, data_frequency="1d", analysis_mode="cross_sectional",
        ))

        batch_res = batch_materialize_bar_factors([attacker, victim], batch_size=10)
        assert attacker.last_slot_execution_mode == "vectorized"
        assert victim.last_slot_execution_mode == "vectorized"
        assert len(attacker.inplace_errors) == 3
        assert all("read-only" in msg for msg in attacker.inplace_errors)
        assert batch_res.stats["misses"] == 1
        assert batch_res.stats["hits"] == 1
        assert batch_res.stats["entries"] == 0

        assert victim.observed_columns == ref_inspector.observed_columns
        assert "injected" not in victim.observed_columns
        assert "open" in victim.observed_columns
        assert victim.observed_attrs == ref_inspector.observed_attrs
        assert victim.observed_attrs["has_poison"] is False
        assert "POISON_CCY" not in victim.observed_attrs["currencies"]
        assert "CORRUPTED_HASH" not in victim.observed_attrs["calendar_hash"].values()
        np.testing.assert_array_equal(victim.observed_close, ref_inspector.observed_close)
        _assert_panels_equal(batch_res.results[1], ref_out)
        _assert_panels_equal(batch_res.by_name["victim"], ref_out)


@pytest.mark.parametrize(
    "data_frequency,output_frequency,pool_mode,batch_size,use_unfiltered",
    [
        ("1d", "1d", "factor", 4, False),
        ("1d", "1d", "factor", 2, False),
        ("1d", "1d", "raw", 4, False),
        ("1d", "1d", "both", 2, False),
        ("1d", "1d", "factor", 4, True),
        ("5min", "1d", "factor", 4, False),
        ("5min", "1d", "raw", 2, False),
        ("5min", "5min", "raw", 2, False),
    ],
)
def test_nere3561_c5c_batch_shared_matches_single_factor_oracle(
    _cn_eq_batch_shared_db: tuple[Path, list[str]],
    monkeypatch: pytest.MonkeyPatch,
    data_frequency: str,
    output_frequency: str,
    pool_mode: str,
    batch_size: int,
    use_unfiltered: bool,
) -> None:
    """C5-c (I1/I4/I5): K=4 batch materialization reads bar_feed once/batch and matches solo runs bit-for-bit."""
    from slots.cn_equity_bars import build_cn_equity_bars
    from utils.factor_core.batch_shared_bar_context import batch_materialize_bar_factors

    db_path, days = _cn_eq_batch_shared_db
    # Construct dynamic pool with exit + halt re-entry + recovery (I4):
    # 000002.XSHE drops out at days[3..5], re-enters halted at days[6..7], recovers observed on days[-1].
    insts = ["000001.XSHE", "000002.XSHE", "600000.XSHG"]
    pools = {
        days[0]: ["000001.XSHE", "000002.XSHE", "600000.XSHG"],
        days[3]: ["000001.XSHE", "600000.XSHG"],
        days[6]: ["000001.XSHE", "000002.XSHE", "600000.XSHG"],
    }
    use_days = (days[0], days[-1])
    specs = [(2, 1.0), (3, -0.5), (4, 2.0), (5, 0.25)]

    with duckdb.connect(str(db_path), read_only=True) as conn:
        slot = build_cn_equity_bars(conn, frequency=data_frequency)

        def _make_factors(prefix: str) -> list[FactorBase]:
            out = []
            for idx, (win, wt) in enumerate(specs):
                f = _SharedBarRatioFactor(
                    None, f"{prefix}_{idx}", use_days[0], use_days[1],
                    stock_pool=insts,
                    use_dynamic_pool=True,
                    dynamic_pool_mode=pool_mode,
                    stock_pools_by_period=pools,
                    slot=slot,
                    data_frequency=data_frequency,
                    output_frequency=output_frequency,
                    analysis_mode="cross_sectional",
                    window=win,
                    weight=wt,
                )
                out.append(_unlock_one_pass_for_test(f))
            return out

        run_fn = (lambda f: f.get_factor_values_unfiltered()) if use_unfiltered else (lambda f: f.get_factor_values())
        solo_factors = _make_factors("solo")
        solo_outputs = [run_fn(f) for f in solo_factors]

        feed_calls = 0
        orig_read = slot.bar_feed.read_signal_bars

        def _counting_read(*args, **kwargs):
            nonlocal feed_calls
            feed_calls += 1
            return orig_read(*args, **kwargs)

        monkeypatch.setattr(slot.bar_feed, "read_signal_bars", _counting_read)
        batch_factors = _make_factors("batch")
        batch_res = batch_materialize_bar_factors(
            batch_factors,
            batch_size=batch_size,
            materialize_fn=(lambda f: f.get_factor_values_unfiltered()) if use_unfiltered else None,
        )

        expected_batches = (len(specs) + batch_size - 1) // batch_size
        assert all(f.last_slot_execution_mode == "vectorized" for f in batch_factors)
        assert batch_res.batches == expected_batches
        assert feed_calls == expected_batches
        assert batch_res.stats["misses"] == expected_batches
        assert batch_res.stats["hits"] == len(specs) - expected_batches
        assert batch_res.stats["bypasses"] == 0
        assert batch_res.stats["entries"] == 0
        assert len(batch_res.results) == len(specs)

        for idx, (actual, expected) in enumerate(zip(batch_res.results, solo_outputs, strict=True)):
            pd.testing.assert_frame_equal(actual, expected, check_exact=True)
            np.testing.assert_array_equal(actual.isna().to_numpy(), expected.isna().to_numpy())
            pd.testing.assert_frame_equal(batch_res.by_name[f"batch_{idx}"], expected, check_exact=True)
        if data_frequency == "5min":
            inst = "000002.XSHE"
            factor = batch_factors[0]
            assert inst not in factor.get_stock_pool_for_date(days[4])
            assert inst in factor.get_stock_pool_for_date(days[6])
            grid = solo_factors[0].market_bar_grid
            assert grid.loc[grid.instrument_id.eq(inst) & grid.session_id.eq(days[-1]), "observed"].any()
            assert factor.market_bar_grid is None


def test_nere3561_c5d_fail_closed_isolation_across_keys_revisions_and_probes(
    _cn_eq_batch_shared_db: tuple[Path, list[str]],
    tmp_path: Path,
) -> None:
    """C5-d: Cross-frequency/pool/as_of/adjust_signal/revision/execution/probe/unrevisioned have 0 false hits."""
    import shutil
    from slots.cn_equity_bars import build_cn_equity_bars
    from utils.data_revision import advance_revision
    from utils.factor_core import bar_bridge
    from utils.factor_core.batch_shared_bar_context import BatchSharedBarContext
    from utils.factor_core.slot_execution_mode import _causal_probe_context

    db_path, days = _cn_eq_batch_shared_db
    # Clone DB to a writable path so we can mutate data & advance_revision mid-context.
    mut_db = tmp_path / "mut.duckdb"
    shutil.copy2(db_path, mut_db)
    inst_ab = ["000001.XSHE", "000002.XSHE"]
    inst_ac = ["000001.XSHE", "600000.XSHG"]

    with duckdb.connect(str(mut_db)) as conn:
        slot_1d = build_cn_equity_bars(conn, frequency="1d")
        slot_5m = build_cn_equity_bars(conn, frequency="5min")

        f_1d_ab = _SharedBarRatioFactor(
            None, "f1d_ab", days[0], days[4], stock_pool=inst_ab,
            slot=slot_1d, data_frequency="1d", analysis_mode="cross_sectional",
        )
        f_1d_ac = _SharedBarRatioFactor(
            None, "f1d_ac", days[0], days[4], stock_pool=inst_ac,
            slot=slot_1d, data_frequency="1d", analysis_mode="cross_sectional",
        )
        f_5m_ab = _SharedBarRatioFactor(
            None, "f5m_ab", days[0], days[1], stock_pool=inst_ab,
            slot=slot_5m, data_frequency="5min", analysis_mode="cross_sectional",
        )
        f_aux = _SharedBarRatioFactor(
            None, "f_aux", days[0], days[4], stock_pool=inst_ab,
            slot=slot_1d, data_frequency="1d", analysis_mode="cross_sectional",
        )
        f_aux.AUX_FEATURES = ("equity_valuation_1d.pe_ratio",)

        clk_1d_ab = f_1d_ab._slot_clock()
        clk_1d_ac = f_1d_ac._slot_clock()
        clk_5m_ab = f_5m_ab._slot_clock()
        as_of_end = clk_1d_ab["signal_available_at"].max()
        as_of_mid = clk_1d_ab["signal_available_at"].iloc[1]

        with BatchSharedBarContext(batch_size=10, max_entries=8) as ctx:
            _, g_base, _ = bar_bridge._read_slot_bars(f_1d_ab, expected=clk_1d_ab, as_of=as_of_end, adjust_signal=True)
            assert ctx.misses == 1 and ctx.hits == 0

            # 1) Different frequency -> miss (no false hit).
            _, g_5m, _ = bar_bridge._read_slot_bars(f_5m_ab, expected=clk_5m_ab, as_of=clk_5m_ab["signal_available_at"].max())
            assert ctx.misses == 2 and ctx.hits == 0 and len(g_5m) > len(g_base)

            # 2) Different stock pool / expected grid -> miss.
            _, g_ac, _ = bar_bridge._read_slot_bars(f_1d_ac, expected=clk_1d_ac, as_of=as_of_end)
            assert ctx.misses == 3 and ctx.hits == 0 and set(g_ac["instrument_id"].unique()) == set(inst_ac)

            # 3) Different as_of -> miss.
            bar_bridge._read_slot_bars(f_1d_ab, expected=clk_1d_ab, as_of=as_of_mid, adjust_signal=True)
            assert ctx.misses == 4 and ctx.hits == 0

            # 4) Different adjust_signal -> miss.
            bar_bridge._read_slot_bars(f_1d_ab, expected=clk_1d_ab, as_of=as_of_end, adjust_signal=False)
            assert ctx.misses == 5 and ctx.hits == 0

            # 5) execution=True -> 100% bypass.
            byp_before = ctx.bypasses
            bar_bridge._read_slot_bars(f_1d_ab, execution=True, expected=clk_1d_ab)
            assert ctx.bypasses == byp_before + 1 and ctx.hits == 0

            # 6) Inside _causal_probe_context -> 100% bypass.
            with _causal_probe_context(f_1d_ab):
                bar_bridge._read_slot_bars(f_1d_ab, expected=clk_1d_ab, as_of=as_of_end, adjust_signal=True)
            assert ctx.bypasses == byp_before + 2 and ctx.hits == 0

            # 7) Active _prefetched_slot_bar_reader -> 100% bypass.
            prefetched_called = 0

            def _fake_prefetched(self_f, *, execution=False, expected=None, as_of=None):
                nonlocal prefetched_called
                prefetched_called += 1
                return bar_bridge._read_slot_bars_uncached(self_f, execution=execution, expected=expected, as_of=as_of)

            with bar_bridge._using_prefetched_bars(f_1d_ab, _fake_prefetched):
                bar_bridge._read_slot_bars(f_1d_ab, expected=clk_1d_ab, as_of=as_of_end)
            assert prefetched_called == 1 and ctx.bypasses == byp_before + 3 and ctx.hits == 0

            # 8) Non-pure-Bar AUX_FEATURES -> 100% bypass.
            bar_bridge._read_slot_bars(f_aux, expected=clk_1d_ab, as_of=as_of_end, adjust_signal=True)
            assert ctx.bypasses == byp_before + 4 and ctx.hits == 0

            # 9) Mutate DB + advance_revision -> new key (miss, returns updated close).
            conn.execute("UPDATE main.market_bars_1d SET close = close + 5.0 WHERE instrument_id = '000001.XSHE'")
            advance_revision(conn)
            _, g_rev2, _ = bar_bridge._read_slot_bars(f_1d_ab, expected=clk_1d_ab, as_of=as_of_end, adjust_signal=True)
            assert ctx.misses == 6 and ctx.hits == 0
            assert not np.allclose(
                g_rev2.loc[g_rev2["instrument_id"] == "000001.XSHE", "close"].to_numpy(),
                g_base.loc[g_base["instrument_id"] == "000001.XSHE", "close"].to_numpy(),
                equal_nan=True,
            )

            # 10) Unverifiable revision (drop meta.cache_revision) -> 100% fail-closed bypass.
            conn.execute("DROP TABLE meta.cache_revision")
            bar_bridge._read_slot_bars(f_1d_ab, expected=clk_1d_ab, as_of=as_of_end, adjust_signal=True)
            assert ctx.bypasses == byp_before + 5 and ctx.hits == 0

        assert ctx.entries == 0


def test_nere3561_lru_eviction_validation_exception_cleanup_and_mixed_batch_order(
    _cn_eq_batch_shared_db: tuple[Path, list[str]],
) -> None:
    """Verify bounded max_entries LRU eviction, arg validation, exception cleanup, and multi-group ordering."""
    from slots.cn_equity_bars import build_cn_equity_bars
    from utils.factor_core import bar_bridge
    from utils.factor_core.batch_shared_bar_context import (
        BatchSharedBarContext,
        batch_materialize_bar_factors,
        get_active_batch_shared_bar_context,
    )

    for bad_val in (0, -3, True, False, 1.5, "10"):
        with pytest.raises(ValueError):
            BatchSharedBarContext(batch_size=bad_val)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            BatchSharedBarContext(max_entries=bad_val)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            batch_materialize_bar_factors([], batch_size=bad_val)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        batch_materialize_bar_factors([], materialize_fn="not-callable")  # type: ignore[arg-type]

    empty_res = batch_materialize_bar_factors([])
    assert empty_res.results == [] and empty_res.by_name == {} and empty_res.batches == 0

    db_path, days = _cn_eq_batch_shared_db
    with duckdb.connect(str(db_path), read_only=True) as conn:
        slot_1d = build_cn_equity_bars(conn, frequency="1d")
        slot_5m = build_cn_equity_bars(conn, frequency="5min")
        f_a = _unlock_one_pass_for_test(_SharedBarRatioFactor(
            None, "g_1d_a", days[0], days[3], stock_pool=["000001.XSHE"],
            slot=slot_1d, data_frequency="1d", analysis_mode="cross_sectional", window=2,
        ))
        f_b = _unlock_one_pass_for_test(_SharedBarRatioFactor(
            None, "g_1d_b", days[0], days[3], stock_pool=["000002.XSHE"],
            slot=slot_1d, data_frequency="1d", analysis_mode="cross_sectional", window=2,
        ))
        f_c = _unlock_one_pass_for_test(_SharedBarRatioFactor(
            None, "g_1d_c", days[0], days[3], stock_pool=["600000.XSHG"],
            slot=slot_1d, data_frequency="1d", analysis_mode="cross_sectional", window=2,
        ))

        # Bounded max_entries=2 LRU eviction + exception cleanup.
        ctx = BatchSharedBarContext(batch_size=4, max_entries=2)
        with pytest.raises(RuntimeError, match="boom"):
            with ctx:
                assert get_active_batch_shared_bar_context() is ctx
                bar_bridge._read_slot_bars(f_a, expected=f_a._slot_clock())
                bar_bridge._read_slot_bars(f_b, expected=f_b._slot_clock())
                assert ctx.entries == 2 and ctx.evictions == 0
                # Touch f_a so f_b becomes LRU, then load f_c -> evicts f_b.
                bar_bridge._read_slot_bars(f_a, expected=f_a._slot_clock())
                bar_bridge._read_slot_bars(f_c, expected=f_c._slot_clock())
                assert ctx.entries == 2 and ctx.evictions == 1 and ctx.hits == 1
                raise RuntimeError("boom")
        assert get_active_batch_shared_bar_context() is None
        assert ctx.entries == 0

        # Interleaved multi-frequency factors: grouped into 2 batches, results returned in exact input order.
        f1 = _unlock_one_pass_for_test(_SharedBarRatioFactor(
            None, "mix_1d_1", days[0], days[4], stock_pool=["000001.XSHE", "600000.XSHG"],
            slot=slot_1d, data_frequency="1d", analysis_mode="cross_sectional", window=2,
        ))
        f2 = _unlock_one_pass_for_test(_SharedBarRatioFactor(
            None, "mix_5m_1", days[0], days[2], stock_pool=["000001.XSHE", "600000.XSHG"],
            slot=slot_5m, data_frequency="5min", output_frequency="1d", analysis_mode="cross_sectional", window=3,
        ))
        f3 = _unlock_one_pass_for_test(_SharedBarRatioFactor(
            None, "mix_1d_2", days[0], days[4], stock_pool=["600000.XSHG", "000001.XSHE"],
            slot=slot_1d, data_frequency="1d", analysis_mode="cross_sectional", window=4,
        ))
        f4 = _unlock_one_pass_for_test(_SharedBarRatioFactor(
            None, "mix_5m_2", days[0], days[2], stock_pool=["000001.XSHE", "600000.XSHG"],
            slot=slot_5m, data_frequency="5min", output_frequency="1d", analysis_mode="cross_sectional", window=5,
        ))
        mixed = batch_materialize_bar_factors([f1, f2, f3, f4], batch_size=10)
        assert mixed.batches == 2
        assert mixed.stats["misses"] == 2
        assert mixed.stats["hits"] == 2
        assert mixed.stats["entries"] == 0
        assert list(mixed.by_name.keys()) == ["mix_1d_1", "mix_5m_1", "mix_1d_2", "mix_5m_2"]
        for got, fac in zip(mixed.results, [f1, f2, f3, f4]):
            pd.testing.assert_frame_equal(got, fac.get_factor_values(), check_exact=True)


@pytest.mark.parametrize("fingerprint", [None, "fp-v1"])
def test_nere3561_p0_1_shared_key_distinguishes_actual_bar_sources(tmp_path: Path, fingerprint: str | None) -> None:
    """P0-1 (C5-d): Actual BarFeed/Universe source identity and revision cannot be spoofed by factor.db_connection."""
    from utils.data_revision import advance_revision
    from utils.factor_core.bar_bridge import _read_slot_bars
    from utils.factor_core.batch_shared_bar_context import BatchSharedBarContext

    kwargs = dict(slot_config_hash=None, slot_data_fingerprint=fingerprint)
    a = _build_minute_declarative_slot(tmp_path, **kwargs)
    b = _build_minute_declarative_slot(
        tmp_path, mutate_future_after=pd.Timestamp("2026-01-05T00:00Z"), **kwargs,
    )
    with duckdb.connect() as conn:
        advance_revision(conn)
        fa, fb = [
            _SharedBarRatioFactor(
                conn, name, "2026-01-05", "2026-01-06", stock_pool=["BTC-USD"],
                slot=slot, data_frequency="5min", analysis_mode="cross_sectional",
            )
            for name, slot in (("a", a), ("b", b))
        ]
        clock = fa._slot_clock()
        args = dict(expected=clock, as_of=clock.signal_available_at.max())
        oracle = _read_slot_bars(fb, **args)[1]
        with BatchSharedBarContext() as ctx:
            _read_slot_bars(fa, **args)
            actual = _read_slot_bars(fb, **args)[1]
            pd.testing.assert_series_equal(actual.close, oracle.close, check_exact=True)
            assert ctx.hits == 0
            if fingerprint is None:
                assert ctx.bypasses == 2 and ctx.misses == 0
            else:
                assert ctx.misses == 2


@pytest.mark.parametrize("tz_kind", ["shanghai", "naive"])
def test_nere3561_p1_1_shared_hit_preserves_cutoff_validation(tmp_path: Path, tz_kind: str) -> None:
    """P1-1 (C5-d): Non-UTC or naive as_of bypasses cache so source-side UTC validation still runs."""
    from utils.factor_core.bar_bridge import _read_slot_bars
    from utils.factor_core.batch_shared_bar_context import BatchSharedBarContext

    factor = _SharedBarRatioFactor(
        None, "cutoff", "2026-01-05", "2026-01-06", stock_pool=["BTC-USD"],
        slot=_build_minute_declarative_slot(tmp_path), data_frequency="5min",
        analysis_mode="cross_sectional",
    )
    clock = factor._slot_clock()
    utc = clock.signal_available_at.max()
    invalid = utc.tz_convert("Asia/Shanghai") if tz_kind == "shanghai" else utc.tz_localize(None)
    with pytest.raises(ValueError, match="timezone-aware UTC"):
        _read_slot_bars(factor, expected=clock, as_of=invalid)
    with BatchSharedBarContext() as ctx:
        _read_slot_bars(factor, expected=clock, as_of=utc)
        assert ctx.misses == 1
        with pytest.raises(ValueError, match="timezone-aware UTC"):
            _read_slot_bars(factor, expected=clock, as_of=invalid)
        assert ctx.hits == 0 and ctx.bypasses == 1


def test_nere3561_p1_2_batch_releases_previous_bar_backing(_cn_eq_batch_shared_db: tuple[Path, list[str]]) -> None:
    """P1-2 (C5-c): Batch scheduler releases per-factor shared bar references before next batch and on return."""
    import weakref
    from slots.cn_equity_bars import build_cn_equity_bars
    from utils.factor_core.batch_shared_bar_context import batch_materialize_bar_factors

    path, days = _cn_eq_batch_shared_db
    with duckdb.connect(str(path), read_only=True) as conn:
        slot = build_cn_equity_bars(conn, frequency="5min")
        factors = [
            _unlock_one_pass_for_test(_SharedBarRatioFactor(
                None, name, days[0], days[-1], stock_pool=["000001.XSHE", "000002.XSHE"],
                slot=slot, data_frequency="5min", analysis_mode="cross_sectional",
            ))
            for name in ("first", "second")
        ]
        refs: list[weakref.ReferenceType[np.ndarray]] = []

        def materialize(factor: FactorBase) -> pd.DataFrame:
            assert all(ref() is None for ref in refs)
            output = factor.get_factor_values()
            refs.append(weakref.ref(factor.market_bar_grid.close.to_numpy(copy=False).base))
            return output

        batch_materialize_bar_factors(factors, batch_size=1, materialize_fn=materialize)
        assert len(refs) == 2
        assert all(ref() is None for ref in refs)


def test_nere3561_p1_3_child_task_cannot_use_exited_batch_and_restores_outer() -> None:
    """P1-3: Child asyncio tasks never see exited batch contexts and restore still-active outer scopes."""
    import asyncio
    from utils.factor_core.batch_shared_bar_context import (
        BatchSharedBarContext,
        get_active_batch_shared_bar_context,
    )

    async def lookup() -> BatchSharedBarContext | None:
        return get_active_batch_shared_bar_context()

    async def scenario() -> None:
        with BatchSharedBarContext():
            pending_single = asyncio.create_task(lookup())
        assert await pending_single is None

        with BatchSharedBarContext() as outer:
            with BatchSharedBarContext():
                pending_nested = asyncio.create_task(lookup())
            assert await pending_nested is outer
            pending_outer = asyncio.create_task(lookup())
        assert await pending_outer is None

    asyncio.run(scenario())


def test_nere3561_p1_4_batch_i1_prefix_invariance_under_future_shock(
    _cn_eq_batch_shared_db: tuple[Path, list[str]],
    tmp_path: Path,
) -> None:
    """P1-4 (I1): Batch shared materialization preserves exact prefix values under future market shock."""
    import shutil
    from slots.cn_equity_bars import build_cn_equity_bars
    from utils.data_revision import advance_revision
    from utils.factor_core.batch_shared_bar_context import batch_materialize_bar_factors

    base_db, days = _cn_eq_batch_shared_db
    shocked_db = tmp_path / "shocked.duckdb"
    shutil.copy2(base_db, shocked_db)
    cutoff_day = days[4]
    shock_cutoff_utc = pd.Timestamp(cutoff_day, tz="Asia/Shanghai").tz_convert("UTC") + pd.Timedelta(hours=16)
    with duckdb.connect(str(shocked_db)) as wconn:
        wconn.execute(
            "UPDATE main.market_bars_1d SET open=open+1e6, high=high+1e6, low=low+1e6, close=close+1e6 WHERE timestamp_utc > ?",
            [shock_cutoff_utc.to_pydatetime()],
        )
        advance_revision(wconn)

    insts = ["000001.XSHE", "000002.XSHE", "600000.XSHG"]
    with duckdb.connect(str(base_db), read_only=True) as c_base, duckdb.connect(str(shocked_db), read_only=True) as c_shock:
        s_base = build_cn_equity_bars(c_base, frequency="1d")
        s_shock = build_cn_equity_bars(c_shock, frequency="1d")

        def _run(slot, end_day: str):
            facs = [
                _unlock_one_pass_for_test(_SharedBarRatioFactor(
                    None, f"i1_{w}", days[0], end_day, stock_pool=insts,
                    slot=slot, data_frequency="1d", analysis_mode="cross_sectional", window=w,
                ))
                for w in (2, 3, 4)
            ]
            return batch_materialize_bar_factors(facs, batch_size=3)

        base_trunc = _run(s_base, cutoff_day)
        shock_full = _run(s_shock, days[-1])
        assert base_trunc.stats["hits"] == 2 and shock_full.stats["hits"] == 2
        for trunc_df, full_df in zip(base_trunc.results, shock_full.results, strict=True):
            prefix_df = full_df.loc[full_df.index <= trunc_df.index.max()]
            pd.testing.assert_frame_equal(prefix_df, trunc_df, check_exact=True)


@pytest.mark.parametrize("abort", [False, True])
def test_nere3561_p1_5_batch_preserves_existing_grid(
    _cn_eq_batch_shared_db: tuple[Path, list[str]],
    abort: bool,
) -> None:
    """P1-5: Batch-end cleanup releases only frames created by this batch, preserving pre-existing grids."""
    from slots.cn_equity_bars import build_cn_equity_bars
    from utils.factor_core.batch_shared_bar_context import batch_materialize_bar_factors

    path, days = _cn_eq_batch_shared_db
    with duckdb.connect(str(path), read_only=True) as conn:
        slot = build_cn_equity_bars(conn, frequency="1d")
        first, second = [
            _unlock_one_pass_for_test(_SharedBarRatioFactor(
                None, name, days[0], days[-1], stock_pool=["000001.XSHE"],
                slot=slot, data_frequency="1d", analysis_mode="cross_sectional",
            ))
            for name in ("first", "second")
        ]
        values = second.get_factor_values()
        original_grid = second.market_bar_grid
        assert original_grid is not None
        if abort:
            def fail(factor: FactorBase) -> pd.DataFrame:
                assert factor is first
                raise RuntimeError("abort")
            with pytest.raises(RuntimeError, match="abort"):
                batch_materialize_bar_factors([first, second], batch_size=2, materialize_fn=fail)
        else:
            batch_materialize_bar_factors([second], materialize_fn=lambda _: values)
        assert second.market_bar_grid is original_grid


# ---------------------------------------------------------------------------
# NERE-3566: BatchSharedBarContext 5min->1d two-stage chunk-outer sharing
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def _cn_eq_batch_shared_slot_5m(_cn_eq_batch_shared_db: tuple[Path, list[str]]):
    """Module-scoped read-only 5min cn_equity_bars Slot to avoid repeated DB/calendar setup."""
    from slots.cn_equity_bars import build_cn_equity_bars

    db_path, days = _cn_eq_batch_shared_db
    with duckdb.connect(str(db_path), read_only=True) as conn:
        yield build_cn_equity_bars(conn, frequency="5min"), days


def _unlock_intraday_streaming_for_test(factor: FactorBase, mode: str = "two_stage") -> FactorBase:
    """Attach verified scope-bound intraday streaming credentials for fast batch tests."""
    from utils.factor_core.intraday_streaming import build_intraday_streaming_proof

    _unlock_one_pass_for_test(factor)
    factor._causal_gate_intraday_streaming = build_intraday_streaming_proof(factor, mode)
    return factor


class _SharedTwoStage5MinFactor(FactorBase):
    """Scale-invariant 5min->1d two-stage factor for NERE-3566 C5-stream tests."""

    CAUSAL_VECTORIZED = True

    def __init__(
        self,
        *args,
        chunk_sessions: int = 2,
        window_days: int = 2,
        weight: float = 1.0,
        **kwargs,
    ):
        self.chunk_sessions = chunk_sessions
        self.window_days = window_days
        self.weight = weight
        super().__init__(*args, **kwargs)

    def _get_cache_inputs(self) -> dict[str, object]:
        return {"chunk_sessions": self.chunk_sessions, "window_days": self.window_days, "weight": self.weight}

    def reduce_intraday_session(self, bar_chunk: pd.DataFrame) -> pd.DataFrame:
        obs = bar_chunk.loc[bar_chunk["observed"]]
        if obs.empty:
            return pd.DataFrame({
                "session_id": pd.Series(dtype=str),
                "instrument_id": pd.Series(dtype=str),
                "intra_ret": pd.Series(dtype=float),
            })
        grp = obs.groupby(["session_id", "instrument_id"], sort=False)
        stat = (grp["close"].last() / grp["open"].first() - 1.0).rename("intra_ret").reset_index()
        return stat

    def calculate_daily_from_reduced(self, daily_panel: pd.DataFrame) -> pd.DataFrame:
        ordered = daily_panel.sort_values(["instrument_id", "timestamp_utc"], kind="mergesort")
        rolled = ordered.groupby("instrument_id", sort=False)["intra_ret"].transform(
            lambda s: s.rolling(self.window_days, min_periods=1).sum()
        )
        return ordered[["timestamp_utc", "instrument_id"]].assign(factor_value=rolled.to_numpy() * self.weight)


class _SharedOverlap5MinFactor(FactorBase):
    """Overlap-window 5min->1d factor without two-stage protocol for C5-stream-3 fallback tests."""

    CAUSAL_VECTORIZED = True
    WARMUP_SESSIONS = 2

    def __init__(self, *args, chunk_sessions: int = 2, **kwargs):
        self.chunk_sessions = chunk_sessions
        super().__init__(*args, **kwargs)

    def _get_cache_inputs(self) -> dict[str, object]:
        return {"chunk_sessions": self.chunk_sessions, "kind": "overlap"}

    def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
        ordered = data.sort_values(["instrument_id", "timestamp_utc"], kind="mergesort")
        ret = ordered.groupby("instrument_id", sort=False)["close"].transform(lambda s: s / s.rolling(6, min_periods=1).mean() - 1.0)
        return ordered[["timestamp_utc", "instrument_id"]].assign(factor_value=ret.to_numpy())


def _assert_panels_and_fingerprint_equal(actual: pd.DataFrame, expected: pd.DataFrame) -> None:
    pd.testing.assert_frame_equal(actual, expected, check_exact=True)
    np.testing.assert_array_equal(actual.isna().to_numpy(), expected.isna().to_numpy())
    valid = actual.notna()
    if valid.any().any():
        assert float((actual[valid] - expected[valid]).abs().max().max()) == 0.0
    assert actual.attrs.get("factor_input_fingerprint") == expected.attrs.get("factor_input_fingerprint")


def test_nere3566_c5_stream_1_multi_chunk_high_hit_zero_eviction_and_parity(
    _cn_eq_batch_shared_slot_5m,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C5-stream-1 (I1/I5/C5): 7 sessions / chunk_sessions=2 (4 chunks > max_entries=2) hits (K-1)*4 with 0 evictions."""
    from utils.factor_core.batch_shared_bar_context import batch_materialize_bar_factors

    slot, days = _cn_eq_batch_shared_slot_5m
    win_start, win_end = days[0], days[6]  # 7 trading sessions -> 4 chunks of 2 sessions
    insts = ["000001.XSHE", "000002.XSHE"]
    specs = [(2, 1.0), (3, -0.5), (4, 2.0)]

    def _forbid_eager_clock(*_a, **_kw):
        raise AssertionError("eager _slot_clock must not be called in two-stage batch outer loop")

    def _make_batch(prefix: str) -> list[FactorBase]:
        out = []
        for idx, (win, wt) in enumerate(specs):
            f = _SharedTwoStage5MinFactor(
                None, f"{prefix}_{idx}", win_start, win_end,
                stock_pool=insts, slot=slot,
                data_frequency="5min", output_frequency="1d", analysis_mode="cross_sectional",
                chunk_sessions=2, window_days=win, weight=wt,
            )
            _unlock_intraday_streaming_for_test(f, "two_stage")
            monkeypatch.setattr(f, "_slot_clock", _forbid_eager_clock)
            out.append(f)
        return out

    solo_factors = _make_batch("solo_ts")
    solo_outputs = [f.get_factor_values() for f in solo_factors]

    feed_calls = 0
    orig_read = slot.bar_feed.read_signal_bars

    def _counting_read(*args, **kwargs):
        nonlocal feed_calls
        feed_calls += 1
        return orig_read(*args, **kwargs)

    monkeypatch.setattr(slot.bar_feed, "read_signal_bars", _counting_read)
    batch_factors = _make_batch("batch_ts")
    res = batch_materialize_bar_factors(batch_factors, batch_size=10)

    assert res.batches == 1
    assert feed_calls == 4
    assert res.stats["misses"] == 4
    assert res.stats["hits"] == 8
    assert res.stats["evictions"] == 0
    assert res.stats["bypasses"] == 0
    assert res.stats["entries"] == 0
    for idx, (fac, got, exp) in enumerate(zip(batch_factors, res.results, solo_outputs, strict=True)):
        assert fac.last_slot_execution_mode == "vectorized"
        assert fac.last_performance_metrics["intraday_streaming_mode"] == "two_stage"
        assert fac.last_performance_metrics["chunk_count"] == 4
        assert fac.market_bar_grid is None
        _assert_panels_and_fingerprint_equal(got, exp)
        _assert_panels_and_fingerprint_equal(res.by_name[f"batch_ts_{idx}"], exp)


@pytest.mark.parametrize("case", ["inplace_write_raises", "col_replace_and_attrs_poison", "mixed_dynamic_pool_modes"])
def test_nere3566_c5_stream_2_readonly_isolation_and_dynamic_pool_modes(
    _cn_eq_batch_shared_slot_5m,
    case: str,
) -> None:
    """C5-stream-2 (I4/C5): chunk-outer sharing enforces read-only backing arrays, shallow-shell isolation, and per-factor pool modes."""
    from utils.factor_core.batch_shared_bar_context import (
        batch_materialize_bar_factors,
        get_active_batch_shared_bar_context,
    )

    slot, days = _cn_eq_batch_shared_slot_5m
    win_start, win_end = days[0], days[6]
    insts = ["000001.XSHE", "000002.XSHE", "600000.XSHG"]
    common = dict(
        stock_pool=insts, slot=slot,
        data_frequency="5min", output_frequency="1d", analysis_mode="cross_sectional",
        chunk_sessions=2, window_days=2,
    )

    if case == "inplace_write_raises":
        class _InplaceWriter(_SharedTwoStage5MinFactor):
            def reduce_intraday_session(self, bar_chunk: pd.DataFrame) -> pd.DataFrame:
                bar_chunk["close"].to_numpy()[0] = 999.0
                return super().reduce_intraday_session(bar_chunk)

        bad = _unlock_intraday_streaming_for_test(_InplaceWriter(None, "bad_ro", win_start, win_end, **common))
        peer = _unlock_intraday_streaming_for_test(_SharedTwoStage5MinFactor(None, "peer_ro", win_start, win_end, **common))
        with pytest.raises(ValueError, match="read-only"):
            batch_materialize_bar_factors([bad, peer], batch_size=10)
        assert get_active_batch_shared_bar_context() is None
        assert getattr(bad, "market_bar_grid", None) is None
        assert getattr(peer, "market_bar_grid", None) is None
        return

    if case == "col_replace_and_attrs_poison":
        class _ShellMutator(_SharedTwoStage5MinFactor):
            def reduce_intraday_session(self, bar_chunk: pd.DataFrame) -> pd.DataFrame:
                out = super().reduce_intraday_session(bar_chunk)
                bar_chunk["close"] = 99.0
                bar_chunk["injected"] = 1.0
                bar_chunk.attrs["poison"] = 1
                if isinstance(bar_chunk.attrs.get("calendar_hash"), dict) and bar_chunk.attrs["calendar_hash"]:
                    first_k = next(iter(bar_chunk.attrs["calendar_hash"]))
                    bar_chunk.attrs["calendar_hash"][first_k] = "POISONED"
                return out

        class _ShellInspector(_SharedTwoStage5MinFactor):
            def __init__(self, *args, **kwargs):
                self.seen_poison: list[bool] = []
                self.seen_injected: list[bool] = []
                self.seen_close_sums: list[float] = []
                self.seen_cal_hashes: list[dict[str, str]] = []
                super().__init__(*args, **kwargs)

            def reduce_intraday_session(self, bar_chunk: pd.DataFrame) -> pd.DataFrame:
                self.seen_poison.append("poison" in bar_chunk.attrs)
                self.seen_injected.append("injected" in bar_chunk.columns)
                self.seen_close_sums.append(float(bar_chunk["close"].sum(skipna=True)))
                self.seen_cal_hashes.append(dict(bar_chunk.attrs.get("calendar_hash", {})))
                return super().reduce_intraday_session(bar_chunk)

        ref = _unlock_intraday_streaming_for_test(_ShellInspector(None, "ref_insp", win_start, win_end, **common))
        ref_out = ref.get_factor_values()

        attacker = _unlock_intraday_streaming_for_test(_ShellMutator(None, "attacker", win_start, win_end, **common))
        victim = _unlock_intraday_streaming_for_test(_ShellInspector(None, "victim", win_start, win_end, **common))
        res = batch_materialize_bar_factors([attacker, victim], batch_size=10)

        assert res.stats["misses"] == 4 and res.stats["hits"] == 4 and res.stats["evictions"] == 0
        assert len(victim.seen_poison) == 7
        assert not any(victim.seen_poison)
        assert not any(victim.seen_injected)
        assert victim.seen_close_sums == ref.seen_close_sums
        assert victim.seen_cal_hashes == ref.seen_cal_hashes
        _assert_panels_and_fingerprint_equal(res.results[1], ref_out)
        return

    # case == "mixed_dynamic_pool_modes": exit at days[2..3], re-entry at days[4..6]
    pools = {
        days[0]: ["000001.XSHE", "000002.XSHE", "600000.XSHG"],
        days[2]: ["000001.XSHE", "600000.XSHG"],
        days[4]: ["000001.XSHE", "000002.XSHE", "600000.XSHG"],
    }
    dp_common = dict(**common, use_dynamic_pool=True, stock_pools_by_period=pools)
    dp_common["window_days"] = 3

    writeable_by_mode: dict[str, list[bool]] = {"factor": [], "raw": []}

    class _WriteableProbeFactor(_SharedTwoStage5MinFactor):
        def _get_cache_inputs(self) -> dict[str, object]:
            return super()._get_cache_inputs()

        def reduce_intraday_session(self, bar_chunk: pd.DataFrame) -> pd.DataFrame:
            writeable_by_mode[self.dynamic_pool_mode].append(bool(bar_chunk["close"].to_numpy(copy=False).flags.writeable))
            return super().reduce_intraday_session(bar_chunk)

    solo_factor = _unlock_intraday_streaming_for_test(
        _SharedTwoStage5MinFactor(None, "solo_dp_factor", win_start, win_end, dynamic_pool_mode="factor", **dp_common)
    )
    solo_raw = _unlock_intraday_streaming_for_test(
        _SharedTwoStage5MinFactor(None, "solo_dp_raw", win_start, win_end, dynamic_pool_mode="raw", **dp_common)
    )
    exp_factor = solo_factor.get_factor_values()
    exp_raw = solo_raw.get_factor_values()
    reentry_idx = exp_factor.index[exp_factor.index.strftime("%Y-%m-%d") == days[4]]
    assert len(reentry_idx) == 1
    assert not np.isclose(exp_factor.loc[reentry_idx[0], "000002.XSHE"], exp_raw.loc[reentry_idx[0], "000002.XSHE"], equal_nan=True)

    batch_factor = _unlock_intraday_streaming_for_test(
        _WriteableProbeFactor(None, "batch_dp_factor", win_start, win_end, dynamic_pool_mode="factor", **dp_common)
    )
    batch_raw = _unlock_intraday_streaming_for_test(
        _WriteableProbeFactor(None, "batch_dp_raw", win_start, win_end, dynamic_pool_mode="raw", **dp_common)
    )
    res = batch_materialize_bar_factors([batch_factor, batch_raw], batch_size=10)
    assert res.stats["misses"] == 4 and res.stats["hits"] == 4 and res.stats["evictions"] == 0 and res.stats["bypasses"] == 0
    assert writeable_by_mode["factor"] == [False] * 7
    assert writeable_by_mode["raw"] == [False] * 7
    _assert_panels_and_fingerprint_equal(res.results[0], exp_factor)
    _assert_panels_and_fingerprint_equal(res.results[1], exp_raw)


def test_nere3566_c5_stream_3a_mixed_batch_fail_closed_fallback(
    _cn_eq_batch_shared_slot_5m,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C5-stream-3 (I5/C5): mixed batch shares only homogeneous verified two_stage subgroup and falls back safely for others."""
    from utils.factor_core.batch_shared_bar_context import batch_materialize_bar_factors

    slot, days = _cn_eq_batch_shared_slot_5m
    win_start, win_end = days[0], days[2]  # 3 sessions -> 2 chunks at cs=2, 1 chunk at cs=4
    insts = ["000001.XSHE"]

    def _forbid_eager_clock(*_a, **_kw):
        raise AssertionError("eligible two_stage factors must not call eager _slot_clock")

    class _CustomFetchTwoStage(_SharedTwoStage5MinFactor):
        def _fetch_market_bars(self) -> pd.DataFrame:
            return super()._fetch_market_bars()

    kw = dict(stock_pool=insts, slot=slot, data_frequency="5min", output_frequency="1d", analysis_mode="cross_sectional")

    def _build_mixed(prefix: str) -> list[FactorBase]:
        ts_a = _unlock_intraday_streaming_for_test(_SharedTwoStage5MinFactor(None, f"{prefix}_ts_a", win_start, win_end, chunk_sessions=2, window_days=2, weight=1.0, **kw))
        ov_1 = _unlock_intraday_streaming_for_test(_SharedOverlap5MinFactor(None, f"{prefix}_ov_1", win_start, win_end, chunk_sessions=2, **kw), "overlap_window")
        pit_1 = _SharedTwoStage5MinFactor(None, f"{prefix}_pit_1", win_start, win_end, chunk_sessions=2, window_days=2, weight=0.5, **kw)  # unverified -> pit_replay
        ts_cs4 = _unlock_intraday_streaming_for_test(_SharedTwoStage5MinFactor(None, f"{prefix}_ts_cs4", win_start, win_end, chunk_sessions=4, window_days=2, weight=1.5, **kw))
        custom_f = _unlock_intraday_streaming_for_test(_CustomFetchTwoStage(None, f"{prefix}_custom", win_start, win_end, chunk_sessions=2, window_days=2, weight=0.75, **kw))
        ts_b = _unlock_intraday_streaming_for_test(_SharedTwoStage5MinFactor(None, f"{prefix}_ts_b", win_start, win_end, chunk_sessions=2, window_days=3, weight=-1.0, **kw))
        return [ts_a, ov_1, pit_1, ts_cs4, custom_f, ts_b]

    solo = _build_mixed("solo")
    solo_calls = 0
    orig_read = slot.bar_feed.read_signal_bars

    def _count_solo(*args, **kwargs):
        nonlocal solo_calls
        solo_calls += 1
        return orig_read(*args, **kwargs)

    monkeypatch.setattr(slot.bar_feed, "read_signal_bars", _count_solo)
    solo_outs = [f.get_factor_values() for f in solo]

    batch = _build_mixed("batch")
    monkeypatch.setattr(batch[0], "_slot_clock", _forbid_eager_clock)
    monkeypatch.setattr(batch[5], "_slot_clock", _forbid_eager_clock)
    batch_calls = 0

    def _count_batch(*args, **kwargs):
        nonlocal batch_calls
        batch_calls += 1
        return orig_read(*args, **kwargs)

    monkeypatch.setattr(slot.bar_feed, "read_signal_bars", _count_batch)
    res = batch_materialize_bar_factors(batch, batch_size=10)

    assert res.batches == 1
    assert batch_calls <= solo_calls - 2
    assert res.stats["hits"] >= 2
    assert batch[0].last_performance_metrics["intraday_streaming_mode"] == "two_stage"
    assert batch[5].last_performance_metrics["intraday_streaming_mode"] == "two_stage"
    assert batch[1].last_performance_metrics["intraday_streaming_mode"] == "overlap_window"
    assert batch[2].last_slot_execution_mode == "pit_replay"
    assert batch[3].last_performance_metrics["chunk_sessions"] == 4
    assert batch[4].last_performance_metrics["intraday_streaming_mode"] == "two_stage"
    assert list(res.by_name.keys()) == [f.factor_name for f in batch]
    for idx, (got, exp) in enumerate(zip(res.results, solo_outs, strict=True)):
        if idx in (0, 5):
            _assert_panels_and_fingerprint_equal(got, exp)
        else:
            pd.testing.assert_frame_equal(got, exp, check_exact=True)
            np.testing.assert_array_equal(got.isna().to_numpy(), exp.isna().to_numpy())


def test_nere3566_c5_stream_3b_pre_read_cache_mixed_hit_and_save(
    _cn_eq_batch_shared_slot_5m,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C5-stream-3b: warm pre-read cache factor skips bar IO while remaining two_stage peers share chunk-outer reads."""
    from dataclasses import replace
    from utils.factor_core.batch_shared_bar_context import batch_materialize_bar_factors

    slot, days = _cn_eq_batch_shared_slot_5m
    win_start, win_end = days[0], days[4]  # 5 sessions -> 3 chunks at cs=2
    insts = ["000001.XSHE", "000002.XSHE"]
    fp_slot = replace(slot, slot_data_fingerprint={"content": "nere3566-v1"}, slot_config_hash=slot.slot_config_hash or "cfg3566")
    cache_dir = str(tmp_path / "pre_cache_3566")
    cached_kw = dict(stock_pool=insts, slot=fp_slot, cache_dir=cache_dir, data_frequency="5min", output_frequency="1d", analysis_mode="cross_sectional")
    f_warm = _unlock_intraday_streaming_for_test(_SharedTwoStage5MinFactor(None, "pc_warm", win_start, win_end, chunk_sessions=2, window_days=2, weight=1.0, **cached_kw))
    f_cold1 = _unlock_intraday_streaming_for_test(_SharedTwoStage5MinFactor(None, "pc_cold1", win_start, win_end, chunk_sessions=2, window_days=3, weight=2.0, **cached_kw))
    f_cold2 = _unlock_intraday_streaming_for_test(_SharedTwoStage5MinFactor(None, "pc_cold2", win_start, win_end, chunk_sessions=2, window_days=4, weight=-0.5, **cached_kw))
    warm_ref = f_warm.get_factor_values(force_recalculate=False)
    assert f_warm.last_performance_metrics["slot_cache_hit"] is False

    feed_calls = 0
    orig_read = fp_slot.bar_feed.read_signal_bars

    def _count_pc(*args, **kwargs):
        nonlocal feed_calls
        feed_calls += 1
        return orig_read(*args, **kwargs)

    monkeypatch.setattr(fp_slot.bar_feed, "read_signal_bars", _count_pc)
    r1 = batch_materialize_bar_factors([f_warm, f_cold1, f_cold2], batch_size=10)
    assert f_warm.last_performance_metrics["slot_cache_hit"] is True
    assert f_cold1.last_performance_metrics["slot_cache_hit"] is False
    assert f_cold2.last_performance_metrics["slot_cache_hit"] is False
    assert feed_calls == 3 and r1.stats["misses"] == 3 and r1.stats["hits"] == 3 and r1.stats["evictions"] == 0
    _assert_panels_and_fingerprint_equal(r1.results[0], warm_ref)

    feed_calls = 0
    r2 = batch_materialize_bar_factors([f_warm, f_cold1, f_cold2], batch_size=10)
    assert feed_calls == 0 and r2.stats["misses"] == 0 and r2.stats["hits"] == 0 and r2.stats["evictions"] == 0
    assert all(f.last_performance_metrics["slot_cache_hit"] is True for f in (f_warm, f_cold1, f_cold2))
    for a, b in zip(r2.results, r1.results, strict=True):
        _assert_panels_and_fingerprint_equal(a, b)


def test_nere3566_i1_two_stage_batch_prefix_invariance_under_future_shock(
    _cn_eq_batch_shared_db: tuple[Path, list[str]],
    tmp_path: Path,
) -> None:
    """I1: 5min->1d two-stage chunk-outer batch preserves exact prefix values under future 5min bar shock."""
    import shutil
    from slots.cn_equity_bars import build_cn_equity_bars
    from utils.data_revision import advance_revision
    from utils.factor_core.batch_shared_bar_context import batch_materialize_bar_factors

    base_db, days = _cn_eq_batch_shared_db
    shocked_db = tmp_path / "shocked_5m.duckdb"
    shutil.copy2(base_db, shocked_db)
    cutoff_day = days[3]
    shock_cutoff_utc = pd.Timestamp(cutoff_day, tz="Asia/Shanghai").tz_convert("UTC") + pd.Timedelta(hours=16)
    with duckdb.connect(str(shocked_db)) as wconn:
        wconn.execute(
            "UPDATE main.market_bars_5min SET open=open+1e5, high=high+1e5, low=low+1e5, close=close+1e5 WHERE timestamp_utc > ?",
            [shock_cutoff_utc.to_pydatetime()],
        )
        advance_revision(wconn)

    insts = ["000001.XSHE", "000002.XSHE"]
    with duckdb.connect(str(base_db), read_only=True) as c_base, duckdb.connect(str(shocked_db), read_only=True) as c_shock:
        s_base = build_cn_equity_bars(c_base, frequency="5min")
        s_shock = build_cn_equity_bars(c_shock, frequency="5min")

        def _run(slot, end_day: str):
            facs = [
                _unlock_intraday_streaming_for_test(_SharedTwoStage5MinFactor(
                    None, f"i1_ts_{w}", days[0], end_day, stock_pool=insts,
                    slot=slot, data_frequency="5min", output_frequency="1d", analysis_mode="cross_sectional",
                    chunk_sessions=2, window_days=w,
                ))
                for w in (2, 3)
            ]
            return batch_materialize_bar_factors(facs, batch_size=10)

        trunc_res = _run(s_base, cutoff_day)
        shock_res = _run(s_shock, days[6])
        assert trunc_res.stats["misses"] == 2 and trunc_res.stats["hits"] == 2 and trunc_res.stats["evictions"] == 0
        assert shock_res.stats["misses"] == 4 and shock_res.stats["hits"] == 4 and shock_res.stats["evictions"] == 0
        for trunc_df, full_df in zip(trunc_res.results, shock_res.results, strict=True):
            prefix_df = full_df.loc[full_df.index <= trunc_df.index.max()]
            pd.testing.assert_frame_equal(prefix_df, trunc_df, check_exact=True)


@pytest.mark.parametrize("pool_mode", ["raw", "both"])
def test_nere3566_r1_p1_1_masked_raw_reducer_input_is_read_only(
    _cn_eq_batch_shared_slot_5m,
    pool_mode: str,
) -> None:
    """NERE-3566 R1 P1-1: raw/both dynamic pool masking preserves Stage-1 read-only backing arrays."""
    from utils.factor_core.batch_shared_bar_context import batch_materialize_bar_factors

    slot, days = _cn_eq_batch_shared_slot_5m
    stocks = ["000001.XSHE", "000002.XSHE", "600000.XSHG"]

    class Writer(_SharedTwoStage5MinFactor):
        def reduce_intraday_session(self, bars: pd.DataFrame) -> pd.DataFrame:
            if str(bars["session_id"].iat[0]) in days[2:4]:
                bars["close"].to_numpy(copy=False)[0] = 999.0
            return super().reduce_intraday_session(bars)

    common = dict(
        slot=slot, stock_pool=stocks, chunk_sessions=2,
        data_frequency="5min", output_frequency="1d", analysis_mode="cross_sectional",
    )
    pools = {days[0]: stocks, days[2]: stocks[::2], days[4]: stocks}
    bad = _unlock_intraday_streaming_for_test(Writer(
        None, f"{pool_mode}_writer", days[0], days[6], use_dynamic_pool=True,
        dynamic_pool_mode=pool_mode, stock_pools_by_period=pools, **common,
    ))
    peer = _unlock_intraday_streaming_for_test(_SharedTwoStage5MinFactor(
        None, "peer", days[0], days[6], **common,
    ))
    with pytest.raises(ValueError, match="read-only"):
        batch_materialize_bar_factors([bad, peer])


def test_nere3566_r1_p1_2_two_stage_releases_intraday_buffers(_cn_eq_batch_shared_slot_5m) -> None:
    """NERE-3566 R1 P1-2: chunk-end cleanup drops all 5min session buffer references before next chunk and Stage-2."""
    import weakref
    from utils.factor_core.batch_shared_bar_context import batch_materialize_bar_factors

    slot, days = _cn_eq_batch_shared_slot_5m
    refs: list[weakref.ReferenceType[np.ndarray]] = []
    chunk_refs: dict[int, list[weakref.ReferenceType[np.ndarray]]] = {}
    session_to_chunk = {day: idx // 2 for idx, day in enumerate(days[:7])}

    class Lifetime(_SharedTwoStage5MinFactor):
        def reduce_intraday_session(self, bars: pd.DataFrame) -> pd.DataFrame:
            sid = str(bars["session_id"].iat[0])
            cidx = session_to_chunk[sid]
            for prev_cidx, prev_refs in chunk_refs.items():
                if prev_cidx < cidx:
                    assert all(ref() is None for ref in prev_refs)
            owner = bars["close"].to_numpy(copy=False)
            while owner.base is not None:
                owner = owner.base
            wref = weakref.ref(owner)
            refs.append(wref)
            chunk_refs.setdefault(cidx, []).append(wref)
            return super().reduce_intraday_session(bars)

        def calculate_daily_from_reduced(self, panel: pd.DataFrame) -> pd.DataFrame:
            assert refs and all(ref() is None for ref in refs)
            return super().calculate_daily_from_reduced(panel)

    common = dict(
        slot=slot, stock_pool=["000001.XSHE", "000002.XSHE"],
        chunk_sessions=2, data_frequency="5min", output_frequency="1d",
        analysis_mode="cross_sectional",
    )
    factors = [
        _unlock_intraday_streaming_for_test(cls(None, cls.__name__, days[0], days[6], **common))
        for cls in (Lifetime, _SharedTwoStage5MinFactor)
    ]
    batch_materialize_bar_factors(factors)
    assert len(refs) == 7 and all(ref() is None for ref in refs)


def test_nere3566_r1_p1_3_hourly_two_stage_keeps_solo_dispatch(tmp_path: Path) -> None:
    """NERE-3566 R1 P1-3: non-5min intraday->1d factors (e.g., 60min->1d) fail closed out of shared two-stage loop."""
    from utils.factor_core import bar_bridge, intraday_streaming
    from utils.factor_core.batch_shared_bar_context import _classify_two_stage_member

    slot = _build_minute_declarative_slot(
        tmp_path, frequency="60min", with_gaps_and_nans=False,
    )
    factor = _unlock_intraday_streaming_for_test(_SharedTwoStage5MinFactor(
        None, "hourly", "2026-01-05", "2026-01-06",
        stock_pool=["BTC-USD", "ETH-USD"], slot=slot, data_frequency="60min",
        output_frequency="1d", analysis_mode="cross_sectional",
    ))
    assert _classify_two_stage_member(0, factor, bar_bridge, intraday_streaming) is None


@pytest.mark.parametrize("with_peer", [True, False])
def test_nere3566_r1_p1_4_stage1_abort_preserves_warm_peer_grid(
    _cn_eq_batch_shared_slot_5m,
    tmp_path: Path,
    with_peer: bool,
) -> None:
    """NERE-3566 R1 P1-4: pre-cache probing does not clobber warm peer's pre-existing market_bar_grid on abort."""
    from dataclasses import replace
    from utils.factor_core.batch_shared_bar_context import batch_materialize_bar_factors

    class Bad(_SharedTwoStage5MinFactor):
        def reduce_intraday_session(self, bars: pd.DataFrame) -> pd.DataFrame:
            raise RuntimeError("abort stage 1")

    slot, days = _cn_eq_batch_shared_slot_5m
    slot = replace(
        slot,
        slot_config_hash=slot.slot_config_hash or "cfg3566",
        slot_data_fingerprint={"content": "nere3566-abort"},
    )

    def make(cls, name: str, **kw):
        return _unlock_intraday_streaming_for_test(cls(
            None, name, days[0], days[3], slot=slot, chunk_sessions=2,
            stock_pool=["000001.XSHE", "000002.XSHE"], data_frequency="5min",
            output_frequency="1d", analysis_mode="cross_sectional", **kw,
        ))

    bad = make(Bad, "bad")
    warm = make(_SharedTwoStage5MinFactor, "warm", cache_dir=str(tmp_path / f"cache_{with_peer}"))
    warm.get_factor_values()
    warm.get_factor_values()
    assert warm.last_performance_metrics["slot_cache_hit"] is True
    original = warm.market_bar_grid
    batch_items = [bad, make(_SharedTwoStage5MinFactor, "peer"), warm] if with_peer else [bad, warm]
    with pytest.raises(RuntimeError, match="abort stage 1"):
        batch_materialize_bar_factors(batch_items)
    assert original is not None and warm.market_bar_grid is original


def test_nere3568_leaf_slim_boundaries_and_reexport_parity() -> None:
    """NERE-3568: slimmed factor_core leaves stay <=475L, zero factor_core/factor_base imports, 100% re-exports."""
    import ast
    from pathlib import Path
    from types import SimpleNamespace
    from utils.factor_core import execution, slot_execution_mode, slot_replay
    from utils.slots import causal_scope, frame_helpers, intraday_protocol

    root = Path(__file__).resolve().parents[1]
    limits = {
        "utils/factor_core/slot_execution_mode.py": 475,
        "utils/factor_core/slot_replay.py": 465,
        "utils/factor_core/execution.py": 475,
    }
    for rel, max_lines in limits.items():
        source = (root / rel).read_text(encoding="utf-8")
        assert len(source.splitlines()) <= max_lines, rel
        for node in ast.walk(ast.parse(source, filename=rel)):
            if isinstance(node, ast.ImportFrom):
                assert node.level == 0, rel
                imports = [node.module or "", *(f"{node.module}.{a.name}" for a in node.names)]
            elif isinstance(node, ast.Import):
                imports = [a.name for a in node.names]
            else:
                continue
            assert not any(m.startswith(("utils.factor_base", "utils.factor_core")) for m in imports), (rel, imports)

    for name in (
        "CAUSAL_GATE_SCOPE_KEYS", "_ACTIVE_CAUSAL_PROBE_IDS", "_ACTIVE_ASHARE_PROBE_IDS",
        "_UNFILTERED_FACTOR_POOL_SCOPE_IDS", "_causal_probe_context", "_ashare_causal_probe_context",
        "_unfiltered_factor_mode_scope_context", "build_causal_gate_scope", "causal_gate_scope_matches",
        "resolve_reliable_data_revision", "_readonly_profile_catalog_token",
        "slot_has_historical_revision", "uses_factor_adjusted_pricing",
    ):
        assert getattr(slot_execution_mode, name) is getattr(causal_scope, name), name

    for name in (
        "utc_ns", "_FLAT_ATOMS", "_HANDLED_ATTRS", "_copy_flat_dict", "_clone_slot_attrs",
        "_slice_slot_attrs", "_coverage_attrs_match_rows", "slice_clock_pit_window",
    ):
        assert getattr(slot_replay, name) is getattr(frame_helpers, name), name

    for name in (
        "_REBALANCE_POOL_INT_MIN", "_REBALANCE_POOL_BOOL_KEYS", "_REBALANCE_POOL_ALLOWED_KEYS",
        "REBALANCE_POOL_SPEC_HOOK_ERRORS", "validate_rebalance_pool_spec",
    ):
        assert getattr(execution, name) is getattr(frame_helpers, name), name

    class _Incomplete(FactorBase):
        pass

    class _TwoStageOnly(FactorBase):
        def reduce_intraday_session(self, bar_chunk: pd.DataFrame) -> pd.DataFrame:
            return bar_chunk

        def calculate_daily_from_reduced(self, daily_panel: pd.DataFrame) -> pd.DataFrame:
            return daily_panel

    class _Normal(FactorBase):
        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            return data

    route_5m = SimpleNamespace(bar_grid=True, frequency=SimpleNamespace(kind="intraday", canonical="5min"))
    inc_obj = _Incomplete.__new__(_Incomplete)
    inc_obj._frequency_route = route_5m
    inc_obj.output_frequency = "1d"
    assert slot_execution_mode.supports_pit_replay_fallback(inc_obj) is False
    assert slot_execution_mode.supports_pit_replay_fallback(inc_obj, factor_base_cls=FactorBase) is False

    ts_obj = _TwoStageOnly.__new__(_TwoStageOnly)
    ts_obj._frequency_route = route_5m
    ts_obj.output_frequency = "1d"
    assert slot_execution_mode.supports_pit_replay_fallback(ts_obj) is True
    assert intraday_protocol.is_protocol_only_two_stage_intraday(ts_obj, FactorBase) is True
    proof = intraday_protocol.build_intraday_streaming_proof(ts_obj, "two_stage")
    assert intraday_protocol.intraday_streaming_proof_matches(ts_obj, proof) == "two_stage"

    norm_obj = _Normal.__new__(_Normal)
    norm_obj._frequency_route = route_5m
    assert slot_execution_mode.supports_pit_replay_fallback(norm_obj) is True
    assert slot_execution_mode.supports_pit_replay_fallback(SimpleNamespace(_frequency_route=route_5m)) is True


@pytest.mark.parametrize("binding_kind", ["instance", "classmethod", "staticmethod"])
def test_daily_gate_accepts_instance_slot_execution_bindings(binding_kind: str) -> None:
    """NERE-3568 R1 P1-1: supports_pit_replay_fallback works with instance/class/static _slot_execution_bindings."""
    from types import SimpleNamespace
    from backtest_and_analysis.analysis_runner.daily_evaluation import _run_causal_gate_for_factor

    if binding_kind == "instance":
        class BoundFactor(FactorBase):
            def _slot_execution_bindings(self):
                return super()._slot_execution_bindings()
            def calculate_factor(self, data):
                return data
    elif binding_kind == "classmethod":
        class BoundFactor(FactorBase):
            @classmethod
            def _slot_execution_bindings(cls):
                return super()._slot_execution_bindings()
            def calculate_factor(self, data):
                return data
    else:
        class BoundFactor(FactorBase):
            @staticmethod
            def _slot_execution_bindings():
                return FactorBase._slot_execution_bindings()
            def calculate_factor(self, data):
                return data

    factor = BoundFactor.__new__(BoundFactor)
    factor._frequency_route = SimpleNamespace(bar_grid=True)
    factor.slot_execution_mode = "pit_replay"
    assert factor._slot_execution_bindings()[0] is FactorBase
    assert _run_causal_gate_for_factor(factor, {}) is None


# ---------------------------------------------------------------------------
# NERE-3705: _SafeFrozenFrame, chunk-level O(1) Stage-1 freeze (S1-3), I7 5min (S1-5)
# ---------------------------------------------------------------------------
def test_nere3705_s1_1_safe_frozen_frame_isolation() -> None:
    """NERE-3705 S1-1: _SafeFrozenFrame enforces writeable=False, immutable whitelist, and mutable-object/attrs isolation."""
    from datetime import date, datetime, timezone
    from decimal import Decimal
    from utils.factor_core.batch_shared_bar_context import _SafeFrozenFrame

    df = pd.DataFrame({
        "close": np.array([10.0, 20.0, 30.0], dtype=np.float64),
        "immut": pd.Series(["a", None, ("k", Decimal("1.5"), date(2026, 1, 5), datetime(2026, 1, 5, tzinfo=timezone.utc))], dtype=object),
        "mut_list": pd.Series([[1, 2], [3, 4], [5, 6]], dtype=object),
        "mut_nested": pd.Series([({"x": [1]},), ({"x": [2]},), ({"x": [3]},)], dtype=object),
    })
    df.attrs = {"nested": {"items": [1, 2]}, "tag": "orig"}

    frozen = _SafeFrozenFrame.from_dataframe(df)
    assert dict((name, mut) for name, _, mut in frozen.columns)["immut"] is False
    assert dict((name, mut) for name, _, mut in frozen.columns)["mut_list"] is True
    assert dict((name, mut) for name, _, mut in frozen.columns)["mut_nested"] is True

    # Mutating original frame after freeze does not affect checkouts.
    df["mut_list"].iloc[0].append(99)
    df.attrs["nested"]["items"].append(99)

    c1 = frozen.checkout()
    with pytest.raises(ValueError, match="read-only"):
        c1["close"].to_numpy()[0] = 999.0
    with pytest.raises(ValueError, match="read-only"):
        c1["mut_list"].to_numpy()[0] = ["poison"]
    c1["mut_list"].iloc[0].append(777)
    c1["mut_nested"].iloc[0][0]["x"].append(777)
    c1.attrs["nested"]["items"].append(777)
    c1.attrs["tag"] = "mutated"

    c2 = frozen.checkout()
    assert c2["close"].to_numpy().tolist() == [10.0, 20.0, 30.0]
    assert c2["mut_list"].iloc[0] == [1, 2]
    assert c2["mut_nested"].iloc[0] == ({"x": [1]},)
    assert c2.attrs == {"nested": {"items": [1, 2]}, "tag": "orig"}

    s1 = frozen.slice_checkout(0, 2)
    with pytest.raises(ValueError, match="read-only"):
        s1["close"].to_numpy()[0] = 888.0
    s1["mut_list"].iloc[0].append(555)
    s1.attrs["nested"]["items"].append(555)
    s2 = frozen.slice_checkout(0, 2)
    assert s2["mut_list"].iloc[0] == [1, 2]
    assert s2.attrs == {"nested": {"items": [1, 2]}, "tag": "orig"}


def test_nere3705_s1_3_two_stage_chunk_freeze_o1_and_i2_parity(
    _cn_eq_batch_shared_slot_5m,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NERE-3705 S1-3 (I2): 5min->1d batch Stage-1 freezes O(1) per chunk, preserves writeable=False/attrs isolation & exact parity."""
    from utils.factor_core.batch_shared_bar_context import batch_materialize_bar_factors
    from utils.slots.batch_bar_context import _FrozenFrame, _SafeFrozenFrame

    slot, days = _cn_eq_batch_shared_slot_5m
    win_start, win_end = days[0], days[6]  # 7 sessions spanning weekend
    insts = ["000001.XSHE", "000002.XSHE", "600000.XSHG"]
    pools = {
        days[0]: ["000001.XSHE", "000002.XSHE"],
        days[3]: ["000001.XSHE", "600000.XSHG"],
        days[5]: insts,
    }
    observed_flags: list[tuple[str, bool, bool]] = []

    class _InspectingTwoStage(_SharedTwoStage5MinFactor):
        def reduce_intraday_session(self, bar_chunk: pd.DataFrame) -> pd.DataFrame:
            ro_close = not bar_chunk["close"].to_numpy().flags.writeable
            had_poison = "poison" in bar_chunk.attrs
            bar_chunk.attrs["poison"] = "yes"
            observed_flags.append((str(bar_chunk["session_id"].iloc[0]), ro_close, had_poison))
            return super().reduce_intraday_session(bar_chunk)

    common = dict(
        stock_pool=insts, slot=slot,
        data_frequency="5min", output_frequency="1d", analysis_mode="cross_sectional",
        chunk_sessions=7, window_days=2,
        use_dynamic_pool=True, dynamic_pool_mode="both", stock_pools_by_period=pools,
    )
    solo_a = _unlock_intraday_streaming_for_test(_SharedTwoStage5MinFactor(None, "solo_s13_a", win_start, win_end, weight=1.0, **common))
    solo_b = _unlock_intraday_streaming_for_test(_SharedTwoStage5MinFactor(None, "solo_s13_b", win_start, win_end, weight=-0.5, **common))
    exp_a, exp_b = solo_a.get_factor_values(), solo_b.get_factor_values()

    freeze_calls = 0
    orig_from_df = _SafeFrozenFrame.from_dataframe.__func__

    @classmethod  # type: ignore[misc]
    def _counting_from_df(cls, frame: pd.DataFrame):
        nonlocal freeze_calls
        freeze_calls += 1
        return orig_from_df(cls, frame)

    monkeypatch.setattr(_SafeFrozenFrame, "from_dataframe", _counting_from_df)
    assert _FrozenFrame is _SafeFrozenFrame

    batch_a = _unlock_intraday_streaming_for_test(_InspectingTwoStage(None, "batch_s13_a", win_start, win_end, weight=1.0, **common))
    batch_b = _unlock_intraday_streaming_for_test(_InspectingTwoStage(None, "batch_s13_b", win_start, win_end, weight=-0.5, **common))
    res = batch_materialize_bar_factors([batch_a, batch_b], batch_size=10)

    # 7 sessions * 2 factors = 14 session invocations; all must see writeable=False & zero attrs poison.
    assert len(observed_flags) == 14
    assert all(ro and not poisoned for _, ro, poisoned in observed_flags)
    # 1 chunk read (2 frames: bars+grid) + O(1) freeze per factor in Stage-1 (2) = 4 total (not 2 + 14 = 16).
    assert freeze_calls <= 4, f"Expected O(1) chunk-level freezes, got {freeze_calls}"
    for got, exp in ((res.results[0], exp_a), (res.results[1], exp_b)):
        np.testing.assert_array_equal(got.isna().to_numpy(), exp.isna().to_numpy())
        valid = got.notna()
        np.testing.assert_allclose(got.to_numpy()[valid], exp.to_numpy()[valid], rtol=1e-7, atol=1e-9)


@pytest.mark.parametrize("scale_k", [0.01, 3.7, 100.0])
def test_nere3705_s1_5_i7_batch_5min_scale_invariance(
    _cn_eq_batch_shared_db: tuple[Path, list[str]],
    tmp_path: Path,
    scale_k: float,
) -> None:
    """NERE-3705 S1-5 (I7): 5min->1d batch path is invariant under (P'=k*P, V'=V/k, Amt'=Amt)."""
    import shutil
    from slots.cn_equity_bars import build_cn_equity_bars
    from utils.factor_core.batch_shared_bar_context import batch_materialize_bar_factors

    src_db, days = _cn_eq_batch_shared_db
    win_start, win_end = days[0], days[4]
    insts = ["000001.XSHE", "000002.XSHE"]

    def _run_batch(db_path: Path) -> list[pd.DataFrame]:
        with duckdb.connect(str(db_path), read_only=True) as conn:
            slot = build_cn_equity_bars(conn, frequency="5min")
            factors = [
                _unlock_intraday_streaming_for_test(_SharedTwoStage5MinFactor(
                    None, f"i7_5m_{i}", win_start, win_end,
                    stock_pool=insts, slot=slot,
                    data_frequency="5min", output_frequency="1d", analysis_mode="cross_sectional",
                    chunk_sessions=3, window_days=2, weight=wt,
                ))
                for i, wt in enumerate((1.0, -0.5))
            ]
            return batch_materialize_bar_factors(factors, batch_size=10).results

    ref_outs = _run_batch(src_db)
    scaled_db = tmp_path / f"scaled_{scale_k}.duckdb"
    shutil.copy2(src_db, scaled_db)
    with duckdb.connect(str(scaled_db)) as conn:
        conn.execute(
            "UPDATE main.market_bars_5min SET open = open * ?, high = high * ?, low = low * ?, close = close * ?, volume = volume / ?",
            [scale_k, scale_k, scale_k, scale_k, scale_k],
        )
        conn.execute(
            "UPDATE main.equity_daily_limits_and_halt SET pre_close = pre_close * ?, high_limit = high_limit * ?, low_limit = low_limit * ?",
            [scale_k, scale_k, scale_k],
        )
    scaled_outs = _run_batch(scaled_db)
    for got, exp in zip(scaled_outs, ref_outs, strict=True):
        np.testing.assert_array_equal(got.isna().to_numpy(), exp.isna().to_numpy())
        valid = got.notna()
        np.testing.assert_allclose(got.to_numpy()[valid], exp.to_numpy()[valid], rtol=1e-7, atol=1e-9)


@pytest.mark.parametrize("field", ["index", "attrs", "object"])
def test_nere3705_r2_p0_2_frozen_frame_isolates_inputs(field: str) -> None:
    """NERE-3705 R2 P0-2: _SafeFrozenFrame isolates DatetimeIndex, coverage attrs lists, and np.void object fields."""
    from utils.slots.batch_bar_context import _SafeFrozenFrame

    rec = np.empty(1, dtype=[("items", object)])
    rec["items"][0] = [1]
    values = np.empty(1, dtype=object)
    values[0] = rec[0]
    frame = pd.DataFrame({"extra": values}, index=pd.date_range("2026-01-01", periods=1))
    frame.attrs["raw_coverage_by_instrument"] = {"A": [1]}
    frozen = _SafeFrozenFrame.from_dataframe(frame)
    for getter in (frozen.checkout, lambda: frozen.slice_checkout(0, 1)):
        first = getter()
        if field == "index":
            with pytest.raises(ValueError, match="read-only"):
                first.index.to_numpy(copy=False)[0] = np.datetime64("2030-01-01")
        elif field == "attrs":
            first.attrs["raw_coverage_by_instrument"]["A"].append(2)
            assert getter().attrs["raw_coverage_by_instrument"]["A"] == [1]
        else:
            first["extra"].iat[0]["items"].append(2)
            assert getter()["extra"].iat[0]["items"] == [1]


# ---------------------------------------------------------------------------
# NERE-3709: Multi-chunk 5min->1d two-stage lockstep cold causal gate (S1b-1..S1b-4)
# ---------------------------------------------------------------------------
def _assert_existing_probe_parity(reference: dict, candidate: dict) -> None:
    """Hard gate A-1 (I1/I4): verify all 3 probes have valid_finite_count > 0 and exact parity."""
    for probe in ("future_factor_probe", "dynamic_pool_out_of_pool_isolation", "dynamic_pool_union_truncation"):
        assert reference[probe]["valid_finite_count"] > 0
        assert candidate[probe] == reference[probe]


@pytest.fixture(scope="module")
def _nere3709_s1b1_run(_cn_eq_batch_shared_slot_5m):
    from backtest_and_analysis.evaluation.causal_gate import batch_verify_factor_causality

    slot, days = _cn_eq_batch_shared_slot_5m
    pools = {
        days[0]: ["000001.XSHE", "000002.XSHE"],
        days[2]: ["000001.XSHE"],
        days[4]: ["000001.XSHE", "000002.XSHE"],
    }
    specs = ((2, 1.0), (3, -0.5))
    make = lambda idx: _SharedTwoStage5MinFactor(
        None, f"f{idx}", days[0], days[6],
        slot=slot, data_frequency="5min", output_frequency="1d",
        analysis_mode="cross_sectional", chunk_sessions=2,
        use_dynamic_pool=True, stock_pools_by_period=pools,
        window_days=specs[idx][0], weight=specs[idx][1],
    )
    opts = dict(use_cache=False, n_truncations=1, n_pit_samples=1, seed=42)
    run = batch_verify_factor_causality([make(0), make(1)], batch_size=2, max_entries=2, **opts)
    return run, make, opts


@pytest.mark.parametrize("idx", [0, 1])
def test_nere3709_s1b_1_two_stage_lockstep_multi_chunk_sharing_and_parity(
    _nere3709_s1b1_run,
    idx: int,
) -> None:
    """NERE-3709 S1b-1 (R1 P0-3 / I1 / I2 / I4): multi-chunk 5min->1d lockstep shares all chunks with O(1) memory and exact probe parity."""
    from backtest_and_analysis.evaluation.causal_gate import verify_factor_causality

    run, make, opts = _nere3709_s1b1_run
    assert all(r.ok and r.causal_passed for r in run.results)
    assert run.stats["hits"] > 0
    assert run.stats["misses"] <= 4
    assert run.stats["baseline_hits"] > 0
    assert run.stats["evictions"] == 0
    ref = verify_factor_causality(make(idx), **opts)
    assert run.results[idx].semantic_summary() == ref.semantic_summary()
    assert run.results[idx].probe_comparisons == ref.probe_comparisons
    _assert_existing_probe_parity(ref.probe_comparisons, run.results[idx].probe_comparisons)


@pytest.mark.parametrize("hook", ["prepared_chunk_spec", "rebalance_pool_spec"])
@pytest.mark.parametrize("vector", ["new_connect", "preheld_conn"])
def test_nere3709_s1b_2_guarded_admission_blocks_hook_side_channel_db_reads(
    _cn_eq_batch_shared_slot_5m,
    hook: str,
    vector: str,
) -> None:
    """NERE-3709 S1b-2 (R2 P0-1): side-channel DuckDB reads in admission hooks are blocked without contaminating healthy peers."""
    from backtest_and_analysis.evaluation.causal_gate import batch_verify_factor_causality, verify_factor_causality

    slot, days = _cn_eq_batch_shared_slot_5m
    common = dict(
        stock_pool=["000001.XSHE", "000002.XSHE"],
        slot=slot, data_frequency="5min", output_frequency="1d",
        analysis_mode="cross_sectional", chunk_sessions=2,
    )
    preheld = duckdb.connect(":memory:") if vector == "preheld_conn" else None
    try:
        class _MaliciousHookFactor(_SharedTwoStage5MinFactor):
            def _trigger_side_channel(self) -> None:
                if vector == "new_connect":
                    with duckdb.connect(":memory:") as tmp_conn:
                        tmp_conn.execute("SELECT 1").fetchall()
                else:
                    self._secret_conn.execute("SELECT 1").fetchall()

            def _get_prepared_stock_chunk_spec(self):
                if hook == "prepared_chunk_spec":
                    self._trigger_side_channel()
                return None

            def _get_rebalance_pool_spec(self):
                if hook == "rebalance_pool_spec":
                    self._trigger_side_channel()
                return None

        def _make_mal(name: str) -> _MaliciousHookFactor:
            fac = _MaliciousHookFactor(None, name, days[0], days[6], weight=1.0, **common)
            if preheld is not None:
                fac._secret_conn = preheld
            return fac

        healthy_1 = _SharedTwoStage5MinFactor(None, "ok1", days[0], days[6], weight=1.0, **common)
        malicious = _make_mal("mal")
        healthy_2 = _SharedTwoStage5MinFactor(None, "ok2", days[0], days[6], weight=-0.5, **common)
        opts = dict(use_cache=False, n_truncations=1, n_pit_samples=1, seed=42)
        run = batch_verify_factor_causality([healthy_1, malicious, healthy_2], batch_size=3, max_entries=2, **opts)

        solo_mal = verify_factor_causality(_make_mal("mal"), **opts)
        assert run.results[1].ok is False
        assert run.results[1].causal_passed is False
        assert run.results[1].failure_reason == "unverifiable_side_channel_db_read"
        assert run.results[1].semantic_summary() == solo_mal.semantic_summary()
        assert run.results[0].ok and run.results[0].causal_passed
        assert run.results[2].ok and run.results[2].causal_passed
        assert run.stats["hits"] > 0 and run.stats["baseline_hits"] > 0 and run.stats["evictions"] == 0
    finally:
        if preheld is not None:
            preheld.close()


@pytest.mark.parametrize("case", ["repeated_factor", "shared_adapter_ok", "shared_adapter_exc"])
def test_nere3709_s1b_3_distinct_identity_and_shared_adapter_state_restore(
    _cn_eq_batch_shared_slot_5m,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
) -> None:
    """NERE-3709 S1b-3 (R2 P1-2): repeated factor instances and shared adapter state restore cleanly on success and exception."""
    from types import SimpleNamespace
    from backtest_and_analysis.evaluation.causal_gate import batch_verify_factor_causality, verify_factor_causality
    from utils.data_revision import connection_revision

    slot, days = _cn_eq_batch_shared_slot_5m
    rev_val = connection_revision(slot.bar_feed.connection)
    shared_adapter = SimpleNamespace(use_cache=True, cache_revision=lambda: rev_val)
    monkeypatch.setattr(slot.bar_feed, "adapter", shared_adapter, raising=False)
    common = dict(
        stock_pool=["000001.XSHE", "000002.XSHE"],
        slot=slot, data_frequency="5min", output_frequency="1d",
        analysis_mode="cross_sectional", chunk_sessions=2,
    )
    opts = dict(use_cache=False, n_truncations=1, n_pit_samples=1, seed=42)
    sentinel_a, sentinel_b = object(), object()

    if case == "repeated_factor":
        factor = _SharedTwoStage5MinFactor(None, "rep", days[0], days[6], weight=1.0, **common)
        factor.cache_dir = tmp_path
        factor.use_duckdb_cache = True
        factor._batch_shared_data = sentinel_a
        out = batch_verify_factor_causality([factor, factor], batch_size=2, **opts)
        solo = verify_factor_causality(_SharedTwoStage5MinFactor(None, "rep", days[0], days[6], weight=1.0, **common), **opts)
        assert len(out.results) == 2
        assert out.results[0].semantic_summary() == solo.semantic_summary()
        assert out.results[1].semantic_summary() == solo.semantic_summary()
        assert factor.cache_dir == tmp_path
        assert factor.use_duckdb_cache is True
        assert factor._batch_shared_data is sentinel_a
        assert shared_adapter.use_cache is True
        return

    observed_adapter_cache: list[bool] = []

    class _ProbingTwoStageFactor(_SharedTwoStage5MinFactor):
        def reduce_intraday_session(self, bar_chunk: pd.DataFrame) -> pd.DataFrame:
            observed_adapter_cache.append(bool(shared_adapter.use_cache))
            return super().reduce_intraday_session(bar_chunk)

    class _ExplodingTwoStageFactor(_SharedTwoStage5MinFactor):
        def reduce_intraday_session(self, bar_chunk: pd.DataFrame) -> pd.DataFrame:
            observed_adapter_cache.append(bool(shared_adapter.use_cache))
            raise RuntimeError("injected_mid_chunk_failure")

    f1 = _ProbingTwoStageFactor(None, "f1", days[0], days[6], weight=1.0, **common)
    f2_cls = _ExplodingTwoStageFactor if case == "shared_adapter_exc" else _ProbingTwoStageFactor
    f2 = f2_cls(None, "f2", days[0], days[6], weight=-0.5, **common)
    for fac, sent in ((f1, sentinel_a), (f2, sentinel_b)):
        fac.cache_dir = tmp_path
        fac.use_duckdb_cache = True
        fac._batch_shared_data = sent

    if case == "shared_adapter_exc":
        with pytest.raises(RuntimeError, match="injected_mid_chunk_failure"):
            batch_verify_factor_causality([f1, f2], batch_size=2, **opts)
        assert observed_adapter_cache and all(v is False for v in observed_adapter_cache)
    else:
        out = batch_verify_factor_causality([f1, f2], batch_size=2, max_entries=2, **opts)
        assert len(out.results) == 2 and all(r.ok and r.causal_passed for r in out.results)
        assert out.stats["hits"] > 0 and out.stats["baseline_hits"] > 0 and out.stats["evictions"] == 0
        assert observed_adapter_cache and all(v is False for v in observed_adapter_cache)
        solo1 = verify_factor_causality(_SharedTwoStage5MinFactor(None, "f1", days[0], days[6], weight=1.0, **common), **opts)
        assert out.results[0].semantic_summary() == solo1.semantic_summary()

    for fac, sent in ((f1, sentinel_a), (f2, sentinel_b)):
        assert fac.cache_dir == tmp_path
        assert fac.use_duckdb_cache is True
        assert fac._batch_shared_data is sent
    assert shared_adapter.use_cache is True


@pytest.fixture(scope="module")
def _nere3709_s1b4_run(_cn_eq_batch_shared_slot_5m):
    from backtest_and_analysis.evaluation.causal_gate import batch_verify_factor_causality

    slot, days = _cn_eq_batch_shared_slot_5m
    insts = ["000001.XSHE", "000002.XSHE"]
    pools = {days[0]: insts, days[2]: ["000001.XSHE"], days[4]: insts}
    base_kw = dict(slot=slot, data_frequency="5min", output_frequency="1d", analysis_mode="cross_sectional", chunk_sessions=2)

    class _Stage1CrossDayCheatFactor(_SharedTwoStage5MinFactor):
        def reduce_intraday_session(self, bar_chunk: pd.DataFrame) -> pd.DataFrame:
            out = super().reduce_intraday_session(bar_chunk)
            if not out.empty:
                out["intra_ret"] = out["intra_ret"] + float(out["intra_ret"].mean())
            return out

    class _Stage2FutureCheatFactor(_SharedTwoStage5MinFactor):
        def calculate_daily_from_reduced(self, daily_panel: pd.DataFrame) -> pd.DataFrame:
            ordered = daily_panel.sort_values(["instrument_id", "timestamp_utc"], kind="mergesort")
            leaked = ordered.groupby("instrument_id", sort=False)["intra_ret"].transform(
                lambda s: s + s.shift(-1).fillna(0.0)
            )
            return ordered[["timestamp_utc", "instrument_id"]].assign(factor_value=leaked.to_numpy())

    factories = (
        lambda: _SharedTwoStage5MinFactor(None, "healthy", days[0], days[6], stock_pool=insts, weight=1.0, **base_kw),
        lambda: _Stage1CrossDayCheatFactor(None, "cheat_s1", days[0], days[6], stock_pool=insts, weight=1.0, **base_kw),
        lambda: _Stage2FutureCheatFactor(None, "cheat_s2", days[0], days[6], stock_pool=insts, weight=1.0, **base_kw),
        lambda: _SharedTwoStage5MinFactor(
            None, "dyn_reentry", days[0], days[6], use_dynamic_pool=True, stock_pools_by_period=pools, window_days=2, weight=-0.5, **base_kw,
        ),
    )
    opts = dict(use_cache=False, n_truncations=1, n_pit_samples=1, seed=42)
    run = batch_verify_factor_causality([fn() for fn in factories], batch_size=4, max_entries=2, **opts)
    return run, factories, opts


@pytest.mark.parametrize(
    ("idx", "expect_pass"),
    [(0, True), (1, False), (2, False), (3, True)],
    ids=["healthy", "cheat_s1", "cheat_s2", "dyn_reentry"],
)
def test_nere3709_s1b_4_mixed_healthy_cheating_and_dynamic_reentry_parity(
    _nere3709_s1b4_run,
    idx: int,
    expect_pass: bool,
) -> None:
    """NERE-3709 S1b-4 (I1 / I4): mixed batch catches Stage-1/Stage-2 lookahead cheats while preserving healthy & dynamic-pool parity."""
    from backtest_and_analysis.evaluation.causal_gate import verify_factor_causality

    run, factories, opts = _nere3709_s1b4_run
    assert run.stats["hits"] > 0 and run.stats["baseline_hits"] > 0 and run.stats["evictions"] == 0
    res = run.results[idx]
    assert bool(res.ok and res.causal_passed) is expect_pass
    ref = verify_factor_causality(factories[idx](), **opts)
    assert res.semantic_summary() == ref.semantic_summary()
    if expect_pass:
        assert res.probe_comparisons == ref.probe_comparisons
    if idx == 3:
        _assert_existing_probe_parity(ref.probe_comparisons, res.probe_comparisons)


@pytest.fixture(scope="module")
def _nere3709_r1_p1_1_run(_cn_eq_batch_shared_slot_5m):
    from backtest_and_analysis.evaluation import causal_gate as gate

    class _SparseTwoStage(_SharedTwoStage5MinFactor):
        def reduce_intraday_session(self, bar_chunk: pd.DataFrame) -> pd.DataFrame:
            return super().reduce_intraday_session(bar_chunk).assign(intra_ret=float("nan"))

    slot, days = _cn_eq_batch_shared_slot_5m
    specs = (("alpha", 1.0), ("beta", -0.5))

    def make(name: str, weight: float) -> _SparseTwoStage:
        return _SparseTwoStage(
            None, name, days[0], days[6], slot=slot, chunk_sessions=2,
            stock_pool=["000001.XSHE", "000002.XSHE"], data_frequency="5min",
            output_frequency="1d", analysis_mode="cross_sectional", weight=weight,
        )

    opts = dict(use_cache=False, n_truncations=1, n_pit_samples=1, seed=0)
    run = gate.batch_verify_factor_causality([make(*s) for s in specs], batch_size=2, max_entries=2, **opts)
    return run, specs, make, opts


@pytest.mark.parametrize("idx", [0, 1], ids=["alpha", "beta"])
def test_nere3709_r1_p1_1_lockstep_pit_backfill_zero_evictions(
    _nere3709_r1_p1_1_run,
    idx: int,
) -> None:
    """NERE-3709 R1 P1-1: PIT backfill reads stay lockstep-shared with zero evictions and exact solo parity."""
    from backtest_and_analysis.evaluation import causal_gate as gate

    run, specs, make, opts = _nere3709_r1_p1_1_run
    assert run.stats["evictions"] == 0
    assert run.stats["hits"] > 4 and run.stats["baseline_hits"] > 4
    ref = gate.verify_factor_causality(make(*specs[idx]), **opts)
    assert run.results[idx].semantic_summary() == ref.semantic_summary()
    assert run.results[idx].probe_comparisons == ref.probe_comparisons


def test_nere3709_r1_p1_2_lockstep_reject_disk_cache_parity(
    _nere3709_s1b1_run,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NERE-3709 R1 P1-2: non-DB lockstep rejections persist and hit disk cache identically to solo verification."""
    from backtest_and_analysis.evaluation import causal_gate as gate

    _, make, opts = _nere3709_s1b1_run
    original = gate._verify_two_stage_intraday_bar_factor_gen

    def reject_first(factor, **kw):
        if factor.factor_name == "f0":
            raise gate._InputAttrsTamperedError("injected_rejection")
        return (yield from original(factor, **kw))

    monkeypatch.setattr(gate, "_verify_two_stage_intraday_bar_factor_gen", reject_first)
    monkeypatch.setattr(gate, "_meta_cache_key", lambda f, meta, kw: f.factor_name)
    cached_opts = {**opts, "use_cache": True}
    for _ in range(2):
        solo = gate.verify_factor_causality(make(0), cache_dir=tmp_path / "solo", **cached_opts)
        batch = gate.batch_verify_factor_causality([make(0), make(1)], batch_size=2, cache_dir=tmp_path / "batch", **cached_opts)
    assert solo.failure_reason == batch.results[0].failure_reason == "lookahead_input_attrs_tampered"
    assert solo.cache_hit and batch.results[1].cache_hit
    assert batch.results[0].cache_hit == solo.cache_hit
