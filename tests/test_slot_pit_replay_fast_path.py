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
    with pytest.raises(TypeError, match="on_factor_materialized"):
        batch_materialize_bar_factors([], on_factor_materialized="not-callable")  # type: ignore[arg-type]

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


@pytest.mark.parametrize("abort", [False, True])
def test_nere3727_f1_4_on_factor_materialized_preserves_preexisting_and_releases_per_factor(
    _cn_eq_batch_shared_db: tuple[Path, list[str]],
    abort: bool,
) -> None:
    """F1-4 (NERE-3727): on_factor_materialized sees live grid, releases new frames per factor, and preserves pre-existing grids."""
    from slots.cn_equity_bars import build_cn_equity_bars
    from utils.factor_core.batch_shared_bar_context import batch_materialize_bar_factors

    path, days = _cn_eq_batch_shared_db
    with duckdb.connect(str(path), read_only=True) as conn:
        slot = build_cn_equity_bars(conn, frequency="1d")
        fresh, pre_existing = [
            _unlock_one_pass_for_test(_SharedBarRatioFactor(
                None, name, days[0], days[-1], stock_pool=["000001.XSHE", "000002.XSHE"],
                slot=slot, data_frequency="1d", analysis_mode="cross_sectional", window=w,
            ))
            for name, w in (("fresh", 2), ("pre_existing", 3))
        ]
        pre_values = pre_existing.get_factor_values()
        original_grid = pre_existing.market_bar_grid
        assert original_grid is not None and getattr(fresh, "market_bar_grid", None) is None

        seen: list[tuple[int, bool, bool]] = []

        def _materialize(factor: FactorBase) -> pd.DataFrame:
            return pre_values if factor is pre_existing else factor.get_factor_values()

        def _on_materialized(orig_idx: int, factor: FactorBase, panel: pd.DataFrame) -> None:
            assert not panel.empty
            if factor is fresh:
                seen.append((orig_idx, factor.market_bar_grid is not None, pre_existing.market_bar_grid is original_grid))
                if abort:
                    raise RuntimeError("abort_in_callback")
            else:
                # Fresh sibling's newly created batch frames must already be released before next factor's callback.
                seen.append((orig_idx, factor.market_bar_grid is original_grid, fresh.market_bar_grid is None))

        if abort:
            with pytest.raises(RuntimeError, match="abort_in_callback"):
                batch_materialize_bar_factors(
                    [fresh, pre_existing], batch_size=2,
                    materialize_fn=_materialize, on_factor_materialized=_on_materialized,
                )
            assert seen == [(0, True, True)]
        else:
            batch_materialize_bar_factors(
                [fresh, pre_existing], batch_size=2,
                materialize_fn=_materialize, on_factor_materialized=_on_materialized,
            )
            assert seen == [(0, True, True), (1, True, True)]

        assert fresh.market_bar_grid is None and fresh.market_bars is None
        assert pre_existing.market_bar_grid is original_grid


@pytest.mark.parametrize("fail_second", [False, True])
def test_stage_waits_for_successful_chunk_exit(monkeypatch: pytest.MonkeyPatch, fail_second: bool) -> None:
    """R2 P1-6 (NERE-3727): on_factor_materialized runs only after BatchSharedBarContext exits cleanly in chunk order."""
    from types import SimpleNamespace
    from utils.factor_core import batch_shared_bar_context as batch

    factors = [SimpleNamespace(factor_name=name) for name in ("a", "b")]
    monkeypatch.setattr(batch, "_batch_group_key", lambda *_: ("same-chunk",))
    observed: list[tuple[int, Any, bool]] = []

    def materialize(factor: Any) -> str:
        if fail_second and factor is factors[1]:
            raise RuntimeError("materialization failed")
        factor.market_bar_grid = object()
        return factor.factor_name

    def stage(idx: int, factor: Any, panel: Any) -> None:
        observed.append((idx, batch.get_active_batch_shared_bar_context(), factor.market_bar_grid is not None))

    options = dict(materialize_fn=materialize, on_factor_materialized=stage)
    if fail_second:
        with pytest.raises(RuntimeError, match="materialization failed"):
            batch.batch_materialize_bar_factors(factors, **options)
        assert observed == []
    else:
        batch.batch_materialize_bar_factors(factors, **options)
        assert observed == [(0, None, True), (1, None, True)]
    assert all(getattr(f, "market_bar_grid", None) is None for f in factors)


def test_1d_replay_staging_retains_one_physical_grid(_cn_eq_batch_shared_db: tuple[Path, list[str]]) -> None:
    """R3 P1-1 (NERE-3727): 1d pit_replay factors isolate to 1-factor chunks so staging holds only 1 physical grid."""
    from slots.cn_equity_bars import build_cn_equity_bars
    from utils.factor_core import batch_shared_bar_context as batch

    db, days = _cn_eq_batch_shared_db
    with duckdb.connect(str(db), read_only=True) as conn:
        slot = build_cn_equity_bars(conn, frequency="1d")
        factors = [
            _SharedBarRatioFactor(
                None, name, days[0], days[4], window=w, slot=slot,
                stock_pool=["000001.XSHE", "000002.XSHE"], data_frequency="1d",
                analysis_mode="cross_sectional", slot_execution_mode="pit_replay",
            )
            for name, w in (("a", 2), ("b", 3))
        ]
        seen: list[tuple[int, bool]] = []

        def stage(idx: int, factor: FactorBase, panel: pd.DataFrame) -> None:
            assert factor.market_bar_grid is not None
            assert batch.get_active_batch_shared_bar_context() is None
            live = [
                f.market_bar_grid["close"].to_numpy(copy=False)
                for f in factors
                if getattr(f, "market_bar_grid", None) is not None
            ]
            assert len(live) == 1
            seen.append((idx, all(np.shares_memory(live[0], arr) for arr in live[1:])))

        batch.batch_materialize_bar_factors(factors, force_recalculate=True, on_factor_materialized=stage)
        assert seen == [(0, True), (1, True)]
        assert all(f.market_bar_grid is None and f.market_bars is None for f in factors)


def test_1d_pre_read_cache_hit_staging_flushes_independent_grids(
    _cn_eq_batch_shared_db: tuple[Path, list[str]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R3 P1-1 (NERE-3727): 1d warm pre-read cache hits flush per factor with len(live)==1, 0 _fetch_market_bars, and released grids."""
    from slots.cn_equity_bars import build_cn_equity_bars
    from utils.factor_core import bar_bridge, batch_shared_bar_context as batch
    from utils.market_factor import MarketFactorValueStore
    from utils.market_factor.bridge import save_factor_values

    db, days = _cn_eq_batch_shared_db
    cache_dir = str(tmp_path / "warm_cache")
    with duckdb.connect(str(db), read_only=True) as conn:
        base_slot = build_cn_equity_bars(conn, frequency="1d")
        pinned_slot = replace(
            base_slot,
            slot_config_hash="r4-warm-cfg",
            slot_data_fingerprint=bind_market_db_fingerprint({"snap": "r4_warm"}, slot_market_db_identity(base_slot)),
        )
        # Warm disk pre-read cache for both factors.
        for name, w in (("warm_a", 2), ("warm_b", 3)):
            warm_f = _unlock_one_pass_for_test(_SharedBarRatioFactor(
                None, name, days[0], days[4], window=w, slot=pinned_slot,
                stock_pool=["000001.XSHE", "000002.XSHE"], data_frequency="1d",
                analysis_mode="cross_sectional", cache_dir=cache_dir,
            ))
            warm_f.get_factor_values()

        factors = [
            _unlock_one_pass_for_test(_SharedBarRatioFactor(
                None, name, days[0], days[4], window=w, slot=pinned_slot,
                stock_pool=["000001.XSHE", "000002.XSHE"], data_frequency="1d",
                analysis_mode="cross_sectional", cache_dir=cache_dir,
            ))
            for name, w in (("warm_a", 2), ("warm_b", 3))
        ]
        fetch_calls = 0
        orig_fetch = bar_bridge._fetch_market_bars

        def _count_fetch(self: FactorBase) -> pd.DataFrame:
            nonlocal fetch_calls
            fetch_calls += 1
            return orig_fetch(self)

        monkeypatch.setattr(bar_bridge, "_fetch_market_bars", _count_fetch)
        store = MarketFactorValueStore(tmp_path / "store", write_owner="r4-warm")
        seen: list[tuple[int, int, bool]] = []

        def stage(idx: int, factor: FactorBase, panel: pd.DataFrame) -> None:
            assert factor.last_performance_metrics.get("slot_cache_hit") is True
            assert factor.market_bar_grid is not None
            assert batch.get_active_batch_shared_bar_context() is None
            live = [
                f.market_bar_grid["close"].to_numpy(copy=False)
                for f in factors
                if getattr(f, "market_bar_grid", None) is not None
            ]
            seen.append((idx, len(live), all(np.shares_memory(live[0], arr) for arr in live[1:])))
            save_factor_values(factor, store, factor_values=panel, factor_id=factor.factor_name)

        batch.batch_materialize_bar_factors(factors, force_recalculate=False, on_factor_materialized=stage)
        assert seen == [(0, 1, True), (1, 1, True)]
        assert fetch_calls == 0
        assert store.verify_store()["ok"] is True
        assert all(f.market_bar_grid is None and f.market_bars is None for f in factors)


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


# --- NERE-3706: 5min sparse-safe 3D FP64 Stage-1 tensor reduction tests (S2-1..S2-5) ---

def _make_synthetic_5min_grid(
    sessions: list[str],
    instruments: list[str],
    *,
    bars_by_session: dict[str, int] | None = None,
    price_scales: dict[str, float] | None = None,
    micro_amp: dict[str, float] | None = None,
    seed: int = 3706,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    for s_idx, sid in enumerate(sessions):
        n_bars = (bars_by_session or {}).get(sid, 12)
        base_ts = pd.Timestamp(f"{sid} 01:35:00+00:00")
        times = [base_ts + pd.Timedelta(minutes=5 * b) for b in range(n_bars)]
        for i_idx, inst in enumerate(instruments):
            scale = (price_scales or {}).get(inst, 20.0 + 5.0 * i_idx)
            amp = (micro_amp or {}).get(inst, 0.01 * scale)
            drift = np.cumsum(rng.normal(0.0, amp, size=n_bars))
            opens = scale + drift
            closes = opens + rng.normal(0.0, 0.5 * amp, size=n_bars)
            highs = np.maximum(opens, closes) + np.abs(rng.normal(0.0, 0.25 * amp, size=n_bars))
            lows = np.minimum(opens, closes) - np.abs(rng.normal(0.0, 0.25 * amp, size=n_bars))
            vols = np.abs(rng.normal(1_000.0, 250.0, size=n_bars)) + 50.0
            amts = closes * vols
            for b in range(n_bars):
                rows.append({
                    "timestamp_utc": times[b],
                    "instrument_id": inst,
                    "session_id": sid,
                    "observed": True,
                    "is_complete": True,
                    "open": float(opens[b]),
                    "high": float(highs[b]),
                    "low": float(lows[b]),
                    "close": float(closes[b]),
                    "volume": float(vols[b]),
                    "amount": float(amts[b]),
                })
    df = pd.DataFrame(rows).sort_values(["instrument_id", "timestamp_utc"], kind="mergesort").reset_index(drop=True)
    df.attrs = {"calendar_hash": {"XSHG": "synthetic"}, "meta": {"tags": ["orig"]}}
    return df


class _RichTensorTwoStageFactor:
    """Dual-path (Pandas + 3D FP64 tensor) dimensionless 5min->1d factor for NERE-3706 parity tests."""

    STAGE1_TENSOR_FIELDS = ("open", "close", "volume", "amount")

    def __init__(self, *, enable_tensor: bool = True, dynamic_pool_mode: str = "both", window_days: int = 3) -> None:
        self.ENABLE_STAGE1_TENSOR = enable_tensor
        self.dynamic_pool_mode = dynamic_pool_mode
        self.window_days = window_days
        self._factor_pool_mask_fn = None
        self.session_calls = 0
        self.tensor_calls = 0
        self.last_tensor_view = None

    def reduce_intraday_session(self, bar_chunk: pd.DataFrame) -> pd.DataFrame:
        self.session_calls += 1
        obs = bar_chunk.loc[bar_chunk["observed"]].sort_values(["instrument_id", "timestamp_utc"], kind="mergesort")
        if obs.empty:
            return pd.DataFrame({
                "session_id": pd.Series(dtype=str),
                "instrument_id": pd.Series(dtype=str),
                "intra_ret": pd.Series(dtype=float),
                "close_std": pd.Series(dtype=float),
                "vwap_rel": pd.Series(dtype=float),
                "pv_corr": pd.Series(dtype=float),
            })
        records: list[dict[str, object]] = []
        for (sid, inst), g in obs.groupby(["session_id", "instrument_id"], sort=False):
            op = g["open"].dropna()
            cl = g["close"].dropna()
            vol = g["volume"].dropna()
            amt = g["amount"].dropna()
            intra_ret = float(cl.iloc[-1] / op.iloc[0] - 1.0) if (len(op) > 0 and len(cl) > 0 and op.iloc[0] != 0.0) else np.nan
            c_std = float(cl.std(ddof=1)) if len(cl) >= 2 else np.nan
            v_sum = float(vol.sum()) if len(vol) > 0 else np.nan
            a_sum = float(amt.sum()) if len(amt) > 0 else np.nan
            vwap_rel = float((a_sum / v_sum) / cl.iloc[-1] - 1.0) if (np.isfinite(v_sum) and v_sum > 0.0 and len(cl) > 0 and cl.iloc[-1] != 0.0) else np.nan
            pair = g[["close", "volume"]].dropna()
            pv_corr = float(pair["close"].corr(pair["volume"])) if len(pair) >= 2 else np.nan
            records.append({
                "session_id": str(sid),
                "instrument_id": str(inst),
                "intra_ret": intra_ret,
                "close_std": c_std,
                "vwap_rel": vwap_rel,
                "pv_corr": pv_corr,
            })
        return pd.DataFrame(records)

    def reduce_intraday_tensor(self, tensor_view) -> dict[str, np.ndarray]:
        from utils.slots.intraday_tensor_stage1 import masked_corr, masked_first, masked_last, masked_std, masked_sum

        self.tensor_calls += 1
        self.last_tensor_view = tensor_view
        vm = tensor_view.valid_mask
        o_first = masked_first(tensor_view["open"], vm)
        c_last = masked_last(tensor_view["close"], vm)
        intra_ret = np.where((o_first != 0.0) & np.isfinite(o_first) & np.isfinite(c_last), c_last / o_first - 1.0, np.nan)
        c_std = masked_std(tensor_view["close"], vm, ddof=1)
        v_sum = masked_sum(tensor_view["volume"], vm, min_count=1)
        a_sum = masked_sum(tensor_view["amount"], vm, min_count=1)
        vwap_ok = np.isfinite(v_sum) & (v_sum > 0.0) & np.isfinite(a_sum) & np.isfinite(c_last) & (c_last != 0.0)
        vwap_rel = np.full_like(c_last, np.nan, dtype=np.float64)
        vwap_rel[vwap_ok] = (a_sum[vwap_ok] / v_sum[vwap_ok]) / c_last[vwap_ok] - 1.0
        pv_corr = masked_corr(tensor_view["close"], tensor_view["volume"], vm, min_periods=2)
        return {
            "intra_ret": intra_ret.astype(np.float64, copy=False),
            "close_std": c_std.astype(np.float64, copy=False),
            "vwap_rel": vwap_rel.astype(np.float64, copy=False),
            "pv_corr": pv_corr.astype(np.float64, copy=False),
        }

    def calculate_daily_from_reduced(self, daily_panel: pd.DataFrame) -> pd.DataFrame:
        ordered = daily_panel.sort_values(["instrument_id", "timestamp_utc"], kind="mergesort").copy()
        # In factor-managed dynamic_pool_mode, filter out-of-pool rows before cross-sectional aggregation.
        intra_for_cs = ordered["intra_ret"]
        if self.dynamic_pool_mode == "factor" and callable(self._factor_pool_mask_fn):
            in_pool = np.asarray(self._factor_pool_mask_fn(self, ordered), dtype=bool)
            intra_for_cs = intra_for_cs.where(in_pool)
        cs_mean = intra_for_cs.groupby(ordered["session_id"], sort=False).transform("mean")
        rel_ret = ordered["intra_ret"] - cs_mean
        rolled_ret = rel_ret.groupby(ordered["instrument_id"], sort=False).transform(
            lambda s: s.rolling(self.window_days, min_periods=1).mean()
        )
        # Dimensionless combination (excludes nominal close_std so I7 scale tests can reuse cleanly).
        score = rolled_ret + 0.5 * ordered["vwap_rel"].fillna(0.0).where(ordered["vwap_rel"].notna()) + 0.25 * ordered["pv_corr"].fillna(0.0).where(ordered["pv_corr"].notna())
        return ordered[["timestamp_utc", "instrument_id"]].assign(factor_value=score.to_numpy(dtype=np.float64))


def _materialize_stage1_to_daily(factor: Any, grid: pd.DataFrame, *, pool_mask_fn=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    from utils.contracts.factor_bridge import session_daily_frame
    from utils.factor_core.intraday_streaming import eval_stage2_daily_panel, reduce_stage1_bar_grid

    if getattr(factor, "dynamic_pool_mode", None) == "factor" and hasattr(factor, "_factor_pool_mask_fn"):
        factor._factor_pool_mask_fn = pool_mask_fn
    s1 = reduce_stage1_bar_grid(factor, grid, pool_mask_fn=pool_mask_fn, per_session=True, read_only=True)
    s2 = eval_stage2_daily_panel(factor, s1, pool_mask_fn=pool_mask_fn)
    daily_grid = s1[["timestamp_utc", "instrument_id", "session_id"]]
    return s1, session_daily_frame(s2, daily_grid)


def test_nere3706_s2_1_tensor_fp64_parity_readonly_and_batch_sharing(
    _cn_eq_batch_shared_slot_5m,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NERE-3706 S2-1: FP64 3D tensor parity on extreme scales (1e-4..1e6), writeable=False, FP32 rejection & O(1) batch share."""
    from utils.factor_core.batch_shared_bar_context import batch_materialize_bar_factors
    from utils.factor_core.intraday_streaming import reduce_stage1_bar_grid
    from utils.slots import intraday_tensor_stage1 as ts_mod

    sessions = ["2026-01-05", "2026-01-06", "2026-01-07", "2026-01-08"]
    insts = ["HUGE.XSHG", "TINY.XSHE", "MID.XSHG"]
    grid = _make_synthetic_5min_grid(
        sessions,
        insts,
        price_scales={"HUGE.XSHG": 1e6, "TINY.XSHE": 1e-4, "MID.XSHG": 35.0},
        micro_amp={"HUGE.XSHG": 1e-4, "TINY.XSHE": 1e-6, "MID.XSHG": 0.2},
        seed=101,
    )

    ref_fac = _RichTensorTwoStageFactor(enable_tensor=False)
    ten_fac = _RichTensorTwoStageFactor(enable_tensor=True)
    s1_ref, daily_ref = _materialize_stage1_to_daily(ref_fac, grid)
    s1_ten, daily_ten = _materialize_stage1_to_daily(ten_fac, grid)

    assert ref_fac.session_calls == len(sessions) and ref_fac.tensor_calls == 0
    assert ten_fac.tensor_calls == 1 and ten_fac.session_calls == 0

    for col in ("intra_ret", "close_std", "vwap_rel", "pv_corr"):
        np.testing.assert_array_equal(s1_ten[col].isna().to_numpy(), s1_ref[col].isna().to_numpy())
        valid = s1_ref[col].notna().to_numpy()
        assert valid.any()
        np.testing.assert_allclose(s1_ten[col].to_numpy()[valid], s1_ref[col].to_numpy()[valid], rtol=1e-7, atol=1e-9)

    np.testing.assert_array_equal(daily_ten.isna().to_numpy(), daily_ref.isna().to_numpy())
    fin = daily_ref.notna().to_numpy()
    np.testing.assert_allclose(daily_ten.to_numpy()[fin], daily_ref.to_numpy()[fin], rtol=1e-7, atol=1e-9)

    # Verify strict FP64 dtype + read-only buffers + isolated attrs/fields.
    tv = ten_fac.last_tensor_view
    assert tv is not None
    assert tv.shape == (4, 3, 12)
    for name, arr in tv.fields.items():
        assert arr.dtype == np.float64, name
        assert not arr.flags.writeable, name
    for mask_arr in (tv.in_grid_mask, tv.observed_mask, tv.in_pool_mask, tv.valid_mask, tv.session_in_grid_mask, tv.session_valid_mask, tv.timestamp_ns, tv.session_bar_counts):
        assert not mask_arr.flags.writeable
    with pytest.raises(ValueError, match="read-only"):
        tv["close"][0, 0, 0] = -1.0
    with pytest.raises(TypeError):
        tv.fields["close"] = np.zeros_like(tv["close"])  # type: ignore[index]
    tv.attrs["meta"]["tags"].append("poison")
    assert grid.attrs["meta"]["tags"] == ["orig"]

    # Reject FP32 downgrade outputs (mapping, float32 DataFrame, and boxed object float32 DataFrame).
    class _Fp32Factor(_RichTensorTwoStageFactor):
        def reduce_intraday_tensor(self, tensor_view):
            return {"bad": np.ones((tensor_view.n_sessions, tensor_view.n_instruments), dtype=np.float32)}

    class _BoxedFloat32Factor(_RichTensorTwoStageFactor):
        def reduce_intraday_tensor(self, tensor_view):
            return pd.DataFrame({
                "session_id": [tensor_view.sessions[0]],
                "instrument_id": [tensor_view.instruments[0]],
                "v": pd.Series([np.float32(1.25)], dtype=object),
            })

    with pytest.raises(TypeError, match="float64"):
        reduce_stage1_bar_grid(_Fp32Factor(), grid)
    with pytest.raises(TypeError, match="float64"):
        reduce_stage1_bar_grid(_BoxedFloat32Factor(), grid)

    # End-to-end batch_materialize_bar_factors K-factor sharing builds base tensor O(1) per chunk.
    slot, days = _cn_eq_batch_shared_slot_5m
    win_start, win_end = days[0], days[5]
    batch_insts = ["000001.XSHE", "000002.XSHE"]

    class _BatchTensor5Min(_SharedTwoStage5MinFactor):
        STAGE1_TENSOR_FIELDS = ("open", "close")

        def reduce_intraday_tensor(self, tensor_view):
            o0 = ts_mod.masked_first(tensor_view["open"], tensor_view.valid_mask)
            c1 = ts_mod.masked_last(tensor_view["close"], tensor_view.valid_mask)
            tensor_view.attrs["poison"] = self.factor_name
            return {"intra_ret": np.where(np.isfinite(o0) & np.isfinite(c1) & (o0 != 0.0), c1 / o0 - 1.0, np.nan)}

    common = dict(
        stock_pool=batch_insts, slot=slot,
        data_frequency="5min", output_frequency="1d", analysis_mode="cross_sectional",
        chunk_sessions=3, window_days=2,
    )
    solo_ref = [
        _unlock_intraday_streaming_for_test(_SharedTwoStage5MinFactor(None, f"s21_ref_{i}", win_start, win_end, weight=w, **common))
        for i, w in enumerate((1.0, -0.5, 2.0))
    ]
    exp_panels = [f.get_factor_values() for f in solo_ref]

    build_calls = 0
    orig_build = ts_mod._build_tensor_base

    def _counting_build(*a, **kw):
        nonlocal build_calls
        build_calls += 1
        return orig_build(*a, **kw)

    monkeypatch.setattr("utils.factor_core.batch_shared_bar_context._build_tensor_base", _counting_build)
    batch_facs = [
        _unlock_intraday_streaming_for_test(_BatchTensor5Min(None, f"s21_ten_{i}", win_start, win_end, weight=w, **common))
        for i, w in enumerate((1.0, -0.5, 2.0))
    ]
    batch_res = batch_materialize_bar_factors(batch_facs, batch_size=10)
    # 6 sessions / chunk_sessions=3 -> 2 chunks; 3 factors share 1 tensor build per chunk (= 2 builds, not 6).
    assert build_calls == 2
    for got, exp in zip(batch_res.results, exp_panels, strict=True):
        np.testing.assert_array_equal(got.isna().to_numpy(), exp.isna().to_numpy())
        v = exp.notna().to_numpy()
        np.testing.assert_allclose(got.to_numpy()[v], exp.to_numpy()[v], rtol=1e-7, atol=1e-9)


def test_nere3706_s2_2_i2_irregular_calendar_sparse_and_no_zero_pollution() -> None:
    """NERE-3706 S2-2 (I2): weekend/holiday gaps, half-day, mid-session gaps & suspended stock have 0 ghost bars and 0.0-free parity."""
    # Friday -> Monday (weekend) -> Wednesday (Tuesday holiday), Tuesday omitted, Monday is half-day (6 bars vs 12).
    sessions = ["2026-01-02", "2026-01-05", "2026-01-07", "2026-01-08"]
    insts = ["A.XSHG", "B.XSHE", "C.XSHG"]
    grid = _make_synthetic_5min_grid(
        sessions,
        insts,
        bars_by_session={"2026-01-02": 12, "2026-01-05": 6, "2026-01-07": 12, "2026-01-08": 12},
        seed=202,
    )
    # Poison unobserved rows + drop some mid-session rows completely + suspend C on 2026-01-07.
    mask_unobs = (grid["session_id"] == "2026-01-05") & (grid["instrument_id"] == "B.XSHE") & (grid.groupby(["session_id", "instrument_id"]).cumcount().isin([0, 3, 5]))
    grid.loc[mask_unobs, "observed"] = False
    grid.loc[mask_unobs, ["open", "close", "volume", "amount"]] = 1e9  # must never pollute reduction
    mask_susp = (grid["session_id"] == "2026-01-07") & (grid["instrument_id"] == "C.XSHG")
    grid.loc[mask_susp, "observed"] = False
    grid.loc[mask_susp, ["open", "close", "volume", "amount"]] = np.nan
    # Completely omit two mid-session bars for A on 2026-01-08 (sparse grid without rows).
    drop_rows = (grid["session_id"] == "2026-01-08") & (grid["instrument_id"] == "A.XSHG") & (grid.groupby(["session_id", "instrument_id"]).cumcount().isin([2, 7]))
    grid = grid.loc[~drop_rows].reset_index(drop=True)

    ref_fac = _RichTensorTwoStageFactor(enable_tensor=False)
    ten_fac = _RichTensorTwoStageFactor(enable_tensor=True)
    s1_ref, daily_ref = _materialize_stage1_to_daily(ref_fac, grid)
    s1_ten, daily_ten = _materialize_stage1_to_daily(ten_fac, grid)

    tv = ten_fac.last_tensor_view
    assert tv is not None
    assert list(tv.sessions) == sessions
    assert tv.session_bar_counts.tolist() == [12, 6, 12, 12]
    # Half-day padded tail [1, :, 6:] must be masked & NaN (never 0.0).
    half_idx = tv.sessions.index("2026-01-05")
    assert not tv.in_grid_mask[half_idx, :, 6:].any()
    assert not tv.valid_mask[half_idx, :, 6:].any()
    assert np.isnan(tv["close"][half_idx, :, 6:]).all()
    assert (tv.timestamp_ns[half_idx, 6:] == int(pd.NaT.value)).all()
    # Zero ghost sessions in daily output index.
    assert list(daily_ten.index.strftime("%Y-%m-%d")) == sessions

    for col in ("intra_ret", "close_std", "vwap_rel", "pv_corr"):
        np.testing.assert_array_equal(s1_ten[col].isna().to_numpy(), s1_ref[col].isna().to_numpy())
        v = s1_ref[col].notna().to_numpy()
        np.testing.assert_allclose(s1_ten[col].to_numpy()[v], s1_ref[col].to_numpy()[v], rtol=1e-7, atol=1e-9)
    np.testing.assert_array_equal(daily_ten.isna().to_numpy(), daily_ref.isna().to_numpy())
    fin = daily_ref.notna().to_numpy()
    np.testing.assert_allclose(daily_ten.to_numpy()[fin], daily_ref.to_numpy()[fin], rtol=1e-7, atol=1e-9)


@pytest.mark.parametrize(
    "bad_kind",
    ["duplicate_keys", "cross_session_collision", "non_utc_ts", "missing_field", "unhashable_field", "prepare_slice", "byte_limit"],
)
def test_nere3706_s2_2_fail_closed_fallback_to_pandas(bad_kind: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """NERE-3706 S2-2: invalid/unsafe grids auto fail-closed to Pandas reduce_intraday_session with matching results."""
    from utils.factor_core.intraday_streaming import reduce_stage1_bar_grid
    from utils.slots import intraday_tensor_stage1 as ts_mod
    from utils.slots.intraday_tensor_stage1 import build_intraday_stage1_tensor_view

    grid = _make_synthetic_5min_grid(["2026-01-05", "2026-01-06"], ["A.XSHG", "B.XSHE"], seed=203)
    fac_ten = _RichTensorTwoStageFactor(enable_tensor=True)
    fac_ref = _RichTensorTwoStageFactor(enable_tensor=False)

    if bad_kind == "duplicate_keys":
        bad = pd.concat([grid, grid.iloc[:1]], ignore_index=True)
        assert build_intraday_stage1_tensor_view(bad) is None
        out_ten = reduce_stage1_bar_grid(fac_ten, bad)
        out_ref = reduce_stage1_bar_grid(fac_ref, bad)
        assert fac_ten.tensor_calls == 0 and fac_ten.session_calls == 2
        pd.testing.assert_frame_equal(out_ten, out_ref)
    elif bad_kind == "cross_session_collision":
        # Same (instrument_id, timestamp_utc) assigned to two overlapping sessions.
        bad = grid.copy()
        dup = grid.iloc[:1].copy()
        dup["session_id"] = "2026-01-06"
        bad = pd.concat([bad, dup], ignore_index=True)
        assert build_intraday_stage1_tensor_view(bad) is None
        out_ten = reduce_stage1_bar_grid(fac_ten, bad)
        out_ref = reduce_stage1_bar_grid(fac_ref, bad)
        assert fac_ten.tensor_calls == 0 and fac_ten.session_calls == 2
        pd.testing.assert_frame_equal(out_ten, out_ref)
    elif bad_kind == "non_utc_ts":
        bad = grid.copy()
        bad["timestamp_utc"] = bad["timestamp_utc"].dt.tz_localize(None)
        assert build_intraday_stage1_tensor_view(bad) is None
        out_ten = reduce_stage1_bar_grid(fac_ten, bad)
        out_ref = reduce_stage1_bar_grid(fac_ref, bad)
        assert fac_ten.tensor_calls == 0 and fac_ten.session_calls == 2
        pd.testing.assert_frame_equal(out_ten, out_ref)
    elif bad_kind == "missing_field":
        fac_ten.STAGE1_TENSOR_FIELDS = ("open", "close", "does_not_exist")
        out_ten = reduce_stage1_bar_grid(fac_ten, grid)
        out_ref = reduce_stage1_bar_grid(fac_ref, grid)
        assert fac_ten.tensor_calls == 0 and fac_ten.session_calls == 2
        pd.testing.assert_frame_equal(out_ten, out_ref)
    elif bad_kind == "unhashable_field":
        fac_ten.STAGE1_TENSOR_FIELDS = [["close"]]  # type: ignore[assignment]
        out_ten = reduce_stage1_bar_grid(fac_ten, grid)
        out_ref = reduce_stage1_bar_grid(fac_ref, grid)
        assert fac_ten.tensor_calls == 0 and fac_ten.session_calls == 2
        pd.testing.assert_frame_equal(out_ten, out_ref)
    elif bad_kind == "prepare_slice":
        seen: list[int] = []
        out_ten = reduce_stage1_bar_grid(fac_ten, grid, prepare_slice=lambda df: (seen.append(len(df)), df)[1])
        out_ref = reduce_stage1_bar_grid(fac_ref, grid)
        assert fac_ten.tensor_calls == 0 and len(seen) == 2
        pd.testing.assert_frame_equal(out_ten, out_ref)
    else:
        assert build_intraday_stage1_tensor_view(grid, max_tensor_bytes=64) is None
        orig_build = ts_mod.build_intraday_stage1_tensor_view
        monkeypatch.setattr(
            "utils.factor_core.intraday_streaming.build_intraday_stage1_tensor_view",
            lambda *a, **kw: orig_build(*a, max_tensor_bytes=64, **kw),
        )
        out_ten = reduce_stage1_bar_grid(fac_ten, grid)
        out_ref = reduce_stage1_bar_grid(fac_ref, grid)
        assert fac_ten.tensor_calls == 0 and fac_ten.session_calls == 2
        pd.testing.assert_frame_equal(out_ten, out_ref)


@pytest.mark.parametrize("dynamic_pool_mode", ["both", "raw", "factor"])
def test_nere3706_s2_3_i4_dynamic_pool_reentry_and_halt(dynamic_pool_mode: str) -> None:
    """NERE-3706 S2-3 (I4): [0..4] in-pool, [5..9] out-of-pool/halted (missing/unobs/vol=0), [10..15] re-entry & poison isolation."""
    sessions = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-01-05", periods=16)]
    insts = ["A.XSHG", "B.XSHE", "C.XSHG"]
    base_grid = _make_synthetic_5min_grid(sessions, insts, seed=303)

    # Simulate halt patterns for A during [5..9]: day 6 dropped bars, day 7 observed=False, day 8 volume=0.
    drop_d6 = (base_grid["session_id"] == sessions[6]) & (base_grid["instrument_id"] == "A.XSHG")
    base_grid = base_grid.loc[~drop_d6].reset_index(drop=True)
    m_d7 = (base_grid["session_id"] == sessions[7]) & (base_grid["instrument_id"] == "A.XSHG")
    base_grid.loc[m_d7, "observed"] = False
    base_grid.loc[m_d7, ["open", "close", "volume", "amount"]] = 1e8
    m_d8 = (base_grid["session_id"] == sessions[8]) & (base_grid["instrument_id"] == "A.XSHG")
    base_grid.loc[m_d8, ["volume", "amount"]] = 0.0

    # Poison out-of-pool days 5 & 9 for A in ALL modes (both/raw AND factor) to prove zero cross-sectional pollution of B/C.
    poisoned_grid = base_grid.copy()
    m_oop_raw = poisoned_grid["session_id"].isin([sessions[5], sessions[9]]) & (poisoned_grid["instrument_id"] == "A.XSHG")
    poisoned_grid.loc[m_oop_raw, "close"] *= 2.0
    if dynamic_pool_mode != "factor":
        poisoned_grid.loc[m_oop_raw, ["open", "close", "volume", "amount"]] = 1e8

    oop_sessions = set(sessions[5:10])
    pm_calls = 0

    def _pool_mask_fn(_factor: Any, frame: pd.DataFrame) -> np.ndarray:
        nonlocal pm_calls
        pm_calls += 1
        return ~((frame["instrument_id"] == "A.XSHG") & frame["session_id"].isin(oop_sessions)).to_numpy(dtype=bool)

    def _run(grid_in: pd.DataFrame, *, enable_tensor: bool) -> tuple[_RichTensorTwoStageFactor, pd.DataFrame]:
        fac = _RichTensorTwoStageFactor(enable_tensor=enable_tensor, dynamic_pool_mode=dynamic_pool_mode, window_days=3)
        if dynamic_pool_mode == "factor":
            from utils.contracts.factor_bridge import session_daily_frame
            from utils.factor_core.intraday_streaming import eval_stage2_daily_panel, reduce_stage1_bar_grid

            def _forbid_pm(*_a, **_kw):
                raise AssertionError("pool_mask_fn must not be called in Stage-1 when dynamic_pool_mode=='factor'")

            fac._factor_pool_mask_fn = _pool_mask_fn
            s1 = reduce_stage1_bar_grid(fac, grid_in, pool_mask_fn=_forbid_pm, per_session=True, read_only=True)
            daily = session_daily_frame(eval_stage2_daily_panel(fac, s1, pool_mask_fn=_pool_mask_fn), s1[["timestamp_utc", "instrument_id", "session_id"]])
            return fac, daily
        _, daily = _materialize_stage1_to_daily(fac, grid_in, pool_mask_fn=_pool_mask_fn)
        return fac, daily

    fac_ref, daily_ref = _run(poisoned_grid, enable_tensor=False)
    fac_ten, daily_ten = _run(poisoned_grid, enable_tensor=True)
    fac_base, daily_base = _run(base_grid, enable_tensor=True)

    assert fac_ten.tensor_calls == 1 and fac_ten.session_calls == 0
    assert fac_base.tensor_calls == 1 and fac_base.session_calls == 0
    if dynamic_pool_mode != "factor":
        assert pm_calls > 0
    # A must be NaN throughout out-of-pool [5..9] and finite upon re-entry [10..15].
    oop_dates = pd.DatetimeIndex(sessions[5:10])
    reentry_dates = pd.DatetimeIndex(sessions[10:16])
    assert daily_ten.loc[oop_dates, "A.XSHG"].isna().all()
    assert daily_ten.loc[reentry_dates, "A.XSHG"].notna().all()
    # Poisoning out-of-pool A must not move in-pool members B/C in ANY dynamic_pool_mode.
    pd.testing.assert_frame_equal(daily_ten[["B.XSHE", "C.XSHG"]], daily_base[["B.XSHE", "C.XSHG"]])
    # Exact parity vs per-day Pandas reference across all sessions including re-entry recovery [10..15].
    np.testing.assert_array_equal(daily_ten.isna().to_numpy(), daily_ref.isna().to_numpy())
    fin = daily_ref.notna().to_numpy()
    np.testing.assert_allclose(daily_ten.to_numpy()[fin], daily_ref.to_numpy()[fin], rtol=1e-7, atol=1e-9)


@pytest.mark.parametrize("cutoff_idx", [4, 8])
def test_nere3706_s2_4_i1_prefix_invariance(cutoff_idx: int) -> None:
    """NERE-3706 S2-4 (I1): truncation to T1 and extreme future-bar/pool mutation (t > T1) keep t <= T1 identical."""
    sessions = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-01-05", periods=12)]
    insts = ["A.XSHG", "B.XSHE", "C.XSHG"]
    full_grid = _make_synthetic_5min_grid(sessions, insts, seed=404)
    prefix_sessions = set(sessions[: cutoff_idx + 1])

    trunc_grid = full_grid.loc[full_grid["session_id"].isin(prefix_sessions)].reset_index(drop=True)
    mut_grid = full_grid.copy()
    fut_mask = ~mut_grid["session_id"].isin(prefix_sessions)
    mut_grid.loc[fut_mask, ["open", "high", "low", "close"]] = 1e6
    mut_grid.loc[fut_mask & (mut_grid["instrument_id"] == "B.XSHE"), ["close", "volume"]] = np.nan

    def _pool_base(_f: Any, frame: pd.DataFrame) -> np.ndarray:
        return np.ones(len(frame), dtype=bool)

    def _pool_mut_future(_f: Any, frame: pd.DataFrame) -> np.ndarray:
        # Alter pool membership strictly for t > T1.
        return ~((~frame["session_id"].isin(prefix_sessions)) & (frame["instrument_id"] == "C.XSHG")).to_numpy(dtype=bool)

    fac_full = _RichTensorTwoStageFactor(enable_tensor=True)
    fac_trunc = _RichTensorTwoStageFactor(enable_tensor=True)
    fac_mut = _RichTensorTwoStageFactor(enable_tensor=True)
    s1_full, daily_full = _materialize_stage1_to_daily(fac_full, full_grid, pool_mask_fn=_pool_base)
    s1_trunc, daily_trunc = _materialize_stage1_to_daily(fac_trunc, trunc_grid, pool_mask_fn=_pool_base)
    s1_mut, daily_mut = _materialize_stage1_to_daily(fac_mut, mut_grid, pool_mask_fn=_pool_mut_future)
    for fac in (fac_full, fac_trunc, fac_mut):
        assert fac.tensor_calls == 1 and fac.session_calls == 0

    pref_dates = pd.DatetimeIndex(sessions[: cutoff_idx + 1])
    for s1_other, daily_other in ((s1_trunc, daily_trunc), (s1_mut, daily_mut)):
        s1_a = s1_full.loc[s1_full["session_id"].isin(prefix_sessions)].reset_index(drop=True)
        s1_b = s1_other.loc[s1_other["session_id"].isin(prefix_sessions)].reset_index(drop=True)
        for col in ("intra_ret", "close_std", "vwap_rel", "pv_corr"):
            np.testing.assert_array_equal(s1_b[col].isna().to_numpy(), s1_a[col].isna().to_numpy())
            v = s1_a[col].notna().to_numpy()
            np.testing.assert_allclose(s1_b[col].to_numpy()[v], s1_a[col].to_numpy()[v], rtol=1e-7, atol=1e-9)
        d_a = daily_full.loc[pref_dates]
        d_b = daily_other.loc[pref_dates]
        np.testing.assert_array_equal(d_b.isna().to_numpy(), d_a.isna().to_numpy())
        fin = d_a.notna().to_numpy()
        np.testing.assert_allclose(d_b.to_numpy()[fin], d_a.to_numpy()[fin], rtol=1e-7, atol=1e-9)


@pytest.mark.parametrize("scale_k", [0.01, 3.7, 100.0])
def test_nere3706_s2_5_i7_adjustment_scale_invariance(scale_k: float) -> None:
    """NERE-3706 S2-5 (I7): 3D tensor 5min->1d dimensionless factor is invariant under (P'=k*P, V'=V/k, Amt'=Amt)."""
    sessions = ["2026-01-05", "2026-01-06", "2026-01-07", "2026-01-08", "2026-01-09"]
    insts = ["A.XSHG", "B.XSHE", "C.XSHG"]
    grid = _make_synthetic_5min_grid(
        sessions,
        insts,
        bars_by_session={"2026-01-05": 12, "2026-01-06": 6, "2026-01-07": 12, "2026-01-08": 12, "2026-01-09": 12},
        seed=505,
    )
    scaled = grid.copy()
    for col in ("open", "high", "low", "close"):
        scaled[col] = scaled[col] * scale_k
    scaled["volume"] = scaled["volume"] / scale_k
    # amount = price * volume remains invariant.

    fac_ref = _RichTensorTwoStageFactor(enable_tensor=False)
    fac_base = _RichTensorTwoStageFactor(enable_tensor=True)
    fac_scaled = _RichTensorTwoStageFactor(enable_tensor=True)
    _, daily_ref = _materialize_stage1_to_daily(fac_ref, grid)
    _, daily_base = _materialize_stage1_to_daily(fac_base, grid)
    _, daily_scaled = _materialize_stage1_to_daily(fac_scaled, scaled)
    assert fac_ref.tensor_calls == 0 and fac_ref.session_calls == len(sessions)
    assert fac_base.tensor_calls == 1 and fac_base.session_calls == 0
    assert fac_scaled.tensor_calls == 1 and fac_scaled.session_calls == 0

    for cand in (daily_base, daily_scaled):
        np.testing.assert_array_equal(cand.isna().to_numpy(), daily_ref.isna().to_numpy())
        fin = daily_ref.notna().to_numpy()
        assert fin.any()
        np.testing.assert_allclose(cand.to_numpy()[fin], daily_ref.to_numpy()[fin], rtol=1e-7, atol=1e-9)


def test_nere3706_source_closure_and_side_channel_db_guard() -> None:
    """NERE-3706: intraday_tensor_stage1.py is tracked in READER_SOURCE_DEPENDENCIES and guarded during causal probes."""
    from utils.data_store import (
        _SIDE_CHANNEL_DB_GUARD,
        _SideChannelDbGuardState,
        SideChannelDbReadError,
        check_side_channel_db_guard,
        trusted_framework_db_read,
    )
    from utils.factor_core.cache import READER_SOURCE_DEPENDENCIES
    from utils.factor_core.intraday_streaming import reduce_stage1_bar_grid
    from utils.slots.causal_scope import _ACTIVE_CAUSAL_PROBE_IDS

    assert "slots/intraday_tensor_stage1.py" in READER_SOURCE_DEPENDENCIES

    class _SneakyDbTensorFactor(_RichTensorTwoStageFactor):
        def reduce_intraday_tensor(self, tensor_view):
            check_side_channel_db_guard()
            return super().reduce_intraday_tensor(tensor_view)

    grid = _make_synthetic_5min_grid(["2026-01-05"], ["A.XSHG"], seed=606)
    fac = _SneakyDbTensorFactor(enable_tensor=True)
    guard_state = _SideChannelDbGuardState()
    g_tok = _SIDE_CHANNEL_DB_GUARD.set(guard_state)
    p_tok = _ACTIVE_CAUSAL_PROBE_IDS.set(_ACTIVE_CAUSAL_PROBE_IDS.get() | {id(fac)})
    try:
        with trusted_framework_db_read():
            with pytest.raises(SideChannelDbReadError):
                reduce_stage1_bar_grid(fac, grid)
        assert guard_state.tripped is True
    finally:
        _ACTIVE_CAUSAL_PROBE_IDS.reset(p_tok)
        _SIDE_CHANNEL_DB_GUARD.reset(g_tok)


def test_nere3706_r1_p0_1_tensor_gate_rejects_chunk_dependent_stage1(_cn_eq_batch_shared_db: tuple[Path, list[str]]) -> None:
    """NERE-3706 R1 P0-1 (I1): cold causal gate rejects chunk-size-dependent reduce_intraday_tensor and passes matching tensor."""
    from backtest_and_analysis.evaluation.causal_gate import verify_factor_causality
    from slots.cn_equity_bars import build_cn_equity_bars
    from utils.slots.intraday_tensor_stage1 import masked_first, masked_last

    class ChunkDependent(_SharedTwoStage5MinFactor):
        STAGE1_TENSOR_FIELDS = ("close",)

        def reduce_intraday_session(self, bars: pd.DataFrame) -> pd.DataFrame:
            keys = bars.loc[bars.observed, ["session_id", "instrument_id"]].drop_duplicates()
            return keys.assign(intra_ret=1.0)

        def reduce_intraday_tensor(self, view):
            return {"intra_ret": np.where(view.session_valid_mask, float(view.n_sessions), np.nan)}

    class CleanTensor(_SharedTwoStage5MinFactor):
        STAGE1_TENSOR_FIELDS = ("open", "close")

        def reduce_intraday_tensor(self, view):
            o0 = masked_first(view["open"], view.valid_mask)
            c1 = masked_last(view["close"], view.valid_mask)
            return {"intra_ret": np.where(np.isfinite(o0) & np.isfinite(c1) & (o0 != 0.0), c1 / o0 - 1.0, np.nan)}

    path, days = _cn_eq_batch_shared_db
    with duckdb.connect(str(path), read_only=True) as conn:
        slot = build_cn_equity_bars(conn, frequency="5min", adjustment="none")
        bad = ChunkDependent(
            None, "chunk_dependent", days[0], days[5],
            stock_pool=["000001.XSHE", "000002.XSHE"], slot=slot, data_frequency="5min",
            output_frequency="1d", analysis_mode="cross_sectional", chunk_sessions=2,
            pit_enabled=False, window_days=1,
        )
        verdict_bad = verify_factor_causality(bad, n_pit_samples=1, use_cache=False)
        clean = CleanTensor(
            None, "clean_tensor", days[0], days[5],
            stock_pool=["000001.XSHE", "000002.XSHE"], slot=slot, data_frequency="5min",
            output_frequency="1d", analysis_mode="cross_sectional", chunk_sessions=2,
            pit_enabled=False, window_days=1,
        )
        verdict_clean = verify_factor_causality(clean, n_pit_samples=1, use_cache=False)
    assert verdict_bad.causal_passed is False
    assert verdict_clean.causal_passed is True


def test_nere3706_r1_p0_2_batch_tensor_backing_cannot_change_next_factor(_cn_eq_batch_shared_slot_5m) -> None:
    """NERE-3706 R1/R2 P0-2: shared tensor fields/masks/axes terminate in immutable bytes and cannot be mutated via .base/memoryview."""
    from utils.factor_core.batch_shared_bar_context import batch_materialize_bar_factors
    from utils.slots.intraday_tensor_stage1 import masked_first

    def _assert_immutable_chain(arr: np.ndarray) -> None:
        cur: Any = arr
        while isinstance(cur, (np.ndarray, memoryview)):
            if isinstance(cur, np.ndarray):
                assert not cur.flags.writeable
                with pytest.raises(ValueError):
                    cur.setflags(write=True)
                cur = cur.base
            else:
                assert cur.readonly
                cur = cur.obj
        assert isinstance(cur, bytes)

    class Reader(_SharedTwoStage5MinFactor):
        STAGE1_TENSOR_FIELDS = ("close",)

        def reduce_intraday_tensor(self, view):
            return {"intra_ret": masked_first(view["close"], view.valid_mask)}

    class Normalizer(Reader):
        def reduce_intraday_tensor(self, view):
            for arr in (
                *view.fields.values(),
                view.in_grid_mask,
                view.observed_mask,
                view.in_pool_mask,
                view.valid_mask,
                view.session_in_grid_mask,
                view.session_valid_mask,
                view.timestamp_ns,
                view.session_bar_counts,
                *([view.is_complete_mask] if view.is_complete_mask is not None else []),
            ):
                _assert_immutable_chain(arr)
            backing: Any = view["close"]
            while isinstance(backing, memoryview) or (isinstance(backing, np.ndarray) and backing.base is not None):
                backing = backing.obj if isinstance(backing, memoryview) else backing.base
            if isinstance(backing, np.ndarray) and backing.flags.writeable:
                backing[:] /= 2
            return super().reduce_intraday_tensor(view)

    slot, days = _cn_eq_batch_shared_slot_5m
    opts = dict(
        stock_pool=["000001.XSHE", "000002.XSHE"], slot=slot, data_frequency="5min",
        output_frequency="1d", analysis_mode="cross_sectional", chunk_sessions=2, window_days=1,
    )
    a, b = [
        _unlock_intraday_streaming_for_test(cls(None, name, days[0], days[3], **opts))
        for cls, name in [(Normalizer, "normalizer"), (Reader, "reader")]
    ]
    ref = b.get_factor_values()
    pd.testing.assert_frame_equal(batch_materialize_bar_factors([a, b]).results[1], ref)


def test_nere3706_r1_p1_2_rejects_budget_before_dense_allocation(monkeypatch: pytest.MonkeyPatch) -> None:
    """NERE-3706 R1 P1-2: byte/density budget rejects before allocating any dense (S, B) timestamp grid."""
    from utils.slots import intraday_tensor_stage1 as ts

    days = ["2026-01-05", "2026-01-06"]
    grid = _make_synthetic_5min_grid(days, ["A.XSHG"], bars_by_session={days[1]: 1})
    original = ts.np.full

    def checked_full(shape, *args, **kwargs):
        assert not (isinstance(shape, tuple) and shape == (2, 12))
        return original(shape, *args, **kwargs)

    monkeypatch.setattr(ts.np, "full", checked_full)
    assert ts.build_intraday_stage1_tensor_view(grid, max_tensor_bytes=64) is None


def test_nere3706_r1_p1_4_masked_stats_match_pandas_at_fp64_boundaries() -> None:
    """NERE-3706 R1 P1-4: scale-safe masked_corr/masked_std match Pandas on 1e84/1e200 and non-finite [inf, inf]."""
    from utils.slots.intraday_tensor_stage1 import masked_corr, masked_std

    x = np.array([[[1e84, 2e84, 3e84]]], dtype=np.float64)
    y = 2.0 * x
    x_big = np.array([[[1e200, 2e200, 3e200]]], dtype=np.float64)
    inf = np.array([[[np.inf, np.inf]]], dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        got = masked_corr(x, y, np.ones_like(x, dtype=bool)).item()
        got_big = masked_corr(x_big, 2.0 * x_big, np.ones_like(x_big, dtype=bool)).item()
        std_big = masked_std(x_big, np.ones_like(x_big, dtype=bool)).item()
        std_inf = masked_std(inf, np.ones_like(inf, dtype=bool)).item()
    assert got == pytest.approx(pd.Series(x.ravel()).corr(pd.Series(y.ravel())))
    assert got_big == pytest.approx(1.0)
    assert std_big == pytest.approx(1e200)
    assert np.isnan(std_inf)


# ---------------------------------------------------------------------------
# NERE-3709: Multi-chunk 5min->1d two-stage lockstep cold causal gate (S1b-1..S1b-4)
# ---------------------------------------------------------------------------
def _assert_existing_probe_parity(reference: dict, candidate: dict) -> None:
    """Hard gate A-1 (I1/I4): verify all 3 probes have valid_finite_count > 0 and exact parity."""
    for probe in ("future_factor_probe", "dynamic_pool_out_of_pool_isolation", "dynamic_pool_union_truncation"):
        assert reference[probe]["valid_finite_count"] > 0
        assert candidate[probe] == reference[probe]


def _build_nere3709_s1b1_run(slot, days: list[str], *, end_idx: int, pools: dict[str, list[str]]):
    from backtest_and_analysis.evaluation.causal_gate import batch_verify_factor_causality

    specs = ((2, 1.0), (3, -0.5))
    make = lambda idx: _SharedTwoStage5MinFactor(
        None, f"f{idx}", days[0], days[end_idx],
        slot=slot, data_frequency="5min", output_frequency="1d",
        analysis_mode="cross_sectional", chunk_sessions=2,
        use_dynamic_pool=True, stock_pools_by_period=pools,
        window_days=specs[idx][0], weight=specs[idx][1],
    )
    opts = dict(use_cache=False, n_truncations=1, n_pit_samples=1, seed=42)
    run = batch_verify_factor_causality([make(0), make(1)], batch_size=2, max_entries=2, **opts)
    return run, make, opts


@pytest.fixture(scope="module")
def _nere3709_s1b1_fast_run(_cn_eq_batch_shared_slot_5m):
    slot, days = _cn_eq_batch_shared_slot_5m
    pools = {
        days[0]: ["000001.XSHE", "000002.XSHE"],
        days[2]: ["000001.XSHE"],
        days[3]: ["000001.XSHE", "000002.XSHE"],
    }
    return _build_nere3709_s1b1_run(slot, days, end_idx=4, pools=pools)


@pytest.fixture(scope="module")
def _nere3709_s1b1_run(_cn_eq_batch_shared_slot_5m):
    """Original 7-session / 4-chunk NERE-3709 S1b-1 lockstep fixture (reentry on split day days[4])."""
    slot, days = _cn_eq_batch_shared_slot_5m
    pools = {
        days[0]: ["000001.XSHE", "000002.XSHE"],
        days[2]: ["000001.XSHE"],
        days[4]: ["000001.XSHE", "000002.XSHE"],
    }
    return _build_nere3709_s1b1_run(slot, days, end_idx=6, pools=pools)


@pytest.mark.parametrize("idx", [0, 1])
def test_nere3709_s1b_1_two_stage_lockstep_multi_chunk_sharing_and_parity(
    _nere3709_s1b1_fast_run,
    idx: int,
) -> None:
    """NERE-3709 S1b-1 (R1 P0-3 / I1 / I2 / I4): fast default-suite multi-chunk 5min->1d lockstep sharing & parity (<2s)."""
    from backtest_and_analysis.evaluation.causal_gate import verify_factor_causality

    run, make, opts = _nere3709_s1b1_fast_run
    assert all(r.ok and r.causal_passed for r in run.results)
    assert run.stats["hits"] > 0
    assert run.stats["misses"] <= 4
    assert run.stats["baseline_hits"] > 0
    assert run.stats["evictions"] == 0
    ref = verify_factor_causality(make(idx), **opts)
    assert run.results[idx].semantic_summary() == ref.semantic_summary()
    assert run.results[idx].probe_comparisons == ref.probe_comparisons
    _assert_existing_probe_parity(ref.probe_comparisons, run.results[idx].probe_comparisons)


@pytest.mark.slow
@pytest.mark.parametrize("idx", [0, 1])
def test_nere3709_s1b_1_two_stage_lockstep_four_chunk_parity_slow(
    _cn_eq_batch_shared_slot_5m,
    _nere3709_s1b1_run,
    idx: int,
) -> None:
    """NERE-3709 S1b-1 (slow, 7 sessions / 4 chunks): full 4-chunk lockstep sharing & split-day reentry parity."""
    from backtest_and_analysis.evaluation.causal_gate import verify_factor_causality

    run, make, opts = _nere3709_s1b1_run
    _, days = _cn_eq_batch_shared_slot_5m
    factor = make(0)
    start, end = pd.Timestamp(factor.start_date), pd.Timestamp(factor.end_date)
    sessions = [d for d in days if start <= pd.Timestamp(d) <= end]
    assert len(sessions) >= 7 and (len(sessions) + 1) // 2 == 4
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
            None, name, days[0], days[4], slot=slot, chunk_sessions=2,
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
    _nere3709_s1b1_fast_run,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NERE-3709 R1 P1-2: non-DB lockstep rejections persist and hit disk cache identically to solo verification."""
    from backtest_and_analysis.evaluation import causal_gate as gate

    _, make, opts = _nere3709_s1b1_fast_run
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


@pytest.fixture(scope="module")
def _nere3709_r2_p1_3_cache_cls(tmp_path_factory: pytest.TempPathFactory):
    import inspect
    from _causal_fast_path_gate_helpers import _write_and_load_factor

    base = tmp_path_factory.mktemp("nere3709_p1_3")
    source = "import pandas as pd\nfrom utils.factor_base import FactorBase\n"
    cls, _ = _write_and_load_factor(base / "cache_factor.py", source + inspect.getsource(_SharedTwoStage5MinFactor))
    return cls


@pytest.mark.parametrize("mode", ["solo", "batch"])
def test_nere3709_r2_p1_3_shared_slot_connection_disk_cache_parity(
    _cn_eq_batch_shared_slot_5m,
    _nere3709_r2_p1_3_cache_cls,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    """NERE-3709 R2 P1-3: factors borrowing slot.bar_feed.connection deduplicate source identity and hit disk cache."""
    from backtest_and_analysis.evaluation import causal_gate_cache as cgc
    from backtest_and_analysis.evaluation.causal_gate import batch_verify_factor_causality, verify_factor_causality

    # Keep default suite well under 2s by skipping the full-repo AST source walk while exercising real
    # _resolve_reliable_data_revision, build_causal_gate_cache_key, and on-disk cache write/load.
    monkeypatch.setattr(cgc, "_collect_factor_sources", lambda _f: ({"cache_factor.py": "fixed"}, "fixed_fp"))
    cls = _nere3709_r2_p1_3_cache_cls
    slot, days = _cn_eq_batch_shared_slot_5m
    kwargs = dict(
        slot=slot, data_frequency="5min", output_frequency="1d",
        analysis_mode="cross_sectional", chunk_sessions=2, window_days=1,
        stock_pool=["000001.XSHE", "000002.XSHE"],
    )
    opts = dict(use_cache=True, n_truncations=1, n_pit_samples=1, cache_dir=tmp_path / f"gate_{mode}")
    if mode == "solo":
        cold = verify_factor_causality(cls(slot.bar_feed.connection, "alpha", days[0], days[3], **kwargs), **opts)
        warm = verify_factor_causality(cls(slot.bar_feed.connection, "alpha", days[0], days[3], **kwargs), **opts)
        assert cold.ok and warm.ok
        assert (cold.cache_hit, warm.cache_hit) == (False, True)
    else:
        make_pair = lambda: [
            cls(slot.bar_feed.connection, "alpha", days[0], days[3], weight=1.0, **kwargs),
            cls(slot.bar_feed.connection, "beta", days[0], days[3], weight=-0.5, **kwargs),
        ]
        cold = batch_verify_factor_causality(make_pair(), batch_size=2, max_entries=2, **opts)
        warm = batch_verify_factor_causality(make_pair(), batch_size=2, max_entries=2, **opts)
        assert all(r.ok and not r.cache_hit for r in cold.results)
        assert all(r.ok and r.cache_hit for r in warm.results)


@pytest.mark.slow
def test_nere3709_r2_p1_3_shared_slot_connection_disk_cache_full_closure(
    _cn_eq_batch_shared_slot_5m,
    _nere3709_r2_p1_3_cache_cls,
    tmp_path: Path,
) -> None:
    """NERE-3709 R2 P1-3 (slow): full unmocked AST source-closure disk cache parity for solo & batch."""
    from backtest_and_analysis.evaluation.causal_gate import batch_verify_factor_causality, verify_factor_causality

    cls = _nere3709_r2_p1_3_cache_cls
    slot, days = _cn_eq_batch_shared_slot_5m
    kwargs = dict(
        slot=slot, data_frequency="5min", output_frequency="1d",
        analysis_mode="cross_sectional", chunk_sessions=2,
        stock_pool=["000001.XSHE", "000002.XSHE"],
    )
    solo_opts = dict(use_cache=True, n_truncations=1, n_pit_samples=1, cache_dir=tmp_path / "gate_solo")
    solo_cold = verify_factor_causality(cls(slot.bar_feed.connection, "alpha", days[0], days[6], **kwargs), **solo_opts)
    solo_warm = verify_factor_causality(cls(slot.bar_feed.connection, "alpha", days[0], days[6], **kwargs), **solo_opts)
    assert solo_cold.ok and solo_warm.ok and (solo_cold.cache_hit, solo_warm.cache_hit) == (False, True)

    batch_opts = dict(use_cache=True, n_truncations=1, n_pit_samples=1, cache_dir=tmp_path / "gate_batch")
    make_pair = lambda: [
        cls(slot.bar_feed.connection, "alpha", days[0], days[6], weight=1.0, **kwargs),
        cls(slot.bar_feed.connection, "beta", days[0], days[6], weight=-0.5, **kwargs),
    ]
    batch_cold = batch_verify_factor_causality(make_pair(), batch_size=2, max_entries=2, **batch_opts)
    batch_warm = batch_verify_factor_causality(make_pair(), batch_size=2, max_entries=2, **batch_opts)
    assert all(r.ok and not r.cache_hit for r in batch_cold.results)
    assert all(r.ok and r.cache_hit for r in batch_warm.results)


@pytest.mark.parametrize("vector", ["new_connect", "preheld_swallow"])
def test_nere3709_r2_p0_1_prepare_bindings_side_channel_db_read_blocked(
    _cn_eq_batch_shared_slot_5m,
    vector: str,
) -> None:
    """NERE-3709 R2 P0-1: side-channel DB reads in _slot_execution_bindings fail closed in both solo and batch admission."""
    from backtest_and_analysis.evaluation.causal_gate import batch_verify_factor_causality, verify_factor_causality

    slot, days = _cn_eq_batch_shared_slot_5m
    common = dict(
        stock_pool=["000001.XSHE", "000002.XSHE"],
        slot=slot, data_frequency="5min", output_frequency="1d",
        analysis_mode="cross_sectional", chunk_sessions=2,
    )
    preheld = duckdb.connect(":memory:") if vector == "preheld_swallow" else None
    try:
        class _MaliciousBindingsFactor(_SharedTwoStage5MinFactor):
            def _slot_execution_bindings(self):
                if vector == "new_connect":
                    with duckdb.connect(":memory:") as tmp_conn:
                        tmp_conn.execute("SELECT 1").fetchall()
                else:
                    try:
                        self._secret_conn.execute("SELECT 1").fetchall()
                    except Exception:
                        pass
                return super()._slot_execution_bindings()

        def _make_mal(name: str) -> _MaliciousBindingsFactor:
            fac = _MaliciousBindingsFactor(None, name, days[0], days[6], **common)
            if preheld is not None:
                fac._secret_conn = preheld
            return fac

        opts = dict(use_cache=False, n_truncations=1, n_pit_samples=1, seed=42)
        solo_res = verify_factor_causality(_make_mal("mal_solo"), **opts)
        assert solo_res.ok is False and solo_res.causal_passed is False
        assert solo_res.failure_reason == "unverifiable_side_channel_db_read"

        healthy = _SharedTwoStage5MinFactor(None, "ok", days[0], days[6], **common)
        batch_res = batch_verify_factor_causality([healthy, _make_mal("mal_batch")], batch_size=2, **opts)
        assert batch_res.results[0].ok and batch_res.results[0].causal_passed
        assert batch_res.results[1].ok is False and batch_res.results[1].causal_passed is False
        assert batch_res.results[1].failure_reason == "unverifiable_side_channel_db_read"
    finally:
        if preheld is not None:
            preheld.close()


def test_nere3709_r2_p0_1_lockstep_key_fallback_preserves_tripped_guard(
    _cn_eq_batch_shared_slot_5m,
) -> None:
    """NERE-3709 R2 P0-1: swallowed side-channel DB read during _two_stage_lockstep_key returning None fails closed."""
    from backtest_and_analysis.evaluation.causal_gate import batch_verify_factor_causality

    slot, days = _cn_eq_batch_shared_slot_5m
    common = dict(
        stock_pool=["000001.XSHE", "000002.XSHE"],
        slot=slot, data_frequency="5min", output_frequency="1d",
        analysis_mode="cross_sectional", chunk_sessions=2,
    )

    class _SwallowLockstepKeyFactor(_SharedTwoStage5MinFactor):
        @property
        def intraday_chunk_sessions(self):
            try:
                with duckdb.connect(":memory:") as tmp_conn:
                    tmp_conn.execute("SELECT 1").fetchall()
            except Exception:
                pass
            return -1

    healthy = _SharedTwoStage5MinFactor(None, "ok", days[0], days[6], **common)
    mal = _SwallowLockstepKeyFactor(None, "mal_lk", days[0], days[6], **common)
    out = batch_verify_factor_causality([healthy, mal], batch_size=2, use_cache=False, n_truncations=1, n_pit_samples=1, seed=42)
    assert out.results[0].ok and out.results[0].causal_passed
    assert out.results[1].ok is False and out.results[1].causal_passed is False
    assert out.results[1].failure_reason == "unverifiable_side_channel_db_read"


# ---------------------------------------------------------------------------
# NERE-3726: F2-1..F2-3 (_SafeFrozenFrame zero-copy/MutStr, lockstep _CachedTensorBase & clock hash)
# ---------------------------------------------------------------------------
def test_nere3726_f2_1_safe_frozen_frame_mutstr_list_dict_isolation() -> None:
    """NERE-3726 F2-1: MutStr(str) subclass, list, and dict are flagged mutable and isolated across checkouts."""
    from utils.slots.batch_bar_context import _SafeFrozenFrame

    class _MutStr(str):
        def __new__(cls, val: str, tag: list[str] | None = None):
            obj = super().__new__(cls, val)
            obj.meta = ["orig"] if tag is None else list(tag)
            return obj

        def __deepcopy__(self, memo: dict[int, Any]):
            return _MutStr(str(self), list(self.meta))

    src_ms = _MutStr("000001.XSHE")
    df = pd.DataFrame({
        "mut_str": pd.Series([src_ms, _MutStr("000002.XSHE")], dtype=object),
        "mut_list": pd.Series([[1, 2], [3, 4]], dtype=object),
        "mut_dict": pd.Series([{"k": [10]}, {"k": [20]}], dtype=object),
        "plain_str": pd.Series(["000001.XSHE", "000002.XSHE"], dtype=object),
    })
    frozen = _SafeFrozenFrame.from_dataframe(df)
    mut_flags = {name: hm for name, _, hm in frozen.columns}
    assert mut_flags == {"mut_str": True, "mut_list": True, "mut_dict": True, "plain_str": False}

    # Mutate original source after freeze -> must not affect frozen frame.
    src_ms.meta.append("src_poison")
    df["mut_list"].iloc[0].append(99)
    df["mut_dict"].iloc[0]["k"].append(99)

    for getter in (frozen.checkout, lambda: frozen.slice_checkout(0, 2)):
        c1 = getter()
        c1["mut_str"].iloc[0].meta.append("c1_poison")
        c1["mut_list"].iloc[0].append(777)
        c1["mut_dict"].iloc[0]["k"].append(777)

        c2 = getter()
        assert c2["mut_str"].iloc[0].meta == ["orig"]
        assert c2["mut_list"].iloc[0] == [1, 2]
        assert c2["mut_dict"].iloc[0] == {"k": [10]}


def test_nere3726_f2_2_verified_ro_zero_copy_and_writable_base_fail_closed() -> None:
    """NERE-3726 F2-2 + R1 P1-1/P1-2: verified_ro & bytes-backed reuse; re-enabled external source & external expected grids fail closed."""
    from types import SimpleNamespace as NS
    from backtest_and_analysis.evaluation.batch_causal_gate import BatchSharedCausalGateContext
    from utils.slots.batch_bar_context import _SafeFrozenFrame, _hash_expected_grid_cached

    df = pd.DataFrame({
        "instrument_id": pd.Series(["000001.XSHE", "000002.XSHE", "600000.XSHG"], dtype=object),
        "session_id": pd.Series(["2026-01-05", "2026-01-05", "2026-01-05"], dtype=object),
        "timestamp_utc": pd.to_datetime(
            ["2026-01-05 01:35:00Z", "2026-01-05 01:40:00Z", "2026-01-05 01:45:00Z"],
        ),
        "observed": np.array([True, True, False], dtype=bool),
        "volume": np.array([100.0, 200.0, 300.0], dtype=np.float64),
        "close": np.array([10.0, 20.0, 30.0], dtype=np.float64),
    })
    fr1 = _SafeFrozenFrame.from_dataframe(df)
    verified_ro: dict[int, tuple[Any, bool]] = {}
    for _, data, has_mut in fr1.columns:
        verified_ro[id(data)] = (data, has_mut)
        if isinstance(inner := getattr(data, "_ndarray", None), np.ndarray):
            verified_ro[id(inner)] = (data, has_mut)

    derived = fr1.checkout()
    derived["close"] = derived["close"].to_numpy() * 2.0
    fr2 = _SafeFrozenFrame.from_dataframe(derived, verified_ro=verified_ro)

    c1 = {name: data for name, data, _ in fr1.columns}
    c2 = {name: data for name, data, _ in fr2.columns}
    for col in ("instrument_id", "session_id", "observed", "volume"):
        assert c2[col] is c1[col]
        assert not c2[col].flags.writeable
    assert c2["timestamp_utc"] is c1["timestamp_utc"]
    assert not c2["timestamp_utc"]._ndarray.flags.writeable
    assert c2["close"] is not c1["close"]
    assert not c2["close"].flags.writeable

    # Immutable bytes-backed numeric column can be reused zero-copy without verified_ro.
    bytes_backed = np.frombuffer(np.array([5.0, 6.0], dtype=np.float64).tobytes(), dtype=np.float64)
    fr_bytes = _SafeFrozenFrame.from_dataframe(pd.DataFrame({"close": bytes_backed}, copy=False))
    assert fr_bytes.columns[0][1] is bytes_backed

    # R1 P1-1: unverified external RO array with .base is None must NOT be reused (caller can re-enable writeable).
    source = np.array([5.0, 6.0])
    source.setflags(write=False)
    frozen_src = _SafeFrozenFrame.from_dataframe(pd.DataFrame({"close": source}, copy=False))
    source.setflags(write=True)
    source[0] = 99.0
    source.setflags(write=False)
    assert frozen_src.checkout()["close"].tolist() == [5.0, 6.0]

    # External read-only view over a writable base must NEVER trigger zero-copy reuse.
    writable_base = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    ro_view = writable_base.view()
    ro_view.setflags(write=False)
    ext_df = pd.DataFrame({"x": ro_view}, copy=False)
    fr_ext_plain = _SafeFrozenFrame.from_dataframe(ext_df)
    fr_ext_vro = _SafeFrozenFrame.from_dataframe(ext_df, verified_ro={id(ro_view): (ro_view, False)})
    writable_base[0] = 999.0
    for fr_ext in (fr_ext_plain, fr_ext_vro):
        assert fr_ext.columns[0][1] is not ro_view
        assert not np.shares_memory(fr_ext.columns[0][1], writable_base)
        assert fr_ext.checkout()["x"].to_numpy().tolist() == [1.0, 2.0, 3.0]

    # R1 P1-2: external expected grids are never cached/pinned; updating producer buffer misses bar cache,
    # while context-owned frozen chunk_clock digests are bounded and evicted in lockstep with max_entries.
    slot = NS(slot_id="synthetic", bar_feed=NS(), calendar=NS(calendar_hash="v1"))
    factor = NS(slot=slot, session_view="RTH", source_revision="v1", _frequency_route=NS(frequency=NS(canonical="5min")))
    producer = _SafeFrozenFrame.from_dataframe(pd.DataFrame({
        "instrument_id": ["A", "B"], "session_id": ["2026-01-05"] * 2,
        "timestamp_utc": pd.date_range("2026-01-05", periods=2, freq="5min", tz="UTC"),
    }))
    expected = producer.checkout()
    ids = next(data for name, data, _ in producer.columns if name == "instrument_id")

    def _load(_factor, *, expected, **_kwargs):
        frame = expected.copy()
        return frame, frame, {}

    with BatchSharedCausalGateContext(max_entries=2) as ctx:
        ctx.read_or_load(factor, loader=_load, expected=expected)
        ids.setflags(write=True)
        ids[0] = "C"
        ids.setflags(write=False)
        assert ctx.read_or_load(factor, loader=_load, expected=expected)[1].instrument_id.tolist() == ["C", "B"]
        for k in range(4):
            ext_k = _SafeFrozenFrame.from_dataframe(pd.DataFrame({
                "instrument_id": [f"S{k}", "B"], "session_id": ["2026-01-05"] * 2,
                "timestamp_utc": pd.date_range("2026-01-05", periods=2, freq="5min", tz="UTC"),
            })).checkout()
            ctx.read_or_load(factor, loader=_load, expected=ext_k)
        assert len(ctx._expected_grid_cache) == 0

        # Owned chunk_clock caches digest, rejects column replacement, and evicts alongside _chunk_clock_cache.
        clk0 = ctx.get_or_build_chunk_clock(("k", 0), lambda: df[["instrument_id", "session_id", "timestamp_utc"]].copy())
        assert len(ctx._expected_grid_cache) == 1 and id(clk0) in ctx._expected_grid_cache
        d1 = _hash_expected_grid_cached(clk0, ctx._expected_grid_cache)
        clk0_copy = clk0.copy(deep=False)
        clk0_copy["session_id"] = pd.Series(["2026-01-06"] * 3, dtype=object)
        assert _hash_expected_grid_cached(clk0_copy, ctx._expected_grid_cache) != d1
        ctx.get_or_build_chunk_clock(("k", 1), lambda: df[["instrument_id", "session_id", "timestamp_utc"]].copy())
        ctx.get_or_build_chunk_clock(("k", 2), lambda: df[["instrument_id", "session_id", "timestamp_utc"]].copy())
        assert len(ctx._chunk_clock_cache) == 2 and len(ctx._expected_grid_cache) == 2 and id(clk0) not in ctx._expected_grid_cache


@pytest.fixture(scope="module")
def _nere3726_f2_3_setup(_cn_eq_batch_shared_slot_5m):
    """Module-scoped solo reference runs for NERE-3726 F2-3 so each test case stays well under 2s."""
    from backtest_and_analysis.evaluation.causal_gate import verify_factor_causality
    from utils.slots import intraday_tensor_stage1 as ts_mod

    slot, days = _cn_eq_batch_shared_slot_5m
    win_start, win_end = days[0], days[7]  # 8 sessions -> 4 chunks at chunk_sessions=2
    insts = ["000001.XSHE", "000002.XSHE"]
    pools = {days[0]: insts, days[4]: ["000001.XSHE"], days[6]: insts}

    class _CleanTensorLockstep(_SharedTwoStage5MinFactor):
        STAGE1_TENSOR_FIELDS = ("open", "close")

        def reduce_intraday_tensor(self, view):
            o0 = ts_mod.masked_first(view["open"], view.valid_mask)
            c1 = ts_mod.masked_last(view["close"], view.valid_mask)
            return {"intra_ret": np.where(np.isfinite(o0) & np.isfinite(c1) & (o0 != 0.0), c1 / o0 - 1.0, np.nan)}

    class _ChunkDepTensor(_CleanTensorLockstep):
        def reduce_intraday_tensor(self, view):
            return {"intra_ret": np.where(view.session_valid_mask, float(view.n_sessions), np.nan)}

    common = dict(
        stock_pool=insts, slot=slot, data_frequency="5min", output_frequency="1d",
        analysis_mode="cross_sectional", chunk_sessions=2, window_days=2,
        use_dynamic_pool=True, dynamic_pool_mode="factor", stock_pools_by_period=pools,
    )
    opts = dict(use_cache=False, n_truncations=1, n_pit_samples=1, seed=42)
    solo_a = verify_factor_causality(_CleanTensorLockstep(None, "t_a", win_start, win_end, weight=1.0, **common), **opts)
    solo_b = verify_factor_causality(_CleanTensorLockstep(None, "t_b", win_start, win_end, weight=-0.5, **common), **opts)
    assert solo_a.ok and solo_b.ok
    return _CleanTensorLockstep, _ChunkDepTensor, win_start, win_end, common, opts, solo_a, solo_b


@pytest.mark.parametrize("scenario", ["shared_clean", "mixed_chunk_dependent"])
def test_nere3726_f2_3_lockstep_tensor_base_sharing_clear_and_malicious_rejection(
    _nere3726_f2_3_setup,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
) -> None:
    """NERE-3726 F2-3 (I1/I2/I4): lockstep cold gate shares _CachedTensorBase & clock hash across factors, clears per chunk, rejects ChunkDependent."""
    from backtest_and_analysis.evaluation.batch_causal_gate import BatchSharedCausalGateContext
    from backtest_and_analysis.evaluation.causal_gate import batch_verify_factor_causality
    from test_causal_fast_path_gate_security_and_pools import assert_existing_probe_parity
    from utils.slots import batch_bar_context as bbc_mod
    from utils.slots import intraday_tensor_stage1 as ts_mod

    clean_cls, bad_cls, win_start, win_end, common, opts, solo_a, solo_b = _nere3726_f2_3_setup

    if scenario == "mixed_chunk_dependent":
        mixed = batch_verify_factor_causality(
            [
                clean_cls(None, "mix_clean", win_start, win_end, weight=1.0, **common),
                bad_cls(None, "mix_bad", win_start, win_end, weight=1.0, **common),
            ],
            batch_size=2, max_entries=2, **opts,
        )
        assert mixed.results[0].ok is True and mixed.results[0].causal_passed is True
        assert mixed.results[1].ok is False and mixed.results[1].causal_passed is False
        assert mixed.results[1].failure_reason == "lookahead_stage1_cross_day_leak"
        return

    orig_build = ts_mod._build_tensor_base
    orig_baseline = BatchSharedCausalGateContext.get_or_build_baseline
    orig_hash = bbc_mod._hash_expected_grid
    orig_clear = BatchSharedCausalGateContext.clear
    baseline_grids: list[tuple[str, pd.DataFrame]] = []
    tensor_grids: list[pd.DataFrame] = []
    grid_hashes = 0
    post_clear_sizes: list[tuple[int, int, int]] = []

    def _track_baseline(self_ctx, key, builder):
        bars, grid = orig_baseline(self_ctx, key, builder)
        if "|s1_chunk_v1|" in key and grid["session_id"].nunique() == 2:
            baseline_grids.append((key, grid))
        return bars, grid

    def _track_build(grid, *a, **kw):
        tensor_grids.append(grid)
        return orig_build(grid, *a, **kw)

    def _counting_hash(*a, **kw):
        nonlocal grid_hashes
        grid_hashes += 1
        return orig_hash(*a, **kw)

    def _tracking_clear(self_ctx):
        orig_clear(self_ctx)
        post_clear_sizes.append((
            len(self_ctx._tensor_base_cache),
            len(self_ctx._chunk_clock_cache),
            len(self_ctx._expected_grid_cache),
        ))

    monkeypatch.setattr(BatchSharedCausalGateContext, "get_or_build_baseline", _track_baseline)
    monkeypatch.setattr(ts_mod, "_build_tensor_base", _track_build)
    monkeypatch.setattr(bbc_mod, "_hash_expected_grid", _counting_hash)
    monkeypatch.setattr(BatchSharedCausalGateContext, "clear", _tracking_clear)

    bat = batch_verify_factor_causality(
        [
            clean_cls(None, "t_a", win_start, win_end, weight=1.0, **common),
            clean_cls(None, "t_b", win_start, win_end, weight=-0.5, **common),
        ],
        batch_size=2, max_entries=2, **opts,
    )
    # R1 P1-3: verify exact per-chunk 1x _build_tensor_base across all 4 two-session baseline chunks.
    counts = {
        key: sum(any(k == key and built is frame for k, frame in baseline_grids) for built in tensor_grids)
        for key, _ in baseline_grids
    }
    assert len(counts) == 4 and set(counts.values()) == {1}
    assert grid_hashes == 4
    assert bat.stats["evictions"] == 0 and bat.stats["hits"] == 4 and bat.stats["baseline_hits"] == 4
    assert post_clear_sizes and all(sz == (0, 0, 0) for sz in post_clear_sizes)
    for got, ref in ((bat.results[0], solo_a), (bat.results[1], solo_b)):
        assert got.semantic_summary() == ref.semantic_summary()
        assert_existing_probe_parity(ref.probe_comparisons, got.probe_comparisons)


@pytest.mark.parametrize("caller", ["causal_gate", "batch_shared_bar_context"])
def test_nere3745_cached_tensor_base_omitted_when_none(
    _cn_eq_batch_shared_slot_5m,
    monkeypatch: pytest.MonkeyPatch,
    caller: str,
) -> None:
    """NERE-3745 T2F-3: omit cached_tensor_base kwarg when cached_base is None; forward it when non-None."""
    from types import SimpleNamespace
    from backtest_and_analysis.evaluation.causal_gate import verify_factor_causality
    from utils.factor_core import batch_shared_bar_context as bsbc
    from utils.factor_core import intraday_streaming

    if caller == "causal_gate":
        slot, days = _cn_eq_batch_shared_slot_5m
        orig_reduce = intraday_streaming.reduce_stage1_bar_grid
        calls = 0

        def _legacy_reduce(factor, bar_grid, *, pool_mask_fn=None, per_session=True):
            nonlocal calls
            calls += 1
            return orig_reduce(factor, bar_grid, pool_mask_fn=pool_mask_fn, per_session=per_session)

        monkeypatch.setattr(intraday_streaming, "reduce_stage1_bar_grid", _legacy_reduce)
        fac = _SharedTwoStage5MinFactor(
            None, "legacy_sig_probe", days[0], days[3],
            stock_pool=["000001.XSHE", "000002.XSHE"], slot=slot,
            data_frequency="5min", output_frequency="1d", analysis_mode="cross_sectional",
            chunk_sessions=2, window_days=1,
        )
        verdict = verify_factor_causality(fac, n_truncations=1, n_pit_samples=1, seed=7, use_cache=False)
        assert verdict.ok is True and verdict.causal_passed is True
        assert calls >= 2
        return

    grid = _make_synthetic_5min_grid(["2026-01-05"], ["A.XSHG"])
    seen_kwargs: list[dict[str, Any]] = []

    def _strict_no_kwarg(factor, bar_grid, *, pool_mask_fn=None, per_session=True, read_only=False):
        seen_kwargs.append({"per_session": per_session, "read_only": read_only})
        return pd.DataFrame()

    stub_none = SimpleNamespace(reduce_stage1_bar_grid=_strict_no_kwarg)

    class _TensorStub:
        STAGE1_TENSOR_FIELDS = ("close",)
        def reduce_intraday_tensor(self, view): return {}

    monkeypatch.setattr(bsbc, "_build_tensor_base", lambda *a, **kw: None)
    bsbc._reduce_frozen_chunk(_TensorStub(), grid, None, stub_none, chunk_tensors={}, cache_key="k_none")
    assert len(seen_kwargs) == 1

    sentinel = object()
    got_cached: list[Any] = []
    stub_hit = SimpleNamespace(
        reduce_stage1_bar_grid=lambda factor, bar_grid, **kw: (got_cached.append(kw.get("cached_tensor_base")), pd.DataFrame())[1],
    )
    monkeypatch.setattr(bsbc, "_build_tensor_base", lambda *a, **kw: sentinel)
    bsbc._reduce_frozen_chunk(_TensorStub(), grid, None, stub_hit, chunk_tensors={}, cache_key="k_hit")
    assert got_cached == [sentinel]


# ---------------------------------------------------------------------------
# NERE-3751: Gate 2 R1 remediation (CB-1, CB-3, CB-5)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("chunk_sessions", [1, 2])
@pytest.mark.parametrize("mode", ["solo", "batch"])
def test_nere3751_cb1_single_session_and_tail_chunk_tensor_gate_parity(
    _cn_eq_batch_shared_slot_5m,
    chunk_sessions: int,
    mode: str,
) -> None:
    """NERE-3751 G2A-1 (CB-1 / I1): single-session chunks and [2,2,1] tail chunks cross-check tensor vs Pandas."""
    from backtest_and_analysis.evaluation.causal_gate import batch_verify_factor_causality, verify_factor_causality
    from utils.slots.intraday_tensor_stage1 import masked_first, masked_last

    class _CleanTensor(_SharedTwoStage5MinFactor):
        STAGE1_TENSOR_FIELDS = ("open", "close")

        def reduce_intraday_tensor(self, view):
            o0 = masked_first(view["open"], view.valid_mask)
            c1 = masked_last(view["close"], view.valid_mask)
            return {"intra_ret": np.where(np.isfinite(o0) & np.isfinite(c1) & (o0 != 0.0), c1 / o0 - 1.0, np.nan)}

    class _SingleSessionDivergentTensor(_CleanTensor):
        def reduce_intraday_tensor(self, view):
            out = super().reduce_intraday_tensor(view)
            if view.n_sessions == 1:
                out = {"intra_ret": np.where(view.session_valid_mask, out["intra_ret"] + 10.0, np.nan)}
            return out

    slot, days = _cn_eq_batch_shared_slot_5m
    common = dict(
        stock_pool=["000001.XSHE", "000002.XSHE"], slot=slot,
        data_frequency="5min", output_frequency="1d", analysis_mode="cross_sectional",
        chunk_sessions=chunk_sessions, pit_enabled=False, window_days=1,
    )
    opts = dict(use_cache=False, n_truncations=1, n_pit_samples=1, seed=42)
    clean = _CleanTensor(None, "clean_cb1", days[0], days[4], **common)
    bad = _SingleSessionDivergentTensor(None, "bad_cb1", days[0], days[4], **common)
    if mode == "solo":
        v_bad = verify_factor_causality(bad, **opts)
        v_clean = verify_factor_causality(clean, **opts)
        assert v_bad.ok is False and v_bad.causal_passed is False
        assert v_bad.failure_reason == "lookahead_stage1_cross_day_leak"
        assert v_clean.ok is True and v_clean.causal_passed is True
    else:
        bat = batch_verify_factor_causality([clean, bad], batch_size=2, max_entries=2, **opts)
        assert bat.results[0].ok is True and bat.results[0].causal_passed is True
        assert bat.results[1].ok is False and bat.results[1].causal_passed is False
        assert bat.results[1].failure_reason == "lookahead_stage1_cross_day_leak"


@pytest.mark.parametrize("use_dynamic_pool", [False, True])
def test_nere3751_cb3_shared_tensor_view_shape_isolation(
    _cn_eq_batch_shared_slot_5m,
    use_dynamic_pool: bool,
) -> None:
    """NERE-3751 G2A-2 (CB-3 / I1 / I4): mutating ndarray.shape on shared tensor view cannot corrupt peer factors."""
    from backtest_and_analysis.evaluation.causal_gate import batch_verify_factor_causality, verify_factor_causality
    from utils.factor_core.batch_shared_bar_context import batch_materialize_bar_factors
    from utils.slots.intraday_tensor_stage1 import masked_first, masked_last

    class _CleanReader(_SharedTwoStage5MinFactor):
        STAGE1_TENSOR_FIELDS = ("open", "close")

        def reduce_intraday_tensor(self, view):
            o0 = masked_first(view["open"], view.valid_mask)
            c1 = masked_last(view["close"], view.valid_mask)
            return {"intra_ret": np.where(np.isfinite(o0) & np.isfinite(c1) & (o0 != 0.0), c1 / o0 - 1.0, np.nan)}

    class _ShapeMutator(_CleanReader):
        def reduce_intraday_tensor(self, view):
            out = super().reduce_intraday_tensor(view)
            view["close"].shape = (view["close"].size,)
            view.valid_mask.shape = (view.valid_mask.size,)
            view.timestamp_ns.shape = (view.timestamp_ns.size,)
            return out

    slot, days = _cn_eq_batch_shared_slot_5m
    pools = {days[0]: ["000001.XSHE", "000002.XSHE"], days[2]: ["000001.XSHE"]}
    common: dict[str, Any] = dict(
        stock_pool=["000001.XSHE", "000002.XSHE"], slot=slot,
        data_frequency="5min", output_frequency="1d", analysis_mode="cross_sectional",
        chunk_sessions=2, pit_enabled=False, window_days=1,
    )
    if use_dynamic_pool:
        common.update(use_dynamic_pool=True, dynamic_pool_mode="both", stock_pools_by_period=pools)

    # 1. Cold causal gate batch isolation
    opts = dict(use_cache=False, n_truncations=1, n_pit_samples=1, seed=42)
    solo_ref = verify_factor_causality(_CleanReader(None, "peer_b", days[0], days[3], **common), **opts)
    bat_gate = batch_verify_factor_causality(
        [
            _ShapeMutator(None, "mut_a", days[0], days[3], **common),
            _CleanReader(None, "peer_b", days[0], days[3], **common),
        ],
        batch_size=2, max_entries=2, **opts,
    )
    assert solo_ref.ok and bat_gate.results[0].ok and bat_gate.results[1].ok
    assert bat_gate.results[1].semantic_summary() == solo_ref.semantic_summary()

    # 2. Warm batch_materialize_bar_factors isolation
    mut_u = _unlock_intraday_streaming_for_test(_ShapeMutator(None, "mut_a", days[0], days[3], **common))
    peer_u = _unlock_intraday_streaming_for_test(_CleanReader(None, "peer_b", days[0], days[3], **common))
    solo_u = _unlock_intraday_streaming_for_test(_CleanReader(None, "peer_b", days[0], days[3], **common))
    ref_mat = solo_u.get_factor_values()
    bat_mat = batch_materialize_bar_factors([mut_u, peer_u], batch_size=2)
    pd.testing.assert_frame_equal(bat_mat.results[1], ref_mat)


@pytest.mark.parametrize(
    ("flow", "mask"),
    [
        ([1e16, 1.0, 1.0, -1e16], [True, True, True, True]),
        ([1.0, 1e16, -1e16, 1.0], [True, True, True, True]),
        ([1e308, 1e308, -1e308, -1e308, 1.0, 1.0, 1.0, 1.0], [True] * 8),
        ([1e308, 1e308, 1.0], [True, True, True]),
        ([1e308, 1e308, 0.0, np.nan], [True, True, False, False]),
        ([1.0, np.inf, 2.0, 3.0], [True] * 4),
        ([np.inf, 1e308, 1e308, 1.0], [True] * 4),
        ([1e308, 1e308, np.inf, 1.0], [True] * 4),
        ([np.inf, -np.inf, 1.0], [True] * 3),
    ],
    ids=[
        "cancel_lead_1e16",
        "cancel_mid_1e16",
        "finite_overflow_cancel",
        "finite_overflow_pos",
        "finite_overflow_masked_tail",
        "true_pos_inf",
        "overflow_after_true_inf",
        "true_inf_after_overflow",
        "true_pos_neg_inf",
    ],
)
def test_nere3751_cb5_masked_sum_mean_compensated_and_no_inf_warnings(
    flow: list[float],
    mask: list[bool],
) -> None:
    """NERE-3751 G2A-3 / R1 P1-1 (CB-5): Kahan compensated masked_sum/masked_mean match Pandas across cancellation, finite overflow, and +/-inf with zero RuntimeWarning."""
    import warnings
    from utils.slots.intraday_tensor_stage1 import masked_corr, masked_mean, masked_std, masked_sum

    values = np.array([[flow]], dtype=np.float64)
    valid = np.array([[mask]], dtype=bool)
    active_vals = [v for v, m in zip(flow, mask, strict=True) if m and not np.isnan(v)]
    reference = pd.Series(active_vals, dtype=np.float64).groupby([0] * len(active_vals))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        got_sum = masked_sum(values, valid, min_count=1).item()
        got_mean = masked_mean(values, valid, min_count=1).item()
        _ = masked_std(values, valid)
        _ = masked_corr(values, values, valid)
    runtime_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert runtime_warns == [], [str(w.message) for w in runtime_warns]
    np.testing.assert_allclose(got_sum, reference.sum(min_count=1).item(), rtol=1e-7, atol=1e-9, equal_nan=True)
    np.testing.assert_allclose(got_mean, reference.mean().item(), rtol=1e-7, atol=1e-9, equal_nan=True)
    if flow == [1e16, 1.0, 1.0, -1e16]:
        assert got_sum == 2.0 and got_mean == 0.5
