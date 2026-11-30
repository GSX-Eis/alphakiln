"""Contracts for immutable-slot PIT slicing, batched SQL reads, and causal gate speedups."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import time

import duckdb, numpy as np, pandas as pd, pytest

from slots import build_slot_from_config
from slots.declarative.slot import DeclarativeBarFeed
from test_slot_pit_replay_fast_path import _build_minute_declarative_slot
from tools.agent_harness.causal_gate import verify_factor_causality
from utils.factor_base import FactorBase
from utils.factor_core import bar_bridge, slot_execution_mode
from utils.market_db.profile import load_market_db_profile_yaml
from utils.market_db.storage import _create_profile_table
from utils.session_calendar import SessionCalendar
from utils.slots import InstrumentSpec, MarketSlot, ProviderConfig, load_slot_config
from utils.time_axis import BarSchedule


def _build_duckdb_slot(
    tmp_path: Path, *, start: str = "2024-01-02", end: str = "2024-01-19",
    instruments: tuple[str, ...] = ("AGRIC_VW.KFDL", "FOOD_VW.KFDL", "SODA_VW.KFDL"),
    stored: tuple[str, ...] | None = None, with_nan: bool = False,
) -> MarketSlot:
    profile = load_market_db_profile_yaml("config/market_databases/kf_us_portfolios_v1.yaml")
    slot_cfg = load_slot_config("config/market_slots/kf_us_portfolios_v1/kf_us_portfolios_v1_1d.yaml")
    active = instruments if stored is None else stored
    cal = SessionCalendar("XNYS", start, end)
    sched = BarSchedule(cal, "1d")
    ts_utc = pd.DatetimeIndex([sched.for_session(d.strftime("%Y-%m-%d"))["start_utc"].iloc[0] for d in cal.sessions()]).to_numpy()
    n_days = len(ts_utc)
    prices = 100.0 * np.exp(np.cumsum(np.random.default_rng(7).normal(0.0005, 0.015, size=(n_days, len(active))), axis=0))
    if with_nan and n_days >= 5:
        prices[4, 0] = np.nan
    db_path = tmp_path / "kf_test.duckdb"
    frame = pd.DataFrame({
        "timestamp_utc": np.tile(ts_utc, len(active)), "instrument_id": np.repeat(list(active), n_days),
        "open": prices.T.ravel(), "high": prices.T.ravel(), "low": prices.T.ravel(),
        "close": prices.T.ravel(), "volume": np.ones(n_days * len(active)),
    })
    with duckdb.connect(str(db_path)) as conn:
        _create_profile_table(conn, profile)
        conn.from_df(frame).create("public_bars_1d")
    cfg = replace(
        slot_cfg,
        calendar=replace(slot_cfg.calendar, options={**slot_cfg.calendar.options, "start": start, "end": end}),
        bar_feed=ProviderConfig("duckdb_table", {**slot_cfg.bar_feed.options, "path": db_path.name}),
        universe=ProviderConfig("static", {**slot_cfg.universe.options, "instruments": {i: {"asset_class": "portfolio", "currency": "USD"} for i in instruments}}),
    )
    return build_slot_from_config(cfg, base_dir=tmp_path)


class _MomBarFactor(FactorBase):
    CAUSAL_VECTORIZED = True
    def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
        ordered = data.sort_values(["instrument_id", "timestamp_utc"])
        vals = ordered.groupby("instrument_id", sort=False)["close"].pct_change(3, fill_method=None)
        return ordered[["timestamp_utc", "instrument_id"]].assign(factor_value=vals.reindex(data.index))


class _MomPanelFactor(FactorBase):
    CAUSAL_VECTORIZED = True
    def _get_raw_data_for_factor(self) -> pd.DataFrame: return self._fetch_raw_data(["close"], table_name="price_data")
    def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
        return data.pivot(index="date", columns="code", values="close").sort_index().pct_change(3, fill_method=None)


@pytest.mark.parametrize("analysis_mode", ["cross_sectional", None], ids=["bar_grid", "panel"])
def test_immutable_pit_replay_matches_per_cutoff_db_reference_zero_drift(tmp_path: Path, analysis_mode: str | None) -> None:
    """B-C1: Immutable 1-shot PIT slicing matches per-cutoff DB re-reads with 0.0 drift."""
    slot = _build_duckdb_slot(tmp_path, with_nan=True)
    instruments = ["AGRIC_VW.KFDL", "FOOD_VW.KFDL", "SODA_VW.KFDL"]
    calls, ref_calls, orig_read = 0, 0, slot.bar_feed.read_signal_bars
    def count_imm(*a, **kw): nonlocal calls; calls += 1; return orig_read(*a, **kw)
    slot.bar_feed.read_signal_bars = count_imm
    cls = _MomBarFactor if analysis_mode is not None else _MomPanelFactor
    imm = cls(None, "imm", "2024-01-02", "2024-01-19", stock_pool=instruments, slot=slot,
              data_frequency="1d", analysis_mode=analysis_mode, slot_execution_mode="pit_replay")
    imm_panel = imm.get_factor_values()
    assert calls == 1

    class _PerCutoffFeed:
        has_historical_revision = True
        def __getattr__(self, name): return getattr(slot.bar_feed, name)
        def read_execution_bars(self, *a, **kw): return slot.bar_feed.read_execution_bars(*a, **kw)
        def read_signal_bars(self, *a, **kw): nonlocal ref_calls; ref_calls += 1; return orig_read(*a, **kw)

    ref_panel = cls(None, "ref", "2024-01-02", "2024-01-19", stock_pool=instruments,
                    slot=replace(slot, bar_feed=_PerCutoffFeed()), data_frequency="1d",
                    analysis_mode=analysis_mode, slot_execution_mode="pit_replay").get_factor_values()
    assert ref_calls == len(imm._slot_clock()["signal_available_at"].unique())
    pd.testing.assert_frame_equal(imm_panel, ref_panel, check_exact=False, rtol=0.0, atol=0.0)
    np.testing.assert_array_equal(imm_panel.isna(), ref_panel.isna())


def test_causal_gate_single_read_catches_lookahead_and_inplace_mutation(tmp_path: Path) -> None:
    """B-C2: Single-read causal_gate rejects shift(-1) and in-place DataFrame/attrs tampering."""
    slot = _build_minute_declarative_slot(tmp_path, days=("2026-01-05", "2026-01-06"), frequency="60min", with_gaps_and_nans=True)
    instruments, seen_attrs = ["BTC-USD", "ETH-USD"], []

    class _ShiftFuture(FactorBase):
        CAUSAL_VECTORIZED = True
        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            ordered = data.sort_values(["instrument_id", "timestamp_utc"])
            return ordered[["timestamp_utc", "instrument_id"]].assign(factor_value=ordered.groupby("instrument_id", sort=False)["close"].shift(-1).reindex(data.index))

    class _InPlaceTamper(FactorBase):
        CAUSAL_VECTORIZED = True
        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            end_attr = pd.Timestamp(data.attrs["raw_coverage_end_utc"]).timestamp()
            data.attrs["tampered"] = True
            data.iloc[0, data.columns.get_loc("close")] = -999.0
            return data[["timestamp_utc", "instrument_id"]].assign(factor_value=end_attr)

    class _CausalGood(FactorBase):
        CAUSAL_VECTORIZED = True
        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            return data[["timestamp_utc", "instrument_id"]].assign(factor_value=self.session_rolling(data, "close", 3, min_periods=1, within_session=False))

    class _AttrsProbe(FactorBase):
        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            seen_attrs.append((pd.Timestamp(data.attrs["raw_coverage_end_utc"]), pd.Timestamp(data["timestamp_utc"].max()), bool(data.attrs.get("tamper_flag", False))))
            data.attrs["tamper_flag"] = True; data["close"] = -1.0
            return data[["timestamp_utc", "instrument_id"]].assign(factor_value=1.0)

    calls, orig_read = 0, slot.bar_feed.read_signal_bars
    def counted(*a, **kw): nonlocal calls; calls += 1; return orig_read(*a, **kw)
    slot.bar_feed.read_signal_bars = counted
    for bad_cls in (_ShiftFuture, _InPlaceTamper):
        calls = 0
        gate = verify_factor_causality(bad_cls(None, "bad", "2026-01-05", "2026-01-06", stock_pool=instruments, slot=slot, data_frequency="60min", analysis_mode="time_series"), n_truncations=3, n_pit_samples=4, on_failure="reject")
        assert gate.ok is False and gate.causal_passed is False and gate.status == "failed_rejected" and calls == 1

    _AttrsProbe(None, "probe", "2026-01-05", "2026-01-06", stock_pool=instruments, slot=slot, data_frequency="60min", analysis_mode="time_series", slot_execution_mode="pit_replay").get_factor_values()
    assert seen_attrs and all(end_ts <= max_ts and not saw for end_ts, max_ts, saw in seen_attrs)
    calls = 0
    gate_ok = verify_factor_causality(_CausalGood(None, "good", "2026-01-05", "2026-01-06", stock_pool=instruments, slot=slot, data_frequency="60min", analysis_mode="time_series"), n_truncations=3, n_pit_samples=4)
    assert gate_ok.ok is True and gate_ok.resolved_mode == "vectorized" and calls == 1


def test_mutable_slot_with_historical_revision_reads_per_cutoff(tmp_path: Path) -> None:
    """B-C3: Mutable slot (has_revision=True) re-queries per cutoff and reflects as_of revisions."""
    base = _build_duckdb_slot(tmp_path, start="2024-01-02", end="2024-01-08", instruments=("AGRIC_VW.KFDL",))
    orig_read, cal = base.bar_feed.read_signal_bars, SessionCalendar("XNYS", "2024-01-02", "2024-01-08")
    sessions, seen_cutoffs = cal.sessions(), []
    rev_cutoff = cal.session_on(sessions[2]).segments[-1][1]

    class _RevisingFeed:
        has_historical_revision = True
        def __getattr__(self, name): return getattr(base.bar_feed, name)
        def read_execution_bars(self, *a, **kw): return base.bar_feed.read_execution_bars(*a, **kw)
        def read_signal_bars(self, instruments, frequency, *, start_utc, end_utc, as_of_utc):
            seen_cutoffs.append(pd.Timestamp(as_of_utc))
            df = orig_read(instruments, frequency, start_utc=start_utc, end_utc=end_utc, as_of_utc=as_of_utc).copy()
            if pd.Timestamp(as_of_utc) >= rev_cutoff and not df.empty:
                df["close"] = df["close"] + 500.0
            return df

    class _CloseEcho(FactorBase):
        CAUSAL_VECTORIZED = True
        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            return data[["timestamp_utc", "instrument_id"]].assign(factor_value=data["close"])

    factor = _CloseEcho(None, "rev", "2024-01-02", "2024-01-08", stock_pool=["AGRIC_VW.KFDL"],
                        slot=replace(base, bar_feed=_RevisingFeed()), data_frequency="1d", analysis_mode="time_series")
    assert slot_execution_mode.slot_has_historical_revision(factor)[0] is True
    assert verify_factor_causality(factor).status == "blocked_historical_revision"
    seen_cutoffs.clear()
    panel = factor.get_factor_values()
    assert factor.last_slot_execution_mode == "pit_replay" and len(seen_cutoffs) == len(sessions)
    assert panel.iloc[0, 0] < 200.0 and panel.iloc[2, 0] > 500.0


def test_read_slot_bars_batches_sql_and_matches_single_instrument_reads(tmp_path: Path) -> None:
    """B-C4: _read_slot_bars batches shared (calendar, start, end, cutoff, strategy) into O(1) SQL calls."""
    instruments = ("AGRIC_VW.KFDL", "FOOD_VW.KFDL", "SODA_VW.KFDL", "MISSING_VW.KFDL")
    slot = _build_duckdb_slot(tmp_path, instruments=instruments, stored=("AGRIC_VW.KFDL", "FOOD_VW.KFDL", "SODA_VW.KFDL"))
    sig_calls, exec_calls, orig_sig, orig_exec = 0, 0, slot.bar_feed.read_signal_bars, slot.bar_feed.read_execution_bars
    def count_sig(*a, **kw): nonlocal sig_calls; sig_calls += 1; return orig_sig(*a, **kw)
    def count_exec(*a, **kw): nonlocal exec_calls; exec_calls += 1; return orig_exec(*a, **kw)
    slot.bar_feed.read_signal_bars, slot.bar_feed.read_execution_bars = count_sig, count_exec

    multi = _MomBarFactor(None, "multi", "2024-01-02", "2024-01-19", stock_pool=list(instruments), slot=slot, data_frequency="1d", analysis_mode="cross_sectional")
    bars_b, grid_b, _ = bar_bridge._read_slot_bars(multi)
    exec_b, exec_grid_b, _ = bar_bridge._read_slot_bars(multi, execution=True)
    assert sig_calls == 1 and exec_calls == 1
    singles = [bar_bridge._read_slot_bars(_MomBarFactor(None, f"s_{i}", "2024-01-02", "2024-01-19", stock_pool=[i], slot=slot, data_frequency="1d", analysis_mode="cross_sectional")) for i in instruments]
    pd.testing.assert_frame_equal(bars_b, pd.concat([b for b, _, _ in singles], ignore_index=True))
    pd.testing.assert_frame_equal(grid_b, pd.concat([g for _, g, _ in singles], ignore_index=True).sort_values(["instrument_id", "timestamp_utc"]).reset_index(drop=True))
    assert list(exec_b.columns) == list(bars_b.columns) and exec_grid_b.shape == grid_b.shape
    sig_calls = 0
    eb, eg, _ = bar_bridge._read_slot_bars(multi, expected=multi._slot_clock().iloc[:0])
    assert sig_calls == 0 and eb.empty and eg.empty


@pytest.mark.parametrize("requested_mode", ["auto", "vectorized"])
def test_unverified_auto_fallback_warns_once_with_verify_guidance(tmp_path: Path, caplog, requested_mode: str) -> None:
    """Req 3 / B4: auto and vectorized fallbacks to unverified_factor_causality warn once with guidance."""
    slot = _build_duckdb_slot(tmp_path, start="2024-01-02", end="2024-01-08", instruments=("AGRIC_VW.KFDL",))
    class _Unverified(FactorBase):
        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame: return data[["timestamp_utc", "instrument_id"]].assign(factor_value=data["close"])
    factor = _Unverified(None, "unv", "2024-01-02", "2024-01-08", stock_pool=["AGRIC_VW.KFDL"], slot=slot, data_frequency="1d", analysis_mode="time_series", slot_execution_mode=requested_mode)
    with caplog.at_level("WARNING"):
        for _ in range(2):
            assert slot_execution_mode.resolve_slot_execution_mode(factor, FactorBase, requested_mode=requested_mode, bar_grid=False) == ("pit_replay", "fallback_pit_replay:unverified_factor_causality")
        factor.get_factor_values()
    warnings = [r.message for r in caplog.records if "verify_factor_causality" in r.message and "vectorized" in r.message]
    assert len(warnings) == 1
    if requested_mode == "vectorized":
        assert "Slot execution mode vectorized blocked" in warnings[0]


def test_panel_raw_hook_isolation_and_attrs_preserved(tmp_path: Path) -> None:
    """B1/B2a: Panel _get_raw_data_for_factor runs fresh per cutoff with full attrs & object parity in 1 SQL call."""
    slot = _build_duckdb_slot(tmp_path, start="2024-01-02", end="2024-01-08")
    calls, orig_read = 0, slot.bar_feed.read_signal_bars
    def counted(*a, **kw): nonlocal calls; calls += 1; return orig_read(*a, **kw)
    slot.bar_feed.read_signal_bars = counted
    class _DeMeanLookahead(FactorBase):
        CAUSAL_VECTORIZED = True
        def _get_raw_data_for_factor(self): d = self._fetch_raw_data(["close"], table_name="price_data"); return d.assign(close=d["close"] - d["close"].mean())
        def calculate_factor(self, data): return data.pivot(index="date", columns="code", values="close").sort_index()
    gate = verify_factor_causality(_DeMeanLookahead(None, "dm", "2024-01-02", "2024-01-08", stock_pool=["AGRIC_VW.KFDL", "FOOD_VW.KFDL"], slot=slot, data_frequency="1d"), n_truncations=3, n_pit_samples=3, on_failure="reject")
    assert gate.ok is False and gate.causal_passed is False and calls == 1
    keys = ("raw_coverage_start_utc", "raw_coverage_end_utc", "raw_coverage_by_instrument", "raw_coverage_by_key", "calendar_hash", "session_view", "instrument_metadata")
    fast_attrs, ref_attrs = [], []
    class _MutableBagAndAttrs(FactorBase):
        def __init__(self, *a, bucket, **kw): self._bucket = bucket; super().__init__(*a, **kw)
        def _get_raw_data_for_factor(self): d = self._fetch_raw_data(["close"], table_name="price_data"); return d.assign(bag=[[] for _ in range(len(d))])
        def calculate_factor(self, data):
            lens = [len(x) for x in data["bag"]]; data["bag"].iloc[0].append(1); self._bucket.append({k: data.attrs.get(k) for k in keys})
            return data.assign(v=data["close"] + [float(x) for x in lens]).pivot(index="date", columns="code", values="v").sort_index()
    class _RefFeed:
        has_historical_revision = True
        def __getattr__(self, n): return getattr(slot.bar_feed, n)
        def read_execution_bars(self, *a, **kw): return slot.bar_feed.read_execution_bars(*a, **kw)
        def read_signal_bars(self, *a, **kw): return orig_read(*a, **kw)
    calls = 0
    vals = _MutableBagAndAttrs(None, "mb", "2024-01-02", "2024-01-08", stock_pool=["AGRIC_VW.KFDL"], slot=slot, data_frequency="1d", slot_execution_mode="pit_replay", bucket=fast_attrs).get_factor_values()
    ref_vals = _MutableBagAndAttrs(None, "mr", "2024-01-02", "2024-01-08", stock_pool=["AGRIC_VW.KFDL"], slot=replace(slot, bar_feed=_RefFeed()), data_frequency="1d", slot_execution_mode="pit_replay", bucket=ref_attrs).get_factor_values()
    assert calls == 1 and len(fast_attrs) == 5 and vals.equals(ref_vals) and fast_attrs == ref_attrs


def test_dynamic_contract_metadata_and_provider_raw_coverage_parity(tmp_path: Path) -> None:
    """B2b/B2-R: Dynamic resolve_active_contract and warmup raw_coverage attrs match per-as_of reads."""
    i = "AGRIC_VW.KFDL"
    slot = _build_duckdb_slot(tmp_path, start="2024-01-02", end="2024-01-08", instruments=(i,))
    orig_read, mid = slot.bar_feed.read_signal_bars, pd.Timestamp("2024-01-04T21:00:00Z")
    class _RollUniverse:
        has_historical_revision = False
        def resolve_universe(self, uid, *, as_of_utc): return ("CONT",)
        def instrument_spec(self, iid):
            if iid == "CONT": raise KeyError(iid)
            return InstrumentSpec(instrument_id=iid, asset_class="futures", currency="USD", contract_multiplier=2.0 if iid == "front" else 3.0)
        def resolve_active_contract(self, iid, *, as_of_utc): return "front" if pd.Timestamp(as_of_utc) < mid else "next"
    class _PrefixSafeFeed:
        has_historical_revision, pit_prefix_immutable = False, True
        def __getattr__(self, n): return getattr(slot.bar_feed, n)
        def read_execution_bars(self, *a, **kw): return slot.bar_feed.read_execution_bars(*a, **kw)
        def read_signal_bars(self, instruments, *a, **kw): return orig_read([i], *a, **kw).assign(instrument_id="CONT")
    class _MetaFactor(FactorBase):
        def calculate_factor(self, data):
            mult = {x["instrument_id"]: x["contract_multiplier"] for x in data.attrs["instrument_metadata"]}
            return data[["timestamp_utc", "instrument_id"]].assign(factor_value=data["instrument_id"].map(mult))
    assert _MetaFactor(None, "mc", "2024-01-02", "2024-01-08", stock_pool=["CONT"], slot=replace(slot, universe=_RollUniverse(), bar_feed=_PrefixSafeFeed()), data_frequency="1d", analysis_mode="time_series", slot_execution_mode="pit_replay").get_factor_values().iloc[:, 0].tolist() == [2.0, 2.0, 3.0, 3.0, 3.0]
    class _CovEcho(FactorBase):
        def calculate_factor(self, d): return d[["timestamp_utc", "instrument_id"]].assign(factor_value=d.attrs["raw_coverage_start_utc"].timestamp())
    first = _CovEcho(None, "c0", "2024-01-02", "2024-01-08", stock_pool=[i], slot=slot, data_frequency="1d", analysis_mode="time_series")._slot_clock().timestamp_utc.iloc[0]
    class _WarmupFeed:
        has_historical_revision, pit_prefix_immutable = False, True
        def __getattr__(self, n): return getattr(slot.bar_feed, n)
        def read_execution_bars(self, *a, **kw): return slot.bar_feed.read_execution_bars(*a, **kw)
        def read_signal_bars(self, *a, **kw):
            d = orig_read(*a, **dict(kw, start_utc=first)); bounds = (d.timestamp_utc.min(), d.timestamp_utc.max())
            d = d.loc[d.timestamp_utc.ge(kw["start_utc"])].copy(); d.attrs.update(raw_coverage_by_instrument={i: bounds}, raw_coverage_by_key={(i, "1d"): bounds}); return d
    class _WarmupSlow(_WarmupFeed): pit_prefix_immutable = False
    fast_cov = _CovEcho(None, "cf", "2024-01-03", "2024-01-08", stock_pool=[i], slot=replace(slot, bar_feed=_WarmupFeed()), data_frequency="1d", analysis_mode="time_series", slot_execution_mode="pit_replay").get_factor_values()
    slow_cov = _CovEcho(None, "cs", "2024-01-03", "2024-01-08", stock_pool=[i], slot=replace(slot, bar_feed=_WarmupSlow()), data_frequency="1d", analysis_mode="time_series", slot_execution_mode="pit_replay").get_factor_values()
    assert fast_cov.equals(slow_cov) and np.allclose(fast_cov.iloc[:, 0], first.timestamp())


@pytest.mark.parametrize("feed_kind", ["wrapper", "declarative_subclass"])
def test_delayed_first_release_feed_falls_back_per_as_of_and_fails_gate(tmp_path: Path, feed_kind: str) -> None:
    """B3/B3-R: Custom wrapper and DeclarativeBarFeed subclass with delayed release re-read per as_of."""
    i = "AGRIC_VW.KFDL"; slot = _build_duckdb_slot(tmp_path, start="2024-01-02", end="2024-01-08", instruments=(i,))
    class _CloseVec(FactorBase):
        CAUSAL_VECTORIZED = True
        def calculate_factor(self, d): return d[["timestamp_utc", "instrument_id"]].assign(factor_value=d["close"])
    def make(s, mode="pit_replay"): return _CloseVec(None, "dl", "2024-01-02", "2024-01-08", stock_pool=[i], slot=s, data_frequency="1d", analysis_mode="time_series", slot_execution_mode=mode)
    c = make(slot)._slot_clock(); first, release, seen_as_of = c.timestamp_utc.iloc[0], c.signal_available_at.iloc[1], []
    orig_read = slot.bar_feed.read_signal_bars
    if feed_kind == "wrapper":
        class _Delayed:
            has_historical_revision = False
            def __getattr__(self, n): return getattr(slot.bar_feed, n)
            def read_execution_bars(self, *a, **kw): return slot.bar_feed.read_execution_bars(*a, **kw)
            def read_signal_bars(self, *a, **kw): seen_as_of.append(pd.Timestamp(kw["as_of_utc"])); d = orig_read(*a, **kw); return d[d.timestamp_utc.ne(first)] if pd.Timestamp(kw["as_of_utc"]) < release else d
        bar_feed = _Delayed()
    else:
        class _DelayedSub(DeclarativeBarFeed):
            has_historical_revision = False
            def read_signal_bars(self, *a, **kw): seen_as_of.append(pd.Timestamp(kw["as_of_utc"])); d = super().read_signal_bars(*a, **kw); return d[d.timestamp_utc.ne(first)] if pd.Timestamp(kw["as_of_utc"]) < release else d
        bar_feed = object.__new__(_DelayedSub); bar_feed.__dict__.update(slot.bar_feed.__dict__)
    d_slot = replace(slot, bar_feed=bar_feed); ref, delayed = make(slot).get_factor_values(), make(d_slot).get_factor_values()
    assert seen_as_of == list(pd.DatetimeIndex(c["signal_available_at"])) and pd.isna(delayed.iloc[0, 0]) and delayed.iloc[1:].equals(ref.iloc[1:])
    assert not verify_factor_causality(make(d_slot, "auto"), on_failure="reject", n_truncations=4, n_pit_samples=5).ok


@pytest.mark.slow
def test_french_scale_49_instruments_causal_gate_and_vectorized_perf(tmp_path: Path) -> None:
    """B-C5: 49-instrument multi-year causal gate + vectorized run completes in seconds with 1 SQL call each."""
    slot_cfg = load_slot_config("config/market_slots/kf_us_portfolios_v1/kf_us_portfolios_v1_1d.yaml")
    instruments = tuple(k for k in slot_cfg.universe.options["instruments"] if k.endswith("_VW.KFDL"))
    slot = _build_duckdb_slot(tmp_path, start="2022-01-03", end="2025-12-31", instruments=instruments)
    calls, orig_read = 0, slot.bar_feed.read_signal_bars
    def counted(*a, **kw): nonlocal calls; calls += 1; return orig_read(*a, **kw)
    slot.bar_feed.read_signal_bars = counted
    factor = _MomBarFactor(None, "kf_mom", "2022-01-03", "2025-12-31", stock_pool=list(instruments), slot=slot, data_frequency="1d", analysis_mode="cross_sectional")
    t0 = time.perf_counter()
    gate = verify_factor_causality(factor)
    assert gate.ok is True and gate.resolved_mode == "vectorized" and calls == 1 and (time.perf_counter() - t0) < 15.0
    calls, t1 = 0, time.perf_counter()
    panel = factor.get_factor_values()
    assert calls == 1 and (time.perf_counter() - t1) < 10.0 and panel.shape[1] == 49


def test_supports_prefix_pit_slice_protocol_rejects_subclasses_and_allows_exact_builtins(tmp_path: Path) -> None:
    """Protocol capability check preserves strict exact-builtin semantics without upward imports."""
    from types import SimpleNamespace

    from slots.declarative.source import FrameSource
    from slots.futures.slot import _FuturesData
    from slots.jq_ashare_local.feed import AShareBarFeed
    from utils.factor_core import slot_replay

    slot = _build_duckdb_slot(tmp_path, start="2024-01-02", end="2024-01-05", instruments=("AGRIC_VW.KFDL",))
    builtin_dec = slot.bar_feed
    assert builtin_dec.supports_prefix_pit_slice is True
    assert slot_replay.supports_prefix_pit_slice(SimpleNamespace(slot=slot), has_revision=False) is True
    assert slot_replay.supports_prefix_pit_slice(SimpleNamespace(slot=slot), has_revision=True) is False

    class _SubSource(FrameSource):
        pass

    sub_source = object.__new__(_SubSource)
    sub_source.__dict__.update(builtin_dec.source.__dict__)
    dec_sub_src = object.__new__(DeclarativeBarFeed)
    dec_sub_src.__dict__.update({**builtin_dec.__dict__, "source": sub_source})
    assert dec_sub_src.supports_prefix_pit_slice is False
    assert slot_replay.supports_prefix_pit_slice(
        SimpleNamespace(slot=SimpleNamespace(bar_feed=dec_sub_src)), has_revision=False
    ) is False

    class _SubDecFeed(DeclarativeBarFeed):
        pass

    sub_dec = object.__new__(_SubDecFeed)
    sub_dec.__dict__.update(builtin_dec.__dict__)
    assert sub_dec.supports_prefix_pit_slice is False
    assert slot_replay.supports_prefix_pit_slice(
        SimpleNamespace(slot=SimpleNamespace(bar_feed=sub_dec)), has_revision=False
    ) is False

    fut_none = object.__new__(_FuturesData)
    fut_none.adjustment = "none"
    fut_adj = object.__new__(_FuturesData)
    fut_adj.adjustment = "ratio_back"

    class _SubFutures(_FuturesData):
        pass

    sub_fut = object.__new__(_SubFutures)
    sub_fut.adjustment = "none"
    assert fut_none.supports_prefix_pit_slice is True
    assert fut_adj.supports_prefix_pit_slice is False
    assert sub_fut.supports_prefix_pit_slice is False
    assert slot_replay.supports_prefix_pit_slice(
        SimpleNamespace(slot=SimpleNamespace(bar_feed=fut_none)), has_revision=False
    ) is True
    assert slot_replay.supports_prefix_pit_slice(
        SimpleNamespace(slot=SimpleNamespace(bar_feed=fut_adj)), has_revision=False
    ) is False
    assert slot_replay.supports_prefix_pit_slice(
        SimpleNamespace(slot=SimpleNamespace(bar_feed=sub_fut)), has_revision=False
    ) is False

    ashare_feed = object.__new__(AShareBarFeed)
    assert ashare_feed.supports_prefix_pit_slice is False
    assert slot_replay.supports_prefix_pit_slice(
        SimpleNamespace(slot=SimpleNamespace(bar_feed=ashare_feed)), has_revision=False
    ) is False

    class _CustomCapableFeed:
        supports_prefix_pit_slice = True

    class _SubCustomCapableFeed(_CustomCapableFeed):
        pass

    assert slot_replay.supports_prefix_pit_slice(
        SimpleNamespace(slot=SimpleNamespace(bar_feed=_CustomCapableFeed())), has_revision=False
    ) is True
    assert slot_replay.supports_prefix_pit_slice(
        SimpleNamespace(slot=SimpleNamespace(bar_feed=_SubCustomCapableFeed())), has_revision=False
    ) is False


@pytest.mark.parametrize("kind", ["wrapper", "inherited", "opt_out", "unknown_revision", "explicit_safe"])
def test_slot_prefix_capability_agrees_with_replay(tmp_path: Path, kind: str) -> None:
    """B1: MarketSlot.supports_prefix_pit_slice agrees with slot_replay across wrappers/subclasses/opt-out."""
    from types import SimpleNamespace

    from utils.factor_core import slot_replay

    base = _build_duckdb_slot(tmp_path, start="2024-01-02", end="2024-01-05", instruments=("AGRIC_VW.KFDL",))

    class Wrapper:
        def __getattr__(self, name):
            return getattr(base.bar_feed, name)

        def read_signal_bars(self, *a, **k):
            return base.bar_feed.read_signal_bars(*a, **k)

        def read_execution_bars(self, *a, **k):
            return base.bar_feed.read_execution_bars(*a, **k)

    class Explicit(Wrapper):
        supports_prefix_pit_slice = True

    class Inherited(Explicit):
        pass

    class OptOut(Explicit):
        supports_prefix_pit_slice = True
        pit_prefix_immutable = False

    class UnknownRevision:
        supports_prefix_pit_slice = True

        def read_signal_bars(self, *a, **k):
            return base.bar_feed.read_signal_bars(*a, **k)

        def read_execution_bars(self, *a, **k):
            return base.bar_feed.read_execution_bars(*a, **k)

    feeds = {
        "wrapper": (Wrapper(), False),
        "inherited": (Inherited(), False),
        "opt_out": (OptOut(), False),
        "unknown_revision": (UnknownRevision(), False),
        "explicit_safe": (Explicit(), True),
    }
    feed, expected = feeds[kind]
    slot = replace(base, bar_feed=feed)
    has_revision, _ = slot_execution_mode.slot_has_historical_revision(SimpleNamespace(slot=slot))
    assert slot_replay.supports_prefix_pit_slice(SimpleNamespace(slot=slot), has_revision=has_revision) is expected
    assert slot.supports_prefix_pit_slice is expected
