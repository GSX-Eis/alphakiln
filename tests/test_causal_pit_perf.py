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


@pytest.fixture(scope="module", autouse=True)
def _isolate_pit_chunk_root(tmp_path_factory: pytest.TempPathFactory):
    """Keep PIT chunk temporary staging out of the shared repository root."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("ALPHAKILN_ROOT", str(tmp_path_factory.mktemp("causal_pit_perf_root")))
        yield


def _build_duckdb_slot(
    tmp_path: Path, *, start: str = "2024-01-02", end: str = "2024-01-19",
    instruments: tuple[str, ...] = ("AGRIC_VW.KFDL", "FOOD_VW.KFDL", "SODA_VW.KFDL"),
    stored: tuple[str, ...] | None = None, with_nan: bool = False,
) -> MarketSlot:
    profile = load_market_db_profile_yaml("config/markets/kf_us_portfolios_v1/database.yaml")
    slot_cfg = load_slot_config("config/markets/kf_us_portfolios_v1/slots/1d.yaml")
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
    slot_cfg = load_slot_config("config/markets/kf_us_portfolios_v1/slots/1d.yaml")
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


@pytest.fixture(scope="module")
def _imm_slot_mod(tmp_path_factory: pytest.TempPathFactory) -> MarketSlot:
    return _build_duckdb_slot(tmp_path_factory.mktemp("imm"), start="2024-01-02", end="2024-01-05", instruments=("AGRIC_VW.KFDL",))


@pytest.fixture(scope="module")
def _us_dyn_slot_mod(tmp_path_factory: pytest.TempPathFactory) -> tuple[MarketSlot, list[str]]:
    return _build_us_dynamic_pit_slot(tmp_path_factory.mktemp("us_dyn"))


@pytest.fixture(scope="module")
def _us_dyn_base_panel_mod(_us_dyn_slot_mod: tuple[MarketSlot, list[str]]) -> pd.DataFrame:
    slot, sessions = _us_dyn_slot_mod
    return _DynRatioBarFactor(
        None, "s1", sessions[0], sessions[-1], stock_pool=["AAPL.XNAS", "NVDA.XNAS", "MSFT.XNAS"],
        slot=slot, data_frequency="1d", analysis_mode="cross_sectional", slot_execution_mode="pit_replay",
    ).get_factor_values(force_recalculate=True)


@pytest.mark.parametrize(
    "kind",
    [
        "declarative_none", "declarative_dynamic_pit", "ashare_builtin", "futures_none",
        "futures_adjusted", "declarative_dyn_subclass", "ashare_subclass",
        "declarative_dyn_wrapper", "opt_out", "revising_universe",
    ],
)
def test_resolve_replay_prefetch_mode_contract(
    _imm_slot_mod: MarketSlot, _us_dyn_slot_mod: tuple[MarketSlot, list[str]], kind: str,
) -> None:
    """ReplayPrefetchMode resolves three tiers cleanly across builtins, subclasses, and wrappers."""
    from types import SimpleNamespace
    from slots.futures.slot import _FuturesData
    from utils.factor_core import slot_replay
    from utils.factor_core.slot_binding import AShareFactorFeed
    from utils.slots import ReplayPrefetchMode

    imm_slot = _imm_slot_mod
    dyn_slot, _ = _us_dyn_slot_mod

    class _SubDecDyn(DeclarativeBarFeed): pass
    sub_dec_dyn = object.__new__(_SubDecDyn); sub_dec_dyn.__dict__.update(dyn_slot.bar_feed.__dict__)
    class _SubAShare(AShareFactorFeed): pass
    class _RevUniverse:
        has_historical_revision = True
        def instrument_spec(self, instrument_id): return dyn_slot.universe.instrument_spec(instrument_id)
        def resolve_universe(self, universe_id, *, as_of_utc): return dyn_slot.universe.resolve_universe(universe_id, as_of_utc=as_of_utc)
        def resolve_active_contract(self, instrument_id, *, as_of_utc): return dyn_slot.universe.resolve_active_contract(instrument_id, as_of_utc=as_of_utc)

    opt_out = object.__new__(DeclarativeBarFeed); opt_out.__dict__.update(dyn_slot.bar_feed.__dict__); opt_out.pit_prefix_immutable = False
    fut_none, fut_adj = object.__new__(_FuturesData), object.__new__(_FuturesData)
    fut_none.adjustment, fut_adj.adjustment = "none", "ratio_back"
    cases = {
        "declarative_none": (SimpleNamespace(slot=imm_slot), False, ReplayPrefetchMode.IMMUTABLE_SLICE),
        "declarative_dynamic_pit": (SimpleNamespace(slot=dyn_slot), True, ReplayPrefetchMode.RAW_PLUS_DYNAMIC_PIT),
        "ashare_builtin": (SimpleNamespace(slot=SimpleNamespace(bar_feed=object.__new__(AShareFactorFeed))), True, ReplayPrefetchMode.RAW_PLUS_DYNAMIC_PIT),
        "futures_none": (SimpleNamespace(slot=SimpleNamespace(bar_feed=fut_none)), False, ReplayPrefetchMode.IMMUTABLE_SLICE),
        "futures_adjusted": (SimpleNamespace(slot=SimpleNamespace(bar_feed=fut_adj)), True, ReplayPrefetchMode.PER_CUTOFF_QUERY),
        "declarative_dyn_subclass": (SimpleNamespace(slot=SimpleNamespace(bar_feed=sub_dec_dyn)), True, ReplayPrefetchMode.PER_CUTOFF_QUERY),
        "ashare_subclass": (SimpleNamespace(slot=SimpleNamespace(bar_feed=object.__new__(_SubAShare))), True, ReplayPrefetchMode.PER_CUTOFF_QUERY),
        "declarative_dyn_wrapper": (SimpleNamespace(slot=replace(dyn_slot, bar_feed=_wrap_per_cutoff_feed(dyn_slot.bar_feed))), True, ReplayPrefetchMode.PER_CUTOFF_QUERY),
        "opt_out": (SimpleNamespace(slot=replace(dyn_slot, bar_feed=opt_out)), True, ReplayPrefetchMode.PER_CUTOFF_QUERY),
        "revising_universe": (SimpleNamespace(slot=replace(dyn_slot, universe=_RevUniverse())), True, ReplayPrefetchMode.PER_CUTOFF_QUERY),
    }
    factor_stub, has_rev, expected = cases[kind]
    assert slot_replay.resolve_replay_prefetch_mode(factor_stub, has_revision=has_rev) is expected


def _wrap_per_cutoff_feed(feed, counter: list[int] | None = None):
    orig_sig = feed.read_signal_bars

    class _PerCutoffWrap:
        has_historical_revision = True
        def __getattr__(self, name): return getattr(feed, name)
        def read_execution_bars(self, *a, **kw): return feed.read_execution_bars(*a, **kw)
        def read_signal_bars(self, *a, **kw):
            if counter is not None: counter[0] += 1
            return orig_sig(*a, **kw)

    return _PerCutoffWrap()


def _us_dyn_slot_from_db(db_path: Path, active_sessions: list[str], *, work_dir: Path) -> MarketSlot:
    from utils.slots import ExecutionProfile, ProviderConfig, SlotConfig

    cfg = SlotConfig(
        1, "us_dyn_pit",
        ProviderConfig("pmc", {"calendar_id": "XNYS", "start": active_sessions[0], "end": active_sessions[-1]}),
        ProviderConfig("duckdb_table", {
            "path": str(db_path), "table": "us_dyn_bars", "frequency": "1d", "timestamp_anchor": "bar_start",
            "source_timezone": "America/New_York", "volume_mode": "interval", "data_version": "v1",
            "column_mapping": {"timestamp_utc": "timestamp", **{k: k for k in ("instrument_id", "open", "high", "low", "close", "volume")}},
        }),
        ProviderConfig("static", {"instruments": {i: {"asset_class": "equity", "currency": "USD"} for i in ("AAPL.XNAS", "NVDA.XNAS", "MSFT.XNAS")}}),
        ProviderConfig("none"), ProviderConfig("open"),
        ExecutionProfile("close", "close", 0, 0, "decimal", "endpoints_only", "cross_session"), market_domain="us_equity",
    )
    return build_slot_from_config(cfg, base_dir=work_dir)


def _clone_us_dyn_slot(base_slot: MarketSlot, work_dir: Path, sessions: list[str], mutate_fn) -> MarketSlot:
    import shutil

    work_dir.mkdir(parents=True, exist_ok=True)
    dst = work_dir / "us_dyn.duckdb"
    shutil.copy2(Path(base_slot.bar_feed._test_db_path), dst)
    with duckdb.connect(str(dst)) as conn:
        mutate_fn(conn)
    return _us_dyn_slot_from_db(dst, sessions, work_dir=work_dir)


def _build_us_dynamic_pit_slot(work_dir: Path) -> tuple[MarketSlot, list[str]]:
    """Build a 3-stock x 12-day declarative us_equity dynamic_pit slot (mixed none, NaN, gap)."""
    from data_pipeline.loaders.market_bar_importer import import_market_bars
    from utils.market_db import load_market_db_profile_yaml
    from utils.market_db.storage import init_market_db

    work_dir.mkdir(parents=True, exist_ok=True)
    db_path = work_dir / "us_dyn.duckdb"
    init_market_db(db_path, load_market_db_profile_yaml("config/markets/us_equity/database.yaml"))
    cal = SessionCalendar("XNYS", "2026-03-02", "2026-03-17")
    active_sessions = [d.strftime("%Y-%m-%d") for d in cal.sessions()]
    sched = BarSchedule(cal, "1d", bucket_strategy="session")
    aapl_f = [1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0, 3.0]
    nvda_f = [1.0, 1.0, 1.0, 1.5, 1.5, 1.5, 1.5, 2.5, 2.5, 2.5, 2.5, 2.5]
    rows: list[dict[str, object]] = []
    for idx, day in enumerate(active_sessions):
        ts = sched.for_session(day).start_utc.item()
        if idx != 3:
            px_a = (120.0 + idx * 2.5) / aapl_f[idx]
            rows.append({"timestamp_utc": ts, "instrument_id": "AAPL.XNAS", "frequency": "1d", "open": px_a, "high": px_a * 1.01,
                         "low": px_a * 0.99, "close": px_a, "volume": 100.0 * aapl_f[idx] * (1.0 + 0.05 * idx), "factor": aapl_f[idx], "source": "synthetic", "data_version": "v1"})
        px_n = (80.0 + idx * 1.5) / nvda_f[idx]
        rows.append({"timestamp_utc": ts, "instrument_id": "NVDA.XNAS", "frequency": "1d", "open": px_n, "high": (81.0 + idx * 1.5) / nvda_f[idx],
                     "low": (79.0 + idx * 1.5) / nvda_f[idx], "close": np.nan if idx == 5 else px_n, "volume": 150.0 * nvda_f[idx] * (1.0 + 0.04 * idx), "factor": nvda_f[idx], "source": "synthetic", "data_version": "v1"})
        px_m = 200.0 + idx * 3.0
        rows.append({"timestamp_utc": ts, "instrument_id": "MSFT.XNAS", "frequency": "1d", "open": px_m, "high": px_m, "low": px_m,
                     "close": px_m, "volume": 50.0 + idx, "factor": np.nan, "source": "synthetic", "data_version": "v1"})
    meta_df = pd.DataFrame([
        {"instrument_id": inst, "exchange": "XNAS", "asset_class": "equity", "calendar_id": "XNYS", "rth_reference_calendar": "XNYS",
         "timezone": "America/New_York", "price_adjustment": "none" if inst == "MSFT.XNAS" else "split_dividend_factor"}
        for inst in ("AAPL.XNAS", "NVDA.XNAS", "MSFT.XNAS")
    ])
    with duckdb.connect(str(db_path)) as conn:
        import_market_bars(conn, pd.DataFrame(rows), meta_df)
        conn.execute("CREATE VIEW us_dyn_bars AS SELECT instrument_id, timestamp_utc, open, high, low, close, volume, factor FROM market_bars_1d")
    slot = _us_dyn_slot_from_db(db_path, active_sessions, work_dir=work_dir)
    slot.bar_feed._test_db_path = db_path
    return slot, active_sessions


class _DynRatioBarFactor(FactorBase):
    """Dimensionless (I7) price-volume bar factor for dynamic_pit replay tests."""
    def __init__(self, *a, on_data=None, **kw):
        self._on_data = on_data
        super().__init__(*a, **kw)

    def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
        if self._on_data is not None: self._on_data(data)
        ordered = data.sort_values(["instrument_id", "timestamp_utc"])
        ma3 = ordered.groupby("instrument_id", sort=False)["close"].transform(lambda s: s.rolling(3, min_periods=2).mean())
        val = (ordered["close"] / ma3) - 1.0 + 0.01 * (ordered["close"] * ordered["volume"] / 1e4)
        return ordered[["timestamp_utc", "instrument_id"]].assign(factor_value=val.reindex(data.index))


class _DynRatioPanelFactor(FactorBase):
    """Dimensionless (I7) price-volume panel factor for dynamic_pit replay tests."""
    def __init__(self, *a, on_data=None, **kw):
        self._on_data = on_data
        super().__init__(*a, **kw)

    def _get_raw_data_for_factor(self) -> pd.DataFrame:
        return self._fetch_raw_data(["close", "volume"], table_name="price_data")

    def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
        if self._on_data is not None: self._on_data(data)
        close_w = data.pivot(index="date", columns="code", values="close").sort_index()
        vol_w = data.pivot(index="date", columns="code", values="volume").sort_index()
        return (close_w / close_w.rolling(3, min_periods=2).mean()) - 1.0 + 0.01 * (close_w * vol_w / 1e4)


@pytest.mark.parametrize("analysis_mode", ["cross_sectional", None], ids=["bar_grid", "panel"])
def test_dynamic_pit_raw_prefetch_matches_per_cutoff_zero_drift(
    _us_dyn_slot_mod: tuple[MarketSlot, list[str]], analysis_mode: str | None,
) -> None:
    """C1: raw_plus_dynamic_pit reads raw table once and matches per_cutoff_query with 0 drift."""
    slot, sessions = _us_dyn_slot_mod
    instruments = ["AAPL.XNAS", "NVDA.XNAS", "MSFT.XNAS"]
    raw_calls, ref_calls = [0], [0]
    orig_read_raw = slot.bar_feed.read_raw_signal_bars
    cls = _DynRatioBarFactor if analysis_mode is not None else _DynRatioPanelFactor
    slot.bar_feed.read_raw_signal_bars = lambda *a, **kw: (raw_calls.__setitem__(0, raw_calls[0] + 1), orig_read_raw(*a, **kw))[1]
    try:
        fast_panel = cls(
            None, "dyn_fast", sessions[0], sessions[-1], stock_pool=instruments, slot=slot,
            data_frequency="1d", analysis_mode=analysis_mode, slot_execution_mode="pit_replay",
        ).get_factor_values(force_recalculate=True)
    finally:
        slot.bar_feed.read_raw_signal_bars = orig_read_raw
    assert raw_calls[0] == 1
    ref_panel = cls(
        None, "dyn_ref", sessions[0], sessions[-1], stock_pool=instruments,
        slot=replace(slot, bar_feed=_wrap_per_cutoff_feed(slot.bar_feed, ref_calls)),
        data_frequency="1d", analysis_mode=analysis_mode, slot_execution_mode="pit_replay",
    ).get_factor_values(force_recalculate=True)
    assert ref_calls[0] == len(sessions)
    pd.testing.assert_frame_equal(fast_panel, ref_panel, check_exact=False, rtol=0.0, atol=1e-12)
    np.testing.assert_array_equal(fast_panel.isna(), ref_panel.isna())
    assert "factor_input_sha256" in fast_panel.attrs["factor_input_fingerprint"]
    assert fast_panel.attrs["factor_input_fingerprint"]["declared_params"] == ref_panel.attrs["factor_input_fingerprint"]["declared_params"]
    if analysis_mode is not None:
        assert fast_panel.attrs["factor_input_fingerprint"]["factor_input_sha256"] == ref_panel.attrs["factor_input_fingerprint"]["factor_input_sha256"]


@pytest.mark.parametrize("cut_idx", [4, 8])
def test_dynamic_pit_raw_prefetch_prefix_invariance_and_attrs_c2(
    tmp_path: Path, _us_dyn_slot_mod: tuple[MarketSlot, list[str]], cut_idx: int,
) -> None:
    """C2 (I1): truncation & future price/factor tampering preserve <= T1 values and clip attrs."""
    instruments = ["AAPL.XNAS", "NVDA.XNAS", "MSFT.XNAS"]
    full_slot, sessions = _us_dyn_slot_mod
    seen_full: list[tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp, pd.Timestamp]] = []
    full_panel = _DynRatioBarFactor(
        None, "full", sessions[0], sessions[-1], stock_pool=instruments, slot=full_slot,
        data_frequency="1d", analysis_mode="cross_sectional", slot_execution_mode="pit_replay",
        on_data=lambda d: seen_full.append((
            pd.Timestamp(d["timestamp_utc"].max()), pd.Timestamp(d.attrs["raw_coverage_end_utc"]),
            max(pd.Timestamp(v[1]) for v in d.attrs["raw_coverage_by_instrument"].values()), pd.Timestamp(d.attrs["pit_as_of"]),
        )),
    ).get_factor_values(force_recalculate=True)
    clock, sched = full_slot.calendar.bar_grid("1d", view="ETH"), full_slot.bar_feed.schedule
    avail_by_ts = {r.timestamp_utc: sched.available_at(r.timestamp_utc) for r in clock.itertuples(index=False)}
    assert len(seen_full) == len(sessions) and all(ec <= mt and im <= mt and pa == avail_by_ts[mt] for mt, ec, im, pa in seen_full)

    t1_day = sessions[cut_idx]
    t1_ts = sched.for_session(t1_day).start_utc.item().to_pydatetime()
    trunc_slot = _clone_us_dyn_slot(full_slot, tmp_path / f"trunc_{cut_idx}", sessions[: cut_idx + 1],
                                    lambda c: c.execute("DELETE FROM market_bars_1d WHERE timestamp_utc > ?", [t1_ts]))
    tamper_slot = _clone_us_dyn_slot(full_slot, tmp_path / f"tamper_{cut_idx}", sessions, lambda c: c.execute(
        "UPDATE market_bars_1d SET close = 1e6, factor = CASE WHEN instrument_id = 'AAPL.XNAS' THEN factor * 99.0 ELSE factor * 3.7 END "
        "WHERE instrument_id != 'MSFT.XNAS' AND timestamp_utc > ?", [t1_ts]))
    trunc_panel = _DynRatioBarFactor(
        None, f"tr_{cut_idx}", sessions[0], t1_day, stock_pool=instruments, slot=trunc_slot,
        data_frequency="1d", analysis_mode="cross_sectional", slot_execution_mode="pit_replay",
    ).get_factor_values(force_recalculate=True)
    tamper_panel = _DynRatioBarFactor(
        None, f"tm_{cut_idx}", sessions[0], sessions[-1], stock_pool=instruments, slot=tamper_slot,
        data_frequency="1d", analysis_mode="cross_sectional", slot_execution_mode="pit_replay",
    ).get_factor_values(force_recalculate=True).iloc[: cut_idx + 1]
    expected_prefix = full_panel.iloc[: cut_idx + 1]
    pd.testing.assert_frame_equal(trunc_panel, expected_prefix, check_exact=False, rtol=0.0, atol=1e-12)
    pd.testing.assert_frame_equal(tamper_panel, expected_prefix, check_exact=False, rtol=0.0, atol=1e-12)


@pytest.mark.parametrize("scale_k", [0.05, 3.7, 50.0])
def test_dynamic_pit_raw_prefetch_scale_invariance_c3(
    tmp_path: Path, _us_dyn_slot_mod: tuple[MarketSlot, list[str]], _us_dyn_base_panel_mod: pd.DataFrame, scale_k: float,
) -> None:
    """C3 (I7): scaling equity prices*k and volume/k preserves dimensionless factor outputs."""
    base_slot, sessions = _us_dyn_slot_mod
    scaled_slot = _clone_us_dyn_slot(base_slot, tmp_path / "scaled", sessions, lambda c: c.execute(
        "UPDATE market_bars_1d SET open = open * ?, high = high * ?, low = low * ?, close = close * ?, volume = volume / ? WHERE instrument_id != 'MSFT.XNAS'",
        [scale_k] * 5))
    scaled_panel = _DynRatioBarFactor(
        None, "sk", sessions[0], sessions[-1], stock_pool=["AAPL.XNAS", "NVDA.XNAS", "MSFT.XNAS"],
        slot=scaled_slot, data_frequency="1d", analysis_mode="cross_sectional", slot_execution_mode="pit_replay",
    ).get_factor_values(force_recalculate=True)
    pd.testing.assert_frame_equal(_us_dyn_base_panel_mod, scaled_panel, check_exact=False, rtol=0.0, atol=1e-12)
    np.testing.assert_array_equal(_us_dyn_base_panel_mod.isna(), scaled_panel.isna())


@pytest.mark.parametrize("analysis_mode", ["cross_sectional", None], ids=["bar_grid", "panel"])
def test_dynamic_pit_raw_prefetch_pit_window_c4(
    _us_dyn_slot_mod: tuple[MarketSlot, list[str]], analysis_mode: str | None,
) -> None:
    """C4: pit_window=3 under raw_plus_dynamic_pit matches per-cutoff reference."""
    from utils.factor_core import slot_replay
    from utils.slots import ReplayPrefetchMode

    slot, sessions = _us_dyn_slot_mod
    instruments = ["AAPL.XNAS", "NVDA.XNAS", "MSFT.XNAS"]
    seen_lens: list[int] = []
    cls = _DynRatioBarFactor if analysis_mode is not None else _DynRatioPanelFactor
    col = "session_id" if analysis_mode is not None else "date"
    fast = cls(
        None, "pw_fast", sessions[0], sessions[-1], stock_pool=instruments, slot=slot, data_frequency="1d",
        analysis_mode=analysis_mode, slot_execution_mode="pit_replay", pit_window=3, on_data=lambda d: seen_lens.append(d[col].nunique()),
    ).get_factor_values(force_recalculate=True)
    assert seen_lens and max(seen_lens) == 3

    ref_calls = [0]
    ref_factor = cls(
        None, "pw_ref", sessions[0], sessions[-1], stock_pool=instruments,
        slot=replace(slot, bar_feed=_wrap_per_cutoff_feed(slot.bar_feed, ref_calls)),
        data_frequency="1d", analysis_mode=analysis_mode, slot_execution_mode="pit_replay", pit_window=3,
    )
    assert slot_replay.resolve_replay_prefetch_mode(ref_factor, has_revision=True) is ReplayPrefetchMode.PER_CUTOFF_QUERY
    ref = ref_factor.get_factor_values(force_recalculate=True)
    assert ref_calls[0] == len(sessions)
    pd.testing.assert_frame_equal(fast, ref, check_exact=False, rtol=0.0, atol=1e-12)


@pytest.mark.parametrize("analysis_mode", ["cross_sectional", None], ids=["bar_grid", "panel"])
def test_dynamic_pit_non_reconstructible_coverage_fallback_c4(
    _us_dyn_slot_mod: tuple[MarketSlot, list[str]], analysis_mode: str | None,
) -> None:
    """C4: non-reconstructible raw coverage falls back cleanly to per-cutoff queries."""
    from utils.factor_core import slot_replay
    from utils.slots import ReplayPrefetchMode

    slot, sessions = _us_dyn_slot_mod
    instruments = ["AAPL.XNAS", "NVDA.XNAS", "MSFT.XNAS"]
    orig_read_raw, orig_read_sig = slot.bar_feed.read_raw_signal_bars, slot.bar_feed.read_signal_bars
    cls = _DynRatioBarFactor if analysis_mode is not None else _DynRatioPanelFactor
    fast = cls(
        None, "nr_base", sessions[0], sessions[-1], stock_pool=instruments, slot=slot,
        data_frequency="1d", analysis_mode=analysis_mode, slot_execution_mode="pit_replay", pit_window=3,
    ).get_factor_values(force_recalculate=True)

    non_rec_raw_calls, non_rec_sig_calls = [0], [0]

    class _NonReconstructibleDynFeed:
        has_historical_revision = uses_factor_adjusted_pricing = supports_raw_plus_dynamic_pit = True
        def __getattr__(self, name): return getattr(slot.bar_feed, name)
        def read_execution_bars(self, *a, **kw): return slot.bar_feed.read_execution_bars(*a, **kw)
        def read_raw_signal_bars(self, instruments_, frequency_, *, start_utc, end_utc, as_of_utc=None):
            non_rec_raw_calls[0] += 1
            df = orig_read_raw(instruments_, frequency_, start_utc=start_utc, end_utc=end_utc, as_of_utc=as_of_utc or end_utc)
            as_of_ts = pd.Timestamp(as_of_utc or end_utc)
            df.attrs["raw_coverage_by_instrument"] = {i: (pd.Timestamp("2020-01-01T00:00Z"), as_of_ts) for i in instruments_}
            df.attrs["raw_coverage_by_key"] = {(i, frequency_.canonical): (pd.Timestamp("2020-01-01T00:00Z"), as_of_ts) for i in instruments_}
            return df
        def read_signal_bars(self, *a, **kw):
            non_rec_sig_calls[0] += 1
            return orig_read_sig(*a, **kw)

    nr_factor = cls(
        None, "nr", sessions[0], sessions[-1], stock_pool=instruments, slot=replace(slot, bar_feed=_NonReconstructibleDynFeed()),
        data_frequency="1d", analysis_mode=analysis_mode, slot_execution_mode="pit_replay", pit_window=3,
    )
    assert slot_replay.resolve_replay_prefetch_mode(nr_factor, has_revision=True) is ReplayPrefetchMode.RAW_PLUS_DYNAMIC_PIT
    nr_panel = nr_factor.get_factor_values(force_recalculate=True)
    assert non_rec_raw_calls[0] == 1 and non_rec_sig_calls[0] == len(sessions)
    pd.testing.assert_frame_equal(nr_panel, fast, check_exact=False, rtol=0.0, atol=1e-12)


def test_ashare_factor_feed_raw_plus_dynamic_pit_replay_respects_pit_factor_column(tmp_path: Path) -> None:
    """AShareFactorFeed uses raw_plus_dynamic_pit prefetch once and respects pit_factor_column."""
    from utils.factor_core import slot_replay
    from utils.market_db import load_market_db_profile_yaml
    from utils.market_db.storage import init_market_db
    from utils.slots import ReplayPrefetchMode

    db = tmp_path / "ashare_dyn.duckdb"
    init_market_db(db, load_market_db_profile_yaml("config/markets/cn_equity/database.yaml"))
    days = ["2024-01-02", "2024-01-03", "2024-01-04"]
    rows = [
        {"stock_code": "000001.XSHE", "date": pd.Timestamp(f"{day} {hhmm}"), "open": (50.0 + i * 2.0 + off) / fv,
         "high": (50.0 + i * 2.0 + off) / fv, "low": (50.0 + i * 2.0 + off) / fv, "close": (50.0 + i * 2.0 + off) / fv,
         "volume": 100.0 * fv, "money": (50.0 + i * 2.0 + off) * 100.0, "factor": 1.0, "adj_factor": fv, "paused": 0}
        for i, day in enumerate(days) for fv in (1.0 if i < 2 else 2.0,) for hhmm, off in (("09:35:00", 0.0), ("15:00:00", 1.0))
    ]
    with duckdb.connect(str(db)) as conn:
        conn.from_df(pd.DataFrame(rows)).create("price_data_5m")
    kw = dict(stock_pool=["000001.XSHE"], duckdb_path=str(db), data_frequency="5m", analysis_mode="cross_sectional", pit_enabled=True, pit_factor_column="adj_factor")
    fast_factor = _DynRatioBarFactor(None, "as_dyn", days[0], days[-1], **kw)
    assert slot_replay.resolve_replay_prefetch_mode(fast_factor, has_revision=True) is ReplayPrefetchMode.RAW_PLUS_DYNAMIC_PIT
    orig_sig, raw_calls = fast_factor.slot.bar_feed.read_signal_bars, [0]
    fast_factor.slot.bar_feed.read_signal_bars = lambda *a, **k: (raw_calls.__setitem__(0, raw_calls[0] + 1), orig_sig(*a, **k))[1]
    full_clock = fast_factor._slot_clock()
    targets = full_clock.loc[(full_clock["timestamp_utc"] + pd.Timedelta(minutes=5)).dt.tz_convert("Asia/Shanghai").dt.strftime("%H:%M").isin(["09:35", "15:00"])].reset_index(drop=True)
    try:
        fast = bar_bridge._pit_replay_slot_values(fast_factor, full_clock, targets, force_recalculate=True, calculate=True)
    finally:
        fast_factor.slot.bar_feed.read_signal_bars = orig_sig
    assert raw_calls[0] == 1

    ref_factor, ref_calls = _DynRatioBarFactor(None, "as_ref", days[0], days[-1], **kw), [0]
    ref_factor.slot = replace(ref_factor.slot, bar_feed=_wrap_per_cutoff_feed(ref_factor.slot.bar_feed, ref_calls))
    assert slot_replay.resolve_replay_prefetch_mode(ref_factor, has_revision=True) is ReplayPrefetchMode.PER_CUTOFF_QUERY
    ref = bar_bridge._pit_replay_slot_values(ref_factor, full_clock, targets, force_recalculate=True, calculate=True)
    assert ref_calls[0] == len(rows)
    pd.testing.assert_frame_equal(fast, ref, check_exact=False, rtol=0.0, atol=1e-12)


def test_dynamic_pit_missing_adjusted_instrument_no_factor_column() -> None:
    """B1: unobserved adjusted placeholders without factor col do not error; observed ones still fail closed."""
    from types import SimpleNamespace
    from slots.declarative.slot import DeclarativeBarFeed
    from utils.factor_core.slot_replay import _apply_dynamic_pit_slice

    feed = object.__new__(DeclarativeBarFeed)
    feed._equity_adjustment_ids = feed._required_adjustment_ids = frozenset({"A"})
    t = pd.Timestamp("2026-03-02 14:30Z")
    bars = pd.DataFrame({"instrument_id": ["B"], "timestamp_utc": [t], "close": [10.0], "volume": [20.0]})
    grid = pd.DataFrame({"instrument_id": ["A", "B"], "timestamp_utc": [t, t]}).merge(bars, how="left", on=["instrument_id", "timestamp_utc"], indicator=True)
    grid["observed"] = grid.pop("_merge").eq("both")
    ref = feed.adjust_signal_bars(bars, as_of_utc=t, instruments=["A", "B"])
    got_bars, got_grid = _apply_dynamic_pit_slice(SimpleNamespace(), SimpleNamespace(bar_feed=feed), bars, grid, t, {"A", "B"}, {"A", "B"})
    pd.testing.assert_frame_equal(got_bars, ref)
    pd.testing.assert_frame_equal(got_grid, grid)

    obs_a = pd.DataFrame({"instrument_id": ["A", "B"], "timestamp_utc": [t, t], "close": [50.0, 10.0], "volume": [100.0, 20.0]})
    obs_grid = pd.DataFrame({"instrument_id": ["A", "B"], "timestamp_utc": [t, t]}).merge(obs_a, how="left", on=["instrument_id", "timestamp_utc"], indicator=True)
    obs_grid["observed"] = obs_grid.pop("_merge").eq("both")
    with pytest.raises(ValueError, match="pit_factor_column_missing"):
        _apply_dynamic_pit_slice(SimpleNamespace(), SimpleNamespace(bar_feed=feed), obs_a, obs_grid, t, {"A", "B"}, {"A", "B"})


def test_dynamic_pit_empty_prefix_attrs_match_per_cutoff_reference(
    tmp_path: Path, _us_dyn_slot_mod: tuple[MarketSlot, list[str]],
) -> None:
    """B1: empty prefix matches per-cutoff collect_adjustment_attrs (empty scale attrs, aligned pit_as_of)."""
    base_slot, sessions = _us_dyn_slot_mod
    cut_ts = base_slot.bar_feed.schedule.for_session(sessions[2]).start_utc.item().to_pydatetime()
    ep_slot = _clone_us_dyn_slot(base_slot, tmp_path / "empty_prefix", sessions[:6],
                                 lambda c: c.execute("DELETE FROM market_bars_1d WHERE timestamp_utc <= ?", [cut_ts]))
    keys = ("price_scale", "price_adjusted", "price_adjustment_mode", "pit_as_of", "raw_coverage_start_utc", "raw_coverage_end_utc")
    fast_seen, ref_seen = [], []
    snap = lambda bucket: (lambda d: bucket.append((bool(d["observed"].any()), {k: v for k, v in d.attrs.items() if k in keys})))
    common = dict(stock_pool=["AAPL.XNAS", "NVDA.XNAS", "MSFT.XNAS"], data_frequency="1d", analysis_mode="cross_sectional", slot_execution_mode="pit_replay")
    fast_panel = _DynRatioBarFactor(None, "ep_fast", sessions[0], sessions[5], slot=ep_slot, on_data=snap(fast_seen), **common).get_factor_values(force_recalculate=True)
    ref_panel = _DynRatioBarFactor(None, "ep_ref", sessions[0], sessions[5], slot=replace(ep_slot, bar_feed=_wrap_per_cutoff_feed(ep_slot.bar_feed)), on_data=snap(ref_seen), **common).get_factor_values(force_recalculate=True)

    pd.testing.assert_frame_equal(fast_panel, ref_panel, check_exact=False, rtol=0.0, atol=1e-12)
    assert len(fast_seen) == 6 and any(not o for o, _ in fast_seen) and any(o for o, _ in fast_seen)
    for (f_obs, f_a), (r_obs, r_a) in zip(fast_seen, ref_seen):
        assert f_obs is r_obs and set(f_a) == set(r_a)
        if not f_obs:
            for k in ("price_scale", "price_adjusted", "price_adjustment_mode"):
                assert k not in f_a and k not in r_a
        for k in f_a:
            assert (pd.isna(f_a[k]) and pd.isna(r_a[k])) or f_a[k] == r_a[k]


@pytest.mark.parametrize("case", ["int64_money", "nullable_vol_frac", "nullable_vol_int"])
def test_dynamic_pit_grid_writeback_preserves_integer_and_nullable_dtypes(case: str) -> None:
    """B3/B4: grid write-back via reindex().array preserves missing-bar float64 and Int64->Float64 promotions."""
    from types import SimpleNamespace
    from slots.declarative.slot import DeclarativeBarFeed
    from utils.factor_core.slot_replay import _apply_dynamic_pit_slice

    feed = object.__new__(DeclarativeBarFeed)
    feed._equity_adjustment_ids = feed._required_adjustment_ids = frozenset({"A"})
    t = pd.to_datetime(["2026-03-02 14:30Z", "2026-03-02 14:35Z"])
    if case == "int64_money":
        bars = pd.DataFrame({"instrument_id": ["A"], "timestamp_utc": [t[0]], "open": [10.0], "high": [10.0],
                             "low": [10.0], "close": [10.0], "volume": [20.0], "factor": [2.0], "money": [200]})
        expected = pd.DataFrame({"instrument_id": ["A", "B"], "timestamp_utc": [t[0], t[0]]})
    else:
        vols = [21, 10] if case == "nullable_vol_frac" else [20, 10]
        mny = [200, 300] if case == "nullable_vol_frac" else pd.Series([200, 300], dtype="Int64")
        bars = pd.DataFrame({"instrument_id": ["A", "A"], "timestamp_utc": t, "open": [10.0, 12.0], "high": [10.0, 12.0],
                             "low": [10.0, 12.0], "close": [10.0, 12.0], "volume": pd.Series(vols, dtype="Int64"),
                             "factor": [2.0, 3.0], "money": mny})
        expected = pd.DataFrame({"instrument_id": ["A", "A", "B"], "timestamp_utc": [t[0], t[1], t[0]]})

    def align(frame: pd.DataFrame) -> pd.DataFrame:
        out = expected.merge(frame, how="left", on=["instrument_id", "timestamp_utc"], indicator=True)
        out["observed"] = out.pop("_merge").eq("both")
        return out

    ref = align(feed.adjust_signal_bars(bars, as_of_utc=t[-1 if case != "int64_money" else 0], instruments=["A", "B"]))
    _, got = _apply_dynamic_pit_slice(SimpleNamespace(), SimpleNamespace(bar_feed=feed),
                                      bars, align(bars), t[-1 if case != "int64_money" else 0], {"A", "B"}, {"A", "B"})
    if case == "nullable_vol_frac":
        np.testing.assert_allclose(ref.volume.to_numpy(dtype=float, na_value=np.nan), [31.5, 10.0, np.nan], rtol=0, atol=1e-12)
    pd.testing.assert_frame_equal(got, ref)


@pytest.mark.parametrize("cut_idx", [4, 8])
def test_prefetched_panel_context_single_read_and_prefix_invariance_c1(cut_idx: int) -> None:
    """C1 (I1): PrefetchedPanelContext reads _get_raw_data_for_factor once and preserves <= T1 values & attrs."""
    dates, stocks = pd.bdate_range("2026-01-05", periods=12), ["000001.XSHE", "000002.XSHE", "000003.XSHE"]
    base = pd.DataFrame([
        {"date": d, "code": s, "close": (20.0 + i * (j + 1) * 0.5) / (1.0 if i < 6 else 2.5),
         "volume": (100.0 + i * 5.0) * (1.0 if i < 6 else 2.5), "factor": 1.0 if i < 6 else 2.5}
        for i, d in enumerate(dates) for j, s in enumerate(stocks)])
    base.attrs["raw_coverage_start_utc"], base.attrs["raw_coverage_end_utc"] = pd.Timestamp(dates[0], tz="UTC"), pd.Timestamp(dates[-1], tz="UTC")
    base.attrs["raw_coverage_by_instrument"] = {s: (pd.Timestamp(dates[0], tz="UTC"), pd.Timestamp(dates[-1], tz="UTC")) for s in stocks}

    class _PrefetchedProbe(FactorBase):
        def __init__(self, frame: pd.DataFrame, *a, **kw):
            self._frame, self.fetch_calls, self.seen_attrs = frame, 0, []
            super().__init__(*a, **kw)
        def _get_raw_data_for_factor(self) -> pd.DataFrame: self.fetch_calls += 1; return self._frame.copy(deep=True)
        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            self.seen_attrs.append((pd.Timestamp(data["date"].max()), pd.Timestamp(data.attrs["raw_coverage_end_utc"]).tz_localize(None), pd.Timestamp(data.attrs["pit_as_of"])))
            wide = data.pivot(index="date", columns="code", values="close").sort_index(); return wide / wide.rolling(3, min_periods=2).mean() - 1.0

    f_full = _PrefetchedProbe(base, None, "p_full", "2026-01-05", "2026-01-20", stock_pool=stocks, data_bindings={}, pit_enabled=True)
    out_full = f_full.get_factor_values_unfiltered()
    assert f_full.fetch_calls == 1 and len(f_full.seen_attrs) == 12 and all(cov <= mx and pa == mx for mx, cov, pa in f_full.seen_attrs)
    assert {"raw_fetch_seconds", "pit_seconds", "calculate_seconds", "total_seconds"} <= set(f_full.last_performance_metrics)
    t1 = dates[cut_idx]; trunc = base.loc[base["date"] <= t1].copy(deep=True)
    trunc.attrs["raw_coverage_end_utc"], trunc.attrs["raw_coverage_by_instrument"] = pd.Timestamp(t1, tz="UTC"), {s: (pd.Timestamp(dates[0], tz="UTC"), pd.Timestamp(t1, tz="UTC")) for s in stocks}
    out_trunc = (f_tr := _PrefetchedProbe(trunc, None, "p_tr", "2026-01-05", str(t1.date()), stock_pool=stocks, data_bindings={}, pit_enabled=True)).get_factor_values_unfiltered()
    tamper = base.copy(deep=True); tamper.loc[tamper["date"] > t1, ["close", "factor"]] = [1e6, 33.3]
    out_tamper = (f_tm := _PrefetchedProbe(tamper, None, "p_tm", "2026-01-05", "2026-01-20", stock_pool=stocks, data_bindings={}, pit_enabled=True)).get_factor_values_unfiltered().loc[:t1]
    assert f_tr.fetch_calls == 1 and f_tm.fetch_calls == 1 and f_tr.seen_attrs == f_full.seen_attrs[:cut_idx + 1] and f_tm.seen_attrs[:cut_idx + 1] == f_full.seen_attrs[:cut_idx + 1]
    pd.testing.assert_frame_equal(out_trunc, out_full.loc[:t1], check_exact=False, rtol=0.0, atol=1e-12)
    pd.testing.assert_frame_equal(out_tamper, out_full.loc[:t1], check_exact=False, rtol=0.0, atol=1e-12)
    np.testing.assert_array_equal(out_trunc.isna(), out_full.loc[:t1].isna())


@pytest.fixture(scope="module")
def _cn_pit_dbs_mod(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, list[str], pd.DataFrame, pd.DataFrame]:
    """Module-level A-share 5m + 1d DuckDB templates and baseline outputs for C1/C3."""
    from data_pipeline.loaders.market_bar_importer import import_market_bars
    from utils.market_db.storage import init_market_db

    work, days = tmp_path_factory.mktemp("cn_scale_mod"), ["2024-01-02", "2024-01-03", "2024-01-04"]
    db5, db1, profile = work / "cn5m.duckdb", work / "cn1d.duckdb", load_market_db_profile_yaml("config/markets/cn_equity/database.yaml")
    init_market_db(db5, profile); init_market_db(db1, profile)
    rows5 = [{"stock_code": s, "date": pd.Timestamp(f"{day} {hhmm}"), "open": (50.0 + i * 2.0 + j + off) / fv, "high": (50.0 + i * 2.0 + j + off) / fv,
              "low": (50.0 + i * 2.0 + j + off) / fv, "close": (50.0 + i * 2.0 + j + off) / fv, "volume": (100.0 + j * 10.0) * fv,
              "money": (50.0 + i * 2.0 + j + off) * (100.0 + j * 10.0), "factor": fv, "adj_factor": fv, "paused": 0}
             for j, s in enumerate(["000001.XSHE", "000002.XSHE"]) for i, day in enumerate(days)
             for fv in (1.0 if i < 2 else 2.0,) for hhmm, off in (("09:35:00", 0.0), ("15:00:00", 1.0))]
    with duckdb.connect(str(db5)) as conn: conn.from_df(pd.DataFrame(rows5)).create("price_data_5m")
    sched = BarSchedule(SessionCalendar("XSHG", days[0], days[-1]), "1d", bucket_strategy="session")
    rows1 = [{"timestamp_utc": sched.for_session(day).start_utc.item(), "instrument_id": s, "frequency": "1d",
              "open": (px := (50.0 + i * 2.0 + j) / fv), "high": px * 1.01, "low": px * 0.99, "close": px,
              "volume": (100.0 + j * 10.0) * fv, "factor": fv, "source": "synthetic", "data_version": "v1"}
             for j, s in enumerate(["000001.XSHE", "000002.XSHE"]) for i, day in enumerate(days) for fv in (1.0 if i < 2 else 2.0,)]
    meta = pd.DataFrame([{"instrument_id": s, "exchange": "XSHE", "asset_class": "equity", "calendar_id": "XSHG", "rth_reference_calendar": "XSHG", "timezone": "Asia/Shanghai", "price_adjustment": "split_dividend_factor"} for s in ("000001.XSHE", "000002.XSHE")])
    with duckdb.connect(str(db1)) as conn:
        import_market_bars(conn, pd.DataFrame(rows1), meta)
        conn.execute("CREATE VIEW price_data AS SELECT instrument_id AS stock_code, CAST(timestamp_utc AT TIME ZONE 'Asia/Shanghai' AS DATE) AS date, open, high, low, close, volume, factor FROM market_bars_1d")
    bf5 = _DynRatioBarFactor(None, "cn5_b", days[0], days[-1], stock_pool=["000001.XSHE", "000002.XSHE"], duckdb_path=str(db5), data_frequency="5m", analysis_mode="cross_sectional", pit_enabled=True)
    clk = bf5._slot_clock(); t2 = clk.loc[(clk["timestamp_utc"] + pd.Timedelta(minutes=5)).dt.tz_convert("Asia/Shanghai").dt.strftime("%H:%M").eq("09:35") & clk["session_id"].isin(days[1:])].reset_index(drop=True)
    base5 = bar_bridge._pit_replay_slot_values(bf5, clk, t2, force_recalculate=True, calculate=True); bf5.close()
    bf1 = _DynRatioPanelFactor(None, "cn1_b", days[0], days[-1], stock_pool=["000001.XSHE", "000002.XSHE"], duckdb_path=str(db1), data_frequency="daily", pit_enabled=True)
    base1 = bf1.get_factor_values(force_recalculate=True); bf1.close()
    return db5, db1, days, base5, base1


def test_ashare_bar_public_entrypoint_single_read_and_prefix_invariance_c1(
    tmp_path: Path, _cn_pit_dbs_mod: tuple[Path, Path, list[str], pd.DataFrame, pd.DataFrame],
) -> None:
    """C1 (I1): A-share 5m Bar public entrypoint single-read + sparse 5m/1d prefix invariance & attrs parity."""
    import shutil

    src5, _, days, _, _ = _cn_pit_dbs_mod
    db = tmp_path / "cn_c1.duckdb"; shutil.copy2(src5, db)

    class _LightBarRatio(FactorBase):
        def __init__(self, *a, on_data=None, **kw): self._on_data = on_data; super().__init__(*a, **kw)
        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            if self._on_data is not None: self._on_data(data)
            fv = (data["close"] / data["close"].mean()) - 1.0 + 0.01 * (data["close"] * data["volume"] / 1e4)
            return pd.DataFrame({"timestamp_utc": data["timestamp_utc"].array, "instrument_id": data["instrument_id"].to_numpy(), "factor_value": fv.to_numpy(dtype=float)})

    kw = dict(stock_pool=["000001.XSHE"], duckdb_path=str(db), data_frequency="5m", analysis_mode="cross_sectional", pit_enabled=True, pit_factor_column="adj_factor")
    def run(tag: str, end: str):
        snaps, calls = [], [0]
        f = _LightBarRatio(None, tag, days[1], end, on_data=lambda d: snaps.append((d.timestamp_utc.max(), d.attrs["raw_coverage_end_utc"], d.attrs["pit_as_of"])), **kw)
        orig = f.slot.bar_feed.read_signal_bars
        f.slot.bar_feed.read_signal_bars = lambda *a, **k: (calls.__setitem__(0, calls[0] + 1), orig(*a, **k))[1]
        clk = f._slot_clock()
        sparse = clk.loc[clk.timestamp_utc.dt.tz_convert("Asia/Shanghai").dt.strftime("%H:%M").isin(["09:30", "14:55"])].reset_index(drop=True)
        f._slot_clock = lambda: sparse
        out = f.get_factor_values(force_recalculate=True)
        assert calls == [1] and f.last_slot_execution_mode == "pit_replay" and out.notna().any().any() and len(snaps) == len(sparse)
        f.close(); return out, snaps
    full, sf = run("full", days[-1]); trunc, st = run("trunc", days[1])
    with duckdb.connect(str(db)) as conn: conn.execute("UPDATE price_data_5m SET close=1e6, adj_factor=33.3 WHERE date >= TIMESTAMP '2024-01-04'")
    tamper, sm = run("tamper", days[-1])
    pd.testing.assert_frame_equal(trunc, full.loc[trunc.index], check_exact=False, rtol=0.0, atol=1e-12)
    pd.testing.assert_frame_equal(trunc, tamper.loc[trunc.index], check_exact=False, rtol=0.0, atol=1e-12)
    assert st == sf[:len(st)] == sm[:len(st)]


@pytest.mark.parametrize("market", ["ashare", "us_equity"])
@pytest.mark.parametrize("scale_k", [0.05, 3.7, 50.0])
def test_unified_dispatch_scale_invariance_ashare_and_us_equity_c3(
    tmp_path: Path, _us_dyn_slot_mod: tuple[MarketSlot, list[str]], _us_dyn_base_panel_mod: pd.DataFrame,
    _cn_pit_dbs_mod: tuple[Path, Path, list[str], pd.DataFrame, pd.DataFrame], market: str, scale_k: float,
) -> None:
    """C3 (I7): unified dispatch_causal_slot_values preserves scale invariance across A-share and us_equity."""
    import shutil

    if market == "us_equity":
        base_slot, sessions = _us_dyn_slot_mod; instruments = ["AAPL.XNAS", "NVDA.XNAS", "MSFT.XNAS"]
        scaled_slot = _clone_us_dyn_slot(base_slot, tmp_path / f"us_k_{scale_k}", sessions, lambda c: c.execute(
            "UPDATE market_bars_1d SET open = open * ?, high = high * ?, low = low * ?, close = close * ?, volume = volume / ? WHERE instrument_id != 'MSFT.XNAS'", [scale_k] * 5))
        kw = dict(stock_pool=instruments, data_frequency="1d", analysis_mode="cross_sectional", slot_execution_mode="pit_replay")
        scaled_out = _DynRatioBarFactor(None, "us_scaled", sessions[0], sessions[-1], slot=scaled_slot, **kw).get_factor_values(force_recalculate=True)
        if np.isclose(scale_k, 3.7):
            ref_out = _DynRatioBarFactor(None, "us_ref", sessions[0], sessions[-1], slot=replace(scaled_slot, bar_feed=_wrap_per_cutoff_feed(scaled_slot.bar_feed)), **kw).get_factor_values(force_recalculate=True)
            pd.testing.assert_frame_equal(scaled_out, ref_out, check_exact=False, rtol=0.0, atol=1e-12)
        base_out = _us_dyn_base_panel_mod
    else:
        src5, src1, days, base_out, base1 = _cn_pit_dbs_mod
        db5, db1 = tmp_path / f"cn5_{scale_k}.duckdb", tmp_path / f"cn1_{scale_k}.duckdb"
        shutil.copy2(src5, db5); shutil.copy2(src1, db1)
        with duckdb.connect(str(db5)) as conn: conn.execute("UPDATE price_data_5m SET open = open * ?, high = high * ?, low = low * ?, close = close * ?, volume = volume / ?", [scale_k] * 5)
        with duckdb.connect(str(db1)) as conn: conn.execute("UPDATE market_bars_1d SET open = open * ?, high = high * ?, low = low * ?, close = close * ?, volume = volume / ?", [scale_k] * 5)
        kw5 = dict(stock_pool=["000001.XSHE", "000002.XSHE"], duckdb_path=str(db5), data_frequency="5m", analysis_mode="cross_sectional", pit_enabled=True)
        sf = _DynRatioBarFactor(None, "cn5_s", days[0], days[-1], **kw5)
        clk = sf._slot_clock(); t2 = clk.loc[(clk["timestamp_utc"] + pd.Timedelta(minutes=5)).dt.tz_convert("Asia/Shanghai").dt.strftime("%H:%M").eq("09:35") & clk["session_id"].isin(days[1:])].reset_index(drop=True)
        scaled_out = bar_bridge._pit_replay_slot_values(sf, clk, t2, force_recalculate=True, calculate=True)
        assert scaled_out["factor_value"].notna().all()
        if np.isclose(scale_k, 3.7):
            rf = _DynRatioBarFactor(None, "cn5_ref", days[0], days[-1], **kw5); rf.slot = replace(rf.slot, bar_feed=_wrap_per_cutoff_feed(rf.slot.bar_feed))
            pd.testing.assert_frame_equal(scaled_out, bar_bridge._pit_replay_slot_values(rf, clk, t2, force_recalculate=True, calculate=True), check_exact=False, rtol=0.0, atol=1e-12); rf.close()
        sf.close()
        s1f = _DynRatioPanelFactor(None, "cn1_s", days[0], days[-1], stock_pool=["000001.XSHE", "000002.XSHE"], duckdb_path=str(db1), data_frequency="daily", pit_enabled=True)
        pd.testing.assert_frame_equal(base1, s1f.get_factor_values(force_recalculate=True), check_exact=False, rtol=0.0, atol=1e-12); s1f.close()

    pd.testing.assert_frame_equal(base_out, scaled_out, check_exact=False, rtol=0.0, atol=1e-12)
    np.testing.assert_array_equal(base_out.isna(), scaled_out.isna())


def test_slot_clock_instantiates_bar_schedule_once_per_calendar_group(monkeypatch: pytest.MonkeyPatch) -> None:
    """slot_clock() constructs BarSchedule once per (calendar, strategy) across multi-bar grids."""
    from types import SimpleNamespace
    import utils.time_axis as time_axis
    from utils.factor_core import slot_replay
    from utils.time_axis import Frequency

    orig_bar_schedule = time_axis.BarSchedule
    instantiations = 0

    def _counting_bar_schedule(*args, **kwargs):
        nonlocal instantiations
        instantiations += 1
        return orig_bar_schedule(*args, **kwargs)

    monkeypatch.setattr(time_axis, "BarSchedule", _counting_bar_schedule)
    cal = SessionCalendar("NQ", "2026-12-01", "2026-12-02")
    fake_factor = SimpleNamespace(
        slot=SimpleNamespace(calendar=cal, universe=SimpleNamespace(), bar_feed=SimpleNamespace()),
        _frequency_route=SimpleNamespace(frequency=Frequency.parse("1min")),
        session_view="ETH",
        all_stocks=["NQZ26.CME", "NQH27.CME"],
        start_date="2026-12-01",
        end_date="2026-12-02",
    )
    t0 = time.perf_counter()
    clock = slot_replay.slot_clock(fake_factor, lambda _feed, _freq, _inst: "segment_anchored")
    elapsed = time.perf_counter() - t0
    assert instantiations == 1
    assert len(clock) == 2 * 2760
    assert (clock["signal_available_at"] > clock["timestamp_utc"]).all()
    assert elapsed < 1.0


def test_multistock_bar_grid_pit_replay_attrs_isolation_and_zero_drift(
    _us_dyn_slot_mod: tuple[MarketSlot, list[str]],
) -> None:
    """multi-instrument bar_grid pit_replay (remember=True) isolates window_bars/raw attrs with 0 drift."""
    from utils.factor_core import slot_fast_path, slot_replay

    slot, sessions = _us_dyn_slot_mod
    instruments = ["AAPL.XNAS", "NVDA.XNAS", "MSFT.XNAS"]

    class _MutatingBarFactor(_DynRatioBarFactor):
        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            out = super().calculate_factor(data)
            data.attrs.setdefault("calendar_hash", {})["AAPL.XNAS"] = "TAMPERED"
            data.attrs.setdefault("raw_coverage_by_instrument", {})["AAPL.XNAS"] = (pd.NaT, pd.NaT)
            if data.attrs.get("instrument_metadata"):
                data.attrs["instrument_metadata"][0]["timezone"] = "TAMPERED"
            return out

    fast_f = _MutatingBarFactor(
        None, "m_fast", sessions[0], sessions[-1], stock_pool=instruments, slot=slot,
        data_frequency="1d", analysis_mode="cross_sectional", slot_execution_mode="pit_replay",
    )
    ref_f = _DynRatioBarFactor(
        None, "m_ref", sessions[0], sessions[-1], stock_pool=instruments,
        slot=replace(slot, bar_feed=_wrap_per_cutoff_feed(slot.bar_feed)),
        data_frequency="1d", analysis_mode="cross_sectional", slot_execution_mode="pit_replay",
    )
    fast_panel = fast_f.get_factor_values(force_recalculate=True)
    ref_panel = ref_f.get_factor_values(force_recalculate=True)
    pd.testing.assert_frame_equal(fast_panel, ref_panel, check_exact=False, rtol=0.0, atol=1e-12)
    assert fast_panel.attrs["factor_input_fingerprint"]["factor_input_sha256"] == ref_panel.attrs["factor_input_fingerprint"]["factor_input_sha256"]
    assert fast_f.market_bars.attrs["calendar_hash"] == ref_f.market_bars.attrs["calendar_hash"]
    assert fast_f.market_bars.attrs["raw_coverage_by_instrument"] == ref_f.market_bars.attrs["raw_coverage_by_instrument"]
    assert all(m.get("timezone") != "TAMPERED" for m in fast_f.market_bars.attrs["instrument_metadata"])

    # Direct reader check: window_bars.attrs and raw.attrs share no mutable references, and align rejects bad targets.
    clk = fast_f._slot_clock()
    full_bars, full_grid, full_cals = bar_bridge._read_slot_bars_uncached(fast_f, expected=clk, adjust_signal=False)
    full_bars.attrs["custom_nested"] = {"flag": 1}
    reader = slot_replay.make_prefetched_bar_reader(
        clk, full_bars, full_grid, full_cals, "1d", slot=slot,
        metadata_for_fn=bar_bridge._metadata_for, fallback_reader=bar_bridge._read_slot_bars_uncached,
        raw_coverage_attrs_fn=bar_bridge._raw_coverage_attrs, dynamic_pit=False,
    )
    t_cut = sorted(clk["timestamp_utc"].unique())[1]
    exp = clk.loc[clk["timestamp_utc"].le(t_cut)]
    win_bars, raw_grid, _ = reader(fast_f, expected=exp, as_of=exp["signal_available_at"].max())
    raw_grid.attrs["calendar_hash"]["AAPL.XNAS"] = "MUT"
    raw_grid.attrs["raw_coverage_by_instrument"]["AAPL.XNAS"] = (pd.NaT, pd.NaT)
    raw_grid.attrs["instrument_metadata"][0]["timezone"] = "MUT"
    raw_grid.attrs["custom_nested"]["flag"] = 99
    assert win_bars.attrs["calendar_hash"]["AAPL.XNAS"] != "MUT"
    assert win_bars.attrs["raw_coverage_by_instrument"]["AAPL.XNAS"][0] is not pd.NaT
    assert win_bars.attrs["instrument_metadata"][0]["timezone"] != "MUT"
    assert win_bars.attrs["custom_nested"]["flag"] == 1
    t0_targets = exp.loc[exp["timestamp_utc"].eq(t_cut), ["timestamp_utc", "instrument_id"]]
    rev_raw = raw_grid.iloc[::-1].reset_index(drop=True)
    rev_res = slot_fast_path.align_validated_bar_values(
        rev_raw, rev_raw[["timestamp_utc", "instrument_id"]].assign(factor_value=1.0), None, "factor", t0_targets,
    )
    assert rev_res is not None and len(rev_res) == len(t0_targets)
    with pytest.raises(pd.errors.MergeError):
        dup_t = t0_targets.iloc[[0, 0]]
        slot_fast_path.align_validated_bar_values(
            raw_grid, raw_grid[["timestamp_utc", "instrument_id"]].assign(factor_value=1.0), None, "factor", dup_t,
        )
    fast_f.close(); ref_f.close()


def test_prefetched_reader_mutable_numpy_metadata_isolated() -> None:
    """Gate 1: mutable structured np.void metadata must stay isolated across window, raw, and next cutoffs."""
    from utils.factor_core import slot_replay
    from utils.factor_core.bar_bridge import _raw_coverage_attrs

    ts = pd.date_range("2025-01-02", periods=2, tz="UTC")
    clock = pd.DataFrame({"instrument_id": ["A", "A"], "timestamp_utc": ts, "signal_available_at": ts})
    bars = clock[["timestamp_utc", "instrument_id"]].copy()
    flag = np.array([(1,)], dtype=[("flag", "i8")])[0]
    bars.attrs = {"instrument_metadata": [{"instrument_id": "A", "custom_field": flag}]}
    grid = bars.assign(observed=True)
    grid.attrs = {}
    reader = slot_replay.make_prefetched_bar_reader(
        clock, bars, grid, {}, "1d", fallback_reader=lambda *a, **k: None, raw_coverage_attrs_fn=_raw_coverage_attrs,
    )
    win, raw, _ = reader(None, expected=clock.iloc[:1], as_of=ts[0])
    raw.attrs["instrument_metadata"][0]["custom_field"]["flag"] = 99
    _, nxt, _ = reader(None, expected=clock, as_of=ts[1])
    assert win.attrs["instrument_metadata"][0]["custom_field"]["flag"] == 1
    assert nxt.attrs["instrument_metadata"][0]["custom_field"]["flag"] == 1


def test_replay_us_clock_does_not_read_future(tmp_path: Path, _imm_slot_mod: MarketSlot) -> None:
    """CB-1 (I1/I2): us-unit UTC timestamps in clock/slot_clock/fast-align do not leak future bars."""
    from utils.factor_core import slot_fast_path

    sched = BarSchedule(SessionCalendar("XNYS", "2024-01-02", "2024-01-05"), "1d")
    ts_utc = [sched.for_session(d.strftime("%Y-%m-%d"))["start_utc"].iloc[0] for d in SessionCalendar("XNYS", "2024-01-02", "2024-01-05").sessions()]

    class _MeanFactor(FactorBase):
        def calculate_factor(self, d: pd.DataFrame) -> pd.DataFrame:
            assert d.attrs["raw_coverage_end_utc"] <= self._slot_input_window[1]
            return d[["timestamp_utc", "instrument_id"]].assign(factor_value=d.close.mean())

    def run(unit: str, end: str, *, slot_obj: MarketSlot = _imm_slot_mod, override_clk: bool = True) -> pd.DataFrame:
        f = _MeanFactor(None, f"mean_{unit}_{end}", "2024-01-02", end, stock_pool=["AGRIC_VW.KFDL"], slot=slot_obj,
                        data_frequency="1d", analysis_mode="cross_sectional", slot_execution_mode="pit_replay", cache_dir=None)
        try:
            if override_clk:
                clk = f._slot_clock()
                clk["signal_available_at"] = clk["signal_available_at"].astype(f"datetime64[{unit}, UTC]")
                f._slot_clock = lambda: clk
            return f.get_factor_values(force_recalculate=True)
        finally:
            f.close()

    ns_full, us_full, us_trunc = run("ns", "2024-01-05"), run("us", "2024-01-05"), run("us", "2024-01-03")
    pd.testing.assert_frame_equal(ns_full, us_full, check_exact=True)
    pd.testing.assert_frame_equal(us_full.iloc[:2], us_trunc, check_exact=True)

    # Also cover CalendarSlot.bar_grid returning datetime64[us, UTC] and tamper close=300.0 after T1
    tamper_slot = _build_duckdb_slot(tmp_path, start="2024-01-02", end="2024-01-05", instruments=("AGRIC_VW.KFDL",))
    with duckdb.connect(str(tmp_path / "kf_test.duckdb")) as conn:
        for i, px in enumerate((10.0, 20.0, 30.0, 40.0)):
            conn.execute("UPDATE public_bars_1d SET open=?, high=?, low=?, close=? WHERE timestamp_utc=?", [px, px, px, px, ts_utc[i].to_pydatetime()])
    ref_t = run("ns", "2024-01-05", slot_obj=tamper_slot, override_clk=False)
    with duckdb.connect(str(tmp_path / "kf_test.duckdb")) as conn:
        conn.execute("UPDATE public_bars_1d SET close=300.0 WHERE timestamp_utc > ?", [ts_utc[1].to_pydatetime()])
    tamper_us = run("us", "2024-01-05", slot_obj=tamper_slot)
    assert ref_t.iloc[:, 0].tolist() == [10.0, 15.0, 20.0, 25.0]
    assert tamper_us.iloc[:, 0].tolist() == [10.0, 15.0, 110.0, 157.5]
    pd.testing.assert_frame_equal(tamper_us.iloc[:2], ref_t.iloc[:2], check_exact=True)

    class _UsCalWrapper:
        @property
        def calendar_hash(self): return _imm_slot_mod.calendar.calendar_hash
        def sessions(self, *a, **kw): return _imm_slot_mod.calendar.sessions(*a, **kw)
        def session_at(self, *a, **kw): return _imm_slot_mod.calendar.session_at(*a, **kw)
        def __getattr__(self, n): return getattr(_imm_slot_mod.calendar, n)
        def bar_grid(self, *a, **kw):
            g = _imm_slot_mod.calendar.bar_grid(*a, **kw)
            avail = pd.DatetimeIndex([sched.available_at(t) for t in g["timestamp_utc"]], tz="UTC").as_unit("us")
            return g.assign(timestamp_utc=g["timestamp_utc"].astype("datetime64[us, UTC]"), signal_available_at=avail)

    us_cal_full = run("us_cal", "2024-01-05", slot_obj=replace(_imm_slot_mod, calendar=_UsCalWrapper()), override_clk=False)
    pd.testing.assert_frame_equal(ns_full, us_cal_full, check_exact=True)
    raw_k = pd.DataFrame({"timestamp_utc": [ts_utc[0], ts_utc[0]], "instrument_id": ["A", "B"], "observed": [True, True]})
    out_us = raw_k[["timestamp_utc", "instrument_id"]].assign(timestamp_utc=raw_k["timestamp_utc"].astype("datetime64[us, UTC]"), factor_value=[1.0, 2.0])
    got_us = slot_fast_path.align_validated_bar_values(raw_k, out_us, None, "factor", out_us[["timestamp_utc", "instrument_id"]])
    assert got_us is not None and got_us["factor_value"].tolist() == [1.0, 2.0]


def test_fast_bar_align_preserves_nullable_integer_rank(tmp_path: Path) -> None:
    """CB-2: Int64/int64 [2**53, 2**53+1] rank difference survives align_validated_bar_values & FactorBase."""
    from utils.factor_core.slot_fast_path import align_validated_bar_values

    t = pd.Timestamp("2024-01-02", tz="UTC")
    keys = ["timestamp_utc", "instrument_id"]
    raw = pd.DataFrame({"timestamp_utc": [t, t], "instrument_id": ["A", "B"], "observed": [True, True]})
    for dt in ("Int64", "int64"):
        out = raw[keys].assign(factor_value=pd.array([2**53, 2**53 + 1], dtype=dt))
        got = align_validated_bar_values(raw, out, None, "factor", raw[keys])
        if got is not None:
            assert [int(v) for v in got.factor_value] == [2**53, 2**53 + 1]
    f64 = align_validated_bar_values(raw, raw[keys].assign(factor_value=pd.array([1.5, pd.NA], dtype="Float64")), None, "factor", raw[keys])
    assert f64 is not None and f64["factor_value"].iloc[0] == 1.5 and np.isnan(f64["factor_value"].iloc[1])

    syms = ("AGRIC_VW.KFDL", "FOOD_VW.KFDL")
    slot = _build_duckdb_slot(tmp_path, start="2024-01-02", end="2024-01-03", instruments=syms)
    for dt in ("Int64", "int64"):
        class _BigIntBarFactor(FactorBase):
            def calculate_factor(self, d: pd.DataFrame) -> pd.DataFrame:
                vals = np.where(d["instrument_id"] == syms[0], 2**53, 2**53 + 1)
                return d[keys].assign(factor_value=pd.array(vals, dtype=dt))

        f = _BigIntBarFactor(None, f"big_int_{dt}", "2024-01-02", "2024-01-03", stock_pool=list(syms), slot=slot,
                             data_frequency="1d", analysis_mode="cross_sectional", slot_execution_mode="pit_replay", cache_dir=None)
        try:
            res = f.get_factor_values(force_recalculate=True)
        finally:
            f.close()
        assert int(res.iloc[0][syms[1]]) - int(res.iloc[0][syms[0]]) == 1


@pytest.fixture(scope="module")
def _cn5_i4_mod(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, list[str], list[str], pd.DataFrame]:
    """Module-level A-share 5m DuckDB and full-pool baseline for I4 exit/re-entry test."""
    from utils.market_db.storage import init_market_db

    db = tmp_path_factory.mktemp("cn5_i4") / "cn5_i4.duckdb"
    syms = ["000001.XSHE", "000002.XSHE", "600000.XSHG"]
    days = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2024-01-02", periods=3)]
    init_market_db(db, load_market_db_profile_yaml("config/markets/cn_equity/database.yaml"))
    rows = [{"stock_code": s, "date": pd.Timestamp(f"{d} {t}"), **dict.fromkeys(("open", "high", "low", "close"), (50.0 + i * 1.7 + j * 3 + k) / fv),
             "volume": 100.0 * fv, "money": 5e3, "factor": fv, "paused": 0}
            for j, s in enumerate(syms) for i, d in enumerate(days) for fv in ((1.0 if i < 2 else 2.0),)
            for k, t in enumerate(("09:35:00", "09:40:00", "09:45:00", "15:00:00"))]
    with duckdb.connect(str(db)) as conn:
        conn.from_df(pd.DataFrame(rows)).create("price_data_5m")
    f = _DynRatioBarFactor(None, "i4_full", days[0], days[-1], stock_pool=syms, duckdb_path=str(db),
                           data_frequency="5m", analysis_mode="cross_sectional", pit_enabled=True)
    try:
        full = f.get_factor_values(force_recalculate=True)
    finally:
        f.close()
    return db, syms, days, full


@pytest.mark.parametrize("mode", ["raw", "factor", "both"])
def test_ashare_bar_grid_dynamic_pool_exit_reentry_i4(
    _cn5_i4_mod: tuple[Path, list[str], list[str], pd.DataFrame], mode: str,
) -> None:
    """CB-7 (I4): A-share 5m bar_grid dynamic pool masks exit and isolates re-entry history."""
    db, syms, days, full = _cn5_i4_mod
    pools = {days[0]: syms, days[1]: syms[1:], days[2]: syms}
    f = _DynRatioBarFactor(None, f"i4_{mode}", days[0], days[-1], stock_pool=syms, duckdb_path=str(db),
                           data_frequency="5m", analysis_mode="cross_sectional", pit_enabled=True,
                           use_dynamic_pool=True, dynamic_pool_mode=mode, stock_pools_by_period=pools)
    try:
        pooled = f.get_factor_values(force_recalculate=True)
    finally:
        f.close()
    local_ts = pooled.index.tz_convert("Asia/Shanghai")
    day = local_ts.strftime("%Y-%m-%d")
    hhmm = local_ts.strftime("%H:%M:%S")
    outp = day == days[1]
    assert pooled.loc[outp, syms[0]].isna().all()
    assert pooled.loc[day == days[2], syms[0]].notna().any()
    pd.testing.assert_frame_equal(pooled[syms[1:]], full[syms[1:]])
    if mode == "factor":
        pd.testing.assert_series_equal(pooled.loc[~outp, syms[0]], full.loc[~outp, syms[0]])
    else:
        # Bar-grid timestamps are bar-start (09:30/09:35/09:40 for bar-end 09:35/09:40/09:45):
        # 09:30 stays NaN (no stale days[0] 15:00 stitching across masked days[1]);
        # 09:35 isolates out-of-pool days[1] 15:00 from the 3-bar window; 09:40 recovers cleanly.
        assert pooled.loc[(day == days[2]) & (hhmm == "09:30:00"), syms[0]].isna().all()
        assert pooled.loc[(day == days[2]) & (hhmm == "09:35:00"), syms[0]].notna().all()
        assert (pooled.loc[day == days[2], syms[0]] - full.loc[day == days[2], syms[0]]).abs().max() > 1e-3
        pd.testing.assert_series_equal(
            pooled.loc[(day == days[2]) & (hhmm == "09:40:00"), syms[0]],
            full.loc[(day == days[2]) & (hhmm == "09:40:00"), syms[0]],
        )


def test_windowed_pit_replay_contract_and_one_pass_complexity_ce5(monkeypatch: pytest.MonkeyPatch) -> None:
    """CE-5/B4 (I1/I7): windowed_pit_replay enforces <=W, matches windowed ref, differs from full-prefix, and scales O(T*W*S)."""
    from backtest_and_analysis.evaluation.causal_gate import verify_factor_causality
    from utils import pit_replay
    from utils.contracts.factor_contract import FactorContract

    dates, stocks = pd.bdate_range("2024-01-02", periods=15), ["000001.XSHE", "000002.XSHE"]
    raw = pd.DataFrame([
        (s, d, (10.0 + si + 0.3 * di) / (2.0 if di >= 9 else 1.0), 2.0 if di >= 9 else 1.0)
        for si, s in enumerate(stocks) for di, d in enumerate(dates)
    ], columns=["code", "date", "close", "factor"])
    seen_days: list[int] = []

    class _ExpandingNominalFactor(FactorBase):
        FACTOR_CONTRACT = FactorContract(lookback_sessions=5, required_fields=("close",))
        def _get_raw_data_for_factor(self) -> pd.DataFrame: return raw.copy()
        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            seen_days.append(pd.to_datetime(data["date"]).dt.normalize().nunique())
            return data.pivot(index="date", columns="code", values="close").sort_index().expanding().mean()

    class _FullPrefixRef(_ExpandingNominalFactor):
        FACTOR_CONTRACT = None

    full_ref = _FullPrefixRef(None, "full_ref", str(dates[0].date()), str(dates[-1].date()), stock_pool=stocks, data_bindings={}, pit_enabled=True)
    full_out = full_ref.get_factor_values(force_recalculate=True)
    seen_days.clear()
    win_ref = _ExpandingNominalFactor(None, "win_ref", str(dates[0].date()), str(dates[-1].date()), stock_pool=stocks, data_bindings={}, pit_enabled=True)
    ref_out = win_ref.get_factor_values(force_recalculate=True)
    assert full_ref.last_performance_metrics["pit_execution_mode"] == "pit_replay" and max(seen_days) == 5 and len(seen_days) == len(dates)

    gated = _ExpandingNominalFactor(None, "win_gated", str(dates[0].date()), str(dates[-1].date()), stock_pool=stocks, data_bindings={}, pit_enabled=True)
    assert verify_factor_causality(gated, n_truncations=2, n_pit_samples=4, seed=42).ok
    seen_days.clear()
    fast_out = gated.get_factor_values(force_recalculate=True)
    pd.testing.assert_frame_equal(fast_out, ref_out, check_exact=False, rtol=1e-12, atol=1e-12)
    assert float((fast_out - full_out).abs().max().max()) > 1e-3
    assert gated.last_performance_metrics["pit_execution_mode"] == "windowed_pit_replay" and fast_out.attrs["factor_input_fingerprint"]["effective_pit_window"] == 5
    assert max(seen_days) == 5 and len(seen_days) == len(dates) - 4

    slice_rows: list[int] = []
    orig_slice = pit_replay._slice_days_frame
    monkeypatch.setattr(pit_replay, "_slice_days_frame", lambda *a: (s := orig_slice(*a), slice_rows.append(len(s)))[0])
    for t_days in (30, 120):
        dt_t = pd.bdate_range("2024-01-02", periods=t_days)
        raw_t = pd.DataFrame([(s, d, 10.0 + i, 1.0) for s in stocks for i, d in enumerate(dt_t)], columns=["code", "date", "close", "factor"])
        slice_rows.clear()
        f_t = _ExpandingNominalFactor(None, f"w_scale_{t_days}", str(dt_t[0].date()), str(dt_t[-1].date()), stock_pool=stocks, data_bindings={}, pit_enabled=True)
        f_t._get_raw_data_for_factor = lambda r=raw_t: r.copy()
        f_t.get_factor_values(force_recalculate=True)
        assert max(slice_rows) <= 5 * len(stocks) and sum(slice_rows) <= t_days * 5 * len(stocks)
    monkeypatch.undo()

    d40, s10 = pd.bdate_range("2024-01-02", periods=40), [f"{i:06d}.XSHE" for i in range(1, 11)]
    raw40 = pd.DataFrame([(s, d, (20.0 + si + 0.25 * di) / (2.0 if di >= 20 else 1.0), 100.0 * (2.0 if di >= 20 else 1.0), 2.0 if di >= 20 else 1.0) for si, s in enumerate(s10) for di, d in enumerate(d40)], columns=["code", "date", "close", "volume", "factor"])
    op_calls = 0

    class _OnePassRatioFactor(FactorBase):
        CAUSAL_VECTORIZED = True
        def _get_raw_data_for_factor(self) -> pd.DataFrame: return raw40.copy()
        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            nonlocal op_calls; op_calls += 1
            c = data.pivot(index="date", columns="code", values="close").sort_index()
            return c / c.rolling(5, min_periods=1).mean()

    op_f = _OnePassRatioFactor(None, "op40", str(d40[0].date()), str(d40[-1].date()), stock_pool=s10, data_bindings={}, pit_enabled=True)
    assert verify_factor_causality(op_f, n_truncations=2, n_pit_samples=4, seed=42).price_scale_invariant is True
    op_calls = 0; _ = op_f.get_factor_values(force_recalculate=True)
    assert op_calls == 1 and op_f.last_performance_metrics["pit_execution_mode"] == "one_pass"


def test_factor_contract_window_parity_across_chunked_and_suspended_pool_r1_ce3_ce4() -> None:
    """R1-CE3/CE4 (CB-1): FactorContract.lookback_sessions syncs prepared_chunk_spec & STOCK_CHUNK_INDEPENDENT guard."""
    from types import SimpleNamespace
    from utils.contracts.factor_contract import FactorContract
    from utils.factor_core import slot_replay

    dates8, stocks2 = pd.bdate_range("2024-01-02", periods=8), ["000001.XSHE", "000002.XSHE"]
    raw8 = pd.DataFrame([
        (s, d, (10.0 + si + 0.5 * di) / (2.0 if di >= 4 else 1.0), 100.0 * (2.0 if di >= 4 else 1.0), 2.0 if di >= 4 else 1.0)
        for si, s in enumerate(stocks2) for di, d in enumerate(dates8)
    ], columns=["code", "date", "close", "volume", "factor"])

    class _PrepWinFactor(FactorBase):
        FACTOR_CONTRACT = FactorContract(lookback_sessions=2)
        def _get_raw_data_for_factor(self): return raw8.loc[raw8["code"].isin(self.all_stocks)].copy()
        def _prep(self, d): return d.copy()
        def _calc(self, p): return p.pivot(index="date", columns="code", values="close").sort_index().expanding().mean()
        def _get_prepared_stock_chunk_spec(self): return (self._prep, self._calc, "ce3_chunk", 0)
        def calculate_factor(self, data): return self._calc(data)

    f3 = _PrepWinFactor(None, "ce3", str(dates8[0].date()), str(dates8[-1].date()), stock_pool=stocks2, data_bindings={}, pit_enabled=True)
    assert verify_factor_causality(f3, n_truncations=2, n_pit_samples=4, seed=42).ok
    pd.testing.assert_frame_equal(f3.get_factor_values_unfiltered(force_recalculate=True).sort_index(axis=1),
                                  f3.get_factor_values_unfiltered_chunked(1).sort_index(axis=1), rtol=0.0, atol=0.0)

    dates15, stocks4 = pd.bdate_range("2024-01-02", periods=15), ["000001.XSHE", "000002.XSHE", "000003.XSHE", "000004.XSHE"]
    raw15 = pd.DataFrame([
        (s, d, 10.0 + si + 0.3 * di, 100.0, 1.0)
        for si, s in enumerate(stocks4) for di, d in enumerate(dates15) if not (si == 2 and di in (3, 4, 5))
    ], columns=["code", "date", "close", "volume", "factor"])

    class _SuspChunkFactor(FactorBase):
        STOCK_CHUNK_INDEPENDENT = True
        FACTOR_CONTRACT = FactorContract(lookback_sessions=5)
        def _get_raw_data_for_factor(self): return raw15.loc[raw15["code"].isin(self.all_stocks)].copy()
        def calculate_factor(self, data): return data.pivot(index="date", columns="code", values="close").sort_index().expanding().mean()

    f4 = _SuspChunkFactor(None, "ce4", str(dates15[0].date()), str(dates15[-1].date()), stock_pool=stocks4, data_bindings={}, pit_enabled=True)
    u4, c4 = f4.get_factor_values_unfiltered(force_recalculate=True), f4.get_factor_values_unfiltered_chunked(2)
    assert f4.last_performance_metrics["stock_chunk_mode"] == "fallback_full"
    pd.testing.assert_frame_equal(u4, c4, rtol=0.0, atol=0.0)

    win_clk = pd.DataFrame({"timestamp_utc": pd.date_range("2024-01-02", periods=4, tz="UTC"), "instrument_id": ["A"] * 4,
                            "session_id": ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"]})
    clipped = slot_replay.slice_clock_pit_window(SimpleNamespace(
        pit_enabled=True, pit_window=None, FACTOR_CONTRACT=FactorContract(lookback_sessions=2),
        slot=SimpleNamespace(adjustment_policy="dynamic_pit", uses_factor_adjusted_pricing=True)), win_clk)
    assert clipped["session_id"].tolist() == ["2024-01-04", "2024-01-05"]


@pytest.mark.parametrize("pit_enabled", [True, False], ids=["pit_on", "pit_off"])
def test_warmup_prefix_invariance_and_chunked_clip_c1(pit_enabled: bool) -> None:
    """C1 (I1): Short window + WARMUP_SESSIONS matches clipped long window with zero date drift."""
    dates = SessionCalendar("XSHG", "2024-01-02", "2024-04-15").sessions()[:60]
    stocks = ["000001.XSHE", "000002.XSHE", "000003.XSHE"]
    rng = np.random.default_rng(11)
    rows = []
    for si, code in enumerate(stocks):
        px = 10.0 * np.exp(np.cumsum(rng.normal(0.001, 0.02, size=len(dates))))
        for di, d in enumerate(dates):
            if si == 1 and di in (28, 29):
                continue
            fac_val = 2.0 if di >= 35 else 1.0
            rows.append((d, code, float(px[di] / fac_val), 1000.0 * fac_val, fac_val))
    panel = pd.DataFrame(rows, columns=["date", "stock_code", "close", "volume", "factor"])

    class _Roll20Factor(FactorBase):
        CAUSAL_VECTORIZED = True
        WARMUP_SESSIONS = 0
        def _get_raw_data_for_factor(self) -> pd.DataFrame:
            return self._fetch_raw_data(["close"], table_name="price_data")
        def _prep(self, d: pd.DataFrame) -> pd.DataFrame:
            return d.copy()
        def _calc(self, d: pd.DataFrame) -> pd.DataFrame:
            c = d.pivot(index="date", columns="code", values="close").sort_index()
            return c / c.rolling(20, min_periods=20).mean()
        def _get_prepared_stock_chunk_spec(self):
            return (self._prep, self._calc, "warmup_c1_chunk", 0)
        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            return self._calc(data)

    class _WarmupRoll20Factor(_Roll20Factor):
        WARMUP_SESSIONS = 25

    win_start, win_end = str(dates[35].date()), str(dates[-1].date())
    with duckdb.connect(":memory:") as conn:
        conn.register("src", panel)
        conn.execute("CREATE TABLE price_data_daily AS SELECT * FROM src")
        long_f = _Roll20Factor(conn, "long_ref", str(dates[0].date()), win_end, stock_pool=stocks, pit_enabled=pit_enabled)
        short_f = _WarmupRoll20Factor(conn, "short_w", win_start, win_end, stock_pool=stocks, pit_enabled=pit_enabled)
        assert verify_factor_causality(long_f, n_truncations=2, n_pit_samples=4, seed=42).ok
        assert verify_factor_causality(short_f, n_truncations=2, n_pit_samples=4, seed=42).ok
        assert short_f.start_date == win_start

        long_out = long_f.get_factor_values(force_recalculate=True)
        long_clipped = long_out.loc[(long_out.index >= dates[35]) & (long_out.index <= dates[-1])]
        short_out = short_f.get_factor_values(force_recalculate=True)
        assert short_f.start_date == win_start
        assert short_out.index.min() >= dates[35] and short_out.index.max() <= dates[-1]
        pd.testing.assert_frame_equal(short_out, long_clipped, check_exact=False, rtol=1e-12, atol=1e-12)

        chunk_out = short_f.get_factor_values_unfiltered_chunked(2)
        assert chunk_out.index.min() >= dates[35] and chunk_out.index.max() <= dates[-1]
        pd.testing.assert_frame_equal(chunk_out.sort_index(axis=1), short_out.sort_index(axis=1), check_exact=False, rtol=1e-12, atol=1e-12)


def test_warmup_min_required_rows_contract_c3() -> None:
    """C3 (I1): Warmup counts toward MIN_REQUIRED_ROWS without weakening PIT or lookahead checks."""
    dates = SessionCalendar("XSHG", "2024-01-02", "2024-03-15").sessions()[:35]
    stocks = ["000001.XSHE"]
    rows = [(d, stocks[0], 10.0 + 0.2 * i, 1000.0, 2.0 if i >= 20 else 1.0) for i, d in enumerate(dates)]
    panel = pd.DataFrame(rows, columns=["date", "stock_code", "close", "volume", "factor"])

    class _MinRowsWarmupFactor(FactorBase):
        CAUSAL_VECTORIZED = True
        WARMUP_SESSIONS = 25
        MIN_REQUIRED_ROWS = 20
        def _get_raw_data_for_factor(self) -> pd.DataFrame:
            return self._fetch_raw_data(["close"], table_name="price_data")
        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            if len(data) < self.MIN_REQUIRED_ROWS:
                return pd.DataFrame()
            c = data.pivot(index="date", columns="code", values="close").sort_index()
            return c / c.rolling(5, min_periods=1).mean()

    class _MinRowsRefFactor(_MinRowsWarmupFactor):
        CAUSAL_VECTORIZED = None
        WARMUP_SESSIONS = 0

    class _MinRowsLookaheadFactor(_MinRowsWarmupFactor):
        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            if len(data) < self.MIN_REQUIRED_ROWS:
                return pd.DataFrame()
            c = data.pivot(index="date", columns="code", values="close").sort_index()
            return c.shift(-1) / c

    with duckdb.connect(":memory:") as conn:
        conn.register("src", panel)
        conn.execute("CREATE TABLE price_data_daily AS SELECT * FROM src")
        # Case A: 25 warmup days satisfy MIN_REQUIRED_ROWS=20 -> one_pass allowed, matches day-by-day PIT.
        win_start, win_end = str(dates[25].date()), str(dates[-1].date())
        fac_a = _MinRowsWarmupFactor(conn, "min_ok", win_start, win_end, stock_pool=stocks, pit_enabled=True)
        assert verify_factor_causality(fac_a, n_truncations=2, n_pit_samples=4, seed=42).ok
        out_a = fac_a.get_factor_values(force_recalculate=True)
        assert fac_a.last_performance_metrics["pit_execution_mode"] == "one_pass"

        ref_a = _MinRowsRefFactor(conn, "ref_a", str(dates[0].date()), win_end, stock_pool=stocks, pit_enabled=True, slot_execution_mode="pit_replay")
        ref_out_a = ref_a.get_factor_values(force_recalculate=True)
        pd.testing.assert_frame_equal(out_a, ref_out_a.loc[ref_out_a.index >= dates[25]], check_exact=False, rtol=1e-12, atol=1e-12)

        # Case B: only 12 warmup rows (< MIN_REQUIRED_ROWS=20); output crosses threshold at day index 19.
        short_dates = dates[:27]
        w_b_start, w_b_end = str(short_dates[12].date()), str(short_dates[-1].date())
        fac_b = _MinRowsWarmupFactor(conn, "min_short", w_b_start, w_b_end, stock_pool=stocks, pit_enabled=True)
        fac_b.WARMUP_SESSIONS = 12
        assert verify_factor_causality(fac_b, n_truncations=2, n_pit_samples=4, seed=42).ok
        out_b = fac_b.get_factor_values(force_recalculate=True)
        assert out_b.index.min() == short_dates[19] and out_b.index.max() == short_dates[-1]
        pd.testing.assert_frame_equal(out_b, ref_out_a.loc[(ref_out_a.index >= short_dates[19]) & (ref_out_a.index <= short_dates[-1])], check_exact=False, rtol=1e-12, atol=1e-12)

        leaky_b = _MinRowsLookaheadFactor(conn, "min_leaky", w_b_start, w_b_end, stock_pool=stocks, pit_enabled=True)
        leaky_b.WARMUP_SESSIONS = 12
        gate_leaky = verify_factor_causality(leaky_b, n_truncations=2, n_pit_samples=4, seed=42)
        assert gate_leaky.ok is False and gate_leaky.causal_passed is False


@pytest.mark.parametrize("use_dynamic_pool", [False, True])
def test_warmup_does_not_leak_into_get_price_data_and_forward_returns(use_dynamic_pool: bool) -> None:
    """CB-2: get_price_data and calculate_forward_returns stay strictly within [start_date, end_date]."""
    dates = SessionCalendar("XSHG", "2024-01-02", "2024-04-15").sessions()[:40]
    stocks = ["000001.XSHE", "000002.XSHE"]
    rows = [(d, s, 10.0 + 0.2 * i, 1000.0, 1.0) for s in stocks for i, d in enumerate(dates)]
    win_start, win_end = str(dates[30].date()), str(dates[-1].date())

    class _WarmupPx(FactorBase):
        WARMUP_SESSIONS = 20

        def _get_raw_data_for_factor(self) -> pd.DataFrame:
            return self._fetch_raw_data(["close"], table_name="price_data")

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            return data.pivot(index="date", columns="code", values="close").sort_index()

    pool_kw = (
        dict(use_dynamic_pool=True, monthly_stock_pools={win_start: stocks}, dynamic_pool_mode="factor")
        if use_dynamic_pool
        else dict(stock_pool=stocks)
    )
    with duckdb.connect(":memory:") as conn:
        conn.register("src", pd.DataFrame(rows, columns=["date", "stock_code", "close", "volume", "factor"]))
        conn.execute("CREATE TABLE price_data_daily AS SELECT * FROM src")
        fac = _WarmupPx(conn, f"w_px_{use_dynamic_pool}", win_start, win_end, pit_enabled=True, **pool_kw)
        px = fac.get_price_data("close")
        fwd = fac.calculate_forward_returns(1)
        assert len(px) == 10 and px.index.min() >= dates[30] and px.index.max() <= dates[-1]
        assert len(fwd) == 10 and fwd.index.min() >= dates[30] and fwd.index.max() <= dates[-1]


def test_warmup_calendar_dict_mapping_and_over_end_fallback() -> None:
    """CB-3 (I2): Per-instrument session_calendar mapping and cal.end < start_date fallback."""
    from utils.pit_replay import resolve_warmup_start_date

    cal_full = SessionCalendar("XSHG", "2023-01-03", "2023-12-31")
    all_sess = cal_full.sessions()
    win_start, win_end = str(all_sess[30].date()), str(all_sess[34].date())
    stocks = ["000001.XSHE"]
    rows = [(d, stocks[0], 10.0 + i, 1000.0, 1.0) for i, d in enumerate(all_sess[:35])]

    class _RollWarmup(FactorBase):
        CAUSAL_VECTORIZED, WARMUP_SESSIONS = True, 5

        def _get_raw_data_for_factor(self) -> pd.DataFrame:
            return self._fetch_raw_data(["close"], table_name="price_data")

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            c = data.pivot(index="date", columns="code", values="close").sort_index()
            return c.rolling(6, min_periods=6).mean()

    with duckdb.connect(":memory:") as conn:
        conn.register("src", pd.DataFrame(rows, columns=["date", "stock_code", "close", "volume", "factor"]))
        conn.execute("CREATE TABLE price_data_daily AS SELECT * FROM src")
        f_single = _RollWarmup(conn, "cal_s", win_start, win_end, stock_pool=stocks, session_calendar=cal_full, pit_enabled=False)
        f_dict = _RollWarmup(conn, "cal_d", win_start, win_end, stock_pool=stocks, session_calendar={stocks[0]: cal_full}, pit_enabled=False)
        assert resolve_warmup_start_date(f_dict) == resolve_warmup_start_date(f_single) == str(all_sess[25].date())
        assert verify_factor_causality(f_single, n_truncations=1, n_pit_samples=2, seed=42, use_cache=False).ok
        assert verify_factor_causality(f_dict, n_truncations=1, n_pit_samples=2, seed=42, use_cache=False).ok
        out_single = f_single.get_factor_values(force_recalculate=True)
        out_dict = f_dict.get_factor_values(force_recalculate=True)
        assert len(out_dict) == 5
        pd.testing.assert_frame_equal(out_dict, out_single)

    # Heterogeneous calendars take earliest warmup start covering both instruments, and missing instrument fails closed.
    spec_mf = {"timezone": "Asia/Shanghai", "weekdays": [0, 1, 2, 3, 4], "segments": [{"open": "09:30", "close": "15:00"}]}
    spec_mw = {"timezone": "Asia/Shanghai", "weekdays": [0, 2], "segments": [{"open": "09:30", "close": "15:00"}]}
    cal_mf = SessionCalendar("syn_mf", "2024-01-01", "2024-03-01", custom_sessions=spec_mf)
    cal_mw = SessionCalendar("syn_mw", "2024-01-01", "2024-03-01", custom_sessions=spec_mw)
    f_hetero = _RollWarmup(
        None, "hetero", "2024-02-19", "2024-02-23",
        stock_pool=["S1", "S2"], data_bindings={}, session_calendar={"S1": cal_mf, "S2": cal_mw}, pit_enabled=False,
    )
    assert resolve_warmup_start_date(f_hetero) == str(cal_mw.previous_sessions("2024-02-19", 5)[0].date())
    f_missing = _RollWarmup(
        None, "miss", "2024-02-19", "2024-02-23",
        stock_pool=["S1", "S2"], data_bindings={}, session_calendar={"S1": cal_mf}, pit_enabled=False,
    )
    with pytest.raises(ValueError, match="session_calendar must supply"):
        resolve_warmup_start_date(f_missing)

    # cal.end < start_date falls back to lt[-warmup] rather than jumping to le[0].
    cal_short_end = SessionCalendar("XSHG", "2023-01-03", "2023-12-20")
    f_over = _RollWarmup(
        None, "over_end", "2023-12-25", "2023-12-29",
        stock_pool=stocks, data_bindings={}, session_calendar=cal_short_end, pit_enabled=False,
    )
    assert resolve_warmup_start_date(f_over) == "2023-12-14"


def test_warmup_calendar_uses_instrument_metadata() -> None:
    """Gate1 B1 (I2): Generic for_instrument calendars receive full universe metadata records."""
    from types import SimpleNamespace as NS
    from utils.factor_core.slot_replay import slot_clock
    from utils.pit_replay import build_slot_history_clock, resolve_warmup_start_date
    from utils.time_axis.frequency import Frequency

    mf = SessionCalendar("XSHG", "2024-01-02", "2024-04-20")
    mw = SessionCalendar("sparse", "2024-01-02", "2024-04-20", custom_sessions={
        "timezone": "Asia/Shanghai", "weekdays": [0, 2],
        "segments": [{"open": "09:30", "close": "15:00"}],
    })

    class _MetaCalendar:
        default = mf

        def for_instrument(self, record):
            return {"full": mf, "sparse": mw}[record["calendar_id"]]

    meta = pd.DataFrame({"instrument_id": ["A", "B"], "calendar_id": ["full", "sparse"]})
    f = NS(
        WARMUP_SESSIONS=5, start_date="2024-03-04", end_date="2024-03-08",
        all_stocks=["A", "B"], session_view="ETH",
        _frequency_route=NS(frequency=Frequency.parse("1d")),
        slot=NS(calendar=_MetaCalendar(), universe=NS(instrument_metadata=lambda _: meta), bar_feed=NS()),
    )
    f._slot_clock = lambda: slot_clock(f, lambda *args: None)
    assert resolve_warmup_start_date(f) == "2024-02-14"
    clock = build_slot_history_clock(f, f._slot_clock())
    days = clock.loc[(clock.instrument_id == "B") & (clock.session_id < f.start_date), "session_id"]
    assert days.tolist() == mw.previous_sessions(f.start_date, 5).strftime("%Y-%m-%d").tolist()


@pytest.mark.parametrize("metadata_mode", ["none", "partial_full", "partial_sparse"])
def test_warmup_calendar_without_optional_universe_metadata(metadata_mode: str) -> None:
    """Gate1 B3 (I2): Missing optional universe metadata falls back to slot calendar like slot_clock."""
    from types import SimpleNamespace as NS
    from utils.factor_core.slot_replay import slot_clock
    from utils.pit_replay import build_slot_history_clock, resolve_warmup_start_date
    from utils.time_axis.frequency import Frequency

    cal = SessionCalendar("XSHG", "2024-01-02", "2024-04-20")
    mw = SessionCalendar("sparse", "2024-01-02", "2024-04-20", custom_sessions={
        "timezone": "Asia/Shanghai", "weekdays": [0, 2],
        "segments": [{"open": "09:30", "close": "15:00"}],
    })

    class _Calendar:
        default = cal

        def __getattr__(self, key):
            return getattr(cal, key)

        def for_instrument(self, rec):
            return {"XSHG": cal, "sparse": mw}[rec["calendar_id"]]

    if metadata_mode == "none":
        stocks, universe = ["A"], NS()
    elif metadata_mode == "partial_full":
        meta = pd.DataFrame({"instrument_id": ["A"], "calendar_id": ["XSHG"]})
        stocks, universe = ["A", "B"], NS(instrument_metadata=lambda _: meta)
    else:
        meta = pd.DataFrame({"instrument_id": ["A"], "calendar_id": ["sparse"]})
        stocks, universe = ["A", "B"], NS(instrument_metadata=lambda _: meta)

    f = NS(
        WARMUP_SESSIONS=5, start_date="2024-03-04", end_date="2024-03-08",
        all_stocks=stocks, session_view="ETH",
        _frequency_route=NS(frequency=Frequency.parse("1d")),
        slot=NS(calendar=_Calendar(), universe=universe, bar_feed=NS()),
    )
    f._slot_clock = lambda: slot_clock(f, lambda *args: None)
    target = f._slot_clock()
    assert len(target) == (7 if metadata_mode == "partial_sparse" else 5 * len(stocks))
    expected_start = "2024-02-14" if metadata_mode == "partial_sparse" else "2024-02-26"
    assert resolve_warmup_start_date(f) == expected_start
    hist = build_slot_history_clock(f, target)
    b_or_a = "A" if metadata_mode == "none" else "B"
    expected = cal.sessions(expected_start, "2024-03-08").strftime("%Y-%m-%d").tolist()
    assert hist.loc[hist.instrument_id == b_or_a, "session_id"].tolist() == expected
    if metadata_mode == "partial_sparse":
        assert hist.loc[(hist.instrument_id == "A") & (hist.session_id < f.start_date), "session_id"].tolist() == (
            mw.previous_sessions(f.start_date, 5).strftime("%Y-%m-%d").tolist()
        )
