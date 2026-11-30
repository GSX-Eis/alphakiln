"""Stage 5 input parity and market-independent synthesis on synthetic data."""

from dataclasses import replace
import json
import logging
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import duckdb

from futures_roll_samples import warm_market_calendars  # noqa: F401
from market_db_samples import declare_market_db
import numpy as np
import pandas as pd
import pytest

from factor_synthesis.core.factor_data_loader import (
    get_complete_price_data, get_factor_ratio_data, get_open_price_data, get_pricing_data,
    load_factor_data, load_market_cap_data,
)
from factor_synthesis.core.factor_ops import (
    apply_feature_preprocessing,
    calculate_forward_returns,
    calculate_scheduled_price_returns,
)
from factor_synthesis.factor_reader import FactorReader
from factor_synthesis.pipeline.lasso_method import run_lasso_synthesis
from factor_synthesis.pipeline.lightgbm_method import run_lightgbm_synthesis
from factor_synthesis.pipeline.weighted_sum_method import run_weighted_sum_synthesis
from slots import build_slot_from_config
from slots.jq_ashare_local import build_jq_ashare_local
from utils.market_db.identity import bind_market_db_fingerprint, slot_market_db_identity
from utils.market_factor import MarketFactorValueStore, build_identity_record, compute_factor_identity_hash
from utils.slots import ProviderConfig, load_slot_config
from utils.time_axis import Frequency


START, END = "2026-01-05", "2026-01-30"
FACTORS = ["alpha", "beta"]
STOCKS = [f"{i:06d}.XSHE" for i in range(1, 13)]
LOG = logging.getLogger(__name__)
NO_CACHE = {"data_bindings": {}, "cache_settings": {"use_parquet_cache": False}}
EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "declarative_crypto"


def _save_panel(store, slot, frequency, panel):
    freq = Frequency.parse(frequency)
    grid = slot.calendar.bar_grid(freq, START, END)
    instruments = panel.index.get_level_values("stock_code").unique()
    rows = grid.merge(pd.DataFrame({"instrument_id": instruments}), how="cross")
    dates = pd.to_datetime(rows.session_id) if frequency == "1d" else rows.timestamp_utc
    keys = pd.MultiIndex.from_arrays([dates, rows.instrument_id], names=panel.index.names)
    identities = {}
    for factor in panel:
        identity, payload = compute_factor_identity_hash(
            factor_id=factor, factor_class="tests.Alpha", source_sha256="a" * 64, params={},
            frequency=frequency, session_view="ETH", analysis_mode="cross_sectional",
            bucket_strategy="session" if frequency == "1d" else "segment_anchored",
            calendar_hash=slot.calendar.calendar_hash, slot_id=slot.slot_id,
            slot_config_hash="b" * 64, adjustment_policy="none",
            slot_data_fingerprint=bind_market_db_fingerprint({"fixture": "v1"}, slot_market_db_identity(slot)), code_version="synthetic",
        )
        record = build_identity_record(factor_identity_hash=identity, payload=payload, code_version_source="test")
        batch = rows.assign(
            factor_id=factor, factor_identity_hash=identity, frequency=freq.canonical, session_view="ETH",
            factor_value=panel[factor].reindex(keys).to_numpy(), source_build_id="fixture",
            calendar_hash=slot.calendar.calendar_hash, code_version="synthetic",
            created_at=pd.Timestamp("2026-02-01", tz="UTC"), batch_id="fixture",
        )
        store.append_factor_values(batch, identity_record=record, calendar=slot.calendar)
        identities[factor] = identity
    return identities


def _inputs(slot, frequency, instruments):
    grid = slot.calendar.bar_grid(frequency, START, END)
    dates = pd.to_datetime(grid.session_id) if frequency == "1d" else grid.timestamp_utc
    index = pd.MultiIndex.from_product([dates, instruments], names=["date", "stock_code"])
    rng = np.random.default_rng(2026)
    return pd.DataFrame(rng.normal(size=(len(index), 2)), index=index, columns=FACTORS)


@pytest.fixture(scope="module")
def ashare():
    with duckdb.connect(config={"threads": 1}) as conn:
        declare_market_db(conn, 'cn_equity')
        slot = build_jq_ashare_local(conn, start=START, end=END)
        panel = _inputs(slot, "1d", STOCKS)
        i = np.arange(len(panel), dtype=float)
        sources = panel.reset_index().assign(
            close=80 + i / 200 + (i % len(STOCKS)) + panel.alpha.to_numpy() / 10,
            factor=np.where(i < 80, 0.5, 1.0),
            natural_log_of_market_cap=21 + (i % len(STOCKS)) / 4 + panel.beta.to_numpy() / 10,
            sw_l1_code=np.where(i % 3 == 0, "I1", "I2"),
        )
        conn.execute("""CREATE TABLE price_data_daily AS SELECT
            date::DATE AS date, stock_code, close, close - 1 AS open, close AS high,
            close AS low, 1.0 AS volume, factor FROM sources""")
        conn.execute("""CREATE TABLE factor_data AS SELECT
            date::DATE AS date, stock_code, natural_log_of_market_cap FROM sources""")
        conn.execute("""CREATE TABLE industry_membership AS SELECT
            date::DATE AS date, stock_code, sw_l1_code FROM sources""")
        yield conn, slot, panel, sources


@pytest.fixture(scope="module")
def historical_master_tree(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    root = Path(__file__).resolve().parents[1]
    baseline = tmp_path_factory.mktemp("slot_input_master")
    archive = baseline.parent / f"{baseline.name}.tar"
    subprocess.run(
        ["git", "archive", "--format=tar", f"--output={archive}", "680e50b5f79c37fd65f52ac40777488a76dbcce4",
         "utils", "config", "backtest_and_analysis", "data_pipeline", "factor_synthesis"],
        cwd=root, check=True,
    )
    subprocess.run(["tar", "-xf", str(archive), "-C", str(baseline)], check=True)
    archive.unlink(missing_ok=True)
    return baseline, tmp_path_factory.mktemp("slot_input_master_numba")


def _crypto_slot(tmp_path, instruments, frequency="1h"):
    config = load_slot_config(EXAMPLE / "slot.yaml")
    options = {**config.bar_feed.options, "frequency": frequency}
    universe = ProviderConfig("static", {
        "instruments": {stock: {"asset_class": "crypto", "currency": "USD"} for stock in instruments},
        "universes": {"spot": instruments},
    })
    calendar = ProviderConfig(config.calendar.provider, dict(config.calendar.options, start=START, end=END))
    config = replace(config, bar_feed=ProviderConfig("csv_files", options), calendar=calendar,
                     universe=universe, aux_features=ProviderConfig("none"))
    instants = pd.date_range(START, pd.Timestamp(END) + pd.Timedelta(days=1), freq="1h", tz="UTC")[1:]
    prices = pd.MultiIndex.from_product([instants, instruments], names=["time", "symbol"]).to_frame(index=False)
    close = 40 + np.arange(len(prices)) / 50 + np.sin(np.arange(len(prices)) / 3)
    prices.assign(open=close, high=close, low=close, close=close, volume=10).to_csv(tmp_path / "bars.csv", index=False)
    return build_slot_from_config(config, base_dir=tmp_path)


@pytest.mark.parametrize("frequency", ["1d", "5min", "15min", "1h", "4h", "1w"])
def test_scheme_b_synthesis_grid_and_slot_isolation(tmp_path, ashare, frequency):
    _, slot, _, _ = ashare
    store = MarketFactorValueStore(tmp_path / "store")
    panel = _inputs(slot, frequency, STOCKS[:2])
    ids = _save_panel(store, slot, frequency, panel)
    other = replace(slot, slot_id="simulated_futures")
    _save_panel(store, other, frequency, panel + 10)
    with duckdb.connect(config={"threads": 1}) as poison_conn:
        poison_conn.execute("CREATE TABLE factor_values AS SELECT 'alpha' AS factor_name, 999 AS factor_value")
        reader = FactorReader(str(tmp_path / "absent.duckdb"), data_bindings={}, slot=slot,
                              factor_values_store=store, factor_identities=ids, frequency=frequency)
        actual = reader.get_multiple_factors(FACTORS, START, END)
        for name in FACTORS:
            np.testing.assert_allclose(actual[name], panel[name].unstack(), rtol=0, atol=1e-12)
            assert actual[name].attrs["market_factor_inputs"]["factors"] == [{
                "factor_id": name, "factor_identity_hash": ids[name], "slot_id": slot.slot_id,
                "frequency": Frequency.parse(frequency).canonical,
                **slot_market_db_identity(slot),
            }]
        other_reader = FactorReader(str(tmp_path / "absent.duckdb"), data_bindings={}, slot_id=other.slot_id,
                                    factor_values_store=store, frequency=frequency)
        np.testing.assert_allclose(other_reader.get_factor_values("alpha", START, END),
                                   panel.alpha.unstack() + 10, rtol=0, atol=1e-12)
        pinned_other = other_reader.with_market_input(slot=None, slot_id=None, frequency=None, factor_values_store=None,
                                                     factor_identities=ids)
        with pytest.raises(ValueError, match="factor_identities"):
            pinned_other.get_factor_values("alpha", START, END)
        loaded = load_factor_data(poison_conn, "factor_values", FACTORS, START, END, config=NO_CACHE,
                                  slot=slot, frequency=frequency, factor_values_store=store)
    expected = panel.unstack().shift(1).stack(future_stack=True).dropna(how="all")
    pd.testing.assert_index_equal(loaded.index, expected.index)
    np.testing.assert_allclose(loaded, expected, rtol=0, atol=1e-12, equal_nan=True)


@pytest.fixture
def local_model_tracking(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    monkeypatch.setenv("QUANT_EXECUTION_DIR", str(tmp_path / "model-tracking"))
    yield
    from factor_synthesis.qlib_adapter.qlib_lgb_model import QLIB_LGB_AVAILABLE, _QLIB_INITIALIZED

    if QLIB_LGB_AVAILABLE and _QLIB_INITIALIZED:
        from qlib.workflow import R

        R.end_exp()


def _synthetic_orchestrator(tmp_path):
    captured = {}
    return SimpleNamespace(
        logger=LOG,
        config={
            **NO_CACHE,
            "rolling_window": {"predict_window_days": 5, "min_train_samples": 10},
            "factor_groups": {"all": {"factors": FACTORS}},
            "output_settings": {"composite_factor_prefix": "composite", "weights_output_dir": str(tmp_path)},
        },
        _apply_feature_preprocessing=apply_feature_preprocessing,
        direct_analyze_composite_factor=lambda series, name, **kwargs: captured.update({name: series}),
    ), captured


def _method_options():
    return {
        "target_period": 1, "target_cs_demean": False, "preprocess": {"alpha": "zscore", "beta": "zscore"},
        "lasso_cv_folds": 2, "random_state": 42, "lgb_n_estimators": 12, "lgb_min_child_samples": 4,
        "lgb_n_jobs": 1, "lgb_random_state": 42, "blend_with_original_ratio": 0.0,
    }




def _assert_exact_panel(actual, expected):
    pd.testing.assert_index_equal(actual.index, expected.index)
    pd.testing.assert_index_equal(actual.columns, expected.columns)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12, equal_nan=True)




@pytest.mark.slow
@pytest.mark.parametrize("instruments", [["BTC-USD"], ["BTC-USD", "ETH-USD", "SOL-USD"]], ids=["one", "many"])
def test_crypto_slot_without_equity_features_runs_models_and_causal_preprocessing(tmp_path, instruments, local_model_tracking):
    slot = _crypto_slot(tmp_path, instruments)
    store = MarketFactorValueStore(tmp_path / "store")
    _save_panel(store, slot, "1h", _inputs(slot, "1h", instruments))
    config = {"enabled": True}
    panel = load_factor_data(
        None, "factor_values", FACTORS, START, END, config=NO_CACHE, slot=slot, frequency="1h",
        factor_values_store=store, neutralization_config=config,
    )
    assert panel.index.get_level_values("date").tz is not None
    assert not apply_feature_preprocessing(panel, {"ALL": "zscore"}).empty
    modes = {"alpha": "time_series_zscore", "beta": "time_series_rank", "_ts_window": 4}
    prefix = panel.iloc[:100]
    changed = pd.concat([prefix, panel.iloc[100:] * 200])
    expected = apply_feature_preprocessing(prefix, modes)
    np.testing.assert_allclose(apply_feature_preprocessing(changed, modes).loc[prefix.index],
                               expected, rtol=0, atol=1e-12, equal_nan=True)
    one = panel.loc[panel.index.get_level_values("stock_code") == instruments[0]]
    # The first normalized value uses exactly the four preceding observations.
    historical = one.alpha.iloc[:4]
    assert apply_feature_preprocessing(one, modes).alpha.iloc[4] == pytest.approx(
        (one.alpha.iloc[4] - historical.mean()) / historical.std(ddof=0))
    with pytest.raises(ValueError, match="neutralization feature"):
        load_factor_data(None, "factor_values", FACTORS, START, END, config=NO_CACHE,
                         slot=slot, frequency="1h", factor_values_store=store,
                         neutralization_config={**config, "on_missing_aux": "error"})

    market_dates = panel.index.get_level_values("date").unique()
    sample = panel.loc[panel.index.get_level_values("date") < market_dates[-2]]
    labels = calculate_forward_returns(sample, None, "", "", period=1, slot=slot, frequency="1h")
    assert labels.attrs["label_exit_dates"][market_dates[0].isoformat()] == (market_dates[0] + pd.Timedelta(hours=2)).isoformat()
    prices = get_pricing_data(None, "", instruments, market_dates[:12], slot=slot, frequency="1h", future_periods=1)
    assert prices.index.get_level_values("date").nunique() == 13
    synth, captured = _synthetic_orchestrator(tmp_path)
    run_weighted_sum_synthesis(
        synth, "weighted", {
            "factor_group": "all", "weights": {"alpha": 1}, "preprocess": modes,
            "factor_names": FACTORS, "start_date": START, "end_date": END, "instruments": instruments,
        }, None, slot=slot, frequency="1h", factor_values_store=store,
    )
    weighted = captured["composite_weighted"]
    assert not weighted.empty
    assert [item["factor_id"] for item in weighted.attrs["market_factor_inputs"]] == ["alpha"]
    config = {**_method_options(), "preprocess": modes}
    config.pop("target_cs_demean")
    for run in [run_lasso_synthesis, run_lightgbm_synthesis]:
        scores, info = run(
            synth, panel, labels, "2026-01-05", "2026-01-15T12:00:00Z",
            config, slot=slot, frequency="1h",
        )
        assert not scores.empty and info["market_factor_inputs"]
        assert scores.index.get_level_values("date").min() > pd.Timestamp("2026-01-15T12:00:00Z")


@pytest.mark.slow
def test_composite_factor_base_consumes_explicit_scheme_b_slot(tmp_path):
    from factor_synthesis.composite_factor_base import CompositeFactorBase
    from factor_synthesis.factor_composer import SynthesisConfig

    symbols = ["BTC-USD", "ETH-USD"]
    slot = _crypto_slot(tmp_path, symbols)
    store = MarketFactorValueStore(tmp_path / "store")
    identities = _save_panel(store, slot, "1h", _inputs(slot, "1h", symbols))
    factor = CompositeFactorBase(
        None, "crypto_composite", FACTORS,
        SynthesisConfig(method="pca", training_window=8, prediction_window=1, update_frequency=20,
                        min_observations=4, pca_n_components=1),
        START, END, stock_pool=symbols, auto_synthesize=False, results_database_path=str(tmp_path / "absent.duckdb"),
        data_bindings={}, slot=slot, slot_id=slot.slot_id, frequency="1h",
        factor_values_store=store, factor_identities=identities,
    )
    try:
        values = factor.get_factor_values()
        assert not values.empty
        assert values.index.tz is not None
        assert {item["factor_id"] for item in factor.get_synthesis_diagnostics()["market_factor_inputs"]} == set(FACTORS)
        assert store.read_factor_values(factor_id="crypto_composite", slot_id=slot.slot_id, frequency="1h").shape[0] > 0
    finally:
        factor.close()


@pytest.mark.slow
def test_domestic_futures_skips_equity_exposures_and_reads_real_slot_prices():
    from factor_synthesis.core.factor_ops import neutralize_market_features
    from slots.cn_futures import build_cn_futures_slot
    from test_slot_futures import _populate

    start, end = "2026-01-05", "2026-01-09"
    instruments = ["CU2602.SHFE", "CU2603.SHFE"]
    with duckdb.connect(config={"threads": 1}) as conn:
        source, _ = _populate(conn, root="CU", exchange="SHFE", start=start, end=end, expiries=["2026-02", "2026-03"])
        slot = build_cn_futures_slot(conn, product_root="CU", start=start, end=end)
        actual = get_complete_price_data(None, "", instruments, start, end, slot=slot)
        reference = source.assign(date=pd.to_datetime(source.session_id)).pivot(
            index="date", columns="instrument_id", values="close",
        )
        np.testing.assert_allclose(actual, reference, rtol=0, atol=1e-12)
        panel = actual.stack().rename("alpha").to_frame()
        result = neutralize_market_features(panel, {"enabled": True}, slot=slot, start_date=start, end_date=end)
        _assert_exact_panel(result, panel)
        values = apply_feature_preprocessing(result, {"alpha": "zscore"})["alpha"]
        assert values.groupby(level="date").nunique().eq(2).all()


def test_loader_has_no_direct_ashare_price_table():
    from factor_synthesis.core import factor_data_loader

    assert "price_data_daily" not in Path(factor_data_loader.__file__).read_text()


def test_label_exit_conflict_and_exact_boundary_isolation(tmp_path, local_model_tracking):
    from factor_synthesis.pipeline.lasso_method import _strict_label_exit_index
    from factor_synthesis.qlib_adapter.panel_purged_kfold import LabelIsolationError

    instruments = ["BTC-USD", "ETH-USD", "SOL-USD"]
    slot = _crypto_slot(tmp_path, instruments)
    store = MarketFactorValueStore(tmp_path / "store")
    panel = _inputs(slot, "1h", instruments)
    _save_panel(store, slot, "1h", panel)
    loaded = load_factor_data(
        None, "factor_values", FACTORS, START, END, config=NO_CACHE,
        slot=slot, frequency="1h", factor_values_store=store,
    )
    dates = loaded.index.get_level_values("date")
    market_dates = dates.unique()
    sample = loaded.loc[dates < market_dates[-2]]
    labels = calculate_forward_returns(sample, None, "", "", period=1, slot=slot, frequency="1h")
    entry_09 = pd.Timestamp("2026-01-15T09:00:00Z")
    entry_10 = pd.Timestamp("2026-01-15T10:00:00Z")
    boundary = pd.Timestamp("2026-01-15T12:00:00Z")
    assert labels.attrs["label_exit_dates"][entry_10.isoformat()] == boundary.isoformat()

    eligible = _strict_label_exit_index(
        labels.index, {"_label_exit_dates": labels.attrs["label_exit_dates"]}, boundary,
    )
    eligible_dates = eligible.get_level_values("date").unique()
    assert entry_09 in eligible_dates
    assert entry_10 not in eligible_dates

    synth, _ = _synthetic_orchestrator(tmp_path)
    modes = {"alpha": "time_series_zscore", "beta": "time_series_rank", "_ts_window": 4}
    base_cfg = {**_method_options(), "preprocess": modes}
    base_cfg.pop("target_cs_demean")

    forged = {
        **labels.attrs["label_exit_dates"],
        entry_10.isoformat(): (entry_10 + pd.Timedelta(hours=1)).isoformat(),
    }
    for run in (run_lasso_synthesis, run_lightgbm_synthesis):
        with pytest.raises(ValueError, match="label_exit_dates"):
            run(synth, loaded, labels, "2026-01-05", "2026-01-15T11:00:00Z",
                {**base_cfg, "_label_exit_dates": forged}, slot=slot, frequency="1h")

    boundary_only = loaded.loc[loaded.index.get_level_values("date") >= entry_10]
    boundary_labels = labels.loc[labels.index.get_level_values("date") >= entry_10]
    boundary_labels.attrs["label_exit_dates"] = {
        k: v for k, v in labels.attrs["label_exit_dates"].items() if pd.Timestamp(k) >= entry_10
    }
    for run in (run_lasso_synthesis, run_lightgbm_synthesis):
        with pytest.raises(LabelIsolationError):
            run(synth, boundary_only, boundary_labels, "2026-01-15T10:00:00Z", "2026-01-15T11:00:00Z",
                base_cfg, slot=slot, frequency="1h")




def test_ashare_5min_market_cap_availability_and_neutralization(tmp_path):
    from factor_synthesis.core.pool_manager import MARKET_CAP_FEATURE, aligned_aux_feature

    start, end = "2026-01-05", "2026-01-07"
    stocks = STOCKS[:8]
    with duckdb.connect(config={"threads": 1}) as conn:
        declare_market_db(conn, 'cn_equity')
        slot = build_jq_ashare_local(conn, start=start, end=end)
        days = slot.calendar.sessions(start, end)
        cap_rows = []
        ind_rows = []
        for day_idx, day in enumerate(days):
            for s_idx, stock in enumerate(stocks):
                cap_rows.append((day.date(), stock, 20.0 + day_idx * 10.0 + s_idx / 4.0))
                ind_rows.append((day.date(), stock, "I1" if s_idx % 2 == 0 else "I2"))
        conn.execute("CREATE TABLE factor_data (date DATE, stock_code VARCHAR, natural_log_of_market_cap DOUBLE)")
        conn.executemany("INSERT INTO factor_data VALUES (?, ?, ?)", cap_rows)
        conn.execute("CREATE TABLE industry_membership (date DATE, stock_code VARCHAR, sw_l1_code VARCHAR)")
        conn.executemany("INSERT INTO industry_membership VALUES (?, ?, ?)", ind_rows)

        # Unshifted exposure on the full range: 2026-01-05 unpublished -> NaN; 2026-01-06 uses 2026-01-05 cap.
        raw_cap = aligned_aux_feature(slot, MARKET_CAP_FEATURE, stocks, start, end, frequency="5min", shift=0)
        jan5_bars = slot.calendar.bar_grid("5min", "2026-01-05", "2026-01-05").timestamp_utc
        jan6_bars = slot.calendar.bar_grid("5min", "2026-01-06", "2026-01-06").timestamp_utc
        jan7_bars = slot.calendar.bar_grid("5min", "2026-01-07", "2026-01-07").timestamp_utc
        assert not raw_cap.index.get_level_values("date").isin(jan5_bars).any()
        jan6_vals = raw_cap.loc[raw_cap.index.get_level_values("date").isin(jan6_bars)]
        assert not jan6_vals.empty
        np.testing.assert_allclose(jan6_vals.loc[(jan6_bars[0], stocks[0])], 20.0, rtol=0, atol=1e-12)
        jan7_vals = raw_cap.loc[raw_cap.index.get_level_values("date").isin(jan7_bars)]
        np.testing.assert_allclose(jan7_vals.loc[(jan7_bars[0], stocks[0])], 30.0, rtol=0, atol=1e-12)

        # Requesting 2026-01-06..2026-01-07 directly still resolves the prior trading day's (2026-01-05) cap.
        window_cap = aligned_aux_feature(slot, MARKET_CAP_FEATURE, stocks, "2026-01-06", "2026-01-07", frequency="5min", shift=0)
        np.testing.assert_allclose(window_cap.loc[(jan6_bars[0], stocks[0])], 20.0, rtol=0, atol=1e-12)

        # T-1 market cap loader exposes prior-session close on every 5min bar (including 09:30) without double lag.
        lagged_cap = load_market_cap_data(None, "factor_data", start, end, set(stocks), slot=slot, frequency="5min")
        assert not lagged_cap.index.get_level_values("date").isin(jan5_bars).any()
        expected_offsets = pd.Series({s: idx / 4.0 for idx, s in enumerate(stocks)})
        jan6_lagged = lagged_cap.loc[lagged_cap.index.get_level_values("date").isin(jan6_bars)]
        assert len(jan6_lagged) == len(jan6_bars) * len(stocks)
        np.testing.assert_allclose(
            jan6_lagged.to_numpy(),
            20.0 + jan6_lagged.index.get_level_values("stock_code").map(expected_offsets).to_numpy(),
            rtol=0, atol=1e-12,
        )
        jan7_lagged = lagged_cap.loc[lagged_cap.index.get_level_values("date").isin(jan7_bars)]
        assert len(jan7_lagged) == len(jan7_bars) * len(stocks)
        np.testing.assert_allclose(
            jan7_lagged.to_numpy(),
            30.0 + jan7_lagged.index.get_level_values("stock_code").map(expected_offsets).to_numpy(),
            rtol=0, atol=1e-12,
        )

        # I1 prefix truncation: truncating query end to 2026-01-06 matches full prefix point-for-point.
        truncated_lagged = load_market_cap_data(None, "factor_data", start, "2026-01-06", set(stocks), slot=slot, frequency="5min")
        pd.testing.assert_series_equal(
            truncated_lagged,
            lagged_cap.loc[lagged_cap.index.get_level_values("date") <= jan6_bars.iloc[-1]],
        )

        # Explicit shift > 1 adds (shift - 1) intraday bars on top of T-1 publication lag.
        extra_lag_cap = aligned_aux_feature(slot, MARKET_CAP_FEATURE, stocks, start, end, frequency="5min", shift=2)
        assert (jan6_bars[0], stocks[0]) not in extra_lag_cap.index
        np.testing.assert_allclose(extra_lag_cap.loc[(jan6_bars[1], stocks[0])], 20.0, rtol=0, atol=1e-12)
        np.testing.assert_allclose(extra_lag_cap.loc[(jan7_bars[0], stocks[0])], 20.0, rtol=0, atol=1e-12)
        np.testing.assert_allclose(extra_lag_cap.loc[(jan7_bars[1], stocks[0])], 30.0, rtol=0, atol=1e-12)

        # Daily 1d mode keeps standard shift=1 session lag.
        daily_lagged_cap = load_market_cap_data(None, "factor_data", start, end, set(stocks), slot=slot, frequency="1d")
        assert (pd.Timestamp("2026-01-05"), stocks[0]) not in daily_lagged_cap.index
        np.testing.assert_allclose(daily_lagged_cap.loc[(pd.Timestamp("2026-01-06"), stocks[0])], 20.0, rtol=0, atol=1e-12)
        np.testing.assert_allclose(daily_lagged_cap.loc[(pd.Timestamp("2026-01-07"), stocks[0])], 30.0, rtol=0, atol=1e-12)

        # I1 prefix invariance: tampering 2026-01-07 close cannot leak into 5min lagged_cap for 01-05..01-07.
        conn.execute("UPDATE factor_data SET natural_log_of_market_cap = 999999.0 WHERE date = DATE '2026-01-07'")
        tampered_lagged = load_market_cap_data(None, "factor_data", start, end, set(stocks), slot=slot, frequency="5min")
        pd.testing.assert_series_equal(tampered_lagged, lagged_cap)
        for s_idx, stock in enumerate(stocks):
            conn.execute(
                "UPDATE factor_data SET natural_log_of_market_cap = ? WHERE date = DATE '2026-01-07' AND stock_code = ?",
                [40.0 + s_idx / 4.0, stock],
            )

        # Right-edge 15:00 CST bar equals available_at_utc: shift=0 sees same-day close, shift=1 strictly sees T-1.
        end_slot = replace(
            slot,
            bar_feed=replace(slot.bar_feed) if hasattr(slot.bar_feed, "__dataclass_fields__") else slot.bar_feed,
        )
        orig_bar_grid = slot.calendar.bar_grid
        def _right_edge_grid(freq, *args, **kwargs):
            grid = orig_bar_grid(freq, *args, **kwargs)
            if getattr(freq, "canonical", str(freq)) == "5min":
                grid = grid.copy()
                grid["timestamp_utc"] = grid["timestamp_utc"] + pd.Timedelta(minutes=5)
            return grid
        cal_proxy = SimpleNamespace(
            start=slot.calendar.start,
            sessions=slot.calendar.sessions,
            session_at=slot.calendar.session_at,
            bar_grid=_right_edge_grid,
            calendar_hash=slot.calendar.calendar_hash,
        )
        end_slot = replace(slot, calendar=cal_proxy)
        right_jan6_end = _right_edge_grid("5min", "2026-01-06", "2026-01-06").timestamp_utc.iloc[-1]
        right_shift0 = aligned_aux_feature(end_slot, MARKET_CAP_FEATURE, stocks[:1], "2026-01-05", "2026-01-07", frequency="5min", shift=0)
        right_shift1 = aligned_aux_feature(end_slot, MARKET_CAP_FEATURE, stocks[:1], "2026-01-05", "2026-01-07", frequency="5min", shift=1)
        np.testing.assert_allclose(right_shift0.loc[(right_jan6_end, stocks[0])], 30.0, rtol=0, atol=1e-12)
        np.testing.assert_allclose(right_shift1.loc[(right_jan6_end, stocks[0])], 20.0, rtol=0, atol=1e-12)

        # Save 5min factor panel whose alpha is purely linear in that day's available market cap.
        store = MarketFactorValueStore(tmp_path / "store_5m")
        grid = slot.calendar.bar_grid("5min", start, end)
        panel_rows = grid.merge(pd.DataFrame({"instrument_id": stocks}), how="cross")
        day_to_base = {"2026-01-05": 20.0, "2026-01-06": 20.0, "2026-01-07": 30.0}
        stock_offset = {s: idx / 4.0 for idx, s in enumerate(stocks)}
        alpha_vals = [
            day_to_base[row.session_id] + stock_offset[row.instrument_id]
            for row in panel_rows.itertuples(index=False)
        ]
        idx = pd.MultiIndex.from_arrays([panel_rows.timestamp_utc, panel_rows.instrument_id], names=["date", "stock_code"])
        panel = pd.DataFrame({"alpha": alpha_vals, "beta": np.arange(len(idx), dtype=float)}, index=idx)
        identities = {}
        for factor in FACTORS:
            identity, payload = compute_factor_identity_hash(
                factor_id=factor, factor_class="tests.Alpha", source_sha256="a" * 64, params={},
                frequency="5min", session_view="ETH", analysis_mode="cross_sectional",
                bucket_strategy="segment_anchored", calendar_hash=slot.calendar.calendar_hash,
                slot_id=slot.slot_id, slot_config_hash="b" * 64, adjustment_policy="none",
                slot_data_fingerprint=bind_market_db_fingerprint({"fixture": "v1"}, slot_market_db_identity(slot)), code_version="synthetic",
            )
            record = build_identity_record(factor_identity_hash=identity, payload=payload, code_version_source="test")
            batch = panel_rows.assign(
                factor_id=factor, factor_identity_hash=identity, frequency="5min", session_view="ETH",
                factor_value=panel[factor].to_numpy(), source_build_id="fixture",
                calendar_hash=slot.calendar.calendar_hash, code_version="synthetic",
                created_at=pd.Timestamp("2026-02-01", tz="UTC"), batch_id="fixture",
            )
            store.append_factor_values(batch, identity_record=record, calendar=slot.calendar)
            identities[factor] = identity

        # Single unpublished day fails strict aux policy.
        with pytest.raises(ValueError, match="neutralization feature"):
            load_factor_data(
                None, "factor_values", FACTORS, "2026-01-05", "2026-01-05", config=NO_CACHE,
                slot=slot, frequency="5min", factor_values_store=store,
                neutralization_config={"enabled": True, "on_missing_aux": "error"},
            )

        neutral = load_factor_data(
            None, "factor_values", FACTORS, "2026-01-06", "2026-01-07", config=NO_CACHE,
            slot=slot, frequency="5min", factor_values_store=store,
            neutralization_config={"enabled": True, "on_missing_aux": "error"},
        )
        # Raw alpha on 2026-01-06 equals 2026-01-05's market cap -> residualized to zero on 2026-01-06 (shifted to bar >= 1).
        np.testing.assert_allclose(neutral.loc[jan6_bars[1], "alpha"], 0.0, rtol=0, atol=1e-12)


def test_ashare_5min_market_cap_reentry_after_missing_day_and_narrow_window():
    start, end = "2026-01-05", "2026-01-08"
    stocks = STOCKS[:2]
    with duckdb.connect(config={"threads": 1}) as conn:
        declare_market_db(conn, "cn_equity")
        slot = build_jq_ashare_local(conn, start=start, end=end)
        # 2026-01-05=20, 2026-01-06 missing, 2026-01-07=40, 2026-01-08=50.
        rows = [
            (pd.Timestamp(day).date(), stock, base + s_idx / 4.0)
            for day, base in (("2026-01-05", 20.0), ("2026-01-07", 40.0), ("2026-01-08", 50.0))
            for s_idx, stock in enumerate(stocks)
        ]
        conn.execute("CREATE TABLE factor_data (date DATE, stock_code VARCHAR, natural_log_of_market_cap DOUBLE)")
        conn.executemany("INSERT INTO factor_data VALUES (?, ?, ?)", rows)

        jan5_bars = slot.calendar.bar_grid("5min", "2026-01-05", "2026-01-05").timestamp_utc
        jan6_bars = slot.calendar.bar_grid("5min", "2026-01-06", "2026-01-06").timestamp_utc
        jan7_bars = slot.calendar.bar_grid("5min", "2026-01-07", "2026-01-07").timestamp_utc
        jan8_bars = slot.calendar.bar_grid("5min", "2026-01-08", "2026-01-08").timestamp_utc

        full = load_market_cap_data(None, "factor_data", start, end, set(stocks), slot=slot, frequency="5min")
        dates = full.index.get_level_values("date")
        assert not dates.isin(jan5_bars).any()
        assert not dates.isin(jan7_bars).any()
        offsets = pd.Series({s: idx / 4.0 for idx, s in enumerate(stocks)})
        jan6_vals = full.loc[dates.isin(jan6_bars)]
        assert len(jan6_vals) == len(jan6_bars) * len(stocks)
        np.testing.assert_allclose(
            jan6_vals.to_numpy(),
            20.0 + jan6_vals.index.get_level_values("stock_code").map(offsets).to_numpy(),
            rtol=0, atol=1e-12,
        )
        jan8_vals = full.loc[dates.isin(jan8_bars)]
        assert len(jan8_vals) == len(jan8_bars) * len(stocks)
        np.testing.assert_allclose(
            jan8_vals.to_numpy(),
            40.0 + jan8_vals.index.get_level_values("stock_code").map(offsets).to_numpy(),
            rtol=0, atol=1e-12,
        )

        # Narrow window starting on missing prior day must match full-window reentry values on 2026-01-08.
        narrow = load_market_cap_data(None, "factor_data", "2026-01-07", "2026-01-08", set(stocks), slot=slot, frequency="5min")
        pd.testing.assert_series_equal(narrow, jan8_vals)


@pytest.mark.parametrize("frequency", ["1d", "5min", "1h"])
def test_interrupted_identity_registration_does_not_block_committed_reads(tmp_path, ashare, frequency):
    _, slot, _, _ = ashare
    store = MarketFactorValueStore(tmp_path / f"store_{frequency}")
    panel = _inputs(slot, frequency, STOCKS[:2])
    committed_ids = _save_panel(store, slot, frequency, panel)

    uncommitted_hash, payload = compute_factor_identity_hash(
        factor_id="alpha", factor_class="tests.Alpha", source_sha256="c" * 64, params={"aborted": True},
        frequency=frequency, session_view="ETH", analysis_mode="cross_sectional",
        bucket_strategy="session" if frequency == "1d" else "segment_anchored",
        calendar_hash=slot.calendar.calendar_hash, slot_id=slot.slot_id,
        slot_config_hash="b" * 64, adjustment_policy="none",
        slot_data_fingerprint=bind_market_db_fingerprint({"fixture": "v2"}, slot_market_db_identity(slot)), code_version="synthetic",
    )
    uncommitted_record = build_identity_record(
        factor_identity_hash=uncommitted_hash, payload=payload, code_version_source="test",
    )
    with store.identities_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(uncommitted_record, sort_keys=True) + "\n")

    assert len(store.list_identities(factor_id="alpha", slot_id=slot.slot_id, frequency=frequency)) == 2
    reader = FactorReader(
        str(tmp_path / "absent.duckdb"), data_bindings={}, slot=slot,
        factor_values_store=store, frequency=frequency,
    )
    assert reader.get_available_factors() == ["alpha", "beta"]
    values = reader.get_factor_values("alpha", START, END)
    np.testing.assert_allclose(values, panel.alpha.unstack(), rtol=0, atol=1e-12)
    assert values.attrs["market_factor_inputs"]["identities"]["alpha"] == committed_ids["alpha"]

    loaded = load_factor_data(
        None, "factor_values", ["alpha"], START, END, config=NO_CACHE,
        slot=slot, frequency=frequency, factor_values_store=store,
    )
    expected = panel[["alpha"]].unstack().shift(1).stack(future_stack=True).dropna(how="all")
    np.testing.assert_allclose(loaded, expected, rtol=0, atol=1e-12, equal_nan=True)

    pinned_committed = reader.with_market_input(
        slot=None, slot_id=None, frequency=None, factor_values_store=None,
        factor_identities={"alpha": committed_ids["alpha"]},
    )
    np.testing.assert_allclose(pinned_committed.get_factor_values("alpha", START, END),
                               panel.alpha.unstack(), rtol=0, atol=1e-12)

    pinned_uncommitted = reader.with_market_input(
        slot=None, slot_id=None, frequency=None, factor_values_store=None,
        factor_identities={"alpha": uncommitted_hash},
    )
    with pytest.raises(ValueError, match="factor_identities"):
        pinned_uncommitted.get_factor_values("alpha", START, END)
    with pytest.raises(ValueError, match="factor_identities"):
        load_factor_data(
            None, "factor_values", ["alpha"], START, END, config=NO_CACHE,
            slot=slot, frequency=frequency, factor_values_store=store,
            factor_identities={"alpha": uncommitted_hash},
        )


def test_size_conditional_prepared_panel_drops_full_day_and_series_label_exits(tmp_path):
    from factor_synthesis.pipeline.preprocessing import bind_synthesis_panel
    from factor_synthesis.pipeline.size_conditional_method import (
        FIXED_BUCKET_EDGES, FIXED_GATE_CANDIDATES, load_or_build_size_conditional_snapshot,
        prepare_size_conditional_panel, run_size_conditional_synthesis,
        size_conditional_snapshot_identity,
    )

    sc_start, sc_end = "2026-01-05", "2026-02-27"
    sc_stocks = [f"{i:06d}.XSHE" for i in range(1, 26)]
    with duckdb.connect(config={"threads": 1}) as conn:
        declare_market_db(conn, 'cn_equity')
        slot = build_jq_ashare_local(conn, start=sc_start, end=sc_end)
        days = slot.calendar.sessions(sc_start, sc_end)
        index = pd.MultiIndex.from_product([days, sc_stocks], names=["date", "stock_code"])
        rng = np.random.default_rng(2026)
        raw = pd.DataFrame(rng.normal(size=(len(index), 2)), index=index, columns=FACTORS)
        i = np.arange(len(raw), dtype=float)
        sources = raw.reset_index().assign(
            close=80 + i / 200 + (i % len(sc_stocks)),
            factor=1.0,
            natural_log_of_market_cap=21 + (i % len(sc_stocks)) / 4 + raw.beta.to_numpy() / 10,
        )
        conn.execute("""CREATE TABLE price_data_daily AS SELECT
            date::DATE AS date, stock_code, close, close - 1 AS open, close AS high,
            close AS low, 1.0 AS volume, factor FROM sources""")
        conn.execute("CREATE TABLE factor_data AS SELECT date::DATE AS date, stock_code, natural_log_of_market_cap FROM sources")

        store = MarketFactorValueStore(tmp_path / "store_sc")
        for factor in FACTORS:
            identity, payload = compute_factor_identity_hash(
                factor_id=factor, factor_class="tests.Alpha", source_sha256="a" * 64, params={},
                frequency="1d", session_view="ETH", analysis_mode="cross_sectional",
                bucket_strategy="session", calendar_hash=slot.calendar.calendar_hash,
                slot_id=slot.slot_id, slot_config_hash="b" * 64, adjustment_policy="none",
                slot_data_fingerprint=bind_market_db_fingerprint({"fixture": "v1"}, slot_market_db_identity(slot)), code_version="synthetic",
            )
            record = build_identity_record(factor_identity_hash=identity, payload=payload, code_version_source="test")
            grid = slot.calendar.bar_grid("1d", sc_start, sc_end)
            rows = grid.merge(pd.DataFrame({"instrument_id": sc_stocks}), how="cross")
            keys = pd.MultiIndex.from_arrays([pd.to_datetime(rows.session_id), rows.instrument_id], names=raw.index.names)
            batch = rows.assign(
                factor_id=factor, factor_identity_hash=identity, frequency="1d", session_view="ETH",
                factor_value=raw[factor].reindex(keys).to_numpy(), source_build_id="fixture",
                calendar_hash=slot.calendar.calendar_hash, code_version="synthetic",
                created_at=pd.Timestamp("2026-03-01", tz="UTC"), batch_id="fixture",
            )
            store.append_factor_values(batch, identity_record=record, calendar=slot.calendar)

        loaded = load_factor_data(
            None, "factor_values", FACTORS, sc_start, sc_end, config=NO_CACHE,
            slot=slot, factor_values_store=store,
        )
        model_panel = loaded.loc[loaded.index.get_level_values("date") < pd.Timestamp(sc_end)]
        base_labels = calculate_forward_returns(model_panel, None, "", "", period=1, slot=slot)
        labels = (0.04 * loaded["alpha"].reindex(base_labels.index) + 0.001).rename("forward_return")
        labels.attrs = dict(base_labels.attrs)

        cap = load_market_cap_data(None, "factor_data", sc_start, sc_end, set(sc_stocks), slot=slot)
        dropped_day = loaded.index.get_level_values("date").min()
        cap.loc[cap.index.get_level_values("date") == dropped_day] = np.nan

        synth, _ = _synthetic_orchestrator(tmp_path)
        synth.config["performance_evaluation"] = {
            "top_k_strategy": {
                "enabled": True, "top_k": 10, "holding_period": 1,
                "cost_rate": 0.001, "enable_tday_filter": True,
            }
        }
        sc_cfg = {
            "target_period": 1,
            "target_cs_demean": False,
            "preprocess": {"ALL": "zscore"},
            "lasso_alpha_range": [0.001, 0.01],
            "n_alphas": 2,
            "l1_ratio_range": [0.9],
            "size_conditioning": {
                "bucket_edges": list(FIXED_BUCKET_EDGES),
                "gate_candidates": [list(g) for g in FIXED_GATE_CANDIDATES],
                "interaction_shrinkage_grid": [1.0],
                "inner_folds": 2,
                "embargo_days": 1,
                "stability_threshold": 0.6,
                "bootstrap_samples": 10,
            },
        }

        prepared = prepare_size_conditional_panel(synth, loaded, labels, cap, sc_cfg)
        dropped_key = dropped_day.strftime("%Y-%m-%d")
        assert dropped_key not in prepared["label_context"]["_label_exit_dates"]
        assert dropped_key in prepared["raw_returns"].attrs["label_exit_dates"]

        scores, info = run_size_conditional_synthesis(
            synth, prepared["predict_factors"], prepared["raw_returns"], cap,
            "2026-01-05", "2026-02-20", {**sc_cfg, **prepared["label_context"]},
            prepared_panel=prepared, slot=slot,
        )
        assert not scores.empty and info["selected_policy"]

        # pd.Series mappings remain supported, keep producer exit times authoritative, and reject missing/conflicting active keys.
        series_exits = pd.Series(prepared["label_context"]["_label_exit_dates"])
        identity = size_conditional_snapshot_identity(
            {}, {**sc_cfg, "_label_exit_dates": series_exits}, FACTORS, sc_start, sc_end, [],
        )
        assert identity["label_producer"]["exit_dates"] == prepared["label_context"]["_label_exit_dates"]

        series_labels = prepared["raw_returns"].copy()
        series_labels.attrs = dict(prepared["raw_returns"].attrs, label_exit_dates=pd.Series(labels.attrs["label_exit_dates"]))
        _, bound_cfg = bind_synthesis_panel(
            synth, prepared["predict_factors"], {**sc_cfg, "_label_exit_dates": series_exits},
            {"slot": slot}, series_labels,
        )
        assert isinstance(bound_cfg["_label_exit_dates"], pd.Series)
        assert bound_cfg["_label_exit_dates"].loc[dropped_key] == labels.attrs["label_exit_dates"][dropped_key]

        with pytest.raises(ValueError, match="label_exit_dates"):
            bind_synthesis_panel(
                synth, prepared["predict_factors"],
                {**sc_cfg, "_label_exit_dates": series_exits.iloc[1:]},
                {"slot": slot}, series_labels,
            )
        conflicting = series_exits.copy()
        conflicting.iloc[0] = "2026-01-01"
        with pytest.raises(ValueError, match="label_exit_dates"):
            bind_synthesis_panel(
                synth, prepared["predict_factors"],
                {**sc_cfg, "_label_exit_dates": conflicting},
                {"slot": slot}, series_labels,
            )

        series_panel = dict(prepared, raw_returns=series_labels)
        first_snap, first_info = load_or_build_size_conditional_snapshot(
            tmp_path / "sc_snapshot", identity, lambda: series_panel, enabled=True,
        )
        second_snap, second_info = load_or_build_size_conditional_snapshot(
            tmp_path / "sc_snapshot", identity, lambda: series_panel, enabled=True,
        )
        assert first_info["status"] == "miss"
        assert second_info["status"] == "hit"
        assert second_snap["raw_returns"].attrs["label_exit_dates"] == labels.attrs["label_exit_dates"]
        assert first_snap["label_context"] == second_snap["label_context"]


@pytest.mark.slow
def test_ashare_5min_missing_market_cap_day_consistent_across_windows(tmp_path):
    from factor_synthesis.core.pool_manager import MARKET_CAP_FEATURE, aligned_aux_feature

    start, end = "2026-01-05", "2026-01-07"
    stocks = STOCKS[:8]
    with duckdb.connect(config={"threads": 1}) as conn:
        declare_market_db(conn, 'cn_equity')
        slot = build_jq_ashare_local(conn, start=start, end=end)
        days = slot.calendar.sessions(start, end)
        # 2026-01-05 and 2026-01-07 have market cap, while 2026-01-06 is missing.
        cap_rows = []
        ind_rows = []
        for day_idx, day in enumerate(days):
            for s_idx, stock in enumerate(stocks):
                if day != pd.Timestamp("2026-01-06"):
                    cap_rows.append((day.date(), stock, 20.0 + day_idx * 10.0 + s_idx / 4.0))
                ind_rows.append((day.date(), stock, "I1" if s_idx % 2 == 0 else "I2"))
        conn.execute("CREATE TABLE factor_data (date DATE, stock_code VARCHAR, natural_log_of_market_cap DOUBLE)")
        conn.executemany("INSERT INTO factor_data VALUES (?, ?, ?)", cap_rows)
        conn.execute("CREATE TABLE industry_membership (date DATE, stock_code VARCHAR, sw_l1_code VARCHAR)")
        conn.executemany("INSERT INTO industry_membership VALUES (?, ?, ?)", ind_rows)

        jan6_bars = slot.calendar.bar_grid("5min", "2026-01-06", "2026-01-06").timestamp_utc
        jan7_bars = slot.calendar.bar_grid("5min", "2026-01-07", "2026-01-07").timestamp_utc

        cap_05_07 = aligned_aux_feature(slot, MARKET_CAP_FEATURE, stocks, "2026-01-05", "2026-01-07", frequency="5min", shift=0)
        cap_06_07 = aligned_aux_feature(slot, MARKET_CAP_FEATURE, stocks, "2026-01-06", "2026-01-07", frequency="5min", shift=0)
        cap_07_07 = aligned_aux_feature(slot, MARKET_CAP_FEATURE, stocks, "2026-01-07", "2026-01-07", frequency="5min", shift=0)

        # 2026-01-06 receives 2026-01-05's market cap; 2026-01-07 has no valid prior-session cap across all windows.
        np.testing.assert_allclose(cap_05_07.loc[(jan6_bars[0], stocks[0])], 20.0, rtol=0, atol=1e-12)
        np.testing.assert_allclose(cap_06_07.loc[(jan6_bars[0], stocks[0])], 20.0, rtol=0, atol=1e-12)
        assert not cap_05_07.index.get_level_values("date").isin(jan7_bars).any()
        assert not cap_06_07.index.get_level_values("date").isin(jan7_bars).any()
        assert cap_07_07.empty

        store = MarketFactorValueStore(tmp_path / "store_5m_gap")
        grid = slot.calendar.bar_grid("5min", start, end)
        panel_rows = grid.merge(pd.DataFrame({"instrument_id": stocks}), how="cross")
        stock_offset = {s: idx / 4.0 for idx, s in enumerate(stocks)}
        alpha_vals = [20.0 + stock_offset[row.instrument_id] for row in panel_rows.itertuples(index=False)]
        idx = pd.MultiIndex.from_arrays([panel_rows.timestamp_utc, panel_rows.instrument_id], names=["date", "stock_code"])
        panel = pd.DataFrame({"alpha": alpha_vals, "beta": np.arange(len(idx), dtype=float)}, index=idx)
        for factor in FACTORS:
            identity, payload = compute_factor_identity_hash(
                factor_id=factor, factor_class="tests.Alpha", source_sha256="a" * 64, params={},
                frequency="5min", session_view="ETH", analysis_mode="cross_sectional",
                bucket_strategy="segment_anchored", calendar_hash=slot.calendar.calendar_hash,
                slot_id=slot.slot_id, slot_config_hash="b" * 64, adjustment_policy="none",
                slot_data_fingerprint=bind_market_db_fingerprint({"fixture": "v1"}, slot_market_db_identity(slot)), code_version="synthetic",
            )
            record = build_identity_record(factor_identity_hash=identity, payload=payload, code_version_source="test")
            batch = panel_rows.assign(
                factor_id=factor, factor_identity_hash=identity, frequency="5min", session_view="ETH",
                factor_value=panel[factor].to_numpy(), source_build_id="fixture",
                calendar_hash=slot.calendar.calendar_hash, code_version="synthetic",
                created_at=pd.Timestamp("2026-02-01", tz="UTC"), batch_id="fixture",
            )
            store.append_factor_values(batch, identity_record=record, calendar=slot.calendar)

        for neu_cfg in (
            {"enabled": True, "industry": False, "on_missing_aux": "skip"},
            {"enabled": True, "industry": True, "on_missing_aux": "skip"},
        ):
            wide = load_factor_data(
                None, "factor_values", FACTORS, "2026-01-05", "2026-01-07", config=NO_CACHE,
                slot=slot, frequency="5min", factor_values_store=store, neutralization_config=neu_cfg,
            )
            mid = load_factor_data(
                None, "factor_values", FACTORS, "2026-01-06", "2026-01-07", config=NO_CACHE,
                slot=slot, frequency="5min", factor_values_store=store, neutralization_config=neu_cfg,
            )
            narrow = load_factor_data(
                None, "factor_values", FACTORS, "2026-01-07", "2026-01-07", config=NO_CACHE,
                slot=slot, frequency="5min", factor_values_store=store, neutralization_config=neu_cfg,
            )
            jan6_overlap = wide.index.intersection(mid.index)
            jan6_overlap = jan6_overlap[jan6_overlap.get_level_values("date").isin(jan6_bars[1:])]
            _assert_exact_panel(wide.loc[jan6_overlap], mid.loc[jan6_overlap])

            jan7_overlap = wide.index.intersection(narrow.index)
            assert len(jan7_overlap) == len(jan7_bars[1:]) * len(stocks)
            _assert_exact_panel(wide.loc[jan7_overlap], narrow.loc[jan7_overlap])
            _assert_exact_panel(mid.loc[jan7_overlap], narrow.loc[jan7_overlap])
            if not neu_cfg["industry"]:
                np.testing.assert_allclose(
                    narrow.loc[(jan7_bars[1], stocks[0]), "alpha"], 20.0, rtol=0, atol=1e-12,
                )


def test_lasso_and_lightgbm_align_non_null_labels_and_enforce_active_exits(tmp_path, ashare, local_model_tracking):
    from factor_synthesis.qlib_adapter.panel_purged_kfold import LabelIsolationError

    _, slot, raw, _ = ashare
    stocks = STOCKS[:2]
    panel_raw = raw.loc[raw.index.get_level_values("stock_code").isin(stocks)]
    store = MarketFactorValueStore(tmp_path / "store_nan_labels")
    _save_panel(store, slot, "1d", panel_raw)
    loaded = load_factor_data(
        None, "factor_values", FACTORS, START, END, config=NO_CACHE,
        slot=slot, factor_values_store=store,
    )
    model_panel = loaded.loc[loaded.index.get_level_values("date") < pd.Timestamp(END)]
    base_labels = calculate_forward_returns(model_panel, None, "", "", period=1, slot=slot)

    # Retain 2026-01-06 in the factor panel while making all labels on that date NaN
    # and keeping producer exits as a pd.Series covering only valid label dates.
    nan_day = pd.Timestamp("2026-01-06")
    nan_key = nan_day.strftime("%Y-%m-%d")
    labels_with_gap = base_labels.reindex(model_panel.index)
    labels_with_gap.loc[labels_with_gap.index.get_level_values("date") == nan_day] = np.nan
    active_exits = pd.Series({
        day: exit_day
        for day, exit_day in base_labels.attrs["label_exit_dates"].items()
        if day != nan_key
    })
    labels_with_gap.attrs = dict(base_labels.attrs, label_exit_dates=active_exits)

    synth, _ = _synthetic_orchestrator(tmp_path)
    synth.config["rolling_window"]["min_train_samples"] = 4
    cfg = _method_options()

    for run in (run_lasso_synthesis, run_lightgbm_synthesis):
        scores, info = run(synth, loaded, labels_with_gap, "2026-01-06", "2026-01-22", cfg, slot=slot)
        assert not scores.empty and info

    # Missing exit on an active (non-null) label date still fails isolation.
    active_day = "2026-01-07"
    incomplete_labels = labels_with_gap.copy()
    incomplete_labels.attrs = dict(
        base_labels.attrs,
        label_exit_dates=active_exits.drop(labels=[active_day]),
    )
    for run in (run_lasso_synthesis, run_lightgbm_synthesis):
        with pytest.raises(LabelIsolationError, match="missing label exit"):
            run(synth, loaded, incomplete_labels, "2026-01-06", "2026-01-22", cfg, slot=slot)

    # Conflicting configured exit on an active label date still fails validation.
    conflicting_cfg = {
        **cfg,
        "_label_exit_dates": active_exits.copy(),
    }
    conflicting_cfg["_label_exit_dates"].loc[active_day] = "2026-01-01"
    for run in (run_lasso_synthesis, run_lightgbm_synthesis):
        with pytest.raises(ValueError, match="label_exit_dates"):
            run(synth, loaded, labels_with_gap, "2026-01-06", "2026-01-22", conflicting_cfg, slot=slot)


def _synthetic_futures_roll_slot(base_slot, bars_by_key, frequency="1d"):
    """Wrap a calendar slot with an in-memory bar feed carrying concrete_instrument_id."""
    parsed = Frequency.parse(frequency)
    grid = base_slot.calendar.bar_grid(parsed, "2026-01-05", "2026-01-12")

    class _RollFeed:
        view = "ETH"

        def read_signal_bars(self, instruments, freq, *, start_utc, end_utc, as_of_utc):
            return self.read_execution_bars(
                instruments, freq, start_utc=start_utc, end_utc=min(end_utc, as_of_utc),
            )

        def read_execution_bars(self, instruments, freq, *, start_utc, end_utc):
            window = grid.loc[grid.timestamp_utc.between(pd.Timestamp(start_utc), pd.Timestamp(end_utc))]
            rows = []
            for row in window.itertuples(index=False):
                key_val = row.session_id if parsed.kind == "session" else row.timestamp_utc
                for inst in instruments:
                    spec = bars_by_key.get((inst, key_val))
                    if spec is None:
                        continue
                    open_px, close_px, concrete = spec
                    rows.append({
                        "timestamp_utc": row.timestamp_utc,
                        "session_id": row.session_id,
                        "instrument_id": inst,
                        "open": open_px,
                        "high": max(open_px, close_px),
                        "low": min(open_px, close_px),
                        "close": close_px,
                        "volume": 100.0,
                        "concrete_instrument_id": concrete,
                    })
            return pd.DataFrame(rows)

    return replace(base_slot, slot_id="synthetic_futures", bar_feed=_RollFeed())


def _roll_gap_bars(calendar, delta: float, frequency: str = "1d"):
    """Two-contract sequence with identical internal 2% returns and an injected roll gap delta."""
    parsed = Frequency.parse(frequency)
    grid = calendar.bar_grid(parsed, "2026-01-05", "2026-01-09")
    keys = (grid.session_id if parsed.kind == "session" else grid.timestamp_utc).tolist()[:4]
    c2_base = 100.0 + delta
    specs = [
        (100.0, 100.0, "CU2602.SHFE"),
        (102.0, 102.0, "CU2602.SHFE"),
        (c2_base, c2_base, "CU2603.SHFE"),
        (c2_base * 1.02, c2_base * 1.02, "CU2603.SHFE"),
    ]
    return keys, {("CU", key): spec for key, spec in zip(keys, specs)}


@pytest.mark.parametrize("frequency", ["1d", "1h"])
def test_futures_roll_gap_invariance_across_synthesis_modes(ashare, frequency):
    _, base_slot, _, _ = ashare
    keys_neg, bars_neg = _roll_gap_bars(base_slot.calendar, delta=-20.0, frequency=frequency)
    keys_pos, bars_pos = _roll_gap_bars(base_slot.calendar, delta=+50.0, frequency=frequency)
    slot_neg = _synthetic_futures_roll_slot(base_slot, bars_neg, frequency=frequency)
    slot_pos = _synthetic_futures_roll_slot(base_slot, bars_pos, frequency=frequency)

    dates = pd.to_datetime(keys_neg[:3]) if frequency == "1d" else pd.DatetimeIndex(keys_neg[:3])
    factor_df = pd.DataFrame(
        {"alpha": [1.0, 2.0, 3.0]},
        index=pd.MultiIndex.from_product([dates, ["CU"]], names=["date", "stock_code"]),
    )
    ret_neg = calculate_forward_returns(factor_df, None, "", "", period=1, slot=slot_neg, frequency=frequency)
    ret_pos = calculate_forward_returns(factor_df, None, "", "", period=1, slot=slot_pos, frequency=frequency)

    roll_key = (dates[1], "CU")
    assert roll_key not in ret_neg.index and roll_key not in ret_pos.index
    assert list(ret_neg.index) == [(dates[0], "CU"), (dates[2], "CU")]
    np.testing.assert_allclose(ret_neg.to_numpy(), ret_pos.to_numpy(), rtol=0, atol=1e-12)
    np.testing.assert_allclose(ret_neg.to_numpy(), [0.02, 0.02], rtol=0, atol=1e-12)

    if frequency == "1d":
        pairs = [(dates[0], dates[1]), (dates[1], dates[2]), (dates[2], pd.Timestamp(keys_neg[3]))]
        for getter, kwargs in (
            (get_open_price_data, {"for_label": True}),
            (get_complete_price_data, {}),
        ):
            px_neg = getter(None, "", ["CU"], keys_neg[0], keys_neg[3], slot=slot_neg, **kwargs)
            px_pos = getter(None, "", ["CU"], keys_pos[0], keys_pos[3], slot=slot_pos, **kwargs)
            assert "concrete_instrument_id" in px_neg.attrs
            sched_neg = calculate_scheduled_price_returns(factor_df, px_neg, pairs)
            sched_pos = calculate_scheduled_price_returns(factor_df, px_pos, pairs)
            assert roll_key not in sched_neg.index and roll_key not in sched_pos.index
            assert list(sched_neg.index) == [(dates[0], "CU"), (dates[2], "CU")]
            np.testing.assert_allclose(sched_neg.to_numpy(), sched_pos.to_numpy(), rtol=0, atol=1e-12)
            np.testing.assert_allclose(sched_neg.to_numpy(), [0.02, 0.02], rtol=0, atol=1e-12)


def test_futures_multi_roll_and_staggered_products_with_ashare_compatibility(ashare):
    conn, base_slot, _, _ = ashare
    days = ["2026-01-05", "2026-01-06", "2026-01-07", "2026-01-08", "2026-01-09"]
    bars = {
        # RB rolls on Jan 06 (C1->C2) and Jan 08 (C2->C3), stays on C2 for Jan 06->07.
        ("RB", "2026-01-05"): (100.0, 100.0, "RB2605.SHFE"),
        ("RB", "2026-01-06"): (120.0, 120.0, "RB2606.SHFE"),
        ("RB", "2026-01-07"): (122.4, 122.4, "RB2606.SHFE"),
        ("RB", "2026-01-08"): (150.0, 150.0, "RB2610.SHFE"),
        ("RB", "2026-01-09"): (153.0, 153.0, "RB2610.SHFE"),
        # CU rolls on Jan 07 only (staggered relative to RB).
        ("CU", "2026-01-05"): (200.0, 200.0, "CU2602.SHFE"),
        ("CU", "2026-01-06"): (204.0, 204.0, "CU2602.SHFE"),
        ("CU", "2026-01-07"): (250.0, 250.0, "CU2603.SHFE"),
        ("CU", "2026-01-08"): (255.0, 255.0, "CU2603.SHFE"),
        ("CU", "2026-01-09"): (260.1, 260.1, "CU2603.SHFE"),
        # AL switches C1 -> C2 -> C1 (same endpoint concrete contract, switched mid-window on Jan 06).
        ("AL", "2026-01-05"): (300.0, 300.0, "AL2602.SHFE"),
        ("AL", "2026-01-06"): (350.0, 350.0, "AL2603.SHFE"),
        ("AL", "2026-01-07"): (310.0, 310.0, "AL2602.SHFE"),
        ("AL", "2026-01-08"): (316.2, 316.2, "AL2602.SHFE"),
        ("AL", "2026-01-09"): (320.0, 320.0, "AL2602.SHFE"),
        # Equity-style instrument with no concrete_instrument_id.
        ("000001.XSHE", "2026-01-05"): (10.0, 10.0, None),
        ("000001.XSHE", "2026-01-06"): (10.5, 10.5, None),
        ("000001.XSHE", "2026-01-07"): (11.0, 11.0, None),
        ("000001.XSHE", "2026-01-08"): (12.1, 12.1, None),
        ("000001.XSHE", "2026-01-09"): (12.705, 12.705, None),
    }
    slot = _synthetic_futures_roll_slot(base_slot, bars, frequency="1d")
    ts = pd.to_datetime(days)
    instruments = ["RB", "CU", "AL", "000001.XSHE"]
    idx = pd.MultiIndex.from_product([ts[:4], instruments], names=["date", "stock_code"])
    factor_df = pd.DataFrame({"alpha": np.ones(len(idx))}, index=idx)

    # Multi-roll windows: Jan 05->08 spans C1->C2->C3 (RB); Jan 05->07 spans C1->C2->C1 (AL).
    close_3d = calculate_forward_returns(factor_df, None, "", "", period=3, slot=slot)
    assert (ts[0], "RB") not in close_3d.index
    assert close_3d.loc[(ts[0], "000001.XSHE")] == pytest.approx(0.21)
    close_2d = calculate_forward_returns(factor_df, None, "", "", period=2, slot=slot)
    assert (ts[0], "AL") not in close_2d.index
    assert close_2d.loc[(ts[0], "000001.XSHE")] == pytest.approx(0.10)

    # Staggered 1-session windows: RB vs CU exclude/keep independently on the same dates.
    close_1d = calculate_forward_returns(factor_df, None, "", "", period=1, slot=slot)
    assert (ts[0], "RB") not in close_1d.index and close_1d.loc[(ts[0], "CU")] == pytest.approx(0.02)
    assert close_1d.loc[(ts[1], "RB")] == pytest.approx(0.02) and (ts[1], "CU") not in close_1d.index
    assert (ts[2], "RB") not in close_1d.index and close_1d.loc[(ts[2], "CU")] == pytest.approx(0.02)
    assert close_1d.loc[(ts[2], "AL")] == pytest.approx(0.02)

    # Scheduled mode mirrors staggered RB/CU isolation and excludes both multi-roll patterns.
    open_wide = get_open_price_data(None, "", instruments, days[0], days[-1], slot=slot, for_label=True)
    sched_1d = calculate_scheduled_price_returns(
        factor_df, open_wide, [(ts[0], ts[1]), (ts[1], ts[2]), (ts[2], ts[3])],
    )
    assert (ts[0], "RB") not in sched_1d.index and sched_1d.loc[(ts[0], "CU")] == pytest.approx(0.02)
    assert sched_1d.loc[(ts[1], "RB")] == pytest.approx(0.02) and (ts[1], "CU") not in sched_1d.index
    assert (ts[2], "RB") not in sched_1d.index and sched_1d.loc[(ts[2], "CU")] == pytest.approx(0.02)

    sched_2d = calculate_scheduled_price_returns(factor_df, open_wide, [(ts[0], ts[2])])
    assert (ts[0], "AL") not in sched_2d.index
    assert sched_2d.loc[(ts[0], "000001.XSHE")] == pytest.approx(0.10)
    sched_3d = calculate_scheduled_price_returns(factor_df, open_wide, [(ts[0], ts[3])])
    assert (ts[0], "RB") not in sched_3d.index
    assert sched_3d.loc[(ts[0], "000001.XSHE")] == pytest.approx(0.21)

    # Pure A-share slot and DuckDB paths without concrete_instrument_id stay intact.
    from calendar_test_support import seed_calendar

    seed_calendar(conn, START, END)
    ashare_idx = pd.MultiIndex.from_product([ts[:2], STOCKS[:2]], names=["date", "stock_code"])
    ashare_df = pd.DataFrame({"alpha": [1.0] * 4}, index=ashare_idx)
    assert len(calculate_forward_returns(ashare_df, None, "", "", period=1, slot=base_slot)) == 4
    assert len(calculate_forward_returns(ashare_df, conn, "price_data_daily", "factor_data", period=1)) == 4


def test_futures_legacy_daily_multibar_keeps_price_and_contract_from_same_row():
    from calendar_test_support import seed_calendar

    with duckdb.connect(config={"threads": 1}) as conn:
        seed_calendar(conn, "2026-01-05", "2026-01-07")
        conn.execute("CREATE TABLE prices (date TIMESTAMP, stock_code VARCHAR, close DOUBLE, concrete_instrument_id VARCHAR)")
        conn.executemany(
            "INSERT INTO prices VALUES (?, ?, ?, ?)",
            [
                ("2026-01-05 09:30:00", "CU", 100.0, "C1"),
                ("2026-01-05 15:00:00", "CU", None, "C2"),
                ("2026-01-06 15:00:00", "CU", 80.0, "C2"),
                # Intraday C1 -> C2 -> C1 roundtrip with NULL on C2 row must also be conservatively excluded.
                ("2026-01-05 09:30:00", "RB", 100.0, "R1"),
                ("2026-01-05 15:00:00", "RB", None, "R2"),
                ("2026-01-06 15:00:00", "RB", 102.0, "R1"),
                # Same-contract intraday rows keep exact last observed price return.
                ("2026-01-05 09:30:00", "AL", 99.0, "A1"),
                ("2026-01-05 15:00:00", "AL", 100.0, "A1"),
                ("2026-01-06 15:00:00", "AL", 102.0, "A1"),
            ],
        )
        d0, d1 = pd.Timestamp("2026-01-05"), pd.Timestamp("2026-01-06")
        idx = pd.MultiIndex.from_product([[d0], ["CU", "RB", "AL"]], names=["date", "stock_code"])
        factor_df = pd.DataFrame({"alpha": [1.0, 1.0, 1.0]}, index=idx)

        fixed = calculate_forward_returns(factor_df, conn, "prices", "prices", period=1, pit_enabled=False)
        assert list(fixed.index) == [(d0, "AL")]
        assert fixed.loc[(d0, "AL")] == pytest.approx(0.02)

        wide_close = get_complete_price_data(conn, "prices", ["CU", "RB", "AL"], "2026-01-05", "2026-01-06", pit_enabled=False)
        assert wide_close.attrs["concrete_instrument_id"].loc[d0, "CU"] == "C1"
        sched = calculate_scheduled_price_returns(factor_df, wide_close, [(d0, d1)])
        assert list(sched.index) == [(d0, "AL")]
        assert sched.loc[(d0, "AL")] == pytest.approx(0.02)

        # B5: ambiguous mid-window day where all instruments have NULL close must preserve its own date index.
        conn.execute("CREATE TABLE prices_mid_null (date TIMESTAMP, stock_code VARCHAR, open DOUBLE, close DOUBLE, concrete_instrument_id VARCHAR)")
        conn.executemany(
            "INSERT INTO prices_mid_null VALUES (?, ?, ?, ?, ?)",
            [
                ("2026-01-05 15:00:00", "CU", 100.0, 100.0, "C1"),
                ("2026-01-06 09:30:00", "CU", None, None, "C2"),
                ("2026-01-06 15:00:00", "CU", None, None, "C1"),
                ("2026-01-07 15:00:00", "CU", 102.0, 102.0, "C1"),
                ("2026-01-05 15:00:00", "RB", 200.0, 200.0, "R1"),
                ("2026-01-06 15:00:00", "RB", None, None, "R1"),
                ("2026-01-07 15:00:00", "RB", 204.0, 204.0, "R1"),
            ],
        )
        d2 = pd.Timestamp("2026-01-07")
        idx_mid = pd.MultiIndex.from_product([[d0], ["CU", "RB"]], names=["date", "stock_code"])
        fdf_mid = pd.DataFrame({"alpha": [1.0, 1.0]}, index=idx_mid)
        fixed_mid = calculate_forward_returns(fdf_mid, conn, "prices_mid_null", "prices_mid_null", period=2, pit_enabled=False)
        assert list(fixed_mid.index) == [(d0, "RB")]
        assert fixed_mid.loc[(d0, "RB")] == pytest.approx(0.02)
        open_mid = get_open_price_data(conn, "prices_mid_null", ["CU", "RB"], "2026-01-05", "2026-01-07", pit_enabled=False, for_label=True)
        sched_open_mid = calculate_scheduled_price_returns(fdf_mid, open_mid, [(d0, d2)])
        assert list(sched_open_mid.index) == [(d0, "RB")]
        assert sched_open_mid.loc[(d0, "RB")] == pytest.approx(0.02)
        close_mid = get_complete_price_data(conn, "prices_mid_null", ["CU", "RB"], "2026-01-05", "2026-01-07", pit_enabled=False)
        sched_close_mid = calculate_scheduled_price_returns(fdf_mid, close_mid, [(d0, d2)])
        assert list(sched_close_mid.index) == [(d0, "RB")]
        assert sched_close_mid.loc[(d0, "RB")] == pytest.approx(0.02)


@pytest.mark.parametrize(
    "contracts,expected_dates",
    [
        (["C1", "C2", "C2"], ["2026-01-06"]),
        ([pd.NA, "C1", "C2", "C2"], ["2026-01-07"]),
    ],
    ids=["nullable-string", "leading-na-nullable-string"],
)
def test_scheduled_returns_nullable_string_and_clean_label_attrs(contracts, expected_dates):
    dates = pd.date_range("2026-01-05", periods=len(contracts), freq="D")
    prices = pd.DataFrame({"CU": [100.0, 100.0, 80.0, 81.6][-len(contracts):]}, index=dates)
    prices.attrs["concrete_instrument_id"] = pd.DataFrame(
        {"CU": pd.array(contracts, dtype="string")},
        index=dates,
    )
    if len(contracts) == 3:
        prices["CU"] = [100.0, 80.0, 81.6]
    idx = pd.MultiIndex.from_product([dates[:-1], ["CU"]], names=["date", "stock_code"])
    factor_df = pd.DataFrame({"alpha": np.ones(len(idx))}, index=idx)
    pairs = list(zip(dates[:-1], dates[1:]))

    result = calculate_scheduled_price_returns(factor_df, prices, pairs)
    assert [d.strftime("%Y-%m-%d") for d in result.index.get_level_values("date")] == expected_dates
    assert result.iloc[0] == pytest.approx(0.02)
    assert "concrete_instrument_id" not in result.attrs
    assert "_roll_ambiguous" not in result.attrs
    assert json.loads(json.dumps(result.attrs)) == result.attrs

    # Non-overlapping slices concatenate cleanly without DataFrame-in-attrs ambiguity.
    extra_prices = pd.DataFrame({"CU": [100.0, 102.0, 80.0, 81.6]}, index=pd.date_range("2026-01-05", periods=4, freq="D"))
    extra_prices.attrs["concrete_instrument_id"] = pd.DataFrame(
        {"CU": pd.array(["C1", "C1", "C2", "C2"], dtype="string")},
        index=extra_prices.index,
    )
    extra_idx = pd.MultiIndex.from_product([extra_prices.index[:-1], ["CU"]], names=["date", "stock_code"])
    multi = calculate_scheduled_price_returns(
        pd.DataFrame({"alpha": [1.0, 1.0, 1.0]}, index=extra_idx),
        extra_prices,
        list(zip(extra_prices.index[:-1], extra_prices.index[1:])),
    )
    stitched = pd.concat([multi.iloc[:1], multi.iloc[1:]])
    pd.testing.assert_series_equal(stitched, multi)


@pytest.mark.slow
@pytest.mark.usefixtures("warm_market_calendars")
def test_factor_synthesizer_excludes_futures_rolls_across_all_label_modes():
    import run_factor_synthesis
    from slots.cn_futures import build_cn_futures_slot
    from test_slot_futures import _populate
    from utils.bars.futures_roll import build_roll_schedule

    start, end = "2026-01-05", "2026-01-09"
    with duckdb.connect(config={"threads": 1}) as conn:
        _populate(conn, root="CU", exchange="SHFE", start=start, end=end, expiries=["2026-02", "2026-03"])
        build_roll_schedule(conn, product_roots=["CU"], start="2026-01-06", end=end)
        slot = build_cn_futures_slot(conn, product_root="CU", start=start, end=end, adjustment="ratio_back")

        synth = object.__new__(run_factor_synthesis.FactorSynthesizer)
        synth.price_table = ""
        synth.fundamental_table = ""
        synth.pit_config = {"enabled": False}
        synth.skip_months_backtest = False
        synth.skip_months = None
        synth.frequency = "1d"
        synth.logger = LOG
        synth._use_slot_feeds = lambda: True
        synth._get_slot = lambda: slot
        synth._get_price_conn = lambda: conn
        synth._compute_dynamic_pools_for_topk = lambda *_args: {}

        days = pd.to_datetime(["2026-01-06", "2026-01-07", "2026-01-08", "2026-01-09"])
        base_cfg = {
            "stock_pool": {"rebalance_schedule": "daily"},
            "performance_evaluation": {"top_k_strategy": {"holding_period": 1}},
        }

        # Roll occurs on 2026-01-07 (CU2602 -> CU2603); 2026-01-07->08 and 08->09 stay on CU2603.
        for mode, factor_days, expected in (
            ("close_to_close", days[:3], [(days[1], 127.0 / 125.0 - 1.0), (days[2], 129.0 / 127.0 - 1.0)]),
            ("next_rebalance_open", days, [(days[1], 126.0 / 124.0 - 1.0), (days[2], 128.0 / 126.0 - 1.0)]),
            ("next_rebalance_close", days, [(days[1], 127.0 / 125.0 - 1.0), (days[2], 129.0 / 127.0 - 1.0)]),
        ):
            factor_df = pd.DataFrame(
                {"alpha": np.arange(1.0, len(factor_days) + 1.0)},
                index=pd.MultiIndex.from_product([factor_days, ["CU"]], names=["date", "stock_code"]),
            )
            synth.config = {**base_cfg, "label_definition": {"mode": mode}}
            labels = synth.calculate_forward_returns(factor_df, period=1)
            assert (days[0], "CU") not in labels.index
            assert list(labels.index) == [(day, "CU") for day, _ in expected]
            np.testing.assert_allclose(labels.to_numpy(), [val for _, val in expected], rtol=0, atol=1e-12)


@pytest.mark.parametrize("frequency", ["1d", "1h"])
def test_composite_factor_base_target_returns_exclude_futures_rolls(ashare, tmp_path, frequency):
    from factor_synthesis.composite_factor_base import CompositeFactorBase
    from factor_synthesis.factor_composer import SynthesisConfig

    conn, base_slot, _, _ = ashare
    parsed = Frequency.parse(frequency)
    grid = base_slot.calendar.bar_grid(parsed, "2026-01-05", "2026-01-12")
    keys = (grid.session_id if parsed.kind == "session" else grid.timestamp_utc).tolist()[:5]

    def _build_bars(delta: float):
        c2_base = 100.0 + delta
        return {
            # CU: C1(100 -> 102, +2%) rolls on key[2] to C2(c2_base -> c2_base*1.02, +2%)
            ("CU", keys[0]): (100.0, 100.0, "CU2602.SHFE"),
            ("CU", keys[1]): (102.0, 102.0, "CU2602.SHFE"),
            ("CU", keys[2]): (c2_base, c2_base, "CU2603.SHFE"),
            ("CU", keys[3]): (c2_base * 1.02, c2_base * 1.02, "CU2603.SHFE"),
            ("CU", keys[4]): (c2_base * 1.0404, c2_base * 1.0404, "CU2603.SHFE"),
            # AL: C1 -> C2 -> C1 roundtrip across keys[0..2] (tests multi-roll with prediction_window=2)
            ("AL", keys[0]): (300.0, 300.0, "AL2602.SHFE"),
            ("AL", keys[1]): (350.0, 350.0, "AL2603.SHFE"),
            ("AL", keys[2]): (306.0, 306.0, "AL2602.SHFE"),
            ("AL", keys[3]): (312.12, 312.12, "AL2602.SHFE"),
            ("AL", keys[4]): (318.3624, 318.3624, "AL2602.SHFE"),
        }

    idx = pd.to_datetime(keys) if frequency == "1d" else pd.DatetimeIndex(keys)
    results_db = str(tmp_path / "results.duckdb")

    comp_neg = CompositeFactorBase(
        conn, "comp_neg", ["alpha"], SynthesisConfig(prediction_window=1),
        "2026-01-05", "2026-01-12", stock_pool=["CU", "AL"], auto_synthesize=False,
        results_database_path=results_db, data_bindings={},
        slot=_synthetic_futures_roll_slot(base_slot, _build_bars(-20.0), frequency=frequency),
        frequency=frequency,
    )
    comp_pos = CompositeFactorBase(
        conn, "comp_pos", ["alpha"], SynthesisConfig(prediction_window=1),
        "2026-01-05", "2026-01-12", stock_pool=["CU", "AL"], auto_synthesize=False,
        results_database_path=results_db, data_bindings={},
        slot=_synthetic_futures_roll_slot(base_slot, _build_bars(+50.0), frequency=frequency),
        frequency=frequency,
    )

    ret_neg = comp_neg._get_target_returns().reindex(idx[:4])
    avail_neg = comp_neg._target_available_at.reindex(idx[:4])
    ret_pos = comp_pos._get_target_returns().reindex(idx[:4])
    avail_pos = comp_pos._target_available_at.reindex(idx[:4])

    # Roll across key[1] -> key[2] for CU and keys[0] -> keys[1] -> keys[2] for AL must be NaN / NaT.
    assert pd.isna(ret_neg.loc[idx[1], "CU"]) and pd.isna(avail_neg.loc[idx[1], "CU"])
    assert pd.isna(ret_pos.loc[idx[1], "CU"]) and pd.isna(avail_pos.loc[idx[1], "CU"])
    assert pd.isna(ret_neg.loc[idx[0], "AL"]) and pd.isna(avail_neg.loc[idx[0], "AL"])
    assert pd.isna(ret_neg.loc[idx[1], "AL"]) and pd.isna(avail_neg.loc[idx[1], "AL"])
    assert ret_neg.loc[idx[0], "CU"] == pytest.approx(0.02, abs=1e-12)
    assert ret_pos.loc[idx[0], "CU"] == pytest.approx(0.02, abs=1e-12)
    assert ret_neg.loc[idx[2], "CU"] == pytest.approx(0.02, abs=1e-12)
    assert ret_pos.loc[idx[2], "CU"] == pytest.approx(0.02, abs=1e-12)
    assert ret_neg.loc[idx[2], "AL"] == pytest.approx(0.02, abs=1e-12)
    assert pd.notna(avail_neg.loc[idx[0], "CU"]) and pd.notna(avail_neg.loc[idx[2], "CU"])
    assert "concrete_instrument_id" not in ret_neg.attrs

    if frequency == "1d":
        # 2-day horizon across C1 -> C2 -> C1 roundtrip (keys[0] -> keys[2]) must also be excluded.
        comp_2d = CompositeFactorBase(
            conn, "comp_2d", ["alpha"], SynthesisConfig(prediction_window=2),
            "2026-01-05", "2026-01-12", stock_pool=["CU", "AL"], auto_synthesize=False,
            results_database_path=results_db, data_bindings={},
            slot=_synthetic_futures_roll_slot(base_slot, _build_bars(-20.0), frequency="1d"),
            frequency="1d",
        )
        ret_2d = comp_2d._get_target_returns()
        avail_2d = comp_2d._target_available_at
        assert pd.isna(ret_2d.loc[idx[0], "AL"]) and pd.isna(avail_2d.loc[idx[0], "AL"])
        assert pd.isna(ret_2d.loc[idx[0], "CU"]) and pd.isna(avail_2d.loc[idx[0], "CU"])
        assert pd.isna(ret_2d.loc[idx[1], "CU"]) and pd.isna(avail_2d.loc[idx[1], "CU"])
        assert ret_2d.loc[idx[2], "CU"] == pytest.approx(0.0404, abs=1e-12)
        assert ret_2d.loc[idx[2], "AL"] == pytest.approx(0.0404, abs=1e-12)


def test_futures_legacy_intraday_roll_before_close_and_fail_closed_endpoints():
    from calendar_test_support import seed_calendar

    d_prev = pd.Timestamp("2026-01-02")
    d0 = pd.Timestamp("2026-01-05")
    d1 = pd.Timestamp("2026-01-06")
    with duckdb.connect(config={"threads": 1}) as conn:
        seed_calendar(conn, "2026-01-02", "2026-01-07")
        conn.execute(
            "CREATE TABLE prices (date TIMESTAMP, stock_code VARCHAR, open DOUBLE, close DOUBLE, concrete_instrument_id VARCHAR)"
        )
        conn.executemany(
            "INSERT INTO prices VALUES (?, ?, ?, ?, ?)",
            [
                # CU: pre-close roll on Jan 05 (09:30 C1 -> 15:00 C2), then same C2 on Jan 06.
                ("2026-01-02 15:00:00", "CU", 100.0, 100.0, "C1"),
                ("2026-01-05 09:30:00", "CU", 100.0, 100.0, "C1"),
                ("2026-01-05 15:00:00", "CU", 80.0, 80.0, "C2"),
                ("2026-01-06 15:00:00", "CU", 82.0, 82.0, "C2"),
                # RT: intraday roundtrip C2 -> C1 -> C2 on Jan 05 (Jan 02->05 crosses 09:30 C1; Jan 05->06 is pure C2).
                ("2026-01-02 15:00:00", "RT", 100.0, 100.0, "C2"),
                ("2026-01-05 09:30:00", "RT", 90.0, 90.0, "C1"),
                ("2026-01-05 15:00:00", "RT", 80.0, 80.0, "C2"),
                ("2026-01-06 15:00:00", "RT", 82.0, 82.0, "C2"),
                # NULL_LAST: last row on Jan 05 has NULL concrete_instrument_id -> fail-closed on [entry, exit].
                ("2026-01-02 15:00:00", "NL", 98.0, 98.0, "C1"),
                ("2026-01-05 09:30:00", "NL", 100.0, 100.0, "C1"),
                ("2026-01-05 15:00:00", "NL", 80.0, 80.0, None),
                ("2026-01-06 15:00:00", "NL", 82.0, 82.0, "C1"),
                # TIE_TS: two distinct contracts at the exact same close timestamp -> fail-closed on [entry, exit].
                ("2026-01-02 15:00:00", "TT", 98.0, 98.0, "C1"),
                ("2026-01-05 15:00:00", "TT", 100.0, 100.0, "C1"),
                ("2026-01-05 15:00:00", "TT", 80.0, 80.0, "C2"),
                ("2026-01-06 15:00:00", "TT", 82.0, 82.0, "C2"),
            ],
        )
        stocks = ["CU", "RT", "NL", "TT"]
        idx = pd.MultiIndex.from_product([[d_prev, d0], stocks], names=["date", "stock_code"])
        factor_df = pd.DataFrame({"alpha": np.ones(len(idx))}, index=idx)

        fixed = calculate_forward_returns(factor_df, conn, "prices", "prices", period=1, pit_enabled=False)
        assert list(fixed.index) == [(d0, "CU"), (d0, "RT")]
        np.testing.assert_allclose(fixed.to_numpy(), [0.025, 0.025], rtol=0, atol=1e-12)

        close_wide = get_complete_price_data(conn, "prices", stocks, "2026-01-02", "2026-01-06", pit_enabled=False)
        sched_close = calculate_scheduled_price_returns(
            factor_df, close_wide, [(d_prev, d0), (d0, d1), (d_prev, d1)],
        )
        assert list(sched_close.index) == [(d0, "CU"), (d0, "RT")]
        np.testing.assert_allclose(sched_close.to_numpy(), [0.025, 0.025], rtol=0, atol=1e-12)

        # Open mode selects 09:30 C1 on Jan 05; roll occurs afterwards at 15:00, so Jan 05->06 must be excluded.
        open_wide = get_open_price_data(
            conn, "prices", ["CU"], "2026-01-05", "2026-01-06", pit_enabled=False, for_label=True,
        )
        cu_d0_df = pd.DataFrame(
            {"alpha": [1.0]},
            index=pd.MultiIndex.from_tuples([(d0, "CU")], names=["date", "stock_code"]),
        )
        assert calculate_scheduled_price_returns(cu_d0_df, open_wide, [(d0, d1)]).empty


def test_futures_legacy_missing_contract_prefix_invariance_and_null_placeholder():
    from calendar_test_support import seed_calendar

    d0, d1, d2 = pd.to_datetime(["2026-01-05", "2026-01-06", "2026-01-07"])
    with duckdb.connect(config={"threads": 1}) as conn:
        seed_calendar(conn, "2026-01-05", "2026-01-09")
        conn.execute(
            "CREATE TABLE prices (date TIMESTAMP, stock_code VARCHAR, open DOUBLE, close DOUBLE, concrete_instrument_id VARCHAR)"
        )
        conn.executemany(
            "INSERT INTO prices VALUES (?, ?, ?, ?, ?)",
            [
                # CU: observed prices on Jan 05/06 with missing contract IDs must fail-closed regardless of Jan 07.
                ("2026-01-05 15:00:00", "CU", 100.0, 100.0, None),
                ("2026-01-06 15:00:00", "CU", 80.0, 80.0, None),
                ("2026-01-07 15:00:00", "CU", 82.0, 82.0, "C2"),
                # AL: unique valid close + unselected all-NULL placeholder at the exact same timestamp -> keep +0.02.
                ("2026-01-05 15:00:00", "AL", 100.0, 100.0, "A1"),
                ("2026-01-05 15:00:00", "AL", None, None, None),
                ("2026-01-06 15:00:00", "AL", 102.0, 102.0, "A1"),
                # RB: same-timestamp observed price with missing contract ID alongside valid contract -> fail-closed.
                ("2026-01-05 15:00:00", "RB", 100.0, 100.0, "R1"),
                ("2026-01-05 15:00:00", "RB", 99.0, 99.0, None),
                ("2026-01-06 15:00:00", "RB", 102.0, 102.0, "R1"),
            ],
        )
        stocks = ["CU", "AL", "RB"]
        factor_df = pd.DataFrame(
            {"alpha": [1.0, 1.0, 1.0]},
            index=pd.MultiIndex.from_product([[d0], stocks], names=["date", "stock_code"]),
        )

        def _scheduled_close(end_dt):
            px = get_complete_price_data(conn, "prices", stocks, d0, end_dt, pit_enabled=False)
            return calculate_scheduled_price_returns(factor_df, px, [(d0, d1)])

        def _scheduled_open(end_dt):
            px = get_open_price_data(conn, "prices", stocks, d0, end_dt, pit_enabled=False, for_label=True)
            return calculate_scheduled_price_returns(factor_df, px, [(d0, d1)])

        short_close, long_close = _scheduled_close(d1), _scheduled_close(d2)
        short_open, long_open = _scheduled_open(d1), _scheduled_open(d2)
        fixed_close = calculate_forward_returns(factor_df, conn, "prices", "prices", period=1, pit_enabled=False)

        conn.execute("UPDATE prices SET concrete_instrument_id = NULL WHERE date >= '2026-01-07'")
        tampered_close = _scheduled_close(d2)
        tampered_open = _scheduled_open(d2)

        for res in (short_close, long_close, tampered_close, fixed_close):
            assert list(res.index) == [(d0, "AL")]
            assert res.loc[(d0, "AL")] == pytest.approx(0.02, abs=1e-12)
        for res in (short_open, long_open, tampered_open):
            assert (d0, "CU") not in res.index
            assert (d0, "RB") not in res.index
            assert res.loc[(d0, "AL")] == pytest.approx(0.02, abs=1e-12)
