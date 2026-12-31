"""Stage 5 input parity and market-independent synthesis on synthetic data."""

from dataclasses import replace
from contextlib import contextmanager
import json
import logging
import os
import subprocess
from collections.abc import Mapping
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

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
    neutralize_market_features,
)
from factor_synthesis.core.feature_preprocessor import restore_pandas_attrs, strip_pandas_attrs
from factor_synthesis.core.pool_manager import INDUSTRY_FEATURE, MARKET_CAP_FEATURE
from factor_synthesis.factor_reader import FactorReader, PreloadedFactorPanelCache
from factor_synthesis.pipeline.lasso_method import run_lasso_synthesis
from factor_synthesis.pipeline.lightgbm_method import run_lightgbm_synthesis
from factor_synthesis.pipeline.weighted_sum_method import run_weighted_sum_synthesis
from slots import build_slot_from_config
from slots.jq_ashare_local import build_jq_ashare_local
from utils.market_db.guards import require_single_market_db
from utils.market_db.identity import bind_market_db_fingerprint, slot_market_db_identity
from utils.market_factor import MarketFactorValueStore, build_identity_record, compute_factor_identity_hash
from utils.slots import MarketSlot, ProviderConfig, load_slot_config
from utils.time_axis import Frequency


START, END = "2026-01-05", "2026-01-30"
FACTORS = ["alpha", "beta"]
STOCKS = [f"{i:06d}.XSHE" for i in range(1, 13)]
LOG = logging.getLogger(__name__)
NO_CACHE = {"data_bindings": {}, "cache_settings": {"use_parquet_cache": False}}
EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "declarative_crypto"


def _save_panel(store, slot, frequency, panel, *, end=END):
    freq = Frequency.parse(frequency)
    grid = slot.calendar.bar_grid(freq, START, end)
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


def _inputs(slot, frequency, instruments, *, end=END):
    grid = slot.calendar.bar_grid(frequency, START, end)
    dates = pd.to_datetime(grid.session_id) if frequency == "1d" else grid.timestamp_utc
    index = pd.MultiIndex.from_product([dates, instruments], names=["date", "stock_code"])
    rng = np.random.default_rng(2026)
    return pd.DataFrame(rng.normal(size=(len(index), 2)), index=index, columns=FACTORS)


@contextmanager
def _ashare_inputs(*, end=END):
    with duckdb.connect(config={"threads": 1}) as conn:
        declare_market_db(conn, 'cn_equity')
        slot = build_jq_ashare_local(conn, start=START, end=end)
        panel = _inputs(slot, "1d", STOCKS, end=end)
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
def ashare():
    with _ashare_inputs() as data:
        yield data


@pytest.fixture
def pit_ashare(request):
    from calendar_test_support import seed_calendar

    # Pool snapshots are cached by connection and can outlive a test's rollback.
    with _ashare_inputs() as data:
        conn, _, _, _ = data
        seed_calendar(conn, START, "2026-02-01")
        conn.execute("ALTER TABLE price_data_daily ADD COLUMN paused INTEGER DEFAULT 0")
        if getattr(request, "param", "DATE") == "VARCHAR":
            conn.execute("ALTER TABLE factor_data ALTER COLUMN date TYPE VARCHAR")
            conn.execute("ALTER TABLE factor_data ADD COLUMN is_st VARCHAR DEFAULT 'false'")
            conn.execute("ALTER TABLE factor_data ADD COLUMN is_new_stock VARCHAR DEFAULT 'false'")
        else:
            conn.execute("ALTER TABLE factor_data ADD COLUMN is_st INTEGER DEFAULT 0")
            conn.execute("ALTER TABLE factor_data ADD COLUMN is_new_stock BOOLEAN DEFAULT false")
        yield data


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


def _legacy_neutralize_market_features(
    frame: pd.DataFrame, config: Mapping[str, Any], *, slot: MarketSlot | None,
    price_conn=None, frequency: str = "1d", start_date: str, end_date: str,
    lag_exposures: bool = True,
) -> pd.DataFrame:
    """Residualize each cross-section using exposures available at that clock."""
    from factor_synthesis.core.pool_manager import INDUSTRY_FEATURE, MARKET_CAP_FEATURE, aligned_aux_feature, legacy_aux_slot

    require_single_market_db(frame, slot_market_db_identity(slot))
    missing_policy = config.get("on_missing_aux", "skip")
    if missing_policy not in {"skip", "error"}:
        raise ValueError("neutralization.on_missing_aux must be 'skip' or 'error'")
    features = [
        key for key, option in ((MARKET_CAP_FEATURE, "market_cap"), (INDUSTRY_FEATURE, "industry"))
        if config.get(option, True)
    ]
    columns = frame.columns.difference(config.get("skip_factors") or [])
    if not features or not len(columns):
        return frame
    if slot is None and price_conn is not None:
        slot = legacy_aux_slot(price_conn)
    instruments = frame.index.get_level_values("stock_code").unique().tolist()
    exposures = {}
    for key in features:
        values = (aligned_aux_feature(slot, key, instruments, start_date, end_date,
                                      frequency=frequency, shift=1 if lag_exposures else 0)
                  if slot is not None else pd.Series(dtype=float))
        if values.empty:
            if missing_policy == "error":
                raise ValueError(f"MarketSlot does not supply neutralization feature {key!r}")
        else:
            exposures[key] = values
    if not exposures:
        return frame

    orig_attrs = getattr(frame, "attrs", None)
    plain = strip_pandas_attrs(frame)
    result = plain.copy()
    aligned = pd.DataFrame(exposures).reindex(plain.index)
    if MARKET_CAP_FEATURE in aligned:
        aligned[MARKET_CAP_FEATURE] = aligned[MARKET_CAP_FEATURE].where(
            np.isfinite(aligned[MARKET_CAP_FEATURE])
        )
    for _, group in aligned.groupby(level="date", sort=False):
        if missing_policy == "skip":
            group = group.dropna(axis=1, how="all")
        group = group.dropna()
        if group.empty or group.shape[1] == 0 or len(group) < 5:
            continue
        predictors = [np.ones(len(group))]
        if MARKET_CAP_FEATURE in group:
            predictors.append(group[MARKET_CAP_FEATURE].to_numpy(dtype=float))
        if INDUSTRY_FEATURE in group:
            predictors.append(pd.get_dummies(group[INDUSTRY_FEATURE], drop_first=True, dtype=float).to_numpy())
        design = np.column_stack(predictors)
        for column in columns:
            target = plain.loc[group.index, column]
            valid = np.isfinite(target.to_numpy())
            if valid.sum() < max(5, design.shape[1] + 1):
                continue
            x, y = design[valid], target.to_numpy()[valid]
            coefficients, _, _, _ = np.linalg.lstsq(x, y, rcond=None)
            result.loc[target.index[valid], column] = y - x @ coefficients
    return restore_pandas_attrs(result, orig_attrs)


def _neutralization_panel(days=40, stocks=300, factors=5):
    rng = np.random.default_rng(2836)
    index = pd.MultiIndex.from_product(
        [pd.bdate_range("2020-01-01", periods=days), range(stocks)], names=["date", "stock_code"],
    )
    cap = rng.normal(22, 2, len(index))
    industry = rng.integers(0, 31, len(index)).astype(float)
    values = rng.normal(size=(len(index), factors)) + cap[:, None] * rng.normal(size=factors)
    values[rng.random(values.shape) < .05] = np.nan
    cap[rng.random(len(index)) < .05] = np.nan
    industry[rng.random(len(index)) < .05] = np.nan
    return pd.DataFrame(values, index=index), pd.DataFrame(
        {MARKET_CAP_FEATURE: cap, INDUSTRY_FEATURE: industry}, index=index,
    )


@pytest.fixture
def run_neutralization(monkeypatch):
    from factor_synthesis.core import pool_manager

    def run(panel, exposures, config, *, oracle=False, slot=None, **kwargs):
        monkeypatch.setattr(pool_manager, "aligned_aux_feature", lambda slot, key, *a, **kw: exposures[key])
        fn = _legacy_neutralize_market_features if oracle else neutralize_market_features
        dates = panel.index.get_level_values("date")
        options = config if oracle else {"min_group": None, "industry_missing": "drop", "min_stocks": 5, **config}
        return fn(panel, options, slot=slot or SimpleNamespace(), start_date=str(dates.min()), end_date=str(dates.max()), **kwargs)

    return run


@pytest.mark.parametrize("config", [
    pytest.param({}, id="both"),
    pytest.param({"industry": False}, id="cap-only"),
    pytest.param({"market_cap": False}, id="industry-only"),
])
def test_neutralization_matches_legacy_on_random_panel(run_neutralization, config):
    panel, exposures = _neutralization_panel()
    panel = panel.sample(frac=1, random_state=2836)
    panel.attrs["evidence"] = {"values": [7]}
    # One all-empty day per exposure exercises the per-date skip policy, even with both enabled.
    dates = exposures.index.get_level_values("date").unique()
    exposures.loc[dates[0], INDUSTRY_FEATURE] = np.nan
    exposures.loc[dates[1], MARKET_CAP_FEATURE] = np.nan
    exposures.loc[dates[2], :] = np.nan
    config = {**config, "skip_factors": [4]}
    expected = run_neutralization(panel, exposures, config, oracle=True)
    actual = run_neutralization(panel, exposures, config)
    pd.testing.assert_frame_equal(actual, expected, rtol=0, atol=1e-10)
    assert actual.attrs == panel.attrs
    assert actual.attrs["evidence"] is not panel.attrs["evidence"]
    assert actual.loc[dates[2]].equals(panel.loc[dates[2]])


@pytest.mark.parametrize("config", [{}, {"industry": False}])
def test_neutralization_near_constant_cap(run_neutralization, config):
    idx = pd.MultiIndex.from_product(
        [[pd.Timestamp("2020-01-02")], range(6)], names=["date", "stock_code"]
    )
    y = np.arange(6.0)
    panel = pd.DataFrame({"alpha": y}, index=idx)
    exposures = pd.DataFrame({
        MARKET_CAP_FEATURE: 22.0 + np.spacing(22.0) * y,
        INDUSTRY_FEATURE: list("AAABBB"),
    }, index=idx)
    expected = run_neutralization(panel, exposures, config, oracle=True)
    actual = run_neutralization(panel, exposures, config)
    pd.testing.assert_frame_equal(actual, expected, rtol=0, atol=1e-10)


@pytest.mark.parametrize("config", [{}, {"industry": False}])
def test_neutralization_cap_rank_uses_each_factors_sample(run_neutralization, config):
    idx = pd.MultiIndex.from_product(
        [[pd.Timestamp("2020-01-02")], range(12)], names=["date", "stock_code"]
    )
    y = np.arange(12.0)
    cap = 22.0 + np.where(y < 6, np.spacing(22.0), 1e-9) * y
    panel = pd.DataFrame({
        "partial": np.where(y < 6, y, np.nan),
        "complete": (cap - 22.0) / 1e-9,
    }, index=idx)
    exposures = pd.DataFrame({
        MARKET_CAP_FEATURE: cap,
        INDUSTRY_FEATURE: list("AAABBBAAABBB"),
    }, index=idx)
    expected = run_neutralization(panel, exposures, config, oracle=True)
    actual = run_neutralization(panel, exposures, config)
    pd.testing.assert_series_equal(actual["partial"], expected["partial"], rtol=0, atol=1e-10)
    np.testing.assert_allclose(actual["complete"], 0, rtol=0, atol=1e-12)


@pytest.mark.parametrize("case", [
    "four-exposed", "singleton", "constant-cap", "factorwise-degenerate-cap",
    "factor-threshold", "categorical-unused", "min-group", "unknown", "both-switches",
])
def test_neutralization_edge_cases_match_legacy_design(run_neutralization, case):
    index = pd.MultiIndex.from_product(
        [[pd.Timestamp("2020-01-02")], range(12)], names=["date", "stock_code"],
    )
    panel = pd.DataFrame({"alpha": (-1.0) ** np.arange(12) * np.arange(12), "beta": np.arange(12.0)**2}, index=index)
    exposures = pd.DataFrame(
        {MARKET_CAP_FEATURE: np.linspace(20, 24, 12), INDUSTRY_FEATURE: ["A"] * 6 + ["B"] * 6}, index=index,
    )
    config = {}
    if case == "four-exposed":
        exposures.iloc[4:, 0] = np.inf
    elif case == "singleton":
        exposures.iloc[0, 1] = "C"
    elif case in {"constant-cap", "factorwise-degenerate-cap"}:
        exposures[MARKET_CAP_FEATURE] = np.repeat([20.1, 23.4], 6)
        if case == "factorwise-degenerate-cap":
            exposures.iloc[0, 0] = 21.0
            panel.iloc[0, 0] = np.nan
    elif case == "factor-threshold":
        exposures[INDUSTRY_FEATURE] = np.repeat(list("ABCDEF"), 2)
        panel.iloc[6:, 0] = np.inf
    elif case == "categorical-unused":
        exposures[INDUSTRY_FEATURE] = pd.Categorical(exposures[INDUSTRY_FEATURE], categories=list("ABCDEF"))
        panel.iloc[7:, 0] = np.nan
    elif case == "min-group":
        # B still has five exposed rows even though one factor is missing for two of them.
        exposures[INDUSTRY_FEATURE] = ["A"] * 3 + ["B"] * 5 + ["C"] + [None] * 3
        panel.iloc[4:6, 0] = np.nan
        config["min_group"] = 5
    elif case == "unknown":
        exposures.iloc[:6, 1] = None
        config["industry_missing"] = "unknown"
    else:
        exposures[INDUSTRY_FEATURE] = ["A"] * 3 + ["B"] * 6 + ["C", None, None]
        config = {"min_group": 5, "industry_missing": "unknown"}

    oracle_exposures = exposures.copy()
    if "industry_missing" in config:
        oracle_exposures[INDUSTRY_FEATURE] = oracle_exposures[INDUSTRY_FEATURE].fillna("unknown")
    if "min_group" in config:
        oracle_exposures[INDUSTRY_FEATURE] = oracle_exposures[INDUSTRY_FEATURE].replace({"A": "other", "C": "other"})
    expected = run_neutralization(panel, oracle_exposures, {}, oracle=True)
    with np.errstate(divide="raise", invalid="raise"):
        actual = run_neutralization(panel, exposures, config)
    pd.testing.assert_frame_equal(actual, expected, rtol=0, atol=1e-10)
    if case == "four-exposed":
        pd.testing.assert_frame_equal(actual, panel, check_exact=True)
    elif case == "singleton":
        np.testing.assert_array_equal(actual.iloc[0], 0)
    elif case in {"factor-threshold", "categorical-unused"}:
        pd.testing.assert_series_equal(actual["alpha"], panel["alpha"], check_exact=True)
        assert not actual["beta"].equals(panel["beta"])
    elif case == "constant-cap":
        industry_means = panel.groupby(exposures[INDUSTRY_FEATURE]).transform("mean")
        np.testing.assert_allclose(actual, panel - industry_means, rtol=0, atol=1e-12)


@pytest.mark.parametrize("minimum,gate", [
    (100, "pool"), (100, "exposures"), (100, "factor"), (100, "empty-pool"), (100, "at-threshold"),
    (5, "pool"), (5, "at-threshold"),
])
def test_neutralization_min_stocks_boundary(run_neutralization, caplog, minimum, gate):
    panel, exposures = _neutralization_panel(days=1, stocks=minimum, factors=2)
    panel[:] = np.arange(float(minimum))[:, None] + np.array([10.0, 20.0])
    exposures[MARKET_CAP_FEATURE] = panel[0]
    mask = np.ones(len(panel), dtype=bool)
    if gate == "pool":
        mask[-1] = False
    elif gate == "exposures":
        exposures.iloc[-1, 0] = np.nan
    elif gate == "factor":
        panel.iloc[-1, 0] = np.nan
    elif gate == "empty-pool":
        mask[:] = False

    config = {"industry": False, "min_stocks": minimum}
    actual = run_neutralization(panel, exposures, config, sample_mask=mask)
    expected = panel.copy()
    if gate == "at-threshold":
        expected[:] = 0.0
    elif gate == "factor":
        expected[1] = 0.0
    expected.iloc[~mask] = np.nan
    pd.testing.assert_frame_equal(actual, expected, check_exact=True)
    if gate == "at-threshold":
        assert not caplog.records
    else:
        (warning,) = caplog.records
        assert f"min_stocks={minimum}" in warning.message
        assert f"skipped days={int(gate != 'factor')}/1" in warning.message
        assert "first skipped=2020-01-01" in warning.message
        assert "last skipped=2020-01-01" in warning.message
        sample_size = {"factor": minimum, "empty-pool": 0}.get(gate, minimum - 1)
        assert f"daily sample size min={sample_size}, median={sample_size}" in warning.message
        assert ("skipped date × factor pairs=1" in warning.message) == (gate == "factor")


@pytest.mark.parametrize("freq,expected", [("1d", "2/2"), ("5min", "1/1")])
def test_skip_warning_days(run_neutralization, caplog, freq, expected):
    ticks = pd.to_datetime(["2026-01-06", "2026-01-07"])
    if freq == "5min":
        ticks = pd.to_datetime(["2026-01-06 01:35", "2026-01-06 01:40"], utc=True)
    idx = pd.MultiIndex.from_product([ticks, range(100)], names=["date", "stock_code"])
    panel = pd.DataFrame({"a": np.arange(200.)}, index=idx)
    aux = pd.DataFrame({MARKET_CAP_FEATURE: np.arange(200.)}, index=idx)
    mask = np.ones(200, dtype=bool)
    if freq == "1d":
        mask[-1] = False
        aux = aux.iloc[:0]
    else:
        mask[:] = False
    cfg = {"industry": False, "min_stocks": 100, "on_missing_aux": "skip"}
    out = run_neutralization(panel, aux, cfg, frequency=freq, sample_mask=mask)
    pd.testing.assert_frame_equal(out, panel.where(mask[:, None]), check_exact=True)
    (warning,) = caplog.records
    assert f"skipped days={expected}" in warning.message


@pytest.mark.parametrize("policy", ["skip", "error"])
def test_neutralization_empty_exposures_prefix(run_neutralization, caplog, policy):
    panel, aux = _neutralization_panel(days=3, stocks=100, factors=1)
    panel[0] = np.arange(300.0)
    aux = aux.iloc[200:].assign(**{MARKET_CAP_FEATURE: panel[0]})
    mask = np.ones(len(panel), dtype=bool)
    mask[199] = False
    config = {"industry": False, "min_stocks": 100, "on_missing_aux": policy}
    if policy == "error":
        with pytest.raises(ValueError, match="does not supply neutralization feature"):
            run_neutralization(panel.iloc[:200], aux.iloc[:0], config, sample_mask=mask[:200])
        assert not caplog.records
        return

    prefix = run_neutralization(panel.iloc[:200], aux.iloc[:0], config, sample_mask=mask[:200])
    (short_warning,) = caplog.records
    caplog.clear()
    full = run_neutralization(panel, aux, config, sample_mask=mask)
    pd.testing.assert_frame_equal(prefix, full.iloc[:200], check_exact=True)
    pd.testing.assert_frame_equal(prefix, panel.iloc[:200].where(mask[:200, None]), check_exact=True)
    np.testing.assert_array_equal(full.iloc[200:, 0], 0.0)
    (long_warning,) = caplog.records
    for warning, days in ((short_warning, 2), (long_warning, 3)):
        assert f"skipped days=2/{days}" in warning.message
        assert "first skipped=2020-01-01" in warning.message
        assert "last skipped=2020-01-02" in warning.message


def test_neutralization_warning_uses_declared_overnight_sessions(run_neutralization, caplog):
    from utils.session_calendar import SessionCalendar

    calendar = SessionCalendar("overnight", "2026-01-06", "2026-01-07", custom_sessions={
        "timezone": "UTC", "weekdays": list(range(7)),
        "segments": [{"open": "23:55", "close": "00:10", "open_day_offset": -1}],
    })
    slot = SimpleNamespace(calendar=calendar, bar_feed=SimpleNamespace())
    grid = calendar.bar_grid("5min").iloc[:4]
    idx = pd.MultiIndex.from_product([grid.timestamp_utc, range(100)], names=["date", "stock_code"])
    cap = np.arange(400.0)
    panel = pd.DataFrame({"alpha": cap + 7, "beta": cap * 2}, index=idx)
    aux = pd.DataFrame({MARKET_CAP_FEATURE: cap}, index=idx)
    panel.loc[(grid.timestamp_utc.iloc[:2].tolist(), 99), "alpha"] = np.nan
    mask = np.arange(len(panel)) < 200
    config = {"industry": False, "min_stocks": 100}
    actual = run_neutralization(panel, aux, config, frequency="5min", slot=slot, sample_mask=mask)
    expected = panel.copy()
    expected.iloc[~mask] = np.nan
    expected.iloc[:200, 1] = 0.0
    pd.testing.assert_frame_equal(actual, expected, check_exact=True)
    (warning,) = caplog.records
    assert "skipped days=1/2" in warning.message
    assert "first skipped=2026-01-06" in warning.message
    assert "last skipped=2026-01-07" in warning.message
    assert "skipped bars=2/4" in warning.message
    assert "skipped date × factor pairs=1" in warning.message


@pytest.mark.parametrize("minimum", [0, True, 2.5, None, "5"])
def test_neutralization_min_stocks_rejects_invalid_values(run_neutralization, minimum):
    panel, exposures = _neutralization_panel(days=1, stocks=5, factors=1)
    with pytest.raises(ValueError, match=r"neutralization\.min_stocks"):
        run_neutralization(panel, exposures, {"min_stocks": minimum})


@pytest.mark.parametrize("future", ["truncate", "perturb"])
def test_neutralization_historical_prefix_invariance(run_neutralization, caplog, future):
    panel, exposures = _neutralization_panel(days=4, stocks=30, factors=2)
    dates = panel.index.get_level_values("date")
    prefix = dates < pd.Timestamp("2020-01-03")
    panel = panel.fillna(0.0)
    exposures[MARKET_CAP_FEATURE] = exposures[MARKET_CAP_FEATURE].fillna(22.0)
    exposures.iloc[:10, 0] = np.nan
    config = {"min_stocks": 25, "min_group": 3, "industry_missing": "unknown"}
    expected = run_neutralization(panel, exposures, config).loc[prefix]
    assert "skipped days=1/4" in caplog.text
    caplog.clear()
    if future == "truncate":
        panel, exposures = panel.loc[prefix], exposures.loc[prefix]
    else:
        panel.loc[~prefix] = panel.loc[~prefix] * 100 + 7
        exposures.loc[~prefix, MARKET_CAP_FEATURE] *= -12
        exposures.loc[~prefix, INDUSTRY_FEATURE] = 99
    actual = run_neutralization(panel, exposures, config).loc[expected.index]
    pd.testing.assert_frame_equal(actual, expected, check_exact=True)
    (warning,) = caplog.records
    assert f"skipped days=1/{len(panel.index.unique(level='date'))}" in warning.message
    assert "first skipped=2020-01-01" in warning.message
    assert "last skipped=2020-01-01" in warning.message


def test_pit_neutralization_mask_excludes_outliers_and_reentry_matches_ols(run_neutralization):
    panel, exposures = _neutralization_panel(days=7, stocks=30, factors=2)
    days = panel.index.get_level_values("date")
    dates = days.unique()
    codes = panel.index.get_level_values("stock_code")
    x = codes[-1]
    out_of_pool = (codes == x) & days.isin(dates[3:6])
    panel.loc[out_of_pool] = 1e6
    exposures.loc[out_of_pool, MARKET_CAP_FEATURE] = 1e6
    exposures[INDUSTRY_FEATURE] = "industry"
    eligible = ~out_of_pool
    expected = run_neutralization(panel.loc[eligible], exposures, {}, oracle=True)
    actual = run_neutralization(panel, exposures, {}, sample_mask=eligible)
    assert actual.loc[out_of_pool].isna().all().all()
    np.testing.assert_allclose(actual.loc[eligible], expected, rtol=0, atol=1e-10, equal_nan=True)
    pd.testing.assert_series_equal(actual.loc[(dates[-1], x)], expected.loc[(dates[-1], x)], atol=1e-10)

    cutoff = days <= dates[2]
    rng = np.random.default_rng(2838)
    for _ in range(20):
        mask = eligible & (rng.random(len(panel)) > 0.1)
        short = run_neutralization(panel.loc[cutoff], exposures, {}, sample_mask=mask[cutoff])
        mutated = panel.copy()
        mutated.loc[~cutoff] = panel.loc[~cutoff] * 100 + 7
        changed_exposures = exposures.copy()
        changed_exposures.loc[~cutoff, MARKET_CAP_FEATURE] *= -100
        changed_exposures.loc[~cutoff, INDUSTRY_FEATURE] = "801999"
        long = run_neutralization(mutated, changed_exposures, {}, sample_mask=mask)
        pd.testing.assert_frame_equal(short, long.loc[cutoff], check_exact=True)


@pytest.mark.parametrize("dynamic", [False, True], ids=["all-a", "weekly-pool"])
def test_pit_neutralization_loader_prefix_and_tradeability(tmp_path, pit_ashare, dynamic):
    from factor_synthesis.orchestration.rolling_runner import _backfill_weighted_sum_ts, _load_filtered_factor_panel

    conn, slot, panel, _ = pit_ashare
    x = STOCKS[-1]
    if dynamic:
        panel = panel.copy()
        panel.loc[(slice(None), x), "alpha"] = 1e6
    store = MarketFactorValueStore(tmp_path / "store")
    _save_panel(store, slot, "1d", panel)
    cfg = {
        **NO_CACHE, "missing_data_strategy": "ffill",
        "stock_pool": {
            "use_dynamic_pools": dynamic, "rebalance_schedule": "weekly",
            "filters": [{"field": "is_st", "operator": "==", "value": 0}],
        },
    }

    def load(names, start, end, **kwargs):
        return load_factor_data(
            None, "factor_values", names, start, end, config=cfg, slot=slot,
            factor_values_store=store, **kwargs,
        )

    synth = SimpleNamespace(config=cfg, logger=LOG, load_factor_data=load)
    method_cfg = {
        "neutralization": {"enabled": True, "industry": False, "min_stocks": 5},
        "preprocess": {"ALL": "time_series_zscore", "max_staleness": "unbounded"},
    }

    def load_main(end):
        return _load_filtered_factor_panel(
            synth, method="weighted_sum", synthesis_config=method_cfg, all_factor_names=FACTORS,
            start_date=START, end_date=end, data_start_date=START, ws_ts_window=None,
            active_slot=slot, pool_state={"stocks": None},
        )

    conn.execute("BEGIN")
    try:
        conn.execute("UPDATE factor_data SET is_st = 1 WHERE stock_code = ? AND date = '2026-01-07'", [x])
        conn.execute("UPDATE price_data_daily SET paused = 1 WHERE stock_code = ? AND date = '2026-01-16'", [x])
        short = load_main("2026-01-12")
        long = load_main("2026-01-21")
        backfilled = _backfill_weighted_sum_ts(
            synth, long.loc[pd.Timestamp("2026-01-20"):],
            synthesis_config=method_cfg, all_factor_names=FACTORS, all_pool_stocks={"unused"},
            active_slot=slot, start_date="2026-01-20", end_date="2026-01-21",
            data_start_date="2026-01-19", ws_ts_window=3,
            market_factor_inputs=None, panel_date_alignment=None,
        )
    finally:
        conn.execute("ROLLBACK")
    assert not short.empty
    pd.testing.assert_frame_equal(long, backfilled, check_exact=True)
    pd.testing.assert_frame_equal(short, long.loc[:pd.Timestamp("2026-01-12")], check_exact=True)
    assert (pd.Timestamp("2026-01-07"), x) not in long.index
    assert (pd.Timestamp("2026-01-16"), x) not in long.index
    assert (pd.Timestamp("2026-01-19"), x) not in long.index  # The paused signal cannot be carried forward.
    assert (pd.Timestamp("2026-01-20"), x) in long.index
    if dynamic:
        assert x not in short.index.get_level_values("stock_code")
    else:
        assert (pd.Timestamp("2026-01-09"), x) in long.index


def test_pit_neutralization_caches_track_industry_and_sample(tmp_path, pit_ashare, monkeypatch):
    from factor_synthesis.core import factor_ops
    from factor_synthesis.core.factor_data_loader import synthesis_neutralization_config

    conn, slot, panel, _ = pit_ashare
    store = MarketFactorValueStore(tmp_path / "store")
    _save_panel(store, slot, "1d", panel)
    memory = PreloadedFactorPanelCache()
    neutralize = factor_ops.neutralize_market_features
    calls = []

    def record(*args, **kwargs):
        calls.append(1)
        return neutralize(*args, **kwargs)

    monkeypatch.setattr(factor_ops, "neutralize_market_features", record)
    cfg = {
        **NO_CACHE, "cache_settings": {"cache_dir": str(tmp_path / "cache")},
        "stock_pool": {"use_dynamic_pools": True, "rebalance_schedule": "weekly"},
    }

    def load(config=cfg, *, min_stocks=5, **neutralization):
        if min_stocks is not None:
            neutralization["min_stocks"] = min_stocks
        return load_factor_data(
            None, "factor_values", FACTORS, START, "2026-01-09", config=config, slot=slot,
            factor_values_store=store, panel_cache=memory,
            neutralization_config={"enabled": True, **neutralization},
        )

    first = load()
    pd.testing.assert_frame_equal(first, load({**cfg, "unrelated": 123}))
    assert len(calls) == 1
    memory.clear()
    pd.testing.assert_frame_equal(first, load())
    assert len(calls) == 1
    conn.execute("BEGIN")
    try:
        conn.execute("UPDATE industry_membership SET sw_l1_code = 'new' WHERE stock_code = ?", [STOCKS[-1]])
        changed_industry = load()
        assert len(calls) == 2
        assert not first.equals(changed_industry)
        pool_without_x = {**cfg["stock_pool"], "filters": [
            {"field": "stock_code", "operator": "!=", "value": f"'{STOCKS[-1]}'"},
        ]}
        changed_sample = load({**cfg, "stock_pool": pool_without_x})
        assert STOCKS[-1] not in changed_sample.index.get_level_values("stock_code")
        assert len(calls) == 3
    finally:
        conn.execute("ROLLBACK")
    mad = load(winsorize_method="mad", mad_n=1.0)
    assert len(calls) == 4
    assert not first.equals(mad)
    memory.clear()
    warmed = load(winsorize_method="mad", mad_n=1.0)
    assert len(calls) == 4
    pd.testing.assert_frame_equal(mad, warmed, check_exact=True)
    pd.testing.assert_frame_equal(
        apply_feature_preprocessing(warmed, {"ALL": "zscore"}),
        apply_feature_preprocessing(mad, {"ALL": "raw_zscore"}),
        check_exact=True,
    )
    options = synthesis_neutralization_config({
        "method": "lasso", "neutralization": {"enabled": True},
        "preprocess": {"_winsorize_percentile": 0.04},
        "distribution_prefilter": {"enabled": True, "winsorize_percentile": 0.10},
    })
    quantile = load(**options)
    assert len(calls) == 5
    assert not quantile.equals(first)
    memory.clear()
    warmed = load(**options)
    assert len(calls) == 5
    pd.testing.assert_frame_equal(quantile, warmed, check_exact=True)
    assert factor_ops.residual_preprocess_config({}, warmed)["_winsorize_percentile"] == 0.10

    default_threshold = load(min_stocks=None)
    assert len(calls) == 6
    assert not default_threshold.equals(first)
    pd.testing.assert_frame_equal(default_threshold, load(min_stocks=np.int64(100)), check_exact=True)
    memory.clear()
    pd.testing.assert_frame_equal(default_threshold, load(min_stocks=100), check_exact=True)
    assert len(calls) == 6

    skipped = load(skip_factors=["beta"])
    assert skipped.attrs[factor_ops.WINSORIZED_BEFORE_NEUTRALIZATION_ATTR] == ["alpha"]
    memory.clear()
    warmed = load(skip_factors=["beta"])
    assert warmed.attrs == skipped.attrs
    assert len(calls) == 7
    config = {"ALL": "zscore", "beta": "none"}
    pd.testing.assert_series_equal(apply_feature_preprocessing(warmed, config).beta, skipped.beta, check_exact=True)


@pytest.mark.parametrize("method", ["quantile", "mad"])
def test_pit_winsorize_then_neutralize_pipeline(tmp_path, pit_ashare, method):
    from factor_synthesis.core.feature_preprocessor import SIGNAL_CROSS_SECTION_ATTR, cross_sectional_zscore
    from factor_synthesis.pipeline.preprocessing import bind_synthesis_panel, preprocess_synthesis_features
    from factor_synthesis.vectorbt_adapter.backtest_runner import VectorBTBacktestRunner
    from factor_synthesis.vectorbt_adapter.equity_runner.vectorized_scoring import preprocess_signal_sample
    from utils.strategy_kernel import linear_signal, standardize_composite_scores

    conn, slot, raw, sources = pit_ashare
    raw = raw.copy()
    raw.loc[START, "alpha"] = [1, 2, 3, 4, 5, 1, 3, 5, 7, 9, 100, 0]
    signal = pd.Timestamp(START)
    trade = pd.Timestamp("2026-01-06")
    cutoff = "2026-01-09"
    key = (signal, STOCKS[-1])
    next_day_pause = (trade, STOCKS[-2])
    neutralization = {"enabled": True, "min_stocks": 5}
    if method == "mad":
        neutralization.update(winsorize_method="mad", mad_n=2.0)
    prep_cfg = {"alpha": "zscore"}
    if method == "quantile":
        prep_cfg["_winsorize_percentile"] = 0.08
    synth, captured = _synthetic_orchestrator(tmp_path)
    method_cfg = {"factor_group": "all", "weights": {"alpha": 1}, "preprocess": prep_cfg}

    def save(name, panel):
        store = MarketFactorValueStore(tmp_path / name)
        _save_panel(store, slot, "1d", panel)
        return store

    def run(store, end=END, config=neutralization):
        panel, _ = bind_synthesis_panel(
            synth, None,
            {**method_cfg, "neutralization": config, "factor_names": FACTORS, "start_date": START, "end_date": end},
            {"slot": slot, "factor_values_store": store},
        )
        result = apply_feature_preprocessing(panel, prep_cfg)
        training_input = preprocess_synthesis_features(synth, strip_pandas_attrs(panel), prep_cfg, history=panel)
        pd.testing.assert_frame_equal(training_input, result, check_exact=True)
        run_weighted_sum_synthesis(synth, "ordered", method_cfg, panel, slot=slot)
        bundle = json.loads((tmp_path / "weighted_sum_bundle_ordered.json").read_text())
        model = bundle["index"]["models"][0]
        context = panel.attrs.get(SIGNAL_CROSS_SECTION_ATTR)
        sample = context.at(trade) if context else None
        raw_day = panel.loc[trade, ["alpha"]]
        replayed, _ = linear_signal(raw_day, model, signal_sample=sample)
        np.testing.assert_allclose(replayed, result.loc[trade, "alpha"], rtol=0, atol=1e-12)
        if sample is not None:
            batch = preprocess_signal_sample(sample, raw_day, model["standardization_method"], default_method="zscore")
            np.testing.assert_allclose(batch.alpha, replayed, rtol=0, atol=1e-12)
            runner = VectorBTBacktestRunner({}, pit_replay_panel=panel)
            try:
                runner._get_model_for_date = lambda _: model
                score, _, _ = runner._compute_synthesis_score(START, STOCKS)
                pd.testing.assert_series_equal(score, replayed, check_exact=True)
                runner._get_model_for_date = lambda _: {**model, "feature_names": ["alpha"]}
                runner._load_lgb_booster_for_date = lambda _: SimpleNamespace(predict=lambda x: x[:, 0])
                score, processed, _ = runner._compute_lgb_prediction(START, STOCKS, return_raw_factors=True)
                pd.testing.assert_series_equal(processed.alpha, batch.alpha, check_exact=True)
                np.testing.assert_allclose(score, replayed, rtol=0, atol=1e-12)
                full_batch = preprocess_signal_sample(
                    sample, sample[["alpha"]], model["standardization_method"], default_method="zscore",
                )
                expected_post = standardize_composite_scores(full_batch.alpha).loc[raw_day.index]
                runner._get_model_for_date = lambda _: {
                    **model, "feature_names": ["alpha"], "postprocess_cs_standardize": True,
                }
                score, _, _ = runner._compute_lgb_prediction(START, STOCKS)
                np.testing.assert_allclose(score, expected_post, rtol=0, atol=1e-12)
                run_weighted_sum_synthesis(
                    synth, "postprocess", {**method_cfg, "postprocess_cs_standardize": True}, panel, slot=slot,
                )
                np.testing.assert_allclose(captured["composite_postprocess"].loc[trade], expected_post, rtol=0, atol=1e-12)
            finally:
                runner.close()
        return result, captured["composite_ordered"]

    def clip(values):
        if method == "quantile":
            return values.clip(values.quantile(0.08), values.quantile(0.92))
        center = values.median()
        radius = 2 * 1.4826 * (values - center).abs().median()
        return values.clip(center - radius, center + radius)

    conn.execute("BEGIN")
    try:
        conn.execute("UPDATE price_data_daily SET paused=1 WHERE date=? AND stock_code=?", list(key))
        store = save("ordinary", raw)
        unpaused, unpaused_score = run(store)
        conn.execute("UPDATE price_data_daily SET paused=1 WHERE date=? AND stock_code=?", list(next_day_pause))
        full, score = run(store)
        short, short_score = run(store, cutoff)
        outlier = raw.copy()
        outlier.loc[key, "alpha"] = 1e9
        altered, altered_score = run(save("outlier", outlier))
        changed = raw.copy()
        future_rows = changed.index.get_level_values("date") > cutoff
        changed.loc[future_rows] = changed.loc[future_rows] * 100 + 7
        conn.execute("""UPDATE factor_data SET natural_log_of_market_cap=natural_log_of_market_cap*100+7
                     WHERE date > ?""", [cutoff])
        future, future_score = run(save("future", changed))
        plain, _ = run(store, config={"enabled": False, "winsorize_method": "mad"})
    finally:
        conn.execute("ROLLBACK")

    pd.testing.assert_frame_equal(short, full.loc[:cutoff], check_exact=True)
    pd.testing.assert_frame_equal(short, future.loc[:cutoff], check_exact=True)
    pd.testing.assert_frame_equal(full, altered, check_exact=True)
    pd.testing.assert_series_equal(short_score, score.loc[:cutoff], check_exact=True)
    pd.testing.assert_series_equal(short_score, future_score.loc[:cutoff], check_exact=True)
    pd.testing.assert_series_equal(score, altered_score, check_exact=True)

    inputs = sources.loc[sources.date.eq(signal)].set_index("stock_code").loc[STOCKS[:-1]]
    design = np.column_stack([np.ones(len(inputs)), inputs.natural_log_of_market_cap, inputs.sw_l1_code.eq("I2")])
    y = raw.loc[signal, "alpha"].loc[inputs.index]

    def residual(values):
        return values - design @ np.linalg.lstsq(design, values, rcond=None)[0]

    expected = residual(clip(y))
    expected = (expected - expected.mean()) / expected.std()
    old = clip(residual(y))
    old = (old - old.mean()) / old.std()
    surviving = inputs.index.drop(next_day_pause[1])
    pd.testing.assert_index_equal(full.loc[trade].index, surviving)
    pd.testing.assert_series_equal(full.loc[trade, "alpha"], unpaused.loc[trade, "alpha"].loc[surviving], check_exact=True)
    pd.testing.assert_series_equal(score.loc[trade], unpaused_score.loc[trade].loc[surviving], check_exact=True)
    np.testing.assert_allclose(full.loc[trade, "alpha"], expected.loc[surviving], rtol=0, atol=1e-12)
    np.testing.assert_allclose(score.loc[trade], expected.loc[surviving], rtol=0, atol=1e-12)
    assert not np.allclose(expected, old)
    legacy_lag = raw.unstack().shift(1).stack(future_stack=True).dropna(how="all")
    legacy_zscore = cross_sectional_zscore(legacy_lag.alpha, percentile=prep_cfg.get("_winsorize_percentile", 0.025))
    pd.testing.assert_series_equal(plain.alpha, legacy_zscore, check_exact=True)


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("wmethod", ["quantile", "mad"])
def test_skip_factors_not_winsorized_before_neutralization(wmethod):
    from factor_synthesis.core.factor_ops import (
        WINSORIZED_BEFORE_NEUTRALIZATION_ATTR, residual_preprocess_config, winsorize_neutralization_sample,
    )

    idx = pd.MultiIndex.from_product(
        [[pd.Timestamp("2024-01-02")], [f"{i:06d}.XSHE" for i in range(1, 21)]],
        names=["date", "stock_code"],
    )
    raw = pd.DataFrame({"f1": np.arange(20, dtype=float), "f_skip": np.arange(20, dtype=float)}, index=idx)
    raw.iloc[0, 0] = raw.iloc[0, 1] = 5000.0
    mask = np.ones(len(raw), dtype=bool)
    neu_cfg = {"winsorize_method": wmethod, "mad_n": 3.0, "skip_factors": ["f_skip"]}
    out = winsorize_neutralization_sample(raw, mask, neu_cfg)
    assert out["f1"].iloc[0] < 5000.0
    assert out["f_skip"].iloc[0] == 5000.0
    assert out.attrs[WINSORIZED_BEFORE_NEUTRALIZATION_ATTR] == ["f1"]
    pre_none = apply_feature_preprocessing(out, {"ALL": "zscore", "f_skip": "none"})
    assert pre_none["f_skip"].iloc[0] == 5000.0
    config = {"ALL": "zscore", "_winsorize_percentile": 0.10}
    assert residual_preprocess_config(config, out)["f1"] == "residual_zscore"
    pre_z = apply_feature_preprocessing(out, config)
    baseline_z = apply_feature_preprocessing(raw, config)
    pd.testing.assert_series_equal(pre_z["f_skip"], baseline_z["f_skip"], check_exact=True)

    mask[-1] = False
    assert winsorize_neutralization_sample(raw, mask, neu_cfg).iloc[-1].isna().all()


def test_pre_regression_winsorization_empty_quantile_sample():
    from factor_synthesis.core.factor_ops import winsorize_neutralization_sample

    empty = pd.DataFrame(columns=["alpha"], index=pd.MultiIndex.from_arrays([[], []], names=["date", "stock_code"]))
    result = winsorize_neutralization_sample(empty, np.zeros(0, dtype=bool), {})
    pd.testing.assert_frame_equal(result, empty)
    assert result is not empty


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_pre_regression_winsorization_degenerate_cross_sections():
    from factor_synthesis.core.factor_ops import (
        WINSORIZED_BEFORE_NEUTRALIZATION_ATTR, winsorize_neutralization_sample,
    )

    days = pd.date_range("2026-01-05", periods=4)
    index = pd.MultiIndex.from_product([days, STOCKS[:7]], names=["date", "stock_code"])
    raw = pd.DataFrame({"alpha": [
        1., 2., 3., 4., 100., np.inf, 1e9,
        *([np.nan] * 7),
        4., *([np.nan] * 6),
        2., 2., 2., 2., 100., -np.inf, 1e9,
    ]}, index=index)
    eligible = index.get_level_values("stock_code") != STOCKS[6]
    clipped = winsorize_neutralization_sample(raw, eligible, {"winsorize_method": "mad"})
    expected = [
        1., 2., 3., 4., 7.4478, np.nan, np.nan,
        *([np.nan] * 7),
        4., *([np.nan] * 6),
        2., 2., 2., 2., 100., np.nan, np.nan,
    ]
    np.testing.assert_allclose(clipped.alpha, expected, rtol=0, atol=1e-12)

    quantile = winsorize_neutralization_sample(raw, eligible, {})
    np.testing.assert_allclose(quantile.loc[days[0], "alpha"], [1.1, 2, 3, 4, 90.4, np.nan, np.nan])
    constant = clipped.copy()
    constant.loc[(days[3], STOCKS[4]), "alpha"] = 2.
    constant.attrs[WINSORIZED_BEFORE_NEUTRALIZATION_ATTR] = True
    scores = apply_feature_preprocessing(constant, {"ALL": "zscore"})
    assert scores.loc[days[1], "alpha"].isna().all()
    assert scores.loc[days[2], "alpha"].dropna().tolist() == [0.]
    assert scores.loc[days[3], "alpha"].dropna().tolist() == [0.] * 5


def test_residual_roundoff_parity():
    from factor_synthesis.core.factor_ops import residual_preprocess_config
    from factor_synthesis.pipeline.lasso_method import _preprocess_lasso_panel
    from factor_synthesis.vectorbt_adapter.equity_runner.vectorized_scoring import preprocess_cs_matrix
    from utils.strategy_kernel import linear_signal
    i = pd.MultiIndex.from_product([[pd.Timestamp(START)], STOCKS], names=["date", "stock_code"])
    r = np.spacing(1.) * np.array([-12,8,8,4,3,1,-1,-3,-4,-8,-8,12])
    p = pd.DataFrame({"f": r}, index=i)
    p.attrs["winsorized_before_neutralization"] = True
    c = {"ALL": "zscore"}
    train = apply_feature_preprocessing(p, c).f
    score = _preprocess_lasso_panel(p, ["f"], c, True, p).f
    model = {"weights": {"f": 1}, "postprocess_cs_standardize": False,
             "standardization_method": residual_preprocess_config(c, p)}
    replay, _ = linear_signal(p.droplevel(0), model)
    np.testing.assert_allclose([train, score, replay], 0., atol=1e-12)
    matrix = preprocess_cs_matrix(p.to_numpy(), ["f"], model["standardization_method"], default_method="zscore")
    np.testing.assert_array_equal(matrix[:, 0], train)
    legacy = p.droplevel(0)
    legacy_score, _ = linear_signal(legacy, {**model, "standardization_method": {"ALL": "raw_zscore"}})
    np.testing.assert_allclose(legacy_score, (legacy.f - legacy.f.mean()) / legacy.f.std(), atol=1e-12)


@pytest.mark.parametrize("mode", ["rank", "binning"])
def test_signal_sample_preprocessing_with_partial_training_rows(mode):
    from factor_synthesis.core.feature_preprocessor import SIGNAL_CROSS_SECTION_ATTR, SignalCrossSection
    from factor_synthesis.pipeline.lasso_method import _preprocess_lasso_panel
    from factor_synthesis.vectorbt_adapter.equity_runner.vectorized_scoring import preprocess_signal_sample

    day = pd.Timestamp("2026-01-06")
    index = pd.MultiIndex.from_product([[day], STOCKS[:6]], names=["date", "stock_code"])
    sample = pd.DataFrame({"alpha": [1., 2., 2., 4., 8., 32.]}, index=index)
    history = sample.iloc[:-1].copy()
    history.attrs[SIGNAL_CROSS_SECTION_ATTR] = SignalCrossSection(sample, pd.Series([day], index=[pd.Timestamp(START)]))
    training_rows = strip_pandas_attrs(history).iloc[1:-1]
    config = {"ALL": mode}
    train = apply_feature_preprocessing(training_rows, config, history=history)
    lasso = _preprocess_lasso_panel(training_rows, ["alpha"], config, True, history)
    day_raw = training_rows.xs(day, level="date")
    replay = preprocess_signal_sample(sample.xs(day, level="date"), day_raw, config, default_method="zscore")
    expected = [2.5 / 6, 2.5 / 6, 4 / 6] if mode == "rank" else [0., 0., 1 / 3]
    np.testing.assert_allclose(train.alpha, expected, atol=1e-12, rtol=0)
    pd.testing.assert_frame_equal(lasso, train, check_exact=True)
    pd.testing.assert_frame_equal(replay, train.xs(day, level="date"), check_exact=True)


def test_postprocess_only_projects_trade_rows():
    from utils.strategy_kernel import linear_signal
    x = np.c_[np.ones(6), np.arange(20, 26), [0, 0, 0, 1, 1, 1]]
    y = pd.Series([1., 2., 4., 8., 16., 32.])
    y = y.clip(y.quantile(.025), y.quantile(.975)).to_numpy()
    s = pd.DataFrame({"f": y - x @ np.linalg.lstsq(x, y, rcond=None)[0]})
    m = dict(weights={"f": 1}, postprocess_cs_standardize=True,
             standardization_method={"f": "residual_zscore"})
    full, _ = linear_signal(s, m, signal_sample=s)
    kept, _ = linear_signal(s.iloc[:-1], m, signal_sample=s)
    assert full.iloc[0] == pytest.approx(1.124322, abs=1e-6)
    pd.testing.assert_series_equal(kept, full.iloc[:-1], check_exact=True)


@pytest.mark.parametrize("mode,values", [
    ("binning", [0., 1., 2., 3.]),
    ("zscore", [1e-10, 2e-10, 4e-10, 8e-10, 16e-10, 32e-10]),
])
def test_pit_kernel_parity(mode, values):
    from factor_synthesis.core.feature_preprocessor import SignalCrossSection, SIGNAL_CROSS_SECTION_ATTR
    from factor_synthesis.vectorbt_adapter.equity_runner.vectorized_scoring import preprocess_signal_sample
    from utils.strategy_kernel import linear_signal
    d, t = pd.to_datetime(["2026-01-05", "2026-01-06"])
    i = pd.MultiIndex.from_product([[t], range(len(values))], names=["date", "stock_code"])
    s = pd.DataFrame({"f": values}, index=i)
    h = s.iloc[:-1].copy()
    h.attrs[SIGNAL_CROSS_SECTION_ATTR] = SignalCrossSection(s, pd.Series([t], index=[d]))
    cfg = {"f": mode, "_binning_n_bins": 3}
    train = apply_feature_preprocessing(h, cfg).loc[t]
    m = dict(weights={"f": 1}, standardization_method=cfg, postprocess_cs_standardize=False)
    scalar, _ = linear_signal(h.loc[t], m, signal_sample=s.loc[t])
    vec = preprocess_signal_sample(s.loc[t], h.loc[t], cfg, default_method="zscore")
    np.testing.assert_allclose(train.f, scalar, atol=1e-12, rtol=0)
    np.testing.assert_allclose(vec.f, scalar, atol=1e-12, rtol=0)
    expected = [0., 0.5, 1.] if mode == "binning" else np.array([-9.0625, -8.1875, -6.1875, -2.1875, 5.8125]) * 1e-10
    np.testing.assert_allclose(train.f, expected, atol=1e-12, rtol=0)


def test_dynamic_pool_exit_preserves_rank():
    from factor_synthesis.core.factor_data_loader import process_raw_factor_df
    grid = pd.to_datetime(["2026-01-05", "2026-01-06"])
    i = pd.MultiIndex.from_product([grid, list("ABCDEF")], names=["date", "stock_code"])
    raw = pd.DataFrame({"f": [1., 2., 4., 8., 16., 32.] * 2}, index=i)
    cfg = {"missing_data_strategy": "ffill", "stock_pool": {"use_dynamic_pools": True}}
    p = process_raw_factor_df(raw, ["f"], "2026-01-05", "2026-01-06",
                              config=cfg, grid=grid, sample_index=i[:-1])
    z = apply_feature_preprocessing(p, {"ALL": "rank"})
    assert z.loc[grid[1]].index.tolist() == list("ABCDE")
    np.testing.assert_allclose(z.f, np.arange(1, 6) / 6, atol=1e-12, rtol=0)


@pytest.mark.parametrize("mode", ["zscore", "winsorize_zscore", "binning"])
def test_unneutralized_dynamic_sparse_s5(mode):
    from factor_synthesis.core.factor_data_loader import process_raw_factor_df
    from factor_synthesis.core.feature_preprocessor import SIGNAL_CROSS_SECTION_ATTR
    from factor_synthesis.vectorbt_adapter.equity_runner.vectorized_scoring import preprocess_signal_sample
    from utils.strategy_kernel import linear_signal
    d = pd.to_datetime(["2026-01-05", "2026-01-06"])
    i = pd.MultiIndex.from_product([d, list("ABCDEFGHIJKL")], names=["date", "stock_code"])
    r = pd.DataFrame({"f": ([0., 1., 2., 3., 4., 5.] + [np.nan]*6)*2,
                      "g": np.arange(24.)}, index=i)
    cfg = {"missing_data_strategy": "ffill", "stock_pool": {"use_dynamic_pools": True}}
    p = process_raw_factor_df(r, ["f", "g"], "2026-01-05", "2026-01-06",
                              config=cfg, grid=d, sample_index=i)
    z = apply_feature_preprocessing(p, {"f": mode, "_binning_n_bins": 3})
    expected = np.arange(1, 7)/6 if mode == "binning" else np.arange(6.) - 2.5
    np.testing.assert_allclose(z.f, np.r_[expected, [np.nan]*6], rtol=0, atol=1e-12, equal_nan=True)
    sample = p.attrs[SIGNAL_CROSS_SECTION_ATTR].at(d[1])
    raw = p.loc[d[1], ["f"]].drop("F")
    methods = {"f": mode, "_binning_n_bins": 3}
    scalar, _ = linear_signal(raw, dict(weights={"f": 1}, standardization_method=methods,
                                       postprocess_cs_standardize=False), signal_sample=sample)
    matrix = preprocess_signal_sample(sample, raw, methods, default_method="zscore")
    expected = z.loc[d[1], "f"].reindex(raw.index)
    np.testing.assert_allclose(scalar.reindex(raw.index), expected, rtol=0, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(matrix.f, expected, rtol=0, atol=1e-12, equal_nan=True)


@pytest.mark.parametrize("mode", ["zscore", "winsorize_zscore", "binning", "raw_zscore"])
def test_pit_training_fallback(tmp_path, pit_ashare, mode, monkeypatch):
    from factor_synthesis.core import factor_ops
    from factor_synthesis.core.feature_preprocessor import SIGNAL_CROSS_SECTION_ATTR
    from factor_synthesis.vectorbt_adapter.equity_runner.vectorized_scoring import preprocess_signal_sample
    from utils.strategy_kernel import linear_signal

    _, slot, raw, _ = pit_ashare
    stocks = STOCKS[:6]
    raw = raw.loc[(slice(None), stocks), ["alpha", "beta"]].copy()
    tiny = mode == "raw_zscore"
    v = np.array([1., 2., 4., 8., 16., 32.]) * 1e-10 if tiny else np.array([5000., 2., 4., 8., 16., 32.])
    raw["beta"] = np.tile(v, len(raw) // 6)
    store = MarketFactorValueStore(tmp_path / "store")
    _save_panel(store, slot, "1d", raw)
    expected = pd.Series(v).rank(pct=True).to_numpy() if mode == "binning" else v - v.mean()
    methods = {"beta": mode, "_binning_n_bins": 3}
    for enabled in (False, True):
        neu = dict(enabled=enabled, skip_factors=["beta"], min_stocks=5, min_group=None)
        cache_dir = tmp_path / f"cache_{int(enabled)}"

        def load(use_cache):
            cfg = {
                **NO_CACHE,
                "missing_data_strategy": "ffill",
                "cache_settings": {"cache_dir": str(cache_dir), "use_parquet_cache": use_cache},
                "stock_pool": {"use_dynamic_pools": True, "rebalance_schedule": "weekly"},
            }
            return load_factor_data(
                None, "factor_values", ["alpha", "beta"], START, END, config=cfg,
                slot=slot, factor_values_store=store, stock_filter=set(stocks),
                neutralization_config=neu,
            )

        # Cold read with parquet cache disabled.
        p = load(False)
        assert not list(cache_dir.glob("*.parquet"))
        z = apply_feature_preprocessing(p, methods)
        actual = z.loc["2026-01-08", "beta"].reindex(stocks)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)

        # Warm write then cache-hit read (verify S3 cold vs configured disk cache parity).
        p_written = load(True)
        cache_glob = "pit_neutralized_*.parquet" if enabled else "*_processed_calendar_v3_*.parquet"
        assert len(list(cache_dir.glob(cache_glob))) == 1
        z_written = apply_feature_preprocessing(p_written, methods)
        pd.testing.assert_series_equal(z_written["beta"], z["beta"], check_exact=True)
        if enabled:
            with monkeypatch.context() as mp:
                mp.setattr(factor_ops, "neutralize_market_features", lambda *a, **kw: pytest.fail("cache miss"))
                p_cached = load(True)
        else:
            p_cached = load(True)
        z_cached = apply_feature_preprocessing(p_cached, methods)
        pd.testing.assert_series_equal(z_cached["beta"], z["beta"], check_exact=True)

        # Verify S4 training vs scalar/matrix local replay parity.
        day = pd.Timestamp("2026-01-08")
        sample = p.attrs[SIGNAL_CROSS_SECTION_ATTR].at(day)
        raw_day = p.loc[day, ["beta"]].reindex(stocks)
        model = dict(weights={"beta": 1}, standardization_method=methods, postprocess_cs_standardize=False)
        scalar, _ = linear_signal(raw_day, model, signal_sample=sample)
        matrix = preprocess_signal_sample(sample, raw_day, methods, default_method="zscore")
        np.testing.assert_allclose(scalar.reindex(stocks), expected, rtol=0, atol=1e-12)
        np.testing.assert_allclose(matrix["beta"].reindex(stocks), expected, rtol=0, atol=1e-12)


def test_pit_residual_binning_column_threshold():
    from factor_synthesis.core.factor_data_loader import process_raw_factor_df
    from factor_synthesis.core.factor_ops import WINSORIZED_BEFORE_NEUTRALIZATION_ATTR
    from factor_synthesis.core.feature_preprocessor import SIGNAL_CROSS_SECTION_ATTR
    from factor_synthesis.vectorbt_adapter.equity_runner.vectorized_scoring import preprocess_signal_sample

    days = pd.date_range("2026-01-05", periods=2)
    index = pd.MultiIndex.from_product([days, list("ABCDEF")], names=["date", "stock_code"])
    v = np.array([5000., 2., 4., 8., 16., 32.])
    raw = pd.DataFrame({"alpha": np.tile(v - v.mean(), 2), "beta": np.tile(v, 2)}, index=index)
    panel = process_raw_factor_df(
        raw, ["alpha", "beta"], days[0], days[-1], config={}, grid=days,
        sample_index=index, signal_min_samples={"alpha": 0, "beta": 10},
    )
    panel.attrs[WINSORIZED_BEFORE_NEUTRALIZATION_ATTR] = ["alpha"]
    methods = {"ALL": "binning", "_binning_n_bins": 3}
    trained = apply_feature_preprocessing(panel, methods).loc[days[1]]
    sample = panel.attrs[SIGNAL_CROSS_SECTION_ATTR].at(days[1])
    replay = preprocess_signal_sample(sample, panel.loc[days[1]], methods, default_method="zscore")
    np.testing.assert_allclose(trained.alpha, [1, 0, 0, .5, .5, 1], rtol=0, atol=1e-12)
    np.testing.assert_allclose(trained.beta, [1, 1/6, 2/6, .5, 4/6, 5/6], rtol=0, atol=1e-12)
    np.testing.assert_allclose(trained, replay, rtol=0, atol=1e-12)


def test_pit_fallback_hits_configured_disk_cache(tmp_path, pit_ashare, monkeypatch):
    from factor_synthesis.core import factor_ops

    _, slot, raw, _ = pit_ashare
    stocks = STOCKS[:6]
    raw = raw.loc[(slice(None), stocks), ["alpha", "beta"]].copy()
    raw["beta"] = np.tile([5000., 2., 4., 8., 16., 32.], len(raw) // 6)
    store = MarketFactorValueStore(tmp_path / "store")
    _save_panel(store, slot, "1d", raw)
    cache_dir = tmp_path / "cache"

    def load(use_cache):
        cfg = {
            **NO_CACHE,
            "missing_data_strategy": "ffill",
            "cache_settings": {"cache_dir": str(cache_dir), "use_parquet_cache": use_cache},
            "stock_pool": {"use_dynamic_pools": True, "rebalance_schedule": "weekly"},
        }
        p = load_factor_data(
            None, "factor_values", ["alpha", "beta"], START, END, config=cfg,
            slot=slot, factor_values_store=store, stock_filter=set(stocks),
            neutralization_config=dict(enabled=True, skip_factors=["beta"], min_stocks=5, min_group=None),
        )
        return apply_feature_preprocessing(p, {"beta": "zscore"})["beta"]

    cold = load(False)
    assert not list(cache_dir.glob("pit_neutralized_*.parquet"))
    pd.testing.assert_series_equal(load(True), cold, check_exact=True)
    assert len(list(cache_dir.glob("pit_neutralized_*.parquet"))) == 1
    monkeypatch.setattr(factor_ops, "neutralize_market_features", lambda *a, **kw: pytest.fail("cache miss"))
    pd.testing.assert_series_equal(load(True), cold, check_exact=True)


def test_signal_extras_stay_out_of_later_time_series_history():
    from factor_synthesis.core.feature_preprocessor import SIGNAL_CROSS_SECTION_ATTR, SignalCrossSection

    days = pd.bdate_range(START, periods=5)
    index = pd.MultiIndex.from_product([days[1:], ["A"]], names=["date", "stock_code"])
    sample = pd.DataFrame({"alpha": [1., 2., 1000., 3.]}, index=index)
    history = sample.drop((days[3], "A"))
    history.attrs[SIGNAL_CROSS_SECTION_ATTR] = SignalCrossSection(sample, pd.Series(days[1:], index=days[:-1]))
    config = {"ALL": "time_series_zscore", "_ts_window": 2, "_ts_min_periods": 2}
    expected = apply_feature_preprocessing(history, config, trading_dates=days)
    actual = apply_feature_preprocessing(sample, config, history=history, trading_dates=days)
    assert actual.alpha.loc[(days[3], "A")] == 1997.0
    assert actual.alpha.loc[(days[4], "A")] == 3.0
    pd.testing.assert_frame_equal(actual.loc[history.index], expected, check_exact=True)


@pytest.mark.parametrize("missing_strategy", ["drop", "ffill"])
def test_live_dynamic_pool_keeps_signal_rank_on_cold_and_cached_reads(tmp_path, pit_ashare, missing_strategy):
    conn, slot, raw, _ = pit_ashare
    stocks = STOCKS[:6]
    raw = raw.loc[(slice(None), stocks), ["alpha"]].copy()
    trade = pd.Timestamp("2026-01-13")
    raw.loc["2026-01-12", "alpha"] = [1., 2., 4., 8., 16., 32.]
    conn.execute("UPDATE price_data_daily SET paused=1 WHERE date=? AND stock_code=?", [trade, stocks[-1]])
    store = MarketFactorValueStore(tmp_path / "store")
    _save_panel(store, slot, "1d", raw)
    config = {
        **NO_CACHE, "missing_data_strategy": missing_strategy,
        "cache_settings": {"cache_dir": str(tmp_path / "cache")},
        "stock_pool": {"use_dynamic_pools": True, "rebalance_schedule": "weekly"},
    }
    for _ in range(2):
        panel = load_factor_data(
            None, "factor_values", ["alpha"], START, END, config=config,
            slot=slot, factor_values_store=store, stock_filter=set(stocks),
        )
        z = apply_feature_preprocessing(panel, {"ALL": "rank"}).loc[trade, "alpha"]
        assert z.index.tolist() == stocks[:-1]
        np.testing.assert_allclose(z, np.arange(1, 6) / 6, atol=1e-12, rtol=0)
        centered = apply_feature_preprocessing(panel, {"ALL": "zscore"}).loc[trade, "alpha"]
        np.testing.assert_allclose(centered, np.array([1., 2., 4., 8., 16.]) - 10.5, atol=1e-12, rtol=0)


def test_weighted_sum_unneutralized_s5(tmp_path):
    import logging
    from types import SimpleNamespace
    from factor_synthesis.core.factor_data_loader import process_raw_factor_df
    from factor_synthesis.pipeline.weighted_sum_method import run_weighted_sum_synthesis
    d = pd.to_datetime(["2026-01-05", "2026-01-06"])
    i = pd.MultiIndex.from_product([d, list("ABCDEF")], names=["date", "stock_code"])
    r = pd.DataFrame({"f": [0.,1.,2.,3.,4.,5.]*2, "g": [100.,0.,20.,40.,60.,80.]*2}, index=i)
    cfg = {"missing_data_strategy": "ffill", "stock_pool": {"use_dynamic_pools": True}}
    p = process_raw_factor_df(r, ["f","g"], "2026-01-05", "2026-01-06",
                              config=cfg, grid=d, sample_index=i)
    out = []
    s = SimpleNamespace(logger=logging.getLogger("review"), config={**cfg,
        "factor_groups": {"fg": {"factors": ["f","g"]}},
        "output_settings": {"weights_output_dir": str(tmp_path), "composite_factor_prefix": "test"}},
        direct_analyze_composite_factor=lambda x,*a,**kw: out.append(x))
    sc = {"weights": {"f": 1., "g": .5}, "factor_group": "fg", "preprocess": {"ALL": "zscore"}}
    run_weighted_sum_synthesis(s, "review", sc, p)
    np.testing.assert_allclose(out[0].loc[(d[1],"A")], -0.6580740234544207, atol=1e-12, rtol=0)
    assert out[0].idxmax() == (d[1], "F")


@pytest.fixture(scope="module")
def pit_vectorbt_runner_class():
    from factor_synthesis.vectorbt_adapter.backtest_runner import VectorBTBacktestRunner

    return VectorBTBacktestRunner


@pytest.mark.parametrize("mode,sparse_binning", [
    pytest.param("zscore", False, id="zscore"),
    pytest.param("winsorize_zscore", False, id="winsorize_zscore"),
    pytest.param("binning", False, id="binning"),
    pytest.param("binning", True, id="binning-sparse-boundaries"),
])
def test_weighted_sum_sparse_signal_replay(tmp_path, pit_vectorbt_runner_class, mode, sparse_binning):
    from factor_synthesis.core.factor_data_loader import process_raw_factor_df
    from factor_synthesis.core.feature_preprocessor import SIGNAL_CROSS_SECTION_ATTR
    from factor_synthesis.vectorbt_adapter.equity_runner.vectorized_scoring import preprocess_signal_sample
    from utils.strategy_kernel import linear_signal, weighted_score

    days = pd.bdate_range(START, periods=4)
    cols = FACTORS
    index = pd.MultiIndex.from_product([days, STOCKS[:6]], names=["date", "stock_code"])
    raw = pd.DataFrame({cols[0]: [0., 1., 2., 3., 4., 5.] * 4,
                        cols[1]: [100., 0., 20., 40., 60., 80.] * 4}, index=index)
    if sparse_binning:
        raw[cols[0]] = [0., 1., 2., 3., np.nan, np.nan] * 4
        raw[cols[1]] = [0., 20., 100., 40., 60., 80.] * 4
    synth, composites = _synthetic_orchestrator(tmp_path)
    synth.config.update(missing_data_strategy="ffill", stock_pool={"use_dynamic_pools": True})
    weights = dict(zip(cols, [1., .5]))
    cfg = {"factor_group": "all", "weights": weights,
           "preprocess": {"ALL": mode, "_binning_n_bins": 3}}
    stopped = (days[1], STOCKS[5])

    def run(name, panel, *, pause=False):
        grid = panel.index.get_level_values("date").unique()
        tradeable = panel.index.drop(stopped) if pause else panel.index
        processed = process_raw_factor_df(
            panel, cols, grid[0], grid[-1], config=synth.config,
            grid=grid, sample_index=panel.index, tradable_index=tradeable,
        )
        run_weighted_sum_synthesis(synth, name, cfg, processed)
        return processed, composites[f"composite_{name}"]

    panel, score = run("full", raw)
    # Frozen from the e72aadcd per-factor transform followed by weighted_score.
    expected = (
        [0.5, 0.0, 0.5, 0.75, 1.25, 1.5] if mode == "binning" else
        [-0.6580740234544207, -1.4893254215021101, -0.6927094983730744,
         0.1385418996746149, 0.9697932977223043, 1.731773745932686]
    )
    if sparse_binning:
        expected = [0., .5, 1.5, 1.25, .25, .5]
    np.testing.assert_allclose(score.loc[days[1]], expected, atol=1e-12, rtol=0)
    paused, paused_score = run("paused", raw, pause=True)
    kept = score.loc[days[1]].drop(STOCKS[5])
    pd.testing.assert_series_equal(paused_score.loc[days[1]], kept, check_exact=True, check_names=False)

    bundle = tmp_path / "weighted_sum_bundle_full.json"
    model = json.loads(bundle.read_text())["index"]["models"][0]
    for replay_panel, reference in ((panel, score.loc[days[1]]), (paused, kept)):
        sample = replay_panel.attrs[SIGNAL_CROSS_SECTION_ATTR].at(days[1])
        active = replay_panel.loc[days[1], cols]
        scalar, _ = linear_signal(active, model, signal_sample=sample)
        matrix = preprocess_signal_sample(
            sample, active, model["standardization_method"], default_method="zscore",
            direct_cs_features=model["feature_names"],
        )
        runner = pit_vectorbt_runner_class({}, bundle_path=str(bundle), pit_replay_panel=replay_panel)
        try:
            target, _, _ = runner._compute_synthesis_score(START, STOCKS[:6])
        finally:
            runner.close()
        for replay in (scalar, weighted_score(matrix, weights), target):
            pd.testing.assert_index_equal(replay.index, reference.index)
            np.testing.assert_allclose(replay, reference, atol=1e-12, rtol=0)
            assert replay.idxmax() == reference.idxmax()

    cutoff = days[1]
    past = index.get_level_values("date") <= cutoff
    _, truncated = run("truncated", raw.loc[past])
    mutated = raw.copy()
    future_a = ~past & (index.get_level_values("stock_code") == STOCKS[0])
    mutated.loc[future_a] = mutated.loc[future_a] * 100 + 7
    _, changed = run("future", mutated)
    for candidate in (truncated, changed.loc[:cutoff]):
        pd.testing.assert_series_equal(candidate, score.loc[:cutoff], check_exact=True, check_names=False)
    assert changed.loc[(days[-1], STOCKS[0])] != score.loc[(days[-1], STOCKS[0])]


@pytest.mark.parametrize("n_valid", [9, 10])
def test_sparse_training_threshold_and_direct_transforms(pit_vectorbt_runner_class, n_valid):
    from factor_synthesis.core.factor_data_loader import process_raw_factor_df
    from factor_synthesis.core.feature_preprocessor import SIGNAL_CROSS_SECTION_ATTR
    from factor_synthesis.orchestration.bundle_emitter import collect_lightgbm_index_models
    from factor_synthesis.pipeline.lasso_method import _preprocess_lasso_panel
    from factor_synthesis.pipeline.lightgbm_method import _preprocess_implicit_blend_features
    from factor_synthesis.vectorbt_adapter.equity_runner.vectorized_scoring import preprocess_signal_sample
    from utils.strategy_kernel import linear_signal

    days = pd.bdate_range(START, periods=2)
    index = pd.MultiIndex.from_product([days, STOCKS[:n_valid]], names=["date", "stock_code"])
    raw = pd.DataFrame({"f": np.tile(np.arange(float(n_valid)), 2)}, index=index)
    panel = process_raw_factor_df(raw, ["f"], *days, grid=days, sample_index=index)
    cfg = {"f": "zscore"}
    train = apply_feature_preprocessing(panel, cfg).loc[days[1]]
    sample = panel.attrs[SIGNAL_CROSS_SECTION_ATTR].at(days[1])
    active = panel.loc[days[1]]
    lasso = _preprocess_lasso_panel(panel, ["f"], cfg, True, panel).loc[days[1]]
    implicit = _preprocess_implicit_blend_features(panel, ["f"], cfg, panel).loc[days[1]]
    scalar, _ = linear_signal(active, {"train_end": "2026-01-02", "weights": {"f": 1.},
                                      "standardization_method": cfg, "postprocess_cs_standardize": False},
                             signal_sample=sample)
    matrix = preprocess_signal_sample(sample, active, cfg, default_method="zscore")
    # The baseline trims at 2.5% before standardization, even for the nine-row direct path.
    clipped = np.clip(np.arange(n_valid), .025 * (n_valid - 1), .975 * (n_valid - 1))
    direct = (clipped - clipped.mean()) / clipped.std(ddof=1)
    training = np.arange(n_valid) - 4 if n_valid == 9 else direct
    for result in (train.f, matrix.f):
        np.testing.assert_allclose(result, training, atol=1e-12, rtol=0)
    for result in (lasso.f, implicit.f, scalar):
        np.testing.assert_allclose(result, direct, atol=1e-12, rtol=0)

    runner = pit_vectorbt_runner_class({}, pit_replay_panel=panel)
    runner._load_lgb_booster_for_date = lambda _: SimpleNamespace(predict=lambda x: x[:, 0])
    lgb_info = {
        "model_path": "booster.txt", "train_end": "2026-01-02", "feature_names": ["f"],
        "standardization_method": cfg, "postprocess_cs_standardize": False,
        "blend_weights": {"f": 1.}, "blend_with_original_ratio": .5,
    }
    try:
        for direct_feature, prediction in ((False, training), (True, direct)):
            info = {**lgb_info, "direct_cs_features": ["f"]} if direct_feature else lgb_info
            entry, = collect_lightgbm_index_models([info])
            assert ("direct_cs_features" in entry) == direct_feature
            runner._get_model_for_date = lambda _, entry=entry: entry
            score, features, _ = runner._compute_lgb_prediction(START, list(active.index), return_raw_factors=True)
            np.testing.assert_allclose(features.f, prediction, atol=1e-12, rtol=0)
            np.testing.assert_allclose(score, .5 * (prediction + direct), atol=1e-12, rtol=0)
    finally:
        runner.close()


def test_lgb_blend_only_residual(monkeypatch):
    import factor_synthesis.preselection as sel
    syn = SimpleNamespace(config={"rolling_window": {"predict_window_days": 2}}, logger=LOG)
    d = pd.date_range(START, periods=3)
    i = pd.MultiIndex.from_product([d, list("ABCDE")], names=["date", "stock_code"])
    p = pd.DataFrame({"b": [-5., -4., -3., -2., 14.] * 3}, index=i)
    p.attrs["winsorized_before_neutralization"] = True
    c = {"pre_selection": {"enabled": True}, "blend_with_original_ratio": 1.,
         "blend_weights": {"b": 1.}, "_label_exit_dates": {d[0]: d[1]}}
    monkeypatch.setattr(sel, "get_preselection_strategy",
                        lambda *a: SimpleNamespace(select=lambda X, y: []))
    s, model = run_lightgbm_synthesis(syn, p, p.b.iloc[:5], START, "2026-01-06", c)
    v = p.b.loc[d[2]]
    np.testing.assert_allclose(s, (v-v.mean())/v.std(), rtol=0, atol=1e-12)
    assert model["standardization_method"]["ALL"] == "residual_zscore"


@pytest.mark.parametrize("ratio,standardize,dynamic,explicit_mode,expected_mode", [
    (0.0, True, False, None, "none"),
    (0.5, False, False, None, "none"),
    (0.0, True, True, None, "residual_zscore"),
    (0.0, True, False, "rank", "rank"),
], ids=["blend-off", "standardization-off", "dynamic-only", "explicit-mode"])
def test_lgb_residual_blend_input_modes(monkeypatch, ratio, standardize, dynamic, explicit_mode, expected_mode):
    import factor_synthesis.pipeline.lightgbm_method as lgb
    from factor_synthesis.vectorbt_adapter.equity_runner.vectorized_scoring import preprocess_cs_matrix
    from utils.strategy_kernel import resolve_preprocess_method

    dates = pd.bdate_range(START, periods=4)
    index = pd.MultiIndex.from_product([dates, list("ABCDE")], names=["date", "stock_code"])
    raw = np.array([-5.0, -4.0, -3.0, -2.0, 14.0])
    panel = pd.DataFrame({"b": np.tile(raw, len(dates))}, index=index)
    panel.attrs.update(winsorized_before_neutralization=True, neutralization_winsorize_percentile=0.025)
    synth = SimpleNamespace(
        logger=LOG,
        _apply_feature_preprocessing=apply_feature_preprocessing,
        config={"rolling_window": {"predict_window_days": 2, "min_train_samples": 4}},
    )
    config = {
        "_label_exit_dates": {dates[0]: dates[1]}, "blend_weights": {"b": 1.0},
        "dynamic_blend": {"enabled": dynamic}, "blend_with_original_ratio": ratio,
        "standardize": standardize, "postprocess_cs_standardize": False,
    }
    if explicit_mode:
        config["preprocess"] = {"b": explicit_mode}
    expected = {
        "none": raw,
        "residual_zscore": (raw - raw.mean()) / raw.std(ddof=1),
        "rank": np.arange(1, 6) / 5,
    }[expected_mode]
    tolerance = 1e-12 if expected_mode == "residual_zscore" else 0.0

    def capture(**kwargs):
        np.testing.assert_allclose(kwargs["X_final"].b, expected, rtol=0, atol=tolerance)
        np.testing.assert_allclose(kwargs["predict_factors"].b.iloc[:5], expected, rtol=0, atol=tolerance)
        return kwargs["predict_factors"].b, {}, None

    monkeypatch.setattr(lgb, "_run_lightgbm_with_qlib_adapter", capture)
    scores, model = run_lightgbm_synthesis(synth, panel, panel.b.iloc[:5], START, "2026-01-06", config)
    np.testing.assert_allclose(scores.iloc[:5], expected, rtol=0, atol=tolerance)
    modes = model["standardization_method"]
    assert resolve_preprocess_method(modes, "b", default="rank_zscore") == expected_mode
    replay = preprocess_cs_matrix(raw[:, None], ["b"], modes, default_method="rank_zscore")
    np.testing.assert_allclose(replay[:, 0], expected, rtol=0, atol=tolerance)


@pytest.mark.parametrize("method", ["lasso", "lightgbm"])
@pytest.mark.parametrize("preprocess,override,expected", [
    ({}, {}, 0.10),
    ({"_winsorize_percentile": 0.04}, {}, 0.10),
    ({"_winsorize_percentile": 0.04}, {"_winsorize_percentile": 0.15}, 0.15),
])
def test_distribution_clip_before_fit(method, preprocess, override, expected):
    from factor_synthesis.core.factor_data_loader import synthesis_neutralization_config
    from factor_synthesis.core.factor_ops import winsorize_neutralization_sample
    c = {"method": method, "neutralization": {"enabled": True, **override}, "preprocess": preprocess,
         "distribution_prefilter": {"enabled": True, "winsorize_percentile": .1}}
    i = pd.MultiIndex.from_product([[pd.Timestamp(START)], range(11)], names=["date","stock_code"])
    p = pd.DataFrame({"f": np.arange(11.)}, index=i)
    y = winsorize_neutralization_sample(p, np.ones(11, bool), synthesis_neutralization_config(c))
    np.testing.assert_allclose(y.f, np.clip(p.f, 10 * expected, 10 * (1 - expected)))


def test_pit_neutralization_disk_cache_read_failure(tmp_path, pit_ashare, caplog, monkeypatch):
    _, slot, panel, _ = pit_ashare
    store = MarketFactorValueStore(tmp_path / "store")
    _save_panel(store, slot, "1d", panel)
    cache_dir = tmp_path / "cache"

    def load(*, use_cache=True, memory=None):
        return load_factor_data(
            None, "factor_values", FACTORS, START, "2026-01-09", slot=slot,
            config={**NO_CACHE, "cache_settings": {
                "cache_dir": str(cache_dir), "use_parquet_cache": use_cache,
            }},
            factor_values_store=store, panel_cache=memory, neutralization_config={"enabled": True},
        )

    expected = load(use_cache=False)
    assert not expected.empty
    pd.testing.assert_frame_equal(load(), expected, check_exact=True)
    (path,) = cache_dir.glob("pit_neutralized_*.parquet")
    original = path.read_bytes()
    for broken in (original[:-8], b"not parquet"):
        path.write_bytes(broken)
        caplog.clear()
        pd.testing.assert_frame_equal(load(), expected, check_exact=True)
        assert "Neutralized cache read failed:" in caplog.text

    memory = PreloadedFactorPanelCache()

    def fail_put(*args):
        raise ValueError("panel cache update failed")

    monkeypatch.setattr(memory, "put_neutralized", fail_put)
    caplog.clear()
    with pytest.raises(ValueError, match="panel cache update failed"):
        load(memory=memory)
    assert "Neutralized cache read failed:" not in caplog.text


def test_default_all_a_matches_explicit(tmp_path, pit_ashare):
    from factor_synthesis.pipeline.preprocessing import bind_synthesis_panel

    conn, slot, raw, _ = pit_ashare
    raw = raw.copy()
    raw.loc[(slice(None), STOCKS[-1]), "alpha"] = 1e6
    store = MarketFactorValueStore(tmp_path / "store")
    _save_panel(store, slot, "1d", raw)
    cfg = dict(factor_names=FACTORS, start_date=START, end_date=END,
               neutralization=dict(enabled=True, industry=False))

    def read(**kwargs):
        synth = SimpleNamespace(config={**NO_CACHE, **kwargs})
        return bind_synthesis_panel(synth, None, cfg, dict(slot=slot, factor_values_store=store))[0]

    conn.execute("BEGIN")
    try:
        conn.execute("UPDATE factor_data SET is_st=1 WHERE date='2026-01-07' AND stock_code=?", [STOCKS[-1]])
        actual = read()
        expected = read(stock_pool={"use_dynamic_pools": False})
        assert len(expected) == 226
        pd.testing.assert_frame_equal(actual, expected, check_exact=True)
    finally:
        conn.execute("ROLLBACK")


@pytest.mark.parametrize("schedule", [None, {"unit": "week", "include_previous": False}],
                         ids=["legacy-weekly", "explicit-no-carry"])
@pytest.mark.parametrize("pit_ashare", ["DATE", "VARCHAR"], indirect=True)
def test_weekly_carries_effective_pool(pit_ashare, schedule):
    from factor_synthesis.core.pool_manager import neutralization_sample_index

    conn = pit_ashare[0]
    cfg = {"stock_pool": {"use_dynamic_pools": True, "rebalance_schedule": "weekly", "schedule": schedule}}
    conn.execute("UPDATE factor_data SET is_st=true WHERE date='2026-01-08' AND stock_code=?", [STOCKS[0]])
    conn.execute("UPDATE factor_data SET is_new_stock=true WHERE date='2026-01-09' AND stock_code=?", [STOCKS[1]])
    conn.execute("UPDATE price_data_daily SET paused=1 WHERE date='2026-01-12' AND stock_code=?", [STOCKS[2]])

    def read(start):
        return neutralization_sample_index(conn, cfg, "price_data_daily", start, "2026-01-13", None)

    full = read("2026-01-07")
    sessions = pd.bdate_range("2026-01-07", "2026-01-13").as_unit("us")
    excluded = [(pd.Timestamp("2026-01-08"), STOCKS[0]), (pd.Timestamp("2026-01-09"), STOCKS[1]),
                (pd.Timestamp("2026-01-12"), STOCKS[2])]
    expected = pd.MultiIndex.from_product(
        [sessions, STOCKS], names=["date", "stock_code"],
    ).drop(excluded)
    pd.testing.assert_index_equal(full, expected)
    if schedule is None:
        pd.testing.assert_index_equal(read(START), expected)
        carry = expected[expected.get_level_values("date") >= pd.Timestamp("2026-01-08")]
        pd.testing.assert_index_equal(read("2026-01-08"), carry)
    else:
        assert read("2026-01-08").empty


def test_explicit_weekly_prefix(pit_ashare):
    from factor_synthesis.core.pool_manager import neutralization_sample_index

    conn = pit_ashare[0]
    cfg = {"stock_pool": dict(use_dynamic_pools=True,
        schedule=dict(unit="week", boundary="query_window", include_previous=False),
        filters=[dict(field="open", operator=">", value=5)])}

    def read(end):
        return neutralization_sample_index(conn, cfg, "price_data_daily", START, end, None)

    conn.execute("BEGIN")
    try:
        conn.execute("UPDATE price_data_daily SET open=1 WHERE date='2026-01-12' AND stock_code=?", [STOCKS[-1]])
        short, long = read("2026-01-12"), read("2026-01-16")
        prefix = long[long.get_level_values("date") <= pd.Timestamp("2026-01-12")]
        assert len(prefix) == 48
        pd.testing.assert_index_equal(short, prefix)
    finally:
        conn.execute("ROLLBACK")


@pytest.mark.parametrize("first_snapshot", [None, "2026-01-09", "2026-01-16"],
                         ids=["explicit-weekly", "legacy-after-data-start", "missing-snapshot"])
def test_unbounded_with_enough_history(tmp_path, pit_ashare, first_snapshot):
    from factor_synthesis.core.pool_manager import _create_pool_manager
    from factor_synthesis.orchestration.rolling_runner import _load_filtered_factor_panel

    conn, slot, raw, _ = pit_ashare
    store = MarketFactorValueStore(tmp_path / "store")
    _save_panel(store, slot, "1d", raw)
    cfg = {**NO_CACHE, "stock_pool": dict(use_dynamic_pools=True, schedule={"unit": "week"})}

    reads = []

    def load(names, start, end, **kw):
        reads.append(start)
        return load_factor_data(None, "factor_values", names, start, end, config=cfg,
                                slot=slot, factor_values_store=store, **kw)

    synth = SimpleNamespace(config=cfg, logger=LOG, load_factor_data=load)
    method = dict(neutralization=dict(enabled=True, market_cap=False, min_stocks=5),
                  preprocess=dict(ALL="time_series_zscore", _ts_window=2, max_staleness="unbounded"))
    _create_pool_manager.cache_clear()
    conn.execute("BEGIN")
    try:
        if first_snapshot:
            cfg["stock_pool"].pop("schedule")
            cfg["stock_pool"]["rebalance_schedule"] = "weekly"
            conn.execute("DELETE FROM factor_data WHERE date < ?", [first_snapshot])
        left = "2026-01-14" if first_snapshot else "2026-01-07"
        args = dict(
            method="weighted_sum", synthesis_config=method, all_factor_names=FACTORS,
            start_date="2026-01-19", end_date="2026-01-23",
            data_start_date=left, ws_ts_window=2, active_slot=slot, pool_state={"stocks": None})
        if first_snapshot == "2026-01-16":
            with pytest.raises(ValueError, match="No candidate snapshot on 2026-01-14"):
                _load_filtered_factor_panel(synth, **args)
            return
        out = _load_filtered_factor_panel(synth, **args)
    finally:
        conn.execute("ROLLBACK")
        _create_pool_manager.cache_clear()
    assert reads == [left]
    assert len(out.loc[pd.Timestamp("2026-01-19"):]) == 60


def test_pit_backfill_window_is_independent_of_future_reentry(tmp_path, pit_ashare):
    from factor_synthesis.orchestration.rolling_runner import _load_filtered_factor_panel
    from utils.strategy_kernel import time_series_standardize, weighted_score

    conn, slot, raw, _ = pit_ashare
    store = MarketFactorValueStore(tmp_path / "store")
    _save_panel(store, slot, "1d", raw)
    cfg = {**NO_CACHE, "stock_pool": {"use_dynamic_pools": True, "rebalance_schedule": "weekly",
           "filters": [{"field": "is_st", "operator": "==", "value": 0}]}}
    method = {"neutralization": {"enabled": True, "industry": False, "min_stocks": 5},
              "preprocess": {"ALL": "time_series_zscore", "max_staleness": "unbounded", "_ts_window": 2}}

    def load(names, start, end, **kwargs):
        return load_factor_data(None, "factor_values", names, start, end, config=cfg, slot=slot,
                                factor_values_store=store, **kwargs)

    synth = SimpleNamespace(config=cfg, logger=LOG, load_factor_data=load)

    def run(end):
        return _load_filtered_factor_panel(
            synth, method="weighted_sum", synthesis_config=method, all_factor_names=FACTORS,
            start_date="2026-01-19", end_date=end, data_start_date="2026-01-08",
            ws_ts_window=2, active_slot=slot, pool_state={"stocks": None},
        )

    conn.execute("BEGIN")
    try:
        conn.execute("UPDATE factor_data SET is_st=1 WHERE date='2026-01-14' AND stock_code=?", [STOCKS[-1]])
        short, long = run("2026-01-20"), run("2026-01-23")
        pd.testing.assert_frame_equal(short, long.loc[:pd.Timestamp("2026-01-20")], check_exact=True)
        assert (pd.Timestamp("2026-01-22"), STOCKS[-1]) in long.index
        x = STOCKS[-1]
        assert not any(stock == x for _, stock in long.loc["2026-01-15":"2026-01-21"].index)
        short_z, long_z = [
            p.apply(time_series_standardize, args=("time_series_zscore", 2, 2, "unbounded"))
            for p in (short, long)
        ]
        pd.testing.assert_frame_equal(short_z, long_z.loc[:"2026-01-20"], check_exact=True)
        weights = dict.fromkeys(FACTORS, 1)
        pd.testing.assert_series_equal(
            weighted_score(short_z, weights), weighted_score(long_z, weights).loc[:"2026-01-20"],
            check_exact=True,
        )
    finally:
        conn.execute("ROLLBACK")


@pytest.mark.parametrize("day,weights", [(19, {"alpha": 1}), (20, {"alpha": 1, "beta": 1})])
def test_sparse_pit_warmup(tmp_path, pit_ashare, day, weights):
    from factor_synthesis.orchestration.rolling_runner import _load_filtered_factor_panel
    from utils.strategy_kernel import time_series_standardize, weighted_score

    _, slot, raw, _ = pit_ashare
    raw = raw.copy()
    x = STOCKS[-1]
    raw.loc[(slice("2026-01-09", "2026-01-16"), x), "alpha"] = np.nan
    store = MarketFactorValueStore(tmp_path / "store")
    _save_panel(store, slot, "1d", raw)

    def load(names, start, end, **kw):
        return load_factor_data(None, "factor_values", names, start, end, config=NO_CACHE,
                                slot=slot, factor_values_store=store, **kw)

    synth = SimpleNamespace(config=NO_CACHE, logger=LOG, load_factor_data=load)
    cfg = dict(neutralization=dict(enabled=True, market_cap=False, min_stocks=5), weights=weights,
               preprocess=dict(ALL="time_series_zscore", _ts_window=2, max_staleness="unbounded"))

    def score(left, end="2026-01-23"):
        p = _load_filtered_factor_panel(synth, method="weighted_sum", synthesis_config=cfg,
            all_factor_names=FACTORS, start_date=f"2026-01-{day}", end_date=end,
            data_start_date=left, ws_ts_window=2, active_slot=slot, pool_state={"stocks": None})
        z = p[list(weights)].apply(time_series_standardize, args=("time_series_zscore", 2, 2, "unbounded"))
        return z, weighted_score(z, weights)

    full_z, full_score = score(START)
    z, composite = score("2026-01-12")
    key = pd.Timestamp("2026-01-20"), x
    assert np.isfinite(full_z.alpha.loc[key]) and z.alpha.loc[key] == full_z.alpha.loc[key]
    assert composite.loc[key] == pytest.approx(full_score.loc[key], abs=1e-12, rel=0)
    if day == 19:
        short_z, short_score = score("2026-01-12", "2026-01-19")
        pd.testing.assert_frame_equal(short_z.loc["2026-01-19":], z.loc["2026-01-19":"2026-01-19"],
                                      check_exact=True)
        pd.testing.assert_series_equal(short_score.loc["2026-01-19":],
                                       composite.loc["2026-01-19":"2026-01-19"], check_exact=True)
        raw.loc["2026-01-20":] = raw.loc["2026-01-20":] * 100 + 7
        store = MarketFactorValueStore(tmp_path / "future")
        _save_panel(store, slot, "1d", raw)
        future_z, future_score = score("2026-01-12")
        pd.testing.assert_frame_equal(short_z.loc["2026-01-19":],
                                      future_z.loc["2026-01-19":"2026-01-19"], check_exact=True)
        pd.testing.assert_series_equal(short_score.loc["2026-01-19":],
                                       future_score.loc["2026-01-19":"2026-01-19"], check_exact=True)

@pytest.mark.parametrize("left,gap,weekly,fill,window,minimum", [
    ("2026-01-10", "2026-01-12", False, "drop", 2, 2),
    ("2026-01-12", "2026-01-14", True, "drop", 2, 2),
    ("2026-01-12", "2026-01-12", False, "ffill", 2, 2),
    ("2026-01-13", None, False, "drop", 6, 2),
])
def test_warmup_shift_boundary(tmp_path, pit_ashare, left, gap, weekly, fill, window, minimum):
    from factor_synthesis.orchestration.rolling_runner import _load_filtered_factor_panel
    from utils.strategy_kernel import time_series_standardize
    _, slot, raw, _ = pit_ashare
    raw, x = raw.copy(), STOCKS[-1]
    if gap is not None:
        raw.loc[(slice(gap, "2026-01-16"), x), "alpha"] = np.nan
    store = MarketFactorValueStore(tmp_path / "store")
    _save_panel(store, slot, "1d", raw)
    cfg = dict(NO_CACHE, missing_data_strategy=fill)
    if weekly:
        cfg["stock_pool"] = dict(use_dynamic_pools=True, schedule=dict(unit="week", include_previous=False))
    def load(names, a, b, **kw):
        return load_factor_data(None, "factor_values", names, a, b, config=cfg, slot=slot, factor_values_store=store, **kw)
    synth = SimpleNamespace(config=cfg, logger=LOG, load_factor_data=load)
    m = dict(weights={"alpha": 1}, neutralization=dict(enabled=True, market_cap=False, min_stocks=5),
             preprocess=dict(ALL="time_series_zscore", _ts_window=window, _ts_min_periods=minimum, max_staleness="unbounded"))
    def score(d):
        p = _load_filtered_factor_panel(synth, method="weighted_sum", synthesis_config=m, all_factor_names=FACTORS,
            start_date="2026-01-19", end_date="2026-01-23", data_start_date=d, ws_ts_window=window, active_slot=slot, pool_state={"stocks": None})
        date = "2026-01-19" if gap is None else "2026-01-20"
        return time_series_standardize(p.alpha, "time_series_zscore", window, minimum, "unbounded").loc[(pd.Timestamp(date), x)]
    assert score(left) == score(START)


@pytest.mark.parametrize("window", [2, 6])
def test_warmup_ffill_eval_prefix(tmp_path, pit_ashare, window):
    from factor_synthesis.orchestration.rolling_runner import _load_filtered_factor_panel
    from utils.strategy_kernel import time_series_standardize

    _, slot, raw, _ = pit_ashare
    raw, x = raw.copy(), STOCKS[-1]
    raw.loc[(slice("2026-01-12", "2026-01-16"), x), "alpha"] = np.nan
    store = MarketFactorValueStore(tmp_path / "store")
    _save_panel(store, slot, "1d", raw)
    synth, captured = _synthetic_orchestrator(tmp_path)
    synth.config["missing_data_strategy"] = "ffill"
    synth.load_factor_data = lambda names, a, b, **kw: load_factor_data(
        None, "factor_values", names, a, b, config=synth.config, slot=slot, factor_values_store=store, **kw)
    method = dict(weights={"alpha": 1}, neutralization=dict(enabled=True, market_cap=False, min_stocks=5),
                  factor_group="all", start_date="2026-01-19", end_date="2026-01-23",
                  preprocess=dict(ALL="time_series_zscore", _ts_window=window, max_staleness="unbounded"))

    def score(left, end="2026-01-23"):
        panel = _load_filtered_factor_panel(
            synth, method="weighted_sum", synthesis_config=method, all_factor_names=FACTORS,
            start_date=method["start_date"], end_date=end, data_start_date=left,
            ws_ts_window=window, active_slot=slot, pool_state={"stocks": None})
        run_weighted_sum_synthesis(synth, "warmup", method, panel, slot=slot)
        alpha = time_series_standardize(panel.alpha, "time_series_zscore", window, window, "unbounded")
        return alpha.xs(x, level=1).loc["2026-01-19":], captured["composite_warmup"]

    (full, full_scores), (actual, actual_scores) = score(START), score("2026-01-12")
    assert np.isfinite(full.iloc[0]) and full.loc["2026-01-20"] == 0
    assert len(actual_scores) == len(full_scores) == 60
    pd.testing.assert_series_equal(actual, full, check_exact=True)
    pd.testing.assert_series_equal(score("2026-01-12", "2026-01-19")[0], full.iloc[:1], check_exact=True)
    pd.testing.assert_series_equal(actual_scores, full_scores, check_exact=True)


def test_ffill_weekly_pool_prefix(tmp_path, pit_ashare):
    from factor_synthesis.orchestration.rolling_runner import _load_filtered_factor_panel
    _, slot, raw, _ = pit_ashare
    store = MarketFactorValueStore(tmp_path / "store")
    _save_panel(store, slot, "1d", raw)
    synth, captured = _synthetic_orchestrator(tmp_path)
    synth.config.update(missing_data_strategy="ffill", ffill_limit=1,
        stock_pool=dict(use_dynamic_pools=True, schedule=dict(unit="week", include_previous=False)))
    synth.load_factor_data = lambda names, a, b, **kw: load_factor_data(
        None, "factor_values", names, a, b, config=synth.config, slot=slot, factor_values_store=store, **kw)
    m = dict(weights={"alpha": 1}, factor_group="all", start_date="2026-01-19", end_date="2026-01-23",
             neutralization=dict(enabled=True, market_cap=False, min_stocks=5),
             preprocess=dict(ALL="time_series_zscore", _ts_window=2, max_staleness="unbounded"))
    def score(left):
        p = _load_filtered_factor_panel(synth, method="weighted_sum", synthesis_config=m,
            all_factor_names=FACTORS, start_date=m["start_date"], end_date=m["end_date"],
            data_start_date=left, ws_ts_window=2, active_slot=slot, pool_state={"stocks": None})
        run_weighted_sum_synthesis(synth, "warmup", m, p, slot=slot)
        return captured["composite_warmup"]
    full, short = score(START), score("2026-01-19")
    assert len(full) == len(short) == 60
    pd.testing.assert_series_equal(short, full, check_exact=True)


@pytest.mark.parametrize("left", ["2026-01-19", "2026-01-23"])
def test_ffill_weekly_grid_prefix(tmp_path, ashare, left):
    _, slot, _, _ = ashare
    raw = _inputs(slot, "1w", STOCKS[:2])
    dates, x = raw.index.levels[0], STOCKS[0]
    raw.loc[(dates[0], x), "alpha"] = 42.
    raw.loc[(dates[1], x), "alpha"] = np.nan
    store = MarketFactorValueStore(tmp_path / "store")
    _save_panel(store, slot, "1w", raw)
    cfg = dict(NO_CACHE, missing_data_strategy="ffill", ffill_limit=1)
    def read(a):
        return load_factor_data(None, "factor_values", FACTORS, a, END, config=cfg,
                                slot=slot, frequency="1w", factor_values_store=store)
    full, short = read(START).loc[dates[2]:], read(left)
    assert full.loc[(dates[2], x), "alpha"] == 42.
    pd.testing.assert_frame_equal(short, full, check_exact=True)


@pytest.mark.parametrize("left", ["2026-01-19", "2026-01-23"])
@pytest.mark.parametrize("pause_day", ["2026-01-13", "2026-01-20"], ids=["during-fill", "during-shift"])
def test_ffill_weekly_midweek_pause(tmp_path, pit_ashare, left, pause_day):
    conn, slot, _, _ = pit_ashare
    x, y = STOCKS[:2]
    raw = _inputs(slot, "1w", [x, y])
    dates = raw.index.levels[0]
    raw.loc[dates[0], "alpha"] = 73.
    raw.loc[dates[1], "alpha"] = np.nan
    conn.execute("UPDATE price_data_daily SET paused=1 WHERE stock_code=? AND date=?", [x, pause_day])
    store = MarketFactorValueStore(tmp_path / "store")
    _save_panel(store, slot, "1w", raw)
    cfg = dict(NO_CACHE, missing_data_strategy="ffill", ffill_limit=1)
    neu = dict(enabled=True, market_cap=False, industry=False, _winsorize_percentile=0)
    def read(a):
        return load_factor_data(None, "factor_values", FACTORS, a, END, config=cfg, slot=slot,
            frequency="1w", factor_values_store=store, neutralization_config=neu)
    short = read(left)
    if pause_day == "2026-01-13":
        assert pd.isna(short.loc[(dates[2], x), "alpha"])
    else:
        assert (dates[2], x) not in short.index
    assert short.loc[(dates[2], y), "alpha"] == 73.
    pd.testing.assert_frame_equal(short, read(START).loc[dates[2]:], check_exact=True)
    assert short.loc[(dates[3], x), "alpha"] == raw.loc[(dates[2], x), "alpha"]


@pytest.mark.parametrize("left,seed,paused,expected", [
    ("2026-01-12", "2026-01-08", False, True),
    ("2026-01-12", "2026-01-07", False, False),
    ("2026-01-12", "2026-01-07", True, False),
    ("2026-01-07", START, False, True),
], ids=["limit", "expired", "reentry", "calendar-start"])
def test_ffill_seed_matches_full_read(tmp_path, pit_ashare, left, seed, paused, expected):
    conn, slot, raw, _ = pit_ashare
    x = STOCKS[-1]
    raw.loc[(slice(None), x), "alpha"] = np.nan
    raw.loc[(pd.Timestamp(seed), x), "alpha"] = 0.25
    if paused:
        conn.execute("UPDATE price_data_daily SET paused = 1 WHERE stock_code = ? AND date = '2026-01-09'", [x])
    store = MarketFactorValueStore(tmp_path / "store")
    _save_panel(store, slot, "1d", raw)
    cfg = dict(NO_CACHE, missing_data_strategy="ffill", ffill_limit=3 if paused else 2)

    def read(start):
        return load_factor_data(
            None, "factor_values", FACTORS, start, "2026-01-16", config=cfg, slot=slot,
            factor_values_store=store, neutralization_config={"enabled": True, "market_cap": False, "min_stocks": 5},
        )

    full, actual = read(START).loc[left:], read(left)
    pd.testing.assert_frame_equal(actual, full, check_exact=True)
    # T−1 uses the signal on the read start for the following trade date.
    next_day = slot.calendar.sessions(left, "2026-01-16")[1]
    assert bool(pd.notna(actual.loc[(next_day, x), "alpha"])) == expected


@pytest.mark.parametrize("pit_ashare", ["DATE", "VARCHAR"], indirect=True)
def test_ffill_seed_starts_at_first_effective_pool(tmp_path, pit_ashare):
    from factor_synthesis.core.pool_manager import earliest_neutralization_pool_date

    conn, slot, raw, _ = pit_ashare
    conn.execute("DELETE FROM factor_data WHERE date < '2026-01-09'")
    cfg = dict(NO_CACHE, missing_data_strategy="ffill",
               stock_pool=dict(use_dynamic_pools=True, rebalance_schedule="weekly"))
    store = MarketFactorValueStore(tmp_path / "store")
    _save_panel(store, slot, "1d", raw)

    def load(start):
        return load_factor_data(
            None, "factor_values", FACTORS, start, "2026-01-23", config=cfg, slot=slot,
            factor_values_store=store, neutralization_config={"enabled": True, "market_cap": False, "min_stocks": 5},
        )

    # Jan 7 has no snapshot. Jan 14 is the first usable weekly rebalance.
    assert earliest_neutralization_pool_date(conn, cfg, "price_data_daily", "2026-01-14") is None
    assert earliest_neutralization_pool_date(conn, cfg, "price_data_daily", "2026-01-16") == "2026-01-14"
    full, short = load("2026-01-14"), load("2026-01-16")
    assert short.index.get_level_values("date").min() == pd.Timestamp("2026-01-16")
    pd.testing.assert_frame_equal(short, full.loc["2026-01-16":], check_exact=True)


@pytest.mark.parametrize("neutralize", [False, True], ids=["raw", "pit"])
def test_ffill_cache_crops_each_request(tmp_path, pit_ashare, neutralize):
    _, slot, raw, _ = pit_ashare
    store = MarketFactorValueStore(tmp_path / "store")
    _save_panel(store, slot, "1d", raw)
    cfg = dict(NO_CACHE, cache_settings={"cache_dir": str(tmp_path / "cache")})
    memory = PreloadedFactorPanelCache()
    left, end = "2026-01-12", "2026-01-16"

    def load(start, fill):
        return load_factor_data(
            None, "factor_values", FACTORS, start, end, config=cfg | {"missing_data_strategy": fill},
            slot=slot, factor_values_store=store, panel_cache=memory,
            neutralization_config={"enabled": neutralize, "market_cap": False, "industry": False,
                                   "_winsorize_percentile": 0.0},
        )

    full = load(START, "ffill")
    short = load(left, "ffill")
    pd.testing.assert_frame_equal(short, full.loc[left:], check_exact=True)
    memory.clear()
    pd.testing.assert_frame_equal(load(left, "ffill"), short, check_exact=True)
    expected_drop = raw.loc[left:end].unstack("stock_code").shift(1).stack(future_stack=True).dropna(how="all")
    pd.testing.assert_frame_equal(load(left, "drop"), expected_drop, check_exact=True)


@pytest.mark.parametrize("dynamic,live,check", [
    (True, False, "prefix"), (True, False, "cache"), (False, False, None), (True, True, None),
], ids=["dynamic-prefix", "dynamic-cache", "static", "neutralized"])
def test_ffill_seed_does_not_cross_dynamic_pool_reentry(tmp_path, dynamic, live, check):
    from calendar_test_support import seed_calendar
    from factor_synthesis.core.pool_manager import _create_pool_manager
    from factor_synthesis.orchestration.rolling_runner import _load_filtered_factor_panel

    left, end = "2026-02-09", "2026-02-13"
    x = STOCKS[0]
    with _ashare_inputs(end=end) as (conn, slot, raw, _):
        seed_calendar(conn, START, "2026-02-15")
        conn.execute("ALTER TABLE price_data_daily ADD COLUMN paused INTEGER DEFAULT 0")
        conn.execute("ALTER TABLE factor_data ADD COLUMN is_new_stock BOOLEAN DEFAULT false")
        conn.execute("ALTER TABLE factor_data ADD COLUMN is_st INTEGER DEFAULT 0")
        conn.execute("UPDATE factor_data SET is_st=1 WHERE stock_code=? AND date BETWEEN '2026-01-13' AND '2026-01-14'", [x])
        raw = raw.loc[(slice(None), STOCKS[:6]), ["alpha"]].copy()
        raw.loc[(slice(None), x), "alpha"] = np.nan
        raw.loc[("2026-01-07", x), "alpha"] = 888.
        raw.loc[(slice("2026-02-10", None), x), "alpha"] = 1.
        store = MarketFactorValueStore(tmp_path / "store")
        _save_panel(store, slot, "1d", raw, end=end)
        cfg = {
            **NO_CACHE, "missing_data_strategy": "ffill", "ffill_limit": 30,
            "cache_settings": {"cache_dir": str(tmp_path / "cache")},
            "stock_pool": {"use_dynamic_pools": dynamic, "rebalance_schedule": "weekly",
                           "filters": [{"field": "is_st", "operator": "==", "value": 0}]},
        }

        def load_panel(names, start, stop, **kwargs):
            return load_factor_data(
                None, "factor_values", names, start, stop, config=cfg, slot=slot,
                factor_values_store=store, **kwargs,
            )

        synth = SimpleNamespace(config=cfg, load_factor_data=load_panel)
        if not dynamic:
            synth._apply_dynamic_stock_pool_filter = lambda frame, **kwargs: frame
        method_config = {"neutralization": {"enabled": live, "market_cap": False, "industry": False,
                                           "_winsorize_percentile": 0.0}}

        def load(start, stop=end):
            return _load_filtered_factor_panel(
                synth, method="weighted_sum", synthesis_config=method_config, all_factor_names=["alpha"],
                start_date=start, end_date=stop, data_start_date=start, ws_ts_window=None,
                active_slot=slot, pool_state={"stocks": None},
            )

        result = load(left)
        expected_dates = slot.calendar.sessions("2026-02-11" if dynamic else left, end)
        expected_values = [1., 1., 1.] if dynamic else [888., 888., 1., 1., 1.]
        series = result.xs(x, level="stock_code")["alpha"]
        assert series.index.tolist() == expected_dates.tolist()
        assert series.tolist() == expected_values
        if check == "prefix":
            for start in ("2026-01-26", "2026-02-02"):
                pd.testing.assert_frame_equal(load(start).loc[left:], result, check_exact=True)
            cutoff = "2026-02-11"
            prefix = load(left, cutoff)
            pd.testing.assert_frame_equal(prefix, result.loc[:cutoff], check_exact=True)
            future = raw.copy()
            future.loc["2026-02-12":] = future.loc["2026-02-12":] * 100 + 7
            store = MarketFactorValueStore(tmp_path / "future")
            _save_panel(store, slot, "1d", future, end=end)
            pd.testing.assert_frame_equal(
                strip_pandas_attrs(load(left).loc[:cutoff]), strip_pandas_attrs(prefix), check_exact=True,
            )
        elif check == "cache":
            pd.testing.assert_frame_equal(load(left), result, check_exact=True)
            # Recompute pool snapshots to exercise the processed Parquet key with the same stock union.
            conn.execute("UPDATE factor_data SET is_st=0 WHERE stock_code=?", [x])
            _create_pool_manager.cache_clear()
            assert load(left).xs(x, level="stock_code")["alpha"].tolist() == [888., 888., 1., 1., 1.]


@pytest.mark.parametrize("staleness,start,gap_start,gap_end,expected,fill", [
    ("unbounded", "2026-03-06", "2026-01-08", "2026-03-05", "finite", "drop"),
    ("unbounded", "2026-03-09", "2026-02-09", "2026-03-06", "finite", "drop"),
    ("unbounded", "2026-03-09", "2026-02-09", "2026-03-06", "finite", "ffill"),
    (30, "2026-03-06", "2026-02-02", "2026-03-05", "finite", "drop"),
    (30, "2026-03-06", "2026-01-08", "2026-03-05", "missing", "drop"),
], ids=["auto-window", "auto-window-weekend", "auto-window-ffill", "within-staleness", "beyond-staleness"])
def test_long_sparse_pit_warmup(tmp_path, staleness, start, gap_start, gap_end, expected, fill):
    from calendar_test_support import seed_calendar
    from factor_synthesis.orchestration.rolling_runner import _load_filtered_factor_panel, _resolve_data_window
    from utils.strategy_kernel import time_series_standardize

    end = "2026-03-13"
    synth, captured = _synthetic_orchestrator(tmp_path)
    cfg = synth.config
    cfg.update(analysis_period={"start_date": start, "end_date": end}, missing_data_strategy=fill)
    method = dict(neutralization=dict(enabled=True, market_cap=False, min_stocks=5), weights={"alpha": 1},
                  factor_group="all", preprocess=dict(ALL="time_series_zscore", _ts_window=2, max_staleness=staleness))
    x = STOCKS[-1]
    with _ashare_inputs(end=end) as (conn, slot, raw, _):
        seed_calendar(conn, START, end)
        conn.execute("ALTER TABLE price_data_daily ADD COLUMN paused INTEGER DEFAULT 0")
        conn.execute("ALTER TABLE factor_data ADD COLUMN is_st INTEGER DEFAULT 0")
        conn.execute("ALTER TABLE factor_data ADD COLUMN is_new_stock BOOLEAN DEFAULT false")
        raw.loc[(slice(gap_start, gap_end), x), "alpha"] = np.nan
        store = MarketFactorValueStore(tmp_path / "store")
        _save_panel(store, slot, "1d", raw, end=end)

        def load(names, left, right, **kw):
            return load_factor_data(None, "factor_values", names, left, right, config=cfg,
                                    slot=slot, factor_values_store=store, **kw)

        synth.load_factor_data = load
        synth._get_slot = lambda: slot
        synth._use_slot_feeds = lambda: True
        _, window, auto_left, _ = _resolve_data_window(synth, "weighted_sum", method, FACTORS, start)
        if staleness == "unbounded":
            assert auto_left == ("2026-02-07" if start == "2026-03-09" else "2026-02-04")
        else:
            auto_left = "2026-02-04"  # Force the finite backfill path with a short initial read.

        def score(left, right=end):
            panel = _load_filtered_factor_panel(
                synth, method="weighted_sum", synthesis_config=method, all_factor_names=FACTORS,
                start_date=start, end_date=right, data_start_date=left, ws_ts_window=window,
                active_slot=slot, pool_state={"stocks": None})
            alpha = time_series_standardize(
                panel.alpha, "time_series_zscore", window, window, staleness,
                trading_dates=slot.calendar.sessions(START, right),
            ).xs(x, level="stock_code").loc[start:]
            if fill == "ffill":
                run_weighted_sum_synthesis(synth, "warmup", method, panel, slot=slot)
                return alpha, captured["composite_warmup"]
            return alpha

        full = score(START)
        actual = score(auto_left)
        if fill == "ffill":
            full_alpha, full_composite = full
            actual_alpha, actual_composite = actual
            short_alpha, short_composite = score(auto_left, start)
            assert len(actual_composite) == len(full_composite) == 60
            pd.testing.assert_series_equal(actual_alpha, full_alpha, check_exact=True)
            pd.testing.assert_series_equal(actual_composite, full_composite, check_exact=True)
            pd.testing.assert_series_equal(short_alpha, full_alpha.loc[:start], check_exact=True)
            pd.testing.assert_series_equal(short_composite, full_composite.loc[:start], check_exact=True)
            assert short_composite.loc[(pd.Timestamp(start), x)] == 0
            return
        first = slot.calendar.sessions(start, end)[1]
        if expected == "finite":
            assert np.isfinite(full.loc[first])
        else:
            assert pd.isna(full.loc[first])
        pd.testing.assert_series_equal(actual, full, check_exact=True)


def test_unbounded_weekly_without_prior_pool(tmp_path, pit_ashare):
    from factor_synthesis.orchestration.rolling_runner import _load_filtered_factor_panel
    from utils.strategy_kernel import time_series_standardize

    _, slot, raw, _ = pit_ashare
    x = STOCKS[-1]
    raw = raw.copy()
    raw.loc[(slice("2026-01-12", "2026-01-16"), x), "alpha"] = np.nan
    store = MarketFactorValueStore(tmp_path / "store")
    _save_panel(store, slot, "1d", raw)
    cfg = {**NO_CACHE, "stock_pool": dict(use_dynamic_pools=True,
           schedule=dict(unit="week", include_previous=False))}
    reads = []

    def load(names, left, end, **kw):
        reads.append(left)
        return load_factor_data(None, "factor_values", names, left, end, config=cfg,
                                slot=slot, factor_values_store=store, **kw)

    synth = SimpleNamespace(config=cfg, logger=LOG, load_factor_data=load)
    method = dict(neutralization=dict(enabled=True, market_cap=False, min_stocks=5), weights={"alpha": 1},
                  preprocess=dict(ALL="time_series_zscore", _ts_window=2, max_staleness="none"))

    def score(left):
        panel = _load_filtered_factor_panel(
            synth, method="weighted_sum", synthesis_config=method, all_factor_names=FACTORS,
            start_date="2026-01-19", end_date="2026-01-23", data_start_date=left,
            ws_ts_window=2, active_slot=slot, pool_state={"stocks": None})
        return time_series_standardize(panel.alpha, "time_series_zscore", 2, 2, "none").xs(
            x, level="stock_code").loc["2026-01-19":]

    actual, full = score("2026-01-14"), score(START)
    assert reads == ["2026-01-14", "2026-01-07", START]
    assert np.isfinite(actual.loc["2026-01-20"])
    pd.testing.assert_series_equal(actual, full, check_exact=True)


def test_pit_sector_switch(pit_ashare):
    conn, slot, raw, _ = pit_ashare
    raw = raw.copy()
    raw["alpha"] = np.tile(np.arange(12.), len(raw) // 12)
    conn.execute("BEGIN")
    try:
        conn.execute("""UPDATE industry_membership SET sw_l1_code=CASE
            WHEN date >= '2026-01-13' THEN 'B'
            WHEN stock_code<=? OR (stock_code=? AND date<'2026-01-09')
            THEN '801020' ELSE 'B' END""", [STOCKS[4], STOCKS[-1]])
        out = neutralize_market_features(raw, {"market_cap": False, "min_stocks": 5}, slot=slot,
            start_date=START, end_date=END, lag_exposures=False,
            sample_mask=np.ones(len(raw), dtype=bool))
        x = out.xs(STOCKS[-1], level="stock_code").alpha
        np.testing.assert_allclose(x.iloc[[2, 5, 6]], [7.5, 3., 5.5], rtol=0, atol=1e-12)
    finally:
        conn.execute("ROLLBACK")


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




def _seed_intraday_stock_status(conn, days, stocks):
    keys = pd.MultiIndex.from_product([days, stocks], names=["date", "stock_code"]).to_frame(index=False)
    conn.execute("""CREATE TABLE price_data_daily AS SELECT date::DATE AS date, stock_code,
                 0 AS paused, false AS is_st, false AS is_new_stock FROM keys""")


def test_ashare_5min_market_cap_availability_and_neutralization(tmp_path):
    from factor_synthesis.core.pool_manager import MARKET_CAP_FEATURE, aligned_aux_feature

    start, end = "2026-01-05", "2026-01-07"
    stocks = STOCKS[:8]
    with duckdb.connect(config={"threads": 1}) as conn:
        declare_market_db(conn, 'cn_equity')
        slot = build_jq_ashare_local(conn, start=start, end=end)
        days = slot.calendar.sessions(start, end)
        _seed_intraday_stock_status(conn, days, stocks)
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
            neutralization_config={"enabled": True, "on_missing_aux": "error", "min_stocks": 5},
        )
        # Jan 6 bar 1 receives bar 0 residuals using the published Jan 5 cap.
        cap = 20.0 + np.arange(len(stocks)) / 4
        clipped = np.clip(cap, *np.quantile(cap, [0.025, 0.975]))
        design = np.column_stack([np.ones(len(stocks)), cap])
        residual = clipped - design @ np.linalg.lstsq(design, clipped, rcond=None)[0]
        np.testing.assert_allclose(neutral.loc[jan6_bars[1], "alpha"], residual, rtol=0, atol=1e-12)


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
        _seed_intraday_stock_status(conn, days, stocks)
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
            {"enabled": True, "industry": False, "on_missing_aux": "skip", "min_stocks": 5},
            {"enabled": True, "industry": True, "on_missing_aux": "skip", "min_stocks": 5},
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
                expected = np.array([20.0 + stock_offset[stock] for stock in stocks])
                expected = np.clip(expected, *np.quantile(expected, [0.025, 0.975]))
                np.testing.assert_allclose(
                    narrow.loc[jan7_bars[1], "alpha"], expected, rtol=0, atol=1e-12,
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
            "performance_evaluation": {"top_k_strategy": {"holding_period": 1, "rebalance_freq": "daily"}},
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
