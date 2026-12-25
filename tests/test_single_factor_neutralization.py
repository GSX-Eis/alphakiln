"""Unit and invariant tests for single-factor 4-mode cross-sectional neutralization (I1, I4)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from factor_synthesis.core.single_factor_neutralization import (
    NEUTRALIZATION_MODES, _PreloadedAuxSlot, _align_industry_snapshots,
    build_neutralization_metadata, generate_neutralized_variants, validate_neutralization_modes,
)
from factor_synthesis.core.factor_ops import neutralize_market_features, winsorize_neutralization_sample


def _make_panel(n_days: int = 10, n_stocks: int = 20, seed: int = 42):
    rng = np.random.default_rng(seed)
    dates, stocks = pd.bdate_range("2024-01-02", periods=n_days), [f"{i + 1:06d}.XSHE" for i in range(n_stocks)]
    caps = 20.0 + rng.normal(0.0, 1.2, size=(n_days, n_stocks))
    vals = rng.normal(0.0, 1.0, size=(n_days, n_stocks)) + 0.6 * (caps - 20.0)
    vals[0, 0], vals[0, 1] = 500.0, -500.0
    base_ind = (["IND_A"] * 6 + ["IND_B"] * 6 + ["IND_C"] * 2 + ["IND_D"] * 2 + [np.nan, None, "IND_A", "IND_B"])[:n_stocks]
    factor_df = pd.DataFrame(vals, index=dates, columns=stocks, dtype=float)
    cap_df = pd.DataFrame(caps, index=dates, columns=stocks, dtype=float)
    ind_df = pd.DataFrame([base_ind[:] for _ in range(n_days)], index=dates, columns=stocks, dtype=object)
    pool_mask = pd.DataFrame(True, index=dates, columns=stocks, dtype=bool)
    pool_mask.iloc[2, 5] = False
    tradable = pd.MultiIndex.from_tuples(
        [(d, s) for di, d in enumerate(dates) for si, s in enumerate(stocks) if not (di == 1 and si == 4)],
        names=["date", "stock_code"],
    )
    return factor_df, cap_df, ind_df, pool_mask, tradable


def _reference_factor_ops(factor_df, cap_df, ind_df, pool_mask, tradable, *, mode, winsorize_method):
    trad_set = set(tradable)
    mask = pool_mask.copy()
    for di, d in enumerate(factor_df.index):
        for si, s in enumerate(factor_df.columns):
            if (d, s) not in trad_set:
                mask.iat[di, si] = False
    raw = factor_df.where(mask)
    if mode == "raw":
        return raw
    rows = raw.stack(future_stack=True).dropna()
    rows.index = rows.index.set_names(["date", "stock_code"])
    long_df = pd.DataFrame({"factor": rows.to_numpy(dtype=float)}, index=rows.index)
    cfg = {
        "winsorize_method": winsorize_method, "_winsorize_percentile": 0.025, "mad_n": 3.0,
        "min_group": 5, "industry_missing": "unknown", "min_stocks": 5,
        "market_cap": mode in ("market_cap", "both"), "industry": mode in ("industry", "both"),
    }
    clipped = winsorize_neutralization_sample(long_df, np.ones(len(long_df), dtype=bool), cfg)
    slot = _PreloadedAuxSlot(factor_df.index, cap_df, _align_industry_snapshots(ind_df, factor_df.index, factor_df.columns))
    neu = neutralize_market_features(
        clipped, cfg, slot=slot, frequency="1d",  # type: ignore[arg-type]
        start_date=factor_df.index.min().strftime("%Y-%m-%d"), end_date=factor_df.index.max().strftime("%Y-%m-%d"),
        lag_exposures=False,
    )
    return neu["factor"].unstack().reindex(index=factor_df.index, columns=factor_df.columns)


@pytest.mark.parametrize("winsorize_method", ["quantile", "mad"])
def test_oracle_parity_with_factor_ops(winsorize_method: str) -> None:
    """Oracle: 4 modes match direct factor_ops calls within 1e-10 with identical NaN masks."""
    factor_df, cap_df, ind_df, pool_mask, tradable = _make_panel()
    variants = generate_neutralized_variants(
        factor_df, pool_mask=pool_mask, tradable_rows=tradable, market_cap_wide=cap_df, industry_wide=ind_df,
        winsorize_method=winsorize_method, min_group=5, industry_missing="unknown", min_stocks=5,
    )
    assert tuple(variants.keys()) == NEUTRALIZATION_MODES
    for mode in NEUTRALIZATION_MODES:
        ref = _reference_factor_ops(factor_df, cap_df, ind_df, pool_mask, tradable, mode=mode, winsorize_method=winsorize_method)
        pd.testing.assert_frame_equal(variants[mode].isna(), ref.isna())
        np.testing.assert_allclose(variants[mode].to_numpy(), ref.to_numpy(), rtol=0.0, atol=1e-10, equal_nan=True)


def test_i1_prefix_truncation_and_future_perturbation_and_no_double_lag() -> None:
    """I1-a/I1-b: Prefix truncation, extreme future mutations, and t-1 exposure isolation."""
    factor_df, cap_df, ind_df, pool_mask, tradable = _make_panel(n_days=12, n_stocks=20, seed=7)
    cutoff, cutoff_date = 6, factor_df.index[5]
    kw = dict(winsorize_method="quantile", min_group=5, industry_missing="unknown", min_stocks=5)
    full = generate_neutralized_variants(factor_df, pool_mask=pool_mask, tradable_rows=tradable, market_cap_wide=cap_df, industry_wide=ind_df, **kw)
    trunc_trad = tradable[tradable.get_level_values(0) <= cutoff_date]
    trunc = generate_neutralized_variants(factor_df.iloc[:cutoff], pool_mask=pool_mask.iloc[:cutoff], tradable_rows=trunc_trad, market_cap_wide=cap_df.iloc[:cutoff], industry_wide=ind_df.iloc[:cutoff], **kw)
    f_mut, c_mut, i_mut = factor_df.copy(), cap_df.copy(), ind_df.copy()
    f_mut.iloc[cutoff:], c_mut.iloc[cutoff:], i_mut.iloc[cutoff:] = 1e6, -100.0, "FUTURE_IND"
    perturbed = generate_neutralized_variants(f_mut, pool_mask=pool_mask, tradable_rows=trunc_trad, market_cap_wide=c_mut, industry_wide=i_mut, **kw)
    for mode in NEUTRALIZATION_MODES:
        pd.testing.assert_frame_equal(full[mode].iloc[:cutoff], trunc[mode])
        pd.testing.assert_frame_equal(full[mode].iloc[:cutoff], perturbed[mode].iloc[:cutoff])
    c_lag = cap_df.copy()
    c_lag.iloc[3] = c_lag.iloc[3].to_numpy()[::-1] + np.linspace(-3.0, 3.0, c_lag.shape[1])
    lag_mut = generate_neutralized_variants(factor_df, pool_mask=pool_mask, tradable_rows=tradable, market_cap_wide=c_lag, industry_wide=ind_df, modes=("market_cap", "both"), **kw)
    for mode in ("market_cap", "both"):
        pd.testing.assert_series_equal(full[mode].iloc[4], lag_mut[mode].iloc[4])
        assert not np.allclose(full[mode].iloc[3], lag_mut[mode].iloc[3], equal_nan=True)


def test_i4_pool_reentry_temporal_continuity_and_control_invariants() -> None:
    """I4 + Control: Exit/reentry stays NaN while out, matches stateless reference on reentry; valid subset holds."""
    factor_df, cap_df, ind_df, pool_mask, _ = _make_panel(n_days=15, n_stocks=20, seed=11)
    stock_a = factor_df.columns[0]
    pool_mask[:], pool_mask.iloc[5:8, 0] = True, False
    tradable = pd.MultiIndex.from_tuples(
        [(d, s) for di, d in enumerate(factor_df.index) for si, s in enumerate(factor_df.columns) if not (si == 0 and 7 <= di <= 9)],
        names=["date", "stock_code"],
    )
    got = generate_neutralized_variants(factor_df, pool_mask=pool_mask, tradable_rows=tradable, market_cap_wide=cap_df, industry_wide=ind_df, min_stocks=5)
    for mode in NEUTRALIZATION_MODES:
        assert got[mode][stock_a].iloc[5:10].isna().all()
        assert got[mode][stock_a].iloc[10:15].notna().all()
        if mode != "raw":
            assert (got[mode].notna() & got["raw"].isna()).sum().sum() == 0
    d10 = factor_df.index[10]
    single = generate_neutralized_variants(
        factor_df.iloc[[10]], pool_mask=pool_mask.iloc[[10]], tradable_rows=tradable[tradable.get_level_values(0) == d10],
        market_cap_wide=cap_df.iloc[[10]], industry_wide=ind_df.iloc[[10]], min_stocks=5,
    )
    for mode in NEUTRALIZATION_MODES:
        pd.testing.assert_frame_equal(got[mode].iloc[[10]], single[mode])
    sparse = pd.DataFrame([["IND_A"] * 10 + ["IND_B"] * 10, ["IND_A"] * 9 + [np.nan] + ["IND_B"] * 10], index=[factor_df.index[0], factor_df.index[6]], columns=factor_df.columns, dtype=object)
    aligned = _align_industry_snapshots(sparse, factor_df.index, factor_df.columns)
    assert aligned is not None and aligned.iloc[5, 9] == "IND_A" and pd.isna(aligned.iloc[6, 9])


@pytest.mark.parametrize("case", ["below_min_stocks", "all_missing_industry", "empty_input"])
def test_edge_cases_and_metadata_helpers(case: str) -> None:
    """Edge: <min_stocks, all-missing industry, empty frame preserve unified grid without unhandled errors."""
    factor_df, cap_df, ind_df, pool_mask, tradable = _make_panel(n_days=5, n_stocks=10, seed=19)
    if case == "below_min_stocks":
        out = generate_neutralized_variants(factor_df, pool_mask=pool_mask, tradable_rows=tradable, market_cap_wide=cap_df, industry_wide=ind_df, min_stocks=50)
    elif case == "all_missing_industry":
        ind_df.loc[:, :] = np.nan
        out = generate_neutralized_variants(factor_df, pool_mask=pool_mask, tradable_rows=tradable, market_cap_wide=cap_df, industry_wide=ind_df, min_stocks=5)
    else:
        out = generate_neutralized_variants(factor_df.iloc[:0], modes=("both", "raw"))
        assert tuple(out.keys()) == ("raw", "both")
    if case == "all_missing_industry":
        for frame in out.values(): assert frame.columns.equals(factor_df.columns) and frame.index.equals(factor_df.index)
        assert np.allclose(out["industry"].dropna(how="all").mean(axis=1), 0.0, atol=1e-10)
    else:
        for frame in out.values(): assert frame.columns.equals(factor_df.columns) and (frame.empty if case == "empty_input" else frame.index.equals(factor_df.index))
    assert validate_neutralization_modes(["both", "raw", "both"]) == ("raw", "both")
    with pytest.raises(ValueError): validate_neutralization_modes("raw")
    meta = build_neutralization_metadata("both", winsorize_method="mad", exposure_revision="abc123")
    assert meta == {"mode": "both", "winsorize_method": "mad", "winsorize_percentile": None, "mad_n": 3.0, "min_group": 5, "industry_missing": "unknown", "min_stocks": 100, "sample_scope": "pool_intersect_tradable", "lag_exposures": False, "exposure_revision": "abc123"}
    raw_meta = build_neutralization_metadata("raw", exposure_revision="abc123")
    assert raw_meta["winsorize_method"] is None and raw_meta["exposure_revision"] == "abc123"


def test_all_unknown_industry_is_one_group() -> None:
    day, stocks = pd.DatetimeIndex(["2024-01-02"]), list("ABCDE")
    factor = pd.DataFrame([[10, 20, 30, 40, 50]], index=day, columns=stocks)
    tradable = pd.MultiIndex.from_product([day, stocks], names=["date", "stock_code"])
    out = generate_neutralized_variants(factor, modes=["industry"], tradable_rows=tradable, industry_wide=pd.DataFrame(np.nan, index=day, columns=stocks), min_stocks=5)
    np.testing.assert_allclose(out["industry"].iloc[0], [-19, -10, 0, 10, 19])


def test_nonempty_factor_requires_tradable_rows() -> None:
    factor = pd.DataFrame({"A": [10_000.0]}, index=pd.DatetimeIndex(["2024-01-02"]))
    with pytest.raises(ValueError, match="tradable_rows"): generate_neutralized_variants(factor, modes=["raw"], tradable_rows=None)
    empty_t = pd.MultiIndex.from_arrays([pd.DatetimeIndex([], name="date"), pd.Index([], name="stock_code")])
    assert generate_neutralized_variants(factor, modes=["raw"], tradable_rows=empty_t)["raw"].isna().all().all()
    with pytest.raises(ValueError, match="unknown"): generate_neutralized_variants(factor, modes=["industry"], tradable_rows=empty_t, industry_missing="drop")


@pytest.mark.parametrize("with_generation", [False, True])
def test_neutralization_revision_digest_schema_catalog_and_mutation(tmp_path, with_generation: bool) -> None:
    """Direct contract for utils.data_revision: compat alias, schema/catalog switch, row/generation updates."""
    import duckdb
    from factor_synthesis.core import factor_data_loader as fdl
    from utils.data_revision import advance_revision, exposure_revision_digest, neutralization_revision
    assert fdl._neutralization_revision is neutralization_revision
    a, b = tmp_path / f"a_{int(with_generation)}.duckdb", tmp_path / f"b_{int(with_generation)}.duckdb"
    for p, cap in ((a, 20.0), (b, 99.0)):
        with duckdb.connect(str(p)) as c:
            c.execute("CREATE TABLE factor_data(date DATE, stock_code VARCHAR, natural_log_of_market_cap DOUBLE); "
                      "CREATE TABLE price_data(date DATE, stock_code VARCHAR, paused INT); "
                      "CREATE TABLE industry_membership(date DATE, stock_code VARCHAR, sw_l1_code VARCHAR); "
                      f"INSERT INTO factor_data VALUES (DATE '2024-01-02', 'A', {cap}); "
                      "INSERT INTO price_data VALUES (DATE '2024-01-02', 'A', 0); "
                      "INSERT INTO industry_membership VALUES (DATE '2024-01-02', 'A', 'X')")
            if with_generation: advance_revision(c)
    bound = ("factor_data", "price_data", "industry_membership")
    with duckdb.connect(str(a)) as conn:
        d_main = exposure_revision_digest(conn, tables=bound)
        assert (d_main == exposure_revision_digest(conn)) if with_generation else True
        conn.execute("CREATE SCHEMA research; CREATE TABLE research.factor_data AS SELECT * FROM main.factor_data; "
                     "CREATE TABLE research.price_data AS SELECT * FROM main.price_data; "
                     "CREATE TABLE research.industry_membership AS SELECT * FROM main.industry_membership; USE research")
        d_research = exposure_revision_digest(conn, tables=bound)
        assert d_research != d_main
        conn.execute("UPDATE research.price_data SET paused = 1")
        if with_generation: advance_revision(conn)
        assert exposure_revision_digest(conn, tables=bound) != d_research
        conn.execute(f"ATTACH '{str(b).replace(chr(39), chr(39)*2)}' AS second (READ_ONLY); USE second")
        assert exposure_revision_digest(conn, tables=bound) not in {d_main, d_research}


def test_bar_eval_neutralization_schema_compat_and_legacy_write(tmp_path) -> None:
    """Schema-Compat + B4: missing col/NULL->'raw', migrate backfill, invalid meta fails, pre-upgrade raw insert/noop & non-raw reject."""
    import json
    import duckdb
    from backtest_and_analysis.bar_evaluation import (
        BarEvaluationIntegrityError, BarEvaluationPreconditionError,
        migrate_bar_evaluation_db, query_bar_evaluation_runs,
    )
    from backtest_and_analysis.bar_evaluation.ingest import ingest_evaluation
    from backtest_and_analysis.bar_evaluation.schema import _create_tables
    from backtest_and_analysis.bar_evaluation.validation import _validate_and_prepare_payload
    from utils.contracts.bar_contracts import ResultIdentity

    legacy_db = tmp_path / "legacy.duckdb"
    with duckdb.connect(str(legacy_db)) as conn:
        conn.execute("""
            CREATE TABLE bar_evaluation_runs (
                identity_hash VARCHAR PRIMARY KEY, analysis_mode VARCHAR NOT NULL, frequency VARCHAR NOT NULL,
                view VARCHAR, boundary_policy VARCHAR, bucket_strategy VARCHAR, calendar_id VARCHAR,
                calendar_hash VARCHAR NOT NULL, config_hash VARCHAR NOT NULL, input_file_hashes VARCHAR NOT NULL,
                data_identity VARCHAR NOT NULL, code_version VARCHAR NOT NULL, code_version_source VARCHAR,
                result_schema_version VARCHAR NOT NULL, exclusion_summary VARCHAR NOT NULL,
                summary_path VARCHAR NOT NULL, summary_sha256 VARCHAR NOT NULL,
                per_bar_labels_path VARCHAR NOT NULL, per_bar_labels_sha256 VARCHAR NOT NULL,
                ic_by_horizon_path VARCHAR NOT NULL, ic_by_horizon_sha256 VARCHAR NOT NULL,
                quantile_stats_path VARCHAR NOT NULL, quantile_stats_sha256 VARCHAR NOT NULL,
                run_id VARCHAR, ingested_at_utc TIMESTAMPTZ NOT NULL
            );
            INSERT INTO bar_evaluation_runs VALUES
                ('a', 'cross_sectional', '1d', 'ETH', 'same_session', NULL, 'XSHG',
                 'b', 'c', '{}', '{}', 'v', 'git', 'bar_evaluation.v2', '{}',
                 's', 'd', 'p', 'e', 'i', 'f', 'q', 'g', 'r1', TIMESTAMPTZ '2024-01-02 00:00:00+00'),
                ('h2', 'cross_sectional', '1d', 'ETH', 'same_session', NULL, 'XSHG',
                 'b', 'c', '{}', '{"neutralization":{"mode":"both"}}', 'v', 'git', 'bar_evaluation.v2', '{}',
                 's', 'd', 'p', 'e', 'i', 'f', 'q', 'g', 'r2', TIMESTAMPTZ '2024-01-03 00:00:00+00');
        """)
        _create_tables(conn)
    assert {r["identity_hash"]: r["neutralization_mode"] for r in query_bar_evaluation_runs(legacy_db)} == {"a": "raw", "h2": "raw"}
    migrate_bar_evaluation_db(legacy_db)
    assert {r["identity_hash"]: r["neutralization_mode"] for r in query_bar_evaluation_runs(legacy_db)} == {"a": "raw", "h2": "both"}
    with duckdb.connect(str(legacy_db)) as conn:
        conn.execute("UPDATE bar_evaluation_runs SET neutralization_mode = NULL WHERE identity_hash = 'a'")
    assert {r["identity_hash"]: r["neutralization_mode"] for r in query_bar_evaluation_runs(legacy_db)} == {"a": "raw", "h2": "both"}

    rid = ResultIdentity(config_hash="0" * 64, input_file_hashes={}, calendar_hash="1" * 64, code_version="v", result_schema_version="bar_evaluation.v2")
    bad_summary = tmp_path / "summary.json"
    bad_summary.write_text(json.dumps({
        "result_schema_version": "bar_evaluation.v2", "analysis_mode": "cross_sectional", "return_unit": "decimal",
        "result_identity": {"config_hash": rid.config_hash, "input_file_hashes": {}, "calendar_hash": rid.calendar_hash, "code_version": "v", "result_schema_version": "bar_evaluation.v2", "identity_hash": rid.identity_hash()},
        "calendar_identity": {"calendar_hash": rid.calendar_hash}, "exclusion_summary": {}, "data_identity": {"neutralization": {"mode": "invalid_mode"}},
    }), encoding="utf-8")
    with pytest.raises(BarEvaluationIntegrityError, match="data_identity.neutralization"):
        _validate_and_prepare_payload({"summary": bad_summary}, {}, "r")

    # B4: pre-upgrade DB (missing neutralization_mode) allows raw fresh insert + noop retry, rejects non-raw.
    import pandas as pd
    from backtest_and_analysis.price_fetcher import PriceFetcher
    from backtest_and_analysis.time_series import sha256_file
    from calendar_test_support import seed_calendar
    from market_db_samples import declare_market_db
    from tools.agent_harness.time_series_analysis import publish_legacy_daily_evaluation
    mkt_db, res_db, pub_dir = tmp_path / "mkt.duckdb", tmp_path / "res.duckdb", tmp_path / "pub"
    dates, stocks = pd.bdate_range("2024-01-02", periods=4), ["000001.XSHE", "000002.XSHE", "000003.XSHE", "000004.XSHE"]
    px = pd.DataFrame([(d.strftime("%Y-%m-%d"), s, 10.0, 11.0, 9.0, 10.0 + i * 0.2, 100.0, 1e3, 1.0) for i, d in enumerate(dates) for s in stocks],
                      columns=["date", "stock_code", "open", "high", "low", "close", "volume", "money", "factor"])
    with duckdb.connect(str(mkt_db)) as conn:
        declare_market_db(conn, "cn_equity")
        seed_calendar(conn, "2024-01-01", "2024-01-10")
        conn.register("_px", px)
        conn.execute("CREATE TABLE price_data_daily AS SELECT CAST(date AS DATE) AS date, stock_code, open, high, low, close, volume, money, factor FROM _px")
    fetcher = PriceFetcher(mkt_db, "price_data_daily")
    try:
        pricing = fetcher.fetch(stocks, "2024-01-02", "2024-01-05", future_periods=0)
        fac = pd.DataFrame({s: [float(j + i) for i in range(len(dates))] for j, s in enumerate(stocks)}, index=dates)
        publish_legacy_daily_evaluation(pub_dir, pricing=pricing, factors=fac, price_fetcher=fetcher, factor_id="F", pool_name="static", horizons=(1,), entry_offset_bars=1, n_quantiles=2)
    finally:
        fetcher.close()
    hashes = {k: sha256_file(pub_dir / fn) for k, fn in (("summary", "summary.json"), ("per_bar_labels", "per_bar_labels.csv"), ("ic_by_horizon", "ic_by_horizon.csv"), ("quantile_stats", "quantile_stats.csv"))}
    with duckdb.connect(str(res_db)) as conn:
        _create_tables(conn)
        conn.execute("ALTER TABLE bar_evaluation_runs DROP COLUMN neutralization_mode")
    assert ingest_evaluation(res_db, pub_dir, expected_hashes=hashes, run_id="r").status == "inserted"
    assert ingest_evaluation(res_db, pub_dir, expected_hashes=hashes, run_id="r").status == "noop"
    with pytest.MonkeyPatch.context() as mp:
        orig_prep = _validate_and_prepare_payload
        def _as_industry(paths, h, run_id):
            rec, *rest = orig_prep(paths, h, run_id)
            rec["neutralization_mode"] = "industry"
            return (rec, *rest)
        mp.setattr("backtest_and_analysis.bar_evaluation.ingest._validate_and_prepare_payload", _as_industry)
        with pytest.raises(BarEvaluationPreconditionError, match="migrate_bar_evaluation_db"):
            ingest_evaluation(res_db, pub_dir, expected_hashes=hashes, run_id="r")


def _seed_variant_market_db(path, dates, stocks, *, pause_stock0: bool = False, perturb_from: int | None = None):
    import duckdb
    from calendar_test_support import seed_calendar
    from market_db_samples import declare_market_db
    rng, base_ind = np.random.default_rng(7), ["IND_A"] * 6 + ["IND_B"] * 6
    px_rows, fac_rows, ind_rows = [], [], []
    for di, d in enumerate(dates):
        ds = d.strftime("%Y-%m-%d")
        for si, s in enumerate(stocks):
            close = 10.0 + 0.25 * di + 0.08 * ((si * 3 + di * 2) % 7) + (50.0 + si * 3.0 if perturb_from is not None and di >= perturb_from else 0.0)
            paused = int(pause_stock0 and si == 0 and 3 <= di <= 5)
            px_rows.append((ds, s, close - 0.1, close + 0.5, close - 0.5, close, 0.0 if paused else 1e5, 1e6, 1.0, paused, 0, 0))
            fac_rows.append((ds, s, float(20.0 + 0.4 * si + 0.15 * rng.normal())))
            ind_rows.append((ds, s, base_ind[si % len(base_ind)]))
    with duckdb.connect(str(path)) as conn:
        declare_market_db(conn, "cn_equity")
        seed_calendar(conn, "2024-01-01", "2024-01-25")
        conn.register("_px", pd.DataFrame(px_rows, columns=["date", "stock_code", "open", "high", "low", "close", "volume", "money", "factor", "paused", "is_st", "is_new_stock"]))
        conn.register("_fd", pd.DataFrame(fac_rows, columns=["date", "stock_code", "natural_log_of_market_cap"]))
        conn.register("_im", pd.DataFrame(ind_rows, columns=["date", "stock_code", "sw_l1_code"]))
        conn.execute(
            "CREATE TABLE price_data_daily AS SELECT CAST(date AS DATE) AS date, stock_code, open, high, low, close, volume, money, factor, paused, is_st, is_new_stock FROM _px;"
            "CREATE TABLE factor_data AS SELECT CAST(date AS DATE) AS date, stock_code, natural_log_of_market_cap FROM _fd;"
            "CREATE TABLE industry_membership AS SELECT CAST(date AS DATE) AS date, stock_code, sw_l1_code FROM _im"
        )


@pytest.fixture(scope="module")
def _variant_panel(tmp_path_factory):
    dates, stocks = pd.bdate_range("2024-01-02", periods=10), [f"{i + 1:06d}.XSHE" for i in range(12)]
    factors = pd.DataFrame(np.random.default_rng(123).normal(0.0, 1.0, size=(len(dates), len(stocks))), index=dates, columns=stocks)
    base = tmp_path_factory.mktemp("nere3050")
    clean_db, paused_db, pert_db = base / "clean.duckdb", base / "paused.duckdb", base / "pert.duckdb"
    _seed_variant_market_db(clean_db, dates, stocks, pause_stock0=False)
    _seed_variant_market_db(paused_db, dates, stocks, pause_stock0=True)
    _seed_variant_market_db(pert_db, dates, stocks, pause_stock0=True, perturb_from=7)
    return dates, stocks, factors, clean_db, paused_db, pert_db


def test_precomputed_labels_contract_and_rebind_parity(_variant_panel) -> None:
    """B2-Window-I1, B2-Rebind-Parity & R2 #1/#2: contract/window/snapshot/nullable-unit checks and exact rebind parity."""
    from dataclasses import replace
    from unittest.mock import patch
    from backtest_and_analysis.evaluation.labels import UnifiedReturnLabeler
    from backtest_and_analysis.price_fetcher import PriceFetcher
    from backtest_and_analysis.time_series import evaluator as ts_eval
    from backtest_and_analysis.time_series.factor_bridge import bar_factor_frame
    from slots.jq_ashare_local import daily_slot_config
    from slots.jq_ashare_local.feed import AShareDailyEvaluationFeed

    dates, stocks, factors, clean_db, _, _ = _variant_panel
    start_s, cutoff, long_end = dates[0].strftime("%Y-%m-%d"), "2024-01-08", dates[-1].strftime("%Y-%m-%d")
    fetcher = PriceFetcher(clean_db, "price_data_daily")
    try:
        pricing = fetcher.fetch(stocks, start_s, long_end, future_periods=0)
        slot_long = fetcher.daily_evaluation_slot(pricing, daily_slot_config(start=start_s, end=long_end))
        slot_long = replace(slot_long, bar_feed=AShareDailyEvaluationFeed(slot_long.bar_feed))
        grid = slot_long.calendar.bar_grid("1d")
        ts_keys = grid.set_index(pd.to_datetime(grid.session_id)).timestamp_utc
        f_long = bar_factor_frame(factors.set_axis(pd.DatetimeIndex(dates.map(ts_keys))))
        lbl_kw = dict(frequency="1d", start_date=start_s, end_date=long_end, instruments=stocks, horizons=(1,), entry_offset_bars=1)
        base_lbl = UnifiedReturnLabeler.from_slot(slot_long).label(factors=f_long, capture_data_identity=True, **lbl_kw)
        assert "_label_contract" in base_lbl.attrs
        prefix_dates = dates[dates <= pd.Timestamp(cutoff)]
        f_prefix = bar_factor_frame(factors.loc[prefix_dates].set_axis(pd.DatetimeIndex(prefix_dates.map(ts_keys))))
        slot_short = fetcher.daily_evaluation_slot(fetcher.fetch(stocks, start_s, cutoff, future_periods=0), daily_slot_config(start=start_s, end=cutoff))
        slot_short = replace(slot_short, bar_feed=AShareDailyEvaluationFeed(slot_short.bar_feed))
        short_lbl = UnifiedReturnLabeler.from_slot(slot_short).label(factors=f_prefix, frequency="1d", start_date=start_s, end_date=cutoff, instruments=stocks, horizons=(1,), entry_offset_bars=1)
        sig_d = pd.to_datetime(short_lbl["signal_timestamp"], utc=True).dt.tz_convert("Asia/Shanghai").dt.strftime("%Y-%m-%d")
        assert short_lbl.loc[sig_d.eq(cutoff), "exclusion_reason"].eq("insufficient_history").all()
        with pytest.raises(ValueError, match="window|end_date"):
            ts_eval.evaluate_slot(slot_short, f_prefix, analysis_mode="cross_sectional", precomputed_labels=base_lbl, **(lbl_kw | {"end_date": cutoff}))
        no_contract = base_lbl.copy()
        no_contract.attrs = {k: v for k, v in base_lbl.attrs.items() if k != "_label_contract"}
        with pytest.raises(ValueError, match="_label_contract"):
            ts_eval.evaluate_slot(slot_long, f_long, analysis_mode="cross_sectional", precomputed_labels=no_contract, **lbl_kw)
        with pytest.raises(ValueError, match="entry_offset_bars"):
            ts_eval.evaluate_slot(slot_long, f_long, analysis_mode="cross_sectional", precomputed_labels=base_lbl, **(lbl_kw | {"entry_offset_bars": 2}))
        for bad_key, bad_val in (("slot_id", "other"), ("bucket_strategy", "other"), ("profile", replace(slot_long.microstructure.execution_profile, return_unit="percent"))):
            tampered = base_lbl.copy()
            tampered.attrs = {**base_lbl.attrs, "_label_contract": {**base_lbl.attrs["_label_contract"], bad_key: bad_val}}
            with pytest.raises(ValueError, match=bad_key):
                ts_eval.evaluate_slot(slot_long, f_long, analysis_mode="cross_sectional", precomputed_labels=tampered, **lbl_kw)
        assert "_label_contract" not in ts_eval.evaluate_slot(slot_long, f_long, analysis_mode="cross_sectional", precomputed_labels=base_lbl, **lbl_kw).data_identity
        row0 = base_lbl.loc[base_lbl.status.eq("valid")].iloc[0]
        v_long = f_long.assign(factor_value=f_long.factor_value.mask(f_long.timestamp_utc.eq(row0.signal_timestamp) & f_long.instrument_id.eq(row0.instrument_id)))
        exp_lbl = UnifiedReturnLabeler.from_slot(slot_long).label(factors=v_long, capture_data_identity=True, **lbl_kw)
        got_lbl = ts_eval.rebind_labels_for_factor(base_lbl, v_long)
        pd.testing.assert_frame_equal(got_lbl, exp_lbl)
        assert got_lbl.attrs["_label_contract"] == base_lbl.attrs["_label_contract"] and got_lbl.attrs["execution_bars_sha256"] == base_lbl.attrs["execution_bars_sha256"]
        # R1 #1: changed pricing snapshot must invalidate precomputed labels.
        slot_config = daily_slot_config(start=start_s, end=long_end)
        source_slot = fetcher.daily_evaluation_slot(pricing, slot_config)
        source_labels = UnifiedReturnLabeler.from_slot(source_slot).label(factors=f_long, capture_data_identity=True, **lbl_kw)
        changed_pricing = pricing.copy()
        changed_pricing.loc[(stocks[0], dates[2])] *= 2
        changed_slot = fetcher.daily_evaluation_slot(changed_pricing, slot_config)
        with pytest.raises(ValueError, match="snapshot|fingerprint"):
            ts_eval.evaluate_slot(changed_slot, f_long, analysis_mode="cross_sectional", precomputed_labels=source_labels, **lbl_kw)
        # R2 #1: non-pricing feed whose underlying bars mutate must also be rejected.
        read = slot_long.bar_feed.read_execution_bars
        def changed_bars(*args, **kwargs):
            bars = read(*args, **kwargs)
            bars.loc[bars.instrument_id.eq(stocks[0]) & bars.session_id.eq("2024-01-04"), "close"] *= 2
            return bars
        with patch.object(slot_long.bar_feed, "read_execution_bars", changed_bars):
            with pytest.raises(ValueError, match="snapshot|fingerprint"):
                ts_eval.evaluate_slot(slot_long, f_long, analysis_mode="cross_sectional", precomputed_labels=base_lbl, **lbl_kw)
        # R1 #2 & R2 #2: missing return_unit, nullable pd.NA return_unit, and float entry_offset_bars must fail closed.
        missing_unit = base_lbl.copy()
        missing_unit["return_unit"] = missing_unit["return_unit"].astype("string")
        missing_unit.loc[missing_unit.index[0], "return_unit"] = pd.NA
        for labels_bad, opts_bad, err in (
            (base_lbl.drop(columns="return_unit"), lbl_kw, "return_unit"),
            (missing_unit, lbl_kw, "return_unit"),
            (base_lbl, lbl_kw | {"entry_offset_bars": 1.7}, "entry_offset_bars"),
        ):
            with pytest.raises(ValueError, match=err):
                ts_eval.evaluate_slot(slot_long, f_long, analysis_mode="cross_sectional", precomputed_labels=labels_bad, **opts_bad)
    finally:
        fetcher.close()


def test_freeze_slot_execution_bars_single_read_and_tamper_guard(_variant_panel) -> None:
    """FrozenExecutionBarFeed reads underlying bars once, verifies O(1), and re-reads when patched."""
    from unittest.mock import patch
    from backtest_and_analysis.evaluation.labels import FrozenExecutionBarFeed, UnifiedReturnLabeler, freeze_slot_execution_bars
    from backtest_and_analysis.price_fetcher import PriceFetcher
    from backtest_and_analysis.time_series import evaluator as ts_eval
    from backtest_and_analysis.time_series.factor_bridge import bar_factor_frame
    from slots.jq_ashare_local import daily_slot_config

    dates, stocks, factors, clean_db, _, _ = _variant_panel
    start_s, end_s = dates[0].strftime("%Y-%m-%d"), dates[-1].strftime("%Y-%m-%d")
    fetcher = PriceFetcher(clean_db, "price_data_daily")
    try:
        pricing = fetcher.fetch(stocks, start_s, end_s, future_periods=0)
        slot = fetcher.daily_evaluation_slot(pricing, daily_slot_config(start=start_s, end=end_s))
        orig_read = slot.bar_feed.read_execution_bars
        reads = {"count": 0}
        def _counted_read(*args, **kwargs):
            reads["count"] += 1
            return orig_read(*args, **kwargs)
        with patch.object(slot.bar_feed, "read_execution_bars", _counted_read):
            frozen_slot = freeze_slot_execution_bars(slot, instruments=stocks, frequency="1d", start_date=start_s, end_date=end_s)
            assert isinstance(frozen_slot.bar_feed, FrozenExecutionBarFeed) and reads["count"] == 1
            grid = frozen_slot.calendar.bar_grid("1d")
            ts_keys = grid.set_index(pd.to_datetime(grid.session_id)).timestamp_utc
            f_long = bar_factor_frame(factors.set_axis(pd.DatetimeIndex(dates.map(ts_keys))))
            lbl_kw = dict(frequency="1d", start_date=start_s, end_date=end_s, instruments=stocks, horizons=(1,), entry_offset_bars=1)
            base_lbl = UnifiedReturnLabeler.from_slot(frozen_slot).label(factors=f_long, capture_data_identity=True, **lbl_kw)
            assert base_lbl.attrs["execution_bars_sha256"] == frozen_slot.bar_feed.execution_bars_sha256
            res = ts_eval.evaluate_slot(frozen_slot, f_long, analysis_mode="cross_sectional", precomputed_labels=base_lbl, **lbl_kw)
            assert reads["count"] == 1 and "_label_contract" not in res.data_identity
        orig_frozen_read = frozen_slot.bar_feed.read_execution_bars
        def _tampered_read(*args, **kwargs):
            bars = orig_frozen_read(*args, **kwargs)
            bars.loc[bars.instrument_id.eq(stocks[0]) & bars.session_id.eq("2024-01-04"), "close"] *= 2
            return bars
        with patch.object(frozen_slot.bar_feed, "read_execution_bars", _tampered_read):
            with pytest.raises(ValueError, match="snapshot|fingerprint"):
                ts_eval.evaluate_slot(frozen_slot, f_long, analysis_mode="cross_sectional", precomputed_labels=base_lbl, **lbl_kw)
        # R3 #2: deepcopy isolation for nested mutable attrs["sources"].
        feed = frozen_slot.bar_feed
        bounds = dict(start_utc=feed.start_utc, end_utc=feed.end_utc)
        first = feed.read_execution_bars(stocks, "1d", **bounds)
        sources = list(first.attrs["sources"])
        first.attrs["sources"].append("other_source")
        assert feed.read_execution_bars(stocks, "1d", **bounds).attrs["sources"] == sources
        # R3 #3: freeze + 1 label + 2 evaluate_slot calls compute _execution_bars_digest exactly once.
        from backtest_and_analysis.evaluation import labels as label_module
        options = {k: lbl_kw[k] for k in ("instruments", "frequency", "start_date", "end_date")}
        with patch.object(label_module, "_execution_bars_digest", wraps=label_module._execution_bars_digest) as digest:
            snapshot = freeze_slot_execution_bars(slot, **options)
            cached = UnifiedReturnLabeler.from_slot(snapshot).label(factors=f_long, capture_data_identity=True, **lbl_kw)
            for _ in range(2):
                ts_eval.evaluate_slot(snapshot, f_long, analysis_mode="cross_sectional", precomputed_labels=cached, **lbl_kw)
        assert digest.call_count == 1
    finally:
        fetcher.close()


def test_precomputed_labels_reject_changed_st(_variant_panel, tmp_path) -> None:
    """R3 #1: fail closed on apply_tradability_mask=True for both reuse and freeze_slot_execution_bars."""
    from shutil import copyfile
    import duckdb
    from backtest_and_analysis.evaluation.labels import UnifiedReturnLabeler, freeze_slot_execution_bars
    from backtest_and_analysis.time_series.evaluator import evaluate_slot
    from backtest_and_analysis.time_series.factor_bridge import bar_factor_frame
    from slots import build_slot_from_config
    from slots.jq_ashare_local import daily_slot_config

    dates, stocks, wide, source, _, _ = _variant_panel
    db = tmp_path / "st.duckdb"
    copyfile(source, db)
    start, end = (dates[i].date().isoformat() for i in (0, -1))
    kw = dict(instruments=stocks, frequency="1d", start_date=start, end_date=end, horizons=(1,), entry_offset_bars=1)
    with duckdb.connect(str(db)) as conn:
        conn.execute("CREATE TABLE historical_st_daily (date DATE, stock_code VARCHAR, is_st BOOLEAN)")
        slot = build_slot_from_config(daily_slot_config(start=start, end=end), connection=conn)
        with pytest.raises(ValueError, match="tradability"):
            freeze_slot_execution_bars(slot, instruments=stocks, frequency="1d", start_date=start, end_date=end, apply_tradability_mask=True)
        grid = slot.calendar.bar_grid("1d", start, end)
        factors = bar_factor_frame(wide.set_axis(pd.DatetimeIndex(grid.timestamp_utc)))
        old = UnifiedReturnLabeler.from_slot(slot, apply_tradability_mask=True).label(factors=factors, capture_data_identity=True, **kw)
        conn.execute("INSERT INTO historical_st_daily VALUES ('2024-01-03', ?, true)", [stocks[0]])
        with pytest.raises(ValueError, match="tradability|snapshot|fingerprint"):
            evaluate_slot(slot, factors, precomputed_labels=old, analysis_mode="cross_sectional", apply_tradability_mask=True, **kw)


def test_variants_union_keys_order_independent_and_mode_mismatch(_variant_panel, tmp_path, monkeypatch) -> None:
    """B2-Union-Order: reject mismatched neutralization_meta mode, keep union keys order-independent."""
    import json
    from backtest_and_analysis.evaluation.labels import UnifiedReturnLabeler
    from slots.jq_ashare_local.feed import AShareDailyEvaluationFeed
    from tools.agent_harness.time_series_analysis import publish_legacy_daily_evaluation_variants as pub_v

    _, stocks, factors, clean_db, _, _ = _variant_panel
    raw_meta, ind_meta, cap_meta = (build_neutralization_metadata(m, exposure_revision="rev1") for m in ("raw", "industry", "market_cap"))
    with _open_px(clean_db, stocks) as (f, pricing):
        kw = dict(n_quantiles=2, **_base_kw(f, pricing))
        bad_dir = tmp_path / "bad_meta"
        with pytest.raises(ValueError, match="mode"):
            pub_v(bad_dir, variants={"raw": factors, "industry": factors.copy()}, neutralization_meta={"raw": raw_meta, "industry": raw_meta}, **kw)
        assert not bad_dir.exists() or not list(bad_dir.rglob("summary.json"))

        cap_df = factors.copy()
        cap_df.loc[pd.Timestamp("2024-01-05"), stocks[0]] = np.nan
        counts = {"read": 0, "label": 0}
        orig_read, orig_label = AShareDailyEvaluationFeed.read_execution_bars, UnifiedReturnLabeler.label
        monkeypatch.setattr(AShareDailyEvaluationFeed, "read_execution_bars", lambda self, *a, **k: (counts.__setitem__("read", counts["read"] + 1), orig_read(self, *a, **k))[1])
        monkeypatch.setattr(UnifiedReturnLabeler, "label", lambda self, *a, **k: (counts.__setitem__("label", counts["label"] + 1), orig_label(self, *a, **k))[1])

        def _ind_row(pub_dir: Path):
            for leaf in sorted(pub_dir.iterdir()):
                if json.loads((leaf / "summary.json").read_text())["config"]["neutralization"]["mode"] == "industry":
                    lbl = pd.read_csv(leaf / "per_bar_labels.csv")
                    sig_d = pd.to_datetime(lbl["signal_timestamp"], utc=True).dt.tz_convert("Asia/Shanghai").dt.strftime("%Y-%m-%d")
                    return lbl.loc[sig_d.eq("2024-01-05") & lbl["instrument_id"].eq(stocks[0])].iloc[0]
            raise AssertionError("industry publication missing")

        observed = []
        for tag, var_map, meta_map in (
            ("fwd", {"market_cap": cap_df, "industry": factors}, {"market_cap": cap_meta, "industry": ind_meta}),
            ("rev", {"industry": factors, "market_cap": cap_df}, {"industry": ind_meta, "market_cap": cap_meta}),
            ("single", {"industry": factors}, {"industry": ind_meta}),
        ):
            counts["read"] = counts["label"] = 0
            out = tmp_path / f"u_{tag}"
            pub_v(out, variants=var_map, neutralization_meta=meta_map, raw_factor_df=factors, **kw)
            assert counts["read"] == 1 and counts["label"] == 1
            row = _ind_row(out)
            assert row["status"] == "valid"
            observed.append(float(row["return_pct"]))
        assert observed[0] == observed[1] == observed[2]


def test_publish_legacy_raw_single_engine_parity_and_loss_guard(_variant_panel, tmp_path, monkeypatch) -> None:
    """B1-Parity-SingleEngine & B1-NaN-ShortPx: single engine eval, full parity, max_loss/NaN/short_px guards."""
    from backtest_and_analysis.alphalens_runner import MaxLossExceededError
    from backtest_and_analysis.analysis_runner.daily_evaluation import _evaluate_daily_with_engine
    from backtest_and_analysis.evaluation import EvaluationEngine
    from tools.agent_harness.time_series_analysis import publish_legacy_daily_evaluation as pub1, publish_legacy_daily_evaluation_variants as pub_v

    dates, stocks, factors, clean_db, _, _ = _variant_panel
    raw_meta = build_neutralization_metadata("raw", exposure_revision="rev1")
    with _open_px(clean_db, stocks) as (f, pricing):
        kw = dict(n_quantiles=2, **_base_kw(f, pricing))
        orig_eval, calls = EvaluationEngine.evaluate, {"engine": 0}
        monkeypatch.setattr(EvaluationEngine, "evaluate", lambda self, *a, **k: (calls.__setitem__("engine", calls["engine"] + 1), orig_eval(self, *a, **k))[1])
        actual = pub1(tmp_path / "raw_pub", factors=factors, return_legacy_results=True, neutralization_meta=raw_meta, **kw)
        assert calls["engine"] == 1
        expected = _evaluate_daily_with_engine(factors, pricing, periods=(1,), n_quantiles=2, execution_lag=1)
        for key in ("ic", "ir", "quantile_returns", "std_err"):
            pd.testing.assert_frame_equal(actual[key], expected[key])
        pd.testing.assert_frame_equal(actual["ir"], expected["ir"], check_exact=True)
        assert actual["ic"].attrs["hac_inference"] == expected["ic"].attrs["hac_inference"]
        with pytest.raises(MaxLossExceededError, match="retained=0/40"):
            pub1(tmp_path / "small_pub", factors=factors.iloc[:, :4], return_legacy_results=True, **kw)
        kw5, var_fail, invalid_out = {**kw, "horizons": (5,)}, tmp_path / "var_5d_fail", tmp_path / "nan_loss"
        with pytest.raises(MaxLossExceededError, match="retained=48/120"):
            pub_v(var_fail, variants={"raw": factors}, neutralization_meta={"raw": raw_meta}, **kw5)
        assert not list(var_fail.rglob("summary.json")) and not list(var_fail.glob(".staging_*"))
        with pytest.raises(ValueError, match="max_loss"):
            pub_v(invalid_out, variants={"raw": factors}, neutralization_meta={"raw": raw_meta}, max_loss=float("nan"), **kw5)
        assert not list(invalid_out.rglob("summary.json"))
        short_px = pricing.loc[pricing.index.get_level_values("date").isin(dates[:4])]
        short_px.attrs = pricing.attrs.copy()
        actual_short = pub1(tmp_path / "short_pub", factors=factors.iloc[:5], max_loss=1, return_legacy_results=True, **{**kw, "pricing": short_px})
        pd.testing.assert_frame_equal(actual_short["ic"], _evaluate_daily_with_engine(factors.iloc[:5], short_px, periods=(1,), n_quantiles=2, execution_lag=1, max_loss=1)["ic"])


def _run_four_mode_publish(db_path, out_dir, res_db, dates, stocks, factors, *, variants_in=None, neu_meta_in=None, ingest: bool = False):
    import duckdb
    from unittest.mock import patch
    from backtest_and_analysis.evaluation import EvaluationEngine
    from backtest_and_analysis.evaluation.labels import UnifiedReturnLabeler
    from backtest_and_analysis.price_fetcher import PriceFetcher
    from backtest_and_analysis.time_series import evaluator as ts_eval
    from slots.jq_ashare_local.feed import AShareDailyEvaluationFeed
    from tools.agent_harness.time_series_analysis import (
        ingest_legacy_daily_evaluations, publish_legacy_daily_evaluation_variants,
    )
    from backtest_and_analysis.bar_evaluation import query_bar_evaluations
    from utils.batch_shared_data import BatchSharedDataContext

    counts = {"read": 0, "label": 0, "eval_slot": 0, "engine": 0}
    captured_cs = []
    orig_read, orig_label = AShareDailyEvaluationFeed.read_execution_bars, UnifiedReturnLabeler.label
    orig_eval, orig_engine = ts_eval.evaluate_slot, EvaluationEngine.evaluate
    fetcher = PriceFetcher(db_path, "price_data_daily")
    start_s, end_s = dates[0].strftime("%Y-%m-%d"), dates[-1].strftime("%Y-%m-%d")
    try:
        pricing = fetcher.fetch(stocks, start_s, end_s, future_periods=0)
        if variants_in is None:
            ctx = BatchSharedDataContext(preload_common_daily=False)
            try:
                with duckdb.connect(str(db_path), read_only=True) as conn:
                    exp = ctx.get_or_load_neutralization_exposures(
                        conn, start_date=start_s, end_date=end_s, stocks=stocks,
                        db_path=db_path, price_table="price_data_daily",
                    )
            finally:
                ctx.close()
            variants_in = generate_neutralized_variants(
                factors, pool_mask=pd.DataFrame(True, index=dates, columns=stocks),
                tradable_rows=exp.tradable_rows, market_cap_wide=exp.market_cap_wide,
                industry_wide=exp.industry_wide, min_stocks=5,
            )
            neu_meta_in = {m: build_neutralization_metadata(m, exposure_revision=exp.exposure_revision, min_stocks=5) for m in NEUTRALIZATION_MODES}

        def _wrap_eval(*a, **kw):
            counts["eval_slot"] += 1
            res = orig_eval(*a, **kw)
            captured_cs.append(res.cross_sections)
            return res

        with (
            patch.object(AShareDailyEvaluationFeed, "read_execution_bars", lambda self, *a, **kw: (counts.__setitem__("read", counts["read"] + 1), orig_read(self, *a, **kw))[1]),
            patch.object(UnifiedReturnLabeler, "label", lambda self, *a, **kw: (counts.__setitem__("label", counts["label"] + 1), orig_label(self, *a, **kw))[1]),
            patch.object(ts_eval, "evaluate_slot", _wrap_eval),
            patch.object(EvaluationEngine, "evaluate", lambda self, *a, **kw: (counts.__setitem__("engine", counts["engine"] + 1), orig_engine(self, *a, **kw))[1]),
        ):
            publish_legacy_daily_evaluation_variants(
                out_dir, pricing=pricing, variants=variants_in, neutralization_meta=neu_meta_in,
                price_fetcher=fetcher, factor_id="DemoFactor", pool_name="static",
                horizons=(1,), entry_offset_bars=1, n_quantiles=2,
            )
    finally:
        fetcher.close()
    if ingest:
        ingest_legacy_daily_evaluations(out_dir, res_db, expected_count=4, run_id="full")
        return variants_in, neu_meta_in, query_bar_evaluations(res_db), counts
    fmt = lambda col: col.dt.tz_convert("UTC").dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    return (
        {m: set(fmt(cs["signal_timestamp"])) for m, cs in zip(variants_in, captured_cs)},
        {m: dict(zip(fmt(cs["signal_timestamp"]), cs["spearman_ic"])) for m, cs in zip(variants_in, captured_cs)},
        counts,
    )


@pytest.fixture(scope="module")
def _four_mode_full_run(_variant_panel, tmp_path_factory):
    dates, stocks, factors, _, paused_db, _ = _variant_panel
    base = tmp_path_factory.mktemp("nere3050_full")
    return _run_four_mode_publish(paused_db, base / "pub_full", base / "res_full.duckdb", dates, stocks, factors, ingest=True)


def test_four_mode_single_pass_i2_i4_invariants(_variant_panel, _four_mode_full_run) -> None:
    """4Mode-I2-I4-SinglePass: 1 read/label, 4 engine evals, I2 weekend jump, I4 pause/reentry."""
    _, stocks, _, _, _, _ = _variant_panel
    _, _, full_data, counts = _four_mode_full_run
    assert counts == {"read": 1, "label": 1, "eval_slot": 4, "engine": 4}
    runs = full_data["runs"]
    assert len({r["identity_hash"] for r in runs}) == 4
    assert {r["neutralization_mode"] for r in runs} == set(NEUTRALIZATION_MODES)
    assert {r["factor_id"] for r in runs} == {"DemoFactor"}
    for r in runs:
        lbl_df = pd.read_csv(r["per_bar_labels_path"])
        sig_d = pd.to_datetime(lbl_df["signal_timestamp"], utc=True).dt.tz_convert("Asia/Shanghai").dt.strftime("%Y-%m-%d")
        valid_0105 = lbl_df.loc[sig_d.eq("2024-01-05") & lbl_df["status"].eq("valid")]
        assert not valid_0105.empty and pd.to_datetime(valid_0105["entry_timestamp"], utc=True).dt.tz_convert("Asia/Shanghai").dt.strftime("%Y-%m-%d").eq("2024-01-08").all()
        stock_a = lbl_df.loc[lbl_df["instrument_id"].eq(stocks[0])].set_index(sig_d.loc[lbl_df["instrument_id"].eq(stocks[0])])
        assert all(stock_a.loc[d, "exclusion_reason"] == "factor_missing" for d in ("2024-01-05", "2024-01-08", "2024-01-09"))
        assert stock_a.loc["2024-01-10", "status"] == "valid"
    mode_by_hash = {r["identity_hash"]: r["neutralization_mode"] for r in runs}
    ts_by_mode = {}
    for row in full_data["cross_sections"]:
        ts_by_mode.setdefault(mode_by_hash[row["identity_hash"]], set()).add(row["signal_timestamp"])
    assert all(ts == ts_by_mode["raw"] for ts in ts_by_mode.values())


def test_four_mode_i1_prefix_invariance(_variant_panel, _four_mode_full_run, tmp_path) -> None:
    """4Mode-I1-Prefix: future price perturbation leaves all 4 mode prefixes strictly identical."""
    dates, stocks, factors, _, _, pert_db = _variant_panel
    variants, neu_meta, full_data, _ = _four_mode_full_run
    mode_by_hash = {r["identity_hash"]: r["neutralization_mode"] for r in full_data["runs"]}
    ts_by_mode, ic_by_mode = {}, {}
    for row in full_data["cross_sections"]:
        m = mode_by_hash[row["identity_hash"]]
        ts_by_mode.setdefault(m, set()).add(row["signal_timestamp"])
        ic_by_mode.setdefault(m, {})[row["signal_timestamp"]] = row["spearman_ic"]
    p_ts_by_mode, p_ic_by_mode, p_counts = _run_four_mode_publish(
        pert_db, tmp_path / "pub_pert", tmp_path / "res_pert.duckdb", dates, stocks, factors,
        variants_in=variants, neu_meta_in=neu_meta, ingest=False,
    )
    assert p_counts == {"read": 1, "label": 1, "eval_slot": 4, "engine": 4}
    assert p_ts_by_mode == ts_by_mode
    cutoff_ts = sorted(ts_by_mode["raw"])[4]
    prefix = sorted(ts for ts in ts_by_mode["raw"] if ts <= cutoff_ts)
    assert prefix
    for mode, vals in p_ic_by_mode.items():
        np.testing.assert_array_equal([vals[ts] for ts in prefix], [ic_by_mode[mode][ts] for ts in prefix])



def _open_px(db, stocks):
    from contextlib import contextmanager
    from backtest_and_analysis.price_fetcher import PriceFetcher
    @contextmanager
    def _ctx():
        f = PriceFetcher(db, "price_data_daily")
        try:
            yield f, f.fetch(stocks, "2024-01-02", "2024-01-15", future_periods=0)
        finally:
            f.close()
    return _ctx()


def _base_kw(f, px):
    return dict(pricing=px, price_fetcher=f, factor_id="DemoFactor", pool_name="static", horizons=(1,), entry_offset_bars=1)


def test_legacy_loss_excludes_signal_days_without_prices(_variant_panel, tmp_path) -> None:
    """R1 #1: signal days lacking pricing are excluded before max_loss check."""
    from backtest_and_analysis.alphalens_runner import MaxLossExceededError
    from tools.agent_harness.time_series_analysis import publish_legacy_daily_evaluation_variants
    dates, stocks, factors, db, _, _ = _variant_panel
    with _open_px(db, stocks) as (f, px):
        px, out = px.loc[px.index.get_level_values("date") != dates[0]], tmp_path / "pub"
        with pytest.raises(MaxLossExceededError, match="retained=84/120"):
            publish_legacy_daily_evaluation_variants(out, variants={"raw": factors}, neutralization_meta={"raw": {"mode": "raw"}}, n_quantiles=2, max_loss=0.25, **_base_kw(f, px))
        assert not list(out.rglob("summary.json")) and not list(out.glob(".staging_*"))


def test_legacy_rounded_ic_preserves_ir_and_hac(_variant_panel, tmp_path) -> None:
    """R1 #2: alternating 5/12 cross-sections preserve exact legacy IR and HAC state."""
    from backtest_and_analysis.analysis_runner.daily_evaluation import _evaluate_daily_with_engine
    from tools.agent_harness.time_series_analysis import publish_legacy_daily_evaluation
    dates, stocks, _, db, _, _ = _variant_panel
    with _open_px(db, stocks) as (f, px):
        px.iloc[:] = 100 * (1 + pd.Index(stocks).get_indexer(px.index.get_level_values("asset")) / 100) ** dates.get_indexer(px.index.get_level_values("date"))
        fac = pd.DataFrame(np.tile(np.arange(12, dtype=float), (10, 1)), index=dates, columns=stocks)
        fac.iloc[::2, 5:] = np.nan
        expected = _evaluate_daily_with_engine(fac, px, periods=(1,), n_quantiles=2, max_loss=1)
        actual = publish_legacy_daily_evaluation(tmp_path / "pub", factors=fac, n_quantiles=2, max_loss=1, return_legacy_results=True, **_base_kw(f, px))
        pd.testing.assert_frame_equal(actual["ir"], expected["ir"], check_exact=True)
        assert actual["ic"].attrs["hac_inference"] == expected["ic"].attrs["hac_inference"]


@pytest.mark.parametrize("n_quantiles", [1, np.int64(2)])
def test_publish_accepts_legacy_positive_quantile_counts(_variant_panel, tmp_path, n_quantiles) -> None:
    """R1 #3: accept n_quantiles=1 and np.int64(2) while keeping Slot >= 2 and JSON serializable."""
    from backtest_and_analysis.analysis_runner.daily_evaluation import _evaluate_daily_with_engine
    from tools.agent_harness.time_series_analysis import publish_legacy_daily_evaluation
    _, stocks, factors, db, _, _ = _variant_panel
    with _open_px(db, stocks) as (f, px):
        actual = publish_legacy_daily_evaluation(tmp_path / "pub", factors=factors, n_quantiles=n_quantiles, return_legacy_results=True, **_base_kw(f, px))
        pd.testing.assert_frame_equal(actual["quantile_returns"], _evaluate_daily_with_engine(factors, px, periods=(1,), n_quantiles=n_quantiles)["quantile_returns"])
        assert (tmp_path / "pub" / "summary.json").is_file()


@pytest.mark.parametrize("case", ["empty", "all_nan_dup_horizon", "single_col"])
def test_publish_legacy_empty_factors_returns_minimal(_variant_panel, tmp_path, case) -> None:
    """R1 #4: empty, all-NaN (dup horizons), and single-column inputs match _evaluate_daily_with_engine."""
    from backtest_and_analysis.alphalens_runner import InsufficientCrossSectionAssets
    from backtest_and_analysis.analysis_runner.daily_evaluation import _evaluate_daily_with_engine
    from tools.agent_harness.time_series_analysis import publish_legacy_daily_evaluation
    _, stocks, factors, db, _, _ = _variant_panel
    fac = factors.iloc[:0] if case == "empty" else (factors.iloc[:, :1] if case == "single_col" else pd.DataFrame(np.nan, index=factors.index, columns=factors.columns))
    horizons = (1, 1) if case == "all_nan_dup_horizon" else (1,)
    with _open_px(db, stocks) as (f, px):
        kw = {**_base_kw(f, px), "horizons": horizons}
        if case == "single_col":
            with pytest.raises(InsufficientCrossSectionAssets):
                publish_legacy_daily_evaluation(tmp_path / "pub", factors=fac, n_quantiles=2, return_legacy_results=True, **kw)
            return
        actual = publish_legacy_daily_evaluation(tmp_path / "pub", factors=fac, n_quantiles=2, return_legacy_results=True, **kw)
        pd.testing.assert_frame_equal(actual["ic"], _evaluate_daily_with_engine(fac, px, periods=horizons, n_quantiles=2)["ic"])


@pytest.mark.parametrize("multi", [False, True])
def test_publish_rejects_invalid_neutralization_mode(_variant_panel, tmp_path, multi) -> None:
    """R1 #5: reject empty or unknown neutralization_meta mode before creating output dirs."""
    from tools.agent_harness import time_series_analysis as pub
    _, stocks, factors, db, _, _ = _variant_panel
    with _open_px(db, stocks) as (f, px):
        out, kw = tmp_path / "pub", dict(n_quantiles=2, **_base_kw(f, px))
        with pytest.raises(ValueError, match="mode"):
            if multi:
                pub.publish_legacy_daily_evaluation_variants(out, variants={"foo": factors}, neutralization_meta={"foo": {"mode": "foo"}}, **kw)
            else:
                pub.publish_legacy_daily_evaluation(out, factors=factors, neutralization_meta={}, return_legacy_results=True, **kw)
        assert not out.exists()


def test_four_mode_i1_truncated_input(_variant_panel, _four_mode_full_run, tmp_path) -> None:
    """R1 #6: truncated input leaves all 4 mode prefix cross-section ICs strictly equal."""
    dates, stocks, factors, _, db, _ = _variant_panel
    variants, meta, full, _ = _four_mode_full_run
    _, short_ic, _ = _run_four_mode_publish(db, tmp_path / "short", tmp_path / "unused.duckdb", dates[:7], stocks, factors.iloc[:7], variants_in={m: df.iloc[:7] for m, df in variants.items()}, neu_meta_in=meta)
    mode_by_hash = {r["identity_hash"]: r["neutralization_mode"] for r in full["runs"]}
    for mode in variants:
        rows = sorted((r["signal_timestamp"], r["spearman_ic"]) for r in full["cross_sections"] if mode_by_hash[r["identity_hash"]] == mode)[:5]
        assert len(rows) == 5
        np.testing.assert_array_equal([short_ic[mode][t] for t, _ in rows], [ic for _, ic in rows])


@pytest.mark.parametrize("horizons,empty", [((0,), True), ((1, 1), False)])
def test_legacy_horizons_before_coverage_guard(_variant_panel, tmp_path, horizons, empty) -> None:
    """R2 #1: validate and deduplicate horizons identically for empty and populated legacy runs."""
    from backtest_and_analysis.analysis_runner.daily_evaluation import _evaluate_daily_with_engine
    from tools.agent_harness.time_series_analysis import publish_legacy_daily_evaluation
    _, stocks, factors, db, _, _ = _variant_panel
    with _open_px(db, stocks) as (fetcher, pricing):
        fac, kw, out = (factors.iloc[:0] if empty else factors), {**_base_kw(fetcher, pricing), "horizons": horizons}, tmp_path / "pub"
        if empty:
            with pytest.raises(ValueError, match="positive integers"):
                publish_legacy_daily_evaluation(out, factors=fac, n_quantiles=2, return_legacy_results=True, **kw)
            assert not out.exists()
        else:
            actual = publish_legacy_daily_evaluation(out, factors=fac, n_quantiles=2, return_legacy_results=True, **kw)
            pd.testing.assert_frame_equal(actual["ic"], _evaluate_daily_with_engine(fac, pricing, periods=horizons, n_quantiles=2)["ic"])


def test_legacy_low_coverage_retry_clears_summary(_variant_panel, tmp_path) -> None:
    """R2 #2: low-coverage retry failure clears stale summary.json via try/finally cleanup."""
    from backtest_and_analysis.alphalens_runner import MaxLossExceededError
    from tools.agent_harness.time_series_analysis import publish_legacy_daily_evaluation
    _, stocks, factors, db, _, _ = _variant_panel
    with _open_px(db, stocks) as (fetcher, pricing):
        kw, out = dict(n_quantiles=2, return_legacy_results=True, **_base_kw(fetcher, pricing)), tmp_path / "pub"
        publish_legacy_daily_evaluation(out, factors=factors, **kw)
        assert (out / "summary.json").is_file()
        sparse = factors.copy() * np.nan
        sparse.iloc[0, :3] = [1.0, 2.0, 3.0]
        with pytest.raises(MaxLossExceededError, match="retained=0/3"):
            publish_legacy_daily_evaluation(out, factors=sparse, **kw)
        assert not (out / "summary.json").exists() and not list(out.glob(".staging_*"))


def _seed_pipeline_4mode_db(db_path, dates, stocks, *, future_perturb_after=None, stock_a_out_slice=None):
    import duckdb
    from calendar_test_support import seed_calendar
    from market_db_samples import declare_market_db

    rng = np.random.default_rng(123)
    px_rows, fd_rows, ind_rows = [], [], []
    base_ind = ["IND_A"] * (len(stocks) // 2) + ["IND_B"] * (len(stocks) - len(stocks) // 2)
    for di, d in enumerate(dates):
        ds = d.strftime("%Y-%m-%d")
        is_future = future_perturb_after is not None and di > future_perturb_after
        for si, s in enumerate(stocks):
            paused = 1 if (si == 0 and stock_a_out_slice and stock_a_out_slice[0] <= di < stock_a_out_slice[1]) else 0
            close = 100.0 + float(di * 0.5 + rng.normal(0.0, 2.0)) + (50.0 if is_future else 0.0)
            cap = 18.0 + 0.3 * si + float(rng.normal(0.0, 0.2)) + (10.0 if is_future else 0.0)
            ind = "FUTURE_IND" if is_future else base_ind[si]
            px_rows.append((ds, s, close, close + 1.0, close - 1.0, close, 1000.0, 1e5, 1.0, paused, 0))
            fd_rows.append((ds, s, cap))
            ind_rows.append((ds, s, ind))
    with duckdb.connect(str(db_path)) as conn:
        declare_market_db(conn, "cn_equity")
        seed_calendar(conn, "2024-01-01", "2024-02-29")
        conn.register("_px", pd.DataFrame(px_rows, columns=["date", "stock_code", "open", "high", "low", "close", "volume", "money", "factor", "paused", "is_st"]))
        conn.register("_fd", pd.DataFrame(fd_rows, columns=["date", "stock_code", "natural_log_of_market_cap"]))
        conn.register("_ind", pd.DataFrame(ind_rows, columns=["date", "stock_code", "sw_l1_code"]))
        conn.execute("CREATE TABLE price_data_daily AS SELECT CAST(date AS DATE) AS date, stock_code, open, high, low, close, volume, money, factor, paused, is_st, 0 AS is_new_stock FROM _px")
        conn.execute("CREATE TABLE factor_data AS SELECT CAST(date AS DATE) AS date, stock_code, natural_log_of_market_cap FROM _fd")
        conn.execute("CREATE TABLE industry_membership AS SELECT CAST(date AS DATE) AS date, stock_code, sw_l1_code FROM _ind")


@pytest.mark.parametrize("bad_modes", [["invalid_mode"], [], "raw", [""]])
def test_nere3045_invalid_neutralization_modes_fail_fast(bad_modes) -> None:
    """Subset-Config: invalid neutralization_modes fail-fast in both config resolver and main validator."""
    import run_analysis_main
    from tools.agent_harness.result_content import resolve_effective_analysis_config

    with pytest.raises(ValueError):
        resolve_effective_analysis_config({"analysis_settings": {"neutralization_modes": bad_modes}})
    with pytest.raises(ValueError):
        run_analysis_main._validate_main_run_config({
            "duckdb_path": "a.duckdb", "results_duckdb_path": "b.duckdb",
            "neutralization_modes": bad_modes,
        }, materialize_only=False, mining_only=False)


def test_nere3045_no_db_context_compat_returns_legacy_dict(_variant_panel, tmp_path) -> None:
    """No-DB-Compat: explicit_modes=None without DB context still publishes raw and returns legacy dict."""
    from tools.agent_harness.time_series_analysis import publish_daily_bar_evaluation

    _, stocks, factors, db, _, _ = _variant_panel
    out_dir = tmp_path / "no_db_pub"
    out_dir.mkdir()
    with _open_px(db, stocks) as (fetcher, pricing):
        res = publish_daily_bar_evaluation(
            {"_bar_evaluation_directory": out_dir},
            factor_name="DemoNoDB", pool_name="static", factors=factors,
            pricing=pricing, price_fetcher=fetcher, periods=(1,), n_quantiles=2, execution_lag=1,
        )
    assert isinstance(res, dict) and "ic" in res and "ir" in res and not res["ic"].empty
    summaries = list(out_dir.glob("*/summary.json"))
    assert len(summaries) == 1


@pytest.mark.parametrize("path_kind", ["static", "dynamic"])
def test_nere3045_pipeline_anti_double_eval_and_scheme_b_single(_variant_panel, tmp_path, monkeypatch, path_kind) -> None:
    """Anti-Double-Eval + SchemeB-Single: 1x factor, 0x double engine, 1x label, 4x evaluate_slot, 1x Scheme B write."""
    import backtest_and_analysis.analysis_runner.factor_execution as fe
    from backtest_and_analysis.evaluation.labels import UnifiedReturnLabeler
    import backtest_and_analysis.time_series.evaluator as ts_eval_mod
    import run_analysis_main
    from utils.batch_shared_data import BatchSharedDataContext

    dates, stocks, factor_df, _, db, _ = _variant_panel
    counts = {"factor_calc": 0, "legacy_engine": 0, "label": 0, "eval_slot": 0, "scheme_b": []}
    orig_label, orig_eval_slot = UnifiedReturnLabeler.label, ts_eval_mod.evaluate_slot
    monkeypatch.setattr(UnifiedReturnLabeler, "label", lambda self, *a, **kw: (counts.__setitem__("label", counts["label"] + 1) or orig_label(self, *a, **kw)))
    monkeypatch.setattr(ts_eval_mod, "evaluate_slot", lambda *a, **kw: (counts.__setitem__("eval_slot", counts["eval_slot"] + 1) or orig_eval_slot(*a, **kw)))
    monkeypatch.setattr(run_analysis_main, "_evaluate_daily_with_engine", lambda *a, **kw: counts.__setitem__("legacy_engine", counts["legacy_engine"] + 1) or {})

    class FakeWriter:
        using_duckdb = True

    with _open_px(db, stocks) as (fetcher, pricing):
        out_dir = tmp_path / f"eval_{path_kind}"
        out_dir.mkdir()
        cfg = {
            "duckdb_path": str(db), "price_table": "price_data_daily", "fundamental_table": "factor_data",
            "industry_table": "industry_membership", "start_date": dates[0].strftime("%Y-%m-%d"),
            "end_date": dates[-1].strftime("%Y-%m-%d"), "ic_periods": [1], "n_quantiles": 2,
            "execution_lag": 1, "min_cross_section_size": 3, "neutralization": {"min_stocks": 5, "min_group": 2},
            "_bar_evaluation_directory": out_dir, "use_dynamic_pools": path_kind == "dynamic",
        }
        orig_facade = fe.facade_attr
        monkeypatch.setattr(
            fe, "facade_attr",
            lambda name, default=None: (
                (lambda *a, **kw: None) if name == "_record_analysis_statistics"
                else (lambda *a, **kw: counts["scheme_b"].append((kw["factor_name"], kw["factor_df_unfiltered"].shape)))
                if name == "_persist_analysis_outputs"
                else (lambda *a, **kw: (fetcher, pricing)) if name == "_fetch_batch_pricing"
                else (lambda *a, **kw: {}) if name == "load_pit_config"
                else (lambda *a, **kw: dates[0].strftime("%Y-%m-%d")) if name == "_factor_data_start_date"
                else (lambda *a, **kw: None) if name in ("_load_factor_value_cache", "_run_causal_gate_for_factor", "log_pool_statistics")
                else orig_facade(name, default)
            ),
        )
        shared = BatchSharedDataContext(use_batch_shared_returns=False)
        try:
            if path_kind == "static":
                class DemoStatic:
                    db_connection = None
                    def get_factor_values(self):
                        counts["factor_calc"] += 1
                        return factor_df.copy()
                ok = fe.analyze_factor_static(DemoStatic(), fetcher, None, FakeWriter(), None, cfg, shared_context=shared, persist_duckdb=False)
            else:
                class DemoDyn:
                    db_connection = None
                    def __init__(self, **kw): pass
                    def get_factor_values_unfiltered_chunked(self, _n):
                        counts["factor_calc"] += 1
                        return factor_df.copy()
                ok = fe.analyze_factor_dynamic(DemoDyn, {"name": "dyn", "description": "dyn"}, cfg, None, FakeWriter(), None, shared_context=shared, persist_duckdb=False)
        finally:
            shared.close()
    assert ok is True
    assert counts["factor_calc"] == 1
    assert counts["legacy_engine"] == 0
    assert counts["label"] == 1
    assert counts["eval_slot"] == 4
    assert len(list(out_dir.glob("*/summary.json"))) == 4
    assert len(counts["scheme_b"]) == 1 and "__ind" not in counts["scheme_b"][0][0] and "__both" not in counts["scheme_b"][0][0]


def test_nere3045_subset_industry_only_falls_back_for_legacy(_variant_panel, tmp_path, monkeypatch) -> None:
    """Subset-Config: ['industry'] omits raw so publish returns None and static path falls back to engine."""
    from types import SimpleNamespace
    import backtest_and_analysis.analysis_runner.factor_execution as fe
    import run_analysis_main
    _, stocks, factor_df, _, db, _ = _variant_panel
    fallback_calls = []
    orig_engine = run_analysis_main._evaluate_daily_with_engine
    monkeypatch.setattr(run_analysis_main, "_evaluate_daily_with_engine", lambda *a, **kw: (fallback_calls.append(1) or orig_engine(*a, **kw)))
    out_dir = tmp_path / "eval_ind"; out_dir.mkdir()
    cfg = {"duckdb_path": str(db), "price_table": "price_data_daily", "fundamental_table": "factor_data", "industry_table": "industry_membership", "ic_periods": [1], "n_quantiles": 2, "execution_lag": 1, "min_cross_section_size": 3, "neutralization_modes": ["industry"], "neutralization": {"min_stocks": 5, "min_group": 2}, "_bar_evaluation_directory": out_dir}
    class DemoInd:
        db_connection = None
        def get_factor_values(self): return factor_df.copy()
    class FakeWriter:
        using_duckdb = True
        def write_market_factor_values(self, *a, **kw): return SimpleNamespace(factor_identity_hash="demo_hash", inserted=1, skipped=0)
    with _open_px(db, stocks) as (fetcher, _):
        assert fe.analyze_factor_static(DemoInd(), fetcher, None, FakeWriter(), None, cfg, persist_duckdb=False) is True
    assert fallback_calls == [1] and len(list(out_dir.glob("*/summary.json"))) == 1


@pytest.fixture(scope="module")
def _published_4mode_full(_variant_panel, tmp_path_factory):
    from tools.agent_harness.time_series_analysis import publish_daily_bar_evaluation
    _, stocks, wide, _, db, _ = _variant_panel
    mask = wide.notna(); mask.iloc[3:6, 1] = False
    full_dir = tmp_path_factory.mktemp("full4m")
    with _open_px(db, stocks) as (fetcher, pricing):
        publish_daily_bar_evaluation(dict(duckdb_path=str(db), price_table="price_data_daily", _bar_evaluation_directory=full_dir, neutralization={"min_stocks": 5, "min_group": 2}), factors=wide, pool_mask=mask, price_fetcher=fetcher, pricing=pricing, factor_name="F", pool_name="P", periods=(1,), n_quantiles=2, execution_lag=1, return_legacy_results=False)
    rows = {a["data_identity"]["neutralization"]["mode"]: {r["signal_timestamp"]: r for r in a["cross_sections"]} for a in (json.loads(p.read_text(encoding="utf-8")) for p in full_dir.glob("*/summary.json"))}
    return full_dir, rows, mask


def test_nere3045_e2e_i1_i4_prefix_and_reentry(_variant_panel, _published_4mode_full, tmp_path) -> None:
    """R4 (I1/I2/I4): 4 modes match valid_count=[12,10,12] and truncated prefix ICs."""
    from tools.agent_harness.time_series_analysis import publish_daily_bar_evaluation
    _, stocks, wide, _, db, _ = _variant_panel
    _, full_rows, mask = _published_4mode_full
    with _open_px(db, stocks) as (fetcher, pricing):
        publish_daily_bar_evaluation(dict(duckdb_path=str(db), price_table="price_data_daily", _bar_evaluation_directory=tmp_path, neutralization={"min_stocks": 5, "min_group": 2}), factors=wide.iloc[:6], pool_mask=mask.iloc[:6], price_fetcher=fetcher, pricing=pricing, factor_name="F", pool_name="P", periods=(1,), n_quantiles=2, execution_lag=1, return_legacy_results=False)
    short_rows = {a["data_identity"]["neutralization"]["mode"]: {r["signal_timestamp"]: r for r in a["cross_sections"]} for a in (json.loads(p.read_text(encoding="utf-8")) for p in tmp_path.glob("*/summary.json"))}
    for mode in ("raw", "industry", "market_cap", "both"):
        full, short = full_rows[mode], short_rows[mode]
        assert [full[f"2024-01-{d}T07:00:00Z"]["valid_count"] for d in ("04", "05", "10")] == [12, 10, 12]
        assert {t: r["spearman_ic"] for t, r in short.items() if t <= "2024-01-09T07:00:00Z"} == {t: r["spearman_ic"] for t, r in full.items() if t <= "2024-01-09T07:00:00Z"}


def test_nere3045_e2e_ingest_expected_count_guard(_published_4mode_full, tmp_path) -> None:
    """R4: bad expected_count triggers BarEvaluationStoreFailure; exact 4 ingests all modes."""
    import shutil
    from tools.agent_harness.time_series_analysis import BarEvaluationStoreFailure, ingest_legacy_daily_evaluations
    from backtest_and_analysis.bar_evaluation import query_bar_evaluation_runs
    full_dir, _, _ = _published_4mode_full
    bad_dir, ok_dir, store_db = tmp_path / "bad", tmp_path / "ok", tmp_path / "store.duckdb"
    shutil.copytree(full_dir, bad_dir); shutil.copytree(full_dir, ok_dir)
    with pytest.raises(BarEvaluationStoreFailure):
        ingest_legacy_daily_evaluations(bad_dir, store_db, expected_count=5, run_id="bad_cnt")
    ingest_legacy_daily_evaluations(ok_dir, store_db, expected_count=4, run_id="ok_cnt")
    runs = query_bar_evaluation_runs(store_db)
    assert len(runs) == 4 and {r["neutralization_mode"] for r in runs} == {"raw", "industry", "market_cap", "both"}


def test_raw_subset_keeps_signal_day_sample(tmp_path) -> None:
    """R1 #2: ['raw'] and default 4-mode run evaluate raw on the identical tradable sample."""
    from contextlib import closing
    from backtest_and_analysis.price_fetcher import PriceFetcher
    from tools.agent_harness.time_series_analysis import publish_daily_bar_evaluation

    dates = pd.bdate_range("2024-01-02", periods=14)
    stocks = [f"{i:06d}.XSHG" for i in range(1, 13)]
    db = tmp_path / "sample.duckdb"
    _seed_pipeline_4mode_db(db, dates, stocks, stock_a_out_slice=(3, 6))
    wide = pd.DataFrame(np.random.default_rng(17).normal(size=(14, 12)), index=dates, columns=stocks)
    seen = []
    with closing(PriceFetcher(duckdb_path=str(db), price_table="price_data_daily")) as fetcher:
        px = fetcher.fetch(stocks, "2024-01-02", "2024-01-19", future_periods=5)
        for key, modes in [("all", None), ("raw", ["raw"])]:
            out = tmp_path / key
            out.mkdir()
            cfg = dict(duckdb_path=str(db), price_table="price_data_daily", neutralization_modes=modes,
                       neutralization={"min_stocks": 5, "min_group": 2}, _bar_evaluation_directory=out)
            ret = publish_daily_bar_evaluation(
                cfg, factors=wide, pricing=px, price_fetcher=fetcher,
                factor_name="F", pool_name="static", periods=(1,), n_quantiles=2, execution_lag=1,
            )
            seen.append(ret["ic"].loc["2024-01-05", "1D"])
    np.testing.assert_allclose(seen, [3 / 11, 3 / 11], rtol=0, atol=1e-14)


@pytest.mark.parametrize("modes", [3, {"raw": True}, [], ["invalid_mode"]])
def test_neutralization_modes_rejects_bad_nested_values(modes) -> None:
    """R1 #3: nested config and validator reject non-sequences and invalid mode names with ValueError."""
    import run_analysis_main as ram
    from tools.agent_harness.result_content import resolve_effective_analysis_config

    db = {"duckdb_path": "input.duckdb", "results_duckdb_path": "output.duckdb"}
    with pytest.raises(ValueError):
        resolve_effective_analysis_config({"database": db, "neutralization_modes": modes}, default_config={})
    with pytest.raises(ValueError):
        ram._validate_main_run_config({**db, "neutralization_modes": modes},
                                      materialize_only=False, mining_only=False)


def test_neutralization_modes_reads_nested_top_level_and_yaml(tmp_path) -> None:
    """R1 #3: nested top-level JSON override and strict YAML schema both preserve neutralization_modes."""
    import yaml
    from tools.agent_harness.result_content import resolve_effective_analysis_config
    from utils.config.schemas.synthesis import SynthesisPipelineConfig, load_synthesis_config_dict

    cfg = {"database": {"duckdb_path": "input.duckdb"}, "neutralization_modes": ["raw"]}
    assert resolve_effective_analysis_config(cfg, default_config={})["neutralization_modes"] == ["raw"]
    yaml_path = tmp_path / "pipeline.yaml"
    yaml_path.write_text(yaml.safe_dump({
        "database": {"duckdb_path": "in.duckdb", "price_table": "px", "factor_table": "fx", "fundamental_table": "fd"},
        "results_database": {"duckdb_path": "out.duckdb", "output_table": "res", "monthly_output_table": "mres"},
        "analysis_period": {"start_date": "2024-01-02", "end_date": "2024-01-12"},
        "analysis_settings": {"factor_dir": "factors", "neutralization_modes": ["raw"]},
        "dynamic_pools": {"main": {"enabled": True}},
    }), encoding="utf-8")
    loaded = load_synthesis_config_dict(yaml_path, config_root=None, schema=SynthesisPipelineConfig)
    assert loaded["analysis_settings"]["neutralization_modes"] == ["raw"]


def test_four_mode_publish_without_legacy_minimum(_variant_panel, tmp_path) -> None:
    """R1 #4: return_legacy_results=False skips legacy 50-row minimum on default 4-mode path."""
    from tools.agent_harness.time_series_analysis import publish_daily_bar_evaluation

    _, stocks, wide, db, _, _ = _variant_panel
    with _open_px(db, stocks) as (fetcher, pricing):
        out = publish_daily_bar_evaluation(
            dict(duckdb_path=str(db), price_table=fetcher.price_table, _bar_evaluation_directory=tmp_path,
                 neutralization={"min_stocks": 3, "min_group": 2}),
            factor_name="F", pool_name="static", factors=wide.iloc[:3], pricing=pricing,
            price_fetcher=fetcher, periods=(1,), n_quantiles=2, execution_lag=1,
            return_legacy_results=False,
        )
    assert out is None
    assert len(list(tmp_path.glob("*/summary.json"))) == 4


@pytest.mark.parametrize(
    "drop_sql, explicit_modes, expected_modes",
    [
        ("", None, ("raw", "industry", "market_cap", "both")),
        ("DROP TABLE factor_data; DROP TABLE industry_membership", None, ("raw",)),
        ("DROP TABLE industry_membership", None, ("raw",)),
        ("DROP TABLE factor_data; DROP TABLE industry_membership", ["industry"], None),
        ("DROP TABLE factor_data; DROP TABLE industry_membership", ["raw", "industry", "market_cap", "both"], None),
    ],
)
def test_price_only_db_auto_degrade_vs_explicit_fail_fast(
    _variant_panel, tmp_path, caplog, drop_sql, explicit_modes, expected_modes,
) -> None:
    """price-only DB auto-degrades to raw when modes omitted; explicit non-raw fails fast."""
    import shutil, duckdb
    from tools.agent_harness.time_series_analysis import (
        publish_daily_bar_evaluation, resolve_daily_neutralization_modes,
    )

    _, stocks, wide, _, source, _ = _variant_panel
    db = tmp_path / "case.duckdb"
    shutil.copyfile(source, db)
    if drop_sql:
        with duckdb.connect(str(db)) as conn:
            conn.execute(drop_sql)
    cfg = dict(
        duckdb_path=str(db), price_table="price_data_daily", _bar_evaluation_directory=tmp_path / "out",
        neutralization={"min_stocks": 3, "min_group": 2},
    )
    if explicit_modes is not None:
        cfg["neutralization_modes"] = explicit_modes
    with _open_px(db, stocks) as (fetcher, pricing):
        if expected_modes is None:
            with pytest.raises((RuntimeError, ValueError, duckdb.Error)):
                publish_daily_bar_evaluation(
                    cfg, factor_name="F", pool_name="static", factors=wide.iloc[:4], pricing=pricing,
                    price_fetcher=fetcher, periods=(1,), n_quantiles=2, execution_lag=1,
                    return_legacy_results=False,
                )
        else:
            with caplog.at_level("WARNING"):
                assert resolve_daily_neutralization_modes(cfg) == expected_modes
                publish_daily_bar_evaluation(
                    cfg, factor_name="F", pool_name="static", factors=wide.iloc[:4], pricing=pricing,
                    price_fetcher=fetcher, periods=(1,), n_quantiles=2, execution_lag=1,
                    return_legacy_results=False,
                )
            summaries = [json.loads(p.read_text(encoding="utf-8")) for p in (tmp_path / "out").glob("*/summary.json")]
            modes = tuple(sorted(s["data_identity"]["neutralization"]["mode"] for s in summaries))
            assert modes == tuple(sorted(expected_modes))
            if drop_sql:
                assert any("falling back to ('raw',)" in rec.message for rec in caplog.records)


@pytest.mark.parametrize("modes", [None, ["industry"], ["raw", "industry", "market_cap", "both"]])
def test_missing_industry_table(_variant_panel, tmp_path, modes):
    """R1: auto-degrade keeps tradable mask when only industry_membership is missing; explicit industry fails fast."""
    from shutil import copyfile
    import duckdb
    from tools.agent_harness.time_series_analysis import publish_daily_bar_evaluation

    _, stocks, wide, _, source, _ = _variant_panel
    db, out = tmp_path / "market.duckdb", tmp_path / "out"
    copyfile(source, db)
    with duckdb.connect(str(db)) as conn:
        conn.execute("DROP TABLE industry_membership")
    cfg = dict(duckdb_path=str(db), price_table="price_data_daily",
               _bar_evaluation_directory=out, neutralization_modes=modes)
    with _open_px(db, stocks) as (fetcher, pricing):
        kw = dict(factors=wide, pricing=pricing, price_fetcher=fetcher, factor_name="F",
                  pool_name="static", periods=(1,), n_quantiles=2, execution_lag=1,
                  return_legacy_results=False)
        if modes is not None:
            with pytest.raises((RuntimeError, ValueError, duckdb.Error), match="industry_membership"):
                publish_daily_bar_evaluation(cfg, **kw)
            assert not list(out.glob("*/summary.json"))
            return
        publish_daily_bar_evaluation(cfg, **kw)
    summary, = (json.loads(p.read_text()) for p in out.glob("*/summary.json"))
    assert [r["valid_count"] for r in summary["cross_sections"] if r["signal_timestamp"][8:10] in {"05", "08", "09"}] == [11, 11, 11]


@pytest.mark.parametrize("modes", [None, ["raw"]])
def test_price_only_with_tradable_state(_variant_panel, tmp_path, modes):
    """R2 (I4): double-missing factor_data/industry_membership still applies price tradable state."""
    from shutil import copyfile
    import duckdb
    from tools.agent_harness.time_series_analysis import publish_daily_bar_evaluation

    _, stocks, wide, _, source, _ = _variant_panel
    db, out = tmp_path / "market.duckdb", tmp_path / "out"
    copyfile(source, db)
    with duckdb.connect(str(db)) as conn:
        conn.execute("DROP TABLE industry_membership; DROP TABLE factor_data")
    cfg = dict(duckdb_path=str(db), price_table="price_data_daily",
               _bar_evaluation_directory=out, neutralization_modes=modes)
    with _open_px(db, stocks) as (fetcher, pricing):
        publish_daily_bar_evaluation(
            cfg, factors=wide, pricing=pricing, price_fetcher=fetcher,
            factor_name="F", pool_name="static", periods=(1,), n_quantiles=2,
            execution_lag=1, return_legacy_results=False,
        )
    summary, = (json.loads(p.read_text()) for p in out.glob("*/summary.json"))
    rows = {r["signal_timestamp"][:10]: r["valid_count"] for r in summary["cross_sections"]}
    assert [rows[f"2024-01-{d:02d}"] for d in (4, 5, 8, 9, 10)] == [12, 11, 11, 11, 12]
    assert summary["data_identity"]["neutralization"]["sample_scope"] == "pool_intersect_tradable"


@pytest.mark.parametrize("kind", ["partial_dataframe", "partial_multiindex", "no_context_default", "partial_unfiltered", "tz_raw_df", "tz_raw_mi", "tz_no_ctx_df"])
def test_raw_compat_preserves_pool_membership(_variant_panel, tmp_path, kind):
    """R4/A: raw compat paths apply naive/tz-aware DataFrame/MultiIndex pool_mask uniformly."""
    import shutil, duckdb
    from tools.agent_harness.time_series_analysis import publish_daily_bar_evaluation
    dates, stocks, wide, _, source, _ = _variant_panel
    db, out = tmp_path / "partial.duckdb", tmp_path / "artifacts"; shutil.copyfile(source, db)
    with duckdb.connect(str(db)) as conn:
        conn.execute("DROP TABLE factor_data; DROP TABLE industry_membership; ALTER TABLE price_data_daily DROP COLUMN is_new_stock")
    if kind.startswith("tz_"):
        wide = wide.tz_localize("Asia/Shanghai")
    members = wide.notna()
    if kind.startswith("tz_"):
        members.iloc[3:5, -1] = False
    else:
        members.loc[dates[2], stocks[0]] = False
    is_mi = kind in ("partial_multiindex", "tz_raw_mi")
    mask = None if kind == "partial_unfiltered" else (members.stack().loc[lambda s: s].index if is_mi else members)
    cfg = dict(price_table="price_data_daily", _bar_evaluation_directory=out)
    if kind not in ("no_context_default", "tz_no_ctx_df"):
        cfg.update(duckdb_path=str(db), neutralization_modes=["raw"])
    with _open_px(db, stocks) as (fetcher, pricing):
        result = publish_daily_bar_evaluation(cfg, factors=wide, pricing=pricing, price_fetcher=fetcher, factor_name="F", pool_name="P", periods=(1,), n_quantiles=2, execution_lag=1, pool_mask=mask, return_legacy_results=True)
    summary, = (json.loads(p.read_text(encoding="utf-8")) for p in out.glob("*/summary.json"))
    counts = {r["signal_timestamp"]: r["valid_count"] for r in summary["cross_sections"]}
    scope = summary["data_identity"]["neutralization"]["sample_scope"]
    assert "ic" in result
    if kind.startswith("tz_"):
        assert [counts[f"2024-01-{d}T07:00:00Z"] for d in ("04", "05", "08", "09")] == [12, 11, 11, 12] and scope == "pool_only"
    else:
        assert (counts["2024-01-04T07:00:00Z"], scope) == ((12, "unfiltered") if kind == "partial_unfiltered" else (11, "pool_only"))


def test_publish_prefix_with_future_exposure_change(_variant_panel, tmp_path):
    """R3 (I1): future price/cap/industry perturbation leaves <=2024-01-08 4-mode ICs identical."""
    from shutil import copyfile
    import duckdb
    from tools.agent_harness.time_series_analysis import publish_daily_bar_evaluation
    _, stocks, wide, _, db, perturbed = _variant_panel
    changed = tmp_path / "changed.duckdb"; copyfile(perturbed, changed)
    with duckdb.connect(str(changed)) as conn:
        conn.execute("UPDATE factor_data SET natural_log_of_market_cap = -natural_log_of_market_cap WHERE date >= '2024-01-11'; UPDATE industry_membership SET sw_l1_code = 'FUTURE' WHERE date >= '2024-01-11'")
    prefixes = []
    for source in (db, changed):
        out = tmp_path / source.stem
        with _open_px(source, stocks) as (fetcher, pricing):
            publish_daily_bar_evaluation(dict(duckdb_path=str(source), price_table="price_data_daily", _bar_evaluation_directory=out, neutralization={"min_stocks": 5, "min_group": 2}), factors=wide, pricing=pricing, price_fetcher=fetcher, factor_name="F", pool_name="P", periods=(1,), n_quantiles=2, execution_lag=1, return_legacy_results=False)
        prefixes.append({a["data_identity"]["neutralization"]["mode"]: {r["signal_timestamp"]: r["spearman_ic"] for r in a["cross_sections"] if r["signal_timestamp"] <= "2024-01-08T07:00:00Z"} for a in (json.loads(p.read_text(encoding="utf-8")) for p in out.glob("*/summary.json"))})
    assert len(prefixes[0]) == 4 and all(prefixes[0].values()) and prefixes[0] == prefixes[1]


def test_static_default_modes_real_scheme_b_single_write(_variant_panel, tmp_path):
    """R3: fast default-suite real MarketFactorValueStore single raw write/read assertion."""
    from unittest.mock import patch
    import backtest_and_analysis.analysis_runner.factor_execution as fe
    from backtest_and_analysis.result_writer import ResultWriter
    from utils.factor_base import FactorBase
    from utils.market_factor.store import MarketFactorValueStore
    dates, stocks, wide, _, db, _ = _variant_panel
    legacy_db, eval_dir = tmp_path / "legacy.duckdb", tmp_path / "bar_eval"; eval_dir.mkdir()
    writer = ResultWriter(str(legacy_db), "factor_analysis_results", db_backend="duckdb", duckdb_path=str(legacy_db), export_parquet=False)
    cfg = {"duckdb_path": str(db), "price_table": "price_data_daily", "fundamental_table": "factor_data", "industry_table": "industry_membership", "ic_periods": [1], "n_quantiles": 2, "execution_lag": 1, "min_cross_section_size": 3, "neutralization": {"min_stocks": 5, "min_group": 2}, "_bar_evaluation_directory": eval_dir}
    class DemoStatic(FactorBase):
        def _get_raw_data_for_factor(self): return self._fetch_raw_data(["close"], table_name="price_data_daily")
        def calculate_factor(self, data): return data.pivot(index="date", columns="code", values="close").sort_index()
    factor = DemoStatic(db_connection=None, factor_name="DemoStatic", start_date=dates[0].strftime("%Y-%m-%d"), end_date=dates[-1].strftime("%Y-%m-%d"), stock_pool=list(stocks), duckdb_path=str(db), price_table="price_data_daily", pit_enabled=False)
    with _open_px(db, stocks) as (fetcher, _), patch.object(MarketFactorValueStore, "append_factor_values", autospec=True, side_effect=MarketFactorValueStore.append_factor_values) as write:
        assert fe.analyze_factor_static(factor, fetcher, None, writer, None, cfg, persist_duckdb=False) is True and write.call_count == 1
    store = MarketFactorValueStore.beside_results_database(legacy_db)
    assert len(list(eval_dir.glob("*/summary.json"))) == 4 and store.list_identities()["factor_id"].tolist() == ["DemoStatic"] and len(store.read_factor_values()) == len(write.call_args.args[1])


@pytest.mark.parametrize("case", ["stale_factor_missing", "rebind_stale_factor_missing", "tampered_forward_return", "tampered_after_rebind"])
def test_precomputed_labels_integrity_and_stale_rebind(_variant_panel, case: str) -> None:
    """CB6-a/CB6-b: reject stale factor_missing rebind and forward_return tampering."""
    from dataclasses import replace
    from backtest_and_analysis.evaluation.labels import UnifiedReturnLabeler
    from backtest_and_analysis.price_fetcher import PriceFetcher
    from backtest_and_analysis.time_series import evaluator as ts_eval
    from backtest_and_analysis.time_series.factor_bridge import bar_factor_frame
    from slots.jq_ashare_local import daily_slot_config
    from slots.jq_ashare_local.feed import AShareDailyEvaluationFeed
    from utils.contracts.bar_contracts import ContractValidationError

    dates, stocks, factors, clean_db, _, _ = _variant_panel
    start_s, end_s = dates[0].strftime("%Y-%m-%d"), dates[-1].strftime("%Y-%m-%d")
    fetcher = PriceFetcher(clean_db, "price_data_daily")
    try:
        pricing = fetcher.fetch(stocks, start_s, end_s, future_periods=0)
        slot = fetcher.daily_evaluation_slot(pricing, daily_slot_config(start=start_s, end=end_s))
        slot = replace(slot, bar_feed=AShareDailyEvaluationFeed(slot.bar_feed))
        grid = slot.calendar.bar_grid("1d")
        ts_keys = grid.set_index(pd.to_datetime(grid.session_id)).timestamp_utc
        f_full = bar_factor_frame(factors.set_axis(pd.DatetimeIndex(dates.map(ts_keys))))
        lbl_kw = dict(frequency="1d", start_date=start_s, end_date=end_s, instruments=stocks, horizons=(1,), entry_offset_bars=1)
        if case in ("stale_factor_missing", "rebind_stale_factor_missing"):
            f_missing = f_full.assign(factor_value=f_full.factor_value.mask(f_full.instrument_id.eq(stocks[0])))
            base_lbl = UnifiedReturnLabeler.from_slot(slot).label(factors=f_missing, capture_data_identity=True, **lbl_kw)
            with pytest.raises(ContractValidationError, match="stale factor_missing"):
                if case == "rebind_stale_factor_missing":
                    ts_eval.rebind_labels_for_factor(base_lbl, f_full)
                else:
                    ts_eval.evaluate_slot(slot, f_full, analysis_mode="cross_sectional", precomputed_labels=base_lbl, **lbl_kw)
        elif case == "tampered_forward_return":
            base_lbl = UnifiedReturnLabeler.from_slot(slot).label(factors=f_full, capture_data_identity=True, **lbl_kw)
            tampered = base_lbl.copy()
            tampered.attrs = dict(base_lbl.attrs)
            tampered["forward_return"] = -tampered["forward_return"]
            with pytest.raises(ContractValidationError, match="labels_content_sha256"):
                ts_eval.evaluate_slot(slot, f_full, analysis_mode="cross_sectional", precomputed_labels=tampered, **lbl_kw)
        else:
            base_lbl = UnifiedReturnLabeler.from_slot(slot).label(factors=f_full, capture_data_identity=True, **lbl_kw)
            row0 = base_lbl.loc[base_lbl.status.eq("valid")].iloc[0]
            v_sub = f_full.assign(factor_value=f_full.factor_value.mask(f_full.timestamp_utc.eq(row0.signal_timestamp) & f_full.instrument_id.eq(row0.instrument_id)))
            rebound = ts_eval.rebind_labels_for_factor(base_lbl, v_sub)
            rebound["forward_return"] = -rebound["forward_return"]
            with pytest.raises(ContractValidationError, match="content digest mismatch after rebind"):
                ts_eval.evaluate_slot(slot, v_sub, analysis_mode="cross_sectional", precomputed_labels=rebound, **lbl_kw)
    finally:
        fetcher.close()


def test_missing_market_cap_outputs_nan_never_winsorized_or_industry_only() -> None:
    """CB2-a: single-stock and full-day missing market cap produce NaN in market_cap/both."""
    factor_df, cap_df, ind_df, pool_mask, tradable = _make_panel(n_days=6, n_stocks=20, seed=11)
    cap_missing = cap_df.copy()
    cap_missing.iloc[1, 3] = np.nan
    cap_missing.iloc[3, :] = np.nan
    variants = generate_neutralized_variants(
        factor_df, pool_mask=pool_mask, tradable_rows=tradable,
        market_cap_wide=cap_missing, industry_wide=ind_df,
        min_group=5, industry_missing="unknown", min_stocks=5,
    )
    for mode in ("market_cap", "both"):
        assert np.isnan(variants[mode].iloc[1, 3])
        assert np.isfinite(variants[mode].iloc[1, 0])
        assert variants[mode].iloc[3, :].isna().all()
    assert variants["industry"].iloc[3, :].notna().all()
    none_variants = generate_neutralized_variants(
        factor_df, modes=("market_cap", "both"), pool_mask=pool_mask, tradable_rows=tradable,
        market_cap_wide=None, industry_wide=ind_df,
        min_group=5, industry_missing="unknown", min_stocks=5,
    )
    for mode in ("market_cap", "both"):
        assert none_variants[mode].isna().all().all()


@pytest.mark.parametrize(
    ("drop_sql", "modes", "match"),
    [
        ("ALTER TABLE factor_data DROP COLUMN natural_log_of_market_cap", None, None),
        ("ALTER TABLE factor_data DROP COLUMN natural_log_of_market_cap", ["market_cap"], "natural_log_of_market_cap"),
        ("ALTER TABLE factor_data DROP COLUMN natural_log_of_market_cap", ["both"], "natural_log_of_market_cap"),
        ("ALTER TABLE industry_membership DROP COLUMN sw_l1_code", ["industry"], "sw_l1_code"),
    ],
)
def test_missing_exposure_column_degrades_or_fails_fast(_variant_panel, tmp_path, drop_sql, modes, match) -> None:
    """CB2-b: missing exposure column degrades auto-default to raw and fails fast explicitly."""
    from shutil import copyfile
    import duckdb
    from tools.agent_harness.time_series_analysis import publish_daily_bar_evaluation

    _, stocks, wide, _, source, _ = _variant_panel
    db, out = tmp_path / "missing_col.duckdb", tmp_path / "out"
    copyfile(source, db)
    with duckdb.connect(str(db)) as conn:
        conn.execute(drop_sql)
    cfg = dict(duckdb_path=str(db), price_table="price_data_daily",
               _bar_evaluation_directory=out, neutralization_modes=modes)
    with _open_px(db, stocks) as (fetcher, pricing):
        kw = dict(factors=wide, pricing=pricing, price_fetcher=fetcher, factor_name="F",
                  pool_name="static", periods=(1,), n_quantiles=2, execution_lag=1,
                  return_legacy_results=False)
        if modes is not None:
            with pytest.raises(ValueError, match=match):
                publish_daily_bar_evaluation(cfg, **kw)
            assert not list(out.glob("*/summary.json"))
            return
        publish_daily_bar_evaluation(cfg, **kw)
    summaries = [json.loads(p.read_text(encoding="utf-8")) for p in out.glob("*/summary.json")]
    assert len(summaries) == 1
    assert summaries[0]["data_identity"]["neutralization"]["mode"] == "raw"


def test_attribution_group_hash_persisted_and_sensitive(_variant_panel, tmp_path) -> None:
    """CB1-prod: same-batch 4 modes share attribution_group_hash; -F and cap updates diverge."""
    from shutil import copyfile
    import duckdb
    from tools.agent_harness.time_series_analysis import publish_daily_bar_evaluation

    _, stocks, wide, _, source, _ = _variant_panel
    db_v1, db_v2 = tmp_path / "v1.duckdb", tmp_path / "v2.duckdb"
    copyfile(source, db_v1)
    copyfile(source, db_v2)
    with duckdb.connect(str(db_v2)) as conn:
        conn.execute("UPDATE factor_data SET natural_log_of_market_cap = natural_log_of_market_cap + 0.5")

    out_4 = tmp_path / "out_4"
    out_neg = tmp_path / "out_neg"
    out_cap = tmp_path / "out_cap"
    neu_cfg = {"min_stocks": 5, "min_group": 2}
    with _open_px(db_v1, stocks) as (fetcher, pricing):
        publish_daily_bar_evaluation(
            dict(duckdb_path=str(db_v1), price_table="price_data_daily", _bar_evaluation_directory=out_4, neutralization=neu_cfg),
            factors=wide, pricing=pricing, price_fetcher=fetcher, factor_name="F",
            pool_name="P", periods=(1,), n_quantiles=2, execution_lag=1, return_legacy_results=False,
        )
        publish_daily_bar_evaluation(
            dict(duckdb_path=str(db_v1), price_table="price_data_daily", _bar_evaluation_directory=out_neg, neutralization_modes=["raw"], neutralization=neu_cfg),
            factors=-wide, pricing=pricing, price_fetcher=fetcher, factor_name="F",
            pool_name="P", periods=(1,), n_quantiles=2, execution_lag=1, return_legacy_results=False,
        )
    with _open_px(db_v2, stocks) as (fetcher, pricing):
        publish_daily_bar_evaluation(
            dict(duckdb_path=str(db_v2), price_table="price_data_daily", _bar_evaluation_directory=out_cap, neutralization_modes=["both"], neutralization=neu_cfg),
            factors=wide, pricing=pricing, price_fetcher=fetcher, factor_name="F",
            pool_name="P", periods=(1,), n_quantiles=2, execution_lag=1, return_legacy_results=False,
        )

    s4 = [json.loads(p.read_text(encoding="utf-8")) for p in out_4.glob("*/summary.json")]
    assert len(s4) == 4
    hashes_4 = {s["data_identity"]["attribution_group_hash"] for s in s4}
    raw_shas_4 = {s["data_identity"]["raw_factor_values_sha256"] for s in s4}
    assert len(hashes_4) == 1 and len(raw_shas_4) == 1
    h_base = next(iter(hashes_4))
    raw_sha_base = next(iter(raw_shas_4))

    s_neg, = (json.loads(p.read_text(encoding="utf-8")) for p in out_neg.glob("*/summary.json"))
    assert s_neg["data_identity"]["attribution_group_hash"] != h_base
    assert s_neg["data_identity"]["raw_factor_values_sha256"] != raw_sha_base

    s_cap, = (json.loads(p.read_text(encoding="utf-8")) for p in out_cap.glob("*/summary.json"))
    assert s_cap["data_identity"]["attribution_group_hash"] != h_base


@pytest.mark.parametrize("same_source", [True, False])
def test_attribution_identity_tracks_raw_source(_variant_panel, tmp_path, same_source: bool) -> None:
    """R2 (CB-1): subset-invariant attribution group and raw source bound into identity_hash."""
    from tools.agent_harness.time_series_analysis import (
        ingest_legacy_daily_evaluations, publish_daily_bar_evaluation,
    )
    _, stocks, wide, _, db, _ = _variant_panel
    modes_a, modes_b = (None, ["raw"]) if same_source else (["industry"], ["industry"])
    values_a, values_b = (wide, wide) if same_source else (wide * 0 + 1, wide * 0 - 1)
    results = tmp_path / "results.duckdb"
    with _open_px(db, stocks) as (fetcher, pricing):
        for i, (modes, values) in enumerate(((modes_a, values_a), (modes_b, values_b))):
            out = tmp_path / str(i)
            cfg = dict(
                duckdb_path=str(db), price_table="price_data_daily",
                _bar_evaluation_directory=out, neutralization_modes=modes,
                neutralization={"min_stocks": 5, "min_group": 2},
            )
            publish_daily_bar_evaluation(
                cfg, factors=values, pricing=pricing,
                price_fetcher=fetcher, factor_name="F", pool_name="static", periods=(1,),
                n_quantiles=2, execution_lag=1, return_legacy_results=False,
            )
            receipt = ingest_legacy_daily_evaluations(
                out, results, expected_count=4 if modes is None else 1, run_id=str(i),
            )
    assert receipt["results_db"]["runs"][0]["status"] == ("noop" if same_source else "inserted")


def test_precomputed_labels_reject_changed_entry_time(_variant_panel) -> None:
    """R2 (CB-6/I2): mutating execution entry_timestamp breaks label content digest."""
    from dataclasses import replace
    from backtest_and_analysis.evaluation.labels import UnifiedReturnLabeler
    from backtest_and_analysis.time_series.evaluator import evaluate_slot
    from backtest_and_analysis.time_series.factor_bridge import bar_factor_frame
    from slots.jq_ashare_local import daily_slot_config
    from slots.jq_ashare_local.feed import AShareDailyEvaluationFeed
    from utils.contracts.bar_contracts import ContractValidationError
    dates, stocks, factors, clean_db, _, _ = _variant_panel
    start, end = dates[0].strftime("%Y-%m-%d"), dates[-1].strftime("%Y-%m-%d")
    with _open_px(clean_db, stocks) as (fetcher, pricing):
        slot = fetcher.daily_evaluation_slot(pricing, daily_slot_config(start=start, end=end))
        slot = replace(slot, bar_feed=AShareDailyEvaluationFeed(slot.bar_feed))
        grid = slot.calendar.bar_grid("1d")
        keys = grid.set_index(pd.to_datetime(grid.session_id)).timestamp_utc
        values = bar_factor_frame(factors.set_axis(pd.DatetimeIndex(dates.map(keys))))
        kw = dict(frequency="1d", start_date=start, end_date=end, instruments=stocks, horizons=(1,), entry_offset_bars=1)
        labels = UnifiedReturnLabeler.from_slot(slot).label(factors=values, capture_data_identity=True, **kw)
        valid = labels.status.eq("valid")
        assert valid.any()
        labels.loc[valid, "entry_timestamp"] += pd.Timedelta(days=2)
        with pytest.raises(ContractValidationError, match="digest|integrity"):
            evaluate_slot(slot, values, analysis_mode="cross_sectional", precomputed_labels=labels, **kw)


@pytest.mark.parametrize("entry", ["single", "variants"])
def test_non_raw_publish_requires_raw_source(_variant_panel, tmp_path, entry: str) -> None:
    """R2 (CB-1): non-raw publication fails closed without raw_factor_values_sha256 or raw_factor_df."""
    from tools.agent_harness.time_series_analysis import (
        publish_legacy_daily_evaluation, publish_legacy_daily_evaluation_variants,
    )
    _, stocks, wide, _, db, _ = _variant_panel
    with _open_px(db, stocks) as (fetcher, pricing):
        kw = dict(
            pricing=pricing, price_fetcher=fetcher, factor_id="F", pool_name="static",
            horizons=(1,), entry_offset_bars=1, n_quantiles=2,
        )
        with pytest.raises(ValueError, match="raw_factor_values_sha256|raw_factor_df"):
            if entry == "single":
                publish_legacy_daily_evaluation(
                    tmp_path / "single", factors=wide, neutralization_meta={"mode": "industry"}, **kw,
                )
            else:
                publish_legacy_daily_evaluation_variants(
                    tmp_path / "variants", variants={"industry": wide},
                    neutralization_meta={"industry": {"mode": "industry"}}, **kw,
                )


def test_raw_identity_tracks_attribution_parameters(_variant_panel, tmp_path) -> None:
    """R3 (CB-1): changing common neutralization params produces distinct raw identity_hash."""
    from tools.agent_harness.time_series_analysis import (
        ingest_legacy_daily_evaluations, publish_daily_bar_evaluation,
    )
    _, stocks, wide, _, db, _ = _variant_panel
    results = tmp_path / "results.duckdb"
    identities, group_hashes = [], []
    with _open_px(db, stocks) as (fetcher, pricing):
        for min_group in (2, 5):
            out = tmp_path / str(min_group)
            cfg = dict(
                duckdb_path=str(db), price_table="price_data_daily",
                _bar_evaluation_directory=out, neutralization_modes=["raw"],
                neutralization={"min_stocks": 5, "min_group": min_group},
            )
            publish_daily_bar_evaluation(
                cfg, factors=wide, pricing=pricing,
                price_fetcher=fetcher, factor_name="F", pool_name="static", periods=(1,),
                n_quantiles=2, execution_lag=1, return_legacy_results=False,
            )
            summary, = (json.loads(p.read_text(encoding="utf-8")) for p in out.glob("*/summary.json"))
            group_hashes.append(summary["data_identity"]["attribution_group_hash"])
            receipt = ingest_legacy_daily_evaluations(
                out, results, expected_count=1, run_id=str(min_group),
            )["results_db"]
            assert receipt["status"] == "inserted"
            identities.append(receipt["identity_hash"])
    assert len(set(identities)) == 2
    assert len(set(group_hashes)) == 2
