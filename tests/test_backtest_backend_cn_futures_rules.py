"""Spec-First and invariant tests for shared CN futures execution rules."""
from __future__ import annotations

import copy, json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
import duckdb, numpy as np, pandas as pd, pyarrow as pa, pyarrow.parquet as pq, pytest

from data_pipeline.loaders.market_bar_importer import import_market_bars
from market_db_samples import declare_futures_bars
from slots.cn_futures import build_cn_futures_slot
from slots.cn_futures.rules import (
    DEFAULT_RULES_PATH, LIMIT_REFERENCE_PREV_CLOSE, CnFuturesRulesError, build_rule_tables,
    fee, limit_prices, load_cn_futures_rules, load_cn_futures_rules_from_bytes, margin_rate, order_rejected, parse_cn_futures_rules,
)
from utils.config import load_yaml_raw
from utils.session_calendar import SessionCalendar


def _base_payload() -> dict:
    return load_yaml_raw(DEFAULT_RULES_PATH)


@pytest.fixture(scope="module")
def _synthetic_cn_slot_and_bars():
    start, end = "2025-12-30", "2026-01-07"
    cal = SessionCalendar("SHFE_CU", start, end, rth_reference_calendar="SHFE_Day")
    grid_1d = cal.bar_grid("1d", start, end, view="ETH", bucket_strategy="segment_anchored")
    sessions = list(grid_1d["session_id"].astype(str))
    opens = pd.DatetimeIndex([cal.session_on(d, "ETH").segments[0][0] for d in sessions], tz="UTC")
    contracts, meta_rows, bar_frames = ["CU2602.SHFE", "CU2603.SHFE"], [], []
    for idx, (cid, expiry) in enumerate(zip(contracts, ["2026-02", "2026-03"])):
        pv, px = 10.0 + idx * 5.0, 3500.0 + idx * 100.0 + np.arange(len(sessions)) * 10.0
        meta_rows.append(dict(
            instrument_id=cid, asset_class="futures", exchange="SHFE", timezone="Asia/Shanghai",
            contract_expiry=expiry, contract_month=expiry, price_adjustment="none", point_value=pv,
            calendar_id="SHFE_CU", product_root="CU", rth_reference_calendar="SHFE_Day",
        ))
        bar_frames.append(pd.DataFrame(dict(
            instrument_id=cid, timestamp_utc=opens, frequency="1d", open=px, high=px + 20.0, low=px - 15.0,
            close=px + 5.0, volume=100.0, money=100.0 * px * pv, factor=1.0, open_interest=500.0, source="synthetic", data_version="v1",
        )))
    conn = duckdb.connect(":memory:", config={"threads": 1})
    declare_futures_bars(conn, "SHFE")
    import_market_bars(conn, pd.concat(bar_frames, ignore_index=True), pd.DataFrame(meta_rows),
                       bucket_strategy="segment_anchored", legacy_compatibility=False)
    slot = build_cn_futures_slot(conn, product_root="CU", start=start, end=end, view="ETH")
    exec_bars = slot.bar_feed.read_execution_bars(
        contracts, "1d", start_utc=opens[0].to_pydatetime(), end_utc=grid_1d["timestamp_utc"].iloc[-1].to_pydatetime(),
    )
    payload = _base_payload()
    payload["products"]["CU"] = dict(payload["products"]["SYN"])
    payload["contracts"]["CU2602.SHFE"] = {"margin_rate": 0.15}
    yield slot, exec_bars, cal, sessions, parse_cn_futures_rules(payload)
    conn.close()


def test_fee_per_lot_and_notional_rate_exact():
    rules = load_cn_futures_rules()
    assert (fee("SYN2603.SHFE", "open", 5, 3500.0, rules=rules),
            fee("SYN2603.SHFE", "close_today", 2, 3500.0, rules=rules),
            fee("SYN2603.SHFE", "close", 4, 3500.0, rules=rules)) == (15.0, 12.0, 12.0)
    vec = fee("SYN2603.SHFE", ["open", "close", "close_today"], [5, 4, 2], [3500.0, 3510.0, 3520.0], rules=rules)
    np.testing.assert_array_equal(vec, np.array([15.0, 12.0, 12.0]))
    assert fee("SYN_RATE2605.SHFE", "open", 2, 4000.0, rules=rules, multiplier=10.0) == pytest.approx(8.0)
    assert fee("SYN_RATE2605.SHFE", "close_today", 2, 4000.0, rules=rules, multiplier=10.0) == pytest.approx(16.0)
    with pytest.raises(CnFuturesRulesError, match="multiplier"):
        fee("SYN_RATE2605.SHFE", "open", 2, 4000.0, rules=rules)


@pytest.mark.parametrize("offset,lots,price,match", [
    ("invalid", 1, 3500.0, "offset"), ("open", -1, 3500.0, "lots"), ("open", float("nan"), 3500.0, "lots"),
    ("open", True, 3500.0, "boolean"), ("open", 1, 0.0, "price"), ("open", 1, float("inf"), "price"),
])
def test_fee_rejects_invalid_inputs(offset, lots, price, match):
    with pytest.raises(CnFuturesRulesError, match=match):
        fee("SYN2603.SHFE", offset, lots, price, rules=load_cn_futures_rules())


def test_fee_mode_switch_requires_all_offset_values():
    payload = _base_payload()
    payload["contracts"]["SYN2602.SHFE"].update(fee_mode="notional_rate", fee_open=0.0001)
    with pytest.raises(CnFuturesRulesError, match="fee_close"):
        parse_cn_futures_rules(payload)


def test_limit_prices_and_order_rejection_spec_first():
    rules = load_cn_futures_rules()
    limits = limit_prices(pd.DataFrame({"close": [3500.0, 3501.0]}), "SYN2603.SHFE", rules=rules, prev_close=[3500.0, 3501.0])
    assert (limits.loc[0, "upper_limit"], limits.loc[0, "lower_limit"]) == (3675.0, 3325.0)
    assert (limits.loc[1, "upper_limit"], limits.loc[1, "lower_limit"]) == (3676.0, 3326.0)
    row0 = {"upper_limit": limits.loc[0, "upper_limit"], "lower_limit": limits.loc[0, "lower_limit"]}
    assert (order_rejected("buy", 3675.0, row0), order_rejected("sell", 3325.0, row0),
            order_rejected("sell", 3675.0, row0), order_rejected("buy", 3325.0, row0),
            order_rejected("buy", 3674.0, row0)) == (True, True, False, False, False)
    rejected = order_rejected(
        ["buy", "sell", "sell", "buy"], pd.DataFrame({"close": [3675.0, 3325.0, 3675.0, 3500.0]}),
        pd.DataFrame({"upper_limit": [3675.0] * 4, "lower_limit": [3325.0] * 4}),
    )
    np.testing.assert_array_equal(rejected, np.array([True, True, False, False]))
    assert 2 + sum(0 if r else d for r, d in zip(rejected, [1, -1, -1, 1])) == 2
    with pytest.raises(CnFuturesRulesError, match="session_id"):
        limit_prices(pd.DataFrame({"close": [3500.0, 3510.0]}), "SYN2603.SHFE", rules=rules)


def test_missing_limit_does_not_allow_fill():
    limits = {"upper_limit": np.nan, "lower_limit": np.nan}
    assert order_rejected("buy", 4000.0, limits) is True and order_rejected("sell", 4000.0, limits) is True


def test_limit_prices_accepts_date_session_labels():
    days = [pd.Timestamp(day).date() for day in ("2026-01-05", "2026-01-06")]
    bars = pd.DataFrame({"session_date": days, "close": [3500.0, 3600.0]})
    limits = limit_prices(bars, "SYN2603.SHFE", rules=load_cn_futures_rules())
    assert tuple(limits.iloc[1]) == (3500.0, 3675.0, 3325.0)


def test_margin_rate_contract_override_vs_product_default():
    rules = load_cn_futures_rules()
    assert (margin_rate("SYN2602.SHFE", rules=rules), margin_rate("SYN2603.SHFE", rules=rules)) == (0.15, 0.10)


def test_build_rule_tables_arrow_and_i2_calendar_consistency(_synthetic_cn_slot_and_bars, tmp_path: Path):
    slot, exec_bars, cal, sessions, rules = _synthetic_cn_slot_and_bars
    contracts = ["CU2602.SHFE", "CU2603.SHFE"]
    tables = build_rule_tables(contracts, exec_bars, slot, rules=rules,
                               initial_prev_close={"CU2602.SHFE": 3495.0, "CU2603.SHFE": 3595.0})
    assert (tables.rules_sha256, tables.limit_reference, tables.calendar_hash) == (
        rules.rules_sha256, LIMIT_REFERENCE_PREV_CLOSE, cal.calendar_hash
    )
    for name, table in (("fees", tables.fees), ("margin_rates", tables.margin_rates),
                        ("price_limits", tables.price_limits), ("trading_sessions", tables.trading_sessions)):
        assert isinstance(table, pa.Table)
        pq.write_table(table, tmp_path / f"{name}.parquet")
        assert pq.read_table(tmp_path / f"{name}.parquet").equals(table)

    fees_df = tables.fees.to_pandas().set_index("contract_id")
    assert (fees_df.loc["CU2602.SHFE", "point_value"], fees_df.loc["CU2603.SHFE", "point_value"]) == (10.0, 15.0)
    margin_df = tables.margin_rates.to_pandas().set_index("contract_id")
    assert (margin_df.loc["CU2602.SHFE", "margin_rate"], margin_df.loc["CU2603.SHFE", "margin_rate"]) == (0.15, 0.10)

    lim_df = tables.price_limits.to_pandas()
    grid_1d = cal.bar_grid("1d", sessions[0], sessions[-1], view="ETH", bucket_strategy="segment_anchored")
    keys_of = lambda df: set(zip(df["session_id"].astype(str), pd.DatetimeIndex(df["timestamp_utc"]).tz_convert("UTC")))
    assert keys_of(lim_df) == (keys_of(grid_1d) & keys_of(exec_bars))

    assert lim_df[(lim_df.contract_id == "CU2602.SHFE") & (lim_df.session_id == sessions[0])].iloc[0]["prev_close"] == 3495.0
    shifted = exec_bars.copy()
    shifted.loc[shifted.instrument_id == "CU2603.SHFE", "close"] += 200.0
    lim_shifted = build_rule_tables(contracts, shifted, slot, rules=rules).price_limits.to_pandas()
    pd.testing.assert_frame_equal(
        lim_df[lim_df.contract_id == "CU2602.SHFE"].iloc[1:].reset_index(drop=True),
        lim_shifted[lim_shifted.contract_id == "CU2602.SHFE"].iloc[1:].reset_index(drop=True),
    )
    assert lim_shifted[(lim_shifted.contract_id == "CU2603.SHFE") & (lim_shifted.session_id == sessions[1])].iloc[0]["prev_close"] == (
        shifted[(shifted.instrument_id == "CU2603.SHFE") & (shifted.session_id == sessions[0])]["close"].iloc[0]
    )

    rp = _base_payload(); rp["products"]["CU"] = dict(rp["products"]["SYN"])
    rp["contracts"]["CU2602.SHFE"] = {"fee_mode": "notional_rate", "fee_open": 0.0001, "fee_close": 0.00015, "fee_close_today": 0.0002}
    rr = parse_cn_futures_rules(rp)
    assert fee("CU2602.SHFE", "open", 3, 3500.0, rules=rr, slot=slot) == pytest.approx(10.5)
    assert fee("CU2602.SHFE", "close", 3, 3500.0, rules=rr, slot=slot) == pytest.approx(15.75)
    assert fee("CU2602.SHFE", "close_today", 3, 3500.0, rules=rr, slot=slot) == pytest.approx(21.0)
    rf = build_rule_tables(contracts, exec_bars, slot, rules=rr).fees.to_pandas().set_index("contract_id").loc["CU2602.SHFE"]
    assert (rf["fee_mode"], rf["fee_open"], rf["fee_close"], rf["fee_close_today"]) == ("notional_rate", 0.0001, 0.00015, 0.0002)

    sess_df = tables.trading_sessions.to_pandas()
    assert set(sess_df["session_id"].unique()) == set(sessions)
    assert {"2026-01-01", "2026-01-03"}.isdisjoint(set(sess_df["session_id"]))
    assert (sess_df.groupby("session_id")["segment_index"].count() > 1).any()
    with pytest.raises(CnFuturesRulesError, match="2026-01-01"):
        build_rule_tables(contracts, exec_bars.iloc[:1].assign(session_id="2026-01-01"), slot, rules=rules)


@pytest.mark.parametrize("freq,day,ts", [
    ("1d", "2025-12-31", "2026-01-01T01:00Z"), ("1d", "2025-12-31", "2025-12-31T04:00Z"),
    ("1d", "2026-01-05", "2026-01-05T06:59Z"), ("5m", "2026-01-06", "2026-01-05T13:01Z"),
])
def test_rule_tables_reject_timestamp_outside_session(_synthetic_cn_slot_and_bars, freq, day, ts):
    slot, _, _, _, rules = _synthetic_cn_slot_and_bars
    cid = "CU2602.SHFE"
    off_grid = pd.DataFrame({"instrument_id": [cid], "frequency": [freq], "session_id": [day],
                             "timestamp_utc": [pd.Timestamp(ts)], "close": [3500.0]})
    with pytest.raises(CnFuturesRulesError, match=day):
        build_rule_tables([cid], off_grid, slot, rules=rules)


@pytest.mark.parametrize("late_listing", [False, True], ids=["same-day", "staggered"])
def test_rule_table_initial_close_matches_single_contract(late_listing):
    calendar = SessionCalendar("SHFE_RB", "2026-01-05", "2026-01-07", rth_reference_calendar="SHFE_Day")
    grid = calendar.bar_grid("1d", "2026-01-05", "2026-01-07", view="ETH")
    universe = SimpleNamespace(instrument_spec=lambda _: SimpleNamespace(contract_multiplier=10.0))
    slot = SimpleNamespace(calendar=calendar, bar_feed=None, universe=universe)
    payload = _base_payload()
    payload["products"]["RB"] = dict(payload["products"]["SYN"])
    rules = parse_cn_futures_rules(payload)
    initial = {"RB2605.SHFE": 3400.0, "RB2610.SHFE": 3500.0}
    bars = pd.concat([
        grid[["session_id", "timestamp_utc"]].iloc[int(late_listing and cid == "RB2610.SHFE"):].assign(
            instrument_id=cid, frequency="1d", close=price + 10.0,
        )
        for cid, price in initial.items()
    ], ignore_index=True)
    result = build_rule_tables(list(initial), bars, slot, rules=rules, initial_prev_close=initial)
    limits = result.price_limits.to_pandas()
    for cid, price in initial.items():
        contract_bars = bars.loc[bars.instrument_id == cid].reset_index(drop=True)
        expected = limit_prices(contract_bars, cid, rules=rules, calendar=calendar, initial_prev_close=price)
        actual = limits.loc[limits.contract_id == cid, expected.columns].reset_index(drop=True)
        pd.testing.assert_frame_equal(actual, expected)
        if cid == "RB2610.SHFE":
            assert tuple(actual.iloc[0]) == (3500.0, 3675.0, 3325.0)


def test_limit_band_does_not_skip_open_session(_synthetic_cn_slot_and_bars):
    slot, bars, _, _, rules = _synthetic_cn_slot_and_bars
    cid, days = "CU2602.SHFE", ["2025-12-31", "2026-01-06"]
    gap = bars.loc[(bars.instrument_id == cid) & bars.session_id.isin(days)].copy()
    gap["close"] = [3500.0, 4001.0]
    row = next(r for r in build_rule_tables([cid], gap, slot, rules=rules).price_limits.to_pylist() if r["session_id"] == days[-1])
    assert row["prev_close"] is None


def test_limit_band_does_not_substitute_missing_terminal_bar(_synthetic_cn_slot_and_bars):
    slot, _, _, _, rules = _synthetic_cn_slot_and_bars
    cid = "CU2602.SHFE"
    bars = pd.DataFrame({
        "instrument_id": [cid] * 3, "frequency": ["5m"] * 3, "session_id": ["2026-01-05", "2026-01-05", "2026-01-06"],
        "timestamp_utc": pd.to_datetime(["2026-01-05T06:50Z", "2026-01-05T06:55Z", "2026-01-05T13:00Z"], utc=True),
        "close": [3400.0, 3500.0, 3500.0],
    })
    full = build_rule_tables([cid], bars, slot, rules=rules).price_limits.to_pylist()[-1]
    gap = build_rule_tables([cid], bars.drop(index=1), slot, rules=rules).price_limits.to_pylist()[-1]
    assert (full["prev_close"], full["lower_limit"], gap["prev_close"]) == (3500.0, 3325.0, None)
    assert order_rejected("sell", 3325.0, gap) is True


def test_rules_sha256_changes_on_any_mutation_and_schema_validation(tmp_path: Path):
    base = _base_payload(); r_orig = parse_cn_futures_rules(base)
    m1 = copy.deepcopy(base); m1["products"]["SYN"]["fee_open"] = 3.01
    m2 = copy.deepcopy(base); m2["contracts"]["SYN2602.SHFE"]["margin_rate"] = 0.16
    assert parse_cn_futures_rules(m1).rules_sha256 != r_orig.rules_sha256
    assert parse_cn_futures_rules(m2).rules_sha256 != r_orig.rules_sha256
    with pytest.raises(CnFuturesRulesError, match="not found"):
        load_cn_futures_rules(tmp_path / "missing.json")


@pytest.mark.parametrize("table,key,field,value", [
    ("products", "SYN", "fee_open", 9.0), ("contracts", "SYN2602.SHFE", "margin_rate", 0.20),
])
def test_rule_hash_identifies_immutable_parameters(table, key, field, value):
    rules = parse_cn_futures_rules(_base_payload())
    before = (rules.rules_sha256, rules.resolve("SYN2602.SHFE"))
    with pytest.raises(TypeError):
        getattr(rules, table)[key][field] = value
    assert (rules.rules_sha256, rules.resolve("SYN2602.SHFE")) == before


@pytest.mark.parametrize("mutator,match", [
    (lambda p: p.pop("limit_reference"), "limit_reference"), (lambda p: p["products"]["SYN"].pop("tick_size"), "tick_size"),
    (lambda p: p["products"]["SYN"].__setitem__("margin_rate", float("nan")), "margin_rate"),
    (lambda p: p["products"]["SYN"].__setitem__("fee_open", float("inf")), "fee_open"),
    (lambda p: p["products"]["SYN"].__setitem__("limit_pct", 1.0), "limit_pct"),
    (lambda p: p["products"]["SYN"].__setitem__("tick_size", 0.0), "tick_size"),
    (lambda p: p["products"]["SYN"].__setitem__("fee_mode", "bogus"), "fee_mode"),
    (lambda p: p["products"]["SYN"].__setitem__("fee_open", True), "fee_open"),
    (lambda p: p.__setitem__("schema_version", "cn_futures_rules.v999"), "schema_version"),
])
def test_rules_validation_fail_closed(mutator, match):
    payload = _base_payload(); mutator(payload)
    with pytest.raises(CnFuturesRulesError, match=match):
        parse_cn_futures_rules(payload)


def test_limit_prices_i1_prefix_invariance_and_nan_close(_synthetic_cn_slot_and_bars):
    slot, _, _, _, slot_rules = _synthetic_cn_slot_and_bars
    rules = load_cn_futures_rules()
    daily = pd.DataFrame({"session_id": ["2026-01-05", "2026-01-06", "2026-01-07"], "close": [3500.0, 3540.0, 3580.0]})
    full_d = limit_prices(daily, "SYN2603.SHFE", rules=rules)
    assert np.isnan(full_d.loc[0, "upper_limit"]) and full_d.loc[1, "upper_limit"] == 3675.0
    mut_d = daily.copy(); mut_d.loc[2:, "close"] = 999999.0
    pd.testing.assert_frame_equal(limit_prices(daily.iloc[:2], "SYN2603.SHFE", rules=rules), full_d.iloc[:2])
    pd.testing.assert_frame_equal(limit_prices(mut_d, "SYN2603.SHFE", rules=rules).iloc[:2], full_d.iloc[:2])
    with pytest.raises(CnFuturesRulesError, match="one row per session"):
        limit_prices(pd.DataFrame({"session_id": ["2026-01-05", "2026-01-05"], "close": [3490.0, 3500.0]}), "SYN2603.SHFE", rules=rules)

    cid = "CU2602.SHFE"
    bars_5m = pd.DataFrame({
        "instrument_id": [cid] * 4, "frequency": ["5m"] * 4,
        "session_id": ["2026-01-05", "2026-01-05", "2026-01-06", "2026-01-06"],
        "timestamp_utc": pd.to_datetime(["2026-01-05T06:50Z", "2026-01-05T06:55Z", "2026-01-05T13:00Z", "2026-01-05T13:05Z"], utc=True),
        "close": [3490.0, 3500.0, 3520.0, 3540.0],
    })
    full_5m = build_rule_tables([cid], bars_5m, slot, rules=slot_rules).price_limits.to_pandas()
    mut_5m = bars_5m.copy(); mut_5m.loc[3:, "close"] = 999999.0
    pd.testing.assert_frame_equal(build_rule_tables([cid], bars_5m.iloc[:3], slot, rules=slot_rules).price_limits.to_pandas(), full_5m.iloc[:3])
    pd.testing.assert_frame_equal(build_rule_tables([cid], mut_5m, slot, rules=slot_rules).price_limits.to_pandas().iloc[:3], full_5m.iloc[:3])
    nan_5m = bars_5m.copy(); nan_5m.loc[1, "close"] = np.nan
    nan_out = build_rule_tables([cid], nan_5m, slot, rules=slot_rules).price_limits.to_pandas()
    assert np.isnan(nan_out.loc[2, "prev_close"]) and np.isnan(nan_out.loc[2, "upper_limit"])


@pytest.mark.parametrize("column,labels", [
    ("session_id", ["2026-01-05", pd.Timestamp("2026-01-06", tz="Asia/Shanghai")]),
    ("session_date", [pd.Timestamp(d).date() for d in ("2026-01-05", "2026-01-06")]),
    ("session_id", [datetime(2026, 1, 5), datetime(2026, 1, 6, tzinfo=timezone(timedelta(hours=8)))]),
    ("session_date", [pd.Timestamp("2026-01-05"), pd.Timestamp("2026-01-06", tz="Asia/Shanghai")]),
])
def test_rule_tables_normalize_session_labels(_synthetic_cn_slot_and_bars, column, labels):
    slot, bars, _, _, rules = _synthetic_cn_slot_and_bars
    cid = "CU2602.SHFE"
    bars = bars.loc[bars.instrument_id.eq(cid) & bars.session_id.isin(
        ["2026-01-05", "2026-01-06"]
    )].sort_values("timestamp_utc").reset_index(drop=True)
    bars = bars.rename(columns={"session_id": column}).assign(close=[3500., 3600.])
    bars[column] = pd.Series(labels, dtype=object)
    assert tuple(limit_prices(bars, cid, rules=rules).iloc[1]) == (3500., 3675., 3325.)
    row = build_rule_tables([cid], bars, slot, rules=rules).price_limits.to_pylist()[1]
    assert (row["session_id"], row["prev_close"], row["upper_limit"], row["lower_limit"]) == (
        "2026-01-06", 3500., 3675., 3325.
    )


@pytest.mark.parametrize("bad_label,match", [
    (None, "None"),
    (pd.NaT, "NaT"),
    ("2026-13-01", "2026-13-01"),
    (pd.Timestamp("2026-01-05 09:30"), "09:30"),
    (pd.Timestamp("2026-01-06 00:01", tz="Asia/Shanghai"), "00:01"),
])
def test_session_labels_reject_invalid_values(_synthetic_cn_slot_and_bars, bad_label, match):
    slot, bars, _, _, rules = _synthetic_cn_slot_and_bars
    cid = "CU2602.SHFE"
    sample = bars.loc[bars.instrument_id.eq(cid) & bars.session_id.isin(
        ["2026-01-05", "2026-01-06"]
    )].sort_values("timestamp_utc").reset_index(drop=True).assign(close=[3500., 3600.])
    sample["session_id"] = pd.Series([bad_label, "2026-01-06"], dtype=object)
    with pytest.raises(CnFuturesRulesError, match=match):
        limit_prices(sample, cid, rules=rules)
    with pytest.raises(CnFuturesRulesError, match=match):
        build_rule_tables([cid], sample, slot, rules=rules)


def test_session_column_rejects_both_session_id_and_session_date(_synthetic_cn_slot_and_bars):
    slot, bars, _, _, rules = _synthetic_cn_slot_and_bars
    cid = "CU2602.SHFE"
    sample = bars.loc[bars.instrument_id.eq(cid) & bars.session_id.isin(
        ["2026-01-05", "2026-01-06"]
    )].sort_values("timestamp_utc").reset_index(drop=True).assign(close=[3500., 3600.])
    sample["session_date"] = sample["session_id"]
    with pytest.raises(CnFuturesRulesError, match="not both"):
        limit_prices(sample, cid, rules=rules)
    with pytest.raises(CnFuturesRulesError, match="not both"):
        build_rule_tables([cid], sample, slot, rules=rules)


@pytest.mark.parametrize("source,kind", [
    ("arg", "both"), ("column", "both"), ("empty", "both"),
    ("arg", "null"), ("column", "null"),
])
def test_session_validation_across_price_paths(_synthetic_cn_slot_and_bars, source, kind):
    slot, bars, _, _, rules = _synthetic_cn_slot_and_bars
    cid = "CU2602.SHFE"
    sample = bars.loc[bars.instrument_id.eq(cid)].iloc[:1].copy()
    if kind == "both":
        sample["session_date"] = sample["session_id"]
    else:
        sample["session_id"] = None
    kwargs = {"prev_close": 3500.} if source == "arg" else {}
    if source == "column":
        sample["prev_close"] = 3500.
    if source == "empty":
        sample = sample.iloc[:0]
    match = "only one" if kind == "both" else "None"
    with pytest.raises(CnFuturesRulesError, match=match):
        limit_prices(sample, cid, rules=rules, **kwargs)
    if source == "empty":
        with pytest.raises(CnFuturesRulesError, match=match):
            build_rule_tables([cid], sample, slot, rules=rules)


def test_build_rule_tables_lot_size_and_rules_sha_unchanged(_synthetic_cn_slot_and_bars):
    """A2: lot_size comes from slot.universe.instrument_spec and keeps rules_sha256 unchanged."""
    import dataclasses
    from utils.slots.contracts import InstrumentSpec

    slot, bars, _, _, rules = _synthetic_cn_slot_and_bars
    base_sha = load_cn_futures_rules().rules_sha256
    assert rules.rules_sha256 == parse_cn_futures_rules(json.loads(json.dumps({
        "schema_version": rules.schema_version, "limit_reference": rules.limit_reference,
        "products": {k: dict(v) for k, v in rules.products.items()},
        "contracts": {k: dict(v) for k, v in rules.contracts.items()},
    }))).rules_sha256
    assert base_sha == load_cn_futures_rules().rules_sha256
    cid = "CU2602.SHFE"
    lot5_uni = SimpleNamespace(
        instrument_spec=lambda c: InstrumentSpec(c, "futures", "CNY", lot_size=5 if c == cid else 1, contract_multiplier=10.0)
    )
    lot5_slot = SimpleNamespace(calendar=slot.calendar, bar_feed=slot.bar_feed, universe=lot5_uni)
    fees = build_rule_tables([cid, "CU2603.SHFE"], bars, lot5_slot, rules=rules).fees.to_pandas().set_index("contract_id")
    assert (int(fees.loc[cid, "lot_size"]), int(fees.loc["CU2603.SHFE", "lot_size"])) == (5, 1)
    bad_uni = SimpleNamespace(instrument_spec=lambda c: SimpleNamespace(contract_multiplier=10.0, lot_size=0))
    bad_slot = SimpleNamespace(calendar=slot.calendar, bar_feed=slot.bar_feed, universe=bad_uni)
    with pytest.raises(CnFuturesRulesError, match="lot_size"):
        build_rule_tables([cid], bars.iloc[:1], bad_slot, rules=rules)
    assert rules.resolve(cid).lot_size == 1
    assert dataclasses.replace(rules.resolve(cid), lot_size=5).lot_size == 5


def test_rules_accept_integral_lot_size(_synthetic_cn_slot_and_bars):
    """A2: rules accept numbers.Integral lot_size (e.g. np.int64) matching InstrumentSpec."""
    from utils.slots.contracts import InstrumentSpec

    base, _, _, _, rules = _synthetic_cn_slot_and_bars
    cid = "CU2602.SHFE"
    spec = InstrumentSpec(cid, "futures", "CNY", lot_size=np.int64(5))
    slot = SimpleNamespace(bar_feed=base.bar_feed, universe=SimpleNamespace(instrument_spec=lambda _: spec))
    assert rules.resolve(cid, slot=slot).lot_size == 5


@pytest.mark.parametrize("bad,match", [
    (pd.Timestamp("0000-01-01"), "0-01-01"),
    (np.datetime64(2**55, "D"), "98643495813558"),
])
def test_session_labels_reject_out_of_range_dates(_synthetic_cn_slot_and_bars, bad, match):
    slot, bars, _, _, rules = _synthetic_cn_slot_and_bars
    cid = "CU2602.SHFE"
    sample = bars.loc[bars.instrument_id.eq(cid)].iloc[:1].copy()
    sample["session_id"] = pd.Series([bad], index=sample.index, dtype=object)
    with pytest.raises(CnFuturesRulesError, match=match):
        limit_prices(sample, cid, rules=rules)
    with pytest.raises(CnFuturesRulesError, match=match):
        build_rule_tables([cid], sample, slot, rules=rules)


def test_maintenance_margin_rate_defaults_hash_invariance_and_bounds(_synthetic_cn_slot_and_bars):
    """B1: omitting maintenance_margin_rate preserves rules_sha256 & margin_rate; bounds enforced."""
    slot, bars, _, _, _ = _synthetic_cn_slot_and_bars
    base_raw = _base_payload()
    base_rules = parse_cn_futures_rules(base_raw)
    assert base_rules.rules_sha256 == load_cn_futures_rules().rules_sha256 == (
        "737060527300cfecedd60bf67d2c3c8d7cc87fce4c05bbc2ac74142e9c1f3030"
    )
    assert base_rules.resolve("SYN2603.SHFE").maintenance_margin_rate == 0.1
    assert base_rules.resolve("SYN2602.SHFE").maintenance_margin_rate == 0.15

    # Export includes maintenance_margin_rate defaulting to margin_rate without altering margin_rate column
    p = copy.deepcopy(base_raw)
    p["products"]["CU"] = dict(p["products"]["SYN"])
    p["contracts"]["CU2602.SHFE"] = {"margin_rate": 0.15}
    tbl = build_rule_tables(["CU2602.SHFE", "CU2603.SHFE"], bars, slot, rules=parse_cn_futures_rules(p))
    mdf = tbl.margin_rates.to_pandas().set_index("contract_id")
    assert list(mdf["margin_rate"]) == [0.15, 0.10]
    assert list(mdf["maintenance_margin_rate"]) == [0.15, 0.10]

    # Explicit maintenance_margin_rate <= margin_rate succeeds and overrides product/contract
    p["products"]["CU"]["maintenance_margin_rate"] = 0.08
    p["contracts"]["CU2602.SHFE"]["maintenance_margin_rate"] = 0.12
    r_mm = parse_cn_futures_rules(p)
    assert r_mm.resolve("CU2603.SHFE").maintenance_margin_rate == 0.08
    assert r_mm.resolve("CU2602.SHFE").maintenance_margin_rate == 0.12
    mdf_mm = build_rule_tables(["CU2602.SHFE", "CU2603.SHFE"], bars, slot, rules=r_mm).margin_rates.to_pandas().set_index("contract_id")
    assert list(mdf_mm["maintenance_margin_rate"]) == [0.12, 0.08]

    # Bounds: > margin_rate (product), <= 0, and contract margin_rate lowered below product maintenance_margin_rate
    for bad in (
        lambda d: d["products"]["SYN"].update(maintenance_margin_rate=0.11),
        lambda d: d["products"]["SYN"].update(maintenance_margin_rate=0.0),
        lambda d: (d["products"]["SYN"].update(maintenance_margin_rate=0.08), d["contracts"].update({"SYN2603.SHFE": {"margin_rate": 0.05}})),
    ):
        q = copy.deepcopy(base_raw)
        bad(q)
        with pytest.raises(CnFuturesRulesError, match="maintenance_margin_rate"):
            parse_cn_futures_rules(q)


def test_load_cn_futures_rules_from_bytes_yaml_and_json_boundaries():
    """Leader ruling (I5): shared bytes parser accepts empty extends + 1e-1 in YAML, rejects invalid forms."""
    yaml_ok = (
        "extends: []\n"
        "schema_version: cn_futures_rules.v1\n"
        "limit_reference: prev_close\n"
        "contracts: {}\n"
        "products:\n"
        "  RB:\n"
        "    fee_mode: notional_rate\n"
        "    fee_open: 0.0001\n"
        "    fee_close: 0.0001\n"
        "    fee_close_today: 0.0001\n"
        "    margin_rate: 1e-1\n"
        "    limit_pct: 0.1\n"
        "    tick_size: 1.0\n"
    ).encode("utf-8")
    rs_yaml = load_cn_futures_rules_from_bytes(yaml_ok, suffix=".yaml", label="ok.yaml")
    assert rs_yaml.resolve("RB2605.SHFE").margin_rate == 0.1

    for bad_extends, match in (
        ('extends: "base.yaml"\n', "non-empty extends"),
        ('extends: ["base.yaml"]\n', "non-empty extends"),
        ("extends: 123\n", "extends must be str or list"),
    ):
        bad_bytes = yaml_ok.replace(b"extends: []\n", bad_extends.encode("utf-8"))
        with pytest.raises(CnFuturesRulesError, match=match):
            load_cn_futures_rules_from_bytes(bad_bytes, suffix=".yaml", label="bad.yaml")

    json_payload = _base_payload()
    json_payload["extends"] = []
    with pytest.raises(CnFuturesRulesError, match="extends"):
        load_cn_futures_rules_from_bytes(json.dumps(json_payload).encode("utf-8"), suffix=".json", label="bad.json")
