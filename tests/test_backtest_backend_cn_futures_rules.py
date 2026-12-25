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
from utils.contracts.execution_rules import (
    DEFAULT_RULES_PATH, LIMIT_REFERENCE_PREV_CLOSE, SCHEMA_VERSION, ExecutionRulesError, build_rule_tables,
    fee, limit_prices, load_execution_rules, load_execution_rules_from_bytes, margin_rate, order_rejected, parse_execution_rules,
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
    yield slot, exec_bars, cal, sessions, parse_execution_rules(payload)
    conn.close()


def test_fee_per_lot_and_notional_rate_exact():
    rules = load_execution_rules()
    assert (fee("SYN2603.SHFE", "open", 5, 3500.0, rules=rules),
            fee("SYN2603.SHFE", "close_today", 2, 3500.0, rules=rules),
            fee("SYN2603.SHFE", "close", 4, 3500.0, rules=rules)) == (15.0, 12.0, 12.0)
    vec = fee("SYN2603.SHFE", ["open", "close", "close_today"], [5, 4, 2], [3500.0, 3510.0, 3520.0], rules=rules)
    np.testing.assert_array_equal(vec, np.array([15.0, 12.0, 12.0]))
    assert fee("SYN_RATE2605.SHFE", "open", 2, 4000.0, rules=rules, multiplier=10.0) == pytest.approx(8.0)
    assert fee("SYN_RATE2605.SHFE", "close_today", 2, 4000.0, rules=rules, multiplier=10.0) == pytest.approx(16.0)
    with pytest.raises(ExecutionRulesError, match="multiplier"):
        fee("SYN_RATE2605.SHFE", "open", 2, 4000.0, rules=rules)


@pytest.mark.parametrize("offset,lots,price,match", [
    ("invalid", 1, 3500.0, "offset"), ("open", -1, 3500.0, "lots"), ("open", float("nan"), 3500.0, "lots"),
    ("open", True, 3500.0, "boolean"), ("open", 1, 0.0, "price"), ("open", 1, float("inf"), "price"),
])
def test_fee_rejects_invalid_inputs(offset, lots, price, match):
    with pytest.raises(ExecutionRulesError, match=match):
        fee("SYN2603.SHFE", offset, lots, price, rules=load_execution_rules())


def test_fee_mode_switch_requires_all_offset_values():
    payload = _base_payload()
    payload["contracts"]["SYN2602.SHFE"].update(fee_mode="notional_rate", fee_open=0.0001)
    with pytest.raises(ExecutionRulesError, match="fee_close"):
        parse_execution_rules(payload)


def test_limit_prices_and_order_rejection_spec_first():
    rules = load_execution_rules()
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
    with pytest.raises(ExecutionRulesError, match="session_id"):
        limit_prices(pd.DataFrame({"close": [3500.0, 3510.0]}), "SYN2603.SHFE", rules=rules)


def test_missing_limit_does_not_allow_fill():
    limits = {"upper_limit": np.nan, "lower_limit": np.nan}
    assert order_rejected("buy", 4000.0, limits) is True and order_rejected("sell", 4000.0, limits) is True


def test_limit_prices_accepts_date_session_labels():
    days = [pd.Timestamp(day).date() for day in ("2026-01-05", "2026-01-06")]
    bars = pd.DataFrame({"session_date": days, "close": [3500.0, 3600.0]})
    limits = limit_prices(bars, "SYN2603.SHFE", rules=load_execution_rules())
    assert tuple(limits.iloc[1]) == (3500.0, 3675.0, 3325.0)


def test_margin_rate_contract_override_vs_product_default():
    rules = load_execution_rules()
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
    rr = parse_execution_rules(rp)
    assert fee("CU2602.SHFE", "open", 3, 3500.0, rules=rr, slot=slot) == pytest.approx(10.5)
    assert fee("CU2602.SHFE", "close", 3, 3500.0, rules=rr, slot=slot) == pytest.approx(15.75)
    assert fee("CU2602.SHFE", "close_today", 3, 3500.0, rules=rr, slot=slot) == pytest.approx(21.0)
    rf = build_rule_tables(contracts, exec_bars, slot, rules=rr).fees.to_pandas().set_index("contract_id").loc["CU2602.SHFE"]
    assert (rf["fee_mode"], rf["fee_open"], rf["fee_close"], rf["fee_close_today"]) == ("notional_rate", 0.0001, 0.00015, 0.0002)

    sess_df = tables.trading_sessions.to_pandas()
    assert set(sess_df["session_id"].unique()) == set(sessions)
    assert {"2026-01-01", "2026-01-03"}.isdisjoint(set(sess_df["session_id"]))
    assert (sess_df.groupby("session_id")["segment_index"].count() > 1).any()
    with pytest.raises(ExecutionRulesError, match="2026-01-01"):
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
    with pytest.raises(ExecutionRulesError, match=day):
        build_rule_tables([cid], off_grid, slot, rules=rules)


@pytest.mark.parametrize("late_listing", [False, True], ids=["same-day", "staggered"])
def test_rule_table_initial_close_matches_single_contract(late_listing):
    calendar = SessionCalendar("SHFE_RB", "2026-01-05", "2026-01-07", rth_reference_calendar="SHFE_Day")
    grid = calendar.bar_grid("1d", "2026-01-05", "2026-01-07", view="ETH")
    universe = SimpleNamespace(instrument_spec=lambda _: SimpleNamespace(contract_multiplier=10.0))
    slot = SimpleNamespace(calendar=calendar, bar_feed=None, universe=universe)
    payload = _base_payload()
    payload["products"]["RB"] = dict(payload["products"]["SYN"])
    rules = parse_execution_rules(payload)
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
    base = _base_payload(); r_orig = parse_execution_rules(base)
    m1 = copy.deepcopy(base); m1["products"]["SYN"]["fee_open"] = 3.01
    m2 = copy.deepcopy(base); m2["contracts"]["SYN2602.SHFE"]["margin_rate"] = 0.16
    assert parse_execution_rules(m1).rules_sha256 != r_orig.rules_sha256
    assert parse_execution_rules(m2).rules_sha256 != r_orig.rules_sha256
    with pytest.raises(ExecutionRulesError, match="not found"):
        load_execution_rules(tmp_path / "missing.json")


@pytest.mark.parametrize("table,key,field,value", [
    ("products", "SYN", "fee_open", 9.0), ("contracts", "SYN2602.SHFE", "margin_rate", 0.20),
])
def test_rule_hash_identifies_immutable_parameters(table, key, field, value):
    rules = parse_execution_rules(_base_payload())
    before = (rules.rules_sha256, rules.resolve("SYN2602.SHFE"))
    with pytest.raises(TypeError):
        getattr(rules, table)[key][field] = value
    assert (rules.rules_sha256, rules.resolve("SYN2602.SHFE")) == before


@pytest.mark.parametrize("mutator,match", [
    (lambda p: p["price_limit_model"].__setitem__("limit_reference", "none"), "limit_reference"),
    (lambda p: p["products"]["SYN"].pop("tick_size"), "tick_size"),
    (lambda p: p["products"]["SYN"].__setitem__("margin_rate", float("nan")), "margin_rate"),
    (lambda p: p["products"]["SYN"].__setitem__("fee_open", float("inf")), "fee_open"),
    (lambda p: p["products"]["SYN"].__setitem__("limit_pct", 1.0), "limit_pct"),
    (lambda p: p["products"]["SYN"].__setitem__("tick_size", 0.0), "tick_size"),
    (lambda p: p["products"]["SYN"].__setitem__("fee_mode", "bogus"), "fee_mode"),
    (lambda p: p["products"]["SYN"].__setitem__("fee_open", True), "fee_open"),
    (lambda p: p.__setitem__("schema_version", "cn_futures_rules.v1"), "schema_version"),
    (lambda p: p.__setitem__("schema_version", "cn_futures_rules.v999"), "schema_version"),
])
def test_rules_validation_fail_closed(mutator, match):
    payload = _base_payload(); mutator(payload)
    with pytest.raises(ExecutionRulesError, match=match):
        parse_execution_rules(payload)


def test_limit_prices_i1_prefix_invariance_and_nan_close(_synthetic_cn_slot_and_bars):
    slot, _, _, _, slot_rules = _synthetic_cn_slot_and_bars
    rules = load_execution_rules()
    daily = pd.DataFrame({"session_id": ["2026-01-05", "2026-01-06", "2026-01-07"], "close": [3500.0, 3540.0, 3580.0]})
    full_d = limit_prices(daily, "SYN2603.SHFE", rules=rules)
    assert np.isnan(full_d.loc[0, "upper_limit"]) and full_d.loc[1, "upper_limit"] == 3675.0
    mut_d = daily.copy(); mut_d.loc[2:, "close"] = 999999.0
    pd.testing.assert_frame_equal(limit_prices(daily.iloc[:2], "SYN2603.SHFE", rules=rules), full_d.iloc[:2])
    pd.testing.assert_frame_equal(limit_prices(mut_d, "SYN2603.SHFE", rules=rules).iloc[:2], full_d.iloc[:2])
    with pytest.raises(ExecutionRulesError, match="one row per session"):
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
    with pytest.raises(ExecutionRulesError, match=match):
        limit_prices(sample, cid, rules=rules)
    with pytest.raises(ExecutionRulesError, match=match):
        build_rule_tables([cid], sample, slot, rules=rules)


def test_session_column_rejects_both_session_id_and_session_date(_synthetic_cn_slot_and_bars):
    slot, bars, _, _, rules = _synthetic_cn_slot_and_bars
    cid = "CU2602.SHFE"
    sample = bars.loc[bars.instrument_id.eq(cid) & bars.session_id.isin(
        ["2026-01-05", "2026-01-06"]
    )].sort_values("timestamp_utc").reset_index(drop=True).assign(close=[3500., 3600.])
    sample["session_date"] = sample["session_id"]
    with pytest.raises(ExecutionRulesError, match="not both"):
        limit_prices(sample, cid, rules=rules)
    with pytest.raises(ExecutionRulesError, match="not both"):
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
    with pytest.raises(ExecutionRulesError, match=match):
        limit_prices(sample, cid, rules=rules, **kwargs)
    if source == "empty":
        with pytest.raises(ExecutionRulesError, match=match):
            build_rule_tables([cid], sample, slot, rules=rules)


def test_build_rule_tables_lot_size_and_rules_sha_unchanged(_synthetic_cn_slot_and_bars):
    """A2: lot_size comes from slot.universe.instrument_spec and keeps rules_sha256 unchanged."""
    import dataclasses
    from utils.slots.contracts import InstrumentSpec

    slot, bars, _, _, rules = _synthetic_cn_slot_and_bars
    base_sha = load_execution_rules().rules_sha256
    assert rules.rules_sha256 == parse_execution_rules(json.loads(json.dumps({
        "schema_version": rules.schema_version,
        "product_root_inference": rules.product_root_inference,
        "fee_model": rules.fee_model.model_dump(mode="json", exclude_none=True),
        "margin_model": rules.margin_model.model_dump(mode="json", exclude_none=True),
        "carry_model": rules.carry_model.model_dump(mode="json", exclude_none=True),
        "price_limit_model": rules.price_limit_model.model_dump(mode="json", exclude_none=True),
        "fill_model": rules.fill_model.model_dump(mode="json", exclude_none=True),
        "defaults": {k: dict(v) for k, v in rules.defaults.items()},
        "products": {k: dict(v) for k, v in rules.products.items()},
        "contracts": {k: dict(v) for k, v in rules.contracts.items()},
    }))).rules_sha256
    assert base_sha == load_execution_rules().rules_sha256
    cid = "CU2602.SHFE"
    lot5_uni = SimpleNamespace(
        instrument_spec=lambda c: InstrumentSpec(c, "futures", "CNY", lot_size=5 if c == cid else 1, contract_multiplier=10.0)
    )
    lot5_slot = SimpleNamespace(calendar=slot.calendar, bar_feed=slot.bar_feed, universe=lot5_uni)
    fees = build_rule_tables([cid, "CU2603.SHFE"], bars, lot5_slot, rules=rules).fees.to_pandas().set_index("contract_id")
    assert (int(fees.loc[cid, "lot_size"]), int(fees.loc["CU2603.SHFE", "lot_size"])) == (5, 1)
    bad_uni = SimpleNamespace(instrument_spec=lambda c: SimpleNamespace(contract_multiplier=10.0, lot_size=0))
    bad_slot = SimpleNamespace(calendar=slot.calendar, bar_feed=slot.bar_feed, universe=bad_uni)
    with pytest.raises(ExecutionRulesError, match="lot_size"):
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
    with pytest.raises(ExecutionRulesError, match=match):
        limit_prices(sample, cid, rules=rules)
    with pytest.raises(ExecutionRulesError, match=match):
        build_rule_tables([cid], sample, slot, rules=rules)


def test_maintenance_margin_rate_defaults_hash_invariance_and_bounds(_synthetic_cn_slot_and_bars):
    """B1: omitting maintenance_margin_rate preserves rules_sha256 & margin_rate; bounds enforced."""
    slot, bars, _, _, _ = _synthetic_cn_slot_and_bars
    base_raw = _base_payload()
    base_rules = parse_execution_rules(base_raw)
    assert base_rules.rules_hash == load_execution_rules().rules_sha256 == (
        "10872b706e340fd23c717bd2f1ff21697c1276080319327d6285aff8c4cf96eb"
    )
    assert base_rules.resolve("SYN2603.SHFE").maintenance_margin_rate == 0.1
    assert base_rules.resolve("SYN2602.SHFE").maintenance_margin_rate == 0.15

    # Export includes maintenance_margin_rate defaulting to margin_rate without altering margin_rate column
    p = copy.deepcopy(base_raw)
    p["products"]["CU"] = dict(p["products"]["SYN"])
    p["contracts"]["CU2602.SHFE"] = {"margin_rate": 0.15}
    tbl = build_rule_tables(["CU2602.SHFE", "CU2603.SHFE"], bars, slot, rules=parse_execution_rules(p))
    mdf = tbl.margin_rates.to_pandas().set_index("contract_id")
    assert list(mdf["margin_rate"]) == [0.15, 0.10]
    assert list(mdf["maintenance_margin_rate"]) == [0.15, 0.10]

    # Explicit maintenance_margin_rate <= margin_rate succeeds and overrides product/contract
    p["products"]["CU"]["maintenance_margin_rate"] = 0.08
    p["contracts"]["CU2602.SHFE"]["maintenance_margin_rate"] = 0.12
    r_mm = parse_execution_rules(p)
    assert r_mm.resolve("CU2603.SHFE").maintenance_margin_rate == 0.08
    assert r_mm.resolve("CU2602.SHFE").maintenance_margin_rate == 0.12
    mdf_mm = build_rule_tables(["CU2602.SHFE", "CU2603.SHFE"], bars, slot, rules=r_mm).margin_rates.to_pandas().set_index("contract_id")
    assert list(mdf_mm["maintenance_margin_rate"]) == [0.12, 0.08]

    # Bounds: > margin_rate (product), <= 0, and contract margin_rate lowered below product maintenance_margin_rate
    for bad in (
        lambda d: d["products"]["SYN"].update(maintenance_margin_rate=0.11),
        lambda d: d["products"]["SYN"].update(maintenance_margin_rate=0.0),
        lambda d: (d["products"]["SYN"].update(maintenance_margin_rate=0.08), d["contracts"].update({"SYN2603.SHFE": {"product_root": "SYN", "margin_rate": 0.05}})),
    ):
        q = copy.deepcopy(base_raw)
        bad(q)
        with pytest.raises(ExecutionRulesError, match="maintenance_margin_rate"):
            parse_execution_rules(q)


def test_load_cn_futures_rules_from_bytes_yaml_and_json_boundaries():
    """Leader ruling (I5): shared bytes parser accepts empty extends + 1e-1 in YAML, rejects invalid forms."""
    yaml_ok = (
        "extends: []\n"
        "schema_version: execution_rules.v1\n"
        "product_root_inference: prefix_alpha\n"
        "price_limit_model:\n"
        "  enabled: true\n"
        "  limit_reference: prev_close\n"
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
    rs_yaml = load_execution_rules_from_bytes(yaml_ok, suffix=".yaml", label="ok.yaml")
    assert rs_yaml.resolve("RB2605.SHFE").margin_rate == 0.1

    for bad_extends, match in (
        ('extends: "base.yaml"\n', "non-empty extends"),
        ('extends: ["base.yaml"]\n', "non-empty extends"),
        ("extends: 123\n", "extends must be str or list"),
    ):
        bad_bytes = yaml_ok.replace(b"extends: []\n", bad_extends.encode("utf-8"))
        with pytest.raises(ExecutionRulesError, match=match):
            load_execution_rules_from_bytes(bad_bytes, suffix=".yaml", label="bad.yaml")

    json_payload = _base_payload()
    json_payload["extends"] = []
    with pytest.raises(ExecutionRulesError, match="extends"):
        load_execution_rules_from_bytes(json.dumps(json_payload).encode("utf-8"), suffix=".json", label="bad.json")


def test_c1_cn_futures_yaml_is_native_v1_and_legacy_schema_fails_closed():
    """NERE-3268 (I3/I6): cn_futures/rules.yaml loads cleanly as execution_rules.v1 with zero warnings; legacy fails closed."""
    import warnings
    import yaml

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        rules = load_execution_rules(DEFAULT_RULES_PATH)
    assert not [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert rules.schema_version == SCHEMA_VERSION
    assert rules.product_root_inference == "prefix_alpha"
    assert rules.fee_model.supports_close_today is True
    assert rules.rules_hash == "10872b706e340fd23c717bd2f1ff21697c1276080319327d6285aff8c4cf96eb"

    # Field-by-field parity with pre-migration contract semantics.
    r_syn2602 = rules.resolve("SYN2602.SHFE")
    assert (r_syn2602.product_root, r_syn2602.fee_mode, r_syn2602.fee_open, r_syn2602.fee_close,
            r_syn2602.fee_close_today, r_syn2602.margin_rate, r_syn2602.limit_pct, r_syn2602.tick_size) == (
        "SYN", "per_lot", 3.0, 3.0, 6.0, 0.15, 0.05, 1.0
    )
    r_syn2603 = rules.resolve("SYN2603.SHFE")
    assert (r_syn2603.product_root, r_syn2603.margin_rate, r_syn2603.limit_pct, r_syn2603.tick_size) == (
        "SYN", 0.1, 0.05, 1.0
    )
    r_rate = rules.resolve("SYN_RATE2605.SHFE")
    assert (r_rate.product_root, r_rate.fee_mode, r_rate.fee_open, r_rate.fee_close_today,
            r_rate.margin_rate, r_rate.limit_pct, r_rate.tick_size) == (
        "SYN_RATE", "notional_rate", 0.0001, 0.0002, 0.12, 0.07, 0.5
    )

    # Legacy cn_futures_rules.v1 and unknown schemas must fail closed.
    for bad_schema in ("cn_futures_rules.v1", "unknown_rules.v9"):
        legacy_payload = {
            "schema_version": bad_schema,
            "limit_reference": "prev_close",
            "products": copy.deepcopy(_base_payload()["products"]),
            "contracts": {"SYN2602.SHFE": {"margin_rate": 0.15}},
        }
        with pytest.raises(ExecutionRulesError, match="schema_version"):
            parse_execution_rules(legacy_payload)
        with pytest.raises(ExecutionRulesError, match="schema_version"):
            load_execution_rules_from_bytes(yaml.safe_dump(legacy_payload).encode("utf-8"), suffix=".yaml")


def test_c2_four_level_deterministic_resolution_without_regex_guessing():
    """C2 (NERE-3167): 4-level lookup handles crypto aliases without prefix_alpha and fails closed on unknown."""
    perp_default = {
        "fee_mode": "notional_rate", "fee_open": 0.0005, "fee_close": 0.0005, "fee_close_today": 0.0005,
        "margin_rate": 0.05, "tick_size": 0.0001, "point_value": 1.0,
    }
    xyz_prod = {
        "fee_mode": "notional_rate", "fee_open": 0.009, "fee_close": 0.009, "fee_close_today": 0.009,
        "margin_rate": 0.25, "tick_size": 0.1, "point_value": 1.0,
    }
    rules = parse_execution_rules({
        "schema_version": SCHEMA_VERSION,
        "fee_model": {"kind": "maker_taker", "supports_close_today": False},
        "margin_model": {"kind": "isolated_cross_mmr", "liquidation_price_source": "mark_price"},
        "carry_model": {"kind": "funding_rate", "settlement_hours": [8]},
        "price_limit_model": {"enabled": False},
        "fill_model": {"kind": "l2_orderbook", "t_plus": 0},
        "defaults": {"linear_perp": perp_default},
        "products": {"xyz": xyz_prod, "BONK_META": {**perp_default, "margin_rate": 0.08}},
        "contracts": {
            "1000BONKUSDT.BINANCE": {**perp_default, "margin_rate": 0.12, "tick_size": 0.00001},
            "ETHUSDT.BINANCE": {"margin_rate": 0.04},
        },
    })
    assert rules.product_root_inference == "none"
    assert rules.price_limit_model.limit_reference == "none"

    # Level 1: exact contracts[cid] standalone match beats Level 2 and Level 3.
    r_bonk = rules.resolve("1000BONKUSDT.BINANCE", product_root="BONK_META", instrument_kind="linear_perp")
    assert (r_bonk.margin_rate, r_bonk.tick_size, r_bonk.limit_pct) == (0.12, 0.00001, None)

    # Level 1 partial override merges onto Level 3 defaults[instrument_kind].
    r_eth = rules.resolve("ETHUSDT.BINANCE", instrument_kind="linear_perp")
    assert (r_eth.margin_rate, r_eth.fee_open, r_eth.product_root) == (0.04, 0.0005, "ETHUSDT.BINANCE")

    # Level 2: explicit InstrumentSpec.product_root / instrument_metadata.product_root resolves products.
    spec_l2 = SimpleNamespace(contract_multiplier=1.0, lot_size=1, product_root="BONK_META")
    assert rules.resolve("1000BONK_ALT.BINANCE", instrument_spec=spec_l2).margin_rate == 0.08
    assert rules.resolve("1000BONK_ALT.BINANCE", instrument_metadata={"product_root": "BONK_META"}).margin_rate == 0.08

    # Level 3: defaults[linear_perp] handles crypto aliases; xyz:NVDA is NEVER truncated to products['xyz']!
    r_nvda = rules.resolve("xyz:NVDA.HYPERLIQUID", instrument_kind="linear_perp")
    assert (r_nvda.product_root, r_nvda.margin_rate, r_nvda.fee_open) == ("xyz:NVDA.HYPERLIQUID", 0.05, 0.0005)
    r_btc = rules.resolve("BTCUSDT.BINANCE", instrument_kind="linear_perp")
    assert (r_btc.product_root, r_btc.margin_rate) == ("BTCUSDT.BINANCE", 0.05)

    # Fail-closed: xyz:NVDA without metadata/kind does NOT fall back to products['xyz']; unknown fails closed.
    for unknown_cid, kw in (
        ("xyz:NVDA.HYPERLIQUID", {}),
        ("UNKNOWN.EXCHANGE", {}),
        ("UNKNOWN.EXCHANGE", {"instrument_kind": "spot"}),
        ("ETHUSDT.BINANCE", {}),
    ):
        with pytest.raises(ExecutionRulesError, match="Cannot resolve execution rules"):
            rules.resolve(unknown_cid, **kw)


@pytest.mark.parametrize("roll_gap", [50.0, -30.0])
def test_c3_i3_nonzero_roll_gap_v1_rule_tables_invariance(_synthetic_cn_slot_and_bars, roll_gap: float):
    """C3 (NERE-3167 / NERE-3268 / I3): non-zero roll gap (+50/-30) never contaminates adjacent contract limits."""
    slot, exec_bars, _, sessions, _ = _synthetic_cn_slot_and_bars
    payload = _base_payload()
    payload["products"]["CU"] = dict(payload["products"]["SYN"])
    payload["contracts"]["CU2602.SHFE"] = {"product_root": "CU", "margin_rate": 0.15}
    r_v1 = parse_execution_rules(payload)

    gapped = exec_bars.copy()
    gapped.loc[gapped["instrument_id"] == "CU2603.SHFE", "close"] += roll_gap
    contracts = ["CU2602.SHFE", "CU2603.SHFE"]
    t_v1 = build_rule_tables(contracts, gapped, slot, rules=r_v1)
    assert t_v1.rules_hash == r_v1.rules_hash

    # Roll gap on CU2603 must never contaminate CU2602's prev_close or price limit band.
    t_base = build_rule_tables(contracts, exec_bars, slot, rules=r_v1).price_limits.to_pandas()
    lim_v1 = t_v1.price_limits.to_pandas()
    pd.testing.assert_frame_equal(
        lim_v1[lim_v1["contract_id"] == "CU2602.SHFE"].reset_index(drop=True),
        t_base[t_base["contract_id"] == "CU2602.SHFE"].reset_index(drop=True),
    )
    cu2603_d1 = lim_v1[(lim_v1["contract_id"] == "CU2603.SHFE") & (lim_v1["session_id"] == sessions[1])].iloc[0]
    cu2603_d0_close = gapped[(gapped["instrument_id"] == "CU2603.SHFE") & (gapped["session_id"] == sessions[0])]["close"].iloc[0]
    assert cu2603_d1["prev_close"] == pytest.approx(cu2603_d0_close)


@pytest.mark.parametrize("mutator,match", [
    (lambda p: p.pop("schema_version"), "schema_version"),
    (lambda p: p.__setitem__("schema_version", "cn_futures_rules.v1"), "schema_version"),
    (lambda p: p.__setitem__("unexpected_top", 1), "unexpected_top"),
    (lambda p: p["fee_model"].__setitem__("extra_key", True), "extra_key"),
    (lambda p: p["products"]["SYN"].__setitem__("fee_open", -0.01), "fee_open"),
    (lambda p: p["products"]["SYN"].__setitem__("margin_rate", 1.05), "margin_rate"),
    (lambda p: p["products"]["SYN"].__setitem__("fee_mode", "invalid_mode"), "fee_mode"),
    (lambda p: p.__setitem__("product_root_inference", "regex_magic"), "product_root_inference"),
    (lambda p: p.__setitem__("carry_model", {"kind": "funding_rate", "settlement_hours": [0]}), "settlement_hours"),
    (lambda p: p.__setitem__("price_limit_model", {"enabled": True, "limit_reference": "none"}), "limit_reference"),
    (lambda p: p.__setitem__("price_limit_model", {"enabled": False, "limit_reference": "prev_close"}), "limit_reference"),
    (lambda p: p["products"]["SYN"].pop("limit_pct"), "limit_pct"),
    (lambda p: p.__setitem__("limit_reference", "none"), "limit_reference"),
])
def test_c4_pydantic_strict_forbid_and_bounds(mutator, match: str):
    """C4 (NERE-3167): Pydantic extra='forbid' and numeric bounds fail closed with ExecutionRulesError."""
    payload = _base_payload()
    mutator(payload)
    with pytest.raises(ExecutionRulesError, match=match):
        parse_execution_rules(payload)


def test_v1_contract_override_inherits_product_fields():
    """NERE-3167 / NERE-3268: execution_rules.v1 contract override with product_root inherits product fields."""
    import yaml

    cid = "SYN2603.SHFE"
    entry = dict(
        fee_mode="notional_rate", fee_open=0.001, fee_close=0.001, fee_close_today=0.001,
        margin_rate=0.2, limit_pct=0.1, tick_size=1,
    )
    payload = dict(
        schema_version=SCHEMA_VERSION,
        product_root_inference="prefix_alpha",
        price_limit_model={"enabled": True, "limit_reference": "prev_close"},
        products={"SYN": {**entry, "point_value": 10, "maintenance_margin_rate": 0.1}},
        contracts={cid: {**entry, "product_root": "SYN"}},
    )
    rules = load_execution_rules_from_bytes(yaml.safe_dump(payload).encode(), suffix=".yaml")
    rule = rules.resolve(cid)
    assert (rule.product_root, rule.point_value, rule.maintenance_margin_rate) == ("SYN", 10.0, 0.1)
    assert fee(cid, "open", 1, 100, rules=rules) == 1.0


def test_partial_override_uses_explicit_root_before_prefix():
    """NERE-3167 Gate1-R1 B4 (C2): parse defers runtime root/kind lookup so explicit root/defaults beat prefix_alpha."""
    cid = "1000SYN.EXCHANGE"
    entry = dict(
        fee_mode="per_lot", fee_open=1, fee_close=1, fee_close_today=1,
        margin_rate=0.2, limit_pct=0.1, tick_size=1,
    )
    rules = parse_execution_rules(dict(
        schema_version=SCHEMA_VERSION, product_root_inference="prefix_alpha",
        products={"SYN": entry}, defaults={"linear_perp": entry},
        contracts={cid: {"margin_rate": 0.3}},
    ))
    assert rules.resolve(cid, product_root="SYN").margin_rate == 0.3
    assert rules.resolve(cid, instrument_kind="linear_perp").margin_rate == 0.3
    with pytest.raises(ExecutionRulesError, match="Cannot infer product_root"):
        rules.resolve(cid)


@pytest.mark.parametrize("with_limit_pct", [True, False], ids=["conflict_rejected", "omitted_nan_band"])
def test_disabled_price_limits_cannot_yield_a_price_band(with_limit_pct: bool):
    """NERE-3167 Gate1-R1 B5 (C4): price_limit_model.enabled=False rejects limit_pct and never emits a band."""
    entry = dict(
        fee_mode="per_lot", fee_open=1, fee_close=1, fee_close_today=1,
        margin_rate=0.2, tick_size=1,
    )
    if with_limit_pct:
        entry["limit_pct"] = 0.1
    payload = dict(schema_version=SCHEMA_VERSION, price_limit_model={"enabled": False}, products={"SYN": entry})
    if with_limit_pct:
        with pytest.raises(ExecutionRulesError, match="limit_pct"):
            parse_execution_rules(payload)
    else:
        rules = parse_execution_rules(payload)
        limits = limit_prices(
            pd.DataFrame({"close": [103]}), "SYN2603.SHFE", rules=rules, product_root="SYN", prev_close=100,
        )
        assert limits[["upper_limit", "lower_limit"]].isna().all().all()


def test_partial_override_runtime_base_precedes_matching_prefix():
    """NERE-3167 Gate1-R2 B4 (C2): parse defers prefix validation so runtime explicit root/defaults precede prefix."""
    cid = "SYN2603.SHFE"
    entry = dict(
        fee_mode="notional_rate", fee_open=0.001, fee_close=0.001, fee_close_today=0.001,
        margin_rate=0.2, limit_pct=0.1, tick_size=1,
    )
    rules = parse_execution_rules(dict(
        schema_version=SCHEMA_VERSION, product_root_inference="prefix_alpha",
        products={"SYN": {**entry, "maintenance_margin_rate": 0.1}, "ALT": entry},
        defaults={"linear_perp": entry}, contracts={cid: {"margin_rate": 0.05}},
    ))
    assert rules.resolve(cid, product_root="ALT").maintenance_margin_rate == 0.05
    assert rules.resolve(cid, instrument_kind="linear_perp").maintenance_margin_rate == 0.05
    with pytest.raises(ExecutionRulesError, match="maintenance_margin_rate"):
        rules.resolve(cid)


def test_native_complete_override_does_not_inherit_prefix_product():
    """NERE-3167 Gate1-R2 B3-reg (C2): native Level 1 complete entry stays standalone even under prefix_alpha."""
    cid = "SYN2603.SHFE"
    entry = dict(
        fee_mode="notional_rate", fee_open=0.001, fee_close=0.001, fee_close_today=0.001,
        margin_rate=0.2, limit_pct=0.1, tick_size=1,
    )
    rules = parse_execution_rules(dict(
        schema_version=SCHEMA_VERSION, product_root_inference="prefix_alpha",
        products={"SYN": {**entry, "point_value": 10, "maintenance_margin_rate": 0.1}},
        contracts={cid: entry},
    ))
    rule = rules.resolve(cid)
    assert (rule.product_root, rule.point_value, rule.maintenance_margin_rate) == (cid, None, 0.2)


def test_v1_contract_boundaries_and_legacy_rejection():
    """NERE-3268: execution_rules.v1 preserves explicit product_root, rejects bad overrides, and rejects cn_futures_rules.v1."""
    base = _base_payload()
    with_explicit = copy.deepcopy(base)
    with_explicit["contracts"]["AL2610.SHFE"] = {"product_root": "SYN"}
    r_exp = parse_execution_rules(with_explicit)
    assert r_exp.resolve("AL2610.SHFE").product_root == "SYN"

    bad_kind = copy.deepcopy(base)
    bad_kind["contracts"]["SYN2602.SHFE"] = {"instrument_kind": "futures", "margin_rate": 0.15}
    with pytest.raises(ExecutionRulesError, match="instrument_kind"):
        parse_execution_rules(bad_kind)

    bad_prefix = copy.deepcopy(base)
    bad_prefix["contracts"]["1000SYN.SHFE"] = {"margin_rate": 0.2}
    r_bad_prefix = parse_execution_rules(bad_prefix)
    with pytest.raises(ExecutionRulesError, match="Cannot infer product_root"):
        r_bad_prefix.resolve("1000SYN.SHFE")

    legacy_payload = {
        "schema_version": "cn_futures_rules.v1",
        "limit_reference": "prev_close",
        "products": copy.deepcopy(base["products"]),
        "contracts": {"SYN2602.SHFE": {"margin_rate": 0.15}},
    }
    with pytest.raises(ExecutionRulesError, match="schema_version"):
        parse_execution_rules(legacy_payload)


def test_fees_parquet_schema_fractional_qty_step_and_legacy_compat(_synthetic_cn_slot_and_bars):
    """NERE-3169: fees.parquet carries float64 qty_step/min_qty/min_notional & int32 size_precision."""
    from utils.slots.contracts import InstrumentSpec

    slot, bars, _, _, rules = _synthetic_cn_slot_and_bars
    cid_frac, cid_int = "CU2602.SHFE", "CU2603.SHFE"
    specs = {
        cid_frac: InstrumentSpec(cid_frac, "crypto", "USDT", qty_step=0.001, min_qty=0.002, min_notional=10.0, contract_multiplier=10.0),
        cid_int: InstrumentSpec(cid_int, "futures", "CNY", lot_size=5, contract_multiplier=15.0),
    }
    mix_slot = SimpleNamespace(calendar=slot.calendar, bar_feed=slot.bar_feed, universe=SimpleNamespace(instrument_spec=specs.__getitem__))
    rt = build_rule_tables([cid_frac, cid_int], bars, mix_slot, rules=rules)
    schema = rt.fees.schema
    assert schema.field("qty_step").type == pa.float64()
    assert schema.field("min_qty").type == pa.float64()
    assert schema.field("min_notional").type == pa.float64()
    assert schema.field("size_precision").type == pa.int32()
    rows = {r["contract_id"]: r for r in rt.fees.to_pylist()}
    assert (rows[cid_frac]["qty_step"], rows[cid_frac]["min_qty"], rows[cid_frac]["min_notional"],
            rows[cid_frac]["size_precision"], rows[cid_frac]["lot_size"]) == (0.001, 0.002, 10.0, 3, None)
    assert (rows[cid_int]["qty_step"], rows[cid_int]["min_qty"], rows[cid_int]["min_notional"],
            rows[cid_int]["size_precision"], rows[cid_int]["lot_size"]) == (5.0, 5.0, 0.0, 0, 5)
