"""Spec-First tests for ``config/markets/`` schemas, links, and I2/I3 parity."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil

import pandas as pd
from pydantic import ValidationError
import pytest
import yaml

from utils.contracts.execution_rules import fee, limit_prices, load_execution_rules, margin_rate
from utils.config import ConfigError, lint_config_tree, load_yaml_raw
from utils.config.schemas.markets import (
    MARKET_SCHEMA_RULES,
    MarketDbDatabaseConfig,
    MarketExecutionRulesConfig,
    check_market_links,
    load_market_yaml,
)
from utils.data_access_config import load_data_access_config
from utils.market_db import load_market_db_profile_yaml
from utils.session_calendar import DEFAULT_CONFIG, DEFAULT_OVERRIDES, SessionCalendar, _load_mapping_file, overrides_cache_key
from utils.slots import load_slot_config
from utils.slots.datasets import load_dataset_manifest
from utils.stock_pool_schedule import load_pool_policy
from utils.time_axis.futures import DEFAULT_FUTURES_MAP, futures_calendar

ROOT = Path(__file__).resolve().parents[1]
MARKETS_DIR = ROOT / "config" / "markets"

_LEGACY_PROFILE_HASHES = {
    "cn_equity": "09f69efc798adb9a1689e0e952f2cba108b173f3b5a61d12e142d4c337910a63",
    "cn_futures": "e037fc713b416b01d3a7828b6a526300ac24cb85dddf3be7a70d001f7ffea492",
    "global_futures": "a12c10849970d34755997d9fa445e3d4c7414d21bffeba0ef91598cbc61f5a6e",
    "us_equity": "67d97585cd0c77e9df880d16d7304453d5a95275c2c84b6dc0b7c900fd818b8b",
    "crypto_binance_spot_v1": "62434ded73d3a2985fc07cf3a1b23887953cccb1f4aaa2b6d3951e1d3d8e3a1f",
    "cn_index_akshare_v1": "db482e9c481e779b380e46e451b73735ae1e455ece61b615c7f4371424d00af5",
    "kf_us_portfolios_v1": "a88ced5699c7aed1279ca67871b7ce0421fadeeecb3c771b43183339518fdc77",
}


def _sha256_json(payload: object) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


# M1: I2 calendar_hash and session sequence parity against legacy JSON snapshots.
@pytest.mark.parametrize(("cal_id", "start", "end", "expected_days"), [
    ("XSHG", "2016-01-04", "2026-09-30", 2611),
    ("CME Globex Equity", "2026-01-01", "2026-12-31", 259),
    ("NYSE", "2026-01-01", "2026-12-31", 251),
])
def test_m1_calendar_hash_and_sessions_parity(tmp_path: Path, cal_id: str, start: str, end: str,
                                             expected_days: int) -> None:
    assert DEFAULT_OVERRIDES == MARKETS_DIR / "_shared" / "calendar_overrides.yaml"
    assert DEFAULT_CONFIG == MARKETS_DIR / "cn_equity" / "calendar.yaml"
    legacy_json = tmp_path / "calendar_overrides.json"
    legacy_json.write_text(json.dumps(load_yaml_raw(DEFAULT_OVERRIDES), indent=2) + "\n", encoding="utf-8")
    cal = SessionCalendar(cal_id, start, end)
    assert len(cal.calendar_hash) == 64
    assert cal.calendar_hash == SessionCalendar(cal_id, start, end, overrides_path=legacy_json).calendar_hash
    assert len(cal.sessions()) == expected_days
    assert load_yaml_raw(DEFAULT_CONFIG) == {"table": "trading_calendar", "calendar_id": "LOCAL_A_SHARE_XSHG_CROSSCHECKED"}


def test_m1_yaml_override_edit_changes_hash(tmp_path: Path) -> None:
    base = SessionCalendar("XSHG", "2026-09-25", "2026-10-09")
    spec = load_yaml_raw(DEFAULT_OVERRIDES)
    spec["calendars"]["XSHG"]["remove_sessions"] = [{"session_date": "2026-09-30", "source": "synthetic closure"}]
    ov_path = tmp_path / "calendar_overrides.yaml"
    ov_path.write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf-8")
    changed = SessionCalendar("XSHG", "2026-09-25", "2026-10-09", overrides_path=ov_path)
    assert changed.calendar_hash != base.calendar_hash
    assert pd.Timestamp("2026-09-30") not in changed.sessions()


# M2: I2 futures product calendar map full parity + unknown fail-fast.
def test_m2_futures_calendar_map_parity_and_unknown_fail_fast() -> None:
    assert DEFAULT_FUTURES_MAP == MARKETS_DIR / "cn_futures" / "calendar.yaml"
    mapping = load_yaml_raw(DEFAULT_FUTURES_MAP)
    assert len(mapping) == 63
    assert _sha256_json(mapping) == "4b73c8852949f73c42b952fab115b83ffc0784aeed56e7beafc2c9091f60a189"
    for root, entry in mapping.items():
        assert futures_calendar(root) == entry
    with pytest.raises(ValueError, match="Missing futures calendar"):
        futures_calendar("UNKNOWN_ROOT")


# M3: I3 futures rules hash, fee, margin, and limit parity + mutation sensitivity.
def test_m3_cn_futures_rules_hash_and_calc_parity(tmp_path: Path) -> None:
    import warnings

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        rules = load_execution_rules()
    assert not [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert rules.schema_version == "execution_rules.v1"
    assert rules.rules_hash == rules.rules_sha256 == "10872b706e340fd23c717bd2f1ff21697c1276080319327d6285aff8c4cf96eb"
    assert fee("SYN2602.SHFE", "open", 2, 3500.0, rules=rules) == pytest.approx(6.0)
    assert fee("SYN_RATE2602.SHFE", "close_today", 1, 1000.0, rules=rules, multiplier=10.0) == pytest.approx(2.0)
    assert margin_rate("SYN2602.SHFE", rules=rules) == pytest.approx(0.15)
    bars = pd.DataFrame({"session_id": ["2026-01-05", "2026-01-06"], "close": [100.0, 102.0]})
    limits = limit_prices(bars, "SYN2602.SHFE", rules=rules)
    assert limits["upper_limit"].iloc[1] == pytest.approx(105.0)
    assert limits["lower_limit"].iloc[1] == pytest.approx(95.0)

    mutated = load_yaml_raw(MARKETS_DIR / "cn_futures" / "rules.yaml")
    mutated["products"]["SYN"]["limit_pct"] = 0.06
    mut_path = tmp_path / "rules.yaml"
    mut_path.write_text(yaml.safe_dump(mutated, sort_keys=False), encoding="utf-8")
    assert load_execution_rules(mut_path).rules_sha256 != rules.rules_sha256


# M4: MarketDbProfile hash parity across all 7 markets + DataAccess / StockPool parity.
@pytest.mark.parametrize(("market_id", "expected_hash"), sorted(_LEGACY_PROFILE_HASHES.items()))
def test_m4_market_db_profile_hash_parity(market_id: str, expected_hash: str) -> None:
    profile = load_market_db_profile_yaml(MARKETS_DIR / market_id / "database.yaml")
    assert profile.profile_hash == expected_hash


def test_m4_data_access_and_stock_pool_parity() -> None:
    da = load_data_access_config().as_dict()
    assert _sha256_json(da) == "aff6b31cbd9b8013878ebb0c8caaaefe8fb6d85f5edff12344d0502e4d3266ce"
    sp = load_pool_policy()
    assert _sha256_json(sp) == "2ac997cbb616de8ced0114251cfd16509061858ff217ba92d86e9d10a9b88b74"


# M5: Schema fail-fast on unknown keys, invalid limit_pct, and invalid timezone.
@pytest.mark.parametrize("bad_limit_pct", [-0.05, 0.0, 1.0, 1.5, True])
def test_m5_rejects_invalid_limit_pct(bad_limit_pct: object) -> None:
    payload = load_yaml_raw(MARKETS_DIR / "cn_futures" / "rules.yaml")
    payload["products"]["SYN"]["limit_pct"] = bad_limit_pct
    with pytest.raises(ValidationError):
        MarketExecutionRulesConfig.model_validate(payload)


def test_m5_rejects_unknown_key_and_invalid_timezone() -> None:
    db_payload = load_yaml_raw(MARKETS_DIR / "us_equity" / "database.yaml")
    db_payload["unexpected_key"] = 1
    with pytest.raises(ValidationError):
        MarketDbDatabaseConfig.model_validate(db_payload)

    bad_tz = load_yaml_raw(MARKETS_DIR / "us_equity" / "database.yaml")
    bad_tz["timezone"] = "Mars/Olympus"
    with pytest.raises(ValidationError):
        MarketDbDatabaseConfig.model_validate(bad_tz)


# M6: Domain-scoped Config Lint and cross-file link checker.
def test_m6_config_markets_lint_zero_issues() -> None:
    issues = lint_config_tree(
        ROOT / "config",
        MARKET_SCHEMA_RULES,
        include_prefixes=("markets",),
        extra_link_checkers=[check_market_links],
    )
    assert issues == []


def test_m6_check_market_links_catches_broken_refs(tmp_path: Path) -> None:
    dst = tmp_path / "config" / "markets"
    shutil.copytree(MARKETS_DIR, dst)
    # Break slot calendar_id and remove owning database.yaml for another market.
    slot_file = dst / "cn_index_akshare_v1" / "slots" / "1d.yaml"
    slot_data = load_yaml_raw(slot_file)
    slot_data["calendar"]["options"]["calendar_id"] = "INVALID_CAL"
    slot_file.write_text(yaml.safe_dump(slot_data, sort_keys=False), encoding="utf-8")
    (dst / "kf_us_portfolios_v1" / "database.yaml").unlink()

    rules_file = dst / "cn_futures" / "rules.yaml"
    rules_data = load_yaml_raw(rules_file)
    rules_data["contracts"]["SYN2602.SHFE"]["product_root"] = "NO_SUCH_ROOT"
    rules_file.write_text(yaml.safe_dump(rules_data, sort_keys=False), encoding="utf-8")

    codes = {(issue.path, issue.code) for issue in check_market_links(tmp_path / "config")}
    assert ("markets/cn_index_akshare_v1/slots/1d.yaml", "CALENDAR_ID_MISMATCH") in codes
    assert ("markets/kf_us_portfolios_v1/slots", "MISSING_MARKET_DATABASE") in codes
    assert ("markets/cn_futures/rules.yaml", "BROKEN_PRODUCT_REF") in codes


def test_futures_yaml_loader_rejects_unknown_field(tmp_path: Path) -> None:
    raw = load_yaml_raw(DEFAULT_FUTURES_MAP)
    raw["RB"]["unexpected_key"] = 1
    path = tmp_path / "calendar.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError):
        futures_calendar("RB", path=path)


def test_slot_execution_profile_lint_rejects_unknown_field(tmp_path: Path) -> None:
    rel = "markets/cn_index_akshare_v1/slots/1d.yaml"
    shutil.copytree(MARKETS_DIR, tmp_path / "markets")
    path = tmp_path / rel
    raw = load_yaml_raw(path)
    raw["execution_profile"]["unexpected_key"] = 1
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    issues = lint_config_tree(tmp_path, MARKET_SCHEMA_RULES, include_prefixes=("markets",))
    assert (rel, "SCHEMA_VALIDATION_ERROR") in {(x.path, x.code) for x in issues}


@pytest.mark.parametrize(("file", "field"), [
    ("us_equity/database.yaml", "calendar_id"),
    ("cn_futures/calendar.yaml", "calendar_id"),
    ("cn_futures/calendar.yaml", "rth_reference_calendar"),
    ("cn_index_akshare_v1/slots/1d.yaml", "options"),
    ("us_equity/data_access.yaml", "extends"),
])
def test_market_link_and_schema_boundaries(tmp_path: Path, file: str, field: str) -> None:
    shutil.copytree(MARKETS_DIR, tmp_path / "markets")
    path = tmp_path / "markets" / file
    if field == "extends":
        raw = {"extends": "../cn_equity/data_access.yaml"}
    else:
        raw = load_yaml_raw(path)
        obj = raw["RB"] if file.startswith("cn_futures") else raw
        if field == "options":
            raw["calendar"][field] = None
        else:
            obj[field] = "NO_SUCH_CALENDAR"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    issues = lint_config_tree(tmp_path, MARKET_SCHEMA_RULES, include_prefixes=("markets",),
                              extra_link_checkers=[check_market_links])
    assert bool(issues) == (field != "extends")
    assert all(x.path == f"markets/{file}" for x in issues)


@pytest.mark.parametrize(("value", "valid"), [
    (" ", False),
    ("", False),
    (" 000300.SH", False),
    ("000300.SH\x00", True),
    (None, True),
])
def test_market_slot_lint_rejects_blank_benchmark(tmp_path: Path, value: str | None, valid: bool) -> None:
    shutil.copytree(MARKETS_DIR, tmp_path / "markets")
    rel = "markets/cn_index_akshare_v1/slots/1d.yaml"
    path = tmp_path / rel
    raw = load_yaml_raw(path)
    raw["execution_profile"]["benchmark_instrument"] = value
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    issues = lint_config_tree(tmp_path, MARKET_SCHEMA_RULES, include_prefixes=("markets",),
                              extra_link_checkers=[check_market_links])
    if valid:
        assert load_slot_config(path).execution_profile.benchmark_instrument == value
        assert issues == []
    else:
        assert (rel, "SCHEMA_VALIDATION_ERROR") in {(x.path, x.code) for x in issues}
        with pytest.raises(ValueError, match="benchmark_instrument"):
            load_slot_config(path)


@pytest.mark.parametrize(("rel", "key", "value", "code"), [
    ("markets/cn_futures/calendar.yaml", "rth_reference_calendar", "NQ", "BROKEN_CALENDAR_REF"),
    ("markets/cn_equity/database.yaml", "calendar_id", [], "SCHEMA_VALIDATION_ERROR"),
    ("markets/cn_equity/data_access.yaml", "factor_table", [], "SCHEMA_VALIDATION_ERROR"),
    ("markets/cn_futures/rules.yaml", "contracts", {"SYN2602.SHFE": {"product_root": []}}, "SCHEMA_VALIDATION_ERROR"),
    ("markets/cn_index_akshare_v1/slots/1d.yaml", "bar_feed", {"provider": []}, "SCHEMA_VALIDATION_ERROR"),
])
def test_market_lint_calendar_reference_boundaries(tmp_path: Path, rel: str, key: str, value: object, code: str) -> None:
    shutil.copytree(MARKETS_DIR, tmp_path / "markets")
    path = tmp_path / rel
    raw = load_yaml_raw(path)
    (raw["RB"] if key == "rth_reference_calendar" else raw)[key] = value
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    issues = lint_config_tree(tmp_path, MARKET_SCHEMA_RULES, include_prefixes=("markets",),
                              extra_link_checkers=[check_market_links])
    assert (rel, code) in {(x.path, x.code) for x in issues}


def test_market_data_access_extends_loads_at_runtime(tmp_path: Path) -> None:
    shutil.copytree(MARKETS_DIR, tmp_path / "markets")
    parent = tmp_path / "markets/cn_equity/data_access.yaml"
    child = tmp_path / "markets/us_equity/data_access.yaml"
    child.write_text("extends: ../cn_equity/data_access.yaml\n", encoding="utf-8")
    issues = lint_config_tree(tmp_path, MARKET_SCHEMA_RULES, include_prefixes=("markets",),
                              extra_link_checkers=[check_market_links])
    assert issues == []
    assert load_data_access_config(child).as_dict() == load_data_access_config(parent).as_dict()

    # Cross-market extends also resolves for the remaining market YAML loaders and blocks root escape.
    for rel, loader, check in (
        ("universes.yaml", load_pool_policy, lambda p: load_pool_policy(p) == load_pool_policy(tmp_path / "markets/cn_equity/universes.yaml")),
        ("calendar.yaml", _load_mapping_file, lambda p: _load_mapping_file(p) == _load_mapping_file(tmp_path / "markets/cn_equity/calendar.yaml")),
        ("rules.yaml", load_execution_rules, lambda p: load_execution_rules(p).rules_sha256 == load_execution_rules(tmp_path / "markets/cn_futures/rules.yaml").rules_sha256),
    ):
        src = "cn_futures" if rel == "rules.yaml" else "cn_equity"
        target = tmp_path / "markets/us_equity" / rel
        target.write_text(f"extends: ../{src}/{rel}\n", encoding="utf-8")
        assert check(target), loader.__name__
    fut_child = tmp_path / "markets/us_equity/fut_calendar.yaml"
    fut_child.write_text("extends: ../cn_futures/calendar.yaml\n", encoding="utf-8")
    assert futures_calendar("RB", path=fut_child) == futures_calendar("RB")

    escape = tmp_path / "markets/us_equity/escape.yaml"
    escape.write_text("extends: ../../../outside.yaml\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="escapes config_root"):
        load_market_yaml(escape)


@pytest.mark.parametrize(("rel", "loader", "hash_field"), [
    ("cn_equity/database.yaml", load_market_db_profile_yaml, "profile_hash"),
    ("cn_index_akshare_v1/slots/1d.yaml", load_slot_config, "slot_config_hash"),
    ("_shared/calendar_overrides.yaml",
     lambda p: SessionCalendar("XSHG", "2026-09-25", "2026-10-09", overrides_path=p),
     "calendar_hash"),
])
def test_market_yaml_extends_lint_and_runtime_agree(tmp_path: Path, rel: str, loader: object, hash_field: str) -> None:
    shutil.copytree(MARKETS_DIR, tmp_path / "markets")
    path = tmp_path / "markets" / rel
    expected = getattr(loader(path), hash_field)
    baseline = tmp_path / "baseline.yaml"
    baseline.write_bytes(path.read_bytes())
    path.write_text("extends: baseline.yaml\n", encoding="utf-8")
    assert lint_config_tree(tmp_path, MARKET_SCHEMA_RULES, include_prefixes=("markets",),
                            extra_link_checkers=[check_market_links]) == []
    assert getattr(loader(path), hash_field) == expected
    if rel == "_shared/calendar_overrides.yaml":
        key_before = overrides_cache_key(path)
        spec = load_yaml_raw(baseline)
        spec["calendars"]["XSHG"]["remove_sessions"] = [{"session_date": "2026-09-30", "source": "parent edit"}]
        baseline.write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf-8")
        assert overrides_cache_key(path) != key_before
        assert getattr(loader(path), hash_field) != expected


@pytest.mark.parametrize("inherit", [False, True])
def test_scientific_bps_lint_and_runtime_agree(tmp_path, inherit):
    shutil.copytree(MARKETS_DIR, tmp_path / "markets")
    path = tmp_path / "markets/cn_index_akshare_v1/slots/1d.yaml"
    raw = load_yaml_raw(path)
    raw["execution_profile"]["commission_bps"] = 1e-7
    payload = json.dumps(raw)
    explicit = tmp_path / "slot.json"
    explicit.write_text(payload, encoding="utf-8")
    if inherit:
        (tmp_path / "base.yaml").write_text(payload, encoding="utf-8")
        payload = json.dumps({"extends": "base.yaml"})
    path.write_text(payload, encoding="utf-8")
    loaded = load_slot_config(path)
    assert loaded.execution_profile.commission_bps == 1e-7
    assert loaded.slot_config_hash == load_slot_config(explicit).slot_config_hash
    assert lint_config_tree(tmp_path, MARKET_SCHEMA_RULES, include_prefixes=("markets",),
                            extra_link_checkers=[check_market_links]) == []


@pytest.mark.parametrize("yaml_first", [True, False])
def test_pinned_calendar_alias_respects_each_format(tmp_path, yaml_first):
    from utils.session_calendar import pin_overrides_cache

    target = tmp_path / "overrides.json"
    target.write_text('{"schema_version":1,"calendars":{}}', encoding="utf-8")
    alias = tmp_path / "overrides.yaml"
    alias.symlink_to(target)
    paths = (alias, target) if yaml_first else (target, alias)

    def calendar(path):
        return SessionCalendar("XSHG", "2026-09-25", "2026-10-09", overrides_path=path)

    expected = {p: (overrides_cache_key(p), calendar(p)) for p in paths}
    with pin_overrides_cache():
        for p in paths:
            key, original = expected[p]
            actual = calendar(p)
            assert overrides_cache_key(p) == key
            assert actual.calendar_hash == original.calendar_hash
            assert actual.sessions().equals(original.sessions())


@pytest.mark.parametrize("inherit", [False, True])
def test_json_unicode_slot_id_lint_and_runtime_agree(tmp_path, inherit):
    shutil.copytree(MARKETS_DIR, tmp_path / "markets")
    slot = tmp_path / "markets/cn_index_akshare_v1/slots/1d.yaml"
    raw = load_yaml_raw(slot)
    raw["slot_id"] = "slot-\U0001f4c8"
    raw["execution_profile"]["commission_bps"] = 1e-7
    payload = json.dumps(raw)
    explicit = tmp_path / "slot.json"
    explicit.write_text(payload, encoding="utf-8")
    if inherit:
        (tmp_path / "base.yaml").write_text(payload, encoding="utf-8")
        payload = json.dumps({"extends": "base.yaml"})
    slot.write_text(payload, encoding="utf-8")
    actual = load_slot_config(slot)
    assert actual.slot_id == raw["slot_id"]
    assert actual.slot_config_hash == load_slot_config(explicit).slot_config_hash
    assert lint_config_tree(
        tmp_path, MARKET_SCHEMA_RULES, include_prefixes=("markets",),
        extra_link_checkers=[check_market_links],
    ) == []


@pytest.mark.parametrize("load", [load_slot_config, load_dataset_manifest])
@pytest.mark.parametrize("suffix", [".yaml", ".yml", ".json"])
def test_missing_slot_or_dataset_file_raises_file_not_found(tmp_path, load, suffix):
    with pytest.raises(FileNotFoundError):
        load(tmp_path / f"absent{suffix}")


@pytest.mark.parametrize("load", [load_slot_config, load_dataset_manifest])
def test_extends_read_error_keeps_slot_yaml_diagnostic(tmp_path, load):
    base = tmp_path / "base.yaml"
    base.write_bytes(b"\xff")
    child = tmp_path / "child.yaml"
    child.write_text("extends: base.yaml\n", encoding="utf-8")

    with pytest.raises(UnicodeDecodeError):
        load(base)
    with pytest.raises(ValueError, match=r"^Invalid slot YAML: failed to read YAML file"):
        load(child)


def test_market_execution_rules_v1_schema_and_links(tmp_path: Path) -> None:
    """NERE-3168: markets/*/rules.yaml validates execution_rules.v1 alongside legacy compatibility."""
    shutil.copytree(MARKETS_DIR, tmp_path / "markets")
    crypto_rules = tmp_path / "markets" / "crypto_binance_spot_v1" / "rules.yaml"
    v1_payload = {
        "schema_version": "execution_rules.v1",
        "fee_model": {"kind": "maker_taker", "supports_close_today": False, "stamp_duty_sell_rate": 0.0},
        "margin_model": {"kind": "isolated_cross_mmr", "liquidation_price_source": "mark_price"},
        "carry_model": {"kind": "funding_rate", "settlement_hours": [8]},
        "price_limit_model": {"enabled": False},
        "fill_model": {"kind": "bar_open", "t_plus": 0},
        "defaults": {
            "linear_perp": {
                "fee_mode": "notional_rate", "fee_open": 0.0002, "fee_close": 0.0004,
                "fee_close_today": 0.0004, "margin_rate": 0.1, "maintenance_margin_rate": 0.05, "tick_size": 0.1,
            },
        },
        "contracts": {"BTCUSDT.BINANCE": {"instrument_kind": "linear_perp", "tick_size": 0.01}},
    }
    crypto_rules.write_text(yaml.safe_dump(v1_payload, sort_keys=False), encoding="utf-8")
    assert lint_config_tree(
        tmp_path, MARKET_SCHEMA_RULES, include_prefixes=("markets",), extra_link_checkers=[check_market_links],
    ) == []

    # Broken defaults reference is caught by check_market_links and ExecutionRulesConfig.
    broken = {**v1_payload, "contracts": {"BTCUSDT.BINANCE": {"instrument_kind": "spot"}}}
    crypto_rules.write_text(yaml.safe_dump(broken, sort_keys=False), encoding="utf-8")
    codes = {(i.path, i.code) for i in check_market_links(tmp_path)}
    assert ("markets/crypto_binance_spot_v1/rules.yaml", "BROKEN_DEFAULT_REF") in codes
    with pytest.raises(ValidationError):
        MarketExecutionRulesConfig.model_validate(broken)

    # Legacy cn_futures_rules.v1 and unknown schema_version both fail closed.
    legacy = {
        "schema_version": "cn_futures_rules.v1",
        "limit_reference": "prev_close",
        "products": load_yaml_raw(MARKETS_DIR / "cn_futures" / "rules.yaml")["products"],
        "contracts": {"SYN2602.SHFE": {"margin_rate": 0.15}},
    }
    with pytest.raises(ValidationError):
        MarketExecutionRulesConfig.model_validate(legacy)
    with pytest.raises(ValidationError):
        MarketExecutionRulesConfig.model_validate({**v1_payload, "schema_version": "unknown.v9"})


def test_futures_calendar_multi_market_discovery_and_ambiguity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """NERE-3168: futures_calendar discovers across markets without cn_futures hardcoding."""
    from utils.time_axis import futures as fut_mod

    m1 = tmp_path / "cn_futures" / "calendar.yaml"
    m2 = tmp_path / "cme_futures" / "calendar.yaml"
    eq = tmp_path / "cn_equity" / "calendar.yaml"
    for p in (m1, m2, eq):
        p.parent.mkdir(parents=True, exist_ok=True)
    m1.write_text(yaml.safe_dump({"RB": {"calendar_id": "SHFE_RB", "rth_reference_calendar": "SHFE_Day"}}), encoding="utf-8")
    m2.write_text(yaml.safe_dump({"NQ": {"calendar_id": "CME Globex Equity", "rth_reference_calendar": "NYSE"}}), encoding="utf-8")
    eq.write_text(yaml.safe_dump({"table": "trading_calendar", "calendar_id": "LOCAL_A_SHARE_XSHG_CROSSCHECKED"}), encoding="utf-8")
    monkeypatch.setattr(fut_mod, "_MARKETS_DIR", tmp_path)

    assert fut_mod.futures_calendar("RB")["calendar_id"] == "SHFE_RB"
    assert fut_mod.futures_calendar("NQ")["calendar_id"] == "CME Globex Equity"
    assert fut_mod.futures_calendar("NQ", market_id="cme_futures")["calendar_id"] == "CME Globex Equity"

    # Conflicting root across two markets fails closed unless market_id is specified.
    m2.write_text(yaml.safe_dump({"RB": {"calendar_id": "CME Globex Equity", "rth_reference_calendar": "NYSE"}}), encoding="utf-8")
    with pytest.raises(ValueError, match="Ambiguous"):
        fut_mod.futures_calendar("RB")
    assert fut_mod.futures_calendar("RB", market_id="cme_futures")["calendar_id"] == "CME Globex Equity"


def test_futures_metadata_resolves_shared_root_by_exchange(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """NERE-3168 Gate 1 R1 #4 (I2): shared product_root resolves cleanly via exchange/market_id without breaking domestic roots."""
    from utils.bars.metadata import calendar_name
    from utils.time_axis import futures

    for market, cal, ref in (
        ("cn_futures", "GFEX_SI", "GFEX"),
        ("cme_futures", "CMEGlobex_Silver", "NYSE"),
    ):
        path = tmp_path / market / "calendar.yaml"
        path.parent.mkdir()
        path.write_text(f"SI: {{calendar_id: '{cal}', rth_reference_calendar: '{ref}'}}\n", encoding="utf-8")
    monkeypatch.setattr(futures, "_MARKETS_DIR", tmp_path)
    meta = {"asset_class": "futures", "product_root": "SI", "exchange": "GFEX"}
    assert calendar_name(meta) == "GFEX_SI"
    with pytest.raises(ValueError, match="Ambiguous"):
        futures.futures_calendar("SI")


def test_demo_cli_approved_public_remote_configs_security(tmp_path: Path) -> None:
    """NERE-3168 Gate 1 R1 #1 / Leader ruling: Colab staging loads exact approved assets anchored at repo_root."""
    from tools import demo_cli
    from tools.remote.contracts import SecurityAuditError

    # 1. Real repository root loads exactly the 5 explicitly approved public assets.
    real_loaded = demo_cli._load_approved_public_remote_configs(ROOT)
    assert set(real_loaded) == {
        "public_config/markets/_shared/calendar_overrides.yaml",
        "public_config/markets/cn_equity/calendar.yaml",
        "public_config/markets/cn_equity/data_access.yaml",
        "public_config/markets/cn_equity/universes.yaml",
        "public_config/markets/cn_futures/calendar.yaml",
    }

    # 2. Unapproved local configs under registered market domains (even valid schema!) and private dirs are ignored.
    valid_universes = (MARKETS_DIR / "cn_equity" / "universes.yaml").read_bytes()
    repo_unapproved = tmp_path / "repo_unapproved"
    for rel in (
        "config/markets/global_futures/universes.yaml",
        "config/markets/cn_futures/universes.yaml",
        "config/markets/cn_futures/data_access.yaml",
        "config/markets/local_private/universes.yaml",
    ):
        dst = repo_unapproved / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(valid_universes)
    assert demo_cli._load_approved_public_remote_configs(repo_unapproved) == {}

    # 3. Top-level `config` directory symlink pointing outside repo_root fails closed (valid target AND empty target).
    outside_valid = tmp_path / "outside_valid"
    (outside_valid / "markets" / "cn_equity").mkdir(parents=True)
    (outside_valid / "markets" / "cn_equity" / "calendar.yaml").write_text(
        "table: trading_calendar\ncalendar_id: XSHG\n", encoding="utf-8",
    )
    outside_empty = tmp_path / "outside_empty"
    outside_empty.mkdir()
    for name, target in (("repo_cfg_sym_valid", outside_valid), ("repo_cfg_sym_empty", outside_empty)):
        repo_sym = tmp_path / name
        repo_sym.mkdir()
        (repo_sym / "config").symlink_to(target)
        with pytest.raises(SecurityAuditError, match="symlink"):
            demo_cli._load_approved_public_remote_configs(repo_sym)

    # 4. Intermediate subdir symlink (`config/markets`) fails closed even when target has no approved files.
    repo_mid_sym = tmp_path / "repo_mid_sym"
    (repo_mid_sym / "config").mkdir(parents=True)
    (repo_mid_sym / "config" / "markets").symlink_to(outside_empty)
    with pytest.raises(SecurityAuditError, match="symlink"):
        demo_cli._load_approved_public_remote_configs(repo_mid_sym)

    # 5. Leaf file symlink and HARDCODED_LOCAL_PATH inside an approved config both fail closed.
    repo_leaf = tmp_path / "repo_leaf"
    eq_dir = repo_leaf / "config" / "markets" / "cn_equity"
    eq_dir.mkdir(parents=True)
    outside_file = tmp_path / "outside.yaml"
    outside_file.write_text("table: trading_calendar\ncalendar_id: XSHG\n", encoding="utf-8")
    (eq_dir / "calendar.yaml").symlink_to(outside_file)
    with pytest.raises(SecurityAuditError, match="symlink"):
        demo_cli._load_approved_public_remote_configs(repo_leaf)

    (eq_dir / "calendar.yaml").unlink()
    bad_local = "".join(("/", "Users", "/synthetic/data"))
    (eq_dir / "calendar.yaml").write_text(f"table: {bad_local}\ncalendar_id: XSHG\n", encoding="utf-8")
    with pytest.raises(SecurityAuditError, match="HARDCODED_LOCAL_PATH"):
        demo_cli._load_approved_public_remote_configs(repo_leaf)


@pytest.mark.parametrize(("market_id", "currency", "timezone", "calendar_id", "annual_days", "sample_ids"), [
    ("cme_futures", "USD", "America/Chicago", "CMEGlobex_Equity", 252.0, ("ES2606.CME", "ES2609.CME")),
    ("crypto_binance_um_perp", "USDT", "UTC", "UTC_24X7", 365.0, ("SYNUSDT.BINANCE", "1000SYNUSDT.BINANCE")),
    ("crypto_multi_venue", "USDT", "UTC", "UTC_24X7", 365.0, ("SYNUSDT.BINANCE", "SYNUSDT.SYNVENUE", "1000SYNUSDT.BINANCE")),
    ("cn_futures", "CNY", "Asia/Shanghai", "CN_FUTURES", 252.0, ("SYN2602.SHFE",)),
    ("cn_equity", "CNY", "Asia/Shanghai", "XSHG", 252.0, ("000001.XSHE", "600001.XSHG")),
    ("us_equity", "USD", "America/New_York", "XNYS", 252.0, ("SYNSPY.XNYS", "SYNQQQ.XNAS")),
    ("crypto_binance_spot_v1", "XUT", "UTC", "BINANCE_UTC", 365.0, ("SYNUSDT.BINANCE",)),
])
def test_nere3176_locked_market_templates_validate_and_match_contract(
    market_id: str,
    currency: str,
    timezone: str,
    calendar_id: str,
    annual_days: float,
    sample_ids: tuple[str, ...],
) -> None:
    """NERE-3176: All locked core market templates pass schema lint, profile validation, and rule resolution."""
    from utils.market_db.validation import validate_market_db_instruments
    from utils.session_calendar import calendar_annual_sessions

    db_path = MARKETS_DIR / market_id / "database.yaml"
    profile = load_market_db_profile_yaml(db_path)
    assert profile.currency == currency
    assert profile.timezone == timezone
    assert profile.calendar_id == calendar_id
    validate_market_db_instruments(profile, sample_ids)

    if calendar_id != "CN_FUTURES":
        cal = SessionCalendar(calendar_id, "2026-01-01", "2026-01-31")
        assert calendar_annual_sessions(cal) == annual_days

    rules_path = MARKETS_DIR / market_id / "rules.yaml"
    if market_id in ("cme_futures", "crypto_binance_um_perp", "crypto_multi_venue"):
        assert rules_path.is_file()
        rules = load_execution_rules(rules_path)
        assert rules.schema_version == "execution_rules.v1"
        default_kind = "dated_futures" if market_id == "cme_futures" else "linear_perp"
        for cid in sample_ids:
            kw = {} if cid in rules.contracts else {"instrument_kind": default_kind}
            resolved = rules.resolve(cid, **kw)
            assert resolved.contract_id == cid
            assert resolved.margin_rate > 0.0
            assert resolved.maintenance_margin_rate is not None
            assert resolved.maintenance_margin_rate <= resolved.margin_rate
            assert resolved.tick_size > 0.0
            assert fee(cid, "open", 2.0, 100.0, rules=rules, **kw) >= 0.0
            assert margin_rate(cid, rules=rules, **kw) == pytest.approx(resolved.margin_rate)


def test_nere3176_out_of_scope_hk_and_eurasian_templates_excluded() -> None:
    """NERE-3176: Out-of-scope HK equity and Eurasian futures templates are explicitly excluded."""
    market_names = {p.name for p in MARKETS_DIR.iterdir() if p.is_dir()}
    assert {"cme_futures", "crypto_binance_um_perp", "crypto_multi_venue"} <= market_names
    for forbidden in ("hk_equity", "hk_stocks", "eurex_futures", "eu_futures", "asia_futures", "eurasian_futures"):
        assert forbidden not in market_names

