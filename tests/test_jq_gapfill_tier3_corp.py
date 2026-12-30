"""Spec-First, I1 PIT projection, pagination, quarantine, and standalone remote tests for Tier 3A corp extractor (NERE-3665)."""
from __future__ import annotations

from datetime import date, timedelta
import json
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
import pyarrow.parquet as pq
import pytest

from _jq_gapfill_isolation import run_isolated_extractor
from data_pipeline.extractors import jq_gapfill_tier3_corp as mod
from data_pipeline.extractors.jq_window_orchestrator import ChunkSpec, verify_local_chunk
from data_pipeline.loaders import cn_equity_gapfill_specs as specs_mod
from data_pipeline.loaders.cn_equity_gapfill_loader import ChunkInput, compute_file_sha256, load_chunks
from data_pipeline.loaders.cn_equity_gapfill_specs import TIER1_TABLE_SPECS, get_table_spec

ROOT = Path(__file__).resolve().parents[1]
EXTRACTOR_PATH = ROOT / "data_pipeline" / "extractors" / "jq_gapfill_tier3_corp.py"


@pytest.fixture(autouse=True)
def _isolated_spec_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep global spec registry isolated across tests."""
    monkeypatch.setattr(specs_mod, "_REGISTRY", {spec.dataset: spec for spec in TIER1_TABLE_SPECS})


def _make_orm_fetcher(
    tables: dict[str, list[dict[str, Any]]],
    *,
    calls_log: list[tuple[str, str, str | None, str | None, int, int]] | None = None,
    bypass_date_filter: bool = False,
):
    """Build an in-memory JoinQuant ORM page fetcher implementing BETWEEN / IS NULL / <= sentinel + id cursor."""

    def _fetch(
        table_name: str, date_col: str, start_s: str | None, end_s: str | None, last_id: int, page_size: int
    ) -> pd.DataFrame:
        if calls_log is not None:
            calls_log.append((table_name, date_col, start_s, end_s, last_id, page_size))
        matched: list[dict[str, Any]] = []
        for row in tables.get(table_name, []):
            rid = row.get("id")
            if rid is None or int(rid) <= last_id:
                continue
            if not bypass_date_filter:
                raw_d = row.get(date_col)
                if start_s is None and end_s is None:
                    if raw_d is not None:
                        continue
                elif start_s is None:
                    if raw_d is None:
                        continue
                    d_str = raw_d.isoformat() if isinstance(raw_d, date) else str(raw_d)[:10]
                    if not (end_s is not None and d_str <= end_s):
                        continue
                else:
                    if raw_d is None:
                        continue
                    d_str = raw_d.isoformat() if isinstance(raw_d, date) else str(raw_d)[:10]
                    if not (end_s is not None and start_s <= d_str <= end_s):
                        continue
            matched.append(dict(row))
        matched.sort(key=lambda r: int(r["id"]))
        return pd.DataFrame(matched[:page_size])

    return _fetch


def _write_cfg_and_extract(
    tmp_path: Path,
    chunk: ChunkSpec,
    *,
    prefix: str = "ak_t3a_",
    query_page: Any,
) -> tuple[Path, Path, dict[str, Any]]:
    cfg_path = tmp_path / f"{prefix}{chunk.chunk_id}.config.json"
    cfg_path.write_bytes(chunk.canonical_config_bytes())
    sidecar = mod.extract_chunk_to_files(cfg_path, query_page=query_page)
    pq_path = tmp_path / f"{prefix}{chunk.chunk_id}.parquet"
    res_path = tmp_path / f"{prefix}{chunk.chunk_id}.result.json"
    return pq_path, res_path, sidecar


def _to_chunk_input(chunk_id: str, pq_path: Path, sidecar: dict[str, Any]) -> ChunkInput:
    return ChunkInput(
        chunk_id=chunk_id,
        parquet_path=pq_path,
        sha256=compute_file_sha256(pq_path),
        expected_rows=int(sidecar["rows"]),
    )


# ---------------------------------------------------------------------------
# Spec registration, frozen DDL alignment (§4.3), and chunk planner (§6.2)
# ---------------------------------------------------------------------------
def test_tier3_corp_specs_registration_and_chunk_planner() -> None:
    expected_datasets = (
        "corp.corporate_dividend_events",
        "corp.corporate_capital_change_events",
        "corp.corporate_unlock_events",
        "corp.corporate_pledge_events",
        "corp.corporate_freeze_events",
    )
    assert tuple(s.dataset for s in mod.TIER3_CORP_TABLE_SPECS) == expected_datasets
    registered = mod.register_tier3_corp_specs()
    assert registered == mod.TIER3_CORP_TABLE_SPECS
    # Idempotent repeat registration succeeds without overwrite=True.
    assert mod.register_tier3_corp_specs() == registered

    for spec in registered:
        assert spec.schema == "corp"
        assert spec.pit_clock_column == "pub_date"
        assert spec.sort_keys == ("pub_date", "instrument_id")
        assert {"pub_date", "source", "data_version"} <= set(spec.effective_not_null_columns)
        assert get_table_spec(spec.dataset) == spec
        assert get_table_spec(spec.qualified_name) == spec

    div_spec = get_table_spec("corp.corporate_dividend_events")
    assert div_spec.primary_key == ("instrument_id", "source_record_id", "lifecycle_stage")
    assert "stage_progress" in div_spec.effective_not_null_columns
    assert get_table_spec("corp.corporate_unlock_events").primary_key == (
        "instrument_id", "source_record_id", "pub_date", "record_kind",
    )

    # Planner produces contiguous, non-overlapping windows aligned with §6.2.
    for ds, exp_start, exp_step in (
        ("corp.corporate_dividend_events", date(2005, 1, 1), 2),
        ("corp.corporate_unlock_events", date(2007, 1, 1), 2),
        ("corp.corporate_freeze_events", date(2005, 1, 1), 5),
    ):
        chunks = mod.plan_tier3_corp_chunks(ds)
        assert chunks
        assert date.fromisoformat(chunks[0].config["start_date"]) == exp_start
        assert date.fromisoformat(chunks[-1].config["end_date"]) == date(2026, 12, 14)
        for idx, ch in enumerate(chunks):
            s_d = date.fromisoformat(ch.config["start_date"])
            e_d = date.fromisoformat(ch.config["end_date"])
            assert s_d <= e_d
            assert (e_d.year - s_d.year + 1) <= exp_step
            assert ch.expected_columns == tuple(c for c, _ in get_table_spec(ds).columns)
            if idx > 0:
                prev_end = date.fromisoformat(chunks[idx - 1].config["end_date"])
                assert prev_end + timedelta(days=1) == s_d


# ---------------------------------------------------------------------------
# Spec-First #1: I1 Dividend 4-stage PIT projection & future-mutation invariance
# ---------------------------------------------------------------------------
def test_ce1_dividend_four_stage_pit_projection_and_prefix_invariance() -> None:
    full_record = {
        "id": 1001,
        "code": "000001.XSHE",
        "report_date": "2023-12-31",
        "bonus_type": "annual",
        "board_plan_pub_date": "2024-03-30",
        "shareholders_plan_pub_date": "2024-05-15",
        "implementation_pub_date": "2024-06-10",
        "bonus_cancel_pub_date": None,
        "a_registration_date": "2024-06-18",
        "a_xr_date": "2024-06-19",
        "a_bonus_date": "2024-06-19",
        "bonus_ratio_rmb": 7.19,
        "dividend_ratio": 0.0,
        "transfer_ratio": 0.0,
        "bonus_amount_rmb": 13952000000.0,
        "board_plan_bonusnote": "10派7.19元(预案)",
        "shareholders_plan_bonusnote": "10派7.19元(股东会通过)",
        "implementation_bonusnote": "10派7.19元(实施)",
        "plan_progress": "已实施",
    }
    cancelled_record = {
        "id": 1002,
        "code": "600000.XSHG",
        "report_date": "2023-12-31",
        "bonus_type": "annual",
        "board_plan_pub_date": "2024-04-01",
        "shareholders_plan_pub_date": "2024-05-01",
        "implementation_pub_date": "2024-07-01",  # Should never leak onto cancel row
        "bonus_cancel_pub_date": "2024-05-20",
        "a_registration_date": "2024-07-08",
        "a_xr_date": "2024-07-09",
        "a_bonus_date": "2024-07-09",
        "bonus_ratio_rmb": 2.0,
        "dividend_ratio": 0.0,
        "transfer_ratio": 0.0,
        "bonus_amount_rmb": 999999.0,
        "board_plan_bonusnote": "拟10派2元",
        "bonus_cancel_bonusnote": "取消分红",
    }

    calls: list[tuple[str, str, str | None, str | None, int, int]] = []
    cfg = {
        "dataset": "corp.corporate_dividend_events",
        "chunk_id": "20240101_20241231",
        "start_date": "2024-01-01",
        "end_date": "2024-12-31",
        "page_size": 5000,
    }
    table, stats = mod.extract_tier3_corp_table(
        cfg, query_page=_make_orm_fetcher({"STK_XR_XD": [full_record, cancelled_record]}, calls_log=calls),
    )
    assert [c[1] for c in calls if c[2] is not None] == [
        "board_plan_pub_date",
        "shareholders_plan_pub_date",
        "implementation_pub_date",
        "bonus_cancel_pub_date",
    ]
    assert stats["quarantined_rows"] == 0
    rows_by_pk = {(r["source_record_id"], r["lifecycle_stage"]): r for r in table.to_pylist()}

    # board_plan: retains disclosed board-note ratio; all downstream dates, unmentioned ratios, and bonus_amount_rmb NULL.
    bp = rows_by_pk[(1001, "board_plan")]
    assert bp["pub_date"] == date(2024, 3, 30)
    assert bp["stage_progress"] == "board_plan"
    assert bp["board_plan_pub_date"] == date(2024, 3, 30)
    assert bp["cash_dividend_per_10"] == pytest.approx(7.19)
    for col in (
        "bonus_share_per_10",
        "transfer_share_per_10",
        "shareholders_plan_pub_date",
        "implementation_pub_date",
        "bonus_cancel_pub_date",
        "registration_date",
        "ex_dividend_date",
        "bonus_date",
        "bonus_amount_rmb",
    ):
        assert bp[col] is None, f"board_plan leaked future column {col}={bp[col]!r}"
    assert json.loads(bp["extra_json"]) == {"board_plan_bonusnote": "10派7.19元(预案)"}

    # shareholders_plan: retains disclosed shareholders-note ratio; execution dates, cancel date, bonus_amount_rmb NULL.
    sp = rows_by_pk[(1001, "shareholders_plan")]
    assert sp["pub_date"] == date(2024, 5, 15)
    assert sp["stage_progress"] == "shareholders_approved"
    assert sp["board_plan_pub_date"] == date(2024, 3, 30)
    assert sp["shareholders_plan_pub_date"] == date(2024, 5, 15)
    assert sp["cash_dividend_per_10"] == pytest.approx(7.19)
    for col in (
        "bonus_share_per_10",
        "transfer_share_per_10",
        "implementation_pub_date",
        "bonus_cancel_pub_date",
        "registration_date",
        "ex_dividend_date",
        "bonus_date",
        "bonus_amount_rmb",
    ):
        assert sp[col] is None, f"shareholders_plan leaked future column {col}={sp[col]!r}"
    assert set(json.loads(sp["extra_json"])) == {"board_plan_bonusnote", "shareholders_plan_bonusnote"}

    # implementation: full execution dates, final ratios, and bonus_amount_rmb visible; mutable plan_progress excluded.
    imp = rows_by_pk[(1001, "implementation")]
    assert imp["pub_date"] == date(2024, 6, 10)
    assert imp["stage_progress"] == "implemented"
    assert imp["cash_dividend_per_10"] == pytest.approx(7.19)
    assert imp["registration_date"] == date(2024, 6, 18)
    assert imp["ex_dividend_date"] == date(2024, 6, 19)
    assert imp["bonus_date"] == date(2024, 6, 19)
    assert imp["bonus_amount_rmb"] == pytest.approx(13952000000.0)
    assert imp["bonus_cancel_pub_date"] is None
    assert "plan_progress" not in json.loads(imp["extra_json"])

    # cancel: execution dates, mutable ratios & bonus_amount_rmb strictly NULL.
    cn = rows_by_pk[(1002, "cancel")]
    assert cn["pub_date"] == date(2024, 5, 20)
    assert cn["stage_progress"] == "cancelled"
    assert cn["bonus_cancel_pub_date"] == date(2024, 5, 20)
    for col in (
        "cash_dividend_per_10",
        "bonus_share_per_10",
        "transfer_share_per_10",
        "implementation_pub_date",
        "registration_date",
        "ex_dividend_date",
        "bonus_date",
        "bonus_amount_rmb",
    ):
        assert cn[col] is None

    # True I1 Prefix Invariance: mutating OR truncating all future fields leaves earlier stages byte-identical.
    mutated = {
        **full_record,
        "shareholders_plan_pub_date": "2024-05-29",
        "implementation_pub_date": "2024-08-28",
        "bonus_cancel_pub_date": "2024-09-01",
        "a_registration_date": "2024-09-10",
        "a_xr_date": "2024-09-11",
        "a_bonus_date": "2024-09-12",
        "bonus_amount_rmb": 999999999999.0,
        "shareholders_plan_bonusnote": "MUTATED_SH",
        "implementation_bonusnote": "MUTATED_IMPL",
        "plan_progress": "MUTATED_PROG",
    }
    truncated = {
        **full_record,
        "shareholders_plan_pub_date": None,
        "implementation_pub_date": None,
        "bonus_cancel_pub_date": None,
        "a_registration_date": None,
        "a_xr_date": None,
        "a_bonus_date": None,
        "bonus_amount_rmb": None,
        "shareholders_plan_bonusnote": None,
        "implementation_bonusnote": None,
        "plan_progress": None,
    }
    for variant in (mutated, truncated):
        t_var, _ = mod.extract_tier3_corp_table(cfg, query_page=_make_orm_fetcher({"STK_XR_XD": [variant]}))
        var_bp = next(r for r in t_var.to_pylist() if r["lifecycle_stage"] == "board_plan")
        assert var_bp == bp

    # Shareholders stage invariant under post-shareholder mutations.
    sh_mutated = {
        **full_record,
        "implementation_pub_date": "2024-11-11",
        "a_xr_date": "2024-11-20",
        "bonus_amount_rmb": 1.23,
        "implementation_bonusnote": "LATER_MUTATION",
        "plan_progress": "LATER_PROG",
    }
    t_sh, _ = mod.extract_tier3_corp_table(cfg, query_page=_make_orm_fetcher({"STK_XR_XD": [sh_mutated]}))
    var_sp = next(r for r in t_sh.to_pylist() if r["lifecycle_stage"] == "shareholders_plan")
    assert var_sp == sp


# Gate 1 R1 P0-1 + R2 P1-3 regression: point-in-time ratio & progress invariance with disclosed stage values.
@pytest.mark.parametrize(
    "stage,cutoff,expected_cash",
    [
        ("board_plan", "2024-05-01", 1.0),
        ("shareholders_plan", "2024-05-01", 2.0),
        ("implementation", "2024-08-01", 9.0),
    ],
)
def test_dividend_ratios_and_progress_are_point_in_time(stage: str, cutoff: str, expected_cash: float) -> None:
    cfg = dict(dataset="corp.corporate_dividend_events", start_date="2024-01-01")
    approved = dict(
        id=1, code="000001.XSHE", board_plan_pub_date="2024-03-01",
        shareholders_plan_pub_date="2024-04-01", bonus_ratio_rmb=2,
        dividend_ratio=0, transfer_ratio=0, board_plan_bonusnote="10派1元",
        shareholders_plan_bonusnote="10派2元",
    )
    implemented = dict(
        approved, implementation_pub_date="2024-06-01",
        bonus_ratio_rmb=9, dividend_ratio=2, transfer_ratio=3,
        plan_progress="已实施",
    )
    cancelled = dict(implemented, bonus_cancel_pub_date="2024-10-01", plan_progress="已取消")

    def stage_row(raw: dict[str, Any], end: str) -> dict[str, Any]:
        fetch = _make_orm_fetcher({"STK_XR_XD": [raw]})
        table, _ = mod.extract_tier3_corp_table({**cfg, "end_date": end}, query_page=fetch)
        return next(row for row in table.to_pylist() if row["lifecycle_stage"] == stage)

    before = implemented if stage == "implementation" else approved
    early = stage_row(before, cutoff)
    late = stage_row(cancelled, "2024-12-31")
    assert early == late
    assert early["cash_dividend_per_10"] == pytest.approx(expected_cash)


# Gate 1 R2 P1-3 regression: stage-disclosed cash/bonus/transfer ratios preserved and unverifiable notes stay NULL.
def test_dividend_keeps_the_cash_ratio_disclosed_at_each_stage() -> None:
    cfg = dict(dataset="corp.corporate_dividend_events", start_date="2024-01-01", end_date="2024-12-31")
    row = dict(
        id=1, code="000001.XSHE", board_plan_pub_date="2024-03-01",
        shareholders_plan_pub_date="2024-04-01", board_plan_bonusnote="10派1元",
        shareholders_plan_bonusnote="10派2元", implementation_pub_date="2024-06-01",
        bonus_ratio_rmb=9, dividend_ratio=2, transfer_ratio=3,
    )
    fetch = _make_orm_fetcher({"STK_XR_XD": [row]})
    table, _ = mod.extract_tier3_corp_table(cfg, query_page=fetch)
    actual = {r["lifecycle_stage"]: r["cash_dividend_per_10"] for r in table.to_pylist()}
    assert actual == {"board_plan": 1.0, "shareholders_plan": 2.0, "implementation": 9.0}


@pytest.mark.parametrize(
    ("note", "expected"),
    [
        ("10派1元", (1.0, None, None)),
        ("每10股派发现金红利人民币1.25元(税后1.125元)", (1.25, None, None)),
        ("10送2转3.5派1.5元(含税)", (1.5, 2.0, 3.5)),
        ("不分配不转增", (0.0, 0.0, 0.0)),
        ("10派0.5美元", (None, None, None)),
        ("2024年10月拟每股派0.5元", (None, None, None)),
        (None, (None, None, None)),
    ],
)
def test_bonusnote_stage_ratio_parser_fail_closed_boundaries(
    note: str | None, expected: tuple[float | None, float | None, float | None],
) -> None:
    assert mod._parse_bonusnote_ratios(note) == expected


# ---------------------------------------------------------------------------
# Spec-First #2: I1 Dividend cross-window zero loss & zero PK collision
# ---------------------------------------------------------------------------
def test_ce2_dividend_cross_window_disjoint_and_duckdb_coexistence(tmp_path: Path) -> None:
    mod.register_tier3_corp_specs()
    cross_year = {
        "id": 2001,
        "code": "000002.XSHE",
        "report_date": "2004-06-30",
        "bonus_type": "interim",
        "board_plan_pub_date": "2004-12-27",
        "shareholders_plan_pub_date": None,
        "implementation_pub_date": "2005-01-10",
        "bonus_cancel_pub_date": None,
        "a_registration_date": "2005-01-14",
        "a_xr_date": "2005-01-17",
        "a_bonus_date": "2005-01-17",
        "bonus_ratio_rmb": 1.5,
        "dividend_ratio": 0.0,
        "transfer_ratio": 0.0,
        "bonus_amount_rmb": 340000000.0,
    }
    # Even if upstream ignores SQL bounds (bypass_date_filter=True), Python window filter keeps chunks PK-disjoint.
    fetcher = _make_orm_fetcher({"STK_XR_XD": [cross_year]}, bypass_date_filter=True)
    c2004, c2005 = mod.plan_tier3_corp_chunks(
        "corp.corporate_dividend_events", start_date="2004-01-01", end_date="2005-12-31", window_years=1,
    )
    pq_2004, res_2004, sc_2004 = _write_cfg_and_extract(tmp_path, c2004, query_page=fetcher)
    pq_2005, res_2005, sc_2005 = _write_cfg_and_extract(tmp_path, c2005, query_page=fetcher)

    verify_local_chunk(pq_2004, res_2004, c2004)
    verify_local_chunk(pq_2005, res_2005, c2005)
    rows_2004 = pq.read_table(pq_2004).to_pylist()
    rows_2005 = pq.read_table(pq_2005).to_pylist()
    assert [(r["lifecycle_stage"], r["pub_date"], r["ex_dividend_date"]) for r in rows_2004] == [
        ("board_plan", date(2004, 12, 27), None),
    ]
    assert [(r["lifecycle_stage"], r["pub_date"], r["ex_dividend_date"]) for r in rows_2005] == [
        ("implementation", date(2005, 1, 10), date(2005, 1, 17)),
    ]

    db_path = tmp_path / "cross_window.duckdb"
    with duckdb.connect(str(db_path)) as conn:
        ci_2004 = _to_chunk_input(c2004.chunk_id, pq_2004, sc_2004)
        ci_2005 = _to_chunk_input(c2005.chunk_id, pq_2005, sc_2005)
        rep1 = load_chunks(conn, "corp.corporate_dividend_events", [ci_2004, ci_2005])
        assert (rep1.inserted_rows, rep1.loaded_chunks, rep1.total_rows) == (2, 2, 2)
        stored = conn.execute(
            "SELECT lifecycle_stage, pub_date, ex_dividend_date, bonus_amount_rmb "
            "FROM corp.corporate_dividend_events ORDER BY pub_date"
        ).fetchall()
        assert stored == [
            ("board_plan", date(2004, 12, 27), None, None),
            ("implementation", date(2005, 1, 10), date(2005, 1, 17), pytest.approx(340000000.0)),
        ]
        rep2 = load_chunks(conn, "corp.corporate_dividend_events", [ci_2004, ci_2005])
        assert (rep2.inserted_rows, rep2.skipped_chunks, rep2.total_rows) == (0, 2, 2)


# ---------------------------------------------------------------------------
# Spec-First #3: Unlock dual-source union (LIST + UNLIMIT) & forbidden API guard
# ---------------------------------------------------------------------------
def test_ce3_unlock_dual_source_coexistence_and_no_locked_shares_api(tmp_path: Path) -> None:
    mod.register_tier3_corp_specs()
    # Guard: extractor must never reference STK_LOCK_SHARES or get_locked_shares.
    src_text = EXTRACTOR_PATH.read_text(encoding="utf-8")
    assert "STK_LOCK_SHARES" not in src_text
    assert "get_locked_shares" not in src_text

    tables = {
        "STK_LIMITED_SHARES_LIST": [
            {
                "id": 77,
                "code": "000001.XSHE",
                "pub_date": "2024-06-03",
                "shareholder_name": "Holder A",
                "expected_unlimited_date": "2024-06-10",
                "expected_unlimited_number": 1000000.0,
                "expected_unlimited_ratio": 1.25,
                "actual_unlimited_date": "2024-06-10",
                "actual_unlimited_number": 950000.0,
                "actual_unlimited_ratio": 1.18,
                "limited_reason_id": 301001.0,
                "limited_reason": "IPO",
            },
        ],
        "STK_LIMITED_SHARES_UNLIMIT": [
            {
                "id": 77,
                "code": "000001.XSHE",
                "pub_date": "2024-06-03",
                "shareholder_name": "Holder A",
                "day": "2024-06-10",
                "actual_unlimited_number": 950000.0,
                "actual_unlimited_ratio": 1.18,
                "actual_trade_number": 800000.0,
                "limited_reason_id": 301001,
                "limited_reason": "IPO",
                "trade_condition": "tradable_after_unlock",
            },
        ],
    }
    calls: list[tuple[str, str, str, str, int, int]] = []
    chunk = mod.plan_tier3_corp_chunks(
        "corp.corporate_unlock_events", start_date="2024-01-01", end_date="2024-12-31", window_years=1,
    )[0]
    pq_path, res_path, sidecar = _write_cfg_and_extract(
        tmp_path, chunk, query_page=_make_orm_fetcher(tables, calls_log=calls),
    )
    assert {c[0] for c in calls} == {"STK_LIMITED_SHARES_LIST", "STK_LIMITED_SHARES_UNLIMIT"}
    verify_local_chunk(pq_path, res_path, chunk)

    with duckdb.connect(str(tmp_path / "unlock.duckdb")) as conn:
        rep = load_chunks(conn, "corp.corporate_unlock_events", [_to_chunk_input(chunk.chunk_id, pq_path, sidecar)])
        assert rep.inserted_rows == 2
        rows = conn.execute(
            "SELECT record_kind, expected_num, actual_trade_num, actual_unlock_date, limited_reason_id "
            "FROM corp.corporate_unlock_events ORDER BY record_kind"
        ).fetchall()
        assert rows == [
            ("list", pytest.approx(1000000.0), None, date(2024, 6, 10), "301001"),
            ("unlimit", None, pytest.approx(800000.0), date(2024, 6, 10), "301001"),
        ]


# ---------------------------------------------------------------------------
# Spec-First #4: Fail-closed quarantine of missing / sentinel (<1990-01-01) pub_date
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("dataset", "jq_table", "extra_fields"),
    [
        (
            "corp.corporate_capital_change_events",
            "STK_CAPITAL_CHANGE",
            {"change_date": "2024-05-01", "change_reason_id": 302001.0, "share_total": 1000.0, "share_trade_total": 800.0},
        ),
        (
            "corp.corporate_pledge_events",
            "STK_SHARES_PLEDGE",
            {"pledgor": "P1", "pledgee": "Bank", "pledge_number": 500.0, "start_date": "2024-05-01", "is_buy_back": "1"},
        ),
        (
            "corp.corporate_freeze_events",
            "STK_SHARES_FROZEN",
            {"frozen_person": "F1", "frozen_number": 300.0, "start_date": "2024-05-01", "freeze_executor": "Court"},
        ),
    ],
)
def test_ce4_missing_and_sentinel_pub_date_quarantined_fail_closed(
    tmp_path: Path, dataset: str, jq_table: str, extra_fields: dict[str, Any],
) -> None:
    mod.register_tier3_corp_specs()
    raw_rows = [
        {"id": 1, "code": "000001.XSHE", "pub_date": "2024-05-10", **extra_fields},
        {"id": 2, "code": "000001.XSHE", "pub_date": None, **extra_fields},
        {"id": 3, "code": "000001.XSHE", "pub_date": "1900-01-01", **extra_fields},
        {"id": 4, "code": "000001.XSHE", "pub_date": "1989-12-31", **extra_fields},
        {"id": 5, "code": "   ", "pub_date": "2024-05-11", **extra_fields},
    ]
    chunk = mod.plan_tier3_corp_chunks(dataset, start_date="2024-01-01", end_date="2024-12-31", window_years=1)[0]
    pq_path, res_path, sidecar = _write_cfg_and_extract(
        tmp_path, chunk, query_page=_make_orm_fetcher({jq_table: raw_rows}, bypass_date_filter=True),
    )
    assert sidecar["rows"] == 1
    assert sidecar["quarantined_rows"] == 4
    assert sidecar["quarantine_reasons"] == {"missing_pub_date": 1, "sentinel_pub_date": 2, "invalid_key": 1}
    verify_local_chunk(pq_path, res_path, chunk)

    with duckdb.connect(str(tmp_path / "quarantine.duckdb")) as conn:
        rep = load_chunks(conn, dataset, [_to_chunk_input(chunk.chunk_id, pq_path, sidecar)])
        assert rep.inserted_rows == 1
        bad = conn.execute(f"SELECT count(*) FROM {dataset} WHERE pub_date IS NULL OR pub_date < DATE '1990-01-01'").fetchone()[0]
        assert bad == 0


# ---------------------------------------------------------------------------
# Spec-First #5: Cursor pagination (page_size=3) + idempotent DuckDB load_chunks
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("n_rows", [6, 7])
def test_ce5_cursor_pagination_and_idempotent_duckdb_load(tmp_path: Path, n_rows: int) -> None:
    mod.register_tier3_corp_specs()
    # Non-monotonic pub_date vs id verifies id-cursor pagination does not drop out-of-date-order rows.
    raw_rows = [
        {
            "id": 100 + idx * 7,
            "code": f"00000{(idx % 3) + 1}.XSHE",
            "pub_date": date(2024, 6, 20 - idx).isoformat(),
            "change_date": "2024-06-01",
            "share_total": float(1000 + idx),
            "share_trade_total": float(800 + idx),
        }
        for idx in range(n_rows)
    ]
    calls: list[tuple[str, str, str | None, str | None, int, int]] = []
    chunk = mod.plan_tier3_corp_chunks(
        "corp.corporate_capital_change_events",
        start_date="2024-01-01",
        end_date="2024-12-31",
        window_years=1,
        page_size=3,
    )[0]
    pq_path, res_path, sidecar = _write_cfg_and_extract(
        tmp_path, chunk, query_page=_make_orm_fetcher({"STK_CAPITAL_CHANGE": raw_rows}, calls_log=calls),
    )
    expected_window_pages = (n_rows // 3) + 1  # 6 -> 3 calls (3,3,0); 7 -> 3 calls (3,3,1)
    window_calls = [c for c in calls if c[2] is not None]
    assert len(window_calls) == expected_window_pages
    assert sidecar["api_calls"] == expected_window_pages + 2  # +2 empty missing/sentinel audit calls on chunk 0
    assert sidecar["api_raw_rows"] == n_rows
    assert sidecar["rows"] == n_rows
    assert [c[4] for c in window_calls] == [-1, 114, 135]
    verify_local_chunk(pq_path, res_path, chunk)

    with duckdb.connect(str(tmp_path / "paged.duckdb")) as conn:
        ci = _to_chunk_input(chunk.chunk_id, pq_path, sidecar)
        rep1 = load_chunks(conn, "corp.corporate_capital_change_events", [ci])
        assert (rep1.inserted_rows, rep1.loaded_chunks, rep1.skipped_chunks, rep1.total_rows) == (n_rows, 1, 0, n_rows)
        rep2 = load_chunks(conn, "corp.corporate_capital_change_events", [ci])
        assert (rep2.inserted_rows, rep2.loaded_chunks, rep2.skipped_chunks, rep2.total_rows) == (0, 0, 1, n_rows)


def test_pagination_guard_and_64bit_bigint_precision() -> None:
    big_id = "9007199254740993"  # 2**53 + 1: would lose precision if parsed through float
    cfg = {
        "dataset": "corp.corporate_pledge_events",
        "chunk_id": "20240101_20241231",
        "start_date": "2024-01-01",
        "end_date": "2024-12-31",
        "page_size": 10,
    }
    table, _ = mod.extract_tier3_corp_table(
        cfg,
        query_page=lambda *_: pd.DataFrame([{"id": big_id, "code": "000001.xshe", "pub_date": "2024-04-01"}]),
    )
    row = table.to_pylist()[0]
    assert row["source_record_id"] == 9007199254740993
    assert row["instrument_id"] == "000001.XSHE"

    # Non-advancing cursor fails closed instead of looping forever.
    def _stuck_page(*_: Any) -> pd.DataFrame:
        return pd.DataFrame([{"id": 5, "code": "000001.XSHE", "pub_date": "2024-04-01"}])

    with pytest.raises(ValueError, match="non-advancing"):
        mod.extract_tier3_corp_table({**cfg, "page_size": 1}, query_page=_stuck_page)

    with pytest.raises(ValueError, match="page_size"):
        mod.extract_tier3_corp_table({**cfg, "page_size": True}, query_page=_stuck_page)


# Gate 1 R1 P1-1 regression: page_size > 5000 must fail closed (never silently truncate at provider cap).
def test_page_size_above_provider_cap_cannot_drop_rows() -> None:
    cfg = dict(
        dataset="corp.corporate_capital_change_events",
        start_date="2024-01-01",
        end_date="2024-12-31",
        page_size=5001,
    )
    rows = [dict(id=i, code="000001.XSHE", pub_date="2024-02-01") for i in range(1, 5002)]
    fetch = _make_orm_fetcher({"STK_CAPITAL_CHANGE": rows})

    def capped(table: str, col: str, start: str | None, end: str | None, last_id: int, page_size: int) -> pd.DataFrame:
        return fetch(table, col, start, end, last_id, min(page_size, 5000))

    with pytest.raises(ValueError, match="page_size"):
        mod.plan_tier3_corp_chunks("corp.corporate_capital_change_events", page_size=5001)
    try:
        table, _ = mod.extract_tier3_corp_table(cfg, query_page=capped)
    except ValueError as exc:
        assert "page_size" in str(exc)
    else:
        assert sorted(table["source_record_id"].to_pylist()) == list(range(1, 5002))

    # At the exact 5,000 provider cap, all 5,001 rows are paginated cleanly across 2 pages.
    table_ok, _ = mod.extract_tier3_corp_table({**cfg, "page_size": 5000}, query_page=capped)
    assert table_ok.num_rows == 5001


# Gate 1 R1 P1-2 regression: missing & sentinel pub_date counted under ORM date predicates without cross-window dupes.
def test_missing_and_sentinel_are_counted_with_source_date_filter() -> None:
    cfg = dict(dataset="corp.corporate_capital_change_events", start_date="2024-01-01", end_date="2024-12-31")
    rows = [
        dict(id=i, code="000001.XSHE", pub_date=day)
        for i, day in enumerate(("2024-02-01", None, "1900-01-01"), start=1)
    ]
    fetch = _make_orm_fetcher({"STK_CAPITAL_CHANGE": rows})
    table, stats = mod.extract_tier3_corp_table(cfg, query_page=fetch)
    assert table["source_record_id"].to_pylist() == [1]
    assert stats["quarantined_rows"] == 2
    assert stats["quarantine_reasons"] == {"missing_pub_date": 1, "sentinel_pub_date": 1}

    # Multi-chunk plan audits invalid pub_date ONLY on chunk 0 (zero cross-window double counting).
    c2023, c2024 = mod.plan_tier3_corp_chunks(
        "corp.corporate_capital_change_events", start_date="2023-01-01", end_date="2024-12-31", window_years=1,
    )
    assert c2023.config["audit_invalid_pub_date"] is True
    assert c2024.config["audit_invalid_pub_date"] is False
    _, st0 = mod.extract_tier3_corp_table(c2023.config, query_page=fetch)
    t1, st1 = mod.extract_tier3_corp_table(c2024.config, query_page=fetch)
    assert st0["quarantined_rows"] == 2
    assert st1["quarantined_rows"] == 0
    assert t1["source_record_id"].to_pylist() == [1]


# ---------------------------------------------------------------------------
# Spec-First #6: Isolated PYTHONPATH standalone remote execution + verify_local_chunk
# ---------------------------------------------------------------------------
def test_ce6_standalone_remote_entrypoint_under_isolated_pythonpath(tmp_path: Path) -> None:
    remote_site = tmp_path / "remote_site"
    remote_site.mkdir()
    (remote_site / "jqdata.py").write_text(
        """
import pandas as pd

class _Col:
    def __init__(self, name): self.name = name
    def __ge__(self, v): return ("ge", self.name, v)
    def __le__(self, v): return ("le", self.name, v)
    def __gt__(self, v): return ("gt", self.name, v)
    def is_(self, v): return ("is", self.name, v)
    def asc(self): return ("asc", self.name)

class _Model:
    def __init__(self, table): self._table = table
    def __getattr__(self, name): return _Col(name)

class _Query:
    def __init__(self, model):
        self.model = model
        self.filters = []
        self.limit_n = 5000
    def filter(self, *conds):
        self.filters.extend(conds)
        return self
    def order_by(self, *cols):
        return self
    def limit(self, n):
        self.limit_n = n
        return self

def query(model):
    return _Query(model)

class _Finance:
    STK_XR_XD = _Model("STK_XR_XD")
    STK_CAPITAL_CHANGE = _Model("STK_CAPITAL_CHANGE")
    _DATA = {
        "STK_XR_XD": [
            {
                "id": 501,
                "code": "000001.XSHE",
                "report_date": "2023-12-31",
                "bonus_type": "annual",
                "board_plan_pub_date": "2024-03-20",
                "shareholders_plan_pub_date": "2024-05-10",
                "implementation_pub_date": "2024-06-05",
                "bonus_cancel_pub_date": None,
                "a_registration_date": "2024-06-12",
                "a_xr_date": "2024-06-13",
                "a_bonus_date": "2024-06-13",
                "bonus_ratio_rmb": 3.5,
                "dividend_ratio": 0.0,
                "transfer_ratio": 0.0,
                "bonus_amount_rmb": 5000000.0,
            },
        ],
        "STK_CAPITAL_CHANGE": [
            {"id": 1, "code": "000001.XSHE", "pub_date": "2024-02-01"},
            {"id": 2, "code": "000001.XSHE", "pub_date": None},
            {"id": 3, "code": "000001.XSHE", "pub_date": "1900-01-01"},
        ],
    }
    def run_query(self, q):
        out = []
        for row in self._DATA.get(q.model._table, []):
            ok = True
            for op, col, val in q.filters:
                rv = row.get(col)
                if op == "is":
                    if rv is not val: ok = False; break
                    continue
                if rv is None:
                    ok = False; break
                if op == "ge" and str(rv) < str(val): ok = False; break
                if op == "le" and str(rv) > str(val): ok = False; break
                if op == "gt" and int(rv) <= int(val): ok = False; break
            if ok:
                out.append(dict(row))
        out.sort(key=lambda r: int(r["id"]))
        return pd.DataFrame(out[:q.limit_n])

finance = _Finance()
""",
        encoding="utf-8",
    )

    remote_work = tmp_path / "remote_work"
    remote_work.mkdir()
    standalone_script = remote_work / "jq_gapfill_tier3_corp.py"
    standalone_script.write_text(EXTRACTOR_PATH.read_text(encoding="utf-8"), encoding="utf-8")

    chunk = mod.plan_tier3_corp_chunks(
        "corp.corporate_dividend_events", start_date="2024-01-01", end_date="2024-12-31", window_years=1,
    )[0]
    cfg_path = remote_work / f"ak_div_{chunk.chunk_id}.config.json"
    cfg_path.write_bytes(chunk.canonical_config_bytes())

    cap_chunk = mod.plan_tier3_corp_chunks(
        "corp.corporate_capital_change_events", start_date="2024-01-01", end_date="2024-12-31", window_years=1,
    )[0]
    cap_cfg = remote_work / f"ak_cap_{cap_chunk.chunk_id}.config.json"
    cap_cfg.write_bytes(cap_chunk.canonical_config_bytes())

    # Execute both standalone CLI scenarios sequentially inside one isolated subprocess to avoid
    # redundant pandas/pyarrow cold-start overhead while preserving full per-invocation isolation.
    driver_dir = tmp_path / "_driver"
    driver_dir.mkdir()
    driver_script = driver_dir / "run_scenarios.py"
    driver_script.write_text(
        "import contextlib, io, json, runpy, sys\n"
        "script = sys.argv[1]\n"
        "runs = []\n"
        "for cfg in sys.argv[2:]:\n"
        "    sys.modules.pop('jqdata', None)\n"
        "    buf = io.StringIO()\n"
        "    sys.argv = [script, '--config', cfg]\n"
        "    with contextlib.redirect_stdout(buf):\n"
        "        try:\n"
        "            runpy.run_path(script, run_name='__main__')\n"
        "            code = 0\n"
        "        except SystemExit as exc:\n"
        "            code = 0 if exc.code is None else exc.code\n"
        "    runs.append({'returncode': code, 'stdout': buf.getvalue()})\n"
        "print(json.dumps(runs))\n",
        encoding="utf-8",
    )

    proc = run_isolated_extractor(
        driver_script,
        [str(standalone_script), str(cfg_path), str(cap_cfg)],
        cwd=remote_work,
        repo_root=ROOT,
        extra_sys_paths=[remote_site],
    )
    assert proc.returncode == 0, f"Standalone run failed: stdout={proc.stdout}\nstderr={proc.stderr}"
    runs = json.loads(proc.stdout)
    assert len(runs) == 2

    div_run, cap_run = runs
    assert div_run["returncode"] == 0, f"Standalone dividend run failed: {div_run}"
    payload = json.loads(div_run["stdout"])
    assert payload["rows"] == 3
    assert payload["api_calls"] == 9  # 4 window stage calls + 4 sentinel audits + 1 all-stage-NULL audit
    pq_path = remote_work / f"ak_div_{chunk.chunk_id}.parquet"
    res_path = remote_work / f"ak_div_{chunk.chunk_id}.result.json"
    sidecar, row_count = verify_local_chunk(pq_path, res_path, chunk)
    assert row_count == 3
    assert sidecar["chunk_id"] == chunk.chunk_id
    # No leftover temporary files.
    assert not list(remote_work.glob("*.tmp"))
    # Confirm board_plan row from standalone run has NULL ex_dividend_date and NULL mutable ratios.
    rows = {r["lifecycle_stage"]: r for r in pq.read_table(pq_path).to_pylist()}
    assert rows["board_plan"]["ex_dividend_date"] is None
    assert rows["board_plan"]["cash_dividend_per_10"] is None
    assert rows["implementation"]["ex_dividend_date"] == date(2024, 6, 13)
    assert rows["implementation"]["cash_dividend_per_10"] == pytest.approx(3.5)

    # Also verify real _default_jq_query_page ORM predicates count missing + sentinel pub_date in standalone mode.
    assert cap_run["returncode"] == 0, f"Standalone cap run failed: {cap_run}"
    cap_payload = json.loads(cap_run["stdout"])
    assert cap_payload["rows"] == 1
    assert cap_payload["quarantined_rows"] == 2
    assert cap_payload["quarantine_reasons"] == {"missing_pub_date": 1, "sentinel_pub_date": 1}
    cap_pq_path = remote_work / f"ak_cap_{cap_chunk.chunk_id}.parquet"
    cap_res_path = remote_work / f"ak_cap_{cap_chunk.chunk_id}.result.json"
    cap_sidecar, cap_row_count = verify_local_chunk(cap_pq_path, cap_res_path, cap_chunk)
    assert cap_row_count == 1
    assert cap_sidecar["chunk_id"] == cap_chunk.chunk_id
