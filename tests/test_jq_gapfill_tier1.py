"""Spec-First, I1/I2 invariant, and standalone remote tests for Tier-1 JQ extractor (NERE-3660)."""
from __future__ import annotations

from datetime import date, timedelta
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from data_pipeline.extractors.jq_gapfill_tier1 import (
    TIER1_COLUMNS,
    active_stocks_in_range,
    build_tier1_window_configs,
    extract_industry_membership,
    extract_st_status,
    infer_board,
    infer_exchange,
    normalize_instrument_id,
    normalize_security_master,
    normalize_trading_calendar,
    resolve_sw_version,
    run_remote_chunk,
)
from data_pipeline.extractors.jq_transport import RemoteRunResult
from data_pipeline.extractors.jq_window_orchestrator import ChunkSpec, run_window, verify_local_chunk
from data_pipeline.loaders.cn_equity_gapfill_loader import (
    ChunkInput,
    compute_file_sha256,
    load_chunks,
    upgrade_trading_calendar,
)
from data_pipeline.loaders.cn_equity_gapfill_specs import get_table_spec
from slots.cn_equity_bars.calendar import load_cn_equity_calendar

ROOT = Path(__file__).resolve().parents[1]
EXTRACTOR_PATH = ROOT / "data_pipeline" / "extractors" / "jq_gapfill_tier1.py"


class _FakeJqApi:
    """In-memory JoinQuant Research API stub for deterministic offline Tier-1 tests."""

    def __init__(
        self,
        *,
        securities: pd.DataFrame | None = None,
        trade_days: list[date] | None = None,
        st_matrix: pd.DataFrame | None = None,
        industry_by_day: dict[str, dict[str, Any]] | None = None,
        st_max_span_days: int | None = None,
        st_error: Exception | None = None,
        st_drop_last_day_over: int | None = None,
    ) -> None:
        self._securities = securities
        self._trade_days = [] if trade_days is None else trade_days
        self._st_matrix = st_matrix
        self._industry_by_day = industry_by_day or {}
        self._st_max_span_days = st_max_span_days
        self._st_error = st_error
        self._st_drop_last_day_over = st_drop_last_day_over
        self.st_calls: list[tuple[str, str]] = []
        self.industry_calls: list[tuple[str, list[str]]] = []

    def get_all_securities(self, types: list[str], date: Any = None) -> pd.DataFrame:
        assert types == ["stock"] and date is None
        assert self._securities is not None
        return self._securities.copy()

    def get_all_trade_days(self) -> Any:
        return self._trade_days

    def get_extras(self, info: str, security_list: list[str], start_date: str, end_date: str, df: bool = True) -> pd.DataFrame:
        assert info == "is_st" and df is True
        self.st_calls.append((start_date, end_date))
        if self._st_error is not None:
            raise self._st_error
        lo, hi = date.fromisoformat(start_date), date.fromisoformat(end_date)
        span = (hi - lo).days
        if self._st_max_span_days is not None and span > self._st_max_span_days:
            raise RuntimeError(f"span {span}d exceeds mock cap {self._st_max_span_days}d")
        assert self._st_matrix is not None
        idx = pd.to_datetime(self._st_matrix.index).date
        sub = self._st_matrix.loc[(idx >= lo) & (idx <= hi), list(security_list)].copy()
        if self._st_drop_last_day_over is not None and span > self._st_drop_last_day_over and len(sub) > 1:
            sub = sub.iloc[:-1]
        return sub

    def get_industry(self, security_list: list[str], date: str) -> dict[str, Any]:
        self.industry_calls.append((date, list(security_list)))
        day_map = self._industry_by_day.get(date, {})
        return {code: day_map.get(code, {}) for code in security_list}


def _run_chunk_via_config(tmp_path: Path, prefix: str, chunk: ChunkSpec, jq_api: Any) -> tuple[Path, Path, dict[str, Any]]:
    cfg_path = tmp_path / f"{prefix}{chunk.chunk_id}.config.json"
    cfg_path.write_bytes(chunk.canonical_config_bytes())
    sidecar = run_remote_chunk(cfg_path, jq_api=jq_api)
    return tmp_path / f"{prefix}{chunk.chunk_id}.parquet", tmp_path / f"{prefix}{chunk.chunk_id}.result.json", sidecar


# ---------------------------------------------------------------------------
# Spec-First #1: ref_security_master sentinel delist_date + tightened NOT NULL
# ---------------------------------------------------------------------------
def test_ce1_security_master_sentinel_and_tightened_not_null(tmp_path: Path) -> None:
    raw = pd.DataFrame(
        {
            "display_name": ["BankA", "StarB", "ChiNextC", "BseD", "DelistedE", "MissingListF"],
            "name": ["BA", "SB", "CC", "BD", "DE", "MF"],
            "start_date": [date(1991, 4, 3), date(2019, 7, 22), date(2018, 6, 11), date(2021, 11, 15), date(2001, 2, 5), pd.NaT],
            "end_date": [date(2200, 1, 1), "9999-12-31", date(2100, 1, 1), date(2200, 1, 1), date(2022, 5, 19), date(2200, 1, 1)],
        },
        index=["000001.XSHE", "688001.XSHG", "300750.XSHE", "430047.BJSE", "600000.XSHG", "002001.XSHE"],
    )
    norm = normalize_security_master(raw)
    by_id = norm.set_index("instrument_id")

    assert pd.isna(by_id.loc["000001.XSHE", "delist_date"])
    assert by_id.loc["600000.XSHG", "delist_date"] == date(2022, 5, 19)
    assert by_id.loc["000001.XSHE", "exchange"] == "XSHE" and by_id.loc["000001.XSHE", "board"] == "main"
    assert by_id.loc["688001.XSHG", "exchange"] == "XSHG" and by_id.loc["688001.XSHG", "board"] == "star"
    assert by_id.loc["300750.XSHE", "exchange"] == "XSHE" and by_id.loc["300750.XSHE", "board"] == "chinext"
    assert by_id.loc["430047.XBEJ", "exchange"] == "XBEJ" and by_id.loc["430047.XBEJ", "board"] == "bse"
    assert pd.isna(by_id.loc["002001.XSHE", "list_date"])
    assert (norm["security_type"] == "stock").all()

    # Feed normalized output containing missing list_date directly into loader -> fail-closed rejection.
    bad_pq = tmp_path / "sec_missing_list.parquet"
    norm.to_parquet(bad_pq, index=False)
    bad_chunk = ChunkInput("master_bad", bad_pq, compute_file_sha256(bad_pq), expected_rows=len(norm))
    with duckdb.connect(str(tmp_path / "sec.duckdb")) as conn:
        with pytest.raises(ValueError, match="NULL values in non-null column 'list_date'"):
            load_chunks(conn, "ref_security_master", [bad_chunk])

        # Verify all 4 tightened NOT NULL columns reject NULL fail-closed.
        valid = norm.loc[norm["list_date"].notna()].reset_index(drop=True)
        for col in ("exchange", "board", "security_type"):
            mutated = valid.copy()
            mutated.loc[0, col] = None
            pq_path = tmp_path / f"sec_null_{col}.parquet"
            mutated.to_parquet(pq_path, index=False)
            with pytest.raises(ValueError, match=f"NULL values in non-null column '{col}'"):
                load_chunks(conn, "ref_security_master", [ChunkInput(f"bad_{col}", pq_path, compute_file_sha256(pq_path))])

        # Valid rows ingest cleanly with NULL delist_date preserved for active stocks.
        ok_pq = tmp_path / "sec_ok.parquet"
        valid.to_parquet(ok_pq, index=False)
        rep = load_chunks(conn, "ref_security_master", [ChunkInput("master_ok", ok_pq, compute_file_sha256(ok_pq))])
        assert (rep.inserted_rows, rep.total_rows) == (5, 5)
        rows = dict(conn.execute("SELECT instrument_id, delist_date FROM main.ref_security_master").fetchall())
        assert rows["000001.XSHE"] is None and rows["600000.XSHG"] == date(2022, 5, 19)


@pytest.mark.parametrize(
    ("raw_code", "exp_id", "exp_ex", "exp_board"),
    [
        ("600000.XSHG", "600000.XSHG", "XSHG", "main"),
        ("605111.XSHG", "605111.XSHG", "XSHG", "main"),
        ("688981.XSHG", "688981.XSHG", "XSHG", "star"),
        ("689009.XSHG", "689009.XSHG", "XSHG", "star"),
        ("000001.XSHE", "000001.XSHE", "XSHE", "main"),
        ("002594.XSHE", "002594.XSHE", "XSHE", "main"),
        ("300750.XSHE", "300750.XSHE", "XSHE", "chinext"),
        ("301269.XSHE", "301269.XSHE", "XSHE", "chinext"),
        ("830799.XBEJ", "830799.XBEJ", "XBEJ", "bse"),
        ("920001.BJSE", "920001.XBEJ", "XBEJ", "bse"),
    ],
)
def test_exchange_and_board_rules(raw_code: str, exp_id: str, exp_ex: str, exp_board: str) -> None:
    assert normalize_instrument_id(raw_code) == exp_id
    assert infer_exchange(raw_code) == exp_ex
    assert infer_board(raw_code) == exp_board


@pytest.mark.parametrize("bad_code", ["", "000001", "000001.NASDAQ", "510300.XSHG", "123456.XSHE"])
def test_exchange_and_board_fail_closed(bad_code: str) -> None:
    with pytest.raises(ValueError):
        infer_board(bad_code)


# ---------------------------------------------------------------------------
# Spec-First #2: I2 calendar continuity + lossless 3->6 col upgrade + slots calendar
# ---------------------------------------------------------------------------
def test_ce2_i2_calendar_extraction_and_lossless_upgrade(tmp_path: Path) -> None:
    # Synthetic open days crossing New Year holiday (Jan 1-4) and weekend (Jan 10-11).
    open_days = [
        date(2025, 12, 29), date(2025, 12, 30), date(2025, 12, 31),
        date(2026, 1, 5), date(2026, 1, 6), date(2026, 1, 7), date(2026, 1, 8), date(2026, 1, 9),
        date(2026, 1, 12), date(2026, 1, 13), date(2026, 1, 14), date(2026, 1, 15), date(2026, 1, 16),
    ]
    cfg = build_tier1_window_configs(tmp_path, calendar_start="2025-12-29", calendar_end="2026-01-18")["ref_trading_calendar"]
    pq_path, res_path, sidecar = _run_chunk_via_config(tmp_path, cfg.task_prefix, cfg.chunks[0], _FakeJqApi(trade_days=np.array(open_days, dtype=object)))
    verified, rows = verify_local_chunk(pq_path, res_path, cfg.chunks[0], default_expected_columns=cfg.expected_columns)
    assert rows == 21 and verified["row_count"] == 21 and sidecar["api_calls"] == 1

    # Seed pre-existing 3-col legacy ref_trading_calendar over overlapping sub-window.
    legacy_days = [date(2026, 1, 5) + timedelta(days=i) for i in range(12)]
    legacy_df = pd.DataFrame(
        [("XSHG", d, d in set(open_days)) for d in legacy_days],
        columns=["calendar_id", "trade_date", "is_open"],
    )
    chunk_in = ChunkInput(cfg.chunks[0].chunk_id, pq_path, verified["sha256"], expected_rows=rows)
    with duckdb.connect(str(tmp_path / "cal_i2.duckdb")) as conn:
        conn.execute("CREATE TABLE main.ref_trading_calendar (calendar_id VARCHAR, trade_date DATE, is_open BOOLEAN)")
        conn.register("_legacy", legacy_df)
        conn.execute("INSERT INTO main.ref_trading_calendar SELECT * FROM _legacy")
        conn.unregister("_legacy")

        rep = upgrade_trading_calendar(conn, chunk_in)
        assert (rep.inserted_rows, rep.total_rows, rep.loaded_chunks) == (21 - 12, 21, 1)
        assert [r[0] for r in conn.execute("DESCRIBE main.ref_trading_calendar").fetchall()] == list(TIER1_COLUMNS["ref_trading_calendar"])

        # Strict prev_trade_date < trade_date < next_trade_date with NULL endpoints.
        bad = conn.execute(
            "SELECT count(*) FROM main.ref_trading_calendar "
            "WHERE (prev_trade_date IS NOT NULL AND prev_trade_date >= trade_date) "
            "   OR (next_trade_date IS NOT NULL AND trade_date >= next_trade_date)"
        ).fetchone()[0]
        assert bad == 0
        first_row = conn.execute("SELECT prev_trade_date, next_trade_date FROM main.ref_trading_calendar WHERE trade_date = DATE '2025-12-29'").fetchone()
        last_row = conn.execute("SELECT prev_trade_date, next_trade_date FROM main.ref_trading_calendar WHERE trade_date = DATE '2026-01-18'").fetchone()
        assert first_row == (None, date(2025, 12, 30)) and last_row == (date(2026, 1, 16), None)

        # Native slots/cn_equity_bars/calendar.py loads upgraded calendar cleanly.
        cal = load_cn_equity_calendar(conn, start="2025-12-29", end="2026-01-18", calendar_id="XSHG")
        assert [d.date() for d in cal.sessions()] == open_days


# ---------------------------------------------------------------------------
# Spec-First #3: is_st recursive bisection against >180d error & axis truncation
# ---------------------------------------------------------------------------
def test_ce3_st_recursive_bisection_matches_full_and_counts_api_calls() -> None:
    stocks = ["000001.XSHE", "600000.XSHG"]
    # 12 monthly sample trade days spanning a full year (364 calendar days).
    trade_days = [date(2025, m, 15) for m in range(1, 13)]
    st_matrix = pd.DataFrame(
        {
            "000001.XSHE": [m % 3 == 0 for m in range(1, 13)],
            "600000.XSHG": [m >= 7 for m in range(1, 13)],
        },
        index=pd.Index(trade_days, name="trade_date"),
    )

    full_api = _FakeJqApi(st_matrix=st_matrix)
    full_df, full_calls, full_raw = extract_st_status(
        full_api, stocks=stocks, start_date="2025-01-01", end_date="2025-12-31", trade_days=trade_days,
    )
    assert full_calls == 1 and full_raw == 24

    # Mock raises on >180 calendar days (364d -> 182d/181d -> 4 quarters <=91d -> 1 + 2 + 4 = 7 calls).
    bisect_api = _FakeJqApi(st_matrix=st_matrix, st_max_span_days=180)
    bisect_df, bisect_calls, bisect_raw = extract_st_status(
        bisect_api, stocks=stocks, start_date="2025-01-01", end_date="2025-12-31", trade_days=trade_days,
    )
    pd.testing.assert_frame_equal(bisect_df, full_df)
    assert bisect_calls == len(bisect_api.st_calls) == 7
    assert bisect_raw == full_raw

    # Silent date-axis truncation on >185d also triggers bisection and heals to exact parity.
    trunc_api = _FakeJqApi(st_matrix=st_matrix, st_drop_last_day_over=185)
    trunc_df, trunc_calls, _ = extract_st_status(
        trunc_api, stocks=stocks, start_date="2025-01-01", end_date="2025-12-31", trade_days=trade_days,
    )
    pd.testing.assert_frame_equal(trunc_df, full_df)
    assert trunc_calls == len(trunc_api.st_calls) == 3

    # Persistent failure below 1-month min span fails closed; rate-limit stops on 1st call (0 bisection).
    fail_api = _FakeJqApi(st_matrix=st_matrix, st_error=RuntimeError("upstream failure"))
    with pytest.raises(RuntimeError, match="upstream failure"):
        extract_st_status(fail_api, stocks=stocks, start_date="2025-01-01", end_date="2025-01-31", trade_days=[date(2025, 1, 15)])
    assert len(fail_api.st_calls) == 1

    rl_api = _FakeJqApi(st_matrix=st_matrix, st_error=RuntimeError("HTTP 429 rate limit exceeded"))
    with pytest.raises(RuntimeError, match="429"):
        extract_st_status(rl_api, stocks=stocks, start_date="2025-01-01", end_date="2025-12-31", trade_days=trade_days)
    assert len(rl_api.st_calls) == 1


# ---------------------------------------------------------------------------
# Spec-First #4: sw_version boundary switch + loader fail-closed on missing sw_version
# ---------------------------------------------------------------------------
def test_ce4_sw_version_boundary_and_loader_not_null(tmp_path: Path) -> None:
    boundary_days = [date(2014, 2, 20), date(2014, 2, 21), date(2021, 12, 10), date(2021, 12, 13)]
    assert [resolve_sw_version(d) for d in boundary_days] == ["sw_2008", "sw_2014", "sw_2014", "sw_2021"]

    ind_map = {
        "2014-02-20": {"601088.XSHG": {"sw_l1": {"industry_code": "801020", "industry_name": "采掘I"}, "zjw": {"industry_code": "B06", "industry_name": "煤炭开采"}}},
        "2014-02-21": {"601088.XSHG": {"sw_l1": {"industry_code": "801020", "industry_name": "采掘I"}, "sw_l2": {"industry_code": "801021", "industry_name": "煤炭开采II"}, "zjw": {"industry_code": "B06", "industry_name": "煤炭开采"}}},
        "2021-12-10": {"601088.XSHG": {"sw_l1": {"industry_code": "801020", "industry_name": "采掘I"}, "zjw": {"industry_code": "B06", "industry_name": "煤炭开采"}}},
        "2021-12-13": {"601088.XSHG": {"sw_l1": {"industry_code": "801950", "industry_name": "煤炭I"}, "sw_l2": {"industry_code": "801951", "industry_name": "煤炭开采II"}, "zjw": {"industry_code": "B06", "industry_name": "煤炭开采"}}},
    }
    api = _FakeJqApi(industry_by_day=ind_map)
    lifecycles = {"601088.XSHG": (date(2007, 10, 9), None)}
    df, calls, raw_rows = extract_industry_membership(api, trade_days=boundary_days, stock_lifecycles=lifecycles)
    assert calls == 4 and raw_rows == 4
    assert dict(zip(df["trade_date"], df["sw_version"], strict=True)) == {
        date(2014, 2, 20): "sw_2008",
        date(2014, 2, 21): "sw_2014",
        date(2021, 12, 10): "sw_2014",
        date(2021, 12, 13): "sw_2021",
    }
    assert df.loc[df["trade_date"] == date(2021, 12, 13), "sw_l1_code"].item() == "801950"

    # Missing/NULL sw_version is rejected fail-closed by loader.
    bad_df = df.copy()
    bad_df.loc[0, "sw_version"] = None
    bad_pq = tmp_path / "ind_bad.parquet"
    bad_df.to_parquet(bad_pq, index=False)
    with duckdb.connect(str(tmp_path / "ind.duckdb")) as conn:
        with pytest.raises(ValueError, match="NULL values in non-null column 'sw_version'"):
            load_chunks(conn, "equity_industry_membership_1d", [ChunkInput("bad_sw", bad_pq, compute_file_sha256(bad_pq))])


# ---------------------------------------------------------------------------
# Spec-First #5: End-to-end offline loop (orchestrator + verify + idempotent load_chunks x2)
# ---------------------------------------------------------------------------
def test_ce5_end_to_end_offline_orchestrator_verify_and_idempotent_load(tmp_path: Path) -> None:
    sec_df = pd.DataFrame(
        {
            "display_name": ["BankA", "DelistedB"],
            "name": ["BA", "DB"],
            "start_date": [date(2010, 1, 4), date(2015, 1, 5)],
            "end_date": [date(2200, 1, 1), date(2025, 1, 6)],
        },
        index=["000001.XSHE", "600000.XSHG"],
    )
    trade_days = [date(2025, 1, 2), date(2025, 1, 3), date(2025, 1, 6), date(2025, 1, 7)]
    st_matrix = pd.DataFrame(
        {"000001.XSHE": [False, False, False, True], "600000.XSHG": [True, True, True, False]},
        index=pd.Index(trade_days),
    )
    ind_by_day = {
        d.isoformat(): {
            "000001.XSHE": {"sw_l1": {"industry_code": "801780", "industry_name": "银行"}, "zjw": {"industry_code": "J66", "industry_name": "货币金融"}},
            "600000.XSHG": {"sw_l1": {"industry_code": "801780", "industry_name": "银行"}, "zjw": {"industry_code": "J66", "industry_name": "货币金融"}},
        }
        for d in trade_days
    }
    jq_api = _FakeJqApi(securities=sec_df, trade_days=trade_days, st_matrix=st_matrix, industry_by_day=ind_by_day)

    configs = build_tier1_window_configs(
        tmp_path / "work", start_date="2025-01-02", end_date="2025-01-07",
        calendar_start="2025-01-01", calendar_end="2025-01-07",
    )
    assert set(configs) == {"ref_security_master", "ref_trading_calendar", "equity_st_status_1d", "equity_industry_membership_1d"}
    for name, cfg in configs.items():
        assert cfg.expected_columns == tuple(c for c, _ in get_table_spec(name).columns)

    # In-memory RemoteTransport delegating run_extractor directly to run_remote_chunk.
    class _DirectTransport:
        def __init__(self, remote_dir: Path) -> None:
            self.remote_dir = remote_dir
            self.remote_dir.mkdir(parents=True, exist_ok=True)
        def list_remote(self) -> list[str]:
            return sorted(p.name for p in self.remote_dir.iterdir() if p.is_file())
        def upload_bytes(self, remote_name: str, data: bytes) -> None:
            (self.remote_dir / remote_name).write_bytes(data)
        def run_extractor(self, remote_extractor: str, remote_config: str, *, notebook_name: str | None = None) -> RemoteRunResult:
            run_remote_chunk(self.remote_dir / remote_config, jq_api=jq_api)
            return RemoteRunResult(ok=True, http_status=200)
        def download_file(self, remote_name: str, dest: Path) -> None:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(self.remote_dir / remote_name, dest)
        def delete_remote(self, remote_name: str) -> None:
            (self.remote_dir / remote_name).unlink()

    with duckdb.connect(str(tmp_path / "tier1_e2e.duckdb")) as conn:
        for dataset, cfg in configs.items():
            tr = _DirectTransport(tmp_path / f"remote_{dataset}")
            win_res = run_window(cfg, tr)
            assert win_res.ok is True and win_res.remote_residuals == [], (dataset, win_res)
            assert tr.list_remote() == []

            chunk = cfg.chunks[0]
            pq_path, res_path = cfg.local_paths_for(chunk.chunk_id)
            sidecar, nrows = verify_local_chunk(pq_path, res_path, chunk, default_expected_columns=cfg.expected_columns)
            assert sidecar["row_count"] == nrows and sidecar["quarantined_rows"] == 0
            chunk_in = ChunkInput(chunk.chunk_id, pq_path, sidecar["sha256"], expected_rows=nrows)

            r1 = load_chunks(conn, dataset, [chunk_in])
            assert (r1.inserted_rows, r1.loaded_chunks, r1.skipped_chunks) == (nrows, 1, 0)
            r2 = load_chunks(conn, dataset, [chunk_in])
            assert (r2.inserted_rows, r2.loaded_chunks, r2.skipped_chunks) == (0, 0, 1)

        # DelistedB delisted on 2025-01-06 -> must not have post-delisting row on 2025-01-07.
        st_rows = conn.execute("SELECT instrument_id, trade_date, is_st FROM main.equity_st_status_1d ORDER BY trade_date, instrument_id").fetchall()
        assert len(st_rows) == 7
        assert all(not (inst == "600000.XSHG" and td == date(2025, 1, 7)) for inst, td, _ in st_rows)


# ---------------------------------------------------------------------------
# Spec-First #6: Standalone remote execution in isolated PYTHONPATH (no repo root)
# ---------------------------------------------------------------------------
def test_ce6_standalone_remote_subprocess_isolated_pythonpath(tmp_path: Path) -> None:
    remote_dir = tmp_path / "jq_sandbox"
    remote_dir.mkdir()
    copied_script = remote_dir / "jq_gapfill_tier1.py"
    shutil.copy2(EXTRACTOR_PATH, copied_script)

    # Provide only a minimal stub jqdata module in the isolated sandbox (no alphakiln repo on sys.path).
    (remote_dir / "jqdata.py").write_text(
        "from datetime import date as _date\n"
        "import pandas as pd\n"
        "def get_all_securities(types, date=None):\n"
        "    return pd.DataFrame({'display_name': ['BankA'], 'name': ['BA'], "
        "'start_date': [_date(1991, 4, 3)], 'end_date': [_date(2200, 1, 1)]}, index=['000001.XSHE'])\n",
        encoding="utf-8",
    )
    chunk = ChunkSpec("full", {"dataset": "ref_security_master", "chunk_id": "full", "source": "jqdata", "data_version": "v1"})
    cfg_path = remote_dir / "ak_t1_master_full.config.json"
    cfg_path.write_bytes(chunk.canonical_config_bytes())

    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONPATH"] = str(remote_dir)
    proc = subprocess.run(
        [sys.executable, str(copied_script), "--config", str(cfg_path)],
        cwd=str(remote_dir), env=env, capture_output=True, text=True, check=False, timeout=30,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    payload = json.loads(proc.stdout.strip())
    assert payload["chunk_id"] == "full" and payload["row_count"] == 1 and payload["rows"] == 1
    assert payload["config_sha256"] == chunk.config_sha256()
    pq_path = remote_dir / "ak_t1_master_full.parquet"
    res_path = remote_dir / "ak_t1_master_full.result.json"
    assert pq_path.is_file() and res_path.is_file()
    assert pq.read_table(pq_path).num_rows == 1


# ---------------------------------------------------------------------------
# I1 Prefix invariance & WindowConfig multi-year/quarter planning
# ---------------------------------------------------------------------------
def test_i1_prefix_invariance_and_multi_year_window_planning(tmp_path: Path) -> None:
    configs = build_tier1_window_configs(
        tmp_path, start_date="2024-05-01", end_date="2026-02-15",
        calendar_start="2005-01-01", calendar_end="2026-12-31",
    )
    assert [c.chunk_id for c in configs["equity_st_status_1d"].chunks] == ["2024", "2025", "2026"]
    assert configs["equity_st_status_1d"].chunks[0].config["start_date"] == "2024-05-01"
    assert configs["equity_st_status_1d"].chunks[-1].config["end_date"] == "2026-02-15"
    assert [c.chunk_id for c in configs["equity_industry_membership_1d"].chunks] == [
        "2024Q2", "2024Q3", "2024Q4", "2025Q1", "2025Q2", "2025Q3", "2025Q4", "2026Q1",
    ]

    # I1: perturbing future days > T1 leaves <= T1 outputs byte-for-byte identical.
    days = [date(2025, 1, 2), date(2025, 1, 3), date(2025, 1, 6), date(2025, 1, 7)]
    t1 = date(2025, 1, 3)
    base_st = pd.DataFrame({"000001.XSHE": [False, True, False, False]}, index=pd.Index(days))
    shock_st = pd.DataFrame({"000001.XSHE": [False, True, True, True]}, index=pd.Index(days))
    df_trunc, _, _ = extract_st_status(_FakeJqApi(st_matrix=base_st), stocks=["000001.XSHE"], start_date=days[0], end_date=t1, trade_days=days[:2])
    df_shock, _, _ = extract_st_status(_FakeJqApi(st_matrix=shock_st), stocks=["000001.XSHE"], start_date=days[0], end_date=days[-1], trade_days=days)
    pd.testing.assert_frame_equal(df_trunc, df_shock.loc[df_shock["trade_date"] <= t1].reset_index(drop=True))


# ---------------------------------------------------------------------------
# Gate 1 R1 P1-1 / P1-2 (Leader Option B) / P1-3 regression tests (NERE-3660)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("dataset", ["equity_st_status_1d", "equity_industry_membership_1d"])
def test_bse_requests_use_source_code(tmp_path: Path, dataset: str) -> None:
    """Gate 1 R1 P1-1: preserve raw .BJSE source code for upstream API calls and canonicalize to .XBEJ in output."""
    raw_id, canonical_id = "920999.BJSE", "920999.XBEJ"
    day = date(2025, 1, 3)

    class Api:
        def get_all_securities(self, types: list[str], date: Any = None) -> pd.DataFrame:
            return pd.DataFrame({"start_date": ["2022-01-01"]}, index=[raw_id])

        def get_all_trade_days(self) -> list[date]:
            return [day]

        def get_extras(self, field: str, stocks: list[str], **kwargs: Any) -> pd.DataFrame:
            assert stocks == [raw_id]
            return pd.DataFrame({raw_id: [True]}, index=[day])

        def get_industry(self, stocks: list[str], *, date: str) -> dict[str, Any]:
            assert stocks == [raw_id]
            return {raw_id: {"sw_l1": {"industry_code": "101"}}}

    cfg = tmp_path / "one.config.json"
    cfg.write_text(json.dumps(dict(dataset=dataset, start_date=str(day), end_date=str(day))), encoding="utf-8")
    assert run_remote_chunk(cfg, jq_api=Api())["row_count"] == 1
    assert pq.read_table(tmp_path / "one.parquet")["instrument_id"].to_pylist() == [canonical_id]


@pytest.mark.parametrize("error_kind", ["runtime_error", "timeout_error", "jqdata_params_error"])
def test_st_bisects_specific_and_jqdata_api_errors(monkeypatch: pytest.MonkeyPatch, error_kind: str) -> None:
    """Gate 1 R1 P1-2 (Leader Option B): bisect on concrete stdlib & jqdata.exceptions subclasses; stop on 429."""
    import types

    class FakeParamsError(Exception):
        pass

    jq_pkg = types.ModuleType("jqdata")
    jq_exc_mod = types.ModuleType("jqdata.exceptions")
    jq_exc_mod.ParamsError = FakeParamsError  # type: ignore[attr-defined]
    jq_pkg.exceptions = jq_exc_mod  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "jqdata", jq_pkg)
    monkeypatch.setitem(sys.modules, "jqdata.exceptions", jq_exc_mod)

    exc_cls = {"runtime_error": RuntimeError, "timeout_error": TimeoutError, "jqdata_params_error": FakeParamsError}[error_kind]
    days = [date(2025, 1, 3), date(2025, 7, 3)]
    stock = "000001.XSHE"

    class Api:
        def get_extras(self, field: str, stocks: list[str], *, start_date: str, end_date: str, df: bool) -> pd.DataFrame:
            lo, hi = map(date.fromisoformat, (start_date, end_date))
            if (hi - lo).days > 200:
                raise exc_cls("upstream rejected the requested span")
            return pd.DataFrame(True, index=[d for d in days if lo <= d <= hi], columns=stocks)

    out, api_calls, _ = extract_st_status(
        Api(), stocks=[stock], start_date="2025-01-01", end_date="2025-12-31", trade_days=days,
    )
    assert list(zip(out.trade_date, out.is_st, strict=True)) == [(d, True) for d in days]
    assert api_calls == 3

    # Rate-limit message on jqdata.exceptions subclass still aborts immediately without bisecting.
    rl_calls = 0

    class RateLimitApi:
        def get_extras(self, field: str, stocks: list[str], *, start_date: str, end_date: str, df: bool) -> pd.DataFrame:
            nonlocal rl_calls
            rl_calls += 1
            raise FakeParamsError("HTTP 429 rate limit exceeded")

    with pytest.raises(FakeParamsError, match="429"):
        extract_st_status(RateLimitApi(), stocks=[stock], start_date="2025-01-01", end_date="2025-12-31", trade_days=days)
    assert rl_calls == 1


def test_st_never_retries_below_one_month() -> None:
    """Gate 1 R1 P1-3: validate candidate child spans before bisecting so no < 1 month request is ever issued."""
    spans: list[int] = []

    class Api:
        def get_extras(self, field: str, stocks: list[str], *, start_date: str, end_date: str, df: bool) -> pd.DataFrame:
            lo, hi = map(date.fromisoformat, (start_date, end_date))
            spans.append((hi - lo).days + 1)
            raise ValueError("upstream rejected the requested span")

    with pytest.raises(ValueError, match="upstream rejected"):
        extract_st_status(
            Api(), stocks=["000001.XSHE"], start_date="2025-01-01", end_date="2025-02-14",
            trade_days=[date(2025, 1, 3), date(2025, 2, 7)],
        )
    assert spans == [45]
