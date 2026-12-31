"""Spec-First, boundary, and I1 invariant tests for 56-factor JQ gapfill extractor (NERE-3664)."""
from __future__ import annotations

import ast
import builtins
from datetime import date, timedelta
import json
from pathlib import Path
import re
import shutil
import sys
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from _jq_gapfill_isolation import run_isolated_extractor
from data_pipeline.extractors import jq_gapfill_factors as fac_mod
from data_pipeline.extractors.jq_gapfill_factors import (
    DEFAULT_STOCK_BATCH_SIZE,
    FACTOR_DATA_ALL_COLUMNS,
    FACTOR_DATA_DATASET,
    FACTOR_DATA_TABLE_SPEC,
    HARD_MAX_CELLS,
    JQ_FACTOR_COLUMNS_56,
    PRODUCTION_MAX_CELLS,
    FactorAxisIntegrityError,
    fetch_factor_values_guarded,
    plan_factor_data_chunks,
    register_factor_data_spec,
    run_remote_extraction,
)
from data_pipeline.extractors.jq_window_orchestrator import ChunkSpec, verify_local_chunk
from data_pipeline.loaders import cn_equity_gapfill_specs as specs_mod
from data_pipeline.loaders.cn_equity_gapfill_loader import ChunkInput, compute_file_sha256, load_chunks
from data_pipeline.loaders.cn_equity_gapfill_specs import TIER1_TABLE_SPECS, get_table_spec

ROOT = Path(__file__).resolve().parents[1]
CONTRACT_DOC = ROOT / "docs" / "CN_EQUITY_20Y_GAPFILL_CONTRACT.md"


@pytest.fixture(autouse=True)
def _isolated_spec_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep global spec registry isolated across tests."""
    monkeypatch.setattr(specs_mod, "_REGISTRY", {spec.dataset: spec for spec in TIER1_TABLE_SPECS})


def _make_trade_days(start: date, count: int) -> list[date]:
    days: list[date] = []
    cur = start
    while len(days) < count:
        if cur.weekday() < 5:
            days.append(cur)
        cur += timedelta(days=1)
    return days


def _make_stocks(n: int) -> list[str]:
    return [f"{i:06d}.{'XSHE' if i % 2 else 'XSHG'}" for i in range(1, n + 1)]


def _build_synthetic_panel(
    stocks: list[str],
    days: list[date],
    *,
    warmup_nan_factors: tuple[str, ...] = ("roic_ttm", "margin_stability"),
    object_none_factors: tuple[str, ...] = (),
    seed: int = 42,
) -> dict[str, pd.DataFrame]:
    """Build deterministic 56-factor panel matching JoinQuant get_factor_values shape."""
    rng = np.random.default_rng(seed)
    idx = pd.to_datetime(days)
    panel: dict[str, pd.DataFrame] = {}
    for f_idx, fname in enumerate(JQ_FACTOR_COLUMNS_56):
        if fname in object_none_factors:
            panel[fname] = pd.DataFrame(
                [[None for _ in stocks] for _ in days], index=idx, columns=stocks, dtype=object
            )
            continue
        if fname in warmup_nan_factors:
            arr = np.full((len(days), len(stocks)), np.nan, dtype=np.float64)
        else:
            arr = rng.normal(loc=float(f_idx) * 0.1, scale=1.0, size=(len(days), len(stocks))).astype(np.float64)
            if len(days) >= 2 and len(stocks) >= 3:
                arr[(f_idx % len(days)), (f_idx % len(stocks))] = np.nan
        panel[fname] = pd.DataFrame(arr, index=idx, columns=stocks)
    return panel


def _panel_to_reference_df(
    panel: dict[str, pd.DataFrame],
    stocks: list[str],
    days: list[date],
    *,
    source: str = fac_mod.DEFAULT_SOURCE,
    data_version: str = fac_mod.DEFAULT_DATA_VERSION,
) -> pd.DataFrame:
    sorted_days = sorted(days)
    sorted_stocks = sorted(stocks)
    data: dict[str, Any] = {
        "instrument_id": np.tile(np.asarray(sorted_stocks, dtype=object), len(sorted_days)),
        "trade_date": np.repeat(np.asarray(sorted_days, dtype=object), len(sorted_stocks)),
    }
    for fname in JQ_FACTOR_COLUMNS_56:
        df = panel[fname].copy()
        df.index = [ts.date() for ts in df.index]
        sub = df.loc[sorted_days, sorted_stocks]
        if any(not pd.api.types.is_numeric_dtype(dt) for dt in sub.dtypes):
            sub = sub.apply(pd.to_numeric, errors="raise")
        data[fname] = sub.to_numpy(dtype=np.float64, na_value=np.nan).reshape(-1)
    data["source"] = source
    data["data_version"] = data_version
    return pd.DataFrame(data, columns=list(FACTOR_DATA_ALL_COLUMNS))


def _slice_panel(
    panel: dict[str, pd.DataFrame], securities: list[str], factors: list[str], start_date: str, end_date: str
) -> dict[str, pd.DataFrame]:
    s_ts, e_ts = pd.Timestamp(start_date), pd.Timestamp(end_date)
    return {
        fname: panel[fname].loc[(panel[fname].index >= s_ts) & (panel[fname].index <= e_ts), securities].copy()
        for fname in factors
    }


def _parse_contract_56_factors() -> list[str]:
    """Extract the 56 factor column names directly from Section 5.1 of the frozen contract doc."""
    text = CONTRACT_DOC.read_text(encoding="utf-8")
    m = re.search(r"### 5\.1 .*?\n(.*?)\n### 5\.2 ", text, flags=re.S)
    assert m is not None, "Section 5.1 not found in contract doc"
    indexed: dict[int, str] = {}
    row_re = re.compile(r"^\|\s*(\d+)\s*\|\s*`([^`]+)`\s*\|[^|]*\|[^|]*\|[^|]*\|\s*(\d+)\s*\|\s*`([^`]+)`\s*\|")
    for line in m.group(1).splitlines():
        rm = row_re.match(line.strip())
        if rm:
            indexed[int(rm.group(1))] = rm.group(2)
            indexed[int(rm.group(3))] = rm.group(4)
    return [indexed[i] for i in sorted(indexed)]


# ---------------------------------------------------------------------------
# Spec-First #1: Exact 56-column freeze + DatasetTableSpec registration
# ---------------------------------------------------------------------------
def test_ce1_exact_56_columns_and_table_spec_registration() -> None:
    contract_cols = _parse_contract_56_factors()
    assert len(contract_cols) == 56
    assert len(JQ_FACTOR_COLUMNS_56) == 56
    assert len(set(JQ_FACTOR_COLUMNS_56)) == 56
    assert list(JQ_FACTOR_COLUMNS_56) == contract_cols

    # Verify excluded style_factor_exposure and 44 legacy derived/alias columns are absent.
    excluded_style = {"size", "beta", "momentum", "residual_volatility", "non_linear_size", "book_to_price", "liquidity", "growth", "leverage"}
    excluded_legacy_44 = {
        "val_market_cap", "val_pb_ratio", "val_pcf_ratio", "val_pe_ratio", "val_ps_ratio", "val_turnover_ratio",
        "balance_total_assets", "balance_total_current_assets", "balance_total_current_liability", "balance_total_liability",
        "cashflow_net_invest_cash_flow", "cashflow_net_operate_cash_flow", "cashflow_cash_equivalent_increase",
        "income_net_profit", "income_np_parent_company_owners", "income_operating_profit", "income_operating_revenue",
        "income_total_profit", "income_net_profit_margin", "indicator_gross_profit_margin", "indicator_roa", "indicator_roe",
        "valuation_total_assets", "valuation_roe", "valuation_cash_equivalent_increase",
        "is_st", "is_new_stock", "code", "val_code.1", "valuation_code.1", "fin_code.1",
    }
    assert set(JQ_FACTOR_COLUMNS_56).isdisjoint(excluded_style)
    assert set(JQ_FACTOR_COLUMNS_56).isdisjoint(excluded_legacy_44)

    assert FACTOR_DATA_TABLE_SPEC is not None
    assert FACTOR_DATA_TABLE_SPEC.dataset == FACTOR_DATA_DATASET == "alt.equity_jq_factor_data_1d"
    assert FACTOR_DATA_TABLE_SPEC.qualified_name == "alt.equity_jq_factor_data_1d"
    assert FACTOR_DATA_TABLE_SPEC.primary_key == ("instrument_id", "trade_date")
    assert FACTOR_DATA_TABLE_SPEC.sort_keys == ("trade_date", "instrument_id")
    assert FACTOR_DATA_TABLE_SPEC.effective_not_null_columns == ("instrument_id", "trade_date", "source", "data_version")
    assert tuple(c for c, _ in FACTOR_DATA_TABLE_SPEC.columns) == FACTOR_DATA_ALL_COLUMNS
    assert all(dtype == "DOUBLE" for col, dtype in FACTOR_DATA_TABLE_SPEC.columns if col in set(JQ_FACTOR_COLUMNS_56))

    # Idempotent registration via register_factor_data_spec() without mutating core specs module.
    spec1 = register_factor_data_spec()
    spec2 = register_factor_data_spec()
    assert spec1 == spec2 == FACTOR_DATA_TABLE_SPEC
    assert get_table_spec("alt.equity_jq_factor_data_1d") == FACTOR_DATA_TABLE_SPEC

    # Reject missing or extra factor columns fail-closed.
    with pytest.raises(ValueError, match="JQ_FACTOR_COLUMNS_56"):
        plan_factor_data_chunks([date(2025, 1, 2)], ["000001.XSHE"], factors=JQ_FACTOR_COLUMNS_56[:-1])
    with pytest.raises(ValueError, match="JQ_FACTOR_COLUMNS_56"):
        plan_factor_data_chunks([date(2025, 1, 2)], ["000001.XSHE"], factors=(*JQ_FACTOR_COLUMNS_56[:-1], "val_pe_ratio"))


# ---------------------------------------------------------------------------
# Spec-First #2: Hard 200,000-cell ceiling pre-split & recursive bisection
# ---------------------------------------------------------------------------
def test_ce2_hard_200k_cell_presplit_and_recursive_bisection() -> None:
    # 23 trade days in Jan 2025-style synthetic month x 300 stocks x 56 factors = 386,400 cells (> 200,000).
    days = _make_trade_days(date(2025, 1, 2), 23)
    # Keep all 23 days inside one calendar month to verify 1-month chunking math.
    jan_days = [date(2025, 1, d) for d in range(1, 24)]
    stocks = _make_stocks(300)
    panel = _build_synthetic_panel(stocks, jan_days)
    expected_df = _panel_to_reference_df(panel, stocks, jan_days)

    # Planner check: default 150 stocks/chunk and forced oversize stock_batch_size=300 both stay <= 200,000 cells.
    planned_default = plan_factor_data_chunks(jan_days, {"2025-01": stocks})
    assert len(planned_default) == 2
    for chunk in planned_default:
        assert isinstance(chunk, ChunkSpec)
        assert len(chunk.config["stocks"]) == 150
        assert len(chunk.config["stocks"]) * len(chunk.config["trade_days"]) * len(chunk.config["factors"]) == 193_200 <= HARD_MAX_CELLS

    planned_clamped = plan_factor_data_chunks(jan_days, {"2025-01": stocks}, stock_batch_size=300)
    assert len(planned_clamped) == 2
    assert sum(len(c.config["stocks"]) for c in planned_clamped) == 300
    assert all(len(c.config["stocks"]) * len(c.config["trade_days"]) * 56 <= HARD_MAX_CELLS for c in planned_clamped)

    with pytest.raises(ValueError, match="max_cells"):
        plan_factor_data_chunks(jan_days, stocks, max_cells=HARD_MAX_CELLS + 1)

    # Direct guarded fetch on 300 x 23 x 56 = 386,400 cells where mock rejects > 100 stocks with oversize error.
    call_cells: list[tuple[int, int, int]] = []

    def _oversize_over_100(securities: list[str], factors: list[str], start_date: str, end_date: str) -> dict[str, pd.DataFrame]:
        s_d, e_d = date.fromisoformat(start_date), date.fromisoformat(end_date)
        n_days = sum(1 for d in jan_days if s_d <= d <= e_d)
        cells = len(securities) * n_days * len(factors)
        call_cells.append((len(securities), n_days, cells))
        assert cells <= HARD_MAX_CELLS, f"Issued illegal >200k-cell call: {cells}"
        if len(securities) > 100:
            raise RuntimeError("请求的数据量过大")
        sliced = _slice_panel(panel, securities, factors, start_date, end_date)
        # Shuffle columns on one factor to confirm order-invariant alignment.
        sliced["ACCA"] = sliced["ACCA"][list(reversed(securities))]
        return sliced

    res = fetch_factor_values_guarded(_oversize_over_100, stocks, jan_days)
    assert all(cells <= HARD_MAX_CELLS for _, _, cells in call_cells)
    assert res.max_cells_observed <= HARD_MAX_CELLS
    assert res.bisections >= 2
    assert res.api_raw_rows == len(stocks) * len(jan_days)
    pd.testing.assert_frame_equal(res.dataframe, expected_df, check_exact=False, rtol=1e-12, atol=1e-12)
    pd.testing.assert_frame_equal(res.dataframe.isna(), expected_df.isna())

    # Also verify date bisection fallback when stock count <= min_stock_batch (50) and timeout occurs on > 6 days.
    small_stocks = stocks[:40]
    small_days = days[:10]
    small_panel = _build_synthetic_panel(small_stocks, small_days, seed=7)
    small_expected = _panel_to_reference_df(small_panel, small_stocks, small_days)

    def _timeout_over_6_days(securities: list[str], factors: list[str], start_date: str, end_date: str) -> dict[str, pd.DataFrame]:
        s_d, e_d = date.fromisoformat(start_date), date.fromisoformat(end_date)
        n_days = sum(1 for d in small_days if s_d <= d <= e_d)
        if n_days > 6:
            raise TimeoutError("upstream read timed out")
        return _slice_panel(small_panel, securities, factors, start_date, end_date)

    res_days = fetch_factor_values_guarded(_timeout_over_6_days, small_stocks, small_days)
    assert res_days.bisections == 1
    assert res_days.api_calls == 3
    pd.testing.assert_frame_equal(res_days.dataframe, small_expected, check_exact=False, rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# Spec-First #3: Missing factor key / axis mismatch at min granularity -> Fail-Closed
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "defect_kind",
    [
        "missing_factor_key",
        "extra_factor_key",
        "extra_unknown_stock",
        "missing_stock",
        "duplicate_stock_col",
        "missing_date",
        "extra_date",
        "bool_dtype",
        "oversize_at_min_granularity",
    ],
)
def test_ce3_min_granularity_axis_or_oversize_fail_closed_no_parquet(tmp_path: Path, defect_kind: str) -> None:
    stocks = _make_stocks(50)  # Exactly MIN_STOCK_BATCH_SIZE (50)
    days = [date(2025, 2, 5)]  # Exactly MIN_TRADE_DAYS (1)
    panel = _build_synthetic_panel(stocks, days, seed=99)
    cfg_path = tmp_path / "ak_fac_bad.config.json"
    cfg_path.write_text(
        json.dumps({"chunk_id": "bad", "stocks": stocks, "trade_days": ["2025-02-05"], "factors": list(JQ_FACTOR_COLUMNS_56)}),
        encoding="utf-8",
    )
    calls = 0

    def _broken_fetch(securities: list[str], factors: list[str], start_date: str, end_date: str) -> dict[str, pd.DataFrame]:
        nonlocal calls
        calls += 1
        if defect_kind == "oversize_at_min_granularity":
            raise RuntimeError("请求的数据量过大")
        out = _slice_panel(panel, securities, factors, start_date, end_date)
        if defect_kind == "missing_factor_key":
            out.pop("roic_ttm")
        elif defect_kind == "extra_factor_key":
            out["size"] = out["ACCA"].copy()
        elif defect_kind == "extra_unknown_stock":
            out["ACCA"]["999999.XSHG"] = 1.0
        elif defect_kind == "missing_stock":
            out["ACCA"] = out["ACCA"].drop(columns=[securities[0]])
        elif defect_kind == "duplicate_stock_col":
            df = out["ACCA"]
            out["ACCA"] = pd.concat([df, df.iloc[:, :1]], axis=1)
        elif defect_kind == "missing_date":
            out["ACCA"] = out["ACCA"].iloc[:0]
        elif defect_kind == "extra_date":
            extra = out["ACCA"].copy()
            extra.index = pd.to_datetime([date(2025, 2, 6)])
            out["ACCA"] = pd.concat([out["ACCA"], extra])
        elif defect_kind == "bool_dtype":
            out["ACCA"] = out["ACCA"].notna()
        return out

    expected_exc = RuntimeError if defect_kind == "oversize_at_min_granularity" else FactorAxisIntegrityError
    with pytest.raises(expected_exc):
        run_remote_extraction(cfg_path, get_factor_values_fn=_broken_fetch)

    assert calls == 1, f"{defect_kind}: must fail immediately at <=50x1 minimum granularity"
    assert not (tmp_path / "ak_fac_bad.parquet").exists()
    assert not (tmp_path / "ak_fac_bad.result.json").exists()
    assert list(tmp_path.glob("*.tmp*")) == []


# ---------------------------------------------------------------------------
# Spec-First #4: Rate limit / 429 pass-through (zero bisection, api_calls == 1)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("err_msg", ["429 Too Many Requests", "rate limit exceeded", "quota exhausted", "触发调用频率限流"])
def test_ce4_rate_limit_passthrough_without_bisection(tmp_path: Path, err_msg: str) -> None:
    stocks = _make_stocks(120)  # Above MIN_STOCK_BATCH_SIZE so buggy code would try to bisect
    days = _make_trade_days(date(2025, 3, 3), 5)
    calls = 0

    def _rate_limited(securities: list[str], factors: list[str], start_date: str, end_date: str) -> dict[str, pd.DataFrame]:
        nonlocal calls
        calls += 1
        raise RuntimeError(err_msg)

    with pytest.raises(RuntimeError, match=re.escape(err_msg)):
        fetch_factor_values_guarded(_rate_limited, stocks, days)
    assert calls == 1

    # Also verify non-bisectable errors do not trigger bisection.
    calls = 0
    def _bad_param(**_kw: Any) -> dict[str, pd.DataFrame]:
        nonlocal calls
        calls += 1
        raise ValueError("unknown authentication failure")

    with pytest.raises(ValueError, match="unknown authentication failure"):
        fetch_factor_values_guarded(_bad_param, stocks, days)
    assert calls == 1


# ---------------------------------------------------------------------------
# Spec-First #5: Warmup NaN preserved as SQL NULL + alt schema idempotent load
# ---------------------------------------------------------------------------
def test_ce5_warmup_nan_preserved_as_null_and_alt_load_idempotent(tmp_path: Path) -> None:
    stocks = ["600000.XSHG", "000001.XSHE", "000002.XSHE"]
    days = [date(2007, 6, 4), date(2007, 6, 5)]
    # Test both float64 all-NaN (roic_ttm) and object all-None (margin_stability).
    panel = _build_synthetic_panel(
        stocks, days, warmup_nan_factors=("roic_ttm",), object_none_factors=("margin_stability",), seed=123
    )
    chunk = plan_factor_data_chunks(days, {"2007-06": stocks})[0]
    cfg_path = tmp_path / f"ak_fac_{chunk.chunk_id}.config.json"
    cfg_path.write_bytes(chunk.canonical_config_bytes())

    sidecar = run_remote_extraction(
        cfg_path, get_factor_values_fn=lambda securities, factors, start_date, end_date: _slice_panel(panel, securities, factors, start_date, end_date)
    )
    pq_path = tmp_path / f"ak_fac_{chunk.chunk_id}.parquet"
    res_path = tmp_path / f"ak_fac_{chunk.chunk_id}.result.json"
    verify_local_chunk(pq_path, res_path, chunk, default_expected_columns=FACTOR_DATA_ALL_COLUMNS)
    assert sidecar["rows"] == len(stocks) * len(days)

    register_factor_data_spec()
    chunk_in = ChunkInput(chunk.chunk_id, pq_path, compute_file_sha256(pq_path), expected_rows=sidecar["rows"])

    with duckdb.connect(str(tmp_path / "gapfill_alt.duckdb")) as conn:
        r1 = load_chunks(conn, FACTOR_DATA_DATASET, [chunk_in])
        assert (r1.inserted_rows, r1.loaded_chunks, r1.skipped_chunks, r1.total_rows) == (6, 1, 0, 6)

        r2 = load_chunks(conn, FACTOR_DATA_DATASET, [chunk_in])
        assert (r2.inserted_rows, r2.loaded_chunks, r2.skipped_chunks, r2.total_rows) == (0, 0, 1, 6)

        # Warmup columns MUST remain SQL NULL (never filled with 0.0).
        null_stats = conn.execute(
            "SELECT count(*), count(roic_ttm), count(margin_stability), "
            "sum(CASE WHEN roic_ttm = 0 THEN 1 ELSE 0 END), sum(CASE WHEN margin_stability = 0 THEN 1 ELSE 0 END) "
            "FROM alt.equity_jq_factor_data_1d"
        ).fetchone()
        assert null_stats == (6, 0, 0, 0, 0)

        # Physical sort order matches Zone-Map key (trade_date, instrument_id).
        keys = conn.execute("SELECT trade_date, instrument_id FROM alt.equity_jq_factor_data_1d").fetchall()
        assert keys == sorted(keys)
        assert conn.execute("SELECT dataset, chunk_id, row_count FROM meta.imported_chunks").fetchall() == [
            (FACTOR_DATA_DATASET, chunk.chunk_id, 6)
        ]


# ---------------------------------------------------------------------------
# Spec-First #6: Standalone remote execution under isolated PYTHONPATH
# ---------------------------------------------------------------------------
def test_ce6_standalone_isolated_pythonpath_execution(tmp_path: Path) -> None:
    isolated_dir = tmp_path / "isolated_remote"
    isolated_dir.mkdir()
    standalone_script = isolated_dir / "jq_gapfill_factors.py"
    shutil.copy2(ROOT / "data_pipeline" / "extractors" / "jq_gapfill_factors.py", standalone_script)

    # Stub jqfactor in the isolated directory (explicitly assert repo is NOT on sys.path).
    (isolated_dir / "jqfactor.py").write_text(
        "import importlib.util\n"
        "import numpy as np\n"
        "import pandas as pd\n"
        "assert importlib.util.find_spec('data_pipeline') is None, 'repo must not be importable'\n"
        "def get_factor_values(securities, factors, start_date=None, end_date=None):\n"
        "    idx = pd.date_range(start_date, end_date, freq='B')\n"
        "    out = {}\n"
        "    for i, f in enumerate(factors):\n"
        "        vals = np.full((len(idx), len(securities)), np.nan if f in ('roic_ttm', 'margin_stability') else float(i + 1), dtype=np.float64)\n"
        "        out[f] = pd.DataFrame(vals, index=idx, columns=securities)\n"
        "    return out\n",
        encoding="utf-8",
    )

    days = _make_trade_days(date(2025, 4, 1), 3)
    stocks = _make_stocks(4)
    chunk = plan_factor_data_chunks(days, {"2025-04": stocks})[0]
    cfg_path = isolated_dir / f"ak_fac_{chunk.chunk_id}.config.json"
    cfg_path.write_bytes(chunk.canonical_config_bytes())

    proc = run_isolated_extractor(
        standalone_script,
        ["--config", str(cfg_path)],
        cwd=isolated_dir,
        repo_root=ROOT,
        extra_sys_paths=[isolated_dir],
    )
    assert proc.returncode == 0, f"Standalone execution failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}"
    parsed = json.loads(proc.stdout.strip())
    assert parsed["chunk_id"] == chunk.chunk_id
    assert parsed["rows"] == len(stocks) * len(days)

    pq_path = isolated_dir / f"ak_fac_{chunk.chunk_id}.parquet"
    res_path = isolated_dir / f"ak_fac_{chunk.chunk_id}.result.json"
    sidecar, n_rows = verify_local_chunk(pq_path, res_path, chunk, default_expected_columns=FACTOR_DATA_ALL_COLUMNS)
    assert n_rows == len(stocks) * len(days)
    assert sidecar["dataset"] == FACTOR_DATA_DATASET


def test_ce6_isolation_blocker_blocks_repo_packages_and_editable_finders(tmp_path: Path) -> None:
    """NERE-3749: isolation meta_path proxy blocks each required repo package even when resolvable on sys.path."""
    expected = ("data_pipeline", "utils", "slots", "alphakiln")
    fake_site = tmp_path / "fake_site"
    fake_site.mkdir()
    for name in expected:
        (fake_site / f"{name}.py").touch()
    probe = tmp_path / "probe_isolation.py"
    probe.write_text(
        "import importlib, importlib.util, json\n"
        "import pandas, pyarrow\n"
        "results = {}\n"
        f"for pkg in {expected!r}:\n"
        "    spec_none = importlib.util.find_spec(pkg) is None\n"
        "    try:\n"
        "        importlib.import_module(pkg)\n"
        "        err_type = None\n"
        "    except ModuleNotFoundError as exc:\n"
        "        err_type = type(exc).__name__\n"
        "    results[pkg] = {'find_spec_is_none': spec_none, 'import_error': err_type}\n"
        "try:\n"
        "    import data_pipeline.extractors\n"
        "    sub_err = None\n"
        "except ModuleNotFoundError as exc:\n"
        "    sub_err = type(exc).__name__\n"
        "print(json.dumps({'pkgs': results, 'sub_err': sub_err, 'has_pandas': hasattr(pandas, 'DataFrame'), 'has_pyarrow': hasattr(pyarrow, 'Table')}))\n",
        encoding="utf-8",
    )
    proc = run_isolated_extractor(
        probe,
        [],
        cwd=tmp_path,
        repo_root=ROOT,
        extra_sys_paths=[fake_site, tmp_path],
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    payload = json.loads(proc.stdout.strip())
    for pkg in expected:
        assert payload["pkgs"][pkg] == {"find_spec_is_none": True, "import_error": "ModuleNotFoundError"}
    assert payload["sub_err"] == "ModuleNotFoundError"
    assert payload["has_pandas"] is True and payload["has_pyarrow"] is True


# ---------------------------------------------------------------------------
# I1 Prefix Invariance across truncation and future-period perturbation
# ---------------------------------------------------------------------------
def test_i1_prefix_invariance_across_truncation_and_future_perturbation() -> None:
    stocks = _make_stocks(60)
    days = _make_trade_days(date(2025, 5, 1), 10)
    cutoff = days[4]
    panel_base = _build_synthetic_panel(stocks, days, seed=2025)
    panel_perturbed = {k: v.copy() for k, v in panel_base.items()}
    future_mask = panel_base["ACCA"].index > pd.Timestamp(cutoff)
    for fname in JQ_FACTOR_COLUMNS_56:
        if fname not in ("roic_ttm", "margin_stability"):
            panel_perturbed[fname].loc[future_mask] = 1e6

    res_trunc = fetch_factor_values_guarded(
        lambda securities, factors, start_date, end_date: _slice_panel(panel_base, securities, factors, start_date, end_date),
        stocks, days[:5], max_cells=10_000,
    )
    res_full_perturbed = fetch_factor_values_guarded(
        lambda securities, factors, start_date, end_date: _slice_panel(panel_perturbed, securities, factors, start_date, end_date),
        stocks, days, max_cells=10_000,
    )
    prefix_from_perturbed = res_full_perturbed.dataframe.loc[
        res_full_perturbed.dataframe["trade_date"] <= cutoff
    ].reset_index(drop=True)
    pd.testing.assert_frame_equal(res_trunc.dataframe, prefix_from_perturbed, check_exact=False, rtol=1e-12, atol=1e-12)
    pd.testing.assert_frame_equal(res_trunc.dataframe.isna(), prefix_from_perturbed.isna())


def test_axis_mismatch_recovers_above_min_granularity_and_empty_config_fails_closed(tmp_path: Path) -> None:
    stocks = _make_stocks(80)
    days = _make_trade_days(date(2025, 6, 2), 2)
    panel = _build_synthetic_panel(stocks, days, seed=11)
    expected = _panel_to_reference_df(panel, stocks, days)

    def _corrupt_above_50(securities: list[str], factors: list[str], start_date: str, end_date: str) -> dict[str, pd.DataFrame]:
        out = _slice_panel(panel, securities, factors, start_date, end_date)
        if len(securities) > 50:
            out.pop("ACCA")
        return out

    res = fetch_factor_values_guarded(_corrupt_above_50, stocks, days)
    assert res.bisections == 1
    assert res.api_calls == 3
    # Gate 1 R2 P1-1: max_cells_observed reflects requested inclusive cells (80 * 2 * 56 = 8960), not truncated response keys.
    assert res.max_cells_observed == 8960
    pd.testing.assert_frame_equal(res.dataframe, expected, check_exact=False, rtol=1e-12, atol=1e-12)

    ok_cfg = tmp_path / "ak_fac_r2p1.config.json"
    ok_cfg.write_text(json.dumps({"chunk_id": "r2p1", "stocks": stocks, "trade_days": [d.isoformat() for d in days]}), encoding="utf-8")
    sidecar = run_remote_extraction(ok_cfg, get_factor_values_fn=_corrupt_above_50)
    assert sidecar["max_cells_observed"] == 8960
    assert json.loads((tmp_path / "ak_fac_r2p1.result.json").read_text(encoding="utf-8"))["max_cells_observed"] == 8960

    # Explicit empty stocks list in config must fail closed rather than silently falling back.
    bad_cfg = tmp_path / "empty_stocks.config.json"
    bad_cfg.write_text(json.dumps({"chunk_id": "empty", "start_date": "2025-06-02", "end_date": "2025-06-03", "stocks": [], "trade_days": ["2025-06-02"]}), encoding="utf-8")
    with pytest.raises(ValueError, match="stocks"):
        run_remote_extraction(bad_cfg, get_factor_values_fn=_corrupt_above_50, active_stocks_fn=lambda _s, _e: stocks)
    with pytest.raises(TypeError, match="str/bytes"):
        plan_factor_data_chunks([date(2025, 6, 2)], "000001.XSHE")
    with pytest.raises(ValueError, match="empty"):
        fac_mod.write_factor_chunk_artifacts(
            pd.DataFrame(columns=list(FACTOR_DATA_ALL_COLUMNS)),
            tmp_path / "empty.parquet",
            tmp_path / "empty.result.json",
            chunk_id="empty",
            config_sha256="0" * 64,
            api_calls=1,
            api_raw_rows=0,
        )


# ---------------------------------------------------------------------------
# Gate 1 R1 P0/P1 regressions (incorporated from Reviewer minimal samples)
# ---------------------------------------------------------------------------
def test_r1_p0_1_inclusive_api_range_never_exceeds_cell_limit() -> None:
    """Gate 1 R1 P0-1 / NERE-3728 CE-4: inclusive [start_date, end_date] span respects frozen production window."""
    actual_days = pd.bdate_range("2025-03-03", "2025-03-31")
    stocks = _make_stocks(171)
    calls: list[int] = []
    stock_counts: list[int] = []

    def fetch(securities: list[str], factors: list[str], start_date: str, end_date: str) -> dict[str, pd.DataFrame]:
        days = actual_days[(actual_days >= start_date) & (actual_days <= end_date)]
        cells = len(days) * len(securities) * len(factors)
        calls.append(cells)
        stock_counts.append(len(securities))
        if cells > HARD_MAX_CELLS:
            raise RuntimeError("请求的数据量过大")
        return dict.fromkeys(factors, pd.DataFrame(1.0, index=days, columns=securities))

    result = fetch_factor_values_guarded(fetch, stocks, list(actual_days[[0, -1]].date))
    assert max(calls) <= PRODUCTION_MAX_CELLS <= HARD_MAX_CELLS
    assert max(stock_counts) <= DEFAULT_STOCK_BATCH_SIZE
    assert result.max_cells_observed == max(calls)
    assert len(result.dataframe) == 342

    # Planner also respects inclusive trading-day span across sparse dates.
    planned = plan_factor_data_chunks(list(actual_days[[0, -1]].date), {"2025-03": stocks}, stock_batch_size=171)
    assert len(planned) == 2
    assert all(len(c.config["stocks"]) * len(actual_days) * 56 <= PRODUCTION_MAX_CELLS for c in planned)


def test_r1_p0_2_remote_universe_does_not_emit_pre_listing_or_post_delist_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Gate 1 R1 P0-2: auto universe preserves I1 prefix invariance by excluding pre-listing/post-delist rows."""
    from types import SimpleNamespace
    import pyarrow.parquet as pq

    a, b, c = _make_stocks(3)
    universe = pd.DataFrame(
        {"start_date": ["2025-03-01", "2025-03-04", "2025-03-01"], "end_date": ["2200-01-01", "2200-01-01", "2025-03-03"]},
        index=[a, b, c],
    )
    monkeypatch.setitem(sys.modules, "jqdata", SimpleNamespace(get_all_securities=lambda **_: universe))
    days = pd.bdate_range("2025-03-03", "2025-03-04")
    panel = _build_synthetic_panel([a, b, c], list(days.date), warmup_nan_factors=("roic_ttm",))
    for frame in panel.values():
        frame.loc[days[0], b] = np.nan
        frame.loc[days[1], c] = np.nan

    for n, end in enumerate(days, 1):
        cfg = tmp_path / f"chunk{n}.config.json"
        cfg.write_text(
            json.dumps({"start_date": "2025-03-03", "end_date": str(end.date()), "trade_days": [str(d.date()) for d in days[:n]]}),
            encoding="utf-8",
        )
        run_remote_extraction(cfg, get_factor_values_fn=lambda **kw: _slice_panel(panel, **kw))
        result = pq.read_table(tmp_path / f"chunk{n}.parquet").to_pandas()
        assert result.loc[result.trade_date == days[0].date(), "instrument_id"].tolist() == [a, c]
        if n == 2:
            assert result.loc[result.trade_date == days[1].date(), "instrument_id"].tolist() == [a, b]
            # Valid warmup NaN during listed period is preserved.
            assert result.loc[result.trade_date == days[1].date(), "roic_ttm"].isna().all()


@pytest.mark.parametrize("existing_kind", ["parquet_only", "result_only", "both", "dangling_symlink"])
def test_r1_p0_3_existing_targets_fail_closed_and_clean_write_stays_within_4_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, existing_kind: str
) -> None:
    """Gate 1 R1 P0-3 / R3 Leader ruling: fail-closed FileExistsError on pre-existing targets; clean write <= 4 files."""
    task_prefix = "ak_fac_"
    stocks = _make_stocks(3)
    days = [date(2025, 3, 3)]
    chunk = plan_factor_data_chunks(days, {"2025-03": stocks})[0]
    panel = _build_synthetic_panel(stocks, days, seed=55)
    ref_df = _panel_to_reference_df(panel, stocks, days)

    # Part A: pre-existing target artifact fails closed with FileExistsError (0 API calls, bytes untouched).
    pre_dir = tmp_path / f"pre_{existing_kind}"
    pre_dir.mkdir()
    cfg_pre = pre_dir / f"{task_prefix}{chunk.chunk_id}.config.json"
    cfg_pre.write_bytes(chunk.canonical_config_bytes())
    pq_pre = pre_dir / f"{task_prefix}{chunk.chunk_id}.parquet"
    res_pre = pre_dir / f"{task_prefix}{chunk.chunk_id}.result.json"
    if existing_kind in ("parquet_only", "both"):
        pq_pre.write_bytes(b"preexisting_parquet_bytes")
    if existing_kind in ("result_only", "both"):
        res_pre.write_text('{"preexisting": true}\n', encoding="utf-8")
    if existing_kind == "dangling_symlink":
        pq_pre.symlink_to(pre_dir / "nonexistent_target.parquet")

    api_calls = 0

    def _counting_fetch(**kw: Any) -> dict[str, pd.DataFrame]:
        nonlocal api_calls
        api_calls += 1
        return _slice_panel(panel, **kw)

    with pytest.raises(FileExistsError):
        run_remote_extraction(cfg_pre, get_factor_values_fn=_counting_fetch)
    assert api_calls == 0

    with pytest.raises(FileExistsError):
        fac_mod.write_factor_chunk_artifacts(
            ref_df, pq_pre, res_pre, chunk_id=chunk.chunk_id,
            config_sha256=chunk.config_sha256(), api_calls=1, api_raw_rows=len(ref_df),
        )
    if existing_kind in ("parquet_only", "both"):
        assert pq_pre.read_bytes() == b"preexisting_parquet_bytes"
    if existing_kind in ("result_only", "both"):
        assert res_pre.read_text(encoding="utf-8") == '{"preexisting": true}\n'
    if existing_kind == "dangling_symlink":
        assert pq_pre.is_symlink()

    # Part B: clean path write stays <= 4 task-prefixed files with 0 dot-prefixed hidden temps.
    if existing_kind != "both":
        return
    clean_dir = tmp_path / "clean_write"
    clean_dir.mkdir()
    (clean_dir / f"{task_prefix}extractor.py").write_text("# extractor\n", encoding="utf-8")
    cfg_path = clean_dir / f"{task_prefix}{chunk.chunk_id}.config.json"
    cfg_path.write_bytes(chunk.canonical_config_bytes())
    pq_path = clean_dir / f"{task_prefix}{chunk.chunk_id}.parquet"
    res_path = clean_dir / f"{task_prefix}{chunk.chunk_id}.result.json"

    observed_counts: list[int] = []
    observed_names: set[str] = set()
    orig_open = Path.open

    def _tracked_open(self: Path, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        handle = orig_open(self, mode, *args, **kwargs)
        if self.parent == clean_dir and "x" in mode:
            names = [p.name for p in clean_dir.iterdir()]
            observed_counts.append(len(names))
            observed_names.update(names)
        return handle

    monkeypatch.setattr(Path, "open", _tracked_open)
    run_remote_extraction(cfg_path, get_factor_values_fn=lambda **kw: _slice_panel(panel, **kw))

    assert observed_counts and max(observed_counts) <= 4, f"Exceeded 4-file remote budget: {observed_counts}"
    assert all(name.startswith(task_prefix) and not name.startswith(".") for name in observed_names)
    verify_local_chunk(pq_path, res_path, chunk, default_expected_columns=FACTOR_DATA_ALL_COLUMNS)


@pytest.mark.parametrize("fault", ["size", "axis"])
def test_r1_p1_1_recoverable_upstream_failures_bisect(fault: str) -> None:
    """Gate 1 R1 P1-1: oversize message containing '上限' and MultiIndex date axis bisect instead of aborting."""
    stocks, days = _make_stocks(60), [date(2025, 3, 3)]
    panel = _build_synthetic_panel(stocks, days)

    def fetch(securities: list[str], factors: list[str], start_date: str, end_date: str) -> dict[str, pd.DataFrame]:
        response = _slice_panel(panel, securities, factors, start_date, end_date)
        if len(securities) > 50:
            if fault == "size":
                raise RuntimeError("请求的数据量过大，超过单次请求上限")
            response["ACCA"].index = pd.MultiIndex.from_tuples([(start_date, "extra")])
        return response

    result = fetch_factor_values_guarded(fetch, stocks, days)
    assert result.api_calls == 3
    pd.testing.assert_frame_equal(result.dataframe, _panel_to_reference_df(panel, stocks, days), check_exact=False, rtol=1e-12, atol=1e-12)


def test_r1_p1_2_plan_rejects_missing_monthly_universe() -> None:
    """Gate 1 R1 P1-2: missing month key in active_stocks_by_month raises ValueError instead of silently skipping."""
    days = [date(2025, 3, 3), date(2025, 4, 1)]
    with pytest.raises(ValueError, match="2025-04"):
        plan_factor_data_chunks(days, {"2025-03": _make_stocks(1)})


# ---------------------------------------------------------------------------
# NERE-3677 C1-C5: Py3.6.15 / pandas 0.23.4 / pyarrow 2.0.0 compatibility guards
# ---------------------------------------------------------------------------
PY36_COMPAT_EXTRACTORS: tuple[Path, ...] = (
    ROOT / "data_pipeline" / "extractors" / "jq_gapfill_tier3_holders.py",
    ROOT / "data_pipeline" / "extractors" / "jq_gapfill_tier4.py",
    ROOT / "data_pipeline" / "extractors" / "jq_gapfill_tier4_macro.py",
    ROOT / "data_pipeline" / "extractors" / "jq_gapfill_factors.py",
)
_PEP585_BUILTINS = frozenset({"list", "dict", "tuple", "set", "frozenset", "type"})
_PY38_TYPING_SYMBOLS = frozenset({"Protocol", "Literal", "Final", "TypedDict"})


def _iter_annotation_roots(tree: ast.AST) -> list[ast.AST]:
    roots: list[ast.AST] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.returns is not None:
                roots.append(node.returns)
            all_args = [
                *node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs,
                *([node.args.vararg] if node.args.vararg else []),
                *([node.args.kwarg] if node.args.kwarg else []),
            ]
            for arg in all_args:
                if arg.annotation is not None:
                    roots.append(arg.annotation)
        elif isinstance(node, ast.AnnAssign) and node.annotation is not None:
            roots.append(node.annotation)
    return roots


@pytest.mark.parametrize("extractor_path", PY36_COMPAT_EXTRACTORS, ids=lambda p: p.name)
def test_c1_py36_syntax_parse(extractor_path: Path) -> None:
    """C1 (NERE-3677): standalone remote extractors parse cleanly under Python 3.6 grammar."""
    src = extractor_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(extractor_path), feature_version=(3, 6))
    assert isinstance(tree, ast.Module)


@pytest.mark.parametrize("extractor_path", PY36_COMPAT_EXTRACTORS, ids=lambda p: p.name)
def test_c2_ast_forbids_py37plus_syntax_imports_and_annotations(extractor_path: Path) -> None:
    """C2 (NERE-3677): forbid future annotations, top-level dataclasses/Protocol, walrus, PEP 585/604, collections.abc subscripts."""
    src = extractor_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(extractor_path))
    violations: list[str] = []

    abc_names: set[str] = set()
    abc_module_aliases: set[str] = set()
    collections_aliases: set[str] = set()
    for stmt in tree.body:
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                if alias.name == "dataclasses" or alias.name.startswith("dataclasses."):
                    violations.append(f"L{stmt.lineno}: top-level import {alias.name}")
        elif isinstance(stmt, ast.ImportFrom):
            if stmt.module == "__future__" and any(a.name == "annotations" for a in stmt.names):
                violations.append(f"L{stmt.lineno}: from __future__ import annotations")
            if stmt.module == "dataclasses":
                violations.append(f"L{stmt.lineno}: top-level from dataclasses import ...")
            if stmt.module == "typing":
                for a in stmt.names:
                    if a.name in _PY38_TYPING_SYMBOLS:
                        violations.append(f"L{stmt.lineno}: bare top-level typing.{a.name}")

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name == "collections.abc":
                    if a.asname:
                        abc_module_aliases.add(a.asname)
                    else:
                        collections_aliases.add("collections")
                elif a.name == "collections":
                    collections_aliases.add(a.asname or "collections")
        elif isinstance(node, ast.ImportFrom):
            if node.module == "__future__" and any(a.name == "annotations" for a in node.names):
                violations.append(f"L{node.lineno}: from __future__ import annotations")
            if node.module == "collections.abc":
                for a in node.names:
                    abc_names.add(a.asname or a.name)
            elif node.module == "collections":
                for a in node.names:
                    if a.name == "abc":
                        abc_module_aliases.add(a.asname or "abc")
        elif isinstance(node, ast.NamedExpr):
            violations.append(f"L{node.lineno}: walrus operator ':='")

    for ann in _iter_annotation_roots(tree):
        for sub in ast.walk(ann):
            if isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.BitOr):
                violations.append(f"L{sub.lineno}: PEP 604 '|' in annotation")
            elif isinstance(sub, ast.Subscript):
                if isinstance(sub.value, ast.Name):
                    if sub.value.id in _PEP585_BUILTINS:
                        violations.append(f"L{sub.lineno}: PEP 585 builtin subscript {sub.value.id}[...]")
                    if sub.value.id in abc_names:
                        violations.append(f"L{sub.lineno}: collections.abc subscript {sub.value.id}[...] in annotation")
                elif isinstance(sub.value, ast.Attribute):
                    if isinstance(sub.value.value, ast.Name) and sub.value.value.id in abc_module_aliases:
                        violations.append(
                            f"L{sub.lineno}: collections.abc alias subscript {sub.value.value.id}.{sub.value.attr}[...] in annotation"
                        )
                    elif (
                        isinstance(sub.value.value, ast.Attribute)
                        and sub.value.value.attr == "abc"
                        and isinstance(sub.value.value.value, ast.Name)
                        and sub.value.value.value.id in collections_aliases
                    ):
                        violations.append(f"L{sub.lineno}: collections.abc.{sub.value.attr}[...] in annotation")

    assert not violations, f"{extractor_path.name} C2 violations:\n" + "\n".join(sorted(set(violations)))


@pytest.mark.parametrize("extractor_path", PY36_COMPAT_EXTRACTORS, ids=lambda p: p.name)
def test_c3_ast_forbids_newer_stdlib_and_pandas_apis(extractor_path: Path) -> None:
    """C3 (NERE-3677): forbid Python 3.7+/pandas 0.24+/1.0+ APIs unavailable in JoinQuant Research."""
    src = extractor_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(extractor_path))
    violations: list[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            if node.attr in {"fromisoformat", "file_digest", "to_numpy"}:
                violations.append(f"L{node.lineno}: forbidden attribute .{node.attr}")
            elif node.attr == "NA" and isinstance(node.value, ast.Name) and node.value.id in {"pd", "pandas"}:
                violations.append(f"L{node.lineno}: forbidden pd.NA")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            kw_names = {kw.arg for kw in node.keywords if kw.arg is not None}
            if node.func.attr in {"sort_values", "drop_duplicates"} and "ignore_index" in kw_names:
                violations.append(f"L{node.lineno}: {node.func.attr}(..., ignore_index=...)")
            elif node.func.attr == "unlink" and "missing_ok" in kw_names:
                violations.append(f"L{node.lineno}: unlink(..., missing_ok=...)")

    assert not violations, f"{extractor_path.name} C3 violations:\n" + "\n".join(violations)


@pytest.mark.parametrize("extractor_path", PY36_COMPAT_EXTRACTORS, ids=lambda p: p.name)
def test_c4_standalone_exec_without_alphakiln_or_dataclasses(
    extractor_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C4 (NERE-3677): exec standalone extractor with data_pipeline, dataclasses, and Py3.8+ typing blocked."""
    src = extractor_path.read_text(encoding="utf-8")
    real_import = builtins.__import__

    def _blocked_import(name: str, globals_dict: Any = None, locals_dict: Any = None, fromlist: Any = (), level: int = 0) -> Any:
        root_pkg = name.split(".", 1)[0]
        if root_pkg in {"data_pipeline", "dataclasses"}:
            raise ImportError(f"Blocked {name!r} in standalone Py3.6 simulation")
        if name == "typing" and fromlist and any(sym in _PY38_TYPING_SYMBOLS for sym in fromlist):
            raise ImportError(f"Blocked Py3.8+ typing symbol in {fromlist!r}")
        return real_import(name, globals_dict, locals_dict, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", _blocked_import)
    namespace: dict[str, Any] = {"__name__": f"_standalone_{extractor_path.stem}", "__file__": str(extractor_path)}
    exec(compile(src, str(extractor_path), "exec", dont_inherit=True), namespace)
    assert callable(namespace.get("main"))


def test_c5_factors_nan_none_flatten_sort_and_parquet_null_pyarrow2_compat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C5 (NERE-3677): 56-factor flatten/sort/write works without to_numpy or ignore_index and writes NaN/None as Arrow NULL."""
    stocks = ["600519.XSHG", "000001.XSHE", "300750.XSHE"]
    days = [date(2025, 1, 6), date(2025, 1, 2), date(2025, 1, 3)]
    sorted_stocks = sorted(stocks)
    sorted_days = sorted(days)
    panel = _build_synthetic_panel(
        sorted_stocks, sorted_days,
        warmup_nan_factors=("roic_ttm",),
        object_none_factors=("margin_stability",),
        seed=3677,
    )
    # Mix numeric strings, ints, None, and float NaN in an object-typed factor column.
    panel["ACCA"] = pd.DataFrame(
        [[1, None, "2.5"], [float("nan"), 4.0, None], ["5.5", 6, 7.0]],
        index=pd.to_datetime(sorted_days),
        columns=sorted_stocks,
        dtype=object,
    )

    orig_sort_values = pd.DataFrame.sort_values

    def _pd023_sort_values(self: pd.DataFrame, *args: Any, **kwargs: Any) -> pd.DataFrame:
        if "ignore_index" in kwargs:
            raise TypeError("sort_values() got an unexpected keyword argument 'ignore_index'")
        return orig_sort_values(self, *args, **kwargs)

    def _pd023_to_numpy(self: pd.DataFrame, *args: Any, **kwargs: Any) -> Any:
        raise AttributeError("'DataFrame' object has no attribute 'to_numpy'")

    monkeypatch.setattr(pd.DataFrame, "sort_values", _pd023_sort_values)
    monkeypatch.setattr(pd.DataFrame, "to_numpy", _pd023_to_numpy)

    fetched = fetch_factor_values_guarded(
        lambda securities, factors, start_date, end_date: _slice_panel(panel, securities, factors, start_date, end_date),
        stocks=stocks,
        trade_days=days,
    )
    pq_path = tmp_path / "c5_nan_null.parquet"
    res_path = tmp_path / "c5_nan_null.result.json"
    sidecar = fac_mod.write_factor_chunk_artifacts(
        fetched.dataframe, pq_path, res_path,
        chunk_id="c5", config_sha256="a" * 64,
        api_calls=fetched.api_calls, api_raw_rows=fetched.api_raw_rows,
    )
    assert sidecar["rows"] == 9

    table = pq.read_table(str(pq_path))
    assert table.schema.field("trade_date").type == pa.date32()
    assert table.schema.field("trade_date").nullable is False
    assert table.schema.field("instrument_id").nullable is False
    assert table.column("roic_ttm").null_count == 9
    assert table.column("margin_stability").null_count == 9
    assert table.column("ACCA").null_count == 3
    # Confirm non-null entries contain no unmasked IEEE NaN and missing entries are Arrow null (None).
    acca_vals = table.column("ACCA").to_pylist()
    assert acca_vals.count(None) == 3
    assert all(v is None or not np.isnan(v) for v in acca_vals)
    # Confirm strict ascending order by (trade_date, instrument_id).
    keys = list(zip(table.column("trade_date").to_pylist(), table.column("instrument_id").to_pylist()))
    assert keys == sorted(keys)

    # Confirm non-nullable column violation fails closed even without from_pandas.
    bad_df = fetched.dataframe.copy()
    bad_df.loc[0, "instrument_id"] = None
    with pytest.raises((ValueError, pa.ArrowInvalid)):
        fac_mod.write_factor_chunk_artifacts(
            bad_df, tmp_path / "bad.parquet", tmp_path / "bad.result.json",
            chunk_id="bad", config_sha256="b" * 64, api_calls=1, api_raw_rows=9,
        )


@pytest.mark.parametrize("dtype", ["Float64", "Int64"])
def test_nullable_factor_values_preserve_missing(dtype: str) -> None:
    """Gate 1 R1 P1-1 (NERE-3677): nullable pandas numeric dtypes preserve values and convert pd.NA to NaN."""
    day = date(2025, 1, 2)
    stocks = ["SYN_A", "SYN_B"]
    panel = pd.DataFrame(
        {
            stocks[0]: pd.array([11], dtype=dtype),
            stocks[1]: pd.array([None], dtype=dtype),
        },
        index=[day],
    )

    def get_values(securities: list[str], factors: list[str], **kwargs: Any) -> dict[str, pd.DataFrame]:
        return {name: panel for name in factors}

    result = fetch_factor_values_guarded(get_values, stocks=stocks, trade_days=[day])
    np.testing.assert_allclose(result.dataframe["ACCA"], [11.0, np.nan])


def test_c4_evaluates_runtime_annotations(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Gate 1 R1 P1-2 (NERE-3677): C4 compiles with dont_inherit=True so runtime annotation NameErrors surface."""
    script = tmp_path / "extractor.py"
    script.write_text(
        "def main(arg: MissingRemoteType):\n    return 0\n", encoding="utf-8"
    )
    with pytest.raises(NameError, match="MissingRemoteType"):
        test_c4_standalone_exec_without_alphakiln_or_dataclasses(script, monkeypatch)


@pytest.mark.parametrize(
    "statement",
    [
        "import collections.abc as cabc",
        "from collections import abc as cabc",
    ],
)
def test_c2_rejects_abc_module_alias(tmp_path: Path, statement: str) -> None:
    """Gate 1 R1 P1-3 (NERE-3677): C2 tracks collections.abc module aliases and rejects subscripting them in annotations."""
    script = tmp_path / "extractor.py"
    script.write_text(
        f"{statement}\ndef main(x: cabc.Mapping[str, int]):\n    return x\n",
        encoding="utf-8",
    )
    with pytest.raises(AssertionError, match=r"collections\.abc"):
        test_c2_ast_forbids_py37plus_syntax_imports_and_annotations(script)


# ---------------------------------------------------------------------------
# NERE-3678 C1–C3: jqdata / jqdata.apis / jqfactor namespace compatibility
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("layout", ["split_jqfactor", "both_prefer_jqdata", "split_apis_only", "flat"])
def test_jqdata_namespace_fallback_live_factors(
    monkeypatch: pytest.MonkeyPatch, layout: str
) -> None:
    """NERE-3678 C1/C2 + R1 P1-1: _resolve_jq_defaults locks jqfactor -> jqdata -> jqdata.apis precedence."""
    import types

    day = date(2025, 3, 3)
    stocks = ["000001.XSHE", "600000.XSHG"]
    sec_df = pd.DataFrame(
        {"start_date": ["2010-01-04", "2010-01-04"], "end_date": ["2200-01-01", "2200-01-01"]},
        index=stocks,
    )
    panel = _build_synthetic_panel(stocks, [day], seed=3678)

    def _get_all_securities(types: list[str], date: Any = None) -> pd.DataFrame:
        assert types == ["stock"] and date is None
        return sec_df.copy()

    def _get_trade_days(start_date: str, end_date: str) -> list[date]:
        return [day]

    def _get_factor_values(**kw: Any) -> dict[str, pd.DataFrame]:
        return _slice_panel(panel, **kw)

    def _poison(expected_winner: str) -> Any:
        def _fail(*_args: Any, **_kwargs: Any) -> Any:
            raise AssertionError(f"Lower-priority namespace called; expected {expected_winner}")
        return _fail

    jq_mod = types.ModuleType("jqdata")
    if layout == "split_jqfactor":
        jq_mod.get_trade_days = _get_trade_days  # type: ignore[attr-defined]
        jq_mod.get_factor_values = _poison("jqfactor")  # type: ignore[attr-defined]
        apis_mod = types.ModuleType("jqdata.apis")
        apis_mod.get_all_securities = _get_all_securities  # type: ignore[attr-defined]
        apis_mod.get_trade_days = _poison("jqdata")  # type: ignore[attr-defined]
        apis_mod.get_factor_values = _poison("jqfactor")  # type: ignore[attr-defined]
        jqf_mod = types.ModuleType("jqfactor")
        jqf_mod.get_factor_values = _get_factor_values  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "jqdata", jq_mod)
        monkeypatch.setitem(sys.modules, "jqdata.apis", apis_mod)
        monkeypatch.setitem(sys.modules, "jqfactor", jqf_mod)
    elif layout == "both_prefer_jqdata":
        jq_mod.get_all_securities = _get_all_securities  # type: ignore[attr-defined]
        jq_mod.get_trade_days = _get_trade_days  # type: ignore[attr-defined]
        jq_mod.get_factor_values = _get_factor_values  # type: ignore[attr-defined]
        apis_mod = types.ModuleType("jqdata.apis")
        apis_mod.get_all_securities = _poison("jqdata")  # type: ignore[attr-defined]
        apis_mod.get_trade_days = _poison("jqdata")  # type: ignore[attr-defined]
        apis_mod.get_factor_values = _poison("jqdata")  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "jqdata", jq_mod)
        monkeypatch.setitem(sys.modules, "jqdata.apis", apis_mod)
        monkeypatch.setitem(sys.modules, "jqfactor", None)  # type: ignore[arg-type]
    elif layout == "split_apis_only":
        apis_mod = types.ModuleType("jqdata.apis")
        apis_mod.get_all_securities = _get_all_securities  # type: ignore[attr-defined]
        apis_mod.get_trade_days = _get_trade_days  # type: ignore[attr-defined]
        apis_mod.get_factor_values = _get_factor_values  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "jqdata", jq_mod)
        monkeypatch.setitem(sys.modules, "jqdata.apis", apis_mod)
        monkeypatch.delitem(sys.modules, "jqfactor", raising=False)
    else:
        jq_mod.get_all_securities = _get_all_securities  # type: ignore[attr-defined]
        jq_mod.get_trade_days = _get_trade_days  # type: ignore[attr-defined]
        jq_mod.get_factor_values = _get_factor_values  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "jqdata", jq_mod)
        monkeypatch.delitem(sys.modules, "jqdata.apis", raising=False)
        monkeypatch.delitem(sys.modules, "jqfactor", raising=False)

    gfv, get_days, get_stocks = fac_mod._resolve_jq_defaults()
    assert list(get_days("2025-03-03", "2025-03-03")) == [day]
    resolved_stocks, bounds = get_stocks("2025-03-03", "2025-03-03")
    assert resolved_stocks == stocks and set(bounds) == set(stocks)
    res_panel = gfv(securities=stocks, factors=list(JQ_FACTOR_COLUMNS_56), start_date="2025-03-03", end_date="2025-03-03")
    assert set(res_panel) == set(JQ_FACTOR_COLUMNS_56)


@pytest.mark.parametrize("layout", ["split", "flat"])
def test_jqdata_namespace_missing_attr_fails_closed_factors(
    monkeypatch: pytest.MonkeyPatch, layout: str
) -> None:
    """NERE-3678 C3: missing attribute across jqfactor/jqdata/jqdata.apis raises AttributeError (never None)."""
    import types

    monkeypatch.setitem(sys.modules, "jqdata", types.ModuleType("jqdata"))
    monkeypatch.delitem(sys.modules, "jqfactor", raising=False)
    if layout == "split":
        monkeypatch.setitem(sys.modules, "jqdata.apis", types.ModuleType("jqdata.apis"))
    else:
        monkeypatch.delitem(sys.modules, "jqdata.apis", raising=False)

    gfv, get_days, get_stocks = fac_mod._resolve_jq_defaults()
    with pytest.raises(AttributeError, match="get_all_securities"):
        get_stocks("2025-03-03", "2025-03-03")
    with pytest.raises(AttributeError, match="get_trade_days"):
        get_days("2025-03-03", "2025-03-03")
    with pytest.raises(AttributeError, match="get_factor_values"):
        gfv(securities=["000001.XSHE"], factors=list(JQ_FACTOR_COLUMNS_56), start_date="2025-03-03", end_date="2025-03-03")


# ---------------------------------------------------------------------------
# NERE-3728 CE-1..CE-3: Frozen production window (<=150 stocks, <=193,200 cells)
# ---------------------------------------------------------------------------
def test_production_factor_request_window() -> None:
    """NERE-3728 CE-1: Reviewer minimal counterexample (880 stocks x 4 consecutive days x 56 factors)."""
    days = tuple(date(2011, 2, 21) + timedelta(days=i) for i in range(4))
    stocks = [f"S{i:04d}" for i in range(880)]
    calls: list[tuple[int, int]] = []

    def get_values(*, securities: list[str], factors: list[str], start_date: str, end_date: str) -> dict[str, pd.DataFrame]:
        window = [d for d in days if start_date <= d.isoformat() <= end_date]
        calls.append((len(securities), len(securities) * len(window) * len(factors)))
        frame = pd.DataFrame(1.0, index=window, columns=securities)
        return dict.fromkeys(factors, frame)

    result = fetch_factor_values_guarded(get_values, stocks, days)
    assert len(result.dataframe) == 3_520
    assert all(n <= 150 and cells <= 193_200 for n, cells in calls)
    assert len(calls) == 6
    assert result.max_cells_observed <= PRODUCTION_MAX_CELLS


def test_nere3728_ce2_run_remote_extraction_clamps_legacy_200k_plan_to_production_window(tmp_path: Path) -> None:
    """NERE-3728 CE-2: existing tier5_factor_plan.json max_cells=200000 clamps cleanly to <=150 stocks / <=193,200 cells."""
    days = _make_trade_days(date(2025, 7, 1), 23)  # 2025-07 has exactly 23 weekdays
    stocks = _make_stocks(1_200)
    cfg_path = tmp_path / "ak_fac_2025-07_g01.config.json"
    cfg_path.write_text(
        json.dumps(
            {
                "chunk_id": "2025-07_g01",
                "start_date": days[0].isoformat(),
                "end_date": days[-1].isoformat(),
                "trade_days": [d.isoformat() for d in days],
                "stocks": stocks,
                "factors": list(JQ_FACTOR_COLUMNS_56),
                "max_cells": HARD_MAX_CELLS,
                "max_stock_batch": 300,
            }
        ),
        encoding="utf-8",
    )
    calls: list[tuple[int, int]] = []

    def get_values(*, securities: list[str], factors: list[str], start_date: str, end_date: str) -> dict[str, pd.DataFrame]:
        window = [d for d in days if start_date <= d.isoformat() <= end_date]
        calls.append((len(securities), len(securities) * len(window) * len(factors)))
        frame = pd.DataFrame(1.0, index=window, columns=securities)
        return dict.fromkeys(factors, frame)

    sidecar = run_remote_extraction(cfg_path, get_factor_values_fn=get_values)
    assert sidecar["rows"] == 1_200 * 23
    assert sidecar["api_calls"] == 8
    assert sidecar["max_cells_observed"] == PRODUCTION_MAX_CELLS
    assert len(calls) == 8
    assert all(n == 150 and cells == PRODUCTION_MAX_CELLS for n, cells in calls)

    # Values above HARD_MAX_CELLS or non-positive max_stock_batch still fail closed.
    bad_cells_cfg = tmp_path / "bad_cells.config.json"
    bad_cells_cfg.write_text(
        json.dumps({"chunk_id": "bad_cells", "stocks": stocks[:10], "trade_days": [days[0].isoformat()], "max_cells": HARD_MAX_CELLS + 1}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="max_cells"):
        run_remote_extraction(bad_cells_cfg, get_factor_values_fn=get_values)

    bad_batch_cfg = tmp_path / "bad_batch.config.json"
    bad_batch_cfg.write_text(
        json.dumps({"chunk_id": "bad_batch", "stocks": stocks[:10], "trade_days": [days[0].isoformat()], "max_stock_batch": 0}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="max_stock_batch"):
        run_remote_extraction(bad_batch_cfg, get_factor_values_fn=get_values)


def test_remote_legacy_cell_cap_independent_of_stock_cap(tmp_path: Path) -> None:
    """Gate 1 R1 P1-1 (NERE-3728): legacy max_cells=200_000 clamps to 193_200 even when stock count <= 150."""
    days = [d.isoformat() for d in _make_trade_days(date(2025, 7, 1), 24)]
    stocks = _make_stocks(144)
    config = tmp_path / "cell_cap.config.json"
    config.write_text(
        json.dumps(
            {
                "chunk_id": "cell_cap",
                "stocks": stocks,
                "trade_days": days,
                "max_cells": 200_000,
            }
        ),
        encoding="utf-8",
    )
    calls: list[int] = []

    def fetch(*, securities: list[str], factors: list[str], start_date: str, end_date: str) -> dict[str, pd.DataFrame]:
        window = [d for d in days if start_date <= d <= end_date]
        calls.append(len(securities) * len(window) * len(factors))
        frame = pd.DataFrame(1.0, index=window, columns=securities)
        return dict.fromkeys(factors, frame)

    result = run_remote_extraction(config, get_factor_values_fn=fetch)
    assert result["rows"] == 144 * 24
    assert calls and max(calls) <= 193_200
    assert len(calls) == 2
    assert result["max_cells_observed"] == 96_768


@pytest.mark.parametrize(
    ("n_stocks", "start_day", "n_days", "seed"),
    [
        pytest.param(174, date(2014, 11, 3), 20, 201411, id="2014-11_g02_174x20"),
        pytest.param(193, date(2017, 4, 3), 18, 201704, id="2017-04_g02_193x18"),
    ],
)
def test_nere3728_ce3_non_divisible_full_month_batches_and_i1_prefix_invariance(
    n_stocks: int, start_day: date, n_days: int, seed: int
) -> None:
    """NERE-3728 CE-3: non-divisible full-month stock groups stay <=150 stocks / <=193,200 cells and satisfy I1 prefix invariance."""
    days = _make_trade_days(start_day, n_days)
    stocks = _make_stocks(n_stocks)
    panel = _build_synthetic_panel(stocks, days, seed=seed)
    expected = _panel_to_reference_df(panel, stocks, days)
    calls: list[tuple[int, int]] = []

    def _recording_fetch(
        panel_src: dict[str, pd.DataFrame], *, record: bool = True
    ) -> Any:
        def _fn(securities: list[str], factors: list[str], start_date: str, end_date: str) -> dict[str, pd.DataFrame]:
            s_d, e_d = date.fromisoformat(start_date), date.fromisoformat(end_date)
            sub_days = tuple(d for d in days if s_d <= d <= e_d)
            span = fac_mod._inclusive_span_days(sub_days)
            if record:
                calls.append((len(securities), len(securities) * span * len(factors)))
            return _slice_panel(panel_src, securities, factors, start_date, end_date)
        return _fn

    full_res = fetch_factor_values_guarded(_recording_fetch(panel), stocks, days)
    assert len(calls) == 2
    assert all(n <= DEFAULT_STOCK_BATCH_SIZE and cells <= PRODUCTION_MAX_CELLS for n, cells in calls)
    assert full_res.max_cells_observed <= PRODUCTION_MAX_CELLS
    pd.testing.assert_frame_equal(full_res.dataframe, expected, check_exact=True)
    pd.testing.assert_frame_equal(full_res.dataframe.isna(), expected.isna())

    # I1 prefix invariance: truncating at midpoint matches full panel with perturbed future values bit-for-bit.
    cutoff = days[n_days // 2 - 1]
    perturbed = {k: v.copy() for k, v in panel.items()}
    future_mask = panel["ACCA"].index > pd.Timestamp(cutoff)
    for fname in JQ_FACTOR_COLUMNS_56:
        if fname not in ("roic_ttm", "margin_stability"):
            perturbed[fname].loc[future_mask] = 1e6

    trunc_res = fetch_factor_values_guarded(_recording_fetch(panel, record=False), stocks, days[: n_days // 2])
    pert_res = fetch_factor_values_guarded(_recording_fetch(perturbed, record=False), stocks, days)
    pert_prefix = pert_res.dataframe.loc[pert_res.dataframe["trade_date"] <= cutoff].reset_index(drop=True)
    pd.testing.assert_frame_equal(trunc_res.dataframe, pert_prefix, check_exact=True)
    pd.testing.assert_frame_equal(trunc_res.dataframe.isna(), pert_prefix.isna())


@pytest.mark.parametrize(
    "col_values",
    [
        [True, 2.0],
        [np.bool_(True), 2.0],
        [False, 2.0],
        [np.bool_(False), None],
    ],
    ids=["py_true_mixed", "np_true_mixed", "py_false_mixed", "np_false_none"],
)
def test_nere3734_c2_mixed_object_bool_rejected_by_factor_extractor(col_values: list[Any]) -> None:
    """NERE-3734 C2: dtype=object columns containing Python bool or np.bool_ raise FactorAxisIntegrityError."""
    days = (date(2025, 1, 2), date(2025, 1, 3))
    frame = pd.DataFrame({"000001.XSHE": col_values}, index=days, dtype=object)

    def _fetch(**kwargs: Any) -> dict[str, pd.DataFrame]:
        return {name: frame for name in kwargs["factors"]}

    with pytest.raises(FactorAxisIntegrityError, match="Boolean"):
        fetch_factor_values_guarded(_fetch, ("000001.XSHE",), days, min_trade_days=2)


@pytest.mark.parametrize(
    ("col_values", "expected"),
    [
        (["1.5", "2.0"], [1.5, 2.0]),
        ([1.0, None], [1.0, np.nan]),
        ([1.0, pd.NA], [1.0, np.nan]),
    ],
    ids=["numeric_strings", "float_with_none", "float_with_pd_na"],
)
def test_nere3734_c2_valid_object_factor_values_still_pass(col_values: list[Any], expected: list[float]) -> None:
    """NERE-3734 C2: numeric strings and missing sentinels in object columns still parse to float64."""
    days = (date(2025, 1, 2), date(2025, 1, 3))
    frame = pd.DataFrame({"000001.XSHE": col_values}, index=days, dtype=object)

    def _fetch(**kwargs: Any) -> dict[str, pd.DataFrame]:
        return {name: frame for name in kwargs["factors"]}

    res = fetch_factor_values_guarded(_fetch, ("000001.XSHE",), days, min_trade_days=2)
    np.testing.assert_allclose(res.dataframe["ACCA"].to_numpy(dtype=np.float64), np.asarray(expected, dtype=np.float64), equal_nan=True)


# ---------------------------------------------------------------------------
# NERE-3756 CB5: Default planned factor_data path enforces listing lifecycle bounds
# ---------------------------------------------------------------------------
def test_nere3756_cb5_planned_default_path_applies_listing_bounds_and_preserves_warmup_nan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """NERE-3756 CB5: planned chunks filter pre-IPO/post-delist keys via auto get_all_securities or explicit bounds while keeping post-IPO NaNs."""
    from types import SimpleNamespace

    days = [date(2020, 1, 9), date(2020, 1, 10), date(2020, 1, 13)]
    a, b, c = _make_stocks(3)
    master = pd.DataFrame(
        {
            "start_date": ["2019-01-01", "2020-01-10", "2019-01-01"],
            "end_date": ["2200-01-01", "2200-01-01", "2020-01-10"],
        },
        index=[a, b, c],
    )
    panel = _build_synthetic_panel([a, b, c], days, warmup_nan_factors=("roic_ttm",), seed=3756)
    for frame in panel.values():
        frame.loc[pd.Timestamp(days[0]), b] = np.nan
        frame.loc[pd.Timestamp(days[2]), c] = np.nan

    expected_keys = [
        (a, days[0]), (c, days[0]),
        (a, days[1]), (b, days[1]), (c, days[1]),
        (a, days[2]), (b, days[2]),
    ]

    # 1) Default plan_factor_data_chunks (without explicit stock_listing_bounds) auto-fetches bounds via jqdata.get_all_securities.
    monkeypatch.setitem(sys.modules, "jqdata", SimpleNamespace(get_all_securities=lambda **_: master))
    default_chunk = plan_factor_data_chunks(days, [a, b, c])[0]
    assert "stock_listing_bounds" not in default_chunk.config
    cfg_auto = tmp_path / "planned_auto.config.json"
    cfg_auto.write_bytes(default_chunk.canonical_config_bytes())
    run_remote_extraction(cfg_auto, get_factor_values_fn=lambda **kw: _slice_panel(panel, **kw))
    auto_df = pq.read_table(tmp_path / "planned_auto.parquet").to_pandas()
    assert list(zip(auto_df["instrument_id"], auto_df["trade_date"])) == expected_keys
    assert auto_df.loc[(auto_df["instrument_id"] == b) & (auto_df["trade_date"] == days[1]), "roic_ttm"].isna().all()

    # 2) Explicit stock_listing_bounds passed to plan_factor_data_chunks is sliced per batch and works offline without jqdata.
    monkeypatch.delitem(sys.modules, "jqdata", raising=False)
    monkeypatch.delitem(sys.modules, "jqdata.apis", raising=False)
    explicit_bounds = {
        a: ("2019-01-01", None),
        b: (date(2020, 1, 10), date(2200, 1, 1)),
        c: ("2019-01-01", "2020-01-10"),
    }
    sliced_chunks = plan_factor_data_chunks(days, [a, b, c], stock_batch_size=2, stock_listing_bounds=explicit_bounds)
    assert len(sliced_chunks) == 2
    for ch in sliced_chunks:
        assert set(ch.config["stock_listing_bounds"]) == set(ch.config["stocks"])

    explicit_chunk = plan_factor_data_chunks(days, [a, b, c], stock_listing_bounds=explicit_bounds)[0]
    cfg_exp = tmp_path / "planned_explicit.config.json"
    cfg_exp.write_bytes(explicit_chunk.canonical_config_bytes())
    run_remote_extraction(cfg_exp, get_factor_values_fn=lambda **kw: _slice_panel(panel, **kw))
    exp_df = pq.read_table(tmp_path / "planned_explicit.parquet").to_pandas()
    assert list(zip(exp_df["instrument_id"], exp_df["trade_date"])) == expected_keys
    assert exp_df["roic_ttm"].isna().all()

    # Missing stock in stock_listing_bounds fails closed.
    with pytest.raises(ValueError, match="stock_listing_bounds"):
        plan_factor_data_chunks(days, [a, b, c], stock_listing_bounds={a: ("2019-01-01", None)})

    # 3) Explicit skip_listing_bounds=True bypasses get_all_securities even when available; runtime API errors propagate fail-closed.
    def _boom(**_: Any) -> pd.DataFrame:
        raise RuntimeError("429 Too Many Requests")

    monkeypatch.setitem(sys.modules, "jqdata", SimpleNamespace(get_all_securities=_boom))
    cfg_skip = tmp_path / "planned_skip.config.json"
    cfg_skip.write_text(json.dumps({**default_chunk.config, "skip_listing_bounds": True}), encoding="utf-8")
    run_remote_extraction(cfg_skip, get_factor_values_fn=lambda **kw: _slice_panel(panel, **kw))
    assert pq.read_table(tmp_path / "planned_skip.parquet").num_rows == len([a, b, c]) * len(days)

    cfg_err = tmp_path / "planned_err.config.json"
    cfg_err.write_bytes(default_chunk.canonical_config_bytes())
    with pytest.raises(RuntimeError, match="429"):
        run_remote_extraction(cfg_err, get_factor_values_fn=lambda **kw: _slice_panel(panel, **kw))


@pytest.mark.parametrize(
    ("mode", "expected_calls", "expected_api_calls"),
    [
        ("default_plan_auto_bounds", ["stock_master", "factor_values"], 2),
        ("explicit_bounds", ["factor_values"], 1),
        ("skip_listing_bounds", ["factor_values"], 1),
    ],
)
def test_nere3756_r1_p1_1_default_plan_counts_listing_api(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str, expected_calls: list[str], expected_api_calls: int
) -> None:
    """NERE-3756 Gate 1 R1 P1-1: count actual get_all_securities lookup in sidecar api_calls while preserving explicit/skip counts."""
    from types import SimpleNamespace

    day, stock = date(2020, 1, 10), _make_stocks(1)[0]
    calls: list[str] = []

    def get_securities(**_: Any) -> pd.DataFrame:
        calls.append("stock_master")
        return pd.DataFrame(
            {"start_date": ["2020-01-10"], "end_date": ["2200-01-01"]}, index=[stock]
        )

    def get_factors(*, securities: list[str], factors: list[str], **_: Any) -> dict[str, pd.DataFrame]:
        calls.append("factor_values")
        frame = pd.DataFrame([[1.0]], index=[day], columns=securities)
        return dict.fromkeys(factors, frame)

    monkeypatch.setitem(sys.modules, "jqdata", SimpleNamespace(get_all_securities=get_securities))
    cfg = tmp_path / f"{mode}.config.json"
    if mode == "explicit_bounds":
        chunk = plan_factor_data_chunks([day], [stock], stock_listing_bounds={stock: ("2020-01-10", None)})[0]
        cfg.write_bytes(chunk.canonical_config_bytes())
    elif mode == "skip_listing_bounds":
        chunk = plan_factor_data_chunks([day], [stock])[0]
        cfg.write_text(json.dumps({**chunk.config, "skip_listing_bounds": True}), encoding="utf-8")
    else:
        cfg.write_bytes(plan_factor_data_chunks([day], [stock])[0].canonical_config_bytes())

    sidecar = run_remote_extraction(cfg, get_factor_values_fn=get_factors)
    assert calls == expected_calls
    assert sidecar["api_calls"] == expected_api_calls
    assert json.loads((tmp_path / f"{mode}.result.json").read_text(encoding="utf-8"))["api_calls"] == expected_api_calls


@pytest.mark.parametrize(
    ("case_id", "include_trade_days", "include_stocks", "inject_trade_days_fn", "inject_stocks_fn", "skip_bounds", "expected_calls", "expected_api_calls"),
    [
        ("omit_both_remote", False, False, False, False, False, ["trade_days", "stock_master", "factor_values"], 3),
        ("omit_trade_days_injected_stocks_skip_bounds", False, False, False, True, True, ["trade_days", "injected_stocks", "factor_values"], 2),
        ("explicit_trade_days_omit_stocks", True, False, False, False, False, ["stock_master", "factor_values"], 2),
        ("explicit_both_skip_bounds", True, True, False, False, True, ["factor_values"], 1),
        ("injected_trade_days_explicit_stocks_skip_bounds", False, True, True, False, True, ["injected_trade_days", "factor_values"], 1),
    ],
)
def test_nere3772_p1_7_c3_run_remote_extraction_counts_auto_trade_days_api_calls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case_id: str,
    include_trade_days: bool,
    include_stocks: bool,
    inject_trade_days_fn: bool,
    inject_stocks_fn: bool,
    skip_bounds: bool,
    expected_calls: list[str],
    expected_api_calls: int,
) -> None:
    """NERE-3772 P1-7 (C3, I2): count default remote get_trade_days calls symmetrically with get_all_securities."""
    from types import SimpleNamespace

    days = [date(2020, 1, 10), date(2020, 1, 13)]  # Friday -> Monday across weekend
    stock = _make_stocks(1)[0]
    calls: list[str] = []

    def remote_trade_days(start_date: str, end_date: str) -> list[date]:
        assert (start_date, end_date) == ("2020-01-10", "2020-01-13")
        calls.append("trade_days")
        return list(days)

    def remote_securities(**_: Any) -> pd.DataFrame:
        calls.append("stock_master")
        return pd.DataFrame({"start_date": ["2020-01-01"], "end_date": ["2200-01-01"]}, index=[stock])

    def injected_trade_days(start_date: str, end_date: str) -> list[date]:
        calls.append("injected_trade_days")
        return list(days)

    def injected_stocks(start_date: str, end_date: str) -> list[str]:
        calls.append("injected_stocks")
        return [stock]

    def get_factors(*, securities: list[str], factors: list[str], **_: Any) -> dict[str, pd.DataFrame]:
        calls.append("factor_values")
        frame = pd.DataFrame([[1.0], [2.0]], index=days, columns=securities)
        return dict.fromkeys(factors, frame)

    monkeypatch.setitem(
        sys.modules,
        "jqdata",
        SimpleNamespace(get_trade_days=remote_trade_days, get_all_securities=remote_securities),
    )

    cfg_dict: dict[str, Any] = {
        "chunk_id": case_id,
        "start_date": "2020-01-10",
        "end_date": "2020-01-13",
    }
    if include_trade_days:
        cfg_dict["trade_days"] = [d.isoformat() for d in days]
    if include_stocks:
        cfg_dict["stocks"] = [stock]
    if skip_bounds:
        cfg_dict["skip_listing_bounds"] = True

    cfg_path = tmp_path / f"{case_id}.config.json"
    cfg_path.write_text(json.dumps(cfg_dict, sort_keys=True), encoding="utf-8")

    sidecar = run_remote_extraction(
        cfg_path,
        get_factor_values_fn=get_factors,
        trade_days_fn=injected_trade_days if inject_trade_days_fn else None,
        active_stocks_fn=injected_stocks if inject_stocks_fn else None,
    )
    assert calls == expected_calls
    assert sidecar["rows"] == len(days)
    assert sidecar["api_calls"] == expected_api_calls
    persisted = json.loads((tmp_path / f"{case_id}.result.json").read_text(encoding="utf-8"))
    assert persisted["api_calls"] == expected_api_calls







