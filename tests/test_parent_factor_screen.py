from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path

from calendar_test_support import seed_calendar
import duckdb
import numpy as np
import pandas as pd
import pytest

from factor_synthesis.parent_factor_screen import (
    ParentFactorScreenError,
    _load_forward_returns,
    _partial_rank_ic,
    run_parent_factor_screen,
    summarize_screen_frame,
)


def _screen_fixture(tmp_path: Path) -> tuple[Path, Path]:
    rng = np.random.default_rng(7)
    stocks = [f"{index:06d}.XSHE" for index in range(40)]
    price_dates = [d.date() for d in pd.bdate_range("2020-01-02", periods=18)]
    base_dates = price_dates[:12]
    signal = np.linspace(-0.04, 0.04, len(stocks))
    parent_rows = []
    factor_rows = []
    for day_index, day in enumerate(base_dates):
        parent = rng.permutation(len(stocks)).astype(float)
        for stock_index, stock in enumerate(stocks):
            parent_rows.append((day, stock, parent[stock_index]))
            factor_rows.append(
                (day, stock, "incremental", signal[stock_index] + rng.normal(0.0, 0.001))
            )
            factor_rows.append((day, stock, "spanned", parent[stock_index]))

    parent_path = tmp_path / "parent.parquet"
    pd.DataFrame(
        parent_rows, columns=["date", "stock_code", "composite_value"]
    ).set_index(["date", "stock_code"]).to_parquet(parent_path)
    factor_db = tmp_path / "factors.duckdb"
    with duckdb.connect(str(factor_db)) as connection:
        connection.execute(
            "CREATE TABLE factor_values "
            "(date DATE, stock_code VARCHAR, factor_name VARCHAR, factor_value DOUBLE)"
        )
        connection.executemany("INSERT INTO factor_values VALUES (?, ?, ?, ?)", factor_rows)
    price_db = tmp_path / "prices.duckdb"
    with duckdb.connect(str(price_db)) as connection:
        seed_calendar(connection, "2020-01-01", "2020-02-15")
        connection.execute(
            "CREATE TABLE price_data_daily "
            "(date DATE, stock_code VARCHAR, close DOUBLE, factor DOUBLE)"
        )
        connection.executemany(
            "INSERT INTO price_data_daily VALUES (?, ?, ?, ?)",
            [
                (day, stock, float(np.exp(signal[stock_index] * day_index)), 1.0)
                for day_index, day in enumerate(price_dates)
                for stock_index, stock in enumerate(stocks)
            ],
        )

    job = {
        "schema_version": "algorithm_parent_factor_screen.v1",
        "pool_id": "wind_micro",
        "parent": {
            "parent_winner_id": "parent",
            "parent_run_id": "parent-run",
            "path": str(parent_path),
            "sha256": hashlib.sha256(parent_path.read_bytes()).hexdigest(),
        },
        "development": {"start_date": "2020-01-02", "end_date": price_dates[16].isoformat()},
        "target_period": 2,
        "min_stocks": 20,
        "database": {
            "factor_db_path": str(factor_db),
            "factor_table": "factor_values",
            "price_db_path": str(price_db),
            "price_table": "price_data_daily",
        },
        "candidates": [
            {"factor_id": "incremental", "source_hash": "a", "direction_by_year": {"2020": 1}},
            {"factor_id": "spanned", "source_hash": "b", "direction_by_year": {"2020": 1}},
        ],
    }
    job_path = tmp_path / "job.json"
    job_path.write_text(json.dumps(job), encoding="utf-8")
    return job_path, tmp_path / "evidence.json"


def test_parent_screen_finds_increment_and_exact_redundancy(tmp_path: Path) -> None:
    job_path, output_path = _screen_fixture(tmp_path)

    evidence = run_parent_factor_screen(job_path, output_path)

    factors = {item["factor_id"]: item for item in evidence["ranking"]}
    assert factors["incremental"]["classification"] == "incremental_candidate"
    assert factors["incremental"]["direction_adjusted_residual_rank_ic_mean"] > 0.9
    assert factors["spanned"]["classification"] == "redundant"
    assert factors["spanned"]["residual_rank_ic_mean"] == pytest.approx(0.0)
    assert json.loads(output_path.read_text()) == evidence


def test_parent_screen_rejects_changed_parent_score(tmp_path: Path) -> None:
    job_path, output_path = _screen_fixture(tmp_path)
    job = json.loads(job_path.read_text())
    job["parent"]["sha256"] = "changed"
    job_path.write_text(json.dumps(job), encoding="utf-8")

    with pytest.raises(ParentFactorScreenError, match="parent score hash mismatch"):
        run_parent_factor_screen(job_path, output_path)


def test_parent_screen_labels_align_to_calendar_across_suspensions_and_cutoff(tmp_path: Path) -> None:
    """C1/C3/C4 (I1/I2): missing suspended bars never shift forward like SQL LEAD()."""
    sessions = [d.date() for d in pd.bdate_range("2020-01-06", periods=10)]
    holiday = sessions[4]  # Mark a midweek holiday closed in the declared trading calendar.
    open_sessions = [d for d in sessions if d != holiday]
    suspended_days = set(open_sessions[3:6])  # 3-day suspension gap for SUSP
    price_db = tmp_path / "prices.duckdb"
    rows = []
    for idx, day in enumerate(open_sessions):
        rows.append((day, "CTRL", 10.0 * (1.1**idx), 1.0))
        if day not in suspended_days:
            rows.append((day, "SUSP", 20.0 * (1.05**idx), 2.0))
    # Future post-cutoff rows with extreme prices must never leak into labels (I1).
    post_cutoff = [d.date() for d in pd.bdate_range("2020-01-20", periods=3)]
    for day in post_cutoff:
        rows.append((day, "CTRL", 1e6, 1.0))
        rows.append((day, "SUSP", 1e6, 1.0))

    with duckdb.connect(str(price_db)) as conn:
        cal_days = pd.date_range("2020-01-01", "2020-01-31")
        cal = pd.DataFrame({
            "calendar_id": "LOCAL_A_SHARE_XSHG_CROSSCHECKED",
            "date": cal_days,
            "is_open": cal_days.isin(pd.DatetimeIndex(open_sessions + post_cutoff)),
        })
        conn.register("_cal", cal)
        conn.execute(
            "CREATE TABLE trading_calendar AS SELECT calendar_id, CAST(date AS DATE) date, is_open FROM _cal"
        )
        conn.execute("COMMENT ON TABLE trading_calendar IS 'synthetic_test_fixture'")
        conn.execute("CREATE TABLE price_data_daily (date DATE, stock_code VARCHAR, close DOUBLE, factor DOUBLE)")
        conn.executemany("INSERT INTO price_data_daily VALUES (?, ?, ?, ?)", rows)

    parent = pd.DataFrame([
        {"date": pd.Timestamp(day), "stock_code": stock, "parent_score": 1.0}
        for day in open_sessions
        for stock in ("CTRL", "SUSP")
    ])
    dev_end = open_sessions[-1].isoformat()
    fwd = _load_forward_returns(
        parent, price_db_path=price_db, price_table="price_data_daily", target_period=2, development_end=dev_end,
    )
    by_key = fwd.set_index(["date", "stock_code"])["forward_return"]

    # C4: CTRL has full sessions -> exact (1.1^2 - 1) for signals whose exit <= dev_end (open_sessions[:-3]).
    expected_ctrl_dates = [pd.Timestamp(d) for d in open_sessions[:-3]]
    assert [d for d, s in by_key.index if s == "CTRL"] == expected_ctrl_dates
    np.testing.assert_allclose(by_key.xs("CTRL", level="stock_code").to_numpy(), 1.1**2 - 1.0, atol=1e-12)

    # C1: SUSP signal on open_sessions[0] has entry=open_sessions[1] (valid) and exit=open_sessions[3] (suspended) -> omitted, NOT shifted!
    assert (pd.Timestamp(open_sessions[0]), "SUSP") not in by_key.index
    # SUSP signal on open_sessions[1] has entry=open_sessions[2] (valid) and exit=open_sessions[4] (suspended) -> omitted!
    assert (pd.Timestamp(open_sessions[1]), "SUSP") not in by_key.index
    # SUSP signal on open_sessions[5] has entry=open_sessions[6] and exit=open_sessions[8] (both open) -> valid!
    assert by_key.loc[(pd.Timestamp(open_sessions[5]), "SUSP")] == pytest.approx(1.05**2 - 1.0, abs=1e-12)

    # C3 (I1): deleting post-cutoff future rows gives bit-for-bit identical labels.
    with duckdb.connect(str(price_db)) as conn:
        conn.execute("DELETE FROM price_data_daily WHERE date > ?", [open_sessions[-1]])
    fwd_truncated = _load_forward_returns(
        parent, price_db_path=price_db, price_table="price_data_daily", target_period=2, development_end=dev_end,
    )
    pd.testing.assert_frame_equal(fwd, fwd_truncated, check_exact=True)


def _panel_rows(
    day: str,
    factor_values: list[float],
    parent_values: list[float],
    return_values: list[float],
    *,
    factor_id: str = "cand",
) -> list[dict[str, object]]:
    ts = pd.Timestamp(day)
    return [
        {
            "factor_id": factor_id,
            "date": ts,
            "stock_code": f"S{idx}",
            "factor_value": float(fv),
            "parent_score": float(pv),
            "forward_return": float(rv),
        }
        for idx, (fv, pv, rv) in enumerate(zip(factor_values, parent_values, return_values))
    ]


@pytest.mark.parametrize(
    ("case_id", "day2_factor", "day2_parent", "day2_return"),
    [
        ("constant_return", [1, 3, 2, 4], [1, 2, 3, 4], [5, 5, 5, 5]),
        ("constant_candidate", [7, 7, 7, 7], [1, 2, 3, 4], [1, 3, 2, 4]),
        ("constant_parent", [1, 3, 2, 4], [2, 2, 2, 2], [1, 3, 2, 4]),
        ("parent_collinear_return_pos", [1, 3, 2, 4], [1, 2, 3, 4], [10, 20, 30, 40]),
        ("parent_collinear_return_neg", [1, 3, 2, 4], [1, 2, 3, 4], [40, 30, 20, 10]),
        ("all_three_collinear", [1, 2, 3, 4], [1, 2, 3, 4], [1, 2, 3, 4]),
    ],
)
def test_partial_rank_ic_excludes_degenerate_undefined_days(
    case_id: str,
    day2_factor: list[float],
    day2_parent: list[float],
    day2_return: list[float],
) -> None:
    """NERE-3611 C1: degenerate undefined cross-sections emit NaN and never dilute valid_dates/mean."""
    frame = pd.DataFrame(
        _panel_rows("2020-01-02", [1, 3, 2, 4], [1, 2, 3, 4], [1, 3, 2, 4])
        + _panel_rows("2020-01-03", day2_factor, day2_parent, day2_return)
    )
    daily = _partial_rank_ic(frame, min_stocks=3)
    assert len(daily) == 2
    assert daily.loc[0, "residual_rank_ic"] == pytest.approx(1.0, abs=1e-12)
    assert not bool(daily.loc[0, "is_spanned"])
    assert np.isnan(daily.loc[1, "residual_rank_ic"]), case_id
    assert not bool(daily.loc[1, "is_spanned"]), case_id

    summary = summarize_screen_frame(
        frame,
        candidates=[{"factor_id": "cand", "source_hash": "h", "direction_by_year": {"2020": 1}}],
        target_period=1,
        min_stocks=3,
    )[0]
    assert summary["status"] == "computed"
    assert summary["classification"] == "incremental_candidate"
    assert summary["valid_dates"] == 1
    assert summary["spanned_dates"] == 0
    assert summary["residual_rank_ic_mean"] == pytest.approx(1.0, abs=1e-12)
    assert summary["direction_adjusted_residual_rank_ic_mean"] == pytest.approx(1.0, abs=1e-12)
    assert summary["annual"]["2020"]["valid_dates"] == 1


@pytest.mark.parametrize(
    ("case_id", "days", "expected_valid_dates", "expected_spanned_dates", "expected_mean", "expected_class"),
    [
        (
            "all_spanned_positive",
            [
                ("2020-01-02", [1, 2, 3, 4], [1, 2, 3, 4], [1, 3, 2, 4]),
                ("2020-01-03", [10, 20, 30, 40], [1, 2, 3, 4], [4, 1, 3, 2]),
            ],
            2,
            2,
            0.0,
            "redundant",
        ),
        (
            "all_spanned_negative_monotone",
            [
                ("2020-01-02", [-1, -2, -3, -4], [1, 2, 3, 4], [1, 3, 2, 4]),
                ("2020-01-03", [-10, -20, -30, -40], [1, 2, 3, 4], [4, 1, 3, 2]),
            ],
            2,
            2,
            0.0,
            "redundant",
        ),
        (
            "mixed_normal_spanned_and_degenerate",
            [
                ("2020-01-02", [1, 3, 2, 4], [1, 2, 3, 4], [1, 3, 2, 4]),
                ("2020-01-03", [1, 2, 3, 4], [1, 2, 3, 4], [1, 3, 2, 4]),
                ("2020-01-04", [1, 3, 2, 4], [1, 2, 3, 4], [5, 5, 5, 5]),
            ],
            2,
            1,
            0.5,
            "incremental_candidate",
        ),
    ],
)
def test_partial_rank_ic_preserves_spanned_redundancy_contract(
    case_id: str,
    days: list[tuple[str, list[float], list[float], list[float]]],
    expected_valid_dates: int,
    expected_spanned_dates: int,
    expected_mean: float,
    expected_class: str,
) -> None:
    """NERE-3611 C2: exact candidate-parent spanning with non-degenerate return keeps residual_rank_ic=0.0."""
    rows: list[dict[str, object]] = []
    for day, fv, pv, rv in days:
        rows.extend(_panel_rows(day, fv, pv, rv))
    frame = pd.DataFrame(rows)

    summary = summarize_screen_frame(
        frame,
        candidates=[{"factor_id": "cand", "source_hash": "h", "direction_by_year": {"2020": 1}}],
        target_period=1,
        min_stocks=3,
    )[0]
    assert summary["status"] == "computed", case_id
    assert summary["classification"] == expected_class, case_id
    assert summary["valid_dates"] == expected_valid_dates, case_id
    assert summary["spanned_dates"] == expected_spanned_dates, case_id
    assert summary["residual_rank_ic_mean"] == pytest.approx(expected_mean, abs=1e-12), case_id


@pytest.mark.parametrize(
    ("case_id", "fv", "pv", "rv"),
    [
        ("all_constant_return", [1, 3, 2, 4], [1, 2, 3, 4], [3, 3, 3, 3]),
        ("all_constant_candidate", [1, 1, 1, 1], [1, 2, 3, 4], [1, 3, 2, 4]),
        ("all_constant_parent", [1, 3, 2, 4], [0, 0, 0, 0], [1, 3, 2, 4]),
        ("all_parent_collinear_return", [1, 3, 2, 4], [1, 2, 3, 4], [2, 4, 6, 8]),
    ],
)
def test_partial_rank_ic_all_degenerate_days_return_unavailable(
    case_id: str,
    fv: list[float],
    pv: list[float],
    rv: list[float],
) -> None:
    """NERE-3611 C3: all-degenerate cross-sections yield all-NaN daily IC and unavailable summary."""
    frame = pd.DataFrame(
        _panel_rows("2020-01-02", fv, pv, rv) + _panel_rows("2020-01-03", fv, pv, rv)
    )
    daily = _partial_rank_ic(frame, min_stocks=3)
    assert daily["residual_rank_ic"].isna().all(), case_id

    summary = summarize_screen_frame(
        frame,
        candidates=[{"factor_id": "cand", "source_hash": "h", "direction_by_year": {"2020": 1}}],
        target_period=1,
        min_stocks=3,
    )[0]
    assert summary["status"] == "unavailable", case_id
    assert summary["reason"] == "no_direction_adjusted_residual_ic", case_id


@pytest.mark.parametrize("cutoff_day", ["2020-01-03", "2020-01-06"])
def test_partial_rank_ic_prefix_invariance_and_oracle_parity(cutoff_day: str) -> None:
    """NERE-3611 C4 (I1): truncating or mutating future degenerate/extreme days never changes t <= T1."""
    base_days = [
        ("2020-01-02", [1, 3, 2, 4, 5], [1, 2, 3, 4, 5], [1, 3, 2, 4, 5]),  # normal
        ("2020-01-03", [1, 2, 3, 4, 5], [1, 2, 3, 4, 5], [2, 5, 1, 4, 3]),  # spanned
        ("2020-01-06", [1, 3, 2, 4, 5], [1, 2, 3, 4, 5], [9, 9, 9, 9, 9]),  # constant return -> NaN
        ("2020-01-07", [5, 2, 4, 1, 3], [1, 2, 3, 4, 5], [3, 1, 5, 2, 4]),  # normal
        ("2020-01-08", [1, 3, 2, 4, 5], [1, 2, 3, 4, 5], [1, 2, 3, 4, 5]),  # r_py == 1 -> NaN
    ]
    full = pd.DataFrame([row for day, fv, pv, rv in base_days for row in _panel_rows(day, fv, pv, rv)])
    cutoff = pd.Timestamp(cutoff_day)

    full_daily = _partial_rank_ic(full, min_stocks=3)
    prefix_daily = _partial_rank_ic(full[full["date"] <= cutoff].copy(), min_stocks=3)
    pd.testing.assert_frame_equal(
        full_daily[full_daily["date"] <= cutoff].reset_index(drop=True),
        prefix_daily.reset_index(drop=True),
        check_exact=True,
    )

    # Mutate all t > cutoff to extreme/degenerate values and append extra degenerate future dates.
    mutated = full.copy()
    future_mask = mutated["date"] > cutoff
    mutated.loc[future_mask, "factor_value"] = 1e6
    mutated.loc[future_mask, "forward_return"] = -1e6
    mutated = pd.concat(
        [
            mutated,
            pd.DataFrame(_panel_rows("2020-01-09", [1, 3, 2, 4, 5], [1, 2, 3, 4, 5], [0, 0, 0, 0, 0])),
            pd.DataFrame(_panel_rows("2020-01-10", [1, 3, 2, 4, 5], [1, 2, 3, 4, 5], [1, 2, 3, 4, 5])),
        ],
        ignore_index=True,
    )
    mutated_daily = _partial_rank_ic(mutated, min_stocks=3)
    pd.testing.assert_frame_equal(
        full_daily[full_daily["date"] <= cutoff].reset_index(drop=True),
        mutated_daily[mutated_daily["date"] <= cutoff].reset_index(drop=True),
        check_exact=True,
    )

    # Differential check against explicit per-day OLS rank-residual correlation oracle.
    for _, day_row in full_daily.iterrows():
        sub = full[full["date"] == day_row["date"]]
        rx = sub["factor_value"].rank(method="average").to_numpy(dtype=float)
        rp = sub["parent_score"].rank(method="average").to_numpy(dtype=float)
        ry = sub["forward_return"].rank(method="average").to_numpy(dtype=float)
        rx -= rx.mean()
        rp -= rp.mean()
        ry -= ry.mean()
        xx, pp, yy = float(rx @ rx), float(rp @ rp), float(ry @ ry)
        if xx <= 0 or pp <= 0 or yy <= 0:
            expected = np.nan
        else:
            x_res = rx - (rx @ rp / pp) * rp
            y_res = ry - (ry @ rp / pp) * rp
            y_norm = float(y_res @ y_res)
            x_norm = float(x_res @ x_res)
            if y_norm <= 1e-12 * yy:
                expected = np.nan
            elif x_norm <= 1e-12 * xx:
                expected = 0.0
            else:
                expected = float((x_res @ y_res) / np.sqrt(x_norm * y_norm))
        if np.isnan(expected):
            assert np.isnan(day_row["residual_rank_ic"])
        else:
            assert day_row["residual_rank_ic"] == pytest.approx(expected, abs=1e-12)
