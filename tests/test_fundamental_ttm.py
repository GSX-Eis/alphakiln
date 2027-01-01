"""Spec-First PIT invariant, differential parity, and O(E+T) tests for ``factors._shared.fundamental_ttm.scan``."""
from __future__ import annotations

from datetime import date, datetime, timezone
import time

import numpy as np
import pandas as pd
import pytest

from factors._shared.fundamental_ttm import (
    compute_pit_ttm_panel,
    scan,
    scan_reference_as_of,
)

_OPERATIONS: tuple[str, ...] = ('single_quarter', 'cumulative', 'yoy', 'ttm')


def _utc(y: int, m: int, d: int, hour: int = 0, minute: int = 0, second: int = 0) -> pd.Timestamp:
    return pd.Timestamp(datetime(y, m, d, hour, minute, second, tzinfo=timezone.utc))


def _assert_matches_reference(
    events: pd.DataFrame,
    cutoffs: list[pd.Timestamp] | pd.DatetimeIndex,
    *,
    value_col: str,
    operation: str,
    **kwargs,
) -> pd.Series:
    got = scan(events, cutoffs, value_col, operation, **kwargs)
    expected = np.array(
        [
            scan_reference_as_of(events, as_of_utc=c, value_col=value_col, operation=operation, **kwargs)
            for c in cutoffs
        ],
        dtype=float,
    )
    assert got.dtype == float
    assert np.array_equal(np.isnan(got.to_numpy()), np.isnan(expected)), (
        f'NaN mask mismatch for {operation}: got={got.to_numpy()}, expected={expected}'
    )
    finite = ~np.isnan(expected)
    if np.any(finite):
        np.testing.assert_allclose(got.to_numpy()[finite], expected[finite], rtol=0.0, atol=1e-12)
    return got


# ---------------------------------------------------------------------------
# C1: I1 Prefix Invariance — TTM 50 -> 55 -> 54 with future 1_000_000 shock
# ---------------------------------------------------------------------------
def test_c1_i1_ttm_revision_sequence_and_future_million_shock() -> None:
    base_rows = [
        # Prior year anchors for Q3 2025 TTM: FY2024=40, Q3 2024=30 -> TTM(Q3 2025) = Q3_2025 + 40 - 30.
        ('000001.XSHE', date(2024, 9, 30), _utc(2024, 10, 28, 16, 0), 'v1', 30.0),
        ('000001.XSHE', date(2024, 12, 31), _utc(2025, 4, 25, 16, 0), 'v1', 40.0),
        # T1: initial Q3 2025 = 40 -> TTM = 50.
        ('000001.XSHE', date(2025, 9, 30), _utc(2025, 10, 28, 16, 0), 'v1', 40.0),
        # T2: revised Q3 2025 = 45 -> TTM = 55.
        ('000001.XSHE', date(2025, 9, 30), _utc(2026, 1, 8, 16, 0), 'v2', 45.0),
        # T3: FY 2025 announced = 54 -> TTM = 54.
        ('000001.XSHE', date(2025, 12, 31), _utc(2026, 4, 20, 16, 0), 'v1', 54.0),
    ]
    cols = ['instrument_id', 'report_date', 'available_at_utc', 'data_version', 'net_profit']
    full_events = pd.DataFrame(base_rows, columns=cols)

    t1 = _utc(2025, 11, 3, 7, 0)
    t2 = _utc(2026, 1, 9, 7, 0)
    t3 = _utc(2026, 4, 21, 7, 0)

    full_out = _assert_matches_reference(full_events, [t1, t2, t3], value_col='net_profit', operation='ttm')
    assert full_out.to_list() == pytest.approx([50.0, 55.0, 54.0])

    # Truncate events to <= T2 vs append 1_000_000 future revision after T2.
    truncated_events = full_events.loc[full_events['available_at_utc'] <= t2].reset_index(drop=True)
    shocked_events = pd.concat(
        [
            full_events,
            pd.DataFrame(
                [
                    ('000001.XSHE', date(2025, 9, 30), _utc(2026, 2, 1, 16, 0), 'v3', 1_000_000.0),
                    ('000001.XSHE', date(2025, 12, 31), _utc(2026, 4, 25, 16, 0), 'v2', 1_000_000.0),
                ],
                columns=cols,
            ),
        ],
        ignore_index=True,
    )

    prefix_cutoffs = [t1, t2]
    out_orig = scan(full_events, prefix_cutoffs, 'net_profit', 'ttm')
    out_trunc = scan(truncated_events, prefix_cutoffs, 'net_profit', 'ttm')
    out_shock = scan(shocked_events, prefix_cutoffs, 'net_profit', 'ttm')

    pd.testing.assert_series_equal(out_orig, out_trunc, check_exact=True)
    pd.testing.assert_series_equal(out_orig, out_shock, check_exact=True)
    assert out_orig.to_list() == [50.0, 55.0]


@pytest.mark.parametrize('mixed_col', ['available_at_utc', 'report_date'])
def test_c1_i1_mixed_date_formats_preserve_visible_prefix(mixed_col: str) -> None:
    events = pd.DataFrame(
        {
            'report_date': ['2025-06-30', '2025-03-31'],
            'available_at_utc': pd.to_datetime(['2025-07-01', '2025-04-01'], utc=True),
            'metric': [99.0, 10.0],
        }
    )
    if mixed_col == 'available_at_utc':
        events[mixed_col] = ['2025-07-01T00:00:00Z', '2025-04-01 00:00:00+00:00']
    else:
        events[mixed_col] = ['2025-06-30 00:00:00', '2025-03-31']
    cutoff = [pd.Timestamp('2025-05-01T00:00:00Z')]
    prefix = scan(events.iloc[1:], cutoff, 'metric', 'cumulative')
    assert prefix.tolist() == [10.0]
    pd.testing.assert_series_equal(
        scan(events, cutoff, 'metric', 'cumulative'),
        prefix,
        check_exact=True,
    )
    assert scan_reference_as_of(events.iloc[1:], as_of_utc=cutoff[0], value_col='metric', operation='cumulative') == 10.0
    assert scan_reference_as_of(events, as_of_utc=cutoff[0], value_col='metric', operation='cumulative') == 10.0


def test_r1_mixed_clock_retains_legacy_entry_points() -> None:
    from factors._shared.fundamental_ttm import compute_pit_ttm_as_of

    events = pd.DataFrame(
        {
            'instrument_id': ['SYNTH_A', 'SYNTH_A'],
            'report_date': [date(2025, 6, 30), date(2025, 3, 31)],
            'available_at_utc': ['2025-07-01T00:00:00Z', '2025-04-01 00:00:00+00:00'],
            'metric': [99.0, 10.0],
        }
    )
    cutoff = pd.Timestamp('2025-05-01T00:00:00Z')
    kwargs = dict(value_col='metric', instruments=['SYNTH_A'], period_kind='point')
    assert compute_pit_ttm_as_of(events, as_of_utc=cutoff, **kwargs).isna().all()
    assert compute_pit_ttm_panel(events, dates=[cutoff], **kwargs).isna().to_numpy().all()


# ---------------------------------------------------------------------------
# C2: I1 Older-Period Revision Local Refresh (Q2 2025 / FY 2024 / Q3 2024 / Q2 2024)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('operation', _OPERATIONS)
def test_c2_i1_older_period_revision_local_neighbor_refresh(operation: str) -> None:
    rows = [
        # 2024 full history
        ('000001.XSHE', date(2024, 3, 31), _utc(2024, 4, 25, 16, 0), 'v1', 10.0),
        ('000001.XSHE', date(2024, 6, 30), _utc(2024, 8, 25, 16, 0), 'v1', 25.0),
        ('000001.XSHE', date(2024, 9, 30), _utc(2024, 10, 25, 16, 0), 'v1', 45.0),   # sq Q3 2024 = 20
        ('000001.XSHE', date(2024, 12, 31), _utc(2025, 4, 25, 16, 0), 'v1', 70.0),
        # 2025 through Q3 (latest = Q3 2025)
        ('000001.XSHE', date(2025, 3, 31), _utc(2025, 4, 28, 16, 0), 'v1', 12.0),
        ('000001.XSHE', date(2025, 6, 30), _utc(2025, 8, 28, 16, 0), 'v1', 30.0),
        ('000001.XSHE', date(2025, 9, 30), _utc(2025, 10, 28, 16, 0), 'v1', 60.0),   # sq Q3 2025 = 30, yoy = 0.5, ttm = 85
        # t1: revise Q2 2025 (30 -> 35) => sq Q3 2025 = 25, yoy = (25-20)/20 = 0.25, ttm unchanged (85)
        ('000001.XSHE', date(2025, 6, 30), _utc(2025, 11, 10, 16, 0), 'v2', 35.0),
        # t2: revise FY 2024 (70 -> 80) => ttm = 60 + 80 - 45 = 95, sq/yoy unchanged
        ('000001.XSHE', date(2024, 12, 31), _utc(2025, 11, 20, 16, 0), 'v2', 80.0),
        # t3: revise Q3 2024 (45 -> 50) => sq Q3 2024 = 25, yoy = (25-25)/25 = 0.0, ttm = 60 + 80 - 50 = 90
        ('000001.XSHE', date(2024, 9, 30), _utc(2025, 12, 1, 16, 0), 'v2', 50.0),
        # t4: revise Q2 2024 (25 -> 40) => sq Q3 2024 = 10, yoy = (25-10)/10 = 1.5, ttm unchanged (90)
        ('000001.XSHE', date(2024, 6, 30), _utc(2025, 12, 10, 16, 0), 'v2', 40.0),
    ]
    events = pd.DataFrame(rows, columns=['instrument_id', 'report_date', 'available_at_utc', 'data_version', 'net_profit'])
    cutoffs = [
        _utc(2025, 11, 1, 7, 0),   # before t1
        _utc(2025, 11, 11, 7, 0),  # after t1 (Q2 2025 revised)
        _utc(2025, 11, 21, 7, 0),  # after t2 (FY 2024 revised)
        _utc(2025, 12, 2, 7, 0),   # after t3 (Q3 2024 revised)
        _utc(2025, 12, 11, 7, 0),  # after t4 (Q2 2024 revised)
    ]

    got = _assert_matches_reference(events, cutoffs, value_col='net_profit', operation=operation)
    expected_by_op = {
        'cumulative': [60.0, 60.0, 60.0, 60.0, 60.0],
        'single_quarter': [30.0, 25.0, 25.0, 25.0, 25.0],
        'yoy': [0.5, 0.25, 0.25, 0.0, 1.5],
        'ttm': [85.0, 85.0, 95.0, 90.0, 90.0],
    }
    np.testing.assert_allclose(got.to_numpy(), expected_by_op[operation], rtol=0.0, atol=1e-12)


# ---------------------------------------------------------------------------
# C3: Differential Parity — Randomized shuffled/revisions/missing/NaN/neg/zero base
# ---------------------------------------------------------------------------
def _build_randomized_event_stream(seed: int) -> tuple[pd.DataFrame, list[pd.Timestamp]]:
    rng = np.random.default_rng(seed)
    quarter_ends = [
        date(y, m, d)
        for y in range(2020, 2026)
        for (m, d) in ((3, 31), (6, 30), (9, 30), (12, 31))
    ]
    rows: list[tuple[object, ...]] = []
    for rd in quarter_ends:
        # Randomly omit some quarters to exercise missing-period NaN propagation.
        if rng.random() < 0.12:
            continue
        base_avail = pd.Timestamp(rd) + pd.Timedelta(days=int(rng.integers(-5, 45)))
        n_revs = int(rng.integers(1, 5))
        for rev in range(n_revs):
            avail = (base_avail + pd.Timedelta(days=int(rev * rng.integers(0, 40)))).tz_localize('UTC')
            roll = rng.random()
            if roll < 0.14:
                val = np.nan
            elif roll < 0.22:
                val = 0.0
            elif roll < 0.45:
                val = float(rng.choice([-40.0, -20.0, -10.0, 10.0, 20.0, 40.0]))
            else:
                val = float(np.round(rng.uniform(-50.0, 120.0), 3))
            rows.append(('000001.XSHE', rd, avail, f'v{rev}', val))
    # Add occasional non-standard report_date to verify parity on non-quarter-ends.
    if seed % 2 == 0:
        rows.append(('000001.XSHE', date(2023, 5, 15), _utc(2023, 6, 1, 0, 0), 'v0', 33.0))
    events = pd.DataFrame(rows, columns=['instrument_id', 'report_date', 'available_at_utc', 'data_version', 'metric'])
    events = events.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    cutoffs = list(pd.date_range('2020-03-20', '2026-04-01', freq='21D', tz='UTC'))
    return events, cutoffs


@pytest.mark.parametrize('seed', list(range(1, 11)))
@pytest.mark.parametrize('operation', _OPERATIONS)
def test_c3_differential_parity_randomized_events(seed: int, operation: str) -> None:
    events, cutoffs = _build_randomized_event_stream(seed)
    got_sorted = _assert_matches_reference(events, cutoffs, value_col='metric', operation=operation)

    # Unsorted cutoffs with duplicates must return values aligned to original cutoff order.
    rng = np.random.default_rng(seed + 1000)
    idx_perm = rng.permutation(len(cutoffs)).tolist()
    idx_perm = idx_perm + idx_perm[:3]
    unsorted_cutoffs = [cutoffs[i] for i in idx_perm]
    got_unsorted = scan(events, unsorted_cutoffs, 'metric', operation)
    expected_unsorted = got_sorted.to_numpy()[idx_perm]
    np.testing.assert_array_equal(np.isnan(got_unsorted.to_numpy()), np.isnan(expected_unsorted))
    finite = ~np.isnan(expected_unsorted)
    np.testing.assert_allclose(got_unsorted.to_numpy()[finite], expected_unsorted[finite], rtol=0.0, atol=1e-12)


def test_c3_ttm_matches_compute_pit_ttm_panel_and_yoy_zero_negative_base() -> None:
    rows = [
        # Negative base & zero base YoY cases + latest revised to NaN fallback
        ('000001.XSHE', date(2023, 3, 31), _utc(2023, 4, 25, 16, 0), 'v1', -10.0),
        ('000001.XSHE', date(2023, 6, 30), _utc(2023, 8, 25, 16, 0), 'v1', -10.0),  # sq Q2 2023 = 0.0
        ('000001.XSHE', date(2023, 9, 30), _utc(2023, 10, 25, 16, 0), 'v1', -30.0),  # sq Q3 2023 = -20.0
        ('000001.XSHE', date(2023, 12, 31), _utc(2024, 4, 20, 16, 0), 'v1', -25.0),
        ('000001.XSHE', date(2024, 3, 31), _utc(2024, 4, 28, 16, 0), 'v1', -5.0),    # yoy = (-5 - (-10))/10 = +0.5
        ('000001.XSHE', date(2024, 6, 30), _utc(2024, 8, 28, 16, 0), 'v1', 5.0),     # sq Q2 2024 = 10; base sq Q2 2023 = 0 -> NaN
        ('000001.XSHE', date(2024, 9, 30), _utc(2024, 10, 28, 16, 0), 'v1', 25.0),   # sq Q3 2024 = 20; yoy = (20-(-20))/20 = +2.0
        # Revise latest (Q3 2024) to NaN -> latest falls back to Q2 2024; then restore to 35.0
        ('000001.XSHE', date(2024, 9, 30), _utc(2024, 11, 10, 16, 0), 'v2', np.nan),
        ('000001.XSHE', date(2024, 9, 30), _utc(2024, 11, 20, 16, 0), 'v3', 35.0),
    ]
    events = pd.DataFrame(rows, columns=['instrument_id', 'report_date', 'available_at_utc', 'data_version', 'net_profit'])
    cutoffs = pd.DatetimeIndex(
        [
            _utc(2024, 5, 1, 7, 0),
            _utc(2024, 9, 1, 7, 0),
            _utc(2024, 11, 1, 7, 0),
            _utc(2024, 11, 12, 7, 0),  # Q3 2024 revised to NaN -> fallback to Q2 2024
            _utc(2024, 11, 25, 7, 0),  # Q3 2024 restored to 35.0
        ],
        name='timestamp_utc',
    )

    # YoY checks: negative base (+0.5, +2.0), zero base (NaN), NaN fallback (NaN because Q2 2023 sq == 0), restore (+2.5)
    yoy = _assert_matches_reference(events, cutoffs, value_col='net_profit', operation='yoy')
    assert yoy.iloc[0] == pytest.approx(0.5)
    assert np.isnan(yoy.iloc[1])
    assert yoy.iloc[2] == pytest.approx(2.0)
    assert np.isnan(yoy.iloc[3])
    assert yoy.iloc[4] == pytest.approx(2.5)

    # TTM matches compute_pit_ttm_panel 100%
    ttm_scan = _assert_matches_reference(events, cutoffs, value_col='net_profit', operation='ttm')
    ttm_panel = compute_pit_ttm_panel(events, dates=cutoffs, instruments=['000001.XSHE'], value_col='net_profit')['000001.XSHE']
    np.testing.assert_array_equal(np.isnan(ttm_scan.to_numpy()), np.isnan(ttm_panel.to_numpy()))
    np.testing.assert_allclose(ttm_scan.to_numpy(), ttm_panel.to_numpy(), rtol=0.0, atol=1e-12)


def test_c3_reference_ignores_duplicate_row_labels() -> None:
    events = pd.DataFrame(
        {
            'report_date': [date(2025, 3, 31), date(2025, 6, 30)],
            'available_at_utc': pd.to_datetime(['2025-04-01', '2025-07-01'], utc=True),
            'metric': [10.0, 99.0],
        },
        index=[7, 7],
    )
    cutoff = pd.Timestamp('2025-05-01T00:00:00Z')
    assert scan_reference_as_of(events, as_of_utc=cutoff, value_col='metric', operation='cumulative') == 10.0
    assert scan(events, [cutoff], 'metric', 'cumulative').tolist() == [10.0]


# ---------------------------------------------------------------------------
# C4: I2 Published Clock (Friday pub_date, announced_at_utc precedence) + Dual Constraint
# ---------------------------------------------------------------------------
def test_c4_i2_published_clock_announced_precedence_and_dual_causality() -> None:
    # 1) Friday pub_date=2026-01-09 (DATE precision): visible 2026-01-10 00:00 CST (2026-01-09 16:00 UTC).
    #    Invisible at Friday close 15:00 CST (07:00 UTC), visible at Monday open 09:30 CST (01:30 UTC).
    events_pub = pd.DataFrame(
        {
            'instrument_id': ['000001.XSHE'],
            'report_date': [date(2025, 12, 31)],
            'pub_date': [date(2026, 1, 9)],
            'net_profit': [100.0],
        }
    )
    cutoffs_pub = [
        _utc(2026, 1, 9, 7, 0),    # Fri 15:00 CST (close)
        _utc(2026, 1, 9, 15, 59, 59),  # Fri 23:59:59 CST
        _utc(2026, 1, 9, 16, 0, 0),    # Sat 00:00:00 CST
        _utc(2026, 1, 12, 1, 30),  # Mon 09:30 CST (open)
    ]
    out_pub = _assert_matches_reference(events_pub, cutoffs_pub, value_col='net_profit', operation='cumulative')
    assert np.isnan(out_pub.iloc[0])
    assert np.isnan(out_pub.iloc[1])
    assert out_pub.iloc[2] == pytest.approx(100.0)
    assert out_pub.iloc[3] == pytest.approx(100.0)

    # 2) announced_at_utc takes precedence over date-precision pub_date.
    events_ann = pd.DataFrame(
        {
            'instrument_id': ['000001.XSHE', '000001.XSHE'],
            'report_date': [date(2025, 9, 30), date(2025, 12, 31)],
            'pub_date': [date(2025, 10, 28), date(2026, 1, 9)],
            'announced_at_utc': [pd.NaT, _utc(2026, 1, 9, 2, 0)],  # Fri 10:00 CST
            'net_profit': [80.0, 120.0],
        }
    )
    cutoffs_ann = [
        _utc(2026, 1, 9, 1, 59, 59),  # Fri 09:59:59 CST -> only Q3 visible
        _utc(2026, 1, 9, 2, 0, 0),    # Fri 10:00:00 CST -> FY visible via announced_at_utc
        _utc(2026, 1, 9, 7, 0, 0),    # Fri 15:00:00 CST -> FY visible
    ]
    out_ann = _assert_matches_reference(events_ann, cutoffs_ann, value_col='net_profit', operation='cumulative')
    assert out_ann.to_list() == pytest.approx([80.0, 120.0, 120.0])

    # 3) Dual causality: available_at_utc <= cutoff but report_date > local_day(cutoff) must stay invisible.
    events_dual = pd.DataFrame(
        {
            'instrument_id': ['000001.XSHE'],
            'report_date': [date(2025, 9, 30)],
            'available_at_utc': [_utc(2025, 9, 25, 0, 0)],
            'net_profit': [55.0],
        }
    )
    cutoffs_dual = [
        _utc(2025, 9, 29, 7, 0, 0),     # 2025-09-29 15:00 CST (local_day < 2025-09-30)
        _utc(2025, 9, 29, 15, 59, 59),  # 2025-09-29 23:59:59 CST
        _utc(2025, 9, 29, 16, 0, 0),    # 2025-09-30 00:00:00 CST (local_day == 2025-09-30)
    ]
    out_dual = _assert_matches_reference(events_dual, cutoffs_dual, value_col='net_profit', operation='cumulative')
    assert np.isnan(out_dual.iloc[0])
    assert np.isnan(out_dual.iloc[1])
    assert out_dual.iloc[2] == pytest.approx(55.0)


def test_c4_midnight_fold_preserves_visibility_boundary() -> None:
    # America/Havana fall-back fold at 2025-11-02 00:00 (first valid UTC instant is 04:00Z)
    # and spring-forward gap at 2025-03-09 00:00 (first valid UTC instant is 05:00Z).
    events = pd.DataFrame(
        {
            'report_date': [date(2025, 11, 2)],
            'available_at_utc': [pd.Timestamp('2025-11-01T00:00:00Z')],
            'metric': [10.0],
        }
    )
    cutoffs = pd.to_datetime(['2025-11-02T03:59:59Z', '2025-11-02T04:00:00Z'])
    kwargs = {'timezone': 'America/Havana'}
    assert scan(events, cutoffs[:1], 'metric', 'cumulative', **kwargs).isna().all()
    got = _assert_matches_reference(events, cutoffs, value_col='metric', operation='cumulative', **kwargs)
    np.testing.assert_allclose(got.to_numpy(), [np.nan, 10.0], equal_nan=True)

    spring_events = pd.DataFrame(
        {
            'report_date': [date(2025, 3, 9)],
            'available_at_utc': [pd.Timestamp('2025-03-08T00:00:00Z')],
            'metric': [20.0],
        }
    )
    spring_cutoffs = pd.to_datetime(['2025-03-09T04:59:59Z', '2025-03-09T05:00:00Z'])
    got_spring = _assert_matches_reference(spring_events, spring_cutoffs, value_col='metric', operation='cumulative', **kwargs)
    np.testing.assert_allclose(got_spring.to_numpy(), [np.nan, 20.0], equal_nan=True)


# ---------------------------------------------------------------------------
# C5: I4 Missing History/Quarters, Conflict Isolation, and Fail-Closed Validation
# ---------------------------------------------------------------------------
def test_c5_i4_missing_history_and_missing_middle_quarter_nan() -> None:
    # Start of history with missing prior year, plus Q2 2025 missing Q1 2025.
    events = pd.DataFrame(
        {
            'report_date': [date(2024, 3, 31), date(2024, 12, 31), date(2025, 6, 30)],
            'available_at_utc': [_utc(2024, 4, 25, 16, 0), _utc(2025, 4, 25, 16, 0), _utc(2025, 8, 25, 16, 0)],
            'net_profit': [10.0, 40.0, 22.0],
        }
    )
    cutoffs = [_utc(2024, 5, 1, 7, 0), _utc(2025, 5, 1, 7, 0), _utc(2025, 9, 1, 7, 0)]

    cum = _assert_matches_reference(events, cutoffs, value_col='net_profit', operation='cumulative')
    sq = _assert_matches_reference(events, cutoffs, value_col='net_profit', operation='single_quarter')
    yoy = _assert_matches_reference(events, cutoffs, value_col='net_profit', operation='yoy')
    ttm = _assert_matches_reference(events, cutoffs, value_col='net_profit', operation='ttm')

    assert cum.to_list() == pytest.approx([10.0, 40.0, 22.0])
    assert sq.iloc[0] == pytest.approx(10.0) and np.isnan(sq.iloc[1]) and np.isnan(sq.iloc[2])
    assert yoy.isna().all()
    assert np.isnan(ttm.iloc[0]) and ttm.iloc[1] == pytest.approx(40.0) and np.isnan(ttm.iloc[2])


@pytest.mark.parametrize(
    'val_a,val_b',
    [
        (10.0, 12.0),
        (10.0, np.nan),
        (np.nan, 10.0),
    ],
)
def test_c5_same_instant_conflict_visible_vs_future_prefix(val_a: float, val_b: float) -> None:
    events = pd.DataFrame(
        {
            'instrument_id': ['000001.XSHE'] * 3,
            'report_date': [date(2025, 12, 31), date(2025, 12, 31), date(2025, 12, 31)],
            'available_at_utc': [_utc(2026, 1, 5, 16, 0), _utc(2026, 1, 10, 16, 0), _utc(2026, 1, 10, 16, 0)],
            'data_version': ['v1', 'v2', 'v2'],
            'net_profit': [50.0, val_a, val_b],
        }
    )
    # Prefix cutoff BEFORE conflict -> must succeed without failing on future conflict!
    prefix_out = scan(events, [_utc(2026, 1, 6, 7, 0)], 'net_profit', 'cumulative')
    assert prefix_out.to_list() == pytest.approx([50.0])

    # Cutoff AT/AFTER conflict -> must Fail-Closed raise ValueError.
    with pytest.raises(ValueError, match='Ambiguous PIT revision'):
        scan(events, [_utc(2026, 1, 6, 7, 0), _utc(2026, 1, 11, 7, 0)], 'net_profit', 'cumulative')


def test_c5_exact_duplicate_and_fail_closed_input_validation() -> None:
    # Exact identical duplicate (same finite value or both NaN) is idempotent, not a conflict.
    dup_events = pd.DataFrame(
        {
            'instrument_id': ['000001.XSHE'] * 4,
            'report_date': [date(2025, 12, 31)] * 4,
            'available_at_utc': [_utc(2026, 1, 5, 16, 0)] * 2 + [_utc(2026, 1, 10, 16, 0)] * 2,
            'data_version': ['v1', 'v1', 'v2', 'v2'],
            'net_profit': [50.0, 50.0, np.nan, np.nan],
        }
    )
    out = _assert_matches_reference(
        dup_events,
        [_utc(2026, 1, 6, 7, 0), _utc(2026, 1, 11, 7, 0)],
        value_col='net_profit',
        operation='cumulative',
    )
    assert out.iloc[0] == pytest.approx(50.0) and np.isnan(out.iloc[1])

    # Multi-instrument events -> Fail-Closed ValueError.
    multi = pd.DataFrame(
        {
            'instrument_id': ['000001.XSHE', '000002.XSHE'],
            'report_date': [date(2025, 12, 31), date(2025, 12, 31)],
            'available_at_utc': [_utc(2026, 1, 5, 16, 0), _utc(2026, 1, 5, 16, 0)],
            'net_profit': [10.0, 20.0],
        }
    )
    with pytest.raises(ValueError, match='single-instrument'):
        scan(multi, [_utc(2026, 1, 6, 7, 0)], 'net_profit', 'ttm')

    # Invalid operation -> ValueError.
    with pytest.raises(ValueError, match='Unsupported operation'):
        scan(pd.DataFrame(), [], 'net_profit', 'invalid_op')

    # Naive cutoffs (DatetimeIndex or sequence) and NaT -> ValueError.
    with pytest.raises(ValueError, match='timezone-aware'):
        scan(pd.DataFrame(), [pd.Timestamp('2026-01-08')], 'net_profit', 'ttm')
    with pytest.raises(ValueError, match='timezone-aware'):
        scan(pd.DataFrame(), pd.DatetimeIndex(['2026-01-08']), 'net_profit', 'ttm')
    with pytest.raises(ValueError, match='NaT|timezone-aware'):
        scan(pd.DataFrame(), pd.DatetimeIndex([_utc(2026, 1, 8, 7, 0), pd.NaT]), 'net_profit', 'ttm')

    # Empty cutoffs -> empty float Series with preserved/default index name.
    empty_default = scan(pd.DataFrame(), [], 'net_profit', 'ttm')
    assert empty_default.empty and empty_default.dtype == float and empty_default.index.name == 'timestamp_utc'
    empty_named = scan(pd.DataFrame(), pd.DatetimeIndex([], tz='UTC', name='custom_ts'), 'net_profit', 'ttm')
    assert empty_named.empty and empty_named.dtype == float and empty_named.index.name == 'custom_ts'


@pytest.mark.parametrize('as_index', [False, True])
def test_c5_rejects_non_utc_cutoffs(as_index: bool) -> None:
    cutoffs: list[pd.Timestamp] | pd.DatetimeIndex = [pd.Timestamp('2025-05-01T08:00:00+08:00')]
    if as_index:
        cutoffs = pd.DatetimeIndex(cutoffs)
    with pytest.raises(ValueError, match='UTC'):
        scan(pd.DataFrame(), cutoffs, 'metric', 'cumulative')
    with pytest.raises(ValueError, match='UTC'):
        scan_reference_as_of(pd.DataFrame(), as_of_utc=pd.Timestamp('2025-05-01T08:00:00+08:00'), value_col='metric', operation='cumulative')


# ---------------------------------------------------------------------------
# C6: O(E+T) 20-Year Scaling & Performance Verification (80 quarters + revisions, ~5,000 cutoffs)
# ---------------------------------------------------------------------------
def test_c6_20y_5000_cutoffs_scaling_and_sampled_parity() -> None:
    rng = np.random.default_rng(3855)
    rows: list[tuple[object, ...]] = []
    for y in range(2005, 2025):
        ytd = 0.0
        for m, d in ((3, 31), (6, 30), (9, 30), (12, 31)):
            ytd += float(rng.uniform(5.0, 25.0))
            rd = date(y, m, d)
            pub1 = pd.Timestamp(rd) + pd.Timedelta(days=28)
            rows.append(('000001.XSHE', rd, pub1.tz_localize('UTC'), 'v1', ytd))
            if rng.random() < 0.5:
                pub2 = pub1 + pd.Timedelta(days=60)
                rows.append(('000001.XSHE', rd, pub2.tz_localize('UTC'), 'v2', ytd + float(rng.uniform(-2.0, 3.0))))
    events = pd.DataFrame(rows, columns=['instrument_id', 'report_date', 'available_at_utc', 'data_version', 'net_profit'])
    cutoffs = pd.bdate_range('2005-01-03', periods=5000, tz='UTC')
    sample_positions = [0, 10, 100, 260, 520, 1250, 2500, 3750, 4999]

    for op in _OPERATIONS:
        t0 = time.perf_counter()
        out = scan(events, cutoffs, 'net_profit', op)
        elapsed = time.perf_counter() - t0
        assert elapsed < 1.0, f'scan({op}) took {elapsed:.3f}s on 20y/5000 cutoffs (budget < 1.0s)'
        assert len(out) == 5000

        for pos in sample_positions:
            ref = scan_reference_as_of(events, as_of_utc=cutoffs[pos], value_col='net_profit', operation=op)
            val = out.iloc[pos]
            if np.isnan(ref):
                assert np.isnan(val)
            else:
                assert val == pytest.approx(ref, rel=0.0, abs=1e-12)


def test_c6_ordered_input_skips_event_sort_and_uses_linear_period_frontier(monkeypatch: pytest.MonkeyPatch) -> None:
    from factors._shared.fundamental_ttm import _PitScanState

    cutoffs = pd.date_range('2025-04-01', periods=3, tz='UTC')
    events = pd.DataFrame(
        {
            'report_date': cutoffs.date,
            'available_at_utc': cutoffs,
            'metric': [1.0, 2.0, 3.0],
        }
    )

    def reject_sort(*args, **kwargs):
        pytest.fail('ordered events must take the no-sort scan path')

    monkeypatch.setattr(pd.DataFrame, 'sort_values', reject_sort)
    assert scan(events, cutoffs, 'metric', 'cumulative').tolist() == [1.0, 2.0, 3.0]

    # Increasing periods stay strictly on the O(1) scalar frontier (zero heap initialization).
    state = _PitScanState('cumulative')
    for idx in range(512):
        y, q = divmod(idx, 4)
        m, d = ((3, 31), (6, 30), (9, 30), (12, 31))[q]
        state.apply((2000 + y, m, d), (idx,), float(idx + 1))
    assert state.max_heap is None and not state.latest_dirty
    assert state.current_value() == 512.0
    # Rolling back latest to NaN lazily initializes max_heap and falls back accurately.
    state.apply((2000 + 511 // 4, 12, 31), (9999,), float('nan'))
    assert state.current_value() == 511.0
    assert state.max_heap is not None and not state.latest_dirty
    # Clearing all valid periods resets back to the zero-heap fast path.
    st_clear = _PitScanState('cumulative')
    st_clear.apply((2025, 3, 31), (1,), 10.0)
    st_clear.apply((2025, 3, 31), (2,), float('nan'))
    assert np.isnan(st_clear.current_value()) and st_clear.max_heap is None and not st_clear.in_heap
    st_clear.apply((2025, 6, 30), (3,), 20.0)
    assert st_clear.current_value() == 20.0 and st_clear.max_heap is None


def test_c6_ordered_publications_with_late_periods(monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import Mock

    from factors._shared import fundamental_ttm as mod

    events = pd.DataFrame(
        {
            'report_date': ['2025-09-30', '2025-06-30', '2024-12-31', '2024-09-30'],
            'available_at_utc': pd.to_datetime(
                [
                    '2025-10-28T16:00Z',
                    '2025-11-10T16:00Z',
                    '2025-11-20T16:00Z',
                    '2025-12-01T16:00Z',
                ]
            ),
            'metric': [60.0, 35.0, 80.0, 50.0],
        }
    )
    cutoffs = pd.to_datetime(
        [
            '2025-11-01T07:00Z',
            '2025-11-11T07:00Z',
            '2025-11-21T07:00Z',
            '2025-12-02T07:00Z',
        ]
    )
    push = Mock(wraps=mod.heapq.heappush)
    monkeypatch.setattr(mod.heapq, 'heappush', push)
    assert scan(events, cutoffs, 'metric', 'cumulative').tolist() == [60.0] * 4
    push.assert_not_called()


@pytest.mark.parametrize('operation', _OPERATIONS)
def test_c6_same_cutoff_latest_nan_followed_by_older_period_and_multi_fallback(operation: str) -> None:
    # Exercises latest_dirty boundary:
    # - t1: latest Q3 2025 revised to NaN, followed at the SAME cutoff by older Q1 2025 arrival (must resolve to Q2 2025, not Q1 2025).
    # - t2: Q2 2025 also revised to NaN (falls back to Q1 2025).
    # - t3: Q1 2025 revised to NaN (falls back to FY 2024).
    # - t4: FY 2025 arrives cleanly after multi-step fallback.
    rows = [
        ('000001.XSHE', date(2024, 3, 31), _utc(2024, 4, 25, 16, 0), 'v1', 10.0),
        ('000001.XSHE', date(2024, 6, 30), _utc(2024, 8, 25, 16, 0), 'v1', 25.0),
        ('000001.XSHE', date(2024, 9, 30), _utc(2024, 10, 25, 16, 0), 'v1', 45.0),
        ('000001.XSHE', date(2024, 12, 31), _utc(2025, 4, 25, 16, 0), 'v1', 70.0),
        ('000001.XSHE', date(2025, 6, 30), _utc(2025, 8, 28, 16, 0), 'v1', 30.0),
        ('000001.XSHE', date(2025, 9, 30), _utc(2025, 10, 28, 16, 0), 'v1', 60.0),
        # Same cutoff t1: Q3 2025 -> NaN followed by older Q1 2025 arriving valid
        ('000001.XSHE', date(2025, 9, 30), _utc(2025, 11, 10, 16, 0), 'v2', np.nan),
        ('000001.XSHE', date(2025, 3, 31), _utc(2025, 11, 10, 16, 1), 'v1', 12.0),
        # t2: Q2 2025 -> NaN (latest falls back to Q1 2025)
        ('000001.XSHE', date(2025, 6, 30), _utc(2025, 11, 20, 16, 0), 'v2', np.nan),
        # t3: Q1 2025 -> NaN (latest falls back to FY 2024)
        ('000001.XSHE', date(2025, 3, 31), _utc(2025, 12, 1, 16, 0), 'v2', np.nan),
        # t4: FY 2025 arrives cleanly
        ('000001.XSHE', date(2025, 12, 31), _utc(2026, 4, 25, 16, 0), 'v1', 90.0),
    ]
    events = pd.DataFrame(rows, columns=['instrument_id', 'report_date', 'available_at_utc', 'data_version', 'net_profit'])
    cutoffs = [
        _utc(2025, 11, 1, 7, 0),
        _utc(2025, 11, 11, 7, 0),
        _utc(2025, 11, 21, 7, 0),
        _utc(2025, 12, 2, 7, 0),
        _utc(2026, 4, 26, 7, 0),
    ]
    got = _assert_matches_reference(events, cutoffs, value_col='net_profit', operation=operation)
    if operation == 'cumulative':
        assert got.to_list() == pytest.approx([60.0, 30.0, 12.0, 70.0, 90.0])


@pytest.mark.parametrize('n_append', [16, 64])
def test_c6_post_nan_rollback_ordered_appends_trigger_zero_heappush(
    n_append: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NERE-3877 (Opus B2): ordered appends after single NaN rollback recovery must not call heapq.heappush."""
    from unittest.mock import Mock

    from factors._shared import fundamental_ttm as mod

    quarter_ends = ((3, 31), (6, 30), (9, 30), (12, 31))
    rows: list[tuple[object, ...]] = [
        ('000001.XSHE', date(2005, 3, 31), _utc(2005, 4, 20, 16, 0), 'v1', 10.0),
        ('000001.XSHE', date(2005, 6, 30), _utc(2005, 8, 20, 16, 0), 'v1', 20.0),
        # Roll back latest period (2005-06-30) to NaN; next cutoff triggers heapify fallback.
        ('000001.XSHE', date(2005, 6, 30), _utc(2005, 9, 1, 16, 0), 'v2', np.nan),
    ]
    cutoffs: list[pd.Timestamp] = [
        _utc(2005, 4, 21, 7, 0),
        _utc(2005, 8, 21, 7, 0),
        _utc(2005, 9, 2, 7, 0),
    ]
    for step in range(n_append):
        idx = step + 2  # starts at 2005-09-30
        y_off, q = divmod(idx, 4)
        m, d = quarter_ends[q]
        rd = date(2005 + y_off, m, d)
        avail = pd.Timestamp(rd, tz='UTC') + pd.Timedelta(days=20)
        rows.append(('000001.XSHE', rd, avail, 'v1', float(30 + step)))
        cutoffs.append(avail + pd.Timedelta(days=1))

    events = pd.DataFrame(rows, columns=['instrument_id', 'report_date', 'available_at_utc', 'data_version', 'metric'])
    push = Mock(wraps=mod.heapq.heappush)
    heapify = Mock(wraps=mod.heapq.heapify)
    monkeypatch.setattr(mod.heapq, 'heappush', push)
    monkeypatch.setattr(mod.heapq, 'heapify', heapify)

    got = _assert_matches_reference(events, cutoffs, value_col='metric', operation='cumulative')
    assert heapify.call_count == 1
    assert push.call_count == 0
    assert got.iloc[:3].to_list() == pytest.approx([10.0, 20.0, 10.0])
    assert got.iloc[3:].to_list() == pytest.approx([float(30 + step) for step in range(n_append)])


@pytest.mark.parametrize('operation', _OPERATIONS)
def test_c6_pending_heap_flushes_on_second_rollback_and_restored_pending_period(operation: str) -> None:
    """NERE-3877: pending_heap flushes on a second rollback and cleanly re-tracks a previously discarded pending period."""
    rows = [
        # Phase 1: two valid periods, then rollback latest (Q2 2024) to NaN -> initializes max_heap.
        ('000001.XSHE', date(2024, 3, 31), _utc(2024, 4, 25, 16, 0), 'v1', 10.0),
        ('000001.XSHE', date(2024, 6, 30), _utc(2024, 8, 25, 16, 0), 'v1', 25.0),
        ('000001.XSHE', date(2024, 6, 30), _utc(2024, 9, 10, 16, 0), 'v2', np.nan),
        # Phase 2: append multiple newer periods (queued into pending_heap with 0 heappush).
        ('000001.XSHE', date(2024, 9, 30), _utc(2024, 10, 25, 16, 0), 'v1', 45.0),
        ('000001.XSHE', date(2024, 12, 31), _utc(2025, 4, 20, 16, 0), 'v1', 70.0),
        ('000001.XSHE', date(2025, 3, 31), _utc(2025, 4, 28, 16, 0), 'v1', 12.0),
        ('000001.XSHE', date(2025, 6, 30), _utc(2025, 8, 28, 16, 0), 'v1', 30.0),
        # Phase 3: second rollback on latest (Q2 2025 -> NaN) flushes pending_heap & discards Q2 2025 from in_heap.
        ('000001.XSHE', date(2025, 6, 30), _utc(2025, 9, 15, 16, 0), 'v2', np.nan),
        # Phase 4: restore Q2 2025, append Q3 2025, then roll back Q3 2025 -> must fall back to restored Q2 2025 (35.0).
        ('000001.XSHE', date(2025, 6, 30), _utc(2025, 10, 5, 16, 0), 'v3', 35.0),
        ('000001.XSHE', date(2025, 9, 30), _utc(2025, 10, 28, 16, 0), 'v1', 60.0),
        ('000001.XSHE', date(2025, 9, 30), _utc(2025, 11, 10, 16, 0), 'v2', np.nan),
    ]
    events = pd.DataFrame(rows, columns=['instrument_id', 'report_date', 'available_at_utc', 'data_version', 'net_profit'])
    cutoffs = [
        _utc(2024, 4, 26, 7, 0),
        _utc(2024, 8, 26, 7, 0),
        _utc(2024, 9, 11, 7, 0),
        _utc(2024, 10, 26, 7, 0),
        _utc(2025, 4, 21, 7, 0),
        _utc(2025, 4, 29, 7, 0),
        _utc(2025, 8, 29, 7, 0),
        _utc(2025, 9, 16, 7, 0),
        _utc(2025, 10, 6, 7, 0),
        _utc(2025, 10, 29, 7, 0),
        _utc(2025, 11, 11, 7, 0),
    ]
    got = _assert_matches_reference(events, cutoffs, value_col='net_profit', operation=operation)
    if operation == 'cumulative':
        assert got.to_list() == pytest.approx([10.0, 25.0, 10.0, 45.0, 70.0, 12.0, 30.0, 12.0, 35.0, 60.0, 35.0])


# ---------------------------------------------------------------------------
# Causal Gate Cache Fingerprinting Regression Guard (NERE-3867)
# ---------------------------------------------------------------------------
def test_module_globals_deterministically_fingerprintable_for_causal_gate_cache() -> None:
    """NERE-3867: all non-dunder globals in fundamental_ttm (incl. _PitScanState) must fingerprint deterministically."""
    from backtest_and_analysis.evaluation import causal_gate_cache as cgc
    from factors._shared import fundamental_ttm as mod

    non_dunder = {
        name: value
        for name, value in vars(mod).items()
        if name == '__getattr__' or not (name.startswith('__') and name.endswith('__'))
    }
    assert '_PitScanState' in non_dunder

    fp_first = cgc._LiveFingerprinter(None, {})
    fp_second = cgc._LiveFingerprinter(None, {})
    fingerprints_first = {name: fp_first.fingerprint(value) for name, value in non_dunder.items()}
    fingerprints_second = {name: fp_second.fingerprint(value) for name, value in non_dunder.items()}

    assert fingerprints_first == fingerprints_second
    assert fingerprints_first['_PitScanState'][0] == 'local_type'
