import ast
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


@pytest.mark.parametrize('pit', [False, True])
def test_large_price_fetch_preserves_api_batches_fields_and_pit(monkeypatch, pit):
    import utils.jq_factor_adapter as module

    monkeypatch.setattr(module, 'EXTERNAL_PIT_MODE', None)
    days = pd.bdate_range('2021-01-04', periods=120)
    offsets = np.r_[np.arange(575, 695, 5), np.arange(785, 905, 5)]
    times = np.repeat(days.to_numpy(), 48) + np.tile(offsets, len(days)).astype('timedelta64[m]')
    stocks = [f'S{index:02}' for index in reversed(range(36))]
    raw = pd.DataFrame(dict(date=np.repeat(times, len(stocks)),
        code=np.tile(stocks, len(times)), open=10., close=11.))
    raw.loc[raw.index[::53], 'close'] = np.nan
    calls = []

    def make_adapter():
        def api(**kwargs):
            calls.append(tuple(kwargs['security']))
            return (raw.loc[raw.code.isin(kwargs['security']), ['date', 'code'] + kwargs['fields']]
                    .sort_values(['date', 'code']).reset_index(drop=True))

        adapter = module.JQFactorAdapter({}, freq='5m', window=5760,
            get_price_func=api, strict=True, pit_mode='research')
        adapter._probed = True
        adapter.pit_enabled = pit

        def factors(securities, start, end):
            dates = np.repeat(days.to_numpy(), len(securities))
            codes = np.tile(securities, len(days))
            return pd.DataFrame(dict(date=dates, code=codes,
                factor=(np.asarray([int(code[1:]) + 1 for code in codes])
                        * np.where(pd.DatetimeIndex(dates).day > 15, 2., 1.))))

        adapter._fetch_factor_separately = factors
        return adapter

    fields = ['open', 'close', 'factor'] if pit else ['open', 'close']
    original = make_adapter()._fetch_price_unbatched(stocks, '2022-01-04', fields)
    original_calls = list(calls)
    calls.clear()
    bounded = make_adapter().fetch_price(stocks, '2022-01-04', fields)
    pd.testing.assert_frame_equal(original, bounded, check_exact=True)
    assert calls == original_calls
    assert len(bounded) == len(raw) and not bounded.duplicated(['date', 'code']).any()


@pytest.mark.parametrize('frequency,expanding,fields', [
    ('daily', False, ['close']), ('5m', True, ['close']), ('5m', False, ['custom_field'])])
def test_unrelated_price_fetch_paths_keep_the_original_call(frequency, expanding, fields):
    from utils.jq_factor_adapter import JQFactorAdapter, bounded_price_fetch

    adapter = JQFactorAdapter({}, freq=frequency, window=10000)
    adapter.use_expanding_window = expanding
    stocks = ['A', 'B'] * 20
    sentinel = object()
    calls = []

    def fetch_one(securities, end, requested):
        calls.append((securities, end, requested))
        return sentinel

    assert bounded_price_fetch(adapter, stocks, '2022-01-04', fields, fetch_one) is sentinel
    assert calls == [(stocks, '2022-01-04', fields)]




@pytest.mark.parametrize('count', [1, 2])
def test_single_and_shared_factor_groups_preserve_results(count):
    from utils.factor_runtime import compute_factor_batch

    class First:
        multiplier = 1

    class Second:
        multiplier = 2

    fetches = []

    class Adapter:
        def __init__(self, *args, **kwargs):
            pass

        def fetch_price(self, stocks, asof, fields):
            fetches.append((list(stocks), asof, list(fields)))
            return pd.DataFrame(dict(date=np.repeat(pd.bdate_range('2023-01-02', periods=5), 2),
                code=['A', 'B'] * 5, close=np.arange(1., 11.)))

        def run_factor(self, factor, frame, **kwargs):
            return frame.pivot(index='date', columns='code', values='close') * factor.multiplier

    classes = dict(First=First, Second=Second) if count == 2 else dict(First=First)
    requirements = {'factors': {name: {'requirements': {'daily': {'min_bars': 3, 'fields': ['close']}}}
                                for name in classes}}
    result = compute_factor_batch(classes, requirements, {}, ['A', 'B'], '2023-01-06', Adapter)
    assert len(fetches) == 1
    assert result.First.tolist() == [9., 10.]
    if count == 2:
        assert result.Second.tolist() == [18., 20.]


def test_nere3288_compare_backtest_alignment_spearman_max_diff_and_top10_determinism():
    """NERE-3288 C4: _spearman ties/constant/NaN, _max_abs_diff finite filter, and deterministic top10_overlap."""
    from scipy import stats
    from tools.alignment.compare_backtest_alignment import (
        _max_abs_diff,
        _spearman,
        compare_date,
    )

    # 1. Ties must match scipy.stats.spearmanr (average rank + tie correction)
    x_ties = {"A": 1.0, "B": 1.0, "C": 2.0, "D": 2.0, "E": 3.0}
    y_ties = {"A": 1.0, "B": 2.0, "C": 1.0, "D": 2.0, "E": 3.0}
    expected_rho, _ = stats.spearmanr([1.0, 1.0, 2.0, 2.0, 3.0], [1.0, 2.0, 1.0, 2.0, 3.0])
    assert _spearman(x_ties, y_ties) == pytest.approx(float(expected_rho), abs=1e-12)

    # 2. Constant vectors return None cleanly
    assert _spearman({"A": 1.0, "B": 1.0, "C": 1.0, "D": 1.0}, {"A": 1.0, "B": 2.0, "C": 3.0, "D": 4.0}) is None
    assert _spearman({"A": 1.0, "B": 2.0, "C": 3.0, "D": 4.0}, {"A": 5.0, "B": 5.0, "C": 5.0, "D": 5.0}) is None

    # 3. Pairwise finite filtering: >=3 finite pairs compute Spearman; <3 finite pairs return None
    x_nf = {"A": 1.0, "B": 2.0, "C": 3.0, "D": np.nan, "E": np.inf}
    y_nf = {"A": 10.0, "B": 20.0, "C": 30.0, "D": 40.0, "E": 50.0}
    assert _spearman(x_nf, y_nf) == pytest.approx(1.0, abs=1e-12)
    assert _spearman({"A": 1.0, "B": 2.0, "C": np.nan, "D": np.inf}, {"A": 1.0, "B": 2.0, "C": 3.0, "D": 4.0}) is None

    # 4. _max_abs_diff filters non-finite values and returns None if none remain
    assert _max_abs_diff({"A": np.nan, "B": 1.0, "C": np.inf, "D": 4.0}, {"A": 1.0, "B": 1.5, "C": 2.0, "D": 3.0}) == pytest.approx(1.0)
    assert _max_abs_diff({"A": np.nan, "B": -np.inf}, {"A": 1.0, "B": 2.0}) is None

    # 5. top10_overlap determinism: explicit rank asc (even with reversed dict order)
    stocks = [f"S{i:02d}" for i in range(15)]
    jq_ranked = {"stage4_composite": {s: {"score": 1.0, "rank": idx + 1} for idx, s in enumerate(stocks)}}
    local_ranked = {"stage4_composite": {s: {"score": 1.0, "rank": idx + 1} for idx, s in reversed(list(enumerate(stocks)))}}
    res_ranked = compare_date(jq_ranked, local_ranked, "2024-01-02")
    assert res_ranked["levels"]["L4_composite"]["top10_overlap"] == 10

    # 6. top10_overlap determinism: missing rank -> score desc + code asc (tied scores + reversed dict + NaN score)
    jq_unranked = {
        "stage4_composite": {
            **{f"S{i:02d}": {"score": 10.0 if i < 6 else 5.0} for i in range(14)},
            "S_NAN": {"score": float("nan")},
        },
        "stage2_raw": {"const_f": {"A": 1.0, "B": 1.0, "C": 1.0}},
    }
    local_unranked = {
        "stage4_composite": {
            "S_NAN": {"score": float("nan")},
            **{f"S{i:02d}": {"score": 10.0 if i < 6 else 5.0} for i in reversed(range(14))},
        },
        "stage2_raw": {"const_f": {"A": 1.0, "B": 2.0, "C": 3.0}},
    }
    res_unranked = compare_date(jq_unranked, local_unranked, "2024-01-02")
    assert res_unranked["levels"]["L4_composite"]["top10_overlap"] == 10
    assert res_unranked["levels"]["L2_raw_factors"]["avg_spearman"] is None
    assert res_unranked["levels"]["L2_raw_factors"]["status"] == "FAIL"
    assert res_unranked["levels"]["L2_raw_factors"]["degenerate_factors"] == ["const_f"]


def test_nere3288_alignment_summary_preserves_no_data(capsys):
    """NERE-3288 R1 P1-1: all-NO_DATA levels aggregate to NO_DATA and print_report does not claim all PASS."""
    from tools.alignment.compare_backtest_alignment import compare_all, print_report

    date = "2024-01-02"
    a, b = {"f": {"A": 1.0, "B": 2.0}}, {"f": {"A": 2.0, "B": 1.0}}
    jq = {date: {"stage2_raw": a, "stage3_zscore": a}}
    local = {date: {"stage2_raw": b, "stage3_zscore": b}}
    report = compare_all(jq, local)
    for name in ("L2_raw_factors", "L3_preprocessed"):
        assert report["per_date"][date]["levels"][name]["status"] == "NO_DATA"
        assert report["aggregate"][name]["overall"] == "NO_DATA"
    print_report(report)
    assert "All dates PASS across all levels" not in capsys.readouterr().out


@pytest.mark.parametrize("n,gaps,rho,status", [
    (49, (22, 2, 1, 1), 0.95, "WARN"),
    (400, (230, 20, 5, 2, 2), 0.99, "PASS"),
])
def test_nere3288_composite_spearman_inclusive_thresholds(n, gaps, rho, status):
    """NERE-3288 R1 P1-2: inclusive 0.95/0.99 Spearman thresholds tolerate floating-point rounding."""
    from tools.alignment.compare_backtest_alignment import compare_date

    left, right = list(range(n)), list(range(n))
    i = 0
    for gap in gaps:
        right[i], right[i + gap] = right[i + gap], right[i]
        i += gap + 1

    def stage(values):
        return {"stage4_composite": {f"S{k:03}": {"score": v} for k, v in enumerate(values)}}

    level = compare_date(stage(left), stage(right), "2024-01-02")["levels"]["L4_composite"]
    assert level["spearman"] == rho
    assert level["status"] == status


def test_nere3288_top10_overlap_uses_rank_then_score_and_code():
    """NERE-3288 R1 P1-3: rank and score each independently change top-10 membership vs code order."""
    from tools.alignment.compare_backtest_alignment import compare_date

    codes = [f"S{i:02}" for i in range(12)]
    forward = list(enumerate(codes))
    reverse = list(reversed(forward))

    def overlap(left, right):
        result = compare_date({"stage4_composite": left}, {"stage4_composite": right}, "2024-01-02")
        return result["levels"]["L4_composite"]["top10_overlap"]

    ranked = {code: {"score": 1.0, "rank": i + 1} for i, code in forward}
    ranked_reverse = {code: {"score": 1.0, "rank": 12 - i} for i, code in reverse}
    assert overlap(ranked, ranked_reverse) == 8
    scored = {code: {"score": float(i >= 10)} for i, code in reverse}
    tied = {code: {"score": 0.0} for code in codes}
    assert overlap(scored, tied) == 8


@pytest.mark.parametrize("k, ranks, jq_scores, local_scores, expected", [
    pytest.param(3, {}, [1, 2, 3, 4, 5], [1, 2, 3, 4, 5], 3, id="scores-only"),
    pytest.param(3, dict.fromkeys(range(1, 13), 1),
                 [50, 40, 30] + [2] * 8 + [100],
                 [50, 40, 30] + [2] * 8 + [1], 2, id="tied-ranks"),
    pytest.param(3, {1: 1}, [0, 9, 8, 8], [0, 9, 8, 10], 2, id="fill-unranked"),
    pytest.param(10, dict.fromkeys(range(1, 13), 1),
                 [1] * 12, [1] * 11 + [2], 9, id="code-tiebreak"),
    pytest.param(10, {}, [1] * 12, [1] * 10 + [2, 3], 8, id="top10-scores"),
])
def test_dynamic_top_k_overlap(k, ranks, jq_scores, local_scores, expected):
    from tools.alignment.compare_backtest_alignment import compare_date

    def stage(scores):
        rows = {}
        for i, score in enumerate(scores, 1):
            row = {"score": score}
            if i in ranks:
                row["rank"] = ranks[i]
            rows[f"S{i:02}"] = row
        return {"stage4_composite": rows, "rebalance": {"target_count": k}}

    jq, local = stage(jq_scores), stage(local_scores)
    jq["stage4_composite"] = dict(reversed(jq["stage4_composite"].items()))
    level = compare_date(jq, local, "2024-01-02")["levels"]["L4_composite"]
    assert level["top_k"] == k
    assert level["top_k_overlap"] == expected
    assert level["top_k_overlap_pct"] == round(expected / k, 4)
    if k == 10:
        assert level["top_k_overlap"] == level["top10_overlap"]


@pytest.mark.parametrize("left,right,overlap,pct", [
    (5, 5, 5, 1.0), (3, 5, 3, 0.6), (5, 0, 0, 0.0), (0, 0, 0, None),
])
def test_nere3419_small_top10_overlap(left, right, overlap, pct):
    from tools.alignment.compare_backtest_alignment import compare_date

    def scores(n):
        return {"top10_final": [(f"S{i}", i) for i in range(n)]}

    level = compare_date(scores(left), scores(right), "2025-01-08")["levels"]["L4_composite"]
    assert (level["top10_overlap"], level["top10_overlap_pct"]) == (overlap, pct)


@pytest.mark.parametrize("section,key,level,metric,n,common,display", [
    ("pool", "stocks", "L1_pool", "overlap_pct", 100000, 94996, 0.95),
    ("pool", "stocks", "L1_pool", "overlap_pct", 100000, 79996, 0.80),
    ("trades", "buy", "L5_trades", "holdings_overlap_pct", 20000, 19999, 1.0),
    ("rebalance", "top3", "L5_trades", "target_overlap_pct", 100000, 79996, 0.80),
])
def test_nere3419_overlap_status_before_rounding(section, key, level, metric, n, common, display):
    from tools.alignment.compare_backtest_alignment import compare_date

    stocks = [str(i) for i in range(n)]
    jq, local = {section: {key: stocks}}, {section: {key: stocks[:common]}}
    result = compare_date(jq, local, "2025-01-08")["levels"][level]
    assert result[metric] == display
    assert result["status"] == ("WARN" if common / n >= 0.80 else "FAIL")


@pytest.mark.parametrize("stage,level", [
    ("stage2_raw", "L2_raw_factors"), ("stage3_zscore", "L3_preprocessed"),
])
def test_nere3419_factor_status_before_rounding(stage, level):
    from tools.alignment.compare_backtest_alignment import compare_date

    # Disjoint rank swaps give rho = 1 - 12 * 28607 / (325 * (325**2 - 1)).
    left = {str(i): i for i in range(325)}
    right = left.copy()
    for a, b in [("0", "169"), ("170", "176"), ("177", "180"), ("181", "182")]:
        right[a], right[b] = right[b], right[a]
    jq, local = {stage: {"f": left}}, {stage: {"f": right}}
    result = compare_date(jq, local, "2025-01-08")["levels"][level]
    assert result["per_factor"]["f"]["spearman"] == result["avg_spearman"] == 0.99
    assert result["status"] == "WARN"


def test_nere3419_small_top10_report(capsys):
    from tools.alignment.compare_backtest_alignment import compare_all, print_report

    stocks = ["A", "B", "C", "D", "E"]
    left = {"top10_final": list(zip(stocks, range(5)))}
    right = {"top10_final": list(zip(stocks, reversed(range(5))))}
    print_report(compare_all({"2025-01-08": left}, {"2025-01-08": right}))
    assert "Top10=5 (100.00%)" in capsys.readouterr().out


@pytest.mark.parametrize("stage,level", [
    ("stage2_raw", "L2_raw_factors"),
    ("stage3_zscore", "L3_preprocessed"),
])
@pytest.mark.parametrize(
    "case_id,jq_stage,local_stage,expected_status,expected_jq_only,expected_local_only,expected_degen",
    [
        (
            "c1_mixed_good_degenerate_and_jq_only",
            {
                "good": {f"S{i}": float(i) for i in range(1, 6)},
                "const_vs_var": {f"S{i}": 1.0 for i in range(1, 6)},
                "all_nan_vs_var": {f"S{i}": float("nan") for i in range(1, 6)},
                "jq_only_f": {f"S{i}": float(i) for i in range(1, 6)},
            },
            {
                "good": {f"S{i}": float(i) for i in range(1, 6)},
                "const_vs_var": {f"S{i}": float(i) for i in range(1, 6)},
                "all_nan_vs_var": {f"S{i}": float(i) for i in range(1, 6)},
            },
            "FAIL",
            ["jq_only_f"],
            [],
            ["all_nan_vs_var", "const_vs_var"],
        ),
        (
            "c1_local_only_factor_fails",
            {"good": {f"S{i}": float(i) for i in range(1, 6)}},
            {
                "good": {f"S{i}": float(i) for i in range(1, 6)},
                "local_only_f": {f"S{i}": float(i) for i in range(1, 6)},
            },
            "FAIL",
            [],
            ["local_only_f"],
            [],
        ),
        (
            "c1_distinct_constants_fail",
            {"const_diff": {f"S{i}": 1.0 for i in range(1, 6)}},
            {"const_diff": {f"S{i}": 2.0 for i in range(1, 6)}},
            "FAIL",
            [],
            [],
            ["const_diff"],
        ),
        (
            "c1_local_all_nan_vs_jq_valid_fails",
            {"nan_local": {f"S{i}": float(i) for i in range(1, 6)}},
            {"nan_local": {f"S{i}": float("nan") for i in range(1, 6)}},
            "FAIL",
            [],
            [],
            ["nan_local"],
        ),
        (
            "c1_only_unilateral_factor_fails",
            {"only_jq": {f"S{i}": float(i) for i in range(1, 6)}},
            {},
            "FAIL",
            ["only_jq"],
            [],
            [],
        ),
        (
            "c2_equal_constant_passes",
            {"eq_const": {f"S{i}": 1.0 for i in range(1, 6)}},
            {"eq_const": {f"S{i}": 1.0 + 1e-7 for i in range(1, 6)}},
            "PASS",
            [],
            [],
            [],
        ),
        (
            "c2_both_empty_no_data",
            {},
            {},
            "NO_DATA",
            [],
            [],
            [],
        ),
        (
            "c2_both_all_nan_no_data",
            {"empty_f": {f"S{i}": float("nan") for i in range(1, 6)}},
            {"empty_f": {f"S{i}": float("nan") for i in range(1, 6)}},
            "NO_DATA",
            [],
            [],
            [],
        ),
        (
            "r1_p0_1_sparse_constant_vs_varying_fails",
            {
                "good": dict(zip("ABCDE", range(1, 6))),
                "probe": dict.fromkeys("ABCDE", 1.0),
            },
            {
                "good": dict(zip("ABCDE", range(1, 6))),
                "probe": {"A": 1.0, "B": 2.0},
            },
            "FAIL",
            [],
            [],
            ["probe"],
        ),
        (
            "r1_p0_1_sparse_equal_constant_passes",
            {
                "good": dict(zip("ABCDE", range(1, 6))),
                "probe": dict.fromkeys("ABCDE", 1.0),
            },
            {
                "good": dict(zip("ABCDE", range(1, 6))),
                "probe": {"A": 1.0, "B": 1.0},
            },
            "PASS",
            [],
            [],
            [],
        ),
        (
            "r1_p1_1_disjoint_finite_evidence_is_no_data",
            {"f": {"A": 1.0, "B": 2.0}},
            {"f": {"A": float("nan"), "C": 3.0}},
            "NO_DATA",
            [],
            [],
            [],
        ),
    ],
)
def test_nere3607_l2_l3_evidence_states_and_unilateral_factors(
    stage,
    level,
    case_id,
    jq_stage,
    local_stage,
    expected_status,
    expected_jq_only,
    expected_local_only,
    expected_degen,
):
    """NERE-3607 C1/C2 + R1 P0-1/P1-1 (I5): L2/L3 fail on unilateral/degenerate factors while preserving equal constants and NO_DATA."""
    from tools.alignment.compare_backtest_alignment import compare_all

    day = "2024-01-03"
    report = compare_all({day: {stage: jq_stage}}, {day: {stage: local_stage}})
    res = report["per_date"][day]["levels"][level]
    assert report["aggregate"][level]["overall"] == expected_status, case_id
    assert res["status"] == expected_status, case_id
    assert res["jq_only_factors"] == expected_jq_only
    assert res["local_only_factors"] == expected_local_only
    assert res["degenerate_factors"] == expected_degen
    for fname in expected_degen:
        assert res["per_factor"][fname]["degenerate_mismatch"] is True
        assert res["per_factor"][fname]["spearman"] is None
    if case_id == "c2_equal_constant_passes":
        assert res["per_factor"]["eq_const"]["spearman"] == 1.0
        assert res["per_factor"]["eq_const"]["degenerate_mismatch"] is False
        assert res["avg_spearman"] == 1.0
    elif case_id == "r1_p0_1_sparse_equal_constant_passes":
        # NERE-3644 CB-2: partial 2-of-5 coverage stays NO_DATA (non-degenerate), not spearman=1.0.
        assert res["per_factor"]["probe"]["spearman"] is None
        assert res["per_factor"]["probe"]["status"] == "NO_DATA"
        assert res["per_factor"]["probe"]["degenerate_mismatch"] is False


@pytest.mark.parametrize(
    "case_id,cloud_rows,local_rows,expected_status,expected_worst_date,expected_degen_count,expected_lt095_min",
    [
        (
            "c3_good_day_then_degenerate_day",
            [
                *[(f"2024-01-02", f"S{i}", float(i)) for i in range(1, 6)],
                *[(f"2024-01-03", f"S{i}", 1.0) for i in range(1, 6)],
            ],
            [
                *[(f"2024-01-02", f"S{i}", float(i)) for i in range(1, 6)],
                *[(f"2024-01-03", f"S{i}", float(i)) for i in range(1, 6)],
            ],
            "FAIL",
            "2024-01-03",
            1,
            1,
        ),
        (
            "c3_two_degenerate_days_picks_larger_max_abs_diff",
            [
                *[(f"2024-01-02", f"S{i}", 1.0) for i in range(1, 6)],
                *[(f"2024-01-03", f"S{i}", 1.0) for i in range(1, 6)],
            ],
            [
                *[(f"2024-01-02", f"S{i}", 1.0 + 0.5 * (i - 1)) for i in range(1, 6)],
                *[(f"2024-01-03", f"S{i}", 1.0 + 2.0 * (i - 1)) for i in range(1, 6)],
            ],
            "FAIL",
            "2024-01-03",
            2,
            2,
        ),
        (
            "c3_equal_constant_cross_section_passes",
            [(f"2024-01-02", f"S{i}", 3.0) for i in range(1, 6)],
            [(f"2024-01-02", f"S{i}", 3.0 + 1e-7) for i in range(1, 6)],
            "PASS",
            "2024-01-02",
            0,
            0,
        ),
        (
            "r1_p1_2_one_sided_nan_day_diagnosed",
            [
                *[(f"2024-01-02", f"S{i}", float(i)) for i in range(1, 6)],
                *[(f"2024-01-03", f"S{i}", float(i)) for i in range(1, 6)],
            ],
            [
                *[(f"2024-01-02", f"S{i}", float(i)) for i in range(1, 6)],
                *[(f"2024-01-03", f"S{i}", float("nan")) for i in range(1, 6)],
            ],
            "FAIL",
            "2024-01-03",
            1,
            1,
        ),
        (
            "r1_p1_2_only_one_sided_nan_day_diagnosed",
            [(f"2024-01-03", f"S{i}", float(i)) for i in range(1, 6)],
            [(f"2024-01-03", f"S{i}", float("nan")) for i in range(1, 6)],
            "FAIL",
            "2024-01-03",
            1,
            1,
        ),
        (
            "r2_p1_cloud_nan_day_keeps_cycle_diagnosis",
            [(f"2024-01-03", f"S{i}", float("nan")) for i in range(1, 6)],
            [(f"2024-01-03", f"S{i}", float(i)) for i in range(1, 6)],
            "FAIL",
            "2024-01-03",
            1,
            1,
        ),
    ],
)
def test_nere3607_compare_factors_degenerate_diagnosis_and_summary(
    tmp_path,
    case_id,
    cloud_rows,
    local_rows,
    expected_status,
    expected_worst_date,
    expected_degen_count,
    expected_lt095_min,
):
    """NERE-3607 C3 + R1 P1-2 + R2 P1 (I5): degenerate mismatch days enter diagnosis, summary, report, and cycle verdict."""
    from tools.alignment.alignment_cycle import _apply_comparison_verdict
    from tools.alignment.compare_factors import compare_single_factor, generate_report

    cloud_df = pd.DataFrame(cloud_rows, columns=["date", "code", "value"])
    local_df = pd.DataFrame(local_rows, columns=["date", "code", "value"])
    res = compare_single_factor(cloud_df, local_df, "F_test")

    assert res["status"] == expected_status, case_id
    assert res["worst_date_diagnosis"]["date"] == expected_worst_date
    assert res["summary"]["n_dates_degenerate_mismatch"] == expected_degen_count
    assert res["summary"]["n_dates_spearman_lt_095"] >= expected_lt095_min
    assert res["summary"]["n_dates_spearman_lt_099"] >= expected_lt095_min
    if expected_degen_count > 0:
        assert res["worst_date_diagnosis"]["degenerate_mismatch"] is True
        assert np.isnan(res["summary"]["min_spearman"])
    else:
        assert res["worst_date_diagnosis"]["degenerate_mismatch"] is False
        assert res["summary"]["min_spearman"] == 1.0

    report_dir = tmp_path / case_id
    report_path = Path(generate_report([res], str(report_dir)))
    assert expected_worst_date in report_path.read_text(encoding="utf-8")

    stage = {}
    _apply_comparison_verdict(stage, report_dir)
    assert stage["ok"] is (expected_status == "PASS")
    assert stage["worst_date_diagnosis"]["date"] == expected_worst_date
    assert (report_dir / "worst_date_diagnosis.json").is_file()
    if case_id == "r2_p1_cloud_nan_day_keeps_cycle_diagnosis":
        assert res["stock_pool_overlap"] == 0.0
        assert stage["reason"] == "missing_value"


@pytest.mark.parametrize(
    "case_id,cloud_rows,local_rows,expected_status,expected_cov,expected_in_cloud_extra,expected_extra_dates,expected_reason,expected_code",
    [
        (
            "c4_same_date_extra_local_row_fails",
            [("2024-01-03", f"S{i}", float(i)) for i in range(1, 6)],
            [("2024-01-03", f"S{i}", float(i)) for i in range(1, 7)],
            "FAIL",
            False,
            1,
            0,
            "extra_local_row",
            "S6",
        ),
        (
            "c4_same_date_extra_local_nan_row_fails",
            [("2024-01-03", f"S{i}", float(i)) for i in range(1, 6)],
            [
                *[("2024-01-03", f"S{i}", float(i)) for i in range(1, 6)],
                ("2024-01-03", "S6", float("nan")),
            ],
            "FAIL",
            False,
            1,
            0,
            "extra_local_row",
            "S6",
        ),
        (
            "c4_longer_local_history_preserved",
            [("2024-01-03", f"S{i}", float(i)) for i in range(1, 6)],
            [
                *[("2024-01-02", f"S{i}", float(i)) for i in range(1, 6)],
                *[("2024-01-03", f"S{i}", float(i)) for i in range(1, 6)],
            ],
            "PASS",
            True,
            0,
            5,
            None,
            None,
        ),
        (
            "c4_missing_local_row_reports_missing_row",
            [("2024-01-03", f"S{i}", float(i)) for i in range(1, 7)],
            [("2024-01-03", f"S{i}", float(i)) for i in range(1, 6)],
            "FAIL",
            False,
            0,
            0,
            "missing_row",
            "S6",
        ),
        (
            "r1_p1_3_same_day_extra_row_beats_missing_row",
            [("2024-01-03", f"S{i}", float(i)) for i in range(1, 7)],
            [("2024-01-03", f"S{i}", float(i)) for i in range(2, 8)],
            "FAIL",
            False,
            1,
            0,
            "extra_local_row",
            "S7",
        ),
    ],
)
def test_nere3607_compare_factors_bidirectional_coverage(
    case_id,
    cloud_rows,
    local_rows,
    expected_status,
    expected_cov,
    expected_in_cloud_extra,
    expected_extra_dates,
    expected_reason,
    expected_code,
):
    """NERE-3607 C4 + R1 P1-3 (I5): outer-join checks extra local rows within cloud dates while tolerating longer history."""
    from tools.alignment.compare_factors import compare_single_factor

    cloud_df = pd.DataFrame(cloud_rows, columns=["date", "code", "value"])
    local_df = pd.DataFrame(local_rows, columns=["date", "code", "value"])
    res = compare_single_factor(cloud_df, local_df, "F_cov")

    assert res["status"] == expected_status, case_id
    assert res["coverage_match"] is expected_cov
    assert res["local_extra_rows_in_cloud_dates"] == expected_in_cloud_extra
    assert res["local_extra_dates_rows"] == expected_extra_dates
    if expected_reason is None:
        assert "first_difference" not in res
    else:
        assert res["first_difference"]["reason"] == expected_reason
        assert res["first_difference"]["code"] == expected_code


@pytest.mark.parametrize(
    "script_name",
    ["compare_backtest_alignment.py", "compare_factors.py"],
)
def test_nere3607_alignment_scripts_direct_import_without_pythonpath(script_name):
    """Direct script invocation (as used by alignment_cycle.py) resolves package-private _evidence."""
    import os
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[1]
    script = root / "tools" / "alignment" / script_name
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    code = (
        "import runpy, sys; from pathlib import Path; "
        "p = Path(sys.argv[1]); sys.path[0] = str(p.parent); "
        'runpy.run_path(str(p), run_name="review_import_only")'
    )
    proc = subprocess.run(
        [sys.executable, "-c", code, str(script)],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc.returncode == 0, proc.stderr


@pytest.mark.parametrize(
    "case_id,cloud_rows,local_rows,expected_status,expected_ok,expected_worst_date,expected_degen_count,expected_n_dates",
    [
        *[
            (
                f"c1_sparse_rel_tol_degenerate_n{n}",
                [
                    *[("2026-01-05", f"S{i}", float(i)) for i in range(1, 6)],
                    *[
                        ("2026-01-06", f"S{i}", 100.0 if i <= n else float("nan"))
                        for i in range(1, 6)
                    ],
                ],
                [
                    *[("2026-01-05", f"S{i}", float(i)) for i in range(1, 6)],
                    *[
                        (
                            "2026-01-06",
                            f"S{i}",
                            (100.00005 if i == 1 else 100.0) if i <= n else float("nan"),
                        )
                        for i in range(1, 6)
                    ],
                ],
                "FAIL",
                False,
                "2026-01-06",
                1,
                2,
            )
            for n in (2, 4, 5)
        ],
        (
            "c2_sparse_3_stock_const_vs_varying",
            [
                *[("2026-01-05", f"S{i}", float(i)) for i in range(1, 6)],
                *[("2026-01-06", f"S{i}", 1.0) for i in range(1, 4)],
            ],
            [
                *[("2026-01-05", f"S{i}", float(i)) for i in range(1, 6)],
                *[("2026-01-06", f"S{i}", float(i)) for i in range(1, 4)],
            ],
            "FAIL",
            False,
            "2026-01-06",
            1,
            2,
        ),
        (
            "cb1_sparse_2_stock_distinct_constants",
            [
                *[("2026-01-05", f"S{i}", float(i)) for i in range(1, 6)],
                ("2026-01-06", "S1", 1.0),
                ("2026-01-06", "S2", 1.0),
            ],
            [
                *[("2026-01-05", f"S{i}", float(i)) for i in range(1, 6)],
                ("2026-01-06", "S1", 2.0),
                ("2026-01-06", "S2", 2.0),
            ],
            "FAIL",
            False,
            "2026-01-06",
            1,
            2,
        ),
        (
            "cb1_sparse_4_stock_non_degenerate_still_skipped",
            [
                *[("2026-01-05", f"S{i}", float(i)) for i in range(1, 6)],
                *[("2026-01-06", f"S{i}", float(i)) for i in range(1, 5)],
            ],
            [
                *[("2026-01-05", f"S{i}", float(i)) for i in range(1, 6)],
                *[("2026-01-06", f"S{i}", float(i)) for i in range(1, 5)],
            ],
            "PASS",
            True,
            "2026-01-05",
            0,
            1,
        ),
        (
            "cb1_sole_sparse_2_stock_non_degenerate_insufficient",
            [("2026-01-06", "S1", 1.0), ("2026-01-06", "S2", 2.0)],
            [("2026-01-06", "S1", 1.0), ("2026-01-06", "S2", 2.0)],
            "INSUFFICIENT_DATA",
            False,
            None,
            0,
            0,
        ),
        (
            "r1_p1_1_sparse_one_finite_pair_with_inf_skipped",
            [
                *[("2026-01-05", f"S{i}", float(i)) for i in range(5)],
                ("2026-01-06", "S0", 1.0),
                ("2026-01-06", "S1", float("inf")),
            ],
            [
                *[("2026-01-05", f"S{i}", float(i)) for i in range(5)],
                ("2026-01-06", "S0", 1.0),
                ("2026-01-06", "S1", float("inf")),
            ],
            "PASS",
            True,
            "2026-01-05",
            0,
            1,
        ),
        (
            "r1_p1_1_sparse_two_finite_pairs_with_inf_degenerate",
            [
                *[("2026-01-05", f"S{i}", float(i)) for i in range(5)],
                ("2026-01-06", "S0", 100.0),
                ("2026-01-06", "S1", 100.0),
                ("2026-01-06", "S2", float("inf")),
            ],
            [
                *[("2026-01-05", f"S{i}", float(i)) for i in range(5)],
                ("2026-01-06", "S0", 100.00005),
                ("2026-01-06", "S1", 100.0),
                ("2026-01-06", "S2", float("inf")),
            ],
            "FAIL",
            False,
            "2026-01-06",
            1,
            2,
        ),
    ],
)
def test_nere3644_cb1_sparse_degenerate_days_diagnosed_and_fail(
    tmp_path,
    case_id,
    cloud_rows,
    local_rows,
    expected_status,
    expected_ok,
    expected_worst_date,
    expected_degen_count,
    expected_n_dates,
):
    """NERE-3644 CB-1 (I5): 2-4 pair degenerate mismatch days fail and enter diagnosis; non-degenerate <5 days stay skipped."""
    from tools.alignment.alignment_cycle import _apply_comparison_verdict
    from tools.alignment.compare_factors import compare_single_factor, generate_report

    cloud_df = pd.DataFrame(cloud_rows, columns=["date", "code", "value"])
    local_df = pd.DataFrame(local_rows, columns=["date", "code", "value"])
    res = compare_single_factor(cloud_df, local_df, "F_cb1")

    assert res["status"] == expected_status, case_id
    assert len(res["daily_stats"]) == expected_n_dates, case_id

    report_dir = tmp_path / case_id
    report_path = Path(generate_report([res], str(report_dir)))
    stage: dict = {}
    _apply_comparison_verdict(stage, report_dir)
    assert stage["ok"] is expected_ok, case_id

    if expected_worst_date is None:
        assert "worst_date_diagnosis" not in res
        return

    assert res["summary"]["n_dates_degenerate_mismatch"] == expected_degen_count
    assert res["worst_date_diagnosis"]["date"] == expected_worst_date
    assert res["worst_date_diagnosis"]["degenerate_mismatch"] is (expected_degen_count > 0)
    assert stage["worst_date_diagnosis"]["date"] == expected_worst_date
    assert expected_worst_date in report_path.read_text(encoding="utf-8")


@pytest.mark.parametrize("stage,level", [
    ("stage2_raw", "L2_raw_factors"),
    ("stage3_zscore", "L3_preprocessed"),
])
@pytest.mark.parametrize(
    "case_id,jq_vals,local_vals,expected_status,expected_spearman,expected_degen",
    [
        (
            "c3_partial_2_of_5_varying_no_data",
            dict(zip("ABCDE", [1.0, 2.0, 3.0, 4.0, 5.0])),
            {"A": 1.0, "B": 2.0},
            "NO_DATA",
            None,
            False,
        ),
        (
            "c3_partial_2_of_5_reverse_no_data",
            {"A": 1.0, "B": 2.0},
            dict(zip("ABCDE", [1.0, 2.0, 3.0, 4.0, 5.0])),
            "NO_DATA",
            None,
            False,
        ),
        (
            "c3_partial_2_of_5_constant_no_data",
            dict.fromkeys("ABCDE", 1.0),
            {"A": 1.0, "B": 1.0},
            "NO_DATA",
            None,
            False,
        ),
        (
            "c3_one_sided_nan_incomplete_2_of_3_no_data",
            {"A": 1.0, "B": 2.0, "C": 3.0},
            {"A": 1.0, "B": 2.0, "C": float("nan")},
            "NO_DATA",
            None,
            False,
        ),
        (
            "c4_full_2_equal_constant_passes",
            {"A": 1.0, "B": 1.0},
            {"A": 1.0, "B": 1.0},
            "PASS",
            1.0,
            False,
        ),
        (
            "c4_full_2_equal_varying_passes",
            {"A": 1.0, "B": 2.0},
            {"A": 1.0, "B": 2.0},
            "PASS",
            1.0,
            False,
        ),
        (
            "c4_full_2_equal_with_shared_nan_passes",
            {"A": 1.0, "B": 1.0, "C": float("nan")},
            {"A": 1.0, "B": 1.0, "C": float("nan")},
            "PASS",
            1.0,
            False,
        ),
        (
            "cb2_partial_2_const_vs_varying_fails",
            dict.fromkeys("ABCDE", 1.0),
            {"A": 1.0, "B": 2.0},
            "FAIL",
            None,
            True,
        ),
        (
            "cb2_full_2_distinct_constants_fails",
            {"A": 1.0, "B": 1.0},
            {"A": 2.0, "B": 2.0},
            "FAIL",
            None,
            True,
        ),
        (
            "cb2_full_2_varying_mismatch_no_data",
            {"A": 1.0, "B": 2.0},
            {"A": 2.0, "B": 1.0},
            "NO_DATA",
            None,
            False,
        ),
    ],
)
def test_nere3644_cb2_l2_l3_two_pair_coverage_contract(
    stage,
    level,
    case_id,
    jq_vals,
    local_vals,
    expected_status,
    expected_spearman,
    expected_degen,
):
    """NERE-3644 CB-2 (I5): 2-pair cross-sections PASS only when finite stock sets match and values align within 1e-6."""
    from tools.alignment.compare_backtest_alignment import compare_all

    day = "2026-01-05"
    report = compare_all(
        {day: {stage: {"f": jq_vals}}},
        {day: {stage: {"f": local_vals}}},
    )
    res = report["per_date"][day]["levels"][level]
    assert report["aggregate"][level]["overall"] == expected_status, case_id
    assert res["status"] == expected_status, case_id
    assert res["per_factor"]["f"]["spearman"] == expected_spearman, case_id
    assert res["per_factor"]["f"]["degenerate_mismatch"] is expected_degen, case_id
    assert res["degenerate_factors"] == (["f"] if expected_degen else []), case_id
