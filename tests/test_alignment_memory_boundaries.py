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
    assert res_unranked["levels"]["L2_raw_factors"]["status"] == "NO_DATA"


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
