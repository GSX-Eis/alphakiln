"""Frozen alignment stages replay without source files and cannot mix runs."""

import json
import shutil
import os
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import duckdb
import pandas as pd
import pytest

from factor_synthesis.vectorbt_adapter.alignment_data_writer import AlignmentDataWriter
from tools.alignment.parse_local_backtest_log import parse_from_alignment_dir


def test_alignment_publication_replay_and_version_isolation(tmp_path, monkeypatch):
    monkeypatch.delenv('QUANT_DATA_BINDINGS', raising=False)
    monkeypatch.delenv('QUANT_OUTPUT_CONTEXT', raising=False)
    db = tmp_path / 'output.duckdb'
    binding = {'output_db': str(db)}
    context = dict(build_id='one', pool_id='pool', source_hash='source', config_hash='config',
                   input_versions={}, created_at='2026-09-15T00:00:00')

    def writer(name, value, factor='factor'):
        result = AlignmentDataWriter(str(tmp_path / 'sources'), name, data_bindings=binding,
                                     publication_metadata={**context, 'build_id': name})
        raw = pd.DataFrame({factor: [value, value + 1]}, index=['stock1', 'stock2'])
        scores = pd.Series([0.1, 0.2], index=raw.index)
        result.add_stage2_raw_factors('2019-01-03', '2019-01-02', raw, {factor: 0.7})
        result.add_stage3_preprocessed('2019-01-03', '2019-01-02', raw * 0.1)
        result.add_stage4_composite('2019-01-03', '2019-01-02', scores)
        result.add_rebalance_snapshot('2019-01-03', '2019-01-02', list(raw.index),
                                      raw_factors=raw, processed_factors=raw * 0.1,
                                      composite_scores=scores, target_holdings=[])
        result.save()
        return result

    one = writer('one', 1.)
    publication = json.loads((one.output_dir / 'publication.json').read_text())
    refs = publication['data_refs']
    baseline = parse_from_alignment_dir(one.output_dir, data_bindings={})
    assert baseline['2019-01-03']['weights'] == {'factor': 0.7}
    with duckdb.connect(str(db)) as conn:
        count = conn.execute('SELECT count(*) FROM meta.artifacts').fetchone()[0]
    one.save()
    with duckdb.connect(str(db)) as conn:
        assert conn.execute('SELECT count(*) FROM meta.artifacts').fetchone()[0] == count
    assert json.loads((one.output_dir / 'publication.json').read_text()) == publication
    two = writer('two', 10., 'another_factor')
    newer = json.loads((two.output_dir / 'publication.json').read_text())['data_refs']
    frozen = {**binding, 'documents': {'meta.alignment_summary': refs['meta.alignment_summary']}}
    shutil.rmtree(tmp_path / 'sources')
    assert parse_from_alignment_dir(one.output_dir, data_bindings=frozen) == baseline
    contract_path = tmp_path / 'bindings.json'
    contract_path.write_text(json.dumps(frozen))
    report = tmp_path / 'parsed.json'
    repo_root = Path(__file__).resolve().parents[1]
    subprocess.run([sys.executable, '-m', 'tools.alignment.parse_local_backtest_log', '--data-bindings', str(contract_path), '--output', str(report)],
                   cwd=tmp_path, env={**{k: v for k, v in os.environ.items() if k != 'PYTHONPATH'}, 'PYTHONPATH': str(repo_root)},
                   capture_output=True, text=True, timeout=30, check=True)
    assert json.loads(report.read_text()) == json.loads(json.dumps(baseline))
    mixed = deepcopy(frozen)
    mixed['outputs'] = {'alignment.stage2_raw_factors': newer['alignment.stage2_raw_factors']}
    with pytest.raises(ValueError, match='differs from frozen summary'):
        parse_from_alignment_dir(one.output_dir, data_bindings=mixed)
    with pytest.raises(ValueError, match='frozen summary'):
        parse_from_alignment_dir(one.output_dir, data_bindings=binding)
    with pytest.raises(ValueError, match='published weights'):
        parse_from_alignment_dir(one.output_dir, bundle_path=tmp_path / 'bundle.json', data_bindings=frozen)

    # Interrupted publication exposes no successful summary; a retry reuses committed stages.
    import utils.data_store as store
    original = store.publish_artifact
    empty = AlignmentDataWriter(str(tmp_path / 'sources'), 'empty', data_bindings=binding,
                                publication_metadata={**context, 'build_id': 'empty'})
    empty.add_stage4_composite('2019-01-03', '2019-01-02', pd.Series([1.], index=['stock']))

    def fail_holdings(path, target, **kwargs):
        if target == 'alignment.holdings_snapshot':
            raise RuntimeError('interrupted')
        return original(path, target, **kwargs)

    monkeypatch.setattr(store, 'publish_artifact', fail_holdings)
    with pytest.raises(RuntimeError, match='interrupted'):
        empty.save()
    assert not (empty.output_dir / 'summary.json').exists()
    assert not (empty.output_dir / 'publication.json').exists()
    monkeypatch.setattr(store, 'publish_artifact', original)
    empty.save()
    empty_refs = json.loads((empty.output_dir / 'publication.json').read_text())['data_refs']
    replay = parse_from_alignment_dir(tmp_path / 'absent', data_bindings={**binding, 'documents': {
        'meta.alignment_summary': empty_refs['meta.alignment_summary']}})
    assert list(replay) == ['2019-01-03']
    assert replay['2019-01-03']['stage4_composite']['stock']['score'] == 1.


def test_compare_cloud_local_spearman_uses_read_only_facade_and_bindings(tmp_path, monkeypatch):
    from tools.compare_cloud_local_spearman import run_full_comparison
    from utils.data_store import migrate_table

    source = tmp_path / 'source.duckdb'
    live = tmp_path / 'input.duckdb'
    unbound = tmp_path / 'unbound.duckdb'
    rows = [(f'0000{i:02d}.XSHE', float(i)) for i in range(1, 13)]
    with duckdb.connect(str(source)) as conn:
        conn.execute('CREATE TABLE factor_values (date DATE, stock_code VARCHAR, factor_name VARCHAR, factor_value DOUBLE)')
        conn.executemany(
            "INSERT INTO factor_values VALUES (DATE '2023-01-03', ?, 'f1_small_cap_9_rules', ?)",
            rows,
        )
    duckdb.connect(str(unbound)).close()
    ref = migrate_table(source, live, 'factor_values', role='input', execute=True)['ref']
    source.unlink()

    csv_path = tmp_path / 'cloud.csv'
    pd.DataFrame({'date': ['2023-01-03'] * len(rows), 'code': [c for c, _ in rows], 'factor': ['f1'] * len(rows), 'value': [v for _, v in rows]}).to_csv(csv_path, index=False)
    monkeypatch.setenv('QUANT_DATA_BINDINGS', json.dumps({'input_db': str(live), 'inputs': {'factor_values': ref}}))

    result = run_full_comparison(str(csv_path), str(live))
    assert len(result) == 1 and result['spearman_corr'].iloc[0] == pytest.approx(1.0)
    duckdb.connect(str(live), read_only=False).close()

    with pytest.raises(ValueError, match='no frozen binding'):
        run_full_comparison(str(csv_path), str(unbound))


def test_spearman_script_direct_import_without_pythonpath():
    import os
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    script = root / 'tools' / 'compare_cloud_local_spearman.py'
    env = dict(os.environ)
    env.pop('PYTHONPATH', None)
    code = (
        'import runpy, sys; from pathlib import Path; '
        'p = Path(sys.argv[1]); sys.path[0] = str(p.parent); '
        'runpy.run_path(str(p), run_name="review_import_only")'
    )
    result = subprocess.run([sys.executable, '-c', code, str(script)],
                            cwd=root, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("later_pool_position", ["before", "between", "after"])
def test_nere3419_jq_trades_follow_rebalance(tmp_path, later_pool_position):
    from tools.alignment.compare_backtest_alignment import compare_date
    from tools.alignment.parse_jq_backtest_log import parse_jq_log

    date, later = "2025-01-08", "2025-01-10"
    stocks = ["000001.XSHE", "000002.XSHE", "000003.XSHE"]
    lines = [
        f"POOL_DUMP|{date}|3|{','.join(stocks)}",
        f"REBALANCE|{date}|target_count=2|top3={stocks[0]},{stocks[2]}",
        f"买入[{stocks[0]}]", f"卖出[{stocks[1]}]", f"已持有[{stocks[2]}]",
    ]
    lines.insert({"before": 0, "between": 3, "after": 5}[later_pool_position],
                 f"POOL_DUMP|{later}|1|{stocks[0]}")
    log = tmp_path / "jq.log"
    log.write_text("\n".join(lines), encoding="utf-8")
    jq = parse_jq_log(str(log))

    pd.DataFrame({"rebalance_date": date, "stock_code": stocks, "rank": [1, 3, 2],
                  "action": ["BUY", "SELL", "HOLD"]}).to_csv(tmp_path / "holdings_snapshot.csv", index=False)
    local = parse_from_alignment_dir(tmp_path, data_bindings={})[date]
    assert jq[date]["trades"] == local["trades"] == {
        "buy": [stocks[0]], "sell": [stocks[1]], "hold": [stocks[2]],
    }
    assert jq[later]["trades"] == {"buy": [], "sell": [], "hold": []}
    assert compare_date(jq[date], local, date)["levels"]["L5_trades"]["status"] == "PASS"


def test_nere3419_trade_context_fallback_and_reset(tmp_path):
    from tools.alignment.parse_jq_backtest_log import parse_jq_log

    log = tmp_path / "jq.log"
    log.write_text(
        "买入[000000.XSHE]\n"
        "POOL_DUMP|2025-01-07|1|000001.XSHE\n买入[000001.XSHE]\n"
        "REBALANCE|2025-01-10|target_count=1|top3=000002.XSHE\n买入[000002.XSHE]\n"
        "REBALANCE|2025-01-08|target_count=1|top3=000003.XSHE\n买入[000003.XSHE]\n"
        "REBALANCE|2025-01-09|target_count=0|top3=\n卖出[000003.XSHE]\n",
        encoding="utf-8",
    )
    parsed = parse_jq_log(str(log))
    assert {day: entry["trades"]["buy"] for day, entry in parsed.items()} == {
        "2025-01-07": ["000001.XSHE"], "2025-01-10": ["000002.XSHE"],
        "2025-01-08": ["000003.XSHE"], "2025-01-09": [],
    }
    assert parsed["2025-01-09"]["rebalance"]["top3"] == []
    assert parsed["2025-01-09"]["trades"]["sell"] == ["000003.XSHE"]


@pytest.mark.parametrize(
    "lines,expected_buys,expected_sells",
    [
        (
            [
                "POOL_DUMP|2025-01-08|1|000001.XSHE",
                "买入[000001.XSHE]",
                "REBALANCE|2025-01-08|target_count=1|top3=000001.XSHE",
                "POOL_DUMP|2025-01-10|1|000002.XSHE",
                "买入[000002.XSHE]",
                "REBALANCE|2025-01-10|target_count=1|top3=000002.XSHE",
            ],
            {"2025-01-08": ["000001.XSHE"], "2025-01-10": ["000002.XSHE"]},
            {"2025-01-08": [], "2025-01-10": []},
        ),
        (
            [
                "2025-01-10 09:30:00 - INFO - 买入[000002.XSHE]",
                "POOL_DUMP|2025-01-08|1|000001.XSHE",
                "REBALANCE|2025-01-08|target_count=1|top3=000001.XSHE",
                "2025-01-10 09:31:00 - INFO - 卖出[000003.XSHE]",
                "买入[000001.XSHE]",
                "POOL_DUMP|2025-01-12|1|000004.XSHE",
                "2025-01-10 09:32:00 - INFO - 买入[000005.XSHE]",
                "买入[000004.XSHE]",
                "REBALANCE|2025-01-12|target_count=1|top3=000004.XSHE",
            ],
            {
                "2025-01-08": ["000001.XSHE"],
                "2025-01-10": ["000002.XSHE", "000005.XSHE"],
                "2025-01-12": ["000004.XSHE"],
            },
            {"2025-01-08": [], "2025-01-10": ["000003.XSHE"], "2025-01-12": []},
        ),
        (
            [
                "POOL_DUMP|2025-01-08|1|000001.XSHE",
                "REBALANCE|2025-01-08|target_count=1|top3=000001.XSHE",
                "POOL_DUMP|2025-01-10|1|000002.XSHE",
                "卖出[000001.XSHE]",
                "POOL_DUMP|2025-01-12|1|000003.XSHE",
                "买入[000003.XSHE]",
                "REBALANCE|2025-01-12|target_count=1|top3=000003.XSHE",
            ],
            {"2025-01-08": [], "2025-01-10": [], "2025-01-12": ["000003.XSHE"]},
            {"2025-01-08": ["000001.XSHE"], "2025-01-10": [], "2025-01-12": []},
        ),
        (
            [
                "POOL_DUMP|2025-01-08|1|000001.XSHE",
                "REBALANCE|2025-01-08|target_count=1|top3=000001.XSHE",
                "POOL_DUMP|2025-01-10|1|000002.XSHE",
                "买入[000001.XSHE]",
                "REBALANCE|2025-01-12|target_count=1|top3=000003.XSHE",
                "买入[000003.XSHE]",
            ],
            {"2025-01-08": ["000001.XSHE"], "2025-01-10": [], "2025-01-12": ["000003.XSHE"]},
            {"2025-01-08": [], "2025-01-10": [], "2025-01-12": []},
        ),
        (
            [
                "POOL_DUMP|2025-01-08|1|000001.XSHE",
                "买入[000001.XSHE]",
            ],
            {"2025-01-08": ["000001.XSHE"]},
            {"2025-01-08": []},
        ),
        (
            [
                "POOL_DUMP|2025-01-08|1|000001.XSHE",
                "REBALANCE|2025-01-08|target_count=1|top3=000001.XSHE",
                "POOL_DUMP|2025-01-10|1|000002.XSHE",
                "卖出[000001.XSHE]",
                "POOL_DUMP|2025-01-10|1|000002.XSHE",
                "买入[000002.XSHE]",
                "REBALANCE|2025-01-10|target_count=1|top3=000002.XSHE",
            ],
            {"2025-01-08": [], "2025-01-10": ["000002.XSHE"]},
            {"2025-01-08": ["000001.XSHE"], "2025-01-10": []},
        ),
    ],
    ids=[
        "period2_pre_rebalance_trades",
        "date_prefix_overrides_interleaved_context",
        "pending_flushes_to_current_on_next_pool",
        "pending_flushes_to_current_on_mismatched_rebalance",
        "first_period_pool_fallback_at_eof",
        "next_pool_marker_flushes_pending_even_on_same_date",
    ],
)
def test_nere3477_jq_log_two_layer_trade_date_binding(
    tmp_path, lines, expected_buys, expected_sells
):
    from tools.alignment.parse_jq_backtest_log import parse_jq_log

    log = tmp_path / "jq_nere3477.log"
    log.write_text("\n".join(lines) + "\n", encoding="utf-8")
    parsed = parse_jq_log(str(log))
    assert {d: e["trades"]["buy"] for d, e in parsed.items()} == expected_buys
    assert {d: e["trades"]["sell"] for d, e in parsed.items()} == expected_sells


def test_nere3477_prefixed_trade_survives_factor_date_merge(tmp_path):
    from tools.alignment.parse_jq_backtest_log import parse_jq_log

    log = tmp_path / "jq.log"
    log.write_text(
        "\n".join(
            [
                "REBALANCE|2025-01-10|target_count=1|top3=000002.XSHE",
                "WEIGHT|2025-01-10|f1|w=1.0",
                "POOL_DUMP|2025-01-13|1|000001.XSHE",
                "REBALANCE|2025-01-13|target_count=1|top3=000001.XSHE",
                "2025-01-10 09:30:00 - INFO - 买入[000002.XSHE]",
            ]
        ),
        encoding="utf-8",
    )
    parsed = parse_jq_log(str(log))
    assert parsed["2025-01-10"]["trades"]["buy"] == ["000002.XSHE"]
    assert parsed["2025-01-10"]["rebalance"] == {"target_count": 1, "top3": ["000002.XSHE"]}
    assert parsed["2025-01-10"]["weights"] == {}
    assert parsed["2025-01-13"]["weights"] == {"f1": 1.0}


@pytest.mark.parametrize("bad", ["Parquet", "CSV", "unknown", "", None, 1])
def test_strict_alignment_format_rejected_before_writes(tmp_path, bad):
    with pytest.raises(ValueError, match="output_format"):
        AlignmentDataWriter(str(tmp_path), "invalid", output_format=bad)
    assert not (tmp_path / "invalid").exists()


@pytest.mark.parametrize("fmt", ["csv", "parquet"])
def test_strict_alignment_format_roundtrip(tmp_path, fmt):
    writer = AlignmentDataWriter(str(tmp_path), "valid", output_format=fmt, data_bindings={})
    dates = ("2026-01-06", "2026-01-05")
    raw = pd.DataFrame({"f": [4., 1.]}, index=["A", "B"])
    writer.add_stage2_raw_factors(*dates, raw, {})
    writer.add_stage3_preprocessed(*dates, raw / 10)
    writer.add_stage4_composite(*dates, raw.f)
    writer.add_rebalance_snapshot(*dates, list(raw.index), composite_scores=raw.f)
    files = writer.save()
    read = pd.read_parquet if fmt == "parquet" else pd.read_csv
    for key, column, values in [
        ("stage2_raw_factors", "f", [4., 1.]), ("stage3_preprocessed", "f", [.4, .1]),
        ("stage4_composite", "composite_score", [4., 1.]), ("factor_values_snapshot", "composite_score", [4., 1.]),
    ]:
        path = Path(files[key])
        assert path.suffix == "." + fmt
        assert read(path).set_index("stock_code")[column].to_dict() == dict(zip(raw.index, values))
