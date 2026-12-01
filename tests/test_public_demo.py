import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from examples.generate_data import make_prices
from examples.momentum import DemoMomentum
from tools.demo_cli import analyze, main, read_prices
from utils.pit import apply_pit_adjustment
from backtest_and_analysis.forward_returns_calculator import ForwardReturnsCalculator
from test_public_entry_harness_e2e import _prepare_external_workspace


def test_full_public_demo_and_no_output_overwrite(tmp_path):
    frame = make_prices(sessions=80)
    frame.to_csv(tmp_path / "input.csv", index=False)
    config = {
        "input_csv": "input.csv", "output_dir": "result",
        "calendar_file": str(Path(__file__).resolve().parents[1] / "config/demo_calendar.json"),
        "factor_file": str(Path(__file__).resolve().parents[1] / "examples/momentum.py"),
        "factor_class": "DemoMomentum", "periods": [1, 5], "execution_lag": 1,
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    result = analyze(path)
    expected_legacy_keys = {
        "factor", "rows", "assets", "periods", "output_dir", "execution_lag",
        "ic_mean", "ic_observations", "calendar_id", "calendar_sha256", "return_definition",
    }
    assert expected_legacy_keys <= set(result)
    assert result["assets"] == 20
    assert result["ic_observations"]["5D"] == 69
    assert np.isfinite(list(result["ic_mean"].values())).all()
    assert result["causal_gate"]["ok"] is True
    assert result["causal_gate"]["status"] == "passed"
    assert result["causal_gate"]["causal_passed"] is True
    assert result["causal_gate"]["resolved_mode"] == "vectorized"
    assert "elapsed_sec" not in result["causal_gate"]
    assert [row["horizon_bars"] for row in result["horizons"]] == [1, 5]
    for row in result["horizons"]:
        hac = row["adaptive_hac"]
        assert hac["method_version"] == "cs_hac_adaptive_v1"
        assert hac["bandwidth_method"] == "nw94_prewhitened"
        assert hac["lag"] >= row["horizon_bars"] - 1
        assert hac["p_value_method"] == "two_sided_student_t_hac"
        assert 0.0 <= hac["p_value"] <= 1.0
        assert np.isfinite(hac["t_stat"])
        holm = row["holm"]
        assert holm["method"] == "holm"
        assert 0.0 <= holm["adjusted_p_value"] <= 1.0
        assert holm["adjusted_p_value"] >= hac["p_value"]
        assert holm["inference_adjusted_p_value"] is None
        assert holm["significant"] is False
        usability = row["interval_usability"]
        assert usability["calibration_status"] == "uncalibrated"
        assert usability["descriptive_stats_usable"] is True
        assert usability["significance_interpretation_usable"] is False
    summary_file = tmp_path / "result/summary.json"
    assert summary_file.is_file()
    persisted = json.loads(summary_file.read_text(encoding="utf-8"))
    assert expected_legacy_keys <= set(persisted)
    assert persisted["causal_gate"] == result["causal_gate"]
    assert persisted["horizons"] == result["horizons"]
    with pytest.raises(FileExistsError):
        analyze(path)


@pytest.mark.parametrize("issue", ["duplicate", "code", "price", "date", "factor"])
def test_csv_rejects_invalid_input(tmp_path, issue):
    frame = make_prices(sessions=2, assets=2)
    if issue == "duplicate":
        frame = pd.concat([frame, frame.iloc[:1]])
    elif issue == "code":
        frame.loc[0, "stock_code"] = "X';DROP TABLE prices;--"
    elif issue == "price":
        frame.loc[0, "close"] = np.nan
    elif issue == "factor":
        frame.loc[0, "factor"] = 0
    else:
        frame.loc[0, "date"] = pd.NaT
    path = tmp_path / "bad.csv"
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError):
        read_prices(path)


def test_lagged_returns_have_exact_entry_and_exit():
    dates = pd.bdate_range("2020-01-01", periods=5)
    prices = pd.DataFrame({"A": [10., 20., 30., 40., 50.]}, index=dates).stack()
    prices.index.names = ["date", "asset"]
    from utils.trading_calendar import TradingCalendar
    result = ForwardReturnsCalculator(trading_calendar=TradingCalendar(dates, dates.min(), dates.max())).calculate_forward_returns(prices, (2,), execution_lag=1)
    assert result.loc[(dates[0], "A"), "2D"] == pytest.approx(1.0)
    assert result.index.get_level_values("date").max() == dates[1]


def test_pit_adjustment_uses_window_anchor_and_rejects_invalid_factor():
    frame = pd.DataFrame({"code": ["A", "A"], "date": pd.date_range("2020-01-01", periods=2),
                          "close": [100., 50.], "volume": [10., 20.], "factor": [1., 2.]})
    result = apply_pit_adjustment(frame)
    assert result.close.tolist() == [50., 50.]
    assert result.volume.tolist() == [20., 20.]
    frame.loc[0, "factor"] = 0
    with pytest.raises(ValueError):
        apply_pit_adjustment(frame)


def test_demo_signal_does_not_read_future_rows():
    frame = make_prices(sessions=20, assets=2).rename(columns={"stock_code": "code"})
    factor = object.__new__(DemoMomentum)
    full = factor.calculate_factor(frame)
    prefix = factor.calculate_factor(frame[frame.date <= full.index[10]])
    pd.testing.assert_frame_equal(full.loc[prefix.index], prefix)


def test_cli_rejects_constant_factor_without_publishing_results(tmp_path, capsys):
    make_prices(sessions=80).to_csv(tmp_path / 'input.csv', index=False)
    factor_file = tmp_path / 'constant.py'
    factor_file.write_text(
        'from examples.momentum import DemoMomentum\n'
        'class ConstantSignal(DemoMomentum):\n'
        '    def calculate_factor(self, data):\n'
        '        return data.pivot(index="date", columns="code", values="close") * 0 + 1\n'
    )
    config = tmp_path / 'constant.json'
    config.write_text(json.dumps({
        'input_csv': 'input.csv', 'output_dir': 'result',
        'calendar_file': str(Path(__file__).resolve().parents[1] / 'config/demo_calendar.json'),
        'factor_file': str(factor_file), 'factor_class': 'ConstantSignal',
        'periods': [1, 5], 'execution_lag': 1,
    }))
    assert main(['single-factor-analysis', '--config', str(config)]) == 1
    error = assert_cli_error(capsys, 1, "analysis_failed")
    assert "max_loss exceeded: loss=1, max_loss=0.35, retained=0/1600" in error["message"]
    assert not (tmp_path / 'result').exists()


@pytest.mark.parametrize('payload, expected', [
    ([], 'JSON object'),
    ({'input_csv': 'a', 'factor_file': 'b', 'factor_class': 'C', 'output_dir': 'out', 'periods': 1}, 'periods'),
    ({'input_csv': 123, 'factor_file': 'b', 'factor_class': 'C', 'output_dir': 'out'}, 'input_csv'),
    ({'input_csv': 'a', 'factor_file': 'b', 'output_dir': 'out'}, 'factor_class'),
])
def test_cli_config_errors_are_actionable_without_tracebacks(tmp_path, capsys, payload, expected):
    config = tmp_path/'bad.json'
    config.write_text(json.dumps(payload))
    assert main(['single-factor-analysis', '--config', str(config)]) == 2
    assert expected in assert_cli_error(capsys, 2, "invalid_input")["message"]


def test_cli_stdout_is_one_json_document(tmp_path, monkeypatch):
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[1]
    monkeypatch.setenv("PYTHONPATH", str(root))
    monkeypatch.delenv("PYTHONUNBUFFERED", raising=False)
    make_prices(sessions=80).to_csv(tmp_path / "input.csv", index=False)
    (tmp_path / "noisy.py").write_text(
        "import ctypes\nfrom examples.momentum import DemoMomentum\n"
        "print('user module log')\nctypes.CDLL(None).puts(b'buffered native log')\n"
        "class NoisyMomentum(DemoMomentum):\n    pass\n"
    )
    config = tmp_path / "config.json"
    config.write_text(json.dumps({
        "input_csv": "input.csv", "factor_file": "noisy.py", "factor_class": "NoisyMomentum",
        "calendar_file": str(root / "config/demo_calendar.json"), "output_dir": "out", "periods": [1, 5],
    }))
    process = subprocess.run(
        [sys.executable, "-m", "tools.demo_cli", "single-factor-analysis", "--config", str(config)],
        cwd=tmp_path, capture_output=True, text=True, check=False,
    )
    assert process.returncode == 0, process.stderr
    payload = json.loads(process.stdout)
    assert payload["ok"] is True and payload["exit_code"] == 0
    assert payload["factor"] == "NoisyMomentum" and payload["next_actions"]
    assert "user module log" in process.stderr
    assert "buffered native log" in process.stderr


def test_generate_existing_file_has_short_error(tmp_path):
    import subprocess
    import sys
    path = tmp_path/'existing.csv'
    path.write_text('keep me')
    result = subprocess.run([sys.executable, '-m', 'examples.generate_data', '--output', str(path)], capture_output=True, text=True)
    assert result.returncode != 0
    assert 'choose a new writable file path' in result.stderr and 'Traceback' not in result.stderr
    assert path.read_text() == 'keep me'


def test_cli_rejects_constant_returns_without_publishing_results(tmp_path, capsys):
    prices = make_prices(sessions=80)
    prices['close'] = prices['stock_code'].map(
        {code: float(i + 1) for i, code in enumerate(sorted(prices.stock_code.unique()))}
    )
    prices['factor'] = 1.0
    prices.to_csv(tmp_path / 'input.csv', index=False)
    factor_file = tmp_path / 'levels.py'
    factor_file.write_text(
        'from examples.momentum import DemoMomentum\n'
        'class LevelSignal(DemoMomentum):\n'
        '    def calculate_factor(self, data):\n'
        '        return data.pivot(index="date", columns="code", values="close")\n'
    )
    config = tmp_path / 'levels.json'
    config.write_text(json.dumps({
        'input_csv': 'input.csv', 'output_dir': 'result',
        'calendar_file': str(Path(__file__).resolve().parents[1] / 'config/demo_calendar.json'),
        'factor_file': str(factor_file), 'factor_class': 'LevelSignal',
        'periods': [1, 5], 'execution_lag': 1,
    }))
    assert main(['single-factor-analysis', '--config', str(config)]) == 1
    assert "no usable IC observations" in assert_cli_error(capsys, 1, "analysis_failed")["message"]
    assert not (tmp_path / 'result').exists()


@pytest.mark.parametrize("declare_causal", [True, False], ids=["declared-causal", "undeclared-default"])
def test_cli_causal_gate_rejects_lookahead_and_allows_causal_factor(tmp_path, declare_causal):
    root = Path(__file__).resolve().parents[1]
    env = {k: v for k, v in __import__("os").environ.items() if k != "PYTHONPATH"}
    env["PYTHONPATH"] = str(root)
    make_prices(sessions=80).to_csv(tmp_path / "input.csv", index=False)
    factor_file = tmp_path / "causal_factors.py"
    if declare_causal:
        factor_source = (
            "from examples.momentum import DemoMomentum\n\n"
            "class LookaheadCausalFactor(DemoMomentum):\n"
            "    CAUSAL_VECTORIZED = True\n\n"
            "    def calculate_factor(self, data):\n"
            '        prices = data.pivot(index="date", columns="code", values="close").sort_index()\n'
            "        return prices.shift(-2) / prices.shift(-1) - 1\n\n"
            "class ValidCausalFactor(DemoMomentum):\n"
            "    CAUSAL_VECTORIZED = True\n\n"
            "    def calculate_factor(self, data):\n"
            '        prices = data.pivot(index="date", columns="code", values="close").sort_index()\n'
            "        return prices.pct_change(periods=5, fill_method=None)\n"
        )
    else:
        factor_source = (
            "from utils.factor_base import FactorBase\n\n"
            "class _BaseDailyFactor(FactorBase):\n"
            "    def _get_cache_inputs(self):\n"
            "        return {}\n\n"
            "    def _get_raw_data_for_factor(self):\n"
            '        return self._fetch_raw_data(["close", "factor"], table_name="price_data_daily")\n\n'
            "class LookaheadCausalFactor(_BaseDailyFactor):\n"
            "    def calculate_factor(self, data):\n"
            '        prices = data.pivot(index="date", columns="code", values="close").sort_index()\n'
            "        return prices.shift(-2) / prices - 1.0\n\n"
            "class ValidCausalFactor(_BaseDailyFactor):\n"
            "    def calculate_factor(self, data):\n"
            '        prices = data.pivot(index="date", columns="code", values="close").sort_index()\n'
            "        return prices.pct_change(periods=5, fill_method=None)\n"
        )
    factor_file.write_text(factor_source, encoding="utf-8")
    calendar_file = str(root / "config/demo_calendar.json")

    rejected_dir = tmp_path / "rejected_out"
    rejected_config = tmp_path / "rejected.json"
    rejected_config.write_text(
        json.dumps({
            "input_csv": "input.csv",
            "output_dir": str(rejected_dir),
            "calendar_file": calendar_file,
            "factor_file": str(factor_file),
            "factor_class": "LookaheadCausalFactor",
            "periods": [1, 5],
            "execution_lag": 1,
        }),
        encoding="utf-8",
    )
    rejected = subprocess.run(
        [sys.executable, "-m", "tools.demo_cli", "single-factor-analysis", "--config", str(rejected_config)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert rejected.returncode == 4
    rejected_payload = json.loads(rejected.stdout)
    assert rejected_payload["ok"] is False
    assert rejected_payload["exit_code"] == 4
    assert rejected_payload["error"]["code"] == "causal_fast_path_gate_failed"
    assert rejected_payload["causal_gate"] == rejected_payload["error"]["details"]["causal_gate"]
    assert rejected_payload["causal_gate"]["status"] == "failed_rejected"
    assert rejected_payload["causal_gate"]["causal_passed"] is False
    assert rejected_payload["causal_gate"]["resolved_mode"] == "rejected"
    assert rejected_payload["causal_gate"]["failure_reason"]
    assert rejected_payload["causal_gate"]["violating_dates"]
    assert "Causal fast-path gate rejected LookaheadCausalFactor" in rejected_payload["error"]["message"]
    assert "lookahead" in rejected_payload["error"]["fix"].lower()
    for text in (rejected_payload["error"]["fix"], rejected.stderr):
        assert "disable" not in text.lower()
        assert "causal_vectorized" not in text.lower()
    assert "Traceback" not in rejected.stderr
    assert not (rejected_dir / "summary.json").exists()
    assert not rejected_dir.exists()

    valid_dir = tmp_path / "valid_out"
    valid_config = tmp_path / "valid.json"
    valid_config.write_text(
        json.dumps({
            "input_csv": "input.csv",
            "output_dir": str(valid_dir),
            "calendar_file": calendar_file,
            "factor_file": str(factor_file),
            "factor_class": "ValidCausalFactor",
            "periods": [1, 5],
            "execution_lag": 1,
        }),
        encoding="utf-8",
    )
    valid = subprocess.run(
        [sys.executable, "-m", "tools.demo_cli", "single-factor-analysis", "--config", str(valid_config)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert valid.returncode == 0, valid.stderr
    valid_payload = json.loads(valid.stdout)
    assert valid_payload["ok"] is True
    assert valid_payload["exit_code"] == 0
    assert valid_payload["factor"] == "ValidCausalFactor"
    assert valid_payload["causal_gate"]["ok"] is True
    assert valid_payload["causal_gate"]["status"] == "passed"
    assert valid_payload["causal_gate"]["causal_passed"] is True
    assert valid_payload["causal_gate"]["resolved_mode"] == "vectorized"
    assert [row["horizon_bars"] for row in valid_payload["horizons"]] == [1, 5]
    assert all(row["adaptive_hac"]["bandwidth_method"] == "nw94_prewhitened" for row in valid_payload["horizons"])
    assert all(row["holm"]["method"] == "holm" for row in valid_payload["horizons"])
    assert (valid_dir / "summary.json").is_file()


def test_cli_preserves_exit_code_four_from_handler(monkeypatch, capsys):
    from tools import demo_cli

    monkeypatch.setattr(
        demo_cli,
        "_dispatch",
        lambda _argv: (
            "time-series-analysis",
            {
                "ok": False,
                "exit_code": 4,
                "error": {
                    "code": "causal_fast_path_gate_failed",
                    "message": "gate failed",
                    "details": {"causal_gate": {"ok": False, "status": "failed_rejected", "truncation_cutoffs": ["2026-01-05"]}},
                },
            },
        ),
    )
    assert main(["time-series-analysis", "--config", "dummy.json"]) == 4
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False
    assert payload["exit_code"] == 4
    assert payload["causal_gate"]["violating_dates"] == ["2026-01-05"]


def test_cli_external_relative_factor_repeats_and_reads_by_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    caller = _prepare_external_workspace(tmp_path)
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).resolve().parents[1]))

    def run(*args: str) -> dict:
        process = subprocess.run(
            [sys.executable, "-m", "tools.demo_cli", *args],
            cwd=caller, capture_output=True, text=True, timeout=120, check=False,
        )
        assert process.returncode == 0, process.stderr
        payload = json.loads(process.stdout)
        assert payload["ok"] is True
        return payload

    database = "results/evaluation.duckdb"
    args = (
        "time-series-analysis", "--config", "config.json", "--slot", "slot.json",
        "--factor", "my_probe_factor.py", "--results-db", database,
    )
    first = run(*args, "--output-dir", "first")
    second = run(*args, "--output-dir", "second")
    assert first["metrics"]["causal_gate"]["status"] == "passed"
    inserted = first["metrics"]["results_db"]
    repeated = second["metrics"]["results_db"]
    assert inserted["status"] == "inserted"
    assert repeated["status"] == "noop"
    assert repeated["identity_hash"] == inserted["identity_hash"]

    summary = json.loads((caller / "first/summary.json").read_text(encoding="utf-8"))
    assert summary["config"]["factor_file"] == str(caller / "my_probe_factor.py")
    assert summary["config"]["factor_id"] == "ProbeRollingFactor"
    read = run("read-bar-evaluations", "--results-db", database, "--factor-name", "ProbeRollingFactor")
    assert read["metrics"]["run_count"] == 1
    assert read["metrics"]["runs"][0]["identity_hash"] == inserted["identity_hash"]


def test_daily_demo_allocates_distinct_outputs(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    outputs = []
    for _ in range(2):
        assert main(["daily-demo"]) == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["assets"] == 20
        output = Path(payload["output_dir"])
        assert (output / "summary.json").is_file()
        outputs.append(output)
    assert outputs[0] != outputs[1]
    assert (outputs[0] / "summary.json").is_file()


def test_daily_demo_explicit_overwrite_preserves_unrelated_files(tmp_path, capsys):
    output = tmp_path / "daily"
    args = ["daily-demo", "--output-dir", str(output)]
    assert main(args) == 0
    summary = output / "summary.json"
    before = summary.read_bytes()
    keep = output / "keep.txt"
    keep.write_text("keep")
    capsys.readouterr()
    assert main(args) == 2
    assert "--overwrite" in assert_cli_error(capsys, 2, "invalid_input")["message"]
    assert summary.read_bytes() == before
    summary.write_text("old")
    assert main([*args, "--overwrite"]) == 0
    assert summary.read_bytes() == before
    assert keep.read_text() == "keep"


def test_single_asset_has_structured_cross_section_error(tmp_path, capsys):
    make_prices(assets=1).to_csv(tmp_path / "one.csv", index=False)
    root = Path(__file__).resolve().parents[1]
    config = tmp_path / "config.json"
    config.write_text(json.dumps({
        "input_csv": "one.csv", "factor_class": "DemoMomentum",
        "factor_file": str(root / "examples/momentum.py"),
        "calendar_file": str(root / "config/demo_calendar.json"),
    }))
    assert main(["single-factor-analysis", "--config", str(config)]) == 1
    error = assert_cli_error(capsys, 1, "insufficient_cross_section_assets")
    assert "time-series-analysis" in error["message"]
    assert "at least 2" in error["message"]
    assert not (tmp_path / "outputs").exists()


def test_bar_demo_reruns_and_reads_synthetic_database(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    output_dirs = []
    for _ in range(2):
        assert main(["bar-demo"]) == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["metrics"]["analysis_mode"] == "time_series"
        assert payload["metrics"]["diagnostics_report"]
        output_dirs.append(Path(next(item["path"] for item in payload["artifacts"]
                                     if item["artifact_type"] == "evaluation_summary")).parent)
    assert output_dirs[0] != output_dirs[1]
    assert all((path / "summary.json").is_file() for path in output_dirs)
    database = Path(payload["metrics"]["results_db"]["path"]).relative_to(tmp_path)
    original = database.read_bytes()
    assert main(["read-bar-evaluations", "--results-db", str(database), "--factor-name", "factor_value", "--limit", "1"]) == 0
    read = json.loads(capsys.readouterr().out)
    assert read["ok"] and read["metrics"]["run_count"] == 1
    identity = read["metrics"]["runs"][0]["identity_hash"]
    assert {row["identity_hash"] for row in read["metrics"]["ic_by_horizon"]} == {identity}
    assert not read["artifacts"]
    assert main(["read-bar-evaluations", "--results-db", str(database), "--factor-name", "other"]) == 0
    assert json.loads(capsys.readouterr().out)["metrics"]["run_count"] == 0
    before = sorted(tmp_path.rglob("*"))
    assert main(["read-bar-evaluations", "--results-db", str(database), "--limit", "1", "--dry-run",
                 "--output-root", "reader", "--json-out", "read-plan.json"]) == 0
    read_plan = json.loads(capsys.readouterr().out)["plan"]
    assert read_plan["results_db"] == str(database.resolve())
    assert sorted(tmp_path.rglob("*")) == before
    assert database.read_bytes() == original


def test_bar_cli_requires_overwrite_for_explicit_existing_output(tmp_path, monkeypatch, capsys):
    from examples.synthetic_bars import write_demo_bars
    monkeypatch.chdir(tmp_path)
    config = write_demo_bars(tmp_path / "bars.csv")
    config.update(bars_csv="bars.csv", output_dir="evaluation")
    Path("bar.json").write_text(json.dumps(config))
    args = ["time-series-analysis", "--config", "bar.json"]
    assert main(args) == 0
    capsys.readouterr()
    summary = Path("evaluation/summary.json")
    summary.write_text("old")
    assert main(args) == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["error"]["code"] == "time_series_precondition_failed"
    assert "--overwrite" in payload["error"]["message"]
    assert summary.read_text() == "old"
    assert main([*args, "--overwrite"]) == 0
    assert json.loads(summary.read_text())["analysis_mode"] == "time_series"


@pytest.mark.parametrize("options", [[], ["--dry-run"]], ids=["execute", "dry-run"])
def test_bar_cli_rejects_an_explicit_run_directory_before_replacing_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
    options: list[str],
) -> None:
    from examples.synthetic_bars import write_demo_bars
    monkeypatch.chdir(tmp_path)
    Path("config.json").write_text(json.dumps(write_demo_bars(Path("bars.csv"))))
    summary = Path("h/time-series-analysis/r/summary.json")
    summary.parent.mkdir(parents=True)
    marker = b'{"marker": "historical"}\r\n'
    summary.write_bytes(marker)

    args = ["time-series-analysis", "--config", "config.json", "--output-root", "h",
            "--run-id", "r", "--output-dir", str(summary.parent)]
    assert main([*args, *options]) == 2
    payload = json.loads(capsys.readouterr().out)
    assert "--overwrite" in payload["error"]["message"]
    assert summary.read_bytes() == marker
    assert not (summary.parent / "attempts").exists()
    if not options:
        assert main([*args, "--overwrite"]) == 0
        result = json.loads(capsys.readouterr().out)
        assert result.pop("next_actions")
        assert json.loads(summary.read_text()) == result


def test_bar_demo_keeps_scratch_and_cache_under_caller_output_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    from utils import local_outputs

    monkeypatch.chdir(tmp_path)
    package = tmp_path / "package"
    monkeypatch.setattr(local_outputs, "__file__", str(package / "utils/local_outputs.py"))
    monkeypatch.delenv("TASK_MANAGER_ROOT", raising=False)
    assert main(["bar-demo"]) == 0
    result = json.loads(capsys.readouterr().out)
    summary = Path(next(item["path"] for item in result["artifacts"] if item["artifact_type"] == "summary"))
    bindings = json.loads(summary.with_name("output_bindings.json").read_text())
    harness_root = summary.parent.parents[3]
    assert Path(bindings["scratch"]).parent == harness_root / "tmp"
    assert Path(bindings["cache"]).parent == harness_root / "cache"
    assert not package.exists()


def test_bar_cli_config_database_resolves_from_caller_for_guard_write_and_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    from examples.synthetic_bars import write_demo_bars
    from tools.agent_harness import cli
    monkeypatch.chdir(tmp_path)
    config_path = Path("configs/research.json")
    config_path.parent.mkdir()
    config = write_demo_bars(Path("bars.csv"))
    config.update(output_dir="evaluation", results_db="evaluation/summary.json")
    config_path.write_text(json.dumps(config))
    args = ["time-series-analysis", "--config", str(config_path)]
    assert main(args) == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["error"]["code"] == "bar_evaluation_store_precondition_failed"
    assert "overlaps an output path" in payload["error"]["message"]
    assert not Path("evaluation").exists()

    config["results_db"] = "review-eval.duckdb"
    config_path.write_text(json.dumps(config))
    assert main(args) == 0
    result = json.loads(capsys.readouterr().out)
    database = tmp_path / config["results_db"]
    assert Path(result["metrics"]["results_db"]["path"]) == database
    original = database.read_bytes()
    assert main(["read-bar-evaluations", "--results-db", database.name]) == 0
    assert json.loads(capsys.readouterr().out)["ok"]
    assert database.read_bytes() == original
    assert not (cli.REPO_ROOT / database.name).exists()

    config.update(factor_id="second_signal", output_dir="evaluation-2")
    config_path.write_text(json.dumps(config))
    assert main(args) == 0
    capsys.readouterr()
    read_args = ["read-bar-evaluations", "--results-db", database.name, "--limit", "1"]
    assert main(read_args) == 0
    latest = json.loads(capsys.readouterr().out)["metrics"]
    assert latest["run_count"] == 1
    assert Path(latest["runs"][0]["summary_path"]).parent == tmp_path / "evaluation-2"
    assert main([*read_args, "--offset", "1"]) == 0
    previous = json.loads(capsys.readouterr().out)["metrics"]
    assert previous["run_count"] == 1
    assert Path(previous["runs"][0]["summary_path"]).parent == tmp_path / "evaluation"
    assert main([*read_args, "--factor-name", "factor_value"]) == 0
    matching = json.loads(capsys.readouterr().out)["metrics"]
    assert matching["run_count"] == 1
    assert Path(matching["runs"][0]["summary_path"]).parent == tmp_path / "evaluation"

    summary = Path(latest["runs"][0]["summary_path"])
    summary.write_text(summary.read_text() + "\n")
    assert main([*read_args, "--factor-name", "second_signal"]) == 0
    assert json.loads(capsys.readouterr().out)["metrics"]["run_count"] == 1

    import duckdb

    # Legacy rows still require verified summary evidence when the stored ID is absent.
    with duckdb.connect(str(database)) as conn:
        conn.execute("UPDATE bar_evaluation_runs SET factor_id = NULL WHERE factor_id = 'second_signal'")
    assert main([*read_args, "--factor-name", "second_signal"]) == 0
    assert json.loads(capsys.readouterr().out)["metrics"]["run_count"] == 0


def assert_cli_error(capsys, code, error_code):
    output = capsys.readouterr()
    payload = json.loads(output.out)
    assert payload["ok"] is False and payload["exit_code"] == code
    error = payload["error"]
    assert error["code"] == error_code
    assert error["message"] and error["fix"] and error["retryable"] is False
    assert len(output.err.splitlines()) == 1 and "Traceback" not in output.err
    return error


@pytest.mark.parametrize("args", [[], ["unknown"], ["single-factor-analysis"], ["read-bar-evaluations"]])
def test_argument_errors_are_json(args, capsys):
    assert main(["--compact", *args]) == 2
    assert "--help" in assert_cli_error(capsys, 2, "invalid_arguments")["fix"]


def test_help_lists_only_public_workflows(capsys):
    assert main(["--help"]) == 0
    help_text = capsys.readouterr().out
    assert all(command in help_text for command in (
        "daily-demo", "bar-demo", "import-demo", "mining-demo", "backtest-demo",
        "time-series-analysis", "dashboard",
    ))
    assert "SML20" not in help_text and "Factor1" not in help_text
    assert main(["time-series-analysis", "--help"]) == 0
    assert "--config" in capsys.readouterr().out


@pytest.mark.parametrize("argv", [["--version"], ["-V"], ["--version", "--compact"]])
def test_version_prints_plain_line_and_falls_back_when_uninstalled(
    argv: list[str], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    from importlib import metadata
    from tools import demo_cli

    monkeypatch.setattr(demo_cli.metadata, "version", lambda pkg: "9.9.9" if pkg == "alphakiln" else "0.0.0")
    assert main(argv) == 0
    out = capsys.readouterr()
    assert out.out == "alphakiln 9.9.9\n"
    assert out.err == ""

    def missing(_pkg: str) -> str:
        raise metadata.PackageNotFoundError("alphakiln")

    monkeypatch.setattr(demo_cli.metadata, "version", missing)
    assert main(argv) == 0
    fallback = capsys.readouterr()
    assert fallback.out == "alphakiln 0.3.0\n"
    assert fallback.err == ""


def test_version_after_double_dash_is_rejected_as_json_error(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--", "--version"]) == 2
    assert_cli_error(capsys, 2, "invalid_arguments")


def test_compact_output_replaces_nonfinite_metrics(monkeypatch, capsys):
    from tools import demo_cli

    monkeypatch.setattr(demo_cli, "_daily_demo", lambda *_args, **_kwargs: {
        "ic_mean": {"1D": float("nan"), "5D": np.float32("inf"), "10D": -float("inf")},
    })
    assert main(["daily-demo", "--compact"]) == 0
    output = capsys.readouterr().out
    assert len(output.splitlines()) == 1
    assert json.loads(output)["ic_mean"] == {"1D": None, "5D": None, "10D": None}


@pytest.mark.parametrize("command", ["daily-demo", "bar-demo", "import-demo", "mining-demo", "backtest-demo"])
def test_demo_dry_run_checks_output_without_writing(command, tmp_path, monkeypatch, capsys):
    from importlib.util import find_spec

    if command == "backtest-demo" and find_spec("vectorbt") is None:
        pytest.skip("backtest-demo dry-run requires [backtest]")
    monkeypatch.chdir(tmp_path)
    assert main([command, "--dry-run", "--output-dir", "new/nested"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["ok"] and result["dry_run"] and result["exit_code"] == 0
    assert result["plan"]["output_dir"] == str(tmp_path / "new/nested")
    assert list(tmp_path.iterdir()) == []

    Path("existing").mkdir()
    assert main([command, "--dry-run", "--output-dir", "existing"]) == 2
    assert "--overwrite" in assert_cli_error(capsys, 2, "invalid_input")["message"]
    assert main([command, "--dry-run", "--output-dir", "existing", "--overwrite"]) == 0
    assert list(Path("existing").iterdir()) == []


def test_single_dry_run_validates_calendar_without_importing_factor(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    make_prices(sessions=8).to_csv("prices.csv", index=False)
    Path("trusted.py").write_text("raise AssertionError('dry-run imported factor')\n")
    config = {"factor_file": "trusted.py", "factor_class": "DemoMomentum", "input_csv": "prices.csv",
              "calendar_file": str(Path(__file__).resolve().parents[1] / "config/demo_calendar.json")}
    Path("config.json").write_text(json.dumps(config))
    before = sorted(tmp_path.iterdir())
    argv = ["single-factor-analysis", "--dry-run", "--config", "config.json", "--output-dir", "out"]
    assert main(argv) == 0
    plan = json.loads(capsys.readouterr().out)["plan"]
    assert plan["calendar_sha256"] and plan["assets"] == 20
    assert sorted(tmp_path.iterdir()) == before

    prices = pd.read_csv("prices.csv").assign(date=lambda frame: frame.date.str.replace("2020", "2040"))
    prices.to_csv("prices.csv", index=False)
    assert main(argv) == 2
    assert "calendar" in assert_cli_error(capsys, 2, "invalid_input")["message"].lower()
    assert sorted(tmp_path.iterdir()) == before


def test_bar_analysis_dry_run_validates_inputs_without_writing(tmp_path, monkeypatch, capsys):
    from examples.synthetic_bars import write_demo_bars

    monkeypatch.chdir(tmp_path)
    config = write_demo_bars(Path("bars.csv"))
    config.update(direction=-1, bootstrap={"n_boot": 1, "block_length": 5})
    Path("config.json").write_text(json.dumps(config))
    argv = ["time-series-analysis", "--config", "config.json", "--results-db", "db.duckdb",
            "--output-root", "scratch", "--json-out", "plan.json", "--dry-run"]
    assert main(argv) == 0
    assert json.loads(capsys.readouterr().out)["plan"]["horizons"] == [1, 2, 5]
    assert sorted(path.name for path in tmp_path.iterdir()) == ["bars.csv", "config.json"]
    Path("bars.csv").unlink()
    assert main(argv) == 2
    assert_cli_error(capsys, 2, "time_series_precondition_failed")
    assert sorted(path.name for path in tmp_path.iterdir()) == ["config.json"]


def test_bar_analysis_dry_run_rejects_invalid_evaluator_options(tmp_path, monkeypatch, capsys):
    from examples.synthetic_bars import write_demo_bars

    monkeypatch.chdir(tmp_path)
    config = write_demo_bars(Path("bars.csv"))
    config["n_quantiles"] = 0
    Path("config.json").write_text(json.dumps(config))
    argv = ["time-series-analysis", "--config", "config.json", "--output-dir", "evaluation",
            "--output-root", "scratch", "--json-out", "plan.json", "--dry-run"]
    assert main(argv) == 2
    error = assert_cli_error(capsys, 2, "time_series_precondition_failed")
    assert "n_quantiles must be an integer >= 2" in error["message"]
    assert sorted(path.name for path in tmp_path.iterdir()) == ["bars.csv", "config.json"]


@pytest.mark.parametrize(("options", "message"), [
    ({"direction": 0}, "direction must be -1 or 1"),
    ({"bootstrap": {"n_boot": 0}}, "n_boot must be an integer >= 1"),
    ({"bootstrap": {"block_length": 2}}, "block_length must be >= horizon (5)"),
    ({"bootstrap": {"alpha": 1}}, "alpha must be in (0, 1)"),
    ({"bootstrap": {"seed": -1}}, "seed must be an integer >= 0"),
    ({"bootstrap": {"min_valid_replicates": 1}}, "min_valid_replicates must be an integer >= 2"),
    ({"analysis_mode": "cross_sectional", "hac_lag": -1}, "hac_lag must be an integer >= 0"),
    ({"split": {"train_end": "2026-12-01T14:40Z", "oos_start": "2026-12-01T14:50Z"},
      "standardization": "invalid"}, "standardization must be None, 'zscore', or 'median_mad'"),
    ({"split": {"train_end": "2026-12-01T14:50Z", "oos_start": "2026-12-01T14:40Z"}},
     "Expected train_end < oos_start"),
], ids=["direction", "n-boot", "block-length", "bootstrap-alpha", "bootstrap-seed",
        "min-valid-replicates", "hac-lag", "standardization", "split-order"])
def test_bar_analysis_dry_run_rejects_invalid_inference_options(
    options, message, tmp_path, monkeypatch, capsys,
):
    from examples.synthetic_bars import write_demo_bars

    monkeypatch.chdir(tmp_path)
    config = write_demo_bars(Path("bars.csv"))
    config.update(options)
    Path("config.json").write_text(json.dumps(config))
    argv = ["time-series-analysis", "--config", "config.json", "--output-dir", "evaluation",
            "--output-root", "scratch", "--json-out", "plan.json"]
    before = {path: path.read_bytes() for path in tmp_path.iterdir()}
    dry_exit = main([*argv, "--dry-run"])
    dry_payload = json.loads(capsys.readouterr().out)
    assert set(tmp_path.rglob("*")) == before.keys()
    assert all(path.read_bytes() == content for path, content in before.items())
    assert main(argv) == 2
    execution_error = assert_cli_error(capsys, 2, "time_series_precondition_failed")
    assert execution_error["message"] == message
    assert dry_exit == dry_payload["exit_code"] == 2
    assert dry_payload["ok"] is False
    assert dry_payload["error"]["code"] == execution_error["code"]
    assert dry_payload["error"]["message"] == execution_error["message"]


@pytest.mark.parametrize(("output", "message"), [
    ("bars.csv", "must be a directory"),
    ("blocked/child", "not writable"),
], ids=["ordinary-file", "unwritable-parent"])
def test_bar_analysis_dry_run_rejects_unusable_output(output, message, tmp_path, monkeypatch, capsys):
    from examples.synthetic_bars import write_demo_bars

    monkeypatch.chdir(tmp_path)
    Path("config.json").write_text(json.dumps(write_demo_bars(Path("bars.csv"))))
    original_bars = Path("bars.csv").read_bytes()
    blocked = Path("blocked")
    blocked.mkdir(mode=0o500)
    argv = ["time-series-analysis", "--config", "config.json", "--output-dir", output, "--overwrite",
            "--output-root", "scratch", "--json-out", "plan.json", "--dry-run"]
    try:
        assert main(argv) == 2
        error = assert_cli_error(capsys, 2, "time_series_precondition_failed")
        assert message in error["message"]
        assert list(blocked.iterdir()) == []
        assert Path("bars.csv").read_bytes() == original_bars
        assert sorted(path.name for path in tmp_path.iterdir()) == ["bars.csv", "blocked", "config.json"]
    finally:
        blocked.chmod(0o700)


@pytest.mark.parametrize(("database_exists", "filters", "message"), [
    (False, [], "results_db does not exist"),
    (True, ["--limit", "0"], "limit must be a positive integer"),
    (True, ["--offset", "-1"], "offset must be a non-negative integer"),
    (True, ["--factor-name", " "], "factor_name must be nonempty"),
    (True, ["--start-utc", "2026-02-02", "--end-utc", "2026-02-01"], "start_utc must not follow end_utc"),
], ids=["missing-db", "invalid-limit", "invalid-offset", "blank-factor", "reversed-dates"])
def test_bar_read_dry_run_rejects_invalid_inputs(
    database_exists, filters, message, tmp_path, monkeypatch, capsys,
):
    monkeypatch.chdir(tmp_path)
    database = Path("missing.duckdb")
    if database_exists:
        assert main(["bar-demo"]) == 0
        database = Path(json.loads(capsys.readouterr().out)["metrics"]["results_db"]["path"])
    before = sorted(tmp_path.rglob("*"))
    original = database.read_bytes() if database_exists else None
    argv = ["read-bar-evaluations", "--results-db", str(database), *filters,
            "--output-root", "reader", "--json-out", "plan.json", "--dry-run"]
    assert main(argv) == 2
    error = assert_cli_error(capsys, 2, "bar_evaluation_read_precondition_failed")
    assert message in error["message"]
    assert sorted(tmp_path.rglob("*")) == before
    if database_exists:
        assert database.read_bytes() == original
    else:
        assert not database.exists()


def test_dashboard_dry_run_uses_env_and_checks_port_and_dependency(tmp_path, monkeypatch, capsys):
    from tools import demo_cli

    monkeypatch.chdir(tmp_path)
    db = tmp_path / "results.duckdb"
    db.write_bytes(b"fixture")
    monkeypatch.setenv("QUANT_BAR_RESULTS_DB", str(db))
    monkeypatch.setattr(demo_cli.subprocess, "run", lambda *_args, **_kwargs: pytest.fail("dashboard launched"))
    monkeypatch.setattr(demo_cli, "find_spec", lambda name: None)
    assert main(["dashboard", "--dry-run"]) == 1
    fix = assert_cli_error(capsys, 1, "missing_optional_dependency")["fix"]
    assert "python3 -m pip install '.[viz]'" in fix
    assert "python3 -m pip install 'alphakiln[viz]'" in fix

    monkeypatch.setattr(demo_cli, "find_spec", lambda name: object())
    assert main(["dashboard", "--dry-run", "--port", "8877"]) == 0
    plan = json.loads(capsys.readouterr().out)["plan"]
    assert plan["port"] == 8877 and plan["read_only"] is True and plan["results_db"] == str(db)
    assert plan["command"][-2:] == ["--results-db", str(db)]
    assert main(["dashboard", "--dry-run", "--results-db", "missing"]) == 2
    assert "missing" in assert_cli_error(capsys, 2, "invalid_input")["message"]
    assert main(["dashboard", "--dry-run", "--port", "65536"]) == 2
    assert "--port" in assert_cli_error(capsys, 2, "invalid_input")["message"]
    assert db.read_bytes() == b"fixture"
    assert list(tmp_path.iterdir()) == [db]


@pytest.mark.parametrize("bad_offset", [-1, 0])
def test_slot_dry_run_rejects_invalid_entry_offset_matching_live(
    bad_offset: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    from test_public_entry_harness_e2e import _run_public_cli

    caller_dir = _prepare_external_workspace(tmp_path)
    marker = caller_dir / "factor_ran.marker"
    (caller_dir / "probe_with_marker.py").write_text(
        "import pandas as pd\n"
        "from pathlib import Path\n"
        "from utils.factor_base import FactorBase\n\n"
        "class MarkerProbeFactor(FactorBase):\n"
        "    CAUSAL_VECTORIZED = True\n"
        "    def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:\n"
        f"        Path({str(marker)!r}).write_text('ran', encoding='utf-8')\n"
        "        vals = self.session_rolling(data, 'close', 3, min_periods=1, within_session=False)\n"
        "        return data[['timestamp_utc', 'instrument_id']].assign(factor_value=vals)\n",
        encoding="utf-8",
    )
    cmd = [
        "time-series-analysis",
        "--config", "config.json",
        "--slot", "slot.json",
        "--factor", "probe_with_marker.py",
        "--entry-offset-bars", str(bad_offset),
        "--output-dir", "out/eval",
    ]

    dry_rc, dry_payload, _ = _run_public_cli(caller_dir, [*cmd, "--dry-run"])
    assert dry_rc == 2
    assert dry_payload["ok"] is False
    assert dry_payload["error"]["code"] == "time_series_precondition_failed"
    assert "entry_offset_bars must be >= 1" in dry_payload["error"]["message"]
    assert not marker.exists()
    assert not (caller_dir / "out" / "eval").exists()

    monkeypatch.chdir(caller_dir)
    assert main([*cmd, "--json-out", "plan.json", "--dry-run"]) == 2
    demo_error = assert_cli_error(capsys, 2, "time_series_precondition_failed")
    assert "entry_offset_bars must be >= 1" in demo_error["message"]
    assert not marker.exists()
    assert not (caller_dir / "plan.json").exists()
    assert not (caller_dir / "out" / "eval").exists()

    live_rc, live_payload, _ = _run_public_cli(caller_dir, cmd)
    assert live_rc == 2
    assert live_payload["ok"] is False
    assert live_payload["error"]["code"] == "time_series_precondition_failed"
    assert "entry_offset_bars must be >= 1" in live_payload["error"]["message"]
    assert not (caller_dir / "out" / "eval" / "summary.json").exists()


def test_import_demo_initializes_market_db_and_respects_overwrite(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    import duckdb
    from utils.bars.source import BarSource

    out_dir = tmp_path / "import_out"
    assert main(["import-demo", "--output-dir", str(out_dir), "--compact"]) == 0
    stdout = capsys.readouterr().out
    assert len(stdout.splitlines()) == 1
    payload = json.loads(stdout)
    assert payload["ok"] is True and payload["exit_code"] == 0 and payload["next_actions"]
    assert payload["instruments"] == ["BTC-USD.SPOT", "ETH-USD.SPOT"]
    assert payload["imported_rows"] == 142
    assert payload["frequencies"] == ["120min", "60min"]
    assert payload["quality_counts"]["60min"]["complete"] == {
        "sessions": 5, "expected_bars": 120, "actual_bars": 120, "incomplete_buckets": 0,
    }
    assert payload["quality_counts"]["60min"]["partial"] == {
        "sessions": 1, "expected_bars": 24, "actual_bars": 22, "incomplete_buckets": 2,
    }
    assert payload["quality_counts"]["120min"]["complete"] == {
        "sessions": 5, "expected_bars": 60, "actual_bars": 60, "incomplete_buckets": 0,
    }
    assert payload["quality_counts"]["120min"]["partial"] == {
        "sessions": 1, "expected_bars": 12, "actual_bars": 11, "incomplete_buckets": 1,
    }
    db_path = Path(payload["db_path"])
    assert db_path.is_file() and (out_dir / "summary.json").is_file()
    with duckdb.connect(str(db_path), read_only=True) as conn:
        bars_2h = BarSource(conn).read(["BTC-USD.SPOT", "ETH-USD.SPOT"], "120min", "2026-01-03", "2026-01-05", "ETH")
    assert len(bars_2h) == 71
    btc_first = bars_2h[bars_2h["instrument_id"] == "BTC-USD.SPOT"].iloc[0]
    assert [btc_first["open"], btc_first["high"], btc_first["low"], btc_first["close"], btc_first["volume"]] == [
        100.0, 105.0, 99.0, 104.0, 23.0,
    ]

    keep = out_dir / "keep.txt"
    keep.write_text("keep", encoding="utf-8")
    assert main(["import-demo", "--output-dir", str(out_dir)]) == 2
    assert "--overwrite" in assert_cli_error(capsys, 2, "invalid_input")["message"]
    assert main(["import-demo", "--output-dir", str(out_dir), "--overwrite"]) == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True
    assert keep.read_text(encoding="utf-8") == "keep"


@pytest.mark.parametrize(("argv", "read_lines"), [
    (["--help"], 5),
    (["bar-demo", "--output-dir", "bar_out"], 5),
    (["daily-demo", "--dry-run"], 0),
], ids=["help-head", "bar-demo-head", "daily-dry-run-true"])
def test_cli_broken_pipe_exits_quietly(argv: list[str], read_lines: int, tmp_path: Path) -> None:
    import os

    root = Path(__file__).resolve().parents[1]
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONPATH"] = str(root)
    proc = subprocess.Popen(
        [sys.executable, "-m", "tools.demo_cli", *argv],
        cwd=tmp_path,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert proc.stdout is not None and proc.stderr is not None
    try:
        for _ in range(read_lines):
            proc.stdout.readline()
    finally:
        proc.stdout.close()
    stderr = proc.stderr.read()
    proc.stderr.close()
    returncode = proc.wait(timeout=60)
    assert returncode == 0, stderr
    assert stderr == ""
    assert "BrokenPipeError" not in stderr
    assert "Exception ignored" not in stderr
    assert "Traceback" not in stderr


# Repo-wide packaging E2E (~2.4s): copies source tree, builds wheel in a subprocess, and invokes installed CLI.
@pytest.mark.slow
def test_installed_import_demo(tmp_path: Path) -> None:
    import os
    import shutil
    import zipfile

    pytest.importorskip("setuptools")
    root = Path(__file__).resolve().parents[1]
    src = tmp_path / "src"
    shutil.copytree(
        root, src,
        ignore=shutil.ignore_patterns(".git", "__pycache__", "build", "dist", "*.egg-info", "tests", "docs"),
    )
    dist_dir = tmp_path / "dist"
    dist_dir.mkdir()
    build = subprocess.run(
        [sys.executable, "-B", "-c", "from setuptools import build_meta; print(build_meta.build_wheel(__import__('sys').argv[1]))", str(dist_dir)],
        cwd=src, capture_output=True, text=True, check=False,
    )
    assert build.returncode == 0, build.stderr
    wheel_name = build.stdout.strip().splitlines()[-1]
    installed = tmp_path / "installed"
    with zipfile.ZipFile(dist_dir / wheel_name) as zf:
        zf.extractall(installed)

    dest = tmp_path / "out"
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONPATH"] = str(installed)
    proc = subprocess.run(
        [sys.executable, "-B", "-m", "tools.demo_cli", "import-demo", "--dry-run", "--compact", "--output-dir", str(dest)],
        cwd=tmp_path, env=env, capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert json.loads(proc.stdout)["dry_run"] is True
    assert not dest.exists()


def test_mining_demo_compiles_causal_factor_with_prefix_invariance(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    from backtest_and_analysis.factor_loader import FactorLoader
    from factor_mining.symbolic.expression import evaluate_expression
    from factor_mining.symbolic.search_random import RandomSearchBackend
    from tools.demo_cli import _synthetic_ohlcv_panel

    captured_best = []
    orig_search = RandomSearchBackend.search

    def record_search(self, train_panel, valid_panel, feature_space, config):
        result = orig_search(self, train_panel, valid_panel, feature_space, config)
        captured_best.append(result.best)
        return result

    monkeypatch.setattr(RandomSearchBackend, "search", record_search)

    out_dir = tmp_path / "mining_out"
    assert main(["mining-demo", "--output-dir", str(out_dir)]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True and payload["exit_code"] == 0 and payload["next_actions"]
    assert payload["backend"] == "random_v0"
    assert payload["expression"]
    assert payload["causal_gate"]["ok"] is True
    assert payload["causal_gate"]["causal_passed"] is True
    assert payload["causal_gate"]["status"] == "passed"
    assert "[mining]" in payload["extras_note"] and "PyTorch DSO" in payload["extras_note"]
    assert "DEAP GP" in payload["extras_note"]
    preview = payload["ic_preview"]
    assert np.isfinite([preview["mean_spearman_ic"], preview["ic_ir"], preview["valid_search_rank_ic"]]).all()
    assert preview["sample_dates"] > 0
    factor_path = Path(payload["compiled_factor_path"])
    assert factor_path.is_file() and (out_dir / "summary.json").is_file()

    # I1 Prefix Invariance & I5 Mining-Execution Parity on the compiled FactorBase module.
    factor_cls = FactorLoader._load_classes_from_file(str(factor_path), payload["factor_class"])[0]
    factor = object.__new__(factor_cls)
    panel = _synthetic_ohlcv_panel(seed=42, sessions=60, assets=12)
    factor.start_date = panel["date"].min().strftime("%Y-%m-%d")
    factor.end_date = panel["date"].max().strftime("%Y-%m-%d")
    full_vals = factor.calculate_factor(panel)

    assert len(captured_best) == 1
    search_panel = panel[["date", "code", "open", "close", "volume"]].rename(
        columns={"open": "daily_open", "close": "daily_close", "volume": "daily_volume"},
    )
    search_panel = search_panel.sort_values(["date", "code"]).reset_index(drop=True)
    expected = search_panel.assign(factor=evaluate_expression(captured_best[0].expression, search_panel))
    expected = expected.pivot(index="date", columns="code", values="factor")
    pd.testing.assert_frame_equal(full_vals, expected, check_exact=True)

    cutoff = full_vals.index[len(full_vals) // 2]
    trunc_vals = factor.calculate_factor(panel[panel["date"] <= cutoff])
    perturbed = panel.copy()
    future_mask = perturbed["date"] > cutoff
    perturbed.loc[future_mask, ["open", "high", "low", "close", "volume"]] *= 100.0
    perturbed_vals = factor.calculate_factor(perturbed)
    pd.testing.assert_frame_equal(full_vals.loc[:cutoff], trunc_vals, check_exact=True)
    pd.testing.assert_frame_equal(full_vals.loc[:cutoff], perturbed_vals.loc[:cutoff], check_exact=True)

    assert main(["mining-demo", "--output-dir", str(out_dir)]) == 2
    assert "--overwrite" in assert_cli_error(capsys, 2, "invalid_input")["message"]
    assert main(["mining-demo", "--output-dir", str(out_dir), "--overwrite"]) == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True


def test_backtest_demo_missing_dependency_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    from tools import demo_cli

    missing_dir = tmp_path / "missing_vbt"
    monkeypatch.setattr(demo_cli, "find_spec", lambda name: None)
    for flag in (["--dry-run"], []):
        assert main(["backtest-demo", *flag, "--output-dir", str(missing_dir)]) == 1
        err = assert_cli_error(capsys, 1, "missing_optional_dependency")
        assert "python3 -m pip install '.[backtest]'" in err["fix"]
        assert "python3 -m pip install 'alphakiln[backtest]'" in err["fix"]
        assert not missing_dir.exists()


# Cold VectorBT/Numba JIT compilation (~24.5s across two runs; warm execution ~0.51s) plus full I6 fill/grid parity.
@pytest.mark.slow
def test_backtest_demo_deterministic_equity_continuity_and_overwrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    pytest.importorskip("vectorbt")
    from factor_synthesis.vectorbt_adapter.backtest_runner import VectorBTBacktestRunner

    captured_portfolios = []
    orig_run_backtest = VectorBTBacktestRunner.run_backtest

    def record_backtest(self, *args, **kwargs):
        res = orig_run_backtest(self, *args, **kwargs)
        if "portfolio" in res:
            captured_portfolios.append(res["portfolio"])
        return res

    monkeypatch.setattr(VectorBTBacktestRunner, "run_backtest", record_backtest)

    out_dir = tmp_path / "bt"
    assert main(["backtest-demo", "--output-dir", str(out_dir)]) == 0
    res1 = json.loads(capsys.readouterr().out)
    assert res1["ok"] is True and res1["engine"] == "vectorbt" and res1["next_actions"]
    assert isinstance(res1.get("disclaimer"), str) and res1["disclaimer"].strip()
    expected_keys = {
        "data", "engine", "assets", "sessions", "top_k", "holding_period",
        "total_return", "sharpe", "max_drawdown", "trades", "output_dir", "disclaimer",
    }
    assert expected_keys <= set(res1)
    persisted = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert expected_keys <= set(persisted)
    assert persisted["disclaimer"] == res1["disclaimer"]
    assert res1["trades"] > 0
    for key in ("total_return", "sharpe", "max_drawdown"):
        assert np.isfinite(res1[key])

    # I6 Position & Equity Continuity: fills conservation, full 24x4 grid, and cash + asset_value == equity.
    assert len(captured_portfolios) == 1
    p = captured_portfolios[0]
    assets = p.assets()
    fills = pd.DataFrame(0.0, index=assets.index, columns=assets.columns)
    for order in p.orders.records.itertuples():
        fills.iloc[order.idx, order.col] += order.size if order.side == 0 else -order.size
    np.testing.assert_allclose(assets.to_numpy(), fills.cumsum().to_numpy(), rtol=0.0, atol=1e-8)

    eq = pd.read_csv(out_dir / "equity_curve.csv")
    pos = pd.read_csv(out_dir / "positions.csv")
    assert len(eq) == res1["sessions"] == 24
    assert len(pos) == len(eq) * 4 == 96
    assert not pos.duplicated(["timestamp", "instrument_id"]).any()
    assert eq[["equity", "cash", "asset_value", "return"]].notna().all().all()
    assert np.isfinite(eq[["equity", "cash", "asset_value", "return"]].to_numpy()).all()
    assert (eq["equity"] > 0).all()
    np.testing.assert_allclose(eq["cash"] + eq["asset_value"], eq["equity"], rtol=0.0, atol=1e-6)
    np.testing.assert_allclose(
        pos.groupby("timestamp").asset_value.sum().sort_index(),
        eq.set_index("timestamp").asset_value.sort_index(),
        rtol=0.0, atol=1e-7,
    )
    assert pos[["asset_value", "weight"]].notna().all().all()
    assert np.isfinite(pos[["asset_value", "weight"]].to_numpy()).all()
    eq_bytes = (out_dir / "equity_curve.csv").read_bytes()
    pos_bytes = (out_dir / "positions.csv").read_bytes()

    assert main(["backtest-demo", "--output-dir", str(out_dir)]) == 2
    assert "--overwrite" in assert_cli_error(capsys, 2, "invalid_input")["message"]
    assert main(["backtest-demo", "--output-dir", str(out_dir), "--overwrite"]) == 0
    res2 = json.loads(capsys.readouterr().out)
    for key in ("total_return", "sharpe", "max_drawdown", "trades"):
        assert res2[key] == res1[key]
    assert (out_dir / "equity_curve.csv").read_bytes() == eq_bytes
    assert (out_dir / "positions.csv").read_bytes() == pos_bytes


def test_duplicate_periods_do_not_change_holm_family():
    from tools.demo_cli import _cross_section_horizons
    from utils.trading_calendar import TradingCalendar

    dates = pd.bdate_range("2024-01-02", periods=40)
    cal = TradingCalendar(dates, dates.min(), dates.max())
    ic = pd.DataFrame({
        "1D": np.tile([.1, .4, .2, -.1, .3], 8),
        "5D": np.tile([-.2, .1, .3, -.3, .1], 8),
    }, index=dates)
    unique = _cross_section_horizons(ic, [1, 5], cal)
    repeated = _cross_section_horizons(ic, [1, 1, 5], cal)
    assert all(r["adaptive_hac"]["p_value"] is not None for r in unique)
    assert [r["horizon_bars"] for r in repeated] == [1, 5]
    assert repeated == unique


def test_backtest_demo_emits_disclaimer_and_preserves_legacy_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    from types import ModuleType
    from tools import demo_cli

    class _FakePortfolio:
        def __init__(self, index: pd.DatetimeIndex, symbols: list[str]) -> None:
            self._index = index
            self._symbols = symbols

        def value(self) -> pd.Series:
            return pd.Series(100.0, index=self._index)

        def cash(self) -> pd.Series:
            return pd.Series(50.0, index=self._index)

        def returns(self) -> pd.Series:
            return pd.Series(0.0, index=self._index)

        def asset_value(self, group_by: bool = False) -> pd.DataFrame:
            return pd.DataFrame(12.5, index=self._index, columns=self._symbols)

    class _FakeRunner:
        def __init__(self, *_args, **_kwargs) -> None:
            pass

        def run_backtest(self, score_wide: pd.DataFrame, *_args, **_kwargs) -> dict[str, object]:
            return {
                "portfolio": _FakePortfolio(score_wide.index, list(score_wide.columns)),
                "total_return": 0.01,
                "sharpe_ratio": 0.5,
                "max_drawdown": -0.02,
                "trade_count": 4,
            }

        def close(self) -> None:
            pass

    fake_runner_mod = ModuleType("factor_synthesis.vectorbt_adapter.backtest_runner")
    fake_runner_mod.VectorBTBacktestRunner = _FakeRunner
    if "factor_synthesis" not in sys.modules:
        fake_fs = ModuleType("factor_synthesis")
        fake_fs.__path__ = []
        monkeypatch.setitem(sys.modules, "factor_synthesis", fake_fs)
    if "factor_synthesis.vectorbt_adapter" not in sys.modules:
        fake_va = ModuleType("factor_synthesis.vectorbt_adapter")
        fake_va.__path__ = []
        monkeypatch.setitem(sys.modules, "factor_synthesis.vectorbt_adapter", fake_va)
    monkeypatch.setitem(sys.modules, "factor_synthesis.vectorbt_adapter.backtest_runner", fake_runner_mod)
    monkeypatch.setattr(sys.modules["factor_synthesis.vectorbt_adapter"], "backtest_runner", fake_runner_mod, raising=False)
    monkeypatch.setattr(demo_cli, "find_spec", lambda name: object() if name == "vectorbt" else None)

    out_dir = tmp_path / "bt_fast"
    assert main(["backtest-demo", "--output-dir", str(out_dir)]) == 0
    payload = json.loads(capsys.readouterr().out)
    expected_keys = {
        "data", "engine", "assets", "sessions", "top_k", "holding_period",
        "total_return", "sharpe", "max_drawdown", "trades", "output_dir", "disclaimer",
    }
    assert expected_keys <= set(payload)
    assert isinstance(payload["disclaimer"], str) and payload["disclaimer"].strip()
    persisted = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert expected_keys <= set(persisted)
    assert persisted["disclaimer"] == payload["disclaimer"]
    assert (out_dir / "equity_curve.csv").is_file()
    assert (out_dir / "positions.csv").is_file()


# Real subprocess handoff to tools.agent_harness.time_series_analysis (~4.1s on GCP); keep full E2E in slow/release suite.
@pytest.mark.slow
def test_public_cli_nq_eth_from_repo_root_isolates_sidecar_and_decimal_unit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import os
    import shutil

    repo_root = Path(__file__).resolve().parents[1]
    nq_dir = repo_root / "examples" / "nq_intraday_futures"
    assert (nq_dir / "eval_eth.json").is_file()

    fake_repo = tmp_path / "repo"
    shutil.copytree(nq_dir, fake_repo / "examples" / "nq_intraday_futures")
    before_repo = {name: (repo_root / name).exists() for name in ("outputs", "tmp", "cache")}
    out_dir = tmp_path / "nq_eth_out"
    for key in list(os.environ):
        if key.startswith(("QUANT", "TASK_MANAGER", "FACTORPILOT")):
            monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("PYTHONPATH", str(repo_root))
    monkeypatch.chdir(fake_repo)

    exit_code = main([
        "time-series-analysis",
        "--config", "examples/nq_intraday_futures/eval_eth.json",
        "--output-dir", str(out_dir),
        "--diagnostics-report",
    ])
    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True and payload["exit_code"] == 0

    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["return_unit"] == "decimal"
    assert summary["diagnostics_report"]["return_unit"] == "decimal"
    assert payload["metrics"]["diagnostics_report"]["return_unit"] == "decimal"
    diag_md = (out_dir / "diagnostics_report.md").read_text(encoding="utf-8")
    assert "Returns are in decimal." in diag_md
    assert (tmp_path / ".nq_eth_out.harness" / "agent_harness").is_dir()
    after_repo = {name: (repo_root / name).exists() for name in ("outputs", "tmp", "cache")}
    assert after_repo == before_repo
    for name in ("outputs", "tmp", "cache"):
        assert not (fake_repo / name).exists()
