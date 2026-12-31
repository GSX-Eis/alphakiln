import errno
import json
import os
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
        "input_csv": "input.csv", "output_dir": "result", "causal_gate_window_years": "3.5",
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
    assert result["causal_gate"]["gate_window_years"] == 3.5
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
        "import ctypes, os\nfrom examples.momentum import DemoMomentum\n"
        "print('user module log')\n"
        "(ctypes.CDLL('ucrtbase') if os.name == 'nt' else ctypes.CDLL(None)).puts(b'buffered native log')\n"
        "class NoisyMomentum(DemoMomentum):\n    pass\n",
        encoding="utf-8",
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


@pytest.mark.parametrize(
    ("os_name", "expected_lib", "behavior"),
    [
        ("nt", "ucrtbase", "ok"),
        ("posix", None, "ok"),
        ("nt", "ucrtbase", "oserror"),
        ("posix", None, "missing_fflush"),
        ("posix", None, "typeerror"),
    ],
)
def test_flush_c_stdio_cross_platform(
    monkeypatch: pytest.MonkeyPatch,
    os_name: str,
    expected_lib: str | None,
    behavior: str,
) -> None:
    from tools import demo_cli

    calls: list[tuple[str, object]] = []

    class _FakeLib:
        def fflush(self, stream: object) -> int:
            if behavior == "typeerror":
                raise TypeError("bad fflush")
            calls.append(("fflush", stream))
            return 0

    def _fake_cdll(name: str | None) -> object:
        calls.append(("CDLL", name))
        if behavior == "oserror":
            raise OSError("missing crt")
        return object() if behavior == "missing_fflush" else _FakeLib()

    monkeypatch.setattr(demo_cli.os, "name", os_name)
    monkeypatch.setattr(demo_cli.ctypes, "CDLL", _fake_cdll)

    demo_cli._flush_c_stdio()

    if behavior == "ok":
        assert calls == [("CDLL", expected_lib), ("fflush", None)]
        calls.clear()
        with demo_cli._logs_to_stderr():
            pass
        assert calls == [("CDLL", expected_lib), ("fflush", None)]
    else:
        assert calls == [("CDLL", expected_lib)]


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
        assert {"ok", "exit_code", "command", "output_dir", "metrics", "artifacts", "next_actions"} <= set(payload)
        assert payload["command"] == "daily-demo"
        assert payload["metrics"]["ic_mean"] == payload["ic_mean"]
        assert payload["artifacts"]["output_dir"] == payload["output_dir"]
        assert payload["assets"] == 20
        output = Path(payload["output_dir"])
        assert (output / "summary.json").is_file()
        assert Path(payload["artifacts"]["factor_values_csv"]).is_file()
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
        assert {"ok", "exit_code", "command", "output_dir", "metrics", "artifacts", "next_actions"} <= set(payload)
        assert payload["metrics"]["analysis_mode"] == "time_series"
        assert payload["metrics"]["diagnostics_report"]
        eval_dir = Path(next(item["path"] for item in payload["artifacts"]
                             if item["artifact_type"] == "evaluation_summary")).parent
        assert Path(payload["output_dir"]) == eval_dir
        output_dirs.append(eval_dir)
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
    first_payload = json.loads(capsys.readouterr().out)
    assert {"ok", "exit_code", "command", "output_dir", "metrics", "artifacts", "next_actions"} <= set(first_payload)
    assert Path(first_payload["output_dir"]) == Path("evaluation").resolve()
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
        eval_summary = next(
            item["path"] for item in result["artifacts"] if item["artifact_type"] == "evaluation_summary"
        )
        assert Path(result.pop("output_dir")) == Path(eval_summary).parent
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
    assert fallback.out == "alphakiln 0.7.0\n"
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
    if output == "blocked/child" and (os.name == "nt" or os.access(blocked, os.W_OK)):
        pytest.skip("POSIX 0o500 unwritable directory semantics unavailable on this platform")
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
    import duckdb
    from tools import demo_cli
    from tools.dashboard import cli as dashboard_cli

    monkeypatch.chdir(tmp_path)
    db = tmp_path / "results.duckdb"
    duckdb.connect(str(db)).close()
    initial_bytes = db.read_bytes()
    monkeypatch.setenv("QUANT_BAR_RESULTS_DB", str(db))
    monkeypatch.setattr(demo_cli.subprocess, "run", lambda *_args, **_kwargs: pytest.fail("dashboard launched"))
    monkeypatch.setattr(demo_cli, "find_spec", lambda name: None)
    assert main(["dashboard", "--dry-run"]) == 1
    fix = assert_cli_error(capsys, 1, "missing_optional_dependency")["fix"]
    assert "python3 -m pip install '.[viz]'" in fix
    assert "python3 -m pip install 'alphakiln[viz]'" in fix

    monkeypatch.setattr(demo_cli, "find_spec", lambda name: object())
    static_dir = str(tmp_path / "static")
    synthesis_dir = str(tmp_path / "synthesis")
    backtest_dir = str(tmp_path / "backtest")
    assert main([
        "dashboard", "--dry-run", "--host", "0.0.0.0", "--port", "8877", "--no-open",
        "--static-dir", static_dir, "--synthesis-dir", synthesis_dir, "--backtest-dir", backtest_dir,
        "--check-only",
    ]) == 0
    plan = json.loads(capsys.readouterr().out)["plan"]
    assert plan["port"] == 8877 and plan["read_only"] is True and plan["results_db"] == str(db)
    assert plan["command"][:3] == [sys.executable, "-m", "tools.dashboard"]
    assert plan["command"][-2:] == ["--results-db", str(db)]
    assert "--harness-root" not in plan["command"]
    parsed = dashboard_cli.build_parser().parse_args(plan["command"][3:])
    assert parsed.host == "0.0.0.0" and parsed.port == 8877 and parsed.no_open is True and parsed.check_only is True
    assert parsed.static_dir == static_dir and parsed.synthesis_dir == synthesis_dir and parsed.backtest_dir == backtest_dir
    assert parsed.results_db == str(db)

    assert main(["dashboard", "--check-only", "--port", "8877"]) == 0
    preflight = json.loads(capsys.readouterr().out)
    assert preflight["ok"] is True and preflight["read_only"] is True and preflight["check_only"] is True
    assert preflight["db_exists"] is True and preflight["run_count"] == 0

    assert main(["dashboard", "--harness-root", str(tmp_path)]) == 2
    assert "--harness-root" in assert_cli_error(capsys, 2, "invalid_arguments")["message"]

    assert main(["dashboard", "--dry-run", "--results-db", "missing"]) == 2
    assert "missing" in assert_cli_error(capsys, 2, "invalid_input")["message"]
    assert main(["dashboard", "--dry-run", "--port", "65536"]) == 2
    assert "--port" in assert_cli_error(capsys, 2, "invalid_input")["message"]
    assert db.read_bytes() == initial_bytes
    assert list(tmp_path.iterdir()) == [db]


@pytest.mark.parametrize("case", ["unset_clean", "explicit_root_preserved", "preflight_exception_restores_env"])
def test_dashboard_check_only_isolates_output_root(case, tmp_path, monkeypatch, capsys):
    import duckdb
    from tools import demo_cli
    from tools.dashboard import cli as dashboard_cli

    work_dir = tmp_path / "work"
    work_dir.mkdir()
    monkeypatch.chdir(work_dir)
    db = work_dir / "results.duckdb"
    duckdb.connect(str(db)).close()
    monkeypatch.setenv("QUANT_BAR_RESULTS_DB", str(db))
    monkeypatch.setattr(demo_cli, "find_spec", lambda name: object())

    if case == "explicit_root_preserved":
        custom_root = tmp_path / "custom_root"
        monkeypatch.setenv("ALPHAKILN_ROOT", str(custom_root))
    else:
        monkeypatch.delenv("ALPHAKILN_ROOT", raising=False)

    observed_roots: list[str | None] = []
    orig_run_preflight = dashboard_cli.run_preflight

    def _wrapped_preflight(*args, **kwargs):
        observed_roots.append(os.environ.get("ALPHAKILN_ROOT"))
        if case == "preflight_exception_restores_env":
            raise RuntimeError("preflight boom")
        return orig_run_preflight(*args, **kwargs)

    monkeypatch.setattr(dashboard_cli, "run_preflight", _wrapped_preflight)
    exit_code = main(["dashboard", "--check-only", "--port", "8877"])
    payload = json.loads(capsys.readouterr().out)

    assert len(observed_roots) == 1 and observed_roots[0]
    if case == "explicit_root_preserved":
        assert exit_code == 0 and payload["ok"] is True
        assert observed_roots[0] == str(custom_root)
        assert os.environ.get("ALPHAKILN_ROOT") == str(custom_root)
    else:
        assert Path(observed_roots[0]).name.startswith("alphakiln-dashboard-preflight-")
        assert not Path(observed_roots[0]).exists()
        assert "ALPHAKILN_ROOT" not in os.environ
        if case == "unset_clean":
            assert exit_code == 0 and payload["ok"] is True
        else:
            assert exit_code == 1 and payload["ok"] is False
    assert list(work_dir.iterdir()) == [db]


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
    assert "entry_offset_bars must be an integer >= 1" in dry_payload["error"]["message"]
    assert not marker.exists()
    assert not (caller_dir / "out" / "eval").exists()

    monkeypatch.chdir(caller_dir)
    assert main([*cmd, "--json-out", "plan.json", "--dry-run"]) == 2
    demo_error = assert_cli_error(capsys, 2, "time_series_precondition_failed")
    assert "entry_offset_bars must be an integer >= 1" in demo_error["message"]
    assert not marker.exists()
    assert not (caller_dir / "plan.json").exists()
    assert not (caller_dir / "out" / "eval").exists()

    live_rc, live_payload, _ = _run_public_cli(caller_dir, cmd)
    assert live_rc == 2
    assert live_payload["ok"] is False
    assert live_payload["error"]["code"] == "time_series_precondition_failed"
    assert "entry_offset_bars must be an integer >= 1" in live_payload["error"]["message"]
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


@pytest.mark.parametrize(("os_name", "err_no", "err_msg", "expect_silenced"), [
    ("nt", errno.EINVAL, "Invalid argument", True),
    ("posix", errno.EPIPE, "Broken pipe", True),
    ("posix", errno.EINVAL, "Invalid argument", False),
    ("nt", errno.ENOSPC, "No space left on device", False),
], ids=["windows-einval", "posix-epipe", "posix-einval-raises", "windows-enospc-raises"])
def test_cli_broken_pipe_oserror_handling(
    os_name: str, err_no: int, err_msg: str, expect_silenced: bool, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import io
    from tools import demo_cli

    silenced = False

    def spy_silence() -> None:
        nonlocal silenced
        silenced = True

    class _FlushFailStdout(io.StringIO):
        def __init__(self) -> None:
            super().__init__()
            self.wrote = False

        def write(self, s: str) -> int:
            if s:
                self.wrote = True
            return super().write(s)

        def flush(self) -> None:
            if self.wrote:
                monkeypatch.setattr(os, "name", os_name)
                raise OSError(err_no, err_msg)

    monkeypatch.setattr(demo_cli, "_silence_broken_pipe", spy_silence)
    monkeypatch.setattr(sys, "stdout", _FlushFailStdout())

    if expect_silenced:
        assert main(["daily-demo", "--dry-run", "--compact"]) == 0
        assert silenced is True
    else:
        with pytest.raises(OSError) as exc_info:
            main(["daily-demo", "--dry-run", "--compact"])
        assert exc_info.value.errno == err_no
        assert silenced is False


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


@pytest.mark.parametrize("extra,python_version,upper", [
    ("core", "3.12", "3"),
    ("backtest", "3.12", "2.6"),
    ("synthesis", "3.12", "2.6"),
    ("acceleration", "3.12", "2.6"),
    ("qlib", "3.12", "2"),
    ("qlib", "3.13", "3"),
    ("all", "3.12", "2"),
    ("all", "3.13", "2.6"),
])
def test_numpy_extra_bounds(extra, python_version, upper):
    import tomllib
    from packaging.requirements import Requirement
    from packaging.specifiers import SpecifierSet

    path = Path(__file__).resolve().parents[1] / "pyproject.toml"
    project = tomllib.loads(path.read_text(encoding="utf-8"))["project"]
    groups = project["optional-dependencies"]
    requirements = list(project["dependencies"])
    if extra == "all":
        (bundle,) = map(Requirement, groups["all"])
        assert bundle.name == project["name"]
        assert {"backtest", "synthesis", "acceleration", "qlib"} <= bundle.extras
        for name in bundle.extras:
            requirements.extend(groups[name])
    elif extra != "core":
        requirements.extend(groups[extra])

    bounds = SpecifierSet()
    for req in map(Requirement, requirements):
        if req.name == "numpy" and (not req.marker or req.marker.evaluate({"python_version": python_version})):
            bounds &= req.specifier
    expected = SpecifierSet(f">=1.26.4,<{upper}")
    for version in ("1.26.3", "1.26.4", "2.0", "2.5.5", "2.6.0", "2.9", "3.0"):
        assert (version in bounds) == (version in expected), (version, bounds)


@pytest.mark.parametrize("error", [
    ModuleNotFoundError("No module named 'vectorbt'", name="vectorbt"),
    ModuleNotFoundError("No module named 'numba'", name="numba"),
    ImportError("Numba needs NumPy 2.5 or less. Got NumPy 2.6."),
    ImportError("binary ABI mismatch", name="vectorbt._extension"),
], ids=["missing", "missing-numba", "numpy-version", "binary"])
def test_backtest_preserves_import_error(monkeypatch, error):
    import builtins
    from contextlib import closing
    from factor_synthesis.vectorbt_adapter.backtest_runner import VectorBTBacktestRunner

    original_import = builtins.__import__

    def fail_vectorbt(name, *args, **kwargs):
        if name == "vectorbt":
            raise error
        return original_import(name, *args, **kwargs)

    with closing(VectorBTBacktestRunner({})) as runner:
        monkeypatch.setattr(builtins, "__import__", fail_vectorbt)
        with pytest.raises(ImportError) as caught:
            runner.run_backtest(pd.DataFrame(), pd.DataFrame())
    assert caught.value is error
    assert any("[backtest]" in note for note in getattr(error, "__notes__", [])) == (error.name == "vectorbt")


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


def test_cli_colab_dry_run_and_error_states(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    from examples.synthetic_bars import write_demo_bars

    root = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("ALPHAKILN_REMOTE_DIR", raising=False)
    monkeypatch.delenv("QUANT_REMOTE_DIR", raising=False)
    make_prices(sessions=60, assets=4).to_csv("prices.csv", index=False)
    sfa_cfg = tmp_path / "daily.json"
    sfa_cfg.write_text(json.dumps({
        "input_csv": "prices.csv", "factor_file": str(root / "examples/momentum.py"),
        "factor_class": "DemoMomentum", "calendar_file": str(root / "config/demo_calendar.json"), "periods": [1, 5],
    }), encoding="utf-8")

    # CE-2B-5: default and explicit --executor local produce identical plans without ALPHAKILN_REMOTE_DIR.
    assert main(["single-factor-analysis", "--config", str(sfa_cfg), "--dry-run"]) == 0
    default_plan = json.loads(capsys.readouterr().out)["plan"]
    assert main(["single-factor-analysis", "--config", str(sfa_cfg), "--executor", "local", "--dry-run"]) == 0
    assert json.loads(capsys.readouterr().out)["plan"] == default_plan and default_plan["factor"] == "DemoMomentum"
    assert main(["single-factor-analysis", "--config", str(sfa_cfg), "--executor", "colab"]) == 2
    miss_dir = json.loads(capsys.readouterr().out)
    assert "ALPHAKILN_REMOTE_DIR" in miss_dir["error"]["fix"] and miss_dir["next_actions"]

    remote_dir = tmp_path / "drive"
    for act in ("status", "collect", "cancel"):
        assert main(["remote", act, "nonexistent-job", "--remote-dir", str(remote_dir), "--compact"]) == 2
        err = json.loads(capsys.readouterr().out)
        assert err["error"]["code"] == "remote_job_not_found" and err["next_actions"]
    assert main(["single-factor-analysis", "--config", str(sfa_cfg), "--executor", "colab",
                 "--remote-dir", str(remote_dir), "--dry-run", "--compact"]) == 0
    sfa_dry = json.loads(capsys.readouterr().out)
    assert sfa_dry["plan"]["executor"] == "colab" and sfa_dry["plan"]["audit_summary"]["ok"] is True

    ts_cfg = tmp_path / "bars.json"
    ts_cfg.write_text(json.dumps(write_demo_bars(tmp_path / "bars.csv")), encoding="utf-8")
    assert main(["time-series-analysis", "--config", str(ts_cfg), "--executor", "colab",
                 "--remote-dir", str(remote_dir), "--dry-run", "--compact"]) == 0
    assert json.loads(capsys.readouterr().out)["plan"]["executor"] == "colab"
    assert not (remote_dir / "jobs" / "pending").exists()


@pytest.mark.slow
def test_cli_colab_remote_lifecycle_roundtrip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    from examples.synthetic_bars import write_demo_bars
    from tools.remote.worker import run_remote_job

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("ALPHAKILN_REMOTE_DIR", raising=False)
    monkeypatch.delenv("QUANT_REMOTE_DIR", raising=False)
    ts_cfg = tmp_path / "bars.json"
    ts_cfg.write_text(json.dumps(write_demo_bars(tmp_path / "bars.csv")), encoding="utf-8")
    remote_dir, l_out, ts_out = tmp_path / "drive", tmp_path / "l_out", tmp_path / "ts_out"
    l_db, ts_db = tmp_path / "l.duckdb", tmp_path / "ts.duckdb"

    assert main(["time-series-analysis", "--config", str(ts_cfg), "--output-dir", str(l_out), "--results-db", str(l_db), "--compact"]) == 0
    loc_pay = json.loads(capsys.readouterr().out)
    explicit = tmp_path / "explicit_local"
    assert main(["time-series-analysis", "--config", str(ts_cfg),
                 "--executor", "local", "--output-dir", str(explicit), "--compact"]) == 0
    exp = json.loads(capsys.readouterr().out)
    assert exp["metrics"]["calendar_identity"]["calendar_hash"] == loc_pay["metrics"]["calendar_identity"]["calendar_hash"]
    pd.testing.assert_frame_equal(pd.read_csv(explicit / "ic_by_horizon.csv"),
                                  pd.read_csv(l_out / "ic_by_horizon.csv"))
    assert main(["time-series-analysis", "--config", str(ts_cfg), "--output-dir", str(ts_out), "--results-db", str(ts_db),
                 "--executor", "colab", "--remote-dir", str(remote_dir), "--no-wait", "--compact"]) == 0
    job_id = json.loads(capsys.readouterr().out)["job_id"]
    assert main(["remote", "status", job_id, "--remote-dir", str(remote_dir), "--compact"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "submitted"
    assert run_remote_job(remote_dir / "jobs" / "pending" / job_id, local_mode=True)["ok"] is True
    assert main(["remote", "collect", job_id, "--remote-dir", str(remote_dir), "--compact"]) == 0
    collected = json.loads(capsys.readouterr().out)
    assert collected["status"] == "imported" and collected["results_db"]["status"] == "inserted"
    assert collected["output_dir"] == str(ts_out.resolve())
    assert main(["read-bar-evaluations", "--results-db", str(ts_db), "--compact"]) == 0
    read_back = json.loads(capsys.readouterr().out)
    assert read_back["metrics"]["run_count"] == 1 and read_back["metrics"]["runs"][0]["identity_hash"] == loc_pay["metrics"]["results_db"]["identity_hash"]
    assert main(["remote", "collect", job_id, "--remote-dir", str(remote_dir), "--compact"]) == 0
    recol = json.loads(capsys.readouterr().out)
    assert recol["already_imported"] is True and recol["results_db"]["status"] == "noop"
    assert recol["output_dir"] == str(ts_out.resolve())
    assert main(["remote", "collect", job_id, "--remote-dir", str(remote_dir), "--output-dir", str(ts_out), "--compact"]) == 0
    same_recol = json.loads(capsys.readouterr().out)
    assert same_recol["already_imported"] is True and same_recol["output_dir"] == str(ts_out.resolve())
    other_out = tmp_path / "other_collect_dir"
    assert main(["remote", "collect", job_id, "--remote-dir", str(remote_dir), "--output-dir", str(other_out), "--compact"]) == 2
    mismatch = json.loads(capsys.readouterr().out)
    assert mismatch["ok"] is False and mismatch["error"]["code"] == "remote_collect_target_mismatch"
    assert str(ts_out.resolve()) in mismatch["error"]["message"]
    assert not other_out.exists()
    pd.testing.assert_frame_equal(pd.read_csv(ts_out / "ic_by_horizon.csv"), pd.read_csv(l_out / "ic_by_horizon.csv"))
    assert collected["summary"]["calendar_identity"]["calendar_hash"] == loc_pay["metrics"]["calendar_identity"]["calendar_hash"]
    assert main(["remote", "cancel", job_id, "--remote-dir", str(remote_dir), "--compact"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "imported"

    # Reject pre-existing differing artifact without --overwrite; replace cleanly with --overwrite.
    ov_rej, ov_ok = tmp_path / "ov_rej", tmp_path / "ov_ok"
    assert main(["time-series-analysis", "--config", str(ts_cfg), "--output-dir", str(ov_rej),
                 "--executor", "colab", "--remote-dir", str(remote_dir), "--no-wait", "--compact"]) == 0
    rej_id = json.loads(capsys.readouterr().out)["job_id"]
    ov_rej.mkdir(parents=True, exist_ok=True)
    (ov_rej / "summary.json").write_text('{"stale": true}', encoding="utf-8")
    assert run_remote_job(remote_dir / "jobs" / "pending" / rej_id, local_mode=True)["ok"] is True
    assert main(["remote", "collect", rej_id, "--remote-dir", str(remote_dir), "--compact"]) == 1
    assert json.loads(capsys.readouterr().out)["ok"] is False and (ov_rej / "summary.json").read_text(encoding="utf-8") == '{"stale": true}'

    ov_ok.mkdir(parents=True, exist_ok=True)
    (ov_ok / "summary.json").write_text('{"stale": true}', encoding="utf-8")
    assert main(["time-series-analysis", "--config", str(ts_cfg), "--output-dir", str(ov_ok), "--overwrite",
                 "--executor", "colab", "--remote-dir", str(remote_dir), "--no-wait", "--compact"]) == 0
    ok_id = json.loads(capsys.readouterr().out)["job_id"]
    assert run_remote_job(remote_dir / "jobs" / "pending" / ok_id, local_mode=True)["ok"] is True
    assert main(["remote", "collect", ok_id, "--remote-dir", str(remote_dir), "--compact"]) == 0
    assert json.loads((ov_ok / "summary.json").read_text(encoding="utf-8"))["result_schema_version"] == "bar_evaluation.v2"


@pytest.mark.slow
def test_cli_colab_ts_overrides_and_market_slot_e2e(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    import duckdb
    from tools.remote.worker import run_remote_job
    from utils.market_db import init_market_db, load_market_db_profile_yaml
    from utils.slots import ExecutionProfile, ProviderConfig, SlotConfig

    monkeypatch.chdir(tmp_path)
    root = Path(__file__).resolve().parents[1]
    profile = load_market_db_profile_yaml(root / "config/markets/us_equity/database.yaml")
    us_db, syms = tmp_path / "ny.duckdb", ("AAPL.XNYS", "MSFT.XNYS", "NVDA.XNYS")
    init_market_db(us_db, profile)
    with duckdb.connect(str(us_db)) as conn:
        conn.execute(
            "CREATE TABLE bars AS WITH od AS (SELECT d::DATE AS dt, row_number() OVER (ORDER BY d)-1 AS i "
            "FROM range(DATE '2026-01-05', DATE '2026-01-23', INTERVAL '1 day') t(d) "
            "WHERE extract('dow' FROM d) BETWEEN 1 AND 5 AND d <> DATE '2026-01-19') "
            "SELECT dt+INTERVAL '16 hours' AS timestamp, sym AS instrument_id, 10.0+i*(0.2+0.1*si) AS open, "
            "11.0+i*(0.2+0.1*si) AS high, 9.0+i*(0.2+0.1*si) AS low, 10.5+i*(0.2+0.1*si)+0.1*sin(i+si) AS close, "
            "100 AS volume FROM od CROSS JOIN (VALUES ('AAPL.XNYS',0),('MSFT.XNYS',1),('NVDA.XNYS',2)) AS syms(sym, si)"
        )
    scfg = SlotConfig(
        1, "ny_fixture", ProviderConfig("pmc", {"calendar_id": "XNYS", "start": "2026-01-05", "end": "2026-01-22"}),
        ProviderConfig("duckdb_table", {"path": str(us_db), "table": "bars", "frequency": "1d", "timestamp_anchor": "bar_end", "source_timezone": "America/New_York",
                                        "volume_mode": "interval", "data_version": "fixture",
                                        "column_mapping": {n: n for n in ("instrument_id", "timestamp", "open", "high", "low", "close", "volume")}}),
        ProviderConfig("static", {"instruments": {s: {"asset_class": "equity", "currency": "USD"} for s in syms}}),
        ProviderConfig("none"), ProviderConfig("open"), ExecutionProfile("close", "close", 0, 0, "decimal", "endpoints_only", "cross_session"),
    )
    fpy = tmp_path / "slot_factor.py"
    fpy.write_text(
        "import pandas as pd\nfrom utils.factor_base import FactorBase\n"
        "class SlotMom(FactorBase):\n    CAUSAL_VECTORIZED = True\n"
        "    def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:\n"
        "        vals = self.session_rolling(data, 'close', 2, min_periods=1, within_session=False)\n"
        "        return data[['timestamp_utc', 'instrument_id']].assign(factor_value=vals)\n", encoding="utf-8",
    )
    from examples.synthetic_bars import write_demo_bars

    ts_ov = tmp_path / "ov_bars.json"
    ts_ov.write_text(json.dumps({**write_demo_bars(tmp_path / "ov_bars.csv"), "calendar_by_instrument": {"DEMO": "XSHG"}}), encoding="utf-8")
    remote_dir, l_out, c_out = tmp_path / "drive", tmp_path / "loc_slot", tmp_path / "col_slot"
    assert main(["time-series-analysis", "--config", str(ts_ov), "--causal-gate-policy", "fallback", "--calendar", "NYSE",
                 "--causal-gate-window-years", "3",
                 "--executor", "colab", "--remote-dir", str(remote_dir), "--no-wait", "--compact"]) == 0
    import tarfile

    ov_id = json.loads(capsys.readouterr().out)["job_id"]
    with tarfile.open(next((remote_dir / "jobs" / "pending" / ov_id).glob("*.tar.gz"))) as tf:
        member = next(m for m in tf.getmembers() if m.name.endswith("tools/_remote_inputs/config.json"))
        ov_cfg = json.loads(tf.extractfile(member).read().decode("utf-8"))
    assert ov_cfg["causal_gate_window_years"] == 3.0
    assert ov_cfg["causal_gate_policy"] == "fallback" and "calendar_by_instrument" not in ov_cfg and ov_cfg["calendar"] == "NYSE"

    cfg_path = tmp_path / "slot_ts.json"
    cfg_path.write_text(json.dumps({
        "slot_config": scfg.as_dict(), "analysis_mode": "time_series", "start_date": "2026-01-05", "end_date": "2026-01-22",
        "horizons": [1], "n_quantiles": 2, "min_ic_samples": 2,
    }), encoding="utf-8")

    assert main(["time-series-analysis", "--config", str(cfg_path),
                 "--factor", str(fpy), "--causal-gate-policy", "fallback", "--output-dir", str(l_out), "--compact"]) == 0
    loc_res = json.loads(capsys.readouterr().out)
    assert main(["time-series-analysis", "--config", str(cfg_path),
                 "--factor", str(fpy), "--causal-gate-policy", "fallback", "--output-dir", str(c_out),
                 "--executor", "colab", "--remote-dir", str(remote_dir), "--no-wait", "--compact"]) == 0
    job_id = json.loads(capsys.readouterr().out)["job_id"]
    assert run_remote_job(remote_dir / "jobs" / "pending" / job_id, local_mode=True)["ok"] is True
    assert main(["remote", "collect", job_id, "--remote-dir", str(remote_dir), "--compact"]) == 0
    col_res = json.loads(capsys.readouterr().out)
    assert col_res["status"] == "imported"
    pd.testing.assert_frame_equal(pd.read_csv(c_out / "ic_by_horizon.csv"), pd.read_csv(l_out / "ic_by_horizon.csv"))
    assert col_res["summary"]["calendar_identity"]["calendar_hash"] == loc_res["metrics"]["calendar_identity"]["calendar_hash"]


def test_daily_stock_code_preserved_and_calendar_bounds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from tools.demo_cli import _load_calendar_file, _read_snapshot_table, _validate_prices_frame, read_prices
    from tools.remote.snapshot_export import export_snapshot

    p = tmp_path / "daily.csv"
    p.write_text("date,stock_code,close\n2024-01-02,,10\n2024-01-02,ABC,20\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid stock_code"):
        read_prices(p)

    p.write_text("date,stock_code,close\n2024-01-02,001,10\n2024-01-02,010,20\n", encoding="utf-8")
    local = read_prices(p)
    assert sorted(local["stock_code"].tolist()) == ["001", "010"]
    root = tmp_path / "snap"
    export_snapshot(root, date_window=dict.fromkeys(("start", "feature_end", "label_end"), "2024-01-02"),
                    frames={"price_data_daily": local})
    monkeypatch.setenv("QUANT_DATA_BINDINGS", json.dumps({"input_backend": "parquet_snapshot", "snapshot_root": str(root)}))
    pd.testing.assert_frame_equal(local, _validate_prices_frame(_read_snapshot_table("price_data_daily")))

    cal_file = tmp_path / "cal.json"
    cal_file.write_text(json.dumps({
        "calendar_id": "WIDE_BOUND", "start_date": "2024-01-01", "end_date": "2024-01-07",
        "sessions": ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"],
    }), encoding="utf-8")
    cal = _load_calendar_file(cal_file)
    rebuilt = tmp_path / "rebuilt_cal.json"
    rebuilt.write_text(json.dumps({
        "calendar_id": cal.calendar_id,
        "start_date": cal.start.strftime("%Y-%m-%d"),
        "end_date": cal.end.strftime("%Y-%m-%d"),
        "sessions": [ts.strftime("%Y-%m-%d") for ts in cal.sessions()],
    }), encoding="utf-8")
    assert _load_calendar_file(rebuilt).fingerprint == cal.fingerprint


def test_cli_colab_collect_target_contract_and_stateless_importer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    from tools.demo_cli import _REMOTE_NON_TEMPORAL, _colab_backend
    from tools.remote.contracts import JobSpec, ResultBundle, SnapshotFileEntry
    from tools.remote.ledger import RemoteJobState
    from tools.remote.manifest import compute_bundle_sha256, sha256_file, write_result_bundle

    monkeypatch.chdir(tmp_path)
    remote_dir = tmp_path / "drive"
    backend = _colab_backend(str(remote_dir))
    importer = backend._get_importer()
    assert not hasattr(importer, "_last_expected_job")
    assert "logs/stdout.log" not in _REMOTE_NON_TEMPORAL and "logs/stderr.log" not in _REMOTE_NON_TEMPORAL

    orig_dir, other_dir = tmp_path / "orig_out", tmp_path / "other_out"
    orig_dir.mkdir()
    other_dir.mkdir()
    (orig_dir / "summary.json").write_text(json.dumps({"sentinel": "orig", "end_date": "2024-01-02"}), encoding="utf-8")
    (other_dir / "summary.json").write_text(json.dumps({"sentinel": "wrong", "end_date": "2024-01-02"}), encoding="utf-8")

    job_id = "ts-imported-1"
    spec = JobSpec(
        job_id=job_id, command="tools.demo_cli", argv=("time-series-analysis",), executor="colab",
        source_hash="a" * 64, binding_hash=None, profile_hash=None,
        output_context={"command": "time-series-analysis", "overwrite": False},
        date_window={"start": "2024-01-02", "feature_end": "2024-01-02", "label_end": "2024-01-02"},
        created_at="2024-01-02T00:00:00+00:00",
    )
    backend.ledger.register(
        job_id, executor="colab", command="tools.demo_cli", source_hash="a" * 64,
        metadata={
            "job_spec": spec.to_dict(), "target_dir": str(orig_dir.resolve()),
            "import_payload": {"target_dir": str(orig_dir.resolve())}, "imported_artifacts": ["summary.json"],
        },
    )
    backend.ledger.transition(job_id, RemoteJobState.SUBMITTED)
    backend.ledger.transition(job_id, RemoteJobState.RUNNING)
    backend.ledger.transition(job_id, RemoteJobState.COLLECTED)
    backend.ledger.transition(job_id, RemoteJobState.IMPORTED)

    assert main(["remote", "collect", job_id, "--remote-dir", str(remote_dir), "--compact"]) == 0
    omit_res = json.loads(capsys.readouterr().out)
    assert omit_res["already_imported"] is True
    assert omit_res["output_dir"] == str(orig_dir.resolve())
    assert omit_res["summary"]["sentinel"] == "orig"

    assert main(["remote", "collect", job_id, "--remote-dir", str(remote_dir), "--output-dir", str(orig_dir), "--compact"]) == 0
    same_res = json.loads(capsys.readouterr().out)
    assert same_res["output_dir"] == str(orig_dir.resolve()) and same_res["summary"]["sentinel"] == "orig"

    assert main(["remote", "collect", job_id, "--remote-dir", str(remote_dir), "--output-dir", str(other_dir), "--compact"]) == 2
    bad_res = json.loads(capsys.readouterr().out)
    assert bad_res["ok"] is False and bad_res["error"]["code"] == "remote_collect_target_mismatch"
    assert str(orig_dir.resolve()) in bad_res["error"]["message"]
    assert str(orig_dir.resolve()) in bad_res["error"]["fix"]

    # CB-5(C): default logs pass without non-temporal override, while time-series summary.json enforces end_date <= feature_end.
    bdir = tmp_path / "bundle_tampered"
    (bdir / "logs").mkdir(parents=True)
    (bdir / "COMPLETE").write_text("ok\n", encoding="utf-8")
    (bdir / "logs" / "stdout.log").write_text("ok\n", encoding="utf-8")
    (bdir / "logs" / "stderr.log").write_text("", encoding="utf-8")
    (bdir / "summary.json").write_text(json.dumps({"end_date": "2024-01-09"}), encoding="utf-8")
    arts = tuple(
        SnapshotFileEntry(
            relpath=rel, sha256=sha256_file(bdir / rel), size_bytes=(bdir / rel).stat().st_size,
            role=("log" if rel.startswith("logs/") else "output"),
        )
        for rel in ("logs/stdout.log", "logs/stderr.log", "summary.json")
    )
    ts_spec = JobSpec(
        job_id="ts-tamper", command="tools.demo_cli", argv=("time-series-analysis",), executor="colab",
        source_hash="b" * 64, binding_hash=None, profile_hash=None,
        output_context={"command": "time-series-analysis"},
        date_window={"start": "2024-01-02", "feature_end": "2024-01-02", "label_end": "2024-01-02"},
        created_at="2024-01-02T00:00:00+00:00",
    )
    bundle = ResultBundle(
        bundle_id="b-ts-tampered", job_id="ts-tamper", bundle_sha256="pending", source_hash="b" * 64,
        binding_hash=None, profile_hash=None, output_context={"command": "time-series-analysis"},
        date_window={"start": "2024-01-02", "feature_end": "2024-01-02", "label_end": "2024-01-02"},
        staging_db_relpath=None, artifacts=arts, runtime_metadata={},
    )
    bundle = ResultBundle(**{**bundle.to_dict(), "artifacts": arts, "bundle_sha256": compute_bundle_sha256(bundle)})
    write_result_bundle(bdir / "bundle.json", bundle)
    ts_v = importer.verify_bundle(bdir, expected_job=ts_spec)
    assert ts_v.ok is False and any("summary.json:end_date" in err for err in ts_v.errors)
    sfa_bdir = tmp_path / "bundle_sfa"
    (sfa_bdir / "logs").mkdir(parents=True)
    (sfa_bdir / "COMPLETE").write_text("ok\n", encoding="utf-8")
    (sfa_bdir / "logs" / "stdout.log").write_text("ok\n", encoding="utf-8")
    (sfa_bdir / "logs" / "stderr.log").write_text("", encoding="utf-8")
    (sfa_bdir / "summary.json").write_text(json.dumps({"factor": "DemoMomentum"}), encoding="utf-8")
    sfa_arts = tuple(
        SnapshotFileEntry(
            relpath=rel, sha256=sha256_file(sfa_bdir / rel), size_bytes=(sfa_bdir / rel).stat().st_size,
            role=("log" if rel.startswith("logs/") else "output"),
        )
        for rel in ("logs/stdout.log", "logs/stderr.log", "summary.json")
    )
    sfa_spec = JobSpec(
        job_id="sfa-ok", command="tools.demo_cli", argv=("single-factor-analysis",), executor="colab",
        source_hash="b" * 64, binding_hash=None, profile_hash=None,
        output_context={"command": "single-factor-analysis"},
        date_window={"start": "2024-01-02", "feature_end": "2024-01-02", "label_end": "2024-01-02"},
        created_at="2024-01-02T00:00:00+00:00",
    )
    sfa_b = ResultBundle(
        bundle_id="b-sfa", job_id="sfa-ok", bundle_sha256="pending", source_hash="b" * 64,
        binding_hash=None, profile_hash=None, output_context={"command": "single-factor-analysis"},
        date_window={"start": "2024-01-02", "feature_end": "2024-01-02", "label_end": "2024-01-02"},
        staging_db_relpath=None, artifacts=sfa_arts, runtime_metadata={},
    )
    sfa_b = ResultBundle(**{**sfa_b.to_dict(), "artifacts": sfa_arts, "bundle_sha256": compute_bundle_sha256(sfa_b)})
    write_result_bundle(sfa_bdir / "bundle.json", sfa_b)
    sfa_v = importer.verify_bundle(sfa_bdir, expected_job=sfa_spec)
    assert sfa_v.ok is True, sfa_v.errors


def test_cli_colab_csv_calendar_view_and_leading_zero_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("ALPHAKILN_REMOTE_DIR", raising=False)
    monkeypatch.delenv("QUANT_REMOTE_DIR", raising=False)

    bars_csv, fac_csv = tmp_path / "bars.csv", tmp_path / "factors.csv"
    bars_csv.write_text(
        "instrument_id,timestamp_utc,frequency,open,high,low,close,volume,source,data_version\n"
        "000001,2024-01-07T23:05:00Z,60min,100,101,99,100.5,10,syn,v1\n"
        "000001,2024-01-08T15:00:00Z,60min,100.5,102,100,101.0,20,syn,v1\n"
        "000010,2024-01-07T23:05:00Z,60min,200,201,199,200.5,10,syn,v1\n"
        "000010,2024-01-08T15:00:00Z,60min,200.5,202,200,201.0,20,syn,v1\n",
        encoding="utf-8",
    )
    fac_csv.write_text(
        "instrument_id,timestamp_utc,factor_value\n"
        "000001,2024-01-07T23:05:00Z,1.0\n"
        "000001,2024-01-08T15:00:00Z,2.0\n"
        "000010,2024-01-07T23:05:00Z,-1.0\n"
        "000010,2024-01-08T15:00:00Z,-2.0\n",
        encoding="utf-8",
    )
    cfg = tmp_path / "cme_eth.json"
    cfg.write_text(json.dumps({
        "analysis_mode": "time_series", "bars_csv": str(bars_csv), "factors_csv": str(fac_csv),
        "calendar": "CME_Equity", "view": "ETH", "start_date": "2024-01-08", "end_date": "2024-01-08",
        "horizons": [1], "n_quantiles": 2, "min_ic_samples": 2,
    }), encoding="utf-8")
    remote_dir = tmp_path / "drive"
    assert main(["time-series-analysis", "--config", str(cfg), "--executor", "colab",
                 "--remote-dir", str(remote_dir), "--no-wait", "--compact"]) == 0
    job_id = json.loads(capsys.readouterr().out)["job_id"]
    job_dir = remote_dir / "jobs" / "pending" / job_id
    from utils.code_version import resolve_code_version

    job_spec = json.loads((job_dir / "job.json").read_text(encoding="utf-8"))
    assert job_spec["output_context"]["quantation_code_version"] == resolve_code_version()[0]
    snap_dir = job_dir / "snapshot"
    manifest = json.loads((snap_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["pit_metadata"]["calendar_id"] == "CME_Equity"
    bars_pq = pd.read_parquet(snap_dir / manifest["tables"]["bars"]["relpath"])
    assert set(bars_pq["instrument_id"].tolist()) == {"000001", "000010"}
    exported_ts = sorted(pd.Timestamp(t).strftime("%Y-%m-%dT%H:%M:%SZ") for t in bars_pq["timestamp_utc"].unique())
    assert exported_ts == ["2024-01-07T23:05:00Z", "2024-01-08T15:00:00Z"]

    # Also verify window [2024-01-08, 2024-01-08] excludes next-session overnight bar 2024-01-08T23:05:00Z (session 2024-01-09).
    from tools.remote.snapshot_export import export_snapshot
    from utils.session_calendar import SessionCalendar

    bars_with_next = tmp_path / "bars_with_next.csv"
    bars_with_next.write_text(
        bars_csv.read_text(encoding="utf-8")
        + "000001,2024-01-08T23:05:00Z,60min,101.0,103,100.5,102.0,30,syn,v1\n"
        + "000010,2024-01-08T23:05:00Z,60min,201.0,203,200.5,202.0,30,syn,v1\n",
        encoding="utf-8",
    )
    cal = SessionCalendar("CME_Equity", "2024-01-08", "2024-01-09")
    m_cut = export_snapshot(
        tmp_path / "snap_cut",
        date_window={"start": "2024-01-08", "feature_end": "2024-01-08", "label_end": "2024-01-08"},
        mode="general", csv_sources={"bars": bars_with_next},
        calendar=cal, timezone_name=cal.timezone, view="ETH",
    )
    cut_pq = pd.read_parquet(tmp_path / "snap_cut" / m_cut.tables["bars"]["relpath"])
    assert sorted(pd.Timestamp(t).strftime("%Y-%m-%dT%H:%M:%SZ") for t in cut_pq["timestamp_utc"].unique()) == [
        "2024-01-07T23:05:00Z", "2024-01-08T15:00:00Z",
    ]
    assert set(cut_pq["instrument_id"].tolist()) == {"000001", "000010"}

    # B1 (I2/I5): CLI RTH submission preserves full-session ETH bars for raw_coverage, avoiding MISSING_BAR -> INSUFFICIENT_HISTORY drift.
    from backtest_and_analysis.time_series import BarReturnLabeler, read_bar_csv
    from tools.agent_harness.time_series_analysis import _read_tabular_input
    from utils.contracts.bar_contracts import ExclusionReason

    rth_bars = tmp_path / "rth_bars.csv"
    rth_bars.write_text(
        "instrument_id,timestamp_utc,frequency,open,high,low,close,volume,source,data_version,factor_value\n"
        "000001,2024-01-08T14:30:00Z,30min,100,101,99,100,10,syn,v1,1\n"
        "000001,2024-01-08T21:30:00Z,30min,101,102,100,101,10,syn,v1,2\n",
        encoding="utf-8",
    )
    rth_cfg = tmp_path / "cme_rth.json"
    rth_cfg.write_text(json.dumps({
        "analysis_mode": "time_series", "bars_csv": str(rth_bars),
        "calendar": "CME_Equity", "view": "RTH", "start_date": "2024-01-08", "end_date": "2024-01-08",
        "horizons": [1], "n_quantiles": 2, "min_ic_samples": 2,
    }), encoding="utf-8")
    assert main(["time-series-analysis", "--config", str(rth_cfg), "--executor", "colab",
                 "--remote-dir", str(remote_dir), "--no-wait", "--compact"]) == 0
    rth_jid = json.loads(capsys.readouterr().out)["job_id"]
    rth_snap = remote_dir / "jobs" / "pending" / rth_jid / "snapshot"
    rth_manifest = json.loads((rth_snap / "manifest.json").read_text(encoding="utf-8"))
    local_rth = read_bar_csv(rth_bars)
    remote_rth = _read_tabular_input(rth_snap / rth_manifest["tables"]["bars"]["relpath"], "bars")
    assert remote_rth.attrs["raw_coverage_end_utc"] == local_rth.attrs["raw_coverage_end_utc"]
    lab = BarReturnLabeler(SessionCalendar("CME_Equity", "2024-01-08", "2024-01-08"), view="RTH", horizons=[1], entry_offset_bars=1)
    expected_reasons = [ExclusionReason.MISSING_BAR]
    assert lab.label(local_rth).exclusion_reason.tolist() == expected_reasons
    assert lab.label(remote_rth).exclusion_reason.tolist() == expected_reasons


@pytest.mark.slow
@pytest.mark.parametrize(("view", "overrides"), [("ETH", None), ("RTH", None), ("ETH", "yaml")])
def test_cli_colab_overnight_leading_zero_csv_parity_e2e(
    view: str, overrides: str | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from tools.remote.worker import run_remote_job
    from utils.session_calendar import SessionCalendar

    monkeypatch.chdir(tmp_path)
    cal = SessionCalendar("CME_Equity", "2024-01-02", "2024-01-12")
    sessions = [ts.strftime("%Y-%m-%d") for ts in cal.sessions()[:6]]
    b_rows, f_rows = [], []
    freq = "30min" if view == "RTH" else "60min"
    for idx, sess in enumerate(sessions):
        if view == "RTH":
            # Include RTH bars with a missing 15:00Z bar plus an ETH 21:30Z bar in the same session to verify raw_coverage parity.
            slots = (
                pd.Timestamp(f"{sess}T14:30:00Z"),
                pd.Timestamp(f"{sess}T15:30:00Z"),
                pd.Timestamp(f"{sess}T16:30:00Z"),
                pd.Timestamp(f"{sess}T21:30:00Z"),
            )
        else:
            slots = (
                cal.session_on(sess, "ETH").segments[0][0].tz_convert("UTC"),
                pd.Timestamp(f"{sess}T15:00:00Z"),
            )
        for inst, sign in (("000001", 1.0), ("000010", -1.0)):
            for step, ts in enumerate(slots):
                px = 100.0 + sign * (idx * len(slots) + step) * 0.5
                b_rows.append({
                    "instrument_id": inst, "timestamp_utc": ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "frequency": freq, "open": px, "high": px + 1.0, "low": px - 1.0,
                    "close": px + 0.4, "volume": 100.0, "source": "syn", "data_version": "v1",
                })
                f_rows.append({"instrument_id": inst, "timestamp_utc": ts.strftime("%Y-%m-%dT%H:%M:%SZ"), "factor_value": sign * (idx + step + 1)})
    pd.DataFrame(b_rows).to_csv(tmp_path / "bars.csv", index=False)
    pd.DataFrame(f_rows).to_csv(tmp_path / "factors.csv", index=False)
    cfg = tmp_path / "cfg.json"
    cfg_spec = {
        "analysis_mode": "time_series", "bars_csv": "bars.csv", "factors_csv": "factors.csv",
        "calendar": "CME_Equity", "view": view, "start_date": sessions[0], "end_date": sessions[-1],
        "horizons": [1], "n_quantiles": 2, "min_ic_samples": 2,
    }
    if overrides == "yaml":
        # I2: a YAML override must stage as YAML and keep the client and worker calendar_hash identical.
        (tmp_path / "overrides.yaml").write_text("schema_version: 1\ncalendars: {}\n", encoding="utf-8")
        cfg_spec["calendar_overrides_path"] = str(tmp_path / "overrides.yaml")
    cfg.write_text(json.dumps(cfg_spec), encoding="utf-8")
    remote_dir, loc_out, col_out = tmp_path / "drive", tmp_path / "loc", tmp_path / "col"
    assert main(["time-series-analysis", "--config", str(cfg), "--output-dir", str(loc_out), "--compact"]) == 0
    loc_pay = json.loads(capsys.readouterr().out)
    assert main(["time-series-analysis", "--config", str(cfg), "--output-dir", str(col_out),
                 "--executor", "colab", "--remote-dir", str(remote_dir), "--no-wait", "--compact"]) == 0
    job_id = json.loads(capsys.readouterr().out)["job_id"]
    if overrides == "yaml":
        import tarfile

        with tarfile.open(next((remote_dir / "jobs" / "pending" / job_id).glob("*.tar.gz"))) as tf:
            names = tf.getnames()
            member = next(m for m in tf.getmembers() if m.name.endswith("tools/_remote_inputs/config.json"))
            staged_cfg = json.loads(tf.extractfile(member).read().decode("utf-8"))
        assert any(n.endswith("tools/_remote_inputs/calendar_overrides.yaml") for n in names)
        assert staged_cfg["calendar_overrides_path"] == "tools/_remote_inputs/calendar_overrides.yaml"
    assert run_remote_job(remote_dir / "jobs" / "pending" / job_id, local_mode=True)["ok"] is True
    assert main(["remote", "collect", job_id, "--remote-dir", str(remote_dir), "--compact"]) == 0
    col_pay = json.loads(capsys.readouterr().out)
    assert col_pay["status"] == "imported"
    assert col_pay["summary"]["calendar_identity"]["calendar_hash"] == loc_pay["metrics"]["calendar_identity"]["calendar_hash"]
    pd.testing.assert_frame_equal(pd.read_csv(col_out / "ic_by_horizon.csv"), pd.read_csv(loc_out / "ic_by_horizon.csv"))
    loc_lbl = pd.read_csv(loc_out / "per_bar_labels.csv", dtype={"instrument_id": str})
    col_lbl = pd.read_csv(col_out / "per_bar_labels.csv", dtype={"instrument_id": str})
    pd.testing.assert_frame_equal(col_lbl, loc_lbl)
    assert set(col_lbl["instrument_id"].tolist()) == {"000001", "000010"}
    if view == "RTH":
        assert "missing_bar" in set(col_lbl["exclusion_reason"].dropna().astype(str))


@pytest.mark.parametrize("case", [
    "sfa_symlink_factor", "sfa_sensitive_env", "sfa_sensitive_duckdb",
    "ts_symlink_factor", "ts_dir_symlink", "ts_sensitive_pem", "ts_sensitive_overrides",
])
def test_cli_colab_preflight_rejects_disallowed_raw_inputs(
    case: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    from examples.synthetic_bars import write_demo_bars

    monkeypatch.chdir(tmp_path)
    root = Path(__file__).resolve().parents[1]
    remote_dir = tmp_path / "drive"
    make_prices(sessions=60, assets=4).to_csv("prices.csv", index=False)
    real_factor = tmp_path / "real_factor.py"
    real_factor.write_text("from examples.momentum import DemoMomentum\nclass OkF(DemoMomentum):\n    pass\n", encoding="utf-8")

    def _symlink_or_skip(link: Path, target: Path) -> None:
        try:
            link.symlink_to(target)
        except OSError as exc:
            if os.name == "nt" and getattr(exc, "winerror", None) == 1314:
                pytest.skip(f"Symlink privilege unavailable on Windows (WinError 1314): {exc}")
            raise

    if case.startswith("sfa_"):
        fpath: Path
        if case == "sfa_symlink_factor":
            fpath = tmp_path / "sym_factor.py"
            _symlink_or_skip(fpath, real_factor)
        elif case == "sfa_sensitive_env":
            fpath = tmp_path / ".env"
            fpath.write_text("API_KEY=1\n", encoding="utf-8")
        else:
            fpath = tmp_path / "leak.duckdb"
            fpath.write_bytes(b"DUCK")
        cfg = tmp_path / "daily.json"
        cfg.write_text(json.dumps({
            "input_csv": "prices.csv", "factor_file": str(fpath), "factor_class": "OkF",
            "calendar_file": str(root / "config/demo_calendar.json"), "periods": [1, 5],
        }), encoding="utf-8")
        argv = ["single-factor-analysis", "--config", str(cfg), "--executor", "colab", "--remote-dir", str(remote_dir), "--compact"]
    else:
        spec = write_demo_bars(tmp_path / "bars.csv")
        ts_cfg = tmp_path / "bars.json"
        ts_factor = tmp_path / "ts_factor.py"
        ts_factor.write_text("class F:\n    pass\n", encoding="utf-8")
        if case == "ts_symlink_factor":
            sym = tmp_path / "sym_ts.py"
            _symlink_or_skip(sym, ts_factor)
            spec["factor_file"] = str(sym)
        elif case == "ts_dir_symlink":
            real_dir = tmp_path / "real_dir"
            real_dir.mkdir()
            (real_dir / "f.py").write_text("class F:\n    pass\n", encoding="utf-8")
            sym_dir = tmp_path / "sym_dir"
            _symlink_or_skip(sym_dir, real_dir)
            spec["factor_file"] = "sym_dir/f.py"
        elif case == "ts_sensitive_pem":
            pem = tmp_path / "key.pem"
            pem.write_text("PRIVATE", encoding="utf-8")
            spec["factor_file"] = str(pem)
        else:
            ov = tmp_path / "my_secret.json"
            ov.write_text("{}", encoding="utf-8")
            spec["calendar_overrides_path"] = str(ov)
        ts_cfg.write_text(json.dumps(spec), encoding="utf-8")
        argv = ["time-series-analysis", "--config", str(ts_cfg), "--executor", "colab", "--remote-dir", str(remote_dir), "--compact"]

    assert main(argv) == 2
    err = json.loads(capsys.readouterr().out)
    assert err["ok"] is False and err["error"]["code"] == "security_audit_failed"
    assert not (remote_dir / "jobs" / "pending").exists()


@pytest.mark.parametrize("suffix", [".json", ".yaml", ".yml"])
def test_public_colab_preflight_accepts_calendar_override_formats(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, suffix: str,
) -> None:
    import argparse
    from tools.demo_cli import _preflight_audit_public_ts_inputs

    monkeypatch.chdir(tmp_path)
    override = tmp_path.resolve() / f"overrides{suffix}"
    body = '{"schema_version": 1, "calendars": {}}' if suffix == ".json" else "schema_version: 1\ncalendars: {}\n"
    override.write_text(body, encoding="utf-8")
    cfg = tmp_path.resolve() / "input.json"
    cfg.write_text(json.dumps({"calendar_overrides_path": str(override)}), encoding="utf-8")
    audited = _preflight_audit_public_ts_inputs(argparse.Namespace(config=str(cfg)))
    assert audited["cfg:calendar_overrides_path"] == override


def test_public_colab_rejects_invalid_yaml_calendar_override(tmp_path: Path) -> None:
    from tools.demo_cli import _flat_calendar_overrides_yaml
    from tools.remote.contracts import SecurityAuditError

    override = tmp_path / "overrides.yaml"
    override.write_text("schema_version: 2\ncalendars: {}\n", encoding="utf-8")
    with pytest.raises(SecurityAuditError, match="SCHEMA_VALIDATION_ERROR"):
        _flat_calendar_overrides_yaml(override)


def test_cli_remote_disable_switch_blocks_remote_without_io_and_keeps_local(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    import os
    from examples.synthetic_bars import write_demo_bars
    from tools import demo_cli
    from tools.remote import backend as remote_backend

    root = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(tmp_path)
    remote_dir = tmp_path / "never_touched_drive"

    make_prices(sessions=60, assets=4).to_csv(tmp_path / "prices.csv", index=False)
    sfa_cfg = tmp_path / "daily.json"
    sfa_cfg.write_text(json.dumps({
        "input_csv": "prices.csv", "factor_file": str(root / "examples/momentum.py"),
        "factor_class": "DemoMomentum", "calendar_file": str(root / "config/demo_calendar.json"), "periods": [1, 5],
    }), encoding="utf-8")
    ts_cfg = tmp_path / "bars.json"
    ts_cfg.write_text(json.dumps(write_demo_bars(tmp_path / "bars.csv")), encoding="utf-8")

    # Comprehensive zero-IO and zero-resolution spy on remote_dir across Path, os, and backend resolution.
    remote_prefix = os.path.abspath(str(remote_dir))

    def _is_remote_path(val: object) -> bool:
        try:
            cand = os.path.abspath(os.fspath(val))  # type: ignore[arg-type]
        except TypeError:
            return False
        return cand == remote_prefix or cand.startswith(remote_prefix + os.sep)

    def _forbid_remote(op: str, target: object) -> None:
        if _is_remote_path(target):
            raise AssertionError(f"remote_dir {op} touched while disabled: {target}")

    for meth_name in ("mkdir", "open", "exists", "is_dir", "is_file", "is_symlink",
                      "stat", "lstat", "iterdir", "glob", "rglob", "read_text", "read_bytes", "write_text", "write_bytes"):
        orig_meth = getattr(Path, meth_name)

        def _make_path_spy(orig_fn, name):
            def _spied(self: Path, *args, **kwargs):
                _forbid_remote(f"Path.{name}", self)
                return orig_fn(self, *args, **kwargs)
            return _spied

        monkeypatch.setattr(Path, meth_name, _make_path_spy(orig_meth, meth_name))

    for os_fn_name in ("stat", "lstat", "listdir", "scandir", "makedirs", "mkdir", "open"):
        orig_os_fn = getattr(os, os_fn_name)

        def _make_os_spy(orig_fn, name):
            def _spied(path, *args, **kwargs):
                _forbid_remote(f"os.{name}", path)
                return orig_fn(path, *args, **kwargs)
            return _spied

        monkeypatch.setattr(os, os_fn_name, _make_os_spy(orig_os_fn, os_fn_name))

    monkeypatch.setattr(
        remote_backend, "resolve_remote_dir",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("resolve_remote_dir called while disabled")),
    )

    remote_invocations = (
        ["single-factor-analysis", "--config", str(sfa_cfg), "--executor", "colab", "--remote-dir", str(remote_dir), "--dry-run", "--compact"],
        ["single-factor-analysis", "--config", str(sfa_cfg), "--executor", "colab", "--remote-dir", str(remote_dir), "--compact"],
        ["time-series-analysis", "--config", str(ts_cfg), "--executor", "colab", "--remote-dir", str(remote_dir), "--dry-run", "--compact"],
        ["time-series-analysis", "--config", str(ts_cfg), "--executor", "colab", "--remote-dir", str(remote_dir), "--compact"],
        ["remote", "status", "job-1", "--remote-dir", str(remote_dir), "--compact"],
        ["remote", "collect", "job-1", "--remote-dir", str(remote_dir), "--compact"],
        ["remote", "cancel", "job-1", "--remote-dir", str(remote_dir), "--compact"],
    )

    def _assert_all_remote_blocked(label: str) -> None:
        for argv in remote_invocations:
            assert main(argv) == 2, (label, argv)
            payload = json.loads(capsys.readouterr().out)
            assert payload["ok"] is False and payload["error"]["code"] == "remote_execution_disabled", (label, argv, payload)
            assert payload["next_actions"]
        for local_argv in (
            ["single-factor-analysis", "--config", str(sfa_cfg), "--executor", "local", "--dry-run", "--compact"],
            ["time-series-analysis", "--config", str(ts_cfg), "--executor", "local", "--dry-run", "--compact"],
        ):
            assert main([*local_argv, "--wait-sec", "10", "--remote-dir", str(remote_dir)]) == 0, (label, local_argv)
            local_plan = json.loads(capsys.readouterr().out)
            assert local_plan["ok"] is True and local_plan["dry_run"] is True

    # 1. Environment variable switch across all remote entries.
    monkeypatch.setenv("ALPHAKILN_DISABLE_REMOTE", "1")
    _assert_all_remote_blocked("env")
    monkeypatch.delenv("ALPHAKILN_DISABLE_REMOTE")

    # 2. Config-file switch (ALPHAKILN_CONFIG TOML & ./alphakiln.json) across all remote entries.
    cfg_toml = tmp_path / "alphakiln_policy.toml"
    cfg_toml.write_text("[remote]\ndisabled = true\n", encoding="utf-8")
    monkeypatch.setenv("ALPHAKILN_CONFIG", str(cfg_toml))
    _assert_all_remote_blocked("alphakiln_config_toml")
    monkeypatch.delenv("ALPHAKILN_CONFIG")

    (tmp_path / "alphakiln.json").write_text(json.dumps({"remote": {"disabled": True}}), encoding="utf-8")
    _assert_all_remote_blocked("cwd_alphakiln_json")
    (tmp_path / "alphakiln.json").unlink()

    # 3. Per-run --config switch for both single-factor-analysis and time-series-analysis.
    run_disabled_sfa = tmp_path / "daily_disabled.json"
    run_disabled_sfa.write_text(json.dumps({
        "input_csv": "prices.csv", "factor_file": str(root / "examples/momentum.py"),
        "factor_class": "DemoMomentum", "calendar_file": str(root / "config/demo_calendar.json"),
        "periods": [1, 5], "disable_remote": True,
    }), encoding="utf-8")
    assert main(["single-factor-analysis", "--config", str(run_disabled_sfa), "--executor", "colab", "--remote-dir", str(remote_dir), "--compact"]) == 2
    assert json.loads(capsys.readouterr().out)["error"]["code"] == "remote_execution_disabled"

    ts_disabled_payload = json.loads(ts_cfg.read_text(encoding="utf-8"))
    ts_disabled_payload["remote"] = {"disabled": True}
    run_disabled_ts = tmp_path / "bars_disabled.json"
    run_disabled_ts.write_text(json.dumps(ts_disabled_payload), encoding="utf-8")
    assert main(["time-series-analysis", "--config", str(run_disabled_ts), "--executor", "colab", "--remote-dir", str(remote_dir), "--compact"]) == 2
    assert json.loads(capsys.readouterr().out)["error"]["code"] == "remote_execution_disabled"

    # Guard on _colab_backend also fails closed when remote is disabled.
    monkeypatch.setenv("ALPHAKILN_DISABLE_REMOTE", "true")
    with pytest.raises(Exception, match="ALPHAKILN_DISABLE_REMOTE"):
        demo_cli._colab_backend(str(remote_dir))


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


def test_cli_utf8_path_dry_run(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    out = tmp_path / "量化 research" / "out"
    env = dict(os.environ, PYTHONPATH=str(root))
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "tools.demo_cli",
            "daily-demo",
            "--dry-run",
            "--compact",
            "--output-dir",
            str(out),
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout.decode("utf-8"))
    assert payload["ok"] is True and payload["dry_run"] is True
    assert Path(payload["plan"]["output_dir"]) == out.resolve()
    assert not out.exists()


@pytest.mark.parametrize("kind", ["daily-demo", "single-factor-analysis", "bar-demo", "time-series-analysis"])
def test_unified_evaluation_json_envelope_and_backward_compat(
    kind: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    from tools.agent_harness.handlers import time_series as ts_handler
    from tools.agent_harness.runner import HarnessResult

    monkeypatch.chdir(tmp_path)
    out_dir = tmp_path / f"{kind}_out"

    if kind == "daily-demo":
        argv = ["daily-demo", "--output-dir", str(out_dir), "--compact"]
    elif kind == "single-factor-analysis":
        make_prices(sessions=30, assets=8).to_csv(tmp_path / "prices.csv", index=False)
        cfg = tmp_path / "daily.json"
        cfg.write_text(json.dumps({
            "input_csv": "prices.csv",
            "factor_file": "@workspace/examples/momentum.py",
            "factor_class": "DemoMomentum",
            "calendar_file": "@workspace/config/demo_calendar.json",
            "periods": [1, 5],
        }), encoding="utf-8")
        argv = ["single-factor-analysis", "--config", str(cfg), "--output-dir", str(out_dir), "--compact"]
    else:
        stub_dir = tmp_path / "stub_eval"
        stub_dir.mkdir(parents=True, exist_ok=True)
        eval_summary_path = stub_dir / "summary.json"
        eval_summary_path.write_text(json.dumps({"analysis_mode": "time_series"}), encoding="utf-8")
        fake_result = HarnessResult(
            action="time-series-analysis",
            ok=True,
            exit_code=0,
            status="succeeded",
            reason="ok",
            mode="subprocess",
            output_dir=tmp_path / "harness_run",
            command=["python", "-m", "tools.agent_harness.time_series_analysis"],
            metrics={"analysis_mode": "time_series", "results_db": {"path": str(tmp_path / "eval.duckdb")}},
            artifacts=[
                {"artifact_type": "summary", "path": str(tmp_path / "harness_run" / "summary.json")},
                {"artifact_type": "evaluation_summary", "path": str(eval_summary_path)},
            ],
            warnings=[],
        )
        monkeypatch.setattr(ts_handler, "_handle_time_series_analysis", lambda *_a, **_kw: fake_result)
        if kind == "bar-demo":
            argv = ["bar-demo", "--output-dir", str(out_dir), "--compact"]
        else:
            cfg = tmp_path / "bar.json"
            cfg.write_text("{}", encoding="utf-8")
            argv = ["time-series-analysis", "--config", str(cfg), "--output-dir", str(out_dir), "--compact"]

    assert main(argv) == 0
    captured = capsys.readouterr()
    lines = captured.out.splitlines()
    assert len(lines) == 1
    payload = json.loads(lines[0])

    unified_keys = {"ok", "exit_code", "command", "output_dir", "metrics", "artifacts", "next_actions"}
    assert unified_keys <= set(payload)
    assert payload["ok"] is True and type(payload["exit_code"]) is int and payload["exit_code"] == 0
    assert isinstance(payload["output_dir"], str) and payload["output_dir"]
    assert isinstance(payload["metrics"], dict)
    assert isinstance(payload["next_actions"], list) and all(isinstance(item, str) for item in payload["next_actions"])

    if kind in {"daily-demo", "single-factor-analysis"}:
        assert isinstance(payload["command"], str) and payload["command"] == kind
        assert isinstance(payload["artifacts"], dict)
        assert Path(payload["output_dir"]).resolve() == out_dir.resolve()
        assert (out_dir / "summary.json").is_file()
        legacy_keys = {
            "factor", "rows", "assets", "periods", "output_dir", "execution_lag",
            "ic_mean", "calendar_id", "calendar_sha256", "ic_observations",
            "return_definition", "causal_gate", "horizons",
        }
        assert legacy_keys <= set(payload)
        assert {
            "factor", "rows", "assets", "periods", "execution_lag", "ic_mean",
            "ic_observations", "calendar_id", "calendar_sha256", "return_definition",
            "causal_gate", "horizons",
        } <= set(payload["metrics"])
        for key in ("factor", "rows", "assets", "periods", "execution_lag", "ic_mean", "calendar_id", "horizons"):
            assert payload["metrics"][key] == payload[key]
        assert payload["artifacts"]["output_dir"] == payload["output_dir"]
        assert Path(payload["artifacts"]["summary_json"]).is_file()
        assert Path(payload["artifacts"]["factor_values_csv"]).is_file()
    else:
        assert isinstance(payload["command"], dict)
        assert {"name", "argv", "mode", "run_id"} <= set(payload["command"])
        assert isinstance(payload["command"]["name"], str) and isinstance(payload["command"]["argv"], list)
        assert isinstance(payload["artifacts"], list) and all(isinstance(item, dict) for item in payload["artifacts"])
        assert payload["metrics"]["analysis_mode"] == "time_series"
        eval_summary = next(
            item["path"] for item in payload["artifacts"] if item["artifact_type"] == "evaluation_summary"
        )
        assert Path(payload["output_dir"]) == Path(eval_summary).parent


@pytest.mark.parametrize("mode", ["daily-cfg", "bar-cfg", "bar-legacy-cwd"])
def test_unified_relative_path_resolution_from_unrelated_cwd(
    mode: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    from examples.synthetic_bars import write_demo_bars

    cfg_dir = tmp_path / "configs"
    caller_dir = tmp_path / "caller"
    cfg_dir.mkdir()
    caller_dir.mkdir()

    if mode == "daily-cfg":
        make_prices(sessions=20, assets=6).to_csv(cfg_dir / "prices.csv", index=False)
        (caller_dir / "prices.csv").write_text("bad,csv\n", encoding="utf-8")
        cfg_path = cfg_dir / "daily.json"
        cfg_path.write_text(json.dumps({
            "input_csv": "prices.csv",
            "factor_file": "@workspace/examples/momentum.py",
            "factor_class": "DemoMomentum",
            "calendar_file": "@workspace/config/demo_calendar.json",
            "output_dir": "cfg_result",
            "periods": [1, 5],
        }), encoding="utf-8")
        monkeypatch.chdir(caller_dir)
        assert main(["single-factor-analysis", "--config", str(cfg_path), "--dry-run", "--compact"]) == 0
        plan_cfg = json.loads(capsys.readouterr().out)["plan"]
        assert Path(plan_cfg["input_csv"]) == (cfg_dir / "prices.csv").resolve()
        assert Path(plan_cfg["output_dir"]) == (cfg_dir / "cfg_result").resolve()
        assert main([
            "single-factor-analysis", "--config", str(cfg_path),
            "--output-dir", "cli_out", "--dry-run", "--compact",
        ]) == 0
        plan_cli = json.loads(capsys.readouterr().out)["plan"]
        assert Path(plan_cli["output_dir"]) == (caller_dir / "cli_out").resolve()
        assert not (cfg_dir / "cfg_result").exists() and not (caller_dir / "cli_out").exists()
        return

    if mode == "bar-cfg":
        spec = write_demo_bars(cfg_dir / "bars.csv")
        (caller_dir / "bars.csv").write_text("bad,csv\n", encoding="utf-8")
        spec.update(
            bars_csv="bars.csv",
            calendar_overrides_path="@workspace/config/markets/_shared/calendar_overrides.yaml",
            output_dir="result",
            results_db="eval.duckdb",
        )
        cfg_path = cfg_dir / "bar.json"
        cfg_path.write_text(json.dumps(spec), encoding="utf-8")
        monkeypatch.chdir(caller_dir)
        assert main(["time-series-analysis", "--config", str(cfg_path), "--dry-run", "--compact"]) == 0
        plan = json.loads(capsys.readouterr().out)["plan"]
        assert Path(plan["inputs"]["bars_csv"]) == (cfg_dir / "bars.csv").resolve()
        assert Path(plan["output_dir"]) == (caller_dir / "result").resolve()
        assert Path(plan["results_db"]) == (caller_dir / "eval.duckdb").resolve()
        assert not (caller_dir / "result").exists() and not (cfg_dir / "result").exists()
        assert main([
            "time-series-analysis", "--config", str(cfg_path),
            "--output-dir", "cli_out", "--results-db", "cli_eval.duckdb", "--dry-run", "--compact",
        ]) == 0
        cli_plan = json.loads(capsys.readouterr().out)["plan"]
        assert Path(cli_plan["output_dir"]) == (caller_dir / "cli_out").resolve()
        assert Path(cli_plan["results_db"]) == (caller_dir / "cli_eval.duckdb").resolve()
        return

    spec = write_demo_bars(caller_dir / "legacy_bars.csv")
    spec["bars_csv"] = "legacy_bars.csv"
    cfg_path = cfg_dir / "legacy_bar.json"
    cfg_path.write_text(json.dumps(spec), encoding="utf-8")
    monkeypatch.chdir(caller_dir)
    with caplog.at_level("WARNING"):
        assert main(["time-series-analysis", "--config", str(cfg_path), "--dry-run", "--compact"]) == 0
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["ok"] is True
    assert Path(payload["plan"]["inputs"]["bars_csv"]) == (caller_dir / "legacy_bars.csv").resolve()
    assert "falling back to CWD path" in (caplog.text + captured.err)


@pytest.mark.parametrize(("kind", "case", "bad_ref"), [
    ("single-factor-analysis", "input", "@workspace/../../etc/passwd"),
    ("single-factor-analysis", "input", "@workspace//etc/passwd"),
    ("single-factor-analysis", "input", "@workspace/~/secret"),
    ("time-series-analysis", "input", "@workspace/../../etc/passwd"),
    ("time-series-analysis", "input", "@workspace//etc/passwd"),
    ("single-factor-analysis", "cfg_output_dir", "@workspace/out"),
    ("single-factor-analysis", "cli_output_dir", "@workspace/out"),
    ("single-factor-analysis", "cli_output_dir", "@workspace\\out"),
    ("time-series-analysis", "cfg_output_dir", "@workspace/out"),
    ("time-series-analysis", "cfg_output_dir", "@workspace\\out"),
    ("time-series-analysis", "cfg_output_root", "@workspace/harness_out"),
    ("time-series-analysis", "cfg_results_db", "@workspace/eval.duckdb"),
    ("time-series-analysis", "cli_output_dir", "@workspace/out"),
    ("time-series-analysis", "cli_output_dir", "@workspace\\out"),
    ("time-series-analysis", "cli_output_root", "@workspace/harness_out"),
    ("time-series-analysis", "cli_results_db", "@workspace/eval.duckdb"),
])
def test_workspace_prefix_rejects_path_traversal(
    kind: str, case: str, bad_ref: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    from examples.synthetic_bars import write_demo_bars

    monkeypatch.chdir(tmp_path)
    cfg_path = tmp_path / f"{kind}.json"
    extra_cli: list[str] = []
    if kind == "single-factor-analysis":
        make_prices(sessions=20, assets=4).to_csv(tmp_path / "prices.csv", index=False)
        cfg: dict[str, object] = {
            "input_csv": bad_ref if case == "input" else "prices.csv",
            "factor_file": "@workspace/examples/momentum.py",
            "factor_class": "DemoMomentum",
            "calendar_file": "@workspace/config/demo_calendar.json",
        }
        if case == "cfg_output_dir":
            cfg["output_dir"] = bad_ref
        elif case == "cli_output_dir":
            extra_cli = ["--output-dir", bad_ref]
        cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    else:
        spec = write_demo_bars(tmp_path / "bars.csv")
        if case == "input":
            spec["bars_csv"] = bad_ref
        elif case == "cfg_output_dir":
            spec["output_dir"] = bad_ref
        elif case == "cfg_output_root":
            spec["output_root"] = bad_ref
        elif case == "cfg_results_db":
            spec["results_db"] = bad_ref
        elif case == "cli_output_dir":
            extra_cli = ["--output-dir", bad_ref]
        elif case == "cli_output_root":
            extra_cli = ["--output-root", bad_ref]
        elif case == "cli_results_db":
            extra_cli = ["--results-db", bad_ref]
        cfg_path.write_text(json.dumps(spec), encoding="utf-8")

    assert main([kind, "--config", str(cfg_path), "--dry-run", "--compact", *extra_cli]) == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False and payload["exit_code"] == 2
    assert "error" in payload


@pytest.mark.parametrize(("candidate", "allowed"), [
    ("@workspace/out", False),
    ("@workspace\\out", False),
    ("win:@workspace/out", False),
    ("win:@workspace\\out", False),
    ("win:C:\\tmp\\out", True),
    ("win:@workspace_custom\\out", True),
])
def test_workspace_output_guard_cross_platform(candidate: str, allowed: bool) -> None:
    from pathlib import PureWindowsPath
    from tools.demo_cli import _reject_workspace_output_path

    val = PureWindowsPath(candidate.removeprefix("win:")) if candidate.startswith("win:") else candidate
    if allowed:
        _reject_workspace_output_path(val, field_name="--output-dir")
    else:
        with pytest.raises(ValueError, match="@workspace/"):
            _reject_workspace_output_path(val, field_name="--output-dir")


@pytest.mark.parametrize(("value", "errors", "allow_reconfigure"), [
    ("量化 research", "strict", True),
    ("量化 research", "strict", False),
    ("café", "strict", False),
    ("量化", "replace", False),
], ids=["reconfigure-utf8", "ascii-fallback", "cp1252-encodable-latin1", "cp1252-replace"])
def test_cli_stdout_cp1252_textiowrapper_handles_non_ascii_paths(
    value: str, errors: str, allow_reconfigure: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import io

    out = tmp_path / value / "out"
    raw_out = io.BytesIO()
    raw_err = io.BytesIO()

    class _StrictCp1252Wrapper(io.TextIOWrapper):
        def reconfigure(self, *args, **kwargs):
            if not allow_reconfigure:
                raise OSError("reconfigure unsupported")
            return super().reconfigure(*args, **kwargs)

    stdout_wrapper = _StrictCp1252Wrapper(raw_out, encoding="cp1252", errors=errors)
    stderr_wrapper = _StrictCp1252Wrapper(raw_err, encoding="cp1252", errors=errors)
    monkeypatch.setattr(sys, "stdout", stdout_wrapper)
    monkeypatch.setattr(sys, "stderr", stderr_wrapper)

    exit_code = main(["daily-demo", "--dry-run", "--compact", "--output-dir", str(out)])
    assert exit_code == 0
    stdout_wrapper.flush()
    lines = raw_out.getvalue().decode("utf-8").splitlines()
    assert len(lines) == 1
    payload = json.loads(lines[0])
    assert payload["ok"] is True and payload["dry_run"] is True
    assert Path(payload["plan"]["output_dir"]) == out.resolve()


def test_nere3265_remote_lock_and_colab_worker_align_with_pyproject() -> None:
    """NERE-3265 TD-P1-16: requirements-remote.lock, manifest/pack allowlists, and colab_worker.ipynb align with pyproject.toml."""
    import tomllib
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name
    from packaging.version import Version
    from tools.remote import manifest as remote_manifest, pack as remote_pack

    root = Path(__file__).resolve().parents[1]
    pyproj = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    lock_text = (root / "tools/remote/requirements-remote.lock").read_text(encoding="utf-8")
    assert "requirements.txt" not in lock_text and "pyproject.toml" in lock_text

    def _parse_reqs(lines: list[str]) -> dict[str, Requirement]:
        out: dict[str, Requirement] = {}
        for raw in lines:
            clean = raw.split("#", 1)[0].strip()
            if not clean:
                continue
            req = Requirement(clean)
            out[canonicalize_name(req.name)] = req
        return out

    lock_reqs = _parse_reqs(lock_text.splitlines())
    core_reqs = _parse_reqs(pyproj["project"]["dependencies"])
    opt_groups = pyproj["project"]["optional-dependencies"]
    expected_reqs = dict(core_reqs)
    for group in ("dev", "synthesis", "qlib", "acceleration", "backtest"):
        for name, req in _parse_reqs(opt_groups[group]).items():
            if name not in expected_reqs and name != "numpy":
                expected_reqs[name] = req

    # Every core dependency plus required Colab runtime extras must be present in requirements-remote.lock.
    required_colab_extras = {
        "scikit-learn", "dcor", "threadpoolctl", "joblib", "lightgbm",
        "matplotlib", "seaborn", "numba", "vectorbt", "plotly",
        "alphalens-reloaded", "filelock",
    }
    required_lock_names = set(core_reqs) | required_colab_extras
    for req_name in sorted(required_lock_names):
        assert req_name in lock_reqs, f"Required dependency missing from requirements-remote.lock: {req_name}"

    def _bounds(req: Requirement) -> tuple[Version | None, Version | None, Version | None]:
        eq = lo = hi = None
        for sp in req.specifier:
            v = Version(sp.version)
            if sp.operator == "==":
                eq = v
            elif sp.operator == ">=":
                lo = v if lo is None or v > lo else lo
            elif sp.operator == "<":
                hi = v if hi is None or v < hi else hi
        return eq, lo, hi

    for name, lock_req in lock_reqs.items():
        if name not in expected_reqs:
            continue
        p_req = expected_reqs[name]
        p_eq, p_lo, p_hi = _bounds(p_req)
        l_eq, l_lo, l_hi = _bounds(lock_req)
        if p_eq is not None:
            assert l_eq == p_eq, f"{name}: lock {lock_req} != exact pin {p_req}"
        elif l_eq is not None:
            assert p_req.specifier.contains(l_eq), f"{name}: exact lock {lock_req} violates {p_req}"
        else:
            if p_lo is not None:
                assert l_lo is not None and l_lo >= p_lo, (
                    f"{name}: lock {lock_req} weaker lower bound than {p_req}"
                )
            if p_hi is not None:
                assert l_hi is not None and l_hi <= p_hi, (
                    f"{name}: lock {lock_req} missing/weaker upper bound than {p_req}"
                )
            else:
                assert l_hi is None, (
                    f"{name}: lock {lock_req} adds unexpected upper cap absent from {p_req}"
                )

    assert "requirements.txt" not in remote_manifest.DEFAULT_ALLOWED_ROOT_FILES
    assert "requirements.txt" not in remote_pack.DEFAULT_RUNTIME_INCLUDE_PATHS

    nb_text = (root / "tools/remote/colab_worker.ipynb").read_text(encoding="utf-8")
    nb = json.loads(nb_text)
    assert nb["cells"][0]["source"].startswith("# AlphaKiln Remote Colab Worker")
    assert "ALPHAKILN_REMOTE_DIR" in nb_text
    assert "Quantation" not in nb_text and "QUANT_REMOTE_DIR" not in nb_text


def test_nere3265_colab_worker_honors_max_jobs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """NERE-3265 R1 P1-2: Colab worker loop honors QUANT_MAX_JOBS=1 and stops after one job."""
    import os
    from types import SimpleNamespace
    from tools.remote import worker

    nb = Path(__file__).resolve().parents[1] / "tools/remote/colab_worker.ipynb"
    cells = json.loads(nb.read_text(encoding="utf-8"))["cells"]
    source = next(c["source"] for c in cells if c["id"] == "cell-3-worker-loop")
    claims = iter([SimpleNamespace(job_id="first")])
    monkeypatch.setenv("QUANT_MAX_JOBS", "1")
    monkeypatch.delenv("ALPHAKILN_MAX_JOBS", raising=False)
    monkeypatch.setattr(worker, "claim_pending_job_with_handle", lambda *a, **k: next(claims))
    monkeypatch.setattr(worker, "run_claimed_job", lambda *a, **k: {
        "job_id": "first", "result_dir": "synthetic-result",
    })
    scope = dict(
        os=os, REMOTE_DIR=tmp_path, LOCAL_WORK_ROOT=tmp_path,
        WORKER_ID="test", LEASE_TTL_SEC=1, POLL_INTERVAL_SEC=0,
    )
    exec(source, scope)
    assert scope["processed"] == 1


@pytest.mark.parametrize("old, new", [
    ("pydantic>=2,<3", "pydantic==1.10.0"),
    ("scikit-learn>=1.7", ""),
    ("scikit-learn>=1.7", "scikit-learn>=1.7,<1.9"),
])
def test_nere3265_remote_lock_rejects_drift(
    monkeypatch: pytest.MonkeyPatch, old: str, new: str
) -> None:
    """NERE-3265 R1 P1-3: lock sync test rejects out-of-range exact pin, missing required extra, and stale upper cap."""
    read_text = Path.read_text

    def read_lock(path: Path, *args, **kwargs) -> str:
        content = read_text(path, *args, **kwargs)
        if path.name == "requirements-remote.lock":
            assert old in content
            return content.replace(old, new, 1)
        return content

    monkeypatch.setattr(Path, "read_text", read_lock)
    with pytest.raises(AssertionError):
        test_nere3265_remote_lock_and_colab_worker_align_with_pyproject()


@pytest.mark.parametrize("code, expected", [
    (0, 0), (1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (99, 1), (True, 1), (None, 1),
])
def test_nere3278_demo_cli_preserves_exit_codes_0_through_5(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], code: object, expected: int,
) -> None:
    """NERE-3278: demo_cli.main preserves exit codes 0/1/2/3/4/5 without folding 3 or 5 to 1."""
    from tools import demo_cli

    if code == 0:
        fake_res = {"ok": True, "exit_code": 0, "dry_run": True}
    else:
        fake_res = {"ok": False, "exit_code": code, "error": {"code": "err", "message": "boom"}}
    monkeypatch.setattr(demo_cli, "_dispatch", lambda _argv: ("daily-demo", dict(fake_res)))
    rc = demo_cli.main(["daily-demo", "--dry-run"])
    payload = json.loads(capsys.readouterr().out)
    assert rc == expected
    assert payload["exit_code"] == expected


def test_nere3278_dashboard_default_port_is_8765_and_wheel_scripts_and_env_vars_clean(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """NERE-3278: unified port 8765, clean wheel entry points, and ALPHAKILN_* env vars only."""
    import duckdb
    import tomllib
    from tools import demo_cli
    from tools.agent_harness import runner as harness_runner
    from tools.dashboard import cli as dashboard_cli
    from utils import local_outputs, output_paths, protected_paths

    # 1. Dashboard default port is 8765 across both demo_cli and tools.dashboard.cli.
    assert dashboard_cli.DEFAULT_PORT == 8765
    db = tmp_path / "results.duckdb"
    duckdb.connect(str(db)).close()
    monkeypatch.setattr(demo_cli, "find_spec", lambda _name: object())
    assert demo_cli.main(["dashboard", "--dry-run", "--results-db", str(db)]) == 0
    plan = json.loads(capsys.readouterr().out)["plan"]
    assert plan["port"] == 8765
    assert ["--port", "8765"] == plan["command"][plan["command"].index("--port"):plan["command"].index("--port") + 2]

    # 2. pyproject.toml exposes ONLY alphakiln and alphakiln-mcp console scripts.
    pyproject = tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8"))
    assert set(pyproject["project"]["scripts"]) == {"alphakiln", "alphakiln-mcp"}

    # 3. ALPHAKILN_OUTPUTS_DIR and ALPHAKILN_ROOT govern output resolution; legacy vars are ignored.
    legacy_out = tmp_path / "legacy_outputs"
    legacy_root = tmp_path / "legacy_root"
    new_out = tmp_path / "new_outputs"
    new_root = tmp_path / "new_root"
    monkeypatch.delenv("QUANT_EXECUTION_DIR", raising=False)
    monkeypatch.delenv("ALPHAKILN_OUTPUTS_DIR", raising=False)
    monkeypatch.delenv("ALPHAKILN_ROOT", raising=False)
    monkeypatch.setenv("QUANTATION_OUTPUTS_DIR", str(legacy_out))
    monkeypatch.setenv("FACTORPILOT_ROOT", str(legacy_root))
    assert local_outputs.output_root() != legacy_root.resolve()
    assert protected_paths.raw_output_root(None, default_root=tmp_path / "def") == tmp_path / "def"
    assert harness_runner._resolve_args_output_root("") != legacy_out.resolve() / "agent_harness"
    assert not output_paths.execution_directory().is_relative_to(legacy_out.resolve())

    monkeypatch.setenv("ALPHAKILN_OUTPUTS_DIR", str(new_out))
    monkeypatch.setenv("ALPHAKILN_ROOT", str(new_root))
    assert local_outputs.output_root() == new_root.resolve()
    assert protected_paths.raw_output_root(None, default_root=tmp_path / "def") == new_out / "agent_harness"
    assert harness_runner._resolve_args_output_root("") == new_out.resolve() / "agent_harness"
    assert output_paths.execution_directory().is_relative_to(new_out.resolve() / "agent_harness")


@pytest.mark.parametrize("calibrated_usable", [False, True])
def test_nere3289_cross_section_horizons_holm_preserves_family_with_terminal_none(
    monkeypatch: pytest.MonkeyPatch, calibrated_usable: bool,
) -> None:
    """NERE-3289 C1 (#3): terminal-uninferable None horizon participates as conservative 1.0 in Holm."""
    from backtest_and_analysis import evaluation as eval_pkg
    from backtest_and_analysis.evaluation.calibration import adjust_pvalues
    from backtest_and_analysis.evaluation.types import IntervalUsability
    from tools.demo_cli import _cross_section_horizons
    from utils.trading_calendar import TradingCalendar

    dates = pd.bdate_range("2024-01-02", periods=30)
    cal = TradingCalendar(dates, dates.min(), dates.max())
    # 1D has 30 valid observations (finite p-value); 20D has only 5 non-NaN obs (< min_lag=19 -> None p-value).
    ic = pd.DataFrame({
        "1D": np.tile([0.18, 0.32, 0.25, 0.14, 0.29], 6),
        "20D": [0.1, 0.2, 0.15, 0.05, 0.12] + [np.nan] * 25,
    }, index=dates)

    if calibrated_usable:
        orig_eval = eval_pkg.evaluate_interval_usability

        def _force_usable(hac, *, point_estimate, horizon, ic_method="spearman"):
            res = orig_eval(hac, point_estimate=point_estimate, horizon=horizon, ic_method=ic_method)
            if horizon == 1:
                return IntervalUsability(
                    reason=None,
                    calibration_status="calibrated_pass",
                    calibration_evidence=res.calibration_evidence,
                    descriptive_stats_usable=True,
                    significance_interpretation_usable=True,
                )
            return res

        monkeypatch.setattr(eval_pkg, "evaluate_interval_usability", _force_usable)

    rows = _cross_section_horizons(ic, [1, 20], cal)
    assert [r["period"] for r in rows] == ["1D", "20D"]
    p1 = rows[0]["adaptive_hac"]["p_value"]
    assert p1 is not None and np.isfinite(p1)
    assert rows[1]["adaptive_hac"]["p_value"] is None

    expected_adj_1d = float(adjust_pvalues([p1, 1.0], method="holm")[0])
    assert rows[0]["holm"]["adjusted_p_value"] == pytest.approx(expected_adj_1d)
    if calibrated_usable:
        assert rows[0]["holm"]["inference_adjusted_p_value"] == pytest.approx(expected_adj_1d)
        assert rows[0]["holm"]["significant"] is (expected_adj_1d <= 0.05)
    else:
        assert rows[0]["holm"]["inference_adjusted_p_value"] is None
        assert rows[0]["holm"]["significant"] is False

    assert rows[1]["holm"]["adjusted_p_value"] is None
    assert rows[1]["holm"]["inference_adjusted_p_value"] is None
    assert rows[1]["holm"]["significant"] is False


def test_nere3289_cross_section_horizons_holm_all_none_stays_none() -> None:
    """NERE-3289 C1 (#3): when every horizon is uninferable, Holm outputs stay None/False."""
    from tools.demo_cli import _cross_section_horizons
    from utils.trading_calendar import TradingCalendar

    dates = pd.bdate_range("2024-01-02", periods=10)
    cal = TradingCalendar(dates, dates.min(), dates.max())
    ic = pd.DataFrame({
        "20D": [0.1, 0.2] + [np.nan] * 8,
        "30D": [np.nan] * 10,
    }, index=dates)
    rows = _cross_section_horizons(ic, [20, 30], cal)
    assert [r["period"] for r in rows] == ["20D", "30D"]
    for row in rows:
        assert row["adaptive_hac"]["p_value"] is None
        assert row["holm"] == {
            "method": "holm",
            "adjusted_p_value": None,
            "inference_adjusted_p_value": None,
            "significant": False,
        }


@pytest.mark.parametrize("command", ["single-factor-analysis", "time-series-analysis"])
@pytest.mark.parametrize("wait", ["-5", "nan", "inf", "-inf"])
def test_local_wait_sec_cli(command, wait, capsys):
    assert main([command, "--executor", "local", "--config", "unused.json", f"--wait-sec={wait}", "--dry-run"]) == 2
    error = json.loads(capsys.readouterr().out)["error"]
    assert error["code"] == "invalid_input"
    assert "--wait-sec" in error["message"]


@pytest.mark.parametrize("extra_ic", [0.99, -0.75])
def test_daily_summary_uses_declared_sessions(tmp_path, monkeypatch, extra_ic):
    from backtest_and_analysis.alphalens_runner import AlphalensRunner
    from tools.demo_cli import _cross_section_horizons
    from utils.trading_calendar import TradingCalendar

    prices = make_prices(sessions=25)
    dates = pd.DatetimeIndex(prices.date.unique())
    calendar = TradingCalendar(dates, dates[0], dates[-1])
    ic = pd.DataFrame({"1D": 0.10}, index=dates)
    ic.loc[pd.Timestamp("2020-01-04")] = extra_ic  # Saturday.
    monkeypatch.setattr(AlphalensRunner, "run", lambda self, values, pricing: {"ic": ic.sort_index()})
    prices.loc[prices.date != dates[10]].to_csv(tmp_path / "prices.csv", index=False)
    root = Path(__file__).resolve().parents[1]
    config = tmp_path / "config.json"
    config.write_text(json.dumps({
        "input_csv": "prices.csv", "output_dir": "result", "periods": [1],
        "calendar_file": str(root / "config/demo_calendar.json"),
        "factor_file": str(root / "examples/momentum.py"), "factor_class": "DemoMomentum",
    }))
    result = analyze(config)
    assert result["ic_observations"] == {"1D": 25}
    assert result["ic_mean"]["1D"] == pytest.approx(0.10)
    for row in [result["horizons"][0], _cross_section_horizons(ic, [1], calendar)[0]]:
        assert row["valid_cross_sections"] == 25
        assert row["mean_spearman_ic"] == pytest.approx(0.10)
    values = pd.read_csv(tmp_path / "result/factor_values.csv", index_col=0, parse_dates=True)
    assert values.loc[dates[[10, 15]]].isna().all().all()
    close = prices.pivot(index="date", columns="stock_code", values="close")
    np.testing.assert_allclose(values.loc[dates[11]], close.iloc[11] / close.iloc[6] - 1, atol=1e-12, rtol=0)


@pytest.mark.parametrize("only_closed,expected", [(True, None), (False, 0.25)])
def test_horizon_mean_uses_hac_valid_observations(only_closed, expected):
    from tools.demo_cli import _cross_section_horizons
    from utils.trading_calendar import TradingCalendar

    dates = pd.date_range("2024-01-04", periods=3)
    calendar = TradingCalendar(dates[:2], dates[0], dates[-1])
    ic = pd.DataFrame({"1D": [0.25, np.inf, 0.99]}, index=dates)
    row, = _cross_section_horizons(ic.iloc[-1:] if only_closed else ic, [1], calendar)
    assert row["valid_cross_sections"] == (0 if only_closed else 1)
    assert row["mean_spearman_ic"] == expected
