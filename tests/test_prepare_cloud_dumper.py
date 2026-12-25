"""Check the requested date range in the prepared dumper without running it."""

import ast
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]


def _module_env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONPATH"] = str(REPO_ROOT)
    return env


def prepare(
    directory: Path, source: str, target_date: str = "2023-01-03"
) -> tuple[subprocess.CompletedProcess[str], Path]:
    config = directory / "config"
    (config / "factors").mkdir(parents=True)
    (config / "factors" / "requirements.yaml").write_text(
        'version: "1.0"\nfactors:\n  DemoMomentum:\n    requirements:\n      daily:\n        min_days: 5\n        slack_ratio: 0.1\n',
        encoding="utf-8",
    )
    (config / "small_mkt_config.json").write_text("{}")
    source_path = directory / "source.py"
    source_path.write_text(source)
    output = directory / "prepared.py"
    command = [
        sys.executable,
        "-m",
        "tools.alignment.prepare_cloud_dumper",
        "--factor", "DemoMomentum",
        "--source", str(source_path),
        "--output", str(output),
    ]
    if target_date:
        command.extend(["--target-date", target_date])
    process = subprocess.run(
        command, cwd=directory, env=_module_env(), capture_output=True, text=True, timeout=30
    )
    return process, output


@pytest.mark.parametrize("quote", ["'", '"'], ids=["single", "double"])
@pytest.mark.parametrize("in_main", [False, True], ids=["module", "main"])
def test_prepare_dumper_sets_both_dates(tmp_path: Path, quote: str, in_main: bool) -> None:
    dates = (
        f"start_date = {quote}2022-01-01{quote}  # start comment\n"
        f"end_date = {quote}2023-12-31{quote}\n"
    )
    source = "REQ = {}\nTARGET_FACTORS = []\n"
    source += "def main():\n" + textwrap.indent(dates, "    ") if in_main else dates
    result, output = prepare(tmp_path, source)

    assert result.returncode == 0, result.stderr
    tree = ast.parse(output.read_text())
    assert {
        node.targets[0].id: ast.literal_eval(node.value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id in {"start_date", "end_date"}
    } == {"start_date": "2023-01-03", "end_date": "2023-01-03"}
    assert "# start comment" in output.read_text()


def test_prepare_dumper_keeps_default_window_and_surrounding_code(tmp_path: Path) -> None:
    source = '标记 = 1; start_date = "2022-02-02"; end_date = "2023-02-03"  # dates\n'
    result, output = prepare(tmp_path, source, target_date="")

    assert result.returncode == 0, result.stderr
    assert output.read_text() == (
        "标记 = 1; start_date = '2022-01-01'; end_date = '2023-12-31'  # dates\n"
    )


@pytest.mark.parametrize(
    "source",
    [
        'start_date = "2022-01-01"\n# end_date = "2023-12-31"\n',
        'start_date = "2022-01-01"\nend_date = "2023-12-31"\nend_date = "2023-01-04"\n',
        'start_date = "2022-01-01"\nend_date = choose_end()\n',
        'start_date = "2022-01-01"\ndef other():\n    end_date = "2023-12-31"\n',
    ],
    ids=["missing", "duplicate", "dynamic", "different-scopes"],
)
def test_prepare_dumper_rejects_unconfirmed_dates(tmp_path: Path, source: str) -> None:
    result, output = prepare(tmp_path, source)

    assert result.returncode != 0
    assert "alignment_dumper_date_assignments_required" in result.stderr
    assert not output.exists()


def test_legacy_prepare_cloud_dumper_reexports_probe_helpers() -> None:
    from tools.alignment import prepare_cloud_dumper as legacy_probe
    from targets.jq_cloud._build import probe as build_probe

    assert legacy_probe.render_bundle_probe is build_probe.render_bundle_probe
    assert legacy_probe._replace_dates is build_probe._replace_dates


@pytest.mark.parametrize("mode", ["factor_file", "explicit_requirements", "missing_all"])
def test_prepare_dumper_supports_factor_file_and_explicit_requirements_without_global_yaml(
    tmp_path: Path, mode: str
) -> None:
    """Spec-First #3/#6: prepare_cloud_dumper works via --factor-file or --requirements without global requirements.yaml."""
    source_path = tmp_path / "source.py"
    source_path.write_text(
        'REQ = {}\nTARGET_FACTORS = []\nstart_date = "2022-01-01"\nend_date = "2023-12-31"\n',
        encoding="utf-8",
    )
    factor_path = tmp_path / "synth_factor.py"
    factor_path.write_text(
        'from utils.factor_base import FactorBase\n'
        'class SynthLocalFactor(FactorBase):\n'
        '    FACTOR_CONTRACT = {"lookback_sessions": 6, "required_fields": ("close", "factor")}\n'
        '    def calculate_factor(self, data):\n'
        '        return data.pivot(index="date", columns="code", values="close")\n',
        encoding="utf-8",
    )
    output = tmp_path / f"out_{mode}.py"
    cmd = [
        sys.executable, "-m", "tools.alignment.prepare_cloud_dumper",
        "--factor", "SynthLocalFactor",
        "--source", str(source_path),
        "--output", str(output),
    ]
    if mode in ("factor_file", "explicit_requirements"):
        cmd.extend(["--factor-file", str(factor_path)])
    if mode == "explicit_requirements":
        custom_req = tmp_path / "custom_req.yaml"
        custom_req.write_text(
            'version: "1.0"\nfactors:\n  SynthLocalFactor:\n    requirements:\n      daily:\n        min_days: 19\n        slack_ratio: 0.0\n',
            encoding="utf-8",
        )
        cmd.extend(["--requirements", str(custom_req)])

    proc = subprocess.run(cmd, cwd=tmp_path, env=_module_env(), capture_output=True, text=True, timeout=30)
    if mode == "missing_all":
        assert proc.returncode != 0
        assert "--requirements" in proc.stderr and "--factor-file" in proc.stderr
        assert not output.exists()
    else:
        assert proc.returncode == 0, proc.stderr
        expected_days = 19 if mode == "explicit_requirements" else 6
        assert f"'min_days': {expected_days}" in output.read_text(encoding="utf-8")
