from __future__ import annotations

import json
from pathlib import Path

import pytest

from tools.alignment import alignment_cycle as CYCLE
from tools.alignment import virtual_cloud_check as MODULE


def _write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def test_cycle_resolves_conda_env_python_without_active_venv_path(monkeypatch) -> None:
    class Result:
        stdout = json.dumps({"envs": ["/opt/conda/envs/qlib_m3"]})

    monkeypatch.setattr(CYCLE.subprocess, "run", lambda *_args, **_kwargs: Result())

    assert CYCLE._conda_env_python("qlib_m3") == Path(
        "/opt/conda/envs/qlib_m3/bin/python"
    )


def test_virtual_cloud_check_accepts_a_self_contained_py36_bundle(
    tmp_path: Path,
) -> None:
    factor = _write(tmp_path / "factor.py", "class DemoFactor(object):\n    pass\n")
    bundle = _write(tmp_path / "bundle.py", "class DemoFactor(object):\n    pass\n")
    requirements = _write(
        tmp_path / "requirements.json",
        json.dumps(
            {"factors": {"DemoFactor": {"requirements": {"daily": {"min_days": 5}}}}}
        ),
    )

    result = MODULE.run_check(
        factor=factor,
        factor_class="DemoFactor",
        bundle=bundle,
        requirements=requirements,
    )

    assert result["status"] == "PASS"


@pytest.mark.parametrize(
    "source",
    [
        "def f(a: X | None = None):\n    return a\n",
        "async def f() -> list[X | None]:\n    return []\n",
        "value: X | None = None\n",
    ],
    ids=["parameter", "nested-return", "variable"],
)
def test_export_compatibility_rejects_residual_pep604_annotation(source):
    failures = [
        check["reason"]
        for check in MODULE.inspect_candidate_source(source, "candidate.py")
        if not check["passed"]
    ]

    assert len(failures) == 1
    assert "candidate.py" in failures[0]
    assert "PEP 604" in failures[0]
    assert "line 1" in failures[0]


def test_virtual_cloud_check_blocks_declared_unavailable_event_loader(
    tmp_path: Path,
) -> None:
    factor = _write(
        tmp_path / "factor.py",
        'META = {"cloud_limitation": "requires injected event_loader because event data is local data"}\nclass DemoFactor(object):\n    pass\n',
    )
    bundle = _write(tmp_path / "bundle.py", "class DemoFactor(object):\n    pass\n")
    requirements = _write(
        tmp_path / "requirements.json",
        json.dumps(
            {"factors": {"DemoFactor": {"requirements": {"daily": {"min_days": 5}}}}}
        ),
    )

    result = MODULE.run_check(
        factor=factor,
        factor_class="DemoFactor",
        bundle=bundle,
        requirements=requirements,
    )

    assert result["status"] == "FAIL"
    assert result["error_code"] == "cloud_event_loader_required"


def test_virtual_cloud_check_blocks_legacy_pandas_and_invalid_jq_history_fields(
    tmp_path: Path,
) -> None:
    factor = _write(tmp_path / "factor.py", "class DemoFactor(object):\n    pass\n")
    bundle = _write(
        tmp_path / "bundle.py",
        """import pandas as pd
class DemoFactor(object):
    def calculate_factor(self, data):
        columns = ['left', 'right']
        data[columns] = data.groupby('code')[columns].ffill()
        return pd.MultiIndex.from_frame(data[['date', 'code']])
""",
    )
    requirements = _write(
        tmp_path / "requirements.json",
        json.dumps(
            {
                "factors": {
                    "DemoFactor": {
                        "requirements": {
                            "5m": {
                                "min_bars": 6000,
                                "fields": ["close", "low_limit", "factor"],
                            }
                        }
                    }
                }
            }
        ),
    )

    result = MODULE.run_check(
        factor=factor,
        factor_class="DemoFactor",
        bundle=bundle,
        requirements=requirements,
    )
    checks = {item["name"]: item for item in result["checks"]}

    assert result["status"] == "FAIL"
    assert checks["legacy_pandas_api"]["passed"] is False
    assert checks["jq_api_contract"]["passed"] is False
    assert result["warnings"] == ["cloud_runtime_budget_risk:5m:bars=6000"]
    report = _write(tmp_path / "virtual_cloud.json", json.dumps(result))
    stage = {"name": "virtual_cloud", "ok": False, "returncode": 2}
    CYCLE._attach_virtual_warnings(stage, report)
    assert stage["issues"][0]["message"] == "cloud_runtime_budget_risk:5m:bars=6000"


def test_cycle_ignores_static_warn_and_global_requirement_drift(tmp_path: Path) -> None:
    report = _write(
        tmp_path / "static.json",
        json.dumps(
            {
                "issues": [
                    {"check_id": "CHECK-7", "status": "WARN"},
                    {"check_id": "CHECK-11", "status": "ISSUE"},
                ]
            }
        ),
    )
    stage = {"name": "static_review", "ok": False, "returncode": 1}

    CYCLE._classify_static_review(stage, report)

    assert stage["ok"] is True
    assert len(stage["ignored_global_issues"]) == 1


def test_cycle_requires_strict_spearman_and_overlap_for_cloud_comparison(
    tmp_path: Path,
) -> None:
    report_dir = tmp_path / "comparison"
    report_dir.mkdir()
    _write(
        report_dir / "alignment_results.json",
        json.dumps(
            [
                {
                    "cloud_rows": 100,
                    "local_rows": 100,
                    "merged_rows": 95,
                    "cloud_rows_in_local_range": 100,
                    "stock_pool_overlap": 0.95,
                    "summary": {
                        "avg_spearman": 0.99,
                        "min_spearman": 0.96,
                        "max_max_abs_diff": 0.0,
                    },
                }
            ]
        ),
    )
    stage = {"name": "compare", "ok": True, "returncode": 0}

    CYCLE._apply_comparison_verdict(stage, report_dir)

    assert stage["ok"] is False
    assert stage["reason"] == "alignment_metrics_below_threshold"




def test_legacy_virtual_cloud_check_reexports_build_module_objects() -> None:
    from targets.jq_cloud._build import virtual_cloud_check as BUILD_MODULE

    for symbol in (
        "inspect_candidate_source",
        "inspect_bundle_candidate",
        "execute_bundle_candidate",
        "run_check",
        "_event_loader_check",
    ):
        assert getattr(MODULE, symbol) is getattr(BUILD_MODULE, symbol)


def test_virtual_cloud_check_resolves_yaml_extends_and_rejects_empty_factors(tmp_path: Path) -> None:
    factor = _write(tmp_path / "factor.py", "class DemoFactor(object):\n    pass\n")
    bundle = _write(tmp_path / "bundle.py", "class DemoFactor(object):\n    pass\n")
    _write(
        tmp_path / "base.yaml",
        'version: "1.0"\nfactors:\n  DemoFactor:\n    requirements:\n      daily:\n        min_days: 5\n        slack_ratio: 0.1\n',
    )
    req = _write(tmp_path / "requirements.yaml", "extends: base.yaml\n")
    assert MODULE.run_check(factor=factor, factor_class="DemoFactor", bundle=bundle, requirements=req)["status"] == "PASS"
    req.write_text('version: "1.0"\nfactors: {}\n', encoding="utf-8")
    failed = MODULE.run_check(factor=factor, factor_class="DemoFactor", bundle=bundle, requirements=req)
    assert failed["status"] == "FAIL" and failed["error_code"] == "cloud_requirement_missing:DemoFactor"


def test_nested_requirements_virtual_cloud_parity(tmp_path: Path) -> None:
    from targets.jq_cloud._build.compiler_pipeline import load_factor_requirements

    cfg = tmp_path / "config/factors"
    req = cfg / "custom/requirements.yaml"
    req.parent.mkdir(parents=True)
    (cfg / "base.yaml").write_text(
        'version: "1.0"\nfactors: {X: {requirements: {daily: {min_days: 12, slack_ratio: 0.1}}}}\n',
        encoding="utf-8",
    )
    req.write_text("extends: ../base.yaml\n", encoding="utf-8")
    factor = _write(tmp_path / "X.py", "class X(object):\n    pass\n")
    assert load_factor_requirements(tmp_path, req)["X"]["requirements"]["daily"]["min_days"] == 12
    assert MODULE.run_check(factor=factor, factor_class="X", bundle=factor, requirements=req)["status"] == "PASS"


def test_custom_requirements_have_same_inheritance_root(tmp_path: Path) -> None:
    from targets.jq_cloud._build.compiler_pipeline import load_factor_requirements
    from utils.config import ConfigError

    cfg = tmp_path / "config"
    requirements = cfg / "custom/requirements.yaml"
    requirements.parent.mkdir(parents=True)
    (cfg / "base.yaml").write_text(
        'version: "1.0"\nfactors: {X: {requirements: {daily: '
        '{min_days: 5, slack_ratio: 0.1}}}}\n',
        encoding="utf-8",
    )
    requirements.write_text("extends: base.yaml\n", encoding="utf-8")
    factor = _write(tmp_path / "X.py", "class X(object):\n    pass\n")
    compiled = load_factor_requirements(tmp_path, requirements)
    assert compiled["X"]["requirements"]["daily"]["min_days"] == 5
    assert MODULE.run_check(factor=factor, factor_class="X", bundle=factor, requirements=requirements)["status"] == "PASS"
    (tmp_path / "outside.yaml").write_text(
        'version: "1.0"\nfactors: {X: {requirements: {daily: {min_days: 9, slack_ratio: 0.1}}}}\n',
        encoding="utf-8",
    )
    requirements.write_text("extends: ../../outside.yaml\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="config_root"):
        load_factor_requirements(tmp_path, requirements)
    assert MODULE.run_check(factor=factor, factor_class="X", bundle=factor, requirements=requirements)["status"] == "FAIL"


@pytest.mark.parametrize(
    ("case_id", "factor_src", "expected_status", "expected_error_prefix"),
    [
        (
            "contract_daily_pass",
            'from utils.factor_base import FactorBase\n'
            'class SynthFactor(FactorBase):\n'
            '    FACTOR_CONTRACT = {"lookback_sessions": 5, "required_fields": ("close", "factor")}\n'
            '    def calculate_factor(self, data):\n'
            '        return data.pivot(index="date", columns="code", values="close")\n',
            "PASS",
            "",
        ),
        (
            "contract_5m_pass",
            'from utils.factor_base import FactorBase\n'
            'class SynthFactor(FactorBase):\n'
            '    DATA_FREQUENCY = "5m"\n'
            '    FACTOR_CONTRACT = {"lookback_sessions": 5, "required_fields": ("close", "factor")}\n'
            '    def calculate_factor(self, data):\n'
            '        return data.pivot(index="date", columns="code", values="close")\n',
            "PASS",
            "",
        ),
        (
            "missing_contract_fail",
            'from utils.factor_base import FactorBase\n'
            'class SynthFactor(FactorBase):\n'
            '    def calculate_factor(self, data):\n'
            '        return data.pivot(index="date", columns="code", values="close")\n',
            "FAIL",
            "cloud_requirement_missing:SynthFactor",
        ),
        (
            "zero_lookback_fail",
            'from utils.factor_base import FactorBase\n'
            'class SynthFactor(FactorBase):\n'
            '    FACTOR_CONTRACT = {"lookback_sessions": 0}\n'
            '    def calculate_factor(self, data):\n'
            '        return data.pivot(index="date", columns="code", values="close")\n',
            "FAIL",
            "cloud_requirement_invalid:SynthFactor",
        ),
        (
            "conflict_pit_window_fail",
            'from utils.factor_base import FactorBase\n'
            'class SynthFactor(FactorBase):\n'
            '    FACTOR_CONTRACT = {"lookback_sessions": 5}\n'
            '    pit_window = 10\n'
            '    def calculate_factor(self, data):\n'
            '        return data.pivot(index="date", columns="code", values="close")\n',
            "FAIL",
            "cloud_requirement_invalid:SynthFactor",
        ),
        (
            "forbidden_history_field_avg",
            'from utils.factor_base import FactorBase\n'
            'class SynthFactor(FactorBase):\n'
            '    FACTOR_CONTRACT = {"lookback_sessions": 5, "required_fields": ("close", "avg")}\n'
            '    def calculate_factor(self, data):\n'
            '        return data.pivot(index="date", columns="code", values="close")\n',
            "FAIL",
            "jq_get_price_history_fields_unsupported:daily:avg",
        ),
        (
            "forbidden_history_field_pre_close",
            'from utils.factor_base import FactorBase\n'
            'class SynthFactor(FactorBase):\n'
            '    FACTOR_CONTRACT = {"lookback_sessions": 5, "required_fields": ("close", "pre_close")}\n'
            '    def calculate_factor(self, data):\n'
            '        return data.pivot(index="date", columns="code", values="close")\n',
            "FAIL",
            "jq_get_price_history_fields_unsupported:daily:pre_close",
        ),
    ],
)
def test_virtual_cloud_check_without_requirements_uses_source_contract(
    tmp_path: Path, case_id: str, factor_src: str, expected_status: str, expected_error_prefix: str
) -> None:
    """Spec-First #3/#4 (I5): virtual_cloud_check derives requirements from factor AST when requirements=None."""
    factor = _write(tmp_path / f"{case_id}.py", factor_src)
    bundle = _write(tmp_path / f"{case_id}_bundle.py", "class SynthFactor(object):\n    pass\n")
    result = MODULE.run_check(factor=factor, factor_class="SynthFactor", bundle=bundle, requirements=None)
    assert result["status"] == expected_status
    if expected_error_prefix:
        assert result["error_code"].startswith(expected_error_prefix)


@pytest.mark.parametrize(
    ("case_id", "factor_src", "expected_freq", "expected_window_key", "expected_window"),
    [
        (
            "cycle_daily_contract",
            'from utils.contracts.factor_contract import FactorContract\n'
            'from utils.factor_base import FactorBase\n'
            'class SynthLocalFactor(FactorBase):\n'
            '    FACTOR_CONTRACT = FactorContract(lookback_sessions=5, required_fields=("close", "factor"))\n'
            '    def _get_raw_data_for_factor(self):\n'
            '        return self._fetch_raw_data(fields=["close", "factor"], table_name="price_data_daily")\n'
            '    def calculate_factor(self, data):\n'
            '        return data.pivot(index="date", columns="code", values="close").pct_change(fill_method=None)\n',
            "daily",
            "min_days",
            5,
        ),
        (
            "cycle_5m_contract",
            'from utils.factor_base import FactorBase\n'
            'class SynthLocalFactor(FactorBase):\n'
            '    DATA_FREQUENCY = "5m"\n'
            '    FACTOR_CONTRACT = {"lookback_sessions": 5, "required_fields": ("close", "factor")}\n'
            '    def _get_raw_data_for_factor(self):\n'
            '        return self._fetch_raw_data(fields=["close", "factor"], table_name="price_data_5m")\n'
            '    def calculate_factor(self, data):\n'
            '        return data.pivot(index="date", columns="code", values="close").pct_change(fill_method=None)\n',
            "5m",
            "min_bars",
            240,
        ),
    ],
)
def test_alignment_cycle_preflight_passes_without_global_requirements_yaml(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case_id: str, factor_src: str, expected_freq: str, expected_window_key: str, expected_window: int
) -> None:
    """Spec-First #3/#5 (I5): alignment_cycle preflight runs end-to-end with zero config/factors/requirements.yaml dependency."""
    import ast as _ast
    import sys as _sys
    from tools.alignment import static_code_review as STATIC_REVIEW
    from targets.jq_cloud._build.compiler_pipeline import build_jq_strategy_main

    real_repo = Path(__file__).resolve().parents[1]
    fake_repo = tmp_path / f"repo_{case_id}"
    (fake_repo / "config" / "targets" / "jq_cloud").mkdir(parents=True)
    (fake_repo / "config" / "targets" / "jq_cloud" / "api_mapping.yaml").write_text(
        (real_repo / "config" / "targets" / "jq_cloud" / "api_mapping.yaml").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    # Poison global requirements.yaml so any accidental read fails immediately.
    (fake_repo / "config" / "factors").mkdir(parents=True)
    (fake_repo / "config" / "factors" / "requirements.yaml").write_text(":::poison:::\n", encoding="utf-8")
    monkeypatch.setattr(CYCLE, "REPO_ROOT", fake_repo)

    seen_commands: dict[str, list[str]] = {}

    def run_in_process(name, command, output_dir, finalize=None):
        seen_commands[name] = list(command)
        log_path = output_dir / f"{name}.log"
        log_path.write_text("$ " + " ".join(command) + "\n", encoding="utf-8")
        argv = command[3:] if len(command) >= 3 and command[1] == "-m" else command[2:]
        if name == "static_review":
            monkeypatch.setattr(_sys, "argv", ["static_code_review.py", *argv])
            try:
                STATIC_REVIEW.main()
                rc = 0
            except SystemExit as exc:
                rc = int(exc.code or 0)
        elif name == "build_strategy":
            rc = build_jq_strategy_main(argv)
        elif name == "virtual_cloud":
            for mod_name in ("factor_base", "utils.factor_base", "jq_adapter", "utils.jq_adapter"):
                monkeypatch.setitem(_sys.modules, mod_name, _sys.modules.get(mod_name))
            monkeypatch.setattr(_sys, "argv", ["virtual_cloud_check.py", *argv])
            rc = MODULE.main()
        else:
            raise AssertionError(f"Unexpected stage {name}")
        stage = {"name": name, "ok": rc == 0, "returncode": rc, "log": str(log_path)}
        if finalize is not None:
            finalize(stage)
        return stage

    monkeypatch.setattr(CYCLE, "_run", run_in_process)

    factor = _write(tmp_path / f"{case_id}.py", factor_src)
    out_dir = tmp_path / f"out_{case_id}"
    result = CYCLE.run_cycle(
        factor=str(factor),
        factor_class="SynthLocalFactor",
        output_dir=out_dir,
    )
    assert result["status"] == "PASS", result
    assert "--requirements" not in seen_commands["build_strategy"]
    assert "--requirements" not in seen_commands["virtual_cloud"]
    manifest = json.loads((out_dir / "alignment_manifest.json").read_text(encoding="utf-8"))
    assert not any(key.endswith("config/factors/requirements.yaml") for key in manifest["sources"])
    assert "config_inputs" not in manifest
    bundle_tree = _ast.parse((out_dir / "jq_strategy.py").read_text(encoding="utf-8"))
    bundle_consts = {
        node.targets[0].id: _ast.literal_eval(node.value)
        for node in bundle_tree.body
        if isinstance(node, _ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], _ast.Name)
        and node.targets[0].id in {"FACTOR_REQUIRED_WINDOWS", "FACTOR_REQUIREMENTS"}
    }
    assert bundle_consts["FACTOR_REQUIRED_WINDOWS"] == {"SynthLocalFactor": {expected_freq: expected_window}}
    bundled_req = bundle_consts["FACTOR_REQUIREMENTS"]["factors"]["SynthLocalFactor"]["requirements"][expected_freq]
    assert bundled_req[expected_window_key] == expected_window


def test_alignment_cycle_falls_back_to_source_when_valid_override_lacks_factor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Gate 1 R1 #4 (I5): valid explicit --requirements lacking target factor falls back to source in both build and virtual_cloud."""
    import sys as _sys
    from tools.alignment import static_code_review as STATIC_REVIEW
    from targets.jq_cloud._build.compiler_pipeline import build_jq_strategy_main

    real_repo = Path(__file__).resolve().parents[1]
    fake_repo = tmp_path / "repo_override"
    (fake_repo / "config" / "targets" / "jq_cloud").mkdir(parents=True)
    (fake_repo / "config" / "targets" / "jq_cloud" / "api_mapping.yaml").write_text(
        (real_repo / "config" / "targets" / "jq_cloud" / "api_mapping.yaml").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    monkeypatch.setattr(CYCLE, "REPO_ROOT", fake_repo)

    def run_in_process(name, command, output_dir, finalize=None):
        log_path = output_dir / f"{name}.log"
        log_path.write_text("$ " + " ".join(command) + "\n", encoding="utf-8")
        argv = command[3:] if len(command) >= 3 and command[1] == "-m" else command[2:]
        if name == "static_review":
            monkeypatch.setattr(_sys, "argv", ["static_code_review.py", *argv])
            try:
                STATIC_REVIEW.main()
                rc = 0
            except SystemExit as exc:
                rc = int(exc.code or 0)
        elif name == "build_strategy":
            rc = build_jq_strategy_main(argv)
        elif name == "virtual_cloud":
            for mod_name in ("factor_base", "utils.factor_base", "jq_adapter", "utils.jq_adapter"):
                monkeypatch.setitem(_sys.modules, mod_name, _sys.modules.get(mod_name))
            monkeypatch.setattr(_sys, "argv", ["virtual_cloud_check.py", *argv])
            rc = MODULE.main()
        else:
            raise AssertionError(f"Unexpected stage {name}")
        stage = {"name": name, "ok": rc == 0, "returncode": rc, "log": str(log_path)}
        if finalize is not None:
            finalize(stage)
        return stage

    monkeypatch.setattr(CYCLE, "_run", run_in_process)

    source = _write(
        tmp_path / "factor.py",
        "from utils.factor_base import FactorBase\nclass SynthFactor(FactorBase):\n"
        "    FACTOR_CONTRACT = {'lookback_sessions': 5, 'required_fields': ('close', 'factor')}\n"
        "    def _get_raw_data_for_factor(self):\n"
        "        return self._fetch_raw_data(['close', 'factor'], table_name='price_data_daily')\n"
        "    def calculate_factor(self, data):\n"
        "        return data.pivot(index='date', columns='code', values='close')\n",
    )
    req = _write(
        tmp_path / "override.yaml",
        'version: "1.0"\nfactors:\n  OtherFactor:\n    requirements:\n'
        '      daily: {min_days: 22, slack_ratio: 0.0, fields: [close]}\n',
    )
    out_dir = tmp_path / "run"
    result = CYCLE.run_cycle(factor=str(source), factor_class="SynthFactor", output_dir=out_dir, requirements=req)
    assert result["status"] == "PASS", result

    # Invalid explicit override must fail closed and NOT fall back to source contract.
    bad_req = _write(tmp_path / "bad.yaml", 'version: "1.0"\nfactors: {}\n')
    assert MODULE.run_check(factor=source, factor_class="SynthFactor", bundle=out_dir / "jq_strategy.py", requirements=bad_req)["status"] == "FAIL"


@pytest.mark.parametrize(
    ("case_id", "factor_src", "expected_error"),
    [
        (
            "annotated_required_fields_avg",
            'from utils.factor_base import FactorBase\n'
            'class SynthFactor(FactorBase):\n'
            '    WARMUP_SESSIONS = 5\n'
            '    REQUIRED_FIELDS: tuple = ("avg", "close")\n'
            '    def calculate_factor(self, data):\n'
            '        return data["close"]\n',
            "jq_get_price_history_fields_unsupported:daily:avg",
        ),
        (
            "annotated_required_fields_module_const_rebound_after",
            'from utils.factor_base import FactorBase\n'
            'FIELDS = ("avg", "close")\n'
            'class SynthFactor(FactorBase):\n'
            '    WARMUP_SESSIONS = 5\n'
            '    REQUIRED_FIELDS: tuple = FIELDS\n'
            'FIELDS = ("close",)\n',
            "jq_get_price_history_fields_unsupported:daily:avg",
        ),
        (
            "price_fields_plus_required_fields_avg",
            'from utils.factor_base import FactorBase\n'
            'class SynthFactor(FactorBase):\n'
            '    WARMUP_SESSIONS = 5\n'
            '    PRICE_FIELDS = ["close"]\n'
            '    REQUIRED_FIELDS = ["avg"]\n',
            "jq_get_price_history_fields_unsupported:daily:avg",
        ),
    ],
)
def test_virtual_cloud_check_catches_annotated_and_combined_forbidden_fields(
    tmp_path: Path, case_id: str, factor_src: str, expected_error: str
) -> None:
    """NERE-3163 CB4 (I5): annotated REQUIRED_FIELDS and PRICE_FIELDS+REQUIRED_FIELDS never drop forbidden fields."""
    factor = _write(tmp_path / f"{case_id}.py", factor_src)
    bundle = _write(tmp_path / f"{case_id}_bundle.py", "class SynthFactor(object):\n    pass\n")
    result = MODULE.run_check(factor=factor, factor_class="SynthFactor", bundle=bundle, requirements=None)
    assert result["status"] == "FAIL"
    assert result["error_code"] == expected_error


@pytest.mark.parametrize(
    ("case_id", "req_ext", "req_text", "factor_src", "expected_status", "expected_error"),
    [
        (
            "json_5m_omit_fields_contract_avg",
            ".json",
            json.dumps({"factors": {"SynthFactor": {"requirements": {"5m": {"min_bars": 240}}}}}),
            'from utils.factor_base import FactorBase\n'
            'class SynthFactor(FactorBase):\n'
            '    FACTOR_CONTRACT = {"lookback_sessions": 5, "required_fields": ["avg", "close"]}\n',
            "FAIL",
            "jq_get_price_history_fields_unsupported:5m:avg",
        ),
        (
            "yaml_5m_omit_fields_contract_avg",
            ".yaml",
            'version: "1.0"\nfactors:\n  SynthFactor:\n    requirements:\n'
            '      "5m":\n        min_bars: 240\n        slack_ratio: 0.0\n',
            'from utils.factor_base import FactorBase\n'
            'class SynthFactor(FactorBase):\n'
            '    FACTOR_CONTRACT = {"lookback_sessions": 5, "required_fields": ["avg", "close"]}\n',
            "FAIL",
            "jq_get_price_history_fields_unsupported:5m:avg",
        ),
        (
            "json_5m_empty_fields_annotated_pre_close",
            ".json",
            json.dumps({"factors": {"SynthFactor": {"requirements": {"5m": {"min_bars": 240, "fields": []}}}}}),
            'from utils.factor_base import FactorBase\n'
            'class SynthFactor(FactorBase):\n'
            '    REQUIRED_FIELDS: tuple = ("pre_close", "close")\n',
            "FAIL",
            "jq_get_price_history_fields_unsupported:5m:pre_close",
        ),
        (
            "json_5m_explicit_fields_override_passes",
            ".json",
            json.dumps({"factors": {"SynthFactor": {"requirements": {"5m": {"min_bars": 240, "fields": ["close"]}}}}}),
            'from utils.factor_base import FactorBase\n'
            'class SynthFactor(FactorBase):\n'
            '    FACTOR_CONTRACT = {"lookback_sessions": 5, "required_fields": ["avg", "close"]}\n',
            "PASS",
            "",
        ),
    ],
)
def test_virtual_cloud_check_merges_source_dependencies_when_explicit_fields_omitted(
    tmp_path: Path, case_id: str, req_ext: str, req_text: str, factor_src: str, expected_status: str, expected_error: str
) -> None:
    """NERE-3163 CB5 (I5): virtual_cloud_check validates merged source dependencies when explicit requirements omit fields."""
    factor = _write(tmp_path / f"{case_id}.py", factor_src)
    bundle = _write(tmp_path / f"{case_id}_bundle.py", "class SynthFactor(object):\n    pass\n")
    req = _write(tmp_path / f"{case_id}_req{req_ext}", req_text)
    result = MODULE.run_check(factor=factor, factor_class="SynthFactor", bundle=bundle, requirements=req)
    assert result["status"] == expected_status
    if expected_error:
        assert result["error_code"] == expected_error


@pytest.mark.parametrize(
    ("case_id", "req_ext", "req_text", "expected_status", "expected_error"),
    [
        (
            "json_multifreq_active_5m_ignores_unselected_daily",
            ".json",
            json.dumps({
                "factors": {
                    "Synth": {
                        "requirements": {
                            "5m": {"min_bars": 240, "fields": ["close"]},
                            "daily": {"min_days": 5},
                        }
                    }
                }
            }),
            "PASS",
            "",
        ),
        (
            "json_runtime_window_overrides_min_days_1_catches_avg",
            ".json",
            json.dumps({
                "factors": {
                    "Synth": {
                        "requirements": {"daily": {"min_days": 1}},
                        "runtime": {"window": 5},
                    }
                }
            }),
            "FAIL",
            "jq_get_price_history_fields_unsupported:daily:avg",
        ),
        (
            "yaml_runtime_window_overrides_min_days_1_catches_avg",
            ".yaml",
            'version: "1.0"\nfactors:\n  Synth:\n    requirements:\n'
            '      daily:\n        min_days: 1\n        slack_ratio: 0.0\n'
            '    runtime:\n      window: 5\n',
            "FAIL",
            "jq_get_price_history_fields_unsupported:daily:avg",
        ),
    ],
)
def test_virtual_cloud_check_preflight_uses_effective_bundle_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case_id: str, req_ext: str, req_text: str, expected_status: str, expected_error: str
) -> None:
    """NERE-3163 Gate 1 R1 #2 (I5): preflight validates active frequency, runtime.window, and bundle effective fields."""
    import sys as _sys
    from targets.jq_cloud._build.compiler_pipeline import build_jq_strategy_main

    for mod_name in ("factor_base", "utils.factor_base", "jq_adapter", "utils.jq_adapter"):
        monkeypatch.setitem(_sys.modules, mod_name, _sys.modules.get(mod_name))
    factor = _write(
        tmp_path / f"{case_id}.py",
        'from utils.factor_base import FactorBase\n'
        'class Synth(FactorBase):\n'
        '    REQUIRED_FIELDS = ["avg", "close"]\n',
    )
    req = _write(tmp_path / f"{case_id}_req{req_ext}", req_text)
    bundle = tmp_path / f"{case_id}_bundle.py"
    assert build_jq_strategy_main([
        "--public", "--factor-files", str(factor), "--single-file",
        "--requirements", str(req), "--out", str(bundle),
    ]) == 0
    result = MODULE.run_check(factor=factor, factor_class="Synth", bundle=bundle, requirements=req)
    assert (result["status"], result["error_code"]) == (expected_status, expected_error)
