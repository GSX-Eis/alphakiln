from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.alignment import alignment_cycle as CYCLE
from scripts.alignment import virtual_cloud_check as MODULE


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
