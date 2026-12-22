"""Domain unit tests for ``config/evaluation/`` YAML configs and schemas (F3, F4, F5-eval)."""
from __future__ import annotations

import json
from pathlib import Path
import runpy
from shutil import copyfile

from pydantic import ValidationError
import pytest
import yaml

from backtest_and_analysis import config as eval_config
from backtest_and_analysis.evaluation.gates.profiles import DEFAULT_PROFILES_DIR, load_gate_profile
from backtest_and_analysis.evaluation.gates.schema import GateValidationError
from utils.config import lint_config_tree, load_yaml_raw
from utils.config.schemas.evaluation import (
    EVALUATION_SCHEMA_RULES,
    EvaluationDefaultsConfig,
    GateProfileConfig,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_ROOT = REPO_ROOT / "config"
GATE_FIXTURES_DIR = REPO_ROOT / "tests/fixtures/gate_profiles"

_VALID_PROFILE_BASE = {
    "schema_version": "gate_profile.v1",
    "profile_name": "bad",
    "description": "test",
    "checks": [
        {
            "id": "c1",
            "metric": "is_mean_ic",
            "operator": ">",
            "threshold": 0.02,
            "provenance": {"source_type": "decision", "ref": "ref-b72eebf4"},
            "mode": "block",
            "segment": "is",
            "horizon": 1,
            "description": "d",
        }
    ],
}


@pytest.mark.parametrize("profile_name", ["exploration", "synthesis_candidate", "promotion_candidate"])
def test_f3_gate_profiles_yaml_lossless(profile_name: str) -> None:
    assert DEFAULT_PROFILES_DIR.resolve() == (CONFIG_ROOT / "evaluation/gates").resolve()
    legacy = json.loads((GATE_FIXTURES_DIR / f"{profile_name}.json").read_text(encoding="utf-8"))
    loaded = load_gate_profile(profile_name, allow_unconfigured=True)

    assert loaded.schema_version == legacy["schema_version"]
    assert loaded.profile_name == legacy["profile_name"]
    assert loaded.description == legacy["description"]
    assert len(loaded.checks) == len(legacy["checks"])
    for got, exp in zip(loaded.checks, legacy["checks"], strict=True):
        assert (
            got.id,
            got.metric,
            got.operator,
            got.threshold,
            got.provenance,
            got.mode,
            got.segment,
            got.horizon,
            got.description,
        ) == (
            exp["id"],
            exp["metric"],
            exp["operator"],
            exp["threshold"],
            exp["provenance"],
            exp["mode"],
            exp["segment"],
            exp["horizon"],
            exp["description"],
        )

    raw_yaml = load_yaml_raw(CONFIG_ROOT / "evaluation/gates" / f"{profile_name}.yaml")
    assert raw_yaml == legacy
    GateProfileConfig.model_validate(raw_yaml)


@pytest.mark.parametrize(
    ("case", "error_match"),
    [
        ("traversal", "invalid gate profile name"),
        ("nan", "non-finite float"),
        ("inf", "non-finite float"),
        ("dup_key", "duplicate key"),
        ("extra_top", "unknown gate profile keys"),
        ("extra_check", "unknown check keys"),
        ("extra_prov", "unknown provenance keys"),
        ("explicit_timestamp", "timestamp"),
    ],
)
def test_f3_gate_profile_fail_closed_rejections(tmp_path: Path, case: str, error_match: str) -> None:
    if case == "traversal":
        with pytest.raises(GateValidationError, match=error_match):
            load_gate_profile("../x", profiles_dir=tmp_path, allow_unconfigured=True)
        return

    valid_yaml = yaml.safe_dump(_VALID_PROFILE_BASE, sort_keys=False)
    base_chk = _VALID_PROFILE_BASE["checks"][0]
    if case == "nan":
        content = valid_yaml.replace("threshold: 0.02", "threshold: .nan", 1)
    elif case == "inf":
        content = valid_yaml.replace("threshold: 0.02", "threshold: .inf", 1)
    elif case == "dup_key":
        content = valid_yaml + "description: repeated\n"
    elif case == "extra_top":
        content = yaml.safe_dump({**_VALID_PROFILE_BASE, "unexpected_top": 1}, sort_keys=False)
    elif case == "extra_check":
        content = yaml.safe_dump(
            {**_VALID_PROFILE_BASE, "checks": [{**base_chk, "unexpected_chk": 1}]},
            sort_keys=False,
        )
    elif case == "extra_prov":
        bad_chk = {**base_chk, "provenance": {**base_chk["provenance"], "extra": "value"}}
        content = yaml.safe_dump({**_VALID_PROFILE_BASE, "checks": [bad_chk]}, sort_keys=False)
    else:
        content = valid_yaml.replace("description: test", "description: !!timestamp 2026-01-01", 1)

    (tmp_path / "bad.yaml").write_text(content, encoding="utf-8")
    with pytest.raises(GateValidationError, match=error_match):
        load_gate_profile("bad", profiles_dir=tmp_path, allow_unconfigured=True)


@pytest.mark.parametrize(
    "bad_threshold",
    ["0.02", True, False, float("nan"), float("inf"), 10**309, -(10**309), [0, 10**309], ["0.01", 0.02]],
)
def test_f3_gate_schema_rejects_invalid_threshold_type(bad_threshold: object) -> None:
    check = {**_VALID_PROFILE_BASE["checks"][0], "threshold": bad_threshold}
    with pytest.raises(ValidationError, match="threshold"):
        GateProfileConfig.model_validate({**_VALID_PROFILE_BASE, "checks": [check]})


@pytest.mark.parametrize("ok_threshold", [0, 1, -5, 0.02, 10**308, [0, 1], [0.01, 0.05], None])
def test_f3_gate_schema_accepts_valid_finite_thresholds(ok_threshold: object) -> None:
    check = {**_VALID_PROFILE_BASE["checks"][0], "threshold": ok_threshold}
    if ok_threshold is None:
        check["provenance"] = None
    GateProfileConfig.model_validate({**_VALID_PROFILE_BASE, "checks": [check]})


def test_f3_lint_rejects_threshold_outside_float_range(tmp_path: Path) -> None:
    rel = "evaluation/gates/bad.yaml"
    path = tmp_path / rel
    path.parent.mkdir(parents=True)
    check = {**_VALID_PROFILE_BASE["checks"][0], "threshold": 10**309}
    profile = {**_VALID_PROFILE_BASE, "checks": [check]}
    path.write_text(yaml.safe_dump(profile), encoding="utf-8")
    with pytest.raises(GateValidationError, match="threshold must be a finite number"):
        load_gate_profile("bad", profiles_dir=path.parent, allow_unconfigured=True)
    issues = lint_config_tree(tmp_path, EVALUATION_SCHEMA_RULES, include_prefixes=("evaluation",))
    assert (rel, "SCHEMA_VALIDATION_ERROR") in {(issue.path, issue.code) for issue in issues}


def test_f3_gate_profile_schema_forbids_extra_provenance_key() -> None:
    bad_chk = {
        **_VALID_PROFILE_BASE["checks"][0],
        "provenance": {"source_type": "decision", "ref": "ref-b72eebf4", "extra_prov": "x"},
    }
    with pytest.raises(ValidationError, match="extra_prov"):
        GateProfileConfig.model_validate({**_VALID_PROFILE_BASE, "checks": [bad_chk]})


def test_f4_evaluation_config_equivalence(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    override_db = tmp_path / "custom_input.duckdb"
    monkeypatch.delenv("QUANT_DATA_BINDINGS", raising=False)
    monkeypatch.setenv("QUANTATION_INPUT_DUCKDB_PATH", str(override_db))

    rebuilt = eval_config._load_evaluation_defaults()
    expected_keys = {
        "factor_dir",
        "cache_dir",
        "start_date",
        "end_date",
        "code_list",
        "n_quantiles",
        "max_workers",
        "db_backend",
        "duckdb_path",
        "parquet_dir",
        "use_duckdb_cache",
        "duckdb_cache_size_mb",
        "price_table",
        "output_table",
        "results_db_backend",
        "results_duckdb_path",
        "results_parquet_dir",
        "results_export_parquet",
        "results_output_table",
        "results_monthly_output_table",
    }
    assert set(rebuilt.keys()) == set(eval_config.CONFIG.keys()) == expected_keys
    assert eval_config._DEFAULT_RESULTS_DUCKDB_PATH == eval_config.CONFIG["results_duckdb_path"]
    assert rebuilt["duckdb_path"] == str(override_db)
    assert rebuilt["factor_dir"] == str(eval_config._PROJECT_ROOT / "factors")
    assert rebuilt["cache_dir"] == str(eval_config._PROJECT_ROOT / "cache/factor_values")
    assert rebuilt["results_duckdb_path"] == str(eval_config._PROJECT_ROOT / "data/duckdb/analysis_results.duckdb")
    assert rebuilt["results_parquet_dir"] == str(eval_config._PROJECT_ROOT / "outputs/analysis_results_parquet")
    assert rebuilt["start_date"] == "2021-01-01"
    assert rebuilt["end_date"] == "2022-01-01"
    assert rebuilt["code_list"] == ["002137.XSHE", "002692.XSHE", "002708.XSHE", "002881.XSHE", "002144.XSHE"]
    assert rebuilt["n_quantiles"] == 5 and rebuilt["max_workers"] == 4
    assert rebuilt["db_backend"] == "duckdb" and rebuilt["parquet_dir"] is None
    assert rebuilt["use_duckdb_cache"] is True and rebuilt["duckdb_cache_size_mb"] == 2000
    assert rebuilt["price_table"] == "price_data_daily"
    assert rebuilt["output_table"] == "factor_analysis_results"
    assert rebuilt["results_db_backend"] == "duckdb" and rebuilt["results_export_parquet"] is True
    assert rebuilt["results_output_table"] == "factor_analysis_results"
    assert rebuilt["results_monthly_output_table"] == "monthly_pool_results"

    monkeypatch.delenv("QUANTATION_INPUT_DUCKDB_PATH", raising=False)
    assert eval_config.resolve_input_duckdb_path() == str(eval_config._PROJECT_ROOT / "data/duckdb/input.duckdb")

    raw_defaults = load_yaml_raw(CONFIG_ROOT / "evaluation/defaults.yaml")
    with pytest.raises(ValidationError):
        EvaluationDefaultsConfig.model_validate({**raw_defaults, "unexpected": 1})
    with pytest.raises(ValidationError):
        EvaluationDefaultsConfig.model_validate({**raw_defaults, "n_quantiles": 0})


def test_f4_installed_defaults_use_package_asset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    workspace = (tmp_path / "workspace").resolve()
    workspace.mkdir()
    package = tmp_path / "site-packages"
    module = package / "backtest_and_analysis/config.py"
    asset = package / "config/evaluation/defaults.yaml"
    module.parent.mkdir(parents=True)
    asset.parent.mkdir(parents=True)
    copyfile(eval_config.__file__, module)
    copyfile(Path(eval_config.__file__).parents[1] / "config/evaluation/defaults.yaml", asset)
    monkeypatch.chdir(workspace)
    namespace = runpy.run_path(str(module))
    loaded = namespace["CONFIG"]
    assert loaded["factor_dir"] == str(workspace / "factors")
    assert loaded["results_duckdb_path"] == str(workspace / "data/duckdb/analysis_results.duckdb")
    assert namespace["_DEFAULT_RESULTS_DUCKDB_PATH"] == loaded["results_duckdb_path"]


@pytest.mark.parametrize(
    ("overrides", "error_match"),
    [
        ({"max_workers": "4"}, "max_workers"),
        ({"unexpected": 1}, "unexpected"),
    ],
)
def test_f4_runtime_validates_defaults_schema(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, overrides: dict[str, object], error_match: str,
) -> None:
    source = CONFIG_ROOT / "evaluation/defaults.yaml"
    raw = load_yaml_raw(source)
    path = tmp_path / "defaults.yaml"
    path.write_text(yaml.safe_dump({**raw, **overrides}), encoding="utf-8")
    monkeypatch.setattr(eval_config, "_DEFAULT_EVAL_CONFIG_PATH", path)
    with pytest.raises(ValidationError, match=error_match):
        eval_config._load_evaluation_defaults()


def test_f5_eval_config_lint_clean_and_negative_guards(tmp_path: Path) -> None:
    issues = lint_config_tree(CONFIG_ROOT, EVALUATION_SCHEMA_RULES, include_prefixes=("evaluation",))
    assert issues == []

    eval_dir = tmp_path / "evaluation"
    gates_dir = eval_dir / "gates"
    gates_dir.mkdir(parents=True)
    raw_defaults = load_yaml_raw(CONFIG_ROOT / "evaluation/defaults.yaml")
    local_prefix = "/".join(("", "Users", "demo", "input.duckdb"))
    (eval_dir / "defaults.yaml").write_text(
        yaml.safe_dump({**raw_defaults, "parquet_dir": local_prefix, "unknown_k": 1}, sort_keys=False),
        encoding="utf-8",
    )
    (gates_dir / "legacy.json").write_text("{}", encoding="utf-8")

    bad_issues = lint_config_tree(tmp_path, EVALUATION_SCHEMA_RULES, include_prefixes=("evaluation",))
    codes = {i.code for i in bad_issues}
    assert {"HARDCODED_LOCAL_PATH", "SCHEMA_VALIDATION_ERROR", "INVALID_EXTENSION"} <= codes
