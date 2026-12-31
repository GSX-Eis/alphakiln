"""Fast unit tests for utils.config strict loader, schema registry, and lint engine (C1-C9)."""
from __future__ import annotations

import json
from pathlib import Path

from pydantic import ValidationError
import pytest

from utils.config import (
    ConfigBaseModel,
    ConfigError,
    LintIssue,
    SchemaRegistry,
    SchemaRule,
    canonical_hash,
    lint_config_tree,
    load_config,
    load_yaml_raw,
    resolve_yaml_dict,
)


class _NestedCfg(ConfigBaseModel):
    enabled: bool = True
    limit: int = 10


class _SampleCfg(ConfigBaseModel):
    name: str
    start_date: str
    tags: list[str]
    nested: _NestedCfg


def _write(path: Path, content: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


@pytest.mark.parametrize(
    "raw_yaml",
    ["a: 1\na: 2\n", "outer:\n  x: 1\n  x: 2\n", "1: int_key\ntrue: bool_key\n"],
    ids=["top_level_dup", "nested_dup", "int_bool_collision"],
)
def test_c1_rejects_duplicate_mapping_keys(tmp_path: Path, raw_yaml: str) -> None:
    with pytest.raises(ConfigError, match="duplicate key"):
        load_yaml_raw(_write(tmp_path / "dup.yaml", raw_yaml))


def test_c2_preserves_iso_dates_as_str_and_rejects_explicit_timestamp(tmp_path: Path) -> None:
    data = load_yaml_raw(_write(tmp_path / "dates.yaml", "start_date: 2026-01-01\ncreated_at: 2026-01-01T09:30:00Z\n"))
    assert data == {"start_date": "2026-01-01", "created_at": "2026-01-01T09:30:00Z"}
    assert type(data["start_date"]) is str and type(data["created_at"]) is str
    with pytest.raises(ConfigError, match="timestamp"):
        load_yaml_raw(_write(tmp_path / "ts.yaml", "ts: !!timestamp 2026-01-01\n"))


@pytest.mark.parametrize("bad_scalar", [".nan", ".NaN", ".inf", "+.inf", "-.inf", "1.0e+400", "1e400", "-1e400"])
def test_c3_rejects_non_finite_floats(tmp_path: Path, bad_scalar: str) -> None:
    with pytest.raises(ConfigError, match="non-finite"):
        load_yaml_raw(_write(tmp_path / "bad_float.yaml", f"x: {bad_scalar}\n"))


@pytest.mark.parametrize(
    ("raw_yaml", "expected"),
    [
        ("v: 1e-07\n", 1e-7),
        ("v: 1e-7\n", 1e-7),
        ("v: 1e+7\n", 1e7),
        ("v: 1e7\n", 1e7),
        ("v: 1.0e7\n", 1e7),
        ("v: -1e-5\n", -1e-5),
        ("v: +1E+7\n", 1e7),
        ('{"v":1e-07}\n', 1e-7),
        ('v: "1e-07"\n', "1e-07"),
        ("v: 000300.SH\n", "000300.SH"),
        ("v: 2026-01-01\n", "2026-01-01"),
        ("v: 1e\n", "1e"),
        ('v: "slot-\\ud83d\\udcc8"\n', "slot-\U0001f4c8"),
    ],
)
def test_c3_yaml12_scientific_float_and_string_boundaries(tmp_path: Path, raw_yaml: str, expected: float | str) -> None:
    value = load_yaml_raw(_write(tmp_path / "sci.yaml", raw_yaml))["v"]
    assert type(value) is type(expected) and value == expected


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf"), "\ud83d"])
def test_c3_canonical_hash_rejects_non_finite_floats(bad_value: float | str) -> None:
    with pytest.raises(ConfigError, match="JSON serializable|NaN|Infinity|Out of range|UnicodeEncodeError"):
        canonical_hash({"x": bad_value})


def test_c4_config_base_model_forbids_extras_and_is_frozen(tmp_path: Path) -> None:
    extra = _write(tmp_path / "extra.yaml", "name: d\nstart_date: 2026-01-01\ntags: [a]\nnested: {enabled: true, limit: 5}\ntypo_field: true\n")
    with pytest.raises(ValidationError, match="typo_field"):
        load_config(extra, _SampleCfg, config_root=tmp_path)
    valid = _write(tmp_path / "valid.yaml", "name: d\nstart_date: 2026-01-01\ntags: [a]\nnested: {enabled: true, limit: 5}\n")
    with pytest.raises(ValidationError):
        load_config(valid, _SampleCfg, config_root=tmp_path).data.name = "changed"  # type: ignore[misc]


def test_c5_extends_merge_cycles_and_depth_limit(tmp_path: Path) -> None:
    _write(tmp_path / "base.yaml", "name: base\nstart_date: 2026-01-01\ntags: [x, y]\nnested:\n  enabled: true\n  limit: 1\n")
    _write(tmp_path / "left.yaml", "extends: base.yaml\ntags: [left]\nnested:\n  limit: 2\n")
    _write(tmp_path / "mixin.yaml", "nested:\n  enabled: false\n")
    resolved = resolve_yaml_dict(_write(tmp_path / "leaf.yaml", "extends: [left.yaml, mixin.yaml]\nname: leaf\n"), config_root=tmp_path)
    assert "extends" not in resolved
    assert resolved == {"name": "leaf", "start_date": "2026-01-01", "tags": ["left"], "nested": {"enabled": False, "limit": 2}}

    # Diamond inheritance resolves each parent independently; later parent wins deterministically.
    _write(tmp_path / "right.yaml", "extends: base.yaml\nnested:\n  enabled: false\n")
    diamond = resolve_yaml_dict(_write(tmp_path / "diamond.yaml", "extends: [left.yaml, right.yaml]\nname: leaf\n"), config_root=tmp_path)
    assert diamond == {"name": "leaf", "start_date": "2026-01-01", "tags": ["x", "y"], "nested": {"enabled": False, "limit": 1}}

    with pytest.raises(ConfigError, match="cyclic"):
        resolve_yaml_dict(_write(tmp_path / "self.yaml", "extends: self.yaml\n"), config_root=tmp_path)
    a = _write(tmp_path / "a.yaml", "extends: b.yaml\n")
    _write(tmp_path / "b.yaml", "extends: a.yaml\n")
    with pytest.raises(ConfigError, match="cyclic"):
        resolve_yaml_dict(a, config_root=tmp_path)

    depth_dir = tmp_path / "depth"
    _write(depth_dir / "d0.yaml", "v: 0\n")
    for idx in range(1, 10):
        _write(depth_dir / f"d{idx}.yaml", f"extends: d{idx - 1}.yaml\nv{idx}: {idx}\n")
    assert resolve_yaml_dict(depth_dir / "d8.yaml", config_root=depth_dir)["v"] == 0
    with pytest.raises(ConfigError, match="max_depth=8"):
        resolve_yaml_dict(depth_dir / "d9.yaml", config_root=depth_dir)


@pytest.mark.parametrize(
    "bad_ref",
    ["../../etc/passwd", "/tmp/x.yaml", r"C:\windows\x.yaml", "missing.yaml"],
    ids=["traversal", "abs_posix", "abs_win", "missing"],
)
def test_c6_rejects_escape_and_invalid_extends_and_non_mapping(tmp_path: Path, bad_ref: str) -> None:
    cfg_root = tmp_path / "cfg"
    with pytest.raises(ConfigError):
        resolve_yaml_dict(_write(cfg_root / "sub" / "bad.yaml", f"extends: {bad_ref!r}\n"), config_root=cfg_root)
    outside = _write(tmp_path / "outside.yaml", "x: 1\n")
    (cfg_root / "link.yaml").symlink_to(outside)
    with pytest.raises(ConfigError, match="escapes"):
        resolve_yaml_dict(_write(cfg_root / "child.yaml", "extends: link.yaml\n"), config_root=cfg_root)
    with pytest.raises(ConfigError, match="mapping"):
        load_yaml_raw(_write(cfg_root / "list.yaml", "- 1\n- 2\n"))


def test_c7_canonical_hash_order_independence_and_extends_parity(tmp_path: Path) -> None:
    _write(tmp_path / "base.yaml", "nested:\n  limit: 5\n  enabled: true\ntags: [a, b]\n")
    via_extends = _write(tmp_path / "via_extends.yaml", "extends: base.yaml\nstart_date: 2026-01-01\nname: demo\n")
    direct = _write(tmp_path / "direct.yaml", "name: demo\ntags: [a, b]\nnested:\n  enabled: true\n  limit: 5\nstart_date: 2026-01-01\n")
    ext_cfg, dir_cfg = load_config(via_extends, _SampleCfg, config_root=tmp_path), load_config(direct, _SampleCfg, config_root=tmp_path)
    assert len(ext_cfg.sha256) == 64 and ext_cfg.sha256 == ext_cfg.sha256.lower()
    assert ext_cfg.sha256 == dir_cfg.sha256 == canonical_hash(dir_cfg.raw)
    mutated = _write(tmp_path / "mutated.yaml", "name: demo\ntags: [a, b]\nnested:\n  enabled: true\n  limit: 6\nstart_date: 2026-01-01\n")
    assert load_config(mutated, _SampleCfg, config_root=tmp_path).sha256 != dir_cfg.sha256
    assert canonical_hash({"a": 1}) != canonical_hash({"a": True})
    assert canonical_hash({"a": [1, 2]}) != canonical_hash({"a": [2, 1]})
    round_tripped = json.loads(json.dumps(dir_cfg.raw, sort_keys=True, ensure_ascii=False, allow_nan=False))
    assert round_tripped == dir_cfg.raw and canonical_hash(round_tripped) == dir_cfg.sha256


def test_c8_lint_config_tree_checks_and_registry_rules(tmp_path: Path) -> None:
    cfg = tmp_path / "config"
    _write(cfg / "README.md", "# Config\n")
    _write(cfg / "stray.txt", "oops\n")
    _write(cfg / "unknown_dir" / "a.yaml", "k: 1\n")
    for name in ("bad.json", "bad.yml", "bad.template", "note.md"):
        _write(cfg / "markets" / name, "x\n")
    _write(cfg / "markets" / "ok.yaml", "name: ok\nstart_date: 2026-01-01\ntags: [cn]\nnested: {enabled: true, limit: 1}\n")
    _write(
        cfg / "markets" / "leaks.yaml",
        f"name: leak\nstart_date: 2026-01-01\ntags: [{'/Us' + 'ers/a/x'}, {'/Vol' + 'umes/example/a'}, 'C:\\\\d\\\\a', 'D:\\\\d\\\\b', '~/s', '-----BEGIN RSA {'PRIVATE'} KEY-----']\nnested: {{enabled: true, limit: 1}}\n",
    )
    _write(cfg / "markets" / "dup_key.yaml", "a: 1\na: 2\n")
    _write(cfg / "markets" / "sub" / "nested.yaml", "name: x\n")
    _write(cfg / "runtime" / "unmatched.yaml", "name: u\n")

    rules = [SchemaRule("markets/*.yaml", _SampleCfg, "markets"), SchemaRule("markets/ok.yaml", _SampleCfg, "markets")]
    with pytest.raises(ConfigError, match="duplicate"):
        SchemaRegistry([rules[0], rules[0]])

    def _checker(root: Path) -> list[LintIssue]:
        assert root == cfg.resolve()
        return [LintIssue("markets/ok.yaml", "BROKEN_LINK", root.name)]

    issues = lint_config_tree(cfg, rules, extra_link_checkers=[_checker])
    pairs = {(i.path, i.code) for i in issues}
    assert {
        ("stray.txt", "ROOT_STRAY_FILE"), ("unknown_dir", "UNKNOWN_DOMAIN_DIR"),
        ("markets/bad.json", "INVALID_EXTENSION"), ("markets/bad.yml", "INVALID_EXTENSION"),
        ("markets/bad.template", "INVALID_EXTENSION"), ("markets/note.md", "INVALID_EXTENSION"),
        ("markets/ok.yaml", "AMBIGUOUS_SCHEMA"), ("markets/ok.yaml", "BROKEN_LINK"),
        ("markets/dup_key.yaml", "YAML_LOAD_ERROR"), ("markets/sub/nested.yaml", "UNMATCHED_SCHEMA"),
        ("runtime/unmatched.yaml", "UNMATCHED_SCHEMA"), ("markets/leaks.yaml", "SECRET_KEY_HEADER"),
    } <= pairs
    assert sum(1 for i in issues if i.path == "markets/leaks.yaml" and i.code == "HARDCODED_LOCAL_PATH") == 5

    clean = tmp_path / "clean"
    _write(clean / "legacy_root.json", "{}\n")
    _write(clean / "markets" / "cn_equity" / "database.yaml", "name: cn\nstart_date: 2026-01-01\ntags: [eq]\nnested: {enabled: true, limit: 1}\n")
    assert lint_config_tree(clean, [SchemaRule("markets/**/*.yaml", _SampleCfg, "markets")], include_prefixes=("markets",)) == []
    assert SchemaRegistry([SchemaRule("markets/*.yaml", _SampleCfg, "markets")]).match_all("markets/cn_equity/database.yaml") == []
    full = tmp_path / "full"
    _write(full / "README.md", "# Clean\n")
    _write(full / "markets" / "top.yaml", "name: top\nstart_date: 2026-01-01\ntags: []\nnested: {enabled: true, limit: 1}\n")
    _write(full / "markets" / "cn" / "db.yaml", "name: db\nstart_date: 2026-01-01\ntags: []\nnested: {enabled: true, limit: 1}\n")
    assert lint_config_tree(full, [SchemaRule("markets/**/*.yaml", _SampleCfg, "markets")]) == []


def test_lint_calls_root_only_checker(tmp_path: Path) -> None:
    expected = LintIssue("markets/job.yaml", "BROKEN_LINK", "missing calendar")

    def check_links(root: Path) -> list[LintIssue]:
        assert root == tmp_path.resolve()
        return [expected]

    assert lint_config_tree(tmp_path, [], extra_link_checkers=[check_links]) == [expected]


@pytest.mark.parametrize("bad_yaml", ["workers: !!int two\n", "workers: !!bool maybe\n", 'workers: !!int ""\n'], ids=["int", "bool", "empty_int"])
def test_lint_reports_bad_explicit_scalar_and_continues(tmp_path: Path, bad_yaml: str) -> None:
    _write(tmp_path / "markets" / "bad.yaml", bad_yaml)
    _write(tmp_path / "markets" / "later.yaml", "typo: true\n")
    pairs = {(i.path, i.code) for i in lint_config_tree(tmp_path, [SchemaRule("markets/*.yaml", _SampleCfg, "markets")])}
    assert {("markets/bad.yaml", "YAML_LOAD_ERROR"), ("markets/later.yaml", "SCHEMA_VALIDATION_ERROR")} <= pairs


@pytest.mark.parametrize(
    ("pattern", "candidate", "matched"),
    [
        ("markets/job[12].yaml", "markets/job1.yaml", True), ("markets/job[12].yaml", "markets/job3.yaml", False),
        ("markets/job[!12].yaml", "markets/job3.yaml", True), ("markets/job[!12].yaml", "markets/job1.yaml", False),
        ("markets/job[!12].yaml", "markets/job/.yaml", False),
        ("markets/job[.-0]desk.yaml", "markets/job.desk.yaml", True), ("markets/job[.-0]desk.yaml", "markets/job/desk.yaml", False),
    ],
)
def test_registry_matches_posix_character_class(pattern: str, candidate: str, matched: bool) -> None:
    rule = SchemaRule(pattern, _SampleCfg, "markets")
    assert (SchemaRegistry([rule]).match_all(candidate) == [rule]) is matched


def test_invalid_glob_registration_leaves_registry_unchanged() -> None:
    rule, registry = SchemaRule("markets/job[z-a].yaml", _SampleCfg, "markets"), SchemaRegistry()
    for _ in range(2):
        with pytest.raises(ConfigError, match="invalid glob pattern"):
            registry.register(rule)
    assert registry.rules == ()


def test_lint_rejects_config_that_cannot_be_canonicalized(tmp_path: Path) -> None:
    class Sample(ConfigBaseModel):
        fields: dict[str | int, str]

    path = _write(tmp_path / "markets" / "job.yaml", "fields: {one: first, 2: second}\n")
    rules = [SchemaRule("markets/*.yaml", Sample, "markets")]
    with pytest.raises(ConfigError):
        load_config(path, Sample, config_root=tmp_path)
    issues = lint_config_tree(tmp_path, rules)
    assert ("markets/job.yaml", "CANONICALIZATION_ERROR") in {(i.path, i.code) for i in issues}


def test_lint_diagnostics_redact_raw_source_and_input_values(tmp_path: Path) -> None:
    canary = "SUPER_SECRET_CANARY_9876"
    class DynCfg(ConfigBaseModel):
        items: dict[str, int]
    _write(tmp_path / "markets" / "syntax.yaml", f"k: 1\n  bad: {canary} [\n")
    _write(tmp_path / "markets" / "scalar.yaml", f"workers: !!int {canary}\n")
    _write(tmp_path / "markets" / "dup.yaml", f"{canary}: 1\n{canary}: 2\n")
    _write(tmp_path / "markets" / "ext.yaml", f"extends: ../../../{canary}\n")
    _write(tmp_path / "markets" / "val.yaml", f"name: {canary}\nstart_date: 2026-01-01\ntags: []\nnested: {{limit: {canary}}}\n{canary}: 1\n")
    _write(tmp_path / "markets" / "dyn.yaml", f"items: {{{canary}: bad_int}}\n")
    _write(tmp_path / "markets" / "path.yaml", f"{canary}: {'/Us' + 'ers/a/x'}\n")
    issues = lint_config_tree(tmp_path, [SchemaRule("markets/val.yaml", _SampleCfg, "markets"), SchemaRule("markets/dyn.yaml", DynCfg, "markets")])
    by_pair = {(i.path, i.code) for i in issues}
    assert {
        ("markets/syntax.yaml", "YAML_LOAD_ERROR"), ("markets/scalar.yaml", "YAML_LOAD_ERROR"), ("markets/dup.yaml", "YAML_LOAD_ERROR"),
        ("markets/ext.yaml", "YAML_LOAD_ERROR"), ("markets/val.yaml", "SCHEMA_VALIDATION_ERROR"),
        ("markets/dyn.yaml", "SCHEMA_VALIDATION_ERROR"), ("markets/path.yaml", "HARDCODED_LOCAL_PATH"),
    } <= by_pair
    assert all(canary not in i.message for i in issues)


def test_yaml_read_symlink_loop_keeps_config_error(tmp_path):
    import errno

    path = tmp_path / "loop.yaml"
    path.symlink_to(path.name)

    with pytest.raises(ConfigError, match=r"^failed to read YAML file \(OSError\)$") as error:
        load_yaml_raw(path)

    assert isinstance(error.value.__cause__, OSError)
    assert error.value.__cause__.errno == errno.ELOOP


def test_c9_lint_skips_gitignored_local_entries_and_keeps_strict_checks(tmp_path: Path) -> None:
    import subprocess

    repo = tmp_path / "repo"
    cfg = repo / "config"
    _write(cfg / "README.md", "# Config\n")
    _write(cfg / "markets" / "ok.yaml", "name: ok\nstart_date: 2026-01-01\ntags: [cn]\nnested: {enabled: true, limit: 1}\n")
    _write(cfg / "local_exp" / "exp.yaml", "invalid_local: true\n")
    _write(cfg / "local_exp" / "meta.json", "{}\n")
    _write(cfg / "local_cfg.json", "{}\n")
    _write(cfg / "runtime" / "local.yaml", "local_only: true\n")
    _write(cfg / "stray_dir" / "bad.yaml", "k: 1\n")
    _write(cfg / "tracked_bad.json", "{}\n")

    rules = [SchemaRule("markets/*.yaml", _SampleCfg, "markets")]

    # Non-git directory keeps 100% strict lint checks on every entry.
    non_git_pairs = {(i.path, i.code) for i in lint_config_tree(cfg, rules)}
    assert {
        ("local_exp", "UNKNOWN_DOMAIN_DIR"),
        ("local_cfg.json", "ROOT_STRAY_FILE"),
        ("runtime/local.yaml", "UNMATCHED_SCHEMA"),
        ("stray_dir", "UNKNOWN_DOMAIN_DIR"),
        ("tracked_bad.json", "ROOT_STRAY_FILE"),
    } <= non_git_pairs

    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "add", "config/tracked_bad.json"], cwd=repo, check=True)
    _write(
        repo / ".git" / "info" / "exclude",
        "config/local_exp/\nconfig/local_cfg.json\nconfig/runtime/local.yaml\nconfig/tracked_bad.json\n",
    )

    git_issues = lint_config_tree(cfg, rules)
    git_pairs = {(i.path, i.code) for i in git_issues}
    assert all(
        not i.path.startswith(("local_exp", "local_cfg.json", "runtime/local.yaml"))
        for i in git_issues
    )
    assert {
        ("stray_dir", "UNKNOWN_DOMAIN_DIR"),
        ("stray_dir/bad.yaml", "UNMATCHED_SCHEMA"),
        ("tracked_bad.json", "ROOT_STRAY_FILE"),
        ("tracked_bad.json", "INVALID_EXTENSION"),
    } <= git_pairs

    # Removing stray_dir and tracked_bad.json leaves zero lint issues despite local excluded files.
    (cfg / "stray_dir" / "bad.yaml").unlink()
    (cfg / "stray_dir").rmdir()
    subprocess.run(["git", "rm", "-qf", "config/tracked_bad.json"], cwd=repo, check=True)
    assert lint_config_tree(cfg, rules) == []


def test_ignored_pipeline_skips_link_checks(tmp_path: Path) -> None:
    import subprocess
    from utils.config.schemas.synthesis import check_synthesis_links

    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    cfg = tmp_path / "config"
    pipeline = "synthesis/pipelines/sample.yaml"
    _write(
        cfg / pipeline,
        "synthesis_methods:\n  example:\n    barra_preselection:\n      config_path: missing.yaml\n",
    )
    exclude = tmp_path / ".git/info/exclude"
    _write(exclude, f"config/{pipeline}\n")
    checkers = {"extra_link_checkers": [check_synthesis_links]}
    assert lint_config_tree(cfg, [], **checkers) == []

    # Tracked file matching exclude must still be checked by link checkers.
    subprocess.run(["git", "add", "-f", f"config/{pipeline}"], cwd=tmp_path, check=True)
    assert any(i.path == pipeline and i.code == "BROKEN_LINK" for i in lint_config_tree(cfg, [], **checkers))

    # Untracked unexcluded file must also be checked by link checkers.
    subprocess.run(["git", "rm", "-q", "--cached", f"config/{pipeline}"], cwd=tmp_path, check=True)
    _write(exclude, "")
    assert any(i.path == pipeline and i.code == "BROKEN_LINK" for i in lint_config_tree(cfg, [], **checkers))


def test_harness_runtime_config_excludes_export_requirements_and_repo_config_lint_clean() -> None:
    """Spec-First #6: config/runtime/harness.yaml excludes config/factors/requirements.yaml and lint passes with 0 issues."""
    from utils.config import DEFAULT_ALLOWED_DOMAINS
    from utils.config.schemas import ALL_LINK_CHECKERS, ALL_SCHEMA_RULES
    from utils.config.schemas.runtime import HarnessRuntimeConfig

    repo_root = Path(__file__).resolve().parents[1]
    harness_cfg = load_config(repo_root / "config" / "runtime" / "harness.yaml", HarnessRuntimeConfig)
    assert "config/factors/requirements.yaml" not in harness_cfg.data.remote_config_files
    assert lint_config_tree(
        repo_root / "config",
        ALL_SCHEMA_RULES,
        include_prefixes=DEFAULT_ALLOWED_DOMAINS,
        extra_link_checkers=ALL_LINK_CHECKERS,
    ) == []




@pytest.mark.parametrize("name,key,value", [
    ("lasso", "lasso_backend", "unused"),
    ("lasso", "lasso_n_jobs", 0),
    ("elasticnet", "param_search_metric", "unknown"),
    ("elasticnet", "sample_weight_method", "unused"),
    ("lightgbm", "label_type", "unknown"),
    ("lightgbm", "lgb_search_strategy", "random"),
    ("lightgbm", "monotone_constraints_method", "auto"),
    ("lightgbm", "lgb_param_search_metric", "unknown"),
])
def test_synthesis_rejects_unsupported_options(tmp_path, name, key, value):
    from utils.config.schemas.synthesis import SynthesisPresetConfig, load_synthesis_config_dict

    path = Path(__file__).resolve().parents[1] / "config/synthesis/presets" / f"{name}.yaml"
    data = load_synthesis_config_dict(path, schema=SynthesisPresetConfig)
    data["synthesis_methods"]["default"][key] = value
    for suffix in ("yaml", "json"):
        file = tmp_path / f"bad.{suffix}"
        file.write_text(json.dumps(data), encoding="utf-8")
        with pytest.raises(ValueError, match=key):
            load_synthesis_config_dict(file, schema=SynthesisPresetConfig)


@pytest.mark.parametrize("field", ["rebalance_freq", "target_winsorize", "sample_weight_ic_based", "cv_n_jobs"])
def test_synthesis_runtime_keys_stay_out_of_strict_yaml(field):
    from utils.config.schemas.synthesis import SynthesisPresetConfig, load_synthesis_config_dict

    path = Path(__file__).resolve().parents[1] / "config/synthesis/presets/lasso.yaml"
    data = load_synthesis_config_dict(path, schema=SynthesisPresetConfig)
    if field == "rebalance_freq":
        data["performance_evaluation"]["top_k_strategy"][field] = "daily"
    else:
        data["synthesis_methods"]["default"][field] = 1 if field == "cv_n_jobs" else True
    with pytest.raises(ValidationError, match=field):
        SynthesisPresetConfig.model_validate(data)
