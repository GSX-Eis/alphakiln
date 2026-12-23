import json

from scripts.alignment.evidence import archive_previous


def test_retry_moves_large_inputs_without_copying_and_keeps_process_history(tmp_path):
    output = tmp_path / "cycle"
    raw = output / "inputs/day/factor.parquet"
    raw.parent.mkdir(parents=True)
    raw.write_bytes(b"raw input" * 100)
    inode = raw.stat().st_ino
    (output / "alignment_manifest.json").write_text(json.dumps({"fingerprint": "old"}))
    (output / "comparison.json").write_text('{"status":"FAIL"}')
    archive_previous(output, "old")
    assert raw.exists() and not (output / "history").exists()
    archive_previous(output, "new")
    history = next((output / "history").iterdir())
    assert not raw.exists()
    assert (history / "inputs/day/factor.parquet").stat().st_ino == inode
    assert json.loads((history / "alignment_manifest.json").read_text())["fingerprint"] == "old"
    assert (history / "comparison.json").is_file()
    assert json.loads((history / "retained_paths.json").read_text())[str(output / "inputs")] == str(history / "inputs")
    archive_previous(output, "new")
    assert len(list((output / "history").iterdir())) == 1


def test_input_manifest_requirements_binding_and_extends_tamper_detection(tmp_path):
    """Spec-First #5: omit requirements.yaml by default; bind full extends chain when --requirements is passed."""
    import pytest
    from scripts.alignment.evidence import AlignmentSourceMissingError, input_manifest, intact_inputs

    repo = tmp_path / "repo"
    (repo / "config" / "factors").mkdir(parents=True)
    # Even when config/factors/requirements.yaml exists in repo, default manifest must NOT bind it.
    (repo / "config" / "factors" / "requirements.yaml").write_text(
        'version: "1.0"\nfactors:\n  Other:\n    requirements:\n      daily:\n        min_days: 5\n        slack_ratio: 0.0\n',
        encoding="utf-8",
    )
    factor = tmp_path / "synth_factor.py"
    factor.write_text(
        'from utils.factor_base import FactorBase\n'
        'class SynthLocalFactor(FactorBase):\n'
        '    FACTOR_CONTRACT = {"lookback_sessions": 5}\n',
        encoding="utf-8",
    )

    # (a) Default: no config/factors/requirements.yaml bound; factor tamper invalidates intact_inputs
    manifest_default = input_manifest(repo, factor, "SynthLocalFactor")
    assert not any(k.endswith("config/factors/requirements.yaml") for k in manifest_default["sources"])
    assert "config_inputs" not in manifest_default
    assert intact_inputs(manifest_default) is True
    factor.write_text(factor.read_text(encoding="utf-8") + "# tamper\n", encoding="utf-8")
    assert intact_inputs(manifest_default) is False

    # (b) Explicit YAML with extends: parent tamper invalidates intact_inputs
    parent_yaml = tmp_path / "parent.yaml"
    parent_yaml.write_text(
        'version: "1.0"\nfactors:\n  SynthLocalFactor:\n    requirements:\n      daily:\n        min_days: 5\n        slack_ratio: 0.0\n',
        encoding="utf-8",
    )
    custom_yaml = tmp_path / "custom.yaml"
    custom_yaml.write_text("extends: parent.yaml\n", encoding="utf-8")
    manifest_req = input_manifest(repo, factor, "SynthLocalFactor", requirements_path=custom_yaml)
    assert "requirements" in manifest_req["config_inputs"]
    assert str(parent_yaml.resolve()) in manifest_req["config_inputs"]["requirements"]["deps"]
    assert str(parent_yaml.resolve()) in manifest_req["sources"]
    assert intact_inputs(manifest_req) is True
    parent_yaml.write_text(
        'version: "1.0"\nfactors:\n  SynthLocalFactor:\n    requirements:\n      daily:\n        min_days: 9\n        slack_ratio: 0.0\n',
        encoding="utf-8",
    )
    assert intact_inputs(manifest_req) is False

    # Missing explicit requirements_path fails closed
    with pytest.raises(AlignmentSourceMissingError):
        input_manifest(repo, factor, "SynthLocalFactor", requirements_path=tmp_path / "missing.yaml")
