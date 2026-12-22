"""Contract, plugin, and CLI tests for tools/test_baseline_gate.py (C4-C5)."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from tools import test_baseline_gate as gate

ROOT = Path(__file__).resolve().parents[1]
OLD = "tests/test_alpha.py::test_old"
NEW = "tests/test_alpha.py::test_new"
OTHER = "tests/test_beta.py::test_other"
COMMIT = "a" * 40


def _baseline(*nodes: str) -> gate.Baseline:
    entries = {node: gate.Entry(outcome="failed", reason="known", issue="NERE-3147") for node in nodes}
    return gate.Baseline(COMMIT, entries)


@pytest.mark.parametrize("tamper", ["set_sha256", "outcome", "repo", "commit"])
def test_baseline_load_rejects_tampering(tmp_path: Path, tamper: str) -> None:
    path = tmp_path / "baseline.json"
    _baseline(OLD, NEW).write(path)
    assert gate.Baseline.load(path) == _baseline(OLD, NEW)
    assert gate.set_sha256(_baseline(OLD, NEW).entries) == gate.set_sha256(_baseline(NEW, OLD).entries)

    data = json.loads(path.read_text(encoding="utf-8"))
    if tamper == "outcome":
        data["entries"][OLD]["outcome"] = "error"
    elif tamper == "set_sha256":
        data["set_sha256"] = "bogus"
    elif tamper == "repo":
        data["repo"] = "wrong_repo"
    elif tamper == "commit":
        data["baseline_commit"] = "not-a-sha"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError):
        gate.Baseline.load(path)


@pytest.mark.parametrize(
    ("expected", "outcomes", "category", "value"),
    [
        (set(), {}, "empty_collection", True),
        ({OLD, NEW}, {OLD: "failed"}, "unreported", (NEW,)),
        ({OLD, NEW}, {}, "unreported", tuple(sorted((OLD, NEW)))),
        ({OLD, NEW}, {OLD: "passed", NEW: "failed"}, "unexpected_failures", (NEW,)),
        ({OLD}, {OLD: "error"}, "outcome_changed", (OLD,)),
        ({NEW}, {NEW: "passed"}, "missing_from_run", (OLD,)),
        ({OLD}, {OLD: "skipped"}, "missing_from_run", (OLD,)),
        ({OLD}, {OLD: "xfailed"}, "missing_from_run", (OLD,)),
        ({OLD}, {OLD: "xpassed"}, "missing_from_run", (OLD,)),
        ({OLD}, {OLD: "passed"}, "resolved_baseline", (OLD,)),
    ],
)
def test_c4_evaluate_classifies_invalid_evidence(
    expected: set[str], outcomes: dict[str, str], category: str, value: object
) -> None:
    verdict = gate.evaluate(_baseline(OLD), expected, outcomes, scoped_nodes={OLD})
    assert not verdict.passed
    assert getattr(verdict, category) == value


def test_exact_match_and_repo_zero_baseline() -> None:
    assert gate.evaluate(_baseline(OLD, OTHER), {OLD}, {OLD: "failed"}, scoped_nodes={OLD}).passed
    zero = gate.Baseline.load(ROOT / "tests/baseline_failures.json")
    assert zero.entries == {}
    assert gate.evaluate(zero, {NEW}, {NEW: "passed"}, scoped_nodes=set()).passed


def test_refresh_requires_metadata_and_preserves_out_of_scope(tmp_path: Path) -> None:
    existing = _baseline(OLD, OTHER)
    expected = {OLD, NEW}
    outcomes = {OLD: "error", NEW: "failed"}
    verdict = gate.evaluate(existing, expected, outcomes, scoped_nodes={OLD})
    with pytest.raises(ValueError, match="--baseline-additions"):
        gate.refresh(existing, verdict, expected, outcomes, commit=COMMIT, additions_path=None)
    additions = tmp_path / "additions.json"
    additions.write_text(json.dumps({NEW: {"reason": "new regression", "issue": "NERE-3147"}}), encoding="utf-8")
    updated = gate.refresh(existing, verdict, expected, outcomes, commit="b" * 40, additions_path=additions)
    assert updated.baseline_commit == "b" * 40
    assert updated.entries[OLD] == dict(existing.entries[OLD], outcome="error")
    assert updated.entries[OTHER] == existing.entries[OTHER]
    assert updated.entries[NEW] == {"outcome": "failed", "reason": "new regression", "issue": "NERE-3147"}


def test_parsers_and_merge_outcome_priority() -> None:
    assert gate.parse_expected(json.dumps([OLD, OLD, NEW])) == {OLD, NEW}
    with pytest.raises(ValueError, match="manifest"):
        gate.parse_expected(json.dumps(["../tests/test_file.py::test_case"]))
    with pytest.raises(ValueError, match="Duplicate"):
        gate.parse_outcomes(f'{{"{OLD}":"passed","{OLD}":"error"}}')
    with pytest.raises(ValueError, match="outcome report"):
        gate.parse_outcomes(json.dumps({OLD: "rerun"}))
    outcomes: dict[str, str] = {}
    for outcome in ["passed", "xfailed", "failed", "skipped", "error", "xpassed"]:
        gate.merge_outcome(outcomes, OLD, outcome)
    assert outcomes == {OLD: "error"}


def _run_pytest_subprocess(cwd: Path, args: list[str]) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT)
    env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    env.pop("PYTEST_ADDOPTS", None)
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-p", "tools.test_baseline_gate", *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_c5_pytest_plugin_and_cli_shard_merge_roundtrip(tmp_path: Path) -> None:
    (tmp_path / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
    (tmp_path / "test_shard1.py").write_text(
        "import pytest\n"
        "def test_ok(): assert True\n"
        "@pytest.mark.skip(reason='skip')\n"
        "def test_skip(): pass\n"
        "@pytest.mark.xfail(reason='xf')\n"
        "def test_xfail(): assert False\n",
        encoding="utf-8",
    )
    (tmp_path / "test_shard2.py").write_text(
        "import pytest\n"
        "@pytest.fixture\n"
        "def bad_setup(): raise RuntimeError('boom')\n"
        "def test_pass2(): assert 1 == 1\n"
        "def test_fail2(): assert False\n"
        "def test_err2(bad_setup): pass\n",
        encoding="utf-8",
    )

    ev = tmp_path / "evidence"
    c1, r1 = ev / "s1.collect.json", ev / "s1.results.json"
    c2, r2 = ev / "s2.collect.json", ev / "s2.results.json"

    # Run invalid usage + 2 real shard collect/exec subprocesses concurrently to stay fast (<2s).
    with ThreadPoolExecutor(max_workers=5) as pool:
        f_bad = pool.submit(_run_pytest_subprocess, tmp_path, [gate.COLLECT_OPTION, str(ev / "bad.json"), "test_shard1.py"])
        f_c1 = pool.submit(_run_pytest_subprocess, tmp_path, ["--collect-only", gate.COLLECT_OPTION, str(c1), "test_shard1.py"])
        f_r1 = pool.submit(_run_pytest_subprocess, tmp_path, [gate.RESULTS_OPTION, str(r1), "test_shard1.py"])
        f_c2 = pool.submit(_run_pytest_subprocess, tmp_path, ["--collect-only", gate.COLLECT_OPTION, str(c2), "test_shard2.py"])
        f_r2 = pool.submit(_run_pytest_subprocess, tmp_path, [gate.RESULTS_OPTION, str(r2), "test_shard2.py"])
        assert f_bad.result().returncode != 0
        assert f_c1.result().returncode == 0
        assert f_r1.result().returncode == 0
        assert f_c2.result().returncode == 0
        assert f_r2.result().returncode == 1

    # Shard 1 alone passes against zero baseline via CLI.
    zero_baseline = tmp_path / "zero.json"
    gate.Baseline(COMMIT, {}).write(zero_baseline)
    assert gate.main(["--baseline", str(zero_baseline), "--collect", str(c1), "--results", str(r1)]) == 0

    # Merging shard 1 + shard 2 fails against zero baseline due to unexpected failures.
    assert gate.main(["--baseline", str(zero_baseline), "--collect", str(c1), str(c2), "--results", str(r1), str(r2)]) == 1

    # Matching baseline containing exact failure & error outcomes passes via CLI.
    matched = tmp_path / "matched.json"
    gate.Baseline(
        COMMIT,
        {
            "test_shard2.py::test_fail2": gate.Entry(outcome="failed", reason="expected fail", issue="NERE-3147"),
            "test_shard2.py::test_err2": gate.Entry(outcome="error", reason="expected error", issue="NERE-3147"),
        },
    ).write(matched)
    assert gate.main(["--baseline", str(matched), "--collect", str(c1), str(c2), "--results", str(r1), str(r2)]) == 0

    # Dropping shard 2 results triggers unreported failure; resolved baseline fails ratchet.
    assert gate.main(["--baseline", str(matched), "--collect", str(c1), str(c2), "--results", str(r1)]) == 1
    stale = tmp_path / "stale.json"
    gate.Baseline(
        COMMIT,
        {"test_shard1.py::test_ok": gate.Entry(outcome="failed", reason="fixed", issue="NERE-3147")},
    ).write(stale)
    assert gate.main(["--baseline", str(stale), "--collect", str(c1), "--results", str(r1)]) == 1


@pytest.mark.parametrize(
    ("collected", "reported", "expected_diag"),
    [
        ([], {}, "empty_collect_manifest"),
        ([NEW], {NEW: "passed", OTHER: "passed"}, "uncollected_outcomes"),
    ],
)
def test_cli_requires_complete_shard_evidence(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], collected: list[str], reported: dict[str, str], expected_diag: str
) -> None:
    baseline = tmp_path / "baseline.json"
    gate.Baseline(COMMIT, {}).write(baseline)
    c1, c2, r1, r2 = [tmp_path / name for name in ("c1", "c2", "r1", "r2")]
    evidence = ([OLD], collected, {OLD: "passed"}, reported)
    for path, data in zip((c1, c2, r1, r2), evidence):
        path.write_text(json.dumps(data), encoding="utf-8")
    args = ["--baseline", str(baseline), "--collect", str(c1), str(c2), "--results", str(r1), str(r2)]
    assert gate.main(args) != 0
    err = capsys.readouterr().err
    assert expected_diag in err
    if not collected:
        assert str(c2) in err
    else:
        assert OTHER in err

