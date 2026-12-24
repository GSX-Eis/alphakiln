"""Unit tests for scripts/public_leak_guard.py (C1-C3)."""
from __future__ import annotations

from pathlib import Path
import subprocess

import pytest

from scripts import public_leak_guard as guard

ROOT = Path(__file__).resolve().parents[1]


def _j(*parts: str) -> str:
    return "".join(parts)


def _git(repo: Path, *args: str, env: dict[str, str] | None = None) -> None:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )
    assert proc.returncode == 0, f"git {args} failed: {proc.stderr}"


def _init_repo(repo: Path) -> None:
    _git(repo, "init", "-b", "dev")
    (repo / ".git" / "config").write_text(
        (repo / ".git" / "config").read_text(encoding="utf-8")
        + "[user]\n\tname = GSX-Eis\n\temail = 269427205+GSX-Eis@users.noreply.github.com\n",
        encoding="utf-8",
    )


@pytest.mark.parametrize(
    ("sample", "expected_rule"),
    [
        (_j("path = '/", "Users", "/alice/project'"), "forbidden_path_users"),
        (_j("path = '/", "Volumes", "/disk/db'"), "forbidden_path_volumes"),
        (_j("path = '/", "home", "/runner/work'"), "forbidden_path_home"),
        (_j("owner = '", "shao", "xuan'"), "forbidden_local_user"),
        (_j("disk = '", "Portable", "SSD'"), "forbidden_external_disk"),
        (_j("disk = '", "Quant", "SSD'"), "forbidden_external_disk_quant"),
        (_j("disk = '", "quant", "ssd'"), "forbidden_external_disk_quant"),
        (_j("repo = '", "arb-research-", "data'"), "forbidden_arb_data_repo"),
        (_j("repo = '", "arb-research-", "harness'"), "forbidden_arb_harness_repo"),
        (_j("repo = '", "quantation_", "factor_database'"), "forbidden_private_repo"),
        (_j("sync = '", "quantation-", "public-release'"), "forbidden_release_repo"),
        (_j("note = '", "\u5927", "\u53e4'"), "forbidden_owner_handle"),
        (_j("doc = '", "DUCKDB_", "ONLY.md'"), "forbidden_internal_doc"),
        (_j("dir = '", "jq_", "strategies/a.py'"), "forbidden_private_strategies"),
        (_j("mod = '", "tm_auto_", "factor_123'"), "forbidden_private_factor_snake"),
        (_j("cls = '", "TmAuto", "Factor42'"), "forbidden_private_factor_camel"),
        (_j("p = '", "factors/", "manager_promoted/x.py'"), "forbidden_promoted_dir"),
        (_j("f = '", "VolumePeak", "CountFactor'"), "forbidden_private_factor_name"),
        (_j("f = '", "Differential", "AutocorrFactor'"), "forbidden_private_factor_name"),
        (_j("f = '", "HighOrder", "AutocorrFactor'"), "forbidden_private_factor_name"),
        (_j("mail = '", "ft1148", "137@gmail.com'"), "forbidden_private_email"),
        (_j("-----BE", "GIN RSA ", "PRIVATE ", "KEY-----"), "private_key_header"),
        (_j("tok = '", "gh", "p_", "A" * 36, "'"), "token_github"),
        (_j("tok = '", "github_", "pat_", "B" * 24, "'"), "token_github_pat"),
        (_j("tok = '", "lin_", "api_", "C" * 24, "'"), "token_linear"),
        (_j("tok = '", "sk", "-", "proj-", "D" * 24, "'"), "token_sk"),
        (_j("tok = '", "AK", "IA", "0" * 16, "'"), "token_aws"),
        (_j("tok = '", "AI", "za", "E" * 35, "'"), "token_google"),
    ],
)
def test_c1_blocks_sensitive_content_patterns(sample: str, expected_rule: str) -> None:
    findings = guard.scan_bytes("sample.py", sample.encode("utf-8"))
    assert expected_rule in {f.rule for f in findings}


@pytest.mark.parametrize(
    "blocked_path",
    [
        ".env",
        ".env.local",
        "config/.env.prod",
        "certs/tls.pem",
        "secrets/api.key",
        "data/market.duckdb",
        "data/market.duckdb.wal",
        "data/bars.parquet",
        "models/tree.joblib",
        "cache/state.pkl",
        _j("factors/", "manager_promoted/empty.py"),
    ],
)
def test_c1_blocks_sensitive_paths_and_extensions(blocked_path: str) -> None:
    assert guard.check_path(blocked_path)


@pytest.mark.parametrize(
    ("rel_path", "content"),
    [
        (".env.example", "ALPHAKILN_LOG_LEVEL=INFO\n"),
        ("docs/notes.md", "Tracking issue NERE-3145 and NERE-3147.\n"),
        ("factors/demo.py", "class DemoFactor379:\n    label = 'risk-adjusted-sharpe-ratio-2026'\n"),
        ("assets/icon.png", "\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"),
    ],
)
def test_c2_allows_exemptions_and_clean_files(rel_path: str, content: str) -> None:
    assert guard.check_path(rel_path) == []
    assert guard.scan_bytes(rel_path, content.encode("utf-8")) == []


def test_staged_mode_blocks_only_staged_leaks(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_repo(repo)
    (repo / ".env.example").write_text("SAMPLE=1\n", encoding="utf-8")
    (repo / "clean.py").write_text("# NERE-3147 clean code\nVALUE = 1\n", encoding="utf-8")
    (repo / "unstaged.py").write_text(_j("p = '/", "Users", "/alice'\n"), encoding="utf-8")
    _git(repo, "add", ".env.example", "clean.py")
    assert guard.main(["--repo", str(repo), "--staged"]) == 0

    (repo / "leak.duckdb").write_bytes(b"\x00\x01\x02")
    _git(repo, "add", "leak.duckdb")
    assert guard.main(["--repo", str(repo), "--staged"]) == 1


@pytest.mark.parametrize("snippet", [
    _j("disk = '", "Quant", "SSD'\n"),
    _j("repo = '", "arb-research-", "data'\n"),
    _j("repo = '", "arb-research-", "harness'\n"),
])
def test_staged_mode_blocks_new_private_disk_and_repo_terms_nere3166(tmp_path: Path, snippet: str) -> None:
    """C5: Staged text containing new private disk / sibling repo names is blocked with non-zero exit."""
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_repo(repo)
    (repo / "notes.md").write_text("Tracking NERE-3166.\n" + snippet, encoding="utf-8")
    _git(repo, "add", "notes.md")
    assert guard.main(["--repo", str(repo), "--staged"]) == 1


def test_commit_email_and_range_history_modes(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_repo(repo)
    (repo / "clean.py").write_text("# NERE-3147\nVALUE = 1\n", encoding="utf-8")
    _git(repo, "add", "clean.py")
    _git(repo, "commit", "-m", "Initial clean commit")
    base_sha = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()

    # Commit with private email is caught by --check-commits.
    (repo / "ok.py").write_text("X = 2\n", encoding="utf-8")
    _git(repo, "add", "ok.py")
    bad_email = _j("ft1148", "137@gmail.com")
    _git(repo, "-c", f"user.email={bad_email}", "commit", "-m", "Bad email commit")
    assert guard.main(["--repo", str(repo), "--range", f"{base_sha}..HEAD", "--check-commits"]) == 1

    # Leak introduced then scrubbed + renamed file is still caught by --range without parser desync.
    (repo / "temp.py").write_text(_j("x = '", "TmAuto", "Factor99'\n"), encoding="utf-8")
    _git(repo, "add", "temp.py")
    _git(repo, "commit", "-m", "Add leak")
    _git(repo, "mv", "clean.py", "clean_renamed.py")
    (repo / "temp.py").write_text("x = 'DemoFactor99'\n", encoding="utf-8")
    _git(repo, "add", "temp.py")
    _git(repo, "commit", "-m", "Rename and scrub")
    assert guard.main(["--repo", str(repo), "--range", f"{base_sha}..HEAD"]) == 1
    assert guard.main(["--repo", str(repo), "--range", "nonexistent_ref..HEAD"]) == 2


def test_c3_public_repo_all_tracked_and_commits_pass() -> None:
    assert guard.main(["--repo", str(ROOT), "--all-tracked", "--check-commits"]) == 0


@pytest.mark.parametrize("encoding", ["utf-16", "utf-16-le", "utf-16-be", "utf-32", "utf-8-sig"])
def test_bom_encoded_text_files_are_scanned_and_binary_is_skipped(encoding: str) -> None:
    bom_map = {"utf-16-le": b"\xff\xfe", "utf-16-be": b"\xfe\xff"}
    sample = _j("path = '/", "Users", "/alice/secret'\n")
    raw = bom_map.get(encoding, b"") + sample.encode(encoding)
    findings = guard.scan_bytes("encoded.txt", raw)
    assert "forbidden_path_users" in {f.rule for f in findings}
    assert guard.scan_bytes("blob.bin", b"\x89PNG\r\n\x1a\n\x00" + sample.encode("utf-8")) == []


def test_sensitive_paths_are_redacted_in_findings_and_cli_logs(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_repo(repo)
    secret_dir = _j("factors/", "manager_promoted")
    secret_stem = _j("tm_auto_", "factor_99")
    rel = f"{secret_dir}/{secret_stem}.py"
    target = repo / rel
    target.parent.mkdir(parents=True)
    target.write_text(_j("p = '/", "Users", "/alice'\n"), encoding="utf-8")
    _git(repo, "add", rel)

    assert guard.main(["--repo", str(repo), "--staged"]) == 1
    captured = capsys.readouterr()
    combined = captured.out + captured.err
    assert "forbidden_promoted_dir" in combined
    assert "forbidden_private_factor_snake" in combined
    assert "forbidden_path_users" in combined
    assert "<REDACTED>" in combined
    for leaked in (_j("manager_", "promoted"), _j("tm_auto_", "factor"), "99", _j("/", "Users", "/")):
        assert leaked not in combined


def test_pre_push_hook_checks_pushed_refs_skips_deletes_and_fallback(tmp_path: Path) -> None:
    import shutil

    repo = tmp_path / "repo"
    repo.mkdir()
    _init_repo(repo)
    (repo / "scripts").mkdir()
    (repo / ".githooks").mkdir()
    shutil.copy2(ROOT / "scripts/public_leak_guard.py", repo / "scripts/public_leak_guard.py")
    shutil.copy2(ROOT / ".githooks/pre-push", repo / ".githooks/pre-push")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "Base clean commit")
    base_sha = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    _git(repo, "update-ref", "refs/remotes/origin/dev", base_sha)

    # Create a dirty commit on a non-HEAD branch, then switch HEAD back to clean dev.
    _git(repo, "checkout", "-b", "feat/dirty")
    (repo / "bad.py").write_text(_j("x = '", "TmAuto", "Factor7'\n"), encoding="utf-8")
    _git(repo, "add", "bad.py")
    _git(repo, "commit", "-m", "Dirty commit")
    dirty_sha = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    _git(repo, "checkout", "dev")

    hook = str(repo / ".githooks/pre-push")
    zeros = "0" * 40
    # Pushing dirty non-HEAD branch (or batching clean + dirty) must be blocked.
    r_dirty = subprocess.run(
        [hook], cwd=repo, input=f"refs/heads/dev {base_sha} refs/heads/dev {zeros}\nrefs/heads/feat/dirty {dirty_sha} refs/heads/feat/dirty {zeros}\n",
        capture_output=True, text=True, check=False,
    )
    assert r_dirty.returncode == 1

    # Deleting a remote branch must be skipped even when HEAD or other refs exist.
    r_del = subprocess.run(
        [hook], cwd=repo, input=f"(delete) {zeros} refs/heads/old {dirty_sha}\n",
        capture_output=True, text=True, check=False,
    )
    assert r_del.returncode == 0

    # Without origin/dev, fallback still scans the pushed local object.
    _git(repo, "update-ref", "-d", "refs/remotes/origin/dev")
    r_fallback = subprocess.run(
        [hook], cwd=repo, input=f"refs/heads/feat/dirty {dirty_sha} refs/heads/feat/dirty {zeros}\n",
        capture_output=True, text=True, check=False,
    )
    assert r_fallback.returncode == 1

    # Direct invocation with empty stdin propagates HEAD scan exit code (0 on clean, 1 on dirty).
    r_empty_clean = subprocess.run([hook], cwd=repo, input="", capture_output=True, text=True, check=False)
    assert r_empty_clean.returncode == 0
    _git(repo, "checkout", "feat/dirty")
    r_empty_dirty = subprocess.run([hook], cwd=repo, input="", capture_output=True, text=True, check=False)
    assert r_empty_dirty.returncode == 1

