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


def test_commit_email_and_range_history_modes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_repo(repo)
    (repo / "clean.py").write_text("# NERE-3147\nVALUE = 1\n", encoding="utf-8")
    _git(repo, "add", "clean.py")
    _git(repo, "commit", "-m", "Initial clean commit")
    base_sha = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    monkeypatch.setattr(guard, "_EMAIL_ALLOWLIST_CUTOFF_SHA", base_sha)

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
    (repo / "init.txt").write_text("seed\n", encoding="utf-8")
    _git(repo, "add", "init.txt")
    _git(repo, "commit", "-m", "Seed commit")
    cutoff_sha = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    guard_src = (ROOT / "scripts/public_leak_guard.py").read_text(encoding="utf-8")
    if hasattr(guard, "_EMAIL_ALLOWLIST_CUTOFF_SHA"):
        guard_src = guard_src.replace(guard._EMAIL_ALLOWLIST_CUTOFF_SHA, cutoff_sha, 1)
    (repo / "scripts/public_leak_guard.py").write_text(guard_src, encoding="utf-8")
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


def _commit_with_emails(
    repo: Path, filename: str, content: str, msg: str, *, author_email: str, committer_email: str
) -> str:
    (repo / filename).write_text(content, encoding="utf-8")
    _git(repo, "add", filename)
    env = {
        "PATH": subprocess.os.environ.get("PATH", ""),
        "GIT_AUTHOR_NAME": "GSX-Eis",
        "GIT_AUTHOR_EMAIL": author_email,
        "GIT_COMMITTER_NAME": "GSX-Eis",
        "GIT_COMMITTER_EMAIL": committer_email,
    }
    _git(repo, "commit", "-m", msg, env=env)
    return subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()


def _build_allowlist_fixture_repo(repo: Path) -> dict[str, str]:
    repo.mkdir()
    _init_repo(repo)
    good_author = "269427205+GSX-Eis@users.noreply.github.com"
    good_gh = "noreply@github.com"
    good_multica = "github@multica.ai"
    legacy_non_noreply = _j("legacy_owner", "@qq.example")

    main_sha = _commit_with_emails(
        repo, "base.py", "BASE = 1\n", "Base on main", author_email=good_author, committer_email=good_author
    )
    _git(repo, "branch", "main", main_sha)
    _git(repo, "checkout", "-b", "pre_merged_side", main_sha)
    pre_side_sha = _commit_with_emails(
        repo, "pre_side.py", "PRE = 1\n", "Pre-cutoff side", author_email=legacy_non_noreply, committer_email=good_gh
    )
    _git(repo, "checkout", "dev")
    _git(repo, "merge", "--no-ff", pre_side_sha, "-m", "Old merge before cutoff", env={
        "PATH": subprocess.os.environ.get("PATH", ""),
        "GIT_AUTHOR_NAME": "GSX-Eis", "GIT_AUTHOR_EMAIL": legacy_non_noreply,
        "GIT_COMMITTER_NAME": "GitHub", "GIT_COMMITTER_EMAIL": good_gh,
    })
    cutoff_sha = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    pr_ok = _commit_with_emails(
        repo, "ok.py", "OK = 1\n", "Post-cutoff compliant", author_email=good_author, committer_email=good_multica
    )
    return {
        "main_sha": main_sha, "cutoff_sha": cutoff_sha, "pr_ok": pr_ok,
        "good_author": good_author, "good_gh": good_gh,
    }


@pytest.fixture(scope="module")
def _allowlist_base_repo(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, str]]:
    repo = tmp_path_factory.mktemp("allowlist_base") / "repo"
    return repo, _build_allowlist_fixture_repo(repo)


def test_nere3265_commit_email_allowlist_pr_dev_main_and_single_sha(
    tmp_path: Path,
    _allowlist_base_repo: tuple[Path, dict[str, str]],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """NERE-3265 Decision #5 + CB-8: Scenarios 1-3 (PR base..head, dev->main across cutoff, new ref single SHA)."""
    import shutil

    assert guard._EMAIL_ALLOWLIST_CUTOFF_SHA == "e0aa37526fb11a194121869cc4a532841ac79378"
    bad_post_author = _j("secret_author", "@private-mail.example")
    bad_post_committer = _j("secret_committer", "@private-mail.example")

    base_repo, info = _allowlist_base_repo
    repo = tmp_path / "matrix_123"
    shutil.copytree(base_repo, repo)
    monkeypatch.setattr(guard, "_EMAIL_ALLOWLIST_CUTOFF_SHA", info["cutoff_sha"])

    # Scenario 1: PR base..head (compliant passes; bad author or bad committer blocked & redacted)
    assert guard.main(["--repo", str(repo), "--range", f"{info['cutoff_sha']}..{info['pr_ok']}", "--check-commits"]) == 0

    _git(repo, "checkout", "-b", "pr_bad_author", info["pr_ok"])
    pr_bad_a = _commit_with_emails(
        repo, "bad_a.py", "A = 1\n", "Bad author", author_email=bad_post_author, committer_email=info["good_author"]
    )
    capsys.readouterr()
    assert guard.main(["--repo", str(repo), "--range", f"{info['cutoff_sha']}..{pr_bad_a}", "--check-commits"]) == 1
    out_a = capsys.readouterr()
    assert bad_post_author not in (out_a.out + out_a.err) and "unapproved_commit_email" in out_a.err

    _git(repo, "checkout", "-b", "pr_bad_committer", info["pr_ok"])
    pr_bad_c = _commit_with_emails(
        repo, "bad_c.py", "C = 1\n", "Bad committer", author_email=info["good_author"], committer_email=bad_post_committer
    )
    capsys.readouterr()
    assert guard.main(["--repo", str(repo), "--range", f"{info['cutoff_sha']}..{pr_bad_c}", "--check-commits"]) == 1
    out_c = capsys.readouterr()
    assert bad_post_committer not in (out_c.out + out_c.err)

    # Scenario 2: dev -> main with pre-cutoff old merge (allowed) vs post-cutoff violation (blocked)
    assert guard.main(["--repo", str(repo), "--range", f"{info['main_sha']}..{info['pr_ok']}", "--check-commits"]) == 0
    assert guard.main(["--repo", str(repo), "--range", f"{info['main_sha']}..{pr_bad_a}", "--check-commits"]) == 1

    # Scenario 3: New ref single SHA (no '..')
    assert guard.main(["--repo", str(repo), "--range", info["pr_ok"], "--check-commits"]) == 0
    assert guard.main(["--repo", str(repo), "--range", pr_bad_a, "--check-commits"]) == 1


def test_nere3265_commit_email_allowlist_twoside_merge_unresolvable_and_dispatch(
    tmp_path: Path,
    _allowlist_base_repo: tuple[Path, dict[str, str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NERE-3265 Decision #5 + CB-8: Scenarios 4-6 (cross-cutoff side merge, unresolvable cutoff fail-closed, workflow_dispatch)."""
    import shutil

    bad_post_author = _j("secret_author", "@private-mail.example")
    base_repo, info = _allowlist_base_repo
    repo = tmp_path / "matrix_456"
    shutil.copytree(base_repo, repo)
    monkeypatch.setattr(guard, "_EMAIL_ALLOWLIST_CUTOFF_SHA", info["cutoff_sha"])

    # Scenario 4: Two-sided merge spanning cutoff — side branch forked before cutoff with unmerged bad commit
    _git(repo, "checkout", "-b", "unmerged_side", info["main_sha"])
    side_bad = _commit_with_emails(
        repo, "side_bad.py", "S = 1\n", "Side unmerged bad", author_email=bad_post_author, committer_email=info["good_author"]
    )
    _git(repo, "checkout", "-b", "merge_after_cutoff", info["pr_ok"])
    _git(repo, "merge", "--no-ff", side_bad, "-m", "Merge side after cutoff", env={
        "PATH": subprocess.os.environ.get("PATH", ""),
        "GIT_AUTHOR_NAME": "GSX-Eis", "GIT_AUTHOR_EMAIL": info["good_author"],
        "GIT_COMMITTER_NAME": "GitHub", "GIT_COMMITTER_EMAIL": info["good_gh"],
    })
    merged_sha = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    assert guard.main(["--repo", str(repo), "--range", f"{info['main_sha']}..{merged_sha}", "--check-commits"]) == 1

    # Scenario 5: Unresolvable cutoff SHA -> fail-closed (exit code 2)
    monkeypatch.setattr(guard, "_EMAIL_ALLOWLIST_CUTOFF_SHA", "deadbeef" * 5)
    assert guard.main(["--repo", str(repo), "--range", f"{info['cutoff_sha']}..{info['pr_ok']}", "--check-commits"]) == 2
    monkeypatch.setattr(guard, "_EMAIL_ALLOWLIST_CUTOFF_SHA", "")
    assert guard.main(["--repo", str(repo), "--check-commits"]) == 2

    # Scenario 6: workflow_dispatch without --range (HEAD ^cutoff + independent full blacklist)
    monkeypatch.setattr(guard, "_EMAIL_ALLOWLIST_CUTOFF_SHA", info["cutoff_sha"])
    _git(repo, "checkout", "dev")
    assert guard.main(["--repo", str(repo), "--check-commits"]) == 0
    _git(repo, "checkout", "merge_after_cutoff")
    assert guard.main(["--repo", str(repo), "--check-commits"]) == 1

    import re

    repo_bl = tmp_path / "blacklist_repo"
    repo_bl.mkdir()
    _init_repo(repo_bl)
    synthetic_blocked = "blocked.user@private-fixture.example"
    bl_sha = _commit_with_emails(
        repo_bl, "x.py", "X = 1\n", "Historical blacklist email",
        author_email=synthetic_blocked, committer_email=info["good_author"],
    )
    monkeypatch.setattr(guard, "_EMAIL_ALLOWLIST_CUTOFF_SHA", bl_sha)
    monkeypatch.setattr(
        guard,
        "_FORBIDDEN_EMAIL_PATTERNS",
        (("synthetic_blocked_email", re.compile(re.escape(synthetic_blocked), re.IGNORECASE)),),
    )
    assert guard.main(["--repo", str(repo_bl), "--check-commits"]) == 1


def _merge_with_identities(
    repo: Path,
    source_ref: str,
    msg: str,
    *,
    author_email: str,
    committer_name: str,
    committer_email: str,
) -> str:
    env = {
        "PATH": subprocess.os.environ.get("PATH", ""),
        "GIT_AUTHOR_NAME": "GSX-Eis",
        "GIT_AUTHOR_EMAIL": author_email,
        "GIT_COMMITTER_NAME": committer_name,
        "GIT_COMMITTER_EMAIL": committer_email,
    }
    _git(repo, "merge", "--no-ff", source_ref, "-m", msg, env=env)
    sha = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    parents = subprocess.check_output(["git", "-C", str(repo), "show", "-s", "--format=%P", sha], text=True).strip().split()
    assert len(parents) == 2
    return sha


def test_nere3280_github_merge_commit_author_exemption_and_boundaries(
    tmp_path: Path,
    _allowlist_base_repo: tuple[Path, dict[str, str]],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """NERE-3280: post-cutoff GitHub merge commits exempt author allowlist without weakening blacklist or non-GH checks."""
    import shutil

    base_repo, info = _allowlist_base_repo
    repo = tmp_path / "gh_merge_boundaries"
    shutil.copytree(base_repo, repo)
    monkeypatch.setattr(guard, "_EMAIL_ALLOWLIST_CUTOFF_SHA", info["cutoff_sha"])

    non_noreply_ok = _j("public_owner", "@non-noreply.example")
    forbidden_author = _j("ft1148", "137@gmail.com")

    # Clean feature branch commit (compliant author & committer)
    _git(repo, "checkout", "-b", "clean_feat", info["pr_ok"])
    clean_feat = _commit_with_emails(
        repo, "feat_clean.py", "F = 1\n", "Clean feat", author_email=info["good_author"], committer_email=info["good_author"]
    )

    # 1a. Post-cutoff GitHub merge commit with non-blacklisted non-noreply author passes
    _git(repo, "checkout", "-b", "gh_merge_ok", info["pr_ok"])
    gh_merge_ok = _merge_with_identities(
        repo, clean_feat, "Merge PR clean",
        author_email=non_noreply_ok, committer_name="GitHub", committer_email=info["good_gh"],
    )
    assert guard.main(["--repo", str(repo), "--range", f"{info['cutoff_sha']}..{gh_merge_ok}", "--check-commits"]) == 0
    assert guard.main(["--repo", str(repo), "--check-commits"]) == 0

    # 1b. Non-allowlisted ordinary code commit brought in by a GitHub merge commit is still blocked
    _git(repo, "checkout", "-b", "bad_feat", info["pr_ok"])
    bad_feat = _commit_with_emails(
        repo, "feat_bad.py", "B = 1\n", "Bad feat", author_email=non_noreply_ok, committer_email=info["good_author"]
    )
    _git(repo, "checkout", "-b", "gh_merge_bad_child", info["pr_ok"])
    gh_merge_bad_child = _merge_with_identities(
        repo, bad_feat, "Merge PR with bad child",
        author_email=non_noreply_ok, committer_name="GitHub", committer_email=info["good_gh"],
    )
    assert guard.main(["--repo", str(repo), "--range", f"{info['cutoff_sha']}..{gh_merge_bad_child}", "--check-commits"]) == 1

    # 2. GitHub merge commit whose author hits _FORBIDDEN_EMAIL_PATTERNS is still blocked (and redacted)
    _git(repo, "checkout", "-b", "gh_merge_blacklisted", info["pr_ok"])
    gh_merge_blacklisted = _merge_with_identities(
        repo, clean_feat, "Merge PR blacklisted author",
        author_email=forbidden_author, committer_name="GitHub", committer_email=info["good_gh"],
    )
    capsys.readouterr()
    assert guard.main(["--repo", str(repo), "--range", f"{info['cutoff_sha']}..{gh_merge_blacklisted}", "--check-commits"]) == 1
    captured = capsys.readouterr()
    assert "forbidden_private_email" in captured.err
    assert forbidden_author not in (captured.out + captured.err)

    # 3. Local merge commits (committer != GitHub <noreply@github.com>) with non-allowlisted author are blocked
    for branch, c_name, c_email in (
        ("local_merge_non_gh_email", "GSX-Eis", info["good_author"]),
        ("local_merge_wrong_committer_name", "GSX-Eis", info["good_gh"]),
    ):
        _git(repo, "checkout", "-b", branch, info["pr_ok"])
        local_merge = _merge_with_identities(
            repo, clean_feat, f"Local merge {branch}",
            author_email=non_noreply_ok, committer_name=c_name, committer_email=c_email,
        )
        assert guard.main(["--repo", str(repo), "--range", f"{info['cutoff_sha']}..{local_merge}", "--check-commits"]) == 1

    # 4. Single-parent commit with committer GitHub <noreply@github.com> and non-allowlisted author is blocked
    _git(repo, "checkout", "-b", "single_parent_gh_committer", info["pr_ok"])
    (repo / "web_edit.py").write_text("W = 1\n", encoding="utf-8")
    _git(repo, "add", "web_edit.py")
    _git(repo, "commit", "-m", "Single-parent web commit", env={
        "PATH": subprocess.os.environ.get("PATH", ""),
        "GIT_AUTHOR_NAME": "GSX-Eis",
        "GIT_AUTHOR_EMAIL": non_noreply_ok,
        "GIT_COMMITTER_NAME": "GitHub",
        "GIT_COMMITTER_EMAIL": info["good_gh"],
    })
    single_gh_sha = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    assert guard.main(["--repo", str(repo), "--range", f"{info['cutoff_sha']}..{single_gh_sha}", "--check-commits"]) == 1