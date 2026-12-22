#!/usr/bin/env python3
"""Zero-dependency public repository leak guard for local hooks and CI."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
from typing import Any


def _j(*parts: str) -> str:
    return "".join(parts)


def _lit(rule: str, token: str, *, icase: bool = False) -> tuple[str, tuple[str, ...], re.Pattern[str], bool]:
    anchor = token.lower() if icase else token
    return (rule, (anchor,), re.compile(re.escape(token), re.IGNORECASE if icase else 0), icase)


# Assemble literals via _j so this file never triggers itself or gitleaks.
_CONTENT_RULES: tuple[tuple[str, tuple[str, ...], re.Pattern[str], bool], ...] = (
    _lit("forbidden_path_users", _j("/", "Users", "/")),
    _lit("forbidden_path_volumes", _j("/", "Volumes", "/")),
    _lit("forbidden_path_home", _j("/", "home", "/")),
    _lit("forbidden_local_user", _j("shao", "xuan"), icase=True),
    _lit("forbidden_external_disk", _j("Portable", "SSD"), icase=True),
    _lit("forbidden_private_repo", _j("quantation_", "factor_database")),
    _lit("forbidden_release_repo", _j("quantation-", "public-release")),
    _lit("forbidden_owner_handle", _j("\u5927", "\u53e4")),
    _lit("forbidden_internal_doc", _j("DUCKDB_", "ONLY.md")),
    _lit("forbidden_private_strategies", _j("jq_", "strategies")),
    ("forbidden_private_factor_snake", (_j("tm_auto_", "factor_"),), re.compile(r"\b" + _j("tm_auto_", "factor_") + r"\d"), False),
    ("forbidden_private_factor_camel", (_j("TmAuto", "Factor"),), re.compile(r"\b" + _j("TmAuto", "Factor") + r"\d"), False),
    _lit("forbidden_promoted_dir", _j("factors/", "manager_promoted")),
    (
        "forbidden_private_factor_name",
        (_j("VolumePeak", "CountFactor"), _j("Differential", "AutocorrFactor"), _j("HighOrder", "AutocorrFactor")),
        re.compile(r"\b(?:" + "|".join((_j("VolumePeak", "CountFactor"), _j("Differential", "AutocorrFactor"), _j("HighOrder", "AutocorrFactor"))) + r")\b"),
        False,
    ),
    _lit("forbidden_private_email", _j("ft1148", "137@gmail.com"), icase=True),
    ("private_key_header", (_j("-----BE", "GIN"),), re.compile(_j("-----BE", "GIN") + r"[^\n]{0,40}" + _j("PRIVATE ", "KEY")), False),
    ("token_github", tuple(_j("gh", c, "_") for c in "pousr"), re.compile(r"(?<![A-Za-z0-9_])" + _j("gh", "[pousr]_") + r"[A-Za-z0-9_]{20,}\b"), False),
    ("token_github_pat", (_j("github_", "pat_"),), re.compile(r"(?<![A-Za-z0-9_])" + _j("github_", "pat_") + r"[A-Za-z0-9_]{20,}\b"), False),
    ("token_linear", (_j("lin_", "api_"),), re.compile(r"(?<![A-Za-z0-9_])" + _j("lin_", "api_") + r"[A-Za-z0-9_-]{20,}\b"), False),
    ("token_sk", (_j("sk", "-"),), re.compile(r"(?<![A-Za-z0-9_-])" + _j("sk", "-") + r"[A-Za-z0-9_-]{20,}\b"), False),
    ("token_aws", (_j("AK", "IA"),), re.compile(r"\b" + _j("AK", "IA") + r"[0-9A-Z]{16}\b"), False),
    ("token_google", (_j("AI", "za"),), re.compile(r"\b" + _j("AI", "za") + r"[0-9A-Za-z_-]{35}\b"), False),
)
_FORBIDDEN_SUFFIXES = (".pem", ".key", ".parquet", ".joblib", ".pkl")
_DUCKDB_NAME_RE = re.compile(r"\.duckdb[^/]*$", re.IGNORECASE)
_FORBIDDEN_EMAIL_PATTERNS = (
    ("forbidden_private_email", re.compile(re.escape(_j("ft1148", "137")), re.IGNORECASE)),
    ("forbidden_local_user_email", re.compile(re.escape(_j("shao", "xuan")), re.IGNORECASE)),
)


@dataclass(frozen=True)
class Finding:
    location: str
    rule: str
    detail: str


def check_path(rel_path: str) -> list[Finding]:
    norm = rel_path.replace("\\", "/")
    name = PurePosixPath(norm).name
    low = name.lower()
    findings: list[Finding] = []
    if name == ".env" or (name.startswith(".env.") and name != ".env.example"):
        findings.append(Finding(norm, "forbidden_env_file", "environment file is blocked in public repo"))
    if low.endswith(_FORBIDDEN_SUFFIXES) or _DUCKDB_NAME_RE.search(low):
        findings.append(Finding(norm, "forbidden_file_extension", "blocked data or key artifact path"))
    for rule, _, pattern, _ in _CONTENT_RULES:
        if pattern.search(norm):
            findings.append(Finding(norm, rule, "blocked pattern in tracked path"))
    return findings


def scan_bytes(location: str, raw: bytes) -> list[Finding]:
    if b"\x00" in raw[:8192]:
        return []
    text = raw.decode("utf-8", errors="ignore")
    lower: str | None = None
    matched: list[tuple[str, re.Pattern[str]]] = []
    for rule, anchors, pattern, icase in _CONTENT_RULES:
        if icase and lower is None:
            lower = text.lower()
        hay = lower if icase else text
        if any(a in hay for a in anchors) and pattern.search(text):
            matched.append((rule, pattern))
    if not matched:
        return []
    return [
        Finding(f"{location}:{lineno}", rule, "blocked content pattern matched")
        for lineno, line in enumerate(text.splitlines(), 1)
        for rule, pattern in matched
        if pattern.search(line)
    ]


def _git(repo: Path, args: list[str], *, text: bool = True) -> subprocess.CompletedProcess[Any]:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=text, check=False)


def _git_checked(repo: Path, args: list[str]) -> str:
    proc = _git(repo, args, text=True)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or f"git {' '.join(args)} failed ({proc.returncode})")
    return proc.stdout


def scan_staged(repo: Path) -> list[Finding]:
    out = _git_checked(repo, ["diff", "--cached", "--name-only", "-z", "--diff-filter=ACMR"])
    findings: list[Finding] = []
    for rel in filter(None, out.split("\0")):
        findings.extend(check_path(rel))
        blob = _git(repo, ["show", f":{rel}"], text=False)
        if blob.returncode == 0:
            findings.extend(scan_bytes(f"staged:{rel}", blob.stdout))
    return findings


def scan_range(repo: Path, rev_range: str) -> list[Finding]:
    findings: list[Finding] = []
    seen: set[tuple[str, str]] = set()
    for sha in filter(None, _git_checked(repo, ["rev-list", rev_range]).splitlines()):
        raw = _git_checked(
            repo,
            ["diff-tree", "--no-commit-id", "-r", "-m", "--first-parent", "--no-renames", "-z", "--diff-filter=ACMR", "--root", sha],
        )
        parts = raw.split("\0")
        for idx in range(0, len(parts) - 1, 2):
            meta, rel = parts[idx], parts[idx + 1]
            if not meta or not rel:
                continue
            fields = meta.split()
            mode, blob_sha = (fields[1], fields[3]) if len(fields) >= 4 else ("", "")
            if (rel, blob_sha) in seen:
                continue
            seen.add((rel, blob_sha))
            findings.extend(check_path(rel))
            if mode != "160000":
                blob = _git(repo, ["show", f"{sha}:{rel}"], text=False)
                if blob.returncode == 0:
                    findings.extend(scan_bytes(f"{sha[:12]}:{rel}", blob.stdout))
    return findings


def scan_all_tracked(repo: Path) -> list[Finding]:
    findings: list[Finding] = []
    for rel in filter(None, _git_checked(repo, ["ls-files", "-z"]).split("\0")):
        findings.extend(check_path(rel))
        path = repo / rel
        if path.is_symlink():
            findings.extend(scan_bytes(rel, os.readlink(path).encode("utf-8", errors="ignore")))
        elif path.is_file():
            findings.extend(scan_bytes(rel, path.read_bytes()))
    return findings


def check_commit_emails(repo: Path, rev_spec: str | None) -> list[Finding]:
    target = rev_spec
    if target is None:
        if _git(repo, ["rev-parse", "--verify", "--quiet", "HEAD"]).returncode != 0:
            return []
        target = "HEAD"
    findings: list[Finding] = []
    for line in filter(None, _git_checked(repo, ["log", "--format=%H%x1f%ae%x1f%ce", target]).splitlines()):
        sha, author_email, committer_email = (line.split("\x1f") + ["", ""])[:3]
        for role, email in (("author", author_email), ("committer", committer_email)):
            for rule, pattern in _FORBIDDEN_EMAIL_PATTERNS:
                if pattern.search(email):
                    findings.append(Finding(f"commit:{sha[:12]}", rule, f"blocked {role} email"))
    return findings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Guard public repository against private paths, factors, and secrets.")
    parser.add_argument("--repo", default=".")
    parser.add_argument("--staged", action="store_true")
    parser.add_argument("--range", dest="rev_range", default=None)
    parser.add_argument("--all-tracked", action="store_true")
    parser.add_argument("--check-commits", action="store_true")
    args = parser.parse_args(argv)
    if not (args.staged or args.rev_range or args.all_tracked or args.check_commits):
        args.staged = True
    repo = Path(args.repo).resolve()

    findings: list[Finding] = []
    try:
        if args.staged:
            findings.extend(scan_staged(repo))
        if args.rev_range:
            findings.extend(scan_range(repo, args.rev_range))
        if args.all_tracked:
            findings.extend(scan_all_tracked(repo))
        if args.check_commits:
            findings.extend(check_commit_emails(repo, args.rev_range))
    except RuntimeError as exc:
        print(f"public_leak_guard error: {exc}", file=sys.stderr)
        return 2

    if findings:
        for item in findings:
            print(f"[BLOCKED] {item.location} ({item.rule}): {item.detail}", file=sys.stderr)
        print(f"public_leak_guard FAILED: {len(findings)} violation(s) found.", file=sys.stderr)
        return 1
    print("public_leak_guard PASSED: 0 violations.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
