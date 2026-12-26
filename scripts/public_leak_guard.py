#!/usr/bin/env python3
"""Zero-dependency public repository leak guard for local hooks and CI."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
from typing import Any


def _j(*parts: str) -> str:
    return "".join(parts)


# Assemble literals via _j so this file never triggers itself or gitleaks.
_LITERAL_SPECS: tuple[tuple[str, str, bool], ...] = (
    ("forbidden_path_users", _j("/", "Users", "/"), False),
    ("forbidden_path_volumes", _j("/", "Volumes", "/"), False),
    ("forbidden_path_home", _j("/", "home", "/"), False),
    ("forbidden_local_user", _j("shao", "xuan"), True),
    ("forbidden_external_disk", _j("Portable", "SSD"), True),
    ("forbidden_external_disk_quant", _j("Quant", "SSD"), True),
    ("forbidden_arb_data_repo", _j("arb-research-", "data"), True),
    ("forbidden_arb_harness_repo", _j("arb-research-", "harness"), True),
    ("forbidden_private_repo", _j("quantation_", "factor_database"), False),
    ("forbidden_release_repo", _j("quantation-", "public-release"), False),
    ("forbidden_owner_handle", _j("\u5927", "\u53e4"), False),
    ("forbidden_internal_doc", _j("DUCKDB_", "ONLY.md"), False),
    ("forbidden_private_strategies", _j("jq_", "strategies"), False),
    ("forbidden_promoted_dir", _j("factors/", "manager_promoted"), False),
    ("forbidden_private_email", _j("ft1148", "137@gmail.com"), True),
)
_PRIVATE_FACTOR_NAMES = (
    _j("VolumePeak", "CountFactor"), _j("Differential", "AutocorrFactor"), _j("HighOrder", "AutocorrFactor"),
)
_CONTENT_RULES: tuple[tuple[str, tuple[str, ...], re.Pattern[str], bool], ...] = tuple(
    (r, (t.lower() if ic else t,), re.compile(re.escape(t), re.IGNORECASE if ic else 0), ic)
    for r, t, ic in _LITERAL_SPECS
) + (
    ("forbidden_private_factor_snake", (_j("tm_auto_", "factor_"),), re.compile(r"\b" + _j("tm_auto_", "factor_") + r"\d"), False),
    ("forbidden_private_factor_camel", (_j("TmAuto", "Factor"),), re.compile(r"\b" + _j("TmAuto", "Factor") + r"\d"), False),
    ("forbidden_private_factor_name", _PRIVATE_FACTOR_NAMES, re.compile(r"\b(?:" + "|".join(_PRIVATE_FACTOR_NAMES) + r")\b"), False),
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
_EMAIL_ALLOWLIST_CUTOFF_SHA = "e0aa37526fb11a194121869cc4a532841ac79378"
_ALLOWED_COMMIT_EMAILS: frozenset[str] = frozenset({
    "269427205+gsx-eis@users.noreply.github.com",
    "noreply@github.com",
    "github@multica.ai",
})
# NERE-3280 (Option B2): SHA-256 of normalized approved merge-commit author email (no plaintext stored).
_ALLOWED_COMMIT_EMAIL_SHA256S: frozenset[str] = frozenset({
    "1af2b3de9a9ce21d613419bf3267fbe98e732e5d4c6940f554fff5e3485ab3b0",
})
_BOM_ENCODINGS = (
    (b"\x00\x00\xfe\xff", "utf-32"), (b"\xff\xfe\x00\x00", "utf-32"),
    (b"\xff\xfe", "utf-16"), (b"\xfe\xff", "utf-16"), (b"\xef\xbb\xbf", "utf-8-sig"),
)
_PATH_REDACT_PATTERNS = tuple(p for _, _, p, _ in _CONTENT_RULES) + tuple(p for _, p in _FORBIDDEN_EMAIL_PATTERNS)


@dataclass(frozen=True)
class Finding:
    location: str
    rule: str
    detail: str


def _safe_path(rel_path: str) -> str:
    norm = rel_path.replace("\\", "/")
    spans = [m.span() for pat in _PATH_REDACT_PATTERNS for m in pat.finditer(norm)]
    if not spans:
        return norm
    out, pos = [], 0
    for seg in norm.split("/"):
        end = pos + len(seg)
        out.append("<REDACTED>" if any(s < end and e > pos for s, e in spans) else seg)
        pos = end + 1
    return "/".join(out)


def _decode_text(raw: bytes) -> str | None:
    for bom, enc in _BOM_ENCODINGS:
        if raw.startswith(bom):
            return raw.decode(enc, errors="ignore")
    return None if b"\x00" in raw[:8192] else raw.decode("utf-8", errors="ignore")


def check_path(rel_path: str) -> list[Finding]:
    norm = rel_path.replace("\\", "/")
    safe, name = _safe_path(norm), PurePosixPath(norm).name
    low = name.lower()
    findings: list[Finding] = []
    if name == ".env" or (name.startswith(".env.") and name != ".env.example"):
        findings.append(Finding(safe, "forbidden_env_file", "environment file is blocked in public repo"))
    if low.endswith(_FORBIDDEN_SUFFIXES) or _DUCKDB_NAME_RE.search(low):
        findings.append(Finding(safe, "forbidden_file_extension", "blocked data or key artifact path"))
    findings.extend(Finding(safe, rule, "blocked pattern in tracked path") for rule, _, pat, _ in _CONTENT_RULES if pat.search(norm))
    return findings


def scan_bytes(location: str, raw: bytes) -> list[Finding]:
    text = _decode_text(raw)
    if text is None:
        return []
    lower = text.lower() if any(ic for _, _, _, ic in _CONTENT_RULES) else ""
    matched = [
        (rule, pat) for rule, anchors, pat, ic in _CONTENT_RULES
        if any(a in (lower if ic else text) for a in anchors) and pat.search(text)
    ]
    if not matched:
        return []
    safe_loc = _safe_path(location)
    return [
        Finding(f"{safe_loc}:{ln}", rule, "blocked content pattern matched")
        for ln, line in enumerate(text.splitlines(), 1) for rule, pat in matched if pat.search(line)
    ]


def _git(repo: Path, args: list[str], *, text: bool = True, check: bool = False) -> subprocess.CompletedProcess[Any]:
    proc = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=text, check=False)
    if check and proc.returncode != 0:
        raise RuntimeError((proc.stderr or "").strip() or f"git {' '.join(args)} failed ({proc.returncode})")
    return proc


def _scan_git_blob(repo: Path, spec: str, label: str) -> list[Finding]:
    blob = _git(repo, ["show", spec], text=False)
    return scan_bytes(label, blob.stdout) if blob.returncode == 0 else []


def scan_staged(repo: Path) -> list[Finding]:
    findings: list[Finding] = []
    for rel in filter(None, _git(repo, ["diff", "--cached", "--name-only", "-z", "--diff-filter=ACMR"], check=True).stdout.split("\0")):
        findings.extend(check_path(rel))
        findings.extend(_scan_git_blob(repo, f":{rel}", f"staged:{_safe_path(rel)}"))
    return findings


def scan_range(repo: Path, rev_range: str) -> list[Finding]:
    findings, seen = [], set()
    for sha in filter(None, _git(repo, ["rev-list", rev_range], check=True).stdout.splitlines()):
        parts = _git(repo, ["diff-tree", "--no-commit-id", "-r", "-m", "--first-parent", "--no-renames", "-z", "--diff-filter=ACMR", "--root", sha], check=True).stdout.split("\0")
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
                findings.extend(_scan_git_blob(repo, f"{sha}:{rel}", f"{sha[:12]}:{_safe_path(rel)}"))
    return findings


def scan_all_tracked(repo: Path) -> list[Finding]:
    findings: list[Finding] = []
    for rel in filter(None, _git(repo, ["ls-files", "-z"], check=True).stdout.split("\0")):
        findings.extend(check_path(rel))
        path = repo / rel
        if path.is_symlink():
            findings.extend(scan_bytes(_safe_path(rel), os.readlink(path).encode("utf-8", errors="ignore")))
        elif path.is_file():
            findings.extend(scan_bytes(_safe_path(rel), path.read_bytes()))
    return findings


def _resolve_allowlist_cutoff(repo: Path) -> str:
    cutoff = _EMAIL_ALLOWLIST_CUTOFF_SHA.strip()
    if not cutoff or cutoff.startswith("-"):
        raise RuntimeError("invalid email allowlist cutoff commit")
    proc = _git(repo, ["rev-parse", "--verify", "--quiet", f"{cutoff}^{{commit}}"])
    resolved = (proc.stdout or "").strip()
    if proc.returncode != 0 or not resolved:
        raise RuntimeError(f"cannot resolve email allowlist cutoff commit '{cutoff}'")
    return resolved


def _is_approved_commit_email(email: str) -> bool:
    norm = email.strip().lower()
    return (
        norm in _ALLOWED_COMMIT_EMAILS
        or hashlib.sha256(norm.encode("utf-8")).hexdigest() in _ALLOWED_COMMIT_EMAIL_SHA256S
    )


def check_commit_emails(repo: Path, rev_spec: str | None) -> list[Finding]:
    target = rev_spec or ("HEAD" if _git(repo, ["rev-parse", "--verify", "--quiet", "HEAD"]).returncode == 0 else None)
    if target is None:
        return []
    if target.startswith("-"):
        raise RuntimeError(f"invalid commit range '{target}'")
    findings: list[Finding] = []
    for line in filter(None, _git(repo, ["log", "--format=%H%x1f%ae%x1f%ce", target], check=True).stdout.splitlines()):
        sha, author_email, committer_email = (line.split("\x1f") + ["", ""])[:3]
        for role, email in (("author", author_email), ("committer", committer_email)):
            findings.extend(Finding(f"commit:{sha[:12]}", r, f"blocked {role} email") for r, p in _FORBIDDEN_EMAIL_PATTERNS if p.search(email))
    cutoff_sha = _resolve_allowlist_cutoff(repo)
    for line in filter(None, _git(repo, ["log", "--format=%H%x1f%ae%x1f%ce", target, f"^{cutoff_sha}"], check=True).stdout.splitlines()):
        sha, author_email, committer_email = (line.split("\x1f") + ["", ""])[:3]
        for role, email in (("author", author_email), ("committer", committer_email)):
            if not _is_approved_commit_email(email):
                findings.append(
                    Finding(f"commit:{sha[:12]}", "unapproved_commit_email", f"unapproved {role} email (not in noreply allowlist)")
                )
    return findings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Guard public repository against private paths, factors, and secrets.")
    parser.add_argument("--repo", default=".")
    for flag in ("--staged", "--all-tracked", "--check-commits"):
        parser.add_argument(flag, action="store_true")
    parser.add_argument("--range", dest="rev_range", default=None)
    args = parser.parse_args(argv)
    if not (args.staged or args.rev_range or args.all_tracked or args.check_commits):
        args.staged = True
    repo, findings = Path(args.repo).resolve(), []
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
    for item in findings:
        print(f"[BLOCKED] {item.location} ({item.rule}): {item.detail}", file=sys.stderr)
    if findings:
        print(f"public_leak_guard FAILED: {len(findings)} violation(s) found.", file=sys.stderr)
        return 1
    print("public_leak_guard PASSED: 0 violations.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
