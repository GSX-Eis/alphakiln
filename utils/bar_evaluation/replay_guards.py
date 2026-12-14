"""Historical source and Git-boundary replay guards for interval validation."""
from __future__ import annotations

from pathlib import Path
import re
import subprocess


# Populate at first v2 registration with the reviewed 0-domain source SHA.
_PRE_REGISTRATION_BOOTSTRAP_V2_CODE_VERSIONS: frozenset[str] = frozenset((
    "1f062ecd1a1bcc6518e22c97779e704674487be7",
    "8f84c483abec9a117af50c3dfff355157875b74a",
))


# Reviewed source snapshots from before the extended domain entered the registry.
_PRE_REGISTRATION_HAC_BASE = "8ff43272ca14df94c52f2d0a872059a49d43ca05"
_PRE_REGISTRATION_HAC_TIPS = (
    "e77b42e2300a71a361d3d78c9e0539cb5726d9ac",  # Parent of the registration commit.
    "1dea3770556898d52e6028ed355f7a64ff3c91ea",  # EV-1b integration.
)


# Last integrated source snapshots before registered the empirical default
# (dda33940^1 and the S2b-2 frozen baseline).
_PRE_EMPIRICAL_TIPS = (
    "f64b32e88fcf8898ad380c6cda1909ce759223d0",
    "bafdf13867851147754f78f7e65e68ce55390c34",
)


# Last integrated source snapshots before certified alpha=0.01 for
# cs_hac_adaptive_v1_large_sample (master 9b4cec3d, base_sha aebe0ba8,
# fcfd08c9, and ^1 6ff44b2b).
_PRE_ALPHA001_TIPS = (
    "9b4cec3df0530e6ff2d4fb11a4cebf0b89127f28",
    "aebe0ba818cc00d259e56ea1aad8407ed21d133b",
    "fcfd08c9732a161327a7e9b803b7654e70fc503d",
    "6ff44b2bb24862630efff712c80bbbe5fe9e7f29",
)


# Public distributions identify pre-mid-sample artifacts by package version (<= 0.4.1).
_PRE_MID_SAMPLE_TIPS: tuple[str, ...] = ()
_MID_SAMPLE_INTRODUCED_COMMIT = ""
_MID_SAMPLE_CALIBRATION_PATH = "backtest_and_analysis/evaluation/calibration.py"
_MID_SAMPLE_MANIFEST_PATH = "backtest_and_analysis/evaluation/calibration_data/cs_hac_adaptive_v1_mid_sample.json"


def _repo_git_cmd() -> list[str] | None:
    root = Path(__file__).resolve().parents[2]
    if not (root / ".git").exists():
        return None
    return ["git", "--no-replace-objects", "-C", str(root)]


def _source_at_or_before(code_version: str, tips: tuple[str, ...]) -> bool:
    if re.fullmatch(r"[0-9a-f]{40}", code_version) is None or not tips:
        return False
    if code_version in tips:
        return True
    git = _repo_git_cmd()
    if git is None:
        return False
    try:
        kind = subprocess.run([*git, "cat-file", "-t", code_version], capture_output=True, timeout=5)
        return kind.returncode == 0 and kind.stdout.strip() == b"commit" and any(
            subprocess.run([*git, "merge-base", "--is-ancestor", code_version, tip],
                           capture_output=True, timeout=5).returncode == 0
            for tip in tips
        )
    except (OSError, subprocess.TimeoutExpired):
        return False


def _source_lacks_mid_sample_in_git(code_version: str) -> bool:
    """Fail-closed Git tree boundary check for concurrent pre-mid-sample commits.

    Uncached intentionally so tests monkeypatching ``Path.exists`` or tip lists
    observe live repository checks.
    """
    if re.fullmatch(r"[0-9a-f]{40}", code_version) is None:
        return False
    git = _repo_git_cmd()
    if git is None:
        return False
    try:
        kind = subprocess.run([*git, "cat-file", "-t", code_version], capture_output=True, timeout=5)
        if kind.returncode != 0 or kind.stdout.strip() != b"commit":
            return False
        intro = subprocess.run([*git, "cat-file", "-t", _MID_SAMPLE_INTRODUCED_COMMIT], capture_output=True, timeout=5)
        if intro.returncode == 0 and intro.stdout.strip() == b"commit":
            anc = subprocess.run(
                [*git, "merge-base", "--is-ancestor", _MID_SAMPLE_INTRODUCED_COMMIT, code_version],
                capture_output=True, timeout=5,
            )
            if anc.returncode != 1:
                return False
        tree = subprocess.run(
            [*git, "ls-tree", code_version, "--", _MID_SAMPLE_CALIBRATION_PATH, _MID_SAMPLE_MANIFEST_PATH],
            capture_output=True, timeout=5,
        )
        if tree.returncode != 0:
            return False
        cal_blob_sha: str | None = None
        for line in tree.stdout.splitlines():
            meta, sep, path_bytes = line.partition(b"\t")
            parts = meta.split() if sep else ()
            if len(parts) != 3:
                return False
            mode, obj_type, obj_sha = parts
            path = path_bytes.decode("utf-8", errors="strict")
            if path == _MID_SAMPLE_MANIFEST_PATH:
                return False
            if path == _MID_SAMPLE_CALIBRATION_PATH:
                if obj_type != b"blob" or mode not in (b"100644", b"100755"):
                    return False
                cal_blob_sha = obj_sha.decode("ascii", errors="strict")
        if cal_blob_sha is None:
            return False
        blob = subprocess.run([*git, "cat-file", "blob", cal_blob_sha], capture_output=True, timeout=5)
        if blob.returncode != 0:
            return False
        return (
            b"def evaluate_interval_usability(" in blob.stdout
            and b"CS_HAC_MID_SAMPLE_REPORT" not in blob.stdout
            and b"cs_hac_adaptive_v1_mid_sample.json" not in blob.stdout
        )
    except (OSError, subprocess.TimeoutExpired, UnicodeDecodeError):
        return False


def _pre_package_version(code_version: str, max_version: tuple[int, int, int]) -> bool:
    match = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)", code_version)
    if match is None:
        return False
    parsed = tuple(int(part) for part in match.groups())
    return (0, 0, 0) < parsed <= max_version


def _pre_registration_hac_source(code_version: str, source: str | None) -> bool:
    return source in (None, "git") and (
        code_version == _PRE_REGISTRATION_HAC_BASE
        or _source_at_or_before(code_version, _PRE_REGISTRATION_HAC_TIPS)
    )


def _pre_empirical_source(code_version: str, source: str | None) -> bool:
    # Archive publishers may provide a clean SHA via QUANTATION_CODE_VERSION.
    # Without Git history, only the explicitly frozen tips are identifiable.
    return source in (None, "git", "env") and _source_at_or_before(code_version, _PRE_EMPIRICAL_TIPS)


def _pre_alpha001_source(code_version: str, source: str | None) -> bool:
    if source == "package":
        return _pre_package_version(code_version, (0, 3, 1))
    return source in (None, "git", "env") and _source_at_or_before(code_version, _PRE_ALPHA001_TIPS)


def _pre_mid_sample_source(
    code_version: str,
    source: str | None,
    *,
    tips: tuple[str, ...] = _PRE_MID_SAMPLE_TIPS,
) -> bool:
    if source == "package":
        return _pre_package_version(code_version, (0, 4, 1))
    return source in (None, "git", "env") and (
        _source_at_or_before(code_version, tips)
        or _source_lacks_mid_sample_in_git(code_version)
    )
