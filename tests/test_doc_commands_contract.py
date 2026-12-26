"""Automated contract tests locking CLI command counts, README tables, and authoritative docs."""
from __future__ import annotations

import argparse
from pathlib import Path
import re

import pytest

from tools.agent_harness.parser import build_parser as build_harness_parser
from tools import demo_cli


REPO_ROOT = Path(__file__).resolve().parents[1]
README_FILES = ("README.md", "README.zh-CN.md", "README.pypi.md")
AUTHORITATIVE_DOCS = (
    "AGENTS.md",
    "docs/PUBLIC_SCOPE.md",
    "docs/PUBLIC_SCOPE.zh-CN.md",
    "docs/JOINQUANT.md",
    "docs/JOINQUANT.zh-CN.md",
    "docs/CONFIG.md",
    "docs/CONFIG.zh-CN.md",
    "docs/CUSTOM_MARKET_AND_DEPLOY_GUIDE.md",
    "docs/CUSTOM_MARKET_AND_DEPLOY_GUIDE.en.md",
    "docs/EVAL_POLICY.md",
    "docs/EVAL_POLICY.zh-CN.md",
    "docs/evaluation_engine/calibration_and_benchmarks.md",
)

_MD_LINK_RE = re.compile(r"\[[^\]]*\]\(([^)]+)\)")


def _harness_subcommands() -> set[str]:
    parser = build_harness_parser(load_remote_defaults=False)
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            return set(action.choices.keys())
    raise AssertionError("Harness parser has no subparsers")


def _public_cli_subcommands() -> set[str]:
    captured: list[argparse.ArgumentParser] = []
    orig_parse_args = demo_cli.JsonArgumentParser.parse_args

    def _capture(self, *args, **kwargs):
        captured.append(self)
        raise SystemExit(0)

    demo_cli.JsonArgumentParser.parse_args = _capture  # type: ignore[method-assign]
    try:
        try:
            demo_cli._parse_args(["--help"])
        except SystemExit:
            pass
    finally:
        demo_cli.JsonArgumentParser.parse_args = orig_parse_args  # type: ignore[method-assign]

    assert captured, "Failed to capture demo_cli parser"
    for action in captured[0]._actions:
        if isinstance(action, argparse._SubParsersAction):
            return set(action.choices.keys())
    raise AssertionError("demo_cli parser has no subparsers")


def _extract_harness_table_commands(readme_text: str) -> set[str]:
    lines = readme_text.splitlines()
    in_table = False
    commands: set[str] = set()
    for line in lines:
        stripped = line.strip()
        if not in_table:
            if stripped in ("| Group | Commands |", "| 分组 | 子命令 |"):
                in_table = True
            continue
        if not stripped.startswith("|"):
            break
        if stripped.startswith("| ---"):
            continue
        parts = [p.strip() for p in stripped.strip("|").split("|")]
        if len(parts) < 2:
            continue
        cell = parts[1]
        # Strip parenthesized sub-action notes like (`init` / `adopt` / `show` / `migrate-profile`).
        cleaned = re.sub(r"\([^)]*\)|（[^）]*）", "", cell)
        for token in re.findall(r"`([^`]+)`", cleaned):
            commands.add(token.strip())
    return commands


@pytest.mark.parametrize("readme_name", README_FILES)
def test_readme_harness_subcommand_count_and_table_match_parser(readme_name: str) -> None:
    expected = _harness_subcommands()
    expected_count = len(expected)
    text = (REPO_ROOT / readme_name).read_text(encoding="utf-8")

    # 1. Check prose & summary counts.
    if readme_name.endswith(".zh-CN.md"):
        prose_match = re.search(r"tools\.agent_harness\.cli`）\*\*：(\d+)\s*个子命令", text)
        summary_match = re.search(r"完整\s*Harness\s*后端\s*(\d+)\s*个子命令", text)
    else:
        prose_match = re.search(r"tools\.agent_harness\.cli`\)\*\*:\s*(\d+)\s*subcommands", text)
        summary_match = re.search(r"Full Harness CLI command reference\s*\((\d+)\s*commands\)", text)

    assert prose_match is not None, f"{readme_name}: missing Harness subcommand count in prose"
    assert summary_match is not None, f"{readme_name}: missing Harness subcommand count in <summary>"
    assert int(prose_match.group(1)) == expected_count, (
        f"{readme_name}: prose declares {prose_match.group(1)} subcommands, parser has {expected_count}"
    )
    assert int(summary_match.group(1)) == expected_count, (
        f"{readme_name}: summary declares {summary_match.group(1)} commands, parser has {expected_count}"
    )

    # 2. Check exact command set in the reference table.
    documented = _extract_harness_table_commands(text)
    assert documented == expected, (
        f"{readme_name}: table mismatch; missing={sorted(expected - documented)}, "
        f"extra={sorted(documented - expected)}"
    )

    # 3. Check public CLI command count and unified dashboard default port 8765.
    public_count = len(_public_cli_subcommands())
    if readme_name.endswith(".zh-CN.md"):
        cli_match = re.search(r"公开 Agent CLI（`alphakiln`）\*\*：(\d+)\s*个高频命令", text)
    else:
        cli_match = re.search(r"Public agent CLI \(`alphakiln`\)\*\*:\s*(\d+)\s*focused commands", text)
    assert cli_match is not None, f"{readme_name}: missing public alphakiln command count"
    assert int(cli_match.group(1)) == public_count
    assert "127.0.0.1:8765" in text and "127.0.0.1:8501" not in text


@pytest.mark.parametrize("doc_rel", AUTHORITATIVE_DOCS)
def test_authoritative_docs_have_no_stale_references_or_broken_relative_links(doc_rel: str) -> None:
    doc_path = REPO_ROOT / doc_rel
    text = doc_path.read_text(encoding="utf-8")

    forbidden_tokens = (
        "scripts.build_jq_strategy",
        "scripts/alignment",
        "cs_hac_adaptive_v1_generalized.json",
        "legacy-viz",
        "127.0.0.1:8501",
    )
    for token in forbidden_tokens:
        assert token not in text, f"{doc_rel}: stale reference {token!r} still present"

    broken: list[str] = []
    for target in _MD_LINK_RE.findall(text):
        if target.startswith(("http://", "https://", "mailto:", "#")):
            continue
        rel_target = target.split("#", 1)[0].strip()
        if rel_target and not (doc_path.parent / rel_target).exists():
            broken.append(target)
    assert not broken, f"{doc_rel}: broken relative links: {broken}"


def test_ci_and_publish_workflow_engineering_contracts() -> None:
    ci_text = (REPO_ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    assert "python3 -m tools.ci_shard_selector" in ci_text
    assert ci_text.count("--durations=20") >= 2
    assert re.search(r"install --no-save playwright@\d+\.\d+\.\d+", ci_text), (
        "ci.yml must pin playwright to an exact semver version"
    )
    assert "def partition_shards(" not in ci_text, "Inline shard script should be extracted to tools/ci_shard_selector.py"

    publish_text = (REPO_ROOT / ".github/workflows/publish.yml").read_text(encoding="utf-8")
    assert "actions/upload-artifact@v7" in publish_text
    assert "actions/download-artifact@v8" in publish_text
    assert "actions/upload-artifact@v4" not in publish_text
    assert "actions/download-artifact@v4" not in publish_text


def test_time_series_and_calendar_doc_public_entry_contracts() -> None:
    """NERE-3285 (CB-G2-4): public minute evaluation, DB migration, and calendar_hash docs match live symbols."""
    from backtest_and_analysis.bar_evaluation import migrate_bar_evaluation_db
    from backtest_and_analysis.time_series import evaluate_bar_factor

    assert callable(evaluate_bar_factor)
    assert callable(migrate_bar_evaluation_db)

    for rel in (
        "docs/time_series_contract/factor_base_and_pit.md",
        "docs/time_series_contract/factor_base_and_pit.en.md",
    ):
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "from backtest_and_analysis.time_series import evaluate_bar_factor" in text, rel
        assert "evaluate_bar_factor(factor, n_quantiles=5)" in text, rel
        assert "factor.evaluate_bar_factor(n_quantiles=5)" not in text, rel

    for rel in (
        "docs/time_series_contract/evaluation_cli_and_results_db.md",
        "docs/time_series_contract/evaluation_cli_and_results_db.en.md",
    ):
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "from backtest_and_analysis.bar_evaluation import migrate_bar_evaluation_db" in text, rel
        assert "utils.bar_evaluation" not in text, rel
        assert "utils.bar_evaluation_store" not in text, rel

    for rel in ("docs/TRADING_CALENDAR.md", "docs/TRADING_CALENDAR.en.md"):
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "tzdata" not in text, rel
        assert "preserve Stage 2 identities" not in text, rel
        assert "保持阶段 2 身份" not in text, rel
