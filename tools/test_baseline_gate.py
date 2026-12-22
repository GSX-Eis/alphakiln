"""Validate independent pytest evidence against an exact failure baseline."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, TypedDict

from utils.local_outputs import write_json

SCHEMA = "baseline_failures.v1"
REPO = "alphakiln"
COLLECT_OPTION = "--quant-baseline-collect"
RESULTS_OPTION = "--quant-baseline-results"
OUTCOME_PRIORITY = {name: rank for rank, name in enumerate(
    ("passed", "skipped", "xfailed", "xpassed", "failed", "error")
)}
FAILURES = frozenset({"failed", "error"})


class Entry(TypedDict):
    outcome: str
    reason: str
    issue: str


def set_sha256(entries: Mapping[str, Entry]) -> str:
    pairs = [[node, entry["outcome"]] for node, entry in sorted(entries.items())]
    return hashlib.sha256(json.dumps(pairs, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _load_json(raw: str | bytes) -> Any:
    def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate JSON key: {key!r}")
            result[key] = value
        return result

    return json.loads(raw, object_pairs_hook=unique)


def node_file(node: str) -> str:
    return node.partition("::")[0]


def _valid_node(node: Any) -> bool:
    if not isinstance(node, str):
        return False
    file, separator, name = node.partition("::")
    path = PurePosixPath(file)
    return bool(separator and name and file and path.as_posix() == file and not path.is_absolute()
                and file != "." and ".." not in path.parts)


def _metadata(value: Any, node: str) -> tuple[str, str]:
    if isinstance(value, dict):
        reason, issue = value.get("reason"), value.get("issue")
        if isinstance(reason, str) and reason.strip() and isinstance(issue, str) and issue.strip():
            return reason, issue
    raise ValueError(f"Baseline metadata for {node!r} needs nonempty reason and issue strings")


@dataclass(frozen=True)
class Baseline:
    baseline_commit: str
    entries: dict[str, Entry]

    @classmethod
    def load(cls, path: Path) -> Baseline:
        data = _load_json(path.read_bytes())
        if not isinstance(data, dict) or data.get("schema_version") != SCHEMA or data.get("repo") != REPO:
            raise ValueError(f"{path}: expected schema {SCHEMA} and repo {REPO}")
        commit, entries = data.get("baseline_commit"), data.get("entries")
        if not isinstance(commit, str) or not re.fullmatch(r"[a-f0-9]{40}", commit):
            raise ValueError(f"{path}: baseline_commit must be a full Git commit SHA")
        if not isinstance(entries, dict):
            raise ValueError(f"{path}: entries must be a JSON object")
        for node, entry in entries.items():
            if not _valid_node(node):
                raise ValueError(f"{path}: invalid test node ID {node!r}")
            _metadata(entry, node)
            if entry.get("outcome") not in ("failed", "error"):
                raise ValueError(f"{path}: invalid failure outcome for {node!r}")
        expected_hash = set_sha256(entries)
        if data.get("set_sha256") != expected_hash:
            raise ValueError(f"{path}: set_sha256 mismatch (computed {expected_hash})")
        return cls(commit, entries)

    def write(self, path: Path) -> None:
        write_json(path, {
            "schema_version": SCHEMA, "repo": REPO, "baseline_commit": self.baseline_commit,
            "entries": dict(sorted(self.entries.items())), "set_sha256": set_sha256(self.entries),
        })


def parse_expected(raw: str | bytes) -> set[str]:
    data = _load_json(raw)
    if not isinstance(data, list) or not all(map(_valid_node, data)):
        raise ValueError("Invalid pytest expected node ID manifest")
    return set(data)


def parse_outcomes(raw: str | bytes) -> dict[str, str]:
    data = _load_json(raw)
    if not isinstance(data, dict) or any(
        not _valid_node(node) or not isinstance(outcome, str) or outcome not in OUTCOME_PRIORITY
        for node, outcome in data.items()
    ):
        raise ValueError("Invalid pytest node ID outcome report")
    return data


def merge_outcome(outcomes: dict[str, str], node: str, outcome: str) -> None:
    if node not in outcomes or OUTCOME_PRIORITY[outcome] > OUTCOME_PRIORITY[outcomes[node]]:
        outcomes[node] = outcome


@dataclass(frozen=True)
class GateVerdict:
    unreported: tuple[str, ...]
    unexpected_failures: tuple[str, ...]
    outcome_changed: tuple[str, ...]
    missing_from_run: tuple[str, ...]
    resolved_baseline: tuple[str, ...]
    empty_collection: bool

    @property
    def passed(self) -> bool:
        return not (self.unreported or self.unexpected_failures or self.outcome_changed
                    or self.missing_from_run or self.resolved_baseline or self.empty_collection)


def evaluate(
    baseline: Baseline, expected: set[str], outcomes: Mapping[str, str],
    *, scoped_nodes: Collection[str],
) -> GateVerdict:
    failures = {node for node, outcome in outcomes.items() if outcome in FAILURES}
    scoped = baseline.entries.keys() & scoped_nodes
    return GateVerdict(
        unreported=tuple(sorted(expected - outcomes.keys())),
        unexpected_failures=tuple(sorted(failures - scoped)),
        outcome_changed=tuple(sorted(node for node in scoped & failures
                                     if outcomes[node] != baseline.entries[node]["outcome"])),
        missing_from_run=tuple(sorted(
            node for node in scoped if node not in expected or (node not in failures and outcomes.get(node) != "passed")
        )),
        resolved_baseline=tuple(sorted(node for node in scoped & expected if outcomes.get(node) == "passed")),
        empty_collection=not expected,
    )


def refresh(
    baseline: Baseline, verdict: GateVerdict, expected: set[str], outcomes: Mapping[str, str],
    *, commit: str, additions_path: Path | None,
) -> Baseline:
    if verdict.unreported or verdict.missing_from_run or verdict.empty_collection:
        raise ValueError("Cannot update baseline with incomplete pytest evidence")
    if outcomes.keys() - expected:
        raise ValueError("Cannot update baseline with outcomes outside the independent collection")
    additions = _load_json(additions_path.read_bytes()) if additions_path else {}
    if not isinstance(additions, dict) or additions.keys() != set(verdict.unexpected_failures):
        raise ValueError("--baseline-additions must provide reason and issue for each new failure node ID")
    entries = {node: entry for node, entry in baseline.entries.items() if node not in verdict.resolved_baseline}
    for node in (*verdict.outcome_changed, *verdict.unexpected_failures):
        reason, issue = _metadata(entries.get(node, additions.get(node)), node)
        entries[node] = Entry(outcome=outcomes[node], reason=reason, issue=issue)
    return Baseline(commit, entries)


def pytest_addoption(parser: Any) -> None:
    parser.addoption(COLLECT_OPTION)
    parser.addoption(RESULTS_OPTION)


def pytest_configure(config: Any) -> None:
    collect, results = config.getoption(COLLECT_OPTION), config.getoption(RESULTS_OPTION)
    if hasattr(config, "workerinput") or not (collect or results):
        return
    from pytest import UsageError, hookimpl

    if bool(collect) != bool(config.option.collectonly) or (collect and results):
        raise UsageError("Baseline gate requires separate collection and execution sessions")
    if any(config.getoption(opt, False) for opt in ("lf", "stepwise", "stepwise_skip", "stepwise_reset", "looponfail", "setuponly", "setupplan")):
        raise UsageError("Baseline gate cannot use pytest history filters or setup-only modes")
    if collect and hasattr(config.option, "numprocesses"):
        config.option.numprocesses, config.option.dist = 0, "no"

    class _EvidencePlugin:
        def __init__(self) -> None:
            self.invalid, self.outcomes, self.finished = False, {}, set()

        def pytest_collectreport(self, report: Any) -> None:
            self.invalid |= report.failed

        @hookimpl(optionalhook=True)
        def pytest_testnodedown(self, node: Any, error: Any) -> None:
            self.invalid |= error is not None

        def pytest_runtest_logreport(self, report: Any) -> None:
            if report.when == "teardown":
                self.finished.add(report.nodeid)
            if report.failed:
                outcome = "failed" if report.when == "call" else "error"
            elif report.skipped:
                outcome = "xfailed" if hasattr(report, "wasxfail") else "skipped"
            elif report.passed and report.when == "call":
                outcome = "xpassed" if hasattr(report, "wasxfail") else "passed"
            else:
                return
            merge_outcome(self.outcomes, report.nodeid, outcome)

        def pytest_sessionfinish(self, session: Any, exitstatus: int) -> None:
            if self.invalid or exitstatus not in {0, 1, 5}:
                return
            if collect and exitstatus in {0, 5}:
                target, data = Path(collect), sorted({item.nodeid for item in session.items})
            elif results:
                target, data = Path(results), {n: self.outcomes[n] for n in sorted(self.finished & self.outcomes.keys())}
            else:
                return
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(data, separators=(",", ":")) + "\n", encoding="utf-8")

    config.pluginmanager.register(_EvidencePlugin())


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Merge shard pytest evidence and enforce baseline failure ratchet.")
    parser.add_argument("--baseline", default="tests/baseline_failures.json")
    parser.add_argument("--collect", action="extend", nargs="+", required=True)
    parser.add_argument("--results", action="extend", nargs="+", required=True)
    args = parser.parse_args(argv)
    try:
        baseline = Baseline.load(Path(args.baseline))
        expected: set[str] = set()
        empty_manifests: list[str] = []
        for p in args.collect:
            nodes = parse_expected(Path(p).read_bytes())
            if not nodes:
                empty_manifests.append(p)
            expected.update(nodes)
        outcomes: dict[str, str] = {}
        for p in args.results:
            for node, outcome in parse_outcomes(Path(p).read_bytes()).items():
                merge_outcome(outcomes, node, outcome)
    except (OSError, ValueError) as exc:
        print(f"baseline gate error: {exc}", file=sys.stderr)
        return 2

    extra_outcomes = tuple(sorted(outcomes.keys() - expected))
    verdict = evaluate(baseline, expected, outcomes, scoped_nodes=set(baseline.entries) | expected)
    if verdict.passed and not empty_manifests and not extra_outcomes:
        print(f"baseline gate PASSED: collected={len(expected)} reported={len(outcomes)} baseline_entries={len(baseline.entries)}")
        return 0
    print("baseline gate FAILED:", file=sys.stderr)
    if verdict.empty_collection:
        print("  - empty_collection: 0 tests collected", file=sys.stderr)
    diagnostics = (
        ("empty_collect_manifest", tuple(empty_manifests)),
        ("uncollected_outcomes", extra_outcomes),
        *((f, getattr(verdict, f)) for f in ("unreported", "unexpected_failures", "outcome_changed", "missing_from_run", "resolved_baseline")),
    )
    for label, items in diagnostics:
        if items:
            extra = f" ... (+{len(items) - 10} more)" if len(items) > 10 else ""
            print(f"  - {label} ({len(items)}): {', '.join(items[:10])}{extra}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
