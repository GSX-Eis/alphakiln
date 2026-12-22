"""Materialize a target-only dumper from the canonical runtime and requirements."""

import argparse
import ast
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from targets.jq_cloud._build.probe import _replace_dates, render_bundle_probe  # noqa: E402
from utils.config.schemas.factors import load_factor_requirements_payload  # noqa: E402

__all__ = ["_replace_dates", "main", "render_bundle_probe"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--factor", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument(
        "--output", default="outputs/alignment/prepared/cloud_factor_dumper.py"
    )
    parser.add_argument("--target-date", default="")
    parser.add_argument("--fingerprint", default="")
    args = parser.parse_args()
    requirements, _ = load_factor_requirements_payload(
        Path("config/factors/requirements.yaml"), config_root=Path("config")
    )
    if args.factor not in requirements["factors"]:
        raise ValueError("factor_requirement_missing: " + args.factor)
    requirements["factors"] = {args.factor: requirements["factors"][args.factor]}
    start, end = "2022-01-01", "2023-12-31"
    if args.target_date:
        start = end = args.target_date
    if not "2022-01-01" <= start <= end <= "2023-12-31":
        raise ValueError("alignment_development_window_required")
    source = Path(args.source).read_text()
    lines = source.splitlines(keepends=True)
    for node in reversed(ast.parse(source).body):
        if not isinstance(node, ast.Assign):
            continue
        names = {t.id for t in node.targets if isinstance(t, ast.Name)}
        if "ALIGNMENT_FINGERPRINT" in names:
            lines[node.lineno - 1 : node.end_lineno] = [
                "ALIGNMENT_FINGERPRINT = " + repr(args.fingerprint) + "\n"
            ]
        elif "REQ" in names:
            lines[node.lineno - 1 : node.end_lineno] = [
                "REQ = " + repr(requirements) + "\n"
            ]
        elif "TARGET_FACTORS" in names:
            lines[node.lineno - 1 : node.end_lineno] = [
                "TARGET_FACTORS = " + repr([args.factor]) + "\n"
            ]
    prepared = _replace_dates("".join(lines), start, end)
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(prepared)
    print(path)


if __name__ == "__main__":
    main()
