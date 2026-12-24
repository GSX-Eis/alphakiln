#!/usr/bin/env python3
"""CLI wrapper and compatibility re-exports for virtual JoinQuant checks."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from targets.jq_cloud._build.virtual_cloud_check import (  # noqa: E402
    _check,
    _check_requirements_payload,
    _check_runtime_payload,
    _event_loader_check,
    _external_imports,
    _factor_class_check,
    _jq_runtime_contract,
    _legacy_pandas_check,
    _load_bundle,
    _load_requirement_payload,
    _parse_py36,
    _requirements_check,
    execute_bundle_candidate,
    inspect_bundle_candidate,
    inspect_candidate_source,
    run_check,
)

__all__ = [
    "execute_bundle_candidate",
    "inspect_bundle_candidate",
    "inspect_candidate_source",
    "main",
    "run_check",
]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run the local virtual JoinQuant compatibility gate"
    )
    parser.add_argument("--factor", required=True)
    parser.add_argument("--factor-class", required=True)
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--requirements", default=None)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    result = run_check(
        factor=Path(args.factor),
        factor_class=args.factor_class,
        bundle=Path(args.bundle),
        requirements=Path(args.requirements) if args.requirements else None,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
