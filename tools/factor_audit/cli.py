"""CLI entrypoint for ``python -m tools.factor_audit scan``."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence

from .capability import load_capability
from .scanner import scan_directory


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m tools.factor_audit", description="Read-only AST factor dependency scanner for cn_equity_bars.")
    scan_p = parser.add_subparsers(dest="command", required=True).add_parser("scan", help="Scan factor modules and write versioned manifest.json.")
    for flag, req in (("--input-dir", True), ("--output", True), ("--capability", False), ("--profile-hash", False)):
        scan_p.add_argument(flag, required=req, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        manifest = scan_directory(args.input_dir, load_capability(args.capability), profile_hash=args.profile_hash)
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(manifest, indent=2, sort_keys=False, ensure_ascii=False) + "\n", encoding="utf-8")
    except (OSError, ValueError) as exc:
        print(f"factor_audit error: {exc}", file=sys.stderr)
        return 2
    s = manifest["summary"]
    print(f"factor_audit scanned {s['total']} factor(s): native={s['native']} blocked={s['blocked']} skipped={s['skipped']} capability_hash={manifest['capability_hash'][:12]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
