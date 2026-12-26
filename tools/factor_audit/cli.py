"""CLI entrypoint for ``python -m tools.factor_audit scan``."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence

from utils.protected_paths import (
    DB_FILE_SUFFIXES,
    capture_mount_root,
    collect_protected_readonly_paths,
    validate_output_path,
    write_bytes_anchored,
)

from .capability import DEFAULT_CAPABILITY_PATH, load_capability
from .scanner import scan_directory


def _repo_root() -> Path | None:
    cand = Path(__file__).resolve().parents[2]
    return cand if (cand / "pyproject.toml").is_file() or (cand / "factors").is_dir() else None


def _reject_db_suffix(raw_output: str, resolved: Path) -> None:
    if any(s.lower() in DB_FILE_SUFFIXES for s in (*Path(raw_output).suffixes, *resolved.suffixes)):
        raise ValueError(f"--output must not target a database or sidecar file: {raw_output}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m tools.factor_audit", description="Read-only AST factor dependency scanner for cn_equity_bars.")
    scan_p = parser.add_subparsers(dest="command", required=True).add_parser("scan", help="Scan factor modules and write versioned manifest.json.")
    for flag, req in (("--input-dir", True), ("--output", True), ("--capability", False), ("--profile-hash", False), ("--mount-root", False)):
        scan_p.add_argument(flag, required=req, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        cap_path = Path(args.capability) if args.capability is not None else DEFAULT_CAPABILITY_PATH
        cap = load_capability(args.capability)
        protected = collect_protected_readonly_paths(
            repo_root=_repo_root(),
            extra_readonly=(args.input_dir, cap_path),
            include_env=True,
            include_env_bindings=True,
            include_binding_outputs=True,
        )
        resolved_out = validate_output_path(
            args.output, label="--output", protected=protected, expect_dir=False, mount_root=args.mount_root,
        )
        _reject_db_suffix(args.output, resolved_out)
        mount_info = capture_mount_root(args.output, mount_root=args.mount_root, label="--output")
        mount_res, mount_id = mount_info if mount_info is not None else (None, None)
        manifest = scan_directory(args.input_dir, cap, profile_hash=args.profile_hash)
        payload = (json.dumps(manifest, indent=2, sort_keys=False, ensure_ascii=False) + "\n").encode("utf-8")
        write_bytes_anchored(
            args.output, payload, protected=protected, label="--output",
            mount_root=mount_res, expected_mount_id=mount_id,
        )
    except (OSError, ValueError) as exc:
        print(f"factor_audit error: {exc}", file=sys.stderr)
        return 2
    s = manifest["summary"]
    print(f"factor_audit scanned {s['total']} factor(s): native={s['native']} blocked={s['blocked']} skipped={s['skipped']} capability_hash={manifest['capability_hash'][:12]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
