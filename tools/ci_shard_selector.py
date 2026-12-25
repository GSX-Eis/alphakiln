"""Deterministic weighted CI pytest shard selector."""
from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Mapping, Sequence
import os
from pathlib import Path
import subprocess
import sys
import tomllib


def discover_test_files(root: Path) -> list[str]:
    """Discover pytest test files configured under pyproject.toml testpaths."""
    pyproject = root / "pyproject.toml"
    if pyproject.is_file():
        config = tomllib.loads(pyproject.read_text(encoding="utf-8"))
        testpaths = (
            config.get("tool", {})
            .get("pytest", {})
            .get("ini_options", {})
            .get("testpaths", ["tests"])
        )
    else:
        testpaths = ["tests"]

    files: set[str] = set()
    for base in testpaths:
        base_path = root / base
        if not base_path.exists():
            continue
        if base_path.is_file():
            files.add(base_path.relative_to(root).as_posix())
            continue
        for pattern in ("test_*.py", "*_test.py"):
            for path in base_path.rglob(pattern):
                if path.is_file():
                    files.add(path.relative_to(root).as_posix())
    return sorted(files)


def collect_test_weights(
    root: Path,
    files: Sequence[str],
    marker_expr: str = "",
) -> dict[str, int]:
    """Count collected pytest items per file using pytest --collect-only."""
    command = [
        sys.executable,
        "-m",
        "pytest",
        "--collect-only",
        "-q",
        "-p",
        "no:cacheprovider",
    ]
    if marker_expr:
        command.extend(["-m", marker_expr])
    completed = subprocess.run(
        command,
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode not in (0, 5):
        raise RuntimeError(
            f"pytest --collect-only failed ({completed.returncode}):\n"
            f"{completed.stdout}\n{completed.stderr}"
        )
    known = set(files)
    counts: Counter[str] = Counter()
    for raw_line in completed.stdout.splitlines():
        line = raw_line.strip()
        if "::" not in line:
            continue
        file_part = line.split("::", 1)[0].replace("\\", "/")
        if file_part in known:
            counts[file_part] += 1
    return {path: counts[path] for path in files}


def partition_shards(
    files: Sequence[str],
    weights: Mapping[str, int],
    sizes: Mapping[str, int],
    total_shards: int,
) -> list[list[str]]:
    """Deterministically assign test files across shards using LPT greedy balancing."""
    if isinstance(total_shards, bool) or total_shards < 1:
        raise ValueError(f"total_shards must be >= 1, got {total_shards!r}")

    file_list = list(files)
    if len(set(file_list)) != len(file_list):
        raise ValueError("files must not contain duplicate paths")

    for path in file_list:
        weight = weights.get(path, 0)
        size = sizes.get(path, 0)
        if isinstance(weight, bool) or weight < 0:
            raise ValueError(f"weight for {path!r} must be a non-negative int, got {weight!r}")
        if isinstance(size, bool) or size < 0:
            raise ValueError(f"size for {path!r} must be a non-negative int, got {size!r}")

    ordered = sorted(
        file_list,
        key=lambda path: (-weights.get(path, 0), -sizes.get(path, 0), path),
    )
    buckets: list[list[str]] = [[] for _ in range(total_shards)]
    loads = [0] * total_shards
    byte_loads = [0] * total_shards
    for path in ordered:
        idx = min(
            range(total_shards),
            key=lambda i: (loads[i], byte_loads[i], len(buckets[i]), i),
        )
        buckets[idx].append(path)
        loads[idx] += weights.get(path, 0)
        byte_loads[idx] += sizes.get(path, 0)
    return [sorted(bucket) for bucket in buckets]


def select_shard(
    root: Path,
    shard_index: int,
    total_shards: int,
    marker_expr: str = "",
) -> list[str]:
    """Discover, weight, partition, and return the 1-based shard slice."""
    if isinstance(total_shards, bool) or total_shards < 1:
        raise ValueError(f"total_shards must be >= 1, got {total_shards!r}")
    if isinstance(shard_index, bool) or not (1 <= shard_index <= total_shards):
        raise ValueError(f"shard_index must be in 1..{total_shards}, got {shard_index!r}")
    files = discover_test_files(root)
    if not files:
        raise RuntimeError("No public test files discovered")
    weights = collect_test_weights(root, files, marker_expr)
    sizes = {path: (root / path).stat().st_size for path in files}
    shards = partition_shards(files, weights, sizes, total_shards)
    return shards[shard_index - 1]


def _parse_int_env(name: str) -> int | None:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return None
    return int(raw)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Select a balanced pytest file shard for CI.")
    parser.add_argument(
        "--shard-index",
        type=int,
        default=None,
        help="1-based shard index (defaults to SHARD_INDEX env var)",
    )
    parser.add_argument(
        "--shard-total",
        type=int,
        default=None,
        help="Total shard count (defaults to SHARD_TOTAL env var)",
    )
    parser.add_argument(
        "--marker-expr",
        default=None,
        help="Optional pytest -m expression used to weight collected items",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path.cwd(),
        help="Repository root containing pyproject.toml and tests",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    shard_index = args.shard_index if args.shard_index is not None else _parse_int_env("SHARD_INDEX")
    shard_total = args.shard_total if args.shard_total is not None else _parse_int_env("SHARD_TOTAL")
    marker_expr = args.marker_expr if args.marker_expr is not None else os.environ.get("MARKER_EXPR", "")
    if shard_index is None or shard_total is None:
        parser.error("--shard-index and --shard-total (or SHARD_INDEX/SHARD_TOTAL) are required")

    selected = select_shard(args.root, shard_index, shard_total, marker_expr)
    if not selected:
        raise RuntimeError(f"Shard {shard_index}/{shard_total} has no test files")
    print("\n".join(selected))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
