"""CLI entrypoint for `python -m targets.jq_cloud`."""
from __future__ import annotations

import sys

from targets.jq_cloud.build_strategy import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
