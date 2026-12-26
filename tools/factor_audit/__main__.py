"""Module entrypoint enabling ``python -m tools.factor_audit ...``."""
from __future__ import annotations

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
