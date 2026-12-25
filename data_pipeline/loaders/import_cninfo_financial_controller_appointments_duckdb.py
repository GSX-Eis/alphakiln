#!/usr/bin/env python3
"""Import frozen CNINFO financial-controller appointment events."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data_pipeline.loaders._path_defaults import resolve_loader_write_db_path
from data_pipeline.loaders._regime_events import run_regime_event_cli
DEFAULT_DB = resolve_loader_write_db_path()
def main(argv=None) -> int: return run_regime_event_cli("cninfo_financial_controller_appointments", argv)
if __name__ == "__main__": raise SystemExit(main())
