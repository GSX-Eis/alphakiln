"""Offline smoke test for the documented declarative crypto quickstart (NERE-1677)."""
import json
from pathlib import Path
import re

import duckdb
import pandas as pd

from slots import build_slot_from_config
from tools.agent_harness.cli import main
from utils.bars.source import BarSource
from utils.market_db.errors import MARKET_DB_PROFILE_MISSING
from utils.time_axis import Frequency


REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_DIR = REPO_ROOT / "examples" / "declarative_crypto"


def _assert_documented_cli(text: str, db_arg: str) -> None:
    init_cmd = (
        f"market-db init --profile examples/declarative_crypto/market_db.yaml --db {db_arg}"
    )
    import_cmd = (
        f"import-bars --manifest examples/declarative_crypto/import_slot.yaml --db {db_arg} --derive 2h"
    )
    normalized = " ".join(text.replace("\\\n", " ").split())
    assert init_cmd in normalized, f"Missing documented init command in {db_arg} doc"
    assert import_cmd in normalized, f"Missing documented import command in {db_arg} doc"
    assert normalized.index(init_cmd) < normalized.index(import_cmd)


def test_declarative_crypto_readme_workflow_smoke(tmp_path, capsys):
    readme = (EXAMPLE_DIR / "README.md").read_text(encoding="utf-8")
    guide = (REPO_ROOT / "docs" / "CUSTOM_MARKET_AND_DEPLOY_GUIDE.md").read_text(encoding="utf-8")
    _assert_documented_cli(readme, "/tmp/crypto-slot-demo.duckdb")
    _assert_documented_cli(guide, "work/crypto-bars.duckdb")
    assert 'build_slot_from_config("examples/declarative_crypto/import_slot.yaml")' in guide
    assert 'build_slot_from_config("work/my_crypto/slot.yaml")' in guide
    assert '"slot_config": "work/my_crypto/slot.yaml"' in guide
    assert "--slot-config work/my_crypto/slot.yaml" in guide
    assert not re.search(r"(?<![\w/.-])python[ \t]+-m\b", readme)

    db_path = tmp_path / "crypto-slot-demo.duckdb"
    reports = tmp_path / "runs"

    # Counterexample: import-bars before market-db init must fail with missing profile.
    assert main([
        "import-bars",
        "--manifest", str(EXAMPLE_DIR / "import_slot.yaml"),
        "--db", str(db_path),
        "--derive", "2h",
        "--output-root", str(reports),
    ]) == 2
    uninit = json.loads(capsys.readouterr().out)
    assert uninit["ok"] is False
    assert uninit["summary"]["reason"] == MARKET_DB_PROFILE_MISSING
    assert not db_path.exists()

    # Exact documented sequence: market-db init -> import-bars --derive 2h -> BarSource & Slot read.
    assert main([
        "market-db", "init",
        "--profile", str(EXAMPLE_DIR / "market_db.yaml"),
        "--db", str(db_path),
        "--output-root", str(reports),
    ]) == 0
    init_out = json.loads(capsys.readouterr().out)
    assert init_out["ok"] is True
    assert init_out["metrics"]["db_id"] == "crypto_declarative_demo_v1"

    assert main([
        "import-bars",
        "--manifest", str(EXAMPLE_DIR / "import_slot.yaml"),
        "--db", str(db_path),
        "--derive", "2h",
        "--output-root", str(reports),
    ]) == 0
    imported = json.loads(capsys.readouterr().out)
    assert imported["ok"] is True
    assert imported["metrics"]["imported_bars"] == 2
    assert {(row["frequency"], row["status"]) for row in imported["metrics"]["quality"]} == {
        ("60min", "partial"),
        ("120min", "partial"),
    }

    with duckdb.connect(str(db_path), read_only=True) as conn:
        bars_2h = BarSource(conn).read(["BTC-USD.SPOT"], "120min", "2026-01-03", "2026-01-03", "ETH")
    assert bars_2h[["open", "close", "volume"]].values.tolist() == [[100.0, 106.0, 26.0]]

    import_slot = build_slot_from_config(EXAMPLE_DIR / "import_slot.yaml")
    exec_bars = import_slot.bar_feed.read_execution_bars(
        ["BTC-USD.SPOT"], Frequency.parse("1h"),
        start_utc=pd.Timestamp("2026-01-03T00:00:00Z"),
        end_utc=pd.Timestamp("2026-01-03T03:00:00Z"),
    )
    assert exec_bars["close"].tolist() == [103.0, 106.0]

    slot = build_slot_from_config(EXAMPLE_DIR / "slot.yaml")
    grid = slot.calendar.bar_grid("1h", "2026-01-03", "2026-01-03")
    funding = slot.read_aux_features(grid.assign(instrument_id="BTC-USD"), features=["funding_rate"])
    assert len(funding) == 23
    assert funding["funding_rate"].iloc[:3].tolist() == [0.0001, 0.0003, 0.0003]
