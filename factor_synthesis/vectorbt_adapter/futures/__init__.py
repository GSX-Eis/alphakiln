"""Pure in-memory futures account ledger, roll sizing, bar prefetch, and simulator.

FROZEN: This directory accepts bug fixes and security fixes only.
Do not add new execution switches or matching rules here; implement new
contract-level futures execution features in ``tools/backtest_backends/nautilus/``.
See ``docs/FUTURES_BACKEND_CONVERGENCE.md`` for the gap inventory and migration plan.
"""

from .bar_prefetch import FuturesBarPrefetcher, PrefetchedFuturesBars
from .ledger import FuturesAccountLedger, OpenPosition, scale_maintenance_margin_rate
from .roll_engine import RollSizer, compute_roll_carry_lots, round_contract_lots
from .simulator import simulate_futures_contract_portfolio

__all__ = [
    "FuturesAccountLedger",
    "FuturesBarPrefetcher",
    "OpenPosition",
    "PrefetchedFuturesBars",
    "RollSizer",
    "compute_roll_carry_lots",
    "round_contract_lots",
    "scale_maintenance_margin_rate",
    "simulate_futures_contract_portfolio",
]
