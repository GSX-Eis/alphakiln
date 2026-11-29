"""Create a deterministic, one-instrument minute panel for offline evaluation."""

from pathlib import Path
from typing import Any


def write_demo_bars(path: Path) -> dict[str, Any]:
    import numpy as np
    import pandas as pd

    steps = np.arange(240)
    signal = np.cos(steps / 3.0)
    # Drive next-bar open-to-close returns with the prior bar's signal so 1-bar IC is estimable.
    prior_signal = np.r_[0.5, signal[:-1]]
    bar_return = 0.0012 * prior_signal + 0.0020 * np.sin(steps * 1.7 + 0.4) + 0.00025
    open_price = 100.0 + 0.02 * steps + 0.3 * np.sin(steps / 7.0)
    close_price = open_price * (1.0 + bar_return)
    spread = 0.15 + 0.05 * np.abs(np.cos(steps / 4.0))
    pd.DataFrame({
        "timestamp_utc": pd.date_range("2026-12-01T14:30Z", periods=len(steps), freq="1min"),
        "instrument_id": "DEMO", "frequency": "1min",
        "open": open_price,
        "high": np.maximum(open_price, close_price) + spread,
        "low": np.minimum(open_price, close_price) - spread,
        "close": close_price,
        "volume": 100, "source": "SYNTHETIC", "data_version": "demo-v1",
        "factor_value": signal,
    }).to_csv(path, index=False)
    return {"bars_csv": str(path.resolve()), **demo_bar_config()}


def demo_bar_config() -> dict[str, Any]:
    return {
        "analysis_mode": "time_series", "calendar": "NYSE",
        "start_date": "2026-12-01", "end_date": "2026-12-01", "horizons": [1, 2, 5],
    }
