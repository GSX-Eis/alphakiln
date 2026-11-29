# Minimal Factor Template

English · [简体中文](FACTOR_TEMPLATE.zh-CN.md)

This document provides only the interface skeleton, input validation, and synthetic-data checks. There are no factor formulas, training configs, research windows, or performance thresholds. Save the first snippet into your own factor module, rename it, and implement the computation inside `calculate_factor`; leaving it unimplemented explicitly raises `NotImplementedError` and cannot be used for evaluation or JoinQuant execution.

## Class Skeleton and Input Validation

The example validates daily `close` inputs while preserving missing prices; add corresponding checks if your algorithm requires additional fields. Adjusted data is prepared by the runtime entry point; when calling the calculation method directly, the caller is responsible for preparation.

```python
import numpy as np
import pandas as pd
from utils.factor_base import FactorBase


def prepare_input(data: pd.DataFrame) -> pd.DataFrame:
    required = {"date", "code", "close"}
    if not required.issubset(data.columns):
        raise ValueError(f"missing columns: {sorted(required - set(data.columns))}")
    frame = data.copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="raise")
    if frame["date"].isna().any():
        raise ValueError("missing date")
    if frame["date"].dt.tz is not None:
        raise ValueError("convert dates to the agreed exchange timezone first")
    if not frame["date"].eq(frame["date"].dt.normalize()).all():
        raise ValueError("daily input must use trading dates without intraday times")
    if not frame["code"].map(lambda value: isinstance(value, str) and bool(value.strip())).all():
        raise ValueError("code must be a non-empty string")
    if frame.duplicated(["date", "code"]).any():
        raise ValueError("duplicate date/code")
    frame["close"] = pd.to_numeric(frame["close"], errors="raise").astype(float)
    observed = frame["close"].dropna()
    if not np.isfinite(observed).all() or (observed <= 0).any():
        raise ValueError("observed close must be finite and positive")
    return frame.sort_values(["code", "date"], kind="stable").reset_index(drop=True)


class MyFactor(FactorBase):
    def _get_raw_data_for_factor(self) -> pd.DataFrame:
        return self._fetch_raw_data(
            fields=["close", "factor"], table_name="price_data_daily"
        )

    def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
        frame = prepare_input(data)
        prices = frame.pivot(index="date", columns="code", values="close").sort_index()
        # Implement your formula using only data available at each output date.
        # Return a numeric DataFrame with the same date/code axis convention as prices.
        raise NotImplementedError("implement the factor calculation before running")
```

Do not replace the placeholder with all-zero output just to make the template pass. After implementing, add [requirements declarations](FACTOR_INTERFACE.md) for your class name.

## Synthetic-Data Checks

The code below can be placed in the same test module as the first snippet; if saved separately, import `prepare_input` from your factor module. `test_input_contract` can run directly. `check_factor_contract` takes the calculation function of an implemented factor and checks output formatting, input-order invariance, and whether historical results change when future data is appended.

```python
import pytest


def synthetic_prices():
    dates = pd.bdate_range("2024-01-02", periods=8)
    return pd.DataFrame([
        {"date": date, "code": code, "close": float(10 + day + asset), "factor": 1.0}
        for day, date in enumerate(dates)
        for asset, code in enumerate(["SYNTH_A", "SYNTH_B"])
    ])


def test_input_contract():
    data = synthetic_prices()
    pd.testing.assert_frame_equal(
        prepare_input(data), prepare_input(data.sample(frac=1, random_state=0))
    )
    with pytest.raises(ValueError, match="duplicate"):
        prepare_input(pd.concat([data, data.iloc[:1]], ignore_index=True))
    with pytest.raises(ValueError, match="missing columns"):
        prepare_input(data.drop(columns="close"))
    for value in [np.inf, -np.inf, 0.0, -1.0]:
        bad = data.copy()
        bad.loc[0, "close"] = value
        with pytest.raises(ValueError, match="finite and positive"):
            prepare_input(bad)
    missing = data.copy()
    missing.loc[0, "close"] = np.nan
    assert prepare_input(missing)["close"].isna().sum() == 1


def check_factor_contract(calculate):
    data = synthetic_prices()
    dates = pd.DatetimeIndex(sorted(data["date"].unique()), name="date")
    codes = sorted(data["code"].unique())

    def checked(frame):
        result = calculate(frame.copy())
        assert isinstance(result, pd.DataFrame)
        assert isinstance(result.index, pd.DatetimeIndex)
        assert result.index.name == "date"
        assert result.index.is_unique and result.index.is_monotonic_increasing
        assert result.columns.is_unique
        assert all(isinstance(code, str) for code in result.columns)
        assert all(pd.api.types.is_numeric_dtype(dtype) for dtype in result.dtypes)
        assert result.index.isin(frame["date"]).all()
        assert result.columns.isin(codes).all()
        assert not np.isinf(result.to_numpy(dtype=float)).any()
        return result

    full = checked(data)
    assert full.notna().to_numpy().any(), "increase fixture length if warm-up consumes all rows"
    shuffled = checked(data.sample(frac=1, random_state=1))
    pd.testing.assert_frame_equal(full, shuffled)
    cutoff = dates[-2]
    prefix = checked(data[data["date"] <= cutoff])
    # Reindex to expose missing historical rows as well as changed values.
    earlier = dates[dates <= cutoff]
    pd.testing.assert_frame_equal(
        full.reindex(index=earlier, columns=codes),
        prefix.reindex(index=earlier, columns=codes),
    )
```

After implementation, call `check_factor_contract(instance.calculate_factor)` in your tests, where `instance` is constructed with the actual runtime configuration. Fixed dates, 8 date rows, and two fictional stocks are only for a small test fixture; if the warm-up period is longer, expand the fixture and add boundary cases specific to your algorithm. This check includes no IC or return criteria and is not a complete proof against lookahead bias.

When inputs carry adjustment events, you must also reconstruct adjusted inputs at each cutoff point before comparing historical outputs; `factor=1` here only checks the pure calculation interface. The existing [public demo tests](../tests/test_public_demo.py) include additional synthetic cases for adjustment and execution lag. See [Data Semantics](SEMANTICS.md) for related semantics.
