import logging

import pandas as pd

from factor_synthesis.pipeline.lasso_method import _filter_by_missing_rate


def test_configured_but_absent_factor_is_reported_as_removed():
    filtered, removed, audit = _filter_by_missing_rate(
        pd.DataFrame({"present": [1.0, 2.0]}),
        0.1,
        logging.getLogger(__name__),
        configured_factor_names=["present", "absent"],
        return_audit=True,
    )

    assert list(filtered) == ["present"]
    assert removed == ["absent"]
    assert audit["missing_rate_by_factor"]["absent"] == 1.0


def test_fold_missingness_uses_exact_calendar_keys_and_adjusted_inputs():
    import numpy as np
    from types import SimpleNamespace
    from factor_synthesis.pipeline.lasso_method import (
        _fit_lasso_features, _resolve_inner_train_valid_indices,
    )

    days = pd.DatetimeIndex([
        "2025-01-20", "2025-01-21", "2025-01-22", "2025-01-23",
        "2025-01-24", "2025-02-05", "2025-02-06", "2025-02-07",
    ])
    idx = pd.MultiIndex.from_product([days[:-1], list("ABCDE")], names=["date", "stock_code"])
    exits = dict(zip(days, days[1:]))
    exits[days[1]] = days[5]  # A second, noncontiguous entry exits at validation start.
    cfg = {"_label_exit_dates": exits, "lasso_validation_fraction": .25,
           "pre_selection": {"enabled": True, "metrics": {"min_abs_ic": .9}},
           "data_quality": {"max_factor_missing_rate": .1}}
    synth = SimpleNamespace(logger=logging.getLogger(__name__))
    target = pd.Series(np.tile(np.arange(5.), 7), index=idx)
    train, valid = _resolve_inner_train_valid_indices(target.to_frame(), cfg, synth.logger)
    assert train.unique("date").equals(days[[0, 2, 3]])
    assert valid.unique("date").equals(days[[5, 6]])
    price, volume = 20 + target, 100 - target
    for scale in np.geomspace(.01, 100., 20):
        raw = pd.DataFrame({"price_ratio": (price * scale) / (20 * scale),
                            "volume_ratio": (volume / scale) / (100 / scale),
                            "missing": target}, index=idx)
        raw.loc[days[[1, 4]], "price_ratio"] = np.nan
        raw.loc[(days[2], "E"), "volume_ratio"] = np.nan
        raw.loc[days[2], "missing"] = np.nan
        selected, _, audit, _ = _fit_lasso_features(
            synth, raw, raw.loc[train], target.loc[train], target, None, cfg,
        )
        assert audit["missing_rate_by_factor"] == {
            "price_ratio": 0., "volume_ratio": 1 / 15, "missing": 1 / 3,
        }
        assert list(selected) == ["price_ratio", "volume_ratio"]
        expected = pd.DataFrame({"price_ratio": price / 20, "volume_ratio": volume / 100})
        expected.loc[(days[2], "E"), "volume_ratio"] = np.nan
        pd.testing.assert_frame_equal(selected, expected.loc[train], atol=1e-12, rtol=0)
