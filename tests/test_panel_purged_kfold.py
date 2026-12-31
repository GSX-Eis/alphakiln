import numpy as np
import pandas as pd

from factor_synthesis.qlib_adapter.panel_purged_kfold import PanelPurgedKFold


def test_weekly_panel_embargo_counts_trading_days_not_rows():
    dates = pd.date_range("2024-01-01", periods=36, freq="W-MON")
    splits = list(
        PanelPurgedKFold(n_splits=5, embargo_td=5).split(
            np.zeros((len(dates), 1)),
            groups=dates.to_numpy(),
            label_exit_dates=(dates + pd.Timedelta(days=7)).to_numpy(),
        )
    )

    assert len(splits) == 5
    assert all(len(validation) >= 4 for _, validation in splits)
    for train, validation in splits:
        assert np.busday_count(
            np.datetime64(dates[train[-1]].date()),
            np.datetime64(dates[validation[0]].date()),
        ) > 5


def test_expanding_panel_irregular_exit_oracle():
    """I2: compare each purged UTC fold with explicit session membership."""
    rng = np.random.default_rng(3813)
    calendar = pd.bdate_range("2025-04-01 14:30", periods=45, tz="UTC").delete([3, 4])
    for k in [2, 5] * 10:
        sessions = calendar[:rng.integers(30, 40)]
        rows = rng.permutation(np.repeat(np.arange(len(sessions)), rng.integers(1, 4, len(sessions))))
        dates = sessions[rows]
        exits = calendar[rows + rng.integers(1, 5, len(rows))]
        splits = list(PanelPurgedKFold(k).split(rows, groups=dates, label_exit_dates=exits))
        assert len(splits) == k
        width = len(sessions) // (k + 1)
        for i, (train, valid) in enumerate(splits, 1):
            boundary = sessions[i * width]
            stop = (i + 1) * width if i < k else len(sessions)
            assert set(train) == {j for j, exit_at in enumerate(exits) if exit_at < boundary}
            assert set(valid) == set(np.flatnonzero((rows >= i * width) & (rows < stop)))
