# -*- coding: utf-8 -*-
"""Shared column-informativeness and correlation-sanitization guards for preselection."""

from __future__ import annotations

from typing import List, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


class UndefinedCorrelationPairError(ValueError):
    """Raised in strict mode when pairwise correlation between informative columns is non-finite."""


class SanitizedCorrelation(NamedTuple):
    """Sanitized absolute correlation matrix and undefined-pair audit metadata."""

    matrix: np.ndarray
    undefined_pair_count: int
    undefined_pairs: Tuple[Tuple[str, str], ...]


def filter_informative_columns(
    X: pd.DataFrame,
    cols: Sequence[str],
) -> Tuple[List[str], List[str]]:
    """Filter out missing, all-NaN, <2 finite observation, or zero-variance columns in order."""
    valid_cols: List[str] = []
    dropped_degenerate_cols: List[str] = []
    seen = set()

    for col in cols:
        if col in seen:
            continue
        seen.add(col)
        if col not in X.columns:
            dropped_degenerate_cols.append(col)
            continue

        series = X[col]
        if isinstance(series, pd.DataFrame):
            series = series.iloc[:, 0]
        values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
        finite = values[np.isfinite(values)]
        if finite.size < 2 or bool(np.all(finite == finite[0])):
            dropped_degenerate_cols.append(col)
        else:
            valid_cols.append(col)

    return valid_cols, dropped_degenerate_cols


def sanitize_abs_correlation(
    X: pd.DataFrame,
    cols: Sequence[str],
    *,
    method: str = "pearson",
    unknown_pair_value: float = 1.0,
    precomputed_abs_corr: Optional[np.ndarray] = None,
) -> SanitizedCorrelation:
    """Compute and sanitize an absolute correlation matrix with explicit undefined-pair tracking."""
    if method not in ("pearson", "spearman"):
        raise ValueError(f"Unsupported correlation method: {method}")
    fill_val = float(unknown_pair_value)
    if not np.isfinite(fill_val) or not (0.0 <= fill_val <= 1.0):
        raise ValueError(
            f"unknown_pair_value must be finite in [0.0, 1.0], got {unknown_pair_value}"
        )

    col_list = list(cols)
    n_cols = len(col_list)
    if n_cols == 0:
        return SanitizedCorrelation(np.empty((0, 0), dtype=float), 0, ())
    if n_cols == 1:
        return SanitizedCorrelation(np.ones((1, 1), dtype=float), 0, ())

    if precomputed_abs_corr is not None:
        abs_corr = np.array(precomputed_abs_corr, dtype=float, copy=True)
        if abs_corr.shape != (n_cols, n_cols):
            raise ValueError(
                f"precomputed_abs_corr shape {abs_corr.shape} does not match {(n_cols, n_cols)}"
            )
        abs_corr = np.abs(abs_corr)
    else:
        frame = X[col_list].replace([np.inf, -np.inf], np.nan)
        abs_corr = frame.corr(method=method).abs().to_numpy(dtype=float, copy=True)

    tri_i, tri_j = np.triu_indices(n_cols, k=1)
    bad_mask = (~np.isfinite(abs_corr[tri_i, tri_j])) | (~np.isfinite(abs_corr[tri_j, tri_i]))
    bad_pos = np.flatnonzero(bad_mask)
    undefined_pairs = tuple(
        (col_list[int(tri_i[pos])], col_list[int(tri_j[pos])]) for pos in bad_pos
    )
    undefined_pair_count = len(undefined_pairs)

    if undefined_pair_count > 0:
        bad_i = tri_i[bad_pos]
        bad_j = tri_j[bad_pos]
        abs_corr[bad_i, bad_j] = fill_val
        abs_corr[bad_j, bad_i] = fill_val

    np.fill_diagonal(abs_corr, 1.0)
    abs_corr = np.clip(abs_corr, 0.0, 1.0)
    abs_corr = 0.5 * (abs_corr + abs_corr.T)
    np.fill_diagonal(abs_corr, 1.0)
    return SanitizedCorrelation(abs_corr, undefined_pair_count, undefined_pairs)
