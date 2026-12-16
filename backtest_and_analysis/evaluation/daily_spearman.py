"""Streaming daily cross-sectional Spearman correlation engine (relocated from tools.dashboard.analytics)."""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import rankdata

try:
    import bottleneck as _bn  # Optional C-level rankdata speedup; matches scipy average ranks on finite 1D arrays.
except ImportError:
    _bn = None

DEFAULT_MIN_COMMON_ENTITIES = 10
DEFAULT_MIN_VALID_PERIODS = 20


def _rank_average(vals: np.ndarray) -> np.ndarray:
    """Compute 1D average ranks on a finite non-empty array."""
    return _bn.rankdata(vals) if _bn is not None else rankdata(vals, method="average")


def _unit_rank_vector(vals: np.ndarray) -> np.ndarray | None:
    """Return L2-normalized centered average ranks, or None when variance is zero."""
    if vals.size < 2 or vals.min() == vals.max():
        return None
    ranks = _rank_average(vals)
    centered = ranks - ranks.mean()
    norm_sq = float(np.dot(centered, centered))
    return (centered / math.sqrt(norm_sq)) if norm_sq > 0.0 else None


class DailyCrossSectionalSpearmanAccumulator:
    """Streaming accumulator for daily cross-sectional Spearman correlation averaged across valid periods."""

    def __init__(
        self,
        n_factors: int,
        *,
        min_common_entities: int = DEFAULT_MIN_COMMON_ENTITIES,
        min_valid_periods: int = DEFAULT_MIN_VALID_PERIODS,
    ) -> None:
        if type(n_factors) is not int or n_factors < 0:
            raise ValueError(f"n_factors must be a non-negative int, got {n_factors!r}")
        if type(min_common_entities) is not int or min_common_entities < 2:
            raise ValueError(f"min_common_entities must be an int >= 2, got {min_common_entities!r}")
        if type(min_valid_periods) is not int or min_valid_periods < 1:
            raise ValueError(f"min_valid_periods must be an int >= 1, got {min_valid_periods!r}")
        self.n_factors = n_factors
        self.min_common_entities = min_common_entities
        self.min_valid_periods = min_valid_periods
        self._sum_rho = np.zeros((n_factors, n_factors), dtype=np.float64)
        self._valid_periods = np.zeros((n_factors, n_factors), dtype=np.int64)
        self._diag_periods = np.zeros(n_factors, dtype=np.int64)
        self._nonconst_diag_periods = np.zeros(n_factors, dtype=np.int64)
        self._observed_counts = np.zeros(n_factors, dtype=np.int64)

    @property
    def observed_counts(self) -> np.ndarray:
        """Total finite observations recorded per factor across all cross-sections."""
        return self._observed_counts.copy()

    @property
    def nonconst_diag_periods(self) -> np.ndarray:
        """Cross-sections per factor meeting min_common_entities with non-zero variance."""
        return self._nonconst_diag_periods.copy()

    def add_indexed_cross_section(
        self,
        entity_codes: np.ndarray,
        factor_indices: np.ndarray,
        values: np.ndarray,
    ) -> None:
        """Accumulate a single cross-section from aligned entity codes, factor indices, and float values."""
        if self.n_factors == 0 or entity_codes.size == 0:
            return
        codes, uniq = pd.factorize(entity_codes, sort=False)
        valid_rows = (codes >= 0) & (factor_indices >= 0) & (factor_indices < self.n_factors)
        if not np.all(valid_rows):
            codes = codes[valid_rows]
            factor_indices = factor_indices[valid_rows]
            values = values[valid_rows]
        if codes.size == 0:
            return
        panel = np.full((len(uniq), self.n_factors), np.nan, dtype=np.float64)
        panel[codes, factor_indices] = values
        self.add_cross_section(panel)

    def add_cross_section(self, panel: np.ndarray) -> None:
        """Accumulate one cross-section matrix of shape (n_entities, n_factors) with NaN for missing."""
        arr = np.asarray(panel, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != self.n_factors:
            raise ValueError(f"Expected 2D cross-section with {self.n_factors} columns, got shape {arr.shape}")
        if arr.shape[0] == 0 or self.n_factors == 0:
            return
        finite = np.isfinite(arr)
        counts = finite.sum(axis=0)
        self._observed_counts += counts
        self._diag_periods += counts >= self.min_common_entities
        active = np.flatnonzero(counts >= self.min_common_entities)
        if active.size == 0:
            return

        prepared: list[tuple[int, np.ndarray, np.ndarray]] = []
        for fi in active:
            mask = finite[:, fi]
            if (unit := _unit_rank_vector(arr[mask, fi])) is not None:
                self._nonconst_diag_periods[fi] += 1
                prepared.append((int(fi), mask, unit))
        p_cnt = len(prepared)
        if p_cnt < 2:
            return

        f_idx = [item[0] for item in prepared]
        masks = np.column_stack([item[1] for item in prepared])
        units = np.zeros((arr.shape[0], p_cnt), dtype=np.float64)
        for col_pos, (_, mask, unit) in enumerate(prepared):
            units[mask, col_pos] = unit
        cnt_act = masks.sum(axis=0)
        masks_f = masks.astype(np.float64)
        common = np.rint(masks_f.T @ masks_f).astype(np.int64)
        dots = units.T @ units
        subset_cache: dict[tuple[int, bytes], np.ndarray | None] = {}

        def _unit_on_mask(col_pos: int, m_ab: np.ndarray, m_key: bytes) -> np.ndarray | None:
            ck = (col_pos, m_key)
            if ck not in subset_cache:
                subset_cache[ck] = _unit_rank_vector(arr[m_ab, f_idx[col_pos]])
            return subset_cache[ck]

        for a in range(p_cnt):
            fi, ca = f_idx[a], int(cnt_act[a])
            for b in range(a + 1, p_cnt):
                n_common = int(common[a, b])
                if n_common < self.min_common_entities:
                    continue
                fj, cb = f_idx[b], int(cnt_act[b])
                if n_common == ca and n_common == cb:
                    rho = float(np.clip(dots[a, b], -1.0, 1.0))
                else:
                    m_ab = masks[:, a] & masks[:, b]
                    m_key = m_ab.tobytes()
                    ua = prepared[a][2] if n_common == ca else _unit_on_mask(a, m_ab, m_key)
                    if ua is None:
                        continue
                    ub = prepared[b][2] if n_common == cb else _unit_on_mask(b, m_ab, m_key)
                    if ub is None:
                        continue
                    rho = float(np.clip(np.dot(ua, ub), -1.0, 1.0))
                self._sum_rho[fi, fj] += rho
                self._sum_rho[fj, fi] += rho
                self._valid_periods[fi, fj] += 1
                self._valid_periods[fj, fi] += 1

    def finalize(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (corr_matrix, valid_period_counts) using equal-weight mean across valid cross-sections."""
        n = self.n_factors
        corr = np.full((n, n), np.nan, dtype=np.float64)
        overlaps = np.zeros((n, n), dtype=np.int64)
        for i in range(n):
            corr[i, i] = 1.0
            overlaps[i, i] = int(self._diag_periods[i])
            for j in range(i + 1, n):
                cnt = int(self._valid_periods[i, j])
                overlaps[i, j] = overlaps[j, i] = cnt
                if cnt >= self.min_valid_periods:
                    corr[i, j] = corr[j, i] = float(np.clip(self._sum_rho[i, j] / cnt, -1.0, 1.0))
        return corr, overlaps


def compute_daily_cross_sectional_spearman(
    cross_sections: Sequence[np.ndarray] | Mapping[Any, np.ndarray],
    *,
    n_factors: int | None = None,
    min_common_entities: int = DEFAULT_MIN_COMMON_ENTITIES,
    min_valid_periods: int = DEFAULT_MIN_VALID_PERIODS,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute daily cross-sectional Spearman correlation averaged over valid cross-sections (I1, I4, I7)."""
    panels = list(cross_sections.values()) if isinstance(cross_sections, Mapping) else list(cross_sections)
    if n_factors is None:
        if not panels:
            raise ValueError("n_factors must be specified when cross_sections is empty")
        n_factors = int(np.asarray(panels[0]).shape[1])
    acc = DailyCrossSectionalSpearmanAccumulator(
        n_factors,
        min_common_entities=min_common_entities,
        min_valid_periods=min_valid_periods,
    )
    for panel in panels:
        acc.add_cross_section(panel)
    return acc.finalize()
