# -*- coding: utf-8 -*-
"""
Quantile ElasticNet via IRLS (Iteratively Reweighted Least Squares)

Solves:
    min_{beta}  (1/n) * sum pinball_loss(y_i - X_i @ beta, tau)
               + alpha * l1_ratio * ||beta||_1
               + 0.5 * alpha * (1 - l1_ratio) * ||beta||_2^2

where pinball_loss(u, tau) = tau * max(u, 0) + (1 - tau) * max(-u, 0).

The IRLS trick recasts the pinball loss as a weighted least squares problem
at each iteration, reusing sklearn's battle-tested ElasticNet coordinate
descent solver.  This preserves exact L1 sparsity (hard zeros) and is
compatible with external sample_weight.

Reference:
    - Chen, Dolado, Gonzalo (2021) "Quantile Factor Models", Econometrica.
    - Hunter & Lange (2000) "Quantile regression via IRLS", J. Comp. Graph. Stat.
"""

from __future__ import annotations

import logging
from typing import List, Optional, Sequence, Union

import numpy as np
from sklearn.linear_model import ElasticNet

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Pinball (quantile) loss utilities
# ---------------------------------------------------------------------------

def pinball_loss(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    quantile: float = 0.8,
) -> float:
    """
    Mean pinball (check / quantile) loss.

    L_tau(u) = tau * max(u, 0) + (1-tau) * max(-u, 0)

    Args:
        y_true: Ground-truth values, shape (n,).
        y_pred: Predicted values, shape (n,).
        quantile: Quantile level in (0, 1).

    Returns:
        Scalar mean pinball loss (lower is better).
    """
    if np.ndim(y_true) != 1 or np.ndim(y_pred) != 1:
        raise ValueError("labels and predictions must be one-dimensional")
    if len(y_true) != len(y_pred):
        raise ValueError("labels and predictions must have equal length")
    residual = y_true - y_pred
    loss = np.where(residual >= 0, quantile * residual, (quantile - 1) * residual)
    return float(np.mean(loss))


def pinball_score(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    quantile: float = 0.8,
) -> float:
    """
    Negated mean pinball loss (higher is better, sklearn convention).
    """
    return -pinball_loss(y_true, y_pred, quantile)


def _weighted_quantile(
    values: np.ndarray,
    quantile: float,
    sample_weight: np.ndarray | None = None,
) -> float:
    """Exact (weighted) empirical quantile for warm-starting the intercept."""
    if sample_weight is None:
        return float(np.quantile(values, quantile))
    positive_mask = sample_weight > 0.0
    v = values[positive_mask]
    w = sample_weight[positive_mask]
    order = np.argsort(v, kind="mergesort")
    v_sorted = v[order]
    cdf = np.cumsum(w[order]) / float(np.sum(w))
    idx = min(int(np.searchsorted(cdf, quantile, side="left")), len(v_sorted) - 1)
    return float(v_sorted[idx])


def _smoothed_mm_objective(
    X: np.ndarray,
    y: np.ndarray,
    coef: np.ndarray,
    intercept: float,
    *,
    tau: float,
    alpha: float,
    l1_ratio: float,
    eps: float,
    sw: np.ndarray | None,
    sw_sum: float,
) -> float:
    """Exact Huber-smoothed convex objective majorized by Hunter-Lange MM."""
    r = y - (X @ coef + intercept)
    abs_r = np.abs(r)
    h = np.where(abs_r <= eps, 0.5 * (r ** 2) / eps + 0.5 * eps, abs_r)
    loss = 0.5 * h + (tau - 0.5) * r
    data_term = float(np.sum(sw * loss)) / sw_sum if sw is not None else float(np.mean(loss))
    reg_term = (
        alpha * l1_ratio * float(np.sum(np.abs(coef)))
        + 0.5 * alpha * (1.0 - l1_ratio) * float(np.sum(coef ** 2))
    )
    return data_term + reg_term


# ---------------------------------------------------------------------------
# QuantileElasticNet
# ---------------------------------------------------------------------------

class QuantileElasticNet:
    """
    Quantile regression with Elastic Net penalty solved via IRLS.

    At each IRLS iteration the pinball loss is locally approximated by a
    weighted least squares objective whose weights depend on the current
    residuals.  The resulting sub-problem is a standard weighted ElasticNet
    which sklearn solves with coordinate descent.

    The API mirrors ``sklearn.linear_model.ElasticNet`` so it can be used
    as a drop-in replacement inside ``QlibLinearWrapper``.

    Parameters
    ----------
    alpha : float, default=1.0
        Regularisation strength (same semantics as sklearn ElasticNet).
    l1_ratio : float, default=0.5
        Mix between L1 and L2 penalty.  1.0 = pure Lasso, 0.0 = pure Ridge.
    quantile : float, default=0.8
        Target quantile in (0, 1).  0.8 focuses on the 80-th percentile.
    max_iter : int, default=10000
        Maximum iterations for the inner ElasticNet coordinate descent.
    max_irls_iter : int, default=30
        Maximum outer IRLS iterations.
    tol : float, default=1e-5
        Convergence tolerance on the largest absolute coefficient or intercept
        change between IRLS steps.
    irls_eps : float, default=1e-5
        Floor for |residual| in the IRLS weight computation (avoids ÷ 0).
    positive : bool, default=False
        If True, force non-negative coefficients.
    random_state : int or None, default=42
        Random seed for reproducibility.
    """

    def __init__(
        self,
        alpha: float = 1.0,
        l1_ratio: float = 0.5,
        quantile: float = 0.8,
        max_iter: int = 10_000,
        max_irls_iter: int = 30,
        tol: float = 1e-5,
        irls_eps: float = 1e-5,
        positive: bool = False,
        random_state: int | None = 42,
    ):
        if not 0 < quantile < 1:
            raise ValueError(f"quantile must be in (0, 1), got {quantile}")

        self.alpha = alpha
        self.l1_ratio = l1_ratio
        self.quantile = quantile
        self.max_iter = max_iter
        self.max_irls_iter = max_irls_iter
        self.tol = tol
        self.irls_eps = irls_eps
        self.positive = positive
        self.random_state = random_state

        # Fitted attributes (set during fit)
        self.coef_: np.ndarray | None = None
        self.intercept_: float = 0.0
        self.n_iter_irls_: int = 0

    # ------------------------------------------------------------------
    # fit
    # ------------------------------------------------------------------
    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> "QuantileElasticNet":
        """
        Fit the model via IRLS.

        Args:
            X: Feature matrix, shape (n_samples, n_features).
            y: Target vector, shape (n_samples,).
            sample_weight: Optional external sample weights, shape (n_samples,).
                           These are multiplied with the IRLS weights at each
                           iteration so both effects compose naturally.

        Returns:
            self
        """
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).ravel()
        n_samples, n_features = X.shape

        sw: np.ndarray | None = None
        if sample_weight is not None:
            sw = np.asarray(sample_weight, dtype=np.float64)
            if sw.ndim != 1 or sw.shape[0] != n_samples:
                raise ValueError(
                    f"sample_weight must be a 1-D array of length {n_samples}, got shape {sw.shape}"
                )
            if not np.all(np.isfinite(sw)) or np.any(sw < 0.0):
                raise ValueError("sample_weight must be finite and non-negative")
            sw_sum = float(np.sum(sw))
            if not np.isfinite(sw_sum) or sw_sum <= 0.0:
                raise ValueError("sample_weight must have a positive sum")
        else:
            sw_sum = float(n_samples)

        # --- Step 0: warm-start with standard ElasticNet (MSE loss) ---
        init_model = ElasticNet(
            alpha=self.alpha,
            l1_ratio=self.l1_ratio,
            max_iter=self.max_iter,
            positive=self.positive,
            random_state=self.random_state,
        )
        init_model.fit(X, y, sample_weight=sw)

        self.coef_ = init_model.coef_.copy()
        # Warm-start intercept at the exact weighted tau-quantile of initial residuals
        # rather than the MSE mean, avoiding slow drift when weight mass clusters near tau.
        self.intercept_ = _weighted_quantile(y - X @ self.coef_, self.quantile, sw)

        # --- Step 1: Hunter & Lange (2000) MM IRLS iterations ---
        tau = self.quantile
        eps = self.irls_eps
        if sw is not None:
            y_mean = float(np.sum(sw * y)) / sw_sum
            y_scale = float(np.sqrt(np.sum(sw * (y - y_mean) ** 2) / sw_sum))
        else:
            y_scale = float(np.std(y))
        # Scale outer stopping tolerance down for small-variance targets (e.g. returns)
        # without ever loosening it above self.tol.
        stop_tol = float(self.tol) * min(1.0, max(y_scale, 1e-6))
        # sklearn ElasticNet.tol is dimensionless (relative to weighted Var(y_tilde));
        # keep it tight so coordinate descent does not stall under large eff_scale.
        inner_tol = max(min(float(self.tol), 1e-8), 1e-12)

        theta0: tuple[np.ndarray, float] | None = None
        theta1: tuple[np.ndarray, float] | None = None

        for iteration in range(1, self.max_irls_iter + 1):
            prev_coef = self.coef_.copy()
            prev_intercept = self.intercept_
            y_pred = X @ self.coef_ + self.intercept_
            residual = y - y_pred

            # Strict quadratic majorizer of smoothed pinball loss:
            #   rho_tau(r) = 0.5 * |r| + (tau - 0.5) * r
            #   d_i = max(|r_i|, eps)
            #   w_i^mm = 1 / (2 * d_i),  y_tilde_i = y_i + (2 * tau - 1) * d_i
            # Symmetric weights prevent sign-flip oscillation around r_i = 0.
            d = np.maximum(np.abs(residual), eps)
            irls_w = 0.5 / d
            y_tilde = y + (2.0 * tau - 1.0) * d

            # Combine with external sample_weight and rescale alpha so sklearn's
            # internal weight normalisation preserves the exact quantile objective.
            combined_w = irls_w * sw if sw is not None else irls_w
            eff_scale = float(np.sum(combined_w)) / sw_sum
            if not np.isfinite(eff_scale) or eff_scale <= 0.0:
                raise ValueError(f"Non-positive effective IRLS weight scale: {eff_scale}")
            combined_mean = float(combined_w.mean())
            norm_w = combined_w / combined_mean if combined_mean > 0.0 else combined_w
            alpha_sub = 0.0 if self.alpha == 0 else float(self.alpha) / eff_scale

            # Solve weighted ElasticNet sub-problem
            sub_model = ElasticNet(
                alpha=alpha_sub,
                l1_ratio=self.l1_ratio,
                max_iter=self.max_iter,
                tol=inner_tol,
                positive=self.positive,
                random_state=self.random_state,
                warm_start=False,
            )
            sub_model.fit(X, y_tilde, sample_weight=norm_w)

            # Convergence check on pure MM step
            mm_coef = sub_model.coef_.copy()
            mm_intercept = float(sub_model.intercept_)
            coef_change = (
                float(np.max(np.abs(mm_coef - prev_coef)))
                if self.coef_.size
                else 0.0
            )
            intercept_change = abs(mm_intercept - prev_intercept)
            self.coef_ = mm_coef
            self.intercept_ = mm_intercept

            if max(coef_change, intercept_change) <= stop_tol:
                self.n_iter_irls_ = iteration
                break

            # Monotone SQUAREM extrapolation (Varadhan & Roland 2008) with strict
            # smoothed-objective safeguard; skipped on the last iteration so the
            # returned coefficients always come from a stabilizing MM ElasticNet step.
            if iteration < self.max_irls_iter:
                if theta0 is None:
                    theta0 = (prev_coef, prev_intercept)
                    theta1 = (mm_coef, mm_intercept)
                else:
                    r1 = np.append(theta1[0] - theta0[0], theta1[1] - theta0[1])
                    r2 = np.append(mm_coef - theta1[0], mm_intercept - theta1[1])
                    v = r2 - r1
                    v_norm = float(np.linalg.norm(v))
                    r1_norm = float(np.linalg.norm(r1))
                    accepted = False
                    if v_norm > 1e-14 and r1_norm > 0.0:
                        step = -min(max(r1_norm / v_norm, 1.0), 100.0)
                        if step < -1.0:
                            f_mm = _smoothed_mm_objective(
                                X, y, mm_coef, mm_intercept,
                                tau=tau, alpha=float(self.alpha),
                                l1_ratio=float(self.l1_ratio), eps=eps,
                                sw=sw, sw_sum=sw_sum,
                            )
                            t0 = np.append(theta0[0], theta0[1])
                            s = step
                            for _ in range(4):
                                cand = t0 - 2.0 * s * r1 + (s * s) * v
                                c_cand = np.maximum(cand[:-1], 0.0) if self.positive else cand[:-1]
                                i_cand = float(cand[-1])
                                f_cand = _smoothed_mm_objective(
                                    X, y, c_cand, i_cand,
                                    tau=tau, alpha=float(self.alpha),
                                    l1_ratio=float(self.l1_ratio), eps=eps,
                                    sw=sw, sw_sum=sw_sum,
                                )
                                if f_cand < f_mm:
                                    self.coef_ = c_cand
                                    self.intercept_ = i_cand
                                    accepted = True
                                    break
                                s = 0.5 * (s - 1.0)
                                if s >= -1.05:
                                    break
                    if accepted:
                        theta0 = None
                        theta1 = None
                    else:
                        theta0 = theta1
                        theta1 = (mm_coef, mm_intercept)
        else:
            self.n_iter_irls_ = self.max_irls_iter

        return self

    # ------------------------------------------------------------------
    # predict / score
    # ------------------------------------------------------------------
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict using the linear model."""
        X = np.asarray(X, dtype=np.float64)
        return X @ self.coef_ + self.intercept_

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """
        Return the negated mean pinball loss (higher is better).

        This differs from ElasticNet.score() which returns R².
        """
        y_pred = self.predict(X)
        return pinball_score(y, y_pred, self.quantile)


# ---------------------------------------------------------------------------
# QuantileElasticNetCV
# ---------------------------------------------------------------------------

class QuantileElasticNetCV:
    """
    Quantile ElasticNet with built-in cross-validated grid search.

    Searches over ``alphas`` x ``l1_ratio`` using mean pinball loss on
    validation folds.  The best (alpha, l1_ratio) is used to refit on the
    full training set.

    The API mirrors ``sklearn.linear_model.ElasticNetCV`` so it can be
    used as a drop-in replacement inside ``QlibLinearWrapper``.

    Parameters
    ----------
    l1_ratio : float or list[float], default=0.5
        L1/L2 mix ratios to search over.
    alphas : array-like or None
        Regularisation strengths to search.  If None a default log-space
        grid is generated.
    quantile : float, default=0.8
        Target quantile in (0, 1).
    cv : int or list of (train_idx, test_idx) tuples, default=5
        Cross-validation strategy.  Accepts pre-computed splits (e.g.
        from PanelPurgedKFold).
    max_iter : int, default=10000
        Max inner ElasticNet iterations.
    max_irls_iter : int, default=30
        Max outer IRLS iterations per model fit.
    tol : float, default=1e-5
        IRLS convergence tolerance.
    positive : bool, default=False
        Force non-negative coefficients.
    random_state : int or None, default=42
        Random seed.
    n_jobs : int, default=1
        Not used (kept for API compatibility).
    """

    def __init__(
        self,
        l1_ratio: float | List[float] = 0.5,
        alphas: np.ndarray | None = None,
        quantile: float = 0.8,
        cv: int | list = 5,
        max_iter: int = 10_000,
        max_irls_iter: int = 30,
        tol: float = 1e-5,
        positive: bool = False,
        random_state: int | None = 42,
        n_jobs: int = 1,
    ):
        self.l1_ratio = l1_ratio if isinstance(l1_ratio, list) else [l1_ratio]
        self.alphas = alphas if alphas is not None else np.logspace(-5, 0, 50)
        self.quantile = quantile
        self.cv = cv
        self.max_iter = max_iter
        self.max_irls_iter = max_irls_iter
        self.tol = tol
        self.positive = positive
        self.random_state = random_state

        # Fitted attributes
        self.alpha_: float = 0.0
        self.l1_ratio_: float = 0.5
        self.coef_: np.ndarray | None = None
        self.intercept_: float = 0.0

    # ------------------------------------------------------------------
    # fit
    # ------------------------------------------------------------------
    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> "QuantileElasticNetCV":
        """
        Run cross-validated grid search then refit on full data.
        """
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).ravel()

        # Build CV splits
        cv_splits = self._resolve_cv_splits(X, y)
        if not cv_splits:
            raise ValueError("No CV folds available for QuantileElasticNetCV")

        # Grid search
        best_score = -np.inf
        best_alpha = float(self.alphas[len(self.alphas) // 2])
        best_l1 = self.l1_ratio[0]
        evaluated_candidates = 0

        for alpha in self.alphas:
            for l1 in self.l1_ratio:
                fold_scores: list[float] = []

                for train_idx, val_idx in cv_splits:
                    X_tr, X_val = X[train_idx], X[val_idx]
                    y_tr, y_val = y[train_idx], y[val_idx]

                    sw_tr = (
                        sample_weight[train_idx]
                        if sample_weight is not None
                        else None
                    )

                    model = QuantileElasticNet(
                        alpha=float(alpha),
                        l1_ratio=float(l1),
                        quantile=self.quantile,
                        max_iter=self.max_iter,
                        max_irls_iter=self.max_irls_iter,
                        tol=self.tol,
                        positive=self.positive,
                        random_state=self.random_state,
                    )

                    try:
                        model.fit(X_tr, y_tr, sample_weight=sw_tr)
                    except Exception:
                        continue

                    # Evaluate on validation fold using pinball score
                    score = model.score(X_val, y_val)
                    if not np.isnan(score):
                        fold_scores.append(score)

                if fold_scores:
                    evaluated_candidates += 1
                    avg = float(np.mean(fold_scores))
                    if avg > best_score:
                        best_score = avg
                        best_alpha = float(alpha)
                        best_l1 = float(l1)

        if not np.isfinite(best_score):
            raise ValueError("No finite winning CV score for QuantileElasticNetCV")

        self.alpha_ = best_alpha
        self.l1_ratio_ = best_l1

        logger.info(
            "[QuantileElasticNetCV] Best params: alpha=%.6f, l1_ratio=%.2f, "
            "pinball_score=%.6f (tau=%.2f)",
            best_alpha, best_l1, best_score, self.quantile,
        )

        # Refit on full data with best params
        final_model = QuantileElasticNet(
            alpha=best_alpha,
            l1_ratio=best_l1,
            quantile=self.quantile,
            max_iter=self.max_iter,
            max_irls_iter=self.max_irls_iter,
            tol=self.tol,
            positive=self.positive,
            random_state=self.random_state,
        )
        final_model.fit(X, y, sample_weight=sample_weight)

        self.coef_ = final_model.coef_
        self.intercept_ = final_model.intercept_
        self.best_score_ = best_score
        self.n_iter_irls_ = final_model.n_iter_irls_
        self.n_splits_ = len(cv_splits)
        self.n_evaluated_candidates_ = evaluated_candidates

        return self

    # ------------------------------------------------------------------
    # predict / score
    # ------------------------------------------------------------------
    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        return X @ self.coef_ + self.intercept_

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        y_pred = self.predict(X)
        return pinball_score(y, y_pred, self.quantile)

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    def _resolve_cv_splits(
        self, X: np.ndarray, y: np.ndarray
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """Convert cv parameter to list of (train_idx, val_idx) tuples."""
        if isinstance(self.cv, list):
            # Pre-computed splits (e.g. from PanelPurgedKFold)
            return self.cv

        # Integer -> KFold-like splitting (sequential, no shuffle for TS data)
        from sklearn.model_selection import KFold

        kf = KFold(n_splits=int(self.cv), shuffle=False)
        return list(kf.split(X, y))
