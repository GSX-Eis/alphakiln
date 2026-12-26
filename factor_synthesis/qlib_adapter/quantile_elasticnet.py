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
from scipy.optimize import lsq_linear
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
    """Exact (weighted) empirical quantile minimizing pinball loss."""
    v = np.asarray(values, dtype=np.float64)
    if sample_weight is None:
        w = np.ones(len(v), dtype=np.float64)
    else:
        positive_mask = sample_weight > 0.0
        v = v[positive_mask]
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


def _smoothed_mm_kkt_check(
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
    positive: bool,
    col_scales: np.ndarray,
    kkt_tol: float,
) -> tuple[bool, float, np.ndarray]:
    """Check first-order KKT optimality and return (is_optimal, g_b, g_coef)."""
    r = y - (X @ coef + intercept)
    d = np.maximum(np.abs(r), eps)
    dloss_dr = 0.5 * (r / d) + (tau - 0.5)
    w_dloss = (sw * dloss_dr) / sw_sum if sw is not None else dloss_dr / sw_sum
    g_b = -float(np.sum(w_dloss))
    if coef.size == 0:
        return abs(g_b) <= kkt_tol, g_b, np.zeros(0, dtype=np.float64)
    g_coef = -(X.T @ w_dloss) + alpha * (1.0 - l1_ratio) * coef
    if abs(g_b) > kkt_tol:
        return False, g_b, g_coef
    alpha_l1 = alpha * l1_ratio
    if positive:
        if np.any(coef < -1e-12):
            return False, g_b, g_coef
        viol = np.where(
            coef > 0.0,
            np.abs(g_coef + alpha_l1),
            np.maximum(-(g_coef + alpha_l1), 0.0),
        )
    else:
        viol = np.where(
            coef > 0.0,
            np.abs(g_coef + alpha_l1),
            np.where(
                coef < 0.0,
                np.abs(g_coef - alpha_l1),
                np.maximum(np.abs(g_coef) - alpha_l1, 0.0),
            ),
        )
    return bool(np.all(viol <= kkt_tol * col_scales)), g_b, g_coef


def _solve_weighted_ridge_subproblem(
    X: np.ndarray,
    y_tilde: np.ndarray,
    combined_w: np.ndarray,
    l2_reg: float,
    positive: bool = False,
) -> tuple[np.ndarray, float]:
    """Column-scaled weighted least-squares / ridge solve when no L1 penalty applies."""
    w_sum = float(np.sum(combined_w))
    x_mean = (combined_w @ X) / w_sum
    y_mean = float(np.sum(combined_w * y_tilde)) / w_sum
    sqrt_w = np.sqrt(combined_w / w_sum)
    Xw = (X - x_mean) * sqrt_w[:, None]
    yw = (y_tilde - y_mean) * sqrt_w
    col_norms = np.hypot(np.linalg.norm(Xw, axis=0), np.sqrt(max(l2_reg, 0.0)))
    active = col_norms > 0.0
    coef = np.zeros(X.shape[1], dtype=np.float64)
    if np.any(active):
        scales = col_norms[active]
        Xw_scaled = Xw[:, active] / scales
        if l2_reg > 0.0:
            A = np.vstack([Xw_scaled, np.diag(np.sqrt(l2_reg) / scales)])
            b = np.concatenate([yw, np.zeros(int(np.sum(active)), dtype=np.float64)])
        else:
            A, b = Xw_scaled, yw
        if positive:
            u = np.maximum(lsq_linear(A, b, bounds=(0.0, np.inf), tol=1e-12).x, 0.0)
        else:
            u, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
        coef[active] = u / scales
    return coef, float(y_mean - x_mean @ coef)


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
        alpha_f = float(self.alpha)
        l1_f = float(self.l1_ratio)
        tau = float(self.quantile)
        tol_f = float(self.tol)
        irls_eps_f = float(self.irls_eps)
        if not np.isfinite(alpha_f) or alpha_f < 0.0:
            raise ValueError(f"alpha must be finite and non-negative, got {self.alpha}")
        if not np.isfinite(l1_f) or not (0.0 <= l1_f <= 1.0):
            raise ValueError(f"l1_ratio must be in [0, 1], got {self.l1_ratio}")
        if not np.isfinite(tau) or not (0.0 < tau < 1.0):
            raise ValueError(f"quantile must be in (0, 1), got {self.quantile}")
        if not np.isfinite(tol_f) or tol_f < 0.0:
            raise ValueError(f"tol must be finite and non-negative, got {self.tol}")
        if not np.isfinite(irls_eps_f) or irls_eps_f <= 0.0:
            raise ValueError(f"irls_eps must be finite and positive, got {self.irls_eps}")
        if int(self.max_iter) < 1 or int(self.max_irls_iter) < 1:
            raise ValueError("max_iter and max_irls_iter must be >= 1")

        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2:
            raise ValueError(f"X must be a 2-D array, got {X.ndim}-D")
        n_samples, n_features = X.shape
        if n_samples == 0:
            raise ValueError("X must contain at least one sample")
        if not np.all(np.isfinite(X)):
            raise ValueError("X contains NaN or infinite values")

        y_arr = np.asarray(y, dtype=np.float64)
        if y_arr.ndim == 2 and y_arr.shape[1] == 1:
            y = y_arr.ravel()
        elif y_arr.ndim == 1:
            y = y_arr
        else:
            raise ValueError(f"y must be 1-D (or column vector), got shape {y_arr.shape}")
        if y.shape[0] != n_samples:
            raise ValueError(f"y length {y.shape[0]} does not match X rows {n_samples}")
        if not np.all(np.isfinite(y)):
            raise ValueError("y contains NaN or infinite values")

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

        active_mask = (sw > 0.0) if sw is not None else np.ones(n_samples, dtype=bool)
        active_X = X[active_mask]
        active_y = y[active_mask]
        if (
            n_features == 0
            or active_X.shape[0] <= 1
            or np.all(active_X == active_X[0])
            or np.all(active_y == active_y[0])
        ):
            self.coef_ = np.zeros(n_features, dtype=np.float64)
            self.intercept_ = _weighted_quantile(y, tau, sw)
            self.n_iter_irls_ = 0
            return self

        if sw is not None:
            y_mean = float(np.sum(sw * y)) / sw_sum
            y_scale = float(np.sqrt(np.sum(sw * (y - y_mean) ** 2) / sw_sum))
            col_scales = np.maximum((sw @ np.abs(X)) / sw_sum, 1e-12)
        else:
            y_scale = float(np.std(y))
            col_scales = np.maximum(np.mean(np.abs(X), axis=0), 1e-12)

        # Adapt smoothing floor to small target scales while keeping self.irls_eps
        # unchanged on normal-scale targets.
        eps_floor = min(irls_eps_f, 1e-12)
        eps_eff = max(min(irls_eps_f, 1e-4 * y_scale), eps_floor)

        # --- Step 0: warm-start with MSE solution + exact weighted quantile intercept ---
        use_direct_wls = alpha_f == 0.0 or l1_f == 0.0
        if use_direct_wls:
            init_w = sw if sw is not None else np.ones(n_samples, dtype=np.float64)
            self.coef_, _ = _solve_weighted_ridge_subproblem(
                X, y, init_w, alpha_f * (1.0 - l1_f), positive=self.positive,
            )
        else:
            init_model = ElasticNet(
                alpha=alpha_f,
                l1_ratio=l1_f,
                max_iter=self.max_iter,
                positive=self.positive,
                random_state=self.random_state,
            )
            init_model.fit(X, y, sample_weight=sw)
            self.coef_ = init_model.coef_.copy()
        self.intercept_ = _weighted_quantile(y - X @ self.coef_, tau, sw)

        # --- Step 1: Hunter & Lange (2000) MM IRLS iterations ---
        stop_tol = tol_f * min(1.0, max(y_scale, eps_eff))
        kkt_tol = max(tol_f, 1e-6)
        inner_tol = max(min(tol_f, 1e-8), 1e-12)

        def _eval_obj(c: np.ndarray, b: float) -> float:
            return _smoothed_mm_objective(
                X, y, c, b, tau=tau, alpha=alpha_f, l1_ratio=l1_f,
                eps=eps_eff, sw=sw, sw_sum=sw_sum,
            )

        def _solve_en_sub(
            y_target: np.ndarray,
            weights: np.ndarray,
            alpha_s: float,
            start_coef: np.ndarray,
            max_it: int,
            tol_v: float,
        ) -> tuple[np.ndarray, float, int]:
            model = ElasticNet(
                alpha=alpha_s,
                l1_ratio=l1_f,
                max_iter=max_it,
                tol=tol_v,
                positive=self.positive,
                random_state=self.random_state,
                warm_start=True,
            )
            model.coef_ = start_coef.copy()
            model.fit(X, y_target, sample_weight=weights)
            return model.coef_.copy(), float(model.intercept_), int(model.n_iter_)

        f_curr = _eval_obj(self.coef_, self.intercept_)
        theta0: tuple[np.ndarray, float] | None = None
        theta1: tuple[np.ndarray, float] | None = None

        for iteration in range(1, self.max_irls_iter + 1):
            prev_coef = self.coef_.copy()
            prev_intercept = self.intercept_
            f_prev = f_curr
            residual = y - (X @ self.coef_ + self.intercept_)

            # Strict quadratic majorizer of smoothed pinball loss:
            #   d_i = max(|r_i|, eps_eff), w_i^mm = 1 / (2 * d_i),
            #   y_tilde_i = y_i + (2 * tau - 1) * d_i.
            d = np.maximum(np.abs(residual), eps_eff)
            irls_w = 0.5 / d
            y_tilde = y + (2.0 * tau - 1.0) * d

            combined_w = irls_w * sw if sw is not None else irls_w
            eff_scale = float(np.sum(combined_w)) / sw_sum
            if not np.isfinite(eff_scale) or eff_scale <= 0.0:
                raise ValueError(f"Non-positive effective IRLS weight scale: {eff_scale}")
            alpha_sub = 0.0 if alpha_f == 0.0 else alpha_f / eff_scale

            if use_direct_wls:
                mm_coef, mm_intercept = _solve_weighted_ridge_subproblem(
                    X, y_tilde, combined_w, alpha_sub * (1.0 - l1_f),
                    positive=self.positive,
                )
                f_mm = _eval_obj(mm_coef, mm_intercept)
            else:
                combined_mean = float(combined_w.mean())
                norm_w = combined_w / combined_mean if combined_mean > 0.0 else combined_w
                mm_coef, mm_intercept, sub_iters = _solve_en_sub(
                    y_tilde, norm_w, alpha_sub, prev_coef, self.max_iter, inner_tol
                )
                f_mm = _eval_obj(mm_coef, mm_intercept)
                if f_mm > f_prev or sub_iters >= self.max_iter:
                    retry_start = mm_coef if f_mm <= f_prev else prev_coef
                    c_retry, i_retry, _ = _solve_en_sub(
                        y_tilde, norm_w, alpha_sub, retry_start,
                        max(self.max_iter * 5, 50_000), min(inner_tol * 0.01, 1e-12),
                    )
                    f_retry = _eval_obj(c_retry, i_retry)
                    if f_retry < f_mm:
                        mm_coef, mm_intercept, f_mm = c_retry, i_retry, f_retry

            # Monotone acceptance guard: never accept an unconverged step that raises objective.
            if f_mm > f_prev:
                d_c = mm_coef - prev_coef
                d_i = mm_intercept - prev_intercept
                for eta in (0.5, 0.25, 0.1, 0.01):
                    c_try = prev_coef + eta * d_c
                    if self.positive:
                        c_try = np.maximum(c_try, 0.0)
                    i_try = prev_intercept + eta * d_i
                    f_try = _eval_obj(c_try, i_try)
                    if f_try <= f_prev:
                        mm_coef, mm_intercept, f_mm = c_try, i_try, f_try
                        break
                else:
                    mm_coef, mm_intercept, f_mm = prev_coef, prev_intercept, f_prev

            # Convergence check on pure MM step (guarded by smoothed-objective KKT residual)
            coef_change = (
                float(np.max(np.abs(mm_coef - prev_coef)))
                if self.coef_.size
                else 0.0
            )
            intercept_change = abs(mm_intercept - prev_intercept)
            self.coef_ = mm_coef
            self.intercept_ = mm_intercept
            f_curr = f_mm

            if max(coef_change, intercept_change) <= stop_tol:
                kkt_ok, g_b, g_coef = _smoothed_mm_kkt_check(
                    X, y, self.coef_, self.intercept_,
                    tau=tau, alpha=alpha_f, l1_ratio=l1_f, eps=eps_eff,
                    sw=sw, sw_sum=sw_sum,
                    positive=self.positive, col_scales=col_scales, kkt_tol=kkt_tol,
                )
                if kkt_ok:
                    self.n_iter_irls_ = iteration
                    break
                if coef_change == 0.0 and intercept_change == 0.0:
                    # Controlled diagonal-scaled proximal-gradient recovery when stalled off KKT.
                    inv_diag = 1.0 / (col_scales ** 2)
                    alpha_l1 = alpha_f * l1_f
                    recovered = False
                    for lr in (1.0, 1e-1, 1e-2, 1e-4, 1e-6, 1e-9, 1e-12):
                        z = self.coef_ - lr * (g_coef * inv_diag)
                        thresh = lr * alpha_l1 * inv_diag
                        if self.positive:
                            c_try = np.maximum(z - thresh, 0.0)
                        else:
                            c_try = np.sign(z) * np.maximum(np.abs(z) - thresh, 0.0)
                        i_try = self.intercept_ - lr * g_b
                        f_try = _eval_obj(c_try, i_try)
                        if f_try < f_curr:
                            self.coef_ = c_try
                            self.intercept_ = i_try
                            f_curr = f_try
                            theta0 = None
                            theta1 = None
                            recovered = True
                            break
                    if not recovered:
                        self.n_iter_irls_ = iteration
                        break
                    continue

            # Monotone SQUAREM extrapolation (Varadhan & Roland 2008) with strict
            # smoothed-objective safeguard; skipped on the last iteration so the
            # returned coefficients always come from a stabilizing MM step.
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
                            t0 = np.append(theta0[0], theta0[1])
                            s = step
                            for _ in range(4):
                                cand = t0 - 2.0 * s * r1 + (s * s) * v
                                c_cand = np.maximum(cand[:-1], 0.0) if self.positive else cand[:-1]
                                i_cand = float(cand[-1])
                                f_cand = _eval_obj(c_cand, i_cand)
                                if f_cand < f_mm:
                                    self.coef_ = c_cand
                                    self.intercept_ = i_cand
                                    f_curr = f_cand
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
