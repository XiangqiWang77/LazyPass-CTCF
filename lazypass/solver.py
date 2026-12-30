"""Weighted regression utilities for the sequence probes.

The spectral ridge calculation gives leave-one-out predictions with a free
intercept. Iterative updates use a likelihood score and a working curvature.
A finite number of these steps need not reach the likelihood optimum.
The original multi-assay substitution and outcome modes are retained.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import betaln, digamma, expit, gammaln, polygamma

from .constants import BASES, BASE_TO_IDX, RC_SNV_IDX, SNV_CLASSES, SNV_TO_IDX


def smoothed_log_ratio(
    c_ref: np.ndarray, c_alt: np.ndarray, alpha: float = 0.5
) -> np.ndarray:
    """Compute Haldane-Anscombe smoothed allelic log-ratio: log((c_alt + a) / (c_ref + a))."""
    c_ref = np.asarray(c_ref, dtype=np.float64)
    c_alt = np.asarray(c_alt, dtype=np.float64)
    return np.log((c_alt + alpha) / (c_ref + alpha))


def beta_binomial_logpmf(
    k: np.ndarray, n: np.ndarray, p: np.ndarray, rho: float
) -> np.ndarray:
    """Vectorized exact Beta-Binomial log-PMF parameterized by mean p and dispersion rho in [0, 1).

    When rho <= 1e-9, smoothly reduces to exact Binomial log-PMF.
    """
    k = np.asarray(k, dtype=np.float64)
    n = np.asarray(n, dtype=np.float64)
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    log_comb = gammaln(n + 1.0) - gammaln(k + 1.0) - gammaln(n - k + 1.0)
    if rho <= 1e-9:
        return log_comb + k * np.log(p) + (n - k) * np.log(1.0 - p)
    m = (1.0 - rho) / rho  # concentration parameter M = alpha + beta
    a = np.maximum(m * p, 1e-9)
    b = np.maximum(m * (1.0 - p), 1e-9)
    return log_comb + betaln(k + a, n - k + b) - betaln(a, b)


def estimate_beta_binomial_rho(
    c_ref: np.ndarray,
    c_alt: np.ndarray,
    p_hat: Optional[np.ndarray] = None,
    max_rho: float = 0.35,
    max_samples: int = 50000,
) -> float:
    """Estimate Beta-Binomial overdispersion rho via marginal MLE on training counts."""
    c_ref = np.asarray(c_ref, dtype=np.float64)
    c_alt = np.asarray(c_alt, dtype=np.float64)
    n = c_ref + c_alt
    if p_hat is None:
        p = np.full_like(n, 0.5)
    else:
        p = np.clip(np.asarray(p_hat, dtype=np.float64), 1e-5, 1.0 - 1e-5)

    if len(n) > max_samples:
        rng = np.random.default_rng(42)
        idx = rng.choice(len(n), size=max_samples, replace=False)
        c_alt, n, p = c_alt[idx], n[idx], p[idx]

    def neg_ll(rho: float) -> float:
        return -float(np.mean(beta_binomial_logpmf(c_alt, n, p, rho)))

    res = minimize_scalar(neg_ll, bounds=(1e-6, max_rho), method="bounded")
    rho_hat = float(res.x)
    # Check boundary rho=0
    if neg_ll(0.0) <= neg_ll(rho_hat):
        return 0.0
    return rho_hat


def beta_binomial_depth_weights(
    c_ref: np.ndarray,
    c_alt: np.ndarray,
    rho: float,
    fisher_scale: float = 0.25,
) -> np.ndarray:
    """Compute Beta-Binomial Fisher-information depth weights at null p=0.5.

    omega_i = fisher_scale * n_i / (1 + rho * (n_i - 1)).
    Using fisher_scale=0.25 aligns the scale of Stage 3a weighted ridge exactly
    with Stage 3b IRLS Fisher weights W_i = n_i * p_i * (1 - p_i) / (1 + rho*(n_i - 1)).
    """
    n = np.asarray(c_ref, dtype=np.float64) + np.asarray(c_alt, dtype=np.float64)
    return fisher_scale * n / (1.0 + rho * np.maximum(n - 1.0, 0.0))


@dataclass
class RidgeHeadResult:
    """Solved parameters and LOOCV diagnostics for a single weighted ridge head."""
    w: np.ndarray
    b: float
    lam: float
    loocv_mse: float
    loocv_grid: Optional[np.ndarray] = None
    lam_grid: Optional[np.ndarray] = None
    n_train: int = 0
    irls_iters: int = 0
    fit_time_sec: float = 0.0


def solve_weighted_ridge_svd_loocv(
    Z: np.ndarray,
    y: np.ndarray,
    omega: np.ndarray,
    lam_grid: Optional[np.ndarray] = None,
    standardize: bool = False,
    loo_betabinom: Optional[Tuple[np.ndarray, np.ndarray, float]] = None,
) -> RidgeHeadResult:
    """Weighted ridge with spectral leave-one-out cross-validation."""
    t0 = time.perf_counter()
    Z = np.asarray(Z, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    omega = np.asarray(omega, dtype=np.float64)
    n, d = Z.shape

    if lam_grid is None:
        lam_grid = np.logspace(-2, 9, 55)
    lam_grid = np.asarray(lam_grid, dtype=np.float64)

    w_sum = float(np.sum(omega))
    if n < 3 or w_sum <= 0.0:
        b_mean = float(np.sum(omega * y) / max(w_sum, 1e-12)) if n > 0 else 0.0
        return RidgeHeadResult(
            w=np.zeros(d, dtype=np.float64),
            b=b_mean,
            lam=float(lam_grid[-1]),
            loocv_mse=float("inf"),
            n_train=n,
            fit_time_sec=time.perf_counter() - t0,
        )

    z_mean = (omega[:, None] * Z).sum(axis=0) / w_sum
    y_mean = float((omega * y).sum() / w_sum)
    Zc = Z - z_mean[None, :]
    yc = y - y_mean

    if standardize:
        z_var = (omega[:, None] * (Zc ** 2)).sum(axis=0) / w_sum
        z_scale = np.sqrt(np.maximum(z_var, 1e-8))
        Zc = Zc / z_scale[None, :]
    else:
        z_scale = None

    sqrt_w = np.sqrt(omega)
    Z_tilde = sqrt_w[:, None] * Zc
    y_tilde = sqrt_w * yc
    u0 = sqrt_w / np.sqrt(w_sum)
    h_intercept = u0 ** 2

    # Exact spectral decomposition via Primal (d x d) or Dual (n x n) symmetric eigh:
    # Use the smaller Gram matrix for the spectral decomposition.
    # Use Dual whenever n <= int(1.05 * d) so high-leverage (n ~ d) regimes also get
    # cancellation-free (I - H) = lam * P_perp (K + lam I)^{-1} P_perp precision!
    if n > int(1.05 * d):
        G = Z_tilde.T @ Z_tilde  # (d, d) symmetric PSD
        evals, V = np.linalg.eigh(G)
        s2 = np.maximum(evals, 0.0)
        Q = Z_tilde @ V  # (n, d) = U @ diag(s)
        Qty = Q.T @ y_tilde  # (d,)
        inv_den = 1.0 / (s2[:, None] + lam_grid[None, :])  # (d, G)
        y_tilde_hat = Q @ (inv_den * Qty[:, None])  # (n, G)
        res_tilde = y_tilde[:, None] - y_tilde_hat  # (n, G)
        H_diag = h_intercept[:, None] + (Q ** 2) @ inv_den  # (n, G)
        one_minus_H = np.maximum(1.0 - H_diag, 1e-12)
        loo_res_tilde = res_tilde / one_minus_H
    else:
        K = Z_tilde @ Z_tilde.T  # (n, n) symmetric PSD Gram matrix
        evals, U = np.linalg.eigh(K)
        s2 = np.maximum(evals, 0.0)
        # Deflate exact null-space intercept direction u0 before squaring:
        # (I - H)_{ii} = sum_k (P_perp U)_{ik}^2 * (lam / (s_k^2 + lam)) >= 0
        # Pure sum of non-negative terms -> zero catastrophic cancellation even as lam -> 0+!
        U_perp = U - np.outer(u0, u0 @ U)
        Uty = U_perp.T @ y_tilde  # (n,)
        inv_den = 1.0 / (s2[:, None] + lam_grid[None, :])  # (n, G)
        # Factor of lam cancels analytically in res_tilde / (1 - H_diag)!
        res_over_lam = U_perp @ (inv_den * Uty[:, None])  # (n, G)
        omh_over_lam = np.maximum((U_perp ** 2) @ inv_den, 1e-15)  # (n, G)
        loo_res_tilde = res_over_lam / omh_over_lam

    loo_wmse = np.sum(loo_res_tilde ** 2, axis=0) / w_sum

    if loo_betabinom is not None:
        cr_bb, ca_bb, rho_bb = loo_betabinom
        n_bb = np.asarray(cr_bb, dtype=np.float64) + np.asarray(ca_bb, dtype=np.float64)
        ca_f = np.asarray(ca_bb, dtype=np.float64)
        y_loo = np.clip(y[:, None] - loo_res_tilde / np.maximum(sqrt_w[:, None], 1e-12), -8.0, 8.0)
        p_loo = np.clip(expit(y_loo), 1e-7, 1.0 - 1e-7)
        # Constant log-combinatorial term (computed once for speed!)
        log_comb = gammaln(n_bb + 1.0) - gammaln(ca_f + 1.0) - gammaln(n_bb - ca_f + 1.0)
        mean_log_comb = float(np.mean(log_comb))
        if rho_bb <= 1e-9:
            ll_var = np.mean(ca_f[:, None] * np.log(p_loo) + (n_bb - ca_f)[:, None] * np.log(1.0 - p_loo), axis=0)
        else:
            m_bb = (1.0 - rho_bb) / rho_bb
            a_bb = np.maximum(m_bb * p_loo, 1e-9)
            b_bb = np.maximum(m_bb * (1.0 - p_loo), 1e-9)
            ll_var = np.mean(betaln(ca_f[:, None] + a_bb, (n_bb - ca_f)[:, None] + b_bb) - betaln(a_bb, b_bb), axis=0)
        loo_crit = -(mean_log_comb + ll_var)
        best_idx = int(np.argmin(loo_crit))
    else:
        loo_crit = loo_wmse
        best_idx = int(np.argmin(loo_wmse))
    best_lam = float(lam_grid[best_idx])

    if n > int(1.05 * d):
        w_scaled = V @ (Qty / (s2 + best_lam))
    else:
        alpha_dual = U_perp @ (Uty / (s2 + best_lam))
        w_scaled = Z_tilde.T @ alpha_dual

    w_opt = (w_scaled / z_scale) if z_scale is not None else w_scaled
    b_opt = float(y_mean - np.dot(z_mean, w_opt))

    return RidgeHeadResult(
        w=w_opt,
        b=b_opt,
        lam=best_lam,
        loocv_mse=float(loo_crit[best_idx]),
        loocv_grid=loo_crit,
        lam_grid=lam_grid,
        n_train=n,
        irls_iters=0,
        fit_time_sec=time.perf_counter() - t0,
    )


def refine_head_irls_betabinom(
    Z: np.ndarray,
    c_ref: np.ndarray,
    c_alt: np.ndarray,
    rho: float,
    w_init: np.ndarray,
    b_init: float,
    lam: float,
    n_iters: int = 3,
    w_prior: Optional[np.ndarray] = None,
    eta_clip: float = 8.0,
    exact_bb: bool = True,
) -> Tuple[np.ndarray, float, int]:
    """Refine a ridge estimate with a count likelihood score and working curvature."""
    Z = np.asarray(Z, dtype=np.float64)
    c_ref = np.asarray(c_ref, dtype=np.float64)
    c_alt = np.asarray(c_alt, dtype=np.float64)
    n = c_ref + c_alt
    inv_disp = 1.0 / (1.0 + rho * np.maximum(n - 1.0, 0.0))
    N, d = Z.shape
    use_exact = exact_bb and (rho > 1e-7)
    M = (1.0 - rho) / rho if use_exact else 0.0

    w = np.asarray(w_init, dtype=np.float64).copy()
    b = float(b_init)
    w_prior = np.zeros(d, dtype=np.float64) if w_prior is None else np.asarray(w_prior, dtype=np.float64)

    def penalized_obj(w_vec: np.ndarray, b_val: float) -> float:
        eta = np.clip(Z @ w_vec + b_val, -eta_clip, eta_clip)
        if use_exact:
            ll = float(np.sum(beta_binomial_logpmf(c_alt, n, expit(eta), rho)))
        else:
            log_p = -np.logaddexp(0.0, -eta)
            log_1mp = -np.logaddexp(0.0, eta)
            ll = float(np.sum(inv_disp * (c_alt * log_p + c_ref * log_1mp)))
        diff = w_vec - w_prior
        return ll - 0.5 * lam * float(np.dot(diff, diff))

    cur_obj = penalized_obj(w, b)
    iters_done = 0

    for _ in range(n_iters):
        eta = np.clip(Z @ w + b, -eta_clip, eta_clip)
        p_safe = np.clip(expit(eta), 1e-5, 1.0 - 1e-5)
        pq = p_safe * (1.0 - p_safe)

        if use_exact:
            a_i = M * p_safe
            b_i = M * (1.0 - p_safe)
            g_eta = M * pq * (digamma(c_alt + a_i) - digamma(c_ref + b_i) - digamma(a_i) + digamma(b_i))
            curv_p = np.maximum(
                polygamma(1, a_i) + polygamma(1, b_i) - polygamma(1, c_alt + a_i) - polygamma(1, c_ref + b_i),
                1e-6,
            )
            W = np.maximum((M * pq) ** 2 * curv_p, 1e-8)
        else:
            W = np.maximum(n * pq * inv_disp, 1e-9)
            g_eta = inv_disp * (c_alt - n * p_safe)

        g_w = Z.T @ g_eta - lam * (w - w_prior)
        g_b = float(np.sum(g_eta))
        W_sum = float(np.sum(W))
        z_bar = (W[:, None] * Z).sum(axis=0) / W_sum
        Zc = Z - z_bar[None, :]
        rhs = g_w - z_bar * g_b

        if N >= d:
            H_ww = (Zc.T * W[None, :]) @ Zc
            H_ww.flat[:: d + 1] += lam
            try:
                dw = np.linalg.solve(H_ww, rhs)
            except np.linalg.LinAlgError:
                dw = np.linalg.lstsq(H_ww, rhs, rcond=None)[0]
        else:
            A = np.sqrt(W)[:, None] * Zc
            G = A @ A.T
            G.flat[:: N + 1] += lam
            dw = (rhs - A.T @ np.linalg.solve(G, A @ rhs)) / lam

        db = (g_b - float(np.dot(z_bar, dw)) * W_sum) / W_sum
        step = 1.0
        accepted = False
        for _ls in range(6):
            w_new = w + step * dw
            b_new = b + step * db
            new_obj = penalized_obj(w_new, b_new)
            if new_obj >= cur_obj - 1e-9:
                w, b, cur_obj = w_new, b_new, new_obj
                accepted = True
                break
            step *= 0.5
        iters_done += 1
        if not accepted or step * float(np.linalg.norm(dw)) < 1e-6:
            break

    return w, b, iters_done


def refine_head_irls_logistic(
    Z: np.ndarray,
    y_bin: np.ndarray,
    w_init: np.ndarray,
    b_init: float,
    lam: float,
    n_iters: int = 5,
    sample_weight: Optional[np.ndarray] = None,
    w_prior: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, float, int]:
    """Penalized Logistic IRLS (exact special case of Beta-Binomial with n=1, rho=0)."""
    y_bin = np.asarray(y_bin, dtype=np.float64)
    if sample_weight is None:
        c_alt = y_bin
        c_ref = 1.0 - y_bin
    else:
        sw = np.asarray(sample_weight, dtype=np.float64)
        c_alt = sw * y_bin
        c_ref = sw * (1.0 - y_bin)
    return refine_head_irls_betabinom(
        Z=Z,
        c_ref=c_ref,
        c_alt=c_alt,
        rho=0.0,
        w_init=w_init,
        b_init=b_init,
        lam=lam,
        n_iters=n_iters,
        w_prior=w_prior,
    )


class LazyPassModel:
    """Complete LazyPass Stage 2 + Stage 3 + Stage 4 model.

    Supports:
      - weighting: "betabinom" (default), "binomial" (rho=0), "unweighted" (omega=1)
      - decoupling: "block_12" (independent 12 heads), "hierarchical" (shared+ref+alt+pair),
                    "rc_coupled" (exact strand-symmetric 6-pair with paired RC features),
                    "shared_only" (ablation: single global head ignoring substitution type)
      - irls_iters: 0 (1-step closed-form ridge) or 3 (three count-likelihood updates)
      - task: "allelic_counts" (EN-TEx), "regression" (MPRA), "binary" (GTEx eQTL / TraitGym)
    """

    def __init__(
        self,
        decoupling: str = "block_12",
        weighting: str = "betabinom",
        rho: Optional[float] = None,  # None -> auto-estimate MLE from training counts
        alpha: float = 0.5,
        irls_iters: int = 3,
        task: str = "allelic_counts",
        lam_grid: Optional[np.ndarray] = None,
        standardize: bool = False,
    ):
        self.decoupling = decoupling
        self.weighting = weighting
        self.rho_param = rho
        self.rho_: float = 0.0
        self.alpha = alpha
        self.irls_iters = irls_iters
        self.task = task
        self.lam_grid = lam_grid if lam_grid is not None else np.logspace(-2, 9, 55)
        self.standardize = standardize

        # Learned parameters: W_ has shape (12, D), b_ has shape (12,)
        self.W_: Optional[np.ndarray] = None
        self.b_: Optional[np.ndarray] = None
        self.head_diagnostics_: Dict[str, RidgeHeadResult] = {}
        self.fit_time_sec_: float = 0.0
        self.dim_: int = 0

    def _compute_targets_and_weights(
        self,
        c_ref: Optional[np.ndarray],
        c_alt: Optional[np.ndarray],
        y: Optional[np.ndarray],
        sample_weight: Optional[np.ndarray],
    ) -> Tuple[np.ndarray, np.ndarray]:
        if self.task == "allelic_counts":
            assert c_ref is not None and c_alt is not None
            y_target = smoothed_log_ratio(c_ref, c_alt, alpha=self.alpha)
            if self.weighting == "unweighted":
                self.rho_ = 0.0
                omega = np.full(len(y_target), 0.25, dtype=np.float64)
            elif self.weighting == "binomial":
                self.rho_ = 0.0
                omega = beta_binomial_depth_weights(c_ref, c_alt, rho=0.0, fisher_scale=0.25)
            elif self.weighting == "betabinom":
                if self.rho_param is None:
                    self.rho_ = estimate_beta_binomial_rho(c_ref, c_alt)
                else:
                    self.rho_ = float(self.rho_param)
                omega = beta_binomial_depth_weights(c_ref, c_alt, rho=self.rho_, fisher_scale=0.25)
            else:
                raise ValueError(f"Unknown weighting: {self.weighting}")
            return y_target, omega

        elif self.task == "regression":
            assert y is not None
            y_target = np.asarray(y, dtype=np.float64)
            self.rho_ = 0.0
            if sample_weight is not None and self.weighting != "unweighted":
                omega = np.asarray(sample_weight, dtype=np.float64)
            else:
                omega = np.ones(len(y_target), dtype=np.float64)
            return y_target, omega

        elif self.task == "binary":
            assert y is not None
            y_bin = np.asarray(y, dtype=np.float64)
            self.rho_ = 0.0
            # Map binary {0, 1} to logit-scale linearized target +-2 for 1-step init
            p_bar = np.clip(float(np.mean(y_bin)), 1e-4, 1.0 - 1e-4)
            eta0 = np.log(p_bar / (1.0 - p_bar))
            y_target = eta0 + (y_bin - p_bar) / (p_bar * (1.0 - p_bar))
            if sample_weight is not None and self.weighting != "unweighted":
                omega = np.asarray(sample_weight, dtype=np.float64) * (p_bar * (1.0 - p_bar))
            else:
                omega = np.full(len(y_bin), p_bar * (1.0 - p_bar), dtype=np.float64)
            return y_target, omega
        else:
            raise ValueError(f"Unknown task: {self.task}")

    def _fit_single_head(
        self,
        Z_sub: np.ndarray,
        y_sub: np.ndarray,
        omega_sub: np.ndarray,
        c_ref_sub: Optional[np.ndarray],
        c_alt_sub: Optional[np.ndarray],
        y_bin_sub: Optional[np.ndarray],
        sw_sub: Optional[np.ndarray],
        w_prior: Optional[np.ndarray] = None,
        b_prior: float = 0.0,
    ) -> RidgeHeadResult:
        if w_prior is not None:
            y_res = y_sub - (Z_sub @ w_prior + b_prior)
            loo_bb = None
        else:
            y_res = y_sub
            loo_bb = (
                (c_ref_sub, c_alt_sub, self.rho_)
                if (self.task == "allelic_counts" and self.weighting != "unweighted" and c_ref_sub is not None)
                else None
            )

        res = solve_weighted_ridge_svd_loocv(
            Z_sub, y_res, omega_sub, lam_grid=self.lam_grid, standardize=self.standardize, loo_betabinom=loo_bb
        )
        w = res.w + (w_prior if w_prior is not None else 0.0)
        b = res.b + b_prior

        if self.irls_iters > 0 and len(y_sub) >= 10:
            if self.task == "allelic_counts" and self.weighting != "unweighted":
                assert c_ref_sub is not None and c_alt_sub is not None
                w, b, iters = refine_head_irls_betabinom(
                    Z=Z_sub,
                    c_ref=c_ref_sub,
                    c_alt=c_alt_sub,
                    rho=self.rho_,
                    w_init=w,
                    b_init=b,
                    lam=res.lam,
                    n_iters=self.irls_iters,
                    w_prior=w_prior,
                    exact_bb=True,
                )
                res.irls_iters = iters
            elif self.task == "binary":
                assert y_bin_sub is not None
                w, b, iters = refine_head_irls_logistic(
                    Z=Z_sub,
                    y_bin=y_bin_sub,
                    w_init=w,
                    b_init=b,
                    lam=res.lam,
                    n_iters=self.irls_iters,
                    sample_weight=sw_sub,
                    w_prior=w_prior,
                )
                res.irls_iters = iters

        res.w = w
        res.b = b
        return res

    def fit(
        self,
        Z: np.ndarray,
        snv_idx: np.ndarray,
        c_ref: Optional[np.ndarray] = None,
        c_alt: Optional[np.ndarray] = None,
        y: Optional[np.ndarray] = None,
        sample_weight: Optional[np.ndarray] = None,
        Z_rc: Optional[np.ndarray] = None,
    ) -> "LazyPassModel":
        """Fit LazyPass model on training features Z (N, D) and SNV indices snv_idx (N,)."""
        t0 = time.perf_counter()
        Z = np.asarray(Z, dtype=np.float64)
        snv_idx = np.asarray(snv_idx, dtype=np.int64)
        N, D = Z.shape
        self.dim_ = D

        # For RC-coupled mode, double the training set with exact strand-conjugate views
        if self.decoupling == "rc_coupled":
            if Z_rc is None:
                raise ValueError("rc_coupled mode requires Z_rc (reverse-complement features).")
            Z_rc = np.asarray(Z_rc, dtype=np.float64)
            Z = np.concatenate([Z, Z_rc], axis=0)
            snv_idx = np.concatenate([snv_idx, RC_SNV_IDX[snv_idx]], axis=0)
            if c_ref is not None:
                c_ref = np.concatenate([c_ref, c_ref], axis=0)
            if c_alt is not None:
                c_alt = np.concatenate([c_alt, c_alt], axis=0)
            if y is not None:
                y = np.concatenate([y, y], axis=0)
            if sample_weight is not None:
                sample_weight = np.concatenate([sample_weight, sample_weight], axis=0)

        y_target, omega = self._compute_targets_and_weights(c_ref, c_alt, y, sample_weight)
        y_bin = np.asarray(y, dtype=np.float64) if self.task == "binary" else None

        self.W_ = np.zeros((12, D), dtype=np.float64)
        self.b_ = np.zeros(12, dtype=np.float64)
        self.head_diagnostics_ = {}

        if self.decoupling == "shared_only":
            # Ablation: ignore substitution type completely (1 global head)
            res = self._fit_single_head(Z, y_target, omega, c_ref, c_alt, y_bin, sample_weight)
            self.W_[:] = res.w[None, :]
            self.b_[:] = res.b
            self.head_diagnostics_["shared"] = res

        elif self.decoupling in ("block_12", "rc_coupled"):
            # Stage 2: Exact block-diagonal decoupling into 12 independent heads
            # (In rc_coupled, heads s and rc(s) see identical augmented data, guaranteeing
            # exact reverse-complement symmetry!)
            for s_idx, s_name in enumerate(SNV_CLASSES):
                mask = snv_idx == s_idx
                if int(np.sum(mask)) == 0:
                    continue
                res = self._fit_single_head(
                    Z[mask],
                    y_target[mask],
                    omega[mask],
                    c_ref[mask] if c_ref is not None else None,
                    c_alt[mask] if c_alt is not None else None,
                    y_bin[mask] if y_bin is not None else None,
                    sample_weight[mask] if sample_weight is not None else None,
                )
                self.W_[s_idx] = res.w
                self.b_[s_idx] = res.b
                self.head_diagnostics_[s_name] = res

        elif self.decoupling == "hierarchical":
            # Stage 2b: Clean 1-Level Empirical-Bayes Shrinkage toward shared parent w_global
            loo_bb_all = (
                (c_ref, c_alt, self.rho_)
                if (self.task == "allelic_counts" and self.weighting != "unweighted" and c_ref is not None)
                else None
            )
            res_global = solve_weighted_ridge_svd_loocv(
                Z, y_target, omega, lam_grid=self.lam_grid, standardize=self.standardize, loo_betabinom=loo_bb_all
            )
            self.head_diagnostics_["global"] = res_global
            w_prior = res_global.w
            b_prior = res_global.b

            for s_idx, s_name in enumerate(SNV_CLASSES):
                mask = snv_idx == s_idx
                if int(np.sum(mask)) < 5:
                    self.W_[s_idx] = w_prior
                    self.b_[s_idx] = b_prior
                    continue
                res = self._fit_single_head(
                    Z[mask],
                    y_target[mask],
                    omega[mask],
                    c_ref[mask] if c_ref is not None else None,
                    c_alt[mask] if c_alt is not None else None,
                    y_bin[mask] if y_bin is not None else None,
                    sample_weight[mask] if sample_weight is not None else None,
                    w_prior=w_prior,
                    b_prior=b_prior,
                )
                self.W_[s_idx] = res.w
                self.b_[s_idx] = res.b
                self.head_diagnostics_[s_name] = res
        else:
            raise ValueError(f"Unknown decoupling mode: {self.decoupling}")

        self.fit_time_sec_ = time.perf_counter() - t0
        return self

    def predict(
        self,
        Z: np.ndarray,
        snv_idx: np.ndarray,
        Z_rc: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """O(1) inference: inner product of Z with the matched substitution head."""
        assert self.W_ is not None and self.b_ is not None
        Z = np.asarray(Z, dtype=np.float64)
        snv_idx = np.asarray(snv_idx, dtype=np.int64)
        preds = np.einsum("nd,nd->n", Z, self.W_[snv_idx]) + self.b_[snv_idx]
        if Z_rc is not None:
            Z_rc = np.asarray(Z_rc, dtype=np.float64)
            rc_idx = RC_SNV_IDX[snv_idx]
            preds_rc = np.einsum("nd,nd->n", Z_rc, self.W_[rc_idx]) + self.b_[rc_idx]
            preds = 0.5 * (preds + preds_rc)
        return preds

    def predict_proba(
        self,
        Z: np.ndarray,
        snv_idx: np.ndarray,
        Z_rc: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Predict alt-allele probability (allelic_counts) or positive class prob (binary)."""
        return expit(self.predict(Z, snv_idx, Z_rc=Z_rc))

    def predict_all_12(self, Z: np.ndarray) -> np.ndarray:
        """Stage 4: Single matrix multiplication Z @ W^T + b -> (N, 12) all-substitution scores."""
        assert self.W_ is not None and self.b_ is not None
        Z = np.asarray(Z, dtype=np.float64)
        return Z @ self.W_.T + self.b_[None, :]
