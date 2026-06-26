# ---------------------------------------------------------------------------
# Toyv4 methods — Gold-only, naive, Classic PPI, PPI++, diagnostic lambda
# ---------------------------------------------------------------------------
from __future__ import annotations

import numpy as np
from scipy.stats import norm


def require_ppi() -> None:
    try: from ppi_py import ppi_mean_ci, ppi_mean_pointestimate  # noqa: F401
    except ImportError: raise RuntimeError("Install requirements.txt (includes ppi-python==0.2.3).")


def gold_ci(y: np.ndarray, alpha: float) -> tuple[float, float, float]:
    y = np.asarray(y, float).reshape(-1)
    point = float(y.mean()); se = float(y.std(ddof=1) / np.sqrt(y.size))
    z = norm.ppf(1 - alpha / 2); return point, point - z * se, point + z * se


def naive_ci(yhat_u: np.ndarray, alpha: float) -> tuple[float, float, float]:
    return gold_ci(yhat_u, alpha)


def classic_ppi_pointestimate(y: np.ndarray, yhat: np.ndarray, yhat_u: np.ndarray) -> float:
    return float(np.asarray(yhat_u, float).mean() + (np.asarray(y, float) - np.asarray(yhat, float)).mean())


def ppi_ci(y: np.ndarray, yhat: np.ndarray, yhat_u: np.ndarray, alpha: float, lam: float) -> tuple[float, float, float]:
    lam = float(lam)
    if np.isclose(lam, 0.0): return gold_ci(y, alpha)
    require_ppi()
    from ppi_py import ppi_mean_ci, ppi_mean_pointestimate
    point = classic_ppi_pointestimate(y, yhat, yhat_u) if np.isclose(lam, 1.0) else float(np.asarray(ppi_mean_pointestimate(y, yhat, yhat_u, lam=lam)).reshape(-1)[0])
    low, high = ppi_mean_ci(y, yhat, yhat_u, alpha=alpha, lam=lam)
    return point, float(np.asarray(low).reshape(-1)[0]), float(np.asarray(high).reshape(-1)[0])


def ppi_plus_ci(y: np.ndarray, yhat: np.ndarray, yhat_u: np.ndarray, alpha: float) -> tuple[float, float, float]:
    require_ppi()
    from ppi_py import ppi_mean_ci, ppi_mean_pointestimate
    point = float(np.asarray(ppi_mean_pointestimate(y, yhat, yhat_u, lam=None)).reshape(-1)[0])
    low, high = ppi_mean_ci(y, yhat, yhat_u, alpha=alpha, lam=None)
    return point, float(np.asarray(low).reshape(-1)[0]), float(np.asarray(high).reshape(-1)[0])


def estimate_lambda_mean(y: np.ndarray, yhat: np.ndarray, yhat_u: np.ndarray) -> float:
    y = np.asarray(y, float).reshape(-1); yhat = np.asarray(yhat, float).reshape(-1); yhat_u = np.asarray(yhat_u, float).reshape(-1)
    n, N = y.size, yhat_u.size
    point_lam1 = yhat_u.mean() + (y - yhat).mean()
    grads = y - point_lam1; grads_hat = yhat - point_lam1; grads_hat_u = yhat_u - point_lam1
    cov_grads = 2.0 * np.mean((grads - grads.mean()) * (grads_hat - grads_hat.mean()))
    var_hat = np.var(np.concatenate([grads_hat, grads_hat_u]), ddof=1)
    denom = 2.0 * (1.0 + n / N) * var_hat
    if not np.isfinite(denom) or denom <= 0: return 0.0
    return float(np.clip(cov_grads / denom, 0.0, 1.0))


METHOD_ORDER = ["Gold-only", "Classic PPI", "PPI++", "naive"]
VALID_METHODS = ["Gold-only", "Classic PPI", "PPI++"]


def build_method_rows(y: np.ndarray, phat_l: np.ndarray, phat_u: np.ndarray, alpha: float, theta: float) -> list[dict]:
    rows = []
    p, l, h = gold_ci(y, alpha)
    rows.append({"method": "Gold-only", "method_role": "valid_inferential", "estimate": float(p), "ci_low": float(l), "ci_high": float(h), "ci_width": float(h-l), "covered": bool(l <= theta <= h), "lambda_used": np.nan, "lambda_source": "not_applicable", "invalid_if_proxy_biased": False})
    p, l, h = naive_ci(phat_u, alpha)
    rows.append({"method": "naive", "method_role": "diagnostic_invalid_if_proxy_biased", "estimate": float(p), "ci_low": float(l), "ci_high": float(h), "ci_width": float(h-l), "covered": bool(l <= theta <= h), "lambda_used": np.nan, "lambda_source": "not_applicable", "invalid_if_proxy_biased": True})
    p, l, h = ppi_ci(y, phat_l, phat_u, alpha, lam=1.0)
    rows.append({"method": "Classic PPI", "method_role": "valid_inferential", "estimate": float(p), "ci_low": float(l), "ci_high": float(h), "ci_width": float(h-l), "covered": bool(l <= theta <= h), "lambda_used": 1.0, "lambda_source": "fixed_classic_ppi", "invalid_if_proxy_biased": False})
    p, l, h = ppi_plus_ci(y, phat_l, phat_u, alpha)
    rows.append({"method": "PPI++", "method_role": "valid_inferential", "estimate": float(p), "ci_low": float(l), "ci_high": float(h), "ci_width": float(h-l), "covered": bool(l <= theta <= h), "lambda_used": float(estimate_lambda_mean(y, phat_l, phat_u)), "lambda_source": "diagnostic_recomputation_matching_official_lam_none", "invalid_if_proxy_biased": False})
    return rows
