from __future__ import annotations

import numpy as np
from scipy.stats import norm


def require_ppi():
    try:
        from ppi_py import ppi_mean_ci, ppi_mean_pointestimate  # noqa: F401
    except ImportError as exc:
        raise RuntimeError("Install this experiment's requirements.txt, including ppi-python==0.2.3.") from exc


def estimate_lambda_mean(y: np.ndarray, yhat: np.ndarray, yhat_u: np.ndarray) -> float:
    """Scalar PPI++ lambda matching ppi-python 0.2.3's clipped overall mean rule."""
    y = np.asarray(y, float).reshape(-1)
    yhat = np.asarray(yhat, float).reshape(-1)
    yhat_u = np.asarray(yhat_u, float).reshape(-1)
    n, N = y.size, yhat_u.size
    point_lam1 = yhat_u.mean() + (y - yhat).mean()
    grads = y - point_lam1
    grads_hat = yhat - point_lam1
    grads_hat_u = yhat_u - point_lam1
    cov_grads = 2.0 * np.mean((grads - grads.mean()) * (grads_hat - grads_hat.mean()))
    pooled = np.concatenate([grads_hat, grads_hat_u])
    var_hat = np.var(pooled, ddof=1)
    denom = 2.0 * (1.0 + n / N) * var_hat
    if not np.isfinite(denom) or denom <= 0:
        return 0.0
    return float(np.clip(cov_grads / denom, 0.0, 1.0))


def gold_ci(y: np.ndarray, alpha: float) -> tuple[float, float, float]:
    y = np.asarray(y, float).reshape(-1)
    point = float(y.mean())
    se = float(y.std(ddof=1) / np.sqrt(y.size))
    z = norm.ppf(1 - alpha / 2)
    return point, point - z * se, point + z * se


def naive_ci(yhat_u: np.ndarray, alpha: float) -> tuple[float, float, float]:
    return gold_ci(yhat_u, alpha)


def classic_ppi_pointestimate(y: np.ndarray, yhat: np.ndarray, yhat_u: np.ndarray) -> float:
    y = np.asarray(y, float).reshape(-1)
    yhat = np.asarray(yhat, float).reshape(-1)
    yhat_u = np.asarray(yhat_u, float).reshape(-1)
    return float(yhat_u.mean() + (y - yhat).mean())


def ppi_ci(y: np.ndarray, yhat: np.ndarray, yhat_u: np.ndarray, alpha: float, lam: float) -> tuple[float, float, float]:
    lam = float(lam)
    if np.isclose(lam, 0.0):
        return gold_ci(y, alpha)
    if np.isclose(lam, 1.0):
        require_ppi()
        from ppi_py import ppi_mean_ci

        point = classic_ppi_pointestimate(y, yhat, yhat_u)
        low, high = ppi_mean_ci(y, yhat, yhat_u, alpha=alpha, lam=1.0)
        return point, float(np.asarray(low).reshape(-1)[0]), float(np.asarray(high).reshape(-1)[0])
    require_ppi()
    from ppi_py import ppi_mean_ci, ppi_mean_pointestimate
    point = float(np.asarray(ppi_mean_pointestimate(y, yhat, yhat_u, lam=lam)).reshape(-1)[0])
    low, high = ppi_mean_ci(y, yhat, yhat_u, alpha=alpha, lam=lam)
    return point, float(np.asarray(low).reshape(-1)[0]), float(np.asarray(high).reshape(-1)[0])
