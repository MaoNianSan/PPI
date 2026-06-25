from __future__ import annotations

import numpy as np
import pandas as pd


def expit(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def sign_from_x1(x1: np.ndarray) -> np.ndarray:
    return np.where(np.asarray(x1) > 0, 1.0, -1.0)


def make_reference(size: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x1 = rng.uniform(-1, 1, size)
    x2 = rng.binomial(1, 0.5, size)
    z = 0.25 + 0.50 * expit(0.9 * x1 - 0.6 * x2 + 0.4 * np.sin(2 * x1))
    return pd.DataFrame({"object_id": np.arange(size), "x1": x1, "x2": x2, "z": z})


def calibrate_a3(ref: pd.DataFrame, a: float, tolerance: float) -> float:
    z = ref["z"].to_numpy()
    s = sign_from_x1(ref["x1"].to_numpy())
    target_mse = np.mean((np.clip(z + a, 0.001, 0.999) - z) ** 2)
    lo, hi = 0.0, 0.5
    for _ in range(80):
        mid = (lo + hi) / 2
        mse = np.mean((np.clip(z + mid * s, 0.001, 0.999) - z) ** 2)
        if mse < target_mse:
            lo = mid
        else:
            hi = mid
    a3 = (lo + hi) / 2
    final = np.mean((np.clip(z + a3 * s, 0.001, 0.999) - z) ** 2)
    if abs(final / target_mse - 1) > tolerance:
        raise RuntimeError("P2/P3 MSE calibration failed")
    return float(a3)


def proxy(ref: pd.DataFrame, scenario: str, a: float, a3: float, rng: np.random.Generator) -> np.ndarray:
    z = ref["z"].to_numpy()
    if scenario == "P1":
        out = z + 0.02 * rng.uniform(-1, 1, z.size)
    elif scenario == "P2":
        out = z + a
    elif scenario == "P3":
        s = sign_from_x1(ref["x1"].to_numpy())
        out = z + a3 * s
    elif scenario == "P4":
        out = z.mean() + 0.10 * rng.uniform(-1, 1, z.size)
    else:
        raise ValueError(f"Unknown scenario: {scenario}")
    return np.clip(out, 0.001, 0.999)


def proxy_component(z: np.ndarray, phat: np.ndarray) -> float:
    return float(np.var(np.asarray(z) - np.asarray(phat), ddof=0))


def measurement_component(z: np.ndarray, m: int) -> float:
    z = np.asarray(z, float)
    return float(np.mean(z * (1.0 - z) / int(m)))


def rectifier_variance_decomposition(z: np.ndarray, phat: np.ndarray, m: int) -> float:
    return proxy_component(z, phat) + measurement_component(z, m)


def rectifier_variance_empirical(z: np.ndarray, phat: np.ndarray, m: int, rng: np.random.Generator) -> float:
    y = sample_observed(np.asarray(z, float), int(m), rng)
    return float(np.var(y - np.asarray(phat, float), ddof=0))


def proxy_diagnostics(z: np.ndarray, phat: np.ndarray, p2_mse: float, m: int, empirical_rectifier_variance: float) -> dict:
    residual = np.asarray(z, float) - np.asarray(phat, float)
    proxy_mse = float(np.mean(residual ** 2))
    return {
        "proxy_mse": proxy_mse,
        "rectifier_variance_reference": float(empirical_rectifier_variance),
        "mean_residual": float(np.mean(residual)),
        "variance_residual": float(np.var(residual, ddof=0)),
        "mse_ratio_vs_p2": float(proxy_mse / p2_mse),
        "m_repeats": int(m),
    }


def sample_observed(z: np.ndarray, m: int, rng: np.random.Generator) -> np.ndarray:
    return rng.binomial(m, z) / m
