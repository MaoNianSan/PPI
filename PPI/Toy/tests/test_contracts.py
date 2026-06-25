import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import run_toy
from src.ppi_adapter import classic_ppi_pointestimate, estimate_lambda_mean, gold_ci, ppi_ci
from src.toy_dgp import (
    calibrate_a3,
    make_reference,
    proxy,
    rectifier_variance_decomposition,
    rectifier_variance_empirical,
)


def make_arrays(seed: int = 77) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    y = rng.binomial(20, 0.4, 80) / 20
    yhat = np.clip(rng.normal(0.4, 0.1, 80), 0.001, 0.999)
    yhat_u = np.clip(rng.normal(0.4, 0.1, 800), 0.001, 0.999)
    return y, yhat, yhat_u


def test_mse_matching():
    ref = make_reference(5000, 7)
    a = 0.06
    a3 = calibrate_a3(ref, a, 0.01)
    z = ref.z.to_numpy()
    p2 = np.clip(z + a, 0.001, 0.999)
    s = np.where(ref.x1.to_numpy() > 0, 1, -1)
    p3 = np.clip(z + a3 * s, 0.001, 0.999)
    assert abs(np.mean((p2 - z) ** 2) / np.mean((p3 - z) ** 2) - 1) <= 0.01


def test_lambda_adapter_matches_ppi_python():
    from ppi_py import ppi_mean_pointestimate

    y, yhat, yhat_u = make_arrays()
    lam = estimate_lambda_mean(y, yhat, yhat_u)
    assert np.isclose(
        float(np.asarray(ppi_mean_pointestimate(y, yhat, yhat_u, lam=lam)).reshape(-1)[0]),
        float(np.asarray(ppi_mean_pointestimate(y, yhat, yhat_u, lam=None)).reshape(-1)[0]),
    )


def test_classic_ppi_matches_manual_formula():
    y, yhat, yhat_u = make_arrays()
    manual = float(np.mean(yhat_u) + np.mean(y - yhat))
    point, _, _ = ppi_ci(y, yhat, yhat_u, alpha=0.05, lam=1.0)
    assert np.isclose(point, manual)
    assert np.isclose(point, classic_ppi_pointestimate(y, yhat, yhat_u))


def test_lambda_endpoint_zero_matches_gold_only():
    y, yhat, yhat_u = make_arrays()
    ppi_point, ppi_low, ppi_high = ppi_ci(y, yhat, yhat_u, alpha=0.05, lam=0.0)
    gold_point, gold_low, gold_high = gold_ci(y, alpha=0.05)
    assert np.isclose(ppi_point, gold_point)
    assert np.isclose(ppi_low, gold_low)
    assert np.isclose(ppi_high, gold_high)


def test_lambda_endpoint_one_matches_classic_ppi():
    y, yhat, yhat_u = make_arrays()
    classic_point, classic_low, classic_high = ppi_ci(y, yhat, yhat_u, alpha=0.05, lam=1.0)
    rows = run_toy.build_method_rows(y, yhat, yhat_u, alpha=0.05, theta=0.4)
    classic_row = next(row for row in rows if row["method"] == "Classic PPI")
    assert np.isclose(classic_point, classic_row["estimate"])
    assert np.isclose(classic_low, classic_row["ci_low"])
    assert np.isclose(classic_high, classic_row["ci_high"])


def test_method_rows_log_lambda_and_validity_flags():
    y, yhat, yhat_u = make_arrays()
    rows = run_toy.build_method_rows(y, yhat, yhat_u, alpha=0.05, theta=0.4)
    names = {row["method"] for row in rows}
    assert names == {"Gold-only", "naive", "Classic PPI", "PPI++"}
    ppi_pp = next(row for row in rows if row["method"] == "PPI++")
    naive = next(row for row in rows if row["method"] == "naive")
    classic = next(row for row in rows if row["method"] == "Classic PPI")
    assert 0.0 <= ppi_pp["lambda_used"] <= 1.0
    assert naive["invalid_if_proxy_biased"] is True
    assert classic["lambda_used"] == 1.0


def test_method_rows_have_finite_nonreversed_cis():
    y, yhat, yhat_u = make_arrays()
    rows = run_toy.build_method_rows(y, yhat, yhat_u, alpha=0.05, theta=0.4)
    for row in rows:
        assert np.isfinite(row["estimate"])
        assert np.isfinite(row["ci_low"])
        assert np.isfinite(row["ci_high"])
        assert row["ci_width"] >= 0
        assert row["ci_low"] <= row["ci_high"]


def test_decomposition_matches_empirical_reference_tolerance():
    ref = make_reference(50000, 11)
    a3 = calibrate_a3(ref, 0.06, 0.01)
    phat = proxy(ref, "P3", 0.06, a3, np.random.default_rng(400))
    z = ref["z"].to_numpy()
    empirical = rectifier_variance_empirical(z, phat, 20, np.random.default_rng(401))
    decomposition = rectifier_variance_decomposition(z, phat, 20)
    assert abs(empirical - decomposition) < 0.005


def test_non_overlap_sampling_contract():
    ref = make_reference(5000, 21)
    rng = np.random.default_rng(20260625)
    idx = rng.choice(len(ref), size=60 + 600, replace=False)
    labeled_ids = set(ref.iloc[idx[:60]]["object_id"])
    unlabeled_ids = set(ref.iloc[idx[60:]]["object_id"])
    assert labeled_ids.isdisjoint(unlabeled_ids)


def test_render_notebook_mode_is_supported(monkeypatch):
    monkeypatch.setattr(run_toy, "render_existing_outputs", lambda cfg: None)
    monkeypatch.setattr(sys, "argv", ["run_toy.py", "--mode", "render_notebook"])
    run_toy.main()
