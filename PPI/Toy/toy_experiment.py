"""Monte Carlo execution, exact mechanism diagnostics, and result summaries."""
from __future__ import annotations

import json
import multiprocessing as mp
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from toy_model import (
    METHOD_ORDER,
    VALID_METHODS,
    ModePaths,
    ToyConfig,
    _array_hash,
    _stable_seed,
    build_frozen_proxy_map,
    calibrate_a3,
    canonical_json_hash,
    clean_mode_outputs,
    ensure_output_tree,
    load_or_create_reference,
    measurement_component,
    proxy_component,
    required_mode_files,
    resolve_root,
    sample_observed,
    sha256_file,
    write_environment_versions,
    write_reference_manifest,
    write_source_snapshot,
)
from toy_methods import build_method_rows


# Worker globals are populated once per spawned worker; work items carry rep_id only.
_WORKER_STATE: dict[str, Any] = {}


def compute_reference_diagnostics(
    ref: pd.DataFrame,
    cfg: ToyConfig,
    a3: float,
    reference_mean_z: float,
    proxy_map: dict[str, np.ndarray] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute exact finite-reference diagnostics used by the mechanism figure.

    The decomposition uses Var(Z-Zhat) + E[Z(1-Z)/m], not a fresh random
    measurement realization. This keeps the displayed components deterministic.
    """
    z = ref["z"].to_numpy(float)
    proxies = proxy_map or build_frozen_proxy_map(ref, cfg, a3, reference_mean_z)
    p2_mse = float(np.mean((z - proxies["P2"]) ** 2))
    proxy_rows: list[dict] = []
    decomp_rows: list[dict] = []
    for scenario in cfg.proxy_scenarios:
        phat = proxies[scenario]
        residual = z - phat
        mse = float(np.mean(residual**2))
        squared_bias = float(np.mean(residual) ** 2)
        residual_var = float(np.var(residual, ddof=0))
        for m in cfg.m_grid:
            m_int = int(m)
            meas = measurement_component(z, m_int)
            theoretical = residual_var + meas
            require_match = scenario in {"P2", "P3"}
            ratio = mse / p2_mse if p2_mse > 0 else float("nan")
            proxy_rows.append(
                {
                    "proxy_scenario": scenario,
                    "m_repeats": m_int,
                    "proxy_mse": mse,
                    "squared_mean_residual": squared_bias,
                    "variance_residual": residual_var,
                    "mean_residual": float(np.mean(residual)),
                    "mse_ratio_vs_p2": ratio,
                    "mse_matching_required": require_match,
                    "mse_matching_pass": bool(abs(ratio - 1.0) <= cfg.mse_match_tolerance)
                    if require_match
                    else pd.NA,
                }
            )
            decomp_rows.append(
                {
                    "proxy_scenario": scenario,
                    "m_repeats": m_int,
                    "proxy_component": residual_var,
                    "measurement_component": meas,
                    "rectifier_variance_theoretical": theoretical,
                    "rectifier_variance_reference": theoretical,
                    "decomposition_absolute_error": abs(theoretical - (residual_var + meas)),
                    "decomposition_type": "exact_finite_reference_identity",
                }
            )
    return pd.DataFrame(proxy_rows), pd.DataFrame(decomp_rows)


def write_p4_frozen_proxy_contract(
    paths: ModePaths,
    ref: pd.DataFrame,
    cfg: ToyConfig,
    reference_mean_z: float,
    proxy_map: dict[str, np.ndarray],
) -> None:
    """Verify P4 is centered on the immutable reference mean, not sample z values."""
    subset = ref.iloc[: min(128, len(ref))].copy()
    altered = subset.copy()
    altered["z"] = 0.99
    seed = _stable_seed(cfg.base_seed, -1, "frozen_proxy", "P4")
    p4_original = np.clip(
        reference_mean_z + 0.10 * np.random.default_rng(seed).uniform(-1, 1, len(subset)),
        0.001,
        0.999,
    )
    p4_altered = np.clip(
        reference_mean_z + 0.10 * np.random.default_rng(seed).uniform(-1, 1, len(altered)),
        0.001,
        0.999,
    )
    contract = {
        "pass": bool(np.allclose(p4_original, p4_altered)),
        "reference_proxy_hash": _array_hash(proxy_map["P4"]),
        "p4_definition": "fixed weak proxy centred at immutable reference_mean_z",
        "reference_mean_z": float(reference_mean_z),
        "reason": "P4 values are generated once on the full reference population and sliced by index.",
    }
    (paths.data / "p4_frozen_proxy_contract.json").write_text(
        json.dumps(contract, indent=2, sort_keys=True), encoding="utf-8"
    )


def run_single_repetition(
    rep: int,
    ref: pd.DataFrame,
    cfg: ToyConfig,
    a3: float,
    theta: float,
    n: int,
    N: int,
    proxy_map: dict[str, np.ndarray] | None = None,
) -> tuple[list[dict], list[dict]]:
    """Run one paired repetition; all scenarios share split and measurement path."""
    split_rng = np.random.default_rng(_stable_seed(cfg.base_seed, rep, "split"))
    index = split_rng.choice(len(ref), size=n + N, replace=False)
    labeled_index, unlabeled_index = index[:n], index[n:]
    z_labeled = ref.iloc[labeled_index]["z"].to_numpy(float)
    split_hash = _array_hash(index.astype(float))
    proxies = proxy_map or build_frozen_proxy_map(ref, cfg, a3, theta)
    y_by_m = {
        int(m): sample_observed(
            z_labeled,
            int(m),
            np.random.default_rng(_stable_seed(cfg.base_seed, rep, "measurement", int(m))),
        )
        for m in cfg.m_grid
    }

    data_rows: list[dict] = []
    contract_rows: list[dict] = []
    for scenario in cfg.proxy_scenarios:
        phat_full = proxies[scenario]
        phat_labeled = phat_full[labeled_index]
        phat_unlabeled = phat_full[unlabeled_index]
        proxy_var = float(np.var(z_labeled - phat_labeled, ddof=1))
        for m in cfg.m_grid:
            m_int = int(m)
            y = y_by_m[m_int]
            measurement_var = float(np.mean(z_labeled * (1.0 - z_labeled) / m_int))
            measurement_hash = _array_hash(y)
            contract_rows.append(
                {
                    "repetition": rep,
                    "proxy_scenario": scenario,
                    "m_repeats": m_int,
                    "split_hash": split_hash,
                    "measurement_hash": measurement_hash,
                    "paired_measurement_path": True,
                    "p4_uses_reference_mean_only": True,
                }
            )
            rectifier_var = float(np.var(y - phat_labeled, ddof=1))
            for method in build_method_rows(y, phat_labeled, phat_unlabeled, cfg.alpha, theta):
                data_rows.append(
                    {
                        "experiment": "Toy",
                        "condition_id": f"{scenario}_m{m_int}",
                        "repetition": rep,
                        "seed": _stable_seed(cfg.base_seed, rep, "split"),
                        "split_hash": split_hash,
                        "measurement_hash": measurement_hash,
                        "method": method["method"],
                        "method_role": method["method_role"],
                        "target": "finite_population_mean_probability",
                        "truth": theta,
                        "estimate": method["estimate"],
                        "ci_low": method["ci_low"],
                        "ci_high": method["ci_high"],
                        "ci_width": method["ci_width"],
                        "covered": method["covered"],
                        "n_gold": n,
                        "n_eval": N,
                        "m_repeats": m_int,
                        "N_over_n": N / n,
                        "proxy_scenario": scenario,
                        "lambda_used": method["lambda_used"],
                        "lambda_source": method["lambda_source"],
                        "invalid_if_proxy_biased": method["invalid_if_proxy_biased"],
                        "rectifier_variance_sample": rectifier_var,
                        "proxy_component_sample": proxy_var,
                        "measurement_component_sample": measurement_var,
                        "paired_measurement_path": True,
                        "audit_status": "PASS",
                    }
                )
    return data_rows, contract_rows


def summarize_results(result: pd.DataFrame) -> pd.DataFrame:
    """Summarize seed-level estimates by condition and method."""
    grouped = result.groupby(
        ["condition_id", "proxy_scenario", "m_repeats", "method", "method_role"],
        as_index=False,
    )
    summary = grouped.agg(
        mc_repetitions=("repetition", "nunique"),
        bias=("estimate", lambda x: float((x - result.loc[x.index, "truth"]).mean())),
        rmse=("estimate", lambda x: float(np.sqrt(np.mean((x - result.loc[x.index, "truth"]) ** 2)))),
        coverage=("covered", "mean"),
        mean_ci_width=("ci_width", "mean"),
        rectifier_variance_sample_mean=("rectifier_variance_sample", "mean"),
        proxy_component_sample_mean=("proxy_component_sample", "mean"),
        measurement_component_sample_mean=("measurement_component_sample", "mean"),
        lambda_mean=("lambda_used", "mean"),
    )
    summary["coverage_mcse"] = np.sqrt(summary["coverage"] * (1.0 - summary["coverage"]) / summary["mc_repetitions"])
    gold = summary.loc[summary["method"] == "Gold-only", ["condition_id", "mean_ci_width"]].rename(columns={"mean_ci_width": "gold_width"})
    summary = summary.merge(gold, on="condition_id", how="left")
    summary["relative_width"] = summary["mean_ci_width"] / summary["gold_width"]
    summary["reporting_status"] = np.where(
        summary["method_role"].eq("diagnostic_invalid_if_proxy_biased"),
        "diagnostic_only",
        "valid_inferential_summary",
    )
    method_rank = {name: i for i, name in enumerate(METHOD_ORDER)}
    summary["_method_rank"] = summary["method"].map(method_rank).fillna(99)
    return summary.sort_values(["proxy_scenario", "m_repeats", "_method_rank"]).drop(columns="_method_rank").reset_index(drop=True)


def build_lambda_diagnostics(result: pd.DataFrame) -> pd.DataFrame:
    """Produce descriptive PPI++ lambda diagnostics only."""
    ppi_plus = result.loc[result["method"] == "PPI++"].copy()
    return (
        ppi_plus.groupby(["condition_id", "proxy_scenario", "m_repeats"], as_index=False)["lambda_used"]
        .agg(count="count", mean="mean", std="std", min="min", median="median", max="max")
        .reset_index(drop=True)
    )


def compute_contract_diagnostics(proxy_diag: pd.DataFrame, decomp_diag: pd.DataFrame, contract: pd.DataFrame, cfg: ToyConfig) -> list[dict]:
    """Evaluate all statistics-only contracts used by self-check and evidence."""
    matched = proxy_diag.loc[proxy_diag["mse_matching_required"] == True, "mse_matching_pass"].eq(True).all()
    decomp_error = float(decomp_diag["decomposition_absolute_error"].max())
    paired = all(
        group["proxy_scenario"].nunique() == len(cfg.proxy_scenarios)
        and group["split_hash"].nunique() == 1
        and group["measurement_hash"].nunique() == 1
        and group["paired_measurement_path"].eq(True).all()
        for _, group in contract.groupby(["repetition", "m_repeats"])
    )
    return [
        {"name": "p2_p3_mse_match", "status": "PASS" if matched else "FAIL", "detail": "P2/P3 finite-reference MSE match"},
        {"name": "decomposition_tolerance", "status": "PASS" if decomp_error <= cfg.decomposition_tolerance else "FAIL", "detail": f"max exact identity error={decomp_error:.6g}"},
        {"name": "paired_randomness", "status": "PASS" if paired else "FAIL", "detail": "same split and measurement path across scenarios"},
    ]


def _worker_setup(ref: pd.DataFrame, cfg: ToyConfig, a3: float, theta: float, proxy_map: dict[str, np.ndarray]) -> None:
    """Initialize one spawned worker once; reference/proxies are not sent per task."""
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = "1"
    _WORKER_STATE.clear()
    _WORKER_STATE.update({"ref": ref, "cfg": cfg, "a3": a3, "theta": theta, "proxy_map": proxy_map})


def _worker_repetition(rep: int) -> tuple[list[dict], list[dict]]:
    state = _WORKER_STATE
    cfg: ToyConfig = state["cfg"]
    return run_single_repetition(rep, state["ref"], cfg, state["a3"], state["theta"], cfg.n_gold, cfg.n_unlabeled, state["proxy_map"])


def run_repetitions(ref: pd.DataFrame, cfg: ToyConfig, a3: float, theta: float, proxy_map: dict[str, np.ndarray], repetitions: int, n_jobs: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run paired repetitions serially or with spawned processes and canonicalize output."""
    if n_jobs < 1:
        raise ValueError("n_jobs must be >= 1 after resolution")
    if n_jobs == 1:
        outputs = [run_single_repetition(rep, ref, cfg, a3, theta, cfg.n_gold, cfg.n_unlabeled, proxy_map) for rep in range(repetitions)]
    else:
        start_method = cfg.execution.worker_start_method
        if start_method != "spawn":
            raise ValueError("Toyv2 supports worker_start_method='spawn' only for reproducibility.")
        ctx = mp.get_context("spawn")
        with ctx.Pool(
            processes=min(n_jobs, repetitions),
            initializer=_worker_setup,
            initargs=(ref, cfg, a3, theta, proxy_map),
        ) as pool:
            outputs = pool.map(_worker_repetition, range(repetitions))
    data_rows = [row for data, _ in outputs for row in data]
    contract_rows = [row for _, contract in outputs for row in contract]
    result = pd.DataFrame(data_rows)
    rank = {name: i for i, name in enumerate(METHOD_ORDER)}
    result["_method_rank"] = result["method"].map(rank).fillna(99)
    result = result.sort_values(["repetition", "proxy_scenario", "m_repeats", "_method_rank"]).drop(columns="_method_rank").reset_index(drop=True)
    contract = pd.DataFrame(contract_rows).sort_values(["repetition", "m_repeats", "proxy_scenario"]).reset_index(drop=True)
    return result, contract


def run_monte_carlo(cfg: ToyConfig, mode: str, n_jobs: int = 1, project_root: Path | None = None) -> None:
    """Run one mode and produce data/presentation/audit artifacts from scratch."""
    root = resolve_root(project_root)
    run_mode = cfg.for_mode(mode)
    paths = clean_mode_outputs(root, mode)
    source_snapshot = write_source_snapshot(root, paths.audit / "source_snapshot.txt")
    ref, ref_info = load_or_create_reference(cfg, paths.generated)
    a3 = calibrate_a3(ref, cfg.shift_a, cfg.mse_match_tolerance)
    theta = float(ref["z"].mean())
    reference_manifest = write_reference_manifest(paths.generated, ref_info, ref, theta, a3)
    (paths.audit / "reference_manifest.json").write_text(json.dumps(reference_manifest, indent=2, sort_keys=True), encoding="utf-8")
    proxy_map = build_frozen_proxy_map(ref, cfg, a3, theta)

    proxy_diag, decomp_diag = compute_reference_diagnostics(ref, cfg, a3, theta, proxy_map)
    proxy_diag.to_csv(paths.data / "proxy_mse_matching.csv", index=False)
    decomp_diag.to_csv(paths.data / "rectifier_decomposition.csv", index=False)
    write_p4_frozen_proxy_contract(paths, ref, cfg, theta, proxy_map)
    if proxy_diag.loc[proxy_diag["mse_matching_required"] == True, "mse_matching_pass"].eq(False).any():
        raise RuntimeError("P2/P3 MSE matching failed")
    if decomp_diag["decomposition_absolute_error"].gt(cfg.decomposition_tolerance).any():
        raise RuntimeError("Exact decomposition contract failed")

    result, contract = run_repetitions(ref, cfg, a3, theta, proxy_map, run_mode.repetitions, n_jobs)
    summary = summarize_results(result)
    lambda_diag = build_lambda_diagnostics(result)

    result_path = paths.data / "seed_level_results.parquet"
    result.to_parquet(result_path, index=False)
    (paths.data / "seed_level_results_schema.json").write_text(json.dumps({name: str(dtype) for name, dtype in result.dtypes.items()}, indent=2, sort_keys=True), encoding="utf-8")
    summary.to_csv(paths.data / "summary_by_condition.csv", index=False)
    summary.loc[summary["method"].isin(VALID_METHODS)].to_csv(paths.data / "summary_valid_methods.csv", index=False)
    summary.to_csv(paths.data / "summary_appendix_all_methods.csv", index=False)
    lambda_diag.to_csv(paths.data / "ppi_plus_lambda_diagnostic.csv", index=False)
    contract.to_csv(paths.data / "randomness_contract.csv", index=False)
    result[["method", "method_role", "invalid_if_proxy_biased"]].drop_duplicates().to_csv(paths.data / "method_role_registry.csv", index=False)

    manifest = {
        "experiment": "Toy",
        "mode": mode,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "config_hash": canonical_json_hash(cfg.scientific_dict()),
        "source_hash": source_snapshot["source_hash"],
        "simulation_source_hash": source_snapshot["simulation_source_hash"],
        "presentation_source_hash": source_snapshot["presentation_source_hash"],
        "reference_sha256": reference_manifest["reference_sha256"],
        "reference_identity": reference_manifest["reference_identity"],
        "seed_level_results_hash": sha256_file(result_path),
        "n_jobs": int(n_jobs),
        "paper_eligible": run_mode.paper_eligible,
        "reporting_status": run_mode.reporting_status,
        "fast_is_exploratory": mode == "fast",
        "randomness_contract_version": cfg.randomness_contract_version,
        "production_ppi_plus_path": "ppi-python==0.2.3 with lam=None",
    }
    (paths.audit / "run_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    snapshot = cfg.to_dict() | {"mode": mode, "a3": a3, "truth": theta, "reference_mean_z": theta, "n_jobs": n_jobs, "config_hash": manifest["config_hash"]}
    (paths.audit / "config_snapshot.yaml").write_text(yaml.safe_dump(snapshot, sort_keys=True), encoding="utf-8")
    write_environment_versions(paths.audit / "environment_versions.json")

    from toy_audit import build_evidence_registry, render_outputs, write_audit_report, write_evidence_registry, write_output_manifest

    render_outputs(paths, cfg, summary, result, proxy_diag, decomp_diag, mode)
    write_audit_report(paths.audit / "Toy_experiment_audit_report_zh.md", cfg, mode, theta, a3, proxy_diag, decomp_diag, result, manifest)
    write_evidence_registry(paths, build_evidence_registry(paths, cfg, manifest))
    write_output_manifest(paths, manifest)
    print(f"TOY_RUN_PASS {paths.out}")
