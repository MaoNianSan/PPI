"""Presentation artifacts, evidence validation, manifests, and notebook rendering."""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
import nbformat

from toy_model import (
    METHOD_ORDER,
    VALID_METHODS,
    EvidenceValidationError,
    ModePaths,
    ToyConfig,
    canonical_json_hash,
    file_manifest,
    get_mode_paths,
    load_config,
    presentation_source_hash,
    required_mode_files,
    resolve_root,
    sha256_file,
    simulation_source_hash,
    write_environment_versions,
)


def _write_tex_table(frame: pd.DataFrame, destination: Path, fmt: str = "%.4f") -> None:
    """Write a compact, reproducible LaTeX table."""
    table = frame.copy()
    for column in table.columns:
        if pd.api.types.is_float_dtype(table[column]):
            table[column] = table[column].map(lambda value: "" if pd.isna(value) else fmt % value)
    destination.write_text(table.to_latex(index=False, escape=False), encoding="utf-8")


def _mode_banner(mode: str) -> str:
    return (
        "Exploratory fast run; not for paper reporting."
        if mode == "fast"
        else "Full Monte Carlo; Toy appendix mechanism diagnostic."
    )


def render_outputs(
    paths: ModePaths,
    cfg: ToyConfig,
    summary: pd.DataFrame,
    result: pd.DataFrame,
    proxy_diag: pd.DataFrame,
    decomp_diag: pd.DataFrame,
    mode: str,
) -> None:
    """Create all deterministic figures and tables from generated data files."""
    paths.presentation.mkdir(parents=True, exist_ok=True)
    scenarios = list(cfg.primary_scenarios)
    banner = _mode_banner(mode)

    # Main Figure 1: exact finite-reference mechanism calibration.
    left = proxy_diag.loc[(proxy_diag["proxy_scenario"].isin(scenarios)) & (proxy_diag["m_repeats"] == min(cfg.m_grid))].sort_values("proxy_scenario")
    right = decomp_diag.loc[decomp_diag["proxy_scenario"].isin(scenarios)].sort_values(["m_repeats", "proxy_scenario"])
    figure, axes = plt.subplots(1, 2, figsize=(12.4, 5.4))
    x = np.arange(len(left))
    width = 0.24
    bars = [
        axes[0].bar(x - width, left["proxy_mse"], width, label="Proxy MSE"),
        axes[0].bar(x, left["squared_mean_residual"], width, label="Squared mean bias"),
        axes[0].bar(x + width, left["variance_residual"], width, label="Residual variance"),
    ]
    ymax = max(float(left[["proxy_mse", "squared_mean_residual", "variance_residual"]].to_numpy().max()), 1e-4)
    axes[0].set_ylim(0, ymax * 1.38)
    for bar_group in bars:
        for bar in bar_group:
            height = float(bar.get_height())
            axes[0].annotate(
                f"{height:.4f}",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center", va="bottom", fontsize=7, rotation=90,
            )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(left["proxy_scenario"])
    axes[0].set_ylabel("Finite-reference quantity")
    axes[0].set_title("A. Matched proxy MSE, distinct residual structure", pad=16)
    axes[0].legend(fontsize=8, loc="upper left")
    axes[0].text(
        0.5, -0.24,
        r"MSE$(Z,\hat Z)=\{E(Z-\hat Z)\}^2+\mathrm{Var}(Z-\hat Z)$",
        transform=axes[0].transAxes, ha="center", fontsize=8, style="italic",
    )

    labels = [f"{row.proxy_scenario}\nm={int(row.m_repeats)}" for row in right.itertuples()]
    x2 = np.arange(len(right))
    axes[1].bar(x2, right["proxy_component"], label="Proxy residual variance")
    axes[1].bar(x2, right["measurement_component"], bottom=right["proxy_component"], label="Measurement component")
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(labels)
    axes[1].set_ylabel("Exact rectifier variance")
    axes[1].set_title("B. Rectifier variance decomposition", pad=16)
    axes[1].legend(fontsize=8, loc="upper right")
    axes[1].text(
        0.5, -0.24,
        r"Var$(Y-\hat Z)=$ Var$(Z-\hat Z)+E[Z(1-Z)/m]$; exact finite-reference identity.",
        transform=axes[1].transAxes, ha="center", fontsize=7.5, style="italic",
    )
    figure.suptitle("Toy mechanism calibration", y=0.98, fontsize=12)
    figure.text(0.5, 0.02, banner, ha="center", fontsize=7.5, style="italic")
    figure.subplots_adjust(top=0.80, bottom=0.25, wspace=0.35)
    figure.savefig(paths.presentation / "fig_toy_mechanism_calibration.png", dpi=200)
    figure.savefig(paths.presentation / "fig_toy_mechanism_calibration.pdf")
    plt.close(figure)

    # Main Figure 2: only valid inferential methods.
    figure, axes = plt.subplots(1, len(scenarios), figsize=(10.4, 4.6), sharey=True)
    if len(scenarios) == 1:
        axes = [axes]
    offsets = {"Gold-only": -0.15, "Classic PPI": 0.0, "PPI++": 0.15}
    markers = {"Gold-only": "s", "Classic PPI": "o", "PPI++": "D"}
    colors = {"Gold-only": "#1f77b4", "Classic PPI": "#ff7f0e", "PPI++": "#2ca02c"}
    for axis, scenario in zip(axes, scenarios):
        for m_position, m in enumerate(sorted(cfg.m_grid)):
            subset = summary.loc[(summary["proxy_scenario"] == scenario) & (summary["m_repeats"] == m) & (summary["method"].isin(VALID_METHODS))]
            for method in VALID_METHODS:
                row = subset.loc[subset["method"] == method]
                if row.empty:
                    continue
                axis.scatter(m_position + offsets[method], float(row["relative_width"].iloc[0]), marker=markers[method], color=colors[method], s=62, label=method if m_position == 0 else None, zorder=3)
        axis.axhline(1.0, linestyle="--", linewidth=1)
        axis.set_xticks(range(len(cfg.m_grid)))
        axis.set_xticklabels([f"m={int(m)}" for m in sorted(cfg.m_grid)])
        axis.set_title(scenario, pad=12)
        axis.set_ylim(bottom=0.5)
    axes[0].set_ylabel("Relative mean 95% CI width\nversus Gold-only")
    handles, labels_ = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels_, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.94), fontsize=8)
    figure.suptitle("P2/P3 relative mean 95% CI width; valid inferential methods only", y=0.995, fontsize=11)
    figure.text(0.5, 0.035, banner + " Coverage is reported in the tables; this figure compares width only.", ha="center", fontsize=7.2, style="italic")
    figure.subplots_adjust(top=0.76, bottom=0.20, wspace=0.16)
    figure.savefig(paths.presentation / "fig_toy_relative_ci_width.png", dpi=200)
    figure.savefig(paths.presentation / "fig_toy_relative_ci_width.pdf")
    plt.close(figure)

    # Main and appendix tables.
    primary = summary.loc[summary["proxy_scenario"].isin(scenarios) & summary["method"].isin(VALID_METHODS)].copy()
    primary = primary.rename(columns={"proxy_scenario": "Scenario", "m_repeats": "m", "method": "Method", "coverage": "Coverage", "mean_ci_width": "Mean CI width", "relative_width": "Relative width"})
    primary = primary[["Scenario", "m", "Method", "Coverage", "Mean CI width", "Relative width"]]
    rank = {name: i for i, name in enumerate(METHOD_ORDER)}
    primary["_rank"] = primary["Method"].map(rank).fillna(99)
    primary = primary.sort_values(["Scenario", "m", "_rank"]).drop(columns="_rank")
    primary.to_csv(paths.presentation / "toy_primary_performance.csv", index=False)
    _write_tex_table(primary, paths.presentation / "toy_primary_performance.tex")

    appendix = summary.copy()
    appendix["Method"] = np.where(appendix["method"] == "naive", "naive (diagnostic; invalid under proxy bias)", appendix["method"])
    appendix = appendix.rename(columns={"proxy_scenario": "Scenario", "m_repeats": "m", "bias": "Bias", "rmse": "RMSE", "coverage": "Coverage", "coverage_mcse": "Coverage MCSE", "mean_ci_width": "Mean CI width", "relative_width": "Relative width", "lambda_mean": "Mean diagnostic lambda", "method_role": "Method role"})
    appendix = appendix[["Scenario", "m", "Method", "Bias", "RMSE", "Coverage", "Coverage MCSE", "Mean CI width", "Relative width", "Mean diagnostic lambda", "Method role"]]
    appendix.to_csv(paths.presentation / "toy_appendix_performance.csv", index=False)
    _write_tex_table(appendix, paths.presentation / "toy_appendix_performance.tex")

    # Appendix lambda diagnostic.
    lambda_values = result.loc[result["method"] == "PPI++"]
    figure, axes = plt.subplots(2, 2, figsize=(9.2, 6.2), sharey=True)
    for axis, scenario in zip(axes.ravel(), cfg.proxy_scenarios):
        groups = [lambda_values.loc[(lambda_values["proxy_scenario"] == scenario) & (lambda_values["m_repeats"] == int(m)), "lambda_used"].dropna().to_numpy() for m in cfg.m_grid]
        axis.boxplot(groups, tick_labels=[f"m={int(m)}" for m in cfg.m_grid])
        axis.set_ylim(-0.05, 1.05)
        axis.set_title(scenario)
        axis.set_ylabel("Diagnostic lambda")
    figure.suptitle("Diagnostic lambda by proxy scenario", y=0.98)
    figure.text(0.5, 0.02, "Diagnostic lambda; not a universal proxy-quality score. Official PPI++ uses lam=None.", ha="center", fontsize=7.5, style="italic")
    figure.subplots_adjust(top=0.90, bottom=0.10)
    figure.savefig(paths.presentation / "fig_app_toy_lambda_by_condition.png", dpi=200)
    figure.savefig(paths.presentation / "fig_app_toy_lambda_by_condition.pdf")
    plt.close(figure)

    # Appendix representative intervals.
    representative = cfg.representative_repetition
    figure, axes = plt.subplots(len(sorted(cfg.m_grid)), len(scenarios), figsize=(10, 6.8), sharex=True)
    if len(cfg.m_grid) == 1:
        axes = np.asarray([axes])
    for row_index, m in enumerate(sorted(cfg.m_grid)):
        for col_index, scenario in enumerate(scenarios):
            axis = axes[row_index, col_index]
            subset = result.loc[(result["repetition"] == representative) & (result["proxy_scenario"] == scenario) & (result["m_repeats"] == m)].set_index("method").reindex(METHOD_ORDER).reset_index()
            estimate = subset["estimate"].to_numpy(float)
            axis.errorbar(estimate, np.arange(len(subset)), xerr=np.vstack([estimate - subset["ci_low"].to_numpy(float), subset["ci_high"].to_numpy(float) - estimate]), fmt="o", capsize=3)
            axis.axvline(float(subset["truth"].iloc[0]), linestyle="--", linewidth=1)
            axis.set_yticks(np.arange(len(subset)))
            axis.set_yticklabels(["naive (diagnostic)" if name == "naive" else name for name in subset["method"]])
            axis.set_title(f"{scenario}, m={m}, rep={representative}")
            axis.set_xlabel("Estimate and 95% CI")
    figure.suptitle("Representative repetition only; not a coverage result", y=0.98)
    figure.subplots_adjust(top=0.90)
    figure.savefig(paths.presentation / "fig_app_toy_representative_intervals.png", dpi=200)
    figure.savefig(paths.presentation / "fig_app_toy_representative_intervals.pdf")
    plt.close(figure)


def write_audit_report(path: Path, cfg: ToyConfig, mode: str, theta: float, a3: float, proxy_diag: pd.DataFrame, decomp_diag: pd.DataFrame, result: pd.DataFrame, manifest: dict) -> None:
    """Write a filled, run-specific Chinese audit report rather than a placeholder."""
    p2p3 = proxy_diag.loc[proxy_diag["mse_matching_required"] == True, "mse_matching_pass"].eq(True).all()
    maximum = float(decomp_diag["decomposition_absolute_error"].max())
    report_boundary = "仅 sanity check / exploratory validation；不可作为论文数值。" if mode == "fast" else "可作为 Toy appendix mechanism-diagnostic result；不作为真实数据验证或主要方法优越性证据。"
    lines = [
        "# Toy 中文实验审计报告",
        "",
        "## 0. 审计结论",
        f"- 运行模式：`{mode}`",
        f"- Monte Carlo repetitions：`{manifest.get('n_jobs', 'NA')}` workers；`{cfg.for_mode(mode).repetitions}` repetitions。",
        f"- 是否可作为论文结果：{report_boundary}",
        "- 当前报告由 generated seed-level results、diagnostics、manifest 与检查结果生成；不以 Markdown 叙述作为数值证据来源。",
        "",
        "## 1. 实验定位",
        "Toy 是 finite-reference-population mechanism diagnostic。它检验 matched proxy MSE 不必对应 matched residual/rectifier variance，进而影响 PPI 区间宽度。",
        "",
        "## 2. 参数与机制",
        f"- Reference population size: `{cfg.reference_size}`；gold sample: `{cfg.n_gold}`；prediction sample: `{cfg.n_unlabeled}`。",
        f"- Repeated measurements: `{cfg.m_grid}`；truth: `{theta:.6f}`；P3 calibrated shift: `{a3:.6f}`。",
        f"- P2/P3 MSE matching: `{'PASS' if p2p3 else 'FAIL'}`。",
        f"- Exact decomposition maximum arithmetic error: `{maximum:.8f}`。",
        "",
        "## 3. 方法接口与合法性",
        "- Gold-only、Classic PPI、PPI++ 为 valid inferential methods。",
        "- naive 仅为 diagnostic invalid baseline under proxy bias，不得被解释为效率提升。",
        "- PPI++ 正式推断路径为 `ppi-python==0.2.3 with lam=None`；记录的 lambda 仅作诊断。",
        "",
        "## 4. 论文写作边界",
        "- 可以声称：P2/P3 被构造成匹配 proxy MSE，但 residual structure 和理论 rectifier variance 不同。",
        "- 不应声称：Toy 证明任何真实数据场景下的方法普适优越，或证明 proxy 质量由单一 lambda 唯一刻画。",
        "",
        "## 5. 输出位置",
        "- data/：seed-level records、summary 与 diagnostics。",
        "- presentation/：图、表、已渲染 notebook。",
        "- audit/：manifest、hash、检查报告与本审计报告。",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_run_manifest(paths: ModePaths) -> dict:
    path = paths.audit / "run_manifest.json"
    if not path.exists():
        raise EvidenceValidationError(f"run manifest missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def write_output_manifest(paths: ModePaths, run_manifest: dict) -> None:
    """Fingerprint every controlled artifact except the self-referential manifest."""
    excluded = {paths.audit / "output_manifest.json", paths.audit / "release_verification.json"}
    files = [path for path in paths.out.rglob("*") if path.is_file() and path not in excluded]
    payload = {"mode": paths.mode, "run_manifest_digest": canonical_json_hash(run_manifest), "files": file_manifest(paths.out, files)}
    (paths.audit / "output_manifest.json").write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def verify_output_manifest(paths: ModePaths) -> dict:
    """Validate the controlled-file hashes recorded in the output manifest."""
    manifest_path = paths.audit / "output_manifest.json"
    if not manifest_path.exists():
        return {"missing": [str(manifest_path.relative_to(paths.out))], "hash_mismatch": []}
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    missing: list[str] = []
    mismatch: list[str] = []
    for row in payload.get("files", []):
        path = paths.out / row["path"]
        if not path.exists():
            missing.append(row["path"])
        elif sha256_file(path) != row["sha256"]:
            mismatch.append(row["path"])
    return {"missing": missing, "hash_mismatch": mismatch}


def validate_simulation_hash(root: Path, manifest: dict) -> bool:
    return simulation_source_hash(root) == manifest.get("simulation_source_hash")


def validate_presentation_hash(root: Path, manifest: dict) -> bool:
    return presentation_source_hash(root) == manifest.get("presentation_source_hash")


def validate_config_hash(root: Path, manifest: dict) -> bool:
    return canonical_json_hash(load_config(root).scientific_dict()) == manifest.get("config_hash")


def validate_reference_sha256(paths: ModePaths, manifest: dict) -> bool:
    """Recompute the actual immutable reference SHA-256 and identity."""
    audit_reference = paths.audit / "reference_manifest.json"
    global_reference = paths.root / "inputs" / "generated" / "toy_reference.parquet"
    global_manifest = paths.root / "inputs" / "generated" / "data_manifest.json"
    if not (audit_reference.exists() and global_reference.exists() and global_manifest.exists()):
        return False
    try:
        recorded = json.loads(audit_reference.read_text(encoding="utf-8"))
        global_recorded = json.loads(global_manifest.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return False
    actual = sha256_file(global_reference)
    return (
        actual == manifest.get("reference_sha256")
        and actual == recorded.get("reference_sha256")
        and actual == global_recorded.get("reference_sha256")
        and recorded.get("reference_identity") == manifest.get("reference_identity") == global_recorded.get("reference_identity")
    )


def validate_seed_level_hash(paths: ModePaths, manifest: dict) -> bool:
    path = paths.data / "seed_level_results.parquet"
    return path.exists() and sha256_file(path) == manifest.get("seed_level_results_hash")


def load_p4_frozen_proxy_contract(paths: ModePaths) -> dict:
    path = paths.data / "p4_frozen_proxy_contract.json"
    if not path.exists():
        return {"pass": False, "reason": "contract file missing"}
    return json.loads(path.read_text(encoding="utf-8"))


def _contract_status(paths: ModePaths, cfg: ToyConfig) -> dict:
    proxy_diag = pd.read_csv(paths.data / "proxy_mse_matching.csv")
    decomp = pd.read_csv(paths.data / "rectifier_decomposition.csv")
    randomness = pd.read_csv(paths.data / "randomness_contract.csv")
    matched = proxy_diag.loc[proxy_diag["mse_matching_required"] == True, "mse_matching_pass"].eq(True).all()
    decomposition = float(decomp["decomposition_absolute_error"].max()) <= cfg.decomposition_tolerance
    paired = all(
        group["proxy_scenario"].nunique() == len(cfg.proxy_scenarios)
        and group["split_hash"].nunique() == 1
        and group["measurement_hash"].nunique() == 1
        and group["paired_measurement_path"].eq(True).all()
        for _, group in randomness.groupby(["repetition", "m_repeats"])
    )
    p4 = bool(load_p4_frozen_proxy_contract(paths).get("pass", False))
    return {"p2_p3_mse_match": bool(matched), "decomposition_tolerance": bool(decomposition), "paired_randomness": bool(paired), "p4_frozen_proxy": p4}


def build_evidence_registry(paths: ModePaths, cfg: ToyConfig, manifest: dict) -> dict:
    """Create a machine-readable claim-to-file registry used by the notebook."""
    contracts = _contract_status(paths, cfg)
    return {
        "mode": paths.mode,
        "paper_eligible": bool(manifest.get("paper_eligible", False)),
        "claims": {
            "p2_p3_mse_match": {"source_file": "data/proxy_mse_matching.csv", "predicate": "P2/P3 mse_matching_pass == true", "observed": contracts["p2_p3_mse_match"]},
            "decomposition_tolerance": {"source_file": "data/rectifier_decomposition.csv", "predicate": f"exact error <= {cfg.decomposition_tolerance}", "observed": contracts["decomposition_tolerance"]},
            "paired_randomness": {"source_file": "data/randomness_contract.csv", "predicate": "one split and measurement hash per repetition x m", "observed": contracts["paired_randomness"]},
            "p4_frozen_proxy": {"source_file": "data/p4_frozen_proxy_contract.json", "predicate": "P4 uses immutable reference center", "observed": contracts["p4_frozen_proxy"]},
            "ppi_plus_production_path": {"source_file": "audit/run_manifest.json", "predicate": "ppi-python==0.2.3 with lam=None", "observed": manifest.get("production_ppi_plus_path") == "ppi-python==0.2.3 with lam=None"},
        },
    }


def write_evidence_registry(paths: ModePaths, registry: dict) -> None:
    (paths.audit / "evidence_registry.json").write_text(json.dumps(registry, indent=2, sort_keys=True), encoding="utf-8")


def load_evidence_registry(paths: ModePaths) -> dict:
    path = paths.audit / "evidence_registry.json"
    if not path.exists():
        raise EvidenceValidationError(f"evidence registry missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def validate_output_evidence(paths: ModePaths, root: Path, *, final: bool = False, require_presentation_match: bool = True) -> dict:
    """Validate the unique evidence contract shared by render, self-check, and verify."""
    missing_files = {name: str(path.relative_to(paths.out)) for name, path in required_mode_files(paths, final=final).items() if not path.exists()}
    if missing_files:
        return {"passed": False, "missing": missing_files, "gates": {}}
    manifest = load_run_manifest(paths)
    gates = {
        "simulation_source": validate_simulation_hash(root, manifest),
        "configuration": validate_config_hash(root, manifest),
        "reference_population": validate_reference_sha256(paths, manifest),
        "seed_level_results": validate_seed_level_hash(paths, manifest),
        "presentation_source": validate_presentation_hash(root, manifest) if require_presentation_match else True,
    }
    manifest_detail = verify_output_manifest(paths)
    gates["output_manifest"] = not manifest_detail["missing"] and not manifest_detail["hash_mismatch"]
    try:
        registry = load_evidence_registry(paths)
        gates["evidence_claims"] = all(bool(claim.get("observed")) for claim in registry.get("claims", {}).values())
    except EvidenceValidationError:
        gates["evidence_claims"] = False
    return {"passed": all(gates.values()), "missing": {}, "gates": gates, "manifest_detail": manifest_detail}


def _refresh_manifest_after_mutation(paths: ModePaths) -> None:
    manifest = load_run_manifest(paths)
    write_output_manifest(paths, manifest)


def rebuild_outputs(mode: str, project_root: Path | None = None) -> None:
    """Rebuild presentation/audit artifacts without changing seed-level records."""
    root = resolve_root(project_root)
    paths = get_mode_paths(root, mode)
    cfg = load_config(root)
    base = validate_output_evidence(paths, root, final=False, require_presentation_match=False)
    critical = {key: value for key, value in base.get("gates", {}).items() if key != "output_manifest" and key != "evidence_claims"}
    if base.get("missing") or not all(critical.values()):
        raise EvidenceValidationError("REBUILD_BLOCKED: simulation/config/reference/seed-level evidence is invalid; a new run is required.")
    result = pd.read_parquet(paths.data / "seed_level_results.parquet")
    summary = result.groupby(["condition_id"]).size()  # force parquet read before overwriting presentation
    from toy_experiment import build_lambda_diagnostics, summarize_results
    summary_frame = summarize_results(result)
    proxy_diag = pd.read_csv(paths.data / "proxy_mse_matching.csv")
    decomp = pd.read_csv(paths.data / "rectifier_decomposition.csv")
    summary_frame.to_csv(paths.data / "summary_by_condition.csv", index=False)
    summary_frame.loc[summary_frame["method"].isin(VALID_METHODS)].to_csv(paths.data / "summary_valid_methods.csv", index=False)
    summary_frame.to_csv(paths.data / "summary_appendix_all_methods.csv", index=False)
    build_lambda_diagnostics(result).to_csv(paths.data / "ppi_plus_lambda_diagnostic.csv", index=False)
    write_environment_versions(paths.audit / "environment_versions.json")
    manifest = load_run_manifest(paths)
    manifest["presentation_source_hash"] = presentation_source_hash(root)
    manifest["rebuild_utc"] = datetime.now(timezone.utc).isoformat()
    (paths.audit / "run_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    render_outputs(paths, cfg, summary_frame, result, proxy_diag, decomp, mode)
    truth = float(result["truth"].iloc[0])
    reference = json.loads((paths.audit / "reference_manifest.json").read_text(encoding="utf-8"))
    write_audit_report(paths.audit / "Toy_experiment_audit_report_zh.md", cfg, mode, truth, float(reference.get("a3", np.nan)), proxy_diag, decomp, result, manifest)
    write_evidence_registry(paths, build_evidence_registry(paths, cfg, manifest))
    write_output_manifest(paths, manifest)
    print("TOY_REBUILD_PASS")


def render_notebook(mode: str, project_root: Path | None = None) -> None:
    """Execute the single source notebook only after strict evidence validation."""
    root = resolve_root(project_root)
    paths = get_mode_paths(root, mode)
    template = root / "notebooks" / "toy_result_check.ipynb"
    if not template.exists():
        raise EvidenceValidationError("notebook template missing")
    status = validate_output_evidence(paths, root, final=False, require_presentation_match=True)
    if not status["passed"]:
        details = [f"missing {name}: {path}" for name, path in status.get("missing", {}).items()]
        details += [f"failed gate: {name}" for name, passed in status.get("gates", {}).items() if not passed]
        raise EvidenceValidationError("; ".join(details) or "evidence validation failed")
    import nbformat
    from nbconvert import HTMLExporter
    from nbconvert.preprocessors import ExecutePreprocessor
    notebook = nbformat.read(template, as_version=4)
    for cell in notebook.cells:
        if cell.cell_type == "code":
            cell.execution_count = None
            cell.outputs = []
    previous = {key: os.environ.get(key) for key in ("TOY_ROOT", "TOY_RUN_MODE", "PYTHONPATH")}
    bootstrap = str(root / "tools" / "windows_jupyter_bootstrap")
    os.environ["TOY_ROOT"] = str(root)
    os.environ["TOY_RUN_MODE"] = mode
    os.environ["PYTHONPATH"] = bootstrap + (os.pathsep + previous["PYTHONPATH"] if previous["PYTHONPATH"] else "")
    try:
        ExecutePreprocessor(timeout=600, kernel_name="python3").preprocess(notebook, {"metadata": {"path": str(root)}})
    except Exception as exc:
        raise EvidenceValidationError(f"notebook execution failed: {exc}") from exc
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    notebook.metadata["toy_render"] = {"mode": mode, "evidence_gate_passed": True}
    rendered_ipynb = paths.presentation / "toy_result_check.ipynb"
    nbformat.write(notebook, rendered_ipynb)
    html, _ = HTMLExporter().from_notebook_node(notebook)
    rendered_html = paths.presentation / "toy_result_check.html"
    rendered_html.write_text(html, encoding="utf-8")
    manifest = load_run_manifest(paths)
    manifest["notebook_rendered"] = True
    manifest["notebook_rendered_utc"] = datetime.now(timezone.utc).isoformat()
    (paths.audit / "run_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    write_output_manifest(paths, manifest)
    print(f"TOY_RENDER_PASS: mode={mode}; evidence_manifest=PASS; simulation_valid=PASS; presentation_valid=PASS")
    print(f"  Outputs: {rendered_ipynb}, {rendered_html}")


# ---------------------------------------------------------------------------
# Source preflight, self-check, and final release verification.
# These functions live here so Toyv4 has four root modules only.
# ---------------------------------------------------------------------------

def _check_result(mode: str, checks: list[dict], root: Path) -> dict:
    return {
        "mode": mode,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "passed": all(check["status"] == "PASS" for check in checks),
        "checks": checks,
        "simulation_source_hash": simulation_source_hash(root),
        "presentation_source_hash": presentation_source_hash(root),
        "config_hash": canonical_json_hash(load_config(root).scientific_dict()),
    }


def _add_check(checks: list[dict], name: str, passed: bool, detail: str = "") -> None:
    checks.append({"name": name, "status": "PASS" if passed else "FAIL", "detail": detail})


def run_code_check(mode: str = "fast", project_root: Path | None = None) -> dict:
    """Source-only preflight. It works before any output has been generated."""
    root = resolve_root(project_root)
    checks: list[dict] = []
    required = [
        "README.md", "CONTRACT.md", "PROJECT_SCOPE.json", "requirements.txt", "config.yaml", "run_toy.py",
        "toy_model.py", "toy_methods.py", "toy_experiment.py", "toy_audit.py", "notebooks/toy_result_check.ipynb",
    ]
    for relative in required:
        _add_check(checks, f"required::{relative}", (root / relative).exists())
    notebook_path = root / "notebooks" / "toy_result_check.ipynb"
    if notebook_path.exists():
        notebook = nbformat.read(notebook_path, as_version=4)
        clean = all(cell.cell_type != "code" or (cell.get("execution_count") is None and not cell.get("outputs")) for cell in notebook.cells)
        _add_check(checks, "notebook_template_no_outputs", clean)
    else:
        _add_check(checks, "notebook_template_no_outputs", False, "notebook missing")
    legacy_dirs = ("raw", "summaries", "diagnostics", "figures", "tables", "reports", "run_metadata", "release")
    for run_mode in ("fast", "full"):
        for legacy in legacy_dirs:
            _add_check(checks, f"no_legacy_output_dir::{run_mode}::{legacy}", not (root / "outputs" / run_mode / legacy).exists())
    active = ["run_toy.py", "toy_model.py", "toy_methods.py", "toy_experiment.py", "toy_audit.py", "README.md", "CONTRACT.md", "notebooks/toy_result_check.ipynb", "docs/experiment_and_reproducibility.md"]
    old_package = "toy" + "_ppi"
    old_src = "src/toy" + "_ppi"
    offenders = [relative for relative in active if (root / relative).exists() and (old_package in (root / relative).read_text(encoding="utf-8", errors="ignore") or old_src in (root / relative).read_text(encoding="utf-8", errors="ignore"))]
    _add_check(checks, "no_legacy_package_or_src_references", not offenders, ", ".join(offenders))
    _add_check(checks, "windows_bootstrap", (root / "tools" / "windows_jupyter_bootstrap" / "sitecustomize.py").exists())
    _add_check(checks, "single_source_notebook", not (root / "notebooks" / "toy_result_check_fast.ipynb").exists() and not (root / "notebooks" / "toy_result_check_full.ipynb").exists())
    return _check_result(mode, checks, root)


def attach_code_check_to_run(mode: str, code_result: dict, project_root: Path | None = None) -> bool:
    """Write run-scoped code evidence only when the base output contract exists."""
    root = resolve_root(project_root)
    paths = get_mode_paths(root, mode)
    if not all(path.exists() for path in required_mode_files(paths, final=False).values()):
        return False
    (paths.audit / "code_check.json").write_text(json.dumps(code_result, indent=2, sort_keys=True), encoding="utf-8")
    write_output_manifest(paths, load_run_manifest(paths))
    return True


def run_self_check(mode: str, project_root: Path | None = None, write_report: bool = True) -> dict:
    """Check all statistical contracts plus all base evidence gates."""
    root = resolve_root(project_root)
    paths = get_mode_paths(root, mode)
    checks: list[dict] = []
    cfg = load_config(root)
    evidence = validate_output_evidence(paths, root, final=False, require_presentation_match=True)
    for name, file_path in evidence.get("missing", {}).items():
        _add_check(checks, f"required_file::{name}", False, file_path)
    for name, passed in evidence.get("gates", {}).items():
        _add_check(checks, f"evidence::{name}", bool(passed))
    if not evidence.get("missing"):
        manifest = load_run_manifest(paths)
        for name, passed in _contract_status(paths, cfg).items():
            _add_check(checks, name, bool(passed))
        results = pd.read_parquet(paths.data / "seed_level_results.parquet")
        _add_check(checks, "method_set", set(results["method"].unique()) == {"Gold-only", "Classic PPI", "PPI++", "naive"})
        naive = results.loc[results["method"] == "naive"]
        _add_check(checks, "naive_diagnostic_role", not naive.empty and naive["method_role"].eq("diagnostic_invalid_if_proxy_biased").all())
        _add_check(checks, "ppi_plus_official_route", manifest.get("production_ppi_plus_path") == "ppi-python==0.2.3 with lam=None")
        _add_check(checks, "mode_status", manifest.get("paper_eligible") is (mode == "full") and manifest.get("fast_is_exploratory") is (mode == "fast"))
        primary = pd.read_csv(paths.presentation / "toy_primary_performance.csv")
        _add_check(checks, "primary_table_excludes_naive", set(primary["Method"].unique()).issubset(set(VALID_METHODS)))
    result = _check_result(mode, checks, root)
    if write_report and paths.audit.exists():
        (paths.audit / "self_check.json").write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
        if (paths.audit / "run_manifest.json").exists():
            write_output_manifest(paths, load_run_manifest(paths))
    return result


def verify_release_package(mode: str, project_root: Path | None = None) -> dict:
    """Strict final check. PASS implies final evidence, rendered notebook, and hashes agree."""
    root = resolve_root(project_root)
    paths = get_mode_paths(root, mode)
    checks: list[dict] = []
    evidence = validate_output_evidence(paths, root, final=True, require_presentation_match=True)
    for name, file_path in evidence.get("missing", {}).items():
        _add_check(checks, f"required_file::{name}", False, file_path)
    for name, passed in evidence.get("gates", {}).items():
        _add_check(checks, f"evidence::{name}", bool(passed))
    if not evidence.get("missing"):
        self_check = json.loads((paths.audit / "self_check.json").read_text(encoding="utf-8"))
        code_check = json.loads((paths.audit / "code_check.json").read_text(encoding="utf-8"))
        _add_check(checks, "self_check_passed", bool(self_check.get("passed")))
        _add_check(checks, "code_check_passed", bool(code_check.get("passed")))
        _add_check(checks, "self_check_current", self_check.get("simulation_source_hash") == simulation_source_hash(root) and self_check.get("presentation_source_hash") == presentation_source_hash(root))
        _add_check(checks, "code_check_current", code_check.get("simulation_source_hash") == simulation_source_hash(root) and code_check.get("presentation_source_hash") == presentation_source_hash(root))
        forbidden = [path for path in paths.out.rglob("*") if any(part in {"__pycache__", ".pytest_cache", ".ipynb_checkpoints"} for part in path.parts) or path.suffix == ".pyc"]
        _add_check(checks, "release_cache_clean", not forbidden, ", ".join(str(path.relative_to(paths.out)) for path in forbidden[:5]))
    report = _check_result(mode, checks, root)
    paths.audit.mkdir(parents=True, exist_ok=True)
    (paths.audit / "release_verification.json").write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    return report
