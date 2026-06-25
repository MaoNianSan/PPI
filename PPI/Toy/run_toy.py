from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path
import platform
import sys

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from src.ppi_adapter import estimate_lambda_mean, gold_ci, naive_ci, ppi_ci
from src.toy_dgp import (
    calibrate_a3,
    make_reference,
    measurement_component,
    proxy,
    proxy_component,
    proxy_diagnostics,
    rectifier_variance_decomposition,
    rectifier_variance_empirical,
    sample_observed,
)

COVERAGE_LOWER = 0.925
COVERAGE_UPPER = 0.975
REFERENCE_SCHEMA_VERSION = "toy_reference_v1"


def load_config() -> dict:
    with (ROOT / "config.yaml").open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def ensure_output_tree() -> dict[str, Path]:
    out = ROOT / "outputs"
    paths = {
        "out": out,
        "run_metadata": out / "run_metadata",
        "diagnostics": out / "diagnostics",
        "figures": out / "figures",
        "tables": out / "tables",
        "generated": ROOT / "inputs" / "generated",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def _distribution_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _reference_identity(cfg: dict) -> dict:
    return {
        "schema_version": REFERENCE_SCHEMA_VERSION,
        "base_seed": int(cfg["base_seed"]),
        "reference_size": int(cfg["reference_size"]),
        "dgp": "x1~U(-1,1); x2~Bernoulli(0.5); z=0.25+0.50*expit(0.9*x1-0.6*x2+0.4*sin(2*x1))",
        "columns": ["object_id", "x1", "x2", "z"],
    }


def load_or_create_reference(cfg: dict, generated: Path) -> tuple[pd.DataFrame, dict]:
    ref_path = generated / "toy_reference.parquet"
    manifest_path = generated / "data_manifest.json"
    expected_identity = _reference_identity(cfg)
    ref: pd.DataFrame | None = None
    manifest: dict = {}
    if ref_path.exists() and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("reference_identity") == expected_identity:
            ref = pd.read_parquet(ref_path)
            if len(ref) != int(cfg["reference_size"]):
                ref = None
    if ref is None:
        ref = make_reference(int(cfg["reference_size"]), int(cfg["base_seed"]))
    return ref, {
        "reference_path": str(ref_path.name),
        "manifest_path": str(manifest_path.name),
        "reference_identity": expected_identity,
    }


def write_reference_manifest(generated: Path, manifest: dict, ref: pd.DataFrame, theta: float, a3: float) -> None:
    ref_path = generated / "toy_reference.parquet"
    manifest_path = generated / "data_manifest.json"
    ref.to_parquet(ref_path, index=False)
    full_manifest = dict(manifest)
    full_manifest.update(
        {
            "rows": int(len(ref)),
            "truth": float(theta),
            "a3": float(a3),
        }
    )
    manifest_path.write_text(json.dumps(full_manifest, indent=2), encoding="utf-8")


def build_reference_diagnostics(ref: pd.DataFrame, cfg: dict, a3: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    z = ref["z"].to_numpy()
    proxy_map: dict[str, np.ndarray] = {}
    for scenario_idx, scenario in enumerate(cfg["proxy_scenarios"]):
        scenario_rng = np.random.default_rng(int(cfg["base_seed"]) + 5000 + scenario_idx)
        proxy_map[scenario] = proxy(ref, scenario, float(cfg["shift_a"]), float(a3), scenario_rng)
    p2_mse = float(np.mean((proxy_map["P2"] - z) ** 2))
    proxy_rows = []
    decomposition_rows = []
    for scenario_idx, scenario in enumerate(cfg["proxy_scenarios"]):
        phat = proxy_map[scenario]
        proxy_var = proxy_component(z, phat)
        for m in cfg["m_grid"]:
            rectifier_rng = np.random.default_rng(int(cfg["base_seed"]) + 7000 + scenario_idx * 100 + int(m))
            empirical = rectifier_variance_empirical(z, phat, int(m), rectifier_rng)
            decomposition = rectifier_variance_decomposition(z, phat, int(m))
            diag = proxy_diagnostics(z, phat, p2_mse, int(m), empirical)
            match_required = scenario in {"P2", "P3"}
            mse_matching_pass = abs(diag["mse_ratio_vs_p2"] - 1.0) <= float(cfg["mse_match_tolerance"]) if match_required else pd.NA
            proxy_rows.append(
                {
                    "proxy_scenario": scenario,
                    "m_repeats": int(m),
                    **diag,
                    "mse_matching_required": match_required,
                    "mse_matching_pass": mse_matching_pass,
                }
            )
            decomposition_rows.append(
                {
                    "proxy_scenario": scenario,
                    "m_repeats": int(m),
                    "proxy_component": proxy_var,
                    "measurement_component": measurement_component(z, int(m)),
                    "rectifier_variance_empirical": empirical,
                    "rectifier_variance_decomposition": decomposition,
                    "decomposition_absolute_error": abs(empirical - decomposition),
                }
            )
    return pd.DataFrame(proxy_rows), pd.DataFrame(decomposition_rows)


def determine_efficiency_label(method: str, coverage: float, relative_width: float) -> str:
    if method == "Gold-only":
        return "benchmark"
    if coverage >= COVERAGE_LOWER and coverage <= COVERAGE_UPPER and relative_width < 1.0:
        return "validated efficiency gain"
    if relative_width < 1.0:
        return "narrower but under-calibrated"
    return "no validated efficiency gain"


def summarize_results(result: pd.DataFrame) -> pd.DataFrame:
    summary = result.groupby(["condition_id", "proxy_scenario", "m_repeats", "method"], as_index=False).agg(
        bias=("estimate", lambda s: float((s - result.loc[s.index, "truth"]).mean())),
        rmse=("estimate", lambda s: float(np.sqrt(np.mean((s - result.loc[s.index, "truth"]) ** 2)))),
        coverage=("covered", "mean"),
        mean_ci_width=("ci_width", "mean"),
        rectifier_variance=("rectifier_variance", "mean"),
        proxy_component=("proxy_component", "mean"),
        measurement_component=("measurement_component", "mean"),
        lambda_mean=("lambda_used", "mean"),
    )
    gold_width = summary.loc[summary["method"] == "Gold-only", ["condition_id", "mean_ci_width"]].rename(
        columns={"mean_ci_width": "gold_width"}
    )
    summary = summary.merge(gold_width, on="condition_id", how="left")
    summary["relative_width"] = summary["mean_ci_width"] / summary["gold_width"]
    summary["efficiency_label"] = [
        determine_efficiency_label(method, float(coverage), float(relative_width))
        for method, coverage, relative_width in zip(summary["method"], summary["coverage"], summary["relative_width"])
    ]
    return summary


def build_lambda_diagnostics(result: pd.DataFrame) -> pd.DataFrame:
    ppi_pp = result.loc[result["method"] == "PPI++"].copy()
    grouped = ppi_pp.groupby(["condition_id", "proxy_scenario", "m_repeats"], as_index=False)["lambda_used"]
    return grouped.agg(["count", "mean", "std", "min", "median", "max"]).reset_index()


def write_environment_versions(path: Path) -> None:
    versions = {
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "pyyaml": yaml.__version__,
        "scipy": _distribution_version("scipy"),
        "matplotlib": _distribution_version("matplotlib"),
        "pyarrow": _distribution_version("pyarrow"),
        "ppi-python": _distribution_version("ppi-python"),
    }
    path.write_text(json.dumps(versions, indent=2), encoding="utf-8")


def write_audit_report(path: Path, cfg: dict, theta: float, a3: float, proxy_diag: pd.DataFrame, decomp_diag: pd.DataFrame) -> None:
    match_fail = proxy_diag.loc[proxy_diag["mse_matching_required"] == True, "mse_matching_pass"].eq(False).sum()
    decomp_fail = int((decomp_diag["decomposition_absolute_error"] > float(cfg["decomposition_tolerance"])).sum())
    text = "\n".join(
        [
            "# Audit Report",
            "",
            f"- truth: {theta:.10f}",
            f"- a3: {a3:.10f}",
            f"- mse_match_tolerance: {float(cfg['mse_match_tolerance']):.6f}",
            f"- decomposition_tolerance: {float(cfg['decomposition_tolerance']):.6f}",
            f"- proxy_matching_failures: {int(match_fail)}",
            f"- decomposition_failures: {decomp_fail}",
        ]
    )
    path.write_text(text + "\n", encoding="utf-8")


def build_method_rows(
    y: np.ndarray,
    phat_l: np.ndarray,
    phat_u: np.ndarray,
    alpha: float,
    theta: float,
) -> list[dict]:
    rows = []
    point, lo, hi = gold_ci(y, alpha)
    rows.append(
        {
            "method": "Gold-only",
            "estimate": float(point),
            "ci_low": float(lo),
            "ci_high": float(hi),
            "ci_width": float(hi - lo),
            "covered": bool(lo <= theta <= hi),
            "lambda_used": np.nan,
            "invalid_if_proxy_biased": False,
        }
    )
    point, lo, hi = naive_ci(phat_u, alpha)
    rows.append(
        {
            "method": "naive",
            "estimate": float(point),
            "ci_low": float(lo),
            "ci_high": float(hi),
            "ci_width": float(hi - lo),
            "covered": bool(lo <= theta <= hi),
            "lambda_used": np.nan,
            "invalid_if_proxy_biased": True,
        }
    )
    point, lo, hi = ppi_ci(y, phat_l, phat_u, alpha, lam=1.0)
    rows.append(
        {
            "method": "Classic PPI",
            "estimate": float(point),
            "ci_low": float(lo),
            "ci_high": float(hi),
            "ci_width": float(hi - lo),
            "covered": bool(lo <= theta <= hi),
            "lambda_used": 1.0,
            "invalid_if_proxy_biased": False,
        }
    )
    lam = estimate_lambda_mean(y, phat_l, phat_u)
    point, lo, hi = ppi_ci(y, phat_l, phat_u, alpha, lam=lam)
    rows.append(
        {
            "method": "PPI++",
            "estimate": float(point),
            "ci_low": float(lo),
            "ci_high": float(hi),
            "ci_width": float(hi - lo),
            "covered": bool(lo <= theta <= hi),
            "lambda_used": float(lam),
            "invalid_if_proxy_biased": False,
        }
    )
    return rows


def render_outputs(paths: dict[str, Path], cfg: dict, summary: pd.DataFrame | None = None, result: pd.DataFrame | None = None) -> None:
    import matplotlib.pyplot as plt

    out = paths["out"]
    diagnostics = paths["diagnostics"]
    figures = paths["figures"]
    tables = paths["tables"]
    if summary is None:
        summary = pd.read_csv(out / "summary_by_condition.csv")
    if result is None:
        result = pd.read_parquet(out / "seed_level_results.parquet")
    proxy_diag = pd.read_csv(diagnostics / "proxy_mse_matching.csv")
    lambda_diag = pd.read_csv(diagnostics / "lambda_diagnostics.csv")

    table_cols = [
        "condition_id",
        "proxy_scenario",
        "m_repeats",
        "method",
        "coverage",
        "mean_ci_width",
        "relative_width",
        "efficiency_label",
    ]
    summary.loc[:, table_cols].to_csv(tables / "toy_main_table.csv", index=False)
    (tables / "toy_main_table.tex").write_text(summary.loc[:, table_cols].to_latex(index=False, float_format="%.6f"), encoding="utf-8")

    fig1, ax1 = plt.subplots(figsize=(8, 5))
    plot1 = proxy_diag.loc[proxy_diag["proxy_scenario"].isin(["P2", "P3"])].copy()
    for m in sorted(plot1["m_repeats"].unique()):
        subset = plot1.loc[plot1["m_repeats"] == m]
        ax1.plot(subset["proxy_scenario"], subset["rectifier_variance_reference"], marker="o", label=f"m={m}")
    ax1.set_title("Matched proxy MSE, different rectifier variance")
    ax1.set_ylabel("Reference rectifier variance")
    ax1.legend()
    fig1.tight_layout()
    fig1.savefig(figures / "fig_toy_matched_mse_rectifier_variance.png", dpi=160)
    fig1.savefig(figures / "fig_toy_matched_mse_rectifier_variance.pdf")
    plt.close(fig1)

    fig2, ax2 = plt.subplots(figsize=(10, 5))
    plot2 = summary.copy()
    plot2["label"] = plot2["proxy_scenario"] + "_m" + plot2["m_repeats"].astype(str)
    methods = ["Gold-only", "naive", "Classic PPI", "PPI++"]
    x = np.arange(plot2["label"].nunique())
    width = 0.2
    for idx, method in enumerate(methods):
        subset = plot2.loc[plot2["method"] == method].sort_values("label")
        ax2.bar(x + (idx - 1.5) * width, subset["mean_ci_width"], width=width, label=method)
    ax2.set_xticks(x)
    ax2.set_xticklabels(sorted(plot2["label"].unique()), rotation=45, ha="right")
    ax2.set_ylabel("Mean CI width")
    ax2.set_title("CI width by method and m")
    ax2.legend()
    fig2.tight_layout()
    fig2.savefig(figures / "fig_toy_ci_width_by_m.png", dpi=160)
    fig2.savefig(figures / "fig_toy_ci_width_by_m.pdf")
    plt.close(fig2)

    fig3, ax3 = plt.subplots(figsize=(8, 5))
    lam_values = result.loc[result["method"] == "PPI++", "lambda_used"].dropna()
    ax3.hist(lam_values, bins=20, color="#4c78a8", edgecolor="white")
    ax3.set_title("PPI++ lambda distribution")
    ax3.set_xlabel("lambda")
    ax3.set_ylabel("count")
    fig3.tight_layout()
    fig3.savefig(figures / "fig_toy_lambda_distribution.png", dpi=160)
    fig3.savefig(figures / "fig_toy_lambda_distribution.pdf")
    plt.close(fig3)

    report_lines = [
        "# Toy Report",
        "",
        "Mechanism target:",
        "",
        "- same proxy MSE does not imply same rectifier variance",
        "- same rectifier variance does not imply same PPI CI width",
        "",
        "Validated reporting rule:",
        "",
        f"- coverage window: [{COVERAGE_LOWER:.3f}, {COVERAGE_UPPER:.3f}]",
        "- efficiency gain requires coverage in the target window and relative width below 1",
        "",
        "Summary snapshot:",
        "",
    ]
    for _, row in summary.sort_values(["proxy_scenario", "m_repeats", "method"]).iterrows():
        report_lines.append(
            f"- {row['condition_id']} | {row['method']} | coverage={row['coverage']:.4f} | "
            f"mean_ci_width={row['mean_ci_width']:.6f} | relative_width={row['relative_width']:.6f} | "
            f"{row['efficiency_label']}"
        )
    report_lines.extend(
        [
            "",
            "Lambda diagnostics:",
            "",
        ]
    )
    for _, row in lambda_diag.sort_values(["proxy_scenario", "m_repeats"]).iterrows():
        report_lines.append(
            f"- {row['condition_id']} | count={int(row['count'])} | mean={row['mean']:.6f} | "
            f"std={0.0 if pd.isna(row['std']) else row['std']:.6f} | min={row['min']:.6f} | "
            f"median={row['median']:.6f} | max={row['max']:.6f}"
        )
    (out / "report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")


def run_experiment(cfg: dict, mode: str) -> None:
    paths = ensure_output_tree()
    ref, manifest = load_or_create_reference(cfg, paths["generated"])
    a3 = calibrate_a3(ref, float(cfg["shift_a"]), float(cfg["mse_match_tolerance"]))
    theta = float(ref["z"].mean())
    write_reference_manifest(paths["generated"], manifest, ref, theta, a3)

    proxy_diag, decomp_diag = build_reference_diagnostics(ref, cfg, a3)
    proxy_diag.to_csv(paths["diagnostics"] / "proxy_mse_matching.csv", index=False)
    decomp_diag.to_csv(paths["diagnostics"] / "decomposition_diagnostics.csv", index=False)
    proxy_fail = proxy_diag.loc[proxy_diag["mse_matching_required"] == True, "mse_matching_pass"].eq(False).any()
    decomp_fail = decomp_diag["decomposition_absolute_error"].gt(float(cfg["decomposition_tolerance"])).any()
    if proxy_fail:
        raise RuntimeError("Toy proxy MSE matching failed; aborting run.")
    if decomp_fail and mode == "full":
        raise RuntimeError("Toy decomposition diagnostics exceeded tolerance; aborting full run.")

    reps = int(cfg[f"{mode}_repetitions"])
    rng_master = np.random.default_rng(int(cfg["base_seed"]) + (1 if mode == "fast" else 2))
    rows = []
    n = int(cfg["n_gold"])
    N = int(cfg["n_unlabeled"])
    audit_status = "PASS" if not proxy_fail and not decomp_fail else "FAIL"
    for rep in range(reps):
        seed = int(rng_master.integers(1, 2**31 - 1))
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(ref), size=n + N, replace=False)
        labeled = ref.iloc[idx[:n]].reset_index(drop=True)
        unlabeled = ref.iloc[idx[n:]].reset_index(drop=True)
        for scenario in cfg["proxy_scenarios"]:
            phat_l = proxy(labeled, scenario, float(cfg["shift_a"]), a3, rng)
            phat_u = proxy(unlabeled, scenario, float(cfg["shift_a"]), a3, rng)
            proxy_component_sample = float(np.var(labeled["z"].to_numpy() - phat_l, ddof=1))
            for m in cfg["m_grid"]:
                y = sample_observed(labeled["z"].to_numpy(), int(m), rng)
                measurement_component_sample = float(np.mean(labeled["z"].to_numpy() * (1 - labeled["z"].to_numpy()) / int(m)))
                rectifier_variance = float(np.var(y - phat_l, ddof=1))
                methods = build_method_rows(y, phat_l, phat_u, float(cfg["alpha"]), theta)
                for method_row in methods:
                    rows.append(
                        {
                            "experiment": "Toy",
                            "condition_id": f"{scenario}_m{m}",
                            "repetition": rep,
                            "seed": seed,
                            "method": method_row["method"],
                            "target": "mean_probability",
                            "truth": theta,
                            "estimate": method_row["estimate"],
                            "ci_low": method_row["ci_low"],
                            "ci_high": method_row["ci_high"],
                            "ci_width": method_row["ci_width"],
                            "covered": method_row["covered"],
                            "n_gold": n,
                            "n_eval": N,
                            "m_repeats": int(m),
                            "N_over_n": N / n,
                            "proxy_scenario": scenario,
                            "lambda_used": method_row["lambda_used"],
                            "invalid_if_proxy_biased": method_row["invalid_if_proxy_biased"],
                            "rectifier_variance": rectifier_variance,
                            "proxy_component": proxy_component_sample,
                            "measurement_component": measurement_component_sample,
                            "audit_status": audit_status,
                        }
                    )

    result = pd.DataFrame(rows)
    summary = summarize_results(result)
    lambda_diag = build_lambda_diagnostics(result)

    result.to_parquet(paths["out"] / "seed_level_results.parquet", index=False)
    summary.to_csv(paths["out"] / "summary_by_condition.csv", index=False)
    lambda_diag.to_csv(paths["diagnostics"] / "lambda_diagnostics.csv", index=False)
    snapshot = dict(cfg)
    snapshot.update({"mode": mode, "a3": float(a3), "truth": theta})
    (paths["out"] / "config_snapshot.yaml").write_text(yaml.safe_dump(snapshot, sort_keys=True), encoding="utf-8")
    write_environment_versions(paths["run_metadata"] / "environment_versions.json")
    write_audit_report(paths["run_metadata"] / "audit_report.md", cfg, theta, a3, proxy_diag, decomp_diag)
    render_outputs(paths, cfg, summary=summary, result=result)
    print("TOY_RUN_PASS", paths["out"])


def render_existing_outputs(cfg: dict) -> None:
    paths = ensure_output_tree()
    required = [
        paths["out"] / "summary_by_condition.csv",
        paths["out"] / "seed_level_results.parquet",
        paths["diagnostics"] / "proxy_mse_matching.csv",
        paths["diagnostics"] / "lambda_diagnostics.csv",
    ]
    missing = [str(path.name) for path in required if not path.exists()]
    if missing:
        raise SystemExit(f"RENDER_FAIL: missing prerequisite outputs: {', '.join(missing)}")
    render_outputs(paths, cfg)
    print("TOY_RENDER_PASS", paths["figures"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("fast", "full", "render_notebook"), required=True)
    args = parser.parse_args()
    cfg = load_config()
    if args.mode == "render_notebook":
        render_existing_outputs(cfg)
        return
    run_experiment(cfg, args.mode)


if __name__ == "__main__":
    main()
