from __future__ import annotations
import argparse
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent


def load_config() -> dict:
    with (ROOT / "config.yaml").open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def ensure_required_outputs() -> None:
    required_paths = [
        ROOT / "outputs" / "config_snapshot.yaml",
        ROOT / "outputs" / "seed_level_results.parquet",
        ROOT / "outputs" / "summary_by_condition.csv",
        ROOT / "outputs" / "report.md",
        ROOT / "outputs" / "run_metadata" / "environment_versions.json",
        ROOT / "outputs" / "run_metadata" / "audit_report.md",
        ROOT / "outputs" / "diagnostics" / "proxy_mse_matching.csv",
        ROOT / "outputs" / "diagnostics" / "decomposition_diagnostics.csv",
        ROOT / "outputs" / "diagnostics" / "lambda_diagnostics.csv",
        ROOT / "outputs" / "figures" / "fig_toy_matched_mse_rectifier_variance.png",
        ROOT / "outputs" / "figures" / "fig_toy_ci_width_by_m.png",
        ROOT / "outputs" / "figures" / "fig_toy_lambda_distribution.png",
        ROOT / "outputs" / "figures" / "fig_toy_matched_mse_rectifier_variance.pdf",
        ROOT / "outputs" / "figures" / "fig_toy_ci_width_by_m.pdf",
        ROOT / "outputs" / "figures" / "fig_toy_lambda_distribution.pdf",
        ROOT / "outputs" / "tables" / "toy_main_table.csv",
        ROOT / "outputs" / "tables" / "toy_main_table.tex",
    ]
    missing = [str(path.relative_to(ROOT)) for path in required_paths if not path.exists()]
    if missing:
        raise SystemExit(f"SELF_CHECK_FAIL: missing required outputs: {', '.join(missing)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("fast", "full"), required=True)
    args = parser.parse_args()
    cfg = load_config()
    ensure_required_outputs()

    snapshot_path = ROOT / "outputs" / "config_snapshot.yaml"
    snapshot = yaml.safe_load(snapshot_path.read_text(encoding="utf-8"))
    if snapshot.get("mode") != args.mode:
        raise SystemExit(f"SELF_CHECK_FAIL: config snapshot mode {snapshot.get('mode')} != requested mode {args.mode}")

    result_path = ROOT / "outputs" / "seed_level_results.parquet"
    df = pd.read_parquet(result_path)
    required_methods = {"Gold-only", "naive", "Classic PPI", "PPI++"}
    required_columns = {
        "repetition",
        "seed",
        "method",
        "m_repeats",
        "proxy_scenario",
        "truth",
        "estimate",
        "ci_low",
        "ci_high",
        "ci_width",
        "covered",
        "invalid_if_proxy_biased",
        "lambda_used",
    }
    if not required_columns.issubset(df.columns):
        missing = sorted(required_columns.difference(df.columns))
        raise SystemExit(f"SELF_CHECK_FAIL: missing required result columns: {missing}")
    if set(df["method"].unique()) != required_methods:
        raise SystemExit("SELF_CHECK_FAIL: missing Toy methods")
    if set(df["proxy_scenario"].unique()) != set(cfg["proxy_scenarios"]):
        raise SystemExit("SELF_CHECK_FAIL: missing proxy scenarios")
    if set(df["m_repeats"].unique()) != {int(x) for x in cfg["m_grid"]}:
        raise SystemExit("SELF_CHECK_FAIL: missing m_repeats levels")
    if set(df["n_gold"].unique()) != {int(cfg["n_gold"])}:
        raise SystemExit("SELF_CHECK_FAIL: n_gold mismatch")
    if set(df["n_eval"].unique()) != {int(cfg["n_unlabeled"])}:
        raise SystemExit("SELF_CHECK_FAIL: n_eval mismatch")
    expected_rows = int(cfg[f"{args.mode}_repetitions"]) * len(cfg["proxy_scenarios"]) * len(cfg["m_grid"]) * len(required_methods)
    if len(df) != expected_rows:
        raise SystemExit(f"SELF_CHECK_FAIL: expected {expected_rows} rows, found {len(df)}")
    if df["truth"].nunique() != 1:
        raise SystemExit("SELF_CHECK_FAIL: truth must be fixed finite-population truth")
    if not df["covered"].isin([True, False]).all():
        raise SystemExit("SELF_CHECK_FAIL: invalid coverage values")
    if df["ci_width"].lt(0).any():
        raise SystemExit("SELF_CHECK_FAIL: negative CI width")
    if df["ci_low"].gt(df["ci_high"]).any():
        raise SystemExit("SELF_CHECK_FAIL: CI bounds reversed")
    if not pd.Series(df["estimate"]).map(pd.notna).all():
        raise SystemExit("SELF_CHECK_FAIL: estimate contains NaN")
    if not df["estimate"].map(lambda x: pd.notna(x) and pd.api.types.is_number(x)).all():
        raise SystemExit("SELF_CHECK_FAIL: estimate contains non-numeric values")
    if df["method"].eq("naive").any():
        if not df.loc[df["method"] == "naive", "invalid_if_proxy_biased"].eq(True).all():
            raise SystemExit("SELF_CHECK_FAIL: naive rows must carry invalid_if_proxy_biased = true")
    if df.query("method == 'PPI++'")["lambda_used"].dropna().between(0, 1).eq(False).any():
        raise SystemExit("SELF_CHECK_FAIL: lambda outside [0,1]")

    proxy_diag = pd.read_csv(ROOT / "outputs" / "diagnostics" / "proxy_mse_matching.csv")
    required_proxy_cols = {
        "proxy_scenario",
        "proxy_mse",
        "rectifier_variance_reference",
        "mean_residual",
        "variance_residual",
        "mse_ratio_vs_p2",
        "mse_matching_pass",
    }
    if not required_proxy_cols.issubset(proxy_diag.columns):
        raise SystemExit("SELF_CHECK_FAIL: proxy diagnostics missing required columns")
    matching_rows = proxy_diag.loc[proxy_diag["mse_matching_required"] == True]
    if matching_rows["mse_matching_pass"].eq(False).any():
        raise SystemExit("SELF_CHECK_FAIL: P2/P3 MSE matching failed")

    decomp_diag = pd.read_csv(ROOT / "outputs" / "diagnostics" / "decomposition_diagnostics.csv")
    required_decomp_cols = {
        "proxy_component",
        "measurement_component",
        "rectifier_variance_empirical",
        "rectifier_variance_decomposition",
        "decomposition_absolute_error",
    }
    if not required_decomp_cols.issubset(decomp_diag.columns):
        raise SystemExit("SELF_CHECK_FAIL: decomposition diagnostics missing required columns")
    if decomp_diag["decomposition_absolute_error"].gt(float(cfg["decomposition_tolerance"])).any():
        raise SystemExit("SELF_CHECK_FAIL: decomposition diagnostics exceed tolerance")

    print("SELF_CHECK_PASS")


if __name__ == "__main__":
    main()
