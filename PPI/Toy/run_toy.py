"""Single CLI for Toyv4_clean."""
from __future__ import annotations
import argparse
import os
from pathlib import Path
import toy_model as model
import toy_experiment as experiment
import toy_audit as audit

ROOT = Path(__file__).resolve().parent

def resolve_n_jobs(requested: int | None, cfg: model.ToyConfig, mode: str) -> int:
    value = cfg.execution.default_n_jobs if requested is None else int(requested)
    if value == 0 or value < -1:
        raise ValueError("--n-jobs must be -1 or a positive integer")
    if value == -1:
        value = os.cpu_count() or 1
    if cfg.execution.max_jobs_policy == "clamp_to_repetitions":
        value = min(value, cfg.for_mode(mode).repetitions)
    return max(1, int(value))

def print_failures(report: dict) -> None:
    for check in report.get("checks", []):
        if check.get("status") != "PASS":
            print(f"- {check['name']}: {check.get('detail', '')}")

def main() -> None:
    parser=argparse.ArgumentParser(description="Toyv4 clean PPI mechanism diagnostic")
    subs=parser.add_subparsers(dest="command", required=True)
    run=subs.add_parser("run", help="generate fresh seed-level Monte Carlo output")
    run.add_argument("--mode", choices=("fast","full"), required=True)
    run.add_argument("--n-jobs", type=int, default=None)
    for command in ("code-check","check","rebuild","render","verify","diagnose"):
        sub=subs.add_parser(command)
        sub.add_argument("--mode", choices=("fast","full"), required=True)
    args=parser.parse_args()
    if args.command=="run":
        cfg=model.load_config(ROOT)
        for name in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
            os.environ.setdefault(name,"1")
        experiment.run_monte_carlo(cfg,args.mode,n_jobs=resolve_n_jobs(args.n_jobs,cfg,args.mode),project_root=ROOT)
    elif args.command=="code-check":
        report=audit.run_code_check(args.mode,ROOT)
        if not report["passed"]:
            print_failures(report); raise SystemExit(1)
        if audit.attach_code_check_to_run(args.mode,report,ROOT):
            print("CODE_CHECK_PASS (run-scoped report written)")
        else:
            print("CODE_CHECK_PASS: source preflight passed")
            print(f"RUN_SCOPED_REPORT_SKIPPED: no completed {args.mode} run")
    elif args.command=="check":
        report=audit.run_self_check(args.mode,ROOT,write_report=True)
        if not report["passed"]:
            print_failures(report); raise SystemExit(1)
        print("SELF_CHECK_PASS")
    elif args.command=="rebuild":
        audit.rebuild_outputs(args.mode,ROOT)
    elif args.command=="render":
        try:
            audit.render_notebook(args.mode,ROOT)
        except model.EvidenceValidationError as exc:
            raise SystemExit(f"TOY_RENDER_BLOCKED: {exc}") from exc
    elif args.command=="verify":
        report=audit.verify_release_package(args.mode,ROOT)
        if not report["passed"]:
            print_failures(report); raise SystemExit(1)
        print("VERIFY_RELEASE_PASS")
    else:
        status=audit.validate_output_evidence(model.get_mode_paths(ROOT,args.mode),ROOT,final=True,require_presentation_match=True)
        print(f"=== Toyv4 evidence diagnosis: mode={args.mode} ===")
        for name,path in status.get("missing",{}).items(): print(f"required::{name}: MISSING ({path})")
        for name,passed in status.get("gates",{}).items(): print(f"gate::{name}: {'PASS' if passed else 'FAIL'}")
        if status["passed"]: print("EVIDENCE_VALID")
        elif not status.get("missing") and all(v for k,v in status.get("gates",{}).items() if k not in {"self_check","code_check","self_check_current","code_check_current"}): print("EVIDENCE_FINALIZATION_REQUIRED")
        else: print("EVIDENCE_RERUN_REQUIRED")
if __name__=="__main__": main()
