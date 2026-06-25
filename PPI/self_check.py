"""Global structural and input-placement checks."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXPERIMENTS = ("Toy", "Exp1", "Exp2", "Exp3", "Exp4")


def check(condition: bool, message: str, errors: list[str]) -> None:
    if not condition:
        errors.append(message)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("structure", "inputs"), default="structure")
    args = parser.parse_args()
    errors: list[str] = []

    for exp in EXPERIMENTS:
        root = ROOT / exp
        check(root.exists(), f"missing experiment folder: {exp}", errors)
        check((root / ".gitignore").exists(), f"missing subfolder .gitignore: {exp}", errors)
        check((root / "requirements.txt").exists(), f"missing requirements.txt: {exp}", errors)
        check((root / "inputs" / "README.md").exists(), f"missing inputs README: {exp}", errors)
        check((root / "outputs" / ".gitkeep").exists(), f"missing outputs .gitkeep: {exp}", errors)

    if args.mode == "inputs":
        expected = {
            "Exp2": ROOT / "Exp2" / "inputs" / "raw" / "zoo2MainSpecz.csv.gz",
            "Exp3": ROOT / "Exp3" / "inputs" / "raw" / "folktables_download_summary.json",
            "Exp4": ROOT / "Exp4" / "inputs" / "raw" / "combined_cycle_power_plant_uci294.zip",
        }
        for name, path in expected.items():
            check(path.exists(), f"missing placed external input for {name}: {path}", errors)
            placement = ROOT / name / "inputs" / "manifests" / "input_placement_manifest.csv"
            check(placement.exists(), f"missing placement manifest for {name}", errors)

    if errors:
        print("SELF_CHECK_FAIL")
        for error in errors:
            print("-", error)
        raise SystemExit(1)

    print("SELF_CHECK_PASS")


if __name__ == "__main__":
    main()
